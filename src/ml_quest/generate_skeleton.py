import json
from string import Template
from typing import Callable, Optional

from ml_quest.handoff import describe
from ml_quest.loaders import add_train_loader
from ml_quest.problem import active_value
from ml_quest.questions import PART

# 学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の機能の名前
# (ml_eda, ml_modelcontrol, ml_inference. config の model.spec の定義が
# 無いうちは ml_modelcontrol と ml_inference を読まない)
GENERATE_LIBRARIES = ["eda", "modelcontrol", "inference"]

# 最良を選ぶ指標が FID のときに足す機能の名前 (FID の Inception の
# pytorch-fid)
FID_LIBRARIES = ["fid"]

# FID を最良を選ぶ指標にするときの監視の名前
FID_MONITOR = "valid/fid"

# 目的の値を条件にできる, ML-EDA のデータセットのタスク (レシピの反映の
# 確認と, 学習のスクリプトの CONDITION_TASKS が使う). 値 (regression) は
# 条件にしない. 条件を落とした行を 0 のベクトルで表すので, 値が 0 の行と
# 区別できず, 条件が黙って効かなくなるため
CONDITION_TASKS = ["classification"]

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字は JSON の文字列で埋め込み
GENERATE_HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

ML-EDA の画像のデータセットで, 拡散のモデル (ノイズを加えた画像から加えた
ノイズを当てる) を学ぶテンプレートなので, 目印 (TODO) の所を書き足す. データセットに
クラスの目的の値があれば, それを条件の入力にして学ぶ (classifier-free
guidance). 無ければ条件の無い生成
"""
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from ml_eda import Dataset, load_dataset
from ml_found import (
    Experiment, FrechetInceptionDistance, Trainer, load_project_config,
    save_evaluation, save_sample, start_experiment, write_task
)
from ml_found.experiment import task as found_task

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, 作るもの
PROBLEM_NAME = $name
PREDICT = $predict

# task.yaml の役割, 出力の形と作り方 (問題の設定の答え)
ROLE = "generate"
OUTPUT = "image"
METHOD = $method

# task.yaml の正解の種類と出どころの種類 (問題の設定の正解の出どころが
# 自分自身なら, 学んだ画像そのものが正解なので self. 他は unknown)
TARGET_KIND = "image"
ORIGIN_TYPE = $origin_type

# テスト用の評価の名前, 説明, 指標の向き (evaluations/<名前>.json)
EVALUATION = "test_loss"
EVALUATION_TEXT = ("テスト用の分割のノイズの予測の loss ({weights}。時刻とノイズ"
                   "は決まった乱数で選ぶ。加えたノイズとの平均二乗誤差)。")
EVALUATION_BETTER = {"loss": "lower"}

# 学習の後に作る見本の件数と, 見比べる検証用の本物の画像の件数
SAMPLES = 8
REAL_SAMPLES = 4

# 検証で FID を数えるか (最良を選ぶ指標が FID のときだけ) と, FID の特徴
# の種類 (config の fid.features)
COUNT_FID = $count_fid
FID_FEATURES = ("inception", "pixels")

# 条件の入力の名前 (ML-ModelControl の同梱の例 conditional_diffusion_denoiser
# と同じ) と, 目的の値を条件にするデータセットのタスク (クラスのワンホット)
COND_INPUT = "cond"
CONDITION_TASKS = $condition_tasks
'''

# 拡散のモデルの部品, Trainer, 学習の流れ
GENERATE_MAIN = '''

class PlaceholderModel(nn.Module):
    def __init__(self, channels: int, width: int, condition: int = 0):
        # 親クラスのコンストラクタを呼び出す
        super(PlaceholderModel, self).__init__()

        # 画像のチャンネル数, 中の幅と, 条件の次元 (0 は条件無し) を保存
        self.channels = channels
        self.width = width
        self.condition = condition

        # TODO: 課題に合うモデル (時刻の埋め込みを持つ U-Net など) に置き
        # 換える. 今は動くことを確かめるための, 時刻の埋め込みを足す 3x3 の
        # 畳み込み 3 段
        self.time_fc = nn.Linear(self.width, self.width)
        self.conv1 = nn.Conv2d(self.channels, self.width, 3, padding=1)
        self.conv2 = nn.Conv2d(self.width, self.width, 3, padding=1)
        self.conv3 = nn.Conv2d(self.width, self.channels, 3, padding=1)

        # 活性化関数の定義
        self.silu = nn.SiLU()

        # 条件を時刻の埋め込みと同じ幅にする全結合 (条件のある場合だけ)
        if self.condition:
            self.cond_fc = nn.Linear(self.condition, self.width)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            (バッチ, チャンネル, 高さ, 幅) のノイズを加えた画像
        t: torch.Tensor
            (バッチ,) の時刻 (0 から学習の時刻の数 - 1 の整数)
        cond: Optional[torch.Tensor] = None
            (バッチ, 条件の次元) の条件 (条件無しは None. 0 のベクトルは
            条件を落とした行)

        Returns
        ----------
        noise: torch.Tensor
            (バッチ, チャンネル, 高さ, 幅) の加えたノイズの予測
        """
        # 時刻の正弦波の埋め込み (条件があれば条件の埋め込みも足す) を,
        # 1 段目の畳み込みの後の各チャンネルに足す
        emb = self.time_fc(time_embedding(t, self.width))
        if cond is not None:
            emb = emb + self.cond_fc(cond)
        h = self.silu(self.conv1(x) + emb[:, :, None, None])
        h = self.silu(self.conv2(h))
        noise = self.conv3(h)

        return noise


class PixelFeatures(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        画素をそのまま並べて特徴にする関数 (FID が動くことを重みを取らずに
        確かめるためのもの)

        Parameters
        ----------
        images: torch.Tensor
            (N, 3, H, W) の [0, 1] の画像

        Returns
        ----------
        features: torch.Tensor
            (N, 3 * H * W) の特徴
        """
        # 平らにした画素
        features = images.flatten(1)

        return features


class DiffusionTrainer(Trainer):
    def __init__(
        self, model: nn.Module, experiment: Experiment, inputs: tuple,
        schedule: torch.Tensor, real: torch.Tensor,
        real_cond: Optional[torch.Tensor], cfg: Any
    ):
        # 親クラスのコンストラクタを呼び出す (step を上書きするので
        # step_fn は None)
        super(DiffusionTrainer, self).__init__(model, experiment, None)

        # モデルの入力の名前 (ノイズを加えた画像, 時刻, 条件か None), 時刻
        # ごとの累積の alpha, loss 関数, 検証の乱数の種と, 検証で毎回同じ時刻と
        # ノイズを引く乱数の生成器を保存
        self.inputs = inputs
        self.schedule = schedule
        self.mse = nn.MSELoss()
        self.seed = cfg.experiment.seed
        self.generator = torch.Generator()

        # 条件を落とす行の割合と, 作るときのガイダンスの重み (条件の無い
        # 生成では使わない)
        self.condition_drop = 0.0
        self.guidance = 0.0
        if real_cond is not None:
            self.condition_drop = cfg.diffusion.condition_drop
            self.guidance = cfg.diffusion.guidance

        # FID の本物の画像 (検証用の分割) と条件, 作る繰り返しの回数と種,
        # バッチの大きさと, FID を数えるもの (inception は初めて使うときに
        # 重みを取得. 数えないなら None)
        self.real = real
        self.real_cond = real_cond
        self.sample_steps = cfg.diffusion.sample_steps
        self.sample_seed = cfg.diffusion.sample_seed
        self.batch_size = cfg.data.batch_size
        self.fid = None
        if COUNT_FID:
            features = (PixelFeatures() if cfg.fid.features == "pixels"
                        else None)
            self.fid = FrechetInceptionDistance(
                feature_model=features, dims=cfg.fid.dims,
                device=self.device
            )

    def on_epoch_start(self, phase: str) -> None:
        """
        検証の前に, 検証の乱数を同じ状態に戻す関数

        Parameters
        ----------
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        None
        """
        # 検証の loss をエポックの間で同じ時刻とノイズで比べるため
        if phase == "valid":
            self.generator.manual_seed(self.seed)

    def step(self, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分のノイズの予測の loss を求める関数

        Parameters
        ----------
        batch: tuple
            (画像,) か, 条件のある場合は (画像, 条件)
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            加えたノイズとの平均二乗誤差 (loss)
        """
        # 学習は全体の乱数, 検証は決まった乱数で時刻とノイズを選ぶ. 学習は
        # 学習しているモデル, 検証は評価のモデル (EMA があれば EMA)
        x0 = batch[0]
        generator = self.generator if phase == "valid" else None
        model = self.model if phase == "train" else self.eval_model()

        # 学習では, 決めた割合の行の条件を 0 のベクトルに置き換える (条件
        # なしの予測も同じモデルで学ぶ)
        cond = batch[1] if len(batch) > 1 else None
        if cond is not None and phase == "train":
            cond = drop_condition(cond, self.condition_drop)
        loss = noise_loss(model, self.inputs, self.schedule, x0, generator,
                          cond)
        outputs = {"loss": loss}

        return outputs

    def on_epoch_end(self, phase: str) -> dict:
        """
        検証のときに, 作った画像と検証用の本物の画像の FID を数える関数

        Parameters
        ----------
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        metrics: dict
            FID を数えるときの検証なら fid (valid/fid として記録. 小さいほど
            良い). 他は空
        """
        # FID を数えるときの, 検証するエポック (trainer.valid_every_n_epochs
        # ごとと最後) だけ
        if self.fid is None or phase != "valid":
            return {}

        # 本物の特徴は 1 回だけ足して使い回す
        if not self.fid.has_real:
            for (images,) in DataLoader(TensorDataset(self.real),
                                        batch_size=self.batch_size):
                self.fid.update_real(images)

        # 作った画像は毎回入れ替える. 見本と同じ種と回数で本物と同じ件数を
        # 作り (始まりのノイズが同じなのでエポックの間で比べられる), FID が
        # 受け取る 0 から 1 に収める
        # 条件のある場合は, 検証用の画像と同じ条件で作る
        self.fid.reset_fake()
        noise = start_noise(list(self.real.shape[1:]), len(self.real),
                            self.sample_seed)
        conds = ([None] * len(noise.split(self.batch_size))
                 if self.real_cond is None
                 else self.real_cond.split(self.batch_size))
        for chunk, cond in zip(noise.split(self.batch_size), conds):
            images = sample(self.eval_model(), self.inputs, self.schedule,
                            chunk, self.sample_steps, cond, self.guidance)
            self.fid.update_fake(images.clamp(0, 1))
        metrics = {"fid": self.fid.compute()}

        return metrics


def time_embedding(t: torch.Tensor, width: int) -> torch.Tensor:
    """
    時刻を正弦波の埋め込みにする関数

    Parameters
    ----------
    t: torch.Tensor
        (バッチ,) の時刻
    width: int
        埋め込みの幅 (偶数)

    Returns
    ----------
    emb: torch.Tensor
        (バッチ, 幅) の sin と cos の並び
    """
    # 周波数の違う正弦波
    half = width // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    return emb


def make_schedule(cfg: Any) -> torch.Tensor:
    """
    線形のノイズスケジュールから, 時刻ごとの累積の alpha を求める関数

    Parameters
    ----------
    cfg: Any
        config (diffusion の train_steps, beta_start, beta_end)

    Returns
    ----------
    schedule: torch.Tensor
        (学習の時刻の数,) の累積の alpha (ML-Inference の ddim と同じ予定)
    """
    # 1 - beta の累積の積 (推論パッケージの ddim の設定と同じ値を使う)
    betas = torch.linspace(
        cfg.diffusion.beta_start, cfg.diffusion.beta_end,
        cfg.diffusion.train_steps, dtype=torch.float64
    )
    schedule = torch.cumprod(1 - betas, dim=0).float()

    return schedule


def call_model(
    model: nn.Module, inputs: tuple, x: torch.Tensor, t: torch.Tensor,
    cond: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    ノイズを加えた画像, 時刻と条件を, 入力の名前でモデルに渡す関数

    Parameters
    ----------
    model: nn.Module
        ノイズを当てるモデル
    inputs: tuple
        (ノイズを加えた画像の入力の名前, 時刻の入力の名前, 条件の入力の
        名前か None)
    x: torch.Tensor
        ノイズを加えた画像
    t: torch.Tensor
        (バッチ,) の時刻
    cond: Optional[torch.Tensor] = None
        (バッチ, 条件の次元) の条件 (条件の無い生成は None)

    Returns
    ----------
    noise: torch.Tensor
        加えたノイズの予測 (形は x と同じ)
    """
    # ML-ModelControl の定義の入力の名前か, 仮のモデルの引数の名前
    values = {inputs[0]: x, inputs[1]: t}
    if cond is not None:
        values[inputs[2]] = cond
    noise = model(**values)

    return noise


def drop_condition(cond: torch.Tensor, rate: float) -> torch.Tensor:
    """
    決めた割合の行の条件を 0 のベクトルに置き換える関数

    Parameters
    ----------
    cond: torch.Tensor
        (バッチ, 条件の次元) の条件
    rate: float
        0 のベクトルにする行の割合 (config の diffusion.condition_drop)

    Returns
    ----------
    dropped: torch.Tensor
        条件を落とした行が 0 のベクトルの条件
    """
    # 行ごとに全体の乱数で選ぶ
    keep = torch.rand(len(cond), device=cond.device) >= rate
    dropped = cond * keep[:, None].to(cond.dtype)

    return dropped


def guided_noise(
    model: nn.Module, inputs: tuple, x: torch.Tensor, t: torch.Tensor,
    cond: Optional[torch.Tensor], guidance: float
) -> torch.Tensor:
    """
    条件ありと条件なしの予測を, ガイダンスの重みで混ぜる関数

    Parameters
    ----------
    model: nn.Module
        ノイズを当てるモデル
    inputs: tuple
        モデルの入力の名前
    x: torch.Tensor
        ノイズを加えた画像
    t: torch.Tensor
        (バッチ,) の時刻
    cond: Optional[torch.Tensor]
        (バッチ, 条件の次元) の条件 (条件の無い生成は None)
    guidance: float
        ガイダンスの重み w (0 なら条件ありの予測だけ)

    Returns
    ----------
    noise: torch.Tensor
        (1 + w) × 条件ありの予測 - w × 条件なし (0 のベクトル) の予測.
        条件の無い生成はそのままの予測
    """
    # 条件の無い生成と, 重み 0 は 1 回だけ呼ぶ
    noise = call_model(model, inputs, x, t, cond)
    if cond is None or guidance == 0:
        return noise
    free = call_model(model, inputs, x, t, torch.zeros_like(cond))
    noise = (1 + guidance) * noise - guidance * free

    return noise


def noise_loss(
    model: nn.Module, inputs: tuple, schedule: torch.Tensor,
    x0: torch.Tensor, generator: Optional[torch.Generator],
    cond: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    時刻とノイズを選んで画像にノイズを加え, 加えたノイズを当てた誤差を求める関数

    Parameters
    ----------
    model: nn.Module
        ノイズを当てるモデル
    inputs: tuple
        モデルの入力の名前 (ノイズを加えた画像, 時刻)
    schedule: torch.Tensor
        時刻ごとの累積の alpha
    x0: torch.Tensor
        (バッチ, チャンネル, 高さ, 幅) の元の画像 (データセットの値のまま)
    generator: Optional[torch.Generator]
        時刻とノイズを選ぶ乱数 (None なら全体の乱数)
    cond: Optional[torch.Tensor] = None
        (バッチ, 条件の次元) の条件 (条件の無い生成は None)

    Returns
    ----------
    loss: torch.Tensor
        予測したノイズと加えたノイズの平均二乗誤差
    """
    # 時刻ごとの混ぜ方で, 元の画像とノイズを一度に混ぜる
    count = len(x0)
    t = torch.randint(0, len(schedule), (count,), generator=generator)
    noise = torch.randn(x0.shape, generator=generator)
    t, noise = t.to(x0.device), noise.to(x0.device)
    alpha = schedule.to(x0.device)[t][:, None, None, None]
    x_t = alpha.sqrt() * x0 + (1 - alpha).sqrt() * noise
    if cond is not None:
        cond = cond.to(x0.device)
    loss = nn.MSELoss()(call_model(model, inputs, x_t, t, cond), noise)

    return loss


def start_noise(shape: list, count: int, seed: int) -> torch.Tensor:
    """
    作る画像の始まりのノイズを引く関数

    Parameters
    ----------
    shape: list
        1 件の形 (チャンネル, 高さ, 幅)
    count: int
        作る件数
    seed: int
        始まりのノイズの乱数の種

    Returns
    ----------
    noise: torch.Tensor
        (件数, チャンネル, 高さ, 幅) の cpu のノイズ
    """
    # 推論パッケージと同じく, 種の生成器から 1 件ずつ引く (先頭の件は件数に
    # よらず同じ)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.cat([torch.randn((1, *shape), generator=generator)
                       for _ in range(count)])

    return noise


@torch.no_grad()
def sample(
    model: nn.Module, inputs: tuple, schedule: torch.Tensor,
    noise: torch.Tensor, steps: int, cond: Optional[torch.Tensor] = None,
    guidance: float = 0.0
) -> torch.Tensor:
    """
    ノイズから DDIM のサンプリング (決まった道) で画像を作る関数

    Parameters
    ----------
    model: nn.Module
        ノイズを当てるモデル
    inputs: tuple
        モデルの入力の名前
    schedule: torch.Tensor
        時刻ごとの累積の alpha
    noise: torch.Tensor
        (件数, チャンネル, 高さ, 幅) の始まりのノイズ (start_noise)
    steps: int
        繰り返しの回数 (学習の時刻の数以下)
    cond: Optional[torch.Tensor] = None
        (件数, 条件の次元) の作る画像の条件 (条件の無い生成は None)
    guidance: float = 0.0
        ガイダンスの重み (guided_noise)

    Returns
    ----------
    x: torch.Tensor
        (件数, チャンネル, 高さ, 幅) の作った画像 (モデルのデバイス.
        データセットの値の尺度)
    """
    # ノイズをモデルのデバイスへ. 間引いた時刻 (大きい順) で, 見積もった元の
    # 画像から 1 つ前の時刻へ (推論パッケージの ddim の eta 0 と同じ道)
    model.eval()
    device = next(model.parameters(), torch.empty(0)).device
    x = noise.to(device)
    if cond is not None:
        cond = cond.to(device)
    times = torch.linspace(len(schedule) - 1, 0, steps).round().long()
    times = torch.unique_consecutive(times).tolist()
    for index, t in enumerate(times):
        now = float(schedule[t])
        before = (float(schedule[times[index + 1]])
                  if index + 1 < len(times) else 1.0)
        eps = guided_noise(model, inputs, x,
                           torch.full((len(x),), t, dtype=torch.long,
                                      device=device), cond, guidance)
        x0 = (x - math.sqrt(1 - now) * eps) / math.sqrt(now)
        x = math.sqrt(before) * x0 + math.sqrt(1 - before) * eps

    return x


def condition_vectors(
    dataset: Dataset, split: str
) -> Optional[torch.Tensor]:
    """
    データセットのクラスの目的の値を, 生成の条件のベクトルにする関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA の画像のデータセット (クラスの名前 classes を持つ)
    split: str
        train, valid, test のどれか

    Returns
    ----------
    cond: Optional[torch.Tensor]
        (件数, クラスの数) の float32 のワンホット. 目的の値が無いか,
        タスクが CONDITION_TASKS でなければ None (条件の無い生成)
    """
    # 目的の値の無いデータセットと, 値の目的の値は条件無し
    tensors = dataset.tensors(split)
    if dataset.info.get("task") not in CONDITION_TASKS or len(tensors) < 2:
        return None

    # 次元は分割によらずクラスの数 (main が classes の有無を先に確かめる)
    count = len(dataset.info["classes"])
    cond = torch.eye(count)[tensors[1].long()]

    return cond


def noise_inputs(spec: Optional[Path], conditional: bool) -> tuple:
    """
    モデルの入力の名前 (ノイズを加えた画像, 時刻, 条件) を決める関数

    Parameters
    ----------
    spec: Optional[Path]
        ML-ModelControl の定義 (無ければ None で, 仮のモデルの x, t, cond)
    conditional: bool
        データセットに条件 (目的の値) があるか

    Returns
    ----------
    names: tuple
        (ノイズを加えた画像の入力, 時刻の入力, 条件の入力か None). 定義
        では dtype が int64 の入力が時刻, 名前が COND_INPUT の入力が条件,
        残りの 1 つが画像

    Raises
    ----------
    ValueError
        入力の数か int64 の入力の数が合わないか, 条件の入力の有無が
        データセットと合わない場合
    """
    # 仮のモデルは引数の名前
    if spec is None:
        names = ("x", "t", COND_INPUT if conditional else None)
        return names

    # 条件の入力の有無をデータセットと比べる
    loaded = yaml.safe_load(spec.read_text(encoding="utf-8")) or {}
    entries = loaded.get("inputs") or {}
    if conditional and COND_INPUT not in entries:
        raise ValueError(
            "データセットにクラスの目的の値 (条件) があるので, 定義の入力に"
            f"条件のベクトル {COND_INPUT} を足してください (今は "
            f"{list(entries)})"
        )
    if not conditional and COND_INPUT in entries:
        raise ValueError(
            "データセットにクラスの目的の値が無いので, 定義の入力 "
            f"{COND_INPUT} に渡す条件がありません. 入力から除くか, クラスを"
            "目的変数にしたレシピでデータセットを書き出してください"
        )

    # 条件の他の 2 つ (画像と int64 の時刻)
    rest = {name: entry for name, entry in entries.items()
            if name != COND_INPUT}
    times = [name for name, entry in rest.items()
             if isinstance(entry, dict) and entry.get("dtype") == "int64"]
    if len(rest) != 2 or len(times) != 1:
        raise ValueError(
            f"定義の入力は {COND_INPUT} を除くと, ノイズを加えた画像と時刻 "
            f"(dtype: int64) の 2 つにしてください (今は {list(entries)})"
        )
    names = (next(name for name in rest if name != times[0]), times[0],
             COND_INPUT if conditional else None)

    return names


def condition_errors(spec: Path, condition: int) -> list[str]:
    """
    定義の条件の入力の形の最後の大きさを, データセットの条件の次元と比べる
    関数

    Parameters
    ----------
    spec: Path
        プロジェクトの定義 (条件の入力 COND_INPUT を持つ)
    condition: int
        データセットの条件の次元 (クラスならクラスの数)

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (形が無いか, 合えば空)
    """
    # 形を書いていない入力は見ない
    loaded = yaml.safe_load(spec.read_text(encoding="utf-8")) or {}
    entry = (loaded.get("inputs") or {}).get(COND_INPUT)
    shape = entry.get("shape") if isinstance(entry, dict) else None
    errors = []
    if isinstance(shape, list) and shape and shape[-1] != condition:
        errors.append(
            f"入力 {COND_INPUT} の最後の次元の大きさを条件の次元 "
            f"{condition} にしてください (今は {shape[-1]})"
        )

    return errors


def project_spec(cfg: Any) -> Optional[Path]:
    """
    config の model.spec の, プロジェクトの ML-ModelControl の定義を返す関数

    Parameters
    ----------
    cfg: Any
        config (model.spec に定義の場所. プロジェクトのディレクトリから)

    Returns
    ----------
    spec: Optional[Path]
        定義のファイル (場所を書いていないか, ファイルがまだ無ければ None)
    """
    # ML-CreateArchitecture で組んで保存するまでは無い
    spec = PROJECT_DIR / cfg.model.spec if cfg.model.spec else None
    if spec is not None and not spec.is_file():
        spec = None

    return spec


def spec_errors(spec: Optional[Path], condition: int) -> list[str]:
    """
    ML-ModelControl の定義のエラーを, 実験の出力先を作る前に確かめる関数

    Parameters
    ----------
    spec: Optional[Path]
        プロジェクトの定義 (無ければ None)
    condition: int
        データセットの条件の次元 (0 は条件無し)

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (定義が無いかエラーが無ければ空)
    """
    # 定義の無いうちは ML-ModelControl を読まない. 読めない定義もエラーと
    # して返る (例外にならない). 入力の名前も確かめる
    if spec is None:
        return []
    from ml_modelcontrol import validate
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]
    if not errors:
        try:
            noise_inputs(spec, condition > 0)
        except ValueError as error:
            errors.append(str(error))
    if not errors and condition:
        errors += condition_errors(spec, condition)

    return errors


def spec_file(
    spec: Optional[Path], experiment: Experiment
) -> tuple[Optional[Path], Optional[Path]]:
    """
    モデルを組み立てる ML-ModelControl の定義のファイルと, 定義の中の相対
    の参照 (外部の重みなど) の起点を返す関数

    Parameters
    ----------
    spec: Optional[Path]
        プロジェクトの定義 (無ければ None)
    experiment: Experiment
        実験 (ML-Found が実験にコピーした定義の場所 model_spec_path と, コピーした
        元の定義 model_spec_source)

    Returns
    ----------
    path: Optional[Path]
        ML-Found が実験にコピーした定義. コピーできなければプロジェクトの定義. 定義
        が無ければ None
    base_dir: Optional[Path]
        相対の参照の起点 (コピーなら元の定義のディレクトリ. 他は None)
    """
    # 定義が無いうちは仮のモデル
    if spec is None:
        return None, None

    # コピーの相対の参照は元の定義の場所から (コピーの隣には重みが無い)
    if experiment.model_spec_path is not None:
        path = Path(experiment.model_spec_path)
        base_dir = Path(experiment.model_spec_source).parent
        return path, base_dir

    # コピーが無ければ理由を通知して, プロジェクトの定義
    experiment.logger.warning(
        "モデルの定義を実験にコピーできなかったので, 学習のプロジェクトの定義から"
        "組み立てます (理由は source.yaml の model_spec の status)"
    )
    path = spec
    base_dir = None

    return path, base_dir


def make_model(
    shape: list, cfg: Any, spec: Optional[Path], base_dir: Optional[Path],
    condition: int
) -> nn.Module:
    """
    モデルを作る関数

    Parameters
    ----------
    shape: list
        1 件の画像の形 (チャンネル, 高さ, 幅)
    cfg: Any
        config (仮のモデルの幅と乱数の種)
    spec: Optional[Path]
        ML-ModelControl の定義のファイル (無ければ None)
    base_dir: Optional[Path]
        定義の中の相対の参照の起点 (None なら定義のディレクトリ)
    condition: int
        条件の次元 (仮のモデルに渡す. 0 は条件無し)

    Returns
    ----------
    model: nn.Module
        定義から組み立てたモデルか, 仮のモデル
    """
    # 定義があれば組み立て (定義の無いうちは ML-ModelControl を読まない)
    if spec is not None:
        from ml_modelcontrol import build_model
        model = build_model(spec, seed=cfg.experiment.seed,
                            base_dir=base_dir)
        return model
    model = PlaceholderModel(shape[0], cfg.model.width, condition)

    return model


def evaluate_test(
    trainer: DiffusionTrainer, tensors: tuple, cfg: Any,
    experiment: Experiment
) -> list[dict]:
    """
    テスト用の分割のノイズの予測の loss を記録する関数

    Parameters
    ----------
    trainer: DiffusionTrainer
        学習した後の Trainer
    tensors: tuple
        (テスト用の画像,) か, 条件のある場合は (テスト用の画像, 条件)
    cfg: Any
        config (バッチの大きさと乱数の種)
    experiment: Experiment
        実験 (train.log に記録する)

    Returns
    ----------
    rows: list[dict]
        loss (件数で重みを付けた平均) と件数 (rows) の 1 行
    """
    # 学習と同じ数え方を, 検証と別の決まった乱数で (条件は落とさない)
    model = trainer.model.cpu().eval()
    generator = torch.Generator().manual_seed(cfg.experiment.seed + 1)
    total = 0.0
    with torch.no_grad():
        for batch in DataLoader(TensorDataset(*tensors),
                                batch_size=cfg.data.batch_size):
            x0 = batch[0]
            cond = batch[1] if len(batch) > 1 else None
            loss = noise_loss(model, trainer.inputs, trainer.schedule, x0,
                              generator, cond)
            total += loss.item() * len(x0)
    count = len(tensors[0])
    rows = [{"loss": total / count, "rows": count}]
    experiment.logger.info(f"テスト用の loss: {rows[0]['loss']:.4f}")

    return rows


def save_samples(
    trainer: DiffusionTrainer, x_valid: torch.Tensor, shape: list, cfg: Any,
    experiment: Experiment
) -> None:
    """
    学習した後の重みで作った画像と, 見比べる検証用の本物の画像を見本に
    書く関数

    Parameters
    ----------
    trainer: DiffusionTrainer
        学習した後の Trainer
    x_valid: torch.Tensor
        検証用の画像
    shape: list
        1 件の形
    cfg: Any
        config (作る繰り返しの回数と乱数の種)
    experiment: Experiment
        実験 (samples/ に書く)

    Returns
    ----------
    None
    """
    # 推論パッケージと同じ種と回数で作り, 0 から 1 に収めて画像に. 条件の
    # ある場合は, i 件目を検証用の i 件目 (足りなければ頭から繰り返す) と
    # 同じ条件で作る
    model = trainer.model.cpu().eval()
    noise = start_noise(shape, SAMPLES, cfg.diffusion.sample_seed)
    picks = [index % len(x_valid) for index in range(SAMPLES)]
    cond = (None if trainer.real_cond is None
            else trainer.real_cond[picks])
    images = sample(model, trainer.inputs, trainer.schedule, noise,
                    cfg.diffusion.sample_steps, cond, trainer.guidance)
    for index, image in enumerate(images.clamp(0, 1)):
        same = ("" if cond is None
                else f". 条件は検証用の画像 {picks[index]} と同じ")
        save_sample(experiment, f"generated_{index}", image.numpy(),
                    kind="image", caption=f"作った画像 {index} (種 "
                    f"{cfg.diffusion.sample_seed} の {index} 件目{same})")
    for index in range(min(REAL_SAMPLES, len(x_valid))):
        save_sample(experiment, f"valid_{index}_real",
                    x_valid[index].numpy(), kind="image", split="valid",
                    caption=f"見比べる検証用の本物の画像 {index}")


def origin_error() -> Optional[str]:
    """
    入れた ML-Found が task.yaml の正解の出どころの値を書けるかを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    message: Optional[str]
        書けない場合の文, 書ける場合は None
    """
    # 出どころ self を知らない古い ML-Found では write_task が分かりにくい
    # エラーで止まるので, 出力先を作る前に確かめる
    message = None
    if ORIGIN_TYPE not in getattr(found_task, "ORIGIN_TYPES", ()):
        message = (
            f"このテンプレートは正解の出どころ {ORIGIN_TYPE} がある ML-Found が"
            "必要です. ML-Found を git の main に上げてから学習し直して"
            "ください"
        )

    return message


def make_inference(
    cfg: Any, spec: Optional[Path], shape: list, run_dir: Path,
    experiment: Experiment, conditional: bool
) -> None:
    """
    学習した重みから, 実験の中に ML-Inference のノイズだけの推論パッケージを作る関数

    Parameters
    ----------
    cfg: Any
        config (推論パッケージの名前と ddim の設定)
    spec: Optional[Path]
        ML-ModelControl の定義のファイル (無ければ None)
    shape: list
        1 件の形 (チャンネル, 高さ, 幅)
    run_dir: Path
        実験のディレクトリ
    experiment: Experiment
        実験 (train.log に記録する)
    conditional: bool
        条件を受けるモデルか

    Returns
    ----------
    None
    """
    # 仮のモデルは ML-ModelControl の定義が無いので推論パッケージにできない
    if spec is None:
        experiment.logger.info(
            "仮のモデル (PlaceholderModel) は ML-ModelControl の定義が無い"
            "ので, 推論パッケージを作りません. config の model.spec の場所に"
            "定義を置くと, 学習の後に作ります"
        )
        return

    # ノイズだけの推論パッケージは条件を渡せない
    if conditional:
        experiment.logger.info(
            "条件を受けるモデルの推論パッケージはまだ作れないので, 作りません"
            "."
        )
        return

    # 学習と同じノイズスケジュールの ddim で, データセットを持たない推論パッケージ (件数と
    # 種で作る)
    from ml_inference import make_bundle
    state, time, _ = noise_inputs(spec, False)
    procedure = {
        "name": "ddim", "steps": cfg.diffusion.sample_steps,
        "seed": cfg.diffusion.sample_seed,
        "options": {"train_steps": cfg.diffusion.train_steps,
                    "beta_start": cfg.diffusion.beta_start,
                    "beta_end": cfg.diffusion.beta_end, "eta": 0.0},
    }
    info = make_bundle(
        run_dir / "inference", spec, None, run_dir, role=ROLE, form=OUTPUT,
        inputs={state: {"source": "state"}, time: {"source": "time"}},
        output_options={"shape": list(shape)}, procedure=procedure,
        name=cfg.experiment.name
    )
    experiment.logger.info(
        "推論パッケージ (ノイズだけ): inference/ (件数と種で画像を作る. バージョン "
        f"{info['format_version']})"
    )
    for note in info["notes"]:
        experiment.logger.warning(f"推論パッケージの注意: {note}")


def main() -> None:
    """
    ML-EDA の画像のデータセットで拡散のモデルを学習し, テスト用の評価, 見本
    と推論パッケージを残す関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # config とデータセット (無ければ作り方の案内)
    cfg, diff = load_project_config(str(PROJECT_DIR))
    path = PROJECT_DIR / cfg.data.dataset
    if not (path / "dataset.yaml").is_file():
        print(f"{path} がありません. README の「次にすること」の 1 で, "
              "データセットを書き出してください")
        sys.exit(1)
    dataset: Dataset = load_dataset(path)
    if dataset.info.get("kind") != "image":
        print(f"{path} は画像のデータセットではありません (種類 "
              f"{dataset.info.get('kind')})")
        sys.exit(1)
    if "valid" not in dataset.frames:
        print("データセットに検証用の分割がありません. 最も良いモデルを選ぶ"
              "ために, 検証用の割合を 0 より大きくして書き出してください")
        sys.exit(1)

    # 画像 (データセットの 0 から 1 の値のまま学ぶ. 作る画像も同じ尺度) と,
    # 目的の値があれば条件. FID は共分散を求めるので, 数えるなら検証用の
    # 画像が 2 件以上必要
    if (dataset.info.get("task") in CONDITION_TASKS
            and not dataset.info.get("classes")):
        print("データセットの説明にクラスの名前 (classes) が無いので, 条件の"
              "次元を決められません. ML-EDA で書き出し直してください")
        sys.exit(1)
    x_train = dataset.tensors("train")[0]
    x_valid = dataset.tensors("valid")[0]
    c_train = condition_vectors(dataset, "train")
    c_valid = condition_vectors(dataset, "valid")
    conditional = c_train is not None
    shape = list(x_train.shape[1:])
    if COUNT_FID and len(x_valid) < 2:
        print("検証用の画像が 2 件より少ないので FID を数えられません. 検証用"
              "の割合を大きくして書き出してください")
        sys.exit(1)

    # 繰り返しの回数と, モデルの定義の確認 (エラーなら出力先を作る前に
    # 止まる)
    if not 1 <= cfg.diffusion.sample_steps <= cfg.diffusion.train_steps:
        print("config の diffusion.sample_steps は 1 から "
              f"diffusion.train_steps ({cfg.diffusion.train_steps}) に"
              f"してください (今は {cfg.diffusion.sample_steps})")
        sys.exit(1)
    if COUNT_FID and cfg.fid.features not in FID_FEATURES:
        print(f"config の fid.features は {' か '.join(FID_FEATURES)} に"
              f"してください (今は {cfg.fid.features})")
        sys.exit(1)
    if conditional and not (0 <= cfg.diffusion.condition_drop < 1
                            and cfg.diffusion.guidance >= 0):
        print("config の diffusion.condition_drop は 0 以上 1 未満, "
              "diffusion.guidance は 0 以上にしてください (今は "
              f"{cfg.diffusion.condition_drop} と {cfg.diffusion.guidance})")
        sys.exit(1)
    spec = project_spec(cfg)
    condition = 0 if c_train is None else c_train.shape[1]
    errors = spec_errors(spec, condition)
    if errors:
        print(f"{spec} の定義にエラーがあります. README の「次にすること」の "
              "2 で直してください")
        print("\\n".join(f"- {message}" for message in errors))
        sys.exit(1)

    # 入れた ML-Found が正解の出どころを書けるか
    origin = origin_error()
    if origin is not None:
        print(origin)
        sys.exit(1)

    # 何の実験か (役割, 出力の形, 作るもの, 作り方は問題の設定から.
    # 学習に使ったデータセットは場所と dataset.yaml の名前とバージョン (load_dataset
    # が読むバージョン 1). バージョン 1 は役割と出どころを持たず, パスで渡すと ML-Found
    # が止まるので辞書で渡す).
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
    write_task(experiment, {
        "role": ROLE, "output": OUTPUT, "what": PREDICT,
        "target": {"kind": TARGET_KIND, "origin": {"type": ORIGIN_TYPE}},
        "method": METHOD,
        "dataset": {"path": str(path), "name": dataset.info.get("name"),
                    "format_version": dataset.info.get("format_version")},
    })

    # 画像の件数と学習と検証の loader
    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}1 件の画像の形 (チャンネル, "
        f"高さ, 幅): {tuple(shape)}. 学習用 {len(x_train)} 件, 検証用 "
        f"{len(x_valid)} 件"
    )
    if conditional:
        experiment.logger.info(
            f"条件: データセットのクラス ({c_train.shape[1]} クラスの"
            "ワンホット). 学習では行の "
            f"{cfg.diffusion.condition_drop} の割合の条件を 0 のベクトルにし,"
            " 作るときは条件ありと条件なしの予測を重み "
            f"{cfg.diffusion.guidance} で混ぜます"
        )
    elif dataset.info.get("task") == "regression":
        experiment.logger.info(
            "データセットの目的の値は値 (regression) なので, 条件にせず, "
            "条件の無い生成で学びます (条件を落とした行の 0 のベクトルと, "
            "値が 0 の行を区別できないため)"
        )
    train = (x_train,) if c_train is None else (x_train, c_train)
    valid = (x_valid,) if c_valid is None else (x_valid, c_valid)
    train_loader = make_train_loader(TensorDataset(*train),
                                     cfg.data.batch_size)
    valid_loader = DataLoader(TensorDataset(*valid),
                              batch_size=cfg.data.batch_size)

    # モデルの組み立てと学習 (定義がまだ無ければ仮のモデル. 重みの指数
    # 移動平均は ML-Found の trainer.ema)
    spec, base_dir = spec_file(spec, experiment)
    if spec is None:
        experiment.logger.info(
            f"モデルの定義 ({cfg.model.spec or '場所なし'}) が無いので, "
            "仮のモデル (PlaceholderModel) で学習します. モデルの作成・選定の段階で組んだ定義を"
            "その場所に置くと, 定義のモデルで学習します"
        )
    model = make_model(shape, cfg, spec, base_dir, condition)
    trainer = DiffusionTrainer(model, experiment,
                               noise_inputs(spec, conditional),
                               make_schedule(cfg), x_valid, c_valid, cfg)
    trainer.fit(train_loader, valid_loader)

    # 実験だけで見直せるように, 問題の設定のコピー (元の問題の場所
    # origin も残る. モデルの定義は ML-Found が start_experiment でコピーする)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")

    # 結果の表示. 学習した後の重みは最良のモデルに戻した場合だけ最良の
    # エポック (select_best: false などは最後)
    best = trainer.final_weights == "best"
    epoch = trainer.checkpoint.best_epoch if best else trainer.epoch
    weights = "最良のモデル" if best else "最後のエポックの重み"
    print(f"保存先: {run_dir}")
    print(f"評価する重み: {weights} (エポック {epoch})")
    if best:
        print(f"ベストの {cfg.trainer.monitor}: "
              f"{trainer.checkpoint.best_value}")

    # テスト用の分割があれば, 学習した後の重みの loss を evaluations/ へ保存
    if "test" in dataset.frames:
        x_test = dataset.tensors("test")[0]
        c_test = condition_vectors(dataset, "test")
        tests = (x_test,) if c_test is None else (x_test, c_test)
        rows = evaluate_test(trainer, tests, cfg, experiment)
        save_evaluation(experiment, EVALUATION, rows, "test",
                        description=EVALUATION_TEXT.format(weights=weights),
                        epoch=epoch, better=EVALUATION_BETTER)
    else:
        experiment.logger.info("テスト用の分割が無いので, 評価しません")

    # 作った画像と本物の画像の見本 (ML-Dashboard の見本のタブ). 書けなく
    # ても学習の結果は残すので, 警告だけ
    try:
        save_samples(trainer, x_valid, shape, cfg, experiment)
    except ValueError as error:
        experiment.logger.warning(f"見本を書けません: {error}")

    # 実験の中にノイズだけの推論パッケージ (ML-ModelControl の定義がある場合
    # だけ)
    make_inference(cfg, spec, shape, run_dir, experiment, conditional)


if __name__ == "__main__":
    main()
'''

# config の基準 (ML-Found のプロジェクトの形)
GENERATE_CONFIG = Template('''# ML-Found が使う設定 (ML-Quest が問題から書き出したテンプレート)
$requires
experiment:
  name: $experiment
  seed: 0

optimizer:
  name: AdamW
  params:
    lr: 0.0002

trainer:
  epochs: 30
  grad_clip_norm: 1.0
  # 問題の「最良を選ぶ指標」(valid/loss はノイズの予測の loss. 検証は
  # 毎回同じ時刻とノイズで数える. valid/fid は作った画像の FID. どちらも
  # 小さいほど良い)
  monitor: $monitor
  mode: $mode
$valid_every  # 重みの指数移動平均. 検証, 最良のモデル, final_model.pt はこの重み.
  # 更新の回数 (エポック数 × 1 エポックのバッチ数) が 1 / (1 - decay) (0.995
  # なら 200) より十分多くなるようにする (少ないと初めの重みのまま)
  ema:
    decay: 0.995

# プロジェクト固有の設定
data:
  # ML-EDA の画像のデータセット (プロジェクトのディレクトリから)
  dataset: $dataset
  batch_size: 32

model:
  # ML-ModelControl の形のモデルの定義 (モデルの作成・選定の段階で組んで, この
  # 場所に保存する. 入力はノイズを加えた画像と int64 の時刻の 2 つ.
  # データセットにクラスの目的の値があれば, 条件のベクトル cond も足す)
  spec: models/model.yaml
  # spec のファイルが無いうちは train.py の仮のモデルで学習することの目印
  # (学習・評価の段階の学習の準備が読む. train.py は読まず, 仮のモデルを使うか
  # は spec のファイルがあるかで決まる)
  placeholder: true
  # 仮のモデルの中の幅 (時刻の正弦波の埋め込みの幅にも使うので偶数)
  width: 32

diffusion:
  # 線形のノイズスケジュール (学習の時刻の数と beta の始まりと終わり). train.py が
  # 同じ値を推論パッケージの ddim に書く
  train_steps: 1000
  beta_start: 0.0001
  beta_end: 0.02
  # 見本と推論パッケージの ddim の繰り返しの回数 (1 から train_steps) と,
  # 始まりのノイズの乱数の種
  sample_steps: 50
  sample_seed: 0
  # データセットにクラスの目的の値があるときの条件の入れ方
  # (classifier-free guidance). 学習で条件を 0 のベクトルにする行の割合と,
  # 作るときに条件ありと条件なしの予測を混ぜる重み w ((1 + w) × 条件あり
  # - w × 条件なし. 0 は条件ありの予測だけで, 大きいほど条件に沿うが
  # 多様さが減る). 目的の値が無ければ使わない
  condition_drop: 0.1
  guidance: 0.3
$fid_section''')

# 最良を選ぶ指標が FID のときの, 検証の間隔と FID の設定
GENERATE_FID_EVERY = '''  # 検証するエポックの間隔 (検証のたびに FID を数えるので間を空ける. 予定
  # の最後のエポックは必ず検証する)
  valid_every_n_epochs: 5
'''
GENERATE_FID_CONFIG = '''
fid:
  # 検証のたびに, 見本と同じ種と回数で検証用の画像と同じ件数を作り, 検証用
  # の画像との FID を数える. 特徴は inception (pytorch-fid の学習済みの
  # Inception. 初めて使うときに重み (約 91 MB) を取る) か pixels (画素を
  # そのまま並べたもの. 重みを取らずに動くことを確かめるだけで, 他の FID
  # と比べられない. 画素の次元の共分散を求めるので, 小さな画像の確認用)
  features: inception
  # Inception の特徴の次元 (64, 192, 768, 2048. 論文などの FID と比べる
  # のは 2048). FID は件数で偏るので, 比べる FID は同じ件数で数える
  dims: 2048
'''


def generation_origin(problem: dict) -> str:
    """
    画像と表の生成の task.yaml に書く, 正解の出どころの種類を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    origin: str
        ML-Found の正解の出どころの種類. 問題の設定の正解の出どころが
        自分自身 (self) なら self, 他は unknown
    """
    # 自分自身だけ ML-Found の種類に写せる (他は骨組みでは決められない)
    source = active_value(problem, f"{PART}.target.source")
    origin = "self" if source == "self" else "unknown"

    return origin


def origin_readme(problem: dict) -> str:
    """
    画像と表の生成の README に書く, ML-Found の要件の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    note: str
        出どころが self なら, その値を持つ ML-Found が要るという文 (頭に
        空白). 他は空の文字
    """
    # self は新しい ML-Found だけが持つ値
    note = ""
    if generation_origin(problem) == "self":
        note = (" ML-Found は task.yaml の正解の出どころ `self` があるもの "
                "(git の main) が必要な (古ければ学習の前に上げ方を示して"
                "止まる).")

    return note


def generate_script(problem: dict, literal: Callable) -> str:
    """
    問題の設定から, 画像の生成の拡散のモデルを学ぶスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    literal: Callable
        値を Python の式にする関数 (skeleton.literal)

    Returns
    ----------
    script: str
        train.py の中身
    """
    # 頭と学習の流れ (FID は最良を選ぶ指標が FID のときだけ数える)
    head = Template(GENERATE_HEAD).substitute(
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        method=literal(active_value(problem, f"{PART}.method")),
        origin_type=literal(generation_origin(problem)),
        count_fid=literal(
            active_value(problem, f"{PART}.evaluation.metric") == "fid"
        ),
        condition_tasks=literal(CONDITION_TASKS),
    )
    # train.log の初めの行の作るもの (空なら省く)
    made = ("作るもの: {PREDICT}. "
            if active_value(problem, f"{PART}.what") else "")
    script = head + Template(GENERATE_MAIN).substitute(predict_log=made)
    script = add_train_loader(script)

    return script


def generate_config(
    experiment: str, stages: dict, dataset: str, requires: str
) -> str:
    """
    画像の生成の config の基準を作る関数

    Parameters
    ----------
    experiment: str
        実験の名前
    stages: dict
        受け渡し
    dataset: str
        データセットの場所 (プロジェクトのディレクトリから)
    requires: str
        一番上の requires の行 (skeleton.requires_text)

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    # 監視は受け渡しの値 (valid/loss か valid/fid と min). FID のときだけ
    # 検証の間隔と FID の設定
    training = stages["training"]
    fid = training["monitor"] == FID_MONITOR
    text = GENERATE_CONFIG.substitute(
        experiment=json.dumps(experiment, ensure_ascii=False),
        monitor=training["monitor"], mode=training["mode"],
        dataset=json.dumps(dataset, ensure_ascii=False), requires=requires,
        valid_every=GENERATE_FID_EVERY if fid else "",
        fid_section=GENERATE_FID_CONFIG if fid else "",
    )

    return text


def generate_readme(
    problem: dict, stages: dict, dataset: str, raw: Optional[str]
) -> str:
    """
    画像の生成のプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    dataset: str
        データセットの場所 (プロジェクトのディレクトリから)
    raw: Optional[str]
        写した元の画像のディレクトリの場所 (プロジェクトのディレクトリから.
        入れていなければ None)

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # ML-Found の要件 (正解の出どころが self なら)
    origin_note = origin_readme(problem)

    # 筋道の要約
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, "
             "ML-Found の学習のプロジェクトのテンプレート (ML-EDA の画像のデータセットで, "
             "拡散のモデルを学ぶ. データセットにクラスの目的の値があれば, それを"
             "条件にして作る).", "", "## 課題から行動まで", ""]
    lines += [f"- {sentence}" for sentence in describe(problem)]

    # 1 から 4. データ, モデル, 学習, 推論 (FID は最良を選ぶ指標が FID の
    # ときだけ)
    monitor = stages["training"]["monitor"]
    fid = monitor == FID_MONITOR
    fid_text = (
        "検証は `trainer.valid_every_n_epochs` (既定 5) ごとと最後のエポック"
        "で, loss (`valid/loss`. 毎回同じ時刻とノイズで数える) と, 見本と同じ"
        "種と回数で検証用の画像と同じ件数を作った FID (`valid/fid`. 作った"
        "画像と検証用の画像の分布の近さ. 小さいほど良い) を `history.csv` "
        "に残す. FID の特徴は ML-Found の追加の依存 `fid` (pytorch-fid) の "
        "Inception で, 初めて使うときに学習済みの重み (約 91 MB) を取る "
        "(ネットワークの無い計算機には, 一度取った PyTorch のキャッシュを"
        "コピーする). FID は件数で偏るので, 比べる FID は同じ件数で数え, 件数は"
        "特徴の次元 (`fid.dims`. 既定 2048) より多くする (少ないと目安に"
        "とどまる). `fid.features: pixels` は画素をそのまま特徴にして重みを"
        "取らずに動くことを確かめるだけのもので, 画素の次元の共分散を求める"
        "ので小さな画像の確認用 (大きな画像では重い). "
    )
    lines += [
        "", "## 次にすること", "",
        "学習する環境には ML-EDA, ML-Found, ML-ModelControl, ML-Inference を"
        " 入れる (config の `requires` の機能. 足りなければ学習の前に入れ方を"
        "示して止まる. ML-ModelControl と ML-Inference は定義を置くと使う)."
        + origin_note, "",
        "1. **データの分析** (ML-EDA): 画像のフォルダを "
        "ML-EDA の `image_folder` で読み, 目的変数の無いレシピ (`task: none`."
        " `recipe_from` のテンプレート) でこのフォルダの `" + dataset + "` に"
        "書き出す. 検証用の分割は必ず作る. 画像の大きさがそろわないなら, "
        "1 件ごとの前処理 (`item_steps`) に `resize` (`width`, `height`) を足して"
        "そろえる. チャンネルの数 (灰色と色付き) がそろわないなら, "
        "`grayscale` (1 チャンネル) か `rgb` (3 チャンネル) を足してそろえる"
        " (どちらもそろわないまま ML-EDA は書き出さない). クラスを指定して"
        "作るなら, クラス (サブフォルダの名前など) を目的変数にした "
        "`task: classification` のレシピで書き出すと, クラスのワンホットが"
        "条件になる (値の目的変数 `task: regression` は条件にしない)"
        + (f". 入れた画像はこのフォルダの `{raw}` にコピーした" if raw
           else ""),
        "2. **モデルの作成・選定** (ML-ModelControl): モデルの作成・選定の段階で組んだ定義を"
        ", config の `model.spec` の場所"
        " (`models/model.yaml`) に保存する. 入力はノイズを加えた画像 ((バッチ, "
        "チャンネル, 高さ, 幅) の float32) と時刻 ((バッチ,) の int64. "
        "`dtype: int64` の入力を時刻とみなす) の 2 つ, 出力は画像と同じ形の"
        "加えたノイズの予測. データセットにクラスの目的の値があれば, 入力に"
        "条件のベクトル `cond` ((バッチ, クラスの数) の float32 のワンホット) "
        "を足す (ML-ModelControl の同梱の例 `conditional_diffusion_"
        "denoiser` と同じ名前). 時刻の埋め込みは `op.SinusoidalEmbedding`. 定義"
        "が無いうちは, `train.py` の `PlaceholderModel` (目印 TODO. 動くことを"
        "確かめるだけの小さなモデル) で学習する (config の "
        "`model.placeholder: true` がその目印)",
        "3. **学習・評価** (ML-Found): `python train.py`. 画像は"
        "データセットの 0 から 1 の値のまま, 線形のノイズスケジュール (config の "
        "`diffusion`) でノイズを加え, 加えたノイズを当てる (平均二乗誤差). "
        "条件のある場合は, 学習で `diffusion.condition_drop` (既定 0.1) の"
        "割合の行の条件を 0 のベクトルにし, 作るときは条件ありと条件なしの"
        "予測を `diffusion.guidance` (既定 0.3) の重みで混ぜる "
        "(classifier-free guidance). 見本の i 件目は検証用の画像 i と同じ"
        "条件で作る. "
        "重みの指数移動平均 (`trainer.ema.decay`. 既定 0.995) の重みで検証"
        "し (更新の回数 (エポック数 × 1 エポックのバッチ数) が "
        "1 / (1 - decay) より十分多くなるようにする. 少ないと初めの重みの"
        "ままで, loss がほとんど動かない), 検証用の "
        f"`{monitor}` が最も良いモデルを選ぶ. "
        + (fid_text if fid else "loss (`valid/loss`) は毎回同じ時刻とノイズで"
           "数える. 作った画像の FID は最良を選ぶ指標に FID を選んで書き"
           "出したときだけ数える. ")
        + "結果は `outputs/<実験の名前>/<日付>/<時刻>/` に残る (`task.yaml`, "
        "テスト用の分割があればテスト用の loss の `evaluations/`, 作った画像 "
        "8 件と見比べる検証用の本物の画像 4 件の見本 `samples/`). loss と "
        "FID は今のやり方で数えられないので, 今のやり方とは比べない",
        "4. **推論** (ML-Inference): `model.spec` の場所に定義を"
        "置いて学習すると, `train.py` が学習の後に実験の中の `inference/` "
        "にノイズだけの推論パッケージ (バージョン 5. データセットが無く, 件数と種で"
        "画像を作る. 手順は学習と同じノイズスケジュールの `ddim`) を作る. 推論の段階でその"
        " `inference/` を登録し, 件数と種を渡すと画像が返る (値は"
        "データセットと同じ 0 から 1 の尺度で, 外に出ることもある). 仮の"
        "モデル (`PlaceholderModel`) は定義が無いので推論パッケージを作らない. "
        "条件を受けるモデルの推論パッケージはまだ作らない",
        "", "`train.py` の目印 (TODO) の所 (モデルなど) は書き足す. 問題を"
        "変えたら, 書き出し直すか手で直す.", "",
    ]
    text = "\n".join(lines)

    return text
