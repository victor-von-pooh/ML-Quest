import json
from string import Template
from typing import Callable, Optional

from ml_quest.handoff import describe
from ml_quest.loaders import add_train_loader
from ml_quest.names import GROUP_STABILITY_NAMES
from ml_quest.model_names import (
    EMBEDDING_OUTPUT, FEATURE_INPUT, SIMILARITY_OUTPUT
)
from ml_quest.problem import active_value, get_value
from ml_quest.questions import (
    GROUP_ASSIGNED, GROUP_STABILITIES, GROUP_TAKEN, PART
)

# 学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の機能の名前
# (表は ML-EDA の読み方で読む. config の model.spec の定義が無いうちは
# ml_modelcontrol と ml_inference を読まない)
GROUP_LIBRARIES = ["eda", "modelcontrol", "inference"]

# 書き出していないときの, 群を作る表の場所 (プロジェクトのディレクトリから)
GROUP_DATASET = "outputs/rows.csv"

# 無作為に分ける, 検証用の行の割合の既定 (config の data.valid)
GROUP_VALID = 0.2

# spec のファイルが無いときの, 仮のモデルで学習することの目印 (config の
# model.placeholder)
GROUP_PLACEHOLDER = """  # spec のファイルが無いうちは train.py の仮のモデルで学習することの目印
  # (学習・評価の段階の学習の準備が読む. train.py は読まず, 仮のモデルを使うか
  # は spec のファイルがあるかで決まる)
  placeholder: true
"""

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字は JSON の文字列で埋め込み
GROUP_HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

1 行が 1 つの対象の表で, 行の特徴から埋め込みを作るエンコーダーを対照学習
(同じ行の 2 通りの崩し方の埋め込みを近づける) で学び, 埋め込みを k-means
でグループに分けて, グループの安定性とグループの要約を残すテンプレートなので, 目印 (TODO) の所を
書き足す
"""
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from ml_eda import load_data
from ml_found import (
    Experiment, Trainer, load_project_config, save_evaluation,
    start_experiment, write_task
)
from ml_found.experiment import task as found_task

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, まとめるもの
PROBLEM_NAME = $name
PREDICT = $predict

# task.yaml の役割, 出力の形と作り方 (問題の設定の答え)
ROLE = "group"
OUTPUT = "cluster"
METHOD = $method

# task.yaml の正解の出どころ. クラスタリングは正解を使わずに学ぶので none
# (正解が無い). 書かないと既定の unknown (分からない) になる
ORIGIN_TYPE = "none"

# 表の読み方 (問題の手元のデータの読み方. ML-EDA の load_data に
# 渡す. None は ML-EDA の推定)
LOADER = $loader
OPTIONS = $options

# モデルの入力と出力の名前 (ML-ModelControl の同梱の例 contrastive_encoder
# と同じ)
FEATURE_INPUT = $feature_input
EMBEDDING_OUTPUT = $embedding_output
SIMILARITY_OUTPUT = $similarity_output

# 種類の列の, 欠損値の呼び方
MISSING = "(欠損)"

# グループを作る列にできない名前 (グループの要約のキーと, ML-EDA の 1 件の決まったキー.
# ML-EDA のグループの要約が受け付けない名前と同じ) と, 行を見分ける列にできない
# 名前 (グループの割り当ての表の他の列)
TAKEN_COLUMNS = $taken_columns
ASSIGNED_COLUMNS = $assigned_columns

# グループの安定性の数え方の名前
STABILITY_NAMES = $stability_names

# 行ごとのグループの割り当てと, 列のエンコードとグループの中心 (実験のディレクトリの中)
ASSIGNMENT_FILE = "group_assignments.csv"
CENTERS_FILE = "group_centers.json"

# グループの安定性とグループの要約の評価の名前 (evaluations/<名前>.json), 説明, 向き
STABILITY = "group_stability"
STABILITY_TEXT = (
    "全ての行のグループと、学習用の行で作り直したグループ ({method}、{repeats} 回) の"
    "一致 "
    "(調整ランド指数 (ARI) の平均 ari と最も低い値 ari_min。1 は同じグループ、0 は偶然"
    "と同じ) と、全ての行のシルエット係数 (グループのまとまり。それぞれのグループを"
    "作った空間で数える) ({weights})。_baseline は列の特徴をそのまま "
    "k-means で分けた値、_diff はモデル − そのままで、大きいほど良い。"
)
STABILITY_BETTER = {"ari": "higher", "ari_min": "higher",
                    "silhouette": "higher"}
SUMMARY = "group_summary"
SUMMARY_TEXT = (
    "グループごとの行の数 (rows)、割合 (share)、作り直したときのグループの一致 "
    "(stability。作り直したグループのうち最も重なるグループとの Jaccard 係数の平均) と、"
    "グループを作った列の、数の列は平均、種類の列は最も多い値と割合 ({weights}。"
    " 最後の行は全ての行)。"
)
SUMMARY_BETTER = {"stability": "higher"}

# 比べる相手の名前
BASELINE_NAME = "列の特徴をそのまま k-means で分けたグループ"
'''

# k-means, シルエット係数, 調整ランド指数, 群ごとの安定性, 群の安定性の作り直し,
# 比べる相手と並べる行, 群の設定の確認
GROUP_CLUSTER = '''
def assign(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    点を最も近いグループの中心に割り当てる関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 幅) の点
    centers: np.ndarray
        (グループの数, 幅) のグループの中心

    Returns
    ----------
    labels: np.ndarray
        (件数,) のグループの番号
    """
    # 二乗距離を内積で求める
    points = np.asarray(points, dtype=np.float64)
    distance = ((points ** 2).sum(1)[:, None] - 2 * points @ centers.T
                + (centers ** 2).sum(1)[None, :])
    labels = distance.argmin(1)

    return labels


def kmeans(
    points: np.ndarray, k: int, rng: np.random.Generator, iterations: int,
    inits: int = 1
) -> np.ndarray:
    """
    中心の置き方を変えて k-means を繰り返し, グループの中心までの二乗距離の和が
    最も小さいグループの中心を返す関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 幅) の点
    k: int
        グループの数
    rng: np.random.Generator
        中心の初めの置き方の乱数
    iterations: int
        Lloyd 法の繰り返しの上限
    inits: int = 1
        中心の置き方を変える回数

    Returns
    ----------
    centers: np.ndarray
        (グループの数, 幅) のグループの中心
    """
    # 悪い置き方から始めた局所解を避ける
    points = np.asarray(points, dtype=np.float64)
    best, smallest = None, np.inf
    for _ in range(max(int(inits), 1)):
        centers = kmeans_once(points, k, rng, iterations)
        inertia = ((points - centers[assign(points, centers)]) ** 2).sum()
        if inertia < smallest:
            best, smallest = centers, inertia

    return best


def kmeans_once(
    points: np.ndarray, k: int, rng: np.random.Generator, iterations: int
) -> np.ndarray:
    """
    k-means++ で中心を置き, Lloyd 法でグループの中心を求める関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 幅) の点
    k: int
        グループの数
    rng: np.random.Generator
        中心の初めの置き方の乱数
    iterations: int
        Lloyd 法の繰り返しの上限

    Returns
    ----------
    centers: np.ndarray
        (グループの数, 幅) のグループの中心 (点の無いグループの中心は動かさない)
    """
    # k-means++ (近い中心から遠い点ほど選ばれやすい)
    points = np.asarray(points, dtype=np.float64)
    first = int(rng.integers(len(points)))
    chosen = [points[first]]
    closest = ((points - points[first]) ** 2).sum(1)
    for _ in range(1, k):
        total = closest.sum()
        index = (int(rng.choice(len(points), p=closest / total))
                 if total > 0 else int(rng.integers(len(points))))
        chosen.append(points[index])
        closest = np.minimum(closest, ((points - points[index]) ** 2).sum(1))
    centers = np.stack(chosen)

    # 割り当てとグループの平均を, 中心が動かなくなるまで
    for _ in range(iterations):
        labels = assign(points, centers)
        moved = centers.copy()
        for group in range(k):
            members = points[labels == group]
            if len(members):
                moved[group] = members.mean(0)
        if np.allclose(moved, centers):
            break
        centers = moved

    return centers


def silhouette(
    points: np.ndarray, labels: np.ndarray, size: int,
    rng: np.random.Generator
) -> float:
    """
    グループのシルエット係数 (グループのまとまり) を数える関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 幅) の点
    labels: np.ndarray
        (件数,) のグループの番号
    size: int
        数える点の数の上限 (多ければ無作為に選ぶ. 距離の表が点の数の二乗の
        大きさのため)
    rng: np.random.Generator
        点を選ぶ乱数

    Returns
    ----------
    score: float
        -1 から 1 (大きいほどグループがまとまり, 他のグループと離れている. グループが 1 つ
        なら 0. 1 点だけのグループの点は 0)
    """
    # 点を選び, 全ての組の距離
    points = np.asarray(points, dtype=np.float64)
    if len(points) > size:
        picked = rng.choice(len(points), size, replace=False)
        points, labels = points[picked], labels[picked]
    groups = np.unique(labels)
    if len(groups) < 2:
        return 0.0
    squared = (points ** 2).sum(1)
    distance = np.sqrt(np.maximum(
        squared[:, None] - 2 * points @ points.T + squared[None, :], 0.0
    ))

    # 自分のグループの他の点までの平均 a と, 最も近い他のグループの点までの平均 b
    member = labels[:, None] == groups[None, :]
    sums = distance @ member
    counts = member.sum(0)
    own = member.argmax(1)
    rows = np.arange(len(points))
    a = sums[rows, own] / np.maximum(counts[own] - 1, 1)
    other = sums / counts
    other[rows, own] = np.inf
    b = other.min(1)
    scores = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    scores[counts[own] == 1] = 0.0
    score = float(scores.mean())

    return score


def adjusted_rand(first: np.ndarray, second: np.ndarray) -> float:
    """
    2 つのグループの割り当ての一致を調整ランド指数 (ARI) で数える関数

    Parameters
    ----------
    first: np.ndarray
        (件数,) のグループの番号
    second: np.ndarray
        (件数,) のグループの番号 (番号の付け方は first と違ってよい)

    Returns
    ----------
    score: float
        1 は同じグループ, 0 は偶然と同じ (負もある)
    """
    # グループの組の表からの, 同じグループに入る組の数え上げ
    first = np.unique(first, return_inverse=True)[1]
    second = np.unique(second, return_inverse=True)[1]
    table = np.zeros((first.max() + 1, second.max() + 1))
    np.add.at(table, (first, second), 1)
    pairs = (table * (table - 1) / 2).sum()
    rows = (table.sum(1) * (table.sum(1) - 1) / 2).sum()
    columns = (table.sum(0) * (table.sum(0) - 1) / 2).sum()
    total = len(first) * (len(first) - 1) / 2
    expected = rows * columns / total if total else 0.0
    top = (rows + columns) / 2
    score = 1.0 if top == expected else float(
        (pairs - expected) / (top - expected)
    )

    return score


def group_jaccard(
    labels: np.ndarray, again: np.ndarray, k: int
) -> np.ndarray:
    """
    グループごとに, 作り直したグループのうち最も重なるグループとの Jaccard 係数を数える関数

    Parameters
    ----------
    labels: np.ndarray
        (件数,) の元のグループの番号
    again: np.ndarray
        (件数,) の作り直したグループの番号
    k: int
        グループの数

    Returns
    ----------
    scores: np.ndarray
        (グループの数,) の 0 から 1 (行の無いグループは NaN)
    """
    # 元のグループと作り直したグループの, 共通の行と合わせた行の数の比の最も大きい値
    scores = np.full(k, np.nan)
    for group in range(k):
        members = labels == group
        if not members.any():
            continue
        scores[group] = max(
            (members & (again == other)).sum()
            / (members | (again == other)).sum()
            for other in np.unique(again)
        )

    return scores


def stability(
    points: np.ndarray, train: np.ndarray, labels: np.ndarray, cfg: Any
) -> dict:
    """
    学習用の行でグループを作り直し, 全ての行のグループとの一致を数える関数

    Parameters
    ----------
    points: np.ndarray
        (全ての行の数, 幅) の点
    train: np.ndarray
        学習用の行の番号
    labels: np.ndarray
        (全ての行の数,) の元のグループの番号
    cfg: Any
        config (group.stability, repeats, fraction, k, iterations と
        乱数の種)

    Returns
    ----------
    found: dict
        ari (調整ランド指数 (ARI) の平均), ari_min (最も低い値), jaccard (グループごと
        の Jaccard 係数の平均. 行の無いグループは NaN)
    """
    # 作り直すたびに別の種. 標本を変えるなら学習用の行の一部を引き直す
    scores, overlaps = [], []
    for repeat in range(cfg.group.repeats):
        rng = np.random.default_rng(cfg.experiment.seed + 1 + repeat)
        rows = train
        if cfg.group.stability == "sample":
            size = max(cfg.group.k, int(len(train) * cfg.group.fraction))
            rows = rng.choice(train, size, replace=False)
        centers = kmeans(points[rows], cfg.group.k, rng,
                         cfg.group.iterations, cfg.group.inits)
        again = assign(points, centers)
        scores.append(adjusted_rand(labels, again))
        overlaps.append(group_jaccard(labels, again, cfg.group.k))
    overlaps = np.array(overlaps)
    jaccard = np.array([
        column[~np.isnan(column)].mean() if (~np.isnan(column)).any()
        else np.nan for column in overlaps.T
    ])
    found = {"ari": float(np.mean(scores)), "ari_min": float(np.min(scores)),
             "jaccard": jaccard}

    return found


def compare_row(found: dict, base: dict, cfg: Any) -> dict:
    """
    グループの安定性とまとまりを, 比べる相手 (埋め込む前の値をそのまま分けた
    グループ) と並べた 1 行にする関数

    Parameters
    ----------
    found: dict
        埋め込みのグループの ari, ari_min, silhouette
    base: dict
        比べる相手のグループの ari, ari_min, silhouette
    cfg: Any
        config (グループの数と安定性の数え方)

    Returns
    ----------
    row: dict
        k, method, repeats と, 指標ごとの値, _baseline と _diff
    """
    # 差は埋め込み − そのまま
    row: dict = {"k": int(cfg.group.k), "method": str(cfg.group.stability),
                 "repeats": int(cfg.group.repeats)}
    for name in ("ari", "ari_min", "silhouette"):
        row[name] = found[name]
        row[f"{name}_baseline"] = base[name]
        row[f"{name}_diff"] = found[name] - base[name]

    return row


def check_config(cfg: Any) -> Optional[str]:
    """
    config のグループの設定のエラーを返す関数

    Parameters
    ----------
    cfg: Any
        config (group)

    Returns
    ----------
    message: Optional[str]
        エラーメッセージ (無ければ None)
    """
    # グループの数は 2 以上の整数, 作り直しは 1 回以上, 数え方は名前の中から
    group = cfg.group
    message = None
    if not isinstance(group.k, int) or isinstance(group.k, bool) or (
        group.k < 2
    ):
        message = (f"config の group.k は 2 以上の整数にしてください (今は "
                   f"{group.k})")
    elif not isinstance(group.repeats, int) or group.repeats < 1:
        message = ("config の group.repeats は 1 以上の整数にしてください "
                   f"(今は {group.repeats})")
    elif group.stability not in STABILITY_NAMES:
        message = (f"config の group.stability は "
                   f"{' か '.join(STABILITY_NAMES)} にしてください (今は "
                   f"{group.stability})")
    elif not 0 < group.fraction <= 1:
        message = ("config の group.fraction は 0 より大きく 1 以下にして"
                   "ください")

    return message
'''

# 符号化器の部品, 表の符号化, Trainer, 学習の流れ (k-means と安定性は
# GROUP_CLUSTER)
GROUP_MAIN = '''

class PlaceholderModel(nn.Module):
    def __init__(self, features: int, width: int):
        # 親クラスのコンストラクタを呼び出す
        super(PlaceholderModel, self).__init__()

        # エンコード後の列数と, 埋め込みの幅を保存
        self.features = features
        self.width = width

        # TODO: 課題に合うモデルに置き換える. 今は動くことを確かめるための,
        # 全結合 2 段のエンコーダー
        self.fc1 = nn.Linear(self.features, self.width * 2)
        self.fc2 = nn.Linear(self.width * 2, self.width)

        # 活性化関数の定義
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> dict:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, エンコード後の列数) の行の特徴

        Returns
        ----------
        outputs: dict
            embedding (L2 正規化した埋め込み) と similarity (全ての組の
            内積の 10 倍)
        """
        # 埋め込みの L2 正規化と, 温度 0.1 で割った全ての組の内積
        h = self.fc2(self.relu(self.fc1(x)))
        e = h / h.norm(dim=1, keepdim=True).clamp_min(1e-12)
        outputs = {EMBEDDING_OUTPUT: e, SIMILARITY_OUTPUT: e @ e.T * 10.0}

        return outputs


class GroupTrainer(Trainer):
    def __init__(
        self, model: nn.Module, experiment: Experiment,
        features: torch.Tensor, valid: torch.Tensor, columns: torch.Tensor,
        cfg: Any
    ):
        # 親クラスのコンストラクタを呼び出す (step を上書きするので
        # step_fn は None)
        super(GroupTrainer, self).__init__(model, experiment, None)

        # 学習用と検証用の行の特徴 (崩すときに値を借りる行と, グループを作る行),
        # 特徴ごとの元の列の番号, グループの設定, 埋め込みを求めるまとまりの
        # 大きさ, 乱数の種を保存
        self.features = features
        self.valid = valid
        self.columns = columns
        self.group = cfg.group
        self.batch_size = cfg.data.batch_size
        self.seed = cfg.experiment.seed
        self.generator: Optional[torch.Generator] = None

        # 同じ行の 2 つの崩し方を正解にする交差エントロピー
        self.criterion = nn.CrossEntropyLoss()

    def on_epoch_start(self, phase: str) -> None:
        """
        検証の崩し方を, エポックごとに同じにする関数

        Parameters
        ----------
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        None
        """
        # 検証は同じ種の乱数 (loss をエポックの間で比べられるように)
        self.generator = (torch.Generator().manual_seed(self.seed)
                          if phase != "train" else None)

    def step(self, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の, 対照学習の loss を求める関数

        Parameters
        ----------
        batch: tuple
            (行の特徴,)
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            同じ行の 2 つの崩し方を当てる交差エントロピー (loss)
        """
        # 学習は学習しているモデル, 検証は評価のモデル (EMA があれば EMA)
        (x,) = batch
        model = self.model if phase == "train" else self.eval_model()
        rate = self.group.corruption
        views = torch.cat([
            corrupt(x, self.features, self.columns, rate, self.generator),
            corrupt(x, self.features, self.columns, rate, self.generator)
        ])
        similarity = encode(model, views)[SIMILARITY_OUTPUT]

        # 自分自身との類似度は隠し, i 番目の正解は同じ行のもう一方
        count = len(x)
        same = torch.eye(2 * count, dtype=torch.bool,
                         device=similarity.device)
        similarity = similarity.masked_fill(same, -1e9)
        target = (torch.arange(2 * count, device=similarity.device)
                  + count) % (2 * count)
        outputs = {"loss": self.criterion(similarity, target)}

        return outputs

    def on_epoch_end(self, phase: str) -> dict:
        """
        検証のときに, 検証用の行の埋め込みのグループのシルエット係数を数える関数

        Parameters
        ----------
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        metrics: dict
            検証なら silhouette (valid/silhouette として記録. 大きいほど
            良い). 他は空
        """
        # 学習用の行の埋め込みによるグループの中心と, 検証用の行の割り当て
        if phase != "valid":
            return {}
        model = self.eval_model()
        train = embed(model, self.features, self.batch_size)
        valid = embed(model, self.valid, self.batch_size)
        rng = np.random.default_rng(self.seed)
        centers = kmeans(train, self.group.k, rng, self.group.iterations,
                         self.group.inits)
        labels = assign(valid, centers)
        metrics = {"silhouette": silhouette(valid, labels, self.group.sample,
                                            rng)}

        return metrics


def corrupt(
    x: torch.Tensor, pool: torch.Tensor, columns: torch.Tensor, rate: float,
    generator: Optional[torch.Generator]
) -> torch.Tensor:
    """
    グループを作る列の一部を, 他の行の同じ列の値に置き換えて崩す関数

    Parameters
    ----------
    x: torch.Tensor
        (件数, エンコード後の列数) の行の特徴
    pool: torch.Tensor
        値を借りる行の特徴 (学習用の行)
    columns: torch.Tensor
        (エンコード後の列数,) の, 特徴ごとの元の列の番号 (feature_columns)
    rate: float
        置き換える列の割合
    generator: Optional[torch.Generator]
        乱数 (None なら torch の乱数)

    Returns
    ----------
    view: torch.Tensor
        崩した行の特徴 (x と同じデバイス)
    """
    # TODO: 課題に合う崩し方 (数の列にノイズを足すなど) に置き換えられる.
    # 元の列ごとの, 学習用の無作為な行の値による置き換え (種類の列の 0 と 1
    # の列の組は同じ行から借り, どの行にも無い組を作らない)
    count = int(columns.max()) + 1
    rows = torch.randint(len(pool), (len(x), count),
                         generator=generator)[:, columns]
    places = torch.arange(x.shape[1]).expand_as(rows)
    borrowed = pool[rows, places].to(x.device)
    mask = (torch.rand((len(x), count), generator=generator)
            < rate)[:, columns]
    view = torch.where(mask.to(x.device), borrowed, x)

    return view


def encode(model: nn.Module, x: torch.Tensor) -> Any:
    """
    行の特徴を, 入力の名前でモデルに渡して出力を返す関数

    Parameters
    ----------
    model: nn.Module
        エンコーダー
    x: torch.Tensor
        (件数, エンコード後の列数) の行の特徴

    Returns
    ----------
    outputs: Any
        出力の名前の辞書 (embedding と similarity)
    """
    # ML-ModelControl の定義も仮のモデルも入力の名前で渡す
    outputs = model(**{FEATURE_INPUT: x})

    return outputs


def embed(model: nn.Module, x: torch.Tensor, batch_size: int) -> np.ndarray:
    """
    行の特徴の埋め込みを, まとまりごとに求める関数

    Parameters
    ----------
    model: nn.Module
        エンコーダー
    x: torch.Tensor
        (件数, エンコード後の列数) の行の特徴
    batch_size: int
        1 回に渡す行の数

    Returns
    ----------
    points: np.ndarray
        (件数, 埋め込みの幅) の float64
    """
    # 学習の切り替えは Trainer がする (検証の後は学習のエポックに戻る)
    device = next(model.parameters()).device
    parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            chunk = x[start:start + batch_size].to(device)
            parts.append(encode(model, chunk)[EMBEDDING_OUTPUT].cpu())
    points = torch.cat(parts).double().numpy()

    return points

''' + GROUP_CLUSTER + '''

def category_text(value: Any) -> str:
    """
    種類の列の値を, エンコードに使う文字にする関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    text: str
        文字 (欠損値は MISSING)
    """
    # 欠損値も 1 つの種類にする
    text = MISSING if pd.isna(value) else str(value)

    return text


def is_number(column: pd.Series) -> bool:
    """
    列を数の列としてエンコードするかを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    number: bool
        数の列 (真偽値の列は種類の列にする)
    """
    # 真偽値は 2 つの種類
    number = (pd.api.types.is_numeric_dtype(column)
              and not pd.api.types.is_bool_dtype(column))

    return number


def make_encoding(frame: pd.DataFrame, train: np.ndarray) -> dict:
    """
    列のエンコードを決める関数

    Parameters
    ----------
    frame: pd.DataFrame
        全ての行の, グループを作る列
    train: np.ndarray
        学習用の行の位置 (数の列の標準化に使う)

    Returns
    ----------
    encoding: dict
        numeric (数の列ごとの学習用の行の mean と std. 標準化する) と
        categories (種類の列ごとの値の並び. 全ての行で初めて出た順. 値ごと
        に 0 と 1 の列にする. 幅を分割に依らず ML-EDA のグループの要約の width
        とそろえる)
    """
    # 散らばりの無い数の列は 1 で割る
    numeric: dict = {}
    categories: dict = {}
    for name in frame.columns:
        column = frame[name]
        if is_number(column):
            values = column.iloc[train].astype(float)
            std = float(values.std(ddof=0)) if values.notna().any() else 0.0
            numeric[name] = {
                "mean": float(values.mean()) if values.notna().any() else 0.0,
                "std": std if std > 0 else 1.0,
            }
        else:
            categories[name] = list(dict.fromkeys(column.map(category_text)))
    encoding = {"numeric": numeric, "categories": categories}

    return encoding


def encode_rows(frame: pd.DataFrame, encoding: dict) -> np.ndarray:
    """
    行を, 列のエンコードで数の並びにする関数

    Parameters
    ----------
    frame: pd.DataFrame
        グループを作る列
    encoding: dict
        make_encoding のエンコード

    Returns
    ----------
    features: np.ndarray
        (行の数, エンコード後の列数) の float32 (数の列は標準化して欠損した
        値は 0, 種類の列は値ごとの 0 と 1. 一覧に無い値は全て 0)
    """
    # TODO: 課題に合う特徴 (比の列, 対数など) を足せる
    parts = []
    for name, stats in encoding["numeric"].items():
        values = (frame[name].astype(float) - stats["mean"]) / stats["std"]
        parts.append(values.fillna(0.0).to_numpy()[:, None])
    for name, values in encoding["categories"].items():
        text = frame[name].map(category_text).to_numpy()
        parts.append(np.stack([text == value for value in values], 1))
    features = np.concatenate(parts, 1).astype(np.float32)

    return features


def feature_columns(encoding: dict) -> np.ndarray:
    """
    エンコードした行の特徴ごとの, 元の列の番号を返す関数

    Parameters
    ----------
    encoding: dict
        make_encoding のエンコード

    Returns
    ----------
    columns: np.ndarray
        (エンコード後の列数,) の int64 (encode_rows と同じ並び. 数の列は 1 つ,
        種類の列は値の数だけ同じ番号)
    """
    # TODO: encode_rows に特徴を足したら, 足した特徴の元の列の番号も足す
    # (崩すときに同じ番号の特徴をまとめて置き換える)
    sizes = [1] * len(encoding["numeric"])
    sizes += [len(values) for values in encoding["categories"].values()]
    columns = np.repeat(np.arange(len(sizes)), sizes)

    return columns


def read_rows(
    path: Path, cfg: Any
) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    グループを作る表を読み, グループを作る列と行を見分ける列を取り出す関数

    Parameters
    ----------
    path: Path
        表 (1 行が 1 つの対象)
    cfg: Any
        config (group.columns と group.id)

    Returns
    ----------
    frame: pd.DataFrame
        グループを作る列
    ids: Optional[pd.Series]
        行を見分ける列 (答えていなければ None)

    Raises
    ----------
    ValueError
        列が無い場合と, グループを作る列か行を見分ける列が決まった名前の場合
    """
    # 問題の設定の読み方で読み, 答えた列があるか
    table = load_data(path, loader=LOADER, **OPTIONS).frame
    names = list(cfg.group.columns or [])
    if not names:
        raise ValueError("config の group.columns にグループを作る列を書いて"
                         "ください")
    wanted = names + ([cfg.group.id] if cfg.group.id else [])
    missing = [name for name in wanted if name not in table.columns]
    if missing:
        raise ValueError(f"表に {', '.join(map(str, missing))} の列があり"
                         "ません. config の group の列の名前を直してください")
    taken = [str(name) for name in names if str(name) in TAKEN_COLUMNS]
    if taken:
        raise ValueError(f"グループを作る列 {', '.join(taken)} はグループの要約か 1 件の"
                         f"キー ({', '.join(TAKEN_COLUMNS)}) と同じ名前です. "
                         "名前を変えた列を作ってから選んでください")
    if cfg.group.id and str(cfg.group.id) in ASSIGNED_COLUMNS:
        raise ValueError(f"行を見分ける列 {cfg.group.id} はグループの割り当ての表"
                         f"の列 ({', '.join(ASSIGNED_COLUMNS)}) と同じ名前"
                         "です. 名前を変えた列を作ってから選んでください")
    frame = table[names].reset_index(drop=True)
    ids = (table[cfg.group.id].reset_index(drop=True) if cfg.group.id
           else None)

    return frame, ids


def split_rows(count: int, cfg: Any) -> tuple[np.ndarray, np.ndarray]:
    """
    行を無作為に学習用と検証用に分ける関数

    Parameters
    ----------
    count: int
        行の数
    cfg: Any
        config (data.valid の割合, group.k と乱数の種)

    Returns
    ----------
    train: np.ndarray
        学習用の行の番号 (小さい順)
    valid: np.ndarray
        検証用の行の番号 (小さい順)

    Raises
    ----------
    ValueError
        割合のエラーと, 検証用が 2 行より少ないか学習用がグループの数より少ない場合
    """
    # 割合の確認
    if not 0 < cfg.data.valid < 1:
        raise ValueError("config の data.valid は 0 より大きく 1 より小さく"
                         "してください")

    # 乱数の種で並べ替えて, 前を検証用に
    order = np.random.default_rng(cfg.experiment.seed).permutation(count)
    size = int(round(count * cfg.data.valid))
    valid, train = np.sort(order[:size]), np.sort(order[size:])
    if len(valid) < 2 or len(train) < cfg.group.k:
        raise ValueError(f"行が少なく ({count} 行), 検証用が 2 行以上と, "
                         f"学習用がグループの数 ({cfg.group.k}) 以上になりません. "
                         "行を足すか, config の data.valid か group.k を見直"
                         "してください")

    return train, valid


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


def spec_errors(spec: Optional[Path], width: int) -> list[str]:
    """
    ML-ModelControl の定義のエラーを, 実験の出力先を作る前に確かめる関数

    Parameters
    ----------
    spec: Optional[Path]
        プロジェクトの定義 (無ければ None)
    width: int
        エンコード後の列数

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (定義が無いかエラーが無ければ空)
    """
    # 定義の無いうちは ML-ModelControl を読まない. 読めない定義もエラーと
    # して返る (例外にならない)
    if spec is None:
        return []
    from ml_modelcontrol import validate
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]
    if errors:
        return errors

    # 入力は行の特徴, 出力に埋め込みと類似度の表
    loaded = yaml.safe_load(spec.read_text(encoding="utf-8")) or {}
    inputs = loaded.get("inputs") or {}
    if list(inputs) != [FEATURE_INPUT]:
        errors.append(f"定義の入力は {FEATURE_INPUT} の 1 つにしてください "
                      f"(今は {list(inputs)})")
    for name in (EMBEDDING_OUTPUT, SIMILARITY_OUTPUT):
        if name not in (loaded.get("outputs") or {}):
            errors.append(f"定義の出力に {name} を入れてください")
    entry = inputs.get(FEATURE_INPUT)
    shape = entry.get("shape") if isinstance(entry, dict) else None
    if isinstance(shape, list) and shape and shape[-1] != width:
        errors.append(f"入力 {FEATURE_INPUT} の最後の次元の大きさをエンコード後の"
                      f"列数 {width} にしてください (今は {shape[-1]})")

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
    width: int, cfg: Any, spec: Optional[Path], base_dir: Optional[Path]
) -> nn.Module:
    """
    モデルを作る関数

    Parameters
    ----------
    width: int
        エンコード後の列数
    cfg: Any
        config (仮のモデルの埋め込みの幅と乱数の種)
    spec: Optional[Path]
        ML-ModelControl の定義のファイル (無ければ None)
    base_dir: Optional[Path]
        定義の中の相対の参照の起点 (None なら定義のディレクトリ)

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
    model = PlaceholderModel(width, cfg.model.width)

    return model


def summary_rows(
    frame: pd.DataFrame, labels: np.ndarray, jaccard: np.ndarray, k: int
) -> list[dict]:
    """
    グループごとの行の数, 割合, 安定性と, グループを作った列の要約を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        全ての行の, グループを作る列 (元の値)
    labels: np.ndarray
        (全ての行の数,) のグループの番号
    jaccard: np.ndarray
        (グループの数,) のグループごとの Jaccard 係数の平均
    k: int
        グループの数

    Returns
    ----------
    rows: list[dict]
        グループの番号の順の行と, 最後に全ての行 (group は「全体」)
    """
    # 数の列は平均, 種類の列は最も多い値と割合 (行の無いグループは None)
    rows = []
    for group in [*range(k), None]:
        part = frame if group is None else frame[labels == group]
        overlap = None if group is None else jaccard[group]
        row: dict = {
            "group": "全体" if group is None else group, "rows": len(part),
            "share": len(part) / len(frame),
            "stability": (None if overlap is None or np.isnan(overlap)
                          else float(overlap)),
        }
        for name in frame.columns:
            column = part[name]
            if is_number(frame[name]):
                row[name] = (float(column.astype(float).mean())
                             if column.notna().any() else None)
                continue
            counts = column.map(category_text).value_counts()
            row[name] = (f"{counts.index[0]} "
                         f"({counts.iloc[0] / len(part) * 100:.0f} %)"
                         if len(part) else None)
        rows.append(row)

    return rows


def write_results(
    run_dir: Path, ids: Optional[pd.Series], labels: np.ndarray,
    valid: np.ndarray, encoding: dict, centers: np.ndarray, cfg: Any
) -> None:
    """
    行ごとのグループの割り当てと, 列のエンコードとグループの中心を実験のディレクトリに書く
    関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    ids: Optional[pd.Series]
        行を見分ける列 (無ければ行の番号)
    labels: np.ndarray
        (全ての行の数,) のグループの番号
    valid: np.ndarray
        検証用の行の番号
    encoding: dict
        列のエンコード
    centers: np.ndarray
        (グループの数, 埋め込みの幅) のグループの中心
    cfg: Any
        config (グループの数)

    Returns
    ----------
    None
    """
    # 行の番号か行を見分ける列, グループ, 分割
    split = np.full(len(labels), "train", dtype=object)
    split[valid] = "valid"
    key = str(cfg.group.id) if ids is not None else "row"
    table = pd.DataFrame({key: ids if ids is not None
                          else np.arange(len(labels)),
                          "group": labels, "split": split})
    table.to_csv(run_dir / ASSIGNMENT_FILE, index=False)

    # グループの中心は埋め込みの空間 (学習した重みで行を埋め込んで割り当てる)
    text = json.dumps({"k": int(cfg.group.k), "encoding": encoding,
                       "centers": centers.tolist()},
                      ensure_ascii=False, indent=2, default=str)
    (run_dir / CENTERS_FILE).write_text(text + "\\n", encoding="utf-8")


def make_inference(
    cfg: Any, spec: Optional[Path], path: Path, run_dir: Path,
    experiment: Experiment
) -> None:
    """
    ML-Inference のグループ分けの推論パッケージを, 実験の中の inference/ に作る関数

    Parameters
    ----------
    cfg: Any
        config (推論パッケージの名前)
    spec: Optional[Path]
        ML-ModelControl の定義のファイル (無ければ None)
    path: Path
        学習に使った表のファイル (推論パッケージが割り当て直して確かめる)
    run_dir: Path
        実験のディレクトリ (評価の表, 割り当て, 列のエンコードとグループの中心を
        書いた後)
    experiment: Experiment
        実験 (train.log に記録する)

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

    # 推論パッケージは実験にコピーした定義を読むので, コピーできなかった実験は推論パッケージにしない
    if experiment.model_spec_path is None:
        experiment.logger.info(
            "モデルの定義を実験にコピーできなかったので, 推論パッケージを作りません "
            "(理由は source.yaml の model_spec の status)"
        )
        return

    # 学習の表と読み方を渡し, 割り当て直しを実験の割り当てと比べる. 定義
    # か成果物が約束に合わないか足りないときは, ML-Inference のエラーメッセージを
    # そのまま残し, 学習の結果は残す
    from ml_inference import make_group_bundle
    options = {**OPTIONS, **({"loader": LOADER} if LOADER else {})}
    try:
        info = make_group_bundle(
            run_dir / "inference", run_dir, name=cfg.experiment.name,
            data=path, options=options
        )
    except (ValueError, FileNotFoundError) as error:
        experiment.logger.warning(
            "定義か成果物がグループ分けの推論パッケージの約束に合わないので, 推論パッケージを"
            f"作れません: {error}"
        )
        return
    group = info["group"]
    check = group["check"]
    agreement = ("割り当て直しは比べず" if check is None
                 else f"割り当て直しの一致 {check['agreement'] * 100:.1f} %")
    experiment.logger.info(
        f"推論パッケージ (クラスタリング): inference/ (グループ {group['k']} 個, 学習の "
        f"{group['rows']} 行. {agreement}. バージョン {info['format_version']})"
    )
    for note in info["notes"]:
        experiment.logger.warning(f"推論パッケージの注意: {note}")


def task_info() -> dict:
    """
    task.yaml に書く何の実験か (役割, 出力の形, まとめるもの, 作り方,
    正解の出どころ) を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    task: dict
        write_task に渡す辞書. 出どころ none を知らない古い ML-Found では,
        出どころを書かない (既定の unknown になるが, 学習は止めない)
    """
    task: dict = {"role": ROLE, "output": OUTPUT, "what": PREDICT,
                  "method": METHOD}
    if ORIGIN_TYPE in getattr(found_task, "ORIGIN_TYPES", ()):
        task["target"] = {"origin": {"type": ORIGIN_TYPE}}

    return task


def main() -> None:
    """
    表の行のエンコーダーを対照学習で学び, 埋め込みをグループに分けて, グループの安定性と
    グループの要約を残す関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # config と表 (無ければ保存場所の案内)
    cfg, diff = load_project_config(str(PROJECT_DIR))
    path = PROJECT_DIR / cfg.data.dataset
    if not path.is_file():
        print(f"{path} がありません. README の「次にすること」の 1 で, "
              "グループを作る表を置いてください")
        sys.exit(1)
    message = check_config(cfg)
    if message:
        print(message)
        sys.exit(1)

    # グループを作る列を読み, 無作為に分け, エンコードをかける (種類の値は全ての行,
    # 標準化は学習用の行で決める)
    try:
        frame, ids = read_rows(path, cfg)
        train, valid = split_rows(len(frame), cfg)
    except ValueError as error:
        print(error)
        sys.exit(1)
    encoding = make_encoding(frame, train)
    features = encode_rows(frame, encoding)
    width = features.shape[1]
    columns = feature_columns(encoding)
    if len(columns) != width:
        print(f"特徴ごとの元の列の番号 ({len(columns)} 個) がエンコード後の"
              f"列数 ({width}) と合いません. encode_rows に足した特徴の元の"
              "列の番号を feature_columns に足してください")
        sys.exit(1)

    # モデルの定義の確認 (エラーなら出力先を作る前に止まる)
    spec = project_spec(cfg)
    errors = spec_errors(spec, width)
    if errors:
        print(f"{spec} の定義にエラーがあります. README の「次にすること」の "
              "2 で直してください")
        print("\\n".join(f"- {message}" for message in errors))
        sys.exit(1)

    # 何の実験か (役割, 出力の形, まとめるもの, 作り方は問題の設定から).
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
    write_task(experiment, task_info())

    # 行の数, 列の数, エンコード後の列数, グループの数
    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}行: train {len(train)} 行, "
        f"valid {len(valid)} 行. 列: 数 {len(encoding['numeric'])}, 種類 "
        f"{len(encoding['categories'])} (エンコード後の列数: {width}). グループの"
        f"数: {cfg.group.k}"
    )
    train_x = torch.tensor(features[train])
    valid_x = torch.tensor(features[valid])
    # 最後のバッチが 1 行だけなら捨てる (対照学習の負例が無いため.
    # make_train_loader)
    train_loader = make_train_loader(TensorDataset(train_x),
                                     cfg.data.batch_size)
    valid_loader = DataLoader(TensorDataset(valid_x),
                              batch_size=cfg.data.batch_size, shuffle=False)

    # モデルの組み立てと学習 (定義がまだ無ければ仮のモデル)
    spec, base_dir = spec_file(spec, experiment)
    if spec is None:
        experiment.logger.info(
            f"モデルの定義 ({cfg.model.spec or '場所なし'}) が無いので, "
            "仮のモデル (PlaceholderModel) で学習します. モデルの作成・選定の段階で組んだ定義を"
            "その場所に置くと, 定義のモデルで学習します"
        )
    model = make_model(width, cfg, spec, base_dir)
    trainer = GroupTrainer(model, experiment, train_x, valid_x,
                           torch.tensor(columns), cfg)
    trainer.fit(train_loader, valid_loader)

    # 実験だけで見直せるように, 問題の設定のコピー (元の問題の場所
    # origin も残る. モデルの定義は ML-Found が start_experiment でコピーする)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")

    # 結果の表示. 学習した後の重みは, 最良のモデルに戻した場合だけ最良の
    # エポック (select_best: false などは最後)
    best = trainer.final_weights == "best"
    epoch = trainer.checkpoint.best_epoch if best else trainer.epoch
    weights = "最良のモデル" if best else "最後のエポックの重み"
    print(f"保存先: {run_dir}")
    print(f"評価する重み: {weights} (エポック {epoch})")
    if best:
        print(f"ベストの {cfg.trainer.monitor}: "
              f"{trainer.checkpoint.best_value}")

    # 全ての行の埋め込みを, 学習用の行で決めたグループの中心に割り当てる
    model = trainer.model.cpu().eval()
    points = embed(model, torch.tensor(features), cfg.data.batch_size)
    rng = np.random.default_rng(cfg.experiment.seed)
    centers = kmeans(points[train], cfg.group.k, rng, cfg.group.iterations,
                     cfg.group.inits)
    labels = assign(points, centers)
    found = stability(points, train, labels, cfg)
    pick = np.random.default_rng(cfg.experiment.seed)
    found["silhouette"] = silhouette(points, labels, cfg.group.sample, pick)

    # 比べる相手: エンコードした列の特徴をそのまま同じ k-means で分けたグループ
    plain = features.astype(np.float64)
    rng = np.random.default_rng(cfg.experiment.seed)
    plain_labels = assign(plain, kmeans(plain[train], cfg.group.k, rng,
                                        cfg.group.iterations,
                                        cfg.group.inits))
    base = stability(plain, train, plain_labels, cfg)
    pick = np.random.default_rng(cfg.experiment.seed)
    base["silhouette"] = silhouette(plain, plain_labels, cfg.group.sample,
                                    pick)

    # グループの安定性とグループの要約を evaluations/ へ, 割り当てと中心を実験へ
    method = STABILITY_NAMES[cfg.group.stability]
    experiment.logger.info(
        f"グループの安定性 ({method}, {cfg.group.repeats} 回): 一致 (ari) "
        f"{found['ari']:.4f} (列の特徴をそのまま {base['ari']:.4f}), "
        f"シルエット係数 {found['silhouette']:.4f}"
    )
    experiment.logger.info(
        "グループごとの行の数: " + ", ".join(
            f"{group} {int((labels == group).sum())} 行"
            for group in range(cfg.group.k)
        )
    )
    save_evaluation(
        experiment, STABILITY, [compare_row(found, base, cfg)], "all",
        description=STABILITY_TEXT.format(
            method=method, repeats=cfg.group.repeats, weights=weights
        ),
        baseline=BASELINE_NAME, epoch=epoch, better=STABILITY_BETTER
    )
    save_evaluation(
        experiment, SUMMARY,
        summary_rows(frame, labels, found["jaccard"], cfg.group.k), "all",
        description=SUMMARY_TEXT.format(weights=weights), epoch=epoch,
        better=SUMMARY_BETTER
    )
    write_results(run_dir, ids, labels, valid, encoding, centers, cfg)

    # 定義があれば, グループ分けの推論パッケージ (新しい行を最も近いグループに割り当てる)
    make_inference(cfg, spec, path, run_dir, experiment)


if __name__ == "__main__":
    main()
'''

# config の基準 (ML-Found のプロジェクトの形)
GROUP_CONFIG = Template('''# ML-Found が使う設定 (ML-Quest が問題から書き出したテンプレート)
$requires
experiment:
  name: $experiment
  seed: 0

optimizer:
  name: AdamW
  params:
    lr: 0.001

trainer:
  epochs: 30
  grad_clip_norm: 1.0
  # 問題の「最良を選ぶ指標」(valid/silhouette は検証用の行の埋め込みの
  # グループのシルエット係数で, 大きいほど良い. valid/loss は検証用の行の対照学習の
  # loss で, 小さいほど良い)
  monitor: $monitor
  mode: $mode

# プロジェクト固有の設定
data:
  # グループを作る表 (1 行が 1 つの対象. プロジェクトのディレクトリから.
  # 問題の手元のデータの読み方で読む)
  dataset: $dataset
  # 行のバッチの大きさ (バッチの中の他の行が対照学習の負例)
  batch_size: 128
  # 無作為に分ける, 検証用の行の割合
  valid: $valid

group:
  # グループを作る列 (数の列は標準化, 他の列は値ごとに 0 と 1 の列) と, 行を
  # 見分ける列 (グループの割り当ての表に書く. null なら行の番号)
  columns: $columns
  id: $id
  # グループの数
  k: $k
  # グループの安定性の数え方 (seed は種を変えて, sample は学習用の行の fraction
  # の割合を引き直して, repeats 回作り直す)
  stability: $stability
  repeats: 5
  fraction: 0.8
  # k-means (Lloyd 法) の繰り返しの上限と, 中心の置き方を変える回数 (グループの
  # 中心までの二乗距離の和が最も小さいものを使う)
  iterations: 100
  inits: 5
  # 対照学習で崩す (他の行の値に置き換える) グループを作る列の割合 (種類の列は
  # 値ごとの 0 と 1 の列をまとめて置き換える)
  corruption: 0.3
  # シルエット係数を数える行の数の上限 (多ければ無作為に選ぶ)
  sample: 2000

model:
  # ML-ModelControl の形のモデルの定義 (モデルの作成・選定の段階で組んで, この
  # 場所に保存する. 入力は行の特徴 x, 出力に埋め込み embedding と類似度の表
  # similarity)
  spec: models/model.yaml
$placeholder  # 仮のモデルの埋め込みの幅
  width: 16
''')


def group_script(problem: dict, literal: Callable) -> str:
    """
    問題の設定から, 行の符号化器を学んで群に分けるスクリプトを作る関数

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
    # 頭 (表の読み方は問題の手元のデータの読み方) と学習の流れ
    options = get_value(problem, "data.options")
    head = Template(GROUP_HEAD).substitute(
        feature_input=literal(FEATURE_INPUT),
        embedding_output=literal(EMBEDDING_OUTPUT),
        similarity_output=literal(SIMILARITY_OUTPUT),
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        method=literal(active_value(problem, f"{PART}.method")),
        loader=literal(get_value(problem, "data.loader")),
        options=literal(options if isinstance(options, dict) else {}),
        taken_columns=literal(list(GROUP_TAKEN)),
        assigned_columns=literal(list(GROUP_ASSIGNED)),
        stability_names=literal(GROUP_STABILITY_NAMES),
    )
    # train.log の初めの行のまとめるもの (空なら省く)
    made = ("まとめるもの: {PREDICT}. "
            if active_value(problem, f"{PART}.what") else "")
    script = head + Template(GROUP_MAIN).substitute(predict_log=made)
    script = add_train_loader(script)

    return script


def group_config(
    experiment: str, stages: dict, dataset: str, requires: str,
    spec_exists: bool = False
) -> str:
    """
    クラスタリングの config の基準を作る関数

    Parameters
    ----------
    experiment: str
        実験の名前
    stages: dict
        受け渡し
    dataset: str
        群を作る表の場所 (プロジェクトのディレクトリから)
    requires: str
        一番上の requires の行 (skeleton.requires_text)
    spec_exists: bool = False
        書き出し先に定義 (models/model.yaml) が既にあるか (あれば
        model.placeholder を書かない)

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    # 監視は受け渡しの値, 列と群の数と安定性の数え方は受け渡しの group
    training = stages["training"]
    group = stages["group"]
    text = GROUP_CONFIG.substitute(
        experiment=json.dumps(experiment, ensure_ascii=False),
        monitor=training["monitor"], mode=training["mode"],
        dataset=json.dumps(dataset, ensure_ascii=False), requires=requires,
        valid=GROUP_VALID,
        columns=json.dumps(group["columns"], ensure_ascii=False),
        id=json.dumps(group["id"], ensure_ascii=False),
        k=json.dumps(group["k"]),
        stability=json.dumps(group["stability"], ensure_ascii=False),
        placeholder="" if spec_exists else GROUP_PLACEHOLDER,
    )

    return text


def group_name(problem: dict) -> str:
    """
    クラスタリングの骨組みの, 実験の名前の元を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    raw: str
        群の数と役割 (group_4 など)
    """
    # 目的の列とタスクの代わり
    raw = f"group_{active_value(problem, f'{PART}.group.k')}"

    return raw


def group_readme(
    problem: dict, stages: dict, dataset: str, raw: Optional[str]
) -> str:
    """
    クラスタリングのプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    dataset: str
        群を作る表の場所 (プロジェクトのディレクトリから)
    raw: Optional[str]
        写した表の場所 (プロジェクトのディレクトリから. 入れていなければ
        None)

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 筋道の要約
    group = stages["group"]
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, "
             "ML-Found の学習のプロジェクトのテンプレート (1 行が 1 つの対象の表で, 行の"
             "埋め込みを学び, グループに分けて, グループの安定性とグループの要約を残す).", "",
             "## 課題から行動まで", ""]
    lines += [f"- {sentence}" for sentence in describe(problem)]

    # 1 から 4. データ, モデル, 学習, 推論
    monitor = stages["training"]["monitor"]
    columns = ", ".join(f"`{name}`" for name in group["columns"])
    names = {item["value"]: item["label"] for item in GROUP_STABILITIES}
    method = names.get(str(group["stability"]), str(group["stability"]))
    key = (f"行を見分ける列 `{group['id']}` (グループの割り当ての表に書く)"
           if group["id"] else "行の番号")
    lines += [
        "", "## 次にすること", "",
        "学習する環境には ML-EDA, ML-Found, ML-ModelControl, ML-Inference を"
        " 入れる (config の `requires` の機能. 足りなければ学習の前に入れ方を"
        "示して止まる. ML-ModelControl と ML-Inference は定義を置くと使う).", "",
        "1. **データ**: 1 行が 1 つの対象 (顧客など) の表を config の "
        f"`data.dataset` の場所 (`{dataset}`) に置く. グループを作る列は {columns}"
        " (config の `group.columns`) で, 他の列は読まない (グループの割り当てには"
        f"{key}). 数の列は標準化して欠損値を 0 に, 他の列は値ごとに 0 と "
        "1 の列 (欠損値も 1 つの値) にする (標準化は学習用の行, 種類の"
        "値の一覧は全ての行で決める). 読み方は"
        "問題の手元のデータの読み方 (ML-EDA の `load_data`)"
        + (f". 入れた表はこのフォルダの `{raw}` にコピーした" if raw
           else ""),
        "2. **モデルの作成・選定** (ML-ModelControl): モデルの作成・選定の段階で組んだ定義を"
        ", config の `model.spec` の場所"
        " (`models/model.yaml`) に保存する. 入力は行の特徴 `x` ((件数, エンコード"
        "後の列数) の float32) の 1 つ, 出力に埋め込み `embedding` と, "
        "全ての組の類似度の表 `similarity` ((件数, 件数)). エンコード後の列数"
        "は `train.log` の初めの行に出る. ML-ModelControl の同梱の例 "
        "`contrastive_encoder` の入力の大きさと 1 段目の全結合の "
        "`in_features` を幅に合わせて使える. 定義が無いうちは, `train.py` "
        "の `PlaceholderModel` (目印 TODO. 動くことを確かめるだけの小さな"
        "モデル) で学習する (config の `model.placeholder: true` がその目印)",
        "3. **学習・評価** (ML-Found): `python train.py`. 行を無作為"
        "に学習用と検証用 (config の `data.valid` の割合) に分ける. 学習は"
        "グループを作る列の一部 (config の `group.corruption` の割合. 種類の列は"
        "値ごとの 0 と 1 の列をまとめて) を他の行の値に置き換えた 2 通りの"
        "崩し方を, 同じ行どうしで近い埋め込みにする対照"
        "学習 (バッチの中の他の行と比べる交差エントロピー). 検証のたびに, "
        f"学習用の行の埋め込みを k-means で {group['k']} つのグループ (config の "
        "`group.k`) に分け, 検証用の行を割り当てたシルエット係数 (グループの"
        f"まとまり) を数える. 検証用の `{monitor}` が最も良いモデルを選ぶ. "
        "学習の後に, 全ての行の埋め込みをグループに割り当て, グループの安定性を数える ("
        f"{method}. config の `group.stability` と `group.repeats` の回数. "
        "作り直したグループと元のグループの一致を調整ランド指数 (ARI) で数える). 結果は "
        "`outputs/<実験の名前>/<日付>/<時刻>/` に残る (`task.yaml`, 学習した"
        "重み `final_model.pt`, グループの安定性の "
        "`evaluations/group_stability.json` (調整ランド指数 (ARI) の平均 `ari` と"
        "最も低い値 `ari_min`, シルエット係数 `silhouette` と, 列の特徴を"
        "そのまま k-means で分けた `_baseline` と差 `_diff`), グループの要約の "
        "`evaluations/group_summary.json` (グループごとの行の数, 割合, グループごとの"
        "安定性 `stability` と, 数の列の平均, 種類の列の最も多い値. 最後の"
        "行は全ての行), 行ごとのグループの割り当て `group_assignments.csv`, 列の"
        "エンコードとグループの中心 `group_centers.json`)",
        "4. **推論** (ML-Inference): 定義を置いて学習すると, "
        "`train.py` が学習の後に実験の中の `inference/` に ML-Inference の"
        "グループ分けの推論パッケージ (列のエンコードとグループの中心, 学習のグループの安定性とグループの要約が"
        "入ったもの) を作り, 学習の表を割り当て直して実験の割り当てと比べる. "
        "推論の段階でその `inference/` を登録する. 新しい行の表を推論すると,"
        " 行ごとに最も近いグループの番号 `group` とその中心までの距離 `distance` "
        "が返り, グループの要約も返る. 仮のモデルでは推論パッケージを作らない",
        "", "`train.py` の目印 (TODO) の所 (モデル, 特徴, 崩し方) は書き足す. "
        "問題を変えたら, 書き出し直すか手で直す.", "",
    ]
    text = "\n".join(lines)

    return text
