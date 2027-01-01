import json
from string import Template
from typing import Callable, Optional

from ml_quest.handoff import describe
from ml_quest.loaders import add_train_loader
from ml_quest.model_names import FEATURE_INPUT, RECON_OUTPUT
from ml_quest.names import DECISION_FIELD_NAMES
from ml_quest.problem import active_value, get_value
from ml_quest.questions import ANOMALY_ASSIGNED, ANOMALY_SCORES, PART

# 学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の機能の名前
# (データセットは ML-EDA で読む. 自己符号化器は config の model.spec の
# 定義を置くと ML-ModelControl の読み込み. 推論パッケージは ML-Inference)
ANOMALY_LIBRARIES = {"autoencoder": ["eda", "modelcontrol", "inference"],
                     "distance": ["eda", "inference"]}

# データの分析の段階が書き出す, 異常の検知の表の場所 (プロジェクトの
# ディレクトリから)
ANOMALY_DATASET = "outputs/dataset"

# 距離に基づく度合いの, 共分散の対角に足す値の既定 (config の
# anomaly.ridge)
ANOMALY_RIDGE = 0.001

# 件数の上限 (config の anomaly.capacity) の名前. 推論パッケージには振り分けの
# 意思決定の capacity として渡るので, その欄の名前を使う. テンプレートが書く評価の
# 説明, train.log, config の注と README の文に入れる
CAPACITY_NAME = DECISION_FIELD_NAMES["capacity"]

# spec のファイルが無いときの, 仮のモデルで学習することの目印 (config の
# model.placeholder)
ANOMALY_PLACEHOLDER = """  # spec のファイルが無いうちは train.py の仮のモデルで学習することの目印
  # (学習・評価の段階の学習の準備が読む. train.py は読まず, 仮のモデルを使うか
  # は spec のファイルがあるかで決まる)
  placeholder: true
"""

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字は JSON の文字列で埋め込み
ANOMALY_HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

正常の行が多い表 (ML-EDA の異常の検知の表) の学習用の正常の行から, 自己
エンコーダーの再構成誤差か距離に基づく異常スコアを作り, 行ごとの異常スコアと
その評価, 推論の段階が読む成果物を残すテンプレートなので, 目印 (TODO) の所を書き
足す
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

from ml_eda import Dataset, load_dataset
from ml_found import (
    Experiment, Trainer, average_precision, load_project_config,
    precision_at_k, save_evaluation, start_experiment, write_task
)

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, 異常スコアを出すもの
PROBLEM_NAME = $name
PREDICT = $predict

# task.yaml の役割, 出力の形と作り方 (問題の設定の答え)
ROLE = "predict"
OUTPUT = "value"
METHOD = $method

# 元の表の読み方 (問題の手元のデータの読み方. 推論パッケージの作成が
# ML-EDA の load_data に渡す. None は ML-EDA の推定)
LOADER = $loader
OPTIONS = $options

# 推論パッケージを作る場所 (実験のディレクトリの中)
INFERENCE_DIR = "inference"

# 異常スコアの決め方の名前
SCORE_NAMES = $score_names

# モデルの入力と出力の名前 (ML-ModelControl の同梱の例 tabular_autoencoder
# と同じ)
FEATURE_INPUT = $feature_input
RECON_OUTPUT = $recon_output

# 正解の必要な最良を選ぶ指標 (検証用に異常の行が無いと数えられない)
LABEL_METRICS = ("precision_at_k", "average_precision")

# 行ごとの異常スコアと, 異常スコアの決め方 (実験のディレクトリの中)
SCORES_FILE = "anomaly_scores.csv"
SCORER_FILE = "anomaly_scorer.json"

# 成果物のバージョン (anomaly_scorer.json の format_version. anomaly_scores.csv の
# 列もこのバージョンに従う) と, 実験にコピーする前処理のレシピ (ML-EDA の当てはめた値を
# 含む recipe.yaml) の名前
SCORER_VERSION = 1
RECIPE_FILE = "anomaly_recipe.yaml"

# 行ごとの異常スコアの表と上位の行の要約の, 行の id の列にできない名前
ASSIGNED_COLUMNS = $assigned_columns

# 評価の名前 (evaluations/<名前>_<分割>.json), 説明, 向き, 比べる相手の名前
EVALUATION = "anomaly"
EVALUATION_TEXT = (
    "{split}の行 ({rows} 行、異常 {anomalies} 行) の異常スコア ({score}) の、"
    "上位 K 件 (K = {k}。${capacity_name}は {capacity}) の"
    " Precision@K (precision_at_k) と PR-AUC (average_precision)。どちらも大きい"
    "ほど良い。評価したのは{weights}。異常の割合が小さいと "
    "Precision@K は低く出る。precision_at_k_baseline は無作為に K 件を選ぶ"
    "場合の Precision@K (分割の中の異常の割合)、precision_at_k_diff は"
    "モデル − 無作為で、大きいほど良い。"
)
EVALUATION_BETTER = {"precision_at_k": "higher",
                     "average_precision": "higher"}
BASELINE_NAME = "無作為に K 件を選ぶ場合"
DISTRIBUTION = "anomaly_scores"
DISTRIBUTION_TEXT = (
    "{split}の行 ({rows} 行。異常の正解が無い) の異常スコア ({score}) の分布 "
    "(quantile の分位点の異常スコア score。{weights})。"
)
TOP = "anomaly_top"
TOP_TEXT = (
    "{split}の行 (異常の正解が無い) の、異常スコア ({score}) の高い順の上位 "
    "{k} 行 (${capacity_name}は {capacity})。column は異常スコア"
    "のうち最も大きい分の列、column_share はその割合 ({weights})。"
)

# 評価する分割 (名前は ML-Inference の SPLIT_NAMES)
SPLITS = ("valid", "test", "unlabeled")
'''

# 自己符号化器と距離の部品, Trainer, 度合いと評価, 学習の流れ
ANOMALY_MAIN = '''

class PlaceholderModel(nn.Module):
    def __init__(self, features: int, width: int):
        # 親クラスのコンストラクタを呼び出す
        super(PlaceholderModel, self).__init__()

        # 学習に使う列の数と, 縮めた幅を保存
        self.features = features
        self.width = width

        # TODO: 課題に合うモデルに置き換える. 今は動くことを確かめるための,
        # 全結合で縮めて戻す小さなオートエンコーダー
        self.encoder = nn.Linear(self.features, self.width)
        self.decoder = nn.Linear(self.width, self.features)

        # 活性化関数の定義
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> dict:
        """
        順伝播を行う関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, 学習に使う列の数) の行の特徴

        Returns
        ----------
        outputs: dict
            recon (入力と同じ形の再構成)
        """
        # 縮めて戻す順伝播
        outputs = {RECON_OUTPUT: self.decoder(self.relu(self.encoder(x)))}

        return outputs


class AnomalyTrainer(Trainer):
    def __init__(
        self, model: nn.Module, experiment: Experiment,
        valid: tuple[torch.Tensor, np.ndarray], cfg: Any
    ):
        # step を上書きするので step_fn は None
        # 親クラスのコンストラクタを呼び出す
        super(AnomalyTrainer, self).__init__(model, experiment, None)

        # 検証用の全ての行の特徴と正解, K, まとまりの大きさを保存
        self.valid_x, self.valid_y = valid
        self.k = cfg.anomaly.k
        self.batch_size = cfg.data.batch_size

        # 再構成と入力の二乗誤差
        self.criterion = nn.MSELoss()

    def step(self, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の, 再構成の二乗誤差を求める関数

        Parameters
        ----------
        batch: tuple
            (行の特徴,)
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            再構成と入力の二乗誤差 (loss)
        """
        # 学習は学習しているモデル, 検証は評価のモデル (EMA があれば EMA)
        (x,) = batch
        model = self.model if phase == "train" else self.eval_model()
        outputs = {"loss": self.criterion(reconstruct(model, x), x)}

        return outputs

    def on_epoch_end(self, phase: str) -> dict:
        """
        検証のときに, 検証用の行の異常スコアの Precision@K と PR-AUC を
        数える関数

        Parameters
        ----------
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        metrics: dict
            検証で検証用に異常の行があれば precision_at_k と
            average_precision (valid/<名前> として記録. 大きいほど良い).
            他は空
        """
        # 検証用の全ての行 (正常と異常) の異常スコア
        if phase != "valid" or not self.valid_y.any():
            return {}
        scores = self.valid_parts().mean(axis=1)
        metrics = {
            "precision_at_k": precision_at_k(scores, self.valid_y, self.k),
            "average_precision": average_precision(scores, self.valid_y),
        }

        return metrics

    def valid_parts(self) -> np.ndarray:
        """
        検証用の全ての行の, 行ごと, 列ごとの再構成の二乗誤差を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        parts: np.ndarray
            (検証用の行の数, 学習に使う列の数) の float64 (行の平均が異常スコア)
        """
        # 評価のモデル (EMA があれば EMA) の再構成
        parts = autoencoder_parts(self.eval_model(), self.valid_x,
                                  self.batch_size)

        return parts


class DistanceModel(nn.Module):
    def __init__(self, distance: dict):
        # 親クラスのコンストラクタを呼び出す
        super(DistanceModel, self).__init__()

        # 学習用の正常の行の中心と精度行列を, 学習しないバッファに保存
        # (final_model.pt に入る. float64 のまま)
        self.register_buffer("center", torch.tensor(distance["center"]))
        self.register_buffer("precision",
                             torch.tensor(distance["precision"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        行ごと, 列ごとの, 二乗の Mahalanobis 距離の分を求める関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, 学習に使う列の数) の行の特徴

        Returns
        ----------
        parts: torch.Tensor
            (件数, 学習に使う列の数) の float64 の 0 以上の値 (行の平均が
            異常スコア. distance_parts と同じ式)
        """
        # 対称にした精度行列の固有値の平方根での組み直しと, 白色化した差の
        # 二乗
        values, vectors = torch.linalg.eigh(
            (self.precision + self.precision.T) / 2
        )
        root = (vectors * values.clamp(min=0.0).sqrt()) @ vectors.T
        parts = ((x.double() - self.center) @ root) ** 2

        return parts


class DistanceTrainer(AnomalyTrainer):
    def step(self, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の, 距離に基づく異常スコアの平均を求める関数

        Parameters
        ----------
        batch: tuple
            (行の特徴,)
        phase: str
            valid か train_eval (パラメータが無いので train は回らない)

        Returns
        ----------
        outputs: dict
            異常スコアの平均 (loss)
        """
        # 行ごとの異常スコア (列ごとの分の平均) の平均
        (x,) = batch
        outputs = {"loss": self.eval_model()(x).mean()}

        return outputs

    def valid_parts(self) -> np.ndarray:
        """
        検証用の全ての行の, 行ごと, 列ごとの距離の分を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        parts: np.ndarray
            (検証用の行の数, 学習に使う列の数) の float64 (行の平均が異常スコア)
        """
        # バッファのあるデバイスでの順伝播
        model = self.eval_model()
        with torch.no_grad():
            parts = model(self.valid_x.to(model.center.device))
        parts = parts.cpu().numpy()

        return parts


def reconstruct(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    行の特徴を入力の名前でモデルに渡し, 再構成を返す関数

    Parameters
    ----------
    model: nn.Module
        オートエンコーダー
    x: torch.Tensor
        (件数, 学習に使う列の数) の行の特徴

    Returns
    ----------
    recon: torch.Tensor
        入力と同じ形の再構成
    """
    # 出力が 1 つの定義はテンソル, 仮のモデルと出力が複数の定義は辞書
    outputs = model(**{FEATURE_INPUT: x})
    recon = (outputs[RECON_OUTPUT] if isinstance(outputs, dict)
             else outputs)

    return recon


def autoencoder_parts(
    model: nn.Module, x: torch.Tensor, batch_size: int
) -> np.ndarray:
    """
    行ごと, 列ごとの再構成の二乗誤差を, まとまりごとに求める関数

    Parameters
    ----------
    model: nn.Module
        オートエンコーダー
    x: torch.Tensor
        (件数, 学習に使う列の数) の行の特徴
    batch_size: int
        1 回に渡す行の数

    Returns
    ----------
    parts: np.ndarray
        (件数, 学習に使う列の数) の float64 (行の平均が異常スコア)
    """
    # 評価のモードへの切り替え (学習に戻すのは Trainer)
    device = next(model.parameters()).device
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            chunk = x[start:start + batch_size].to(device)
            error = (reconstruct(model, chunk) - chunk) ** 2
            chunks.append(error.cpu())
    parts = torch.cat(chunks).double().numpy()

    return parts


def fit_distance(x: np.ndarray, ridge: float) -> dict:
    """
    学習用の正常の行の中心と, 共分散の逆の精度行列を数える関数

    Parameters
    ----------
    x: np.ndarray
        (学習用の行の数, 学習に使う列の数) の行の特徴
    ridge: float
        共分散の対角に足す値 (散らばりの無い列でも逆行列を作れるように)

    Returns
    ----------
    distance: dict
        center (中心), precision (精度行列), ridge
    """
    # 中心と, 対角に ridge を足した共分散の逆 (行が 1 つなら散らばりは 0)
    points = x.astype(np.float64)
    center = points.mean(axis=0)
    diff = points - center
    covariance = diff.T @ diff / max(len(points) - 1, 1)
    covariance += np.eye(points.shape[1]) * ridge
    distance = {"center": center, "precision": np.linalg.inv(covariance),
                "ridge": float(ridge)}

    return distance


def precision_root(precision: np.ndarray) -> np.ndarray:
    """
    精度行列の対称な平方根を求める関数

    Parameters
    ----------
    precision: np.ndarray
        (学習に使う列の数, 学習に使う列の数) の float64 の精度行列

    Returns
    ----------
    root: np.ndarray
        (学習に使う列の数, 学習に使う列の数) の float64 の対称な行列 (二乗
        が精度行列. 負の固有値は 0)
    """
    # 対称にした精度行列の固有値の平方根での組み直し
    values, vectors = np.linalg.eigh((precision + precision.T) / 2)
    root = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T

    return root


def distance_parts(x: np.ndarray, distance: dict) -> np.ndarray:
    """
    行ごと, 列ごとの, 二乗の Mahalanobis 距離の分を求める関数

    Parameters
    ----------
    x: np.ndarray
        (件数, 学習に使う列の数) の行の特徴
    distance: dict
        center と precision

    Returns
    ----------
    parts: np.ndarray
        (件数, 学習に使う列の数) の float64 の 0 以上の値 (行の平均が度合
        い. 行の和が二乗の Mahalanobis 距離)
    """
    # 精度行列の対称な平方根で白色化した差の二乗
    center = np.asarray(distance["center"], dtype=np.float64)
    precision = np.asarray(distance["precision"], dtype=np.float64)
    diff = x.astype(np.float64) - center
    parts = (diff @ precision_root(precision)) ** 2

    return parts


def read_splits(dataset: Dataset) -> dict:
    """
    分割ごとの行の特徴, 正解, 行の id を読む関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA の異常の検知の表

    Returns
    ----------
    splits: dict
        分割の名前から x (float32 の配列), y (0 か 1 の配列. 正解が無ければ
        全て 0), ids (行の id), anomalies (説明の異常の行の数)

    Raises
    ----------
    ValueError
        数でない学習に使う列か, 欠損値がある場合
    """
    # 学習に使う列は数だけ (種類の列はデータの分析の段階で one_hot に)
    key = dataset.info["anomaly"]["id"]
    rows = dataset.info["anomaly"].get("rows") or {}
    splits = {}
    for split in dataset.frames:
        try:
            x, y = dataset.arrays(split)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{split} の学習に使う列に数でない列があります. レシピに"
                "「ワンホットエンコード」の手順を足して書き出し直してください "
                f"({error})"
            ) from error
        x = np.array(x, dtype=np.float32)
        if np.isnan(x).any():
            raise ValueError(
                f"{split} の学習に使う列に欠損値があります. レシピに"
                "「欠損の補完」か「欠損のある行の削除」の手順を足して"
                "書き出し直してください"
            )
        labels = (np.zeros(len(x), dtype=np.int64) if y is None
                  else np.asarray(y, dtype=np.int64))
        counts = rows.get(split) or {}
        splits[split] = {"x": x, "y": labels,
                         "ids": dataset.frames[split][key].to_numpy(),
                         "anomalies": int(counts.get("anomaly") or 0)}

    return splits


def check_config(cfg: Any) -> Optional[str]:
    """
    config の異常の検知の設定のエラーを返す関数

    Parameters
    ----------
    cfg: Any
        config (anomaly と model)

    Returns
    ----------
    message: Optional[str]
        エラーメッセージ (無ければ None)
    """
    # 決め方は名前の中から, K と件数の上限は 1 以上の整数
    anomaly = cfg.anomaly
    message = None
    numbers = {"anomaly.k": anomaly.k, "anomaly.capacity": anomaly.capacity}
    wrong = [name for name, value in numbers.items()
             if not isinstance(value, int) or isinstance(value, bool)
             or value < 1]
    if anomaly.score not in SCORE_NAMES:
        message = (f"config の anomaly.score は "
                   f"{' か '.join(SCORE_NAMES)} にしてください (今は "
                   f"{anomaly.score})")
    elif wrong:
        message = (f"config の {', '.join(wrong)} は 1 以上の整数にして"
                   "ください")
    elif anomaly.score == "distance" and not (
        isinstance(anomaly.get("ridge"), (int, float))
        and anomaly.get("ridge") > 0
    ):
        message = "config の anomaly.ridge は 0 より大きい数にしてください"
    elif anomaly.score == "autoencoder" and "model" not in cfg:
        message = ("config に model がありません. 異常スコアの決め方を変えた"
                   "なら, 問題から書き出し直してください")

    return message


def check_splits(splits: dict, cfg: Any) -> Optional[str]:
    """
    分割の行の数と, 最良を選ぶ指標に必要な検証用の行を確かめる関数

    Parameters
    ----------
    splits: dict
        read_splits の結果
    cfg: Any
        config (異常スコアの決め方と監視する指標)

    Returns
    ----------
    message: Optional[str]
        エラーメッセージ (無ければ None)
    """
    # 学習用の正常の行の数と, 検証の loss を数える検証用の正常の行と, 正解の
    # 必要な指標の検証用の異常の行の確認
    message = None
    train = splits.get("train")
    if train is None or len(train["x"]) < 2:
        message = ("学習用の行が 2 行より少ないので, 異常スコアを作れません. 行を"
                   "足すか, 検証用とテスト用の割合を見直して書き出し直して"
                   "ください")
        return message
    valid = splits.get("valid")
    metric = str(cfg.trainer.monitor).split("/", 1)[-1]
    if valid is None or not (valid["y"] == 0).any():
        message = ("検証用の正常の行がありません. 検証の loss を数えるために, "
                   "検証用の割合を 0 より大きくして書き出し直してください")
    elif metric in LABEL_METRICS and not valid["anomalies"]:
        message = (f"検証用に異常の行が無いので, {cfg.trainer.monitor} を"
                   "数えられません. 最良を選ぶ指標を loss (valid/loss) に"
                   "するか, 異常の行が検証用に入るように書き出し直して"
                   "ください")

    return message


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
    # 定義のファイル (ML-CreateArchitecture で組んで保存するまでは None)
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
        学習に使う列の数

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (定義が無いかエラーが無ければ空)
    """
    # ML-ModelControl の確認 (定義の無いうちは読み込み無し. 読めない
    # 定義も例外でなくエラーメッセージ)
    if spec is None:
        return []
    from ml_modelcontrol import validate
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]
    if errors:
        return errors

    # 入力は行の特徴, 出力に再構成
    loaded = yaml.safe_load(spec.read_text(encoding="utf-8")) or {}
    inputs = loaded.get("inputs") or {}
    if list(inputs) != [FEATURE_INPUT]:
        errors.append(f"定義の入力は {FEATURE_INPUT} の 1 つにしてください "
                      f"(今は {list(inputs)})")
    if RECON_OUTPUT not in (loaded.get("outputs") or {}):
        errors.append(f"定義の出力に {RECON_OUTPUT} を入れてください")
    entry = inputs.get(FEATURE_INPUT)
    shape = entry.get("shape") if isinstance(entry, dict) else None
    if isinstance(shape, list) and shape and shape[-1] != width:
        errors.append(f"入力 {FEATURE_INPUT} の最後の次元の大きさを学習に使う列の"
                      f"数 {width} にしてください (今は {shape[-1]})")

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
        学習に使う列の数
    cfg: Any
        config (仮のモデルの縮めた幅と乱数の種)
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
    torch.manual_seed(cfg.experiment.seed)
    model = PlaceholderModel(width, cfg.model.width)

    return model


def anomaly_loaders(
    splits: dict, cfg: Any
) -> tuple[DataLoader, DataLoader, tuple[torch.Tensor, np.ndarray]]:
    """
    学習用の行と, 検証の loss を数える検証用の正常の行の DataLoader を作る
    関数

    Parameters
    ----------
    splits: dict
        read_splits の結果
    cfg: Any
        config (まとまりの大きさ)

    Returns
    ----------
    train_loader: DataLoader
        学習用の行 (正常の行だけ. 混ぜる)
    valid_loader: DataLoader
        検証用の正常の行 (正解が 0 の行)
    valid: tuple[torch.Tensor, np.ndarray]
        検証用の全ての行の特徴と正解 (Precision@K と PR-AUC)
    """
    # 学習用 (正常の行だけ) と, 検証の loss を数える検証用の正常の行
    train_x = torch.tensor(splits["train"]["x"])
    part = splits["valid"]
    normal = torch.tensor(part["x"][part["y"] == 0])
    train_loader = make_train_loader(TensorDataset(train_x),
                                     cfg.data.batch_size)
    valid_loader = DataLoader(TensorDataset(normal),
                              batch_size=cfg.data.batch_size)
    valid = (torch.tensor(part["x"]), part["y"])

    return train_loader, valid_loader, valid


def train_autoencoder(
    splits: dict, cfg: Any, spec: Optional[Path], experiment: Experiment
) -> tuple[nn.Module, str, Any]:
    """
    学習用の正常の行でオートエンコーダーを学ぶ関数

    Parameters
    ----------
    splits: dict
        read_splits の結果
    cfg: Any
        config
    spec: Optional[Path]
        プロジェクトの定義 (無ければ None)
    experiment: Experiment
        実験

    Returns
    ----------
    model: nn.Module
        学習した後の重みのモデル (CPU)
    weights: str
        評価する重みの名前 (最良のモデルか, 最後のエポックの重み)
    epoch: Any
        評価する重みのエポック
    """
    # 学習用と検証用の行
    train_loader, valid_loader, valid = anomaly_loaders(splits, cfg)

    # モデルの組み立てと学習 (定義がまだ無ければ仮のモデル)
    spec, base_dir = spec_file(spec, experiment)
    if spec is None:
        experiment.logger.info(
            f"モデルの定義 ({cfg.model.spec or '場所なし'}) が無いので, "
            "仮のモデル (PlaceholderModel) で学習します. モデルの作成・選定の段階で組んだ定義を"
            "その場所に置くと, 定義のモデルで学習します"
        )
    model = make_model(valid[0].shape[1], cfg, spec, base_dir)
    trainer = AnomalyTrainer(model, experiment, valid, cfg)
    trainer.fit(train_loader, valid_loader)

    # 学習した後の重みは, 最良のモデルに戻した場合だけ最良のエポック
    # (select_best: false などは最後)
    best = trainer.final_weights == "best"
    epoch = trainer.checkpoint.best_epoch if best else trainer.epoch
    weights = "最良のモデル" if best else "最後のエポックの重み"
    print(f"評価する重み: {weights} (エポック {epoch})")
    if best:
        print(f"ベストの {cfg.trainer.monitor}: "
              f"{trainer.checkpoint.best_value}")
    model = trainer.model.cpu().eval()

    return model, weights, epoch


def validate_distance(
    splits: dict, distance: dict, cfg: Any, experiment: Experiment
) -> None:
    """
    中心と精度行列をバッファに持つモデルを Trainer で検証し, 他の実験と
    同じ run.json, history.csv, final_model.pt を残す関数

    Parameters
    ----------
    splits: dict
        read_splits の結果
    distance: dict
        fit_distance の結果
    cfg: Any
        config
    experiment: Experiment
        実験

    Returns
    ----------
    None
    """
    # パラメータの無いモデルの, Optimizer と学習のフェーズの無い検証だけの
    # 計算 (更新は 0 回. バッファは distance と同じ値のまま)
    train_loader, valid_loader, valid = anomaly_loaders(splits, cfg)
    model = DistanceModel(distance)
    trainer = DistanceTrainer(model, experiment, valid, cfg)
    trainer.fit(train_loader, valid_loader)
    print(f"ベストの {cfg.trainer.monitor}: {trainer.checkpoint.best_value}")


def normal_summary(scores: np.ndarray) -> dict:
    """
    学習用の正常の行の異常スコアの分布をまとめる関数

    Parameters
    ----------
    scores: np.ndarray
        学習用の行の異常スコア

    Returns
    ----------
    summary: dict
        rows, mean, p50, p90, p95, p99, max (異常スコアの読み方の目安)
    """
    # 分位点は線形の補間
    summary = {"rows": int(len(scores)), "mean": float(scores.mean())}
    for point in (50, 90, 95, 99):
        summary[f"p{point}"] = float(np.percentile(scores, point))
    summary["max"] = float(scores.max())

    return summary


def distribution_rows(scores: np.ndarray) -> list[dict]:
    """
    異常スコアの分布の曲線 (0 から 1 の 0.05 刻みの分位点) の行を作る関数

    Parameters
    ----------
    scores: np.ndarray
        分割の行の異常スコア

    Returns
    ----------
    rows: list[dict]
        quantile と score の行
    """
    # 21 点の分位点
    rows = [{"quantile": round(step * 0.05, 2),
             "score": float(np.quantile(scores, step * 0.05))}
            for step in range(21)]

    return rows


def top_rows(
    part: dict, scores: np.ndarray, parts: np.ndarray, key: str,
    features: list, k: int
) -> list[dict]:
    """
    異常スコアの高い順の上位 K 行の要約を作る関数

    Parameters
    ----------
    part: dict
        分割の ids
    scores: np.ndarray
        分割の行の異常スコア
    parts: np.ndarray
        分割の行ごと, 列ごとの異常スコアの分
    key: str
        行の id の列の名前
    features: list
        学習に使う列の名前
    k: int
        行の数

    Returns
    ----------
    rows: list[dict]
        rank, 行の id, score, column (最も大きい分の列), column_share
        (異常スコアのうちその列の分の割合)
    """
    # 異常スコアの高い順 (同じ異常スコアは前の行からの安定な並べ替え)
    order = np.argsort(-scores, kind="stable")[:k]
    rows = []
    for rank, index in enumerate(order, 1):
        column = int(np.argmax(parts[index]))
        total = float(parts[index].sum())
        value = part["ids"][index]
        rows.append({
            "rank": rank,
            key: value.item() if isinstance(value, np.generic) else value,
            "score": float(scores[index]), "column": features[column],
            "column_share": (float(parts[index][column]) / total
                             if total else None),
        })

    return rows


def evaluate_splits(
    experiment: Experiment, splits: dict, found: dict, info: dict, cfg: Any
) -> None:
    """
    学習用の他の分割ごとに, 異常スコアの評価を evaluations/ に書く関数

    Parameters
    ----------
    experiment: Experiment
        実験
    splits: dict
        read_splits の結果
    found: dict
        分割の名前から scores と parts
    info: dict
        id (行の id の列), features, weights, epoch, score (決め方の名前)
    cfg: Any
        config (K と件数の上限)

    Returns
    ----------
    None
    """
    # 異常の行があれば Precision@K と PR-AUC, 無ければ異常スコアの分布と
    # 上位の行の要約
    k = cfg.anomaly.k
    # 分割の名前は ML-Inference の表から
    from ml_inference import SPLIT_NAMES
    for split, title in [(name, SPLIT_NAMES[name]) for name in SPLITS]:
        if split not in splits:
            continue
        part = splits[split]
        scores = found[split]["scores"]
        names = {"split": title, "rows": len(scores), "k": k,
                 "anomalies": part["anomalies"], "score": info["score"],
                 "capacity": cfg.anomaly.capacity,
                 "weights": info["weights"]}
        if part["anomalies"]:
            # 比べる相手は無作為に K 件を選ぶ場合 (Precision@K の期待値は
            # 分割の中の異常の割合)
            found_k = precision_at_k(scores, part["y"], k)
            chance = float(np.mean(part["y"]))
            row = {"rows": len(scores), "anomalies": part["anomalies"],
                   "k": k, "precision_at_k": found_k,
                   "average_precision": average_precision(scores,
                                                          part["y"]),
                   "precision_at_k_baseline": chance,
                   "precision_at_k_diff": found_k - chance}
            experiment.logger.info(
                f"{title} (上位 {k} 件): Precision@K "
                f"{row['precision_at_k']:.4f} (無作為に選ぶ場合 "
                f"{chance:.4f}), PR-AUC {row['average_precision']:.4f}"
            )
            save_evaluation(
                experiment, f"{EVALUATION}_{split}", row, split,
                description=EVALUATION_TEXT.format(**names),
                baseline=BASELINE_NAME, epoch=info["epoch"],
                better=EVALUATION_BETTER
            )
            continue
        experiment.logger.info(
            f"{title}の行に異常の正解が無いので, 異常スコアの分布と上位 {k} 行"
            "の要約を書きます"
        )
        save_evaluation(
            experiment, f"{DISTRIBUTION}_{split}", distribution_rows(scores),
            split, description=DISTRIBUTION_TEXT.format(**names),
            kind="curve", x="quantile", epoch=info["epoch"]
        )
        save_evaluation(
            experiment, f"{TOP}_{split}",
            top_rows(part, scores, found[split]["parts"], info["id"],
                     info["features"], k),
            split, description=TOP_TEXT.format(**names), epoch=info["epoch"]
        )


def write_results(
    run_dir: Path, dataset: Path, splits: dict, found: dict, info: dict,
    distance: Optional[dict], labeled: bool, cfg: Any
) -> None:
    """
    行ごとの異常スコア, 異常スコアの決め方と前処理のレシピを実験のディレクトリに
    書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    dataset: Path
        ML-EDA の異常の検知の表のディレクトリ (recipe.yaml をコピーする)
    splits: dict
        read_splits の結果
    found: dict
        分割の名前から scores
    info: dict
        id (行の id の列), features
    distance: Optional[dict]
        距離の中心と精度行列 (オートエンコーダーは None)
    labeled: bool
        データセットに異常の正解の列があるか
    cfg: Any
        config (異常スコアの決め方, K と件数の上限)

    Returns
    ----------
    None
    """
    # 行の id, 分割, 異常スコア, 正解の表 (正解の無い表と unlabeled の正解は空欄)
    tables = []
    for split, part in splits.items():
        known = labeled and split != "unlabeled"
        tables.append(pd.DataFrame({
            info["id"]: part["ids"], "split": split,
            "score": found[split]["scores"],
            "anomaly": pd.array(part["y"] if known
                                else [None] * len(part["y"]),
                                dtype="Int64"),
        }))
    pd.concat(tables, ignore_index=True).to_csv(run_dir / SCORES_FILE,
                                                index=False)

    # 推論の段階が読む前処理のレシピのコピーと異常スコアの決め方 (新しい行は
    # レシピの前処理の後の features から)
    shutil.copy(dataset / "recipe.yaml", run_dir / RECIPE_FILE)
    scorer = {
        "format_version": SCORER_VERSION, "score": str(cfg.anomaly.score),
        "recipe": RECIPE_FILE, "scores": SCORES_FILE,
        "features": list(info["features"]),
        "id": info["id"], "capacity": int(cfg.anomaly.capacity),
        "k": int(cfg.anomaly.k),
        "normal": normal_summary(found["train"]["scores"]),
        "model": ({"input": FEATURE_INPUT, "output": RECON_OUTPUT}
                  if distance is None else None),
        "distance": None if distance is None else {
            "center": distance["center"].tolist(),
            "precision": distance["precision"].tolist(),
            "ridge": distance["ridge"],
        },
    }
    text = json.dumps(scorer, ensure_ascii=False, indent=2)
    (run_dir / SCORER_FILE).write_text(text + "\\n", encoding="utf-8")


def make_inference(
    cfg: Any, spec: Optional[Path], run_dir: Path, experiment: Experiment
) -> None:
    """
    ML-Inference の異常スコアの推論パッケージを, 実験の中の inference/ に作る関数

    Parameters
    ----------
    cfg: Any
        config (異常スコアの決め方, 元の表の場所, 推論パッケージの名前)
    spec: Optional[Path]
        ML-ModelControl の定義のファイル (オートエンコーダー. 無ければ None)
    run_dir: Path
        実験のディレクトリ (行ごとの異常スコアと異常スコアの決め方を書いた後)
    experiment: Experiment
        実験 (train.log に記録する)

    Returns
    ----------
    None
    """
    # 定義が無い仮のモデルの推論パッケージの省略
    autoencoder = cfg.anomaly.score == "autoencoder"
    if autoencoder and spec is None:
        experiment.logger.info(
            "仮のモデル (PlaceholderModel) は ML-ModelControl の定義が無い"
            "ので, 推論パッケージを作りません. config の model.spec の場所に"
            "定義を置くと, 学習の後に作ります"
        )
        return

    # 定義をコピーできなかった実験の推論パッケージの省略 (推論パッケージは実験にコピーした定義を読む)
    if autoencoder and experiment.model_spec_path is None:
        experiment.logger.info(
            "モデルの定義を実験にコピーできなかったので, 推論パッケージを作りません "
            "(理由は source.yaml の model_spec の status)"
        )
        return

    # 元の表 (config の data.source) との異常スコアの比べ (元の表が無ければ
    # 省略)
    data = None
    if cfg.data.source:
        path = PROJECT_DIR / str(cfg.data.source)
        data = path if path.is_file() else None
    if data is None:
        experiment.logger.info(
            f"元の表 (config の data.source: {cfg.data.source}) が無いので,"
            " 推論パッケージの異常スコアを実験の異常スコアと比べません"
        )

    # 約束に合わない場合の ML-Inference のエラーメッセージの警告と, 学習の結果の
    # 保存
    from ml_inference import make_anomaly_bundle
    options = {**OPTIONS, **({"loader": LOADER} if LOADER else {})}
    try:
        info = make_anomaly_bundle(
            run_dir / INFERENCE_DIR, run_dir, name=cfg.experiment.name,
            data=data, options=options if data is not None else None
        )
    except (ValueError, FileNotFoundError) as error:
        experiment.logger.warning(
            "成果物か定義が異常スコアの推論パッケージの約束に合わないので, "
            f"推論パッケージを作れません: {error}"
        )
        return
    check = info["anomaly"]["check"]
    compared = ("異常スコアは比べず" if check is None
                else f"異常スコアの一致 {check['agreement'] * 100:.1f} % "
                f"({check['rows']} 行. 差の最大 {check['max_diff']:.3g})")
    experiment.logger.info(
        f"推論パッケージ (異常スコア): {INFERENCE_DIR}/ ({compared}. "
        f"${capacity_name} {info['decision']['capacity']}. バージョン "
        f"{info['format_version']})"
    )
    for note in info["notes"]:
        experiment.logger.warning(f"推論パッケージの注意: {note}")


def main() -> None:
    """
    学習用の正常の行から異常スコアの決め方を作り, 行ごとの異常スコアと評価と成果物
    を残す関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # config とデータセット (無ければ書き出しの案内)
    cfg, diff = load_project_config(str(PROJECT_DIR))
    path = PROJECT_DIR / cfg.data.dataset
    if not (path / "dataset.yaml").is_file():
        print(f"{path} がありません. README の「次にすること」の 1 で, "
              "異常の検知の表を書き出してください")
        sys.exit(1)
    message = check_config(cfg)
    if message:
        print(message)
        sys.exit(1)
    dataset = load_dataset(path)
    if dataset.info.get("task") != "anomaly" or not isinstance(
        dataset.info.get("anomaly"), dict
    ):
        print(f"{path} は異常の検知の表ではありません (タスク "
              f"{dataset.info.get('task')}). task: anomaly のレシピで書き出"
              "してください")
        sys.exit(1)
    key = str(dataset.info["anomaly"]["id"])
    if key in ASSIGNED_COLUMNS:
        print(f"行の id の列 {key} は行ごとの異常スコアの表の列 ("
              f"{', '.join(ASSIGNED_COLUMNS)}) と同じ名前です. 名前を変えて"
              "書き出し直してください")
        sys.exit(1)

    # 分割ごとの行の特徴, 正解, 行の id (数でない列と欠損値で停止)
    try:
        splits = read_splits(dataset)
    except ValueError as error:
        print(error)
        sys.exit(1)
    message = check_splits(splits, cfg)
    if message:
        print(message)
        sys.exit(1)
    features = list(dataset.features)
    width = len(features)

    # モデルの定義の確認 (オートエンコーダーだけ. エラーなら出力先を作る前の
    # 停止)
    autoencoder = cfg.anomaly.score == "autoencoder"
    spec = project_spec(cfg) if autoencoder else None
    errors = spec_errors(spec, width)
    if errors:
        print(f"{spec} の定義にエラーがあります. README の「次にすること」の "
              "2 で直してください")
        print("\\n".join(f"- {message}" for message in errors))
        sys.exit(1)

    # 何の実験か (役割, 出力の形, 異常スコアを出すもの, 作り方は問題の
    # 設定から)
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))
    write_task(experiment, {"role": ROLE, "output": OUTPUT,
                            "what": PREDICT, "method": METHOD})
    counts = ", ".join(f"{split} {len(part['x'])} 行 (異常 "
                       f"{part['anomalies']} 行)"
                       for split, part in splits.items())
    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}異常スコアの決め方: "
        f"{SCORE_NAMES[cfg.anomaly.score]}. 行: {counts}. 学習に使う列: "
        f"{width}. K: {cfg.anomaly.k}"
    )

    # 異常スコアの決め方 (オートエンコーダーは学習, 距離は中心と精度行列をバッファに
    # 持つモデルの検証) と, 全ての分割の行ごと, 列ごとの異常スコアの分
    distance = None
    if autoencoder:
        model, weights, epoch = train_autoencoder(splits, cfg, spec,
                                                  experiment)
        found = {}
        for split, part in splits.items():
            parts = autoencoder_parts(model, torch.tensor(part["x"]),
                                      cfg.data.batch_size)
            found[split] = {"parts": parts, "scores": parts.mean(axis=1)}
    else:
        distance = fit_distance(splits["train"]["x"], cfg.anomaly.ridge)
        validate_distance(splits, distance, cfg, experiment)
        weights, epoch = "学習用の正常の行の中心と精度行列", None
        found = {}
        for split, part in splits.items():
            parts = distance_parts(part["x"], distance)
            found[split] = {"parts": parts, "scores": parts.mean(axis=1)}

    # 実験だけで見直すための問題の設定のコピー (元の問題の場所
    # origin も. モデルの定義のコピーは ML-Found の start_experiment)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")
    print(f"保存先: {run_dir}")

    # 異常スコアの評価の evaluations/ への書き出しと, 行ごとの異常スコアと決め方の
    # 実験への書き出し
    info = {"id": key, "features": features, "weights": weights,
            "epoch": epoch, "score": SCORE_NAMES[cfg.anomaly.score]}
    evaluate_splits(experiment, splits, found, info, cfg)
    write_results(run_dir, path, splits, found, info, distance,
                  dataset.target is not None, cfg)
    experiment.logger.info(
        f"行ごとの異常スコア: {SCORES_FILE}. 異常スコアの決め方: {SCORER_FILE} "
        f"(${capacity_name} {cfg.anomaly.capacity})"
    )

    # 成果物から ML-Inference の推論パッケージ
    make_inference(cfg, spec, run_dir, experiment)


if __name__ == "__main__":
    main()
'''

# config の基準 (ML-Found のプロジェクトの形)
ANOMALY_CONFIG = Template('''# ML-Found が使う設定 (ML-Quest が問題から書き出したテンプレート)
$requires
experiment:
  name: $experiment
  seed: 0
$device$training
# プロジェクト固有の設定
data:
  # ML-EDA の異常の検知の表 (task: anomaly. プロジェクトのディレクトリから.
  # 学習用は正常の行だけ)
  dataset: $dataset
  # 入れた表のコピー (プロジェクトのディレクトリから. 推論パッケージの作成が
  # 異常スコアを実験の異常スコアと比べる元の表. 入れていなければ null)
  source: $source
  # 行のバッチの大きさ
  batch_size: 128

anomaly:
  # 異常スコアの決め方 (autoencoder はオートエンコーダーの再構成誤差, distance は
  # 学習用の正常の行の中心からの距離)
  score: $score
  # 評価の上位 K 件の K (既定は${capacity_name})
  k: $k
  # ${capacity_name} (人が 1 回に確認する件数. 異常スコアの高い順に回す)
  capacity: $capacity
$tail''')

# 自己符号化器の学習の設定
ANOMALY_TRAINING = Template('''
optimizer:
  name: AdamW
  params:
    lr: 0.001

trainer:
  epochs: 30
  grad_clip_norm: 1.0
  # 問題の「最良を選ぶ指標」(valid/loss は検証用の正常の行の再構成
  # 誤差で, 小さいほど良い. valid/average_precision と
  # valid/precision_at_k は検証用の行の異常スコアの PR-AUC と Precision@K
  # で, 大きいほど良い)
  monitor: $monitor
  mode: $mode
''')

# 自己符号化器のモデルの設定
ANOMALY_MODEL = Template('''
model:
  # ML-ModelControl の形のモデルの定義 (モデルの作成・選定の段階で組んで, この
  # 場所に保存する. 入力は行の特徴 x, 出力に再構成 recon)
  spec: models/model.yaml
$placeholder  # 仮のモデルの縮めた幅
  width: 8
''')

# 距離に基づく度合いのデバイス (中心と精度行列を float64 のバッファに持つ)
ANOMALY_DEVICE = """  # 中心と精度行列を float64 のバッファに持つので CPU
  device: cpu
"""

# 距離に基づく度合いの検証の設定 (ML-Found の学習するパラメータの無い
# モデルの扱い. 学習しないので Optimizer の設定は書かない)
ANOMALY_CHECKING = """
trainer:
  # 中心と精度行列は学習しないので, 検証用の正常の行の異常スコアの平均の
  # 1 回だけの検証
  epochs: 1
  monitor: valid/loss
  mode: min
"""

# 距離に基づく度合いの設定
ANOMALY_DISTANCE = Template('''  # 共分散の対角に足す値 (散らばりの無い列でも精度行列を作れるように)
  ridge: $ridge
''')


def anomaly_script(problem: dict, literal: Callable) -> str:
    """
    問題の設定から, 異常の度合いを作って評価するスクリプトを作る関数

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
    # 頭 (元の表の読み方は問題の手元のデータの読み方) と学習の流れ
    names = {item["value"]: item["label"] for item in ANOMALY_SCORES}
    options = get_value(problem, "data.options")
    head = Template(ANOMALY_HEAD).substitute(
        feature_input=literal(FEATURE_INPUT),
        recon_output=literal(RECON_OUTPUT),
        name=literal(str(problem.get("name", ""))),
        loader=literal(get_value(problem, "data.loader")),
        options=literal(options if isinstance(options, dict) else {}),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        method=literal(active_value(problem, f"{PART}.method")),
        score_names=literal(names),
        capacity_name=CAPACITY_NAME,
        assigned_columns="[\n" + "".join(
            f"    {json.dumps(name)},\n" for name in ANOMALY_ASSIGNED
        ) + "]",
    )
    # train.log の初めの行の度合いを出すもの (空なら省略)
    made = ("異常スコア: {PREDICT}. "
            if active_value(problem, f"{PART}.what") else "")
    script = head + Template(ANOMALY_MAIN).substitute(
        predict_log=made, capacity_name=CAPACITY_NAME
    )
    script = add_train_loader(script)

    return script


def anomaly_config(
    experiment: str, stages: dict, dataset: str, requires: str,
    spec_exists: bool = False, source: Optional[str] = None
) -> str:
    """
    異常の検知の config の基準を作る関数

    Parameters
    ----------
    experiment: str
        実験の名前
    stages: dict
        受け渡し
    dataset: str
        異常の検知の表の場所 (プロジェクトのディレクトリから)
    requires: str
        一番上の requires の行 (skeleton.requires_text)
    spec_exists: bool = False
        書き出し先に定義 (models/model.yaml) が既にあるか (あれば
        model.placeholder を書かない)
    source: Optional[str] = None
        写した表の場所 (プロジェクトのディレクトリから. 入れていなければ
        None)

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    # 自己符号化器は学習とモデル, 距離はデバイス, 検証と対角に足す値
    anomaly = stages["anomaly"]
    training = stages["training"]
    device = ""
    if anomaly["score"] == "autoencoder":
        middle = ANOMALY_TRAINING.substitute(monitor=training["monitor"],
                                             mode=training["mode"])
        tail = ANOMALY_MODEL.substitute(
            placeholder="" if spec_exists else ANOMALY_PLACEHOLDER
        )
    else:
        device = ANOMALY_DEVICE
        middle = ANOMALY_CHECKING
        tail = ANOMALY_DISTANCE.substitute(ridge=ANOMALY_RIDGE)
    text = ANOMALY_CONFIG.substitute(
        requires=requires, experiment=json.dumps(experiment,
                                                 ensure_ascii=False),
        device=device, training=middle,
        dataset=json.dumps(dataset, ensure_ascii=False),
        source=json.dumps(source, ensure_ascii=False),
        score=json.dumps(anomaly["score"]), k=json.dumps(anomaly["k"]),
        capacity=json.dumps(anomaly["capacity"]), tail=tail,
        capacity_name=CAPACITY_NAME,
    )

    return text


def anomaly_name(problem: dict) -> str:
    """
    異常の検知の骨組みの, 実験の名前の元を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    raw: str
        役割と度合いの決め方 (anomaly_autoencoder など)
    """
    # 目的の列とタスクの代わり
    raw = f"anomaly_{active_value(problem, f'{PART}.anomaly.score')}"

    return raw


def anomaly_readme(
    problem: dict, stages: dict, dataset: str, raw: Optional[str]
) -> str:
    """
    異常の検知のプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    stages: dict
        受け渡し
    dataset: str
        異常の検知の表の場所 (プロジェクトのディレクトリから)
    raw: Optional[str]
        写した表の場所 (プロジェクトのディレクトリから. 入れていなければ
        None)

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 筋道の要約
    anomaly = stages["anomaly"]
    autoencoder = anomaly["score"] == "autoencoder"
    names = {item["value"]: item["label"] for item in ANOMALY_SCORES}
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, "
             "ML-Found の学習のプロジェクトのテンプレート (正常の行が多い表の, 行ごとの"
             "異常スコアを作り, 異常スコアの評価と推論の段階が読む成果物を"
             "残す).", "",
             "## 課題から行動まで", ""]
    lines += [f"- {sentence}" for sentence in describe(problem)]

    # 1. データ (ML-EDA の異常の検知の表)
    columns = ", ".join(f"`{name}`" for name in anomaly["columns"])
    label = (f"異常の正解の列は `{anomaly['label']}` (正解の欠損のある行は"
             "正常と見なす `split.unlabeled: normal`)" if anomaly["label"]
             else "異常の正解は無い (全ての行を正常と見なす)")
    key = (f"`{anomaly['id']}`" if anomaly["id"]
           else "行の位置 (`row_id`)")
    libraries = ("ML-EDA, ML-Found, ML-ModelControl, ML-Inference"
                 if autoencoder else "ML-EDA, ML-Found, ML-Inference")
    lines += [
        "", "## 次にすること", "",
        f"学習する環境には {libraries} を入れる (config の `requires` の"
        "機能. 足りなければ学習の前に入れ方を示して止まる"
        + (". ML-ModelControl は定義を置くと使う)." if autoencoder
           else ")."), "",
        "1. **データの分析** (ML-EDA): ML-EDA の異常の検知の表 "
        "(バージョン 1 の `task: anomaly`) を config の `data.dataset` の場所 "
        f"(`{dataset}`) に書き出す. データの分析の段階の「この問題から始める」か, "
        "ML-Quest の `recipe_from` のレシピのテンプレートで ML-EDA の "
        f"`export_dataset` を使う. 異常スコアに使う列は {columns}, {label}, "
        f"行の id は {key}. 学習用は正常の行だけで, 異常の行は検証用とテスト"
        "用に入る. テンプレートは数の列だけを読むので, 欠損値は `impute` か "
        "`drop_missing` で無くし, 種類の列は `one_hot` にする"
        + (f". 入れた表はこのフォルダの `{raw}` にコピーした" if raw
           else ""),
    ]

    # 2. モデル (自己符号化器だけ)
    if autoencoder:
        lines.append(
            "2. **モデルの作成・選定** (ML-ModelControl): モデルの作成・選定の段階で組んだ定義を"
            ", config の `model.spec` の"
            "場所 (`models/model.yaml`) に保存する. 入力は行の特徴 `x` ((件"
            "数, 学習に使う列の数) の float32) の 1 つ, 出力に入力と同じ形の"
            "再構成 `recon`. 学習に使う列の数は `train.log` の初めの行に"
            "出る. ML-ModelControl の同梱の例 `tabular_autoencoder` の入力と"
            "出力の幅を列の数に合わせて使える. 定義が無いうちは, `train.py` "
            "の `PlaceholderModel` (目印 TODO. 動くことを確かめるだけの小さな"
            "モデル) で学習する (config の `model.placeholder: true` がその"
            "目印)"
        )
    else:
        lines.append(
            "2. **モデルの作成・選定**: 不要な (距離に基づく異常スコアは学習用の"
            "正常の行の中心と精度行列を数えるだけで, モデルの定義を使わない)"
        )

    # 3. 学習と評価
    monitor = stages["training"]["monitor"]
    k = anomaly["k"]
    how = (
        "`python train.py`. 学習用の正常の行の再構成と入力の二乗誤差で"
        "オートエンコーダーを学び, 検証用の正常の行の loss と, 検証用に異常の行が"
        "あれば異常スコアの Precision@K と PR-AUC を数える. 検証用の "
        f"`{monitor}` が最も良いモデルを選ぶ"
        if autoencoder else
        "`python train.py`. 学習用の正常の行の平均 (中心) と, 共分散の"
        "対角に config の `anomaly.ridge` を足した行列の逆 (精度行列) を"
        "数え, それをバッファに持つ学習するパラメータの無いモデルで, "
        "検証用の正常の行の異常スコアの平均 (`valid/loss`) と, 検証用に異常の"
        "行があれば異常スコアの Precision@K と PR-AUC を 1 回数える (学習"
        "の繰り返しは無い)"
    )
    lines.append(
        f"3. **学習・評価** (ML-Found): {how}. 異常スコアは "
        f"{names[anomaly['score']]}で, 大きいほど異常. 学習の後に, 検証用, "
        "テスト用と正解の欠損のある行の分割ごとに, 異常の行があれば上位 K 件 "
        f"(K = {k}. config の `anomaly.k`. 既定は{CAPACITY_NAME}) の"
        " Precision@K, PR-AUC と, 無作為に K 件を選ぶ場合との Precision@K の"
        "差を `evaluations/anomaly_<分割>.json` に, 無ければ"
        "異常スコアの分布 (`evaluations/anomaly_scores_<分割>.json`) と上位 K "
        "行の要約 (`evaluations/anomaly_top_<分割>.json`. 行の id, 異常スコア,"
        " 最も外れた列) を書く. 結果は `outputs/<実験の名前>/<日付>/<時刻>/` "
        "に残る (`task.yaml`, 状態 `run.json`, 指標 `history.csv`, "
        + ("学習した重み `final_model.pt`, " if autoencoder
           else "中心と精度行列がある `final_model.pt`, ")
        + "行ごとの異常スコア `anomaly_scores.csv`, 異常スコアの決め方 "
        "`anomaly_scorer.json` と前処理のレシピのコピー `anomaly_recipe.yaml`)"
    )

    # 4. 推論
    lines += [
        "4. **推論** (ML-Inference): 学習の後に, 実験の異常スコアの"
        "決め方 `anomaly_scorer.json` と前処理のレシピのコピー "
        "`anomaly_recipe.yaml` "
        + ("と, 学習した重みとコピーした定義 " if autoencoder else "")
        + "から, ML-Inference の異常スコアの推論パッケージを実験の `inference/` に"
        "作る (config の `data.source` の元の表があれば, 推論パッケージの異常スコアを"
        "実験の異常スコアと比べて `train.log` に書く"
        + (". 仮のモデルでは作らない" if autoencoder else "")
        + "). 推論パッケージは新しい行にレシピの前処理をかけて異常スコアを出す. 推論の 1 回"
        f"で, 異常スコアの高い順に{CAPACITY_NAME} "
        f"({anomaly['capacity']} 件. 人が 1 回に確認する件数. config の "
        "`anomaly.capacity`) まで人の"
        "確認に回す (受け渡しの推論の意思決定 `{type: triage, capacity}` "
        "は ML-Inference の異常スコアの推論パッケージが読む形)",
        "", "`train.py` の目印 (TODO) の所 (モデル) は書き足す. 問題を変えた"
        "ら, 書き出し直すか手で直す.", "",
    ]
    text = "\n".join(lines)

    return text
