# 部品の組で組み立てる学習のプロジェクトの, 共通の骨と書き出し. 骨は出力の形と
# 作り方に依らない流れだけを持ち, 部品 (assembly_parts.py) を決まった口に
# 差す. 型 assembly の問題は make_project が assembly_files で書き出す.
# write_assembly は, 今の型の組を部品の組で書き出して比べるテストのために
# 置き, 使う人には出さない
import ast
import copy
from pathlib import Path
from string import Template
from typing import Optional, Union

import yaml

from ml_quest.assembly_parts import (
    OPTIONAL_PORTS, array_complex, method_part, output_part
)
from ml_quest.baseline_skeleton import predict_log
from ml_quest.data import copy_data
from ml_quest.handoff import build_stages
from ml_quest.loaders import add_train_loader
from ml_quest.problem import (
    active_value, data_location, get_value, questions, set_value,
    upgrade_problem
)
from ml_quest.questions import PART
from ml_quest.skeleton import (
    BASED_CONTENT_INPUTS, CONTENT_INPUTS, DECISION_LOG, DROPPED_FIX,
    DROPPED_TODO, EXPERIMENT, FEED, INPUTS_LOG, TRIVIAL_METRIC_NAMES,
    checked_input, config_text, content_text, data_errors,
    default_decision_text, errors_message, errors_section, is_decision_id,
    literal, metric_constants, method_label, process_task, project_check,
    spaced_name
)
from ml_quest.theme import without_theme

# 骨が部品に渡す名前の組 (部品のコードが, 自分で定めずに使ってよい骨の
# 名前). 骨の入口 (ConstantCaller, ModelCaller, SavedCaller, count_items,
# verdict_split),
# 学習の step と正解の形 (Step, train_tensors), 学習用の DataLoader の作り方
# (make_train_loader), 正解の列の名前, モデルへの渡し方, 指標の定数, 判定の
# 表の分割の名前, プロジェクトの場所と, 骨が読み込む名前
SKELETON_NAMES = (
    "ConstantCaller", "ModelCaller", "SavedCaller", "count_items",
    "verdict_split",
    "Step", "train_tensors", "make_train_loader", "column_names", "feed",
    "INPUT_ROWS", "INPUT_NAMES",
    "TRIVIAL_METRIC", "TRIVIAL_METRIC_NAME", "TRIVIAL_SPLITS", "PROJECT_DIR",
    "TEST_NAME",
    "save_evaluation", "Dataset", "load_dataset",
    "Experiment", "Any", "Optional", "Path", "np", "torch", "nn",
    "DataLoader", "TensorDataset",
)

# 骨が読み込むライブラリの名前 (部品の imports と合わせて書く)
BASE_IMPORTS = {
    "ml_eda": ("Dataset", "load_dataset", "model_inputs"),
    "ml_found": (
        "Experiment", "Trainer", "load_project_config", "save_evaluation",
        "start_experiment",
    ),
    "ml_inference": ("make_bundle",),
    "ml_modelcontrol": ("build_model", "validate"),
}

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字は, コードを壊さないように JSON の文字列で埋め込み
HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が部品の組で書き出した学習の
スクリプト

共通の骨に, 出力の部品「$output_name」と作り方の部品「$method_name」を
差したもの. テンプレートなので, 問題に合わせて書き足す
"""
from pathlib import Path
import shutil
import sys
from typing import $typing

import numpy as np
${pandas}import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

$imports

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, 予測すること
PROBLEM_NAME = $name
PREDICT = $predict

# 推論パッケージの意思決定と結論の既定値 (問題の損得と制約から)
DECISION = $decision
CONCLUSION: Optional[dict] = $conclusion$process_task

# 結果の良し悪しの判定の表 (evaluations/trivial_<分割>.json) の分割の名前
TRIVIAL_SPLITS = {"test": "テスト用", "valid": "検証用"}

# 差した部品の識別子 (出力の部品と作り方の部品)
OUTPUT_PART = $output_part
METHOD_PART = $method_part

# 1 バッチの確認で使う乱数の種 (学習の乱数とは別で, 確認の後に元へ戻すもの)
CHECK_SEED = 0

# テスト用の評価の記録に書く, 問題の設定で選んだ指標の名前
TEST_NAME = $test_name

# データセットの入力の名前 (ML-EDA の model_inputs の順. main がデータ
# セットから決める. 出力の部品が, 定義の入力に名前で渡すときに使う)
INPUT_NAMES: list[str] = []
'''

# 判定の表の列の名前の既定 (出力の部品が column_names を定めれば骨から抜く.
# 骨の途中に置くので, 後ろに足す DEFAULT_PORTS とは分ける)
COLUMN_NAMES = '''

def column_names(dataset: Dataset, count: int) -> list[str]:
    """
    正解の列の名前を, モデルの出力の列の順に返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    count: int
        正解の列の数

    Returns
    ----------
    names: list[str]
        データセットの正解の列の順の名前. 名前の数が列の数と違えば
        「列 1」「列 2」の順
    """
    # 正解の列が 1 つなら target, 複数なら targets
    names = list(dataset.targets or [dataset.target])
    if len(names) != count:
        names = [f"列 {number + 1}" for number in range(count)]

    return names
'''

# テスト用の評価を train.log に書く行の既定 (出力の部品が log_test を定めれば
# TEST_CALL に替える. 今ある部品の書き出しを変えないように, 関数にしない)
TEST_LINES = '''\
    value = metric_value(numerators, denominators, TRIVIAL_METRIC)
    experiment.logger.info(f"テスト用の{TEST_NAME}: {value:,.4f}")
'''
TEST_CALL = '''\
    log_test(experiment, numerators, denominators, state)
'''

# 判定の表の説明に足す文を決める行と, 出力の部品が marked_rows を定めたとき
# に, その後ろに足す行
NOTE_LINES = '''\
    notes = "".join(item["note"] for item in reference_metrics(state)
                    if any(row.get("metric") == item["metric"]
                           for row in rows))
'''
MARK_LINES = '''\
    # 判定に使わない行の印と, その理由
    rows, reason = marked_rows(rows, dataset, split, state)
    notes += reason
'''

# 骨の入口と, 判定の表を書く流れ (出力の形に依る所は出力の部品の口を呼ぶ)
ENTRIES = '''

class ModelCaller:
    def __init__(
        self, model: nn.Module, state: dict, device: Any, batch_size: int
    ):
        # モデル, 出力の部品が使う値, 数えるときの機器と 1 度に渡す件数,
        # 分割ごとの予測の控え
        self.model = model
        self.state = state
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.saved: dict = {}

    def predictions(self, dataset: Dataset, split: str) -> Any:
        """
        分割の全ての件の予測を返す関数 (分割ごとに 1 度だけ求めて控える)

        学習の前に作れば微調整の前のモデルの予測になる. 学習の後の予測は
        学習の後に作り直したもので求める

        Parameters
        ----------
        dataset: Dataset
            ML-EDA のデータセット
        split: str
            分割の名前

        Returns
        ----------
        prediction: Any
            出力の部品の join_predictions がつないだ予測
        """
        if split not in self.saved:
            x, _ = dataset.tensors(split)
            self.saved[split] = self.run(x)
        prediction = self.saved[split]

        return prediction

    def run(self, x: torch.Tensor) -> Any:
        """
        入力の件を batch_size 件ずつモデルに渡し, 予測を返す関数

        数える間だけモデルを数える機器と評価の状態にし, 終わったら元の
        機器と状態に戻す

        Parameters
        ----------
        x: torch.Tensor
            データセットの配列 (件数が先頭)

        Returns
        ----------
        prediction: Any
            出力の部品の decode が返す予測を join_predictions でつないだもの
            (件が無ければ空の入力を 1 度渡した予測)
        """
        # 元の機器と学習の状態の控え
        first = next(self.model.parameters(), None)
        place = first.device if first is not None else torch.device("cpu")
        training = self.model.training
        self.model.to(self.device).eval()
        try:
            with torch.no_grad():
                parts = [
                    decode(predict(self.model, chunk.to(self.device),
                                   self.state), self.state)
                    for chunk in x.split(self.batch_size)
                ]
        finally:
            self.model.to(place).train(training)
        prediction = join_predictions(parts, self.state)

        return prediction


class ConstantCaller:
    def __init__(self, answer: Any):
        # 1 件に返す答え (tensor か, 文の文字のような値)
        self.answer = answer

    def predictions(self, dataset: Dataset, split: str) -> Any:
        """
        分割の件数だけ, 同じ答えを並べて返す関数

        Parameters
        ----------
        dataset: Dataset
            ML-EDA のデータセット (件数だけを使う)
        split: str
            分割の名前

        Returns
        ----------
        prediction: Any
            答えが tensor なら (件数, 答えの形) の tensor, それ以外なら
            件数の長さの並び
        """
        x, _ = dataset.tensors(split)
        count = len(x)
        if isinstance(self.answer, torch.Tensor):
            repeated = self.answer.expand(count, *self.answer.shape)
            return repeated
        prediction = [self.answer] * count

        return prediction


class SavedCaller:
    def __init__(self, caller: Any, dataset: Dataset, split: str):
        # 控えた分割と, 作った時点の予測 (後でモデルを学習しても変わらない)
        self.split = split
        self.prediction = caller.predictions(dataset, split)

    def predictions(self, dataset: Dataset, split: str) -> Any:
        """
        控えた分割の予測を返す関数

        Parameters
        ----------
        dataset: Dataset
            ML-EDA のデータセット (使わない)
        split: str
            分割の名前 (控えた分割だけ)

        Returns
        ----------
        prediction: Any
            作った時点の予測

        Raises
        ----------
        ValueError
            控えていない分割の場合
        """
        if split != self.split:
            raise ValueError(f"分割 {split} の予測は控えていません")
        prediction = self.prediction

        return prediction


def count_items(
    caller: Any, dataset: Dataset, split: str, metric: str, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    数える入口: 呼べるもの (モデルか比べる相手) と分割から, 出力の部品の
    1 件ごとの分子と分母を返す関数

    テスト用の評価, 学習しない相手, 作り方の部品が足す相手は全てこの入口で
    数える (同じ数え方で比べるため)

    Parameters
    ----------
    caller: Any
        分割の予測を predictions で返すもの (ModelCaller, ConstantCaller か
        SavedCaller)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    metric: str
        指標 (ML-Quest の問題の設定の指標の名前)
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        (件数, 正解の列の数) の分子と分母 (出力の部品の item_values)
    """
    # 数える正解は出力の部品の count_target (既定は分割の正解の tensor)
    target = count_target(dataset, split, state)
    values = item_values(caller.predictions(dataset, split), target, metric,
                         state)

    return values


def check_batch(model: nn.Module, x: torch.Tensor, state: dict) -> Any:
    """
    1 バッチの確認の入口: 出力先を作る前に 1 バッチを出力の部品の predict
    に通し, 出力をそのまま返す関数

    学習の結果を変えないように, 勾配を止め, 評価の状態にし, 学習とは別の
    乱数を使い, 終わったら元の状態に戻す

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    x: torch.Tensor
        データセットの配列の 1 バッチ (件数が先頭)
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    output: Any
        出力の部品の predict の出力 (出力の部品の check_output に渡す)
    """
    # 乱数の状態と学習の状態の戻し
    training = model.training
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CHECK_SEED)
        model.eval()
        with torch.no_grad():
            output = predict(model, x, state)
    model.train(training)

    return output


class Step:
    def __init__(self, state: dict):
        # 出力の部品が使う値
        self.state = state

    def __call__(self, model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の loss と記録する指標を求める関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: tuple
            データセットの配列と, 出力の部品の train_target の正解 (1 つ
            とは限らない)
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            出力の部品の batch_values が返す loss と指標
        """
        x, *rest = batch
        targets = tuple(rest)
        output = forward(model, x, targets, self.state)
        outputs = batch_values(output, targets, self.state)

        return outputs


def train_tensors(dataset: Dataset, split: str, state: dict) -> tuple:
    """
    分割のデータセットの配列と, 出力の部品が loss に渡す形の正解を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    data: tuple
        データセットの配列と, train_target の正解 (1 つとは限らない)
    """
    x, y = dataset.tensors(split)
    data = (x, *train_target(y, state))

    return data


def verdict_split(dataset: Dataset) -> str:
    """
    結果の良し悪しの判定に使う分割を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    split: str
        テスト用の分割があれば test, 無ければ valid
    """
    split = "test" if "test" in dataset.frames else "valid"

    return split
''' + COLUMN_NAMES + '''

def metric_row(
    model_values: tuple, rival_values: tuple, column: str, rival: str,
    kind: str, metric: str, name: str
) -> dict:
    """
    モデルと比べる相手の 1 件ごとの分子と分母から, 判定の表の 1 行 (正解の
    列 × 比べる相手) を作る関数

    Parameters
    ----------
    model_values: tuple
        モデルの 1 件ごとの分子と分母 (1 つの列)
    rival_values: tuple
        比べる相手の 1 件ごとの分子と分母 (model_values と同じ件)
    column: str
        正解の列の名前
    rival: str
        比べる相手の名前
    kind: str
        比べる相手の種類 (constant, current, before, head)
    metric: str
        数える指標 (選んだ指標 TRIVIAL_METRIC か, 出力の部品の
        reference_metrics の参考の指標)
    name: str
        指標の画面の名前

    Returns
    ----------
    row: dict
        指標, 列, モデルと相手の値 (出力の部品の metric_value), 1 件ごとの
        数 (分子) の差 (モデル - 相手) の平均と標準偏差 (1 件なら None),
        件数, 相手の名前と種類
    """
    # 1 件ごとの数は分子 (件の平均の指標は分母が 1. 比の指標の分母は正解
    # から決まりモデルと相手で同じなので, 分子の差の符号が比の差の符号と
    # 同じになる)
    diff = model_values[0] - rival_values[0]
    row = {
        "metric": metric, "metric_name": name, "column": column,
        "value": metric_value(model_values[0], model_values[1], metric),
        "trivial_value": metric_value(rival_values[0], rival_values[1],
                                      metric),
        "diff_mean": float(diff.mean()),
        "diff_sd": float(diff.std(ddof=1)) if diff.size > 1 else None,
        "rows": int(diff.size), "trivial_name": rival,
        "trivial_kind": kind,
    }

    return row


def measured_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list,
    metric: str, name: str
) -> list[dict]:
    """
    正解の列ごとに, 1 つの指標で学習しない相手と作り方の部品が足す相手と
    比べた判定の表の行を作る関数

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid. 件は 1 つ以上)
    state: dict
        出力の部品の target_state の値
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)
    metric: str
        数える指標
    name: str
        指標の画面の名前

    Returns
    ----------
    rows: list[dict]
        正解の列ごとに, 出力の部品の rivals の順 (相手の種類は常に同じ
        答えを返す constant), 続けて added の順の行
    """
    # モデルと相手の, 同じ入口での数え (添える値も同じ数える正解で)
    target = count_target(dataset, split, state)
    model_values = count_items(caller, dataset, split, metric, state)
    extras = row_extras(caller.predictions(dataset, split), target, state)
    found = [
        (item["name"], item["column"], kind,
         count_items(item["caller"], dataset, split, metric, state))
        for item, kind in [*((item, "constant") for item in rivals(state)),
                           *((item, item["kind"]) for item in added)]
    ]
    names = column_names(dataset, model_values[0].shape[1])
    rows = [
        {**metric_row(
            (model_values[0][:, index], model_values[1][:, index]),
            (values[0][:, index], values[1][:, index]), column, rival, kind,
            metric, name
        ), **extras}
        for index, column in enumerate(names)
        for rival, place, kind, values in found if place in (None, index)
    ]

    return rows


def metric_rows(
    caller: Any, dataset: Dataset, split: str, state: dict, added: list
) -> list[dict]:
    """
    判定の表の指標のある行を, 選んだ指標の行, 参考の指標の行の順に作る
    関数

    判定は最初の指標のある行の指標の行で行う (ML-Quest の verdict) ので,
    選んだ指標の行を必ず先に置く. 参考の指標の行は, 表の形 (列の名前) を
    変えずに後ろに足すだけで, 判定と結論には効かない

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid)
    state: dict
        出力の部品の target_state の値
    added: list
        作り方の部品の apply_method が返した相手 (name, caller, column,
        kind)

    Returns
    ----------
    rows: list[dict]
        選んだ指標 (TRIVIAL_METRIC) の行 (measured_rows) と, 出力の部品の
        reference_metrics の順の参考の指標の行 (件が無ければ空. 数えられ
        ない参考の指標の行は足さない)
    """
    # 件が無ければ空
    rows: list[dict] = []
    if len(count_target(dataset, split, state)) == 0:
        return rows
    rows = measured_rows(caller, dataset, split, state, added,
                         TRIVIAL_METRIC, TRIVIAL_METRIC_NAME)

    # 参考の指標 (正解に単語が 1 つも無いなどで数えられなければ飛ばす)
    for item in reference_metrics(state):
        try:
            rows += measured_rows(caller, dataset, split, state, added,
                                  item["metric"], item["name"])
        except ValueError:
            continue

    return rows


def save_verdict(
    caller: Any, dataset: Dataset, experiment: Experiment, state: dict,
    added: list
) -> None:
    """
    テスト用 (無ければ検証用) の分割で, モデルと学習しない相手を比べ,
    結果の良し悪しの判定の表 (evaluations/trivial_<分割>.json) と出力の
    部品の追加の評価の表を書く関数

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (evaluations/ に書く)
    state: dict
        出力の部品の target_state の値
    added: list
        作り方の部品の apply_method が返した相手 (相手の行に加える)

    Returns
    ----------
    None
    """
    # 追加の評価の表, 指標の無い行, 指標のある行の順 (参考の指標の行が
    # あれば, その説明を表の説明の最後に足す)
    split = verdict_split(dataset)
    save_tables(experiment, dataset, split, caller, state)
    rows = plain_rows(caller, dataset, split, state, added)
    rows += metric_rows(caller, dataset, split, state, added)
''' + NOTE_LINES + '''    save_evaluation(
        experiment, f"trivial_{split}", rows, split,
        description=f"{TRIVIAL_SPLITS[split]}の分割で、モデルと学習しない"
        f"相手を比べた結果。1 行が 1 つの相手です。{VERDICT_NOTE}"
        f"{METRIC_NOTE}{notes}"
    )


def evaluate_test(
    caller: Any, dataset: Dataset, experiment: Experiment, state: dict
) -> None:
    """
    テスト用の分割の, 問題の設定で選んだ指標の値と, 出力の部品の参考の
    指標の値を記録する関数

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (train.log に記録する)
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    None
    """
    # テスト用の分割が無い場合は通知だけ
    if "test" not in dataset.frames:
        experiment.logger.info("テスト用の分割が無いので, 評価しません")
        return
    numerators, denominators = count_items(caller, dataset, "test",
                                           TRIVIAL_METRIC, state)
''' + TEST_LINES + '''
    # 出力の部品の参考の指標 (判定と結論には使わない)
    for item in reference_metrics(state):
        numerators, denominators = count_items(caller, dataset, "test",
                                               item["metric"], state)
        try:
            value = metric_value(numerators, denominators, item["metric"])
        except ValueError as error:
            experiment.logger.info(
                f"テスト用の {item['name']} (参考) は数えません: {error}"
            )
            continue
        experiment.logger.info(
            f"テスト用の {item['name']} (参考. 判定には使わない): "
            f"{value:,.4f}"
        )


def model_file(
    spec: Path, experiment: Experiment
) -> tuple[Path, Optional[Path]]:
    """
    推論パッケージと作り方の部品に渡す ML-ModelControl の定義のファイル
    と, 定義の中の相対の参照 (外部の重みなど) の起点を返す関数

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義
    experiment: Experiment
        実験 (ML-Found が実験にコピーした定義の場所 model_spec_path)

    Returns
    ----------
    path: Path
        ML-Found が実験にコピーした定義 (学習を始めたときの定義).
        コピーできなければ, 警告を出してプロジェクトの定義
    base_dir: Optional[Path]
        相対の参照の起点 (コピーなら元の定義のディレクトリ. プロジェクトの
        定義なら None で, 定義のディレクトリ)
    """
    # コピーの相対の参照は元の定義の場所から (コピーの隣には重みが無い)
    if experiment.model_spec_path is not None:
        path = Path(experiment.model_spec_path)
        source: Optional[Path] = Path(experiment.model_spec_source).parent
        return path, source

    # コピーが無ければ理由を通知して, プロジェクトの定義
    experiment.logger.warning(
        "モデルの定義を実験にコピーできなかったので, 学習のプロジェクトの"
        "定義で推論パッケージを作ります (理由は source.yaml の model_spec の"
        " status)"
    )
    path = spec
    base_dir = None

    return path, base_dir
'''

# 出力の部品が定めなくてよい口のうち, 既定が骨の途中にあるものの, 既定の行
# と, 部品が定めたときに替える行
PORT_LINES = {
    "column_names": (COLUMN_NAMES, ""),
    "log_test": (TEST_LINES, TEST_CALL),
    "marked_rows": (NOTE_LINES, NOTE_LINES + MARK_LINES),
}

# 出力の部品が定めなくてよい口の, 骨が足す既定 (assembly_parts.py の
# OPTIONAL_PORTS の順. 口を定めない部品にだけ, 部品のコードの後ろに足す.
# 既定が骨の途中にある口は PORT_LINES)
DEFAULT_PORTS = {
    "count_target": '''

def count_target(dataset: Dataset, split: str, state: dict) -> Any:
    """
    判定の表とテスト用の評価で数える正解を返す関数 (出力の部品が
    count_target を定めないときに骨が足す既定)

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    state: dict
        出力の部品の target_state の値 (使わない)

    Returns
    ----------
    target: Any
        分割の正解の tensor (データセットの配列の正解のまま)
    """
    _, target = dataset.tensors(split)

    return target
''',
    "bundle_decision": '''

def bundle_decision(
    dataset: Dataset, decision: Optional[dict]
) -> Optional[dict]:
    """
    推論パッケージに渡す意思決定を返す関数 (出力の部品が bundle_decision を
    定めないときに骨が足す既定)

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    decision: Optional[dict]
        問題の設定の意思決定 (付けなければ None)

    Returns
    ----------
    decision: Optional[dict]
        問題の設定の意思決定のまま
    """
    return decision
''',
}

# 学習の流れ (データセット, 定義の確認, 1 バッチの確認, 学習, 評価,
# 推論パッケージ)
MAIN = '''

def spec_errors(spec: Path) -> list[str]:
    """
    ML-ModelControl の定義のエラーを, 実験の出力先を作る前に確かめる関数

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (無ければ空)
    """
    # 読めない定義もエラーの並びに (例外は無し)
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]

    return errors


def main() -> None:
    """
    データセットとモデルの定義から学習し, 推論パッケージを作る関数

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
    if not cfg.model.spec:
        print("config の model.spec に定義の場所を書いてください (既定は "
              "models/model.yaml)")
        sys.exit(1)
    spec = PROJECT_DIR / cfg.model.spec
    if not spec.is_file():
        print(f"{spec} がありません. README の「次にすること」の 2 で, "
              "モデルの定義を置いてください")
        sys.exit(1)
    errors = spec_errors(spec)
    if errors:
        print(f"{spec} の定義にエラーがあります. README の「次にすること」の "
              "2 で直してください")
        print("\\n".join(f"- {message}" for message in errors))
        sys.exit(1)

    # 作り方の部品の確認 (学習済みの重みと定義の組など. 出力先を作る前)
    problem = check_method(spec, path, cfg)
    if problem is not None:
        print(problem)
        sys.exit(1)
    dataset = load_dataset(path)
    inputs = model_inputs(path)

    # 1 件の配列の行をモデルの入力に分けるか (学習済みのモデルの tokenizer で
    # 番号にした文は input_ids と attention_mask の 2 つ) と, 入力の名前
    INPUT_ROWS[:] = [int(item["row"]) for item in inputs["inputs"]
                     if item.get("row") is not None]
    INPUT_NAMES[:] = [str(item["name"]) for item in inputs["inputs"]]
    if "valid" not in dataset.frames:
        print("データセットに検証用の分割がありません. 最も良いモデルを選ぶ"
              "ために, 検証用の割合を 0 より大きくして書き出してください")
        sys.exit(1)

    # 学習用と検証用 (正解は出力の部品が loss に渡す形の並び)
    # 部品がデータセットやモデルに合わないときの止める文 (ValueError) は,
    # 今のテンプレートと同じく直し方の文だけを出して止める
    x_train, y_train = dataset.tensors("train")
    try:
        state = target_state(dataset, y_train,
                             output_width(dataset, inputs))
    except ValueError as error:
        print(error)
        sys.exit(1)
    train_loader = make_train_loader(
        TensorDataset(*train_tensors(dataset, "train", state)),
        cfg.data.batch_size
    )
    valid_loader = DataLoader(
        TensorDataset(*train_tensors(dataset, "valid", state)),
        batch_size=cfg.data.batch_size
    )

    # 組み立てたモデルに 1 バッチを流した, 出力の部品での確認 (出力先を作る
    # 前. 部品が足す値は state に)
    model = build_model(spec, seed=cfg.experiment.seed)
    batch = x_train[:2]
    try:
        problem, found = check_output(check_batch(model, batch, state),
                                      batch, spec, cfg, state)
    except ValueError as error:
        problem, found = str(error), {}
    if problem is not None:
        print(problem)
        sys.exit(1)
    note = found.pop("note", None)
    state.update(found)

    # 実験を始め, 作り方の部品で学習するパラメータを決めて学習
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))$process_write
    bundle_spec, base_dir = model_file(spec, experiment)
    added = apply_method(model, bundle_spec, base_dir, cfg, experiment,
                         dataset, state)
    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}$inputs_log"
    )
    experiment.logger.info(
        f"出力の部品: {OUTPUT_PART}. 作り方の部品: {METHOD_PART}"
    )
    if found:
        experiment.logger.info(f"1 バッチの確認で足した値: {found}")
    if note is not None:
        experiment.logger.warning(note)
    trainer = Trainer(model, experiment, Step(state))
    trainer.fit(train_loader, valid_loader)

    # 実験だけで見直せるように, 問題の設定のコピー (モデルの定義は
    # ML-Found が start_experiment でコピー)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")

    # 結果の表示とテスト用の評価 (数えるのは実験の機器)
    print(f"保存先: {run_dir}")
    print(f"ベストモデルのエポック: {trainer.checkpoint.best_epoch}")
    print(f"ベストの {cfg.trainer.monitor}: {trainer.checkpoint.best_value}")
    caller = ModelCaller(trainer.model, state, experiment.device,
                         cfg.data.batch_size)
    evaluate_test(caller, dataset, experiment, state)

    # 学習しない相手と比べる数 (結果の良し悪しの判定. 推論パッケージの
    # 作成で止まっても残るように, 推論パッケージの前)
    save_verdict(caller, dataset, experiment, state, added)

    # 実験の中に推論パッケージ (実験にコピーした定義. 問題の設定の意思決定
    # と結論を既定値に)
    info = make_bundle(
        run_dir / "inference", bundle_spec, path, run_dir,
        conclusion=CONCLUSION, decision=bundle_decision(dataset, DECISION),
        name=cfg.experiment.name$bundle_target, **bundle_options(state)
    )$decision_log
    check = info["check"]
    if check and check.get("scaled"):
        # 目的変数に対数変換などをかけると, 学習の記録は前処理の後の単位
        scaled = check["scaled"]
        experiment.logger.info(
            f"推論パッケージ: {check['split']} の {check['metric']} "
            f"{check['value']:,.4f} (前処理の後の単位では "
            f"{scaled['value']:,.4f}, 同じ単位の学習の記録 "
            f"{scaled['recorded']}, 合う: {check['matches']})"
        )
    elif check and check["recorded"] is None:
        experiment.logger.info(
            f"推論パッケージ: {check['split']} の {check['metric']} "
            f"{check['value']:,.4f} (監視した指標が accuracy か mae でない"
            "ので, 学習の記録とは比べない)"
        )
    elif check:
        experiment.logger.info(
            f"推論パッケージ: {check['split']} の {check['metric']} "
            f"{check['value']:,.4f} (記録 {check['recorded']}, 合う: "
            f"{check['matches']})"
        )


if __name__ == "__main__":
    main()
'''


def import_lines(imports: dict) -> str:
    """
    ライブラリごとの読み込む名前から, 79 文字に収めた import の行を作る関数

    Parameters
    ----------
    imports: dict
        ライブラリの名前から読み込む名前の並びへの辞書

    Returns
    ----------
    text: str
        ライブラリの名前の順の from ... import ... の行 (長ければ括弧で
        折り返す)
    """
    lines = []
    for module in sorted(imports):
        names = sorted(set(imports[module]))
        line = f"from {module} import {', '.join(names)}"
        if len(line) <= 79:
            lines.append(line)
            continue

        # 79 文字に収まるように名前を詰めた折り返し
        lines.append(f"from {module} import (")
        current = "   "
        for name in names:
            if len(current) + len(name) + 2 > 79:
                lines.append(current.rstrip())
                current = "   "
            current += f" {name},"
        lines.append(current.rstrip())
        lines.append(")")
    text = "\n".join(lines)

    return text


def merged_imports(*groups: dict) -> dict:
    """
    骨と部品の, ライブラリごとの読み込む名前を合わせる関数

    Parameters
    ----------
    *groups: dict
        ライブラリの名前から読み込む名前の並びへの辞書

    Returns
    ----------
    imports: dict
        ライブラリの名前から, 重なりを除いた名前の並びへの辞書
    """
    imports: dict = {}
    for group in groups:
        for module, names in group.items():
            imports[module] = (*imports.get(module, ()), *names)

    return imports


def compose_script(
    problem: dict, stages: dict, output_name: str, output: dict,
    method_key: str, method: dict, dropped: bool = False
) -> str:
    """
    共通の骨に, 渡した出力の部品と作り方の部品を差した学習のスクリプトを
    作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    stages: dict
        受け渡し (handoff の結果)
    output_name: str
        出力の部品の呼び方
    output: dict
        出力の部品 (id, imports, code. 任意で, 自分で定める口 ports と,
        pandas を読み込むか)
    method_key: str
        作り方の部品のキー
    method: dict
        作り方の部品 (imports, code)
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか
        (train.log にそう書く)

    Returns
    ----------
    script: str
        train.py の中身

    Raises
    ----------
    ValueError
        出力の部品が, 定めなくてよい口を定めるのに名乗りの ports に書いて
        いない場合と, ports に書いたのに定めていない場合
    """
    # 出力の部品のコード. 定めなくてよい口は名乗りの ports と定義を合わせる
    # (書かずに定めると骨の既定で黙って上書きされ, 書いて定めないと呼べない)
    code = output["code"](problem, stages)
    ports = set(output.get("ports", ()))
    defined = {node.name for node in ast.parse(code).body
               if isinstance(node, ast.FunctionDef)} & set(OPTIONAL_PORTS)
    if defined != ports:
        raise ValueError(
            f"出力の部品「{output_name}」の名乗りの ports "
            f"({'、'.join(sorted(ports)) or '無し'}) が、部品のコードで"
            f"定める口 ({'、'.join(sorted(defined)) or '無し'}) と合いません。"
            "定めなくてよい口を部品で定めるなら ports に書き、書かないなら"
            "定義を消してください (骨の既定を使います)。"
        )

    # 正解が今の処理の出力なら, 何との一致かを task.yaml と推論パッケージ
    # に書く形
    process = process_task(problem)
    base = merged_imports(
        BASE_IMPORTS, {"ml_found": ("write_task",)} if process else {}
    )
    imports = merged_imports(base, output["imports"], method["imports"])
    head = Template(HEAD).substitute(
        output_name=output_name,
        method_name=method_label(
            active_value(problem, f"{PART}.method") or "scratch"
        ),
        imports=import_lines(
            {module: names for module, names in imports.items()
             if module != "typing"}
        ),
        typing=", ".join(sorted({"Any", "Optional",
                                 *imports.get("typing", ())})),
        pandas="import pandas as pd\n" if output.get("pandas") else "",
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        decision=literal(stages["inference"]["decision"]),
        conclusion=literal(stages["inference"]["conclusion"]),
        process_task=(
            "\n\n# 正解は今の処理の出力 (問題の設定の答え). task.yaml に書き,"
            " 指標がその処理との\n# 一致を測ることを評価に残す\n"
            f"TASK = {literal(process)}" if process else ""
        ),
        output_part=literal(output["id"]), method_part=literal(method_key),
        test_name=literal(spaced_name(
            TRIVIAL_METRIC_NAMES[judged_metric(stages, output)]
        )),
    )
    tail = Template(MAIN).substitute(
        process_write=(
            "\n\n    # 正解の出どころ (今の処理) を task.yaml に書く\n"
            "    write_task(experiment, TASK)" if process else ""
        ),
        predict_log=predict_log(problem),
        inputs_log=INPUTS_LOG[stages["data"].get("content_kind")],
        bundle_target=',\n        target=TASK["target"]' if process else "",
        decision_log=DECISION_LOG if dropped else "",
    )
    # 部品が定めない口は骨の既定 (骨の途中にある既定は, 部品が定めれば
    # PORT_LINES の行に替える)
    entries = ENTRIES
    for name, (default, line) in PORT_LINES.items():
        if name in ports:
            entries = entries.replace(default, line)
    defaults = "".join(text for name, text in DEFAULT_PORTS.items()
                       if name not in ports)
    script = (head
              + metric_constants(judged_metric(stages, output),
                                 *output.get("counted", ()))
              + FEED + entries + code + defaults
              + method["code"](problem, output["id"]) + tail)
    script = add_train_loader(script)

    # 入力が複素数なら, 実数の層に渡ったときの直し方
    given, target = array_complex(stages)
    if given:
        script = checked_input(script, target)

    return script


def judged_metric(stages: dict, output: dict) -> str:
    """
    判定の表とテスト用の評価で数える指標を返す関数

    Parameters
    ----------
    stages: dict
        受け渡し (最良を選ぶ指標)
    output: dict
        出力の部品 (metrics は判定で数えられる指標. 無ければ最良を選ぶ
        指標で数える)

    Returns
    ----------
    metric: str
        最良を選ぶ指標を部品が数えられればその指標. 数えられなければ部品の
        先頭の指標 (文の部品で loss を選んだときは, loss で選び CER で
        判定する)
    """
    metric = stages["training"]["metric"]
    metrics = output.get("metrics") or (metric,)
    if metric not in metrics:
        metric = metrics[0]

    return metric


def assembly_script(
    problem: dict, stages: dict, dropped: bool = False
) -> str:
    """
    問題の設定から, 共通の骨に部品を差した学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    stages: dict
        受け渡し (handoff の結果)
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか
        (train.log にそう書く)

    Returns
    ----------
    script: str
        train.py の中身

    Raises
    ----------
    ValueError
        問題の設定の組を受ける出力の部品か, 作り方を受け持つ作り方の部品が
        無い場合
    """
    # 差す部品 (無ければ枠の名前を添えて停止)
    output_name, output = output_part(problem, stages)
    method_key, method = method_part(problem, output["frame"])
    script = compose_script(problem, stages, output_name, output, method_key,
                            method, dropped)

    return script


def assembly_readme(
    problem: dict, stages: dict, dropped: bool = False
) -> str:
    """
    部品の組で書き出す学習のプロジェクトの README を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    stages: dict
        受け渡し
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 差す部品と, 出力の大きさ (出力の部品の文)
    kind = stages["data"].get("content_kind")
    output_name, output = output_part(problem, stages)
    method_key, _ = method_part(problem, output["frame"])
    method = active_value(problem, f"{PART}.method") or "scratch"
    target = output.get("data_lines", column_data_lines)(stages)
    model = (output["model_text"](stages) if "model_text" in output
             else "入力 1 つと出力 1 つのモデルを組み, `models/model.yaml` "
             "に置く. " + content_text(CONTENT_INPUTS, BASED_CONTENT_INPUTS,
                                     kind, problem))
    lines = [
        f"# {problem.get('name', '')}", "",
        ("ML-Quest で問題 (`problem.yaml`) から書き出した, ML-Found の学習の"
         "プロジェクトのテンプレート. 共通の骨に, 出力の部品"
         f"「{output_name}」(`{output['id']}`) と作り方の部品"
         f"「{method_label(method)}」(`{method_key}`) を差して組み立てた."),
        "",
        "## 次にすること", "",
        ("1. **データの分析** (コードなら ML-EDA の `export_dataset`): "
         "データを読み, 次の値でレシピを作り, このフォルダの "
         "`outputs/dataset` に書き出す. 検証用の分割は必ず作る"),
        *target,
        (f"2. **モデルの作成・選定**: {model}. 出力の大きさは "
         f"{output['size'](stages)}. train.py は学習の前に 1 バッチを流して"
         "出力の形を確かめ, 合わなければ直し方を示して止まる"),
        ("3. **学習・評価** (ML-Found): `python train.py`. 結果は "
         "`outputs/<実験の名前>/<日付>/<時刻>/` に残る. 検証用の "
         f"`{stages['training']['monitor']}` が最も良いモデルを選ぶ. "
         "テスト用 (無ければ検証用) の分割で, 学習しない相手と比べた数を "
         "`evaluations/trivial_test.json` (無ければ `trivial_valid.json`) "
         "に書く"),
        "4. **推論**: 実験の中の `inference/` を登録する. "
        + default_decision_text(problem, dropped),
        "",
    ]
    text = "\n".join(lines)

    return text


def column_data_lines(stages: dict) -> list[str]:
    """
    README の「次にすること」の 1 に書く, レシピの値の行を作る関数 (出力の
    部品が data_lines を持たないときの既定)

    Parameters
    ----------
    stages: dict
        受け渡し

    Returns
    ----------
    lines: list[str]
        字下げした箇条の行 (目的変数とタスク)
    """
    data = stages["data"]
    lines = [f"    - 目的変数: `{data['target']}`, タスク: `{data['task']}`"]

    return lines


def assembly_files(
    problem: dict, stages: dict, name: Optional[str] = None,
    dropped: bool = False
) -> dict:
    """
    部品の組で書き出す README, config の基準, 学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. データの場所はプロジェクトのコピー)
    stages: dict
        受け渡し
    name: Optional[str] = None
        実験の名前 (省略すると目的の列とタスクから)
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか

    Returns
    ----------
    files: dict
        README.md, configs/default/train.yaml, train.py の中身
    """
    # config の基準は列の予測と同じ形 (監視する指標と読むライブラリ)
    files = {
        "README.md": assembly_readme(problem, stages, dropped),
        "configs/default/train.yaml": (config_text(problem, stages, name)
                                       + output_config(problem, stages)),
        "train.py": assembly_script(problem, stages, dropped),
    }

    return files


def output_config(problem: dict, stages: dict) -> str:
    """
    出力の部品が config の基準の最後に足す行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    stages: dict
        受け渡し

    Returns
    ----------
    text: str
        出力の部品の config (戻し方など. 無ければ空)
    """
    _, output = output_part(problem, stages)
    text = output.get("config", "")

    return text


def write_assembly(
    problem: dict, path: Union[str, Path], name: Optional[str] = None,
    accept_errors: bool = False
) -> list[str]:
    """
    問題の設定から, 部品の組で学習のプロジェクトを書き出す関数 (今の型の
    組も部品の組で書き出すので, 比べるテストからだけ呼ぶ. 型 assembly の
    問題は make_project が書き出す)

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つ)
    path: Union[str, Path]
        プロジェクトのディレクトリ (空か, 無い場所)
    name: Optional[str] = None
        実験の名前 (省略すると目的の列とタスクから)
    accept_errors: bool = False
        書き出せる確認の error が残ったまま書き出すか (書き出すなら README
        に一覧を残す)

    Returns
    ----------
    written: list[str]
        書いたファイル (プロジェクトからの相対パス)

    Raises
    ----------
    ValueError
        書き出せない問題の設定の場合, 確認の error が残り accept_errors
        でない場合, 部品が無い場合と, 書き出し先にファイルがある場合
    """
    # 書き出せるか (make_project と同じ確認)
    error, exportable = project_check(problem)
    if error is not None:
        raise ValueError(error)
    errors = exportable + data_errors(problem, None)
    if errors and not accept_errors:
        raise ValueError(errors_message(errors))
    todo = {item["id"]: item["title"] for item in questions(problem)
            if item["required"] and item["applies"] and not item["answered"]}

    # 損得と制約の error が残れば, 推論パッケージの既定値は無し
    problem = without_theme(upgrade_problem(problem))
    problem = {key: value for key, value in problem.items()
               if key != "project"}
    stages = build_stages(problem)
    dropped = any(is_decision_id(item["id"]) for item in errors)
    if dropped:
        stages = copy.deepcopy(stages)
        stages["inference"]["decision"] = None

    # 入れたデータはプロジェクトの data へのコピー. 問題の設定はコピーを指す形
    path = Path(path)
    source = data_location(problem)
    data_file = (Path("data") / Path(source).name
                 if isinstance(source, str) and Path(source).exists()
                 else None)
    if data_file is not None:
        problem = copy.deepcopy(problem)
        set_value(problem, "data.origin",
                  get_value(problem, "data.origin") or source)
        set_value(problem, "data.source", str((path / data_file).resolve()))
    files = {
        "problem.yaml": yaml.safe_dump(problem, allow_unicode=True,
                                       sort_keys=False),
        **assembly_files(problem, stages, name, dropped),
        "configs/experiment/train.yaml": EXPERIMENT,
    }

    # README が指す, 残っていた直すところとまだ答えていない問いの節
    # (make_project と同じ)
    files["README.md"] += errors_section(
        errors, dropped, any(item["id"] not in todo for item in exportable),
        todo
    )
    if dropped and not any(is_decision_id(item["id"])
                           and item["id"] not in todo for item in errors):
        files["README.md"] = files["README.md"].replace(
            DROPPED_FIX, DROPPED_TODO
        )

    # 既にあるファイルがあれば停止 (全てを確かめてから書き出し)
    existing = [relative for relative in files if (path / relative).exists()]
    if existing:
        raise ValueError(f"{', '.join(existing)} が既にあります")
    for relative, text in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    (path / "models").mkdir(exist_ok=True)
    written = list(files)
    if data_file is not None and isinstance(source, str):
        copy_data(Path(source), (path / "data").resolve())
        written.append(str(data_file))

    return written

