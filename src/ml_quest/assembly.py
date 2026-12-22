# 部品の組で組み立てる学習のプロジェクトの, 共通の骨と書き出し
# (docs/DESIGN.md の 14 の節の「部品の組で組み立てる雛形」). 骨は出力の形と
# 作り方に依らない流れだけを持ち, 出力の部品と作り方の部品
# (assembly_parts.py) が決まった口で差す. 今はテストの中からだけ呼び,
# 使う人には出さない (型の名前と受け渡しは足さない)
import copy
from pathlib import Path
from string import Template
from typing import Optional, Union

import yaml

from ml_quest.assembly_parts import method_part, output_part
from ml_quest.baseline_skeleton import predict_log
from ml_quest.data import copy_data
from ml_quest.handoff import build_stages
from ml_quest.problem import (
    active_value, data_location, get_value, set_value, upgrade_problem
)
from ml_quest.questions import PART
from ml_quest.skeleton import (
    CONTENT_INPUTS, DECISION_LOG, DROPPED_FIX, EXPERIMENT, FEED,
    INPUTS_LOG, TRIVIAL_METRIC_NAMES, config_text, data_errors,
    errors_message, is_decision_id, literal, metric_constants, process_task,
    method_label, project_check, spaced_name
)

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字は, コードを壊さないように JSON の文字列で埋め込み
HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が部品の組で書き出した学習の
スクリプト

共通の骨に, 出力の部品「$output_name」と作り方の部品「$method_name」を
差したもの. 雛形なので, 問題に合わせて書き足す
"""
from pathlib import Path
import shutil
import sys
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_eda import Dataset, load_dataset, model_inputs
from ml_found import (
    Experiment, Trainer, load_project_config, save_evaluation,
    start_experiment$write_task
)
from ml_inference import $inference_names
from ml_modelcontrol import build_model, validate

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

# 1 バッチの確認で使う乱数の種 (学習の乱数とは別にし, 確認の後に戻す)
CHECK_SEED = 0

# 分割の予測を求めるときに, 1 度にモデルに渡す件数
EVAL_BATCH = 4096

# テスト用の評価の記録に書く, 問題の設定で選んだ指標の名前
TEST_NAME = $test_name
'''

# 骨の入口と, 判定の表を書く流れ (出力の形に依る所は出力の部品の口を呼ぶ)
ENTRIES = '''

class ModelCaller:
    def __init__(self, model: nn.Module, state: dict):
        # 評価の状態にしたモデルと, 出力の部品が使う値を保存
        self.model = model.cpu().eval()
        self.state = state
        self.kind = PREDICTION_KIND

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        入力のバッチから, 出力の部品が結果に戻した予測を返す関数

        Parameters
        ----------
        x: torch.Tensor
            データセットの配列 (件数が先頭)

        Returns
        ----------
        prediction: torch.Tensor
            出力の部品の decode が返す予測
        """
        prediction = decode(feed(self.model, x), self.state)

        return prediction


class ConstantCaller:
    def __init__(self, answer: torch.Tensor, kind: str):
        # 1 件に返す答えと, 答えの種類 (ML-Inference の item_scores の kind)
        # を保存
        self.answer = answer
        self.kind = kind

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        入力の件数だけ, 同じ答えを並べて返す関数

        Parameters
        ----------
        x: torch.Tensor
            データセットの配列 (件数だけを使う)

        Returns
        ----------
        prediction: torch.Tensor
            (件数, 答えの形) の答え
        """
        prediction = self.answer.expand(x.shape[0], *self.answer.shape)

        return prediction


def predict_split(caller: Any, dataset: Dataset, split: str) -> torch.Tensor:
    """
    分割の全ての件を呼べるもの (モデルか比べる相手) に渡し, 予測を返す関数

    Parameters
    ----------
    caller: Any
        入力のバッチから予測を返すもの (ModelCaller か比べる相手)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前

    Returns
    ----------
    prediction: torch.Tensor
        件の順の予測 (EVAL_BATCH 件ずつ求めてつなぐ)
    """
    # 勾配は要らない
    x, _ = dataset.tensors(split)
    with torch.no_grad():
        parts = [caller(chunk) for chunk in x.split(EVAL_BATCH)]
    prediction = torch.cat(parts) if parts else caller(x)

    return prediction


def count_items(
    caller: Any, dataset: Dataset, split: str, metric: str
) -> np.ndarray:
    """
    数える入口: 呼べるもの (モデルか比べる相手) と分割から, 出力の部品の
    1 件ごとの数を返す関数

    テスト用の評価, 学習しない相手は全てこの入口で数える (同じ数え方で
    比べるため)

    Parameters
    ----------
    caller: Any
        入力のバッチから予測を返すもの. 予測の種類を kind に持つ
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    metric: str
        指標 (ML-Quest の問題の設定の指標の名前)

    Returns
    ----------
    values: np.ndarray
        (件数, 正解の列の数) の 1 件ごとの数 (出力の部品の item_values)
    """
    # 正解は分割のまま出力の部品に渡す
    _, y = dataset.tensors(split)
    prediction = predict_split(caller, dataset, split)
    values = item_values(prediction, y, metric, caller.kind)

    return values


def check_batch(model: nn.Module, x: torch.Tensor) -> tuple:
    """
    1 バッチの確認の入口: 出力先を作る前に 1 バッチを流し, 出力の形を
    返す関数

    学習の結果を変えないように, 勾配を止め, 評価の状態にし, 学習とは別の
    乱数を使い, 終わったら元の状態に戻す

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    x: torch.Tensor
        データセットの配列の 1 バッチ (件数が先頭)

    Returns
    ----------
    shape: tuple
        モデルの出力の形
    """
    # 乱数の状態と学習の状態を戻す
    training = model.training
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CHECK_SEED)
        model.eval()
        with torch.no_grad():
            output = feed(model, x)
    model.train(training)
    shape = tuple(output.shape)

    return shape


class Step:
    def __init__(self, state: dict):
        # 出力の部品が使う値を保存
        self.state = state

    def __call__(self, model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の loss と記録する指標を求める関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: tuple
            データセットの配列と, 出力の部品が loss に渡す形にした正解
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            出力の部品の batch_values が返す loss と指標
        """
        x, y = batch
        outputs = batch_values(feed(model, x), y, self.state)

        return outputs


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


def metric_value(values: np.ndarray) -> float:
    """
    1 件ごとの数から, 問題の設定で選んだ指標の値を求める関数

    Parameters
    ----------
    values: np.ndarray
        1 件ごとの数

    Returns
    ----------
    value: float
        平均 (RMSE は二乗誤差の平均の平方根)
    """
    mean = float(np.mean(values))
    value = mean ** 0.5 if TRIVIAL_METRIC == "rmse" else mean

    return value


def metric_row(
    model_values: np.ndarray, rival_values: np.ndarray, column: str,
    rival: str
) -> dict:
    """
    モデルと比べる相手の 1 件ごとの数から, 判定の表の 1 行 (正解の列 ×
    比べる相手) を作る関数

    Parameters
    ----------
    model_values: np.ndarray
        モデルの 1 件ごとの数
    rival_values: np.ndarray
        比べる相手の 1 件ごとの数 (model_values と同じ件)
    column: str
        正解の列の名前
    rival: str
        比べる相手の名前

    Returns
    ----------
    row: dict
        指標, 列, モデルと相手の値, 1 件ごとの差 (モデル - 相手) の平均と
        標準偏差 (1 件なら None), 件数, 相手の名前
    """
    # 1 件ごとの差は, モデル - 相手
    diff = model_values - rival_values
    row = {
        "metric": TRIVIAL_METRIC, "metric_name": TRIVIAL_METRIC_NAME,
        "column": column, "value": metric_value(model_values),
        "trivial_value": metric_value(rival_values),
        "diff_mean": float(diff.mean()),
        "diff_sd": float(diff.std(ddof=1)) if diff.size > 1 else None,
        "rows": int(diff.size), "trivial_name": rival,
    }

    return row


def metric_rows(
    caller: Any, dataset: Dataset, split: str, state: dict
) -> list[dict]:
    """
    正解の列ごとに, 選んだ指標で学習しない相手と比べた判定の表の行を作る
    関数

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

    Returns
    ----------
    rows: list[dict]
        正解の列ごとに, 出力の部品の rivals の順の行 (件が無ければ空)
    """
    # 件が無ければ数えられない
    _, y = dataset.tensors(split)
    if y.shape[0] == 0:
        return []

    # モデルと相手を同じ入口で数える
    model_values = count_items(caller, dataset, split, TRIVIAL_METRIC)
    extras = row_extras(predict_split(caller, dataset, split), y)
    found = [
        (item, count_items(item["caller"], dataset, split, TRIVIAL_METRIC))
        for item in rivals(state)
    ]
    names = column_names(dataset, model_values.shape[1])
    rows = [
        {**metric_row(model_values[:, index], values[:, index], column,
                      item["name"]), **extras}
        for index, column in enumerate(names) for item, values in found
        if item["column"] in (None, index)
    ]

    return rows


def save_verdict(
    caller: Any, dataset: Dataset, experiment: Experiment, state: dict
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

    Returns
    ----------
    None
    """
    # 追加の評価の表, 指標の無い行, 指標のある行の順
    split = "test" if "test" in dataset.frames else "valid"
    save_tables(experiment, dataset, split, caller, state)
    rows = plain_rows(caller, dataset, split, state)
    rows += metric_rows(caller, dataset, split, state)
    save_evaluation(
        experiment, f"trivial_{split}", rows, split,
        description=f"{TRIVIAL_SPLITS[split]}の分割で、モデルと学習しない"
        f"相手を比べた結果。1 行が 1 つの相手です。{VERDICT_NOTE}"
        f"{METRIC_NOTE}"
    )


def evaluate_test(
    caller: Any, dataset: Dataset, experiment: Experiment
) -> None:
    """
    テスト用の分割の, 問題の設定で選んだ指標の値を記録する関数

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (train.log に記録する)

    Returns
    ----------
    None
    """
    # テスト用の分割が無い場合は通知だけ
    if "test" not in dataset.frames:
        experiment.logger.info("テスト用の分割が無いので, 評価しません")
        return
    value = metric_value(count_items(caller, dataset, "test", TRIVIAL_METRIC))
    experiment.logger.info(f"テスト用の{TEST_NAME}: {value:,.4f}")
'''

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
    # 読めない定義もエラーとして返る (例外にならない)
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
    dataset = load_dataset(path)
    inputs = model_inputs(path)

    # 1 件の配列の行をモデルの入力に分けるか (既製のモデルの tokenizer で
    # 番号にした文は input_ids と attention_mask の 2 つ)
    INPUT_ROWS[:] = [int(item["row"]) for item in inputs["inputs"]
                     if item.get("row") is not None]
    if "valid" not in dataset.frames:
        print("データセットに検証用の分割がありません. 最も良いモデルを選ぶ"
              "ために, 検証用の割合を 0 より大きくして書き出してください")
        sys.exit(1)

    # 学習用と検証用 (正解は出力の部品が loss に渡す形にする)
    x_train, y_train = dataset.tensors("train")
    x_valid, y_valid = dataset.tensors("valid")
    width = int(inputs["outputs"])
    state = target_state(dataset, y_train, width)
    train_loader = DataLoader(
        TensorDataset(x_train, train_target(y_train, state)),
        batch_size=cfg.data.batch_size, shuffle=True
    )
    valid_loader = DataLoader(
        TensorDataset(x_valid, train_target(y_valid, state)),
        batch_size=cfg.data.batch_size
    )

    # 組み立てたモデルに 1 バッチを流し, 出力の形を出力の部品と比べる
    # (出力先を作る前)
    model = build_model(spec, seed=cfg.experiment.seed)
    problem = check_output(check_batch(model, x_train[:2]), width)
    if problem is not None:
        print(problem)
        sys.exit(1)

    # 実験を始め, 作り方の部品で学習するパラメータを決めて学習
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))$process_write
    apply_method(model, spec, cfg, experiment)
    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}$inputs_log"
    )
    experiment.logger.info(
        f"出力の部品: {OUTPUT_PART}. 作り方の部品: {METHOD_PART}"
    )
    trainer = Trainer(model, experiment, Step(state))
    trainer.fit(train_loader, valid_loader)

    # 実験だけで見直せるように, 問題の設定のコピー (モデルの定義は
    # ML-Found が start_experiment でコピーする)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")

    # 結果の表示とテスト用の評価
    print(f"保存先: {run_dir}")
    print(f"ベストモデルのエポック: {trainer.checkpoint.best_epoch}")
    print(f"ベストの {cfg.trainer.monitor}: {trainer.checkpoint.best_value}")
    caller = ModelCaller(trainer.model, state)
    evaluate_test(caller, dataset, experiment)

    # 学習しない相手と比べる数 (結果の良し悪しの判定. 推論パッケージの
    # 作成で止まっても残るように, 推論パッケージの前)
    save_verdict(caller, dataset, experiment, state)

    # 実験の中に推論パッケージ (問題の設定の意思決定と結論を既定値に)
    info = make_bundle(
        run_dir / "inference", spec, path, run_dir, conclusion=CONCLUSION,
        decision=DECISION, name=cfg.experiment.name$bundle_target,
        **bundle_options(state)
    )$decision_log
    check = info["check"]
    if check and check["recorded"] is None:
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

# 出力の部品ごとに, 学習のスクリプトが ML-Inference から読む名前
PART_IMPORTS = {
    "class": ("class_rivals", "item_scores", "make_bundle"),
    "value": ("item_scores", "make_bundle", "value_rivals"),
}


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
    # 差す部品 (無ければ枠と部品の名前を添えて止める)
    output_name, output = output_part(problem, stages)
    method_key, method = method_part(problem)

    # 正解が今の処理の出力なら, 何との一致かを task.yaml と推論パッケージ
    # に書く
    process = process_task(problem)
    head = Template(HEAD).substitute(
        output_name=output_name,
        method_name=method_label(
            active_value(problem, f"{PART}.method") or "scratch"
        ),
        write_task=", write_task" if process else "",
        inference_names=", ".join(PART_IMPORTS[output["id"]]),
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
            TRIVIAL_METRIC_NAMES[stages["training"]["metric"]]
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
    script = (head + metric_constants(stages["training"]["metric"])
              + FEED + ENTRIES + output["code"](problem, stages)
              + method["code"](problem) + tail)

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
    output_name, output = output_part(problem, stages)
    method_key, _ = method_part(problem)
    method = active_value(problem, f"{PART}.method") or "scratch"
    data = stages["data"]
    lines = [
        f"# {problem.get('name', '')}", "",
        ("ML-Quest で問題 (`problem.yaml`) から書き出した, ML-Found の学習の"
         "プロジェクトの雛形. 共通の骨に, 出力の部品"
         f"「{output_name}」(`{output['id']}`) と作り方の部品"
         f"「{method_label(method)}」(`{method_key}`) を差して組み立てた."),
        "",
        "## 次にすること", "",
        ("1. **データの分析** (コードなら ML-EDA の `export_dataset`): "
         "データを読み, 次の値でレシピを作り, このフォルダの "
         "`outputs/dataset` に書き出す. 検証用の分割は必ず作る"),
        f"    - 目的変数: `{data['target']}`, タスク: `{data['task']}`",
        ("2. **モデルの作成・選定**: 入力 1 つと出力 1 つのモデルを組み, "
         "`models/model.yaml` に置く. "
         f"{CONTENT_INPUTS[data.get('content_kind')]}. 出力の大きさは "
         f"{output['size'](stages)}. train.py は学習の前に 1 バッチを流して"
         "出力の形を確かめ, 合わなければ直し方を示して止まる"),
        ("3. **学習・評価** (ML-Found): `python train.py`. 結果は "
         "`outputs/<実験の名前>/<日付>/<時刻>/` に残る. 検証用の "
         f"`{stages['training']['monitor']}` が最も良いモデルを選ぶ. "
         "テスト用 (無ければ検証用) の分割で, 学習しない相手と比べた数を "
         "`evaluations/trivial_test.json` (無ければ `trivial_valid.json`) "
         "に書く"),
        "4. **推論**: 実験の中の `inference/` を登録する. "
        + (f"意思決定の既定値は付けない {DROPPED_FIX}" if dropped else
           "意思決定の既定値は問題の損得と制約"),
        "",
    ]
    text = "\n".join(lines)

    return text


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
        "configs/default/train.yaml": config_text(problem, stages, name),
        "train.py": assembly_script(problem, stages, dropped),
    }

    return files


def write_assembly(
    problem: dict, path: Union[str, Path], name: Optional[str] = None,
    accept_errors: bool = False
) -> list[str]:
    """
    問題の設定から, 部品の組で学習のプロジェクトを書き出す関数 (今は
    テストの中からだけ呼ぶ)

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つ)
    path: Union[str, Path]
        プロジェクトのディレクトリ (空か, 無い場所)
    name: Optional[str] = None
        実験の名前 (省略すると目的の列とタスクから)
    accept_errors: bool = False
        書き出せる確認の error が残ったまま書き出すか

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

    # 損得と制約の error が残れば, 推論パッケージの既定値は無し
    problem = upgrade_problem(problem)
    problem = {key: value for key, value in problem.items()
               if key != "project"}
    stages = build_stages(problem)
    dropped = any(is_decision_id(item["id"]) for item in errors)
    if dropped:
        stages = copy.deepcopy(stages)
        stages["inference"]["decision"] = None

    # 入れたデータはプロジェクトの data に写し, 問題の設定はコピーを指す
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

    # 既にあるファイルは上書きしない (全てを確かめてから書く)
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
