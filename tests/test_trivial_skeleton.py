import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Optional

import pytest
import yaml

from ml_quest import (
    answer, attach_data, decision_threshold, example_problem, make_project,
    project_error, recipe_from, record_project
)
from ml_quest.problem import active_value, set_value
from ml_quest.verdict_files import read_verdict

# 学習と推論パッケージまで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found", "ml_modelcontrol", "ml_inference")

# 会員の表の行の数
ROWS = 200

# 選んだ指標で正解の列ごとに比べる行だけが持つ列
METRIC_COLUMNS = ("metric", "metric_name", "column", "value",
                  "trivial_value", "diff_mean", "diff_sd")


def write_members(root: Path, called: bool = False) -> Path:
    """
    解約の見本と同じ列の, 会員の表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所
    called: bool = False
        引き止めの電話をしたかの列 (called. 問い合わせが 3 回以上なら
        電話した) を足すか

    Returns
    ----------
    path: Path
        CSV のファイル (問い合わせが 4 回以上なら解約し, 月の料金は続けた
        月の数で決まる)
    """
    # 解約しない会員が多い表 (一番多い答えは no)
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    inquiries = rng.integers(0, 6, ROWS)
    months = rng.integers(1, 40, ROWS)
    frame = pd.DataFrame({
        "member_id": range(ROWS), "plan": rng.choice(["a", "b"], ROWS),
        "months": months, "inquiries": inquiries,
        "monthly_fee": 1000 + 50 * months + rng.normal(0, 20, ROWS),
        "churned": np.where(inquiries >= 4, "yes", "no"),
    })
    if called:
        frame["called"] = np.where(inquiries >= 3, "yes", "no")
    path = root / "members.csv"
    frame.to_csv(path, index=False)

    return path


def member_problem(root: Path, task: str, called: bool = False) -> dict:
    """
    解約の見本から, 会員の表を入れた分類か回帰の問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    task: str
        classification (解約するか) か regression (月の料金)
    called: bool = False
        引き止めの電話をしたかの列を足すか (write_members)

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    # 回帰は出力の形を値, 目的の列を月の料金にし, MAE で監視
    problem = attach_data(example_problem("解約の引き止め"),
                          str(write_members(root, called)),
                          copy_to=str(root / "copies"))
    if task == "regression":
        answers = [
            ("ml.parts.0.task", "regression"),
            ("ml.parts.0.output", "value"),
            ("ml.parts.0.target.column", "monthly_fee"),
            ("information.known", ["plan", "months", "inquiries",
                                   "churned"]),
            ("ml.parts.0.evaluation.metric", "mae"),
        ]
        for key, value in answers:
            problem = answer(problem, key, value)
    assert project_error(problem) is None

    return problem


def write_inputs(
    problem: dict, project: Path, test: float,
    outputs: Optional[int] = None, steps: tuple = ()
) -> None:
    """
    テンプレートを書き出し, データセットと全結合 1 層の定義を置く関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出す場所
    test: float
        テスト用の分割の割合 (0 ならテスト用の分割を作らない)
    outputs: Optional[int] = None
        モデルの出力の大きさ (分布のテンプレートの水準の数. 省略はデータセットの
        出力の大きさ)
    steps: tuple = ()
        足す前処理の手順 (行の集計と先の値は, 値を学ぶ手順より前でなければ
        ならないので先頭に, ほかは最後に足す)

    Returns
    ----------
    None
    """
    # 回帰は対象を選ぶ意思決定と合わないので, それでも書き出す指定
    eda = pytest.importorskip("ml_eda")
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["split"]["test"] = test
    recipe["steps"][0]["columns"] += [
        name for name in ("plan", "churned") if name != recipe["target"]
    ]
    first = [dict(step) for step in steps
             if step["op"] in ("aggregate_rows", "lead")]
    recipe["steps"] = first + recipe["steps"] + [
        dict(step) for step in steps if step["op"] not in
        ("aggregate_rows", "lead")
    ]
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    places = record_project(problem, project)["project"]
    eda.export_dataset(data, recipe, Path(places["dataset"]))
    inputs = eda.model_inputs(Path(places["dataset"]))
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": shape}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": shape[1],
                                      "out_features": outputs
                                      or inputs["outputs"]}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")


def run_training(
    project: Path, extra: list[str]
) -> "subprocess.CompletedProcess[str]":
    """
    学習のスクリプトを, 別のプロセスで動かす関数

    Parameters
    ----------
    project: Path
        write_inputs が書き出した場所
    extra: list[str]
        学習のスクリプトに渡す「項目=値」

    Returns
    ----------
    done: subprocess.CompletedProcess[str]
        終わったプロセス (終了の番号と出力)
    """
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu", *extra],
        cwd=project, capture_output=True, text=True, timeout=600
    )

    return done


def train_project(
    problem: dict, project: Path, test: float, extra: list[str],
    outputs: Optional[int] = None, steps: tuple = ()
) -> Path:
    """
    テンプレートを書き出し, データセットと全結合 1 層の定義を置いて学習する関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出す場所
    test: float
        テスト用の分割の割合 (0 ならテスト用の分割を作らない)
    extra: list[str]
        学習のスクリプトに渡す「項目=値」
    outputs: Optional[int] = None
        モデルの出力の大きさ (分布のテンプレートの水準の数. 省略はデータセットの
        出力の大きさ)
    steps: tuple = ()
        足す前処理の手順

    Returns
    ----------
    run: Path
        実験のディレクトリ
    """
    write_inputs(problem, project, test, outputs, steps)
    done = run_training(project, extra)
    assert done.returncode == 0, done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*"))
    assert len(runs) == 1

    return runs[0]


def trained_model(run: Path) -> "torch.nn.Module":
    """
    実験のモデルの定義のコピーと学習の後の重みから, モデルを組み立てる関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    model: torch.nn.Module
        学習の後のモデル (評価の状態)
    """
    # final_model.pt は学習の後のモデルの重み
    import torch
    from ml_modelcontrol import build_model

    model = build_model(run / "model_spec.yaml")
    model.load_state_dict(torch.load(run / "final_model.pt",
                                     weights_only=True))
    model = model.eval()

    return model


def read_saved_trivial(run: Path, split: str) -> dict:
    """
    実験の結果の良し悪しの判定の表を, 書いたままの形で読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    split: str
        test か valid

    Returns
    ----------
    table: dict
        evaluations/trivial_<分割>.json の中身 (1 行以上で, 分割が合う)
    """
    # ML-Found の評価の形の表 (全ての行が全ての列を持つ)
    table = json.loads((run / "evaluations" / f"trivial_{split}.json")
                       .read_text(encoding="utf-8"))
    assert table["name"] == f"trivial_{split}"
    assert table["split"] == split and table["kind"] == "table"
    assert len(table["rows"]) >= 1

    return table


def read_trivial(run: Path, split: str) -> dict:
    """
    実験の結果の良し悪しの判定の表のうち, 今の判定が読む行と列を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    split: str
        test か valid

    Returns
    ----------
    table: dict
        evaluations/trivial_<分割>.json の中身から, 選んだ指標で比べる行
        (metric のある行) を除き, その行だけが持つ列を除いた表 (1 行以上)
    """
    # 選んだ指標で比べる行は, 今の行より後ろに置く
    table = read_saved_trivial(run, split)
    old = [row for row in table["rows"] if row.get("metric") is None]
    added = table["rows"][len(old):]
    assert old and all(row.get("metric") is not None for row in added)

    # 今の行で値の無い列と, 足した行の列は除く
    columns = [
        column for column in table["columns"]
        if column not in METRIC_COLUMNS
        and any(row[column] is not None for row in old)
    ]
    table["columns"] = columns
    table["rows"] = [{column: row[column] for column in columns}
                     for row in old]

    return table


def read_metric_rows(run: Path, split: str) -> list[dict]:
    """
    実験の結果の良し悪しの判定の表から, 選んだ指標で比べる行を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    split: str
        test か valid

    Returns
    ----------
    rows: list[dict]
        metric のある行 (表の順. 足した行の列と, rows と correct だけ)
    """
    # 今の行の値 (better_rows など) は足した行では None
    table = read_saved_trivial(run, split)
    rows = [
        {column: row[column] for column in table["columns"]
         if column in METRIC_COLUMNS or column in ("rows", "correct")
         or column == "trivial_name"}
        for row in table["rows"] if row.get("metric") is not None
    ]
    for row in table["rows"]:
        if row.get("metric") is not None:
            assert row.get("better_rows") is None
            assert row.get("trivial_correct") is None

    return rows


def read_target_errors(run: Path, split: str) -> dict:
    """
    実験の列ごとのずれの表を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    split: str
        test か valid

    Returns
    ----------
    table: dict
        evaluations/target_errors_<分割>.json の中身 (分割と向きが合う)
    """
    # 1 行が 1 つの正解の列で, 誤差の列は小さいほど良い
    table = json.loads(
        (run / "evaluations" / f"target_errors_{split}.json")
        .read_text(encoding="utf-8")
    )
    assert table["name"] == f"target_errors_{split}"
    assert table["split"] == split and table["kind"] == "table"
    assert table["better"] == {"mae": "lower", "trivial_mae": "lower"}

    return table


def read_outcomes(run: Path, split: str) -> dict:
    """
    実験の見逃しと空振りの表の 1 行を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    split: str
        test か valid

    Returns
    ----------
    row: dict
        evaluations/outcomes_<分割>.json の 1 行 (列の順も確かめる)
    """
    # 1 行だけの表
    table = json.loads((run / "evaluations" / f"outcomes_{split}.json")
                       .read_text(encoding="utf-8"))
    assert table["name"] == f"outcomes_{split}"
    assert table["split"] == split and table["kind"] == "table"
    assert table["columns"] == ["rows", "hit", "miss", "false_alarm",
                                "pass", "positive", "threshold"]
    assert len(table["rows"]) == 1

    return table["rows"][0]


# 損の差の表の列 (量を決める型は, 後ろに相手が常に答える値の列が付く)
DECISION_COLUMNS = [
    "rows", "value", "trivial_name", "trivial_kind", "trivial_value",
    "diff_mean", "diff_sd", "diff_counts", "better", "unit",
]


def read_decision(
    run: Path, split: str, columns: Optional[list[str]] = None
) -> list[dict]:
    """
    実験の損の差の表の行を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    split: str
        test か valid
    columns: Optional[list[str]]
        表の列の順 (省けば DECISION_COLUMNS)

    Returns
    ----------
    rows: list[dict]
        evaluations/decision_<分割>.json の行 (列の順も確かめる)
    """
    # 1 行が 1 つの相手
    table = json.loads((run / "evaluations" / f"decision_{split}.json")
                       .read_text(encoding="utf-8"))
    assert table["name"] == f"decision_{split}"
    assert table["split"] == split and table["kind"] == "table"
    assert table["columns"] == (columns or DECISION_COLUMNS)

    return table["rows"]


def expected_decision(
    model: "torch.Tensor", rival: "torch.Tensor", name: str, better: str,
    kind: str = "constant"
) -> dict:
    """
    行ごとの損得から, 損の差の表の 1 行に書くはずの値を数え直す関数

    Parameters
    ----------
    model: torch.Tensor
        行ごとの, モデルの答えどおりに行動した損得
    rival: torch.Tensor
        行ごとの, 相手の損得
    name: str
        相手の名前
    better: str
        損は lower, 得は higher
    kind: str = "constant"
        相手の種類 (trivial_kind)

    Returns
    ----------
    row: dict
        表の 1 行 (diff_counts は読んだ並び. 解約の会員の表の数え方は人)
    """
    # 差の値ごとの行の数 (値は小数 9 桁に丸める)
    diff = (model - rival).double()
    counts: dict = {}
    for value in diff.tolist():
        key = round(value, 9)
        counts[key] = counts.get(key, 0) + 1
    row = {
        "rows": len(diff), "value": pytest.approx(float(model.sum())),
        "trivial_name": name, "trivial_kind": kind,
        "trivial_value": pytest.approx(float(rival.sum())),
        "diff_mean": pytest.approx(float(diff.mean())),
        "diff_sd": pytest.approx(float(diff.std())),
        "diff_counts": [[pytest.approx(key), count]
                        for key, count in sorted(counts.items())],
        "better": better, "unit": "人",
    }

    return row


def decision_values(
    problem: dict, act: "torch.Tensor", actual: "torch.Tensor"
) -> "torch.Tensor":
    """
    問題で決めた損得で, 行ごとの損 (振り分ける) か得 (対象を選ぶ) を
    数え直す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    act: torch.Tensor
        行動した行の目印
    actual: torch.Tensor
        正解が陽性クラスの行の目印

    Returns
    ----------
    values: torch.Tensor
        行ごとの損か得
    """
    decision = problem["action"]["decision"]
    act, actual = act.double(), actual.double()
    if decision["type"] == "triage":
        values = (decision["miss_cost"] * actual * (1 - act)
                  + decision["false_alarm_cost"] * (1 - actual) * act)
    else:
        worth = decision["value"] * decision["effect"]
        values = (worth * actual - decision["cost"]) * act

    return values


def decoded(rows: list[dict]) -> list[dict]:
    """
    損の差の表の行の diff_counts を, JSON の文字から並びに戻す関数

    Parameters
    ----------
    rows: list[dict]
        損の差の表の行

    Returns
    ----------
    found: list[dict]
        diff_counts を並びにした行
    """
    found = [dict(row, diff_counts=json.loads(row["diff_counts"]))
             for row in rows]

    return found


@pytest.mark.parametrize("positive, written, threshold", [
    ("yes", '"yes"', "0.3125"), (None, "None", "None"),
    ("1.0", '"1.0"', "0.3125"), ("01", '"01"', "0.3125"),
])
def test_outcomes_positive_written(
    tmp_path: Path, positive: object, written: str, threshold: str
) -> None:
    """
    分類のテンプレートが, 問題の陽性クラスと損得から決めた境目を, 見逃しと空振り
    の表のために書き込むことを確かめる関数 (答えたままの文字で, 答えていな
    ければ None. 対象を選ぶ型の境目は等しい確率で行動しない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    positive: object
        問題の陽性クラスの答え
    written: str
        学習のスクリプトに書く値の式
    threshold: str
        学習のスクリプトに書く境目の式

    Returns
    ----------
    None
    """
    # 解約の見本の陽性クラスを変える (データは入れない). 陽性クラス
    # が決まっていないときは, 陽性クラスが要らない意思決定にする
    problem = example_problem("解約の引き止め")
    problem["ml"]["parts"][0]["positive"] = positive
    if positive is None:
        problem["action"]["decision"] = {"type": "none"}
    make_project(problem, tmp_path, accept_errors=True)
    script = (tmp_path / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert f"POSITIVE_CLASS = {written}\n" in script
    assert f"THRESHOLD = {threshold}\n" in script
    assert "THRESHOLD_INCLUSIVE = False\n" in script
    assert ("save_outcomes,\n            experiment, split, pred, "
            "probability, y, dataset)") in script
    assert "save_target_errors" not in script
    assert all(len(line) <= 79 for line in script.splitlines())


@pytest.mark.parametrize("decision, threshold, inclusive, costs", [
    ({"type": "triage", "miss_cost": 5, "false_alarm_cost": 1},
     "0.16666666666666666", "True",
     {"type": "triage", "miss_cost": 5.0, "false_alarm_cost": 1.0}),
    ({"type": "triage", "miss_cost": "miss", "false_alarm_cost": 1},
     "None", "False", None),
    ({"type": "none"}, "None", "False", None),
])
def test_outcomes_threshold_written(
    tmp_path: Path, decision: dict, threshold: str, inclusive: str,
    costs: Optional[dict]
) -> None:
    """
    分類のテンプレートの見逃しと空振りの表の境目が, 推論の段階と同じ損の比から決まる
    ことを確かめる関数 (振り分けは境目と等しい確率で回す. 損を列の名前で
    書いた場合と, 意思決定しない場合は境目を書かない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    decision: dict
        問題の意思決定
    threshold: str
        学習のスクリプトに書く境目の式
    inclusive: str
        学習のスクリプトに書く, 境目と等しい確率で行動するかの式
    costs: Optional[dict]
        学習のスクリプトに書く, 損の差の表に使う損得 (境目が決まらなければ
        None で, 損の差の表を書かない)

    Returns
    ----------
    None
    """
    # 解約の見本の意思決定を変える (データは入れない)
    problem = example_problem("解約の引き止め")
    problem["action"]["decision"] = decision
    make_project(problem, tmp_path, accept_errors=True)
    script = (tmp_path / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert f"THRESHOLD = {threshold}\n" in script
    assert f"THRESHOLD_INCLUSIVE = {inclusive}\n" in script
    written = script.split("DECISION_COSTS = ", 1)[1].split("\n\n", 1)[0]
    assert ast.literal_eval(written) == costs
    # 「連絡をする」は行動しない言い方を作れないので「行動しない」
    # (意思決定しない問題では行動の言い方を問わないので, 決まった名前)
    if costs is not None:
        assert ('ALWAYS_NAMES = ["いつも引き止めの連絡をする場合", '
                '"いつも行動しない場合"]\n') in script
        assert 'DECISION_UNIT = "人"\n' in script
    assert all(len(line) <= 79 for line in script.splitlines())


def test_trivial_classification(tmp_path: Path) -> None:
    """
    表の分類のテンプレートが, テスト用の分割で当てた数と, 学習用で一番多い答え
    で当たる数を書くことを確かめる関数 (PyTorch と段階のライブラリが無け
    れば飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 エポックの学習
    for name in TRAINING:
        pytest.importorskip(name)
    import torch
    from ml_eda import load_dataset

    problem = member_problem(tmp_path, "classification")
    run = train_project(problem, tmp_path / "project", 0.15,
                        ["trainer.epochs=2"])

    # 分類の 4 つの列と, テスト用の分割だけの表
    table = read_trivial(run, "test")
    assert len(table["rows"]) == 1
    assert table["columns"] == ["rows", "correct", "trivial_correct",
                                "trivial_answer", "trivial_kind"]
    assert not (run / "evaluations" / "trivial_valid.json").exists()
    row = table["rows"][0]

    # 分類でも, 今のやり方と比べなかったことを同じ分割で書く
    untested = json.loads((run / "evaluations" / "current_untested.json")
                          .read_text(encoding="utf-8"))
    assert untested["split"] == "test"
    assert untested["rows"][0]["name"] == active_value(
        problem, "ml.parts.0.baseline"
    )
    assert untested["rows"][0]["reason"]

    # 学習用から決めた一番多い答えと, テスト用の行で数え直した値との一致
    dataset = load_dataset(tmp_path / "project" / "outputs" / "dataset")
    _, y_train = dataset.tensors("train")
    number = int(torch.bincount(y_train).argmax())
    assert dataset.info["classes"][number] == "no"
    x, y = dataset.tensors("test")
    with torch.no_grad():
        output = trained_model(run)(x)
    pred = output.argmax(dim=1)
    assert row == {"rows": len(y), "correct": int((pred == y).sum()),
                   "trivial_correct": int((y == number).sum()),
                   "trivial_answer": "no", "trivial_kind": "constant"}
    assert 0 < row["trivial_correct"] < row["rows"]

    # 問題の設定で選んだ cross-entropy loss の行は, 常に学習用の割合を
    # 返すモデルの 1 行 (行ごとの -log p で数え直した値)
    counts = torch.bincount(y_train, minlength=2).double()
    share = counts / counts.sum()
    model_rows = torch.nn.CrossEntropyLoss(reduction="none")(
        output.double(), y
    )
    rival_rows = -share.log()[y]
    diff = model_rows - rival_rows
    names = dataset.info["classes"]
    assert read_metric_rows(run, "test") == [{
        "metric": "loss", "metric_name": "cross-entropy loss",
        "column": "churned",
        "value": pytest.approx(float(model_rows.mean()), rel=1e-5),
        "trivial_value": pytest.approx(float(rival_rows.mean()), rel=1e-5),
        "diff_mean": pytest.approx(float(diff.mean()), rel=1e-5),
        "diff_sd": pytest.approx(float(diff.std()), rel=1e-5),
        "rows": len(y), "trivial_name": (
            f"常に学習用の割合 ({names[0]} {float(share[0]):.1%}、"
            f"{names[1]} {float(share[1]):.1%}) を返すモデル"
        ),
        "correct": row["correct"],
    }]

    # 陽性クラス (yes) についての見逃しと空振りの表. 答えは問題の損得
    # から決めた境目 (1500 / (24000 × 0.2)) より大きい確率の行
    outcomes = read_outcomes(run, "test")
    positive = dataset.info["classes"].index("yes")
    threshold = decision_threshold(problem["action"]["decision"])["value"]
    assert threshold == 0.3125
    probability = torch.nn.Softmax(dim=1)(output)[:, positive]
    actual, chosen = y == positive, probability > threshold
    assert outcomes == {
        "rows": len(y), "hit": int((actual & chosen).sum()),
        "miss": int((actual & ~chosen).sum()),
        "false_alarm": int((~actual & chosen).sum()),
        "pass": int((~actual & ~chosen).sum()), "positive": "yes",
        "threshold": threshold,
    }
    assert not (run / "evaluations" / "target_errors_test.json").exists()

    # 対象を選ぶ損得 (価値 24000, 効果 0.2, 費用 1500) で数えた得の差の
    # 表. 相手はいつも連絡する場合と, いつも連絡しない場合 (「連絡をする」
    # は行動しない言い方を作れないので「行動しない」)
    model_gain = decision_values(problem, chosen, actual)
    assert decoded(read_decision(run, "test")) == [
        expected_decision(
            model_gain,
            decision_values(problem, torch.ones_like(actual), actual),
            "いつも引き止めの連絡をする場合", "higher"
        ),
        expected_decision(
            model_gain,
            decision_values(problem, torch.zeros_like(actual), actual),
            "いつも行動しない場合", "higher"
        ),
    ]
    verdict = read_verdict(run)
    assert verdict.measure == "decision"
    assert verdict.metric_verdict is not None
    assert verdict.metric_verdict.measure == "metric"

    # 学習の記録のテスト用の accuracy と同じ当たりの数, README の案内
    log = (run / "train.log").read_text(encoding="utf-8")
    assert f"テスト用の accuracy: {row['correct'] / row['rows']:.4f}" in log
    readme = (tmp_path / "project" / "README.md").read_text(
        encoding="utf-8"
    )
    assert "`evaluations/trivial_test.json`" in readme


def test_trivial_regression_valid(tmp_path: Path) -> None:
    """
    テスト用の分割の無い表の回帰のテンプレートが, 検証用の分割で, 学習用の平均
    より誤差が小さい行と大きい行の数を書くことを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 続けた月の数で決まる料金を, 短く学べる程度の学習
    for name in TRAINING:
        pytest.importorskip(name)
    import torch
    from ml_eda import load_dataset

    problem = member_problem(tmp_path, "regression")
    run = train_project(problem, tmp_path / "project", 0.0,
                        ["trainer.epochs=20", "optimizer.params.lr=0.05"])

    # 回帰の 5 つの列と, 検証用の分割だけの表. 相手は平均と中央値 (料金は
    # 同じ値が 1 割に届かないので, 最も多い値は並べない)
    table = read_trivial(run, "valid")
    assert table["columns"] == ["rows", "better_rows", "worse_rows",
                                "trivial_answer", "trivial_name",
                                "trivial_kind"]
    assert not (run / "evaluations" / "trivial_test.json").exists()
    assert len(table["rows"]) == 2
    row, median_row = table["rows"]

    # 学習用から決めた平均と, 検証用の行で数え直した値との一致
    dataset = load_dataset(tmp_path / "project" / "outputs" / "dataset")
    _, y_train = dataset.tensors("train")
    center, scale = y_train.mean().item(), y_train.std().item()
    assert row["trivial_answer"] == pytest.approx(center)
    assert row["trivial_name"] == f"常に平均値 ({center:.4g}) を返すモデル"
    median = float(y_train.double().median())
    assert median_row["trivial_answer"] == pytest.approx(median)
    assert median_row["trivial_name"].startswith("常に中央値 (")
    x, y = dataset.tensors("valid")
    with torch.no_grad():
        pred = trained_model(run)(x).squeeze(-1) * scale + center
    error = (pred - y).abs()
    trivial = (center - y).abs()
    assert row["rows"] == len(y)
    assert row["better_rows"] == int((error < trivial).sum())
    assert row["worse_rows"] == int((error > trivial).sum())

    assert median_row["better_rows"] == int(
        (error < (median - y).abs()).sum()
    )

    # 列ごとのずれの表は正解の列 1 つの 1 行 (元の単位の MAE と, その目印)
    errors = read_target_errors(run, "valid")
    assert not (run / "evaluations" / "target_errors_test.json").exists()
    assert not (run / "evaluations" / "outcomes_valid.json").exists()
    assert errors["columns"] == ["column", "mae", "trivial_mae", "rows",
                                 "value_unit"]
    assert errors["rows"] == [{
        "column": "monthly_fee",
        "mae": pytest.approx(float(error.mean()), rel=1e-5),
        "trivial_mae": pytest.approx(float(trivial.mean()), rel=1e-5),
        "rows": len(y), "value_unit": "元の単位",
    }]

    # 料金は学べるので, 平均より誤差の小さい行の方が多い見込み
    assert row["better_rows"] > row["worse_rows"]

    # 問題の設定で選んだ MAE の行は, 正解の列 1 つ × 平均と中央値
    added = read_metric_rows(run, "valid")
    assert [item["trivial_name"] for item in added] == [
        row["trivial_name"], median_row["trivial_name"]
    ]
    for item, always in zip(added, (center, median)):
        rival = (always - y.double()).abs()
        diff = error.double() - rival
        assert item == {
            "metric": "mae", "metric_name": "MAE", "column": "monthly_fee",
            "value": pytest.approx(float(error.mean()), rel=1e-5),
            "trivial_value": pytest.approx(float(rival.mean()), rel=1e-5),
            "diff_mean": pytest.approx(float(diff.mean()), rel=1e-4),
            "diff_sd": pytest.approx(float(diff.std()), rel=1e-4),
            "rows": len(y), "trivial_name": item["trivial_name"],
        }

    # 今のやり方をデータで書いていないので, 比べなかったことを判定の表と
    # 同じ分割で書き, 判定の文に足す
    untested = json.loads((run / "evaluations" / "current_untested.json")
                          .read_text(encoding="utf-8"))
    assert untested["split"] == "valid"
    assert untested["rows"] == [{
        "name": active_value(problem, "ml.parts.0.baseline"),
        "question": "今のやり方をデータでどう書きますか",
        "reason": untested["rows"][0]["reason"],
    }]
    assert "action.current" in untested["rows"][0]["reason"]
    assert untested["rows"][0]["reason"].endswith("、action.current)。")
    text = read_verdict(run).text
    assert text is not None and (
        "この判定は、学習用のデータから作った、常に同じ値を返すモデルとだけ"
        "比べています。問題の設定で答えた比べる相手「"
        f"{untested['rows'][0]['name']}」とは比べていません。その相手とも"
        "比べるには、「今のやり方をデータでどう書きますか」に答えて学習し"
        "直してください。"
    ) in text

    # 引き止めの損得は数を予測する課題では使えず, 直すところとして残した
    # まま書き出しているので, 損得で数えていないことも判定の文に足す
    uncounted = json.loads((run / "evaluations" / "decision_valid.json")
                           .read_text(encoding="utf-8"))
    assert [list(item) for item in uncounted["rows"]] == [
        ["rows", "reason", "next"]
    ]
    assert text.endswith(
        "問題の設定で答えた損得では数えていません。損得と制約の答えに直す"
        "ところを残したまま、学習のプロジェクトを書き出しています。答えを"
        "直して学習のプロジェクトを書き出し直してから、学習し直してくださ"
        "い。損得で数えるまでは、比べる相手より良いとは言えません。"
    )


def process_problem(root: Path) -> dict:
    """
    月の料金を今の計算の処理の出力として予測する, 回帰の問題の設定を作る
    関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所

    Returns
    ----------
    problem: dict
        正解の出どころが今の処理の問題の設定
    """
    # 今の処理の名前と設定を答える
    problem = member_problem(root, "regression")
    answers = [
        ("ml.parts.0.target.source", "process"),
        ("ml.parts.0.target.process.name", "料金の計算ツール 2.1"),
        ("ml.parts.0.target.process.settings", "割引を含めない"),
    ]
    for key, value in answers:
        problem = answer(problem, key, value)
    assert project_error(problem) is None

    return problem


def test_process_origin_written(tmp_path: Path) -> None:
    """
    列の予測で正解が今の処理の出力なら, テンプレートの README と学習のスクリプトに
    処理の名前と設定を残し, そうでなければ残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 今の処理: README に超えられない注意, train.py に task.yaml の書き込み
    # (データを入れるのに ML-EDA が要る)
    pytest.importorskip("ml_eda")
    problem = process_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "## 正解の出どころ" in readme
    assert "正解は今の処理 (料金の計算ツール 2.1. 設定: 割引を含めない)" in (
        readme
    )
    assert "モデルはその処理を超えられない" in readme
    script = (project / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert "write_task(experiment, TASK)" in script
    assert '"type": "process"' in script
    assert '"name": "料金の計算ツール 2.1"' in script
    assert 'target=TASK["target"]' in script

    # 列にある正解では書かない (否定)
    plain = tmp_path / "plain"
    (tmp_path / "other").mkdir()
    make_project(member_problem(tmp_path / "other", "regression"), plain,
                 accept_errors=True)
    assert "## 正解の出どころ" not in (plain / "README.md").read_text(
        encoding="utf-8"
    )
    plain_script = (plain / "train.py").read_text(encoding="utf-8")
    assert "write_task" not in plain_script
    assert "target=" not in plain_script


def test_process_origin_training(tmp_path: Path) -> None:
    """
    列の予測で正解が今の処理の出力なら, 学習した実験の task.yaml に処理の
    名前と設定が残り, train.log に超えられないことが出ることを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 エポックの学習
    for name in TRAINING:
        pytest.importorskip(name)
    run = train_project(process_problem(tmp_path), tmp_path / "project",
                        0.15, ["trainer.epochs=2"])
    task = yaml.safe_load((run / "task.yaml").read_text(encoding="utf-8"))
    assert task["target"]["kind"] == "column"
    assert task["target"]["origin"] == {
        "type": "process", "name": "料金の計算ツール 2.1",
        "settings": {"note": "割引を含めない"},
    }
    assert task["role"] == "predict"
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "task.yaml を書きました" in log

    # 推論パッケージにも同じ出どころが入り, 結論の文に超えられないことが出る
    from ml_inference import load_bundle, origin_sentence, target_of
    bundle = load_bundle(run / "inference")
    assert target_of(bundle)["origin"] == task["target"]["origin"]
    assert "その処理を超えられません" in str(
        origin_sentence(target_of(bundle))
    )

def test_trivial_forecast_rivals(tmp_path: Path) -> None:
    """
    何期先を当てる時系列の予測のテンプレートが, 平均, 中央値, 最も多い値と, 何期先
    に合わせた今のやり方を比べる相手の行に書くことを確かめる関数 (PyTorch
    と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 曜日で決まる売れた数の 3 日先を当てる. 今のやり方は 1 期前と同じ
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    from test_project_data import daily_csv

    problem = answer(example_problem("総菜を作る量"), "ml.parts.0.horizon", 3)
    problem = attach_data(problem, str(daily_csv(tmp_path)),
                          copy_to=str(tmp_path / "copies"))
    problem = answer(problem, "action.current", {"type": "lag",
                                                 "periods": 1})
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["steps"].append({"op": "one_hot", "columns": ["store", "item"]})
    recipe["split"]["test"] = 0.2
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    places = record_project(problem, project)["project"]
    eda.export_dataset(data, recipe, Path(places["dataset"]))
    inputs = eda.model_inputs(Path(places["dataset"]))
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": shape}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": shape[1],
                                      "out_features": inputs["outputs"]}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=2"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    run = sorted((project / "outputs").glob("*/*/*"))[0]

    # 相手は平均, 中央値, 最も多い値 (月曜の 10 が 1 割を超える) と今の
    # やり方の 4 つ
    table = read_trivial(run, "test")
    names = [row["trivial_name"] for row in table["rows"]]
    assert names[0].startswith("常に平均値 (")
    assert names[1].startswith("常に中央値 (")
    assert names[2] == "常に最頻値 (10) を返すモデル"
    assert names[3].startswith("今のやり方 (")
    rival = table["rows"][3]
    assert rival["trivial_answer"] is None
    assert rival["better_rows"] + rival["worse_rows"] <= rival["rows"]

    # 3 日先を当てるので, 1 期前と同じは決める時点の値をそのまま答える.
    # 曜日の差で誤差は 3 か 4 (1 日前の値なら 1 か 6 が混ざる)
    baseline = json.loads((run / "evaluations" / "baseline_test.json")
                          .read_text(encoding="utf-8"))["rows"][0]
    assert baseline["rows"] == rival["rows"] > 0
    assert 3 <= baseline["mae_baseline"] <= 4

    # 今のやり方と比べたので, 比べなかったことは書かない
    assert not (run / "evaluations" / "current_untested.json").exists()


def write_sales_slips(root: Path) -> Path:
    """
    1 日に 2 枚の売上の伝票があり, 売れなかった日の伝票が無い表の CSV を
    作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        CSV のファイル (2 店 × 2 品の 40 日. 1 日の売れた数は曜日で決まり,
        日曜は伝票が無い. 計画の列 plan は伝票ごとの売れた数と同じ値で,
        客数の列 customers は売れた数の 3 倍)
    """
    # 伝票ごとに売れた数を 2 つに分ける (日ごとの合計は 10 + 曜日)
    pd = pytest.importorskip("pandas")
    rows = []
    for day in pd.date_range("2025-01-01", periods=40):
        if day.day_of_week == 6:
            continue
        for store in ("east", "west"):
            for item in ("a", "b"):
                sold = 10 + day.day_of_week
                for part in (sold // 2, sold - sold // 2):
                    rows.append({
                        "date": day.strftime("%Y-%m-%d"), "store": store,
                        "item": item, "sales": part, "plan": part,
                        "temperature_forecast": 15.0, "promo": 0,
                        "customers": part * 3,
                    })
    path = root / "source" / "slips.csv"
    path.parent.mkdir()
    pd.DataFrame(rows).to_csv(path, index=False)

    return path


@pytest.mark.parametrize("unshaped", [None, "aggregate_rows", "fill_dates"])
def test_baseline_with_shaped_rows(
    tmp_path: Path, unshaped: Optional[str]
) -> None:
    """
    レシピの先頭に行の集計と, 記録の無い日の 0 埋めがある時系列の予測で,
    整えた表の行で今のやり方と比べることを確かめる関数 (PyTorch と段階の
    ライブラリが無ければ飛ばす). 今のやり方の列を集計しなければ比べず,
    0 で埋めなければ足した日の行を比べる行から外す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    unshaped: Optional[str]
        今のやり方の列 plan を columns から外す手順 (None なら外さない)

    Returns
    ----------
    None
    """
    # 伝票を日ごとに集計し, 日曜を 0 で埋めた売れた数の 3 日先を当てる.
    # 今のやり方は計画の列 (集計と 0 埋めで売れた数と同じ値になる)
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")

    problem = answer(example_problem("総菜を作る量"), "ml.parts.0.horizon", 3)
    problem = attach_data(problem, str(write_sales_slips(tmp_path)),
                          copy_to=str(tmp_path / "copies"))
    set_value(problem, "data.interval_seconds", 86400)
    problem = answer(problem, "action.current", {"type": "column",
                                                 "column": "plan"})
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    shape = [
        {"op": "aggregate_rows", "by": ["store", "item", "date"],
         "time": "date", "columns": ["sales", "plan", "customers"],
         "how": "sum"},
        {"op": "fill_dates", "by": ["store", "item"], "time": "date",
         "columns": ["sales", "plan", "customers"]},
    ]
    for step in shape:
        if step["op"] == unshaped:
            step["columns"] = ["sales", "customers"]
    recipe["steps"] = [*shape, *recipe["steps"],
                       {"op": "one_hot", "columns": ["store", "item"]}]
    recipe["split"]["test"] = 0.2
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    places = record_project(problem, project)["project"]
    eda.export_dataset(data, recipe, Path(places["dataset"]))
    inputs = eda.model_inputs(Path(places["dataset"]))
    size = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": size}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": size[1],
                                      "out_features": inputs["outputs"]}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=2"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    run = sorted((project / "outputs").glob("*/*/*"))[0]
    log = (run / "train.log").read_text(encoding="utf-8")

    # 集計しない計画は伝票ごとに値が違う (売れた数が奇数の日) ので比べない
    if unshaped == "aggregate_rows":
        reason = ("今のやり方の列「plan」が、行の集計で集計する列に入って"
                  "おらず、まとめる行の中で値が違います。集計する列に「plan」"
                  "を足してデータセットを書き出し直してから、学習し直して"
                  "ください。")
        assert f"今のやり方とは比べません: {reason}" in log
        assert not (run / "evaluations" / "baseline_test.json").exists()
        assert read_verdict(run).text.endswith(reason)
        return
    assert "今のやり方とは比べません" not in log

    # 整えた表の行で比べ, 計画は売れた数と同じなので誤差は 0 (元の伝票の
    # 行の値を使うと, 行の数が合わないか, ずれた値になる). 0 で埋めない
    # 計画は, 答えの日が足した日曜の行を外す (前の日の値で比べない. 分割
    # によっては無い)
    filled = "記録の無い日の 0 埋めで足した"
    assert (filled in log) == (unshaped == "fill_dates")
    counts = []
    for split in ("valid", "test"):
        path = run / "evaluations" / f"baseline_{split}.json"
        baseline = json.loads(path.read_text(encoding="utf-8"))["rows"][0]
        assert 0 < baseline["rows"] <= baseline["split_rows"]
        assert baseline["mae_baseline"] == 0
        counts.append(baseline["split_rows"] - baseline["rows"])
    assert (sum(counts) > 0) == (unshaped == "fill_dates")
    left = "行は、記録が無く、0 で埋めて足した日の行です。"
    assert (left in read_verdict(run).text) == (counts[1] > 0)

    # 今のやり方の行のある表の説明は, 列をどの行から読んだかを言う
    for name in ("baseline_valid", "baseline_test", "trivial_test",
                 "decision_test"):
        text = json.loads((run / "evaluations" / f"{name}.json").read_text(
            encoding="utf-8"
        ))["description"]
        assert "今のやり方には、3 期先の行の「plan」の値を使いました。" in text
    assert not (run / "evaluations" / "current_untested.json").exists()


def test_multi_target_regression(tmp_path: Path) -> None:
    """
    目的変数の他にもまとめて予測する列を答えた回帰のテンプレートが, 正解の列ごと
    に標準化して学び, 列ごとの予測を返す推論パッケージを作ることを確かめる
    関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 月の料金と続けた月の数をまとめて予測 (意思決定しない)
    for name in TRAINING:
        pytest.importorskip(name)
    from ml_inference import load_bundle, predict
    from ml_quest import check, handoff

    problem = member_problem(tmp_path, "regression")
    for key, value in (("ml.parts.0.target.extra", ["months"]),
                       ("information.known", ["plan", "inquiries",
                                              "churned"]),
                       ("ml.parts.0.evaluation.metric", "rmse")):
        problem = answer(problem, key, value)
    errors = [item["id"] for item in check(problem)
              if item["level"] == "error"]
    assert "ml.parts.0.target.extra" in errors
    problem = answer(problem, "action.decision", {"type": "none"})
    stages = handoff(problem)
    assert stages["data"]["targets"] == ["monthly_fee", "months"]
    assert stages["model"]["outputs"] == 2
    assert recipe_from(problem)["recipe"]["targets"] == [
        "monthly_fee", "months"
    ]
    run = train_project(problem, tmp_path / "project", 0.2,
                        ["trainer.epochs=5"])

    # 列ごとの標準化の幅はモデルと同じ機器に置く (CI は CPU なので, Mac の
    # GPU で止まらない書き方かをテンプレートの文で確かめる)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert "torch.as_tensor(self.scale, device=pred.device)" in script

    # 推論パッケージは列ごとの標準化と列ごとの予測
    bundle = load_bundle(run / "inference")
    assert len(bundle.info["model"]["target_scale"]["center"]) == 2
    frame = predict(bundle, tmp_path / "members.csv")
    assert {"prediction:monthly_fee", "prediction:months"} <= set(
        frame.columns
    )
    row = read_trivial(run, "test")["rows"][0]
    assert len(row["trivial_answer"].split(", ")) == 2

    # 列ごとのずれの表は正解の列の順に 1 行ずつ (元の単位で数え直した値)
    import torch
    from ml_eda import load_dataset

    dataset = load_dataset(tmp_path / "project" / "outputs" / "dataset")
    _, y_train = dataset.tensors("train")
    center, scale = y_train.mean(dim=0), y_train.std(dim=0)
    x, y = dataset.tensors("test")
    with torch.no_grad():
        pred = trained_model(run)(x) * scale + center
    mae = (pred - y).abs().mean(dim=0)
    trivial = (center - y).abs().mean(dim=0)
    errors = read_target_errors(run, "test")["rows"]
    assert [item["column"] for item in errors] == ["monthly_fee", "months"]
    for index, item in enumerate(errors):
        assert item["mae"] == pytest.approx(float(mae[index]), rel=1e-5)
        assert item["trivial_mae"] == pytest.approx(float(trivial[index]),
                                                    rel=1e-5)
        assert item["rows"] == len(y)

    # 問題の設定で選んだ RMSE の行は, 正解の列ごとに平均, 中央値の順.
    # 続けた月の数 (months) は同じ値が多いので, 最も多い値の行も続くこと
    # がある. 値は二乗誤差の平均の平方根
    added = read_metric_rows(run, "test")
    assert {item["metric"] for item in added} == {"rmse"}
    assert {item["metric_name"] for item in added} == {"RMSE"}
    assert [item["column"] for item in added][:2] == ["monthly_fee"] * 2
    assert added[-1]["column"] == "months"
    for item in added:
        index = ["monthly_fee", "months"].index(item["column"])
        squared = (pred[:, index] - y[:, index]).double().pow(2)
        assert item["value"] == pytest.approx(
            float(squared.mean().sqrt()), rel=1e-4
        )
        assert item["rows"] == len(y)
    first = added[0]
    assert first["trivial_name"].startswith("常に平均値 (")
    rival = (center[0] - y[:, 0]).double().pow(2)
    assert first["trivial_value"] == pytest.approx(
        float(rival.mean().sqrt()), rel=1e-4
    )
    diff = (pred[:, 0] - y[:, 0]).double().pow(2) - rival
    assert first["diff_mean"] == pytest.approx(float(diff.mean()), rel=1e-3)
    assert first["diff_sd"] == pytest.approx(float(diff.std()), rel=1e-3)


@pytest.mark.parametrize("named", [True, False])
def test_trivial_classification_current(tmp_path: Path, named: bool) -> None:
    """
    今のやり方を電話したかの列で書いた分類のテンプレートが, 結果の良し悪しの判定
    の表の 2 行目に今のやり方を置くことと, 相手の名前は比べる相手の名前を
    答えれば「今のやり方 (<名前>)」, 答えなければ「今のやり方」にすることを
    確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    named: bool
        比べる相手の名前を答えるか

    Returns
    ----------
    None
    """
    # 問い合わせが 3 回以上なら電話する今のやり方 (3 回の会員は外れる)
    for name in TRAINING:
        pytest.importorskip(name)
    problem = member_problem(tmp_path, "classification", called=True)
    problem = answer(problem, "action.current", {"type": "column",
                                                 "column": "called"})
    problem = answer(problem, "ml.parts.0.evaluation.metric", "accuracy")
    named_as = active_value(problem, "ml.parts.0.baseline")
    assert named_as
    expected = f"今のやり方 ({named_as})"
    if not named:
        set_value(problem, "ml.parts.0.baseline", None)
        expected = "今のやり方"
    run = train_project(problem, tmp_path / "project", 0.2,
                        ["trainer.epochs=2"])

    # 1 行目は一番多い答え, 2 行目は今のやり方で, 当たりの数は行の数以下
    table = read_trivial(run, "test")
    assert len(table["rows"]) == 2
    first, current = table["rows"]
    assert first["trivial_answer"] == "no"
    assert current["trivial_name"] == expected
    assert current["trivial_answer"] is None
    assert 0 < current["rows"] <= first["rows"]
    assert current["correct"] <= current["rows"]
    assert 0 < current["trivial_correct"] < current["rows"]

    # accuracy の比べの表と同じ行で数える. 先の値を当てないので, 列を
    # どの行から読んだかは言わない
    compared = json.loads((run / "evaluations" / "baseline_test.json")
                          .read_text(encoding="utf-8"))
    baseline = compared["rows"][0]
    assert "期先の行" not in compared["description"] + table["description"]
    assert baseline["rows"] == current["rows"]
    assert baseline["accuracy_baseline"] == pytest.approx(
        current["trivial_correct"] / current["rows"]
    )

    # 問題の設定で選んだ accuracy の行は, 今の 2 行と同じ行で数えた値.
    # 行ごとの差は, 当たりを 1, 外れを 0 にした差 (1, 0, -1) で, 平均は
    # accuracy の差
    added = read_metric_rows(run, "test")
    assert [item["trivial_name"] for item in added] == [
        "常に「no」を返すモデル", current["trivial_name"]
    ]
    for item, old in zip(added, (first, current)):
        value = old["correct"] / old["rows"]
        trivial = old["trivial_correct"] / old["rows"]
        assert item["metric"] == "accuracy"
        assert item["metric_name"] == "accuracy"
        assert item["column"] == "churned"
        assert (item["rows"], item["correct"]) == (old["rows"],
                                                   old["correct"])
        assert item["value"] == pytest.approx(value)
        assert item["trivial_value"] == pytest.approx(trivial)
        assert item["diff_mean"] == pytest.approx(value - trivial)
        assert item["diff_sd"] >= 0


def test_decision_table_triage_current(tmp_path: Path) -> None:
    """
    振り分ける損得の分類のテンプレートが, 損の差の表に, いつも行動する場合,
    いつも行動しない場合, 今のやり方の 3 つの相手を書き, その数が学習した
    モデルで数え直した値と合うことを確かめる関数 (PyTorch と段階のライブ
    ラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 見逃しの損 5, 空振りの損 1 で, 今のやり方は電話したかの列
    for name in TRAINING:
        pytest.importorskip(name)
    import torch
    from ml_eda import load_dataset

    problem = member_problem(tmp_path, "classification", called=True)
    problem = answer(problem, "action.current", {"type": "column",
                                                 "column": "called"})
    problem["action"]["decision"] = {
        "type": "triage", "miss_cost": 5, "false_alarm_cost": 1,
    }
    run = train_project(problem, tmp_path / "project", 0.2,
                        ["trainer.epochs=2"])
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert '    "false_alarm_cost": 1.0\n' in script
    # 今のやり方と比べる部分の関数と名前が重ならない
    defined = re.findall(r"^def (\w+)\(", script, flags=re.MULTILINE)
    assert len(defined) == len(set(defined))

    # 答えは境目 (1 / (5 + 1)) 以上の確率で回す
    dataset = load_dataset(tmp_path / "project" / "outputs" / "dataset")
    x, y = dataset.tensors("test")
    with torch.no_grad():
        output = trained_model(run)(x)
    positive = dataset.info["classes"].index("yes")
    probability = torch.nn.Softmax(dim=1)(output)[:, positive]
    actual = y == positive
    model_loss = decision_values(problem, probability >= 1 / 6, actual)
    rows = decoded(read_decision(run, "test"))
    assert rows[:2] == [
        expected_decision(
            model_loss,
            decision_values(problem, torch.ones_like(actual), actual),
            "いつも引き止めの連絡をする場合", "lower"
        ),
        expected_decision(
            model_loss,
            decision_values(problem, torch.zeros_like(actual), actual),
            "いつも行動しない場合", "lower"
        ),
    ]

    # 今のやり方は判定の表と同じ行 (元のデータの行とそろえられた行) で数える
    current = read_trivial(run, "test")["rows"][1]
    assert len(rows) == 3
    assert rows[2]["trivial_name"] == current["trivial_name"]
    assert rows[2]["trivial_kind"] == current["trivial_kind"] == "current"
    assert rows[2]["rows"] == current["rows"]
    assert rows[2]["better"] == "lower"
    assert sum(count for _, count in rows[2]["diff_counts"]) == rows[2][
        "rows"
    ]
    assert rows[2]["diff_mean"] == pytest.approx(
        (rows[2]["value"] - rows[2]["trivial_value"]) / rows[2]["rows"]
    )

    # 判定は損の差の表で決める
    verdict = read_verdict(run)
    assert verdict.measure == "decision"
    assert verdict.level in ("good", "unclear", "bad")
    assert verdict.text is not None
    assert verdict.text.startswith("問題の設定で決めた損得で数えると、")


@pytest.mark.parametrize("case, low, high", [
    ("range", 2.0, 3.5), ("extra", 5.5, 8.5),
])
def test_trivial_forecast_multi_current(
    tmp_path: Path, case: str, low: float, high: float
) -> None:
    """
    複数の値をまとめて当てる時系列の予測のテンプレートが, 正解の列ごとに作った今の
    やり方を比べる相手の行と比べの表に書くことを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        range (1〜3 期先の全て) か extra (3 期先の売れた数と客数)
    low: float
        比べの表の今のやり方の MAE の下限
    high: float
        比べの表の今のやり方の MAE の上限

    Returns
    ----------
    None
    """
    # 曜日で決まる売れた数. 今のやり方は「今日と同じ」(1 期前と同じ)
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    from test_project_data import daily_csv

    problem = example_problem("総菜を作る量")
    answers: list = [("ml.parts.0.horizon", 3),
                     ("action.decision", {"type": "none"})]
    if case == "range":
        answers.append(("ml.parts.0.horizon_mode", "range"))
    else:
        answers += [("ml.parts.0.target.extra", ["customers"]),
                    ("information.unknown", None)]
    for key, value in answers:
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(daily_csv(tmp_path)),
                          copy_to=str(tmp_path / "copies"))
    problem = answer(problem, "action.current", {"type": "lag",
                                                 "periods": 1})
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["steps"].append({"op": "one_hot", "columns": ["store", "item"]})
    recipe["split"]["test"] = 0.2
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    places = record_project(problem, project)["project"]
    eda.export_dataset(data, recipe, Path(places["dataset"]))
    inputs = eda.model_inputs(Path(places["dataset"]))
    outputs = inputs["outputs"]
    assert outputs == (3 if case == "range" else 2)
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": shape}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": shape[1],
                                      "out_features": outputs}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=2"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    run = sorted((project / "outputs").glob("*/*/*"))[0]

    # 相手は列ごとの平均と今のやり方の 2 つ
    table = read_trivial(run, "test")
    names = [row["trivial_name"] for row in table["rows"]]
    assert names[0].startswith("常に列ごとの平均値 (")
    assert names[1].startswith("今のやり方 (")
    rival = table["rows"][1]
    assert rival["trivial_answer"] is None
    assert rival["better_rows"] + rival["worse_rows"] <= rival["rows"]

    # どの列も今日の値を答えるので, 誤差は曜日の差. range は 1, 2, 3 日後
    # で平均 12/7, 20/7, 24/7 の平均の 8/3 ほど. extra は 3 日後の 24/7 と,
    # 客数 (売れた数の 3 倍) の 72/7 の平均の 48/7 ほど
    baseline = json.loads((run / "evaluations" / "baseline_test.json")
                          .read_text(encoding="utf-8"))["rows"][0]
    assert baseline["rows"] == rival["rows"] > 0
    assert low <= baseline["mae_baseline"] <= high

    # 問題の設定で選んだ MAE の行は, 正解の列ごとに, 常に同じ値を返す
    # 相手の後に今のやり方. 今のやり方の MAE の列の平均は, 今のやり方と
    # 比べた表 (baseline_test.json) の値と同じ
    added = read_metric_rows(run, "test")
    columns = list(dict.fromkeys(item["column"] for item in added))
    assert len(columns) == outputs
    currents = []
    for column in columns:
        group = [item for item in added if item["column"] == column]
        assert group[0]["trivial_name"].startswith("常に平均値 (")
        assert group[-1]["trivial_name"] == rival["trivial_name"]
        assert {item["metric"] for item in group} == {"mae"}
        assert len({item["value"] for item in group[:-1]}) == 1
        for item in group:
            assert item["diff_mean"] == pytest.approx(
                item["value"] - item["trivial_value"], abs=1e-6
            )
        currents.append(group[-1]["trivial_value"])
    assert sum(currents) / len(currents) == pytest.approx(
        baseline["mae_baseline"], rel=1e-5
    )


def test_loss_unseen_class_finite() -> None:
    """
    学習用に無いクラスが評価の行にあっても, cross-entropy loss の比べる
    相手の値が有限になる (割合の下限 1e-12) ことを確かめる関数 (PyTorch
    が無ければ飛ばす)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # テンプレートの関数だけを読み込む (データセットは名前とクラスだけの代わり)
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from typing import Optional

    from ml_quest.skeleton import CLASSIFICATION_METRIC_ROWS, METRIC_COMMON

    space = {"torch": torch, "nn": torch.nn, "Optional": Optional,
             "Dataset": SimpleNamespace, "TRIVIAL_METRIC": "loss",
             "TRIVIAL_METRIC_NAME": "cross-entropy loss"}
    exec(METRIC_COMMON + CLASSIFICATION_METRIC_ROWS, space)
    dataset = SimpleNamespace(target="weather", targets=[],
                              info={"classes": ["晴れ", "雨", "雪"]})

    # 学習用は晴れと雨だけで, 評価の行に雪 (番号 2) がある
    y_train = torch.tensor([0, 0, 0, 1])
    y = torch.tensor([0, 1, 2])
    output = torch.tensor([[2.0, 0.5, 0.1], [0.3, 1.5, 0.2],
                           [0.1, 0.2, 1.0]])
    rows = space["classification_metric_rows"](dataset, "test", output, y,
                                               y_train, None)

    # 雪の行の -log p は -log 1e-12 (約 27.6) で, 値はどれも有限
    assert len(rows) == 1
    row = rows[0]
    assert row["trivial_name"] == (
        "常に学習用の割合 (晴れ 75.0%、雨 25.0%、雪 0.0%) を返すモデル"
    )
    rival = (-math.log(0.75) - math.log(0.25) - math.log(1e-12)) / 3
    assert row["trivial_value"] == pytest.approx(rival)
    for key in ("value", "trivial_value", "diff_mean", "diff_sd"):
        assert math.isfinite(row[key])
    assert row["rows"] == 3 and row["correct"] == 3
