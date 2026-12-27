import ast
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

import pytest

from ml_quest import attach_data, example_problem, make_project
from ml_quest.evaluation_names import (
    EVALUATION_COLUMN_NAMES, EVALUATION_TITLES
)
from ml_quest.skeleton import payoff_columns
from ml_quest.verdict import MISSING_TITLE
from ml_quest.verdict_files import read_verdict

from test_trivial_skeleton import TRAINING, train_project, trained_model

# 会員の表の行の数 (テスト用の分割は 4 分の 1 の 100 行)
ROWS = 400

# 学習のスクリプトに渡す, 短い学習の「項目=値」
SHORT = ["trainer.epochs=30", "optimizer.params.lr=0.05"]


def write_payoff_members(
    root: Path, signal: bool, change: Optional[str] = None
) -> Path:
    """
    引き止めで防げる損 (save_value) の列を持つ, 会員の表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所
    signal: bool
        解約が問い合わせの回数で決まるか (偽なら, 解約は他の列と関係なく
        半々で決まる)
    change: Optional[str] = None
        duplicate は, 問い合わせが 5 回の行を, 防げる損だけ 7 大きくした
        行として足す. missing は, 防げる損を全ての行で欠損にする

    Returns
    ----------
    path: Path
        CSV のファイル (防げる損は 1000 + 100 × 続けた月の数)
    """
    # 乱数の種を固定する
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(1)
    inquiries = rng.integers(0, 6, ROWS)
    months = rng.integers(1, 40, ROWS)
    churned = inquiries >= 4 if signal else rng.random(ROWS) < 0.5
    frame = pd.DataFrame({
        "member_id": range(ROWS), "plan": rng.choice(["a", "b"], ROWS),
        "months": months, "inquiries": inquiries,
        "monthly_fee": 1000 + 50 * months + rng.normal(0, 20, ROWS),
        "save_value": 1000 + 100 * months,
        "churned": np.where(churned, "yes", "no"),
    })
    if change == "duplicate":
        copied = frame[frame["inquiries"] == 5].assign(
            member_id=lambda part: part["member_id"] + ROWS,
            save_value=lambda part: part["save_value"] + 7,
        )
        frame = pd.concat([frame, copied], ignore_index=True)
    elif change == "missing":
        frame["save_value"] = np.nan
    path = root / "members.csv"
    frame.to_csv(path, index=False)

    return path


def payoff_problem(
    root: Path, signal: bool, decision: dict, change: Optional[str] = None
) -> dict:
    """
    解約の見本に会員の表を入れ, 損得を列の名前で書いた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    signal: bool
        解約が問い合わせの回数で決まるか (write_payoff_members)
    decision: dict
        意思決定 (action.decision)
    change: Optional[str] = None
        表の変え方 (write_payoff_members)

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = attach_data(example_problem("解約の引き止め"),
                          str(write_payoff_members(root, signal, change)),
                          copy_to=str(root / "copies"))
    problem["action"]["decision"] = decision

    return problem


def expected_values(
    decision: dict, probability: "torch.Tensor", actual: "torch.Tensor",
    saved: "torch.Tensor", act: Optional["torch.Tensor"] = None
) -> "torch.Tensor":
    """
    行ごとの損 (振り分ける) か得 (対象を選ぶ) を, 問題の損得から数え直す
    関数

    Parameters
    ----------
    decision: dict
        意思決定 (損得の列は save_value)
    probability: torch.Tensor
        行ごとの当たりのクラスの確率
    actual: torch.Tensor
        正解が当たりのクラスの行の目印
    saved: torch.Tensor
        行ごとの save_value の値
    act: Optional[torch.Tensor] = None
        行動した行の目印 (省けば, モデルの確率と行ごとの境目で決める)

    Returns
    ----------
    values: torch.Tensor
        行ごとの損か得
    """
    # 列の名前で書いた項目は save_value の値, 他は書いた数
    amount = {name: saved if value == "save_value" else saved * 0 + value
              for name, value in decision.items() if name != "type"}
    actual = actual.double()
    if decision["type"] == "triage":
        miss, alarm = amount["miss_cost"], amount["false_alarm_cost"]
        if act is None:
            act = probability >= alarm / (miss + alarm)
        act = act.double()
        values = miss * actual * (1 - act) + alarm * (1 - actual) * act
        return values
    worth = amount["value"] * amount["effect"]
    if act is None:
        act = worth * probability - amount["cost"] > 0
    values = (worth * actual - amount["cost"]) * act.double()

    return values


def test_payoff_columns() -> None:
    """
    損得を列の名前で書いた項目の列を, 損の差の表を書ける型だけで返すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 同じ列は 1 つ, 数だけなら None, 当たりのクラスが無ければ None
    triage = {"type": "triage", "miss_cost": "loss",
              "false_alarm_cost": "loss", "positive": "yes"}
    assert payoff_columns(triage) == ["loss"]
    assert payoff_columns(dict(triage, false_alarm_cost=3)) == ["loss"]
    assert payoff_columns(dict(triage, miss_cost=5, false_alarm_cost=1)) is (
        None
    )
    assert payoff_columns(dict(triage, positive=None)) is None
    assert payoff_columns(dict(triage, miss_cost=True)) is None
    select = {"type": "select", "value": "value", "effect": 0.2,
              "cost": "cost", "positive": "yes"}
    assert payoff_columns(select) == ["value", "cost"]
    assert payoff_columns(dict(select, effect_kind="uplift")) is None
    assert payoff_columns(None) is None


@pytest.mark.parametrize("current", [False, True])
def test_payoff_script(tmp_path: Path, current: bool) -> None:
    """
    損得を列の名前で書いた分類の学習のスクリプトが, 元のデータの行を求める関数を
    1 つずつ持ち, 損の差の表を書く関数を呼ぶことを確かめる関数 (今のやり方
    と比べる部分があっても無くても)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    current: bool
        今のやり方を列で書くか

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = payoff_problem(tmp_path, True, {
        "type": "triage", "miss_cost": "save_value",
        "false_alarm_cost": 2000,
    })
    if current:
        problem["action"]["current"] = {"type": "column",
                                        "column": "inquiries"}
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert max(len(line) for line in script.splitlines()) <= 79
    tree = ast.parse(script)
    names = [node.name for node in tree.body
             if isinstance(node, ast.FunctionDef)]
    assert len(names) == len(set(names))
    assert {"source_rows", "payoff_values",
            "save_column_decision"} <= set(names)
    assert ("compare_baseline" in names) == current
    assert 'PAYOFF_COLUMNS = ["save_value"]' in script
    assert ("save_column_decision,\n            dataset, experiment, split, "
            "probability, y, y_train, current)") in script


@pytest.mark.parametrize("decision", [
    {"type": "triage", "miss_cost": "save_value", "false_alarm_cost": 2000},
    {"type": "select", "value": "save_value", "effect": 0.5, "cost": 300},
])
def test_payoff_decision_clear(tmp_path: Path, decision: dict) -> None:
    """
    解約が問い合わせの回数で決まる表で, 損得を列の名前で書いた問題の雛形が,
    行ごとの損得で数えた損の差の表を書き, 緑と判定することを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    decision: dict
        意思決定 (損得の一部を save_value の列で書く)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    import torch
    from ml_eda import load_dataset

    problem = payoff_problem(tmp_path, True, decision)
    run = train_project(problem, tmp_path / "project", 0.25,
                        SHORT)

    # 損得の列の値は, データセットの続けた月の数 (標準化した値) から戻す
    dataset = load_dataset(tmp_path / "project" / "outputs" / "dataset")
    x, y = dataset.tensors("test")
    state = next(step for step in dataset.recipe["steps"]
                 if step["op"] == "standardize")["state"]["values"]
    mean, sd = state["months"]
    months = torch.tensor(dataset.frames["test"]["months"].to_numpy())
    saved = 1000 + 100 * torch.round(months * sd + mean).double()
    with torch.no_grad():
        output = trained_model(run)(x)
    positive = dataset.info["classes"].index("yes")
    probability = torch.nn.Softmax(dim=1)(output)[:, positive].double()
    actual = y == positive

    # モデルと 3 つの相手の値は, 全ての行で数え直した値と合う (予測を使わない
    # 相手は, どの行の確率も学習用の解約の割合)
    table = json.loads((run / "evaluations" / "decision_test.json")
                       .read_text(encoding="utf-8"))
    names = EVALUATION_COLUMN_NAMES["decision"]
    assert all(set(row) <= set(names) for row in table["rows"])
    rows = table["rows"]
    model = expected_values(decision, probability, actual, saved)
    ones = torch.ones_like(actual)
    better = "lower" if decision["type"] == "triage" else "higher"
    rate = (dataset.tensors("train")[1] == positive).double().mean()
    assert [row["trivial_name"] for row in rows] == [
        "いつも引き止めの連絡をする場合", "いつも行動しない場合",
        f"予測を使わずにいつもの「yes」の割合 ({float(rate):.1%}) だけで決める"
        "場合"
    ]
    for row, act, known in zip(rows, (ones, ~ones, None), (
        probability, probability, torch.full_like(probability, float(rate))
    )):
        rival = expected_values(decision, known, actual, saved, act)
        assert row["rows"] == len(y)
        assert row["value"] == pytest.approx(float(model.sum()))
        assert row["trivial_value"] == pytest.approx(float(rival.sum()))
        assert row["diff_mean"] == pytest.approx(float((model
                                                        - rival).mean()))
        assert row["better"] == better and row["unit"] == "人"
        assert row["where"] == "損得の値が分かるテスト用の"

    # 判定は損の差の表で決め, 緑
    verdict = read_verdict(run)
    assert verdict.measure == "decision"
    assert verdict.level == "good"
    assert "損得の値が分かるテスト用の 100 人" in verdict.text


def test_payoff_decision_no_effect(tmp_path: Path) -> None:
    """
    解約が他の列と関係なく半々で決まり, 見逃しと空振りの損が同じ列の表で,
    損得を列の名前で書いた問題の判定が緑にも赤にもならないことを確かめる
    関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # どの行動でも, 見込みの損は行ごとの損の半分で同じ
    for name in TRAINING:
        pytest.importorskip(name)
    problem = payoff_problem(tmp_path, False, {
        "type": "triage", "miss_cost": "save_value",
        "false_alarm_cost": "save_value",
    })
    run = train_project(problem, tmp_path / "project", 0.25,
                        SHORT)
    rows = json.loads((run / "evaluations" / "decision_test.json")
                      .read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 3 and all(row["rows"] == 100 for row in rows)
    verdict = read_verdict(run)
    assert verdict.measure == "decision"
    assert verdict.level == "unclear"


def train_again(project: Path, code: int = 0) -> Path:
    """
    書き出したプロジェクトで, もう 1 回学習する関数

    Parameters
    ----------
    project: Path
        書き出したプロジェクト
    code: int = 0
        学習のスクリプトの終了コード

    Returns
    ----------
    run: Path
        新しい実験のディレクトリ
    """
    # 前の実験と同じ設定で, 別のプロセスで
    before = set((project / "outputs").glob("*/*/*"))
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu", *SHORT],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == code, done.stderr[-2000:]
    runs = sorted(set((project / "outputs").glob("*/*/*")) - before)
    assert len(runs) == 1

    return runs[0]


def test_payoff_duplicate_and_no_data(tmp_path: Path) -> None:
    """
    同じ特徴と目的の値の行で損得が違っても全ての行を数えることと, 元のデータが
    無ければ損の差の表を書かず, できていない評価として残して, 指標だけで
    上回ったと判定しないことを確かめる関数 (PyTorch と段階のライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 問い合わせが 5 回の行は, 防げる損が 2 通りになる
    for name in TRAINING:
        pytest.importorskip(name)
    from ml_eda import load_dataset

    decision = {"type": "triage", "miss_cost": "save_value",
                "false_alarm_cost": 2000}
    problem = payoff_problem(tmp_path, True, decision, "duplicate")
    project = tmp_path / "project"
    run = train_project(problem, project, 0.25, SHORT)
    dataset = load_dataset(project / "outputs" / "dataset")
    rows = json.loads((run / "evaluations" / "decision_test.json")
                      .read_text(encoding="utf-8"))["rows"]
    assert all(row["rows"] == len(dataset.frames["test"]) for row in rows)
    assert "split_rows" not in rows[0]

    # 元のデータが無ければ表を書かず, 推論パッケージまで作って終了コードを 1 に
    # する. 損得で数えていないので, 指標で上回っていても緑にしない
    data = [path for path in (project / "data").iterdir() if path.is_file()]
    assert len(data) == 1
    data[0].unlink()
    run = train_again(project, 1)
    assert not (run / "evaluations" / "decision_test.json").exists()
    assert (run / "inference" / "inference.yaml").is_file()
    row, = json.loads((run / "evaluations" / "failed_evaluations.json")
                      .read_text(encoding="utf-8"))["rows"]
    assert row["name"] == EVALUATION_TITLES["decision"]
    assert data[0].name in row["reason"]
    verdict = read_verdict(run)
    assert (verdict.level, verdict.title) == ("unclear", MISSING_TITLE)
    assert f"「{row['name']}」" in (verdict.text or "")


def test_payoff_no_rows(tmp_path: Path) -> None:
    """
    損得の列が全ての行で欠損なら, 損得で数えていない理由と次にすることを
    表と train.log に書き, 判定でも伝えることを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    problem = payoff_problem(tmp_path, True, {
        "type": "triage", "miss_cost": "save_value",
        "false_alarm_cost": 2000,
    }, "missing")
    run = train_project(problem, tmp_path / "project", 0.25, SHORT)
    [row] = json.loads((run / "evaluations" / "decision_test.json")
                       .read_text(encoding="utf-8"))["rows"]
    assert row["reason"] == (
        "テスト用のどの行でも、損得の列に使える値が入っていません。"
    )
    assert row["next"].startswith(
        "元のデータの「save_value」に 0 以上の数を入れて、"
    )
    log = (run / "train.log").read_text(encoding="utf-8")
    assert ("test: 問題の設定で答えた損得では数えていません: "
            f"{row['reason']}{row['next']}") in log
    verdict = read_verdict(run)
    assert verdict.measure == "metric" and verdict.level != "good"
    assert row["reason"] + row["next"] in verdict.text
