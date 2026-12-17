import ast
import json
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import attach_data, example_problem, make_project
from ml_quest.evaluation_names import EVALUATION_COLUMN_NAMES
from ml_quest.skeleton import payoff_columns
from ml_quest.verdict_files import read_verdict

from test_trivial_skeleton import TRAINING, train_project, trained_model

# 会員の表の行の数 (テスト用の分割は 4 分の 1 の 100 行)
ROWS = 400


def write_payoff_members(root: Path, signal: bool) -> Path:
    """
    引き止めで防げる損 (save_value) の列を持つ, 会員の表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所
    signal: bool
        解約が問い合わせの回数で決まるか (偽なら, 解約は他の列と関係なく
        半々で決まる)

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
    path = root / "members.csv"
    frame.to_csv(path, index=False)

    return path


def payoff_problem(root: Path, signal: bool, decision: dict) -> dict:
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

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = attach_data(example_problem("解約の引き止め"),
                          str(write_payoff_members(root, signal)),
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
    assert payoff_columns({"type": "quantity", "under_cost": "loss",
                           "over_cost": 1, "positive": "yes"}) is None
    assert payoff_columns(None) is None


@pytest.mark.parametrize("current", [False, True])
def test_payoff_script(tmp_path: Path, current: bool) -> None:
    """
    損得を列の名前で書いた分類の学習のスクリプトが, 行のそろえの関数を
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
    assert {"matched_current", "target_values", "payoff_values",
            "save_column_decision"} <= set(names)
    assert ("compare_baseline" in names) == current
    assert 'PAYOFF_COLUMNS = ["save_value"]' in script
    assert "    save_column_decision(dataset, experiment, split" in script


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
                        ["trainer.epochs=30", "optimizer.params.lr=0.05"])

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

    # モデルと 2 つの相手の値は, 全ての行で数え直した値と合う
    table = json.loads((run / "evaluations" / "decision_test.json")
                       .read_text(encoding="utf-8"))
    names = EVALUATION_COLUMN_NAMES["decision"]
    assert all(set(row) <= set(names) for row in table["rows"])
    rows = table["rows"]
    model = expected_values(decision, probability, actual, saved)
    ones = torch.ones_like(actual)
    better = "lower" if decision["type"] == "triage" else "higher"
    assert [row["trivial_name"] for row in rows] == [
        "いつも引き止めの連絡をする場合", "いつも行動しない場合"
    ]
    for row, act in zip(rows, (ones, ~ones)):
        rival = expected_values(decision, probability, actual, saved, act)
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
                        ["trainer.epochs=30", "optimizer.params.lr=0.05"])
    rows = json.loads((run / "evaluations" / "decision_test.json")
                      .read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 2 and all(row["rows"] == 100 for row in rows)
    verdict = read_verdict(run)
    assert verdict.measure == "decision"
    assert verdict.level == "unclear"
