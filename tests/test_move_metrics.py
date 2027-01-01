"""
位置を決めて動かす型の回帰で, 位置の指標 (平均位置誤差と許容範囲に
入った割合) を選べて, 回帰のテンプレートが記録することを確認するテスト
"""

import csv
from pathlib import Path

import pytest
import yaml

from ml_quest import (
    answer, check, example_problem, handoff, make_project, project_error
)
from ml_quest.skeleton import position_lines, regression_metric
from test_demand import demand_problem
from test_trivial_skeleton import TRAINING, member_problem, train_project

# 役割の場所
PART = "ml.parts.0"

# 位置の指標
POSITION_METRICS = ["position_error", "within_tolerance"]


def metric_choices(problem: dict) -> list[str]:
    """
    最良を選ぶ指標の問いの今の選択肢の値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    values: list[str]
        選択肢の値
    """
    # 問いの並びから指標の問い
    from ml_quest import questions

    values = [choice["value"] for item in questions(problem)
              if item["id"] == f"{PART}.evaluation.metric"
              for choice in item.get("choices", [])]

    return values


def move_regression(tolerance: float = 0.02) -> dict:
    """
    総菜の例を回帰にし, 位置を決めて動かす型を答えた問題の設定を作る関数

    Parameters
    ----------
    tolerance: float = 0.02
        成功とみなすずれの上限

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 型は回帰でだけ選べるので, タスクを先に答える
    problem = answer(example_problem("総菜を作る量"), f"{PART}.task",
                     "regression")
    problem = answer(problem, "action.decision",
                     {"type": "move", "tolerance": tolerance,
                      "failure_cost": 300})
    problem = answer(problem, f"{PART}.target.frame", "robot")

    return problem


def test_position_metrics_only_for_move() -> None:
    """
    位置の指標は, 位置を決めて動かす型を答えた回帰でだけ選択肢に出る
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 型を答えた回帰では MAE と RMSE の後に出る
    assert metric_choices(move_regression()) == [
        "mae", "rmse", *POSITION_METRICS, "other"
    ]

    # 型を答える前の回帰, 量を決める型, 需要の予測には出ない
    plain = answer(example_problem("総菜を作る量"), f"{PART}.task",
                   "regression")
    quantity = example_problem("総菜を作る量")
    for problem in (plain, quantity, demand_problem()):
        assert not set(POSITION_METRICS) & set(metric_choices(problem))


def test_position_metric_needs_move() -> None:
    """
    位置の指標を選んだ後に型を変えると, 指標の問いに error を出すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 位置を決めて動かす型では error が無く, 量を決める型に変えると error
    problem = answer(move_regression(), f"{PART}.evaluation.metric",
                     "within_tolerance")
    assert not [item for item in check(problem)
                if item["id"] == f"{PART}.evaluation.metric"
                and item["level"] == "error"]
    problem = answer(problem, "action.decision", {
        "type": "quantity", "under_cost": 1, "over_cost": 1,
    })
    assert [item["level"] for item in check(problem)
            if item["id"] == f"{PART}.evaluation.metric"] == ["error"]


def test_move_unused_answers_warned() -> None:
    """
    位置を決めて動かす型では, 推論の段階で使わない項目と, 学習で上限を
    使う場合を warning 1 つで伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 文に出す項目の名前は, 欄の名前と同じ
    from ml_quest.questions import FIELDS

    found = [item for item in check(move_regression())
             if item["id"] == "action.decision"
             and item["level"] == "warning"]
    assert [item["message"] for item in found] == [
        "失敗したときの損は、今は推論パッケージと結論の画面で使いません。"
        "推論パッケージは「意思決定しない」と答えたときと同じ形になります。"
        "成功とみなすずれの上限は、最良を選ぶ指標に「許容範囲に入った割合」"
        "を選んだときだけ学習で使います。"
    ]
    assert FIELDS["failure_cost"] in found[0]["message"]
    assert FIELDS["tolerance"] in found[0]["message"]

    # 他の型では出さない
    quantity = answer(move_regression(), "action.decision", {
        "type": "quantity", "under_cost": 1, "over_cost": 1,
    })
    assert not any("失敗したときの損" in item["message"]
                   for item in check(quantity))


def test_tolerance_is_a_number(tmp_path: Path) -> None:
    """
    成功とみなすずれの上限は, 列の名前で書くと error にし, 許容範囲に
    入った割合を選んでいれば書き出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 全ての行で同じ上限で数えるので, 列の名前では書けない
    from ml_quest.problem import set_value

    problem = move_regression()
    set_value(problem, "action.decision",
              {"type": "move", "tolerance": "gap", "failure_cost": 300})
    messages = [item["message"] for item in check(problem)
                if item["id"] == "action.decision"
                and item["level"] == "error"]
    assert messages == [
        "tolerance は座標と同じ単位の数にしてください。全ての行で同じ上限を"
        "使うので、列の名前では書けません。"
    ]

    # 許容範囲に入った割合を選んでいれば, それでも書き出す指定でも組めない
    set_value(problem, f"{PART}.evaluation.metric", "within_tolerance")
    message = project_error(problem)
    assert message == (
        "許容範囲に入った割合を学習で数えるには、成功とみなすずれの上限 "
        "(tolerance) を座標と同じ単位の正の数で書いてください。"
    )
    with pytest.raises(ValueError, match="許容範囲に入った割合を学習で"):
        make_project(problem, tmp_path / "project", accept_errors=True)

    # 平均位置誤差は上限を使わないので, 組めない理由にはしない
    set_value(problem, f"{PART}.evaluation.metric", "position_error")
    assert "許容範囲" not in str(project_error(problem))


@pytest.mark.parametrize("metric, mode", [("position_error", "min"),
                                          ("within_tolerance", "max")])
def test_position_metric_monitored(tmp_path: Path, metric: str,
                                   mode: str) -> None:
    """
    位置の指標を選ぶと, 受け渡しと config がその名前と向きで監視し,
    推論の受け渡しには意思決定を渡さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    metric: str
        最良を選ぶ指標
    mode: str
        監視の向き

    Returns
    ----------
    None
    """
    # 受け渡しの監視と, 書き出した config
    problem = answer(move_regression(), f"{PART}.evaluation.metric", metric)
    stages = handoff(problem)
    assert (stages["training"]["monitor"], stages["training"]["mode"]) == (
        f"valid/{metric}", mode
    )
    assert stages["training"]["other"] is None
    assert stages["inference"]["decision"] is None
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert (config["trainer"]["monitor"], config["trainer"]["mode"]) == (
        f"valid/{metric}", mode
    )


def test_position_expressions() -> None:
    """
    位置の指標の式が, 正解の列をまとめたユークリッド距離の平均と, 距離が
    上限以下の行の割合になることを確かめる関数 (PyTorch が無ければ飛ばす)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 距離は 5, 0, 1 (正解の列が 2 つ) と 3, 1 (列が 1 つ)
    torch = pytest.importorskip("torch")
    problem = move_regression(tolerance=1.0)
    found = {metric: regression_metric(metric)
             for metric in POSITION_METRICS}
    assert found["position_error"][0] == "position_error"
    assert found["within_tolerance"][3] == "許容範囲に入った割合"
    lines = position_lines(problem, "within_tolerance", "")
    assert "distance <= 1.0" in lines
    assert position_lines(problem, "mae", "") == ""
    cases = [
        (torch.tensor([[3.0, 4.0], [0.0, 0.0], [0.6, -0.8]]), 2.0, 2 / 3),
        (torch.tensor([-3.0, 1.0]), 2.0, 0.5),
    ]
    for error, mean, share in cases:
        # テンプレートと同じ行で距離を求めてから, 指標の式を読む
        names = {"error": error}
        exec(lines, names)
        for metric, expected in (("position_error", mean),
                                 ("within_tolerance", share)):
            step, test = found[metric][1:3]
            for expression in (step, test):
                value = eval(expression, names)
                assert value.item() == pytest.approx(expected)


@pytest.mark.parametrize("metric", POSITION_METRICS)
def test_position_metric_trains(tmp_path: Path, metric: str) -> None:
    """
    位置の指標を選んだ回帰を書き出して 2 エポック学習し, history.csv に
    検証の値が残ることを確かめる関数 (PyTorch と段階のライブラリが無け
    れば飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    None
    """
    # 月の料金の回帰を, 位置を決めて動かす型にする. 上限はどの誤差より
    # 大きくし, 許容範囲に入った割合を 1 にする
    for name in TRAINING:
        pytest.importorskip(name)
    problem = member_problem(tmp_path, "regression")
    problem = answer(problem, "action.decision",
                     {"type": "move", "tolerance": 1e9, "failure_cost": 1})
    problem = answer(problem, f"{PART}.target.frame", "robot")
    problem = answer(problem, f"{PART}.evaluation.metric", metric)
    run = train_project(problem, tmp_path / "project", 0.2,
                        ["trainer.epochs=2"])

    # 検証の値は毎エポック. 平均位置誤差は 0 以上, 割合は 1
    with (run / "history.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    values = [float(row[f"valid/{metric}"]) for row in rows]
    if metric == "position_error":
        assert all(value >= 0 for value in values)
    else:
        assert values == [1.0, 1.0]
    assert "valid/mae" not in rows[0]
    assert (run / "final_model.pt").exists()
