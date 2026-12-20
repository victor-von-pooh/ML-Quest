import csv
from pathlib import Path
from typing import Callable

import pytest
import yaml

from ml_quest import answer, check, example_problem, handoff, project_error
from ml_quest.skeleton import make_project
from test_anomaly_skeleton import anomaly_problem
from test_demand import demand_problem
from test_generate_skeleton import generate_problem
from test_group_skeleton import group_problem
from test_items_skeleton import kind_problem
from test_policy_skeleton import policy_problem
from test_price import price_problem
from test_rank_skeleton import rank_problem
from test_table_skeleton import table_problem
from test_trivial_skeleton import TRAINING, member_problem, train_project
from test_uplift import uplift_problem

# 型ごとの問題と, その他の指標を選んだときの置き換えの指標 (今の答えに合う
# 候補のうち, その他でない先頭の指標)
CASES: list[tuple[str, Callable[[], dict], str]] = [
    ("classification", lambda: example_problem("解約の引き止め"), "accuracy"),
    ("forecasting", lambda: example_problem("総菜を作る量"), "mae"),
    ("mask", lambda: kind_problem("mask"), "loss"),
    ("point_cloud", lambda: kind_problem("point_cloud"), "loss"),
    ("anomaly_few", lambda: anomaly_problem("few"), "loss"),
    ("anomaly_none", lambda: anomaly_problem("none"), "loss"),
    ("demand", demand_problem, "mae"),
    ("generate_image", generate_problem, "loss"),
    ("generate_table", table_problem, "loss"),
    ("rank", rank_problem, "loss"),
    ("group", group_problem, "loss"),
    ("uplift", uplift_problem, "loss"),
    ("price", price_problem, "mae"),
    ("policy", policy_problem, "reward"),
]


def with_other(problem: dict, name: str = "miou",
               better: str = "higher") -> dict:
    """
    最良を選ぶ指標をその他にし, 名前と向きを答える関数

    Parameters
    ----------
    problem: dict
        問題の設定
    name: str = "miou"
        その他の指標の名前
    better: str = "higher"
        向き (lower か higher)

    Returns
    ----------
    problem: dict
        答えた問題の設定
    """
    # 指標, 名前, 向きの順
    for key, value in (("ml.parts.0.evaluation.metric", "other"),
                       ("ml.parts.0.evaluation.name", name),
                       ("ml.parts.0.evaluation.better", better)):
        problem = answer(problem, key, value)

    return problem


@pytest.mark.parametrize("label, make, stand_in", CASES,
                         ids=[case[0] for case in CASES])
def test_other_metric_exported(
    tmp_path: Path, label: str, make: Callable[[], dict], stand_in: str
) -> None:
    """
    その他の指標を選んでも, どの型でも置き換えの指標で書き出し, 名前と
    向きを受け渡し, 確認, README, config に残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    label: str
        型の名前 (テストの名前)
    make: Callable[[], dict]
        書き出せる問題の設定を作る関数
    stand_in: str
        置き換えの指標

    Returns
    ----------
    None
    """
    # 書き出しは止めず, 受け渡しは置き換えの指標で監視する
    problem = with_other(make())
    assert project_error(problem) is None, label
    training = handoff(problem)["training"]
    assert training["metric"] == stand_in
    assert training["monitor"] == f"valid/{stand_in}"
    assert training["mode"] == ("max" if stand_in in ("accuracy", "reward")
                                else "min")
    assert training["other"] == {"name": "miou", "better": "higher"}

    # 確認は指標の問いに 1 つの warning で, 記録されないことと置き換えと
    # 判定できないこと
    found = [item for item in check(problem)
             if item["id"] == "ml.parts.0.evaluation.metric"]
    assert [item["level"] for item in found] == ["warning"]
    message = found[0]["message"]
    for words in ("miou は、書き出す学習のスクリプトが記録しません",
                  "で選んで書き出します", "判定できません"):
        assert words in message

    # README の節と, config の監視の行の前のコメント
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    readme = (project / "README.md").read_text("utf-8")
    assert "## その他の指標" in readme
    assert "`miou` (大きいほど良い)" in readme
    assert f"`{stand_in}` (`valid/{stand_in}`" in readme
    lines = (project / "configs" / "default" / "train.yaml").read_text(
        "utf-8"
    ).splitlines()
    place = lines.index(f"  monitor: valid/{stand_in}")
    assert "その他の指標 miou (大きいほど良い)" in "\n".join(lines[:place])
    config = yaml.safe_load("\n".join(lines))
    assert config["trainer"]["monitor"] == f"valid/{stand_in}"


def test_other_metric_not_warned() -> None:
    """
    その他でない指標と, 名前に答えていないその他の指標では, 置き換えの
    warning を出さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 候補の指標と, 名前が空のその他 (名前の問いが足りない答えになる)
    plain = example_problem("解約の引き止め")
    unnamed = answer(plain, "ml.parts.0.evaluation.metric", "other")
    for problem in (plain, unnamed):
        assert not any(item["id"] == "ml.parts.0.evaluation.metric"
                       and item["level"] == "warning"
                       for item in check(problem))
    assert handoff(plain)["training"]["other"] is None


def test_other_metric_trains(tmp_path: Path) -> None:
    """
    列の予測でその他の指標を選んだ問題を書き出し, 置き換えの指標で 1
    エポック学習できることを確かめる関数 (PyTorch と段階のライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 月の料金の回帰で, その他の指標 wape (小さいほど良い) を選ぶ
    for name in TRAINING:
        pytest.importorskip(name)
    problem = with_other(member_problem(tmp_path, "regression"), "wape",
                         "lower")
    assert project_error(problem) is None
    run = train_project(problem, tmp_path / "project", 0.2,
                        ["trainer.epochs=1"])

    # 記録は置き換えの指標の valid/mae で, その他の指標は無い
    with (run / "history.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert "valid/mae" in rows[0] and "valid/wape" not in rows[0]
    assert float(rows[0]["valid/mae"]) >= 0
    config = yaml.safe_load((tmp_path / "project" / "configs" / "default"
                             / "train.yaml").read_text("utf-8"))
    assert config["trainer"]["monitor"] == "valid/mae"
    assert config["trainer"]["mode"] == "min"
    assert (run / "final_model.pt").exists()
