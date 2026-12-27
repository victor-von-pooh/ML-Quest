import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from ml_quest import (
    answer, attach_data, example_problem, make_project, recipe_from,
    record_project
)

from test_assembly import load_script
from test_trivial_skeleton import TRAINING


def forecast_problem(root: Path, mode: str, current: Optional[dict]) -> dict:
    """
    1 期先の売れた数を当てる, データのある時系列の予測の問題を作る関数

    Parameters
    ----------
    root: Path
        表の CSV を書く場所
    mode: str
        point (N 期先だけ) か range (1〜N 期先の全て)
    current: Optional[dict]
        今のやり方の書き方 (None なら書かない)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pd = pytest.importorskip("pandas")
    from test_project_data import daily_csv

    # 売れた数と少し違う, 今のやり方で決めた数 plan の列を足した表
    root.mkdir()
    path = daily_csv(root)
    frame = pd.read_csv(path)
    frame["plan"] = frame["sales"] + frame.index % 5
    frame.to_csv(path, index=False)
    problem = attach_data(example_problem("総菜を作る量"), str(path),
                          copy_to=str(root / "copies"))
    for key, value in (
        ("ml.parts.0.horizon", 1), ("ml.parts.0.horizon_mode", mode),
        ("action.decision", {"type": "none"}), ("action.current", current),
    ):
        problem = answer(problem, key, value)

    return problem


def exported(problem: dict, project: Path, lead: Optional[dict] = None) -> Any:
    """
    学習のプロジェクトとデータセットとモデルの定義を書き出し, 学習の
    スクリプトを読む関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        プロジェクトを書き出す場所
    lead: Optional[dict] = None
        正解を先の期へずらす手順で変える引数 (None なら問題の設定のまま)

    Returns
    ----------
    module: Any
        train.py のモジュール (main は呼ばない)
    """
    eda = pytest.importorskip("ml_eda")
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    for step in recipe["steps"]:
        if step["op"] == "lead":
            step.update(lead or {})
    recipe["steps"].append({"op": "one_hot", "columns": ["store", "item"]})
    recipe["split"]["test"] = 0.2
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    places = record_project(problem, project)["project"]
    eda.export_dataset(data, recipe, Path(places["dataset"]))

    # 出力の大きさは, データセットの目的変数の数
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
    module = load_script(project, f"ahead_{project.parent.name}")

    return module


def train(
    module: Any, project: Path, monkeypatch: Any, changes: tuple = ()
) -> None:
    """
    学習のスクリプトを, 同じプロセスで 1 周だけ最後まで動かす関数

    Parameters
    ----------
    module: Any
        学習のスクリプト
    project: Path
        プロジェクトの場所
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    changes: tuple = ()
        設定を変える引数 (trainer.epochs=30 など)

    Returns
    ----------
    None
    """
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "experiment.device=cpu", "trainer.epochs=1", *changes
    ])
    logger = logging.getLogger("ml_found")
    before = list(logger.handlers)
    try:
        module.main()
    finally:
        # 次の学習の記録が前の train.log に書かれないように外す
        for handler in [item for item in logger.handlers
                        if item not in before]:
            logger.removeHandler(handler)
            handler.close()


@pytest.mark.parametrize("current", [
    {"type": "column", "column": "plan"}, {"type": "lag", "periods": 1},
    {"type": "mean", "periods": 7},
], ids=["column", "lag", "mean"])
def test_one_ahead_range(
    tmp_path: Path, monkeypatch: Any, current: dict
) -> None:
    """
    「1〜N 期先の全て」で N が 1 でも, 今のやり方と比べて学習が最後まで
    進み, 評価の表の値が「1 期先だけ」と同じになることを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    current: dict
        今のやり方の書き方

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    found = {}
    for mode in ("range", "point"):
        project = tmp_path / mode / "project"
        problem = forecast_problem(tmp_path / mode, mode, current)
        train(exported(problem, project), project, monkeypatch)
        run = next((project / "outputs").glob("*/*/*/train.log")).parent
        assert (run / "inference" / "inference.yaml").is_file()

        # 目的変数の名前だけは違う (range は sales_lead1)
        found[mode] = {
            path.stem: [
                {key: value for key, value in row.items() if key != "column"}
                for row in json.loads(path.read_text("utf-8"))["rows"]
            ] for path in (run / "evaluations").glob("*.json")
        }
    assert found["range"] == found["point"]
    tables = found["range"]
    assert tables["baseline_test"][0]["mae_baseline"] > 0
    assert "current" in {row["trivial_kind"] for row in tables["trivial_test"]}


def test_several_targets_refused(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    """
    1 つの値を学ぶ学習のスクリプトが, 目的変数が複数のデータセットを, 学習
    の前に断ることを確かめる関数 (PyTorch と段階のライブラリが無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    capsys: Any
        表示を読む pytest の道具

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    problem = forecast_problem(tmp_path / "several", "point", None)
    project = tmp_path / "several" / "project"
    module = exported(problem, project, {"horizon": 3, "mode": "range"})
    with pytest.raises(SystemExit) as stopped:
        train(module, project, monkeypatch)
    assert stopped.value.code == 1
    shown = capsys.readouterr().out
    assert "目的変数が 3 個 (sales_lead1, sales_lead2, sales_lead3)" in shown
    assert not list((project / "outputs").glob("*/*/*/train.log"))
