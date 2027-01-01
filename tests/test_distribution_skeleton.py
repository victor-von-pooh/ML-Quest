import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from ml_quest import (
    answer, handoff, make_project, project_error, recipe_from, record_project
)

# 会員の表の作り方と学習に要るものは, 結果の良し悪しの判定のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trivial_skeleton import TRAINING, member_problem  # noqa: E402


def distribution_problem(root: Path) -> dict:
    """
    会員の表の回帰で, 意思決定をしない, 出力の形を分布にした問題の設定を
    作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = answer(member_problem(root, "regression"), "action.decision",
                     {"type": "none"})
    problem = answer(problem, "ml.parts.0.output", "distribution")

    return problem


def test_distribution_files(tmp_path: Path) -> None:
    """
    回帰で出力の形が分布なら, 分位点を学ぶ学習のスクリプト, 水準の config,
    README, 受け渡しの出力の大きさを書き出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # データを入れるのに ML-EDA が要る
    pytest.importorskip("ml_eda")
    problem = distribution_problem(tmp_path)
    assert handoff(problem)["model"]["outputs"] == 3
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    script = (project / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert all(len(line) <= 79 for line in script.splitlines())
    assert "class MedianModel" in script
    assert 'form="distribution"' in script
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["model"]["quantiles"] == [0.1, 0.5, 0.9]
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "分位点の水準の数" in readme


def test_value_has_no_distribution(tmp_path: Path) -> None:
    """
    出力の形が値の回帰には, 分位点の行を足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = answer(member_problem(tmp_path, "regression"),
                     "action.decision", {"type": "none"})
    assert handoff(problem)["model"]["outputs"] == 1
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert "MedianModel" not in script
    config = yaml.safe_load((tmp_path / "project/configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert "quantiles" not in config["model"]


def test_distribution_training(tmp_path: Path) -> None:
    """
    分布のテンプレートで短く学び, 区間の割合を記録し, 分位点を出す推論パッケージ
    ができることを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # データセットと, 出力を水準の数にした全結合 1 層の定義
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    inference = pytest.importorskip("ml_inference")
    problem = distribution_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["steps"][0]["columns"] += ["plan", "churned"]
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
                                      "out_features": 3}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")

    # 短い学習 (別のプロセスで)
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=20", "optimizer.params.lr=0.05"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*"))
    assert len(runs) == 1
    log = (runs[0] / "train.log").read_text(encoding="utf-8")
    assert "分位点の区間に入った割合" in log

    # 列ごとのずれの表は 0.5 の分位点で数えた正解の列 1 つの 1 行
    errors = json.loads(
        (runs[0] / "evaluations" / "target_errors_test.json")
        .read_text(encoding="utf-8")
    )["rows"]
    assert [item["column"] for item in errors] == ["monthly_fee"]
    assert 0 <= errors[0]["mae"] and 0 < errors[0]["trivial_mae"]

    # 推論パッケージは分布で, 水準ごとの分位点の列を出す
    bundle = inference.load_bundle(str(runs[0] / "inference"))
    frame = inference.infer(bundle, load["path"])["frame"]
    assert {"prediction", "q:0.1", "q:0.5", "q:0.9"} <= set(frame.columns)

    # 水準の数と合わない出力の定義は, 学習の前に止まる
    spec["nodes"]["head"]["params"]["out_features"] = 1
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 1
    assert "水準の数 3 と合いません" in done.stdout


def test_distribution_needs_one_target(tmp_path: Path) -> None:
    """
    正解の列が複数のときに出力の形を分布にすると, 書き出す前に止めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # まとめて予測する列 (続けた月の数) を足す
    pytest.importorskip("ml_eda")
    problem = distribution_problem(tmp_path)
    for key, value in (("ml.parts.0.target.extra", ["months"]),
                       ("information.known", ["plan", "inquiries",
                                              "churned"])):
        problem = answer(problem, key, value)
    message = project_error(problem)
    assert message is not None
    assert message.startswith("出力の形が分布のテンプレートを書き出せるのは")
