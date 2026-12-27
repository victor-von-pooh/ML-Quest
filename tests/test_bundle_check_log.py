"""
推論パッケージの評価と学習の記録を比べた結果の, 学習のログの文のテスト
"""
from pathlib import Path
import shutil
import textwrap
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest
import yaml

from ml_quest import example_problem, make_project
from ml_quest.assembly import write_assembly

from test_same_rows import exported, order_problem, write_orders
from test_trivial_skeleton import TRAINING
from test_uplift_skeleton import only_run, run_script

# 推論パッケージの検証用の評価 (元の単位)
CHECK = {"split": "valid", "rows": 40, "metric": "mae", "value": 2.602}

# 前処理の後の単位で比べた 2 つの値の文
SCALED = "前処理の後の単位では "


@pytest.mark.parametrize("write", [make_project, write_assembly])
@pytest.mark.parametrize("check, told", [
    (None, None),
    # 対数変換などをかけた回帰は, 前処理の後の単位で比べた 2 つの値
    ({**CHECK, "recorded": None, "matches": True,
      "scaled": {"value": 0.25228, "recorded": 0.2523}},
     f"2.6020 ({SCALED}0.2523, 同じ単位の学習の記録 0.2523, 合う: True)"),
    ({**CHECK, "recorded": None, "matches": False,
      "scaled": {"value": 0.25228, "recorded": 0.9}},
     f"2.6020 ({SCALED}0.2523, 同じ単位の学習の記録 0.9, 合う: False)"),
    # 同じ単位で比べたとき (scaled の無い古い ML-Inference も)
    ({**CHECK, "recorded": 2.602, "matches": True},
     "2.6020 (記録 2.602, 合う: True)"),
    ({**CHECK, "recorded": None, "matches": None},
     "2.6020 (監視した指標が accuracy か mae でないので, 学習の記録とは"
     "比べない)"),
])
def test_check_log(
    tmp_path: Path, write: Callable, check: Optional[dict],
    told: Optional[str]
) -> None:
    """
    書き出した学習のスクリプトが, 学習の記録と比べた単位の値をログに書く
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    write: Callable
        プロジェクトを書き出す関数
    check: Optional[dict]
        ML-Inference の make_bundle が返す check
    told: Optional[str]
        ログに出る文の後ろ (None なら何も書かない)

    Returns
    ----------
    None
    """
    # main の最後の, 推論パッケージを作った後の所だけを動かす
    write(example_problem("解約の引き止め"), tmp_path / "project",
          accept_errors=True)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    code = script[script.index('    check = info["check"]\n'):
                  script.index("\n\nif __name__")]
    lines: list[str] = []
    names: dict[str, Any] = {
        "info": {"check": check},
        "experiment": SimpleNamespace(
            logger=SimpleNamespace(info=lines.append)
        ),
        "MISSING": {"rows": []},
    }
    exec(textwrap.dedent(code), names)
    assert lines == (
        [] if told is None else [f"推論パッケージ: valid の mae {told}"]
    )


@pytest.mark.parametrize("write", [make_project, write_assembly])
def test_log_target_training(tmp_path: Path, write: Callable) -> None:
    """
    目的変数に対数変換をかけた回帰を学習すると, 比べた値がログに残る
    ことを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    write: Callable
        プロジェクトを書き出す関数

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    write_orders(tmp_path)
    problem = order_problem(tmp_path, "regression")
    _, dataset = exported(problem, tmp_path / "first",
                          ({"op": "log", "columns": ["amount"]},))
    project = tmp_path / "project"
    write(problem, project, accept_errors=True)
    shutil.copytree(tmp_path / "first" / "outputs" / "dataset",
                    project / "outputs" / "dataset")
    width = len(dataset.features)
    (project / "models" / "model.yaml").write_text(yaml.safe_dump({
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": [2, width]}},
        "nodes": {"head": {
            "unit": "nn.Linear", "inputs": "x",
            "params": {"in_features": width, "out_features": 1},
        }},
        "outputs": {"y": "head"},
    }), encoding="utf-8")
    done = run_script(project, ("trainer.epochs=2",
                                "experiment.device=cpu"))
    assert done.returncode == 0, done.stderr[-2000:]
    run = only_run(project)
    check = yaml.safe_load((run / "inference" / "inference.yaml").read_text(
        encoding="utf-8"
    ))["check"]
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "学習の記録とは比べない" not in log

    # 単位をそろえて比べる ML-Inference なら, 記録と合う
    if "scaled" in check:
        assert f"({SCALED}{check['scaled']['value']:,.4f}, 同じ単位" in log
        assert "合う: True" in log
    else:
        assert f"記録 {check['recorded']}, 合う: " in log
