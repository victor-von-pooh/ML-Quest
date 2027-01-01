"""
実験の名前の既定値 (default_name) が書き出したプロジェクトの中身と同じことと,
書き出した後にすること (next_steps) をまだ返せない問題では None になることを
確認するテスト
"""

from pathlib import Path

import pytest
import yaml

from ml_quest import (
    default_name, example_problem, make_project, new_problem, next_steps
)
from ml_quest.examples import EXAMPLES


def test_steps_not_given_yet() -> None:
    """
    まだ手順を返せない問題では None
    """
    assert next_steps(new_problem("x")) is None
    assert next_steps(example_problem(next(iter(EXAMPLES)))) is None


def test_default_name_is_used(tmp_path: Path) -> None:
    """
    名前を省略して書き出した config の実験の名前と同じ. 書き出せない問題は None
    """
    problems = {name: example_problem(name) for name in EXAMPLES}
    used = 0
    for index, problem in enumerate(problems.values()):
        name = default_name(problem)
        if name is None:
            with pytest.raises(ValueError):
                make_project(problem, tmp_path / str(index))
            continue
        make_project(problem, tmp_path / str(index))
        config = yaml.safe_load(
            (tmp_path / str(index) / "configs/default/train.yaml").read_text(
                encoding="utf-8"
            )
        )
        assert config["experiment"]["name"] == name
        used += 1
    assert used >= 5
    assert default_name(new_problem("x")) is None
