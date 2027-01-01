"""
書き出した後にすること (next_steps) と, 実験の名前の既定値 (default_name) が,
書き出したプロジェクトの中身と同じことを確認するテスト
"""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from composed import composed
from ml_quest import (
    add_part, answer, default_name, example_problem, handoff, make_project,
    new_problem, next_steps, record_project, stage_needs
)
from ml_quest.examples import EXAMPLES
from ml_quest.questions import PART


# 手元の表を使う課題の, 表の列
COLUMNS = {"stores": ("横", "縦", "量"), "inverse": ("場所", "時刻", "温度")}


def prepared(name: str, root: Path) -> dict:
    """
    課題の問題の設定を, 表を使う課題には表も入れて作る関数

    Parameters
    ----------
    name: str
        課題の名前
    root: Path
        表を書く場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if name not in COLUMNS:
        return composed(name)
    pytest.importorskip("ml_eda")
    path = root / f"{name}.csv"
    pd.DataFrame({
        column: [row / 10 + index for row in range(40)]
        for index, column in enumerate(COLUMNS[name])
    }).to_csv(path, index=False)
    problem = composed(name, path, root / "copies")

    return problem


@pytest.mark.parametrize("name, stages", [
    ("heat", ["model", "train", "infer"]), ("layout", ["train"]),
    ("inverse", ["data", "model", "train"]), ("stores", ["data", "train"])
])
def test_steps_are_the_readme(
    name: str, stages: list[str], tmp_path: Path
) -> None:
    """
    データを使う課題だけがデータの分析から始まり, モデルのある課題だけにモデル
    の作成が入る. README の手順は同じ並びで, 要る段階は stage_needs と同じ

    Parameters
    ----------
    name: str
        課題の名前
    stages: list[str]
        手順の段階
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = prepared(name, tmp_path)
    steps = next_steps(problem)
    assert steps is not None and [step["stage"] for step in steps] == stages
    assert [step["optional"] for step in steps] == [
        stage == "model" for stage in stages
    ]
    needs = stage_needs(problem)
    assert [step["stage"] for step in steps if not step["optional"]] == [
        stage for stage, need in needs.items() if need["needed"]
    ]

    # 画面の文は, 記号の無い, 句点で終わる文
    for step in steps:
        assert step["text"].endswith("。")
        assert not any(mark in step["text"] for mark in ("`", "**"))

    make_project(problem, tmp_path / "project")
    readme = (tmp_path / "project" / "README.md").read_text(encoding="utf-8")
    part = readme.split("## 次にすること\n\n")[1].split("\n\n## ")[0]
    lines = part.splitlines()
    assert len(lines) == len(steps)
    for index, (line, step) in enumerate(zip(lines, steps), 1):
        assert line.startswith(f"{index}. **")
        said = line.split("): ", 1)[1].replace(" (`task: none`) ", "")
        said = said.replace("`", "").replace(", ", "、").replace(". ", "。")
        assert said.rstrip(".") + "。" == step["text"]


@pytest.mark.parametrize("name, ready, later", [
    ("heat", ["u"], []), ("complex", ["G"], [])
])
def test_model_step_is_the_files(
    name: str, ready: list[str], later: list[str], tmp_path: Path
) -> None:
    """
    「標準の定義で学習します」と伝える定義だけが, 書き出したプロジェクトにある.
    初めて学習するときに書く定義と, 保存するときに書く名前も画面の文にある

    Parameters
    ----------
    name: str
        課題の名前
    ready: list[str]
        書き出すときに定義を書くモデル
    later: list[str]
        初めて学習するときに定義を書くモデル
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = composed(name)
    steps = next_steps(problem)
    assert steps is not None and steps[0]["stage"] == "model"
    text = steps[0]["text"]
    for names, words in (
        (ready, "何もしなければ、標準の定義 ({}) で学習します。"),
        (later, "標準の定義 ({}) は、初めて学習するときに自動で書きます。")
    ):
        places = "、".join(f"models/{item}.yaml" for item in names)
        assert (words.format(places) in text) == bool(names)
    item, = ready + later
    assert f"定義 (models/{item}.yaml) が開くので" in text
    assert ("学習した後なら、" in text) == bool(later)
    assert "models/ の下の名前" not in text

    # 問題を選ぶと開くのは, 問題の設定に記録した定義
    make_project(problem, tmp_path)
    model = handoff(record_project(problem, tmp_path))["model"]
    assert model["project_model_spec"] == str(
        tmp_path.resolve() / "models" / f"{item}.yaml"
    )
    pytest.importorskip("ml_modelcontrol")
    assert sorted(item.stem for item in (tmp_path / "models").iterdir()) == (
        ready
    )


def test_model_step_names_every_model(tmp_path: Path) -> None:
    """
    形がデータで決まる 2 つのモデルは, 学習の前に定義が無い. 条件の無い課題で
    は, 破った量を見るようには言わない
    """
    image_module = pytest.importorskip("PIL.Image")
    pytest.importorskip("ml_eda")
    (tmp_path / "images").mkdir()
    for index in range(8):
        image_module.new("L", (16, 16), index * 20).save(
            tmp_path / "images" / f"{index}.png"
        )
    problem = composed("squeeze", tmp_path / "images", tmp_path / "copies")
    steps = next_steps(problem)
    assert steps is not None
    texts = {step["stage"]: step["text"] for step in steps}
    assert texts["model"].startswith("標準の定義 (models/E.yaml、models/G.yaml)")
    assert "学習した後なら、定義 (models/E.yaml) が開く" in texts["model"]
    assert "「models/ の下の名前」に G と書いて" in texts["model"]
    assert "直接直しても" not in texts["model"]
    assert "検証用の分割を必ず" in texts["data"]
    assert "破った量" not in texts["train"]
    make_project(problem, tmp_path / "project")
    assert not list((tmp_path / "project" / "models").iterdir())
    place = record_project(problem, tmp_path / "project")["project"]
    assert Path(place["model_spec"]).name == "E.yaml"


def test_data_out_of_formulas_is_not_a_step(tmp_path: Path) -> None:
    """
    データを入れても, 式が使わなければ, データの分析から始めるように言わない
    """
    problem = prepared("stores", tmp_path)
    for name, text in (("names", "p: 求める 2"), ("terms", "a: sum(p^2)"),
                       ("measures", None)):
        problem = answer(problem, f"{PART}.compose.{name}", text)
    steps = next_steps(problem)
    assert steps is not None and [step["stage"] for step in steps] == ["train"]


def test_steps_not_given_yet() -> None:
    """
    まだ手順を返せない問題と, 直す所が残る式では None. 段に分けた問題では, 選ん
    だ段の手順を返す
    """
    problem = composed("heat")
    assert next_steps(new_problem("x")) is None
    assert next_steps(answer(problem, "ml.use", False)) is None
    assert next_steps(answer(problem, f"{PART}.role", "own")) is None
    assert next_steps(example_problem(next(iter(EXAMPLES)))) is None
    broken = answer(problem, f"{PART}.compose.terms", "a: sum(")
    assert next_steps(broken) is None

    chained = add_part(problem, "次の段")
    assert next_steps(chained, 0) == next_steps(problem)
    assert next_steps(chained, 1) is None
    with pytest.raises(ValueError):
        next_steps(chained)


def test_default_name_is_used(tmp_path: Path) -> None:
    """
    名前を省略して書き出した config の実験の名前と同じ. 書き出せない問題は None
    """
    problems = {name: example_problem(name) for name in EXAMPLES}
    problems["heat"] = composed("heat")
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
    assert default_name(problems["heat"]) == "compose"
    assert default_name(new_problem("x")) is None
