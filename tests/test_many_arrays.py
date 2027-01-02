"""
入力が 2 種類以上ある数値の配列の予測が, 名前とデータだけで進むことを確かめるテスト
"""
from pathlib import Path

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, get_value, make_project, new_problem,
    reread_data, skeleton_type, stale_reading, with_reduction
)
from ml_quest.known_kinds import ARRAY_MARKS
from ml_quest.questions import (
    PART, SETS, SETS_TITLE, SOUGHT, SOUGHT_TITLE
)

from test_array_sets import write_sets
from test_reduction_values import errors, reduced

pytest.importorskip("ml_eda")


def write_kinds(root: Path, *names: str, **others: tuple) -> str:
    """
    種類ごとのフォルダに配列を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    *names: str
        種類の名前
    **others: tuple
        write_sets の設定

    Returns
    ----------
    source: str
        書いた場所
    """
    source = str(write_sets(root, "{kind}/{run}",
                            kinds={name: 1.0 for name in names}, **others))

    return source


def settled(problem: dict) -> dict:
    """
    画面と同じように, 読み方に効く答えが変わっていれば 1 度だけ読み直す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    read: dict
        もう読み直しの要らない問題の設定
    """
    read = reread_data(problem) if stale_reading(problem) else problem
    assert stale_reading(read) == []

    return read


@pytest.mark.parametrize("first", ["data", "reduction"])
@pytest.mark.parametrize("waves", [(), ("force", "heat", "moved")])
def test_every_input_is_used(
    first: str, waves: tuple, tmp_path: Path
) -> None:
    """
    求めたい配列だけを聞き, 残りの配列を全て入力に使うことを確かめる関数

    Parameters
    ----------
    first: str
        先に入れるもの (data か reduction)
    waves: tuple
        複素数にする種類
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_kinds(tmp_path / "data", "force", "heat", "moved",
                         waves=waves)
    problem = new_problem("例")
    if first == "data":
        problem = attach_data(problem, source)
    problem = with_reduction(problem, reduced(["計算の結果をまねる予測"]))
    if first == "reduction":
        problem = attach_data(problem, source)
    problem = settled(problem)
    assert [item["message"] for item in check(problem)] == [
        f"「{SOUGHT_TITLE}」に答えてください。"]

    problem = settled(answer(problem, SOUGHT, "moved"))
    assert check(problem) == [] and skeleton_type(problem) == "compose"
    lines = get_value(problem, f"{PART}.compose.names")
    assert "force、heat から moved を求める" in lines
    make_project(problem, tmp_path / "project")


def test_one_input_uses_template(tmp_path: Path) -> None:
    """
    入力が 1 種類なら式で組まず, データを入れ替えると組み方も替わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pair = write_kinds(tmp_path / "pair", "force", "target")
    many = write_kinds(tmp_path / "many", "force", "heat", "target")
    problem = with_reduction(new_problem("例"), reduced(["数値の配列の予測"]))
    fresh = settled(attach_data(problem, pair))
    for source, role in ((pair, "predict"), (many, "compose"),
                         (pair, "predict")):
        problem = settled(attach_data(problem, source))
        assert get_value(problem, f"{PART}.role") == role
        assert check(problem) == []
    for key in ("target.kind", "output", "compose.names", "compose.terms",
                *ARRAY_MARKS):
        place = f"{PART}.{key}"
        assert get_value(problem, place) == get_value(fresh, place), key


@pytest.mark.parametrize("key, value", [
    ("shapes", ["map"]), ("clues", ["simulation"])])
def test_changed_form_is_replaced(
    key: str, value: list, tmp_path: Path
) -> None:
    """
    式で組んだ後に形の答えを変えても, 名前を書き直せば元の組み方に戻り, 別の名前に
    すれば前の答えが残らないことを確かめる関数

    Parameters
    ----------
    key: str
        変える形の答え
    value: list
        変えた後の値
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_kinds(tmp_path / "data", "force", "heat", "target")
    bare = attach_data(new_problem("例"), source)
    first = settled(with_reduction(bare, reduced(["数値の配列の予測"])))
    assert check(first) == []
    changed = answer(first, f"{PART}.{key}", value)
    again = settled(with_reduction(changed, reduced(["数値の配列の予測"])))
    assert check(again) == []
    other = settled(with_reduction(changed, reduced(["分類"])))
    fresh = settled(with_reduction(bare, reduced(["分類"])))
    for name in ("role", "compose.terms", *ARRAY_MARKS):
        place = f"{PART}.{name}"
        assert get_value(again, place) == get_value(first, place), name
        assert get_value(other, place) == get_value(fresh, place), name


@pytest.mark.parametrize("after", ["分類", "場の時間変化の予測", "領域分割"])
def test_rewriting_removes_lines(after: str, tmp_path: Path) -> None:
    """
    何の問題かを書き直すと, 配列の全てを使う式と答えが残らないことを確かめる関数

    Parameters
    ----------
    after: str
        書き直す名前
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_kinds(tmp_path / "data", "force", "heat", "target")
    bare = attach_data(new_problem("例"), source)
    first = settled(with_reduction(bare, reduced(["数値の配列の予測"])))
    problem = settled(with_reduction(first, reduced([after])))
    fresh = settled(with_reduction(bare, reduced([after])))
    for key in ("role", "output", "target.kind", "compose.names",
                "compose.terms", "sets", *ARRAY_MARKS):
        place = f"{PART}.{key}"
        assert get_value(problem, place) == get_value(fresh, place), key
    back = settled(with_reduction(problem, reduced(["数値の配列の予測"])))
    assert get_value(back, f"{PART}.compose") == get_value(
        first, f"{PART}.compose") and errors(back) == []


def test_apart_answer_is_told(tmp_path: Path) -> None:
    """
    1 つのファイルを 1 件と答えると, 読み直しを繰り返さず, 集めて 1 件にする答えを選
    ぶよう伝え, 選び直せば進むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_kinds(tmp_path / "data", "force", "heat", "target")
    problem = with_reduction(new_problem("例"), reduced(["数値の配列の予測"]))
    problem = settled(attach_data(problem, source))
    apart = settled(answer(problem, SETS, "single"))
    assert get_value(apart, SETS) == "single"
    assert [item["message"] for item in check(apart)] == [
        f"「{SETS_TITLE}」では、配列を集めて 1 件にする答えを選んでください。"]
    assert check(settled(answer(apart, SETS, "kinds"))) == []


@pytest.mark.parametrize("fields, values, goal", [
    (("force", "heat"), ("speed",), "speed"),
    (("force", "moved"), ("speed",), "moved"),
    (("moved",), ("angle", "speed"), "moved")])
def test_single_values_are_used(
    fields: tuple, values: tuple, goal: str, tmp_path: Path
) -> None:
    """
    1 件に 1 つの値も, 入力にも求めるものにもなることを確かめる関数

    Parameters
    ----------
    fields: tuple
        配列の種類
    values: tuple
        1 件に 1 つの値の種類
    goal: str
        求めるもの
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    root = Path(write_kinds(tmp_path / "data", *fields))
    for name in values:
        (root / name).mkdir()
        for place, path in enumerate(sorted((root / fields[0]).iterdir())):
            np.save(root / name / path.name, np.float32([place]))
    problem = with_reduction(attach_data(new_problem("例"), str(root)),
                             reduced(["数値の配列の予測"]))
    problem = settled(answer(settled(problem), SOUGHT, goal))
    assert check(problem) == []
    used = "、".join(name for name in (*fields, *values) if name != goal)
    lines = get_value(problem, f"{PART}.compose.names")
    assert f"{used} から {goal}" in lines


def test_chosen_role_is_kept(tmp_path: Path) -> None:
    """
    式で組んだ後に使う人が選び直した役割は, 読み直しても変えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_kinds(tmp_path / "data", "force", "heat", "target")
    problem = settled(with_reduction(attach_data(
        new_problem("例"), source), reduced(["数値の配列の予測"])))
    assert get_value(problem, f"{PART}.role") == "compose"
    chosen = settled(answer(problem, f"{PART}.role", "predict"))
    for read in (chosen, reread_data(chosen), attach_data(chosen, source)):
        assert get_value(read, f"{PART}.role") == "predict"
