"""
学習の目標の式をアプリが作る問題が, 名前とデータだけで進むことを確かめるテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from ml_quest import (
    add_part, answer, attach_data, check, get_value, make_project, new_problem,
    reduction_of, reread_data, skeleton_type, stale_reading, with_reduction
)
from ml_quest.known_kinds import (
    DRAFTED_DATA, LANGUAGE_NAMES, PAIRED_NAMES
)
from ml_quest.questions import (
    PART, POINT_GOALS, POINT_GOALS_TITLE, STACKED
)

from test_point_values import asked, write_values
from test_reduction_values import errors, reduced

# 配列か点群から式を作る問題 (言語モデルを調整する課題は test_tuned_kinds.py, 組にし
# たファイルから学ぶ課題は test_paired_kinds.py)
ARRAY_KINDS = [kind for kind in DRAFTED_DATA
               if kind not in (*LANGUAGE_NAMES, *PAIRED_NAMES)]

# 式の 4 つの欄の場所
LINES = f"{PART}.compose"


def write_runs(root: Path) -> Path:
    """
    1 回の計算の場を, 時刻の順に 1 つの配列に並べたファイルを書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ

    Returns
    ----------
    root: Path
        書いたフォルダ
    """
    root.mkdir()
    rng = np.random.default_rng(0)
    for index in range(6):
        field = rng.normal(size=(1, 1, 12, 12))
        times = np.exp(-np.arange(8) / 10)[:, None, None, None]
        np.save(root / f"run{index}.npy", (field * times).astype("float32"))

    return root


def answered_problem(kind: str, source: Path) -> dict:
    """
    名前を書かずに, 問いに全て答えて作った問題を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    source: Path
        データの場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if kind != "場の時間変化の予測":
        shapes = ["dense"] if kind == "点群の領域分割" else ["map"]
        problem = asked(source, shapes=shapes)
        return problem
    problem = asked(source, materials=["field"], shapes=["field"],
                    clues=["simulation"])
    problem = reread_data(answer(problem, STACKED, "times"))

    return problem


def named_problem(kind: str, source: Path, first: str) -> dict:
    """
    名前とデータだけを入れた問題を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    source: Path
        データの場所
    first: str
        先に入れるもの (data か reduction)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("例")
    if first == "data":
        problem = attach_data(problem, str(source))
    problem = with_reduction(problem, reduced([kind]))
    if first == "reduction":
        problem = attach_data(problem, str(source))
    if stale_reading(problem):
        problem = reread_data(problem)

    return problem


@pytest.mark.parametrize("first", ["data", "reduction"])
@pytest.mark.parametrize("kind", ARRAY_KINDS)
def test_name_and_data_are_enough(
    kind: str, first: str, tmp_path: Path
) -> None:
    """
    名前とデータだけで, 問いに全て答えたときと同じ式が入り, 書き出せることを確かめる関
    数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    first: str
        先に入れるもの
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_runs(tmp_path / "data") if "場" in kind else (
        write_values(tmp_path / "data", "part" if "領域" in kind else
                     "pressure"))
    problem = named_problem(kind, source, first)
    lines = get_value(problem, LINES)
    assert lines == get_value(answered_problem(kind, source), LINES)
    assert lines["terms"] and skeleton_type(problem) == "compose"

    # 式は見せないので, 式の行の注意も出さない
    assert check(problem) == []
    make_project(problem, tmp_path / "project")
    assert (tmp_path / "project/train.py").exists()

    # 別の問いに答えても, 役割は元に戻らない
    problem = answer(problem, f"{PART}.arrival", ["each"])
    assert get_value(problem, LINES) == lines and errors(problem) == []


@pytest.mark.parametrize("kind", DRAFTED_DATA)
def test_lacking_data_is_told(kind: str) -> None:
    """
    データを入れる前は, 式に答えることを求めず, 要るデータだけを伝えることを確かめる
    関数

    Parameters
    ----------
    kind: str
        何の問題かの名前

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced([kind]))
    found = [item for item in check(problem) if item["level"] == "error"]
    assert [item["id"] for item in found] == ["reduction.data"]
    assert DRAFTED_DATA[kind] in found[0]["message"]


def test_unfit_data_and_open_choice_are_told(tmp_path: Path) -> None:
    """
    作れないデータと, 求める値を選ぶ問いに答えていないことを伝え, 答えれば進むことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    plain = write_values(tmp_path / "plain", "pressure")
    problem = named_problem("点群の領域分割", plain, "data")
    told = [item["message"] for item in check(problem)]
    assert len(told) == 1 and "入れたデータからは作れません" in told[0]

    several = write_values(tmp_path / "several", "pressure", "part")
    for kind, goal in (("点群の領域分割", "part"), ("点ごとの値の予測", "pressure")):
        problem = named_problem(kind, several, "reduction")
        told = [item["message"] for item in check(problem)]
        assert told == [f"「{POINT_GOALS_TITLE}」に答えてください。"]
        chosen = answer(problem, POINT_GOALS, [goal])
        assert errors(chosen) == []
        if kind == "点群の領域分割":
            # 種類の番号でない値
            chosen = answer(problem, POINT_GOALS, ["pressure"])
            told = [item["message"] for item in check(chosen)]
            assert len(told) == 1 and "クラスの番号が入った値だけ" in told[0]

    # 求めるものを先に書いてあれば聞かない
    problem = answer(new_problem("例"), "ml.use", True)
    problem = answer(problem, f"{PART}.what", "面ごとの part")
    problem = with_reduction(attach_data(problem, str(several)),
                             reduced(["点群の領域分割"]))
    assert get_value(problem, POINT_GOALS) == ["part"]
    assert errors(problem) == []


def test_reading_before_naming_is_told(tmp_path: Path) -> None:
    """
    データを先に入れた場は, 名前に合わせて読み直すまで, 作れないデータとは言わないこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = attach_data(new_problem("例"), str(write_runs(tmp_path / "data")))
    problem = with_reduction(problem, reduced(["場の時間変化の予測"]))
    told = [item["message"] for item in check(problem)]
    assert len(told) == 1 and "データを読み直してください" in told[0]
    assert check(reread_data(problem)) == []


def test_emptied_lines_are_told_and_put_back(tmp_path: Path) -> None:
    """
    アプリの入れた式を空にしたまま書き出せず, 6 項目を保存し直すと, もう一度入ること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_values(tmp_path / "data", "part")
    first = named_problem("点群の領域分割", source, "data")
    problem = first
    for name in ("names", "terms", "measures", "uses"):
        problem = answer(problem, f"{LINES}.{name}", None)
    told = [item["message"] for item in check(problem)]
    assert len(told) == 1 and "保存し直す" in told[0]
    problem = with_reduction(problem, reduced(["点群の領域分割"]))
    assert get_value(problem, LINES) == get_value(first, LINES)
    assert errors(problem) == []


@pytest.mark.parametrize("kind", ["圧力の予測", "回帰", "物体検出", "点ごとの値の予測"])
def test_chosen_role_is_kept(kind: str, tmp_path: Path) -> None:
    """
    自分で「式で組み立てる」を選び, 例の式のまま使っている問題は, 何の問題かに何と書い
    ても書き出せるままなことを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_values(tmp_path / "data", "part")
    for shapes in (["map"], ["dense"], ["map", "dense"]):
        problem = asked(source, shapes=shapes)
        written = with_reduction(problem, reduced([kind]))
        assert errors(written) == []
        for key in ("role", "shapes", "keeps", "compose"):
            place = f"{PART}.{key}"
            assert get_value(written, place) == get_value(problem, place)


def test_part_of_chain_asks_for_lines() -> None:
    """
    段が 2 つの問題では, 式の欄が空なら, 名前を書いても答えを求めることを確かめる関
    数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(["点ごとの値の予測"]))
    problem = add_part(problem, "2 段目")
    for key, value in (("role", "predict"), ("output", "value"),
                       ("target.kind", "column"), ("task", "regression")):
        problem = answer(problem, f"ml.parts.1.{key}", value)
    problem = with_reduction(problem, reduced(["点ごとの値の予測", "回帰"]))
    found = errors(problem)
    assert f"{LINES}.names" in found and f"{LINES}.terms" in found


@pytest.mark.parametrize("after", ["分類", "点ごとの値の予測", "物体検出"])
def test_old_lines_are_replaced(after: str, tmp_path: Path) -> None:
    """
    何の問題かを書き直すと, 前の問題の式が残らず, 読めない名前なら食い違いを伝えるこ
    とを確かめる関数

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
    pytest.importorskip("ml_eda")
    source = write_values(tmp_path / "data", "part")
    first = named_problem("点群の領域分割", source, "data")
    problem = with_reduction(first, reduced([after]))
    if after == "物体検出":
        assert get_value(problem, LINES) == get_value(first, LINES)
        assert errors(problem) == ["reduction.problems"]
        problem = with_reduction(problem, reduced(["分類"]))
        after = "分類"
    fresh = named_problem(after, source, "data")
    for key in ("names", "terms", "measures", "uses"):
        place = f"{LINES}.{key}"
        assert get_value(problem, place) == get_value(fresh, place)
    assert get_value(problem, f"{PART}.role") == get_value(
        fresh, f"{PART}.role")


def test_changed_form_is_told_and_replaced(tmp_path: Path) -> None:
    """
    名前から入れた形の答えを変えると, 名前との食い違いを伝え, 名前を書き直せば, 変えた
    後の式も残らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_values(tmp_path / "data", "part")
    first = named_problem("点群の領域分割", source, "data")
    bare = attach_data(new_problem("例"), source)
    fresh = with_reduction(bare, reduced(["分類"]))
    for key, value in (("shapes", ["map"]), ("shapes", ["map", "field"]),
                       ("clues", ["simulation"]), ("keeps", ["behavior"])):
        changed = answer(first, f"{PART}.{key}", value)
        problem = with_reduction(changed, reduced(["分類"]))
        for name in ("role", "output", "compose.terms"):
            place = f"{PART}.{name}"
            assert get_value(problem, place) == get_value(fresh, place), name
        assert errors(problem) == errors(fresh)
    changed = answer(first, f"{PART}.shapes", ["map"])
    told = [item["message"] for item in check(changed)]
    assert len(told) == 1 and "「点ごとの値の予測」のままです" in told[0]


@pytest.mark.parametrize("kind", ["点群の領域分割", "分類", None])
def test_own_lines_are_kept(kind: Optional[str]) -> None:
    """
    使う人が自分で書いた式は, 何の問題かを書いても変えないことを確かめる関数

    Parameters
    ----------
    kind: Optional[str]
        何の問題かの名前 (None なら 6 項目を消す)

    Returns
    ----------
    None
    """
    problem = asked(shapes=["dense"], names="x: 変数 3 個", terms="差: mean(x^2)")
    written = with_reduction(problem, reduced([kind]) if kind else {})
    for key in ("role", "shapes", "keeps", "compose"):
        place = f"{PART}.{key}"
        assert get_value(written, place) == get_value(problem, place)
    assert "reduction.problems" not in errors(written)


def test_assumed_order_of_times_is_told(tmp_path: Path) -> None:
    """
    1 つのファイルを 1 回の計算の時刻の並びとみなしたことを伝え, 違うと答えれば, 伝
    えるのをやめることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_runs(tmp_path / "data")
    problem = named_problem("場の時間変化の予測", source, "reduction")
    told = [entry for entry in reduction_of(problem)["assumed"]
            if entry["key"] == STACKED]
    assert len(told) == 1 and told[0]["item"] == "data"
    problem = reread_data(answer(problem, STACKED, "single"))
    assert STACKED not in [
        entry["key"] for entry in reduction_of(problem).get("assumed", [])]
