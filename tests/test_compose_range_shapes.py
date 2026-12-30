# 学習の後に使う値で, データと範囲の座標の両方を使う式から, 1 件ごとの立体と輪郭を受
# け取る行を確かめるテスト
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from composed import FORMULAS, composed, read_dxf, read_stl
from ml_quest import make_project
from ml_quest.compose import Reading, compose_config, read_compose
from ml_quest.compose_lines import form_words
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.formula_syntax import parse_formula
from test_compose_training import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_eda", "ml_found.compose.voxels",
            "ml_modelcontrol.shapes")

# 部品の寸法と点の座標から, 点が部品の中かを答える課題
NAMES = """
x, y, z: -1..1
t: 0..2
点: 3 列, -2..2
u: モデル 5 -> 1
v: モデル 4 -> 1
w: モデル 6 -> 1
m: モデル 5 -> 2
"""
TERMS = """
立体の差: mse(u(cat(寸法, 所, dim=1)), 中)
平面の差: mse(v(cat(寸法, 所[:, :2], dim=1)), 中)
動く差: mse(w(cat(寸法, 所, 中, dim=1)), 中)
2 つの差: mse(m(cat(寸法, 所, dim=1))[:, :1], 中)
"""
DATA = {"寸法": [2], "所": [3], "中": [1]}
SOLID, FLAT = "u(cat(寸法, x, y, z, dim=1))", "v(cat(寸法, x, y, dim=1))"


def used(line: str, names: str = NAMES, terms: str = TERMS) -> Reading:
    """
    学習の後に使う値の行を書いた課題を読む関数

    Parameters
    ----------
    line: str
        使う値の行
    names: str = NAMES
        式で使うもの
    terms: str = TERMS
        小さくするもの

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names, terms, "", uses=line, data=DATA)

    return reading


@pytest.mark.parametrize(("line", "key", "size", "ends"), [
    (f"部品 (立体): {SOLID} >= 0.5", "surface", [49] * 3, 1),
    (f"部品 (立体、細かさ 96): {SOLID} >= 0.5", "surface", [97] * 3, 1),
    ("部品 (立体): u(cat(寸法, 点, dim=1)) = 0.5", "surface", [49] * 3, 2),
    ("部品 (立体): w(cat(寸法, x, y, z, 0 * x + 1, dim=1)) <= 0", "surface",
     [49] * 3, 1),
    (f"部品 (輪郭): {FLAT} <= 0", "outline", [257] * 2, 1),
    (f"部品 (輪郭、細かさ 100): {FLAT} <= 0", "outline", [101] * 2, 1),
    # 印が無くても, 範囲だけから決まる式と同じ決まりで形になる
    (f"部品: {SOLID} >= 0.5", "surface", [49] * 3, 1),
    ("部品: x^2 + y^2 + z^2 <= 寸法[:, :1]", "surface", [49] * 3, 1),
    (f"部品: {FLAT} = 0", "outline", [257] * 2, 1)
])
def test_each_item_becomes_a_shape(
    line: str, key: str, size: list[int], ends: int
) -> None:
    """
    1 件の値が範囲全体の点を並べた配列になり, 座標の範囲と一緒に書き出される. 1 マス
    の大きさは範囲から決まるので, 書き出さない

    Parameters
    ----------
    line: str
        使う値の行
    key: str
        形の設定の名前
    size: list[int]
        座標ごとの点の数
    ends: int
        範囲の端
    """
    reading = used(line)
    assert not reading.faults and not reading.unfit
    made = compose_config(reading)["uses"]["部品"]
    assert [*made] == ["formula", key, "written", "axes"] and made[key] is True
    assert [(axis["low"], axis["high"], axis["count"])
            for axis in made["axes"]] == [(-ends, ends, count)
                                          for count in size]
    tree = parse_formula(made["formula"], reading.models, mixed=True)
    assert Shapes(reading, DATA, OUTSIDE).tree(tree) == [None, 1, *size]

    # 何を受け取るかと, 細かくする書き方を伝える. 上限まで細かければ伝えない
    note, = reading.notes
    file = "STL" if key == "surface" else "DXF (図面)"
    assert f"{file} のファイルになります。" in note.message
    assert f" が -{ends} から {ends} の範囲を、座標ごとに {size[0] - 1} に分けて" in (
        note.message
    )
    assert ("「(" in note.message) == (size[0] != 97)
    for told in re.findall(r"「\((.*?)\)」", note.message):
        assert not used(f"部品 ({told}): {line.split(': ', 1)[1]}").faults


@pytest.mark.parametrize(("line", "told", "example"), [
    (f"部品 (立体): {SOLID}", "立体にする式には、>= か <= が必要です。",
     f"部品 (立体): {SOLID} >= 0.5"),
    (f"部品 (輪郭、細かさ 300): {FLAT}", "輪郭にする式には、",
     f"部品 (輪郭、細かさ 300): {FLAT} >= 0.5"),
    (f"部品 (立体、細かさ 200): {SOLID} >= 0.5", "細かさは 96 までです",
     f"部品 (立体、細かさ 96): {SOLID} >= 0.5"),
    (f"部品 (輪郭、細かさ 1024): {FLAT} >= 0.5", "細かさは 512 までです",
     f"部品 (輪郭、細かさ 512): {FLAT} >= 0.5"),
    (f"部品 (立体、1 マス 2.5): {SOLID} >= 0.5", "「1 マス …」を消してください。",
     f"部品 (立体): {SOLID} >= 0.5"),
    (f"寸法 (立体、細かさ 64): {SOLID} >= 0.5", "式で使っている名前と同じです",
     f"寸法の見本 (立体、細かさ 64): {SOLID} >= 0.5"),
    ("部品 (寸法 を渡す): " + SOLID + " >= 0.5",
     "「を渡す」を消すと、1 件につき 1 つずつ、立体の図と STL のファイルになります。",
     f"部品: {SOLID} >= 0.5")
])
def test_lines_without_a_shape_are_mended(
    line: str, told: str, example: str
) -> None:
    """
    形を受け取れない行には, 直した行を出す. その行なら受け取れる

    Parameters
    ----------
    line: str
        使う値の行
    told: str
        伝える文の一部
    example: str
        直した行
    """
    fault, = used(line).faults
    assert told in fault.message and fault.example == example
    mended = used(example)
    assert not mended.faults and form_words(*mended.uses.values())


@pytest.mark.parametrize(("line", "told", "mended"), [
    (f"部品 (立体): {FLAT} >= 0.5", "座標が 3 つ必要です (この式の座標は 2 つ)",
     f"部品 (輪郭): {FLAT} >= 0.5"),
    ("部品 (輪郭): v(cat(寸法, x, x, dim=1)) >= 0.5",
     "座標が 2 つ必要です (この式の座標は 1 つ)", ""),
    ("部品 (立体): m(cat(寸法, x, y, z, dim=1)) >= 0.5",
     "1 点の値が 2 個あるので、表面を決められません。",
     "部品 (立体): m(cat(寸法, x, y, z, dim=1))[:, 0] >= 0.5"),
    (f"部品 (輪郭): {SOLID} >= 0.5", "z を決まった数に替えて、",
     "部品 (輪郭): u(cat(寸法, x, y, 0 * x, dim=1)) >= 0.5"),
    ("部品 (立体): w(cat(寸法, x, y, z, t, dim=1)) >= 0.5",
     "t を決まった数に替えて、",
     "部品 (立体): w(cat(寸法, x, y, z, 0 * x + 1, dim=1)) >= 0.5")
])
def test_wrong_number_of_places_is_told(
    line: str, told: str, mended: str
) -> None:
    """
    座標の数か値の数が合わない形の行には, 書き方を伝える. そのとおりに直した行なら
    受け取れる

    Parameters
    ----------
    line: str
        使う値の行
    told: str
        伝える文の一部
    mended: str
        伝えたとおりに直した行 (1 行だけでは直らなければ空)
    """
    fault, = used(line).faults
    assert told in fault.message
    if "決まった数に" in told:
        assert f"「{mended.split(': ', 1)[1]}」のように" in fault.message
    if mended:
        assert not used(mended).faults


def test_fixed_places_keep_their_axes() -> None:
    """
    範囲だけから決まる形でも, 横に並べた座標を決まった数に替えた書き方は, そのまま使
    える
    """
    names = "x, y: -1..1\nz: -2..-1\nf: モデル 3 -> 1"
    terms = "式: mean((f(cat(x, y, z, dim=1)) - x - z)^2)"
    fault, = used("形 (輪郭): f(cat(x, y, z, dim=1)) <= 0", names, terms).faults
    formula, = re.findall("替えて、「(.*?)」のように", fault.message)
    assert formula == "f(cat(x, y, 0 * x - 1.5, dim=1)) <= 0"
    assert not used(f"形 (輪郭): {formula}", names, terms).faults


@pytest.mark.parametrize(("formula", "mark"), [
    (f"{FLAT} >= 0.5", "輪郭"), ("u(cat(寸法, x, y, y * t, dim=1)) >= 0.5", ""),
    (FLAT, ""), ("m(cat(寸法, x, y, z, dim=1)) >= 0.5", "")
])
def test_way_to_a_shape_is_told(formula: str, mark: str) -> None:
    """
    条件を満たす所の図になる行には, 形で受け取る書き方を伝える. 時刻を軸にした図と,
    比べない式と, 1 点に値がいくつもある式には伝えない

    Parameters
    ----------
    formula: str
        使う値の式
    mark: str
        伝える印 (伝えなければ空)
    """
    reading = used(f"部品: {formula}")
    note, = reading.notes
    assert not reading.faults and "axes" in (
        compose_config(reading)["uses"]["部品"]
    )
    assert ("ファイルで受け取れます。" in note.message) == bool(mark)
    if mark:
        assert f"名前の後に「({mark})」と書くと" in note.message
        assert not used(f"部品 ({mark}): {formula}").faults


def test_undecided_side_is_told() -> None:
    """
    表面の点だけから学ぶと, どちら側が中かが決まらないことは, 1 件ごとの形でも伝える
    """
    names = "x, y, z: -1..1\nu: モデル 5 -> 1"
    terms = "表面: mean(u(cat(寸法, 所, dim=1))^2) + 0 * mean(中)"
    line = f"部品 (立体): {SOLID} <= 0"
    fault, = used(line, names, terms).faults
    assert "学習しても、どちら側が中かが決まりません。" in fault.message
    terms += "\n外側: mean((u(cat(寸法, 中, 中, 中, dim=1)) - 1)^2)"
    assert not used(line, names, terms).faults


def test_words_of_a_shape_are_kept() -> None:
    """
    直した行を作るときに, 形の決まりを書いたとおりに残す
    """
    for words in ("立体", "輪郭、細かさ 64", "立体、1 マス 2.5", "輪郭、1 マス 1 x 0.5"):
        reading = used(f"部品 ({words}): 寸法 >= 0.5")
        assert form_words(reading.uses["部品"]) == words
    assert form_words({"formula": "寸法"}) == ""


def test_each_item_is_left_as_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    件ごとに寸法の違うだ円の立体と断面が, 学習の後に, 範囲のとおりの座標の STL と
    DXF のファイルになる

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        課題を足すもの
    """
    for module in TRAINING:
        pytest.importorskip(module)
    draw = np.random.default_rng(0)
    half, place = draw.uniform(0.3, 0.9, (60, 2)), draw.uniform(-1, 1, (60, 2))
    inside = ((place / half) ** 2).sum(axis=1) < 1
    np.savetxt(tmp_path / "parts.csv", np.column_stack([half, place, inside]),
               "%.4f", ",", header="wide,deep,px,py,inside", comments="")
    monkeypatch.setitem(FORMULAS, "parts", (
        "x, y: -1..1\nz: 0..2\nu: モデル 4 -> 1",
        "差: mse(u(cat(wide, deep, px, py, dim=1)), inside)", "",
        "部品 (立体): (x / wide)^2 + (y / deep)^2 + (2 * z - 2)^2 <= 1\n"
        "断面 (輪郭): (x / wide)^2 + (y / deep)^2 <= 1"
    ))
    problem = composed("parts", tmp_path / "parts.csv", tmp_path / "copies")
    project = tmp_path / "project"
    make_project(problem, project)
    text = (project / "README.md").read_text(encoding="utf-8")
    assert "名前の後の「細かさ」を書き直して" in text
    assert "`surface` に軸 1 つを分ける数" not in text
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=1"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    for item in (1, 2):
        volume, corners = read_stl(
            run / "samples" / f"use_1_{item}_stl" / "final.stl"
        )
        corners = corners.reshape(-1, 3)
        wide, deep, tall = corners.max(axis=0)
        assert np.abs(half - [wide, deep]).sum(axis=1).min() < 0.02
        assert corners.min(axis=0) == pytest.approx([-wide, -deep, 0.5],
                                                    abs=0.01)
        assert tall == pytest.approx(1.5, abs=0.01)
        assert volume == pytest.approx(
            4 / 3 * np.pi * wide * deep * 0.5, rel=0.03
        )
        points, = read_dxf(
            run / "samples" / f"use_2_{item}_dxf" / "final.dxf"
        )
        assert points.max(axis=0) == pytest.approx([wide, deep], abs=0.02)
        assert points.min(axis=0) == pytest.approx([-wide, -deep], abs=0.02)
