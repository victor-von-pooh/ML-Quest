"""
役割「式で組み立てる」で, 高さを並べた配列 (地形の表や断面の並びなど) を, 立体か輪
郭で受け取ろうとした行に伝える文を確認するテスト
"""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from composed import FORMULAS, composed, read_stl
from ml_quest import answer, make_project
from ml_quest.compose import read_compose
from ml_quest.compose_guide import own_samples
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_uses import use_samples
from ml_quest.questions import PART

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose.voxels", "ml_modelcontrol")

# 高さの表を求める課題, 断面の高さの並びを求める課題, 画像を出すモデルの課題, 数か
# ら断面と面を出すモデルの課題の, 式で使うもの, 小さくするもの, データの形
TASKS = {
    "ground": ("高さ: 求める 24 x 32, 0..15", "差: mean((高さ - 3)^2)", None),
    "beam": ("高さ: 求める 40, 0..9", "差: mean((高さ - 3)^2)", None),
    "relief": ("G: モデル image -> image と同じ", "差: mse(G(image), image)",
               {"image": [1, 32, 32]}),
    "profile": ("f: モデル a, b -> 40\n高さ = f(a, b)", "差: mean((高さ - a)^2)",
                {"a": [1], "b": [1]}),
    "panel": ("f: モデル a, b -> 1 x 24 x 24\n高さ = 9 * sigmoid(f(a, b)[:, 0])",
              "差: mean((高さ - reshape(a, -1, 1, 1))^2)", {"a": [1], "b": [1]})
}

# 高さの表と断面を, 0 から詰めた形にする行の, 括弧の後
GROUND = "reshape(高さ, 24, 32, 1) >= reshape(arange(16) + 0.5, 1, 1, 16)"
BEAM = "reshape(高さ, 1, 40) >= reshape(9.5 - arange(10), 10, 1)"


def read(name: str, uses: str, rows: str = "") -> Reading:
    """
    課題の行と, 学習の後に使う値の行を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (TASKS の鍵)
    uses: str
        学習の後に使う値の行
    rows: str = ""
        「式で使うもの」に足す行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    names, terms, data = TASKS[name]
    reading = read_compose(f"{names}\n{rows}", terms, data=data, uses=uses)

    return reading


def told(name: str, uses: str, rows: str = "") -> Fault:
    """
    直す所が 1 つだけの行の, その直す所を返す関数

    Parameters
    ----------
    name: str
        課題の名前 (TASKS の鍵)
    uses: str
        学習の後に使う値の行
    rows: str = ""
        「式で使うもの」に足す行

    Returns
    ----------
    fault: Fault
        直す所
    """
    fault, = read(name, uses, rows).faults

    return fault


@pytest.mark.parametrize(("name", "line", "row"), [
    # 座標と比べた式. 左右を入れ替えても, 引き算で書いても, 表面だけを書いても同じ
    ("ground", "形 (立体): z <= 高さ", f"形 (立体): {GROUND}"),
    ("ground", "形 (立体): 高さ >= z", f"形 (立体): {GROUND}"),
    ("ground", "形 (立体): z - 高さ <= 0", f"形 (立体): {GROUND}"),
    ("ground", "形 (立体): 0 <= 高さ - z", f"形 (立体): {GROUND}"),
    ("ground", "形 (立体、細かさ 64): z = 高さ", f"形 (立体): {GROUND}"),
    ("beam", "形 (輪郭): y <= 高さ", f"形 (輪郭): {BEAM}"),
    # 高さより上の側
    ("ground", "型 (立体): z >= 高さ", f"型 (立体): {GROUND}".replace(">", "<")),
    ("beam", "型 (図面): y - 高さ >= 0",
     f"型 (輪郭): {BEAM}".replace(">", "<")),
    # 高さだけを書いた式と, いつも成り立つ数と比べた式
    ("ground", "形 (立体): 高さ", f"形 (立体): {GROUND}"),
    ("ground", "形 (立体): 高さ >= 0", f"形 (立体): {GROUND}"),
    ("beam", "形 (輪郭): 0 <= 高さ", f"形 (輪郭): {BEAM}"),
    # 1 マスの大きさを書いた式. 1 つだけ書いた数は, 表の間隔とみなす
    ("ground", "形 (立体、1 マス 2.5): z <= 高さ",
     f"形 (立体、1 マス 2.5 x 2.5 x 1): {GROUND}"),
    ("ground", "形 (立体、1 マス 2 x 3 x 5): 高さ",
     "形 (立体、1 マス 2 x 3 x 5): reshape(高さ, 24, 32, 1) >= reshape(5 * aran"
     "ge(4) + 2.5, 1, 1, 4)"),
    ("beam", "形 (輪郭、1 マス 4): 高さ", f"形 (輪郭、1 マス 4 x 1): {BEAM}"),
    # モデルが 1 件ごとに出す高さ. 先頭の軸に件を並べる
    ("relief", "形 (立体): G(image)",
     "形 (立体、1 マス 1 x 1 x 0.05): reshape(G(image), -1, 32, 32, 1) >= resha"
     "pe(0.05 * arange(21) + 0.025, 1, 1, 1, 21)"),
    ("profile", "形 (輪郭): y <= 高さ",
     "形 (輪郭、1 マス 1 x 1): reshape(高さ, -1, 1, 40) >= reshape(10.5 - arange"
     "(11), 1, 11, 1)"),
    ("profile", "形 (輪郭): f(a, b)",
     "形 (輪郭、1 マス 1 x 1): reshape(f(a, b), -1, 1, 40) >= reshape(10.5 - ara"
     "nge(11), 1, 11, 1)"),
    ("panel", "形 (立体): z <= 高さ",
     "形 (立体、1 マス 1 x 1 x 1): reshape(高さ, -1, 24, 24, 1) >= reshape(arang"
     "e(10) + 0.5, 1, 1, 1, 10)")
])
def test_heights_are_stacked_on_a_new_axis(
    name: str, line: str, row: str
) -> None:
    """
    高さの配列を立体か輪郭にしようとした行では, 高さの目盛りを並べて比べる行を伝
    え, 写すと直す所も確認も残らない. 座標に範囲を決めてあっても同じ

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    row: str
        伝える行
    """
    fault = told(name, line)
    assert fault.example == row
    assert "高さの目盛りを" in fault.message
    copied = read(name, row)
    assert copied.faults == copied.notes == []
    if name not in ("profile", "panel"):
        assert told(name, line, "x, y, z: 0..15").example == row


@pytest.mark.parametrize(("rows", "row"), [
    # 負の高さがあれば, 一番低い所にも厚さが残るように下から始める
    ("高: 求める 20 x 20, -2..2",
     "1 マス 1 x 1 x 0.2): reshape(高, 20, 20, 1) >= reshape(0.2 * arange(22) - "
     "2.1, 1, 1, 22)"),
    # 高い所だけの範囲では, 0 からの長い柱にしない
    ("高: 求める 20 x 20, 100..120",
     "reshape(高, 20, 20, 1) >= reshape(arange(22) + 99.5, 1, 1, 22)"),
    ("高: 求める 20 x 20, 0..0.02",
     "1 マス 1 x 1 x 0.001): reshape(高, 20, 20, 1) >= reshape(0.001 * arange(21)"
     " + 0.0005, 1, 1, 21)"),
    ("高: 求める 20 x 20, 0..1000",
     "1 マス 1 x 1 x 50): reshape(高, 20, 20, 1) >= reshape(50 * arange(21) + 25"
     ", 1, 1, 21)"),
    # 範囲を書いた値から計算する高さ
    ("動: 求める 20 x 20, -3..3\n高 = 2 * (6 + 動) - 1", "arange(18) + 0.5"),
    ("動: 求める 20 x 20\n高 = 1 + 8 * sigmoid(動)", "arange(10) + 0.5"),
    ("動: 求める 20 x 20, -3..2\n高 = 9 - 動^2", "arange(10) + 0.5"),
    ("動: 求める 20 x 20, -3..20\n高 = relu(動) / 2", "arange(11) + 0.5"),
    ("動: 求める 400, 0..12\n高 = reshape(動, 20, 20)", "arange(13) + 0.5"),
    ("動: 求める 3 x 20 x 20, 0..12\n高 = 動[1]", "arange(13) + 0.5")
])
def test_ticks_cover_the_range(rows: str, row: str) -> None:
    """
    目盛りは高さの範囲の全体に並べ, 範囲が分かるときは, 分からないとは言わない

    Parameters
    ----------
    rows: str
        「式で使うもの」
    row: str
        伝える行の一部
    """
    terms = "差: mean((高 - 3)^2)"
    fault, = read_compose(rows, terms, uses="形 (立体): z <= 高").faults
    assert row in fault.example and "分からない" not in fault.message
    copied = read_compose(rows, terms, uses=fault.example)
    assert copied.faults == copied.notes == []


def test_unknown_range_is_told() -> None:
    """
    高さの範囲が分からなければ, 例の範囲を伝える. 比べた座標に範囲を書いてあれば,
    その範囲にする
    """
    given = "高: 求める 20 x 20", "差: mean((高 - 3)^2)"
    line = "形 (立体): z <= 高"
    fault, = read_compose(*given, uses=line).faults
    assert "0 から 10 とした例です。" in fault.message
    assert fault.example.endswith("reshape(arange(11) + 0.5, 1, 1, 11)")
    assert "0 から 1 とした例です。" in told("relief", "形 (立体): G(image)"
                                             ).message
    fault, = read_compose(f"{given[0]}\nz: 0..20", given[1], uses=line).faults
    assert "分からない" not in fault.message
    assert fault.example.endswith("reshape(arange(21) + 0.5, 1, 1, 21)")


@pytest.mark.parametrize(("line", "flat"), [
    ("形 (立体): 高さ >= 4", "形 (輪郭): 高さ >= 4"),
    ("形 (立体、1 マス 2.5): 4 <= 高さ", "形 (輪郭、1 マス 2.5): 高さ >= 4"),
    ("形 (立体、1 マス 2 x 3 x 5): 高さ <= 4",
     "形 (輪郭、1 マス 3 x 2): 高さ <= 4")
])
def test_level_inside_the_range_is_told_both_ways(
    line: str, flat: str
) -> None:
    """
    範囲の中の数と比べた表は, 平面の形のつもりのこともあるので, 輪郭の行と立体の行
    の両方を伝える. どちらも写せる

    Parameters
    ----------
    line: str
        学習の後に使う値の行
    flat: str
        伝える, 輪郭の行
    """
    fault = told("ground", line)
    assert f"平面の形なら「{flat}」のように書きます。" in fault.message
    assert fault.example == ""
    row = fault.message.split("高さとみなすなら「")[1].split("」")[0]
    for copied in (read("ground", flat), read("ground", row)):
        assert copied.faults == copied.notes == []


@pytest.mark.parametrize(("rows", "line", "row", "other"), [
    ("高: 求める 14 x 11, 0..9", "形 (立体): 高",
     "形 (立体): reshape(高, 14, 11, 1) >= reshape(arange(10) + 0.5, 1, 1, 10)",
     "ほかの表なら、座標が 3 つの式か、3 つの軸を持つ配列の式に"),
    ("高: 求める 4 x 20, 0..9", "形 (立体): 0 <= 高",
     "形 (立体): reshape(高, 4, 20, 1) >= reshape(arange(10) + 0.5, 1, 1, 10)",
     "ほかの表なら、座標が 3 つの式か、3 つの軸を持つ配列の式に"),
    ("高: 求める 12, 0..9", "形 (輪郭): 高",
     "形 (輪郭): reshape(高, 1, 12) >= reshape(9.5 - arange(10), 10, 1)",
     "ほかの値なら、座標が 2 つの式か、2 つの軸を持つ配列の式に"),
    ("高: 求める 8 x 8, 0..1", "形 (立体): 高 >= 0.5",
     "形 (立体、1 マス 1 x 1 x 0.05): reshape(高, 8, 8, 1) >= reshape(0.05 * a"
     "range(21) + 0.025, 1, 1, 21)", "平面の形なら「形 (輪郭): 高 >= 0.5」")
])
def test_short_arrays_are_told_with_care(
    rows: str, line: str, row: str, other: str
) -> None:
    """
    短い軸のある配列は, 点の座標や予定の表のこともあるので, 高さとは言い切らず, ほか
    の書き方も伝える

    Parameters
    ----------
    rows: str
        「式で使うもの」
    line: str
        学習の後に使う値の行
    row: str
        伝える行
    other: str
        高さでないときの書き方の文
    """
    terms = "差: mean((高 - 0.3)^2)"
    fault, = read_compose(rows, terms, uses=line).faults
    assert f"なら「{row}」のように書きます。" in fault.message
    assert other in fault.message and fault.example == ""
    copied = read_compose(rows, terms, uses=row)
    assert copied.faults == copied.notes == []


@pytest.mark.parametrize(("rows", "line"), [
    # 点の座標を並べた表
    ("p: 求める 20 x 3, 0..5", "形 (立体): p >= 0"),
    ("p: 求める 8 x 2, 0..5", "形 (立体): p"),
    ("p: 求める 3, 0..5", "形 (輪郭): p"),
    # 縦と横の表の 1 行と, 3 つの軸を持つ配列
    ("p: 求める 20 x 20, 0..5", "形 (輪郭): p[0] >= 2"),
    ("p: 求める 9 x 20 x 20, 0..5", "形 (立体): z * p >= 2"),
    # 点ごとに値がいくつもある, 座標の式
    ("x, y: 0..5\np: モデル x, y -> 20", "形 (輪郭): p >= 0"),
    # 座標に掛けた表は, 高さではない
    ("p: 求める 20 x 20, 0..1", "形 (立体): p * z >= 0.5"),
    # 立体でも輪郭でもない行
    ("p: 求める 20 x 20, 0..5", "形: z <= p")
])
def test_other_arrays_are_not_heights(rows: str, line: str) -> None:
    """
    高さではない配列の行には, 高さの目盛りの行を勧めない

    Parameters
    ----------
    rows: str
        「式で使うもの」
    line: str
        学習の後に使う値の行
    """
    reading = read_compose(rows, "差: mean((p - 1)^2)", uses=line)
    assert reading.faults
    assert not any("目盛り" in fault.sentence for fault in reading.faults)


@pytest.mark.parametrize(("rows", "count"), [
    ("高さ: 求める 24 x 24, 0..15", 1), ("高さ: 求める 24 x 24", 0),
    ("高さ: 求める 24 x 24, -1..1, 複素数", 0), ("高さ: 求める 8 x 8, 0..15", 0),
    ("高さ: 求める 24 x 24, 0..15, 整数", 0)
])
def test_height_tables_are_offered_as_solids(rows: str, count: int) -> None:
    """
    範囲を書いた縦と横の表を求める課題では, 立体で受け取る候補を出し, そのまま写せ
    る

    Parameters
    ----------
    rows: str
        「式で使うもの」
    count: int
        高さの候補の数
    """
    terms = "差: mean(abs(高さ - 1)^2)"
    found = [item["write"] for item in use_samples(read_compose(rows, terms))
             if "目盛り" in item["means"]]
    assert len(found) == count
    for line in found:
        copied = read_compose(rows, terms, uses=line)
        assert copied.faults == copied.notes == []


def test_told_rows_become_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    候補の行と, 画面で伝える行を写して学習すると, 立体の体積が, 求めた高さの合計と合
    う

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        課題を足すもの

    Returns
    ----------
    None
    """
    for module in TRAINING:
        pytest.importorskip(module)
    names, terms = (
        "山 = 8 + 5 * sin(reshape(arange(24), 24, 1) / 4) + "
        "2 * cos(reshape(arange(32), 1, 32) / 5)\n"
        "高さ: 求める 24 x 32, 0..15"
    ), "差: mean((高さ - 山)^2)"
    monkeypatch.setitem(FORMULAS, "hill", (names, terms, ""))
    problem = composed("hill")
    line = own_samples(problem)[0]["write"]
    assert line == f"形 (立体): {GROUND}"
    fault, = read_compose(names, terms, uses="型 (立体): z >= 高さ").faults
    problem = answer(problem, f"{PART}.compose.uses",
                     f"{line}\n{fault.example}")
    project = tmp_path / "project"
    make_project(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    heights = np.array(json.loads(
        (run / "solution.json").read_text(encoding="utf-8")
    )["高さ"])
    volumes = []
    for index in (1, 2):
        volume, corners = read_stl(
            run / "samples" / f"use_{index}_stl" / "final.stl"
        )
        volumes.append(volume)
        assert np.ptp(corners, axis=(0, 1))[:2] == pytest.approx([24, 32])
    below, above = volumes
    assert below == pytest.approx(heights.sum(), rel=0.01)
    assert above == pytest.approx(24 * 32 * 16 - heights.sum(), rel=0.01)
