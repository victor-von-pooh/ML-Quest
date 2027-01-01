"""
役割「式で組み立てる」で, 平面の形の式と縦と横の配列を, 学習の後に輪郭の図と DXF
(図面) のファイルで受け取るテスト
"""

from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import yaml

from composed import FORMULAS, composed, read_dxf
from ml_quest import answer, make_project
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_guide import own_samples
from ml_quest.compose_lines import Reading
from ml_quest.compose_uses import use_samples
from ml_quest.questions import PART

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose.drawings", "ml_modelcontrol.shapes")

# 板の形を学ぶ課題, 場所と時刻から温度を出す課題, 梁のたわみの課題, 時刻で動く形
# の課題, 測った点から形を学ぶ課題, 物の置き方を求める課題, 担当の割合を求める課
# 題, 写真の中の部品を塗り分ける課題の, 式で使うもの, 小さくするもの, データの形
TASKS = {
    "plate": ("x, y: -1..1\nf: モデル x, y -> 1",
              "差: mean((f - (sqrt(x^2 + y^2) - 0.5))^2)", None),
    "heat": ("x, t: 0..1\nu: モデル x, t -> 1",
             "熱: d(u, t) = d(u, x, x)\n始め: u(x, 0) = sin(pi * x)", None),
    "beam": ("x: 0..1\nu: モデル x -> 1", "差: mean((u - x)^2)", None),
    "flow": ("x, y: -1..1\nt: 0..1\nf: モデル x, y, t -> 1",
             "差: mean((f - (sqrt(x^2 + y^2) - t))^2)", None),
    "scan": ("f: モデル 横, 縦 -> 1", "差: mean((f(横, 縦) - 距離)^2)",
             {"横": [1], "縦": [1], "距離": [1]}),
    "table": ("p: 求める 32 x 24, 0..1", "差: mean((p - 0.5)^2)", None),
    "jobs": ("p: 求める 12 x 24, 0..1", "差: mean((p - 0.5)^2)", None),
    "parts": ("G: モデル 1 x 32 x 32 -> 1 x 32 x 32\n予測 = sigmoid(G(写真))",
              "差: mse(予測, 塗り)", {"写真": [1, 32, 32], "塗り": [1, 32, 32]})
}


def read(name: str, uses: str = "") -> Reading:
    """
    課題の行と, 学習の後に使う値の行を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (TASKS の鍵)
    uses: str = ""
        学習の後に使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    names, terms, data = TASKS[name]
    reading = read_compose(names, terms, data=data, uses=uses or None)

    return reading


@pytest.mark.parametrize(("name", "line", "found"), [
    # 決まった数と等しい所は, 印が無くても線にする
    ("plate", "縁: f(x, y) = 0", {"outline": True}),
    ("scan", "縁: f(横, 縦) = 0", {"outline": True}),
    ("plate", "形 (輪郭): f <= 0", {"outline": True}),
    ("plate", "形 (図面): f <= 0", {"outline": True}),
    ("plate", "形 (輪郭、細かさ 1024): f <= 0", {"outline": 1024}),
    ("scan", "形 (輪郭): f(横, 縦) <= 0", {"outline": True}),
    # 時刻を決めれば, 残りの 2 つの座標の形
    ("flow", "形 (輪郭): f(x, y, 0.5) <= 0", {"outline": True}),
    ("flow", "縁: at(f, t=0.5) = 0", {"outline": True}),
    # 時刻を縦の軸にするのは, 印を書いたときだけ
    ("heat", "境目 (輪郭): u = 0.5", {"outline": True}),
    ("table", "形 (輪郭): p >= 0.5", {"outline": True, "cell": 1}),
    ("table", "形 (輪郭、1 マス 2.5): p >= 0.5",
     {"outline": True, "cell": 2.5}),
    ("table", "形 (図面, 1 マス 1 x 2.5 mm): p >= 0.5",
     {"outline": True, "cell": [1, 2.5]}),
    ("parts", "部品 (輪郭): 予測 >= 0.5", {"outline": True, "cell": 1}),
    ("parts", "部品 (輪郭): 予測[:, 0] >= 0.5", {"outline": True, "cell": 1})
])
def test_outline_is_read(name: str, line: str, found: dict) -> None:
    """
    平面の形の式と配列を, 輪郭として ML-Found に渡す

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    found: dict
        式に添える項目

    Returns
    ----------
    None
    """
    reading = read(name, line)
    assert [fault.sentence for fault in reading.faults] == []
    # 横と縦のような名前では, どれがファイルの x と y になるかだけを伝える
    assert all(note.message.startswith("ファイルの x、y は、")
               for note in reading.notes)
    (_, item), = compose_config(reading)["uses"].items()
    assert {key: item[key] for key in item if key != "formula"} == found


@pytest.mark.parametrize(("name", "line", "asked"), [
    ("plate", "形: f <= 0", True), ("table", "形: p >= 0.5", True),
    ("parts", "部品: 予測 >= 0.5", True),
    # 比べない式, 並べて見る式, 形ではない小さい表, 時刻が軸の図には伝えない
    ("plate", "距離: f", False), ("table", "密度: p", False),
    ("parts", "部品 (写真 と並べる): 予測 >= 0.5", False),
    ("jobs", "担当: p >= 0.5", False), ("heat", "暖かい所: u >= 0.5", False),
    ("scan", "判定: f(横, 縦) <= 0", False)
])
def test_unmarked_formula_stays_a_picture(
    name: str, line: str, asked: bool
) -> None:
    """
    印の無い <= と >= は, 今までどおりの図か表にし, 輪郭で受け取る書き方を伝える

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    asked: bool
        書き方を伝えるか

    Returns
    ----------
    None
    """
    reading = read(name, line)
    assert [fault.sentence for fault in reading.faults] == []
    (_, item), = reading.uses.items()
    assert not {"outline", "surface", "cell"} & item.keys()
    told = [note.message for note in reading.notes]
    assert len(told) == asked
    assert all("DXF (図面) のファイル" in text and "「(輪郭)」と書いて" in text
               for text in told)


@pytest.mark.parametrize(("name", "line", "told"), [
    ("plate", "形 (輪郭): f",
     "線だけなら「線: f(x, y) = 0」、中を塗った形なら「形 (輪郭): f(x, y) <= 0」"
     "のように書いてください。"),
    ("plate", "形 (輪郭、細かさ 4096): f <= 0",
     "8 から 2048 の整数で書いてください (書かなければ 512)。"),
    ("plate", "形 (輪郭、立体): f <= 0",
     "「立体」と「輪郭」は、どちらか 1 つだけを書いてください。"),
    ("plate", "形 (輪郭、1 マス 2): f <= 0",
     "大きさは、座標の範囲で決まるので、「1 マス …」を消してください。"),
    ("plate", "形 (輪郭): cat(x, y, dim=1) <= 0", "1 点の値が 2 個あるので"),
    ("plate", "形 (立体): f <= 0",
     "座標が 3 つ必要です (この式の座標は 2 つ)。「式で使うもの」に「x, y, z: -1"
     "..1」のような行を書いて、その名前で式を書いてください。平面の形なら、名前の"
     "後に「(輪郭)」か「(輪郭、細かさ 1024)」のように書くと、輪郭の図と DXF (図面"
     ") のファイルで受け取れます。"),
    # 印を書かなければ立体とみなすので, 輪郭の書き方も伝える
    ("plate", "形 (細かさ 1024): f <= 0", "平面の形なら、名前の後に「(輪郭)」か"),
    ("table", "形 (1 マス 2.5): p >= 0.5",
     "平面の形なら「形 (輪郭、1 マス 2.5): p >= 0.5」のように書きます。"),
    ("beam", "所: u = 0.5",
     "= で等しい所を受け取れるのは、座標が 2 つか 3 つの式です (この式の座標は 1 "
     "つ)。「u <= 0.5」と書くと"),
    ("beam", "所 (輪郭): u <= 0.5",
     "座標が 2 つ必要です (この式の座標は 1 つ)。「式で使うもの」に「x, y: -1.."
     "1」のような行を書いて、"),
    ("flow", "形 (輪郭): f <= 0",
     "座標が 2 つの式にします (この式の座標は 3 つ)。t を決まった数に替えて、「"
     "f(x, y, 0.5) <= 0」のように書いてください。"),
    ("table", "形 (輪郭): p",
     "物があるとみなす値の下限を決めて、「形 (輪郭): p >= 0.5」のように書いてく"
     "ださい。"),
    ("table", "形 (輪郭): p[0] >= 0.5",
     "2 つの軸を持つ配列の式が必要です (この式の座標は 0 つ、値の形は 24)。"),
    ("table", "形 (輪郭、細かさ 64): p >= 0.5",
     "「細かさ 64」を消してください。1 マスの大きさは、「形 (輪郭、1 マス 2.5)」"
     "のように書けます。"),
    ("table", "形 (輪郭、1 マス 1 x 2 x 3): p >= 0.5",
     "「1 マス 1 x 2.5」と書きます")
])
def test_wrong_outline_is_told(name: str, line: str, told: str) -> None:
    """
    輪郭にできない式は, 書き出す前に直す所を伝える

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    told: str
        文の一部

    Returns
    ----------
    None
    """
    fault, = read(name, line).faults
    assert fault.field == "uses" and told in fault.sentence


@pytest.mark.parametrize(("name", "lines"), [
    ("table", ["形 (輪郭): p >= 0.5"]), ("jobs", []), ("parts", [])
])
def test_outlines_are_suggested(name: str, lines: list[str]) -> None:
    """
    物の有る無しを 0 から 1 で求める表には, 輪郭で受け取る行を候補に足す

    Parameters
    ----------
    name: str
        課題の名前
    lines: list[str]
        輪郭の候補の行

    Returns
    ----------
    None
    """
    found = [row["write"] for row in use_samples(read(name))
             if "輪郭" in row["write"]]
    assert found == lines
    for line in lines:
        copied = read(name, line)
        assert copied.faults == copied.notes == []


def test_solved_table_becomes_a_drawing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    求めた密度の表が, 候補の行に 1 マスの大きさを足すだけで, DXF のファイルにな
    る. 読み直した線は閉じていて, 囲む面積と場所が, 目標の円と合う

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
    # 上から 10 行目, 左から 20 列目を中心にした, 半径 8 マスの円
    monkeypatch.setitem(FORMULAS, "disk", (
        "縦 = reshape(arange(32), 32, 1) - 9.5\n"
        "横 = reshape(arange(32), 1, 32) - 19.5\n"
        "密度: 求める 32 x 32, 0..1",
        "差: mean((密度 - sigmoid(8 - sqrt(縦^2 + 横^2)))^2)", ""
    ))
    problem = composed("disk")
    line = own_samples(problem)[0]["write"]
    assert line == "形 (輪郭): 密度 >= 0.5"
    problem = answer(problem, f"{PART}.compose.uses",
                     line.replace("輪郭", "輪郭、1 マス 2.5"))
    project = tmp_path / "project"
    make_project(problem, project)
    config: Any = yaml.safe_load((
        project / "configs/default/train.yaml"
    ).read_text(encoding="utf-8"))
    assert config["compose"]["uses"] == {
        "形": {"formula": "密度 >= 0.5", "outline": True, "cell": 2.5}
    }
    text = (project / "README.md").read_text(encoding="utf-8")
    assert "図面は座標の 1 を 1 mm とみなしている" in text
    assert "`cell` に書いた 1 マスの大きさで決まる" in text
    assert "`outline` に軸 1 つを分ける数" not in text

    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    assert (run / "samples" / "use_1" / "final.png").is_file()
    points, = read_dxf(run / "samples" / "use_1_dxf" / "final.dxf")
    x, y = points.T
    area = (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2
    assert area == pytest.approx(np.pi * 20 ** 2, rel=0.03)

    # 図面の縦は下からなので, 上から 10 行目の中心は 32 - 10 = 22 マスの高さ
    assert points.min(axis=0) == pytest.approx([30, 35], abs=0.8)
    assert points.max(axis=0) == pytest.approx([70, 75], abs=0.8)
