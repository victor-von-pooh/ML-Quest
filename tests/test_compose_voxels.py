"""
役割「式で組み立てる」で, 3 つの軸を持つ配列 (求めた密度の表, モデルが出す立体な
ど) を, 学習の後に立体の図と STL のファイルで受け取るテスト
"""

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import yaml

from composed import FORMULAS, composed, read_stl
from ml_quest import answer, make_project
from ml_quest.compose import read_compose
from ml_quest.compose_guide import own_samples
from ml_quest.compose_lines import Reading
from ml_quest.compose_uses import use_samples
from ml_quest.questions import PART

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose.voxels", "ml_modelcontrol")

# 物の置き方を求める課題, 雑音から立体を作る課題, 欠けた立体を直す課題, 立体を縮
# めて戻す課題, 3 つの座標と点の表から形を学ぶ課題, 画像を作る課題, 寸法の表から立
# 体と断面を作る課題の, 式で使うもの, 小さくするもの, データの形
TASKS = {
    "table": ("p: 求める 16 x 12 x 8, 0..2", "差: mean((p - 0.5)^2)", None),
    "make": ("z = normal(64, 4)\nG: モデル z -> 1 x 16 x 16 x 16, 幅 32",
             "差: mean((G(z) - 0.5)^2)", None),
    "fill": ("G: モデル 1 x 16 x 16 x 16 -> 2 x 16 x 16 x 16\n予測 = G(欠け)",
             "差: mse(予測[:, 0], 元[:, 0])",
             {"欠け": [1, 16, 16, 16], "元": [1, 16, 16, 16]}),
    "squeeze": ("E: モデル 1 x 16 x 16 x 16 -> 8\nD: モデル 8 -> 1 x 16 x 16 x 16"
                "\n戻し = D(E(元))", "差: mse(戻し, 元)",
                {"元": [1, 16, 16, 16]}),
    "scan": ("x, y, z: -1..1\nf: モデル x, y, z -> 1",
             "表面: mean(abs(f(横, 奥, 高さ)))\n外: mean(relu(1 - f))",
             {"横": [1], "奥": [1], "高さ": [1]}),
    "paint": ("G: モデル 4 -> 3 x 32 x 32\n絵 = G(normal(64, 4))",
              "差: mean((絵 - 0.5)^2)", None),
    "design": ("G: モデル 3 -> 1 x 16 x 16 x 16\nC: モデル 3 -> 1 x 32 x 32\n"
               "f: モデル 3 -> 2",
               "差: mse(G(寸法), 部品) + mse(C(寸法), 断面) + mean(f(寸法)^2)",
               {"寸法": [3], "部品": [1, 16, 16, 16], "断面": [1, 32, 32]})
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


@pytest.mark.parametrize(("name", "line", "cell"), [
    ("table", "形 (立体): p >= 0.5", 1),
    ("table", "形 (立体、1 マス 2.5): p >= 0.5", 2.5),
    ("table", "形 (1マスの大きさ: 0.5 mm): p <= 0.5", 0.5),
    ("table", "形 (立体, 1 マス 1 x 1 × 2.5): p^2 >= 0.5", [1, 1, 2.5]),
    ("make", "形 (立体): G(normal(件数, 4)) >= 0.5", 1),
    ("make", "形 (立体): G(normal(件数, 4))[:, 0] >= 0.5", 1),
    # 2 つの種類に塗り分けた番号が 1 の所
    ("fill", "形 (立体): argmax(予測, dim=1) == 1", 1),
    ("fill", "形 (立体、1 マス 2): 予測[:, 1] >= 予測[:, 0]", 2),
    ("squeeze", "元の形 (立体): 元 >= 0.5", 1),
    # 3 列の表は, 座標にもなるので, モデルの出す値の形で配列とみなす
    ("design", "形 (立体): G(寸法) >= 0.5", 1),
    ("design", "形 (立体、1 マス 0.5): G(寸法)[:, 0] >= 0.5", 0.5)
])
def test_solid_of_array_is_read(name: str, line: str, cell: Any) -> None:
    """
    印を付けた配列の式は, 1 マスの大きさを添えて立体にする

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    cell: Any
        1 マスの大きさ

    Returns
    ----------
    None
    """
    reading = read(name, line)
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.notes == []
    (title, item), = reading.uses.items()
    assert title == line.split(" (")[0]
    assert item == {"formula": line.split(": ")[-1], "surface": True,
                    "cell": cell}


def test_outline_of_rows_is_read() -> None:
    """
    寸法の 3 列の表からモデルが出す断面も, 1 マスの大きさを書かずに輪郭にできる. 1 件
    の値が画像でなければ, 今までどおり, 座標の式として直す所を伝える

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    reading = read("design", "形 (輪郭): C(寸法) >= 0.5")
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.uses == {"形": {"formula": "C(寸法) >= 0.5",
                                  "outline": True, "cell": 1}}
    fault, = read("design", "形 (輪郭): f(寸法) >= 0.5").faults
    assert "座標が 2 つ必要です" in fault.sentence


@pytest.mark.parametrize(("name", "line", "told"), [
    ("table", "形 (立体): p",
     "物があるとみなす値の下限を決めて、「形 (立体): p >= 0.5」のように書いてく"
     "ださい。"),
    ("table", "形 (立体、細かさ 64): p >= 0.5",
     "「細かさ 64」を消してください。1 マスの大きさは、「形 (立体、1 マス 2.5)」"
     "のように書けます。"),
    ("table", "形 (立体): p[0] >= 0.5",
     "p[0] (12 x 8) は軸が 2 つなので、このままでは立体にできません。平面の形なら"
     "「形 (輪郭): p[0] >= 0.5」のように書きます。"),
    ("table", "形 (立体): p[:, 0:1] >= 0.5",
     "長さが 1 の軸があるので (16 x 1 x 8)、立体にできません。"),
    ("squeeze", "形 (立体): E(元) >= 0",
     "(この式の座標は 0 つ、1 件の形は 8)"),
    ("fill", "形 (立体): 予測 >= 0.5",
     "1 件に 3 つの軸の配列が 2 個あるので (2 x 16 x 16 x 16)、立体を決められま"
     "せん。「予測[:, 0] >= 0.5」のように、1 つを選んでください。"),
    ("fill", "形 (立体): 2 * 予測 >= 1", "「(2 * 予測)[:, 0] >= 1」のように"),
    ("scan", "形 (1 マス 2): f(x, y, z) <= 0",
     "大きさは、座標の範囲で決まるので、「1 マス …」を消してください。"),
    ("table", "形 (1 マス 0): p >= 0.5", "0 より大きい数で書いてください。"),
    ("table", "形 (1 マス 2 x 3): p >= 0.5", "「1 マス 1 x 1 x 2.5」と書きます"),
    ("table", "形 (1 マス 2 cm): p >= 0.5", "単位は mm とみなします。")
])
def test_wrong_array_is_told(name: str, line: str, told: str) -> None:
    """
    立体にできない配列の式は, 書き出す前に直す所を伝える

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


@pytest.mark.parametrize(("name", "line", "asked"), [
    ("table", "形: p >= 0.5", True),
    ("make", "形: G(normal(件数, 4)) >= 0.5", True),
    ("squeeze", "形: 戻し >= 0.5", True),
    ("table", "密度: p", False), ("table", "重さ: sum(p, dim=2) >= 3", False),
    ("squeeze", "形 (元 と並べる): 戻し >= 0.5", False),
    # 色のある画像の軸は, 縦, 横, 奥行きではない
    ("paint", "明るい所: G(normal(件数, 4)) >= 0.5", False)
])
def test_array_without_mark_stays_a_file(
    name: str, line: str, asked: bool
) -> None:
    """
    印の無い配列の式は, 今までどおりファイルにし, 立体で受け取る書き方を伝える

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
    (title, item), = reading.uses.items()
    assert not {"surface", "cell"} & item.keys()
    told = [note.message for note in reading.notes]
    assert len(told) == asked
    assert all(f"「{title} (立体)」のように、" in message for message in told)


@pytest.mark.parametrize(("name", "lines"), [
    # しきい値は, 範囲の真ん中
    ("table", ["形 (立体): p >= 1"]),
    ("make", ["形 (立体): G(normal(件数, 4)) >= 0.5"]),
    ("squeeze", ["形 (立体): D(E(元)) >= 0.5"]),
    ("fill", []), ("scan", []), ("paint", [])
])
def test_solids_are_suggested(name: str, lines: list[str]) -> None:
    """
    3 つの軸を持つ表とモデルの出力には, 立体で受け取る行を候補に足す

    Parameters
    ----------
    name: str
        課題の名前
    lines: list[str]
        立体の候補の行

    Returns
    ----------
    None
    """
    found = [row["write"] for row in use_samples(read(name))
             if "立体" in row["write"]]
    assert found == lines
    for line in lines:
        copied = read(name, line)
        assert copied.faults == copied.notes == []


def test_solved_table_becomes_a_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    求めた密度の表が, 候補の行に 1 マスの大きさを足すだけで, STL のファイルにな
    る. 読み直した形の体積と大きさが, 目標の球と合う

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
    monkeypatch.setitem(FORMULAS, "ball", (
        "i = arange(16) - 7.5\n"
        "遠さ = reshape(i, 16, 1, 1)^2 + reshape(i, 1, 16, 1)^2 + "
        "reshape(i, 1, 1, 16)^2\n"
        "密度: 求める 16 x 16 x 16, 0..1",
        "差: mean((密度 - sigmoid(6 - sqrt(遠さ)))^2)", ""
    ))
    problem = composed("ball")
    line = own_samples(problem)[0]["write"]
    assert line == "形 (立体): 密度 >= 0.5"
    problem = answer(problem, f"{PART}.compose.uses",
                     line.replace("立体", "立体、1 マス 2.5"))
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((
        project / "configs/default/train.yaml"
    ).read_text(encoding="utf-8"))
    assert config["compose"]["uses"] == {
        "形": {"formula": "密度 >= 0.5", "surface": True, "cell": 2.5}
    }
    text = (project / "README.md").read_text(encoding="utf-8")
    assert "`cell` に書いた 1 マスの大きさで決まる" in text
    assert "`surface` に軸 1 つを分ける数" not in text

    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    assert (run / "samples" / "use_1" / "final.png").is_file()
    volume, corners = read_stl(run / "samples" / "use_1_stl" / "final.stl")
    assert volume == pytest.approx(4 / 3 * np.pi * 15 ** 3, rel=0.05)
    assert corners.min(axis=(0, 1)) == pytest.approx([5] * 3, abs=0.5)
    assert corners.max(axis=(0, 1)) == pytest.approx([35] * 3, abs=0.5)
    told = json.dumps(json.loads(
        (run / "samples" / "index.json").read_text(encoding="utf-8")
    ), ensure_ascii=False)
    assert "1 マスの大きさは 2.5 なので、x が 0 から 40" in told
