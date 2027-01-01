# データと範囲の座標の両方を使う値で, 点の数だけ並べた値に名前を付けて, 1 度だけ書く
# ことを確かめるテスト. 直方体をいくつも合わせた部品も, 1 つの式に書けるようにする
import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from composed import FORMULAS, composed, read_dxf
from ml_quest import make_project, questions
from ml_quest.compose import Reading, compose_config, read_compose
from ml_quest.compose_skeleton import SPREAD_NOTE
from ml_quest.compose_spread_names import SPREAD, is_short
from ml_quest.formula_syntax import parse_formula
from ml_quest.questions import PART
from shared import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_eda", "ml_found.compose.voxels",
            "ml_modelcontrol.shapes")

# 寸法と点の座標から, 点が部品の中かを答える課題
NAMES = "x, y, z: -1..1\nu: モデル 5 -> 1\nv: モデル 4 -> 1\n"
TERMS = ("立体の差: mse(u(cat(寸法, 所, dim=1)), 中)\n"
         "平面の差: mse(v(cat(寸法, 所[:, :2], dim=1)), 中)")
DATA = {"寸法": [2], "所": [3], "中": [1]}


def used(
    line: str, names: str = "", data: dict = DATA
) -> Reading:
    """
    学習の後に使う値の行を書いた課題を読む関数

    Parameters
    ----------
    line: str
        使う値の行
    names: str = ""
        「式で使うもの」に足す行
    data: dict = DATA
        データの名前から, 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(NAMES + names, TERMS, "", uses=line, data=data)

    return reading


def box(index: int, places: str = "xyz") -> str:
    """
    寸法で大きさの決まる, 直方体か長方形の式を作る関数

    Parameters
    ----------
    index: int
        番号 (真ん中の場所が違う)
    places: str = "xyz"
        座標の名前

    Returns
    ----------
    text: str
        例: max(abs(x - 0.1) - 寸法[:, :1], abs(y - 0.1) - 寸法[:, 1:])
    """
    text = ", ".join(f"abs({place} - {index / 10}) - 寸法[:, {side}]"
                     for place, side in zip(places, (":1", "1:", ":1")))

    return f"max({text})"


def written_out(reading: Reading, text: str) -> str:
    """
    並べた値の名前を, その式に戻した式を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        式

    Returns
    ----------
    text: str
        名前を使わずに書いた式
    """
    class Back(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            """
            名前 1 つを, その式に戻す関数

            Parameters
            ----------
            node: ast.Name
                名前

            Returns
            ----------
            made: ast.expr
                式 (並べた値の名前でなければ同じもの)
            """
            if node.id not in reading.spread:
                return node

            return self.visit(parse_formula(
                reading.values[node.id], reading.models, mixed=True
            ))

    tree = Back().visit(parse_formula(text, reading.models, mixed=True))

    return ast.unparse(tree)


@pytest.mark.parametrize(("line", "count"), [
    ("部品 (立体): min({}) <= 0", 12), ("図 (輪郭): min({}) <= 0", 12),
    ("図: min({})", 12)
])
def test_many_boxes_fit_in_one_line(line: str, count: int) -> None:
    """
    直方体をいくつも合わせた式も, 書いた式とほぼ同じ長さで書き出す
    """
    places = "xyz" if "立体" in line else "xy"
    text = line.format(", ".join(box(n, places) for n in range(count)))
    reading = used(text)
    assert not reading.faults
    use, = compose_config(reading)["uses"].values()
    assert len(use["formula"]) < 2 * len(text)

    # 並べる式は, 座標と寸法の列ごとに 1 つだけ
    texts = [reading.values[name] for name in reading.spread]
    assert sum("linspace" in text for text in texts) == len(places)
    assert sum("寸法" in text and "linspace" not in text for text in texts) == 2


def test_names_say_what_is_spread() -> None:
    """
    並べた値の名前は, 使う人の書いた名前から付ける. 途中の量も, 名前のまま残す
    """
    reading = used("部品 (立体): min(箱, 半分) <= 0",
                   f"箱 = {box(0)}\n幅 = 寸法[:, :1]\n半分 = x - 幅 / 2")
    assert not reading.faults
    assert {*reading.spread} == {
        "並べた_x", "並べた_y", "並べた_z", "並べた_箱", "並べた_半分", "並べた_1",
        "並べた_2", "並べた_3"
    }
    assert "min(並べた_箱, 並べた_半分)" in reading.uses["部品"]["formula"]
    assert "寸法[:, :1]" in reading.values["並べた_1"]


@pytest.mark.parametrize("given", ["data", "names"])
def test_names_do_not_meet_written_names(given: str) -> None:
    """
    使う人が同じ名前を付けていれば, 別の名前にする
    """
    data = {**DATA, **({"並べた_x": [1]} if given == "data" else {})}
    reading = used(
        "図: v(cat(寸法, x, y, dim=1)) + 並べた_x",
        "" if given == "data" else "並べた_x = 寸法[:, :1] * 2", data
    )
    assert not reading.faults
    assert "linspace" not in reading.values.get("並べた_x", "")
    assert "linspace" in reading.values["並べた_x_2"]


def test_values_with_other_ranges_are_kept_apart() -> None:
    """
    点の数の違う使う値どうしでは, 並べた値を取り違えない. 同じ並べ方なら 1 度だけ
    書く
    """
    solid = "u(cat(寸法, x, y, z, dim=1)) <= 0"
    flat = "v(cat(寸法, x, y, dim=1))"
    lines = [f"部品 (立体): {solid}", f"粗い部品 (立体、細かさ 20): {solid}",
             f"断面 (輪郭): {flat} <= 0", f"図: {flat}", f"倍の図: 2 * {flat}"]
    reading = used("\n".join(lines))
    assert not reading.faults
    assert {*reading.spread.values()} == {"部品", "粗い部品", "断面", "図"}

    # 1 行ずつ書いた課題と, 名前を戻した式が同じ
    for line, (name, item) in zip(lines, reading.uses.items()):
        alone = used(line)
        assert written_out(reading, item["formula"]) == written_out(
            alone, alone.uses[name]["formula"]
        )


def test_rows_that_double_are_read_at_once() -> None:
    """
    前の行を 2 回使う行が続いても, 1 行ごとに 2 倍の長さに広げない
    """
    rows = [f"箱0 = {box(0)}"] + [
        f"箱{n} = min(箱{n - 1}, {box(n)}) - 0.1 * abs(箱{n - 1})"
        for n in range(1, 40)
    ]
    reading = used("部品 (立体): 箱39 <= 0", "\n".join(rows))
    assert not reading.faults
    assert "並べた_箱38" in reading.values["並べた_箱39"]


def test_long_formula_is_parted() -> None:
    """
    1 つの式に書ける長さに近い式は, 一部に名前を付けて書き出す
    """
    text = " + ".join(
        f"{n}.123456 * tanh(x * 寸法[:, :1] - y * 寸法[:, 1:] + 0.{n}23)"
        for n in range(1, 19)
    )
    assert not is_short(parse_formula(text))
    reading = used(f"図: {text}")
    assert not reading.faults
    formula = reading.uses["図"]["formula"]
    for line in (formula, *map(reading.values.get, reading.spread)):
        parse_formula(line, reading.models, mixed=True)
    whole = written_out(reading, formula)
    assert whole.count("tanh") == 18 and "並べた" not in whole


def test_crowded_function_is_told() -> None:
    """
    1 つの関数に何百もの値を並べた式は, 分けて書くことを伝える. 分けて書くと通る
    """
    parts = ["x", "y"] * 190
    reading = used(f"図: min({', '.join(parts)}, 寸法[:, :1])")
    fault, = reading.faults
    assert fault.field == "uses"
    assert "「前半 = min(…)」「後半 = min(…)」" in fault.message
    halves = [
        f"{name} = min({', '.join(some)}, 寸法[:, :1])"
        for name, some in (("前半", parts[:190]), ("後半", parts[190:]))
    ]
    assert not used("図: min(前半, 後半)", "\n".join(halves)).faults


def test_boxes_are_left_as_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    6 つの長方形を合わせた断面が, 学習の後に, 件ごとの寸法の DXF のファイルになる.
    並べた値の名前は, 使う人の書いた行ではないので, 名前の一覧に出さず, 書き出す設定
    で何の値かを伝える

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
    wide, place = draw.uniform(0.05, 0.12, 60), draw.uniform(-1, 1, (60, 2))
    np.savetxt(tmp_path / "parts.csv", np.column_stack([
        wide, place, np.abs(place).max(axis=1) < 5 * wide
    ]), "%.4f", ",", header="wide,px,py,inside", comments="")
    boxes = ", ".join(
        f"max(abs(x - {n} * wide) - wide, abs(y + {n} * wide) - 2 * wide)"
        for n in range(6)
    )
    monkeypatch.setitem(FORMULAS, "stairs", (
        "x, y: -1..1\nu: モデル 3 -> 1",
        "差: mse(u(cat(wide, px, py, dim=1)), inside)", "",
        f"段 (輪郭): min({boxes}) <= 0"
    ))
    problem = composed("stairs", tmp_path / "parts.csv", tmp_path / "copies")
    known, = [item["known"] for item in questions(problem)
              if item["id"] == f"{PART}.compose.uses"]
    assert "u" in [item["name"] for item in known]
    assert not any(item["name"].startswith(SPREAD) for item in known)
    project = tmp_path / "project"
    make_project(problem, project)
    config = (project / "configs/default/train.yaml").read_text("utf-8")
    assert SPREAD_NOTE in config and f"    {SPREAD}_x: " in config
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=1"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    for item in (1, 2):
        points, = read_dxf(run / "samples" / f"use_1_{item}_dxf" / "final.dxf")
        size = points[:, 0].max() / 6
        assert np.abs(wide - size).min() < 0.002
        assert points.min(axis=0) == pytest.approx([-size, -7 * size],
                                                   abs=0.01)
        assert points.max(axis=0) == pytest.approx([6 * size, 2 * size],
                                                   abs=0.01)
