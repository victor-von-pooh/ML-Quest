# 学習の後に使う値から受け取る立体と輪郭のファイルで, どの座標がファイルの x, y, z に
# なるかを確かめるテスト
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from composed import FORMULAS, composed, read_dxf, read_stl
from ml_quest import make_project
from ml_quest.compose import Reading, compose_config, read_compose
from ml_quest.compose_file_axes import file_order
from test_compose_training import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_eda", "ml_found.compose.solids",
            "ml_modelcontrol.shapes")

# 座標を高さから書いた課題. 箱は, 軸ごとに場所と大きさが違う
TURNED = "z: 3..4\ny: -1..1\nx: 0..2\n"
GOAL = "差: mse(f(cat(px, py, pz, dim=1)), v)"

# 式の値を変えずに, 学習するモデルを使う所. 使う値の式には, モデルが要る
KEPT = " + 0 * f(cat({}, {}, {}, dim=1)) <= 0"
PLATE = "max(abs({} - 1.1) - 0.7, abs({} + 0.3) - 0.4)" + KEPT
BOX = PLATE.replace("0.4)", "0.4, abs({} - 3.325) - 0.175)")
LOW, HIGH = [0.4, -0.7, 3.15], [1.8, 0.1, 3.5]

# 使う人が順を替えられる名前のときに, 足す文
UPSIDE = "順が違うと裏返った形になることがある"


def used(names: str, line: str) -> Reading:
    """
    3 つの数を受け取るモデルで, 学習の後に使う値の行を書いた課題を読む関数

    Parameters
    ----------
    names: str
        座標の行
    line: str
        使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    """
    reading = read_compose(
        f"{names}\nf: モデル 3 -> 1\nu: モデル 4 -> 1",
        f"{GOAL}\n件の差: mse(u(cat(w, px, py, pz, dim=1)), v)", "",
        uses=line, data={name: [1] for name in ("w", "pz", "py", "px", "v")}
    )
    assert not reading.faults, [fault.message for fault in reading.faults]

    return reading


@pytest.mark.parametrize(("names", "ordered"), [
    ("zyx", "xyz"), ("yzx", "xyz"), ("ZXY", "XYZ"), ("zx", "xz"),
    # ほかの名前の場所は変えない
    ("tyx", "txy"), ("zay", "yaz"), ("cba", "cba")
])
def test_file_names_are_put_in_order(names: str, ordered: str) -> None:
    """
    x, y, z という名前どうしだけを, この順にする

    Parameters
    ----------
    names: str
        書いた順の名前 (1 文字ずつ)
    ordered: str
        並べた名前

    Returns
    ----------
    None
    """
    assert file_order(names) == [*ordered]


@pytest.mark.parametrize(("places", "line", "written"), [
    (TURNED, "形: f(cat(x, y, z, dim=1)) <= 0.2", "xyz"),
    (TURNED, "形 (輪郭): f(cat(x, y, 0 * x, dim=1)) <= 0.2", "zxy"),
    (f"t: 0..1\n{TURNED}", "形: f(cat(x, y, z, dim=1)) <= 0.2", "txyz"),
    # 立体も輪郭も無い課題では, 図の軸を書いた順のままにする
    (TURNED, "図: f(cat(x, y, z, dim=1))", "zyx"),
    # 1 件ごとの形の軸の順は, 式の中に書く
    (TURNED, "形: u(cat(w, x, y, z, dim=1)) <= 0.2", "zyx"),
    ("c, b, a: 0..1", "形: f(cat(a, b, c, dim=1)) <= 0.2", "cba")
])
def test_places_are_written_in_the_file_order(
    places: str, line: str, written: str
) -> None:
    """
    範囲だけから決まる立体と輪郭があれば, 軸になる座標をファイルの順に書き出す

    Parameters
    ----------
    places: str
        座標の行
    line: str
        使う値の行
    written: str
        ML-Found に渡す座標の順 (1 文字ずつ)

    Returns
    ----------
    None
    """
    config = compose_config(used(places, line))
    assert [*config["places"]] == [*written]


def test_each_item_uses_the_file_order() -> None:
    """
    1 件ごとの立体と輪郭の軸もファイルの順にし, 同じ課題の図の軸は書いた順にする
    """
    reading = used(TURNED, "\n".join((
        "形: u(cat(w, x, y, z, dim=1)) <= 0.2",
        "断面 (輪郭): u(cat(w, x, y, 0 * x, dim=1)) <= 0.2",
        "図: u(cat(w, x, y, z, dim=1))"
    )))
    axes = ["".join(axis.name for axis in reading.ranged[item["formula"]].axes)
            for item in reading.uses.values()]
    assert axes == ["xyz", "xy", "zyx"]


@pytest.mark.parametrize(("places", "line", "told", "movable"), [
    (TURNED, "形: f(cat(x, y, z, dim=1)) <= 0.2", "", False),
    (TURNED, "形: u(cat(w, x, y, z, dim=1)) <= 0.2", "", False),
    # 名前が x, y, z だけなら, 書く順を替えても変わらない
    (TURNED, "形 (輪郭): f(cat(x, 0 * x, z, dim=1)) <= 0.2",
     "ファイルの x、y は、順に x、z です。", False),
    ("高さ, 奥行き, 幅: 0..1", "形: f(cat(幅, 奥行き, 高さ, dim=1)) <= 0.2",
     "ファイルの x、y、z は、順に 高さ、奥行き、幅 です。", True),
    ("高さ, 奥行き, 幅: 0..1",
     "形 (立体): u(cat(w, 幅, 奥行き, 高さ, dim=1)) <= 0.2",
     "ファイルの x、y、z は、順に 高さ、奥行き、幅 です。", True),
    ("点: 3 列, 0..1", "形: f(点) <= 0.2", "", False),
    # ほかの名前が 1 つだけなら, 残った軸になる
    ("時刻, y, x: 0..1", "形 (立体): f(cat(x, y, 時刻, dim=1)) <= 0.2",
     "ファイルの x、y、z は、順に 時刻、x、y です。", True),
    ("y, x, 時刻: 0..1", "形 (立体): f(cat(x, y, 時刻, dim=1)) <= 0.2", "",
     False),
    # 表の列を座標にした形
    ("", "形 (立体): f(cat(px, py, pz, dim=1)) <= 0.2",
     "ファイルの x、y、z は、順に pz、py、px です。", True)
])
def test_file_axes_are_told(
    places: str, line: str, told: str, movable: bool
) -> None:
    """
    座標の名前だけでは分からないときに, どれがファイルの x, y, z かを伝える

    Parameters
    ----------
    places: str
        座標の行
    line: str
        使う値の行
    told: str
        伝える文 (伝えなければ空)
    movable: bool
        順の替え方も伝えるか

    Returns
    ----------
    None
    """
    text = "".join(note.message for note in used(places, line).notes)
    assert told in text and bool(told) == ("ファイルの x、" in text)
    assert (UPSIDE in text) == movable
    way = "列の順を替えた表" if "px" in line else "「式で使うもの」に書く順"
    assert (way in text) == movable


def test_solids_are_not_mirrored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    座標も表の列も高さから書いた課題で, 立体と断面のファイルの x, y, z に, 同じ名前
    の座標の値が入る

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
    draw = np.random.default_rng(0)
    rows = draw.uniform([3, -1, 0], [4, 1, 2], (200, 3))
    np.savetxt(tmp_path / "points.csv", np.column_stack([rows, rows[:, 2]]),
               "%.4f", ",", header="Z,Y,X,v", comments="")
    monkeypatch.setitem(FORMULAS, "turned", (
        f"{TURNED}f: モデル 3 -> 1",
        "差: mse(f(cat(X, Y, Z, dim=1)), v)", "",
        "\n".join((f"範囲の形: {BOX.format(*'xyzxyz')}",
                   f"範囲の断面 (輪郭): {PLATE.format(*'xyxyx')}",
                   f"表の形 (立体): {BOX.format(*'XYZXYZ')}"))
    ))
    problem = composed("turned", tmp_path / "points.csv", tmp_path / "copies")
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert [*config["compose"]["places"]] == ["x", "y", "z"]
    assert [*config["data"]["names"]] == ["X", "Y", "Z", "v"]
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=1"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    for name in ("use_1_stl", "use_3_stl"):
        _, corners = read_stl(run / "samples" / name / "final.stl")
        corners = corners.reshape(-1, 3)
        assert corners.min(axis=0) == pytest.approx(LOW, abs=0.02), name
        assert corners.max(axis=0) == pytest.approx(HIGH, abs=0.02), name
    points, = read_dxf(run / "samples" / "use_2_dxf" / "final.dxf")
    assert points.min(axis=0) == pytest.approx(LOW[:2], abs=0.02)
    assert points.max(axis=0) == pytest.approx(HIGH[:2], abs=0.02)
