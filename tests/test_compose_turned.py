# 件ごとに位置も向きも違う部品の形を, 使う人が普通に書く式 (回転の行列, 角度, 四元
# 数) から, 範囲の全ての点で計算できることを確かめるテスト. 答えは, NumPy で 1 点ず
# つ計算した値と, 書き出したファイルの頂点を逆に回した大きさで照らす
from pathlib import Path
import re
import subprocess
import sys
from typing import Mapping

import numpy as np
import pytest

from composed import FORMULAS, PART, composed, read_dxf, read_stl
from ml_quest import make_project
from ml_quest.compose import Reading, compose_config
from ml_quest.compose_sure import read_written
from ml_quest.questions import QUESTIONS
from test_compose_training import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_eda", "ml_found.compose.voxels",
            "ml_modelcontrol.shapes")

# 部品の寸法と点の座標から, 点が部品の中かを答える課題
NAMES = "x, y, z: -1..1\nu: モデル 6 -> 1\nv: モデル 4 -> 1\n"
TERMS = ("立体の差: mse(u(cat(寸法, 所, dim=1)), 中)\n"
         "平面の差: mse(v(cat(寸法[:, :2], 所[:, :2], dim=1)), 中)")
DATA = {"回転": [3, 3], "四元数": [4], "角度": [1], "中心": [3], "寸法": [3],
        "所": [3], "中": [1], "組の回転": [2, 3, 3], "組の中心": [2, 3],
        "組の寸法": [2, 3], "画像": [3, 32, 32]}

# 画面の問いの説明に載せている, 向きを変えた箱の行
SHOWN = ("部品 (立体): max(abs(einsum('bji,bj->bi', R, cat(x, y, z, dim=1) - "
         "中心)) - 寸法 / 2, dim=1) <= 0")

# 部品の座標から見た点. 回転は, 部品の座標から置いた座標に移す行列なので, 逆に回す
SPOT = "点 = cat(x, y, z, dim=1)\n差 = 点 - 中心\n"
QUATERNION = """
q = 四元数 / norm(四元数, dim=1, keepdim=True)
w = q[:, :1]
a = q[:, 1:2]
b = q[:, 2:3]
c = q[:, 3:]
R1 = cat(1 - 2 * (b^2 + c^2), 2 * (a * b - c * w), 2 * (a * c + b * w), dim=1)
R2 = cat(2 * (a * b + c * w), 1 - 2 * (a^2 + c^2), 2 * (b * c - a * w), dim=1)
R3 = cat(2 * (a * c - b * w), 2 * (b * c + a * w), 1 - 2 * (a^2 + b^2), dim=1)
"""
OWN = {
    "einsum": ("", "einsum('bji,bj->bi', 回転, 差)"),
    "行列と縦の並びの積": ("", "(transpose(回転) @ 差[:, :, None])[:, :, 0]"),
    "横の並びと行列の積": ("", "(差[:, None] @ 回転)[:, 0]"),
    "bmm": ("", "torch.bmm(transpose(回転), 差.unsqueeze(-1)).squeeze(-1)"),
    "掛けて足す": ("", "sum(回転 * 差[:, :, None], dim=1)"),
    "四元数から作った行列": (
        QUATERNION + "R = reshape(cat(R1, R2, R3, dim=1), -1, 3, 3)\n",
        "einsum('bji,bj->bi', R, 差)"
    ),
    "行を重ねた行列": (
        QUATERNION + "R = stack(R1, R2, R3, dim=1)\n",
        "(差[:, None] @ R)[:, 0]"
    ),
    "四元数の外積": (
        "q = 四元数 / norm(四元数, dim=1, keepdim=True)\nw = q[:, :1]\n"
        "軸 = q[:, 1:]\n",
        "差 + 2 * cross(軸, cross(軸, 差) - w * 差)"
    )
}


def read(rows: str, line: str, terms: str = TERMS) -> Reading:
    """
    学習の後に使う値の行を書いた課題を読む関数

    Parameters
    ----------
    rows: str
        「式で使うもの」に足す行
    line: str
        使う値の行
    terms: str = TERMS
        小さくするものと守る条件

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({
        "names": NAMES + rows, "terms": terms, "measures": "", "uses": line
    }, data=DATA)

    return reading


def turning(quaternion: np.ndarray) -> np.ndarray:
    """
    長さが 1 の四元数を, 部品の座標から置いた座標に移す行列にする関数

    Parameters
    ----------
    quaternion: np.ndarray
        四元数 (初めの値が実部)

    Returns
    ----------
    matrix: np.ndarray
        3 x 3 の行列
    """
    w, *axis = quaternion
    skew = np.cross(axis, np.eye(3)).T
    matrix = np.eye(3) + 2 * w * skew + 2 * skew @ skew

    return matrix


def parts(count: int) -> dict[str, np.ndarray]:
    """
    向きと位置と寸法が件ごとに違う部品を作る関数

    Parameters
    ----------
    count: int
        件の数

    Returns
    ----------
    held: dict[str, np.ndarray]
        データの名前から値
    """
    draw = np.random.default_rng(0)
    quaternion = draw.normal(size=(count, 4))
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    turn = np.stack([turning(item) for item in quaternion])
    middle = draw.uniform(-0.25, 0.25, (count, 3))
    size = draw.uniform(0.4, 0.8, (count, 3))
    held = {
        "四元数": quaternion, "回転": turn, "中心": middle, "寸法": size,
        "角度": draw.uniform(-3, 3, (count, 1)),
        "所": draw.uniform(-1, 1, (count, 3)),
        "組の回転": np.stack([turn, turn[::-1]], axis=1),
        "組の中心": np.stack([middle, -middle], axis=1),
        "組の寸法": np.stack([size, size[::-1]], axis=1)
    }

    return held


def boxed(points: np.ndarray, turn: np.ndarray, middle: np.ndarray,
          size: np.ndarray) -> np.ndarray:
    """
    点ごとに, 向きを変えた箱の面より外なら正になる値を計算する関数

    Parameters
    ----------
    points: np.ndarray
        点の座標 (点の数 x 軸の数)
    turn: np.ndarray
        箱の座標から置いた座標に移す行列
    middle: np.ndarray
        箱の真ん中
    size: np.ndarray
        箱の寸法

    Returns
    ----------
    value: np.ndarray
        点ごとの値
    """
    value = (np.abs((points - middle) @ turn) - size / 2).max(axis=1)

    return value


def shown(reading: Reading, held: Mapping[str, np.ndarray]) -> tuple:
    """
    使う値の式を, 学習の後と同じ部品で計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    held: Mapping[str, np.ndarray]
        データの名前から値

    Returns
    ----------
    value: np.ndarray
        件ごとに, 範囲の点を 1 列に並べた値
    points: np.ndarray
        その点の座標
    """
    torch = pytest.importorskip("torch")
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    config = compose_config(reading)
    use, = config["uses"].values()
    rows = {**config["values"], "使う値": use["formula"]}
    value = scope.Scope({
        name: torch.tensor(item, dtype=torch.float32)
        for name, item in held.items()
    }, book.Book({}, rows, {}))["使う値"].numpy()
    lines = [np.linspace(axis["low"], axis["high"], axis["count"])
             for axis in use["axes"]]
    points = np.stack(np.meshgrid(*lines, indexing="ij"), axis=-1)
    assert value.shape == (len(value), 1, *points.shape[:-1])

    return value.reshape(len(value), -1), points.reshape(-1, len(lines))


@pytest.mark.parametrize("way", OWN)
def test_turned_part_is_filled(way: str) -> None:
    """
    回転の行列や四元数で点を逆に回す式を, 座標の名前のまま書ける. 図の値も, 立体の
    中か外かも, 1 点ずつ計算した値と同じになる

    Parameters
    ----------
    way: str
        逆に回す書き方
    """
    rows, own = OWN[way]
    far = f"max(abs({own}) - 寸法 / 2, dim=1)"
    figure = read(SPOT + rows, f"図: {far}")
    solid = read(SPOT + rows, f"部品 (立体、細かさ 12): {far} <= 0")
    assert not figure.faults and not solid.faults
    held = parts(3)
    for reading in (figure, solid):
        value, points = shown(reading, held)
        wanted = np.stack([
            boxed(points, held["回転"][item], held["中心"][item],
                  held["寸法"][item]) for item in range(3)
        ])
        if reading is figure:
            assert value == pytest.approx(wanted, abs=1e-5)
        else:
            clear = np.abs(wanted) > 1e-5
            assert (value == (wanted <= 0))[clear].all()
            assert 0 < value.mean() < 0.5


def test_turned_section_is_filled() -> None:
    """
    平面では, 角度から作った 2 x 2 の行列で回す
    """
    rows = ("点 = cat(x, y, dim=1)\n"
            "R = reshape(cat(cos(角度), -sin(角度), sin(角度), cos(角度), dim=1),"
            " -1, 2, 2)\n")
    reading = read(rows, (
        "図: max(abs(einsum('bji,bj->bi', R, 点 - 中心[:, :2])) - "
        "寸法[:, :2] / 2, dim=1)"
    ))
    assert not reading.faults
    held = parts(3)
    value, points = shown(reading, held)
    for item, (angle,) in enumerate(held["角度"]):
        turn = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
        assert value[item] == pytest.approx(boxed(
            points, turn, held["中心"][item, :2], held["寸法"][item, :2]
        ), abs=1e-5)


def test_parts_turned_one_by_one_are_joined() -> None:
    """
    1 件に向きの違う箱がいくつもある部品も, 1 つの式で合わせられる
    """
    own = "einsum('bkji,bkj->bki', 組の回転, 点[:, None] - 組の中心)"
    reading = read("点 = cat(x, y, z, dim=1)\n", (
        f"図: min(max(abs({own}) - 組の寸法 / 2, dim=2), dim=1)"
    ))
    assert not reading.faults
    held = parts(3)
    value, points = shown(reading, held)
    for item in range(3):
        wanted = np.min([
            boxed(points, held["組の回転"][item, part],
                  held["組の中心"][item, part], held["組の寸法"][item, part])
            for part in range(2)
        ], axis=0)
        assert value[item] == pytest.approx(wanted, abs=1e-5)


@pytest.mark.parametrize("point", ["点", "所"])
@pytest.mark.parametrize(("line", "fixed"), [
    ("回転 @ {0}", "einsum('bij,bj->bi', 回転, {0})"),
    ("{0} @ 回転", "einsum('bi,bij->bj', {0}, 回転)"),
    ("組の回転 @ (組の中心 - {0}[:, None])",
     "einsum('bkij,bkj->bki', 組の回転, 組の中心 - stack({0}, dim=1))")
])
def test_product_of_each_item_is_told(
    line: str, fixed: str, point: str
) -> None:
    """
    件ごとの行列と 1 つの並びを @ で掛けると, 件の並ぶ軸が行の軸とみなされるので,
    同じ件どうしで掛ける式を伝える. 学習の途中で止まる前に分かる

    Parameters
    ----------
    line: str
        使う値の式
    fixed: str
        伝える式
    point: str
        範囲の座標か, データの点の名前
    """
    line, fixed = line.format(point), fixed.format(point)
    picked = "" if "組" not in line else "[:, 0]"
    fault, = read(SPOT, f"図: ({line}){picked}").faults
    assert f"同じ件どうしで掛けるなら、「{fixed}」と書いてください。" in fault.message
    assert not read(SPOT, f"図: ({fixed}){picked}").faults


def test_product_with_items_as_rows_is_told() -> None:
    """
    1 列だけの行列と 1 つの並びを @ で掛けても, 件の並ぶ軸は行にならない
    """
    fault, = read(SPOT, "図: sum(点[:, :, None] @ 寸法, dim=2)").faults
    assert "寸法 (件数 x 3) は、行列の積 @ で計算できません。" in fault.message
    line = "図: sum(点[:, :, None] @ 寸法[:, None], dim=2)"
    assert not read(SPOT, line).faults


def test_uneven_values_at_each_point_are_told() -> None:
    """
    並べる前の名前と大きさで, 合わない所を伝える. 途中の量の中も見る
    """
    fault, = read("", "図: sum(組の中心 * x[:, 0][:, None], dim=2)").faults
    assert "組の中心 (件数 x 2 x 3)" in fault.message
    assert "大きさが違うので計算できません。" in fault.message
    rows = "大きさ = 組の中心 * x[:, 0][:, None]\n"
    fault, = read(rows, "図: sum(大きさ, dim=2)").faults
    assert "組の中心 (件数 x 2 x 3)" in fault.message
    assert not read("", "図: sum(組の中心 * x[:, :, None], dim=2)").faults


@pytest.mark.parametrize(("line", "chosen", "told"), [
    ("回転 @ 差[:, :, None] * 差[:, None]", "[:, :, 0]", "3 x 3"),
    ("組の回転 * 差[:, None, None]", "[:, :, :, 0]", "2 x 3 x 3")
])
def test_values_in_two_ways_are_told(
    line: str, chosen: str, told: str
) -> None:
    """
    1 つの点の値が縦横に並ぶ式には, 図にするための書き方を伝える

    Parameters
    ----------
    line: str
        使う値の式
    chosen: str
        伝える添字
    told: str
        伝える並びの大きさ
    """
    fault, = read(SPOT, f"図: {line}").faults
    assert fault.field == "uses"
    assert f"今は {told} の並びです。" in fault.message
    assert f"「{chosen}」" in fault.message
    assert "sum(…, dim=" in fault.message


def test_way_to_choose_one_line_is_read() -> None:
    """
    伝えた 2 つの書き方で, 縦横に並ぶ値を 1 つの並びにすると読める
    """
    line = "回転 @ 差[:, :, None] * 差[:, None]"
    for made in (f"({line})[:, :, 0]", f"sum({line}, dim=2)"):
        assert not read(SPOT, f"図: {made}").faults


def test_finest_cells_are_told() -> None:
    """
    件ごとの行列をいくつも使う式を細かく分けると, 計算できる一番細かい数と, その数
    に直した行を伝える. その行を写すと読める
    """
    own = "einsum('bkji,bkj->bki', 組の回転, 点[:, None] - 組の中心)"
    rows = "点 = cat(x, y, z, dim=1)\n"
    far = f"min(max(abs({own}) - 組の寸法 / 2, dim=2), dim=1) <= 0"
    assert not read(rows, f"部品 (立体、細かさ 96): {far}").faults
    wide = "cat(組の回転, 組の回転, dim=1)"
    many = far.replace("組の回転", wide).replace(
        "組の中心", "cat(組の中心, 組の中心, dim=1)"
    ).replace("組の寸法", "cat(組の寸法, 組の寸法, dim=1)")
    fault, = read(rows, f"部品 (立体、細かさ 96): {many}").faults
    assert "細かさが 96 だと値が多すぎるので" in fault.message
    fewer = int(re.search("細かさ ([0-9]+)", fault.example)[1])
    assert f"{fewer} までの数にしてください。" in fault.message
    assert not read(rows, fault.example).faults
    finer = fault.example.replace(f"さ {fewer}", f"さ {fewer + 1}")
    assert read(rows, finer).faults


def test_images_are_not_spread() -> None:
    """
    画像を点の数だけ並べる式は, 先に 1 件に 1 つの並びにまとめるように伝える.
    まとめると読める
    """
    line = "mean(画像 * exp(-x^2 - y^2 - z^2)[:, :, None, None], dim=3)[:, 0]"
    fault, = read("", f"図: {line}").faults
    assert "画像のように縦横に並ぶ大きな値" in fault.message
    line = "mean(画像, dim=3)[:, 0, :1] * exp(-x^2 - y^2 - z^2)"
    assert not read("", f"図: {line}").faults


def test_model_of_images_is_not_called_at_each_point() -> None:
    """
    画像を受け取るモデルに, 点ごとに違う画像を渡す式は, 点の数だけ計算すると終わら
    ないので, 図にしない. モデルの答えと座標を合わせる式は読める
    """
    rows, terms = "m: モデル 画像 -> 1\n", f"{TERMS}\n画像の差: mse(m(画像), 中)"
    line = "図: m(画像 * exp(-x^2 - y^2 - z^2)[:, :, None, None])"
    fault, = read(rows, line, terms).faults
    assert "両方は使えません" in fault.message
    line = "図: m(画像) * exp(-x^2 - y^2 - z^2)"
    assert not read(rows, line, terms).faults


def test_turned_parts_are_left_as_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    位置と四元数と寸法の列から, 学習の後に, その向きの箱の STL と DXF ができる. 頂
    点を逆に回すと, 件の寸法の箱に戻る. モデルの答えた向きで回した長方形も, 辺の長
    さは寸法のままになる

    Parameters
    ----------
    tmp_path: Path
        pytest が渡す一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        課題を足すもの
    """
    for module in TRAINING:
        pytest.importorskip(module)
    held = parts(60)
    inside = [boxed(held["所"][[item]], held["回転"][item],
                    held["中心"][item], held["寸法"][item])[0] <= 0
              for item in range(60)]
    np.savetxt(tmp_path / "parts.csv", np.column_stack([
        *map(held.get, ("四元数", "角度", "中心", "寸法", "所")), inside
    ]), "%.6f", ",", comments="", header=(
        "qw,qx,qy,qz,turn,cx,cy,cz,wide,deep,tall,px,py,pz,inside"
    ))
    monkeypatch.setitem(FORMULAS, "turned", ("""
x, y, z: -1..1
四元数 = cat(qw, qx, qy, qz, dim=1)
中心 = cat(cx, cy, cz, dim=1)
寸法 = cat(wide, deep, tall, dim=1)
u: モデル 6 -> 1
h: モデル 3 -> 2
平面の差 = cat(x, y, dim=1) - 中心[:, :2]
A = reshape(cat(cos(turn), -sin(turn), sin(turn), cos(turn), dim=1), -1, 2, 2)
向き = h(中心) / norm(h(中心), dim=1, keepdim=True)
B = stack(向き, cat(-向き[:, 1:], 向き[:, :1], dim=1), dim=2)
""" + SPOT + QUATERNION + "R = stack(R1, R2, R3, dim=1)\n", """
差の大きさ: mse(u(cat(寸法, px, py, pz, dim=1)), inside)
向きの差: mse(向き, cat(cos(turn), sin(turn), dim=1))
""", "", f"""
{SHOWN}
断面 (輪郭): max(abs((平面の差[:, None] @ A)[:, 0]) - 寸法[:, :2] / 2, dim=1) <= 0
答え (輪郭): max(abs((平面の差[:, None] @ B)[:, 0]) - 寸法[:, :2] / 2, dim=1) <= 0
"""))
    shown, = [item["help"] for item in QUESTIONS
              if item["id"] == f"{PART}.compose.uses"]
    assert f"「{SHOWN}」" in shown
    problem = composed("turned", tmp_path / "parts.csv", tmp_path / "copies")
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=1"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    cosine, sine = np.cos(held["角度"]), np.sin(held["角度"])
    flat = np.stack([np.hstack([cosine, sine]), np.hstack([-sine, cosine])],
                    axis=2)
    for item in (1, 2):
        volume, corners = read_stl(
            run / "samples" / f"use_1_{item}_stl" / "final.stl"
        )
        size = own_size(corners.reshape(-1, 3), held["回転"], held)
        assert 0.95 < volume / size.prod() < 1
        points, = read_dxf(run / "samples" / f"use_2_{item}_dxf" / "final.dxf")
        size = own_size(points, flat, held)

        # どの向きでも変わらない, 一番離れた 2 つの頂点の間の長さ
        points, = read_dxf(run / "samples" / f"use_3_{item}_dxf" / "final.dxf")
        gaps = np.linalg.norm(points[:, None] - points[None], axis=2)
        assert gaps.max() == pytest.approx(np.linalg.norm(size), rel=0.03)


def own_size(
    corners: np.ndarray, turns: np.ndarray, held: Mapping[str, np.ndarray]
) -> np.ndarray:
    """
    頂点を逆に回すと箱に戻る件を探して, その寸法を返す関数

    Parameters
    ----------
    corners: np.ndarray
        頂点の座標
    turns: np.ndarray
        件ごとの, 箱の座標から置いた座標に移す行列
    held: Mapping[str, np.ndarray]
        件ごとの中心と寸法

    Returns
    ----------
    size: np.ndarray
        当てはまった件の寸法
    """
    width = corners.shape[1]
    sizes = held["寸法"][:, :width]
    gaps = []
    for turn, middle, size in zip(turns, held["中心"][:, :width], sizes):
        own = (corners - middle) @ turn
        gaps.append(np.abs([own.max(axis=0) - size / 2,
                            own.min(axis=0) + size / 2]).max())
    assert min(gaps) < 0.002
    size = sizes[np.argmin(gaps)]

    return size
