"""
役割「式で組み立てる」の, 立体か輪郭を受け取る行で, 決めていない座標の名前 (x, y,
z) を使ったときと, 配列に座標を混ぜたときに伝える文を確認するテスト
"""

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_role import name_hint

# 平面の濃さの表を求める課題, 立体の濃さの表を求める課題, 3 枚の平面をまとめて計
# 算する課題, 画像を出すモデルの課題 (1 色と 3 色), 点の集まりから学ぶ課題, 名前の
# 違う座標から学ぶ課題, 乱数の点から学ぶ課題, 数を 1 つ求める課題, 座標が表の列の
# 課題, 座標を 1 つだけ決めた課題, 点を回す行列を求める課題, 縦に 1 列の表を求める課
# 題の, 式で使うもの, 小さくするもの, データの形
TASKS = {
    "plate": ("濃さ: 求める 12 x 24, 0..1, 始め 0.5",
              "差: mean((濃さ - 0.8)^2)", None),
    "block": ("濃さ: 求める 6 x 8 x 10, 0..1, 始め 0.5",
              "差: mean((濃さ - 0.8)^2)", None),
    "layers": ("濃さ: 求める 12 x 24, 0..1, 始め 0.5\n"
               "板 = stack(濃さ, 濃さ^2, 濃さ^3)", "差: mean((板 - 0.8)^2)",
               None),
    "gray": ("G: モデル image -> image と同じ", "差: mse(G(image), image)",
             {"image": [1, 32, 32]}),
    "color": ("G: モデル image -> image と同じ", "差: mse(G(image), image)",
              {"image": [3, 32, 32]}),
    "cloud": ("f: モデル 点 -> 1", "差: mse(f(点), 距離)",
              {"点": [3], "距離": [1]}),
    "field": ("横, 縦: -1..1\nf: モデル 横, 縦 -> 1",
              "差: mse(f, 横^2 + 縦^2 - 0.5)", None),
    "drawn": ("点 = 2 * uniform(256, 3) - 1\nf: モデル 点 -> 1",
              "差: mse(f(点)[:, 0], sum(点^2, dim=1) - 0.5)", None),
    "radius": ("r: 求める 1, 0..1", "差: (r - 0.5)^2", None),
    "table": ("f: モデル x0, x1, x2 -> 1", "差: mse(f(x0, x1, x2), y)",
              {"x0": [1], "x1": [1], "x2": [1], "y": [1]}),
    "line": ("x: -1..1\nf: モデル x -> 1", "差: mse(f, x)", None),
    "turn": ("回す: 求める 3 x 3\n傾ける: 求める 2 x 2",
             "差: mean((回す - 1)^2) + mean((傾ける - 1)^2)", None),
    "column": ("濃さ: 求める 12 x 1, 0..1, 始め 0.5",
               "差: mean((濃さ - 0.8)^2)", None)
}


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


def told(name: str, uses: str) -> Fault:
    """
    直す所が 1 つだけの行の, その直す所を返す関数

    Parameters
    ----------
    name: str
        課題の名前 (TASKS の鍵)
    uses: str
        学習の後に使う値の行

    Returns
    ----------
    fault: Fault
        直す所
    """
    fault, = read(name, uses).faults

    return fault


@pytest.mark.parametrize(("name", "line", "rows", "fixed"), [
    # 下の行から数える y と, 左の列から数える x
    ("plate", "形 (輪郭、1 マス 2.5): 濃さ * y >= 0.5",
     ["y = 11 - reshape(arange(12), 12, 1)"],
     "形 (輪郭、1 マス 2.5): 濃さ >= 0.5"),
    ("plate", "形 (図面): 0.4 <= (濃さ + x) * y",
     ["x = reshape(arange(24), 1, 24)",
      "y = 11 - reshape(arange(12), 12, 1)"], "形 (図面): 濃さ >= 0.4"),
    # 立体では, 軸の順に数える
    ("block", "形 (立体、1 マス 2): 濃さ * z >= 0.5",
     ["z = reshape(arange(10), 1, 1, 10)"],
     "形 (立体、1 マス 2): 濃さ >= 0.5"),
    # 求める値の範囲の外の数と, 比べる記号の無い式
    ("plate", "形 (輪郭): 濃さ * y >= 5",
     ["y = 11 - reshape(arange(12), 12, 1)"], "形 (輪郭): 濃さ >= 0.5"),
    ("plate", "形 (輪郭): 濃さ * y",
     ["y = 11 - reshape(arange(12), 12, 1)"], "形 (輪郭): 濃さ >= 0.5"),
    # 求めた値から計算した値
    ("plate", "形 (輪郭): sigmoid(濃さ) * y >= 0.6",
     ["y = 11 - reshape(arange(12), 12, 1)"],
     "形 (輪郭): sigmoid(濃さ) >= 0.6"),
    ("plate", "形 (輪郭): log(濃さ) * y >= -0.5",
     ["y = 11 - reshape(arange(12), 12, 1)"],
     "形 (輪郭): log(濃さ) >= -0.5"),
    ("plate", "形 (輪郭): 濃さ * y >= mean(濃さ)",
     ["y = 11 - reshape(arange(12), 12, 1)"], "形 (輪郭): 濃さ >= 0.5"),
    # 先頭の軸ごとに 1 つの形になる配列
    ("layers", "形 (輪郭): 板 * y >= 0.5",
     ["y = 11 - reshape(arange(12), 12, 1)"], "形 (輪郭): 板 >= 0.5"),
    # モデルが出す画像. 色のあるものは, 初めの色を選ぶ
    ("gray", "形 (輪郭): G(image) * y >= 0.5",
     ["y = 31 - reshape(arange(32), 32, 1)"], "形 (輪郭): G(image) >= 0.5"),
    ("color", "形 (輪郭): (G(image) + image) * y >= 0.5",
     ["y = 31 - reshape(arange(32), 32, 1)"],
     "形 (輪郭): (G(image) + image)[:, 0] >= 0.5")
])
def test_array_needs_no_axes(
    name: str, line: str, rows: list[str], fixed: str
) -> None:
    """
    配列の式では, 座標の名前を使わない行とマスの番号を作る行を伝え, どちらも写す
    と読める

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    rows: list[str]
        伝える, マスの番号を作る行
    fixed: str
        直した行の例
    """
    fault = told(name, line)
    assert "マスの並びのまま描きます" in fault.sentence
    assert all(f"「{row}」" in fault.message for row in rows)
    assert fault.example == fixed
    assert read(name, fixed).faults == []
    if ">=" in line and name != "color":
        assert read(name, line, "\n".join(rows)).faults == []


@pytest.mark.parametrize(("name", "line", "fixed", "row"), [
    # データの列と, 名前の違う座標
    ("cloud", "形 (立体、細かさ 64): f(x, y, z) <= 0",
     "形 (立体、細かさ 64): f(点) <= 0", ""),
    ("table", "形 (立体): f(x, y, z) = 0", "形 (立体): f(x0, x1, x2) = 0",
     ""),
    ("field", "形 (輪郭): f(x, y) = 0", "形 (輪郭): f(横, 縦) = 0", ""),
    # 比べる記号の無い式. 例に足して, 1 回で直るようにする
    ("cloud", "形 (立体): f(x, y, z)", "形 (立体): f(点) <= 0", ""),
    ("cloud", "形 (立体): 2 * f(x, y, z) - 0.1",
     "形 (立体): 2 * f(点) - 0.1 <= 0", ""),
    ("drawn", "形 (立体): f(x, y, z)",
     "形 (立体): f(cat(x, y, z, dim=1)) <= 0", "x, y, z: -1..1"),
    # 毎回作る点を受け取るモデルには, 範囲を決めた座標を並べて渡す
    ("drawn", "形 (立体): f(x, y, z) <= 0",
     "形 (立体): f(cat(x, y, z, dim=1)) <= 0", "x, y, z: -1..1")
])
def test_model_takes_its_own_names(
    name: str, line: str, fixed: str, row: str
) -> None:
    """
    モデルに x, y, z を渡した式では, モデルが受け取る値を渡す行を伝え, 写すと読め
    る

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    fixed: str
        直した行の例
    row: str
        「式で使うもの」に足す行 (無ければ空)
    """
    fault = told(name, line)
    assert fault.example == fixed
    assert f"「{row}」" in fault.message if row else (
        "座標になります。" in fault.message
    )
    assert read(name, fixed, row).faults == []


@pytest.mark.parametrize(("name", "line", "row"), [
    ("radius", "形 (輪郭): r - x^2 - y^2 >= 0", "x, y: -1..1"),
    ("radius", "形 (立体): x^2 + y^2 + z^2 <= r", "x, y, z: -1..1"),
    # 決めてある座標は, 足す行に入れない
    ("line", "形 (輪郭): x^2 + y^2 <= 1", "y: -1..1"),
    # 点を回す行列や, 1 つの数にまとめた表は, 形になる配列ではない
    ("turn", "形 (立体): sum((cat(x, y, z, dim=1) @ 回す)^2, dim=1) <= 1",
     "x, y, z: -1..1"),
    ("turn", "形 (輪郭): sum((cat(x, y, dim=1) @ 傾ける)^2, dim=1) <= 1",
     "x, y: -1..1"),
    ("plate", "形 (輪郭): mean(濃さ) * y >= 0.5", "x, y: -1..1"),
    ("plate", "形 (立体): 濃さ[0, 0] * x^2 + y^2 + z^2 <= 1",
     "x, y, z: -1..1")
])
def test_formula_of_places_needs_a_range(
    name: str, line: str, row: str
) -> None:
    """
    座標だけの式では, 範囲を決めた座標の行を伝え, 足すと読める

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    row: str
        「式で使うもの」に足す行
    """
    fault = told(name, line)
    assert f"「{row}」のような行を足してください" in fault.message
    assert fault.example == ""
    assert read(name, line, row).faults == []


@pytest.mark.parametrize("rows", ["", "x, y, z: -1..1"])
@pytest.mark.parametrize(("name", "line", "fixed"), [
    ("plate", "形 (立体): 濃さ * y >= 0.4", "形 (輪郭): 濃さ >= 0.4"),
    ("plate", "形 (立体、細かさ 64): 濃さ - 0.2 * z >= 0",
     "形 (輪郭): 濃さ >= 0.5"),
    ("layers", "形 (立体): 板[0] * y >= 0.5", "形 (輪郭): 板[0] >= 0.5")
])
def test_flat_array_is_not_a_solid(
    name: str, line: str, fixed: str, rows: str
) -> None:
    """
    縦と横だけの配列を立体で受け取る行では, 座標の行があってもなくても, 輪郭の書
    き方を伝え, 写すと読める

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    fixed: str
        伝える, 輪郭の行
    rows: str
        「式で使うもの」に足してある行
    """
    fault, = read(name, line, rows).faults
    assert "は軸が 2 つなので、立体にはできません。" in fault.message
    assert f"輪郭なら「{fixed}」のように書きます。" in fault.message
    assert "のような行を足して" not in fault.message
    assert fault.example == ""
    assert read(name, fixed, rows).faults == []


@pytest.mark.parametrize(("name", "line", "rows", "fixed"), [
    ("plate", "形 (輪郭): 濃さ * y >= 0.4", "x, y: -1..1",
     "形 (輪郭): 濃さ >= 0.4"),
    ("block", "形 (立体): 濃さ * y >= 0.4", "x, y, z: -1..1",
     "形 (立体): 濃さ >= 0.4"),
    # 途中の量に混ぜた式
    ("block", "形 (立体): 濃さ + 傾き >= 0.4", "x, y, z: -1..1\n傾き = 0.1 * y",
     "形 (立体): 濃さ >= 0.4"),
    ("block", "形 (立体): 傾けた >= 0.4", "x, y, z: -1..1\n傾けた = 濃さ * y",
     "")
])
def test_array_and_places_do_not_mix(
    name: str, line: str, rows: str, fixed: str
) -> None:
    """
    範囲を決めた座標を配列に掛けた行では, 配列だけの書き方を伝え, 写すと読める

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    rows: str
        「式で使うもの」に足してある行
    fixed: str
        直した行の例 (式に配列が無く, 例を作れなければ空)
    """
    found = read(name, line, rows).faults
    assert [fault.example for fault in found] == [fixed]
    assert "点ごとに決まる座標" in found[0].message
    if fixed:
        assert read(name, fixed, rows).faults == []


@pytest.mark.parametrize(("name", "line", "part"), [
    # 立体でも輪郭でもない行
    ("plate", "形: 濃さ * y", "使える名前"),
    # 平面の形には無い座標と, ほかの名前も無い式
    ("plate", "形 (輪郭): 濃さ * z >= 0.5", "使える名前"),
    ("plate", "形 (輪郭): 濃さ * y * 高さ >= 0.5", "使える名前"),
    # 座標を足しても, 点ごとの値にならない表
    ("column", "形 (輪郭): 濃さ * y >= 0.5", "使える名前"),
    # 書き間違い
    ("plate", "形 (輪郭): 濃 >= 0.5", "近い名前: 濃さ"),
    ("table", "形 (立体): x^2 + z^2 <= 1", "近い名前: x2"),
    # データの列と座標は一緒に使えない. 座標の名前を別に決めた課題
    ("cloud", "形 (立体): 距離 - x^2 - y^2 - z^2 >= 0", "使える名前"),
    ("field", "形 (輪郭): x^2 + y^2 <= 1", "使える名前")
])
def test_other_names_keep_their_message(
    name: str, line: str, part: str
) -> None:
    """
    座標の名前の直し方を決められない行では, 使える名前を伝える

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    part: str
        伝える文の一部
    """
    fault = told(name, line)
    assert part in fault.message and "マスの並び" not in fault.message
    assert "のような行を足して" not in fault.message


@pytest.mark.parametrize(("name", "line"), [
    ("plate", "形 (輪郭): 濃さ * y >= 0.5"),
    ("radius", "形 (輪郭): x^2 + y^2 <= r"),
    ("cloud", "形 (立体): f(x, y, z) <= 0")
])
def test_plain_row_is_not_advised(name: str, line: str) -> None:
    """
    足しても形にならない「y: 3, 5, 8」のような行を勧めない

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        学習の後に使う値の行
    """
    assert name_hint(told(name, line), True) == ""
