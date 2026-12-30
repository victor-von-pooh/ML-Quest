"""
役割「式で組み立てる」で, 決まった数に付けた名前を, 大きさと軸の番号に使えることの
テスト
"""

import math

import pytest

from ml_quest.compose_known_numbers import KnownNumbers
from ml_quest.compose_lines import Reading
from ml_quest.formula_syntax import parse_formula
from test_compose_same_calls import read_value
from test_compose_sized import cases, sized_reading

# 大きさに付けた名前. heads 個に分けた 1 つの大きさは, 計算して決める
NAMED = "heads = 2\ndim = 6\naxis = 1\neach = dim // heads\n"
NUMBERS = {"heads": 2, "dim": 6, "axis": 1, "each": 3}


@pytest.mark.parametrize("text", [
    # 件数を書いた大きさ
    "P.view(batch_size, heads, each)", "P.view(P.shape[0], heads, -1)",
    "P.reshape(件数, heads, dim // heads)", "P.view(-1, heads, each).mT",
    "torch.zeros(batch_size, dim) + P", "torch.zeros((件数, each + 3)) + P",
    "P.view(batch_size, heads, each).flatten(axis)",
    "P.reshape(件数 * heads, each).tanh().reshape(件数, dim)",
    # 件数の無い大きさ
    "P.view(-1, heads, int(dim / heads))", "torch.eye(dim) * P[:, :, None]",
    "torch.eye(max(dim, 4)) * P[0]", "本.view(each + 1, dim // 2)",
    # 軸の番号と, 選ぶ番号
    "P.sum(dim=axis)", "P.softmax(dim=axis)", "Q.mean(axis)",
    "torch.cat([P, -P], dim=axis)", "torch.stack((P, -P), axis)",
    "Q.transpose(axis, axis + 1)",
    "P / P.shape[axis]", "P[:, :heads]", "P[:, dim // heads:]",
    # 割る前の括弧
    "P[:, (dim - axis) // heads]", "P.view(-1, (each + 1) // 2, each)",
    "P[:, :(dim - heads) // each + 1]", "P * ((dim + each) // heads)",
    "P[:, each - 1]", "Q.sum(dim=(axis, axis + 1))", "Q[:, axis, heads]"
])
def test_named_sizes_keep_values(text: str) -> None:
    """
    大きさと軸の番号に名前を付けた式は, PyTorch にその数を渡した値と同じになる
    """
    torch = pytest.importorskip("torch")
    reading = sized_reading(f"{NAMED}答え = {text}")
    assert not reading.faults
    for count in (7, 3, 1):
        held = cases(count)
        value = read_value(reading, held)
        wanted = eval(text, {"torch": torch, "件数": count,
                             "batch_size": count, **NUMBERS, **held}) * 1.0
        assert value.shape == wanted.shape
        assert value.numpy() == pytest.approx(wanted.numpy())


@pytest.mark.parametrize("row, text", [
    ("each = floor(dim / heads)", "reshape(P, -1, heads, each)"),
    ("each = int(dim / heads)", "ones(heads, each)"),
    ("each = math.ceil(dim / 2)", "one_hot(argmax(P[:, :each], dim=1), each)")
])
def test_rounded_rows_are_sizes(row: str, text: str) -> None:
    """
    決まった数だけを丸めて計算する行は, 先に計算した数の行として読む. 学習では, 丸
    めて計算した値を大きさに使えない
    """
    reading = sized_reading(f"heads = 2\ndim = 6\n{row}\n答え = {text}")
    assert not reading.faults
    assert reading.values["each"] == "3"
    assert reading.lines[("names", "each")][1] == row
    assert read_value(reading, cases(4)).shape[-1] == 3


@pytest.mark.parametrize("row", [
    "window = [2, 3]", "window = (2, 3)", "window: 2, 3", "window = (2, -3)"
])
@pytest.mark.parametrize("text", [
    "P.view(batch_size, window[0], -1)", "reshape(P, -1, window[0], 3)",
    "P.view(-1, window[0], 6 // window[0])", "ones(window[0], 3) * P[0, 0]"
])
def test_listed_numbers_are_sizes(row: str, text: str) -> None:
    """
    並べた数から番号で選んだ整数は, 大きさに使える. 学習では, 選ぶ所を大きさに書け
    ないので, 先に数に直しておく
    """
    reading = sized_reading(f"{row}\n答え = {text}")
    assert not reading.faults
    assert reading.lines[("names", "答え")][1] == f"答え = {text}"
    assert read_value(reading, cases(4)).shape[-2:] == (2, 3)


@pytest.mark.parametrize("rows, size", [
    # 受け取る値, 中で決めた値, 外の値の順に使う
    ("def f(u, heads):\n    return u.view(batch_size, heads, -1)\n"
     "答え = f(P, 3)", 3),
    ("f(u, heads) = u.view(batch_size, heads, -1)\n答え = f(P, 3)", 3),
    ("def f(u):\n    heads = 3\n    return u.view(batch_size, heads, -1)\n"
     "答え = f(P)", 3),
    ("def f(u):\n    return u.view(batch_size, heads, -1)\n答え = f(P)", 2)
])
def test_names_inside_rules_come_first(rows: str, size: int) -> None:
    """
    def の受け取る値と, 中で決めた値の名前は, 外の数と同じ名前でも, Python と同じく
    中の値を指す
    """
    reading = sized_reading(f"heads = 2\n{rows}")
    assert not reading.faults
    assert read_value(reading, cases(4)).shape == (4, size, 6 // size)


@pytest.mark.parametrize("row", ["heads = heads + 1", "heads = 3"])
def test_numbers_written_twice_stop(row: str) -> None:
    """
    数を後の行で変えると, どちらの値かが決まらないので止める
    """
    fault = sized_reading(
        f"heads = 2\n値 = P.view(batch_size, heads, -1)\n{row}\n"
        "答え = P.view(batch_size, heads, -1)"
    ).faults[0]
    assert fault.text == row
    assert "行目でも書いています。" in fault.message


@pytest.mark.parametrize("rows, text", [
    # データから計算する数, 整数でない数, 合わない大きさ
    ("k = max(x)", "reshape(P, -1, k)"), ("k = 2.5", "P.sum(dim=k)"),
    ("k = 4", "P.view(batch_size, k, -1)"), ("k = 3", "Q.sum(dim=k)"),
    ("k = [2, 3]", "P.view(batch_size, k[2], -1)"),
    ("k = [2.5, 3]", "P.view(batch_size, k[0], -1)"),
    # 互いに使い合う行
    ("k = m + 1\nm = k - 1", "P.view(batch_size, k, -1)")
])
def test_numbers_not_settled_stop(rows: str, text: str) -> None:
    """
    1 つの整数に決まらない名前と, 大きさに合わない数は, 黙って読まずに止める
    """
    assert sized_reading(f"{rows}\n答え = {text}").faults


@pytest.mark.parametrize("text", [
    "(P * 2).max(axis, 0)", "(P + 1).min(axis, 1)", "P * (P * 2).round(heads)",
    "P.view(-1, (dim // heads).max(1), heads)"
])
def test_calls_after_values_are_not_numbers(text: str) -> None:
    """
    計算の後に付けた関数は, 渡した数だけから計算しない. (P * 2).max(axis, 0) を
    max(1, 0) とみなすと, 黙って違う値になる
    """
    fault = sized_reading(f"{NAMED}答え = {text}").faults[0]
    assert "関数は、値の後に付けずに、" in fault.message


@pytest.mark.parametrize("rows", [
    "w = 64 ** 64 * 64 ** 64 * 64 ** 64", "w = 1e200\nw2 = w * w",
    f"w = {'9' * 400}", f"w = [{'9' * 400}, 2]", "w = 1e999"
])
@pytest.mark.parametrize("text", [
    "P[:, :w]", "P.view(-1, w)", "P.sum(dim=w)", "P.view(-1, w[0])"
])
def test_too_large_numbers_are_read(rows: str, text: str) -> None:
    """
    小数で表せないほど大きい数の名前を使っても, 例外にせずに行を読む
    """
    name = "w2" if "w2" in rows else "w"
    reading = sized_reading(f"{rows}\n答え = {text.replace('w', name)}")
    assert reading.faults or KnownNumbers(reading).named(name) is None


@pytest.mark.parametrize("text, plain, rounded", [
    ("heads + 1", 3, 3), ("dim / heads", 3.0, 3.0), ("-heads", -2, -2),
    ("dim * pi", 6 * math.pi, 6 * math.pi), ("floor(dim / 4)", None, 1),
    ("max(dim, heads)", None, 6), ("dim / (heads - 2)", None, None),
    ("sqrt(-dim)", None, None), ("9 ^ 9 ^ 9", None, None),
    ("x + 1", None, None), ("sum(heads)", None, None),
    ("window[1] + 1", None, 5), ("window[-3]", None, None),
    ("64^64 * 64^64 * 64^64", None, None)
])
def test_numbers_are_calculated_from_rows(
    text: str, plain: object, rounded: object
) -> None:
    """
    数は, 数を指す名前だけの式から計算する. 計算できない式と, 桁の増え続ける式は,
    決まった数とみなさない
    """
    reading = Reading(constants={"heads": 2}, values={
        "dim": "heads * 3", "window": "[2, 4]"
    })
    tree = parse_formula(text, (), True)
    assert KnownNumbers(reading).number(tree) == plain
    assert KnownNumbers(reading, rounded=True).number(tree) == rounded
