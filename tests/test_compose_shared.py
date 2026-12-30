"""
役割「式で組み立てる」に書き写した def の関数で, 値をその場で変える行 (u += 1) が,
同じ値を指す別の名前の値も変えるときに, 止めて伝えることのテスト
"""

from typing import Optional

import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written

ERROR = "a: mean((E(x) - y)^2)"


def read(
    names: str, terms: str = ERROR, uses: Optional[str] = None
) -> Reading:
    """
    8 つの数の列が 2 つある課題で, 書いた行を読む関数

    Parameters
    ----------
    names: str
        「式で使うもの」の, モデルの行に続く答え
    terms: str = ERROR
        「小さくするものと、守る条件」の答え
    uses: Optional[str] = None
        「学習の後に使う値」の答え

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written(
        {"names": f"E: モデル x -> 8\n{names}", "terms": terms,
         "measures": None, "uses": uses}, data={"x": [8], "y": [8]}
    )

    return reading


def written(*rows: str, after: str = "答え = f(x + 0)") -> str:
    """
    def の関数と, 呼ぶ行を作る関数

    Parameters
    ----------
    *rows: str
        関数の中の行
    after: str = "答え = f(x + 0)"
        def の後に続く行

    Returns
    ----------
    names: str
        「式で使うもの」の答え
    """
    names = "\n".join(["def f(u, v=1):", *(f"    {row}" for row in rows),
                       after])

    return names


@pytest.mark.parametrize("rows, line, name, example", [
    (("w = u", "u += 1", "return w * u"), 4, "w", "u = u + 1"),
    # 一部と, 形を変えた値も, 同じ値を指す
    (("w = u[:, :4]", "w -= u.mean()", "return u"), 4, "u",
     "w = w - u.mean()"),
    (("w = u.view(-1, 2, 4)", "u *= 2", "return w"), 4, "w", "u = u * 2"),
    (("w = u.T", "u **= 2", "return w"), 4, "w", "u = u ^ 2"),
    (("w = torch.reshape(u, (-1, 2, 4))", "u /= 2", "return w"), 4, "w",
     "u = u / 2"),
    (("a = b = u + 1", "a += 1", "return a * b"), 4, "b", "a = a + 1"),
    (("p = q = torch.sin(u)", "p *= 2", "return q"), 4, "q", "p = p * 2"),
    (("a, b = u, 2 * u", "a += 1", "return u * b"), 4, "u", "a = a + 1"),
    (("i = 2", "w = u[:, i]", "w += 1", "return u"), 5, "u", "w = w + 1"),
    # 重なる一部と, 向きを変えた後に選んだ一部
    (("a, b = u[:, :5], u[:, 4:]", "b *= 2", "return a * b[0, 0]"), 4, "a",
     "b = b * 2"),
    (("a = u[:, :4]", "b = u.T[4:, :]", "b *= 2", "return a"), 5, "a",
     "b = b * 2"),
    # 同じ書き方の範囲でも, 間で数を変えていれば重なる
    (("d = 4", "a = u[:, :d]", "d -= 2", "b = u[:, d:]", "b *= 2",
      "return a"), 7, "a", "b = b * 2"),
    (("d = 4", "a = u[:, :d]", "d = 2", "b = u[:, d:]", "b *= 2",
      "return a"), 7, "a", "b = b * 2")
])
def test_shared_value_is_told(
    rows: tuple[str, ...], line: int, name: str, example: str
) -> None:
    """
    後で使う別の名前の値も変わる行を止め, 直した行を伝える
    """
    fault, = read(written(*rows)).faults
    assert (fault.field, fault.line) == ("names", line)
    assert f"この行で {name} の値も変わります。" in fault.message
    assert f"「{example}」と書いてください。" in fault.message
    assert fault.example == example


@pytest.mark.parametrize("after, name", [
    ("h = x + 0\na = f(h)\n答え = a * h", "h"),
    ("h = x + 0\n答え = f(h) * h", "h"),
    ("h = x + 0\nw = h[:, 1:]\na = f(h)\n答え = w", "w"),
    ("h = x + 0\na = f(v=2, u=h)\n答え = a * h", "h"),
    # データそのものを渡すと, 小さくする式で使うデータも変わる
    ("答え = f(y)", "y"),
    ("def g(k):\n    b = f(k)\n    return b * k\n答え = g(x + 0)", "k"),
    # 呼んだ行の後ろの方で使う値と, 名前を付けて渡した値
    ("h = x + 0\n答え = f(h) / h + h", "h"),
    ("h = x + 0\n答え = f(v=y, u=h) / h + h", "h")
])
def test_changed_argument_is_told(after: str, name: str) -> None:
    """
    def の中で変える値を, 呼んだ後にも使うときは, def の中の行で伝える
    """
    fault, = read(written("u += 1", "return u", after=after)).faults
    assert (fault.line, fault.text) == (3, "u += 1")
    assert f"渡した {name} の値も変えます" in fault.message
    assert fault.example == "u = u + 1"


@pytest.mark.parametrize("first", [True, False])
def test_order_of_the_rules_does_not_matter(first: bool) -> None:
    """
    呼ぶ側の def を先に書いても後に書いても, 呼ばれる側の同じ行を伝える
    """
    caller = "def f(u):\n    return g(2 * u) + 1"
    called = "def g(u):\n    w = u * 2\n    q = w\n    q += 1\n    return w"
    rows = [caller, called] if first else [called, caller]
    fault, = read("\n".join([*rows, "答え = f(x)"])).faults
    assert (fault.line, fault.text) == (7 if first else 5, "q += 1")
    assert fault.example == "q = q + 1"
    assert "この行で w の値も変わります。" in fault.message


@pytest.mark.parametrize("rows, after, name, example", [
    (("v /= 2", "return u / torch.abs(x)"), "答え = f(y, x)", "x",
     "v = v / 2"),
    (("v *= x", "return v + v"), "答え = f(x, h) / h + h", "h", "v = v * x"),
    (("v *= x", "return v + v"), "答え = f(v=h, u=x) / h + h", "h",
     "v = v * x")
])
def test_outer_name_of_the_argument_is_told(
    rows: tuple[str, ...], after: str, name: str, example: str
) -> None:
    """
    渡した値を, def の中でも外の名前のまま使う形と, 呼んだ行の後ろで使う形を伝える
    """
    fault, = read("h = y + 0\n" + written(*rows, after=after)).faults
    assert (fault.line, fault.text) == (4, rows[0])
    assert f"渡した {name} の値も変えます" in fault.message
    assert fault.example == example


@pytest.mark.parametrize("rows, call, words", [
    # 変えた後に, 渡した値を外の名前か, その一部に付けた名前で読む
    (("u += 1", "return u * h"), "f(h)", "渡した h の値も変えます"),
    (("r = h[:, :]", "u += 1", "return u * r"), "f(h)",
     "渡した h の値も変えます"),
    (("a = g(u)", "return a * h"), "f(h)", "渡した h の値も変えます"),
    # 外の名前の値を変え, 渡した値として読む
    (("r = h[:, :]", "r += 1", "return u"), "f(h)",
     "def の外の h の値も変えます"),
    (("r = h", "r += 1", "return r"), "f(2) * h",
     "def の外の h の値も変えます"),
    # 名前を付けて渡した値を, そのまま返す def
    (("a = same(v=u, w=2)", "a += 1", "return u"), "f(2 * x)",
     "この行で u の値も変わります。")
])
def test_names_outside_are_followed(
    rows: tuple[str, ...], call: str, words: str
) -> None:
    """
    def の外の名前を, 中で読む形と変える形も, 同じ値を指すかを調べる
    """
    others = ("h = x + 0\ndef g(k):\n    k += 1\n    return k\n"
              "def same(w, v):\n    return v\n")
    fault, = read(others + written(*rows, after=f"答え = {call}")).faults
    assert words in fault.message
    assert fault.example.endswith(" + 1")


def test_names_read_before_the_change_are_kept() -> None:
    """
    値を変える前にだけ読む外の名前は, 渡した値と同じでも止めない
    """
    reading = read("h = x + 0\n" + written(
        "w = u * h", "u += 1", "return w + u", after="答え = f(h)"
    ))
    assert not reading.faults
    assert reading.values["答え"] == "(h * h) + (h + (1))"


@pytest.mark.parametrize("rows, after, formula", [
    # 新しく作った値と, 後で使わない名前
    (("w = 2 * u", "u += 1", "return w * u"), "答え = f(x + 0)",
     "(2 * (x + 0)) * ((x + 0) + (1))"),
    (("w = u", "u += 1", "return u"), "答え = f(x + 0)", "(x + 0) + (1)"),
    (("u = u + 1", "return u"), "h = x + 0\na = f(h)\n答え = a * h",
     "a * h"),
    (("u += 1", "return u"), "答え = f(2 * x)", "(2 * x) + (1)"),
    # 番号の並びで選ぶと, 新しい値になる
    (("w = u[:, [0, 1]]", "w += 1", "return u"), "答え = f(x + 0)", "x + 0"),
    # 重ならない一部を分けた値は, 一方を変えても, もう一方は変わらない
    (("a, b = u[:, :4], u[:, 4:]", "b *= 2", "return a * b"),
     "答え = f(x + 0)", "(x + 0)[:, :4] * ((x + 0)[:, 4:] * (2))"),
    (("a = u[..., 0]", "b = u[..., 1]", "b *= 2", "return a * b"),
     "答え = f(x + 0)", None),
    (("n, d = u.shape", "a = u[:, :d // 2]", "b = u[:, d // 2:]", "b *= 2",
      "return a * b"), "答え = f(x + 0)", None),
    (("a = u[:, :-1]", "b = u[:, -1]", "b *= 2", "return a * b[:, None]"),
     "答え = f(x + 0)", None),
    (("a, b = u.chunk(2, dim=1)", "b *= 2", "return a * b"),
     "答え = f(x + 0)", None),
    # ただの数は, 別の名前があっても変わらない
    (("k = 3", "m = k", "k += 1", "return u * m + k"), "答え = f(x + 0)",
     "(x + 0) * 3 + (3 + (1))"),
    (("n, d = u.shape", "m = d", "d += 1", "return u + (m + d) * 0"),
     "答え = f(x)", None)
])
def test_change_without_other_name_is_read(
    rows: tuple[str, ...], after: str, formula: Optional[str]
) -> None:
    """
    別の名前の値が変わらない += は, 今までどおり読む
    """
    reading = read(written(*rows, after=after))
    assert not any("値も変" in fault.message for fault in reading.faults)
    if formula is not None:
        assert [reading.faults, reading.unfit] == [[], []]
        assert reading.values["答え"].replace("**", "^") == formula


@pytest.mark.parametrize("row", [
    "w = u[", "w = ", "u +=", "w = u.", "a, b =", "w: 求める", "f("
])
def test_unfinished_rows_are_told(row: str) -> None:
    """
    書きかけの行があっても, 例外にせずに, 直す所として伝える
    """
    assert read(written("w = u", row, "u += 1", "return w")).faults
    assert read(written("u += 1", "return u",
                        after=f"h = x + 0\na = f(h)\n{row}")).faults
    assert read(written("u += 1", "return u"), uses=row).faults


@pytest.mark.parametrize("names, line, text", [
    ("h = 2 * y\nw = F.leaky_relu(h, 0.1, inplace=True)\n答え = w * h", 3,
     "w = F.leaky_relu(h, 0.1, inplace=True)"),
    ("def f(u):\n    return F.relu(u, inplace=True)\nh = 2 * y\n"
     "答え = f(h) * h", 3, "return F.relu(u, inplace=True)")
])
def test_inplace_parts_are_told(names: str, line: int, text: str) -> None:
    """
    inplace=True の関数に渡した値を後で使うときは, 書いたままの行で伝える
    """
    fault, = read(names).faults
    assert (fault.line, fault.text) == (line, text)
    assert "h の値も変えます" in fault.message
    assert "「inplace=True」を消してください。" in fault.message


@pytest.mark.parametrize("names, values", [
    ("h = 2 * y\n答え = F.relu(h, inplace=True)",
     {"h": "2 * y", "答え": "relu(h)"}),
    ("h = 2 * y\nw = F.relu(h, inplace=False)\n答え = w * h",
     {"h": "2 * y", "w": "relu(h)", "答え": "w * h"})
])
def test_inplace_parts_alone_are_read(
    names: str, values: dict[str, str]
) -> None:
    """
    渡した値を後で使わない関数は, 新しい値を作るときと同じに読む
    """
    reading = read(names)
    assert not reading.faults
    assert reading.values == values
