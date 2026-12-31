"""
役割「式で組み立てる」で, one_hot(番号, 種類の数) や arange(並べる数) の大きさに, 計算
して決まる値を書いた式を, 学習の前に止めることのテスト
"""

import pytest

from ml_quest.compose_sure import read_written

DATA = {"x": [2], "番号": []}
ROWS = "a: 求める, 1..5\n数 = 4\n式 = 2 * 数 - 5\nr: 3 回, 始め 0, 次 r + 1"


def row_messages(formula: str) -> list[str]:
    """
    1 行の式を読んで, 直す所の文を並べる関数

    Parameters
    ----------
    formula: str
        式

    Returns
    ----------
    messages: list[str]
        直す所の文
    """
    faults = read_written({
        "names": f"{ROWS}\n答え = {formula}", "terms": "小さく: mean(答え) * a",
        "measures": None, "uses": None
    }, data=DATA).faults

    return [fault.message for fault in faults]


@pytest.mark.parametrize(("formula", "wanted", "shown"), [
    ("one_hot(int(番号), int(max(番号)) + 1)", "one_hot の 2 つ目には、種類の数を、",
     "int(max(番号)) + 1"),
    ("F.one_hot(番号.long(), num_classes=int(番号.max()) + 1)",
     "one_hot の 2 つ目には、種類の数を、", "int(max(番号)) + 1"),
    ("one_hot(int(番号), a)", "例: one_hot(番号, 10)。", "a"),
    ("arange(max(番号))", "arange の括弧の中には、並べる数を、", "max(番号)"),
    ("arange(r[-1])", "例: arange(10)。", "r[-1]"),
    ("linspace(0, 1, max(番号))", "linspace の 3 つ目には、並べる数を、",
     "max(番号)"),
    ("reshape(x, max(番号), 2)", "reshape の 2 つ目からは、", "max(番号)")
])
def test_computed_sizes_are_told(
    formula: str, wanted: str, shown: str
) -> None:
    """
    計算して決まる値は大きさに使えないことと, 決まった数で書く例を伝える
    """
    message, = row_messages(formula)
    assert wanted in message
    assert f"「{shown}」は、計算して決まる値なので使えません。" in message


@pytest.mark.parametrize("formula", [
    "one_hot(int(番号), 0)", "one_hot(int(番号), 2.5)",
    "reshape(x, -1, 0)", "arange(-3)", "zeros(0, 3)", "ones(2.5)",
    "normal(0, 3)", "uniform(4, 0)", "eye(2.5)", "sum_at(x, int(番号), 0)",
    "max_at(x, int(番号), 2.5)"
])
def test_sizes_that_cannot_be_are_told(formula: str) -> None:
    """
    1 以上の整数でない大きさも, 学習の前に伝える
    """
    message, = row_messages(formula)
    assert "は、1 以上の整数ではありません。" in message


@pytest.mark.parametrize("formula, words", [
    ("reshape()", "reshape の括弧の中の数が合いません (0 つ)。"),
    ("zeros(*x)", "x は値なので、大きさには使えません。")
])
def test_unfinished_sizes_are_told(formula: str, words: str) -> None:
    """
    書きかけの大きさも, 例外にせずに, 直す所として伝える
    """
    message, = row_messages(formula)
    assert words in message


@pytest.mark.parametrize("formula", [
    "one_hot(int(番号), 3)", "one_hot(int(番号), 数)",
    "one_hot(int(番号), 式)", "arange(式 + 1)", "reshape(x, -1, 6 / 3)",
    "reshape(x, 件数, 2)", "linspace(0, 1, 2 * 式)", "zeros(x) + normal(2)",
    "ones(件数, 2)", "x @ eye(2)", "sum_at(x, int(番号), 数)"
])
def test_settled_sizes_are_read(formula: str) -> None:
    """
    数と, 数だけから計算する途中の量は, そのまま大きさに使える
    """
    assert row_messages(formula) == []
