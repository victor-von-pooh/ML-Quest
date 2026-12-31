# 条件を組み合わせる普通の書き方 (!=, &, not など) を書いたときに, 同じ値になる計算
# に直した行を, 例に出すことを確かめるテスト
from itertools import product

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_sure import read_written

NAMES = """x, y: 求める 8, 0..1
n, m: 求める 8, 0/1
近い = abs(x - y) < 0.2
番号 = int(8 * x)"""
TERMS = "小さく: mean(x) + mean(y) + mean(n) + mean(m)"

# 書いた式と, 直した式. 値が同じことは, 下のテストで全ての組み合わせを計算して確か
# める
SPELLED = [
    ("round(x) != y", "1 - (round(x) == y)"),
    ("(x > 0.5) != (y > 0.5)", "1 - ((x > 0.5) == (y > 0.5))"),
    ("x + 1 != y * 2", "1 - (x + 1 == y * 2)"),
    ("(x > 0.2) & (x < 0.5)", "(x > 0.2) * (x < 0.5)"),
    ("(x > 0.2) | (y > 0.5) | (x < 0.1)", "max(x > 0.2, y > 0.5, x < 0.1)"),
    ("x > 0.2 and y^2 < 0.5", "(x > 0.2) * (y^2 < 0.5)"),
    ("not (x > 0.2)", "1 - (x > 0.2)"), ("not x > 0.2", "1 - (x > 0.2)"),
    ("not 近い", "1 - 近い"), ("n and not m", "n * (1 - m)"),
    ("not (n and m) or x > 0.5", "max(1 - (n * m), x > 0.5)"),
    ("(n or m) and x != y", "max(n, m) * (1 - (x == y))"),
    ("(x > 0.1) & (abs(y) < 0.5)", "(x > 0.1) * (abs(y) < 0.5)"),
    ("2 * (x != y) + (n and m)", "2 * (1 - (x == y)) + (n * m)")
]


def fixed_row(formula: str) -> str:
    """
    確認に使う値に書いた式を直した例を, 名前を除いて返す関数

    Parameters
    ----------
    formula: str
        書いた式

    Returns
    ----------
    fixed: str
        直した式 (例が無ければ空). 例のとおりに書けば読めることも確かめる
    """
    fault, = read_compose(NAMES, TERMS, f"割合: {formula}").faults
    if fault.example:
        assert read_compose(NAMES, TERMS, fault.example).faults == []

    return fault.example.removeprefix("割合: ")


@pytest.mark.parametrize(("formula", "fixed"), SPELLED)
def test_logic_is_spelled_with_the_same_value(
    formula: str, fixed: str
) -> None:
    """
    直した式は, 書いた式と同じ値になる. 括弧の付け方や計算の順を間違えると, 学習が
    終わってから, 割合や誤りの数が違うことに気付くことになる
    """
    assert fixed_row(f"mean({formula})") == f"mean({fixed})"
    for x, y, n, m in product((0.0, 0.05, 0.3, 0.7, 1.0), (0.0, 0.3, 1.0),
                              (0, 1), (0, 1)):
        names = {"x": x, "y": y, "n": n, "m": m, "近い": abs(x - y) < 0.2}
        wanted, found = (float(eval(text.replace("^", "**"), {
            "round": round, "abs": abs, "max": max, **names
        })) for text in (formula, fixed))
        assert found == wanted, names


@pytest.mark.parametrize(("formula", "fixed"), [
    ("mean(round(x) ≠ y)", "mean(1 - (round(x) == y))"),
    ("mean(x <> y)", "mean(1 - (x == y))"),
    ("mean((x > 0.2) && (y < 0.5))", "mean((x > 0.2) * (y < 0.5))"),
    ("mean((x > 0.2) かつ (y < 0.5))", "mean((x > 0.2) * (y < 0.5))"),
    ("mean((x > 0.2) ∧ (y < 0.5))", "mean((x > 0.2) * (y < 0.5))"),
    ("mean((x > 0.2) || (y < 0.5))", "mean(max(x > 0.2, y < 0.5))"),
    ("mean((x > 0.2) または (y < 0.5))", "mean(max(x > 0.2, y < 0.5))"),
    ("mean(!(x > 0.2))", "mean(1 - (x > 0.2))"),
    ("mean(~近い)", "mean(1 - 近い)"),
    # ~ は, 掛け算と比べる記号より先に計算する
    ("mean(x * ~近い)", "mean(x * (1 - 近い))"),
    ("mean(~(x > 0.2) / 2)", "mean((1 - (x > 0.2)) / 2)"),
    ("mean(~近い & ~(x > 0.2))", "mean((1 - 近い) * (1 - (x > 0.2)))"),
    # 絶対値の縦線と, または の縦線を見分ける
    ("mean((|x| > 0.2) & (y < 0.5))", "mean((abs(x) > 0.2) * (y < 0.5))"),
    ("mean(|x - y| != 0)", "mean(1 - (abs(x - y) == 0))"),
    # 直さない所は, 書いたまま残す
    ("sum( x ) / 8 + mean(x!=y)", "sum( x ) / 8 + mean(1 - (x == y))"),
    ("mean(where(x > 0.2 and n, 1, 0))",
     "mean(where((x > 0.2) * n, 1, 0))"),
])
def test_other_spellings_are_read(formula: str, fixed: str) -> None:
    """
    数式の記号, ほかの言語の記号, 日本語の語で書いても, 同じように直した例を出す
    """
    assert fixed_row(formula) == fixed


@pytest.mark.parametrize("formula", [
    # 0 か 1 とは限らない値. & は 2 進数の桁ごとの計算のことがある
    "mean(番号 & 1)", "mean(~x > 0.2)", "mean(x * ~番号)",
    "mean(x and y)", "mean(not x)", "mean((x > 0.5) & 番号)",
    # 行を選ぶ印. 掛けた数にすると, 0 番目と 1 番目の行を選ぶ
    "max(x[(x > 0.2) & (y > 0.1)])", "max(x[x != y])",
    # 違うかを続けて比べる式は, 二通りに読める
    "mean(x != y != n)",
])
def test_unclear_logic_has_no_example(formula: str) -> None:
    """
    同じ値になると言い切れない式には, 直した例を出さない
    """
    assert fixed_row(formula) == ""


@pytest.mark.parametrize(("row", "fixed"), [
    ("x != y", "1 - (x == y)"), ("not (n and m)", "1 - (n * m)"),
    ("(x > 0.5) | (y > 0.5)", "max(x > 0.5, y > 0.5)")
])
def test_named_logic_can_be_combined_again(row: str, fixed: str) -> None:
    """
    組み合わせた条件に名前を付けた行も, 条件として, 次の式で否定できる
    """
    reading = read_written({
        "names": f"{NAMES}\n印 = {row}\n残り = x * ~印", "terms": TERMS,
        "measures": None, "uses": "残り"
    })
    assert not reading.faults
    assert (reading.values["印"], reading.values["残り"]) == (
        fixed, "x * (1 - 印)"
    )


def test_numbers_named_like_logic_are_not_logic() -> None:
    """
    1 から引いた式と max でも, 0 か 1 でない値を含むなら, 否定を直さない
    """
    for row in ("1 - x", "max(x > 0.5, y)", "2 - (x > 0.5)"):
        faults = read_written({
            "names": f"{NAMES}\n印 = {row}\n残り = x * ~印", "terms": TERMS,
            "measures": None, "uses": "残り"
        }).faults
        assert [fault.line for fault in faults] == [6]


def test_unequal_condition_is_not_spelled() -> None:
    """
    守る条件に書いた「違う」は, 直した例を出さず, 離す量を決めて書くように伝える. 式
    の中の「違う」には, 守る条件の書き方を伝えない
    """
    fault, = read_compose("x, y: 求める 8, 0..1", "離す: x ≠ y").faults
    assert fault.example == "" and "abs(a - b) >= 0.1" in fault.message

    fault, = read_compose(NAMES, TERMS, "割合: mean(x ≠ 番号 & 1)").faults
    assert "守る条件" not in fault.message
    assert "mean(1 - (a == b))" in fault.message

    # 途中の量の行でも, 直した行を例に出す
    fault, = read_compose(
        f"{NAMES}\n違う = round(x) != n", TERMS, "割合: mean(違う)"
    ).faults
    assert fault.example == "違う = 1 - (round(x) == n)"
