"""
役割「式で組み立てる」の「式で使うもの」に, 論文の実装の def の関数を書き写したときに,
値を受け取る形で書いた決まりとして読むことのテスト
"""

from pathlib import Path

from composed import composed
import numpy as np
import pytest
from test_compose_opened import SCALE, X, Y, opened_reading, read_value

from ml_quest import answer, get_value, load_problem, save_problem
from ml_quest.compose_role import COMPOSE_KEYS, read_composed

MODEL = "E: モデル x -> 4"


@pytest.mark.parametrize("rows, wanted", [
    # 1 行と 2 行の形
    ("def f(u): return a * u\n答え = f(x) + f(y)", SCALE * (X + Y)),
    ("def f(u):\n    return a * u\n答え = f(x) + f(y)", SCALE * (X + Y)),
    # 型の書き方と, 渡さないときの値と, 途中で付けた名前
    ("def f(u: Tensor, 強さ: float = 3) -> Tensor:\n    v: float = u + 1\n"
     "    return 強さ * v\n答え = f(x) + f(y, 強さ=2)",
     3 * (X + 1) + 2 * (Y + 1)),
    ("f(u: float, v: float = 2) = u * v\n答え = f(x)", 2 * X),
    # 同じ名前を付け直す行. 右の値は, その行より前の値
    ("def f(u):\n    u += 1\n    u *= 2 + u\n    return u\n答え = f(x)",
     (X + 1) * (3 + X)),
    ("def f(u, v):\n    u, v = v, u\n    return u - 2 * v\n答え = f(x, y)",
     Y - 2 * X),
    ("def f(u):\n    v = w = u + 1\n    return v * w\n答え = f(x)",
     (X + 1) ** 2),
    # 説明の文と, 空の行と, # の後の文
    ("def f(u):\n    \"\"\"\n    u = 3 を返す\n    \"\"\"\n\n    # 2 倍\n"
     "    return 2 * u  # 終わり\n答え = f(x)", 2 * X),
    ("def f(u):\n    '''u = 3 を返す'''\n    return 2 * u\n答え = f(x)", 2 * X),
    # 2 つ以上の名前で受け取る行
    ("def f(u):\n    n, d = u.shape\n    return u / (d + 1)\n答え = f(x)",
     X / 2),
    # 中の名前が, ほかの行の名前と同じ
    ("v = 100 * x\ndef f(u):\n    v = 2 * u\n    return v\n答え = f(y) + v",
     2 * Y + 100 * X),
    ("def g(u):\n    f = 2 * u\n    return f\nf(u) = g(u) + 1\n答え = f(x)",
     2 * X + 1),
    # ほかの def を呼ぶ def. 後の行にあってもよい
    ("def f(u):\n    v = g(u, 2)\n    return v + g(v, 1)\n"
     "def g(u, dim): return u.sum(dim=1, keepdim=True) * dim\n答え = f(x)",
     4 * X)
])
def test_copied_functions_are_read_where_they_are_called(
    rows: str, wanted: np.ndarray
) -> None:
    """
    def で書いた関数は, 呼んだ所で, Python と同じ値になる
    """
    reading = opened_reading(rows)
    assert not reading.faults
    assert read_value(reading) == pytest.approx(wanted)


@pytest.mark.parametrize("rows", [
    "def f(u):\nv = 2 * u\nreturn v + 1\n答え = f(x)",
    "def f(u):\n\nreturn 2 * u + 1\ng(u) = f(u)\n答え = g(x)"
])
def test_functions_without_indents_are_read(rows: str) -> None:
    """
    字下げの無い def は, return までを中の行として読む
    """
    reading = opened_reading(rows)
    assert not reading.faults
    assert read_value(reading) == pytest.approx(2 * X + 1)


@pytest.mark.parametrize("space", ["    ", "\t"])
def test_answers_keep_the_indents_inside(tmp_path: Path, space: str) -> None:
    """
    答えた def は, 字下げのまま画面に出し, 保存して読み直しても同じに読む. ほかの行
    の前後の空白は除く
    """
    problem = answer(composed("heat"), COMPOSE_KEYS["names"], (
        f"  a: 求める, 0..1\ndef f(u):  \n{space}v = 3 * u\n\n\n"
        f"{space}return  a * v\n   b = 2 * a\ndef g(u): return u\n  c = b"
    ))
    for name, text in (("terms", "小さく: (f(b) - g(1))^2"),
                       ("measures", None), ("uses", None)):
        problem = answer(problem, COMPOSE_KEYS[name], text)
    save_problem(problem, tmp_path / "problem.yaml")
    kept = load_problem(tmp_path / "problem.yaml")
    assert get_value(kept, COMPOSE_KEYS["names"]) == (
        "a: 求める, 0..1\ndef f(u):\n    v = 3 * u\n\n    return a * v\n"
        "b = 2 * a\ndef g(u): return u\nc = b"
    )
    reading = read_composed(kept)
    assert not reading.faults
    assert reading.terms["小さく"]["formula"] == "((a * (3 * b)) - 1)**2"


def test_values_named_inside_are_computed_once() -> None:
    """
    def の中で名前を付けたモデルの値と乱数を 2 か所で使っても, 1 度だけ計算する
    """
    reading = opened_reading(
        f"{MODEL}\ndef 損失(u, v):\n    h = E(u)\n"
        "    e = torch.randn_like(h)\n    h = h + e * e\n"
        "    return ((h - v) ** 2).mean() + h.abs().mean()\n"
        "答え = 損失(x, y)"
    )
    assert not reading.faults
    texts = " ".join(reading.values.values())
    assert (texts.count("E("), texts.count("noise(")) == (1, 1)


@pytest.mark.parametrize("rows, line, words", [
    ("def f(u):\n    if u > 0:\n        return u\n    return -u", 3,
     "条件で値を変えるなら where(条件, 成り立つ値, 成り立たない値) と書きます。"),
    ("def f(u):\n    for i in range(3):\n        u = 2 * u\n    return u", 3,
     "def の外に「r: 40 回, 始め 0, 次 r + 1」のように書きます。"),
    ("def f(u):\n    print(u)\n    return u", 3,
     "「print(u)」は読めません。def の中で読めるのは、「名前 = 式」の行と、"),
    ("def f(u):\n    assert u.dim() == 2\n    return u", 3,
     "計算に使わない行は、消してください。"),
    ("def f(u):\n    with torch.no_grad():\n        v = u\n    return v", 3,
     "勾配を流さない値は、stop(式) と書きます。"),
    ("def f(u):\n    p, q = 2 * u\n    return p", 3,
     "「a, b = u, 2 * u」のように、名前と同じ数の式を並べた行だけです。"),
    ("def f(u):\n    v = 2 * u", 2,
     "f の終わりに「return 式」がありません。"),
    ("def f(u):\n    return", 3, "return の後に、値にする式を書いてください。"),
    ("def f(\n    u, v\n):\n    return u", 2,
     "受け取る値と「:」までを 1 行に書いてください。"),
    ("def f(*u): return 1", 2, "f の受け取る値を読めません。"),
    ("def f(u): return f(u - 1)", 2, "f の式の中で f を呼ぶと、")
])
def test_unread_lines_inside_are_told(
    rows: str, line: int, words: str
) -> None:
    """
    def の中の読めない行は, その行の番号と, 書ける形を伝えて止める
    """
    fault, = opened_reading(f"{rows}\n答え = a * x").faults
    assert fault.line == line
    assert words in fault.message


def test_names_inside_are_not_names_outside() -> None:
    """
    def の中で付けた名前は, 外の式で使える名前とみなさない
    """
    reading = opened_reading("def g(k):\n    u = 2 * k\n    return u\n"
                             "def f(u):\n    return u + 1\n答え = f")
    fault, = reading.faults
    assert fault.line == 5
    assert "f は、u を渡して使う式です。" in fault.message


@pytest.mark.parametrize("uses, formula, beside", [
    ("推定 (f(y) と並べる): f(E(x))", "2 * E(x)", ["(2 * y)"]),
    ("推定 (y と並べる): f(E(x))", "2 * E(x)", ["y"]),
    # 決まりと同じ名前の値
    ("f (f(y) と並べる): f(E(x))", "2 * E(x)", ["(2 * y)"])
])
def test_values_shown_beside_can_call_the_rule(
    uses: str, formula: str, beside: list[str]
) -> None:
    """
    学習の後に使う値と並べる値の式でも, 決まりを呼べる
    """
    reading = opened_reading(
        "E: モデル x -> 1\ndef f(u): return 2 * u", "合わせる: mse(E(x), y)",
        uses
    )
    assert not reading.faults
    used, = reading.uses.values()
    assert used == {"formula": formula, "beside": beside}
    assert list(reading.uses) == [uses.split(" (")[0]]
