"""
役割「式で組み立てる」の直す所の文のうち, 直した行の例が元の式と同じ意味であ
ることと, まだ書けないものと大きさの食い違いを書き出す前に伝えることを確認す
るテスト
"""

import math
from typing import Optional

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_hints import FUNCTION_WAYS
from ml_quest.formula_syntax import FUNCTIONS

# 微分と掛け算の書き方を試す課題
NAMES = """
x, t: 0..1
D: 0.1
A: 求める 3 x 3
p: 求める 3
u: モデル x, t -> 1
w: モデル x -> 1
"""


def first_fault(names: str, terms: str) -> Optional[str]:
    """
    最初の直す所の文を返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと, 守る条件」の答え

    Returns
    ----------
    sentence: Optional[str]
        画面の文 (直す所が無ければ None)
    """
    faults = read_compose(names, terms).faults
    sentence = faults[0].sentence if faults else None

    return sentence


def used_everywhere(formula: str) -> str:
    """
    NAMES の求める値とモデルを全て使う, 式の欄の答えを作る関数

    Parameters
    ----------
    formula: str
        試す式

    Returns
    ----------
    terms: str
        試す式を 1 行目に置いた答え
    """
    terms = (f"a: {formula}\nb: sum(A) + sum(p)\n"
             "c: mean(u(x, t)) + mean(w(x))")

    return terms


@pytest.mark.parametrize("formula", [
    # 分数と指数の後ろに書いた文字は, どこまでが分母や指数か分からない
    "1/2x = w", "1/2 D x = w", "2^2x = w", "exp(-x^2/2D^2) = w",
    # 行列の積と掛け算が並ぶと, 計算の順で値が変わる
    "sum(A @ D p) = 0",
    # 関数の呼び出しか掛け算か分からない
    "x(1 - x) = w", "sin(x)(1 + x) = w",
    # つづりの近い別の関数, 桁の区切り, 添字, 長さ
    "sum(smu(p)) = 0", "100 000 = w", "sum(p_x) = 0", "||p|| <= 1",
    # du/dx の 2 乗か, 書き間違えた 2 回微分か分からない
    "du/dx^2 = 0",
])
def test_unclear_formula_has_no_example(formula: str) -> None:
    """
    二通りに読める式には, 直した例を出さない (学習が終わってから, 答えの間違
    いに気付くことになるため)
    """
    sentence = first_fault(NAMES, used_everywhere(formula))
    assert sentence is not None
    assert "「a: " not in sentence.partition("」: ")[2]


@pytest.mark.parametrize(("formula", "fixed"), [
    ("du/dt = D * d^2u/dx^2", "d(u, t) = D * d(u, x, x)"),
    ("∂u/∂t = D∂^2u/∂x^2", "d(u, t) = D*d(u, x, x)"),
    ("u_t = D * u_xx", "d(u, t) = D * d(u, x, x)"),
    ("w''(1) = 0", "at(d(w, x, x), x=1) = 0"),
    ("d(w, x)(0) = 0", "at(d(w, x), x=0) = 0"),
    ("u(x, t=0) = 1", "u(x, 0) = 1"),
    ("2 sin(x) = w", "2*sin(x) = w"),
    ("(1 - x)(1 + x) = w", "(1 - x)*(1 + x) = w"),
    ("|x| + |t| = w", "abs(x) + abs(t) = w"),
    ("np.sum(p, axis=0) = 1", "sum(p, dim=0) = 1"),
    ("ln(x + 1) = w", "log(x + 1) = w"),
    ("p[end] = 1", "p[-1] = 1"),
])
def test_example_keeps_meaning(formula: str, fixed: str) -> None:
    """
    意味が変わらないと言い切れる書き間違いには, 直した行の例を出す. 例は, そ
    のまま書けば読める
    """
    sentence = first_fault(NAMES, used_everywhere(formula))
    assert sentence is not None and f"「a: {fixed}」のように" in sentence
    assert first_fault(NAMES, used_everywhere(fixed)) is None


def test_two_conditions_become_two_rows() -> None:
    """
    1 行に書いた 2 つの条件は, 2 行に分けた例を出し, その 2 行はそのまま読める
    """
    for formula, rows in (
        ("0 <= p <= 1", ("a: 0 <= p", "a 2: p <= 1")),
        ("p[0] >= 1 and p[1] >= 1", ("a: p[0] >= 1", "a 2: p[1] >= 1")),
    ):
        sentence = first_fault("p: 求める 2", f"a: {formula}")
        assert sentence is not None
        assert "と".join(f"「{row}」" for row in rows) in sentence
        assert first_fault("p: 求める 2", "\n".join(rows)) is None


def test_maximized_row_needs_minus() -> None:
    """
    大きくしたいと書いた行が小さくする式のときは, 前に - を付けるように伝える
    """
    sentence = first_fault("p: 求める 3, -1..1", "大きくする: sum(p^2)")
    assert sentence is not None and "「大きくする: -sum(p^2)」" in sentence
    assert first_fault("p: 求める 3, -1..1",
                       "大きくする: -sum(p^2)") is None


def test_ways_are_only_for_missing_functions() -> None:
    """
    使えない関数の代わりの書き方は, 使える関数には付けず, そのまま読める
    """
    assert set(FUNCTION_WAYS) & set(FUNCTIONS) == set()
    for formula in set(FUNCTION_WAYS.values()) - {
        "", "a @ b", "ce(logits, 番号)", "x^y", "sqrt(x^2 + y^2)",
        "sqrt(mse(a, b))"
    }:
        assert first_fault(NAMES, used_everywhere(
            f"({formula}) * mean(w) = 1"
        )) is None


@pytest.mark.parametrize(("name", "x", "value"), [
    ("log10", 3.0, math.log10(3)), ("log2", 3.0, math.log2(3)),
    ("asin", 0.3, math.asin(0.3)), ("arcsin", -0.3, math.asin(-0.3)),
    ("acos", 0.3, math.acos(0.3)), ("arccos", -0.3, math.acos(-0.3)),
    ("atan", 3.0, math.atan(3)), ("arctan", -3.0, math.atan(-3)),
    ("asinh", 0.7, math.asinh(0.7)), ("arcsinh", -0.7, math.asinh(-0.7)),
    ("acosh", 1.7, math.acosh(1.7)), ("arccosh", 2.0, math.acosh(2)),
    ("atanh", 0.4, math.atanh(0.4)), ("arctanh", -0.4, math.atanh(-0.4)),
    ("square", 3.0, 9), ("pow", 3.0, 9), ("hypot", 3.0, math.hypot(3, 2)),
    ("cot", 0.4, math.cos(0.4) / math.sin(0.4)),
])
def test_ways_give_same_values(name: str, x: float, value: float) -> None:
    """
    「同じ値になる」と伝える書き方は, 本当に同じ値になる
    """
    way = FUNCTION_WAYS[name].replace("^", "**")
    assert eval(way, {**vars(math), "x": x, "y": 2}) == pytest.approx(value)


@pytest.mark.parametrize(("formula", "words", "other"), [
    ("rmse(p, D)", "sqrt(mse(a, b)) と書くと、同じ値", "近い名前"),
    ("rms(p)", "sqrt(mean(x^2)) と書くと、同じ値", "近い名前"),
    ("d2(u, x)", "d(u, x, x) と書くと、同じ値", "近い名前"),
    ("cross_entropy(p, D)", "ce(logits, 番号) と書くと", "近い名前"),
    ("sec(p[0])", "sec という関数は、まだ使えません。", "同じ値"),
    ("mod(p[0], 2)", "mod という関数は、まだ使えません。", "近い名前"),
    ("[4, 7, 9] * p", "並べた数は、「式で使うもの」に「c: 1, 2, 3」", "モデル"),
])
def test_near_names_keep_the_meaning(
    formula: str, words: str, other: str
) -> None:
    """
    つづりが近いだけで値の違う関数 (rmse に mse など) を勧めない
    """
    message = first_fault(NAMES, used_everywhere(formula))
    assert words in message and other not in message


@pytest.mark.parametrize(("line", "words"), [
    ("順: 求める 順列 12", "並べる順番を求める課題は、まだ式で書けません。"),
    ("n: 求める 5, 0..10, 整数", "整数を求める課題は、まだ式で書けません。"),
    ("z: 求める 20, 0/1", "「z: 求める 20, 0..1」のように範囲で書けます。"),
    ("L: モデル tokens -> 1000, 語彙 1000", "番号を受け取るモデル"),
    ("E: 学習済み resnet50", "公開されている学習済みのモデル"),
    ("u: GNN 点, 辺 -> 1", "点と線のつながり (グラフ)"),
    ("env: gym CartPole", "外のプログラム"),
    ("β: 0 から 1 へ少しずつ増やす", "学習の進み具合で変わる値"),
])
def test_unwritable_kinds_are_told(line: str, words: str) -> None:
    """
    まだ書けない種類のものは, 書き間違いでなく, まだ書けないと伝える
    """
    faults = read_compose(line, "a: sum(x)").faults
    assert words in faults[0].sentence


@pytest.mark.parametrize(("names", "formula", "words"), [
    ("A: 求める 4 x 4\nx: 求める 3", "sum((A @ x)^2)",
     "A (4 x 4) と x (3) は、行列の積 @ で計算できません。"),
    ("a: 求める 4\nx: 求める 3", "sum((a + x)^2)",
     "a (4) と x (3) は、大きさが違うので計算できません。"),
    ("p: 求める 8 x 2", "p^2", "式の値が 1 つの数になりません (8 x 2 個"),
    ("p: 求める 8 x 2", "sum(sum(p, dim=2)^2)", "dim=2 に当たる軸がありませ"),
    ("f: 求める 60\npos: 60 回, 始め 0, 次 pos + f[step + 1]",
     "pos[-1]^2 + sum(f^2)", "番号が 60 になりますが、f にあるのは 0 から 59"),
    ("f: 求める 60\nβ = min(1, step / 10)", "β * sum(f^2)",
     "step は、繰り返しの今の回数です。"),
])
def test_misfit_sizes_are_told(names: str, formula: str, words: str) -> None:
    """
    大きさの食い違いは, 学習を始める前でなく, 書き出す前に伝える
    """
    sentence = first_fault(names, f"a: {formula}")
    assert sentence is not None and words in sentence


@pytest.mark.parametrize(("names", "terms"), [
    # 1 つの数と 1 列の表を, 件数の分だけ広げる
    ("x: 0..1\nw: モデル x -> 1", "a: w(0) = 0\nb: d(w, x) = x"),
    # 並べた点を渡すと, 出力も同じ並び
    ("x: 0..1\n点: 0, 0.5, 1\n値: 1, 2, 3\nu: モデル x -> 1",
     "a: d(u, x) = 1\nb: u(点) = 値"),
    # 前の回の値と, 全ての回を並べた値
    ("f: 求める 60\npos: 60 回, 始め 0, 次 pos + f[step]",
     "a: sum((pos[1:] - pos[:-1])^2)\nb: pos[-1] = 1"),
    # 違う長さで使う波形のモデル
    ("G: モデル 波形 1 x 32 -> 波形 1 x 32\nz = normal(8, 1, 32)",
     "a: mean((G(z) - z)^2)"),
    # 回数の違う繰り返しの, 並べた値 (回数が同じなら, 一緒に進む 1 つの値)
    ("v: 求める 10\np: 10 回, 始め 0, 次 p + v[step]\n"
     "q: 5 回, 始め 0, 次 q + p[2 * step]", "a: q[-1]^2 + sum(v^2)"),
])
def test_fitting_sizes_are_accepted(names: str, terms: str) -> None:
    """
    計算できる式を, 大きさの食い違いと間違えない
    """
    assert [fault.sentence for fault in read_compose(
        names, terms
    ).faults] == []


def test_derived_sizes_are_asked_before_export() -> None:
    """
    データから計算した量は大きさが決まらないので, 受け取るものも出すものも,
    書き出す前に数で書くように伝える
    """
    data = {"array": None, "target": None}
    halves = "re = real(array)\nim = imag(array)\n"
    rest = "\nz = complex(p, q)"
    terms = "a: mean(abs(z - target)^2)"
    faults = read_compose(
        halves + "G: モデル re, im -> p は re と同じ, q は im と同じ" + rest,
        terms, None, data
    ).faults
    assert len(faults) == 1
    assert "モデルの行に、re と im の大きさを数で書いて" in faults[0].sentence
    assert "「G: モデル re 16, im 16 -> p 16, q 16」" in faults[0].sentence

    # 形の記録に理由が無いときは, 出すものも数で書くように伝える
    fault, = read_compose("半分 = text[:, 0:8]\nG: モデル 半分 -> 半分 と同じ",
                          "a: mean(G^2)", None, {"text": None}).faults
    assert "出すものの大きさは、「と同じ」でなく数で" in fault.message
    fixed = halves + "G: モデル re 16, im 16 -> p 16, q 16" + rest
    assert read_compose(fixed, terms, None, data).faults == []
