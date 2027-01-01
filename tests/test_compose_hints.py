"""
役割「式で組み立てる」の直す所の文のうち, 直した行の例が元の式と同じ意味であ
ることと, まだ書けないものと大きさの食い違いを書き出す前に伝えることを確認す
るテスト
"""

import math
import re
from typing import Optional

import numpy as np
import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_hints import FUNCTION_WAYS, WRAPPED
from ml_quest.formula_syntax import FUNCTIONS, OTHER_NAMES, parse_formula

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
    ("sum(A / sum(A, axis=1, keepdims=True)) = 1",
     "sum(A / sum(A, dim=1, keepdim=True)) = 1"),
    # NumPy と PyTorch の, 並びを括弧で囲む書き方と, 値の後に付ける関数
    ("sum(torch.cat([p, A[0]])) = 1", "sum(cat(p, A[0])) = 1"),
    ("sum(stack((p, 2 * (p + 1)), dim=1)) = 1",
     "sum(stack(p, 2 * (p + 1), dim=1)) = 1"),
    ("sum(np.reshape(cat([p, p]), (2, 3)) @ p) = 1",
     "sum(reshape(cat(p, p), 2, 3) @ p) = 1"),
    ("A.view(9)[0] + A[0].sum() = 1", "reshape(A, 9)[0] + sum(A[0]) = 1"),
    ("sum(np.linalg.solve(A, p)) = 1", "sum(solve(A, p)) = 1"),
    # 値の次に書いた軸の番号と, 値の前に条件を書く where
    ("sum(torch.stack([A[0], p], 1)) = 1", "sum(stack(A[0], p, dim=1)) = 1"),
    ("sum(np.concatenate((A, A), 1)) = 1", "sum(cat(A, A, dim=1)) = 1"),
    ("A.max(1) = 1", "max(A, dim=1) = 1"),
    ("A.sum(-1, keepdim=True) = 1", "sum(A, dim=-1, keepdim=True) = 1"),
    ("A.min(2 * A) = 1", "min(A, 2 * A) = 1"),
    ("softmax(A, 1) = 1", "softmax(A, dim=1) = 1"),
    ("p.where(p > A[0].min(), 0) = 1", "where(p > min(A[0]), p, 0) = 1"),
    ("np.einsum('ij,j->i', A, p) = 1", "einsum('ij,j->i', A, p) = 1"),
    ("p[end] = 1", "p[-1] = 1"),
    ("p * np.ceil(p) = 1", "p * ceil(p) = 1"),
    ("cumprod(p, 0) = 1", "cumprod(p, dim=0) = 1"),
    ("A = ones((3, 3))", "A = ones(3, 3)"),
    # いくつもの軸をまとめる書き方. 残りの軸の番号が変わらない順にまとめる
    ("sum(A, dim=(0, 1)) = 1", "sum(sum(A, dim=1), dim=0) = 1"),
    ("mean(A^2, dim=[-1, -2]) = 1", "mean(mean(A^2, dim=-2), dim=-1) = 1"),
    ("norm(A, axis=(0, 1), keepdims=True) = 1",
     "norm(norm(A, dim=1, keepdim=True), dim=0, keepdim=True) = 1"),
    ("A.max((0, 1)) = 1", "max(max(A, dim=1), dim=0) = 1"),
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
    使えない関数の代わりの書き方は, 使える関数と, 式の決まりの側に案内のある
    関数には付けず, そのまま読める
    """
    assert {*FUNCTION_WAYS, *WRAPPED} & {*FUNCTIONS, *OTHER_NAMES} == set()
    assert {*FUNCTION_WAYS} & {*WRAPPED} == set()
    for way in set(FUNCTION_WAYS.values()) - {""}:
        parse_formula(way)


@pytest.mark.parametrize("formula", [
    # 1 つずつまとめると値が変わる関数
    "std(A, dim=(0, 1)) = 1", "var(A, dim=(0, 1)) = 1",
    # 前からと後ろからの番号が混ざると, 同じ軸かを決められない
    "sum(A, dim=(0, -1)) = 1", "sum(A, dim=(1, 1)) = 1"
])
def test_many_axes_without_example(formula: str) -> None:
    """
    値が変わらない直し方を決められない式には, 例を出さず, 軸を 1 つにする書き
    方を伝える
    """
    sentence = first_fault(NAMES, used_everywhere(formula))
    assert "dim= に書ける軸は 1 つです。" in sentence
    assert "reshape で 1 つの軸にして" in sentence
    assert "「a: " not in sentence.partition("」: ")[2]


@pytest.mark.parametrize(("name", "x", "value"), [
    ("asinh", 0.7, math.asinh(0.7)), ("arcsinh", -0.7, math.asinh(-0.7)),
    ("acosh", 1.7, math.acosh(1.7)), ("arccosh", 2.0, math.acosh(2)),
    ("atanh", 0.4, math.atanh(0.4)), ("arctanh", -0.4, math.atanh(-0.4)),
    ("cot", 0.4, math.cos(0.4) / math.sin(0.4))
])
def test_ways_give_same_values(name: str, x: float, value: float) -> None:
    """
    「同じ値になる」と伝える書き方は, 本当に同じ値になる
    """
    way = FUNCTION_WAYS[name].replace("^", "**")
    names = {**vars(math), "x": x}
    assert eval(way, names) == pytest.approx(value)


@pytest.mark.parametrize(("call", "rows", "offsets"), [
    ("diag(x, 1)", None, (1, -1)),
    ("diag(x, k=-1)", None, (1, -1)), ("diag_embed(x)", 64, (0,)),
    ("diag_embed(x, 1)", 64, (1, -1))
])
def test_diagonal_ways_give_same_values(
    call: str, rows: Optional[int], offsets: tuple
) -> None:
    """
    対角か, その隣に値を並べる書き方は, 本当に同じ値になり, 画面でもそのまま読める
    """
    shape = "5" if rows is None else f"{rows} x 5"
    names = f"k: 求める {shape}\nx = 2 * k"
    message = first_fault(names, f"a: {call} = 1")
    x = np.random.default_rng(0).normal(size=(rows or 1, 5))
    ways = re.findall(r"(?:なら|は) ([a-z]+[ (][^、]*?\))(?=、| と書)", message)
    assert len(ways) >= len(offsets)
    for way, offset in zip(ways, offsets):
        whole = np.stack([np.diag(row, offset) for row in x])
        value = eval(way, {"x": x[0] if rows is None else x, "eye": np.eye,
                           "einsum": np.einsum})
        assert (value == (whole[0] if rows is None else whole)).all()
        assert first_fault(names, f"a: {way} = 1") is None


@pytest.mark.parametrize(("name", "call", "way"), [
    ("wrap", "wrap(方向[1:] - 方向[:-1])",
     "atan2(sin(方向[1:] - 方向[:-1]), cos(方向[1:] - 方向[:-1]))"),
    ("wrapToPi", "wrapToPi(方向)", "atan2(sin(方向), cos(方向))"),
    ("angle_diff", "angle_diff(方向[1:], 方向[:-1])",
     "atan2(sin(方向[1:] - 方向[:-1]), cos(方向[1:] - 方向[:-1]))")
])
def test_angles_are_wrapped_by_atan2(name: str, call: str, way: str) -> None:
    """
    角度の差を 1 周の中にそろえる関数は, 変数の掛け算の間違いとみなさず, atan2 で
    の書き方を伝える. そのとおりに直すと, 直す所が残らない
    """
    row, term = "方向: 求める 12", "曲がり方: sum({}^2)"
    message = first_fault(row, term.format(call))
    inner = "a - b" if name == "angle_diff" else "x"
    assert f"{name} という関数は、まだ使えません。角度" in message
    assert f"atan2(sin({inner}), cos({inner})) と書きます。" in message
    assert "近い名前" not in message and "掛けるなら" not in message
    assert first_fault(row, term.format(way)) is None


@pytest.mark.parametrize("name", ["wrap", "angle_diff"])
def test_wrapped_angle_stays_in_one_turn(name: str) -> None:
    """
    伝える式は, 何周分ずれていても, 角度を -pi から pi の間の同じ向きにする
    """
    way = re.search(r"atan2.*\)\)", WRAPPED[name]).group()
    for turns in (-2, 0, 3):
        for angle in (-3.0, -0.2, 0.0, 1.5):
            shifted = angle + 2 * math.pi * turns
            names = {**vars(math), "x": shifted, "a": shifted + 0.4, "b": 0.4}
            assert eval(way, names) == pytest.approx(angle)


@pytest.mark.parametrize(("formula", "words", "other"), [
    ("rmse(p, D)", "「a: sqrt(mse(p, D))」のように書きます。", "近い名前"),
    ("rms(p)", "「a: sqrt(mean(p^2))」のように書きます。", "近い名前"),
    ("d2(u, x)", "d(u, x, x) と書くと、同じ値", "近い名前"),
    ("cross_entropy(p, D)", "ce(A, i) と書きます。", "近い名前"),
    ("sum(unsqueeze(p, 0))", "「a: sum(stack(p, dim=0))」のように", "モデル"),
    ("sum(squeeze(A))", "x[:, 0] と書きます。", "モデル"),
    ("sum(expand(p, 2, 3))",
     "「a: sum((reshape(p, 1, 3) + zeros(2, 1)))」のように書きます。", "モデル"),
    ("sum(tril(A))", "A が 4 × 4 なら where(", "まだ使えません"),
    ("sec(p[0])", "sec という関数は、まだ使えません。", "同じ値"),
    ("mod(p[0], 2)", "「a: p[0] % 2」のように書きます。", "近い名前"),
    ("p[[1, 0]] = 1", "番号の並びには名前を付けて、x[番号]", "モデル"),
])
def test_near_names_keep_the_meaning(
    formula: str, words: str, other: str
) -> None:
    """
    つづりが近いだけで値の違う関数 (rmse に mse など) を勧めない
    """
    message = first_fault(NAMES, used_everywhere(formula))
    assert words in message and other not in message


@pytest.mark.parametrize(("body", "fixed"), [
    ("[4 2 3]", "[4, 2, 3]"),
    ("array([[4, 2], [3, 1]])", "[[4, 2], [3, 1]]"),
    ("np.array([4, 2, 3], dtype=float)", "[4, 2, 3]"),
    ("torch.tensor([4.5, 2])", "[4.5, 2]")
])
def test_listed_numbers_are_rewritten(body: str, fixed: str) -> None:
    """
    数の並びや表を「=」と NumPy の書き方で書いた行には,「:」でつないだ行を示し,
    そのとおりに直すと読める
    """
    names, term = "p: 求める 2", "a: sum(p^2) + sum(c)"
    faults = read_compose(f"{names}\nc = {body}", term).faults
    assert [(fault.line, fault.example) for fault in faults] == [
        (2, f"c: {fixed}")
    ]
    assert read_compose(f"{names}\nc: {fixed}", term).faults == []


@pytest.mark.parametrize(("formula", "fixed"), [
    ("sum(p * array([4, 2]))", "sum(p * [4, 2])"),
    ("sum(p * np.array((4, 2), dtype=float))", "sum(p * [4, 2])"),
    ("sum(tensor([p[0], 2]))", "sum([p[0], 2])"),
    # 名前が array のデータに掛けたつもりの式
    ("sum(array(p))", "")
])
def test_listing_functions_are_told(formula: str, fixed: str) -> None:
    """
    式の中で数や値の並びを作る関数には, この画面での並べ方を伝え, 直した例はそ
    のまま読める
    """
    fault, = read_compose("p: 求める 2", f"a: {formula}").faults
    words = "[2, 0] のように書きます。" if fixed else "array に掛けるなら"
    assert words in fault.sentence
    assert fault.example == (fixed and f"a: {fixed}")
    assert not fixed or read_compose("p: 求める 2", fault.example).faults == []


# 計算して作る値の, 座標を決めた値の書き方を試す課題. both は, 受け取る順の違
# う 2 つのモデルを使う
VALUES = """
x, t: 0..1
N: モデル x, t -> 1
M: モデル t, x -> 1
v = x^2 + t * N
both = N * M
bump = exp(-t) * sin(x)
one = x^2
"""


@pytest.mark.parametrize(("formula", "fixed"), [
    ("v(-1, t) = v(1, t)", "at(v, x=-1) = at(v, x=1)"),
    ("v(x, 0) = x^2", "at(v, t=0) = x^2"),
    ("v(0, 0) = 1", "at(v, x=0, t=0) = 1"),
    ("v(x, t=0) = 1", "at(v, t=0) = 1"),
    ("d(v, x)(0, t) = 1", "at(d(v, x), x=0) = 1"),
    ("both(0, t) = 1", "at(both, x=0) = 1"),
    ("bump(x, 0) = v", "at(bump, t=0) = v"),
    ("one(0) = v", "at(one, x=0) = v")
])
def test_called_values_are_pinned(formula: str, fixed: str) -> None:
    """
    計算して作る値を, モデルのように呼んだ式には, at で座標を決めた行の例を出
    す. 例は, そのまま書けば読める
    """
    terms = "a: {}\nb: mean(v) + mean(both) + mean(bump) + mean(one)"
    sentence = first_fault(VALUES, terms.format(formula))
    assert f"「a: {fixed}」" in sentence
    assert first_fault(VALUES, terms.format(fixed)) is None


@pytest.mark.parametrize("formula", [
    # 受け取る順が決まらないか, 座標を入れ替えたか, 値が足りないか, 掛け算か分
    # からない
    "both(0, 1) = 1", "bump(0, 0) = 1", "v(t, x) = 1", "v(1) = 1",
    "one(x + 1) = 1"
])
def test_unclear_call_has_both_ways(formula: str) -> None:
    """
    どちらのつもりか決められない式には, 例を出さず, 座標を決める書き方と, 掛け
    算の書き方の両方を伝える
    """
    name = formula.partition("(")[0]
    sentence = first_fault(VALUES, f"a: {formula}\nb: mean(v) + mean(both)")
    assert f"at({name}, x=0)、掛け算は {name} * (…)" in sentence
    assert "「a: " not in sentence.partition("」: ")[2]


@pytest.mark.parametrize(("line", "words"), [
    ("L: モデル tokens -> 1000, 語彙 1000", "番号を受け取るモデル"),
    ("E: 学習済み resnet50", "公開されている学習済みのモデル"),
    ("u: GNN 点, 辺 -> 1", "頂点の表と辺の表を 1 つのフォルダに入れて"),
    ("policy: Qwen2.5-0.5B, LoRA 8", "「policy: 学習済みのモデル Qwen/"),
    ("env: gym CartPole", "外のプログラム"),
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
     "学習の進み具合は、progress (0 から 1) と書きます。"),
    # 1 個の並びで進めた 1 列の状態と, 時刻ごとの記録
    ("k: 求める 1\n記録: 1, 2, 3\nx: 2 回, 始め 1, 次 x + k",
     "mean((x - 記録)^2)", "x[:, 0] と書くと、軸の数がそろいます。"),
    ("k: 求める 1\n記録: 1, 2, 3\nx: 2 回, 始め 1, 次 x + k",
     "mse(記録, 2 * x)", "(2 * x)[:, 0] と書くと、軸の数がそろいます。"),
    # 個数を書かない値は 1 つの数
    ("k: 求める", "k[0]", "k は 1 つの数なので、[0] は要りません。"),
    ("k: 求める", "sum(k[:, 0])", "1 つの数なので、[:, 0] は要りません。"),
    ("k: 求める 3\nq = sum(k)", "q[1:]", "q は 1 つの数なので、[1:] で選べま"),
    ("k: 求める", "k[3]", "「k: 求める 4」のように、個数を書いてください。"),
    ("k: 求める\nx: 2 回, 始め 1, 次 x + k", "sum(x[:, 0])",
     "選べる番号は 1 つまでです (2 つ書いてあります)。「x」と書いてくださ"),
    ("k: 求める\nx: 2 回, 始め 1, 次 x + k", "x[-1, 0]", "「x[-1]」と書いて"),
    ("k: 求める\nq: 求める", "sum(cat(k, 2 * q))", "「[k, 2 * q]」と書くと"),
    ("k: 求める\nb: 求める 4", "sum(stack(k, b))",
     "「cat([k], b)」と書くと、1 つの並びになります。"),
    ("k: 求める", "sum(fft(k))", "並んだ値を渡してください。k は 1 つの"),
    ("k: 求める\na: 求める 4 x 4", "sum(solve(a, k))", "k は 1 つの数です。"),
    ("b: 求める 4", "det(b)", "行と列のある表を渡してください。b は 1 つの"),
    ("b: 求める 4", "sum(istft(b, 8, 4))", "行と列のある表を渡してください。"),
    ("a: 求める 4 x 3", "sum(max(a, 0, dim=1))", "dim と keepdim を書けませ"),
    ("a: 求める 4 x 3", "sum(a[argmax(a)])", "argmax(a, dim=-1) のように"),
    # dim でまとめた値で, 元の値を割る式
    ("a: 求める 4 x 3", "sum(a / sum(a, dim=1))",
     "sum(a, dim=1) を「sum(a, dim=1, keepdim=True)」と書くと"),
    ("a: 求める 4 x 3\n長さ = norm(a^2, dim=1) + 0.1", "sum(a / 長さ)",
     "norm(a ^ 2, dim=1) を「norm(a ^ 2, dim=1, keepdim=True)」と書くと"),
    ("x: 0..1\nu: モデル x -> 3", "sum(u / sum(u, dim=1))",
     "sum(u, dim=1) を「sum(u, dim=1, keepdim=True)」と書くと"),
    ("a: 求める 4 x 3", "mse(a, sum(a, dim=1))", "大きさをそろえてください。"),
    # 点どうしの表のつもりで, 2 点の組を並べた値を使う式 (途中の量を通しても)
    ("p: 求める 20 x 2", "sum((dist(p) <= 1) * (1 - eye(20)))",
     "dist(p, p) と書きます。"),
    ("p: 求める 20 x 2\n近い = where(dist(2 * p) <= 1, 1, 0)",
     "sum(p^2) + sum(近い * (1 - eye(20)))",
     "dist(2 * p, 2 * p) と書きます。"),
    # 繰り返しの中で, 前の回までの値を選ぶつもりの式
    ("a: 求める 6\n数え = sum(済み[:-1] * eye(6))\n"
     "済み: 6 回, 始め zeros(6), 次 済み + a * 数え", "sum(済み[-1]^2)",
     "済み (6) は、今の回の値だけです。前の回までの値は選べません。"),
    # 端で小さくなる畳み込み
    ("a: 求める 9\nw: 求める 5", "mse(conv(a, w), a)",
     "conv(a, w) を「conv(a, w, pad=2)」と書くと、端で小さくならず、大きさが"
     "そろいます。"),
    ("a: 求める 2 x 6 x 6 x 6\nw: 求める 3 x 3 x 3\nb = 2 * conv(a, w)",
     "sum((a - b)^2)", "「conv(a, w, pad=1)」と書くと、端で小さくならず"),
    ("a: 求める 1 x 2 x 9\nA: 求める 2 x 2 x 3\nB: 求める 2 x 2 x 5",
     "mse(conv(conv(a, A), B), a)", "計算できません。conv(conv(a, A), B) を「c"
     "onv(conv(a, A, pad=1), B, pad=2)」と書くと"),
    # 幅が偶数のフィルタと, 動かす幅を書いた畳み込みは, 直し方を決めない
    ("a: 求める 9\nw: 求める 4", "mse(conv(a, w), a)",
     "a (9) は、大きさが違うので計算できません。大きさをそろえてください。"),
    ("a: 求める 9\nw: 求める 3", "mse(conv(a, w, stride=2), a)",
     "a (9) は、大きさが違うので計算できません。大きさをそろえてください。"),
    # 値に合わないフィルタと重み
    ("a: 求める 8 x 8 x 8\nw: 求める 3 x 3 x 3", "sum(conv(a, w)^2)",
     "w (3 x 3 x 3) の 2 つ目の 3 は入れる数なので、a (8 x 8 x 8) の 2 つ目の "
     "8 と同じにしてください。立体 1 つに 奥行き x 縦 x 横 のフィルタを掛ける"
     "なら、stack(a) のように先頭に軸を 1 つ足してください。"),
    ("a: 求める 1 x 3 x 8 x 8\nw: 求める 4 x 2 x 3 x 3", "sum(conv(a, w)^2)",
     "2 つ目の 2 は入れる数なので、a (1 x 3 x 8 x 8) の 2 つ目の 3 と同じにし"
     "てください。"),
    ("a: 求める 8\nw: 求める 3 x 3", "sum(conv(a, w)^2)",
     "a (8) と w (3 x 3) の軸の数が合いません。"),
    ("a: 求める 3 x 8 x 8\nw: 求める 4 x 3 x 3 x 3", "sum(conv(a, w)^2)",
     "a (3 x 8 x 8) と w (4 x 3 x 3 x 3) の軸の数が合いません。"),
    # いくつかの値の組
    ("a: 求める 3 x 3", "sum(eigh(a))", "eigh(a)[0] のように、番号で選んで"),
    ("a: 求める 4 x 3\n組 = svd(a)", "sum(2 * 組)", "組[1] のように、番号で"),
    ("a: 求める 5 x 5\n組 = eigh(a)", "sum(sqrt(組[2:5]))",
     "組[2:5] は、いくつかの値の組です。組[0][2:5] のように、先に番号で"),
    ("a: 求める 5 x 5\n組 = eigh(a)[:2]", "sum(2 * 組)",
     "組 は、いくつかの値の組です。eigh(a)[0][:2] のように、先に番号で"),
    ("a: 求める 5 x 5\n組 = eigh(a)", "sum(組[:, 0])",
     "組[:, 0] では、値を選べません。組 は、いくつかの値の組です。組[1][:, 0] "
     "のように、先に番号で 1 つを選んでください。固有値は [0]、"),
    ("a: 求める 5 x 5\n番: 0, 2", "sum(svd(a)[番])", "svd(a)[1][番] のように、"),
    ("a: 求める 5 x 5\n組 = eigh(a)", "sum(組[2])",
     "組[2] に当たる値がありません。固有値は [0]、固有ベクトルは [1] です。"),
    ("a: 求める 3 x 8 x 8\nP: 求める 3 x 4\nk: 求める 4\n線 = rays(a, P, k)",
     "sum(2 * 線)", "光線の始点は [0]、向きは [1]、画素の色は [2] です。"),
    # カメラと光線
    ("a: 求める 3 x 8 x 8\nP: 求める 3 x 4\nk: 求める 4",
     "sum(rays(a, k, P)[0])",
     "rays の 2 つ目には、カメラの位置 (camera_pose)を渡してください。1 件が 3"
     " x 4 の値です。k (4) は使えません。"),
    ("a: 求める 8 x 8\nP: 求める 3 x 4\nk: 求める 4",
     "sum(rays(a, P, k)[0])", "1 件が 色 x 縦 x 横 の値です。a (8 x 8) は"),
    ("a: 求める 3 x 8 x 8\nP: 求める 3 x 4\nk: 求める 4",
     "sum(rays(a, P, k, 64)[0])", "randint(32 * 32, 64) と書きます。"),
    ("a: 求める 3 x 8 x 9\nP: 求める 3 x 4\nk: 求める 4\n番 = randint(32 * 32,"
     " 64)", "sum(rays(a, P, k, 番)[0])",
     "画素は 72 個 (8 * 9) なのに、1,024 個から選ぶので、無い画素の番号が"),
    ("a: 求める 3 x 8 x 9\nP: 求める 3 x 4\nk: 求める 4",
     "sum(rays(a, P, k, randint(60, 5))[0])",
     "画素は 72 個 (8 * 9) なのに、60 個だけから選んでいます。"),
    # 番号ごとにまとめる値
    ("先: 0, 1, 1\nh: 求める 4 x 2", "sum(sum_at(h, 先, 2))",
     "先頭の軸に、番号と同じ数だけ値を並べてください。"),
    ("先: 0, 1, 1\nh: 求める 2 x 3", "sum(sum_at(h, 先, 2))",
     "番号の軸が先頭でなければ、dim= で指定してください。"),
    ("h: 求める 4", "sum(sum_at(h, 0, 2))", "番号の並びを書いてください。"),
    # 形を変える値と, つなぐ値
    ("a: 求める 4 x 3", "sum(reshape(a, 5, 2))", "値の数 12 と合いません。"),
    ("a: 求める 4 x 3", "sum(reshape(a, 5, -1))", "値の数 12 と合いません。"),
    ("a: 求める 4 x 3", "sum(reshape(a, -1, -1))", "1 か所だけに"),
    ("a: 求める 4 x 3\nb: 求める 4 x 2", "sum(cat(a, b))",
     "a (4 x 3) と b (4 x 2) は、大きさが違うので cat でつなげられません。"),
    ("a: 求める 4 x 3\nb: 求める 4", "sum(cat(a, b, dim=1))",
     "a (4 x 3) と b (4) は、軸の数をそろえてください。"),
    ("b: 求める 4", "sum(cat(b, 0))", "「cat(b, [0])」と書くと"),
    ("b: 求める 4", "sum(cat(b[0], 0))", "「[b[0], 0]」と書くと"),
    ("b: 求める 4", "sum([b, 0])", "「cat(b, [0])」と書くと"),
    ("b: 求める 4\nc: 求める 1", "sum(stack(b, c))",
     "大きさが違うので stack で並べられません。"),
    ("b: 求める 4", "sum(stack(b, b, dim=2))", "-2 から 1 までです。"),
    # 軸の名前と, 方程式
    ("a: 求める 4 x 3", "sum(einsum('i,ij->j', a, a))", "軸が 1 つの書き方"),
    ("a: 求める 4 x 3", "sum(einsum('ij,jk->ik', a, a))",
     "軸 j の大きさが、値によって違います (3 と 4)。"),
    ("a: 求める 4 x 3\nb: 求める 4", "sum(solve(a, b))",
     "行と列の数が同じ表を渡してください (a (4 x 3))。"),
    ("a: 求める 4 x 3\nb: 求める 3", "sum(lstsq(a, b))",
     "a (4 x 3) と b (3) は、行の数が違うので、lstsq で解けません。"),
    ("b: 求める 3", "sum(solve(b, b))", "行と列のある表を渡してください"),
    ("A: 求める 3 x 3\nb: 求める 2 x 3", "sum(solve(A, b))",
     "行ごとに解くなら、「transpose(solve(A, transpose(b)))」と"),
    ("A: 求める 2 x 3 x 3\nb: 求める 4 x 3 x 1", "sum(solve(A, b))",
     "行列の枚数が違うので、solve で解けません。"),
    # 行列ごとの並びとも, どの行列にも使う表とも読める形
    ("A: 求める 3 x 3 x 2\nb: 求める 3 x 3", "sum(lstsq(A, b, 0.1))",
     "「lstsq(A, reshape(b, -1, 3, 1), 0.1)[:, :, 0]」、どの行列にも使う表なら"
     "「lstsq(A, reshape(b, 1, 3, 3), 0.1)」と書いてください。"),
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
    # 番号の並びより後ろの軸と, 1 つの数を番号ごとに数える書き方
    ("先: 0, 1, 1\nh: 求める 3 x 2",
     "a: sum(sum_at(h, 先, 2) / reshape(sum_at(1, 先, 2), 2, 1))\n"
     "b: sum(sum_at(transpose(h), 先, h, dim=1))"),
    # 件数の軸を残して, 1 件の中だけを変える書き方と, 座標をつなぐ書き方
    ("x, t: 0..1\nu: モデル 2 -> 4",
     "a: sum(reshape(u(cat(x, t, dim=1)), -1, 2, 2)[:, 0, 1])"),
    # 値の組から, 後ろから数えた番号と, 今の回数と, 範囲の後の番号で選ぶ式
    ("b: 求める 3 x 3\n組 = eigh(b)\n前 = svd(b)[:2]\n"
     "和: 2 回, 始め 0, 次 和 + sum(組[step])",
     "a: sum(組[-1][:, 0]) + sum(組[0][1:]) + sum(前[1]) + 和[-1]"),
    # 1 つの番号だけを書いた put
    ("h: 求める 7\n番: [3]\n表: [[1, 2], [3, 4]]",
     "a: sum(put(h, 番, 1)) + sum(put(h, 表[0, 1], 1))\n"
     "b: sum(put(h, randint(7, 1), 1)) + sum(put(h, argmax(h), 1))"),
    # 列ごとの合計で割る式と, 行ごとの合計の軸を残して割る式と, 番号で選んだ
    # 固有値
    ("a: 求める 4 x 3\nb: 求める 3 x 3\n組 = eigh(b)",
     "a: sum(a / sum(a, dim=0)) + sum(a / sum(a, dim=1, keepdim=True))\n"
     "b: sum(組[0]) + sum(eigh(b)[1])"),
    # 1 つの行列で, 並びと, 列に並べた組を解く
    ("A: 求める 3 x 3\nb: 1, 2, 3",
     "a: sum(solve(A, b)) + sum(solve(A, eye(3)))"),
    # 行列ごとの並びとも表とも読める形を, どちらかに決めた書き方
    ("A: 求める 3 x 3 x 3\nb: 求める 3 x 3",
     "a: sum(solve(A, reshape(b, -1, 3, 1))[:, :, 0])\n"
     "b: sum(solve(A, reshape(b, 1, 3, 3)))"),
    # 式の中に並べた値. 鎖の端, 的の位置, 投げたときの始めの状態, 複素数の並び
    ("p: 求める 21 x 2", "右: p[20] = [2, 0]\n左: p[0] = [0, 0]"),
    ("速さ, 角: 求める\n状態: 100 回, 始め [0, 0, 速さ * cos(角), 速さ * sin(角"
     ")], 次 状態 + 0.01 * [状態[2], 状態[3], 0, -9.8]",
     "的: 状態[-1, 0:2] = [10, 1]"),
    ("初 = complex([1.0, 0], [0.0, 0])\nU: 求める 2 x 2, 複素数",
     "a: sum(abs(U @ 初 - [0, 1])^2) + sum(cat([0, 0], abs(U[0])))"),
    ("a: 求める 2\nc = [3, -1.5]", "a: sum([[1, 0], [0, 1]] @ a * c)"),
    # 回数の違う繰り返しの, 並べた値 (回数が同じなら, 一緒に進む 1 つの値)
    ("v: 求める 10\np: 10 回, 始め 0, 次 p + v[step]\n"
     "q: 5 回, 始め 0, 次 q + p[2 * step]", "a: q[-1]^2 + sum(v^2)"),
    # 128 件の乱数から, 当てた件の番号の表と, 128 x 128 の正解の表を作る式
    ("番号 = randint(4, 128)\n札 = one_hot(番号, 4)\nT: モデル 札 -> 16\n"
     "近さ = T(札) @ transpose(T(札))\n"
     "同じ = reshape(番号, 128, 1) == reshape(番号, 1, 128)",
     "a: -mean(同じ * 近さ)\n"
     "b: mean(one_hot(argmax(近さ, dim=1), 128) * 同じ * 近さ)"),
])
def test_fitting_sizes_are_accepted(names: str, terms: str) -> None:
    """
    計算できる式を, 大きさの食い違いと間違えない
    """
    assert [fault.sentence for fault in read_compose(
        names, terms
    ).faults] == []


@pytest.mark.parametrize(("names", "formula", "way", "fixed"), [
    ("x: 求める 30", "reshape(x, 30, 1) - x",
     "x を reshape(x, 1, 30) と書きます。1 つずつ計算するなら、reshape(x, 30, 1)"
     " を reshape(x, 30, 1)[:, 0] と", "reshape(x, 30, 1) - reshape(x, 1, 30)"),
    # 途中の量にした式, 2 つの座標の並び, 数の違う 2 つの並び
    ("x: 求める 30\n列 = reshape(x, -1, 1)", "列 - 2 * x",
     "2 * x を reshape(2 * x, 1, 30) と", "列 - reshape(2 * x, 1, 30)"),
    ("p: 求める 30 x 2", "reshape(p, 30, 1, 2) - p",
     "p を reshape(p, 1, 30, 2) と",
     "reshape(p, 30, 1, 2) - reshape(p, 1, 30, 2)"),
    ("p: 求める 30 x 2", "p[:, 0:1] - p[:, 0]",
     "p[:, 0] を reshape(p[:, 0], 1, 30) と", "p[:, 0:1] - reshape(p[:, 0], "
     "1, 30)"),
    ("a: 求める 5\nb: 求める 3", "reshape(a, 5, 1) - b",
     "b を reshape(b, 1, 3) と", "reshape(a, 5, 1) - reshape(b, 1, 3)"),
])
def test_every_pair_is_told(
    names: str, formula: str, way: str, fixed: str
) -> None:
    """
    並びの全ての組を計算するつもりの式には, 組の作り方を伝える. 1 列の値を並び
    に戻すことだけを勧めると, 同じ値どうしの差が全て 0 のまま学習が進む
    """
    sentence = first_fault(names, f"a: sum(abs({formula}))")
    assert sentence is not None and f"全ての組を計算するなら、{way}" in sentence
    assert first_fault(names, f"a: sum(abs({fixed}))") is None


@pytest.mark.parametrize(("names", "formula", "fixed"), [
    # 行ごとの番号の表と, 1 列に並ぶ番号に, 番号ごとの値を入れる
    ("番: [[0, 1], [2, 3], [0, 3]]\n太さ: 求める 3 x 2",
     "put(zeros(3, 4), 番, 太さ)",
     "sum(one_hot(番, 4) * reshape(太さ, 3, 2, 1), dim=1)"),
    ("番: 0, 2\n太さ: 求める 2 x 3\n空 = zeros(4, 3)", "put(空, 番, 太さ)",
     "sum_at(太さ, 番, 4)"),
    # 両端を, どちらも同じ値に替える
    ("番: 0, 3\nh: 求める 4", "put(h, 番, 1)",
     "where(sum(one_hot(番, 4), dim=0) > 0, 1, h)"),
    ("番: 0, 3\nh: 求める 4 x 2", "put(h, 番, 0)",
     "where(reshape(sum(one_hot(番, 4), dim=0), -1, 1) > 0, 0, h)")
])
def test_many_places_of_put_are_told(
    names: str, formula: str, fixed: str
) -> None:
    """
    1 か所を替える put に番号の並びを渡すと, まとめて替える書き方を伝える
    """
    sentence = first_fault(names, f"a: sum(({formula})^2)")
    assert sentence is not None and "put で替えられるのは 1 か所だけ" in sentence
    assert f"{fixed} と書くと、" in sentence
    assert first_fault(names, f"a: sum(({fixed})^2)") is None


def test_places_of_put_without_a_way() -> None:
    """
    元の値が 0 の並びでなければ, 別の値になる書き方を勧めない
    """
    sentence = first_fault("番: 0, 2\nh: 求める 4\nv: 求める 2",
                           "a: sum(put(h, 番, v)^2)")
    assert sentence is not None and sentence.endswith(
        "番 (2) には、番号がいくつも並んでいます。"
    )


@pytest.mark.parametrize(("names", "formula", "way", "fixed"), [
    # 1 行の表と, 前にもう 1 つ軸のある値
    ("横: [[0, 1, 2, 3]]\nc: 求める 2", "(横 - reshape(c, 2, 1, 1))^2",
     "横 を reshape(横, 1, 1, 4) と書くと、軸の数がそろいます。",
     "(reshape(横, 1, 1, 4) - reshape(c, 2, 1, 1))^2"),
    # 数を並べた表に書き直せない値
    ("d: 求める 4 x 3", "reshape(d, 4, 3, 1) * eye(3)",
     "eye(3) を reshape(eye(3), 1, 3, 3) と書くと、軸の数がそろいます。",
     "reshape(d, 4, 3, 1) * reshape(eye(3), 1, 3, 3)"),
    ("k: 求める 5\nx = arange(64) / 64", "sin(reshape(k, 5, 1, 1) * x)",
     "x を reshape(x, 1, 1, 64) と書くと、軸の数がそろいます。",
     "sin(reshape(k, 5, 1, 1) * reshape(x, 1, 1, 64))")
])
def test_front_axes_are_told(
    names: str, formula: str, way: str, fixed: str
) -> None:
    """
    軸の数の違う値には, 書いた式をそのまま使える直し方を伝える. そのとおりに直
    した式には, 直す所が残らない
    """
    sentence = first_fault(names, f"a: sum({formula})")
    assert sentence is not None and sentence.endswith(way)
    assert first_fault(names, f"a: sum({fixed})") is None


def test_every_pair_of_data_rows_needs_reshape() -> None:
    """
    データの 1 列とモデルの出力の軸の数の違いは, 件ごとの計算の書き間違いなの
    で, reshape で軸を作った式のほかには, 全ての組の作り方を勧めない
    """
    names, data = "u: モデル x -> 1", {"x": [1], "y": []}
    for formula, told in (("u(x) - y", False),
                          ("reshape(y, -1, 1) - y", True)):
        fault, = read_compose(names, f"a: mean(({formula})^2) + mean(u(x))",
                              None, data).faults
        assert ("全ての組" in fault.sentence) == told
        assert "[:, 0] と書" in fault.sentence


@pytest.mark.parametrize(("size", "way"), [
    ("x", "where(dist(x, x) == 0, 1, 0) と書きます"),
    ("x[:, 0]", "where(dist(x, x) == 0, 1, 0) と書きます"),
    ("count(x > 0)", "where(dist(x, x) == 0, 1, 0) と書きます"),
    ("p", "p (4 x 2) の行の数なら、eye(4) です。"),
    ("sum(p)", "p (4 x 2) の行の数なら、eye(4) です。")
])
def test_size_of_eye_is_a_written_count(size: str, way: str) -> None:
    """
    単位行列の行の数に, データの列や計算した値を渡すと学習の始めに止まるので, 書
    き出す前に伝える. 決まっている数の名前は使える
    """
    names, data = "n: 3\nm = 4\np: 求める 4 x 2", {"x": [1]}
    fault, = read_compose(names, f"a: sum(p^2) * mean(x) + sum(eye({size}))",
                          None, data).faults
    assert fault.sentence.count("行の数を整数で書いてください") == 1
    assert way in fault.sentence
    assert read_compose(
        names, "a: sum(p^2) + sum(eye(n)) + sum(eye(2 * n)) + sum(eye(m))"
        " + sum(where(dist(x, x) == 0, 1, 0))", None, data
    ).faults == []


@pytest.mark.parametrize(("left", "right", "words"), [
    # 並べた行列の数が違う (最後の 2 つの軸は合っている)
    ("7, 4, 4", "64, 4, 1", "左は 7、右は 64 で違います。大きさをそろえて"),
    ("9, 5, 3, 3", "9, 6, 3, 2", "左は 5、右は 6 で違います。大きさをそろえて"),
    ("2, 4, 3, 3", "5, 4, 3, 2", "左は 2、右は 5 で違います。大きさをそろえて"),
    # 軸の数も違い, 足りない軸を足せば計算できる
    ("9, 3, 3", "9, 5, 3, 2",
     "左は 9、右は 5 で違います。A を reshape(A, 9, 1, 3, 3) と書くと、"),
    ("9, 5, 6, 3, 3", "9, 5, 3, 2",
     "左は 6、右は 5 で違います。B を reshape(B, 9, 5, 1, 3, 2) と書くと、")
])
def test_stacked_products_are_told(left: str, right: str, words: str) -> None:
    """
    行列を並べた軸の大きさが違う行列の積は, 学習の始めで止まるので, 画面で伝える.
    足りない軸を足す書き方を出したときは, そのとおりに直すと読める
    """
    names = f"k: 求める 0..1\nA = normal({left})\nB = normal({right})\n"
    term = "a: sum((k * (A @ B))^2)"
    fault, = read_compose(names, term).faults
    assert "は、行列の積 @ で計算できません。行列を並べた軸の" in fault.message
    assert words in fault.message
    found = re.search(r"([AB]) を (reshape\(.+?\)) と書くと", fault.message)
    if found:
        assert read_compose(names, term.replace(*found.groups())).faults == []


@pytest.mark.parametrize(("left", "right"), [
    # 大きさ 1 の軸は広がり, 足りない軸は同じ値を使う
    ("normal(7, 4, 4)", "normal(1, 4, 1)"),
    ("normal(4, 4)", "normal(7, 4, 1)"),
    ("normal(9, 1, 3, 3)", "normal(1, 6, 3, 2)"),
    ("normal(9, 5, 3, 3)", "normal(5, 3, 2)"),
    ("normal(7, 4, 4)", "normal(4)"), ("normal(4)", "normal(7, 4, 2)"),
    # 1 回に渡す件数は, 学習を始めるまで決まらない
    ("reshape(array, -1, 2, 2)", "normal(64, 2, 1)"),
    ("normal(5, 2, 2)", "reshape(array, -1, 2, 2)")
])
def test_products_that_fit_pass(left: str, right: str) -> None:
    """
    広がって計算できる行列の積と, 件数が決まっていない行列の積は, 止めない
    """
    names = f"k: 求める 0..1\nA = {left}\nB = {right}"
    term = "a: sum((k * (A @ B))^2)"
    assert read_compose(names, term, data={"array": [4]}).faults == []


# 3 台の位置と速さを, 2 つの強さで動かす課題
CARTS = "始: [[1, 0], [-0.8, 0.5], [0.5, -1]]\nk: 求める 2\n"

# 縦の並びと横の並びから始めて進める課題と, 1 件ごとに違う強さ
SIDES = "縦: 求める 1 x 5 x 1\n横: 求める 1 x 1 x 7\n"
EACH = "u: 0..1\nk: モデル u -> 1\n強さ = reshape(k, -1, 1, 1)\n"


@pytest.mark.parametrize(("rows", "line", "words"), [
    ("s: 9 回, 始め 始, 次 s + cat(s[:, 1:2], -s @ k, dim=1)", 3,
     "s[:, 1:2] (3 x 1) と -s @ k (3) は、軸の数をそろえてください。"),
    ("押す = -s @ k\ns: 9 回, 始め 始, 次 s + cat(s[:, 1:2], 押す, dim=1)", 4,
     "s[:, 1:2] (3 x 1) と 押す (3) は、軸の数をそろえてください。"),
    ("s: 9 回, 始め 始, 次 s @ ones(3, 3) + sum(k)", 3,
     "s (3 x 2) と ones(3, 3) (3 x 3) は、行列の積 @ で計算できません。"),
    # 一緒に進む, 始めの値が 1 つの数の状態があるとき
    ("A = normal(7, 3, 3)\ns: 9 回, 始め zeros(5, 3, 2), 次 s + sum(k) * A @ s",
     4, "左は 7、右は 5 で違います。"),
    ("s: 9 回, 始め 始, 次 s @ ones(3, 3) + v\n"
     "v: 9 回, 始め 0, 次 v + sum(k)", 3, "行列の積 @ で計算できません。"),
])
def test_misfits_in_loops_are_told(rows: str, line: int, words: str) -> None:
    """
    繰り返しの次の値の式の大きさが合わないと, 状態の大きさも決まらないが, 1 回
    目の計算の食い違いとして伝える
    """
    fault, = read_compose(CARTS + rows, "a: sum(s^2)").faults
    assert (fault.field, fault.line) == ("names", line)
    assert words in fault.message


@pytest.mark.parametrize("row", [
    # 画像を育てる規則と, 立体の広がり方の規則 (途中の量を通しても)
    "a: 求める 1 x 2 x 8 x 8\nA: 求める 4 x 2 x 3 x 3\nB: 求める 2 x 4 x 1 x 1\n"
    "s: 3 回, 始め a, 次 s + conv(relu(conv(s, A)), B)",
    "a: 求める 2 x 6 x 6 x 6\nA: 求める 3 x 3 x 3\n足す = conv(s, A)\n"
    "s: 3 回, 始め a, 次 s + 足す"
])
def test_edges_in_loops_are_told(row: str) -> None:
    """
    繰り返しの中の畳み込みで pad を書き忘れて, 端で小さくなった式には, そのまま
    写せる直し方を伝える. そのとおりに直すと, 直す所が残らない
    """
    fault, = read_compose(row, "a: sum(s[-1]^2)").faults
    assert "conv(s, A) を「conv(s, A, pad=1)」と書くと" in fault.message

    fixed = row.replace("conv(s, A)", "conv(s, A, pad=1)")
    assert read_compose(fixed, "a: sum(s[-1]^2)").faults == []


@pytest.mark.parametrize(("row", "sizes", "words"), [
    ("s: 9 回, 始め ones(6, 6), 次 conv(s, ones(3, 3)) * sum(k)",
     "6 x 6 から 4 x 4", "」と書くと、端で小さくならず、大きさがそろいます。"),
    ("足す = conv(s, ones(3, 3))\n"
     "s: 9 回, 始め ones(6, 6), 次 足す * sum(k)",
     "6 x 6 から 4 x 4", "を「conv(s, ones(3, 3), pad=1)」と書くと"),
    # 幅が偶数のフィルタは, 端に 0 を足しても元の大きさにならない
    ("s: 9 回, 始め ones(6, 6), 次 conv(s, ones(2, 2)) * sum(k)",
     "6 x 6 から 5 x 5", "始めの値と次の値は、同じ大きさにしてください。"),
    ("s: 9 回, 始め ones(6), 次 s[1:] * sum(k)", "6 から 5", "同じ大きさに"),
    ("s: 9 回, 始め 始, 次 s[0] * sum(k)", "3 x 2 から 2", "同じ大きさに"),
    ("s: 9 回, 始め ones(6), 次 sum(s) * sum(k)", "6 から 1 つの数",
     "同じ大きさに"),
    # 1 つだけの軸が広がるのも, 学習の始めに止まる
    ("s: 9 回, 始め ones(6, 1), 次 s + k", "6 x 1 から 6 x 2", "同じ大きさに"),
    ("s: 9 回, 始め ones(6), 次 cat(s, k)", "6 から 8",
     "全ての回の s は、つながなくても残ります。"),
    ("s: 9 回, 始め zeros(1), 次 cat(s, k)", "3 から 5",
     "進めるたびに、s の大きさが変わります")
])
def test_changed_sizes_in_loops_are_told(
    row: str, sizes: str, words: str
) -> None:
    """
    1 回進めると値の大きさが変わる繰り返しは, 学習の始めに止まるので, 書き出す
    前に伝える
    """
    fault, = read_compose(CARTS + row, "a: sum(s[-1]^2) + sum(k)").faults
    assert (fault.field, fault.text) == ("names", row.splitlines()[-1])
    assert f"s の大きさが変わります ({sizes})。" in fault.message
    assert words in fault.message


def test_changed_size_is_told_once() -> None:
    """
    一緒に進む値のうち, 自分の式で大きさが変わるものだけを伝える
    """
    rows = ("s: 9 回, 始め ones(6, 6), 次 conv(s, ones(3, 3))\n"
            "t: 9 回, 始め ones(6, 6), 次 t + s * sum(k)")
    fault, = read_compose(CARTS + rows, "a: sum(t[-1]^2)").faults
    assert fault.text.startswith("s: 9 回")


@pytest.mark.parametrize(("names", "starts"), [
    # 縦の並びと横の並びから始めて, 一緒に進める
    (SIDES + "p: 9 回, 始め 縦, 次 p / (1 + p^2 + q^2)\n"
     "q: 9 回, 始め 横, 次 q / (1 + p^2 + q^2)",
     ("縦 + 横 * 0", "横 + 縦 * 0")),
    # 1 件ごとに違う強さも掛ける. 途中の量を挟んでも, その中の値の名前で書く
    (EACH + SIDES + "倍率 = 1 + 強さ * (p^2 + q^2)\n"
     "p: 9 回, 始め 縦, 次 p / 倍率\nq: 9 回, 始め 横, 次 q / 倍率",
     ("縦 + 強さ * 0 + 横 * 0", "横 + 強さ * 0 + 縦 * 0")),
    # 件数の軸だけが広がる
    (EACH + SIDES + "p: 9 回, 始め 縦, 次 p / (1 + 強さ * p^2)\nq = 横",
     ("縦 + 強さ * 0",)),
    # 番号で選んだ値は, 選んだまま書く. 1 回分を選んだ値では広げない
    ("a: 求める 5 x 2\nb: 求める 9\nq: 求める 5 x 3\n"
     "p: 9 回, 始め a[:, 1:], 次 p + b[step] * q[:, 0:2]",
     ("a[:, 1:] + q[:, 0:2] * 0",))
])
def test_wider_start_is_shown(names: str, starts: tuple[str, ...]) -> None:
    """
    始めの値を次の値の大きさに広げる書き方を, その課題の名前で伝える. そのとお
    りに書くと, 直す所が残らない
    """
    terms = "a: mean(p[-1]^2) + mean(q^2)"
    faults = read_compose(names, terms).faults
    assert len(faults) == len(starts)
    for fault, start in zip(faults, starts):
        assert "回数" not in fault.message
        assert (f"始めの値を「{start}」と書くと、次の値と同じ大きさになります。"
                in fault.message)
        narrow = start.split(" + ")[0]
        names = names.replace(f"始め {narrow},", f"始め {start},")
    assert read_compose(names, terms).faults == []


def test_wider_start_is_told_for_images() -> None:
    """
    画像のリサイズではそろわない食い違いは, 画像の形で変わるものとは分けて, 直
    す所として伝える. 文には, 今の画像の形で分かる大きさを書く
    """
    names = (SIDES + "E: モデル 画像 3 x 5 x 7 -> 1\n"
             "強さ = reshape(E(image), -1, 1, 1)\n"
             "p: 9 回, 始め 縦, 次 p / (1 + 強さ * (p^2 + 横^2))")
    terms, data = "a: mean((p[-1] - image[:, 0])^2)", {"image": [3, 5, 7]}
    reading = read_compose(names, terms, None, data)
    fault, = reading.faults
    assert reading.unfit == []
    assert "(1 x 5 x 1 から 件数 x 5 x 7)" in fault.message

    fixed = names.replace("始め 縦", "始め 縦 + 強さ * 0 + 横 * 0")
    assert "「縦 + 強さ * 0 + 横 * 0」" in fault.message
    assert read_compose(fixed, terms, None, data).faults == []


@pytest.mark.parametrize("row", [
    "s: 9 回, 始め 始, 次 s + cat(s[:, 1:2], -s @ reshape(k, 2, 1), dim=1)",
    # 1 つの数から広がる値 (一緒に進む値を通しても), 1 個の並びから広がる値
    "s: 9 回, 始め 0, 次 s + k", "s: 9 回, 始め zeros(1), 次 s + k",
    "s: 9 回, 始め 0, 次 s + t\nt: 9 回, 始め 0, 次 t + k",
    # 端に 0 を足した畳み込みと, 古い値を外して新しい値を足す並び
    "s: 9 回, 始め ones(6, 6), 次 conv(s, ones(3, 3), pad=1) * sum(k)",
    "s: 9 回, 始め zeros(4), 次 cat(s[2:], k)",
    # 互いの値を使う, 回数の違う繰り返し
    "s: 4 回, 始め zeros(3), 次 s + b[-1]\nb: 3 回, 始め s, 次 b * sum(k)"
])
def test_right_loops_are_accepted(row: str) -> None:
    """
    大きさの合う繰り返しは, 始めの値が次の値に合わせて広がるものも止めない
    """
    assert read_compose(CARTS + row, "a: sum(s[-1]^2) + sum(k)").faults == []


def test_listed_inputs_are_told() -> None:
    """
    モデルに渡す値を [ ] で 1 つにまとめた式には, 並べて渡す書き方を伝える
    """
    names = "x, t: 0..1\nu: モデル x, t -> 1"
    sentence = first_fault(names, "a: mean(u([x, 2 * t])^2)")
    assert sentence is not None and "u(x, 2 * t) と書いてください" in sentence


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


@pytest.mark.parametrize(("names", "formula", "words"), [
    ("p: 求める 2", "Epoch * sum(p^2)",
     "Epoch という名前がありません。学習の進み具合は、progress"),
    ("p: 求める 2\nβ: 0 から 1 へ少しずつ増やす", "β * sum(p^2)",
     "始めの 3 割で 0 から 1 に増え、その後は 1 のままです。"),
    ("p: 求める 2\nprogress: 0.5", "sum(p^2)",
     "progress は、いつでも使える名前として決まっています。"),
    # 学習の前に 1 回だけ計算する式
    ("p: 求める 2\nβ: 1 + progress", "β * sum(p^2)",
     "「β = 1 + progress」のように書きます。"),
    ("p: 求める 2, 始め zeros(2) + progress", "sum(p^2)",
     "progress は、学習の間に変わる値です。"),
    ("p: 求める 2", "sum(q^2)", "使える名前: p、progress (学習の進み具合)。"),
    ("p: 求める 2", "progress", "学ぶもの (p) を使っていない"),
])
def test_progress_is_told(names: str, formula: str, words: str) -> None:
    """
    学習の進み具合で変わる値は, 書き方を伝える. 学習の前に決まる値には使えな
    い
    """
    sentence = first_fault(names, f"a: {formula}")
    assert sentence is not None and words in sentence


@pytest.mark.parametrize(("line", "formula", "example"), [
    ("π: モデル x -> 1", "mean(π(x)^2)", "pi_1: モデル x -> 1"),
    ("π: 求める 3", "sum(π^2)", "pi_1: 求める 3"),
    ("π_old: モデル x -> 1", "mean(π_old(x)^2)", "pi_old: モデル x -> 1"),
])
def test_pi_as_a_name_is_told(line: str, formula: str, example: str) -> None:
    """
    式の π は円周率として読むので, 名前を付けた行で, 別の名前にするように伝え
    る. 式の中の円周率は止めない
    """
    names = "x: 0..1\n"
    fault = read_compose(names + line, f"a: {formula}").faults[0]
    assert (fault.field, fault.line) == ("names", 2)
    assert fault.message.startswith("π は、円周率として読むので、")
    assert fault.example == example
    assert read_compose(
        f"{names}k: 求める\n波 = k * sin(2 * π * x)", "a: mean((波 - x)^2)"
    ).faults == []


def test_progress_can_be_used_everywhere() -> None:
    """
    学習の進み具合は, 途中の量, 繰り返し, 小さくする式, 守る条件, 確認に使う
    値で使える
    """
    reading = read_compose(
        "p: 求める 3\nβ = min(1, progress / 0.3)\n"
        "x: 3 回, 始め 0, 次 x + β * p[step]",
        "a: progress * sum(p^2)\nb: x[-1] = progress", "c: progress * x[-1]"
    )
    assert reading.faults == []


@pytest.mark.parametrize("body", [
    "einsum('ij,jk->ik', A, A)", 'einsum("ij, jk → ik", A, A)',
    "einsum(’ij,jk->ik’, A, A)"
])
def test_arrow_of_einsum_is_not_a_model(body: str) -> None:
    """
    einsum の矢印を, モデルの行の矢印と読み違えない
    """
    reading = read_compose(f"A: 求める 3 x 3\nB = {body}", "a: sum(B)")
    assert reading.faults == [] and list(reading.values) == ["B"]


@pytest.mark.parametrize(("body", "words"), [
    ("p[:, None]", "軸を足すには、reshape(x, -1, 1) のように"),
    ("cat([p, q])", "[ ] や ( ) で囲まずに cat(p, q) と書いて"),
    ("(A + 1).sum()", "x.sum() なら sum(x) のように書きます。"),
    ("scatter_mean(p, p, 3)", "sum_at(A, i, 4) / max(1, sum_at("),
])
def test_ways_of_libraries_are_told(body: str, words: str) -> None:
    """
    NumPy と PyTorch での書き方は, この画面での書き方を伝える
    """
    sentence = first_fault(f"A: 求める 3 x 3\np: 求める 3\nB = {body}",
                           "a: sum(B)")
    assert sentence is not None and words in sentence


def test_joined_columns_need_dim() -> None:
    """
    座標を dim なしでつないでモデルに渡すと, モデルの行でなく dim を直す
    """
    names = "x, t: 0..1\nu: モデル 2 -> 1"
    sentence = first_fault(names, "a: mean(u(cat(x, t))^2)")
    assert sentence is not None
    assert "「cat(x, t, dim=1)」と書くと、1 件ごとに並びます。" in sentence
    assert first_fault(names, "a: mean(u(cat(x, t, dim=1))^2)") is None


# モデルが受け取る大きさ, 1 件ごとに並んでいない値を渡す式, 直す所の文の言葉, 文
# に出る直し方
LINED = [
    ("2", "w(stack(x, z))", "stack(x, z) は、先頭に新しい軸を作るので、値が 1 "
     "件ごとに並びません。", "cat(x, z, dim=1)"),
    ("2", "w(stack(x, z, dim=-3))", "値が 1 件ごとに並びません。",
     "cat(x, z, dim=1)"),
    ("2", "w(stack(x, z, dim=1))", "stack(x, z, dim=1) の 1 件の大きさは 2 x 1 "
     "です。", "cat(x, z, dim=1)"),
    ("2", "w(cat(x, z, dim=0))", "件数が増える向きに値をつなぎます。",
     "cat(x, z, dim=1)"),
    ("4", "w(stack(位置^2, 速さ))", "値が 1 件ごとに並びません。",
     "cat(位置 ^ 2, 速さ, dim=1)"),

    # 1 列を選んだ値は, つなぐ軸が無い
    ("2", "w(stack(x[:, 0], z[:, 0]))", "値が 1 件ごとに並びません。",
     "stack(x[:, 0], z[:, 0], dim=1)"),
    ("2 x 1", "w(stack(x, z))", "値が 1 件ごとに並びません。",
     "stack(x, z, dim=1)"),

    # 時刻ごとの値と画像
    ("50 x 2", "w(stack(波, 揺れ))", "値が 1 件ごとに並びません。",
     "cat(波, 揺れ, dim=2)"),
    ("画像 6 x 32 x 32", "w(cat(前, 後))", "件数が増える向きに値をつなぎます。",
     "cat(前, 後, dim=1)"),
]
SIZES = {"x": [1], "z": [1], "位置": [2], "速さ": [2], "波": [50, 1],
         "揺れ": [50, 1], "前": [3, 32, 32], "後": [3, 32, 32]}


@pytest.mark.parametrize(("size", "formula", "words", "fixed"), LINED)
def test_values_are_lined_by_rows(
    size: str, formula: str, words: str, fixed: str
) -> None:
    """
    1 件ごとに並んでいない値をモデルに渡すと, モデルの行でなく並べ方の直し方を
    伝え, そのとおりに直すと直す所が無くなる. 途中の量にした式でも同じ
    """
    names = f"w: モデル {size} -> 1"
    given = formula[2:-1]
    for lines, terms, shown in [
        (names, f"a: mean({formula}^2)", fixed),
        (f"{names}\nv = {given}", "a: mean(w(v)^2)", f"v = {fixed}"),
    ]:
        fault, = read_compose(lines, terms, None, SIZES).faults
        assert words in fault.message and fault.example == ""
        assert f"「{shown}」と書くと、1 件" in fault.message
        assert read_compose(lines.replace(given, fixed),
                            terms.replace(given, fixed), None,
                            SIZES).faults == []


@pytest.mark.parametrize(("size", "formula"), [
    # 並べた値のどちらにも同じモデルを当てる式
    ("1", "w(stack(x, z))"), ("1", "w(cat(x, z))"), ("2", "w(cat(位置, 速さ))"),
    # 書いた大きさのとおりに並べた値と, 全ての件を 1 つにまとめた値
    ("2 x 1", "w(stack(x, z, dim=1))"), ("40 x 1", "w(stack(x, z))"),
    ("画像 3 x 32 x 32", "w(cat(前, 後))"),
])
def test_lined_values_are_accepted(size: str, formula: str) -> None:
    """
    書いた大きさに合う並べ方には, 並べ方の直し方を出さない
    """
    reading = read_compose(f"w: モデル {size} -> 1", f"a: mean({formula}^2)",
                           None, SIZES)
    assert reading.faults == []


def test_stacked_values_are_lined_before_the_size() -> None:
    """
    stack で並べ, 受け取る数も違うときは, 並べ方, モデルの行の順に伝える
    """
    names, data = "w: モデル 2 -> 1", {"x": [1], "y": [1], "z": [1]}
    fault, = read_compose(names, "a: mean(w(stack(x, y, z))^2)", None,
                          data).faults
    assert "「cat(x, y, z, dim=1)」と書くと、1 件ごとに" in fault.message
    fault, = read_compose(names, "a: mean(w(cat(x, y, z, dim=1))^2)", None,
                          data).faults
    assert fault.example == "w: モデル 3 -> 1"


def test_open_einsum_is_not_a_model() -> None:
    """
    括弧を閉じ忘れた einsum は, モデルの行でなく括弧の足りない式として読む
    """
    sentence = first_fault("A: 求める 3 x 3\nB = einsum('ij,jk->ik', A, A",
                           "a: sum(B)")
    assert sentence is not None and "括弧「)」が 1 つ足りません。" in sentence


def test_unquoted_einsum_is_told() -> None:
    """
    軸の名前を ' ' で囲んでいない einsum は, 囲むように伝える
    """
    sentence = first_fault("A: 求める 3 x 3\nB = einsum(ij,jk->ik, A, A)",
                           "a: sum(B)")
    assert sentence is not None and "' で囲みます。" in sentence
