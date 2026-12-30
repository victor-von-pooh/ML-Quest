# 役割「式で組み立てる」の, resample で値を取り出す場所の書き方. 場所は画素の番号な
# ので, ほかの道具で使う -1 から 1 の座標を渡すと, 止まらずに, 左上の角だけを読んだ
# まま学習が終わる
import ast
import itertools
import operator
from typing import NamedTuple, Optional

from ml_quest.compose_begin import written
from ml_quest.compose_fit import value_text
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_syntax import constant_number

# 座標とみなす値の範囲と, これより多い値のある軸だけを確かめる数 (少なければ, 端の
# 値だけを読む式も正しい)
LOWEST, HIGHEST, FEWEST = -1, 1, 3

# 値の範囲が決まっている関数
BOUNDED = {"tanh": (-1, 1), "sin": (-1, 1), "cos": (-1, 1), "sigmoid": (0, 1)}

# 範囲を変えない関数 (大きさや並びだけを変える)
KEPT = ("reshape", "transpose", "roll", "stop")

# 範囲どうしの計算
WORKS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}

# 番号の軸の数から, 並べる順
ORDERS = {2: "縦、横", 3: "奥行き、縦、横"}


class Span(NamedTuple):
    """
    値の範囲

    Attributes
    ----------
    low: float
        最小
    high: float
        最大
    points: int
        範囲を等しい間隔で分けた点の数 (間隔の決まらない値なら 0)
    text: str
        範囲の分かる式
    """
    low: float
    high: float
    points: int
    text: str


def corner_message(shapes: Shapes, tree: ast.expr) -> str:
    """
    resample の場所に, 画素の番号でなく -1 から 1 の座標を渡していることを伝える
    関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        確認を求める文 (番号を渡しているか, 範囲が分からなければ空)
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.func.id != "resample":
            continue
        sizes, places = map(shapes.tree, node.args)
        axes = places[-1] if places else None
        if not sizes or not isinstance(axes, int) or axes > len(sizes):
            continue
        spans, grid = spans_of(shapes, node.args[1], axes), sizes[-axes:]
        found = [(span, size) for span, size in zip(spans, grid)
                 if span is not None and is_corner(span, grid)]
        if not found:
            continue
        ways = "、".join(dict.fromkeys(
            f"{span.text} を {numbered(span, size, grid)}"
            for span, size in found
        ))
        order = f"き、{ORDERS[axes]}の順に並べて" if axes in ORDERS else "いて"
        corner = "左上の角" if len(found) == axes == 2 else "端"
        span = found[0][0]
        message = (
            f"resample の場所は、{span.low:g} から {span.high:g} の座標ではなく"
            "、0 から数えた番号で書きます。このままだと、"
            f"{value_text(node.args[0], sizes)} の{corner}の値だけを取り出しま"
            f"す。全体から取り出すなら、{ways} と書{order}ください。"
        )
        return message

    return ""


def is_corner(span: Span, grid: list) -> bool:
    """
    範囲が座標のもので, 並びの端の値しか読まないかを返す関数

    決まった場所の近くだけを読む式 (場所 + linspace(-1, 1, 3)) は正しいので, 等し
    い間隔の点は, 並びの数以上のときだけを座標とみなす

    Parameters
    ----------
    span: Span
        場所の範囲
    grid: list
        番号で選ぶ軸の大きさ

    Returns
    ----------
    corner: bool
        端の値しか読まないなら True (大きさが分からなければ False)
    """
    fewest = min(grid) if all(isinstance(size, int) for size in grid) else 0
    corner = fewest > FEWEST and (
        LOWEST <= span.low < span.high <= HIGHEST
        and (not span.points or span.points >= fewest)
    )

    return corner


def numbered(span: Span, size: int, grid: list) -> str:
    """
    座標を, 並びの番号に直した式を返す関数

    Parameters
    ----------
    span: Span
        座標の範囲
    size: int
        その座標で番号を選ぶ軸の大きさ
    grid: list
        番号で選ぶ軸の大きさ

    Returns
    ----------
    text: str
        例: linspace(0, 31, 32)
    """
    # 縦と横を逆に並べた式では, 点の数の方が, 書いた人の考えた軸の大きさ
    size = span.points if span.points in grid else size
    last, width = size - 1, span.high - span.low
    if span.points:
        text = f"linspace(0, {last}, {span.points})"
    else:
        moved = span.text if span.low == 0 else (
            f"({span.text} {'+' if span.low < 0 else '-'} {abs(span.low):g})"
        )
        text = f"{moved} * {last}" if width == 1 else (
            f"{moved} * {last} / {width:g}"
        )

    return text


def spans_of(
    shapes: Shapes, node: ast.AST, axes: int
) -> list[Optional[Span]]:
    """
    取り出す場所の式から, 番号の軸ごとの範囲を求める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        場所の式
    axes: int
        番号の軸の数

    Returns
    ----------
    spans: list[Optional[Span]]
        軸ごとの範囲 (分からなければ None)
    """
    while isinstance(node, ast.Name) and node.id in shapes.book.rows:
        node = shapes.book.rows[node.id]
    name = node.func.id if isinstance(node, ast.Call) else ""
    inner = node.value if isinstance(node, ast.Subscript) else (
        node.args[0] if name in KEPT else node.args[1]
        if name == "einsum" and is_turned(node) else None
    )
    parts = node.elts if isinstance(node, ast.List) else (
        node.args if name in ("stack", "cat") else []
    )
    if parts:
        # 縦と横を並べた式は, 並べた順に 1 つずつ. ほかの並べ方は確かめない
        spans = [spans_of(shapes, part, 1)[0] for part in parts] if (
            len(parts) == axes
        ) else [None] * axes
    elif inner is not None:
        spans = spans_of(shapes, inner, axes)
    elif isinstance(node, ast.BinOp):
        spans = [
            joined_span(node, left, right) for left, right in zip(
                spans_of(shapes, node.left, axes),
                spans_of(shapes, node.right, axes)
            )
        ]
    else:
        spans = [leaf_span(shapes, node)] * axes

    return spans


def is_turned(node: ast.Call) -> bool:
    """
    einsum が, 1 つの値の軸を並べ替えるだけかを返す関数

    Parameters
    ----------
    node: ast.Call
        einsum の呼び出し

    Returns
    ----------
    turned: bool
        並べ替えるだけなら True
    """
    before, after = node.args[0].value.replace(" ", "").split("->")
    turned = len(node.args) == 2 and sorted(before) == sorted(after)

    return turned


def leaf_span(shapes: Shapes, node: ast.AST) -> Optional[Span]:
    """
    数か, 範囲の決まっている関数の値の範囲を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式

    Returns
    ----------
    span: Optional[Span]
        範囲 (分からなければ None)
    """
    number, span = scalar(shapes, node), None
    name = node.func.id if isinstance(node, ast.Call) else ""
    given = node.args if name else []
    if number is not None:
        span = Span(number, number, 0, written(node))
    elif name in BOUNDED:
        span = Span(*BOUNDED[name], 0, written(node))
    elif name == "arange" and len(given) == 1:
        points = shapes.count(given[0])
        span = Span(0, points - 1, points, written(node)) if points else None
    elif name in ("linspace", "clip") and len(given) == 3:
        ends = given[:2] if name == "linspace" else given[1:]
        points = shapes.count(given[2]) if name == "linspace" else 0
        low, high = (scalar(shapes, end) for end in ends)
        if None not in (low, high, points):
            span = Span(min(low, high), max(low, high), points, written(node))

    return span


def scalar(shapes: Shapes, node: ast.AST) -> Optional[float]:
    """
    書いた数か, 名前を付けた 1 つの数を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式

    Returns
    ----------
    number: Optional[float]
        数 (ほかの式なら None)
    """
    number = shapes.reading.constants.get(node.id) if isinstance(
        node, ast.Name
    ) else constant_number(node)
    number = number if type(number) in (int, float) else None

    return number


def joined_span(
    node: ast.BinOp, left: Optional[Span], right: Optional[Span]
) -> Optional[Span]:
    """
    2 つの値を計算した範囲を返す関数

    等しい間隔の点に, モデルが出すずれを足した場所は, 点の範囲とみなす

    Parameters
    ----------
    node: ast.BinOp
        計算
    left: Optional[Span]
        左の値の範囲 (分からなければ None)
    right: Optional[Span]
        右の値の範囲

    Returns
    ----------
    span: Optional[Span]
        範囲 (分からなければ None)
    """
    adds = isinstance(node.op, (ast.Add, ast.Sub))
    known = [item for item in (left, right) if item is not None]
    zeros = [item is not None and item[:2] == (0, 0) for item in (left, right)]
    if adds and zeros[1]:
        # 大きさをそろえるために足した, 0 * ずれ
        return left
    if any(zeros) and isinstance(node.op, ast.Mult):
        return Span(0, 0, 0, "0")
    if adds and len(known) == 1:
        span = known[0] if known[0].points and (
            left is not None or isinstance(node.op, ast.Add)
        ) else None
        return span
    divided = isinstance(node.op, ast.Div) and len(known) == 2 and (
        right.low == right.high != 0
    )
    if len(known) < 2 or not divided and type(node.op) not in WORKS:
        return None
    work = operator.truediv if divided else WORKS[type(node.op)]
    ends = [work(*pair) for pair in itertools.product(left[:2], right[:2])]
    span = Span(min(ends), max(ends), max(left.points, right.points),
                written(node))

    return span
