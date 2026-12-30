# 役割「式で組み立てる」の, 件の数が違う値どうしの計算を見つける部分. P[1:] * P の
# ように片方だけから件を選んだ式は, 1 度に計算する件の数がいくつでも計算できないが,
# 件数の軸の大きさは決まらないので, ほかの食い違いと同じ見方では見つからない
import ast
import itertools
from typing import Iterator, NamedTuple, Optional

from ml_quest.compose_begin import written
from ml_quest.compose_fit import (
    ALIGN_HINT, PAIRED, UNEVEN, crosses_rows, is_mixed, kept_hint,
    written_trees
)
from ml_quest.compose_kinds import plain_text
from ml_quest.compose_lines import Fault
from ml_quest.compose_shapes import ROWS, SAME_SIZE, Shapes, Size
from ml_quest.compose_sized import CountedShapes, SingleShapes

# 渡した値を, 位置ごとに計算する関数
SPREAD = (*SAME_SIZE, *PAIRED, "max", "min", "bce", "kl", "gauss_kl")

# 「件数 - 3」のように書く, 件数との差の上限
MOST_LESS = 100


class DividedShapes(CountedShapes):
    # 件の数を, 1 から 16 のどの数でも割れる数とみなす部分. P[::2] と P[1::2] のよう
    # に, 件の数しだいでそろう組を見分ける
    rows = 720_720


# 件の数の決め方. 終わりの 1 件は, 大きさが件の数で変わるかを見るのに使う
WAYS = (CountedShapes, DividedShapes, SingleShapes)


class Facing(NamedTuple):
    """
    同じ大きさでなければ計算できない, 2 つの軸

    Attributes
    ----------
    parts: tuple[ast.expr, ast.expr]
        一緒に計算する 2 つの値
    axes: tuple[int, int]
        それぞれの, そろえる軸の番号
    """

    parts: tuple[ast.expr, ast.expr]
    axes: tuple[int, int]


def uneven_rows(shapes: Shapes) -> list[Fault]:
    """
    件の数が違う値どうしを計算する式を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    found: list[Fault]
        行ごとに 1 つまでの直す所 (無ければ空)
    """
    found: dict[tuple[str, str], Fault] = {}
    ways: dict[Optional[str], list[CountedShapes]] = {}
    for place, name, tree, sizes, _ in written_trees(shapes):
        # 同じ場所の式は, 名前ごとの大きさを 1 度だけ求める
        if sizes.place not in ways:
            ways[sizes.place] = [recounted(sizes, way) for way in WAYS]
        message = uneven_message(ways[sizes.place], tree)
        if message:
            number, shown = shapes.reading.lines[(place, name)]
            found.setdefault(
                (place, name), Fault(place, number, shown, message)
            )

    return list(found.values())


def uneven_message(counted: list[CountedShapes], tree: ast.AST) -> str:
    """
    1 つの式の中で, 件の数が違う値どうしを計算する所の文を返す関数

    Parameters
    ----------
    counted: list[CountedShapes]
        WAYS の順の, 名前ごとの大きさ
    tree: ast.AST
        式の構文木

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    for node in reversed(list(ast.walk(tree))):
        for parts, axes in facings(counted[0], node):
            sizes = [[size_at(kind, part, axis) for kind in counted]
                     for part, axis in zip(parts, axes)]
            if is_uneven(*sizes):
                shown = " と ".join(
                    plain_text(counted[0].reading, written(part))
                    + count_text(size[0]) for part, size in zip(parts, sizes)
                )
                return (f"{shown} は、件の数が違うので計算できません。どちらも同"
                        "じ数の件を選んでください。")
        message = crossed_message(counted, node)
        if message:
            return message

    return ""


def crossed_message(counted: list[CountedShapes], node: ast.AST) -> str:
    """
    軸の数の違う計算で, 件の並ぶ軸がそろわないことの文を返す関数

    P[1:, None] * P は全ての件の組になり, P[1:, 0] * P は件と列を掛け合わせる. 件を
    選んだ後の数が分からないので, ほかの見方では見つからない

    Parameters
    ----------
    counted: list[CountedShapes]
        WAYS の順の, 名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    message: str
        直す所の文 (そろうか, 足し引きや掛け算でなければ空)
    """
    spreads = isinstance(node, ast.BinOp) and not isinstance(
        node.op, ast.MatMult
    )
    pair = [node.left, node.right] if spreads else []
    ways = [[kind.tree(part) for kind in counted] for part in pair]
    if not pair or any(None in sizes or None in itertools.chain(*sizes)
                       for sizes in ways):
        return ""

    # 件の数で変わる軸を, 件数の軸と同じ印に替えて, 並び方だけを比べる
    marked = [[ROWS if len({*axes}) > 1 else axes[0] for axes in zip(*sizes)]
              for sizes in ways]
    if crosses_rows(*marked) or crosses_rows(*reversed(marked)):
        cause = "件の並ぶ軸の場所が違うので計算できません。"
    elif is_mixed(*(sizes[0] for sizes in ways)):
        cause = UNEVEN
    else:
        return ""
    shown = " と ".join(plain_text(counted[0].reading, written(part))
                        for part in pair)
    hint = kept_hint(counted[0], pair, [sizes[0] for sizes in ways], False)
    message = f"{shown} は、{cause}{hint or ALIGN_HINT}"

    return message


def recounted(shapes: Shapes, sizing: type[CountedShapes]) -> CountedShapes:
    """
    同じ場所の式の大きさを, 件の数を決めて求めるものを作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    sizing: type[CountedShapes]
        件の数を決めたもの

    Returns
    ----------
    counted: CountedShapes
        名前ごとの大きさ. 繰り返しの状態は, 元と同じ大きさから始める
    """
    counted = sizing(shapes.reading, shapes.data, shapes.place)
    states = [name for loop in shapes.book.loops.values()
              if loop.name == shapes.place for name in loop.starts]
    counted.found.update({name: counted.counted(shapes.named(name))
                          for name in states})

    return counted


def facings(shapes: Shapes, node: ast.AST) -> Iterator[Facing]:
    """
    式の部分の計算で, 同じ大きさでなければならない軸の組を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式の部分

    Yields
    ----------
    facing: Facing
        軸の組
    """
    name = node.func.id if isinstance(node, ast.Call) else ""
    if isinstance(node, ast.BinOp):
        parts = [node.left, node.right]
    elif isinstance(node, ast.Compare):
        parts = [node.left, *node.comparators]
    elif name in (*SPREAD, "cat", "stack", "ce", *shapes.reading.models):
        parts = node.args
    else:
        parts = []
    dim = next((item.value for item in getattr(node, "keywords", [])
                if item.arg == "dim"), None)
    joined = shapes.count(dim, signed=True) if name == "cat" and (
        dim is not None
    ) else None
    for pair in itertools.combinations(parts, 2):
        sizes = [shapes.tree(part) for part in pair]
        few = min(len(size or []) for size in sizes)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            axes = [(-1, -min(len(sizes[1] or []), 2))]
        elif name == "ce" or name in shapes.reading.models:
            axes = [(0, 0)]
        else:
            axes = [(-index, -index) for index in range(1, few + 1)
                    if name != "cat" or joined not in (None, -index,
                                                       few - index)]
        yield from (Facing(pair, item) for item in axes if few)


def size_at(shapes: Shapes, node: ast.expr, axis: int) -> Size:
    """
    値の 1 つの軸の大きさを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        値の式
    axis: int
        軸の番号

    Returns
    ----------
    size: Size
        大きさ (分からなければ None)
    """
    sizes = shapes.tree(node) or []
    size = sizes[axis] if -len(sizes) <= axis < len(sizes) else None

    return size


def is_uneven(first: list[Size], second: list[Size]) -> bool:
    """
    2 つの軸の大きさが, 件の数がいくつでもそろわないかを返す関数

    数の決まった軸は, 件の数がその数のときにそろうので除く

    Parameters
    ----------
    first: list[Size]
        1 つ目の軸の, WAYS の順の大きさ
    second: list[Size]
        2 つ目の軸の大きさ

    Returns
    ----------
    uneven: bool
        どちらも件の数で変わる大きさで, 件が多いときにそろわなければ True
    """
    varied = None not in (*first, *second) and all(
        len({*sizes}) > 1 for sizes in (first, second)
    )
    uneven = varied and all(
        one != other and 1 not in (one, other)
        for one, other in zip(first[:-1], second[:-1])
    )

    return uneven


def count_text(size: Size) -> str:
    """
    件の数で変わる軸の大きさの, 画面の文を返す関数

    Parameters
    ----------
    size: Size
        CountedShapes での大きさ

    Returns
    ----------
    text: str
        文. 例: (件数), (件数 - 1), (多くて 5 件). 短く書けなければ空
    """
    less = CountedShapes.rows - size
    if less == 0:
        text = " (件数)"
    elif 0 < less <= MOST_LESS:
        text = f" (件数 - {less})"
    elif 0 <= size <= MOST_LESS:
        text = f" (多くて {size} 件)"
    else:
        text = ""

    return text
