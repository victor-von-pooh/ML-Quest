# 役割「式で組み立てる」の, 件の数が違う値どうしの計算を見つける部分. P[1:] * P の
# ように片方だけから件を選んだ式は, 1 度に計算する件の数がいくつでも計算できないが,
# 件数の軸の大きさは決まらないので, ほかの食い違いと同じ見方では見つからない
import ast
import itertools
from typing import Iterator, NamedTuple, Optional, Sequence

from ml_quest.compose_begin import written
from ml_quest.compose_fit import (
    ALIGN_HINT, PAIRED, UNEVEN, crosses_rows, is_mixed, kept_hint,
    written_trees
)
from ml_quest.compose_kinds import plain_text
from ml_quest.compose_lines import Fault
from ml_quest.compose_shapes import (
    GROUPED, ROWS, SAME_SIZE, Shapes, Size, spread
)
from ml_quest.compose_sized import CountedShapes, SingleShapes
from ml_quest.formula_syntax import formula_names

# 渡した値を, 位置ごとに計算する関数
SPREAD = (*SAME_SIZE, "max", "min")

# 始めの 2 つの値を, 長さ 1 の軸も広げずに, 同じ大きさで渡す関数
EQUAL = (*PAIRED, "bce", "kl", "gauss_kl", "nce", "cosine")

# 件ごとの値と, 件ごとの番号か答えを組にする関数
LABELED = ("ce", "logp", "lstsq")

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
    strict: bool = False
        長さ 1 の軸も広げないか
    """

    parts: tuple[ast.expr, ast.expr]
    axes: tuple[int, int]
    strict: bool = False


def uneven_rows(shapes: Shapes, single: bool = True) -> list[Fault]:
    """
    件の数が違う値どうしを計算する式を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    single: bool = True
        データが 1 件の課題でだけ計算できる式を, 除くか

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
        message = uneven_message(ways[sizes.place], tree, single)
        if message:
            number, shown = shapes.reading.lines[(place, name)]
            found.setdefault(
                (place, name), Fault(place, number, shown, message)
            )

    return list(found.values())


def uneven_message(
    counted: list[CountedShapes], tree: ast.AST, single: bool = True
) -> str:
    """
    1 つの式の中で, 件の数が違う値どうしを計算する所の文を返す関数

    Parameters
    ----------
    counted: list[CountedShapes]
        WAYS の順の, 名前ごとの大きさ
    tree: ast.AST
        式の構文木
    single: bool = True
        データが 1 件の課題でだけ計算できる式を, 除くか

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    for node in reversed(list(ast.walk(tree))):
        for parts, axes, strict in facings(counted[0], node):
            sizes = [[size_at(kind, part, axis) for kind in counted]
                     for part, axis in zip(parts, axes)]
            if is_uneven(*sizes, strict) and not (
                single and strict and fits_single(counted[0], parts, sizes)
            ):
                shown = " と ".join(
                    plain_text(counted[0].reading, written(part))
                    + count_text(size) for part, size in zip(parts, sizes)
                )
                wide = stretched_hint(counted, parts) if strict else ""
                return (f"{shown} は、件の数が違うので計算できません。どちらも同"
                        f"じ数の件を選んでください。{wide}")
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
        直す所の文 (そろうか, 足し引きや掛け算, 同じ大きさの値を渡す関数でなけれ
        ば空)
    """
    strict = isinstance(node, ast.Call) and node.func.id in EQUAL
    spreads = isinstance(node, ast.BinOp) and not isinstance(
        node.op, ast.MatMult
    )
    pair = node.args[:2] if strict else (
        [node.left, node.right] if spreads else []
    )
    ways = [[kind.tree(part) for kind in counted] for part in pair]
    if not pair or any(None in sizes or None in itertools.chain(*sizes)
                       for sizes in ways):
        return ""

    # 1 つの数は, どの大きさの値とも比べられる
    unlike = strict and all(sizes[0] for sizes in ways) and (
        len(ways[0][0]) != len(ways[1][0])
    )

    # 件の数で変わる軸を, 件数の軸と同じ印に替えて, 並び方だけを比べる
    marked = [[ROWS if len({*axes}) > 1 else axes[0] for axes in zip(*sizes)]
              for sizes in ways]
    if crosses_rows(*marked) or crosses_rows(*reversed(marked)):
        cause = "件の並ぶ軸の場所が違うので計算できません。"
    elif unlike or is_mixed(*(sizes[0] for sizes in ways)):
        cause = UNEVEN
    else:
        return ""
    shown = " と ".join(plain_text(counted[0].reading, written(part))
                        for part in pair)
    hint = kept_hint(counted[0], pair, [sizes[0] for sizes in ways], strict)
    if strict and not hint:
        hint = stretched_hint(counted, pair)
    message = f"{shown} は、{cause}{hint or ALIGN_HINT}"

    return message


def stretched_hint(
    counted: list[CountedShapes], parts: Sequence[ast.expr]
) -> str:
    """
    広げずに同じ大きさで渡す計算で, 片方を広げて渡す書き方の文を返す関数

    mse(P[1:], P[:1]) は, 1 件を全ての件と比べるつもりのことがある. PyTorch は警告を
    出して広げるが, 学習で使う mse は止まる

    Parameters
    ----------
    counted: list[CountedShapes]
        WAYS の順の, 名前ごとの大きさ
    parts: Sequence[ast.expr]
        2 つの値

    Returns
    ----------
    hint: str
        書き方の文 (片方を広げても, もう片方の大きさにならなければ空)
    """
    for few, wide in itertools.permutations(parts, 2):
        sizes = [(kind.tree(few), kind.tree(wide)) for kind in counted]
        if not all(first and second and spread(first, second) == second
                   for first, second in sizes[:-1]):
            continue
        short, long = (plain_text(counted[0].reading, written(part))
                       for part in (few, wide))
        zero = long if isinstance(
            wide, (ast.Name, ast.Call, ast.Subscript)
        ) else f"({long})"
        hint = (f"{short} を広げて計算するつもりなら、{short} を「{short} + 0 * {zero}"
                "」と書いてください。")
        return hint

    return ""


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
    elif name in EQUAL:
        parts = node.args[:2]
    elif name in (*SPREAD, *LABELED, *GROUPED, "cat", "stack",
                  *shapes.reading.models):
        parts = node.args
    else:
        parts = []
    dim = next((item.value for item in getattr(node, "keywords", [])
                if item.arg == "dim"), None)
    axis = 0 if dim is None else shapes.count(dim, signed=True)
    joined = None if dim is None or name != "cat" else axis
    for pair in itertools.combinations(parts, 2):
        sizes = [shapes.tree(part) for part in pair]
        few = min(len(size or []) for size in sizes)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            axes = [(-1, -min(len(sizes[1] or []), 2))]
        elif name in LABELED or name in shapes.reading.models:
            axes = [(0, 0)]
        elif name in GROUPED:
            axes = [] if axis is None else [(axis, 0)]
        else:
            axes = [(-index, -index) for index in range(1, few + 1)
                    if name != "cat" or joined not in (None, -index,
                                                       few - index)]

        # 同じ大きさで渡す関数の, 軸の数の違いは, 後で別に見る
        strict = name in EQUAL
        if few and not (strict and len(sizes[0]) != len(sizes[1])):
            yield from (Facing(pair, item, strict) for item in axes)
    if name == "einsum":
        yield from lettered(node)


def lettered(node: ast.Call) -> Iterator[Facing]:
    """
    einsum の, 同じ文字を付けた軸の組を返す関数

    Parameters
    ----------
    node: ast.Call
        einsum の呼び出し

    Yields
    ----------
    facing: Facing
        軸の組
    """
    terms = node.args[0].value.replace(" ", "").split("->")[0].split(",")
    placed = [(letter, part, index)
              for term, part in zip(terms, node.args[1:])
              for index, letter in enumerate(term)]
    for (letter, part, index), (other, facing, axis) in (
        itertools.combinations(placed, 2)
    ):
        if letter == other:
            yield Facing((part, facing), (index, axis), True)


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


def is_uneven(
    first: list[Size], second: list[Size], strict: bool = False
) -> bool:
    """
    2 つの軸の大きさが, 件の数がいくつでもそろわないかを返す関数

    数の決まった軸は, 件の数がその数のときにそろうので除く. 長さ 1 の軸を広げない
    計算では, 件が多いときにそろわないので除かない

    Parameters
    ----------
    first: list[Size]
        1 つ目の軸の, WAYS の順の大きさ
    second: list[Size]
        2 つ目の軸の大きさ
    strict: bool = False
        長さ 1 の軸も広げないか

    Returns
    ----------
    uneven: bool
        どちらも件の数で変わる大きさ (広げないなら, 片方は 1 でもよい) で, 件が多
        いときにそろわなければ True
    """
    changed = [len({*sizes}) > 1 for sizes in (first, second)]
    single = strict and any(changed) and 1 in (first[0], second[0])
    uneven = None not in (*first, *second) and (all(changed) or single) and (
        all(one != other and (strict or 1 not in (one, other))
            for one, other in zip(first[:-1], second[:-1]))
    )

    return uneven


def fits_single(
    shapes: Shapes, parts: Sequence[ast.expr], sizes: list[list[Size]]
) -> bool:
    """
    入れたデータが 1 件だけの課題なら計算できる組かを返す関数

    1 枚の写真と特徴が近くなる画像を求める式は, 求める画像も 1 枚なので計算できる. デ
    ータから 1 件を選んだ値は, ほかの件と比べるつもりなので除く

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    parts: Sequence[ast.expr]
        2 つの値
    sizes: list[list[Size]]
        値ごとの, そろえる軸の WAYS の順の大きさ

    Returns
    ----------
    fits: bool
        片方がデータを使わない 1 件の値で, もう片方が渡した件の全てなら True
    """
    fits = sizes[0][-1] == sizes[1][-1] and any(
        {*size} == {1} and shapes.data.keys().isdisjoint(
            name for word in formula_names(part)
            for name in shapes.book.reach(word)
        ) for part, size in zip(parts, sizes)
    )

    return fits


def count_text(sizes: list[int]) -> str:
    """
    件の並ぶ軸の大きさの, 画面の文を返す関数

    Parameters
    ----------
    sizes: list[int]
        WAYS の順の大きさ

    Returns
    ----------
    text: str
        文. 例: (件数), (件数 - 1), (多くて 5 件), (1 件). 短く書けなければ空
    """
    size = sizes[0]
    less = CountedShapes.rows - size
    if {*sizes} == {1}:
        text = " (1 件)"
    elif less == 0:
        text = " (件数)"
    elif 0 < less <= MOST_LESS:
        text = f" (件数 - {less})"
    elif 0 <= size <= MOST_LESS:
        text = f" (多くて {size} 件)"
    else:
        text = ""

    return text
