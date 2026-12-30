# 役割「式で組み立てる」の, 軸の数の違う値を計算する式の, 軸の数をそろえる部分.
# x[:, None] - k のように軸を足して書いた式は, 全ての組を計算するつもりなので, k
# の前にも軸を足す (NumPy と PyTorch の決まりと同じ計算). 表の列は件数 x 1 の表な
# ので, 件ごとに 1 つの数と計算する所では, 列の軸を外す
import ast
from typing import Callable, Optional

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_check import Checker
from ml_quest.compose_columns import FIXED, LINE, ONE, value_view
from ml_quest.compose_fit import PAIRED, is_mixed, written_trees
from ml_quest.compose_kinds import spliced
from ml_quest.compose_laws import followed_row
from ml_quest.compose_shapes import SAME_SIZE, Shapes, is_rows
from ml_quest.formula_syntax import List, clean_text, parse_formula

# 位置ごとに計算し, 1 つだけの軸を広げる関数
SPREADING = (*(name for name in SAME_SIZE if name != "cross"), "max", "min")

# 1 つの式の中で軸を足す回数の上限 (1 つ足すたびに, 残りの所を探し直す)
MOST_ADDED = 40

# 式の部分から, 直す値と, {} に値を入れる書き方を返す関数
Finder = Callable[[Shapes, ast.AST], Optional[tuple[ast.expr, str]]]


def aligned_formulas(
    shapes: Shapes, finder: Finder
) -> dict[tuple[str, str, str], str]:
    """
    軸の数の違う値を計算する式を, 軸の数をそろえた式に直す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (大きさのほかに直す所の無い行のもの)
    finder: Finder
        直す値を探す関数. 軸の数をそろえるなら uneven

    Returns
    ----------
    found: dict[tuple[str, str, str], str]
        欄の名前, 式の名前, 式から, 直した式 (どの組を計算するかが 1 つに決まら
        ない所を含む式は除く)
    """
    reading, found = shapes.reading, {}
    for place, name, _, sizes, steps in written_trees(
        shapes, ("terms", "measures", "uses")
    ):
        state = reading.states.get(name) if place == "names" else None
        text = getattr(reading, place)[name]["formula"] if (
            place != "names"
        ) else reading.values.get(name) if state is None else (
            state["start" if steps is None else "next"]
        )
        fixed = aligned_text(sizes, text, finder) if isinstance(
            text, str
        ) else text
        if fixed != text:
            found.setdefault((place, name, text), fixed)

    return found


def aligned_text(shapes: Shapes, text: str, finder: Finder) -> str:
    """
    1 つの式の, 軸の数をそろえる関数

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    text: str
        式. 例: stack(k, dim=1)^2 + k^2
    finder: Finder
        直す値を探す関数

    Returns
    ----------
    aligned: str
        直した式. 例: stack(k, dim=1)^2 + stack(k^2, dim=0) (直す所が無ければ元
        の式)
    """
    models = shapes.reading.models
    aligned = text
    for _ in range(MOST_ADDED):
        tree = parse_formula(aligned, models, True)
        found = next(filter(None, (
            finder(shapes, item) for item in reversed(list(ast.walk(tree)))
        )), None)
        if found is None:
            break
        source, (node, form) = clean_text(aligned), found
        spot = written_span(tree, ast.parse(source, mode="eval").body, node)
        inner = source.encode()[slice(*spot)].decode()
        aligned = spliced(aligned, {spot: form.format(inner)}).replace(
            "**", "^"
        )

    return aligned


def written_span(
    tree: ast.AST, written: ast.AST, node: ast.AST
) -> Optional[tuple[int, int]]:
    """
    式の部分が, 書いた文の何バイト目から何バイト目かを返す関数

    [ ] で選ぶ所と値の並びは, 式を読むときに作り直すので, 位置が残っていない. 読
    んだままの構文木を並べてたどる

    Parameters
    ----------
    tree: ast.AST
        parse_formula が返した構文木
    written: ast.AST
        同じ式の, 読んだままの構文木
    node: ast.AST
        tree の中の, 位置を知りたい部分

    Returns
    ----------
    spot: Optional[tuple[int, int]]
        始めと終わり (tree の中に無ければ None)
    """
    if tree is node:
        return written.col_offset, written.end_col_offset
    pairs = zip(tree.args, written.elts) if isinstance(tree, List) else zip(
        ast.iter_child_nodes(tree), ast.iter_child_nodes(written)
    )
    spot = next(filter(None, (
        written_span(part, other, node) for part, other in pairs
    )), None)

    return spot


def uneven(
    checker: Checker, shapes: Shapes, node: ast.AST
) -> Optional[tuple[ast.expr, str]]:
    """
    軸の数をそろえるために直す値と, 直し方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    found: Optional[tuple[ast.expr, str]]
        直す値と, {} に値を入れる書き方 (軸の数が合っているか, どの組を計算する
        かが 1 つに決まらなければ None)
    """
    strict = isinstance(node, ast.Call) and node.func.id in PAIRED
    nodes = node.args if strict else spread_nodes(node)
    given = [shapes.tree(item) for item in nodes]
    for few, count in zip(nodes, given):
        for wide, sizes in zip(nodes, given):
            if not count or not sizes or not is_mixed(count, sizes) or (
                len(count) > len(sizes)
            ):
                continue
            if is_rows(count[0]) and sizes == [*count, 1] and not added_by(
                shapes, wide, len(sizes)
            ):
                return wide, lined_form(wide)
            if not strict and is_paired(shapes, wide, count, sizes):
                # 表の列は, 1 次元の配列として, 最後の軸にそろえる
                view = value_view(checker, few)
                if view not in (LINE, FIXED, ONE):
                    return None
                return few, lined_form(few) if view == LINE else (
                    "stack({}, dim=0)"
                )

    return None


def lined_form(node: ast.expr) -> str:
    """
    件数 x 1 の値から, 列の軸を外す書き方を返す関数

    Parameters
    ----------
    node: ast.expr
        値の構文木

    Returns
    ----------
    form: str
        {} に値を入れる書き方 (計算の途中の値なら, 括弧で囲む)
    """
    simple = isinstance(node, (ast.Name, ast.Call))
    form = "{}[:, 0]" if simple else "({})[:, 0]"

    return form


def spread_nodes(node: ast.AST) -> list[ast.expr]:
    """
    位置ごとに計算する値を返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    nodes: list[ast.expr]
        計算する値 (位置ごとの計算でなければ空)
    """
    nodes: list[ast.expr] = []
    if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
        nodes = [node.left, node.right]
    elif isinstance(node, ast.Compare):
        nodes = [node.left, *node.comparators]
    elif isinstance(node, ast.UnaryOp):
        nodes = [node.operand]
    elif isinstance(node, ast.Call) and node.func.id in SPREADING and (
        not node.keywords
    ):
        nodes = node.args

    return nodes


def is_paired(
    shapes: Shapes, wide: ast.expr, count: list, sizes: list
) -> bool:
    """
    全ての組を計算するつもりの式と言い切れるかを返す関数

    モデルの出力や, 1 列の表と並びの計算は, 1 つずつ計算するつもりの式の書き間違
    いのことがあるので, 式の中で長さ 1 の軸を足した値だけを, 組のつもりと読む

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    wide: ast.expr
        軸の多い値
    count: list
        軸の少ない値の大きさ
    sizes: list
        軸の多い値の大きさ

    Returns
    ----------
    paired: bool
        言い切れるなら True
    """
    made = added_by(shapes, wide, len(sizes))

    # reshape(x, 30, 1) は, 1 列の表を作る書き方でもある. 並びの数が同じなら, ど
    # ちらのつもりかを言い切れない
    numbers = [size for size in (*count, *sizes) if size != 1]
    paired = made == "stack" or bool(made) and not any(
        size is None or is_rows(size) for size in numbers
    ) and count[0] not in sizes[:-len(count)]

    return paired


def added_by(shapes: Shapes, node: ast.expr, axes: int) -> str:
    """
    長さ 1 の軸を足したか, 残した書き方を返す関数

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.expr
        値
    axes: int
        値の軸の数

    Returns
    ----------
    way: str
        stack (軸を足すだけの書き方), reshape, slice (x[:, 1:2]) のどれか (式の
        中で足した軸でなければ空)
    """
    inner = followed_row(shapes.book, node)
    if isinstance(inner, ast.Call) and (
        inner.func.id == "stack" and len(inner.args) == 1
        and type(inner) is ast.Call
        or inner.func.id == "reshape" and any(
            isinstance(size, ast.Constant) and size.value == 1
            for size in inner.args[1:]
        )
    ):
        return inner.func.id
    if isinstance(inner, ast.Subscript):
        return "slice" if any(map(is_single, ast.walk(inner.slice))) else ""
    found = [added_by(shapes, item, axes) for item in spread_nodes(inner)
             if len(shapes.tree(item) or []) == axes]
    way = "stack" if "stack" in found else next(filter(None, found), "")

    return way


def is_single(node: ast.AST) -> bool:
    """
    1 つだけを, 軸を残して選ぶ書き方 (1:2) かを返す関数

    Parameters
    ----------
    node: ast.AST
        [ ] の中の 1 つ

    Returns
    ----------
    single: bool
        1 つだけを選ぶなら True
    """
    if not isinstance(node, ast.Slice) or node.step is not None:
        return False
    lower = 0 if node.lower is None else numbered(node.lower)
    upper = None if node.upper is None else numbered(node.upper)
    single = None not in (lower, upper) and upper - lower == 1

    return single
