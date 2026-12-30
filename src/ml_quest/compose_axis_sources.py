# 役割「式で組み立てる」の, 値の軸が, 式の中で足した長さ 1 の軸か, 元からある軸かを
# 見分ける部分. 1 件に 1 つの数を出すモデルの出力は 件数 x 1 の表で, M[:, None] は
# 件数 x 1 x 1 になる. 元からある長さ 1 の軸にほかの値の軸が重なると, 使う人のつも
# りより 1 つ多い軸の表に黙って広がる
import ast
from typing import Optional

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_laws import followed_row
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import SAME_SIZE, Shapes, is_rows

# 位置ごとに計算し, 1 つだけの軸を広げる関数
SPREADING = (*(name for name in SAME_SIZE if name != "cross"), "max", "min")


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
    if isinstance(node, ast.Name) and node.id in shapes.ways:
        return shapes.ways[node.id]
    inner = followed_row(shapes.book, node)
    if is_stacked(inner):
        way = "stack"
    elif isinstance(inner, ast.Call) and inner.func.id == "reshape" and any(
        isinstance(size, ast.Constant) and size.value == 1
        for size in inner.args[1:]
    ):
        way = "reshape"
    elif isinstance(inner, ast.Subscript):
        way = "slice" if any(map(is_single, ast.walk(inner.slice))) else ""
    else:
        found = [added_by(shapes, item, axes) for item in spread_nodes(inner)
                 if len(shapes.tree(item) or []) == axes]
        way = "stack" if "stack" in found else next(filter(None, found), "")
    if isinstance(node, ast.Name):
        shapes.ways[node.id] = way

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


def own_axes(
    shapes: Shapes, node: ast.expr
) -> dict[int, Optional[ast.expr]]:
    """
    値に元からある軸を返す関数

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.expr
        値の構文木

    Returns
    ----------
    axes: dict[int, Optional[ast.expr]]
        後ろから数えた軸の番号 (最後の軸が -1) から, その軸のある値のうち, stack(x,
        dim=1) のようにほかの軸を足した x (足していなければ None). 式の中で足した
        長さ 1 の軸は除く
    """
    axes: dict[int, Optional[ast.expr]] = {}
    if isinstance(node, ast.Name) and node.id in shapes.owned:
        return shapes.owned[node.id]
    sizes = shapes.tree(node) or []
    inner, count = followed_row(shapes.book, node), len(sizes)
    parts = spread_nodes(inner)
    if is_stacked(inner):
        value = inner.args[0]
        dim = next((shapes.count(item.value, signed=True)
                    for item in inner.keywords if item.arg == "dim"), 0)
        place = (dim or 0) % max(count, 1)

        # 足した軸より前の軸は, 後ろから数えた番号が 1 つずれる
        for index, marked in own_axes(shapes, value).items():
            axes[index - (index + count <= place)] = marked or value
    elif parts:
        for part in parts:
            given = shapes.tree(part)
            axes.update({
                index: axes.get(index) or marked
                for index, marked in own_axes(shapes, part).items()
                if given[index] == sizes[index]
            })
    else:
        axes = dict.fromkeys(range(-count, 0))
    if isinstance(node, ast.Name):
        shapes.owned[node.id] = axes

    return axes


def is_stacked(node: ast.AST) -> bool:
    """
    長さ 1 の軸を足すだけの書き方かを返す関数

    Parameters
    ----------
    node: ast.AST
        値の構文木

    Returns
    ----------
    stacked: bool
        stack(x, dim=1) のように, 1 つの値だけを渡していれば True ([x, y] のように
        値を並べた所は除く)
    """
    stacked = type(node) is ast.Call and node.func.id == "stack" and (
        len(node.args) == 1
    )

    return stacked


def is_doubtful(
    shapes: Shapes, wide: ast.expr, few: ast.expr, lined: bool
) -> bool:
    """
    1 件に 1 つの数の表に軸を足したことに気付いていないかもしれない計算かを返す関数

    M が 件数 x 1 の表のとき, M[:, None] と 1 次元の配列 y の計算は, 件数 x 件数 の
    つもりでも 件数 x 1 x 件数 に広がる. 長さ 1 の軸を除いても計算できる式では, ど
    ちらのつもりかを言い切れない

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    wide: ast.expr
        軸の多い値
    few: ast.expr
        軸の少ない値
    lined: bool
        軸の少ない値が, 1 次元の配列として読む表の列か

    Returns
    ----------
    doubtful: bool
        元からある長さ 1 の軸にほかの軸が重なり, その軸を除いても計算できるなら
        True (両方の値に元からある長さ 1 の軸は, 重なってよい)
    """
    sizes, count = shapes.tree(wide), shapes.tree(few)
    own = own_axes(shapes, few)
    if lined:
        count, own = count[:1], {}
    met = [
        index for index in own_axes(shapes, wide)
        if sizes[index] == 1 and -index <= len(count)
        and not (count[index] == 1 and index in own)
    ]
    rest = [size for index, size in enumerate(sizes, -len(sizes))
            if index not in met]
    doubtful = bool(met) and all(
        first == second or first in (1, None) or second in (1, None)
        for first, second in zip(reversed(count), reversed(rest))
    )

    return doubtful


def marked_hint(shapes: Shapes, wide: ast.expr) -> str:
    """
    1 件に 1 つの数の表に軸を足した式の, 書き直し方を返す関数

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    wide: ast.expr
        軸の多い値

    Returns
    ----------
    hint: str
        書き方の文 (件数 x 1 のような表に軸を足した値でなければ空)
    """
    value = own_axes(shapes, wide).get(-1)
    sizes = shapes.tree(value) if value else None
    if sizes is None or len(sizes) != 2 or sizes[1] != 1:
        return ""
    text = ast.unparse(value).replace("**", "^")
    if not isinstance(value, (ast.Name, ast.Call)):
        text = f"({text})"
    unit = "件" if is_rows(sizes[0]) else "行"
    hint = (
        f"{text} は {size_text(sizes)} の表です。1 {unit}に 1 つの数として組を作る"
        f"なら、{text}[:, 0][:, None] のように、列を選んでから軸を足してくださ"
        "い。"
    )

    return hint
