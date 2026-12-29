# 役割「式で組み立てる」の, 順番に意味のある値の並び (波の記録, 位置ごとの値など)
# を, 順番の無い数の並びとして読むモデルに渡している所. 学習は進むので, 波形と
# して読む書き方を, 書き出す前に伝える
import ast
from typing import Any, Mapping, Optional

from ml_quest.compose_lines import Fault, plain_line, split_outside
from ml_quest.compose_shapes import (
    OUTSIDE, REDUCED, SAME_SIZE, Shapes, Size, passed_trees
)

# 波形として読む書き方を伝える, 並びの長さの下限. 128 個の並びで比べた. とても
# 短い並びでは, 近くの値のつながりを使う利点が小さい
LONG = 64

# 軸に沿って並ぶ数を作る関数と, 前や隣の値を使うので順番に意味があると分かる関数
COUNTED = ("arange", "linspace")
ALONG = ("roll", "diff", "cumsum", "cumprod", "fft", "ifft", "conv", "blur")

# 並べ替えるので, 元の順番が残らない関数
SORTED = ("sort", "argsort")

# 足すか引く計算. 順番のある値に, 番号ごとのノイズを足しても, 順番は残る
ADDED = (ast.Add, ast.Sub)


def note_ordered(shapes: Shapes) -> None:
    """
    順番に意味のある並びを, 順番の無い数の並びとして読むモデルに, 波形として読む
    書き方を, 確認を求める所に足す関数

    順番に意味の無い値を波形として読むと悪くなるので, 順番があると式から分かると
    きだけ伝える

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    outer = Shapes(reading, shapes.data, OUTSIDE)
    for name, network in reading.networks.items():
        ports = [*(network.get("inputs") or {}).values(),
                 *(network.get("outputs") or {}).values()]
        given = [tree for trees in passed_trees(reading, name)
                 for tree in trees]
        if len(ports) != 2 or not given or any(
            port.get("kind") for port in ports
        ):
            continue
        before, after = map(outer.item, ports)
        if None in (before, after) or len(before) != 1 or before != after or (
            before[0] is None or before[0] < LONG
        ) or not all(is_ordered(outer, tree) for tree in given):
            continue
        like = ports[1].get("like")
        if like and not is_ordered(outer, ast.Name(id=like)):
            continue
        number, shown = reading.lines[("names", name)]
        count = before[0]
        reading.notes.append(Fault(
            "names", number, shown,
            f"{name} は、{count} 個の値を、順番の無い数の並びとして読みます。渡し"
            f"ている値 {ast.unparse(given[0])} は、順番に意味のある並びに見えま"
            "す。順番に意味が無いか、今のままにするなら、「数の並び "
            f"{count}」と書くと、この確認は出ません。並びから並びを求める 4 つの課"
            "題で 1 回ずつ比べると、「波形」と書いて近くの値のつながりも使う方が、"
            "どれもずれが小さくなり、学習の時間は 3 倍から 11 倍になりました。",
            waved_line(name, shown, ports)
        ))


def waved_line(name: str, shown: str, ports: list[Mapping[str, Any]]) -> str:
    """
    受け取るものと出すものを, 波形と書いた行にする関数

    Parameters
    ----------
    name: str
        モデルの名前
    shown: str
        今の行
    ports: list[Mapping[str, Any]]
        受け取るものと出すもの (どちらも同じ長さの並び)

    Returns
    ----------
    line: str
        モデルの行. 幅や深さは, 書いたまま
    """
    count = ports[0]["shape"][0]
    words = ["複素数 波形" if port.get("complex") else "波形" for port in ports]
    source = f"{ports[0]['source']} " if "source" in ports[0] else ""
    after = plain_line(shown).replace("=>", "->").partition("->")[2]
    options = [item.strip() for item in split_outside(after, ",")[1:]]
    line = ", ".join([f"{name}: モデル {words[0]} {source}{count} -> {words[1]} "
                      f"{count}", *options])

    return line


def is_ordered(shapes: Shapes, tree: ast.AST) -> bool:
    """
    最後の軸に沿って, 順番に意味のある並びかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        値の構文木

    Returns
    ----------
    ordered: bool
        位置や時刻から作った値か, 前や隣の値を使って作った値なら True. 式から分
        からなければ False
    """
    return order_of(shapes, tree, frozenset()) is True


def last_size(shapes: Shapes, node: ast.AST) -> Size:
    """
    値の最後の軸の大きさを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        値の構文木

    Returns
    ----------
    size: Size
        大きさ (1 つの数なら 1, 分からなければ None)
    """
    sizes = shapes.tree(node)
    size = None if sizes is None else sizes[-1] if sizes else 1

    return size


def order_of(
    shapes: Shapes, node: ast.AST, seen: frozenset
) -> Optional[bool]:
    """
    式の値が, 最後の軸に沿って, 順番に意味のある並びかを調べる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        値の構文木
    seen: frozenset
        たどっている途中の名前

    Returns
    ----------
    ordered: Optional[bool]
        順番があれば True, 番号ごとに関わりの無い値なら False. 最後の軸に沿って同
        じ値か, 条件で選んだ所の表なら None
    """
    size = last_size(shapes, node)
    if size is None:
        return False
    if size == 1 or isinstance(node, (ast.Compare, ast.BoolOp)):
        return None
    ordered: Optional[bool] = False
    if isinstance(node, ast.Name):
        ordered = named_order(shapes, node.id, seen)
    elif isinstance(node, ast.UnaryOp):
        ordered = order_of(shapes, node.operand, seen)
    elif isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
        parts = [order_of(shapes, side, seen)
                 for side in (node.left, node.right)]
        # 番号ごとに引いた重みを掛けた値は, 順番があるとは言えない
        kept = isinstance(node.op, ADDED) or False not in parts
        ordered = kept if True in parts else min(
            (part for part in parts if part is not None), default=None
        )
    elif isinstance(node, ast.Call):
        ordered = called_order(shapes, node, seen)
    elif isinstance(node, ast.Subscript) and keeps_last(shapes, node):
        ordered = order_of(shapes, node.value, seen)

    return ordered


def named_order(
    shapes: Shapes, name: str, seen: frozenset
) -> Optional[bool]:
    """
    名前の値が, 順番に意味のある並びかを, その式をたどって調べる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        名前
    seen: frozenset
        たどっている途中の名前

    Returns
    ----------
    ordered: Optional[bool]
        order_of と同じ. 入れたデータと求める値は, 順番が分からないので False
    """
    book = shapes.book
    ordered: Optional[bool] = False
    if name in seen:
        return ordered
    path = seen | {name}
    if name in book.rows:
        ordered = order_of(shapes, book.rows[name], path)
    elif name in book.owners:
        # 繰り返しの状態は, 始めの値か次の値のどちらかから分かればよい
        loop = book.owners[name]
        inner = Shapes(shapes.reading, shapes.data, loop.name,
                       shapes.settled())
        ordered = any(
            order_of(inner, part[name], path) is True
            for part in (loop.starts, loop.nexts)
        )

    return ordered


def called_order(
    shapes: Shapes, node: ast.Call, seen: frozenset
) -> Optional[bool]:
    """
    関数の値が, 順番に意味のある並びかを調べる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        呼び出しの構文木
    seen: frozenset
        たどっている途中の名前

    Returns
    ----------
    ordered: Optional[bool]
        order_of と同じ
    """
    name = node.func.id
    if name in COUNTED:
        return True
    ordered: Optional[bool] = False
    first = shapes.tree(node.args[0]) if node.args else None
    dim = next((shapes.count(item.value, True) for item in node.keywords
                if item.arg == "dim"), -1)
    last = bool(first) and dim in (-1, len(first) - 1)
    if name in ALONG and last:
        ordered = True
    elif name in SAME_SIZE and name not in SORTED:
        # where の条件は, 値の並び方を決めない
        parts = [order_of(shapes, item, seen)
                 for item in node.args[name == "where":]]
        ordered = True if True in parts else min(
            (part for part in parts if part is not None), default=None
        )
    elif name in ALONG or first and last_size(shapes, node) == first[-1] and (
        name == "reshape" or name in REDUCED and not last
    ):
        ordered = order_of(shapes, node.args[0], seen)

    return ordered


def keeps_last(shapes: Shapes, node: ast.Subscript) -> bool:
    """
    番号で選んだ後も, 最後の軸が元の順に並んでいるかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Subscript
        値と番号の構文木

    Returns
    ----------
    kept: bool
        最後の軸をそのままか, 範囲で選んでいれば True. 並べ替えた番号で選んだ
        値は False
    """
    sizes = shapes.tree(node.value)
    index = node.slice
    items = index.elts if isinstance(index, ast.Tuple) else [index]
    axes = [item for item in items if not (
        isinstance(item, ast.Constant) and item.value in (None, ...)
    )]
    kept = sizes is not None and (
        len(axes) < len(sizes) and len(axes) == len(items)
        or bool(axes) and isinstance(items[-1], ast.Slice)
    )

    return kept
