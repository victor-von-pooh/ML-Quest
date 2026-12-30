# 役割「式で組み立てる」の, 学習の後に使う値の中で, 渡した件どうしを比べている計算.
# 似ているものを近づける課題の za @ transpose(zb) など. 学習では一緒に渡した件の数だ
# け並ぶが, 推論では 1 件だけを渡すので, 比べる相手がいない. ML-Found は学習の始めに
# 計算して止めるので, 書き出す前に, 組にした 2 つを比べる式か, 比べる前の値を伝える
import ast
import re
from typing import TYPE_CHECKING, NamedTuple, Optional

from ml_quest.compose_fit import each_product
from ml_quest.compose_intent import written
from ml_quest.compose_pooled import ALONG, is_call, opened_row
from ml_quest.compose_repair import like_written, titled
from ml_quest.compose_shapes import (
    OUTSIDE, REDUCED, Shapes, Sizes, is_rows
)
from ml_quest.formula_syntax import parse_formula

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 値の 1 つずつに同じ計算をする関数. 比べた値がこの中にあれば, 残したまま直せる
SINGLY = ("abs", "sqrt", "exp", "log", "tanh", "sigmoid", "relu", "softplus",
          "stop")

# 件どうしの内積にする einsum の, 軸の書き方. 例: id,jd->ij
CROSSED = re.compile(r"(\w)(\w),(\w)\2->\1\3")


class Compared(NamedTuple):
    """
    件どうしを比べている所

    Attributes
    ----------
    left: ast.expr
        比べる前の値. 1 件が 1 行の表
    right: ast.expr
        比べる相手の値. 1 件が 1 行の表
    line: ast.expr
        同じ行の 2 つだけを比べる式
    """

    left: ast.expr
    right: ast.expr
    line: ast.expr


def compared_message(
    checker: "Checker", name: str, beside: str = ""
) -> tuple[str, str]:
    """
    件どうしを比べる計算のある使う値に, 書き直し方を伝える文を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前 (データの件ごとに決まるもの)
    beside: str = ""
        調べる, 並べて見せる値の式 (空なら使う値の式)

    Returns
    ----------
    message: str
        直す所の文 (比べる計算が無ければ空)
    example: str
        直した行 (1 行に書けないか, 並べて見せる値なら空)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    tree = parse_formula(beside or reading.uses[name]["formula"],
                         reading.models, mixed=True)
    node = compared_node(shapes, tree)
    if node is None:
        return "", ""
    head = (f"「{written(node)}」は、渡した全ての件どうしを比べる値なので、1 件だ"
            "けを渡す推論の段階では計算できません。")
    found = compared_sides(shapes, node)
    if found is None:
        each = each_product(shapes, node.left, node.right) if isinstance(
            getattr(node, "op", None), ast.MatMult
        ) else ""
        advice = f"同じ件どうしで掛けるなら、「{each}」と書いてください。" if (
            each
        ) else "1 件ごとに値が決まる式にしてください。"
        return f"{head}{advice}", ""

    left, right = written(found.left), written(found.right)
    line = lined(shapes, tree, node, found.line)
    fixed = None if line is None else written(line)
    apart = f"比べる前の「{left}」と「{right}」を、使う値の行に 1 つずつ書いて"
    if left == right:
        fixed = None if line is None else left
        message = (f"{head}比べる前の「{left}」を使う値にしてください。新しい件の値"
                   "が表に残るので、どれが近いかを後で調べられます。")
    elif line is None:
        message = (f"{head}{apart}ください。新しい件の値が表に残るので、どれが近いか"
                   "を後で調べられます。")
    else:
        message = (f"{head}組にした 2 つを比べるなら、「{fixed}」と書き、比べたい "
                   "2 つを 1 件にして渡します。どれが近いかを後で調べるなら、"
                   f"{apart}ください。")
    shown = reading.lines["uses", name][1]
    example = "" if beside or fixed is None else titled(
        reading, "uses", name, like_written(fixed, shown)
    )

    return message, example


def compared_node(shapes: Shapes, tree: ast.expr) -> Optional[ast.expr]:
    """
    式と, その計算に使う途中の量から, 件どうしを初めに比べている所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        使う値の構文木

    Returns
    ----------
    node: Optional[ast.expr]
        件の軸が 2 つある値を初めに作る構文木 (無ければ None. 繰り返しの中は見
        ない). eye(件数) を掛けて同じ行だけを残す式は, 1 件でも同じ値なので除く
    """
    waiting: list[ast.AST] = [tree]
    seen: set[str] = set()
    while waiting:
        node = waiting.pop(0)
        if isinstance(node, ast.Name):
            if node.id in shapes.book.rows and node.id not in seen:
                seen.add(node.id)
                waiting.append(shapes.book.rows[node.id])
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and (
            is_call(node.left, "eye") or is_call(node.right, "eye")
        ):
            continue
        parts = [*ast.iter_child_nodes(node)]
        if is_call(node, "dist") and len(node.args) == 1 and (
            is_listed(shapes.tree(node.args[0]))
        ) or is_crossed(shapes, node) and not any(
            is_crossed(shapes, part) for part in parts
        ):
            return node
        waiting[:0] = parts

    return None


def is_crossed(shapes: Shapes, node: ast.AST) -> bool:
    """
    件の軸が 2 つ以上ある値かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        構文木

    Returns
    ----------
    crossed: bool
        あれば True (大きさが分からなければ False)
    """
    sizes = shapes.tree(node) if isinstance(node, ast.expr) else None

    return sum(map(is_rows, sizes or [])) > 1


def is_listed(sizes: Sizes) -> bool:
    """
    1 件が 1 行の表の大きさかを返す関数

    Parameters
    ----------
    sizes: Sizes
        大きさ (分からなければ None)

    Returns
    ----------
    listed: bool
        件の数 × 列の数なら True
    """
    listed = sizes is not None and len(sizes) == 2 and (
        is_rows(sizes[0]) and not is_rows(sizes[1])
    )

    return listed


def compared_sides(shapes: Shapes, node: ast.expr) -> Optional[Compared]:
    """
    件どうしを比べる式を, 比べる 2 つの値と, 同じ行だけを比べる式に分ける関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        件どうしを比べている構文木

    Returns
    ----------
    found: Optional[Compared]
        分けたもの (内積と距離のほかの式か, 1 件が 1 行の表どうしでなければ None)
    """
    sides, form = [], "sum(({}) * ({}), dim=1)"
    if is_call(node, "dist"):
        sides, form = [node.args[0], node.args[-1]], (
            "norm(({}) - ({}), dim=1)"
        )
    elif is_call(node, "einsum") and CROSSED.fullmatch(
        node.args[0].value.replace(" ", "")
    ):
        sides = node.args[1:]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        turned = opened_row(shapes, node.right)
        sides = [node.left, turned.args[0]] if (
            is_call(turned, "transpose")
        ) else []
    sizes = [shapes.tree(side) for side in sides]
    if not sizes or not is_listed(sizes[0]) or sizes[0] != sizes[1]:
        return None
    line = ast.parse(form.format(*map(ast.unparse, sides)), mode="eval").body
    found = Compared(*sides, line)

    return found


def lined(
    shapes: Shapes, node: ast.AST, place: ast.expr, line: ast.expr
) -> Optional[ast.expr]:
    """
    件どうしを比べる所を, 同じ行だけを比べる式に替えた使う値を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        調べる構文木 (途中の量は, その行の式に開く)
    place: ast.expr
        件どうしを比べている所
    line: ast.expr
        同じ行だけを比べる式

    Returns
    ----------
    made: Optional[ast.expr]
        替えた式. 相手の間で一番近いものを選ぶ計算や割合にする計算は, 相手がいない
        ので外す (比べる所が無いか, ほかの計算に使っていれば None)
    """
    if node is place:
        return line
    if isinstance(node, ast.Name):
        row = shapes.book.rows.get(node.id)
        return None if row is None else lined(shapes, row, place, line)
    parts = [*ast.iter_child_nodes(node)]
    lines = [lined(shapes, part, place, line) for part in parts]
    kept = [item for item in lines if item is not None]
    if len(kept) != 1:
        return None

    name = node.func.id if isinstance(node, ast.Call) else ""
    others = [shapes.tree(part) for part, item in zip(parts, lines)
              if item is None and isinstance(part, ast.expr)]
    made = None
    if isinstance(node, ast.Subscript) or name in (*REDUCED, *ALONG):
        # argsort(-S) の符号は, 並べる向きを決めているだけなので外す. ほかの関数で
        # は, 外すと逆の意味の値になる
        made = kept[0].operand if name == "argsort" and isinstance(
            kept[0], ast.UnaryOp
        ) else kept[0]
    elif isinstance(node, ast.UnaryOp):
        # 続けて付いた 2 つの - は, 打ち消し合う
        made = kept[0].operand if isinstance(node.op, ast.USub) and (
            isinstance(getattr(kept[0], "op", None), ast.USub)
        ) else ast.UnaryOp(node.op, kept[0])
    elif name in SINGLY:
        made = ast.Call(node.func, kept, [])
    elif isinstance(node, ast.BinOp) and others[0] in ([], [1]) and (
        not isinstance(node.op, ast.MatMult)
    ):
        first = lines[parts.index(node.left)] is not None
        made = ast.BinOp(kept[0], node.op, node.right) if first else (
            ast.BinOp(node.left, node.op, kept[0])
        )

    return made
