# 役割「式で組み立てる」の, 行と列の数が同じ表を, 行ごとにまとめた値で割ったり引
# いたりする式を伝える部分. 数が違う表では大きさが合わず, 直す所になる. 数が同じ
# だと計算できてしまい, 1 列目を 1 行目の合計で割る別の計算のまま学習が終わる
# 値が 1 つしか無い軸に沿った計算も, 同じように止まらないので, ここで伝える
import ast
import copy
from typing import Mapping, Optional

from ml_quest.compose_fit import (
    AxisKeeper, single_axis_message, written_trees
)
from ml_quest.compose_intent import POOLED_WORDS, read_part, written
from ml_quest.compose_lines import FIELDS, Fault, Reading
from ml_quest.compose_shapes import REDUCED, SAME_SIZE, Shapes

# 表を渡しても, 行と列の並びが変わらない関数 (行列として計算する関数と, 向きの計算
# は除く)
KEPT_CALLS = tuple(name for name in SAME_SIZE
                   if name not in ("inv", "expm", "cross"))


def note_crossed(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    行ごとにまとめた値を列にそろえている式と, 値が 1 つしか無い軸に沿って計算す
    る式を, 確認を求める所に足す関数

    わざとそう計算する式もあるので, 直す所にはしない

    Parameters
    ----------
    reading: Reading
        読んだ行 (notes に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)

    Returns
    ----------
    None
    """
    if reading.faults:
        return
    told = {(fault.field, fault.line)
            for fault in (*reading.notes, *reading.unfit)}
    found = []
    for place, name, tree, sizes, _ in written_trees(
        Shapes(reading, data), FIELDS[1:]
    ):
        number, shown = reading.lines[(place, name)]
        message = "" if (place, number) in told else (
            crossed_message(sizes, tree) or single_axis_message(sizes, tree)
        )
        if message:
            told.add((place, number))
            found.append(Fault(
                place, number, shown,
                f"{message}この計算のつもりなら、このままで構いません。"
            ))

    # 繰り返しの中の式が先に並んでいるので, 書いた順に直す
    reading.notes += sorted(
        found, key=lambda note: (FIELDS.index(note.field), note.line)
    )


def crossed_message(shapes: Shapes, tree: ast.expr) -> str:
    """
    1 つの式の中で, 行ごとにまとめた値を列にそろえている所を伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        確認を求める文 (そう計算する所が無ければ空)
    """
    for node in ast.walk(tree):
        pair = []
        if isinstance(node, ast.BinOp) and not (
            isinstance(node.op, ast.MatMult)
        ):
            pair = [node.left, node.right]
        elif isinstance(node, ast.Compare):
            pair = [node.left, node.comparators[0]]
        for table, line in (pair, pair[::-1]) if pair else ():
            changes = crossed_calls(shapes, tree, table, line)
            if not changes:
                continue
            word = POOLED_WORDS.get(changes[0][0].partition("(")[0])
            called = "をまとめた値" if word is None else f"の{word}"
            divided = table is pair[0] and isinstance(
                getattr(node, "op", None), ast.Div
            )
            goal = "行と列の組ごとに計算する" if len(changes) > 1 else (
                "行ごとの割合" if divided and word == "合計"
                else "行ごとに計算する"
            )
            fixed = "、".join(f"{before} を「{after}」"
                             for before, after in changes)
            message = (
                f"{written(table)} と {written(line)} の計算では、1 列目に 1 "
                f"行目{called}、2 列目に 2 行目{called}を使います。{goal}なら"
                f"、{fixed}と書きます。"
            )

            return message

    return ""


def crossed_calls(
    shapes: Shapes, tree: ast.expr, table: ast.expr, line: ast.expr
) -> list[tuple[str, str]]:
    """
    表と計算する値が, その表を行ごとにまとめたものなら, まとめる関数の今の書き方
    と, 行にそろう書き方を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の全体
    table: ast.expr
        行と列の数が同じ表かもしれない式
    line: ast.expr
        行ごとにまとめた値かもしれない式

    Returns
    ----------
    changes: list[tuple[str, str]]
        例: sum(量, dim=1) と sum(量, dim=1, keepdim=True) の組. 列ごとにまとめ
        た値との積なら, その組を後ろに足す (表の列にそろえてよい計算なら空)
    """
    sizes = shapes.tree(table)
    if not sizes or len(sizes) != 2 or sizes[0] != sizes[1] or (
        sizes[0] in (None, 1) or shapes.tree(line) != sizes[:1]
    ):
        return []

    # まとめた軸を残すと 1 列になるのは, 行ごとにまとめた値だけ
    keeper, column = AxisKeeper(shapes), [sizes[0], 1]
    keeper.visit(copy.deepcopy(line))
    changes = sorted((
        (before.replace(" ^ ", "^"), after.replace(" ^ ", "^"))
        for before, after in keeper.kept.items()
    ), key=lambda change: shapes.tree(read_part(change[1])) != column)
    if [shapes.tree(read_part(after)) for _, after in changes] not in (
        [column], [column, column[::-1]]
    ):
        return []

    # 同じ表を, 行と列を入れ替えずにまとめたときだけ. 転置してから割る式や, 別の
    # 表から作った列ごとの重みは正しい
    call = read_part(changes[0][0])
    source = tables_of(shapes, call.args[0], sizes)
    if not source & tables_of(shapes, table, sizes):
        return []

    # 同じ値を行の側にもそろえて使う式は, 行と列の両方をならす正しい計算 (次数の平
    # 方根で両側から割る式, 行の平均と列の平均の両方を引く式)
    for node in ast.walk(tree):
        if isinstance(node, ast.expr) and shapes.tree(node) == column and (
            all(item is not line for item in ast.walk(node))
        ) and any(
            source & tables_of(shapes, item.args[0], sizes)
            for item in pooled_calls(shapes, node)
            if item.func.id == call.func.id
        ):
            return []

    return changes


def tables_of(shapes: Shapes, tree: ast.expr, sizes: list) -> set[str]:
    """
    行と列の並びを変えない計算をさかのぼり, 元になった表を集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        表の式. 例: exp(-量 / 2)
    sizes: list
        表の大きさ

    Returns
    ----------
    tables: set[str]
        同じ大きさの表の名前か式. 例: 量, transpose(量) (途中の量は, 名前とその
        式の中の表の両方)
    """
    tables: set[str] = set()
    waiting: list[ast.expr] = [tree]
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.BinOp) and not (
            isinstance(node.op, ast.MatMult)
        ):
            waiting += [node.left, node.right]
        elif isinstance(node, ast.UnaryOp):
            waiting.append(node.operand)
        elif isinstance(node, ast.Compare):
            waiting += [node.left, *node.comparators]
        elif isinstance(node, ast.Call) and (
            node.func.id in KEPT_CALLS
            or node.func.id in REDUCED and len(node.args) > 1
        ):
            waiting += node.args
        elif ast.unparse(node) not in tables and shapes.tree(node) == sizes:
            tables.add(ast.unparse(node))
            row = shapes.book.rows.get(getattr(node, "id", None))
            waiting += [] if row is None else [row]

    return tables


def pooled_calls(shapes: Shapes, tree: ast.expr) -> list[ast.Call]:
    """
    式の中で値をまとめている所を, 途中の量をたどって集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    calls: list[ast.Call]
        sum や mean の呼び出し
    """
    calls: list[ast.Call] = []
    seen: set[str] = set()
    waiting: list[ast.AST] = [tree]
    while waiting:
        for node in ast.walk(waiting.pop()):
            if isinstance(node, ast.Name) and node.id not in seen and (
                node.id in shapes.book.rows
            ):
                seen.add(node.id)
                waiting.append(shapes.book.rows[node.id])
            elif isinstance(node, ast.Call) and node.func.id in REDUCED:
                calls.append(node)

    return calls
