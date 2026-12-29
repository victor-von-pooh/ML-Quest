# 役割「式で組み立てる」の, 件ごとに値の大きさが大きく違う正解との差. mse や mae で
# は, 大きい件の差だけで合計のほとんどが決まり, 残りの件が合いにくい. 大きい件だけ
# が合えばよい課題もあるので, 書き出しは止めない
import ast
from typing import Mapping, Optional

from ml_quest.compose_intent import Swapped, read_part, shown_row, written
from ml_quest.compose_lines import Fault
from ml_quest.compose_names import TARGET_NAME
from ml_quest.compose_shapes import ROWS, Shapes
from ml_quest.formula_syntax import parse_formula

# 2 つの値の差を, 全ての件で平均する関数
AVERAGED = ("mse", "mae", "huber")

# 正解の大きさの行に付ける名前
SIZE_NAME = "大きさ"

# 割る数の下限の, 大きさの平均に対する割合. 0 に近い件をそのままの大きさで割ると,
# その件の小さな差が一番重くなり, 0 を中心に揺れる量では mse より合わなくなる
FLOOR = 0.1


def note_scales(shapes: Shapes, traits: Mapping[str, Mapping]) -> None:
    """
    件ごとに大きさが大きく違う正解との差を, そのまま平均している式に, 件ごとの大
    きさで割った行を勧める文を足す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録 (varied を読む)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    if not traits.get(TARGET_NAME, {}).get("varied"):
        return
    named: dict[str, str] = {}
    for name, item in reading.terms.items():
        tree = parse_formula(item["formula"], reading.models, True)
        changes = []
        for node in ast.walk(tree):
            sides = averaged_sides(node)
            right = next((side for side in sides or ()
                          if is_target(shapes, side)), None)
            sizes = shapes.tree(right) if right is not None else None
            if not sizes or len(sizes) < 2 or sizes[0] != ROWS:
                continue
            size = length_text(written(right), len(sizes))
            named.setdefault(size, free_name(shapes, [*named.values()]))
            changes.append((node, divided(sides, len(sizes), named[size])))
        if not changes:
            continue
        used = {part.id for _, new in changes for part in ast.walk(new)
                if isinstance(part, ast.Name)}
        rows = "".join(f"「{key} = {size}」" for size, key in named.items()
                       if key in used)
        number, shown = reading.lines["terms", name]
        reading.notes.append(Fault(
            "terms", number, shown,
            f"{TARGET_NAME} の値の大きさは件ごとに大きく違うので、この式の値は、"
            "大きい一部の件の差でほとんど決まり、残りの件は合いにくくなります。大"
            "きい件だけが合えばよければ、このままで構いません。どの件も同じ割合で"
            f"合わせたいなら、「式で使うもの」に{rows}を足し、差を件ごとの大きさ"
            f"で割ってください ({FLOOR} を掛けた平均は、0 に近い件が重くなり過ぎな"
            "いための下限です)。",
            shown_row(shapes, "terms", name, Swapped(changes).visit(tree))
        ))


def averaged_sides(node: ast.AST) -> Optional[tuple[ast.expr, ast.expr]]:
    """
    2 つの値の差を, 全ての件と軸で平均している式の, 2 つの値を返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分. 例: mse(a, b), mean((a - b)^2), mean(abs(a - b))

    Returns
    ----------
    sides: Optional[tuple[ast.expr, ast.expr]]
        2 つの値 (そのような式でなければ None)
    """
    if not isinstance(node, ast.Call):
        return None
    called, inner = node.func.id, node.args[0] if node.args else None
    if called in AVERAGED:
        return node.args[0], node.args[1]
    gap: Optional[ast.AST] = None
    if called == "mean" and not node.keywords:
        if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Pow):
            gap = inner.left
        elif isinstance(inner, ast.Call) and inner.func.id == "abs":
            gap = inner
    if isinstance(gap, ast.Call) and gap.func.id == "abs":
        gap = gap.args[0]
    sides = (gap.left, gap.right) if isinstance(gap, ast.BinOp) and (
        isinstance(gap.op, ast.Sub)
    ) else None

    return sides


def is_target(shapes: Shapes, node: ast.AST) -> bool:
    """
    正解の配列か, その一部を取り出しただけの値かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    found: bool
        割ったり対数にしたりしていない, 正解の値なら True
    """
    while isinstance(node, ast.Subscript):
        node = node.value
    if not isinstance(node, ast.Name):
        return False
    row = shapes.book.rows.get(node.id)
    found = node.id == TARGET_NAME if row is None else is_target(shapes, row)

    return found


def length_text(text: str, count: int) -> str:
    """
    1 件ごとの大きさを計算する式を作る関数

    チャンネルと格子が並ぶ値では, チャンネルごとに量の単位が違うことが多いので,
    チャンネルの軸を残す

    Parameters
    ----------
    text: str
        値の式. 例: target
    count: int
        軸の数 (件数の軸を含む)

    Returns
    ----------
    text: str
        例: norm(norm(target, dim=3), dim=2)
    """
    for axis in range(count - 1, 1 if count > 3 else 0, -1):
        text = f"norm({text}, dim={axis})"

    return text


def divided(
    sides: tuple[ast.expr, ast.expr], count: int, name: str
) -> ast.expr:
    """
    差を件ごとの大きさで割って平均する式を作る関数

    Parameters
    ----------
    sides: tuple[ast.expr, ast.expr]
        比べる 2 つの値
    count: int
        値の軸の数 (件数の軸を含む)
    name: str
        正解の大きさの行の名前

    Returns
    ----------
    tree: ast.expr
        式の構文木
    """
    gap = length_text(written(ast.BinOp(sides[0], ast.Sub(), sides[1])), count)
    axis = ", dim=0" if count > 3 else ""
    tree = read_part(
        f"mean({gap} / max({name}, {FLOOR} * mean({name}{axis})))"
    )

    return tree


def free_name(shapes: Shapes, taken: list[str]) -> str:
    """
    正解の大きさの行に付ける, まだ使っていない名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    taken: list[str]
        ほかの行に付けた名前

    Returns
    ----------
    name: str
        例: 大きさ, 大きさ2
    """
    used = {*taken, *shapes.data, *(
        name for place, name in shapes.reading.lines if place == "names"
    )}
    name, count = SIZE_NAME, 1
    while name in used:
        count += 1
        name = f"{SIZE_NAME}{count}"

    return name
