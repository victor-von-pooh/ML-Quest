# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 点の並びを道の形の図でも残
# す行と, 列に付ける名前. 計算はしないので PyTorch を読まない
import ast

from ml_quest.compose_lines import (
    Reading, form_of, split_note, split_outside
)
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_syntax import parse_formula

# 道の形の図にできる列の数 (平面と立体. ML-Found が受け付ける数)
WIDTHS = (2, 3)


def opened_row(shapes: Shapes, item: dict) -> ast.expr:
    """
    使う値の式の構文木を返す関数. 途中の量の名前だけなら, その量の式を返す

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    item: dict
        使う値

    Returns
    ----------
    tree: ast.expr
        構文木
    """
    tree = parse_formula(item["formula"], shapes.reading.models, mixed=True)
    rows, seen = shapes.book.rows, set()
    while isinstance(tree, ast.Name) and tree.id in rows and (
        tree.id not in seen
    ):
        seen.add(tree.id)
        tree = rows[tree.id]

    return tree


def stacked_names(shapes: Shapes, tree: ast.expr) -> list[str]:
    """
    名前をそのまま横に並べた式から, 最後の軸の列の名前を返す関数

    ML-Found は, 名前の数が列の数と違うと学習を始めない. 書いた人は名前を付けていな
    いので, 必ず合うと分かる式だけで返す

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        使う値の構文木. 例: stack(x, y, dim=1)

    Returns
    ----------
    names: list[str]
        列の順の名前 (名前だけを並べた式でないか, 列の数が分からなければ空)
    """
    if not isinstance(tree, ast.Call) or tree.func.id not in (
        "stack", "cat"
    ) or not all(isinstance(item, ast.Name) for item in tree.args):
        return []
    names = [item.id for item in tree.args]
    sizes, pieces = shapes.tree(tree), list(map(shapes.tree, tree.args))
    if len({*names}) < len(names) or sizes is None or len(sizes) < 2 or (
        None in pieces or sizes[-1] != len(names)
    ):
        return []

    # 並べた軸が最後の軸でなければ, 列の数がたまたま同じでも名前は付けない
    dim = next((shapes.count(item.value, signed=True)
                for item in tree.keywords if item.arg == "dim"), 0)
    if dim not in (-1, len(sizes) - 1) or tree.func.id == "cat" and any(
        piece[-1] != 1 for piece in pieces
    ):
        return []

    return names


def name_columns(shapes: Shapes, item: dict) -> None:
    """
    名前をそのまま横に並べた使う値に, 列の名前を書き足す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    item: dict
        使う値 (columns を足す. 立体と輪郭には列が無いので足さない)

    Returns
    ----------
    None
    """
    names = [] if form_of(item) else stacked_names(
        shapes, opened_row(shapes, item)
    )
    if names:
        item["columns"] = names


def route_message(shapes: Shapes, item: dict) -> str:
    """
    道の形の図にできない値に「道」と書いた行の, 直す所の文を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    item: dict
        使う値

    Returns
    ----------
    message: str
        直す所の文 (道と書いていないか, 図にできるか, 大きさが分からなければ空)
    """
    if "path" not in item:
        return ""
    if form_of(item):
        return ("値を比べる式は立体か輪郭になるので、道の形の図にはできません。名"
                "前の括弧の「道」を消してください。")
    tree = opened_row(shapes, item)
    sizes = shapes.tree(tree)
    if sizes is None or len(sizes) > 1 and sizes[-1] in (*WIDTHS, None):
        return ""
    message = (
        "道の形の図にするには、点を縦に、横と縦の値 (立体なら 3 つの値) を横に並"
        "べた、2 列か 3 列の値にしてください。横と縦の値が別々なら、「stack(x, "
        "y, dim=1)」のように並べます。"
    )

    return message


def route_note(shapes: Shapes, name: str, item: dict) -> tuple[str, str]:
    """
    繰り返しの状態を並べた値を, 道の形の図でも残す書き方を返す関数

    位置でない 2 つの値 (角度と速さなど) のこともあるので, 黙って図にしないで伝える

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        使う値の名前
    item: dict
        使う値

    Returns
    ----------
    note: str
        伝える文 (繰り返しの状態だけを 2 列か 3 列に並べた値でないか, もう書いてあ
        れば空)
    example: str
        「道」と書き足した行 (伝えることが無ければ空)
    """
    names = [] if "path" in item or form_of(item) else stacked_names(
        shapes, opened_row(shapes, item)
    )
    if len(names) not in WIDTHS or not all(
        each in shapes.book.owners for each in names
    ):
        return "", ""
    note = ("番号順の線の図と表になります。位置の道すじなら、名前の後に「(道)」と"
            "書くと、道の形の図でも見られます。")

    return note, marked_line(shapes.reading, name, item)


def marked_line(reading: Reading, name: str, item: dict) -> str:
    """
    使う値の行に「道」と書き足した行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        使う値の名前
    item: dict
        使う値

    Returns
    ----------
    line: str
        書き足した行. 並べる値か渡す名前があれば, その括弧の中に足す
    """
    title, *rest = split_outside(reading.lines[("uses", name)][1], ":：", 1)
    if not rest:
        return f"通った道 (道): {title}"
    head, note = split_note(title)
    inside = "beside" in item or "takes" in item
    title = f"{head} (道, {note})" if inside else f"{title} (道)"

    return f"{title}: {rest[0]}"
