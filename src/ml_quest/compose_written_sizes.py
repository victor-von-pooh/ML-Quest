# 役割「式で組み立てる」の, one_hot(番号, 種類の数) や arange(並べる数) の大きさに, 計
# 算して決まる値を書いた所を見つける部分. 学習では, 式を計算する前に大きさを決めるの
# で, 確認を通すと, 学習の始めに止まる
import ast
import re

from ml_quest.compose_known_numbers import KnownNumbers
from ml_quest.compose_lines import Reading
from ml_quest.compose_numbers import NAME, number_of
from ml_quest.compose_shapes import GROUPED, Shapes

# 大きさを書く関数から, 大きさの始まる場所と, 書くもの, 例
SIZED = {
    "one_hot": (1, "one_hot の 2 つ目には、種類の数", "one_hot(番号, 10)"),
    "arange": (0, "arange の括弧の中には、並べる数", "arange(10)"),
    "linspace": (2, "linspace の 3 つ目には、並べる数", "linspace(0, 1, 10)"),
    "reshape": (1, "reshape の 2 つ目からは、変えた後の大きさ",
                "reshape(x, -1, 10)"),
    "zeros": (0, "zeros の括弧の中には、大きさ", "zeros(10, 2)"),
    "ones": (0, "ones の括弧の中には、大きさ", "ones(10, 2)"),
    "normal": (0, "normal の括弧の中には、大きさ", "normal(10, 2)"),
    "uniform": (0, "uniform の括弧の中には、大きさ", "uniform(10, 2)"),
    "eye": (0, "eye の括弧の中には、行の数", "eye(10)"),
    **{name: (2, f"{name} の 3 つ目には、番号の数",
              f"{name}(値, 番号, 10)") for name in GROUPED}
}

# 大きさのほかに, 形を写す値も渡せるので, 数を書いたときだけ確かめる関数. 例:
# zeros(x), sum_at(値, 番号, 頂点)
COPYING = ("zeros", "ones", "normal", "uniform", "eye", *GROUPED)

# 大きさを書く関数の呼び出しと, 並べた値から 1 つを選ぶ所
SIZED_CALL = re.compile(rf"(?<!\w)(?:view|{'|'.join(SIZED)})\s*\(")
CHOSEN = re.compile(rf"(?<![\w.])(?:{NAME})\[\s*-?\s*\d+\s*\]")


def settled_message(shapes: Shapes, node: ast.Call) -> str:
    """
    大きさに, 決まった数でない値を書いていることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        SIZED にある関数の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (決まった数か, 数かどうかが分からなければ空)
    """
    place, wanted, example = SIZED[node.func.id]
    copying = node.func.id in COPYING
    for item in node.args[place:]:
        if copying and any(isinstance(part, (ast.Name, ast.Call))
                           for part in ast.walk(item)):
            continue
        shown = ast.unparse(item).replace("**", "^")
        count = shapes.count(item, signed=True)
        number = number_of(shown) if count is None else count
        rest = node.func.id == "reshape" and number == -1
        reason = "計算して決まる値なので使えません" if (
            is_computed(shapes, item)
        ) else "1 以上の整数ではありません" if number is not None and not rest and (
            number < 1 or number != int(number)
        ) else ""
        if reason:
            return (f"{wanted}を、決まった数で書いてください。例: {example}。"
                    f"「{shown}」は、{reason}。")

    return ""


def is_computed(
    shapes: Shapes, node: ast.expr, seen: frozenset[str] = frozenset()
) -> bool:
    """
    学習の中で計算して決まる値かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        大きさの所に書いた式. 例: int(max(番号)) + 1
    seen: frozenset[str] = frozenset()
        調べている途中の量の名前

    Returns
    ----------
    computed: bool
        関数の値か, データ, 求める値, 繰り返しの値を使う式なら True
    """
    reading, book = shapes.reading, shapes.book
    moving = {*shapes.data, *reading.unknowns, *reading.places,
              *reading.outputs, *book.owners}
    computed = any(
        isinstance(part, ast.Call) or isinstance(part, ast.Name) and (
            part.id in moving or part.id in book.rows
            and part.id not in seen and is_computed(
                shapes, book.rows[part.id], seen | {part.id}
            )
        ) for part in ast.walk(node)
    )

    return computed


def rounded_rows(reading: Reading) -> dict[tuple[str, int], str]:
    """
    決まった数だけから整数を計算する行と, 並べた数から選んだ数を大きさに書いた行を,
    その数を書いた行に直す関数

    学習で大きさに使えるのは, 四則だけで決まる数だけなので, 先に計算しておく

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    rows: dict[tuple[str, int], str]
        欄の名前と行の番号から, 直した行. 例: h = floor(24 / w) は h = 6
    """
    rounded, plain = KnownNumbers(reading, rounded=True), KnownNumbers(reading)
    rows = {}
    for name in reading.values:
        number = rounded.named(name)
        line, row = reading.lines.get(("names", name), (0, ""))
        if type(number) is int and plain.named(name) is None and "=" in row:
            rows[("names", line)] = f"{row.partition('=')[0]}= {number}"
    for (place, _), (line, row) in reading.lines.items():
        if (place, line) not in rows and SIZED_CALL.search(row):
            fixed = CHOSEN.sub(
                lambda found: chosen_text(rounded, found.group()), row
            )
            if fixed != row:
                rows[(place, line)] = fixed

    return rows


def chosen_text(known: KnownNumbers, text: str) -> str:
    """
    並べた数から選んだ整数を返す関数

    Parameters
    ----------
    known: KnownNumbers
        名前の指す数を調べる部分
    text: str
        選ぶ所. 例: window[0]

    Returns
    ----------
    fixed: str
        数. 例: 2 (並べた数の名前でないか, 整数でなければ元のまま)
    """
    number = known.number(ast.parse(text, mode="eval").body)

    return str(number) if type(number) is int else text
