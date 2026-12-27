# 役割「式で組み立てる」の, 式の値の大きさの食い違い. 書き出してから学習の始め
# で止まる前に, その行で伝える. 大きさがはっきり分かる所だけを確かめる (件数や,
# データを読むまで分からない大きさは, 学習のコードが始めに確かめる)
import ast
import itertools
from typing import Iterable, Optional

from ml_quest.compose_lines import Fault
from ml_quest.compose_shapes import (
    OUTSIDE, REDUCED, ROWS, SAME_SIZE, Shapes, Sizes, followed, spread
)
from ml_quest.compose_names import size_text
from ml_quest.formula_book import STEP, Book, Loop
from ml_quest.formula_syntax import formula_names, parse_formula

# 2 つの値の大きさが, 広げずにそろっている必要のある loss
PAIRED = ("mse", "mae", "huber")

# 範囲で選んだ所が空のときの文. mean では学習の始めに止まるが, sum では 0 に
# なって黙って進む
EMPTY_HINT = "で選べる値がありません。"

# 食い違いの文の終わりに付ける, 式の直し方
ALIGN_HINT = "大きさをそろえてください。"
SINGLE_HINT = (
    "式の全体を、合計なら sum( )、平均なら mean( ) で囲んでください。"
)


def misfits(shapes: Shapes) -> list[Fault]:
    """
    全ての式の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    found: list[Fault]
        行ごとの食い違い (無いか, 大きさが分からなければ空)
    """
    reading, book = shapes.reading, shapes.book

    # 繰り返しの式と, その中で使う途中の量 (今の回数の最後の値も確かめる)
    inner = {loop.name: Shapes(reading, shapes.data, loop.name)
             for loop in book.loops.values()}
    trees = [("names", name, loop.nexts[name], inner[loop.name], loop.steps)
             for name, loop in book.owners.items()]
    for loop in book.loops.values():
        trees += [("names", name, book.rows[name], inner[loop.name],
                   loop.steps) for name in loop_rows(book, loop)]

    # 繰り返しの外の式
    outer = Shapes(reading, shapes.data, OUTSIDE)
    written = [(place, name, parse_formula(item["formula"], reading.models,
                                           True))
               for place in ("terms", "measures")
               for name, item in getattr(reading, place).items()]
    trees += [
        *(("names", name, loop.starts[name], outer, None)
          for name, loop in book.owners.items()),
        *(("names", name, book.rows[name], outer, None)
          for name in outer_rows(book, [tree for _, _, tree in written])),
        *((*item, outer, None) for item in written)
    ]
    found, told = [], set()
    for place, name, tree, sizes, steps in trees:
        message = misfit(sizes, tree, steps) or (
            whole_message(sizes, tree) if place != "names" else ""
        )
        if message and (place, name) not in told:
            told.add((place, name))
            number, shown = reading.lines[(place, name)]
            found.append(Fault(place, number, shown, message))

    return found


def empty_slices(shapes: Shapes) -> list[Fault]:
    """
    [ ] の範囲で選んだ所が空になる式を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    found: list[Fault]
        行ごとの食い違い (無ければ空)
    """
    found = [fault for fault in misfits(shapes)
             if EMPTY_HINT in fault.message]

    return found


def loop_rows(book: Book, loop: Loop) -> list[str]:
    """
    繰り返しの次の値の式が使う途中の量を, たどって集める関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    loop: Loop
        繰り返し

    Returns
    ----------
    rows: list[str]
        途中の量の名前
    """
    waiting = [name for tree in loop.nexts.values()
               for name in formula_names(tree)]
    rows: list[str] = []
    while waiting:
        name = waiting.pop()
        if name in book.rows and name not in rows:
            rows.append(name)
            waiting += formula_names(book.rows[name])

    return rows


def outer_rows(book: Book, trees: Iterable[ast.expr]) -> list[str]:
    """
    繰り返しの外で計算する途中の量を, 式からたどって集める関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    trees: Iterable[ast.expr]
        小さくするものと, 確認に使う値の構文木

    Returns
    ----------
    rows: list[str]
        途中の量の名前 (繰り返しの次の値の式だけで使うものは入らない)
    """
    seen: dict[str, None] = {}
    waiting = [name for tree in trees for name in formula_names(tree)]
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen[name] = None
        loop = book.owners.get(name)
        owner = book.outputs.get(name, name)
        inner = [book.rows[name]] if name in book.rows else (
            list(loop.starts.values()) if loop is not None else []
        )
        waiting += [*(item for tree in inner for item in formula_names(tree)),
                    *book.models.get(owner, ())]
    rows = [name for name in seen if name in book.rows]

    return rows


def misfit(shapes: Shapes, tree: ast.AST, steps: Optional[int]) -> str:
    """
    1 つの式の中で, 大きさの合わない所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        式の構文木
    steps: Optional[int]
        繰り返す回数 (繰り返しの中の式でなければ None)

    Returns
    ----------
    message: str
        直す所の文 (無いか, 大きさが分からなければ空)
    """
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.BinOp):
            pair = [node.left, node.right]
            message = (
                product_message(shapes, *pair)
                if isinstance(node.op, ast.MatMult)
                else spread_message(shapes, pair)
            )
        elif isinstance(node, ast.Compare):
            message = spread_message(shapes, [node.left, *node.comparators])
        elif isinstance(node, ast.Subscript):
            message = index_message(shapes, node, steps)
        elif isinstance(node, ast.Call):
            message = call_message(shapes, node)
        else:
            message = ""
        if message:
            return message

    return ""


def value_text(node: ast.AST, sizes: Sizes) -> str:
    """
    式の部分と, その大きさを並べた文を作る関数

    Parameters
    ----------
    node: ast.AST
        式の部分
    sizes: Sizes
        大きさ (件数の軸を含む)

    Returns
    ----------
    text: str
        例: p (8 x 2)
    """
    shape = [size if size is not None else "?" for size in sizes or []]
    text = f"{ast.unparse(node).replace('**', '^')} ({size_text(shape)})"

    return text


def spread_message(
    shapes: Shapes, nodes: list[ast.expr], strict: bool = False
) -> str:
    """
    位置ごとに計算する値の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        計算する値
    strict: bool = False
        1 つだけの軸も広げないか

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    given = [shapes.tree(node) for node in nodes]
    if None in given:
        return ""
    longest = max(len(sizes) for sizes in given)
    for index in range(1, longest + 1):
        axes = {sizes[-index] for sizes in given if len(sizes) >= index}
        known = {axis for axis in axes if isinstance(axis, int)}
        if len(known if strict else known - {1}) > 1:
            message = (
                " と ".join(value_text(node, sizes)
                         for node, sizes in zip(nodes, given))
                + " は、大きさが違うので計算できません。" + ALIGN_HINT
            )
            return message

    # 軸の数の違う値が掛け合わさって広がる所
    pairs = itertools.combinations(zip(nodes, given), 2)
    for (left, first), (right, second) in pairs:
        if is_mixed(first, second):
            message = (
                f"{value_text(left, first)} と {value_text(right, second)} は、"
                "軸の数が違うので計算できません。" + (
                    columns_hint([(left, first), (right, second)])
                    if first[0] == second[0] == ROWS else
                    "件ごとに並びの全てと計算するなら、並びを [[0, 1, 2]] のよう"
                    "な 1 行の表にしてください。"
                )
            )
            return message

    return ""


def columns_hint(pair: list[tuple[ast.expr, list]]) -> str:
    """
    件ごとに 1 つの数と, 件ごとに並んだ数の, 軸の数のそろえ方を返す関数

    Parameters
    ----------
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ (どちらも件数の軸で始まる)

    Returns
    ----------
    hint: str
        そろえ方の文
    """
    # 1 列の値は, 列を選ぶと件ごとに 1 つの数になる
    (_, few), (wide, sizes) = sorted(pair, key=lambda item: len(item[1]))
    hint = "[:, 0] で選んだ所を [:, 0:1] と書くと、軸の数がそろいます。"
    if len(few) == 1 and sizes[1:] == [1]:
        hint = f"{first_column(wide)} と書くと、軸の数がそろいます。"

    return hint


def first_column(node: ast.expr) -> str:
    """
    1 列の値から, 件ごとの数を選ぶ式を作る関数

    Parameters
    ----------
    node: ast.expr
        1 列の値

    Returns
    ----------
    text: str
        例: y[:, 0], (a - b)[:, 0]
    """
    text = ast.unparse(ast.Subscript(
        value=node, slice=ast.parse("x[:, 0]", mode="eval").body.slice,
        ctx=ast.Load()
    )).replace("**", "^")

    return text


def is_mixed(first: list, second: list) -> bool:
    """
    軸の数の違う 2 つの値が, 計算すると両方より大きく広がるかを返す関数

    Parameters
    ----------
    first: list
        1 つ目の大きさ
    second: list
        2 つ目の大きさ

    Returns
    ----------
    mixed: bool
        (件数, 1) と (4,) のように, 全ての組を計算することになるなら True
        (学習のコードは, 別の件どうしを混ぜる書き間違いとして止まる)
    """
    full = spread(first, second)
    if len(first) == len(second) or not first or not second or None in full:
        return False
    mixed = all(
        any(size != 1 and (index >= len(sizes) or sizes[-1 - index] == 1)
            for index, size in enumerate(reversed(full)))
        for sizes in (first, second)
    )

    return mixed


def product_message(shapes: Shapes, left: ast.expr, right: ast.expr) -> str:
    """
    行列の積の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    left: ast.expr
        左の値
    right: ast.expr
        右の値

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    first, second = shapes.tree(left), shapes.tree(right)
    if first is None or second is None:
        return ""
    message = ""
    pair = f"{value_text(left, first)} と {value_text(right, second)}"
    if not first or not second:
        message = f"{pair} は、行列の積 @ で計算できません。1 つの数は * で掛けま" \
                  "す。"
        return message
    ends = (first[-1], second[0] if len(second) == 1 else second[-2])
    if all(isinstance(end, int) for end in ends) and ends[0] != ends[1]:
        message = (
            f"{pair} は、行列の積 @ で計算できません。左の最後の {ends[0]} と、"
            f"右の{'行の数' if len(second) > 1 else '数'} {ends[1]} が違いま"
            "す。" + ALIGN_HINT
        )

    return message


def index_message(
    shapes: Shapes, node: ast.Subscript, steps: Optional[int]
) -> str:
    """
    [ ] の番号や範囲に当たる値が無いことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Subscript
        添字の構文木
    steps: Optional[int]
        繰り返す回数

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    # 2 つ以上を出すモデルの, 何番目かは対象外
    source = node.value
    while isinstance(source, ast.Name) and source.id in shapes.book.rows:
        source = shapes.book.rows[source.id]
    if isinstance(source, ast.Call) and len(
        followed(shapes.reading, source.func.id).get("outputs") or {}
    ) > 1:
        return ""
    sizes = shapes.tree(node.value)
    index = node.slice
    parts = index.elts if isinstance(index, ast.Tuple) else [index]
    if sizes is None:
        return ""
    if len(parts) > len(sizes):
        message = (
            f"{value_text(node.value, sizes)} から [ ] で選べる番号は "
            f"{len(sizes)} つまでです ({len(parts)} つ書いてあります)。"
            if sizes else
            f"{ast.unparse(node.value)} は 1 つの数なので、[ ] で選べません。"
        )
        return message
    for axis, (size, part) in enumerate(zip(sizes, parts), 1):
        if not isinstance(size, int):
            continue
        if isinstance(part, ast.Slice):
            if size and shapes.ranged(size, part) == 0:
                last = f"から {size - 1} まで" if size > 1 else "だけ"
                message = (
                    f"{ast.unparse(node)} {EMPTY_HINT}"
                    f"{value_text(node.value, sizes)} の {axis} つ目の軸にある"
                    f"番号は 0 {last}です。"
                )
                return message
            continue
        looped = any(isinstance(item, ast.Name) and item.id == STEP
                     for item in ast.walk(part))
        places = [part] if not looped else [] if steps is None else [
            LastStep(place).visit(ast.parse(ast.unparse(part), mode="eval")
                                  .body) for place in (0, steps - 1)
        ]
        for place in places:
            number = shapes.count(place, signed=True)
            if number is None or -size <= number < size:
                continue
            when = "" if not looped else (
                f" ({STEP} は 0 から {steps - 1} まで進みます)"
            )
            message = (
                f"{ast.unparse(node)} の番号が {number} になりますが、"
                f"{ast.unparse(node.value)} にあるのは 0 から {size - 1} まで"
                f"です{when}。"
            )
            return message

    return ""


class LastStep(ast.NodeTransformer):
    def __init__(self, place: int):
        # 親クラスのコンストラクタを呼び出す
        super(LastStep, self).__init__()

        # 今の回数に入れる数を保存
        self.place = place

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        今の回数の名前を, 数に替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        replaced: ast.expr
            数 (ほかの名前なら, そのまま)
        """
        replaced: ast.expr = node
        if node.id == STEP:
            replaced = ast.Constant(value=self.place)

        return replaced


def call_message(shapes: Shapes, node: ast.Call) -> str:
    """
    関数に渡した値の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        呼び出しの構文木

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    name = node.func.id
    if name in shapes.reading.models or not node.args:
        return ""
    message = ""
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    if dim is not None and name in (*REDUCED, *SAME_SIZE, "diff", "roll"):
        sizes, axis = shapes.tree(node.args[0]), shapes.count(dim, True)
        if sizes is not None and axis is not None and not (
            -len(sizes) <= axis < len(sizes)
        ):
            last = len(sizes) - 1
            message = f"dim={axis} に当たる軸がありません。" + (
                f"{value_text(node.args[0], sizes)} に付けられるのは、dim=0 "
                + (f"から dim={last} まで" if last else "だけ") + "です。"
                if sizes else
                f"{ast.unparse(node.args[0])} は 1 つの数なので、dim は要りま"
                "せん。"
            )
    elif name in PAIRED:
        message = spread_message(shapes, node.args, strict=True)
    elif name in (*SAME_SIZE, "max", "min") and len(node.args) > 1:
        message = spread_message(shapes, node.args)

    return message


def whole_message(shapes: Shapes, tree: ast.expr) -> str:
    """
    小さくする式か確認に使う値が, 1 つの数にならないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        直す所の文 (守る条件か, 1 つの数になるか, 分からなければ空)
    """
    sizes = shapes.tree(tree)
    if isinstance(tree, ast.Compare) or not sizes or all(
        size in (1, None) for size in sizes
    ):
        return ""
    shape = size_text([size for size in sizes if size is not None])
    rows = f"{ROWS}の分だけ" if sizes[0] == ROWS else f"{shape} 個"
    message = (
        f"式の値が 1 つの数になりません ({rows}並びます)。" + SINGLE_HINT
    )

    return message
