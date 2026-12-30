# 役割「式で組み立てる」の, 全ての組の表と表の列を一緒に計算する式を読む部分.
# K = exp(-(x[:, None] - x[None])^2) の後の K * y は, 1 次元の配列の y なら列ごと, 件数
# x 1 の表の y なら行ごとに掛ける. どちらでも計算が終わるので, 大きさの食い違いとして
# は見つからない
import ast
import functools
import itertools
from typing import Collection, Iterator, Mapping, Optional

from ml_quest.compose_aligned import aligned_formulas, lined_form
from ml_quest.compose_axis_marks import PAIRING
from ml_quest.compose_axis_sources import (
    added_by, is_doubtful, is_stacked, marked_hint, spread_nodes
)
from ml_quest.compose_check import Checker, add_fault
from ml_quest.compose_columns import (
    FIXED, LINE, ONE, names_table, value_view, written_views
)
from ml_quest.compose_fit import value_text, written_trees
from ml_quest.compose_lines import Reading
from ml_quest.compose_repair import rewritten
from ml_quest.compose_shapes import Shapes, is_rows
from ml_quest.formula_book import Book


def settle_crossed(
    reading: Reading, first: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> dict[tuple[str, int], str]:
    """
    全ての組の表と計算する表の列を, 1 次元の配列として読む行に直す関数

    Parameters
    ----------
    reading: Reading
        軸を足す書き方を直した後の, 直す所の無い行 (どちらの向きに使うかを言い切れ
        ない行があれば, 直す所を faults に足す)
    first: Reading
        書いたままの式を読んだもの
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, 入れたときの記録

    Returns
    ----------
    rows: dict[tuple[str, int], str]
        欄の名前と行の番号から, 直した行 (直す行が無ければ空)
    """
    checker, texts = Checker(reading, data, traits), written_formulas(first)
    marked = {name for name, text in texts if PAIRING.search(text)}
    if not marked and not any(
        "@" in text for _, text in written_formulas(reading)
    ):
        return {}
    views = written_views(checker, [text for _, text in texts])
    shapes = Shapes(reading, data)
    found = aligned_formulas(shapes, functools.partial(
        lined_column, checker, marked, views
    ))
    rows = {
        (place, reading.lines[place, name][0]): rewritten(
            reading, place, name, text, fixed
        ) for (place, name, text), fixed in found.items()
    }

    # x[:, None, 0] のように, 件数 x 1 の表と分かって書いた式は, 書いたとおりに計算
    for place, name, tree, sizes, _ in written_trees(
        shapes, ("terms", "measures", "uses")
    ) if marked and not rows else ():
        pairs = (pair for node in ast.walk(tree) for pair in (
            *doubtful_pairs(checker, sizes, node), *(
                crossed_pairs(checker, marked, sizes, node)
                if views != {FIXED} else ()
            )
        ))
        pair = next(pairs, None)
        if pair is not None:
            add_fault(reading, place, name, crossed_message(sizes, *pair))
    if reading.faults:
        reading.notes = []

    return rows


def written_formulas(reading: Reading) -> list[tuple[str, str]]:
    """
    全ての式を, 式の名前と一緒に並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (書いたままの式を読んだものなら, 書いたままの式が並ぶ)

    Returns
    ----------
    texts: list[tuple[str, str]]
        式の名前と式
    """
    texts = [
        *reading.values.items(),
        *((name, text) for name, state in reading.states.items()
          for text in state.values()),
        *((name, item["formula"]) for part in ("terms", "measures", "uses")
          for name, item in getattr(reading, part).items())
    ]
    texts = [(name, text) for name, text in texts if isinstance(text, str)]

    return texts


def doubtful_pairs(
    checker: Checker, shapes: Shapes, node: ast.AST
) -> Iterator[tuple[ast.expr, ast.expr]]:
    """
    1 件に 1 つの数の表に軸を足したことに気付いていないかもしれない組を返す関数

    M[None] - x[:, None] は, M がモデルの出力 (件数 x 1) なら, 軸の数が違っても 1
    件ずつの差になり, 大きさの食い違いとしては見つからない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.AST
        式の部分

    Yields
    ----------
    wide: ast.expr
        軸を足した値から作った値 (1 x 件数 x 1 など)
    few: ast.expr
        軸の少ない値
    """
    for few, wide in itertools.permutations(spread_nodes(node), 2):
        count, sizes = shapes.tree(few) or [], shapes.tree(wide) or []
        if 0 < len(count) < len(sizes) and is_doubtful(
            shapes, wide, few, value_view(checker, few) == LINE
        ) and marked_hint(shapes, wide):
            yield wide, few


def crossed_pairs(
    checker: Checker, marked: Collection[str], shapes: Shapes, node: ast.AST
) -> Iterator[tuple[ast.expr, ast.expr]]:
    """
    全ての組の表と, 1 次元の配列として読むと向きの変わる表の列の組を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    marked: Collection[str]
        軸を足す書き方で書いた式の名前
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.AST
        式の部分

    Yields
    ----------
    wide: ast.expr
        全ての組の表 (件数 x 件数 など) か, 軸を足した値 (件数 x 1 など)
    column: ast.expr
        表の列か, 表の列とほかの値を 1 件ずつ計算した値 (件数 x 1)
    """
    for column, wide in itertools.permutations(spread_nodes(node), 2):
        sizes = shapes.tree(wide) or []
        if is_column(checker, shapes, column) and len(sizes) > 1 and (
            is_rows(sizes[-1])
            or sizes[-1] == 1 and added_by(shapes, wide, len(sizes)) == "stack"
        ) and value_view(checker, wide) != LINE and is_marked(
            shapes.book, wide, marked
        ):
            yield wide, column


def is_column(checker: Checker, shapes: Shapes, node: ast.expr) -> bool:
    """
    表の列から計算した, 件数 x 1 の値かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.expr
        値の構文木

    Returns
    ----------
    column: bool
        1 次元の配列とも, 件数 x 1 の表とも読める値なら True
    """
    sizes = shapes.tree(node) or []
    column = len(sizes) == 2 and is_rows(sizes[0]) and sizes[1] == 1 and (
        value_view(checker, node) not in (FIXED, ONE)
    )

    return column


def lined_column(
    checker: Checker, marked: Collection[str], views: Collection[str],
    shapes: Shapes, node: ast.AST
) -> Optional[tuple[ast.expr, str]]:
    """
    1 次元の配列として読むと決められる表の列と, 直し方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    marked: Collection[str]
        軸を足す書き方で書いた式の名前
    views: Collection[str]
        書いた式で, 表の列をどちらのつもりで使っているか (LINE か FIXED)
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    found: Optional[tuple[ast.expr, str]]
        表の列と, {} に値を入れる書き方 (1 次元の配列と言い切れる列が無ければ None)
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        # 件数 x 1 の表を左に置いた, 件数 の行を持つ値との積は計算できない. 1 次元
        # の配列なら, 件に沿った合計になる
        sizes = shapes.tree(node.right) or []
        columns = [node.left] if sizes and is_rows(sizes[-2:][0]) and (
            is_column(checker, shapes, node.left)
        ) else []
    else:
        columns = [
            column for wide, column in crossed_pairs(
                checker, marked, shapes, node
            ) if is_lined(checker, shapes, wide, views)
        ]
    found = next(((column, lined_form(column)) for column in columns
                  if value_view(checker, column) == LINE), None)

    return found


def is_lined(
    checker: Checker, shapes: Shapes, wide: ast.expr, views: Collection[str]
) -> bool:
    """
    相手の表の列を, 1 次元の配列として読むと言い切れる値かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        その場所での名前ごとの大きさ
    wide: ast.expr
        全ての組の表か, 軸を足した値
    views: Collection[str]
        書いた式で, 表の列をどちらのつもりで使っているか (LINE か FIXED)

    Returns
    ----------
    settled: bool
        次のどれかなら True. 件数 x 1 の表とは計算できない大きさ (7 x 1 など), 1 次
        元の配列として書いた表の列から作った値, モデルの出力の列を選んでから軸を足
        した値 (M[:, 0][:, None])
    """
    rows, last = shapes.tree(wide)[-2:]
    nodes = list(followed_nodes(shapes.book, wide))
    lined = set(views) == {LINE} and any(
        isinstance(item, ast.Subscript) and names_table(item)
        and value_view(checker, item.value) == LINE for item in nodes
    )

    # 1 件ずつの計算なら M のままで済む. 列を外して軸を足し直すのは, 全ての組を作
    # るときだけ
    turned = last == 1 and FIXED not in views and any(
        is_stacked(item) and isinstance(item.args[0], ast.Subscript)
        and names_table(item.args[0])
        and value_view(checker, item.args[0].value) == FIXED
        and (shapes.tree(item.args[0].value) or [])[1:] == [1]
        for item in nodes
    )
    settled = isinstance(rows, int) and rows > 1 or lined or turned

    return settled


def is_marked(
    book: Book, tree: ast.AST, marked: Collection[str]
) -> bool:
    """
    軸を足す書き方で書いた式から作った値かを返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    tree: ast.AST
        値の構文木
    marked: Collection[str]
        軸を足す書き方で書いた式の名前

    Returns
    ----------
    made: bool
        軸を足した値から作った値なら True
    """
    nodes = list(followed_nodes(book, tree))
    made = any(
        isinstance(node, ast.Name) and node.id in marked
        or type(node) is ast.Call and node.func.id == "stack"
        and len(node.args) == 1 for node in nodes
    )

    return made


def followed_nodes(book: Book, tree: ast.AST) -> Iterator[ast.AST]:
    """
    途中の量の式もたどって, 値を作る式の全ての部分を返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    tree: ast.AST
        値の構文木

    Yields
    ----------
    node: ast.AST
        式の部分
    """
    seen, waiting = set(), [tree]
    while waiting:
        for node in ast.walk(waiting.pop()):
            yield node
            if isinstance(node, ast.Name) and node.id in book.rows and (
                node.id not in seen
            ):
                seen.add(node.id)
                waiting.append(book.rows[node.id])


def crossed_message(
    shapes: Shapes, wide: ast.expr, column: ast.expr
) -> str:
    """
    表の列をどちらの向きに使うかを聞く文か, 組の作り直し方の文を返す関数

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    wide: ast.expr
        全ての組の表か, 軸を足した値
    column: ast.expr
        表の列か, 軸の少ない値

    Returns
    ----------
    message: str
        直す所の文
    """
    name = ast.unparse(column).replace("**", "^")
    if not isinstance(column, (ast.Name, ast.Call)):
        name = f"({name})"
    remade = marked_hint(shapes, wide)
    message = (
        f"{value_text(wide, shapes.tree(wide))} と "
        f"{value_text(column, shapes.tree(column))} "
    ) + (
        f"は、軸の数が違います。{remade}" if remade else
        f"の計算では、{name} の値を、行ごとに 1 つずつ使うのか、列ごとに 1 つずつ使"
        f"うのかが決まりません。行ごとなら {name}[:, None, 0]、列ごとなら "
        f"{name}[None, :, 0] と書いてください。"
    )

    return message
