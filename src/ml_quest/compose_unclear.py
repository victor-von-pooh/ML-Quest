# 役割「式で組み立てる」の, 書いた式だけでは意味を決められない条件と番号の書き方を,
# 学習の前に止める部分. 次のような, 道具によって計算の違う書き方が当たる
#
# - 条件どうしの足し算: PyTorch では「または」, 式では成り立つ数
# - 入れたデータの列で件を選ぶ式: 条件か番号か
# - max(1) の結果に付けた [0]: PyTorch では値の全て, NumPy では 1 件目の値
# - 番号に付けた ^ 1: PyTorch では隣の番号, 式では累乗
import ast
from typing import TYPE_CHECKING, Iterator, Optional

from ml_quest.compose_chosen import bracketed
from ml_quest.compose_kinds import spliced, written_formulas
from ml_quest.compose_lines import Fault
from ml_quest.compose_masks import is_condition, is_joined
from ml_quest.compose_same_calls import called, constant, picked_ways
from ml_quest.compose_sized import (
    CountedShapes, asked_axis, is_picked, likely_sizes
)
from ml_quest.formula_syntax import FormulaError, clean_text, parse_formula

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 整数を返す関数. PyTorch では, ^ が累乗でなく, 2 進数の桁ごとの計算になる
WHOLE = ("argmax", "argmin", "argsort", "int", "arange", "randint")

# 渡した列の値を, 整数に変えずに返す関数
PASSING = ("reshape", "view", "squeeze", "flatten", "stop", "detach")


def undecided_picks(checker: "Checker") -> Iterator[Fault]:
    """
    名前を付けた組で選ぶ所と, 組から選ぶ所のうち, 決められないものを返す関数

    組の行を max(x, dim=1) や [2, 0] に直した後では見分けられないので, 直す前に確か
    める

    Parameters
    ----------
    checker: Checker
        書いたままの行を読んだもの

    Yields
    ----------
    fault: Fault
        直す所. 例: 良い = x.max(1) の後の 良い[0], 番号 = 2, 0 の後の x[番号]
    """
    for place, name, text in written_formulas(checker.reading):
        for node in ast.walk(written_tree(text)):
            message = isinstance(node, ast.Subscript) and (
                both_tools_message(checker, clean_text(text), node)
                or paired_index_message(checker, clean_text(text), node)
            )
            if message:
                number, shown = checker.reading.lines.get(
                    (place, name), (0, text)
                )
                yield Fault(place, number, shown, message)


def both_tools_message(
    checker: "Checker", source: str, node: ast.Subscript
) -> str:
    """
    NumPy と PyTorch で違う値になる, 組に付けた [0] か [1] の直す所の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Subscript
        選んだ所. 例: 良い[0]

    Returns
    ----------
    message: str
        直す所の文 (名前を付けた組でないか, どちらかに決まるなら空)
    """
    (_, first), certain = picked_ways(checker, source, node)
    if not isinstance(node.value, ast.Name) or not first or certain:
        return ""
    pick = constant(node.slice)
    part = "values" if pick == 0 else "indices"
    message = (
        f"「{ast.get_source_segment(source, node)}」は PyTorch では全ての件の値"
        f"、NumPy では {pick + 1} 件目の値なので、どちらかを決められません。PyTor"
        f"ch の書き方なら「{node.value.id}.{part}」、NumPy の書き方なら「{first}」"
        "と書いてください。"
    )

    return message


def paired_index_message(
    checker: "Checker", source: str, node: ast.Subscript
) -> str:
    """
    「番号 = 2, 0」と並べた数だけで選ぶ所の, 直す所の文を返す関数

    Python では x[2, 0] と同じ 1 つの要素だが, 式では並べた番号の件になる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Subscript
        選んだ所. 例: x[番号]

    Returns
    ----------
    message: str
        直す所の文 (そういう所でなければ空)
    """
    name = node.slice.id if isinstance(node.slice, ast.Name) else ""
    written = checker.reading.values.get(name, "")
    if not isinstance(written_tree(written), ast.Tuple):
        return ""
    value = ast.get_source_segment(source, node.value)
    inside = written.strip().strip("()")
    message = (
        f"「{value}[{name}]」は Python では 1 つの要素、この画面では並べた番号の"
        f"件を選ぶ式です。1 つの要素なら「{value}[{inside}]」と書いてください。並"
        f"べた番号の件なら、{name} の行を「{name}: {inside}」と書いてください。"
    )

    return message


def written_tree(text: str) -> ast.AST:
    """
    書いたままの式の構文木を返す関数

    Parameters
    ----------
    text: str
        式. 例: 良い[0].mean()

    Returns
    ----------
    tree: ast.AST
        構文木 (読めなければ, 何も書いていない式)
    """
    try:
        tree = ast.parse(clean_text(text), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        tree = ast.Constant(0)

    return tree


def unclear_message(
    checker: "Checker", text: str, looped: bool = False
) -> str:
    """
    条件か数か, 条件か番号かを決められない所の, 直す所の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: (x > 0) + (y > 0), 損失[done]
    looped: bool = False
        繰り返しの中で計算する式か

    Returns
    ----------
    message: str
        直す所と書き方の文 (無ければ空)
    """
    source = clean_text(text)
    message = next(filter(None, (
        added_message(checker, source, node)
        or flipped_message(checker, source, node)
        or picked_message(checker, source, node, looped)
        or counted_message(checker, source, node, looped)
        for node in ast.walk(written_tree(text))
    )), "").replace("**", "^")

    return message


def added_message(checker: "Checker", source: str, node: ast.AST) -> str:
    """
    条件どうしを + か ^ でつないだ所の, 直す所の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        式の部分

    Returns
    ----------
    message: str
        直す所の文 (条件どうしをつないだ所でなければ空)
    """
    # 「a | b」は絶対値の縦線とも読めるので, 名前も括弧で囲んだ例を出す
    exclusive = is_joined(checker, node, ast.Pow, ast.BitXor)
    sides = [f"({ast.get_source_segment(source, item)})" for item in (
        (node.left, node.right) if exclusive else added(checker, node)
    )]
    if exclusive:
        return (f"条件どうしの「^」は「{' != '.join(sides)}」のように「!=」で"
                "書いてください。")
    message = (
        f"「{' + '.join(sides)}」は条件どうしの足し算です。PyTorch では「また"
        "は」、数の計算では成り立つ数なので、どちらかを決められません。「また"
        f"は」なら「{' | '.join(sides)}」、成り立つ数なら"
        f"「{' + '.join(f'1 * {side}' for side in sides)}」と書いてください。"
    ) if sides else ""

    return message


def added(checker: "Checker", node: ast.AST) -> list[ast.expr]:
    """
    + でつないだ条件を, 書いた順に並べる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        式の部分. 例: (x > 0) + (y > 0) + (z > 0)

    Returns
    ----------
    items: list[ast.expr]
        条件 (足し算でないか, 条件でない値を足しているなら空)
    """
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return []
    left = added(checker, node.left) or (
        [node.left] if is_condition(checker, node.left) else []
    )
    items = [*left, node.right] if left and (
        is_condition(checker, node.right)
    ) else []

    return items


def flipped_message(checker: "Checker", source: str, node: ast.AST) -> str:
    """
    番号に ^ 1 を付けた所の, 直す所の文を返す関数

    累乗のつもりで 1 乗を書くことはまず無い. ^ 2 などは累乗と読む

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        式の部分. 例: argmax(x, dim=1) ^ 1

    Returns
    ----------
    message: str
        直す所の文 (そういう所でなければ空)
    """
    if not isinstance(node, ast.BinOp) or not isinstance(
        node.op, (ast.Pow, ast.BitXor)
    ) or constant(node.right) != 1:
        return ""
    base, seen = node.left, set()
    while isinstance(base, ast.Subscript) or isinstance(base, ast.Name) and (
        base.id not in seen
    ):
        if isinstance(base, ast.Subscript):
            base = base.value
        else:
            seen.add(base.id)
            base = row_tree(checker, base.id)
    if not isinstance(base, ast.Call) or called(checker, base)[0] not in WHOLE:
        return ""
    value = bracketed(source, node.left)
    message = (
        f"「{value} ^ 1」は PyTorch では隣の番号 (0 と 1、2 と 3 の入れ替え)、こ"
        f"の画面では 1 乗です。隣の番号なら「{value} + 1 - 2 * ({value} % 2)」と"
        "書いてください。"
    )

    return message


def picked_message(
    checker: "Checker", source: str, node: ast.AST, looped: bool
) -> str:
    """
    条件か番号かを決められない値で件を選ぶ所の, 直す所の文を返す関数

    種類ごとに求めた値を選ぶ 重み[done] は, 番号としか読めないので止めない. するか
    しないかを求める値では, 同じ数の値を選ぶ所だけを止める

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        式の部分. 例: 損失[done]
    looped: bool
        繰り返しの中で計算する式か

    Returns
    ----------
    message: str
        直す所の文 (そういう所でなければ空)
    """
    if not isinstance(node, ast.Subscript):
        return ""
    part = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) and (
        node.slice.elts
    ) else node.slice
    value, index, shown = (ast.get_source_segment(source, item) or ""
                           for item in (node.value, part, node))
    column = given_column(checker, part)
    sizes = [size[0] for size in likely_sizes(checker, value, looped)
             if size and isinstance(size[0], int)] if column else []
    if any(size and size % CountedShapes.rows == 0 for size in sizes):
        chosen, numbered = (
            shown_with(source, node, part, fixed)
            for fixed in (f"{bracketed(source, part)} == 1", f"int({index})")
        )
        message = (
            f"「{shown}」は {column} の値を番号として、件を選びます。{index} が "
            f"1 の所だけを選ぶなら「{chosen}」、番号で選ぶなら「{numbered}」と書"
            "いてください。"
        )
    elif checker.reading.unknowns.get(index, {}).get("binary") and (
        likely_sizes(checker, value, looped)
        == likely_sizes(checker, index, looped)
    ):
        message = (
            f"「{shown}」は {index} の値 (0 か 1) を番号として、値を選びます。"
            f"{index} が 1 の所の値だけを使うなら「{bracketed(source, node.value)}"
            f" * {index}」と書いてください。"
        )
    else:
        message = ""

    return message


def counted_message(
    checker: "Checker", source: str, node: ast.AST, looped: bool
) -> str:
    """
    P[1:].shape[0] のように, 件を選んだ後の数を使う所の, 直す所の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        式の部分. 例: P[1:].shape[0], len(P[:5])
    looped: bool
        繰り返しの中で計算する式か

    Returns
    ----------
    message: str
        直す所の文 (そういう所でなければ空)
    """
    value, axis = asked_axis(checker, node)
    if value is None:
        return ""
    text = ast.get_source_segment(source, value) or ""
    picked = any(
        -len(sizes) <= axis < len(sizes) and isinstance(sizes[axis], int)
        and is_picked(checker, text, axis, sizes[axis])
        for sizes in likely_sizes(checker, text, looped) if sizes
    )
    message = (
        f"「{ast.get_source_segment(source, node)}」は件を選んだ後の数です。"
        "1 度に計算する件の数で変わるので、決まった数として使えません。平均する"
        f"なら「mean({text}, dim={axis})」と書いてください。"
    ) if picked else ""

    return message


def shown_with(
    source: str, node: ast.expr, part: ast.expr, fixed: str
) -> str:
    """
    選ぶ所の書き方だけを替えた式を返す関数

    Parameters
    ----------
    source: str
        式
    node: ast.expr
        件を選ぶ所. 例: 損失[done, 0]
    part: ast.expr
        そのうち, 件の軸の分. 例: done
    fixed: str
        替える書き方. 例: done == 1

    Returns
    ----------
    text: str
        替えた式. 例: 損失[done == 1, 0]
    """
    whole = spliced(source, {(part.col_offset, part.end_col_offset or 0):
                             fixed}).encode()
    rest = len(source.encode()) - (node.end_col_offset or 0)
    text = whole[node.col_offset:len(whole) - rest].decode()

    return text


def given_column(
    checker: "Checker", node: ast.AST, seen: tuple[str, ...] = ()
) -> str:
    """
    入れたデータの列か, その列だけから計算した値なら, 列の名前を返す関数

    整数に変えた列と, argmax などの番号を返す関数は, 番号としか読めない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        式の部分. 例: done[:, 0], 1 - done
    seen: tuple[str, ...] = ()
        たどっている途中の量の名前 (互いを使う行で止まらなくなるのを防ぐ)

    Returns
    ----------
    column: str
        列の名前 (そういう値でなければ空)
    """
    if isinstance(node, ast.Subscript):
        column = given_column(checker, node.value, seen)
    elif isinstance(node, ast.BinOp):
        sides = [item for item in (node.left, node.right)
                 if constant(item) is None]
        names = [given_column(checker, item, seen) for item in sides]
        column = names[0] if names and all(names) else ""
    elif isinstance(node, ast.Call):
        name, _, given = called(checker, node)
        column = given_column(checker, given[0], seen) if (
            name in PASSING and given
        ) else ""
    elif isinstance(node, ast.Name) and node.id not in seen:
        tree = row_tree(checker, node.id)
        linked = "points_to" in checker.traits.get(node.id, {}) or (
            node.id in checker.reading.graph
        )
        column = given_column(checker, tree, (*seen, node.id)) if (
            tree is not None
        ) else node.id if node.id in checker.data and not linked else ""
    else:
        column = ""

    return column


def row_tree(checker: "Checker", name: str) -> Optional[ast.AST]:
    """
    途中の量の行の, 式の構文木を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        名前

    Returns
    ----------
    tree: Optional[ast.AST]
        構文木 (途中の量でないか, 式を読めなければ None)
    """
    text = checker.reading.values.get(name)
    try:
        tree = parse_formula(text, checker.models, mixed=True) if (
            text is not None
        ) else None
    except FormulaError:
        tree = None

    return tree
