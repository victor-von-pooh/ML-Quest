# 役割「式で組み立てる」の, 条件を組み合わせる普通の書き方 (!=, &, not など) を,
# この画面で使える計算に直す部分. 式の中の条件の値は 0 か 1 なので, かつは掛け算,
# または は max, 否定は 1 から引く計算と同じ値になる
import ast
import re
from typing import TYPE_CHECKING

from ml_quest.compose_lines import Reading
from ml_quest.formula_syntax import (
    FormulaError, clean_text, constant_number, parse_formula
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# ほかの記号と語から, Python の語. 「|」は絶対値の縦線のことがあり, 「かつ」と「ま
# たは」は名前の一部のことがあるので, 括弧で囲んだ 2 つの間だけを読む
WORDS = (
    (re.compile(r"≠|<>"), "!="),
    (re.compile(r"\s*(?:&&?|∧|(?<=\))\s*かつ\s*(?=\())\s*"), " and "),
    (re.compile(r"\s*(?:∨|(?<=\))\s*(?:\|\|?|または)\s*(?=\())\s*"), " or "),
    (re.compile(r"(?:~|¬|!(?!=))\s*"), "~")
)

# 違うかを比べる記号
UNEQUAL = re.compile(r"!=|≠|<>")

# 直す所のある式 (名前の一部と, 比べる記号の <= などは除く)
LOGICAL = re.compile(r"!=|~|(?<!\w)(?:and|or|not)(?!\w)")


def spelled_logic(checker: "Checker", text: str) -> str:
    """
    条件を組み合わせる書き方を, 同じ値になる計算に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの (0 か 1 の値しか取らない名前を見分ける)
    text: str
        式. 例: mean(round(x) != y), sum((x > 0.2) & (y > 0.5))

    Returns
    ----------
    spelled: str
        直した式. 例: mean(1 - (round(x) == y)), sum((x > 0.2) * (y > 0.5))
        (直す所が無いか, 同じ値だと言い切れなければ, 元の式)
    """
    source = text
    for pattern, word in WORDS:
        source = pattern.sub(word, source)
    source = clean_text(source)
    if not LOGICAL.search(source):
        return text
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return text

    # [ ] の中の条件は行を選ぶ印で, 掛けた数にすると, 0 番目か 1 番目を選ぶ
    inside = any(outer_logic(node.slice) for node in ast.walk(tree)
                 if isinstance(node, ast.Subscript))
    clear = not inside and all(
        is_flag(checker.reading, part) for node in ast.walk(tree)
        for part in combined(node)
    )
    spelled = spliced(source, tree).replace("**", "^") if clear else text

    return spelled


def combined(node: ast.AST) -> list[ast.expr]:
    """
    かつ, または, 否定で組み合わせた 1 つずつを返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    parts: list[ast.expr]
        1 つずつの式 (組み合わせる書き方でなければ空)
    """
    parts = node.values if isinstance(node, ast.BoolOp) else (
        [node.operand] if isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.Not, ast.Invert)) else []
    )

    return parts


def is_logic(node: ast.AST) -> bool:
    """
    直す書き方かを返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    logic: bool
        違うかを比べる式か, かつ, または, 否定なら True
    """
    logic = bool(combined(node)) or isinstance(node, ast.Compare) and (
        len(node.ops) == 1 and isinstance(node.ops[0], ast.NotEq)
    )

    return logic


def outer_logic(node: ast.AST) -> list[ast.expr]:
    """
    直す書き方のうち, 一番外側のものを並べる関数

    Parameters
    ----------
    node: ast.AST
        式

    Returns
    ----------
    found: list[ast.expr]
        式の部分 (後ろに書いた順)
    """
    found, waiting = [], [node]
    while waiting:
        item = waiting.pop()
        if is_logic(item):
            found.append(item)
        else:
            waiting += ast.iter_child_nodes(item)
    found.sort(key=lambda item: item.col_offset, reverse=True)

    return found


def is_flag(
    reading: Reading, node: ast.AST, seen: frozenset = frozenset()
) -> bool:
    """
    0 か 1 の値しか取らない式かを返す関数

    ほかの値では, かつを掛け算に替えると, 違う値になる

    Parameters
    ----------
    reading: Reading
        読んだ行
    node: ast.AST
        式
    seen: frozenset = frozenset()
        調べている途中の量の名前 (互いを使う行で止まらなくなるのを防ぐ)

    Returns
    ----------
    flag: bool
        比べる式と, それを組み合わせた式と, するかしないかを求める値なら True
    """
    if isinstance(node, ast.Subscript):
        return is_flag(reading, node.value, seen)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return is_flag(reading, node.left, seen) and (
            is_flag(reading, node.right, seen)
        )

    # 否定と または を, 引き算と max に直した式
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return constant_number(node.left) == 1 and (
            is_flag(reading, node.right, seen)
        )
    if isinstance(node, ast.Call) and node.args and not node.keywords:
        return isinstance(node.func, ast.Name) and node.func.id == "max" and (
            all(is_flag(reading, item, seen) for item in node.args)
        )
    if not isinstance(node, ast.Name):
        return isinstance(node, ast.Compare) or is_logic(node)
    name = node.id
    if name in reading.values and name not in seen:
        try:
            row = parse_formula(reading.values[name], reading.models, True)
        except FormulaError:
            return False
        return is_flag(reading, row, seen | {name})

    return bool(reading.unknowns.get(name, {}).get("binary"))


def spliced(source: str, node: ast.AST) -> str:
    """
    直す所だけを替え, ほかは書いたままの式を返す関数

    Parameters
    ----------
    source: str
        式の全体
    node: ast.AST
        その中の, 返す部分

    Returns
    ----------
    text: str
        式
    """
    # 構文木の位置は, 文字でなく UTF-8 のバイトで数えた数
    whole, start = source.encode(), node.col_offset
    text = whole[start:node.end_col_offset]
    for item in outer_logic(node):
        before = text[:item.col_offset - start]
        after = text[item.end_col_offset - start:]
        shown = calculated(source, item)

        # x * ~印 の ~ は, 掛け算より先に計算する. ほかの書き方は, 式の途中では初め
        # から括弧に入っている
        alone = before.rstrip()[-1:] in b"([," and (
            after.lstrip()[:1] in b")],"
        )
        if isinstance(item, ast.UnaryOp) and not alone:
            shown = f"({shown})"
        text = before + shown.encode() + after

    return text.decode()


def calculated(source: str, node: ast.expr) -> str:
    """
    直す書き方 1 つを, 同じ値になる計算にする関数

    Parameters
    ----------
    source: str
        式の全体
    node: ast.expr
        直す所

    Returns
    ----------
    text: str
        式
    """
    if isinstance(node, ast.Compare):
        left, right = (grouped(source, part)
                       for part in (node.left, node.comparators[0]))
        text = f"1 - ({left} == {right})"
    elif isinstance(node, ast.UnaryOp):
        text = f"1 - {grouped(source, node.operand)}"
    elif isinstance(node.op, ast.And):
        text = " * ".join(grouped(source, part) for part in node.values)
    else:
        parts = ", ".join(spliced(source, part) for part in node.values)
        text = f"max({parts})"

    return text


def grouped(source: str, node: ast.expr) -> str:
    """
    比べる式と引き算を, 掛けたり比べたりしても計算の順が変わらないように, 括弧
    で囲む関数

    Parameters
    ----------
    source: str
        式の全体
    node: ast.expr
        その中の, 囲む部分

    Returns
    ----------
    text: str
        式 (先に計算する式なら, 囲まない)
    """
    text = spliced(source, node)
    called = isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
    if isinstance(node, ast.Compare) or is_logic(node) and not called:
        text = f"({text})"

    return text
