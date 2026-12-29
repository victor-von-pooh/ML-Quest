# 役割「式で組み立てる」の, 2 乗した値を 0 にする条件. 意味は 2 乗しない条件と同じ
# だが, 守らせる力が 0 の近くで弱くなり, ずれが残る. 残ったずれも 2 乗で測るので,
# 結果からは気付きにくい. 学習はできるので, 書き出しは止めない
import ast
from typing import Optional

from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_repair import like_written, titled
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import parse_formula

# 守れたかの目安として例に出す, 小さなずれ
GAP = 0.2


def note_squares(reading: Reading, book: Book) -> None:
    """
    2 乗した値を 0 にする条件に, 2 乗を外した行を勧める文を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    book: Book
        途中の量の式をまとめたもの

    Returns
    ----------
    None
    """
    moving = {*reading.unknowns, *reading.models}
    for name, item in reading.terms.items():
        tree = parse_formula(item["formula"], reading.models)
        side = zero_side(tree)
        if side is None:
            continue
        powers: list[int] = []
        plain = without_powers(side, book, moving, powers)
        if not powers:
            continue
        number, shown = reading.lines["terms", name]
        power = powers[0]
        message = (
            f"{power} 乗した値を 0 にする条件は、破った量も {power} 乗で測りま"
            f"す。{GAP:g} のずれが {GAP ** power:.3g} と小さく見え、守らせる力"
            f"も弱くなります。{power} 乗を外しても、条件の意味は同じです。"
        )
        fixed = like_written(f"{ast.unparse(plain)} == 0", shown)
        reading.notes.append(Fault(
            "terms", number, shown, message,
            titled(reading, "terms", name, fixed)
        ))


def zero_side(tree: ast.expr) -> Optional[ast.expr]:
    """
    0 と等しくする条件の, 0 でない方の辺を返す関数

    Parameters
    ----------
    tree: ast.expr
        小さくするものの式の構文木

    Returns
    ----------
    side: Optional[ast.expr]
        辺 (0 と等しくする条件でなければ None)
    """
    if not isinstance(tree, ast.Compare) or len(tree.ops) != 1 or (
        not isinstance(tree.ops[0], ast.Eq)
    ):
        return None
    left, right = tree.left, tree.comparators[0]
    side = left if is_zero(right) else right if is_zero(left) else None

    return side


def is_zero(node: ast.expr) -> bool:
    """
    0 と書いた数かを返す関数

    Parameters
    ----------
    node: ast.expr
        式の部分

    Returns
    ----------
    zero: bool
        0 なら True
    """
    zero = isinstance(node, ast.Constant) and node.value == 0

    return zero


def without_powers(
    node: ast.expr, book: Book, moving: set[str], powers: list[int]
) -> ast.expr:
    """
    一番外側か, 掛け算の中にある偶数乗を外した式を返す関数

    足し算や関数の中の 2 乗を外すと, 条件の意味が変わる (「x^2 + y^2 = 0」や
    「sum(x^2) = 0」は, 全ての値を 0 にする条件). 決まった数だけの 2 乗は, 外し
    ても守りやすさが変わらない

    Parameters
    ----------
    node: ast.expr
        式の部分
    book: Book
        途中の量の式をまとめたもの
    moving: set[str]
        学習で変わる名前
    powers: list[int]
        外した乗数を書き足す並び

    Returns
    ----------
    plain: ast.expr
        偶数乗を外した式
    """
    plain = node
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        power = getattr(node.right, "value", None)
        if isinstance(power, (int, float)) and power > 0 and (
            power % 2 == 0
        ) and any(isinstance(part, ast.Name) and book.reach(part.id) & moving
                  for part in ast.walk(node.left)):
            powers.append(int(power))
            plain = node.left
    elif isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Mult, ast.Div)
    ):
        left = without_powers(node.left, book, moving, powers)
        right = node.right if isinstance(node.op, ast.Div) else (
            without_powers(node.right, book, moving, powers)
        )
        plain = ast.BinOp(left, node.op, right)

    return plain
