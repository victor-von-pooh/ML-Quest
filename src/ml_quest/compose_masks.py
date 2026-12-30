# 役割「式で組み立てる」の, 名前を付けた条件で件を選ぶ式 (loss[mask]) を, 条件を直に書
# いた式に直す部分. 式の中の条件の値は 0 か 1 なので, 名前のまま番号として使うと, 成り
# 立つ所でなく 0 番目と 1 番目を選ぶ. 条件どうしの ^ も, PyTorch と同じ意味に直す
import ast
import functools
from typing import TYPE_CHECKING, Iterator, Optional

from ml_quest.compose_chosen import bracketed, condition_of, parsed
from ml_quest.compose_same_calls import called, constant, respelled
from ml_quest.formula_syntax import FormulaError, parse_formula

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 条件を渡すと, 条件の並びを返す関数
LOGICAL = ("logical_and", "logical_or", "logical_not", "logical_xor",
           "isnan", "isinf", "isfinite", "any", "all")
CARRYING = ("reshape", "view", "stack", "cat", "transpose", "unsqueeze",
            "squeeze", "flatten", "expand", "repeat", "permute", "roll",
            "flip", "sort", "stop", "detach", "clone")

# 渡した値の全てが条件のときだけ, 条件の並びを返す関数. 「または」と any は max に,
# all は min に直して読む
CHOOSING = ("max", "min")


def spelled_masks(checker: "Checker", text: str) -> str:
    """
    [ ] の中に書いた条件の名前と, 条件どうしの ^ と | を, 読める書き方に直す関数

    直した後は, 条件を直に書いた式と同じように, 条件を掛ける書き方に直すか, 直す所と
    して伝える. ^ は累乗の記号でもあるので, 両側が条件のときだけ, 片方だけが成り立つ
    ことと読む

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: mean(ずれ[印]) (印 = x[:, 0] > 0)

    Returns
    ----------
    spelled: str
        直した式. 例: mean(ずれ[印 == 1]) (条件の名前で選ぶ所が無ければ元の式)
    """
    spelled = respelled(text, functools.partial(rewritten_masks, checker))

    return spelled


def rewritten_masks(
    checker: "Checker", source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    [ ] の中の, 条件の名前で選ぶ所と, 条件どうしの ^ と | を順に返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    tree: ast.AST
        その構文木

    Yields
    ----------
    node: ast.expr
        [ ] の中の, 軸 1 つの分か, ^ か | でつないだ条件
    fixed: str
        比べる式. 例: 印 == 1, (x > 0) != (y > 0), (印) | (y > 0)
    """
    for node in ast.walk(tree):
        # 「|」は絶対値の縦線とも読めるので, 括弧で囲んだ 2 つの間だけを論理の書き
        # 方として読む
        joined = " != " if is_joined(checker, node, ast.Pow, ast.BitXor) else (
            " | " if is_joined(checker, node, ast.BitOr) else ""
        )
        # 「a | b | c」は, 続けて並べたまま, 1 つずつを括弧で囲む
        fixed = joined.join(
            ast.get_source_segment(source, item) or "" if joined == " | "
            and is_joined(checker, item, ast.BitOr)
            else f"({ast.get_source_segment(source, item)})"
            for item in ((node.left, node.right) if joined else ())
        )
        if fixed and fixed != ast.get_source_segment(source, node):
            yield node, f"({fixed})"
        part = masked_part(checker, node)

        # 直に書いた条件と, & などでつないだ条件は, そのまま読める
        if part is not None and condition_of(
            parsed(ast.get_source_segment(source, node) or "")[1]
        ) is None:
            yield part, f"{bracketed(source, part)} == 1"


def is_joined(
    checker: "Checker", node: ast.AST, *marks: type[ast.operator]
) -> bool:
    """
    条件どうしを, 決めた記号でつないだ所かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        式の部分. 例: (x > 0) ^ (y > 0) (^ は, 累乗の記号にそろえて読む)
    *marks: type[ast.operator]
        つなぐ記号の構文木の型

    Returns
    ----------
    joined: bool
        両側が条件なら True
    """
    joined = isinstance(node, ast.BinOp) and isinstance(node.op, marks) and (
        all(is_condition(checker, item) for item in (node.left, node.right))
    )

    return joined


def is_masked(checker: "Checker", value: ast.expr) -> bool:
    """
    条件で選んだ所を含む値かを返す関数

    成り立つ所の数は, 計算するまで決まらない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    value: ast.expr
        値の構文木. 例: P[印]

    Returns
    ----------
    masked: bool
        含むなら True
    """
    masked = any(masked_part(checker, node) is not None
                 for node in ast.walk(value))

    return masked


def masked_part(checker: "Checker", node: ast.AST) -> Optional[ast.expr]:
    """
    [ ] で選ぶ所に書いた, 条件か条件の名前を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        式の部分. 例: ずれ[印] (印 = x > 0)

    Returns
    ----------
    part: Optional[ast.expr]
        条件 (選ぶ所でないか, 番号で選ぶなら None)
    """
    index = node.slice if isinstance(node, ast.Subscript) else None
    part = next((
        item for item in (
            index.elts if isinstance(index, ast.Tuple) else [index]
        ) if is_condition(checker, item)
    ), None)

    return part


def is_condition(
    checker: "Checker", node: Optional[ast.AST], seen: tuple[str, ...] = ()
) -> bool:
    """
    成り立つかどうかの並びになる式かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: Optional[ast.AST]
        式の部分. 例: (x > 0) & (y < 1)
    seen: tuple[str, ...] = ()
        たどっている途中の量の名前 (互いを使う行で止まらなくなるのを防ぐ)

    Returns
    ----------
    asked: bool
        条件なら True (途中の量の名前なら, その式を見る)
    """
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        asked = True
    elif isinstance(node, ast.UnaryOp):
        asked = isinstance(node.op, (ast.Not, ast.Invert)) and (
            is_condition(checker, node.operand, seen)
        )
    elif isinstance(node, ast.BinOp):
        # 条件どうしの掛け算 (両方) と, 1 から引いた条件 (でない) も, 0 か 1 の値. まだ
        # 直していない行の a ^ b (どちらか片方) は, 累乗として読まれている
        first, second = (is_condition(checker, item, seen)
                         for item in (node.left, node.right))
        asked = second and (first and isinstance(
            node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.Pow, ast.Mult)
        ) or isinstance(node.op, ast.Sub) and constant(node.left) == 1)
    elif isinstance(node, ast.Subscript):
        asked = is_condition(checker, node.value, seen)
    elif isinstance(node, ast.Call):
        name, package, given = called(checker, node)
        carried = [listed_first(item) for item in (
            given[:1] if name in CARRYING else given[1:] if name == "where"
            else given if name in CHOOSING else []
        )]
        asked = name in LOGICAL or (name, package) == ("bool", ".") or (
            bool(carried)
            and all(is_condition(checker, item, seen) for item in carried)
        )
    elif isinstance(node, ast.Name) and node.id not in seen:
        try:
            tree = parse_formula(
                checker.reading.values.get(node.id, "0"),
                checker.models, mixed=True
            )
        except FormulaError:
            return False
        asked = is_condition(checker, tree, (*seen, node.id))
    else:
        asked = False

    return asked


def listed_first(node: ast.expr) -> ast.expr:
    """
    [a, b] のように並べて渡した値なら, 初めの 1 つを返す関数

    Parameters
    ----------
    node: ast.expr
        渡した値

    Returns
    ----------
    first: ast.expr
        初めの値 (並べていなければ, 受け取ったもの)
    """
    listed = isinstance(node, (ast.List, ast.Tuple)) and bool(node.elts)
    first = node.elts[0] if listed else node

    return first
