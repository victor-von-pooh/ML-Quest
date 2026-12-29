# 役割「式で組み立てる」の式の値が, モデルの値の正負を逆にしても変わらないかを調べ
# る. 全ての式の値が同じなら, 学習しても, f(x, y, z) <= 0 のどちら側が中かは決ま
# らない. 計算はしないので PyTorch を読まない
import ast

from ml_quest.compose_check import used_names
from ml_quest.compose_lines import Reading
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_syntax import (
    constant_number, parse_formula, relation_of
)

# 正負を逆にしたときの, 式の値の変わり方. 同じ値のまま, 正負だけが逆になる, 分か
# らない (掛け算と割り算では, 変わり方も掛け算になる)
SAME, FLIPPED, UNKNOWN = 1, -1, 0

# 初めの引数の正負が逆になると, 値の正負も逆になる関数
ODD = {"d", "at", "mean", "sum", "sin", "tan", "sinh", "tanh", "sign", "real",
       "imag", "conj", "reshape", "roll", "diff", "cumsum", "fft", "ifft",
       "fft2", "ifft2", "transpose", "trace", "stop", "pick", "istft",
       "blur"}

# 初めの引数の正負が逆になっても, 値の変わらない関数
EVEN = {"abs", "cos", "cosh", "norm", "var", "std"}

# 2 つの引数の差の大きさだけで決まる関数
GAPS = {"mse", "mae", "huber"}


def loose_models(reading: Reading, tree: ast.expr) -> list[str]:
    """
    式の値がどちらの正負になるかを, ほかの式から決められないモデルを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    tree: ast.expr
        正負に意味のある式の構文木

    Returns
    ----------
    names: list[str]
        値の正負を逆にしても, 小さくするものと守る条件の値が全て変わらないモデル
        の名前. 重みを読むモデルと学習しないモデルは, 始めから正負が決まっている
        ので除く
    """
    rows = [parse_formula(item["formula"], reading.models)
            for item in reading.terms.values()]
    names = [
        name for name, item in reading.models.items()
        if item.keys() == {"inputs"}
        and not {"weights", "pretrained"} & reading.networks[name].keys()
        and change_of(reading, tree, name) != SAME
        and all(change_of(reading, row, name) == SAME for row in rows)
    ]

    return names


def change_of(reading: Reading, tree: ast.AST, model: str) -> int:
    """
    モデルの値の正負を逆にしたときの, 式の値の変わり方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.AST
        式の構文木
    model: str
        正負を逆にするモデルの名前

    Returns
    ----------
    change: int
        SAME か FLIPPED (確かに言えるときだけ) か UNKNOWN
    """
    parts = [change_of(reading, part, model)
             for part in ast.iter_child_nodes(tree)
             if isinstance(part, (ast.expr, ast.keyword))]
    change = SAME if all(part == SAME for part in parts) else UNKNOWN
    if isinstance(tree, ast.Name):
        change = name_change(reading, tree, model)
    elif isinstance(tree, ast.Call):
        change = call_change(tree, parts[1:], model)
    elif isinstance(tree, ast.Compare):
        # 等しいかどうかは, 両辺の正負を逆にしても変わらない
        pair = paired_change(tree.left, tree.comparators[0], parts)
        change = pair**2 if relation_of(tree) == "==" else change
    elif isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Pow):
        power = constant_number(tree.right)
        if power is not None and power % 1 == 0:
            change = parts[0]**int(power % 2 or 2)
    elif isinstance(tree, ast.BinOp):
        change = (
            paired_change(tree.left, tree.right, parts)
            if isinstance(tree.op, (ast.Add, ast.Sub))
            else parts[0] * parts[1]
        )
    elif isinstance(tree, (ast.UnaryOp, ast.keyword)):
        change = parts[0]
    elif isinstance(tree, ast.Subscript) and parts[1] == SAME:
        change = parts[0]

    return change


def name_change(reading: Reading, tree: ast.Name, model: str) -> int:
    """
    名前の値の変わり方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.Name
        名前
    model: str
        正負を逆にするモデルの名前

    Returns
    ----------
    change: int
        途中の量は, その式の値の変わり方. 繰り返して進める値は, モデルを使って
        いれば UNKNOWN
    """
    if tree.id == model:
        return FLIPPED
    if tree.id in reading.values:
        change = change_of(reading, parse_formula(
            reading.values[tree.id], reading.models
        ), model)
        return change
    used = used_names(tree, Shapes(reading, {}).book)
    change = UNKNOWN if model in used else SAME

    return change


def call_change(tree: ast.Call, parts: list[int], model: str) -> int:
    """
    関数かモデルを呼ぶ式の, 値の変わり方を返す関数

    Parameters
    ----------
    tree: ast.Call
        関数かモデルを呼ぶ式
    parts: list[int]
        引数ごとの, 値の変わり方
    model: str
        正負を逆にするモデルの名前

    Returns
    ----------
    change: int
        値の変わり方
    """
    name = tree.func.id
    change = SAME if all(part == SAME for part in parts) else UNKNOWN
    if name == model:
        change *= FLIPPED
    elif name in GAPS:
        change = paired_change(*tree.args[:2], parts)**2
    elif name in ODD | EVEN and all(part == SAME for part in parts[1:]):
        change = parts[0] if name in ODD else parts[0]**2

    return change


def paired_change(left: ast.expr, right: ast.expr, parts: list[int]) -> int:
    """
    足すか引くか比べる 2 つの式を合わせた, 値の変わり方を返す関数

    Parameters
    ----------
    left: ast.expr
        左の式
    right: ast.expr
        右の式
    parts: list[int]
        それぞれの値の変わり方

    Returns
    ----------
    change: int
        両方が同じ変わり方か, 片方が 0 なら, その変わり方. 違えば UNKNOWN
    """
    first, second = parts[:2]
    if constant_number(left) == 0:
        first = second
    elif constant_number(right) == 0:
        second = first
    change = first if first == second else UNKNOWN

    return change
