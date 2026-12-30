# 役割「式で組み立てる」の, 決まった数に付けた名前 (w = 4) の指す数を調べる部分. 論文の
# 実装では, 軸の番号と大きさに名前を付けて書く
import ast
import math
import operator
from typing import Any, TYPE_CHECKING, Callable, Optional

from ml_quest.compose_numbers import ARITHMETIC
from ml_quest.formula_syntax import CONSTANTS, clean_text

if TYPE_CHECKING:
    from ml_quest.compose_lines import Reading

# 数だけの計算に使える記号と関数. 整数だけの計算の答えは, Python と同じく整数になる
OPERATORS: dict[type, Callable] = {
    **ARITHMETIC, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod
}
ROUNDING: dict[str, Callable] = {
    "int": int, "round": round, "floor": math.floor, "ceil": math.ceil,
    "max": max, "min": min, "abs": abs, "sqrt": math.sqrt
}

# これより大きい数のべき乗は計算しない (桁が増え続けて終わらなくなることがある)
MOST_POWER = 64


class KnownNumbers:
    def __init__(self, reading: "Reading", rounded: bool = False) -> None:
        """
        式で使うものの行から, 名前の指す数を調べる部分

        Parameters
        ----------
        reading: Reading
            読んだ行
        rounded: bool = False
            floor や max で計算した数と, 並べた数から選んだ数も調べるか. 学習で大
            きさに使えるのは, 四則だけで決まる数

        Returns
        ----------
        None
        """
        self.reading, self.rounded = reading, rounded

        # 名前から数. 決まった数でない名前と, 今たどっている名前は None
        self.found: dict[str, Optional[float]] = {}

    def named(self, name: str) -> Optional[float]:
        """
        名前の指す数を返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        number: Optional[float]
            数 (決まった数でなければ None)
        """
        if name not in self.found:
            # 自分に戻る行を, 終わりなくたどらないようにする
            self.found[name] = None
            value = self.reading.constants.get(
                name, self.reading.values.get(name)
            )
            if isinstance(value, str):
                # まだ直していない dim // heads の行も, 数だけの計算なら読む
                try:
                    self.found[name] = self.number(
                        ast.parse(clean_text(value), mode="eval").body
                    )
                except (SyntaxError, ValueError, RecursionError, MemoryError):
                    pass
            else:
                self.found[name] = settled(value)

        return self.found[name]

    def chosen(self, tree: ast.Subscript) -> Optional[float]:
        """
        並べた数から, 番号で選んだ数を返す関数

        Parameters
        ----------
        tree: ast.Subscript
            選ぶ所. 例: window[0]

        Returns
        ----------
        number: Optional[float]
            数 (並べた数の行の名前でないか, 番号が合わなければ None)
        """
        name = tree.value.id if isinstance(tree.value, ast.Name) else ""
        value = self.reading.constants.get(name, self.reading.values.get(name))
        try:
            listed = ast.literal_eval(value) if isinstance(value, str) else (
                value
            )
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            listed = None
        place = self.number(tree.slice)
        number = settled(listed[place]) if isinstance(
            listed, (list, tuple)
        ) and type(place) is int and -len(listed) <= place < len(listed) else (
            None
        )

        return number

    def number(self, tree: ast.AST) -> Optional[float]:
        """
        数と, 数を指す名前だけの式の値を返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木. 例: 24 // w

        Returns
        ----------
        number: Optional[float]
            値. Python と同じ型になる (ほかの値を使う式と, 計算できない式なら
            None)
        """
        parts: list[ast.expr] = []
        work: Optional[Callable] = None
        if isinstance(tree, ast.Constant):
            return settled(tree.value)
        if isinstance(tree, ast.Name):
            return math.pi if tree.id in CONSTANTS else self.named(tree.id)
        if isinstance(tree, ast.Subscript) and self.rounded:
            return self.chosen(tree)
        if isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.USub):
            work, parts = operator.neg, [tree.operand]
        elif isinstance(tree, ast.BinOp):
            work = (OPERATORS if self.rounded else ARITHMETIC).get(
                type(tree.op)
            )
            parts = [tree.left, tree.right]
        elif isinstance(tree, ast.Call) and self.rounded and tree.args and (
            not tree.keywords
        ):
            work, parts = ROUNDING.get(called_name(tree.func)), tree.args
        given = [self.number(part) for part in parts] if work else []
        if work is None or None in given or work is operator.pow and (
            max(map(abs, given)) > MOST_POWER
        ):
            return None
        try:
            number = settled(work(*given))
        except (ArithmeticError, TypeError, ValueError):
            return None

        return number


def called_name(func: ast.expr) -> str:
    """
    数だけの計算に使う関数の名前を返す関数

    (P * 2).round(k) の round のように値の後に付けた関数は, 渡した数だけの計算では
    ない. 関数の名前だけの呼び出しと, math. の付いた呼び出しだけを読む

    Parameters
    ----------
    func: ast.expr
        呼び出す所の構文木. 例: floor, math.floor

    Returns
    ----------
    name: str
        名前 (値の後に付けた関数なら空)
    """
    if isinstance(func, ast.Name):
        return func.id
    owner = getattr(func, "value", None)
    name = func.attr if isinstance(func, ast.Attribute) and isinstance(
        owner, ast.Name
    ) and owner.id == "math" else ""

    return name


def settled(value: Any) -> Optional[float]:
    """
    計算に使える数だけを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    number: Optional[float]
        数 (数でないか, 小数で表せないほど大きければ None)
    """
    try:
        number = value if type(value) in (int, float) and (
            math.isfinite(value)
        ) else None
    except OverflowError:
        # 桁の多すぎる整数
        number = None

    return number
