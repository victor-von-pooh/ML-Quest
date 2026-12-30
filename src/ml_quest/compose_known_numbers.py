# 役割「式で組み立てる」の, 決まった数に付けた名前 (w = 4) の指す数を調べる部分. 論文の
# 実装では, 軸の番号と大きさに名前を付けて書く
import ast
import math
import operator
from typing import TYPE_CHECKING, Callable, Optional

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
            elif type(value) in (int, float):
                self.found[name] = value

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
        number = listed[place] if isinstance(listed, (list, tuple)) and (
            type(place) is int and -len(listed) <= place < len(listed)
        ) else None

        return number if type(number) in (int, float) else None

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
        if isinstance(tree, ast.Constant) and type(tree.value) in (int, float):
            return tree.value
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
            name = getattr(tree.func, "attr", getattr(tree.func, "id", ""))
            owner = getattr(getattr(tree.func, "value", None), "id", "math")
            if owner == "math":
                work, parts = ROUNDING.get(name), tree.args
        given = [self.number(part) for part in parts] if work else []
        if work is None or None in given or work is operator.pow and (
            max(map(abs, given)) > MOST_POWER
        ):
            return None
        try:
            number = work(*given)
        except (ArithmeticError, TypeError, ValueError):
            return None

        return number if type(number) in (int, float) and (
            math.isfinite(number)
        ) else None
