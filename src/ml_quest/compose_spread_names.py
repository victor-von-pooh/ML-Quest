# 役割「式で組み立てる」の, 範囲全体の図にする式で, 点の数だけ並べた値に付ける名前. 並
# べる式は 1 つで 120 文字ほどになるので, 座標が出るたびに式の中に書くと, 直方体を 3
# つ合わせた立体でも, 1 つの式に書ける長さを超える. 名前を付けて途中の量に 1 度だけ書
# けば, 使う人が書いた式とほぼ同じ長さになり, 同じ値を何度も並べ直すこともない
import ast
import itertools
from typing import Any, Iterable

from ml_quest.compose_intent import written
from ml_quest.compose_lines import Reading
from ml_quest.formula_syntax import (
    MAX_DEPTH, MAX_LENGTH, MAX_NODES, FormulaError, normal_name, parse_formula,
    tree_depth
)

# 並べた値の名前の始まり. 後ろに, 並べる前の名前を付ける (無ければ番号)
SPREAD = "並べた"

# 名前を付けて短くする長さ. 比べる式の左と右のどちらもこの長さで, 点の並べ方を後か
# ら足しても, 1 つの式に書ける長さに収まる
SHARE = 0.4


class SpreadNames:
    # 点の数だけ並べた値に, 使う人の書いた名前と重ならない名前を付ける部分. 範囲や
    # 点の数が違えば, 並べる式も違うので, 別の名前になる
    def __init__(self, reading: Reading, taken: Iterable[str]):
        # ほかの使う値のために付けた, 並べる式から名前を保存
        self.known = {reading.values[name]: name for name in reading.spread
                      if name in reading.values}
        self.models = [*reading.models]

        # 使えない名前と, 付けた名前からその式を保存
        self.taken = {*map(normal_name, (
            *taken, *reading.defined, *reading.heads, *reading.rows,
            *reading.uses
        ))}
        self.rows: dict[str, str] = {}

    def named(self, tree: ast.expr, name: str = "") -> ast.Name:
        """
        並べた値の式に, 名前を付ける関数

        Parameters
        ----------
        tree: ast.expr
            並べた値の式の構文木
        name: str = ""
            並べる前の値の名前 (式で書いた値なら空)

        Returns
        ----------
        named: ast.Name
            付けた名前 (同じ式に付けた名前があれば, その名前)
        """
        text = written(tree)
        if text not in self.known:
            head = f"{SPREAD}_{name}" if name else SPREAD
            made = next(made for made in itertools.chain(
                [head] if name else [],
                (f"{head}_{count}" for count in itertools.count(
                    2 if name else 1
                ))
            ) if normal_name(made) not in self.taken)
            self.known[text], self.rows[made] = made, text
            self.taken.add(normal_name(made))

        return ast.Name(self.known[text], ast.Load())

    def fitted(self, tree: ast.expr) -> ast.expr:
        """
        長い式の一部に名前を付けて, 1 つの式に書ける長さにする関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木 (直に使う値を, 名前に替えることがある)

        Returns
        ----------
        tree: ast.expr
            短くした式 (直に使う値が全て名前になっても長ければ, そのまま)
        """
        while not is_short(tree):
            slots = [
                (holder, key) for holder, key in value_slots(tree)
                if not isinstance(holder[key], (ast.Name, ast.Constant))
            ]
            if not slots:
                break
            holder, key = max(
                slots, key=lambda slot: len(written(slot[0][slot[1]]))
            )
            holder[key] = self.named(holder[key])

        return tree

    def is_crowded(self, tree: ast.expr) -> bool:
        """
        名前を付けても, 1 つの式に書ける長さを超えるかを返す関数

        Parameters
        ----------
        tree: ast.expr
            使う値の式の構文木

        Returns
        ----------
        crowded: bool
            使う値の式か, 名前を付けた式の 1 つでも超えれば True. 1 つの関数に, 何百
            もの値を並べた場合
        """
        try:
            for text in (*self.rows.values(), written(tree)):
                parse_formula(text, self.models, mixed=True)
        except FormulaError:
            return True

        return False


def is_short(tree: ast.expr) -> bool:
    """
    点の並べ方を後から足しても, 1 つの式に書ける長さの式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    short: bool
        文字の数, 部品の数, 深さのどれも, 上限の SHARE 倍までなら True
    """
    short = (
        len(written(tree)) <= MAX_LENGTH * SHARE
        and sum(1 for _ in ast.walk(tree)) <= MAX_NODES * SHARE
        and tree_depth(tree) <= MAX_DEPTH * SHARE
    )

    return short


def value_slots(tree: ast.expr) -> list[tuple[Any, Any]]:
    """
    式が直に使う値の, 書いてある所を並べる関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    slots: list[tuple[Any, Any]]
        入れ物とキーの組 (入れ物[キー] が値. 番号と dim=1 などの決まりは含まない)
    """
    slots: list[tuple[Any, Any]] = []
    for key in ("operand", "left", "right", "comparators", "args", "value"):
        part = getattr(tree, key, None)
        if isinstance(part, list):
            slots += [(part, index) for index in range(len(part))]
        elif isinstance(part, ast.expr):
            slots.append((vars(tree), key))

    return slots
