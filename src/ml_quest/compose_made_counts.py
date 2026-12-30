# 役割「式で組み立てる」の, 学習でも使う乱数から作る値を, 学習した後は好きな数だけ作
# れる式にする部分. 学習の間の z = normal(件数, 8) は, 渡したデータの件数だけ引く.
# 使う値の式には, 作る数を使うときに決められるように, 件数のまま書く
import ast
import copy
from typing import Mapping, Optional

from ml_quest.compose_check import Checker, called_names, used_names
from ml_quest.compose_counts import COUNT, counting
from ml_quest.compose_lines import Reading
from ml_quest.compose_repair import repaired, titled
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_syntax import (
    DRAWS, FormulaError, formula_names, parse_formula
)


def drawn_uses(
    reading: Reading, first: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> dict[tuple[str, int], str]:
    """
    乱数だけから作る使う値の行を, 作る数を決められる式に直す関数

    Parameters
    ----------
    reading: Reading
        直した式を読んだもの (直す所が無いもの)
    first: Reading
        書いたままの式を読んだもの
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録

    Returns
    ----------
    rows: dict[tuple[str, int], str]
        欄の名前と行の番号から, 直した行 (直す行が無ければ空)
    """
    drawn = drawn_rows(reading, Checker(first, data, traits))
    if not drawn:
        return {}
    book, rows = Shapes(reading, data).book, {}
    given = {*data, *reading.places}
    for name, item in reading.uses.items():
        opened = Opened(reading, drawn, book)
        tree = opened.visit(copy.deepcopy(parse_formula(
            item["formula"], reading.models, mixed=True
        )))

        # データも使う値は, 渡したデータの件数だけ作る. 1 つの乱数を 2 か所に書くと,
        # 別の乱数を引くことになる
        if opened.drawn and opened.fits and not (
            used_names(tree, book) & given
        ):
            rows[("uses", reading.lines[("uses", name)][0])] = titled(
                reading, "uses", name, ast.unparse(tree)
            )

    return rows


def drawn_rows(reading: Reading, first: Checker) -> dict[str, str]:
    """
    件数だけ乱数を引くと書いた途中の量を, 作る数を決められる式で返す関数

    Parameters
    ----------
    reading: Reading
        直した式を読んだもの
    first: Checker
        書いたままの式の, 名前の表を持つもの

    Returns
    ----------
    drawn: dict[str, str]
        途中の量の名前から式. 例: z から normal(件数, 8)
    """
    checker, drawn = counting(first), {}
    for name, text in first.reading.values.items():
        if text == reading.values.get(name):
            continue
        fixed = repaired(checker, text, looped=True, sure=True) if (
            checker.formula_message(text, looped=True)
        ) else text
        try:
            tree = parse_formula(fixed, checker.models, mixed=True)
        except FormulaError:
            continue
        if COUNT in formula_names(tree) and {*called_names(tree)} & {*DRAWS}:
            drawn[name] = fixed

    return drawn


class Opened(ast.NodeTransformer):
    # 途中の量の名前を, 乱数を引く所まで式に替える部分
    def __init__(self, reading: Reading, drawn: Mapping[str, str], book):
        # 読んだ行, 件数だけ乱数を引く途中の量の式, 途中の量と繰り返しを保存
        self.reading = reading
        self.rows = drawn
        self.book = book

        # 式に替えた乱数の名前と, 1 つの乱数を 2 か所に書かずに済んだかを用意
        self.drawn: set[str] = set()
        self.fits = True

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """
        乱数から計算する途中の量の名前を, 式に替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        turned: ast.AST
            替えた式 (乱数から計算しない値なら, 受け取ったもの)
        """
        name = node.id
        if name in self.rows:
            self.fits = self.fits and name not in self.drawn
            self.drawn.add(name)
            return parse_formula(self.rows[name], self.reading.models, True)
        if not used_names(node, self.book) & {*self.rows}:
            return node

        # 繰り返しは, 式の中に書けない
        if name not in self.reading.values:
            self.fits = False
            return node
        turned = self.visit(parse_formula(
            self.reading.values[name], self.reading.models, True
        ))

        return turned
