# 役割「式で組み立てる」の, 「=」の行の乱数が更新のたびに引き直されることを伝える
# 部分. 決まった正解のつもりで書くと, 学習は最後まで進み, 答えだけが外れる.
# 見分け方は, 求める値やモデルの値と 1 つずつ比べる相手が, 乱数だけから決まること.
# 相手が決まった値に雑音を足したものや, 比べる 2 つが同じ乱数から作ったものなら,
# 引き直すのが正しい
import ast
from itertools import zip_longest
from typing import Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_check import called_names
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_search import is_searched
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.formula_book import PROGRESS, STEP
from ml_quest.formula_syntax import (
    DRAWS, constant_number, formula_names, parse_formula
)

# 2 つの値を 1 つずつ比べる関数
MATCHED = ("mse", "mae", "huber", "bce", "cosine")

# 差の大きさを測る関数
SIZED = ("abs", "norm")

# たくさんの乱数から期待値を見積もる関数. 結果は引き直してもほぼ変わらない
AVERAGED = ("mean", "var", "std")


class Part(NamedTuple):
    # 足し引きする項 1 つの式, その項を書いた途中の量の名前 (小さくする式や確認に
    # 使う値に直に書いた項なら空), 足すなら 1 で引くなら -1
    tree: ast.expr
    owner: str
    sign: int


def check_draws(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    決まった正解のつもりで「=」と書いた乱数の行を, 確認を求める所に足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (notes に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)

    Returns
    ----------
    None
    """
    # 試しながら探す課題では, 「=」の乱数も 1 回だけ引く
    if reading.faults or reading.unfit or reading.law is not None or (
        is_searched(reading)
    ):
        return
    draws = Draws(reading, data)
    names = draws.aims() if draws.drawn else set()
    learned = "求める値" if reading.unknowns else "モデルの値"
    for name in (name for name in reading.values if name in names):
        number, shown = reading.lines[("names", name)]
        example = f"{name}: {reading.values[name]}"

        # 「:」の行の式で使えるのは, 「:」の行の名前だけ
        needed = draws.used(parse_formula(name)) - {name}
        rows = [row for row in reading.values if row in needed]
        if rows:
            example = "".join(f"「{row}: {reading.values[row]}」"
                              for row in (*rows, name))
        reading.notes.append(Fault(
            "names", number, shown,
            f"{name} の乱数は、更新のたびに引き直されます。{learned}と比べる相手"
            "が毎回変わるので、学習しても合いません。1 度だけ引いて使い続けるな"
            "ら、", example
        ))


class Draws:
    # 「=」の行の乱数が, どの値を決めているかをたどるもの
    def __init__(
        self, reading: Reading, data: Mapping[str, Optional[list]]
    ):
        # 読んだ行と, 名前ごとの大きさを保存
        self.reading = reading
        self.shapes = Shapes(reading, data, OUTSIDE)
        self.book = self.shapes.book

        # 途中の量と繰り返しの状態の式から, 乱数を直に書いた名前を保存
        self.rows = {name: [self.book.rows[name]] for name in reading.values}
        self.rows.update({
            name: [loop.starts[name], loop.nexts[name]]
            for name, loop in self.book.owners.items()
        })
        self.drawn = {name for name, trees in self.rows.items()
                      if any(map(draws_directly, trees))}

        # 学習で変わる名前と, 更新のたびに変わる名前 (乱数を除く) を保存
        self.learned = {*reading.unknowns, *reading.models, *reading.outputs}
        self.moving = {*data, *reading.places, *reading.texts, PROGRESS}
        self.moving -= {*reading.values, *reading.constants}

    def used(self, tree: ast.expr) -> set[str]:
        """
        式の計算に要る全ての名前を, 途中の量をたどって返す関数

        繰り返しの状態は 1 つずつたどる. 正解の動きと求める動きを同じ回数だけ進め
        る課題でも, 互いの乱数を使うとはみなさない

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        names: set[str]
            名前 (関数の形で呼んだ関数とモデルも含む)
        """
        calls, names = {*called_names(tree)}, set()
        rest = [*formula_names(tree)]
        while rest:
            name = rest.pop()
            if name in names:
                continue
            names.add(name)
            for row in self.rows.get(name, []):
                calls |= {*called_names(row)}
                rest += formula_names(row)

            # 括弧なしで書いたモデルは, 行に書いた入力を受け取る
            rest += self.book.models.get(name, ())
            rest += [self.book.outputs[name]] if (
                name in self.book.outputs
            ) else []
        names |= calls

        return names

    def sources(self, tree: ast.expr) -> set[str]:
        """
        式の値を決めている乱数を引いた, 途中の量と状態の名前を返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        names: set[str]
            名前 (式に直に書いた乱数は空の文字)
        """
        names = self.used(tree) & self.drawn
        if draws_directly(tree):
            names.add("")

        return names

    def aims(self) -> set[str]:
        """
        求める値やモデルの値と 1 つずつ比べる, 乱数を引く途中の量の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: set[str]
            1 度だけ引く値に直せる, 途中の量の名前
        """
        reading = self.reading
        trees = [parse_formula(item["formula"], reading.models, mixed=True)
                 for item in (*reading.terms.values(),
                              *reading.measures.values())]
        reached = {name for tree in trees for name in self.used(tree)}

        # 求める値で微分する式は, 引き直した課題のそれぞれに合わせて, 途中で値を動
        # かす課題 (meta-learning) の式. 例: at(差, w=w - s * d(差, w))
        every = [*trees, *(row for rows in self.rows.values() for row in rows)]
        reached -= {
            name for tree in every for node in ast.walk(tree)
            if isinstance(node, ast.Call) and node.func.id == "d"
            and {*map(ast.unparse, node.args[1:])} & {*reading.unknowns}
            for name in self.used(node.args[0])
        }
        trees += [self.book.rows[name] for name in reading.values
                  if name in reached]
        names = set()
        for tree in trees:
            for parts in self.compared(tree):
                names |= self.aimed(parts)

        return names

    def compared(self, tree: ast.expr) -> Iterable[list[Part]]:
        """
        式の中で比べている 2 つの値の差を, 足し引きする項に分けて返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Yields
        ----------
        parts: list[Part]
            差の全ての項
        """
        sized = []
        for node in ast.walk(tree):
            sides = []
            if isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators] if isinstance(
                    node.ops[0], ast.Eq
                ) else []
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                power = constant_number(node.right)
                sides = [node.left] if power and power % 2 == 0 else []
            elif isinstance(node, ast.Call) and node.func.id in MATCHED:
                sides = node.args[:2]
            elif isinstance(node, ast.Call) and node.func.id in SIZED:
                sides = node.args[:1]
                sized += sides if node.func.id == "norm" else []
            if sides:
                # 2 つに分けて書いた値も, 初めの値から残りを引いた差とみなす
                yield [part for number, side in enumerate(sides)
                       for part in self.parts(side, "", -1 if number else 1)]

        # 向きだけを比べる式は, 2 つの値の大きさで割る. 例: 1 - abs(sum(a * b))
        # / (norm(a) * norm(b))
        for number, first in enumerate(sized):
            for second in sized[:number]:
                yield [Part(first, "", 1), Part(second, "", -1)]

    def parts(
        self, tree: ast.expr, owner: str = "", sign: int = 1
    ) -> list[Part]:
        """
        式を, 足し引きしている項に分ける関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木
        owner: str = ""
            式を書いた途中の量の名前
        sign: int = 1
            式の全体を足すなら 1, 引くなら -1

        Returns
        ----------
        parts: list[Part]
            項 (足し引きの無い式なら, 式の全体の 1 つ)
        """
        parts = [Part(tree, owner, sign)]
        if isinstance(tree, ast.UnaryOp):
            turned = -sign if isinstance(tree.op, ast.USub) else sign
            parts = self.parts(tree.operand, owner, turned)
        elif isinstance(tree, ast.BinOp) and isinstance(
            tree.op, (ast.Add, ast.Sub)
        ):
            turned = -sign if isinstance(tree.op, ast.Sub) else sign
            parts = [*self.parts(tree.left, owner, sign),
                     *self.parts(tree.right, owner, turned)]
        elif isinstance(tree, ast.BinOp) and isinstance(
            tree.op, (ast.Mult, ast.Div)
        ):
            # 決まった重みを掛けた差は, 差のまま分ける
            pairs = [(tree.left, tree.right)]
            if isinstance(tree.op, ast.Mult):
                pairs.append((tree.right, tree.left))
            for side, other in pairs:
                split = self.parts(side, owner, sign)
                if len(split) > 1 and not (
                    self.used(other) & self.learned or self.sources(other)
                ):
                    return split
        elif isinstance(tree, ast.Name) and tree.id in self.reading.values:
            split = self.parts(self.book.rows[tree.id], tree.id, sign)
            parts = split if len(split) > 1 else parts

        return parts

    def aimed(self, parts: list[Part]) -> set[str]:
        """
        比べている値の項から, 1 度だけ引くつもりに見える乱数を返す関数

        Parameters
        ----------
        parts: list[Part]
            比べている 2 つの値の差の, 全ての項

        Returns
        ----------
        names: set[str]
            途中の量の名前 (引き直すのが正しく見えれば空)
        """
        solved = [part for part in parts
                  if self.used(part.tree) & self.learned]
        others = [part for part in parts if part not in solved]
        shared, given = (
            {name for part in group for name in self.sources(part.tree)}
            for group in (solved, others)
        )

        # 件や点ごとに変わる値を使う式と, 別々に引いた 2 つの標本を比べる式は除く
        if not solved or not shared <= given or any(
            self.used(part.tree) & self.moving for part in parts
        ):
            return set()

        # 求める値に足した乱数と, 足しても引いてもいる乱数 (合計で消える) は, 比
        # べる相手ではない
        signs = {part.sign for part in solved}
        roots = [(part, self.roots(part.tree, part.owner, shared) - shared)
                 for part in others]
        added, taken = (
            {name for part, names in roots if part.sign == sign
             for name in names} for sign in (1, -1)
        )
        free = [(part, names - (added & taken)) for part, names in roots
                if signs != {part.sign}]

        # 決まった値か, 両側に同じだけ入る乱数の値があれば, 残りの乱数は雑音
        if any(formula_names(part.tree) and self.sources(part.tree) <= shared
               for part in others):
            return set()
        made = [(part, names) for part, names in free if names and any(
            self.is_paired(part.tree, item.tree) for item in solved
        )]
        plain = [names for part, names in made if not self.is_noise(part.tree)]
        names = set().union(*(plain or [names for _, names in made]))

        # 直す行だけを残す. 元の行を直せば, それから作る行は直さなくてよい
        chosen = set()
        for name in names & {*self.reading.values}:
            above = self.used(parse_formula(name)) - {name}
            fixed = above.isdisjoint({
                *shared, *names, *self.learned, *self.moving,
                *self.reading.states, STEP
            })
            chosen |= {name} if fixed else set()

        return chosen

    def is_paired(self, drawn: ast.expr, solved: ast.expr) -> bool:
        """
        乱数の値を, 求める値やモデルの値と 1 つずつ比べているかを返す関数

        1 つの値を何件もの乱数と比べる式は, 期待値を小さくする式. 両方を並べ替え
        てから比べる式は, 値の散らばり方を合わせる式

        Parameters
        ----------
        drawn: ast.expr
            乱数の値の式
        solved: ast.expr
            求める値やモデルの値の式

        Returns
        ----------
        paired: bool
            乱数の数だけ, 比べる値もあれば True (分からない大きさは, あるとみなす)
        """
        if all("sort" in self.used(tree) for tree in (drawn, solved)):
            return False
        sizes = [self.shapes.tree(tree) for tree in (drawn, solved)]
        if None in sizes:
            return True
        pairs = zip_longest(*(reversed(size) for size in sizes), fillvalue=1)
        paired = all(many == 1 or one != 1 for many, one in pairs)

        return paired

    def roots(
        self, tree: ast.expr, owner: str, shared: set[str], path: tuple = ()
    ) -> set[str]:
        """
        式の値を決めている乱数を, 雑音と期待値の見積もりを除いて返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木
        owner: str
            式を書いた途中の量の名前
        shared: set[str]
            求める値やモデルの値の計算にも同じだけ入る, 乱数の名前
        path: tuple = ()
            ここまでにたどった, 繰り返しの状態の名前

        Returns
        ----------
        names: set[str]
            乱数を引いた途中の量の名前
        """
        names: set[str] = set()
        children = [node for node in ast.iter_child_nodes(tree)
                    if isinstance(node, ast.expr)]
        if isinstance(tree, ast.Name):
            # 途中の量と, 繰り返しの状態の始めと次の式をたどる
            rows = [] if tree.id in path else self.rows.get(tree.id, [])
            for row in rows:
                names |= self.roots(row, tree.id, shared, (*path, tree.id))
            children = []
        elif isinstance(tree, ast.Call):
            names = {owner} if tree.func.id in DRAWS else names
            children = [] if tree.func.id in AVERAGED else [
                *tree.args, *(item.value for item in tree.keywords)
            ]
        elif isinstance(tree, ast.BinOp) and isinstance(
            tree.op, (ast.Add, ast.Sub)
        ):
            # 名前のある決まった値や, 両側に入る乱数の値に足した乱数は, 雑音
            fixed = any(
                formula_names(part.tree) and self.sources(part.tree) <= shared
                for part in self.parts(tree)
            )
            children = [] if fixed else children
        elif isinstance(tree, ast.BinOp) and isinstance(
            tree.op, (ast.Mult, ast.Div)
        ):
            # 名前のある値に掛ける (1 + 0.1 * normal(32)) は, 雑音
            children = [
                side for side, other in ((tree.left, tree.right),
                                         (tree.right, tree.left))
                if not (formula_names(other) and self.is_shaken(side))
            ]
        for child in children:
            names |= self.roots(child, owner, shared, path)

        return names

    def is_shaken(self, tree: ast.expr) -> bool:
        """
        決まった値の周りに散らばる値かを返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        shaken: bool
            乱数の項と, 乱数を使わない項を足した式なら True
        """
        drawn = [bool(self.sources(part.tree)) for part in self.parts(tree)]
        shaken = any(drawn) and not all(drawn)

        return shaken

    def is_noise(self, tree: ast.expr) -> bool:
        """
        大きさを掛けただけの乱数かを返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        noise: bool
            例: 0.1 * normal(32) なら True
        """
        while isinstance(tree, ast.Name) and tree.id in self.reading.values:
            tree = self.book.rows[tree.id]
        noise = isinstance(tree, ast.BinOp) and isinstance(
            tree.op, (ast.Mult, ast.Div)
        ) and any(isinstance(side, ast.Call) and side.func.id in DRAWS
                  for side in (tree.left, tree.right))

        return noise


def draws_directly(tree: ast.expr) -> bool:
    """
    途中の量をたどらずに, 式に直に書いた乱数があるかを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    drawn: bool
        乱数を引く関数を使っていれば True
    """
    drawn = any(isinstance(node, ast.Call) and node.func.id in DRAWS
                for node in ast.walk(tree))

    return drawn
