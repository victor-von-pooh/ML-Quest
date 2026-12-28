# 役割「式で組み立てる」の, 測った列の微分の書き直し. 測った値には, 値を作る式
# が無いので, d(y, t) は計算できない. 測った値に合う式を探す課題では, 時刻の順
# に並んだ記録の変化の速さを, 前後の行の差で求める行に書き直して伝える. 計算は
# しないので PyTorch を読まない
import ast
from typing import NamedTuple

from ml_quest.compose_intent import shown_row, written
from ml_quest.compose_laws import crosses_rows, followed_row, reaches
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_shapes import (
    REDUCED, ROWS, SAME_SIZE, SINGLE, Shapes, is_rows
)
from ml_quest.formula_syntax import parse_formula

# 1 行ずつ計算するので, 渡す値の行をそろえれば書き直せる関数
STEADY_CALLS = {*SAME_SIZE, *REDUCED, "cat", "stack", "einsum"}


class Line(NamedTuple):
    # 欄, 行の名前, 式の構文木 (使う値の行では, 後ろに並べる相手が続く)
    place: str
    name: str
    trees: list


def check_slopes(shapes: Shapes) -> None:
    """
    形から探す式がある課題で, 測った列を微分している行と, 前後の行の差に書き直
    すと長さが変わる行を, 直す所に足す関数

    次の行との差では, 行の間隔に比例するずれが残り, そのずれに合わせた別の式が
    選ばれることがある. 前後の行の差なら, 間隔の 2 乗のずれで済む

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    if reading.law is None:
        return
    stepper = Stepper(shapes)
    lines = [line for line in lines_of(reading)
             if any(map(stepper.touches, line.trees))]
    sloped = [line for line in lines if any(
        stepper.is_measured(node) for tree in line.trees
        for node in ast.walk(tree)
    )]
    if not sloped:
        return
    rows = [stepped_row(stepper, line) for line in lines]
    if not stepper.ready:
        rows, lines = [""] * len(sloped), sloped
    changed = [(line, row) for line, row in zip(lines, rows)
               if row != reading.lines[line[:2]][1]]
    others = [line.name for line, _ in changed if line != sloped[0]]
    for line, row in changed:
        if line not in sloped:
            message = (
                "前後の行の差で書いた値は、初めと終わりの行がありません。一緒に"
                "使う値の長さもそろえてください。"
            )
        else:
            node = next(node for tree in line.trees for node in ast.walk(tree)
                        if stepper.is_measured(node))
            message = slope_message(stepper, node, bool(row))
            if row and others and line == sloped[0]:
                message += (
                    f"「{'」「'.join(others)}」の行も、一緒に書き直してくださ"
                    "い。この行は、"
                )
        number, shown = reading.lines[line[:2]]
        reading.faults.append(Fault(line.place, number, shown, message, row))


def slope_message(stepper: "Stepper", node: ast.Call, ready: bool) -> str:
    """
    測った列の微分を計算できないことと, 前後の行の差での書き方を伝える文を作る
    関数

    Parameters
    ----------
    stepper: Stepper
        書き直すもの
    node: ast.Call
        微分の構文木
    ready: bool
        文の後ろに, そのまま使える行が続くか

    Returns
    ----------
    message: str
        直す所の文
    """
    value, place = node.args[0], node.args[1].id
    message = (
        f"測った値には値を作る式が無いので、{written(node)} は計算できません。行"
        f"が {place} の順に並んでいれば、前後の行の差で書けます。"
    )
    if ready:
        return message

    # 1 件の中に時刻が並ぶ記録では, 件でなく, 中の軸に沿って差を取る
    sizes = stepper.shapes.tree(node.args[1]) or []
    head = ":, " if len(sizes) == 2 and sizes[1] != 1 else ""
    if head:
        message = message.replace("行が ", "1 件の中の値が ").replace(
            "前後の行の差", "前後の値の差"
        )
    named = isinstance(value, ast.Name)
    name = value.id if named else "v"
    message += (
        f"例: 「({name}[{head}2:] - {name}[{head}:-2]) / ({place}[{head}2:] - "
        f"{place}[{head}:-2])」"
        + ("" if named else f" (v は {written(value)} の値)")
        + f"。初めと終わりの値が減るので、一緒に使う値は「{place}[{head}1:-1]」"
        "のように長さをそろえてください。"
    )

    return message


def lines_of(reading: Reading) -> list[Line]:
    """
    式のある行を, 欄の順に並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[Line]
        途中の量, 繰り返しの状態, 合わせる式, 確認に使う値, 学習の後に使う値
    """
    texts = [
        *(("names", name, [text]) for name, text in reading.values.items()),
        *(("names", name, [str(item["start"]), str(item["next"])])
          for name, item in reading.states.items()),
        *((place, name, [item["formula"], *item.get("beside", [])])
          for place in ("terms", "measures", "uses")
          for name, item in getattr(reading, place).items())
    ]
    lines = [Line(place, name, [
        parse_formula(text, reading.models, mixed=True) for text in given
    ]) for place, name, given in texts]

    return lines


def stepped_row(stepper: "Stepper", line: Line) -> str:
    """
    測った列の微分を, 前後の行の差に替えた行を作る関数

    Parameters
    ----------
    stepper: Stepper
        書き直すもの (書き直せない所があれば ready を False にする)
    line: Line
        替える行

    Returns
    ----------
    row: str
        替えた行 (替える所が無ければ書いた行のまま, 書き直せなければ空)
    """
    shapes, trees = stepper.shapes, list(line.trees)
    reading, book = shapes.reading, shapes.book
    if line.name in reading.states:
        stepper.ready = False
        return ""
    level = max(map(stepper.depth, trees))
    if line.place == "terms":
        # 求める式に付けた名前は, 範囲で選ぶと, 使える形でなくなる
        tree = trees[0]
        sides = [
            followed_row(book, side) if stepper.depth(side) < level
            and reaches(book, side, reading.law) else side
            for side in (tree.left, *tree.comparators)
        ]
        trees = [ast.Compare(left=sides[0], ops=tree.ops,
                             comparators=sides[1:])]
    emitted = [stepper.emit(tree, level) for tree in trees]
    if not stepper.ready:
        return ""
    if list(map(written, emitted)) == list(map(written, line.trees)):
        return reading.lines[line[:2]][1]
    formula, *beside = emitted
    if not beside:
        return shown_row(shapes, line.place, line.name, formula)
    row = (f"{line.name} ({', '.join(map(written, beside))} と並べる): "
           f"{written(formula)}")

    return row


class Stepper:
    def __init__(self, shapes: Shapes):
        # 名前ごとの大きさと, 途中の量をたどるものを保存
        self.shapes = shapes
        self.book = shapes.book

        # 測った列を微分している途中の量の名前を保存
        self.sloped = [name for name, tree in self.book.rows.items()
                       if any(map(self.is_measured, ast.walk(tree)))]

        # 全て書き直せるかの印. 差を取る並びが 2 つ以上あると, 行の順が決まら
        # ない (場所と時刻の格子で測った表など)
        places = {place.id for line in lines_of(shapes.reading)
                  for tree in line.trees for node in ast.walk(tree)
                  if self.is_measured(node) for place in node.args[1:]}
        self.ready = len(places) == 1

    def is_measured(self, node: ast.AST) -> bool:
        """
        測った列の微分かを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        measured: bool
            微分する値が, 測った値だけから計算され, 微分する相手を使っていなけ
            れば True (d(x^2, x) や, 求める式の微分は計算できる)
        """
        if not isinstance(node, ast.Call) or node.func.id != "d":
            return False
        value, *places = node.args
        measured = not any(reaches(self.book, value, name) for name in (
            *self.shapes.reading.models, *self.shapes.reading.outputs
        )) and any(
            reaches(self.book, value, name) for name in self.shapes.data
        ) and not any(self.moves(value, place.id) for place in places)

        return measured

    def moves(self, tree: ast.AST, place: str) -> bool:
        """
        式の値が, 微分する相手によって変わるかを返す関数

        Parameters
        ----------
        tree: ast.AST
            微分する値
        place: str
            微分する相手の名前

        Returns
        ----------
        moved: bool
            途中の量をたどった先も含めて, 使っていれば True (測った列の微分の
            中は, 差に替わるので数えない. d(d(y, t), t) も差で書ける)
        """
        if isinstance(tree, ast.Name):
            row = self.book.rows.get(tree.id)
            moved = tree.id == place or (
                row is not None and self.moves(row, place)
            )
        else:
            moved = not self.is_measured(tree) and any(
                self.moves(child, place)
                for child in ast.iter_child_nodes(tree)
            )

        return moved

    def touches(self, tree: ast.AST) -> bool:
        """
        測った列の微分を使う式かを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        touched: bool
            途中の量をたどった先も含めて, 使っていれば True
        """
        touched = any(map(self.is_measured, ast.walk(tree))) or any(
            reaches(self.book, tree, name) for name in self.sloped
        )

        return touched

    def is_along(self, node: ast.AST) -> bool:
        """
        測った行の順に並んだ値かを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        along: bool
            先頭の軸が件数なら True (大きさが分からなければ, 書き直せない)
        """
        sizes = self.shapes.tree(node)
        if sizes is None or None in sizes[:1]:
            self.ready = False
        along = bool(sizes) and is_rows(sizes[0])

        return along

    def depth(self, node: ast.AST) -> int:
        """
        書き直した値で, 初めと終わりから何行ずつ減るかを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        depth: int
            減る行の数 (まとめた 1 つの数など, 行の順に並ばない値は 0)
        """
        if not self.is_along(node):
            return 0
        steps = 0
        if isinstance(node, ast.Name):
            row = self.book.rows.get(node.id)
            inner = self.given(node) if row is None else [row]
        elif self.is_measured(node):
            value, places = self.slope(node)
            sizes = [self.shapes.tree(item) for item in (value, *node.args)]
            if sizes[0] not in ([ROWS], [ROWS, 1]) or any(
                item != sizes[0] for item in sizes
            ):
                self.ready = False
            inner, steps = [value, *node.args[1:]], len(pairs_of(places))
        elif isinstance(node, ast.Subscript):
            inner = [node.value]
        else:
            inner = getattr(node, "args", None) or [
                child for child in ast.iter_child_nodes(node)
                if isinstance(child, ast.expr)
            ]
        depth = max(map(self.depth, inner), default=0) + steps

        return depth

    def slope(self, node: ast.Call) -> tuple[ast.expr, list[str]]:
        """
        測った列の微分を, 微分する値と, 微分する相手の並びに分ける関数

        微分した値をもう一度微分する所は, 差の差を取るとずれが大きくなるので, 2
        回の微分にまとめる

        Parameters
        ----------
        node: ast.Call
            微分の構文木. 例: d(速さ, t) (速さ = d(角度, t))

        Returns
        ----------
        value: ast.expr
            微分する値. 例: 角度
        places: list[str]
            微分する順の, 相手の名前. 例: ["t", "t"]
        """
        value, places = node.args[0], [item.id for item in node.args[1:]]
        inner = followed_row(self.book, value)
        if self.is_measured(inner):
            value, earlier = self.slope(inner)
            places = [*earlier, *places]

        return value, places

    def given(self, node: ast.Name) -> list[ast.expr]:
        """
        括弧なしで書いたモデルに渡る値を返す関数

        Parameters
        ----------
        node: ast.Name
            名前の構文木

        Returns
        ----------
        given: list[ast.expr]
            受け取る値の名前 (モデルでなければ空)
        """
        given = [ast.Name(id=name)
                 for name in self.book.models.get(node.id, ())]

        return given

    def emit(self, node: ast.AST, level: int, shift: int = 0) -> ast.AST:
        """
        測った列の微分を前後の行の差に替え, 行をそろえた式を作る関数

        Parameters
        ----------
        node: ast.AST
            式の部分
        level: int
            初めと終わりから除く行の数
        shift: int = 0
            何行後の値を使うか (負なら前)

        Returns
        ----------
        emitted: ast.AST
            替えた式 (書き直せない所があれば, ready を False にする)
        """
        if not self.is_along(node):
            return self.pooled(node)
        if self.is_measured(node):
            value, places = self.slope(node)
            return self.gap(value, pairs_of(places), level, shift)
        if isinstance(node, ast.Name):
            given = self.given(node)
            if given and (level, shift) != (self.depth(node), 0):
                return ast.Call(func=node, keywords=[], args=[
                    self.emit(item, level, shift) for item in given
                ])
            return sliced(node, level - self.depth(node), shift)
        if crosses_rows(self.book, node, self.shapes.data, True):
            self.ready = False
        elif isinstance(node, ast.Subscript):
            # y[:, 0] は y[1:-1, 0] に替える
            parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [
                node.slice
            ]
            value = self.emit(node.value, level, shift)
            if isinstance(value, ast.Subscript) and isinstance(
                value.slice, ast.Slice
            ):
                value, parts = value.value, [value.slice, *parts[1:]]
            index = parts[0] if len(parts) == 1 else ast.Tuple(elts=parts)
            return ast.Subscript(value=value, slice=index)
        elif isinstance(node, ast.Call) and not (
            node.func.id in STEADY_CALLS or node.func.id in self.book.models
        ) or isinstance(node, ast.BinOp) and isinstance(
            node.op, ast.MatMult
        ):
            self.ready = False

        return self.rebuilt(node, level, shift)

    def pooled(self, node: ast.AST) -> ast.AST:
        """
        行の順に並ばない値の中の, 測った列の微分を替える関数

        Parameters
        ----------
        node: ast.AST
            式の部分. 例: mean(abs(f(x, v) - d(v, t)))

        Returns
        ----------
        emitted: ast.AST
            替えた式 (書き直せない所があれば, ready を False にする)
        """
        if isinstance(node, ast.Name) or not self.touches(node):
            return node
        level = 0
        if isinstance(node, ast.Call):
            level = max(map(self.depth, node.args), default=0)
            usable = node.func.id in (*REDUCED, *SINGLE, *SAME_SIZE)
        else:
            usable = not isinstance(node, ast.Subscript) and not (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.MatMult)
            )
        self.ready = self.ready and usable

        return self.rebuilt(node, level, 0)

    def rebuilt(self, node: ast.AST, level: int, shift: int) -> ast.AST:
        """
        計算の種類は変えずに, 中の値だけを替えた式を作る関数

        Parameters
        ----------
        node: ast.AST
            式の部分
        level: int
            初めと終わりから除く行の数
        shift: int
            何行後の値を使うか (負なら前)

        Returns
        ----------
        emitted: ast.AST
            替えた式
        """
        emitted = node
        if isinstance(node, ast.Call):
            emitted = type(node)(
                func=node.func, keywords=node.keywords,
                args=[self.emit(item, level, shift) for item in node.args]
            )
        elif isinstance(node, ast.UnaryOp):
            emitted = ast.UnaryOp(
                op=node.op, operand=self.emit(node.operand, level, shift)
            )
        elif isinstance(node, ast.BinOp):
            emitted = ast.BinOp(left=self.emit(node.left, level, shift),
                                op=node.op,
                                right=self.emit(node.right, level, shift))
        elif isinstance(node, ast.Compare):
            emitted = ast.Compare(
                left=self.emit(node.left, level, shift), ops=node.ops,
                comparators=[self.emit(item, level, shift)
                             for item in node.comparators]
            )

        return emitted

    def gap(
        self, value: ast.expr, pairs: list[tuple[str, int]], level: int,
        shift: int
    ) -> ast.expr:
        """
        微分の代わりに, 前後の行の差で変化の速さを求める式を作る関数

        行の間隔が一定でない記録でも使える

        Parameters
        ----------
        value: ast.expr
            微分する値
        pairs: list[tuple[str, int]]
            差を取る並びの名前と, 続けて微分する回数 (1 か 2)
        level: int
            初めと終わりから除く行の数
        shift: int
            何行後の値を使うか (負なら前)

        Returns
        ----------
        slope: ast.expr
            変化の速さか, 速さの変化の式
        """
        if not pairs:
            return self.emit(value, level, shift)
        *rest, (place, count) = pairs
        before, here, after = (
            (self.gap(value, rest, level, shift + move),
             self.emit(ast.Name(id=place), level, shift + move))
            for move in (-1, 0, 1)
        )
        slope = ratio(before, after)
        if count == 2:
            change = ast.BinOp(left=ratio(here, after), op=ast.Sub(),
                               right=ratio(before, here))
            slope = ast.BinOp(
                left=ast.BinOp(left=ast.Constant(value=2), op=ast.Mult(),
                               right=change),
                op=ast.Div(), right=slope.right
            )

        return slope


def ratio(
    first: tuple[ast.expr, ast.expr], last: tuple[ast.expr, ast.expr]
) -> ast.BinOp:
    """
    2 つの行の間の, 変化の速さの式を作る関数

    Parameters
    ----------
    first: tuple[ast.expr, ast.expr]
        前の行の値と時刻
    last: tuple[ast.expr, ast.expr]
        後の行の値と時刻

    Returns
    ----------
    slope: ast.BinOp
        値の差を時刻の差で割る式
    """
    value, place = (ast.BinOp(left=after, op=ast.Sub(), right=before)
                    for before, after in zip(first, last))
    slope = ast.BinOp(left=value, op=ast.Div(), right=place)

    return slope


def pairs_of(places: list[str]) -> list[tuple[str, int]]:
    """
    微分する相手を, 続けて 2 回ずつの組にまとめる関数

    Parameters
    ----------
    places: list[str]
        微分する順の, 相手の名前. 例: ["t", "t", "t"]

    Returns
    ----------
    pairs: list[tuple[str, int]]
        名前と回数. 例: [("t", 2), ("t", 1)]
    """
    pairs: list[tuple[str, int]] = []
    for place in places:
        if pairs and pairs[-1] == (place, 1):
            pairs[-1] = (place, 2)
        else:
            pairs.append((place, 1))

    return pairs


def sliced(node: ast.Name, level: int, shift: int) -> ast.expr:
    """
    初めと終わりの行を除き, 前か後ろにずらした値の式を作る関数

    Parameters
    ----------
    node: ast.Name
        名前
    level: int
        初めと終わりから除く行の数
    shift: int
        何行後の値を使うか (負なら前)

    Returns
    ----------
    chosen: ast.expr
        例: y[2:], y[1:-1], y (除く行が無いとき)
    """
    lower, upper = level + shift, level - shift
    chosen = node if not (lower or upper) else ast.Subscript(
        value=node, slice=ast.Slice(
            lower=ast.Constant(value=lower) if lower else None,
            upper=ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=upper))
            if upper else None
        )
    )

    return chosen
