# 役割「式で組み立てる」の, フーリエ変換で書いた畳み込みと相関の大きさの確かめ. 式の
# fft と ifft は, 大きさを保つために長さの平方根で割るので, fft した値どうしを掛け
# て ifft に渡すと, 普通の畳み込みより小さくなる. 学習は止まらずに進み, 求めた値の大
# きさだけが違うので, 書き出す前に, 長さの平方根を掛けた書き方を伝える
import ast
import math
import re
from typing import Iterator, Mapping, NamedTuple, Optional

from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_repair import closing
from ml_quest.compose_shapes import OUTSIDE, Shapes, Size, Sizes
from ml_quest.formula_syntax import constant_number, parse_formula

# 変換と, 戻す変換
FORWARD, BACKWARD = ("fft", "fft2"), ("ifft", "ifft2")

# 渡した値を何倍かすると, 結果も同じ倍になる関数. 前の並びは軸も変えない. 後ろの並
# びは, 軸の大きさが同じときだけ, 同じ軸とみなす
ALIKE = ("conj", "real", "imag", "abs", "roll", "stop")
PASSED = ("reshape", "cat", "stack", "sum", "mean", "max", "min", "sort")

# 渡した値を何倍かしても, 結果が変わらない関数
FREE = ("argmax", "argmin", "argsort", "sign", "angle", "cosine")

# 掛けた数が, 掛けるとよい数と同じとみなす差の割合
CLOSE = 0.01

# 軸 (後ろから数えた番号) ごとの, fft した値を何個掛けたものか. 分からなければ None
Counts = Optional[dict[int, float]]


class Row(NamedTuple):
    # 式の構文木と, 欄と名前, 大きさを求めるもの, 式の値の名前 (小さくする式などでは
    # None)
    tree: ast.expr
    spot: tuple[str, str]
    shapes: Shapes
    name: Optional[str]


class Factor(NamedTuple):
    # 直す ifft, 掛ける数を表す式 (例: sqrt(256)), 今のデータでの値 (決まらなければ
    # None)
    call: ast.Call
    text: str
    size: Optional[float]


class Aim(NamedTuple):
    # 掛けるとよい数 (今の大きさから決まらなければ None) と, 変換する軸
    size: Optional[float]
    axes: list[int]


def fourier_notes(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[Fault]:
    """
    fft した値どうしを掛けて ifft に渡す行に, 大きさを直す書き方を伝える関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    notes: list[Fault]
        行ごとの, 確認を求める所
    """
    if not any("ifft" in shown for _, shown in reading.lines.values()):
        return []
    waves = Waves(reading, data)
    found: dict[tuple[str, str], list[Factor]] = {}
    for row in waves.rows:
        for call in backward_calls(row.tree):
            factor = waves.lacking(row, call)
            if factor is not None:
                found.setdefault(row.spot, []).append(factor)
    notes = [
        waves.note(spot, factors) for spot, factors in found.items()
        if spot in reading.lines
    ]

    return notes


def backward_calls(tree: ast.expr) -> list[ast.Call]:
    """
    式の中の ifft と ifft2 を, 書いた順に並べる関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    calls: list[ast.Call]
        呼び出しの構文木
    """
    calls = sorted(
        (node for node in ast.walk(tree)
         if isinstance(node, ast.Call) and node.func.id in BACKWARD),
        key=lambda node: (node.lineno, node.col_offset)
    )

    return calls


class Waves:
    # fft した値を何個掛けたものかを, 途中の量をたどって数えるもの
    def __init__(
        self, reading: Reading, data: Mapping[str, Optional[list]]
    ):
        # 読んだ行と, 今のデータと, どの軸も 1 つ長いデータでの大きさを保存. 長さが
        # データで決まるかを, 大きさが変わるかで見分ける
        self.reading = reading
        self.data = dict(data)
        self.grown = {name: None if shape is None else [
            size + 1 if isinstance(size, int) else size for size in shape
        ] for name, shape in self.data.items()}
        inner, outer = (Shapes(reading, self.data, place)
                        for place in (None, OUTSIDE))
        self.shapes, self.book = inner, inner.book

        # 全ての式を保存. 繰り返しの中の式は, 1 回分の状態の大きさで見る
        self.rows = [Row(tree, ("names", name), inner, name)
                     for name, tree in self.book.rows.items()]
        for loop in self.book.loops.values():
            stepped = Shapes(reading, self.data, loop.name)
            self.rows += [
                Row(tree, ("names", state), shapes, state)
                for state in loop.starts for tree, shapes in (
                    (loop.starts[state], outer), (loop.nexts[state], stepped)
                )
            ]
        self.rows += [
            Row(parse_formula(item["formula"], reading.models, True),
                (part, name), outer, None)
            for part in ("terms", "measures", "uses")
            for name, item in getattr(reading, part).items()
        ]

        # 式の中の値から, それを使う計算を引く表と, 名前から, 使う所を引く表を保存
        self.parents = {id(child): node for row in self.rows
                        for node in ast.walk(row.tree)
                        for child in ast.iter_child_nodes(node)}
        self.places: dict[str, list[tuple[Row, ast.AST]]] = {}
        for row in self.rows:
            for node in ast.walk(row.tree):
                if isinstance(node, ast.Name):
                    self.places.setdefault(node.id, []).append((row, node))

        # 名前ごとの, 数えた結果と, 数だけで書いた式の値を保存. 同じ名前を何度も使う
        # 式でも, 1 度だけ調べる
        self.found: dict[str, Counts] = {}
        self.numbers: dict[str, Optional[float]] = {}

    def lacking(self, row: Row, call: ast.Call) -> Optional[Factor]:
        """
        ifft に掛けると普通の畳み込みの大きさになる数を返す関数

        Parameters
        ----------
        row: Row
            呼び出しのある式
        call: ast.Call
            ifft か ifft2 の構文木

        Returns
        ----------
        factor: Optional[Factor]
            掛けるとよい数 (fft した値どうしを掛けていないか, もう直してあるか, 大き
            さが結果に効かないなら None)
        """
        given, shapes = call.args[0], row.shapes
        axes, counts = axes_of(call, shapes), self.counts(given, shapes)
        if not axes or not counts:
            return None
        many = {counts.get(axis, 0) for axis in axes}
        if len(many) > 1 or min(many) < 2:
            return None
        half, sizes = (min(many) - 1) / 2, shapes.tree(given)
        today = [size_at(sizes, axis) for axis in axes]
        aim = Aim(math.prod(today)**half if all(
            isinstance(size, int) for size in today
        ) else None, axes)
        if self.is_scaled(given, aim) or not self.is_told(row, call, aim):
            return None
        whole = " * ".join(self.length(call, shapes, axis) for axis in axes)
        text = f"sqrt({whole})" if half == 0.5 else (
            whole if half == 1 else f"({whole})^{half:g}"
        )

        return Factor(call, text, aim.size)

    def counts(self, tree: ast.AST, shapes: Shapes) -> Counts:
        """
        値が, 軸ごとに, fft した値を何個掛けたものかを返す関数

        Parameters
        ----------
        tree: ast.AST
            値の構文木
        shapes: Shapes
            名前ごとの大きさ

        Returns
        ----------
        counts: Counts
            軸から個数 (fft していない値なら空の辞書. 割り算や, 個数の違う値の足し算
            のように, 何個とも言えなければ None)
        """
        counts: Counts = {}
        if isinstance(tree, ast.Name):
            counts = self.named(tree.id, shapes)
        elif isinstance(tree, ast.UnaryOp):
            counts = self.counts(tree.operand, shapes)
        elif isinstance(tree, ast.Subscript):
            counts = kept(shapes, tree, tree.value,
                          self.counts(tree.value, shapes))
        elif isinstance(tree, ast.BinOp):
            left, right = (self.counts(side, shapes)
                           for side in (tree.left, tree.right))
            if isinstance(tree.op, ast.Mult):
                counts = None if None in (left, right) else {
                    axis: left.get(axis, 0) + right.get(axis, 0)
                    for axis in {*left, *right}
                }
            elif isinstance(tree.op, (ast.Add, ast.Sub)):
                counts = self.shared([tree.left, tree.right], shapes)
            elif isinstance(tree.op, ast.Pow):
                times = constant_number(tree.right)
                counts = left if not left else None if times is None else {
                    axis: count * times for axis, count in left.items()
                }
            else:
                counts = left if right == {} and (
                    isinstance(tree.op, ast.Div) or left == {}
                ) else None
        elif isinstance(tree, ast.Call):
            counts = self.called(tree, shapes)

        return counts

    def named(self, name: str, shapes: Shapes) -> Counts:
        """
        名前の値が, fft した値を何個掛けたものかを返す関数

        Parameters
        ----------
        name: str
            名前
        shapes: Shapes
            名前ごとの大きさ

        Returns
        ----------
        counts: Counts
            軸から個数. 繰り返しの状態は, 始めの値も次の値も fft していない値のとき
            だけ空の辞書で, ほかは None
        """
        if name in self.found:
            return self.found[name]
        loop = self.book.owners.get(name)
        if name in self.book.rows:
            # 自分自身に戻る式は無いことを, 先に確かめてある
            self.found[name] = self.counts(self.book.rows[name], shapes)
        elif loop is not None:
            # どの状態も fft していない値とみなしてたどり, 違えば, そうみなして数え
            # た結果を捨てる
            before = dict(self.found)
            self.found.update(dict.fromkeys(loop.starts, {}))
            inside = Shapes(self.reading, self.data, loop.name)
            plain = all(self.counts(tree, inside) == {} for tree in (
                *loop.starts.values(), *loop.nexts.values()
            ))
            if not plain:
                self.found = {**before, **dict.fromkeys(loop.starts)}
        else:
            self.found[name] = {}

        return self.found[name]

    def shared(self, trees: list[ast.expr], shapes: Shapes) -> Counts:
        """
        足すか並べる値が, どれも同じ個数の fft した値を掛けたものなら, 個数を返す関数

        Parameters
        ----------
        trees: list[ast.expr]
            値の構文木
        shapes: Shapes
            名前ごとの大きさ

        Returns
        ----------
        counts: Counts
            軸から個数 (違えば None. 0 はどの個数とも合う)
        """
        found = [self.counts(tree, shapes) for tree in trees
                 if constant_number(tree) != 0]
        counts = (found[0] if all(item == found[0] for item in found)
                  else None) if found else {}

        return counts

    def called(self, call: ast.Call, shapes: Shapes) -> Counts:
        """
        関数かモデルを呼んだ値が, fft した値を何個掛けたものかを返す関数

        Parameters
        ----------
        call: ast.Call
            呼び出しの構文木
        shapes: Shapes
            名前ごとの大きさ

        Returns
        ----------
        counts: Counts
            軸から個数 (モデルの答えは, 大きさも学ぶので空の辞書)
        """
        name, given = call.func.id, call.args
        if name in self.reading.models:
            return {}
        if name in (*FORWARD, *BACKWARD):
            axes = axes_of(call, shapes)
            inner = self.counts(given[0], shapes) or {}
            return None if axes is None else {
                **{axis: count for axis, count in inner.items()
                   if axis not in axes},
                **(dict.fromkeys(axes, 1) if name in FORWARD else {})
            }
        if name == "einsum":
            return self.contracted(call, shapes)
        values = given[1:] if name == "where" else (
            given[:1] if name in ("polar", "roll", "reshape") else given
        )
        counts = self.shared(values, shapes)
        if counts and name == "sqrt":
            counts = {axis: count / 2 for axis, count in counts.items()}
        elif counts and name in PASSED:
            counts = kept(shapes, call, given[0], counts)
        elif name in FREE:
            counts = {}
        elif counts != {} and name not in (*ALIKE, "where", "complex",
                                           "polar"):
            counts = None

        return counts

    def contracted(self, call: ast.Call, shapes: Shapes) -> Counts:
        """
        einsum の値が, fft した値を何個掛けたものかを返す関数

        Parameters
        ----------
        call: ast.Call
            呼び出しの構文木
        shapes: Shapes
            名前ごとの大きさ

        Returns
        ----------
        counts: Counts
            軸から個数 (fft した軸を合計するなら None)
        """
        taken, _, left = call.args[0].value.replace(" ", "").partition("->")
        letters: dict[str, float] = {}
        for marks, item in zip(taken.split(","), call.args[1:]):
            counts = self.counts(item, shapes)
            if counts is None or any(-axis > len(marks) for axis in counts):
                return None
            for axis, count in counts.items():
                letters[marks[axis]] = letters.get(marks[axis], 0) + count
        if not {*letters} <= {*left}:
            return None
        found = {left.index(mark) - len(left): count
                 for mark, count in letters.items()}

        return found

    def length(self, call: ast.Call, shapes: Shapes, axis: int) -> str:
        """
        変換する軸の長さを, 数か, データから数える式で返す関数

        Parameters
        ----------
        call: ast.Call
            ifft か ifft2 の構文木
        shapes: Shapes
            名前ごとの大きさ
        axis: int
            後ろから数えた軸の番号

        Returns
        ----------
        text: str
            長さがデータで変わらなければ数. 変わるなら, fft に渡した値の, その軸の
            値の数を数える式
        """
        size = size_at(shapes.tree(call.args[0]), axis)
        grown = Shapes(self.reading, self.grown, shapes.place)
        forward = any(item.arg == "dim" and constant_number(item.value) >= 0
                      for item in call.keywords)
        counted = []
        for given in self.sources(call.args[0], shapes, axis):
            sizes = shapes.tree(given)
            if size_at(sizes, axis) != size or isinstance(size, int) and (
                size == size_at(grown.tree(given), axis)
            ):
                continue
            option = "" if sizes is not None and len(sizes) == 1 else (
                f", dim={axis + forward * len(sizes or [])}, keepdim=True"
            )
            value = ast.unparse(given).replace("**", "^")
            counted.append(f"count(abs({value}) >= 0{option})")
        text = min(counted, key=len, default=f"{size}")

        return text

    def sources(
        self, tree: ast.AST, shapes: Shapes, axis: int
    ) -> Iterator[ast.expr]:
        """
        掛けた値のもとの, fft に渡した値を, 途中の量をたどって返す関数

        Parameters
        ----------
        tree: ast.AST
            値の構文木
        shapes: Shapes
            名前ごとの大きさ
        axis: int
            変換した軸

        Yields
        ----------
        given: ast.expr
            fft か fft2 に渡した値の構文木 (ほかの軸の fft のように, 形を変えない関
            数は外す)
        """
        waiting, seen = [tree], set()
        while waiting:
            node = waiting.pop(0)
            if isinstance(node, ast.Call) and node.func.id in FORWARD and (
                axis in (axes_of(node, shapes) or ())
            ):
                given = node.args[0]
                while isinstance(given, ast.Call) and given.func.id in (
                    *FORWARD, *BACKWARD, *ALIKE
                ):
                    given = given.args[0]
                yield given
            elif isinstance(node, ast.Name):
                if node.id in self.book.rows and node.id not in seen:
                    waiting.append(self.book.rows[node.id])
                seen.add(node.id)
            else:
                waiting += ast.iter_child_nodes(node)

    def is_scaled(self, tree: ast.AST, aim: Aim) -> bool:
        """
        ifft に渡す前の値に, 長さの平方根をもう掛けてあるかを返す関数

        Parameters
        ----------
        tree: ast.AST
            値の構文木
        aim: Aim
            掛けるとよい数

        Returns
        ----------
        scaled: bool
            掛けてあれば True
        """
        waiting, seen = [tree], set()
        while waiting:
            node = waiting.pop()
            if self.is_root(node, aim):
                return True
            if isinstance(node, ast.Name):
                if node.id in self.book.rows and node.id not in seen:
                    waiting.append(self.book.rows[node.id])
                seen.add(node.id)
            elif isinstance(node, ast.BinOp):
                waiting += factors_of(node)
            elif isinstance(node, ast.Subscript):
                waiting.append(node.value)
            elif isinstance(node, ast.UnaryOp):
                waiting.append(node.operand)
            elif isinstance(node, ast.Call) and node.func.id in (
                *ALIKE, *PASSED, *FORWARD
            ):
                waiting.append(node.args[0])

        return False

    def is_root(self, tree: ast.AST, aim: Aim) -> bool:
        """
        大きさを直すために掛けた, 長さの平方根かを返す関数

        Parameters
        ----------
        tree: ast.AST
            掛けた値の構文木
        aim: Aim
            掛けるとよい数

        Returns
        ----------
        root: bool
            掛けるとよい数とほぼ同じ数か, 長さを数えて使う式なら True. 掛けるとよい
            数が決まらないときは, 平方根を取る数も True
        """
        # 16000^0.5 / 2 のように, ほかの数と一緒に掛けた形も見る
        if any(self.is_root(side, aim) for side in factors_of(tree)):
            return True
        number, nodes = self.number(tree), [
            node for part in self.parts(tree) for node in ast.walk(part)
        ]
        if number is not None and aim.size is not None:
            return math.isclose(number, aim.size, rel_tol=CLOSE)

        # ones は, 長さを数えるほかに, 軸に沿って変わる値を作る式にも使う
        called = {node.func.id for node in nodes if isinstance(node, ast.Call)}
        sizes = self.shapes.tree(tree)
        steady = sizes is not None and all(
            size_at(sizes, axis) in (None, 1) for axis in aim.axes
        )
        counted = "count" in called or steady and "ones" in called
        root = counted and not called & {*FORWARD, *BACKWARD} or (
            number is not None and ("sqrt" in called or any(
                isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
                for node in nodes
            ))
        )

        return root

    def parts(self, tree: ast.AST) -> list[ast.AST]:
        """
        式と, 式が使う途中の量の式を並べる関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        parts: list[ast.AST]
            構文木
        """
        parts, seen = [tree], set()
        for part in parts:
            names = {node.id for node in ast.walk(part)
                     if isinstance(node, ast.Name)} - seen
            seen |= names
            parts += [self.book.rows[name] for name in sorted(names)
                      if name in self.book.rows]

        return parts

    def number(self, tree: ast.AST) -> Optional[float]:
        """
        数だけで書いた式の値を返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        number: Optional[float]
            値 (数だけで書いた式でなければ None)
        """
        number = constant_number(tree)
        if number is None and isinstance(tree, ast.Name) and (
            tree.id in self.book.rows
        ):
            if tree.id not in self.numbers:
                self.numbers[tree.id] = self.number(self.book.rows[tree.id])
            number = self.numbers[tree.id]
        elif number is None and isinstance(tree, ast.Name):
            value = self.reading.constants.get(tree.id)
            number = value if isinstance(value, (int, float)) else None
        elif number is None and isinstance(tree, ast.BinOp):
            left, right = map(self.number, (tree.left, tree.right))
            if None not in (left, right):
                try:
                    number = {
                        ast.Mult: lambda: left * right,
                        ast.Div: lambda: left / right,
                        ast.Pow: lambda: float(left**right),
                        ast.Add: lambda: left + right,
                        ast.Sub: lambda: left - right
                    }.get(type(tree.op), lambda: None)()
                except (ArithmeticError, TypeError):
                    number = None
        elif number is None and isinstance(tree, ast.Call) and (
            tree.func.id == "sqrt"
        ):
            inner = self.number(tree.args[0])
            number = None if inner is None or inner < 0 else math.sqrt(inner)

        return number

    def is_told(self, row: Row, call: ast.Call, aim: Aim) -> bool:
        """
        ifft の値の大きさが結果に効き, 後の計算でも直していないかを返す関数

        Parameters
        ----------
        row: Row
            呼び出しのある式
        call: ast.Call
            ifft か ifft2 の構文木
        aim: Aim
            掛けるとよい数

        Returns
        ----------
        told: bool
            伝えるなら True. 後で長さの平方根を掛けているか, 一番大きい所の番号のよ
            うに, 大きさが変わっても同じ値にしか使わなければ False
        """
        waiting: list[tuple[Row, ast.AST]] = [(row, call)]
        seen: set[str] = set()
        while waiting:
            place, node = waiting.pop()
            felt = self.is_felt(node, aim)
            if felt or felt is None and place.name is None:
                return True
            if felt is None and place.name not in seen:
                seen.add(place.name)
                places = self.places.get(place.name, [])
                if not places:
                    return True
                waiting += places

        return False

    def is_felt(self, node: ast.AST, aim: Aim) -> Optional[bool]:
        """
        値の大きさが, 同じ式の後の計算の結果に効くかを返す関数

        Parameters
        ----------
        node: ast.AST
            ifft か, その値の名前の構文木
        aim: Aim
            掛けるとよい数

        Returns
        ----------
        felt: Optional[bool]
            効くなら True. 後で直しているか, 大きさが残らなければ False. 式の値が,
            同じ倍になるだけなら None
        """
        begun = ast.dump(node)
        while id(node) in self.parents:
            parent = self.parents[id(node)]
            if isinstance(parent, ast.BinOp) and isinstance(
                parent.op, (ast.Mult, ast.Div)
            ):
                divided = isinstance(parent.op, ast.Div)
                other = parent.right if node is parent.left else parent.left

                # r / max(r) のように, 同じ値で割れば, 大きさは残らない
                if divided and any(ast.dump(item) == begun
                                   for item in ast.walk(other)):
                    return False
                if divided and node is parent.right:
                    return True
                if self.is_root(turned(other) if divided else other, aim):
                    return False
            elif isinstance(parent, ast.Call) and parent.func.id in FREE:
                return False
            elif not (
                isinstance(parent, ast.UnaryOp)
                or isinstance(parent, ast.Subscript) and node is parent.value
                or isinstance(parent, ast.Call) and parent.func.id in (
                    *ALIKE, *PASSED
                ) and node in parent.args
            ):
                return True
            node = parent

        return None

    def note(self, spot: tuple[str, str], factors: list[Factor]) -> Fault:
        """
        1 行の, 大きさを直す書き方を伝える文を作る関数

        Parameters
        ----------
        spot: tuple[str, str]
            欄と名前
        factors: list[Factor]
            行の中の, 掛けるとよい数

        Returns
        ----------
        note: Fault
            確認を求める所
        """
        number, shown = self.reading.lines[spot]
        factor = factors[0]
        small = "より、長さの平方根の分だけ小さくなります" if (
            factor.size is None
        ) else (f"の {factor.size:,.0f}" if factor.size >= 1000
                else f"の {factor.size:.4g}") + " 分の 1 の大きさになります"
        names = {node.id for item in factors for part in self.parts(item.call)
                 for node in ast.walk(part) if isinstance(node, ast.Name)}
        unknown = "、".join(name for name in self.reading.unknowns
                           if name in names)
        large = f"求める値の {unknown} は、その分だけ大きく出ます。" if (
            unknown
        ) else ""
        counted = "count(…) は、データから数えた長さです。" if (
            "count(" in factor.text
        ) else ""
        line = scaled_line(shown, factors, [
            call for row in self.rows if row.spot == spot
            for call in backward_calls(row.tree)
        ])
        message = (
            "式の fft と ifft は、値の大きさを保つために、長さの平方根で割りま"
            "す。fft した値どうしを掛けて ifft で戻すと、普通の畳み込みや相関"
            f"{small}。{large}{counted}普通の大きさにするなら、"
        ) + ("" if line else f"ifft の値に {factor.text} を掛けてください。")

        return Fault(spot[0], number, shown, message, line)


def factors_of(tree: ast.AST) -> list[ast.expr]:
    """
    掛け算か割り算の式を, 掛け合わせる値に分ける関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木

    Returns
    ----------
    factors: list[ast.expr]
        2 つの値の構文木 (割る値は, 1 をその値で割る形. 掛け算でも割り算でもない式
        と, 1 を割るだけの式では空)
    """
    if not isinstance(tree, ast.BinOp) or not isinstance(
        tree.op, (ast.Mult, ast.Div)
    ) or isinstance(tree.op, ast.Div) and constant_number(tree.left) == 1:
        return []
    factors = [tree.left, tree.right if isinstance(tree.op, ast.Mult)
               else turned(tree.right)]

    return factors


def turned(tree: ast.expr) -> ast.expr:
    """
    1 をその値で割る式を作る関数

    Parameters
    ----------
    tree: ast.expr
        割る値の構文木

    Returns
    ----------
    divided: ast.expr
        割り算の構文木
    """
    divided = ast.BinOp(ast.Constant(1), ast.Div(), tree)

    return divided


def axes_of(call: ast.Call, shapes: Shapes) -> Optional[list[int]]:
    """
    フーリエ変換する軸を, 後ろから数えた番号で返す関数

    Parameters
    ----------
    call: ast.Call
        fft, ifft, fft2, ifft2 のどれかの構文木
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    axes: Optional[list[int]]
        番号 (分からなければ None)
    """
    if call.func.id.endswith("2"):
        return [-2, -1]
    axis = next((constant_number(item.value) for item in call.keywords
                 if item.arg == "dim"), -1)
    sizes = shapes.tree(call.args[0]) if axis is not None and axis >= 0 else []
    if axis is None or sizes is None:
        return None
    axes = [int(axis) - (len(sizes) if axis >= 0 else 0)]

    return axes


def size_at(sizes: Sizes, axis: int) -> Size:
    """
    後ろから数えた軸の大きさを返す関数

    Parameters
    ----------
    sizes: Sizes
        値の大きさ
    axis: int
        後ろから数えた番号

    Returns
    ----------
    size: Size
        大きさ (分からないか, その軸が無ければ None)
    """
    size = None if sizes is None or -axis > len(sizes) else sizes[axis]

    return size


def kept(
    shapes: Shapes, tree: ast.AST, given: ast.AST, counts: Counts
) -> Counts:
    """
    fft した軸が, 計算の後も同じ所に残っていれば, 数えた個数を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        計算した値の構文木
    given: ast.AST
        計算に渡した値の構文木
    counts: Counts
        渡した値の, 軸ごとの個数

    Returns
    ----------
    counts: Counts
        軸から個数 (軸の大きさが変わったか分からなければ None)
    """
    if not counts:
        return counts
    before, after = shapes.tree(given), shapes.tree(tree)
    same = all(
        size_at(before, axis) is not None
        and size_at(before, axis) == size_at(after, axis) for axis in counts
    )

    return counts if same else None


def scaled_line(
    shown: str, factors: list[Factor], calls: list[ast.Call]
) -> str:
    """
    書いた行の ifft に, 長さの平方根を掛けた行を作る関数

    Parameters
    ----------
    shown: str
        書いた行
    factors: list[Factor]
        直す ifft と, 掛ける数
    calls: list[ast.Call]
        行の中の全ての ifft (書いた順)

    Returns
    ----------
    line: str
        直した行 (書いた行のどこかが決まらなければ空)
    """
    starts = [found.start() for found in re.finditer(r"\bifft2?\s*\(", shown)]
    if len(starts) != len(calls):
        return ""
    line, texts = shown, {id(item.call): item.text for item in factors}
    for start, call in [*zip(starts, calls)][::-1]:
        if id(call) not in texts:
            continue
        end = closing(line, line.index("(", start))
        if end is None:
            return ""
        before, after = line[:start].rstrip(), line[end + 1:].lstrip()
        text = f"{texts[id(call)]} * {line[start:end + 1]}"

        # 前後の計算の順が変わらないときだけ, 括弧を付けずに掛ける
        if not before.endswith(tuple("(,=:：+次め")) or after[:1] not in (
            "", *"),+-*"
        ) or after.startswith("**"):
            text = f"({text})"
        line = line[:start] + text + line[end + 1:]

    return line
