# 役割「式で組み立てる」の, [x] * 3 や [0, 1] + [2] のように, Python の書き方で値を並
# べた一覧を, 並べて書いた一覧に直す部分. 式では, [ ] に付けた * と + が, 並べた値の
# 計算になるので, 直さないと違う値になる. np.array([1, 2]) * 2 のような計算と見分けら
# れるように, ほかの書き方を直す前の行を直す
import ast
from typing import TYPE_CHECKING, Collection, Iterator, Mapping, Optional

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_kinds import spliced, written_formulas
from ml_quest.compose_known_numbers import KnownNumbers
from ml_quest.compose_lines import Fault, numbered_lines
from ml_quest.compose_opened import DRAWN, formula_spans
from ml_quest.compose_sized import likely_sizes
from ml_quest.formula_syntax import clean_text

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 値の一覧を渡す関数, 値と大きさの一覧を渡す関数, 大きさか数の一覧だけを渡す関数. こ
# の関数に渡したときと, 番号で選ぶ [ ] の中では, 一覧に付けた * と + は並べる書き方
JOINING = ("cat", "concat", "concatenate", "stack", "hstack", "vstack",
           "dstack", "column_stack", "block_diag")
CHANGING = ("reshape", "view", "expand", "broadcast_to", "repeat", "tile",
            "permute", "pad")
MADE = ("zeros", "ones", "full", "empty", "rand", "randn", "tensor",
        "as_tensor", "array", "asarray", "new_tensor", "FloatTensor",
        "LongTensor")
AXES = ("dim", "axis", "dims", "size", "shape")

# 並べて書く値の数の上限
MOST_LISTED = 256


def unrolled_texts(
    checker: "Checker", texts: Mapping[str, Optional[str]]
) -> dict[str, Optional[str]]:
    """
    値を並べる * と + を, 並べて書いた一覧に直した文を返す関数

    Parameters
    ----------
    checker: Checker
        直す前の文を読んだもの
    texts: Mapping[str, Optional[str]]
        欄の名前から, 答えの文

    Returns
    ----------
    unrolled: dict[str, Optional[str]]
        直した文. 例: 端 = x[:, [0] * 3] は 端 = x[:, [0, 0, 0]] (行の番号は変わら
        ない. 並べる数が決まらない所は元のまま)
    """
    reader = ListReader(checker)
    rows_used = reader.index_rows()
    unrolled = {}
    for place, text in texts.items():
        rows = {}
        for number, _, plain in numbered_lines(text):
            line = plain
            for start, end in reversed(formula_spans(place, plain)):
                written = line[start:end]
                name = line[:start].rstrip(" :=")
                spelled = rows_used.get(name) if place == "names" and (
                    name in rows_used
                ) else reader.spelled(written)
                if spelled != written:
                    line = f"{line[:start].rstrip()} {spelled}{line[end:]}"
            if line != plain:
                rows[number] = line
        unrolled[place] = text if not rows else "\n".join(
            rows.get(number, line)
            for number, line in enumerate(str(text).splitlines(), 1)
        )

    return unrolled


def listed_faults(checker: "Checker") -> Iterator[Fault]:
    """
    unrolled_texts で直せずに残った, 値を並べる * と + の直す所を返す関数

    Parameters
    ----------
    checker: Checker
        直した文を読んだもの

    Yields
    ----------
    fault: Fault
        直す所. 例: 並べる数が決まらない torch.cat([x] * len(x))
    """
    reader = ListReader(checker)
    for spot, source, node in written_parts(checker):
        shown = next((ast.get_source_segment(source, value)
                      for _, value in reader.places(node)
                      if reader.is_joined(value)), None)
        if shown:
            yield Fault(*spot, (
                f"「{shown}」は、Python では並べた値の一覧ですが、式では掛け算や"
                "足し算になります。[a, a, a] のように、並べる値を 1 つずつ書いて"
                "ください。モデルの出力と乱数は、先に名前を付けてから並べます。"
            ))


def summed_rows(checker: "Checker") -> set[tuple[str, int]]:
    """
    Python の sum に一覧を渡した行を返す関数

    np.sum([x, y]) は全ての値を足すので, 名前を sum に直した後では見分けられない

    Parameters
    ----------
    checker: Checker
        ほかの書き方を直す前の文を読んだもの

    Returns
    ----------
    rows: set[tuple[str, int]]
        欄の名前と行の番号
    """
    reader = ListReader(checker)
    rows = {spot[:2] for spot, source, node in written_parts(checker)
            if reader.summed(source, node)}

    return rows


def summed_faults(
    checker: "Checker", rows: Collection[tuple[str, int]]
) -> Iterator[Fault]:
    """
    Python の sum に渡した一覧のうち, 式の sum と違う値になるものを返す関数

    Python の sum は値ごとに足し, 式の sum は全ての値を足す

    Parameters
    ----------
    checker: Checker
        ほかの書き方を直した後の文を読んだもの
    rows: Collection[tuple[str, int]]
        Python の sum に一覧を渡した行

    Yields
    ----------
    fault: Fault
        直す所. 例: sum([x, y]) (並べた値がどれも 1 つの数なら, 同じ値になるので返
        さない)
    """
    reader = ListReader(checker)
    for spot, source, node in written_parts(checker):
        items = reader.summed(source, node) if spot[:2] in rows else []
        if all(likely_sizes(checker, text, False) == [[]] for text in items):
            continue
        shown, each = ast.get_source_segment(source, node), " + ".join(items)
        yield Fault(*spot, (
            f"「{shown}」は、Python では値ごとに足した {each} ですが、式では全て"
            f"の値の合計になります。値ごとに足すなら {each}、全ての合計なら "
            f"{' + '.join(f'sum({text})' for text in items)} と書いてください。"
        ).replace("**", "^"))


def written_parts(
    checker: "Checker"
) -> Iterator[tuple[tuple[str, int, str], str, ast.AST]]:
    """
    全ての式の部分を, 書いた行と一緒に返す関数

    Parameters
    ----------
    checker: Checker
        行を読んだもの

    Yields
    ----------
    part: tuple[tuple[str, int, str], str, ast.AST]
        欄の名前と行の番号と行, 式, 式の部分の構文木
    """
    for place, name, text in written_formulas(checker.reading):
        source = clean_text(text)
        try:
            tree = ast.parse(source, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        number, shown = checker.reading.lines.get((place, name), (0, text))
        for node in ast.walk(tree):
            yield (place, number, shown), source, node


class ListReader:
    def __init__(self, checker: "Checker") -> None:
        """
        値を並べた一覧を読む部分

        Parameters
        ----------
        checker: Checker
            名前の表を持つもの

        Returns
        ----------
        None
        """
        self.checker = checker
        self.counts = KnownNumbers(checker.reading)

        # 今たどっている行の名前. 自分に戻る行を, 終わりなくたどらないようにする
        self.passing: set[str] = set()

    def spelled(self, text: str) -> str:
        """
        1 つの式の中の, 値を並べる所を直す関数

        Parameters
        ----------
        text: str
            式. 例: x[:, [0, 1] * 2]

        Returns
        ----------
        spelled: str
            式. 例: x[:, [0, 1, 0, 1]] (直す所が無いか, 読めなければ元の式)
        """
        source = clean_text(text)
        try:
            tree = ast.parse(source, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return text
        changes: dict[tuple[int, int], str] = {}
        waiting: list[ast.AST] = [tree]
        while waiting:
            node = waiting.pop()
            for place, value in self.places(node):
                starred = place is not value
                named = isinstance(node, ast.Subscript) and isinstance(
                    value, ast.Name
                )
                items = self.items(source, value) if not named and (
                    starred or self.is_joined(value)
                ) else None
                if items is not None:
                    shown = ", ".join(items)
                    changes[place.col_offset, place.end_col_offset or 0] = (
                        shown if starred else f"[{shown}]"
                    )
            waiting += [
                part for part in ast.iter_child_nodes(node)
                if not isinstance(part, ast.expr)
                or (part.col_offset, part.end_col_offset) not in changes
            ]
        if not changes:
            return text

        # 並べた値の中に, また値を並べる所があることがある
        return self.spelled(spliced(source, changes).replace("**", "^"))

    def index_rows(self) -> dict[str, str]:
        """
        番号で選ぶ所に使う, 名前を付けた一覧の行の, 直した式を返す関数

        番号の並びには名前が要るので, 選ぶ所に書き写さずに, 行の方を直す

        Returns
        ----------
        rows: dict[str, str]
            行の名前から, 直した式. 例: 番号 = [0, 1] * 2 の行は [0, 1, 0, 1]
        """
        rows = {}
        for _, source, node in written_parts(self.checker):
            for _, value in self.places(node) if isinstance(
                node, ast.Subscript
            ) else []:
                items = self.items(source, value) if isinstance(
                    value, ast.Name
                ) and self.is_joined(value) else None
                if isinstance(value, ast.Name) and items is not None:
                    rows[value.id] = f"[{', '.join(items)}]"

        return rows

    def places(self, node: ast.AST) -> Iterator[tuple[ast.expr, ast.expr]]:
        """
        一覧に付けた * と + が, 値を並べる書き方になる所を返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分. 例: x[:, [0] * 3], torch.cat([x] * 3, dim=1)

        Yields
        ----------
        place: tuple[ast.expr, ast.expr]
            選ぶ番号か関数に渡した値と, その中の一覧. 例: *[1] * 2 と [1] * 2 (前に
            * の無い値なら, 同じもの)
        """
        given: list[ast.expr] = []
        name = getattr(node.func, "attr", getattr(node.func, "id", "")) if (
            isinstance(node, ast.Call)
        ) else ""
        if isinstance(node, ast.Subscript):
            given = node.slice.elts if isinstance(
                node.slice, ast.Tuple
            ) else [node.slice]
        elif isinstance(node, ast.Call) and name not in (
            *self.checker.names, *self.checker.models
        ):
            args = node.args
            if name in JOINING:
                # cat(x, 2 * [1, 0]) の一覧は, 式の書き方で並べた数の計算
                given = args[:1] if len(args) == 1 or len(args) == 2 and (
                    numbered(args[1]) is not None
                ) else []
            elif name in CHANGING and isinstance(node.func, ast.Name):
                given = args[1:]
            elif name in (*CHANGING, *MADE):
                given = args
            given = [*given, *(item.value for item in node.keywords
                               if item.arg in AXES)]
        for item in given:
            yield item, item.value if isinstance(item, ast.Starred) else item

    def is_joined(self, node: ast.AST) -> bool:
        """
        一覧に * か + を付けた式かを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分. 例: [x] * 3, [0, 1] + [2], 番号 (番号 = [0] * 3 の行の名前)

        Returns
        ----------
        joined: bool
            並べる書き方なら True. [0, 1] + k は, k が並びなら NumPy で値ごとの計算
            になるので, 両側が一覧の + だけを見る
        """
        tree = self.row(node.id) if isinstance(node, ast.Name) else None
        if isinstance(node, ast.Name) and tree is not None:
            self.passing.add(node.id)
            joined = self.is_joined(tree)
            self.passing.discard(node.id)
            return joined
        if not isinstance(node, ast.BinOp):
            return False
        sides = [self.is_listed(side) or self.is_joined(side)
                 for side in (node.left, node.right)]
        joined = any(sides) if isinstance(node.op, ast.Mult) else (
            all(sides) and isinstance(node.op, ast.Add)
        )

        return joined

    def is_listed(self, node: ast.expr) -> bool:
        """
        並べて書いた一覧か, その行の名前かを返す関数

        Parameters
        ----------
        node: ast.expr
            式の部分

        Returns
        ----------
        listed: bool
            一覧なら True. 数だけを並べた行 (番号 = [0, 1]) の名前も含む. 番号 * 2
            は, Python の一覧のつもりか, 値を 2 倍するつもりかが決まらないので,
            items では None になり, 止めて伝える
        """
        named = node.id if isinstance(node, ast.Name) else ""
        tree = self.row(named) if named else node
        listed = isinstance(tree, (ast.List, ast.Tuple)) or isinstance(
            self.checker.reading.constants.get(named), (list, tuple)
        )

        return listed

    def row(self, name: str) -> Optional[ast.expr]:
        """
        名前の付いた行の, 一覧を並べた式を返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        tree: Optional[ast.expr]
            式の構文木 (行の無い名前か, たどっている途中の名前か, 読めない行なら
            None)
        """
        text = self.checker.reading.values.get(name)
        if not isinstance(text, str) or name in self.passing:
            return None
        try:
            tree = ast.parse(clean_text(text), mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None

        return tree

    def items(self, source: str, node: ast.AST) -> Optional[list[str]]:
        """
        並べた値の式を, 並べる順に返す関数

        Parameters
        ----------
        source: str
            式
        node: ast.AST
            一覧. 例: [x, y] * 2

        Returns
        ----------
        items: Optional[list[str]]
            値の式. 例: x, y, x, y (並べる数が決まらないか, 多すぎるか, モデルの出
            力か乱数を 2 度書くことになれば None)
        """
        items: Optional[list[str]] = None
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [ast.get_source_segment(source, item) or ""
                     for item in node.elts]
        elif isinstance(node, ast.Name) and self.row(node.id) is not None:
            text = clean_text(self.checker.reading.values[node.id])
            tree = self.row(node.id)
            self.passing.add(node.id)
            items = tree and self.items(text, tree)
            self.passing.discard(node.id)
        elif isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Mult)
        ):
            first, second = (self.items(source, side)
                             for side in (node.left, node.right))
            if isinstance(node.op, ast.Add):
                items = None if first is None or second is None else (
                    first + second
                )
            elif (first is None) != (second is None):
                held, other = (node.left, node.right) if second is None else (
                    node.right, node.left
                )
                count = self.counts.number(other)
                items = None if type(count) is not int or count > 1 and (
                    self.is_changing(held)
                ) or count > MOST_LISTED else (first or second or []) * count
        if items is not None and len(items) > MOST_LISTED:
            items = None

        return items

    def is_changing(self, node: ast.AST) -> bool:
        """
        計算するたびに値の変わることのある式かを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        changing: bool
            乱数を引く関数か, モデルを呼ぶなら True
        """
        changing = any(
            isinstance(item, ast.Call) and getattr(
                item.func, "attr", getattr(item.func, "id", "")
            ) in (*DRAWN, *self.checker.models)
            for item in ast.walk(node)
        )

        return changing

    def summed(self, source: str, node: ast.AST) -> list[str]:
        """
        名前だけの sum に渡した一覧の, 値の式を返す関数

        Parameters
        ----------
        source: str
            式
        node: ast.AST
            式の部分. 例: sum([x, y])

        Returns
        ----------
        summed: list[str]
            値の式 (一覧だけを渡した sum でなければ空)
        """
        summed = self.items(source, node.args[0]) if isinstance(
            node, ast.Call
        ) and isinstance(node.func, ast.Name) and node.func.id == "sum" and (
            len(node.args) == 1 and not node.keywords
        ) else None

        return summed or []
