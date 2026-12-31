# 役割「式で組み立てる」の, 大きさを書く所に書いた件数と, 値の形を調べる書き方を,
# 同じ値になる書き方に直す部分. 学習は件を小分けにして進め, 終わりの回と推論では件
# の数が変わるので, 数には直さず, 値から件数を借りる
import ast
import copy
from dataclasses import replace
import math
import re
from typing import TYPE_CHECKING, Iterator, Optional

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_chosen import bracketed, parsed, spliced
from ml_quest.compose_counts import (
    COUNT, COUNTED_NAMES, MADE, lender, lent_text, like_text
)
from ml_quest.compose_masks import is_masked
from ml_quest.compose_same_calls import (
    ARRAYS, TENSORS, called, known_sizes, parsed_rows
)
from ml_quest.compose_shapes import OUTSIDE, ROWS, Shapes, Sizes
from ml_quest.formula_syntax import (
    FormulaError, clean_text, formula_names, parse_formula
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 件数のほかの意味に読めない名前
COUNT_NAMES = re.compile(
    r"件数|枚数|バッチ(?:サイズ|の大きさ|の数|数)?|[Bb]atch(?:_?[Ss]ize)?"
    r"|BATCH(?:_SIZE)?|[Bb]s"
)

# 値の後に付けて形を変える関数と, 道具の名前を付けても同じ値を作る関数. 後ろの 2 つ
# は, 大きさでない数も渡すので, 渡す数の個数が合うときだけ同じ
SHAPING = ("reshape", "view")
FILLING = ("zeros", "ones", "rand", "randn")
LISTING = {"eye": 1, "linspace": 3}

# 軸の番号を渡して軸を減らす関数から, その引数の名前
LESSENING = {"flatten": ("start_dim",), "squeeze": ("dim", "axis")}

# 件の番号と, 同じ件の組だけが 1 の表の書き方. {like} には, 件数を借りる値が入る
NUMBERS = "(cumsum({like} * 0 + 1, dim=0) - 1)"
PAIRS = "where(dist({count}, {count}) < 0.5, 1, 0)"
COUNTED = "cumsum({like} * 0 + 1, dim=0)"

# 渡した件の数. x.shape[0] は, 小分けにした 1 回の件の数なので, 計算にも使える.
# 「件数」は全ての件の数のつもりのことが, batch_size は設定に書いた数のつもりのこ
# とがあるので, どちらも計算には使わない
AMOUNT = "sum({like} * 0 + 1)"
WHOLE_COUNTS = ("件数", "枚数")

# 計算の中に数として書ける関数. ほかの関数に渡した数は, 大きさか番号のことがある
SCALED = ("sqrt", "log", "exp", "abs", "max", "min", "sum", "mean", "real",
          "where", "clip")

# 件数を, 大きさを書く所のほかに書いた式の文
UNSIZED = ("件数は、学習では 1 回に渡す件の数なので、回によって変わります。式で使える"
           "のは、reshape や zeros のように、大きさを書く所だけです。")


class CountedShapes(Shapes):
    # 件数を, 式に書く数とは重ならない素数とみなして, 大きさを求める部分. 件数と位置
    # の数を掛けた軸のように, 名前だけでは表せない大きさも比べられる
    rows = 1_000_003

    def worked(self, name: str) -> Sizes:
        """
        名前の値の大きさを, 件数を数に替えて返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        sizes = self.counted(super().worked(name))

        return sizes

    def tree(self, node: ast.AST) -> Sizes:
        """
        式の値の大きさを, 件数を数に替えて返す関数

        Parameters
        ----------
        node: ast.AST
            式の構文木

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        sizes = self.counted(super().tree(node))

        return sizes

    def counted(self, sizes: Sizes) -> Sizes:
        """
        大きさの中の件数を, 数に替える関数

        Parameters
        ----------
        sizes: Sizes
            大きさ

        Returns
        ----------
        counted: Sizes
            替えた大きさ (分からなければ None)
        """
        counted = None if sizes is None else [
            self.rows if size == ROWS else size for size in sizes
        ]

        return counted


class PlacedShapes(CountedShapes):
    # 範囲から引いた座標の数を, データの件の数とは別の素数とみなして, 大きさを求める部
    # 分. 座標はデータの行とは別に引くので, 1 回に渡す数が違う
    points = 1_000_033

    def worked(self, name: str) -> Sizes:
        """
        名前の値の大きさを, 座標の数も件数も数に替えて返す関数

        Parameters
        ----------
        name: str
            名前

        Returns
        ----------
        sizes: Sizes
            大きさ (分からなければ None)
        """
        sizes = super().worked(name)
        if sizes and name in self.reading.places and name not in self.data:
            sizes = [self.points, *sizes[1:]]

        return sizes


class SingleShapes(CountedShapes):
    # 件が 1 つのときの大きさを求める部分. P[1:] や P[:5] のように, 件を選んだ後の数
    # かを見分ける
    rows = 1


def rewritten_counts(
    checker: "Checker", looped: bool, source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    直せる所を, 内側から順に返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    looped: bool
        繰り返しの中で計算することがある式か
    source: str
        式
    tree: ast.AST
        その構文木

    Yields
    ----------
    node: ast.expr
        形を調べる所か, 件数を渡した呼び出しか, ... で軸をまとめて書いた所
    fixed: str
        同じ値になる書き方
    """
    yield from amounts(checker, source, tree, looped)
    yield from placed_calls(checker, source, tree, looped)
    for node in reversed(list(ast.walk(tree))):
        yield from numbered_cases(checker, source, node, looped)
        fixed = asked_text(checker, source, node, looped)
        if fixed == COUNT and count_owner(
            checker, source, node, looped
        ) is None:
            # 座標とデータを組にした値の数は, どちらの数かが決まらない
            continue
        if not fixed and isinstance(node, ast.Call):
            fixed = sized_call(checker, source, node, looped) or (
                lessened_text(checker, source, node, looped)
            )
        if isinstance(node, ast.Subscript):
            fixed = fixed or dotted_text(checker, source, node, looped)
        if fixed:
            yield node, fixed


def dotted_text(
    checker: "Checker", source: str, node: ast.Subscript, looped: bool
) -> str:
    """
    x[..., 0] の ... を, 軸の数だけの : に直した式を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Subscript
        選ぶ所
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        式. 例: x[:, 0] (... が無いか, 軸の数が決まらないか, 軸を足す None も書いて
        あれば空)
    """
    items = node.slice.elts if isinstance(
        node.slice, ast.Tuple
    ) else [node.slice]
    marks = [item.value if isinstance(item, ast.Constant) else item
             for item in items]
    if marks.count(...) != 1 or None in marks:
        return ""
    found = likely_sizes(
        checker, ast.get_source_segment(source, node.value) or "", looped
    )

    # 回ごとに軸の数が変わって見える値は, どの軸を選ぶかが決まらない
    rest = len(found[0]) - len(items) + 1 if len(found) == 1 else -1
    if rest < 0:
        return ""
    parts, spot = [spliced(source, item) for item in items], marks.index(...)
    parts[spot:spot + 1] = [":"] * rest
    while len(parts) > 1 and parts[-1] == ":":
        parts.pop()
    fixed = f"{bracketed(source, node.value)}[{', '.join(parts)}]"

    return fixed


def amounts(
    checker: "Checker", source: str, tree: ast.AST, looped: bool
) -> Iterator[tuple[ast.expr, str]]:
    """
    計算の中に数として書いた, 1 回に渡した件の数の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式. 例: sum(x^2) / x.shape[0]
    tree: ast.AST
        その構文木
    looped: bool
        繰り返しの中で計算することがある式か

    Yields
    ----------
    node: ast.expr
        件の数を書いた所
    fixed: str
        同じ値になる書き方. 例: sum(x[:, 0] * 0 + 1)
    """
    waiting: list[ast.AST] = [tree]
    while waiting:
        node = waiting.pop()
        if asked_text(checker, source, node, looped) == COUNT:
            owner = count_owner(checker, source, node, looped)
            like = like_text(owner, []) if owner else ""
            fixed = AMOUNT.format(like=like) if like else ""
        else:
            fixed = picked_text(checker, source, node, looped)
        if fixed:
            yield node, fixed
        elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare)):
            waiting += ast.iter_child_nodes(node)
        elif isinstance(node, ast.Call):
            name, _, given = called(checker, node)
            # 大きさを書く所の len(x) は, 件数の文字に直す方に任せる
            waiting += given if name in SCALED else [
                item for item in given if isinstance(item, ast.Call)
                and asked_text(checker, source, item, looped) != COUNT
            ]


def count_owner(
    checker: "Checker", source: str, node: ast.AST, looped: bool
) -> Optional["Checker"]:
    """
    t.shape[0] と同じ数の件を, どの値から借りるかを決める関数

    データもある課題で, 範囲から引いた座標の数をデータの件の数で数えると, 違う数にな
    る

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        形を調べる所. 例: u(t).shape[0]
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    owner: Optional[Checker]
        件数を借りる表. 座標の数なら, 値の計算に使う座標だけの表にしたもの (どちら
        の数かが決まらなければ None)
    """
    (value, axis), places = asked_axis(checker, node), checker.reading.places
    if value is None or not places:
        return checker
    text = ast.get_source_segment(source, value) or ""
    counts = {sizes[axis] for sizes in likely_sizes(
        checker, text, looped, PlacedShapes
    )}
    if counts != {PlacedShapes.points}:
        clear = counts == {CountedShapes.rows} or not checker.data
        return checker if clear else None

    # 図にするときに要る座標が増えないように, 値の計算に使う座標から借りる
    reading = parsed_rows(checker)
    book = Shapes(reading, checker.data).book
    used = {name for word in formula_names(
        parse_formula(text, checker.models, mixed=True)
    ) for name in book.reach(word)}
    name = next(name for name in places if name in used)
    owner = copy.copy(checker)
    owner.data = {}
    owner.names = [item for item in checker.names if item != COUNT]
    owner.reading = replace(checker.reading, places={name: places[name]})

    return owner


def placed_calls(
    checker: "Checker", source: str, tree: ast.AST, looped: bool
) -> Iterator[tuple[ast.expr, str]]:
    """
    zeros(t.shape[0], 1) のように, 範囲から引いた座標の数だけ値を作る呼び出しの書き
    方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    tree: ast.AST
        その構文木
    looped: bool
        繰り返しの中で計算することがある式か

    Yields
    ----------
    node: ast.expr
        呼び出し
    fixed: str
        同じ値になる書き方. 例: (t * 0)
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.keywords:
            continue
        name, _, given = called(checker, node)
        first = MADE[name][0] if name in MADE else 0
        sizes = opened_sizes(given[first:])
        if name not in (*MADE, "eye") or not sizes or asked_text(
            checker, source, sizes[0], looped
        ) != COUNT:
            continue
        owner = count_owner(checker, source, sizes[0], looped)
        if owner is None or owner is checker:
            continue
        texts = [ast.get_source_segment(source, item) or ""
                 for item in (*given[:first], *sizes)]
        yield node, pairs_text(owner) if name == "eye" else (
            filled_text(owner, name, texts, first)
        )


def opened_sizes(sizes: list[ast.expr]) -> list[ast.expr]:
    """
    (3, 3) のように囲んで渡した大きさも, 1 つずつに分けて返す関数

    Parameters
    ----------
    sizes: list[ast.expr]
        大きさを書く所に渡した値

    Returns
    ----------
    opened: list[ast.expr]
        軸ごとの大きさ
    """
    whole = sizes[0] if len(sizes) == 1 else None
    opened = whole.elts if isinstance(whole, (ast.Tuple, ast.List)) else sizes

    return opened


def counted_value(checker: "Checker", node: ast.expr) -> Optional[int]:
    """
    大きさを書く所の数を, 件数を CountedShapes の数とみなして返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        大きさを書く所. 例: 件数, 件数 * 24, 3

    Returns
    ----------
    value: Optional[int]
        数 (決まった数と件数だけの式でなければ None)
    """
    whole = ast.Expression(copy.deepcopy(node))
    for item in ast.walk(whole):
        for field, value in ast.iter_fields(item):
            if is_count(checker, value):
                setattr(item, field, ast.Constant(CountedShapes.rows))
    value = Shapes(parsed_rows(checker), checker.data).count(
        whole.body, True
    )

    return value


def is_count(checker: "Checker", node: object) -> bool:
    """
    件数のほかの意味に読めない名前かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: object
        式の部分

    Returns
    ----------
    counted: bool
        件数のつもりの名前なら True (使う人がその名前を付けた値があれば False)
    """
    counted = isinstance(node, ast.Name) and bool(
        COUNT_NAMES.fullmatch(node.id)
    ) and node.id not in {*checker.names, *checker.models} - {COUNT}

    return counted


def likely_sizes(
    checker: "Checker", text: str, looped: bool,
    sizing: type[CountedShapes] = CountedShapes
) -> list[list]:
    """
    値の大きさの候補を, 件数を数に替えて返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式の一部
    looped: bool
        繰り返しの中で計算することがある式か
    sizing: type[CountedShapes] = CountedShapes
        大きさを求めるもの

    Returns
    ----------
    found: list[list]
        大きさの候補. 繰り返しの状態は, 中では 1 回分, 外では全ての回の値なので, 2
        つになることがある (どちらかが分からなければ空)
    """
    inner, outer = (known_sizes(checker, text, place, sizing)
                    for place in (None if looped else OUTSIDE, OUTSIDE))
    if inner is None or outer is None:
        return []
    pairs = list(zip(inner, outer))
    if len(inner) == len(outer) and all(
        None in pair or pair[0] == pair[1] for pair in pairs
    ):
        # 画像を受け取るモデルの出力は, 片方でだけ, 数の分からない軸になる
        found = [[first if second is None else second
                  for first, second in pairs]]
    else:
        found = [inner, outer]

    return found


def asked_text(
    checker: "Checker", source: str, node: ast.AST, looped: bool
) -> str:
    """
    x.shape[0], x.size(0), len(x) の, 数か件数の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        式の部分
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        数か, 件数の式. 例: 32, 件数, (件数 * 64) (形を調べる書き方でないか, その
        軸の大きさが分からないか, P[1:] のように件を選んだ後の数なら空)
    """
    value, axis = asked_axis(checker, node)
    if value is None:
        return ""
    text = ast.get_source_segment(source, value) or ""
    found = {
        sizes[axis] if -len(sizes) <= axis < len(sizes) else None
        for sizes in likely_sizes(checker, text, looped)
    }
    size = found.pop() if len(found) == 1 else None
    if not isinstance(size, int) or is_masked(checker, value) or (
        is_picked(checker, text, axis, size)
    ):
        return ""
    times, rest = divmod(size, CountedShapes.rows)
    fixed = str(size) if not times else "" if rest else (
        COUNT if times == 1 else f"({COUNT} * {times})"
    )

    return fixed


def asked_axis(
    checker: "Checker", node: ast.AST
) -> tuple[Optional[ast.expr], int]:
    """
    x.shape[0], x.size(0), len(x) の, 値と軸の番号を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        式の部分

    Returns
    ----------
    value: Optional[ast.expr]
        値の構文木. 例: x (形を調べる書き方でなければ None)
    axis: int
        軸の番号
    """
    value, axis = None, None
    if isinstance(node, ast.Subscript) and isinstance(
        node.value, ast.Attribute
    ) and node.value.attr == "shape":
        value, axis = node.value.value, numbered(node.slice)
    elif isinstance(node, ast.Call) and not node.keywords:
        name, package, given = called(checker, node)
        if name in (*checker.names, *checker.models):
            return None, 0
        if (package, name, len(given)) == (".", "size", 2):
            value, axis = given[0], numbered(given[1])
        elif (package, name, len(given)) == ("", "len", 1):
            value, axis = given[0], 0
    asked = (None, 0) if value is None or axis is None else (value, axis)

    return asked


def is_picked(checker: "Checker", text: str, axis: int, size: int) -> bool:
    """
    軸の大きさが, P[1:] や P[:5] のように, 件を選んだ後の数かを返す関数

    件の数を 1 とみなした大きさと見比べる. 件の数そのものか何倍かなら, 1 か何倍かに
    なり, 件の数に依らない大きさなら, 変わらない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        値の式. 例: P[1:]
    axis: int
        軸の番号
    size: int
        件の数を CountedShapes.rows とみなした大きさ

    Returns
    ----------
    picked: bool
        選んだ後の数なら True (件の数が 1 のときの大きさが分からなければ False)
    """
    sizes = known_sizes(checker, text, OUTSIDE, SingleShapes)
    picked = sizes is not None and None not in sizes and (
        is_varied(size, sizes[axis])
    )

    return picked


def is_varied(size: int, single: int) -> bool:
    """
    軸の大きさが, 件の数で変わり, 件の数の何倍かでもないかを返す関数

    Parameters
    ----------
    size: int
        件の数を CountedShapes.rows とみなした大きさ
    single: int
        件の数を 1 とみなした大きさ

    Returns
    ----------
    varied: bool
        変わるなら True. 例: P[1:] の先頭の軸
    """
    times, rest = divmod(size, CountedShapes.rows)
    varied = single != (size if rest else times)

    return varied


def steady_sizes(
    checker: "Checker", text: str, looped: bool
) -> list[Optional[int]]:
    """
    値の大きさのうち, 式に数として書けるものだけを返す関数

    P[1:] と cat([P, P]) の先頭の軸の大きさは, 渡した件の数で変わるので, 式に数とし
    て書けない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        値の式
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    sizes: list[Optional[int]]
        件の数を CountedShapes の数とみなした大きさ. 件を選んだ後の数と, 件の数の
        何倍かは None (大きさが 1 つに決まらなければ空)
    """
    rows, found = CountedShapes.rows, likely_sizes(checker, text, looped)
    sizes = found[0] if len(found) == 1 else []
    single = known_sizes(checker, text, OUTSIDE, SingleShapes) or []
    if len(single) == len(sizes):
        sizes = [
            None if None not in pair and is_varied(*pair) else pair[0]
            for pair in zip(sizes, single)
        ]
    steady = [
        None if size is None or size > rows and size % rows == 0 else size
        for size in sizes
    ]

    return steady


def picked_text(
    checker: "Checker", source: str, node: ast.expr, looped: bool
) -> str:
    """
    P[1:].shape[0] のような, 選んだ後の件の数の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.expr
        計算の中の部分
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方. 例: sum(P[1:][:, 0] * 0 + 1) (件を選んだ値の先頭の軸でないか, 関数
        で計算した値なら空)
    """
    value, axis = asked_axis(checker, node)
    if value is None or axis != 0 or is_masked(checker, value) or any(
        isinstance(part, ast.Call) for part in ast.walk(value)
    ):
        return ""
    text = ast.get_source_segment(source, value) or ""
    found = likely_sizes(checker, text, looped)
    if len(found) != 1 or not isinstance(found[0][0], int) or not is_picked(
        checker, text, axis, found[0][0]
    ):
        return ""
    fixed = AMOUNT.format(
        like=f"{bracketed(source, value)}[:{', 0' * (len(found[0]) - 1)}]"
    )

    return fixed


def numbered_cases(
    checker: "Checker", source: str, node: ast.AST, looped: bool
) -> Iterator[tuple[ast.expr, str]]:
    """
    argmax(M, dim=1) == arange(件数) と ce(M, arange(件数)) の, 件の番号の書き方を
    返す関数

    小分けにした件の中の番号になるので, 同じ件の中で選ぶ番号として使うときだけ直す.
    行の順番のつもりで書いた式は, 学習と違う番号になる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.AST
        式の部分
    looped: bool
        繰り返しの中で計算することがある式か

    Yields
    ----------
    side: ast.expr
        arange(件数) と書いた所
    fixed: str
        同じ値になる書き方
    """
    pairs, like = [], like_text(checker, [])
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(
        node.ops[0], (ast.Eq, ast.NotEq)
    ):
        sides = node.left, node.comparators[0]
        pairs = [(side, True) for side, other in (sides, sides[::-1])
                 for chosen in [opened_value(checker, other)]
                 if isinstance(chosen, ast.Call)
                 and called(checker, chosen)[0] in ("argmax", "argmin")]
    elif isinstance(node, ast.Call):
        name, _, given = called(checker, node)
        if name in ("ce", "cross_entropy") and len(given) == 2 and (
            name not in (*checker.names, *checker.models)
        ):
            # 件どうしの表の行ごとに, 同じ件の列を選ぶ
            pairs = [(given[1], likely_sizes(
                checker, ast.get_source_segment(source, given[0]) or "", looped
            ) == [[CountedShapes.rows] * 2])]
    for side, paired in pairs:
        if not paired or not isinstance(side, ast.Call) or side.keywords:
            continue
        name, package, given = called(checker, side)
        if name == "arange" and package != "." and len(given) == 1 and (
            is_count(checker, given[0])
        ) and like and COUNT not in checker.names:
            yield side, NUMBERS.format(like=like)


def opened_value(checker: "Checker", node: ast.expr) -> ast.expr:
    """
    途中の量の名前なら, その式を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        式の部分

    Returns
    ----------
    opened: ast.expr
        途中の量の式の構文木 (名前でないか, 読めない式なら, 受け取ったもの. r = r
        のように自分に戻る名前なら, その名前)
    """
    opened, values, seen = node, parsed_rows(checker).values, set()
    while isinstance(opened, ast.Name) and opened.id in values and (
        opened.id not in seen
    ):
        seen.add(opened.id)
        opened = parse_formula(
            values[opened.id], checker.models, mixed=True
        )

    return opened


def sized_call(
    checker: "Checker", source: str, node: ast.Call, looped: bool
) -> str:
    """
    大きさを書く所に件数を渡した呼び出しの, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Call
        呼び出し
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方 (大きさを書く関数でないか, 合うと言い切れなければ空)
    """
    name, package, given = called(checker, node)
    first = 1 if name in SHAPING else MADE[name][0] if name in MADE else (
        0 if name in LISTING else None
    )
    if first is None or node.keywords or name in checker.names or (
        name in checker.models
    ) or name in SHAPING and not given:
        return ""

    sizes = opened_sizes(given[first:])
    tooled = package in (*ARRAYS, *TENSORS)
    made = not package or tooled and name in FILLING
    texts = [ast.get_source_segment(source, item) or ""
             for item in (*given[:first], *sizes)]
    if name in LISTING:
        # 件数 x 件数 の単位行列は, 小分けにした件の中の, 同じ件の組だけが 1 の表
        fixed = pairs_text(checker) if name == "eye" and package != "." and (
            len(given) == 1 and is_count(checker, given[0])
        ) else f"{name}({', '.join(texts)})" if tooled and (
            len(given) == LISTING[name]
        ) else ""
    elif name in SHAPING:
        fixed = turned_call(checker, source, [*given[:1], *sizes], looped,
                            package == ".")
    elif made and sizes and is_count(checker, sizes[0]):
        fixed = filled_text(checker, name, texts, first)
    elif made and sizes and (tooled or name in ("rand", "randn")):
        fixed = f"{COUNTED_NAMES.get(name, name)}({', '.join(texts)})"
    else:
        fixed = ""

    return fixed


def pairs_text(checker: "Checker") -> str:
    """
    eye(件数) と同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    text: str
        書き方 (作る数を使うときに決められる式か, 件数を借りられる値が無ければ空)
    """
    like = "" if COUNT in checker.names else like_text(checker, ["1"])
    text = PAIRS.format(count=COUNTED.format(like=like)) if like else ""

    return text


def lessened_text(
    checker: "Checker", source: str, node: ast.Call, looped: bool
) -> str:
    """
    軸の番号を渡して軸を減らす呼び出しの, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Call
        呼び出し
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方. flatten(x, 1) なら reshape(x, -1, 256), squeeze(x, 1) なら x[:,
        0] (軸の番号を書いていないか, 大きさが分からなければ空)
    """
    name, _, given = called(checker, node)
    options = {item.arg: item.value for item in node.keywords}
    if name not in LESSENING or name in (*checker.names, *checker.models) or (
        len(given) + len(options) != 2 or {*options} - {*LESSENING[name]}
    ):
        return ""
    axis = numbered([*given, *options.values()][1])
    found = likely_sizes(
        checker, ast.get_source_segment(source, given[0]) or "", looped
    )
    sizes = found[0] if len(found) == 1 else []
    if axis is None or not -len(sizes) <= axis < len(sizes):
        return ""
    axis, shown = axis % len(sizes), bracketed(source, given[0])
    if name == "squeeze":
        return f"{shown}[{':, ' * axis}0]" if sizes[axis] == 1 else ""

    # 件の並ぶ軸を残りの数にし, 後ろの軸を 1 つにまとめる
    kept = sizes[:axis]
    if None in sizes or kept.count(CountedShapes.rows) != 1:
        return ""
    texts = ["-1" if size == CountedShapes.rows else str(size)
             for size in [*kept, math.prod(sizes[axis:])]]
    fixed = f"reshape({', '.join([shown, *texts])})"

    return fixed


def filled_text(
    checker: "Checker", name: str, given: list[str], place: int
) -> str:
    """
    件数だけ値を作る呼び出しの, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        関数の名前
    given: list[str]
        渡した値. 例: ["batch_size", "8"]
    place: int
        その中の, 件数を書いた所

    Returns
    ----------
    fixed: str
        書き方. 例: noise(image[:, :1, 0, 0] * ones(1, 8)). 作る数を使うときに決
        められる式なら normal(件数, 8) (今と同じ書き方か, 件数を借りられる値が無
        ければ空)
    """
    if COUNT in checker.names:
        fixed = "" if given[place] == COUNT else (
            f"{COUNTED_NAMES.get(name, name)}("
            + ", ".join([*given[:place], COUNT, *given[place + 1:]]) + ")"
        )
        return fixed
    lent = lent_text(checker, name, given)
    fixed = f"({lent})" if lent and name == "zeros" else lent

    return fixed


def turned_call(
    checker: "Checker", source: str, given: list[ast.expr], looped: bool,
    attached: bool
) -> str:
    """
    形を変える関数の, 件数を残りの数 (-1) に替えた書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    given: list[ast.expr]
        形を変える値と, 大きさ
    looped: bool
        繰り返しの中で計算することがある式か
    attached: bool
        (a @ b).reshape(3, 3) のように, 計算した値の後に付けて書いたか

    Returns
    ----------
    fixed: str
        書き方. 例: reshape(x, -1, 3, 3) (値の大きさが分からないか, 合わなければ
        空. 件数を書いていなければ, 付けて書いた関数の書き方だけを直す)
    """
    value, *sizes = given
    text, *shown = [ast.get_source_segment(source, item) or ""
                    for item in given]
    counted = [any(is_count(checker, item) for item in ast.walk(size))
               for size in sizes]
    if not any(counted):
        plain = f"reshape({', '.join([text, *shown])})"
        return plain if attached and sizes else ""

    # 件数を数とみなして, 値の数が変わらないことを確かめる
    numbers = [counted_value(checker, size) for size in sizes]
    rests = {rest for whole in likely_sizes(checker, text, looped)
             for rest in [left_size(whole, numbers)] if rest is not None}
    if counted.count(True) != 1 or len(rests) != 1:
        return ""

    # 残りの数を先に書いてあれば, その数を書き, 件数の所を残りの数にする
    rest = str(rests.pop())
    shown = ["-1" if count else rest if number == -1 else item
             for item, number, count in zip(shown, numbers, counted)]
    fixed = f"reshape({', '.join([text, *shown])})"

    return fixed


def left_size(
    whole: list, numbers: list[Optional[int]]
) -> Optional[int]:
    """
    形を変えても値の数が変わらないときに, -1 と書いた軸の大きさを返す関数

    Parameters
    ----------
    whole: list
        形を変える前の大きさ
    numbers: list[Optional[int]]
        書いた大きさ

    Returns
    ----------
    rest: Optional[int]
        大きさ (-1 が無ければ 1. 値の数が合わないか, その軸にも件が並ぶか, 分から
        ない大きさがあれば None)
    """
    if None in (*whole, *numbers) or numbers.count(-1) > 1:
        return None
    total = math.prod(whole)
    others = math.prod(number for number in numbers if number != -1)
    rest = total // others if others > 0 else 0
    if rest * others != total or rest % CountedShapes.rows == 0 or (
        rest != 1 and -1 not in numbers
    ):
        return None

    return rest


def amount_message(checker: "Checker", text: str) -> str:
    """
    行の無い batch_size を計算に使った式を断り, 2 つの直し方を伝える文を返す関数

    決まった数で割るか, その回の件の数で割るかで, 端数の残る最後の回の値が変わるの
    で, どちらかに決めては読まない. 大きさを書く所は, 件の数でないと最後の回で大
    きさが合わなくなるので, 件の数として読む

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: sum((y - x)^2) / batch_size

    Returns
    ----------
    message: str
        直す所の文 (計算に使っていなければ空)
    """
    tree = parsed(text)[1]
    found = calculated_counts(checker, tree) if tree else []
    if not found:
        return unowned_message(checker, text)
    name = found[0].id
    named = sorted((node for node in ast.walk(tree)
                    if isinstance(node, ast.Name)),
                   key=lambda node: node.col_offset)
    used = [node.id for node in named if node.id not in checker.models and (
        [CountedShapes.rows] in [
            sizes[:1] for sizes in likely_sizes(checker, node.id, False)
        ]
    )]
    like = [*used, lender(checker)[0]][0]
    # 例は, 書いた式の記号のままにするので, 構文木の位置でなく, 名前の順で替える
    same = iter([node in found for node in named if node.id == name])
    fixed = re.sub(
        rf"(?<![\w.]){name}(?!\w)",
        lambda match: f"{like}.shape[0]" if next(same, False) else (
            match.group()
        ), text
    )
    counted = (f"1 回の計算に渡した件の数を使うなら「{fixed}」と書いてください。"
               if like else "")
    message = (f"{name} という名前がありません。{counted}決まった数を使うなら、「"
               f"{name} = 64」のような行を足してください。")

    return message


def unowned_message(checker: "Checker", text: str) -> str:
    """
    座標の数かデータの件の数かが決まらない s.shape[0] を断り, 書き方を伝える文を返す
    関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: sum(s^2) / s.shape[0]. s は, 座標とデータを組にした値

    Returns
    ----------
    message: str
        直す所の文 (そういう所が無ければ空)
    """
    source, tree = parsed(text)
    node = next((
        node for node in ast.walk(tree or ast.Constant(0))
        if asked_text(checker, source, node, False) == COUNT
        and count_owner(checker, source, node, False) is None
    ), None)
    if node is None:
        return ""
    place, data = (next(iter(names)) for names in (
        checker.reading.places, checker.data
    ))
    message = (f"「{ast.get_source_segment(source, node)}」が、範囲から引く座標の数"
               "か、データの件の数かを決められません。座標の数なら「"
               f"{place}.shape[0]」、データの件の数なら「{data}.shape[0]」と書いて"
               "ください。")

    return message


def calculated_counts(checker: "Checker", tree: ast.expr) -> list[ast.Name]:
    """
    計算の中に数として書いた, 行の無い batch_size などの名前を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    tree: ast.expr
        式の構文木 (値の後に付けた関数も含む)

    Returns
    ----------
    found: list[ast.Name]
        名前の所 (大きさを書く所と, 「件数」「枚数」は除く)
    """
    found: list[ast.Name] = []
    waiting: list[ast.AST] = [tree]
    while waiting:
        node = waiting.pop()
        if is_count(checker, node) and node.id not in WHOLE_COUNTS:
            found.append(node)
        elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare)):
            waiting += ast.iter_child_nodes(node)
        elif isinstance(node, (ast.Attribute, ast.Subscript)):
            waiting.append(node.value)
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            waiting += [node.func] * isinstance(node.func, ast.Attribute)
            # x.view(batch_size * 2, 3) のように, 値の名前の無い所は大きさ
            waiting += [item for item in node.args if name in SCALED or any(
                isinstance(part, ast.Name) and part.id in checker.names
                for part in ast.walk(item)
            )]

    return found


def count_message(checker: "Checker", text: str, looped: bool = False) -> str:
    """
    件数を書いた式を読めなかった理由と, 書き方の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式
    looped: bool = False
        繰り返しの中で計算することがある式か

    Returns
    ----------
    message: str
        直す所の文 (件数の名前が無いか, 式の形を読めなければ空)
    """
    source = clean_text(text)
    try:
        tree = parse_formula(source, checker.models, mixed=True)
    except FormulaError:
        return ""
    if not any(is_count(checker, item) for item in ast.walk(tree)):
        return ""
    if not (checker.data or checker.reading.places):
        return ("入れたデータも、範囲から取る座標も無いので、件数は決まりません。大き"
                "さは、256 のような数で書いてください。")
    message = UNSIZED
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and (
            is_count(checker, node.right)
        ):
            message = (f"{UNSIZED}件ごとの平均は、mean(sum(x^2, dim=1)) のように、1 "
                       "件の中で合計してから mean で求めます。")
        if not isinstance(node, ast.Call):
            continue
        name, *sizes = node.func.id, *node.args[1:]
        if name == "arange":
            message = (f"{UNSIZED}同じ件どうしの組を選ぶなら、件どうしの表 M を使って"
                       "、ce(M, arange(件数)) のように 1 つの式に書いてください。行の順"
                       "番を使うなら、データに番号の列を足してください。")
        counted = [any(is_count(checker, item) for item in ast.walk(size))
                   for size in sizes]
        if name != "reshape" or not any(counted):
            continue
        value = ast.get_source_segment(source, node.args[0]) or ""
        found = likely_sizes(checker, value, looped)
        numbers = [counted_value(checker, size) for size in sizes]
        each = found[0][1:] if len(found) == 1 and (
            found[0][:1] == [CountedShapes.rows]
        ) else [None]
        added = next((
            ast.get_source_segment(source, size)
            for size, number, count in zip(sizes, numbers, counted)
            if count and (number is None or number % CountedShapes.rows)
        ), None)
        if added is not None:
            message = (
                f"{ast.get_source_segment(source, node)} の「{added}」は、大きさに"
                "書けません。件数は、学習では回によって変わるので、書けるのは、件数"
                "そのものか、「件数 * 2」のように整数を掛けた数だけです。"
            )
        elif counted.count(True) > 1:
            message = ("reshape で件数を書ける所は 1 つです。件どうしの表に軸を足すな"
                       "ら、M[:, :, None] のように書きます。")
        elif None not in (*each, *numbers) and -1 not in numbers:
            wanted = math.prod(numbers) / CountedShapes.rows
            message = (f"{ast.get_source_segment(source, node)} は、値の数が合いませ"
                       f"ん。{value} は 1 件に {math.prod(each):,} 個、書いた大きさは "
                       f"1 件に {wanted:,.0f} 個です。")
        elif len(found) == 1 and None not in found[0] and not any(
            size % CountedShapes.rows == 0 for size in found[0] if size
        ):
            message = (f"{value} ({' x '.join(map(str, found[0]))}) は、件ごとの値で"
                       "はないので、件数を書けません。大きさは数で書いてください。")
        else:
            shown = ["-1" if count else ast.unparse(size).replace("**", "^")
                     for size, count in zip(sizes, counted)]
            message = (f"{value} の大きさが、書いた行だけでは分かりません。件数の所を"
                       f" -1 にして、「reshape({', '.join([value, *shown])})」のように"
                       "書いてください。-1 は、残りの数になります。")

    return message
