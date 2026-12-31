# 役割「式で組み立てる」の, W.expand(件数, 4, 3), full((件数, 2), 0.5), zeros(x.shape)
# のように, 値を並べて大きさをそろえる呼び出しを, 同じ値になる書き方に直す部分. 式の
# 計算は, 長さ 1 の軸を相手に合わせて並べるので, 並べたい大きさの 0 を足す式にする
import ast
import functools
import math
from typing import TYPE_CHECKING, Iterator, Optional

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_chosen import bracketed
from ml_quest.compose_counts import COUNT, MADE
from ml_quest.compose_known_numbers import ROUNDING, KnownNumbers
from ml_quest.compose_same_calls import called, respelled, rewritten_calls
from ml_quest.compose_sized import (
    SHAPING, CountedShapes, counted_value, is_count, likely_sizes,
    rewritten_counts, steady_sizes
)
from ml_quest.compose_tool_ways import rewritten_tools
from ml_quest.formula_syntax import FUNCTIONS

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 並べた後の大きさを渡す関数, 並べる回数を渡す関数, 相手の値を渡す関数
SPREADING = ("expand", "broadcast_to")
REPEATING = ("repeat", "tile")
MATCHING = {"expand_as": "expand", "view_as": "view", "reshape_as": "view"}

# 式の関数のうち, 道具の書き方では, 軸の番号か始めの数も順に渡す関数
PLACED = ("cat", "stack", "arange")


def spelled_calls(
    checker: "Checker", text: str, looped: bool = True
) -> str:
    """
    関数の呼び出しと, 大きさを書く所の件数を, 同じ値になる式の書き方に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: asin(x), reshape(E(x), 件数, 3, 3), ones(x.shape[0], 1)
    looped: bool = True
        繰り返しの中で計算することがある式か

    Returns
    ----------
    spelled: str
        直した式. 例: atan2(x, sqrt(1 - x^2)), reshape(E(x), -1, 3, 3),
        x[:, :1] * 0 + 1 (意味か大きさを 1 つに決められない所と, 読めない式は,
        元のまま)
    """
    spelled = respelled(
        text, functools.partial(rewritten_all, checker, looped)
    )

    return spelled


def rewritten_all(
    checker: "Checker", looped: bool, source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    直せる呼び出し, 値を並べる所, 件数の順に, 直す所を返す関数

    x.reshape(件数, 2, 3).transpose(1, 2).reshape(件数, 6) のように続けた式は, 片
    方を直すともう片方の大きさが分かるので, 交互に直せるように 1 つにまとめる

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
        直す所
    fixed: str
        同じ値になる書き方
    """
    yield from rewritten_calls(checker, looped, source, tree)
    yield from rewritten_tools(checker, looped, source, tree)
    for node in reversed(list(ast.walk(tree))):
        fixed = spread_text(checker, source, node, looped) if (
            isinstance(node, ast.Call)
        ) else ""
        if fixed:
            yield node, fixed
    yield from rewritten_counts(checker, looped, source, tree)
    yield from rewritten_numbers(checker, source, tree)


def spread_text(
    checker: "Checker", source: str, node: ast.Call, looped: bool
) -> str:
    """
    値を並べて大きさをそろえる呼び出しの, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Call
        呼び出し. 例: W[None].expand(件数, 4, 3)
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方. 例: (W[None] + zeros(件数, 1, 1)) (値を並べる関数でないか, 大きさ
        が合うと言い切れなければ空)
    """
    if len(node.args) == 1 and isinstance(node.args[0], ast.Starred):
        # ones(*x.shape) は ones(x.shape) と同じ
        node = ast.Call(node.func, [node.args[0].value], node.keywords)
    name, package, given = called(checker, node)
    if node.keywords or name in (*checker.names, *checker.models):
        return ""
    alike = shaped_value(checker, given[-1]) if given else None
    if name in MATCHING and len(given) == 2:
        name, alike = MATCHING[name], given[1]
    if name == "full" and package != "." and len(given) == 2:
        alike = shaped_value(checker, given[0])
        filled = bracketed(source, given[1])
        fixed = f"(0 * {bracketed(source, alike)} + {filled})" if alike else (
            f"(zeros({', '.join(size_texts(source, given[:1]))}) + {filled})"
        )
    elif name in MADE and MADE[name][0] == 0 and package != "." and (
        alike and len(given) == 1
    ):
        fixed = MADE[name][1].format(like=bracketed(source, alike))
        fixed = f"({fixed})" if name == "zeros" else fixed
    elif name in (*SHAPING, *SPREADING) and alike and len(given) == 2:
        fixed = matched_text(checker, source, name, [given[0], alike], looped)
    elif name in SPREADING and given:
        fixed = widened_text(checker, source, given, looped, False)
    elif name in REPEATING and len(given) > 1 and (
        name == "tile" or package == "." and is_repeated(checker, given)
    ):
        fixed = widened_text(checker, source, given, looped, True)
    else:
        fixed = ""

    return fixed


def shaped_value(
    checker: "Checker", node: ast.expr
) -> Optional[ast.expr]:
    """
    x.shape か x.size() の x を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        大きさを書く所

    Returns
    ----------
    value: Optional[ast.expr]
        大きさを調べる値 (値の全ての軸の大きさを調べる書き方でなければ None)
    """
    value = None
    if isinstance(node, ast.Attribute) and node.attr == "shape":
        value = node.value
    elif isinstance(node, ast.Call) and not node.keywords:
        name, package, given = called(checker, node)
        if (name, package, len(given)) == ("size", ".", 1):
            value = given[0]

    return value


def size_texts(source: str, given: list[ast.expr]) -> list[str]:
    """
    大きさを書いた式を, 軸ごとに返す関数

    Parameters
    ----------
    source: str
        式
    given: list[ast.expr]
        渡した大きさ. (3, 3) のように囲んで渡すこともある

    Returns
    ----------
    texts: list[str]
        軸ごとの大きさの式
    """
    texts = [ast.get_source_segment(source, item) or ""
             for item in listed_sizes(given)]

    return texts


def listed_sizes(given: list[ast.expr]) -> list[ast.expr]:
    """
    囲んで渡した大きさを, 軸ごとに分けて返す関数

    Parameters
    ----------
    given: list[ast.expr]
        渡した大きさ. 例: (3, 3)

    Returns
    ----------
    sizes: list[ast.expr]
        軸ごとの大きさ
    """
    listed = len(given) == 1 and isinstance(given[0], (ast.Tuple, ast.List))
    sizes = list(given[0].elts) if listed else given

    return sizes


def is_repeated(checker: "Checker", given: list[ast.expr]) -> bool:
    """
    x.repeat(…) が, 軸ごとに並べる回数を渡す PyTorch の書き方かを返す関数

    NumPy の x.repeat(3, 1) は, 軸 1 の値を 1 つずつ 3 回並べる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    given: list[ast.expr]
        並べる値と, 渡した数

    Returns
    ----------
    repeated: bool
        PyTorch の書き方としか読めなければ True
    """
    times = listed_sizes(given[1:])
    axis = numbered(times[-1])
    repeated = len(times) > 2 or len(given) == 2 and len(times) == 2 or (
        len(times) == 2 and (
            is_count(checker, times[0]) or axis is None or axis > 1
        )
    )

    return repeated


def matched_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    looped: bool
) -> str:
    """
    ほかの値と同じ大きさにする呼び出しの, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前. 例: expand, view
    given: list[ast.expr]
        値と, 大きさを合わせる相手
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方. 例: (x + 0 * y), reshape(x, 件数, 3) (大きさが合うと言い切れなけ
        れば空)
    """
    texts = [bracketed(source, item) for item in given]
    found = [likely_sizes(checker, text, looped) for text in texts]
    if any(len(sizes) != 1 or None in sizes[0] for sizes in found):
        return ""
    (whole,), (wanted,) = found
    if name in SPREADING:
        led = led_text(texts[0], steady_sizes(checker, texts[0], looped),
                       len(wanted))
        fixed = "" if zeros_sizes(
            whole, wanted, [""] * len(wanted)
        ) is None else f"({led} + 0 * {texts[1]})"
    else:
        # P[1:] の件の数は数として書けないので, 残りの大きさから決める
        steady = steady_sizes(checker, texts[1], looped)
        sizes = ["-1" if size is None else COUNT if (
            size == CountedShapes.rows
        ) else str(size) for size in steady]
        same = math.prod(whole) == math.prod(wanted)
        fixed = f"reshape({', '.join([texts[0], *sizes])})" if (
            None not in steady or steady.count(None) == 1 and same
        ) else ""

    return fixed


def widened_text(
    checker: "Checker", source: str, given: list[ast.expr], looped: bool,
    repeated: bool
) -> str:
    """
    長さ 1 の軸を並べる呼び出しの, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    given: list[ast.expr]
        並べる値と, 並べた後の大きさか, 並べる回数
    looped: bool
        繰り返しの中で計算することがある式か
    repeated: bool
        並べる回数を渡したか

    Returns
    ----------
    fixed: str
        書き方. 例: (W[None] + zeros(件数, 1, 1)) (長さが 1 でない軸を繰り返すか,
        大きさが分からなければ空)
    """
    value, *rest = given
    shown = bracketed(source, value)
    found = likely_sizes(checker, shown, looped)
    if len(found) != 1:
        return ""
    whole = found[0]
    texts = size_texts(source, rest)
    numbers = [counted_value(checker, item) for item in listed_sizes(rest)]
    if repeated:
        # 並べる回数が 1 の軸は, 元の大きさ (-1) のまま
        lead = len(whole) - len(numbers)
        texts, numbers = ["1"] * lead + texts, [1] * lead + numbers
        lead = len(numbers) - len(whole)
        numbers = [
            number if place < lead or whole[place - lead] == 1 else
            -1 if number == 1 else None for place, number in enumerate(numbers)
        ]
    sizes = zeros_sizes(whole, numbers, texts)
    led = led_text(shown, steady_sizes(checker, shown, looped), len(numbers))
    if sizes is None or not led:
        return ""
    parts = [led]

    # 0 を件数だけ並べる zeros(件数, 5) は, 件数を前に書く. ほかの軸に並べるなら,
    # 軸を足した後に置く
    place = next((place for place, number in enumerate(numbers) if place and (
        sizes[place] != "1" and number == CountedShapes.rows
    )), None)
    if place is not None:
        lone = ["-1" if at == place else "1" for at in range(len(sizes))]
        parts.append(f"reshape(zeros({COUNT}), {', '.join(lone)})")
        sizes[place] = "1"
    if set(sizes) != {"1"}:
        parts.append(f"zeros({', '.join(sizes)})")
    fixed = led if len(parts) == 1 else f"({' + '.join(parts)})"

    return fixed


def led_text(shown: str, whole: list[Optional[int]], axes: int) -> str:
    """
    前に長さ 1 の軸を足して, 軸の数をそろえた式を返す関数

    軸の数の違う値は, 式ではそのまま足せない

    Parameters
    ----------
    shown: str
        値の式
    whole: list[Optional[int]]
        その大きさ (P[1:] の件の数のように, 数で書けない軸は None)
    axes: int
        そろえた後の軸の数

    Returns
    ----------
    led: str
        式. 例: reshape(W, 1, 4, 3) (数で書けない軸が 2 つ以上あれば空)
    """
    lead = axes - len(whole)
    if lead <= 0:
        return shown
    sizes = ["-1" if size in (None, CountedShapes.rows) else str(size)
             for size in [1] * lead + whole]
    led = f"reshape({', '.join([shown, *sizes])})" if (
        sizes.count("-1") < 2
    ) else ""

    return led


def zeros_sizes(
    whole: list[Optional[int]], wanted: list[Optional[int]],
    texts: list[str]
) -> Optional[list[str]]:
    """
    値に足すと, 決めた大きさに並ぶ 0 の値の大きさを返す関数

    Parameters
    ----------
    whole: list[Optional[int]]
        並べる値の大きさ
    wanted: list[Optional[int]]
        並べた後の大きさ (-1 は元のまま)
    texts: list[str]
        その式

    Returns
    ----------
    sizes: Optional[list[str]]
        大きさの式. 変わらない軸は 1 (長さが 1 でない軸を並べることになるか, 大き
        さが分からなければ None)
    """
    lead = len(wanted) - len(whole)
    if lead < 0:
        return None
    sizes = []
    for number, size, text in zip(wanted, [None] * lead + whole, texts):
        fresh = len(sizes) < lead
        if number is None or fresh and number == -1:
            return None
        if not fresh and number in (-1, size):
            sizes.append("1")
        elif fresh or size == 1:
            sizes.append(text)
        else:
            return None

    return sizes


def rewritten_numbers(
    checker: "Checker", source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    数しか書けない所に, 決まった整数の名前を書いた所と, その数を返す関数

    ほかに直す所の無い式だけに使う. 名前のまま読める所は, 書いたまま残す. 整数を丸
    括弧で並べた行も, 角括弧で並べた行に直す

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式. 例: sum(q, dim=w - 3)
    tree: ast.AST
        その構文木

    Yields
    ----------
    node: ast.expr
        名前か計算を書いた所
    fixed: str
        数. 例: 1
    """
    if isinstance(tree, ast.Tuple) and all(
        numbered(item) is not None for item in tree.elts
    ):
        # window = (2, 4) の行は, 数を並べた行として読む
        yield tree, f"[{', '.join(str(numbered(item)) for item in tree.elts)}]"
    known = KnownNumbers(checker.reading, rounded=True)
    called_names = {node.func for node in ast.walk(tree)
                    if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        for item in number_places(checker, node):
            # 数だけの計算は, 掛け算の書き忘れのこともあるので, 切り捨てる割り算だけ
            named = item is node and isinstance(node, ast.BinOp) or any(
                isinstance(part, ast.Name) and part not in called_names
                for part in ast.walk(item)
            )
            number = known.number(item) if named else None
            if type(number) is int:
                yield item, str(number)


def number_places(checker: "Checker", node: ast.AST) -> list[ast.expr]:
    """
    整数を書くことのある所のうち, 名前のままでは読めない所を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        式の部分

    Returns
    ----------
    places: list[ast.expr]
        // の計算, int や max の呼び出し, 道具の関数に渡した値, dim= のように名前を
        付けて渡した値, 並べて選ぶ番号
    """
    places: list[ast.expr] = []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv):
        places = [node]
    elif isinstance(node, ast.Call):
        name, package, given = called(checker, node)
        tooled = package or name not in FUNCTIONS or (
            name in PLACED and len(given) > 1
        )
        if name and name not in (*checker.names, *checker.models):
            places = [*([node] if name in ROUNDING else []),
                      *(given[package == ".":] if tooled else []),
                      *(item.value for item in node.keywords)]
    elif isinstance(node, ast.Subscript):
        listed = isinstance(node.slice, ast.Tuple)
        places = [item for item in (
            node.slice.elts if listed else [node.slice]
        ) if isinstance(item, ast.List) or isinstance(
            node.value, (ast.Attribute, ast.Call)
        ) and not isinstance(item, ast.Slice)]

    # (w, 4) のように囲んで渡した大きさは, 1 つずつ調べる
    while any(isinstance(item, (ast.List, ast.Tuple)) for item in places):
        places = [part for item in places for part in (
            item.elts if isinstance(item, (ast.List, ast.Tuple)) else [item]
        )]

    return places
