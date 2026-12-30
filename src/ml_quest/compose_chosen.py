# 役割「式で組み立てる」の, [ ] の中に条件を書いた式を見る部分. 式の中の条件の値
# は 0 か 1 なので, 番号として使うと, 成り立つ所でなく 0 番目と 1 番目を選ぶ
import ast
import re
from copy import copy
from typing import TYPE_CHECKING, Optional

from ml_quest.compose_logic import WORDS, is_logic, spliced
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.formula_syntax import FormulaError, clean_text, parse_formula

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 括弧と, 1 つだけの =. ( は, 関数の括弧だけ名前の終わりから読む
SIGNS = re.compile(r"\w\s*\(|[()\[\]]|(?<![<>=!])=(?!=)")

# 列を 1 つ選んで, 軸を 1 つ減らす添字. 例: 笑顔[:, 0]
COLUMN = re.compile(r"\[\s*:\s*,\s*(\d+|-1)\s*\]")

# 件をまとめる関数. 条件を掛けた書き方に替えられる
FOLDS = ("mean", "sum", "mse", "mae")

# 値を 1 つずつ変えるだけの関数. 件を選んでから計算しても, 計算してから選んでも
# 同じ値になる
ONE_BY_ONE = (
    "abs", "sqrt", "exp", "log", "sin", "cos", "tan", "tanh", "sigmoid",
    "relu", "softplus", "sign", "floor", "ceil", "round", "clip", "stop"
)

# 軸を書かなければ, 値の全てを 1 つにまとめる関数
WHOLE_FOLDS = ("mean", "sum", "max", "min", "std", "var")


def spelled_equals(text: str) -> str:
    """
    [ ] の中に 1 つだけ書いた = を, == に替える関数

    関数の括弧の中の = は, 引数の名前に付けるものなので替えない

    Parameters
    ----------
    text: str
        式. 例: mean(z[笑顔 = 1], dim=0)

    Returns
    ----------
    spelled: str
        替えた式. 例: mean(z[笑顔 == 1], dim=0)
    """
    pieces, inside, start = [], [False], 0
    for found in SIGNS.finditer(text):
        sign = found.group()
        if sign == "=":
            pieces += [text[start:found.start()], "==" if inside[-1] else "="]
            start = found.end()
        elif sign in ")]":
            inside = inside[:-1] or [False]
        else:
            # 計算の順を決める ( の中は, 外側と同じ扱い
            inside.append(sign == "[" or sign == "(" and inside[-1])
    spelled = "".join([*pieces, text[start:]])

    return spelled


def parsed(text: str) -> tuple[str, Optional[ast.expr]]:
    """
    条件の書き方をそろえて, 式を読む関数

    Parameters
    ----------
    text: str
        式. 例: mean(z[(笑顔 = 1) & (年齢 > 3)], dim=0)

    Returns
    ----------
    source: str
        書き方をそろえた式
    tree: Optional[ast.expr]
        構文木 (読めなければ None)
    """
    source = spelled_equals(text)
    for pattern, word in WORDS:
        source = pattern.sub(word, source)
    source = clean_text(source)
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        tree = None

    return source, tree


def condition_of(node: ast.AST) -> Optional[ast.expr]:
    """
    [ ] の中に直に書いた条件を返す関数

    番号の表から選ぶつもりで条件に数を掛けた式などは, 条件と決めつけない

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    condition: Optional[ast.expr]
        条件 (無ければ None)
    """
    index = node.slice if isinstance(node, ast.Subscript) else None
    parts = index.elts if isinstance(index, ast.Tuple) else [index]
    condition = next((part for part in parts if isinstance(part, ast.Compare)
                      or part is not None and is_logic(part)), None)

    return condition


def bracketed(source: str, node: ast.expr) -> str:
    """
    掛けても計算の順が変わらないように, 要るときだけ括弧で囲んだ式を返す関数

    Parameters
    ----------
    source: str
        式の全体
    node: ast.expr
        その中の部分

    Returns
    ----------
    text: str
        式
    """
    text = spliced(source, node)
    simple = isinstance(node, (ast.Name, ast.Call, ast.Subscript,
                               ast.Constant))

    return text if simple else f"({text})"


def wrapped(text: str) -> str:
    """
    掛けても計算の順が変わらないように, 要るときだけ括弧で囲んだ式を返す関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    shown: str
        式
    """
    source = clean_text(text)
    shown = bracketed(source, ast.parse(source, mode="eval").body)

    return shown


def is_readable(checker: "Checker", text: str) -> bool:
    """
    式の形だけは読めるかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    readable: bool
        読めれば True (知らない名前があってもよい)
    """
    try:
        parse_formula(text, checker.models, mixed=True)
    except FormulaError:
        return False

    return True


def sized(checker: "Checker", looped: bool = False) -> Optional[Shapes]:
    """
    まだ直す所の残る課題で, 式の値の大きさを求めるものを作る関数

    Parameters
    ----------
    checker: Checker
        読んだ行と, データの 1 件の形を持つもの
    looped: bool = False
        繰り返しの中で計算する式か

    Returns
    ----------
    shapes: Optional[Shapes]
        大きさを求めるもの (読めない行を除いても作れなければ None)
    """
    reading = copy(checker.reading)
    reading.values = {
        name: text for name, text in reading.values.items()
        if is_readable(checker, text)
    }
    try:
        shapes = Shapes(reading, checker.data, None if looped else OUTSIDE)
    except FormulaError:
        shapes = None

    return shapes


def sizes_of(
    checker: "Checker", shapes: Optional[Shapes], text: str
) -> Optional[list]:
    """
    式の値の大きさを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Optional[Shapes]
        大きさを求めるもの
    text: str
        式

    Returns
    ----------
    sizes: Optional[list]
        件数の軸を含む大きさ (分からなければ None)
    """
    try:
        sizes = shapes.tree(parse_formula(
            text, checker.models, mixed=True
        )) if shapes is not None else None
    except FormulaError:
        sizes = None

    return sizes


def kept_column(found: re.Match) -> str:
    """
    列を 1 つ選ぶ添字を, 軸を減らさずに同じ列を選ぶ範囲にする関数

    Parameters
    ----------
    found: re.Match
        COLUMN に合った所

    Returns
    ----------
    text: str
        範囲. 例: [:, 0:1] ([:, -1] なら [:, -1:])
    """
    number = int(found[1])
    text = f"[:, {number}:{number + 1 if number >= 0 else ''}]"

    return text


def fitted(
    checker: "Checker", shapes: Optional[Shapes], value: str, asked: str,
    axis: int = 0
) -> str:
    """
    値に掛けられるように, 条件の軸の数を値にそろえた式を返す関数

    笑顔[:, 0] == 1 は件数だけの並びなので, 件数 x 3 の値にそのまま掛けると, 件
    数を 3 と比べることになる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Optional[Shapes]
        大きさを求めるもの
    value: str
        値の式. 例: z
    asked: str
        条件の式. 例: 笑顔[:, 0] == 1
    axis: int = 0
        条件で選ぶ軸

    Returns
    ----------
    condition: str
        条件の式. 例: 笑顔[:, 0:1] == 1 (大きさが分からないか, そろえ方が分から
        なければ空)
    """
    whole, given = (sizes_of(checker, shapes, text)
                    for text in (value, asked))
    if whole is None or given is None or not given:
        return ""

    # 選ぶ軸より後ろに要る, 大きさ 1 の軸の数
    after = len(whole) - axis - 1
    kept = COLUMN.sub(kept_column, asked)
    ones = ", 1" * after
    if len(given) == len(whole) or len(given) == 1 and after == 0:
        condition = asked
    elif len(given) == 1 and after == 1 and kept != asked and (
        sizes_of(checker, shapes, kept) or []
    )[1:] == [1] and is_widened(asked):
        condition = kept
    elif len(given) == 1 or axis == 0 and after and all(
        size == 1 for size in given[1:]
    ):
        condition = f"reshape({asked}, -1{ones})"
    elif axis == after == 0 and given[1:] == [1]:
        condition = f"({asked})[:, 0]"
    else:
        condition = ""

    return condition


def is_widened(asked: str) -> bool:
    """
    選んだ列の軸を残しても, 条件の値が変わらない式かを返す関数

    sort(z[:, 0]) や cumsum(z[:, 0], dim=-1) は, 列の軸を残すと, 件の並ぶ軸でなく長
    さ 1 の軸に沿った計算になる

    Parameters
    ----------
    asked: str
        条件の式. 例: z[:, 0] > mean(z[:, 0])

    Returns
    ----------
    widened: bool
        値を 1 つずつ変える関数か, 値の全てを 1 つにまとめる関数だけなら True
    """
    tree = ast.parse(asked, mode="eval")
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    picks = [ast.unparse(node)[len(ast.unparse(node.value)):]
             for node in ast.walk(tree) if isinstance(node, ast.Subscript)]
    widened = all(
        isinstance(call.func, ast.Name) and not call.keywords and (
            call.func.id in ONE_BY_ONE
            or call.func.id in WHOLE_FOLDS and len(call.args) == 1
        ) for call in calls
    ) and all(COLUMN.fullmatch(pick) for pick in picks) and not any(
        isinstance(node, ast.MatMult) for node in ast.walk(tree)
    )

    return widened


def is_scattered(
    checker: "Checker", shapes: Optional[Shapes], asked: str
) -> bool:
    """
    件ごとでなく, 値ごとの条件かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Optional[Shapes]
        大きさを求めるもの
    asked: str
        条件の式. 例: z > 0

    Returns
    ----------
    scattered: bool
        1 件に条件がいくつもあれば True (大きさが分からなければ False)
    """
    sizes = sizes_of(checker, shapes, asked) or []
    scattered = any(size != 1 for size in sizes[1:])

    return scattered


def chosen_message(
    checker: "Checker", text: str, looped: bool = False
) -> str:
    """
    [ ] の中に条件を書いて, 成り立つ所だけを取り出そうとした式を断る文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: mean(z[笑顔 == 1], dim=0)
    looped: bool = False
        繰り返しの中で計算する式か

    Returns
    ----------
    message: str
        直す所と, 書いた名前を使った書き方の文 (そういう所が無ければ空)
    """
    source, tree = parsed(text)
    node = next((node for node in ast.walk(tree or ast.Constant(0))
                 if condition_of(node) is not None), None)
    if node is None:
        return ""
    condition = condition_of(node)
    axis = node.slice.elts.index(condition) if isinstance(
        node.slice, ast.Tuple
    ) else 0
    asked, value = (spliced(source, part) for part in (condition, node.value))
    shapes = sized(checker, looped)
    fit = fitted(checker, shapes, value, asked, axis)
    used = fit or asked
    total = f"sum({wrapped(value)} * {wrapped(used)})", f"sum({used})"
    average = " / ".join(f"{part[:-1]}, dim={axis})" for part in total)
    if fit and is_scattered(checker, shapes, asked):
        average = (f"、選んだ値の全てなら {' / '.join(total)}、軸 {axis} だけで"
                   f"まとめるなら {average}")
    else:
        average = f" {average}"
    extreme = extreme_text(tree, node, value, used) if fit else ""
    message = (
        f"[ ] の中の条件「{asked}」では、成り立つ所だけを取り出せません。成り立"
        f"つ所の{extreme}平均は{average}、成り立たない所を 0 にした値は "
        f"where({used}, {value}, 0) と書いてください。" + (
            "" if fit else f"条件の軸の数は、{value} とそろえてください。"
        )
    ).replace("**", "^")

    return message


def extreme_text(
    tree: ast.expr, node: ast.Subscript, value: str, used: str
) -> str:
    """
    条件で選んだ値の最大か最小を求める式なら, 選ばずに求める書き方を返す関数

    成り立たない所を, 最大なら一番小さい値, 最小なら一番大きい値に替えてから求める

    Parameters
    ----------
    tree: ast.expr
        式の全体
    node: ast.Subscript
        条件で選んだ所. 例: ずれ[印 == 1]
    value: str
        選ぶ前の値. 例: ずれ
    used: str
        軸の数を値にそろえた条件. 例: 印 == 1

    Returns
    ----------
    text: str
        書き方. 例: 最大は max(where(印 == 1, ずれ, min(ずれ)))、 (全体の最大か最
        小を求める式でなければ空)
    """
    names = {"max": ("最大", "min"), "min": ("最小", "max")}
    name = next((
        name for name in names for call in ast.walk(tree)
        if isinstance(call, ast.Call) and not call.keywords and (
            isinstance(call.func, ast.Name) and call.func.id == name
            and call.args == [node]
            or isinstance(call.func, ast.Attribute) and call.func.attr == name
            and (call.args == [node]
                 or call.func.value is node and not call.args)
        )
    ), "")
    if not name:
        return ""
    word, other = names[name]
    text = f"{word}は {name}(where({used}, {value}, {other}({value})))、"

    return text


def picks_in(
    node: ast.AST, models: tuple[str, ...]
) -> Optional[list[ast.Subscript]]:
    """
    件をまとめる関数に渡した式から, 条件で件を選んだ所を集める関数

    Parameters
    ----------
    node: ast.AST
        渡した式
    models: tuple[str, ...]
        モデルの名前 (1 件ずつ計算するので, 選ぶ順を替えても同じ値になる)

    Returns
    ----------
    picks: Optional[list[ast.Subscript]]
        見つけた所 (選ぶ順を替えると値が変わる使い方なら None)
    """
    picks, waiting = [], [(node, True)]
    while waiting:
        item, plain = waiting.pop()
        if condition_of(item) is not None:
            others = item.slice.elts[1:] if isinstance(
                item.slice, ast.Tuple
            ) else []
            whole = all(isinstance(part, ast.Slice) and not (
                part.lower or part.upper or part.step
            ) for part in others)
            first = item.slice.elts[0] if others else item.slice
            if not plain or not whole or first is not condition_of(item):
                return None
            picks.append(item)
        within = plain and not isinstance(item, ast.Subscript) and (
            not isinstance(item, ast.Call) or isinstance(item.func, ast.Name)
            and item.func.id in (*ONE_BY_ONE, *models)
        )
        waiting += [(child, within) for child in ast.iter_child_nodes(item)
                    if isinstance(child, (ast.expr, ast.keyword))]

    return picks


def weighed(
    checker: "Checker", shapes: Optional[Shapes], source: str, call: ast.Call
) -> str:
    """
    条件で選んだ件をまとめる計算を, 条件を掛ける書き方に替える関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Optional[Shapes]
        大きさを求めるもの
    source: str
        式の全体
    call: ast.Call
        件をまとめる関数の呼び出し

    Returns
    ----------
    text: str
        替えた書き方 (同じ値になると言い切れなければ空)
    """
    found = [picks_in(part, tuple(checker.models)) for part in call.args]
    picks = [pick for part in found for pick in part or []]
    same = {ast.dump(condition_of(pick)) for pick in picks}
    options = {item.arg: item.value for item in call.keywords}
    dim = options.get("dim")
    rows = isinstance(dim, ast.Constant) and dim.value == 0
    paired = call.func.id in ("mse", "mae")
    if None in found or len(same) != 1 or not (rows or dim is None) or (
        len(call.args) != 1 + paired
    ):
        return ""
    parts = []
    for part in call.args:
        # 選んだ所を, 選ぶ前の値に戻す. 後ろから替えて, 前の位置を変えない
        whole, start = source.encode(), part.col_offset
        shown = whole[start:part.end_col_offset]
        for pick in sorted(picks, key=lambda item: -item.col_offset):
            if part.col_offset <= pick.col_offset < part.end_col_offset:
                shown = (shown[:pick.col_offset - start]
                         + bracketed(source, pick.value).encode()
                         + shown[pick.end_col_offset - start:])
        lone = isinstance(part, (ast.Name, ast.Call, ast.Subscript))
        text = shown.decode()
        parts.append(text if lone else f"({text})")
    value = parts[0] if not paired else (
        f"({parts[0]} - {parts[1]})^2" if call.func.id == "mse"
        else f"abs({parts[0]} - {parts[1]})"
    )
    asked = fitted(checker, shapes, value, spliced(
        source, condition_of(picks[0])
    ))
    # 値ごとの条件で選ぶと, PyTorch と NumPy では値が 1 列に並ぶので, 軸 0 だけの
    # 計算か全ての計算かを決められない
    if not asked or rows and is_scattered(checker, shapes, spliced(
        source, condition_of(picks[0])
    )):
        return ""
    held = wrapped(asked)
    ends = "".join(f", {name}={ast.unparse(item)}"
                   for name, item in options.items())
    if call.func.id == "sum":
        text = f"sum({value} * {held}{ends})"
    elif rows:
        text = f"sum({value} * {held}{ends}) / sum({asked}{ends})"
    else:
        # 1 件に値がいくつあっても, 件数だけで割った値にならない書き方
        text = f"mean({value} * {held}) / mean({asked})"

    return text


def is_tight(tree: ast.expr, call: ast.Call) -> bool:
    """
    割り算に替えると, 前後の計算と順が変わる所にある呼び出しかを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の全体
    call: ast.Call
        その中の呼び出し

    Returns
    ----------
    tight: bool
        掛け算, 割り算, 累乗の片方か, 添字の付いた値なら True
    """
    tight = any(
        isinstance(node, ast.Subscript) and node.value is call
        or isinstance(node, ast.BinOp) and call in (node.left, node.right)
        and not isinstance(node.op, (ast.Add, ast.Sub))
        for node in ast.walk(tree)
    )

    return tight


def spelled_chosen(
    checker: "Checker", text: str, looped: bool = False
) -> str:
    """
    条件で選んだ件の平均や合計を, 条件を掛ける書き方に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: mean(z[笑顔 == 1], dim=0) - 真ん中
    looped: bool = False
        繰り返しの中で計算する式か

    Returns
    ----------
    spelled: str
        直した式. 例: sum(z * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0) - 真ん
        中 (直す所が無いか, 1 つでも直せない所があれば, 元の式)
    """
    shapes, spelled = None, text
    while True:
        source, tree = parsed(spelled)
        if not any(condition_of(node) is not None
                   for node in ast.walk(tree or ast.Constant(0))):
            return spelled
        shapes = shapes or sized(checker, looped)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id in FOLDS]
        found = [(call, weighed(checker, shapes, source, call))
                 for call in calls]
        call, fixed = next((item for item in found if item[1]), (None, ""))
        if call is None:
            return text
        if is_tight(tree, call) and call.func.id != "sum":
            fixed = f"({fixed})"
        whole = source.encode()
        spelled = (whole[:call.col_offset] + fixed.encode()
                   + whole[call.end_col_offset:]).decode().replace("**", "^")
