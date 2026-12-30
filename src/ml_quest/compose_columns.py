# 役割「式で組み立てる」の, 表の列を 1 次元の配列として書いた式を読む部分. 表の列は件
# 数 x 1 の表として計算するが, NumPy や pandas では 1 次元の配列なので, x[:, None] は
# 件数 x 1 になる. 件数 x 1 x 1 と読むと, 止まらずに別の答えになる
import ast
from typing import TYPE_CHECKING, Iterable, Iterator, Optional

from ml_quest.compose_axis_marks import (
    ADDING, MARKS, added_places, is_mark, numbered
)
from ml_quest.compose_shapes import REDUCED, SAME_SIZE, SINGLE, SOLVERS
from ml_quest.formula_book import PROGRESS
from ml_quest.formula_syntax import CONSTANTS, clean_text

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 値の見え方. LINE は, 表の列だけから 1 件に 1 つずつ計算した値 (使う人には 1 次元
# の配列), FIXED は, 書いたとおりの軸を持つ値, ONE は 1 つの数, MIXED は, LINE と
# FIXED を 1 つずつ計算した値, UNKNOWN は, 言い切れない値
LINE, FIXED, ONE, MIXED, UNKNOWN = "line", "fixed", "one", "mixed", ""

# 値を並べた軸に沿って計算する関数と, 位置ごとに計算して軸の数を変えない関数
ALONG = ("softmax", "log_softmax", "cumsum", "cumprod", "sort", "argsort",
         "fft", "ifft", "flip", "roll")
EACH = (*(name for name in SAME_SIZE if name not in (
    *ALONG, "fft2", "ifft2", "inv", "expm", "cross"
)), "max", "min", "maximum", "minimum")

# 道具の名前 (値の後に付けた関数と見分ける) と, 後ろから数えた最後の軸
TOOLS = ("np", "numpy", "jnp", "torch", "math")
LAST_AXIS = "-1"


def text_view(checker: "Checker", text: str) -> str:
    """
    式の文の値の見え方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: 2 * x (x は表の列)

    Returns
    ----------
    view: str
        LINE, FIXED, ONE, MIXED, UNKNOWN のどれか (読めない式なら UNKNOWN)
    """
    tree = plain_tree(text)
    view = UNKNOWN if tree is None else value_view(checker, tree)

    return view


def plain_tree(text: str) -> Optional[ast.expr]:
    """
    直す前の式も読める構文木を返す関数

    Parameters
    ----------
    text: str
        式. 例: np.exp(x)[:, None]

    Returns
    ----------
    tree: Optional[ast.expr]
        読んだままの構文木 (読めない式なら None)
    """
    try:
        tree = ast.parse(clean_text(text), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    return tree


def value_view(
    checker: "Checker", node: ast.AST, seen: tuple[str, ...] = ()
) -> str:
    """
    値の見え方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        値の構文木 (直す前の書き方を含んでもよい)
    seen: tuple[str, ...] = ()
        たどっている途中の名前

    Returns
    ----------
    view: str
        LINE, FIXED, ONE, MIXED, UNKNOWN のどれか
    """
    if isinstance(node, ast.Constant):
        view = ONE
    elif isinstance(node, ast.Name):
        # 繰り返しの中の量は, どの繰り返しからたどったかで変わる
        key = (node.id, *(
            name for name in seen if name in checker.reading.states
        ))
        if key not in checker.views:
            checker.views[key] = name_view(checker, node.id, seen)
        view = checker.views[key]
    elif isinstance(node, ast.Subscript):
        view = ONE if is_picked(checker, node) else chosen_view(
            value_view(checker, node.value, seen), node
        )
    elif isinstance(node, (ast.Call, ast.List, ast.Tuple)):
        view = call_view(checker, node, seen)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        view = product_view(*(value_view(checker, item, seen)
                              for item in (node.left, node.right)))
    elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare)):
        view = joined_view(
            value_view(checker, item, seen)
            for item in ast.iter_child_nodes(node)
            if isinstance(item, ast.expr)
        )
    else:
        view = UNKNOWN

    return view


def joined_view(views: Iterable[str]) -> str:
    """
    いくつかの値を位置ごとに計算した値の見え方を返す関数

    Parameters
    ----------
    views: Iterable[str]
        それぞれの値の見え方

    Returns
    ----------
    view: str
        合わせた値の見え方
    """
    found = set(views) - {ONE}
    if UNKNOWN in found:
        view = UNKNOWN
    elif len(found) > 1:
        view = MIXED
    else:
        view = found.pop() if found else ONE

    return view


def product_view(left: str, right: str) -> str:
    """
    行列の積の見え方を返す関数

    Parameters
    ----------
    left: str
        左の値の見え方
    right: str
        右の値の見え方

    Returns
    ----------
    view: str
        行列と表の列の積は, 行ごとに 1 つの数なので LINE. 列を左に書いた積は, 並び
        と 件数 x 1 の表で違う計算なので UNKNOWN
    """
    view = right if left == FIXED and right in (FIXED, LINE) else UNKNOWN

    return view


def name_view(checker: "Checker", name: str, seen: tuple[str, ...]) -> str:
    """
    名前の値の見え方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        式の中の名前
    seen: tuple[str, ...]
        たどっている途中の名前

    Returns
    ----------
    view: str
        LINE, FIXED, ONE, MIXED, UNKNOWN のどれか
    """
    reading = checker.reading
    written = reading.values.get(name, reading.constants.get(name))
    state = reading.states.get(name)
    if name in checker.data:
        view = data_view(checker, name)
    elif name in seen:
        view = FIXED
    elif state is not None:
        # 始めの値と次の値のどちらかに表の列があると, 進めるうちに軸が変わることが
        # ある
        found = joined_view(text_view_within(checker, text, (*seen, name))
                            for text in state.values())
        view = found if found in (ONE, FIXED) else UNKNOWN
    elif isinstance(written, str):
        view = text_view_within(checker, written, (*seen, name))
    elif name in reading.places:
        # 範囲から引いた点も, 1 つの座標なら 1 件に 1 つの数
        place = reading.places[name]
        view = FIXED if isinstance(place, dict) and (
            place.get("size", 1) != 1
        ) else LINE
    elif name in reading.unknowns:
        held = reading.unknowns[name]
        view = FIXED if any(
            held.get(key) for key in ("shape", "each", "order")
        ) else ONE
    elif name in CONSTANTS or name == PROGRESS or isinstance(
        written, (int, float, complex)
    ):
        view = ONE
    else:
        view = UNKNOWN if name in reading.broken and name not in (
            reading.defined
        ) else FIXED

    return view


def text_view_within(
    checker: "Checker", text: str, seen: tuple[str, ...]
) -> str:
    """
    途中の量の式の見え方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        途中の量の式
    seen: tuple[str, ...]
        たどっている途中の名前

    Returns
    ----------
    view: str
        値の見え方 (読めない式なら UNKNOWN)
    """
    tree = plain_tree(text)
    view = UNKNOWN if tree is None else value_view(checker, tree, seen)

    return view


def data_view(checker: "Checker", name: str) -> str:
    """
    入れたデータの名前の見え方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        データの名前

    Returns
    ----------
    view: str
        1 件が 1 つの数の表の列なら LINE. 配列のファイルに入っていた 1 件に 1 つの値
        は, 並びと 件数 x 1 の表のどちらで保存したかの記録が無いので UNKNOWN
    """
    source = checker.reading.rows.get(name, {}).get("data", name)
    shape, trait = checker.data[name], checker.traits.get(source, {})
    if shape != [1]:
        view = FIXED
    elif "packed" in trait or "per" in trait and "column" not in trait:
        view = UNKNOWN
    else:
        view = LINE if not trait or "column" in trait else FIXED

    return view


def is_picked(checker: "Checker", node: ast.Subscript) -> bool:
    """
    求める値から 1 つの数だけを選んだ所かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.Subscript
        [ ] で選んだ所の構文木. 例: a[0]

    Returns
    ----------
    picked: bool
        全ての軸を番号で選んでいれば True
    """
    held = checker.reading.unknowns.get(getattr(node.value, "id", ""), {})
    pieces = chosen_pieces(node)
    picked = len(pieces) == len(held.get("shape") or []) and all(
        numbered(piece) is not None for piece in pieces
    )

    return picked


def chosen_view(view: str, node: ast.Subscript) -> str:
    """
    [ ] で選んだ値の見え方を返す関数

    Parameters
    ----------
    view: str
        選ぶ前の値の見え方
    node: ast.Subscript
        [ ] で選んだ所の構文木

    Returns
    ----------
    chosen: str
        2 つ目の軸も選んだ所は, 書いたとおりの軸なので FIXED. x[1:] のように, 件を選
        んだだけの列は LINE
    """
    pieces = chosen_pieces(node)
    marked = any(is_mark(piece) for piece in pieces)
    if view in (FIXED, ONE) or view == LINE and (
        marked or len(pieces) > 1
    ):
        chosen = FIXED
    elif view == LINE and isinstance(pieces[0], ast.Slice):
        chosen = LINE
    else:
        chosen = UNKNOWN

    return chosen


def chosen_pieces(node: ast.Subscript) -> list[ast.expr]:
    """
    [ ] の中の, コンマで区切ったものを返す関数

    Parameters
    ----------
    node: ast.Subscript
        [ ] で選んだ所の構文木

    Returns
    ----------
    pieces: list[ast.expr]
        1 つずつの構文木
    """
    pieces = (node.slice.elts if isinstance(node.slice, ast.Tuple)
              else [node.slice])

    return pieces


def names_table(node: ast.Subscript) -> bool:
    """
    x[:, None, 0] のように, 2 つ目の軸も選んでいるかを返す関数

    x[..., 0, None] のように「...」と一緒に選んだ所も, 1 次元の配列とみなすと, 列
    でなく件を選んでしまう

    Parameters
    ----------
    node: ast.Subscript
        [ ] で選んだ所の構文木

    Returns
    ----------
    named: bool
        件数 x 1 の表と分かって書いた所なら True
    """
    marks = [piece for piece in chosen_pieces(node) if not is_mark(piece)]
    chosen = [piece for piece in marks if not (
        isinstance(piece, ast.Constant) and piece.value is Ellipsis
    )]
    named = len(chosen) > 1 or len(marks) > len(chosen) and any(
        not isinstance(piece, ast.Slice)
        or any((piece.lower, piece.upper, piece.step)) for piece in chosen
    )

    return named


def called_parts(
    node: ast.AST
) -> tuple[str, list[ast.expr], Optional[str]]:
    """
    呼び出しの, 関数の名前, 渡した値, 軸の番号を返す関数

    Parameters
    ----------
    node: ast.AST
        呼び出しか, [ ] で並べた値の構文木. x.sum(0) と np.sum(x, axis=0) のどちら
        の書き方でもよい

    Returns
    ----------
    parts: tuple[str, list[ast.expr], Optional[str]]
        名前 (分からなければ空), 値, 軸の番号の文字 (書いていなければ None)
    """
    if not isinstance(node, ast.Call):
        return "stack", list(node.elts), "0"
    owner = node.func.value if isinstance(node.func, ast.Attribute) else None
    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
    given = list(node.args)
    if owner is not None and getattr(owner, "id", "") not in TOOLS:
        given = [owner, *given]
    axis = next((ast.unparse(item.value) for item in node.keywords
                 if item.arg in ("dim", "axis")), None)
    if len(given) > 1 and axis is None and name in (
        *ALONG, *REDUCED, "cat", "stack", "concatenate"
    ) and (owner is not None or name not in ("max", "min")):
        # sum(x, 1) の 2 つ目の数は軸の番号. max(x, 0) だけは, 2 つの値を比べる式
        last = ast.unparse(given[-1])
        if last.lstrip("-").isdigit():
            axis, given = last, given[:-1]
    parts = name, given, axis

    return parts


def call_view(
    checker: "Checker", node: ast.AST, seen: tuple[str, ...]
) -> str:
    """
    呼び出しの値の見え方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.AST
        呼び出しか, [ ] で並べた値の構文木
    seen: tuple[str, ...]
        たどっている途中の名前

    Returns
    ----------
    view: str
        LINE, FIXED, ONE, MIXED, UNKNOWN のどれか
    """
    name, given, axis = called_parts(node)
    if name in checker.models or name == "reshape":
        return FIXED
    views = [value_view(checker, item, seen) for item in given]
    joined = joined_view(views)
    if name in ("cat", "concatenate") and UNKNOWN not in views and (
        axis == "1" or {*views} == {LINE} and axis in (None, "0")
    ):
        view = FIXED if axis == "1" else LINE
    elif name in SINGLE:
        view = ONE
    elif name in REDUCED and len(given) == 1:
        view = ONE if axis is None else FIXED if (
            axis == "1" or views[0] != LINE
        ) and views[0] != UNKNOWN else UNKNOWN
    elif name in EACH:
        view = joined
    elif name in ALONG:
        view = joined if axis == "0" or joined != LINE else UNKNOWN
    elif name in SOLVERS and len(views) == 2:
        view = product_view(*views)
    else:
        view = FIXED if {*views} <= {FIXED, ONE} else UNKNOWN

    return view


def lined_part(
    checker: "Checker", node: ast.expr, value: ast.expr, place: int
) -> Optional[str]:
    """
    軸を足す前に, 表の列から外す軸の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        軸を足す所の全体. 例: x[:, None]
    value: ast.expr
        軸を足す値. 例: x
    place: int
        足す軸の番号

    Returns
    ----------
    part: Optional[str]
        1 次元の配列のつもりの表の列なら [:, 0]. 書いたとおりの軸に足すなら空. どちら
        のつもりかを言い切れなければ None
    """
    # 1 次元の配列に足せる軸の番号は, 前から 0 と 1, 後ろから -1 と -2
    exact = names_table(node) if isinstance(node, ast.Subscript) else (
        place not in (0, 1, -1, -2)
    )
    view = FIXED if exact else value_view(checker, value)
    part = "[:, 0]" if view == LINE else (
        "" if view in (FIXED, ONE) else None
    )

    return part


def unclear_mark(checker: "Checker", text: str) -> str:
    """
    軸を足す値のうち, どの軸に足すかを言い切れないものを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        書いた式. 例: z[:, None] (z = u - x. u はモデル, x は表の列)

    Returns
    ----------
    name: str
        軸を足す値の式 (無ければ空)
    """
    tree = plain_tree(text) if MARKS.search(text) else None
    name = next((
        ast.unparse(value).replace("**", "^")
        for node, value, place, _ in added_places(tree)
        if lined_part(checker, node, value, place) is None
    ), "") if tree is not None else ""

    return name


def is_unclear_axis(checker: "Checker", text: str) -> bool:
    """
    表の列の, 最後の軸に沿って計算する式かを返す関数

    x.sum(-1) は, 1 次元の配列なら全ての合計, 件数 x 1 の表なら 1 件ずつの値なので, ど
    ちらのつもりかを言い切れない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        直した式

    Returns
    ----------
    unclear: bool
        どちらのつもりかを言い切れない計算があれば True
    """
    tree = plain_tree(text)
    for node in ast.walk(tree) if tree is not None else ():
        if isinstance(node, ast.Call):
            name, given, axis = called_parts(node)
            views = {value_view(checker, item) for item in given}
            if axis == LAST_AXIS and views and views <= {LINE, UNKNOWN}:
                return True

    return False


def lined_text(checker: "Checker", pieces: list[str]) -> list[str]:
    """
    並べる値がどれも表の列なら, 列の軸を外した書き方に直す関数

    np.stack([x, y], axis=1) は, 1 次元の配列の x と y から 件数 x 2 の表を作る式

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    pieces: list[str]
        並べる値の式

    Returns
    ----------
    lined: list[str]
        直した式. 例: x[:, 0], y[:, 0] (列でない値があれば, 元の式)
    """
    lined = [f"{piece}[:, 0]" if piece.isidentifier() else f"({piece})[:, 0]"
             for piece in pieces] if all(
        text_view(checker, piece) == LINE for piece in pieces
    ) else pieces

    return lined


def written_views(checker: "Checker", texts: Iterable[str]) -> set[str]:
    """
    書いたままの式で, 表の列をどちらのつもりで使っているかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    texts: Iterable[str]
        書いたままの式

    Returns
    ----------
    views: set[str]
        1 次元の配列のつもりの書き方 (x[:, None], np.stack([x, y], 1)) があれば LINE,
        件数 x 1 の表と分かっている書き方 (x[:, 0]) があれば FIXED
    """
    views = set()
    for node in written_nodes(texts):
        if isinstance(node, ast.Subscript) and value_view(
            checker, node.value
        ) == LINE:
            named = names_table(node)
            marked = any(is_mark(item) for item in chosen_pieces(node))
            views |= {FIXED} if named else {LINE} if marked else set()
        elif isinstance(node, ast.Call):
            name, given, _ = called_parts(node)
            listed = name in ("stack", "array", "asarray") and given and (
                isinstance(given[0], (ast.List, ast.Tuple))
            )
            inner = given[0].elts if listed else (
                given[:1] if name in (*ADDING, "outer") else []
            )
            views |= {LINE} if inner and all(
                value_view(checker, item) == LINE for item in inner
            ) else set()

    return views


def written_nodes(texts: Iterable[str]) -> Iterator[ast.AST]:
    """
    いくつかの式の, 構文木の全ての部分を返す関数

    Parameters
    ----------
    texts: Iterable[str]
        式

    Yields
    ----------
    node: ast.AST
        式の部分 (読めない式は除く)
    """
    for text in texts:
        tree = plain_tree(text)
        if tree is not None:
            yield from ast.walk(tree)
