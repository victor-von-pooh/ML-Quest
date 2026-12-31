# 役割「式で組み立てる」の, 直した行の例. 意味が変わらないと言い切れる書き間違
# いだけを直す. つづりの近い別の関数に替えるような例は, 学習が終わってから答え
# の間違いに気付くことになるので作らない
import functools
import keyword
import re
from typing import TYPE_CHECKING, Iterable, Optional

from ml_quest.compose_axis_marks import MARKS, spelled_marks
from ml_quest.compose_columns import (
    is_unclear_axis, lined_part, lined_text
)
from ml_quest.compose_chosen import spelled_chosen
from ml_quest.compose_counts import spelled_alike
from ml_quest.compose_hints import USABLE
from ml_quest.compose_language import labels_fixed
from ml_quest.compose_lines import (
    NAME, Reading, plain_line, split_outside
)
from ml_quest.compose_logic import UNEQUAL, spelled_logic
from ml_quest.compose_masks import spelled_masks
from ml_quest.compose_same_calls import spelled_picks
from ml_quest.compose_tool_types import spelled_types
from ml_quest.compose_widened import spelled_calls
from ml_quest.formula_syntax import (
    CONSTANTS, FUNCTIONS, OPERATOR_WORDS, SPREAD, FormulaError, clean_text,
    formula_names, parse_formula, relation_of
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 使えない書き方の文のうち, 直した例があれば要らない説明 (formula_syntax の unusable)
ONLY_WAY = "数、名前、四則、比べる記号、決まった関数、添字だけで書いてください。"

# 微分をほかの書き方で書いた所 (du/dx, ∂u/∂x, ∂^2u/∂x^2)
FRACTION = re.compile(
    rf"(?:(?<!\w)d|∂)(?:\^(\d))?\s*({NAME})\s*/\s*[d∂]\s*({NAME}?)"
    r"(?:\^(\d))?(?![\w∂^])"
)

# 名前が違うだけで, 同じ計算をする関数
SAME_FUNCTIONS = {"ln": "log", "arctan2": "atan2", "average": "mean",
                  "concat": "cat", "concatenate": "cat", "view": "reshape"}

# np. や torch. を外しても同じ計算になる関数と数
PLAIN_FUNCTIONS = (
    "sin", "cos", "tan", "sinh", "cosh", "tanh", "atan2", "arctan2", "exp",
    "log", "sqrt", "abs", "sign", "floor", "ceil", "mean", "average", "sum",
    "real", "imag", "conj", "angle", "sigmoid", "pi", "cat", "concat",
    "concatenate", "stack", "reshape", "einsum", "arange", "where"
)
PREFIX = re.compile(
    r"(?<!\w)(?:np|numpy|jnp|torch|math)\.(?:"
    r"linalg\.(?=(?:solve|inv|det|norm)(?!\w))|"
    r"(?=(?:" + "|".join(PLAIN_FUNCTIONS) + r")(?!\w)))"
)

# 値か大きさを並べて渡す関数の呼び出し. NumPy や PyTorch では, 並びを [ ] か
# ( ) で囲む
LISTED = re.compile(rf"(?<!\w)(?:{'|'.join(SPREAD)})\s*(?=\()")

# 並びを作る NumPy と PyTorch の関数の呼び出し. 例: np.array([2, 0])
ARRAYED = re.compile(
    r"(?<![\w.])(?:(?:np|numpy|jnp|torch)\.)?"
    r"(?:array|asarray|tensor|as_tensor|Tensor)\s*(?=\(\s*[\[(])"
)

# 値の後に付けて書いた関数. 例: a.reshape(2, 3)
METHOD = re.compile(
    rf"(?<![\w.])({NAME}(?:\[[^\[\]]*\])?)\.({NAME})(?=\()"
)

# NumPy や PyTorch で, 値の次に軸の番号を書ける関数. max と min だけは, 値を 2
# つ並べる書き方と見分けられないので, 値の後に付けて書いたときだけ直す
AXIS_SECOND = ("argmax", "argmin", "argsort", "cumprod", "cumsum",
               "log_softmax", "logsumexp", "mean", "prod", "softmax", "sort",
               "std", "sum", "var")
WITH_AXIS = re.compile(
    r"(?<![\w.])(?:" + "|".join(AXIS_SECOND) + r")(?=\()"
)

# PyTorch では, 軸を渡すと値と番号の組を返し, NumPy では値だけを返す関数. 後ろの
# [0] が, 値の全てか, 1 つ目の行の値かを決められない
PAIRED_CALLS = ("max", "min", "sort")
NUMBERED = re.compile(r"\s*\[\s*-?\d+\s*\]")

# 値の後に付けて書くと, このライブラリの同じ名前の関数と違う計算になることのある
# 関数. std と var は, 個数で割るか, 個数から 1 を引いた数で割るかが NumPy と
# PyTorch で違う. roll は全ての軸を 1 列に並べてからずらし, transpose は全ての軸を逆
# に並べ, trace は前の 2 つの軸を使い, dist は差の長さ 1 つを返す
UNLIKE = ("std", "var", "roll", "transpose", "trace", "dist", "count")

# 軸を書かなければ, 全ての軸を 1 列に並べてから計算する関数
FLATTENED = ("cumsum", "cumprod")

# 並びを渡さない np.stack(A) と np.concatenate(A) は, A の行を 1 つずつ取り出してつ
# なぐ. stack(A) は, A に軸を足す計算
JOINING = re.compile(
    r"(?<!\w)(?:np|numpy|jnp|torch)\.(?:stack|cat|concatenate)(?=\()"
)

# 軸を 1 つずつまとめても, 一度にまとめても, 同じ値になる関数. 例: mean(a,
# dim=(1, 2)) は mean(mean(a, dim=2), dim=1). 分散や標準偏差は同じ値にならない
FOLDING = re.compile(
    r"(?<![\w.])(?:sum|mean|prod|max|min|norm|logsumexp)(?=\()"
)

# 並べて書いた軸の番号と, それを dim= に書いたもの. 例: (1, 2), dim=(1, 2)
AXES = r"[\[(]\s*(-?\d+(?:\s*,\s*-?\d+)+)\s*,?\s*[\])]"
MANY_AXES = re.compile(rf"dim\s*=\s*{AXES}")

# 最後の値の書き方
LAST = re.compile(r"\[\s*(?:end|last|最後|最終|終わり)\s*\]")

# 式の部分 (数, 名前, 空白, 2 文字の記号, そのほかの 1 文字)
PIECE = re.compile(
    rf"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?(?:j(?!\w))?|{NAME}|\s+|\*\*|"
    r"[<>=!]=|.", re.DOTALL
)


def repaired(
    checker: "Checker", text: str, looped: bool = False, mixed: bool = True,
    sure: bool = False
) -> str:
    """
    よくある書き間違いを直した式を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        合わない式
    looped: bool = False
        繰り返しの中で計算する式か
    mixed: bool = True
        条件を 0 か 1 の値として計算に混ぜてよいか
    sure: bool = False
        ほかに読み方の無い書き方だけを直すか. 使わない直し方は, 長さのこともある
        縦線, 書き忘れた別の名前のこともある大文字と小文字の違い, 向きの成分のこ
        ともある u_x, 同じ名前の関数と計算の違う a.std(1), 計算の中身を替える正解
        の渡し方

    Returns
    ----------
    fixed: str
        直した式 (意味が変わらないと言い切れないか, 直す所が残るなら空)
    """
    # 掛け算の記号を省いた式は, 記号を足した後でないと呼び出しを読めないので, 終わり
    # にもう 1 度試す. 条件で選んだ値の mean も, 値の前に書き直した後でないと読めない
    calls, chosen = (functools.partial(step, looped=looped)
                     for step in (spelled_calls, spelled_masked))
    steps = [spelled_axis_marks, spelled_sides, spelled_pointed, spelled_bars,
             spelled_logic, spelled_words, calls, chosen, spelled_lists,
             spelled_axes, spelled_slopes, spelled_places, spelled_products,
             spelled_labels, calls]
    if sure:
        steps = [SURE_STEPS.get(step, step) for step in steps
                 if step not in (spelled_bars, spelled_labels)]
    # 「(a) | (b)」の縦線を絶対値と読まないように, 論理の書き方を先に直す. 絶対値の
    # 縦線を含む式は, それを直した後でないと読めないので, もう 1 度試す
    plain = spelled_picks(checker, spelled_reserved(
        checker, plain_line(text).replace("**", "^")
    ))
    plain = spelled_types(checker, plain)
    fixed = spelled_logic(checker, spelled_alike(
        checker, spelled_masked(checker, plain, looped)
    ))
    # keepdim= に書く True と False と, 軸を足す None は, 名前のつもりの語ではない
    if any(keyword.iskeyword(word) and word not in checker.names
           and word not in ("True", "False", "None")
           for word in re.findall(NAME, fixed)):
        return ""
    for step in steps:
        fixed = step(checker, fixed)
        if fixed and not checker.formula_message(fixed, looped, mixed):
            found = "" if is_unclear_axis(checker, fixed) else fixed
            return found

    return ""


def spelled_masked(
    checker: "Checker", text: str, looped: bool = False
) -> str:
    """
    条件か, 条件の名前で選んだ件の平均や合計を, 条件を掛ける書き方に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: mean(ずれ[印])
    looped: bool = False
        繰り返しの中で計算する式か

    Returns
    ----------
    spelled: str
        直した式 (直す所が無ければ元の式)
    """
    spelled = spelled_chosen(checker, spelled_masks(checker, text), looped)

    return spelled


def spelled_reserved(checker: "Checker", text: str) -> str:
    """
    式では名前に使えない語と同じ名前の列 (from や class) を, 式での名前に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: 杭[from, 0]

    Returns
    ----------
    spelled: str
        直した式. 例: 杭[from_, 0] (その名前の列が無い語と, and や if のように式で
        意味のある語は, 元のまま)
    """
    spelled = text
    for word in dict.fromkeys(re.findall(NAME, text)):
        # 数だけの列には, 元の名前の記録が無い. 予約語の列の名前には, _ を付けてある
        name = checker.renamed.get(word, f"{word}_")
        if keyword.iskeyword(word) and word not in OPERATOR_WORDS and (
            name in checker.data
        ):
            spelled = re.sub(rf"(?<!\w){word}(?!\w)", name, spelled)

    return spelled


def like_written(fixed: str, shown: str) -> str:
    """
    直した式の記号を, 書いた行の記号にそろえる関数

    Parameters
    ----------
    fixed: str
        直した式
    shown: str
        書いた行

    Returns
    ----------
    text: str
        == を =, ** を ^ に戻した式 (書いた行にあれば, そのまま. 違うかを比べる
        記号を直した「1 - (a == b)」の == は, 条件と見分けられるように残す.
        sum(a == b) のような関数の括弧の中の == も, = に戻すと引数の名前と読ま
        れるので残す)
    """
    text = fixed
    for inner, usual in (("==", "="), ("**", "^")):
        plain = text.replace(inner, usual)
        if inner not in shown and clean_text(plain) == clean_text(text) and (
            inner != "==" or not UNEQUAL.search(shown)
        ):
            text = plain

    return text


def sure_line(
    checker: "Checker", spot: tuple[str, str], text: str,
    looped: bool = False, mixed: bool = True
) -> str:
    """
    ほかに読み方の無い式だけを直した行を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    spot: tuple[str, str]
        欄の名前と, 式の名前
    text: str
        合わない式
    looped: bool = False
        繰り返しの中で計算する式か
    mixed: bool = True
        条件を 0 か 1 の値として計算に混ぜてよいか

    Returns
    ----------
    line: str
        直した行 (直し方を言い切れなければ空)
    """
    fixed = repaired(checker, text, looped, mixed, sure=True)
    line = rewritten(checker.reading, *spot, text, fixed) if fixed else ""

    return line


def rewritten(
    reading: Reading, place: str, name: str, text: str, fixed: str
) -> str:
    """
    読んだ行の 1 つの式だけを替えた行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    place: str
        欄の名前
    name: str
        式の名前
    text: str
        今の式
    fixed: str
        替えた式

    Returns
    ----------
    line: str
        式だけを替えた行 (行の中のどこが式かを決められなければ空)
    """
    number, shown = reading.lines[(place, name)]
    alone = sum(spot[0] == place and line[0] == number
                for spot, line in reading.lines.items()) == 1
    if place != "names":
        weight = getattr(reading, place)[name].get("weight", 1)
        line = titled(reading, place, name, f"{weight} * ({fixed})"
                      if weight != 1 else fixed)
    elif text and shown.count(text) == 1:
        line = shown.replace(text, fixed)
    else:
        line = f"{name} = {fixed}" if alone and (
            name in reading.values
        ) else ""

    return line


def titled(
    reading: Reading, place: str, name: str, formula: str, count: int = 1
) -> str:
    """
    式だけを替えた行を, 書いた名前のまま作る関数

    「識別 (C だけ)」や「半径 (大きいほど良い)」の括弧を落とすと, 直した行を
    写したときに, 動かすものや向きが黙って変わる

    Parameters
    ----------
    reading: Reading
        読んだ行
    place: str
        欄の名前 (terms か measures)
    name: str
        式の名前
    formula: str
        替えた式
    count: int = 1
        1 行を分けたときの何行目か (2 行目からは, 名前に番号を付ける)

    Returns
    ----------
    line: str
        直した行 (名前を書いていない行なら, 式だけ)
    """
    title, *rest = split_outside(reading.lines[(place, name)][1], ":：", 1)
    if count > 1:
        title = title.replace(name, f"{name} {count}", 1)
    line = f"{title}: {formula}" if rest else formula

    return line


def short_message(message: str, fixed: str) -> str:
    """
    直した例があるときに, 要らない説明を除く関数

    Parameters
    ----------
    message: str
        直す所の文
    fixed: str
        直した式 (無ければ空)

    Returns
    ----------
    short: str
        使えるものの一覧と, 関数でなく変数だった場合の書き方を除いた文 (直した
        式が無ければ, 元の文)
    """
    short = message
    if fixed:
        short = message.replace(USABLE, "").replace(ONLY_WAY, "")
        if "という関数は使えません。" in short:
            short = short.partition("。")[0] + "。"

    return short


def sure_words(checker: "Checker", text: str) -> str:
    """
    ほかに読み方の無い名前だけを直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式
    """
    spelled = spelled_words(checker, text, sure=True)

    return spelled


def sure_lists(checker: "Checker", text: str) -> str:
    """
    ほかに読み方の無い, 並びと軸の渡し方だけを直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式
    """
    spelled = spelled_lists(checker, text, sure=True)

    return spelled


def sure_slopes(checker: "Checker", text: str) -> str:
    """
    ほかに読み方の無い微分だけを直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式
    """
    spelled = spelled_slopes(checker, text, sure=True)

    return spelled


def spelled_axis_marks(checker: "Checker", text: str) -> str:
    """
    x[:, None] と unsqueeze(x, 1) を stack(x, dim=1) に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式. 表の列には, 1 次元の配列に軸を足す書き方なので, 列の軸を外してから
        足す
    """
    spelled = spelled_marks(text, functools.partial(lined_part, checker))

    return spelled


def split_rows(checker: "Checker", text: str) -> list[str]:
    """
    1 行に 2 つ以上書いた条件を, 1 つずつに分ける関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: 0 <= p <= 1, p >= 0 and q >= 0

    Returns
    ----------
    rows: list[str]
        1 つずつの条件. 例: 0 <= p, p <= 1 (分けた 1 つずつが, それだけで条件
        として読めなければ空)
    """
    rows = []
    for part in re.split(r"\s+and\s+|\s*(?:かつ|&&?|∧)\s*", text):
        pieces = re.split(r"\s*(<=|>=|<|>|≤|≥|≦|≧)\s*", part)
        rows += [" ".join(pieces[index:index + 3])
                 for index in range(0, len(pieces) - 2, 2)] or [part]
    rows = [row.strip() for row in rows]
    if len(rows) < 2 or not all(is_condition(checker, row) for row in rows):
        return []

    return rows


def is_condition(checker: "Checker", text: str) -> bool:
    """
    それだけで, 守る条件として読める式かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    condition: bool
        直す所の無い条件なら True
    """
    if checker.formula_message(text, mixed=False):
        return False
    try:
        tree = parse_formula(text, checker.models)
    except FormulaError:
        return False
    condition = relation_of(tree) is not None

    return condition


def spelled_bars(checker: "Checker", text: str) -> str:
    """
    |x| を abs(x) に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの (使わない)
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式 (|| を含む式は, 長さのつもりのことが多いので直さない)
    """
    pieces = text.split("|")
    even = len(pieces) % 2 == 1 and "||" not in text and all(
        piece.count("(") == piece.count(")") for piece in pieces[1::2]
    )
    spelled = "".join(
        f"abs({piece})" if index % 2 else piece
        for index, piece in enumerate(pieces)
    ) if even else text

    return spelled


def spelled_sides(checker: "Checker", text: str) -> str:
    """
    求める値の行と列の名前で選んだ所を, 番号に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: p[旋盤, 横]

    Returns
    ----------
    spelled: str
        直した式. 例: p[0, 0] (列の名前だけなら p[:, 0])
    """
    spelled = text
    for name, item in checker.reading.unknowns.items():
        # データの 1 件ごとに求める値では, 件の軸が先頭に付く
        sizes, tables = [
            *([None] if item.get("each") else []), *(item.get("shape") or [])
        ], {}
        # 計算をそろえるために足した長さ 1 の軸は, 名前の並ぶ軸ではない
        for key, axes in (("rows", list(range(len(sizes)))),
                          ("columns", list(range(len(sizes)))[::-1])):
            labels = item.get(key)
            if labels:
                axis = next(axis for axis in axes
                            if sizes[axis] == len(labels))
                tables[axis] = label_places(labels)
        found = [] if not tables else list(
            re.finditer(rf"(?<!\w){re.escape(name)}\s*(?=\[)", spelled)
        )
        for place in reversed(found):
            end = closing(spelled, place.end())
            if end is None:
                continue
            pieces = [piece.strip("'\"「」") for piece in split_outside(
                spelled[place.end() + 1:end], ","
            )]
            # 軸を足す印が残ると, 何番目の軸の名前かが変わる
            if any(map(MARKS.fullmatch, pieces)):
                continue
            # 列の名前だけを書いた p[横] は, 全ての行の横
            if len(pieces) == 1 and not any(
                pieces[0] in table for axis, table in tables.items()
                if axis == 0
            ):
                axis = next((axis for axis, table in tables.items()
                             if pieces[0] in table), 0)
                pieces = [":"] * axis + pieces
            chosen = [
                str(tables[axis][piece])
                if piece in tables.get(axis, {}) and piece not in checker.names
                else piece for axis, piece in enumerate(pieces)
            ]
            if chosen != pieces:
                spelled = (f"{spelled[:place.end()]}[{', '.join(chosen)}]"
                           f"{spelled[end + 1:]}")

    return spelled


def pointed_places(checker: "Checker") -> dict[str, tuple[str, int]]:
    """
    順番と選択の番号が指すものの名前から, 番号を引く表を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    places: dict[str, tuple[str, int]]
        名前から, 求める値の名前と番号 (式で使える名前と, 求める値によって番号
        が違う名前は除く)
    """
    found: dict[str, list[tuple[str, int]]] = {}
    for name, item in checker.reading.unknowns.items():
        for label, index in label_places(item.get("names", [])).items():
            found.setdefault(label, []).append((name, index))
    places = {
        label: pairs[0] for label, pairs in found.items()
        if label not in checker.names and (
            len({index for _, index in pairs}) == 1
        )
    }

    return places


def spelled_pointed(checker: "Checker", text: str) -> str:
    """
    順番と選択の番号が指すものの名前を, 番号に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: 道順[0] = 倉庫

    Returns
    ----------
    spelled: str
        直した式. 例: 道順[0] = 0
    """
    places = pointed_places(checker)
    if not places:
        return text

    # 後ろに ( が続く語は, 名前と同じつづりの関数
    words = "|".join(map(re.escape, sorted(places, key=len, reverse=True)))
    numbered = re.sub(
        rf"(?<![\w.])['\"「]?({words})['\"」]?(?!\w|\s*\()",
        lambda found: str(places[found.group(1)][1]), text
    )
    # 「倉庫 = 1」のように数だけになる式は, 何を求めるかが分からない
    spelled = numbered if re.search(NAME, numbered) else text

    return spelled


def label_places(labels: list[str]) -> dict[str, int]:
    """
    行か列の名前から, 0 から数えた番号を引く表を作る関数

    Parameters
    ----------
    labels: list[str]
        名前の並び

    Returns
    ----------
    places: dict[str, int]
        名前から番号. 「横 (m)」のように単位を添えた名前は, 単位を除いた名前
        でも引ける (同じ名前になるものは除く)
    """
    bare = [re.sub(r"\s*\([^()]*\)$", "", label) for label in labels]
    places = {
        **{label: index for index, label in enumerate(bare)
           if bare.count(label) == 1},
        **{label: index for index, label in enumerate(labels)}
    }

    return places


def spelled_words(
    checker: "Checker", text: str, sure: bool = False
) -> str:
    """
    大文字と小文字だけが違う名前, 元のフォルダか列の名前, np. などの付いた関
    数, 名前だけが違う同じ計算の関数を直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式
    sure: bool = False
        大文字と小文字だけが違う名前を, 関数のほかは直さないか. 並びを渡さない
        np.stack(A) も直さない

    Returns
    ----------
    spelled: str
        直した式
    """
    alone = [found for found in JOINING.finditer(text) if unwrapped(
        split_outside(text[found.end() + 1:closing(text, found.end())], ",")[0]
    ) is None]
    if sure and alone:
        return text
    spelled = LAST.sub("[-1]", PREFIX.sub("", text))
    spelled = re.sub(r"(?<!\w)axis\s*=", "dim=", spelled)
    spelled = re.sub(r"(?<!\w)keepdims\s*=", "keepdim=", spelled)
    for word in dict.fromkeys(re.findall(NAME, spelled)):
        called = re.search(rf"(?<!\w){re.escape(word)}\s*\(", spelled)
        usable = [*FUNCTIONS, *checker.models] if called else checker.names
        if word in usable or word in CONSTANTS:
            continue
        # 1 文字の D と d や, 2 文字の名前は, 別の物のことが多い
        renamed = None if called else checker.renamed.get(word)
        same = [renamed] if renamed else [] if sure and not called else [
            name for name in dict.fromkeys(usable)
            if name.lower() == word.lower()
            and len(name) > (1 if called else 2)
        ]
        right = SAME_FUNCTIONS.get(word) if called and not same else (
            same[0] if len(same) == 1 else None
        )
        if right is not None:
            spelled = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", right,
                             spelled)

    return spelled


def spelled_lists(
    checker: "Checker", text: str, sure: bool = False
) -> str:
    """
    cat([a, b], 1) と reshape(a, (2, 3)) の並びを囲む括弧と, np.array([a, b]) の
    [ ] の外を外し, a.sum(1) と sum(a, 1) を sum(a, dim=1) に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式
    sure: bool = False
        a.std(1) のように, 道具の計算が同じ名前の関数と違うものを, 直さないか

    Returns
    ----------
    spelled: str
        直した式
    """
    # 後ろの呼び出しから順に直すと, 前の始まりの位置がずれない
    spelled = text
    for found in reversed(list(METHOD.finditer(spelled))):
        value, name = found.groups()
        end = closing(spelled, found.end())
        if name not in FUNCTIONS or end is None or (
            value.split("[")[0] not in checker.names
        ) or sure and name in UNLIKE:
            continue
        rest = split_outside(spelled[found.end() + 1:end], ",")
        if is_unclear_pair(name, spelled[end + 1:]) and (
            any(rest) or name == "sort"
        ) or sure and name in FLATTENED and not any(rest):
            continue
        if name in (*AXIS_SECOND, "max", "min"):
            rest = [axis_named(rest[0]), *rest[1:]]

        # where だけは, 値の前に条件を書く
        pieces = [rest[0], value, *rest[1:]] if name == "where" else [
            value, *rest
        ]
        spelled = (f"{spelled[:found.start()]}{name}("
                   f"{', '.join(filter(None, pieces))}){spelled[end + 1:]}")
    for found in reversed(list(WITH_AXIS.finditer(spelled))):
        end = closing(spelled, found.end())
        if end is None:
            continue
        value, *rest = split_outside(spelled[found.end() + 1:end], ",")
        if rest and is_unclear_pair(found.group(), spelled[end + 1:]):
            continue
        pieces = [value, *map(axis_named, rest[:1]), *rest[1:]]
        spelled = (f"{spelled[:found.end()]}({', '.join(pieces)})"
                   f"{spelled[end + 1:]}")

    for found in reversed(list(ARRAYED.finditer(spelled))):
        end = closing(spelled, found.end())
        if end is None:
            continue
        listed, *rest = split_outside(spelled[found.end() + 1:end], ",")
        inner = unwrapped(listed)

        # (a + b) の括弧は, 並びでなく計算の順. 値の型 (dtype=float など) は, 計
        # 算するときに決まる
        if inner is not None and all("=" in item for item in rest) and (
            listed.startswith("[") or len(split_outside(inner, ",")) > 1
        ):
            listed = ", ".join(lined_text(checker, split_outside(inner, ",")))
            spelled = f"{spelled[:found.start()]}[{listed}]{spelled[end + 1:]}"
    for found in reversed(list(LISTED.finditer(spelled))):
        start, end = found.end(), closing(spelled, found.end())
        if end is None:
            continue
        pieces = split_outside(spelled[start + 1:end], ",")
        name = found.group().strip()
        place = SPREAD[name]
        inner = unwrapped(pieces[place]) if len(pieces) > place else None

        # 並びの次に書いた数は, つなぐ値でなく軸の番号. cat([0, 0], x) のよう
        # に, 並べた値と別の値をつなぐ式は, そのまま読める
        rest = pieces[place + 1:]
        if name in ("cat", "stack"):
            rest[:1] = map(axis_named, rest[:1])
        if inner is None or len(split_outside(inner, ",")) < 2 or any(
            "=" not in item for item in filter(None, rest)
        ):
            continue
        if name == "stack":
            inner = ", ".join(lined_text(checker, split_outside(inner, ",")))
        inside = filter(None, [*pieces[:place], inner, *rest])
        spelled = f"{spelled[:start]}({', '.join(inside)}){spelled[end + 1:]}"

    return spelled


def is_unclear_pair(name: str, after: str) -> bool:
    """
    軸を渡した関数の後ろの番号が, 値と番号の組から選ぶ番号のこともあるかを返す関数

    Parameters
    ----------
    name: str
        関数の名前
    after: str
        呼び出しの後ろの文字. 例: [0] + 1

    Returns
    ----------
    unclear: bool
        a.max(1)[0] のように, PyTorch では値の全て, NumPy では 1 つ目の行の値にな
        るなら True
    """
    unclear = name in PAIRED_CALLS and NUMBERED.match(after) is not None

    return unclear


def unwrapped(piece: str) -> Optional[str]:
    """
    [ ] か ( ) で囲んだ並びの, 中の文字を返す関数

    Parameters
    ----------
    piece: str
        引数の 1 つ

    Returns
    ----------
    inner: Optional[str]
        例: [a, b] なら a, b (全体を 1 組の括弧で囲んだものでなければ None)
    """
    wrapped = piece[:1] in ("[", "(") and closing(piece, 0) == len(piece) - 1
    inner = piece[1:-1].strip() if wrapped else None

    return inner


def axis_named(piece: str) -> str:
    """
    軸の番号だけを書いた引数を, dim= の書き方に直す関数

    Parameters
    ----------
    piece: str
        引数の 1 つ

    Returns
    ----------
    named: str
        例: dim=1, dim=(1, 2) (番号だけでなければ, そのまま)
    """
    named = f"dim={piece}" if re.fullmatch(rf"-?\d+|{AXES}", piece) else piece

    return named


def spelled_axes(checker: "Checker", text: str) -> str:
    """
    mean(a, dim=(1, 2)) のように, いくつもの軸をまとめる式を, 1 つずつまとめる
    式に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式. 例: mean(mean(a, dim=2), dim=1)
    """
    spelled = text
    for found in reversed(list(FOLDING.finditer(spelled))):
        end = closing(spelled, found.end())
        if end is None:
            continue
        value, *rest = split_outside(spelled[found.end() + 1:end], ",")
        many = [MANY_AXES.fullmatch(item) for item in rest]
        axes = [int(axis) for item in many if item
                for axis in item.group(1).split(",")]

        # 前からの番号と後ろからの番号が混ざると, 同じ軸かを決められない
        if not axes or len({axis < 0 for axis in axes}) > 1 or (
            len(set(axes)) < len(axes)
        ):
            continue

        # まとめた軸は無くなるので, 残りの軸の番号が変わらない順にまとめる. 前か
        # らの番号なら後ろの軸から, 後ろからの番号なら前の軸から
        others = [item for item, axis in zip(rest, many) if not axis]
        for axis in sorted(axes, reverse=axes[0] >= 0):
            value = (f"{found.group()}("
                     f"{', '.join([value, f'dim={axis}', *others])})")
        spelled = f"{spelled[:found.start()]}{value}{spelled[end + 1:]}"

    return spelled


def spelled_slopes(
    checker: "Checker", text: str, sure: bool = False
) -> str:
    """
    u_xx, du/dx, u'' の形の微分を, d(u, x, x) に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式
    sure: bool = False
        u_x の形を, 1 つの数を出すモデルのほかは直さないか (速さの v_x は, 向きの
        成分のこともある)

    Returns
    ----------
    spelled: str
        直した式
    """
    spelled = text
    for found in list(FRACTION.finditer(text)):
        count, name, place, times = found.groups()
        defined = any(f"d{item}" in checker.names for item in (name, place))
        if count == times and not defined and moves_with(
            checker, name, place
        ):
            order = ", ".join([place] * int(count or 1))
            spelled = spelled.replace(found.group(), f" d({name}, {order})")
    for name, marks in set(re.findall(rf"({NAME})(['′]+)", spelled)):
        inputs = model_inputs(checker, name)
        if len(inputs) == 1 and inputs[0] in checker.reading.places:
            order = ", ".join(inputs * len(marks))
            spelled = re.sub(rf"(?<!\w){re.escape(name)}{marks}(?!['′])",
                             f"d({name}, {order})", spelled)
    for word in set(re.findall(NAME, spelled)):
        head, line, tail = word.rpartition("_")
        order = split_places(tail, checker.moving) if line else []
        if word not in checker.names and order and all(
            moves_with(checker, head, place) for place in order
        ) and not (sure and not gives_one(checker, head)):
            spelled = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)",
                             f"d({head}, {', '.join(order)})", spelled)
    spelled = re.sub(r"(?<=[(\s])\s+", "", spelled).strip()

    return spelled


def gives_one(checker: "Checker", name: str) -> bool:
    """
    1 件に 1 つの数だけを出すモデルかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        名前

    Returns
    ----------
    single: bool
        1 つの数だけを出すモデルなら True (ほかの名前は False)
    """
    outputs = checker.reading.networks.get(name, {}).get("outputs", {})
    single = [port.get("shape") for port in outputs.values()] == [[1]]

    return single


def moves_with(checker: "Checker", name: str, place: str) -> bool:
    """
    名前の値が, 座標か求める値によって変わるかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        微分される名前
    place: str
        微分する名前

    Returns
    ----------
    moves: bool
        place を受け取るモデルか, place を使って計算した量なら True (拡散の
        x_t のように, 番号のつもりで付けた名前を微分にしない)
    """
    moves = (name != place and place in checker.moving
             and place in used_names(checker, name))

    return moves


def used_names(checker: "Checker", name: str) -> set[str]:
    """
    名前の値を計算するのに使う, 全ての名前を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        モデルか, 途中の量の名前

    Returns
    ----------
    seen: set[str]
        途中の量とモデルをたどって見つけた名前 (初めの名前を含む)
    """
    seen: set[str] = set()
    names = [name]
    while names:
        item = names.pop()
        if item in seen:
            continue
        seen.add(item)
        names += model_inputs(checker, item)
        text = checker.reading.values.get(item)
        if text is not None:
            try:
                names += formula_names(parse_formula(
                    text, checker.models, mixed=True
                ))
            except FormulaError:
                continue

    return seen


def model_inputs(checker: "Checker", name: str) -> list[str]:
    """
    モデルか, モデルが出すものの, 受け取るものの名前を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        名前

    Returns
    ----------
    inputs: list[str]
        行に名前で書いた, 受け取るもの (モデルでなければ空)
    """
    reading = checker.reading
    owner = reading.outputs.get(name, name)
    inputs = list(reading.models.get(owner, {}).get("inputs") or [])

    return inputs


def split_places(text: str, places: Iterable[str]) -> list[str]:
    """
    u_xt の xt のように続けて書いた座標を, 名前に分ける関数

    Parameters
    ----------
    text: str
        続けて書いた座標
    places: Iterable[str]
        座標の名前

    Returns
    ----------
    order: list[str]
        座標の名前 (分けられなければ空)
    """
    longest = sorted(places, key=len, reverse=True)
    order: list[str] = []
    while text:
        name = next((item for item in longest if text.startswith(item)), None)
        if name is None:
            return []
        order.append(name)
        text = text[len(name):]

    return order


def spelled_places(checker: "Checker", text: str) -> str:
    """
    d(u, x)(0, t) と u(x, t=0) のように書いた, 決めた場所での値を直す関数.
    途中の量 v の v(0, t) は at(v, x=0) に直す

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式. 例: at(d(u, x), x=0), u(x, 0)
    """
    spelled, start = text, 0
    while True:
        found = re.compile(rf"(?<!\w)({NAME})\s*\(").search(spelled, start)
        if found is None:
            return spelled
        start = found.end()
        end = closing(spelled, start - 1)
        if end is None:
            return spelled
        name, given = found.group(1), split_outside(spelled[start:end], ",")
        after = re.match(r"\s*\(", spelled[end + 1:])
        right: Optional[str] = None
        if name == "d" and after:
            last = closing(spelled, end + after.end())
            if last is not None:
                right = value_at(
                    checker, spelled[found.start():end + 1], given,
                    split_outside(spelled[end + 1 + after.end():last], ",")
                )
                end = last
        elif name in checker.reading.models:
            right = named_call(checker, name, given)
        elif name in checker.reading.values:
            right = None if (
                # v(x + 1) は, 掛け算の * を忘れた式とも読める
                len(given) == 1
                and not re.fullmatch(rf"(?:{NAME}\s*=)?\s*-?[\d.]+", given[0])
            ) else pinned_value(checker, name, name, given)
        if right is not None:
            spelled = spelled[:found.start()] + right + spelled[end + 1:]


def closing(text: str, start: int) -> Optional[int]:
    """
    開いた括弧に当たる, 閉じる括弧の場所を返す関数

    Parameters
    ----------
    text: str
        式
    start: int
        開いた括弧の場所

    Returns
    ----------
    place: Optional[int]
        閉じる括弧の場所 (閉じていなければ None)
    """
    depth = 0
    for index in range(start, len(text)):
        depth += (text[index] in "([") - (text[index] in ")]")
        if depth == 0:
            return index

    return None


def value_at(
    checker: "Checker", slope: str, given: list[str], places: list[str]
) -> Optional[str]:
    """
    d(u, x)(0, t) の形を, at で場所を決めた微分に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    slope: str
        微分. 例: d(u, x)
    given: list[str]
        微分の括弧の中. 例: u, x
    places: list[str]
        後の括弧の中. 例: 0, t

    Returns
    ----------
    fixed: Optional[str]
        直した式 (後の括弧の値が, モデルの受け取るものと 1 つずつ対応しなけれ
        ば None)
    """
    if given[0] in checker.reading.values:
        return pinned_value(checker, given[0], slope, places)
    inputs = model_inputs(checker, given[0])
    if not inputs or len(inputs) != len(places) or not all(places):
        return None
    moved = [f"{name}={place}" for name, place in zip(inputs, places)
             if name != place]
    fixed = f"at({slope}, {', '.join(moved)})" if moved else slope

    return fixed


def named_call(
    checker: "Checker", name: str, given: list[str]
) -> Optional[str]:
    """
    u(x, t=0) の形の呼び方を, 渡す値を順に並べた形に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        モデルの名前
    given: list[str]
        括弧の中. 例: x, t=0

    Returns
    ----------
    fixed: Optional[str]
        直した式. 例: u(x, 0) (名前を付けていないか, 受け取るものと合わなけれ
        ば None)
    """
    inputs = model_inputs(checker, name)
    pairs = [re.fullmatch(rf"({NAME})\s*=(?!=)\s*(.+)", item)
             for item in given]
    plain = [item for item, pair in zip(given, pairs) if pair is None]
    named = {pair.group(1): pair.group(2) for pair in pairs if pair}
    rest = inputs[len(plain):]
    if not named or not set(named) <= set(rest) or (
        plain and set(named) != set(rest)
    ):
        return None
    values = [*plain, *(named.get(item, item) for item in rest)]
    fixed = f"{name}({', '.join(values)})"

    return fixed


def pinned_value(
    checker: "Checker", name: str, value: str, given: list[str]
) -> Optional[str]:
    """
    途中の量を v(0, t) の形で書いた所を, at で場所を決めた値に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        途中の量の名前
    value: str
        場所を決める値. 例: v, d(v, x)
    given: list[str]
        括弧の中. 例: 0, t

    Returns
    ----------
    fixed: Optional[str]
        直した式. 例: at(v, x=0) (どの値がどの座標のものかを決められなければ
        None)
    """
    places = [place for place in checker.reading.places
              if moves_with(checker, name, place)]
    pairs = [re.fullmatch(rf"({NAME})\s*=(?!=)\s*(.+)", item)
             for item in given]
    named = {pair.group(1): pair.group(2) for pair in pairs if pair}
    plain = [item for item, pair in zip(given, pairs) if pair is None]
    used = used_names(checker, name)
    orders = {tuple(model_inputs(checker, model)) for model in checker.models
              if model in used}
    order = next(iter(orders)) if len(orders) == 1 else ()
    if not named and len(order) == len(given) and {*order} <= {*places}:
        # 使っているモデルが受け取る順に並べて書いたもの
        pinned = dict(zip(order, given))
    else:
        # 順が分からなくても, 残りの座標と値が 1 つずつなら決まる
        rest = [place for place in places if place not in (*named, *plain)]
        values = [item for item in plain if item not in places]
        if not {*named} <= {*places} or len(rest) > 1 or (
            len(rest) != len(values)
        ):
            return None
        pinned = {**named, **dict(zip(rest, values))}
    moved = {place: item for place, item in pinned.items() if item != place}

    # 座標を入れ替えて書いた v(t, x) は, どちらのつもりか分からない
    if any(item in places for item in moved.values()):
        return None
    written = ", ".join(f"{place}={moved[place]}" for place in places
                        if place in moved)
    fixed = f"at({value}, {written})" if moved else value

    return fixed


def spelled_products(checker: "Checker", text: str) -> str:
    """
    書き忘れた掛け算の * を足す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: sin(2 pi x)

    Returns
    ----------
    spelled: str
        直した式. 例: sin(2*pi*x) (1/2x のように, どこまで掛けるかが二通りに読
        める式は空)
    """
    pieces = PIECE.findall(text)
    spelled: list[str] = []
    for index, piece in enumerate(pieces):
        before = next((item for item in reversed(spelled)
                       if not item.isspace()), "")
        near = bool(spelled) and not spelled[-1].isspace()
        if not piece.isspace() and is_product(
            checker, spelled, before, piece, near
        ):
            if is_unclear(spelled, near):
                return ""
            while spelled[-1].isspace():
                spelled.pop()
            spelled.append("*")
        spelled.append(piece)
    text = "".join(spelled)

    return text


def spelled_labels(checker: "Checker", text: str) -> str:
    """
    ce(policy(qa, qa_mask), qa) のような, 正解の渡し間違いを直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    spelled: str
        直した式 (文の行が無いか, 読めない式なら, そのまま)
    """
    if not checker.reading.sequences:
        return text
    try:
        tree = parse_formula(text, checker.models, mixed=True)
    except FormulaError:
        return text
    spelled = labels_fixed(checker.reading, tree)

    return spelled


def is_product(
    checker: "Checker", pieces: list[str], before: str, after: str,
    near: bool
) -> bool:
    """
    並んだ 2 つの間に, 掛け算の * を書き忘れているかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    pieces: list[str]
        後の部分より前の, 式の部分
    before: str
        前の部分. 例: 2, x, )
    after: str
        後の部分. 例: x, (
    near: bool
        間に空白が無いか

    Returns
    ----------
    missing: bool
        書き忘れと言い切れれば True (関数やモデルの名前の後と, 呼び出しの後
        の括弧は, 場所や番号を渡すつもりのことがあるので False)
    """
    word, opened = re.fullmatch(NAME, after), after == "("
    if not (word or opened) or not before:
        return False
    if re.match(r"[\d.]", before) and before != ".":
        missing = True
    elif before == ")":
        missing = bool(word) or not is_call(pieces)
    elif before == "]":
        missing = bool(word)
    elif re.fullmatch(NAME, before):
        single = before in CONSTANTS or isinstance(
            checker.reading.constants.get(before), (int, float)
        )
        usable = before in checker.names or before in CONSTANTS
        missing = usable and before not in FUNCTIONS and (
            bool(word) or single
        )
    else:
        missing = False

    return missing


def is_call(pieces: list[str]) -> bool:
    """
    最後の閉じる括弧が, 関数かモデルの呼び出しの括弧かを返す関数

    Parameters
    ----------
    pieces: list[str]
        閉じる括弧までの, 式の部分

    Returns
    ----------
    called: bool
        開く括弧の前に, 名前か括弧があれば True
    """
    start = group_start([item for item in pieces if not item.isspace()])
    called = start is not None and start[1]

    return called


def group_start(pieces: list[str]) -> Optional[tuple[int, bool]]:
    """
    最後の値が始まる場所を返す関数

    Parameters
    ----------
    pieces: list[str]
        式の部分 (空白を除いたもの)

    Returns
    ----------
    start: Optional[tuple[int, bool]]
        始まる場所と, 呼び出しか添字か (括弧の数が合わなければ None)
    """
    index, called = len(pieces) - 1, False
    while index >= 0 and pieces[index] in (")", "]"):
        depth = 0
        while index >= 0:
            depth += (pieces[index] in (")", "]")) - (
                pieces[index] in ("(", "[")
            )
            if depth == 0:
                break
            index -= 1
        if index < 0:
            return None
        before = pieces[index - 1] if index else ""
        if not re.fullmatch(NAME, before) and before not in (")", "]"):
            break
        called = True
        index -= 1
    start = (index, called)

    return start


def is_unclear(pieces: list[str], near: bool) -> bool:
    """
    足した * が, 前の割り算やべき乗のどこまで掛かるかが二通りに読めるかを返す
    関数

    Parameters
    ----------
    pieces: list[str]
        * を足す所までの, 式の部分
    near: bool
        間に空白が無いか

    Returns
    ----------
    unclear: bool
        1/2x (2x で割るか, 半分の x か) や 2^2x のように, 言い切れなければ
        True
    """
    plain = [item for item in pieces if not item.isspace()]
    start = group_start(plain)
    if start is None:
        return True
    index = start[0]
    powered = False
    while index > 0:
        before = plain[index - 1]
        signed = before in ("-", "+") and index > 1 and (
            plain[index - 2] in ("^", "**", "/", "*", "@", "%")
        )
        if signed:
            index -= 1
            before = plain[index - 1]
        if before in ("/", "@", "%"):
            return True
        if before not in ("^", "**"):
            break
        # x^2 y は x^2 に y を掛けるとしか読めないが, 2^2x は二通りに読める
        if near and not powered and re.match(r"[\d.]", plain[-1]):
            return True
        powered = True
        start = group_start(plain[:index - 1])
        if start is None:
            return True
        index = start[0]

    return False


# ほかに読み方の無い書き方だけを直すときに, 代わりに使う手順
SURE_STEPS = {spelled_words: sure_words, spelled_lists: sure_lists,
              spelled_slopes: sure_slopes}
