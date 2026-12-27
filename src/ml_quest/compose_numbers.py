# 役割「式で組み立てる」の数の読み方. 数だけの計算と, 数に付けて書いた単位,
# 桁の区切り, 百分率を見分ける. 読めない部分をメモに移した例は, 値が黙って変
# わるので, 単位だと言い切れるときだけ出す
import ast
import math
import operator
import re
import unicodedata
from typing import Callable, Iterable, Optional

from ml_quest.formula_syntax import (
    CONSTANTS, FUNCTIONS, FormulaError, parse_formula
)

# 名前の書き方
NAME = r"[^\W\d]\w*"

# 渡す値に依らず, 負にならない値を返す関数と, 渡す値の全てが負でなければ負に
# ならない関数
POSITIVE = frozenset((
    "abs", "sqrt", "exp", "norm", "mse", "var", "std", "dist", "relu",
    "softplus", "sigmoid", "softmax", "count"
))
KEEPS_SIGN = frozenset(("mean", "sum", "prod", "max", "min"))

# 数だけの式で使える演算
ARITHMETIC: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}

# 数の後に書く単位. 1 語と, それを割り算, 掛け算, べき乗でつないだもの
UNIT_WORDS = (
    r"(?:[μmcdhkMGTnp]?(?:m|g|s|L|l|A|K|J|N|W|V|F|H|C|T|Hz|Pa|eV|mol|rad|bit|B"
    r"|cal|bar|Ω|Wh)|min|h|dB|ppm|rpm|bps|fps|px|atm|°C|"
    r"円|ドル|ユーロ|人|個|件|回|台|本|枚|冊|匹|店|箱|点|歩|段|歳|秒|分|時間|日|"
    r"週間?|[かヶ]月|年|(?:キロ|センチ|ミリ)?(?:メートル|グラム|リットル)|"
    r"キロ|トン|ワット|ボルト|ニュートン|パスカル)"
)
UNIT_PART = rf"{UNIT_WORDS}(?:\^?[-+]?\d)?"
UNIT = re.compile(rf"{UNIT_PART}(?:\s*[/*・]\s*{UNIT_PART})*")

# 漢字で書いた桁の大きさ
SCALES = {"十": 1e1, "百": 1e2, "千": 1e3, "万": 1e4, "億": 1e8, "兆": 1e12}

# 3 桁ごとの区切りがある数
GROUPED = re.compile(r"(?<![\w,])(?<!\d\.)\d{1,3}(?:,\d{3})+(?!\w|,\d)")


def number_of(text: str) -> Optional[float]:
    """
    数と pi だけの計算の値を返す関数

    Parameters
    ----------
    text: str
        例: 0.1, 1/50, 2*pi

    Returns
    ----------
    number: Optional[float]
        値 (名前や関数を含むか, 読めなければ None)
    """
    try:
        number = arithmetic(parse_formula(text))
    except (FormulaError, ArithmeticError):
        return None
    if number is not None and not math.isfinite(number):
        number = None

    return number


def arithmetic(tree: ast.expr) -> Optional[float]:
    """
    数と pi だけの構文木を計算する関数

    Parameters
    ----------
    tree: ast.expr
        構文木

    Returns
    ----------
    number: Optional[float]
        値 (実数でないものを含めば None)
    """
    number: Optional[float] = None
    if isinstance(tree, ast.Constant) and type(tree.value) in (int, float):
        number = tree.value
    elif isinstance(tree, ast.Name) and tree.id in CONSTANTS:
        number = math.pi
    elif isinstance(tree, ast.UnaryOp):
        inner = arithmetic(tree.operand)
        if inner is not None:
            number = -inner if isinstance(tree.op, ast.USub) else inner
    elif isinstance(tree, ast.BinOp) and type(tree.op) in ARITHMETIC:
        left, right = arithmetic(tree.left), arithmetic(tree.right)
        if left is not None and right is not None:
            # 大きすぎる指数で計算が終わらなくならないように, 小数で計算
            number = ARITHMETIC[type(tree.op)](
                left, float(right) if isinstance(tree.op, ast.Pow) else right
            )
            number = number if isinstance(number, (int, float)) else None

    return number


def is_formula(text: str) -> bool:
    """
    式として読める文かを返す関数

    Parameters
    ----------
    text: str
        文

    Returns
    ----------
    readable: bool
        読めれば True (名前があるかは見ない)
    """
    called = re.findall(rf"({NAME})\s*\(", text)
    try:
        parse_formula(text, [name for name in called
                             if name not in FUNCTIONS], mixed=True)
        readable = True
    except FormulaError:
        readable = False

    return readable


def never_negative(formula: str) -> bool:
    """
    式の値が, 負にならないと言い切れるかを返す関数

    Parameters
    ----------
    formula: str
        式

    Returns
    ----------
    positive: bool
        言い切れれば True (読めない式と, 分からない式は False)
    """
    try:
        tree = parse_formula(formula, mixed=True)
    except FormulaError:
        return False
    positive = is_positive(tree)

    return positive


def is_positive(tree: ast.expr) -> bool:
    """
    構文木の値が, 負にならないと言い切れるかを返す関数

    Parameters
    ----------
    tree: ast.expr
        構文木

    Returns
    ----------
    positive: bool
        言い切れれば True
    """
    if isinstance(tree, ast.Constant):
        positive = tree.value >= 0
    elif isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name):
        name = tree.func.id
        positive = name in POSITIVE or (
            name in KEEPS_SIGN and all(map(is_positive, tree.args))
        )
    elif isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Pow):
        power = arithmetic(tree.right)
        positive = power is not None and power % 2 == 0 or (
            is_positive(tree.left)
        )
    elif isinstance(tree, ast.BinOp) and isinstance(
        tree.op, (ast.Add, ast.Mult, ast.Div)
    ):
        positive = is_positive(tree.left) and is_positive(tree.right)
    else:
        positive = False

    return positive


def tidy(number: float) -> float:
    """
    整数と同じ値の小数を, 整数にする関数 (config に 10.0 でなく 10 と書く)

    Parameters
    ----------
    number: float
        数

    Returns
    ----------
    tidied: float
        整数にできれば整数
    """
    tidied = int(number) if float(number).is_integer() else number

    return tidied


def ungrouped(row: str) -> tuple[str, str, bool]:
    """
    桁の区切りの「,」がある数を探し, 区切りを取った行を作る関数

    「1,000」は, 区切りの「,」のとおりに読むと, 1 と 0 の 2 つの数になる

    Parameters
    ----------
    row: str
        書いた行

    Returns
    ----------
    number: str
        最初に見つけた数 (無ければ空)
    fixed: str
        全ての区切りを取った行
    clear: bool
        2 つ以上の数を並べた「100,200」とは読めないか
    """
    text = unicodedata.normalize("NFKC", row.split("#")[0])
    found = []
    for item in GROUPED.finditer(text):
        opened, inside = innermost(text, item.start())
        # 関数に渡す値 (normal(256,128)) は, 区切りとは読まない
        if opened == "(":
            continue
        # 並べた数の中では, 「,」の後を空けた所と空けない所が混ざるときだけ
        zero = re.search(r",0", item.group()) is not None
        if zero or not opened or re.search(r",\s|\s,|、", inside):
            found.append((item, zero))
    fixed = text
    for item, _ in reversed(found):
        fixed = (fixed[:item.start()] + item.group().replace(",", "")
                 + fixed[item.end():])
    number = found[0][0].group() if found else ""

    return number, fixed, all(zero for _, zero in found)


def innermost(text: str, place: int) -> tuple[str, str]:
    """
    文の中の位置を囲む, 一番内側の括弧を返す関数

    Parameters
    ----------
    text: str
        文
    place: int
        位置

    Returns
    ----------
    opened: str
        開き括弧 (囲む括弧が無ければ空)
    inside: str
        括弧の中 (内側の括弧も含む. 囲む括弧が無ければ文の全体)
    """
    waiting: list[int] = []
    for index, letter in enumerate(text[:place]):
        if letter in "([":
            waiting.append(index)
        elif letter in ")]" and waiting:
            waiting.pop()
    if not waiting:
        return "", text
    start, depth = waiting[-1] + 1, 0
    end = start
    while end < len(text) and (depth or text[end] not in ")]"):
        depth += (text[end] in "([") - (text[end] in ")]")
        end += 1

    return text[start - 1], text[start:end]


def split_measured(body: str) -> tuple[str, str]:
    """
    数だけの計算と, その後に続く語に分ける関数

    Parameters
    ----------
    body: str
        例: 1.2 * 10^-3 m, 5 万円

    Returns
    ----------
    number: str
        読める所までの計算 (数で始まらなければ空)
    rest: str
        残り
    """
    for end in range(len(body) - 1, 0, -1):
        head = body[:end].rstrip()
        if number_of(head) is not None and not (
            body[end - 1].isdigit() and body[end].isdigit()
        ):
            return head, body[end:].strip()

    return "", body


def split_unit(text: str) -> tuple[str, str]:
    """
    最後に書いた単位を分ける関数

    Parameters
    ----------
    text: str
        例: 0..5 秒, 10 kg

    Returns
    ----------
    value: str
        単位の前
    unit: str
        単位 (無ければ空)
    """
    found = re.fullmatch(rf"(.*[\d.])\s*({UNIT.pattern})", text)
    value, unit = found.groups() if found else (text, "")

    return value, unit


def measured_fix(
    body: str, known: Iterable[str]
) -> tuple[str, str, tuple[str, ...]]:
    """
    数の後に語が続く値の, 直す所と直した値を返す関数

    Parameters
    ----------
    body: str
        区切りの後. 例: 5 kg, 5 万, 50%, 2 pi, 1 + 2i
    known: Iterable[str]
        ほかの行に書いた名前 (後の行のものも含む)

    Returns
    ----------
    message: str
        直す所の文 (数で始まらなければ空)
    fixed: str
        直した値 (値が変わらないと言い切れなければ空)
    swapped: tuple[str, ...]
        直した値で, わざと替えた語
    """
    head, rest = split_measured(body)
    if not head:
        return "", "", ()
    number = number_of(head)
    usual = f"{tidy(number)}"
    imaginary = re.sub(r"(?<=\d)\s*[ij](?!\w)", "j", body)
    scaled = re.fullmatch(rf"([十百千万億兆]+)\s*({UNIT.pattern})?", rest)
    ends = re.fullmatch(r"(?:to|から|->|~)\s*(.+?)(?:\s*まで)?", rest)
    called = re.match(NAME, rest)
    timed = f"{head} * {rest.removeprefix('x ')}"
    message, fixed, swapped = (
        f"「{rest}」を読めません。単位などのメモは # の後に書きます。計算なら、"
        "* や + でつないでください。", "", ()
    )
    if imaginary != body and is_formula(imaginary):
        message = "虚数単位は、数の後に j を付けて「2j」のように書きます。"
        fixed, swapped = imaginary, ("i",)
    elif rest == "%":
        message = (f"「%」は書けません。割合なら {tidy(number / 100)}、百分率"
                   f"の値のまま使うなら {usual} と書いてください。")
    elif re.fullmatch(r"度|°|deg(?:rees?)?", rest):
        message = (f"「{rest}」は書けません。角度は、ラジアンで「{usual} * pi /"
                   f" 180」のように書きます。温度などの値なら、{usual} だけを書"
                   "いてください。")
    elif scaled:
        for letter in scaled.group(1):
            number *= SCALES[letter]
        message = (f"「{scaled.group(1)}」は書けません。数字だけで書いてくださ"
                   "い。")
        fixed = f"{tidy(round(number, 6))}" + (
            f"  # {scaled.group(2)}" if scaled.group(2) else ""
        )
        swapped = (head, scaled.group(1), rest)
    elif ends and number_of(ends.group(1)) is not None:
        message = "範囲は「..」でつないでください。"
        fixed, swapped = f"{head}..{ends.group(1)}", ("to", "から", "まで")
    elif UNIT.fullmatch(rest) and not set(re.findall(NAME, rest)) & {*known}:
        message = ("数の後に単位は書けません。単位などのメモは、# の後に書いて"
                   "ください。")
        fixed = f"{head}  # {rest}"
        swapped = tuple(re.findall(r"\w+", rest))
    elif re.fullmatch(r"[-+]?[\d.]+(?:[eE][-+]?\d+)?", head) and (
        rest.startswith(("x ", "(")) or called and called.group() in (
            *known, *CONSTANTS, *FUNCTIONS
        )
    ) and is_formula(timed):
        # 「1/2 k」は, k が分母に入るかを言い切れないので, 数 1 つだけ
        message = "掛け算は、間に * を書きます。"
        fixed, swapped = timed, ("x",)
        if UNIT.fullmatch(rest):
            message = (f"「{rest}」は、ほかの行の名前にも、単位にも読めます。掛"
                       f"け算なら「{timed}」、単位のメモなら「{head}  # {rest}」"
                       "と書いてください。")
            fixed, swapped = "", ()

    return message, fixed, swapped
