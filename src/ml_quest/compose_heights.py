# 役割「式で組み立てる」の, 学習の後に使う値の行で, 高さを並べた配列 (地形や型の面の
# ような縦と横の表, はりの断面のような 1 列の並び) から, 立体か輪郭を受け取る書き
# 方. 配列には高さの向きの軸が無いので, 高さの目盛りを足りない軸に並べて比べる. 計算
# はしないので PyTorch を読まない
import ast
import math
from typing import NamedTuple, Optional

from ml_quest.compose_axes import array_part
from ml_quest.compose_check import Checker
from ml_quest.compose_lines import FLAT, SOLID, Form, Reading, form_of
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.compose_voxels import FIXED, PLACES, WIDE, is_block
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import (
    constant_number, formula_names, parse_formula, relation_of
)

# 高さの範囲が分からない配列で, 例に使う範囲. チャンネルの軸のある配列は, 画像と同じ
# 0 から 1 の値とみなす
GUESSED, PICTURED = (0.0, 10.0), (0.0, 1.0)

# 高さを並べた配列とみなす, 1 つの軸の長さの下限. 点の座標を並べた表 (8 x 2, 8 x 3)
# を除く. WIDE より短い軸のある配列は予定の表のこともあるので, 言い切らない
LEAST = 4

# 目盛りの幅を 1 のままにする, 高さの範囲の広さ. ほかの広さでは, 範囲を分ける数が
# TICKS を超えない, 切りのよい幅にする
KEPT, TICKS = (8, 64), 32

# いつも決まった範囲の値になる関数と, 値の範囲が渡した値から広がらない関数と, 渡した
# 値が大きいほど大きい値になる関数
SPANS = {"sigmoid": (0.0, 1.0), "softmax": (0.0, 1.0), "tanh": (-1.0, 1.0),
         "sin": (-1.0, 1.0), "cos": (-1.0, 1.0), "uniform": (0.0, 1.0)}
SAME = {"reshape", "repeat", "transpose", "flip", "roll", "mean"}
GROWING = {"relu": lambda value: max(value, 0.0), "exp": math.exp}

# exp に渡して, 範囲を計算する値の上限 (大き過ぎる範囲は, 分からないものとする)
MOST_POWER = 20

# 左右を入れ替えた比べ方 (高さと等しい所は, 高さまでを詰めた形にする)
TURNED = {">=": "<=", "<=": ">=", "==": ">="}

Ends = tuple[float, float]


class Height(NamedTuple):
    # 高さを並べた配列の, 画面の書き方, 1 つ分の大きさ, 件が並ぶか, 値の範囲, 比べる
    # 記号 (配列を左に書いたとき), 範囲が分からず, 例の範囲を入れたか
    text: str
    sizes: list
    rowed: bool
    ends: Ends
    relation: str
    guessed: bool = False


class Ticks(NamedTuple):
    # 高さの目盛りの, 下の端, 幅, 数
    low: float
    width: float
    count: int


def place_message(
    checker: Checker, name: str, item: dict, kind: str
) -> tuple[str, str]:
    """
    座標と高さの配列を比べた, 立体か輪郭の式の, 直し方を伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値. 例: 形 (立体): z <= 高さ
    kind: str
        値が何から決まるか

    Returns
    ----------
    message: str
        画面の文 (高さの配列と比べる式でなければ空)
    row: str
        直した行
    """
    form = form_of(item)
    height = None if form is None else compared_height(
        checker, item["formula"], form
    )
    if height is None:
        return "", ""

    # 直した行には座標が残らないので, 座標から決まる値とは扱わない
    words, row = height_words(name, item, height,
                              FIXED if kind == PLACES else kind)
    message = (
        f"{height.text} ({size_text(height.sizes)}) は高さを並べた"
        f"{'表' if form is SOLID else '値'}なので、点ごとに決まる座標とは比べられ"
        f"ません。{words}"
    )

    return message, row


def height_message(
    checker: Checker, name: str, item: dict, kind: str
) -> tuple[str, str]:
    """
    高さの配列だけを書いたか, 数と比べた, 立体か輪郭の式の直し方を伝える文を返す関
    数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値. 例: 形 (立体): 高さ, 形 (立体): 高さ >= 0
    kind: str
        値が何から決まるか

    Returns
    ----------
    message: str
        画面の文 (高さの配列の式でなければ空). 点の座標を並べた表のような, LEAST よ
        り短い軸のある配列は, 高さとみなさない
    row: str
        直した行. 範囲の中の数と比べた縦と横の表は, 平面の形のつもりのこともあり,
        WIDE より短い軸のある配列は, 高さでないこともあるので, 行は文の中に書いて空
        にする
    """
    form = form_of(item)
    tree = parse_formula(item["formula"], checker.reading.models, mixed=True)
    relation, level = relation_of(tree), None
    if relation is not None:
        left, right = tree.left, tree.comparators[0]
        if constant_number(left) is not None:
            left, right, relation = right, left, TURNED[relation]
        tree, level = left, constant_number(right)
        if level is None:
            return "", ""
    height = height_of(checker, tree, form, ">=")
    if height is None or min(height.sizes) < LEAST:
        return "", ""
    low, high = (0.0, math.inf) if height.guessed else height.ends
    parting = level is not None and low < level < high
    if parting and form is FLAT:
        # 縦と横の表の 1 行だけを, 書き間違えて選んだ式のこともある
        return "", ""
    words, row = height_words(name, item, height, kind)
    message = (
        f"{height.text} ({size_text(height.sizes)}) は軸が {form.size - 1} つなの"
        f"で、このままでは{form.mark}にできません。"
    )
    if parting:
        cell = item.get("cell")
        each = cell[1::-1] if isinstance(cell, list) else [cell]
        noted = "" if cell is None else (
            f"、1 マス {' x '.join(map(plain_number, each))}"
        )
        flat = (f"{name} ({FLAT.mark}{noted}): {height.text} {relation} "
                f"{plain_number(level)}")
        message += (
            f"平面の形なら「{flat}」のように書きます。表の値を高さとみなすなら「"
            f"{row}」のように書きます。{words}"
        )
        row = ""
    elif min(height.sizes) < WIDE:
        whole = "表" if form is SOLID else "値"
        message += (
            f"高さを並べた{whole}なら「{row}」のように書きます。{words}ほかの{whole}"
            f"なら、座標が {form.size} つの式か、{form.size} つの軸を持つ配列の式に"
            "してください。"
        )
        row = ""
    else:
        message += words

    return message, row


def height_samples(reading: Reading) -> list[dict]:
    """
    求める縦と横の表を高さとみなして, 立体を受け取る書き方の候補を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    samples: list[dict]
        候補ごとの write (そのまま写せる行) と means (画面の文). 平面の形の候補を
        出す大きさの, 範囲を書いた実数の表だけ. 0 から 1 の表は, 物の有る無しのこと
        が多いので入れない
    """
    samples = []
    for name, item in reading.unknowns.items():
        ends = [item.get(end) for end in ("low", "high")]
        if not all(type(end) in (int, float) for end in ends) or (
            ends == [0, 1] or {*item} & {"integer", "complex", "order"}
        ) or not is_block(item.get("shape"), FIXED, FLAT):
            continue
        height = Height(name, item["shape"], False, (*map(float, ends),), ">=")
        words, row = height_words("形", {SOLID.key: True}, height, FIXED)
        samples.append({"write": row, "means": (
            f"{name} の値を高さとみなした立体です。{SOLID.file}になります。{words}"
        )})

    return samples


def compared_height(
    checker: Checker, formula: str, form: Form
) -> Optional[Height]:
    """
    1 つの座標と, 高さを並べた配列だけを比べる式の, 配列を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    formula: str
        使う値の式. 例: z <= 高さ, 高さ - z >= 0
    form: Form
        受け取る形

    Returns
    ----------
    height: Optional[Height]
        配列 (ほかの形の式なら None). 座標は, 範囲を決めた名前か, 決めていない x,
        y, z
    """
    reading = checker.reading
    tree = parse_formula(formula, reading.models, mixed=True)
    relation = relation_of(tree)
    if relation is None:
        return None
    places = {*reading.places, *(
        {*form.axes.split(", ")} - {*checker.names}
    )}
    left, right = tree.left, tree.comparators[0]
    if constant_number(left) == 0:
        left, right, relation = right, left, TURNED[relation]
    if constant_number(right) == 0 and isinstance(left, ast.BinOp) and (
        isinstance(left.op, ast.Sub)
    ):
        left, right = left.left, left.right
    if isinstance(left, ast.Name) and left.id in places:
        left, right, relation = right, left, TURNED[relation]
    if not isinstance(right, ast.Name) or right.id not in places or (
        {*formula_names(left)} & places
    ):
        return None
    height = height_of(checker, left, form, relation, right.id)

    return height


def height_of(
    checker: Checker, tree: ast.expr, form: Form, relation: str,
    place: str = ""
) -> Optional[Height]:
    """
    式の値が, 高さを並べた配列かを調べる関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    tree: ast.expr
        配列になる式
    form: Form
        受け取る形
    relation: str
        配列を左に書いたときの, 比べる記号
    place: str = ""
        比べた座標の名前 (範囲を決めてあれば, 配列の範囲が分からないときに使う)

    Returns
    ----------
    height: Optional[Height]
        配列 (形の軸の数より 1 つだけ軸の少ない配列でなければ None)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    if array_part(checker, tree, [], form.size)[0] is not None:
        return None
    part, text, sizes = array_part(checker, tree, [], form.size - 1)
    if part is None:
        return None
    count, limits = len(shapes.tree(part)), reading.places.get(place)
    ends = ends_of(reading, shapes.book, part)
    if ends is None and isinstance(limits, list):
        ends = (*map(float, limits),)
    guessed = PICTURED if count > form.size else GUESSED
    height = Height(text, sizes, count >= form.size, ends or guessed,
                    "<=" if relation == "<=" else ">=", ends is None)

    return height


def ends_of(reading: Reading, book: Book, tree: ast.AST) -> Optional[Ends]:
    """
    式の値の範囲を, 求める値と座標に書いた範囲から計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        途中の量の式
    tree: ast.AST
        式

    Returns
    ----------
    ends: Optional[Ends]
        下の端と上の端 (データやモデルの値のように, 分からなければ None)
    """
    number = constant_number(tree)
    if number is not None:
        return float(number), float(number)
    if isinstance(tree, ast.Name):
        return named_ends(reading, book, tree.id)
    if isinstance(tree, ast.Subscript):
        return ends_of(reading, book, tree.value)
    if isinstance(tree, ast.UnaryOp):
        ends = ends_of(reading, book, tree.operand)
        turned = ends is not None and isinstance(tree.op, ast.USub)
        return (-ends[1], -ends[0]) if turned else ends
    if isinstance(tree, ast.BinOp):
        sides = [ends_of(reading, book, side)
                 for side in (tree.left, tree.right)]
        return None if None in sides else joined_ends(tree.op, *sides)
    name = tree.func.id if isinstance(tree, ast.Call) and isinstance(
        tree.func, ast.Name
    ) else None
    if name in SPANS:
        return SPANS[name]
    if name not in {*SAME, *GROWING} or not tree.args:
        return None
    ends = ends_of(reading, book, tree.args[0])
    if ends is None or name in SAME or ends[1] > MOST_POWER and name == "exp":
        return ends if name in SAME else None
    low, high = map(GROWING[name], ends)

    return low, high


def named_ends(reading: Reading, book: Book, name: str) -> Optional[Ends]:
    """
    名前の指す値の範囲を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        途中の量の式
    name: str
        名前

    Returns
    ----------
    ends: Optional[Ends]
        下の端と上の端 (範囲の片側か両側が無い値では None)
    """
    if name in book.rows:
        return ends_of(reading, book, book.rows[name])
    item, limits = reading.unknowns.get(name, {}), reading.places.get(name)
    found = limits if isinstance(limits, list) else [
        item.get(end) for end in ("low", "high")
    ]
    known = all(type(end) in (int, float) for end in found)
    ends = (*map(float, found),) if known else None

    return ends


def joined_ends(sign: ast.operator, left: Ends, right: Ends) -> Optional[Ends]:
    """
    2 つの値を足すか引くか掛けるか割った値の範囲を返す関数

    Parameters
    ----------
    sign: ast.operator
        計算の記号
    left: Ends
        左の値の範囲
    right: Ends
        右の値の範囲

    Returns
    ----------
    ends: Optional[Ends]
        範囲 (0 で割ることのある式と, 2 乗でない累乗などでは None)
    """
    low, high = right
    if isinstance(sign, ast.Add):
        return left[0] + low, left[1] + high
    if isinstance(sign, ast.Sub):
        return left[0] - high, left[1] - low
    if isinstance(sign, ast.Mult):
        found = [one * other for one in left for other in right]
    elif isinstance(sign, ast.Div) and low * high > 0:
        found = [one / other for one in left for other in right]
    elif isinstance(sign, ast.Pow) and low == high == 2:
        found = [one * one for one in left]
        found += [0.0] if left[0] < 0 < left[1] else []
    else:
        return None

    return min(found), max(found)


def ticks_of(ends: Ends, width: Optional[float] = None) -> Ticks:
    """
    高さの範囲から, 目盛りの下の端, 幅, 数を決める関数

    Parameters
    ----------
    ends: Ends
        高さの範囲
    width: Optional[float] = None
        幅 (決めてあれば, その幅にする)

    Returns
    ----------
    ticks: Ticks
        目盛り. 下の端は 0. 負の高さのある範囲と, 高い所だけの範囲では, 一番低い所に
        も厚さが残るように, 範囲の下の端より 1 つ下から始める. 数は, 一番高い所の上
        にも 1 つ残るようにする
    """
    low, high = ends
    grounded = 0 <= low <= high - low
    span = high if grounded else high - low
    if width is None:
        width = 1.0 if KEPT[0] <= span <= KEPT[1] else round_width(span)
    start = 0.0 if grounded else (math.floor(low / width + 1e-9) - 1) * width
    count = math.ceil((high - start) / width - 1e-9) + 1
    ticks = Ticks(start, width, count)

    return ticks


def round_width(span: float) -> float:
    """
    範囲を TICKS 個より多く分けない, 切りのよい幅を返す関数

    Parameters
    ----------
    span: float
        範囲の広さ

    Returns
    ----------
    width: float
        1, 2, 5 のどれかに, 10 を何度か掛けるか割った数 (広さが無ければ 1)
    """
    if span <= 0:
        return 1.0
    least = span / TICKS
    power = 10.0 ** math.floor(math.log10(least))
    width = next(step * power for step in (1, 2, 5, 10)
                 if step * power >= least * (1 - 1e-9))

    return width


def height_words(
    name: str, item: dict, height: Height, kind: str
) -> tuple[str, str]:
    """
    高さを並べた配列から, 立体か輪郭を受け取る行と, その説明を作る関数

    Parameters
    ----------
    name: str
        使う値の名前
    item: dict
        使う値 (surface か outline, 書いてあれば cell)
    height: Height
        配列
    kind: str
        値が何から決まるか. 件ごとに計算し直す値では, 先頭の軸に件を並べる

    Returns
    ----------
    words: str
        行の説明 (画面の文)
    row: str
        そのまま写せる行
    """
    form, cell = form_of(item), item.get("cell", 1)
    each = cell if isinstance(cell, list) else [cell] * (form.size - 1)
    ticks = ticks_of(height.ends, each[-1] if isinstance(cell, list) else None)
    widths = [*map(plain_number, [*each[:form.size - 1], ticks.width])]

    # 1 列のデータから計算する配列は, 1 マスの大きさを書くと, 点ごとの値でなく配列と
    # して読まれる
    noted = "" if {*widths} == {"1"} and not height.rowed else (
        f"、1 マス {' x '.join(widths)}"
    )
    sizes, marks = [*height.sizes, 1], [1, 1, ticks.count]
    if form is FLAT:
        sizes, marks = [1, *height.sizes], [ticks.count, 1]
    if height.rowed or kind != FIXED:
        sizes = [-1 if height.rowed else 1, *sizes]
        marks = [1, *marks]
    row = (
        f"{name} ({form.mark}{noted}): reshape({height.text}, "
        f"{', '.join(map(str, sizes))}) {height.relation} reshape("
        f"{ticks_text(ticks, form)}, {', '.join(map(str, marks))})"
    )
    whole = "表" if form is SOLID else "並び"
    top = plain_number(ticks.low + ticks.width * ticks.count)
    filled = (
        f"高さ {plain_number(ticks.low)} から{whole}の値まで"
        if height.relation == ">=" else f"{whole}の値から高さ {top} まで"
    )
    words = (
        f"高さの目盛りを{' 3 つ目' if form is SOLID else '縦'}の軸に並べて比べる"
        f"と、{filled}が、{'中の詰まった立体' if form is SOLID else '中を塗った形'}"
        "になります。"
    )
    if noted:
        gaps = "表の縦の間隔、横の間隔、" if form is SOLID else "横の間隔と、"
        words += f"「1 マス」の後の数は、順に、{gaps}目盛りの幅です。"
    if height.guessed:
        low, high = map(plain_number, height.ends)
        words += (
            f"高さの範囲が分からないので、{low} から {high} とした例です。範囲が違"
            "えば、目盛りの数と幅を変えてください。"
        )

    return words, row


def ticks_text(ticks: Ticks, form: Form) -> str:
    """
    目盛りの, マスの真ん中の高さを並べる式を返す関数

    ML-Found は, 配列の値を 1 マスの真ん中のものとみなす. マスの端の高さを並べると,
    形が半マスだけ高くなる

    Parameters
    ----------
    ticks: Ticks
        目盛り
    form: Form
        受け取る形. 輪郭は画像と同じ向きに描くので, 上の行から並べる

    Returns
    ----------
    text: str
        例: 0.5 * arange(31) + 0.25
    """
    low, width, count = ticks
    steps = f"arange({count})" if width == 1 else (
        f"{plain_number(width)} * arange({count})"
    )
    first = low + width / 2
    if form is FLAT:
        text = f"{plain_number(low + width * (count - 0.5))} - {steps}"
    else:
        text = (f"{steps} {'+' if first > 0 else '-'} "
                f"{plain_number(abs(first))}")

    return text


def plain_number(number: float) -> str:
    """
    数を, 指数を使わない画面の書き方にする関数

    Parameters
    ----------
    number: float
        数

    Returns
    ----------
    text: str
        例: 0.05
    """
    text = f"{number:.10f}".rstrip("0").rstrip(".")

    return text
