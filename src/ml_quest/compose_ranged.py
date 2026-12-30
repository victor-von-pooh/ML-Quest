# 役割「式で組み立てる」の, 学習の後に使う値で, データと範囲の座標の両方を使う式. 始
# めの温度の並びから, 棒全体の温度を求めるなど. ML-Found が計算するのは件ごとの値か点
# ごとの値だけなので, 範囲を等間隔に分けた点を 1 件ごとに並べる式に書き換えて, 1 件の
# 値を範囲全体の図にする. データだけから決まる値 (画像の特徴など) は, 点の数だけ計算
# し直さないように, 1 件に 1 回計算してから並べる
import ast
import bisect
import copy
import math
from typing import TYPE_CHECKING, Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_counts import COUNT
from ml_quest.compose_file_axes import file_order
from ml_quest.compose_fit import misfit
from ml_quest.compose_intent import written
from ml_quest.compose_kinds import plain_text
from ml_quest.compose_lines import Form, Reading, form_words
from ml_quest.compose_names import size_text
from ml_quest.compose_pooled import mixes
from ml_quest.compose_range_shapes import (
    CELLS, item_cells, item_form, item_form_message
)
from ml_quest.compose_shapes import OUTSIDE, Shapes, is_rows
from ml_quest.compose_spread_names import SpreadNames
from ml_quest.compose_takes import cut_book, is_wave, taken_title
from ml_quest.formula_syntax import (
    DRAWS, MAX_NODES, FormulaError, formula_names, parse_formula
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 動かす座標の数から, 座標 1 つの点の数
POINTS = {1: 200, 2: 128, 3: 32}

# 並べた値に名前を付けても, 1 つの式に書ける長さを超えるときの文
CROWDED_TEXT = (
    "1 つの関数に並べた値が多く、範囲の全ての点で計算する式に直すと長すぎます。並"
    "べた値を 2 つ以上に分け、「前半 = min(…)」「後半 = min(…)」のように名前を付け"
    "て「式で使うもの」に書き、この行は「min(前半, 後半)」のように名前で書いてくだ"
    "さい。"
)

# 画像のように大きな値を, 点の数だけ並べることになる式の文
SWOLLEN_TEXT = (
    "画像のように縦横に並ぶ大きな値を、範囲の全ての点に 1 つずつ並べて計算すること"
    "になり、値が多すぎます。座標と一緒に計算する前に、モデルに渡すか、mean などで"
    "まとめて、1 件に 1 つの並びにしてください。"
)

# 点ごとに計算できない関数. 微分は, 並べた点の座標をたどれない
UNSPREAD = ("d", "at", *DRAWS)

# 件ごとの行列など, 軸が 2 つ以上ある値を点の数だけ並べるときの, 1 件の値の数の上限.
# 学習の見本は 4 件をまとめて計算するので, メモリは 3 GB ほどになる. 立体では, 3 x 3
# の行列が, 決まった細かさで 22 個まで, 一番細かくして 2 個まで. 件ごとの画像を並べ
# る式は, ほとんどが超える
MOST_SPREAD = 24_000_000

# 並べる値が多すぎるときに勧める, 立体や輪郭の細かさの下限
LEAST_CELLS = 8


class Axis(NamedTuple):
    """
    図の軸にする座標

    Attributes
    ----------
    name: str
        座標の名前
    column: int
        列の番号
    title: str
        画面に出す名前 (列が 2 つ以上の座標なら, 列の番号も付ける)
    low: float
        範囲の下限
    high: float
        範囲の上限
    count: int
        点の数 (範囲の真ん中に置く座標なら 1)
    """

    name: str
    column: int
    title: str
    low: float
    high: float
    count: int


class Ranged(NamedTuple):
    """
    範囲全体の図にした使う値

    Attributes
    ----------
    formula: str
        点を並べる式
    written: str
        書き換える前の式 (使う人が書いたもの)
    axes: list[Axis]
        図の軸 (範囲の真ん中に置く座標も)
    width: int
        1 つの点での値の数
    spots: list[str]
        決めた場所の値だけを計算する行で, 座標の代わりに使う値の名前
    line: str
        その行 (書き方が決まらなければ空)
    rows: dict[str, str]
        式が使う, 並べた値に付けた名前から, その式 (途中の量に足すもの)
    crowded: bool
        名前を付けても, 1 つの式に書ける長さを超えるか
    """

    formula: str
    written: str
    axes: list[Axis]
    width: int
    spots: list[str]
    line: str
    rows: dict[str, str]
    crowded: bool

    @property
    def counts(self) -> list[int]:
        """
        図の軸ごとの点の数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        counts: list[int]
            点の数 (範囲の真ん中に置く座標は除く)
        """
        counts = [axis.count for axis in self.axes if axis.count > 1]

        return counts


class Unspread(Exception):
    # 点を並べる式に書き換えられないこと
    pass


def spread_use(
    checker: "Checker", name: str, item: dict, places: list[str]
) -> tuple[str, str]:
    """
    データと範囲の座標の両方を使う使う値を, 範囲全体の図にする関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値の設定 (formula を, 書き換えた式に替える)
    places: list[str]
        式が使う座標の名前

    Returns
    ----------
    message: str
        書き換えられないときの, 直す所の文 (書き換えたなら空)
    example: str
        直した行 (決まらなければ空)
    """
    takes, form = [*item.get("takes", ())], item_form(checker, item, places)
    message = sized_message(checker, item["formula"], takes)
    if message:
        return message, ""
    places = places if form is None else file_order(places)
    ranged = None if {"rate", "path"} & {*item} else ranged_use(
        checker, item["formula"], places, takes,
        None if form is None else item_cells(item, form) + 1
    )
    if ranged is None:
        return unspread_text(checker, name, item, places, form)
    if ranged.crowded:
        return CROWDED_TEXT, ""
    if form is not None:
        message, example = item_form_message(
            checker, name, item, form, places, ranged.width
        )
        if message:
            return message, example
        item[form.key] = True
    keep_ranged(checker.reading, name, ranged)
    item["formula"] = ranged.formula

    return "", ""


def keep_ranged(reading: Reading, name: str, ranged: Ranged) -> None:
    """
    書き換えた式の図の軸と, 並べた値の式を, 読んだ行に残す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ranged, values, spread に足す)
    name: str
        使う値の名前
    ranged: Ranged
        書き換えた使う値

    Returns
    ----------
    None
    """
    reading.ranged[ranged.formula] = ranged
    reading.values.update(ranged.rows)
    reading.spread.update(dict.fromkeys(ranged.rows, name))


def mixed_places_text(places: list[str]) -> str:
    """
    データと範囲の座標の両方を使い, 範囲全体の図にもできない式の, 直す所の文を返す
    関数

    Parameters
    ----------
    places: list[str]
        式が使う座標の名前

    Returns
    ----------
    text: str
        文
    """
    text = (
        f"データと、範囲から取る座標 ({'、'.join(places)}) の両方は使えません。どち"
        "らか一方だけの式にしてください。"
    )

    return text


def sized_message(checker: "Checker", text: str, takes: list[str]) -> str:
    """
    1 つの点での計算で, 値の大きさが合わないことを伝える関数

    点を並べた後の式では, 自動で付けた名前が文に出るので, 書き換える前に確かめる

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    text: str
        使う値の式
    takes: list[str]
        測った値を渡す名前

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    shapes = taken_shapes(checker, takes)
    tree = parse_formula(text, checker.reading.models, mixed=True)
    rows = shapes.book.rows
    trees = [rows[name] for name in used_names(tree, shapes.book)
             if name in rows]
    message = next(filter(None, (
        misfit(shapes, item, None) for item in (*trees, tree)
    )), "")

    return message


def unspread_text(
    checker: "Checker", name: str, item: Mapping, places: list[str],
    form: Optional[Form]
) -> tuple[str, str]:
    """
    範囲全体の図にできない式の, 直す所の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値の設定 (書き換える前の formula と, 測った値を渡す行なら takes)
    places: list[str]
        式が使う座標の名前
    form: Optional[Form]
        受け取る形 (図のままなら None)

    Returns
    ----------
    message: str
        直す所の文
    example: str
        直した行 (決まらなければ空)
    """
    reading, takes = checker.reading, [*item.get("takes", ())]
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    sizes = taken_shapes(checker, takes).tree(tree)

    # 1 つの点の値が縦横に並ぶ式
    if is_whole_rows(sizes) and point_width(sizes) is None:
        axis = len(sizes) - 1
        message = (
            "範囲全体の図や形にするには、1 つの点の値を、数か 1 つの並びにします。今"
            f"は {size_text(sizes[1:])} の並びです。"
            f"「[{', '.join([':'] * axis)}, 0]」を後に付けて選ぶか、"
            f"「sum(…, dim={axis})」のようにまとめてください。"
        )
        return message, ""

    # 並べる値が多すぎるだけの式. 立体と輪郭は, 粗く分ければ計算できる
    given = (checker, item["formula"], places, takes)
    if {"rate", "path"} & {*item} or ranged_use(*given, most=None) is None:
        return mixed_places_text(places), ""
    if form is None:
        return SWOLLEN_TEXT, ""
    cells = item_cells(item, form)
    tried = range(LEAST_CELLS, min(cells - 1, CELLS[form.key][1]) + 1)
    fitted = bisect.bisect_left(
        tried, True, key=lambda count: ranged_use(*given, count + 1) is None
    )
    if not fitted:
        return SWOLLEN_TEXT, ""
    fewer = tried[fitted - 1]
    message = (
        "1 件ごとの行列などの値を、範囲の全ての点に 1 つずつ並べて計算します。細かさ"
        f"が {cells} だと値が多すぎるので、{fewer} までの数にしてください。"
    )
    noted = form_words({form.key: fewer})
    formula = plain_text(reading, item["formula"].strip())

    return message, f"{name} ({noted}): {formula}"


def point_width(sizes: list) -> Optional[int]:
    """
    1 つの点での値の数を返す関数

    Parameters
    ----------
    sizes: list
        値の大きさ (先頭は件)

    Returns
    ----------
    width: Optional[int]
        数 (1 より大きい軸が 2 つ以上あるか, 大きさが分からない軸があれば None)
    """
    wide = [size for size in sizes[1:] if size != 1]
    width = None if len(wide) > 1 or not all(
        isinstance(size, int) for size in wide
    ) else math.prod(wide)

    return width


def ranged_use(
    checker: "Checker", text: str, places: list[str],
    takes: Iterable[str] = (), count: Optional[int] = None,
    most: Optional[int] = MOST_SPREAD
) -> Optional[Ranged]:
    """
    データと範囲の座標の両方を使う式を, 点を並べる式に書き換える関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        使う値の式
    places: list[str]
        式が使う座標の名前
    takes: Iterable[str] = ()
        測った値を渡す名前 (その値を計算する式の中はたどらない)
    count: Optional[int] = None
        座標 1 つの点の数 (無ければ, 動かす座標の数から決める)
    most: Optional[int] = MOST_SPREAD
        軸が 2 つ以上ある値を点の数だけ並べたときの, 1 件の値の数の上限 (None なら
        いくつでもよい)

    Returns
    ----------
    ranged: Optional[Ranged]
        書き換えた使う値 (書き換えられなければ None). 座標で微分する式, 乱数を引く
        式, 件や点をまとめる式, 繰り返しの中で座標を使う式, グラフのデータ, 1 件の
        値が 1 つの並びでないデータを組にする式は書き換えない
    """
    reading, takes = checker.reading, [*takes]
    shapes = taken_shapes(checker, takes)
    tree = parse_formula(text, reading.models, mixed=True)
    used = used_names(tree, shapes.book)
    axes = axes_of(reading, places, count)
    row = row_text(checker, shapes, takes or [
        name for name in checker.data if name in used
    ])
    if reading.graph or not row or COUNT in used:
        return None
    names = SpreadNames(reading, checker.names)
    opener = Opener(shapes, axes, row, names, most)
    try:
        # 条件を満たす所の図は, 比べる前の値を並べてから比べる
        shown = opener.followed(tree)
        if isinstance(shown, ast.Compare):
            sides = [opener.gridded(side)
                     for side in (shown.left, *shown.comparators)]
            made = ast.Compare(sides[0], shown.ops, sides[1:])
        else:
            made = opener.gridded(tree)
    except Unspread:
        return None
    ranged = Ranged(written(made), plain_text(reading, text.strip()), axes,
                    point_width(shapes.tree(tree) or []) or 1,
                    *spot_line(shapes, tree, places, takes), names.rows,
                    names.is_crowded(made))

    return ranged


def taken_shapes(checker: "Checker", takes: list[str]) -> Shapes:
    """
    測った値を渡す名前を, 計算しない値とみなした大きさの表を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    takes: list[str]
        測った値を渡す名前

    Returns
    ----------
    shapes: Shapes
        名前ごとの大きさ. 渡す名前の大きさは, 計算する式から先に決めておく
    """
    reading, data = checker.reading, checker.data
    shapes = Shapes(reading, data, OUTSIDE)
    if takes:
        shapes = Shapes(reading, data, OUTSIDE,
                        {name: shapes.named(name) for name in takes})
        shapes.book = cut_book(shapes.book, takes)

    return shapes


def spread_places(checker: "Checker", item: Mapping) -> list[str]:
    """
    途中の量に測った値を渡す行で, 範囲全体に並べる座標を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    places: list[str]
        渡す値の計算の外で使い, 一緒には渡さない座標の名前. 範囲全体の図にできない
        式と, 途中の量を渡さない行では空
    """
    reading, takes = checker.reading, [*item["takes"]]
    if {*takes} <= {*reading.places, *checker.data} or not all(
        is_whole_rows(sizes) for sizes in map(
            taken_shapes(checker, takes).named, takes
        )
    ):
        return []
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    used = used_names(tree, taken_shapes(checker, takes).book)
    places = [name for name in reading.places
              if name in used and name not in takes]
    ranged = ranged_use(checker, item["formula"], places, takes) if (
        places and not {"rate", "path"} & {*item}
    ) else None

    return places if ranged is not None else []


def is_whole_rows(sizes: Optional[list]) -> bool:
    """
    先頭に件が並び, ほかの軸の数が決まっている値かを返す関数

    Parameters
    ----------
    sizes: Optional[list]
        値の大きさ (分からなければ None)

    Returns
    ----------
    whole: bool
        1 件の形が決まっていれば True
    """
    whole = bool(sizes) and is_rows(sizes[0]) and all(
        isinstance(size, int) for size in sizes[1:]
    )

    return whole


def ranged_config(reading: Reading, text: str) -> dict:
    """
    範囲全体の図にした式の, 書き換える前の式と図の軸を, ML-Found の config の形にす
    る関数

    ML-Found は, 見本の説明, 推論の結果の文, 図の横軸に使う

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        使う値か, 並べる値の式

    Returns
    ----------
    config: dict
        written (書き換える前の式) と axes (動かす座標ごとの名前, 範囲, 点の数).
        書き換えていない式なら空
    """
    ranged = reading.ranged.get(text)
    config = {} if ranged is None else {
        "written": ranged.written,
        "axes": [{"name": axis.title, "low": axis.low, "high": axis.high,
                  "count": axis.count} for axis in ranged.axes
                 if axis.count > 1]
    }

    return config


def ranged_note(reading: Reading, text: str) -> str:
    """
    範囲全体の図にした使う値の, 形と軸を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        使う値の式 (範囲全体の図にしたもの)

    Returns
    ----------
    note: str
        値の数と, 軸の座標と範囲と, 決めた場所の値だけが要るときの書き方
    """
    ranged = reading.ranged[text]
    counts, moving = ranged.counts, [
        f"{axis.title} が {axis.low:g} から {axis.high:g} まで"
        for axis in ranged.axes if axis.count > 1
    ]
    ways = {1: ["始めから終わりへ"], 2: ["上から下へ", "左から右へ"]}.get(
        len(counts), [f"{index + 1} つ目の軸で" for index in range(len(counts))]
    )
    size = f"{counts[0]} 個" if len(counts) == 1 and ranged.width == 1 else (
        size_text([*([ranged.width] if ranged.width > 1 else []), *counts])
        + " "
    )
    parts = "、".join(f"{way} {part}" for way, part in zip(ways, moving))
    others = [plain(reading, item["formula"])
              for item in reading.uses.values()]
    note = f"新しい件を渡すと、1 件につき {size}の値になります。{parts}動きます。"
    if isinstance(parsed(plain(reading, text)), ast.Compare):
        note += "条件を満たす所が 1、ほかが 0 です。"
    note += "".join(
        f"{axis.title} は、範囲の真ん中の {(axis.low + axis.high) / 2:g} に決め"
        "ます。" for axis in ranged.axes if axis.count == 1
    )
    if ranged.line and (
        plain(reading, ranged.line.split(": ", 1)[1]) not in others
    ):
        note += (
            "決めた場所の値だけが要るときは、「"
            f"{plain_text(reading, ranged.line)}」の行も書いてください。表の "
            f"{'、'.join(ranged.spots)} の列で渡した所の値が、1 行に 1 つずつ出ま"
            "す。"
        )

    return note


def plain(reading: Reading, text: str) -> str:
    """
    同じ式かを比べられるように, 空白などの書き方をそろえる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        式

    Returns
    ----------
    plain: str
        書き方をそろえた式
    """
    plain = written(parse_formula(text, reading.models, mixed=True))

    return plain


def axes_of(
    reading: Reading, places: list[str], count: Optional[int] = None
) -> list[Axis]:
    """
    座標を, 図の軸にするものと, 範囲の真ん中に置くものに分けて並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    places: list[str]
        式が使う座標の名前
    count: Optional[int] = None
        図の軸にする座標 1 つの点の数 (無ければ, 軸の数から決める)

    Returns
    ----------
    axes: list[Axis]
        書いた順の座標 (始めの 3 つまでが図の軸になる)
    """
    axes: list[Axis] = []
    for name in places:
        place = reading.places[name]
        low, high, size = (
            [place["low"], place["high"], place["size"]]
            if isinstance(place, dict) else [*place, 1]
        )
        axes += [
            Axis(name, column, name if size == 1 else f"{name} {column + 1}",
                 low, high, 1) for column in range(size)
        ]
    moving = min(len(axes), max(POINTS))
    count = count or POINTS[moving]
    axes = [axis._replace(count=count) if index < moving else axis
            for index, axis in enumerate(axes)]

    return axes


def row_text(checker: "Checker", shapes: Shapes, names: list[str]) -> str:
    """
    件の数だけ値の並ぶ式を, 学習の後に渡す値から作る関数

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    shapes: Shapes
        名前ごとの大きさ
    names: list[str]
        計算に使うデータか, 測った値を渡す名前

    Returns
    ----------
    row: str
        例: 場所[:, 0] (値の形がどれも分からなければ空)
    """
    sizes = {name: size[1:] for name, size in zip(
        names, map(shapes.named, names)
    ) if size}
    if not sizes:
        return ""
    name = min(sizes, key=lambda key: math.prod(
        size if isinstance(size, int) else 1 for size in sizes[key]
    ))
    rest = "".join(", 0" for _ in sizes[name])
    row = f"{name}[:{rest}]" if rest else name

    # 座標は実数なので, 複素数の値なら実部だけを使う
    if checker.traits.get(name, {}).get("complex") or (
        name not in checker.data
        and is_wave(checker.reading, checker.data, checker.traits, name)
    ):
        row = f"real({row})"

    return row


class Opener:
    # 式の中の座標を並べた点に, データだけから決まる値を点の数だけ並べた値に替える
    # 部分. 先頭の軸は, 件の数 x 点の数になる
    def __init__(self, shapes: Shapes, axes: list[Axis], row: str,
                 names: SpreadNames, most: Optional[int]):
        # 名前ごとの大きさと, 件の数だけ値の並ぶ式と, 並べた値に付ける名前と, 並べ
        # る値の数の上限を保存
        self.shapes = shapes
        self.row = row
        self.names = names
        self.most = math.inf if most is None else most

        # 途中の量の名前から, 点を並べて計算した値の名前
        self.known: dict[str, ast.expr] = {}

        # 座標の名前から軸と, 1 件の点の数を保存
        self.axes = axes
        self.places = {axis.name for axis in axes}
        self.total = math.prod(axis.count for axis in axes)

    def gridded(self, tree: ast.expr) -> ast.expr:
        """
        式の値を, 1 件ごとに, 軸の順に並べた配列にする関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        made: ast.expr
            (件, 値の数, 軸ごとの点の数…) の配列の式. 軸が 1 つで値も 1 つなら
            (件, 点の数)

        Raises
        ----------
        Unspread
            点を並べる式に書き換えられない場合
        """
        sizes = self.shapes.tree(tree)
        text = written(self.opened(tree))
        counts = [axis.count for axis in self.axes if axis.count > 1]
        if not self.moves(tree) and sizes in ([], [1]):
            return tree
        width = point_width(sizes or [])
        if width is None:
            raise Unspread
        if width > 1:
            text = f"transpose(reshape({text}, -1, {self.total}, {width}))"
        lead = [] if width == 1 and len(counts) == 1 else [width]
        shape = ", ".join(map(str, [-1, *lead, *counts]))
        made = parsed(f"reshape({text}, {shape})")

        return made

    def followed(self, tree: ast.expr) -> ast.expr:
        """
        座標から計算する途中の量の名前だけの式を, その途中の量の式に替える関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        tree: ast.expr
            名前だけではない式 (座標とモデルの名前なら同じもの)
        """
        rows = self.shapes.book.rows
        while isinstance(tree, ast.Name) and tree.id in rows and (
            self.moves(tree)
        ):
            tree = rows[tree.id]

        return tree

    def moves(self, tree: ast.AST) -> bool:
        """
        座標を動かすと変わる式かを返す関数

        Parameters
        ----------
        tree: ast.AST
            式の構文木

        Returns
        ----------
        moves: bool
            座標を使うなら True
        """
        moves = bool(self.places & used_names(tree, self.shapes.book))

        return moves

    def opened(self, node: ast.expr) -> ast.expr:
        """
        式を, 件の数 x 点の数の行がある値の式に書き換える関数

        Parameters
        ----------
        node: ast.expr
            式の構文木 (変えない)

        Returns
        ----------
        made: ast.expr
            書き換えた式

        Raises
        ----------
        Unspread
            点ごとに値が決まらない計算の場合
        """
        sizes = self.shapes.tree(node)
        if not self.moves(node) and not isinstance(node, ast.Compare):
            return self.repeated(node, sizes)
        if not sizes or not is_rows(sizes[0]) or (
            any(map(is_rows, sizes[1:])) or mixes(self.shapes, node)
        ):
            raise Unspread
        if isinstance(node, ast.Name):
            made = self.renamed(node.id)
        elif isinstance(node, ast.UnaryOp):
            made = ast.UnaryOp(node.op, self.opened(node.operand))
        elif isinstance(node, ast.BinOp):
            made = ast.BinOp(self.opened(node.left), node.op,
                             self.opened(node.right))
        elif isinstance(node, ast.Compare):
            made = ast.Compare(self.opened(node.left), node.ops,
                               [*map(self.opened, node.comparators)])
        elif isinstance(node, ast.Subscript):
            # 場所から番号を作って表を引く計算は, 選ぶ値が件の軸を持たない
            if formula_names(node.slice):
                raise Unspread
            made = ast.Subscript(self.opened(node.value), node.slice)
        elif isinstance(node, ast.Call) and node.func.id not in UNSPREAD:
            # 画像などを受け取るモデルは, 点の数だけ計算すると時間がかかり過ぎる
            if node.func.id in self.shapes.book.models and any(
                len(self.shapes.tree(item) or []) > 2 for item in node.args
            ):
                raise Unspread
            made = ast.Call(node.func, [
                self.opened(item) for item in node.args
            ], [ast.keyword(item.arg, copy.deepcopy(item.value))
                for item in node.keywords])
        else:
            raise Unspread

        return self.names.fitted(made)

    def renamed(self, name: str) -> ast.expr:
        """
        座標から計算する値の名前を, 点を並べて計算した値の名前に替える関数

        Parameters
        ----------
        name: str
            座標か, 途中の量か, 名前だけで書いたモデルの名前

        Returns
        ----------
        made: ast.expr
            名前 (モデルなら, 並べた値を渡す式)

        Raises
        ----------
        Unspread
            繰り返しで進める値と, 値を 2 つ以上出すモデルの場合
        """
        book = self.shapes.book
        if name in self.known:
            return self.known[name]
        if name in self.places:
            made = self.placed(name)
        elif name in book.rows:
            made = self.names.named(self.opened(book.rows[name]), name)
        elif name in book.models:
            made = self.opened(given_call(self.shapes.reading, name))
        else:
            raise Unspread
        self.known[name] = made

        return made

    def repeated(self, node: ast.expr, sizes: Optional[list]) -> ast.expr:
        """
        座標を使わない値を, 1 件に 1 回計算してから点の数だけ並べる関数

        Parameters
        ----------
        node: ast.expr
            式の構文木
        sizes: Optional[list]
            値の大きさ (分からなければ None)

        Returns
        ----------
        made: ast.expr
            並べた値の名前 (件ごとに変わらない値なら, 元の式)

        Raises
        ----------
        Unspread
            件ごとの値の大きさが決まらないか, 画像のように, 点の数だけ並べると大き
            すぎる場合
        """
        if sizes is None:
            raise Unspread
        if not any(map(is_rows, sizes)):
            return node
        if not is_whole_rows(sizes) or len(sizes) > 2 and (
            self.total * math.prod(sizes[1:]) > self.most
        ):
            raise Unspread
        width = "".join(f", {size}" for size in sizes[1:])
        ones = "".join(", 1" for _ in sizes[1:])
        made = parsed(
            f"reshape(reshape({written(node)}, -1, 1{width}) * "
            f"ones(1, {self.total}{ones}), -1{width})"
        )

        return self.names.named(
            made, node.id if isinstance(node, ast.Name) else ""
        )

    def placed(self, name: str) -> ast.expr:
        """
        座標の名前を, 並べた点の値の名前に替える関数

        Parameters
        ----------
        name: str
            座標の名前

        Returns
        ----------
        made: ast.expr
            名前
        """
        columns = [parsed(self.column(index)) for index, axis
                   in enumerate(self.axes) if axis.name == name]
        if len(columns) == 1:
            return self.names.named(columns[0], name)
        parts = [written(self.names.named(column, f"{name}_{index + 1}"))
                 for index, column in enumerate(columns)]
        made = parsed(f"cat({', '.join(parts)}, dim=1)")

        return self.names.named(made, name)

    def column(self, index: int) -> str:
        """
        軸 1 つの座標を, 全ての件の全ての点に並べた 1 列の式を返す関数

        Parameters
        ----------
        index: int
            軸の番号

        Returns
        ----------
        text: str
            式. 件の数は, 計算に使うデータの行の数に合わせる
        """
        axis = self.axes[index]
        before, after = (
            math.prod(item.count for item in part)
            for part in (self.axes[:index], self.axes[index + 1:])
        )
        line = f"{(axis.low + axis.high) / 2}" if axis.count == 1 else (
            f"reshape(linspace({axis.low}, {axis.high}, {axis.count}), 1, 1, "
            f"{axis.count}, 1)"
        )
        ones = f" * ones(1, {before}, 1, {after})"
        ones = ones if before * after > 1 else ""
        text = (f"reshape(reshape({self.row} * 0, -1, 1, 1, 1) + {line}"
                f"{ones}, -1, 1)")

        return text


def parsed(text: str) -> ast.expr:
    """
    書いた式を構文木にする関数

    Parameters
    ----------
    text: str
        画面の書き方の式

    Returns
    ----------
    tree: ast.expr
        構文木
    """
    tree = ast.parse(text.replace("^", "**"), mode="eval").body

    return tree


def spot_line(
    shapes: Shapes, tree: ast.expr, places: list[str], takes: list[str]
) -> tuple[list[str], str]:
    """
    範囲の全体でなく, 決めた場所の値だけを計算する行を作る関数

    学習の式で, 同じモデルに座標の代わりに渡している値に替える

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        使う値の構文木
    places: list[str]
        式が使う座標の名前
    takes: list[str]
        測った値を渡す名前

    Returns
    ----------
    spots: list[str]
        座標の代わりに使う値の名前
    line: str
        例: 好きな場所の値: u(cat(始め, 場所, 時刻, dim=1)). 行ごとに引いた座標に
        替えるなら, 測った値を渡す書き方も付ける. 替える値が見付からないか, 1 行で
        書くと長すぎれば空
    """
    reading, rows = shapes.reading, shapes.book.rows
    try:
        tree = Unfolder(shapes, places).visit(copy.deepcopy(tree))
    except Unspread:
        return [], ""
    trees = [parse_formula(item["formula"], reading.models, mixed=True)
             for item in reading.terms.values()]
    calls = [call for item in (*trees, *rows.values())
             for call in calls_in(reading, item)]
    bound: dict[str, str] = {}
    for node in calls_in(reading, tree):
        bound = next((found for call in calls if (
            found := matched(node, call, rows, places)
        )), {}) | bound
    if {*bound} != {*places}:
        return [], ""
    tree = Renamed(bound).visit(copy.deepcopy(tree))

    # 行ごとに引いた座標は, 引いた値の代わりに, 知りたい場所を渡す. 1 つでも測った
    # 値を渡す行では, 計算に要る全ての値を渡す
    spots = [*dict.fromkeys(bound.values())]
    drawn = [name for name in spots if name in rows]
    used = used_names(tree, cut_book(shapes.book, drawn))
    given = dict.fromkeys([
        *takes, *(spots if takes else drawn),
        *(name for name in shapes.data if name in used)
    ]) if drawn or takes else {}
    try:
        parse_formula(written(tree), reading.models, mixed=True)
    except FormulaError:
        return [], ""
    line = taken_title("好きな場所の値", {"formula": written(tree)}, given)

    return spots, line


def calls_in(reading: Reading, tree: ast.AST) -> list[ast.Call]:
    """
    式の中で, モデルに値を渡している所を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.AST
        式の構文木

    Returns
    ----------
    calls: list[ast.Call]
        呼び出し (名前だけで書いたモデルは, モデルの行に書いた値を渡す形にする)
    """
    called = {id(node.func) for node in ast.walk(tree)
              if isinstance(node, ast.Call)}
    calls = [
        node if isinstance(node, ast.Call) else given_call(reading, node.id)
        for node in ast.walk(tree) if id(node) not in called and (
            isinstance(node, ast.Call) and node.func.id in reading.models
            or isinstance(node, ast.Name) and node.id in reading.models
        )
    ]

    return calls


def given_call(reading: Reading, name: str) -> ast.Call:
    """
    名前だけで書いたモデルを, モデルの行に書いた値を渡す形にする関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    call: ast.Call
        例: u(始め, x, t)
    """
    inputs = reading.models[name].get("inputs") or []
    call = ast.Call(ast.Name(id=name), [ast.Name(id=item) for item in inputs],
                    [])

    return call


class Unfolder(ast.NodeTransformer):
    # 座標から計算する途中の量と, 名前だけで書いたモデルを, その式に替える部分
    def __init__(self, shapes: Shapes, places: list[str]):
        # 親クラスのコンストラクタを呼び出す
        super(Unfolder, self).__init__()

        # 名前ごとの大きさと, 座標の名前を保存
        self.shapes = shapes
        self.places = {*places}

        # 式に替えた数. 前の行を 2 回使う行が続くと, 式は 1 行ごとに 2 倍に長くなる
        self.count = 0

    def visit(self, node: ast.AST) -> ast.AST:
        """
        式の部分を 1 つ替える関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        made: ast.AST
            替えたもの

        Raises
        ----------
        Unspread
            1 行の式には長すぎる場合
        """
        self.count += 1
        if self.count > MAX_NODES:
            raise Unspread

        return super(Unfolder, self).visit(node)

    def visit_Call(self, node: ast.Call) -> ast.Call:
        """
        関数の名前を残して, 渡す値だけを替える関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        node: ast.Call
            渡す値を替えたもの
        """
        node.args = [self.visit(item) for item in node.args]

        return node

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        座標から計算する値の名前を, その式に替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        made: ast.expr
            式 (座標そのものと, 座標を使わない値なら同じ名前)

        Raises
        ----------
        Unspread
            繰り返しで進める値と, 値を 2 つ以上出すモデルの場合
        """
        book = self.shapes.book
        if node.id in self.places or not self.places & book.reach(node.id):
            made: ast.expr = node
        elif node.id in book.rows:
            made = self.visit(copy.deepcopy(book.rows[node.id]))
        elif node.id in book.models:
            made = self.visit(given_call(self.shapes.reading, node.id))
        else:
            raise Unspread

        return made


class Renamed(ast.NodeTransformer):
    def __init__(self, names: Mapping[str, str]):
        # 親クラスのコンストラクタを呼び出す
        super(Renamed, self).__init__()

        # 元の名前から, 替えた後の名前を保存
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        """
        名前を替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        renamed: ast.Name
            替えた名前 (替えない名前なら同じもの)
        """
        renamed = ast.Name(id=self.names.get(node.id, node.id))

        return renamed


def matched(
    node: ast.AST, other: ast.AST, rows: Mapping[str, ast.expr],
    places: list[str]
) -> Optional[dict[str, str]]:
    """
    2 つの式が, 座標の所だけを名前に替えた同じ式かを調べる関数

    Parameters
    ----------
    node: ast.AST
        座標を使う式
    other: ast.AST
        比べる式
    rows: Mapping[str, ast.expr]
        途中の量の名前から, その式
    places: list[str]
        座標の名前

    Returns
    ----------
    found: Optional[dict[str, str]]
        座標の名前から, 代わりに使っている名前 (同じ式でなければ None)
    """
    if isinstance(node, ast.Name) and isinstance(other, ast.Name):
        if node.id in places:
            return {node.id: other.id}
        if node.id == other.id:
            return {}
    if isinstance(node, ast.Name) and node.id in rows:
        return matched(rows[node.id], other, rows, places)
    if isinstance(other, ast.Name) and other.id in rows:
        return matched(node, rows[other.id], rows, places)
    if type(node) is not type(other):
        return None
    if isinstance(node, (ast.Name, ast.Constant)):
        same = isinstance(node, ast.Constant) and node.value == other.value
        return {} if same else None
    parts, others = (
        [part for part in ast.iter_child_nodes(item)
         if not isinstance(part, ast.expr_context)] for item in (node, other)
    )
    if len(parts) != len(others):
        return None
    found: dict[str, str] = {}
    for part, pair in zip(parts, others):
        same = matched(part, pair, rows, places)
        if same is None or any(found.get(key, value) != value
                               for key, value in same.items()):
            return None
        found.update(same)

    return found
