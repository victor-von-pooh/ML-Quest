# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, データと範囲の座標の両方を使
# う式 (寸法と点の座標から, 点が部品の中かを答えるモデルなど) から, 1 件ごとの立体か
# 輪郭を受け取る行. 書き方を確かめ, 座標 1 つを分ける数を決め, 受け取るものを伝える.
# 計算はしないので PyTorch を読まない
from collections import Counter
from typing import TYPE_CHECKING, Mapping, Optional

from ml_quest.compose_file_axes import order_note
from ml_quest.compose_kinds import plain_text
from ml_quest.compose_lines import (
    FLAT, FORMED, SOLID, Form, Reading, form_words
)
from ml_quest.compose_repair import titled
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.compose_solids import (
    TIME_NAME, cell_message, count_message, wide_message, written_form
)
from ml_quest.compose_voxels import MIDDLE
from ml_quest.formula_syntax import parse_formula, relation_of

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker
    from ml_quest.compose_ranged import Ranged

# 座標 1 つを分ける数の, 決まった値と上限. 範囲の全ての点を 1 件ごとに計算するので,
# 範囲だけから決まる形より少なくする
CELLS = {SOLID.key: (48, 96), FLAT.key: (256, 512)}


def item_form(
    checker: "Checker", item: Mapping, places: list[str]
) -> Optional[Form]:
    """
    データと範囲の座標の両方を使う式を, 1 件ごとの立体か輪郭として受け取るかを返す
    関数

    印を書いていない式は, 範囲だけから決まる式と同じ決まりで形にする. 測った値を渡
    す行と, 1 つの点の値が 1 つでない式は, 図のままにする

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    item: Mapping
        使う値 (書き換える前の formula と, 書いてあれば surface か outline)
    places: list[str]
        式が使う座標の名前

    Returns
    ----------
    form: Optional[Form]
        受け取る形 (図のままなら None)
    """
    reading = checker.reading
    form = written_form(reading, checker.data, item)
    if form is None or form.key in item:
        return form
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    sizes = Shapes(reading, checker.data, OUTSIDE).tree(tree) or []
    if "takes" in item or place_count(reading, places) != form.size or (
        sizes[1:] not in ([], [1])
    ):
        form = None

    return form


def place_count(reading: Reading, places: list[str]) -> int:
    """
    座標の数を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    places: list[str]
        座標の名前

    Returns
    ----------
    count: int
        数 (「点: 3 列, -1..1」のような座標は, 列の数だけ数える)
    """
    found = [reading.places[name] for name in places]
    count = sum(item["size"] if isinstance(item, dict) else 1
                for item in found)

    return count


def item_cells(item: Mapping, form: Form) -> int:
    """
    座標 1 つを分ける数を返す関数

    Parameters
    ----------
    item: Mapping
        使う値 (surface か outline に, 分ける数を書いてあればその数)
    form: Form
        受け取る形

    Returns
    ----------
    cells: int
        分ける数
    """
    noted = item.get(form.key, True)
    cells = CELLS[form.key][0] if noted is True else noted

    return cells


def item_form_message(
    checker: "Checker", name: str, item: Mapping, form: Form,
    places: list[str], width: int
) -> tuple[str, str]:
    """
    1 件ごとの立体か輪郭を受け取れない行の, 直す所の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値 (書き換える前の formula)
    form: Form
        受け取る形
    places: list[str]
        式が使う座標の名前
    width: int
        1 つの点での値の数

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    example: str
        直した行 (決まらなければ空)
    """
    reading, most = checker.reading, CELLS[form.key][1]
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    formula = plain_text(reading, item["formula"].strip())
    count, message, example = place_count(reading, places), "", ""
    if relation_of(tree) is None:
        message = (
            f"{form.mark}にする式には、>= か <= が必要です。物があるとみなす値の"
            f"下限 (例えば {MIDDLE:g}) を決めて、式の後に書いてください。"
        )
        example = titled(reading, "uses", name, f"{formula} >= {MIDDLE:g}")
    elif count != form.size:
        message = count_message(reading, tree, form, count,
                                flat_way=marked_way(FLAT, "平面の形なら"))
    elif "cell" in item:
        message = cell_message(form)
        example = f"{name} ({form.mark}): {formula}"
    elif width > 1:
        message = wide_message(form, width)
    elif item_cells(item, form) > most:
        message = (
            f"データと座標の両方を使う{form.mark}は、範囲の全ての点を 1 件ごとに計"
            f"算するので、細かさは {most} までです (書かなければ "
            f"{CELLS[form.key][0]})。"
        )
        noted = form_words({form.key: most})
        example = f"{name} ({noted}): {formula}"

    return message, example


def item_form_note(form: Form, ranged: "Ranged") -> str:
    """
    1 件ごとの立体か輪郭の, 受け取るものと調べる範囲を伝える文を返す関数

    Parameters
    ----------
    form: Form
        受け取る形
    ranged: Ranged
        範囲全体の図にした使う値

    Returns
    ----------
    note: str
        画面の文
    """
    ends = "、".join(
        f"{axis.title} が {axis.low:g} から {axis.high:g}"
        for axis in ranged.axes
    )
    cells, most = ranged.counts[0] - 1, CELLS[form.key][1]
    note = (
        f"新しい件を渡すと、1 件につき 1 つずつ、{form.file}になります。{ends} の範"
        f"囲を、座標ごとに {cells} に分けて調べます。ファイルでは、座標の 1 を 1 mm "
        "とみなします。"
    ) + order_note(form, Counter(axis.name for axis in ranged.axes))
    if cells < most:
        note += (
            "細かい所が消えるときは、名前の後に「("
            f"{form.mark}、細かさ {most})」のように書いてください ({most} まで)。"
        )

    return note


def marked_way(form: Form, lead: str) -> str:
    """
    立体か輪郭の印の書き方を伝える文を返す関数

    Parameters
    ----------
    form: Form
        受け取る形
    lead: str
        文の始め. 例: 平面の形なら

    Returns
    ----------
    way: str
        画面の文
    """
    way = (f"{lead}、名前の後に「({form.mark})」と書くと、{form.file}で受け取れま"
           "す。")

    return way


def range_form_way(reading: Reading, item: Mapping, ranged: "Ranged") -> str:
    """
    条件を満たす所の図になる行に, 1 件ごとの立体か輪郭で受け取る書き方を伝える文を
    返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    item: Mapping
        使う値 (立体にも輪郭にもしないもの)
    ranged: Ranged
        範囲全体の図にした使う値

    Returns
    ----------
    way: str
        画面の文 (比べる式でないか, 座標の数が合わないか, 座標に時刻が入る式と, 並
        べる値か渡す値のある行では空)
    """
    tree = parse_formula(ranged.written, reading.models, mixed=True)
    form = next((form for form in FORMED if form.size == len(ranged.axes)),
                None)
    if relation_of(tree) is None or form is None or (
        ranged.width > 1 or {"beside", "takes"} & {*item}
    ) or any(TIME_NAME.fullmatch(axis.name) for axis in ranged.axes):
        return ""

    return marked_way(form, f"{form.whole}なら")
