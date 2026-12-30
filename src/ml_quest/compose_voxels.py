# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 3 つの軸を持つ配列 (求めた
# 密度の表, モデルが出す立体など) から立体を, 縦と横の 2 つの軸を持つ配列から輪郭を
# 受け取る行. 配列の大きさを確かめ, 書き方を伝える. 計算はしないので PyTorch を読ま
# ない
import ast
from typing import Mapping, Optional

from ml_quest.compose_lines import (
    FLAT, FLAT_WAY, FORMED, SOLID, Form, Reading, form_of
)
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, ROWS, Shapes
from ml_quest.compose_solids import axis_sizes, given_names
from ml_quest.formula_syntax import parse_formula, relation_of

# 値が何から決まるか. データの件, 範囲から取る座標, 乱数, どれも使わない (決ま
# っている値と求めた値だけ)
DATA, PLACES, DRAWN, FIXED = "data", "places", "drawn", "fixed"

# 画像のチャンネルの数の上限. 先頭の軸がこれより長い配列だけを, 縦, 横, 奥行きの
# ある立体とみなして書き方を伝える
CHANNELS = 4

# 輪郭の書き方を伝える, 縦と横の配列の, 軸 1 つの長さの下限. 担当の表や予定の表の
# ような, 形ではない小さい表には伝えない
WIDE = 16

# 範囲を書いていない値と, モデルが出す値を立体にするときの, 見本に書くしきい値
MIDDLE = 0.5


def is_array(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> bool:
    """
    立体か輪郭にする式の値が, 座標の式でなく配列かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (formula, 書いてあれば cell)

    Returns
    ----------
    array: bool
        配列なら True. 座標がデータの列の式では, どのデータも 1 件が 1 つの列に
        なり, 値も件ごとに並ぶ (大きさの分からない式は, 件ごとに並ぶとみなす)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    if axis_sizes(reading, data, tree):
        return False
    shapes = [data[name] for name in given_names(reading, data, tree)]
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    array = not shapes or "cell" in item or any(
        shape is not None and len(shape) > 1 for shape in shapes
    ) or sizes is not None and (
        not {ROWS, None} & {*sizes} or is_long(sizes)
    )

    return array


def is_long(sizes: list) -> bool:
    """
    1 件の値が, 画像や立体のように, 長い軸を 2 つ以上持つかを返す関数

    座標がデータの列の式の値は, 1 件が 1 つか, 列の並びになる. 長い軸が 2 つ以上あれ
    ば, 寸法などの 1 列のデータからモデルが出した配列とみなせる

    Parameters
    ----------
    sizes: list
        値の大きさ (先頭は件の軸)

    Returns
    ----------
    long: bool
        長い軸が 2 つ以上あれば True
    """
    long = sum(isinstance(size, int) and size > 1 for size in sizes[1:]) > 1

    return long


def item_sizes(sizes: list, kind: str, form: Form) -> tuple[list, bool]:
    """
    配列の, 1 件分の大きさを返す関数

    Parameters
    ----------
    sizes: list
        配列の大きさ
    kind: str
        値が何から決まるか (FIXED なら件が並ばない)
    form: Form
        受け取る形

    Returns
    ----------
    size: list
        1 件分の大きさ
    rowed: bool
        先頭の軸に件が並ぶか. 求めた値の軸が形より 1 つ多い配列は, 先頭の軸ごと
        に 1 つの形になる
    """
    rowed = kind != FIXED or len(sizes) > form.size
    size = sizes[1:] if rowed else sizes

    return size, rowed


def array_message(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: dict, kind: str
) -> str:
    """
    配列から立体か輪郭を受け取れない式の, 直す所の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    name: str
        使う値の名前
    item: dict
        使う値 (formula, surface か outline, 書いてあれば cell)
    kind: str
        値が何から決まるか

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    formula, form = item["formula"], form_of(item)
    mark, count = form.mark, form.size
    tree = parse_formula(formula, reading.models, mixed=True)
    if relation_of(tree) is None:
        message = (
            f"{mark}にする式には、>= か <= が必要です。物があるとみなす値の下限を"
            f"決めて、「{name} ({mark}): {formula} >= {MIDDLE:g}」のように書いて"
            "ください。"
        )
        return message
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    size, rowed = item_sizes(sizes, kind, form) if sizes else (sizes, False)
    shown = "" if size is None else size_text(size)
    one = "1 件" if rowed else "値"
    message = ""
    if size is not None and len(size) == count + 1 and size[0] not in (
        1, None
    ):
        left = ast.unparse(tree.left).replace("**", "^")
        if not isinstance(tree.left, (ast.Name, ast.Call)):
            left = f"({left})"
        right = ast.unparse(tree.comparators[0]).replace("**", "^")
        message = (
            f"{one}に {count} つの軸の配列が {size[0]} 個あるので ({shown})、"
            f"{mark}を決められません。「{left}[:, 0] {relation_of(tree)} {right}」"
            "のように、1 つを選んでください。"
        )
    elif size is not None and len(size) not in (count, count + 1):
        example = " x ".join(["16"] * count)
        message = (
            f"{mark}にするには、座標が {count} つの式か、{count} つの軸を持つ配列の"
            f"式が必要です (この式の座標は 0 つ、{one}の形は {shown})。「式で使う"
            f"もの」に「{form.axes}: -1..1」のような行を書いてその名前で式を書く"
            f"か、{example} のような配列の式にしてください。"
        ) + (FLAT_WAY if form is SOLID and len(size) == FLAT.size else "")
    elif size and 1 in size[-count:]:
        message = (
            f"長さが 1 の軸があるので ({shown})、{mark}にできません。{count} つの"
            "軸のどれも、長さが 2 以上の配列にしてください。"
        )
    elif item[form.key] is not True:
        message = (
            f"配列から受け取る{mark}の細かさは、配列の大きさで決まります。「細か"
            f"さ {item[form.key]}」を消してください。1 マスの大きさは、「{name} ("
            f"{mark}、1 マス 2.5)」のように書けます。"
        )

    return message


def array_note(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: dict, kind: str
) -> str:
    """
    ファイルか画像になる配列を, 立体か輪郭で受け取る書き方を伝える文を返す関数

    3 つ目の軸が時刻のこともあるので, 黙って立体に替えず, 印を書いてもらう

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    name: str
        使う値の名前
    item: dict
        使う値 (立体にも輪郭にもしないもの)
    kind: str
        値が何から決まるか

    Returns
    ----------
    note: str
        確認を求める文 (3 つか 2 つの軸の配列を比べる式でなければ空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    if relation_of(tree) is None or "beside" in item or axis_sizes(
        reading, data, tree
    ):
        return ""
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    form = next((form for form in FORMED if is_block(sizes, kind, form)), None)
    if form is None:
        return ""
    left = "NumPy の配列のファイル" if form is SOLID else "画像"
    note = (
        f"条件を満たす所が 1、ほかが 0 の、{left}になります。{form.file}で受け取"
        f"るなら、「{name} ({form.mark})」のように、名前の後に「({form.mark})」と"
        "書いてください。"
    )

    return note


def is_block(sizes: Optional[list], kind: str, form: Form) -> bool:
    """
    1 件が, 立体なら縦, 横, 奥行き, 輪郭なら縦と横のある配列かを返す関数

    Parameters
    ----------
    sizes: Optional[list]
        値の大きさ (分からなければ None)
    kind: str
        値が何から決まるか
    form: Form
        受け取る形

    Returns
    ----------
    block: bool
        形の軸の長さがどれも, 立体ではチャンネルの数より多く, 輪郭では WIDE 以上
        なら True
    """
    if not sizes:
        return False
    size, _ = item_sizes(sizes, kind, form)
    if len(size) == form.size + 1 and size[0] == 1:
        size = size[1:]
    least = CHANNELS + 1 if form is SOLID else WIDE
    block = len(size) == form.size and all(
        isinstance(count, int) and count >= least for count in size
    )

    return block


def array_samples(
    reading: Reading, calls: list[ast.Call]
) -> list[dict]:
    """
    求める 3 つか 2 つの軸の表と, 立体を出すモデルから, 立体か輪郭を受け取る書き方
    の候補を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    calls: list[ast.Call]
        学習の後にモデルを使う呼び出し

    Returns
    ----------
    samples: list[dict]
        候補ごとの write (そのまま写せる行) と means (画面の文)
    """
    found = []
    for name, item in reading.unknowns.items():
        size, ends = item.get("shape"), [item.get(end)
                                         for end in ("low", "high")]
        if "order" in item:
            continue
        known = all(isinstance(end, (int, float)) for end in ends)
        if is_block(size, FIXED, SOLID):
            found.append((name, sum(ends) / 2 if known else MIDDLE, SOLID))
        elif len(size or []) == FLAT.size and ends == [0, 1] and is_block(
            size, FIXED, FLAT
        ):
            # 物の有る無しを 0 から 1 で求める表だけを, 平面の形とみなす
            found.append((name, MIDDLE, FLAT))
    for call in calls:
        ports = reading.networks[call.func.id].get("outputs", {}).values()
        size = [port.get("shape") for port in ports]
        if len(size) == 1 and size[0] and is_block([None, *size[0]], DATA,
                                                   SOLID):
            found.append((ast.unparse(call), MIDDLE, SOLID))
    samples = [{
        "write": f"形 ({form.mark}): {text} >= {middle:g}",
        "means": f"{text} が {middle:g} 以上の所に、物があるとみなした"
                 f"{'立体' if form is SOLID else '平面の形'}です。{form.file}にな"
                 "ります。"
    } for text, middle, form in found]

    return samples
