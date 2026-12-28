# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 3 つの軸を持つ配列 (求めた
# 密度の表, モデルが出す立体など) から立体を受け取る行. 配列の大きさを確かめ, 書き
# 方を伝える. 計算はしないので PyTorch を読まない
import ast
from typing import Mapping, Optional

from ml_quest.compose_lines import Reading
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.compose_solids import axis_sizes, given_names
from ml_quest.formula_syntax import parse_formula, relation_of

# 値が何から決まるか. データの件, 範囲から取る座標, 乱数, どれも使わない (決ま
# っている値と求めた値だけ)
DATA, PLACES, DRAWN, FIXED = "data", "places", "drawn", "fixed"

# 画像のチャンネルの数の上限. 先頭の軸がこれより長い配列だけを, 縦, 横, 奥行きの
# ある立体とみなして書き方を伝える
CHANNELS = 4

# 範囲を書いていない値と, モデルが出す値を立体にするときの, 見本に書くしきい値
MIDDLE = 0.5


def is_array(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> bool:
    """
    立体にする式の値が, 座標の式でなく配列かを返す関数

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
        なる
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    if axis_sizes(reading, data, tree):
        return False
    shapes = [data[name] for name in given_names(reading, data, tree)]
    array = not shapes or "cell" in item or any(
        shape is not None and len(shape) > 1 for shape in shapes
    )

    return array


def item_sizes(sizes: list, kind: str) -> tuple[list, bool]:
    """
    配列の, 1 件分の大きさを返す関数

    Parameters
    ----------
    sizes: list
        配列の大きさ
    kind: str
        値が何から決まるか (FIXED なら件が並ばない)

    Returns
    ----------
    size: list
        1 件分の大きさ
    rowed: bool
        先頭の軸に件が並ぶか. 求めた値の 4 つの軸の配列は, 先頭の軸ごとに 1 つの
        立体になる
    """
    rowed = kind != FIXED or len(sizes) > 3
    size = sizes[1:] if rowed else sizes

    return size, rowed


def array_message(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: dict, kind: str
) -> str:
    """
    配列から立体を受け取れない式の, 直す所の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    name: str
        使う値の名前
    item: dict
        使う値 (formula, surface, 書いてあれば cell)
    kind: str
        値が何から決まるか

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    formula = item["formula"]
    tree = parse_formula(formula, reading.models, mixed=True)
    if relation_of(tree) is None:
        message = (
            "立体にする式には、>= か <= が必要です。物があるとみなす値の下限を決"
            f"めて、「{name} (立体): {formula} >= {MIDDLE:g}」のように書いてくだ"
            "さい。"
        )
        return message
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    size, rowed = item_sizes(sizes, kind) if sizes else (sizes, False)
    shown = "" if size is None else size_text(size)
    one = "1 件" if rowed else "値"
    message = ""
    if size is not None and len(size) == 4 and size[0] not in (1, None):
        left = ast.unparse(tree.left).replace("**", "^")
        if not isinstance(tree.left, (ast.Name, ast.Call)):
            left = f"({left})"
        right = ast.unparse(tree.comparators[0]).replace("**", "^")
        message = (
            f"{one}に 3 つの軸の配列が {size[0]} 個あるので ({shown})、立体を決め"
            f"られません。「{left}[:, 0] {relation_of(tree)} {right}」のように、1"
            " つを選んでください。"
        )
    elif size is not None and len(size) not in (3, 4):
        message = (
            "立体にするには、座標が 3 つの式か、3 つの軸を持つ配列の式が必要です "
            f"(この式の座標は 0 つ、{one}の形は {shown})。「式で使うもの」に「x, "
            "y, z: -1..1」のような行を書いてその名前で式を書くか、16 x 16 x 16 の"
            "ような配列の式にしてください。"
        )
    elif size and 1 in size[-3:]:
        message = (
            f"長さが 1 の軸があるので ({shown})、立体にできません。3 つの軸のど"
            "れも、長さが 2 以上の配列にしてください。"
        )
    elif item["surface"] is not True:
        message = (
            "配列から受け取る立体の細かさは、配列の大きさで決まります。「細かさ "
            f"{item['surface']}」を消してください。1 マスの大きさは、「{name} (立"
            "体、1 マス 2.5)」のように書けます。"
        )

    return message


def array_note(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: dict, kind: str
) -> str:
    """
    ファイルになる配列を, 立体で受け取る書き方を伝える文を返す関数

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
        使う値 (立体にしないもの)
    kind: str
        値が何から決まるか

    Returns
    ----------
    note: str
        確認を求める文 (3 つの軸の配列を比べる式でなければ空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    if relation_of(tree) is None or "beside" in item or axis_sizes(
        reading, data, tree
    ) or not is_block(Shapes(reading, data, OUTSIDE).tree(tree), kind):
        return ""
    note = (
        "条件を満たす所が 1、ほかが 0 の、NumPy の配列のファイルになります。立体"
        f"の図と STL のファイルで受け取るなら、「{name} (立体)」のように、名前の"
        "後に「(立体)」と書いてください。"
    )

    return note


def is_block(sizes: Optional[list], kind: str) -> bool:
    """
    1 件が, 画像でなく, 縦, 横, 奥行きのある配列かを返す関数

    Parameters
    ----------
    sizes: Optional[list]
        値の大きさ (分からなければ None)
    kind: str
        値が何から決まるか

    Returns
    ----------
    block: bool
        3 つの軸の長さがどれもチャンネルの数より多ければ True
    """
    if not sizes:
        return False
    size, _ = item_sizes(sizes, kind)
    if len(size) == 4 and size[0] == 1:
        size = size[1:]
    block = len(size) == 3 and all(
        isinstance(count, int) and count > CHANNELS for count in size
    )

    return block


def array_samples(
    reading: Reading, calls: list[ast.Call]
) -> list[dict]:
    """
    求める 3 つの軸の表と, 立体を出すモデルから, 立体を受け取る書き方の候補を作る
    関数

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
        if is_block(item.get("shape"), FIXED) and "order" not in item:
            ends = [item.get(end) for end in ("low", "high")]
            known = all(isinstance(end, (int, float)) for end in ends)
            found.append((name, sum(ends) / 2 if known else MIDDLE))
    for call in calls:
        ports = reading.networks[call.func.id].get("outputs", {}).values()
        size = [port.get("shape") for port in ports]
        if len(size) == 1 and size[0] and is_block([None, *size[0]], DATA):
            found.append((ast.unparse(call), MIDDLE))
    samples = [{
        "write": f"形 (立体): {text} >= {middle:g}",
        "means": f"{text} が {middle:g} 以上の所に、物があるとみなした立体です。"
                 "図と STL のファイルになります。"
    } for text, middle in found]

    return samples
