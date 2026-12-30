# 役割「式で組み立てる」の, 学習の後に使う値から受け取る立体と輪郭のファイルで, どの
# 座標をファイルの x, y, z にするか. ML-Found は, 書き出した順に x, y, z とみなすの
# で, 書いた順のままだと, z, y, x の順に書いた立体は鏡に映したように裏返る. 計算はし
# ないので PyTorch を読まない
import math
from typing import Iterable, Mapping, Optional

from ml_quest.compose_lines import Form, Reading, form_of
from ml_quest.compose_solids import axis_sizes, column_axes
from ml_quest.formula_syntax import parse_formula

# ファイルの軸の名前
FILE_AXES = ("x", "y", "z")

# 座標の順の替え方 (範囲を決めた座標, 表の列)
PLACED_WAY = "「式で使うもの」に書く順を替えて"
COLUMN_WAY = "列の順を替えた表を入れて"


def file_order(names: Iterable[str]) -> list[str]:
    """
    1 つの形の軸になる座標を, ファイルの x, y, z にする順に並べる関数

    Parameters
    ----------
    names: Iterable[str]
        座標の名前 (書いた順)

    Returns
    ----------
    ordered: list[str]
        並べた名前. x, y, z という名前 (大文字も) どうしは, この順にする. ほかの名前
        は, どれが縦でどれが高さかを決められないので, 書いた場所のまま
    """
    names = [*names]
    named = iter(sorted(
        (name for name in names if name.lower() in FILE_AXES), key=str.lower
    ))
    ordered = [next(named) if name.lower() in FILE_AXES else name
               for name in names]

    return ordered


def shape_axes(
    reading: Reading, data: Mapping[str, Optional[list]], item: Mapping
) -> dict[str, int]:
    """
    立体か輪郭の軸になる, 範囲を決めた座標かデータの列を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    item: Mapping
        使う値

    Returns
    ----------
    sizes: dict[str, int]
        座標の名前から, その名前が持つ軸の数. 立体にも輪郭にもしない行と, 式の中に
        軸の順を書いてある形 (1 件ごとの形と, 配列から取り出す形) では空
    """
    form = form_of(item)
    if form is None or "cell" in item or item["formula"] in reading.ranged:
        return {}
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    sizes = axis_sizes(reading, data, tree, form.size)
    if not sizes:
        columns = column_axes(reading, data, tree)
        sizes = {name: math.prod(shape or [1])
                 for name, shape in data.items() if name in columns}

    return sizes


def written_order(
    reading: Reading, data: Mapping[str, Optional[list]],
    names: Iterable[str]
) -> list[str]:
    """
    範囲を決めた座標かデータの名前を, 書き出す順に並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    names: Iterable[str]
        名前 (書いた順)

    Returns
    ----------
    ordered: list[str]
        並べた名前. 立体か輪郭の軸になる名前どうしを, file_order の順に入れ替える.
        ほかの名前の場所は変えない
    """
    names = [*names]
    shaped = {name for item in reading.uses.values()
              for name in shape_axes(reading, data, item)}
    kept = iter(file_order(name for name in names if name in shaped))
    ordered = [next(kept) if name in shaped else name for name in names]

    return ordered


def order_note(
    form: Form, sizes: Mapping[str, int], way: str = PLACED_WAY
) -> str:
    """
    どの座標がファイルの x, y, z になるかを伝える文を返す関数

    Parameters
    ----------
    form: Form
        受け取る形
    sizes: Mapping[str, int]
        座標の名前から, その名前が持つ軸の数 (ファイルの x, y, z にする順)
    way: str = PLACED_WAY
        順の替え方

    Returns
    ----------
    note: str
        画面の文. x, y, z という名前がどれも同じ名前の軸になり, ほかの名前が 1 つ
        までなら, 迷わないので空
    """
    axes = FILE_AXES[:form.size]
    names = [name.lower() for name, size in sizes.items()
             for _ in range(size)]
    others = {*names} - {*FILE_AXES}
    if len(others) < 2 and all(
        name == axis or name in others for name, axis in zip(names, axes)
    ):
        return ""
    titles = [name if size == 1 else f"{name} {column + 1}"
              for name, size in sizes.items() for column in range(size)]
    note = f"ファイルの {'、'.join(axes)} は、順に {'、'.join(titles)} です。"
    if others:
        note += (
            "順が違うと裏返った形になることがあるので、違うときは、"
            f"{way}ください。"
        )

    return note


def placed_note(
    reading: Reading, data: Mapping[str, Optional[list]], item: Mapping
) -> str:
    """
    範囲を決めた座標かデータの列だけから決まる立体か輪郭で, どの座標がファイルの
    x, y, z になるかを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    item: Mapping
        使う値

    Returns
    ----------
    note: str
        画面の文 (立体にも輪郭にもしない行と, 伝えることの無い行では空)
    """
    sizes = shape_axes(reading, data, item)
    if not sizes:
        return ""
    placed = {*sizes} <= {*reading.places}
    names = written_order(reading, data, reading.places if placed else data)
    note = order_note(form_of(item), {name: sizes[name] for name in names
                                      if name in sizes},
                      PLACED_WAY if placed else COLUMN_WAY)

    return note
