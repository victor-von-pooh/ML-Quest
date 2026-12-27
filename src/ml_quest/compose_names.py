# 入れたデータを, 役割「式で組み立てる」の式で使うときの名前. 問いの説明にも出
# すので, 問題の設定のほかのモジュールを読まない
import keyword
import re
import unicodedata
from typing import Any, Container, Mapping, Optional

from ml_quest.formula_book import PROGRESS, STEP
from ml_quest.formula_syntax import CONSTANTS, FUNCTIONS

# 列の名前には使えない, 式で意味の決まっている名前
FIXED_NAMES = (*FUNCTIONS, *CONSTANTS, STEP, PROGRESS)

# 1 件の中身で学ぶデータの種類から, 式で使う名前
CONTENT_NAMES = {"image": "image", "text": "text", "audio": "audio",
                 "pointcloud": "points", "array": "array"}

# 正解の配列もあるデータの, 正解の名前
TARGET_NAME = "target"

# 問いの説明に並べる名前の数の上限
SHOWN_NAMES = 20


def plain_name(text: str) -> str:
    """
    表の列や配列の名前の, 式で使えない文字を _ に替える関数

    Parameters
    ----------
    text: str
        元の名前

    Returns
    ----------
    name: str
        数字で始まらない, 文字と数字と _ だけの名前
    """
    plain = unicodedata.normalize("NFKC", text)
    name = re.sub(r"\W+", "_", plain).strip("_") or "column"
    if name[0].isdigit():
        name = f"x_{name}"

    return name


def usable_name(text: str, taken: Container[str]) -> str:
    """
    表の列や配列の名前を, 式で使える名前に直す関数

    Parameters
    ----------
    text: str
        元の名前
    taken: Container[str]
        ほかのデータが使っている名前

    Returns
    ----------
    name: str
        plain_name の名前. 関数や決まった数やほかのデータと同じ名前には, 後ろ
        に _ を付ける
    """
    name = plain_name(text)
    while name in taken or name in FIXED_NAMES or keyword.iskeyword(name):
        name += "_"

    return name


def column_names(columns: Any) -> dict[str, str]:
    """
    表の列を式で使うときの名前を決める関数

    Parameters
    ----------
    columns: Any
        列の名前の並び

    Returns
    ----------
    names: dict[str, str]
        式で使う名前 (usable_name) から, 列の名前
    """
    names: dict[str, str] = {}
    for column in columns if isinstance(columns, list) else []:
        names[usable_name(str(column), names)] = str(column)

    return names


def content_names(
    kind: Optional[str], shapes: Optional[Mapping[str, Mapping]] = None
) -> list[str]:
    """
    1 件の中身で学ぶデータの, 式で使える名前を返す関数

    Parameters
    ----------
    kind: Optional[str]
        入力の種類 (content_kind_of の値)
    shapes: Optional[Mapping[str, Mapping]] = None
        データを入れたときに残した 1 件の形 (data.shapes)

    Returns
    ----------
    names: list[str]
        名前 (表なら空). 形が残っていれば, 正解の配列や, 画像と組にした配列の
        うち, データにあるものだけ. 残っていない数値の配列では, 正解の配列の
        名前も入れる
    """
    names = [CONTENT_NAMES[kind]] if kind in CONTENT_NAMES else []
    if names and shapes:
        names = list(shapes)
    elif kind == "array":
        names.append(TARGET_NAME)

    return names


def renamed_data(shapes: Mapping[str, Mapping]) -> dict[str, str]:
    """
    付けた名前のままでは式に書けない配列の, 元の名前を返す関数

    日本語のフォルダの名前や, target のように別の意味に使う名前は, データの分
    析が, 学習のコードで使える名前に替える

    Parameters
    ----------
    shapes: Mapping[str, Mapping]
        データを入れたときに残した 1 件の形 (data.shapes)

    Returns
    ----------
    renamed: dict[str, str]
        式で使う名前から, 元のフォルダか列の名前
    """
    renamed = {name: str(trait["column"]) for name, trait in shapes.items()
               if trait.get("column")
               and plain_name(str(trait["column"])) != name}

    return renamed


def size_text(shape: Any) -> str:
    """
    1 件の形を, 画面の書き方の文字にする関数

    Parameters
    ----------
    shape: Any
        1 件の形 (数の並び)

    Returns
    ----------
    text: str
        例: 3 x 64 x 64
    """
    text = " x ".join(str(size) for size in shape) or "1"

    return text


def trait_text(trait: Mapping, origin: Optional[str] = None) -> str:
    """
    1 件の形の記録 1 つを, 名前の後ろに付ける括弧の文にする関数

    Parameters
    ----------
    trait: Mapping
        data.shapes の 1 つ
    origin: Optional[str] = None
        式で使う名前と違うときの, 元のフォルダか列の名前

    Returns
    ----------
    text: str
        例: 「 (1 x 32、複素数)」 (書くことが無ければ空)
    """
    words = []
    if trait.get("shape"):
        words.append(size_text(trait["shape"]))
    elif trait.get("uneven"):
        words.append("件ごとに違う形")
    if trait.get("complex"):
        words.append("複素数")
    if origin:
        words.append(f"元の名前は「{origin}」")
    text = f" ({'、'.join(words)})" if words else ""

    return text


def names_text(
    kind: Optional[str], columns: Any,
    shapes: Optional[Mapping[str, Mapping]] = None
) -> str:
    """
    入れたデータで使える名前を並べた, 問いの説明に足す文を作る関数

    Parameters
    ----------
    kind: Optional[str]
        入力の種類 (content_kind_of の値)
    columns: Any
        表の列の名前の並び
    shapes: Optional[Mapping[str, Mapping]] = None
        データを入れたときに残した 1 件の形 (data.shapes)

    Returns
    ----------
    text: str
        文 (使える名前が無ければ空)
    """
    inside = content_names(kind, shapes)
    names = inside or list(column_names(columns))
    renamed = renamed_data(shapes or {})
    traits = {name: trait_text((shapes or {}).get(name) or {},
                               renamed.get(name)) for name in inside}
    shown = "、".join(f"{name}{traits.get(name, '')}"
                      for name in names[:SHOWN_NAMES])
    rest = len(names) - SHOWN_NAMES
    head = "入れたデータで使える名前" + (
        " (括弧の中は 1 件の形)" if any(traits.values()) else ""
    )
    text = f"{head}: {shown}" if names else ""
    text += f"、ほか {rest} 個。" if rest > 0 else "。" if names else ""

    return text
