# 入れたデータを, 役割「式で組み立てる」の式で使うときの名前. 問いの説明にも出
# すので, 問題の設定のほかのモジュールを読まない
import keyword
import re
import unicodedata
from typing import Any, Optional

from ml_quest.formula_book import STEP
from ml_quest.formula_syntax import CONSTANTS, FUNCTIONS

# 1 件の中身で学ぶデータの種類から, 式で使う名前
CONTENT_NAMES = {"image": "image", "text": "text", "audio": "audio",
                 "pointcloud": "points", "array": "array"}

# 正解の配列もあるデータの, 正解の名前
TARGET_NAME = "target"

# 問いの説明に並べる名前の数の上限
SHOWN_NAMES = 20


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
        式で使う名前から, 列の名前. 式で使えない文字は _ に替え, 関数や決
        まった数と同じ名前には, 後ろに _ を付ける
    """
    names: dict[str, str] = {}
    for column in columns if isinstance(columns, list) else []:
        plain = unicodedata.normalize("NFKC", str(column))
        name = re.sub(r"\W+", "_", plain).strip("_") or "column"
        if name[0].isdigit():
            name = f"x_{name}"
        while name in names or name in (*FUNCTIONS, *CONSTANTS, STEP) or (
            keyword.iskeyword(name)
        ):
            name += "_"
        names[name] = str(column)

    return names


def content_names(kind: Optional[str]) -> list[str]:
    """
    1 件の中身で学ぶデータの, 式で使える名前を返す関数

    Parameters
    ----------
    kind: Optional[str]
        入力の種類 (content_kind_of の値)

    Returns
    ----------
    names: list[str]
        名前 (表なら空. 数値の配列では, 正解の配列の名前も)
    """
    names = [CONTENT_NAMES[kind]] if kind in CONTENT_NAMES else []
    if kind == "array":
        names.append(TARGET_NAME)

    return names


def names_text(kind: Optional[str], columns: Any) -> str:
    """
    入れたデータで使える名前を並べた, 問いの説明に足す文を作る関数

    Parameters
    ----------
    kind: Optional[str]
        入力の種類 (content_kind_of の値)
    columns: Any
        表の列の名前の並び

    Returns
    ----------
    text: str
        文 (使える名前が無ければ空)
    """
    names = content_names(kind) or list(column_names(columns))
    shown = "、".join(names[:SHOWN_NAMES])
    rest = len(names) - SHOWN_NAMES
    text = f"入れたデータで使える名前: {shown}" if names else ""
    text += f"、ほか {rest} 個。" if rest > 0 else "。" if names else ""

    return text
