# 画像や音声と一緒に置いた表の 1 つの列を, 画像とほかの列から求める課題 (家の写真と,
# 広さと駅からの距離から, 値段を求めるなど) の, 役割「式で組み立てる」の欄に入れる式
# の例と, 例に使える列の見分け方
import re
from typing import Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_names import free_name
from ml_quest.compose_set_drafts import (
    MODEL_NAMES, VALUE_NAMES, given_ports
)

# 例の名前
BESIDE_KIND = "beside"

# 例を入れる, 1 件の中身の種類 (content_kind_of の値) と, 画面での名前
CONTENT_WORDS = {"image": "画像", "audio": "音声", "pointcloud": "点群",
                 "array": "配列"}

# 例の説明に並べる, 渡す値の名前の数
SHOWN_NAMES = 6

# 例に入れない列の印 (content_shapes の記録). 少しの件にしか無い列, 件の番号, 配列の
# ファイルから読んだ値と時刻, ロボットの記録の状態と操作, ファイルの場所, そろえる前の
# 元の長さ (渡すと, 中身を見ずに長さだけから答えても良い数字になることがある)
LEFT_OUT = {"few", "serial", "packed", "framed", "group", "files", "lengths"}


class Beside(NamedTuple):
    """
    表の 1 つの列を求める式の例に入れる名前と形

    Attributes
    ----------
    content: str
        1 件の中身の種類 (CONTENT_WORDS のどれか)
    inputs: tuple[tuple[str, tuple[int, ...]], ...]
        モデルに渡す値の, 式で使う名前と 1 件の形 (先頭が 1 件の中身)
    target: str
        求めたい列の, 式で使う名前
    kinds: int
        求めたい列が種類ごとの番号なら, 種類の数 (数の列なら 0)
    names: tuple[str, ...]
        式で使えるデータの名前の全て
    waves: tuple[str, ...]
        複素数の配列の, 式で使う名前
    """
    content: str
    inputs: tuple[tuple[str, tuple[int, ...]], ...]
    target: str
    kinds: int
    names: tuple[str, ...]
    waves: tuple[str, ...] = ()


def usable_columns(traits: Mapping[str, Mapping]) -> dict[str, str]:
    """
    一緒に置いた表の列のうち, 例に使える列を返す関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        式で使う名前から, データを入れたときに残した記録 (data.shapes)

    Returns
    ----------
    columns: dict[str, str]
        列の名前から, 式で使う名前 (数の列と, 種類ごとの番号を付けた列. 文と日時
        と, LEFT_OUT の印のある列は入れない)
    """
    columns = {
        str(trait["column"]): name for name, trait in traits.items()
        if trait.get("beside") and not LEFT_OUT & {*trait} and (
            "clock" not in trait if "names" in trait else "shape" in trait
        )
    }

    return columns


def named_column(text: Optional[str], columns: Iterable[str]) -> Optional[str]:
    """
    自分の言葉で書いた答えに出てくる, 列の名前を返す関数

    Parameters
    ----------
    text: Optional[str]
        出させるものの答え
    columns: Iterable[str]
        列の名前

    Returns
    ----------
    column: Optional[str]
        列の名前 (1 つに決まらなければ None. price が prices に当たらないように,
        英字と数字の名前は, 前後に英字と数字が続かない所だけを見る)
    """
    found = [column for column in columns if re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(column)}(?![A-Za-z0-9_])"
        if column.isascii() else re.escape(column), text or ""
    )]
    # 「広さ」と「庭の広さ」の両方に当たれば, 長い方
    found = [column for column in found if not any(
        column != other and column in other for other in found
    )]
    column = found[0] if len(found) == 1 else None

    return column


def beside_draft(beside: Beside) -> dict[str, str]:
    """
    1 件の中身と表の列から, 求めたい列を計算する式の例を作る関数

    Parameters
    ----------
    beside: Beside
        名前と形

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    target, kinds = beside.target, beside.kinds
    model, value = [free_name(names, beside.names)
                    for names in (MODEL_NAMES, VALUE_NAMES)]
    ports, given, made = given_ports(
        beside.inputs, beside.waves, grided=beside.content != "pointcloud"
    )
    word = CONTENT_WORDS[beside.content]
    shown = [word, *(name for name, _ in beside.inputs[1:])]
    rest = len(shown) - SHOWN_NAMES
    told = "、".join(shown[:SHOWN_NAMES]) + (
        f"、ほか {rest} 個" if rest > 0 else ""
    )
    called = f"{model}({', '.join(given)})"
    lines = [
        f"# 入れたデータに合わせてあります。{model} は、{told} から {target} を求"
        "めるモデルです", *made,
        f"{model}: モデル {', '.join(ports)} -> "
        f"{kinds if kinds else f'{target} と同じ'}", f"{value} = {called}"
    ]

    # 中身を見ずに, 表の列だけで答えたときと比べる. 表だけでほとんど決まる課題では,
    # 中身を使わなくても良く見える (平均の点群は, 点の並びに意味が無いので比べない)
    first, _ = beside.inputs[0]
    blind = None if len(given) == 1 or beside.content == "pointcloud" or (
        first in beside.waves
    ) else (
        f"{model}(0 * {given[0]} + mean({given[0]}, dim=0, keepdim=True), "
        f"{', '.join(given[1:])})"
    )
    if kinds:
        judged = "mean(argmax({}, dim=1) == " + f"{target}[:, 0])"
        name, best = "accuracy", "大きいほど良い、最良 1"
        usual = (f"いつも最も多い {target} を答えたときの accuracy: "
                 f"max(mean(one_hot({target}[:, 0], {kinds}), dim=0))")
        term, used = "ce", f"argmax({value}, dim=1)"
    else:
        judged = "sqrt(mse({}, " + f"{target}))"
        name, best = "RMSE", "小さいほど良い、最良 0"
        usual = (f"いつも平均の {target} を答えたときの RMSE: "
                 f"sqrt(mean(({target} - mean({target}))^2))")
        term, used = "mse", value
    measures = [f"{name} ({best}): {judged.format(value)}", usual, *(
        [] if blind is None else [
            f"どの件にも平均の{word}を渡したときの {name}: {judged.format(blind)}"
        ]
    )]
    draft = {"names": "\n".join(lines),
             "terms": f"差: {term}({value}, {target})",
             "measures": "\n".join(measures),
             "uses": f"{target} の予測 ({target} と並べる): {used}"}

    return draft
