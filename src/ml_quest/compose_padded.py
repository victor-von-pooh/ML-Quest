# 長さの違う配列の, 短い件の後ろを埋めて長さをそろえたデータで, 正解の埋めた所を誤差に
# 数えない式を作る部分. 埋めた所も数えると, 埋めた値を当てるだけで差が小さくなり, 学
# べたように見える
import re
from typing import Container, Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_names import TARGET_NAME

# 埋めていない所を 1, 埋めた所を 0 にする値と, モデルの答えの, 例での名前
KEPT_NAME, ANSWER_NAME = "埋めていない所", "予測"

# 種類や値を付けない所のある正解で, 数える所を 1, 数えない所を 0 にする値と, 数えない
# 所を 0 にした正解の, 例での名前
COUNTED_NAME, CLEARED_NAME = "数える所", "数える所の正解"

# 長さをそろえたことの, ML-EDA の気付き
LENGTH_FINDINGS = {"fitted_lengths", "apart_lengths", "cut_times"}

# そろえ方の気付きのうち, 役割と式の書き方に合わせて替える文と, 長さを変える設定の名前
# (ML-EDA の文と同じ. 食い違いはテストで確かめる)
COUNTED_TEXT = "正解の埋めた所も、学習の誤差に数えます。"
LENGTH_PLACE = "読み込みの設定「そろえる長さ」"

# 替えた後の文
KEPT_TEXT = COUNTED_TEXT + (
    "数えないようにするには、「式で使うもの」に「{kept}」の行を足し、モデルの答えを"
    " {answer} とすると、差を「{term}」と書いてください。"
)
CHANGED_TEXT = "長さを変えたら、式に書いた長さの数も同じ数に直してください。"
ROLE_TEXT = COUNTED_TEXT + (
    "数えないようにするには、役割を「式で組み立てる」にしてください。"
)


class Padded(NamedTuple):
    """
    短い件の後ろを埋めて長さをそろえた, 求めたい配列

    Attributes
    ----------
    length: str
        件ごとの元の長さの, 式で使う名前
    axis: int
        1 件の形の中の, 長さをそろえた軸
    shape: tuple[int, ...]
        そろえた後の 1 件の形
    wave: bool
        複素数の配列か
    """
    length: str
    axis: int
    shape: tuple[int, ...]
    wave: bool = False


def padded_target(
    traits: Mapping[str, Mapping], name: str = TARGET_NAME
) -> Optional[Padded]:
    """
    求めたい配列に, 後ろを埋めた件があるかを, データの記録から読む関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        式で使う名前から, データを入れたときに残した記録 (data.shapes)
    name: str = TARGET_NAME
        求めたい配列の, 式で使う名前

    Returns
    ----------
    padded: Optional[Padded]
        元の長さの名前と, そろえた軸と形 (埋めた件が無ければ None)
    """
    target = traits.get(name) or {}
    side = target.get("padded")
    lengths = [key for key, trait in traits.items() if side
               and trait.get("lengths") and trait["column"] == side["column"]]
    padded = Padded(lengths[0], side["axis"], tuple(target["shape"]),
                    bool(target.get("complex"))) if lengths else None

    return padded


def kept_name(taken: Container[str]) -> str:
    """
    埋めていない所を 1 にする値の, ほかと重ならない名前を返す関数

    Parameters
    ----------
    taken: Container[str]
        使っている名前

    Returns
    ----------
    name: str
        名前
    """
    name = KEPT_NAME
    while name in taken:
        name += "_"

    return name


def kept_line(padded: Padded, name: str) -> str:
    """
    埋めていない所を 1, 埋めた所を 0 にする値の行を作る関数

    Parameters
    ----------
    padded: Padded
        後ろを埋めた, 求めたい配列
    name: str
        値に付ける名前

    Returns
    ----------
    line: str
        「式で使うもの」の欄に書く行
    """
    size, axes = padded.shape[padded.axis], len(padded.shape)
    places = ", ".join(str(size if axis == padded.axis else 1)
                       for axis in range(axes))
    line = (f"{name} = reshape(arange({size}), 1, {places}) < "
            f"reshape({padded.length}, -1{', 1' * axes})")

    return line


def blank_lines(
    target: str, blank: int, kept: Optional[str], names: tuple[str, str],
    again: str
) -> list[str]:
    """
    種類や値を付けない所の番号を, 誤差と確認の値から除くための行を作る関数

    学習の後に並べる図の明るさは一番大きい値に合わせるので, 離れた番号のある正解をそ
    のまま並べると, ほかの値の違いが見えない. 番号を 0 にした正解も作る

    Parameters
    ----------
    target: str
        求めたい配列の, 式で使う名前
    blank: int
        種類や値を付けない所の番号
    kept: Optional[str]
        後ろを埋めた件があれば, 埋めていない所を 1 にする値の名前
    names: tuple[str, str]
        数える所を 1 にする値と, 数えない所を 0 にした正解に付ける名前
    again: str
        数えない所とみなしたのが違うときに, すること

    Returns
    ----------
    lines: list[str]
        「式で使うもの」の欄に書く, 覚え書きと値の行
    """
    (name, cleared), marks = names, f"{target} != {blank}"
    marks = marks if kept is None else f"{kept} * ({marks})"
    lines = [
        f"# {blank} は、数えない所 (境目や、何か分からない所) とみなしました。誤差と"
        f"確認の値に入れないように、{blank} の所を 0、ほかを 1 にします。{again}",
        f"{name} = {marks}", f"{cleared} = where({name}, {target}, 0)"
    ]

    return lines


def kept_term(padded: Padded, name: str, gap: str) -> str:
    """
    埋めた所を除いて, 差の 2 乗を平均する式を作る関数

    Parameters
    ----------
    padded: Padded
        後ろを埋めた, 求めたい配列
    name: str
        埋めていない所を 1 にする値の名前
    gap: str
        差の式

    Returns
    ----------
    term: str
        「小さくするもの」の欄に書く式
    """
    term = f"mean({name} * {'abs' if padded.wave else ''}({gap})^2)"

    return term


def length_text(
    message: str, traits: Mapping[str, Mapping],
    written: Optional[Iterable[Optional[str]]]
) -> str:
    """
    長さをそろえたことの気付きを, 役割と式の書き方に合わせた文にする関数

    Parameters
    ----------
    message: str
        ML-EDA の気付き (LENGTH_FINDINGS) の文
    traits: Mapping[str, Mapping]
        データを入れたときに残した記録 (data.shapes)
    written: Optional[Iterable[Optional[str]]]
        「式で使うもの」と「小さくするもの」に書いた式 (式で組み立てない課題では
        None)

    Returns
    ----------
    text: str
        長さを変える所を足した文. 正解に埋めた所があれば, 誤差に数えない方法も足す
        (元の長さを使う式をもう書いていれば, 誤差に数えると伝える文を外す)
    """
    message = message.replace(
        LENGTH_PLACE, f"データの分析の段階の、{LENGTH_PLACE}"
    )
    if written is None:
        text = message.replace(COUNTED_TEXT, ROLE_TEXT)
        return text
    padded, advice = padded_target(traits), COUNTED_TEXT
    if padded is not None:
        lines = [line for text in written for line in (text or "").splitlines()
                 if not line.lstrip().startswith("#")]
        left = re.search(rf"(?<!\w){re.escape(padded.length)}(?!\w)",
                         "\n".join(lines))
        advice = "" if left else KEPT_TEXT.format(
            kept=kept_line(padded, KEPT_NAME), answer=ANSWER_NAME,
            term=kept_term(padded, KEPT_NAME, f"{ANSWER_NAME} - {TARGET_NAME}")
        )
    text = message.replace(COUNTED_TEXT, advice) + (
        CHANGED_TEXT if LENGTH_PLACE in message else ""
    )

    return text
