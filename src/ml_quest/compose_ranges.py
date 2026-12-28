# 求める値の範囲の端に並べた数を確かめる部分. 並べた数は, 求める値の後ろの軸か
# ら合わせるので, 24 時間 × 3 つの発電所の値に, 発電所ごとの 3 つの数だけを書
# ける (ML-Found の合わせ方と同じ)
from typing import Any

import numpy as np

# 下限が上限より小さくない所を, 何か所まで並べて伝えるか
SHOWN_PLACES = 3


def flat_numbers(end: Any) -> list[float]:
    """
    範囲の端の数を, 1 列に並べて返す関数

    Parameters
    ----------
    end: Any
        数か, 数の並び

    Returns
    ----------
    numbers: list[float]
        端の数
    """
    numbers = np.asarray(end, dtype=float).reshape(-1).tolist()

    return numbers


def is_fitting(end: Any, shape: list[int]) -> bool:
    """
    端に並べた数の形が, 求める値の形に合うかを返す関数

    Parameters
    ----------
    end: Any
        数か, 数の並び
    shape: list[int]
        求める値の形 ([] は 1 つの数)

    Returns
    ----------
    fitting: bool
        後ろの軸からそろえて, 同じ大きさか 1 なら True
    """
    sizes = np.shape(end)
    fitting = len(sizes) <= len(shape) and all(
        size in (1, full) for size, full in zip(sizes[::-1], shape[::-1])
    )

    return fitting


def misfit_text(name: str, label: str, end: list, shape: list[int]) -> str:
    """
    端に並べた数の個数が, 求める値に合わないことの文を返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    label: str
        書いた端. 例: 最小
    end: list
        端に並べた数
    shape: list[int]
        求める値の形 (1 つの数の [] を除く)

    Returns
    ----------
    text: str
        文
    """
    sizes, last = np.shape(end), shape[-1]
    full = " x ".join(map(str, shape))
    same = f"か、{name} と同じ形 ({full}) の表" if len(shape) > 1 else ""
    text = (f"範囲の端に書いた「{label}」は {' x '.join(map(str, sizes))} 個の"
            f"数で、{name} ({full}) に合いません。{last} 個の数{same}を書いて"
            "ください。")
    if len(sizes) == 1 and len(shape) == 2 and sizes[0] == shape[0]:
        each = ", ".join(f"[{number:g}]" for number in end[:SHOWN_PLACES])
        more = ", …" if len(end) > SHOWN_PLACES else ""
        text += (f"行ごとに違う範囲にするときは、「[{each}{more}]」のように 1 "
                 "つずつ [ ] で囲みます。")

    return text


def crossed_text(text: str, low: Any, high: Any) -> str:
    """
    下限が上限より小さくない所があることの文を返す関数

    Parameters
    ----------
    text: str
        書いた範囲. 例: 最小..最大
    low: Any
        下限 (数か, 数の並び)
    high: Any
        上限 (数か, 数の並び)

    Returns
    ----------
    message: str
        文 (どこも下限の方が小さければ空)
    """
    lows, highs = np.broadcast_arrays(np.asarray(low, float),
                                      np.asarray(high, float))
    places = [tuple(place) for place in np.argwhere(~(lows < highs)).tolist()]
    if not places:
        return ""
    shown = "、".join(
        (f"{place[0] + 1} 番目" if len(place) == 1
         else " ".join(f"{number + 1} {word}目" for number, word
                       in zip(place, ("行", "列"))) if len(place) == 2
         else str(list(place)))
        + f"は {lows[place]:g} と {highs[place]:g}"
        for place in places[:SHOWN_PLACES]
    )
    rest = len(places) - SHOWN_PLACES
    more = f"、ほか {rest} か所" if rest > 0 else ""
    message = (f"範囲「{text}」に、下限が上限より小さくない所があります "
               f"({shown}{more})。")

    return message
