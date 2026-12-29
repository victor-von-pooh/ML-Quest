"""
フォルダの名前が, 1 回の計算のような, よく似た件のまとまりの名前かを, 配列の値から
見分けるモジュール

計算ごとのフォルダに時刻の順の場を入れたデータを無作為に分けると, 検証用の件とほと
んど同じ隣の時刻が学習用に入り, 評価が実際より良く出る. 種類ごとのフォルダなら, ま
とめて分けると, 学習用に無い種類で確かめることになる. どちらも同じ名前の列になるの
で, 値を比べる
"""
import math
from typing import Any

import numpy as np

# 比べる, 続く 2 件の組の数と, 1 件から使う値の数の目安
PAIRS = 12
SAMPLED = 65536

# 続く 2 件の差が, 離れた 2 件の差のこの割合より小さければ, よく似た件とみなす
ALIKE_SHARE = 0.5


def rows_alike(data: Any, column: str) -> bool:
    """
    同じフォルダの続く 2 件が, 離れた 2 件よりずっと似ているかを返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (数値の配列)
    column: str
        フォルダの名前の列

    Returns
    ----------
    alike: bool
        続く 2 件の差の中央値が, 離れた 2 件の差の中央値の ALIKE_SHARE 倍より
        小さいか. 大きさが違って比べられる件が無ければ False
    """
    # 全体から同じ間隔で選ぶので, 選んだ件どうしは, 多くが別のフォルダか離れた
    # 時刻になる
    folders = data.frame[column].to_numpy()
    starts = np.flatnonzero(folders[:-1] == folders[1:])
    if len(starts) < 2:
        return False
    picked = starts[np.linspace(
        0, len(starts) - 1, min(PAIRS, len(starts))
    ).astype(int)]
    items = [sampled(data.item_loader(int(row))) for row in picked]
    beside = [sampled(data.item_loader(int(row) + 1)) for row in picked]
    near = [apart(one, other) for one, other in zip(items, beside)
            if one.shape == other.shape]
    far = [apart(one, other) for index, one in enumerate(items)
           for other in items[index + 1:] if one.shape == other.shape]
    alike = bool(near and far) and bool(
        np.median(near) < ALIKE_SHARE * np.median(far)
    )

    return alike


def sampled(item: Any) -> np.ndarray:
    """
    1 件の配列から, 同じ間隔で選んだ値を返す関数

    Parameters
    ----------
    item: Any
        1 件の配列

    Returns
    ----------
    values: np.ndarray
        1 列に並べた値 (元の配列をメモリに残さないように写す)
    """
    values = np.asarray(item).reshape(-1)
    values = values[::math.ceil(len(values) / SAMPLED) or 1].copy()

    return values


def apart(one: np.ndarray, other: np.ndarray) -> float:
    """
    2 件の値の差の大きさを返す関数

    Parameters
    ----------
    one: np.ndarray
        1 件目の値
    other: np.ndarray
        2 件目の値 (同じ数)

    Returns
    ----------
    size: float
        差の 2 乗の平均の平方根 (複素数では, 差の絶対値の)
    """
    # 整数のままでは, 符号の無い型の引き算が回り込む
    gap = np.abs(one * 1.0 - other)
    size = float(np.sqrt(np.mean(gap * gap)))

    return size
