"""
式で組み立てる課題で求めた値が, 書いた範囲の端で止まったかを数える

「x: 求める 8, -1..1」の範囲は, 答えの下限と上限になる. 範囲が狭すぎると, 求め
た値は端で止まり, 範囲の外にもっと良い値があることに気付けない. 端にあるのが正
しい課題も多いので, ここでは個数を数えるだけにする. 伝える文は
ml_quest.composed が持つ

ファイルは読まない. 実験の設定 (config.yaml) と求めた値 (solution.json) は, 呼
ぶ側が読んで渡す
"""

import math
from typing import Any

from ml_quest.composed import finite_of

# 端にあるとみなす, 端までの距離の範囲の幅に対する割合. 範囲の外に出た値は,
# 更新のたびにちょうど端へ戻されるので, 計算の丸めの分があれば足りる. 手元の
# 200 の課題で求めた 14,524 個の値では, ちょうど端にあるのが 876 個で, この割合
# にしても 880 個だった. 10 倍にすると 913 個に増え, 端の近くにあるだけの値も数
# える
END_SHARE = 1e-4


def movable_ranges(config: Any) -> dict[str, dict[str, Any]]:
    """
    実験の設定から, 広げられる範囲を書いた求める値を選ぶ関数

    Parameters
    ----------
    config: Any
        実験の設定 (compose.unknowns に, 求める値ごとの範囲がある)

    Returns
    ----------
    ranges: dict[str, dict[str, Any]]
        名前から求める値の設定. 読めない形の設定では空
    """
    unknowns = config
    for key in ("compose", "unknowns"):
        unknowns = unknowns.get(key) if isinstance(unknowns, dict) else None
    ranges = {
        str(name): item for name, item in (unknowns or {}).items()
        if any(movable_ends(item))
    } if isinstance(unknowns, dict) else {}

    return ranges


def movable_ends(item: Any) -> tuple[bool, bool]:
    """
    範囲の下の端と上の端を, 広げられるかを返す関数

    0 は量や長さの下限, 0 から 1 は割合や確率やするかしないか, 「0 以上」のよう
    な片側だけの範囲は条件なので, 課題の意味で動かせないとみなす

    Parameters
    ----------
    item: Any
        求める値の設定. low と high は数 (値ごとに違う並びの範囲は読まない)

    Returns
    ----------
    ends: tuple[bool, bool]
        下の端と上の端を広げられるか
    """
    low, high = (
        (finite_of(item, "low"), finite_of(item, "high"))
        if isinstance(item, dict) else (None, None)
    )
    if low is None or high is None or low >= high or (low, high) == (0, 1):
        return False, False

    return low != 0, high != 0


def range_rows(
    ranges: dict[str, dict[str, Any]], solution: Any
) -> list[dict[str, Any]]:
    """
    求めた値のうち, 範囲の端にあるものを数える関数

    Parameters
    ----------
    ranges: dict[str, dict[str, Any]]
        movable_ranges が選んだ, 名前から求める値の設定
    solution: Any
        名前から求めた値 (数か, 数の入れ子のリスト. 複素数は real と imag)

    Returns
    ----------
    rows: list[dict[str, Any]]
        端にある値を持つ名前ごとの行 (name, count, low, high, at_low,
        at_high). 広げられない端の個数は 0. 読めない形の値は飛ばす
    """
    rows = []
    for name, item in ranges.items():
        values = values_of(
            solution.get(name) if isinstance(solution, dict) else None
        )
        at_low, at_high = counts_at_ends(values, item)
        if at_low or at_high:
            rows.append({
                "name": name, "count": len(values), "low": item["low"],
                "high": item["high"], "at_low": at_low, "at_high": at_high
            })

    return rows


def values_of(value: Any) -> list[tuple[float, ...]]:
    """
    求めた値を, 1 つずつの値に並べる関数

    Parameters
    ----------
    value: Any
        数か, 数の入れ子のリストか, 複素数の real と imag の辞書

    Returns
    ----------
    values: list[tuple[float, ...]]
        値ごとの数 (複素数は実部と虚部の 2 つ). 数でないものがあれば空
    """
    parts = [value]
    if isinstance(value, dict):
        parts = [value.get("real"), value.get("imag")]
    columns = [flattened(part) for part in parts]
    usable = len({len(column) for column in columns}) == 1 and all(
        isinstance(number, (int, float)) for column in columns
        for number in column
    )
    values = list(zip(*columns)) if usable else []

    return values


def flattened(value: Any) -> list[Any]:
    """
    入れ子のリストを, 1 つの並びにする関数

    Parameters
    ----------
    value: Any
        入れ子のリストか, 1 つの値

    Returns
    ----------
    items: list[Any]
        並び
    """
    items = [value]
    while any(isinstance(item, list) for item in items):
        items = [
            part for item in items
            for part in (item if isinstance(item, list) else [item])
        ]

    return items


def counts_at_ends(
    values: list[tuple[float, ...]], item: dict[str, Any]
) -> tuple[int, int]:
    """
    広げられる端にある値の個数を返す関数

    Parameters
    ----------
    values: list[tuple[float, ...]]
        値ごとの数 (複素数は実部と虚部の 2 つ. 範囲はそれぞれの範囲)
    item: dict[str, Any]
        求める値の設定

    Returns
    ----------
    counts: tuple[int, int]
        下の端と上の端にある個数
    """
    low, high = float(item["low"]), float(item["high"])
    if item.get("log") and low > 0:
        # 対数の範囲では, 下の端の近くの値の違いも対数で見分ける
        low, high = math.log(low), math.log(high)
        values = [
            tuple(math.log(part) if part > 0 else -math.inf for part in value)
            for value in values
        ]
    # 整数は, 端の隣の値と混ざらないようにちょうどで比べる
    margin = 0.0 if item.get("integer") else END_SHARE * (high - low)
    movable = movable_ends(item)
    at_low = sum(min(value) <= low + margin for value in values)
    at_high = sum(max(value) >= high - margin for value in values)
    counts = (at_low if movable[0] else 0, at_high if movable[1] else 0)

    return counts
