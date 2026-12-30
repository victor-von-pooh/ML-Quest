import math
from pathlib import Path
import random
import sys
from typing import Callable

import pytest

from ml_quest import difference, summarize
from ml_quest.measurement import (
    Interval, error_of, pairs_of, rate_ends, shifts_of, stretches_of, t_point
)

# 1 件ごとの数と測った結果の作り方は, 結論のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_conclusion import items_of, result_of  # noqa: E402

# 外れを数える回数と, 1 回の件の数
ROUNDS, COUNT = 3000, 30


def plain_half(values: list[float]) -> float:
    """
    左右を同じ長さにする, t 分布の幅の片側を求める関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの値

    Returns
    ----------
    half: float
        幅の片側
    """
    center = math.fsum(values) / len(values)
    error = error_of([value - center for value in values], len(values), 1.0)
    half = t_point(len(values) - 1) * error

    return half


def straightened(place: float, values: list[float]) -> float:
    """
    端までの長さを, 値の偏りを消す 3 次式に入れる関数 (Hall の変換)

    幅の計算はこの式を逆に解くので, 直した端なら t 分布の点に戻る

    Parameters
    ----------
    place: float
        幅の端
    values: list[float]
        1 件ごとの値

    Returns
    ----------
    point: float
        3 次式の値
    """
    count = len(values)
    center = math.fsum(values) / count
    gaps = [value - center for value in values]
    spread = math.sqrt(math.fsum(gap ** 2 for gap in gaps) / count)
    skewness = (math.fsum(gap ** 3 for gap in gaps) / count / spread ** 3
                * math.sqrt(count * (count - 1)) / (count - 2))
    lean = skewness / math.sqrt(count)
    moved = (center - place) / error_of(gaps, count, 1.0)
    point = (moved + lean * moved ** 2 / 3 + lean ** 2 * moved ** 3 / 27
             + lean / 6)

    return point


def missed_shares(
    draw: Callable[[], float], center: float,
    measure: Callable[[list[float]], Interval]
) -> tuple[float, float]:
    """
    本当の値が, 幅の下の端より小さい割合と, 上の端より大きい割合を数える関数

    Parameters
    ----------
    draw: Callable[[], float]
        1 件の値を引く関数
    center: float
        本当の値
    measure: Callable[[list[float]], Interval]
        値の並びから幅を求める関数

    Returns
    ----------
    shares: tuple[float, float]
        下に外れた割合と, 上に外れた割合
    """
    below, above = 0, 0
    for _ in range(ROUNDS):
        found = measure([draw() for _ in range(COUNT)])
        below += center < found.low
        above += center > found.high
    shares = below / ROUNDS, above / ROUNDS

    return shares


@pytest.mark.parametrize("form", ["mean", "ratio"])
@pytest.mark.parametrize("values", [
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.3],
    [3.0, 2.8, 2.5, 2.4, 2.0, 1.4],
    [0.1, 0.2, 0.3, 0.5, 0.9, 1.6, 2.6, 4.0] * 5,
])
def test_skewed_mean_width(values: list[float], form: str) -> None:
    """
    値が偏っていると, 外れる側の端だけが, 偏りを消す式で t 分布の点に合う所
    まで遠くなり, 反対の端は t 分布のままになることを確かめる関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの値
    form: str
        指標の種類

    Returns
    ----------
    None
    """
    found = summarize(items_of(values), "mae", form)
    half, point = plain_half(values), t_point(len(values) - 1)
    middle = (max(values) + min(values)) / 2
    if found.value < middle:
        assert found.value - found.low == pytest.approx(half)
        assert found.high - found.value > half * 1.05
        assert straightened(found.high, values) == pytest.approx(-point)
    else:
        assert found.high - found.value == pytest.approx(half)
        assert found.value - found.low > half * 1.05
        assert straightened(found.low, values) == pytest.approx(point)


@pytest.mark.parametrize("values", [
    [0.1, 0.2, 0.2, 0.3, 0.4, 0.6, 1.1, 2.9], [0.0] * 29 + [5.0],
    [0.0, 0.0, 4.0], [0.0] * 99 + [1.0],
])
def test_longest_mean_width(values: list[float]) -> None:
    """
    とても偏った値でも, 外れる側の長さが t 分布の長さの 1.8 倍ほどで止まる
    ことを確かめる関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの値

    Returns
    ----------
    None
    """
    found = summarize(items_of(values), "mae", "mean")
    half = plain_half(values)
    assert 1.73 < (found.high - found.value) / half < 1.81
    assert found.value - found.low == pytest.approx(half)

    # 逆の向きに外れても同じ
    turned = summarize(items_of([-value for value in values]), "mae", "mean")
    assert (turned.low, turned.high) == (
        pytest.approx(-found.high), pytest.approx(-found.low)
    )


def test_width_without_jump() -> None:
    """
    1 件だけが少しずつ外れていくとき, 上の端が急に跳ばないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    base = [0.5] * 20 + [1.0] * 18 + [1.6]
    lengths = []
    for step in range(100):
        values = base + [2.0 + step * 0.05]
        found = summarize(items_of(values), "mae", "mean")
        lengths.append((found.high - found.value) / plain_half(values))
    rises = [after - before for before, after in zip(lengths, lengths[1:])]
    assert lengths[0] < 1.4 and lengths[-1] > 1.79
    assert -1e-9 < min(rises) and max(rises) < 0.1


@pytest.mark.parametrize("count, hits", [
    (5, 1), (5, 4), (30, 1), (30, 3), (30, 27)
])
def test_hit_ratio_width(count: int, hits: int) -> None:
    """
    種類を書いていない割合が当たり外れだけなら, t 分布の幅と二項分布の幅を
    覆うだけで, 偏りを重ねて直さないことを確かめる関数

    Parameters
    ----------
    count: int
        件の数
    hits: int
        当たりの数

    Returns
    ----------
    None
    """
    values = [1.0] * hits + [0.0] * (count - hits)
    found = summarize(items_of(values), "mae", "ratio")
    half, ends = plain_half(values), rate_ends(hits / count, count)
    assert found.low == pytest.approx(min(hits / count - half, ends[0]))
    assert found.high == pytest.approx(max(hits / count + half, ends[1]))


@pytest.mark.parametrize("values", [
    [0.5, 1.5], [1.0, 2.0, 3.0], [1.0, 1.0, 4.0, 7.0, 7.0],
])
def test_even_mean_width(values: list[float]) -> None:
    """
    値が偏っていないか, 2 件しか無くて偏りが分からないときは, 左右が同じ長さ
    の t 分布の幅のままになることを確かめる関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの値

    Returns
    ----------
    None
    """
    found = summarize(items_of(values), "mae", "mean")
    half = plain_half(values)
    assert found.value - found.low == pytest.approx(half)
    assert found.high - found.value == pytest.approx(half)

    # 平方根の指標は, 左右を同じ比で取る
    root = summarize(items_of(values, "rmse"), "rmse", "root")
    ratio = math.exp(half / (2 * found.value))
    assert root.low == pytest.approx(root.value / ratio)
    assert root.high == pytest.approx(root.value * ratio)


@pytest.mark.parametrize("metric, form", [
    ("mae", "mean"), ("mae", "ratio"), ("rmse", "root"), ("iou", "rate")
])
def test_swapped_gap_width(metric: str, form: str) -> None:
    """
    偏った差でも, 比べる順を入れ替えると幅の両端が入れ替わるだけで, 外れた
    件のある側が遠くなることを確かめる関数

    Parameters
    ----------
    metric: str
        指標の名前
    form: str
        指標の種類

    Returns
    ----------
    None
    """
    first = result_of([0.2, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2, 0.9], metric)
    second = result_of([0.2, 0.2, 0.3, 0.2, 0.2, 0.3, 0.1, 0.1], metric)
    gap = difference(first, second, metric, form)
    turned = difference(second, first, metric, form)
    assert (gap.value, gap.low, gap.high) == (
        -turned.value, -turned.high, -turned.low
    )
    assert gap.high - gap.value > (gap.value - gap.low) * 1.2


def test_grouped_mean_width() -> None:
    """
    まとまりのある件では, まとまりごとの和の偏りで直すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 同じまとまりの 2 件は同じ数なので, 1 件ずつのときと同じ幅になる
    values = [0.1, 0.2, 0.2, 0.3, 0.4, 0.6, 1.1, 2.9]
    alone = summarize(items_of(values), "mae", "mean")
    twice = summarize(
        items_of(values * 2, groups=[str(index) for index in range(8)] * 2),
        "mae", "mean"
    )
    assert (twice.count, twice.groups) == (16, 8)
    assert (twice.low, twice.high) == (
        pytest.approx(alone.low), pytest.approx(alone.high)
    )


def test_grouped_gap_width() -> None:
    """
    まとまりのある件の差でも, まとまりごとの和の偏りで直すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = [0.2, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2, 0.9]
    second = [0.2, 0.2, 0.3, 0.2, 0.2, 0.3, 0.1, 0.1]
    alone = difference(result_of(first), result_of(second), "mae", "mean")
    names = [str(index) for index in range(8)] * 2
    twice = difference(result_of(first * 2, groups=names),
                       result_of(second * 2, groups=names), "mae", "mean")
    assert (twice.count, twice.groups) == (16, 8)
    assert (twice.low, twice.high) == (
        pytest.approx(alone.low), pytest.approx(alone.high)
    )
    assert alone.high - alone.value > (alone.value - alone.low) * 1.2


def test_skewed_root_width() -> None:
    """
    平方根の指標の上の端が, 2 乗の平均の上の端の平方根より低くならないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    squares = [1.0] * 28 + [4.0, 16.0]
    root = summarize(items_of(squares, "rmse"), "rmse", "root")
    mean = summarize(items_of(squares), "mae", "mean")
    assert root.high == pytest.approx(math.sqrt(mean.high))
    ratio = math.exp(plain_half(squares) / (2 * mean.value))
    assert root.high > root.value * ratio * 1.05
    assert root.low == pytest.approx(root.value / ratio)

    # 小さいほうに外れた件があれば, 遠くなるのは下の端
    squares = [4.0] * 28 + [1.0, 0.0]
    root = summarize(items_of(squares, "rmse"), "rmse", "root")
    mean = summarize(items_of(squares), "mae", "mean")
    ratio = math.exp(plain_half(squares) / (2 * mean.value))
    assert root.high == pytest.approx(root.value * ratio)
    down = (mean.value - mean.low) / (2 * mean.value)
    assert root.low == pytest.approx(root.value * math.exp(-down))
    assert root.low < root.value / ratio * 0.99


@pytest.mark.parametrize("scale", [1e-120, 1.0, 1e120])
def test_scaled_mean_width(scale: float) -> None:
    """
    値の単位がとても小さくても大きくても, 幅が値と同じだけ伸び縮みすることを
    確かめる関数

    Parameters
    ----------
    scale: float
        値に掛ける数

    Returns
    ----------
    None
    """
    values = [0.1, 0.2, 0.2, 0.3, 0.4, 0.6, 1.1, 2.9]
    plain = summarize(items_of(values), "mae", "mean")
    found = summarize(items_of([value * scale for value in values]),
                      "mae", "mean")
    assert found.low / scale == pytest.approx(plain.low)
    assert found.high / scale == pytest.approx(plain.high)


def test_uneven_fraction_gap_width() -> None:
    """
    数える画素の数が違う割合の差で, 値の偏りによる直しと, 割合が端に近い
    ことによる広げ方が, 同じ側の端どうしで掛かることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pixels = ([[90, 100]] * 9 + [[95, 100]],
              [[82, 90], [80, 90], [81, 90]] * 3 + [[20, 90]])
    results = []
    for values in pixels:
        result = result_of([1.0] * 10, "iou")
        for item, value in zip(result["items"], values):
            item["values"] = {"iou": value}
        results.append(result)
    gap = difference(*results, "iou", "rate")

    # 直す前の片側と, 端に近いことによる倍率
    left, right = (pairs_of(result["items"], "iou") for result in results)
    first, second = shifts_of(left, "ratio")[1], shifts_of(right, "ratio")[1]
    half = plain_half([first[key] - second[key] for key in left])
    wider = stretches_of(left, right)
    assert min(wider) >= 1.0 and wider[0] != pytest.approx(wider[1], 0.05)
    assert gap.value - gap.low == pytest.approx(half * wider[0])
    assert gap.high - gap.value > half * wider[1] * 1.05


@pytest.mark.parametrize("form, center, most, plain", [
    ("mean", 1.0, 0.075, 0.099), ("root", 1.0, 0.078, 0.084)
])
def test_missed_share_of_skewed_items(
    form: str, center: float, most: float, plain: float
) -> None:
    """
    偏った誤差の 30 件で, 本当の値が上の端を超える割合が, 左右を同じ長さに
    した幅より小さいことを確かめる関数

    Parameters
    ----------
    form: str
        指標の種類
    center: float
        本当の値
    most: float
        許す割合
    plain: float
        左右を同じ長さにした幅で外れる割合 (2 万回の試し)

    Returns
    ----------
    None
    """
    rng = random.Random(0)
    metric = "mae" if form == "mean" else "rmse"
    below, above = missed_shares(
        (lambda: rng.expovariate(1.0)) if form == "mean"
        else (lambda: rng.gauss(0.0, 1.0) ** 2),
        center, lambda values: summarize(items_of(values, metric), metric,
                                         form)
    )
    assert below < 0.06
    assert above < most < plain


def test_missed_share_of_heavy_gaps() -> None:
    """
    裾の重い差でも, 左右を同じ長さにした幅より外れやすくならないことを
    確かめる関数 (偏りを直した長さだけにすると, 約 11% が外れる)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = random.Random(1)

    def draw() -> float:
        """
        難しさの違う件の, 2 つのモデルの誤差の差を 1 つ引く関数

        Parameters
        ----------
        None

        Returns
        ----------
        gap: float
            差
        """
        hard = rng.expovariate(1.0)
        gap = hard * (rng.expovariate(1.0) - 1.2 * rng.expovariate(1.0))

        return gap

    below, above = missed_shares(
        draw, -0.2, lambda values: summarize(items_of(values), "mae", "mean")
    )
    assert below < 0.08
    assert above < 0.05
