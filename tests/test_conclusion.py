import json
import math
from typing import Optional

import pytest
from ml_quest import (
    USABLE_NAMES, difference, judge_choice, judge_usable, measured,
    summarize
)
from ml_quest.measurement import FEW_ITEMS, NO_COMMON, NO_ITEMS, NO_SPREAD
from ml_quest.verdict import LEVEL_NAMES


def items_of(
    values: list[float], metric: str = "mae",
    groups: Optional[list[str]] = None
) -> list[dict]:
    """
    1 件の分母が 1 の, 1 件ごとの数を作る関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの分子
    metric: str = "mae"
        指標の名前
    groups: Optional[list[str]] = None
        1 件ごとのまとまり

    Returns
    ----------
    items: list[dict]
        1 件ごとの数
    """
    items = [
        {"id": str(index), "group": None if groups is None else groups[index],
         "values": {metric: [value, 1]}}
        for index, value in enumerate(values)
    ]

    return items


def result_of(
    values: list[float], metric: str = "mae", better: str = "lower",
    guards: Optional[list[dict]] = None
) -> dict:
    """
    測った結果を作る関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの分子
    metric: str = "mae"
        主な項目の名前
    better: str = "lower"
        主な項目の向き
    guards: Optional[list[dict]] = None
        守る線

    Returns
    ----------
    result: dict
        測った結果
    """
    evaluation = {"id": "e1", "name": "評価", "method": "fixed",
                  "metric": {"name": metric, "better": better},
                  "guards": guards or []}
    result = measured(evaluation, {"name": "モデル"},
                      items_of(values, metric), "件", "2026-01-01T00:00:00")

    return result


def around(center: float, count: int = 40) -> list[float]:
    """
    中心から上下に 0.5 ずつ離れた値を交互に並べる関数

    Parameters
    ----------
    center: float
        中心
    count: int = 40
        件の数 (偶数)

    Returns
    ----------
    values: list[float]
        値
    """
    values = [center + (0.5 if index % 2 else -0.5) for index in range(count)]

    return values


def test_mean_interval() -> None:
    """
    平均の幅が, t 分布の信頼区間と同じになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = summarize(items_of([1.0, 2.0, 3.0, 4.0, 5.0]), "mae")
    half = 2.132 * math.sqrt(2.5 / 5)
    assert found.value == pytest.approx(3.0)
    assert found.low == pytest.approx(3.0 - half)
    assert found.high == pytest.approx(3.0 + half)
    assert (found.count, found.groups) == (5, 5)


def test_ratio_uses_denominators() -> None:
    """
    分母の違う件は, 比の平均でなく和の比で数えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    items = [{"id": "a", "values": {"cer": [1, 10]}},
             {"id": "b", "values": {"cer": [9, 30]}}]
    assert summarize(items, "cer").value == pytest.approx(0.25)


def test_root_metric() -> None:
    """
    RMSE は 2 乗の誤差の平均の平方根で, 幅が 0 より下に出ないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = summarize(items_of([0.0, 0.0, 0.0, 16.0], "rmse"), "rmse")
    assert found.value == pytest.approx(2.0)
    assert 0 < found.low < 2.0 < found.high


def test_error_is_not_rate() -> None:
    """
    誤差が全て 0 か 1 でも割合と取り違えず, 幅が 1 を超えられることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = [1.0, 1.0, 1.0, 0.0]
    assert summarize(items_of(values), "mae").high > 1
    assert summarize(items_of(values, "accuracy"), "accuracy").high <= 1


def test_groups_widen_interval() -> None:
    """
    似た件のまとまりを渡すと, 幅が広がることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = [1.0] * 10 + [2.0] * 10 + [3.0] * 10
    groups = ["a"] * 10 + ["b"] * 10 + ["c"] * 10
    alone = summarize(items_of(values), "mae")
    grouped = summarize(items_of(values, groups=groups), "mae")
    assert grouped.value == alone.value
    assert grouped.groups == 3
    assert grouped.high - grouped.low > 3 * (alone.high - alone.low)


def test_few_hits_are_not_certain() -> None:
    """
    5 件が全て当たっただけでは, 9 割に届いたと言い切らないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    few = result_of([1.0] * 5, "accuracy", "higher")
    many = result_of([1.0] * 100, "accuracy", "higher")
    assert judge_usable(few, line=0.9).level == "unknown"
    assert judge_usable(many, line=0.9).level == "good"


@pytest.mark.parametrize("values, reason", [
    ([], NO_ITEMS), ([1.0], FEW_ITEMS), ([2.0, 2.0, 2.0], NO_SPREAD),
])
def test_no_interval(values: list[float], reason: str) -> None:
    """
    幅を出せないときは理由を返し, 言い切らないことを確かめる関数

    Parameters
    ----------
    values: list[float]
        1 件ごとの分子
    reason: str
        理由

    Returns
    ----------
    None
    """
    result = result_of(values)
    entry = result["metrics"][0]
    assert (entry["low"], entry["high"]) == (None, None)
    assert entry["reason"] == reason
    answer = judge_usable(result, line=100.0)
    assert answer.level == "unknown"
    assert answer.missing == [reason]


def test_difference_is_paired() -> None:
    """
    件ごとの難しさがばらついても, 同じ件どうしの差で見分けられることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    hard = [float(index * 10) for index in range(20)]
    first = result_of(hard)
    second = result_of([value + 1 + index % 2 * 0.1
                        for index, value in enumerate(hard)])
    gap = difference(first, second, "mae")
    assert gap.value == pytest.approx(-1.05)
    assert gap.high < 0
    assert first["metrics"][0]["high"] > second["metrics"][0]["low"]
    assert judge_choice(first, second) == "first"
    assert judge_choice(second, first) == "second"


def test_difference_uses_common_items() -> None:
    """
    片方でしか測れなかった件を, 差に入れないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first, second = result_of(around(1.0)), result_of(around(1.0))
    first["items"][0]["values"]["mae"] = None
    second["items"][1]["values"]["mae"] = [1000.0, 1.0]
    first["items"][1]["values"]["mae"] = None
    assert difference(first, second, "mae").count == 38
    second["items"] = []
    assert difference(first, second, "mae").reason == NO_COMMON


def test_other_evaluation_is_refused() -> None:
    """
    違う評価で測った結果を比べないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = result_of(around(1.0))
    guards = [{"name": "rmse", "better": "lower", "line": 5.0}]
    second = result_of(around(1.0), guards=guards)
    for call in (
        lambda: difference(first, second, "mae"),
        lambda: judge_choice(first, second),
        lambda: judge_usable(first, simple=second),
        lambda: judge_usable(first, line=3.0, simple=second),
    ):
        with pytest.raises(ValueError, match="違う評価"):
            call()


@pytest.mark.parametrize("line, level", [
    (2.0, "good"), (1.0, "unknown"), (0.5, "bad"),
])
def test_line_decides(line: float, level: str) -> None:
    """
    数の幅が線のどちら側にあるかで答えが決まることを確かめる関数

    Parameters
    ----------
    line: float
        使ってよい線
    level: str
        答えの色

    Returns
    ----------
    None
    """
    answer = judge_usable(result_of(around(1.0)), line=line)
    assert answer.level == level
    assert answer.label() == USABLE_NAMES[level]
    assert bool(answer.missing) == (level == "unknown")


def test_line_direction() -> None:
    """
    大きいほど良い項目では, 線より上が届いた側になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of(around(10.0), "si_sdr", "higher")
    assert judge_usable(result, line=5.0).level == "good"
    assert judge_usable(result, line=15.0).level == "bad"


def test_simple_way_reaches_line() -> None:
    """
    簡単なやり方でも同じ線に届くなら, 条件付きにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result, simple = result_of(around(1.0)), result_of(around(1.5))
    assert judge_usable(result, line=2.0, simple=simple).level == "unclear"
    simple = result_of(around(3.0))
    assert judge_usable(result, line=2.0, simple=simple).level == "good"


@pytest.mark.parametrize("rival, center, level", [
    ("current", 3.0, "good"), ("current", 0.2, "bad"),
    ("simple", 3.0, "unclear"), ("simple", 0.2, "bad"),
])
def test_without_line(rival: str, center: float, level: str) -> None:
    """
    線が無いときは, 今のやり方, 簡単なやり方の順に比べることを確かめる関数

    Parameters
    ----------
    rival: str
        比べる相手の引数の名前
    center: float
        相手の数の中心
    level: str
        答えの色

    Returns
    ----------
    None
    """
    values = [center + (0.6 if index % 2 else -0.6) for index in range(40)]
    result = result_of(around(1.0))
    assert judge_usable(result, **{rival: result_of(values)}).level == level
    assert judge_usable(result).level == "unknown"


def test_guards() -> None:
    """
    守る線をはっきり越えていれば, 主な項目が良くても使えないとすることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    levels = {}
    for line in (0.5, 1.0, 2.0):
        guards = [{"name": "mae", "better": "lower", "line": line}]
        result = result_of(around(1.0), guards=guards)
        levels[line] = judge_usable(result, line=5.0).level
    assert levels == {0.5: "bad", 1.0: "unknown", 2.0: "good"}


def test_same_needs_margin() -> None:
    """
    気にしない差の範囲があるときだけ「差が無い」と言うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = result_of(around(1.0))
    second = result_of([value + (0.1 if index % 4 < 2 else -0.1)
                        for index, value in enumerate(around(1.0))])
    assert judge_choice(first, second) == "unknown"
    assert judge_choice(first, second, margin=0.01) == "unknown"
    assert judge_choice(first, second, margin=0.2) == "same"


def test_clear_gap_without_spread() -> None:
    """
    全ての件で片方だけが当たったときに, 差があると言えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    hits = result_of([1.0] * 30, "accuracy", "higher")
    misses = result_of([0.0] * 30, "accuracy", "higher")
    assert judge_choice(hits, misses) == "first"
    assert judge_choice(hits, hits, margin=0.2) == "same"
    assert judge_choice(hits, hits, margin=0.05) == "unknown"


@pytest.mark.parametrize("items", [
    [{"id": "a", "values": {"mae": [1, 1]}},
     {"id": "a", "values": {"mae": [2, 1]}}],
    [{"values": {"mae": [1, 1]}}],
    [{"id": "a", "values": {"mae": [float("inf"), 1]}}],
    [{"id": "a", "values": {"mae": [1, -1]}}],
    [{"id": "a", "values": {"mae": 1}}],
])
def test_broken_items(items: list[dict]) -> None:
    """
    形の違う 1 件ごとの数を断ることを確かめる関数

    Parameters
    ----------
    items: list[dict]
        1 件ごとの数

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "mae", "better": "lower"}}
    with pytest.raises(ValueError):
        measured(evaluation, {}, items, "件", "2026-01-01T00:00:00")


def test_result_is_json() -> None:
    """
    測った結果を JSON にして読み直しても, 同じ答えになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of(around(1.0))
    copied = json.loads(json.dumps(result, allow_nan=False))
    assert copied == result
    assert judge_usable(copied, line=2.0) == judge_usable(result, line=2.0)


def test_labels_cover_levels() -> None:
    """
    答えの語が, 判定の色の全てにあることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(USABLE_NAMES) == set(LEVEL_NAMES)
