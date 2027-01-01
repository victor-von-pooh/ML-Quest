import copy
import json
import math
from typing import Optional

import pytest
from ml_quest import (
    USABLE_NAMES, difference, judge_choice, judge_usable, measured,
    summarize
)
from ml_quest.conclusion import (
    BEATS_CURRENT, BEHIND_CURRENT, IDENTICAL, MISSED, NOT_CHECKED, ONE_SIDED,
    REACHED, SET_MARGIN, SIMPLE_ABSENT, SIMPLE_BEATS_CURRENT, SIMPLE_NEAR,
    SIMPLE_NEAR_CURRENT, SIMPLE_REACHED, SIMPLE_UNCHECKED, SIMPLE_UNSURE,
    WIDE_DIFFERENCE, WIDE_GUARD, WIDE_LINE
)
from ml_quest.measurement import (
    FEW_ITEMS, MORE_ITEMS, NO_COMMON, NO_COUNTED, NO_GAP, NO_ITEMS, NO_SPREAD,
    SAME_GAP, beta_share, rate_ends, weighted_part
)
from ml_quest.verdict import LEVEL_NAMES, binomial_tails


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
        {"id": str(index),
         "groups": {} if groups is None else {"person": groups[index]},
         "values": {metric: [value, 1]}}
        for index, value in enumerate(values)
    ]

    return items


def result_of(
    values: list[float], metric: str = "mae", better: str = "lower",
    guards: Optional[list[dict]] = None,
    groups: Optional[list[str]] = None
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
        しきい値
    groups: Optional[list[str]] = None
        1 件ごとのまとまり

    Returns
    ----------
    result: dict
        測った結果
    """
    evaluation = {"id": "e1", "name": "評価", "method": "fixed",
                  "metric": {"name": metric, "better": better},
                  "guards": guards or []}
    result = measured(evaluation, {"name": "モデル"},
                      items_of(values, metric, groups), "件",
                      "2026-01-01T00:00:00", "abc")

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


def slow_around(center: float) -> list[float]:
    """
    中心から上下に 0.1 ずつ離れた値を, 2 件ごとに入れ替えて 40 件並べる関数

    around と組にすると, 1 件ごとの差がばらつく

    Parameters
    ----------
    center: float
        中心

    Returns
    ----------
    values: list[float]
        値
    """
    values = [center + (0.1 if index % 4 < 2 else -0.1)
              for index in range(40)]

    return values


def far_simple(result: dict) -> dict:
    """
    どの線にも届かない, 簡単なやり方の結果を作る関数

    Parameters
    ----------
    result: dict
        測った結果 (元は変えない)

    Returns
    ----------
    simple: dict
        主な項目の数だけを悪くした, 同じ評価の結果
    """
    simple = copy.deepcopy(result)
    main = simple["metrics"][0]
    worst = -1e9 if main["better"] == "higher" else 1e9
    main.update(value=worst, low=worst, high=worst)

    return simple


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
    found = summarize(items_of([1.0, 2.0, 3.0, 4.0, 5.0]), "mae", "ratio")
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
    assert summarize(items, "cer", "ratio").value == pytest.approx(0.25)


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
    found = summarize(items_of([0.0, 0.0, 0.0, 16.0], "rmse"), "rmse", "root")
    assert found.value == pytest.approx(2.0)
    assert 0 < found.low < 2.0 < found.high


def test_binary_error_is_not_rate() -> None:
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
    items = items_of([1.0, 1.0, 1.0, 0.0])
    assert summarize(items, "mae", "ratio").high > 1
    assert summarize(items, "mae", "rate").high <= 1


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
    alone = summarize(items_of(values), "mae", "ratio")
    grouped = summarize(items_of(values, groups=groups), "mae", "ratio")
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
    for result, level in ((few, "unknown"), (many, "good")):
        answer = judge_usable(result, line=0.9, simple=far_simple(result))
        assert answer.level == level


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
    gap = difference(first, second, "mae", "ratio")
    assert gap.value == pytest.approx(-1.05)
    assert gap.high < 0
    assert first["metrics"][0]["high"] > second["metrics"][0]["low"]
    assert judge_choice(first, second).answer == "first"
    assert judge_choice(second, first).answer == "second"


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
    assert difference(first, second, "mae", "ratio").count == 38
    second["items"] = []
    assert difference(first, second, "mae", "ratio").reason == NO_COMMON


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
        lambda: difference(first, second, "mae", "ratio"),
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
    result = result_of(around(1.0))
    answer = judge_usable(result, line=line, simple=far_simple(result))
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
    simple = far_simple(result)
    assert judge_usable(result, line=5.0, simple=simple).level == "good"
    assert judge_usable(result, line=15.0, simple=simple).level == "bad"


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


@pytest.mark.parametrize("better", ["lower", "higher"])
def test_simple_way_near_line(better: str) -> None:
    """
    簡単なやり方の値が足りていれば, 幅が広くて言い切れなくても条件付きにする
    ことを確かめる関数

    幅で答えを決めると, 件が少なくて幅が広いほど良い答えになってしまうため

    Parameters
    ----------
    better: str
        指標の向き

    Returns
    ----------
    None
    """
    sign = 1.0 if better == "lower" else -1.0
    result, current = (
        result_of([sign * value for value in values], better=better)
        for values in (around(1.0), slow_around(3.0))
    )
    for center, level, on_line, on_current in (
        (1.5, "unclear", ([REACHED, SIMPLE_REACHED], []),
         ([BEATS_CURRENT, SIMPLE_BEATS_CURRENT], [])),
        (2.9, "unclear", ([REACHED, SIMPLE_NEAR], []),
         ([BEATS_CURRENT, SIMPLE_NEAR_CURRENT], [])),
        (3.1, "good", ([REACHED], [SIMPLE_UNSURE]),
         ([BEATS_CURRENT], [SIMPLE_UNSURE])),
        (4.5, "good", ([REACHED], []), ([BEATS_CURRENT], []))
    ):
        # 1 件ごとの差が大きくて, 3.0 をまたぐ幅になる
        simple = result_of([
            sign * (center + (index % 4 - 1.5) * 0.6) for index in range(40)
        ], better=better)
        answer = judge_usable(result, line=sign * 3.0, simple=simple)
        assert (answer.level, (answer.reasons, answer.limits)) == (
            level, on_line
        )
        answer = judge_usable(result, current=current, simple=simple)
        assert (answer.level, (answer.reasons, answer.limits)) == (
            level, on_current
        )


def test_simple_way_just_on_line() -> None:
    """
    簡単なやり方の値が線とちょうど同じなら, 届いたとして条件付きにすることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result, simple = result_of(around(1.0)), result_of(around(2.0))
    answer = judge_usable(result, line=2.0, simple=simple)
    assert (answer.level, answer.reasons) == (
        "unclear", [REACHED, SIMPLE_NEAR]
    )


def test_simple_way_without_counts() -> None:
    """
    簡単なやり方で数えられる件が無ければ, 答えを変えずに限界に書くことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result, current = result_of(around(1.0)), result_of(slow_around(3.0))
    simple = copy.deepcopy(result)
    for item in simple["items"]:
        item["values"] = {"mae": [0.0, 0.0]}
    simple["metrics"][0].update(
        value=None, low=None, high=None, reason=NO_COUNTED
    )
    for answer in (judge_usable(result, line=2.0, simple=simple),
                   judge_usable(result, current=current, simple=simple)):
        assert (answer.level, answer.limits) == ("good", [SIMPLE_UNSURE])


def test_simple_way_same_as_current() -> None:
    """
    今のやり方が簡単なやり方そのものなら, それより良いモデルを条件付きにしない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result, current = result_of(around(1.0)), result_of(slow_around(3.0))
    answer = judge_usable(result, current=current, simple=current)
    assert (answer.level, answer.limits) == ("good", [SIMPLE_UNSURE])


def test_line_without_simple_way() -> None:
    """
    簡単なやり方を測れていなければ, 線に届いても条件付きにとどめ, その理由を
    書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of(around(1.0))
    answer = judge_usable(result, line=2.0)
    assert (answer.level, answer.reasons) == (
        "unclear", [REACHED, SIMPLE_UNCHECKED]
    )

    # 今のやり方があっても, 線で答えるので同じ
    current = result_of([3.0 + index % 3 for index in range(40)])
    assert judge_usable(result, line=2.0, current=current) == answer

    # 線に届いていなければ, 簡単なやり方は関わらない
    missed = judge_usable(result, line=0.2)
    assert (missed.level, missed.reasons) == ("bad", [MISSED])
    assert judge_usable(result, line=1.0).reasons == []


def test_line_behind_current() -> None:
    """
    線に届いていて, 今のやり方のほうがはっきり良いときは, 答えを変えずに
    限界に書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of(around(1.0))
    ahead = result_of([0.2 + index % 3 * 0.1 for index in range(40)])
    behind = result_of([3.0 + index % 3 for index in range(40)])
    close = result_of([1.0 + (index % 4 < 2) * 0.1 for index in range(40)])
    simple, near = far_simple(result), result_of(around(1.5))
    for current, limits in (
        (ahead, [BEHIND_CURRENT]), (behind, []), (close, []), (None, [])
    ):
        answer = judge_usable(result, 2.0, current, simple)
        assert (answer.level, answer.limits) == ("good", limits)

    # 条件付きの答えにも書き, 届いていない答えには書かない
    for level, line, rival, limits in (
        ("unclear", 2.0, None, [BEHIND_CURRENT]),
        ("unclear", 2.0, near, [BEHIND_CURRENT]),
        ("bad", 0.2, simple, []), ("unknown", 1.0, simple, []),
    ):
        answer = judge_usable(result, line, ahead, rival)
        assert (answer.level, answer.limits) == (level, limits)
    assert judge_usable(result, 2.0, ahead, near).reasons == [
        REACHED, SIMPLE_REACHED
    ]

    # 大きいほど良い項目でも, 良い悪いを取り違えない
    hits = [float(index % 10 != 0) for index in range(200)]
    misses = [float(index % 10 > 3) for index in range(200)]
    low, high = (result_of(values, "accuracy", "higher")
                 for values in (misses, hits))
    for model, current, limits in ((low, high, [BEHIND_CURRENT]),
                                   (high, low, [])):
        answer = judge_usable(model, 0.3, current, far_simple(model))
        assert (answer.level, answer.limits) == ("good", limits)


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
    しきい値をはっきり越えていれば, 主な項目が良くても使えないとすることを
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
        levels[line] = judge_usable(result, line=5.0,
                                    simple=far_simple(result)).level
    assert levels == {0.5: "bad", 1.0: "unknown", 2.0: "good"}


def few_text(count: int, guard: str = "") -> str:
    """
    件が少ないことを知らせる, 答えの限界の文を作る関数

    Parameters
    ----------
    count: int
        数えた件の数
    guard: str = ""
        件が少ないしきい値の名前 (主な項目なら空)

    Returns
    ----------
    text: str
        限界の文
    """
    place = f"しきい値 ({guard}) を" if guard else ""
    text = (f"{place}数えた件が {count} 件と少ないので、90% 信頼区間は目安です。"
            "言い切るには 30 件以上必要です。")

    return text


@pytest.mark.parametrize("metric", ["mae", "rmse"])
@pytest.mark.parametrize("count, level", [
    (2, "unclear"), (12, "unclear"), (29, "unclear"), (30, "good"),
])
def test_few_items_are_conditional(
    metric: str, count: int, level: str
) -> None:
    """
    誤差の平均が線に届いても, 件が 30 件より少なければ条件付きにとどめ,
    件の数を限界に書くことを確かめる関数

    Parameters
    ----------
    metric: str
        指標の名前
    count: int
        件の数
    level: str
        答え

    Returns
    ----------
    None
    """
    limits = [few_text(count)] if level == "unclear" else []
    result = result_of(around(1.0, count), metric)
    simple = far_simple(result)
    answer = judge_usable(result, line=50.0, simple=simple)
    assert (answer.level, answer.limits) == (level, limits)
    assert answer.reasons == [REACHED]

    # 今のやり方と比べたときも同じ
    current = result_of([value + 9 + index % 3 for index, value
                         in enumerate(around(1.0, count))], metric)
    answer = judge_usable(result, current=current)
    assert (answer.level, answer.limits) == (
        level, [SIMPLE_ABSENT, *limits]
    )
    assert answer.reasons == [BEATS_CURRENT]


def test_few_items_keep_other_answers() -> None:
    """
    件が少なくても, 使えない, まだ分からない, もともと条件付きの答えは文も
    変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result, close = result_of(around(1.0, 12)), result_of(around(1.1, 12))
    far = result_of([value + 9 + index % 3
                     for index, value in enumerate(around(1.0, 12))])
    answers = [
        judge_usable(result, line=0.2), judge_usable(result, line=1.0),
        judge_usable(result, line=50.0, simple=close),
        judge_usable(result, simple=far)
    ]
    assert [answer.level for answer in answers] == [
        "bad", "unknown", "unclear", "unclear"
    ]
    assert all(answer.limits == [] for answer in answers)


def test_few_rates_are_unchanged() -> None:
    """
    割合は件が少ないほど幅を広く取るので, 件の数だけでは答えを変えない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    hits = result_of([1.0] * 12, "accuracy", "higher")
    misses = result_of([0.0] * 12, "accuracy", "higher")
    for answer, limits in (
        (judge_usable(hits, line=0.5, simple=misses), []),
        (judge_usable(hits, current=misses), [SIMPLE_ABSENT]),
    ):
        assert (answer.level, answer.limits) == ("good", limits)
    choice = judge_choice(hits, misses)
    assert (choice.answer, choice.limits) == ("first", [])


def test_few_groups_are_conditional() -> None:
    """
    件が多くても, まとまりが 30 より少なければ条件付きにとどめ, まとまりの
    数を限界に書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    answers = {}
    for kinds in (12, 30):
        groups = [str(index // 2 % kinds) for index in range(120)]
        values = [value + index // 2 % kinds % 3
                  for index, value in enumerate(around(1.0, 120))]
        result = result_of(values, groups=groups)
        answers[kinds] = judge_usable(result, line=50.0,
                                      simple=far_simple(result))
    assert (answers[30].level, answers[30].limits) == ("good", [])
    assert answers[12].level == "unclear"
    assert answers[12].limits == [
        "数えた件のまとまりが 12 個と少ないので、90% 信頼区間は目安です。"
        "言い切るにはまとまりが 30 個以上必要です。"
    ]


def test_few_common_items_are_conditional() -> None:
    """
    今のやり方と比べたときは, 両方で測れた件の数で決めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of(around(1.0))
    current = result_of([value + 9 + index % 3
                         for index, value in enumerate(around(1.0))])
    current["items"] = current["items"][:20]
    answer = judge_usable(result, current=current)
    assert (answer.level, answer.limits) == (
        "unclear", [SIMPLE_ABSENT, few_text(20)]
    )

    # 線と比べるなら, 今のやり方で測れた件の数は関わらない
    answer = judge_usable(result, 50.0, current, far_simple(result))
    assert (answer.level, answer.limits) == ("good", [])


@pytest.mark.parametrize("name, counts, level, told, guarded", [
    ("accuracy", (12, 12), "unclear", 12, True),
    ("accuracy", (40, 40), "good", 0, False),
    ("accuracy", (40, 20), "unclear", 20, True),
    ("mae", (29, 20), "unclear", 20, True),
    # 主な項目と同じ数なら, 主な項目の文にする
    ("mae", (20, 20), "unclear", 20, False),
])
def test_few_guard_items_are_conditional(
    name: str, counts: tuple[int, int], level: str, told: int, guarded: bool
) -> None:
    """
    しきい値を数えた件が少ないときも条件付きにとどめ, 最も少ない件の数を
    1 つだけ書き, それがしきい値なら項目の名前も書くことを確かめる関数

    Parameters
    ----------
    name: str
        主な項目の名前
    counts: tuple[int, int]
        主な項目を測れた件の数と, しきい値を測れた件の数
    level: str
        答え
    told: int
        限界に書く件の数 (0 なら書かない)
    guarded: bool
        しきい値の名前を書くか

    Returns
    ----------
    None
    """
    main, guard = counts
    better = "higher" if name == "accuracy" else "lower"
    evaluation = {"method": "fixed",
                  "metric": {"name": name, "better": better},
                  "guards": [{"name": "rmse", "better": "lower",
                              "line": 50.0}]}
    items = [{"id": str(index), "values": {
        name: [1.0 + (index % 2) * (name == "mae"), 1],
        "rmse": [value, 1] if index < guard else None
    }} for index, value in enumerate(around(1.0, main))]
    result = measured(evaluation, {}, items, "件", "2026-01-01T00:00:00",
                      "abc")
    line = 0.5 if name == "accuracy" else 50.0
    answer = judge_usable(result, line=line, simple=far_simple(result))
    assert answer.level == level
    assert answer.limits == (
        [few_text(told, "RMSE" if guarded else "")] if told else []
    )


def test_few_items_limit_choice() -> None:
    """
    「どれにするか」は, 件が少なくても答えを変えずに限界の文だけを足す
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    limits = {}
    for count in (29, 30):
        first = result_of(around(1.0, count))
        second = result_of([value + 9 + index % 3 for index, value
                            in enumerate(around(1.0, count))])
        near = result_of([value + 0.01 * (index % 3) for index, value
                          in enumerate(around(1.0, count))])
        choices = [judge_choice(first, second), judge_choice(second, first),
                   judge_choice(first, near, margin=0.5)]
        assert [choice.answer for choice in choices] == [
            "first", "second", "same"
        ]
        limits[count] = [choice.limits for choice in choices]

        # 答えが出ていなければ足さない
        swapped = result_of(around(1.0, count + 1)[1:])
        unknown = judge_choice(first, swapped)
        assert (unknown.answer, unknown.limits) == ("unknown", [])
    assert limits == {29: [[few_text(29)]] * 3, 30: [[]] * 3}


def test_few_guard_items_limit_choice() -> None:
    """
    もう一方がしきい値を守れていないので選んだときも, 選んだ候補のしきい値を
    数えた件が少なければ, 項目の名前の付いた限界の文を足すことを確かめる関数
    (選ばなかった候補の件の数は関わらない)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "accuracy", "better": "higher"},
                  "guards": [{"name": "mae", "better": "lower",
                              "line": 5.0}]}
    results = [measured(evaluation, {}, [
        {"id": str(index), "values": {"accuracy": [1, 1], "mae": [value, 1]}}
        for index, value in enumerate(around(center, count))
    ], "件", "2026-01-01T00:00:00", "abc")
        for center, count in ((1.0, 12), (90.0, 40), (1.1, 12), (1.0, 40),
                              (90.0, 12))]
    alone = ONE_SIDED.format(count=28, unit="件")
    choice = judge_choice(results[0], results[1])
    few = few_text(12, "MAE")
    assert (choice.answer, choice.limits) == ("first", [alone, few])
    choice = judge_choice(results[1], results[0])
    assert (choice.answer, choice.limits) == ("second", [alone, few])

    choice = judge_choice(results[3], results[4])
    assert (choice.answer, choice.limits) == ("first", [alone])

    # しきい値を守れている 2 つから選んだときも同じ
    third = results[2]
    for item in third["items"]:
        item["values"]["accuracy"] = [0.0, 1.0]
    choice = judge_choice(results[0], third)
    assert (choice.answer, choice.limits) == ("first", [few])


def test_guards_limit_choice() -> None:
    """
    しきい値を守れていない候補は, 主な項目が良くても選ばないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    results = []
    for main, square in ((1.0, 100.0), (3.0, 1.0)):
        guard = {"name": "rmse", "better": "lower", "line": 5.0}
        evaluation = {"method": "fixed", "guards": [guard],
                      "metric": {"name": "mae", "better": "lower"}}
        items = [{"id": str(index), "values": {
            "mae": [value + index % 3 * main, 1],
            "rmse": [square + index % 2, 1]
        }} for index, value in enumerate(around(main))]
        results.append(measured(evaluation, {}, items, "件",
                                "2026-01-01T00:00:00", "abc"))
    assert judge_usable(results[0], line=5.0).level == "bad"
    choice = judge_choice(*results)
    assert choice.answer == "second"
    assert "RMSE" in choice.reasons[0]
    assert choice.gap.high < 0
    assert judge_choice(results[0], results[0]).answer == "neither"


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
    assert judge_choice(first, second).answer == "unknown"
    assert judge_choice(first, second, margin=0.01).answer == "unknown"
    assert judge_choice(first, second, margin=0.2).answer == "same"


@pytest.mark.parametrize("count, answer", [
    (2, "unknown"), (4, "unknown"), (5, "first"), (30, "first"),
])
def test_one_sided_hits(count: int, answer: str) -> None:
    """
    片方だけが当たり続けたとき, 符号検定と同じ件数から言い切ることを確かめる
    関数

    Parameters
    ----------
    count: int
        件の数
    answer: str
        答え

    Returns
    ----------
    None
    """
    hits = result_of([1.0] * count, "accuracy", "higher")
    misses = result_of([0.0] * count, "accuracy", "higher")
    assert judge_choice(hits, misses).answer == answer
    assert (judge_usable(hits, current=misses).level == "good") == (
        answer == "first"
    )


def test_one_mismatch_widens_gap() -> None:
    """
    食い違いが 1 件増えたときに, 差の幅が狭くならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    hits = result_of([1.0] * 100, "accuracy", "higher")
    lost = result_of([0.0] + [1.0] * 99, "accuracy", "higher")
    same = difference(hits, hits, "accuracy", "rate")
    gap = difference(hits, lost, "accuracy", "rate")
    assert 0.02 < same.high < 0.04
    assert gap.high > same.high
    assert gap.low <= 0


@pytest.mark.parametrize("value", [0.1, 0.3, 0.7, 1.1])
@pytest.mark.parametrize("count", [2, 3, 7, 29])
def test_rounding_is_not_spread(value: float, count: int) -> None:
    """
    丸め誤差だけのばらつきで言い切らないことを確かめる関数

    Parameters
    ----------
    value: float
        全ての件の数
    count: int
        件の数

    Returns
    ----------
    None
    """
    flat = result_of([value] * count)
    assert judge_usable(flat, line=10.0).missing == [NO_SPREAD]
    base = [index * 0.37 for index in range(count)]
    first = result_of(base)
    second = result_of([item + value for item in base])
    assert judge_choice(first, second, 0.0).missing == [SAME_GAP]
    assert judge_choice(first, first, 0.0).missing == [NO_GAP]


@pytest.mark.parametrize("text", [
    WIDE_LINE, WIDE_GUARD, WIDE_DIFFERENCE, NO_GAP
])
def test_more_items_is_not_a_promise(text: str) -> None:
    """
    件数を増やせば必ず言い切れるとは書かないことを確かめる関数

    Parameters
    ----------
    text: str
        件数を増やすよう勧める画面の文

    Returns
    ----------
    None
    """
    assert text.endswith("。" + MORE_ITEMS)
    assert MORE_ITEMS.endswith("ことがあります。")
    assert "はっきりします" not in text


def test_rate_ends_match_binomial() -> None:
    """
    割合の幅の端で, 二項分布の片側の確率が 5% になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert beta_share(0.3, 2.0, 5.0) == pytest.approx(0.579825)
    for hits, count in ((1, 5), (19, 20), (30, 100), (970, 1000)):
        low, high = rate_ends(hits / count, count)
        assert binomial_tails(hits, count, low)[0] == pytest.approx(0.05)
        assert binomial_tails(hits, count, high)[1] == pytest.approx(0.05)


@pytest.mark.parametrize("count", [2, 17, 22, 27, 30, 500])
def test_perfect_rate_reaches_no_further(count: int) -> None:
    """
    全て当たりの割合で, 上の端が 1 ちょうどになることを確かめる関数

    Parameters
    ----------
    count: int
        件の数

    Returns
    ----------
    None
    """
    hits = result_of([1.0] * count, "accuracy", "higher")
    assert hits["metrics"][0]["high"] == 1.0
    assert judge_usable(hits, line=1.0).level == "unknown"
    misses = result_of([0.0] * count, "accuracy", "lower")
    assert misses["metrics"][0]["low"] == 0.0
    assert judge_usable(misses, line=0.0).level == "unknown"


def test_empty_items_are_not_counted() -> None:
    """
    分母が 0 の件を足しても, 幅が変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    items = items_of([1.0] * 29 + [0.0], "recall_at_k")
    empty = [{"id": f"empty{index}", "values": {"recall_at_k": [0, 0]}}
             for index in range(100)]
    assert summarize(items + empty, "recall_at_k", "rate") == summarize(
        items, "recall_at_k", "rate"
    )


def test_unknown_name_with_form() -> None:
    """
    表に無い名前の割合が, 種類を書けば割合として, 書かなくても狭すぎない
    幅で数えられることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    items = items_of([1.0] * 19 + [0.0], "win_rate")
    known = summarize(items, "win_rate", "rate")
    guessed = summarize(items, "win_rate", "ratio")
    assert known.low < 0.85 and guessed.low <= known.low


def test_binary_square_errors() -> None:
    """
    2 乗の誤差が全て 0 か 1 でも, RMSE の差の幅が差を含むことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = result_of([1.0] * 10 + [0.0] * 990, "rmse")
    second = result_of([1.0] * 40 + [0.0] * 960, "rmse")
    choice = judge_choice(first, second, margin=0.05)
    assert choice.gap.value == pytest.approx(-0.1)
    assert choice.gap.low < -0.1 < choice.gap.high
    assert choice.answer == "first"


@pytest.mark.parametrize("scale", [1.0, 10000.0])
def test_fraction_rates(scale: float) -> None:
    """
    1 件の値が小数の割合を, 分母の書き方によらず同じ幅で数えることを確かめる
    関数

    Parameters
    ----------
    scale: float
        1 件の分母

    Returns
    ----------
    None
    """
    values = [0.78 + index % 5 * 0.005 for index in range(30)]
    items = [{"id": str(index), "values": {"iou": [value * scale, scale]}}
             for index, value in enumerate(values)]
    found = summarize(items, "iou", "rate")
    assert (found.low, found.high) == pytest.approx((0.7878, 0.7922),
                                                    abs=2e-4)
    pair = [{"id": str(index), "values": {"iou": [0.9 * scale, scale]}}
            for index in range(2)]
    assert summarize(pair, "iou", "rate").reason == NO_SPREAD


@pytest.mark.parametrize("count", [5, 7, 20, 1000])
@pytest.mark.parametrize("square", [1.0, 4.0])
def test_one_bad_item_is_not_clear(count: int, square: float) -> None:
    """
    1 件外しただけの相手に, RMSE の差があると言い切らないことを確かめる関数

    Parameters
    ----------
    count: int
        件の数
    square: float
        外した 1 件の 2 乗の誤差

    Returns
    ----------
    None
    """
    perfect = result_of([0.0] * count, "rmse")
    missed = result_of([square] + [0.0] * (count - 1), "rmse")
    choice = judge_choice(perfect, missed)
    assert choice.answer == "unknown"
    assert choice.gap.value == pytest.approx(-math.sqrt(square / count))


@pytest.mark.parametrize("missed", [4, 5, 6])
def test_equal_rmse_keeps_width(missed: int) -> None:
    """
    2 つの RMSE がちょうど同じでも, 差の幅が狭くならないことを確かめる関数

    Parameters
    ----------
    missed: int
        2 つ目の結果が外した件の数 (1 つ目は別の 5 件を外す)

    Returns
    ----------
    None
    """
    first = result_of([1.0] * 5 + [0.0] * 95, "rmse")
    second = result_of([0.0] * (100 - missed) + [1.0] * missed, "rmse")
    choice = judge_choice(first, second, margin=0.06)
    assert choice.answer == "unknown"
    assert choice.gap.high - choice.gap.low == pytest.approx(0.237, abs=2e-3)


@pytest.mark.parametrize("missed", [0, 1, 2])
def test_mixed_denominators_keep_width(missed: int) -> None:
    """
    正解が 2 つある件が 1 件混ざっても, 差の幅が狭くならないことを確かめる
    関数

    Parameters
    ----------
    missed: int
        2 つ目の結果だけが外した件の数

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "recall_at_k", "better": "higher"}}
    results = []
    for lost in (0, missed):
        items = [{"id": str(index), "values": {
            "recall_at_k": [2, 2] if index == 0 else [int(index > lost), 1]
        }} for index in range(100)]
        results.append(measured(evaluation, {}, items, "件",
                                "2026-01-01T00:00:00", "abc"))
    choice = judge_choice(*results, margin=0.0299)
    assert choice.gap.high >= 0.0295 + missed / 101 * 0.9
    assert (choice.answer == "same") == (missed == 0)


@pytest.mark.parametrize("count", [2, 4, 30])
def test_constant_fraction_gap(count: int) -> None:
    """
    小数の割合の差が全ての件で同じとき, 幅の無い差で言い切らないことを
    確かめる関数

    Parameters
    ----------
    count: int
        件の数

    Returns
    ----------
    None
    """
    first = result_of([0.9] * count, "iou", "higher")
    second = result_of([0.8] * count, "iou", "higher")
    assert judge_choice(first, second, 0.01).missing == [SAME_GAP]


def test_fraction_rate_gap() -> None:
    """
    小数の割合の小さくてもはっきりした差を, 見分けられることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = result_of([0.8 + index % 3 * 0.01 for index in range(30)],
                      "iou", "higher")
    second = result_of([0.75 + index % 4 * 0.01 for index in range(30)],
                       "iou", "higher")
    choice = judge_choice(first, second)
    assert choice.answer == "first"
    assert choice.gap.high - choice.gap.low < 0.02


def test_rate_just_over_one() -> None:
    """
    小数の計算で 1 をわずかに超えた割合を 1 として受け, 大きく超えたら断る
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of([1.0000000000000002, 0.9], "ndcg_at_k", "higher")
    assert result["items"][0]["values"]["ndcg_at_k"] == [1.0, 1.0]
    with pytest.raises(ValueError, match="割合"):
        result_of([1.1, 0.9], "ndcg_at_k", "higher")


def test_identical_results() -> None:
    """
    出力が全く同じ 2 つの結果は, 件が十分にあり, 気にしない差の範囲が
    決まっているときだけ「差が無い」とすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    many, few = result_of(around(1.0)), result_of(around(1.0, 10))
    choice = judge_choice(many, many, margin=0.1)
    assert (choice.answer, choice.reasons) == ("same", [IDENTICAL])
    assert choice.limits == [
        "40 件では、まれな違いは見つからないことがあります。"
    ]
    choice = judge_choice(many, many)
    assert (choice.answer, choice.missing) == ("unknown", [SET_MARGIN])
    assert judge_choice(few, few, margin=0.1).answer == "unknown"


def test_unmeasured_candidate() -> None:
    """
    もう一方がしきい値を守れていなくても, 主な項目を測れていない候補を選ばない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    results = []
    for main, square in ((1.0, 100.0), (None, 1.0)):
        guard = {"name": "rmse", "better": "lower", "line": 5.0}
        evaluation = {"method": "fixed", "guards": [guard],
                      "metric": {"name": "mae", "better": "lower"}}
        items = [{"id": str(index), "values": {
            "mae": None if main is None else [main + index % 3, 1],
            "rmse": [square + index % 2, 1]
        }} for index in range(40)]
        results.append(measured(evaluation, {}, items, "件",
                                "2026-01-01T00:00:00", "abc"))
    choice = judge_choice(*results)
    assert (choice.answer, choice.missing) == ("unknown", [NO_ITEMS])


def test_unknown_group_is_alone() -> None:
    """
    まとまりの値が無い件を, 1 つのまとまりにしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "mae", "better": "lower"}}
    items = [{"id": str(index), "groups": {"person": None},
              "values": {"mae": [index, 1]}} for index in range(5)]
    result = measured(evaluation, {}, items, "件", "2026-01-01T00:00:00",
                      "abc")
    assert result["metrics"][0]["groups"] == 5


def test_grouped_rate() -> None:
    """
    まとまりのある割合は, 件の数でなくまとまりの数に合わせた幅になることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    people = [str(index // 5) for index in range(100)]
    hits = items_of([1.0] * 100, "accuracy", people)
    assert summarize(hits, "accuracy", "rate").low == pytest.approx(
        0.05 ** (1 / 20)
    )
    mixed = [1.0 if index // 5 % 4 else 0.0 for index in range(100)]
    grouped = summarize(items_of(mixed, "accuracy", people), "accuracy",
                        "rate")
    alone = summarize(items_of(mixed, "accuracy"), "accuracy", "rate")
    assert grouped.low < alone.low < 0.75 < alone.high < grouped.high


def test_groups_must_agree() -> None:
    """
    まとまりは片方に付いていれば使い, 食い違えば断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    people = [str(index // 4) for index in range(40)]
    plain = result_of(around(1.0))
    grouped = result_of([value + index % 3 for index, value in
                         enumerate(around(1.0))], groups=people)
    one = difference(plain, grouped, "mae", "ratio")
    other = difference(grouped, plain, "mae", "ratio")
    assert one.groups == other.groups == 10
    assert one.low == pytest.approx(-other.high)
    swapped = result_of(around(1.0), groups=people[::-1])
    with pytest.raises(ValueError, match="まとまり"):
        difference(grouped, swapped, "mae", "ratio")


def test_other_data_is_refused() -> None:
    """
    同じ評価でもデータの中身が違う結果と, 読めない形の結果を断ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first, second = result_of(around(1.0)), result_of(around(1.0))
    second["data_version"] = "xyz"
    with pytest.raises(ValueError, match="データの中身"):
        judge_choice(first, second)
    first["format_version"] = 99
    with pytest.raises(ValueError, match="バージョン"):
        judge_usable(first, line=3.0)


def test_simple_way_with_current() -> None:
    """
    線の代わりに今のやり方と比べるときも, 簡単なやり方を見ることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    result = result_of(around(1.0))
    current = result_of([3.0 + index % 3 for index in range(40)])
    low = result_of([0.2 + index % 3 * 0.1 for index in range(40)])
    high = result_of([9.0 + index % 5 for index in range(40)])
    assert judge_usable(result, current=current, simple=low).level == (
        "unclear"
    )
    answer = judge_usable(result, current=current, simple=high)
    assert (answer.level, answer.limits) == ("good", [])
    # 全ての件が同じ数で幅が出なくても, 値で比べる
    for flat, level, limits in (
        (1.0, "unclear", []), (2.5, "good", [SIMPLE_UNSURE])
    ):
        answer = judge_usable(result, line=2.0, simple=result_of([flat] * 40))
        assert (answer.level, answer.limits) == (level, limits)


def test_left_out_is_told() -> None:
    """
    数えなかった件が, 答えの限界に出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "mae", "better": "lower"}}
    result = measured(
        evaluation, {}, items_of(around(1.0)), "件", "2026-01-01T00:00:00",
        "abc", {"failed": 960, "learned": 5}
    )
    answer = judge_usable(result, line=2.0, simple=far_simple(result))
    assert answer.level == "good"
    assert answer.limits == ["予測できなかった件が 960 件あり、数に入れていません。"]
    fewer = result_of(around(1.0, 30))
    choice = judge_choice(result, fewer)
    assert "10 件" in choice.limits[-1]


@pytest.mark.parametrize("items", [
    [{"id": "a", "values": {"mae": [1, 1]}},
     {"id": "a", "values": {"mae": [2, 1]}}],
    [{"values": {"mae": [1, 1]}}],
    [{"id": "a", "values": {"mae": [float("inf"), 1]}}],
    [{"id": "a", "values": {"mae": [1, -1]}}],
    [{"id": "a", "values": {"mae": 1}}],
    [{"id": "a", "values": {"mae": [1, 1]}, "rater": "b"}],
    [{"id": "a", "values": {"mae": [1, 1]},
      "groups": {"rater": "b", "day": "c"}}],
    [{"id": "a", "values": {"mae": [1, 1]}, "groups": {"rater": "b"}},
     {"id": "b", "values": {"mae": [1, 1]}, "groups": {"day": "c"}}],
    [{"id": "a", "values": {"mae": [1, 1]}, "at": 20260101}],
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
        measured(evaluation, {}, items, "件", "2026-01-01T00:00:00", "abc")


@pytest.mark.parametrize("metric", ["accuracy", "rmse"])
def test_numerator_without_denominator(metric: str) -> None:
    """
    割合と平方根の指標では, 分母が 0 で分子だけがある件を断ることを確かめる
    関数

    Parameters
    ----------
    metric: str
        指標の名前

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": metric, "better": "lower"}}
    with pytest.raises(ValueError, match="分母が 0"):
        measured(evaluation, {}, [{"id": "a", "values": {metric: [1, 0]}}],
                 "件", "2026-01-01T00:00:00", "abc")


def ratio_result(
    pairs: list[Optional[list[float]]], metric: str = "precision",
    better: str = "higher"
) -> dict:
    """
    件ごとの分子と分母を渡して, 測った結果を作る関数

    Parameters
    ----------
    pairs: list[Optional[list[float]]]
        件ごとの [分子, 分母]. 測れなかった件は None
    metric: str = "precision"
        主な項目の名前
    better: str = "higher"
        主な項目の向き

    Returns
    ----------
    result: dict
        測った結果
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": metric, "better": better}}
    items = [{"id": str(index), "values": {metric: pair}}
             for index, pair in enumerate(pairs)]
    result = measured(evaluation, {}, items, "件", "2026-01-01T00:00:00",
                      "abc")

    return result


def test_precision_gap() -> None:
    """
    陽性と予測した件が 2 つの結果で違っても, 適合率の差が手計算と合い,
    数えるものの無い件を片方でしか測れなかった件とみなさないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 陽性は 0〜99. 1 つ目は 0〜99 と 100〜149 を, 2 つ目は 0〜79 と
    # 100〜104 を陽性と予測. 200〜299 はどちらも陽性と予測しない
    first = ratio_result([
        [float(index < 100), float(index < 150)] for index in range(300)
    ])
    second = ratio_result([
        [float(index < 80), float(index < 80 or 100 <= index < 105)]
        for index in range(300)
    ])
    assert first["metrics"][0]["form"] == "rate"
    gap = difference(first, second, "precision", "rate")
    assert gap.value == pytest.approx(100 / 150 - 80 / 85)
    assert gap.count == 150
    assert gap.low is not None and gap.high is not None
    assert gap.low < gap.value < gap.high < 0
    # 同じ件を測っているので, 別々に測ったときの幅より狭い
    one, two = (entry["metrics"][0] for entry in (first, second))
    apart = ((one["value"] - one["low"]) ** 2
             + (two["high"] - two["value"]) ** 2) ** 0.5
    assert gap.value - gap.low < apart * 0.95
    back = difference(second, first, "precision", "rate")
    assert back.low == pytest.approx(-gap.high)
    assert back.high == pytest.approx(-gap.low)
    choice = judge_choice(first, second)
    assert choice.answer == "second" and choice.limits == []

    # 片方だけが測れなかった件は, 差に使わず限界に書く
    third = ratio_result([
        None if index < 10 else
        [float(index < 80), float(index < 80 or 100 <= index < 105)]
        for index in range(300)
    ])
    choice = judge_choice(first, third)
    assert "10 件" in choice.limits[0]


def test_perfect_precision_keeps_width() -> None:
    """
    どちらの適合率も 1 でも, 数えた件の少なさの分だけ差の幅が出ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = ratio_result([[1.0, 1.0]] * 12 + [[0.0, 0.0]] * 30)
    second = ratio_result([[1.0, 1.0]] * 30 + [[0.0, 0.0]] * 12)
    gap = difference(first, second, "precision", "rate")
    assert gap.value == 0.0
    assert gap.low is not None and gap.high is not None
    assert gap.low < -0.1 and gap.high > 0.05


def nested_results(
    hits: int, count: int, more: int, extra: int, metric: str = "precision"
) -> tuple[dict, dict]:
    """
    1 つ目が数えた件を 2 つ目も全て数え, さらに別の件も数えた 2 つの結果を
    作る関数 (同じモデルのしきい値だけを変えた形)

    Parameters
    ----------
    hits: int
        両方で数えた件の当たり
    count: int
        両方で数えた件
    more: int
        2 つ目だけで数えた件の当たり
    extra: int
        2 つ目だけで数えた件
    metric: str = "precision"
        主な項目の名前

    Returns
    ----------
    results: tuple[dict, dict]
        1 つ目と 2 つ目
    """
    shared = [[float(index < hits), 1.0] for index in range(count)]
    added = [[float(index < more), 1.0] for index in range(extra)]
    results = (ratio_result(shared + [[0.0, 0.0]] * extra, metric),
               ratio_result(shared + added, metric))

    return results


@pytest.mark.parametrize("metric", ["precision", "ppv"])
def test_nested_precision_is_not_overclaimed(metric: str) -> None:
    """
    追加で数えた件が全て当たっただけでは, 片方が良いと言い切らないことを
    確かめる関数

    種類を書いていない名前 (ppv) でも, 当たり外れなら同じ幅になる

    Parameters
    ----------
    metric: str
        主な項目の名前

    Returns
    ----------
    None
    """
    # 9/10 と 39/40
    first, second = nested_results(9, 10, 30, 30, metric)
    choice = judge_choice(first, second)
    assert choice.answer == "unknown"
    assert choice.gap.value == pytest.approx(9 / 10 - 39 / 40)
    assert choice.gap.low == pytest.approx(-0.4160, abs=1e-4)
    assert choice.gap.high == pytest.approx(0.0304, abs=1e-4)

    # 追加の件がはっきり悪ければ言い切る
    first, second = nested_results(95, 100, 50, 100, metric)
    assert judge_choice(first, second).answer == "first"


def test_precision_gap_width_matches_spread() -> None:
    """
    件が多く, 部分ごとの当たりやすさが違うときの差の幅が, 件ごとの効き方の
    ばらつきから手で求めた幅と合うことを確かめる関数

    数える件の混ざり方が変わる分を入れないと, 3 割ほど狭くなる

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 両方で 200 件 (当たり 180), 2 つ目だけで 100 件 (当たり 30)
    first, second = nested_results(180, 200, 30, 100)
    gap = difference(first, second, "precision", "rate")
    rates = 180 / 200, 210 / 300
    assert gap.value == pytest.approx(rates[0] - rates[1])
    square = 0.0
    for hit, shared, count in ((1, True, 180), (0, True, 20),
                               (1, False, 30), (0, False, 70)):
        shift = (hit - rates[0]) / 200 * shared - (hit - rates[1]) / 300
        square += count * shift ** 2
    assert gap.low is not None and gap.high is not None
    assert (gap.high - gap.low) / 2 == pytest.approx(
        1.645 * math.sqrt(square), rel=0.08
    )


def test_overlapping_precision_width() -> None:
    """
    一部だけが重なり, 件数が左右で違うときの差の幅が, 件ごとの効き方の
    ばらつきから手で求めた幅と合うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # (1 つ目の当たり, 1 つ目で数えたか, 2 つ目の当たり, 数えたか, 件数).
    # 両方で数えた件の当たり外れも食い違う
    table = [(1, 1, 1, 1, 110), (1, 1, 0, 1, 40), (0, 1, 1, 1, 40),
             (0, 1, 0, 1, 10), (1, 1, 0, 0, 40), (0, 1, 0, 0, 80),
             (0, 0, 1, 1, 10), (0, 0, 0, 1, 20)]
    first = ratio_result([[float(row[0]), float(row[1])]
                          for row in table for _ in range(row[4])])
    second = ratio_result([[float(row[2]), float(row[3])]
                           for row in table for _ in range(row[4])])
    gap = difference(first, second, "precision", "rate")
    rates = 190 / 320, 160 / 230
    assert gap.value == pytest.approx(rates[0] - rates[1])
    square = sum(
        count * ((hit - rates[0]) * used / 320
                 - (other - rates[1]) * seen / 230) ** 2
        for hit, used, other, seen, count in table
    )
    assert gap.low is not None and gap.high is not None
    assert (gap.high - gap.low) / 2 == pytest.approx(
        1.645 * math.sqrt(square), rel=0.02
    )


@pytest.mark.parametrize("groups", [False, True])
def test_few_extra_items_keep_width(groups: bool) -> None:
    """
    2 つ目だけで数えた件が 2 件増えただけで, 差の幅が急に狭くならない
    ことを確かめる関数

    Parameters
    ----------
    groups: bool
        5 件ずつのまとまりにするか

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "precision", "better": "higher"}}

    def result_of(counted: int) -> dict:
        items = [
            {"id": str(index),
             "groups": {"店": str(index // 5)} if groups else {},
             "values": {"precision": [float(index % 10 != 0), 1.0]
                        if index < counted else [0.0, 0.0]}}
            for index in range(52)
        ]

        return measured(evaluation, {}, items, "件", "2026-01-01T00:00:00",
                        "abc")

    # 50 件ずつで同じ結果と, 2 つ目だけ 2 件多い (外れと当たり) 結果
    same = difference(result_of(50), result_of(50), "precision", "rate")
    more = judge_choice(result_of(50), result_of(52), margin=0.03)
    assert same.low is not None and same.high is not None
    assert more.gap.low is not None and more.gap.high is not None
    assert (more.gap.high - more.gap.low
            > (same.high - same.low) * (0.3 if groups else 0.6))
    assert more.answer == "unknown"


def test_clear_grouped_gap_is_told() -> None:
    """
    まとまりがあり, 1 つ目だけで数えた件が 1 件も無くても, はっきりした
    差は言い切ることを確かめる関数 (しきい値だけを変えた形)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 30 の店で 8 件ずつ. 両方で数えた件の 1 割弱が外れ. 2 つ目だけが店
    # ごとに 1 件多く数え, その 6 割が外れ
    evaluation = {"method": "fixed",
                  "metric": {"name": "precision", "better": "higher"}}
    results = []
    for extra in (False, True):
        items = []
        for shop in range(30):
            hits = [float((shop * 8 + index) % 13 != 0) for index in range(8)]
            values = [[hit, 1.0] for hit in hits]
            values.append([float(shop % 5 < 2), 1.0] if extra
                          else [0.0, 0.0])
            items += [{"id": f"{shop}-{index}", "groups": {"店": str(shop)},
                       "values": {"precision": value}}
                      for index, value in enumerate(values)]
        results.append(measured(evaluation, {}, items, "件",
                                "2026-01-01T00:00:00", "abc"))
    choice = judge_choice(*results)
    assert 0.04 < choice.gap.value < 0.07
    assert choice.answer == "first"


def test_nested_precision_error_rate() -> None:
    """
    本当の適合率が同じときに, 片方が良いと誤る確率が片側 5% を超えない
    ことを, 当たりの数の全ての組で確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    count, extra = 10, 20
    ends = {
        (hits, more): difference(*nested_results(hits, count, more, extra),
                                 "precision", "rate")
        for hits in range(count + 1) for more in range(extra + 1)
    }
    for rate in (0.6, 0.9, 0.97):
        wrong = [0.0, 0.0]
        for (hits, more), gap in ends.items():
            chance = (
                math.comb(count, hits) * math.comb(extra, more)
                * rate ** (hits + more)
                * (1 - rate) ** (count + extra - hits - more)
            )
            wrong[0] += chance * (gap.low > 0)
            wrong[1] += chance * (gap.high < 0)
        assert max(wrong) < 0.05


def test_grouped_precision_is_not_called_same() -> None:
    """
    まとまりが 2 つで, 違う件を数えた適合率の値が同じでも, 「同じ数」とは
    言わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # まとまりごとの当たりは, どちらの結果も 2/3 と 1/3. 数えた件は別
    evaluation = {"method": "fixed",
                  "metric": {"name": "precision", "better": "higher"}}
    results = []
    for turn in (0, 1):
        items = [
            {"id": f"{group}-{side}-{index}", "groups": {"店": str(group)},
             "values": {"precision": [float(index < hits), 1.0]
                        if side == turn else [0.0, 0.0]}}
            for group, hits in enumerate((2, 1))
            for side in (0, 1) for index in range(3)
        ]
        results.append(measured(evaluation, {}, items, "件",
                                "2026-01-01T00:00:00", "abc"))
    choice = judge_choice(*results, margin=0.02)
    assert choice.gap.value == 0.0
    assert choice.gap.low is not None and choice.gap.low < -0.1
    assert choice.answer == "unknown" and IDENTICAL not in choice.reasons


def test_answered_accuracy_gap() -> None:
    """
    両方で数えた件の当たり外れが食い違う割合 (答えた件だけの正解率など)
    でも, 差が手計算と合い, 食い違いの分も幅に入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0〜79 は両方, 80〜99 は 1 つ目だけ, 100〜119 は 2 つ目だけが答えた
    first = ratio_result([
        [float(index % 10 != 0), 1.0] if index < 100 else [0.0, 0.0]
        for index in range(120)
    ])
    second = ratio_result([
        [0.0, 0.0] if 80 <= index < 100 else [float(index % 5 != 1), 1.0]
        for index in range(120)
    ])
    gap = difference(first, second, "precision", "rate")
    assert gap.value == pytest.approx(0.9 - 0.8)
    same = ratio_result([
        [0.0, 0.0] if 80 <= index < 100
        else [float(index % 10 != 0), 1.0] if index < 80
        else [float(index % 5 != 1), 1.0] for index in range(120)
    ])
    narrow = difference(first, same, "precision", "rate")
    assert gap.low is not None and gap.high is not None
    assert narrow.low is not None and narrow.high is not None
    assert gap.high - gap.low > narrow.high - narrow.low


def test_pixel_precision_gap() -> None:
    """
    1 件の分母が 1 より大きい割合でも, 数える件の違う差に幅が出て, 割合が
    1 に近いほど, ばらつきから出した幅より広げることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画像ごとの, 当たった画素と塗った画素. 1 つ目は 1 に近く, 2 つ目は
    # 7 割ほど. 最後の 1 枚は 2 つ目だけが塗った
    first = ratio_result([[98.0, 100.0], [50.0, 50.0], [70.0, 71.0],
                          [90.0, 90.0], [40.0, 40.0], [0.0, 0.0]])
    second = ratio_result([[70.0, 100.0], [35.0, 52.0], [51.0, 70.0],
                           [66.0, 96.0], [30.0, 44.0], [7.0, 10.0]])
    gap = difference(first, second, "precision", "rate")
    assert gap.value == pytest.approx(348 / 351 - 259 / 372)
    assert gap.low is not None and gap.high is not None
    # 1 に近い割合は下に広いので, 差も下に広くなる
    assert gap.value - gap.low > 1.2 * (gap.high - gap.value) > 0

    # 食い違いが 1 枚だけでも, まだ見ていない食い違いの分の幅を残す
    shared = [[hits, 10.0] for hits in (8.0, 9.0, 10.0, 9.0, 8.0, 10.0, 9.0)]
    gap = difference(ratio_result(shared + [[0.0, 0.0]]),
                     ratio_result(shared + [[9.0, 10.0]]),
                     "precision", "rate")
    assert gap.value == pytest.approx(0.0)
    assert gap.high is not None
    assert gap.high >= rate_ends(1 / 8, 8)[1] - 1 / 8 - 1e-9


def test_single_item_part_is_wide() -> None:
    """
    件かまとまりが 1 つしか無い部分の割合は, 0 から 1 のどこでもありうる
    とみなすことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    places = {"a": "店", "b": "店"}
    one = {"a": (1.0, 1.0, None)}
    assert weighted_part(one, 0.5, places)[:2] == (0.5, 0.0)
    assert weighted_part(one, -0.5, places)[:2] == (0.0, 0.5)
    group = {"a": (1.0, 1.0, ("店",)), "b": (0.0, 1.0, ("店",))}
    assert weighted_part(group, 0.5, places)[:2] == (0.25, 0.25)


def test_groups_across_parts_widen_gap() -> None:
    """
    同じまとまりの件が, 両方で数えた件と片方だけで数えた件に分かれて同じ
    向きに動くときは, 別々のまとまりのときより幅を広げることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "precision", "better": "higher"}}

    def width_of(apart: bool) -> float:
        # 店 0〜7 の奇数は全て外れ. 両方で 3 件, 1 つ目だけで 3 件, 2 つ目
        # だけで 9 件ずつ
        results = []
        for mine in ("one", "two"):
            items = []
            for shop in range(8):
                for part, count in (("both", 3), ("one", 3), ("two", 9)):
                    name = f"{shop}-{part}" if apart else str(shop)
                    hit = float(shop % 2 == 0 if part != "two" else 1)
                    items += [{
                        "id": f"{shop}-{part}-{index}",
                        "groups": {"店": name},
                        "values": {"precision": [hit, 1.0]
                                   if part in ("both", mine)
                                   else [0.0, 0.0]},
                    } for index in range(count)]
            results.append(measured(evaluation, {}, items, "件",
                                    "2026-01-01T00:00:00", "abc"))
        gap = difference(*results, "precision", "rate")
        assert gap.low is not None and gap.high is not None

        return gap.high - gap.low

    assert width_of(False) > width_of(True) * 1.05


def test_nothing_counted_is_told() -> None:
    """
    片方が 1 件も陽性と予測していないときに, 共通の件が無いとは言わない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    first = ratio_result([[1.0, 1.0]] * 5)
    none = ratio_result([[0.0, 0.0]] * 5)
    for pair in ((first, none), (none, first), (none, none)):
        assert difference(*pair, "precision", "rate").reason == NO_COUNTED
    unmeasured = ratio_result([None] * 5)
    assert difference(first, unmeasured, "precision",
                      "rate").reason == NO_COMMON


def test_errors_on_empty_truth() -> None:
    """
    正解が空の件の誤り (分母が 0 で分子が正) を, 比の値と差に数えることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 3 件目は正解の区間が無く, 1 つ目だけが区間を付けた
    first = ratio_result([[0.05, 0.5], [0.04, 0.3], [0.4, 0.0]],
                         "segment_error", "lower")
    second = ratio_result([[0.05, 0.5], [0.04, 0.3], [0.0, 0.0]],
                          "segment_error", "lower")
    assert first["metrics"][0]["value"] == pytest.approx(0.49 / 0.8)
    assert first["metrics"][0]["count"] == 3
    gap = difference(first, second, "segment_error", "ratio")
    assert gap.value == pytest.approx(0.4 / 0.8)
    assert gap.count == 3

    # 全ての件で正解が空なら, 値を求められない
    empty = ratio_result([[0.4, 0.0], [0.2, 0.0]], "segment_error", "lower")
    assert empty["metrics"][0]["reason"] == NO_ITEMS
    assert difference(empty, empty, "segment_error",
                      "ratio").reason == NO_COUNTED


def test_unchecked_items_are_told() -> None:
    """
    学習に使った件を照らし合わせられなかったことと, 学習に無い種類が正解の
    件の数が, 答えの限界に出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    evaluation = {"method": "fixed",
                  "metric": {"name": "mae", "better": "lower"}}

    def measure(**extra: object) -> dict:
        return measured(evaluation, {}, items_of(around(1.0)), "行",
                        "2026-01-01T00:00:00", "abc", **extra)

    # 照らし合わせられたか, 学習しないやり方なら何も出さない
    for checked in (True, None):
        assert judge_usable(measure(learned_checked=checked),
                            line=2.0).limits[:-1] == []
    limits = judge_usable(measure(learned_checked=False, unknown_labels=3),
                          line=2.0).limits
    assert NOT_CHECKED in limits
    assert any("無い種類" in text and "3 行" in text for text in limits)
    for broken in ({"learned_checked": "yes"}, {"learned_checked": 0},
                   {"unknown_labels": -1}, {"unknown_labels": True}):
        with pytest.raises(ValueError):
            measure(**broken)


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
