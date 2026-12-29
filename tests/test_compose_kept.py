"""
確認に使う値のうち, 守る条件の守り具合だけを測るものを見分けるテスト
"""

from typing import Any, Optional

import pytest

from ml_quest.compose_kept import kept_rows

# 道の網で, 進める時間の上限と, 出発点の時間
WAYS = {"行き": "到着[終点] - 到着[始点] <= 分",
        "帰り": "到着[始点] - 到着[終点] <= 分", "出発": "署 * 到着 == 0",
        "遅い方へ": "-mean(到着)"}
HEAT = {"式": "d(u, t) == 0.1 * d(u, x, x)", "端": "at(u, x=0) == 0"}


def is_named(
    terms: dict[str, str], measure: str, values: Optional[dict] = None,
    **more: Any
) -> bool:
    """
    測る値を 1 つだけ持つ設定で, その値が選ばれるかを返す関数

    Parameters
    ----------
    terms: dict[str, str]
        小さくする式と守る条件
    measure: str
        測る値の式
    values: Optional[dict] = None
        途中の量
    more: Any
        設定に足す節

    Returns
    ----------
    named: bool
        選ばれたか
    """
    rows = kept_rows({"compose": {
        "values": values or {}, "measures": {"量": {"formula": measure}},
        "terms": {name: {"formula": text} for name, text in terms.items()},
        **more
    }})
    assert rows in ([], [{"name": "量"}])

    return bool(rows)


@pytest.mark.parametrize("terms, measure", [
    # 2 つの条件をまとめて, 最も大きく破った量を測る
    (WAYS, "max(max(abs(到着[終点] - 到着[始点]) - 分, 0))"),
    (WAYS, "mean(relu(到着[終点] - 到着[始点] - 分))"),
    (WAYS, "sum(relu(到着[終点] - 到着[始点] - 分)^2) + 2 * max(abs(到着 * 署))"),
    ({"上限": "sum(時間) <= 12"}, "max(sum(時間) - 12, 0) / 12"),
    ({"正": "x >= 0"}, "sum(max(-x, 0))"),
    ({"幅": "abs(x - y) <= 3"}, "max(max(x - y, y - x) - 3, 0)"),
    # 等しくする条件とのずれ
    ({"合計": "sum(i) == 11"}, "abs(11 - sum(i))"),
    ({"合計": "sum(i) == 11"}, "sqrt(mean((sum(i) - 11)^2))"),
    ({"合計": "sum(i) == 11"}, "mse(sum(i), 11)"),
    (HEAT, "norm(d(u, t) - 0.1 * d(u, x, x))")
])
def test_kept_measure_is_found(terms: dict[str, str], measure: str) -> None:
    """
    条件を守れば必ず 0 になる値を選ぶことを確かめる関数

    Parameters
    ----------
    terms: dict[str, str]
        小さくする式と守る条件
    measure: str
        測る値の式

    Returns
    ----------
    None
    """
    assert is_named(terms, measure, models={"u": {}})


@pytest.mark.parametrize("terms, measure", [
    # 答えの良さ
    (WAYS, "max(到着)"), (WAYS, "max(abs(到着[終点] - 到着[始点]))"),
    # 条件の上限とは違う値からの超え方
    ({"上限": "時間 <= 12"}, "sum(max(時間 - 8, 0))"),
    ({"上限": "時間 <= 12"}, "sum(max(時間 - 目標, 0))"),
    # 条件の内側でも 0 にならない値
    ({"上限": "時間 <= 12"}, "mean(12 - 時間)"), ({"正": "x >= 0"}, "abs(x)"),
    ({"合計": "sum(i) == 11"}, "(11 - sum(i))^3"),
    # 正解とのずれ
    (HEAT, "norm(u - sin(x)) / norm(sin(x))"),
    # 守る条件が無い
    ({"差": "sum((x - y)^2)"}, "max(abs(x - y))")
])
def test_other_measure_is_left(terms: dict[str, str], measure: str) -> None:
    """
    条件とは別のことを測る値を選ばないことを確かめる関数

    Parameters
    ----------
    terms: dict[str, str]
        小さくする式と守る条件
    measure: str
        測る値の式

    Returns
    ----------
    None
    """
    assert not is_named(terms, measure, models={"u": {}})


def test_named_steps_are_followed() -> None:
    """
    途中の量の行に分けて書いた式も, 同じ条件と見分けることを確かめる関数. 途中
    の量を何度も重ねて式が長くなるときは, 名前のまま比べる

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {"差": "到着[終点] - 到着[始点]", "超え": "relu(abs(差) - 分)"}
    assert is_named(WAYS, "max(超え)", values)
    assert not is_named(WAYS, "max(差)", values)
    long = {"a0": "x + y"} | {f"a{i + 1}": f"a{i} * a{i}" for i in range(40)}
    assert is_named({"上限": "a40 <= 3"}, "max(a40 - 3, 0)", long)


def test_unusual_config_has_no_rows() -> None:
    """
    式の無い設定では, 何も選ばないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for config in (None, [], {}, {"compose": None}, {"compose": {}}):
        assert kept_rows(config) == []
