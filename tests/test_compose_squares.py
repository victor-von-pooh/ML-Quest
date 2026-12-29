"""
2 乗した値を 0 にする条件に, 2 乗を外した行を勧めることを確かめるテスト
"""

import pytest

from ml_quest.compose import read_compose

NAMES = """
署: 1, 0, 0, 1
端: 0, 3
t: 0..1
到着: 求める 4, 0..60
x: 求める 4, -5..5
z: 求める 4, -5..5, 複素数
u: モデル t -> 1
差 = 到着[1:] - 到着[:-1]
"""
GOAL = "近さ: mean((到着 - 3)^2) + mean(x^2) + mean(abs(z)^2) + mean(u(t)^2)"


@pytest.mark.parametrize(("line", "right"), [
    ("消防署: 署 * 到着^2 = 0", "消防署: 署 * 到着 = 0"),
    ("消防署: 署 * 到着**2 == 0", "消防署: 署 * 到着 == 0"),
    ("消防署: 署^2 * 到着^2 = 0", "消防署: 署 ^ 2 * 到着 = 0"),
    ("始まり: x[0]^2 = 0", "始まり: x[0] = 0"),
    ("始まり: 0 = x[0]^2", "始まり: x[0] = 0"),
    ("始まり: (x[0] - 3)^2 = 0", "始まり: x[0] - 3 = 0"),
    ("始まり: 100 * x[0]^2 = 0", "始まり: 100 * x[0] = 0"),
    ("始まり: (x[0] - 3)^4 / 2 = 0", "始まり: (x[0] - 3) / 2 = 0"),
    ("同じ: 差^2 = 0", "同じ: 差 = 0"),
    ("端の値: u(端)^2 = 0", "端の値: u(端) = 0"),
    ("変わり方: (d(u, t) - u)^2 = 0", "変わり方: d(u, t) - u = 0"),
    # 複素数では, 大きさを取る所を残す
    ("消える: abs(z)^2 = 0", "消える: abs(z) = 0"),
    # 動かすものを書いた括弧も残す
    ("消防署 (到着 だけ): 署 * 到着^2 = 0", "消防署 (到着 だけ): 署 * 到着 = 0")
])
def test_plain_equation_is_advised(line: str, right: str) -> None:
    """
    2 乗を外しても意味の変わらない条件には, 外した行を例に出す. 書き出しは止めな
    い. 例のとおりに書けば, 何も伝えない

    Parameters
    ----------
    line: str
        書いた条件
    right: str
        勧める行

    Returns
    ----------
    None
    """
    reading = read_compose(NAMES, f"{GOAL}\n{line}", "")
    assert reading.faults == []
    note, = reading.notes
    assert note.example == right and note.line == 2
    assert "条件の意味は同じです" in note.sentence

    fixed = read_compose(NAMES, f"{GOAL}\n{right}", "")
    assert fixed.faults == [] and fixed.notes == []


def test_size_of_gap_is_told() -> None:
    """
    2 乗と 4 乗では, 同じずれが何に見えるかを変えて伝える

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    reading = read_compose(NAMES, (
        f"{GOAL}\n二乗: x[0]^2 = 0\n四乗: x[1]^4 = 0"
    ), "")
    two, four = (note.sentence for note in reading.notes)
    assert "0.2 のずれが 0.04 と小さく見え" in two
    assert "4 乗を外しても" in four and "0.0016" in four


@pytest.mark.parametrize("line", [
    # 外すと, 条件の意味が変わる
    "円の上: x[0]^2 + x[1]^2 = 1", "合計: sum(x^2) = 0",
    "原点: x[0]^2 + x[1]^2 = 0", "面積: x[0]^2 = 4", "平均: mean(差^2) = 0",
    "範囲: x[0]^2 <= 0", "割る数: 1 / x^2 = 0", "混ぜる: x^2 - 到着 = 0",
    # 2 乗しているのは, 学習で変わらない数だけ
    "始まり: 署^2 * 到着 = 0",
    # もともと 2 乗が無い
    "始まり: 署 * 到着 = 0", "三乗: x[0]^3 = 0",
    # 条件でない
    "小さく: 署[0] * 到着[0]^2"
])
def test_other_equations_are_left(line: str) -> None:
    """
    2 乗を外すと意味が変わる条件や, 2 乗の要る式には, 何も伝えない

    Parameters
    ----------
    line: str
        書いた条件

    Returns
    ----------
    None
    """
    reading = read_compose(NAMES, f"{GOAL}\n{line}", "")
    assert reading.faults == [] and reading.notes == []
