"""
役割「式で組み立てる」で, 範囲の端に, 数だけを書いた行の名前を書くときの, 読み
取りと直す所のテスト
"""

from typing import Any

import pytest

from ml_quest.compose import compose_config, read_compose

# 発電機ごとに出せる量の, 下限と上限
ENDS = "最小: 150, 100, 50\n最大: 600, 400, 200\n"
LOW, HIGH = [150, 100, 50], [600, 400, 200]


def read_unknown(names: str) -> dict:
    """
    求める値 p の行を読んで, 書き出す設定を返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え

    Returns
    ----------
    unknown: dict
        p の設定
    """
    reading = read_compose(names, "a: sum(p^2)")
    assert [fault.sentence for fault in reading.faults] == []
    unknown = compose_config(reading)["unknowns"]["p"]

    return unknown


def told_of(names: str) -> str:
    """
    求める値 p の行の, 直す所の文を返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え

    Returns
    ----------
    told: str
        画面の文
    """
    told, = [fault.sentence
             for fault in read_compose(names, "a: sum(p^2)").faults]

    return told


@pytest.mark.parametrize(("written", "expected"), [
    ("24 x 3, 最小..最大", {"low": LOW, "high": HIGH}),
    ("最小から最大まで, 24 x 3", {"low": LOW, "high": HIGH}),
    ("24 x 3, 最小〜700", {"low": LOW, "high": 700}),
    ("24 x 3, 0..最大", {"low": 0, "high": HIGH}),
    ("24 x 3, -最大..最大", {"low": [-600, -400, -200], "high": HIGH}),
    ("24 x 3, 最小 以上", {"low": LOW}),
    ("24 x 3, 最大 以下", {"high": HIGH}),
    ("24 x 3, 最小..最大, 対数", {"low": LOW, "high": HIGH, "log": True}),
    ("24 x 3, 整数, 最小..最大",
     {"low": LOW, "high": HIGH, "integer": True}),
    ("24 x 3, [1, 2, 3]..[4, 5, 6]", {"low": [1, 2, 3], "high": [4, 5, 6]}),
])
def test_ends_can_be_names(written: str, expected: dict) -> None:
    """
    範囲の端に書いた名前は, その行の数に替わる. 数の行は後に書いてもよい
    """
    found = read_unknown(f"{ENDS}p: 求める {written}")
    assert found == {"shape": [24, 3], **expected}
    assert read_unknown(f"p: 求める {written}\n{ENDS}") == found


@pytest.mark.parametrize("written", [
    "件ごと 3, 最小..最大", "3, 最小..最大, 件ごと",
    "[1 号機, 2 号機, 3 号機], 最小..最大, 件ごと"
])
def test_ends_are_shared_by_rows_of_data(written: str) -> None:
    """
    データの 1 件ごとに求める値では, 並べた数を 1 件分の形に合わせる
    """
    reading = read_compose(f"{ENDS}p: 求める {written}", "a: sum(p) + sum(y)",
                           data={"y": [1]})
    assert reading.faults == []
    names = {"columns": ["1 号機", "2 号機", "3 号機"]} if "[" in (
        written
    ) else {}
    assert compose_config(reading)["unknowns"]["p"] == {
        "each": True, "shape": [3], "low": LOW, "high": HIGH, **names
    }


@pytest.mark.parametrize("written", [
    "件ごと, 最小..最大", "最小..最大, 件ごと",
    "データの 1 行ごとに, 最小..最大"
])
def test_count_for_each_row_is_asked(written: str) -> None:
    """
    件ごとの値に個数を書いていなければ, 件ごとのまま, 個数を足した例を返す
    """
    fault, = read_compose(f"{ENDS}p: 求める {written}", "a: sum(p) + sum(y)",
                          data={"y": [1]}).faults
    assert "1 件に求める値の個数も書いてください。" in fault.sentence
    assert fault.example == "p: 求める 件ごと 3, 最小..最大"


def test_rows_and_single_numbers_are_read() -> None:
    """
    1 つの数に付けた名前と, 求める値と同じ形の表も端に書ける
    """
    assert read_unknown("上限 = 2 * 300\np: 求める 3, 0..上限") == {
        "shape": [3], "low": 0, "high": 600
    }
    table = read_unknown("表: [[1, 2], [3, 4]]\np: 求める 2 x 2, 表..9")
    assert table["low"] == [[1, 2], [3, 4]]
    column = read_unknown("表: [[1], [3]]\np: 求める 2 x 5, 表..9")
    assert column["low"] == [[1], [3]]


@pytest.mark.parametrize(("names", "words"), [
    (f"{ENDS}p: 求める 最小..最大", ["「p: 求める 3, 最小..最大」のように"]),
    (f"{ENDS}p: 求める 24 x 4, 最小..最大",
     ["「最小」は 3 個の数で、p (24 x 4) に合いません", "4 個の数か"]),
    (f"{ENDS}p: 求める 3 x 24, 最小..最大",
     ["行ごとに違う範囲", "「[[150], [100], [50]]」"]),
    (f"{ENDS}p: 求める 3, 最小..120",
     ["下限が上限より小さくない所があります (1 番目は 150 と 120)"]),
    ("表: [[1, 9], [3, 4]]\np: 求める 2 x 2, 表..5",
     ["(1 行目 2 列目は 9 と 5)"]),
    (f"{ENDS}p: 求める 3, 最少..最大",
     ["「最少」は、数だけを書いた行の名前ではありません"]),
    ("最小 = zeros(3)\np: 求める 3, 最小..9",
     ["「最小」は、数だけを書いた行"]),
    ("低: 0.5, 1\np: 求める 2, 整数, 低..9", ["整数を書いてください"]),
    ("低: 0, 1\np: 求める 2, 対数, 低..9", ["0 より大きい下限"]),
    ("p: 求める 3, 0..inf", ["「p: 求める 3, 0 以上」のように"]),
])
def test_wrong_ends_are_told(names: str, words: list) -> None:
    """
    個数や大小の合わない範囲と, 端に書けない名前は, どこを直すかを伝える
    """
    told = told_of(names)
    assert all(word in told for word in words), told


@pytest.mark.parametrize(("row", "place"), [
    ("x: 0..長さ", [0, 0.5]), ("x: -長さ..長さ", [-0.5, 0.5]),
    ("x: 0..長さ, 3 回上下", [0, 0.5]),
    ("x: 2 列, 0..長さ", {"low": 0, "high": 0.5, "size": 2}),
])
def test_places_can_use_one_number(row: str, place: Any) -> None:
    """
    座標の範囲の端にも, 1 つの数に付けた名前を書ける
    """
    reading = read_compose(f"長さ: 0.5\n{row}\nu: モデル x -> 1",
                           "a: mean(u^2)")
    assert reading.faults == [] and reading.places == {"x": place}


def test_places_refuse_listed_numbers() -> None:
    """
    座標の範囲の端に並べた数を書いたら, 1 つの数を書くように伝える
    """
    faults = read_compose(f"{ENDS}x: 0..最大", "a: 1").faults
    assert "1 つの数を書いて" in faults[0].message


def test_index_uses_whole_span() -> None:
    """
    1 つずつ違う範囲の整数を番号に使うときは, 全ての中の最小と最大で, 表の外
    に出ないかを確かめる
    """
    names = "低: 0, 1\n高: 3, 6\nc: 1, 2, 3, 4\nz: 求める 2, 整数, "
    assert read_compose(f"{names}低..3", "a: sum(c[z])").faults == []
    fault, = read_compose(f"{names}低..高", "a: sum(c[z])").faults
    assert "番号 z は 0 から 6 まで" in fault.message
