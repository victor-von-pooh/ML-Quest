"""
役割「式で組み立てる」の, 入れたデータから計算した値から始めたいときの直し方のテス
ト
"""

import re
from typing import Optional

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Fault

# 1 歩ごとに進んだ距離と曲がった角度の記録から, 台車の道を直す課題のデータ
WALK = {"進み": [1], "曲がり": [1], "x": [2]}
PATH = """
向き: 120 回, 始め 0, 次 向き + 曲がり[step, 0]
横: 120 回, 始め 0, 次 横 + 進み[step, 0] * cos(向き)
縦: 120 回, 始め 0, 次 縦 + 進み[step, 0] * sin(向き)
直す前 = stack(横, 縦, dim=1)
"""
STEPS = "歩幅: sum((場所[1:] - 場所[:-1])^2)"


def faults_of(names: str, measures: Optional[str] = None) -> list[Fault]:
    """
    道を直す課題の, 直す所を返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え

    Returns
    ----------
    faults: list[Fault]
        直す所
    """
    faults = read_compose(names, STEPS, measures, data=WALK).faults

    return faults


@pytest.mark.parametrize(("rows", "row", "example"), [
    # 繰り返しで, 記録を 1 歩ずつ足した道
    (PATH, "場所: 求める 121 x [横, 縦], 始め 直す前",
     "「場所 = 直す前 + 場所の直し」と「場所の直し: 求める 121 x [横, 縦], 始め 0」"),
    # 列をつないだ値, 列そのもの, 列の計算
    ("道 = cat(進み, 曲がり, dim=1)\n", "場所: 求める 120 x 2, 始め 道",
     "「場所 = 道 + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 0」"),
    ("", "場所: 求める 件ごと x 2, 始め x",
     "「場所 = x + 場所の直し」と「場所の直し: 求める 件ごと x 2, 始め 0」"),
    ("", "場所: 求める 120 x 2, 始め 2 * x^2 + 1",
     "「場所 = 2 * x ^ 2 + 1 + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 0」"),
    # 足した乱数は, 差の始めの値に残す
    ("", "場所: 求める 120 x 2, 始め 16 通り, 始め 0.1 * normal(120, 2) + x",
     "「場所 = x + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 16 通り, "
     "始め 0.1 * normal(120, 2)」")
])
def test_start_from_data_becomes_a_correction(
    rows: str, row: str, example: str
) -> None:
    """
    データから計算した値から始めたいときは, その値と差の和に分ける 2 行を伝える.
    そのとおりに直すと, 直す所が残らない
    """
    fault, = faults_of(rows + row)
    assert fault.text == row and fault.example == example
    assert "始めの値は、データを読む前に決めるためです。" in fault.message
    assert "学習の間に変わる" not in fault.message
    fixed = "\n".join(re.findall("「(.+?)」", example))
    assert faults_of(rows + fixed) == []


@pytest.mark.parametrize(("ends", "limits"), [
    ("0..5", "「場所の下限: 場所 >= 0」と「場所の上限: 場所 <= 5」を書いて"),
    ("0 以上", "に「場所の下限: 場所 >= 0」を書いて"),
    ("5 以下", "に「場所の上限: 場所 <= 5」を書いて")
])
def test_range_moves_to_conditions(ends: str, limits: str) -> None:
    """
    求める値の範囲は, 差の範囲とは違うので, 例から除き, 守る条件に書くように伝え
    る
    """
    fault, = faults_of(f"場所: 求める 120 x 2, {ends}, 始め x")
    assert limits in fault.message
    assert fault.example == (
        "「場所 = x + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 0」"
    )


@pytest.mark.parametrize("row", [
    # 全ての件をまとめた値と, 決まった番号の件の値は, 渡す件が変わると値も変わる
    "場所: 求める 2, 始め mean(x, dim=0)", "場所: 求める 2, 始め x[0]",
    "真ん中 = mean(x, dim=0)\n場所: 求める 2, 始め 真ん中 + 1",
    # 対数で動かす値は, 差を足すと 0 以下になることがある
    "場所: 求める 120 x 2, 対数, 1..5, 始め x"
])
def test_summary_of_data_is_written_as_a_number(row: str) -> None:
    """
    差の和に分けると答えが変わる課題では, 例を出さず, 数で書くように伝える
    """
    fault, = faults_of(row)
    assert fault.example == ""
    assert "「始め 2.5」のように数で書いてください。" in fault.message


def test_known_value_from_data_is_written_as_a_number() -> None:
    """
    最良の値にデータから計算した値を書いたときも, 理由と, 数で書くことを伝える
    """
    fault, = faults_of("場所: 求める 2", "ずれ (最良 mean(x)): sum(場所)")
    assert fault.example == "" and "学習の間に変わる" not in fault.message
    assert "「最良 2.5」のように数で書いてください。" in fault.message


@pytest.mark.parametrize("row", [
    "y: 求める 2\n場所: 求める 120 x 2, 始め x + y",
    "f: モデル x -> 2\n場所: 求める 120 x 2, 始め f(x)",
    "場所: 求める 120 x 2, 始め progress * x",
    # 足す乱数の大きさもデータから決める式は, 差の始めの値にも書けない
    "場所: 求める 120 x 2, 始め x + std(x) * normal(120, 2)",
    "幅 = std(x)\n場所: 求める 120 x 2, 始め x + 幅 * normal(120, 2)"
])
def test_moving_start_has_no_correction(row: str) -> None:
    """
    求める値, モデル, 学習の進み具合を使う始めの値には, 今までどおり, 学習の間に
    変わる値は使えないことを伝える. 直した行の例を作れないときも同じ
    """
    messages = [fault.message for fault in faults_of(row)]
    assert any("学習の間に変わる値です" in text for text in messages)
    assert not any("データを読む前" in text for text in messages)
