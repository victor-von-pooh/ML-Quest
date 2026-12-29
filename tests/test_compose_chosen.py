# [ ] の中に条件を書いて件を選ぼうとした式を, 画面の問いで断り, 同じ値になる書き
# 方を書いた名前のまま出すことを確かめるテスト
import re

import numpy as np
import pytest

from ml_quest.compose import Reading, read_compose

NAMES = """E: モデル x -> 3
D: モデル 3 -> 3
z = E(x)
真ん中: 求める 1 x 3"""
TERMS = "戻す: mse(D(z), x) + mean(真ん中^2)"
DATA = {"x": [3], "笑顔": [1], "年齢": [1], "y": [3]}

# 件を選んでまとめる式と, 条件を掛ける書き方に直した式
SPELLED = [
    ("mean(z[笑顔 == 1], dim=0)",
     "sum(z * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)"),
    ("mean(z[笑顔 = 1], dim=0, keepdim=True)",
     "sum(z * (笑顔 == 1), dim=0, keepdim=True)"
     " / sum(笑顔 == 1, dim=0, keepdim=True)"),
    ("mean(z[笑顔 == 1, :], dim=0) - mean(z[笑顔 != 1, :], dim=0)",
     "sum(z * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)"
     " - sum(z * (1 - (笑顔 == 1)), dim=0) / sum(1 - (笑顔 == 1), dim=0)"),
    # 割り算と累乗の中では, 計算の順が変わらないように括弧で囲む
    ("3 / mean(z[笑顔 == 1])^2",
     "3 / (mean(z * (笑顔 == 1)) / mean(笑顔 == 1))^2"),
    ("sum((z - y)[(笑顔 == 1) & (年齢 > 30)])",
     "sum((z - y) * ((笑顔 == 1) * (年齢 > 30)))"),
    ("mean(abs(z[年齢 > 30] - y[年齢 > 30])^2 + 1)",
     "mean((abs(z - y)^2 + 1) * (年齢 > 30)) / mean(年齢 > 30)"),
    ("mse(z[年齢 > 30], y[年齢 > 30])",
     "mean((z - y)^2 * (年齢 > 30)) / mean(年齢 > 30)"),
    ("mae(D(z[年齢 > 30]), y[年齢 > 30] + 1)",
     "mean(abs(D(z) - (y + 1)) * (年齢 > 30)) / mean(年齢 > 30)"),
    ("mean(z[笑顔 == 1] - mean(z[笑顔 == 0], dim=0), dim=0)",
     "sum((z - sum(z * (笑顔 == 0), dim=0) / sum(笑顔 == 0, dim=0))"
     " * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)")
]


def measured(formula: str, title: str = "値") -> Reading:
    """
    確認に使う値に式を書いた課題を読む関数

    Parameters
    ----------
    formula: str
        確認に使う値の式
    title: str = "値"
        確認に使う値の名前

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    row = f"{title}: sum(abs({formula}))"
    reading = read_compose(NAMES, TERMS, row, data=DATA)

    return reading


def computed(formula: str, table: dict) -> np.ndarray:
    """
    式の値を NumPy で計算する関数

    Parameters
    ----------
    formula: str
        式
    table: dict
        名前から値

    Returns
    ----------
    value: np.ndarray
        式の値. 条件を書いた [ ] は, 成り立つ件だけを取り出す
    """
    text = re.sub(r"(?<![=!<>])=(?=\s*1\])", "==", formula).replace("^", "**")
    text = re.sub(r"\[(.+?)(?:, :)?\](?!\])",
                  lambda found: f"[({found[1]})[:, 0]]", text)
    for old, new in (("keepdim=", "keepdims="), (" dim=", " axis=")):
        text = text.replace(old, new)
    value = eval(text, {
        "mean": np.mean, "sum": np.sum, "abs": np.abs, "D": np.tanh,
        "mse": lambda a, b: np.mean((a - b) ** 2),
        "mae": lambda a, b: np.mean(np.abs(a - b)), **table
    })

    return value


@pytest.mark.parametrize(("formula", "fixed"), SPELLED)
def test_chosen_rows_are_weighed_with_the_same_value(
    formula: str, fixed: str
) -> None:
    """
    条件で件を選んでまとめた式は, 学習の始めでなく画面の問いで断る. 例に出す行
    は, 写すだけで読めて, 件を選んで計算した値と同じ値になる
    """
    fault, = measured(formula, "向き (大きいほど良い)").faults
    assert fault.example == f"向き (大きいほど良い): sum(abs({fixed}))"
    assert measured(fixed).faults == []
    source = np.random.default_rng(0)
    table = {
        "z": source.normal(size=(40, 3)), "y": source.normal(size=(40, 3)),
        "笑顔": source.integers(0, 2, (40, 1)).astype(float),
        "年齢": source.uniform(10, 60, (40, 1))
    }
    expected, value = (np.squeeze(computed(text, table))
                       for text in (formula, fixed))
    np.testing.assert_allclose(value, expected)


@pytest.mark.parametrize(("formula", "average", "zeroed"), [
    ("max(E(y)[笑顔 == 1])",
     "sum(E(y) * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)",
     "where(笑顔 == 1, E(y), 0)"),
    # 選んだ後の件の数で値が変わる使い方は, 例の行を作らない
    ("mean(softmax(z[笑顔 == 1], dim=0), dim=0)",
     "sum(z * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)",
     "where(笑顔 == 1, z, 0)"),
    ("mean(z[笑顔 == 1, 0])",
     "sum(z * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)",
     "where(笑顔 == 1, z, 0)"),
    ("mean(z[:, 真ん中[0] > 0], dim=1)",
     "sum(z * (真ん中[0] > 0), dim=1) / sum(真ん中[0] > 0, dim=1)",
     "where(真ん中[0] > 0, z, 0)")
])
def test_other_uses_are_told_with_the_written_names(
    formula: str, average: str, zeroed: str
) -> None:
    """
    例の行を作れない使い方でも, 平均と, 成り立たない所を 0 にした値の書き方を,
    書いた名前のまま伝える
    """
    fault, = measured(formula).faults
    assert "では、成り立つ所だけを取り出せません" in fault.message
    assert f"成り立つ所の平均は {average}、" in fault.message
    assert f"0 にした値は {zeroed} と書いてください" in fault.message
    assert fault.example == ""


def test_every_field_is_told_before_export() -> None:
    """
    途中の量と小さくする式に書いても, その行で伝える
    """
    names = f"{NAMES}\n笑った z = z[笑顔 == 1]"
    fault, = read_compose(names, TERMS, data=DATA).faults
    assert fault.field == "names" and fault.line == 5
    terms = f"{TERMS}\n寄せる: mse(z[笑顔 == 1], 真ん中)"
    fault, = read_compose(NAMES, terms, data=DATA).faults
    assert fault.field == "terms" and fault.line == 2
    assert fault.example == (
        "寄せる: mean((z - 真ん中)^2 * (笑顔 == 1)) / mean(笑顔 == 1)"
    )


def test_numbers_made_from_a_condition_still_choose() -> None:
    """
    条件に 1 を掛けて番号にした書き方は, 0 番目か 1 番目を選ぶつもりなので断らな
    い
    """
    names = (f"{NAMES}\n表: 求める 2 x 3\n"
             "選んだ値 = 表[int((年齢[:, 0] > 30) * 1)]")
    terms = f"{TERMS}\n寄せる: mse(z, 選んだ値)"
    assert read_compose(names, terms, data=DATA).faults == []
