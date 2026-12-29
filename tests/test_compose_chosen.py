# [ ] の中に条件を書いて件を選ぼうとした式を, 画面の問いで断り, 同じ値になる書き
# 方を書いた名前のまま出すことを確かめるテスト
import ast
import re

import numpy as np
import pytest

from ml_quest.compose import Reading, read_compose

NAMES = """E: モデル x -> 3
D: モデル 3 -> 3
z = E(x)
真ん中: 求める 1 x 3"""
TERMS = "戻す: mse(D(z), x) + mean(真ん中^2)"
DATA = {"x": [3], "笑顔": [1], "年齢": [1], "y": [3], "絵": [3, 8, 8]}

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
     " * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)"),
    # 条件と値の軸の数が違うときは, 条件の側をそろえる
    ("mean(z[(笑顔[:, 0] = 1)], dim=0)",
     "sum(z * (笑顔[:, 0:1] == 1), dim=0) / sum(笑顔[:, 0:1] == 1, dim=0)"),
    ("mean(z[(笑顔[:, 0] == 1) & (年齢[:, -1] > 30)])",
     "mean(z * ((笑顔[:, 0:1] == 1) * (年齢[:, -1:] > 30)))"
     " / mean((笑顔[:, 0:1] == 1) * (年齢[:, -1:] > 30))"),
    ("mse(z[年齢[:, 0] > 30], y[年齢[:, 0] > 30])",
     "mean((z - y)^2 * (年齢[:, 0:1] > 30)) / mean(年齢[:, 0:1] > 30)"),
    ("mean(z[:, 0][笑顔 == 1])",
     "mean(z[:, 0] * (笑顔 == 1)[:, 0]) / mean((笑顔 == 1)[:, 0])"),
    ("mean(z[:, 0][笑顔[:, 0] == 1])",
     "mean(z[:, 0] * (笑顔[:, 0] == 1)) / mean(笑顔[:, 0] == 1)"),
    ("mean(z[sum(y, dim=1) > 0], dim=0)",
     "sum(z * reshape(sum(y, dim=1) > 0, -1, 1), dim=0)"
     " / sum(reshape(sum(y, dim=1) > 0, -1, 1), dim=0)"),
    ("mean(絵[笑顔 == 1], dim=0)",
     "sum(絵 * reshape(笑顔 == 1, -1, 1, 1, 1), dim=0)"
     " / sum(reshape(笑顔 == 1, -1, 1, 1, 1), dim=0)")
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


class Chosen(ast.NodeTransformer):
    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """
        条件を書いた [ ] を, 成り立つ件だけを取り出す関数の呼び出しに替えるメソ
        ッド

        Parameters
        ----------
        node: ast.Subscript
            添字の付いた値

        Returns
        ----------
        node: ast.expr
            替えた式 (条件でなければ, 元の添字)
        """
        node = self.generic_visit(node)
        index = node.slice.elts[0] if isinstance(
            node.slice, ast.Tuple
        ) else node.slice
        named = isinstance(index, (ast.Compare, ast.BinOp))

        return ast.Call(func=ast.Name(id="chosen", ctx=ast.Load()), args=[
            node.value, index
        ], keywords=[]) if named else node


def chosen_rows(value: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """
    条件が成り立つ件だけを取り出す関数

    Parameters
    ----------
    value: np.ndarray
        件数の軸が先頭の値
    condition: np.ndarray
        件ごとの条件 (件数 か 件数 x 1)

    Returns
    ----------
    rows: np.ndarray
        取り出した件
    """
    return value[condition.reshape(len(value)).astype(bool)]


def computed(formula: str, table: dict) -> np.ndarray:
    """
    式の値を NumPy で計算する関数

    条件を掛けた式の軸の数は直さない. 件数 と 件数 x 3 のように合わない値を掛け
    た式は, 学習と同じように, ここでも計算できずに止まる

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
    text = re.sub(r" = (?=1)", " == ", formula).replace("^", "**")
    for old, new in (("keepdim=", "keepdims="), (" dim=", " axis=")):
        text = text.replace(old, new)
    tree = ast.fix_missing_locations(Chosen().visit(ast.parse(
        text, mode="eval"
    )))
    value = eval(compile(tree, "formula", "eval"), {
        "mean": np.mean, "sum": np.sum, "abs": np.abs, "D": np.tanh,
        "mse": lambda a, b: np.mean((a - b) ** 2),
        "mae": lambda a, b: np.mean(np.abs(a - b)),
        "reshape": lambda a, *sizes: np.reshape(a, sizes),
        "chosen": chosen_rows, **table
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
        "年齢": source.uniform(10, 60, (40, 1)),
        "絵": source.normal(size=(40, 3, 8, 8))
    }
    expected, value = (np.squeeze(computed(text, table))
                       for text in (formula, fixed))
    np.testing.assert_allclose(value, expected)


@pytest.mark.parametrize(("formula", "average", "zeroed"), [
    ("max(E(y)[笑顔 == 1])",
     "sum(E(y) * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0)",
     "where(笑顔 == 1, E(y), 0)"),
    ("max(z[笑顔[:, 0] == 1])",
     "sum(z * (笑顔[:, 0:1] == 1), dim=0) / sum(笑顔[:, 0:1] == 1, dim=0)",
     "where(笑顔[:, 0:1] == 1, z, 0)"),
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
    assert fault.message.endswith(f"0 にした値は {zeroed} と書いてください。")
    assert fault.example == ""


def test_unknown_sizes_have_no_example() -> None:
    """
    値の大きさが分からなければ, 軸の数を直せないので, 例の行を出さずに, 軸の数を
    そろえることを文で伝える
    """
    fault, = read_compose(NAMES, TERMS, "大きさ: mean(音[笑顔 == 1])",
                          data={**DATA, "音": None}).faults
    assert fault.message.endswith("条件の軸の数は、音 とそろえてください。")
    assert "sum(音 * (笑顔 == 1), dim=0)" in fault.message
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
