"""
件の並ぶ軸が列の軸と重なる式に, 書き出す前に直し方を伝えることのテスト
"""
from typing import Optional

import pytest

from ml_quest.compose import read_compose

# データの名前から, 1 件の形
DATA = {"x": [3], "y": [3], "笑顔": [1], "年齢": [1], "跡": [5, 3],
        "向き": [3, 3], "枚": [4, 3], "画": [1, 4, 4]}

# 学習するもの
NAMES = "E: モデル x -> 3\nz = E(x)\nw: 求める 3\nT: 求める 128 x 128"
REST = "残り: sum(w^2) + sum(T^2)"

# 列を選んだ所を直す案内の終わり
KEPT = "と書くと、選んだ列の軸が長さ 1 で残って、大きさがそろいます。"


def told(formula: str, names: str = "") -> Optional[str]:
    """
    式を小さくする課題の, 初めの直す所の文を返す関数

    Parameters
    ----------
    formula: str
        小さくする式
    names: str = ""
        足す途中の量の行

    Returns
    ----------
    message: Optional[str]
        直す所の文 (無ければ None)
    """
    reading = read_compose(f"{NAMES}\n{names}".strip(),
                           f"a: mean(z^2) + {formula}\n{REST}", "", DATA)
    assert not reading.unfit
    message = next((fault.sentence for fault in reading.faults), None)

    return message


@pytest.mark.parametrize(("formula", "fixed"), [
    ("mean(z * 笑顔[:, 0])", "mean(z * 笑顔[:, 0:1])"),
    ("mean(x * 笑顔[:, 0])", "mean(x * 笑顔[:, 0:1])"),
    ("mean(x + y[:, 2])", "mean(x + y[:, 2:3])"),
    ("mean(z / y[:, -1])", "mean(z / y[:, -1:])"),
    ("mean(z * (笑顔[:, 0] == 1))", "mean(z * (笑顔[:, 0:1] == 1))"),
    ("mean(max(z, 笑顔[:, 0]))", "mean(max(z, 笑顔[:, 0:1]))"),
    ("mean(where(笑顔[:, 0] == 1, z, 0))",
     "mean(where(笑顔[:, 0:1] == 1, z, 0))"),
    ("mean(where(笑顔[:, 0] == 1, z, x))",
     "mean(where(笑顔[:, 0:1] == 1, z, x))"),
    ("mean(跡 * 笑顔[:, 0])", "mean(跡 * reshape(笑顔[:, 0], -1, 1, 1))"),
    ("mean(z * (x @ w))", "mean(z * reshape(x @ w, -1, 1))"),
    ("mean(z * 向き[:, 0, 0])", "mean(z * reshape(向き[:, 0, 0], -1, 1))"),
    # 列ごとにも行ごとにもそろう値は, どちらのつもりかを言い切れない
    ("mean(向き * x)", None),
    # 並べ直すと両方の値が広がり, 列ごとの画像になる
    ("mean(画 * x)", None),
    ("mean(枚 * x)", "mean(枚 * reshape(x, -1, 1, 3))"),
    ("mean(枚 * (枚 @ w))", "mean(枚 * reshape(枚 @ w, -1, 4, 1))"),
    ("mean(枚 * 枚[:, :, 0])", "mean(枚 * 枚[:, :, 0:1])"),
    ("mean(z * sum(x, dim=1))", "mean(z * sum(x, dim=1, keepdim=True))")
])
def test_rows_on_columns_are_told(formula: str, fixed: Optional[str]) -> None:
    """
    件ごとに 1 つの値を, 何列もある値と重ねる式は, そのまま写せる直し方を伝え
    る. 直した式には, 直す所が残らない
    """
    message = told(formula)
    assert message and "大きさが違うので計算できません。" in message
    if fixed is None:
        assert message.endswith("計算できません。大きさをそろえてください。")
        return
    inner = fixed.removeprefix("mean(").removesuffix(")")
    parts = [part for part in message.split("「") if "」と書くと" in part]
    assert parts and parts[-1].split("」")[0] in inner, message
    assert told(fixed) is None


def test_every_picked_column_is_told() -> None:
    """
    いくつもの列で選ぶ条件は, 全ての列の直し方を伝える. 1 つの数は, 大きさの違
    う値に並べない
    """
    message = told("mean(where((笑顔[:, 0] == 1) * (年齢[:, 0] > 30), z, 0))")
    assert message and message.endswith(
        "z (件数 x 3) は、大きさが違うので計算できません。笑顔[:, 0] を「笑顔[:, "
        f"0:1]」、年齢[:, 0] を「年齢[:, 0:1]」{KEPT}"
    )


@pytest.mark.parametrize("row", [
    "属性 = 笑顔[:, 0]", "属性 = where(笑顔[:, 0] == 1, 1, -1)"
])
def test_columns_in_other_rows_are_told(row: str) -> None:
    """
    途中の量で選んだ列も, 元の書き方の直し方を伝える
    """
    message = told("mean(z * 属性)", row)
    assert message and message.endswith(
        f"笑顔[:, 0] を「笑顔[:, 0:1]」{KEPT}"
    )
    assert told("mean(z * 属性)", row.replace("[:, 0]", "[:, 0:1]")) is None


@pytest.mark.parametrize("formula", [
    # 件どうしの表
    "mean(dist(z, z) * 笑顔[:, 0])",
    "mean(z @ transpose(x) * 笑顔[:, 0])",
    "mean((reshape(z, -1, 1, 3) - reshape(x, 1, -1, 3))[:, :, 0] * 笑顔[:, 0])",
    # 件が後ろに並ぶ値
    "mean(transpose(z) * 笑顔[:, 0])",
    # 1 回の件数を数で書いた表
    "mean(one_hot(argmax(dist(z, x), dim=1), 128) * T)",
    "mean(T * 笑顔[:, 0])",
    # 列の軸を残した値, 列ごとの重み, 1 件の中の軸ごとの重み
    "mean(z * 笑顔)", "mean(z * w)", "mean(跡 * w)", "mean(向き * w)"
])
def test_right_rows_are_accepted(formula: str) -> None:
    """
    正しく計算できるか, 件数しだいで計算できる式には, 何も言わない
    """
    assert told(formula) is None


def test_same_size_loss_has_no_wrong_way() -> None:
    """
    2 つの値の大きさが同じでなければならない loss では, 列の軸を残しても計算でき
    ないので, 勧めない
    """
    message = told("mse(z, 笑顔[:, 0])")
    assert message and message.endswith(
        "大きさが違うので計算できません。大きさをそろえてください。"
    )
