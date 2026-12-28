"""
役割「式で組み立てる」の, 「=」で書いた決まった形を, 求める値の始めの値や最良の
値の式で使う書き方のテスト
"""

import pytest

from ml_quest.compose import compose_config, read_compose

# 端を決めた輪を縮める課題. 輪の形は「=」で書く
RING = "角 = linspace(0, 2 * pi, 24)\n輪 = stack(cos(角), sin(角), dim=1)"
SHORT = "長さ: sum((膜[1:] - 膜[:-1])^2)\n端: 膜[0] = 輪[0]"


def test_shape_of_a_row_can_be_the_start() -> None:
    """
    「=」で書いた決まった形から始められる. 形が使う途中の量も一緒に決まっている値
    になり, 「:」で書いたときと同じ設定になる
    """
    ring = compose_config(read_compose(
        f"{RING}\n膜: 求める 24x2, 始め 輪", SHORT
    ))
    assert ring["unknowns"]["膜"] == {"shape": [24, 2], "start": "輪"}
    assert ring["constants"] == {
        "角": "linspace(0, 2 * pi, 24)", "輪": "stack(cos(角), sin(角), dim=1)"
    }
    assert "values" not in ring
    assert ring == compose_config(read_compose(
        RING.replace(" =", ":") + "\n膜: 求める 24x2, 始め 輪", SHORT
    ))


def test_only_needed_rows_are_settled() -> None:
    """
    始めの値と最良の値の式が使わない途中の量は, 決まった形でも今までどおり, 毎回
    計算する量として書き出す
    """
    config = compose_config(read_compose(
        f"{RING}\n幅 = 0.5\n重み = 2 * ones(3)\n膜: 求める 24x2, 始め 幅 * 輪",
        f"{SHORT}\n軽く: sum(重み) * mean(膜^2)",
        "広さ (最良 sum(輪^2) / 24): mean(膜^2)"
    ))
    assert config["values"] == {"重み": "2 * ones(3)"}
    assert config["constants"]["幅"] == 0.5
    assert [*config["constants"]] == ["角", "輪", "幅"]


@pytest.mark.parametrize(("row", "term"), [
    # 毎回引き直す乱数, 求める値, 範囲から引く座標
    ("形 = normal(3)", ""),
    ("形 = 2 * y", ""),
    ("形 = s * ones(3)", ""),
    # 変わる値を使う途中の量を使う
    ("元 = 2 * y\n形 = 元 + 1", ""),
    # 微分する相手
    ("形 = ones(3)", " + sum(d(sum(形^2), 形))")
])
def test_changing_rows_cannot_be_the_start(row: str, term: str) -> None:
    """
    学習の間に変わる値は, 始めの値に使えないことを伝える. 微分する相手にした量
    も, 決まっている値に移すと微分できなくなるので, 移さない
    """
    fault, = read_compose(
        f"s: 0..1\ny: 求める 3\n{row}\nx: 求める 3, 始め 形",
        f"差: mean((s * x - y)^2){term}"
    ).faults
    assert fault.text == "x: 求める 3, 始め 形"
    assert fault.message == (
        "始めの値の式: 形 は、学習の間に変わる値です。ここで使えるのは、決まって"
        "いる値だけです。"
    )
