"""
役割「式で組み立てる」の, 「=」で書いた決まった形を, 求める値の始めの値や最良の
値の式で使う書き方のテスト
"""

from typing import Optional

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


@pytest.mark.parametrize(("row", "moving"), [
    # 求める値, 範囲から引く座標, 求める値を使う途中の量
    ("形 = 2 * y", "y"), ("形 = s * ones(3)", "s"),
    ("元 = 2 * y\n形 = 元 + 1", "y"),
    # 乱数を「:」にしても, 求める値が残る
    ("揺れ = normal(3)\n形 = 揺れ + y", "y")
])
def test_changing_rows_cannot_be_the_start(row: str, moving: str) -> None:
    """
    学習の間に変わる値は, 始めの値に使えないことを伝える
    """
    fault, = read_compose(
        f"s: 0..1\ny: 求める 3\n{row}\nx: 求める 3, 始め 形",
        "差: mean((s * x - y)^2)"
    ).faults
    assert fault.text == "x: 求める 3, 始め 形"
    assert fault.message == (
        f"始めの値の式: 形 の計算には、学習の間に変わる {moving} が要るので、使え"
        "ません。ここで使えるのは、決まっている値と、入れたデータと、それだけから"
        "計算する値です。"
    )


@pytest.mark.parametrize(("rows", "measure"), [
    ("揺れ = normal(3)\nx: 求める 3, 始め 揺れ", None),
    # 乱数を使う途中の量から始める行が 2 つあっても, 直すのは乱数の行だけ
    ("揺れ = normal(3)\n形 = 2^2 * 揺れ\nx: 求める 3, 始め 形\n"
     "y: 求める 3, 始め 形 + 1", None),
    ("揺れ = normal(3)\nx: 求める 3", "大きさ (最良 mean(揺れ)): mean(x)")
])
def test_drawn_row_is_fixed_by_a_colon(
    rows: str, measure: Optional[str]
) -> None:
    """
    毎回引き直す乱数から始める課題では, 乱数の行を「:」に替えれば 1 回だけ引くこ
    とを伝える. そのとおりに直すと, 直す所が残らない
    """
    terms = "差: mean(x^2)" + (" + mean(y^2)" if "y: " in rows else "")
    fault, = read_compose(rows, terms, measure).faults
    assert fault.text == "揺れ = normal(3)"
    assert fault.example == "揺れ: normal(3)"
    assert "計算のたびに引き直す乱数" in fault.message
    fixed = rows.replace(fault.text, fault.example)
    assert read_compose(fixed, terms, measure).faults == []


@pytest.mark.parametrize("middle", ["", "元 = 形 + 1\n"])
def test_row_of_a_slope_needs_a_twin_to_start(middle: str) -> None:
    """
    モデルを学習する課題では, d で微分する相手にした量は, 決まっている値に移すと微
    分できなくなる. 同じ式の行を足す書き方を伝え, そのとおりに直すと, 直す所が残
    らない
    """
    start = "元" if middle else "形"
    model = "s: 0..1\nf: モデル s -> 3\n"
    row = f"x: 求める 3, 始め {start}"
    terms = "差: mean(x^2) + sum(d(sum(形^2), 形)) + mean(f(s)^2)"
    fault, = read_compose(
        f"{model}形 = 2^2 * ones(3)\n{middle}{row}", terms
    ).faults
    assert fault.text == row
    assert "形 は、d( ) で微分する相手にした量" in fault.message
    assert "「形の始め: 2^2 * ones(3)」の行を足して" in fault.message
    assert read_compose(
        f"{model}形 = 2^2 * ones(3)\n形の始め: 2^2 * ones(3)\n"
        + middle.replace("形", "形の始め") + row.replace("始め 形", "始め 形の始め"),
        terms
    ).faults == []


def test_row_of_a_slope_starts_a_direct_task() -> None:
    """
    値を直接求めるだけの課題では, d で微分する相手にした量を, 途中の量のまま始め
    の値に使える
    """
    reading = read_compose("形 = 2^2 * ones(3)\nx: 求める 3, 始め 形",
                           "差: mean(x^2) + sum(d(sum(形^2), 形))")
    assert reading.faults == [] and reading.values == {"形": "2^2 * ones(3)"}
    assert reading.unknowns["x"]["start"] == "形"


@pytest.mark.parametrize("middle", ["", "元 = 形 + 1\n"])
@pytest.mark.parametrize("body", ["ones(3", "foo(3)", "ones(3) +* 2"])
def test_only_the_unread_row_is_told(body: str, middle: str) -> None:
    """
    式を読めない行の量から始めるときは, 読めない行の直す所だけを伝える
    """
    start = "元" if middle else "形"
    fault, = read_compose(
        f"形 = {body}\n{middle}x: 求める 3, 始め {start}", "差: mean(x^2)"
    ).faults
    assert fault.text == f"形 = {body}"
