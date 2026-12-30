"""
役割「式で組み立てる」で, 件を選んだ値と全ての件の値を一緒に計算する式を, 学習の前に
見つけて止めることのテスト
"""

import pytest

from test_compose_same_calls import read_value
from test_compose_sized import cases, sized_reading


@pytest.mark.parametrize("text, first, second", [
    ("P[1:] * P", "P[1:] (件数 - 1)", "P (件数)"),
    ("P[1:-1] - P[:-1]", "P[1:-1] (件数 - 2)", "P[:-1] (件数 - 1)"),
    ("P[:5] + P", "P[:5] (多くて 5 件)", "P (件数)"),
    ("P[1:, 0] * P[:, 0]", "P[1:, 0] (件数 - 1)", "P[:, 0] (件数)"),
    ("mse(P[1:], P)", "P[1:] (件数 - 1)", "P (件数)"),
    ("where(P[1:] > 0, P, 0)", "P[1:] > 0 (件数 - 1)", "P (件数)"),
    ("transpose(P[1:]) @ P", "transpose(P[1:]) (件数 - 1)", "P (件数)"),
    ("cat(P[1:], P, dim=1)", "P[1:] (件数 - 1)", "P (件数)"),
    ("stack(P[1:], P)", "P[1:] (件数 - 1)", "P (件数)"),
    ("diff(P, dim=0) - P", "diff(P, dim=0) (件数 - 1)", "P (件数)"),
    ("E(P[1:]) - P", "E(P[1:]) (件数 - 1)", "P (件数)"),
    ("次 - P", "次 (件数 - 1)", "P (件数)")
])
def test_uneven_rows_are_told(text: str, first: str, second: str) -> None:
    """
    件の数が違う値どうしの計算は, 数の違いを書いた文で止める
    """
    fault = sized_reading(f"次 = P[1:]\n答え = {text} + 0 * sum(次)").faults[0]
    assert fault.message.endswith(
        f"{first} と {second} は、件の数が違うので計算できません。どちらも同じ数"
        "の件を選んでください。"
    )


@pytest.mark.parametrize("text", [
    "P[1:] - P[:-1]", "P[2:] - 2 * P[1:-1] + P[:-2]", "diff(P, dim=0) - P[1:]",
    "P[1:] * mean(P, dim=0)", "P[-1:] * P", "P[:1] * P", "P[0] * P",
    "(P[1:] - P[:-1]) / (x[1:] - x[:-1])", "cat(P[1:], P)",
    "cat(P[1:], P[:1]) * P", "P[1:] @ transpose(P)", "P[:, 1:] - P[:, :-1]",
    # 件の数が偶数なら計算できる
    "P[::2] * P[1::2]",
    # 全ての件を並べた正方の表なら計算できる
    "P * transpose(P)"
])
def test_even_rows_are_read(text: str) -> None:
    """
    件の数がそろう式と, 件の数しだいでそろう式は, 今までどおり読む
    """
    reading = sized_reading(f"答え = {text}")
    assert not [*reading.faults, *reading.unfit]


@pytest.mark.parametrize("text, hint", [
    ("(P[1:] - P[:-1]) / x[1:, 0]", "x[1:, 0] を「x[1:, 0:1]」と書くと"),
    ("P[1:] * mean(P[1:], dim=1)", "keepdim=True"),
    ("P[1:, None] * P", "軸の数が違うので計算できません。")
])
def test_rows_facing_other_axes_are_told(text: str, hint: str) -> None:
    """
    件を選んだ後の値でも, 件の並ぶ軸が別の軸と重なる計算を, 軸のそろえ方を付けて止
    める
    """
    fault = sized_reading(f"答え = {text}").faults[0]
    assert hint in fault.message


def test_told_ways_can_be_read() -> None:
    """
    伝えた書き方は, そのまま読めて, 計算もできる
    """
    pytest.importorskip("torch")
    reading = sized_reading("答え = (P[1:] - P[:-1]) / x[1:, 0:1]")
    assert not reading.faults
    assert read_value(reading, cases(7)).shape == (6, 6)


def test_loops_are_checked_by_their_states() -> None:
    """
    繰り返しの中の式も, 状態の大きさから見分ける
    """
    names = "場: 3 回, 始め P, 次 {}"
    assert not sized_reading(
        names.format("場 * 0.9") + "\n答え = 場[-1]"
    ).faults
    told = sized_reading(names.format("場 + 場[1:]") + "\n答え = 場[-1]").faults
    assert "件の数が違うので計算できません" in told[0].message


@pytest.mark.parametrize("way", [
    "softmax(P[:, 0], dim=-1)", "log_softmax(P[:, 0])", "sort(P[:, 0])",
    "cumsum(P[:, 0], dim=-1)", "argsort(P[:, 0])",
    # 直してよい所と, 直すと値が変わる所に, 同じ列がある式
    "P[:, 0] - mean(P[:, 0], dim=-1, keepdim=True)"
])
def test_told_ways_keep_the_axis(way: str) -> None:
    """
    件の並ぶ軸に沿って計算した値には, 沿う軸が変わらない書き方を伝える

    P[:, 0:1] と書くと, 長さ 1 の軸に沿った計算になって, 値が変わる
    """
    pytest.importorskip("torch")
    fixed = f"reshape({way}, -1, 1)"
    fault = sized_reading(f"答え = P * ({way})").faults[0]
    told = sized_reading(f"答え = P * {fixed}")
    assert f"「{fixed}」と書くと" in fault.message
    assert not told.faults
    values = cases(7)
    line = read_value(sized_reading(f"答え = {way}"), values)
    assert (read_value(told, values) == values["P"] * line[:, None]).all()


@pytest.mark.parametrize("way", [
    "cumsum(P[:, 0], dim=0)", "sin(P[:, 0])", "softmax(P[:, 0], dim=0)",
    "P[:, 0] / max(P[:, 0], dim=0, keepdim=True)"
])
def test_columns_are_kept_where_the_axis_stays(way: str) -> None:
    """
    沿う軸が変わらない計算には, 今までどおり, 列を選ぶ所の直し方を伝える
    """
    fault = sized_reading(f"答え = P * ({way})").faults[0]
    assert "P[:, 0] を「P[:, 0:1]」と書くと" in fault.message
