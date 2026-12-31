"""
役割「式で組み立てる」で, 件を選んだ値と全ての件の値を一緒に計算する式を, 学習の前に
見つけて止めることのテスト
"""

from pathlib import Path

import pytest

from ml_quest import attach_data, inspect_data
from ml_quest.compose_role import read_composed
from test_compose_same_calls import read_value
from test_compose_sized import cases, sized_reading
from test_folder_pairs import started, written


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
    ("次 - P", "次 (件数 - 1)", "P (件数)"),
    # 長さ 1 の軸も広げない関数
    ("mse(P[:1], P[1:])", "P[:1] (1 件)", "P[1:] (件数 - 1)"),
    ("huber(P[:1, 0], P[:, 0])", "P[:1, 0] (1 件)", "P[:, 0] (件数)"),
    ("nce(P[1:], P)", "P[1:] (件数 - 1)", "P (件数)"),
    ("mean(cosine(P[:3], P[:2]))", "P[:3] (多くて 3 件)",
     "P[:2] (多くて 2 件)"),
    # 同じ文字を付けた軸
    ("sum(einsum('ij,ij->i', P, P[1:]))", "P (件数)", "P[1:] (件数 - 1)"),
    ("sum(einsum('ij,jk->ik', transpose(P[1:]), P))",
     "transpose(P[1:]) (件数 - 1)", "P (件数)"),
    ("sum(einsum('ij,ij->i', x, P[:, 0:1][:8]))", "x (件数)",
     "P[:, 0:1][:8] (多くて 8 件)"),
    # 件ごとの番号と組にする関数
    ("ce(P[1:], argmax(P, dim=1))", "P[1:] (件数 - 1)",
     "argmax(P, dim=1) (件数)"),
    ("sum(sum_at(P, argmax(P[1:], dim=1), 6))", "P (件数)",
     "argmax(P[1:], dim=1) (件数 - 1)")
])
def test_uneven_rows_are_told(text: str, first: str, second: str) -> None:
    """
    件の数が違う値どうしの計算は, 数の違いを書いた文で止める
    """
    fault = sized_reading(f"次 = P[1:]\n答え = {text} + 0 * sum(次)").faults[0]
    assert (f"{first} と {second} は、件の数が違うので計算できません。どちらも同じ数"
            "の件を選んでください。") in fault.message


@pytest.mark.parametrize("text", [
    "P[1:] - P[:-1]", "P[2:] - 2 * P[1:-1] + P[:-2]", "diff(P, dim=0) - P[1:]",
    "P[1:] * mean(P, dim=0)", "P[-1:] * P", "P[:1] * P", "P[0] * P",
    "(P[1:] - P[:-1]) / (x[1:] - x[:-1])", "cat(P[1:], P)",
    "cat(P[1:], P[:1]) * P", "P[1:] @ transpose(P)", "P[:, 1:] - P[:, :-1]",
    # 件の数が偶数なら計算できる
    "P[::2] * P[1::2]",
    # 全ての件を並べた正方の表なら計算できる
    "P * transpose(P)",
    # 1 つの数は, どの大きさの値とも比べられる
    "mse(P[1:], 0)", "mse(P[1:], P[:-1])", "mse(P[:1], P[-1:])",
    "kl(P[1:], 2 * P[1:], P[1:, 0] > 0)", "einsum('ij,ij->i', P[1:], P[:-1])",
    "einsum('ij,kj->ik', P[1:], P)", "einsum('i,j->ij', P[1:, 0], P[:, 0])",
    "einsum('ij,ij->i', P[:1], P[:1])", "sum_at(P, argmax(P, dim=1), 6)",
    "ce(P[1:], argmax(P[1:], dim=1))"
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
    ("P[1:, None] * P", "軸の数が違うので計算できません。"),
    ("mse(x[1:], P[1:, 0])", "P[1:, 0] を「P[1:, 0:1]」と書くと"),
    ("bce(P[1:, 0], P[1:, 1:2])", "P[1:, 0] を「P[1:, 0:1]」と書くと"),
    ("cosine(P[1:], P[0])", "軸の数が違うので計算できません。")
])
def test_rows_facing_other_axes_are_told(text: str, hint: str) -> None:
    """
    件を選んだ後の値でも, 件の並ぶ軸が別の軸と重なる計算を, 軸のそろえ方を付けて止
    める
    """
    fault = sized_reading(f"答え = {text}").faults[0]
    assert hint in fault.message


@pytest.mark.parametrize("text, few, wide", [
    ("mse({}, P[1:])", "P[:1]", "P[1:]"), ("mse(P, {})", "P[0]", "P"),
    ("huber(2 * P[1:], {})", "zeros(6)", "(2 * P[1:])"),
    ("sum(einsum('ij,ij->i', {}, P))", "P[-1:]", "P")
])
def test_stretched_values_are_told(text: str, few: str, wide: str) -> None:
    """
    長さ 1 の軸も広げない関数に, 1 件を全ての件と比べるつもりの値を渡すと, 広げて渡
    す書き方を伝える. 伝えた書き方は, そのまま読めて, 計算もできる
    """
    pytest.importorskip("torch")
    fixed = f"{few} + 0 * {wide}"
    fault = sized_reading(f"答え = {text.format(few)}").faults[0]
    assert f"{few} を「{fixed}」と書いてください。" in fault.message
    reading = sized_reading(f"答え = {text.format(fixed)}")
    assert not [*reading.faults, *reading.unfit]
    assert read_value(reading, cases(7)).isfinite()


@pytest.mark.parametrize("text", [
    "mse(E(点), P)", "sum(einsum('ij,ij->i', 倍, P))"
])
def test_searched_row_fits_one_item(text: str) -> None:
    """
    求める 1 件の値と全ての件を比べる式は, データが 1 件の課題なら計算できるので止めな
    い. データから選んだ 1 件とは, どの課題でも比べられない
    """
    rows = f"点: 求める 1 x 6\n倍 = 2 * 点\n答え = {text} + sum(点)"
    assert not sized_reading(rows).faults
    [fault] = sized_reading(rows.replace("P", "P[1:]")).faults
    assert "(1 件) と P[1:] (件数 - 1) は、件の数が違う" in fault.message


@pytest.mark.parametrize("count", [1, 2, 12])
def test_searched_row_is_told_by_the_count(
    tmp_path: Path, count: int
) -> None:
    """
    求める 1 件の値と全ての件を比べる式は, 入れたデータが 1 件のときだけ計算できる. 2
    件以上なら, 学習の前にデータを読む確認で, 広げて計算する書き方を伝える
    """
    torch = pytest.importorskip("torch")
    source = tmp_path / "table.csv"
    source.write_text("a,b\n" + "0.5,1.5\n" * count, "utf-8")
    problem = attach_data(started(), str(source))
    names = "点: 求める 1 x 2\nQ = cat(a, b, dim=1)"
    told = {}
    for text in ("mse(点, Q)", "mse(点 + 0 * Q, Q)"):
        wrote = written(problem, (names, f"近さ: {text}"))
        reading = read_composed(wrote)
        assert not [*reading.faults, *reading.unfit]
        told[text] = "".join(item["message"] for item in (
            inspect_data(wrote)["findings"]
        ) if item["id"].endswith("compose.names"))
        reading.values["答え"] = reading.terms["近さ"]["formula"]
        held = {"点": torch.zeros(1, 2), "a": torch.ones(count, 1),
                "b": torch.ones(count, 1)}
        if told[text]:
            with pytest.raises(ValueError, match="形が違います"):
                read_value(reading, held)
        else:
            assert read_value(reading, held) == 1

    # 伝えた書き方なら, 何件でも計算できる
    first, second = told.values()
    assert not second and (
        "点 を「点 + 0 * Q」と書いてください。" in first if count > 1
        else not first
    )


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
