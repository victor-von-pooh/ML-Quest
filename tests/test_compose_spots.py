"""
式で組み立てる役割の, resample の場所に番号でなく座標を渡した式に, 書き出す前に確
認を求めることを確認するテスト
"""

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading

# 左右の写真. 横のずれを出すモデルと, 縦と横のずれを出すモデル
PHOTOS = {"left": [3, 32, 48], "right": [3, 32, 48]}
SHIFT = ("D: モデル 6 x 32 x 48 -> 1 x 32 x 48\n"
         "ずれ = D(cat(left, right, dim=1))[:, 0]\n"
         "縦 = reshape({}, 1, 32, 1)\n横 = reshape({}, 1, 1, 48)\n"
         "場所 = reshape(stack({}, dim=3), -1, 1, 32, 48, 2)\n"
         "作った = resample(right, 場所)")
FLOW = ("F: モデル 6 x 32 x 48 -> 2 x 32 x 48\n"
        "流れ = {}\n場所 = reshape(einsum('abcd->acdb', 流れ), -1, 1, 32, 48, 2)")
MODEL = "F(cat(left, right, dim=1))"


def warped(high: str, wide: str, pair: str) -> Reading:
    """
    横のずれを出して, 右の写真から左の写真を作る課題を読む関数

    Parameters
    ----------
    high: str
        縦の場所の式
    wide: str
        横の場所の式
    pair: str
        縦と横を並べる式

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(SHIFT.format(high, wide, pair),
                           "差: mean(abs(作った - left))", data=PHOTOS)

    return reading


@pytest.mark.parametrize(("high", "wide", "span"), [
    ("linspace(-1, 1, 32)", "linspace(-1, 1, 48)", "-1 から 1"),
    ("2 * arange(32) / 31 - 1", "2 * arange(48) / 47 - 1", "-1 から 1"),
    ("linspace(0, 1, 32)", "linspace(0, 1, 48)", "0 から 1"),
])
@pytest.mark.parametrize("pair", [
    "横 - ずれ, 縦 + 0 * ずれ", "縦 + 0 * ずれ, 横 - ずれ"
])
def test_coordinates_of_places_are_noticed(
    high: str, wide: str, span: str, pair: str
) -> None:
    """
    ほかの道具と同じ -1 から 1 の座標を渡すと, 左上の角だけを読む. エラーになら
    ないので, 番号の書き方と並べる順を伝える
    """
    reading = warped(high, wide, pair)
    note, = reading.notes
    assert reading.faults == [] and (note.field, note.line) == ("names", 6)
    assert f"resample の場所は、{span} の座標ではなく、0 から数えた" in note.message
    assert "right (件数 x 3 x 32 x 48) の左上の角の値だけを" in note.message
    assert f"{high} を linspace(0, 31, 32)" in note.message
    assert f"{wide} を linspace(0, 47, 48)" in note.message
    assert "と書き、縦、横の順に並べてください。" in note.message
    assert note.message.endswith("この計算のつもりなら、このままで構いません。")


@pytest.mark.parametrize(("flow", "fixed"), [
    ("tanh({})", "(tanh({}) + 1) * 31 / 2"),
    ("sigmoid({})", "sigmoid({}) * 31"),
    ("clip({}, -1, 1)", "(clip({}, -1, 1) + 1) * 31 / 2")
])
def test_bounded_places_are_noticed(flow: str, fixed: str) -> None:
    """
    -1 から 1 か 0 から 1 に収まる関数で場所を出すモデルにも, 番号への直し方を伝
    える
    """
    terms = "差: mean(abs(resample(right, 場所) - left))"
    before, after = flow.format(MODEL), fixed.format(MODEL)
    reading = read_compose(FLOW.format(before), terms, data=PHOTOS)
    note, = reading.notes
    assert reading.faults == [] and note.field == "terms"
    assert f"{before} を {after}、" in note.message
    fixed_reading = read_compose(FLOW.format(after), terms, data=PHOTOS)
    assert fixed_reading.faults == fixed_reading.notes == []


@pytest.mark.parametrize("place", [
    # 番号に直した座標と, 番号のままの場所
    "(linspace(-1, 1, 40) + 1) / 2 * 39", "39 * linspace(0, 1, 40)",
    "arange(40) - 0.5", "linspace(-19.5, 19.5, 40) + 19.5",
    # 決めた場所の周りの, 1 つ隣まで
    "20 + linspace(-1, 1, 5)", "中心 + linspace(-1, 1, 5)",
    # 範囲の分からない場所と, 端の 1 か所
    "中心 * linspace(-1, 1, 40)", "中心 + tanh(中心)", "0 * 中心",
    # 0 番と 1 番の間を読む, 少しの点
    "linspace(0, 1, 5)",
])
def test_numbered_places_are_accepted(place: str) -> None:
    """
    番号で書いた場所と, 範囲の決まらない場所には, 確認を求めない
    """
    reading = read_compose(
        "波: 求める 40\n中心: 求める 1, 0..39",
        f"差: sum(resample(波, stack({place}, dim=-1))^2) + sum(中心)"
    )
    assert reading.faults == reading.notes == []


def test_places_on_a_line_are_noticed() -> None:
    """
    音や軌道のように 1 つの軸から値を取り出す式では, 並べる順を書かない
    """
    note, = read_compose(
        "波: 求める 40\n遅れ: 求める",
        "差: sum(resample(波, stack(linspace(-1, 1, 40) + 遅れ, dim=-1))^2)"
    ).notes
    assert note.message.startswith(
        "resample の場所は、-1 から 1 の座標ではなく、0 から数えた番号で書きます。"
        "このままだと、波 (40) の端の値だけを取り出します。全体から取り出すなら、"
        "linspace(-1, 1, 40) を linspace(0, 39, 40) と書いてください。"
    )


def test_short_tables_are_accepted() -> None:
    """
    値が 2 つか 3 つしか無い軸では, 端の値の間を読む正しい式なので, 確認を求めな
    い
    """
    reading = read_compose(
        "両端: 求める 2", "差: sum(resample(両端, stack(linspace(0, 1, 9), "
        "dim=-1))^2)"
    )
    assert reading.faults == reading.notes == []
