# 途中の量に測った値を渡しながら, 範囲全体の図も受け取る行を確かめるテスト
import pytest

from ml_quest.compose import Reading, compose_config, read_compose
from ml_quest.compose_check import used_names
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.compose_takes import cut_book
from ml_quest.formula_syntax import parse_formula

# 雑音を足した始めの値と条件から, 棒の場所と時刻での温度を当てる課題
NAMES = """
x, t: 0..1
u: モデル 8 -> 2
W: モデル 6 -> 複素数 3
b: モデル 3 -> 1
波 = 始め + 0.1 * noise(始め)
形 = cat(波, 条件, dim=1)
"""
TERMS = """
差: mse(u(cat(形, 場所, 時刻, dim=1))[:, :1], 温度)
波の差: mse(real(sum(W(形), dim=1, keepdim=True)) + b(cat(場所, 時刻, 温度, dim=1)), 温度)
"""
DATA = {"始め": [4], "条件": [2], "場所": [1], "時刻": [1], "温度": [1]}
SPREAD = "u(cat(形, x, t, dim=1))[:, :1]"

# 観測も答えも範囲の座標から式で作り, 観測から元の値を求める課題 (データは無い)
MADE = """
a, x: 0..1
F: モデル 5 -> 1
観測 = cat(sin(a), sin(2 * a), sin(3 * a), sin(4 * a), dim=1)
"""
MADE_TERMS = "差: mse(F(cat(観測, x, dim=1)), sin(6 * a * x))"


def used(line: str) -> Reading:
    """
    学習の後に使う値の行を書いた課題を読む関数

    Parameters
    ----------
    line: str
        使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(NAMES, TERMS, "", uses=line, data=DATA)

    return reading


@pytest.mark.parametrize(("given", "formula"), [
    ("形", SPREAD), ("波, 条件", SPREAD),
    ("形", f"{SPREAD} <= 0.5"), ("形", f"{SPREAD} * x")
])
def test_handed_rows_spread_over_the_range(given: str, formula: str) -> None:
    """
    途中の量に測った値を渡す行でも, 渡さない座標は範囲全体に並べる. 図の点の数は, 渡
    した値の件の数から作り, 渡す値を計算する式の中は使わない
    """
    reading = used(f"図 ({given} を渡す): {formula}")
    assert not reading.faults and not reading.unfit
    made = compose_config(reading)["uses"]["図"]
    assert made["takes"] == dict.fromkeys(given.split(", "))
    assert made["written"] == formula
    assert [axis["count"] for axis in made["axes"]] == [128, 128]
    tree = parse_formula(made["formula"], reading.models, mixed=True)
    shapes = Shapes(reading, DATA, OUTSIDE)
    book = cut_book(shapes.book, given.split(", "))
    assert used_names(tree, book) & {"x", "t", "始め", *DATA} <= {
        *given.split(", ")
    }
    assert shapes.tree(tree) == [None, 1, 128, 128]
    note, = reading.notes
    assert "1 件につき 128 x 128 の値になります。" in note.message


@pytest.mark.parametrize("given", ["形", "波, 条件"])
def test_spot_line_hands_the_same_values(given: str) -> None:
    """
    決めた場所の値だけを計算する行も, 同じ値と場所を渡す行にする. その行を足すと, 直
    す所が無く, 同じ文はもう出ない
    """
    line = f"図 ({given} を渡す): {SPREAD}"
    spot = (f"好きな場所の値 ({given}, 場所, 時刻 を渡す): "
            "u(cat(形, 場所, 時刻, dim=1))[:, :1]")
    note, = used(line).notes
    assert f"「{spot}」の行も書いてください。" in note.message
    both = used(f"{line}\n{spot}")
    assert not both.faults and not both.unfit
    assert "好きな場所" not in "".join(note.message for note in both.notes)


@pytest.mark.parametrize("placed", ["x, t", "x"])
def test_places_are_not_handed_with_values_from_data(placed: str) -> None:
    """
    データから決まる値と範囲の座標は, 行の数が違うので一緒には渡せない. 座標を外した
    行を出し, その行なら範囲全体の図になる
    """
    fault, = used(f"図 (形, {placed} を渡す): {SPREAD}").faults
    told = placed.replace(", ", "、")
    assert f"{told} を渡す名前から外すと、1 件につき 128 x 128 の" in fault.message
    assert fault.example == f"図 (形 を渡す): {SPREAD}"
    assert not used(fault.example).faults


@pytest.mark.parametrize(("line", "told", "example"), [
    # 図にできない式は, 座標を渡しても外しても使えない
    (f"図 (形, x を渡す): d({SPREAD}, x)", "両方は使えません", ""),
    (f"図 (形 を渡す): d({SPREAD}, x)", "両方は使えません", ""),
    # 渡した値のほかに計算に要るデータも渡す
    (f"図 (波 を渡す): {SPREAD}", "条件 も測った値として一緒に渡すか",
     f"図 (波, 条件 を渡す): {SPREAD}"),
    # 測った値を渡す行では, 輪郭のファイルを受け取れない
    (f"図 (形 を渡す)(輪郭): {SPREAD} <= 0", "「形 を渡す」と「輪郭」は、一緒に",
     f"図 (形 を渡す): {SPREAD} <= 0")
])
def test_other_handed_rows_are_told(
    line: str, told: str, example: str
) -> None:
    """
    範囲全体の図にできない行は, 直す所と, 直した行を出す. 出した行はそのまま使える
    """
    fault, = used(line).faults
    assert told in fault.message and fault.example == example
    assert not example or not used(example).faults


def test_complex_values_give_real_places() -> None:
    """
    複素数の値を渡すときも, 並べる座標は実数にする
    """
    reading = read_compose(
        f"{NAMES}波の形 = W(形)", TERMS.replace("W(形)", "波の形"), "", data=DATA,
        uses="図 (波の形 を渡す): real(sum(波の形, dim=1, keepdim=True)) + "
             "b(cat(x, t, x * t, dim=1))"
    )
    assert not reading.faults
    assert "real(波の形[:, 0])" in reading.values["並べた_x"]


def test_observations_made_by_formulas_are_handed() -> None:
    """
    観測を式で作って学ぶ課題でも, 本物の観測を渡して, 範囲全体の図を受け取れる. 決め
    た場所の値だけが要るときの行も出す
    """
    formula = "F(cat(観測, x, dim=1))"
    reading = read_compose(MADE, MADE_TERMS, "", data={},
                           uses=f"図 (観測 を渡す): {formula}")
    assert not reading.faults and not reading.unfit
    made = compose_config(reading)["uses"]["図"]
    assert made["written"] == formula and made["takes"] == {"観測": None}
    assert made["axes"] == [{"name": "x", "low": 0, "high": 1, "count": 200}]
    note, = reading.notes
    spot = f"好きな場所の値 (観測, x を渡す): {formula}"
    assert "1 件につき 200 個の値になります。" in note.message
    assert f"「{spot}」" in note.message
    again = read_compose(MADE, MADE_TERMS, "", uses=spot, data={})
    assert not again.faults and "axes" not in (
        compose_config(again)["uses"]["好きな場所の値"]
    )


def test_beside_values_are_spread_with_handed_values() -> None:
    """
    横に並べる値も, 渡した値から, 同じ点での値の図にする
    """
    reading = used("温度 2 つ (形 を渡す、u(cat(形, x, t, dim=1))[:, 1:] と並べる): "
                   f"{SPREAD}")
    item = reading.uses["温度 2 つ"]
    assert not reading.faults
    assert item["beside"][0] == item["formula"].replace("[:, :1], -1",
                                                        "[:, 1:], -1")


def test_answers_beside_follow_the_picture() -> None:
    """
    横に並べる正解は, 主な値の図にした座標だけを広げ, 件ごとに違うほかの座標は, 件ご
    との値のままにする. 主な値が 1 件ごとの値なら, 横の値も広げない
    """
    reading = read_compose(
        MADE, MADE_TERMS, "", data={}, uses="図 (観測 を渡す、sin(6 * a * x) と並べ"
        "る): F(cat(観測, x, dim=1))"
    )
    assert not reading.faults
    text, = reading.uses["図"]["beside"]
    tree = parse_formula(text, reading.models, mixed=True)
    shapes = Shapes(reading, {}, OUTSIDE)
    names = used_names(tree, shapes.book)
    assert "a" in names and "x" not in names
    assert shapes.tree(tree) == [None, 200]
    reading = read_compose(
        f"{MADE}G: モデル 4 -> 1", f"{MADE_TERMS}\n値の差: mse(G(観測), a)", "",
        uses="推定 (観測 を渡す、a と並べる): G(観測)", data={}
    )
    assert not reading.faults
    assert reading.uses["推定"] == {"formula": "G(観測)", "beside": ["a"],
                                  "takes": {"観測": None}}
