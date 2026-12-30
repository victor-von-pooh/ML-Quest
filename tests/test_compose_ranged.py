# 学習の後に使う値で, データと範囲の座標の両方を使う式を, 1 件が範囲全体の図になる式
# に書き換え, 値の形と, 決めた場所の値だけを計算する行を伝えることを確かめるテスト
import pytest

from ml_quest.compose import Reading, compose_config, read_compose
from ml_quest.compose_ranged import POINTS
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.formula_syntax import formula_names, parse_formula

# 始めの温度と材料の写真から, 棒の場所と時刻での温度を当てる課題. 使う値で, 範囲から
# 取る座標 (x, t, y, 点) を使う
NAMES = """
x, t: 0..1
y: -1..1
点: 2 列, -1..1
E: モデル 画像 1 x 16 x 16 -> 4
u: モデル 10 -> 2
b: モデル 4 -> 8
c: モデル 2 -> 8
形 = cat(始め, E(写真), dim=1)
U = u(cat(形, x, t, dim=1))
熱さ: 求める 1, 0..1
進む: 3 回, 始め 始め, 次 進む * 熱さ
"""
TERMS = """
差: mse(u(cat(形, 場所, 時刻, dim=1))[:, :1], 温度) + 0 * sum(進む[-1])
組: mse(sum(b(始め) * c(cat(場所, 時刻, dim=1)), dim=1, keepdim=True), 温度)
"""
DATA = {"始め": [4], "写真": [1, 16, 16], "場所": [1], "時刻": [1], "温度": [1]}

# 使う値の式と, 1 件の形
SPREAD = [
    ("U", [2, 128, 128]), ("U[:, 0]", [1, 128, 128]),
    ("U[:, :1] * 熱さ + 始め[:, :1]", [1, 128, 128]),
    ("where(始め[:, :1] > 0, U[:, :1], 0)", [1, 128, 128]),
    ("U[:, :1] * (x^2 + t^2 >= 0.1)", [1, 128, 128]),
    ("U[:, :1] <= 0.5", [1, 128, 128]),
    ("sum(b(始め) * c(cat(x, t, dim=1)), dim=1)", [1, 128, 128]),
    ("sum(b(始め) * c(点), dim=1)", [1, 128, 128]),
    ("u(cat(形, x, 0 * x + 0.5, dim=1))[:, :1]", [200]),
    ("u(cat(形, x, y * t, dim=1))[:, :1]", [1, 32, 32, 32]),
    ("sum(b(始め) * c(点 * x * t), dim=1)", [1, 32, 32, 32])
]

# 1 件ごとの値にならないか, 並べた点の座標をたどれない式と, 伝える文の一部
KEPT = [
    ("d(U[:, :1], x)", "両方は使えません"), ("at(U, x=0)", "両方は使えません"),
    ("U + noise(x)", "両方は使えません"), ("transpose(U)", "両方は使えません"),
    ("mean(U)", "全ての件で 1 つの数になっています"),
    ("cumsum(U, dim=0)", "ほかの件の値も使って計算する"),
    ("U @ transpose(U)", "件どうしを比べる値なので"),
    # 範囲の座標は, 件の軸が無い表の番号には使えない
    ("熱さ[int(x[:, 0])] * 始め[:, 0]", "両方は使えません")
]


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


@pytest.mark.parametrize(("formula", "size"), SPREAD)
def test_mixed_uses_spread_over_the_range(
    formula: str, size: list[int]
) -> None:
    """
    データと範囲の座標の両方を使う値は, 1 件が範囲全体の図になる. 点の数は, 座標だ
    けから決まる値の図とそろえる
    """
    reading = used(f"棒全体の温度: {formula}")
    assert not reading.faults and not reading.unfit
    made = compose_config(reading)["uses"]["棒全体の温度"]
    assert [*made] == ["formula", "written", "axes"]
    assert made["written"] == formula

    # 図の軸は, 動かす座標ごとの範囲と点の数
    counts = size if len(size) == 1 else size[1:]
    assert [axis["count"] for axis in made["axes"]] == counts
    for axis in made["axes"]:
        low = -1 if axis["name"][0] in "y点" else 0
        assert (axis["low"], axis["high"]) == (low, 1)

    # 座標の名前は, 並べた点の値に替わっている
    tree = parse_formula(made["formula"], reading.models, mixed=True)
    assert not {"x", "t", "y", "点", "U"} & {*formula_names(tree)}
    assert Shapes(reading, DATA, OUTSIDE).tree(tree) == [None, *size]
    note, = reading.notes
    shown = [*map(str, size[1:] if size[0] == 1 else size)]
    told = " x ".join(shown) + (" の" if len(shown) > 1 else " 個の")
    assert f"1 件につき {told}値になります。" in note.message


@pytest.mark.parametrize(("formula", "told"), KEPT)
def test_other_mixed_uses_are_refused(formula: str, told: str) -> None:
    """
    範囲全体の図にできない式は, 今までどおり書き出す前に伝える
    """
    fault, = used(f"値: {formula}").faults
    assert told in fault.message


def test_values_without_places_are_computed_once() -> None:
    """
    画像の特徴は, 点の数だけ計算し直さず, 1 件に 1 回計算した後に並べる
    """
    for text, part in [("U", "形"), (
        "u(cat(E(写真), 始め, x, t, dim=1))", "E(写真)"
    )]:
        formula = used(f"図: {text}").uses["図"]["formula"]
        size = 8 if part == "形" else 4
        assert formula.count(part) == 1
        assert (f"reshape({part}, -1, 1, {size}) * "
                f"ones(1, {POINTS[2] ** 2}, 1)") in formula


@pytest.mark.parametrize(("line", "spot"), [
    ("図: U[:, :1]", "u(cat(形, 場所, 時刻, dim=1))[:, :1]"),
    ("図: sum(b(始め) * c(cat(x, t, dim=1)), dim=1)",
     "sum(b(始め) * c(cat(場所, 時刻, dim=1)), dim=1)"),
    # 学習の式と同じ形でなければ, 座標の代わりに渡す列が決まらない
    ("図: u(cat(形, x, x, dim=1))", ""),
    ("図: sum(b(始め) * c(点), dim=1)", "")
])
def test_spot_line_is_told(line: str, spot: str) -> None:
    """
    決めた場所の値だけを計算する行を伝える. その行を足すと, 直す所が無く, 同じ文は
    もう出ない
    """
    note, = used(line).notes
    assert ("好きな場所の値: " in note.message) == bool(spot)
    if not spot:
        return
    assert f"「好きな場所の値: {spot}」の行も書いてください。表の 場所、時刻 の列" in (
        note.message
    )
    both = used(f"{line}\n好きな場所の値: {spot}")
    assert not both.faults and not both.unfit
    assert "好きな場所" not in "".join(note.message for note in both.notes)


def test_rows_that_draw_places_are_handed() -> None:
    """
    行ごとに引いた座標で学習する課題では, 引いた値の代わりに場所を渡す行を伝える
    """
    names = ("a, s: 0..1\nx = uniform_noise(始め[:, :1])\nt = uniform_noise("
             "始め[:, :1])\nu: モデル 6 -> 1\nU = u(cat(始め, x, t, dim=1))")
    terms = ("式: mean((d(U, t) - 0.1 * d(U, x, x))^2) + "
             "mean((at(U, t=0) - 1)^2)")
    line = "棒全体の温度: u(cat(始め, a, s, dim=1))"
    reading = read_compose(names, terms, "", uses=line, data={"始め": [4]})
    note, = reading.notes
    spot = "好きな場所の値 (x, t, 始め を渡す): u(cat(始め, x, t, dim=1))"
    assert not reading.faults and f"「{spot}」" in note.message
    again = read_compose(names, terms, "", uses=spot, data={"始め": [4]})
    assert not again.faults


def test_shape_of_each_item_is_told() -> None:
    """
    1 件ごとの輪郭は, まだファイルにできない. 印を消した行を出し, その行なら, 条件を
    満たす所の図になる
    """
    fault, = used("所 (輪郭): U[:, :1] <= 0.5").faults
    assert "1 件ごとの輪郭は、まだ受け取れません。" in fault.message
    assert fault.example == "所: U[:, :1] <= 0.5"
    assert not used(fault.example).faults


@pytest.mark.parametrize("given", ["始め", "始め, x, t", "x, t", "形"])
def test_rows_that_hand_data_are_written_plainly(given: str) -> None:
    """
    データか座標を渡すと書いた行には, 「を渡す」を消した行を出す. その行なら, 範囲
    全体の図になる. 途中の量を渡す行は, 消すと違う計算になるので勧めない
    """
    fault, = used(f"図 ({given} を渡す): U").faults
    told = "「を渡す」を消すと、1 件につき 128 x 128 の、範囲全体の値になります。"
    assert (told in fault.message) == (given != "形")
    if given == "形":
        return
    assert ("始め は、書かなくても" in fault.message) == ("始め" in given)
    assert fault.example == "図: U"
    assert not used(fault.example).faults


def test_handed_slopes_are_told_why() -> None:
    """
    範囲全体の図にできない式は, 「を渡す」を消しても使えないことを伝える
    """
    fault, = used("流れ (始め を渡す): d(U[:, :1], x)").faults
    assert "両方は使えません" in fault.message and fault.example == ""


def test_beside_values_are_spread_too() -> None:
    """
    横に並べる値も, 同じ点での値の図にする
    """
    reading = used("温度 2 つ (U[:, 1] と並べる): U[:, 0]")
    item = reading.uses["温度 2 つ"]
    assert not reading.faults and "x" not in item["beside"][0].split("(")
    assert item["beside"][0] == item["formula"].replace("[:, 0], -1, 1, 128",
                                                        "[:, 1], -1, 1, 128")
    made = compose_config(reading)["uses"]["温度 2 つ"]
    assert made["written"] == "U[:, 0]"
    assert made["beside"] == [{"formula": item["beside"][0],
                               "written": "U[:, 1]"}]


def test_values_of_a_row_have_no_axes() -> None:
    """
    範囲全体の図にしない値の設定には, 書き換える前の式も図の軸も足さない
    """
    reading = used("値 (始め と並べる): u(cat(形, 場所, 時刻, dim=1))")
    assert compose_config(reading)["uses"] == {"値": {
        "formula": "u(cat(形, 場所, 時刻, dim=1))", "beside": ["始め"]
    }}


@pytest.mark.parametrize("name", [
    "U", "x", "点", "始め", "写真", "E", "u", "形", "熱さ", "進む"
])
@pytest.mark.parametrize("formula", ["U", "U[:, :1]"])
def test_name_of_the_formula_is_not_reused(name: str, formula: str) -> None:
    """
    範囲全体の図の名前が, 式で使っている名前と同じなら, 別の名前にした行を出す

    Parameters
    ----------
    name: str
        座標, データ, モデル, 途中の量, 求める値, 繰り返しの値の名前
    formula: str
        使う値の式
    """
    fault, = used(f"{name}: {formula}").faults
    assert "式で使っている名前と同じです" in fault.message
    assert fault.example == f"{name}の見本: {formula}"
    assert used(fault.example).faults == []
