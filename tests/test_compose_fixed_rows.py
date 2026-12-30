# 学習の後に使う値で, 行の数が決まっている求める値 (品ごとの特徴の表など) を, 件や点
# ごとの値とそのままつなぐ行を, 書き出す前に止め, 1 行を選ぶ行を例に出すことを確かめ
# るテスト
import pytest

from ml_quest.compose import Reading, read_compose

# 品ごとと材料ごとの特徴を求めながら, 場所と高さでの値を当てる課題
NAMES = """
x, t: 0..1
z: 求める 12 x 4
w: 求める 3 x 2
F: モデル 6 -> 1
G: モデル 8 -> 1
"""
TERMS = """
差: mse(F(cat(z[品], 場所, 高さ, dim=1)), 値) + 0.0001 * mean(z^2)
両方: mse(G(cat(z[品], w[材料], 場所, 高さ, dim=1)), 値)
"""
DATA = {"品": [], "材料": [], "場所": [1], "高さ": [1], "値": [1]}

# 書いた式と, 例に出す行の式. 番号で選ぶと使えない式では, 1 行目を並べる
FIXED = [
    ("F(cat(z, x, t, dim=1))", "F(cat(z[品], x, t, dim=1))"),
    ("F(cat(z, 場所, 高さ, dim=1))", "F(cat(z[品], 場所, 高さ, dim=1))"),
    ("F(cat(2 * tanh(z), x, t, dim=1))",
     "F(cat(2 * tanh(z[品]), x, t, dim=1))"),
    ("G(cat(z, w, x, t, dim=1))", "G(cat(z[品], w[材料], x, t, dim=1))"),
    ("G(cat(z[品], w, x, t, dim=1))",
     "G(cat(z[品], w[材料], x, t, dim=1))"),
    ("z[:, :1] * x", "z[品][:, :1] * x"), ("z + 値", "z[品] + 値"),
    ("F(cat(z[2:3], x, t, dim=1))",
     "F(cat(z[2:3] * (x * 0 + 1), x, t, dim=1))"),
    ("d(F(cat(z, x, t, dim=1)), x)",
     "d(F(cat(z[0:1] * (x * 0 + 1), x, t, dim=1)), x)"),
    # 選ぶ行が決まらなければ, 直した行は出さない
    ("F(cat(z[2:5], x, t, dim=1))", "")
]


def used(line: str, names: str = NAMES) -> Reading:
    """
    学習の後に使う値の行を書いた課題を読む関数

    Parameters
    ----------
    line: str
        使う値の行
    names: str = NAMES
        名前の欄

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names, TERMS, "", uses=line, data=DATA)

    return reading


@pytest.mark.parametrize(("formula", "fixed"), FIXED)
def test_tables_are_not_joined_with_rows(formula: str, fixed: str) -> None:
    """
    件や点の数は使うときに変わるので, 行の数が決まっている表とはつなげない. 例に
    出した行には, 直す所が無い
    """
    fault, = used(f"図: {formula}").faults
    assert "行と決まっていますが、" in fault.message
    assert fault.example == (f"図: {fixed}" if fixed else "")
    if fixed:
        assert not used(fault.example).faults


def test_message_names_the_values() -> None:
    """
    どの値の行の数が合わないかと, 学習の式と同じ選び方を伝える
    """
    fault, = used("図: G(cat(z, w, x, t, dim=1))").faults
    assert fault.message == (
        "z は 12 行、w は 3 行と決まっていますが、x、t は範囲の点ごとの値なので、"
        "行の数が合わず、一緒に渡せません。学習の式と同じように z[品]、w[材料] と"
        "書くと、1 件に 1 行を選べます。"
    )


def test_outline_is_drawn_for_each_item() -> None:
    """
    輪郭の行にも, 1 件に 1 行を選ぶ行を出す. 1 行目だけを使う行も, そのまま書ける
    """
    fault, = used("形 (輪郭): F(cat(z, x, t, dim=1)) <= 0").faults
    assert "z[品] と書くと、1 件に 1 行を選べます。" in fault.message
    assert fault.example == "形 (輪郭): F(cat(z[品], x, t, dim=1)) <= 0"
    for line in (fault.example,
                 "形 (輪郭): F(cat(z[0:1] * (x * 0 + 1), x, t, dim=1)) <= 0"):
        assert not used(line).faults


def test_row_in_the_names_is_pointed_at() -> None:
    """
    学習では使わない途中の量の中にあれば, 使う値でなく, その行の直した例を出す
    """
    fault, = used("図: 2 * 形", NAMES + "形 = F(cat(z, x, t, dim=1))").faults
    assert fault.field == "names"
    assert fault.example == "形 = F(cat(z[品], x, t, dim=1))"
    assert not used("図: 2 * 形", NAMES + fault.example).faults


@pytest.mark.parametrize("formula", [
    "z", "z @ transpose(z)", "one_hot(品, 12) @ z", "sum(z, dim=1)",
    "cat(z, z * 2, dim=1)", "w[材料] * 値", "z[:1, 0] * x"
])
def test_tables_that_fit_are_kept(formula: str) -> None:
    """
    表だけの計算と, 件ごとの行との掛け算や, 1 つの数との掛け算は止めない
    """
    assert not used(f"図: {formula}").faults


def test_tables_with_a_row_for_each_item_are_kept() -> None:
    """
    荷物ごとに積むかを求める課題では, 表の全ての行を 1 度に使うので, 求める値の行と
    データの行がそろう. 範囲の点とはそろわない
    """
    names, terms = "x: 0..1\n積む: 求める 5 x 1, 0..1", "価値: -sum(積む * 値)"
    for formula, count in [("sum(積む * 場所)", 0), ("積む * 場所", 0),
                           ("cat(積む, 場所, dim=1)", 0), ("積む * x", 1)]:
        reading = read_compose(names, terms, "", uses=f"重さ: {formula}",
                               data=DATA)
        assert sum("行と決まっています" in fault.message
                   for fault in reading.faults) == count


def test_one_row_is_not_joined_with_rows() -> None:
    """
    全ての件で使う 1 行の値は, 番号で選ばなくても, データとそのままはつなげない. 足
    し算と掛け算なら, 件の数だけ広がるので止めない
    """
    names = "b: 求める 1 x 4\nF: モデル 5 -> 1"
    lined = "F(cat(b * (場所 * 0 + 1), 場所, dim=1))"

    def faults(formula: str, term: str, more: str = "") -> list:
        reading = read_compose(names + more, f"差: mse({term}, 値)", "",
                               uses=f"答え: {formula}", data=DATA)

        return reading.faults

    bare = "F(cat(b, 場所, dim=1))"
    fault, = faults(bare, lined)
    assert "b は 1 行と決まっていますが、場所 は 1 件ごとの値" in fault.message
    assert fault.example == f"答え: {lined}"
    for formula in (lined, "b * 場所", "b + 場所", "b @ transpose(b)"):
        assert not faults(formula, lined)

    # 途中の量に書いても, 学習で使わない行なら同じ
    row = f"\n途中 = {bare}"
    fault, = faults("途中", lined, row)
    assert fault.field == "names"

    # 1 件しか無いデータの課題では, 学習でもそのままつなぐ
    assert not faults(bare, bare) and not faults("途中", "途中", row)
