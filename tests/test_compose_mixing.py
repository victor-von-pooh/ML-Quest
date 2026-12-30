"""
役割「式で組み立てる」の, 学習の後に測った値を渡す行で, 渡した件の間で混ぜる計算を
書き出す前に伝えることを確認するテスト
"""

import re

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading

# 雑音の入った値から元の値を当てる課題の, 途中の量, 初めの行と, 小さくするもの
VALUES = {"元": "uniform(16, 3)", "見た": "元 + 0.1 * normal(16, 3)",
          "番": "randint(3, 7)"}
NAMES = "\n".join([*(f"{name} = {text}" for name, text in VALUES.items()),
                   "軸: uniform(5, 3)", "A: モデル 3 -> 3"])
NEAR = "差: mse(A(見た), 元)"

# 渡した件の間で混ぜる式と, 直した行の式 (この行だけでは直せなければ空)
MIXED = [
    ("A(見た) - mean(見た, dim=0)", "A(見た) - 平均"),
    # 1 件の中の値の数で割っていた平均は, 合計をその数で割る
    ("d(mean(A(見た)^2), 見た)", "d(sum(A(見た)^2) / 3, 見た)"),
    ("d(mean(A(見た)^2) / 2, 見た)", "d(sum(A(見た)^2) / 3 / 2, 見た)"),
    ("d(mean(sum(A(見た)^2, dim=1)), 見た)",
     "d(sum(sum(A(見た)^2, dim=1)), 見た)"),
    ("d(mean(A(見た)^2, dim=0)[0], 見た)", "d(sum(A(見た)^2, dim=0)[0], 見た)"),
    ("見た - 0.1 * d(mse(A(見た), 0 * 見た), 見た)",
     "見た - 0.1 * d(sum((A(見た) - 0 * 見た)^2) / 3, 見た)"),
    ("d(mae(A(見た), 見た), 見た)", "d(sum(abs(A(見た) - 見た)) / 3, 見た)"),
    ("d(huber(A(見た), 0 * 見た), 見た)", ""),
    # 平均を求める値に替えると微分が 0 になる式は, 1 件の中だけでまとめる
    ("d(log(mean(A(見た)^2)), 見た)",
     "d(sum(log(mean(A(見た)^2, dim=1))), 見た)"),
    ("d(1 / mse(A(見た), 見た), 見た)",
     "d(sum(1 / mean((A(見た) - 見た)^2, dim=1)), 見た)"),
    ("d(log(huber(A(見た), 見た)), 見た)", ""),
    ("A(見た) - 0.1 * mse(A(見た), 見た)", ""),
    # 件の軸に違う文字を付けた積は, 全ての件どうしを掛けて足す
    ("einsum('ij,kj->i', A(見た), 見た)", "einsum('ij,ij->i', A(見た), 見た)"),
    ("A(見た) * reshape(einsum('ij, kj -> i', A(見た), 見た), -1, 1)",
     "A(見た) * reshape(einsum('ij,ij->i', A(見た), 見た), -1, 1)"),
    ("A(見た) - einsum('ij->j', A(見た))", ""),
    ("d(einsum('ij,kj->', A(見た), 見た), 見た)", ""),
    ("d(sum(A(見た)) * sum(見た), 見た)",
     "d(sum(sum(A(見た), dim=1) * sum(見た, dim=1)), 見た)"),
    ("d(sum(A(見た))^2, 見た)", "d(sum(sum(A(見た), dim=1)^2), 見た)"),
    ("A(見た) @ transpose(見た)", "sum(A(見た) * 見た, dim=1)"),
    ("sort(A(見た), dim=0)", ""), ("sort(A(見た), dim=0)[:5]", ""),
    ("cumsum(A(見た), dim=0)", ""), ("A(見た) / std(見た, dim=0)", ""),
    ("mean(A(見た), dim=0)", ""), ("A(見た)[0]", "")
]

# 1 件だけを渡しても同じ答えになる式
ALONE = ["sort(A(見た), dim=1)", "A(見た) - mean(見た, dim=1, keepdim=True)",
         "A(見た) @ transpose(軸 - mean(軸, dim=0))",
         "A(見た) - mean(1.0 * 番)", "A(見た) + 0 * mean(見た, dim=0)",
         # 合計に決まった数を掛けても, 1 件ずつの傾きのまま
         "d(sum(A(見た)^2) / 16 - 2 * sum(見た), 見た)",
         "d(sum((A(見た) - 見た)^2) / 3, 見た)", "A(見た) + mse(軸, 0 * 軸)",
         # 件の軸に同じ文字を付けた積と, 件ではない表との積
         "einsum('ij,ij->i', A(見た), 見た)", "einsum('ij,kj->ik', A(見た), 軸)",
         "d(einsum('ij,ij->', A(見た), 見た), 見た)",
         "d(-sum(A(見た)^2, dim=0)[0], 見た)",
         "d(sum(sum(A(見た)^2, dim=0) * mean(軸, dim=0)), 見た)"]


def read(
    use: str, more: str = "", term: str = "", names: str = NAMES
) -> Reading:
    """
    見た値を渡す課題を読む関数

    Parameters
    ----------
    use: str
        使う値の式
    more: str = ""
        「式で使うもの」に足す行
    term: str = ""
        「小さくするもの」に足す行
    names: str = NAMES
        「式で使うもの」の初めの行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose("\n".join(filter(None, [names, more])),
                           "\n".join(filter(None, [NEAR, term])),
                           uses=f"結果 (見た を渡す): {use}")

    return reading


@pytest.mark.parametrize("formula, fixed", MIXED)
def test_mixing_given_rows_is_told(formula: str, fixed: str) -> None:
    """
    乱数で作った値を渡す課題でも, 件の間で混ぜる計算を断り, 直した行を出すこと

    Parameters
    ----------
    formula: str
        件の間で混ぜる式
    fixed: str
        直した行の式

    Returns
    ----------
    None
    """
    fault, = read(formula).faults
    assert "1 件だけを渡す推論の段階では" in fault.message or (
        "件ごとの値にならず、全ての件で 3 の値 1 つに" in fault.message
    )
    assert fault.example == (f"結果 (見た を渡す): {fixed}" if fixed else "")


@pytest.mark.parametrize("formula", ALONE)
def test_rows_apart_are_free(formula: str) -> None:
    """
    1 件の中だけの計算と, 渡さない値をまとめる計算は断らないこと

    Parameters
    ----------
    formula: str
        1 件だけでも同じ答えになる式

    Returns
    ----------
    None
    """
    assert not read(formula).faults


def test_told_rows_leave_nothing_to_fix() -> None:
    """
    伝えたとおりに行を足すか替えると, 直す所が無くなること. 複素数の平均は, 複素数の
    求める値にすること

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    learned = "平均を求める: mean((見た - 平均)^2)"
    fault, = read("A(見た) - mean(見た, dim=0)").faults
    assert "「平均: 求める 3」を足し" in fault.message
    assert f"「{learned}」を足してください" in fault.message
    assert not read("A(見た) - 平均", "平均: 求める 3", learned).faults

    # 途中の量の行の中でまとめる課題
    row = "寄せた = 見た - mean(見た, dim=0, keepdim=True)"
    fault, = read("A(寄せた)", row).faults
    assert f"「{row}」を「寄せた = 見た - 平均」に替え" in fault.message
    assert "「平均: 求める 1 x 3」を足し" in fault.message
    assert not read("A(寄せた)", "寄せた = 見た - 平均\n平均: 求める 1 x 3",
                    learned).faults

    # 複素数の値を渡す課題
    names = ("元 = uniform(16, 3)\n見た = 元 * exp(1j * 元)\n"
             "A: モデル 3 -> 3, 複素数")
    fault, = read("A(見た) - mean(見た, dim=0)", names=names).faults
    learned = "平均を求める: mean(abs(見た - 平均)^2)"
    assert "「平均: 求める 3, 複素数」を足し" in fault.message
    assert f"「{learned}」を足してください" in fault.message
    assert not read("A(見た) - 平均", "平均: 求める 3, 複素数", learned,
                    names).faults


def test_size_of_the_slope_is_kept() -> None:
    """
    平均の微分を合計の微分に直すと, 1 件の中の値の数だけ大きくなる. 1 件の中の値の数
    でも割っていたときだけ, その数で割る理由を伝えること

    Returns
    ----------
    None
    """
    fault, = read("d(mean(A(見た)^2), 見た)").faults
    assert fault.message.endswith(
        "1 件の中の 3 個の値でも割っているので、合計を 3 で割ると、1 件だけを渡し"
        "たときと同じ大きさになります。"
    )
    fault, = read("d(mean(A(見た)^2, dim=0)[0], 見た)").faults
    assert fault.message.endswith("1 件ごとの傾きになります。")

    # 複素数の差は, 大きさの 2 乗を合計する
    names = ("元 = uniform(16, 3)\n見た = 元 * exp(1j * 元)\n"
             "A: モデル 3 -> 3, 複素数")
    fault, = read("d(mse(A(見た), 見た), 見た)", names=names).faults
    assert "d(sum(abs(A(見た) - 見た)^2) / 3, 見た)" in fault.example


def test_lost_slopes_are_not_told() -> None:
    """
    平均の log の微分で, 平均を求める値に替えると微分が 0 になる. 1 件の中だけでまと
    めるように伝えること. 件ごとの値から平均を引く式なら, 今までどおり, 平均を求める
    値に替えること

    Returns
    ----------
    None
    """
    told = ("平均や合計は、まず 1 件の中だけで取ってください。それを全ての件で合"
            "計 (sum) してから微分すると、1 件ごとの傾きになります。")
    fault, = read("d(log(mean(A(見た)^2)), 見た)").faults
    assert fault.message.endswith(told)

    # 足し引きした項のうち, 平均を使う項だけを直す
    fault, = read("d(log(mean(A(見た)[:, 0] + 2) * 3) - sum(見た), 見た)").faults
    fixed = "d(sum(log((A(見た)[:, 0] + 2) * 3)) - sum(見た), 見た)"
    assert fault.example == f"結果 (見た を渡す): {fixed}"
    assert not read(fixed).faults

    # 途中の量の行に書いた平均は, 書き方だけを伝える
    fault, = read("見た - 傾き", "量 = mean(A(見た)^2)\n傾き = d(log(量), 見た)"
                  ).faults
    assert "「mean(A(見た)^2)」は" in fault.message and not fault.example
    assert f"{told}例えば、d(log(mean(z^2)), x) は、" in fault.message
    fault, = read("d(sum((A(見た) - mean(A(見た), dim=0))^2), 見た)").faults
    assert "「平均: 求める 3」を足し" in fault.message
    assert fault.example.endswith("d(sum((A(見た) - 平均)^2), 見た)")

    # 画像のように軸の多い値は, 1 列に並べてからまとめる
    names = ("元 = uniform(8, 1, 4, 4)\n見た = 元 + 1\n"
             "A: モデル 1 x 4 x 4 -> 1 x 4 x 4")
    fault, = read("d(log(mean(A(見た)^2)), 見た)", names=names).faults
    fixed = "d(sum(log(mean(reshape(A(見た)^2, -1, 16), dim=1))), 見た)"
    assert fault.example == f"結果 (見た を渡す): {fixed}"
    assert not read(fixed, names=names).faults


def test_whole_pictures_keep_the_written_formula() -> None:
    """
    渡した値から範囲全体の図を作る行でも, 点を並べた長い式でなく, 書いた式を直した行
    を出し, その行と足す行を書くと範囲全体の図になることを確かめる関数

    Returns
    ----------
    None
    """
    names = "a, x: 0..1\nF: モデル 3 -> 1\n観測 = cat(sin(a), cos(a), dim=1)"
    terms = "差: mse(F(cat(観測, x, dim=1)), sin(6 * a * x))"
    line = "図 (観測 を渡す): F(cat({}, x, dim=1))"
    fault, = read_compose(
        names, terms, "", uses=line.format("観測 - mean(観測, dim=0)"), data={}
    ).faults
    assert "「mean(観測, dim=0)」は、ほかの件の値も使って" in fault.message
    assert fault.example == line.format("観測 - 平均")
    fixed = read_compose(
        f"{names}\n平均: 求める 2",
        f"{terms}\n平均を求める: mean((観測 - 平均)^2)", "",
        uses=fault.example, data={}
    )
    assert not fixed.faults and not fixed.unfit
    assert [*fixed.ranged] == [fixed.uses["図"]["formula"]]


def test_a_single_given_row_is_noted() -> None:
    """
    渡す値を 1 件だけで作る課題は, 学習はできるので止めず, 確認を求める所で伝えるこ
    と

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    reading = read("A(見た) - mean(見た, dim=0)",
                   names=NAMES.replace("16", "1"))
    assert not reading.faults
    note, = reading.notes
    assert note.message.startswith(
        "学習はできますが、このままでは「結果」を推論の段階で使えません。「mean(見た, "
        "dim=0)」は、ほかの件の値も使って計算するので"
    )


def test_told_formulas_are_stopped_by_training() -> None:
    """
    断る式は, 学習の始めに止まる式と同じ. 直した式と断らない式なら, 学習を始められ
    ること

    平均の微分は, 渡した件の数で割った値になるが, 学習の始めの確かめでは止まらない.
    推論では, 渡す件の数だけ答えが変わるので, 書き出す前に断る

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = pytest.importorskip("ml_found.compose")
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    definition = {
        "models": {"A": {}}, "values": VALUES,
        "constants": {"軸": torch.rand(5, 3).tolist()},
        "unknowns": {"平均": {"shape": [3]}},
        "terms": {"差": {"formula": "mse(A(見た), 元)"},
                  "平均を求める": {"formula": "mean((見た - 平均)^2)"}}
    }
    nets = {"A": torch.nn.Linear(3, 3)}
    refused = [formula for formula, _ in MIXED
               if not re.search(r"d\((mean|mse|mae|huber)", formula)]
    allowed = [*ALONE, *(fixed for _, fixed in MIXED if fixed)]
    stopped = [formula for formula in [*refused, *allowed]
               if found.definition_errors({**definition, "uses": {
                   "結果": {"formula": formula, "takes": {"見た": None}}
               }}, nets)]
    assert stopped == refused
