"""
役割「式で組み立てる」の, 学習の後に測った値を渡す行で, 渡した件の間で混ぜる計算を
書き出す前に伝えることを確認するテスト
"""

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
    ("d(mean(A(見た)^2), 見た)", "d(sum(A(見た)^2), 見た)"),
    ("d(mean(A(見た)^2) / 2, 見た)", "d(sum(A(見た)^2) / 2, 見た)"),
    ("d(sum(A(見た)) * sum(見た), 見た)", ""), ("d(sum(A(見た))^2, 見た)", ""),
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
    refused = [formula for formula, _ in MIXED if "d(mean" not in formula]
    allowed = [*ALONE, *(fixed for _, fixed in MIXED if fixed)]
    stopped = [formula for formula in [*refused, *allowed]
               if found.definition_errors({**definition, "uses": {
                   "結果": {"formula": formula, "takes": {"見た": None}}
               }}, nets)]
    assert stopped == refused
