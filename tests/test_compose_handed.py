"""
役割「式で組み立てる」の, 学習の後に測った値を渡す行で, 学習のときと違う数の件を
渡すと計算できない行を伝えることを確認するテスト
"""

import math
import re

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_handed import other_count, passed_part
from ml_quest.compose_lines import Reading

# 荷重を受けた 32 個の点の形を, 3 重対角の連立方程式を少しずつ直しながら求める課題
# の, 式で使うもの (件の数の 64 を, 途中の式にも書いたもの), 小さくするもの, 使う値
SOLVED = """硬さ = exp(1.5 * normal(64, 33))
力 = normal(64, 32)
伸び: cat(eye(32), zeros(1, 32)) - cat(zeros(1, 32), eye(32))
行列 = transpose(伸び) @ (reshape(硬さ, 64, 33, 1) * reshape(伸び, 1, 33, 32))
対角 = 硬さ[:, :32] + 硬さ[:, 1:]
G: モデル 33 -> 32
解: 6 回, 始め zeros(64, 32, 1), 次 解 + reshape(G(硬さ), 64, 32, 1) * (\
reshape(力, 64, 32, 1) - 行列 @ 解) / reshape(対角, 64, 32, 1)"""
LEFT = "残り: mean((reshape(力, 64, 32, 1) - 行列 @ 解[-1])^2)"
SHAPE = "解いた形 (硬さ, 力 を渡す): 解[-1][:, :, 0]"

# 雑音の入った値から元の値を当てる課題の, 初めの行と, 小さくするもの
SEEN = ("元 = uniform(256, 3)\n見た = 元 + 0.1 * normal(256, 3)\n"
        "A: モデル 3 -> 3\n")
NEAR = "差: mse(A(見た), 元)"


def read(names: str, uses: str, terms: str = NEAR) -> Reading:
    """
    データを使わない課題を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    uses: str
        学習の後に使う値
    terms: str = NEAR
        小さくするもの

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names, terms, uses=uses)

    return reading


def followed(names: str, uses: str, terms: str = NEAR) -> tuple[str, str]:
    """
    直した行の例を, 書いた行に写す関数

    Parameters
    ----------
    names: str
        式で使うもの
    uses: str
        学習の後に使う値
    terms: str = NEAR
        小さくするもの

    Returns
    ----------
    texts: tuple[str, str]
        例を写した後の, 式で使うものと学習の後に使う値
    """
    rows = {"names": names.split("\n"), "uses": uses.split("\n")}
    for fault in read(names, uses, terms).faults:
        rows[fault.field][fault.line - 1] = fault.example

    return "\n".join(rows["names"]), "\n".join(rows["uses"])


def test_counts_in_every_row_are_told() -> None:
    """
    件の数を書いた全ての行で, どの数を何に直すかを伝え, そのとおりに直すと通ること

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    table, solved = read(SOLVED, SHAPE, LEFT).faults
    assert (table.line, solved.line) == (4, 7)
    assert table.message == (
        "「解いた形」で渡す 硬さ、力 の件数は、学習のときの 64 件と同じとは限りま"
        "せん。この行は 64 件のときしか計算できないので、reshape(硬さ, 64, 33, 1) "
        "の 64 を -1 に替えてください。"
    )
    assert ("zeros(64, 32, 1) を reshape(力, -1, 32, 1) * 0 に、"
            "reshape(G(硬さ), 64, 32, 1) の 64 を -1 に、") in solved.message
    assert solved.example == (
        "解: 6 回, 始め reshape(力, -1, 32, 1) * 0, 次 解 + reshape(G(硬さ), -1, 3"
        "2, 1) * (reshape(力, -1, 32, 1) - 行列 @ 解) / reshape(対角, -1, 32, 1)"
    )

    # 使う値の式に書いた数と, 横に並べる値に書いた数
    uses = ("解いた形 (硬さ, 力 を渡す、reshape(力, 64, 32) と並べる): "
            "reshape(解[-1], 64, 32)")
    names, uses = followed(SOLVED, uses, LEFT)
    assert uses == ("解いた形 (硬さ, 力 を渡す、reshape(力, -1, 32) と並べる): "
                    "reshape(解[-1], -1, 32)")
    assert not read(names, uses, LEFT).faults


@pytest.mark.parametrize("rows, formula, line, example", [
    ("z: 5 回, 始め zeros(256, 3), 次 z + A(見た)", "z[-1]", 4,
     "z: 5 回, 始め 見た * 0, 次 z + A(見た)"),
    ("z: 5 回, 始め zeros(256, 5), 次 z + A(見た)[:, :1]", "z[-1]", 4,
     "z: 5 回, 始め 見た[:, :1] * ones(1, 5) * 0, 次 z + A(見た)[:, :1]"),
    ("z: 5 回, 始め zeros(256, 1, 2), 次 z + mean(A(見た))", "z[-1] + reshape("
     "A(見た)[:, 0], -1, 1, 1)", 4, "z: 5 回, 始め reshape(見た[:, 0], -1, 1, 1) "
     "* ones(1, 1, 2) * 0, 次 z + mean(A(見た))"),
    ("広い = cat(A(見た), ones(256, 1), dim=1)", "広い", 4,
     "広い = cat(A(見た), 見た[:, :1] * 0 + 1, dim=1)"),
    ("件: 256\n広い = cat(A(見た), zeros(件, 1), dim=1)", "広い", 5,
     "広い = cat(A(見た), 見た[:, :1] * 0, dim=1)"),
    ("和 = 2 * (A(見た) + zeros(256, 3))", "和", 4,
     "和 = 2 * (A(見た) + (見た * 0))"),
    ("z = normal(256, 8)\nG: モデル 3, 8 -> 4\n作る = G(見た, z)", "作る", 4,
     "z = noise(見た[:, :1] * ones(1, 8))"),
    ("z = normal(256, 8)\nG: モデル 見た, z -> 4", "G", 4,
     "z = noise(見た[:, :1] * ones(1, 8))"),
    ("台: zeros(256, 3)\n和 = 台 + A(見た)", "和", 4, "台: zeros(1, 3)"),
    ("番 = argmax(見た, dim=1)\n一つ = A(見た)[arange(256), 番]", "一つ", 5,
     "一つ = sum(A(見た) * one_hot(番, 3), dim=1)")
])
def test_made_rows_follow_the_given_count(
    rows: str, formula: str, line: int, example: str
) -> None:
    """
    決まった件の数だけ 0, 1, 乱数, 番号を並べる行に, 渡した値と同じ件の数だけ計算す
    る書き方を出し, そのとおりに直すと通ること

    Parameters
    ----------
    rows: str
        足す行
    formula: str
        使う値の式
    line: int
        直す行の番号
    example: str
        直した行の例

    Returns
    ----------
    None
    """
    names, uses = SEEN + rows, f"結果 (見た を渡す): {formula}"
    terms = f"{NEAR}\n大きさ: 0.01 * mean(({formula})^2)"
    fault, = read(names, uses, terms).faults
    assert (fault.field, fault.line, fault.example) == ("names", line, example)
    assert "学習のときの 256 件と同じとは限りません" in fault.message
    assert not read(*followed(names, uses, terms), terms).faults


def test_only_the_count_is_changed() -> None:
    """
    件の数と同じ大きさの, 件でない軸は直さないことと, 直し方を作れない行では, 件の
    数を書いた行の名前を伝えること

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = ("元 = uniform(64, 64)\n見た = 元 + 0.1 * normal(64, 64)\n"
             "A: モデル 64 -> 64\n目盛り = reshape(arange(64), 1, 64)\n"
             "絵 = reshape(A(見た) * 目盛り, 64, 8, 8)")
    fault, = read(names, "結果 (見た を渡す): 絵").faults
    assert fault.example == "絵 = reshape(A(見た) * 目盛り, -1, 8, 8)"

    fault, = read(SEEN + "台: normal(256, 3)\n和 = 台 + A(見た)",
                  "結果 (見た を渡す): 和").faults
    assert (fault.line, fault.example) == (5, "")
    assert fault.message.endswith(
        "この行は 256 件のときしか計算できないので、台 に書いた 256 を使わず、どの件数"
        "を渡しても計算できる式に替えてください。"
    )


@pytest.mark.parametrize("names, use", [
    # 件をまたいで並べ直す式 (行に 64 は無い)
    ("A: モデル 3 -> 1", "reshape(A(見た), 8, 8)"),
    # 学習のときの件に 1 つずつ決まる, 求める値
    ("重み: 求める 64 x 3\nA: モデル 3 -> 3", "A(見た) * 重み")
])
def test_a_count_that_is_not_written_is_not_pointed_at(
    names: str, use: str
) -> None:
    """
    件の数を書いていない行では, 無い数を指さずに, どの件数でも計算できる式に替える
    ように伝えること

    Parameters
    ----------
    names: str
        足す行
    use: str
        使う値の式

    Returns
    ----------
    None
    """
    rows = f"元 = uniform(64, 3)\n見た = 元 + 0.1 * normal(64, 3)\n{names}"
    term = f"差: mean(({use})^2)"
    fault, = read(rows, f"結果 (見た を渡す): {use}", term).faults
    assert fault.message.endswith(
        "この行は 64 件のときしか計算できないので、どの件数を渡しても計算できる式に替"
        "えてください。"
    )
    assert not fault.example


@pytest.mark.parametrize("rows, formula, example", [
    ("z: 5 回, 始め noise(元), 次 z + A(見た)", "z[-1]",
     "z: 5 回, 始め noise(見た), 次 z + A(見た)"),
    ("z: 5 回, 始め 0 * 元, 次 z + A(見た)", "z[-1]",
     "z: 5 回, 始め 0 * 見た, 次 z + A(見た)"),
    ("広い = cat(A(見た), 元[:, :1] * 0, dim=1)", "広い",
     "広い = cat(A(見た), 0 * 見た[:, :1], dim=1)"),
    ("大きい = cat(元, 元, dim=1)\nG: モデル 6, 3 -> 3\n"
     "作る = G(noise(大きい), 見た)", "作る",
     "作る = G(noise(見た[:, :1] * ones(1, 6)), 見た)")
])
def test_sizes_are_borrowed_from_the_given_value(
    rows: str, formula: str, example: str
) -> None:
    """
    答えを知りたい量の大きさだけを借りる行では, その量も渡すように求めず, 渡した値
    から大きさを借りる書き方を出し, そのとおりに直すと通ること

    Parameters
    ----------
    rows: str
        足す行
    formula: str
        使う値の式
    example: str
        直した行の例

    Returns
    ----------
    None
    """
    names, uses = SEEN + rows, f"結果 (見た を渡す): {formula}"
    terms = f"{NEAR}\n大きさ: 0.01 * mean(({formula})^2)"
    reading = read(names, uses, terms)
    fault, = reading.faults
    assert (fault.field, fault.example) == ("names", example)
    assert not reading.notes
    assert not read(*followed(names, uses, terms), terms).faults


def test_shared_draws_are_given_together() -> None:
    """
    渡す値を作るときに引いた乱数を後でも使う課題では, 引き直す書き方でなく, 一緒に
    渡す書き方を伝えること

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = ("道 = normal(64, 4, 4)\n記号 = randint(2, 64, 4, 1)\n"
             "受け = (道 @ 記号)[:, :, 0] + 0.1 * normal(64, 4)\n"
             "A: モデル 4, 16 -> 4\n読む = A(受け, reshape(道, 64, 16))")
    term = "差: mse(読む, 記号[:, :, 0])"
    fault, = read(names, "読んだ記号 (受け を渡す): 読む", term).faults
    assert fault.message.startswith("道 は、受け を作るときにも使った乱数です。")
    assert fault.example == "読んだ記号 (受け, 道 を渡す): 読む"

    # 一緒に渡した後は, 件の数を書いた行だけが残る
    fault, = read(names, fault.example, term).faults
    assert fault.example == "読む = A(受け, reshape(道, -1, 16))"
    assert not read(*followed(names, "読んだ記号 (受け, 道 を渡す): 読む", term),
                    term).faults

    # 隠す印は, 元の値の大きさだけを使って引いても, 印のほうを渡す
    names = ("元 = uniform(256, 3)\n印 = uniform_noise(元) > 0.3\n"
             "隠した = 元 * 印\nR: モデル 3, 3 -> 3")
    term = "差: mse(R(隠した, 1.0 * 印), 元)"
    reading = read(names, "埋めた (隠した を渡す): R(隠した, 1.0 * 印)", term)
    fault, = reading.faults
    assert fault.example == "埋めた (隠した, 印 を渡す): R(隠した, 1.0 * 印)"
    assert fault not in reading.notes
    assert not read(names, fault.example, term).faults


@pytest.mark.parametrize("names, uses", [
    # 渡さない行, 件の数に合わせて変わる行, 件の数を書いた行を渡した後で使わない行
    (SEEN + "絵 = reshape(A(見た), 256, 3, 1)", "結果: 絵"),
    (SEEN + "絵 = reshape(A(見た), -1, 3, 1)", "結果 (見た を渡す): 絵"),
    (SEEN + "絵 = reshape(元, 256, 3, 1)", "結果 (見た を渡す): A(見た)"),
    # 1 件分だけの表と, それを足す, 件が 1 つだけの課題
    (SEEN + "台: normal(1, 3)\n和 = 台 + A(見た)", "結果 (見た を渡す): 和"),
    ((SEEN + "台: normal(1, 3)\n和 = 台 + A(見た)").replace("256", "1"),
     "結果 (見た を渡す): 和"),
    # 一度に渡す全ての件から 1 件ずつ計算する課題
    ("点 = normal(500, 2)\nA: モデル 2 -> 3", "結果 (点 を渡す): A(点)"),
])
def test_counts_that_change_nothing_pass(names: str, uses: str) -> None:
    """
    渡す件の数が違っても計算できる課題では, 何も伝えないこと

    Parameters
    ----------
    names: str
        式で使うもの
    uses: str
        学習の後に使う値

    Returns
    ----------
    None
    """
    term = NEAR if "見た" in names else "差: mean(A(点)^2)"
    reading = read(names, uses, term)
    assert not reading.faults
    assert not [note for note in reading.notes if "件のとき" in note.message]


def test_a_single_item_is_noted() -> None:
    """
    渡す値を 1 件だけで作る課題は, 学習はできるので止めず, 推論で使えないことと直し
    方だけを伝え, そのとおりに直すと何も伝えないこと

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = (SEEN + "絵 = reshape(A(見た), 256, 3, 1)").replace("256", "1")
    uses = "結果 (見た を渡す): 絵"
    reading = read(names, uses)
    assert not reading.faults
    note, = reading.notes
    assert note.message == (
        "学習はできますが、このままでは「結果」を推論の段階で使えません。この行は 1 件"
        "のときしか計算できないので、reshape(A(見た), 1, 3, 1) の 1 を -1 に替えてくだ"
        "さい。"
    )
    assert note.example == "絵 = reshape(A(見た), -1, 3, 1)"
    fixed = read(names.replace(note.text, note.example), uses)
    assert not fixed.faults and not fixed.notes

    # 条件が 1 件だけで, ほかの値が 64 件の課題. 式に書いた 1 は件の数ではない
    names = "点 = uniform(64, 2)\n条件 = uniform(1, 1)\nK: モデル 3 -> 1"
    use = "K(cat(条件 * ones(64, 1), 点, dim=1))"
    note, = read(names, f"答え (条件 を渡す): {use}",
                 f"差: mean({use}^2)").notes
    assert note.message.endswith(
        "この行は 1 件のときしか計算できないので、どの件数を渡しても計算できる式に替え"
        "てください。"
    )


def test_the_tried_count_meets_no_size() -> None:
    """
    試す件の数が, 式に書いた数とも, それを足したり掛けたりした大きさとも同じになら
    ないこと

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = (SEEN + "G: モデル 3 -> 811\n"
             "広い = cat(G(見た)[:, :2], zeros(257, 260)[:256], dim=1)")
    for text, uses, term in ((SOLVED, SHAPE, LEFT), (
        names, "結果 (見た を渡す): 広い", f"{NEAR}\n大きさ: mean(広い^2)"
    )):
        uses = re.sub(r" \(.*?を渡す\)", "", uses)
        reading = read(text, uses, term)
        assert not reading.faults
        names = ["硬さ", "力"] if "硬さ" in text else ["見た"]
        item, = reading.uses.values()
        passed = passed_part(reading, {}, {**item, "takes": names})
        count = other_count(passed)
        sizes = {int(number) for number in re.findall(r"\d+", text)}
        assert count > sum(sizes)
        assert all(count % part for part in range(2, math.isqrt(count) + 1))
