"""
役割「式で組み立てる」の, 番号を続けて選びながら選び方を学ぶ課題で, 選ぶ確率を
散らす行を勧める案内を確認するテスト
"""

import re

import pytest

from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import Fault, Reading

# 4 マスの道を 6 回動き, 右の端に着いた割合を増やす課題. {} は動きを選ぶ点数
WALK = """
P: モデル 4 -> 2
場所: 6 回, 始め randint(3, 64), 次 clip(場所 + 2 * pick({}) - 1, 0, 3)
前 = stop(場所[0:6])
右 = where(stop(場所[1:7]) > 前, 1, 0)
"""
SCORE = "P(one_hot(場所, 4))"
CHANCE = "動きのlog = log_softmax(P(one_hot(前, 4)))"
CHOSEN = "選んだlog = sum(動きのlog * one_hot(右, 2), dim=2)"
ARRIVED = "着く動きを増やす: -mean(sum(選んだlog, dim=0) * (場所[-1] == 3))"
MEASURE = "着いた割合 (大きいほど良い、最良の時点を選ぶ): mean(場所[-1] == 3)"
SPREAD = "散らす: 0.2 * (1 - progress) * mean(sum(exp({0}) * {0}, dim={1}))"


def walk(*rows: str, score: str = SCORE) -> str:
    """
    課題の「式で使うもの」を作る関数

    Parameters
    ----------
    *rows: str
        後ろに足す行
    score: str = SCORE
        pick に渡す点数

    Returns
    ----------
    names: str
        「式で使うもの」の答え
    """
    names = "\n".join([WALK.format(score).strip(), *rows])

    return names


def spread_notes(reading: Reading) -> list[Fault]:
    """
    直す所の無い課題の, 散らす行を勧める案内を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    notes: list[Fault]
        案内
    """
    assert [fault.sentence for fault in reading.faults] == []
    notes = [note for note in reading.notes
             if "選ぶ確率を散らす式が無いと" in note.message]

    return notes


def test_line_with_written_names_is_shown() -> None:
    """
    散らす式の無い課題では, 使う人が付けた名前を入れた 1 行を例に出す. 「最良の
    時点を選ぶ」を書いてあっても伝え, 足すと何も伝えない
    """
    names = walk(CHANCE, CHOSEN)
    note, = spread_notes(read_compose(names, ARRIVED, MEASURE))
    assert (note.field, note.line, note.text) == ("terms", 1, ARRIVED)
    assert note.example == SPREAD.format("動きのlog", -1)
    assert "「着く動きを増やす」は、続けて選んだ番号の結果から" in note.message
    assert "報酬の大きさに合わせて変えます。" in note.message
    assert "先に、" not in note.message

    fixed = read_compose(names, f"{ARRIVED}\n{note.example}", MEASURE)
    assert fixed.faults == fixed.notes == []
    term = compose_config(fixed)["terms"]["散らす"]
    assert term["weight"] == 0.2 and "progress" in term["formula"]


def test_unnamed_chance_is_named_first() -> None:
    """
    確率の log に名前が無ければ, 名前を付ける行も先に出す. 使ってある名前は避
    け, 計算する軸は書いたものにそろえる
    """
    chosen = ("選んだlog = sum(log_softmax(P(one_hot(前, 4)), dim=2) * "
              "one_hot(右, 2), dim=2)")
    names = walk(chosen, "確率のlog = 0 * 右")
    terms = f"{ARRIVED}\n散らす: 0.01 * mean(選んだlog^2)"
    note, = spread_notes(read_compose(names, terms, MEASURE))
    added = re.search("に「(確率のlog2 = .+?)」を足します。", note.message)
    assert added.group(1) == (
        "確率のlog2 = log_softmax(P(one_hot(前, 4)), dim=2)"
    )
    assert note.example == SPREAD.format("確率のlog2", 2).replace(
        "散らす", "散らす2"
    )
    assert spread_notes(read_compose(
        f"{names}\n{added.group(1)}", f"{terms}\n{note.example}", MEASURE
    )) == []


def test_line_moves_the_same_model() -> None:
    """
    式ごとに動かすモデルを分けた課題では, 足す行も同じモデルだけを動かす
    """
    names = walk(CHANCE, CHOSEN, "V: モデル 4 -> 1",
                 "見込み = V(one_hot(前, 4))[:, :, 0]")
    better = ("着く動きを増やす (P だけ): -mean(選んだlog * "
              "((場所[-1] == 3) - stop(見込み)))")
    terms = f"{better}\n見込み (V だけ): mean((見込み - (場所[-1] == 3))^2)"
    note, = spread_notes(read_compose(names, terms, MEASURE))
    assert note.example == SPREAD.format("動きのlog", -1).replace(
        "散らす", "散らす (P だけ)"
    )
    fixed = read_compose(names, f"{terms}\n{note.example}", MEASURE)
    assert spread_notes(fixed) == []
    assert fixed.terms["散らす"]["moves"] == ["P"]


@pytest.mark.parametrize("extra", [
    "散らす: 0.1 * mean(sum(exp(動きのlog) * 動きのlog, dim=2))",
    "散らす: -0.1 * mean(-sum(動きのlog * reshape(前 < 3, 6, -1, 1) * "
    "exp(動きのlog), dim=2))",
    "散らす: 0.1 * mean(sum(softmax(P(one_hot(前, 4))) * 動きのlog, dim=2))",
    "散らす: 0.1 * mean(sum(割合 * log(割合 + 0.0001), dim=2))",
    "散らす: 0.1 * mean(einsum('tbk,tbk->tb', 割合, 動きのlog))"
])
def test_written_spread_is_not_told(extra: str) -> None:
    """
    エントロピーを書いてある課題では, 書き方が違っても何も伝えない

    Parameters
    ----------
    extra: str
        散らす行
    """
    names = walk(CHANCE, CHOSEN, "割合 = softmax(P(one_hot(前, 4)))")
    assert spread_notes(read_compose(names, f"{ARRIVED}\n{extra}")) == []
    joined = f"{ARRIVED} + {extra.split(': ')[1]}".replace("+ -", "- ")
    assert spread_notes(read_compose(names, joined)) == []


@pytest.mark.parametrize(("score", "told"), [
    (f"{SCORE} - 100 * (reshape(場所, 64, 1) == [[0, 9]])", True),
    (f"log_softmax({SCORE})", True), ("P(one_hot(場所, 4) / 2)", True),
    (f"{SCORE} / 2", False), (f"log_softmax(0.5 * {SCORE})", False),
    (f"{SCORE} / 温度 - 100 * (reshape(場所, 64, 1) == [[0, 9]])", False),
    ("点数", False)
])
def test_written_temperature_is_not_told(score: str, told: bool) -> None:
    """
    選ぶ点数に温度を掛けた課題では伝えない. 選べない番号を外す引き算と, モデル
    に渡す値の割り算は, 温度とみなさない

    Parameters
    ----------
    score: str
        pick に渡す点数
    told: bool
        伝える課題か
    """
    names = walk(CHANCE, CHOSEN, "温度: 2", f"点数 = {SCORE} * (1 + progress)",
                 score=score)
    assert bool(spread_notes(read_compose(names, ARRIVED, MEASURE))) == told


@pytest.mark.parametrize(("names", "terms"), [
    # 1 回だけ選ぶ課題
    ("P: モデル 4 -> 3\n今 = one_hot(randint(4, 64), 4)\n手 = pick(P(今))\n"
     "手のlog = sum(log_softmax(P(今)) * one_hot(手, 3), dim=1)",
     "増やす: -mean(手のlog * (手 == 1))"),
    # 固定したモデルが選ぶ課題
    (walk("Q: モデル 4 -> 2", "学ぶlog = log_softmax(Q(one_hot(前, 4)))",
          "まねるlog = sum(学ぶlog * one_hot(右, 2), dim=2)").replace(
              "P: モデル 4 -> 2", "P: モデル 4 -> 2, 固定"),
     "まねる: -mean(まねるlog)"),
    # 選んだ番号の点数を, 着いたかに近づける課題 (確率の log を使わない)
    (walk(),
     "差: mean((sum(P(one_hot(前, 4)) * one_hot(右, 2), dim=2) - (場所[-1] == "
     "3))^2)")
])
def test_other_tasks_are_not_told(names: str, terms: str) -> None:
    """
    番号を続けて選びながら, 選び方を学ぶ課題でなければ, 何も伝えない

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    """
    assert spread_notes(read_compose(names, terms)) == []
