"""
損の差の表 (decision_<分割>) で決める判定のテスト
"""

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Optional

import pytest

from ml_quest.verdict import (
    BAD_SHAPE,
    MAX_SUMS,
    NO_DIFF_COUNTS,
    Evaluation,
    Verdict,
    decision_judgment,
    decision_verdict,
    judge_decision_row,
    sign_flip_tails,
    verdict_of,
)
from ml_quest.verdict_files import read_verdict

# 傘の課題の損得 (見逃しの損 5, 空振りの損 1) で, 答え合わせできた 11 日.
# 見逃しが 2 日, 空振りを避けた日が 8 日で, いつも持っていく場合と比べる
UMBRELLA_11 = {
    "rows": 11, "value": 10, "trivial_name": "いつも傘を持っていく場合",
    "trivial_value": 8, "diff_mean": 2 / 11, "diff_sd": 2.0,
    "diff_counts": [[5, 2], [-1, 8], [0, 1]], "better": "lower",
    "unit": "日", "where": "答え合わせできた",
}

# テスト用の 548 日 (見逃し 20 日, 空振り 74 日, 雨の日は 134 日).
# いつも持っていく場合 (損 414) と, いつも持っていかない場合 (損 670)
ALWAYS_CARRY = {
    "rows": 548, "value": 174, "trivial_name": "いつも傘を持っていく場合",
    "trivial_value": 414, "diff_mean": -240 / 548, "diff_sd": 1.3,
    "diff_counts": [[5, 20], [-1, 340], [0, 188]], "better": "lower",
    "unit": "日",
}
NEVER_CARRY = {
    "rows": 548, "value": 174,
    "trivial_name": "いつも傘を持っていかない場合", "trivial_value": 670,
    "diff_mean": -496 / 548, "diff_sd": 2.2,
    "diff_counts": [[-5, 114], [1, 74], [0, 360]], "better": "lower",
    "unit": "日",
}


# モデルの損が 200 の 100 行の, 差の値と行の数の組ごとの, 相手の損と判定と
# 文. near は 1 行だけ違う相手で, 良い向きの片側の確率が 1 になる
AGAINST: dict[str, tuple[list[list[int]], int, str, str]] = {
    "same": ([[0, 100]], 200, "unclear", ""),
    "win": ([[-5, 30], [1, 30], [0, 40]], 320, "good",
            "同じ 100 行で、{}の損は 320 でした。モデルの答えどおりに行動した"
            "方が、損が小さくなります。"),
    "near": ([[1, 1], [0, 99]], 199, "unclear",
             "{}の損は 199 で、差があるとは言えません。"),
    "lose": ([[5, 30], [-1, 30], [0, 40]], 80, "bad",
             "同じ 100 行で、{}の損は 80 でした。モデルの答えどおりに行動した"
             "方が、損が大きくなります。"),
}
RIVALS = ("いつも連絡する場合", "いつも連絡しない場合",
          "今のやり方 (電話した人)")


def evaluation(
    name: str, rows: list[dict[str, Any]], split: str = "test"
) -> Evaluation:
    """
    評価のファイルを読んだときと同じく, 他の行にだけある列を None で
    埋めた評価を作る関数

    Parameters
    ----------
    name: str
        評価の名前
    rows: list[dict[str, Any]]
        表の行
    split: str = "test"
        分割

    Returns
    ----------
    made: Evaluation
        表の評価
    """
    columns: list[str] = []
    for row in rows:
        columns += [column for column in row if column not in columns]
    filled = [{column: row.get(column) for column in columns}
              for row in rows]
    made = Evaluation(
        name=name, split=split, kind="table", rows=filled,
        total_rows=len(filled), columns=columns
    )

    return made


def trivial_rows() -> list[dict[str, Any]]:
    """
    指標の判定の表 (分類で, 常に最頻値を返すモデルを上回る) の行を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    rows: list[dict[str, Any]]
        trivial_test の行
    """
    rows = [{
        "rows": 548, "correct": 460, "trivial_correct": 388,
        "trivial_answer": "no",
    }]

    return rows


def test_eleven_days_is_unclear() -> None:
    """
    設計の例: 答え合わせできた 11 日は, 悪い向きの片側の確率が 0.43 で黄
    """
    verdict = decision_verdict([UMBRELLA_11], "test")

    assert verdict.level == "unclear"
    assert verdict.measure == "decision"
    assert verdict.p_value == pytest.approx(0.431640625)
    assert round(verdict.p_value or 0.0, 2) == 0.43
    assert verdict.rows == 11
    assert verdict.text == (
        "問題の設定で決めた損得で数えると、答え合わせできた 11 日の損は 10 "
        "でした。いつも傘を持っていく場合の損は 8 で、差があるとは言えま"
        "せん。"
    )
    assert verdict.chance == "この差が偶然で起きる見込み: 2 回に 1 回ほど。"


def test_548_days_is_good() -> None:
    """
    設計の例: テスト用の 548 日 (損は 174 と 414) は緑で, 最も手強い相手
    (いつも持っていく場合) と比べた文になる
    """
    verdict = decision_verdict([NEVER_CARRY, ALWAYS_CARRY], "test")

    assert verdict.level == "good"
    assert verdict.title == "比べる相手を上回りました"
    assert verdict.p_value is not None and verdict.p_value < 0.05
    assert verdict.text == (
        "問題の設定で決めた損得で数えると、テスト用の 548 日の損は 174 "
        "でした。同じ 548 日で、いつも傘を持っていく場合の損は 414 でした。"
        "モデルの答えどおりに行動した方が、損が小さくなります。比べた相手の"
        "うち、最も手強い相手と比べた結果です。"
    )


def test_hardest_rival_decides() -> None:
    """
    相手が幾つかあれば, 良い向きの片側の確率が最も大きい相手で判定する.
    易しい相手を先に置いても, 後に置いても同じ
    """
    # 易しい相手 (はっきり上回る) と手強い相手 (差がはっきりしない)
    easy = dict(NEVER_CARRY)
    hard = dict(UMBRELLA_11, where=None)
    for rows in ([easy, hard], [hard, easy]):
        verdict = decision_verdict(rows, "test")
        assert verdict.level == "unclear"
        assert verdict.rows == 11
        assert verdict.text is not None
        assert (
            "テスト用の 548 日のうち、いつも傘を持っていく場合と比べられた "
            "11 日の損は 10 でした。"
        ) in verdict.text
        assert verdict.text.endswith(
            "比べた相手のうち、最も手強い相手と比べた結果です。"
        )


def listed(rows: list[dict[str, Any]]) -> str:
    """
    相手の名前を, 判定の文に並べる形にする関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        損の差の表の行

    Returns
    ----------
    text: str
        「と、」でつないだ名前 (括弧で終われば後ろに空白)
    """
    text = "と、".join(row["trivial_name"] for row in rows)
    text += " " if text.endswith(")") else ""

    return text


@pytest.mark.parametrize("found", list(itertools.product(
    AGAINST, repeat=3
)))
def test_same_rival_does_not_hide_others(found: tuple[str, ...]) -> None:
    """
    3 つの相手との勝ち負けの全ての組み合わせで, いちばん悪い判定の色になり,
    どの行でも損が同じ相手と, 残りの相手との勝ち負けの両方を文で言う. 表の
    行の順には左右されない

    Parameters
    ----------
    found: tuple[str, ...]
        相手ごとの, モデルと比べた結果 (AGAINST)

    Returns
    ----------
    None
    """
    table = [{
        "rows": 100, "value": 200, "trivial_name": name,
        "trivial_value": AGAINST[result][1], "better": "lower",
        "diff_counts": AGAINST[result][0],
    } for name, result in zip(RIVALS, found)]
    levels = [AGAINST[result][2] for result in found]
    level = next(level for level in ("bad", "unclear", "good")
                 if level in levels)
    order = ("lose", "near", "win")
    rest = [result for result in found if result != "same"]
    for rows in itertools.permutations(table):
        verdict, chosen = decision_judgment(list(rows), "test")
        assert verdict.level == level
        assert len(chosen) == 1
        assert levels[RIVALS.index(chosen[0]["trivial_name"])] == level

        # モデルの損の後に, 残りを全て上回っていれば上回った相手と損が同じ
        # 相手, 他は損が同じ相手と, 残りのうち最も手強い相手の値
        text = ("問題の設定で決めた損得で数えると、テスト用の 100 行の損は "
                "200 でした。")
        same = listed([row for row in rows if row["trivial_value"] == 200])
        beaten = listed([row for row in rows if row["trivial_value"] == 320])
        if same and rest and set(rest) == {"win"}:
            text += f"{beaten}よりは損が小さくなりますが、"
        if same:
            text += f"{same}とは、どの行でも損が同じです。"
        if rest and (not same or set(rest) != {"win"}):
            hard = min(rest, key=order.index)
            text += AGAINST[hard][3].format(listed([next(
                row for row in rows if row["trivial_value"] == AGAINST[hard][1]
            )]))
            if not same:
                text += "比べた相手のうち、最も手強い相手と比べた結果です。"
            elif len(rest) > 1:
                text += "残りの相手のうち、最も手強い相手と比べた結果です。"
        assert verdict.text == text

        # 損の同じ相手で色が決まれば, 偶然で起きる見込みは言わない
        assert (verdict.chance is None) == (
            level == "unclear" and "near" not in found
        )


def test_same_rival_without_counts() -> None:
    """
    差の値ごとの数が無い表でも, 平均と標準偏差がどちらも 0 なら損が同じ相手
    とみる
    """
    row = {
        "rows": 40, "value": 60, "trivial_name": "今のやり方",
        "trivial_value": 60, "diff_mean": 0.0, "diff_sd": 0.0,
        "better": "higher", "unit": "日",
    }
    verdict = decision_verdict([row], "test")
    varied = decision_verdict([dict(row, diff_sd=1.0)], "test")

    assert verdict.level == varied.level == "unclear"
    assert verdict.text == (
        "問題の設定で決めた損得で数えると、テスト用の 40 日の得は 60 でした。"
        "今のやり方とは、どの日でも得が同じです。"
    )
    assert varied.text is not None
    assert varied.text.endswith("今のやり方の得は 60 で、差があるとは言えま"
                                "せん。")


def test_clearest_loss_decides() -> None:
    """
    はっきり下回った相手が 2 つあれば, 悪い向きの片側の確率が小さい方で
    判定する (良い向きの確率はどちらも 1 に近く, 差が付かない)
    """
    little = {
        "rows": 100, "value": 200, "trivial_name": "いつも連絡する場合",
        "trivial_value": 190, "better": "lower",
        "diff_counts": [[1, 10], [0, 90]],
    }
    much = {
        "rows": 100, "value": 200, "trivial_name": "今のやり方",
        "trivial_value": 80, "better": "lower",
        "diff_counts": [[5, 30], [-1, 30], [0, 40]],
    }
    for rows in ([little, much], [much, little]):
        verdict, chosen = decision_judgment(rows, "test")
        assert verdict.level == "bad"
        assert chosen == [much]


def test_clear_losses_keep_order() -> None:
    """
    どちらの相手にもはっきり下回り, 片側の確率がどちらも 0 に近くても, 表の
    行の順によらず確率が小さい方で判定する (上回った相手どうしも同じ)
    """
    # 600 人のうち 120 人が解約し, モデルはそのうち 60 人にだけ連絡しない.
    # 連絡しない人が 40 人なら, どちらの確率も 0 にならない
    for missed in (40, 60, 120):
        value = 5000 * missed + 800 * 408
        always = {
            "rows": 600, "value": value, "better": "lower",
            "trivial_name": "いつも連絡する場合", "trivial_value": 800 * 480,
            "diff_counts": [[5000, missed], [-800, 72],
                            [0, 528 - missed]],
        }
        current = {
            "rows": 600, "value": value, "better": "lower",
            "trivial_name": "今のやり方", "trivial_value": 70000,
            "diff_counts": [[5000, missed - 14], [800, 408],
                            [0, 206 - missed]],
        }
        for rows in ([always, current], [current, always]):
            verdict, chosen = decision_judgment(rows, "test")
            assert verdict.level == "bad" and chosen == [current]
            assert "今のやり方の損は 70,000 でした。" in (verdict.text or "")

            # 損と得を入れ替えると, どちらも上回り, 手強いのは差の小さい方
            verdict, chosen = decision_judgment(
                [dict(row, better="higher") for row in rows], "test"
            )
            assert verdict.level == "good"
            assert chosen[0]["trivial_name"] == "いつも連絡する場合"


def test_strength_follows_chance() -> None:
    """
    相手の手強さが, 整数で数えた片側の確率の順に並ぶことを確かめる関数.
    確率が 0 に近いときの近似も, 値ごとの数の無い表も同じ順になる
    """
    # 下回った行が多いほど確率が小さい. 200 行なら 10 の -2 乗から -60 乗
    strengths, chances = [], []
    for lost in range(115, 201, 5):
        row = {
            "rows": 200, "value": 200, "trivial_value": 100,
            "better": "lower", "diff_counts": [[1, lost], [-1, 200 - lost]],
        }
        verdict, strength = judge_decision_row(row, "test")
        assert verdict.level == "bad" and 2.0 < strength < 3.0
        strengths.append(strength)

        # 向きが逆なら, 確率が小さいほど手強くない相手
        verdict, weakness = judge_decision_row(dict(row, better="higher"),
                                               "test")
        assert verdict.level == "good"
        assert weakness == pytest.approx(3.0 - strength, rel=1e-6)
        ways = sum(math.comb(200, count) for count in range(lost, 201))
        chances.append(math.log(ways) - 200 * math.log(2))
    assert strengths == sorted(strengths) and len(set(strengths)) == 18
    for strength, chance in zip(strengths, chances):
        assert 1 - 1 / (3.0 - strength) == pytest.approx(chance, rel=0.02)

    # 全ての行で下回れば, 符号が全てそろう 1 通りだけの確率
    _, strength = judge_decision_row({
        "rows": 90, "value": 300, "trivial_value": 100, "better": "lower",
        "diff_counts": [[5, 30], [1, 30], [0.01, 30]],
    }, "test")
    assert 1 - 1 / (3.0 - strength) == pytest.approx(-90 * math.log(2),
                                                     rel=1e-9)

    # 値ごとの数の無い表. 標準偏差が 0 なら, いちばん手強い
    found = [judge_decision_row({
        "rows": 4000, "value": 200, "trivial_value": 100, "better": "lower",
        "diff_mean": 1.0, "diff_sd": spread,
    }, "test")[1] for spread in (30.0, 5.0, 1.0, 0.5, 0.0)]
    assert found == sorted(found) and len(set(found)) == 5
    assert found[-1] == 3.0


# 600 人のうち, 今のやり方の列が埋まっているのが 94 人だけの表の相手
PART_FULL = {
    "rows": 600, "better": "lower", "unit": "人",
    "trivial_name": "いつも電話する場合",
}
PART_CURRENT = {
    "rows": 94, "better": "lower", "unit": "人",
    "trivial_name": "今のやり方 (列「電話」)",
}


def test_part_of_rows_in_same_line() -> None:
    """
    損が同じ相手と一部の行でしか比べていなければ, 「どの人でも」と言わずに
    比べた人数を言う
    """
    always = dict(PART_FULL, value=388000, trivial_value=388000,
                  diff_counts=[[0, 600]])
    never = dict(PART_FULL, value=388000, trivial_value=345000,
                 trivial_name="いつも電話しない場合",
                 diff_counts=[[800, 485], [-3000, 115]])
    current = dict(PART_CURRENT, value=16800, trivial_value=16800,
                   diff_counts=[[0, 94]])
    verdict = decision_verdict([always, never, current], "test")

    assert verdict.level == "unclear"
    assert verdict.text == (
        "問題の設定で決めた損得で数えると、テスト用の 600 人の損は 388,000 "
        "でした。いつも電話する場合とは、どの人でも損が同じです。今のやり方 "
        "(列「電話」) とは、比べられた 94 人では損が同じです。いつも電話しない"
        "場合の損は 345,000 で、差があるとは言えません。"
    )


def test_part_of_rows_in_beaten_line() -> None:
    """
    上回った相手と損が同じ相手で比べた行の数が違えば, それぞれの人数を言う
    """
    always = dict(PART_FULL, value=200000, trivial_value=388000,
                  diff_counts=[[-800, 235], [0, 365]])
    never = dict(PART_FULL, value=200000, trivial_value=575000,
                 trivial_name="いつも電話しない場合",
                 diff_counts=[[-5000, 90], [800, 94], [0, 416]])
    current = dict(PART_CURRENT, value=16800, trivial_value=16800,
                   diff_counts=[[0, 94]])
    for rows in itertools.permutations([always, never, current]):
        verdict, chosen = decision_judgment(list(rows), "test")
        beaten = listed([row for row in rows if row is not current])
        assert verdict.level == "unclear" and chosen == [current]
        assert verdict.text == (
            "問題の設定で決めた損得で数えると、テスト用の 600 人のうち、今の"
            "やり方 (列「電話」) と比べられた 94 人の損は 16,800 でした。600 人"
            f"では、{beaten}より損が小さくなりますが、今のやり方 (列「電話」) "
            "とは、比べられた 94 人では損が同じです。"
        )

    # 全員で比べた相手と損が同じで, 一部の人で比べた相手を上回る
    same = dict(always, trivial_value=200000, diff_counts=[[0, 600]])
    won = dict(current, trivial_value=60000,
               diff_counts=[[-800, 54], [0, 40]])
    assert decision_verdict([same, never, won], "test").text == (
        "問題の設定で決めた損得で数えると、テスト用の 600 人の損は 200,000 "
        "でした。600 人では、いつも電話しない場合より、比べられた 94 人では、"
        "今のやり方 (列「電話」) より損が小さくなりますが、いつも電話する場合"
        "とは、どの人でも損が同じです。"
    )


@pytest.mark.parametrize("sign, side", [(1, "大きく"), (-1, "小さく")])
def test_part_of_rows_in_rival_line(sign: int, side: str) -> None:
    """
    一部の行でしか比べていない相手との勝ち負けの文は, 何人のうち何人で比べた
    かを言う

    Parameters
    ----------
    sign: int
        差の向き (1 なら今のやり方を下回る)
    side: str
        文の, 損の大小の言葉

    Returns
    ----------
    None
    """
    never = dict(PART_FULL, value=200000, trivial_value=2000000,
                 trivial_name="いつも電話しない場合",
                 diff_counts=[[-5000, 360], [0, 240]])
    current = dict(PART_CURRENT, value=60000,
                   trivial_value=60000 - sign * 9600,
                   diff_counts=[[sign * 800, 12], [0, 82]])
    verdict = decision_verdict([never, current], "test")
    shown = "50,400" if sign == 1 else "69,600"

    assert verdict.level == ("bad" if sign == 1 else "good")
    assert verdict.text == (
        "問題の設定で決めた損得で数えると、テスト用の 600 人のうち、今のやり方 "
        "(列「電話」) と比べられた 94 人の損は 60,000 でした。同じ 94 人で、"
        f"今のやり方 (列「電話」) の損は {shown} でした。モデルの答えどおりに"
        f"行動した方が、損が{side}なります。比べた相手のうち、最も手強い相手と"
        "比べた結果です。"
    )


def test_bad_against_rival() -> None:
    """
    損が相手よりはっきり大きければ赤で, 「損が大きくなります」の文になる
    """
    row = {
        "rows": 40, "value": 60, "trivial_name": "今のやり方",
        "trivial_value": 20, "diff_counts": [[1, 40]], "better": "lower",
    }
    verdict = decision_verdict([row], "valid")

    assert verdict.level == "bad"
    assert verdict.text == (
        "問題の設定で決めた損得で数えると、検証用の 40 行の損は 60 でした。"
        "同じ 40 行で、今のやり方の損は 20 でした。モデルの答えどおりに行動"
        "した方が、損が大きくなります。"
    )


def test_higher_reverses_direction() -> None:
    """
    得の表 (higher) では, 良い向きと悪い向きが損の表と逆になる
    """
    row: dict[str, Any] = {
        "rows": 15, "value": 30, "trivial_name": "いつも配る場合",
        "trivial_value": 0, "diff_counts": [[3, 10], [0, 5]],
        "better": "higher",
    }
    gained = decision_verdict([row], "test")
    lost = decision_verdict([dict(row, better="lower")], "test")

    assert gained.level == "good"
    assert gained.text == (
        "問題の設定で決めた損得で数えると、テスト用の 15 行の得は 30 でした。"
        "同じ 15 行で、いつも配る場合の得は 0 でした。モデルの答えどおりに"
        "行動した方が、得が大きくなります。"
    )
    assert lost.level == "bad"

    # 得の表で相手より得がはっきり小さければ赤で, 「得が小さくなります」
    worse = dict(row, value=0, trivial_value=30,
                 diff_counts=[[-3, 10], [0, 5]])
    smaller = decision_verdict([worse], "test")
    assert smaller.level == "bad"
    assert smaller.text is not None
    assert smaller.text.endswith(
        "同じ 15 行で、いつも配る場合の得は 30 でした。モデルの答えどおりに"
        "行動した方が、得が小さくなります。"
    )
    assert gained.p_value == lost.p_value


def test_small_table_without_counts_is_unknown() -> None:
    """
    30 行未満で値ごとの数が無い表は灰. 30 行以上なら正規分布の近似で判定
    """
    row = {
        "rows": 20, "value": 10, "trivial_value": 30,
        "diff_mean": -1.0, "diff_sd": 0.5, "better": "lower",
    }
    small = decision_verdict([row], "test")
    large = decision_verdict([dict(row, rows=30)], "test")

    assert small.level == "unknown"
    assert small.reason == NO_DIFF_COUNTS
    assert small.measure == "decision"
    assert large.level == "good"


def test_reason_from_writer_is_unknown() -> None:
    """
    書く側が判定できない理由 (reason) を書いた相手は, 数があっても理由の
    まま灰になり, 他の相手を上回っても, その相手がいる間は黄にして理由を文で
    言うことを確かめる関数
    """
    reason = "商品の id の列が無いので、判定できません。"
    blank = {"rows": 0, "value": None, "trivial_value": None,
             "better": "higher", "reason": reason}
    numbers = dict(ALWAYS_CARRY, reason=reason)

    for row in (blank, numbers):
        verdict = decision_verdict([row], "test")
        assert verdict.level == "unknown"
        assert verdict.reason == reason
        assert verdict.measure == "decision"
    # 理由が空の相手は今までどおり判定する
    assert decision_verdict([dict(ALWAYS_CARRY, reason=None)],
                            "test").level == "good"
    found, rows = decision_judgment(
        [dict(blank, trivial_name="今の値段"), ALWAYS_CARRY], "test"
    )
    assert found.level == "unclear" and rows[0]["reason"] == reason
    assert found.title == "比べる相手と差があるとは言えません"
    assert found.chance is None and found.p_value is None
    assert found.text == (
        "問題の設定で決めた損得で数えると、テスト用の 548 日の損は 174 でし"
        "た。いつも傘を持っていく場合よりは損が小さくなりますが、今の値段とは"
        f"比べられません。{reason}"
    )


@pytest.mark.parametrize("found", list(itertools.product(
    AGAINST, repeat=2
)))
def test_undecided_rival_is_told(found: tuple[str, ...]) -> None:
    """
    行が少なく, 差の値ごとの数も無くて判定できない相手がいれば, 残りの相手との
    勝ち負けの全ての組み合わせで, 相手と理由と両方の損を文で言い, 残りを全て
    上回っていても上回ったと言わない

    Parameters
    ----------
    found: tuple[str, ...]
        残りの相手ごとの, モデルと比べた結果 (AGAINST)

    Returns
    ----------
    None
    """
    table = [{
        "rows": 100, "value": 200, "trivial_name": name,
        "trivial_value": AGAINST[result][1], "better": "lower",
        "diff_counts": AGAINST[result][0],
    } for name, result in zip(RIVALS, found)]
    few = {
        "rows": 25, "value": 1200, "trivial_name": RIVALS[2],
        "trivial_value": 120, "diff_mean": 43.2, "diff_sd": 60.0,
        "better": "lower",
    }
    told = (
        "今のやり方 (電話した人) とは、25 行しか比べられず、行ごとの差の記録も"
        "無いので、差が偶然かどうかを決められません。この 25 行の損は、モデルが "
        "1,200、今のやり方 (電話した人) が 120 です。"
    )
    alone, _ = decision_judgment(table, "test")
    for rows in ([*table, few], [few, *table]):
        verdict, chosen = decision_judgment(rows, "test")
        assert verdict.text is not None and alone.text is not None
        assert verdict.text.endswith(told)
        if alone.level == "good":
            assert verdict.level == "unclear" and chosen == [few]
            assert verdict.text == (
                "問題の設定で決めた損得で数えると、テスト用の 100 行の損は 200 "
                f"でした。{listed(table)}よりは損が小さくなりますが、{told}"
            )
        else:
            assert verdict.level == alone.level and chosen != [few]
            assert verdict.text == alone.text + told


def test_many_kinds_in_few_rows() -> None:
    """
    差の値がどの行も違い, 和の種類が多すぎる表も, 30 行未満なら符号の入れ替え方
    を全て数えたのと同じ確率で判定する. 30 行以上なら正規分布の近似
    """
    # 値の違う 18 行 (平方根の値なので和が重ならず, 和の種類は 2 の 18 乗で
    # 上限を超える). 差の向きを行ごとに変える
    sizes = [round(math.sqrt(index + 2) / 10, 9) for index in range(29)]
    assert 2 ** 18 > MAX_SUMS
    for minus in (0, 3, 5, 9):
        values = [-size if index < minus else size
                  for index, size in enumerate(sizes[:18])]
        total = sum(values)
        ways = [0.0]
        for value in values:
            ways = [way + sign * value for way in ways for sign in (1, -1)]
        tails = sign_flip_tails(tuple((value, 1) for value in values))
        assert tails == pytest.approx((
            sum(way <= total + 1e-9 for way in ways) / len(ways),
            sum(way >= total - 1e-9 for way in ways) / len(ways),
        ), abs=1e-5)

    # 25 日の損が今のやり方の 10 倍なら, 日ごとの差がばらばらでも赤
    counts = [[size * 100, 1] for size in sizes[:25]]
    row = {
        "rows": 25, "value": 1000, "trivial_value": 100, "better": "lower",
        "trivial_name": "今のやり方", "diff_counts": counts, "unit": "日",
    }
    never = dict(row, trivial_value=5000, trivial_name="いつも置かない場合",
                 diff_counts=[[-160, 25]])
    verdict = decision_verdict([never, row], "test")
    assert verdict.level == "bad" and "比べられ" not in (verdict.text or "")
    assert "今のやり方の損は 100 でした。" in (verdict.text or "")

    # 差のある行が 29 行でもすぐ求まり, 30 行からは近似
    start = time.perf_counter()
    tails = sign_flip_tails(tuple((size, 1) for size in sizes))
    assert tails == (1.0, 2 ** -29)
    assert time.perf_counter() - start < 2.0
    more = [*sizes, 0.7]
    assert sign_flip_tails(tuple((size, 1) for size in more)) is None
    assert decision_verdict([dict(
        row, rows=30, diff_mean=0.4, diff_sd=0.3,
        diff_counts=[[size, 1] for size in [*sizes, 0.7]]
    )], "test").level == "bad"


@pytest.mark.parametrize("change", [
    {"better": None},
    {"better": "up"},
    {"diff_counts": [[5, 2], [-1, 8]]},
    {"diff_counts": "[[5, 2], [-1"},
    {"diff_counts": [[5, -1], [-1, 12]]},
    {"value": "10"},
    {"rows": 1.5},
])
def test_bad_shape(change: dict[str, Any]) -> None:
    """
    向き, 値ごとの数, 合計の形が違う行は灰 (形の違い)

    Parameters
    ----------
    change: dict[str, Any]
        11 日の行から変える列
    """
    verdict = decision_verdict([dict(UMBRELLA_11, **change)], "test")

    assert verdict.level == "unknown"
    assert verdict.reason == BAD_SHAPE


def test_counts_from_file_text() -> None:
    """
    評価のファイルを読むと並びは JSON の文字になるので, 文字でも同じ判定
    """
    text = json.dumps(UMBRELLA_11["diff_counts"])
    verdict = decision_verdict([dict(UMBRELLA_11, diff_counts=text)], "test")

    assert verdict.p_value == pytest.approx(0.431640625)


def test_many_kinds_stay_fast() -> None:
    """
    値が 64 種類で 100 行ずつの表は, たたみ込みで足す項が上限を超えるので
    並べ替え検定をやめ, 1 秒ほどで正規分布の近似で判定する. 判定は進捗の
    GET のたびに求め直すので, 2 度目からは覚えてある確率を使う
    """
    counts = [[index + 1, 100] for index in range(64)]
    rows = 64 * 100
    row = {
        "rows": rows, "value": 300, "trivial_value": 100,
        "diff_mean": 32.5, "diff_sd": 18.5, "diff_counts": counts,
        "better": "lower",
    }
    started = time.perf_counter()
    tails = sign_flip_tails(tuple((float(value), count)
                                  for value, count in counts))
    elapsed = time.perf_counter() - started

    assert tails is None
    assert elapsed < 3.0

    # 同じ表の判定は, 一度求めた確率を使う
    before = sign_flip_tails.cache_info()
    verdict = decision_verdict([row], "test")
    after = sign_flip_tails.cache_info()

    assert verdict.level == "bad"
    assert (after.hits - before.hits, after.misses - before.misses) == (1, 0)


def test_sign_flip_tails_symmetric() -> None:
    """
    並べ替え検定の確率: 差が全て同じ符号の n 行は, 片側が 2 の -n 乗
    """
    tails = sign_flip_tails(((2.0, 6), (0.0, 3)))

    assert tails is not None
    below, above = tails
    assert above == pytest.approx(2 ** -6)
    assert below == pytest.approx(1.0)


def test_verdict_of_uses_decision_table() -> None:
    """
    同じ分割の損の差の表があれば, 全体の判定はその表で決め, 指標の判定は
    metric_verdict に入れる. 列ごとの結果は指標の判定のまま
    """
    trivial = evaluation("trivial_test", trivial_rows())
    decision = evaluation("decision_test", [UMBRELLA_11])
    verdict = verdict_of([trivial, decision])
    metric: Optional[Verdict] = verdict.metric_verdict

    assert verdict.measure == "decision"
    assert verdict.level == "unclear"
    assert metric is not None
    assert metric.measure == "metric"
    assert metric.level == "good"
    assert verdict.columns == metric.columns
    data = verdict.to_dict()
    assert data["measure"] == "decision"
    assert data["metric_verdict"]["level"] == "good"
    assert data["metric_verdict"]["metric_verdict"] is None

    # 分割の違う損の差の表は使わない
    other = evaluation("decision_valid", [UMBRELLA_11], split="valid")
    plain = verdict_of([trivial, other])
    assert plain.measure == "metric"
    assert plain.metric_verdict is None
    assert plain.to_dict()["metric_verdict"] is None


def test_untested_note_on_decision() -> None:
    """
    今のやり方と比べなかったことの評価があれば, 損の差の判定の見出しと文
    にも付く. 損の差の相手に合う言い方 (いつも同じ行動をとる場合) にし,
    指標の判定には今までどおりの言い方で付ける
    """
    untested = evaluation("current_untested", [{
        "name": "空を見て決める", "question": "", "reason": "列が無い",
    }])
    verdict = verdict_of([
        evaluation("trivial_test", trivial_rows()),
        evaluation("decision_test", [ALWAYS_CARRY, NEVER_CARRY]), untested,
    ])
    metric = verdict.metric_verdict

    assert verdict.level == "good"
    assert verdict.title == "いつも同じ行動をとる場合を上回りました"
    assert verdict.text is not None
    assert verdict.text.endswith(
        "この判定は、いつも同じ行動をとる場合とだけ比べています。"
        "問題の設定で答えた比べる相手「空を見て決める」とは比べていません。"
    )
    assert metric is not None
    assert metric.title == "常に同じ値を返すモデルを上回りました"
    assert metric.text is not None
    assert "常に同じ値を返すモデルとだけ比べています。" in metric.text


def test_untested_current_is_not_a_win() -> None:
    """
    今のやり方の値があるのに学習のときに比べられなかった (次にすること next
    がある) なら, 残りの相手を上回っていても黄にし, 理由と次にすることを
    言う. 下回っていれば赤のまま
    """
    untested = evaluation("current_untested", [{
        "name": "", "question": "", "reason": "目的変数を元に戻せません。",
        "next": "書き出し直してください。",
    }])
    verdict = verdict_of([
        evaluation("trivial_test", trivial_rows()),
        evaluation("decision_test", [ALWAYS_CARRY, NEVER_CARRY]), untested,
    ])
    for found in (verdict, verdict.metric_verdict):
        assert found is not None and found.text is not None
        assert found.level == "unclear"
        assert found.title == "比べる相手と差があるとは言えません"
        assert found.chance is None and found.p_value is None
        assert found.text.endswith(
            "今のやり方とは比べていません。目的変数を元に戻せません。"
            "書き出し直してください。比べるまでは、今のやり方より良いとは"
            "言えません。"
        )
    lost = verdict_of([evaluation("decision_test", [
        dict(ALWAYS_CARRY, better="higher")
    ]), untested])
    assert lost.level == "bad"
    assert lost.title == "いつも同じ行動をとる場合を明らかに下回りました"
    assert lost.text is not None
    assert lost.text.endswith("書き出し直してください。")


def test_part_of_rows_in_former_tables() -> None:
    """
    比べた行がどんな行かを書いていない, 前の学習のスクリプトの表でも,
    常に同じ値を返す相手より行の数が少なければ, 今のやり方と何行で比べたか
    と, 学習し直せば行番号で決められることを言う. 行の数が同じなら言わない
    """
    names = {"trivial_kind": "current", "trivial_name": "今のやり方 (経験)"}
    rows = {"trivial_kind": "constant", "rows": 600, "correct": 473,
            "trivial_correct": 405, "trivial_answer": "no"}
    current = {**rows, **names, "rows": 78, "correct": 47,
               "trivial_correct": 75, "trivial_answer": None}
    always = dict(PART_FULL, value=226200, trivial_value=324000,
                  trivial_kind="constant", diff_counts=[[-800, 200], [0, 400]])
    part = {**PART_CURRENT, **names, "rows": 78, "value": 52400,
            "trivial_value": 15000, "diff_counts": [[800, 60], [0, 18]]}
    verdict = verdict_of([evaluation("trivial_test", [rows, current]),
                          evaluation("decision_test", [always, part])])
    advice = (
        "は、今のやり方の値が無いか、元のデータのどの行かを決められなかった"
        "行です。学習のプロジェクトを書き出し直してから学習し直すと、どの"
        "行かを行番号で決めて比べます。"
    )

    assert verdict.level == "bad" and verdict.text is not None
    assert "今のやり方 (経験) と比べられた 78 人の損は" in verdict.text
    assert "今のやり方とは、テスト用の" not in verdict.text
    assert verdict.text.endswith(
        f"今のやり方と比べていない 522 人{advice}"
    )
    metric = verdict.metric_verdict
    assert metric is not None and metric.text is not None
    assert metric.text.endswith(
        "今のやり方とは、テスト用の 600 行のうち、78 行で比べました。"
        f"今のやり方と比べていない 522 行{advice}"
    )

    # 全ての行で比べた今のやり方と, 今のやり方でない相手
    for other in (dict(current, rows=600, correct=473, trivial_correct=570),
                  dict(current, trivial_kind="head", trivial_name="頭")):
        found = verdict_of([evaluation("trivial_test", [rows, other])])
        assert found.level == "bad" and found.text is not None
        assert "比べていない" not in found.text


def test_untested_chosen_on_decision() -> None:
    """
    損の差の表に, いつも同じ行動をとる場合でない相手もあれば, 今のやり方と
    比べなかったときの見出しと文は, 比べた相手を種類ごとの呼び方で言う
    (種類の無い古い行も, 名前が「いつも」で始まれば, いつも同じ行動を
    とる場合にまとめる)
    """
    untested = evaluation("current_untested", [{
        "name": "空を見て決める", "question": "", "reason": "列が無い",
    }])
    head = {**NEVER_CARRY, "trivial_name": "頭", "trivial_kind": "head"}
    verdict = verdict_of([
        evaluation("decision_test", [ALWAYS_CARRY, NEVER_CARRY, head]),
        untested,
    ])

    assert verdict.level == "good"
    assert verdict.title == (
        "いつも同じ行動をとる場合と、学習済みの特徴の上に頭だけ学習したモデルを"
        "上回りました"
    )
    assert verdict.text is not None
    assert (
        "この判定は、いつも同じ行動をとる場合と、学習済みの特徴の上に頭だけ学習"
        "したモデルとだけ比べています。" in verdict.text
    )


def test_untested_chosen_red_on_decision() -> None:
    """
    損の差の表で頭だけ学習したモデルに負けたときの赤の見出しは, 勝った
    いつも同じ行動をとる場合を言わず, 負けた相手だけを言う
    """
    untested = evaluation("current_untested", [{
        "name": "", "question": "", "reason": "列が無い",
    }])
    head = {**NEVER_CARRY, "trivial_name": "頭", "trivial_kind": "head",
            "trivial_value": 100, "diff_mean": 74 / 548,
            "diff_counts": [[1, 74], [0, 474]]}
    verdict = verdict_of([
        evaluation("decision_test", [ALWAYS_CARRY, NEVER_CARRY, head]),
        untested,
    ])

    assert verdict.level == "bad"
    assert verdict.title == (
        "学習済みの特徴の上に頭だけ学習したモデルを明らかに下回りました"
    )


def test_read_verdict_reads_decision_table(tmp_path: Path) -> None:
    """
    read_verdict は evaluations/decision_<分割>.json も読んで判定する
    """
    folder = tmp_path / "evaluations"
    folder.mkdir()
    for name, rows in (
        ("trivial_test", trivial_rows()), ("decision_test", [UMBRELLA_11])
    ):
        columns: list[str] = []
        for row in rows:
            columns += [column for column in row if column not in columns]
        content = {
            "name": name, "split": "test", "kind": "table",
            "columns": columns, "rows": rows,
        }
        (folder / f"{name}.json").write_text(
            json.dumps(content, ensure_ascii=False), encoding="utf-8"
        )
    verdict = read_verdict(tmp_path)

    assert verdict.measure == "decision"
    assert verdict.p_value == pytest.approx(0.431640625)
    assert verdict.metric_verdict is not None
