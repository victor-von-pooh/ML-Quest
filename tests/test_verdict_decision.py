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
    TOO_MANY_SUMS,
    Evaluation,
    Verdict,
    decision_judgment,
    decision_verdict,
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
        assert "テスト用の 11 日の損は 10 でした。" in verdict.text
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
    まま灰になり, 他の相手があればその相手で判定することを確かめる関数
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
    # 理由が空の相手は今までどおり判定し, 理由のある相手は数えない
    assert decision_verdict([dict(ALWAYS_CARRY, reason=None)],
                            "test").level == "good"
    chosen = decision_verdict([blank, ALWAYS_CARRY], "test")
    assert chosen.level == "good" and "比べた相手のうち" not in chosen.text


def test_too_many_sums_is_unknown() -> None:
    """
    和の種類が多すぎる表は, 30 行未満なら灰で, 理由の文が値ごとの数の無い
    表と分かれる. 30 行以上なら正規分布の近似で判定
    """
    # 値の違う 20 行 (平方根の値なので和が重ならず, 和の種類は 2 の 20 乗で
    # 上限を超える)
    counts = [
        [round(math.sqrt(index + 2) / 10, 9), 1] for index in range(20)
    ]
    row = {
        "rows": 20, "value": 10, "trivial_value": 5, "diff_mean": 0.25,
        "diff_sd": 0.08, "diff_counts": counts, "better": "lower",
    }
    small = decision_verdict([row], "test")
    many = counts + [
        [round(math.sqrt(index + 30) / 10, 9), 1] for index in range(10)
    ]
    large = decision_verdict([dict(
        row, rows=30, diff_counts=many, diff_sd=0.3
    )], "test")

    assert 2 ** 20 > MAX_SUMS
    assert small.level == "unknown"
    assert small.reason == TOO_MANY_SUMS
    assert small.reason != NO_DIFF_COUNTS
    assert large.level == "bad"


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
    並べ替え検定をやめ, 1 秒ほどで正規分布の近似で判定する (判定は進捗の
    GET のたびに求め直すため)
    """
    counts = [[index + 1, 100] for index in range(64)]
    rows = 64 * 100
    row = {
        "rows": rows, "value": 300, "trivial_value": 100,
        "diff_mean": 32.5, "diff_sd": 18.5, "diff_counts": counts,
        "better": "lower",
    }
    started = time.perf_counter()
    tails = sign_flip_tails([(float(value), count)
                             for value, count in counts])
    verdict = decision_verdict([row], "test")
    elapsed = time.perf_counter() - started

    assert tails is None
    assert verdict.level == "bad"
    assert elapsed < 3.0


def test_sign_flip_tails_symmetric() -> None:
    """
    並べ替え検定の確率: 差が全て同じ符号の n 行は, 片側が 2 の -n 乗
    """
    tails = sign_flip_tails([(2.0, 6), (0.0, 3)])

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
        "いつも同じ行動をとる場合と、既製の特徴の上に頭だけ学習したモデルを"
        "上回りました"
    )
    assert verdict.text is not None
    assert (
        "この判定は、いつも同じ行動をとる場合と、既製の特徴の上に頭だけ学習"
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
        "既製の特徴の上に頭だけ学習したモデルを明らかに下回りました"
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
