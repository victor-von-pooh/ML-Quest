"""
判定の計算と文のテスト (ML-Dashboard と ML-Provide はこの判定を呼ぶ)
"""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from ml_quest.evaluation_names import EVALUATION_COLUMN_NAMES
from ml_quest.names import METRIC_NAMES
from ml_quest.verdict import (
    BAD_SHAPE,
    MAX_ROWS,
    NO_DIFFERENCE,
    NO_ROWS,
    NOT_RECORDED,
    TOO_LARGE,
    Evaluation,
    binomial_tails,
    chance_line,
    chance_text,
    judge_classification,
    judge_regression,
    verdict_from_row,
    verdict_of,
)


def table(
    name: str, split: str, rows: list[dict[str, Any]]
) -> Evaluation:
    """
    判定に渡す評価を作る関数

    Parameters
    ----------
    name: str
        評価の名前
    split: str
        分割
    rows: list[dict[str, Any]]
        表の行

    Returns
    ----------
    evaluation: Evaluation
        表の評価
    """
    evaluation = Evaluation(
        name=name, split=split, kind="table",
        rows=rows, total_rows=len(rows)
    )

    return evaluation


def test_binomial_tails() -> None:
    """
    二項分布の片側の確率を正確な値と比べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 12 行で 5 回当たる (相手 0.75) の下回る側と, 8 回の両側
    upper, lower = binomial_tails(5, 12, 0.75)
    assert lower == pytest.approx(0.0142527818679, rel=1e-9)
    assert upper == pytest.approx(1 - binomial_tails(4, 12, 0.75)[1])
    assert binomial_tails(8, 12, 0.75)[1] == pytest.approx(
        0.3512213826179, rel=1e-9
    )

    # 端の当たりの数と確率 (0 と 1)
    assert binomial_tails(0, 10, 0.5) == pytest.approx((1.0, 0.5 ** 10))
    assert binomial_tails(10, 10, 0.5) == pytest.approx((0.5 ** 10, 1.0))
    assert binomial_tails(3, 10, 1.0) == (1.0, 0.0)
    assert binomial_tails(10, 10, 1.0) == (1.0, 1.0)
    assert binomial_tails(0, 10, 0.0) == (1.0, 1.0)
    assert binomial_tails(1, 10, 0.0)[0] == 0.0

    # 行が多くても桁が落ちない
    upper, lower = binomial_tails(5100, 10000, 0.5)
    assert 0.0 < upper < 0.03
    assert lower > 0.97


@pytest.mark.parametrize(("p", "text"), [
    (1.0, "1 回に 1 回ほど"),
    (0.6, "2 回に 1 回ほど"),
    (0.35, "3 回に 1 回ほど"),
    (0.0142, "50 回に 1 回ほど"),
    (0.009, "100 回に 1 回ほど"),
    (0.002, "1000 回に 1 回ほど"),
    (0.001, "1000 回に 1 回ほど"),
    (0.0009, "1000 回に 1 回もない"),
    (0.0, "1000 回に 1 回もない"),
])
def test_chance_text(p: float, text: str) -> None:
    """
    偶然で起きる見込みの言い方を確かめる関数

    Parameters
    ----------
    p: float
        片側の確率
    text: str
        期待する文

    Returns
    ----------
    None
    """
    assert chance_text(p) == text


def test_classification_levels() -> None:
    """
    分類の赤, 黄, 緑と文を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 赤: 12 行で 5 回, いつも no で 9 回
    bad = judge_classification(12, 5, 9, "valid", "no")
    assert bad.level == "bad"
    assert bad.title == "比べる相手を明らかに下回りました"
    assert bad.text == (
        "検証用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、常に「no」を返すモデルでも "
        "75.0% 当たります。"
    )
    assert bad.chance == "この差が偶然で起きる見込み: 50 回に 1 回ほど。"
    assert bad.split == "valid" and bad.rows == 12

    # 黄: 8 回 (下回るが偶然の範囲)
    unclear = judge_classification(12, 8, 9, "test", "no")
    assert unclear.level == "unclear"
    assert unclear.text == (
        "テスト用の 12 行で、accuracy は 66.7% (8/12) でした。同じ 12 行で、常に「no」を返すモデルは "
        "75.0% です。"
    )
    assert unclear.chance == "この差が偶然で起きる見込み: 3 回に 1 回ほど。"

    # 緑: 120 行で 102 回 (答えが分からなければ一般の言い方)
    good = judge_classification(120, 102, 90, "test")
    assert good.level == "good"
    assert good.text == (
        "テスト用の 120 行で、accuracy は 85.0% (102/120) でした。同じ 120 行で、常に最頻値を返すモデル"
        " (75.0%) を上回りました。"
    )


def test_classification_edges() -> None:
    """
    分類の境目 (境の値, 行 0, 相手が全て当たる) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 20 行, 相手 0.5: 15 回は P(X >= 15) = 0.0207 で緑, 14 回は 0.0577 で黄
    assert judge_classification(20, 15, 10, "test").level == "good"
    assert judge_classification(20, 14, 10, "test").level == "unclear"
    assert judge_classification(20, 5, 10, "test").level == "bad"
    assert judge_classification(20, 6, 10, "test").level == "unclear"

    # 行が 0
    empty = judge_classification(0, 0, 0, "test")
    assert empty.level == "unknown" and empty.reason == NO_ROWS
    assert empty.text is None and empty.chance is None

    # 相手が全て当たる (p0 = 1): 1 つでも外せば赤, 全て当てれば黄
    assert judge_classification(10, 9, 10, "test").level == "bad"
    assert judge_classification(10, 10, 10, "test").level == "unclear"

    # 相手が全て外す (p0 = 0): 1 つ当てれば緑, 0 なら黄
    assert judge_classification(10, 1, 0, "test").level == "good"
    assert judge_classification(10, 0, 0, "test").level == "unclear"


def test_regression_levels() -> None:
    """
    回帰の符号検定の判定と境目を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 差のある 20 行のうち 15 行で良ければ緑, 5 行なら赤, 10 行なら黄
    good = judge_regression(22, 15, 5, "test", "12.3")
    assert good.level == "good"
    assert good.text == (
        "テスト用の 22 行のうち、常に平均値 (12.3) を返すモデルより誤差が"
        "小さい行が 15 行、大きい行が 5 行でした。"
    )
    # 回帰の文は 1 文で行の数を言うので「同じ N 行で、」を付けない
    assert "同じ" not in good.text
    assert judge_regression(20, 5, 15, "valid").level == "bad"
    assert judge_regression(20, 10, 10, "valid").level == "unclear"

    # 半分以上の確率は回数にせず, よく起きることの文
    even = judge_regression(20, 10, 10, "valid")
    assert even.chance == "この差は偶然でもよく起きます。"
    same = judge_classification(12, 9, 9, "test")
    assert same.chance == "この差は偶然でもよく起きます。"
    assert chance_line(0.4999) == "この差が偶然で起きる見込み: 2 回に 1 回ほど。"
    assert chance_line(0.5) == "この差は偶然でもよく起きます。"

    # 行が 0 と, 全ての行で差が無い
    assert judge_regression(0, 0, 0, "test").reason == NO_ROWS
    assert judge_regression(5, 0, 0, "test").reason == NO_DIFFERENCE



def test_too_many_rows() -> None:
    """
    行の数の上限 (ちょうど上限は判定し, 超えれば大きすぎる) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ちょうど上限の行は判定する
    at_limit = judge_classification(MAX_ROWS, MAX_ROWS // 2, MAX_ROWS // 2,
                                    "test")
    assert at_limit.level == "unclear"

    # 上限を超える行は分類も回帰も判定しない
    over = judge_classification(MAX_ROWS + 1, 0, 0, "test")
    assert over.level == "unknown" and over.reason == TOO_LARGE
    assert judge_regression(MAX_ROWS + 1, 1, 0, "test").reason == TOO_LARGE

    # 極端に大きい数 (lgamma が溢れる大きさ) も評価の行から判定しない
    huge = 10 ** 400
    rows = (
        {"rows": huge, "correct": 1, "trivial_correct": 1},
        {"rows": huge, "correct": huge, "trivial_correct": 1},
        {"rows": huge, "better_rows": huge, "worse_rows": 0},
    )
    for row in rows:
        assert verdict_from_row(row, "test").reason == TOO_LARGE

def test_verdict_from_rows() -> None:
    """
    評価の 1 行の形の確認と, 分類と回帰の見分けを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分類と回帰 (数は整数の値の float も受け付ける)
    row = {"rows": 12.0, "correct": 5, "trivial_correct": 9,
           "trivial_answer": "no"}
    assert verdict_from_row(row, "test").level == "bad"
    row = {"rows": 20, "better_rows": 15, "worse_rows": 5,
           "trivial_answer": 12.3456}
    verdict = verdict_from_row(row, "test")
    assert verdict.level == "good" and "(12.35)" in (verdict.text or "")

    # 形の違う数 (無い, 負, 小数, 真偽値, 行より多い)
    for bad in (
        {"correct": 5, "trivial_correct": 9},
        {"rows": 12, "correct": -1, "trivial_correct": 9},
        {"rows": 12, "correct": 5.5, "trivial_correct": 9},
        {"rows": 12, "correct": True, "trivial_correct": 9},
        {"rows": 12, "correct": 13, "trivial_correct": 9},
        {"rows": 12, "correct": 5},
        {"rows": 12, "better_rows": 8, "worse_rows": 5},
        {"rows": 12},
    ):
        assert verdict_from_row(bad, "test").reason == BAD_SHAPE


def test_verdict_split_choice() -> None:
    """
    テスト用を先に, 無ければ検証用を使い, 学習用では判定しないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    test = table("trivial_test", "test",
                 [{"rows": 12, "correct": 8, "trivial_correct": 9}])
    valid = table("trivial_valid", "valid",
                  [{"rows": 12, "correct": 5, "trivial_correct": 9}])
    assert verdict_of([valid, test]).split == "test"
    assert verdict_of([valid]).split == "valid"

    # 名前と分割の合わない評価と, 学習用だけは判定しない
    train = table("trivial_train", "train",
                  [{"rows": 12, "correct": 12, "trivial_correct": 9}])
    wrong = table("trivial_test", "train",
                  [{"rows": 12, "correct": 12, "trivial_correct": 9}])
    assert verdict_of([train, wrong]).reason == NOT_RECORDED
    assert verdict_of([]).reason == NOT_RECORDED



def test_verdict_hardest_rival() -> None:
    """
    比べる相手が幾つかあれば, 最も手強い相手との判定を出し, 相手の名前と
    比べた相手の数を文に書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 の多い値: 平均より良く見えても, いつも 0 より悪い
    rows = [
        {"rows": 400, "better_rows": 300, "worse_rows": 100,
         "trivial_answer": 4.615},
        {"rows": 400, "better_rows": 120, "worse_rows": 260,
         "trivial_answer": 0.0, "trivial_name": "常に 0 を返すモデル"},
        {"rows": 400, "better_rows": 150, "worse_rows": 200,
         "trivial_answer": 0.5,
         "trivial_name": "常に中央値 (0.5) を返すモデル"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "bad"
    assert "のうち、常に 0 を返すモデルより誤差が小さい行が 120 行" in (
        verdict.text or ""
    )
    assert "比べた相手のうち、最も手強い相手と比べた結果です。" in (
        verdict.text or ""
    )

    # 分類で名前のある相手 (今のやり方) が手強い
    rows = [
        {"rows": 100, "correct": 90, "trivial_correct": 70,
         "trivial_answer": "no"},
        {"rows": 100, "correct": 90, "trivial_correct": 88,
         "trivial_name": "今のやり方 (前の日と同じ)"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "unclear"
    # 同じ行で数えた相手は, 名前があっても同じ行の数だと添える
    assert "同じ 100 行で、今のやり方 (前の日と同じ) は 88.0% です。" in (
        verdict.text or ""
    )

    # 判定できない行は飛ばし, 1 つしか判定できなければ数を添えない
    rows = [{"rows": 12}, {"rows": 20, "better_rows": 15, "worse_rows": 5}]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "good"
    assert "比べた" not in (verdict.text or "")
    assert verdict_of(
        [table("trivial_test", "test", [{"rows": 12}])]
    ).reason == BAD_SHAPE


def test_name_ends_with_parenthesis() -> None:
    """
    括弧で終わる相手の名前の後ろに空白を置き, 助詞が括弧に続かないことを
    確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    name = "学習済みの特徴の上に頭だけ学習したモデル (backbone: whisper-tiny)"
    verdict = verdict_from_row({
        "rows": 12, "correct": 8, "trivial_correct": 11,
        "trivial_name": name,
    }, "test")
    assert verdict.text is not None
    assert f"{name} でも 91.7% 当たります。" in verdict.text
    assert ")でも" not in verdict.text


def test_verdict_reported_rival() -> None:
    """
    問題で答えた今のやり方の値 (別のデータで数えた値) の相手に負けた
    モデルを, いつも一番多い答えに勝っていても良いと判定しないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分類: いつも一番多い答え (33.3%) には勝つが, 今のやり方 (97%) に負ける
    rows = [
        {"rows": 45, "correct": 29, "trivial_correct": 15,
         "trivial_answer": "sneaker"},
        {"rows": 45, "correct": 29, "trivial_rate": 0.97,
         "trivial_name": "今のやり方"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "bad"
    assert verdict.text == (
        "テスト用の 45 行で、accuracy は 64.4% (29/45) でした。今のやり方でも 97.0% "
        "当たります。今のやり方の値は別のデータで数えたので、目安です。"
        "比べた相手のうち、最も手強かったのは今のやり方です。"
        "この判定は、常に同じ値を返すモデルと、今のやり方とだけ比べて"
        "います。"
    )

    # 分類: 今のやり方の値を上回れば, 文に目安であることを添えて緑
    verdict = verdict_from_row(
        {"rows": 200, "correct": 190, "trivial_rate": 0.85,
         "trivial_name": "今のやり方"}, "test"
    )
    assert verdict.level == "good"
    assert verdict.text is not None
    assert verdict.text.endswith("目安です。")
    # 相手の値は別のデータで数えたので「同じ 200 行で、」を付けない
    assert "同じ" not in verdict.text

    # 回帰: 誤差の大小だけで決め, 確率は求めない
    rows = [
        {"rows": 50, "better_rows": 40, "worse_rows": 10},
        {"rows": 50, "error": 12.0, "trivial_error": 8.0,
         "error_name": "MAE", "trivial_name": "今のやり方"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "bad"
    assert verdict.title == "比べる相手を下回りました"
    assert verdict.p_value is None
    assert verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 50 行で、MAE は 12 でした。今のやり方 (8) より小さく"
        "なっていません。"
    )
    rows[1]["error"] = 5.0
    assert verdict_of([table("trivial_test", "test", rows)]).level == "good"

    # 形の違う値 (割合が 1 を超える, 負の誤差) は判定しない
    for row in (
        {"rows": 10, "correct": 5, "trivial_rate": 1.5},
        {"rows": 10, "error": -1.0, "trivial_error": 2.0},
    ):
        assert verdict_from_row(row, "test").reason == BAD_SHAPE


def test_duck_typed_evaluation() -> None:
    """
    name, split, kind, rows, total_rows を持つ別の型の評価でも判定でき,
    判定が辞書になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    evaluation = SimpleNamespace(
        name="trivial_test", split="test", kind="table",
        rows=[{"rows": 12, "correct": 5, "trivial_correct": 9}],
        total_rows=1
    )
    verdict = verdict_of([evaluation])
    assert verdict.level == "bad"
    data = verdict.to_dict()
    assert data["title"] == "比べる相手を明らかに下回りました"
    assert data["split"] == "test" and data["rows"] == 12

    # 評価が無ければ記録していない灰
    assert verdict_of([]).reason == NOT_RECORDED


def stability(
    rows: list[dict[str, Any]], split: str = "all",
    better: Any = None, guard: bool = False, name: str = "group_stability"
) -> Evaluation:
    """
    比べる相手との差の表 (グループ分けの安定性の形) の評価を作る関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        表の行
    split: str = "all"
        分割
    better: Any = None
        列ごとの向き (None なら ari と silhouette が大きいほど良い)
    guard: bool = False
        守る指標の表か
    name: str = "group_stability"
        評価の名前

    Returns
    ----------
    evaluation: Evaluation
        表の評価
    """
    evaluation = Evaluation(
        name=name, split=split, kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0]) if rows else [],
        better=(
            {"ari": "higher", "silhouette": "higher"} if better is None
            else better
        ),
        baseline="列の特徴をそのまま k-means で分けたグループ", guard=guard
    )

    return evaluation


# グループ分けの安定性の行 (ari は相手より良く, シルエット係数は悪い)
STABILITY_ROW = {
    "k": 6, "ari": 0.9, "ari_baseline": 0.8, "ari_diff": 0.1,
    "silhouette": 0.208, "silhouette_baseline": 0.3,
    "silhouette_diff": -0.092,
}


def test_verdict_from_diff_table() -> None:
    """
    trivial_<分割> の表が無い実験を, 比べる相手との差の表で判定し,
    最も悪い指標の判定と指標ごとの文を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 つでも悪い指標があれば赤 (良く見える指標だけで判定しない)
    verdict = verdict_of([stability([STABILITY_ROW])])
    assert verdict.level == "bad" and verdict.split == "all"
    assert verdict.title == "比べる相手を下回りました"
    assert verdict.text == (
        "全てのデータで数えた調整ランド指数 (ARI) の平均は 0.9 で、列の"
        "特徴をそのまま k-means で分けたグループ (0.8) より良い値でした。"
        "全てのデータで数えたシルエット係数は 0.208 で、列の特徴をそのまま "
        "k-means で分けたグループ (0.3) より悪い値でした。"
    )
    assert verdict.chance == (
        "差を出したのは 1 つの結果だけなので、この差が偶然で起きる見込みは"
        "求めていません。"
    )
    assert verdict.p_value is None and verdict.rows is None

    # 全て良い向きなら緑, 差が無い指標があれば黄
    good = {**STABILITY_ROW, "silhouette_diff": 0.05}
    assert verdict_of([stability([good])]).level == "good"
    same = {**good, "ari_diff": 0.0}
    assert verdict_of([stability([same])]).level == "unclear"

    # 小さいほど良い指標は負の差が良い. 向きは <指標>_diff を先に見る
    lower = {"error": 1.0, "error_baseline": 2.0, "error_diff": -1.0}
    found = verdict_of([stability([lower], "test", {"error_diff": "lower"})])
    assert found.level == "good" and found.split == "test"
    assert found.text.startswith("テスト用で数えた error は 1 で、")

    # 向きを書いていない差の列は使わない (名前から推し量らない)
    assert verdict_of(
        [stability([STABILITY_ROW], better={})]
    ).reason == NOT_RECORDED
    assert verdict_of(
        [stability([STABILITY_ROW], better={"ari": "up"})]
    ).reason == NOT_RECORDED

    # 守る指標の表, 2 行の表, 学習用の分割は使わない
    assert verdict_of(
        [stability([STABILITY_ROW], guard=True)]
    ).reason == NOT_RECORDED
    assert verdict_of(
        [stability([STABILITY_ROW, STABILITY_ROW])]
    ).reason == NOT_RECORDED
    assert verdict_of(
        [stability([STABILITY_ROW], "train")]
    ).reason == NOT_RECORDED

    # 値が数でなければ判定しない
    broken = {**STABILITY_ROW, "ari_diff": None, "silhouette": "x"}
    assert verdict_of([stability([broken])]).reason == BAD_SHAPE

    # テスト用を全ての行より先に使う
    test_row = {"ari": 0.5, "ari_baseline": 0.9, "ari_diff": -0.4}
    found = verdict_of([
        stability([good]), stability([test_row], "test", name="z_test")
    ])
    assert found.level == "bad" and found.split == "test"

    # trivial_<分割> の表があれば, そちらだけで判定する
    trivial = table(
        "trivial_test", "test",
        [{"rows": 120, "correct": 102, "trivial_correct": 90}]
    )
    found = verdict_of([trivial, stability([STABILITY_ROW])])
    assert found.level == "good" and found.split == "test"

    # columns と better を持たない別の型の評価は, 差の表として読まない
    plain = SimpleNamespace(
        name="group_stability", split="all", kind="table",
        rows=[STABILITY_ROW], total_rows=1
    )
    assert verdict_of([plain]).reason == NOT_RECORDED


def test_verdict_from_template_diff_tables() -> None:
    """
    効果の見積もり, 需要の予測と発注, 異常の検知のテンプレートが書く差の表で,
    判定が灰にならず, 指標の向きと名前が文に出ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 効果: Qini 係数を無作為に配る場合 (0) と比べる
    uplift = Evaluation(
        name="uplift_test", split="test", kind="table",
        rows=[{"rows": 300, "qini": 0.12, "uplift_at_k": 0.3,
               "effect": 0.1, "qini_baseline": 0.0, "qini_diff": 0.12}],
        total_rows=1,
        columns=["rows", "qini", "uplift_at_k", "effect", "qini_baseline",
                 "qini_diff"],
        better={"qini": "higher", "qini_baseline": "higher",
                "qini_diff": "higher", "uplift_at_k": "higher"},
        baseline="無作為に配る場合"
    )
    found = verdict_of([uplift])
    assert found.level == "good" and found.split == "test"
    assert found.text == (
        "テスト用で数えた Qini 係数は 0.12 で、無作為に配る場合 (0) より"
        "良い値でした。"
    )

    # 需要: 発注の損は小さいほど良い. 差の列の無い指標 (mae) は判定に
    # 使わない
    row = {"rows": 8, "mae": 4.5, "order_cost": 1200.0,
           "order_cost_baseline": 1188.0, "order_cost_diff": 12.0}
    demand = Evaluation(
        name="demand_test", split="test", kind="table", rows=[row],
        total_rows=1, columns=list(row),
        better={"mae": "lower", "order_cost": "lower",
                "order_cost_baseline": "lower", "order_cost_diff": "lower"},
        baseline="前の期間と同じ数を発注する場合"
    )
    found = verdict_of([demand])
    assert found.level == "bad"
    assert found.text == (
        "テスト用で数えた発注の損は 1200 で、前の期間と同じ数を発注する場合"
        " (1188) より悪い値でした。"
    )
    # 判定の文の名前が, 評価の表の列の名前と同じ METRIC_NAMES から来ることを
    # 確認する
    order_name = EVALUATION_COLUMN_NAMES["demand"]["order_cost"]
    assert order_name == METRIC_NAMES["order_cost"]
    assert order_name in found.text
    cheaper = {**row, "order_cost": 900.0, "order_cost_diff": -288.0}
    assert verdict_of(
        [replace(demand, rows=[cheaper])]
    ).level == "good"

    # 異常: Precision@K を無作為に K 件を選ぶ場合 (異常の割合) と比べる
    anomaly = Evaluation(
        name="anomaly_test", split="test", kind="table",
        rows=[{"rows": 100, "anomalies": 4, "k": 5,
               "precision_at_k": 0.04, "average_precision": 0.3,
               "precision_at_k_baseline": 0.04,
               "precision_at_k_diff": 0.0}],
        total_rows=1,
        columns=["rows", "anomalies", "k", "precision_at_k",
                 "average_precision", "precision_at_k_baseline",
                 "precision_at_k_diff"],
        better={"precision_at_k": "higher", "average_precision": "higher",
                "precision_at_k_baseline": "higher",
                "precision_at_k_diff": "higher"},
        baseline="無作為に K 件を選ぶ場合"
    )
    found = verdict_of([anomaly])
    assert found.level == "unclear"
    assert found.text == (
        "テスト用で数えた Precision@K は 0.04 で、無作為に K 件を選ぶ場合 "
        "(0.04) と同じでした。"
    )
