"""
指標の意味の文 (METRICS の note) に範囲と上限に届かない文が入ること,
指標の問いの選択肢が同じ文を持つこと, 選ぶ問いが今の答えの名前を持つこと
を確認するテスト

問題の設定の画面が, 学習・評価と結論の画面と同じ指標の説明と範囲を, 選ぶ
場面で出せることを確かめる
"""

from ml_quest import (
    METRIC_EXTRA_NOTES, METRIC_EXTRA_RANGES, METRIC_NAMES, METRICS,
    example_problem, metric_note, metric_range, questions
)
from ml_quest.problem import set_value

# 役割の場所
PART = "ml.parts.0"

# 最良を選ぶ指標の問いの識別子
METRIC_KEY = f"{PART}.evaluation.metric"


def with_answers(name: str, answers: dict) -> dict:
    """
    例の問題に答えを直に書いた問題の設定を作る関数

    Parameters
    ----------
    name: str
        例の問題の名前
    answers: dict
        問いの識別子と答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # answer は選択肢に無い組を断るので, 古い答えを残すために直に書く
    problem = example_problem(name)
    for key, value in answers.items():
        set_value(problem, key, value)

    return problem


def item_of(problem: dict, key: str) -> dict:
    """
    問いの並びから, 識別子の問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    item: dict
        問い (questions の 1 つ)
    """
    item = next(found for found in questions(problem) if found["id"] == key)

    return item


def test_bounded_notes_state_range() -> None:
    """
    範囲の両端が決まる指標は, 意味の文に「<下限> から <上限>」を書くこと
    を確かめる関数 (選べない指標の表も)

    Returns
    ----------
    None
    """
    rows = [(item["value"], item["note"], item["range"])
            for item in METRICS if item["value"] != "other"]
    rows += [(metric, note, METRIC_EXTRA_RANGES[metric])
             for metric, note in METRIC_EXTRA_NOTES.items()]
    for metric, note, bounds in rows:
        low, high = bounds["low"], bounds["high"]
        if low is not None and high is not None:
            assert f"{low} から {high}" in note, metric


def test_ceiling_follows_note() -> None:
    """
    上限に届かない指標の意味の文は, 表の文の後ろに上限の文を添え, 他の
    指標は表の文のままであることを確かめる関数

    Returns
    ----------
    None
    """
    for metric in ("recall_at_k", "precision_at_k"):
        row = next(item for item in METRICS if item["value"] == metric)
        assert metric_note(metric) == row["note"] + row["ceiling"]
        assert metric_note(metric).endswith("1 に届きません。")
    accuracy = next(item["note"] for item in METRICS
                    if item["value"] == "accuracy")
    assert metric_note("accuracy") == accuracy
    assert metric_range("accuracy")["ceiling"] is None


def test_metric_choices_carry_notes() -> None:
    """
    指標の問いの選択肢が, 今の答えに合う行の意味の文 (上限の文を含む) を
    持ち, その他は持たないことを確かめる関数

    Returns
    ----------
    None
    """
    problem = with_answers("総菜を作る量", {f"{PART}.role": "rank"})
    choices = item_of(problem, METRIC_KEY)["choices"]
    notes = {choice["value"]: choice.get("note") for choice in choices}
    assert set(notes) == {"loss", "recall_at_k", "ndcg", "other"}
    for value in ("loss", "recall_at_k", "ndcg"):
        assert notes[value] == metric_note(value, problem), value
    assert "1 に届きません。" in notes["recall_at_k"]
    assert notes["other"] is None


def test_other_choices_have_no_note() -> None:
    """
    指標でない問いの選択肢は意味の文を持たないことを確かめる関数

    Returns
    ----------
    None
    """
    problem = example_problem("総菜を作る量")
    for item in questions(problem):
        if item["id"] == METRIC_KEY:
            continue
        assert all("note" not in choice for choice in item["choices"]), (
            item["id"]
        )


def test_stale_answer_has_label() -> None:
    """
    答えを変えて今の選択肢から外れた古い答えも, 選択肢の名前 (説明の
    括弧の前) を value_label に持つことを確かめる関数

    Returns
    ----------
    None
    """
    # 観測から動作を決める役割で成功率を選び, 役割を予測するに変えた問題
    problem = with_answers("総菜を作る量", {
        f"{PART}.role": "predict", f"{PART}.target.kind": "column",
        METRIC_KEY: "success_rate", "verification.method": "holdout",
    })
    metric = item_of(problem, METRIC_KEY)
    assert "success_rate" not in [item["value"]
                                  for item in metric["choices"]]
    assert metric["value_label"] == "成功率"
    method = item_of(problem, "verification.method")
    assert method["value_label"] == "学習に使わないまとまり"


def test_value_label_of_current_answer() -> None:
    """
    今の選択肢にある答えも名前を持ち, 選ぶ問いでない問いと答えの無い問い
    は value_label を持たないことを確かめる関数

    Returns
    ----------
    None
    """
    problem = example_problem("総菜を作る量")
    items = {item["id"]: item for item in questions(problem)}
    role = items[f"{PART}.role"]
    assert role["value_label"] == next(
        choice["label"].split(" (")[0] for choice in role["choices"]
        if choice["value"] == role["value"]
    )
    assert "value_label" not in items["issue.owner"]


def test_loss_label_follows_choices() -> None:
    """
    loss の名前は, 今の答えに合う選択肢があればその名前 (分類は
    cross-entropy loss) で, 合う選択肢が無ければ名前の表と同じ loss で
    あることを確かめる関数

    Returns
    ----------
    None
    """
    # 分類では画面の選択肢と同じ名前
    classified = with_answers("総菜を作る量", {
        f"{PART}.role": "predict", f"{PART}.target.kind": "column",
        f"{PART}.task": "classification", METRIC_KEY: "loss",
    })
    metric = item_of(classified, METRIC_KEY)
    shown = next(choice["label"] for choice in metric["choices"]
                 if choice["value"] == "loss")
    assert metric["value_label"] == shown.split(" (")[0]
    assert metric["value_label"] == "cross-entropy loss"

    # 回帰の列の予測は loss の行が合わず, どの loss か分からない
    regressed = with_answers("総菜を作る量", {
        f"{PART}.role": "predict", f"{PART}.target.kind": "column",
        f"{PART}.task": "regression", METRIC_KEY: "loss",
    })
    metric = item_of(regressed, METRIC_KEY)
    assert "loss" not in [choice["value"] for choice in metric["choices"]]
    assert metric["value_label"] == METRIC_NAMES["loss"] == "loss"
