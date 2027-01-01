"""
指標の表 (METRICS) の取りうる範囲 (range, ceiling) と評価で出す図
(figures), それを返す metric_range と metric_figures, 今のやり方での
指標の値の確認が表の範囲を使うことを確認するテスト

問題の設定, 学習・評価, 結論の画面が, 同じ表から範囲と図を読めることを
確かめる
"""

from typing import Any, Optional

import pytest

from ml_quest import (
    EVALUATION_TITLES, FIGURE_NAMES, METRIC_EXTRA_NOTES, METRIC_EXTRA_RANGES,
    METRICS, PART, answer, check, metric_figures, metric_range,
    new_problem
)
from ml_quest.check import reported_range


def problem_of(**answers: Any) -> dict:
    """
    答えを入れた問題の設定を作る関数

    Parameters
    ----------
    **answers: Any
        段の中の項目の場所 (. は __ で書く) と答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("指標の範囲")
    for key, value in answers.items():
        problem = answer(problem, f"{PART}.{key.replace('__', '.')}", value)

    return problem


def is_bound(value: Any) -> bool:
    """
    範囲の端の値 (数か None) かを返す関数

    Parameters
    ----------
    value: Any
        範囲の low か high

    Returns
    ----------
    bound: bool
        None か, 真偽値でない数なら True
    """
    bound = value is None or (
        isinstance(value, (int, float)) and not isinstance(value, bool)
    )

    return bound


def test_every_metric_has_range_and_figures() -> None:
    """
    other 以外の全ての行が範囲と図の並びを持ち, 図は名前の表にあり, 上限
    に届かない文は画面の文の句読点で書くことを確かめる関数

    Returns
    ----------
    None
    """
    for item in METRICS:
        if item["value"] == "other":
            assert "range" not in item and "figures" not in item
            continue
        low, high = item["range"]["low"], item["range"]["high"]
        assert is_bound(low) and is_bound(high), item["value"]
        assert low is None or high is None or low < high, item["value"]
        assert set(item["figures"]) <= set(FIGURE_NAMES), item["value"]
        ceiling = item.get("ceiling")
        if ceiling is not None:
            assert high is not None, item["value"]
            assert ceiling.endswith("。") and "," not in ceiling


def test_extra_ranges_cover_extra_metrics() -> None:
    """
    選べない指標の表が, 意味の文を持つ全ての指標の範囲を持つことを確かめる
    関数

    Returns
    ----------
    None
    """
    assert set(METRIC_EXTRA_RANGES) == set(METRIC_EXTRA_NOTES)
    for value, bounds in METRIC_EXTRA_RANGES.items():
        assert set(bounds) == {"low", "high"}, value
        assert is_bound(bounds["low"]) and is_bound(bounds["high"]), value


def test_rate_notes_match_range() -> None:
    """
    意味の文に「0 から 1」と書いた行は, 範囲も 0 から 1 であることを確かめ
    る関数

    Returns
    ----------
    None
    """
    for item in METRICS:
        if "0 から 1。" in (item["note"] or ""):
            assert item["range"] == {"low": 0, "high": 1}, item["value"]


def test_figure_names_match_evaluation_titles() -> None:
    """
    テンプレートが評価に書く図は, 評価の種類の名前と同じ名前であることを確かめる
    関数

    Returns
    ----------
    None
    """
    for figure, name in FIGURE_NAMES.items():
        if figure in EVALUATION_TITLES:
            assert EVALUATION_TITLES[figure] == name


@pytest.mark.parametrize(("metric", "low", "high", "ceiling"), [
    ("accuracy", 0, 1, False), ("acc", 0, 1, False),
    ("mae", 0, None, False), ("silhouette", -1, 1, False),
    ("recall_at_k", 0, 1, True), ("precision_at_k", 0, 1, True),
    ("order_cost", 0, None, False), ("ari", None, 1, False),
])
def test_metric_range(metric: str, low: Any, high: Any,
                      ceiling: bool) -> None:
    """
    範囲を, 選べる指標の行, 別名, 選べない指標の表から返すことを確かめる
    関数

    Parameters
    ----------
    metric: str
        指標の値
    low: Any
        期待する下限
    high: Any
        期待する上限
    ceiling: bool
        上限に届かない文を持つか

    Returns
    ----------
    None
    """
    bounds = metric_range(metric)
    assert (bounds["low"], bounds["high"]) == (low, high)
    assert (bounds["ceiling"] is not None) is ceiling


@pytest.mark.parametrize("metric", ["other", "f1"])
def test_metric_range_unknown(metric: str) -> None:
    """
    表に無い値と other は範囲も図も持たないことを確かめる関数

    Parameters
    ----------
    metric: str
        指標の値

    Returns
    ----------
    None
    """
    assert metric_range(metric) is None
    assert metric_figures(metric) == []


@pytest.mark.parametrize(("answers", "low", "figures"), [
    ({"role": "predict", "target__kind": "column",
      "task": "classification"}, 0, ["roc", "pr", "confusion_matrix"]),
    ({"role": "group"}, None, []),
    ({}, None, []),
])
def test_loss_follows_problem(answers: dict, low: Optional[int],
                              figures: list) -> None:
    """
    同じ値の行 (loss) の範囲と図を, 問題の設定に合う行から引き, 決まら
    なければ全ての行を含む範囲と, 全ての行にある図を返すことを確かめる
    関数

    Parameters
    ----------
    answers: dict
        問題の設定の答え
    low: Optional[int]
        期待する下限
    figures: list
        期待する図の並び

    Returns
    ----------
    None
    """
    problem = problem_of(**answers)
    assert metric_range("loss", problem)["low"] == low
    assert metric_range("loss", problem)["high"] is None
    assert metric_figures("loss", problem) == figures


def test_regression_figures() -> None:
    """
    MAE と RMSE の図が, 表の列の回帰では予測と正解の散布図と残差の
    ヒストグラムで, 正解が数値の配列か, どちらか決まらなければ図が無い
    ことを確かめる関数

    Returns
    ----------
    None
    """
    column = problem_of(role="predict", target__kind="column",
                        task="regression")
    field = problem_of(role="predict", target__kind="array")
    for metric in ("mae", "rmse"):
        assert metric_figures(metric, column) == ["predicted_actual",
                                                  "residuals"]
        assert metric_figures(metric, field) == []
        assert metric_figures(metric) == []


def current_findings(metric: str, value: Any) -> list[dict]:
    """
    指標と今のやり方での値を答えた問題の設定の, 値の確認を返す関数

    Parameters
    ----------
    metric: str
        最良を選ぶ指標
    value: Any
        今のやり方での指標の値

    Returns
    ----------
    found: list[dict]
        今のやり方での指標の値の確認
    """
    problem = answer(new_problem("指標の範囲"), "ml.use", True)
    problem = answer(problem, f"{PART}.role", "predict")
    problem = answer(problem, f"{PART}.target.kind",
                     "point_cloud" if metric == "chamfer" else "mask")
    problem = answer(problem, f"{PART}.evaluation.metric", metric)
    problem = answer(problem, f"{PART}.evaluation.current", value)
    found = [item for item in check(problem)
             if item["id"] == f"{PART}.evaluation.current"]

    return found


@pytest.mark.parametrize(("metric", "value", "text"), [
    ("iou", 0.85, None),
    ("iou", 85, "IoU は 0 から 1 の割合で書いてください"),
    ("miou", 1.5, "mIoU は 0 から 1 の割合で書いてください"),
    ("iou", -0.1, "負です"),
    ("chamfer", 120.0, None),
    ("chamfer", -1.0, "負です"),
])
def test_current_value_uses_range(metric: str, value: float,
                                  text: Optional[str]) -> None:
    """
    今のやり方での指標の値を, 指標の表の範囲で確かめることを確認する関数

    Parameters
    ----------
    metric: str
        最良を選ぶ指標
    value: float
        今のやり方での指標の値
    text: Optional[str]
        期待するエラーの文の一部 (エラーが無ければ None)

    Returns
    ----------
    None
    """
    found = current_findings(metric, value)
    if text is None:
        assert found == []
        return
    assert [item["level"] for item in found] == ["error"]
    assert text in found[0]["message"]


@pytest.mark.parametrize(("metric", "answers", "value", "text"), [
    ("loss", {"role": "predict", "target__kind": "column",
              "task": "classification"}, -0.1, "負です"),
    ("reward", {"role": "effect", "autonomous": True}, -5.0, None),
    ("silhouette", {"role": "group"}, -1.5,
     "シルエット係数は -1 以上の値で書いてください"),
    ("silhouette", {"role": "group"}, -0.5, None),
    ("chrf", {"role": "generate", "target__kind": "text"}, 120.0,
     "chrF は 100 以下の値で書いてください"),
    ("bleu", {"role": "generate", "target__kind": "text"}, 35.0, None),
])
def test_reported_range_follows_row(metric: str, answers: dict,
                                    value: float,
                                    text: Optional[str]) -> None:
    """
    値の確認が, 問題の設定に合う行の範囲を使い, 下限が 0 でない行と
    上限が 1 でない行でも範囲の外をエラーにすることを確かめる関数

    Parameters
    ----------
    metric: str
        最良を選ぶ指標
    answers: dict
        問題の設定の答え
    value: float
        今のやり方での指標の値
    text: Optional[str]
        期待するエラーの文の一部 (エラーが無ければ None)

    Returns
    ----------
    None
    """
    problem = answer(problem_of(**answers), f"{PART}.evaluation.metric",
                     metric)
    found = reported_range(metric, value, problem)
    if text is None:
        assert found == []
        return
    assert [item["level"] for item in found] == ["error"]
    assert text in found[0]["message"]
