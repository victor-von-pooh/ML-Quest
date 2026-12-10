import pytest

from ml_quest import (
    SCOPE_NAMES, answer, conclusion_scope, decision_sensitivity,
    decision_threshold, example_problem, handoff, new_problem
)
from ml_quest.handoff import learned_levels
from test_demand import demand_problem
from test_parts import umbrella_problem

# 傘の課題の損 (見逃し 5, 空振り 1)
UMBRELLA_DECISION = {"type": "triage", "miss_cost": 5,
                     "false_alarm_cost": 1}


def umbrella_triage() -> dict:
    """
    傘の課題を 2 つの段に分け, 最終の答えを損の比で振り分ける問題の設定を
    作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        1 段目が時系列の予測, 2 段目が分類で, 振り分ける問題の設定
    """
    # 最終の答えの意思決定を振り分けに
    problem = answer(umbrella_problem(), "action.decision", UMBRELLA_DECISION)

    return problem


def test_umbrella_threshold_and_scope() -> None:
    """
    傘の課題で, 境目が損の比から決まる 1 / 6 になり, 結論が最新の答えに
    なることを確かめる関数
    """
    # 受け渡しの推論の意思決定と, 問題の設定の意思決定の両方から同じ境目
    problem = umbrella_triage()
    expected = {"type": "triage", "measure": "probability",
                "value": 1 / 6, "inclusive": True,
                "name": "回す確率のしきい値"}
    assert decision_threshold(problem["action"]["decision"]) == expected
    inference = handoff(problem, "傘")["inference"]["decision"]
    assert decision_threshold(inference) == expected
    assert round(expected["value"] * 100, 1) == 16.7

    # 1 段目の時系列の予測の時刻の列で, 最新の行の答えを言う
    assert conclusion_scope(problem) == {
        "scope": "latest", "name": "最新の答え", "time_column": "日付",
        "series_by": [], "part": 0,
    }


def test_churn_threshold_and_scope() -> None:
    """
    解約の引き止め (対象を選ぶ) で, 境目が費用 / (価値 × 効果) になり,
    結論がまとめて振り分けた結果になることを確かめる関数
    """
    # 1500 / (24000 × 0.2) より大きい確率で得になる
    problem = example_problem("解約の引き止め")
    assert decision_threshold(problem["action"]["decision"]) == {
        "type": "select", "measure": "probability",
        "value": 1500 / (24000 * 0.2), "inclusive": False,
        "name": "得になる当たりの確率の下限",
    }
    assert conclusion_scope(problem) == {
        "scope": "batch", "name": SCOPE_NAMES["batch"],
        "time_column": None, "series_by": [], "part": None,
    }


def test_select_uplift_threshold() -> None:
    """
    確率の差で渡す対象を選ぶ型の境目が, 効果を使わず費用 / 価値になること
    を確かめる関数
    """
    # 効果の項目は境目に使わない
    decision = {"type": "select", "value": 2000, "cost": 100,
                "effect_kind": "uplift", "effect_goal": "raise",
                "positive": "1"}
    assert decision_threshold(decision) == {
        "type": "select", "measure": "uplift", "value": 0.05,
        "inclusive": False, "name": "得になる確率の差の大きさの下限",
    }


def test_series_forecast_scope() -> None:
    """
    系列を分ける列のある時系列の予測 (総菜を作る量) が, 系列ごとの最新の
    行の答えを言う型で, 境目が置く分位点の水準になることを確かめる関数
    """
    # 店と品ごとの最新の行
    problem = example_problem("総菜を作る量")
    assert conclusion_scope(problem) == {
        "scope": "latest", "name": "最新の答え", "time_column": "date",
        "series_by": ["store", "item"], "part": 0,
    }
    threshold = decision_threshold(problem["action"]["decision"])
    assert threshold["measure"] == "quantile"
    assert threshold["value"] == pytest.approx(200 / 350)
    assert threshold["inclusive"] is None


def test_demand_scope_and_level() -> None:
    """
    需要の予測と発注で, 商品ごとの最新の行の答えを言い, 境目の水準が
    10 進の表記どおりの τ で学ぶ水準と同じになることを確かめる関数
    """
    # 日付の列と商品の id の列
    problem = demand_problem()
    assert conclusion_scope(problem) == {
        "scope": "latest", "name": "最新の答え", "time_column": "date",
        "series_by": ["product_id"], "part": 0,
    }
    threshold = decision_threshold(problem["action"]["decision"])
    assert threshold["value"] == 0.75
    assert threshold["value"] in learned_levels(problem)

    # 0.1 と 0.2 の τ は 1/3 の小数 (2 進の小数の誤差を持ち込まない)
    order = {"type": "order", "shortage_cost": 0.1, "holding_cost": 0.2,
             "max_order": 10}
    assert decision_threshold(order)["value"] == 1 / 3


def test_threshold_not_decided() -> None:
    """
    境目が決まらない意思決定で None になることを確かめる関数
    """
    # 意思決定しない, 境目の無い型, 列の名前の損, 割る数が 0, 辞書でない
    cases = [
        {"type": "none"},
        {"type": "treat", "budget": 10},
        {"type": "search", "k": 5},
        {"type": "triage", "miss_cost": "miss", "false_alarm_cost": 1},
        {"type": "triage", "miss_cost": 0, "false_alarm_cost": 0},
        {"type": "select", "value": 0, "cost": 10, "effect": 0.5},
        {"type": "select", "value": 100, "cost": 10, "effect": True},
        {"type": "quantity", "under_cost": 0, "over_cost": 0},
        {"type": "order", "shortage_cost": 0, "holding_cost": 1,
         "max_order": 5},
        None,
        "triage",
    ]
    for decision in cases:
        assert decision_threshold(decision) is None, decision


def test_scope_without_ml() -> None:
    """
    機械学習を使わない問題と, 役割を答えていない問題で結論の型が None に
    なることを確かめる関数
    """
    # 機械学習を使わない見本と, 新しい問題と, 辞書でない値
    assert conclusion_scope(
        example_problem("問い合わせの振り分け (機械学習なし)")
    ) is None
    assert conclusion_scope(new_problem("空")) is None
    assert conclusion_scope(None) is None


def test_scope_pretrained_is_batch() -> None:
    """
    既製のモデルをそのまま使う予測は, 時系列でなくまとめて振り分けた結果
    になることを確かめる関数
    """
    # 写真の仕分け (既製のモデル)
    problem = example_problem("写真の仕分け (既製のモデル)")
    assert problem["ml"]["parts"][0]["method"] == "pretrained"
    assert conclusion_scope(problem)["scope"] == "batch"


def test_scope_version1() -> None:
    """
    バージョン 1 の問題の設定でも, 移してから結論の型を決めることを確かめる
    関数
    """
    # バージョン 1 の時系列の予測
    problem = {
        "format_version": 1, "name": "古い",
        "ml": {"use": True, "task": "forecasting", "target": "sales",
               "time_column": "date", "series_by": ["store"],
               "available_lag": 1, "horizon": 1},
        "information": {"columns": ["date", "store", "sales"],
                        "known": ["store"]},
    }
    scope = conclusion_scope(problem)
    assert scope["scope"] == "latest"
    assert scope["time_column"] == "date"
    assert scope["series_by"] == ["store"]
    assert problem["format_version"] == 1


def test_sensitivity_rule_is_threshold() -> None:
    """
    損得の値の幅の決め方の値が, 当てはめ方の境目と同じ値であることを
    確かめる関数
    """
    # 引き止めの価値を幅の中で変えた点ごと
    problem = example_problem("解約の引き止め")
    result = decision_sensitivity(problem, {"value": [12000, 36000]})
    decision = problem["action"]["decision"]
    for point in result["fields"][0]["points"]:
        changed = {**decision, "value": point["value"]}
        assert point["rule"] == decision_threshold(changed)["value"]
    assert result["base"]["rule"] == decision_threshold(decision)["value"]
