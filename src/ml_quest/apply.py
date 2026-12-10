"""
問題で決めた意思決定の当てはめ方

問題の設定の損得から行動するかを決める境目 (decision_threshold) と, 推論の
結論が最新の答えを言うか, まとめて振り分けた結果を言うか (conclusion_scope)
を決める. 学習・評価の段階 (ML-Dashboard. 学習のスクリプトの見逃しと空振りの
表を通して), 推論の段階 (ML-Provide), ML-Studio が同じ関数を呼ぶので, 段階
ごとに当てはめ方が変わらない. ファイルは読まない
"""

from decimal import Decimal
from typing import Any, Optional

from ml_quest.check import is_finite
from ml_quest.parts import parts_of, part_problem
from ml_quest.problem import active_value, upgrade_problem
from ml_quest.questions import PART

# 境目の名前 (型ごと. 対象を選ぶ型は効果の渡し方ごと)
THRESHOLD_NAMES = {
    "quantity": "置く分位点の水準",
    "share": "得になる当たりの確率の下限",
    "uplift": "得になる確率の差の大きさの下限",
    "triage": "回す確率のしきい値",
    "order": "発注に使う分位点の水準",
}

# 結論の型の名前 (latest は最新の答え, batch はまとめて振り分けた結果)
SCOPE_NAMES = {"latest": "最新の答え", "batch": "まとめて振り分けた結果"}


def decision_threshold(decision: Any) -> Optional[dict]:
    """
    意思決定の損得から, 行動するかを決める境目を求める関数

    式は ML-Inference の意思決定の型と同じ. 損得を列の名前で書いた場合は
    行ごとに境目が変わるので求めない

    Parameters
    ----------
    decision: Any
        意思決定 (action.decision か, 受け渡しの推論の decision の形)

    Returns
    ----------
    threshold: Optional[dict]
        type (意思決定の型), measure (境目と比べる値. probability は当たりの
        確率, uplift は確率の差の大きさ, quantile は分位点の水準), value
        (境目), inclusive (境目と同じ値で行動するか. 分位点の水準は None),
        name (境目の名前). 境目の無い型と, 損得が列の名前か 0 で境目が決ま
        らない場合は None
    """
    # 型ごとの式 (損得が全て数の場合だけ)
    if not isinstance(decision, dict):
        return None
    kind = decision.get("type")
    if kind == "triage":
        threshold = triage_threshold(decision)
    elif kind == "select":
        threshold = select_threshold(decision)
    elif kind == "quantity":
        threshold = ratio_threshold(
            decision, "under_cost", "over_cost", "quantity"
        )
    elif kind == "order":
        threshold = order_threshold(decision)
    else:
        threshold = None

    return threshold


def triage_threshold(decision: dict) -> Optional[dict]:
    """
    振り分ける型の, 回す確率のしきい値を求める関数

    Parameters
    ----------
    decision: dict
        意思決定 (type は triage)

    Returns
    ----------
    threshold: Optional[dict]
        false_alarm / (miss + false_alarm) 以上の確率で回す境目 (損が列の
        名前か, 2 つとも 0 なら None)
    """
    # 見逃しの損と空振りの損の比
    miss, alarm = decision.get("miss_cost"), decision.get("false_alarm_cost")
    if not (is_finite(miss) and is_finite(alarm)) or miss + alarm <= 0:
        return None
    threshold = {
        "type": "triage", "measure": "probability",
        "value": alarm / (miss + alarm), "inclusive": True,
        "name": THRESHOLD_NAMES["triage"],
    }

    return threshold


def select_threshold(decision: dict) -> Optional[dict]:
    """
    対象を選ぶ型の, 得になる確率 (確率の差の大きさ) の下限を求める関数

    Parameters
    ----------
    decision: dict
        意思決定 (type は select)

    Returns
    ----------
    threshold: Optional[dict]
        防げる割合なら cost / (value × effect), 確率の差なら cost / value
        より大きいと得になる境目 (値が列の名前か, 割る数が 0 以下なら None)
    """
    # 確率の差は効果を使わない (行ごとの見積もりが効果)
    uplift = decision.get("effect_kind") == "uplift"
    names = ("value", "cost") if uplift else ("value", "cost", "effect")
    if not all(is_finite(decision.get(name)) for name in names):
        return None
    worth = decision["value"]
    if not uplift:
        worth *= decision["effect"]
    if worth <= 0:
        return None
    kind = "uplift" if uplift else "share"
    threshold = {
        "type": "select",
        "measure": "uplift" if uplift else "probability",
        "value": decision["cost"] / worth, "inclusive": False,
        "name": THRESHOLD_NAMES[kind],
    }

    return threshold


def ratio_threshold(
    decision: dict, short: str, spare: str, kind: str
) -> Optional[dict]:
    """
    足りない損と余る損の比から, 置く分位点の水準を求める関数

    Parameters
    ----------
    decision: dict
        意思決定
    short: str
        足りないときの損の項目
    spare: str
        余ったときの損の項目
    kind: str
        意思決定の型

    Returns
    ----------
    threshold: Optional[dict]
        short / (short + spare) の水準 (損が列の名前か, 2 つとも 0 なら
        None)
    """
    # 2 つの損の比 (小数のまま. ML-Inference は百分位に丸めて分位点を選ぶ)
    under, over = decision.get(short), decision.get(spare)
    if not (is_finite(under) and is_finite(over)) or under + over <= 0:
        return None
    threshold = {
        "type": kind, "measure": "quantile",
        "value": under / (under + over), "inclusive": None,
        "name": THRESHOLD_NAMES[kind],
    }

    return threshold


def order_threshold(decision: dict) -> Optional[dict]:
    """
    発注の判断の, 発注に使う水準 τ を求める関数

    Parameters
    ----------
    decision: dict
        意思決定 (type は order)

    Returns
    ----------
    threshold: Optional[dict]
        τ = shortage_cost / (shortage_cost + holding_cost) (10 進の表記
        どおりに求めた値. 損が正の数でなければ None)
    """
    # 2 つの損が正の数のときだけ (10 進の表記どおり. ML-Inference の水準の
    # 求め方と同じ)
    costs = [decision.get(key) for key in ("shortage_cost", "holding_cost")]
    if not all(is_finite(value) and value > 0 for value in costs):
        return None
    shortage, holding = (Decimal(str(value)) for value in costs)
    threshold = {
        "type": "order", "measure": "quantile",
        "value": float(shortage / (shortage + holding)), "inclusive": None,
        "name": THRESHOLD_NAMES["order"],
    }

    return threshold


def conclusion_scope(problem: Any) -> Optional[dict]:
    """
    推論の結論が, 最新の答えを言うか, まとめて振り分けた結果を言うかを
    問題の設定の答えから決める関数

    時刻の順に先を予測する段 (時系列の予測と, 需要の予測と発注) があれば,
    決める時点の最新の行 (系列があれば系列ごと) の答えで動くので latest.
    無ければ推論した行の全てが対象なので batch

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    scope: Optional[dict]
        scope (latest か batch), name (結論の型の名前), time_column (最新の
        行を決める時刻の列. batch と, 時刻の列を答えていない場合は None),
        series_by (最新の行を系列ごとに取る列. 無ければ空), part (時刻の
        列を決めた段の番号. batch は None). 機械学習を使わないか, 役割を
        答えていなければ None
    """
    # 機械学習の役割がある問題だけ
    if not isinstance(problem, dict):
        return None
    if problem.get("format_version") != 3:
        problem = upgrade_problem(problem)
    if active_value(problem, "ml.use") is not True or not parts_of(problem):
        return None

    # 前の段から順に, 時刻の順に先を予測する段を探す
    for index in range(len(parts_of(problem))):
        axis = time_axis(part_problem(problem, index))
        if axis is not None:
            scope = {"scope": "latest", "name": SCOPE_NAMES["latest"],
                     "time_column": axis[0], "series_by": axis[1],
                     "part": index}
            return scope
    scope = {"scope": "batch", "name": SCOPE_NAMES["batch"],
             "time_column": None, "series_by": [], "part": None}

    return scope


def time_axis(single: dict) -> Optional[tuple]:
    """
    1 つの段が時刻の順に先を予測する段なら, 時刻の列と系列を分ける列を
    返す関数

    Parameters
    ----------
    single: dict
        段が 1 つの問題の設定

    Returns
    ----------
    axis: Optional[tuple]
        時刻の列 (答えていなければ None) と系列を分ける列の並び. 先を予測
        する段でなければ None
    """
    # 時系列の予測は時刻の列と系列を分ける列, 需要の予測と発注は日付の列と
    # 商品の id の列 (既製のモデルをそのまま使う役割は除く)
    if active_value(single, f"{PART}.method") == "pretrained":
        return None
    if active_value(single, f"{PART}.task") == "forecasting":
        series = active_value(single, f"{PART}.series_by")
        axis = (
            text_or_none(active_value(single, f"{PART}.time_column")),
            [name for name in series if isinstance(name, str) and name]
            if isinstance(series, list) else [],
        )
        return axis
    if active_value(single, f"{PART}.target.kind") == "demand":
        product = text_or_none(
            active_value(single, f"{PART}.demand.product")
        )
        axis = (text_or_none(active_value(single, f"{PART}.demand.date")),
                [product] if product else [])
        return axis

    return None


def text_or_none(value: Any) -> Optional[str]:
    """
    空でない文字ならそのまま, 他は None を返す関数

    Parameters
    ----------
    value: Any
        答え

    Returns
    ----------
    text: Optional[str]
        空でない文字か None
    """
    # 列の名前として使える答えだけ
    text = value if isinstance(value, str) and value else None

    return text
