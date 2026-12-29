"""
式で組み立てる課題で, 始めの値を変えて試した答えが, いくつ同じ良さになったかを
数える

山や谷の多い課題は, 始めの値によって違う答えに着く. 1 通りだけの答えや, 1 つだ
けが飛び抜けて良かった答えには, もっと良いものが残っていることがある. ここでは
数を数えるだけにする. 伝える文は ml_quest.composed が持つ

ファイルは読まない. 実験の設定 (config.yaml) と評価の表は, 呼ぶ側が読んで渡す
"""

from typing import Any, Mapping, Optional

from ml_quest.compose_starts import is_settled, starts_fault
from ml_quest.composed import (
    AIM_KIND, BASELINE_SUFFIX, KEPT_SHARE, MEASURES_EVALUATION, ROUNDING,
    SAME_SHARE, SHARE_COLUMN, STARTS_EVALUATION, TERMS_EVALUATION, finite_of
)

# 組ごとの表の列 (これがそろわない表は, 同じ名前の別の表とみなす)
START_COLUMNS = ("chosen", "total", "worst")


def start_rows(
    config: Any, evaluations: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """
    始めの値を何通り試し, いくつが残した答えと同じ良さになったかを数える関数

    Parameters
    ----------
    config: Any
        実験の設定
    evaluations: Mapping[str, Any]
        評価の名前から評価 (EvaluationLike)

    Returns
    ----------
    rows: list[dict[str, Any]]
        1 つの行. name (始めの値を決めていない, 初めの求める値), count (試し
        た数), lost (式の値を計算できず, 選ばなかった数), same (残した答えと同
        じ良さの数. 残した答えも数える), triable (代わりに, 勾配を使わずに試し
        ながら探せるか). 始めの値を何通りも試せない課題と, 読めない形の設定では
        空
    """
    compose = config.get("compose") if isinstance(config, dict) else None
    parts = compose if isinstance(compose, dict) else {}
    unknowns, terms = rows_of(parts, "unknowns"), rows_of(parts, "terms")
    if not unknowns or starts_fault(
        unknowns, parts.get("models") or {}, terms, parts.get("best"),
        bool(parts.get("search"))
    ):
        return []
    name = next(name for name, item in unknowns.items()
                if not is_settled(item))
    tried = evaluations.get(STARTS_EVALUATION)
    groups = tried.rows if tried is not None and is_starts(tried) else []
    same = same_count(groups, parts.get("best"), terms, evaluations)
    lost = sum(finite_of(row, "total") is None for row in groups)
    triable = parts.get("best") is None and not any(
        "moves" in item for item in terms.values()
    ) and all(
        {"low", "high"} <= set(item) and not {"start", "each"} & set(item)
        for item in unknowns.values()
    )
    rows = [{"name": name, "count": max(len(groups), 1), "lost": lost,
             "same": same, "triable": triable}]

    return rows


def rows_of(parts: dict[str, Any], key: str) -> dict[str, dict]:
    """
    設定の節から, 名前ごとの設定を取り出す関数

    Parameters
    ----------
    parts: dict[str, Any]
        config の compose
    key: str
        節の名前

    Returns
    ----------
    rows: dict[str, dict]
        名前から設定 (形の違うものは除く)
    """
    found = parts.get(key)
    rows = {str(name): item for name, item in found.items()
            if isinstance(item, dict)} if isinstance(found, dict) else {}

    return rows


def is_starts(evaluation: Any) -> bool:
    """
    始めの値の違う組ごとの表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike)

    Returns
    ----------
    shaped: bool
        列がそろい, 全ての行があり, 結果に使った組が 1 つだけあれば True
    """
    rows = evaluation.rows
    shaped = (
        evaluation.kind == "table" and isinstance(rows, list)
        and 0 < len(rows) == evaluation.total_rows
        and all(isinstance(row, dict) and set(START_COLUMNS) <= set(row)
                for row in rows)
        and sum(row["chosen"] is True for row in rows) == 1
    )

    return shaped


def same_count(
    groups: list[dict[str, Any]], best: Optional[str],
    terms: dict[str, dict], evaluations: Mapping[str, Any]
) -> int:
    """
    残した答えと同じ良さになった組を数える関数

    同じとみなす差は, 比べる相手からの良くなり方に対する割合で決める. 合う値を
    探す課題では, どの組も 0 に近い値で終わり, 値どうしの比では見分けられない

    Parameters
    ----------
    groups: list[dict[str, Any]]
        組ごとの表の行 (1 通りだけなら空)
    best: Optional[str]
        最良の時点を選ぶ値の名前 (無ければ, 小さくする式の合計で比べる)
    terms: dict[str, dict]
        式の設定 (weight を読む)
    evaluations: Mapping[str, Any]
        評価の名前から評価

    Returns
    ----------
    count: int
        組の数 (残した組も数える)
    """
    if not groups:
        return 1
    chosen = next(row for row in groups if row["chosen"] is True)
    marked = f"{best} (測る式)"
    column = "total" if best is None else marked if marked in chosen else best
    value, base = finite_of(chosen, column), rival_total(best, terms,
                                                         evaluations)
    if value is None:
        return 1
    margin = SAME_SHARE * abs(value if base is None else base - value)
    limit = max(kept_limit(evaluations), finite_of(chosen, "worst") or 0.0)
    pairs = [(finite_of(row, column), finite_of(row, "worst"))
             for row in groups]
    count = sum(
        None not in pair and abs(pair[0] - value) <= margin
        and pair[1] <= limit for pair in pairs
    )

    return count


def rival_total(
    best: Optional[str], terms: dict[str, dict],
    evaluations: Mapping[str, Any]
) -> Optional[float]:
    """
    組を選ぶ値の, 比べる相手での値を返す関数

    Parameters
    ----------
    best: Optional[str]
        最良の時点を選ぶ値の名前
    terms: dict[str, dict]
        式の設定
    evaluations: Mapping[str, Any]
        評価の名前から評価

    Returns
    ----------
    total: Optional[float]
        値 (計算できなければ None)
    """
    if best is not None:
        measured = evaluations.get(MEASURES_EVALUATION)
        rows = [] if measured is None else measured.rows
        total = finite_of(rows[0], f"{best}{BASELINE_SUFFIX}") if (
            rows
        ) else None
        return total
    shares = []
    for row in evaluations[TERMS_EVALUATION].rows:
        if row["kind"] != AIM_KIND:
            continue
        value = finite_of(row, "value_baseline")
        weight = finite_of({"weight": 1, **terms.get(row["name"], {})},
                           "weight")
        shares.append(None if None in (value, weight) else value * weight)
    total = None if None in shares else sum(shares)

    return total


def kept_limit(evaluations: Mapping[str, Any]) -> float:
    """
    条件を守れたとみなす, 破った量の上限を返す関数

    Parameters
    ----------
    evaluations: Mapping[str, Any]
        評価の名前から評価

    Returns
    ----------
    limit: float
        上限. 比べる値の大きさは, 破った量と割合の列から戻す. 破っていなけれ
        ば, 学習の前に測った条件の値の散らばりを使う
    """
    sizes = [0.0]
    for row in evaluations[TERMS_EVALUATION].rows:
        worst, share = finite_of(row, "worst"), finite_of(row, SHARE_COLUMN)
        sizes.append(worst / share if worst and share
                     else finite_of(row, "scale") or 0.0)
    limit = max(ROUNDING, KEPT_SHARE * max(sizes))

    return limit
