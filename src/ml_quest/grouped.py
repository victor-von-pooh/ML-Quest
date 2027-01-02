"""
公開モデルの特徴でグループに分けた実験の結果を, 良し悪しを決めずに伝える文を作る

グループ分けには正解が無いので, いくつに分かれたかと, 分け直しても同じグループになる
かを伝える. 求めていた分け方かは, 使う人がグループの中身を見て決める. 表の行を埋め込ん
で分けた実験は, 列の値をそのまま分けたグループと比べるので, ここでは扱わない
"""

from typing import Any, NamedTuple, Optional

from ml_quest.composed import finite_of

# グループの数ごとの値と, グループの要約の評価の名前
COUNTS_EVALUATION = "group_counts"
SUMMARY_EVALUATION = "group_summary"
GROUPED_EVALUATIONS = (COUNTS_EVALUATION, SUMMARY_EVALUATION)

# グループの要約の最後に付く, 全ての件の行のグループの名前
WHOLE = "全体"

# 分け直したときの一致がこれ以上なら, 同じグループになったとみなす境 (ML-Inference の
# clusters の STABLE と同じ値)
STABLE = 0.8


class Grouped(NamedTuple):
    # 見出し, 文, 注意するか (分け直すとグループが変わるとき)
    title: str
    text: str
    caution: bool


def grouped_reading(evaluations: dict[str, Any]) -> Optional[Grouped]:
    """
    グループ分けの実験の結果を伝える文を作る関数

    Parameters
    ----------
    evaluations: dict[str, Any]
        評価の名前から評価 (EvaluationLike)

    Returns
    ----------
    reading: Optional[Grouped]
        見出しと文. グループの数か, 分け直したときの一致を読めなければ None
    """
    found = groups_of(evaluations.get(COUNTS_EVALUATION),
                      evaluations.get(SUMMARY_EVALUATION))
    if found is None:
        return None
    count, alike = found
    shown = f"{count} {'つ' if count < 10 else '個'}"
    scale = f"分け直す前と後の一致は {alike:.2f} です (1 は同じ、0 は偶然と同じ)。"
    if alike >= STABLE:
        reading = Grouped(
            f"{shown}のグループに分かれました",
            f"分け直しても、ほぼ同じグループになりました。{scale}グループ分けには正解が"
            "無いので、求めていた分け方かは、グループごとの中身を見て決めてください。",
            False
        )
    else:
        reading = Grouped(
            f"{shown}に分けましたが、はっきりした境目は見つかりません",
            f"分け直すとグループが変わります。{scale}グループの数か、分けるのに使う特徴"
            "を変えて試してください。",
            True
        )

    return reading


def groups_of(counts: Any, summary: Any) -> Optional[tuple[int, float]]:
    """
    選んだグループの数と, 分け直したときの一致を返す関数

    Parameters
    ----------
    counts: Any
        グループの数ごとの値の評価 (無ければ None)
    summary: Any
        グループの要約の評価 (無ければ None)

    Returns
    ----------
    found: Optional[tuple[int, float]]
        グループの数と一致 (読めなければ None)
    """
    # 試した数のうち選んだ数は, 要約のグループの行の数
    count = sum(row.get("group") != WHOLE for row in rows_of(summary))
    alike = next((finite_of(row, "stability") for row in rows_of(counts)
                  if finite_of(row, "count") == count), None)
    found = None if count < 2 or alike is None else (count, alike)

    return found


def rows_of(evaluation: Any) -> list[dict[str, Any]]:
    """
    評価の表の行を返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (無ければ None)

    Returns
    ----------
    rows: list[dict[str, Any]]
        行の並び (評価が無いか, 形が違うか, 先頭の行だけに切られていれば空)
    """
    rows = getattr(evaluation, "rows", None)
    whole = isinstance(rows, list) and all(
        isinstance(row, dict) for row in rows
    ) and len(rows) == evaluation.total_rows

    return rows if whole else []
