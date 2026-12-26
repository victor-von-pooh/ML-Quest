"""
テーマの問いと評価の, 問題の設定への写し (theme)

テーマは, 1 つの目標に向かう問いと結論をつなぐ単位で, ML-Studio が持つ.
段階のアプリはテーマを知らず, 問題の設定だけを読む. そこで ML-Studio が,
問題の付いている問いと, 問いが選んだ評価を, 問題の設定の theme に写す.
使う人に聞く答えではないので, 答えのバージョンには入れない
"""

import copy
import hashlib
import json
import math
from typing import Any, Optional

from ml_quest.problem import normalize_value

# 問題の設定の中の写しの場所
THEME_KEY = "theme"

# 問い方 (結論の答えの形が決まる) と, 画面の名前
QUESTION_KIND_NAMES: dict[str, str] = {
    "usable": "使ってよいか", "choose": "どれにするか",
    "describe": "どうなっているか",
}

# 評価の測り方と, 画面の名前
MEASURE_METHOD_NAMES: dict[str, str] = {
    "fixed": "固定のデータ", "moving": "時間とともに進むデータ",
    "environment": "環境で動かした結果", "human": "人の目",
}

# 指標の向き
BETTERS = ("lower", "higher")

# 評価のバージョンに入れない項目 (名前を直しただけで, 測り直しを求めない
# ため. version は求めた値そのもの)
EVALUATION_UNVERSIONED = ("id", "name", "version")


def is_finite(value: Any) -> bool:
    """
    値が有限の数 (真偽値を除く) かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    finite: bool
        有限の数か
    """
    finite = (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )

    return finite


def evaluation_version(evaluation: dict) -> str:
    """
    評価のバージョン (中身の sha256) を返す関数

    測る項目, 守る線, 測り方, データのどれかを変えると替わる. 名前を
    直しても替わらない

    Parameters
    ----------
    evaluation: dict
        評価 (元は変えない)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)
    """
    # 名前と識別子を除き, 鍵の順をそろえた JSON
    content = {key: value for key, value in evaluation.items()
               if key not in EVALUATION_UNVERSIONED}
    text = json.dumps(normalize_value(content), sort_keys=True,
                      ensure_ascii=False)
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return version


def has_metric_shape(value: Any) -> bool:
    """
    評価の項目 (主な項目か守る線) の形かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    fits: bool
        name が空でない文字で, better が lower か higher か
    """
    fits = (
        isinstance(value, dict) and isinstance(value.get("name"), str)
        and bool(value["name"].strip()) and value.get("better") in BETTERS
    )

    return fits


def has_evaluation_shape(value: Any) -> bool:
    """
    評価の形かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    fits: bool
        測り方が決まったどれかで, 主な項目があり, 守る線が全て項目の
        形で line を持つか
    """
    # 測り方と主な項目
    if not isinstance(value, dict):
        return False
    if value.get("method") not in MEASURE_METHOD_NAMES:
        return False
    if not has_metric_shape(value.get("metric")):
        return False

    # 守る線 (無くてよい)
    guards = value.get("guards")
    if guards is None:
        return True
    fits = isinstance(guards, list) and all(
        has_metric_shape(guard) and is_finite(guard.get("line"))
        for guard in guards
    )

    return fits


def has_question_shape(value: Any) -> bool:
    """
    問いの形かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    fits: bool
        文と問い方があり, 線と気にしない差の範囲は無いか有限の数か
        (範囲は 0 以上)
    """
    # 文と問い方
    if not isinstance(value, dict):
        return False
    text = value.get("text")
    if not isinstance(text, str) or not text.strip():
        return False
    if value.get("kind") not in QUESTION_KIND_NAMES:
        return False

    # 線と, 気にしない差の範囲
    line, margin = value.get("line"), value.get("margin")
    fits = (line is None or is_finite(line)) and (
        margin is None or (is_finite(margin) and margin >= 0)
    )

    return fits


def with_theme(
    problem: dict, theme_id: str, question: dict, evaluation: dict
) -> dict:
    """
    問いと評価を写した問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    theme_id: str
        テーマの識別子
    question: dict
        問い (id, text, kind と, あれば line, margin)
    evaluation: dict
        問いが選んだ評価 (id, name, method, metric, guards, data).
        バージョンはここで求めて入れる

    Returns
    ----------
    copied: dict
        theme を入れた問題の設定

    Raises
    ----------
    ValueError
        問いか評価の形が違う場合
    """
    # 形の確認
    if not has_question_shape(question):
        raise ValueError(
            "問いには、文 (text) と問い方 (kind) が必要です。線と気にしない差の"
            "範囲を書くときは、数にしてください。"
        )
    if not has_evaluation_shape(evaluation):
        raise ValueError(
            "評価には、測り方 (method) と主な項目 (metric) が必要です。守る線"
            "には、名前と向きと線の数を書いてください。"
        )

    # 写しを入れた問題の設定
    copied = copy.deepcopy(problem)
    copied[THEME_KEY] = {
        "id": theme_id, "question": copy.deepcopy(question),
        "evaluation": {**copy.deepcopy(evaluation),
                       "version": evaluation_version(evaluation)},
    }

    return copied


def without_theme(problem: dict) -> dict:
    """
    テーマの写しを除いた問題の設定を返す関数

    書き出すプロジェクトのコピーと, リポジトリから取り込む問題に使う.
    古い写しが残ると, 付いていないテーマの評価で測ってしまうため

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)

    Returns
    ----------
    removed: dict
        theme の無い問題の設定
    """
    removed = {key: value for key, value in problem.items()
               if key != THEME_KEY}

    return removed


def theme_of(problem: Any) -> Optional[dict]:
    """
    問題の設定から, テーマの写しを読む関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    theme: Optional[dict]
        id, question, evaluation のコピー. 無いか, 形が違うか, 評価の
        バージョンが中身と合わなければ None (手で書き換えた評価で測った
        結果を, 元の評価の結果と並べないため)
    """
    # 形の確認
    value = problem.get(THEME_KEY) if isinstance(problem, dict) else None
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    if not has_question_shape(value.get("question")):
        return None
    evaluation = value.get("evaluation")
    if not has_evaluation_shape(evaluation):
        return None
    if evaluation.get("version") != evaluation_version(evaluation):
        return None
    theme = copy.deepcopy(value)

    return theme
