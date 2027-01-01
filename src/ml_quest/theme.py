"""
テーマの問いと評価の, 問題の設定への写し (theme)

テーマは, 1 つの目標に向かう問いと結論をつなぐ単位で, ML-Studio が持つ.
段階のアプリはテーマを知らず, 問題の設定だけを読む. そこで ML-Studio が,
問題の付いている問いと, 問いが選んだ評価を, 問題の設定の theme に写す.
使う人に聞く答えではないので, 答えのバージョンには入れない
"""

import copy
import math
from typing import Any, Optional

from ml_quest.names import METRIC_ALIASES
from ml_quest.parts import THEME_KEY
from ml_quest.problem import content_version
from ml_quest.questions import METRIC_EXTRA_RANGES, METRICS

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

# 指標の種類 (1 件ごとの数のまとめ方と, 幅の出し方が決まる. rate: 0 から 1
# の割合, ratio: 分子の和 ÷ 分母の和, root: その平方根). 名前から決めると,
# 知らない名前の割合を取り違えるので, 評価に書いて残す
METRIC_FORMS = ("rate", "ratio", "root")

# 平均の平方根にする指標 (1 件ごとの数は 2 乗の誤差)
ROOT_METRICS = ("rmse",)

# 0 から 1 の割合の指標 (指標の表の範囲から)
RATE_METRICS = tuple(dict.fromkeys(
    [row["value"] for row in METRICS
     if row.get("range") == {"low": 0, "high": 1}]
    + [name for name, bounds in METRIC_EXTRA_RANGES.items()
       if bounds == {"low": 0, "high": 1}]
    # 評価のしきい値で使う割合 (問題の設定の指標の選択肢には無い)
    + ["precision", "recall"]
))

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


def metric_form(name: str) -> str:
    """
    指標の名前から, 種類の既定を返す関数

    Parameters
    ----------
    name: str
        指標の名前

    Returns
    ----------
    form: str
        METRIC_FORMS のどれか. 知らない名前は ratio
    """
    known = METRIC_ALIASES.get(name, name)
    form = "ratio"
    if known in ROOT_METRICS:
        form = "root"
    elif known in RATE_METRICS:
        form = "rate"

    return form


def without_blanks(content: dict) -> dict:
    """
    値の無い項目 (None, 空の文字, 空の辞書か並び) を除く関数

    Parameters
    ----------
    content: dict
        項目 (元は変えない. 値の中は見ない. 読み方の設定では None にも
        意味があるため)

    Returns
    ----------
    kept: dict
        値のある項目
    """
    kept = {key: value for key, value in content.items()
            if value is not None and value not in ("", {}, [])}

    return kept


def normalized_evaluation(evaluation: dict) -> dict:
    """
    評価の書き方の違いをそろえる関数

    省いた種類を入れ, しきい値を名前の順に並べ, 空の項目を除く. 同じ評価が,
    書き方の違いだけで別の評価にならないようにするため

    Parameters
    ----------
    evaluation: dict
        評価 (元は変えない)

    Returns
    ----------
    normalized: dict
        そろえた評価 (version は除く)
    """
    # 空の項目を除く (データの中が全て空なら, データも除く)
    normalized = copy.deepcopy(evaluation)
    normalized.pop("version", None)
    if isinstance(normalized.get("data"), dict):
        normalized["data"] = without_blanks(normalized["data"])
    normalized = without_blanks(normalized)
    normalized["metric"] = without_blanks(normalized["metric"])
    guards = [without_blanks(guard)
              for guard in normalized.get("guards") or []]

    # 主な項目としきい値に種類を入れる
    for entry in [normalized["metric"], *guards]:
        entry["form"] = entry.get("form") or metric_form(entry["name"])

    # しきい値の順
    normalized["guards"] = sorted(guards, key=lambda guard: (
        guard["name"], guard["better"], guard["line"]
    ))

    return normalized


def evaluation_version(evaluation: dict) -> str:
    """
    評価のバージョン (中身の sha256) を返す関数

    測る項目, しきい値, 測り方, 測る条件, データの場所と読み方のどれかを変える
    と替わる. 名前を直しても替わらない. 同じ場所のデータの中身が変わった
    ことは, 測った結果の data_version で見分ける (measurement.measured)

    Parameters
    ----------
    evaluation: dict
        評価 (元は変えない)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)
    """
    # 名前と識別子を除いた中身
    content = {key: value
               for key, value in normalized_evaluation(evaluation).items()
               if key not in EVALUATION_UNVERSIONED}
    version = content_version(content)

    return version


def has_metric_shape(value: Any) -> bool:
    """
    評価の項目 (主な項目かしきい値) の形かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    fits: bool
        name が空でない文字で, better が lower か higher かで, form は
        無いか METRIC_FORMS のどれか
    """
    fits = (
        isinstance(value, dict) and isinstance(value.get("name"), str)
        and bool(value["name"].strip()) and value.get("better") in BETTERS
        and value.get("form") in (None, *METRIC_FORMS)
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
        測り方が決まったどれかで, 主な項目があり, しきい値が全て項目の
        形で line を持つか
    """
    # 測り方と主な項目
    if not isinstance(value, dict):
        return False
    if value.get("method") not in tuple(MEASURE_METHOD_NAMES):
        return False
    if not has_metric_shape(value.get("metric")):
        return False

    # しきい値 (無くてよい)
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
    if value.get("kind") not in tuple(QUESTION_KIND_NAMES):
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
        問いが選んだ評価 (id, name, method, metric, guards, data). data は
        問題の設定の data と同じ形 (source, loader, options). 書き方を
        そろえ, バージョンを求めて入れる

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
            "評価には、測り方 (method) と主な項目 (metric) が必要です。しきい値"
            "には、名前と向きと数を書いてください。"
        )

    # 写しを入れた問題の設定
    copied = copy.deepcopy(problem)
    copied[THEME_KEY] = {
        "id": theme_id, "question": copy.deepcopy(question),
        "evaluation": {**normalized_evaluation(evaluation),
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
