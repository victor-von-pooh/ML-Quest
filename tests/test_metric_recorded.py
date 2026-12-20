"""
雛形の型ごとに, 最良を選ぶ指標と代わりの指標を雛形が記録するかを確認する
テスト

指標の表 (METRICS) に行を足したときに, 次の 2 つを見つけるためのテスト

- 選べるのに雛形が記録しない指標
- 指標の名前で分かれる所 (REPORTED_BASELINE, METRIC_TITLES, 代わりの
  指標) の食い違い
"""

import re
from pathlib import Path
from typing import Callable

import pytest

from ml_quest import (
    METRIC_NAMES, METRICS, SKELETON_TYPES, answer, example_problem,
    get_value, project_error, questions, skeleton_type
)
from ml_quest.check import stand_in_metric
from ml_quest.handoff import training_of
from ml_quest.policy_skeleton import MONITOR_NAMES
from ml_quest.problem import choice_fits
from ml_quest.questions import METRIC_TITLES, REPORTED_BASELINE, TRAINED
from ml_quest.skeleton import make_project
from test_anomaly_skeleton import anomaly_problem
from test_contract import problem_of
from test_other_metric import CASES, with_other

# 役割の場所
PART = "ml.parts.0"

# 学習する雛形の型ごとの, 検証で記録する名前 (valid/<名前>. RMSE は
# 二乗誤差の mse で監視する)
RECORDED = {
    "column": {"loss", "accuracy", "mae", "mse"},
    "items": {"loss", "iou", "chamfer"},
    "anomaly": {"loss", "average_precision", "precision_at_k"},
    "demand": {"loss", "mae", "pinball_loss"},
    "generate": {"loss", "fid"},
    "table": {"loss", "column_distance"},
    "rank": {"loss", "recall_at_k", "ndcg"},
    "group": {"loss", "silhouette"},
    "uplift": {"loss", "qini"},
    "price": {"loss", "mae"},
    "policy": {"loss", "reward"},
}

# 学習しない雛形の型 (最良を選ぶ指標を問わない)
UNTRAINED = ("search", "group_ready", "ready")

# 型ごとの問題と代わりの指標 (その他の指標のテストの組と, 画像を読む
# 列の予測)
TYPE_CASES: list[tuple[str, Callable[[], dict], str]] = [
    *CASES,
    ("image", lambda: example_problem("図形の写真の仕分け (自前の学習)"),
     "accuracy"),
]

# 選択肢に出るのに書き出せない組 (方策の問題は効果の向きを答えないので,
# Qini 係数の行が外れず選択肢に出る). 指標の表を直す PR で外す
UNEXPORTABLE = {("policy", "qini")}

# 選択肢に出るのに, 書き出せる雛形が無い指標の行 (指標, 役割, 正解の
# 種類) と理由. 確かめる組が無いので, ここに無い行が漏れたら落とす
NO_SKELETON = {
    ("cer", "predict", "text"): "予測で正解の種類が文の雛形が無い",
    ("loss", "predict", "text"): "予測で正解の種類が文の雛形が無い",
    ("chamfer", "generate", "point_cloud"):
        "生成で正解の種類が点群の雛形が無い",
}

# 学習のスクリプトで検証の値を記録する辞書と, その鍵を取る正規表現
# (雛形の記録の書き方を変えたら, 正規表現も直す)
RECORD_DICT = re.compile(r"\b(?:outputs|metrics) = \{(.*?)\}", re.S)
RECORD_KEY = re.compile(r'"(\w+)":')
RECORD_ITEM = re.compile(r'\boutputs\["(\w+)"\] =')


def fitting_metrics(problem: dict) -> list[str]:
    """
    今の答えに合う最良を選ぶ指標の値を, その他を除いて並べる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    metrics: list[str]
        指標の値 (METRICS の順. 同じ値は 1 つ)
    """
    # 問いの選択肢と同じ絞り方
    metrics = list(dict.fromkeys(
        item["value"] for item in METRICS
        if item["value"] != "other" and choice_fits(problem, item)
    ))

    return metrics


def metric_pairs() -> list:
    """
    型ごとの問題と, その問題で選べる指標の組を並べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    pairs: list
        pytest.param (型の名前, 問題を作る関数, 指標). 書き出せない組は
        xfail
    """
    # 書き出せない組は直したら気付けるように strict
    pairs = []
    for label, make, _ in TYPE_CASES:
        for metric in fitting_metrics(make()):
            marks = ([pytest.mark.xfail(
                reason="選択肢に出るが書き出せない", strict=True,
                raises=AssertionError
            )] if (label, metric) in UNEXPORTABLE else [])
            pairs.append(pytest.param(label, make, metric, marks=marks,
                                      id=f"{label}-{metric}"))

    return pairs


def script_names(problem: dict, project: Path) -> set[str]:
    """
    書き出した学習のスクリプトが検証で記録する名前を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        書き出すプロジェクト

    Returns
    ----------
    names: set[str]
        学習の 1 歩の出力 (outputs) と検証の指標 (metrics) の辞書の鍵
    """
    # 辞書の中の鍵と, 後から足す鍵
    make_project(problem, project, accept_errors=True)
    text = (project / "train.py").read_text("utf-8")
    names = set(RECORD_ITEM.findall(text))
    for body in RECORD_DICT.findall(text):
        names |= set(RECORD_KEY.findall(body))

    return names


def assert_recorded(problem: dict, project: Path) -> str:
    """
    受け渡しの監視の名前が, 型ごとの記録する名前の表 (RECORDED) にあり,
    書き出したスクリプトでも記録されることを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き出せるもの)
    project: Path
        書き出すプロジェクト

    Returns
    ----------
    name: str
        監視する名前 (valid/ を除いたもの)
    """
    # 方策は ML-Found の方策の学習が記録するので, 雛形の監視の名前の
    # 表と照合する
    kind = skeleton_type(problem)
    monitor = training_of(problem)["monitor"]
    assert monitor.startswith("valid/")
    name = monitor[len("valid/"):]
    assert name in RECORDED[kind], (kind, name)
    if kind == "policy":
        assert monitor in MONITOR_NAMES
    else:
        assert name in script_names(problem, project), (kind, name)

    return name


@pytest.mark.parametrize("label, make, metric", metric_pairs())
def test_metric_recorded(
    tmp_path: Path, label: str, make: Callable[[], dict], metric: str
) -> None:
    """
    型ごとに, 選べる指標のそれぞれで書き出し, 雛形が記録することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    label: str
        型の名前 (テストの名前)
    make: Callable[[], dict]
        書き出せる問題の設定を作る関数
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    None
    """
    # 書き出せて, 受け渡しはその指標で監視する
    problem = answer(make(), f"{PART}.evaluation.metric", metric)
    assert project_error(problem) is None, label
    assert training_of(problem)["metric"] == metric
    name = assert_recorded(problem, tmp_path / "project")
    assert name == ("mse" if metric == "rmse" else metric)


@pytest.mark.parametrize("label, make, stand_in", TYPE_CASES,
                         ids=[case[0] for case in TYPE_CASES])
def test_stand_in_recorded(
    tmp_path: Path, label: str, make: Callable[[], dict], stand_in: str
) -> None:
    """
    型ごとに, その他の指標の代わりの指標が, 同じ問題で選べる指標であり,
    雛形が記録することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    label: str
        型の名前 (テストの名前)
    make: Callable[[], dict]
        書き出せる問題の設定を作る関数
    stand_in: str
        代わりの指標

    Returns
    ----------
    None
    """
    # 代わりの指標は今の値で, 同じ問題で選べる指標の 1 つ
    problem = with_other(make())
    assert stand_in_metric(problem) == stand_in
    assert stand_in in fitting_metrics(make()), label
    assert training_of(problem)["metric"] == stand_in
    assert assert_recorded(problem, tmp_path / "project") == stand_in


def test_metric_types_covered() -> None:
    """
    全ての雛形の型を確かめていることと, 学習しない型では指標を問わない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 学習する型は問題の組から全て見つかり, 学習しない型と合わせると
    # 型の一覧に一致する
    found = {skeleton_type(make()) for _, make, _ in TYPE_CASES}
    assert found == set(RECORDED)
    assert set(RECORDED) | set(UNTRAINED) == set(SKELETON_TYPES)

    # 既製のモデルの型と, 異常の検知の距離に基づく度合いは指標を問わず,
    # 受け渡しに指標が無い
    untrained = [problem_of(kind) for kind in UNTRAINED]
    untrained.append(anomaly_problem(score="distance"))
    for problem in untrained:
        asked = next(item for item in questions(problem)
                     if item["id"] == f"{PART}.evaluation.metric")
        assert not asked["applies"]
        assert training_of(problem) == {"metric": None, "monitor": None,
                                        "mode": None, "other": None}


def test_reported_metrics_fixed() -> None:
    """
    今のやり方の結果を並べる指標 (REPORTED_BASELINE) と, 問いの題に
    出す指標の名前 (METRIC_TITLES) の今の値を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 今のやり方の結果を並べるのは 5 つの指標. 対象は, 入力の種類が
    # 決まる列の予測と, 画像の領域, 点群
    reported = ["accuracy", "mae", "rmse", "iou", "chamfer"]
    assert REPORTED_BASELINE == [
        *TRAINED, {"id": f"{PART}.role", "equals": "predict"},
        {"id": f"{PART}.evaluation.metric", "in": reported},
        {"any": [{"content": True},
                 {"id": f"{PART}.target.kind",
                  "in": ["mask", "point_cloud"]}]},
    ]

    # 題に出す名前は同じ 5 つの指標で, 指標の名前の表 (METRIC_NAMES)
    # と一致する
    assert METRIC_TITLES == {"accuracy": "accuracy", "mae": "MAE",
                             "rmse": "RMSE", "iou": "IoU",
                             "chamfer": "Chamfer 距離"}
    assert all(METRIC_TITLES[metric] == METRIC_NAMES[metric]
               for metric in reported)

    # 5 つの指標は, 今のやり方と比べる型 (列の予測とファイルの組) で
    # 選べる
    selectable = {metric for label, make, _ in TYPE_CASES
                  if skeleton_type(make()) in ("column", "items")
                  for metric in fitting_metrics(make())}
    assert set(reported) <= selectable


def test_metric_rows_covered() -> None:
    """
    選択肢に出る指標の行が, 確かめる組か, 雛形が無い行の一覧
    (NO_SKELETON) のどちらかに入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 確かめる組の指標, 役割, 正解の種類
    covered = set()
    for _, make, _ in TYPE_CASES:
        problem = make()
        role = get_value(problem, f"{PART}.role")
        kind = get_value(problem, f"{PART}.target.kind")
        covered |= {(metric, role, kind)
                    for metric in fitting_metrics(problem)}

    # 指標の行が合う役割と正解の種類ごとに, 組と一覧のどちらか一方に
    # だけある. 正解の種類で絞らない行は役割だけで見る. 一覧の行は全て
    # 今の指標の表にある
    rows = set()
    for item in METRICS:
        for fit in item["fits"] if item["value"] != "other" else []:
            rows |= {(item["value"], fit["role"], kind)
                     for kind in fit.get("kinds", [None])}
    for metric, role, kind in rows:
        found = any(found_metric == metric and found_role == role
                    and kind in (None, found_kind)
                    for found_metric, found_role, found_kind in covered)
        assert found != ((metric, role, kind) in NO_SKELETON), (
            metric, role, kind
        )
    assert set(NO_SKELETON) <= rows
