"""
タスクと指標の名前の表 (names.py) を確認するテスト

問いの選択肢と判定の文がこの表の名前を使うこと, 書き出す学習の
スクリプトの雛形の文に書いた名前がこの表と同じことを確かめる
"""

import inspect
import sys

import ml_quest
from ml_quest import METRIC_NAMES, METRICS, TASK_NAMES, TASKS
from ml_quest.names import METRIC_NAMES as NAMES_METRICS
from ml_quest.names import TASK_NAMES as NAMES_TASKS
from ml_quest.check import PART_TASKS
from ml_quest.verdict import judge_diffs

# questions は同じ名前の関数がパッケージにあるので, モジュールを引く
import ml_quest.questions  # noqa: F401
import ml_quest.anomaly_skeleton  # noqa: F401
import ml_quest.items_skeleton  # noqa: F401
import ml_quest.search_skeleton  # noqa: F401

QUESTIONS_MODULE = sys.modules["ml_quest.questions"]


def test_package_exports_names():
    """
    パッケージからも同じ表を読める
    """
    assert TASK_NAMES is NAMES_TASKS
    assert METRIC_NAMES is NAMES_METRICS
    assert "TASK_NAMES" in ml_quest.__all__
    assert "METRIC_NAMES" in ml_quest.__all__


def test_uplift_task_name():
    """
    uplift のタスクは「効果を見積もる (uplift)」と呼ぶ
    """
    assert TASK_NAMES["uplift"] == "効果を見積もる (uplift)"


def test_task_choices_use_task_names():
    """
    タスクの選択肢は, 表の名前で始まる
    """
    for item in TASKS:
        assert item["label"].startswith(f"{TASK_NAMES[item['value']]} (")


def test_metric_choices_use_metric_names():
    """
    最良を選ぶ指標の選択肢は, 表の名前で始まる (分類の loss は
    cross-entropy を前に付ける. その他は名前を書いてもらう)
    """
    for item in METRICS:
        if item["value"] == "other":
            continue
        label = item["label"].removeprefix("cross-entropy ")
        assert label.startswith(f"{METRIC_NAMES[item['value']]} (")


def test_metric_titles_use_metric_names():
    """
    問いの題で名指す指標の名前は, 表の名前と同じ
    """
    for metric, title in QUESTIONS_MODULE.METRIC_TITLES.items():
        assert title == METRIC_NAMES[metric]


def test_skeleton_texts_use_metric_names():
    """
    書き出す雛形の文に書いた指標の名前は, 表の名前と同じ (雛形は
    ML-Quest を読めないので, 名前を文に写している)
    """
    texts = {
        "anomaly_skeleton": ("average_precision",),
        "search_skeleton": ("recall_at_k", "ndcg"),
        "items_skeleton": ("chamfer", "iou"),
    }
    for module, metrics in texts.items():
        source = inspect.getsource(sys.modules[f"ml_quest.{module}"])
        for metric in metrics:
            assert METRIC_NAMES[metric] in source


def test_diff_verdict_uses_metric_names():
    """
    比べる相手との差の判定の文は, 指標を表の名前で呼ぶ (表に無い指標は
    列の名前のまま)
    """
    row = {"mae": 1.0, "mae_baseline": 2.0, "mae_diff": -1.0,
           "custom": 3.0, "custom_diff": 1.0}
    verdict = judge_diffs(
        row, [("mae", "lower"), ("custom", "higher")], "test", "テスト用",
        None
    )
    assert "テスト用で数えた MAE は 1 で" in verdict.text
    assert "テスト用で数えた custom は 3 で" in verdict.text


def test_part_task_check_ignores_other_tasks():
    """
    問題の設定の task に書けるのは列の予測のタスクだけ (表に名前のある
    他のタスクは知らないタスクとして確かめる)
    """
    assert set(PART_TASKS) == {"classification", "regression", "forecasting"}
    assert set(PART_TASKS) < set(TASK_NAMES)
