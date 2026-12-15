"""
タスク, 指標, 役割, 出力の形の名前の表 (names.py) を確認するテスト

問いの選択肢と判定の文が, この表の名前を使うことを確かめる. 学習の
スクリプトの雛形 (書き出すもの) の文にコピーした名前が, この表と同じ
ことも確かめる
"""

import importlib
import re
import sys

import pytest

import ml_quest
from ml_quest import (
    METRIC_NAMES, METRICS, OUTPUT_NAMES, OUTPUTS, ROLE_NAMES, ROLES,
    TASK_NAMES, TASKS
)
from ml_quest.names import METRIC_NAMES as NAMES_METRICS
from ml_quest.names import OUTPUT_NAMES as NAMES_OUTPUTS
from ml_quest.names import ROLE_NAMES as NAMES_ROLES
from ml_quest.names import TASK_NAMES as NAMES_TASKS
from ml_quest.check import PART_TASKS
from ml_quest.verdict import judge_diffs

# questions は同じ名前の関数がパッケージにあるので, モジュールを引く
import ml_quest.questions  # noqa: F401

QUESTIONS_MODULE = sys.modules["ml_quest.questions"]

# 雛形の文 (モジュール, 定数) と, 文に名前をコピーした指標. 指標ごとに
# 下の METRIC_PATTERNS で名前の言い方を全て拾い, どれも表の名前かを見る
SKELETON_TEXTS = [
    ("skeleton", "REGRESSION_STEP", ("mae", "rmse")),
    ("skeleton", "REGRESSION_METRIC_ROWS", ("mae", "rmse")),
    ("skeleton", "METRIC_COMMON", ("rmse",)),
    ("rank_skeleton", "RANK_HEAD", ("recall_at_k", "ndcg")),
    ("rank_skeleton", "RANK_MAIN", ("recall_at_k", "ndcg")),
    ("search_skeleton", "SEARCH_HEAD", ("recall_at_k", "ndcg_at_k")),
    ("search_skeleton", "SEARCH_MAIN", ("recall_at_k", "ndcg_at_k")),
    ("price_skeleton", "PRICE_HEAD", ("mae", "rmse")),
    ("price_skeleton", "PRICE_MAIN", ("mae",)),
    ("demand_skeleton", "DEMAND_HEAD", ("mae",)),
    ("demand_skeleton", "DEMAND_MAIN", ("mae",)),
    ("anomaly_skeleton", "ANOMALY_HEAD",
     ("average_precision", "precision_at_k")),
    ("anomaly_skeleton", "ANOMALY_MAIN",
     ("average_precision", "precision_at_k")),
    ("group_skeleton", "GROUP_HEAD", ("silhouette", "ari")),
    ("group_skeleton", "GROUP_CLUSTER", ("silhouette", "ari")),
    ("group_skeleton", "GROUP_MAIN", ("silhouette", "ari")),
    ("ready_group_skeleton", "GROUP_CLUSTER", ("silhouette", "ari")),
    ("ready_group_skeleton", "READY_GROUP_HEAD", ("silhouette", "ari")),
    ("ready_group_skeleton", "READY_GROUP_MAIN", ("silhouette",)),
    ("generate_skeleton", "GENERATE_HEAD", ("fid",)),
    ("generate_skeleton", "GENERATE_MAIN", ("fid",)),
    ("generate_skeleton", "GENERATE_FID_EVERY", ("fid",)),
    ("generate_skeleton", "GENERATE_FID_CONFIG", ("fid",)),
    ("uplift_skeleton", "UPLIFT_HEAD", ("qini",)),
    ("uplift_skeleton", "UPLIFT_MAIN", ("qini",)),
    ("uplift_skeleton", "UPLIFT_TIEBREAK", ("qini",)),
    ("items_skeleton", "MASK_PART", ("iou",)),
    ("items_skeleton", "CLOUD_PART", ("chamfer",)),
    ("items_skeleton", "CLOUD_EVERY", ("chamfer",)),
]

# 文の中の指標の名前の言い方 (表の名前と, 表と違う言い方の候補)
METRIC_PATTERNS = {
    "mae": r"(?<![A-Za-z])MAE(?![A-Za-z])",
    "rmse": r"(?<![A-Za-z])RMSE(?![A-Za-z])",
    "recall_at_k": r"(?<![A-Za-z])Recall(?:@\w+)?",
    "ndcg": r"(?<![A-Za-z])NDCG(?:@\w+)?",
    "ndcg_at_k": r"(?<![A-Za-z])NDCG(?:@\w+)?",
    "precision_at_k": (r"(?<![A-Za-z])Precision@\w+"
                       r"|上位 \S+ 件の\s*precision"),
    "qini": r"Qini\s*の?\s*係数",
    "ari": r"調整ランド指数(?: \(ARI\))? ?の平均",
    "iou": r"(?<![A-Za-z])IoU(?![A-Za-z])",
    # loss にある 2 乗の Chamfer は指標ではないので除く
    "chamfer": r"(?<!2 乗の )(?<!2 乗の距離の )Chamfer(?: 距離)?(?! の loss)",
    "average_precision": r"PR-AUC|(?<![A-Za-z_])average precision",
    "silhouette": r"シルエット(?:の)?係数",
    "fid": r"(?<![A-Za-z_])FID(?![A-Za-z_])",
}


def test_package_exports_names():
    """
    パッケージからも同じ表を読める
    """
    assert TASK_NAMES is NAMES_TASKS
    assert METRIC_NAMES is NAMES_METRICS
    assert ROLE_NAMES is NAMES_ROLES
    assert OUTPUT_NAMES is NAMES_OUTPUTS
    assert "TASK_NAMES" in ml_quest.__all__
    assert "METRIC_NAMES" in ml_quest.__all__
    assert "ROLE_NAMES" in ml_quest.__all__
    assert "OUTPUT_NAMES" in ml_quest.__all__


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


def test_role_choices_use_role_names():
    """
    役割の選択肢は, 表の名前で始まり, 表のキーと選択肢の値が同じ
    """
    assert [item["value"] for item in ROLES] == list(ROLE_NAMES)
    for item in ROLES:
        assert item["label"].startswith(f"{ROLE_NAMES[item['value']]} (")


def test_output_choices_use_output_names():
    """
    出力の形の選択肢は, 表の名前か, 表の名前の後ろに括弧で説明を添えた
    文. 表のキーは選択肢の値と, 方策の雛形が書く action
    """
    values = [item["value"] for item in OUTPUTS]
    assert values + ["action"] == list(OUTPUT_NAMES)
    for item in OUTPUTS:
        name = OUTPUT_NAMES[item["value"]]
        assert item["label"] == name or item["label"].startswith(f"{name} (")


# 役割と出力の形の選択肢の全文 (問題の設定の段階の画面に出る文. 表から
# 作る形に変えても, 文が変わらないことを守る)
ROLE_LABELS = {
    "predict": "予測する (正解が 1 つに決まるものを当てる。値、クラス、"
               "領域、3D の形、異常も)",
    "generate": "生成する (正解が 1 つに決まらない中身。文章の下書き、"
                "画像、合成データ)",
    "rank": "ランキング (多くの候補から、要求に合うものを順に並べる。推薦、"
            "検索)",
    "group": "クラスタリング (正解の無いデータを、人が解釈できるグループに"
             "分ける。顧客のグループ分け)",
    "effect": "効果を見積もる (行動したときとしないときの差。誰に行動するか)",
}
OUTPUT_LABELS = {
    "class": "クラス",
    "value": "値",
    "distribution": "分布 (分位点、区間)",
    "region": "位置や領域",
    "shape": "3D の形 (点群、メッシュ)",
    "text": "文",
    "image": "画像",
    "table": "表 (合成のデータ)",
    "ranking": "順位",
    "cluster": "グループ",
    "effect": "行動ごとの差",
}


def test_role_and_output_choice_texts():
    """
    役割と出力の形の選択肢の全文が, 決めた文のまま
    """
    assert {item["value"]: item["label"] for item in ROLES} == ROLE_LABELS
    assert {item["value"]: item["label"] for item in OUTPUTS} == OUTPUT_LABELS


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


def test_skeleton_constants_use_metric_names():
    """
    雛形の書き出しの定数にコピーした指標の名前は, 表の名前と同じ
    """
    skeleton = importlib.import_module("ml_quest.skeleton")
    for metric, item in skeleton.REGRESSION_METRICS.items():
        assert item[3] == METRIC_NAMES[metric]
    # 分類の loss は選択肢と同じく cross-entropy を前に付ける
    for metric, name in skeleton.TRIVIAL_METRIC_NAMES.items():
        assert name.removeprefix("cross-entropy ") == METRIC_NAMES[metric]


def test_skeleton_texts_use_metric_names():
    """
    雛形の文にコピーした指標の名前は, どれも表の名前と同じ (雛形は
    ML-Quest を読めないので, 名前を文にコピーしている)
    """
    for module, constant, metrics in SKELETON_TEXTS:
        text = getattr(
            importlib.import_module(f"ml_quest.{module}"), constant
        )
        for metric in metrics:
            found = re.findall(METRIC_PATTERNS[metric], text)
            assert found, (module, constant, metric)
            assert set(found) == {METRIC_NAMES[metric]}, (
                module, constant, metric, set(found)
            )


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


def test_eda_task_names_match():
    """
    目的変数を先へずらす手順 (lead) を使えないタスクの名前 (ML-EDA の
    NO_LEAD_TASK_NAMES) が, 表の名前と同じことを確かめる. ML-EDA は
    ML-Quest に依存しないので名前のコピーを持つ. ML-EDA が無ければ飛ばす
    """
    pipeline = pytest.importorskip("ml_eda.pipeline")
    for task, name in pipeline.NO_LEAD_TASK_NAMES.items():
        assert TASK_NAMES[task] == name
