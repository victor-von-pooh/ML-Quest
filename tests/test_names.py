"""
タスク, 指標, 役割, 出力の形の名前の表 (names.py) を確認するテスト

問いの選択肢と判定の文が, この表の名前を使うことを確かめる. 学習の
スクリプトの雛形 (書き出すもの) の文にコピーした名前が, この表と同じ
ことも確かめる
"""

import ast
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
from ml_quest.names import RETIRED_METHODS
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
    文. 表のキーは選択肢の値と同じ並び (action は観測から動作を決める
    役割の形で, 方策の雛形が書く値でもある)
    """
    values = [item["value"] for item in OUTPUTS]
    assert values == list(OUTPUT_NAMES)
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
    "act": "観測から動作を決める (画像、指示の文、センサーの値から次の動作"
           "を決める方策。模倣学習、強化学習。例: アームのピックアンド"
           "プレイス)",
    "compose": "式で組み立てる (合う雛形が無くても、使うものと式を書けば"
               "学習のコードを書き出せる。物理の方程式、最適な動かし方や"
               "配置、回る順番、割り当て、測った値に合う式の発見、複素数"
               "の計算、2 つのモデルの組み合わせなど)",
    "own": "合う雛形は無い (学習のコードは書き出さず、書いた形をそのまま"
           "残す)",
}
OUTPUT_LABELS = {
    "class": "クラス",
    "value": "値",
    "distribution": "分布 (分位点、区間)",
    "region": "領域 (画素ごとか点ごとのクラス)",
    "boxes": "バウンディングボックス (物体検出)",
    "position": "座標 (キーポイント、つかむ位置や置く位置)",
    "shape": "3D の形 (点群、メッシュ)",
    "text": "文",
    "segments": "時間の区間 (いつからいつまで何が起きたか)",
    "structured": "構造化された生成物 (IFC、コード、JSON)",
    "image": "画像",
    "table": "表 (合成のデータ)",
    "ranking": "順位",
    "cluster": "グループ",
    "effect": "行動ごとの差",
    "action": "行動 (次の動作か、先の数ステップ分の動作の列)",
    "audio": "音声 (雑音を除いた音声)",
    "array": "数値の配列 (位置ごとの値。温度や流れの場、密度の分布)",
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


def test_package_exports_new_names():
    """
    作り方, 効果の見積もり, 群の安定性, 意思決定の欄, 評価の名前の表を
    パッケージから読める
    """
    for name in ("METHOD_NAMES", "UPLIFT_OUTCOME_NAMES", "EFFECT_UNIT_NAMES",
                 "UPLIFT_LEARNER_NAMES", "GROUP_STABILITY_NAMES",
                 "DECISION_FIELD_NAMES", "DECISION_TYPE_FIELD_NAMES",
                 "DECISION_OPTION_NAMES", "EVALUATION_TITLES",
                 "EVALUATION_COLUMN_NAMES", "DECISION_TYPE_NAMES"):
        assert name in ml_quest.__all__
        assert isinstance(getattr(ml_quest, name), dict)


def test_choices_use_new_names():
    """
    作り方, 結果の種類, 効果の決め方, 群の安定性の選択肢は, 名前の表の
    名前を使う (作り方, 結果の種類, 群の安定性は名前で始め, 効果の決め方
    は括弧に名前を入れる)
    """
    starts = [
        (QUESTIONS_MODULE.METHODS, ml_quest.METHOD_NAMES),
        (QUESTIONS_MODULE.UPLIFT_OUTCOMES, ml_quest.UPLIFT_OUTCOME_NAMES),
        (QUESTIONS_MODULE.GROUP_STABILITIES, ml_quest.GROUP_STABILITY_NAMES),
    ]
    for choices, names in starts:
        # 作り方の名前の表は, 選べない作り方の名前も持つ
        values = [value for value in names
                  if names is not ml_quest.METHOD_NAMES
                  or value not in RETIRED_METHODS]
        assert [item["value"] for item in choices] == values
        for item in choices:
            name = names[item["value"]]
            assert item["label"] == name or item["label"].startswith(
                f"{name} ("
            )
    learners = QUESTIONS_MODULE.UPLIFT_LEARNERS
    assert [item["value"] for item in learners] == list(
        ml_quest.UPLIFT_LEARNER_NAMES
    )
    for item in learners:
        name = ml_quest.UPLIFT_LEARNER_NAMES[item["value"]]
        assert item["label"].endswith(f"({name})")
    for item in QUESTIONS_MODULE.UPLIFT_OUTCOMES:
        assert ml_quest.EFFECT_UNIT_NAMES[item["value"]] in item["label"]


def test_decision_fields_use_names():
    """
    意思決定の欄の題は, 欄の名前 (型で変わる欄は型の名前) で始める
    """
    from ml_quest.questions import DECISION_TYPES

    for kind in DECISION_TYPES:
        typed = ml_quest.DECISION_TYPE_FIELD_NAMES.get(kind["value"], {})
        for field in kind["fields"]:
            name = typed.get(
                field["key"], ml_quest.DECISION_FIELD_NAMES[field["key"]]
            )
            assert field["label"] == name or field["label"].startswith(
                f"{name} ("
            ), field


def test_decision_types_use_names():
    """
    意思決定の型の選択肢は, 型の名前で始め, 名前の表と同じ型を並べる.
    ML-Inference の検索の推論パッケージの判断 (search) は名前だけを持ち,
    選択肢には無い
    """
    from ml_quest.questions import DECISION_TYPES

    assert [kind["value"] for kind in DECISION_TYPES] == [
        kind for kind in ml_quest.DECISION_TYPE_NAMES if kind != "search"
    ]
    assert "search" in ml_quest.DECISION_TYPE_NAMES
    for kind in DECISION_TYPES:
        name = ml_quest.DECISION_TYPE_NAMES[kind["value"]]
        assert kind["label"].startswith(f"{name} ("), kind["label"]


def test_anomaly_capacity_help_uses_name():
    """
    異常の検知の件数の上限の問いの題と説明, Precision@K の選択肢は, 振り
    分けの意思決定の capacity の欄の名前で呼ぶ (推論パッケージにはその欄
    として渡るため)
    """
    name = ml_quest.DECISION_FIELD_NAMES["capacity"]
    question = next(
        item for item in QUESTIONS_MODULE.QUESTIONS
        if item["id"].endswith("anomaly.capacity")
    )
    assert question["title"] == (
        f"{name} (人が 1 回に確認する件数) はいくつですか (ガードレール指標)"
    )
    assert question["help"].startswith(f"{name}は、1 以上の整数で")
    metric = next(item for item in QUESTIONS_MODULE.METRICS
                  if item["value"] == "precision_at_k")
    assert metric["label"] == f"Precision@K (K は{name}。大きいほど良い)"
    # 古い呼び方は問いの文に残さない
    for item in QUESTIONS_MODULE.QUESTIONS:
        for text in (item.get("title", ""), item.get("help", "")):
            assert "確かめる件数の上限" not in text
            assert "確かめられる件数の上限" not in text


def test_decision_field_name():
    """
    要約の文の欄の名前は, 型の名前, 効果の渡し方の名前, 欄の名前の順に
    引く
    """
    name = ml_quest.decision_field_name
    assert name({"type": "treat"}, "budget") == "配る数の上限"
    assert name({"type": "select"}, "budget") == "行動する件数の上限"
    assert name({"type": "select"}, "effect") == "防げる割合"
    assert name({"type": "select", "effect_kind": "uplift"},
                "effect") == "確率の差"
    assert name({"type": "triage"}, "miss_cost") == "当たりを見逃す損"
    assert name({"type": "select"}, "other") == "other"


def test_level_names():
    """
    判定の短い名前とバッジの名前は全ての判定にあり, 列ごとの判定の語は
    短い名前と同じ表
    """
    from typing import get_args

    from ml_quest.verdict import (
        COLUMN_LABELS, LEVEL_BADGES, LEVEL_NAMES, VerdictLevel
    )

    assert set(LEVEL_NAMES) == set(get_args(VerdictLevel))
    # バッジの名前はパッケージからも読める (他の段階が写さずに読むため)
    assert "LEVEL_BADGES" in ml_quest.__all__
    assert ml_quest.LEVEL_BADGES is LEVEL_BADGES
    assert set(LEVEL_BADGES) == set(get_args(VerdictLevel))
    assert COLUMN_LABELS is LEVEL_NAMES
    assert LEVEL_NAMES["unclear"] == "差がはっきりしない"


def test_evaluation_kind():
    """
    評価の名前から種類を引ける (分割の付く評価は分割を除く)
    """
    from ml_quest import (
        EVALUATION_COLUMN_NAMES, EVALUATION_TITLES, evaluation_kind
    )

    assert evaluation_kind("group_summary") == "group_summary"
    assert evaluation_kind("current_untested") == "current_untested"
    assert evaluation_kind("anomaly_top_test") == "anomaly_top"
    assert evaluation_kind("anomaly_valid") == "anomaly"
    assert evaluation_kind("demand_levels_test") == "demand_levels"
    assert evaluation_kind("trivial_valid") == "trivial"
    assert evaluation_kind("decision_test") == "decision"
    assert evaluation_kind("baseline_valid") == "baseline"
    assert evaluation_kind("ranking_test") == "ranking"
    assert evaluation_kind("search_valid") == "search"
    assert evaluation_kind("text_examples_test") == "text_examples"
    assert evaluation_kind("segment_errors_valid") == "segment_errors"
    assert evaluation_kind("column_distance_test") == "column_distance"
    # ファイルの組と画像の生成のテスト用の評価は, 分割の付かない名前のまま
    assert evaluation_kind("test_iou") == "test_iou"
    assert evaluation_kind("test_chamfer") == "test_chamfer"
    assert evaluation_kind("test_loss") == "test_loss"
    assert evaluation_kind("trivial") is None
    assert evaluation_kind("other_test") is None
    for kind in EVALUATION_TITLES:
        assert kind in EVALUATION_COLUMN_NAMES


def test_target_error_unit():
    """
    列ごとのずれの表の値の単位は, 目印の列から読む. 列の無い表は, データ
    セットを書き出したときの単位. 作り直した値の列が 1 つでもあれば, 表の
    全体を元の単位とは言わない
    """
    from ml_quest import (
        EXPORTED_UNIT, ORIGINAL_UNIT, REBUILT_UNIT, target_error_unit
    )

    row = {"column": "amount", "mae": 1.0, "trivial_mae": 2.0, "rows": 3}
    marked = {**row, "value_unit": ORIGINAL_UNIT}
    assert target_error_unit([marked]) == ORIGINAL_UNIT
    assert target_error_unit([row]) == EXPORTED_UNIT != ORIGINAL_UNIT
    assert target_error_unit([]) == EXPORTED_UNIT
    rebuilt = {**row, "column": "count", "value_unit": REBUILT_UNIT}
    assert target_error_unit([marked, rebuilt]) == REBUILT_UNIT
    assert len({ORIGINAL_UNIT, REBUILT_UNIT, EXPORTED_UNIT}) == 3


def test_compared_column_names():
    """
    比べる相手との差の表の列は, 指標の名前に比べる相手の値か差を添えた名前
    """
    from ml_quest import EVALUATION_COLUMN_NAMES, METRIC_NAMES

    ranking = EVALUATION_COLUMN_NAMES["ranking"]
    assert ranking["ndcg"] == METRIC_NAMES["ndcg"]
    assert ranking["ndcg_baseline"] == f"{METRIC_NAMES['ndcg']} (比べる相手の値)"
    assert ranking["ndcg_diff"] == f"{METRIC_NAMES['ndcg']} (比べる相手との差)"
    # 括弧で終わる名前の指標は, 添える列で短い名前を使い括弧を続けない
    assert ranking["presentation_auc"] == METRIC_NAMES["presentation_auc"]
    assert ranking["presentation_auc_diff"] == "AUC (比べる相手との差)"
    assert ranking["presentation_auc_baseline"] == "AUC (比べる相手の値)"
    assert all(") (" not in name
               for names in EVALUATION_COLUMN_NAMES.values()
               for name in names.values())
    # 今のやり方との比べは, 問題の設定で選べる全ての指標の列に名前がある
    baseline = EVALUATION_COLUMN_NAMES["baseline"]
    for metric in METRIC_NAMES:
        for column in (metric, f"{metric}_baseline", f"{metric}_diff"):
            assert column in baseline


def test_inference_split_names_match():
    """
    ML-Quest の判定と雛形の生成側が持つ分割の名前は, ML-Inference の
    SPLIT_NAMES と同じ (ML-Quest は ML-Inference に依存できないので,
    両方を入れた環境で確かめる)
    """
    inference = pytest.importorskip("ml_inference")
    from ml_quest import skeleton, verdict

    splits = inference.SPLIT_NAMES
    for split, title in verdict.SPLIT_LABELS.items():
        assert splits[split] == title
    for split, title in verdict.DIFF_SPLITS:
        if split != "all":
            assert splits[split] == title
    # 雛形の頭 (書き出す学習のスクリプト) の判定の表の分割の名前
    found = re.search(r"^TRIVIAL_SPLITS = (\{.*\})$", skeleton.HEAD, re.M)
    assert found is not None
    for split, title in ast.literal_eval(found.group(1)).items():
        assert splits[split] == title


def test_inference_stability_names_match():
    """
    ML-Inference の群の安定性の名前は GROUP_STABILITY_NAMES と同じ
    """
    grouping = pytest.importorskip("ml_inference.grouping")
    assert grouping.STABILITY_NAMES == ml_quest.GROUP_STABILITY_NAMES


def test_eda_split_names_match():
    """
    分割のしかたの名前は ML-EDA の SPLIT_METHOD_NAMES と同じで, 選択肢の
    名前はその名前で始まる (ML-Quest の中心は ML-EDA に依存しないので,
    ML-EDA を入れた環境で確かめる)
    """
    from ml_quest.questions import SPLIT_NAMES, SPLITS

    for item in SPLITS:
        assert item["label"].startswith(SPLIT_NAMES[item["value"]])
    names = pytest.importorskip("ml_eda.names")
    assert SPLIT_NAMES == names.SPLIT_METHOD_NAMES


def test_inference_fallback_names_match():
    """
    方策が守りを外れたときの動きの名前は ML-Inference の FALLBACK_NAMES と
    同じで, 選択肢の名前はその名前で始まる
    """
    from ml_quest.questions import FALLBACK_NAMES, FALLBACKS

    for item in FALLBACKS:
        assert item["label"].startswith(FALLBACK_NAMES[item["value"]])
    inference = pytest.importorskip("ml_inference")
    assert FALLBACK_NAMES == inference.FALLBACK_NAMES


def test_modelcontrol_width_names_match():
    """
    モデルの入力の大きさの名前は ML-ModelControl の ARG_NAMES と同じ
    (ML-Quest は ML-ModelControl に依存できないので, 両方を入れた環境で
    確かめる)
    """
    from ml_quest.contract import WIDTH_LABELS

    # 語彙の数は既製の重みで決まり, 同梱の例の書き換える引数に無い
    templates = pytest.importorskip("ml_modelcontrol.templates")
    for key, label in WIDTH_LABELS.items():
        if key == "vocabulary":
            assert key not in templates.ARG_NAMES
            continue
        assert templates.ARG_NAMES[key] == label


def test_demand_per_item_uses_levels_name():
    """
    需要の型で 1 件の出力の大きさ (BUNDLE_FORMS) は,
    WIDTH_LABELS["levels"] と同じ (推論パッケージは学ぶ水準ごとに 1 つ値を
    返す). これは ML-ModelControl の ARG_NAMES["levels"] の写しでもあるので,
    両方を入れた環境ではそちらとも比べる
    """
    from ml_quest.contract import WIDTH_LABELS
    from ml_quest.frames import BUNDLE_FORMS

    per_item = BUNDLE_FORMS["demand"][1]
    assert per_item == WIDTH_LABELS["levels"]
    templates = pytest.importorskip("ml_modelcontrol.templates")
    assert per_item == templates.ARG_NAMES["levels"]


def test_eda_row_name_match():
    """
    表を生成する型で 1 件の出力の大きさ (BUNDLE_FORMS) は, ML-EDA の
    ENTRY_KIND_NAMES["row"] と同じ (生成した 1 件は表の 1 行. ML-Quest
    本体は ML-EDA に依存しないので, ML-EDA を入れた環境で確かめる)
    """
    from ml_quest.frames import BUNDLE_FORMS

    names = pytest.importorskip("ml_eda.names")
    assert BUNDLE_FORMS["table"][1] == names.ENTRY_KIND_NAMES["row"]


def test_eda_input_kind_names_match():
    """
    入力の種類の名前 (INPUT_NAMES) は, ML-EDA の KIND_NAMES と同じ (キーも
    同じデータの種類. ML-Quest 本体は ML-EDA に依存しないので, ML-EDA を
    入れた環境で確かめる)
    """
    names = pytest.importorskip("ml_eda.names")
    for kind, name in QUESTIONS_MODULE.INPUT_NAMES.items():
        assert names.KIND_NAMES[kind] == name, kind


def test_inference_effect_names_match():
    """
    ML-Inference の効果の推論パッケージの効果の単位の名前は
    EFFECT_UNIT_NAMES と同じ (ML-Inference は ML-Quest に依存できないので
    コピーを持つ. 両方を入れた環境で確かめる)
    """
    uplift = pytest.importorskip("ml_inference.uplift")
    assert uplift.EFFECT_NAMES == ml_quest.EFFECT_UNIT_NAMES


def test_inference_cost_names_match():
    """
    ML-Inference の需要の推論パッケージがエラーの文に出す 2 つの損の名前は
    DECISION_FIELD_NAMES と同じ (ML-Inference は ML-Quest に依存できない
    のでコピーを持つ. 両方を入れた環境で, エラーの文に出る名前を確かめる)
    """
    demand = pytest.importorskip("ml_inference.demand")
    errors = " ".join(demand.check_order_values({}, ""))
    for key in ("shortage_cost", "holding_cost"):
        name = ml_quest.DECISION_FIELD_NAMES[key]
        assert f"{key} ({name})" in errors


def test_inference_order_cost_name_match():
    """
    ML-Inference の需要向けの推論パッケージが評価の文に出す損の名前
    ORDER_COST_NAME は METRIC_NAMES の order_cost と同じ (ML-Inference は
    ML-Quest に依存できないのでコピーを持つ. 両方を入れた環境で確かめる)
    """
    demand = pytest.importorskip("ml_inference.demand")
    assert demand.ORDER_COST_NAME == METRIC_NAMES["order_cost"]


def test_inference_triage_names_match():
    """
    ML-Inference の異常スコアの推論パッケージの振り分けの欄の名前は
    DECISION_FIELD_NAMES の capacity と同じ (ML-Inference は ML-Quest に
    依存できないのでコピーを持つ. 両方を入れた環境で, エラーの文に出る
    名前も確かめる)
    """
    anomaly = pytest.importorskip("ml_inference.anomaly")
    name = ml_quest.DECISION_FIELD_NAMES["capacity"]
    assert anomaly.TRIAGE_NAMES["capacity"] == name
    errors = " ".join(anomaly.check_anomaly_decision({"type": "triage"}))
    assert f"capacity ({name}" in errors


def test_eda_time_column_name_match():
    """
    時刻の列の候補の理由に出す名前は, ML-EDA の読み込みの設定
    time_column の名前と同じ (ML-Quest の中心は ML-EDA に依存しないので,
    ML-EDA を入れた環境で確かめる)
    """
    from ml_quest.data import TIME_COLUMN_NAME

    names = pytest.importorskip("ml_eda.names")
    assert TIME_COLUMN_NAME == names.OPTION_NAMES["time_column"]


def test_eda_horizon_name_match():
    """
    何期先の確認のエラーの文に出す名前は, ML-EDA の horizon の名前と同じ
    (ML-Quest の中心は ML-EDA に依存しないので, ML-EDA を入れた環境で
    確かめる)
    """
    from ml_quest.check import HORIZON_NAME

    names = pytest.importorskip("ml_eda.names")
    assert HORIZON_NAME == names.PARAM_NAMES["horizon"]


def test_eda_length_step_names_match():
    """
    区間の下書きの通知に出す, 長さをそろえる手順と秒数の引数の名前は,
    ML-EDA の名前と同じ (ML-Quest の中心は ML-EDA に依存しないので,
    ML-EDA を入れた環境で確かめる)
    """
    from ml_quest.bridge import LENGTH_STEP_NAMES, SECONDS_PARAM_NAME

    names = pytest.importorskip("ml_eda.names")
    for op, name in LENGTH_STEP_NAMES.items():
        assert name == names.STEP_NAMES[op]
    assert SECONDS_PARAM_NAME == names.PARAM_NAMES["seconds"]


def test_eda_base_step_names_match():
    """
    元にする公開のモデルに合わないレシピの直す所を伝える文の, 手順と引数の
    名前は, ML-EDA の名前と同じ (ML-EDA を入れた環境で確かめる)
    """
    from ml_quest.base_model import BASE_PARAM_NAMES, BASE_STEP_NAMES

    names = pytest.importorskip("ml_eda.names")
    for op, name in BASE_STEP_NAMES.items():
        assert name == names.STEP_NAMES[op]
    for key, name in BASE_PARAM_NAMES.items():
        assert name == names.PARAM_NAMES[key]


def test_inference_metric_copy_match():
    """
    ML-Inference の METRIC_NAMES と ITEM_METRICS は, 指標の表の写し.
    推論パッケージはこの対応で実験の記録と比べる. 監視する指標の名前は
    表の指標か別名で, 別名と元の名前は同じ指標に対応する. 出力の形ごとの
    指標は, 表でその形の予測に合う指標 (loss を除く) と同じ. 表でその形に
    合う指標を足したら, ML-Inference にも対応を足すかを決めるために落ちる
    (ML-Inference は ML-Quest に依存しないので, ML-Inference を入れた環境で
    確かめる)
    """
    bundle = pytest.importorskip("ml_inference.bundle")
    values = {row["value"] for row in METRICS}

    # 監視する指標の名前は表の指標で, 別名と元の名前は同じ指標に対応する
    compared = {}
    for name, metric in bundle.METRIC_NAMES.items():
        canonical = ml_quest.METRIC_ALIASES.get(name, name)
        assert canonical in values, name
        assert compared.setdefault(canonical, metric) == metric, name

    # 比べる指標の別名も, 全て対応に入っている
    for alias, canonical in ml_quest.METRIC_ALIASES.items():
        if canonical in compared:
            assert bundle.METRIC_NAMES.get(alias) == compared[canonical]

    # 出力の形ごとの指標は, 表でその形の予測に合う指標
    for kind, metric in bundle.ITEM_METRICS.items():
        fitting = {
            row["value"] for row in METRICS if row["value"] != "loss"
            and any(fit.get("role") == "predict"
                    and kind in fit.get("kinds", [])
                    for fit in row.get("fits", []))
        }
        assert {compared.get(value) for value in fitting} == {metric}, kind
