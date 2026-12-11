import copy
from datetime import date, datetime
import importlib
from pathlib import Path

import pytest
import yaml

from ml_quest import (
    LEGACY_KEYS, MODEL_EXAMPLES, answer, answer_version, check,
    dataset_answer_version, describe, model_answer_version,
    example_problem, get_value, handoff, is_ready, load_problem,
    make_project, model_example, new_problem, project_error, questions,
    recipe_from, save_problem, upgrade_problem
)
from ml_quest.problem import active_value, set_value

# バージョン 1 の問題の設定 (バージョン 1 の全ての項目と, 知らない項目)
V1_TEXT = """
format_version: 1
name: 総菜を作る量
created_at: "2026-11-17T21:30:00+09:00"
updated_at: "2026-11-17T21:45:00+09:00"
issue:
  owner: 店長
  pain: 総菜の廃棄が多く, 夕方には品切れも出る
  current: 前の週の同じ曜日と同じ数を作る
  kpi: {name: 廃棄と欠品の損, unit: 円 / 月, current: 1200000,
        target: 960000, better: lower}
decomposition:
  - {cause: 作る量が勘で決まる, lever: 作る量を予測から決める, ml: true}
  - {cause: 値引きが遅い, lever: 値引きの時刻を決める, ml: false}
ml:
  use: true
  reason: 品と日による売れ方の違いが大きい
  predict: 翌日の品ごとの売れる数
  target: sales
  task: forecasting
  row: 店, 品, 日ごとの 1 行
  positive: null
  group_column: shop_group
  split_time_column: null
  time_column: date
  series_by: [store, item]
  available_lag: 2
  horizon: 1
  baseline: 前の週の同じ曜日と同じ数
  consumer: system
  downstream: 発注の仕組みが品ごとの数を求める
  constraints: [データを社外に出さない]
  future_field: 残す
information:
  columns: [date, store, item, sales, promo, customers, shop_group]
  known: [store, item, promo]
  unknown: [customers]
  forbidden: []
action:
  who: 店長
  when: 前の日の 17 時
  what: 品ごとの作る量
  decision: {type: quantity, under_cost: 200, over_cost: 150}
  basis: 欠品は粗利 200 円, 廃棄は原価 150 円
evaluation:
  metric: mae
  link: 誤差が小さいほど損が減る
verification:
  method: both
  backtest: 過去 3 か月
  trial: 1 店で 4 週間
  success: 損が 2 割少ない
operation:
  review: 月に 1 回
  stop: 損が悪い月が 2 回続いたら止める
"""

# 役割ごとに, 型に依らない答えと最小の続く答え
ROLE_ANSWERS = {
    "generate": [("unit", "pair"), ("output", "image"),
                 ("target.source", "files"), ("method", "finetune"),
                 ("target.kind", "image"), ("evaluation.metric", "fid")],
    "rank": [("unit", "query"), ("output", "ranking"),
             ("target.source", "feedback"), ("method", "scratch"),
             ("evaluation.metric", "ndcg"), ("rank.user", "store"),
             ("rank.item", "item"), ("rank.time", "date"), ("rank.k", 10)],
    "group": [("unit", "row"), ("output", "cluster"),
              ("target.source", "none"), ("method", "pretrained"),
              ("evaluation.metric", "silhouette"),
              ("ready.library", "torchvision"), ("ready.model", "resnet18"),
              ("ready.weights", "IMAGENET1K_V1"), ("group.k", 4),
              ("group.stability", "seed")],
    "effect": [("unit", "row"), ("output", "effect"),
               ("target.source", "intervention"), ("method", "scratch"),
               ("evaluation.metric", "qini")],
}


def v1_problem() -> dict:
    """
    バージョン 1 の問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        バージョン 1 の問題の設定
    """
    # YAML から
    problem = yaml.safe_load(V1_TEXT)

    return problem


def errors_of(problem: dict) -> list[str]:
    """
    確認の error の項目の場所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    ids: list[str]
        error の項目の場所
    """
    # error だけ
    ids = [item["id"] for item in check(problem) if item["level"] == "error"]

    return ids


def role_problem(role: str, answers: list) -> dict:
    """
    見本の課題から, 役割を入れ替えた問題の設定を作る関数

    Parameters
    ----------
    role: str
        役割
    answers: list
        役割の中の場所と答えの並び

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 1 から 4 と 9, 10 は見本のまま, 役割は作り直し
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = answer(problem, "ml.parts.0.role", role)
    for key, value in [("what", "試しの出力"), ("item", "1 件"),
                       ("baseline", "今のやり方"),
                       ("evaluation.link", "良くなると損が減る"), *answers]:
        problem = answer(problem, f"ml.parts.0.{key}", value)

    return problem


def test_upgrade_round_trip(tmp_path: Path) -> None:
    """
    バージョン 1 をバージョン 2 に移すと全ての値が残り, バージョン 1 の名前で読め, ファイルの
    読み書きでも同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # バージョン 1 の全ての値が移した先にある (元は変えない)
    old = v1_problem()
    kept = copy.deepcopy(old)
    new = upgrade_problem(old)
    assert old == kept
    assert new["format_version"] == 3
    for legacy, moved in LEGACY_KEYS.items():
        assert get_value(new, moved) == get_value(old, legacy), legacy
        assert get_value(new, legacy) == get_value(old, legacy), legacy
    for section in ("issue", "decomposition", "information", "action",
                    "verification", "operation", "name", "created_at"):
        assert new[section] == old[section]
    assert new["ml"]["future_field"] == "残す"
    assert new["ml"]["constraints"] == ["データを社外に出さない"]
    assert "evaluation" not in new and "predict" not in new["ml"]

    # バージョン 1 の前提の答えを埋め, バージョン 2 はそのまま
    part = new["ml"]["parts"][0]
    assert {key: part[key] for key in ("role", "unit", "output", "method")} \
        == {"role": "predict", "unit": "row", "output": "value",
            "method": "scratch"}
    assert part["target"] == {"source": "column", "kind": "column",
                              "column": "sales"}
    assert upgrade_problem(new) is new
    assert check(old) == check(new)
    assert is_ready(new)

    # ファイルのバージョン 1 は読むとバージョン 2, 書いて読み直しても同じ
    path = tmp_path / "problem.yaml"
    path.write_text(V1_TEXT, encoding="utf-8")
    loaded = load_problem(path)
    assert loaded == new
    saved = save_problem(loaded, tmp_path / "again.yaml")
    assert load_problem(tmp_path / "again.yaml") == saved
    assert yaml.safe_load(path.read_text(encoding="utf-8"))[
        "format_version"
    ] == 1

    # 機械学習を使わないバージョン 1 は役割無し
    plain = {"format_version": 1, "name": "x", "created_at": "t",
             "ml": {"use": False, "reason": "規則で足りる"}}
    assert "parts" not in upgrade_problem(plain)["ml"]

    # 空のバージョン 1 の項目は残さず, バージョン 1 に手で書いた役割は残す
    sparse = {"format_version": 1, "name": "x", "created_at": "t",
              "ml": {"use": True, "task": None, "positive": None,
                     "parts": [{"note": "手書き"}]}}
    moved = upgrade_problem(sparse)["ml"]
    assert "task" not in moved and "positive" not in moved
    assert moved["parts"][0]["note"] == "手書き"
    assert moved["parts"][0]["role"] == "predict"


def test_legacy_names_on_version2() -> None:
    """
    バージョン 1 の名前で答えて読めること (後続の段階の今の呼び方) を確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # バージョン 1 の問題の設定への答えの後はバージョン 3
    problem = answer(v1_problem(), "ml.target", "promo")
    assert problem["format_version"] == 3
    assert get_value(problem, "ml.parts.0.target.column") == "promo"
    assert get_value(problem, "ml.target") == "promo"
    problem = answer(problem, "evaluation.metric", "rmse")
    assert handoff(answer(problem, "ml.target", "sales"))["training"][
        "monitor"
    ] == "valid/mse"


def test_column_handoff_unchanged() -> None:
    """
    列の予測の受け渡しがバージョン 1 と同じ値で, 役割と正解の種類が足される
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 見本の時系列の予測 (バージョン 1 のときの値)
    stages = handoff(example_problem("総菜を作る量"))
    assert stages["data"] == {
        "target": "sales", "task": "forecasting", "time_column": "date",
        "series_by": ["store", "item"], "split": "time",
        "group_column": None, "min_lag": 2, "horizon": 1,
        "horizon_mode": "point", "targets": [],
        "known": ["store", "item", "temperature_forecast", "promo"],
        "source": None, "content_kind": None, "drop": ["customers"],
        "project_dataset": None,
    }
    assert stages["model"] == {"task": "forecasting", "outputs": 1,
                               "role": "predict", "target_kind": "column",
                               "example": None, "project_model_spec": None}
    assert stages["training"] == {"metric": "mae", "monitor": "valid/mae",
                                  "mode": "min", "role": "predict",
                                  "target_kind": "column"}
    assert stages["inference"] == {
        "decision": {"type": "quantity", "under_cost": 200,
                     "over_cost": 150},
        "conclusion": {"group_by": "store"}, "horizon": 1,
        "horizon_mode": "point", "guard": None, "terms": None,
        "ready": None,
    }
    assert stages["part"] == {
        "role": "predict", "unit": "row", "output": "value",
        "target_kind": "column", "target_source": "column",
        "target_process": None, "method": "scratch",
    }

    # バージョン 1 の見本の分類も同じ
    churn = handoff(example_problem("解約の引き止め"))
    assert churn["data"]["split"] == "stratified"
    assert churn["model"]["outputs"] is None
    assert churn["inference"]["decision"]["positive"] == "yes"


def test_point_cloud_handoff() -> None:
    """
    予測で正解の種類が点群の役割を確認し, 渡せることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 正解は今の処理の出力 (名前と設定), 指標は Chamfer
    problem = role_problem("predict", [
        ("unit", "bundle"), ("output", "shape"),
        ("target.source", "process"), ("target.process.name", "今の再構成"),
        ("target.process.settings", "細かさ 1 mm"), ("method", "partial"),
        ("target.kind", "point_cloud"), ("evaluation.metric", "chamfer"),
    ])
    items = {item["id"]: item for item in questions(problem)}
    assert not items["ml.parts.0.task"]["applies"]
    assert not items["information.columns"]["applies"]
    assert not items["action.decision"]["applies"]
    assert [c["value"] for c in items["ml.parts.0.evaluation.metric"][
        "choices"
    ]] == ["loss", "chamfer", "other"]
    assert errors_of(problem) == []
    stages = handoff(problem)
    assert stages["training"] == {"metric": "chamfer",
                                  "monitor": "valid/chamfer", "mode": "min",
                                  "role": "predict",
                                  "target_kind": "point_cloud"}
    assert stages["part"]["target_process"] == {"name": "今の再構成",
                                                "settings": "細かさ 1 mm"}
    assert stages["data"]["target"] is None
    assert stages["data"]["split"] == "random"
    assert stages["data"]["groups"] is None
    assert stages["inference"] == {"decision": None, "conclusion": {},
                                   "horizon": None, "horizon_mode": None,
                                   "guard": None, "terms": None,
                                   "ready": None}
    assert any("予測すること: 試しの出力" in text
               for text in describe(problem))

    # 今の処理の名前は必須. レシピの下書きは書き出しの設定
    nameless = answer(problem, "ml.parts.0.target.process.name", None)
    assert "ml.parts.0.target.process.name" in errors_of(nameless)
    start = recipe_from(problem)
    assert start["recipe"] is None
    assert start["export"]["function"] == "export_capture_clouds"


def test_model_example() -> None:
    """
    モデルの作成の雛形の名前を, 一から学習する役割にだけ渡すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 画像の領域, 点群, 並べる, まとめるを一から学習
    region = [("unit", "pair"), ("output", "region"),
              ("target.source", "files"), ("method", "scratch"),
              ("target.kind", "mask"), ("evaluation.metric", "iou")]
    cloud = [("unit", "bundle"), ("output", "shape"),
             ("target.source", "files"), ("method", "scratch"),
             ("target.kind", "point_cloud"),
             ("evaluation.metric", "chamfer")]
    group = [("unit", "row"), ("output", "cluster"),
             ("target.source", "none"), ("method", "scratch"),
             ("evaluation.metric", "silhouette"),
             ("group.columns", ["store", "item"]), ("group.k", 3),
             ("group.stability", "seed")]
    cases = [
        (role_problem("predict", region), "unet_segmentation"),
        (role_problem("predict", cloud), "point_cloud_predictor"),
        (role_problem("rank", ROLE_ANSWERS["rank"]), "two_tower_retrieval"),
        (role_problem("group", group), "contrastive_encoder"),
    ]
    for problem, name in cases:
        assert errors_of(problem) == []
        assert model_example(problem) == name
        assert handoff(problem)["model"]["example"] == name

    # 一から学習しない場合, 合う雛形の無い役割, 表の列は None
    tuned = answer(cases[0][0], "ml.parts.0.method", "finetune")
    assert model_example(tuned) is None
    assert handoff(tuned)["model"]["example"] is None
    for role in ("generate", "effect"):
        assert model_example(role_problem(role, ROLE_ANSWERS[role])) is None
    assert model_example(example_problem("総菜を作る量")) is None

    # バージョン 1 の問題の設定も読む (列の予測なので None)
    assert model_example(v1_problem()) is None


def test_model_examples_names() -> None:
    """
    雛形の名前が ML-ModelControl の同梱の例にあることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ML-ModelControl が無ければ飛ばす
    spec = pytest.importorskip("ml_modelcontrol.spec")
    names = {item["name"] for item in spec.list_examples()}
    assert set(MODEL_EXAMPLES.values()) <= names


def test_each_role_checks() -> None:
    """
    ランキング, クラスタリング, 効果の見積もり, 生成の役割が最小の答えで渡せ,
    合わない答えを確かめることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 役割ごとの候補の指標での受け渡し
    for role, answers in ROLE_ANSWERS.items():
        problem = role_problem(role, answers)
        assert errors_of(problem) == [], role
        stages = handoff(problem)
        assert stages["training"]["role"] == role
        assert stages["part"]["role"] == role
        assert "機械学習の役割 (" in " ".join(describe(problem))

    # 役割に合わない出力の形, 正解の種類, 指標
    rank = role_problem("rank", ROLE_ANSWERS["rank"])
    assert "ml.parts.0.output" in errors_of(
        answer(rank, "ml.parts.0.output", "class")
    )
    assert "ml.parts.0.evaluation.metric" in errors_of(
        answer(rank, "ml.parts.0.evaluation.metric", "mae")
    )
    generate = role_problem("generate", ROLE_ANSWERS["generate"])
    assert "ml.parts.0.target.kind" in errors_of(
        answer(generate, "ml.parts.0.target.kind", "column")
    )

    # エラーメッセージは画面の選択肢と同じ言葉
    found = {item["id"]: item["message"] for item in check(
        answer(rank, "ml.parts.0.output", "class")
    )}
    assert found["ml.parts.0.output"] == (
        "「クラス」は役割「ランキング」に合いません。"
    )
    found = {item["id"]: item["message"] for item in check(
        answer(rank, "ml.parts.0.evaluation.metric", "mae")
    )}
    assert "指標「外れの大きさの平均 (平均絶対誤差" in found[
        "ml.parts.0.evaluation.metric"
    ]

    # 役割を答えるまで型ごとの問いは出ず, 知らない値は形のエラー
    fresh = answer(new_problem("試し"), "ml.use", True)
    assert "ml.parts.0.role" in errors_of(fresh)
    broken = example_problem("総菜を作る量")
    broken["ml"]["parts"][0]["role"] = "translate"
    assert errors_of(broken) == ["ml.parts.0.role"]


def test_parts_shape() -> None:
    """
    名前の無い段と崩れた役割の並びが, はっきりしたエラーになることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 名前の無い 2 つの段と, 上に置いたままの使える列
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"].append(copy.deepcopy(problem["ml"]["parts"][0]))
    found = check(problem)
    assert [item["id"] for item in found] == [
        "ml.parts.0.id", "ml.parts.1.id", "information"
    ]
    with pytest.raises(ValueError, match="段"):
        handoff(problem)

    # 並びでない役割と, 辞書でない指標
    problem["ml"]["parts"] = {"role": "predict"}
    assert errors_of(problem) == ["ml.parts"]
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"][0]["evaluation"] = "rmse"
    assert errors_of(problem) == ["ml.parts.0.evaluation"]


def test_other_metric(tmp_path: Path) -> None:
    """
    最良を選ぶ指標のその他が, 名前と向きで監視する指標として渡り, バージョン 1 の
    ファイルでは知らない指標になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # その他は名前と向きが要る
    problem = answer(example_problem("解約の引き止め"),
                     "ml.parts.0.evaluation.metric", "other")
    assert {"ml.parts.0.evaluation.name",
            "ml.parts.0.evaluation.better"} <= set(errors_of(problem))
    problem = answer(problem, "ml.parts.0.evaluation.name", "f1")
    problem = answer(problem, "ml.parts.0.evaluation.better", "higher")
    assert errors_of(problem) == []
    training = handoff(problem)["training"]
    assert (training["metric"], training["monitor"], training["mode"]) == (
        "f1", "valid/f1", "max"
    )
    with pytest.raises(ValueError, match="その他"):
        make_project(problem, Path("/nonexistent-ml-quest-project"))

    # 空白と / のある名前はエラー
    spaced = answer(problem, "ml.parts.0.evaluation.name", "f 1")
    assert "ml.parts.0.evaluation.name" in errors_of(spaced)

    # バージョン 1 のファイルでは 4 つの他は知らない指標
    for metric in ("other", "chamfer"):
        old = v1_problem()
        old["evaluation"]["metric"] = metric
        found = check(old)
        assert [item["id"] for item in found] == [
            "ml.parts.0.evaluation.metric"
        ]
        assert "知らない指標" in found[0]["message"]

    # 読み込んだバージョン 1 のファイルでも同じで, 指標に答え直すと直る
    path = tmp_path / "problem.yaml"
    old = v1_problem()
    old["evaluation"]["metric"] = "other"
    path.write_text(yaml.safe_dump(old, allow_unicode=True),
                    encoding="utf-8")
    loaded = load_problem(path)
    assert "知らない指標" in check(loaded)[0]["message"]
    fixed = answer(loaded, "ml.parts.0.evaluation.metric", "mae")
    assert "evaluation" not in fixed
    assert errors_of(fixed) == []


def test_newer_version_stops(tmp_path: Path) -> None:
    """
    知っているバージョンより新しい問題の設定で, はっきり止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み込み, 確認, 受け渡し, 答え
    newer = example_problem("総菜を作る量")
    newer["format_version"] = 4
    path = tmp_path / "problem.yaml"
    path.write_text(yaml.safe_dump(newer, allow_unicode=True),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="新しいバージョン"):
        load_problem(path)
    found = check(newer)
    assert [(item["level"], item["id"]) for item in found] == [
        ("error", "format_version")
    ]
    assert not is_ready(newer)
    with pytest.raises(ValueError, match="新しいバージョン"):
        handoff(newer)
    with pytest.raises(ValueError, match="新しいバージョン"):
        answer(newer, "issue.owner", "誰か")


def test_review_fixes() -> None:
    """
    バージョン 1 の dict の古い答え, その他の名前, 並びの書き込み, バージョンの値, 列の
    予測の出力の形の確認の結果を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # バージョン 1 の dict でも, 要らない問いの古い答えは active_value で除外
    old = v1_problem()
    old["ml"].update(task="classification", positive="yes")
    assert active_value(old, "ml.time_column") is None
    assert active_value(old, "ml.horizon") is None
    assert active_value(old, "ml.positive") == "yes"
    old["ml"]["use"] = False
    assert active_value(old, "ml.target") is None

    # その他の名前は英数字と _ . @ - だけ. 古い名前と向きは使わない
    problem = answer(example_problem("解約の引き止め"),
                     "ml.parts.0.evaluation.metric", "other")
    problem = answer(problem, "ml.parts.0.evaluation.better", "higher")
    for name, bad in (("recall@10", False), ("f1.macro", False),
                      ("a/b", True), ("..", True), ("名前", True)):
        named = answer(problem, "ml.parts.0.evaluation.name", name)
        assert ("ml.parts.0.evaluation.name" in errors_of(named)) is bad
    back = answer(named, "ml.parts.0.evaluation.metric", "loss")
    assert handoff(back)["training"]["monitor"] == "valid/loss"

    # 並びの番号でない名前と, 辞書でない役割はエラー (黙って置き換えない)
    with pytest.raises(ValueError, match="番号で"):
        set_value(copy.deepcopy(problem), "ml.parts.x", 1)
    hand = copy.deepcopy(problem)
    hand["ml"]["parts"] = ["手書き"]
    with pytest.raises(ValueError, match="辞書でない"):
        answer(hand, "ml.parts.0.role", "rank")
    assert errors_of(hand) == ["ml.parts"]

    # バージョン 1 に手で書いた役割の答えは上書きしない
    mixed = v1_problem()
    mixed["ml"]["parts"] = [{"unit": "window"}]
    assert get_value(upgrade_problem(mixed), "ml.parts.0.unit") == "window"

    # バージョン 2 のバージョン 1 の場所の指標は, 書く場所の知らせ
    misplaced = example_problem("総菜を作る量")
    misplaced["evaluation"] = {"metric": "mae"}
    message = check(misplaced)[0]["message"]
    assert "バージョン 2 では" in message and "知らない" not in message

    # 1 以上の整数でないバージョンはエラー
    for version in ("2", 2.0, True, 0, None):
        bad_version = example_problem("総菜を作る量")
        bad_version["format_version"] = version
        assert [item["id"] for item in check(bad_version)] == [
            "format_version"
        ]
        with pytest.raises(ValueError, match="format_version"):
            upgrade_problem(bad_version)

    # 列の予測の出力の形はクラスか値か分布
    shaped = answer(example_problem("総菜を作る量"), "ml.parts.0.output",
                    "shape")
    assert "ml.parts.0.output" in errors_of(shaped)


def test_project_error() -> None:
    """
    雛形を書き出せない理由が, make_project のエラーメッセージと同じになることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 列の予測は書き出せる (バージョン 1 も)
    assert project_error(example_problem("総菜を作る量")) is None
    assert project_error(v1_problem()) is None

    # 列の予測でない役割, その他の指標, 渡せない問題の設定
    other = answer(example_problem("解約の引き止め"),
                   "ml.parts.0.evaluation.metric", "other")
    other = answer(other, "ml.parts.0.evaluation.name", "f1")
    other = answer(other, "ml.parts.0.evaluation.better", "higher")
    plain = example_problem("総菜を作る量")
    plain["ml"]["parts"][0]["role"] = "translate"
    for problem, words in (
        (role_problem("effect", ROLE_ANSWERS["effect"]), "表の列"),
        (other, "その他"), (plain, "直すところ"),
    ):
        message = project_error(problem)
        assert message is not None and words in message
        with pytest.raises(ValueError) as raised:
            make_project(problem, Path("/nonexistent-ml-quest-project"))
        assert str(raised.value) == message


def test_project_error_without_label() -> None:
    """
    予測するの役割で正解の出どころが無いと, 書き出す前に理由とどうすれば
    よいかを返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 列の予測と点群の予測は, 正解の出どころが無いと書き出せない
    unlabeled = example_problem("総菜を作る量")
    unlabeled["ml"]["parts"][0]["target"]["source"] = "none"
    cloud = copy.deepcopy(unlabeled)
    cloud["ml"]["parts"][0]["target"]["kind"] = "point_cloud"
    cloud["ml"]["parts"][0]["evaluation"]["metric"] = "chamfer"
    head = "正解の出どころが「無い」なので、予測するモデルを学習できません。"
    expected = {
        id(unlabeled): head + (
            "正解があるなら、正解の出どころを選び直してください。正解が無い"
            "なら、機械学習の役割を「クラスタリング」にすると、正解の無い"
            "データをグループに分けられます。"
        ),
        # 点群は表でないので, クラスタリングでなく正解の用意を書く
        id(cloud): head + (
            "点群を予測するには、撮影ごとに正解の点群が要ります。用意できる"
            "なら、正解の出どころを「対のファイル」にしてください。"
        ),
    }
    for problem in (unlabeled, cloud):
        assert project_error(problem) == expected[id(problem)]
        with pytest.raises(ValueError) as raised:
            make_project(problem, Path("/nonexistent-ml-quest-project"))
        assert str(raised.value) == expected[id(problem)]

    # 異常の検知は正解が無くても学ぶ. 出どころに答えていなければ, この
    # 理由では止めない (答えていない問いは確認が出す)
    anomaly = copy.deepcopy(unlabeled)
    anomaly["ml"]["parts"][0]["target"]["kind"] = "anomaly"
    unanswered = example_problem("総菜を作る量")
    unanswered["ml"]["parts"][0]["target"].pop("source", None)
    for problem in (anomaly, unanswered):
        assert "学習できません" not in (project_error(problem) or "")


def test_screen_names() -> None:
    """
    画面が写していた名前 (受け渡しの分割の名前, 今のやり方の書き方の名前)
    が, 説明付きでこのライブラリから取れることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分割: 受け渡しとファイルの組の書き出しの分け方を全て含み, 説明付き
    from ml_quest import BASELINE_TYPES, SPLITS
    from ml_quest.bridge import SPLIT_METHODS

    names = {item["value"] for item in SPLITS}
    assert {"time", "group", "random", "stratified"} <= names
    assert set(SPLIT_METHODS) <= names
    assert all(item["label"] for item in SPLITS)
    for name in ("総菜を作る量", "解約の引き止め"):
        assert handoff(example_problem(name))["data"]["split"] in names

    # 今のやり方の書き方: 問いの選択肢として, 答えた意思決定の型に使える
    # ものだけと, 欄
    assert [item["value"] for item in BASELINE_TYPES] == [
        "lag", "mean", "column"
    ]
    items = {item["id"]: item
             for item in questions(example_problem("総菜を作る量"))}
    choices = items["action.current"]["choices"]
    assert [choice["value"] for choice in choices] == ["lag", "mean",
                                                       "column"]
    assert choices[0]["fields"][0]["key"] == "periods"
    items = {item["id"]: item
             for item in questions(example_problem("解約の引き止め"))}
    choices = items["action.current"]["choices"]
    assert [choice["value"] for choice in choices] == ["column"]
    assert choices[0]["fields"][0]["key"] == "column"
    with pytest.raises(ValueError, match="lag、mean、column"):
        answer(example_problem("総菜を作る量"), "action.current",
               {"type": "median", "periods": 3})


def test_screen_names_exported() -> None:
    """
    画面 (ML-Provide) が使う名前が公開され, 中の名前と同じものかを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    import ml_quest

    # 公開の名前は中の名前と同じもの (ml_quest.handoff は関数なので, 中の
    # モジュールは import_module で読む)
    assert {"active_value", "decision_text", "project_of"} <= set(
        ml_quest.__all__
    )
    handoff_module = importlib.import_module("ml_quest.handoff")
    problem_module = importlib.import_module("ml_quest.problem")
    assert ml_quest.decision_text is handoff_module.decision_text
    assert ml_quest.project_of is handoff_module.project_of
    assert ml_quest.active_value is problem_module.active_value

    # 記録の無い問題の設定の場所は None, 意思決定は型の文
    problem = example_problem("総菜を作る量")
    assert ml_quest.project_of(problem) == {
        "path": None, "dataset": None, "model_spec": None
    }
    decision = get_value(problem, "action.decision")
    assert isinstance(ml_quest.decision_text(decision), str)




def test_answer_version_ignores_records_and_changes_with_answers() -> None:
    problem = example_problem("総菜を作る量")
    before = copy.deepcopy(problem)
    base = answer_version(problem)
    assert len(base) == 64

    # 除く項目を変えてもバージョンは同じ
    other = copy.deepcopy(problem)
    other["name"] = "別の名前"
    other["created_at"] = "2020-01-01T00:00:00"
    other["updated_at"] = "2030-01-01T00:00:00"
    other["project"] = {"path": "/somewhere"}
    other["origin"] = "/elsewhere/problem.yaml"
    other.setdefault("data", {}).update({
        "source": "a.csv", "origin": "b.csv", "recipe": {"x": 1},
        "export": {"y": 2}
    })
    assert answer_version(other) == base

    # 答えを変えるとバージョンが替わる (目的の列, 課題の答え)
    changed = answer(problem, "ml.parts.0.target.column", "promo")
    assert answer_version(changed) != base
    owner = answer(problem, "issue.owner", "別の人")
    assert answer_version(owner) != base

    # 元は変えない
    assert problem == before


def test_dataset_answer_version_ignores_decisions() -> None:
    problem = example_problem("総菜を作る量")
    before = copy.deepcopy(problem)
    base = dataset_answer_version(problem)
    assert len(base) == 64 and base != answer_version(problem)

    # 損得の値, 結論で比べる今のやり方, 意思決定, 課題, 評価の指標を変えても
    # 同じ
    unchanged = [
        answer(problem, "action.decision",
               {"type": "quantity", "under_cost": 300, "over_cost": 100}),
        answer(problem, "action.current", {"type": "lag", "periods": 7}),
        answer(problem, "action.basis", "別の根拠"),
        answer(problem, "action.what", "別の行動"),
        answer(problem, "issue.owner", "別の人"),
        answer(problem, "verification.method", "backtest"),
        answer(problem, "operation.review", "毎月"),
        answer(problem, "ml.parts.0.evaluation.metric", "rmse"),
        answer(problem, "ml.parts.0.baseline", "別の比べる相手"),
        answer(problem, "ml.parts.0.what", "別の説明"),
    ]
    for changed in unchanged:
        assert answer_version(changed) != answer_version(problem)
        assert dataset_answer_version(changed) == base

    # 名前, 時刻, 場所の記録, データの場所も answer_version と同じく除く
    other = copy.deepcopy(problem)
    other["name"] = "別の名前"
    other["project"] = {"path": "/somewhere"}
    other.setdefault("data", {}).update({"source": "a.csv", "origin": "b.csv"})
    assert dataset_answer_version(other) == base

    # 元は変えない
    assert problem == before


def test_dataset_answer_version_changes_with_dataset_answers() -> None:
    problem = example_problem("総菜を作る量")
    base = dataset_answer_version(problem)

    # 目的変数, タスク, 列の役割, 分け方を変えると替わる
    changed = [
        answer(problem, "ml.parts.0.target.column", "customers"),
        answer(problem, "ml.parts.0.task", "regression"),
        answer(problem, "information.known",
               ["store", "item", "temperature_forecast"]),
        answer(problem, "information.forbidden", ["promo"]),
        answer(problem, "ml.parts.0.group_column", "store"),
        answer(problem, "ml.parts.0.split_time_column", "date"),
        answer(problem, "ml.parts.0.series_by", ["store"]),
    ]
    for item in changed:
        assert dataset_answer_version(item) != base


def test_dataset_answer_version_same_for_v1_and_v2() -> None:
    v1 = yaml.safe_load(V1_TEXT)
    assert dataset_answer_version(v1) == dataset_answer_version(
        upgrade_problem(v1)
    )
    assert model_answer_version(v1) == model_answer_version(
        upgrade_problem(v1)
    )


def test_answer_version_same_for_v1_and_v2() -> None:
    v1 = yaml.safe_load(V1_TEXT)
    before = copy.deepcopy(v1)
    v2 = upgrade_problem(v1)
    assert v1["format_version"] == 1
    assert answer_version(v1) == answer_version(v2)
    assert v1 == before


def test_answer_version_same_for_make_project_copy(tmp_path) -> None:
    problem = example_problem("総菜を作る量")
    make_project(problem, tmp_path / "project",
                 origin=tmp_path / "problem.yaml", accept_errors=True)
    copied = load_problem(tmp_path / "project" / "problem.yaml")
    assert copied.get("origin")
    assert answer_version(copied) == answer_version(problem)


def test_answer_version_normalizes_values() -> None:
    base = {"format_version": 2, "x": {"a": 1, "b": 2}, "n": 1,
            "s": ["p", "q"], "d": "2026-01-02"}
    same = {"d": date(2026, 1, 2), "s": {"q", "p"}, "n": 1.0,
            "x": {"b": 2, "a": 1}, "format_version": 2}
    assert answer_version(same) == answer_version(base)
    assert answer_version({**same, "n": 1.5}) != answer_version(base)
    stamp = {**base, "d": datetime(2026, 1, 2, 3, 4)}
    assert answer_version(stamp) == answer_version(
        {**base, "d": "2026-01-02T03:04:00"}
    )


def test_answer_version_keys_and_unsupported_values() -> None:
    base = {"format_version": 2}
    assert answer_version({**base, 1: "a"}) == answer_version(
        {**base, "1": "a"}
    )
    with pytest.raises(ValueError):
        answer_version({**base, 1: "a", "1": "b"})
    with pytest.raises(TypeError):
        answer_version({**base, "x": object()})


def test_answer_version_without_data_or_project() -> None:
    base = {"format_version": 2}
    plain = answer_version(base)
    assert answer_version({**base, "data": None}) != ""
    assert answer_version({**base, "project": None, "origin": None}) == plain
    assert answer_version({**base, "data": {}}) != ""
