"""
指標の意味の文 (METRICS の note) と別名 (METRIC_ALIASES), 問題の設定に
合う意味の文を返す metric_note を確認するテスト

学習・評価と結論の画面が, 問題の設定の画面と同じ表から指標の意味を
読めることを確かめる
"""

from pathlib import Path
from typing import Any

import pytest

from ml_quest import (
    METRIC_ALIASES, METRIC_EXTRA_BETTER, METRIC_EXTRA_NOTES, METRIC_NAMES,
    METRIC_SHARED_NOTES, METRICS, PART, add_part, answer, metric_better,
    metric_note, new_problem, part_problem
)


def problem_of(**answers: Any) -> dict:
    """
    答えを入れた問題の設定を作る関数

    Parameters
    ----------
    **answers: Any
        段の中の項目の場所 (. は __ で書く) と答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("指標の意味")
    for key, value in answers.items():
        problem = answer(problem, f"{PART}.{key.replace('__', '.')}", value)

    return problem


def test_every_metric_has_note():
    """
    その他でない全ての行と, 選べない指標の表が意味の文を持ち, 画面の文の
    句読点 (、。) で書く. その他は名前を利用者が書くので意味の文を持たない
    """
    notes = [(item["value"], item["note"]) for item in METRICS]
    for value, note in notes + list(METRIC_EXTRA_NOTES.items()):
        if value == "other":
            assert note is None
            continue
        assert isinstance(note, str) and note.endswith("。"), value
        assert "," not in note and ". " not in note, value


def test_every_named_metric_has_note():
    """
    名前の表 (METRIC_NAMES) の指標は, 別名を除いて全て意味の文を持つ.
    選べる指標は METRICS に, テンプレートが評価に書くだけの指標は
    METRIC_EXTRA_NOTES に置き, 両方には置かない
    """
    values = {item["value"] for item in METRICS}
    assert not values & set(METRIC_EXTRA_NOTES)
    assert set(METRIC_EXTRA_NOTES) <= set(METRIC_NAMES)
    for metric in METRIC_NAMES:
        if metric in METRIC_ALIASES:
            continue
        assert metric_note(metric) is not None, metric
        if metric not in values:
            assert metric_note(metric) == METRIC_EXTRA_NOTES[metric]


def test_note_does_not_repeat_direction():
    """
    意味の文は良い向きを書かない (向きは better で画面が添えるため)
    """
    for item in METRICS:
        note = item["note"] or ""
        assert "ほど良い" not in note, item["value"]


def test_shared_notes_cover_split_values():
    """
    同じ値の行で意味の文が違う値だけが, どの行にも当てはまる文を持つ
    """
    notes: dict[str, set] = {}
    for item in METRICS:
        notes.setdefault(item["value"], set()).add(item["note"])
    split = {value for value, texts in notes.items() if len(texts) > 1}
    assert split == set(METRIC_SHARED_NOTES) == {"loss", "rmse"}
    for note in METRIC_SHARED_NOTES.values():
        assert note.endswith("。")


def test_same_value_rows_share_direction():
    """
    同じ値の行は同じ向きを持つ (行が決まらなくても向きは 1 つに決まる)
    """
    directions: dict[str, set] = {}
    for item in METRICS:
        directions.setdefault(item["value"], set()).add(item["better"])
    assert all(len(found) == 1 for found in directions.values())


def test_metric_aliases():
    """
    別名は表の値ではなく, 読み替えた先は表の値. 名前は読み替えた先と同じ
    """
    values = {item["value"] for item in METRICS}
    for alias, metric in METRIC_ALIASES.items():
        assert alias not in values
        assert metric in values
        assert METRIC_NAMES[alias] == METRIC_NAMES[metric]


@pytest.mark.parametrize(("answers", "note"), [
    # 分類は交差エントロピーの行
    ({"role": "predict", "target__kind": "column",
      "task": "classification"},
     "交差エントロピー。予測した確率と正解のずれで、正解のクラスに付けた"
     "確率が低いほど大きくなります。"),
    # 方策は報酬の和の平均の符号を反転した値の行
    ({"role": "effect", "autonomous": True},
     "学習で小さくしていく値。評価では、エピソードの報酬の和の平均の符号を"
     "反転した値を記録します。"),
    # 他の役割の loss の行
    ({"role": "group"},
     "学習で小さくしていく値。何を数えるかは役割とモデルで決まります。"),
    # 方策かを答えていないと 2 つの行が合うので, どの行にも当てはまる文
    ({"role": "effect"}, METRIC_SHARED_NOTES["loss"]),
    # 合う行が無い (回帰の loss) ときも, どの行にも当てはまる文
    ({"role": "predict", "target__kind": "column", "task": "regression"},
     METRIC_SHARED_NOTES["loss"]),
    # 役割を答えていないときも同じ
    ({}, METRIC_SHARED_NOTES["loss"]),
])
def test_loss_note_follows_problem(answers, note):
    """
    loss の意味の文は, 問題の設定に合う行から引く
    """
    assert metric_note("loss", problem_of(**answers)) == note


def test_metric_note_without_problem():
    """
    問題の設定が無ければ, どの行にも当てはまる文を返す. 別名は読み替えた
    先の文. 表に無い指標とその他は None
    """
    assert metric_note("loss") == METRIC_SHARED_NOTES["loss"]
    accuracy = next(item["note"] for item in METRICS
                    if item["value"] == "accuracy")
    assert metric_note("accuracy") == accuracy
    assert metric_note("acc") == accuracy
    assert metric_note("f1") is None
    assert metric_note("other") is None


def test_single_row_note_ignores_problem():
    """
    行が 1 つの値は, 問題の設定に合わなくてもその行の文を返す (学習の
    記録には問題の設定で選んでいない指標も並ぶため)
    """
    iou = next(item["note"] for item in METRICS if item["value"] == "iou")
    problem = problem_of(role="group")
    assert metric_note("iou", problem) == iou


def test_chained_problem_does_not_pick_part():
    """
    段が 2 つ以上の問題を丸ごと渡すと行を選ばず, どの行にも当てはまる文を
    返す. 段を part_problem で取り出して渡すと, その段に合う行の文
    """
    classification = problem_of(role="predict", target__kind="column",
                                task="classification")
    chained = add_part(classification, "後の段")
    assert metric_note("loss", chained) == METRIC_SHARED_NOTES["loss"]
    first = part_problem(chained, 0)
    assert metric_note("loss", first) == metric_note("loss",
                                                     classification)
    assert metric_note("loss", first) != METRIC_SHARED_NOTES["loss"]


# テンプレートは書かず, ML-Inference の検索の推論パッケージの評価だけが書く指標
INFERENCE_ONLY = ("ndcg_at_k",)

# テンプレートが better を持たない判定の表にだけ参考として書く指標 (文の出力の部品の
# WER と, 数値の配列の部品の相対 L2 誤差)
TRIVIAL_ONLY = ("wer", "relative_l2")


def test_extra_better_matches_skeletons() -> None:
    """
    選べない指標の向きが, 全ての指標にあり, テンプレートが評価に書く向きと同じ
    ことを確かめる関数

    Returns
    ----------
    None
    """
    assert set(METRIC_EXTRA_BETTER) == set(METRIC_EXTRA_NOTES)
    # テンプレートは向きの辞書を書き出すスクリプトの文に持つので, その文から探す
    source = Path(__file__).parents[1] / "src" / "ml_quest"
    skeletons = "".join(path.read_text(encoding="utf-8")
                        for path in source.glob("*_skeleton.py"))
    for metric, better in METRIC_EXTRA_BETTER.items():
        other = "lower" if better == "higher" else "higher"
        assert f'"{metric}": "{other}"' not in skeletons
        # ML-Inference の検索の推論パッケージだけが評価に書く指標と,
        # 判定の表にだけ書く指標
        if metric in INFERENCE_ONLY or metric in TRIVIAL_ONLY:
            continue
        assert f'"{metric}": "{better}"' in skeletons


@pytest.mark.parametrize(("metric", "better"), [
    ("accuracy", "higher"), ("acc", "higher"), ("loss", "lower"),
    ("mae", "lower"), ("qini", "higher"), ("ari", "higher"),
    ("ndcg_at_k", "higher"), ("order_cost", "lower"), ("wer", "lower"),
    ("other", None),
    ("f1", None),
])
def test_metric_better(metric: str, better: Any) -> None:
    """
    指標の向きを, 選べる指標の行, 別名, 選べない指標の表から返し, 表に無い
    値と other は None を返すことを確かめる関数

    Parameters
    ----------
    metric: str
        指標の値
    better: Any
        期待する向き

    Returns
    ----------
    None
    """
    assert metric_better(metric) == better


def test_order_cost_is_not_a_choice() -> None:
    """
    order_cost は, 名前, 向き, 意味の文を持つが, 問題の設定で選ぶ指標の
    選択肢には無いことを確認する関数

    Returns
    ----------
    None
    """
    assert METRIC_NAMES["order_cost"] == "発注の損"
    assert metric_note("order_cost") == METRIC_EXTRA_NOTES["order_cost"]
    assert all(item["value"] != "order_cost" for item in METRICS)
