"""
指標の意味の文 (METRICS の note) と別名 (METRIC_ALIASES), 問題の設定に
合う意味の文を返す metric_note を確認するテスト

学習・評価と結論の画面が, 問題の設定の画面と同じ表から指標の意味を
読めることを確かめる
"""

from typing import Any

import pytest

from ml_quest import (
    METRIC_ALIASES, METRIC_NAMES, METRIC_SHARED_NOTES, METRICS, PART,
    answer, metric_note, new_problem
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
    その他でない全ての行が意味の文を持ち, 画面の文の句読点 (、。) で書く.
    その他は名前を利用者が書くので意味の文を持たない
    """
    for item in METRICS:
        if item["value"] == "other":
            assert item["note"] is None
            continue
        note = item["note"]
        assert isinstance(note, str) and note.endswith("。"), item["value"]
        assert "," not in note and ". " not in note, item["value"]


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
    assert split == set(METRIC_SHARED_NOTES) == {"loss"}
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
     "予測した確率と正解のずれ (交差エントロピー)。正解のクラスに付けた"
     "確率が低いほど大きくなります。"),
    # 方策は報酬の和の平均の符号を反転した値の行
    ({"role": "effect", "autonomous": True},
     "評価のエピソードの報酬の和の平均の、符号を反転した値。"),
    # 他の役割は検証用の分割の loss の行
    ({"role": "group"},
     "検証用の分割で数えた、学習で小さくしていく値。何を数えるかは役割と"
     "モデルで決まります。"),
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
