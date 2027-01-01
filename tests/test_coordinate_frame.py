"""
座標を当てる課題で座標系 (target.frame) を問い, 入れたデータの種類で
選択肢を絞り, 合わない答えを確認でエラーにすることを確認するテスト

予測を入力に重ねて見る画面と, 位置の指標の単位が, 座標系を推し量らず
に問題の設定から読めることを確かめる
"""

from typing import Any

import pytest

from ml_quest import (
    COORDINATE_FRAME_NAMES, COORDINATE_FRAMES, PART, answer, check,
    new_problem, questions
)
from ml_quest.check import is_exportable
from ml_quest.problem import set_value

# 座標系の問いの場所
FRAME = f"{PART}.target.frame"


def problem_of(**answers: Any) -> dict:
    """
    機械学習を使うと答え, 段の中の答えを入れた問題の設定を作る関数

    Parameters
    ----------
    **answers: Any
        段の中の項目の場所 (. は __ で書く) と答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("座標系"), "ml.use", True)
    for key, value in answers.items():
        problem = answer(problem, f"{PART}.{key.replace('__', '.')}", value)

    return problem


def frame_question(problem: dict) -> Any:
    """
    今の答えで出る座標系の問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    question: Any
        座標系の問い (出なければ None)
    """
    question = next((item for item in questions(problem)
                     if item["id"] == FRAME and item["applies"]), None)

    return question


def with_loader(problem: dict, loader: str) -> dict:
    """
    読み込みの名前だけを入れた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    loader: str
        読み込みの名前 (data.loader)

    Returns
    ----------
    loaded: dict
        読み込みの名前を入れた問題の設定
    """
    loaded = dict(problem)
    set_value(loaded, "data.loader", loader)

    return loaded


def test_names_match_choices() -> None:
    """
    選択肢の値が名前の表と同じ並びで, 選択肢の文が名前で始まることを
    確かめる関数

    Returns
    ----------
    None
    """
    assert [item["value"] for item in COORDINATE_FRAMES] == list(
        COORDINATE_FRAME_NAMES
    )
    for item in COORDINATE_FRAMES:
        assert item["label"].startswith(COORDINATE_FRAME_NAMES[item["value"]])


def test_asked_for_position_target() -> None:
    """
    正解の種類が座標なら, 必須の問いとして出ることを確かめる関数

    Returns
    ----------
    None
    """
    question = frame_question(problem_of(role="predict",
                                         target__kind="position"))
    assert question is not None and question["required"]
    assert [item["value"] for item in question["choices"]] == list(
        COORDINATE_FRAME_NAMES
    )


def test_asked_for_move_decision() -> None:
    """
    表の列の回帰では, 行動の型が位置を決めて動かすときだけ出ることを
    確かめる関数

    Returns
    ----------
    None
    """
    problem = problem_of(role="predict", target__kind="column",
                         task="regression")
    assert frame_question(problem) is None
    moved = answer(problem, "action.decision",
                   {"type": "move", "tolerance": 0.02, "failure_cost": 1})
    assert frame_question(moved) is not None


@pytest.mark.parametrize("answers", [
    {"role": "predict", "target__kind": "mask"},
    {"role": "predict", "target__kind": "column", "task": "classification"},
    {"role": "generate"},
])
def test_not_asked_otherwise(answers: dict) -> None:
    """
    座標を当てない課題では出ないことを確かめる関数

    Parameters
    ----------
    answers: dict
        段の中の答え

    Returns
    ----------
    None
    """
    assert frame_question(problem_of(**answers)) is None


@pytest.mark.parametrize(("loader", "values"), [
    ("csv", ["pixel", "normalized", "robot", "pointcloud"]),
    ("capture", ["pixel", "normalized", "robot", "pointcloud"]),
    ("pointcloud", ["robot", "pointcloud"]),
    ("image_folder", ["pixel", "normalized", "robot"]),
])
def test_choices_follow_input(loader: str, values: list) -> None:
    """
    選択肢を入れたデータの種類で絞ることを確かめる関数 (画像か点群を直
    に入れたときだけ絞る. 表は座標を列に持ちうるので全て, 多視点の撮影は
    画像と点群の両方になるので全て)

    Parameters
    ----------
    loader: str
        読み込みの名前
    values: list
        期待する選択肢の値

    Returns
    ----------
    None
    """
    problem = with_loader(problem_of(role="predict",
                                     target__kind="position"), loader)
    question = frame_question(problem)
    assert [item["value"] for item in question["choices"]] == values


def test_unfit_frame_is_error() -> None:
    """
    入れたデータに合わない系を答えた問題の設定は, 確認がエラーを出す
    ことを確かめる関数

    Returns
    ----------
    None
    """
    problem = problem_of(role="predict", target__kind="position",
                         target__frame="pixel")
    assert not [item for item in check(problem) if item["id"] == FRAME]
    found = [item for item in check(with_loader(problem, "pointcloud"))
             if item["id"] == FRAME]
    assert [item["level"] for item in found] == ["error"]
    assert COORDINATE_FRAME_NAMES["pixel"] in found[0]["message"]
    assert "では選べません" in found[0]["message"]


def test_missing_frame_is_exportable_error() -> None:
    """
    座標系を答えていなければ確認が error を出し, その error はテンプレートを
    組める (「それでも書き出す」で書き出せる) ことを確かめる関数

    Returns
    ----------
    None
    """
    problem = problem_of(role="predict", target__kind="position")
    found = [item for item in check(problem) if item["id"] == FRAME]
    assert [item["level"] for item in found] == ["error"]
    assert is_exportable(FRAME)
