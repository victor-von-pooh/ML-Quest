"""
絞る目印の無い選択肢で, 答えとデータの種類を調べるのを省いても, 並ぶ問いが
変わらないことを確認するテスト

選択肢を絞る目印を増やしたときに, 省く条件 (CHOICE_MARKS) への足し忘れも
見つける
"""

import random
from typing import Any
from unittest.mock import Mock

import pytest

from ml_quest import METRICS, answer, example_problem, questions
from ml_quest import problem as problem_module
from ml_quest.examples import EXAMPLES
from ml_quest.problem import choice_fits, input_fits, set_value
from ml_quest.questions import QUESTIONS

# データの読み方 (入れたデータの種類が表, 画像, 音声, 配列, 決まらない)
LOADERS = ("csv", "image_folder", "audio_folder", "array_folder", None)


def changed(problem: dict, seed: random.Random) -> dict:
    """
    選ぶ問いの 1 つに, 乱数で選んだ答えを入れた問題を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    seed: random.Random
        乱数

    Returns
    ----------
    after: dict
        答えを入れた問題
    """
    # 選択肢から選ぶ問い (欄に書き込む問いは除く) から 1 つ
    question = seed.choice(
        [item for item in questions(problem) if item.get("choices")
         and item["kind"] in ("choice", "choices")]
    )
    value: Any = seed.choice(question["choices"])["value"]
    after = answer(problem, question["id"],
                   [value] if question["kind"] == "choices" else value)

    return after


@pytest.mark.parametrize("name", EXAMPLES)
def test_shortcut_keeps_questions(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    答えとデータの読み方を変えていっても, 省いたときと省かないときで同じ
    問いと選択肢が並ぶことを確認する関数

    Parameters
    ----------
    name: str
        見本の問題の名前
    monkeypatch: pytest.MonkeyPatch
        関数を差し替える道具

    Returns
    ----------
    None
    """
    seed = random.Random(name)
    problem = example_problem(name)
    for step in range(20):
        # 4 回に 1 回は, データの読み方も変える
        if step % 4 == 0:
            set_value(problem, "data.loader", seed.choice(LOADERS))
        shown = questions(problem)
        # どの選択肢も持つ項目を目印にして, 省かずに並べた問い
        with monkeypatch.context() as patch:
            patch.setattr(problem_module, "CHOICE_MARKS", {"value"})
            expected = questions(problem)

        assert shown == expected
        problem = changed(problem, seed)


def test_plain_choices_do_not_read_problem(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    絞る目印の無い選択肢では答えを調べず, データの種類で絞らない選択肢では
    入れたデータの種類を調べないことを確認する関数 (問いを並べるたびに
    全ての選択肢を見るので, 調べると画面が遅くなるため)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数を差し替える道具

    Returns
    ----------
    None
    """
    # 答えとデータの種類を調べる関数が呼ばれた回数を数える
    answered = Mock(return_value=None)
    asked = Mock(return_value="table")
    monkeypatch.setattr(problem_module, "get_value", answered)
    monkeypatch.setattr(problem_module, "input_kind_of", asked)
    choices = [choice for question in QUESTIONS
               for choice in question.get("choices", [])] + list(METRICS)

    # 条件も目印も無い選択肢
    plain = [item for item in choices
             if not {"when", "roles", "fits", "inputs"} & item.keys()]
    assert plain
    assert all(choice_fits({}, choice) for choice in plain)
    answered.assert_not_called()

    # 答えでは絞っても, データの種類では絞らない選択肢
    free = [item for item in choices if "inputs" not in item]
    assert len(free) > len(plain)
    assert all(input_fits({}, choice) for choice in free)
    asked.assert_not_called()

    # 種類で絞る選択肢では調べる
    assert not input_fits({}, {"value": "a", "inputs": ["image"]})
    asked.assert_called_once()
