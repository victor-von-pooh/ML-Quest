"""
データを読む式の例に, データを入れる前と後で何を伝えるかを確認するテスト
"""

from pathlib import Path

import pandas as pd
import pytest

from ml_quest import (
    COMPOSE, add_part, answer, attach_data, check, new_problem, questions
)
from ml_quest.compose_drafts import example_of
from ml_quest.compose_role import compose_faults
from ml_quest.questions import PART

# データが要る例の名前から, 入れるデータの名前
MOVED = ["位置", "回", "速さ"]
WAITING = {
    "answers": ["question", "answer"],
    "preference": ["question", "chosen", "rejected"],
    "distill": ["question", "answer"], "texts": ["text"],
    "rewards": [*MOVED, "力", "報酬"], "choices": [*MOVED, "行動", "報酬"],
    "model": [*MOVED, "力"], "world": [*MOVED, "力"],
    "imitation": [*MOVED, "力"],
    "pictures": ["肩の角度", "肩の操作", "image", "肘の角度", "肘の操作"]
}

# データの場所の問いの識別子
SOURCE = "data.source"


def drafted(kind: str, old: str = "", new: str = "") -> dict:
    """
    式の例を入れた, データを入れる前の問題の設定を作る関数

    Parameters
    ----------
    kind: str
        例の名前
    old: str = ""
        例のうち, 書き替える所
    new: str = ""
        書き替えた後の文

    Returns
    ----------
    problem: dict
        問題の設定
    """
    fields = example_of(kind)
    assert any(old in text for text in fields.values())
    problem = new_problem(kind)
    for key, value in (
        ("issue.kind", "build"), ("issue.pain", "決めた形で動かしたい。"),
        ("ml.use", True), (f"{PART}.role", COMPOSE),
        *((f"{PART}.compose.{name}", text.replace(old, new) if old else text)
          for name, text in fields.items())
    ):
        problem = answer(problem, key, value)

    return problem


def told_of(problem: dict, *keys: str) -> list[str]:
    """
    式の欄と, データの場所の問いの, 直す所の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    *keys: str
        文を見る問いの識別子の始め

    Returns
    ----------
    told: list[str]
        画面の文
    """
    told = [item["message"] for item in check(problem)
            if item["level"] == "error" and item["id"].startswith(keys)]

    return told


def source_of(problem: dict, key: str = SOURCE) -> dict:
    """
    データの場所の問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str = SOURCE
        問いの識別子

    Returns
    ----------
    question: dict
        questions の結果の 1 つ
    """
    question = next(item for item in questions(problem) if item["id"] == key)

    return question


@pytest.mark.parametrize("kind", WAITING)
def test_draft_only_asks_for_data(kind: str) -> None:
    """
    手を入れていない例は, データを入れる前には直す所が無い. データを入れることだ
    けを, 必ず答える問いとして伝え, 入れると有るかを確かめる名前を挙げる
    """
    problem = drafted(kind)
    listed = f"書いた名前 ({'、'.join(WAITING[kind])}) がデータにあるかを確かめます"
    assert compose_faults(problem) == []
    told = told_of(problem, SOURCE, f"{PART}.compose")
    assert len(told) == 1 and listed in told[0]
    assert told[0].startswith("「手元のデータはどこにありますか」に答えて")
    question = source_of(problem)
    assert question["required"] and not question["answered"]
    assert listed in question["help"] and "あれば" not in question["help"]


@pytest.mark.parametrize("kind", ["plan", "path"])
def test_draft_without_table_does_not_ask(kind: str) -> None:
    """
    表の列を使わない例では, データを入れることを求めない
    """
    problem = drafted(kind)
    assert not source_of(problem)["required"]
    assert told_of(problem, SOURCE, f"{PART}.compose") == []


@pytest.mark.parametrize("kind, old, new, words", [
    ("answers", "qa_labels", "qa_lables", "近い名前: qa_labels"),
    ("preference", "base: policy", "base: polcy", "polcy というモデル"),
    ("rewards", "P(今) - 力", "P(今X) - 力", "今X という名前がありません"),
    ("rewards", "P: モデル 2", "P: モデル 3", "「P: モデル 2 -> 1」のように"),
    ("rewards", "mse(Q(今, 力)", "mse((Q(今, 力)", "括弧「)」が 1 つ足りません")
])
def test_mistake_is_told_before_data(
    kind: str, old: str, new: str, words: str
) -> None:
    """
    列の名前のほかの書き間違いは, データを入れる前にも直す所として伝える
    """
    told = told_of(drafted(kind, old, new), f"{PART}.compose")
    assert told and all(words in text for text in told)


def test_own_formula_with_image_needs_data() -> None:
    """
    画像を読む自分の式では, データの問いを必ず答える問いにする. 書いた名前が合っ
    ているかは形で変わるので, 直す所は例のときのようには除かない
    """
    problem = drafted("pictures", "P(image, 今)", "2 * P(image, 今)")
    question = source_of(problem)
    assert question["required"] and "があるかを" not in question["help"]
    told = told_of(problem, SOURCE)
    assert told == ["「手元のデータはどこにありますか」に答えてください。"]
    assert "先にデータを入れてください" in told_of(
        problem, f"{PART}.compose"
    )[0]


def test_columns_are_checked_after_data(tmp_path: Path) -> None:
    """
    データを入れると, 書いた列の名前があるかを確かめ, 無い列だけを伝える. データ
    の問いは, 入れた後も必ず答える問いのまま数える
    """
    pytest.importorskip("ml_eda")
    path = tmp_path / "talks.csv"
    pd.DataFrame({
        "question": [f"{index} の次は何ですか" for index in range(30)],
        "reply": [f"{index + 1} です" for index in range(30)]
    }).to_csv(path, index=False)
    problem = drafted("answers")
    for name, value in (("keeps", "model"), ("materials", "text"),
                        ("shapes", "text"), ("clues", "labels")):
        problem = answer(problem, f"{PART}.{name}", [value])
    problem = attach_data(problem, str(path))
    question = source_of(problem)
    assert question["required"] and question["answered"]
    assert "あるかを確かめます" not in question["help"]
    told = told_of(problem, SOURCE, f"{PART}.compose")
    assert len(told) == 1 and "answer という名前がありません。" in told[0]


def test_stage_asks_for_its_own_data() -> None:
    """
    段に分けた課題では, 表の列が要る段のデータの問いだけを求める
    """
    problem = add_part(drafted("path"), "動きを学ぶ")
    fields = {"role": COMPOSE, **{f"compose.{name}": text for name, text
                                  in example_of("world").items()}}
    for name, value in fields.items():
        problem = answer(problem, f"ml.parts.1.{name}", value)
    first, second = (f"ml.parts.{index}.{SOURCE}" for index in range(2))
    assert not source_of(problem, first)["required"]
    assert source_of(problem, second)["required"]
    assert told_of(problem, "ml.parts.1.compose") == []
    told = told_of(problem, second)
    assert len(told) == 1 and "(位置、回、速さ、力)" in told[0]
