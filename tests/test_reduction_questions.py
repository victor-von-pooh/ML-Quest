from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from ml_quest import (
    WITHOUT_LEARNING, add_part, answer, attach_data, example_problem,
    item_questions, known_problems, new_problem, questions, shown_reduction,
    with_reduction
)
from ml_quest.known_kinds import KIND_ANSWERS
from ml_quest.problem import set_value
from ml_quest.questions import BY_ID, PART
from ml_quest.reduction_questions import ITEM_OF

# 表のほかに要る列の名前
COLUMNS = {
    "言語モデルの選好の学習": {"question": "a", "chosen": "b", "rejected": "c"},
    "言語モデルの継続事前学習": {"first": "a", "second": "b"},
}


def reduced(kinds: list[str]) -> dict:
    """
    文を全て書いた 6 項目を返す関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    reduction: dict
        6 項目
    """
    reduction = {
        "solved": {"text": "無駄が減る"},
        "problems": [{"kind": kind} for kind in kinds],
        "data": {"text": "手元の表を使う"},
        "use": {"text": "担当が毎朝決める"},
        "check": {"text": "今のやり方より良い"},
    }

    return reduction


def table_problem(kind: str, folder: Path) -> dict:
    """
    何の問題かを書いて, 小さい表を入れた問題の設定を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    folder: Path
        表を書くフォルダ

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # データを読むには ML-EDA が要る
    pytest.importorskip("ml_eda")
    columns = COLUMNS.get(kind, {"question": "a", "answer": "b"})
    table = pd.DataFrame({name: [f"{word} {row} の文" for row in range(40)]
                          for name, word in columns.items()})
    table["day"] = pd.date_range("2026-01-01", periods=40).astype(str)
    table["sales"] = range(40)
    table.to_csv(folder / "table.csv", index=False)
    problem = with_reduction(new_problem("確認"), reduced([kind]))
    problem = attach_data(problem, str(folder / "table.csv"))

    return problem


def states(problem: dict, state: str) -> list[str]:
    """
    その状態の問いの識別子を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    state: str
        状態

    Returns
    ----------
    keys: list[str]
        識別子の並び
    """
    keys = [item["id"] for item in item_questions(problem)
            if item["state"] == state]

    return keys


def test_every_known_kind_is_offered() -> None:
    """
    段の答えを決められる問題が, 全て候補にあって, 説明と要るデータを持つかの確認

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    offered = {item["name"]: item for group in known_problems()
               for item in group["problems"]}
    assert set(KIND_ANSWERS) <= set(offered)
    assert all(item["text"] for item in offered.values())
    assert [name for name, item in offered.items()
            if item["data"] is None] == [WITHOUT_LEARNING]


def test_every_placed_key_is_question() -> None:
    """
    項目に置いた場所が, 全て問いの識別子かの確認

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段に分けた問題だけの問いは BY_ID に無い
    chained = {f"{PART}.from", f"{PART}.uses", "action.part"}
    assert set(ITEM_OF) - chained <= set(BY_ID)


@pytest.mark.parametrize("kind", [
    item["name"] for group in known_problems() for item in group["problems"]
])
def test_needed_answers_are_never_hidden(kind: str, tmp_path: Path) -> None:
    """
    名前とデータだけを入れた問題で, 答えが要るのに画面に出ない問いが無いかの確認

    Parameters
    ----------
    kind: str
        何の問題かの名前
    tmp_path: Path
        pytest が作る一時フォルダ

    Returns
    ----------
    None
    """
    problem = table_problem(kind, tmp_path)
    needed = {item["id"] for item in questions(problem)
              if item["applies"] and item["required"]
              and not item["answered"]}
    assert needed <= set(states(problem, "needed"))


@pytest.mark.parametrize("kind,needed", [
    ("回帰", [f"{PART}.target.column", "information.known"]),
    ("言語モデルの追加学習", []),
    ("言語モデルの選好の学習", []),
    # 文の列が 2 つあると, どれを読ませるかが決まらない
    ("言語モデルの継続事前学習", [f"{PART}.compose.reply"]),
])
def test_only_open_values_are_needed(
    kind: str, needed: list[str], tmp_path: Path
) -> None:
    """
    何の問題かとデータから決まらない値だけを聞くかの確認

    Parameters
    ----------
    kind: str
        何の問題かの名前
    needed: list[str]
        答えが要る問いの識別子
    tmp_path: Path
        pytest が作る一時フォルダ

    Returns
    ----------
    None
    """
    problem = table_problem(kind, tmp_path)
    assert states(problem, "needed") == needed
    # 6 項目の文に書くことは聞かない
    shown = {item["id"] for item in item_questions(problem)}
    assert not shown & {"issue.pain", "ml.use", f"{PART}.role",
                        f"{PART}.compose.names", "verification.success"}


@pytest.mark.parametrize("kinds,needed", [
    ([], ["data.source"]),
    (["回帰"], ["data.source"]),
    (["画像の変換"], ["data.source"]),
    (["特徴抽出", "クラスタリング"], ["data.source"]),
    ([WITHOUT_LEARNING], []),
])
def test_data_is_asked_before_columns(
    kinds: list[str], needed: list[str]
) -> None:
    """
    データを入れるまでは, 列を選ぶ問いを出さずにデータを求めるかの確認

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び
    needed: list[str]
        答えが要る問いの識別子

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("確認"), reduced(kinds)) if kinds else (
        new_problem("確認"))
    assert states(problem, "needed") == needed


def test_assumed_value_points_to_its_question(tmp_path: Path) -> None:
    """
    仮に決めたことの文から, それを変える問いを引けるかの確認

    Parameters
    ----------
    tmp_path: Path
        pytest が作る一時フォルダ

    Returns
    ----------
    None
    """
    problem = table_problem("回帰", tmp_path)
    assumed = {item["key"]: item["id"] for item in item_questions(problem)
               if item["state"] == "assumed"}
    assert assumed == {
        f"{PART}.method": f"{PART}.method",
        "action.decision.type": "action.decision",
        f"{PART}.evaluation.metric": f"{PART}.evaluation.metric",
    }


@pytest.mark.parametrize("key,value", [
    (f"{PART}.target.column", "sales"), ("information.known", ["day"]),
])
def test_answered_value_can_be_changed(
    key: str, value: Any, tmp_path: Path
) -> None:
    """
    答えた問いが, 答えてあるものとして残るかの確認

    Parameters
    ----------
    key: str
        問いの識別子
    value: Any
        答え
    tmp_path: Path
        pytest が作る一時フォルダ

    Returns
    ----------
    None
    """
    problem = answer(table_problem("回帰", tmp_path), key, value)
    assert key in states(problem, "set")


@pytest.mark.parametrize("line,state", [(None, "needed"), ("5 件", "set")])
def test_open_limit_of_old_problem_can_be_answered(
    line: Any, state: str
) -> None:
    """
    前の画面で書いたガードレール指標のしきい値が, 空か数でなければ, 直す問いを出す
    かの確認

    Parameters
    ----------
    line: Any
        しきい値の答え
    state: str
        問いの状態

    Returns
    ----------
    None
    """
    problem = example_problem("解約の引き止め")
    set_value(problem, "issue.guard.line", line)
    written = with_reduction(problem, shown_reduction(problem) or {})
    placed = {item["id"]: item for item in item_questions(written)}
    assert placed["issue.guard.line"] == {
        "id": "issue.guard.line", "item": "solved", "state": state}


def test_note_with_key_written_by_hand_is_not_question(
    tmp_path: Path
) -> None:
    """
    手で書いた仮に決めたことに key があっても, 答えが要る問いを隠さないかの確認

    Parameters
    ----------
    tmp_path: Path
        pytest が作る一時フォルダ

    Returns
    ----------
    None
    """
    problem = table_problem("回帰", tmp_path)
    problem["reduction"]["assumed"] = [
        {"text": "メモ", "key": "information.known"}]
    assert "information.known" in states(problem, "needed")


@pytest.mark.parametrize("chained", [False, True])
def test_problem_without_reduction_is_placed(chained: bool) -> None:
    """
    6 項目を書く前に作った問題でも, 段ごとの答えを項目に分けて出すかの確認

    Parameters
    ----------
    chained: bool
        段を足すか

    Returns
    ----------
    None
    """
    problem = example_problem("総菜を作る量")
    if chained:
        problem = add_part(problem, "前の予測")
    placed = {item["id"]: item for item in item_questions(problem)}
    head = "ml.parts.0." if chained else ""
    assert placed[f"{PART}.target.column"]["state"] == "set"
    assert placed[f"{head}information.known"]["item"] == "data"
    # 仮に決めたことの文は最後の段の値から作るので, 場所も最後の段
    keys = [item["key"] for item in placed.values()
            if item["state"] == "assumed"]
    last = "ml.parts.1." if chained else "ml.parts.0."
    assert all(key.startswith((last, "action.")) for key in keys)
