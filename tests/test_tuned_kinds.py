"""
言語モデルを調整する課題が, 名前とデータだけで進むことを確かめるテスト
"""
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest

from ml_quest import (
    answer, attach_data, check, get_value, make_project, new_problem,
    reduction_of, reread_data, skeleton_type, stale_reading, with_reduction
)
from ml_quest.problem import worded
from ml_quest.questions import (
    ASKING, BASE_MODEL, BY_ID, PART, REFUSED, REPLY, REPLY_TITLES,
    TEACHER_MODEL
)

from test_reduction_values import errors, reduced

pytest.importorskip("ml_eda")

# 表の行の数と, 表に入れる列の中身
ROWS = range(40)
ASKED = [f"{row} の次の数は何ですか" for row in ROWS]
TOLD = [f"{row} の次は {row + 1} という数です" for row in ROWS]
WRONG = [f"{row} の次の数は分かりません" for row in ROWS]


def spoken(asked: Optional[str], told: str) -> list[dict]:
    """
    1 往復の会話を作る関数

    Parameters
    ----------
    asked: Optional[str]
        user の発言 (答えだけの会話なら None)
    told: str
        assistant の発言

    Returns
    ----------
    talk: list[dict]
        発言の並び
    """
    talk = [{"role": role, "content": text} for role, text in (
        ("user", asked), ("assistant", told)) if text is not None]

    return talk


def named_problem(kind: str, folder: Path, **columns: list) -> dict:
    """
    名前と表だけを入れた問題を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    folder: Path
        表を置くフォルダ
    columns: list
        表の列

    Returns
    ----------
    problem: dict
        問題の設定
    """
    source = folder / "table.jsonl"
    pd.DataFrame(columns).to_json(source, orient="records", lines=True,
                                  force_ascii=False)
    problem = with_reduction(new_problem("例"), reduced([kind]))
    problem = attach_data(problem, source)

    return problem


def chosen_of(problem: dict) -> dict[str, Any]:
    """
    式に入れる列の答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    chosen: dict[str, Any]
        問いの識別子の終わりから答え (空の問いは除く)
    """
    chosen = {key.split(".")[-1]: get_value(problem, key)
              for key in (ASKING, REPLY, REFUSED)
              if get_value(problem, key) is not None}

    return chosen


@pytest.mark.parametrize("kind, columns, chosen, line", [
    ("言語モデルの追加学習", {"question": ASKED, "answer": TOLD},
     {"asking": ["question"], "reply": "answer"},
     "qa: 文 question に続けて answer"),
    # 読ませる列が 2 つあれば, どちらも使う
    ("LLM のファインチューニング",
     {"instruction": ASKED, "input": WRONG, "output": TOLD},
     {"asking": ["instruction", "input"], "reply": "output"},
     "qa: 文 instruction, input に続けて output"),
    # 1 つの列だけ名前から決まれば, 残りの列に決まる
    ("言語モデルの追加学習", {"質問": ASKED, "文面": TOLD},
     {"asking": ["質問"], "reply": "文面"}, "qa: 文 質問 に続けて 文面"),
    ("言語モデルの追加学習",
     {"number": [*ROWS],
      "messages": [*map(spoken, ASKED, TOLD)]},
     {"reply": "messages"}, "qa: 会話 messages"),
    ("言語モデルの選好の学習",
     {"prompt": ASKED, "chosen": TOLD, "rejected": WRONG},
     {"asking": ["prompt"], "reply": "chosen", "refused": "rejected"},
     "bad: 文 prompt に続けて rejected"),
    # 答えの列が途中からの会話なら, 前の発言の列とつなぐ
    ("LLM の DPO",
     {"prompt": ASKED, "chosen": [spoken(None, text) for text in TOLD],
      "rejected": [spoken(None, text) for text in WRONG]},
     {"asking": ["prompt"], "reply": "chosen", "refused": "rejected"},
     "good: 会話 prompt に続けて chosen"),
    # 選ばれなかった答えだけが途中からの会話なら, そちらだけを前の発言とつなぐ
    ("言語モデルの選好の学習",
     {"prompt": ASKED, "chosen": [*map(spoken, ASKED, TOLD)],
      "rejected": [spoken(None, text) for text in WRONG]},
     {"asking": ["prompt"], "reply": "chosen", "refused": "rejected"},
     "bad: 会話 prompt に続けて rejected"),
    ("言語モデルの継続事前学習", {"text": TOLD}, {"reply": "text"},
     "doc: 文 text"),
    ("言語モデルの継続事前学習", {"context_id": [f"d-{row}" for row in ROWS],
                     "記事": TOLD}, {"reply": "記事"}, "doc: 文 記事"),
    # 数の答えも文として学べる. 文の列が別にあっても, 名前の合う方を使う
    ("言語モデルの追加学習",
     {"question": ASKED, "answer": [*ROWS], "memo": WRONG},
     {"asking": ["question"], "reply": "answer"},
     "qa: 文 question に続けて answer"),
    # 会話の履歴の列より, 答えの名前の列が先
    ("言語モデルの追加学習",
     {"question": ASKED, "history": [*map(spoken, ASKED, WRONG)],
      "answer": TOLD}, {"asking": ["question"], "reply": "answer"},
     "qa: 文 question に続けて answer"),
    ("言語モデルの追加学習",
     {"input_id": [f"d-{row}" for row in ROWS], "userInput": ASKED,
      "final_answer": TOLD},
     {"asking": ["userInput"], "reply": "final_answer"},
     "qa: 文 userInput に続けて final_answer"),
    # 使う人や別のモデルの答えでなく, 正解の方を使う
    ("言語モデルの追加学習",
     {"question": ASKED, "user_answer": WRONG, "正答": TOLD},
     {"asking": ["question"], "reply": "正答"}, "qa: 文 question に続けて 正答"),
    ("言語モデルの蒸留", {"question": ASKED, "answer": TOLD},
     {"asking": ["question"], "reply": "answer"},
     "qa: 文 question に続けて answer"),
])
def test_columns_follow_names(
    kind: str, columns: dict, chosen: dict, line: str, tmp_path: Path
) -> None:
    """
    名前と表だけで, 使う列が決まって式に入り, 書き出せることを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    columns: dict
        表の列
    chosen: dict
        決まる列
    line: str
        式に入る行
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem(kind, tmp_path, **columns)
    assert chosen_of(problem) == chosen
    assert line in get_value(problem, f"{PART}.compose.names").split("\n")
    assert check(problem) == [] and skeleton_type(problem) == "compose"
    make_project(problem, tmp_path / "project")
    assert (tmp_path / "project/train.py").exists()

    # データを先に入れても, 同じ式になる
    other = with_reduction(attach_data(
        new_problem("例"), tmp_path / "table.jsonl"), reduced([kind]))
    if stale_reading(other):
        other = reread_data(other)
    place = f"{PART}.compose"
    assert get_value(other, place) == get_value(problem, place)


def test_undecided_columns_are_asked(tmp_path: Path) -> None:
    """
    列の名前から決まらなければ聞き, 答えの列に答えると, 残った列を読ませる列にすること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("言語モデルの追加学習", tmp_path, 依頼=ASKED, 文面=TOLD)
    title = REPLY_TITLES["answers"]
    assert [item["message"] for item in check(problem)] == [
        f"「{title}」に答えてください。"]
    problem = answer(problem, REPLY, "文面")
    assert get_value(problem, ASKING) == ["依頼"] and errors(problem) == []

    # 同じ列は 2 つの問いに選べない
    told = check(answer(problem, ASKING, ["依頼", "文面"]))
    assert len(told) == 1 and "別の列を選んでください" in told[0]["message"]

    # 答えの列を空にすれば, 式も空に戻る
    emptied = answer(problem, REPLY, None)
    assert get_value(emptied, REPLY) is None and errors(emptied)
    assert get_value(emptied, f"{PART}.compose.names") is None


@pytest.mark.parametrize("kind, columns, key", [
    ("言語モデルの追加学習", ("question", "wrong_answer", "correct"), REPLY),
    ("言語モデルの追加学習", ("question", "answer_type", "解説"), REPLY),
    # 番号の付いた名前でも, 答えの列なら除かない
    ("言語モデルの追加学習", ("問題", "選択肢", "正解番号"), REPLY),
    ("言語モデルの追加学習", ("question", "choices", "correct_option_id"), REPLY),
    # 正解に見える列が 2 つあれば, どちらかを聞く
    ("言語モデルの追加学習", ("question", "answer", "ground_truth"), REPLY),
    ("言語モデルの追加学習", ("question", "model_answer", "解説"), REPLY),
    ("言語モデルの継続事前学習", ("title", "text_id", "summary"), REPLY),
    ("言語モデルの選好の学習", ("prompt", "not_chosen", "rejected"), REPLY),
])
def test_unsure_names_are_asked(
    kind: str, columns: tuple, key: str, tmp_path: Path
) -> None:
    """
    よく使われる名前に, 意味の変わる言葉が付いた列は, 選ばずに聞くことを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    columns: tuple
        表の列の名前
    key: str
        聞く問いの識別子
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem(kind, tmp_path, **{
        name: texts for name, texts in zip(columns, (ASKED, WRONG, TOLD))})
    title = worded(problem, BY_ID[key])["title"]
    assert get_value(problem, key) is None
    assert [item["message"] for item in check(problem)] == [
        f"「{title}」に答えてください。"]


@pytest.mark.parametrize("kind, columns, answers, told", [
    ("言語モデルの選好の学習", {"prompt": ASKED, "chosen": TOLD, "rejected": WRONG},
     {REFUSED: "chosen"}, "選ばれなかった答えには、別の列を"),
    ("言語モデルの選好の学習",
     {"prompt": ASKED, "chosen": TOLD,
      "rejected": [spoken(None, text) for text in WRONG]}, {},
     "どちらも会話か、どちらも文の列"),
    ("言語モデルの追加学習",
     {"messages": [*map(spoken, ASKED, TOLD)], "answer": TOLD},
     {REPLY: "answer", ASKING: ["messages"]},
     "文の列の answer の前に読ませることができません"),
])
def test_mismatched_columns_are_told(
    kind: str, columns: dict, answers: dict, told: str, tmp_path: Path
) -> None:
    """
    つなげられない列を選ぶと, 式の言葉でなく, 列の選び方で伝えることを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    columns: dict
        表の列
    answers: dict
        問いの識別子から, 選ぶ列
    told: str
        伝える文の一部
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem(kind, tmp_path, **columns)
    for key, value in answers.items():
        problem = answer(problem, key, value)
    messages = [item["message"] for item in check(problem)]
    assert len(messages) == 1 and told in messages[0]


def test_column_names_do_not_clash(tmp_path: Path) -> None:
    """
    式の中で決めた名前と同じ名前の列があっても, 書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("言語モデルの選好の学習", tmp_path, prompt=ASKED,
                            good=TOLD, bad=WRONG)
    for key, column in ((REPLY, "good"), (REFUSED, "bad")):
        problem = answer(problem, key, column)
    lines = get_value(problem, f"{PART}.compose.names").split("\n")
    assert "good_2: 文 prompt に続けて good" in lines
    assert check(problem) == []
    make_project(problem, tmp_path / "project")


def test_preference_is_not_guessed(tmp_path: Path) -> None:
    """
    選ばれた答えと選ばれなかった答えは, 名前から分からなければ必ず聞くことを確かめる関
    数 (取り違えると, 逆を学ぶため)

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("言語モデルの選好の学習", tmp_path, question=ASKED,
                            first=TOLD, second=WRONG)
    assert chosen_of(problem) == {"asking": ["question"]}
    for key, column in ((REPLY, "first"), (REFUSED, "second")):
        title = worded(problem, BY_ID[key])["title"]
        assert [item["message"] for item in check(problem)] == [
            f"「{title}」に答えてください。"]
        problem = answer(problem, key, column)
    assert check(problem) == []


@pytest.mark.parametrize("kind, columns", [
    ("言語モデルの追加学習", {"text": TOLD}),
    ("言語モデルの選好の学習", {"question": ASKED, "answer": TOLD}),
])
def test_lacking_columns_are_told(
    kind: str, columns: dict, tmp_path: Path
) -> None:
    """
    列が足りない表では, 答えられない問いを出さず, 要るデータを伝えることを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    columns: dict
        表の列
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    told = check(named_problem(kind, tmp_path, **columns))
    assert len(told) == 1 and "入れたデータからは作れません" in told[0]["message"]


def test_choices_are_shown_and_changed(tmp_path: Path) -> None:
    """
    使う列, 使わない列, 元のモデルを仮に決めたこととして見せ, モデルを替えると式も替わ
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("言語モデルの蒸留", tmp_path, question=ASKED,
                            memo=WRONG, answer=TOLD)
    for key, name in ((BASE_MODEL, "owner/small"),
                      (TEACHER_MODEL, "owner/large")):
        with pytest.raises(ValueError, match="持ち主/名前"):
            answer(problem, key, "名前だけ")
        problem = answer(problem, key, name)
    lines = get_value(problem, f"{PART}.compose.names")
    assert "student: 学習済みのモデル owner/small, LoRA 8" in lines
    assert "teacher: 学習済みのモデル owner/large, 固定" in lines
    told = " ".join(entry["text"]
                    for entry in reduction_of(problem)["assumed"])
    assert "question に続けて、answer を" in told
    assert "memo は学習に使わない" in told
    assert "owner/small" in told and "owner/large" in told

    # 見せた文をそのまま保存しても, 使う人の文にはならない
    shown = reduction_of(problem)
    for entry in shown["assumed"]:
        entry.pop("key", None)
    saved = with_reduction(problem, shown)
    assert reduction_of(saved) == reduction_of(problem)


def test_rewritten_kind_drops_old_columns(tmp_path: Path) -> None:
    """
    何を学ぶかを書き直すと, 意味の違う列の答えは残らず, 式が作り直されることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("言語モデルの追加学習", tmp_path, question=ASKED,
                            answer=TOLD, rejected=WRONG)
    problem = with_reduction(problem, reduced(["言語モデルの蒸留"]))
    assert get_value(problem, REPLY) == "answer" and check(problem) == []
    problem = with_reduction(problem, reduced(["言語モデルの選好の学習"]))
    assert get_value(problem, REPLY) is None
    assert get_value(problem, REFUSED) == "rejected"
    problem = with_reduction(problem, reduced(["言語モデルの追加学習"]))
    assert get_value(problem, REPLY) == "answer" and check(problem) == []


def test_new_table_replaces_columns(tmp_path: Path) -> None:
    """
    列の違う表に入れ替えると, 新しい表の列で式が作り直されることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("言語モデルの追加学習", tmp_path, question=ASKED,
                            answer=TOLD)
    pd.DataFrame({"prompt": ASKED, "response": TOLD}).to_csv(
        tmp_path / "other.csv", index=False)
    problem = attach_data(problem, tmp_path / "other.csv")
    assert chosen_of(problem) == {"asking": ["prompt"], "reply": "response"}
    assert check(problem) == []
