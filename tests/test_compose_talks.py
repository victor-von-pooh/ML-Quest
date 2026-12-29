"""
何往復もある会話の列を, 「会話」の行でそのまま学ぶ課題の, 行の読み取りと, 入れ
る式の例と, 使えない会話の伝え方と, 書き出すファイルを確認し, 学習の終わりまで
通すテスト
"""

import ast
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

from ml_quest import (
    answer, attach_data, check, get_value, inspect_data, make_project,
    next_steps, recipe_from, written_columns
)
from ml_quest.compose import read_compose
from ml_quest.compose_language_drafts import draft_of
from ml_quest.compose_role import compose_faults
from ml_quest.support import form_support
from speaking import (
    AGAIN, ANSWERS, CHAT, END, PART, questions_of, save_speaker, spoken,
    tuned, write_dialogues, write_rows, write_talks
)
from test_assembly import load_script
from test_compose_graphs import write_roads
from test_compose_language import POLICY, shaped
from test_compose_training import export_dataset
from test_compose_tuning import TRAINING, bundle_of, results_of, train

# 式で使うものの欄
NAMES = f"{PART}.compose.names"

# 会話の列だけを使う行と式
TALK = f"qa: 会話 messages\n{POLICY}"
LOSS = "a: ce(policy(qa, qa_mask), qa_labels)"

# 学習に使えない会話と, 使えないと伝える文の一部
BROKEN = {
    "tool": ([*spoken("1>", "1"), {"role": "tool", "content": "1"}], "道具"),
    "order": ([*spoken("1>"), *spoken("2>", "2")], "順"),
    "answer": (spoken("1>"), "assistant の発言が無い"),
    "empty": (spoken("1>", " "), "空")
}


def shared(rows: list[dict]) -> list[dict]:
    """
    messages の会話の列を, from と value で書く形にする関数

    Parameters
    ----------
    rows: list[dict]
        messages の列を持つ行

    Returns
    ----------
    changed: list[dict]
        conversations の列を持つ行
    """
    people = {"user": "human", "assistant": "gpt"}
    changed = [
        {"conversations": [{"from": people[item["role"]],
                            "value": item["content"]}
                           for item in row["messages"]]}
        for row in rows
    ]

    return changed


def told_of(problem: dict) -> list[tuple[str, str]]:
    """
    データの画面に出る, 式で使うものの欄の確認を取り出す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    told: list[tuple[str, str]]
        強さ (error, warning, info) と文
    """
    told = [(item["level"], item["message"])
            for item in inspect_data(problem)["findings"]
            if item["id"] == NAMES]

    return told


@pytest.mark.parametrize("body, sequence", [
    ("messages", {"answer": "messages", "scored": "messages_scored"}),
    ("prompt に続けて chosen", {"prompt": "prompt", "answer": "chosen",
                                "scored": "chosen_scored"}),
    ("promptに続けてchosen", {"prompt": "prompt", "answer": "chosen",
                              "scored": "chosen_scored"})
])
def test_talk_line(body: str, sequence: dict) -> None:
    """
    会話の行は, 会話の列を 1 つか, 途中までの列と続きの列の 2 つを読み, 正解に
    する所の印の列を足す
    """
    reading = read_compose(f"qa: 会話 {body}\n{POLICY}", LOSS, None,
                           {"messages": [1], "prompt": [1], "chosen": [1]})
    assert reading.faults == []
    assert reading.sequences == {"qa": sequence}


@pytest.mark.parametrize("line, words", [
    ("qa: 会話", "「に続けて」でつなぎます"),
    ("qa: 会話 prompt, answer", "「に続けて」でつなぎます"),
    ("qa: 会話 talks", "messages"),
    ("qa: 会話 prompt に続けて reply", "reply という名前がありません"),
    ("qa: 会話 answer に続けて answer", "としても使っています"),
    ("qa: 会話 prompt に続けて answer\nb: 会話 answer", "としても使っています"),
    ("qa: 会話 prompt に続けて answer\nb: 会話 messages に続けて answer",
     "違う列の続きとして 2 回"),
    ("qa: 会話 prompt に続けて answer\nb: 文 prompt に続けて messages",
     "としても使っています")
])
def test_wrong_talk_line_tells_how(line: str, words: str) -> None:
    """
    会話の行を間違えると, 正しい書き方か, 使える列の名前を伝える
    """
    reading = read_compose(
        f"{line}\n{POLICY}", LOSS, None,
        {"messages": [1], "prompt": [1], "answer": [1]}
    )
    told = [fault.message for fault in reading.faults]
    assert told and words in "".join(told)


@pytest.mark.parametrize("body", ["messages", "prompt に続けて answer"])
def test_raw_talk_column_is_told(body: str) -> None:
    """
    会話の列をそのままモデルに渡すと, 書いてある会話の行の名前を使うように伝え
    る
    """
    column = body.split()[-1]
    reading = read_compose(
        f"qa: 会話 {body}\n{POLICY}", LOSS.replace("(qa,", f"({column},"),
        None, {"messages": [1], "prompt": [1], "answer": [1]}
    )
    fault, = reading.faults
    assert "policy(qa, qa_mask) のように" in fault.message


def test_mark_column_does_not_overlap() -> None:
    """
    正解にする所の印と同じ名前の列があると, 名前を替えるように伝える
    """
    reading = read_compose(TALK, LOSS, None,
                           {"messages": [1], "messages_scored": [1]})
    fault, = reading.faults
    assert "messages_scored という列があります" in fault.message


@pytest.mark.parametrize("kind", ["answers", "preference", "distill", "texts"])
def test_draft_uses_talk_columns(kind: str, tmp_path: Path) -> None:
    """
    会話の列があるデータを入れると, 式の例が会話の行に替わり, モデルの名前だけ
    を書き替えれば, 直す所が無くなる
    """
    table = write_dialogues(tmp_path, kind, count=300)
    problem = tuned(kind, table, tmp_path / "copies", "Qwen/Small",
                    "Qwen/Large")
    names = get_value(problem, NAMES)
    assert "文 " not in names
    for line in {"preference": ["good: 会話 chosen", "bad: 会話 rejected"],
                 "texts": ["doc: 会話 messages"]}.get(
                     kind, ["qa: 会話 messages"]):
        assert line in names.splitlines()
    assert compose_faults(problem) == []
    assert [item for item in check(problem) if item["level"] == "error"] == []
    assert told_of(problem) == []


def test_draft_follows_data(tmp_path: Path) -> None:
    """
    例のままの欄は, 入れ直したデータに合わせて替わる. 書いた式と, 自分で空にし
    た欄は, データを入れても変わらない
    """
    pytest.importorskip("ml_eda")
    talks = write_dialogues(tmp_path, "answers", count=30)
    table, copies = write_talks(tmp_path, count=30), str(tmp_path / "copies")
    start = shaped(clues=["labels"])
    assert "qa: 文 question に続けて answer" in get_value(start, NAMES)
    assert any("会話のまま学ぶ例に替わります" in text
               for text in form_support(start)["next"])

    talking = attach_data(start, str(talks), copy_to=copies)
    assert "qa: 会話 messages" in get_value(talking, NAMES)
    assert any("データの会話の列に合わせて" in text
               for text in form_support(talking)["next"])
    back = attach_data(talking, str(table), copy_to=copies)
    assert get_value(back, NAMES) == get_value(start, NAMES)

    # 学ぶ答えの出どころを替えても, 会話の列のまま
    changed = answer(talking, f"{PART}.clues", ["self"])
    assert "doc: 会話 messages" in get_value(changed, NAMES)

    for text in (f"mine: 会話 messages\n{POLICY}", None):
        kept = attach_data(answer(start, NAMES, text), str(talks),
                           copy_to=copies)
        assert get_value(kept, NAMES) == text


def test_draft_returns_after_other_data(tmp_path: Path) -> None:
    """
    言語モデルの課題に, 間違えてグラフのデータを入れると, 会話の例は残らない. 会
    話のデータに入れ直せば, 役割も例も元に戻る
    """
    pytest.importorskip("ml_eda")
    talks = str(write_dialogues(tmp_path, "answers", count=30))
    role, fields = f"{PART}.role", ("names", "terms", "measures")
    start = attach_data(shaped(clues=["labels"]), talks)
    texts = [get_value(start, f"{PART}.compose.{name}") for name in fields]
    assert get_value(start, role) == "compose"
    assert "qa: 会話 messages" in texts[0]

    graphs = attach_data(start, str(write_roads(tmp_path)))
    assert get_value(graphs, role) is None
    assert [get_value(graphs, f"{PART}.compose.{name}")
            for name in fields] == [None] * 3
    back = attach_data(graphs, talks)
    assert get_value(back, role) == "compose"
    assert [get_value(back, f"{PART}.compose.{name}")
            for name in fields] == texts


def test_unclear_pair_is_left_to_person(tmp_path: Path) -> None:
    """
    選ばれた会話の列が名前で分からなければ, 取り違えずに, 書き替えてもらう
    """
    rows = [{"first": spoken("1>", "1"), "second": spoken("1>", "11")}] * 30
    problem = tuned("preference", write_rows(tmp_path / "a.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    assert "good: 会話 chosen" in get_value(problem, NAMES)
    assert any("chosen" in message for _, message in compose_faults(problem))


def test_rejected_talk_is_not_the_answer() -> None:
    """
    会話の列がいくつもあれば, 選ばれなかった会話でない列を正解にする
    """
    draft = draft_of("answers", dict.fromkeys(
        ["rejected", "messages", "chosen"], False
    ))
    assert "qa: 会話 messages" in draft["names"].splitlines()
    assert "qa: 会話 rejected" in draft_of(
        "answers", {"rejected": False}
    )["names"]


@pytest.mark.parametrize("kind, talks, lines", [
    # 途中までの発言が, 会話の列か, ただの文の列にある
    ("preference", {"prompt": False, "chosen": True, "rejected": True},
     ["good: 会話 prompt に続けて chosen",
      "bad: 会話 prompt に続けて rejected"]),
    ("answers", {"rejected": True, "chosen": True},
     ["qa: 会話 prompt に続けて chosen"]),
    # 答えがただの文の列にある
    ("preference", {"Prompt": False},
     ["good: 会話 Prompt に続けて chosen",
      "bad: 会話 Prompt に続けて rejected"]),
    ("answers", {"prompt": False}, ["qa: 会話 prompt に続けて completion"]),
    # 会話の全体の列もある
    ("answers", {"prompt": False, "completion": True, "messages": False},
     ["qa: 会話 messages"]),
    ("preference", {"prompt": False, "chosen": False, "rejected": False},
     ["good: 会話 chosen", "bad: 会話 rejected"])
])
def test_draft_joins_parted_columns(
    kind: str, talks: dict, lines: list[str]
) -> None:
    """
    答えの列の会話が assistant の発言から始まるか, prompt の列だけが会話なら,
    2 つの列をつなぐ例にする
    """
    assert draft_of(kind, talks)["names"].splitlines()[1:1 + len(lines)] == (
        lines
    )


@pytest.mark.parametrize("kind", ["answers", "preference", "distill", "texts"])
@pytest.mark.parametrize("plain", [False, True])
def test_draft_follows_parted_data(
    kind: str, plain: bool, tmp_path: Path
) -> None:
    """
    問いを prompt の列に分けたデータを入れると, 式の例が 2 つの列をつなぐ行に替
    わり, モデルの名前だけを書き替えれば, 直す所が無くなる. 問いはただの文でもよ
    い
    """
    table = write_dialogues(tmp_path, kind, count=300, parted=True)
    if plain:
        rows = map(json.loads, table.read_text(encoding="utf-8").splitlines())
        write_rows(table, [{**row, "prompt": row["prompt"][0]["content"]}
                           for row in rows])
    problem = tuned(kind, table, tmp_path / "copies", "Qwen/Small",
                    "Qwen/Large")
    names = get_value(problem, NAMES).splitlines()
    name = "doc" if kind == "texts" else "qa"
    for line in ["good: 会話 prompt に続けて chosen",
                 "bad: 会話 prompt に続けて rejected"] if (
                     kind == "preference"
                 ) else [f"{name}: 会話 prompt に続けて completion"]:
        assert line in names
    assert compose_faults(problem) == []
    assert [item for item in check(problem) if item["level"] == "error"] == []
    assert told_of(problem) == []


@pytest.mark.parametrize("column, words", [
    ("ask", "使える名前: ask。"), (None, "足した表を入れ直してください")
])
def test_missing_front_stops_before_training(
    column: Optional[str], words: str, tmp_path: Path
) -> None:
    """
    前に付ける列が見つからなければ, prompt と書いた例を入れ, どの列を書けばよい
    かを伝えて, 学習のコードを書き出さない. 書き替えれば書き出せる
    """
    rows = [{**({column: ask} if column else {}),
             "chosen": spoken(ask, ask[-2])[1:],
             "rejected": spoken(ask, ask[-2] * 2)[1:]}
            for ask in questions_of(40, 1)]
    problem = tuned("preference", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    told = [message for _, message in compose_faults(problem)]
    assert len(told) == 2
    for message, answers in zip(told, ("chosen", "rejected")):
        assert "データに prompt という列がありません" in message
        assert f"{answers} より前の発言" in message and words in message
    with pytest.raises(ValueError, match="prompt という列がありません"):
        make_project(problem, tmp_path / "project")
    if column:
        names = get_value(problem, NAMES).replace("会話 prompt", "会話 ask")
        make_project(answer(problem, NAMES, names), tmp_path / "project")


@pytest.mark.parametrize("line", [
    "qa: 会話 prompt に続けて reply", "qa: 会話 reply",
    "qa: 文 prompt に続けて reply"
])
def test_missing_column_is_not_a_number(line: str, tmp_path: Path) -> None:
    """
    会話と文の行に書いた列が無ければ, 使える列の名前だけを伝える. 数や式の行を
    足しても直らないので, 勧めない
    """
    table = write_dialogues(tmp_path, "answers", count=30, parted=True)
    problem = tuned("answers", table, tmp_path / "copies", "Qwen/Small")
    problem = answer(problem, NAMES, f"{line}\n{POLICY}")
    (_, message), *_ = compose_faults(problem)
    assert "使える名前: prompt、completion。" in message
    assert "行を足して" not in message


@pytest.mark.parametrize("line, row, words", [
    ("qa: 会話 chosen", {"prompt": "1>", "chosen": spoken("1>", "1")[1:]},
     "「会話 prompt に続けて chosen」のように"),
    ("qa: 会話 talk", {"talk": spoken("1>"), "reply": "1"},
     "「会話 talk に続けて answer」のように"),
    ("qa: 会話 prompt に続けて messages",
     {"prompt": "1>", "messages": spoken("1>", "1")},
     "prompt をつながずに「会話 messages」と")
])
@pytest.mark.parametrize("good, level", [(0, "error"), (3, "warning")])
def test_wrong_columns_tell_how(
    line: str, row: dict, words: str, good: int, level: str, tmp_path: Path
) -> None:
    """
    2 つの列をつなぎ忘れるか, 会話の全体の列に問いをつなぐと, 直した行を伝える.
    使える会話が少し混ざっていても同じ
    """
    column = line.split()[-1]
    fine = {column: spoken("2>", "2")[line.count("続けて"):]}
    rows = [{**row, **fine}] * good + [row] * 30
    problem = tuned("answers", write_rows(tmp_path / "a.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    problem = answer(problem, NAMES, f"{line}\n{POLICY}")
    (found, message), = told_of(problem)
    assert found == level and words in message


@pytest.mark.parametrize("front, rest, words", [
    # 途中までの発言の答えだけが残っても, それを正解にはしない
    (spoken("1>", "1", AGAIN), spoken("1>"), "assistant の発言が無い"),
    ("1>", " ", "空"),
    (spoken("1>", "1"), spoken("1>", "1")[1:], "順"),
    ('[{"role": "user", "content": "1>"', "1", "並びとして読めない")
])
def test_unusable_parted_talks_are_counted(
    front: Any, rest: Any, words: str, tmp_path: Path
) -> None:
    """
    つないでも学習に使えない会話は, 件数と理由を, データを入れた画面で伝える
    """
    good = {"prompt": spoken("12>"), "completion": spoken("12>", "2")[1:]}
    rows = [{"prompt": front, "completion": rest} if index < 3 else good
            for index in range(40)]
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    assert "qa: 会話 prompt に続けて completion" in get_value(problem, NAMES)
    (level, message), = told_of(problem)
    assert level == "info" and words in message
    assert "会話の列 prompt、completion: 40 件のうち 3 件は使いません" in message


@pytest.mark.parametrize("name", list(BROKEN))
@pytest.mark.parametrize("bad, level", [
    (3, "info"), (20, "warning"), (40, "error")
])
def test_unusable_talks_are_counted(
    name: str, bad: int, level: str, tmp_path: Path
) -> None:
    """
    学習に使えない会話は, データを入れた画面で件数と理由を伝える. 半分以上なら
    注意を出し, 1 つも使えなければ止める
    """
    broken, words = BROKEN[name]
    rows = [{"messages": broken if index < bad else spoken("12>", "2")}
            for index in range(40)]
    rows = rows[::-1]
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    (found, message), = told_of(problem)
    assert found == level and words in message
    assert f"40 件のうち {bad} 件は使いません" in message
    assert f"データの {41 - bad} 行目" in message
    assert ("半分以上" in message) is (level == "warning")


def test_other_failure_does_not_blame_talks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    正しく書いた会話の行があっても, データを読めない別の理由があれば, 会話の行
    に替えるようには言わずに, その理由を伝える
    """
    eda = pytest.importorskip("ml_eda")
    problem = tuned("answers", write_dialogues(tmp_path, "answers", count=40),
                    tmp_path / "copies", "Qwen/Small")
    monkeypatch.setattr(eda, "profile", Mock(side_effect=ValueError("別の理由")))
    found, = inspect_data(problem)["findings"]
    assert (found["level"], found["id"]) == ("error", "data.source")
    assert "別の理由" in found["message"]


def test_different_pair_is_not_used(tmp_path: Path) -> None:
    """
    選ばれた会話と選ばれなかった会話の問いが違う組は, 比べられないので使わない
    """
    rows = [{"chosen": spoken("1>", "1"),
             "rejected": spoken("2>" if index < 2 else "1>", "11")}
            for index in range(40)]
    problem = tuned("preference", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    (level, message), = told_of(problem)
    assert level == "info" and "初めの user の発言までが違う: 2 件" in message


@pytest.mark.parametrize("line", [
    "doc: 文 text", "doc: 会話 text", "doc: 会話 text に続けて reply"
])
def test_other_nested_column_is_told(line: str, tmp_path: Path) -> None:
    """
    会話でもない並びの列を文か会話として使うと, 会話の行は勧めずに, 直し方を伝
    える
    """
    pytest.importorskip("ml_eda")
    rows = [{"text": [str(index), "1>"], "reply": spoken("1>", "1")[1:]}
            for index in range(40)]
    problem = tuned("texts", write_rows(tmp_path / "rows.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    problem = answer(problem, NAMES, f"{line}\n{POLICY}")
    (level, message), = told_of(problem)
    assert level == "error" and "文でも会話でもない並び" in message


@pytest.mark.parametrize("kind", ["answers", "preference"])
@pytest.mark.parametrize("parted", [False, True])
def test_project_files(kind: str, parted: bool, tmp_path: Path) -> None:
    """
    会話の列は発言の並びのまま書き出し, 同じ始まりの会話をまとめて分ける. 正解
    にする所の印の列は, 学習のコードが作る
    """
    table = write_dialogues(tmp_path, kind, count=60, parted=parted)
    problem = tuned(kind, table, tmp_path / "copies", "Qwen/Small")
    answers = ["chosen", "rejected"] if kind == "preference" else [
        "completion" if parted else "messages"
    ]
    columns = ["prompt"] * parted + answers
    start = recipe_from(problem)
    split = start["recipe"]["split"]
    assert (split["method"], split["column"]) == ("group", columns[0])
    assert any("発言の並びのまま書き出します" in note
               for note in start["notes"])

    # データの分析の段階が, 数の列でなくても残す列. 印の列はデータに無い
    assert written_columns(problem) == columns

    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert max(map(len, script.splitlines())) <= 79
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert list(config["data"]["names"].values()) == columns
    assert {item["scored"] for item in
            config["compose"]["sequences"].values()} == {
        f"{column}_scored" for column in answers
    }

    # 会話はいつも対話の書き方で包むので, 選ぶ項目は無い
    assert "chat" not in config["language"]
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "used_rows" in readme and "language.chat" not in readme
    steps = next_steps(problem)
    assert steps is not None
    assert "会話の列でグループごとにしてください" in steps[0]["text"]


def test_same_start_stays_together(tmp_path: Path) -> None:
    """
    初めの user の発言までが同じ会話は, 続きが違っても, 同じ分割に入る
    """
    eda = pytest.importorskip("ml_eda")
    rows = [{"messages": spoken(f"{index % 40}>", str(index), AGAIN, "0")}
            for index in range(200)]
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    frames = eda.load_dataset(project / "outputs/dataset").frames
    starts = [{eda.conversations.conversation_start(value)
               for value in frame["messages"]} for frame in frames.values()]
    assert len(starts) == 3 and sum(map(len, starts)) == 40
    assert sum(map(len, frames.values())) == 200


def test_same_question_stays_together(tmp_path: Path) -> None:
    """
    同じ問いの行は, 問いがただの文でも, 続きが違っても, 同じ分割に入る
    """
    eda = pytest.importorskip("ml_eda")
    rows = [{"prompt": f"{index % 40}>",
             "completion": spoken("", str(index))[1:]} for index in range(200)]
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", "Qwen/Small")
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    frames = eda.load_dataset(project / "outputs/dataset").frames
    asks = [set(frame["prompt"]) for frame in frames.values()]
    assert len(asks) == 3 and sum(map(len, asks)) == 40
    assert sum(map(len, frames.values())) == 200


@pytest.fixture(scope="module")
def speaker(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    対話の書き方を持つ, 小さなモデルを 1 回だけ作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    path = save_speaker(tmp_path_factory.mktemp("speaker"), chat=CHAT)

    return path


@pytest.mark.parametrize("kind", ["answers", "preference"])
@pytest.mark.parametrize("parted", [False, True])
def test_model_reads_earlier_turns(
    kind: str, parted: bool, speaker: Path, tmp_path: Path
) -> None:
    """
    2 往復の会話で学ぶと, 前の発言を読まないと答えられない 2 つ目の問いに, 学習
    に使っていない会話でも答える. 2 つ目の問いまでが別の列にあっても同じ
    """
    table = write_dialogues(tmp_path, kind, parted=parted)
    run = train(tuned(kind, table, tmp_path / "copies", speaker),
                tmp_path / "project", "trainer.epochs=3")
    found = results_of(run)
    rows = found["written_test"]
    assert len(rows) == 8

    # 最後の assistant の発言の前までを読ませ, その発言だけを正解にする
    form = ANSWERS["answer" if kind == "answers" else "chosen"]
    for row in rows:
        ask, rest = row["prompt"].split(">", 1)
        assert row["target"] == form.format(ask[-1])
        assert rest == row["target"] + AGAIN
    before, after = (sum(row[key] == row["target"] for row in rows)
                     for key in ("before", "prediction"))
    assert after >= 7 and before < after - 2

    # 全ての会話を使ったので, 使わない件の表は出ない
    assert "used_rows" not in found

    # 推論の段階で同じ会話を渡しても, 学習の終わりと同じ文を書く
    bundle = bundle_of(run)
    column = "prompt" if parted else (
        "chosen" if kind == "preference" else "messages"
    )
    talks = [spoken(f"{row['prompt'].split('>')[0]}>", row["target"], AGAIN)
             for row in rows]
    frame = pytest.importorskip("ml_inference").predict(
        bundle, pd.DataFrame({column: talks})
    )
    assert list(frame["prediction"]) == [row["prediction"] for row in rows]


@pytest.mark.parametrize(("parted", "others", "system"), [
    (False, "9>", "9>"), (False, "8>", None), (False, "", None),
    (True, "9>", "9>")
])
def test_shared_system_is_kept(
    parted: bool, others: str, system: Optional[str], speaker: Path,
    tmp_path: Path
) -> None:
    """
    学習用の全ての会話が同じ system の発言で始まるときだけ, 推論で文だけを渡し
    たときにも, その発言を先頭に付ける. 書き終える番号は, 学習した会話の終わりの
    印も使う
    """
    omegaconf = pytest.importorskip("omegaconf")
    project = tmp_path / "project"
    make_project(tuned("answers", write_dialogues(
        tmp_path, "answers", count=60, parted=parted
    ), tmp_path / "copies", speaker), project)
    script: Any = load_script(project, "system_train")
    cfg = omegaconf.OmegaConf.load(project / "configs/default/train.yaml")
    script.add_language_bundle = made = Mock(return_value={"reason": None})
    heads = [[{"role": "system", "content": text}] * bool(text)
             for text in (" 9>\n", others)]
    name, answers = ("prompt", "completion") if parted else ("messages",) * 2
    talks = [head + spoken("12>", "2", AGAIN, "2") for head in heads]
    script.make_inference(
        cfg, Mock(run_dir=str(tmp_path)), Mock(eos_token_id=1),
        {"policy": "モデル"}, [], {"policy": []},
        {name: [*talks, "会話でない行"]}, {"train": {answers: [[5, 7]]}}
    )
    given = made.call_args.kwargs
    assert (given["column"], given["chat"]) == (name, True)
    assert given["system"] == system and given["ends"] == [1, 7]


@pytest.mark.parametrize("parted", [False, True])
def test_shortened_talk_is_given_as_read(
    parted: bool, speaker: Path, tmp_path: Path
) -> None:
    """
    長い会話の途中までを学ぶときは, 推論パッケージと比べる会話も, 読ませた所まで
    にする
    """
    config, transformers = (pytest.importorskip(name)
                            for name in ("omegaconf", "transformers"))
    table = write_dialogues(tmp_path, "answers", count=60, parted=parted)
    project = tmp_path / "project"
    make_project(tuned("answers", table, tmp_path / "copies", speaker),
                 project)
    script: Any = load_script(project, "short_train")
    cfg = config.OmegaConf.load(project / "configs/default/train.yaml")
    talk = spoken("12>", "2", AGAIN, "2")
    values = {"prompt": [talk[:1]], "completion": [talk[1:]]} if parted else {
        "messages": [talk]
    }
    tokenizer = transformers.AutoTokenizer.from_pretrained(speaker)
    for limit, count in ((32, 3), (8, 1)):
        cfg.language.max_tokens = limit
        _, (sample,), _, _ = script.number_texts(cfg, tokenizer, {
            split: dict(values) for split in ("train", "test")
        })
        assert sample["text"] == talk[:count]


def test_dropped_talks_are_shown(speaker: Path, tmp_path: Path) -> None:
    """
    検証用の無い分け方が書いてある表でも, 学習が終わる. 半分以上の会話を使わな
    かったときは, 学習の記録の注意と, 結果の表の題で伝える
    """
    asks = questions_of(60, 3)
    rows = [{"messages": spoken(ask) if index % 3 else spoken(ask, ask[-2]),
             "split": "test" if index >= 48 else "train"}
            for index, ask in enumerate(asks)]
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", speaker)
    run = train(problem, tmp_path / "project", "trainer.epochs=1")
    load = pytest.importorskip("ml_found").load_evaluations
    table, = [item for item in load(str(run)) if item["name"] == "used_rows"]
    assert table["title"].startswith("注意: train")
    lost = [row for row in table["rows"] if "使わない" in row["扱い"]]
    assert {row["分割"] for row in lost} == {"train", "valid", "test"}
    assert sum(row["件数"] for row in lost) == 40
    assert sum(row["件数"] for row in table["rows"]) == 60
    logs = "".join(path.read_text(encoding="utf-8")
                   for path in run.glob("**/*.log"))
    assert "WARNING" in logs and "assistant の発言が無い" in logs


def numbered(
    speaker: Path, tmp_path: Path, rows: list[dict], limit: int,
    kind: str = "answers", front: Optional[str] = None
) -> tuple[Any, tuple]:
    """
    書き出した学習のコードで, 会話を番号の並びにする関数

    Parameters
    ----------
    speaker: Path
        モデルのフォルダ
    tmp_path: Path
        書き出す場所
    rows: list[dict]
        会話の列 (ただの文でもよい) を持つ行
    limit: int
        トークンの数の上限
    kind: str = "answers"
        学ぶ答えの出どころ
    front: Optional[str] = None
        例の会話の行を書き替えて, 前に付ける列

    Returns
    ----------
    tokenizer: Any
        tokenizer
    result: tuple
        number_talks の値
    """
    config, transformers = (pytest.importorskip(name)
                            for name in ("omegaconf", "transformers"))
    problem = tuned(kind, write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", speaker)
    if front:
        problem = answer(problem, NAMES, get_value(problem, NAMES).replace(
            "会話 ", f"会話 {front} に続けて "
        ))
    project = tmp_path / "project"
    make_project(problem, project)
    script = load_script(project, f"talk_{tmp_path.name}")
    cfg = config.OmegaConf.load(project / "configs/default/train.yaml")
    cfg.language.max_tokens = limit
    tokenizer = transformers.AutoTokenizer.from_pretrained(speaker)
    values = {name: [row[name] if isinstance(row[name], str)
                     else json.dumps(row[name]) for row in rows]
              for name in rows[0]}
    result = script.number_talks(cfg, tokenizer, values)

    return tokenizer, result


@pytest.mark.parametrize("shape", ["messages", "conversations"])
def test_only_answers_are_scored(
    shape: str, speaker: Path, tmp_path: Path
) -> None:
    """
    messages の形でも from と value の形でも, 印の付いた番号を文字に戻すと,
    assistant の発言と終わりの印だけになる. system と user の発言は読ませるだけ
    """
    rows = [{"messages": [{"role": "system", "content": "99"},
                          *spoken("12>", "2", "3>", "33")]}] * 30
    rows = rows if shape == "messages" else [
        {"conversations": [
            {"from": "system", "value": "99"},
            *shared([{"messages": row["messages"][1:]}])[0]["conversations"]
        ]} for row in rows
    ]
    tokenizer, (ids, lost, changed) = numbered(speaker, tmp_path, rows, 64)
    assert lost == changed == {}
    whole, marks = ids[shape][0], ids[f"{shape}_scored"][0]
    assert tokenizer.decode(whole) == f"9912>2{END}3>33{END}"
    assert tokenizer.decode([
        number for number, mark in zip(whole, marks) if mark
    ]) == f"2{END}33{END}"


@pytest.mark.parametrize("front, before", [
    ("12>", "12>"), (spoken("12>"), "12>"),
    ([{"role": "system", "content": "99"}, *spoken("12>", "2", "3>")],
     f"9912>2{END}3>")
])
def test_front_is_only_read(
    front: Any, before: str, speaker: Path, tmp_path: Path
) -> None:
    """
    途中までの列にある assistant の発言は読ませるだけにし, 続きの列の assistant
    の発言と終わりの印だけを正解にする
    """
    rows = [{"prompt": front,
             "completion": spoken("", "4", "5>", "55")[1:]}] * 30
    tokenizer, (ids, lost, changed) = numbered(speaker, tmp_path, rows, 64)
    assert lost == changed == {}
    assert tokenizer.decode(ids["prompt"][0]) == before
    whole, marks = ids["completion"][0], ids["completion_scored"][0]
    assert tokenizer.decode(whole) == f"4{END}5>55{END}"
    assert tokenizer.decode([
        number for number, mark in zip(whole, marks) if mark
    ]) == f"4{END}55{END}"


def test_texts_and_parted_talks_together(
    speaker: Path, tmp_path: Path
) -> None:
    """
    文の問いの列と, 会話の前に付ける列を 1 つの式で使っても, それぞれの決まりで
    番号の並びにする
    """
    config, transformers = (pytest.importorskip(name)
                            for name in ("omegaconf", "transformers"))
    rows = [{"question": "12>", "answer": "222",
             "prompt": spoken("3>", "9", AGAIN), "completion": "3"}] * 30
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", speaker)
    for name, text in (
        ("names", "more: 文 question に続けて answer\n"
                  f"qa: 会話 prompt に続けて completion\n{POLICY}"),
        ("terms", f"{LOSS}\nb: ce(policy(more, more_mask), more_labels)")
    ):
        problem = answer(problem, f"{PART}.compose.{name}", text)
    project = tmp_path / "project"
    make_project(problem, project)
    script = load_script(project, "together")
    cfg = config.OmegaConf.load(project / "configs/default/train.yaml")
    values = {**{name: [text] for name, text in rows[0].items()},
              "prompt": [json.dumps(rows[0]["prompt"])]}
    tokenizer = transformers.AutoTokenizer.from_pretrained(speaker)
    found, (sample,), _, counted = script.number_texts(
        cfg, tokenizer, {"train": values, "test": values}
    )
    texts = {name: tokenizer.decode(ids[0])
             for name, ids in found["test"].items() if "scored" not in name}
    assert texts == {"question": "12>", "answer": f"222{END}",
                     "prompt": f"3>9{END}{AGAIN}", "completion": f"3{END}"}
    assert found["test"]["completion_scored"] == [[1, 1]]
    assert (sample["prompt"], sample["target"]) == ("12>", "222")
    assert counted["test"] == (1, {}, {})


def test_long_parted_talks_are_told(speaker: Path, tmp_path: Path) -> None:
    """
    上限に入る所までの往復を使うのは, 続きの列の発言が 1 つでも入るときだけ. 途
    中までの列の発言しか入らない会話は使わない
    """
    front = spoken("12>", "2", "3>")
    rows = [{"prompt": front, "completion": spoken("", "33", "4>", "4")[1:]},
            {"prompt": front, "completion": spoken("", "3333333")[1:]},
            {"prompt": front, "completion": "33"}] * 10
    tokenizer, (ids, lost, changed) = numbered(speaker, tmp_path, rows, 11)
    assert set(lost) == set(range(1, 30, 3)) and "上限の 11" in lost[1]
    assert set(changed) == set(range(0, 30, 3))
    assert tokenizer.decode(ids["completion"][0]) == f"33{END}"


def test_pair_with_other_question_is_not_used(
    speaker: Path, tmp_path: Path
) -> None:
    """
    続きの列に入った問いが, 選ばれた会話と選ばれなかった会話で違う組は, 比べら
    れないので使わない
    """
    front = spoken("12>", "2")
    rows = [{"prompt": front, "chosen": spoken("3>", "3"),
             "rejected": spoken("4>" if index % 2 else "3>", "33")}
            for index in range(30)]
    _, (ids, lost, _) = numbered(speaker, tmp_path, rows, 64, "preference",
                                 front="prompt")
    assert set(lost) == set(range(1, 30, 2)) and "答えの前まで" in lost[1]

    # 使う組の正解は, 33 と終わりの印の 3 つ
    assert sum(ids["rejected_scored"][0]) == 3


@pytest.mark.parametrize("plain", [False, True])
def test_repeated_questions_are_noted(
    plain: bool, speaker: Path, tmp_path: Path
) -> None:
    """
    学習用と同じ問いが検証用にもあれば, 問いがただの文でも, 件数を伝える. 確認
    に使う値を書かない課題でも, 書き出したコードは動く
    """
    pytest.importorskip("omegaconf")
    asks = [ask if plain else spoken(ask) for ask in ("1>", "2>", "3>")]
    rows = [{"prompt": ask, "completion": "1"} for ask in asks * 10]
    problem = tuned("answers", write_rows(tmp_path / "talks.jsonl", rows),
                    tmp_path / "copies", speaker)
    problem = answer(problem, NAMES,
                     f"qa: 会話 prompt に続けて completion\n{POLICY}")
    problem = answer(problem, f"{PART}.compose.measures", None)
    project = tmp_path / "project"
    make_project(problem, project)
    script = load_script(project, f"repeated_{plain}")
    note, = script.repeated_notes(None, {
        "train": {"prompt": asks[:2]}, "valid": {"prompt": asks[1:]}
    })
    assert "valid: 2 件のうち 1 件は、列 prompt の" in note


def test_long_talks_are_told(speaker: Path, tmp_path: Path) -> None:
    """
    上限より長い会話は, 入る所までの往復を使い, 1 往復も入らなければ使わない.
    どちらも件数と理由を伝える
    """
    rows = [{"messages": spoken("12>", "2", "34>", "4")},
            {"messages": spoken("1234567>", "7")},
            {"messages": spoken("12>", "2")}] * 10
    tokenizer, (ids, lost, changed) = numbered(speaker, tmp_path, rows, 7)
    assert set(lost) == set(range(1, 30, 3))
    assert set(changed) == set(range(0, 30, 3))
    assert "上限の 7" in lost[1] and "往復" in changed[0]
    assert tokenizer.decode(ids["messages"][0]) == f"12>2{END}"


def test_long_pair_is_not_cut(speaker: Path, tmp_path: Path) -> None:
    """
    比べる 2 つの会話は, 片方だけが縮むと比べられないので, 上限より長い方があれ
    ば組ごと使わない
    """
    rows = [{"chosen": spoken("12>", "2", AGAIN, "2"),
             "rejected": spoken("12>", "2", AGAIN, "222")},
            {"chosen": spoken("12>", "2"),
             "rejected": spoken("12>", "22")}] * 15
    _, (_, lost, changed) = numbered(speaker, tmp_path, rows, 10,
                                     "preference")
    assert set(lost) == set(range(0, 30, 2)) and changed == {}


@pytest.mark.parametrize("chat, words", [
    (None, "対話用に調整したモデル"),
    # 最後の発言の前にだけ, 空の考えた過程の代わりの文字を足す書き方
    ("{% for message in messages %}{% if loop.last and message.role == "
     "'assistant' %}00{% endif %}{{ message.content }}{% if message.role == "
     "'assistant' %}" + END + "{% endif %}{% endfor %}",
     "1 番目の assistant の発言で食い違います")
])
def test_unfit_model_stops(
    chat: Optional[str], words: str, speaker: Path, tmp_path: Path,
    capsys: pytest.CaptureFixture
) -> None:
    """
    対話の書き方が無いモデルと, 会話を足すと前の発言が変わるモデルでは, 学習の前
    に止める. 学習の画面が理由として出す最後の 1 行に, 理由と直し方の両方が入る
    """
    model = save_speaker(tmp_path, width=32, steps=1, chat=chat)
    rows = [{"messages": spoken("12>", "2", AGAIN, "2")}] * 30
    with pytest.raises(SystemExit):
        numbered(model, tmp_path, rows, 64)
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert words in last and str(model) in last
    assert "名前は、問題の設定の「式で使うものは何ですか」で" in last
