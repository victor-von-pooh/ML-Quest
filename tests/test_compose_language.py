"""
続きを書く形の言語モデルの調整を, 「式で組み立てる」で書くときの, 行の読み取
りと, 直す所の文と, 入れる式の例と, 案内と, 書き出すファイルを確認するテスト
(学習は test_compose_tuning.py)
"""

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from composed import FORMULAS, composed
from ml_quest import (
    COMPOSE, answer, attach_data, check, get_value, handoff, inspect_data,
    make_project, new_problem, next_steps, recipe_from, record_project,
    written_columns
)
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_language import is_nested
from ml_quest.compose_language_drafts import DRAFTS
from ml_quest.compose_language_skeleton import rename_ready
from ml_quest.compose_role import compose_faults
from ml_quest.support import form_support
from speaking import CLUES, PART, spoken, tuned, write_talks

# 表の列の名前から, 1 件の形
COLUMNS = {name: [1] for name in (
    "question", "answer", "chosen", "rejected", "text", "length"
)}

# 問いと答えの文と, 学習するモデルと, 正解の答えを書かせる式
TALK = "qa: 文 question に続けて answer"
POLICY = "policy: 既製のモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8"
LOSS = "a: ce(policy(qa, qa_mask), qa_labels)"

# 式の 3 つの欄
FIELDS = ("names", "terms", "measures")


def shaped(**form: list) -> dict:
    """
    文を読んで文を書く課題の形に答えた, 問題の設定を作る関数

    Parameters
    ----------
    form: list
        部品の名前 (keeps, clues など) から答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("x"), "ml.use", True)
    for axis, values in {"keeps": ["model"], "materials": ["text"],
                         "shapes": ["text"], **form}.items():
        problem = answer(problem, f"{PART}.{axis}", values)

    return problem


def written_of(problem: dict) -> list:
    """
    式の 3 つの欄の中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    written: list
        使うもの, 式, 確認に使う値の順
    """
    written = [get_value(problem, f"{PART}.compose.{name}")
               for name in FIELDS]

    return written


@pytest.mark.parametrize("line", [
    "qa: 文 question に続けて answer", "qa：文　questionに続けて　answer",
])
def test_talk_line(line: str) -> None:
    """
    「に続けて」でつないだ 2 つの列は, 問いと答えとして読む
    """
    reading = read_compose(f"{line}\n{POLICY}", LOSS, None, COLUMNS)
    assert reading.faults == []
    config = compose_config(reading)
    assert config["sequences"] == {
        "qa": {"prompt": "question", "answer": "answer"}
    }
    assert config["terms"]["a"]["formula"] == LOSS.removeprefix("a: ")


@pytest.mark.parametrize(("line", "place", "model"), [
    ("policy: 既製のモデル Qwen/Q, LoRA 16", "Qwen/Q",
     {"lora": 16, "checkpointing": True}),
    ("policy: 既製のモデル Qwen/Q、LoRA", "Qwen/Q",
     {"lora": 8, "checkpointing": True}),
    ("policy: 既製のモデル Qwen/Q", "Qwen/Q", {"checkpointing": True}),
    ("policy: 既製のモデル https://huggingface.co/Qwen/Q, LoRA 8", "Qwen/Q",
     {"lora": 8, "checkpointing": True}),
    ("policy: 既製のモデル ../my model, LoRA 8", "../my model",
     {"lora": 8, "checkpointing": True}),
])
def test_ready_model_line(line: str, place: str, model: dict) -> None:
    """
    既製のモデルは, Hugging Face の名前かフォルダで書き, LoRA で学習するか全
    ての重みを学習するかを続けて書く
    """
    reading = read_compose(f"{TALK}\n{line}", LOSS, None, COLUMNS)
    assert reading.faults == []
    assert reading.networks == {"policy": {"pretrained": place}}
    assert compose_config(reading)["models"] == {"policy": model}


@pytest.mark.parametrize(("policy", "models", "networks"), [
    (POLICY, {"lora": False, "of": "policy"}, {"of": "policy"}),
    ("policy: 既製のモデル Qwen/Q", {"frozen": True}, {"copies": "policy"}),
])
def test_model_before_tuning(
    policy: str, models: dict, networks: dict
) -> None:
    """
    調整の前のモデルは, LoRA なら切って呼び, 全ての重みを学習するなら別に持つ
    """
    reading = read_compose(
        f"base: policy の調整の前\n{TALK}\n{policy}",
        "a: kl(base(qa, qa_mask), policy(qa, qa_mask), qa_labels >= 0)",
        None, COLUMNS
    )
    assert reading.faults == []
    assert compose_config(reading)["models"]["base"] == models
    assert reading.networks["base"] == networks


@pytest.mark.parametrize(("names", "terms", "field", "line", "words"), [
    ("qa: 文", LOSS, "names", 1, "「qa: 文 question に続けて answer」"),
    ("policy: 既製のモデル LoRA 8", LOSS, "names", 1,
     "既製のモデルの名前がありません"),
    (f"{TALK}\npolicy: 既製のモデル Qwen/Q, 幅 8", LOSS, "names", 2,
     "「幅 8」を読めません"),
    (f"{TALK}\npolicy: 既製のモデル Qwen/Q LoRA 8", LOSS, "names", 2,
     "「policy: 既製のモデル Qwen/Q, LoRA 8」"),
    (f"{TALK}\npolicy: 既製のモデル Qwen/Q 固定", LOSS, "names", 2,
     "「policy: 既製のモデル Qwen/Q, 固定」"),
    (f"{TALK}\npolicy: Qwen/Q, LoRA 8", LOSS, "names", 2,
     "「policy: 既製のモデル Qwen/Q, LoRA 8」"),
    ("qa: 文 quesiton に続けて answer\n" + POLICY, LOSS, "names", 1,
     "近い名前: question"),
    (TALK, "a: mean(length)", "names", 1, "既製のモデルが要ります"),
    (f"{TALK}\ndoc: 文 answer\n{POLICY}",
     f"{LOSS}\nb: ce(policy(doc, doc_mask), doc_labels)", "names", 2,
     "答えとしても、文の全体としても使っています"),
    (f"qa_mask: 1\n{TALK}\n{POLICY}", LOSS, "names", 2,
     "文 qa から決まる名前です"),
    (f"{TALK}\n{POLICY}\nbase: polcy の調整の前", LOSS, "names", 3,
     "モデルの名前: policy"),
    (f"{TALK}\n{POLICY}\nt: 既製のモデル Qwen/B, 固定\nbase: t の調整の前",
     LOSS, "names", 4, "t をそのまま使ってください"),
    (f"{TALK}\n{POLICY}\nbase: policy の調整の前", LOSS, "names", 3,
     "base を使う式がありません"),
    (f"{TALK}\npolicy: 既製のモデル Qwen/Q, 固定", LOSS, "names", 0,
     "学ぶものがありません"),
    (f"{TALK}\n{POLICY}", "a: ce(policy(question), qa_labels)", "terms", 1,
     "列 question をそのまま渡しています"),
    (f"{TALK}\n{POLICY}", "a: ce(policy(qa, qa_mask), qa)", "terms", 1,
     "「a: ce(policy(qa, qa_mask), qa_labels)」のように"),
    (f"{TALK}\n{POLICY}", "a: ce(policy(qa, qa_mask, 1), qa_labels)",
     "terms", 1, "印の 2 つです"),
    (f"{TALK}\n{POLICY}", "a: ce(policy, qa_labels)", "terms", 1,
     "読ませる文を括弧の中に"),
    (f"{TALK}\n{POLICY}", f"{LOSS} + mean(answer)", "terms", 1,
     "answer の中身は文なので"),
])
def test_faults_tell_how_to_fix(
    names: str, terms: str, field: str, line: int, words: str
) -> None:
    """
    合わない行は, 書き出す前に, 何行目のどこを直すかを伝える
    """
    faults = [fault for fault in read_compose(names, terms, None,
                                              COLUMNS).faults
              if words in fault.sentence]
    assert [(fault.field, fault.line) for fault in faults] == [(field, line)]
    assert faults[0].sentence.endswith("。")


@pytest.mark.parametrize(("place", "line"), [
    ("stabilityai/sd-vae-ft-mse", 1), ("facebook/dinov2-base", 1),
    ("openai/clip-vit-base-patch32", 1), ("facebook/wav2vec2-base, 固定", 1),
    ("google-bert/bert-base-uncased", 1), ("../models/resnet50", 1),
    # 名前では分からないモデルは, 渡したものから分かる
    ("someone/encoder", 2), ("vit/some-model", 2)
])
def test_image_models_are_not_told_to_read_texts(
    place: str, line: int
) -> None:
    """
    画像や音のモデルを書くと, 文の行を足すようには言わず, 式では使えないことを伝
    える
    """
    faults = read_compose(
        f"E: 既製のモデル {place}\nz = E(image)", "a: mean(z^2)", None,
        {"image": [3, 256, 256]}
    ).faults
    assert faults[0].line == line
    assert "画像や音などの公開のモデルは、式ではまだ使えません。" in (
        faults[0].sentence
    )
    assert not any("文 image" in fault.sentence for fault in faults)


@pytest.mark.parametrize("place", [
    "Qwen/Qwen2.5-0.5B-Instruct", "sbintuitions/sarashina2.2-0.5b",
    "meta-llama/Llama-3.2-1B", "microsoft/phi-2", "apple/OpenELM-270M",
    "google/gemma-3-270m", "HuggingFaceTB/SmolLM2-135M", "../bert/my-model"
])
def test_language_models_are_accepted(place: str) -> None:
    """
    続きを書く言語モデルの名前は, 画像や音のモデルの名前と取り違えない
    """
    names = f"{TALK}\npolicy: 既製のモデル {place}, LoRA 8"
    assert read_compose(names, LOSS, None, COLUMNS).faults == []


@pytest.mark.parametrize(("teacher", "value", "warned"), [
    ("", "teacher(qa, qa_mask)", True),
    (", LoRA 8", "teacher(qa, qa_mask)", True),
    (", 固定", "teacher(qa, qa_mask)", False),
    ("", "stop(teacher(qa, qa_mask))", False),
])
def test_moving_teacher_is_told(
    teacher: str, value: str, warned: bool
) -> None:
    """
    手本にするモデルまで学習で変わる式は, 確認に使う値が良く見えるので, 固定
    する行を添えて確認を求める
    """
    student = "student(qa, qa_mask)"
    reading = read_compose(
        f"{TALK}\nteacher: 既製のモデル Qwen/B{teacher}\n"
        "student: 既製のモデル Qwen/Q, LoRA 8",
        f"near: kl({value}, {student}, qa_labels >= 0)", None, COLUMNS
    )
    assert reading.faults == []
    sentences = [note.sentence for note in reading.notes]
    assert any("「teacher: 既製のモデル Qwen/B, 固定」" in sentence
               for sentence in sentences) is warned


@pytest.mark.parametrize(("value", "nested"), [
    ([{"role": "user", "content": "x"}], True), ({"content": "x"}, True),
    ("[{'role': 'user', 'content': 'x'}]", True),
    ('[ {"from": "human", "value": "x"}]', True),
    ("[{'value': 'x', 'from': 'human'}]", True),
    ('{"id": 1, "messages": [{"role": "user", "content": "x"}]}', True),
    ('{"items": [{"name": "x", "count": 2}]}', False),
    ('{"content": "x"}', False),
    ("[1, 2] を並べ替えて", False), ("role", False), ("", False), (3, False),
    (float("nan"), False),
])
def test_nested_cell(value: Any, nested: bool) -> None:
    """
    発言の並びのセルと, それを文字にしたセルを, 1 つの文と見分ける
    """
    assert is_nested(value) is nested


def test_texts_need_table() -> None:
    """
    1 件の中身で学ぶデータの名前は, 文の列として使えない
    """
    faults = read_compose(f"qa: 文 text\n{POLICY}", LOSS, None,
                          {"text": None}).faults
    assert ["表の列です" in fault.sentence for fault in faults] == [True]


@pytest.mark.parametrize("kind", list(DRAFTS))
def test_draft_is_correct(kind: str) -> None:
    """
    入れる式の例は, そのままで直す所が無い
    """
    reading = read_compose(*(DRAFTS[kind][name] for name in FIELDS), COLUMNS)
    assert reading.faults == []


@pytest.mark.parametrize(("form", "kind"), [
    ({"clues": ["labels"]}, "answers"),
    ({"clues": ["human"]}, "preference"),
    ({"clues": ["labels", "human"]}, "preference"),
    ({"clues": ["teacher"]}, "distill"),
    ({"clues": ["self"], "keeps": ["work"]}, "texts"),
    ({"clues": ["human"], "shapes": ["program"]}, "preference"),
])
def test_tuning_is_guided_to_formulas(form: dict, kind: str) -> None:
    """
    続きを書く形の言語モデルの調整は, 式で組み立てる役割と, 手がかりに合う例に
    なる
    """
    problem = shaped(**form)
    assert get_value(problem, f"{PART}.role") == COMPOSE
    assert written_of(problem) == [DRAFTS[kind][name] for name in FIELDS]
    support = form_support(problem)
    assert support["status"] == "partial"
    assert "続きを書く形の言語モデル" in support["text"]
    assert "例を入れました" in support["next"][0]


@pytest.mark.parametrize("form", [
    {"clues": ["labels"], "keeps": ["answers"]},
    {"clues": ["labels"], "materials": ["image"]},
    {"clues": ["labels"], "materials": ["audio"]},
    {"clues": ["reward"]},
    {"clues": ["labels"], "materials": ["table"], "shapes": ["value"]},
])
def test_other_forms_keep_templates(form: dict) -> None:
    """
    翻訳や要約, 画像の説明, 書き起こし, 報酬から学ぶ課題, 表の予測は, 式の例を
    入れず, 今までの雛形のまま
    """
    problem = shaped(**form)
    assert get_value(problem, f"{PART}.role") != COMPOSE
    assert written_of(problem) == [None] * 3


def test_translation_tells_other_way() -> None:
    """
    文を出す雛形が合う課題では, 続きを書く形のモデルの選び方も伝え, 選べば例が
    入る
    """
    problem = shaped(clues=["labels"], keeps=["answers"])
    support = form_support(problem)
    assert support["status"] == "ready"
    assert any("続きを書く形の言語モデル" in note for note in support["notes"])
    chosen = answer(problem, f"{PART}.role", COMPOSE)
    assert written_of(chosen)[0] == DRAFTS["answers"]["names"]


def test_draft_follows_answers() -> None:
    """
    手を入れていない例は, 答え直すと入れ替わり, 合わなくなれば消える. 書き替え
    た式は残る
    """
    problem = shaped(clues=["human"])
    again = answer(problem, f"{PART}.clues", ["teacher"])
    assert written_of(again)[0] == DRAFTS["distill"]["names"]
    image = answer(problem, f"{PART}.materials", ["image"])
    assert written_of(image) == [None] * 3
    own = answer(problem, f"{PART}.compose.names", f"{TALK}\n{POLICY}")
    later = answer(own, f"{PART}.clues", ["teacher"])
    assert written_of(later) == written_of(own)
    assert not any("例を入れました" in text
                   for text in form_support(later)["next"])


@pytest.mark.parametrize("kind", list(CLUES))
def test_project_files(kind: str, tmp_path: Path) -> None:
    """
    列とモデルの名前だけを書き替えれば, 学習のコードを書き出せる
    """
    table = write_talks(tmp_path, count=60)
    problem = tuned(kind, table, tmp_path / "copies", "Qwen/Small",
                    "Qwen/Large")
    needs = handoff(problem)["needs"]
    assert needs["data"]["needed"] and needs["train"]["needed"]

    # 使わない列だけを落として, 文は文のまま書き出す
    start = recipe_from(problem)
    dropped = start["recipe"]["steps"][0]["columns"]
    assert "score" in dropped and start["recipe"]["task"] == "none"
    assert any("文のまま書き出します" in note for note in start["notes"])

    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert max(map(len, script.splitlines())) <= 79
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert set(config["data"]["names"].values()) == {
        column for item in config["compose"]["sequences"].values()
        for column in item.values()
    }
    assert config["trainer"]["checkpoint"]["final_trainable_only"] is True
    models = {name: row["pretrained"]
              for name, row in config["networks"].items()}
    assert models == ({"teacher": "Qwen/Large", "student": "Qwen/Small"}
                      if kind == "distill" else {"policy": "Qwen/Small"})

    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "written_test" in readme and "trained_weights.pt" in readme

    # 既製のモデルだけの課題では, モデルの段階ですることは無い
    steps = next_steps(problem)
    assert steps is not None
    assert [step["stage"] for step in steps] == ["data", "train"]
    assert "文の列は、文のまま書き出してください" in steps[0]["text"]
    assert "問いの列でグループごとにしてください" in readme
    assert ("teacher_text" in readme) is (kind == "distill")
    assert "scale = " in readme


@pytest.mark.parametrize("kind", list(CLUES))
def test_same_question_stays_together(kind: str, tmp_path: Path) -> None:
    """
    同じ問いの行がいくつもある表でも, 学習に使った問いで確かめないように, 問
    いの列 (問いの無い文なら, 文の列) でまとめて分ける
    """
    problem = tuned(kind, write_talks(tmp_path, count=60),
                    tmp_path / "copies", "Qwen/Small", "Qwen/Large")
    split = recipe_from(problem)["recipe"]["split"]
    assert (split["method"], split["column"]) == (
        "group", "talk" if kind == "texts" else "question"
    )
    assert split["valid"] and split["test"]


@pytest.mark.parametrize("splits", [
    ["train", "val", "test"], ["train", "train", "test"]
])
def test_written_split_is_kept(splits: list[str], tmp_path: Path) -> None:
    """
    分け方が書いてある表は, 問いの列でまとめずに, 書いてあるとおりに分ける. 検証
    用が無ければ, 学習のコードが, 学習用の問いの一部を検証用にする
    """
    table = write_talks(tmp_path, count=60)
    pd.read_csv(table).assign(split=splits * 20).to_csv(table, index=False)
    problem = tuned("answers", table, tmp_path / "copies", "Qwen/Small")
    drafted = recipe_from(problem)
    assert drafted["recipe"]["split"] == {"method": "given", "column": "split"}
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "列「split」に書いてある分け方のとおりに" in readme
    for text in ("".join(drafted["notes"]), readme):
        assert "グループごとに" not in text
    script = (project / "train.py").read_text(encoding="utf-8")
    assert ('asked = whole["question"]' in script) is ("val" not in splits)
    compile(script, "train.py", "exec")


def test_texts_are_read_as_written(tmp_path: Path) -> None:
    """
    文として学ぶ列は, 数や欠損に見える文も, ファイルにある文字のまま渡す. ほ
    かの式の課題の読み方は変えない
    """
    eda = pytest.importorskip("ml_eda")
    table = tmp_path / "codes.csv"
    rows = [f"{index:03},{word}" for index, word in enumerate(
        ["None", "1.50", "TRUE", "007"] * 10
    )]
    table.write_text("\n".join(["question,answer", *rows]), encoding="utf-8")
    problem = tuned("answers", table, tmp_path / "copies", "Qwen/Small")
    load = recipe_from(problem)["load"]
    assert load["options"]["as_written"] == ["question", "answer"]
    assert written_columns(problem) == ["question", "answer"]
    frame = eda.load_data(load["path"], loader=load["loader"],
                          **load["options"]).frame
    assert list(frame["answer"][:4]) == ["None", "1.50", "TRUE", "007"]
    assert frame["question"][7] == "007"

    # 文の列を使わない式の課題
    table = tmp_path / "records.csv"
    table.write_text("場所,時刻,温度\n" + "0.5,0.2,1\n" * 20,
                     encoding="utf-8")
    other = composed("inverse", table, tmp_path / "copies")
    assert "as_written" not in (recipe_from(other)["load"]["options"] or {})
    assert written_columns(other) == []


@pytest.mark.parametrize("kind", list(CLUES))
def test_written_task_has_no_warning(kind: str, tmp_path: Path) -> None:
    """
    正しく書けた課題では, データを入れても, 直す所も確認を求める所も出ない
    """
    problem = tuned(kind, write_talks(tmp_path), tmp_path / "copies",
                    "Qwen/Small", "Qwen/Large")
    found = inspect_data(problem)["findings"] + check(problem)
    assert [item["message"] for item in found
            if item["level"] in ("error", "warning")] == []


def test_other_letters_are_warned(tmp_path: Path) -> None:
    """
    文の行に書いていない文字の列を式で使うと, 数に直す手順と, 文として学ぶと
    きの書き方を伝える
    """
    table = write_talks(tmp_path, count=60)
    frame = pd.read_csv(table)
    frame["kind"] = ["甲", "乙"] * 30
    frame.to_csv(table, index=False)
    problem = answer(tuned("answers", table, tmp_path / "copies",
                           "Qwen/Small"),
                     f"{PART}.compose.measures", "平均: mean(kind)")
    told, = [item["message"] for item in inspect_data(problem)["findings"]
             if item["id"] == f"{PART}.compose.names"]
    assert told.startswith("式で使う列 kind は、数の列ではありません。")
    assert "「ラベルエンコード」" in told and "「qa: 文 問いの列" in told


@pytest.mark.parametrize("name", ["talks.jsonl", "talks.csv"])
def test_messages_need_talk_line(name: str, tmp_path: Path) -> None:
    """
    発言の並びの列を文として使うと, 書き出す前に, 会話の行に替えるように伝え
    る
    """
    pytest.importorskip("ml_eda")
    messages = [spoken(f"q{index}", f"a{index}") for index in range(20)]
    table = tmp_path / name
    if name.endswith("csv"):
        pd.DataFrame({"talk": map(str, messages), "length": 2}).to_csv(
            table, index=False
        )
    else:
        table.write_text("\n".join(
            json.dumps({"talk": row}) for row in messages
        ), encoding="utf-8")
    problem = tuned("texts", table, tmp_path / "copies", "Qwen/Small")
    names = f"{PART}.compose.names"
    assert "doc: 会話 talk" in get_value(problem, names)
    problem = answer(problem, names, get_value(problem, names).replace(
        "会話 talk", "文 talk"
    ))
    told = [item for item in inspect_data(problem)["findings"]
            if item["level"] == "error"]
    assert [item["id"] for item in told] == [names]
    assert "行を「会話 talk」に替えると" in told[0]["message"]
    with pytest.raises(ValueError, match="「会話 talk」に替えると"):
        make_project(problem, tmp_path / "project")


def test_spaced_column_is_named(tmp_path: Path) -> None:
    """
    空白のある列の名前をそのまま書いた行には, 式で使う名前を添える
    """
    pytest.importorskip("ml_eda")
    table = tmp_path / "talks.csv"
    pd.DataFrame({"user input": ["a", "b"] * 10, "reply": ["c", "d"] * 10}
                 ).to_csv(table, index=False)
    problem = attach_data(shaped(clues=["labels"]), str(table),
                          copy_to=str(tmp_path / "copies"))
    for field, text in (
        ("names", f"qa: 文 user input に続けて reply\n{POLICY}"),
        ("terms", LOSS)
    ):
        problem = answer(problem, f"{PART}.compose.{field}", text)
    told = [message for _, message in compose_faults(problem)]
    assert any("「user input」は user_input と書いてください" in message
               for message in told)


def test_model_step_beside_ready_model(tmp_path: Path) -> None:
    """
    既製のモデルのほかに自分で形を決めるモデルがあれば, 問題を選ぶと, 自分で決
    めるモデルの定義が開く
    """
    problem = tuned("answers", write_talks(tmp_path, count=60),
                    tmp_path / "copies", "Qwen/Small")
    for field, line in (("names", "x: 0..1\ng: モデル x -> 1"),
                        ("terms", "size: mean(g(x)^2)")):
        key = f"{PART}.compose.{field}"
        problem = answer(problem, key, f"{get_value(problem, key)}\n{line}")
    steps = next_steps(problem)
    assert steps is not None
    texts = {step["stage"]: step["text"] for step in steps}
    assert texts["model"].startswith(
        "既製のモデル (models/policy.yaml) は、既製の重みを読んで学習します。"
        "何もしなければ、標準の定義 (models/g.yaml) で学習します。"
    )
    assert "定義 (models/g.yaml) が開く" in texts["model"]
    assert "models/ の下の名前" not in texts["model"]
    make_project(problem, tmp_path / "project")
    place = record_project(problem, tmp_path / "project")["project"]
    assert Path(place["model_spec"]).name == "g.yaml"


def test_model_definitions_are_written(tmp_path: Path) -> None:
    """
    既製のモデルの定義は, 学習する前でもモデルの作成の段階で開けるように, 先に
    書く
    """
    pytest.importorskip("ml_modelcontrol")
    table = write_talks(tmp_path, count=60)
    problem = tuned("distill", table, tmp_path / "copies", "Qwen/Small",
                    "Qwen/Large")
    written = make_project(problem, tmp_path / "project")
    for name, place in (("teacher", "Qwen/Large"), ("student", "Qwen/Small")):
        assert f"models/{name}.yaml" in written
        spec = yaml.safe_load(
            (tmp_path / f"project/models/{name}.yaml").read_text("utf-8")
        )
        assert spec["nodes"]["lm"]["params"] == {"model_name": place}


@pytest.mark.parametrize("params", [
    "\n      model_name: {0}  # 小さい方\n      revision: main",
    " {{model_name: {0}, revision: main}}  # 小さい方",
    " {{revision: main, model_name: {0}}}"
], ids=["lines", "first", "last"])
@pytest.mark.parametrize("name", ["Qwen/Small", "'Qwen/Small'",
                                  "/重み/My Drive/small"])
def test_new_name_reaches_definition(
    params: str, name: str, tmp_path: Path
) -> None:
    """
    モデルの名前を替えて同じ場所に書き出し直すと, 手で直した定義は残したまま,
    名前だけが替わる
    """
    table, project = write_talks(tmp_path, count=60), tmp_path / "project"
    problem = tuned("answers", table, tmp_path / "copies", "Qwen/Small")
    make_project(problem, project)
    spec = project / "models/policy.yaml"
    text = (
        "# 自分で書いた定義\nnodes:\n  lm:\n    unit: "
        f"hf.AutoModelForCausalLM\n    params:{params}\n"
    )
    spec.write_text(text.format(name), encoding="utf-8")
    key = f"{PART}.compose.names"
    renamed = answer(problem, key, get_value(problem, key).replace(
        "Qwen/Small", "Qwen/Next"
    ))
    assert "models/policy.yaml" in make_project(renamed, project,
                                                overwrite=True)
    assert spec.read_text(encoding="utf-8") == text.format('"Qwen/Next"')

    # 名前が同じなら, 1 文字も変えない
    assert "models/policy.yaml" not in make_project(renamed, project,
                                                    overwrite=True)


@pytest.mark.parametrize("text", [
    "nodes: [", "- a", "nodes: {g: {unit: Linear, params: {}}}",
    "nodes: {a: {unit: hf.AutoModelForCausalLM, params: {}}}"
])
def test_other_definition_is_left(text: str, tmp_path: Path) -> None:
    """
    既製のモデルの名前が読めない定義は, 書き替えない (直す所は, 学習のコード
    が伝える)
    """
    spec = tmp_path / "policy.yaml"
    spec.write_text(text, encoding="utf-8")
    assert not rename_ready(spec, "Qwen/Next", tmp_path)
    assert spec.read_text(encoding="utf-8") == text


def test_whole_weights_are_learned_slowly(tmp_path: Path) -> None:
    """
    全ての重みを学習するときは, LoRA より小さい学習率で, 半精度を使わない. 学
    習率は, YAML を読むどのライブラリでも数になる書き方にする
    """
    table = write_talks(tmp_path, count=60)
    problem = tuned("answers", table, tmp_path / "copies", "Qwen/Small")
    names = get_value(problem, f"{PART}.compose.names")
    whole = answer(problem, f"{PART}.compose.names",
                   names.replace(", LoRA 8", ""))
    rates, scripts, needs = [], [], []
    for name, item in (("lora", problem), ("whole", whole)):
        make_project(item, tmp_path / name)
        text = (tmp_path / name / "configs/default/train.yaml").read_text(
            encoding="utf-8"
        )
        config = yaml.safe_load(text)
        rates.append(config["optimizer"]["params"]["lr"])
        needs.append("peft" in config["requires"])
        scripts.append((tmp_path / name / "train.py").read_text("utf-8"))
    assert rates[1] < rates[0]
    assert [".float()" in script for script in scripts] == [False, True]
    assert needs == [True, False]


def test_other_formulas_do_not_change(tmp_path: Path) -> None:
    """
    言語モデルを使わない式の課題には, 文の節も tokenizer も書かない
    """
    for name in FORMULAS:
        if name in ("squeeze", "inverse", "stores", "waves", "halves",
                    "scene", "hologram"):
            continue
        project = tmp_path / name
        make_project(composed(name), project)
        script = (project / "train.py").read_text(encoding="utf-8")
        config = yaml.safe_load(
            (project / "configs/default/train.yaml").read_text("utf-8")
        )
        assert "transformers" not in script and "language" not in config
        assert "checkpoint" not in config["trainer"]
