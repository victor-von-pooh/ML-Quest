# 役割「式で組み立てる」の, 資料と質問のように 2 つ以上の列をつないで問いにする
# 言語モデルの課題のテスト. 書いた行の読み方, 分け方, 書き出すコードのつなぎ方を
# 確かめ, 小さな言語モデルの学習と推論を通す
import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

from ml_quest import (
    answer, check, get_value, inspect_data, make_project, next_steps,
    recipe_from
)
from ml_quest.compose_joints import gathered_column
from ml_quest.compose_role import read_composed, written_columns
from speaking import PART, save_speaker, tuned, write_talks
from test_assembly import load_script
from test_compose_training import export_dataset
from test_compose_tuning import TRAINING, bundle_of, results_of, train


def write_notes(root: Path, count: int = 60, **columns: Any) -> Path:
    """
    資料と質問と答えの表を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    count: int = 60
        件数
    columns: Any
        替えるか足す列

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    frame = pd.read_csv(write_talks(root, count), dtype=str)
    path = root / "notes.csv"
    pd.DataFrame({
        "資料": [f"{index % 30 + 11}" for index in range(count)],
        "質問": frame["question"], "答え": frame["answer"], **columns
    }).to_csv(path, index=False)

    return path


def asked(
    table: Path, copies: Path, model: Any = "Qwen/Small",
    line: str = "qa: 文 資料, 質問 に続けて 答え"
) -> dict:
    """
    2 つの列を問いにする課題の, 問題の設定を作る関数

    Parameters
    ----------
    table: Path
        手元の表
    copies: Path
        データをコピーする場所
    model: Any = "Qwen/Small"
        学習するモデル
    line: str = "qa: 文 資料, 質問 に続けて 答え"
        文の行

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = tuned("answers", table, copies, model)
    names = get_value(problem, f"{PART}.compose.names")
    assert "qa: 文 question に続けて answer" in names
    problem = answer(problem, f"{PART}.compose.names", names.replace(
        "qa: 文 question に続けて answer", line
    ))

    return problem


@pytest.mark.parametrize("line", [
    "qa: 文 資料, 質問 に続けて 答え", "qa：文　資料、質問に続けて　答え",
    "qa: 文 資料,質問 に続けて 答え", "qa: 文 資料 に続けて 質問 に続けて 答え"
])
def test_two_columns_make_one_question(line: str, tmp_path: Path) -> None:
    """
    問いの列を並べて書けて, 表の列は分けたまま, 書いてある文字のとおりに読む. ど
    ちらかが空の件があっても, 直す所にしない
    """
    table = write_notes(tmp_path, 資料=[None, "007"] * 30)
    problem = asked(table, tmp_path / "copies", line=line)
    reading = read_composed(problem)
    assert not reading.faults and not reading.notes
    assert reading.sequences == {
        "qa": {"prompt": "資料_質問_joined", "answer": "答え"}
    }
    assert reading.joints == {"資料_質問_joined": ["資料", "質問"]}
    assert written_columns(problem) == ["資料", "質問", "答え"]
    load = recipe_from(problem)["load"]
    assert load["options"]["as_written"] == ["資料", "質問", "答え"]
    found = inspect_data(problem)["findings"] + check(problem)
    assert not any(item["level"] == "error" or "資料" in item["message"]
                   for item in found)


@pytest.mark.parametrize(("line", "told"), [
    ("qa: 文 資料, 資料 に続けて 答え", "違う列を「, 」で並べます"),
    ("qa: 文 資料, 質問", "「文 資料, 質問 に続けて 答え」のように"),
    ("qa: 文 資料, に続けて 答え", "違う列を「, 」で並べます"),
    ("qa: 文 資料と質問 に続けて 答え",
     "「文 資料, 質問 に続けて …」のように、「, 」で並べてください"),
    ("qa: 文 資料, 問 に続けて 答え", "問 という名前がありません。"),
    ("qa: 文 資料, 答え に続けて 答え", "問いとしても、答えとしても"),
])
def test_wrong_columns_are_told(line: str, told: str, tmp_path: Path) -> None:
    """
    並べ方の間違いと, 表に無い列を, 直し方と一緒に伝える
    """
    problem = asked(write_notes(tmp_path), tmp_path / "copies", line=line)
    faults = [fault.sentence for fault in read_composed(problem).faults]
    assert any(told in fault for fault in faults), faults


def test_same_name_as_the_question_is_told(tmp_path: Path) -> None:
    """
    つないだ問いと同じ名前の列があれば, 上書きする前に伝える
    """
    table = write_notes(tmp_path, 資料_質問_joined=["a"] * 60)
    fault, = read_composed(asked(table, tmp_path / "copies")).faults
    assert "データに 資料_質問_joined という列があります" in fault.sentence


def test_column_is_shared_by_two_rows(tmp_path: Path) -> None:
    """
    つなぐ列は, ほかの文の行で 1 つの列としても使える
    """
    omegaconf = pytest.importorskip("omegaconf")
    pytest.importorskip("ml_found.compose")
    problem = asked(
        write_notes(tmp_path), tmp_path / "copies",
        line="qa: 文 資料, 質問 に続けて 答え\nmore: 文 質問 に続けて 答え"
    )
    assert read_composed(problem).faults == []
    project = tmp_path / "project"
    make_project(problem, project)
    script: Any = load_script(project, "shared_train")
    assert script.text_uses(omegaconf.OmegaConf.load(
        project / "configs/default/train.yaml"
    )) == {"資料": "part", "質問": "prompt", "資料_質問_joined": "prompt",
           "答え": "answer"}


@pytest.mark.parametrize(("facts", "chosen"), [
    ({"資料": {"alike": 0.01}, "質問": {"alike": 0.0}}, "資料"),
    ({"資料": {"alike": 0.4}, "質問": {"alike": 0.01}}, "質問"),
    ({"資料": {"alike": 0.01, "lacking": True}, "質問": {"alike": 0.0}},
     "質問"),
    ({"資料": {"alike": 0.4}, "質問": {"alike": 0.3}}, "質問"),
    ({"資料": {"alike": 0.2, "lacking": True},
      "質問": {"alike": 0.01, "lacking": True}}, "質問"),
    ({"質問": {"alike": 0.0}}, "質問"),
    ({"質問": {"alike": 0.0, "lacking": True}}, "資料"),
    ({}, "資料")
])
def test_rows_are_gathered_by_one_column(facts: dict, chosen: str) -> None:
    """
    同じ資料が学習用と検証用の両方に入らないように, 初めに書いた列でまとめる. ほ
    とんど同じ文の列と, 空の件がある列と, 記録の無い数の列は, ほかの列があれば飛
    ばす
    """
    assert gathered_column(["資料", "質問"], facts) == chosen


def test_project_joins_columns(tmp_path: Path) -> None:
    """
    書き出すプロジェクトは, 列を分けたまま受け取って, 学習のコードがつなぐ. 分け
    方の列は, データの分析の手順とその説明でそろう
    """
    table = write_notes(tmp_path, 資料=[f"第 {index % 30} 章"
                                      for index in range(60)])
    problem = asked(table, tmp_path / "copies")
    start = recipe_from(problem)
    split = start["recipe"]["split"]
    assert (split["method"], split["column"]) == ("group", "資料")
    notes = "".join(start["notes"])
    assert "「資料」が同じ行がいつも同じ側に" in notes
    assert "どれか 1 つに値があれば、ほかは空でもかまいません" in notes

    project = tmp_path / "project"
    make_project(problem, project)
    text = (project / "train.py").read_text("utf-8")
    ast.parse(text)
    assert max(map(len, text.splitlines())) <= 79
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text("utf-8")
    )
    assert config["data"]["names"] == {
        "資料": "資料", "質問": "質問", "答え": "答え"
    }
    assert config["language"]["joined"] == {
        "資料_質問_joined": ["資料", "質問"]
    }
    assert config["compose"]["sequences"] == {
        "qa": {"prompt": "資料_質問_joined", "answer": "答え"}
    }
    readme = (project / "README.md").read_text("utf-8")
    assert "問いにつなぐ列の 1 つでグループごとにしてください" in readme
    steps = next_steps(problem)
    assert steps is not None
    assert [step["stage"] for step in steps] == ["data", "train", "infer"]


def test_single_question_keeps_the_code(tmp_path: Path) -> None:
    """
    問いの列が 1 つなら, つなぐ処理を書き出さない
    """
    problem = asked(write_notes(tmp_path), tmp_path / "copies",
                    line="qa: 文 質問 に続けて 答え")
    project = tmp_path / "project"
    make_project(problem, project)
    text = (project / "train.py").read_text("utf-8")
    config = (project / "configs/default/train.yaml").read_text("utf-8")
    assert "join_columns" not in text and "\"part\"" not in text
    assert "joined" not in text + config


class Letters:
    # 1 文字を 1 つの番号にする tokenizer (対話の書き方で, 発言を印で囲む)
    chat_template, eos_token_id = "書き方", 0

    def __call__(self, text: str, add_special_tokens: bool) -> dict:
        """
        文を番号の並びにする関数
        """
        ids = {"input_ids": [ord(letter) for letter in text]}

        return ids

    def apply_chat_template(
        self, messages: list, tokenize: bool, add_generation_prompt: bool
    ) -> str:
        """
        発言の並びを 1 つの文にする関数
        """
        text = "".join(f"<{item['role']}>{item['content']}"
                       for item in messages) + "<assistant>"

        return text


@pytest.fixture
def script(tmp_path: Path) -> Any:
    """
    2 つの列をつなぐ学習のコードと, その設定を読む関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    loaded: Any
        学習のコード (cfg に設定)
    """
    omegaconf = pytest.importorskip("omegaconf")
    pytest.importorskip("ml_found.compose")
    project = tmp_path / "project"
    make_project(asked(write_notes(tmp_path), tmp_path / "copies"), project)
    loaded: Any = load_script(project, "joined_train")
    loaded.cfg = omegaconf.OmegaConf.load(
        project / "configs/default/train.yaml"
    )

    return loaded


def test_training_and_inference_read_the_same(
    script: Any, tmp_path: Path
) -> None:
    """
    空白だけのセル, 改行で終わるセル, 欠損のある表から, 学習のコードと推論パッケ
    ージは, 1 字も違わない文を作る
    """
    inference = pytest.importorskip("ml_inference.predict")
    language = pytest.importorskip("ml_inference.language")
    cells = [
        ("資料", "質問"), ("資料\n", "質問\n\n"), ("  ", "質問"),
        ("資料", " \t"), (None, "質問"), ("資料", None),
        ("一\n\n二\r\n", " 三 "), ("\n資料", "\n質問"), ("007", "1.50"),
        ("None", "NA"), ("\u3000資料\u3000", "質問\u3000")
    ] * 6
    table = write_notes(
        tmp_path, len(cells), 資料=[note for note, _ in cells],
        質問=[ask for _, ask in cells],
        答え=[f"{index:03}" for index in range(len(cells))]
    )

    # 学習に渡る文. 分割に依らずに, 答えの列で行を合わせる
    problem = asked(table, tmp_path / "again")
    project = tmp_path / "exported"
    make_project(problem, project)
    export_dataset(problem, project)
    dataset = script.load_dataset(project / "outputs/dataset")
    learned: dict[str, str] = {}
    for split in dataset.frames:
        values = script.split_values(
            dataset, split, dict(script.cfg.data.names),
            script.text_uses(script.cfg)
        )
        joined = script.join_columns(script.cfg, {split: values})[split]
        learned |= dict(zip(joined["答え"], joined["資料_質問_joined"]))

    # 推論に渡る文
    settings = {"column": "資料, 質問", "columns": ["資料", "質問"]}
    bundle = SimpleNamespace(info={"language": settings}, kind="text",
                             dataset=SimpleNamespace(info={}))
    for source in (table, pd.DataFrame(cells, columns=["資料", "質問"])):
        frame = inference.read_joined(bundle, source, None)
        given = list(language.joined_texts(settings, frame))
        assert [learned[f"{index:03}"] for index in range(len(cells))] == given
    assert given[:7] == [
        "資料\n\n質問", "資料\n\n質問", "質問", "資料", "質問", "資料",
        "一\n\n二\n\n三"
    ]


def test_question_is_never_cut(script: Any) -> None:
    """
    長い資料の後ろの質問が落ちたまま学ばないように, 上限を超える件は切らずに除
    く. 問いの列がどれも空の件も除いて, 理由ごとに数える
    """
    frame = pd.DataFrame({
        "資料": ["あ" * 5, "あ" * 90, None, " ", None],
        "質問": ["いくつ", "いくつ", "いくつ", None, "なに"],
        "答え": ["3", "3", "4", "5", "6"]
    })
    dataset = SimpleNamespace(frames={"train": frame})
    cfg, uses = script.cfg, script.text_uses(script.cfg)
    cfg.language.max_tokens = 60
    tensors = {"train": script.split_values(
        dataset, "train", dict(cfg.data.names), uses
    )}
    found, samples, notes, counted = script.number_texts(
        cfg, Letters(), tensors
    )
    texts = ["あああああ\n\nいくつ", "いくつ", "なに"]
    assert ["".join(map(chr, ids))
            for ids in found["train"]["資料_質問_joined"]] == [
        f"<user>{text}<assistant>" for text in texts
    ]
    assert set(found["train"]) == {"資料_質問_joined", "答え"}
    assert [sample["text"] for sample in samples] == texts
    assert counted["train"] == (5, {
        1: "トークンの数が上限の 60 を超える", 3: "問いの列がどれも空"
    }, {}) and notes == []


def test_repeated_questions_name_every_column(script: Any) -> None:
    """
    学習用と同じ問いが検証用にもあれば, つないだ列の名前を全て伝える
    """
    values = {"資料": ["あ", "い"], "質問": ["一", "二"], "答え": ["1", "2"]}
    *_, notes, _ = script.number_texts(
        script.cfg, Letters(), {"train": values, "valid": values}
    )
    note, = notes
    assert "2 件のうち 2 件は、列 資料、質問 の文が学習用にもある" in note
    assert note.endswith("そのうちの 1 つの列で分けてください。")


def test_missing_answer_stops(
    script: Any, capsys: pytest.CaptureFixture
) -> None:
    """
    空でもよいのは, つなぐ列だけ. 答えの欠けた件は, 今までと同じく止めて伝える
    """
    frame = pd.DataFrame({"資料": ["あ"], "質問": ["一"], "答え": [None]})
    with pytest.raises(SystemExit) as stopped:
        script.split_values(
            SimpleNamespace(frames={"train": frame}), "train",
            dict(script.cfg.data.names), script.text_uses(script.cfg)
        )
    told = "".join([str(stopped.value), *capsys.readouterr()])
    assert "列 答え に、欠けた値があります" in told and "資料" not in told


def test_bundle_receives_every_column(script: Any, tmp_path: Path) -> None:
    """
    推論パッケージには, つなぐ順に並べた, 表の列の名前を渡す
    """
    script.add_language_bundle = made = Mock(return_value={"reason": None})
    script.make_inference(
        script.cfg, SimpleNamespace(run_dir=str(tmp_path), logger=Mock()),
        Letters(), {"policy": "モデル"}, [{"ids": [1], "text": "あ\n\n一"}],
        {"policy": ["1"]}
    )
    call, = made.call_args_list
    assert call.kwargs["column"] == ["資料", "質問"] and call.kwargs["chat"]
    assert call.kwargs["written"] == [{"text": "あ\n\n一", "reply": "1"}]


def test_tuned_model_reads_both_columns(tmp_path: Path) -> None:
    """
    2 つの列をつないで学習した言語モデルは, 学習に使っていない問いに決めた形の答
    えを書く. 推論の段階では, 同じ 2 列の表を渡すと, 学習の終わりと同じ文を書く
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    table = write_notes(tmp_path, 1200, 資料=[
        None if index % 5 == 0 else f"{index % 80 + 11}"
        for index in range(1200)
    ])
    run = train(asked(table, tmp_path / "copies", save_speaker(tmp_path)),
                tmp_path / "project")
    rows = results_of(run)["written_test"]
    before, after = (sum(row[key] == row["target"] for row in rows)
                     for key in ("before", "prediction"))
    assert len(rows) == 8 and after >= 7 and before < after

    # 列の並びが違う表でも, 学習の終わりと同じ文を書く
    bundle = bundle_of(run)
    assert bundle.info["language"]["columns"] == ["資料", "質問"]
    parts = [row["prompt"].split("\n\n") for row in rows]
    given = pd.DataFrame({
        "番号": range(8), "質問": [part[-1] for part in parts],
        "資料": [part[0] if len(part) > 1 else None for part in parts]
    })
    frame = inference.predict(bundle, given)
    assert list(frame["prediction"]) == [row["prediction"] for row in rows]
    with pytest.raises(ValueError, match="列「資料」がありません"):
        inference.predict(bundle, given.drop(columns="資料"))
