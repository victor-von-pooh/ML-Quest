"""
出力が文の課題 (文から文を出す翻訳) を, 型 assembly で書き出して学習する
テスト

小さな Marian を手元に保存し (ネットワークを使わない), 元の文を 1 ファイル
1 文で置いたフォルダと正解の文の表 metadata.csv か, 元の文と正解の文を
並べた 1 つの表でデータセットを書き出して, 学習済みの重みを全体で微調整する.
判定の表に微調整の前のモデルの行があることと, 推論パッケージの確認までを
見る
"""

import copy
import json
from pathlib import Path
import sys

import pytest
import yaml

from ml_quest import (
    answer, apply_recipe, attach_data, check, check_model_contract,
    content_kind_of, example_problem, get_value, handoff, inspect_data,
    make_project, model_contract, new_problem, project_error, questions,
    recipe_from, record_project, skeleton_type
)
from ml_quest.problem import reading_options, set_value
from ml_quest.questions import TEXT_COLUMN
from ml_quest.skeleton import assembly_reason

# 学習の呼び方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import run_train  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 学習に要るライブラリ
TRAINING = ("torch", "transformers", "tokenizers", "ml_eda", "ml_found",
            "ml_inference", "ml_modelcontrol")

# 元の文 (英語) と正解の文 (日本語のひらがな) の組. 勧める例 (日本語から
# 英語) とは向きが逆だが, 重みは手元の小さな Marian に替えるので問わない
PAIRS = [
    ("good morning", "おはよう"), ("good night", "おやすみ"),
    ("thank you", "ありがとう"), ("hello", "こんにちは"),
    ("see you", "またね"), ("yes", "はい"), ("no", "いいえ"),
    ("water", "みず"), ("dog", "いぬ"), ("cat", "ねこ"),
]

# 文のファイルの件数
SENTENCES = 20

# 正解の文の列の名前 (metadata.csv と pairs.csv の列)
TARGET = "translation"

# 表の中の元の文の列の名前 (pairs.csv の列)
SOURCE = "source"


def save_tiny_marian(root: Path, transformers: object) -> Path:
    """
    1 文字 1 語の語彙を持つ小さな Marian と tokenizer を保存する関数
    (学習済みの重みの代わり)

    tokenizer は文の先頭に番号を付けないので, 生成の始まりの番号はモデルの
    設定 (decoder_start_token_id) だけが持つ

    Parameters
    ----------
    root: Path
        保存する場所
    transformers: object
        transformers のモジュール

    Returns
    ----------
    path: Path
        保存したディレクトリ (モデルの名前に使う)
    """
    # 特別な番号と, 元の文と正解の文の全ての文字. 文の終わりに </s> を足す
    tokenizers = pytest.importorskip("tokenizers")
    path = root / "tiny-marian"
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "▁": 3}
    for char in sorted({char for pair in PAIRS for text in pair
                        for char in text if char != " "}):
        vocab.setdefault(char, len(vocab))
    inner = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab=vocab, unk_token="<unk>")
    )
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Sequence([
        tokenizers.pre_tokenizers.Metaspace(),
        tokenizers.pre_tokenizers.Split("", "isolated"),
    ])
    inner.decoder = tokenizers.decoders.Metaspace()
    inner.post_processor = tokenizers.processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    module: object = transformers
    tokenizer = module.PreTrainedTokenizerFast(  # type: ignore
        tokenizer_object=inner, pad_token="<pad>", eos_token="</s>",
        unk_token="<unk>"
    )
    tokenizer.save_pretrained(path)

    # 隠れ層 16 の 1 層ずつ. 始まりの番号は詰め物と同じ 0 (Marian と同じ)
    config = module.MarianConfig(  # type: ignore
        vocab_size=len(tokenizer), d_model=16, encoder_layers=1,
        decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
        max_position_embeddings=64, pad_token_id=0, eos_token_id=1,
        decoder_start_token_id=0, forced_eos_token_id=1
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = module.MarianMTModel(config)  # type: ignore

    # 生成の設定は Marian と同じく, 詰め物の番号を禁じる並びで持つ
    model.generation_config.bad_words_ids = [[0]]
    model.save_pretrained(path)

    return path


def write_sentences(root: Path) -> Path:
    """
    元の文を 1 ファイル 1 文で置き, 正解の文の表を添えたフォルダを書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    folder: Path
        文のファイル (<番号>.txt) と metadata.csv (file_name と正解の文の
        列) のフォルダ
    """
    folder = root / "sentences"
    folder.mkdir(parents=True)
    lines = [f"file_name,{TARGET}"]
    for number in range(SENTENCES):
        source, target = PAIRS[number % len(PAIRS)]
        (folder / f"{number}.txt").write_text(source + "\n",
                                              encoding="utf-8")
        lines.append(f"{number}.txt,{target}")
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")

    return folder


def write_pairs(root: Path) -> Path:
    """
    元の文と正解の文を 1 行に並べた表を書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        pairs.csv (元の文 source, 正解の文 translation, 話者 speaker の列)
    """
    lines = [f"{SOURCE},{TARGET},speaker"]
    for number in range(SENTENCES):
        source, target = PAIRS[number % len(PAIRS)]
        lines.append(f"{source},{target},話者{number % 4}")
    path = root / "pairs.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return path


def translate_problem(root: Path, table: bool = False) -> dict:
    """
    文から文を出す問題の設定を作り, 文のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    table: bool = False
        True なら文のフォルダの代わりに 1 つの表を入れ, 入力の文の列に
        答える

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (正解の種類と出力の形は文, 作り方は全体の
        微調整, 指標は cer)
    """
    eda = pytest.importorskip("ml_eda")
    folder = write_pairs(root) if table else write_sentences(root)
    columns = [str(name) for name in eda.load_data(folder).frame.columns]
    problem = example_problem("解約の引き止め")
    for key, value in [
        ("information.columns", columns),
        (f"{PART}.target.kind", "text"), (f"{PART}.output", "text"),
    ]:
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(folder), copy_to=str(root / "copies"))
    for key, value in [
        (f"{PART}.target.column", TARGET),
        ("information.known", [name for name in columns if name != TARGET]),
        ("information.forbidden", []), (f"{PART}.method", "finetune"),
        (f"{PART}.evaluation.metric", "cer"),
        *([(TEXT_COLUMN, SOURCE)] if table else []),
    ]:
        problem = answer(problem, key, value)

    return problem


def target_asked(problem: dict) -> bool:
    """
    正解の列の問いが, 今の答えのもとで要るかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    asked: bool
        正解の列の問いの applies
    """
    asked = next(item["applies"] for item in questions(problem)
                 if item["id"] == f"{PART}.target.column")

    return asked


def test_translate_problem_is_assembly(tmp_path: Path) -> None:
    """
    文から文を出す問題が型 assembly になり, 目的変数の問い, 受け渡し, テンプレート
    の約束, レシピの下書き, 書き出したファイルが文の入力に合うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 型と受け渡し (部品の組, 勧める例, 監視は loss). 文のフォルダでも
    # 正解の文の列を問う
    problem = translate_problem(tmp_path)
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    assert target_asked(problem)
    stages = handoff(problem)
    assert stages["assembly"] == {"output_part": "text",
                                  "method_part": "based",
                                  "shape": "sequence",
                                  "width": "vocabulary"}
    assert stages["model"]["example"] == "pretrained_text_to_text"
    assert stages["training"]["monitor"] == "valid/loss"
    assert stages["data"]["target"] == TARGET

    # テンプレートの約束 (文の入力は input_ids と attention_mask の名前で決まる)
    contract = model_contract(problem)
    assert contract is not None
    assert [(item["name"], item["dtype"]) for item in contract["inputs"]] == [
        ("input_ids", "int64"), ("attention_mask", "int64"),
        ("decoder_input_ids", "int64"),
    ]
    spec = {"inputs": {"attention_mask": {"shape": [2, 16],
                                          "dtype": "int64"},
                       "input_ids": {"shape": [2, 16], "dtype": "int64"},
                       "decoder_input_ids": {"shape": [2, 16],
                                             "dtype": "int64"}},
            "outputs": {"logits": "marian:logits"}}
    assert check_model_contract(problem, spec) == []
    missing = copy.deepcopy(spec)
    missing["inputs"].pop("attention_mask")
    assert check_model_contract(problem, missing)

    # レシピの下書き (元の文と正解の文に, 勧める例と同じ tokenizer)
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["task"] == "none" and recipe["target"] == TARGET
    model = "Helsinki-NLP/opus-mt-ja-en"
    assert recipe["item_steps"] == [{"op": "pretrained_tokenizer",
                                     "model": model}]
    assert recipe["target_steps"] == [{"op": "pretrained_tokenizer",
                                       "model": model, "length": 128}]
    assert any(note.startswith(f"正解の文は {model} の tokenizer")
               for note in start["notes"])
    assert not any("whisper" in note.lower() for note in start["notes"])

    # 書き出したファイル (データの入力の名前を README で伝える)
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "`pretrained_text_to_text`" in readme
    assert "`input_ids`, `attention_mask` (同じ名前にする)と" in readme
    assert "文字起こし" not in readme
    compile((project / "train.py").read_text(encoding="utf-8"), "train.py",
            "exec")


def test_text_pair_needs_content(tmp_path: Path) -> None:
    """
    正解の文の列の問いが, 文の部品が受ける入力の種類 (音声, 文, 画像) に
    なるデータのときだけ出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み込みの名前を替える (点群は文の部品が受けない. 表のファイルは文と
    # して読む列を後で選ぶので問う. 読み込みの分からない表は文の列が
    # 無ければ問わない)
    problem = translate_problem(tmp_path)
    for loader, asked in [("text_lines", True), ("audio_folder", True),
                          ("image_folder", True), ("csv", True),
                          ("excel", True), ("pointcloud", False),
                          (None, False)]:
        changed = copy.deepcopy(problem)
        set_value(changed, "data.loader", loader)
        assert target_asked(changed) == asked, loader

    # 表の中の文の列を文として読む設定と, 文の列を持つ表 (元の文の列と
    # 正解の文の列を並べた表) では問う
    for key, value in [("data.options", {"text_column": "source"}),
                       ("data.text_columns", ["source", TARGET])]:
        changed = copy.deepcopy(problem)
        set_value(changed, "data.loader", None)
        set_value(changed, key, value)
        assert target_asked(changed), key


def applies_of(problem: dict, key: str) -> bool:
    """
    問いが, 今の答えのもとで要るかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    applies: bool
        questions の applies
    """
    applies = next(item["applies"] for item in questions(problem)
                   if item["id"] == key)

    return applies


def test_table_asks_text_column(tmp_path: Path) -> None:
    """
    元の文と正解の文を並べた表では, 入力の文の列を問い, 答えるとその列を
    文として読む設定が受け渡しとレシピの下書きに入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 答える前は, 目的変数と入力の文の列の両方を問い, 答えるよう案内する.
    # 短い文なので ML-EDA は文の列と見なさない (それでも問う)
    problem = translate_problem(tmp_path, table=True)
    assert problem["data"].get("text_columns") is None
    waiting = answer(problem, TEXT_COLUMN, None)
    assert target_asked(waiting) and applies_of(waiting, TEXT_COLUMN)
    message = project_error(waiting)
    assert message is not None and "入力の文の列はどれですか" in message
    reason = assembly_reason(waiting)
    assert reason is not None and reason[0] == TEXT_COLUMN
    assert "表の 1 行を 1 件の文として読みます。" in reason[1]

    # データを入れる前は, 表のファイルも使えることを添える
    empty = answer(waiting, "data.source", None)
    before = assembly_reason(empty)
    assert before is not None
    assert before[1].endswith(
        "表のファイルも、入れた後に文として読む列を選べば使えます。"
    )

    # 答えると文の入力になり, 読み方に文の列が入る. 入れたデータの読み方
    # (data.options) には写さない
    assert content_kind_of(problem) == "text"
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    assert problem["data"].get("options") is None
    stages = handoff(problem)
    assert stages["model"]["example"] == "pretrained_text_to_text"
    assert stages["data"]["source"]["options"] == {"text_column": SOURCE}
    start = recipe_from(problem)
    assert start["load"]["options"] == {"text_column": SOURCE}
    assert start["recipe"]["target"] == TARGET

    # 書き出した README の「データの分析」の手順に, 読み込みに渡す列がある
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert f"(読み込みの設定の `text_column`): `{SOURCE}`" in readme

    # 入力の文の列を目的変数に選んだレシピは, 読み込みが入力に使う列として
    # 断る
    applied = apply_recipe(problem, {**start["recipe"], "target": SOURCE})
    assert any(item["level"] == "error" and item["message"].startswith(
        f"{SOURCE} はデータの読み込みが付けた列"
    ) for item in applied["conflicts"])


def test_pairs_settle_text_template() -> None:
    """
    訳や要約を対訳のようなデータで学ぶ課題が, 部品の答えだけで「予測する」の
    文のテンプレートに決まることを確かめる関数 (「生成する」では文のテンプレートを書き出せ
    ない)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 成果物を「生成物」と答えても同じ
    for kept in ("work", "answers"):
        problem = answer(new_problem("要約"), "issue.kind", "build")
        problem = answer(problem, "ml.use", True)
        for axis, value in (("keeps", kept), ("materials", "text"),
                            ("shapes", "text"), ("clues", "labels")):
            problem = answer(problem, f"{PART}.{axis}", [value])
        found = {name: get_value(problem, f"{PART}.{name}")
                 for name in ("role", "target.kind", "output",
                              "target.source")}
        assert found == {"role": "predict", "target.kind": "text",
                         "output": "text", "target.source": "column"}


def test_table_text_column_dropped(tmp_path: Path) -> None:
    """
    正解の種類, 出力の形か読み込みを変えて入力の文の列を問わなくなったら,
    残った答えで文として読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 列の予測, 文を出さない出力, 文のフォルダ, 点群では問わない
    problem = translate_problem(tmp_path, table=True)
    for key, value, kind in [(f"{PART}.target.kind", "column", None),
                             (f"{PART}.output", "class", None),
                             ("data.loader", "text_lines", "text"),
                             ("data.loader", "pointcloud", "pointcloud")]:
        changed = copy.deepcopy(problem)
        set_value(changed, key, value)
        assert not applies_of(changed, TEXT_COLUMN), value
        assert content_kind_of(changed) == kind, value
        assert reading_options(changed) is None, value

    # 読み込みの設定で文の列を決めた表は, もう決まっているので問わない
    fixed = copy.deepcopy(problem)
    set_value(fixed, "data.options", {"text_column": TARGET})
    assert not applies_of(fixed, TEXT_COLUMN)
    assert reading_options(fixed) == {"text_column": TARGET}


def test_table_text_column_checked(tmp_path: Path) -> None:
    """
    入力の文の列が目的変数と同じか, 入れた表に無いときに, 直すよう伝える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正しい答えでは確認が無い
    problem = translate_problem(tmp_path, table=True)
    assert not [item for item in check(problem) if item["id"] == TEXT_COLUMN]

    # 目的変数と同じ列
    same = answer(problem, TEXT_COLUMN, TARGET)
    found = [item for item in check(same) if item["id"] == TEXT_COLUMN]
    assert [item["level"] for item in found] == ["error"]
    assert f"同じ列 {TARGET} です。" in found[0]["message"]
    assert project_error(same) is not None

    # 入れ直した表に無い列 (答えるときも断る)
    with pytest.raises(ValueError, match="使えるデータの列にありません"):
        answer(problem, TEXT_COLUMN, "text")
    moved = copy.deepcopy(problem)
    set_value(moved, TEXT_COLUMN, "text")
    found = [item for item in check(moved) if item["id"] == TEXT_COLUMN]
    assert [item["level"] for item in found] == ["error"]
    assert "text は使えるデータの列にありません" in found[0]["message"]


def test_table_replaced_by_other_names(tmp_path: Path) -> None:
    """
    列の名前が違う表に入れ直すと, 古い列のエラーが残ったまま, 答え直す
    ための候補が出て, 候補で答え直すと文の入力に戻ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 列の名前だけを変えた表に入れ直す
    problem = translate_problem(tmp_path, table=True)
    text = Path(problem["data"]["source"]).read_text(encoding="utf-8")
    other = tmp_path / "renamed.csv"
    other.write_text(text.replace(f"{SOURCE},{TARGET},speaker", "en,ja,who"),
                     encoding="utf-8")
    moved = attach_data(problem, str(other), copy_to=str(tmp_path / "copies"))

    # 無い列は読み方に足さず, 表として読めて, 2 つの問いの候補が出る
    assert reading_options(moved) is None
    found = inspect_data(moved)
    assert found is not None and found["overview"]["columns"] == 3
    values = {item["id"]: item["values"] for item in found["suggestions"]}
    names = ["en", "ja", "who"]
    assert values[f"{PART}.target.column"] == names
    assert values[TEXT_COLUMN] == names
    messages = [item["message"] for item in found["findings"]
                if item["id"] == f"{PART}.target.column"]
    assert len(messages) == 1 and "候補は出せません" not in messages[0]

    # 古い列は 2 つともエラーのままで, 書き出せない
    errors = {item["id"]: item["message"] for item in check(moved)
              if item["level"] == "error"}
    assert set(errors) == {TEXT_COLUMN, f"{PART}.target.column"}
    assert errors[TEXT_COLUMN].startswith(
        f"{SOURCE} は使えるデータの列にありません"
    )
    assert errors[f"{PART}.target.column"].startswith(
        f"{TARGET} は使えるデータの列にありません"
    )
    assert project_error(moved) is not None

    # 候補で答え直すと, 文の入力に戻る
    fixed = answer(answer(moved, f"{PART}.target.column", "ja"),
                   TEXT_COLUMN, "en")
    assert reading_options(fixed) == {"text_column": "en"}
    assert project_error(fixed) is None


def test_table_text_suggestions(tmp_path: Path) -> None:
    """
    正解が文の問題では, 目的変数と入力の文の列の候補に文字の列を出し, 列の
    食い違いと漏れの疑いの確認が出ないことと, 概要の列の数に文として読んで
    増えた列を数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 答える前と後. 互いに相手に選んだ列は候補から除く
    problem = translate_problem(tmp_path, table=True)
    for data, targets in [
        (answer(problem, TEXT_COLUMN, None), [SOURCE, TARGET, "speaker"]),
        (problem, [TARGET, "speaker"]),
    ]:
        found = inspect_data(data)
        assert found is not None and found["overview"]["columns"] == 3
        values = {item["id"]: item["values"]
                  for item in found["suggestions"]}
        assert values[f"{PART}.target.column"] == targets
        assert values[TEXT_COLUMN] == [SOURCE, "speaker"]
        ids = {item["id"] for item in found["findings"]}
        assert not ids & {"information.columns", "information.unknown"}

    # 文のフォルダでは, ファイルの場所の列 (file) を候補にしない
    folder = inspect_data(translate_problem(tmp_path / "folder"))
    assert folder is not None
    values = {item["id"]: item["values"] for item in folder["suggestions"]}
    assert values[f"{PART}.target.column"] == [TARGET]


@pytest.mark.parametrize("table, method", [
    (False, "finetune"), (True, "finetune"), (False, "partial")
])
def test_translate_finetune_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: bool, method: str
) -> None:
    """
    文のフォルダか 1 つの表のデータで, 小さな Marian の全体か一部を 2 エポック
    微調整し, 判定の表と推論パッケージの確認まで通すことを確かめる関数
    (ライブラリが無ければ飛ばす. ネットワークを使わない)

    定義の入力は attention_mask を input_ids より先に書き, 学習でも名前で
    渡すことを確かめる. Marian の保存しない決まりの位置の埋め込みは作り
    直した重みと数えないので, 判定の表に微調整の前のモデルの行が残る.
    生成の設定の禁じる並びの番号は, 推論パッケージの選ばない番号に入る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    table: bool
        文のフォルダの代わりに, 元の文と正解の文を並べた表を使うか
    method: str
        作り方 (一部を微調整するときは, デコーダーの最後の層を学習する)

    Returns
    ----------
    None
    """
    # Hugging Face に取りに行かない設定 (学習のプロセスにも渡る)
    for name in TRAINING:
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = save_tiny_marian(tmp_path, transformers)

    # 問題の設定の段階: 書き出しとレシピの下書き
    problem = answer(translate_problem(tmp_path, table), f"{PART}.method",
                     method)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)

    # データの分析の段階: 下書きの手順のモデルを保存した Marian に替え,
    # 文が短いので並びを短く, 件が少ないので検証用とテスト用を多めに
    recipe = start["recipe"]
    recipe["item_steps"][-1].update(model=str(saved), length=16)
    recipe["target_steps"][0].update(model=str(saved), length=12)
    recipe["split"].update(valid=0.25, test=0.25)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)

    # 始まりの番号は, 番号を付けない tokenizer に代わってモデルの設定から
    written = yaml.safe_load((place / "recipe.yaml").read_text(
        encoding="utf-8"
    ))
    assert written["target_steps"][-1]["state"]["prefix"] == [0]

    # モデルの作成・選定の段階: 勧める例の名前を保存した Marian にし,
    # データの入力を attention_mask, input_ids の順に書く
    spec = modelcontrol.load_example("pretrained_text_to_text")
    spec["nodes"]["marian"]["params"]["model_name"] = str(saved)
    spec["inputs"] = {
        "attention_mask": spec["inputs"]["attention_mask"],
        "input_ids": spec["inputs"]["input_ids"],
        "decoder_input_ids": {**spec["inputs"]["decoder_input_ids"],
                              "shape": [2, 4]},
    }
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 学習・評価の段階: 2 エポック. 判定の表は推論パッケージより前に書く
    done = run_train(project)
    runs = sorted((project / "outputs").glob("*/*/*/train.log"))
    assert len(runs) == 1, done.stdout[-2000:] + done.stderr[-2000:]
    run = runs[0].parent
    judged = json.loads((run / "evaluations/trivial_test.json")
                        .read_text(encoding="utf-8"))
    rows = judged["rows"] if isinstance(judged, dict) else judged
    kinds = {(row.get("metric"), row["trivial_kind"]) for row in rows}
    assert {(None, "constant"), (None, "before"), ("cer", "constant"),
            ("cer", "before")} <= kinds
    before = next(row for row in rows if row["trivial_kind"] == "before")
    assert before["trivial_name"].startswith("微調整の前の学習済みのモデル")
    log = runs[0].read_text(encoding="utf-8")
    assert "テスト用の CER" in log
    if method == "partial":
        assert "学習する所: nodes.marian.model.model.decoder.layers.0\n" in log
        assert "調べられませんでした" not in log

    # データの入力を, 定義の書き方の順でなくデータセットの名前で渡した
    assert ("1 バッチの確認で足した値: "
            "{'inputs': ['input_ids', 'attention_mask']}") in log

    # 推論パッケージは文の出力の形
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "text"

    # 禁じる並びの番号 1 つ (詰め物の番号) は, 生成で選ばない番号にする
    assert bundle["procedure"]["options"]["suppress"] == [0]

    # 推論の段階: 新しい文のフォルダか, 正解の列の無い新しい表を読み,
    # 始まりの番号から生成した番号を正解の文の tokenizer で文に戻す (番号の
    # 並びのままにしない)
    inference = pytest.importorskip("ml_inference")
    fresh = tmp_path / ("fresh.csv" if table else "fresh")
    if table:
        lines = [f"{SOURCE},speaker",
                 *(f"{source},話者0" for source, _ in PAIRS[:3])]
        fresh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        fresh.mkdir()
        for number, (source, _) in enumerate(PAIRS[:3]):
            (fresh / f"{number}.txt").write_text(source + "\n",
                                                 encoding="utf-8")
    frame = inference.predict(run / "inference", fresh)
    assert len(frame) == 3
    texts = frame["prediction"].tolist()
    assert all(isinstance(text, str) for text in texts), texts
    assert not any(text.replace(" ", "").isdigit() for text in texts), texts
