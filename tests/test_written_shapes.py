"""
図面, プログラム, グラフ, 手順のように, 決まった書き方の文にできるものを出す
課題のテスト

課題の形の問いに答えるところから始め, 文を出すテンプレートが合うと答えること, 正解の
用意のしかたと学習の結果では分からないことを伝えること, 学習のコードを書き
出せることを確かめる. 題材は, 寸法の文から CAD のプログラムを書く課題と,
図形の画像から SVG を書く課題
"""

import json
from pathlib import Path
import sys
from typing import Callable

import pytest
import yaml

from ml_quest import (
    answer, attach_data, check, get_value, handoff, make_project,
    project_error, questions, recipe_from, record_project, skeleton_type
)
from ml_quest.form import SHAPES, WRITTEN_SHAPES
from ml_quest.questions import PART, TEXT_COLUMN
from ml_quest.support import WRITTEN_FORMS, form_support

# 課題の形に答える関数と, 学習の呼び方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import run_train  # noqa: E402
from test_form import shaped_problem  # noqa: E402
from test_text_assembly import (  # noqa: E402
    save_tiny_whisper, write_speech
)

# 正解の列と, 寸法の文の列の名前
PROGRAM = "program"
DRAWING = "svg"
REQUEST = "request"

# 件数
ROWS = 24

# 文から文を出すときに下書きに書く, 改行を保つ学習済みのモデルと, 元の文が日本語の
# ときに勧めるモデル
WRITER = "facebook/bart-base"
MULTILINGUAL = "google/byt5-small"

# 部品の寸法の文の書き方 (幅, 奥行き, 穴の直径)
ENGLISH = "plate {} x {} x 5 mm, center hole {} mm"
JAPANESE = "幅 {}、奥行き {}、厚さ 5 の板。中央に直径 {} の穴"

# 話した言葉を書くときには選ばないように, 学習済みの Whisper が決めている記号
SYMBOLS = '"#()*+/:;<=>@[\\]^_`{|}~'

# 学習に要るライブラリ
TRAINING = ("torch", "transformers", "tokenizers", "ml_eda", "ml_found",
            "ml_inference", "ml_modelcontrol")


def write_parts(root: Path, request: str = ENGLISH) -> Path:
    """
    部品の寸法の文と, その形を作る CAD のプログラムを並べた表を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    request: str = ENGLISH
        寸法の文の書き方 (幅, 奥行き, 穴の直径を入れる)

    Returns
    ----------
    path: Path
        parts.csv (プログラムは 2 行で, 改行を含む)
    """
    pandas = pytest.importorskip("pandas")
    rows = []
    for number in range(ROWS):
        width, depth, hole = 20 + number, 10 + number % 7, 2 + number % 4
        rows.append({
            REQUEST: request.format(width, depth, hole),
            PROGRAM: f"r = Workplane('XY').box({width}, {depth}, 5)\n"
                     f"r = r.faces('>Z').workplane().hole({hole})",
        })
    path = root / "parts.csv"
    pandas.DataFrame(rows).to_csv(path, index=False)

    return path


def write_pictures(root: Path) -> Path:
    """
    四角を描いた画像と, 同じ四角を描く SVG の表のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    folder: Path
        画像のファイルと metadata.csv のフォルダ
    """
    pandas = pytest.importorskip("pandas")
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    folder = root / "pictures"
    folder.mkdir(parents=True)
    rows = []
    for number in range(ROWS):
        left, top, side = 1 + number % 9, 1 + number % 5, 8 + number % 6
        picture = image.new("RGB", (32, 32), "white")
        draw.Draw(picture).rectangle(
            (left, top, left + side, top + side), fill="blue"
        )
        picture.save(folder / f"{number:02d}.png")
        rows.append({
            "file_name": f"{number:02d}.png",
            DRAWING: f'<rect x="{left}" y="{top}" width="{side}" '
                     f'height="{side}" fill="blue"/>',
        })
    pandas.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)

    return folder


def written_problem(
    root: Path, source: Path, target: str, *shape: str
) -> dict:
    """
    課題の形から順に必須の問いに答え, データを入れた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データのコピーを置く場所
    source: Path
        データの場所
    target: str
        正解の文の列
    *shape: str
        成果物, 入力データ, 出すものの形, 手がかり

    Returns
    ----------
    problem: dict
        確認の error が無い問題の設定 (作り方は全体の微調整, 指標は CER)
    """
    # 役割と正解の種類は課題の形から決まるので, 答えない
    eda = pytest.importorskip("ml_eda")
    problem = shaped_problem(*shape)
    names = [str(name) for name in eda.load_data(source).frame.columns]
    problem = answer(problem, "information.columns", names)
    problem = attach_data(problem, str(source), copy_to=str(root / "copies"))
    values = {
        f"{PART}.unit": "row", f"{PART}.method": "finetune",
        f"{PART}.evaluation.metric": "cer", f"{PART}.target.column": target,
        "information.known": [name for name in names if name != target],
        **({TEXT_COLUMN: REQUEST} if REQUEST in names else {}),
    }
    for item in questions(problem):
        key = item["id"]
        if key in values:
            problem = answer(problem, key, values[key])
        elif item["applies"] and item["required"] and not item["answered"]:
            assert item["kind"] == "text", key
            problem = answer(problem, key, "試しの答え")
    assert not [item for item in check(problem) if item["level"] == "error"]

    return problem


def test_every_written_shape_has_words() -> None:
    """
    文として学ぶ形の全てに, 選択肢と, 書き方の例と, 確認することがある
    """
    assert set(WRITTEN_SHAPES) <= {item["value"] for item in SHAPES}
    assert set(WRITTEN_FORMS) == set(WRITTEN_SHAPES)


@pytest.mark.parametrize("shape", WRITTEN_SHAPES)
@pytest.mark.parametrize("material", ["text", "image", "wave"])
def test_written_shape_is_ready(shape: str, material: str) -> None:
    """
    決まった書き方の文にできるものは, 文を出すテンプレートが合うと答え, 正解の用意の
    しかたと, 学習の結果では分からないことを伝える
    """
    problem = shaped_problem("work", material, shape, "labels")
    assert get_value(problem, f"{PART}.role") == "predict"
    assert get_value(problem, f"{PART}.target.kind") == "text"
    assert get_value(problem, f"{PART}.output") == "text"
    support = form_support(problem)
    assert support["status"] == "ready"
    forms, checks = WRITTEN_FORMS[shape]
    assert (f"は、{forms}、決まった書き方の文として学びます。正解の列には、"
            "その文を入れておいてください。") in support["text"]
    assert f"{checks}は、出てきた文で別に確認してください。" in support["text"]
    assert "正解の文が要ります" not in support["text"]


def test_checks_name_what_is_checked() -> None:
    """
    図面とプログラムを一緒に選んでも, 動くか, 答えが合うかを確認するのが図面
    だとは読めない
    """
    problem = answer(shaped_problem("work", "text", None, "labels"),
                     f"{PART}.shapes", ["drawing", "program"])
    assert ("図面として開けるか、寸法が合うか、プログラムが動くか、式の答えが"
            "合うかは、出てきた文で") in form_support(problem)["text"]


def test_sentences_explain_drawing() -> None:
    """
    図面の課題の答えの全文 (画面で読む文) と, 観測の元になった状態として残す
    ときは, 出力を使って自分で求める文が付くこと
    """
    support = form_support(shaped_problem("work", "image", "drawing",
                                          "labels"))
    assert support["text"] == (
        "「予測する」のテンプレート (文の予測) が、答えの全てに合います。「図面や CAD "
        "の操作列」は、SVG や CAD のプログラムのような、決まった書き方の文と"
        "して学びます。正解の列には、その文を入れておいてください。学習の結果"
        "に出るのは、正解の文との文字や単語の違いです。図面として開けるか、"
        "寸法が合うかは、出てきた文で別に確認してください。"
    )
    scene = form_support(shaped_problem("scene", "image", "drawing",
                                        "labels"))
    assert scene["status"] == "ready"
    assert "出力がそのまま「観測の元になった状態」にならないとき" in scene[
        "text"
    ]


def test_plain_text_is_not_told_about_forms() -> None:
    """
    文章だけを出す課題には, 決まった書き方の文の話を出さない. 数値だけの表は
    読めないので, 表だけを選んだときは, 使うのが文の列だけだと伝える
    """
    plain = form_support(shaped_problem("work", "text", "text", "labels"))
    assert plain["status"] == "ready"
    assert "決まった書き方" not in plain["text"]
    table = form_support(shaped_problem("work", "table", "program",
                                        "labels"))
    assert table["status"] == "ready"
    assert "学習に使うのは文の列だけ" in table["text"]


def test_checker_alone_is_not_ready() -> None:
    """
    正解の文が無く, 検査の合否だけで学ぶ課題には, 使えると言わない. 正解の文
    から始める道と, 正解の用意のしかたは伝える. 正解の文が要ることを先に言う
    """
    support = form_support(shaped_problem("work", "image", "program",
                                          "teacher"))
    assert support["status"] == "partial"
    assert ("このテンプレートで始めるなら、正解の文が要ります。「プログラムや数式」"
            "は、Python のコードや LaTeX の式のような、決まった書き方の文と"
            "して学びます。") in support["text"]

    # 文を読む課題には, 言語モデルの調整の式の例が入る. 教師のモデルが無い人に
    # は, 合否から組を作る道と, 正解の文から学ぶ道を伝える
    problem = shaped_problem("work", "text", "program", "teacher")
    assert get_value(problem, f"{PART}.role") == "compose"
    support = form_support(problem)
    assert support["status"] == "partial"
    steps = "".join(support["next"])
    assert "検査の合否や採点を手がかりにするなら" in steps
    assert "正解の文を用意できるなら、「正解がある」を選んで" in steps


def test_policy_plan_keeps_its_template() -> None:
    """
    環境の中で試して計画を学ぶ課題は, 今まで通り強化学習のテンプレートになる
    """
    problem = shaped_problem("solution", "environment", "plan", "reward")
    assert get_value(problem, f"{PART}.role") == "effect"
    support = form_support(problem)
    assert support["status"] == "ready"
    assert "決まった書き方" not in support["text"]


def test_cad_program_project(tmp_path: Path) -> None:
    """
    寸法の文から CAD のプログラムを書く課題が, 問いに答えるだけで書き出せる.
    レシピの下書きは, 改行を保つ学習済みのモデルを元の文と正解の文の両方に書き,
    元の文が日本語のときのモデルと, 改行が消えるモデルがあることも伝える
    """
    problem = written_problem(tmp_path, write_parts(tmp_path), PROGRAM,
                              "work", "text", "program", "labels")
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    assert handoff(problem)["model"]["example"] == "pretrained_text_to_text"
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["target"] == PROGRAM and recipe["task"] == "none"
    assert recipe["item_steps"] == [{"op": "pretrained_tokenizer",
                                     "model": WRITER}]
    assert recipe["target_steps"] == [{"op": "pretrained_tokenizer",
                                       "model": WRITER, "length": 128}]
    assert any(note.startswith(f"正解の文は {WRITER} の tokenizer")
               for note in start["notes"])
    note = next(note for note in start["notes"]
                if note.startswith(f"{WRITER} は英語で学んだモデル"))
    assert f"モデルを {MULTILINGUAL} に替えてください" in note
    assert "並びの長さを超えた文は後ろが切れるので、長さも増やして" in note
    assert "日本語の T5 は、改行や字下げを空白に変える" in note

    # README も, 勧める例の翻訳のモデルのまま使わせない
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert f"の `model` を `{WRITER}` にする" in readme
    assert f"元の文が日本語なら `{MULTILINGUAL}` にし" in readme
    assert "例の `model_name` は, 正解の文の手順の `model` と同じ" in readme
    compile((project / "train.py").read_text(encoding="utf-8"), "train.py",
            "exec")


def test_plain_text_keeps_example_model(tmp_path: Path) -> None:
    """
    文章を出す課題では, 今まで通り, 勧める例のモデルのまま下書きを作り, 改行を
    保つモデルの話を出さない
    """
    problem = written_problem(tmp_path, write_parts(tmp_path), PROGRAM,
                              "work", "text", "text", "labels")
    start = recipe_from(problem)
    names = {step["model"] for key in ("item_steps", "target_steps")
             for step in start["recipe"][key]}
    assert names == {"Helsinki-NLP/opus-mt-ja-en"}
    make_project(problem, tmp_path / "project")
    readme = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    for text in (readme, "".join(start["notes"])):
        assert WRITER not in text and MULTILINGUAL not in text


def test_svg_project_uses_same_code(tmp_path: Path) -> None:
    """
    図形の画像から SVG を書く課題が, 問いに答えるだけで書き出せる. 学習の
    コードは, 画像から文章を出す課題と同じになる
    """
    folder = write_pictures(tmp_path)
    codes = []
    for shape in ("drawing", "text"):
        problem = written_problem(tmp_path / shape, folder, DRAWING,
                                  "work", "image", shape, "labels")
        assert skeleton_type(problem) == "assembly"
        assert project_error(problem) is None
        assert handoff(problem)["model"]["example"] == (
            "pretrained_image_to_text"
        )
        project = tmp_path / shape / "project"
        make_project(problem, project)
        codes.append((project / "train.py").read_text(encoding="utf-8"))
    assert codes[0] == codes[1]


def save_tiny_writer(root: Path, transformers: object) -> Path:
    """
    小さな BART と, バイトごとの語彙の tokenizer を保存する関数 (学習済みの重みの
    代わり)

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
    # 特別な番号の並びは BART と同じ (文を <s> と </s> で囲む)
    tokenizers = pytest.importorskip("tokenizers")
    convert = pytest.importorskip("transformers.convert_slow_tokenizer")
    path = root / "tiny-writer"
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for char in convert.bytes_to_unicode().values():
        vocab.setdefault(char, len(vocab))
    inner = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab,
                                                       merges=[]))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    inner.decoder = tokenizers.decoders.ByteLevel()
    inner.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    module: object = transformers
    module.PreTrainedTokenizerFast(  # type: ignore
        tokenizer_object=inner, bos_token="<s>", pad_token="<pad>",
        eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(path)

    # 隠れ層 16 の 1 層ずつ. 生成の始まりは BART と同じ </s>
    config = module.BartConfig(  # type: ignore
        vocab_size=len(vocab), d_model=16, encoder_layers=1,
        decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
        max_position_embeddings=128, bos_token_id=0, pad_token_id=1,
        eos_token_id=2, decoder_start_token_id=2, forced_eos_token_id=2
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    module.BartForConditionalGeneration(  # type: ignore
        config
    ).save_pretrained(path)

    return path


def save_tiny_multilingual(root: Path, transformers: object) -> Path:
    """
    小さな T5 と, 文字を UTF-8 のバイトに分ける ByT5 の tokenizer を保存する
    関数 (元の文が日本語のときに勧めるモデルの代わり)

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
    # ByT5 の tokenizer は語彙のファイルを持たない. 生成の始まりは詰め物の 0
    path = root / "tiny-multilingual"
    module: object = transformers
    tokenizer = module.ByT5Tokenizer()  # type: ignore
    tokenizer.save_pretrained(path)
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    module.T5ForConditionalGeneration(module.T5Config(  # type: ignore
        vocab_size=len(tokenizer), d_model=16, d_kv=8, d_ff=32, num_layers=1,
        num_heads=2, pad_token_id=0, eos_token_id=1, decoder_start_token_id=0
    )).save_pretrained(path)

    return path


@pytest.mark.parametrize("save, request_text", [
    (save_tiny_writer, ENGLISH), (save_tiny_multilingual, JAPANESE)
])
def test_cad_program_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save: Callable,
    request_text: str
) -> None:
    """
    寸法の文から CAD のプログラムを書く課題を, 小さな BART で 2 エポック
    微調整し, 判定の表と推論パッケージまで通す. 日本語の寸法の文なら, 勧める
    ByT5 の代わりの小さな T5 で通す. プログラムの改行が, 学習の後に比べる
    正解の文にも残る (ライブラリが無ければ飛ばす. ネットワークを使わない)
    """
    for name in TRAINING:
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = str(save(tmp_path, transformers))

    # 問題の設定とデータの分析の段階 (下書きのモデルを手元のものに替える)
    problem = written_problem(tmp_path, write_parts(tmp_path, request_text),
                              PROGRAM, "work", "text", "program", "labels")
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    recipe["item_steps"][-1].update(model=saved)
    recipe["target_steps"][-1].update(model=saved, length=104)
    recipe["split"].update(valid=0.25, test=0.25)
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)

    # モデルの作成・選定の段階 (勧める例のモデルの名前だけを替える)
    spec = modelcontrol.load_example("pretrained_text_to_text")
    node = next(name for name, value in spec["nodes"].items()
                if "model_name" in (value.get("params") or {}))
    spec["nodes"][node]["params"]["model_name"] = saved
    (project / "models").mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, project / "models/model.yaml")

    # 学習・評価の段階
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    rows = json.loads((run / "evaluations/text_examples_test.json")
                      .read_text(encoding="utf-8"))["rows"]
    assert rows and all("\n" in row["target"] for row in rows)
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "text"


def test_symbols_are_written_from_speech(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音声からプログラムを書く課題では, 学習済みの Whisper が選ばないかっこや引用符
    も, 学習用の正解に出てくれば書ける. 小さな Whisper に同じ記号を選ばせない
    設定を書き, 2 つの音から 2 つの行を書けるまで学んで, テスト用の CER と
    推論の文で確かめる (ライブラリが無ければ飛ばす. ネットワークを使わない)
    """
    for name in TRAINING:
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    inference = pytest.importorskip("ml_inference")
    convert = pytest.importorskip("transformers.convert_slow_tokenizer")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # 選ばない番号に, 本物と同じ記号を足した Whisper
    saved = save_tiny_whisper(tmp_path, transformers)
    chars = list(convert.bytes_to_unicode().values())
    symbols = [chars.index(symbol) for symbol in SYMBOLS]
    for name in ("config.json", "generation_config.json"):
        settings = json.loads((saved / name).read_text(encoding="utf-8"))
        settings["suppress_tokens"] = [*symbols, 260]
        (saved / name).write_text(json.dumps(settings), encoding="utf-8")

    # 高い音と低い音に, かっこと引用符のあるプログラムを付けたデータ
    folder = write_speech(tmp_path)
    table = folder / "metadata.csv"
    lines = [line.rsplit(",", 1) for line in table.read_text(
        encoding="utf-8"
    ).splitlines()[1:]]
    codes = {"low": "go(1)", "high": "x = [2]"}
    table.write_text("file_name,program\n" + "".join(
        f"{name},{codes[word]}\n" for name, word in lines
    ), encoding="utf-8")
    problem = written_problem(tmp_path, folder, PROGRAM, "work", "wave",
                              "program", "labels")
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    recipe["item_steps"][-1].update(model=str(saved))
    recipe["target_steps"][-1].update(model=str(saved), length=16)
    recipe["split"].update(valid=0.25, test=0.25)
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    spec = modelcontrol.load_example("pretrained_speech_to_text")
    spec["nodes"]["whisper"]["params"]["model_name"] = str(saved)
    spec["inputs"]["input_features"]["shape"] = [2, 8, 100]
    (project / "models").mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, project / "models/model.yaml")

    # 2 つの行を覚えるまで学習
    done = run_train(project, "trainer.epochs=150",
                     "optimizer.params.lr=0.01")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "テスト用の CER: 0.0000" in log, log[-2000:]
    texts = inference.predict(run / "inference", folder)["prediction"]
    assert set(texts) == set(codes.values())
