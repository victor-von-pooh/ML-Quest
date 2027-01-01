"""
出力が文の課題 (画像から説明文を出す課題) を, 型 assembly で書き出して
学習するテスト

小さな ViT と GPT-2 を組んだ VisionEncoderDecoder を手元に保存し (ネット
ワークを使わない), 画像を 1 ファイル 1 枚で置いたフォルダと正解の文の表
metadata.csv でデータセットを書き出して, 学習済みの重みを全体で微調整する.
判定の表に微調整の前のモデルの行があることと, 推論パッケージで新しい画像
の説明文を出すところまでを見る
"""

import copy
import json
from pathlib import Path
import sys

import pytest
import yaml

from ml_quest import (
    answer, attach_data, check_model_contract, example_problem, handoff,
    make_project, model_contract, project_error, questions, recipe_from,
    record_project, skeleton_type
)
from ml_quest.bridge import recipe_features

# 学習の呼び方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import run_train  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 学習に要るライブラリ
TRAINING = ("torch", "transformers", "tokenizers", "PIL", "ml_eda",
            "ml_found", "ml_inference", "ml_modelcontrol")

# 図形の色 (説明文の語と RGB) と形 (説明文の語)
COLORS = [("red", (220, 30, 30)), ("blue", (30, 30, 220)),
          ("yellow", (230, 210, 20))]
SHAPES = ["circle", "square"]

# 画像の件数と, 保存する ViT が受ける画像の一辺の画素の数
IMAGES = 24
SIZE = 32

# 正解の文の列の名前 (metadata.csv の列)
TARGET = "caption"

# 勧める同梱の例の学習済みのモデル
EXAMPLE_MODEL = "nlpconnect/vit-gpt2-image-captioning"


def save_tiny_captioner(root: Path, transformers: object) -> Path:
    """
    ViT と GPT-2 を組んだ小さな VisionEncoderDecoder と, 画像の前処理と
    tokenizer を保存する関数 (学習済みの重みの代わり)

    tokenizer は GPT-2 と同じくバイトごとの語彙で, 始まり, 終わり, 詰め物を
    1 つの番号 (<|endoftext|>) が兼ねる. 生成の始まりの番号はモデルの設定
    (decoder_start_token_id) が持つ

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
    # バイトごとの語彙 (結合の規則は持たない) の tokenizer
    tokenizers = pytest.importorskip("tokenizers")
    convert = pytest.importorskip("transformers.convert_slow_tokenizer")
    path = root / "tiny-captioner"
    vocab = {"<|endoftext|>": 0}
    for char in convert.bytes_to_unicode().values():
        vocab.setdefault(char, len(vocab))
    inner = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=vocab,
                                                       merges=[]))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    inner.decoder = tokenizers.decoders.ByteLevel()
    module: object = transformers
    tokenizer = module.GPT2TokenizerFast(  # type: ignore
        tokenizer_object=inner, bos_token="<|endoftext|>",
        eos_token="<|endoftext|>", unk_token="<|endoftext|>"
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(path)

    # 画像の前処理 (大きさをそろえ, 値を -1 から 1 にする)
    module.ViTImageProcessor(  # type: ignore
        size={"height": SIZE, "width": SIZE}, do_resize=True,
        do_normalize=True, image_mean=[0.5] * 3, image_std=[0.5] * 3
    ).save_pretrained(path)

    # 隠れ層 16 の 1 層ずつ. 始まり, 終わり, 詰め物は同じ 0 (GPT-2 と同じ)
    encoder = module.ViTConfig(  # type: ignore
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, image_size=SIZE, patch_size=8
    )
    decoder = module.GPT2Config(  # type: ignore
        vocab_size=len(tokenizer), n_embd=16, n_layer=1, n_head=2,
        n_positions=64, bos_token_id=0, eos_token_id=0,
        add_cross_attention=True, is_decoder=True
    )
    config = module.VisionEncoderDecoderConfig  # type: ignore
    config = config.from_encoder_decoder_configs(encoder, decoder)
    config.decoder_start_token_id = 0
    config.pad_token_id = 0
    config.eos_token_id = 0
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    module.VisionEncoderDecoderModel(  # type: ignore
        config=config
    ).save_pretrained(path)

    return path


def write_images(folder: Path, count: int) -> list[str]:
    """
    色の付いた図形の画像を 1 ファイル 1 枚で書き, 説明文を返す関数

    大きさを少しずつ変え, 画像の前処理がそろえることも確かめる

    Parameters
    ----------
    folder: Path
        書く場所
    count: int
        画像の件数

    Returns
    ----------
    captions: list[str]
        画像ごとの説明文 (<番号>.png の順)
    """
    image = pytest.importorskip("PIL.Image")
    draw = pytest.importorskip("PIL.ImageDraw")
    folder.mkdir(parents=True)
    captions = []
    for number in range(count):
        (color, rgb) = COLORS[number % len(COLORS)]
        shape = SHAPES[(number // len(COLORS)) % len(SHAPES)]
        picture = image.new("RGB", (40 + number % 5, 40), (255, 255, 255))
        pen = draw.Draw(picture)
        box = (6 + number % 4, 6, 32, 32)
        (pen.ellipse if shape == "circle" else pen.rectangle)(box, fill=rgb)
        picture.save(folder / f"{number:02d}.png")
        captions.append(f"{color} {shape}")

    return captions


def caption_problem(root: Path) -> dict:
    """
    画像から説明文を出す問題の設定を作り, 画像のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (正解の種類と出力の形は文, 作り方は全体の
        微調整, 指標は cer)
    """
    # 画像のフォルダと, file_name と正解の文の列の表
    eda = pytest.importorskip("ml_eda")
    folder = root / "images"
    captions = write_images(folder, IMAGES)
    lines = [f"file_name,{TARGET}"] + [
        f"{number:02d}.png,{caption}"
        for number, caption in enumerate(captions)
    ]
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")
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
    ]:
        problem = answer(problem, key, value)

    return problem


def test_caption_problem_is_assembly(tmp_path: Path) -> None:
    """
    画像から説明文を出す問題が型 assembly になり, 目的変数の問い, 受け
    渡し, テンプレートの約束, レシピの下書き, 書き出したファイルが画像の入力に
    合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 型と受け渡し (部品の組, 勧める例, 監視は loss). 画像のフォルダでも
    # 正解の文の列を metadata.csv の列から問う
    pytest.importorskip("PIL")
    problem = caption_problem(tmp_path)
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    asked = next(item["applies"] for item in questions(problem)
                 if item["id"] == f"{PART}.target.column")
    assert asked
    stages = handoff(problem)
    assert stages["assembly"] == {"output_part": "text",
                                  "method_part": "based",
                                  "shape": "sequence",
                                  "width": "vocabulary"}
    assert stages["model"]["example"] == "pretrained_image_to_text"
    assert stages["training"]["monitor"] == "valid/loss"
    assert stages["data"]["target"] == TARGET

    # テンプレートの約束 (画像の入力は名前を問わない 1 つ)
    contract = model_contract(problem)
    assert contract is not None
    assert [(item["name"], item["dtype"]) for item in contract["inputs"]] == [
        (None, None), ("decoder_input_ids", "int64"),
    ]
    spec = {"inputs": {"pixel_values": {"shape": [2, 3, 224, 224]},
                       "decoder_input_ids": {"shape": [2, 16],
                                             "dtype": "int64"}},
            "outputs": {"logits": "vit_gpt2:logits"}}
    assert check_model_contract(problem, spec) == []
    missing = copy.deepcopy(spec)
    missing["inputs"].pop("decoder_input_ids")
    assert check_model_contract(problem, missing)

    # レシピの下書き (画像に勧める例と同じ画像の前処理, 正解の文に同じ
    # tokenizer)
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["task"] == "none" and recipe["target"] == TARGET
    assert recipe["item_steps"] == [{"op": "pretrained_image_processor",
                                     "model": EXAMPLE_MODEL}]
    assert recipe["target_steps"] == [{"op": "pretrained_tokenizer",
                                       "model": EXAMPLE_MODEL,
                                       "length": 128}]
    assert any(note.startswith(f"正解の文は {EXAMPLE_MODEL} の tokenizer")
               for note in start["notes"])

    # 書き出したファイル (勧める例と, 画像の前処理の案内. 画像の前処理に
    # transformers が要る)
    project = tmp_path / "project"
    make_project(problem, project)
    config = (project / "configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    assert "huggingface" in config
    assert recipe_features(
        {"item_steps": [{"op": "pretrained_image_processor"}]}
    ) == ["huggingface"]
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "`pretrained_image_to_text`" in readme
    assert ("1 件ごとの前処理 (`item_steps`): "
            "`pretrained_image_processor` で") in readme
    assert "文字起こし" not in readme
    compile((project / "train.py").read_text(encoding="utf-8"), "train.py",
            "exec")


def test_caption_finetune_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像のフォルダのデータで, 小さな VisionEncoderDecoder を 2 エポック
    微調整し, 判定の表, 推論パッケージ, 新しい画像の推論まで通すことを
    確かめる関数 (ライブラリが無ければ飛ばす. ネットワークを使わない)

    同梱の例の定義の名前を保存したモデルに替えて使う. 画像の前処理の手順
    は, 入力につながるノードと名前とバージョンを比べる (手元のディレクトリ
    なのでバージョンは確かめられず, train.log に書く). 頭を作り直さない
    ので, 判定の表に微調整の前のモデルの行が残る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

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
    saved = save_tiny_captioner(tmp_path, transformers)

    # 問題の設定の段階: 書き出しとレシピの下書き
    problem = caption_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)

    # データの分析の段階: 下書きの手順のモデルを保存したモデルに替え,
    # 文が短いので並びを短く, 件が少ないので検証用とテスト用を多めに
    recipe = start["recipe"]
    recipe["item_steps"][-1].update(model=str(saved))
    recipe["target_steps"][0].update(model=str(saved), length=16)
    recipe["split"].update(valid=0.25, test=0.25)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)

    # 始まりの番号は, 番号を付けない tokenizer に代わってモデルの設定から.
    # 画像は前処理で pixel_values の (3, 32, 32) になる
    written = yaml.safe_load((place / "recipe.yaml").read_text(
        encoding="utf-8"
    ))
    assert written["target_steps"][-1]["state"]["prefix"] == [0]
    item = eda.model_inputs(place)["inputs"][0]
    assert item["name"] == "pixel_values"
    assert list(item["shape"]) == [None, 3, SIZE, SIZE]

    # モデルの作成・選定の段階: 勧める例の名前を保存したモデルにする
    spec = modelcontrol.load_example("pretrained_image_to_text")
    node = next(name for name, value in spec["nodes"].items()
                if "model_name" in (value.get("params") or {}))
    spec["nodes"][node]["params"]["model_name"] = str(saved)
    spec["inputs"]["pixel_values"]["shape"] = [2, 3, SIZE, SIZE]
    spec["inputs"]["decoder_input_ids"]["shape"] = [2, 4]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 学習・評価の段階: 2 エポック. 判定の表は推論パッケージより前に書く
    done = run_train(project)
    runs = sorted((project / "outputs").glob("*/*/*/train.log"))
    assert len(runs) == 1, done.stdout[-2000:] + done.stderr[-2000:]
    run = runs[0].parent
    table = json.loads((run / "evaluations/trivial_test.json")
                       .read_text(encoding="utf-8"))
    rows = table["rows"] if isinstance(table, dict) else table
    kinds = {(row.get("metric"), row["trivial_kind"]) for row in rows}
    assert {(None, "constant"), (None, "before"), ("cer", "constant"),
            ("cer", "before")} <= kinds
    before = next(row for row in rows if row["trivial_kind"] == "before")
    assert before["trivial_name"].startswith("微調整の前の学習済みのモデル")
    log = runs[0].read_text(encoding="utf-8")
    assert "テスト用の CER" in log

    # 画像の前処理の手順を, 入力につながるノードと比べた (名前は同じで,
    # バージョンは手元のディレクトリなので確かめられない)
    assert (f"データセットのレシピにある pretrained_image_processor の"
            f"バージョン (None) と, 定義のノード {node} の revision (main) が"
            "同じかを確かめられません (保存したディレクトリ)") in log

    # 推論パッケージは文の出力の形で, 画像を件の中身から渡す
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "text"
    assert bundle["inputs"]["pixel_values"]["source"] == "items"
    assert bundle["inputs"]["decoder_input_ids"]["prepend"] == [0]

    # 推論の段階: 新しい画像のフォルダを読み, 始まりの番号から生成した
    # 番号を正解の文の tokenizer で文に戻す (番号の並びのままにしない)
    inference = pytest.importorskip("ml_inference")
    fresh = tmp_path / "fresh"
    write_images(fresh, 3)
    frame = inference.predict(run / "inference", fresh)
    assert len(frame) == 3
    texts = frame["prediction"].tolist()
    assert all(isinstance(text, str) for text in texts), texts
    assert not any(text.replace(" ", "").isdigit() for text in texts), texts

    # 文は, 出した番号の並び (始まりの番号から) を, 保存したモデルの
    # tokenizer で戻し, 前後の空白を除いたもの
    tokenizer = transformers.AutoTokenizer.from_pretrained(saved)
    for text, tokens in zip(texts, frame["tokens"]):
        ids = [int(token) for token in str(tokens).split()]
        assert ids[0] == 0 and len(ids) > 1, tokens
        assert text == tokenizer.decode(ids[1:],
                                        skip_special_tokens=True).strip()
