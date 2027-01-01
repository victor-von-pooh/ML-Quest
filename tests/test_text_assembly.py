"""
出力が文の課題 (音声から文を出す) を, 型 assembly で書き出して学習する
テスト

小さな Whisper を手元に保存し (ネットワークを使わない), 合成の音声と文で
データセットを書き出して, 学習済みの重みを全体で微調整する. 判定の表に微調整の
前のモデルの行があることと, 推論パッケージの確認までを見る
"""

import ast
import copy
import importlib
import json
from pathlib import Path
import sys
import wave

import pytest
import yaml

from ml_quest import (
    OUTPUTS, ROLES, TARGET_KINDS, answer, apply_recipe, attach_data,
    check_model_contract, example_problem, handoff, is_text_target,
    make_project, model_contract, project_error, recipe_from, record_project,
    skeleton_type
)
from ml_quest.assembly_parts import ASSEMBLY_OUTPUTS, WORD_CODE
from ml_quest.names import METRIC_NAMES
from ml_quest.problem import set_value
from ml_quest.verdict_files import read_verdict
from ml_quest.questions import CONTENT_LOADERS

# 学習の呼び方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import run_train  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 学習に要るライブラリ
TRAINING = ("torch", "transformers", "ml_eda", "ml_found", "ml_inference",
            "ml_modelcontrol")

# 小さな Whisper の特別な番号 (Whisper と同じ並び. 言語は 2 つだけ)
SPECIALS = [
    "<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|ja|>",
    "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
    "<|nocaptions|>", "<|notimestamps|>",
]

# 合成の音声の件数と, 1 件の秒
CLIPS = 20
SECONDS = 0.25


def save_tiny_whisper(root: Path, transformers: object) -> Path:
    """
    1 バイト 1 語の語彙を持つ小さな Whisper と, tokenizer と feature
    extractor を保存する関数 (学習済みの重みの代わり)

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
    # バイトごとの 256 語と特別な番号. 始まりは英語の書き起こし
    path = root / "tiny-whisper"
    module: object = transformers
    convert = importlib.import_module("transformers.convert_slow_tokenizer")
    chars = list(convert.bytes_to_unicode().values())
    tokenizer = module.WhisperTokenizer(  # type: ignore
        vocab={char: number for number, char in enumerate(chars)},
        merges=[], pad_token="<|endoftext|>"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIALS})
    tokenizer.set_prefix_tokens(language="english", task="transcribe")
    tokenizer.save_pretrained(path)

    # 隠れ層 16 の 1 層ずつ. 入力はメルの数 8, フレームの数 100
    config = module.WhisperConfig(  # type: ignore
        vocab_size=len(tokenizer), num_mel_bins=8, max_source_positions=50,
        max_target_positions=32, d_model=16, encoder_layers=1,
        decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
        pad_token_id=256, bos_token_id=256, eos_token_id=256,
        decoder_start_token_id=257, suppress_tokens=[260],
        begin_suppress_tokens=[220, 256]
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    module.WhisperForConditionalGeneration(  # type: ignore
        config
    ).save_pretrained(path)
    module.WhisperFeatureExtractor(  # type: ignore
        feature_size=8, chunk_length=1
    ).save_pretrained(path)

    return path


def write_speech(root: Path) -> Path:
    """
    低い音に「low」, 高い音に「high」の文を付けた音声のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    folder: Path
        16 kHz の WAV と metadata.csv (file_name, text) のフォルダ
    """
    np = pytest.importorskip("numpy")
    folder = root / "speech"
    folder.mkdir(parents=True)
    rate = 16000
    times = np.arange(int(rate * SECONDS)) / rate
    lines = ["file_name,text"]
    for number in range(CLIPS):
        low = number % 2 == 1
        wave_values = 0.5 * np.sin(2 * np.pi * (300 if low else 1200) * times)
        with wave.open(str(folder / f"{number}.wav"), "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(rate)
            sound.writeframes(
                np.round(wave_values * 32767).astype("<i2").tobytes()
            )
        lines.append(f"{number}.wav,{'low' if low else 'high'}")
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")

    return folder


def speech_problem(root: Path, method: str = "finetune") -> dict:
    """
    音声から文を出す問題の設定を作り, 音声のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    method: str = "finetune"
        作り方

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (正解の種類と出力の形は文, 指標は cer)
    """
    eda = pytest.importorskip("ml_eda")
    folder = write_speech(root)
    columns = [str(name) for name in eda.load_data(folder).frame.columns]
    problem = example_problem("解約の引き止め")
    for key, value in [
        ("information.columns", columns),
        (f"{PART}.target.kind", "text"), (f"{PART}.output", "text"),
        (f"{PART}.target.column", "text"),
        ("information.known", [name for name in columns if name != "text"]),
        ("information.forbidden", []), (f"{PART}.method", method),
        (f"{PART}.evaluation.metric", "cer"),
    ]:
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(folder), copy_to=str(root / "copies"))

    return problem


def test_text_problem_is_assembly(tmp_path: Path) -> None:
    """
    音声から文を出す問題が型 assembly になり, 受け渡し, テンプレートの約束, レシピ
    の下書き, 書き出したファイルが部品の組に合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 型と受け渡し (部品の組, 勧める例, 監視は loss)
    problem = speech_problem(tmp_path)
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    stages = handoff(problem)
    assert stages["assembly"] == {"output_part": "text",
                                  "method_part": "based",
                                  "shape": "sequence",
                                  "width": "vocabulary"}
    assert stages["model"]["example"] == "pretrained_speech_to_text"
    assert stages["training"]["metric"] == "cer"
    assert stages["training"]["monitor"] == "valid/loss"
    assert stages["data"]["target"] == "text"

    # テンプレートの約束 (データの入力と decoder_input_ids, 出力は logits)
    contract = model_contract(problem)
    assert contract is not None
    assert (contract["frame"], contract["form"],
            contract["procedure"]) == ("generate", "text", "greedy")
    assert contract["outputs"][0]["shape"] == "sequence"
    spec = {"inputs": {"input_features": {"shape": [2, 80, 3000]},
                       "decoder_input_ids": {"shape": [2, 16],
                                             "dtype": "int64"}},
            "outputs": {"logits": "whisper:logits"}}
    assert check_model_contract(problem, spec) == []
    spec["inputs"].pop("decoder_input_ids")
    assert check_model_contract(problem, spec)

    # レシピの下書き (正解の文の手順と特徴の抽出)
    recipe = recipe_from(problem)["recipe"]
    assert recipe["task"] == "none" and recipe["target"] == "text"
    assert recipe["target_steps"][0]["op"] == "pretrained_tokenizer"
    assert recipe["item_steps"][-1]["op"] == "pretrained_feature_extractor"

    # 書き出したファイル (必要な機能. 文の戻し方はレシピで決まるので
    # config に書かない)
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert "output" not in config
    assert "huggingface" in config["requires"]
    assert config["trainer"]["monitor"] == "valid/loss"
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "出力の部品「文」(`text`)" in readme
    assert "`pretrained_speech_to_text`" in readme
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'OUTPUT_PART = "text"' in script
    assert 'TRIVIAL_METRIC = "cer"' in script
    compile(script, "train.py", "exec")

    # loss で選んでも, 判定の表は CER で数える
    by_loss = answer(problem, f"{PART}.evaluation.metric", "loss")
    assert handoff(by_loss)["training"]["monitor"] == "valid/loss"
    make_project(by_loss, tmp_path / "by_loss")
    script = (tmp_path / "by_loss/train.py").read_text(encoding="utf-8")
    assert 'TRIVIAL_METRIC = "cer"' in script


def test_text_role_and_input_stop(tmp_path: Path) -> None:
    """
    文の部品が受けない役割では, 部品が受ける役割と入力の種類を添えて
    止めることを確かめる関数 (データを入れていない場合は
    test_items_skeleton で確かめる)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 音声から文を生成するに変えると, 役割を直すように伝える
    problem = speech_problem(tmp_path)
    generate = answer(problem, f"{PART}.role", "generate")
    assert skeleton_type(generate) == "column"
    message = project_error(generate)
    assert message is not None
    assert message.startswith("出力の形が文のテンプレートを書き出せるのは、")


def test_text_finetune_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    合成の音声と文で, 小さな Whisper を 2 エポック微調整し, 判定の表と推論
    パッケージの確認まで通すことを確かめる関数 (ライブラリが無ければ飛ば
    す. ネットワークを使わない)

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
    saved = save_tiny_whisper(tmp_path, transformers)

    # 問題の設定の段階: 書き出しとレシピの下書き
    problem = speech_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)

    # データの分析の段階: 下書きの手順のモデルを保存した Whisper に替え,
    # 文が短いので並びを短く, 件が少ないので検証用とテスト用を多めに
    recipe = start["recipe"]
    recipe["item_steps"][-1]["model"] = str(saved)
    recipe["target_steps"][0].update(model=str(saved), length=12)
    recipe["split"].update(valid=0.25, test=0.25)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)

    # モデルの作成・選定の段階: 勧める例の名前と形を保存した Whisper に
    spec = modelcontrol.load_example("pretrained_speech_to_text")
    spec["nodes"]["whisper"]["params"]["model_name"] = str(saved)
    spec["inputs"]["input_features"]["shape"] = [2, 8, 100]
    spec["inputs"]["decoder_input_ids"]["shape"] = [2, 4]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 始まりの番号の無い tokenizer は, traceback を出さず直し方の文だけで
    # 止まる (書き出したレシピの始まりの番号を空にして確かめ, 元に戻す)
    written = place / "recipe.yaml"
    kept = written.read_text(encoding="utf-8")
    broken = yaml.safe_load(kept)
    broken["target_steps"][-1]["state"]["prefix"] = []
    written.write_text(yaml.safe_dump(broken, allow_unicode=True),
                       encoding="utf-8")
    stopped = run_train(project)
    assert stopped.returncode == 1, stopped.stderr[-2000:]
    assert "始まりの番号を持ちません" in stopped.stdout
    assert "Traceback" not in stopped.stderr
    assert not list((project / "outputs").glob("*/*/*/train.log"))
    written.write_text(kept, encoding="utf-8")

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

    # 正解は「low」「high」の 1 語なので, 空白で区切られた文とみなさず,
    # WER の行は足さない (判定と同じく CER だけ)
    assert {metric for metric, _ in kinds} == {None, "cer"}
    before = next(row for row in rows if row["trivial_kind"] == "before")
    assert before["trivial_name"].startswith("微調整の前の学習済みのモデル")
    assert (run / "evaluations/text_examples_test.json").is_file()

    # 判定の文は件と誤った文字の数で数える. 微調整の前のモデルは, 差の
    # ある件があって判定できたときだけ, 比べた相手に並べる
    verdict = read_verdict(run)
    assert verdict.text is not None, verdict.reason
    assert "件のうち、" in verdict.text
    assert "誤った文字の数が少ない件が" in verdict.text
    plain = next(row for row in rows if row.get("metric") is None
                 and row["trivial_kind"] == "before")
    listed = verdict.text.endswith(
        "この判定は、常に同じ値を返すモデルと、微調整の前のモデルとだけ"
        "比べています。"
    )
    assert listed == (plain["better_rows"] + plain["worse_rows"] > 0)
    log = runs[0].read_text(encoding="utf-8")
    assert "テスト用の CER" in log
    assert "WER" not in log

    # 正解の tokenizer とノードはどちらも保存したディレクトリで版を比べ
    # られないので, 止めずに train.log へ注意
    assert "正解の文の tokenizer のバージョン (main) と" in log

    # 推論パッケージは文の出力の形
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "text"


def word_functions() -> dict:
    """
    文の出力の部品の, 誤った単語を数えるコード (WORD_CODE) を動かした
    名前の辞書を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    names: dict
        spaced_texts と word_errors を持つ辞書
    """
    np = pytest.importorskip("numpy")
    names: dict = {"np": np}
    exec(WORD_CODE, names)

    return names


def test_word_errors_count_spaced_words() -> None:
    """
    空白で区切った複数の語の正解で, 1 件ごとの誤った単語の数と正解の単語の
    数が出て, WER (和の比) が求まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = word_functions()
    predictions = ["the cat sat on mat", "a big dog", "", "hello world"]
    targets = ["the cat sat on the mat", "a dog", "good morning",
               "hello  world "]
    errors, lengths = names["word_errors"](predictions, targets)

    # 1 件目は the が足りない, 2 件目は big が余分, 3 件目は 2 語とも
    # 足りない, 4 件目は空白の数が違うだけで同じ
    assert errors.tolist() == [1.0, 1.0, 2.0, 0.0]
    assert lengths.tolist() == [6.0, 2.0, 2.0, 2.0]
    assert errors.sum() / lengths.sum() == pytest.approx(4 / 12)

    # 置き換えは 1 つと数え, 大文字と小文字はそろえない
    errors, _ = names["word_errors"](["The cat ran"], ["the cat sat"])
    assert errors.tolist() == [2.0]
    with pytest.raises(ValueError, match="件数が違います"):
        names["word_errors"](["a"], ["a", "b"])


def test_spaced_texts_from_train_targets() -> None:
    """
    空白で区切った正解の文では WER を足し, 日本語のように空白の無い正解の
    文と 1 語だけの正解の文では足さないことを, 部品の決め方と参考の指標の
    口で確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = word_functions()
    spaced = names["spaced_texts"]
    assert spaced(["turn on the light", "open the door", "stop"])
    assert not spaced(["今日は晴れです", "明日は雨が降ります"])
    # 全角の空白で文節を区切った日本語の文は, 単語に区切った文としない
    assert not spaced(["今日は\u3000晴れです", "明日は\u3000雨"])
    assert not spaced(["low", "high", " low"])
    assert not spaced(["", "  "])

    # 日本語の文に英語の語が混じって空白が入る程度では区切らない
    assert not spaced(["今日は Tokyo に行く", "明日は家にいます",
                       "雨が降りました"])

    # 参考の指標の口は, 区切られているときだけ WER を返す
    code = ASSEMBLY_OUTPUTS["文"]["code"]({}, {})
    tree = ast.parse(code)
    source = "\n".join(
        ast.get_source_segment(code, node) or "" for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "reference_metrics"
        or isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id.startswith("WORD_")
            for target in node.targets
        )
    )
    found: dict = {}
    exec(source, found)
    metrics = found["reference_metrics"]({"spaced": True})
    assert [(item["metric"], item["name"]) for item in metrics] == [
        ("wer", f"{METRIC_NAMES['wer']} (参考)")
    ]
    assert metrics[0]["note"].endswith("。")
    assert found["reference_metrics"]({"spaced": False}) == []


def test_assembly_takes_only_its_pair() -> None:
    """
    役割, 出力の形, 正解の種類, 入力の種類の全ての組で, 型 assembly に
    なるのは文, 時間の区間, 雑音の除去, 数値の配列の部品の組だけで, 他の
    組の型は変わらないことを確かめる関数

    文の部品の組 (予測する, 文, 文, 音声か文か画像), 時間の区間の部品の組
    (予測する, 時間の区間, 時間の区間, 音声), 雑音の除去の部品の組 (予測
    する, 音声, 音声, 音声) と数値の配列の部品の組 (予測する, 数値の配列,
    数値の配列, 数値の配列) は, 部品を足す前は型 column で書き出せない組
    だった. 他の組で assembly が出なければ, 今の型の判定は変わらない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 入力の種類は読み込みの名前で決め, 表は読み込みを書かない
    base = example_problem("総菜を作る量")
    loaders = {None: None,
               **{kind: loader for loader, kind in CONTENT_LOADERS.items()}}
    pairs = {("predict", "text", "text", "audio"),
             ("predict", "text", "text", "text"),
             ("predict", "text", "text", "image"),
             ("predict", "segments", "segments", "audio"),
             ("predict", "audio", "audio", "audio"),
             ("predict", "array", "array", "array")}
    for role in [item["value"] for item in ROLES]:
        for output in [item["value"] for item in OUTPUTS]:
            for kind in [item["value"] for item in TARGET_KINDS]:
                for content, loader in loaders.items():
                    problem = copy.deepcopy(base)
                    set_value(problem, f"{PART}.role", role)
                    set_value(problem, f"{PART}.output", output)
                    set_value(problem, f"{PART}.target.kind", kind)
                    set_value(problem, "data.loader", loader)
                    found = skeleton_type(problem)
                    assert (found == "assembly") == (
                        (role, output, kind, content) in pairs
                    ), (role, output, kind, content, found)


def test_text_recipe_without_skeleton() -> None:
    """
    テンプレートの無い文の問題 (生成するで文, データを入れていない) でも, レシピの
    下書きと反映が止まらず, 確認の error を通知にすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 生成するで文. 指標を答えていないので確認の error が残る
    problem = example_problem("解約の引き止め")
    for key, value in [(f"{PART}.role", "generate"),
                       (f"{PART}.target.kind", "text"),
                       (f"{PART}.output", "text")]:
        problem = answer(problem, key, value)
    assert is_text_target(problem)
    start = recipe_from(problem)
    assert start["load"] is None and start["export"] is None
    assert start["recipe"] == {
        "format_version": 1, "task": "none", "steps": [],
        "split": {"method": "random", "valid": 0.15, "test": 0.15,
                  "seed": 0},
    }
    assert any("正解の文の列が決まっていません" in note
               for note in start["notes"])
    assert any("pretrained_tokenizer" in note for note in start["notes"])

    # 反映はレシピを data.recipe に持ち, 目的変数の問いは答えない
    recipe = {**start["recipe"], "target": "text",
              "target_steps": [{"op": "pretrained_tokenizer",
                                "model": "openai/whisper-tiny"}]}
    result = apply_recipe(problem, recipe)
    assert result["conflicts"] == [] and result["choices"] == []
    assert result["problem"]["data"]["recipe"] == recipe
    assert result["problem"] is not problem

    # タスクを決めるか正解の文の列が無ければエラー, 手順が無ければ注意
    levels = {item["level"] for item in apply_recipe(
        problem, {**recipe, "task": "classification"}
    )["conflicts"]}
    assert levels == {"error"}
    found = apply_recipe(problem, {**start["recipe"]})["conflicts"]
    assert [item["level"] for item in found] == ["error", "warning"]

    # 正解の文の列を削除する手順は, 列の予測と同じ文でエラー
    dropped = {**recipe, "steps": [{"op": "drop_columns",
                                    "columns": ["text"]}]}
    found = apply_recipe(problem, dropped)["conflicts"]
    assert [item["id"] for item in found] == [f"{PART}.target.column"]

    # 書き方の崩れは, 問いの id でなく問いの題で伝える
    broken = copy.deepcopy(problem)
    broken["information"]["known"] = "plan"
    notes = recipe_from(broken)["notes"]
    assert notes and not any("information.known" in note for note in notes)
    assert any("書き方が崩れています" in note for note in notes)


def test_text_recipe_answers_target(tmp_path: Path) -> None:
    """
    音声から文を出す問題では, レシピの正解の文の列を目的変数の答えに
    反映することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 下書きは正解の文の手順も持つ. 違う列を選ぶと答えも変わるが, 読み
    # 込みが付けたファイルの場所の列はエラー
    problem = speech_problem(tmp_path)
    recipe = recipe_from(problem)["recipe"]
    assert recipe["target"] == "text" and recipe["target_steps"]
    assert apply_recipe(problem, recipe)["conflicts"] == []
    result = apply_recipe(problem, {**recipe, "target": "path"})
    assert result["changes"]
    assert result["problem"]["ml"]["parts"][0]["target"]["column"] == "path"
    assert [(item["level"], item["id"]) for item in result["conflicts"]] == [
        ("error", f"{PART}.target.column")
    ]
    assert "データの読み込みが付けた列" in result["conflicts"][0]["message"]
