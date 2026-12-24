"""
CTC で文を出す既製のモデル (wav2vec2 の ForCTC など) の課題を, 型 assembly
の文の部品で書き出して学習するテスト

小さな Wav2Vec2ForCTC と, vocab.json から作る Wav2Vec2CTCTokenizer を手元に
保存し (ネットワークを使わない), 合成の音声と文でデータセットを書き出して,
既製の重みを全体で微調整する. 戻し方はデータの分析の段階がレシピに残した
ctc を読み, 判定の表と推論パッケージの確認までを見る
"""

import json
from pathlib import Path
import sys

import pytest
import yaml

from ml_quest import (
    check_model_contract, handoff, make_project, model_contract,
    recipe_decoding, recipe_from, recipe_model_example, record_project
)
from ml_quest.verdict_files import read_verdict

# 学習の呼び方と音声の問題は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import load_script  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402
from test_text_assembly import (  # noqa: E402
    TRAINING, SECONDS, speech_problem
)

# 小さな CTC の tokenizer の語彙 (詰め物の番号 0 が CTC の空白を兼ねる.
# | は語の区切り)
VOCAB = ["<pad>", "<s>", "</s>", "<unk>", "|", *"abcdefghijklmnopqrstuvwxyz"]


def save_tiny_ctc(root: Path, transformers: object) -> Path:
    """
    小さな Wav2Vec2ForCTC と, tokenizer と feature extractor を保存する
    関数 (既製の重みの代わり)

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
    # 1 文字 1 語の語彙
    path = root / "tiny-ctc"
    path.mkdir(parents=True)
    vocab = path / "vocab.json"
    vocab.write_text(json.dumps({char: number
                                 for number, char in enumerate(VOCAB)}),
                     encoding="utf-8")
    module: object = transformers
    tokenizer = module.Wav2Vec2CTCTokenizer(  # type: ignore
        str(vocab), pad_token="<pad>", unk_token="<unk>", bos_token="<s>",
        eos_token="</s>", word_delimiter_token="|"
    )
    tokenizer.save_pretrained(path)

    # 隠れ層 16 の 1 層. 前段の畳み込みは 2 層で標本を 20 分の 1 に縮める
    config = module.Wav2Vec2Config(  # type: ignore
        vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, conv_dim=(16, 16),
        conv_stride=(5, 4), conv_kernel=(10, 4), num_feat_extract_layers=2,
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
        pad_token_id=0, bos_token_id=1, eos_token_id=2
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    module.Wav2Vec2ForCTC(config).save_pretrained(path)  # type: ignore
    module.Wav2Vec2FeatureExtractor(  # type: ignore
        feature_size=1, sampling_rate=16000, return_attention_mask=False
    ).save_pretrained(path)

    return path


def test_ctc_contract_and_example() -> None:
    """
    戻し方 ctc の約束 (教師の並びを受けず, 入力にそろい, 手順が無い) と,
    レシピの戻し方で勧める例を替える規則を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 戻し方の読み方 (書いていないレシピは autoregressive)
    ctc = {"target_steps": [{"op": "pretrained_tokenizer",
                             "state": {"decoding": "ctc", "blank": 0}}]}
    assert recipe_decoding(ctc) == "ctc"
    assert recipe_decoding({"target_steps": [{"state": {}}]}) == (
        "autoregressive"
    )
    assert recipe_decoding(None) == "autoregressive"

    # 例の替え方. 替えた例を渡しても, レシピに合う例を返す
    speech = "pretrained_speech_to_text"
    assert recipe_model_example(speech, ctc) == "pretrained_speech_to_text_ctc"
    assert recipe_model_example(speech, None) == speech
    assert recipe_model_example("pretrained_speech_to_text_ctc", {}) == speech
    assert recipe_model_example("pretrained_text_to_text", ctc) == (
        "pretrained_text_to_text"
    )
    assert recipe_model_example(None, ctc) is None


def test_ctc_problem_contract(tmp_path: Path) -> None:
    """
    音声から文を出す問題の約束が, 戻し方で変わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = speech_problem(tmp_path)
    default = model_contract(problem)
    assert default is not None
    assert (default["procedure"], default["decoding"],
            default["outputs"][0]["aligned"]) == (
        "greedy", "autoregressive", False
    )
    contract = model_contract(problem, "ctc")
    assert contract is not None
    assert (contract["procedure"], contract["decoding"],
            contract["outputs"][0]["aligned"]) == (None, "ctc", True)
    assert [item["name"] for item in contract["inputs"]] == [None]

    # CTC の定義は教師の並びを持たない
    spec = {"inputs": {"input_values": {"shape": [2, 4000]}},
            "outputs": {"logits": "wav2vec:logits"}}
    assert check_model_contract(problem, spec, decoding="ctc") == []
    assert check_model_contract(problem, spec)
    with pytest.raises(ValueError):
        model_contract(problem, "beam")

    # 書き出した config に戻し方を書かない. README は CTC の例も勧める
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert "output" not in config
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "`pretrained_speech_to_text_ctc`" in readme
    assert "`decoding: ctc`" in readme


def test_ctc_finetune_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    合成の音声と文で, 小さな Wav2Vec2ForCTC を 2 エポック微調整し, 判定の
    表と推論パッケージの確認まで通すことを確かめる関数 (ライブラリが無けれ
    ば飛ばす. ネットワークを使わない)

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
    saved = save_tiny_ctc(tmp_path, transformers)

    # 問題の設定の段階: 書き出しとレシピの下書き
    problem = speech_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)

    # データの分析の段階: 下書きの手順のモデルを保存した CTC のモデルに
    # 替え, 波形の長さをそろえる秒を書く. 件が少ないので検証用とテスト用を
    # 多めに
    recipe = start["recipe"]
    recipe["item_steps"][-1].update(model=str(saved), seconds=SECONDS)
    recipe["target_steps"][0].update(model=str(saved), length=8)
    recipe["split"].update(valid=0.25, test=0.25)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    fitted = yaml.safe_load((place / "recipe.yaml")
                            .read_text(encoding="utf-8"))
    assert recipe_decoding(fitted) == "ctc"

    # モデルの作成・選定の段階: レシピの戻し方で選んだ例の名前と形を保存した
    # モデルに
    example = recipe_model_example(handoff(problem)["model"]["example"],
                                   fitted)
    assert example == "pretrained_speech_to_text_ctc"
    spec = modelcontrol.load_example(example)
    spec["nodes"]["wav2vec"]["params"]["model_name"] = str(saved)
    spec["inputs"]["input_values"]["shape"] = [2, int(16000 * SECONDS)]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")
    assert check_model_contract(problem, spec, decoding="ctc") == []

    # 古い config に残った戻し方がレシピと違えば, 直し方の文だけで止まる
    written = project / "configs/default/train.yaml"
    kept = written.read_text(encoding="utf-8")
    written.write_text(kept + "output:\n  decoding: autoregressive\n",
                       encoding="utf-8")
    stopped = run_train(project)
    assert stopped.returncode == 1, stopped.stderr[-2000:]
    assert "output.decoding の行を消してください" in stopped.stdout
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
    before = next(row for row in rows if row["trivial_kind"] == "before")
    assert before["trivial_name"].startswith("微調整の前の既製のモデル")

    # 予測の例の表の正解は縮めない (「high」の続く文字が無くても, 正解の
    # 文は元の文のまま)
    examples = json.loads((run / "evaluations/text_examples_test.json")
                          .read_text(encoding="utf-8"))
    items = examples["rows"] if isinstance(examples, dict) else examples
    assert {item["target"] for item in items} <= {"low", "high"}
    verdict = read_verdict(run)
    assert verdict.text is not None, verdict.reason
    log = runs[0].read_text(encoding="utf-8")
    assert "テスト用の CER" in log

    # 推論パッケージは文の出力の形で, 生成の手順を持たない
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "text"
    assert not bundle.get("procedure")


def test_ctc_script_parts(tmp_path: Path) -> None:
    """
    書き出したスクリプトの, 戻し方 ctc の出力の長さ, 縮め方, 部品の確認,
    loss を, 学習を動かさずに確かめる関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    saved = save_tiny_ctc(tmp_path, transformers)
    make_project(speech_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "ctc_train")

    # 出力の長さ: 定義の lengths, 入力の注意のマスク, 全ての刻みの順
    logits = torch.zeros(2, 10, len(VOCAB))
    given = script.output_lengths(torch.zeros(2, 40), logits,
                                  torch.tensor([3, 12]))
    assert given.tolist() == [3, 10]
    assert script.output_lengths(torch.zeros(2, 40), logits,
                                 None).tolist() == [10, 10]
    script.INPUT_NAMES[:] = ["input_values", "attention_mask"]
    script.INPUT_ROWS[:] = [0, 1]
    x = torch.zeros(2, 2, 40)
    x[0, 1, :20] = 1
    x[1, 1, :] = 1
    assert script.output_lengths(x, logits, None).tolist() == [5, 10]
    script.INPUT_NAMES[:] = []
    script.INPUT_ROWS[:] = []

    # 予測は続く同じ番号と空白を縮め, 正解は縮めない (l l の間の空白で
    # 2 つの l が残り, 正解の 2 つ続く o は残る)
    tokenizer = transformers.AutoTokenizer.from_pretrained(saved)
    letter = {char: number for number, char in enumerate(VOCAB)}
    state = {"decoding": "ctc", "tokenizer": tokenizer, "blank": 0}
    ids = [letter[c] for c in "hh"] + [0] + [letter[c] for c in "eell"] + [
        0, letter["l"], letter["o"], 0, 0]
    output = {"ids": torch.tensor([ids]), "lengths": torch.tensor([12])}
    assert script.decode(output, state) == ["hello"]
    target = torch.tensor([[[letter[c] for c in "good"] + [0, 0],
                            [1, 1, 1, 1, 0, 0]]])
    assert script.target_texts(target, state) == ["good"]

    # 文を出すノードの部品と戻し方の組
    ctc_node = {"name": "wav2vec", "unit": "hf.AutoModelForCTC"}
    seq_node = {"name": "whisper", "unit": "hf.AutoModelForSpeechSeq2Seq"}
    assert script.unit_problem("ctc", ctc_node) is None
    assert script.unit_problem("autoregressive", seq_node) is None
    assert "hf.AutoModelForCTC にしてください" in script.unit_problem(
        "ctc", seq_node
    )
    assert "ForCTC で終わる" in script.unit_problem("autoregressive",
                                                    ctc_node)

    # CTC loss は有限で, 正解に合う logits ほど小さい
    labels = torch.tensor([[letter["a"], letter["b"], 0]])
    mask = torch.tensor([[1, 1, 0]])
    good = torch.full((1, 4, len(VOCAB)), -5.0)
    for step, number in enumerate([letter["a"], 0, letter["b"], 0]):
        good[0, step, number] = 5.0
    lengths = torch.tensor([4])
    small = script.batch_values((good, lengths), (labels, mask), state)
    large = script.batch_values((torch.zeros_like(good), lengths),
                                (labels, mask), state)
    assert float(small["loss"]) < float(large["loss"])
