from pathlib import Path
import sys

import pytest
import yaml

from ml_quest import (
    answer, attach_data, column_model_example, example_problem, make_project,
    project_error, recipe_from, record_project
)

# 学習の呼び方と学習に要るライブラリは, 学習済みの重みのテンプレートのテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import run_train  # noqa: E402
from test_content_skeleton import TRAINING  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 階数ごとの要望の文の言い回し (階数はフォルダの名前で, 分類のクラス)
REQUESTS = {
    "2": ["a small house with two floors and a garden",
          "two floors for my family near the park",
          "a quiet home with two floors and a garage"],
    "5": ["an office building with five floors near the station",
          "five floors of shops and offices downtown",
          "a tall office with five floors and an elevator"],
}

# トークン列の長さ
LENGTH = 16


def write_requests(root: Path) -> Path:
    """
    建物の要望の文を, 階数の名前のフォルダに分けて置く関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <階数>/<文>.txt のディレクトリ
    """
    # 階数ごとに 12 件 (言い回しを繰り返し, 番号の語を足す)
    path = root / "requests"
    for floors, phrases in REQUESTS.items():
        (path / floors).mkdir(parents=True)
        for index in range(12):
            text = f"{phrases[index % len(phrases)]} plan {index}"
            (path / floors / f"{index}.txt").write_text(
                text, encoding="utf-8"
            )

    return path


def save_tiny_bert(root: Path, transformers: object) -> Path:
    """
    要望の文の語彙だけの tokenizer と, 小さな BERT を一時ディレクトリに
    保存する関数 (ネットワークを使わないため. 学習済みの重みの代わり)

    Parameters
    ----------
    root: Path
        保存する場所
    transformers: object
        transformers のモジュール

    Returns
    ----------
    path: Path
        tokenizer とモデルを保存したディレクトリ (モデルの名前に使う)
    """
    # 特別な語と, 要望の文に出る語の語彙
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    for phrases in REQUESTS.values():
        for phrase in phrases:
            words += [w for w in phrase.split() if w not in words]
    words += ["plan"]
    core = Tokenizer(models.WordLevel(
        {word: index for index, word in enumerate(words)}, unk_token="[UNK]"
    ))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    path = root / "tiny-bert"
    transformers.PreTrainedTokenizerFast(  # type: ignore
        tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(path)

    # 隠れ層 16 の 1 層の BERT
    config = transformers.BertConfig(  # type: ignore
        vocab_size=len(words), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=LENGTH * 2
    )
    transformers.BertModel(config).save_pretrained(path)  # type: ignore

    return path


def floors_problem(root: Path) -> dict:
    """
    要望の文から階数を分類する問題の設定を, 頭だけ学習で作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (accuracy で監視)
    """
    # 見本の課題の答えのうち, データと作り方で変わる所を変える
    eda = pytest.importorskip("ml_eda")
    source = write_requests(root)
    columns = [str(name) for name in eda.load_data(source).frame.columns]
    problem = example_problem("解約の引き止め")
    for key, value in (
        ("information.columns", columns),
        (f"{PART}.target.column", "label"),
        (f"{PART}.positive", "5"),
        ("information.known", [name for name in columns if name != "label"]),
        ("information.forbidden", []),
        (f"{PART}.evaluation.metric", "accuracy"),
        (f"{PART}.method", "head"),
    ):
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(source), copy_to=str(root / "copies"))

    return problem


def test_based_text_example() -> None:
    """
    文の分類で学習済みの重みを元に学ぶ作り方を選ぶと, 学習済みの BERT を読むテンプレート
    を勧めることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 文の分類は bert_classifier. 一から学習なら今までの LSTM のまま
    problem = example_problem("解約の引き止め")
    for method in ("head", "partial", "finetune"):
        based = answer(problem, f"{PART}.method", method)
        assert project_error(based) is None
        assert column_model_example(based, "text") == "bert_classifier"
    assert column_model_example(problem, "text") == "lstm_classifier"


def test_based_text_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    要望の文から階数を分類する問題を頭だけ学習で書き出し, 文を学習済みの
    モデルの tokenizer で番号にして bert_classifier を置くと, 1 エポックで
    推論パッケージまで通ることを確認する関数 (PyTorch, transformers, 段階の
    ライブラリが無ければ飛ばす. ネットワークを使わない)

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
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    eda = pytest.importorskip("ml_eda")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = save_tiny_bert(tmp_path, transformers)

    # テンプレートは問題の設定と文の入力から引く
    problem = floors_problem(tmp_path)
    assert project_error(problem) is None
    example = column_model_example(problem, "text")
    assert example == "bert_classifier"
    project = tmp_path / "project"
    make_project(problem, project)

    # データの分析の段階: 文を学習済みのモデルの tokenizer で番号にする
    start = recipe_from(problem)
    start["recipe"]["item_steps"] = [{
        "op": "pretrained_tokenizer", "model": str(saved), "length": LENGTH
    }]
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)
    inputs = eda.model_inputs(place)
    assert [item["name"] for item in inputs["inputs"]] == [
        "input_ids", "attention_mask"
    ]

    # モデルの作成・選定の段階: 同梱の例を読み, モデルの名前を保存した
    # BERT のパスに替え, 入力の形と頭の大きさをデータセットと BERT に
    # 合わせる
    spec = modelcontrol.load_example(example)
    spec["nodes"]["bert"]["params"]["model_name"] = str(saved)
    spec["nodes"]["head"]["params"]["in_features"] = 16
    spec["nodes"]["head"]["params"]["out_features"] = inputs["outputs"]
    for item in inputs["inputs"]:
        spec["inputs"][item["name"]]["shape"] = [2, *item["shape"][1:]]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 1 エポックで推論パッケージまで. 推論パッケージは 1 件の配列の行を
    # input_ids と attention_mask に分けて読む
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    bundle = yaml.safe_load((runs[0].parent / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "class"
    assert bundle["inputs"]["input_ids"]["row"] == 0
    assert bundle["inputs"]["attention_mask"]["row"] == 1
    assert bundle["inputs"]["input_ids"]["tokenizer"]["model"] == str(saved)
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert "学習済みの重みを読むノード: bert" in log

    # 頭だけ学習なので, BERT の重みは保存したまま
    final = torch.load(runs[0], weights_only=True)
    base = transformers.BertModel.from_pretrained(saved).state_dict()
    key = "embeddings.word_embeddings.weight"
    assert torch.equal(final[f"nodes.bert.model.{key}"], base[key])

    # 定義のモデルの名前をレシピの tokenizer と違うものにすると, 出力先を
    # 作る前に止まる
    spec["nodes"]["bert"]["params"]["model_name"] = str(tmp_path)
    modelcontrol.dump_spec(spec, folder / "model.yaml")
    stopped = run_train(project, "trainer.epochs=1")
    assert stopped.returncode == 1
    assert "pretrained_tokenizer のモデル" in stopped.stdout
    assert "文を番号にした tokenizer の手順と学習済みの重みをそろえる" in stopped.stdout
    assert len(list((project / "outputs").glob("*/*/*/train.log"))) == 1
