from importlib import metadata
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import yaml

from ml_quest import (
    answer, apply_recipe, column_model_example, make_project, recipe_from,
    record_project
)

# 音声の分類の問題, スクリプトの読み込み, 学習の呼び方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import load_script  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402
from test_content_skeleton import (  # noqa: E402
    TRAINING, content_problem
)

# 役割の場所
PART = "ml.parts.0"

# 勧める例に合う, レシピの下書きの 1 件ごとの前処理
WHISPER_STEPS = [
    {"op": "resample", "rate": 16000},
    {"op": "mix_channels", "channels": 1},
    {"op": "pretrained_feature_extractor", "model": "openai/whisper-tiny"},
]

# 小さな Whisper の隠れ層の大きさ
HIDDEN = 16


def audio_problem(root: Path, method: str) -> dict:
    """
    低い音と高い音を分ける音声の分類の問題を, 作り方を変えて作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    method: str
        作り方

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = answer(content_problem("audio", root), f"{PART}.method", method)

    return problem


def save_tiny_whisper(root: Path, transformers: object) -> Path:
    """
    小さな Whisper と, Whisper の feature extractor を一時ディレクトリに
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
        モデルと feature extractor を保存したディレクトリ (モデルの名前に
        使う)
    """
    # 隠れ層 16 の 2 層のエンコーダー. 入力は whisper-tiny と同じメルの数 80
    # とフレームの数 3000
    config = transformers.WhisperConfig(  # type: ignore
        d_model=HIDDEN, encoder_layers=2, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, num_mel_bins=80,
        vocab_size=100, max_target_positions=8, pad_token_id=0,
        bos_token_id=1, eos_token_id=2, decoder_start_token_id=1
    )
    path = root / "tiny-whisper"
    transformers.WhisperModel(config).save_pretrained(path)  # type: ignore
    extractor = transformers.WhisperFeatureExtractor()  # type: ignore
    extractor.save_pretrained(path)

    return path


def nodes_model(nn: object, backbone: object) -> object:
    """
    学習済みのモデルを, 組み立てたモデルと同じ nodes.<ノード> の名前に置く関数

    Parameters
    ----------
    nn: object
        torch.nn のモジュール
    backbone: object
        学習済みのモデル

    Returns
    ----------
    model: object
        nodes.backbone に学習済みのモデルを持つモジュール
    """
    model = nn.Module()  # type: ignore
    model.nodes = nn.ModuleDict({"backbone": backbone})  # type: ignore

    return model


def missing_version(name: str) -> str:
    """
    入っていないパッケージのバージョンを求めたときと同じく止める関数

    Parameters
    ----------
    name: str
        パッケージの名前

    Returns
    ----------
    version: str
        返さない (いつも PackageNotFoundError)
    """
    raise metadata.PackageNotFoundError(name)


def test_audio_based_recipe(tmp_path: Path) -> None:
    """
    音声の分類を学習済みの重みを元に学ぶと, 勧める例が
    pretrained_audio_classifier になり, レシピの下書きに Whisper の特徴の
    抽出とその前の手順が入り, config の requires に huggingface が入ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習済みの重みを元に学ぶ作り方では, 3 つとも同じ勧め方と下書き (書き出す
    # のは最後の一部の微調整)
    for method in ("head", "finetune", "partial"):
        problem = audio_problem(tmp_path / method, method)
        assert column_model_example(
            problem, "audio"
        ) == "pretrained_audio_classifier"
        assert recipe_from(problem)["recipe"]["item_steps"] == WHISPER_STEPS
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["requires"] == ["eda", "modelcontrol", "inference",
                                  "huggingface"]
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "`pretrained_audio_classifier`" in readme
    assert "`hf.AutoAudioModel`" in readme
    assert "model: openai/whisper-tiny" in readme
    assert "`input_features` の `[None, 80, 3000]`" in readme
    assert "どちらか一方でもハッシュでなければ" in readme
    assert "`model.trainable` に名前を書いて替える" in readme

    # 一から学習は今までのまま (下書きに手順を入れず, requires も足さない)
    scratch = audio_problem(tmp_path / "scratch", "scratch")
    assert "item_steps" not in recipe_from(scratch)["recipe"]
    plain = tmp_path / "plain"
    make_project(scratch, plain)
    config = yaml.safe_load((plain / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["requires"] == ["eda", "modelcontrol", "inference"]
    readme = (plain / "README.md").read_text(encoding="utf-8")
    assert "pretrained_feature_extractor" not in readme
    assert "whisper" not in readme.lower()

    # 反映したレシピに学習済みのモデルの手順が無ければ, requires に足さない
    reflected = apply_recipe(problem, {
        **recipe_from(problem)["recipe"],
        "item_steps": [{"op": "fix_length", "seconds": 1.0}],
    })["problem"]
    other = tmp_path / "other"
    make_project(reflected, other)
    config = yaml.safe_load((other / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert "huggingface" not in config["requires"]


def test_partial_opens_last_layer(tmp_path: Path) -> None:
    """
    一部を微調整するときの既定の範囲が, 層の並びを持つ学習済みのモデルでは
    最後の層とその後ろの子になり, resnet18 では今までどおり layer4 と fc の
    ままであることを確かめる関数 (PyTorch, transformers, torchvision が
    無ければ飛ばす. 重みは読まない)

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
    models = pytest.importorskip("torchvision.models")
    project = tmp_path / "project"
    make_project(audio_problem(tmp_path, "partial"), project)
    script = load_script(project, "column_partial_open")

    # Whisper のエンコーダー: 最後の層と, 層の並びの後ろの layer_norm
    whisper = transformers.WhisperModel(transformers.WhisperConfig(
        d_model=HIDDEN, encoder_layers=3, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_ffn_dim=32, decoder_ffn_dim=32, vocab_size=100,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
        decoder_start_token_id=1
    )).get_encoder()
    assert script.open_names(
        nodes_model(torch.nn, whisper), ["backbone"]
    ) == ["nodes.backbone.layers.2", "nodes.backbone.layer_norm"]

    # wav2vec 2.0: 畳み込みの層の並びでなく, 後ろの transformer の最後の層
    wav2vec = transformers.Wav2Vec2Model(transformers.Wav2Vec2Config(
        hidden_size=HIDDEN, num_hidden_layers=3, num_attention_heads=2,
        intermediate_size=32, conv_dim=(8, 8), conv_stride=(5, 2),
        conv_kernel=(10, 3), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2
    ))
    assert script.open_names(
        nodes_model(torch.nn, wav2vec), ["backbone"]
    ) == ["nodes.backbone.encoder.layers.2"]

    # 分類の頭を持つ wav2vec 2.0: 最後の層と, 本体の後ろの頭
    classifier = transformers.Wav2Vec2ForSequenceClassification(
        transformers.Wav2Vec2Config(
            hidden_size=HIDDEN, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=32, conv_dim=(8, 8), conv_stride=(5, 2),
            conv_kernel=(10, 3), num_conv_pos_embeddings=4,
            num_conv_pos_embedding_groups=2, classifier_proj_size=8
        )
    )
    assert script.open_names(
        nodes_model(torch.nn, classifier), ["backbone"]
    ) == ["nodes.backbone.wav2vec2.encoder.layers.1",
          "nodes.backbone.projector", "nodes.backbone.classifier"]

    # wav2vec2-base と同じ形 (12 層. 畳み込みも層の並び): transformer の
    # 最後の層だけ
    base = transformers.Wav2Vec2Model(transformers.Wav2Vec2Config(
        hidden_size=HIDDEN, num_attention_heads=2, intermediate_size=32,
        conv_dim=(8,) * 7, num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2
    ))
    assert script.open_names(
        nodes_model(torch.nn, base), ["backbone"]
    ) == ["nodes.backbone.encoder.layers.11"]

    # 後から足したアダプター (encoder の後ろに登録した層の並び) より
    # パラメータの多い encoder の層の並びを選び, アダプターも開く
    adapter = transformers.Wav2Vec2Model(transformers.Wav2Vec2Config(
        hidden_size=HIDDEN, num_hidden_layers=3, num_attention_heads=2,
        intermediate_size=32, conv_dim=(8, 8), conv_stride=(5, 2),
        conv_kernel=(10, 3), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, add_adapter=True,
        num_adapter_layers=2, output_hidden_size=HIDDEN
    ))
    assert script.open_names(
        nodes_model(torch.nn, adapter), ["backbone"]
    ) == ["nodes.backbone.encoder.layers.2", "nodes.backbone.adapter"]

    # BERT: 最後の層と pooler
    bert = transformers.BertModel(transformers.BertConfig(
        vocab_size=50, hidden_size=HIDDEN, num_hidden_layers=3,
        num_attention_heads=2, intermediate_size=32
    ))
    assert script.open_names(
        nodes_model(torch.nn, bert), ["backbone"]
    ) == ["nodes.backbone.encoder.layer.2", "nodes.backbone.pooler"]

    # 本体の後ろに小さな頭の並びを登録した自作のモデル: 本体の最後の層と頭
    custom = torch.nn.Module()
    custom.body = torch.nn.ModuleList(
        [torch.nn.Linear(HIDDEN, HIDDEN) for _ in range(3)]
    )
    custom.heads = torch.nn.ModuleList(
        [torch.nn.Linear(HIDDEN, 2) for _ in range(2)]
    )
    assert script.open_names(
        nodes_model(torch.nn, custom), ["backbone"]
    ) == ["nodes.backbone.body.2", "nodes.backbone.heads"]

    # resnet18 は層の並びが無いので, 今までどおり最後の 2 つの子
    resnet = models.resnet18()
    assert script.open_names(
        nodes_model(torch.nn, resnet), ["backbone"]
    ) == ["nodes.backbone.layer4", "nodes.backbone.fc"]


@pytest.mark.parametrize("case", ["same", "name", "commit", "branch"])
def test_feature_extractor_check(tmp_path: Path, case: str) -> None:
    """
    列の予測のテンプレートが, データセットのレシピの pretrained_feature_extractor の
    名前とバージョンを入力につながる学習済みの重みを読むノードと比べ, 名前と
    違うハッシュで止まり, 比べられないバージョンでは警告だけを残すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        比べる組 (same はどちらも同じハッシュ, name は名前が違う, commit は
        ハッシュが違う, branch はレシピのバージョンが枝の名前)

    Returns
    ----------
    None
    """
    # 勧める例と同じ形の定義 (重みは読まない)
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(audio_problem(tmp_path, "partial"), project)
    script = load_script(project, f"column_extractor_{case}")
    commit, other = "a" * 40, "b" * 40
    spec = {
        "format_version": 1, "name": "audio",
        "inputs": {"input_features": {"shape": [2, 80, 3000]}},
        "nodes": {
            "backbone": {
                "unit": "hf.AutoAudioModel",
                "params": {"model_name": "openai/whisper-tiny",
                           "revision": commit},
                "inputs": {"input_features": "input_features"},
            },
            "pool": {"unit": "op.Mean", "params": {"dim": 1},
                     "inputs": "backbone:last_hidden_state"},
            "head": {"unit": "nn.Linear", "inputs": "pool",
                     "params": {"in_features": 384, "out_features": 2}},
        },
        "outputs": {"logits": "head"},
    }
    path = project / "models" / "model.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")

    # ML-EDA の model_inputs が返す, feature_extractor を持つ入力
    source = {
        "same": {"model": "openai/whisper-tiny", "revision": commit},
        "name": {"model": "facebook/wav2vec2-base", "revision": commit},
        "commit": {"model": "openai/whisper-tiny", "revision": other},
        "branch": {"model": "openai/whisper-tiny", "revision": "main"},
    }[case]
    script.model_inputs = lambda place: {"inputs": [
        {"name": "input_features", "feature_extractor": source}
    ]}
    problem = script.recipe_problems(path, project / "data",
                                     script.based_nodes(path))
    notes = list(script.METHOD_NOTES)
    if case == "same":
        assert problem is None and notes == []
    elif case == "name":
        assert problem is not None
        assert "pretrained_feature_extractor" in problem
        assert "facebook/wav2vec2-base" in problem
        assert "音声から特徴を取り出す手順と学習済みの重みをそろえる" in problem
    elif case == "commit":
        assert problem is not None and other in problem and commit in problem
    else:
        assert problem is None and len(notes) == 1
        assert "コミットのハッシュに固定する" in notes[0]


def test_version_notes(tmp_path: Path) -> None:
    """
    レシピに残った transformers のバージョンが学習の環境と違うときだけ,
    train.log に書く文を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in (*TRAINING, "transformers"):
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(audio_problem(tmp_path, "partial"), project)
    script = load_script(project, "column_version_notes")
    installed = metadata.version("transformers")

    # 同じバージョン, 残していない手順, 違うバージョン
    steps = [
        {"op": "resample", "state": {}},
        {"op": "pretrained_feature_extractor",
         "state": {"transformers": installed}},
    ]
    assert script.version_notes(
        SimpleNamespace(recipe={"item_steps": steps})
    ) == []
    steps[1]["state"]["transformers"] = "0.0.1"
    notes = script.version_notes(SimpleNamespace(recipe={"item_steps": steps}))
    assert notes == [
        "データセットのレシピにある pretrained_feature_extractor は "
        "transformers 0.0.1 で当てはめましたが, 学習の環境の transformers は "
        f"{installed} です. 結果が変わることがあります"
    ]

    # 学習の環境に transformers が無いとき
    script.metadata = SimpleNamespace(
        version=missing_version,
        PackageNotFoundError=metadata.PackageNotFoundError
    )
    notes = script.version_notes(SimpleNamespace(recipe={"item_steps": steps}))
    assert notes[0].endswith("学習の環境に transformers が入っていません. "
                             "結果が変わることがあります")


def test_audio_partial_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    音声の分類を一部の微調整で書き出し, レシピの下書きの特徴の抽出で書き
    出したデータセットと pretrained_audio_classifier で, 推論パッケージまで
    通ることを確かめる関数 (PyTorch, transformers, 段階のライブラリが無ければ
    飛ばす. ネットワークを使わない)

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
    saved = save_tiny_whisper(tmp_path, transformers)

    # 問題の設定の段階: 勧める例とレシピの下書き
    problem = audio_problem(tmp_path, "partial")
    example = column_model_example(problem, "audio")
    project = tmp_path / "project"
    make_project(problem, project)

    # データの分析の段階: 下書きの手順のモデルを保存した Whisper に替える
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["item_steps"][-1]["model"] = str(saved)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    inputs = eda.model_inputs(place)
    assert [item["name"] for item in inputs["inputs"]] == ["input_features"]
    assert inputs["inputs"][0]["feature_extractor"]["model"] == str(saved)

    # レシピに残った transformers のバージョンを古い値にする (train.log に
    # 1 行書くかを見る)
    recipe_file = place / "recipe.yaml"
    fitted = yaml.safe_load(recipe_file.read_text(encoding="utf-8"))
    fitted["item_steps"][-1]["state"]["transformers"] = "0.0.1"
    recipe_file.write_text(yaml.safe_dump(fitted, allow_unicode=True),
                           encoding="utf-8")

    # モデルの作成・選定の段階: 同梱の例のモデルの名前を保存した Whisper に
    # 替え, 頭の前のバッチ正規化と頭の大きさを合わせる
    spec = modelcontrol.load_example(example)
    spec["nodes"]["backbone"]["params"]["model_name"] = str(saved)
    spec["nodes"]["norm"]["params"]["num_features"] = HIDDEN
    spec["nodes"]["head"]["params"]["in_features"] = HIDDEN
    spec["nodes"]["head"]["params"]["out_features"] = inputs["outputs"]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 1 エポックで推論パッケージまで. 学ぶのは最後の層と layer_norm と頭
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert ("学習する所: nodes.backbone.model.layers.1, "
            "nodes.backbone.model.layer_norm") in log
    assert "transformers 0.0.1 で当てはめました" in log
    assert "確かめられません" in log
    bundle = yaml.safe_load((runs[0].parent / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "class"

    # 止めた最初の層は保存したまま
    final = torch.load(runs[0], weights_only=True)
    base = transformers.WhisperModel.from_pretrained(saved).state_dict()
    key = "layers.0.fc1.weight"
    assert torch.equal(final[f"nodes.backbone.model.{key}"],
                       base[f"encoder.{key}"])

    # 定義のモデルの名前を替えると, 出力先を作る前に止まる
    spec["nodes"]["backbone"]["params"]["model_name"] = str(tmp_path)
    modelcontrol.dump_spec(spec, folder / "model.yaml")
    stopped = run_train(project, "trainer.epochs=1")
    assert stopped.returncode == 1
    assert "pretrained_feature_extractor のモデル" in stopped.stdout
    assert len(list((project / "outputs").glob("*/*/*/train.log"))) == 1
