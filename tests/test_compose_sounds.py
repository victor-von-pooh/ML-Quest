"""
音の公開のモデルを式の部品にする課題の, 行の読み取り, 直す所の伝え方, レシピの下
書き, 書き出すファイルを確認し, 学習の終わりまで通すテスト. 本物の重みは読まず,
重みが乱数の小さなモデルを使う
"""

import ast
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from composed import composed
from looking import PULL, WIDTH, linked, save_ears, write_sounds
from ml_quest import answer, make_project, next_steps, recipe_from
from ml_quest.compose import read_compose
from ml_quest.questions import PART
from shared import TUNING
from test_assembly import load_script
from test_compose_images import train

# 音のモデルと, 音声と組にした波形, 2 チャンネルの波形, 列のデータ
BERT = "ntu-spml/distilhubert"
SOUNDS = {"audio": [1, 8000], "views": [16000], "both": [2, 16000],
          "age": [1]}


def sound_problem(
    root: Path, place: str = BERT, option: str = "", measures: str = "",
    **sounds: Any
) -> dict:
    """
    2 本の音を結び付ける課題の, 問題の設定を作る関数

    Parameters
    ----------
    root: Path
        音を書く場所
    place: str = BERT
        音のモデルの名前か, 重みのフォルダ
    option: str = ""
        モデルの名前の後に書くこと
    measures: str = ""
        確認に使う値
    sounds: Any
        write_sounds に渡すもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 入れたデータの形を読むので, ML-EDA の無い環境では飛ばす
    pytest.importorskip("ml_eda")
    source = write_sounds(root, **sounds)
    problem = composed("squeeze", source, root / "copies")
    names = linked(place, option, first="audio")
    for part, text in (("names", names), ("terms", PULL),
                       ("measures", measures or None), ("uses", None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


@pytest.mark.parametrize(("place", "option", "model"), [
    (BERT, "", {"frozen": True}), ("facebook/wav2vec2-base", "",
                                   {"frozen": True}),
    ("openai/whisper-tiny", ", LoRA 8", {"lora": 8, "checkpointing": True}),
    # 名前では分からないモデルは, 入れたデータから決める
    ("../models/mine", "", {"frozen": True})
])
def test_sound_model_is_kept_as_published(
    place: str, option: str, model: dict
) -> None:
    """
    音のモデルは, 何も書かなければ固定する. LoRA を書いたときだけ学習する
    """
    reading = read_compose(
        f"E: 学習済みのモデル {place}{option}\nP: モデル audio -> 1",
        "a: mean(E(audio)^2) + mean(E(views)^2) + mean(P(audio)^2)", None,
        SOUNDS
    )
    assert reading.faults == []
    assert reading.networks["E"] == {"pretrained": place, "reads": "audio"}
    assert reading.models["E"] == model


@pytest.mark.parametrize(("names", "terms", "place", "words"), [
    # まだ使えない種類
    ("E: 学習済みのモデル facebook/encodec_24khz", "a: mean(E(audio)^2)",
     ("names", 1), "音を番号の並びに変えるか、そこから音を作るモデルです。"),
    ("E: 学習済みのモデル MIT/ast-finetuned-audioset-10-10-0.4593",
     "a: mean(E(audio)^2)", ("names", 1),
     "音の全体を 1 つの特徴にまとめるモデルです。"),
    # 音でないもの
    ("E: 学習済みのモデル facebook/dinov2-small", "a: mean(E(audio)^2)",
     ("terms", 1), "E は画像のモデルなので、audio は渡せません。"),
    (f"E: 学習済みのモデル {BERT}", "a: mean(E(age)^2)", ("terms", 1),
     "E は音のモデルなので、age は渡せません。"),
    (f"E: 学習済みのモデル {BERT}", "a: mean(E(audio, views)^2)", ("terms", 1),
     "E(audio) のように、音を 1 つだけ渡してください。"),
    ("E: 学習済みのモデル Qwen/Qwen2.5-0.5B", "a: mean(E(audio)^2)", ("terms", 1),
     f"音の特徴を使うなら「E: 学習済みのモデル {BERT}」"),
    # 1 チャンネルの波形と違う形
    (f"E: 学習済みのモデル {BERT}", "a: mean(E(both)^2)", ("names", 1),
     "both のチャンネルの数は 2 です。「mean(both, dim=1)」のように"),
    (f"E: 学習済みのモデル {BERT}\nx: 求める 16000", "a: mean(E(x)^2)",
     ("names", 1), "x の 1 件の形は違います。")
])
def test_faults_of_sound_model(
    names: str, terms: str, place: tuple, words: str
) -> None:
    """
    音のモデルの使い方の間違いは, 書き出す前に, 直す行と直し方を伝える
    """
    if "求める" not in names:
        names += "\nP: モデル audio -> 1"
        terms += " + mean(P(audio)^2)"
    faults = read_compose(names, terms, None, SOUNDS).faults
    assert (faults[0].field, faults[0].line) == place
    assert words in faults[0].sentence


@pytest.mark.parametrize("channels", [1, 2])
def test_recipe_fits_sounds_to_model(channels: int, tmp_path: Path) -> None:
    """
    音の周波数とチャンネルの数は, レシピの下書きがモデルに合わせ, 理由を伝える
    """
    start = recipe_from(sound_problem(tmp_path, count=6, channels=channels))
    assert start["recipe"]["item_steps"] == [
        {"op": "resample", "rate": 16000},
        {"op": "mix_channels", "channels": 1}
    ]
    note = next(note for note in start["notes"] if "公開の音のモデル" in note)
    assert "「リサンプリング」で 16,000 Hz に" in note
    assert "views は、16,000 Hz の 1 チャンネルの波形で" in note


def test_written_project(tmp_path: Path) -> None:
    """
    書き出したコードは読めて, 音の周波数を, データの分析の手順から読む. 定義の
    周波数が違えば, データに合わせて書き替える
    """
    problem, project = sound_problem(tmp_path, count=6), tmp_path / "project"
    make_project(problem, project)
    text = (project / "train.py").read_text(encoding="utf-8")
    ast.parse(text)
    assert max(map(len, text.splitlines())) <= 79
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert config["networks"]["E"] == {
        "spec": "models/E.yaml", "pretrained": BERT, "reads": "audio",
        "gives": "summary"
    }
    steps = "".join(step["text"] for step in next_steps(problem))
    assert "「リサンプリング」で 16,000 Hz に" in steps
    assert "E は配られた重みのまま使い、学習では変えません" in steps

    # 24,000 Hz で学習したモデルのために, リサンプリングの値を替えたとき
    omegaconf = pytest.importorskip("omegaconf")
    pytest.importorskip("ml_modelcontrol")
    script = load_script(project, "sound_rate")
    place = project / "outputs/dataset/recipe.yaml"
    place.parent.mkdir(parents=True)
    config = omegaconf.OmegaConf.create(config)
    place.write_text("item_steps: [{op: resample, rate: 24000}]")
    script.set_rate(project / "models/E.yaml", script.sound_rate(config))
    spec = yaml.safe_load((project / "models/E.yaml").read_text("utf-8"))
    assert spec["nodes"]["body"]["params"] == {
        "model_name": BERT, "sampling_rate": 24000
    }


@pytest.mark.parametrize(("place", "names", "taken", "made"), [
    # 刻みごとの特徴と, 並びの変わらない計算
    (BERT, "P: モデル h -> h と同じ", "series", "series"),
    (BERT, "g = transpose(h)\nP: モデル g -> h と同じ", "wave", "series"),
    (BERT, "g = h[:, 1:] / norm(h[:, 1:], dim=2, keepdim=True)\n"
     "P: モデル g -> 1", "series", None),
    (BERT, "g = cat(stop(h), noise(h), dim=2)\nP: モデル g -> 1", "series",
     None),
    # 1 つの刻みの特徴, 刻みどうしの近さ, 全体の特徴
    (BERT, "g = h[:, 0]\nP: モデル g -> 1", None, None),
    (BERT, "g = h @ transpose(h)\nP: モデル g -> 1", None, None),
    (f"{BERT}, 全体", "P: モデル h -> 1", None, None),
    # 画像の位置ごとの特徴と, 縦と横のある潜在表現
    ("facebook/dinov2-small", "P: モデル h -> 1", "series", None),
    ("madebyollin/taesd, encoder", "P: モデル h -> 1", None, None)
])
def test_order_of_features(
    place: str, names: str, taken: Optional[str], made: Optional[str]
) -> None:
    """
    公開のモデルの特徴の軸が, 並び x 特徴 (series) か 特徴 x 並び (wave) かは,
    式から決める. 分からなければ印を付けない
    """
    data = {"audio": [1, 16000], "image": [3, 224, 224]}
    source = "audio" if BERT in place else "image"
    given = "g" if "g =" in names else "h"
    reading = read_compose(
        f"E: 学習済みのモデル {place}\nh = E({source})\n{names}",
        f"a: mean(P({given})^2)", None, data
    )
    assert reading.faults == []
    ports = reading.networks["P"]
    assert ports["inputs"][given].get("axes") == taken
    assert ports["outputs"]["out"].get("axes") == made


@pytest.mark.parametrize(("word", "kind", "channels"), [
    ("", "series", 768), ("時系列 ", "series", 768), ("波形 ", "wave", 49)
])
def test_model_follows_sound_in_time(
    word: str, kind: str, channels: int, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    特徴の数が刻みの数より多くても, 刻みに沿って読むモデルを組み立てる. 種類の
    言葉を書いていれば, その言葉のとおりに組み立てる
    """
    problem, project = sound_problem(tmp_path, count=6), tmp_path / "project"
    for part, text in (
        ("names", f"E: 学習済みのモデル {BERT}\nh = E(audio)\n"
                  f"P: モデル {word}h -> 1 x 100"), ("terms", "a: mean(P(h)^2)")
    ):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    row = config["networks"]["P"]
    assert row["inputs"] == {"h": {"kind": kind, "formula": "h"}}

    # 公開のモデルを読む代わりに, 1 秒の音の特徴と同じ形の値を渡す
    torch = pytest.importorskip("torch")
    for module in ("omegaconf", "ml_modelcontrol", "ml_found"):
        pytest.importorskip(module)
    script = load_script(project, "write_spec")
    monkeypatch.setattr(script, "fed_values",
                        lambda *given: torch.zeros(2, 49, 768))
    spec = script.write_spec(row, {}, None, {})
    first = next(node for node in spec["nodes"].values()
                 if node["unit"] == "nn.Conv1d")
    assert first["params"]["in_channels"] == channels


@pytest.fixture(scope="module")
def ears(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    公開のモデルの代わりの, 小さな音のモデルを 1 回だけ作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    for module in TUNING:
        pytest.importorskip(module)
    path = save_ears(tmp_path_factory.mktemp("ears"))

    return path


@pytest.mark.parametrize(("option", "epochs"), [("", 100), (", LoRA 4", 30)])
def test_train_links_sounds(
    option: str, epochs: int, ears: Path, tmp_path: Path
) -> None:
    """
    高さの並びが同じで音色の違う 2 本の音を結び付ける学習が, 問いの答えだけで終
    わりまで通り, 特徴の数を書かなくても, 受け取るモデルがその数になる. 固定した
    モデルも, LoRA で調整したモデルも, 新しい音の特徴を推論の段階で計算できる
    """
    inference = pytest.importorskip("ml_inference")
    near = ("組を当てた割合 (大きいほど良い): mean(sum(za * zb, dim=1) >= "
            "max(za @ transpose(zb), dim=1) - 0.00001)")
    problem = sound_problem(tmp_path, str(ears), option, near, channels=2)
    problem = answer(problem, f"{PART}.compose.uses", "音の特徴: za")
    project = tmp_path / "project"
    code, shown = train(problem, project, f"trainer.epochs={epochs}",
                        "optimizer.params.lr=0.01")
    assert code == 0, shown[-3000:]
    run = next((project / "outputs/compose").glob("*/*"))
    spec = yaml.safe_load((run / "models/P.yaml").read_text("utf-8"))
    assert spec["inputs"]["h"]["shape"][1:] == [WIDTH]
    history = (run / "history.csv").read_text("utf-8").splitlines()
    losses = [float(line.split(",")[1]) for line in history[1:]]
    assert losses[-1] < losses[0] * 0.95
    assert f"公開のモデル E ({ears.resolve()}): " in shown

    # 音だけのフォルダを渡して計算した特徴 (長さが 1 の 8 つの値)
    assert "「音の特徴」: 推論の段階で使えます。" in shown
    row, = inference.read_formula_bundles(run / "inference")
    sounds = write_sounds(tmp_path / "new", count=4, channels=2) / "sounds"
    codes = inference.predict(row["bundle"], sounds).filter(
        like="音の特徴"
    ).to_numpy(dtype=float)
    assert codes.shape == (4, 8)
    assert (codes**2).sum(axis=1) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize(("steps", "words"), [
    ([{"op": "mix_channels", "channels": 1}],
     "音のサンプリング周波数が分かりません。"),
    ([{"op": "resample", "rate": 8000}],
     "「リサンプリング」で 16,000 Hz にそろえてください。")
])
def test_train_stops_on_other_rates(
    steps: list, words: str, ears: Path, tmp_path: Path
) -> None:
    """
    周波数の分からない音と, モデルが学習したものと違う周波数の音では, 間違った
    特徴で学習せずに, 始める前に止まる
    """
    problem = sound_problem(tmp_path, str(ears))
    project = tmp_path / "project"
    code, shown = train(problem, project, recipe={"item_steps": steps})
    assert code != 0 and words in shown
    assert "Traceback" not in shown and "ネットワーク" not in shown
    assert not (project / "outputs/compose").exists()
