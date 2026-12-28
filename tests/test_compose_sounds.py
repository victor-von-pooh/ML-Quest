"""
音の公開のモデルを式の部品にする課題の, 行の読み取り, 直す所の伝え方, レシピの下
書き, 書き出すファイルを確認し, 学習の終わりまで通すテスト. 本物の重みは読まず,
重みが乱数の小さなモデルを使う
"""

import ast
from pathlib import Path
from typing import Any

import pytest
import yaml

from composed import PART, composed
from looking import PULL, WIDTH, linked, save_ears, write_sounds
from ml_quest import answer, make_project, next_steps, recipe_from
from ml_quest.compose import read_compose
from test_assembly import load_script
from test_compose_images import TRAINING, train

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
        f"E: 既製のモデル {place}{option}\nP: モデル audio -> 1",
        "a: mean(E(audio)^2) + mean(E(views)^2) + mean(P(audio)^2)", None,
        SOUNDS
    )
    assert reading.faults == []
    assert reading.networks["E"] == {"pretrained": place, "reads": "audio"}
    assert reading.models["E"] == model


@pytest.mark.parametrize(("names", "terms", "place", "words"), [
    # まだ使えない種類
    ("E: 既製のモデル facebook/encodec_24khz", "a: mean(E(audio)^2)",
     ("names", 1), "音を番号の並びに変えるか、そこから音を作るモデルです。"),
    ("E: 既製のモデル MIT/ast-finetuned-audioset-10-10-0.4593",
     "a: mean(E(audio)^2)", ("names", 1),
     "音の全体を 1 つの特徴にまとめるモデルです。"),
    # 音でないもの
    ("E: 既製のモデル facebook/dinov2-small", "a: mean(E(audio)^2)",
     ("terms", 1), "E は画像のモデルなので、audio は渡せません。"),
    (f"E: 既製のモデル {BERT}", "a: mean(E(age)^2)", ("terms", 1),
     "E は音のモデルなので、age は渡せません。"),
    (f"E: 既製のモデル {BERT}", "a: mean(E(audio, views)^2)", ("terms", 1),
     "E(audio) のように、音を 1 つだけ渡してください。"),
    ("E: 既製のモデル Qwen/Qwen2.5-0.5B", "a: mean(E(audio)^2)", ("terms", 1),
     f"音の特徴を使うなら「E: 既製のモデル {BERT}」"),
    # 1 チャンネルの波形と違う形
    (f"E: 既製のモデル {BERT}", "a: mean(E(both)^2)", ("names", 1),
     "both のチャンネルの数は 2 です。「mean(both, dim=1)」のように"),
    (f"E: 既製のモデル {BERT}\nx: 求める 16000", "a: mean(E(x)^2)",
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
    for module in TRAINING:
        pytest.importorskip(module)
    path = save_ears(tmp_path_factory.mktemp("ears"))

    return path


@pytest.mark.parametrize(("option", "epochs"), [("", 100), (", LoRA 4", 30)])
def test_train_links_sounds(
    option: str, epochs: int, ears: Path, tmp_path: Path
) -> None:
    """
    高さの並びが同じで音色の違う 2 本の音を結び付ける学習が, 問いの答えだけで終
    わりまで通り, 特徴の数を書かなくても, 受け取るモデルがその数になる
    """
    near = ("組を当てた割合 (大きいほど良い): mean(sum(za * zb, dim=1) >= "
            "max(za @ transpose(zb), dim=1) - 0.00001)")
    problem = sound_problem(tmp_path, str(ears), option, near, channels=2)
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
