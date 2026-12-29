"""
画像の公開のモデルを式の部品にする課題の, 行の読み取り, 直す所の伝え方, 書き出
すファイル, レシピの下書きを確認し, 学習の終わりまで通すテスト. 本物の重みは読
まず, 重みが乱数の小さなモデルを使う
"""

import ast
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional

import pytest
import yaml

from composed import FORMULAS, PART, composed
from looking import PULL, WIDTH, linked, save_eyes, write_pictures
from ml_quest import answer, get_value, make_project, next_steps, recipe_from
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_language_skeleton import rename_ready
from ml_quest.compose_public import family_of, image_side
from ml_quest.compose_public_skeleton import feeding_first
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import network_rows
from test_assembly import load_script
from test_compose_training import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "transformers", "peft", "PIL.Image", "ml_eda",
            "ml_found.compose", "ml_modelcontrol")

# 画像のモデルと, 画像と組にした画像のデータ
DINO = "facebook/dinov2-small"
IMAGES = {"image": [3, 256, 256], "views": [3, 224, 224], "age": [1]}


def picture_problem(
    root: Path, names: str, terms: str = PULL, measures: str = "",
    **pictures: Any
) -> dict:
    """
    画像を入れて, 4 つの欄に答えた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        画像を書く場所
    names: str
        式で使うもの
    terms: str = PULL
        小さくするもの
    measures: str = ""
        確認に使う値
    pictures: Any
        write_pictures に渡すもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    source = write_pictures(root, **pictures)
    problem = composed("squeeze", source, root / "copies")
    for part, text in (("names", names), ("terms", terms),
                       ("measures", measures or None), ("uses", None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


@pytest.mark.parametrize(("place", "family"), [
    (DINO, "image"), ("openai/clip-vit-base-patch32", "image"),
    ("google/siglip2-base-patch16-224", "image"),
    ("../models/resnet50", "image"), ("microsoft/resnet-50", "image"),
    ("vit/some-model", ""),
    ("stabilityai/sd-vae-ft-mse", "latent"), ("madebyollin/taesd", "latent"),
    ("facebook/wav2vec2-base", "audio"), ("openai/whisper-tiny", "audio"),
    ("google-bert/bert-base-uncased", "text"),
    ("sentence-transformers/all-MiniLM-L6-v2", "text"),
    ("intfloat/multilingual-e5-small", "text"), ("BAAI/bge-m3", "text"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "language"), ("microsoft/phi-2", "language")
])
def test_family_of_published_model(place: str, family: str) -> None:
    """
    公開のモデルの種類は, 名前の終わりの部分から決める
    """
    assert family_of(place) == family


@pytest.mark.parametrize(("place", "side"), [
    (DINO, 224), ("google/vit-base-patch16-384", 384),
    ("microsoft/swinv2-tiny-patch4-window8-256", 256),
    ("google/vit-base-patch16-224-in21k", 224), ("microsoft/resnet-152", 224)
])
def test_side_of_published_model(place: str, side: int) -> None:
    """
    読む画像の大きさは, 名前に書いてあればその数にする. 層の数とは取り違えない
    """
    assert image_side(place) == side


@pytest.mark.parametrize(("place", "option", "network", "model"), [
    (DINO, "", {}, {"frozen": True}), (DINO, ", 固定", {}, {"frozen": True}),
    (DINO, ", LoRA 8", {}, {"lora": 8, "checkpointing": True}),
    (DINO, ", 全体, LoRA 4", {"whole": True},
     {"lora": 4, "checkpointing": True}),
    # 途中の計算を捨ててメモリを減らす機能の無いモデル
    ("facebook/convnextv2-tiny-22k-224", ", LoRA 4", {}, {"lora": 4}),
    # 名前では分からないモデルは, 入れたデータから決める
    ("../models/mine", "", {}, {"frozen": True})
])
def test_image_model_is_kept_as_published(
    place: str, option: str, network: dict, model: dict
) -> None:
    """
    画像のモデルは, 何も書かなければ固定する. LoRA を書いたときだけ学習する
    """
    reading = read_compose(
        f"E: 既製のモデル {place}{option}\nP: モデル image -> 1",
        "a: mean(E(image)^2) + mean(P(image)^2)", None, IMAGES
    )
    assert reading.faults == []
    assert reading.networks["E"] == {
        "pretrained": place, "reads": "image", **network
    }
    assert compose_config(reading)["models"]["E"] == model


@pytest.mark.parametrize(("names", "terms", "place", "words"), [
    # まだ使えない種類
    ("E: 既製のモデル stabilityai/sdxl-turbo", "a: mean(E(image)^2)",
     ("names", 1), "文から画像を作るモデルです。この種類の公開のモデルは、式で"
                   "はまだ使えません。"),
    ("E: 既製のモデル facebook/wav2vec2-base", "a: mean(E(image)^2)",
     ("terms", 1), "E は音のモデルなので、image は渡せません。"),
    ("E: 既製のモデル google-bert/bert-base-uncased", "a: mean(E(image)^2)",
     ("terms", 1), "E は文のモデルなので、image は渡せません。"),
    # 書けない指定
    (f"E: 既製のモデル {DINO}, 平均", "a: mean(E(image)^2)",
     ("names", 1), "「平均」を読めません。"),
    ("E: 既製のモデル microsoft/resnet-50, LoRA 8", "a: mean(E(image)^2)",
     ("names", 1), "microsoft/resnet-50 には、LoRA を足せる層がありません。"),
    ("E: 既製のモデル Qwen/Qwen2.5-0.5B, 全体\nqa: 文 image に続けて age",
     "a: mean(E(qa, qa_mask)^2)", ("names", 1),
     "「全体」を付けられるのは、画像と音のモデルだけです。"),
    # 画像でないもの
    (f"E: 既製のモデル {DINO}", "a: mean(E(age)^2)", ("terms", 1),
     "E は画像のモデルなので、age は渡せません。"),
    (f"E: 既製のモデル {DINO}", "a: mean(E(image, views)^2)", ("terms", 1),
     "E(image) のように、画像を 1 つだけ渡してください。"),
    (f"E: 既製のモデル {DINO}", "a: mean(E^2)", ("terms", 1),
     "E(image) のように、画像を 1 つだけ渡してください。"),
    ("E: 既製のモデル Qwen/Qwen2.5-0.5B", "a: mean(E(image)^2)", ("terms", 1),
     "続きを書く言語モデルなので、渡せるのは文だけです。"),
    # 画像と違う形
    (f"E: 既製のモデル {DINO}\nx: 求める 3 x 224 x 224, 0..1",
     "a: mean(E(x)^2)", ("names", 1),
     "x の大きさを、1 x 3 x 224 x 224 のように、先頭に枚数を付けて書いてくださ"
     "い。"),
    (f"E: 既製のモデル {DINO}\ng = views[:, 0:1]", "a: mean(E(g)^2)",
     ("names", 1), "g の色の数は 1 です。灰色の画像なら、「cat(g, g, g, dim=1)"
                   "」のように"),
    (f"E: 既製のモデル {DINO}\nx: 求める 2 x 8", "a: mean(E(x)^2)",
     ("names", 1), "x の 1 件の形は違います。")
])
def test_faults_of_image_model(
    names: str, terms: str, place: tuple, words: str
) -> None:
    """
    画像のモデルの使い方の間違いは, 書き出す前に, 直す行と直し方を伝える
    """
    if "求める" not in names:
        names += "\nP: モデル image -> 1"
        terms += " + mean(P(image)^2)"
    faults = read_compose(names, terms, None, IMAGES).faults
    assert (faults[0].field, faults[0].line) == place
    assert words in faults[0].sentence

    # 1 つの間違いに, 言語モデルとしての直し方は重ねない
    assert not any("続きを書く言語モデルなので" in fault.sentence
                   for fault in faults[1:])
    assert not any("文 image" in fault.sentence for fault in faults)


def test_searched_picture_is_accepted() -> None:
    """
    モデルを学習せず, 特徴が近くなる画像を求める課題も書ける
    """
    reading = read_compose(
        f"E: 既製のモデル {DINO}\nx: 求める 1 x 3 x 224 x 224, 0..1\n"
        "h = E(views)", "a: mse(E(x)[:, 0], h[:, 0])", None, IMAGES
    )
    assert reading.faults == []


def test_model_shape_waits_for_features(tmp_path: Path) -> None:
    """
    公開のモデルの特徴の数は読むまで分からないので, 特徴を受け取るモデルには
    式を残し, 公開のモデルの後ろに並べる
    """
    problem = picture_problem(tmp_path, linked(DINO), count=6)
    rows = network_rows(problem, read_composed(problem))
    assert list(rows) == ["E", "P"]
    assert rows["E"] == {"spec": "models/E.yaml", "pretrained": DINO,
                         "reads": "image", "side": 224, "gives": "summary"}
    assert rows["P"]["inputs"] == {"h": {"formula": "h"}}
    assert rows["P"]["outputs"] == {"out": {"shape": [8]}}

    # 特徴と同じ形を出す, まねるモデル
    copied = picture_problem(
        tmp_path / "copied",
        f"Q: モデル image -> h と同じ\nh = E(image)\nE: 既製のモデル {DINO}",
        "まねる: mse(Q(image), h)", count=6
    )
    rows = network_rows(copied, read_composed(copied))
    assert list(rows) == ["E", "Q"] and rows["E"]["gives"] == "features"
    assert rows["Q"]["inputs"] == {"image": {"data": "image"}}
    assert rows["Q"]["outputs"] == {"out": {"kind": "series", "formula": "h"}}


def test_models_feeding_each_other_keep_order() -> None:
    """
    形を決め合うモデルは, どれも先に組み立てられないので, 書いた順のまま残す
    """
    rows = {"A": {}, "B": {}, "E": {"pretrained": DINO}, "C": {}}
    uses = {"A": {"B"}, "B": {"A"}, "C": {"E"}}
    assert list(feeding_first(rows, uses)) == ["E", "C", "A", "B"]
    assert feeding_first(rows, {"A": set()}) is rows


@pytest.mark.parametrize("option", ["", ", LoRA 8"])
def test_written_project(option: str, tmp_path: Path) -> None:
    """
    書き出したコードは読めて, 公開のモデルの利用条件を学習の前に調べる. LoRA を
    書いたときだけ, 公開のモデルも学習する長さと保存のしかたにする
    """
    problem = picture_problem(tmp_path, linked(DINO, option), count=6)
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert max(map(len, script.splitlines())) <= 79
    assert script.index("read_terms(cfg, [\"E\"])") < (
        script.index("start_experiment(cfg")
    )
    text = (project / "configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    config = yaml.safe_load(text)
    assert config["requires"][:3] == ["eda", "modelcontrol", "huggingface"]
    assert ("peft" in config["requires"]) is bool(option)
    assert config["data"]["batch_size"] == (16 if option else 64)
    assert ("checkpoint" in config["trainer"]) is bool(option)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "`public_models`" in readme

    # 言語モデルと既定が違うことが, 学習を始める前の手順で分かる
    steps = "".join(step["text"] for step in next_steps(problem))
    assert (
        "E は配られた重みのまま使い、学習では変えません (言語モデルと違い、何も"
        "書かなければ固定します)。変えるなら、行の終わりに「, LoRA 8」を足して"
        "ください。" in steps
    ) is not bool(option)
    assert ("足した小さな重み (LoRA) だけを学習します。" in steps) is (
        bool(option)
    )


def test_other_projects_have_no_image_parts(tmp_path: Path) -> None:
    """
    公開の画像のモデルを使わない課題の書き出すものは変わらない
    """
    problem = picture_problem(
        tmp_path, FORMULAS["halves"][0], FORMULAS["halves"][1], count=6
    )
    make_project(problem, tmp_path / "project")
    for name in ("train.py", "configs/default/train.yaml", "README.md"):
        text = (tmp_path / "project" / name).read_text(encoding="utf-8")
        for part in ("read_terms", "sample_value", "public_models",
                     "ImageFeatures", "AudioFeatures", "sound_rate", "公開"):
            assert part not in text


@pytest.mark.parametrize(("pictures", "names", "steps"), [
    ({"side": 256}, linked(DINO),
     [{"op": "resize", "width": 224, "height": 224}]),
    ({"mode": "L"}, linked(DINO), [{"op": "rgb"}]),
    ({}, linked(DINO), []),
    ({}, linked("google/vit-base-patch16-384"),
     [{"op": "resize", "width": 384, "height": 384}]),
    # 切り出してから渡す画像は, 元の大きさを変えると切り出す場所がずれる
    ({"side": 448}, linked(DINO).replace("E(image)", "E(image[:, :, 0:224])"),
     [])
])
def test_recipe_fits_pictures_to_model(
    pictures: dict, names: str, steps: list, tmp_path: Path
) -> None:
    """
    画像の大きさと色の数は, レシピの下書きがモデルに合わせ, 理由を伝える
    """
    problem = picture_problem(tmp_path, names, count=6, **pictures)
    start = recipe_from(problem)
    assert start["recipe"]["item_steps"] == steps
    assert start["recipe"]["materials"][0]["name"] == "views"
    note = next(note for note in start["notes"] if "公開の画像のモデル" in note)
    assert "「既製のモデルの画像の前処理」は足さないでください。" in note
    side = image_side(names.split("既製のモデル ")[1].split(",")[0])
    assert f"views は、3 x {side} x {side} の形で" in note
    assert ("画像のリサイズ" in note) is ("E(image)" in names)


@pytest.mark.parametrize(("before", "after", "gives"), [
    ({"reads": "image", "side": 224, "gives": "summary"},
     {"reads": "image", "side": 224, "gives": "features"}, "features"),
    ({}, {"reads": "image", "side": 224, "gives": "summary"}, "summary"),
    ({"reads": "image", "side": 224, "gives": "summary"}, {}, "logits")
])
def test_turned_model_is_written_again(
    before: dict, after: dict, gives: str, tmp_path: Path
) -> None:
    """
    モデルの種類か出すものを替えて書き出し直すと, 前の定義を書き直す. 替えてい
    なければ, 手で足した所を残す
    """
    control = pytest.importorskip("ml_modelcontrol")
    from ml_quest.compose_language_skeleton import ready_spec

    spec = tmp_path / "E.yaml"
    row = {"pretrained": "one/model", **before}
    control.dump_spec(ready_spec(row, tmp_path), spec)
    assert not rename_ready(spec, row, tmp_path)
    if before:
        text = "# 自分で書いた定義\n" + spec.read_text(encoding="utf-8")
        spec.write_text(text, encoding="utf-8")
        renamed = {**row, "pretrained": "two/model"}
        assert rename_ready(spec, renamed, tmp_path)
        assert spec.read_text(encoding="utf-8") == text.replace(
            "one/model", "\"two/model\""
        )
    assert rename_ready(spec, {"pretrained": "one/model", **after}, tmp_path)
    assert list(yaml.safe_load(spec.read_text("utf-8"))["outputs"]) == [gives]


@pytest.fixture(scope="module")
def eyes(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    公開のモデルの代わりの, 小さな画像のモデルを 1 回だけ作る関数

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
    path = save_eyes(tmp_path_factory.mktemp("eyes"))

    return path


def train(
    problem: dict, project: Path, *changes: str,
    recipe: Optional[dict] = None
) -> tuple[int, str]:
    """
    書き出したプロジェクトを, 書き換えずに学習する関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        書き出す場所
    changes: str
        config の差分
    recipe: Optional[dict] = None
        レシピの下書きから変える項目

    Returns
    ----------
    done: tuple[int, str]
        終わり方と, 端末に出た文
    """
    make_project(problem, project)
    export_dataset(problem, project, recipe)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu", *changes],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    done = (ended.returncode, ended.stdout + ended.stderr)

    return done


@pytest.mark.parametrize(("option", "epochs"), [("", 100), (", LoRA 4", 30)])
def test_train_links_pictures(
    option: str, epochs: int, eyes: Path, tmp_path: Path
) -> None:
    """
    形が同じで色の違う 2 枚の画像を結び付ける学習が, 問いの答えだけで終わりまで
    通り, 特徴の数を書かなくても, 受け取るモデルがその数になる. 固定したモデルも,
    LoRA で調整したモデルも, 新しい画像の特徴を推論の段階で計算できる
    """
    inference = pytest.importorskip("ml_inference")
    near = ("組を当てた割合 (大きいほど良い): mean(sum(za * zb, dim=1) >= "
            "max(za @ transpose(zb), dim=1) - 0.00001)")
    problem = picture_problem(tmp_path, linked(str(eyes), option),
                              measures=near, side=256)
    problem = answer(problem, f"{PART}.compose.uses", "画像の特徴: za")
    project = tmp_path / "project"
    code, shown = train(problem, project, f"trainer.epochs={epochs}",
                        "optimizer.params.lr=0.01")
    assert code == 0, shown[-3000:]
    run = next((project / "outputs/compose").glob("*/*"))

    # 特徴の数で決まった, 受け取るものの形
    spec = yaml.safe_load((run / "models/P.yaml").read_text("utf-8"))
    assert spec["inputs"]["h"]["shape"][1:] == [WIDTH]
    history = (run / "history.csv").read_text("utf-8").splitlines()
    losses = [float(line.split(",")[1]) for line in history[1:]]
    assert losses[-1] < losses[0] * 0.5

    # 固定したモデルは学習で変えず, 配られた重みは保存に入れない
    torch = pytest.importorskip("torch")
    files = [run / name for name in ("trained_weights.pt", "final_model.pt")]
    saved = torch.load(next(file for file in files if file.is_file()),
                       weights_only=True)
    names = [name for name in saved.get("model", saved)
             if "E" in name.split(".") and name.endswith("weight")]
    assert bool(names) is bool(option)
    assert all("lora" in name for name in names)

    # 使った公開のモデルの利用条件
    rows = json.loads(
        (run / "evaluations/public_models.json").read_text("utf-8")
    )["rows"]
    assert [row["名前"] for row in rows] == ["E"]
    assert rows[0]["モデル"] == str(eyes.resolve())
    assert f"公開のモデル E ({eyes.resolve()}): " in shown

    # 画像だけのフォルダを渡して計算した特徴 (長さが 1 の 8 つの値)
    assert "「画像の特徴」: 推論の段階で使えます。" in shown
    row, = inference.read_formula_bundles(run / "inference")
    pictures = write_pictures(tmp_path / "new", 4, side=256, paired=False)
    frame = inference.predict(row["bundle"], pictures / "images")
    codes = frame.filter(like="画像の特徴").to_numpy(dtype=float)
    assert codes.shape == (4, 8)
    assert (codes**2).sum(axis=1) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize(("recipe", "words"), [
    ({"item_steps": [{"op": "normalize"}]}, "0 から 1"),
    ({"item_steps": [{"op": "resize", "width": 225, "height": 225}]}, "225")
])
def test_train_stops_on_other_pictures(
    recipe: dict, words: str, eyes: Path, tmp_path: Path
) -> None:
    """
    値の範囲か大きさの違う画像を書き出すと, 間違った特徴で学習せずに, 始める前
    に止まる
    """
    problem = picture_problem(tmp_path, linked(str(eyes)))
    project = tmp_path / "project"
    code, shown = train(problem, project, recipe=recipe)
    assert code != 0 and words in shown.split("計算できません。")[-1]
    assert "Traceback" not in shown
    assert not (project / "outputs/compose").exists()


@pytest.mark.parametrize(("reason", "stops"), [
    ("not_written", True), ("gated", True), ("not_read", False),
    ("noncommercial", False), ("", False)
])
def test_train_stops_on_unknown_terms(
    reason: str, stops: bool, eyes: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """
    利用条件が書かれていないモデルと申請の要るモデルは, 学習の前に止める. 商用で
    使えないモデルと, 通信できずに調べられないときは, 注意を残して続ける
    """
    omegaconf = pytest.importorskip("omegaconf")
    problem = picture_problem(tmp_path, linked(DINO), count=6)
    make_project(problem, tmp_path / "project")
    script = load_script(tmp_path / "project", f"terms_{reason or 'known'}")
    info = {"model": DINO, "unknown_reason": reason or None,
            "message": "条件の文。", "alert": bool(reason),
            "license": None if stops else "apache-2.0",
            "pinned_revision": None, "revision": "main"}
    monkeypatch.setattr(script, "pretrained_info", lambda *_: info)
    config = omegaconf.OmegaConf.load(
        tmp_path / "project/configs/default/train.yaml"
    )
    if stops:
        with pytest.raises(SystemExit):
            script.read_terms(config, ["E"])
        shown = capsys.readouterr().out
        assert f"モデル E「{DINO}」は使えません。" in shown
        assert "「式で使うものは何ですか」の E の行" in shown
        return
    assert script.read_terms(config, ["E"]) == [{
        "名前": "E", "モデル": DINO, "バージョン": "main",
        "ライセンス": "apache-2.0",
        "注意": "条件の文。" if reason else "商用で使えます。"
    }]
    assert get_value(problem, f"{PART}.role") == "compose"
