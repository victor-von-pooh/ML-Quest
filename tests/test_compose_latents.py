"""
公開の VAE の潜在表現の中で学ぶ課題の, 行の読み取り, 直す所の伝え方, 書き出すフ
ァイル, レシピの下書きを確認し, 画像を作る学習の終わりまで通すテスト. 本物の重み
は読まず, 重みが乱数の小さな VAE を使う
"""

from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from composed import PART, composed
from looking import save_vae, write_pictures
from ml_quest import answer, make_project, next_steps, recipe_from
from ml_quest.compose import read_compose
from ml_quest.compose_public import latent_size
from ml_quest.compose_skeleton import compose_libraries
from test_compose_images import TRAINING, train

# 小さい公開の VAE と, 画像, 画像と組にした配列, 列のデータ
TAESD = "madebyollin/taesd"
IMAGES = {"image": [3, 64, 64], "views": [3, 224, 224], "age": [1]}

# 潜在表現の中で, 雑音から画像までの流れ (flow matching) を学ぶ
FLOW = "流れ: mean((V(x, t) - (e - z))^2)"
MADE = "作った画像: Dec(r[-1])\n戻した画像: Dec(z)"


def flowing(place: str = TAESD, steps: int = 4) -> str:
    """
    潜在表現の中で画像の生成を学ぶ課題の, 使うものを書く関数

    Parameters
    ----------
    place: str = TAESD
        VAE の名前か, 重みのフォルダ
    steps: int = 4
        画像を作るときに進める回数

    Returns
    ----------
    names: str
        「式で使うもの」に書く行
    """
    names = "\n".join([
        f"Enc: 既製のモデル {place}, encoder",
        f"Dec: 既製のモデル {place}, decoder",
        "V: モデル x, t -> z と同じ", "z = Enc(image)", "e = noise(z)",
        "t = uniform_noise(z[:, :1, 0, 0])", "w = reshape(t, -1, 1, 1, 1)",
        "x = (1 - w) * z + w * e",
        f"r: {steps} 回, 始め noise(z), 次 r - V(r, 1 - step / {steps}) / "
        f"{steps}"
    ])

    return names


def latent_problem(
    root: Path, names: str, terms: str = FLOW, uses: Optional[str] = MADE,
    **pictures: Any
) -> dict:
    """
    画像だけを入れて, 4 つの欄に答えた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        画像を書く場所
    names: str
        式で使うもの
    terms: str = FLOW
        小さくするもの
    uses: Optional[str] = MADE
        学習の後に使う値
    pictures: Any
        write_pictures に渡すもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    source = write_pictures(root, paired=False, **pictures) / "images"
    problem = composed("squeeze", source, root / "copies")
    for part, text in (("names", names), ("terms", terms),
                       ("measures", None), ("uses", uses)):
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


def test_vae_has_two_sides() -> None:
    """
    VAE の行は, 画像を潜在表現に移す側と画像に戻す側に分かれ, どちらも固定す
    る. 戻す側は, 学習の後に使う値だけに書いてもよい
    """
    reading = read_compose(flowing(), FLOW, None, IMAGES, uses=MADE)
    assert reading.faults == []
    assert [reading.networks[name]["reads"] for name in ("Enc", "Dec")] == [
        "image", "latent"
    ]
    assert all(reading.models[name] == {"frozen": True}
               for name in ("Enc", "Dec"))


@pytest.mark.parametrize(("line", "terms", "place", "words"), [
    (f"E: 既製のモデル {TAESD}", "a: mean(E(image)^2)", ("names", 1),
     "画像を潜在表現に移すなら「, encoder」、潜在表現を画像に戻すなら「, decode"
     "r」を"),
    (f"E: 既製のモデル {TAESD}, encoder, LoRA 8", "a: mean(E(image)^2)",
     ("names", 1), "LoRA を足せません。"),
    (f"E: 既製のモデル {TAESD}, encoder, 全体", "a: mean(E(image)^2)",
     ("names", 1), "「全体」を消してください。"),
    ("E: 既製のモデル facebook/dinov2-small, encoder", "a: mean(E(image)^2)",
     ("names", 1), "facebook/dinov2-small は VAE ではないので"),
    # 文から画像を作るモデルの全体
    ("E: 既製のモデル stabilityai/stable-diffusion-2-1, encoder",
     "a: mean(E(image)^2)", ("names", 1),
     f"「Enc: 既製のモデル {TAESD}, encoder」のように VAE を"),
    # 画像を, 潜在表現から戻す側に渡している
    (f"E: 既製のモデル {TAESD}, decoder", "a: mean(E(image)^2)",
     ("terms", 1), "E は潜在表現を画像に戻すモデルなので、image は渡せません"),
    (f"E: 既製のモデル {TAESD}, decoder\nx: 求める 4 x 8",
     "a: mean(E(x)^2)", ("names", 1), "潜在表現 (チャンネル x 高さ x 幅) を"),
    (f"E: 既製のモデル {TAESD}, encoder", "a: mean(E(age)^2)", ("terms", 1),
     "E は画像のモデルなので、age は渡せません。")
])
def test_faults_of_vae(
    line: str, terms: str, place: tuple, words: str
) -> None:
    """
    VAE の使い方の間違いは, 書き出す前に, 直す行と直し方を伝える
    """
    if "求める" not in line:
        line += "\nP: モデル image -> 1"
        terms += " + mean(P(image)^2)"
    faults = read_compose(line, terms, None, IMAGES).faults
    assert (faults[0].field, faults[0].line) == place
    assert words in faults[0].sentence
    assert not any("続きを書く言語モデルなので" in fault.sentence
                   for fault in faults)


def test_searched_latent_is_accepted() -> None:
    """
    モデルを学習せず, 画像に戻した値が近くなる潜在表現を求める課題も書ける
    """
    reading = read_compose(
        f"D: 既製のモデル {TAESD}, decoder\np: 求める 1 x 4 x 28 x 28",
        "a: mean((D(p) - views)^2)", None, IMAGES
    )
    assert reading.faults == []


def test_unused_side_is_told() -> None:
    """
    どの欄にも出てこない側があれば, 今までどおり伝える
    """
    faults = read_compose(flowing(), FLOW, None, IMAGES).faults
    assert [fault.line for fault in faults] == [2]
    assert "Dec を使う式がありません。" in faults[0].sentence


def test_written_project(tmp_path: Path) -> None:
    """
    書き出す config は, 2 つの側の定義を分け, 学習の前に diffusers があるかを
    確かめる
    """
    problem = latent_problem(tmp_path, flowing(), count=6, side=64)
    assert "diffusers" in compose_libraries(problem)
    assert "huggingface" not in compose_libraries(problem)
    make_project(problem, tmp_path / "project")
    config = yaml.safe_load(
        (tmp_path / "project/configs/default/train.yaml").read_text("utf-8")
    )
    rows = config["networks"]
    assert (rows["Enc"]["reads"], rows["Enc"]["gives"]) == ("image", "latent")
    assert (rows["Dec"]["reads"], rows["Dec"]["gives"]) == ("latent", "image")
    assert rows["V"]["outputs"]["out"] == {"formula": "z"}
    text = "".join(step["text"] for step in next_steps(problem))
    assert "Enc、Dec は配られた重みのまま使い、学習では変えません。" in text
    assert "LoRA 8」を足してください" not in text


@pytest.mark.parametrize(("shape", "size"), [
    ([3, 64, 96], [64, 96]), ([3, 225, 230], [224, 232]),
    ([3, 3, 3], [8, 8]), (None, [256, 256]), ([3, 1024, 1024], [256, 256]),
    ([3, 3000, 4000], [224, 296]), ([3, 1600, 400], [512, 128])
])
def test_size_for_vae(shape: Optional[list], size: list) -> None:
    """
    画像の大きさは, 今の大きさに一番近い 8 の倍数にする. 手元の PC で学べない大
    きさは, 縦横の比を保って縮め, そろっていない大きさは, 決まった大きさにする
    """
    assert latent_size(shape) == size


@pytest.mark.parametrize(("pictures", "names", "steps"), [
    ({"side": 64}, flowing(), []),
    ({"side": 100}, flowing(), [{"op": "resize", "width": 96, "height": 96}]),
    ({"side": 64, "mode": "L"}, flowing(), [{"op": "rgb"}]),
    # 大きさの決まったモデルにも渡すなら, そちらに合わせる
    ({"side": 64}, flowing() + "\nE: 既製のモデル facebook/dinov2-small\n"
     "f = E(image)", [{"op": "resize", "width": 224, "height": 224}])
])
def test_recipe_fits_pictures_to_vae(
    pictures: dict, names: str, steps: list, tmp_path: Path
) -> None:
    """
    画像の大きさと色の数は, レシピの下書きが VAE に合わせ, 理由を伝える
    """
    terms = FLOW + (" + mean(f)" if "f = " in names else "")
    start = recipe_from(latent_problem(tmp_path, names, terms, count=6,
                                       **pictures))
    assert start["recipe"]["item_steps"] == steps
    assert any("公開の画像のモデル Enc" in note for note in start["notes"])


@pytest.fixture(scope="module")
def vae(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    公開のモデルの代わりの, 小さな VAE を 1 回だけ作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    for module in (*TRAINING, "diffusers", "ml_modelcontrol.latents"):
        pytest.importorskip(module)
    path = save_vae(tmp_path_factory.mktemp("vae"))

    return path


def test_train_makes_pictures(vae: Path, tmp_path: Path) -> None:
    """
    潜在表現の中で画像の生成を学ぶ課題が, 問いの答えだけで終わりまで通り, 作っ
    た画像が画像のファイルとして残る
    """
    problem = latent_problem(tmp_path, flowing(str(vae)), side=64)
    project = tmp_path / "project"
    code, shown = train(problem, project, "trainer.epochs=60")
    assert code == 0, shown[-3000:]
    run = next((project / "outputs/compose").glob("*/*"))

    # 潜在表現の形で決まった, 学習するモデルの形
    spec = yaml.safe_load((run / "models/V.yaml").read_text("utf-8"))
    assert spec["inputs"]["x"]["shape"][1:] == [4, 8, 8]
    history = (run / "history.csv").read_text("utf-8").splitlines()
    losses = [float(line.split(",")[1]) for line in history[1:]]
    assert losses[-1] < losses[0] * 0.9
    assert list((run / "samples").rglob("*.png"))


def test_train_stops_on_other_pictures(vae: Path, tmp_path: Path) -> None:
    """
    8 の倍数でない大きさの画像を書き出すと, 始める前に止まる
    """
    problem = latent_problem(tmp_path, flowing(str(vae)), side=64)
    code, shown = train(
        problem, tmp_path / "project",
        recipe={"item_steps": [{"op": "resize", "width": 60, "height": 60}]}
    )
    assert code != 0 and "8 の倍数の画像を" in shown
    assert "Traceback" not in shown
