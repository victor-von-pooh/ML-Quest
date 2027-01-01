"""
公開の画像, 音, 文のモデルの行に「, 層 6」と書いて, 途中の層の特徴を使う課題の, 行の
読み取り, 書き出し直したときの定義, 学習を確認するテスト
"""

from pathlib import Path
import subprocess
import sys
from typing import Optional

import pytest
import yaml

from looking import PULL, SIDE, WIDTH, linked, save_eyes
from ml_quest import answer, make_project, next_steps
from ml_quest.compose import read_compose
from ml_quest.compose_language_skeleton import ready_spec, rename_ready
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import network_rows
from ml_quest.questions import PART
from shared import TUNING
from test_compose_images import DINO, IMAGES, picture_problem, train


@pytest.mark.parametrize(("option", "layer"), [
    ("", None), (", 層 6", 6), (", 層6", 6), (", 6 層目", 6), (", layer 0", 0),
    (", 層 6, LoRA 4", 6)
])
def test_layer_is_read(option: str, layer: Optional[int]) -> None:
    """
    層の番号は, 「全体」や LoRA と一緒に書ける. 書かなければ config にも残らない
    """
    reading = read_compose(linked(DINO, option), PULL, None, IMAGES)
    assert reading.faults == []
    assert reading.networks["E"].get("layer") == layer
    assert reading.networks["E"]["whole"] is True


@pytest.mark.parametrize(("line", "words"), [
    ("E: 学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, 層 6",
     "続きを最後の層の値から決めるので、「, 層 6」を消してください。"),
    ("E: 学習済みのモデル madebyollin/taesd, encoder, 層 6",
     "は VAE なので、「, 層 6」を消してください。"),
    (f"E: 学習済みのモデル {DINO} 層 6", "「層 6」の前に「, 」がないので"),
    (f"E: 学習済みのモデル {DINO}, 層 -1",
     "「層 -1」を読めません。層の番号には、0 以上の整数を書いてください。"),
    (f"E: 学習済みのモデル {DINO}, 層 6.5", "「層 6.5」を読めません。"),
    (f"E: 学習済みのモデル {DINO}, 6 番", "層 6 (画像、音、文のモデルで、")
])
def test_layer_faults(line: str, words: str) -> None:
    """
    途中の層を選べないモデルと, 読めない書き方では, 直し方を伝える
    """
    reading = read_compose(line, "a: mean(E(image)^2)", None, IMAGES)
    assert words in reading.faults[0].sentence


@pytest.mark.parametrize("reads", ["image", "audio", "text"])
@pytest.mark.parametrize("flow", [True, False])
def test_definition_follows_the_layer(
    reads: str, flow: bool, tmp_path: Path
) -> None:
    """
    番号を足す, 替える, 消すのどれでも, 書き出し直した定義の番号が新しくなる. 手
    で書いたコメントは残る
    """
    row = {"pretrained": "one/model", "reads": reads, "gives": "summary",
           "side": 224}
    file = tmp_path / "E.yaml"
    file.write_text("# 自分で書いた説明\n" + yaml.safe_dump(
        ready_spec(row, tmp_path), sort_keys=False, allow_unicode=True,
        default_flow_style=flow
    ).replace("one/model\n", "one/model  # 選んだ理由\n"), encoding="utf-8")
    comments = file.read_text("utf-8").count("#")
    assert not rename_ready(file, row, tmp_path)
    for layer in (6, 3, 0, None):
        fresh = {**row, **({} if layer is None else {"layer": layer})}
        assert rename_ready(file, fresh, tmp_path)
        text = file.read_text("utf-8")
        params = yaml.safe_load(text)["nodes"]["body"]["params"]
        assert (params["model_name"], params["layer"]) == ("one/model", layer)
        assert text.count("#") == comments
        assert not rename_ready(file, fresh, tmp_path)


def run_again(project: Path) -> str:
    """
    学習を始められないプロジェクトをもう一度動かし, 端末に出た文を返す関数

    Parameters
    ----------
    project: Path
        書き出してあるプロジェクト

    Returns
    ----------
    shown: str
        端末に出た文
    """
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    shown = done.stdout + done.stderr
    assert done.returncode == 1 and "Traceback" not in shown, shown[-3000:]

    return shown


def test_no_layer_keeps_the_last(tmp_path: Path) -> None:
    """
    番号を書かないモデルの値と重みの名前は, 番号を書けるようになる前と同じ. 最後の
    番号でも同じ値になり, 途中の番号では違う値になる
    """
    for module in TUNING:
        pytest.importorskip(module)
    torch = pytest.importorskip("torch")
    build_model = pytest.importorskip("ml_modelcontrol").build_model
    transformers = pytest.importorskip("transformers")
    eyes = save_eyes(tmp_path / "eyes", 2)
    row = {"pretrained": str(eyes), "reads": "image", "gives": "summary",
           "side": SIDE}
    spec = ready_spec(row, tmp_path)
    assert spec["nodes"]["body"]["params"] == {"model_name": str(eyes)}
    image = torch.rand(2, 3, SIDE, SIDE)
    values, names = {}, {}
    for layer in (None, 1, 2):
        network = build_model(ready_spec(
            {**row, **({} if layer is None else {"layer": layer})}, tmp_path
        )).eval()
        names[layer] = list(network.state_dict())
        with torch.no_grad():
            values[layer] = network(image)

    # 配布元のモデルを直接呼んだ値. 平均と標準偏差は save_eyes の数と同じ
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    deviation = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    source = transformers.AutoModel.from_pretrained(eyes).eval()
    with torch.no_grad():
        last = source((image - mean) / deviation).pooler_output
    assert torch.allclose(values[None], last, atol=1e-5)
    assert torch.equal(values[None], values[2])
    assert not torch.allclose(values[None], values[1], atol=0.1)
    kept = [name for name in names[None] if ".model." in name]
    assert kept == [
        f"nodes.body.body.model.{name}" for name in source.state_dict()
    ]
    assert names[None] == names[1] == names[2]


def test_train_uses_the_layer(tmp_path: Path) -> None:
    """
    選んだ層の特徴で, 学習が終わりまで通る. 無い番号と, 定義を手で直して設定と違
    う番号になったときは, 学習を始める前に止まる. 無い番号では, 特徴を受け取るモデ
    ルがあってもなくても, 書ける範囲と直す行を伝える
    """
    for module in TUNING:
        pytest.importorskip(module)
    eyes = str(save_eyes(tmp_path / "eyes", 2))
    problem = picture_problem(tmp_path, linked(eyes, ", 層 1"), count=8)
    assert network_rows(problem, read_composed(problem))["E"]["layer"] == 1
    assert "E が出すのは、1 番目の層の特徴です。" in "".join(
        item["text"] for item in next_steps(problem)
    )
    project = tmp_path / "project"
    code, shown = train(problem, project, "trainer.epochs=2")
    assert code == 0, shown[-3000:]
    run = next((project / "outputs/compose").glob("*/*"))
    spec = yaml.safe_load((run / "models/E.yaml").read_text("utf-8"))
    assert spec["nodes"]["body"]["params"]["layer"] == 1

    file = project / "models/E.yaml"
    file.write_text(file.read_text("utf-8").replace("layer: 1", "layer: 2"),
                    encoding="utf-8")
    assert ("問題の設定では 1 番の層 (config の networks)、定義では 2 番の層 "
            "(E.yaml の layer)") in run_again(project)

    names = linked(eyes, ", 層 9")
    found = names.replace("P: モデル h -> 8", f"W: 求める {WIDTH} x 8")
    for text in (names, found.replace("P(h)", "(h @ W)").replace(
        "P(g)", "(g @ W)"
    )):
        problem = answer(problem, f"{PART}.compose.names", text)
        make_project(problem, project, overwrite=True)
        shown = run_again(project)
        assert "書いた番号の層を使えません。\n- このモデルの layer" in shown
        assert "に書けるのは 0 から 2 までです (今は 9 です)" in shown
        assert "」の E の行の「, 層 9」を直して" in shown
