from pathlib import Path
import sys
from typing import Any

import pytest
import yaml

from ml_quest import (
    active_value, attach_data, column_model_example, example_problem,
    make_project, recipe_from, recipe_model_example, record_project
)

# 図形の画像の置き方と学習の呼び方は, 他の学習済みの重みのテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import (  # noqa: E402
    BASED, PART, regression_problem, run_train, write_sizes
)
from test_content_skeleton import TRAINING  # noqa: E402
from test_examples_train import SHAPES, write_shapes  # noqa: E402

# 手元に保存する小さな画像のモデルの, 画像の大きさと特徴の幅
IMAGE = 32
HIDDEN = 16

# 画像の前処理器をかけたレシピと, かけていないレシピ
PROCESSED = {"item_steps": [
    {"op": "rgb"},
    {"op": "pretrained_image_processor", "model": "some/model",
     "state": {"model": "some/model", "revision": "main"}},
]}
PLAIN = {"item_steps": [{"op": "resize", "height": 224, "width": 224}]}


def save_tiny_vision(root: Path, transformers: Any, kind: str) -> Path:
    """
    小さな画像のモデルを, 画像の前処理器とともに手元に保存する関数

    Parameters
    ----------
    root: Path
        保存する場所の親
    transformers: Any
        transformers のモジュール
    kind: str
        vit (系列を出す) か resnet (高さと幅のある特徴を出す)

    Returns
    ----------
    path: Path
        保存したディレクトリ
    """
    path = root / f"tiny-{kind}"
    if kind == "vit":
        config = transformers.ViTConfig(
            hidden_size=HIDDEN, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=32, image_size=IMAGE, patch_size=8
        )
    else:
        config = transformers.ResNetConfig(
            embedding_size=8, hidden_sizes=[8, HIDDEN], depths=[1, 1],
            layer_type="basic"
        )
    transformers.AutoModel.from_config(config).save_pretrained(path)
    transformers.ViTImageProcessor(
        size={"height": IMAGE, "width": IMAGE}
    ).save_pretrained(path)

    return path


@pytest.mark.parametrize("method", BASED)
def test_processed_image_example(method: str) -> None:
    """
    学習済みのモデルの画像の前処理をかけたレシピでは, 前処理と同じモデルの本体を
    読む例に替え, かけていなければ torchvision の例のままにすることを
    確かめる関数

    Parameters
    ----------
    method: str
        作り方

    Returns
    ----------
    None
    """
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = method
    for asked, plain, processed in (
        (problem, "pretrained_image_classifier", "hf_image_classifier"),
        (regression_problem(method), "pretrained_image_regressor",
         "hf_image_regressor"),
    ):
        example = column_model_example(asked, "image")
        assert example == plain
        assert recipe_model_example(example, PROCESSED) == processed
        for recipe in (PLAIN, {}, None):
            assert recipe_model_example(example, recipe) == plain
            # 替えた例を渡しても, レシピに合う例を返す
            assert recipe_model_example(processed, recipe) == plain
        assert recipe_model_example(processed, PROCESSED) == processed


def test_processed_image_other_examples() -> None:
    """
    一から学習の画像の例と, 画像の前処理を元から使う説明文の例は, 画像の
    前処理をかけたレシピでも替えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 一から学ぶなら, 前処理と合わせる学習済みの重みが無い
    problem = example_problem(SHAPES)
    assert active_value(problem, f"{PART}.method") == "scratch"
    example = column_model_example(problem, "image")
    assert recipe_model_example(example, PROCESSED) == "cnn_classifier"
    for name in ("pretrained_image_to_text", "bert_classifier"):
        assert recipe_model_example(name, PROCESSED) == name


def test_processed_image_readme(tmp_path: Path) -> None:
    """
    学習済みの重みを元に学ぶ README が, 画像の前処理をかけたときの例を案内する
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = "head"
    make_project(problem, tmp_path)
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert ("画像に学習済みのモデルの前処理器 (`pretrained_image_processor`) を"
            "かけたときは, ") in readme
    assert "`hf_image_classifier` (分類)" in readme
    assert "`hf_image_regressor` (回帰)" in readme


@pytest.mark.parametrize("task, kind, method", [
    ("classification", "vit", "head"),
    ("classification", "vit", "partial"),
    ("classification", "vit", "finetune"),
    ("regression", "resnet", "head"),
])
def test_processed_image_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str, kind: str,
    method: str
) -> None:
    """
    画像の前処理器をかけて書き出したデータセットと, レシピから勧める例で,
    推論パッケージまで通り, 前処理と違うモデルの重みにすると学習の前に
    止まることを確かめる関数 (PyTorch, transformers, 段階のライブラリが
    無ければ飛ばす. ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    task: str
        タスク
    kind: str
        手元に保存するモデルの種類 (save_tiny_vision の kind)
    method: str
        作り方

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
    saved = save_tiny_vision(tmp_path, transformers, kind)

    # 問題の設定の段階
    if task == "classification":
        problem = example_problem(SHAPES)
        problem["ml"]["parts"][0]["method"] = method
        source = write_shapes(tmp_path)
    else:
        problem = regression_problem(method)
        source = write_sizes(tmp_path)
    problem = attach_data(problem, str(source),
                          copy_to=str(tmp_path / "copies"))
    project = tmp_path / "project"
    make_project(problem, project)

    # データの分析の段階: 保存したモデルの画像の前処理をかける (回帰の
    # フォルダの名前は文字なので, 数に変える)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["item_steps"] = [{"op": "pretrained_image_processor",
                             "model": str(saved)}]
    if task == "regression":
        recipe["steps"].insert(
            0, {"op": "cast", "columns": ["label"], "to": "float"}
        )
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    inputs = eda.model_inputs(place)
    assert [item["name"] for item in inputs["inputs"]] == ["pixel_values"]
    assert inputs["inputs"][0]["image_processor"]["model"] == str(saved)

    # モデルの作成・選定の段階: 当てはめたレシピで選んだ例を, 前処理の
    # モデルとデータセットの形に合わせる
    fitted = yaml.safe_load((place / "recipe.yaml")
                            .read_text(encoding="utf-8"))
    example = recipe_model_example(column_model_example(problem, "image"),
                                   fitted)
    assert example == ("hf_image_classifier" if task == "classification"
                       else "hf_image_regressor")
    spec = modelcontrol.load_example(example)
    nodes = spec["nodes"]
    assert list(spec["inputs"]) == ["pixel_values"]
    nodes["backbone"]["params"]["model_name"] = str(saved)
    spec["inputs"]["pixel_values"]["shape"] = [2, 3, IMAGE, IMAGE]
    nodes["norm"]["params"]["num_features"] = HIDDEN
    nodes["head"]["params"].update(in_features=HIDDEN,
                                   out_features=inputs["outputs"])
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 1 エポックで推論パッケージまで
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    assert (runs[0].parent / "inference/inference.yaml").is_file()
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert "学習済みの重みを読むノード: backbone" in log

    # 作り方ごとに学ぶ範囲. 頭だけは本体の全てを, 一部は最初の層 (0) を
    # 読んだまま残す
    final = torch.load(runs[0], weights_only=True)
    backbone = transformers.AutoModel.from_pretrained(saved)
    changed = {
        key for key, value in backbone.named_parameters()
        if not torch.equal(final[f"nodes.backbone.model.{key}"], value)
    }
    assert bool(changed) == (method != "head")
    if method != "head":
        assert any(".1." in key for key in changed)
        assert any(".0." in key for key in changed) == (method == "finetune")

    # 前処理と違うモデルの重みにすると, 出力先を作る前に止まる
    nodes["backbone"]["params"]["model_name"] = str(tmp_path)
    modelcontrol.dump_spec(spec, folder / "model.yaml")
    stopped = run_train(project, "trainer.epochs=1")
    assert stopped.returncode == 1
    assert "pretrained_image_processor のモデル" in stopped.stdout
    assert "画像をモデルの入力の形にする手順と学習済みの重みをそろえる" in (
        stopped.stdout
    )
    assert len(list((project / "outputs").glob("*/*/*/train.log"))) == 1
