from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from ml_quest import (
    answer, attach_data, column_model_example, example_problem, make_project,
    project_error, recipe_from, record_project
)

# 図形の画像の置き方と学習の呼び方は, 見本の学習のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_content_skeleton import TRAINING, model_spec  # noqa: E402
from test_examples_train import SHAPES, write_shapes  # noqa: E402

# 学習済みの重みを元に学ぶ作り方
BASED = ("head", "partial", "finetune")

# 役割の場所
PART = "ml.parts.0"


@pytest.mark.parametrize("method", BASED)
def test_based_column_files(tmp_path: Path, method: str) -> None:
    """
    列の予測で学習済みの重みを元に学ぶ作り方を選ぶと, 作り方に合わせた
    学習のスクリプト, config, README を書き出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        作り方

    Returns
    ----------
    None
    """
    # 一から学習の見本の作り方だけを変える
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = method
    assert project_error(problem) is None
    make_project(problem, tmp_path)
    script = (tmp_path / "train.py").read_text(encoding="utf-8")
    config = yaml.safe_load((tmp_path / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert f'METHOD = "{method}"' in script
    assert "set_trainable(model, based" in script
    assert "学習済みの重みを読むノード" in readme
    assert all(len(line) <= 79 for line in script.splitlines())
    lr = config["optimizer"]["params"]["lr"]
    assert lr == (0.001 if method == "head" else 0.0001)
    assert ("trainable" in config["model"]) == (method == "partial")
    assert config["data"]["batch_size"] == 16


def test_scratch_column_has_no_based_lines(tmp_path: Path) -> None:
    """
    一から学習の列の予測のテンプレートには, 作り方の行を足さないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    make_project(example_problem(SHAPES), tmp_path)
    script = (tmp_path / "train.py").read_text(encoding="utf-8")
    config = yaml.safe_load((tmp_path / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert "set_trainable" not in script
    assert "from ml_modelcontrol import build_model, validate" in script
    assert config["data"]["batch_size"] == 64


@pytest.mark.parametrize("method", BASED)
def test_based_other_types_stop(method: str) -> None:
    """
    列の予測でない型で学習済みの重みを元に学ぶ作り方を選ぶと, 書き出す前に
    理由を出して止めることを確かめる関数

    Parameters
    ----------
    method: str
        作り方

    Returns
    ----------
    None
    """
    # クーポンを配る相手 (効果の見積もり) の見本
    problem = example_problem("クーポンを配る相手 (効果の見積もり)")
    problem["ml"]["parts"][0]["method"] = method
    message = project_error(problem)
    assert message is not None
    assert message.startswith("作り方が「")
    assert "予測するで正解の種類が表の列の場合だけです。" in message


def shapes_project(tmp_path: Path, method: str) -> tuple[Path, dict]:
    """
    図形の見本の作り方を変えて書き出し, データセットを置く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        作り方

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    spec: dict
        データセットの形とクラスの数に合わせた, 重みを読まない定義
    """
    eda = pytest.importorskip("ml_eda")
    source = write_shapes(tmp_path)
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = method
    problem = attach_data(problem, str(source),
                          copy_to=str(tmp_path / "copies"))
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)
    spec = model_spec("image", eda.model_inputs(place), 0)

    return project, spec


def run_train(project: Path, *extra: str) -> subprocess.CompletedProcess:
    """
    書き出した学習のスクリプトを, 別のプロセスで短く動かす関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    *extra: str
        config の差分

    Returns
    ----------
    done: subprocess.CompletedProcess
        終わったプロセス
    """
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2",
         "experiment.device=cpu", *extra],
        cwd=project, capture_output=True, text=True, timeout=600
    )

    return done


def test_head_trains_only_head(tmp_path: Path) -> None:
    """
    頭だけ学習するテンプレートで, 外部の重みを読む畳み込みを止めて頭だけを学び,
    推論パッケージまで作ることを確かめる関数 (PyTorch と段階のライブラリ
    が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習済みの重みの代わりに, 畳み込みの重みを保存して定義で読む
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    project, spec = shapes_project(tmp_path, "head")
    conv = spec["nodes"]["conv"]
    base = torch.nn.Conv2d(**conv["params"]).state_dict()
    models = project / "models"
    models.mkdir(parents=True, exist_ok=True)
    torch.save(base, models / "base.pt")
    conv["weights"] = {"path": "base.pt"}
    spec["format_version"] = 2
    (models / "model.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )

    # 学習の後も畳み込みは読んだ重みのまま, 頭は変わる
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    final = torch.load(runs[0], weights_only=True)
    assert torch.equal(final["nodes.conv.weight"], base["weight"])
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert "作り方: 学習済みの特徴の上に頭だけ学習" in log
    assert "学習済みの重みを読むノード: conv" in log
    assert list(runs[0].parent.glob("inference/inference.yaml"))


def test_based_stops_without_weights(tmp_path: Path) -> None:
    """
    学習済みの重みを読むノードが無い定義では, 出力先を作る前に止まり,
    一部を微調整で当たらない名前があれば止まることを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 重みを読まない定義
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    project, spec = shapes_project(tmp_path, "partial")
    models = project / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "model.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )
    done = run_train(project)
    assert done.returncode == 1
    assert "学習済みの重みを読むノードがありません" in done.stdout
    assert "モデルの作成・選定の段階で" in done.stdout
    assert "問題の設定の段階で" in done.stdout
    assert "README" not in done.stdout
    assert not list((project / "outputs").glob("*/*/*"))

    # 重みを読む定義で, 当たらない名前
    conv = spec["nodes"]["conv"]
    torch.save(torch.nn.Conv2d(**conv["params"]).state_dict(),
               models / "base.pt")
    conv["weights"] = {"path": "base.pt"}
    spec["format_version"] = 2
    (models / "model.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )
    done = run_train(project, "model.trainable=[nodes.missing]")
    assert done.returncode == 1
    assert "nodes.missing" in done.stdout


@pytest.mark.parametrize("method", ("head", "partial"))
def test_based_example_trains(tmp_path: Path, method: str) -> None:
    """
    学習済みの重みの画像の分類のテンプレート (ML-ModelControl の同梱の例) をデータに
    合わせて置くと, 頭だけ学習と一部の微調整が推論パッケージまで通ることを
    確かめる関数 (PyTorch, torchvision, 段階のライブラリが無ければ飛ばす.
    学習済みの重みが手元に無ければ取得する)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        作り方

    Returns
    ----------
    None
    """
    # テンプレートは問題の設定と画像の入力から引く
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = method
    example = column_model_example(problem, "image")
    assert example == "pretrained_image_classifier"

    # 入力の形とクラスの数をデータセットに合わせる (モデルの作成・選定の
    # 段階が画面で行うこと)
    project, fitted = shapes_project(tmp_path, method)
    spec = modelcontrol.load_example(example)
    spec["inputs"]["image"]["shape"] = fitted["inputs"]["image"]["shape"]
    classes = fitted["nodes"]["head"]["params"]["out_features"]
    spec["nodes"]["head"]["params"]["out_features"] = classes
    place = project / "models"
    place.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, place / "model.yaml")

    # 1 エポックで推論パッケージまで
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    assert list(runs[0].parent.glob("inference/inference.yaml"))
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert "学習済みの重みを読むノード: backbone" in log

    # 頭だけなら学習済みの重みは全て読んだまま. 一部なら最後の 2 つ (layer4 と
    # fc) だけを学び, 前の層は読んだまま
    final = torch.load(runs[0], weights_only=True)
    base = models.get_model(
        "resnet18", weights="IMAGENET1K_V1"
    ).state_dict()
    assert torch.equal(final["nodes.backbone.conv1.weight"],
                       base["conv1.weight"])
    changed = not torch.equal(final["nodes.backbone.fc.weight"],
                              base["fc.weight"])
    assert changed == (method == "partial")
    if method == "partial":
        assert "学習する所: nodes.backbone.layer4, nodes.backbone.fc" in log


def regression_problem(method: str) -> dict:
    """
    図形の見本を, 画像から正方形の一辺の長さを当てる回帰に変えた問題の
    設定を作る関数

    Parameters
    ----------
    method: str
        作り方

    Returns
    ----------
    problem: dict
        出力の形を値, タスクを回帰, 指標を RMSE にした問題の設定
    """
    # 見本の答えのうち, 回帰で変わる所だけを変える
    problem = example_problem(SHAPES)
    for key, value in (
        (f"{PART}.output", "value"), (f"{PART}.task", "regression"),
        (f"{PART}.method", method), (f"{PART}.evaluation.metric", "rmse"),
    ):
        problem = answer(problem, key, value)

    return problem


def write_sizes(root: Path) -> Path:
    """
    大きさの違う正方形を描いた 28 x 28 の画像を, 一辺の長さの名前の
    フォルダに分けて置く関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <一辺の長さ>/<画像>.png のディレクトリ
    """
    # 暗い背景に, 真ん中に置いた明るい正方形
    image_module = pytest.importorskip("PIL.Image")
    draw_module = pytest.importorskip("PIL.ImageDraw")
    path = root / "sizes"
    for index in range(40):
        half = 3 + index % 8
        folder = path / str(2 * half)
        folder.mkdir(parents=True, exist_ok=True)
        image = image_module.new("RGB", (28, 28), (20, 20, 20))
        draw = draw_module.Draw(image)
        draw.rectangle((14 - half, 14 - half, 14 + half, 14 + half),
                       fill=(230, 200, 60))
        image.save(folder / f"{index:03d}.png")

    return path


@pytest.mark.parametrize("method", BASED)
def test_based_regression_example(method: str) -> None:
    """
    画像の回帰で学習済みの重みを元に学ぶ作り方を選ぶと, 書き出せて, 学習済みの
    重みを読む回帰のテンプレートを勧めることを確かめる関数

    Parameters
    ----------
    method: str
        作り方

    Returns
    ----------
    None
    """
    # 文と表の回帰には学習済みの重みのテンプレートが無い
    problem = regression_problem(method)
    assert project_error(problem) is None
    assert column_model_example(
        problem, "image"
    ) == "pretrained_image_regressor"
    assert column_model_example(problem, "text") is None
    assert column_model_example(problem, "table") is None


@pytest.mark.parametrize("method", ("head", "partial"))
def test_based_regression_trains(tmp_path: Path, method: str) -> None:
    """
    学習済みの重みの画像の回帰のテンプレート (ML-ModelControl の同梱の例) をデータに
    合わせて置くと, 頭だけ学習と一部の微調整が推論パッケージまで通ることを
    確かめる関数 (PyTorch, torchvision, 段階のライブラリが無ければ飛ばす.
    学習済みの重みが手元に無ければ取得する)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        作り方

    Returns
    ----------
    None
    """
    # テンプレートは問題の設定と画像の入力から引く
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    eda = pytest.importorskip("ml_eda")
    problem = regression_problem(method)
    example = column_model_example(problem, "image")
    assert example == "pretrained_image_regressor"

    # フォルダの名前のラベルは文字なので, 数に変えてから書き出す (データの
    # 分析の段階で型を変える手順を足すこと)
    problem = attach_data(problem, str(write_sizes(tmp_path)),
                          copy_to=str(tmp_path / "copies"))
    assert project_error(problem) is None
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    start["recipe"]["steps"].insert(
        0, {"op": "cast", "columns": ["label"], "to": "float"}
    )
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)
    inputs = eda.model_inputs(place)
    assert inputs["task"] == "regression"

    # 入力の形をデータセットに合わせる (モデルの作成・選定の段階が画面で
    # 行うこと. 正解の列は 1 つなので頭の出力はそのまま)
    spec = modelcontrol.load_example(example)
    spec["inputs"]["image"]["shape"] = [2, *inputs["inputs"][0]["shape"][1:]]
    assert spec["nodes"]["head"]["params"]["out_features"] == inputs[
        "outputs"
    ]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 1 エポックで推論パッケージまで
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    bundle = yaml.safe_load((runs[0].parent / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "value"
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert "学習済みの重みを読むノード: backbone" in log

    # 頭だけなら学習済みの重みは全て読んだまま. 一部なら最後の 2 つ (layer4 と
    # fc) だけを学ぶ
    final = torch.load(runs[0], weights_only=True)
    base = models.get_model(
        "resnet18", weights="IMAGENET1K_V1"
    ).state_dict()
    assert torch.equal(final["nodes.backbone.conv1.weight"],
                       base["conv1.weight"])
    changed = not torch.equal(final["nodes.backbone.fc.weight"],
                              base["fc.weight"])
    assert changed == (method == "partial")
