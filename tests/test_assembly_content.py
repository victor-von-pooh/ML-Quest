import logging
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from ml_quest import attach_data, example_problem, make_project
from ml_quest.assembly import write_assembly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import (  # noqa: E402
    CLOSE, METRIC_KEYS, assert_same, copy_inputs, fake_experiment,
    load_script, read_table
)
from test_based_skeleton import run_train, shapes_project  # noqa: E402
from test_content_skeleton import (  # noqa: E402
    TRAINING, content_problem, export, model_spec
)
from test_examples_train import SHAPES  # noqa: E402
from test_trivial_skeleton import trained_model  # noqa: E402

# 図形の画像の大きさと, 小さな学習済みの画像の分類のモデル (ViT) の大きさ
IMAGE_SIZE = 28
PATCH_SIZE = 7
HIDDEN_SIZE = 8

# 図形のクラス (データセットのクラスの順)
SHAPE_CLASSES = {0: "circle", 1: "square"}

# 相手にしないときの train.log の行の始まり
NOT_RIVAL = "微調整の前の学習済みのモデルとは比べません: "

# 微調整の前のモデルの相手の名前の始まり
BEFORE_NAME = "微調整の前の学習済みのモデル ("


def single_run(project: Path) -> Path:
    """
    学習のプロジェクトの, ただ 1 つの実験のディレクトリを返す関数

    Parameters
    ----------
    project: Path
        学習した学習のプロジェクト

    Returns
    ----------
    run: Path
        outputs/<実験の名前>/<日付>/<時刻> のディレクトリ
    """
    runs = sorted((project / "outputs").glob("*/*/*/train.log"))
    assert len(runs) == 1
    run = runs[0].parent

    return run


def trained_pair(column_dir: Path, assembly_dir: Path) -> Path:
    """
    今のテンプレートと部品の組の学習のプロジェクトを, 別のプロセスで 2 エポック
    学習する関数

    Parameters
    ----------
    column_dir: Path
        今のテンプレートのプロジェクト
    assembly_dir: Path
        部品の組のプロジェクト (データセットと定義は同じもの)

    Returns
    ----------
    run: Path
        今のテンプレートの実験のディレクトリ (両方とも最後まで動いたもの)
    """
    for project in (column_dir, assembly_dir):
        done = run_train(project)
        assert done.returncode == 0, (done.stdout[-2000:]
                                      + done.stderr[-2000:])
    run = single_run(column_dir)

    return run


def compare_verdicts(
    root: Path, column_dir: Path, assembly_dir: Path, model: Any
) -> list[dict]:
    """
    同じ重みのモデルで, 今のテンプレートと部品の組が書く判定の表と見逃しと空振りの
    表を比べる関数

    Parameters
    ----------
    root: Path
        表を書く場所
    column_dir: Path
        今のテンプレートのプロジェクト
    assembly_dir: Path
        部品の組のプロジェクト
    model: Any
        比べるモデル (評価の状態)

    Returns
    ----------
    rows: list[dict]
        部品の組の判定の表の行
    """
    # 今のテンプレートの判定の表 (分類なので標準化は無し. 今のやり方とは比べない)
    column = load_script(column_dir, f"column_{root.name}")
    assembly = load_script(assembly_dir, f"assembly_{root.name}")
    dataset = column.load_dataset(column_dir / "outputs" / "dataset")
    _, y_train = dataset.tensors("train")
    old = root / "old_run"
    column.save_trivial(model, dataset, fake_experiment(old), y_train, 0.0,
                        1.0, None)

    # 部品の組の判定の表
    new = root / "new_run"
    inputs = assembly.model_inputs(assembly_dir / "outputs" / "dataset")
    state = assembly.target_state(dataset, y_train,
                                  assembly.output_width(dataset, inputs))
    caller = assembly.ModelCaller(model, state, "cpu", 64)
    assembly.save_verdict(caller, dataset, fake_experiment(new), state, [])

    # 行の数, 列の組, 値が同じ (数は最後の桁のずれを除いて)
    split = "test" if "test" in dataset.frames else "valid"
    old_rows = read_table(old, f"trivial_{split}")
    rows = read_table(new, f"trivial_{split}")
    assert len(rows) == len(old_rows) >= 2
    for found, expected in zip(rows, old_rows):
        assert set(found) == set(expected)
        for key in (*METRIC_KEYS, *expected):
            assert_same(found.get(key), expected.get(key), CLOSE)
    assert read_table(new, f"outcomes_{split}") == read_table(
        old, f"outcomes_{split}"
    )

    return rows


def shapes_pair(tmp_path: Path, method: str) -> tuple[Path, Path, dict]:
    """
    図形の見本で, 今のテンプレートと部品の組の 2 つの学習のプロジェクトを書き出し,
    同じデータセットを置く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        作り方

    Returns
    ----------
    found: tuple[Path, Path, dict]
        今のテンプレートのプロジェクト, 部品の組のプロジェクト, データセットの形と
        クラスの数に合わせた重みを読まない定義
    """
    # 今のテンプレートは今のテンプレートのテストと同じ書き出し方
    column_dir, spec = shapes_project(tmp_path, method)
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = method
    problem = attach_data(problem, str(tmp_path / "shapes"),
                          copy_to=str(tmp_path / "assembly_copies"))
    assembly_dir = tmp_path / "assembly"
    write_assembly(problem, assembly_dir)
    shutil.copytree(column_dir / "outputs" / "dataset",
                    assembly_dir / "outputs" / "dataset")
    found = (column_dir, assembly_dir, spec)

    return found


def save_spec(spec: dict, *projects: Path) -> None:
    """
    定義を学習のプロジェクトの models/model.yaml に書く関数

    Parameters
    ----------
    spec: dict
        定義
    *projects: Path
        書く先のプロジェクト

    Returns
    ----------
    None
    """
    for project in projects:
        (project / "models").mkdir(parents=True, exist_ok=True)
        (project / "models" / "model.yaml").write_text(
            yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
        )


def tiny_vit(place: Path, labels: dict, head: bool = True) -> Path:
    """
    小さな学習済みの画像の分類のモデル (ViT) を作り, 手元のディレクトリに保存
    する関数 (配布元から重みを取らずに, 学習済みのモデルの代わりにするため)

    Parameters
    ----------
    place: Path
        保存するディレクトリ
    labels: dict
        出力の番号からラベルへの辞書 (id2label)
    head: bool = True
        分類の層まで保存するか (False なら本体だけ)

    Returns
    ----------
    place: Path
        transformers の save_pretrained で保存したディレクトリ
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.ViTConfig(
        image_size=IMAGE_SIZE, patch_size=PATCH_SIZE, num_channels=3,
        hidden_size=HIDDEN_SIZE, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=2 * HIDDEN_SIZE, id2label=labels,
        label2id={name: number for number, name in labels.items()}
    )
    torch.manual_seed(0)
    kind = (transformers.ViTForImageClassification if head
            else transformers.ViTModel)
    kind(config).save_pretrained(place)

    return place


def vit_spec(place: Path, classes: int, rebuild: bool = False) -> dict:
    """
    手元の学習済みの画像の分類のモデルを, 頭を作り直さずに読む定義を作る関数

    Parameters
    ----------
    place: Path
        保存した学習済みのモデルのディレクトリ
    classes: int
        分類のクラスの数 (num_labels)
    rebuild: bool = False
        形の合わない分類の層を作り直すか (ignore_mismatched_sizes)

    Returns
    ----------
    spec: dict
        画像の入力を ViT に渡し, その logits を出力にする定義
    """
    spec = {
        "format_version": 1, "name": "tiny_vit",
        "inputs": {"image": {"shape": [2, 3, IMAGE_SIZE, IMAGE_SIZE]}},
        "nodes": {"vit": {
            "unit": "hf.AutoModelForImageClassification",
            "inputs": {"pixel_values": "image"},
            "params": {"model_name": str(place), "num_labels": classes,
                       "local_files_only": True,
                       "ignore_mismatched_sizes": rebuild},
        }},
        "outputs": {"logits": "vit:logits"},
    }

    return spec


def method_inputs(
    module: Any, project: Path, run: Path
) -> tuple[Any, Any, SimpleNamespace, dict]:
    """
    学習のスクリプトの作り方の部品を呼ぶのに要る, データセット, config,
    実験, 出力の部品の値を作る関数

    Parameters
    ----------
    module: Any
        部品の組の学習のスクリプトのモジュール
    project: Path
        データセットを置いた学習のプロジェクト
    run: Path
        評価の表を書くディレクトリ

    Returns
    ----------
    found: tuple[Any, Any, SimpleNamespace, dict]
        データセット, config (model.trainable, data.batch_size と, 頭だけ
        学習したモデルを作るときの trainer と experiment.seed), 実験
        (run_dir, logger, device), 出力の部品の target_state の値
    """
    path = project / "outputs" / "dataset"
    dataset = module.load_dataset(path)
    _, y_train = dataset.tensors("train")
    state = module.target_state(
        dataset, y_train, module.output_width(dataset,
                                              module.model_inputs(path))
    )
    omegaconf = pytest.importorskip("omegaconf")
    cfg = omegaconf.OmegaConf.create({
        "model": {"trainable": []}, "data": {"batch_size": 64},
        "trainer": {"epochs": 2,
                    "early_stopping": {"use": True, "patience": 10}},
        "experiment": {"seed": 0},
    })
    experiment = fake_experiment(run)
    experiment.device = "cpu"
    found = (dataset, cfg, experiment, state)

    return found


def test_audio_same_as_column(tmp_path: Path) -> None:
    """
    音声の分類 (一から学習) で, 部品の組が今の column のテンプレートと同じ判定の表
    を書き, 1 件の中身で学ぶ入力と長さをそろえた音声を同じに扱うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ問題, データセット (長さをそろえた音声), 定義で 2 つを書き出す
    for name in TRAINING:
        pytest.importorskip(name)
    problem = content_problem("audio", tmp_path)
    column_dir, assembly_dir = tmp_path / "column", tmp_path / "assembly"
    make_project(problem, column_dir)
    write_assembly(problem, assembly_dir)
    inputs = export(problem, column_dir, "audio")
    save_spec(model_spec("audio", inputs, 0), column_dir)
    copy_inputs(column_dir, assembly_dir)

    # どちらも最後まで学習し, 1 件の音声の形を同じに記録する
    run = trained_pair(column_dir, assembly_dir)
    line = "1 件の音声の配列の形: (1, 800)"
    assert line in (run / "train.log").read_text(encoding="utf-8")
    log = (single_run(assembly_dir) / "train.log").read_text(
        encoding="utf-8"
    )
    assert line in log and "作り方: 一から学習" in log
    assert NOT_RIVAL not in log

    # 今のテンプレートで学んだ重みで, 2 つの判定の表が同じ
    rows = compare_verdicts(tmp_path, column_dir, assembly_dir,
                            trained_model(run))
    assert not any(str(row.get("trivial_name")).startswith(BEFORE_NAME)
                   for row in rows)


def test_head_same_as_column(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    画像の分類の頭だけ学習で, 部品の組が今の column のテンプレートと同じ範囲を
    学び (requires_grad と学習率), 同じ判定の表を書き, 新しい頭を置いた
    定義では微調整の前のモデルを相手にしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    caplog: pytest.LogCaptureFixture
        ログを受け取るもの

    Returns
    ----------
    None
    """
    # 学習済みの重みの代わりに, 畳み込みの重みを保存して定義で読む
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    from ml_modelcontrol import build_model

    column_dir, assembly_dir, spec = shapes_pair(tmp_path, "head")
    conv = spec["nodes"]["conv"]
    base = torch.nn.Conv2d(**conv["params"]).state_dict()
    conv["weights"] = {"path": "base.pt"}
    spec["format_version"] = 2
    save_spec(spec, column_dir, assembly_dir)
    for project in (column_dir, assembly_dir):
        torch.save(base, project / "models" / "base.pt")

    # 学習率と学習する名前の config は同じ
    config = "configs/default/train.yaml"
    assert (assembly_dir / config).read_text(encoding="utf-8") == (
        column_dir / config
    ).read_text(encoding="utf-8")

    # 学習するパラメータ (requires_grad) が同じで, 頭は相手にしない
    column = load_script(column_dir, "column_head_grad")
    assembly = load_script(assembly_dir, "assembly_head_grad")
    path = assembly_dir / "models" / "model.yaml"
    old_model, new_model = build_model(path, seed=0), build_model(path,
                                                                  seed=0)
    column.set_trainable(old_model, column.based_nodes(path), [])
    dataset, cfg, experiment, state = method_inputs(
        assembly, assembly_dir, tmp_path / "grad_run"
    )
    assert assembly.check_method(path, assembly_dir / "outputs" / "dataset",
                                 cfg) is None
    assert assembly.METHOD_NOTES == []
    with caplog.at_level(logging.INFO, logger="assembly"):
        added = assembly.apply_method(new_model, path, None, cfg, experiment,
                                      dataset, state)
    assert added == []
    assert {key: value.requires_grad
            for key, value in new_model.named_parameters()} == {
        key: value.requires_grad
        for key, value in old_model.named_parameters()
    }
    assert not new_model.nodes["conv"].weight.requires_grad
    assert (f"{NOT_RIVAL}学習済みの重みを読むノード (conv) の外にパラメータを"
            "持つノード (head) があり") in caplog.text

    # どちらも最後まで学習し, 部品の組も畳み込みは読んだ重みのまま
    run = trained_pair(column_dir, assembly_dir)
    assembly_run = single_run(assembly_dir)
    final = torch.load(assembly_run / "final_model.pt", weights_only=True)
    assert torch.equal(final["nodes.conv.weight"], base["weight"])
    log = (assembly_run / "train.log").read_text(encoding="utf-8")
    assert "作り方: 学習済みの特徴の上に頭だけ学習" in log
    assert "学習済みの重みを読むノード: conv" in log and NOT_RIVAL in log
    assert (assembly_run / "inference" / "inference.yaml").is_file()

    # 今のテンプレートで学んだ重みで, 2 つの判定の表が同じ (相手の行は足さない.
    # 外部の重みの相対の参照はプロジェクトの定義から)
    model = build_model(column_dir / "models" / "model.yaml")
    model.load_state_dict(torch.load(run / "final_model.pt",
                                     weights_only=True))
    rows = compare_verdicts(tmp_path, column_dir, assembly_dir, model.eval())
    assert not any(str(row.get("trivial_name")).startswith(BEFORE_NAME)
                   for row in rows)


def test_new_head_example_not_rival(tmp_path: Path) -> None:
    """
    学習済みの画像の分類のテンプレート (ML-ModelControl の同梱の例
    pretrained_image_classifier. 学習済みの resnet18 の後ろに新しい頭を置く)
    では, 微調整の前のモデルを相手にせず, 頭だけ学習したモデルを相手にする
    ことを確かめる関数

    学習済みの重みは配布元から取らず, 同じ形の重みを手元で保存して外部の重み
    として読む

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同梱の例をデータセットに合わせ, resnet18 の重みを手元のファイルから
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    from ml_modelcontrol import build_model, load_example

    _, assembly_dir, _ = shapes_pair(tmp_path, "partial")
    spec = load_example("pretrained_image_classifier")
    spec["inputs"]["image"]["shape"] = [2, 3, IMAGE_SIZE, IMAGE_SIZE]
    spec["nodes"]["head"]["params"]["out_features"] = 2
    spec["nodes"]["backbone"]["params"]["weights"] = None
    spec["nodes"]["backbone"]["weights"] = {"path": "resnet18.pt"}
    spec["format_version"] = 2
    save_spec(spec, assembly_dir)
    path = assembly_dir / "models" / "model.yaml"
    torch.save(models.resnet18().state_dict(), path.parent / "resnet18.pt")

    # 学習済みの重みを読むノードの外に頭があるので, 相手にしない. 代わりに
    # 頭だけ学習したモデルを相手にする
    assembly = load_script(assembly_dir, "assembly_new_head")
    dataset, cfg, experiment, state = method_inputs(
        assembly, assembly_dir, tmp_path / "run"
    )
    model = build_model(path, seed=0)
    reason = assembly.rival_reason(model, path, ["backbone"], dataset,
                                   state)
    assert reason is not None
    assert "(backbone) の外にパラメータを持つノード (head)" in reason
    added = assembly.apply_method(model, path, None, cfg, experiment,
                                  dataset, state)
    assert [item["name"] for item in added] == [
        "学習済みの特徴の上に頭だけ学習したモデル (backbone: resnet18.pt)"
    ]


def test_before_model_rival(tmp_path: Path) -> None:
    """
    頭を作り直さない学習済みの画像の分類のモデルを微調整するとき, 微調整の前の
    モデルを数えて判定の表の相手に加え, ラベルの対応が取れない場合と作り
    直した層がある場合は相手にしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # データセットのクラスと同じラベルの小さな学習済みのモデル
    for name in (*TRAINING, "transformers"):
        pytest.importorskip(name)
    from ml_modelcontrol import build_model

    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    place = tiny_vit(tmp_path / "vit", SHAPE_CLASSES)
    save_spec(vit_spec(place, 2), assembly_dir)
    path = assembly_dir / "models" / "model.yaml"
    assembly = load_script(assembly_dir, "assembly_before")
    dataset, cfg, experiment, state = method_inputs(
        assembly, assembly_dir, tmp_path / "run"
    )

    # 学習するパラメータを決める前のモデルを, 判定の表と同じ分割で数える
    model = build_model(path, seed=0)
    for value in model.parameters():
        value.requires_grad_(False)
    split = assembly.verdict_split(dataset)
    expected = assembly.count_items(
        assembly.ModelCaller(model, state, "cpu", 64), dataset, split,
        assembly.TRIVIAL_METRIC, state
    )
    added = assembly.apply_method(model, path, None, cfg, experiment,
                                  dataset, state)
    assert [item["name"] for item in added] == [
        f"{BEFORE_NAME}vit: vit)"
    ]
    assert added[0]["column"] is None
    found_values = assembly.count_items(added[0]["caller"], dataset, split,
                                        assembly.TRIVIAL_METRIC, state)
    for found, value in zip(found_values, expected):
        assert (found == value).all()
    assert all(value.requires_grad for value in model.parameters())

    # 判定の表の指標の無い行と指標のある行に相手が加わる (重みは同じなので
    # 当てた数は同じで, 差は 0)
    caller = assembly.ModelCaller(model, state, "cpu", 64)
    assembly.save_verdict(caller, dataset, experiment, state, added)
    rows = read_table(tmp_path / "run", f"trivial_{split}")
    before = [row for row in rows
              if str(row.get("trivial_name")).startswith(BEFORE_NAME)]
    plain = [row for row in before if row.get("metric") is None]
    scored = [row for row in before if row.get("metric")]
    assert len(plain) == 1 and len(scored) == 1
    assert plain[0]["trivial_correct"] == plain[0]["correct"]
    assert scored[0]["trivial_value"] == pytest.approx(scored[0]["value"])
    assert scored[0]["diff_mean"] == pytest.approx(0.0)

    # 学習済みのモデルのラベルがクラスと違う (既定のラベル) と相手にしない
    other = tiny_vit(tmp_path / "labels", {0: "LABEL_0", 1: "LABEL_1"})
    save_spec(vit_spec(other, 2), assembly_dir)
    reason = assembly.rival_reason(build_model(path, seed=0), path, ["vit"],
                                   dataset, state)
    assert reason is not None and "['LABEL_0', 'LABEL_1']" in reason

    # 分類の層の無い重み (missing) と, 形の違う分類の層 (mismatched)
    body = tiny_vit(tmp_path / "body", SHAPE_CLASSES, head=False)
    save_spec(vit_spec(body, 2), assembly_dir)
    reason = assembly.rival_reason(build_model(path, seed=0), path, ["vit"],
                                   dataset, state)
    assert reason is not None
    assert ("vit (読んだ重みに無いパラメータ 2 個, 形が違うパラメータ 0 個)"
            in reason)
    three = tiny_vit(tmp_path / "three", {0: "a", 1: "b", 2: "c"})
    save_spec(vit_spec(three, 2, rebuild=True), assembly_dir)
    reason = assembly.rival_reason(build_model(path, seed=0), path, ["vit"],
                                   dataset, state)
    assert reason is not None
    assert ("vit (読んだ重みに無いパラメータ 0 個, 形が違うパラメータ 2 個)"
            in reason)

    # 組み立てた後に手元の重みのファイルが無くなると, 分からないので相手に
    # しない
    model = build_model(path, seed=0)
    shutil.rmtree(three)
    reason = assembly.rival_reason(model, path, ["vit"], dataset, state)
    assert reason is not None
    assert ("作り直した層があるかが分からないため (vit: 手元に重みの"
            "ファイルが無いか読めない)") in reason

    # 引数で読む重み (torchvision と timm) は読み込みの情報が無いので分から
    # ない
    nodes = {"backbone": {"unit": "tv.Model",
                          "params": {"name": "resnet18",
                                     "weights": "IMAGENET1K_V1"}}}
    assert assembly.rebuilt_counts(model, nodes, ["backbone"]) == [
        ("backbone", None, None, "この部品は読み込みの情報を残さない")
    ]


def test_before_model_trains(tmp_path: Path) -> None:
    """
    部品の組で書き出した学習済みの重みを元に学ぶ学習のプロジェクトが, 学習,
    微調整の前のモデルを相手にした判定の表, 推論パッケージまで最後まで
    動くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 頭を作り直さない小さな学習済みのモデルを全体の微調整で学ぶ
    for name in (*TRAINING, "transformers"):
        pytest.importorskip(name)
    from ml_quest.verdict_files import read_verdict

    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    place = tiny_vit(tmp_path / "vit", SHAPE_CLASSES)
    save_spec(vit_spec(place, 2), assembly_dir)
    done = run_train(assembly_dir)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]

    # 判定の表に相手の行, 判定, 推論パッケージ
    run = single_run(assembly_dir)
    rows = read_table(run, "trivial_test")
    names = [row.get("trivial_name") for row in rows
             if row.get("metric") is not None]
    assert names[-1] == f"{BEFORE_NAME}vit: vit)"
    assert read_verdict(run).level in ("good", "unclear", "bad")
    assert (run / "inference" / "inference.yaml").is_file()
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "作り方: 全体を微調整" in log
    assert f"{BEFORE_NAME}vit: vit) を比べる相手にします" in log
    assert "推論パッケージ: " in log


@pytest.mark.parametrize("case", [
    "same", "name", "commit", "branch", "directory", "slash", "image",
])
def test_tokenizer_check(tmp_path: Path, case: str) -> None:
    """
    データセットのレシピの pretrained_tokenizer の名前とバージョンを, 入力に線で
    つながる学習済みの重みを読むノードと比べ, 名前と違うハッシュで止まり, 比べ
    られないバージョンでは警告だけを残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        比べる組 (same はどちらも同じハッシュ, name は名前が違う, commit は
        ハッシュが違う, branch はレシピのバージョンが枝の名前, directory は
        保存したディレクトリ, slash は同じディレクトリを末尾の / の有無で
        書いたもの, image は学習済みのモデルの手順の無い画像のデータセット)

    Returns
    ----------
    None
    """
    # 文の分類の学習済みのモデルの定義 (重みは読まない)
    for name in TRAINING:
        pytest.importorskip(name)
    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    assembly = load_script(assembly_dir, f"assembly_tokenizer_{case}")
    commit, other = "a" * 40, "b" * 40
    model = (str(tmp_path) if case in ("directory", "slash")
             else "bert-base-uncased")
    spec = {
        "format_version": 1, "name": "bert",
        "inputs": {"input_ids": {"shape": [2, 8], "dtype": "int64"},
                   "attention_mask": {"shape": [2, 8], "dtype": "int64"}},
        "nodes": {"bert": {
            "unit": "hf.AutoModelForSequenceClassification",
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask"},
            "params": {"model_name": model, "revision": commit},
        }},
        "outputs": {"logits": "bert:logits"},
    }
    save_spec(spec, assembly_dir)
    path = assembly_dir / "models" / "model.yaml"

    # ML-EDA の model_inputs が返す, tokenizer を持つ入力の組
    tokenizer = {
        "same": {"model": model, "revision": commit},
        "name": {"model": "roberta-base", "revision": commit},
        "commit": {"model": model, "revision": other},
        "branch": {"model": model, "revision": "main"},
        "directory": {"model": model, "revision": None},
        "slash": {"model": f"{tmp_path}/", "revision": commit},
    }.get(case)
    inputs = [{"name": "input_ids", "row": 0, "tokenizer": tokenizer},
              {"name": "attention_mask", "row": 1}]
    if case != "image":
        assembly.model_inputs = lambda place: {"inputs": inputs}
    problem = assembly.check_method(
        path, assembly_dir / "outputs" / "dataset", None
    )
    notes = list(assembly.METHOD_NOTES)
    if case in ("same", "slash", "image"):
        assert problem is None and notes == []
    elif case == "name":
        assert problem is not None
        assert "roberta-base" in problem and "bert-base-uncased" in problem
        assert "データの分析の段階" in problem and "モデルの作成・選定" in problem
    elif case == "commit":
        assert problem is not None and other in problem and commit in problem
    else:
        assert problem is None and len(notes) == 1
        assert "コミットのハッシュに固定する" in notes[0]
        assert ("(保存したディレクトリ)" in notes[0]) == (case == "directory")


def test_rebuilt_keeps_random_state(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    分類の層を新しく作る (missing のある) transformers の定義で,
    apply_method が見出しで作り直した層を見分け, 全体の torch の乱数を
    進めないことを確かめる関数 (学習の結果を今のテンプレートと変えないため)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    caplog: pytest.LogCaptureFixture
        ログを受け取るもの

    Returns
    ----------
    None
    """
    # 本体だけの重みを分類の部品で読む定義
    for name in (*TRAINING, "transformers"):
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    from ml_modelcontrol import build_model

    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    body = tiny_vit(tmp_path / "body", SHAPE_CLASSES, head=False)
    save_spec(vit_spec(body, 2), assembly_dir)
    path = assembly_dir / "models" / "model.yaml"
    assembly = load_script(assembly_dir, "assembly_random_state")
    dataset, cfg, experiment, state = method_inputs(
        assembly, assembly_dir, tmp_path / "run"
    )
    model = build_model(path, seed=0)

    # 分類の層が読んだ重みに無いので相手にせず, 乱数の状態は呼ぶ前と同じ
    before = torch.random.get_rng_state()
    with caplog.at_level(logging.INFO, logger="assembly"):
        added = assembly.apply_method(model, path, None, cfg, experiment,
                                      dataset, state)
    assert added == []
    assert torch.equal(torch.random.get_rng_state(), before)
    assert "読んだ重みに無いパラメータ 2 個" in caplog.text


def test_bin_weights_counted(tmp_path: Path) -> None:
    """
    safetensors が無く pytorch_model.bin だけを持つ学習済みのモデルでも,
    作り直した層を数えられることを確かめる関数

    opus-mt-ja-en のように, main に pytorch_model.bin しか無いモデルが
    あるため

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小さな ViT を保存し, 重みを pytorch_model.bin に置き換える
    for name in (*TRAINING, "transformers", "safetensors"):
        pytest.importorskip(name)
    import torch
    from ml_modelcontrol import build_model
    from safetensors.torch import load_file

    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    place = tiny_vit(tmp_path / "vit", SHAPE_CLASSES)
    weights = load_file(str(place / "model.safetensors"))
    torch.save(weights, place / "pytorch_model.bin")
    (place / "model.safetensors").unlink()
    spec = vit_spec(place, 2)
    save_spec(spec, assembly_dir)
    path = assembly_dir / "models" / "model.yaml"
    assembly = load_script(assembly_dir, "assembly_bin")

    # 頭を作り直さずに読んだので, 足りないキーも形の違うキーも無い
    found = assembly.header_counts(
        build_model(path, seed=0).get_submodule("nodes.vit"),
        spec["nodes"]["vit"]["params"]
    )
    assert found == (0, 0, None)

    # 1 つのキーを抜いた重みでは, 足りないキーとして数える
    first = sorted(weights)[0]
    torch.save({key: value for key, value in weights.items()
                if key != first}, place / "pytorch_model.bin")
    missing, mismatched, reason = assembly.header_counts(
        build_model(path, seed=0).get_submodule("nodes.vit"),
        spec["nodes"]["vit"]["params"]
    )
    assert (missing, mismatched, reason) == (1, 0, None)

    # 古い形式 (zip でない pickle) の重みは, 安全に開けないので分からない
    # とする (opus-mt-ja-en の main の重みがこの形)
    model = build_model(path, seed=0)
    torch.save(weights, place / "pytorch_model.bin",
               _use_new_zipfile_serialization=False)
    found = assembly.header_counts(model.get_submodule("nodes.vit"),
                                   spec["nodes"]["vit"]["params"])
    assert found == (None, None, "手元に重みのファイルが無いか読めない")

    # 組み立てた後に読めなくなったファイルは分からないとする
    (place / "pytorch_model.bin").write_bytes(b"broken")
    found = assembly.header_counts(model.get_submodule("nodes.vit"),
                                   spec["nodes"]["vit"]["params"])
    assert found == (None, None, "手元に重みのファイルが無いか読めない")


def test_converted_weights_file(tmp_path: Path) -> None:
    """
    ML-ModelControl が変換の PR の safetensors で読み直した部品は, 部品が
    残した読んだファイル (weights_file) と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小さな ViT を保存し, 重みを別の場所へ移す (ノードの場所には重みが
    # 無い. 変換の PR の重みだけを持つキャッシュと同じ)
    for name in (*TRAINING, "transformers", "safetensors"):
        pytest.importorskip(name)
    from ml_modelcontrol import build_model
    from safetensors.torch import load_file, save_file

    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    place = tiny_vit(tmp_path / "vit", SHAPE_CLASSES)
    spec = vit_spec(place, 2)
    save_spec(spec, assembly_dir)
    path = assembly_dir / "models" / "model.yaml"
    assembly = load_script(assembly_dir, "assembly_converted")
    module = build_model(path, seed=0).get_submodule("nodes.vit")
    converted = tmp_path / "pr" / "model.safetensors"
    converted.parent.mkdir()
    weights = load_file(str(place / "model.safetensors"))
    save_file(weights, str(converted))
    (place / "model.safetensors").unlink()
    params = spec["nodes"]["vit"]["params"]

    # 部品が読んだファイルを残していなければ, ノードの場所を探して分から
    # ない. 残していれば, そのファイルと比べる
    assert assembly.header_counts(module, params) == (
        None, None, "手元に重みのファイルが無いか読めない"
    )
    module.weights_file = str(converted)
    assert assembly.header_counts(module, params) == (0, 0, None)

    # 部品が残したファイルを, ノードの場所の重みより先に見る
    first = sorted(weights)[0]
    save_file({key: value for key, value in weights.items()
               if key != first}, str(converted))
    save_file(weights, str(place / "model.safetensors"))
    assert assembly.header_counts(module, params) == (1, 0, None)


def test_changed_transformers_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    transformers の内部の付け替えの呼び方が変わっても, 例外で止まらずに
    分からないとして返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性を差し替えるもの

    Returns
    ----------
    None
    """
    # 引数の数が違う付け替えの関数に差し替える
    for name in (*TRAINING, "transformers"):
        pytest.importorskip(name)
    loading = pytest.importorskip("transformers.core_model_loading")
    from ml_modelcontrol import build_model

    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    place = tiny_vit(tmp_path / "vit", SHAPE_CLASSES)
    spec = vit_spec(place, 2)
    save_spec(spec, assembly_dir)
    path = assembly_dir / "models" / "model.yaml"
    assembly = load_script(assembly_dir, "assembly_changed")
    model = build_model(path, seed=0)
    monkeypatch.setattr(loading, "rename_source_key", lambda key: key)

    # 数は分からず, 理由はこの transformers では比べられないこと
    found = assembly.header_counts(model.get_submodule("nodes.vit"),
                                   spec["nodes"]["vit"]["params"])
    assert found == (None, None, "この transformers では比べられない")


def test_weights_names_limit(tmp_path: Path) -> None:
    """
    相手の名前に添えるノードが上限を超えると, 残りの数を「ほか n 個」で
    添えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 外部の重みを読む全結合を 4 つ並べた定義
    for name in TRAINING:
        pytest.importorskip(name)
    _, assembly_dir, _ = shapes_pair(tmp_path, "finetune")
    assembly = load_script(assembly_dir, "assembly_names_limit")
    names = [f"layer{number}" for number in range(4)]
    spec = {
        "format_version": 2, "name": "layers",
        "inputs": {"x": {"shape": [2, 4]}},
        "nodes": {
            name: {"unit": "nn.Linear",
                   "inputs": names[number - 1] if number else "x",
                   "params": {"in_features": 4, "out_features": 4},
                   "weights": {"path": f"{name}.pt"}}
            for number, name in enumerate(names)
        },
        "outputs": {"y": names[-1]},
    }
    save_spec(spec, assembly_dir)
    text = assembly.weights_names(assembly_dir / "models" / "model.yaml",
                                  names)
    assert text == ("layer0: layer0.pt, layer1: layer1.pt, layer2: "
                    "layer2.pt, ほか 1 個")
