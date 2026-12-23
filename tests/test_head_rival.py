import copy
import json
import logging
from pathlib import Path
import shutil
import sys
from typing import Any

import pytest
import yaml

from ml_quest import (
    attach_data, column_model_example, example_problem, make_project,
    recipe_from, record_project
)
from ml_quest.assembly import write_assembly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import fake_experiment, load_script  # noqa: E402
from test_based_audio import (  # noqa: E402
    HIDDEN, audio_problem, save_tiny_whisper
)
from test_based_skeleton import run_train, shapes_project  # noqa: E402
from test_content_skeleton import TRAINING  # noqa: E402
from test_examples_train import SHAPES  # noqa: E402

# 頭だけ学習したモデルの相手の名前の始まりと, 相手にしないときの
# train.log の行の始まり
HEAD_NAME = "既製の特徴の上に頭だけ学習したモデル ("
NOT_HEAD = "既製の特徴の上に頭だけ学習したモデルとは比べません: "

# 相手にしたときの train.log の行 (本体の出力を控えたとき)
SAVED_LINE = "本体の出力は 1 度だけ求めて使い回しました"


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


def head_rows(run: Path) -> list[dict]:
    """
    判定の表のうち, 頭だけ学習したモデルと比べた行を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    rows: list[dict]
        相手の名前が HEAD_NAME で始まる行 (表に書いた順)
    """
    tables = sorted((run / "evaluations").glob("trivial_*.json"))
    assert len(tables) == 1
    rows = [row for row in json.loads(tables[0].read_text(
        encoding="utf-8"))["rows"]
        if str(row.get("trivial_name")).startswith(HEAD_NAME)]

    return rows


def all_rows(run: Path) -> list[dict]:
    """
    判定の表の全ての行を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    rows: list[dict]
        表に書いた順の行
    """
    tables = sorted((run / "evaluations").glob("trivial_*.json"))
    assert len(tables) == 1
    rows = json.loads(tables[0].read_text(encoding="utf-8"))["rows"]

    return rows


def conv_spec(spec: dict, project: Path, torch: Any) -> None:
    """
    図形の定義の畳み込みに, 手元に保存した重みを外部の重みとして読ませ,
    プロジェクトに置く関数 (既製の重みの代わり)

    Parameters
    ----------
    spec: dict
        重みを読まない図形の定義 (畳み込み, 平均, 頭)
    project: Path
        置く先の学習のプロジェクト
    torch: Any
        torch のモジュール

    Returns
    ----------
    None
    """
    conv = spec["nodes"]["conv"]
    models = project / "models"
    models.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.save(torch.nn.Conv2d(**conv["params"]).state_dict(),
               models / "base.pt")
    conv["weights"] = {"path": "base.pt"}
    spec["format_version"] = 2
    (models / "model.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )


def check_rows(run: Path, method: str) -> None:
    """
    一部か全体の微調整なら, 判定の表に頭だけ学習したモデルの行 (指標の
    無い行と指標のある行. 相手の種類は head) があり, 頭だけ学習なら無い
    ことを確かめる関数. 他の相手の行の種類は constant

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    method: str
        作り方

    Returns
    ----------
    None
    """
    rows = head_rows(run)
    log = (run / "train.log").read_text(encoding="utf-8")
    if method == "head":
        assert rows == []
        assert HEAD_NAME not in log and NOT_HEAD not in log
        return
    assert [row.get("metric") is None for row in rows] == [True, False]
    plain, metric = rows
    assert plain["trivial_answer"] is None
    assert 0 <= plain["trivial_correct"] <= plain["rows"]
    assert metric["rows"] == plain["rows"]
    assert metric["diff_sd"] is not None
    assert f"{plain['trivial_name']} を比べる相手にします" in log
    assert SAVED_LINE in log
    kinds = [row["trivial_kind"] for row in all_rows(run)]
    assert kinds.count("head") == 2
    assert set(kinds) == {"constant", "head"}


@pytest.mark.parametrize("method", ("head", "partial", "finetune"))
def test_image_head_rival(tmp_path: Path, method: str) -> None:
    """
    画像の分類の列の予測の雛形で, 一部か全体を微調整すると頭だけ学習した
    モデルを判定の表の相手にし, 頭だけ学習では相手にしないことを, 実際に
    学習して確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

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
    # 既製の重みの代わりに, 畳み込みの重みを保存して定義で読む
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    project, spec = shapes_project(tmp_path, method)
    conv_spec(spec, project, torch)

    # 学習して推論パッケージまで. 相手の名前は読んだ重みの名前を添える
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = single_run(project)
    check_rows(run, method)
    if method != "head":
        assert head_rows(run)[0]["trivial_name"] == (
            f"{HEAD_NAME}conv: base.pt)"
        )
    assert (run / "inference" / "inference.yaml").is_file()


@pytest.mark.parametrize("method", ("head", "partial", "finetune"))
def test_audio_head_rival(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """
    音声の分類 (小さな Whisper の後ろに頭を置いた pretrained_audio_classifier)
    で, 一部か全体を微調整すると頭だけ学習したモデルを判定の表の相手にし,
    頭だけ学習では相手にしないことを, 実際に学習して確かめる関数
    (PyTorch, transformers, 段階のライブラリが無ければ飛ばす. ネットワーク
    を使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    method: str
        作り方

    Returns
    ----------
    None
    """
    # Hugging Face に取りに行かない設定 (学習のプロセスにも渡る)
    for name in TRAINING:
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    eda = pytest.importorskip("ml_eda")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = save_tiny_whisper(tmp_path, transformers)

    # 下書きの手順と勧める例のモデルを, 保存した Whisper に替える
    problem = audio_problem(tmp_path, method)
    example = column_model_example(problem, "audio")
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["item_steps"][-1]["model"] = str(saved)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    spec = modelcontrol.load_example(example)
    spec["nodes"]["backbone"]["params"]["model_name"] = str(saved)
    spec["nodes"]["norm"]["params"]["num_features"] = HIDDEN
    spec["nodes"]["head"]["params"]["in_features"] = HIDDEN
    spec["nodes"]["head"]["params"]["out_features"] = (
        eda.model_inputs(place)["outputs"]
    )
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")

    # 学習して推論パッケージまで. 相手の名前は保存したディレクトリの名前
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = single_run(project)
    check_rows(run, method)
    if method != "head":
        assert head_rows(run)[0]["trivial_name"] == (
            f"{HEAD_NAME}backbone: {saved.name})"
        )


def head_inputs(
    tmp_path: Path, torch: Any
) -> tuple[Any, Any, Any, Any, Any]:
    """
    一部を微調整する図形の雛形を書き出して読み, 頭だけ学習したモデルを
    作るのに要るものをそろえる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    torch: Any
        torch のモジュール

    Returns
    ----------
    found: tuple[Any, Any, Any, Any, Any]
        学習のスクリプトのモジュール, 定義の場所, データセット, config,
        組み立てたモデル
    """
    from ml_modelcontrol import build_model
    omegaconf = pytest.importorskip("omegaconf")

    project, spec = shapes_project(tmp_path, "partial")
    conv_spec(spec, project, torch)
    module = load_script(project, f"head_{tmp_path.name}")
    path = project / "models" / "model.yaml"
    dataset = module.load_dataset(project / "outputs" / "dataset")
    cfg = omegaconf.OmegaConf.create({
        "trainer": {"epochs": 3,
                    "early_stopping": {"use": True, "patience": 10}},
        "data": {"batch_size": 4}, "experiment": {"seed": 0},
    })
    model = build_model(path, seed=0)
    found = (module, path, dataset, cfg, model)

    return found


def test_saved_same_as_unsaved(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    本体の出力を控えて使い回したときと, 控えずにエポックごとに本体に
    通したときで, 学習した頭と相手の出力が同じになることを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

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
    # 同じモデルの写しで, 控える場合と控えない場合 (上限 0 バイト)
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    module, path, dataset, cfg, model = head_inputs(tmp_path, torch)
    train = dataset.tensors("train")
    valid = dataset.tensors("valid")
    based = module.based_nodes(path)
    results = []
    for limit in (module.HEAD_CACHE_BYTES, 0):
        module.HEAD_CACHE_BYTES = limit
        experiment = fake_experiment(tmp_path / f"run_{limit}")
        experiment.device = torch.device("cpu")
        with caplog.at_level(logging.INFO, logger="assembly"):
            found = module.head_rival(copy.deepcopy(model), path, based,
                                      module.Step(1.0), cfg, experiment,
                                      train, valid)
        assert found is not None
        results.append(found)

    # 頭の重みと, 検証用の分割の出力が同じ. 本体の重みは読んだまま
    (_, saved), (name, unsaved) = results
    assert name == f"{HEAD_NAME}conv: base.pt)"
    for key, value in saved.state_dict().items():
        assert torch.allclose(value, unsaved.state_dict()[key]), key
    with torch.no_grad():
        assert torch.allclose(module.feed(saved, valid[0]),
                              module.feed(unsaved, valid[0]))
    assert torch.equal(saved.graph.nodes["conv"].weight,
                       model.nodes["conv"].weight)
    assert SAVED_LINE in caplog.text
    assert "本体の出力は控えずにエポックごとに求めました (本体の出力が" in (
        caplog.text
    )


def test_random_state_kept(tmp_path: Path) -> None:
    """
    頭だけ学習したモデルを作っても, 後の学習の乱数を進めないことを確かめる
    関数 (PyTorch と段階のライブラリが無ければ飛ばす)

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
    module, path, dataset, cfg, model = head_inputs(tmp_path, torch)
    experiment = fake_experiment(tmp_path / "run")
    experiment.device = torch.device("cpu")
    torch.manual_seed(7)
    expected = torch.rand(3)
    torch.manual_seed(7)
    module.head_rival(model, path, module.based_nodes(path),
                      module.Step(1.0), cfg, experiment,
                      dataset.tensors("train"), dataset.tensors("valid"))
    assert torch.equal(torch.rand(3), expected)


def test_no_head_not_rival(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    既製の重みを読むノードの外に学習するパラメータが無い定義では, 頭だけ
    学習したモデルを相手にせず, 理由を train.log に書くことを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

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
    # 頭の全結合も既製の重みを読む定義
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    from ml_modelcontrol import build_model

    module, path, dataset, cfg, _ = head_inputs(tmp_path, torch)
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    head = spec["nodes"]["head"]
    torch.save(torch.nn.Linear(**head["params"]).state_dict(),
               path.parent / "head.pt")
    head["weights"] = {"path": "head.pt"}
    path.write_text(yaml.safe_dump(spec, allow_unicode=True),
                    encoding="utf-8")
    based = module.based_nodes(path)
    assert based == ["conv", "head"]
    experiment = fake_experiment(tmp_path / "run")
    experiment.device = torch.device("cpu")
    with caplog.at_level(logging.INFO, logger="assembly"):
        found = module.head_rival(build_model(path, seed=0), path, based,
                                  module.Step(1.0), cfg, experiment,
                                  dataset.tensors("train"),
                                  dataset.tensors("valid"))
    assert found is None
    assert (f"{NOT_HEAD}既製の重みを読むノードの外に学習するパラメータが"
            "ありません") in caplog.text


def test_decision_has_head(tmp_path: Path) -> None:
    """
    損の差の表にも, 足した相手の行を, 相手の確率から同じ境目で行動を決めて
    書くことを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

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
    module, _, _, _, _ = head_inputs(tmp_path, torch)

    # 見逃しの損 5, 空振りの損 1 で, 当たりのクラスは circle (番号 0)
    module.DECISION_COSTS = {"type": "triage", "miss_cost": 5.0,
                             "false_alarm_cost": 1.0}
    module.THRESHOLD = 0.5
    module.POSITIVE_CLASS = "circle"
    probability = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    y = torch.tensor([0, 1, 1])
    rival = torch.tensor([[0.0, 3.0], [0.0, 3.0], [3.0, 0.0]])
    experiment = fake_experiment(tmp_path / "run")
    module.save_decision(experiment, "test", probability, y,
                         ["circle", "square"], None,
                         [("頭だけ", rival, "head")])
    rows = json.loads((tmp_path / "run" / "evaluations" /
                       "decision_test.json").read_text(
        encoding="utf-8"))["rows"]
    found = rows[-1]
    assert found["trivial_name"] == "頭だけ"
    assert [row["trivial_kind"] for row in rows] == [
        "constant", "constant", "head"
    ]

    # モデルは 3 行目だけ空振り (損 1). 相手は 1 行目を見逃し (損 5), 3 行目
    # を空振り (損 1)
    assert found["value"] == 1.0
    assert found["trivial_value"] == 6.0


@pytest.mark.parametrize("method", ("head", "partial"))
def test_assembly_head_rival(tmp_path: Path, method: str) -> None:
    """
    部品の組の作り方の部品「既製の重みを元に学ぶ」でも, 一部を微調整すると
    頭だけ学習したモデルを判定の表の相手にし, 頭だけ学習では相手にしない
    ことを, 実際に学習して確かめる関数 (PyTorch と段階のライブラリが無ければ
    飛ばす)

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
    # 今の雛形と同じデータセットと定義を, 部品の組のプロジェクトに置く
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    column_dir, spec = shapes_project(tmp_path, method)
    problem = example_problem(SHAPES)
    problem["ml"]["parts"][0]["method"] = method
    problem = attach_data(problem, str(tmp_path / "shapes"),
                          copy_to=str(tmp_path / "assembly_copies"))
    project = tmp_path / "assembly"
    write_assembly(problem, project)
    shutil.copytree(column_dir / "outputs" / "dataset",
                    project / "outputs" / "dataset")
    conv_spec(spec, project, torch)

    # 学習して, 判定の表の指標の無い行と指標のある行の両方に相手が加わる
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = single_run(project)
    rows = head_rows(run)
    log = (run / "train.log").read_text(encoding="utf-8")
    if method == "head":
        assert rows == [] and HEAD_NAME not in log
        return
    assert len(rows) == 2
    assert {row["trivial_name"] for row in rows} == {
        f"{HEAD_NAME}conv: base.pt)"
    }
    plain = [row for row in rows if row.get("metric") is None]
    assert len(plain) == 1 and plain[0]["trivial_answer"] is None
    assert 0 <= plain[0]["trivial_correct"] <= plain[0]["rows"]
    assert [row["metric"] for row in rows if row.get("metric")] == ["loss"]
    kinds = [row["trivial_kind"] for row in all_rows(run)]
    assert kinds.count("head") == 2
    assert set(kinds) == {"constant", "head"}
    assert SAVED_LINE in log
