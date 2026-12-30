"""
1 つの .npz に配列と一緒に入れた, 1 件に 1 つの値を, 式で組み立てる課題の式に名
前で書いて, 学習の終わりまで使えることを確認するテスト
"""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ml_quest import attach_data, make_project, recipe_from
from ml_quest.compose_guide import known_names
from ml_quest.compose_names import BESIDE_NAME, names_text
from ml_quest.content_shapes import ARRAY_COLUMNS
from test_compose_training import TRAINING, export_dataset
from test_folder_pairs import exported, started, written

# 件の数
ITEMS = 40

# 形と速さから, 流れを出すモデル
FLOWS = ("F: モデル array, 速さ -> target と同じ",
         "差: mse(F(array, 速さ), target)")


def write_flows(path: Path, **values: np.ndarray) -> Path:
    """
    形と, 形に速さを掛けた流れと, 件ごとの値を, 1 つの .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    values: np.ndarray
        足す配列 (形, 流れ, 速さの名前なら, その配列の代わりに書く)

    Returns
    ----------
    path: Path
        渡されたファイル
    """
    numbers = np.random.default_rng(0)
    shapes = (numbers.random((ITEMS, 1, 8, 8)) > 0.5).astype("float32")
    speeds = np.linspace(0, 2, ITEMS)
    flows = (shapes * speeds.reshape(-1, 1, 1, 1)).astype("float32")
    np.savez(path, **({"形": shapes, "流れ": flows, "速さ": speeds} | values))

    return path


def test_values_in_a_file_are_names(tmp_path: Path) -> None:
    """
    件ごとの値は, (件,) でも (件, 1) でも, 真偽でも名前になる. 値の無い件のある
    配列には印が, 文字の配列には種類ごとの番号が付く. 種類とみなせない文字の配列
    は, 公開の文のモデルに渡せると伝える. 1 件に 1 つでない値は名前にならない
    """
    gaps = np.where(np.arange(ITEMS) < 3, np.nan, 1.5)
    source = write_flows(
        tmp_path / "flows.npz", 速さ=np.linspace(0, 2, ITEMS).reshape(-1, 1),
        滑る=np.arange(ITEMS) % 2 == 0, 角度=gaps, 刻み=np.array(0.1),
        材質=np.array(["鉄", "銅"] * (ITEMS // 2)),
        番号=np.array([f"{index} 番" for index in range(ITEMS)]),
        **{"粘り気 (Pa s)": np.ones(ITEMS)}
    )
    problem = attach_data(started(), str(source))
    shapes, same = problem["data"]["shapes"], {"beside": True, "packed": True}
    assert shapes == {
        "array": {"shape": [1, 8, 8], "origin": "形"},
        "target": {"shape": [1, 8, 8], "origin": "流れ"},
        "速さ": {"shape": [1], "column": "速さ", **same},
        "滑る": {"shape": [1], "column": "滑る", **same},
        "角度": {"shape": [1], "column": "角度", "lacking": True, **same},
        "材質": {"shape": [1], "column": "材質", "kinds": 2,
                 "names": ["鉄", "銅"], "longest": 1, "different": 2,
                 "alike": 0.487179, **same},
        "番号": {"text": True, "column": "番号", "longest": 4,
                 "different": ITEMS, "alike": 0.0, **same},
        "粘り気_Pa_s": {"shape": [1], "column": "粘り気 (Pa s)", **same}
    }
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert texts["target"] == "正解の配列「流れ」"
    assert texts["速さ"] == (
        "データの配列と同じファイルに入れた、1 件に 1 つの値"
    )
    assert texts["粘り気_Pa_s"].endswith("値「粘り気 (Pa s)」")
    assert texts["材質"] == (
        "データの配列と同じファイルに入れた、1 件に 1 つの値。種類ごとの番号で、"
        "0: 鉄、1: 銅"
    )
    assert texts["番号"].endswith("公開の文のモデルに渡す (例: T(番号))")
    listed = names_text("array", [], shapes)
    assert "速さ (1 件に 1 つの値)、滑る" in listed
    assert "材質 (1 件に 1 つの値、種類ごとの番号。0: 鉄、1: 銅)" in listed


def test_values_reach_the_dataset(tmp_path: Path) -> None:
    """
    式で使う値だけを数にして書き出し, 値の無い件は除く. 文字の配列は, 画面に出し
    た番号になる
    """
    angles = np.where(np.arange(ITEMS) < 3, np.nan, np.arange(ITEMS))
    problem = written(attach_data(started(), str(write_flows(
        tmp_path / "flows.npz", 角度=angles, 滑る=np.arange(ITEMS) % 2 == 0,
        材質=np.array(["銅", "鉄"] * (ITEMS // 2))
    ))), ("F: モデル array, 角度, 滑る -> target と同じ\n倍率: 求める 2",
          "差: mse(reshape(倍率[材質], -1, 1, 1, 1) * F(array, 角度, 滑る), "
          "target)"))
    recipe = recipe_from(problem)["recipe"]
    assert recipe["target"] == "target"
    [held] = recipe["materials"]
    assert (held["name"], held["kind"]) == (BESIDE_NAME, "table")
    assert {*held["columns"]} == {"角度", "滑る", "材質"}
    values = dict(zip(held["columns"], exported(
        problem, tmp_path / "dataset"
    )[BESIDE_NAME].T))
    assert values["角度"].min() >= 3
    np.testing.assert_array_equal(values["滑る"], values["角度"] % 2 == 0)

    # 0 は鉄, 1 は銅
    np.testing.assert_array_equal(values["材質"], values["滑る"])


def test_taken_names_are_changed(tmp_path: Path) -> None:
    """
    関数やほかのデータと同じ名前の配列には, 後ろに _ が付く
    """
    problem = attach_data(started(), str(write_flows(
        tmp_path / "flows.npz", exp=np.ones(ITEMS), array=np.ones(ITEMS)
    )))
    shapes = problem["data"]["shapes"]
    assert shapes["exp_"]["column"] == "exp"
    assert shapes["array_"]["column"] == "array"
    assert "array_ (1 件に 1 つの値、元の名前は「array」)" in names_text(
        "array", [], shapes
    )


def test_single_file_is_unchanged(tmp_path: Path) -> None:
    """
    配列だけの .npz では, 読み込みが作る列は名前にならない. その列の並びは,
    ML-EDA と同じ
    """
    media = pytest.importorskip("ml_eda.media")
    assert set(ARRAY_COLUMNS) == set(media.METADATA_KINDS["array"]["made"])
    path = tmp_path / "shapes.npz"
    np.savez(path, 形=np.ones((ITEMS, 1, 8, 8), "float32"))
    problem = attach_data(started(), str(path))
    assert list(problem["data"]["shapes"]) == ["array"]


@pytest.mark.parametrize("kind", ["field", "number"])
def test_train_with_values(tmp_path: Path, kind: str) -> None:
    """
    件ごとの値を渡すモデルの学習が, 書き出したまま終わりまで通り, 小さくする値が
    半分より小さくなる. target という名前の 1 件に 1 つの数も, 正解に使える
    """
    for module in TRAINING:
        pytest.importorskip(module)
    texts, source = FLOWS, write_flows(tmp_path / "flows.npz")
    if kind == "number":
        with np.load(source) as held:
            shapes, speeds = held["形"], held["速さ"]
        np.savez(source, 形=shapes, 速さ=speeds, target=speeds * 2)
        texts = ("F: モデル array, 速さ -> 1",
                 "差: mse(F(array, 速さ), target)")
    problem = written(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies")
    ), texts)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=150", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [history] = (project / "outputs/compose").glob("*/*/history.csv")
    rows = history.read_text("utf-8").splitlines()
    losses = [float(row.split(",")[1]) for row in rows[1:]]
    assert losses[-1] < losses[0] * 0.5
