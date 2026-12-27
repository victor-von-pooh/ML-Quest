"""
役割「式で組み立てる」で書き出したプロジェクトを, 学習の終わりまで通すテスト
"""

import json
import math
from pathlib import Path
import random
import subprocess
import sys

import pandas as pd
import pytest

from composed import composed
from ml_quest import make_project, recipe_from, record_project

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose", "ml_modelcontrol")

# 課題の名前から, 確かめる値の名前と, 学習の後に入る範囲と, config の差分
# (書き出したままの長さだと時間のかかる課題だけ, 短くする)
RESULTS = {
    "heat": ("相対誤差", 0.0, 0.1, ("trainer.epochs=60",
                                    "compose.points=128")),
    "layout": ("一番近い組", 0.99, 1.01, ()),
    "matrix": ("行列のずれ", 0.0, 0.01, ()),
    "cart": ("力の 2 乗の合計", 11.9, 12.5, ("trainer.epochs=60",)),
    "complex": ("直さないときとの比", 0.0, 0.5, ()),
    "squeeze": ("平均の画像との比", 0.0, 0.5, ("trainer.epochs=300",
                                              "experiment.device=cpu")),
    "inverse": ("D の値", 0.1, 0.2, ("trainer.epochs=300",
                                     "compose.points=128")),
}


def write_images(root: Path) -> Path:
    """
    黒地に白い四角の画像を書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        画像のディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    path = root / "images"
    path.mkdir()
    numbers = random.Random(0)
    for index in range(160):
        image = image_module.new("L", (16, 16), "black")
        left, top = numbers.randint(1, 8), numbers.randint(1, 8)
        image.paste(255, (left, top, left + 6, top + 6))
        image.save(path / f"{index}.png")

    return path


def write_records(root: Path) -> Path:
    """
    両端を冷やした棒の, 温度の記録を書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    numbers = random.Random(0)
    rows = [(numbers.random(), numbers.random()) for _ in range(400)]
    path = root / "records.csv"
    pd.DataFrame({
        "場所": [x for x, _ in rows], "時刻": [t for _, t in rows],
        "温度": [math.exp(-0.15 * math.pi ** 2 * t) * math.sin(math.pi * x)
                 for x, t in rows]
    }).to_csv(path, index=False)

    return path


def export_dataset(problem: dict, project: Path) -> None:
    """
    レシピの下書きのまま, データセットを書き出す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出したプロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    eda = pytest.importorskip("ml_eda")
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = record_project(problem, project)["project"]["dataset"]
    eda.export_dataset(data, start["recipe"], Path(place))


@pytest.mark.parametrize("name", list(RESULTS))
def test_train_from_answers(name: str, tmp_path: Path) -> None:
    """
    問いに答えて書き出したプロジェクトは, 書き換えずに学習が終わり, 確かめる
    値が良くなる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    writer = {"squeeze": write_images, "inverse": write_records}.get(name)
    source = None if writer is None else writer(tmp_path)
    problem = composed(name, source, tmp_path / "copies")
    project = tmp_path / "project"
    make_project(problem, project)
    if source is not None:
        export_dataset(problem, project)

    measure, least, most, changes = RESULTS[name]
    done = subprocess.run([sys.executable, "train.py", *changes],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    assert (run / "problem.yaml").is_file()
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    assert least <= rows["measures"][0][measure] <= most
    assert len(rows["terms"]) == len(
        [line for line in problem["ml"]["parts"][0]["compose"]["terms"]
         .splitlines() if line]
    )
    if name in ("layout", "matrix", "cart"):
        assert json.loads((run / "solution.json").read_text("utf-8"))
    else:
        assert list((run / "models").glob("*.yaml"))


def test_train_stops_on_edited_formula(tmp_path: Path) -> None:
    """
    config の式を直して間違えたときは, 実験を作る前に, 直す式を示して止まる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    make_project(composed("cart"), project)
    done = subprocess.run(
        [sys.executable, "train.py", "compose.terms.力.formula=sum(f @ f @ g)"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 1
    assert "式に、直す所があります。" in done.stdout and "g" in done.stdout
    assert not (project / "outputs").exists()
