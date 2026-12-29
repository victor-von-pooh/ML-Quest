"""
役割「式で組み立てる」で書き出したプロジェクトを, 学習の終わりまで通すテスト
"""

import itertools
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import FORMULAS, PART, composed, read_stl, shop_problem
from ml_quest import answer, make_project, recipe_from, record_project
from ml_quest.compose_guide import own_samples
from ml_quest.compose_samples import (
    SCAN_NAME_SAMPLES, SCAN_TERM_SAMPLES, SCAN_USE_SAMPLES
)
from ml_quest.verdict_files import read_verdict

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose", "ml_modelcontrol")

# 課題の名前から, 確かめる値の名前と, 学習の後に入る範囲と, config の差分
# (書き出したままの長さだと時間のかかる課題だけ, 短くする)
RESULTS = {
    "heat": ("相対誤差", 0.0, 0.1, ("trainer.epochs=60",
                                    "compose.points=128")),
    "spring": ("相対誤差", 0.0, 0.05, ("trainer.epochs=100",)),
    "beam": ("相対誤差", 0.0, 0.05, ("trainer.epochs=60",
                                     "compose.points=128")),
    # 重みをどこにも書かなくても, 端の条件を守って, 最も小さい形になる
    "film": ("細い所の半径", 2.2, 2.35, ("trainer.epochs=60",
                                         "compose.points=128")),
    "layout": ("一番近い組", 0.99, 1.01, ()),
    "average": ("平均の相対誤差", 0.0, 0.2, ("trainer.epochs=60",)),
    "matrix": ("行列のずれ", 0.0, 0.01, ()),
    "cart": ("力の 2 乗の合計", 11.9, 12.5, ("trainer.epochs=60",)),
    "crane": ("残ったずれ", 0.0, 0.01, ("trainer.epochs=60",)),
    "complex": ("直さないときとの比", 0.0, 0.5, ()),
    "squeeze": ("平均の画像との比", 0.0, 0.5, ("trainer.epochs=300",
                                              "experiment.device=cpu")),
    "inverse": ("D の値", 0.1, 0.2, ("trainer.epochs=300",
                                     "compose.points=128")),
    "waves": ("波の強さとの比", 0.0, 0.3, ("trainer.epochs=150",
                                           "experiment.device=cpu")),
    "scene": ("平均の色との比", 0.0, 0.5, ("trainer.epochs=400",
                                           "experiment.device=cpu")),
    "halves": ("平均の画像との比", 0.0, 0.7, ("trainer.epochs=60",
                                              "experiment.device=cpu")),
    "layers": ("膜の枚数", 18.0, 18.0, ("trainer.epochs=60",)),
    "pipes": ("損失の合計", 24.2, 24.7, ("trainer.epochs=60",)),
    "arm": ("手先のずれ", 0.0, 0.02, ("trainer.epochs=60",)),
    "transport": ("費用の合計", 12.8, 13.4, ("trainer.epochs=60",)),
    "column": ("沈む量", 13.4, 13.8, ("trainer.epochs=60",)),
    "dispatch": ("費用の合計", 20163, 20166, ("trainer.epochs=60",)),
    "stiffness": ("ばねの強さ", 1.98, 2.02, ("trainer.epochs=60",)),
    # 始めからくぼみがあると, 1 つ隣のくぼみ (ずれは約 1) で止まる
    "valley": ("底からのずれ", 0.0, 0.05, ("trainer.epochs=60",)),
    "hologram": ("受けた波との比", 0.0, 0.4, ("trainer.epochs=40",
                                              "experiment.device=cpu")),
    "antenna": ("向きのずれ", 0.0, 0.05, ("trainer.epochs=30",)),
    "quantum": ("解とのずれ", 0.0, 0.1, ("trainer.epochs=60",)),
    # 試しながら探す課題は, 全ての組を試した最良の答えと同じになる
    "tour": ("道のりの合計", 27.8568, 27.8570, ()),
    "crew": ("費用の合計", 17, 17, ()),
    "pack": ("価値の合計", 22, 22, ()),
    "count": ("費用の合計", 375, 375, ()),
}

# 番号が指すものに名前を付けた課題から, 求める値の名前と, 番号 0 からの名前
NAMED = {
    "tour": ("順", ["倉庫", "駅", "港", "市場", "北", "南", "東", "西"]),
    "crew": ("担当", ["佐藤", "鈴木", "田中"]),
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


def write_waves(root: Path) -> Path:
    """
    周波数と位相の違う, 1 チャンネルの複素数の波を書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        .npz のファイル
    """
    numbers = np.random.default_rng(0)
    speed, start = numbers.uniform((-0.4, -3), (0.4, 3), (320, 2)).T
    phase = speed[:, None] * np.arange(32) + start[:, None]
    path = root / "waves.npz"
    np.savez(path, x=np.exp(1j * phase)[:, None].astype("complex64"))

    return path


def write_hologram(root: Path) -> Path:
    """
    3 つの点から出た光を離れた所で受けた複素数の画像と, 元の面での画像を, 組
    で書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        .npz のファイル
    """
    numbers = np.random.default_rng(0)
    down, across = np.meshgrid(*[np.arange(16)] * 2, indexing="ij")
    tops, lefts = numbers.uniform(3, 13, (2, 256, 3, 1, 1))
    phases = numbers.uniform(-3, 3, (256, 3, 1, 1))
    spots = np.exp(-((down - tops) ** 2 + (across - lefts) ** 2) / 4)
    source = (spots * np.exp(1j * phases)).sum(axis=1)

    # 離れた所まで進むと, 細かい模様ほど位相が大きくずれる
    square = np.add.outer(*[np.fft.fftfreq(16) ** 2] * 2)
    seen = np.fft.ifft2(np.fft.fft2(source) * np.exp(40j * square))
    path = root / "hologram.npz"
    np.savez(path, x=seen[:, None].astype("complex64"),
             y=source[:, None].astype("complex64"))

    return path


def view_poses(count: int) -> np.ndarray:
    """
    原点の周りから原点を写す, カメラの位置と向きを作る関数

    Parameters
    ----------
    count: int
        数

    Returns
    ----------
    poses: np.ndarray
        1 つが 3 x 4 の行列 (横, 縦, 前の向きと, カメラの位置)
    """
    numbers = np.random.default_rng(0)
    away, helper = numbers.normal(size=(2, count, 3))
    away /= np.linalg.norm(away, axis=1, keepdims=True)
    side = np.cross(-away, helper)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    poses = np.stack([side, np.cross(-away, side), -away, 2 * away], axis=2)

    return poses.astype("float32")


def write_scene(root: Path, count: int = 60) -> Path:
    """
    表面の向きで色の決まる球を, 違う場所から写した写真と, カメラの位置を書く
    関数

    Parameters
    ----------
    root: Path
        書く場所
    count: int = 60
        写真の数

    Returns
    ----------
    path: Path
        images と poses のあるディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    path = root / "scene"
    for name in ("images", "poses"):
        (path / name).mkdir(parents=True)
    down, across = np.meshgrid(*[(np.arange(8) - 3.5) / 8] * 2, indexing="ij")
    for index, pose in enumerate(view_poses(count)):
        # 1 画素ずつの光線が, 半径 0.6 の球に当たる場所
        rays = np.stack([across, down, np.ones((8, 8))], -1) @ pose[:, :3].T
        eye = pose[:, 3]
        square, middle = (rays ** 2).sum(-1), rays @ eye
        inside = middle ** 2 - square * (eye @ eye - 0.6 ** 2)
        far = (-middle - np.sqrt(np.maximum(inside, 0))) / square
        colors = 0.5 + 0.5 * (eye + far[..., None] * rays) / 0.6
        pixels = (colors * (inside > 0)[..., None] * 255).round()
        image_module.fromarray(pixels.astype("uint8")).save(
            path / "images" / f"{index:04}.png"
        )
        np.save(path / "poses" / f"{index:04}.npy", pose)

    return path


def export_dataset(
    problem: dict, project: Path, changes: Optional[dict] = None
) -> None:
    """
    レシピの下書きから, データセットを書き出す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出したプロジェクトのディレクトリ
    changes: Optional[dict] = None
        レシピの下書きから変える項目 (無ければ下書きのまま)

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
    eda.export_dataset(data, {**start["recipe"], **(changes or {})},
                       Path(place))


@pytest.mark.parametrize("name", list(RESULTS))
def test_train_from_answers(name: str, tmp_path: Path) -> None:
    """
    問いに答えて書き出したプロジェクトは, 書き換えずに学習が終わり, 確かめる
    値が良くなる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    writer = {"squeeze": write_images, "inverse": write_records,
              "waves": write_waves, "halves": write_images,
              "scene": write_scene, "hologram": write_hologram}.get(name)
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
    assert "変わっています" not in done.stdout
    run = next((project / "outputs").glob("*/*/*"))
    assert (run / "problem.yaml").is_file()
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    assert least <= rows["measures"][0][measure] <= most
    written = problem["ml"]["parts"][0]["compose"]
    assert len(rows["terms"]) == len(
        [line for line in written["terms"].splitlines() if line]
    )

    # 学習の後に使う値を書いた課題では, 図か表の見本が残る
    assert (run / "samples" / "use_1").is_dir() == bool(written.get("uses"))
    usable = bool(written.get("uses")) and "モデル" in FORMULAS[name][0]
    assert (run / "inference" / "formulas.json").is_file() == usable
    if "モデル" in FORMULAS[name][0]:
        assert list((run / "models").glob("*.yaml"))
    else:
        solution = json.loads((run / "solution.json").read_text("utf-8"))
        assert solution
        # 行か列に名前を付けた求める値は, その名前の表になる
        assert ("横" in rows["solution"][0]) == ("[横, 縦]" in FORMULAS[name][0])
    if name in NAMED:
        title, labels = NAMED[name]
        table = pd.read_csv(run / "samples" / "solution_1" / "final.csv")
        assert table[title].tolist() == solution[title]
        assert table[f"{title} (名前)"].tolist() == [
            labels[number] for number in solution[title]
        ]


def test_train_tells_values_at_ends(tmp_path: Path) -> None:
    """
    狭く書いた範囲の端で止まった値を, 学習した実験の結果の文で伝える
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    make_project(composed("narrow"), project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    text = read_verdict(next((project / "outputs").glob("*/*/*"))).text
    for part in (
        "求めた「x」の 3 個のうち、1 個が書いた範囲の下の端 (-1)、1 個が上の端"
        " (1) にあります。",
        "求めた「z」の 2 個は全て、書いた範囲の上の端 (1) にあります。",
        "求めた「k」は、書いた範囲の上の端 (1) にあります。",
        "範囲を広げて学習し直してください。"
    ):
        assert part in text


def test_train_keeps_the_best_of_many_starts(tmp_path: Path) -> None:
    """
    求める値の行に「始め 16 通り」と書くと, 元に戻らない始めの値があっても, 元の
    波に戻った答えを残し, 何通りが同じ答えに着いたかを結果の文で伝える
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    make_project(composed("phase"), project)
    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=100"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    gaps = [row["元の波とのずれ"] for row in rows["starts"]]
    solved = sum(gap < 0.01 for gap in gaps)
    assert len(gaps) == 16 and 1 < solved < 16
    assert rows["measures"][0]["元の波とのずれ"] < 0.01
    assert ("始めの値を 16 通り試した中で、最も良い答えです。ほかに "
            f"{solved - 1} 通りが、ほぼ同じ良さの答えに着きました。") in (
        read_verdict(run).text
    )


def test_train_ends_once_the_answer_is_settled(tmp_path: Path) -> None:
    """
    値だけを直接求める課題では, 答えが変わらなくなると学習が途中で終わり, 終わっ
    たエポックと最も良いエポックを端末に出し, 最良の答えを残す
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    make_project(composed("layers"), project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    shown = done.stdout + done.stderr
    assert done.returncode == 0, shown[-2000:]
    ended = re.search(
        r"Early Stopping \(エポック (\d+)\)、ベストモデルのエポック: (\d+)", shown
    )
    assert ended is not None, shown[-2000:]
    last, best = map(int, ended.groups())
    assert last - best == 30 and last < 300
    run = next((project / "outputs").glob("*/*/*"))
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    assert rows["measures"][0]["膜の枚数"] == 18


def test_train_on_data_ends_once_the_answer_is_settled(
    tmp_path: Path
) -> None:
    """
    データから値を直接求める課題でも, 答えが変わらなくなると学習が途中で終わる.
    答えは, 最後まで学習したときと同じで, 細かく試した最良と並ぶ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    stores = pd.DataFrame({
        "横": numbers.uniform(0, 100, 40), "縦": numbers.uniform(0, 100, 40),
        "量": numbers.integers(1, 9, 40)
    })
    path, project = tmp_path / "stores.csv", tmp_path / "project"
    stores.to_csv(path, index=False)
    problem = answer(composed("stores", path, tmp_path / "copies"),
                     f"{PART}.compose.terms", "運ぶ距離: mean(量 * 距離)")
    make_project(problem, project)
    export_dataset(problem, project)
    reached = []
    # 実験の名前には, 真偽の値として読まれない言葉を使う
    for name, change in (("stopped", "true"), ("full", "false")):
        changes = (f"trainer.early_stopping.use={change}",
                   f"experiment.name={name}")
        done = subprocess.run([sys.executable, "train.py", *changes],
                              cwd=project, capture_output=True, text=True,
                              timeout=600)
        shown = done.stdout + done.stderr
        assert done.returncode == 0, shown[-2000:]
        ended = re.search(r"Early Stopping \(エポック (\d+)\)", shown)
        assert bool(ended) is (change == "true")
        assert ended is None or int(ended.group(1)) < 200
        run = next((project / "outputs" / name).glob("*/*/train.log")).parent
        solution = json.loads((run / "solution.json").read_text("utf-8"))
        reached.append(np.reshape(solution["倉庫"], 2))
    assert reached[0] == pytest.approx(reached[1], abs=0.05)
    places = stores[["横", "縦"]].to_numpy(dtype=float)
    grid = np.stack(np.meshgrid(np.linspace(0, 100, 201),
                                np.linspace(0, 100, 201)), -1).reshape(-1, 2)
    spots = np.concatenate([reached[0][None], grid])
    lengths = np.linalg.norm(places[:, None] - spots[None], axis=-1)
    found, *tried = np.average(lengths, axis=0, weights=stores["量"])
    assert found <= min(tried) * 1.0001


@pytest.mark.parametrize(("written", "changes"), [
    # 値だけを求める課題では, 始めの値の組ごとに条件を守らせる
    (("p: 求める 8 x 2, -3..3, 始め 4 通り",
      "近さ: mean(dist(p))\n間隔: dist(p) >= 1"), ()),
    # 座標を使う条件は, 書いていない重みを 1 として学習する
    (("t: 0..1\nc: 求める 2, 始め 4 通り\n"
      "f = c[0] * sin(pi * t) + c[1] * sin(3 * pi * t)",
      "伸び: mean(d(f, t)^2)\n山: f >= 1 - 8 * (t - 0.5)^2"),
     ("trainer.epochs=20",))
])
def test_train_starts_without_written_weights(
    written: tuple[str, str], changes: tuple[str, ...], tmp_path: Path
) -> None:
    """
    始めの値を何通りも試す課題でも, 重みを書いていない条件のある config のまま学
    習を終え, 値だけを求める課題では条件を守る

    Parameters
    ----------
    written: tuple[str, str]
        「式で使うもの」と「小さくするものと、守る条件」の答え
    changes: tuple[str, ...]
        config の差分
    tmp_path: Path
        書き出す場所

    Returns
    ----------
    None
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = composed("layout")
    for part, text in zip(("names", "terms", "measures", "uses"),
                          (*written, None, None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )["compose"]
    assert config["starts"] == 4
    assert not [item for item in config["terms"].values() if "weight" in item]
    done = subprocess.run([sys.executable, "train.py", *changes],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    assert len(rows["starts"]) == 4 and rows["terms"][1]["worst"] is not None
    if not changes:
        assert rows["terms"][1]["worst"] < 0.001


@pytest.mark.parametrize("side", ["", "-"])
def test_train_begins_from_a_written_shape(side: str, tmp_path: Path) -> None:
    """
    「=」で書いた道から始めると, 柱をよける道が, 始めの道と同じ側を回る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = composed("layout")
    for part, text in (
        ("names", "時刻 = linspace(0, 1, 20)\n"
                  f"初めの道 = stack(時刻, {side}0.5 * sin(pi * 時刻), dim=1)\n"
                  "柱: 0.5, 0\n道: 求める 20 x 2, 始め 初めの道"),
        ("terms", "短く: 19 * sum((道[1:] - 道[:-1])^2)\n"
                  "柱から離れる: sqrt(sum((道 - 柱)^2, dim=1)) >= 0.2\n"
                  "出発: 道[0] = 初めの道[0]\n到着: 道[-1] = 初めの道[-1]"),
        ("measures", "真ん中の高さ: 道[10, 1]"), ("uses", "道: 道")
    ):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    project = tmp_path / "project"
    make_project(problem, project)
    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=60"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"] for item in found.load_evaluations(
        str(next((project / "outputs").glob("*/*/*")))
    )}
    height = rows["measures"][0]["真ん中の高さ"]
    assert 0.19 < (-height if side else height) < 0.23


def test_train_uses_all_rows(tmp_path: Path) -> None:
    """
    モデルの無い課題は, 分割したデータセットでも全ての行で答えを決め, 守る条
    件を破った量と確認に使う値を, 学習の終わりに端末と記録に出す
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    stores = pd.DataFrame({
        "横": numbers.uniform(0, 100, 40), "縦": numbers.uniform(0, 100, 40),
        "量": numbers.integers(1, 9, 40)
    })
    path, project = tmp_path / "stores.csv", tmp_path / "project"
    stores.to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project, {"split": {
        "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
    }})
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    for words in ("守る条件 北に置く: 最も大きく破った量",
                  "確認に使う値 平均の距離: "):
        assert words in done.stdout
        assert words in (run / "train.log").read_text(encoding="utf-8")

    # 40 店の全てで測った距離が, 記録の値と同じで, 細かく試した最良と並ぶ
    solution = json.loads((run / "solution.json").read_text("utf-8"))
    places = stores[["横", "縦"]].to_numpy(dtype=float)
    grid = np.stack(np.meshgrid(np.linspace(0, 100, 201),
                                np.linspace(10, 100, 181)), -1).reshape(-1, 2)
    spots = np.concatenate([np.reshape(solution["倉庫"], (1, 2)), grid])
    lengths = np.linalg.norm(places[:, None] - spots[None], axis=-1)
    reached, *tried = np.average(lengths, axis=0, weights=stores["量"])
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    assert rows["measures"][0]["平均の距離"] == pytest.approx(reached, rel=1e-4)
    assert reached <= min(tried) * 1.0001


def test_train_tries_many_starts_on_data(tmp_path: Path) -> None:
    """
    データを入れた課題でも, 始めの値を何通りも試して, 本当の速さに届いた答えを残
    す. 1 件ごとに求める値がある課題でも同じ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    times = np.sort(numbers.uniform(0, 3, 60))
    waves = np.sin(7 * times + 0.5)
    waves[[10, 40]] += [1.5, -1.2]
    path, project = tmp_path / "waves.csv", tmp_path / "project"
    pd.DataFrame({"t": times, "y": waves}).to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")
    for part, text in (
        ("names", "速さ: 求める, 0..12, 始め 16 通り\n強さ: 求める 2\n"
                  "外れ: 求める 件ごと\n"
                  "見込み = 強さ[0] * sin(速さ * t[:, 0]) + 強さ[1] * cos(速さ *"
                  " t[:, 0]) + 外れ"),
        ("terms", "合わせる: mse(見込み, y[:, 0])\n"
                  "外れは少なく: 0.05 * mean(abs(外れ))"),
        ("measures", "速さのずれ (最良 0): abs(速さ - 7)"),
        ("uses", "外れた量: 外れ")
    ):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=60"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    gaps = [row["速さのずれ"] for row in rows["starts"]]
    assert len(gaps) == 16 and 0 < sum(gap < 0.1 for gap in gaps) < 16
    assert rows["measures"][0]["速さのずれ"] < 0.1
    solution = json.loads((run / "solution.json").read_text("utf-8"))
    assert len(solution["外れ"]) == 60
    assert "始めの値を 16 通り試した中で、最も良い答えです。" in (
        read_verdict(run).text
    )


def test_train_begins_from_a_column(tmp_path: Path) -> None:
    """
    波の位相から詳しい距離を求める課題は, 答えの候補が波長ごとに並ぶ. 粗く測った
    列を始めの値にすると, 全ての行で正しい候補に入る. 何も書かなければ, ほとんど
    の行が別の候補に入る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    true = numbers.uniform(1, 19, 40)
    path = tmp_path / "waves.csv"
    pd.DataFrame({
        "粗い距離": true + numbers.uniform(-0.3, 0.3, 40),
        "余弦": np.cos(6 * true), "正弦": np.sin(6 * true)
    }).to_csv(path, index=False)
    form = "距離: 求める 件ごと, 0..20{}"
    problem = composed("stores", path, tmp_path / "copies")
    near = []
    for number, start in enumerate((", 始め 粗い距離[:, 0]", "")):
        for part, text in {
            "names": form.format(start),
            "terms": "位相のずれ: mean((cos(6 * 距離) - 余弦[:, 0])^2 + "
                     "(sin(6 * 距離) - 正弦[:, 0])^2)",
            "measures": None, "uses": "詳しい距離: 距離"
        }.items():
            problem = answer(problem, f"{PART}.compose.{part}", text)
        project = tmp_path / str(number) / "project"
        make_project(problem, project)

        # 小さくする式に無い列も, 始めの値に書けば渡る
        config = yaml.safe_load(
            (project / "configs/default/train.yaml").read_text("utf-8")
        )
        assert ("粗い距離" in config["data"]["names"]) is bool(start)
        export_dataset(problem, project)
        done = subprocess.run([sys.executable, "train.py"], cwd=project,
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        run = next((project / "outputs").glob("*/*/*/train.log")).parent
        found = json.loads((run / "solution.json").read_text("utf-8"))["距離"]
        near.append((np.abs(np.array(found) - true) < 0.01).mean())
    assert near[0] == 1 and near[1] < 0.5


def test_train_begins_from_a_loop(tmp_path: Path) -> None:
    """
    速さの記録を繰り返しで足した道のりを始めの値にすると, 波の位相から求めた道の
    りが, 全ての時刻で正しい波長に入る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    steps = numbers.uniform(0.2, 0.8, 40)
    true = np.cumsum(steps)
    path, project = tmp_path / "waves.csv", tmp_path / "project"
    pd.DataFrame({
        "速さ": steps + numbers.uniform(-0.05, 0.05, 40),
        "余弦": np.cos(6 * true), "正弦": np.sin(6 * true)
    }).to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")
    for part, text in {
        "names": "粗い道のり: 40 回, 始め 0, 次 粗い道のり + 速さ[step, 0]\n"
                 "道のり: 求める 41, 始め 粗い道のり",
        "terms": "位相のずれ: mean((cos(6 * 道のり[1:]) - 余弦[:, 0])^2 + "
                 "(sin(6 * 道のり[1:]) - 正弦[:, 0])^2)",
        "measures": None, "uses": "詳しい道のり: 道のり"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    found = json.loads((run / "solution.json").read_text("utf-8"))["道のり"]
    assert np.array(found[1:]) == pytest.approx(true, abs=0.01)

    # 出発の点は小さくする式に無いので, 始めの値のまま残る
    assert found[0] == 0


def test_train_orders_rows_of_a_table(tmp_path: Path) -> None:
    """
    店の表から求めた回る順番は, 全ての順番を試した最も短い道のりと同じになる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem, project = shop_problem(tmp_path, 8), tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    order = json.loads((run / "solution.json").read_text("utf-8"))["順"]
    shops = pd.read_csv(tmp_path / "stores.csv")[["横", "縦"]].to_numpy()
    lengths = np.linalg.norm(shops[:, None] - shops[None], axis=-1)
    tours = np.array([(0, *rest) for rest in
                      itertools.permutations(range(1, 8))] + [tuple(order)])
    totals = lengths[tours, np.roll(tours, -1, axis=1)].sum(axis=1)
    assert sorted(order) == list(range(8))
    assert totals[-1] == pytest.approx(totals.min())


def test_train_shows_data_beside_the_answer(tmp_path: Path) -> None:
    """
    荷物の表から積む物を選ぶと, 積むかどうかの横に, その荷物の価値と重さが並ん
    だ表が残る. 選んだ組は, 全ての組を試した最良と同じ価値になる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    goods = pd.DataFrame({"価値": [6, 10, 12, 7, 3, 9],
                          "重さ": [1, 2, 3, 2, 1, 3]})
    path, project = tmp_path / "goods.csv", tmp_path / "project"
    goods.to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")
    texts = ("積む: 求める 6, 0/1",
             "価値の合計: -sum(価値[:, 0] * 積む)\n"
             "上限: sum(重さ[:, 0] * 積む) <= 7", None,
             "積む物 (価値, 重さ と並べる): 積む")
    for part, text in zip(("names", "terms", "measures", "uses"), texts):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    chosen = np.array(json.loads((run / "solution.json").read_text("utf-8"))[
        "積む"
    ])
    rows = np.array(list(itertools.product((0, 1), repeat=6)))
    fits = rows[rows @ goods["重さ"].to_numpy() <= 7]
    assert chosen @ goods["重さ"] <= 7
    assert chosen @ goods["価値"] == (fits @ goods["価値"].to_numpy()).max()

    # 表には, 書いた順に並べた値と, 積むかどうかが入る
    shown = pd.read_csv(run / "samples" / "use_1" / "final.csv")
    assert shown[["価値", "重さ"]].equals(goods)
    assert shown["積む物"].tolist() == chosen.tolist()


def test_train_predicts_between_measured_points(tmp_path: Path) -> None:
    """
    30 個の測定の表からガウス過程の 3 つの値を求めると, 測っていない 101 個の点
    での予測と, 次に測る点が残る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    draws = np.random.default_rng(0)
    place = np.sort(draws.uniform(0, 8, 30))
    level = np.sin(place) + 0.1 * draws.normal(size=30)
    path, project = tmp_path / "survey.csv", tmp_path / "project"
    pd.DataFrame({"場所": place, "強さ": level}).to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")
    for part, text in {
        "names": "長さ: 求める 0.1..10, 対数\n高さ: 求める 0.1..10, 対数\n"
                 "雑音: 求める 0.01..1, 対数\n"
                 "K = 高さ^2 * exp(-(場所 - transpose(場所))^2 / (2 * 長さ^2))"
                 " + 雑音^2 * eye(30)\n"
                 "点 = reshape(linspace(0, 10, 101), 101, 1)\n"
                 "近さ = 高さ^2 * exp(-(点 - transpose(場所))^2 / (2 * 長さ^2))"
                 "\n予測 = 近さ @ solve(K, 強さ)\n"
                 "幅 = sqrt(高さ^2 - sum(近さ * transpose(solve(K, transpose("
                 "近さ))), dim=1))",
        "terms": "負の対数尤度: 0.5 * sum(強さ * solve(K, 強さ))"
                 " + 0.5 * logdet(K)",
        "measures": None,
        "uses": "予測の曲線 (点, 幅 と並べる): 予測\n"
                "次に測る所: 点[argmax(幅)]"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    found = json.loads((run / "solution.json").read_text("utf-8"))

    # 求めた値から NumPy で計算し直した予測と同じで, 測った範囲では元の曲線に近い
    points = np.linspace(0, 10, 101)
    close = [found["高さ"]**2 * np.exp(
        -(side[:, None] - place)**2 / (2 * found["長さ"]**2)
    ) for side in (place, points)]
    solved = np.linalg.solve(close[0] + found["雑音"]**2 * np.eye(30), level)
    shown = pd.read_csv(run / "samples" / "use_1" / "final.csv")
    assert np.allclose(shown["点"], points)
    assert np.allclose(shown["予測の曲線"], close[1] @ solved, atol=1e-2)
    inside = points <= 8
    assert np.abs(shown["予測の曲線"] - np.sin(points))[inside].max() < 0.2

    # 測った範囲から一番離れた点を, 次に測る所に選ぶ
    spot = pd.read_csv(run / "samples" / "use_2" / "final.csv")
    assert spot["次に測る所"].tolist() == [10]


def test_train_gives_a_printable_shape(tmp_path: Path) -> None:
    """
    輪の表面で測った点の表と, 画面の見本の行だけで, STL のファイルが残る. 読み直
    した形は, 穴が 1 つの 1 つの塊で, 体積と大きさが元の輪と合う
    """
    for module in TRAINING:
        pytest.importorskip(module)
    turn, tube = np.random.default_rng(0).uniform(0, 2 * np.pi, (2, 2_000))
    wide = 0.6 + 0.25 * np.cos(tube)
    path, project = tmp_path / "scan.csv", tmp_path / "project"
    pd.DataFrame({"横": wide * np.cos(turn), "奥": wide * np.sin(turn),
                  "高さ": 0.25 * np.sin(tube)}).to_csv(path, index=False)
    problem = composed("stores", path, tmp_path / "copies")

    # 終わりの見本は, 面の向きの列がある表だけで使う式
    for part, rows in (("names", SCAN_NAME_SAMPLES),
                       ("terms", SCAN_TERM_SAMPLES[:-1]), ("measures", []),
                       ("uses", SCAN_USE_SAMPLES)):
        problem = answer(problem, f"{PART}.compose.{part}",
                         "\n".join(row["write"] for row in rows) or None)
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    assert (run / "samples" / "use_1" / "final.png").is_file()

    volume, corners = read_stl(run / "samples" / "use_1_stl" / "final.stl")
    assert volume == pytest.approx(2 * np.pi**2 * 0.6 * 0.25**2, rel=0.05)
    assert abs(corners).max(axis=(0, 1)) == pytest.approx(
        [0.85, 0.85, 0.25], abs=0.05
    )

    # 頂点の数 - 辺の数 + 面の数は, 穴が 1 つの塊だけなら 0 (余計な塊は 1 つにつ
    # き 2 を足す)
    spots, faces = np.unique(corners.reshape(-1, 3), axis=0,
                             return_inverse=True)
    faces = np.sort(faces.reshape(-1, 3), axis=1)
    edges = np.unique(np.concatenate([
        faces[:, pair] for pair in ([0, 1], [1, 2], [0, 2])
    ]), axis=0)
    assert len(spots) - len(edges) + len(faces) == 0


def test_train_finds_values_for_each_row(tmp_path: Path) -> None:
    """
    件の数を書かずに求めた値の行は, 表では全ての行の数, 画像では学習に使う枚
    数になる. 画像では, 元の画像と戻した画像を並べて残す
    """
    for module in TRAINING:
        pytest.importorskip(module)
    goods = tmp_path / "goods.csv"
    pd.DataFrame({"価値": [6, 10, 12, 7, 3, 9],
                  "重さ": [1, 2, 3, 2, 1, 3]}).to_csv(goods, index=False)
    for name, source, texts in (
        ("stores", goods, (
            "積む: 求める 件ごと, 0/1",
            "価値の合計: -sum(価値[:, 0] * 積む)\n"
            "上限: sum(重さ[:, 0] * 積む) <= 7", None, None
        )),
        ("squeeze", write_images(tmp_path), (
            "z: 求める 件ごと 4\nG: モデル z -> image と同じ",
            "戻す誤差: mse(G(z), image)", None,
            "戻した画像 (image と並べる): G(z)"
        ))
    ):
        problem = composed(name, source, tmp_path / name / "copies")
        for part, text in zip(("names", "terms", "measures", "uses"), texts):
            problem = answer(problem, f"{PART}.compose.{part}", text)
        project = tmp_path / name / "project"
        make_project(problem, project)
        export_dataset(problem, project)
        changes = ("trainer.epochs=2", "experiment.device=cpu")
        done = subprocess.run([
            sys.executable, "train.py", *(changes if name == "squeeze" else ())
        ], cwd=project, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        run = next((project / "outputs").glob("*/*/*/train.log")).parent
        found = json.loads((run / "solution.json").read_text("utf-8"))
        if name == "stores":
            # 価値の合計が 31 を超える組は, どれも重さが 7 を超える
            assert found["積む"] == [1, 1, 1, 0, 1, 0]
        else:
            # 160 枚のうち, 検証用とテスト用を除いた枚数
            assert np.shape(found["z"]) == (112, 4)

            # 元の画像は, 黒地に 6 x 6 の白い四角のまま残る
            made, given = (np.load(run / "samples" / folder / "final.npy")
                           for folder in ("use_1", "use_1_beside_1"))
            assert made.shape == given.shape == (112, 1, 16, 16)
            assert ((given > 0.5).sum((1, 2, 3)) == 36).all()
            assert (run / "samples" / "use_1_picture" / "final.png").is_file()
            index = json.loads(
                (run / "samples" / "index.json").read_text("utf-8")
            )
            assert any("上から image、戻した画像" in row["caption"]
                       for row in index["samples"])


def test_train_shows_columns_beside_values_for_each_row(
    tmp_path: Path
) -> None:
    """
    表の 3 列を 1 件に 1 つの値へ縮める課題では, 画面の候補の行だけで, 元の列と
    戻した列が同じ行に並ぶ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    size = np.random.default_rng(0).uniform(-1, 1, 60)
    path, project = tmp_path / "parts.csv", tmp_path / "project"
    pd.DataFrame({"縦": size, "横": 2 * size, "奥": -size}).to_csv(
        path, index=False
    )
    problem = composed("stores", path, tmp_path / "copies")
    for part, text in {
        "names": "z: 求める 件ごと 1\nD: モデル z -> 3",
        "terms": "戻す誤差: mean((D(z) - cat(縦, 横, 奥, dim=1))^2)",
        "measures": None, "uses": None
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    sample, = own_samples(problem)
    problem = answer(problem, f"{PART}.compose.uses", sample["write"])
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([
        sys.executable, "train.py", "trainer.epochs=300",
        "optimizer.params.lr=0.01", "experiment.device=cpu"
    ], cwd=project, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    shown = pd.read_csv(run / "samples" / "use_1" / "final.csv")
    given, made = np.split(shown.iloc[:, 1:].to_numpy(), 2, axis=1)
    assert np.allclose(given, given[:, :1] * [1, 2, -1], atol=1e-5)
    assert np.isclose(given[:, :1], size, atol=1e-5).any(1).all()

    # 行がずれていれば, 戻した値と元の値の差は, 値の散らばりほど大きい
    assert np.abs(made - given).mean() < 0.1 * given.std()


def test_train_keeps_listed_ranges_for_each_row(tmp_path: Path) -> None:
    """
    注文 1 件ごとに 3 台の機械で作る量を求め, 機械ごとに違う下限と上限を, どの
    注文でも守る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    orders = tmp_path / "orders.csv"
    pd.DataFrame({"注文": [7.0, 3.5, 1.4], "番号": [1.0, 2.0, 3.0]}).to_csv(
        orders, index=False
    )
    problem = composed("stores", orders, tmp_path / "copies")
    for part, text in {
        "names": "最小: 0, 0, 0.5\n最大: 2, 6, 3\n単価: 1, 2, 4\n"
                 "p: 求める 件ごと 3, 最小..最大",
        "terms": "費用: sum(単価 * p^2)\n"
                 "注文どおり: sum(p, dim=1) = 注文[:, 0]",
        "measures": None, "uses": None
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    found = json.loads((run / "solution.json").read_text("utf-8"))["p"]

    # 範囲が無ければ 4 : 2 : 1 に分ける. 1 件目は 1 台目の上限, 3 件目は 3 台目
    # の下限で止まり, 残りを 2 : 1 に分ける
    assert np.allclose(found, [[2, 10 / 3, 5 / 3], [2, 1, 0.5],
                               [0.6, 0.3, 0.5]], atol=0.01), found


def test_complex_data_stops_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    形の記録が無い問題の設定で, 複素数のデータを実数のモデルにそのまま使うと,
    学習を始める前に, 複素数のまま渡す書き方と, 実部と虚部に分ける書き方を示
    して止まる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    path, project = tmp_path / "waves.npz", tmp_path / "project"
    wave = numbers.standard_normal((40, 1, 16)).astype("float32")
    np.savez(path, x=wave, y=(wave * 1j).astype("complex64"))
    monkeypatch.setitem(FORMULAS, "waves", (
        "G: モデル array -> target と同じ",
        "誤差: mean(abs(G(array) - target)^2)", ""
    ))
    problem = composed("waves", path, tmp_path / "copies")
    problem["data"].pop("shapes")
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 1
    assert "target は複素数なので" in done.stdout
    assert "モデル 複素数 z -> 1" in done.stdout
    assert "実部 = real(z)" in done.stdout
    assert not list((project / "outputs").glob("*/*/*/train.log"))


def test_train_holds_out_from_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    検証用の無い分け方が書いてあるデータでは, 学習用の一部を検証用にして学習が
    終わる. テスト用は, 書いてあるとおりに残る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    path, project = tmp_path / "table.csv", tmp_path / "project"
    given = numbers.uniform(-1, 1, 60)
    pd.DataFrame({
        "a": given, "b": given ** 2, "split": ["train"] * 40 + ["test"] * 20
    }).to_csv(path, index=False)
    monkeypatch.setitem(FORMULAS, "held", (
        "F: モデル a -> b と同じ", "差: mse(F(a), b)", ""
    ))
    problem = composed("held", path, tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=3",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "学習用の 40 件のうち 6 件を検証用に使います." in done.stdout
    eda = pytest.importorskip("ml_eda")
    place = record_project(problem, project)["project"]["dataset"]
    frames = eda.load_dataset(place).frames
    assert sorted(frames["test"]["a"]) == pytest.approx(sorted(given[40:]))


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


def test_train_checks_formulas_with_the_given_batch(tmp_path: Path) -> None:
    """
    学習の前の確認は, 1 回に渡す件数を学習とそろえて計算する. 件数を減らすと計
    算できない式は, 学習の途中で落ちずに, 直す式を示して始めに止まる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    problem = composed("halves", write_images(tmp_path), tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([
        sys.executable, "train.py", "trainer.epochs=1", "data.batch_size=4",
        "compose.terms.描く誤差.formula=mse(G(左), 右) + 0 * mean(右[5])"
    ], cwd=project, capture_output=True, text=True, timeout=600)
    assert done.returncode == 1 and "Traceback" not in done.stderr
    assert "「描く誤差」の式: 「右[5]」を計算できません" in done.stdout
    assert "選ぶ並びの長さ 4" in done.stdout
    assert not list((project / "outputs").glob("*/*/*/train.log"))


def test_scene_reads_poses_by_name(tmp_path: Path) -> None:
    """
    写真と組にしたカメラの位置は, 書き出したデータセットから, 式に書いた名前で,
    写真と同じ順に読める
    """
    eda = pytest.importorskip("ml_eda")
    pytest.importorskip("ml_eda.paired")
    pytest.importorskip("torch")
    source, project = write_scene(tmp_path, count=12), tmp_path / "project"
    problem = composed("scene", source, tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project)
    place = record_project(problem, project)["project"]["dataset"]
    dataset = eda.load_dataset(place)
    read = 0
    for split in ("train", "valid", "test"):
        materials = dataset.materials(split)
        assert set(materials) == {"x", "poses"}
        assert materials["x"].shape[1:] == (3, 8, 8)
        for image, pose in zip(*map(np.asarray, materials.values())):
            # 写真 1 枚ごとに違う位置と, 同じ番号の写真
            number = int(np.abs(view_poses(12) - pose).sum((1, 2)).argmin())
            assert np.allclose(view_poses(12)[number], pose)
            pixels = pytest.importorskip("PIL.Image").open(
                source / "images" / f"{number:04}.png"
            )
            assert np.allclose(np.asarray(pixels).transpose(2, 0, 1) / 255,
                               image, atol=1e-6)
            read += 1
    assert read == 12


def test_train_stops_on_resized_images(tmp_path: Path) -> None:
    """
    モデルの大きさを決めた後に, データの分析で画像の大きさを変え, 式を計算でき
    なくなったときは, 何がどう変わったかと直し方を示して止まる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    problem = composed("halves", write_images(tmp_path), tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project, {"item_steps": [
        {"op": "resize", "height": 12, "width": 12}
    ]})
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 1
    assert "書き出したときの 1 x 16 x 16 から 1 x 12 x 12 に" in done.stdout
    # 消してから直して書き出し直す順
    assert ("models の中の定義を消してから、次のように直して書き出し直してくださ"
            "い。問題の設定で、モデルの行に今の大きさを数で書きます。") in (
        done.stdout
    )
    # 定義を消すだけでは直らないので, その直し方は一緒に出さない
    assert "次の学習で書き直します" not in done.stdout
    assert not list((project / "outputs").glob("*/*/*/train.log"))


def test_train_tells_shifted_images(tmp_path: Path) -> None:
    """
    画像の幅を広げても計算できる式は, 番号で選ぶ所がずれて, 書いたつもりと違う
    課題を学ぶことがある. 止めずに, 学習の前と結果の後に伝え, 記録にも残す
    """
    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    problem = composed("halves", write_images(tmp_path), tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project, {"item_steps": [
        {"op": "resize", "height": 16, "width": 32}
    ]})
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=1"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    told = "書き出したときの 1 x 16 x 16 から 1 x 16 x 32 に変わっています。"
    assert done.stdout.count(told) == 2
    assert "それでよければ、直さなくて構いません。" in done.stdout
    log = next((project / "outputs").glob("*/*/*/train.log"))
    assert told in log.read_text(encoding="utf-8")
