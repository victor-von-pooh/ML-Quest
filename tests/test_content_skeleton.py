import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest
import yaml

from ml_quest import (
    answer, attach_data, check, example_problem, handoff, make_project,
    open_errors, project_error, questions, recipe_from, record_project
)
from ml_quest.evaluation_names import EVALUATION_COLUMN_NAMES
from ml_quest.data import content_kind
from ml_quest.problem import content_kind_of
from ml_quest.questions import (
    CONTENT_DATA, CONTENT_LOADERS, DEMONSTRATION_LOADER
)

# 画像, 文, 音声, 点群と, 文の列を持つ表の 2 クラスの合成のデータの, クラスの
# 名前と陽性クラス
CLASSES = {"image": ["circle", "square"], "text": ["good", "bad"],
           "audio": ["low", "high"], "pointcloud": ["ball", "box"],
           "text_table": ["good", "bad"]}

# 点群の 1 件の点の数
POINTS = 32

# 文のクラスごとの語 (クラスで語を分け, 学習できるように)
WORDS = {"good": ["great", "nice", "love", "happy"],
         "bad": ["awful", "hate", "poor", "sad"]}

# 1 クラスの件数と, 画像の大きさと, 文の長さ (語の番号の並びの長さ)
COUNT = 12
SIZE = 16
LENGTH = 16

# 音声の標本化の周波数と, クラスごとの音の高さ (Hz) と, そろえる長さ (秒)
RATE = 8000
PITCHES = {"low": 220.0, "high": 1760.0}
SECONDS = 0.1

# 学習と推論パッケージまで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found", "ml_modelcontrol", "ml_inference")


def write_images(root: Path) -> Path:
    """
    Pillow で丸と四角を描いた 2 クラスの画像のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <クラス>/<画像>.png のディレクトリ
    """
    # 黒地に白の丸か四角 (位置を少しずつずらす)
    image_module = pytest.importorskip("PIL.Image")
    draw_module = pytest.importorskip("PIL.ImageDraw")
    path = root / "images"
    for name in CLASSES["image"]:
        (path / name).mkdir(parents=True)
        for index in range(COUNT):
            image = image_module.new("RGB", (SIZE, SIZE), "black")
            draw = draw_module.Draw(image)
            shift = index % 4
            box = (2 + shift, 2 + shift, 10 + shift, 10 + shift)
            if name == "circle":
                draw.ellipse(box, fill="white")
            else:
                draw.rectangle(box, fill="white")
            image.save(path / name / f"{index}.png")

    return path


def write_texts(root: Path) -> Path:
    """
    クラスごとに語を分けた, 2 クラスの短い文のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <クラス>/<文>.txt のディレクトリ
    """
    # 共通の語とクラスの語 2 つの文
    path = root / "texts"
    for name in CLASSES["text"]:
        (path / name).mkdir(parents=True)
        words = WORDS[name]
        for index in range(COUNT):
            text = (f"this movie is {words[index % 4]} and "
                    f"{words[(index + 1) % 4]}")
            (path / name / f"{index}.txt").write_text(text, encoding="utf-8")

    return path


def write_audio(root: Path) -> Path:
    """
    低い音と高い音の正弦波の, 2 クラスの短い音声のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <クラス>/<音声>.wav のディレクトリ (16 bit, 1 チャンネル. 長さは
        そろえる長さの前後にばらつかせる)
    """
    # 位相と長さを少しずつずらした正弦波を 16 bit の整数で
    path = root / "audio"
    for name in CLASSES["audio"]:
        (path / name).mkdir(parents=True)
        for index in range(COUNT):
            frames = int(RATE * SECONDS * (0.8 + 0.1 * (index % 5)))
            times = np.arange(frames) / RATE
            wave_values = 0.5 * np.sin(2 * np.pi * PITCHES[name] * times
                                       + index)
            samples = (wave_values * 32767).astype("<i2")
            with wave.open(str(path / name / f"{index}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(samples.tobytes())

    return path


def write_clouds(root: Path) -> Path:
    """
    球の面と立方体の面の点を置いた, 2 クラスの点群のディレクトリを作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        <クラス>/<点群>.xyz のディレクトリ (1 行が 1 点の x y z)
    """
    # 乱数で向きを決め, 球は半径 1 に, 立方体は最も大きい座標を 1 にそろえる
    path = root / "clouds"
    generator = np.random.default_rng(0)
    for name in CLASSES["pointcloud"]:
        (path / name).mkdir(parents=True)
        for index in range(COUNT):
            points = generator.normal(size=(POINTS, 3))
            norm = (np.linalg.norm(points, axis=1) if name == "ball"
                    else np.abs(points).max(axis=1))
            points = points / norm[:, None] * (1 + index / COUNT)
            lines = [" ".join(f"{value:.4f}" for value in point)
                     for point in points]
            (path / name / f"{index}.xyz").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )

    return path


def write_text_table(root: Path) -> Path:
    """
    目的の列 label と文の列 text の, 2 クラスの表を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    # クラスの語を入れた長めの文 (ML-EDA が文の列と見る長さ)
    rows = ["label,text"]
    for name in CLASSES["text_table"]:
        words = WORDS[name]
        for index in range(COUNT):
            rows.append(f"{name},this movie is {words[index % 4]} and "
                        f"{words[(index + 1) % 4]} for message {index}")
    path = root / "messages.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    return path


def content_problem(kind: str, root: Path) -> dict:
    """
    見本の課題から, 画像, 文, 音声, 点群か文の列を持つ表の分類の問題の設定
    を作り, データを入れる関数

    Parameters
    ----------
    kind: str
        データの種類 (image, text, audio, pointcloud か text_table. 表は
        学習に使ってよい列を文の列だけにする)
    root: Path
        データとコピーを置く場所

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (比べられる指標の accuracy で監視)
    """
    # ML-EDA の読み込みの列から, 目的の列と分かる列を答える
    eda = pytest.importorskip("ml_eda")
    writers = {"image": write_images, "text": write_texts,
               "audio": write_audio, "pointcloud": write_clouds,
               "text_table": write_text_table}
    source = writers[kind](root)
    columns = [str(name) for name in eda.load_data(source).frame.columns]
    problem = example_problem("解約の引き止め")
    answers = [
        ("information.columns", columns),
        ("ml.parts.0.target.column", "label"),
        ("ml.parts.0.positive", CLASSES[kind][0]),
        ("information.known", ["text"] if kind == "text_table"
         else [name for name in columns if name != "label"]),
        ("information.forbidden", []),
        ("ml.parts.0.evaluation.metric", "accuracy"),
    ]
    for key, value in answers:
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(source), copy_to=str(root / "copies"))

    return problem


def export(problem: dict, project: Path, kind: str) -> dict:
    """
    レシピのテンプレート (文は vocabulary, 音声は fix_length を足す) で, テンプレートの
    場所にデータセットを書き出す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出したプロジェクトのディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    inputs: dict
        ML-EDA の model_inputs の結果
    """
    # record_project の場所 (train.py が読む場所) に書き出し
    eda = pytest.importorskip("ml_eda")
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["target"] == "label"
    assert recipe["task"] == "classification"
    assert recipe["split"]["method"] == "stratified"
    if kind == "text":
        recipe["item_steps"] = [{"op": "vocabulary", "length": LENGTH}]
    if kind == "audio":
        recipe["item_steps"] = [{"op": "fix_length", "seconds": SECONDS}]
    if kind == "pointcloud":
        recipe["item_steps"] = [{"op": "sample_points", "points": POINTS},
                                {"op": "normalize_cloud"}]
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    inputs = eda.model_inputs(place)

    return inputs


def vocabulary_size(dataset: Path) -> int:
    """
    データセットのレシピの vocabulary の手順から, 語彙の数を返す関数

    Parameters
    ----------
    dataset: Path
        ML-EDA のデータセットのディレクトリ

    Returns
    ----------
    size: int
        語彙の数 (埋め草と語彙に無い語を含む)
    """
    # 書き出したレシピの item_steps の vocabulary の state.vocabulary
    recipe = yaml.safe_load((dataset / "recipe.yaml")
                            .read_text(encoding="utf-8"))
    steps = [step for step in recipe["item_steps"]
             if step["op"] == "vocabulary"]
    size = len(steps[0]["state"]["vocabulary"])

    return size


def model_spec(kind: str, inputs: dict, vocabulary: int) -> dict:
    """
    データセットの入力の形とクラスの数に合わせた, ML-ModelControl の定義を
    作る関数

    Parameters
    ----------
    kind: str
        データの種類
    inputs: dict
        ML-EDA の model_inputs の結果
    vocabulary: int
        語彙の数 (画像では使わない)

    Returns
    ----------
    spec: dict
        画像は畳み込み, 文は埋め込みの平均, 音声は 1 次元の畳み込みの小さな
        モデルの定義. 点群は ML-ModelControl のテンプレート point_cloud_classifier
        の点の数とクラスの数を書き換えた定義
    """
    # 入力の形の 1 つ目 (件数) を 2 にした例
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    classes = inputs["outputs"]
    if kind == "pointcloud":
        modelcontrol = pytest.importorskip("ml_modelcontrol")
        spec = modelcontrol.adapt_example(
            "point_cloud_classifier", {"points": shape[1], "classes": classes}
        )
        return spec
    if kind == "image":
        spec = {
            "format_version": 1, "name": "image_classifier",
            "inputs": {"image": {"shape": shape}},
            "nodes": {
                "conv": {"unit": "nn.Conv2d", "inputs": "image",
                         "params": {"in_channels": shape[1],
                                    "out_channels": 8, "kernel_size": 3,
                                    "padding": 1}},
                "act": {"unit": "nn.ReLU", "inputs": "conv"},
                "pool": {"unit": "nn.AdaptiveAvgPool2d", "inputs": "act",
                         "params": {"output_size": 1}},
                "flat": {"unit": "nn.Flatten", "inputs": "pool"},
                "head": {"unit": "nn.Linear", "inputs": "flat",
                         "params": {"in_features": 8,
                                    "out_features": classes}},
            },
            "outputs": {"logits": "head"},
        }
        return spec
    if kind == "audio":
        # 時間の向きの畳み込みと, 時間の平均 (標本の数に依らない幅)
        spec = {
            "format_version": 1, "name": "audio_classifier",
            "inputs": {"audio": {"shape": shape}},
            "nodes": {
                "conv": {"unit": "nn.Conv1d", "inputs": "audio",
                         "params": {"in_channels": shape[1],
                                    "out_channels": 8, "kernel_size": 9,
                                    "stride": 2, "padding": 4}},
                "act": {"unit": "nn.ReLU", "inputs": "conv"},
                "pool": {"unit": "op.Mean", "inputs": "act",
                         "params": {"dim": 2}},
                "head": {"unit": "nn.Linear", "inputs": "pool",
                         "params": {"in_features": 8,
                                    "out_features": classes}},
            },
            "outputs": {"logits": "head"},
        }
        return spec
    spec = {
        "format_version": 1, "name": "text_classifier",
        "inputs": {"ids": {"shape": shape, "dtype": "int64"}},
        "nodes": {
            "emb": {"unit": "nn.Embedding", "inputs": "ids",
                    "params": {"num_embeddings": vocabulary,
                               "embedding_dim": 8}},
            "pool": {"unit": "op.Mean", "inputs": "emb",
                     "params": {"dim": 1}},
            "head": {"unit": "nn.Linear", "inputs": "pool",
                     "params": {"in_features": 8, "out_features": classes}},
        },
        "outputs": {"logits": "head"},
    }

    return spec


@pytest.mark.parametrize("kind", ["image", "text", "audio", "pointcloud"])
def test_content_project(tmp_path: Path, kind: str) -> None:
    """
    画像, 文, 音声, 点群の分類の問題の設定から, 中身で学ぶ案内のテンプレートを書き出せ,
    案内どおりにデータセットを書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # エラーの無い問題の設定から書き出せる
    problem = content_problem(kind, tmp_path)
    assert [f for f in check(problem) if f["level"] == "error"] == []
    project = tmp_path / "project"
    written = make_project(problem, project)
    assert "train.py" in written

    # README: 表の列を学習に使う列として並べず, 中身の手順と入力の形の案内
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "学習に使ってよい列" not in readme
    assert "学ぶのは 1 件の" in readme and "`item_steps`" in readme
    assert ("`resize`" in readme) == (kind == "image")
    assert ("`vocabulary`" in readme) == (kind == "text")
    assert ("`num_embeddings`" in readme) == (kind == "text")
    assert ("`fix_length`" in readme) == (kind == "audio")
    assert ("`ml-eda[audio]`" in readme) == (kind == "audio")
    assert ("`sample_points`" in readme) == (kind == "pointcloud")
    assert "学習に使う列の数 (`dataset.yaml`" not in readme
    shape = {"image": "`[None, チャンネル, 高さ, 幅]` の float32",
             "text": "`[None, 長さ]` の int64",
             "audio": "`[None, チャンネル, 標本の数]` の float32",
             "pointcloud": "`[None, 点の数, 3]` の float32"}[kind]
    assert shape in readme
    assert "今のやり方とは比べない (入れたデータが 1 件の中身で学ぶ" in readme

    # train.py: 記録は 1 件の形, 比べない理由 (書き出し直しの案内は無し)
    script = (project / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert max(len(line) for line in script.splitlines()) <= 79
    assert "dataset.features" not in script
    assert "tuple(x_train.shape[1:])" in script
    assert "入れたデータが 1 件の中身で学ぶ画像, 文, 音声か点群" in script
    assert "答えてテンプレートを書き出し直すと" not in script
    assert "evaluation.current" in script and "save_reported" not in script
    hint = "8 の「今のやり方 (人の目視や今の仕組み) で、accuracy はいくつですか (分かれば)」"
    assert hint in readme and "BASELINE_REASON = (" in script
    assert "最良を選ぶ指標を" not in readme
    assert "logger.info(f\"今のやり方とは比べません: {BASELINE_REASON}" in (
        script
    )
    assert "分からない ため" not in readme
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert config["trainer"]["monitor"] == "valid/accuracy"

    # テンプレートのレシピ (文は vocabulary, 音声は fix_length を足す) で書き出せ,
    # 入力の形が案内どおり
    inputs = export(problem, project, kind)
    assert inputs["outputs"] == 2
    expected = {"image": ([None, 3, SIZE, SIZE], "float32"),
                "text": ([None, LENGTH], "int64"),
                "audio": ([None, 1, round(RATE * SECONDS)], "float32"),
                "pointcloud": ([None, POINTS, 3], "float32")}[kind]
    assert (inputs["inputs"][0]["shape"],
            inputs["inputs"][0]["dtype"]) == expected
    if kind == "text":
        # 埋め草と語彙に無い語と, 学習用の文の語 (共通の 4 語とクラスの語)
        size = vocabulary_size(project / "outputs" / "dataset")
        assert 2 + 4 < size <= 2 + 4 + sum(len(w) for w in WORDS.values())
        # README の案内どおり, model_inputs の語彙の大きさがレシピの語彙の数
        assert inputs["inputs"][0]["vocabulary"] == size


@pytest.mark.parametrize(
    "kind", ["image", "text", "audio", "pointcloud", "text_table"]
)
def test_content_reported(tmp_path: Path, kind: str) -> None:
    """
    画像, 文, 音声, 点群と, 文の列だけを学習に使う表で, 今のやり方での指標
    の値を問い, 答えればテンプレートがテスト用の
    値と並べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # 1 件の中身で学ぶデータで, 比べられる指標のときだけ問う (表の課題と
    # loss は問わない)
    key = "ml.parts.0.evaluation.current"
    problem = content_problem(kind, tmp_path)
    applies = {item["id"]: item["applies"] for item in questions(problem)}
    assert applies[key] is True
    loss = answer(problem, "ml.parts.0.evaluation.metric", "loss")
    assert {item["id"]: item["applies"]
            for item in questions(loss)}[key] is False
    table = {item["id"]: item["applies"]
             for item in questions(example_problem("総菜を作る量"))}
    assert table[key] is False

    # 割合の指標は 0 から 1 で, 負と 1 を超える値はエラー
    for wrong in (85, -0.1):
        wrong_problem = answer(problem, key, wrong)
        found = check(wrong_problem)
        assert [item["id"] for item in found if item["level"] == "error"] == [
            key
        ]
        # 骨組みは組めるので, 「それでも書き出す」の対象
        assert project_error(wrong_problem) is None
        assert [item["id"] for item in open_errors(wrong_problem)] == [key]
    assert "accuracy は 0 から 1" in check(answer(problem, key, 85))[0]["message"]
    problem = answer(problem, key, 0.75)
    assert [f for f in check(problem) if f["level"] == "error"] == []

    # 骨組み: テスト用の評価で並べ, README に目安と書く
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert max(len(line) for line in script.splitlines()) <= 79
    assert "BASELINE_VALUE = 0.75" in script
    call = ('\n\n    # 答えた今のやり方での指標の値と並べる\n'
            '    attempt(experiment, "今のやり方との比較", save_reported,\n'
            '            experiment, "accuracy", accuracy.item())')
    assert call in script
    assert "テスト用の件のうち当たった割合" in script
    assert "今のやり方 (今のやり方)" not in script
    assert "テスト用の分割が無いので, 評価せず, 答えた値とも並べません" in script
    assert "save_evaluation" in script and "compare_baseline" not in script
    # 答えた値は結果の良し悪しの判定の相手にもする
    assert '"reported": BASELINE_VALUE' in script
    assert "y_train, center, scale, REPORTED\n" in script
    text = next(ast.literal_eval(node.value) for node in ast.parse(
        script
    ).body if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", "") == "REPORTED_TEXT")
    assert "差 (accuracy_diff) はモデル − 今のやり方" in text
    assert "大きいほど良い" in text and "今のやり方 (問い合わせ" in text
    assert "accuracy (テスト用の件のうち当たった割合" in text
    assert "METRIC_NAME = \"accuracy\"" in script
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "モデルの accuracy (テスト用の件のうち当たった割合" in readme
    assert "((" not in readme and "値 (accuracy (" not in readme
    assert ("今のやり方での `accuracy` の値 (0.75. "
            "`ml.parts.0.evaluation.current`)") in readme
    assert "別のデータで数えた値との比較なので, 目安です" in readme


@pytest.mark.parametrize("kind", ["image", "audio", "pointcloud"])
def test_content_questions(tmp_path: Path, kind: str) -> None:
    """
    画像, 文, 音声, 点群では予測の時点で分かる列を問わず, 今のやり方での指標の値
    の問いの題が指標を名指すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # 表の列を学習に使わないので, 分かる列は要らない (答えなくてもエラーなし)
    problem = answer(content_problem(kind, tmp_path),
                     "information.known", None)
    items = {item["id"]: item for item in questions(problem)}
    assert items["information.known"]["applies"] is False
    assert [f for f in check(problem) if f["level"] == "error"] == []
    table = {item["id"]: item for item in questions(
        example_problem("総菜を作る量")
    )}
    assert table["information.known"]["applies"] is True

    # 題は最良を選ぶ指標の名前で
    title = items["ml.parts.0.evaluation.current"]["title"]
    assert "accuracy はいくつですか" in title and "この指標" not in title


@pytest.mark.parametrize("value", [85, -1, float("nan"), float("inf")])
def test_content_reported_wrong(tmp_path: Path, value: float) -> None:
    """
    今のやり方での指標の値にエラーがあれば並べず, 理由をコメント, README,
    train.log に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    value: float
        エラーのある値 (非数と無限大は手で書いたもの)

    Returns
    ----------
    None
    """
    # 骨組みを組める error なので, 「それでも書き出す」で書き出せる
    problem = content_problem("image", tmp_path)
    problem["ml"]["parts"][0]["evaluation"]["current"] = value
    assert project_error(problem) is None
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert "save_reported" not in script and "BASELINE_VALUE" not in script
    assert "BASELINE_REASON" in script
    readme = (tmp_path / "project" / "README.md").read_text("utf-8")
    assert "答えた今のやり方での指標の値は使えないので並べない" in readme


def test_content_predict_log(tmp_path: Path) -> None:
    """
    何を出すかが空なら, train.log の初めの行の「予測すること」の句を省く
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 何を出すかを消した骨組み
    problem = answer(content_problem("image", tmp_path), "ml.parts.0.what",
                     None)
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert "予測すること: {PREDICT}" not in script


@pytest.mark.parametrize("kind", ["image", "text", "audio", "pointcloud"])
def test_content_training(tmp_path: Path, kind: str) -> None:
    """
    画像, 文, 音声, 点群の分類のテンプレートで案内どおりに学習し, 推論パッケージの確認が
    学習の記録と合うことを確かめる関数 (PyTorch と段階のライブラリが無け
    れば飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # 書き出し, データセット, 形と語彙の数とクラスの数を合わせた定義
    for name in TRAINING:
        pytest.importorskip(name)
    problem = answer(content_problem(kind, tmp_path),
                     "ml.parts.0.evaluation.current", 0.5)
    project = tmp_path / "project"
    make_project(problem, project)
    inputs = export(problem, project, kind)
    vocabulary = (
        inputs["inputs"][0]["vocabulary"] if kind == "text" else 0
    )
    place = Path(record_project(problem, project)["project"]["model_spec"])
    spec = model_spec(kind, inputs, vocabulary)
    if kind == "pointcloud":
        # テンプレートはモデルの作成・選定の段階と同じく ML-ModelControl で保存する
        # (書ける最も低いバージョンにそろう)
        pytest.importorskip("ml_modelcontrol").dump_spec(spec, place)
    else:
        place.write_text(yaml.safe_dump(spec, allow_unicode=True),
                         encoding="utf-8")

    # 2 エポックの学習 (別のプロセスで)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]

    # 実験の中の推論パッケージ: 確認 (検証用の accuracy. ML-Inference の名前は acc) が
    # 学習の記録と合う
    runs = sorted((project / "outputs").glob("*/*/*/inference"))
    assert len(runs) == 1
    info = yaml.safe_load((runs[0] / "inference.yaml")
                          .read_text(encoding="utf-8"))
    assert info["check"]["metric"] == "acc"
    assert info["check"]["recorded"] is not None
    assert info["check"]["matches"] is True, info
    log = (runs[0].parent / "train.log").read_text(encoding="utf-8")
    assert "1 件の" in log and "合う: True" in log

    # 定義は ML-Found がコピー (記録の sha256 と同じ中身), 推論パッケージもコピーから
    copied = (runs[0].parent / "model_spec.yaml").read_bytes()
    source = yaml.safe_load((runs[0].parent / "source.yaml")
                            .read_text(encoding="utf-8"))
    assert source["model_spec"]["status"] == "copied"
    assert source["model_spec"]["sha256"] == hashlib.sha256(
        copied
    ).hexdigest()
    assert yaml.safe_load((runs[0] / "model_spec.yaml").read_bytes()) == (
        yaml.safe_load(copied)
    )
    assert "コピーできなかった" not in log

    # 答えた今のやり方での指標の値と, テスト用の accuracy を並べた表
    table = json.loads((runs[0].parent / "evaluations" / "baseline_test.json")
                       .read_text(encoding="utf-8"))
    assert table["split"] == "test" and "目安" in table["description"]
    row = table["rows"][0]
    # 評価のタブで列の名前が英字のまま出ないように, 全ての列に名前がある
    assert set(row) <= set(EVALUATION_COLUMN_NAMES["baseline"])
    assert row["accuracy_baseline"] == 0.5
    assert row["accuracy_diff"] == pytest.approx(row["accuracy"] - 0.5)
    assert table["better"] == {"accuracy": "higher",
                               "accuracy_baseline": "higher",
                               "accuracy_diff": "higher"}
    assert "別のデータで数えた値との比較なので, 目安です" in log

    # 結果の良し悪しの判定の数 (一番多い答えはクラスの名前. テスト用の
    # accuracy と同じ当たりの数)
    trivial = json.loads((runs[0].parent / "evaluations" /
                          "trivial_test.json").read_text(encoding="utf-8"))
    counts = trivial["rows"][0]
    assert trivial["split"] == "test"
    assert counts["trivial_answer"] in CLASSES[kind]
    assert 0 < counts["trivial_correct"] < counts["rows"]
    assert counts["correct"] / counts["rows"] == pytest.approx(
        row["accuracy"]
    )

    # 答えた今のやり方の accuracy も判定の相手 (別のデータで数えた accuracy)
    reported = trivial["rows"][1]
    assert reported["trivial_rate"] == 0.5
    assert reported["trivial_name"].startswith("今のやり方")
    assert (reported["rows"], reported["correct"]) == (
        counts["rows"], counts["correct"]
    )
    if kind == "image":
        check_spec_weights(project, place, inputs)


def check_spec_weights(project: Path, place: Path, inputs: dict) -> None:
    """
    外部の重みを相対パスで持つ定義でも ML-Found のコピーから組み立てて学習
    でき, エラーのある定義と空の定義の場所は実験の出力先を作る前に止まる
    ことを確かめる関数

    Parameters
    ----------
    project: Path
        学習した画像のプロジェクト
    place: Path
        モデルの定義の場所
    inputs: dict
        ML-EDA の model_inputs の結果

    Returns
    ----------
    None
    """
    # 定義の隣の重み (相対パス) を畳み込みに読むバージョン 2 の定義
    import torch
    from torch import nn

    spec = model_spec("image", inputs, 0)
    channels = spec["inputs"]["image"]["shape"][1]
    (place.parent / "weights").mkdir()
    torch.save(nn.Conv2d(channels, 8, 3, padding=1).state_dict(),
               place.parent / "weights" / "base.pt")
    spec["format_version"] = 2
    spec["nodes"]["conv"]["weights"] = {"path": "weights/base.pt"}
    place.write_text(yaml.safe_dump(spec, allow_unicode=True),
                     encoding="utf-8")
    before = set((project / "outputs").glob("*/*/*"))
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=1",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )

    # 学習, 評価の表, 推論パッケージまで済む
    assert done.returncode == 0, done.stderr[-2000:]
    runs = set((project / "outputs").glob("*/*/*")) - before
    assert len(runs) == 1
    run = runs.pop()
    assert (run / "evaluations" / "baseline_test.json").is_file()
    assert (run / "inference" / "inference.yaml").is_file()

    # エラーのある定義は, 実験の出力先を作る前に止まる
    spec["nodes"]["conv"]["repeat"] = 2
    place.write_text(yaml.safe_dump(spec, allow_unicode=True),
                     encoding="utf-8")
    before = set((project / "outputs").glob("*/*/*"))
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 1
    assert "定義にエラーがあります" in done.stdout and "repeat" in done.stdout
    assert set((project / "outputs").glob("*/*/*")) == before

    # 定義の場所が空なら, 型の例外でなく場所を書く案内で止まる
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "model.spec=null"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 1
    assert "model.spec に定義の場所を書いてください" in done.stdout
    assert "Traceback" not in done.stderr
    assert set((project / "outputs").glob("*/*/*")) == before


def test_content_loaders() -> None:
    """
    写して持つ画像, 文, 音声, 点群, 数値の配列の読み込みの名前が, ML-EDA の
    読み込みの登録簿の kind と合い, 表の中の文の列も文とすることを確かめる
    関数 (ML-EDA が無ければ登録簿との突き合わせだけ飛ばす)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 読み込みの名前と表の中の文の列から決まる種類
    sources = [
        ({"loader": "image_folder"}, "image"),
        ({"loader": "text_lines"}, "text"),
        ({"loader": "audio_folder"}, "audio"),
        ({"loader": "pointcloud"}, "pointcloud"),
        ({"loader": "array_file"}, "array"),
        ({"loader": "array_folder"}, "array"),
        ({"loader": "csv"}, None),
        ({"loader": "csv", "options": {"text_column": "review"}}, "text"),
    ]
    for source, expected in sources:
        problem = answer(example_problem("解約の引き止め"), "data.source",
                         "/data/x")
        problem["data"].update(source)
        assert content_kind_of(problem) == expected
    assert content_kind_of(example_problem("解約の引き止め")) is None
    assert content_kind({"data": {"content_kind": "text"}}) == "text"
    assert content_kind({"data": {}}) is None

    # 学習に使ってよい列の答えを見る条件には, 写した読み込みの名前を全て使う
    assert sorted(CONTENT_DATA[0]["in"]) == sorted(CONTENT_LOADERS)

    # ML-EDA の登録簿で kind が画像, 文, 音声, 点群, 数値の配列かグラフの読み
    # 込みと, 写した対応が同じ (実演の記録は, カメラが無ければ表になるので除く)
    eda = pytest.importorskip("ml_eda")
    kinds = {
        name: loader.kind for name, loader in eda.LOADERS.items()
        if getattr(loader, "kind", None) in (
            "image", "text", "audio", "pointcloud", "array", "graph"
        ) and name != DEMONSTRATION_LOADER
    }
    assert kinds == CONTENT_LOADERS


def test_text_table_kind(tmp_path: Path) -> None:
    """
    文の列を持つ表は, 学習に使ってよい列が文の列 1 つだけのときに文とし,
    問い, 受け渡し, テンプレートが同じ答えを見ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # データを入れたときに文の列を記録し, 文の列だけなら文
    key = "ml.parts.0.evaluation.current"
    problem = content_problem("text_table", tmp_path)
    assert problem["data"]["text_columns"] == ["text"]
    assert content_kind_of(problem) == "text"
    assert handoff(problem)["data"]["content_kind"] == "text"
    applies = {item["id"]: item["applies"] for item in questions(problem)}
    assert applies[key] is True and applies["information.known"] is True

    # 他の列も使うか, 目的の列か, 文の列でなければ表のまま
    for known in (["text", "label"], ["label"], []):
        other = answer(problem, "information.known", known)
        assert content_kind_of(other) is None
        assert {item["id"]: item["applies"]
                for item in questions(other)}[key] is False

    # テンプレートは答えた値を判定の相手にし, 学ぶのは 1 件の文の中身と書く
    problem = answer(problem, key, 0.8)
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    assert "BASELINE_VALUE = 0.8" in script
    assert '"reported": BASELINE_VALUE' in script
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "学ぶのは 1 件の文の中身" in readme
