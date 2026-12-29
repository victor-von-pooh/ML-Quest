"""
画像や音声や点群を分けて入れたフォルダの名前 (クラス) を, 種類ごとの番号として, 式
で組み立てる課題の式に書けることを確認するテスト
"""
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Mapping
import wave

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import PART
from ml_quest import (
    answer, apply_recipe, attach_data, check, load_problem, make_project,
    recipe_from, reread_data, save_problem, stale_message, stale_reading
)
from ml_quest.compose_guide import known_names
from ml_quest.compose_names import names_text
from test_compose_training import TRAINING, export_dataset
from test_folder_pairs import exported, started, write_pictures, written

# フォルダの名前と件の数. 1 件だけのフォルダと, 文字の順と違う並びを混ぜる
COUNTS = {"角": 8, "丸": 1, "星": 5}

# 番号を付ける順
ORDER = ["丸", "星", "角"]

# 種類を渡して画像を出すモデル
DRAWN = ("G: モデル 種類 -> image と同じ\n種類 = one_hot(label, 3)",
         "差: mse(G(種類), image)")

# 種類を指定して, 雑音から絵を作る式. 始めの雑音の形も種類の番号から決めるので,
# 学習の後は種類の名前だけを渡せる
GENERATED = (
    "種類 = one_hot(label, 3)\ne = noise(image)\n"
    "t = uniform_noise(image[:, :1, 0, 0])\nw = reshape(t, -1, 1, 1, 1)\n"
    "x = (1 - w) * image + w * e\nV: モデル x, t, 種類 -> image と同じ\n"
    "r: 10 回, 始め reshape(noise(one_hot(label, 192)), -1, 3, 8, 8), "
    "次 r - V(r, 1 - step / 10, 種類) / 10",
    "速度: mean((V(x, t, 種類) - (e - image))^2)"
)


def write_classes(
    root: Path, counts: Mapping[str, int] = COUNTS,
    places: Iterable[str] = (".",)
) -> Path:
    """
    フォルダごとに明るさの違う画像を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    counts: Mapping[str, int] = COUNTS
        フォルダの名前と画像の数. 明るさは, 並びの順に 40, 80, 120
    places: Iterable[str] = (".",)
        フォルダを置く場所 (分け方のフォルダなど)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    for place in places:
        for order, (name, count) in enumerate(counts.items(), 1):
            (root / place / name).mkdir(parents=True)
            for index in range(count):
                pixels = np.full((8, 8, 3), 40 * order, "uint8")
                image_module.fromarray(pixels).save(
                    root / place / name / f"{name}{index:02}.png"
                )

    return root


def write_table(root: Path, **columns: list) -> Path:
    """
    全ての画像の, 画像ごとの表をフォルダの直下に置く関数

    Parameters
    ----------
    root: Path
        画像のディレクトリ
    **columns: list
        列の名前と, 繰り返して入れる値

    Returns
    ----------
    root: Path
        渡されたディレクトリ
    """
    files = sorted(file.relative_to(root).as_posix()
                   for file in root.rglob("*.png"))
    pd.DataFrame({"file_name": files, **{
        name: (values * len(files))[:len(files)]
        for name, values in columns.items()
    }}).to_csv(root / "metadata.csv", index=False)

    return root


def class_text(problem: dict, name: str = "label") -> str:
    """
    式で使える名前の一覧に出る, クラスの名前の説明を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    name: str = "label"
        式で使う名前

    Returns
    ----------
    text: str
        説明
    """
    texts = {item["name"]: item["text"] for item in known_names(problem)}

    return texts[name]


def test_folder_names_become_numbers(tmp_path: Path) -> None:
    """
    フォルダの名前が, 文字の順の番号で式に使える. 1 件だけのフォルダにも番号が付
    き, 書き出した番号は画像の中身と合う
    """
    source = write_classes(tmp_path / "data")
    problem = written(attach_data(started(), str(source)), DRAWN)
    shapes = problem["data"]["shapes"]
    assert list(shapes) == ["image", "label"]
    assert shapes["label"]["names"] == ORDER
    assert class_text(problem) == (
        "データの画像を入れたフォルダの名前 (クラス)。種類ごとの番号で、0: 丸、1: "
        "星、2: 角"
    )
    assert "label (フォルダの名前、種類ごとの番号。0: 丸、1: 星、2: 角)" in (
        names_text("image", [], shapes)
    )
    assert [item for item in check(problem) if item["level"] == "error"
            and item["id"].startswith(f"{PART}.compose")] == []
    [step] = [step for step in recipe_from(problem)["recipe"]["steps"]
              if step["op"] == "label_encode"]
    assert step["categories"] == ORDER

    # 明るさは, 角 40, 丸 80, 星 120
    arrays = exported(problem, tmp_path / "dataset")
    bright = np.rint(arrays["x"].mean(axis=(1, 2, 3)) * 255)
    numbers = arrays["columns"][:, 0].astype(int)
    assert len(numbers) > 10
    assert [{0: 80, 1: 120, 2: 40}[number] for number in numbers] == [*bright]


@pytest.mark.parametrize("names", [
    ("true", "false"), ("02", "01", "10"), ("1", "2", "10"),
    ("None", "nan", "1e3"), ("2026-01-02", "2026-01-01")
], ids=["truth", "zero", "number", "empty", "date"])
def test_names_like_numbers_keep_their_order(
    tmp_path: Path, names: tuple
) -> None:
    """
    真偽や数や日付に読める名前のフォルダでも, 名前を書いたまま残し, 問題の設定を
    保存して読み直した後も, 番号と画像の中身が合う

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    names: tuple
        フォルダの名前. 明るさは, 並びの順に 40, 80, 120
    """
    source = write_classes(tmp_path / "data", dict.fromkeys(names, 6))
    size = len(names)
    problem = written(attach_data(started(), str(source)), tuple(
        text.replace("label, 3", f"label, {size}") for text in DRAWN
    ))
    save_problem(problem, tmp_path / "problem.yaml")
    problem = load_problem(tmp_path / "problem.yaml")
    order = sorted(names)
    assert problem["data"]["shapes"]["label"]["names"] == order
    recipe = yaml.safe_load(yaml.safe_dump(recipe_from(problem)["recipe"]))
    assert apply_recipe(problem, recipe)["conflicts"] == []

    arrays = exported(problem, tmp_path / "dataset")
    bright = np.rint(arrays["x"].mean(axis=(1, 2, 3)) * 255)
    numbers = arrays["columns"][:, 0].astype(int)
    assert {*numbers} == {*range(size)}
    assert [40 * (names.index(order[number]) + 1) for number in numbers] == [
        *bright
    ]


def test_split_folders_are_not_classes(tmp_path: Path) -> None:
    """
    train や valid のフォルダの名前は, クラスとみなさない. その下に分けたフォルダ
    だけを番号にする
    """
    parts = ("train", "valid", "test")
    source = write_classes(tmp_path / "both", {"角": 4, "丸": 2}, parts)
    traits = attach_data(started(), str(source))["data"]["shapes"]
    assert traits["label"]["names"] == ["丸", "角"]

    source = write_classes(tmp_path / "parts", dict.fromkeys(parts, 4))
    traits = attach_data(started(), str(source))["data"]["shapes"]
    assert list(traits) == ["image"]


def test_paired_folders_are_not_classes(tmp_path: Path) -> None:
    """
    組にした画像のフォルダの名前は, クラスとみなさない. 後から式で組み立てる役割
    に替えたときは, 組として読み直すまで書き出さない
    """
    source = write_pictures(tmp_path / "data", ("blur", "sharp"))
    problem = attach_data(started(), str(source))
    assert list(problem["data"]["shapes"]) == ["image", "sharp"]
    assert stale_reading(problem) == []

    other = attach_data(started(role="predict"), str(source))
    changed = answer(other, f"{PART}.role", "compose")
    assert "データを読み直してください" in (stale_message(changed) or "")


@pytest.mark.parametrize(("flat", "columns", "names", "text"), [
    # フォルダの名前があれば, 表の label より先に使う
    (False, {"label": ["甲", "乙"], "重さ": [1.5]},
     {"label": ORDER, "重さ": None}, "を入れたフォルダの名前 (クラス)"),
    # 数の列は書いた名前のまま使い, クラスには _ を付ける
    (False, {"label": [0.5, 1.5]}, {"label": None, "label_": ORDER},
     "を入れたフォルダの名前 (クラス)"),
    # フォルダに分けていなければ, 表の列を使う
    (True, {"target": ["甲", "乙"], "重さ": [1.5]},
     {"重さ": None, "label": ["乙", "甲"]},
     "と一緒に置いた表の列「target」 (クラス)"),
    (True, {"label": ["甲", "乙"]}, {"label": ["乙", "甲"]},
     "と一緒に置いた表の列 (クラス)"),
    # 数の列から付けたクラスは, 数の列と同じものなので足さない
    (True, {"label": [0.5, 1.5]}, {"label": None}, "")
], ids=["both", "number", "target", "label", "same"])
def test_origin_of_classes_is_told(
    tmp_path: Path, flat: bool, columns: dict, names: dict, text: str
) -> None:
    """
    label という名前の列が表にもあるとき, どちらを使うかが, 名前の説明で分かる

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    flat: bool
        画像を 1 つのフォルダに並べるか
    columns: dict
        表の列
    names: dict
        式で使う名前から, 種類の並び (数の列なら None)
    text: str
        クラスの名前の説明 (無ければ空)
    """
    source = write_classes(tmp_path / "data")
    if flat:
        for file in [*source.rglob("*.png")]:
            file.rename(source / file.name)
        for folder in [*source.iterdir()]:
            if folder.is_dir():
                folder.rmdir()
    problem = attach_data(started(), str(write_table(source, **columns)))
    shapes = {name: trait.get("names") for name, trait
              in problem["data"]["shapes"].items() if name != "image"}
    assert shapes == names
    told = [item["text"] for item in known_names(problem)
            if "(クラス)" in item["text"]]
    assert [item.split("。")[0] for item in told] == (
        [f"データの画像{text}"] if text else []
    )


@pytest.mark.parametrize("kind", ["audio", "pointcloud"])
def test_sounds_and_clouds_have_classes(tmp_path: Path, kind: str) -> None:
    """
    音声と点群でも, 分けて入れたフォルダの名前を式で使える
    """
    started()
    source = tmp_path / "data"
    for order, name in enumerate(("高い", "低い"), 1):
        (source / name).mkdir(parents=True)
        for index in range(6):
            values = np.sin(np.arange(192) * order + index)
            if kind == "audio":
                with wave.open(str(source / name / f"{name}{index}.wav"),
                               "wb") as file:
                    file.setparams((1, 2, 8000, 0, "NONE", ""))
                    file.writeframes((values * 9000).astype("<i2").tobytes())
            else:
                np.savetxt(source / name / f"{name}{index}.xyz",
                           values.reshape(64, 3))
    problem = attach_data(started(), str(source))
    assert problem["data"]["shapes"]["label"]["names"] == ["低い", "高い"]
    noun = {"audio": "音声", "pointcloud": "点群"}[kind]
    assert class_text(problem).startswith(f"データの{noun}を入れたフォルダの名前")


def test_other_roles_are_unchanged(tmp_path: Path) -> None:
    """
    分類の課題の記録には何も足さない. 後から式で組み立てる役割に替えたら読み直し
    を求めるが, 読み直せなくても, 今までの式のプロジェクトは作れる
    """
    source = str(write_classes(tmp_path / "data"))
    other = attach_data(started(role="predict"), source)
    assert list(other["data"]["shapes"]) == ["image"]
    assert "kinds" not in other["data"]["reading"]
    assert stale_reading(other) == []

    changed = answer(other, f"{PART}.role", "compose")
    assert stale_reading(changed) == [f"{PART}.role"]
    assert stale_message(changed) is None
    again = reread_data(changed)
    assert again["data"] == attach_data(started(), source)["data"]
    assert stale_reading(again) == []


def test_new_folder_changes_the_numbers(tmp_path: Path) -> None:
    """
    データを入れ直して種類が増え, 前の種類の番号も変わったら, 前のレシピのままでは
    学習に進めない
    """
    source = write_classes(tmp_path / "data")
    problem = written(attach_data(started(), str(source)), DRAWN)
    recipe = recipe_from(problem)["recipe"]
    assert apply_recipe(problem, recipe)["conflicts"] == []

    write_classes(source, {"三日月": 4})
    texts = (DRAWN[0].replace("label, 3", "label, 4"), DRAWN[1])
    again = written(attach_data(problem, str(source)), texts)
    assert again["data"]["shapes"]["label"]["names"] == ["三日月", *ORDER]
    told, = apply_recipe(again, recipe)["conflicts"]
    assert told["level"] == "error" and "番号の付け方が" in told["message"]


def test_train_draws_the_named_kind(tmp_path: Path) -> None:
    """
    種類の名前だけを渡すと, 学習に使った画像を渡さなくても, その種類の明るさの絵
    ができる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    source = write_classes(tmp_path / "data")
    problem = written(attach_data(started(), str(source)), GENERATED)
    problem = answer(problem, f"{PART}.compose.uses", "作った絵: r[-1]")
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=150",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout + done.stderr
    [run] = (project / "outputs/compose").glob("*/*")
    [bundle] = [path for path in (run / "inference").iterdir()
                if path.is_dir()]
    names = ["丸", "星", "角"] * 4
    result = inference.predict(bundle, pd.DataFrame({"label": names}))
    assert result["status"].tolist() == ["ok"] * len(names)
    bright = np.stack(result["output"].to_list()).mean(axis=(1, 2, 3)) * 255
    levels = {name: 40 * order for order, name in enumerate(COUNTS, 1)}
    nearest = [min(levels, key=lambda name: abs(levels[name] - value))
               for value in bright]
    assert nearest == names
