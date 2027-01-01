"""
画像や音声や配列と一緒に置いた表 (metadata.csv) の数の列を, 式で組み立てる課題の
式に列の名前で書いて, 学習の終わりまで使えることを確認するテスト
"""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    attach_data, check, inspect_data, make_project, next_steps, recipe_from
)
from ml_quest.bridge import apply_recipe
from ml_quest.compose_guide import known_names
from ml_quest.compose_names import BESIDE_NAME, names_text
from ml_quest.compose_role import PART
from shared import TRAINING, export_dataset
from test_folder_pairs import (
    ITEMS, exported, started, write_arrays, write_pictures, write_sounds,
    written
)

# 角度と明るさを渡すと, その写真を作るモデル
DRAWN = ("G: モデル 角度, 明るさ -> 3 x 12 x 16",
         "差: mse(G(角度 / 100, 明るさ), image)")

# 値を書いていない件の数
BLANKS = 2

# 角度を渡して, 表の列に名前がある画像か音声を作る式
LISTED = {
    "image": ("G: モデル 角度 -> 3 x 12 x 16", "差: mse(G(角度 / 100), {})"),
    "audio": ("G: モデル 角度 -> 64", "差: mse(G(角度 / 100), {})")
}


def write_list(root: Path, kind: str) -> Path:
    """
    画像か音声のファイルの名前を列に書いた表だけを, ファイルの隣に置く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    kind: str
        種類 (image か audio)

    Returns
    ----------
    table: Path
        書いた表
    """
    if kind == "image":
        write_pictures(root, ("shots", "other"))
        folder = root / "shots"
    else:
        folder = write_sounds(root) / "mix"
    for other in root.iterdir():
        if other != folder:
            shutil.rmtree(other)
    files = sorted(folder.iterdir())
    table = root / "list.csv"
    pd.DataFrame({
        "ファイル": [file.relative_to(root).as_posix() for file in files],
        "角度": [index * 10 for index in range(len(files))]
    }).to_csv(table, index=False)

    return table


def told(problem: dict) -> list[str]:
    """
    式で使うものの欄に出る, データの気付きの文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    texts: list[str]
        文
    """
    texts = [item["message"] for item in inspect_data(problem)["findings"]
             if item["id"] == f"{PART}.compose.names"]

    return texts


def write_table(root: Path, files: list[Path]) -> Path:
    """
    ファイルごとの数と文字を書いた表を, フォルダの直下に置く関数

    Parameters
    ----------
    root: Path
        フォルダ
    files: list[Path]
        ファイル (この順に, 角度を 0, 10, 20, … にする)

    Returns
    ----------
    root: Path
        渡されたフォルダ
    """
    pd.DataFrame({
        "file_name": [file.relative_to(root).as_posix() for file in files],
        "角度": [index * 10 for index in range(len(files))],
        "明るさ": [None] * BLANKS
                + [index / 4 for index in range(BLANKS, len(files))],
        "天気": ["晴れ", "雨"] * (len(files) // 2),
        "メモ": [f"{index} 枚目に撮った写真" for index in range(len(files))],
        "空": [None] * len(files)
    }).to_csv(root / "metadata.csv", index=False)

    return root


@pytest.fixture
def pictures(tmp_path: Path) -> Path:
    """
    写真と, 写真ごとの表を置いたフォルダ
    """
    source = write_pictures(tmp_path / "data", ("shots", "other"))
    for file in (source / "other").iterdir():
        file.unlink()
    (source / "other").rmdir()

    return write_table(source, sorted((source / "shots").iterdir()))


def test_number_columns_are_names(pictures: Path) -> None:
    """
    数の列と, 種類ごとの番号を付けた文字の列と, 公開のモデルに渡す文の列が, 式で使
    える名前になる. 値の無い件のある列には印が付き, 値の無い列は残らない
    """
    problem = attach_data(started(), str(pictures))
    shapes = problem["data"]["shapes"]
    facts = ("longest", "different", "alike")
    assert {name: {key: value for key, value in trait.items()
                   if key not in facts}
            for name, trait in shapes.items() if name != "image"} == {
        "角度": {"shape": [1], "column": "角度", "beside": True,
               "cast": "float"},
        "明るさ": {"shape": [1], "column": "明るさ", "beside": True,
                "cast": "float", "lacking": True},
        "天気": {"shape": [1], "column": "天気", "beside": True, "kinds": 2,
               "names": ["晴れ", "雨"]},
        "メモ": {"text": True, "column": "メモ", "beside": True}
    }
    assert {item["name"]: item["text"] for item in known_names(problem)} == {
        "image": "データの画像", "角度": "データの画像と一緒に置いた表の列",
        "明るさ": "データの画像と一緒に置いた表の列",
        "天気": "データの画像と一緒に置いた表の列。種類ごとの番号で、0: 晴れ、1: 雨",
        "メモ": "データの画像と一緒に置いた表の列。文なので、公開の文のモデルに渡"
              "す (例: T(メモ))"
    }
    assert names_text("image", [], shapes) == (
        "入れたデータで使える名前 (括弧の中は 1 件の形): image (3 x 12 x 16)、"
        "角度 (表の列)、明るさ (表の列)、天気 (表の列、種類ごとの番号。0: 晴れ、"
        "1: 雨)、メモ (表の列、文。公開の文のモデルに渡して使う)。"
    )


@pytest.mark.parametrize(("kind", "whole"), [
    ("audio", "reshape(audio, -1, 64)"), ("array", "reshape(array, -1, 64)"),
    ("clouds", "points[:, :, 0]")
])
def test_tables_beside_other_files(
    tmp_path: Path, kind: str, whole: str
) -> None:
    """
    音声と配列と点群でも, 一緒に置いた表の数の列を式で使え, 数がそのまま書き出さ
    れる
    """
    source = tmp_path / "data"
    if kind == "audio":
        write_sounds(source)
    elif kind == "array":
        write_arrays(source, "inputs", (8, 8))
    else:
        source.mkdir()
        for index in range(ITEMS):
            np.savetxt(source / f"{index:02}.xyz", np.random.default_rng(
                index
            ).normal(size=(64, 3)))
    write_table(source, sorted(
        file for file in source.rglob("*") if file.is_file()
    ))
    problem = written(attach_data(started(), str(source)), (
        "G: モデル 角度 -> 64", f"差: mse(G(角度), {whole})"
    ))
    assert problem["data"]["shapes"]["角度"]["shape"] == [1]
    arrays = exported(problem, tmp_path / "dataset")
    assert len(arrays["x"]) == len(arrays[BESIDE_NAME])
    assert set(arrays[BESIDE_NAME][:, 0] % 10) == {0}


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp932"])
@pytest.mark.parametrize("kind", ["image", "audio"])
def test_tables_saved_by_spreadsheets(
    tmp_path: Path, kind: str, encoding: str
) -> None:
    """
    表計算のソフトで保存した表 (BOM 付きの UTF-8 と cp932) を置いても, UTF-8 の表
    と同じ列を使え, 表の順とファイルの名前の順の違いにも同じように気付く
    """
    source = tmp_path / "data"
    if kind == "image":
        write_pictures(source, ("shots", "other"))
    else:
        write_sounds(source)
    files = sorted(file for file in source.rglob("*") if file.is_file())
    for index, file in enumerate(files):
        letters = f"音{chr(ord('あ') + index)}"
        files[index] = file.rename(file.with_name(letters + file.suffix))
    write_table(source, files[::-1])
    plain = attach_data(started(), str(source))["data"]["shapes"]
    assert plain["角度"]["shape"] == [1]
    assert plain["天気"]["jumps"]["by"] == "table"
    table = source / "metadata.csv"
    text = table.read_text("utf-8")
    table.write_bytes(text.encode(encoding))
    assert table.read_bytes() != text.encode("utf-8")
    assert attach_data(started(), str(source))["data"]["shapes"] == plain


@pytest.mark.parametrize(("goal", "size"), [
    ("target", "高さ"), ("label", "width")
])
def test_any_column_beside_flat_pictures(
    tmp_path: Path, goal: str, size: str
) -> None:
    """
    写真を 1 つのフォルダに並べて置いた表では, 正解やクラスや写真の幅と同じ名前
    の数の列も, 書いたままの名前で式に使え, 数がそのまま書き出される
    """
    source = write_pictures(tmp_path / "data", ("shots", "other"))
    root = source / "shots"
    files = sorted(root.iterdir())
    pd.DataFrame({
        "file_name": [file.name for file in files],
        goal: range(len(files)), size: [index * 3 for index in range(
            len(files)
        )]
    }).to_csv(root / "metadata.csv", index=False)
    problem = written(attach_data(started(), str(root)), (
        f"G: モデル image, {size} -> 1",
        f"差: mse(G(image, {size}), {goal})"
    ))
    shapes = problem["data"]["shapes"]
    assert list(shapes) == ["image", goal, size]
    assert all(shapes[name]["beside"] for name in (goal, size))
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert {texts[name] for name in (goal, size)} == {
        "データの画像と一緒に置いた表の列"
    }
    values = exported(problem, tmp_path / "dataset")[BESIDE_NAME]
    np.testing.assert_array_equal(values[:, 1], values[:, 0] * 3)


def test_used_columns_reach_the_dataset(
    pictures: Path, tmp_path: Path
) -> None:
    """
    式で使う列だけを数にして書き出し, 値の無い件は除く. 次にすることと設定のフ
    ァイルにも, 同じ列が出る
    """
    problem = written(attach_data(started(), str(pictures)), DRAWN)
    recipe = recipe_from(problem)["recipe"]
    assert recipe["materials"] == [{
        "name": BESIDE_NAME, "kind": "table", "columns": ["角度", "明るさ"]
    }]
    assert recipe["steps"] == [
        {"op": "filter_rows", "column": "明るさ", "compare": "notna"},
        {"op": "cast", "columns": ["角度", "明るさ"], "to": "float"}
    ]
    arrays = exported(problem, tmp_path / "dataset")
    angles, lights = arrays[BESIDE_NAME].T
    np.testing.assert_allclose(lights, angles / 40)
    assert len(angles) < ITEMS and angles.min() >= BLANKS * 10
    assert "入力データに、表の列 角度、明るさ を足してください。" in (
        next_steps(problem)[0]["text"]
    )
    make_project(problem, tmp_path / "project", accept_errors=True)
    config = (tmp_path / "project/configs/default/train.yaml").read_text(
        "utf-8"
    )
    assert f"    角度: {BESIDE_NAME}.角度\n" in config


def test_words_are_told_apart(pictures: Path) -> None:
    """
    種類に分けられない文字の列を式に書いたら, データにある文字の列だと伝える. 数
    を並べて書く案内は出さない
    """
    problem = written(attach_data(started(), str(pictures)), (
        "G: モデル 角度 -> 3 x 12 x 16", "差: mse(G(角度), image) + mean(メモ)"
    ))
    [message] = [item["message"] for item in check(problem)
                 if "compose.terms" in str(item["id"])]
    assert "メモ は、入れたデータの表の、文字の列です。" in message
    assert "3, 5, 8" not in message


def test_recipe_without_the_column_is_refused(pictures: Path) -> None:
    """
    データの分析で, 式で使う列を入力データから外したら, 選ぶ列の名前を伝える
    """
    problem = written(attach_data(started(), str(pictures)), DRAWN)
    recipe = recipe_from(problem)["recipe"]
    recipe["materials"][0]["columns"] = ["角度"]
    texts = "".join(item["message"] for item in
                    apply_recipe(problem, recipe)["conflicts"])
    assert "表の列「明るさ」を選んでください。" in texts
    assert "表の列「角度」" not in texts


@pytest.mark.parametrize(("folder", "place"), [
    ("poses", BESIDE_NAME), (BESIDE_NAME, f"{BESIDE_NAME}2")
])
def test_columns_stay_beside_pairs(
    tmp_path: Path, folder: str, place: str
) -> None:
    """
    組にした配列と表の列は, 一緒に使える. 表の列の名前が入力データの名前と同じでも, 組
    にした配列のフォルダの名前が表の列をまとめる入力データの名前と同じでも, 取り違えない

    Parameters
    ----------
    tmp_path: Path
        書くディレクトリ
    folder: str
        組にした配列のフォルダの名前
    place: str
        表の列をまとめた入力データの名前

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("shots", "other"))
    for file in (source / "other").iterdir():
        file.unlink()
    (source / "other").rmdir()
    write_arrays(source, folder, (3, 4))
    write_table(source, sorted((source / "shots").iterdir()))
    table = pd.read_csv(source / "metadata.csv").rename(columns={"角度": "x"})
    table.to_csv(source / "metadata.csv", index=False)
    problem = written(attach_data(started(), str(source)), (
        "G: モデル x -> 3 x 4", f"差: mse(G(x), {folder}) + mean(image)"
    ))
    arrays = exported(problem, tmp_path / "dataset")
    assert set(arrays) == {"x", folder, place}
    np.testing.assert_allclose(arrays[place][:, 0],
                               arrays[folder][:, 0, 0] * 10)
    assert "と、表の列 x を足してください。" in next_steps(problem)[0]["text"]

    # 設定と学習のコードも, 同じ名前で読む
    make_project(problem, tmp_path / "project", accept_errors=True)
    config = (tmp_path / "project/configs/default/train.yaml").read_text(
        "utf-8"
    )
    assert f"    x: {place}.x\n" in config
    assert f"    {folder}: {folder}\n" in config
    script = (tmp_path / "project/train.py").read_text("utf-8")
    assert f'parts.pop("{place}", None)' in script


def test_plain_pictures_are_unchanged(tmp_path: Path) -> None:
    """
    表の無い写真のフォルダでは, 書き出す学習のコードに表の列の行が入らない
    """
    source = write_pictures(tmp_path / "data", ("blur", "sharp"))
    problem = written(attach_data(started(), str(source)), (
        "G: モデル image -> 4", "差: mean(G(image)^2)"
    ))
    assert "materials" not in recipe_from(problem)["recipe"]
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project/train.py").read_text("utf-8")
    assert BESIDE_NAME not in script


@pytest.mark.parametrize("kind", ["image", "audio", "array", "single"])
def test_train_with_columns(tmp_path: Path, kind: str) -> None:
    """
    表の数の列を渡すモデルの学習が, 書き出したまま終わりまで通り, 小さくする値
    が半分より小さくなる. 正解の配列も, 1 件に 1 つの正解の列も使える
    """
    for module in TRAINING:
        pytest.importorskip(module)
    if kind == "image":
        source = write_pictures(tmp_path / "data", ("shots", "other"))
        texts = ("G: モデル image, 角度 -> 1",
                 "差: mean((G(image, 角度 / 100) - 角度 / 50)^2)")
    elif kind == "audio":
        source = write_sounds(tmp_path / "data")
        texts = ("G: モデル audio, 角度 -> 1",
                 "差: mean((G(audio, 角度 / 100) - 角度 / 50)^2)")
    else:
        source = write_arrays(tmp_path / "data", "inputs", (8, 8))
        texts = ("G: モデル array, 明るさ -> 1",
                 "差: mse(G(array, 明るさ), 角度 / 50)")
    files = sorted(file for file in source.rglob("*") if file.is_file())
    if kind == "array":
        write_arrays(source, "targets", (8, 8))
        texts = ("G: モデル array, 角度 -> target と同じ",
                 "差: mse(G(array, 角度 / 100), target)")
    write_table(source, files)
    problem = written(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies")
    ), texts)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=40", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [history] = (project / "outputs/compose").glob("*/*/history.csv")
    rows = history.read_text("utf-8").splitlines()
    losses = [float(row.split(",")[1]) for row in rows[1:]]
    assert losses[-1] < losses[0] * 0.5


@pytest.mark.parametrize(("kind", "name"), [
    ("image", "ファイル"), ("image", "image"), ("audio", "ファイル"),
    ("audio", "audio")
])
def test_listed_files_are_told(tmp_path: Path, kind: str, name: str) -> None:
    """
    画像か音声のファイルの名前が並ぶ列を式で使うと, 表をファイルと一緒に入れる
    やり方を伝え, そのとおりに置き直すと文が消えて, 画像か音声が書き出される
    """
    table = write_list(tmp_path / "data", kind)
    texts = tuple(text.format(name) for text in LISTED[kind])
    message, = told(written(attach_data(started(), str(table)), texts))
    what = {"image": "画像", "audio": "音声"}[kind]
    assert f"は、{what}のファイルの名前のようです。" in message
    assert "ファイルが手元にあり、" in message
    assert "表の名前を metadata.csv に、" in message
    assert "列 ファイル の名前を file_name に変えて、" in message
    assert f"式では、{what}は {kind}、" in message

    # 案内のとおりに置き直したフォルダ
    pd.read_csv(table).rename(columns={"ファイル": "file_name"}).to_csv(
        table.with_name("metadata.csv"), index=False
    )
    table.unlink()
    texts = tuple(text.format(kind) for text in LISTED[kind])
    problem = written(attach_data(started(), str(table.parent)), texts)
    assert told(problem) == []
    assert not [item for item in check(problem) if item["level"] == "error"
                and item["id"].startswith(f"{PART}.compose")]
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"][0].size == {"image": 3 * 12 * 16, "audio": 64}[kind]
    assert len(arrays["x"]) == len(arrays[BESIDE_NAME])


def test_unused_file_names_are_quiet(tmp_path: Path) -> None:
    """
    ファイルの名前が並ぶ列を使わない式では, 何も伝えない
    """
    table = write_list(tmp_path / "data", "image")
    problem = written(attach_data(started(), str(table)), (
        "G: モデル 角度 -> 1", "差: mse(G(角度 / 100), 角度 / 100)"
    ))
    assert told(problem) == []


def test_other_tables_are_saved_again(tmp_path: Path) -> None:
    """
    フォルダで読む表は CSV だけなので, ほかの形式の表では, 名前を変えるのでなく
    CSV で保存し直すように伝える
    """
    pytest.importorskip("pyarrow")
    table = write_list(tmp_path / "data", "image")
    other = table.with_suffix(".parquet")
    pd.read_csv(table).to_parquet(other)
    texts = tuple(text.format("ファイル") for text in LISTED["image"])
    message, = told(written(attach_data(started(), str(other)), texts))
    assert "表を metadata.csv という名前の CSV で保存し直し、列" in message
    assert "表の名前を metadata.csv に" not in message
