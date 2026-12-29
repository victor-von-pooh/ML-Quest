"""
写真や音声のフォルダに置いた表を読み込んでいないことを伝え, 伝えたとおりに直すと列
が式で使えることを確認するテスト
"""
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml_quest import attach_data, inspect_data
from ml_quest.loose_tables import MOST_TABLES, SEGMENTS_TABLE
from test_folder_pairs import (
    ITEMS, started, write_arrays, write_pictures, write_sounds
)

# フォルダの種類と, 文に出る件の呼び方
NOUNS = {"image": "画像", "audio": "音声", "array": "配列", "cloud": "点群"}


def write_files(root: Path, kind: str) -> list[str]:
    """
    件のファイルを 1 つのフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    kind: str
        種類 (NOUNS のキー)

    Returns
    ----------
    places: list[str]
        名前の順の, フォルダから見た場所
    """
    if kind == "image":
        write_pictures(root, ("shots", "other"))
        shutil.rmtree(root / "other")
    elif kind == "audio":
        write_sounds(root)
    elif kind == "array":
        write_arrays(root, "inputs", (8, 8))
    else:
        root.mkdir()
        for index in range(ITEMS):
            np.savetxt(root / f"{index:02}.xyz", np.random.default_rng(
                index
            ).normal(size=(64, 3)))
    places = [file.relative_to(root).as_posix()
              for file in sorted(root.rglob("*")) if file.is_file()]

    return places


def table_of(places: list[str], column: str = "写真",
             **others: Any) -> pd.DataFrame:
    """
    ファイルごとの角度を書いた表を作る関数

    Parameters
    ----------
    places: list[str]
        ファイルの場所
    column: str = "写真"
        場所の列の名前
    **others: Any
        足す列の名前と値

    Returns
    ----------
    table: pd.DataFrame
        表
    """
    table = pd.DataFrame({
        column: places, "角度": [index * 10 for index in range(len(places))]
    }).assign(**others)

    return table


def read(root: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """
    フォルダを入れて, 表のことを伝える文と, 式で使える列を返す関数

    Parameters
    ----------
    root: Path
        フォルダ

    Returns
    ----------
    found: tuple[list[tuple[str, str]], list[str]]
        重大度と文の組と, 1 件の形が分かっている名前
    """
    problem = attach_data(started(), str(root))
    texts = [(item["level"], item["message"])
             for item in inspect_data(problem)["findings"]
             if item["id"] == "data.source" and (
                 "読み込んでいません" in item["message"]
                 or "だけを読みました" in item["message"]
                 or "足していません" in item["message"])]

    return texts, list(problem["data"]["shapes"])


@pytest.mark.parametrize("kind", NOUNS)
def test_other_names_are_told(tmp_path: Path, kind: str) -> None:
    """
    metadata.csv でない名前の表を置くと, 表と列の実際の名前で直し方を伝え, そのとお
    りに直すと, 文が消えて列が式で使える
    """
    root = tmp_path / "data"
    table = table_of(write_files(root, kind))
    table.to_csv(root / "shots.csv", index=False)
    told, names = read(root)
    assert told == [("warning", (
        f"フォルダの中の表 shots.csv は、読み込んでいません。{NOUNS[kind]}ごとの"
        "値として使うなら、表の名前を metadata.csv に、列 写真 の名前を file_name "
        "に変えて、フォルダごと入れ直してください。"
    ))]
    assert "角度" not in names

    # 案内のとおりに直したフォルダ
    (root / "shots.csv").unlink()
    table.rename(columns={"写真": "file_name"}).to_csv(
        root / "metadata.csv", index=False
    )
    told, names = read(root)
    assert told == []
    assert "角度" in names


@pytest.mark.parametrize("kind", ["image", "cloud"])
def test_tables_without_places_are_told(tmp_path: Path, kind: str) -> None:
    """
    名前が metadata.csv でも, 場所の列の名前が違って読み込まれなければ, 変える列の
    名前を伝える
    """
    root = tmp_path / "data"
    table_of(write_files(root, kind)).to_csv(root / "metadata.csv",
                                             index=False)
    (level, text), = read(root)[0]
    assert level == "warning"
    assert "使うなら、列 写真 の名前を file_name に変えて、" in text


@pytest.mark.parametrize(("place", "column", "way"), [
    ("shots.csv", "file_name", "表の名前を metadata.csv に変えて、"),
    ("shots.tsv", "写真", "表を metadata.csv という名前のカンマ区切りの CSV で選んだ"
     "フォルダの直下に置き、列 写真 の名前を file_name に変えて、"),
    ("shots/shots.csv", "file_name",
     "表を metadata.csv という名前のカンマ区切りの CSV で選んだフォルダの直下に置き"
     "、")
])
def test_ways_depend_on_tables(
    tmp_path: Path, place: str, column: str, way: str
) -> None:
    """
    列の名前がもう合っている表では列に触れず, タブ区切りの表と下のフォルダの表では,
    CSV で直下に置くように伝える
    """
    root = tmp_path / "data"
    table_of(write_files(root, "image"), column).to_csv(
        root / place, index=False, sep="\t" if place.endswith("tsv") else ","
    )
    (_, text), = read(root)[0]
    assert text == (
        f"フォルダの中の表 {place} は、読み込んでいません。画像ごとの値として使う"
        f"なら、{way}フォルダごと入れ直してください。"
    )


def test_short_names_are_told(tmp_path: Path) -> None:
    """
    表にファイルの名前だけを書いてあるときは, フォルダから見た場所に直すことも伝える
    """
    root = tmp_path / "data"
    places = write_files(root, "image")
    table_of([Path(place).name for place in places]).to_csv(
        root / "shots.csv", index=False
    )
    (_, text), = read(root)[0]
    assert text.endswith(
        "列 file_name には、選んだフォルダから見た画像の場所 (例: "
        f"{places[0]}) を書きます。"
    )


@pytest.mark.parametrize(("columns", "told"), [
    (("温度", "湿度"), ""), (("温度", "番号"), "番号"),
    (("番号", "名前"), "名前")
])
def test_numbers_are_not_mistaken_for_files(
    tmp_path: Path, columns: tuple, told: str
) -> None:
    """
    写真の名前が番号だけのとき, たまたま番号に当たる値の列を場所の列とみなさない. 1
    枚に 1 つずつの番号の列はみなし, ファイルの名前の列があればそちらを選ぶ
    """
    root = tmp_path / "data"
    for index, place in enumerate(write_files(root, "image"), 1):
        (root / place).rename(root / f"{index}.png")
    (root / "shots").rmdir()
    values = {
        "温度": [index % 4 + 1 for index in range(ITEMS)],
        "湿度": [index * 7 % 30 + 40 for index in range(ITEMS)],
        "番号": list(range(1, ITEMS + 1)),
        "名前": [f"{index}.png" for index in range(1, ITEMS + 1)]
    }
    pd.DataFrame({name: values[name] for name in columns}).to_csv(
        root / "log.csv", index=False
    )
    (level, text), = read(root)[0]
    assert level == ("warning" if told else "info")
    if told:
        assert f"列 {told} の名前を file_name に変えて、" in text
    else:
        assert "どの画像の行かを書いた列 file_name (例: " in text


@pytest.mark.parametrize("parts", [("train", "test"), ("train",)])
def test_places_from_inner_folders(tmp_path: Path, parts: tuple) -> None:
    """
    下のフォルダの表に, そのフォルダから見た場所を書いてあれば, 直下の 1 つの表に移
    し, 選んだフォルダから見た場所に直すように伝える. そのとおりに直すと列を使え,
    元の表を残していても何も伝えない
    """
    root = tmp_path / "data"
    write_pictures(root, ("train", "test"))
    tables = []
    for part in parts:
        names = [file.name for file in sorted((root / part).iterdir())]
        tables.append(table_of(names, "file_name"))
        tables[-1].to_csv(root / part / "metadata.csv", index=False)
        tables[-1]["file_name"] = f"{part}/" + tables[-1]["file_name"]
    first = sorted(root.rglob("*.png"))[0].relative_to(root).as_posix()
    shown = "、".join(f"{part}/metadata.csv" for part in sorted(parts))
    way = "1 つの表にまとめて metadata.csv" if len(parts) > 1 else (
        "表を metadata.csv"
    )
    assert read(root)[0] == [("warning", (
        f"フォルダの中の表 {shown} は、読み込んでいません。画像ごとの値として使う"
        f"なら、{way} という名前のカンマ区切りの CSV で選んだフォルダの直下に置き、"
        "フォルダごと入れ直してください。列 file_name には、選んだフォルダから見た"
        "画像の場所 "
        f"(例: {first}) を書きます。"
    ))]
    pd.concat(tables).to_csv(root / "metadata.csv", index=False)
    told, names = read(root)
    assert told == []
    assert "角度" in names


def test_other_columns_of_label_tables(tmp_path: Path) -> None:
    """
    ラベルの列だけを読んだ表では, 読まなかった列の名前と直し方を伝え, そのとおりに直
    すと使える. ほかの列が無ければ何も伝えない
    """
    root = tmp_path / "data"
    places = write_files(root, "image")
    table = table_of(places, label=["a", "b"] * (len(places) // 2))
    table.to_csv(root / "labels.csv", index=False)
    assert read(root)[0] == [("info", (
        "表 labels.csv からは、列 label だけを読みました。ほかの列 (角度) も使うな"
        "ら、表の名前を metadata.csv に、列 写真 の名前を file_name に変えて、フォ"
        "ルダごと入れ直してください。"
    ))]
    table.drop(columns="角度").to_csv(root / "labels.csv", index=False)
    assert read(root)[0] == []
    (root / "labels.csv").unlink()
    table.rename(columns={"写真": "file_name"}).to_csv(
        root / "metadata.csv", index=False
    )
    told, names = read(root)
    assert told == []
    assert {"label", "角度"} <= set(names)


def test_unmatched_tables_are_told_softly(tmp_path: Path) -> None:
    """
    ファイルの場所の列が無い表と, 中を読まない Excel の表では, 画像ごとの値の表であ
    る場合の直し方を伝える
    """
    root = tmp_path / "data"
    places = write_files(root, "image")
    table = table_of(places).drop(columns="写真")
    table.to_csv(root / "angles.csv", index=False)
    (root / "memo.xlsx").write_bytes(b"")
    assert read(root)[0] == [("info", (
        "フォルダの中の表 angles.csv、memo.xlsx は、読み込んでいません。画像ごとの"
        "値を書いた表なら、どの画像の行かを書いた列 file_name (例: "
        f"{places[0]}) を付け、metadata.csv という名前のカンマ区切りの CSV で選んだ"
        "フォルダの直下に置いて、フォルダごと入れ直してください。"
    ))]

    # セミコロンで区切った表は, 名前と列が合っていても読まれない
    (root / "angles.csv").unlink()
    (root / "memo.xlsx").unlink()
    table_of(places, "file_name").to_csv(root / "metadata.csv", index=False,
                                         sep=";")
    (_, text), = read(root)[0]
    assert "metadata.csv という名前のカンマ区切りの CSV で" in text

    # metadata.csv を読んだときは, 関わりの分からない表のことは伝えない
    table.to_csv(root / "angles.csv", index=False)
    table_of(places, "file_name").to_csv(root / "metadata.csv", index=False)
    assert read(root)[0] == []


def test_several_tables_become_one(tmp_path: Path) -> None:
    """
    表が 2 つあれば 1 つにまとめるように, metadata.csv を読んでいれば, その表に列を
    移すように伝える
    """
    root = tmp_path / "data"
    places = write_files(root, "image")
    for name in ("a.csv", "b.csv"):
        table_of(places).to_csv(root / name, index=False)
    (_, text), = read(root)[0]
    assert "表 a.csv、b.csv は、" in text
    assert ("1 つの表にまとめて metadata.csv という名前のカンマ区切りの CSV で"
            in text)
    table_of(places, "file_name").rename(columns={"角度": "高さ"}).to_csv(
        root / "metadata.csv", index=False
    )
    (_, text), = read(root)[0]
    assert "使うなら、使う列を metadata.csv に移して、フォルダごと" in text


def test_unread_tables_give_reasons(tmp_path: Path) -> None:
    """
    ラベルの列もある metadata.csv を読めなかったときは, 読めなかった理由を伝える
    """
    root = tmp_path / "data"
    places = write_files(root, "image")
    table = table_of(places, "file_name", label="a")
    pd.concat([table, table]).to_csv(root / "metadata.csv", index=False)
    (level, text), = read(root)[0]
    assert level == "warning"
    assert "同じ画像の行が 2 つ以上あります" in text


def test_tables_of_items_are_quiet(tmp_path: Path) -> None:
    """
    件と同じ名前の表と, 件ごとにあるほど多い表では, 何も伝えない
    """
    root = tmp_path / "data"
    places = write_files(root, "image")
    for place in places[:2]:
        (root / place).with_suffix(".csv").write_text("時刻,値\n0,1\n")
    assert read(root)[0] == []
    for index in range(MOST_TABLES + 1):
        (root / f"log{index}.csv").write_text("時刻,値\n0,1\n")
    assert read(root)[0] == []


def test_segments_are_quiet(tmp_path: Path) -> None:
    """
    音声の区間の表は, ML-EDA が別の決まりで読むので, 何も伝えない
    """
    segments = pytest.importorskip("ml_eda.segments")
    assert SEGMENTS_TABLE == segments.SEGMENTS_TABLE
    root = tmp_path / "data"
    places = write_files(root, "audio")
    pd.DataFrame({
        "file_name": places, "start": 0.0, "end": 0.001, "label": "a"
    }).to_csv(root / SEGMENTS_TABLE, index=False)
    assert read(root)[0] == []
