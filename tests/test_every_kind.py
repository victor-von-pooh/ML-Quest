"""
左右の写真と 3D の形のように, 同じ種類のファイルの組に, 種類の違うファイルも並ぶデータ
で, 読んでいないものと使い方を伝え, 式に名前を書くか, 写真から 3D の形を作る課題と答え
れば, 全てを 1 件にまとめて読んで, 学習と推論まで通せることを確認するテスト
"""
import csv
import importlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, make_project, new_problem, reread_data,
    stale_reading
)
from ml_quest.compose_cloud_drafts import Clouds, cloud_draft
from ml_quest.folder_pairs import EVERY_WAY, FOLDERS_OPTION, PAIR_WAY
from ml_quest.problem import get_value
from ml_quest.reread import OPTION_VALUES
from test_compose_images import TRAINING
from test_compose_training import export_dataset
from test_folder_pairs import NAMES, PART, ROLE, exported, messages, started
from test_mixed_pairs import write_picture, write_sound
from test_photo_clouds import asked, compose_of, write_solid

eda = pytest.importorskip("ml_eda")
pytestmark = pytest.mark.skipif(
    not hasattr(eda, "guess_every"),
    reason="種類の違うファイルも全て足す読み方の無い ML-EDA"
)

# 組の数と, 点の数
ITEMS, POINTS = 12, 64

# 置き方の名前から, 2 枚の写真と点群の場所と, 相手の式で使う名前. 表に書く置き方では,
# 名前がそろっていない
WAYS = {
    "folders": ("left/{0:03}.png", "right/{0:03}.png", "cloud/{0:03}.ply",
                "right", "cloud"),
    "endings": ("{0:03}_left.png", "{0:03}_right.png", "{0:03}.ply",
                "right", "pointcloud"),
    "items": ("s{0:03}/left.png", "s{0:03}/right.png", "s{0:03}/cloud.ply",
              "right", "cloud"),
    "table": ("{0:03}.png", "other/r{0:03}.png", "shapes/part{0:03}.ply",
              "second", "shape")
}


def write_views(root: Path, way: str = "folders", clouds: bool = True) -> Path:
    """
    左右の写真と点群の組を, 決めた置き方で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    way: str = "folders"
        置き方 (WAYS のキー)
    clouds: bool = True
        点群も書くか

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    *forms, second, third = WAYS[way]
    rows = [("file_name", second, third)]
    for index in range(ITEMS):
        left, right, cloud = [form.format(index) for form in forms]
        rows.append((left, right, cloud))
        for place in (left, right):
            write_picture(root / place, index, (16, 16))
        if clouds:
            write_solid(root / cloud, index, POINTS)
    if way == "table":
        with (root / "metadata.csv").open("w", newline="",
                                          encoding="utf-8") as file:
            csv.writer(file).writerows(rows)

    return root


@pytest.mark.parametrize("way", [*WAYS])
def test_every_file_is_read_for_shapes(tmp_path: Path, way: str) -> None:
    """
    写真から 3D の形を作る課題と答えてデータを入れるだけで, どの置き方でも, 2 枚の写
    真と点群が 1 件になり, 両方の写真を渡すモデルの例が入る
    """
    problem = asked(write_views(tmp_path / "data", way))
    second, cloud = WAYS[way][-2:]
    assert [*problem["data"]["shapes"]] == ["image", second, cloud]
    assert get_value(problem, "data.options.folders") == EVERY_WAY
    compose = compose_of(problem)
    assert compose == cloud_draft(Clouds(
        "image", cloud, ("image", second, cloud), (second,)
    ))
    assert f"F: モデル image, {second} -> {cloud} と同じ" in compose["names"]
    assert [item for item in check(problem) if item["level"] == "error"
            and ".compose." in item["id"]] == []
    assert "読んでいません" not in messages(problem)
    arrays = exported(problem, tmp_path / "dataset")
    assert [arrays[name].shape[1:] for name in ("x", second, cloud)] == [
        (3, 16, 16), (3, 16, 16), (POINTS, 3)
    ]


@pytest.mark.parametrize("way", [*WAYS])
def test_unread_clouds_are_told_from_the_start(
    tmp_path: Path, way: str
) -> None:
    """
    機械学習を使うとだけ答えてデータを入れたときから, 点群を読んでいないことと, 使い
    方が伝わる. 式で組み立てないほかの役割を選べば伝えない
    """
    source = str(write_views(tmp_path / "data", way))
    cloud = WAYS[way][-1]
    fresh = attach_data(answer(new_problem("形"), "ml.use", True), source)
    place = "表に場所を書いた" if way == "table" else "名前か番号が同じ"
    assert (
        f"{place}点群も {ITEMS} 件ありますが、読んでいません。画像どうしの組と点"
        f"群を一緒に使うなら、「式で組み立てる」を選び、{cloud} という名前を式に書"
        "いてから、データを読み直してください。"
    ) in messages(fresh)
    composed = attach_data(started(), source)
    assert f"使うなら、{cloud} という名前を式に書いて" in messages(composed)
    assert get_value(composed, "data.options.folders") != EVERY_WAY
    other = answer(fresh, ROLE, "predict")
    assert "読んでいません" not in messages(other)


def test_written_name_is_read_again(tmp_path: Path) -> None:
    """
    点群の名前を式に書くと読み直しを勧め, 読み直すと, 使えるデータの列も新しい読み方に
    そろう. 役割を選ぶ前に入れたデータでも同じ
    """
    source = str(write_views(tmp_path / "data"))
    fresh = attach_data(answer(new_problem("形"), "ml.use", True), source)
    line = "F: モデル image, right -> cloud と同じ"
    for problem in (attach_data(started(), source),
                    answer(fresh, ROLE, "compose")):
        written = answer(problem, NAMES, line)
        assert NAMES in stale_reading(written)
        again = reread_data(written)
        assert [*again["data"]["shapes"]] == ["image", "right", "cloud"]
        assert stale_reading(again) == []
        columns = get_value(again, "information.columns")
        assert columns[-2:] == ["right", "cloud"] and "label" not in columns
        assert "使えるデータの列が" not in messages(again)
        assert compose_of(again)["names"] == line


def test_shape_answered_later_is_read_again(tmp_path: Path) -> None:
    """
    データを入れた後で, 写真から 3D の形を作る課題と答えても, 読み直しを勧め, 読み直す
    と例が入る
    """
    problem = asked(write_views(tmp_path / "data"), shapes=None,
                    materials=None)
    assert compose_of(problem) == {} and stale_reading(problem) == []
    for key, value in {"materials": ["image", "points"],
                       "shapes": ["three_d"]}.items():
        problem = answer(problem, f"{PART}.{key}", value)
    assert stale_reading(problem) == [NAMES]
    again = reread_data(problem)
    assert "F: モデル image, right -> cloud と同じ" in (
        compose_of(again)["names"]
    )


def test_pictures_join_the_sounds(tmp_path: Path) -> None:
    """
    音声どうしの組に写真も並ぶデータでも, 写真の名前を式に書けば 3 つを一緒に使える
    """
    for index in range(ITEMS):
        write_picture(tmp_path / f"data/cam/{index:03}.png", index)
        for place in ("mic", "clean"):
            write_sound(tmp_path / f"data/{place}/{index:03}.wav", index)
    problem = attach_data(started(), str(tmp_path / "data"))
    assert [*problem["data"]["shapes"]] == ["audio", "clean"]
    assert "音声どうしの組と画像を一緒に使うなら、cam という名前を式に" in (
        messages(problem)
    )
    again = reread_data(answer(problem, NAMES, "H: モデル cam -> 4"))
    assert [*again["data"]["shapes"]] == ["audio", "clean", "cam"]


def test_other_pairs_stay(tmp_path: Path) -> None:
    """
    種類の違うファイルが無い左右の写真は, 今までどおり組として読み, 新しい記録は付かな
    い
    """
    source = write_views(tmp_path / "data", clouds=False)
    problem = attach_data(started(), str(source))
    assert get_value(problem, "data.options.folders") == PAIR_WAY
    record = get_value(problem, "data.reading.folders")
    assert {"more", "every"} & {*record} == set()
    assert "読んでいません" not in messages(problem)


def test_older_eda_stays_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    全て足す読み方の無い前の ML-EDA では, 左右の写真だけの組として読み, 止まらない
    """
    monkeypatch.delattr(eda, "guess_every")
    problem = asked(write_views(tmp_path / "data"))
    assert get_value(problem, "data.options.folders") == PAIR_WAY
    assert [*problem["data"]["shapes"]] == ["image", "right"]


def test_name_matches_eda() -> None:
    """
    全て足す読み方の値と画面の名前は, ML-EDA のものと同じ
    """
    assert EVERY_WAY == eda.EVERY_WAY
    assert OPTION_VALUES[FOLDERS_OPTION][EVERY_WAY] == eda.EVERY_NAME


def test_train_on_two_views_and_clouds(tmp_path: Path) -> None:
    """
    入れただけで入った例が, 書き出したまま学習の終わりまで通り, 新しい左右の写真だけを
    渡すと, 点の位置が返る
    """
    for module in (*TRAINING, "ml_inference"):
        pytest.importorskip(module)
    problem = asked(write_views(tmp_path / "data"))
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    result = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "どの件にも平均の画像を渡したとき" in result.stdout
    bundle, = (project / "outputs").glob("*/*/*/inference/1")
    for index in range(3):
        for place in ("left", "right"):
            write_picture(tmp_path / f"new/{place}/{index}.png", index,
                          (16, 16))
    predict = importlib.import_module("ml_inference").predict
    table = predict(bundle, tmp_path / "new")
    assert [*table["status"]] == ["ok"] * 3
    assert {np.asarray(value).reshape(-1, 3).shape
            for value in table["output"]} == {(POINTS, 3)}
