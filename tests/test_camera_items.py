"""
写真とカメラの位置のフォルダを, 役割「式で組み立てる」で写真 1 枚ずつ読み, デー
タに書いてある分け方で書き出すことを確認するテスト (学習は
test_compose_training.py)
"""

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, PART, composed
from ml_quest import (
    answer, answer_version, apply_recipe, attach_data, check, get_value,
    inspect_data, make_project, new_problem, recipe_from, reread_data,
    stale_reading
)
from ml_quest.given_split import given_split

# カメラの位置から写真を描く式
VIEW = ("F: モデル camera_pose -> image と同じ",
        "色の差: mse(F(camera_pose), image)", "")

# 写真 1 枚を 1 件とした読み方と, 場面を 1 件とした読み方の名前
PHOTOS, CAPTURE = "image_folder", "capture"

# 分け方の列に書ける値と, 分割の名前
NAMES = {"train": "train", "training": "train", "val": "valid",
         "valid": "valid", "test": "test"}


def write_scene(
    root: Path, splits: Optional[dict[str, int]] = None, depth: bool = False,
    photos: bool = True
) -> Path:
    """
    写真と, カメラの位置を書いた transforms.json の形のファイルを書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    splits: Optional[dict[str, int]] = None
        分割ごとにファイルを分けるときの, ファイルの名前の後ろと枚数 (None なら
        12 枚を 1 つのファイルに書く)
    depth: bool = False
        深度の画像も書くか
    photos: bool = True
        写真を書くか (書かなければ, 位置のファイルだけ)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    numbers = np.random.default_rng(0)
    lens = {"fl_x": 20, "fl_y": 20, "cx": 8, "cy": 8, "w": 16, "h": 16}
    for split, count in (splits or {"": 12}).items():
        frames = []
        for index in range(count):
            place = f"{split or 'images'}/{index:03}.png"
            pose = np.eye(4)
            pose[:3, 3] = numbers.normal(size=3)
            frame = {"file_path": place, "transform_matrix": pose.tolist()}
            pixels = {place: numbers.integers(0, 255, (16, 16, 3), "uint8")}
            if depth:
                frame["depth_file_path"] = f"depth/{index:03}.png"
                pixels[frame["depth_file_path"]] = numbers.integers(
                    500, 3000, (16, 16), "uint16"
                )
            for name, values in pixels.items() if photos else ():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                image_module.fromarray(values).save(root / name)
            frames.append(frame)
        root.mkdir(parents=True, exist_ok=True)
        name = f"transforms{'_' if split else ''}{split}.json"
        (root / name).write_text(json.dumps({**lens, "frames": frames}))

    return root


def view_problem(
    monkeypatch: pytest.MonkeyPatch, root: Path, source: Path,
    texts: tuple[str, str, str] = VIEW
) -> dict:
    """
    カメラの位置から写真を描く式を書いた問題の設定を作る関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    root: Path
        データをコピーする場所
    source: Path
        手元のデータ
    texts: tuple[str, str, str] = VIEW
        3 つの欄の答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    monkeypatch.setitem(FORMULAS, "view", texts)
    problem = composed("view", source, root / "copies")

    return problem


def export_rows(problem: dict, place: Path) -> dict[str, int]:
    """
    レシピの下書きのままデータセットを書き出し, 分割ごとの件数を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    place: Path
        書き出す場所

    Returns
    ----------
    rows: dict[str, int]
        分割の名前から件数
    """
    eda = pytest.importorskip("ml_eda")
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    info = eda.export_dataset(data, start["recipe"], place)
    rows = {name: item["rows"] for name, item in info["splits"].items()}

    return rows


def errors(problem: dict) -> list[str]:
    """
    式の問いの直す所の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    texts: list[str]
        文
    """
    texts = [item["message"] for item in check(problem)
             if item["level"] == "error" and ".compose." in item["id"]]

    return texts


def test_photos_are_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    式で組み立てる課題では, transforms.json のフォルダを写真 1 枚ずつ読み, 写真
    もカメラの位置も式で使えて, そのまま書き出せる
    """
    source = write_scene(tmp_path / "scene")
    problem = view_problem(monkeypatch, tmp_path, source)
    assert problem["data"]["loader"] == PHOTOS
    assert {name: trait["shape"] for name, trait
            in problem["data"]["shapes"].items()} == {
        "image": [3, 16, 16], "camera_pose": [3, 4], "camera_intrinsics": [4]
    }
    assert errors(problem) == []
    start = recipe_from(problem)
    assert start["load"]["loader"] == PHOTOS
    assert start["recipe"]["split"]["method"] == "random"
    assert start["recipe"]["steps"] == []
    assert sum(export_rows(problem, tmp_path / "dataset").values()) == 12

    # 向きの決まりは, 式を書くのに要るので, 問題の設定の画面でも伝える
    texts = [item["message"] for item in inspect_data(problem)["findings"]]
    assert any("camera-to-world" in text for text in texts)


@pytest.mark.parametrize("role", [None, "predict", "generate"])
def test_capture_stays_for_other_roles(
    tmp_path: Path, role: Optional[str]
) -> None:
    """
    式で組み立てない課題では, 今までどおり場面を 1 件として読む
    """
    pytest.importorskip("ml_eda")
    problem = answer(new_problem("試し"), "ml.use", True)
    if role is not None:
        problem = answer(problem, f"{PART}.role", role)
    read = attach_data(problem, str(write_scene(tmp_path / "scene")))
    assert read["data"]["loader"] == CAPTURE
    assert read["data"].get("shapes") is None
    assert stale_reading(read) == []
    texts = [item["message"] for item in inspect_data(read)["findings"]]
    assert not any("camera-to-world" in text for text in texts)


def test_role_can_come_later(tmp_path: Path) -> None:
    """
    データを入れた後に式で組み立てると答えても, 読み直すと, 答えてから入れたの
    と同じ読み方になる. ほかの役割に変えると, 場面を 1 件とした読み方に戻る
    """
    pytest.importorskip("ml_eda")
    source = str(write_scene(tmp_path / "scene"))
    start = answer(new_problem("試し"), "ml.use", True)
    key = f"{PART}.role"
    later = attach_data(answer(start, key, "compose"), source)
    early = attach_data(start, source, options={"min_confidence": 100})
    early = answer(early, key, "compose")
    assert stale_reading(early) == [key]
    assert "入れ直してください" in "".join(
        item["message"] for item in inspect_data(early)["findings"]
    )
    again = reread_data(early)
    assert "入れ直してください" not in "".join(
        item["message"] for item in inspect_data(again)["findings"]
    )
    assert again["data"] == later["data"]
    assert again["information"] == later["information"]
    assert stale_reading(again) == []
    assert answer_version(again) == answer_version(later)

    # 読み方の記録が無い前の問題の設定も, 1 度だけ読み直す
    early["data"].pop("reading")
    assert key in stale_reading(early)
    assert stale_reading(reread_data(early)) == []

    other = answer(again, key, "generate")
    assert stale_reading(other) == [key]
    back = reread_data(other)
    assert back["data"]["loader"] == CAPTURE
    assert back["data"].get("shapes") is None
    assert stale_reading(back) == []


def test_reading_is_not_repeated(tmp_path: Path) -> None:
    """
    写真の無い撮影と, 写真を集めただけのフォルダでは, 式で組み立てると答えても
    読み直しを求め続けない
    """
    pytest.importorskip("ml_eda")
    start = answer(answer(new_problem("試し"), "ml.use", True),
                   f"{PART}.role", "compose")
    lone = attach_data(start, str(write_scene(tmp_path / "lone",
                                              photos=False)))
    assert lone["data"]["loader"] == CAPTURE
    assert stale_reading(lone) == []
    plain = write_scene(tmp_path / "plain")
    (plain / "transforms.json").unlink()
    photos = attach_data(start, str(plain))
    assert photos["data"]["loader"] == PHOTOS
    assert stale_reading(photos) == []
    assert stale_reading(answer(photos, f"{PART}.role", "generate")) == []


@pytest.mark.parametrize("texts", [
    VIEW, ("E: モデル image -> 4\nG: モデル 4 -> image と同じ",
           "差: mse(G(E(image)), image)", "")
])
def test_depth_images_are_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texts: tuple
) -> None:
    """
    深度つきの撮影では, 位置の無い深度の画像を除いた写真の形を使い, 書き出しで
    も除いて, 除くことを伝える
    """
    source = write_scene(tmp_path / "scene", depth=True)
    problem = view_problem(monkeypatch, tmp_path, source, texts)
    assert problem["data"]["shapes"]["image"] == {
        "shape": [3, 16, 16], "whole": ["camera_pose"]
    }
    assert errors(problem) == []
    start = recipe_from(problem)
    assert start["recipe"]["steps"] == [
        {"op": "filter_rows", "column": "camera_pose", "compare": "notna"}
    ]
    assert "「camera_pose」の値が無い件は" in "".join(start["notes"])
    assert sum(export_rows(problem, tmp_path / "dataset").values()) == 12


@pytest.mark.parametrize("splits, rows", [
    ({"train": 7, "val": 2, "test": 5}, {"train": 7, "valid": 2, "test": 5}),
    ({"train": 7, "val": 2}, {"train": 7, "valid": 2, "test": 0}),
    ({"train": 7, "test": 5}, {"train": 7, "valid": 0, "test": 5}),
])
def test_written_split_is_drafted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, splits: dict, rows: dict
) -> None:
    """
    データに書いてある分け方は, レシピの下書きと書き出しで, そのまま使う. 検証
    用が無ければ, 学習用から分けることを伝え, 学習のコードもそうする
    """
    source = write_scene(tmp_path / "scene", splits)
    problem = view_problem(monkeypatch, tmp_path, source)
    counts = {name: count for name, count in rows.items() if count}
    assert problem["data"]["split"] == {"column": "camera_split",
                                        "counts": counts}
    start = recipe_from(problem)
    assert start["recipe"]["split"] == {"method": "given",
                                        "column": "camera_split"}
    notes = "".join(start["notes"])
    assert "書いてある分け方 (学習用 7 件、" in notes
    exported = export_rows(problem, tmp_path / "dataset")
    assert {name: exported.get(name, 0) for name in rows} == rows

    project = tmp_path / "project"
    make_project(problem, project)
    held = "val" not in splits
    for text, words in (
        (notes, "検証用が無いので"),
        ((project / "README.md").read_text("utf-8"), "検証用が無いので"),
        ((project / "train.py").read_text("utf-8"), "torch.randperm("),
    ):
        assert (words in text) is held
    assert "列「camera_split」に書いてある分け方のとおりに" in (
        project / "README.md"
    ).read_text("utf-8")

    # 下書きのまま戻すと, 直す所が無く, 分け方の記録は答えのバージョンを変えな
    # い
    assert apply_recipe(problem, start["recipe"])["conflicts"] == []
    kept = answer_version(problem)
    problem["data"].pop("split")
    assert answer_version(problem) == kept


def test_split_column_of_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    表の列に書いてある分け方も使う. 分け方の無い行は除き, 分け方の列は学習に渡
    さない. モデルの無い課題では, 全ての行を使うので分けない
    """
    eda = pytest.importorskip("ml_eda")
    path = tmp_path / "table.csv"
    pd.DataFrame({
        "a": np.arange(12.0), "b": np.arange(12.0) * 2,
        "subset": ["Train"] * 6 + ["val"] * 3 + ["test"] * 2 + [None]
    }).to_csv(path, index=False)
    problem = view_problem(monkeypatch, tmp_path, path, (
        "F: モデル a -> b と同じ", "差: mse(F(a), b)", ""
    ))
    assert problem["data"]["split"] == {
        "column": "subset", "counts": {"train": 6, "valid": 3, "test": 2},
        "lacking": True
    }
    assert export_rows(problem, tmp_path / "dataset") == {
        "train": 6, "valid": 3, "test": 2
    }
    frames = eda.load_dataset(tmp_path / "dataset").frames
    assert set(frames["train"].columns) == {"a", "b"}

    whole = view_problem(monkeypatch, tmp_path, path, (
        "p: 求める 1", "差: mean((a - p)^2)", ""
    ))
    assert recipe_from(whole)["recipe"]["split"] == {"method": "none"}


@pytest.mark.parametrize("columns", [
    # 分割の名前でない値, 学習用だけ, 数, 分け方の列が 2 つ, 学習用が無い
    {"split": ["train", "val", "other"]}, {"split": ["train"] * 3},
    {"split": [1, 2, 3]}, {"split": [None] * 3},
    {"split": ["train", "val", "test"], "fold": ["test", "train", "train"]},
    {"split": ["val", "test", "test"]}, {},
])
def test_unclear_split_is_not_used(columns: dict[str, Any]) -> None:
    """
    分け方と言い切れない列は使わない
    """
    class Read:
        """ML-EDA の Data の代わり"""
        source: dict = {}
        frame = pd.DataFrame({"a": range(3), **columns})

    assert given_split(Read(), NAMES) is None


def test_group_is_not_asked_for_written_split(tmp_path: Path) -> None:
    """
    列の予測でも, 分け方の列を, 同じ相手の行をまとめる列とは取り違えない
    """
    pytest.importorskip("ml_eda")
    path = tmp_path / "table.csv"
    pd.DataFrame({"a": range(9), "b": range(9),
                  "split": ["train", "val", "test"] * 3}
                 ).to_csv(path, index=False)
    problem = answer(new_problem("試し"), "ml.use", True)
    for key, value in (("role", "predict"), ("target.kind", "column"),
                       ("task", "regression"), ("target.column", "b")):
        problem = answer(problem, f"{PART}.{key}", value)
    problem = attach_data(problem, str(path))
    result = apply_recipe(problem, {
        "format_version": 1, "target": "b", "task": "regression", "steps": [
            {"op": "drop_columns", "columns": ["split"]}
        ], "split": {"method": "given", "column": "split"}
    })
    assert not [item for item in result["conflicts"]
                if item["id"] == f"{PART}.group_column"]
    assert get_value(result["problem"], "data.recipe.split.method") == "given"
