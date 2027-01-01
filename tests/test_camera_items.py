"""
写真とカメラの位置のフォルダを, 役割「式で組み立てる」で写真 1 枚ずつ読み, デー
タに書いてある分け方で書き出すことを確認するテスト (学習は
test_compose_training.py)
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import (
    answer, answer_version, apply_recipe, attach_data, check, get_value,
    inspect_data, make_project, new_problem, recipe_from, reread_data,
    stale_message, stale_reading
)
from ml_quest.given_split import given_split, unused_text
from ml_quest.questions import PART

# カメラの位置から写真を描く式
VIEW = ("F: モデル camera_pose -> image と同じ",
        "色の差: mse(F(camera_pose), image)", "")

# 写真だけを使う式
REDRAW = ("E: モデル image -> 4\nG: モデル 4 -> image と同じ",
          "差: mse(G(E(image)), image)", "")

# 写真 1 枚を 1 件とした読み方と, 場面を 1 件とした読み方の名前
PHOTOS, CAPTURE = "image_folder", "capture"

# 分け方の列に書ける値と, 分割の名前
NAMES = {"train": "train", "training": "train", "val": "valid",
         "valid": "valid", "test": "test", "学習": "train",
         "検証": "valid"}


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


def read_table(columns: dict[str, Any]) -> SimpleNamespace:
    """
    ML-EDA の Data の代わりに, 表だけを持つものを作る関数

    Parameters
    ----------
    columns: dict[str, Any]
        足す列の名前から値

    Returns
    ----------
    data: SimpleNamespace
        frame (3 行の表) と source (空)
    """
    data = SimpleNamespace(
        source={}, frame=pd.DataFrame({"a": range(3), **columns})
    )

    return data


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
    と同じ読み方になる. ほかの役割に変えると, 場面を 1 件とした読み方に戻る.
    読み直すまでは, レシピの下書きと学習のプロジェクトを作らない
    """
    pytest.importorskip("ml_eda")
    source = str(write_scene(tmp_path / "scene"))
    start = answer(new_problem("試し"), "ml.use", True)
    key = f"{PART}.role"
    later = attach_data(answer(start, key, "compose"), source)
    early = attach_data(start, source, options={"min_confidence": 100})
    early = answer(early, key, "compose")
    assert stale_reading(early) == [key]
    assert "どのテンプレートから始めますか" in stale_message(early)
    assert "入れ直してください" in "".join(
        item["message"] for item in inspect_data(early)["findings"]
    )
    again = reread_data(early)
    assert "入れ直してください" not in "".join(
        item["message"] for item in inspect_data(again)["findings"]
    )
    assert again["data"] == later["data"]
    assert again["information"] == later["information"]
    assert stale_reading(again) == [] and stale_message(again) is None
    assert answer_version(again) == answer_version(later)

    # 読み方の記録が無い前の問題の設定も, 1 度だけ読み直す
    early["data"].pop("reading")
    assert key in stale_reading(early)
    assert stale_reading(reread_data(early)) == []

    other = answer(again, key, "generate")
    assert stale_reading(other) == [key]
    again_text = "1 回の撮影を 1 件として読み直します"
    assert again_text in "".join(
        item["message"] for item in inspect_data(other)["findings"]
    )
    back = reread_data(other)
    assert again_text not in "".join(
        item["message"] for item in inspect_data(back)["findings"]
    )
    assert back["data"]["loader"] == CAPTURE
    assert back["data"].get("shapes") is None
    assert stale_reading(back) == []

    # 機械学習を使わないと答えれば, 役割の問いが無いので読み直さない
    assert stale_reading(answer(again, "ml.use", False)) == []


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


@pytest.mark.parametrize("texts, used", [
    (VIEW, ["camera_pose"]), (REDRAW, []),
    (("D: モデル image -> depth と同じ",
      "差: sum((depth > 0) * abs(D(image) - depth)) / count(depth > 0)", ""),
     ["depth"])
])
def test_depth_images_are_partners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texts: tuple,
    used: list[str]
) -> None:
    """
    transforms.json に場所を書いた深度の画像は, 件に数えず, 写真の組の相手として
    式で使える
    """
    source = write_scene(tmp_path / "scene", depth=True)
    problem = view_problem(monkeypatch, tmp_path, source, texts)
    shapes = problem["data"]["shapes"]
    assert shapes["image"] == {"shape": [3, 16, 16]}
    assert shapes["depth"]["shape"] == [1, 16, 16]
    assert "label" not in shapes
    assert errors(problem) == []
    recipe = recipe_from(problem)["recipe"]
    assert recipe["steps"] == []
    assert [item["name"] for item in recipe.get("materials", [])] == used
    assert sum(export_rows(problem, tmp_path / "dataset").values()) == 12
    texts = [item["message"] for item in inspect_data(problem)["findings"]]
    assert not any("カメラの位置がありません" in text
                   or "1 つずつ別のデータ" in text for text in texts)


@pytest.mark.parametrize("texts", [VIEW, REDRAW])
@pytest.mark.parametrize("listed", [False, True])
def test_images_without_pose_are_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texts: tuple,
    listed: bool
) -> None:
    """
    transforms.json に場所を書いていない画像のフォルダや, 大きさの違う写真が並ぶ撮
    影では, 位置の無い画像を除いた写真の形を使い, 書き出しでも除いて, 除くことを伝
    える. 深度の無い写真は, 式で深度を使わなければ除かない
    """
    source = write_scene(tmp_path / "scene", depth=True)
    file = source / "transforms.json"
    content = json.loads(file.read_text())
    for frame in content["frames"][3 if listed else 0:]:
        del frame["depth_file_path"]
    if listed:
        image_module = pytest.importorskip("PIL.Image")
        image_module.new("RGB", (8, 8)).save(source / "images" / "more.png")
    else:
        # 深度の名前のフォルダなら, 写真との組として読む
        (source / "depth").rename(source / "extra")
    file.write_text(json.dumps(content))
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


def test_unlisted_depth_is_paired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    transforms.json に深度の場所を書いていなくても, 深度の名前のフォルダに置いてあ
    れば写真と組にして式で使え, 除く件が無い
    """
    source = write_scene(tmp_path / "scene", depth=True)
    file = source / "transforms.json"
    content = json.loads(file.read_text())
    for frame in content["frames"]:
        del frame["depth_file_path"]
    file.write_text(json.dumps(content))
    problem = view_problem(monkeypatch, tmp_path, source)
    shapes = problem["data"]["shapes"]
    assert problem["data"]["options"] == {"folders": "pair"}
    assert shapes["image"]["shape"] == [3, 16, 16]
    assert "whole" not in shapes["image"]
    assert shapes["depth"]["kind"] == "image"
    assert errors(problem) == []
    assert recipe_from(problem)["recipe"]["steps"] == []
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


@pytest.mark.parametrize("words", [
    ("Train", "val", "test"), ("学習", "検証", "テスト")
])
def test_split_column_of_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, words: tuple[str, ...]
) -> None:
    """
    表の列に書いてある分け方も, 日本語で書いてあっても使う. 分け方の無い行は除
    き, 分け方の列は学習に渡さない. モデルの無い課題では, 全ての行を使うので分け
    ない
    """
    train, valid, held = words
    eda = pytest.importorskip("ml_eda")
    path = tmp_path / "table.csv"
    pd.DataFrame({
        "a": np.arange(12.0), "b": np.arange(12.0) * 2,
        "subset": [train] * 6 + [valid] * 3 + [held] * 2 + [None]
    }).to_csv(path, index=False)
    problem = view_problem(monkeypatch, tmp_path, path, (
        "F: モデル a -> b と同じ", "差: mse(F(a), b)", ""
    ))
    assert problem["data"]["split"] == {
        "column": "subset", "counts": {"train": 6, "valid": 3, "test": 2},
        "lacking": True
    }
    told = [item["message"] for item in inspect_data(problem)["findings"]]
    told += recipe_from(problem)["notes"]
    assert problem["data"].get("unused_split") is None
    assert not any("決められない" in text for text in told)
    assert export_rows(problem, tmp_path / "dataset") == {
        "train": 6, "valid": 3, "test": 2
    }
    frames = eda.load_dataset(tmp_path / "dataset").frames
    assert set(frames["train"].columns) == {"a", "b"}

    whole = view_problem(monkeypatch, tmp_path, path, (
        "p: 求める 1", "差: mean((a - p)^2)", ""
    ))
    assert recipe_from(whole)["recipe"]["split"] == {"method": "none"}


@pytest.mark.parametrize("columns, unused, words", [
    # どの分割か決められない値. 分け方の列が 2 つ
    ({"split": ["train", "val", "other"]},
     {"column": "split", "values": ["other"]}, "列「split」に分け方が.*「other」を"),
    ({"split": ["train", "holdout", None]},
     {"column": "split", "values": ["holdout"]}, "「holdout」を学習用"),
    ({"split": ["other", "test", "train"]},
     {"column": "split", "values": ["other"]}, "無作為に分けます"),
    ({"split": ["train", "eval", " "]},
     {"column": "split", "values": ["eval", " "]}, "「eval」、空白だけの値を"),
    ({"part": ["学習", "評価", "検証"]},
     {"column": "part", "values": ["評価"]}, "「評価」を学習用"),
    ({"split": ["train", "val", "test"], "fold": ["test", "train", "train"]},
     {"columns": ["split", "fold"]}, "2 つあり \\(「split」「fold」\\)"),
    # 分け方の列でないもの. 学習用だけ, 学習用が無い
    ({"kind": ["train", "bus", "car"]}, None, ""),
    ({"split": ["train"] * 3}, None, ""), ({"split": [1, 2, 3]}, None, ""),
    ({"split": [None] * 3}, None, ""),
    ({"split": ["val", "test", "test"]}, None, ""), ({}, None, ""),
])
def test_unclear_split_is_told(
    columns: dict[str, Any], unused: Optional[dict], words: str
) -> None:
    """
    分け方と言い切れない列は使わず, 分け方のようなら, 使えない理由を伝える
    """
    found = given_split(read_table(columns), NAMES)
    assert found == {"split": None, "unused_split": unused}
    if unused is not None:
        assert re.search(words, unused_text(unused))


def test_same_split_twice() -> None:
    """
    書き方だけが違う分け方の列が 2 つあれば, 先の列を使う
    """
    found = given_split(read_table({
        "split": ["train", "val", "test"], "Set": ["Training", "valid", "TEST"]
    }), NAMES)
    assert found["split"]["column"] == "split"
    assert found["unused_split"] is None


@pytest.mark.parametrize("splits, unread", [
    ({"train": 8, "holdout": 4}, ["transforms_holdout.json"]),
    ({"train": 7, "test": 3, "eval": 2}, ["transforms_eval.json"]),
    # 場面ごとのファイルで, 分け方ではない
    ({"kitchen": 6, "garden": 6}, None),
])
def test_unread_split_files_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, splits: dict,
    unread: Optional[list[str]]
) -> None:
    """
    どの分割か分からないファイルの写真は, ほかの写真と一緒に無作為に分けること
    を, データを入れた画面とレシピの下書きで伝える
    """
    source = write_scene(tmp_path / "scene", splits)
    problem = view_problem(monkeypatch, tmp_path, source)
    start = recipe_from(problem)
    assert start["recipe"]["split"]["method"] == "random"
    assert get_value(problem, "data.split") is None
    unused = get_value(problem, "data.unused_split")
    assert unused == (None if unread is None else {"files": unread})
    texts = [item["message"] for item in inspect_data(problem)["findings"]]
    for notes in (start["notes"], texts):
        told = [text for text in notes if "全ての写真を無作為に" in text]
        assert len(told) == (unread is not None)
        assert all(name in told[0] for name in unread or ())
    kept = answer_version(problem)
    problem["data"].pop("unused_split", None)
    assert answer_version(problem) == kept


def test_unused_split_of_whole_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    モデルの無い課題は全ての行を使うので, 使えない分け方を伝えない. 学習用が 1
    件だけで検証用の無い分け方は, 学習を始められないことを先に伝える
    """
    path = tmp_path / "table.csv"
    table = pd.DataFrame({"a": range(8), "b": range(8),
                          "split": ["train"] * 6 + ["holdout"] * 2})
    table.to_csv(path, index=False)
    learned = ("F: モデル a -> b と同じ", "差: mse(F(a), b)", "")
    for texts, told in ((learned, 1),
                        (("p: 求める 1", "差: mean((a - p)^2)", ""), 0)):
        problem = view_problem(monkeypatch, tmp_path, path, texts)
        for notes in (recipe_from(problem)["notes"], [
            item["message"] for item in inspect_data(problem)["findings"]
        ]):
            assert sum("「holdout」" in text for text in notes) == told

    table.assign(split=["train"] + ["test"] * 7).to_csv(path, index=False)
    problem = view_problem(monkeypatch, tmp_path, path, learned)
    notes = "".join(recipe_from(problem)["notes"])
    assert "学習を始められません" in notes and "無作為に選んだ" not in notes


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
