"""
写真とカメラの位置のフォルダの読み方と, データに書いてある分け方の使い方を確認
するテスト
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, answer_version, apply_recipe, attach_data, get_value,
    inspect_data, new_problem, reread_data, stale_message, stale_reading
)
from ml_quest.given_split import given_split, unused_text
from ml_quest.questions import PART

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
