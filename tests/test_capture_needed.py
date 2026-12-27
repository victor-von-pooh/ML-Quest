"""
3D の形を出す課題で, 今の雛形に要る撮影 (カメラの位置と深度が分かるもの) が
あるかを確かめるテスト

書き出すコードは, 深度をカメラの位置で 3D の点に戻して入力にするので, 写真
だけでは学べない. 写真だけの課題には使えると言わず, 要るものを先に伝え, 撮影
がある課題では今まで通り書き出せる
"""

from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    answer, attach_data, check, get_value, make_project, project_error,
    questions
)
from ml_quest.form import KEEPS, OWN
from ml_quest.problem import set_value
from ml_quest.questions import PART
from ml_quest.support import form_support
from test_form import shaped_problem
from test_items_bridge import write_raw
from test_support import assert_sound, formed_problem

ROLE = f"{PART}.role"

# 写真だけの課題で, 要るものとして返す材料と, 理由の文
CAPTURE = {"axis": "materials", "axis_name": "材料", "value": "capture",
           "label": "カメラの位置と深度が分かる撮影"}
REASON = ("「カメラの位置と深度が分かる撮影」が無いと、この雛形では学べません。"
          "画素ごとの深度をカメラの位置で 3D の点に戻し、その点を入力にする"
          "ためです。写真だけから 3D の形を作る雛形は、まだありません。")


@pytest.mark.parametrize("keep", ["work", "scene", "answers", "solution",
                                  "system", "foundation", "model"])
def test_photo_alone_is_not_ready(keep: str) -> None:
    """
    写真だけから 3D の形を出す課題では, 残したいものが何でも, 使えると言わず,
    役割も自動では入れない. 要る撮影と理由は, 雛形を選ぶ前に伝える
    """
    problem = shaped_problem(keep, "image", "three_d", "labels")
    assert get_value(problem, ROLE) is None
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "partial"
    assert support["needs"] == [CAPTURE]
    assert REASON in support["text"]


def test_every_keep_is_explained() -> None:
    """
    写真だけの課題の答えは, 残したいものが何でも, 理由の無い空の文にならない
    """
    for keep in KEEPS:
        for clue in ("labels", "simulation", "formula", "teacher"):
            problem = formed_problem([keep["value"]], ["image"],
                                     ["three_d"], [clue])
            support = form_support(problem)
            assert_sound(support, problem)
            assert support["status"] in ("partial", "missing"), problem


@pytest.mark.parametrize("materials", [["capture"], ["image", "capture"]])
def test_capture_is_ready(materials: list[str]) -> None:
    """
    カメラの位置と深度が分かる撮影があれば, 写真と一緒に選んでも, 今まで通り
    点群の雛形に決まる. 写真の色は学習に使わないことも伝える
    """
    problem = shaped_problem("scene", None, "three_d", "labels")
    problem = answer(problem, f"{PART}.materials", materials)
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "ready" and support["needs"] == []
    assert "写真の色や模様は使いません" in support["text"]
    assert get_value(problem, ROLE) == "predict"
    assert get_value(problem, f"{PART}.target.kind") == "point_cloud"


def captured_problem(root: Path, loader: Optional[str]) -> dict:
    """
    材料に「画像」だけを選び, 点群の雛形を選んだ問題の設定を作る関数

    Parameters
    ----------
    root: Path
        撮影を書く場所
    loader: Optional[str]
        入れたことにする読み込みの名前 (capture は本物の撮影のフォルダを
        入れる. None は入れない)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = shaped_problem("scene", "image", "three_d", "labels")
    for key, value in [(ROLE, "predict"),
                       (f"{PART}.target.kind", "point_cloud"),
                       (f"{PART}.output", "shape")]:
        problem = answer(problem, key, value)
    if loader == "capture":
        folder = write_raw(root / "raw", "point_cloud")["inputs"]
        problem = attach_data(problem, str(folder))
        assert get_value(problem, "data.loader") == "capture"
    elif loader is not None:
        set_value(problem, "data.loader", loader)

    return problem


@pytest.mark.parametrize("loader, lacking", [
    (None, True), ("image_folder", True), ("capture", False),
    ("items", False),
])
def test_attached_capture_is_enough(
    tmp_path: Path, loader: Optional[str], lacking: bool
) -> None:
    """
    材料の答えに撮影が無くても, 撮影のデータを入れていれば足りる. 無いまま
    雛形を選んだときは, 確認の warning で伝える
    """
    problem = captured_problem(tmp_path, loader)
    support = form_support(problem)
    assert support["status"] == ("partial" if lacking else "ready")
    found = [item for item in check(problem)
             if item["id"] == f"{PART}.materials"]
    assert [item["level"] for item in found] == ["warning"] * lacking
    assert all(REASON in item["message"] for item in found)


def test_capture_problem_still_writes(tmp_path: Path) -> None:
    """
    撮影がある課題は, 必須の問いに答えると, 今まで通り学習のコードを書き出す
    """
    problem = shaped_problem("scene", "capture", "three_d", "labels")
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"]:
            values = {f"{PART}.unit": "bundle", f"{PART}.method": "scratch",
                      f"{PART}.evaluation.metric": "chamfer"}
            problem = answer(problem, item["id"],
                             values.get(item["id"], "試しの答え"))
    assert project_error(problem) is None
    project = tmp_path / "project"
    make_project(problem, project)
    assert "point_cloud" in (project / "train.py").read_text(
        encoding="utf-8"
    )


def test_own_is_still_offered() -> None:
    """
    写真だけの課題では「合う雛形は無い」も選べて, 選ぶと error にならない
    """
    problem = answer(shaped_problem("work", "image", "three_d", "labels"),
                     ROLE, OWN)
    assert get_value(problem, ROLE) == OWN
    assert not [item for item in check(problem) if item["id"] == ROLE]
