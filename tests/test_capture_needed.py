"""
3D の形を出す課題で, 今のテンプレートに要る撮影 (カメラの位置と深度が分かるもの) が
あるかを確かめるテスト

書き出すコードは, 深度をカメラの位置で 3D の点に戻して入力にするので, 写真
だけでは学べない. 写真だけの課題には使えると言わず, 要るものを先に伝え, 撮影
がある課題では今まで通り書き出せる
"""

from pathlib import Path
from typing import Optional
import json

import pytest

from ml_quest import (
    answer, attach_data, check, get_value, make_project, project_error,
    questions
)
from ml_quest.form import KEEPS, MATERIALS, OWN
from ml_quest.problem import set_value
from ml_quest.questions import PART
from ml_quest.support import form_support
from test_form import shaped_problem
from test_items_bridge import write_raw
from test_support import assert_sound, formed_problem

ROLE = f"{PART}.role"

# 写真だけの課題で, 要るものとして返す入力データと, 理由の文
CAPTURE = {"axis": "materials", "axis_name": "入力データ", "value": "capture",
           "label": "カメラの位置と深度が分かる撮影"}
REASON = ("「カメラの位置と深度が分かる撮影」が無いと、このテンプレートでは学べません。"
          "画素ごとの深度をカメラの位置で 3D の点に戻し、その点を入力にする"
          "ためです。写真だけから 3D の形を作るテンプレートは、まだありません。")


@pytest.mark.parametrize("keep", ["work", "scene", "answers", "solution",
                                  "system", "foundation", "model"])
def test_photo_alone_is_not_ready(keep: str) -> None:
    """
    写真だけから 3D の形を出す課題では, 成果物が何でも, 使えると言わず,
    役割も自動では入れない. 要る撮影と理由は, テンプレートを選ぶ前に伝える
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
    写真だけの課題の答えは, 成果物が何でも, 理由の無い空の文にならない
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
    点群のテンプレートに決まる. 写真の色は学習に使わないことも伝える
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
    入力データに「画像」だけを選び, 点群のテンプレートを選んだ問題の設定を作る関数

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
    入力データの答えに撮影が無くても, 撮影のデータを入れていれば足りる. 無いまま
    テンプレートを選んだときは, 確認の warning で伝える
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


def drop_depth(folder: Path, count: int) -> None:
    """
    撮影のフォルダのはじめの何件かを, 写真からカメラの位置だけを求めた撮影と
    同じ, 深度の無いものにする関数

    Parameters
    ----------
    folder: Path
        撮影を並べたフォルダ (transforms.json を書き換える)
    count: int
        深度を無くす撮影の数

    Returns
    ----------
    None
    """
    for path in sorted(folder.glob("*/transforms.json"))[:count]:
        shot = json.loads(path.read_text(encoding="utf-8"))
        shot["frames"] = [
            {key: value for key, value in frame.items()
             if "depth" not in key and "confidence" not in key}
            for frame in shot["frames"]
        ]
        path.write_text(json.dumps(shot), encoding="utf-8")


@pytest.mark.parametrize("material", ["image", "capture"])
@pytest.mark.parametrize("count", [2, 6])
def test_capture_without_depth_is_not_enough(
    tmp_path: Path, material: str, count: int
) -> None:
    """
    深度の無い撮影が混じるデータを入れると, 入力データに撮影を選んでいても, 使えると
    は言わず, 書き出す前に確認の warning で伝える. 答えに足すのでなく, データを
    入れ直すように勧め, 深度のある撮影を入れ直せば, 使えるに戻る
    """
    problem = answer(captured_problem(tmp_path, None),
                     f"{PART}.materials", [material])
    folder = write_raw(tmp_path / "raw", "point_cloud")["inputs"]
    drop_depth(folder, count)
    lacking = attach_data(problem, str(folder))
    assert get_value(lacking, "data.missing_depth") == count

    # 結論と, 次にすること
    fact = (f"入れた撮影のうち {count} 件には深度が無いので、このテンプレートでは学べ"
            "ません。")
    step = "深度のある撮影があれば、データを入れ直してください。"
    support = form_support(lacking)
    assert_sound(support, lacking)
    assert support["status"] == "partial" and support["needs"] == [CAPTURE]
    assert fact in support["text"] and "が無いと、" not in support["text"]
    assert support["next"][0] == step
    assert not any("答えに足して" in text for text in support["next"])

    # 確認は 1 つだけ
    found = [item for item in check(lacking)
             if item["id"] in (f"{PART}.materials", "data.source")]
    assert [item["level"] for item in found] == ["warning"]
    assert found[0]["message"].startswith(fact)
    assert found[0]["message"].endswith(step)

    # 深度のある撮影の入れ直し
    whole = write_raw(tmp_path / "whole", "point_cloud")["inputs"]
    fixed = attach_data(lacking, str(whole))
    assert get_value(fixed, "data.missing_depth") is None
    assert form_support(fixed)["status"] == "ready"
    assert not [item for item in check(fixed)
                if item["id"] in (f"{PART}.materials", "data.source")]


def test_capture_without_depth_is_not_a_stage(tmp_path: Path) -> None:
    """
    ほかの形と一緒に出す課題でも, 深度の無い撮影では「3D の形」の段を学習できる
    とは言わない
    """
    folder = write_raw(tmp_path / "raw", "point_cloud")["inputs"]
    ready = "「3D の形」を出す段のモデルは、今あるテンプレートで学習できます"
    problem = formed_problem(["work"], ["capture"], ["three_d", "text"],
                             ["labels"])
    assert ready in form_support(attach_data(problem, str(folder)))["text"]
    drop_depth(folder, 6)
    support = form_support(attach_data(problem, str(folder)))
    assert ready not in support["text"] and support["needs"] == [CAPTURE]
    assert "6 件には深度が無いので" in support["text"]


def test_unused_photo_colors_are_told_only_with_captures() -> None:
    """
    写真と文だけの課題では, 撮影が無くて学べないと伝えた後に, 撮影の中の写真の
    使い方までは伝えない. 撮影もあれば伝える
    """
    colors = "写真の色や模様は使いません"
    for materials, told in ((["image", "text"], False),
                            (["image", "capture", "text"], True)):
        problem = formed_problem(["work"], materials, ["three_d"], ["labels"])
        support = form_support(problem)
        assert_sound(support, problem)
        assert support["status"] == "partial"
        assert (colors in support["text"]) is told
        assert (REASON in support["text"]) is not told


def test_capture_choice_tells_what_to_prepare() -> None:
    """
    撮影の選択肢を読むだけで, 場面がいくつも要ることと, 3D の形を出すなら場面
    ごとに正解の点群が要ることが分かる
    """
    label = next(item["label"] for item in MATERIALS
                 if item["value"] == "capture")
    assert "場面はいくつも要り" in label
    assert "場面ごとに正解の点群も要る" in label


def test_own_is_still_offered() -> None:
    """
    写真だけの課題では「合うテンプレートは無い」も選べて, 選ぶと error にならない
    """
    problem = answer(shaped_problem("work", "image", "three_d", "labels"),
                     ROLE, OWN)
    assert get_value(problem, ROLE) == OWN
    assert not [item for item in check(problem) if item["id"] == ROLE]
