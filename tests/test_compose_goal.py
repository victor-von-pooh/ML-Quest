"""
カメラのあるロボットの記録で, 目標の写真にするカメラに答えると, 実演の最後の写真も渡
す式の例になり, 目標の写真でしか分からない操作を学べることを確認するテスト
"""
import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, check, data_changes, get_value,
    inspect_data, questions, reread_data, stale_reading
)
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.questions import AHEAD, FRAMES, GOAL, GOAL_TITLE, STACKED
from test_array_times import flow_problem
from test_compose_camera import pictured
from test_compose_frames import told_of
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_robot import attached
from test_compose_rows import train
from test_compose_training import TRAINING
from test_demonstrations import LENGTH

# 使うときに渡す写真を伝える文
GOAL_TOLD = "ロボットが目標の動作を終えた姿の写真を渡してください"


@pytest.mark.parametrize("cameras", [("top",), ("top", "wrist")])
def test_goal_changes_the_draft(cameras: tuple, tmp_path: Path) -> None:
    """
    カメラに答えて読み直すと, 目標の写真も渡す例に替わり, 直す所が無い. 続けて撮っ
    た写真には, 目標の写真を並べない. 答えを消すと, 元の例と元のデータに戻る
    """
    plain = pictured(tmp_path, cameras)
    assert f"「{GOAL_TITLE}」に答えてください" in told_of(plain)
    assert stale_reading(plain) == []
    listed = [f"camera_{name}" for name in cameras]
    assert next(item["values"] for item in inspect_data(plain)["suggestions"]
                if item["id"] == GOAL) == listed

    asked = answer(plain, GOAL, listed[-1])
    assert stale_reading(asked) == [GOAL]
    problem = reread_data(asked)
    assert stale_reading(problem) == compose_faults(problem) == []
    assert compose_notes(problem) == []
    trait = get_value(problem, "data.shapes")["camera_goal"]
    assert trait["goal"] == listed[-1] and trait["kind"] == "image"
    images = ["image", *listed[1:]]
    names = written_of(problem)["names"]
    assert f"P: モデル {', '.join(images)}, camera_goal, 今 -> 4" in names
    assert "0 * camera_goal + mean(camera_goal" in (
        written_of(problem)["measures"]
    )
    told = told_of(problem)
    assert GOAL_TOLD in told and f"camera_goal は、{listed[-1]} で" in told
    assert GOAL_TITLE not in told

    # 目標の写真のことは案内で伝えるので, データの気付きには重ねて出さない
    assert not any("camera_goal" in item["message"]
                   for item in inspect_data(problem)["findings"])
    assert not any(item["id"] == "data.options"
                   for item in data_changes(asked, problem))

    double = written_of(answer(problem, FRAMES, 2))["names"]
    assert "camera_goal の" not in double
    assert f"直近の{images[-1]}, camera_goal, 今 -> 4" in double
    assert written_of(reread_data(answer(problem, GOAL, None))) == (
        written_of(plain)
    )


def test_written_formulas_are_kept(tmp_path: Path) -> None:
    """
    自分で書き替えた式は変えず, 書き足す名前を伝える. 書き足した後は, 使うときに渡
    す写真を伝える
    """
    problem = pictured(tmp_path)
    names = written_of(problem)["names"].replace("-> 4", "-> 4, 幅 32")
    problem = answer(problem, f"{PART}.compose.names", names)
    assert GOAL_TITLE not in told_of(problem)
    problem = reread_data(answer(problem, GOAL, "camera_top"))
    assert written_of(problem)["names"] == names
    told = told_of(problem)
    assert "渡す写真の後に camera_goal を書き足してください" in told
    assert GOAL_TOLD not in told
    problem = answer(problem, f"{PART}.compose.names", names.replace(
        "モデル image,", "モデル image, camera_goal,"
    ))
    assert GOAL_TOLD in told_of(problem)


def test_goal_is_checked(tmp_path: Path) -> None:
    """
    カメラの写真でない列を選ぶと, 選べる列を伝え, データは読み直さない
    """
    problem = answer(pictured(tmp_path, ("top", "wrist")), GOAL, "state_x")
    assert [item["message"] for item in check(problem)
            if item["id"] == GOAL] == [
        "state_x は、入れた記録のカメラの写真の列ではありません。camera_top、"
        "camera_wrist から選んでください。"
    ]
    assert stale_reading(problem) == []


def test_goal_is_asked_only_for_pictures(tmp_path: Path) -> None:
    """
    カメラの無い記録と, 動きのモデルを学ぶ課題では, 目標の写真を問わない
    """
    pytest.importorskip("ml_eda")
    for kind, cameras in (("imitation", ()), ("world", ("top",))):
        problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
        problem = attached(problem, tmp_path / kind, cameras)
        assert not next(item["applies"] for item in questions(problem)
                        if item["id"] == GOAL)
        assert GOAL_TITLE not in told_of(problem)
        assert stale_reading(problem) == []


def test_goal_of_other_records(tmp_path: Path) -> None:
    """
    読み込みの設定で選んだカメラは, 問いの答えになる. 別の記録に入れ替えると, その
    カメラがあれば読み直しを勧め, 無ければ選び直すように伝える
    """
    problem = pictured(tmp_path)
    root = test_demonstrations.write_records(tmp_path / "more", ("top",), 1)
    problem = attach_data(problem, str(root), options={"goal": "top"},
                          copy_to=str(tmp_path / "copies"))
    assert get_value(problem, GOAL) == "camera_top"
    assert stale_reading(problem) == []
    assert "camera_goal" in written_of(problem)["names"]
    same = attached(problem, tmp_path / "same", ("top",))
    assert stale_reading(same) == [GOAL]
    assert "camera_goal" in written_of(reread_data(same))["names"]
    other = attached(problem, tmp_path / "other", ("wrist",))
    assert "camera_goal" not in written_of(other)["names"]
    assert [item["message"] for item in check(other) if item["id"] == GOAL]


def test_goal_and_other_reading_answers(tmp_path: Path) -> None:
    """
    歩数と目標の写真のカメラに続けて答えると, 読み直す答えに両方が並び, 1 回の読み直
    しで両方が入る. 時刻を並べた配列に入れ替えると, 目標の答えは読み直しに混ざらず,
    時刻の答えだけで読み直せる
    """
    problem = answer(answer(pictured(tmp_path), AHEAD, 3), GOAL, "camera_top")
    assert stale_reading(problem) == [AHEAD, GOAL]
    problem = reread_data(problem)
    assert stale_reading(problem) == compose_faults(problem) == []
    names = written_of(problem)["names"]
    assert "P: モデル image, camera_goal, 今 -> 3 x 4" in names

    (tmp_path / "flow").mkdir()
    flow = flow_problem(tmp_path / "flow", [(12, 2, 16, 16)] * 3,
                        before=problem)
    assert get_value(flow, GOAL) == "camera_top"
    assert stale_reading(flow) == []
    flow = answer(flow, STACKED, "times")
    assert stale_reading(flow) == [STACKED]
    flow = reread_data(flow)
    assert stale_reading(flow) == []
    assert get_value(flow, "data.reading.stacked.split") is True
    assert not [item for item in check(flow) if item["id"] == GOAL]


@pytest.mark.parametrize("goal", [None, "camera_top"])
def test_goal_decides_the_action(goal: Optional[str], tmp_path: Path) -> None:
    """
    実演の最後の写真だけで操作の向きが決まる記録で, 目標の写真を渡せば向きを学べ,
    推論パッケージでも, 渡した目標の写真で操作が変わる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    from PIL import Image

    # 最後の行の写真にだけ, 実演ごとに右か左に印がある
    root = test_demonstrations.write_records(tmp_path / "robot", ("top",), 1)
    file = next((root / "data").rglob("*.parquet"))
    table = pd.concat([pd.read_parquet(file)] * 4, ignore_index=True)
    table["episode_index"] = np.arange(len(table)) // LENGTH
    right = table["episode_index"] % 2 == 1
    ways = np.where(right, 1.0, -1.0)
    shots = []
    for way, row in zip(ways, table["frame_index"]):
        pixels = np.zeros((8, 12, 3), dtype=np.uint8)
        if row == LENGTH - 1:
            pixels[:, slice(6, 12) if way > 0 else slice(0, 6)] = 255
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, "PNG")
        shots.append({"bytes": stream.getvalue(), "path": None})
    table["observation.images.top"] = shots
    table["observation.state"] = np.random.default_rng(0).normal(
        size=(len(table), 2)
    ).tolist()
    table["action"] = [[way, 0.0, 0.0, 0.3] for way in ways]
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS["pictures"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    problem = reread_data(answer(problem, GOAL, goal))
    _, measures = train(
        finished(problem), tmp_path, "trainer.epochs=60",
        "optimizer.params.lr=0.003"
    )
    gap = measures["実演の操作との差"]
    assert np.isfinite(gap) and (gap < 0.15) == (goal is not None)
    if goal is None:
        return

    # 今の写真はどれも同じで, 目標の写真だけが違う
    inference = pytest.importorskip("ml_inference")
    start = tmp_path / "start"
    start.mkdir()
    for row, name in ((0, "0"), (0, "1"), (LENGTH - 1, "left"),
                      (2 * LENGTH - 1, "right")):
        (start / f"{name}.png").write_bytes(shots[row]["bytes"])
    pd.DataFrame({
        "file_name": ["0.png", "1.png"], "state_x": 0.0, "state_y": 0.0,
        "camera_goal": ["left.png", "right.png"]
    }).to_csv(start / "metadata.csv", index=False)
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    moves = inference.predict(bundle, str(start))
    assert moves["status"].eq("ok").all()
    ahead = np.stack([np.ravel(move) for move in moves["output"]])[:, 0]
    assert ahead == pytest.approx([-1, 1], abs=0.3)
