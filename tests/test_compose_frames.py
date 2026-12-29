"""
カメラのあるロボットの記録で, 続けて撮った写真を何枚渡すかに答えると, 前の写真も使
う式の例になり, 動く向きの要る操作を学べることを確認するテスト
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
    COMPOSE, answer, attach_data, check, get_value, questions, reread_data,
    stale_reading
)
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import HELD, Pictures, picture_draft
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.questions import AHEAD, FRAMES, FRAMES_TITLE
from ml_quest.support import form_support
from test_compose_camera import pictured
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_robot import attached
from test_compose_rows import train
from test_compose_training import TRAINING
from test_demonstrations import LENGTH


def told_of(problem: dict) -> str:
    """
    次にできることの文をつなげて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        画面の文
    """
    text = "".join(form_support(problem)["next"])

    return text


@pytest.mark.parametrize("cameras", [("top",), ("top", "wrist")])
@pytest.mark.parametrize("tasks", [1, 2])
def test_frames_change_the_draft(
    cameras: tuple, tasks: int, tmp_path: Path
) -> None:
    """
    枚数に答えると, 読み直さなくても, カメラごとに前の写真を並べる例に替わり, 直
    す所が無い. 作業の文もそのまま渡す. 答えを消すと, 今の写真だけの例に戻る
    """
    single = pictured(tmp_path, cameras, tasks)
    asked = {item["id"]: item for item in questions(single)}[FRAMES]
    assert asked["applies"] and asked["ask"] and not asked["required"]
    assert f"「{FRAMES_TITLE}」に 2 以上の数" in told_of(single)

    double = answer(single, FRAMES, 2)
    images = ["image", "camera_wrist"][:len(cameras)]
    lines = written_of(double)["names"].splitlines()
    assert lines[1:1 + len(images)] == [
        f"直近の{name}: {name} の 1..0 行前, episode ごと{HELD}"
        for name in images
    ]
    given = ", ".join([*(f"直近の{name}" for name in images), "今",
                       *["task"] * (tasks > 1)])
    assert lines[-1] == f"P: モデル {given} -> 4"
    assert f"P({given})" in written_of(double)["uses"]
    assert f"mean(直近の{images[-1]}, dim=0" in written_of(double)["measures"]
    assert compose_faults(double) == compose_notes(double) == []
    assert stale_reading(double) == []
    told = told_of(double)
    assert "続けて撮った 2 枚の写真を渡します。" in told
    assert "動かし始めは、始めの写真が前から続いていたとみなして" in told
    assert "計算できません" not in told
    assert f"「{FRAMES_TITLE}」" not in told
    assert written_of(answer(double, FRAMES, None)) == written_of(single)
    assert written_of(answer(single, FRAMES, 1)) == written_of(single)


def test_frames_stay_after_reading(tmp_path: Path) -> None:
    """
    歩数を答えてデータを読み直しても, 別の記録に替えても, 答えた枚数の例になる
    """
    problem = answer(pictured(tmp_path), FRAMES, 3)
    longer = reread_data(answer(problem, AHEAD, 2))
    names = written_of(longer)["names"]
    assert f"直近のimage: image の 2..0 行前, episode ごと{HELD}\n" in names
    assert "P: モデル 直近のimage, 今 -> 2 x 4" in names
    other = attached(problem, tmp_path / "other", ("top", "wrist"))
    assert "P: モデル 直近のimage, 直近のcamera_wrist, 今 -> 4" in (
        written_of(other)["names"]
    )


def test_written_formulas_are_kept(tmp_path: Path) -> None:
    """
    自分で書き替えた式は, 枚数に答えても変えず, 足す行と替える名前を伝える. 行を足
    した後は, 使うときの渡し方を伝える. 端の値を繰り返すことを書いていなければ, 動
    かし始めを計算できないことと, 書き足す所も伝える
    """
    problem = pictured(tmp_path)
    names = written_of(problem)["names"].replace("-> 4", "-> 4, 幅 32")
    problem = answer(problem, f"{PART}.compose.names", names)
    assert f"「{FRAMES_TITLE}」" not in told_of(problem)
    double = answer(problem, FRAMES, 2)
    assert written_of(double) == written_of(problem)
    line = "直近のimage: image の 1..0 行前, episode ごと"
    assert (f"に「{line}{HELD}」の行を足し、モデルに渡す image を 直近のimage に"
            "書き替えてください") in told_of(double)
    for ending in ("", HELD):
        told = told_of(answer(double, f"{PART}.compose.names",
                              f"{line}{ending}\n{names}"))
        assert "前の 1 枚の写真を一緒に渡してください" in told
        assert (f"「{line}」の後に「{HELD}」を書き足し" in told) == (not ending)
        assert ("その写真だけで計算します" in told) == bool(ending)

    # 自分で消した欄にも, 例を入れ直さない
    empty = pictured(tmp_path / "empty")
    for name in FIELDS:
        empty = answer(empty, f"{PART}.compose.{name}", None)
    assert not any(written_of(answer(empty, FRAMES, 2)).values())


@pytest.mark.parametrize(("frames", "fault"), [
    (1, None), (LENGTH, None),
    (LENGTH + 1, "1 回の実演は長くても 10 行なので、続けて撮った写真は 10 枚以下"
                 "にしてください。"),
    (0, "続けて撮った写真の枚数は 1 以上の整数にしてください。"),
    (1.5, "続けて撮った写真の枚数は 1 以上の整数にしてください。")
])
def test_frames_are_checked(
    frames: float, fault: Optional[str], tmp_path: Path
) -> None:
    """
    1 回の実演より多い枚数と, 1 以上の整数でない枚数は, 書き出す前に伝える
    """
    problem = answer(pictured(tmp_path), FRAMES, frames)
    assert [item["message"] for item in check(problem)
            if item["id"] == FRAMES] == ([fault] if fault else [])


def test_frames_are_asked_only_for_pictures(tmp_path: Path) -> None:
    """
    カメラの無い記録と, 動きのモデルを学ぶ課題では, 枚数を問わない
    """
    pytest.importorskip("ml_eda")
    for kind, cameras in (("imitation", ()), ("world", ("top",))):
        problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
        problem = attached(problem, tmp_path / kind, cameras)
        assert not next(item["applies"] for item in questions(problem)
                        if item["id"] == FRAMES)
        assert FRAMES_TITLE not in told_of(problem)
        assert get_value(problem, FRAMES) is None


@pytest.mark.parametrize(("size", "steps", "frames"), [
    (0, 1, 2), (2, 4, 3), (14, 100, 16)
])
def test_frame_drafts_are_read(size: int, steps: int, frames: int) -> None:
    """
    状態の無い記録でも, まとめる歩数と枚数がいくつでも, カメラが 2 台で作業の文もあ
    っても, 例に直す所と, 確認を求める所は無い
    """
    draft = picture_draft(Pictures(
        ("image", "手先"), "state" if size else None, "action", steps,
        {"action": [(-0.25, 120.0)] * 3,
         **({"state": [(3.0, 0.5)] * size} if size else {})},
        task="task", frames=frames
    ))
    data = {"image": [3, 32, 32], "手先": [3, 24, 32], "episode": [1],
            **({"state": [size]} if size else {}), "action": [3 * steps],
            "task": [1]}
    reading = read_compose(
        **{name: draft[name] for name in FIELDS},
        data=data, traits={
            **{name: {"shape": shape} for name, shape in data.items()},
            "task": {"column": "task", "kinds": 2, "names": ["a", "b"]}
        }
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []


@pytest.mark.parametrize("frames", [None, 2])
def test_frames_show_the_direction(
    frames: Optional[int], tmp_path: Path
) -> None:
    """
    写真の中の印が動く向きだけで操作が決まる記録で, 1 枚では向きを学べず, 2 枚なら
    学べる. 動かし始めは, 始めの 1 枚だけを推論パッケージに渡しても計算できる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    from PIL import Image

    root = test_demonstrations.write_records(tmp_path / "robot", ("top",), 1)
    file = next((root / "data").rglob("*.parquet"))
    table = pd.concat([pd.read_parquet(file)] * 4, ignore_index=True)
    table["episode_index"] = np.arange(len(table)) // LENGTH

    # 印は, 実演ごとに右か左へ 1 行に 1 画素ずつ動く
    right = table["episode_index"] % 2 == 1
    ways = np.where(right, 1, -1)
    places = np.where(right, table["frame_index"],
                      LENGTH - 1 - table["frame_index"])
    shots = []
    for place in places:
        pixels = np.zeros((8, 12, 3), dtype=np.uint8)
        pixels[:, place:place + 3] = 255
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, "PNG")
        shots.append({"bytes": stream.getvalue(), "path": None})
    table["observation.images.top"] = shots
    table["observation.state"] = np.random.default_rng(0).normal(
        size=(len(table), 2)
    ).tolist()
    table["action"] = [[float(way), 0.0, 0.0, 0.3] for way in ways]
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS["pictures"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    problem = answer(problem, FRAMES, frames)
    _, measures = train(
        finished(problem), tmp_path, "trainer.epochs=60",
        "optimizer.params.lr=0.003"
    )
    gap = measures["実演の操作との差"]
    assert np.isfinite(gap) and (gap < 0.15) == (frames == 2)

    # 印は, 右へ動く実演では左の端から, 左へ動く実演では右の端から始まる
    inference = pytest.importorskip("ml_inference")
    start = tmp_path / "start"
    start.mkdir()
    for index in (0, 1):
        data = table["observation.images.top"][index * LENGTH]["bytes"]
        (start / f"{index}.png").write_bytes(data)
    pd.DataFrame({
        "file_name": ["0.png", "1.png"], "state_x": 0.0, "state_y": 0.0,
        "episode": [0, 1]
    }).to_csv(start / "metadata.csv", index=False)
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    moves = inference.predict(bundle, str(start))
    assert moves["status"].eq("ok").all()
    ahead = np.stack([np.ravel(move) for move in moves["output"]])[:, 0]
    if frames == 2:
        assert ahead == pytest.approx(ways[[0, LENGTH]], abs=0.3)
