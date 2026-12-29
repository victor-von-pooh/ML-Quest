"""
ロボットの実演の記録で, 前の状態を何行分渡すかに答えると, 前の状態も使う式の例になり,
すぐに消える値の後の操作を学べることを確認するテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, check, get_value, questions, recipe_from,
    reread_data, stale_reading
)
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import (
    HELD, Columns, Pictures, fitted_drafts, picture_draft
)
from ml_quest.compose_role import compose_faults
from ml_quest.questions import AHEAD, FRAMES, PAST, PAST_TITLE
from test_compose_camera import pictured
from test_compose_frames import told_of
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_robot import attached
from test_compose_rows import train
from test_compose_training import TRAINING
from test_demonstrations import LENGTH

# 動きのモデルの中で続けて動かす例だけの値の名前
ROLLED = "続けて 10 行動かしたときの実演とのずれ"


def imitated(root: Path, cameras: tuple = (), tasks: int = 1) -> dict:
    """
    実演をまねる課題に, 記録を入れる関数

    Parameters
    ----------
    root: Path
        記録を作る場所
    cameras: tuple = ()
        カメラの名前
    tasks: int = 1
        作業の文の種類の数

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    if cameras:
        return pictured(root, cameras, tasks)
    problem = answer(shaped(**FORMS["imitation"]), f"{PART}.role", COMPOSE)
    problem = attached(problem, root, tasks=tasks)

    return problem


@pytest.mark.parametrize("tasks", [1, 2])
def test_past_changes_the_draft(tasks: int, tmp_path: Path) -> None:
    """
    行の数に答えると, 読み直さなくても, 前の状態も渡す例に替わり, 直す所が無い. 動
    きのモデルの話はしなくなる. 作業の文もそのまま渡す. 0 と答えるか答えを消すと,
    元の例に戻る
    """
    plain = imitated(tmp_path, tasks=tasks)
    told = told_of(plain)
    assert f"「{PAST_TITLE}」に行の数を答えてください" in told and ROLLED in told
    problem = answer(plain, PAST, 3)
    assert stale_reading(problem) == compose_faults(problem) == []
    written = written_of(problem)
    lines = written["names"].splitlines()
    assert "直近のstate_x, 直近のstate_y: state_x, state_y の 3..0 行前, " \
        f"episode ごと{HELD}" in lines
    given = "今まで, task" if tasks > 1 else "今まで"
    assert f"P: モデル {given} -> 40" in lines
    assert not any(line.startswith("W:") for line in lines)
    told = told_of(problem)
    assert "前の 3 行を一緒に渡してください" in told
    assert "操作を 1 行ごとに計算し直してください" in told
    assert ROLLED not in told and "動きのモデル" not in told
    for value in (0, None):
        assert written_of(answer(problem, PAST, value)) == written_of(plain)


def test_past_of_pictures(tmp_path: Path) -> None:
    """
    カメラのある記録でも, 前の状態を並べて渡す例に替わる. 続けて撮った写真の枚数と
    は, 別々に答えられる
    """
    plain = imitated(tmp_path, ("top",))
    problem = answer(plain, PAST, 2)
    assert compose_faults(problem) == []
    names = written_of(problem)["names"]
    assert f"直近のstate: state の 2..0 行前, episode ごと{HELD}" in names
    assert "P: モデル image, 今まで -> 4" in names
    assert "今 =" not in names
    assert "前の 2 行を一緒に渡してください" in told_of(problem)
    both = answer(problem, FRAMES, 3)
    assert compose_faults(both) == []
    assert "P: モデル 直近のimage, 今まで -> 4" in written_of(both)["names"]
    assert "直近のimage: image の 2..0 行前" in written_of(both)["names"]
    assert written_of(answer(problem, PAST, None)) == written_of(plain)


@pytest.mark.parametrize("steps", [None, 1, 4])
def test_past_is_not_advised_for_chunks(
    steps: Optional[int], tmp_path: Path
) -> None:
    """
    操作を何歩分もまとめて出す課題では, 前の状態を流れで問わず, 案内でも勧めない. 答
    えたときは, まとめて動かすなら答えを空にするように伝える
    """
    problem = imitated(tmp_path, ("top",))
    if steps is not None:
        problem = reread_data(answer(problem, AHEAD, steps))
    one = steps != 4
    asked = next(item for item in questions(problem) if item["id"] == PAST)
    assert asked["applies"] and asked["ask"] == one
    assert (PAST_TITLE in told_of(problem)) == one
    problem = answer(problem, PAST, 2)
    assert compose_faults(problem) == []
    told = told_of(problem)
    assert "操作を 1 行ごとに計算し直してください" in told
    assert ("4 歩分をまとめて動かすなら" in told) != one


def test_steps_are_changed_after_past(tmp_path: Path) -> None:
    """
    前の状態の行の数に答えた後で, 1 度に出す歩数を 1 から 5 に替えると, 答えた時か
    ら, 前の状態の答えを空にするように伝える. 読み直すと, 前の状態を渡したまま 5
    歩分を出す例に替わり, 直す所は無い. 空にすると, 初めから 5 歩と答えたときの例に
    なる
    """
    warned = "5 歩分をまとめて動かすなら"
    plain = imitated(tmp_path, ("top",))
    problem = answer(plain, PAST, 3)
    assert warned not in told_of(problem)
    before = written_of(problem)
    assert "P: モデル image, 今まで -> 4" in before["names"]
    problem = answer(problem, AHEAD, 5)
    assert stale_reading(problem) == [AHEAD]
    assert written_of(problem) == before and warned in told_of(problem)
    problem = reread_data(problem)
    assert stale_reading(problem) == compose_faults(problem) == []
    names = written_of(problem)["names"]
    assert "P: モデル image, 今まで -> 5 x 4" in names
    assert f"直近のstate: state の 3..0 行前, episode ごと{HELD}" in names
    assert warned in told_of(problem)
    emptied = answer(problem, PAST, None)
    chunked = reread_data(answer(plain, AHEAD, 5))
    assert written_of(emptied) == written_of(chunked)
    assert PAST_TITLE not in told_of(emptied)


@pytest.mark.parametrize("cameras", [(), ("top",)])
def test_first_rows_are_filled(cameras: tuple, tmp_path: Path) -> None:
    """
    前の行が足りない実演の始めも学習に使い, 前の状態には, 同じ実演の始めの行を繰り返
    して渡す. ほかの実演の行は混ざらない
    """
    eda = pytest.importorskip("ml_eda")
    problem = answer(imitated(tmp_path, cameras), PAST, 3)
    settings = recipe_from(problem)
    load = settings["load"]
    data = eda.load_data(
        load["path"], loader=load["loader"], **(load["options"] or {})
    )
    frames = eda.prepare(data, settings["recipe"]).frames
    table = pd.concat(frames.values(), ignore_index=True)
    assert len(table) == len(data.frame)

    # カメラのある記録では, 状態の配列を, 写真と同じ行の番号で並べる
    [step] = [step for step in settings["recipe"]["steps"]
              if step["op"] == "neighbor_rows" and -1 in step["offsets"]]
    assert step["edge"] == "repeat"
    for name in step["columns"]:
        for start in range(0, len(table), LENGTH):
            now = table[name].iloc[start:start + LENGTH].tolist()
            for before in (1, 2, 3):
                past = table[f"{name}_prev{before}"]
                past = past.iloc[start:start + LENGTH].tolist()
                assert past == [now[0]] * before + now[:-before]


@pytest.mark.parametrize("cameras", [(), ("top",)])
def test_written_formulas_are_kept(cameras: tuple, tmp_path: Path) -> None:
    """
    自分で書き替えた式は変えず, 足す行を伝える. 足した後は, 使うときに渡す行を伝え
    る
    """
    problem = imitated(tmp_path, cameras)
    names = written_of(problem)["names"] + "\n半分 = 0.5"
    problem = answer(problem, f"{PART}.compose.names", names)
    assert PAST_TITLE not in told_of(problem)
    problem = answer(problem, PAST, 2)
    assert written_of(problem)["names"] == names
    told = told_of(problem)
    assert "式は自分で書き替えたものなので、変えていません" in told
    line = told.split("前の状態も渡すなら、")[1].split("」に「")[1]
    line = line.split("」の行を足し")[0]
    problem = answer(problem, f"{PART}.compose.names", f"{names}\n{line}")
    assert "前の 2 行を一緒に渡してください" in told_of(problem)


@pytest.mark.parametrize(("past", "told"), [
    (-1, "前の状態の行の数は 0 以上の整数にしてください。"),
    (1.5, "前の状態の行の数は 0 以上の整数にしてください。"),
    (LENGTH, f"1 回の実演は長くても {LENGTH} 行なので、前の状態は {LENGTH - 1} "
             "行分以下にしてください。"),
    (LENGTH - 1, None)
])
def test_past_is_checked(
    past: float, told: Optional[str], tmp_path: Path
) -> None:
    """
    0 以上の整数でない数と, 1 回の実演の中に無い行の数は, 直すように伝える
    """
    problem = answer(imitated(tmp_path), PAST, past)
    assert [item["message"] for item in check(problem)
            if item["id"] == PAST] == ([told] if told else [])


def test_past_is_asked_only_for_imitation(tmp_path: Path) -> None:
    """
    報酬から学ぶ課題と, 動きのモデルを学ぶ課題では, 前の状態を問わない
    """
    pytest.importorskip("ml_eda")
    for kind in ("rewards", "world"):
        problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
        problem = attached(problem, tmp_path / kind)
        assert not next(item["applies"] for item in questions(problem)
                        if item["id"] == PAST)
        assert PAST_TITLE not in told_of(problem)
        assert get_value(problem, PAST) is None


@pytest.mark.parametrize(("size", "count", "past"), [
    (1, 1, 1), (3, 1, 5), (14, 7, 100)
])
@pytest.mark.parametrize("filmed", [False, True])
def test_past_drafts_are_read(
    filmed: bool, size: int, count: int, past: int
) -> None:
    """
    状態と操作の列と, 前の行がいくつでも, 作業の文があっても, 例に直す所と, 確認を
    求める所は無い
    """
    states = [f"関節の{number}" for number in range(size)]
    actions = [f"action_{number}" for number in range(count)]
    if filmed:
        draft = picture_draft(Pictures(
            ("image",), "state", "action", 1,
            {"action": [(-0.25, 120.0)] * count, "state": [(3.0, 0.5)] * size},
            task="task", past=past
        ))
        data = {"image": [3, 32, 32], "state": [size], "action": [count]}
    else:
        draft = fitted_drafts(Columns(
            tuple(states), tuple(actions), "episode",
            {name: (-0.25, 120.0) for name in (*states, *actions)},
            task="task", tasks=("a", "b"), past=past
        ))["imitation"]
        data = {name: [1] for name in (*states, *actions)}
    data |= {"episode": [1], "task": [1]}
    reading = read_compose(
        **{name: draft[name] for name in FIELDS}, data=data, traits={
            **({name: {"shape": shape} for name, shape in data.items()}
               if filmed else {}),
            "task": {"column": "task", "kinds": 2, "names": ["a", "b"]}
        }
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []


@pytest.mark.parametrize("cameras", [(), ("top",)])
@pytest.mark.parametrize("past", [None, 2])
def test_past_decides_the_action(
    past: Optional[int], cameras: tuple, tmp_path: Path
) -> None:
    """
    3 行に 1 行だけ出る値で操作の向きが決まる記録で, 前の 2 行も渡せば向きを学べ, 推
    論パッケージでも, 消えた後の行の操作を計算できる. 動かし始めの 1 行だけでも計算
    でき, 同じ状態が前から続いていたときと同じ操作になる
    """
    for module in TRAINING:
        pytest.importorskip(module)

    # 実演ごとに右か左. 向きの値は, 3 行に 1 行だけ状態に出る
    root = test_demonstrations.write_records(tmp_path / "robot", cameras, 1)
    file = next((root / "data").rglob("*.parquet"))
    table = pd.concat([pd.read_parquet(file)] * 4, ignore_index=True)
    table["episode_index"] = np.arange(len(table)) // LENGTH
    ways = np.where(table["episode_index"] % 2 == 1, 1.0, -1.0)
    seen = np.where(table["frame_index"] % 3 == 0, ways, 0.0)
    noise = np.random.default_rng(0).normal(size=len(table))
    table["observation.state"] = np.stack([seen, noise], 1).tolist()
    table["action"] = [[way, 0.0, 0.0, 0.3] for way in ways]
    for name in cameras:
        # 写真からは向きが分からない
        shots = table[f"observation.images.{name}"]
        table[f"observation.images.{name}"] = [shots[0]] * len(table)
    table.to_parquet(file, index=False)
    kind = "pictures" if cameras else "imitation"
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    _, measures = train(
        finished(answer(problem, PAST, past)), tmp_path, "trainer.epochs=40",
        "optimizer.params.lr=0.003"
    )
    gap = measures["実演の操作との差"]
    assert np.isfinite(gap) and (gap < 0.15) == (past is not None)
    if past is None:
        return

    # 値が消えた 2 行後, 値の出た動かし始めの 1 行だけ, 同じ状態が続いた 3 行目
    inference = pytest.importorskip("ml_inference")
    rows = pd.DataFrame({
        "state_x": [1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 1.0, 1.0],
        "state_y": 0.0, "episode": [0, 0, 0, 1, 1, 1, 2, 3, 4, 4, 4]
    })
    start = tmp_path / "start.csv"
    if cameras:
        from PIL import Image

        start = tmp_path / "start"
        start.mkdir()
        rows["file_name"] = [
            f"{number:02d}.png" for number in range(len(rows))
        ]
        for name in rows["file_name"]:
            Image.new("RGB", (12, 8), (90, 90, 200)).save(start / name)
    rows.to_csv(start / "metadata.csv" if cameras else start, index=False)
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    moves = inference.predict(bundle, str(start))
    assert moves["status"].eq("ok").all()
    ahead = np.stack([np.ravel(move) for move in moves["output"]])[:, 0] if (
        cameras
    ) else moves["動かす操作 1"].to_numpy()
    assert ahead[[2, 5, 6, 7]] == pytest.approx([1, -1, 1, -1], abs=0.3)
    assert ahead[6] == pytest.approx(ahead[10], abs=1e-5)
