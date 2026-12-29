"""
作業がいくつもあるロボットの実演の記録を入れると, 作業ごとに違う動きを学ぶ式の例に
なることを確認するテスト
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, recipe_from, reread_data, stale_reading
)
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import Columns, fitted_drafts
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.support import form_support, placed_sentences
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_robot import attached
from test_compose_rows import train
from test_compose_training import TRAINING

# 作業も渡す例の, 課題の種類とカメラ
KINDS = [("imitation", ()), ("rewards", ()), ("imitation", ("top",)),
         ("pictures", ("top", "wrist"))]


def split_tasks(root: Path, tasks: int) -> Path:
    """
    実演ごとの作業の文を, 決まった種類の数に付け替える関数

    Parameters
    ----------
    root: Path
        write_records で作った記録
    tasks: int
        種類の数

    Returns
    ----------
    root: Path
        付け替えた記録
    """
    file = next((root / "data").rglob("*.parquet"))
    table = pd.read_parquet(file)
    table["task_index"] = table["episode_index"] % tasks
    table.to_parquet(file, index=False)
    pd.DataFrame({"task_index": range(tasks)}, index=[
        f"put block {number} into the bin" for number in range(tasks)
    ]).to_parquet(root / "meta" / "tasks.parquet")

    return root


@pytest.mark.parametrize(("kind", "cameras"), KINDS)
def test_tasks_are_given_to_the_model(
    kind: str, cameras: tuple, tmp_path: Path
) -> None:
    """
    作業が 2 種類ある記録では, 例のモデルに作業も渡り, 直す所が無い. 同じ文を渡す
    ことを伝える. 役割を後から選んでも, データを読み直すと同じ例になる
    """
    pytest.importorskip("ml_eda")
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    problem = attached(problem, tmp_path, cameras, 2)
    names = written_of(problem)["names"].splitlines()
    model = next(line for line in names if line.startswith("P: モデル "))
    assert ", task -> " in model
    assert compose_faults(problem) == []
    assert all("0 に近くありません" in note for _, note in compose_notes(problem))
    told = "".join(form_support(problem)["next"])
    assert "2 種類の作業があるので、作業の文の列 task もモデルに渡し" in told
    numbered = ("書きます (0: move the box、1: open the lid)",
                "行き先: [[0, 0], [0, 0]]")
    assert all(text in "\n".join(names) for text in numbered) == (
        kind == "rewards"
    )
    assert {"op": "label_encode", "columns": ["task"],
            "categories": ["move the box", "open the lid"]} in (
        recipe_from(problem)["recipe"]["steps"]
    )

    later = attached(shaped(**FORMS[kind]), tmp_path / "later", cameras, 2)
    later = answer(later, f"{PART}.role", COMPOSE)
    # 報酬から学ぶ課題は, 役割を選ぶ前から式で組み立てる
    stale = [] if kind == "rewards" else [f"{PART}.role"]
    assert stale_reading(later) == stale
    told = "".join(form_support(later)["next"])
    assert ("種類の作業" in told) == (not stale)
    again = reread_data(later)
    assert written_of(again) == written_of(problem)


@pytest.mark.parametrize(("kind", "cameras", "tasks", "told"), [
    ("imitation", ("top",), 1, False), ("imitation", (), 1, False),
    ("imitation", ("top",), 6, True), ("imitation", (), 4, True),
    ("world", ("top",), 2, False), ("world", (), 2, False),
    ("model", (), 2, False)
])
def test_tasks_are_left_out(
    kind: str, cameras: tuple, tasks: int, told: bool, tmp_path: Path
) -> None:
    """
    作業が 1 種類の記録と, 動きのモデルの例では, 作業を使わない. 同じ文の実演がほ
    とんど無い記録では, 作業を区別しないことを伝える
    """
    pytest.importorskip("ml_eda")
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    root = split_tasks(test_demonstrations.write_records(
        tmp_path / "robot", cameras
    ), tasks)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    assert "task" not in written_of(problem)["names"]
    assert compose_faults(problem) == []
    assert all("0 に近くありません" in note for _, note in compose_notes(problem))
    shown = "".join(form_support(problem)["next"])
    assert (f"{tasks} 種類の作業の文がありますが、この例は作業を区別しません" in (
        shown
    )) == told
    assert told or "種類の作業" not in shown


@pytest.mark.parametrize("rating", [
    {}, {"reward": "reward"}, {"success": "success"}
])
@pytest.mark.parametrize("kind", ["imitation", "rewards"])
@pytest.mark.parametrize(("size", "count", "tasks"), [(1, 1, 3), (14, 7, 7)])
def test_task_drafts_are_read(
    kind: str, size: int, count: int, tasks: int, rating: dict
) -> None:
    """
    状態と操作の列がいくつでも, 報酬の列があっても, 作業を渡す例に直す所と, 確認を
    求める所は無い. 報酬の無い記録では, 番号の全てを画面に出せる数の作業なら, 作
    業ごとに目標を書く
    """
    texts = tuple(f"作業\n{number}" for number in range(tasks))
    states = tuple(f"関節の{number}" for number in range(size))
    actions = tuple(f"action_{number}" for number in range(count))
    columns = Columns(
        states, actions, "episode",
        {name: (-0.25, 120.0) for name in (*states, *actions, "reward")},
        **rating, task="task", tasks=texts
    )
    draft = fitted_drafts(columns)[kind]
    reading = read_compose(
        **{name: draft[name] for name in FIELDS},
        data={name: [1] for name in (*states, *actions, "episode", "task",
                                     *rating.values())},
        traits={"task": {"column": "task", "kinds": tasks,
                         "names": [*texts]}}
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []
    aimed, few = kind == "rewards" and not rating, tasks == 3
    assert ("行き先: [[0], [0], [0]]" in draft["names"]) == (aimed and few)
    told = "".join(placed_sentences(kind, columns))
    assert ("の「行き先」には" in told) == (aimed and few)
    assert ("目標は、全ての作業で同じです" in told) == (aimed and not few)


@pytest.mark.parametrize("cameras", [(), ("top",)])
def test_tasks_choose_the_motion(cameras: tuple, tmp_path: Path) -> None:
    """
    同じ状態から作業ごとに逆の操作をした記録を入れるだけで, 作業ごとの操作を学べ
    る. 作業を渡さない式だと, 差は 0.5 (表の記録) と 0.7 (カメラのある記録) から
    下がらない
    """
    for module in TRAINING:
        pytest.importorskip(module)
    root = test_demonstrations.write_records(tmp_path / "robot", cameras)
    file = next((root / "data").rglob("*.parquet"))

    # 表の記録の例は 10 行先まで続けて動かすので, 1 回の実演を 3 倍の長さにする
    table = pd.concat([pd.read_parquet(file)] * 3).sort_values(
        "episode_index", kind="stable", ignore_index=True
    )
    table["frame_index"] = table.groupby("episode_index").cumcount()
    table["timestamp"] = table["frame_index"] / 10
    table["observation.state"] = [[float(index % 3), 0.0]
                                  for index in range(len(table))]
    table["action"] = [[4.0 * index - 2, 0.0, 0.0, 0.3]
                       for index in table["task_index"]]
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS["imitation"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    _, measures = train(
        finished(problem), tmp_path, "trainer.epochs=60",
        "optimizer.params.lr=0.003"
    )
    gap = measures["実演の操作との差"]
    assert np.isfinite(gap) and gap < 0.1
