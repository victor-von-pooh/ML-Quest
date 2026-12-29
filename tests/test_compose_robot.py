"""
ロボットの実演の記録 (LeRobot の形のフォルダ) を入れると, 動き方を決める課題の
式の例が, 記録の状態と操作の列に合うことを確認するテスト
"""

import copy
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import COMPOSE, answer, attach_data, get_value, recipe_from
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import (
    HELD, MOTION_DRAFTS, Columns, fitted_drafts
)
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.demonstrations import (
    rating_of, spread_of, unstopped_columns
)
from ml_quest.problem import set_value
from ml_quest.support import form_support
from test_compose_motion import FORMS, shaped, written_of
from test_compose_rows import train
from test_compose_training import TRAINING

# 記録の列に合わせる例の名前
KINDS = ("rewards", "model", "world", "imitation")


def attached(
    problem: dict, root: Path, cameras: tuple = (), tasks: int = 1
) -> dict:
    """
    問題の設定に, 小さな LeRobot の形のフォルダを入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        フォルダを作る場所
    cameras: tuple = ()
        カメラの名前
    tasks: int = 1
        作業の文の種類の数

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    records = test_demonstrations.write_records(root / "robot", cameras,
                                                tasks)
    problem = attach_data(problem, str(records), copy_to=str(root / "copies"))

    return problem


@pytest.mark.parametrize("rating", [
    {}, {"reward": "reward"}, {"success": "success"}
])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(("size", "count"), [(1, 1), (2, 1), (14, 7)])
def test_fitted_drafts_are_read(
    kind: str, size: int, count: int, rating: dict
) -> None:
    """
    状態と操作の列がいくつでも, 記録の列に合わせた例に直す所と, 確認を求める所
    は無い. 報酬から学ぶ例は, 記録にある報酬か成功の列を使う
    """
    states = tuple(f"関節の{number}" for number in range(size))
    actions = tuple(f"action_{number}" for number in range(count))
    draft = fitted_drafts(Columns(
        states, actions, "episode",
        {name: (-0.25, 120.0) for name in (*states, *actions, "reward")},
        **rating
    ))[kind]
    reading = read_compose(
        **{name: draft[name] for name in FIELDS},
        data={name: [1] for name in (
            "episode", *states, *actions, *rating.values()
        )}
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []
    if kind == "rewards":
        assert all(name in draft["names"] for name in rating.values())
        assert ("目標" in draft["names"]) == (not rating)


@pytest.mark.parametrize("kind", KINDS)
def test_records_fit_draft(kind: str, tmp_path: Path) -> None:
    """
    式の例が入った後に記録を入れると, 列に合わせた例に替わり, 何も書き替えずに
    直す所が無くなる. 記録を別の表に替えると, 初めの例に戻る
    """
    pytest.importorskip("ml_eda")
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    assert written_of(problem) == MOTION_DRAFTS[kind]
    fitted = attached(problem, tmp_path)
    assert get_value(fitted, f"{PART}.role") == COMPOSE
    names = written_of(fitted)["names"]
    assert "次のstate_x, 次のstate_y: state_x, state_y の次の行" in names
    assert compose_faults(fitted) == []

    # 端の値を繰り返すのは, 実演をまねる例の, 何行も先の値だけ. 書いた記録の操作は,
    # 最後の行でも 0 でない
    held = [line.split(":")[0] for line in names.splitlines()
            if line.endswith(HELD)]
    assert held == ([
        "着いたstate_x, 着いたstate_y", "先のaction_dx, 先のaction_dy, "
        "先のaction_grip, 先のaction_tilt"
    ] if kind == "imitation" else [])
    notes = [message for _, message in compose_notes(fitted)]
    assert len(notes) == bool(held)
    assert all("最後の行の action_dx、action_dy、action_grip、action_tilt が、0 に"
               "近くありません" in note for note in notes)

    # 最後に 0 に近い記録と, 操作が次に向かう場所だと分かる記録では聞かない
    for key, value in (("unstopped", []), ("still", ["state_x"])):
        record = get_value(fitted, "data.demonstrations")
        changed = copy.deepcopy(fitted)
        set_value(changed, "data.demonstrations", {**record, key: value})
        assert written_of(changed)["names"] == names
        assert compose_notes(changed) == []
    told = form_support(fitted)["next"]
    assert "入れた記録の状態と操作の列に合わせて" in told[0]

    # 続けて動かしたずれを確認する例では, 動かないときのずれとも比べる
    measured = "動かないとしたときの 10 行先のずれ: " in (
        written_of(fitted)["measures"]
    )
    assert measured == (kind in ("world", "imitation"))
    assert ("「動かないとしたときの 10 行先のずれ」" in "".join(told)) == (
        measured
    )

    # 後から役割を選んでも同じ例になる
    later = attached(shaped(**FORMS[kind]), tmp_path / "later")
    assert written_of(answer(later, f"{PART}.role", COMPOSE)) == (
        written_of(fitted)
    )

    # 書き替えた式は, 記録を入れても残る
    own = answer(problem, f"{PART}.compose.uses", "動き: 今")
    assert written_of(attached(own, tmp_path / "own")) == written_of(own)
    table = tmp_path / "table.csv"
    pd.DataFrame({"位置": range(20), "力": range(20)}).to_csv(table)
    other = attach_data(fitted, str(table), copy_to=str(tmp_path / "copies"))
    assert written_of(other) == MOTION_DRAFTS[kind]


def test_last_actions_are_compared() -> None:
    """
    実演の最後の値が 0 に近くない列を返す. 大きさは, その列の全ての行と比べる
    """
    frame = pd.DataFrame({
        "episode": [0, 0, 0, 1, 1, 1], "stopped": [2.0, 1.0, 0.1, -2, -1, 0],
        "moving": [2.0, 1.0, -1.0, 2, 1, 1], "small": [0, 0, 1e-3, 0, 0, 1e-3],
        "still": 0.0, "unmeasured": [1.0, 1.0, np.nan, 1, 1, np.inf]
    })
    names = [*frame.columns[1:]]
    assert unstopped_columns(frame, "episode", names) == ["moving", "small"]


@pytest.mark.parametrize("kind", ["model", "rewards", "choices"])
def test_camera_records_keep_sample(kind: str, tmp_path: Path) -> None:
    """
    カメラのある記録に合わせた例の無い種類では, 初めの例を残し, 書き直す名前と, 次
    の時刻の写真の書き方を伝える
    """
    pytest.importorskip("ml_eda")
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    seen = attached(problem, tmp_path, ("top",))
    assert written_of(seen) == MOTION_DRAFTS[kind]
    told = form_support(seen)["next"]
    assert "合わせて" not in told[0]
    assert (
        "カメラのある記録に合わせた例は、まだありません。例の列の名前を、入れた記"
        "録の名前 (state、action) に書き直してください。1 回の実演ごとの番号は "
        "episode です。次の時刻の写真は「次の写真: image の次の行, episode ごと」"
        "と書くと使えます。"
    ) in told


@pytest.mark.parametrize(("values", "spread"), [
    ([100, 341, 220], [220, 98]), ([0.1234, 0.1236], [0.1235, 0.0001]),
    ([0.3, 0.3], [0.3, 1]), ([0.1] * 1000, [0.1, 1]),
    ([-0.001, 0.0, -2.0, 2.0], [0, 1.4]),
    ([np.inf, 100, 341, np.nan, 220, -np.inf], [220, 98])
])
def test_spread_is_short(values: list, spread: list) -> None:
    """
    中心と幅は, 読める桁の数に丸める. 動かさない軸の幅は 0 でなく 1 にし, 測れ
    なかった行 (欠けた値と無限大) は数えない
    """
    found = spread_of(pd.Series(values))
    assert found == pytest.approx(spread)
    assert "-0" not in [f"{value:g}" for value in found]


@pytest.mark.parametrize(("rows", "value", "fits"), [
    ([3], np.inf, True), ([3], np.nan, True), (None, np.nan, False)
])
def test_unmeasured_rows_are_attached(
    rows: Optional[list], value: float, fits: bool, tmp_path: Path
) -> None:
    """
    測れなかった行のある記録も入れられ, 例は残りの行の値に合う. 状態の列に値が
    1 つも無ければ, 記録に合わせない
    """
    pytest.importorskip("ml_eda")
    root = test_demonstrations.write_records(tmp_path / "robot", tasks=1)
    file = next((root / "data").rglob("*.parquet"))
    table = pd.read_parquet(file)
    table["observation.state"] = [
        [value, state[1]] if rows is None or number in rows else state
        for number, state in enumerate(table["observation.state"])
    ]
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS["world"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    names = written_of(problem)["names"]
    assert "nan" not in names and "inf" not in names
    assert (names != MOTION_DRAFTS["world"]["names"]) == fits
    assert (compose_faults(problem) == []) == fits


@pytest.mark.parametrize("kind", ["world", "imitation"])
def test_unmeasured_rows_cut_the_episode(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    測れなかった行があっても, 1 回の動作がそこで切れるだけで, 離れた行や別の動作
    の行とは組にならない
    """
    eda = pytest.importorskip("ml_eda")

    # 状態は, 動作の番号と, その中の行の番号
    monkeypatch.setattr(test_demonstrations, "LENGTH", 40)
    root = test_demonstrations.write_records(tmp_path / "robot", tasks=1)
    file = next((root / "data").rglob("*.parquet"))
    table = pd.read_parquet(file)
    for row, name, value in (
        (15, "observation.state", [np.nan, 15.0]),
        (40 + 20, "observation.state", [1.0, np.nan]),
        (80, "action", [2.0, np.nan, 0.0, 0.3])
    ):
        table.at[row, name] = value
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    rows = pd.concat(eda.prepare(data, start["recipe"]).frames.values())
    assert np.isfinite(rows.select_dtypes("number")).all(axis=None)

    # 状態は今と次と 10 行先の 3 つの組, 動作の始めの操作は 1 つの組から抜ける
    # まねる例は, 何行も先の値を端で繰り返すので, 次の行が無い最後の行だけを除く
    kept = 39 if kind == "imitation" else 30
    assert len(rows) == test_demonstrations.EPISODES * kept - (3 + 3 + 1)
    for offset in (1, 10):
        assert (rows[f"state_x_next{offset}"] == rows["state_x"]).all()
        assert (rows[f"state_y_next{offset}"] == (
            rows["state_y"] + offset
        ).clip(upper=39)).all()


@pytest.mark.parametrize("kind", KINDS)
def test_fitted_draft_is_trained(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    記録を入れるだけで, 欄に何も書かずに学習の終わりまで通る
    """
    for module in TRAINING:
        pytest.importorskip(module)

    # 10 行先まで続く長さの実演
    monkeypatch.setattr(test_demonstrations, "LENGTH", 25)
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    problem = attached(problem, tmp_path)
    for key, value in (
        ("issue.pain", "動き方を決めたい。"), (f"{PART}.what", "動き方"),
        (f"{PART}.baseline", "今の動かし方"),
        ("verification.success", "今の動かし方より良い")
    ):
        problem = answer(problem, key, value)
    _, measures = train(problem, tmp_path, "trainer.epochs=2")
    assert measures and all(map(np.isfinite, measures.values()))


@pytest.mark.parametrize(("outcomes", "rating"), [
    ({}, {}), ({"reward": [0.1, 0.4, 0.2]}, {"reward": "reward"}),
    ({"reward": [0, 0, 1]}, {"success": "reward"}),
    ({"reward": [0, 0, 0], "success": [0, 1, 1]}, {"success": "success"}),
    ({"reward": [-1, 0, 1], "success": [0, 0, 1]}, {"reward": "reward"}),
    ({"reward": [0, 0, 0], "success": [0, 0, 0]}, {}),
    ({"reward": [0, np.nan, 1]}, {"success": "reward"}),
    ({"reward": [np.nan, np.inf, 1]}, {}),
])
def test_rating_column_is_chosen(outcomes: dict, rating: dict) -> None:
    """
    報酬の列は, 成功した行にだけ 1 が付くものと, 数の報酬を分ける. どの行も同じ
    値なら, 学ぶことが無いので使わない
    """
    assert rating_of(pd.DataFrame(outcomes)) == rating


@pytest.mark.parametrize("sparse", [False, True])
def test_recorded_rewards_are_used(sparse: bool, tmp_path: Path) -> None:
    """
    報酬の入った記録では, 記録の報酬の列をそのまま使い, 目標を書かせない
    """
    pytest.importorskip("ml_eda")
    root = test_demonstrations.write_records(tmp_path / "robot", tasks=1)
    for file in (root / "data").rglob("*.parquet"):
        table = pd.read_parquet(file)
        step = table["frame_index"]
        table["next.reward"] = (step == step.max()) * 1.0 if sparse else (
            -step * 0.5
        )
        table.to_parquet(file, index=False)
    place = root / "meta" / "info.json"
    info = json.loads(place.read_text(encoding="utf-8"))
    info["features"]["next.reward"] = {
        "dtype": "float32", "shape": [1], "names": None
    }
    place.write_text(json.dumps(info), encoding="utf-8")
    problem = answer(shaped(**FORMS["rewards"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    assert compose_faults(problem) == compose_notes(problem) == []
    names = written_of(problem)["names"]
    assert ("次の成功: reward の次の行" in names) == sparse
    assert ("報酬 = (reward - 報酬の中心) / 報酬の幅" in names) != sparse
    told = "".join(form_support(problem)["next"])
    assert ("成功した行にだけ付く報酬として" in told) == sparse
    assert "目標" not in names and "目標" not in told
