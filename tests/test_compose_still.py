"""
カメラのあるロボットの記録で, 操作が次に向かう場所なら, 今の状態のまま動かないと
答えたときの差も, 写真を見て動く式の例の確認に入ることを確認するテスト
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, get_value, record_project
)
from ml_quest.compose_motion_drafts import STILL_NAME
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.demonstrations import spread_of, still_columns
from ml_quest.questions import AHEAD
from ml_quest.support import form_support
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_rows import train
from test_compose_training import TRAINING
from test_demonstrations import EPISODES, LENGTH

# 関節の名前と, 1 行に動く量
JOINTS = ["肩", "肘", "motor_2"]
SPEEDS = np.array([0.3, -0.2, 0.1])


def recorded(root: Path, names: list[str], moved: bool = False) -> dict:
    """
    写真を見て実演をまねる課題に, 関節の角度を状態とする記録を入れる関数

    Parameters
    ----------
    root: Path
        記録を作る場所
    names: list[str]
        状態の名前 (関節の名前でないものは, 操作に無い量)
    moved: bool = False
        操作を, 次に向かう角度でなく, 今から動かす量にするか

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    records = test_demonstrations.write_records(root / "robot", ("top",), 1)
    file = next((records / "data").rglob("*.parquet"))
    table = pd.read_parquet(file)

    # 実演ごとに違う角度から, 同じ速さで動く. 向かう角度は, 1 行に動く量のおよそ 2
    # 倍だけ先
    rng = np.random.default_rng(0)
    begin = np.repeat(rng.normal(size=(EPISODES, len(JOINTS))), LENGTH, axis=0)
    angles = begin + table["frame_index"].to_numpy()[:, None] * SPEEDS
    held = {name: angles[:, place] for place, name in enumerate(JOINTS)}
    table["observation.state"] = np.stack([
        held.get(name, rng.normal(size=len(table))) for name in names
    ], axis=1).tolist()
    ways = rng.normal(1, 0.2, size=angles.shape) * SPEEDS * 2
    table["action"] = (ways if moved else angles + ways).tolist()
    table.to_parquet(file, index=False)
    about = records / "meta" / "info.json"
    info = json.loads(about.read_text(encoding="utf-8"))
    for key, given in (("observation.state", names), ("action", JOINTS)):
        info["features"][key] |= {"shape": [len(given)], "names": given}
    about.write_text(json.dumps(info), encoding="utf-8")
    problem = answer(shaped(**FORMS["pictures"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(records),
                          copy_to=str(root / "copies"))

    return problem


@pytest.mark.parametrize(("names", "steps", "written"), [
    (JOINTS, 1, "(state - 操作の中心) / 操作の幅"),
    (["電流", *JOINTS, "温度"], 1, "(state[:, 1:4] - 操作の中心) / 操作の幅"),
    (["電流", *JOINTS], 4,
     "(reshape(state[:, 1:4], -1, 1, 3) - 操作の中心) / 操作の幅")
])
def test_staying_is_compared(
    names: list[str], steps: int, written: str, tmp_path: Path
) -> None:
    """
    操作と同じ名前の列が状態にあれば, まとめる歩数がいくつでも, 動かないと答えた
    ときの差を確認に足し, 見方を伝える
    """
    problem = recorded(tmp_path, names)
    if steps > 1:
        problem = attach_data(
            answer(problem, AHEAD, steps), str(tmp_path / "robot"),
            copy_to=str(tmp_path / "copies")
        )
    assert f"\n{STILL_NAME}: sqrt(mean((先の操作 - {written})^2))\n" in (
        written_of(problem)["measures"]
    )
    assert compose_faults(problem) == compose_notes(problem) == []
    assert f"「{STILL_NAME}」は" in "".join(form_support(problem)["next"])


@pytest.mark.parametrize(("names", "moved"), [
    (JOINTS, True), (["x", "y", "z"], False), (JOINTS[::-1], False),
    (JOINTS[:2], False)
])
def test_other_records_are_not_compared(
    names: list[str], moved: bool, tmp_path: Path
) -> None:
    """
    操作が動かす量の記録と, 状態の列の名前か並びが操作と違う記録では, 比べられない
    ので, 確認に足さない
    """
    problem = recorded(tmp_path, names, moved)
    assert STILL_NAME not in written_of(problem)["measures"]
    assert STILL_NAME not in "".join(form_support(problem)["next"])
    assert compose_faults(problem) == compose_notes(problem) == []


@pytest.mark.parametrize(("kind", "same"), [
    ("向かう角度", True), ("1 つの関節だけずれて止まる", True),
    ("動かす量", False), ("指だけ向かう角度", False),
    ("角度と同じ向きに動かす量", False)
])
def test_values_tell_the_meaning(kind: str, same: bool) -> None:
    """
    状態と操作の名前が同じでも, 値の近さから, 操作が次に向かう場所と言えるときだけ
    比べる
    """
    rng = np.random.default_rng(0)
    angles, noise = rng.normal(size=(2, 500, len(JOINTS)))
    aims = angles + 0.3 * noise
    if kind == "1 つの関節だけずれて止まる":
        angles[:, 0] *= 0.01
        aims[:, 0] = 0.03 + 0.01 * noise[:, 0]
    elif kind == "動かす量":
        aims = 0.5 * noise
    elif kind == "指だけ向かう角度":
        aims[:, :2] = 0.5 * noise[:, :2]
    elif kind == "角度と同じ向きに動かす量":
        aims = 0.6 * angles + 0.8 * noise
    states = [f"state_{name}" for name in JOINTS]
    targets = [f"action_{name}" for name in JOINTS]
    frame = pd.DataFrame(np.hstack([angles, aims]), columns=states + targets)

    # 測れなかった時刻があっても, 残りの時刻で決める
    frame.iloc[3, 0], frame.iloc[5, 4] = np.nan, np.inf
    record = {
        "state": states, "action": {"names": JOINTS},
        "sizes": {name: spread_of(frame[name]) for name in frame}
    }
    assert still_columns(frame, record, targets) == (states if same else [])


@pytest.mark.parametrize("steps", [1, 3])
def test_staying_is_measured(steps: int, tmp_path: Path) -> None:
    """
    学習の結果に出る差は, テスト用の表の, 今の状態と先の操作から計算したものと同じ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    eda = pytest.importorskip("ml_eda")
    problem = recorded(tmp_path, ["電流", *JOINTS])
    if steps > 1:
        problem = attach_data(
            answer(problem, AHEAD, steps), str(tmp_path / "robot"),
            copy_to=str(tmp_path / "copies")
        )
    problem = finished(problem)
    _, measures = train(problem, tmp_path, "trainer.epochs=1")
    place = record_project(problem, tmp_path / "project")["project"]["dataset"]
    table = eda.load_dataset(place).frames["test"]
    sizes = get_value(problem, "data.demonstrations.sizes")
    gaps = [
        (table[column] - table[f"state_{joint}"])
        / sizes[f"action_{'0_' if steps > 1 else ''}{joint}"][1]
        for joint in JOINTS
        for column in table.filter(regex=f"^action_.*{joint}$")
    ]
    assert len(gaps) == steps * len(JOINTS)
    assert measures[STILL_NAME] == pytest.approx(
        np.sqrt(np.square(gaps).mean()), rel=1e-4
    )
