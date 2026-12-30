"""
ロボットの記録で, 次の状態や報酬を求めるときの式の例のテスト
"""
from pathlib import Path

import pytest

from ml_quest import (
    answer, attach_data, check, reread_data, stale_reading
)
from ml_quest.array_actions import follows_action
from ml_quest.array_sets import sets_record
from ml_quest.problem import get_value
from ml_quest.questions import SOUGHT
from test_array_actions import WAYS, drafted, made_before, origins, placed
from test_array_tables import NAMES, started, trained
from test_compose_training import TRAINING

np = pytest.importorskip("numpy")

# 腕の記録. 次の状態を 2 つに分けて残してある
ARM = {"next_qpos": (7,), "next_qvel": (7,), "qpos": (7,), "qvel": (7,),
       "action": (7,), "reward": (), "done": ()}


def chosen(source: Path, goal: str) -> dict:
    """
    記録を入れて, 求めたい配列を選び直した問題の設定を作る関数

    Parameters
    ----------
    source: Path
        記録
    goal: str
        求めたい配列の名前

    Returns
    ----------
    problem: dict
        読み直した問題の設定
    """
    problem = attach_data(started(), str(source))
    problem = reread_data(answer(problem, SOUGHT, goal))
    assert stale_reading(problem) == []
    assert reread_data(problem) == problem

    return problem


@pytest.mark.parametrize("name, follows", [
    ("next_obs", True), ("rewards", True), ("done", True),
    ("next_action", False), ("action", False), ("obs", False)
])
def test_results_are_told_apart(name: str, follows: bool) -> None:
    """
    次の状態と報酬と終わりの印だけを, 動作の結果とみなす
    """
    assert follows_action(name) is follows


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("goal, later", [
    ("next_qvel", {"next_qpos", "reward", "done"}),
    ("reward", {"next_qpos", "next_qvel", "done"})
])
def test_results_are_not_given(
    tmp_path: Path, way: str, goal: str, later: set
) -> None:
    """
    次の状態か報酬を求めるときは, 同じ時に分かる値を例の入力に入れない. 名前の順で先
    頭になる次の状態も, 先頭の入力にしない. 自分で足せば使える
    """
    problem = chosen(placed(tmp_path, ARM, way), goal)
    assert origins(problem)["array"] == "qpos"
    first, second = drafted(problem)
    given = first.split("F は、")[1].split(" から ")[0].split("、")
    assert {*given} == {"qpos", "qvel", "action"}
    assert first.endswith(f"から {goal} を求めるモデルです")
    names, text = second[2:].split(" は、", 1)
    assert {*names.split("、")} == later
    assert text == (
        "action の後で分かる値なので、F に渡していません。渡すなら、モデルの行と F(…) "
        "の両方に、同じ順で名前を足します"
    )

    fuller = get_value(problem, NAMES).replace(
        "モデル array", "モデル array, done"
    ).replace("F(array", "F(array, done")
    fuller = answer(problem, NAMES, fuller)
    assert not [item for item in check(fuller) if item["level"] == "error"
                and ".compose." in item["id"]]


@pytest.mark.parametrize("way", WAYS)
def test_other_goals_are_unchanged(tmp_path: Path, way: str) -> None:
    """
    動作の結果でないものを求めるときと, 動作の配列が無い記録では, 全ての値を例の入力
    に入れる
    """
    problem = chosen(placed(tmp_path / "arm", ARM, way), "qpos")
    [text] = drafted(problem)
    assert "next_qvel" in text and "reward" in text

    still = {name: shape for name, shape in ARM.items() if name != "action"}
    problem = chosen(placed(tmp_path / "still", still, way), "next_qvel")
    [text] = drafted(problem)
    assert "next_qpos" in text and "reward" in text


@pytest.mark.parametrize("way", WAYS)
def test_earlier_formula_is_unchanged(tmp_path: Path, way: str) -> None:
    """
    前に次の状態を選んで作った問題は, 読み直しと入れ直しで, 配列の名前と式を変えない
    """
    source = placed(tmp_path, ARM, way)
    problem = made_before(chosen(source, "next_qvel"))
    problem["data"]["options"]["target"] = "next_qvel"
    del problem["data"]["reading"]["sets"]["leads"]
    problem = reread_data(problem)
    assert "acts" not in sets_record(problem)
    first = "next_qpos" if way == "npz" else "action"
    assert origins(problem)["array"] == first
    text = get_value(problem, NAMES)
    for again in (reread_data(problem), attach_data(problem, str(source))):
        assert origins(again) == origins(problem)
        assert get_value(again, NAMES) == text

    # 動作を仮に選ぶようになった後で, この決まりの前に作った問題
    later = chosen(source, "next_qvel")
    del later["data"]["reading"]["sets"]["leads"]
    del later["data"]["options"]["input"]
    text = "F: モデル array, reward -> target と同じ\n予測 = F(array, reward)"
    later = reread_data(answer(later, NAMES, text))
    assert origins(later)["array"] == first
    assert get_value(later, NAMES) == text
    assert reread_data(later) == later and stale_reading(later) == []


def test_next_state_reaches_inference(tmp_path: Path) -> None:
    """
    次の状態を選び直すだけで, 状態と動作から次の状態を求めるモデルを学習し, 状態と動
    作だけの新しい記録に次の状態を出せる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    numbers = np.random.default_rng(0)
    seen = numbers.uniform(-1.5, 1.5, (1200, 6))
    push = numbers.normal(size=(1200, 3))
    speed = 0.8 * seen[:, 3:] + 0.4 * push - 0.5 * np.sin(seen[:, :3])
    after = np.concatenate([seen[:, :3] + 0.2 * speed, speed], axis=1)
    log = {"observations": seen, "actions": push, "next_observations": after,
           "rewards": -(after ** 2).sum(axis=1)}
    np.savez(tmp_path / "log.npz", **{
        name: values[:-8].astype("float32") for name, values in log.items()
    })
    np.savez(tmp_path / "new.npz", **{
        name: log[name][-8:].astype("float32")
        for name in ("observations", "actions")
    })
    problem = attach_data(started(), str(tmp_path / "log.npz"),
                          copy_to=str(tmp_path / "copies"))
    problem = reread_data(answer(problem, SOUGHT, "next_observations"))
    made = trained(problem, tmp_path, "new.npz")
    truth = after[-8:]
    assert np.linalg.norm(made - truth) < 0.3 * np.linalg.norm(truth)
