"""
ロボットの記録で, 動作の配列を仮に求めたい配列にするテスト
"""
import copy
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    answer, attach_data, check, questions, reread_data, stale_reading
)
from ml_quest.array_actions import action_of, is_later, next_names
from ml_quest.array_sets import sets_record
from ml_quest.array_tables import PACKS
from ml_quest.problem import get_value
from ml_quest.questions import SETS, SOUGHT, SOUGHT_TITLE
from test_array_tables import (
    NAMES, ROLE, STEPS, labels, started, told, trained, usable, write_log
)
from test_compose_training import TRAINING

np = pytest.importorskip("numpy")

# D4RL の形の記録
LOG = {"observations": (11,), "actions": (3,), "rewards": (),
       "terminals": (), "next_observations": (11,)}

# 記録の置き方. 1 つの .npz, 配列ごとの .npy, 配列ごとのフォルダ, 回ごとの .npz
WAYS = ("npz", "files", "folders", "runs")


def placed(folder: Path, shapes: dict, way: str) -> Path:
    """
    名前ごとの配列を, 置き方を変えて書く関数

    Parameters
    ----------
    folder: Path
        書く場所
    shapes: dict
        名前から 1 件の形
    way: str
        WAYS の置き方

    Returns
    ----------
    path: Path
        入れるファイルかフォルダ
    """
    pytest.importorskip("ml_eda")
    numbers = np.random.default_rng(0)
    arrays = {name: numbers.normal(size=(STEPS, *shape)).astype("float32")
              for name, shape in shapes.items()}
    path = folder / "log"
    path.mkdir(parents=True, exist_ok=True)
    if way == "npz":
        path = path / "log.npz"
        np.savez(path, **arrays)
    elif way == "files":
        for name, values in arrays.items():
            np.save(path / f"{name}.npy", values)
    elif way == "folders":
        for name, values in arrays.items():
            (path / name).mkdir(exist_ok=True)
            for index, value in enumerate(values):
                np.save(path / name / f"{index:03}.npy", value)
    else:
        for index in range(10):
            np.savez(path / f"run_{index:02}.npz", **{
                name: values[index * 4:index * 4 + 4]
                for name, values in arrays.items()
            })

    return path


def origins(problem: dict) -> dict:
    """
    式で使う名前から, 元の配列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: dict
        array と target の, 元の名前
    """
    names = {name: item["origin"] for name, item
             in problem["data"]["shapes"].items() if "origin" in item}

    return names


def drafted(problem: dict) -> list[str]:
    """
    入った式の例の, 説明の行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: list[str]
        「式で使うもの」の, # で始まる行
    """
    lines = [line for line in (get_value(problem, NAMES) or "").splitlines()
             if line.startswith("#")]

    return lines


def made_before(problem: dict) -> dict:
    """
    動作を仮に求めるようになる前の, 読み方の記録にした問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        動作の配列のあるデータを入れた問題の設定

    Returns
    ----------
    problem: dict
        読み方の記録と設定と例を除いた問題の設定
    """
    problem = copy.deepcopy(problem)
    record = problem["data"]["reading"]["sets"]
    del record["acts"]
    for item in record["readings"]:
        item.pop("action", None)
    for name in ("input", "target"):
        problem["data"]["options"].pop(name, None)

    return problem


@pytest.mark.parametrize("names, action", [
    (["obs", "action"], "action"), (["actions", "observations"], "actions"),
    (["qpos", "prev_action", "action"], "action"),
    (["state", "robot_action"], "robot_action"),
    (["robotState", "robotAction"], "robotAction"),
    (["action", "robot_action", "obs"], "action"),
    (["left_action", "right_action", "obs"], None),
    (["obs", "action_mean"], None), (["obs", "next_action"], None),
    (["obs", "last_action"], None), (["transaction", "obs"], None),
    (["力", "動いた量"], None)
])
def test_action_is_found(names: list[str], action: Optional[str]) -> None:
    """
    action か actions の語で終わる名前だけを, 動作の配列とみなす
    """
    assert action_of(names) == action


def test_later_values_are_found() -> None:
    """
    次の状態, 報酬, 終わったかの印を, 動作の後で分かる値とみなす
    """
    assert [name for name in [
        *LOG, "nextObs", "dones", "timeouts", "context", "reward_to_go",
        "prev_action"
    ] if is_later(name)] == ["rewards", "terminals", "next_observations",
                             "nextObs", "dones", "timeouts", "reward_to_go"]
    assert next_names([*LOG, "nextObs", "next_action"]) == [
        "next_observations", "nextObs"
    ]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("material", ["trajectory", "field"])
def test_action_is_sought(tmp_path: Path, way: str, material: str) -> None:
    """
    どの置き方でも, 観測から動作を求める式の例が入る. 次の状態や報酬は例の入力に入れ
    ず, 仮に選んだことと選び直す所を伝える
    """
    source = placed(tmp_path, LOG, way)
    problem = attach_data(started(materials=(material,)), str(source))
    assert drafted(problem)[:2] == [
        "# 入れた配列に合わせてあります。F は、observations から actions を求めるモデル"
        "です",
        "# next_observations、rewards、terminals は、actions の後で分かる値なので、F "
        "に渡していません。渡すなら、モデルの行と F(…) の両方に、同じ順で名前を足し"
        "ます"
    ]
    assert origins(problem) == {"array": "observations", "target": "actions"}
    assert labels(problem, SOUGHT)["actions"] == (
        "actions (名前から、仮に求めたい配列としました)"
    )
    assert told(problem, "仮に") == [("info", (
        "名前から、仮に actions を求めたい配列としました。違うなら、"
        f"「{SOUGHT_TITLE}」で選び直してください。"
    ))]
    assert stale_reading(problem) == []
    assert reread_data(problem) == problem

    # 例の説明のとおりに足せば, 除いた値も使える
    fuller = get_value(problem, NAMES).replace(
        "モデル array", "モデル array, next_observations, rewards"
    ).replace("F(array", "F(array, next_observations, rewards")
    fuller = answer(problem, NAMES, fuller)
    assert not [item for item in check(fuller) if item["level"] == "error"
                and ".compose." in item["id"]]

    # 次の状態の配列があれば, 選び直す所を問いの説明でも伝える
    [text] = [item["help"] for item in questions(problem)
              if item["id"] == SOUGHT]
    assert text.endswith(
        "次の状態 (next_observations) を求めるなら、ここで選び直します。"
    )
    problem = answer(problem, SOUGHT, "next_observations")
    assert stale_reading(problem) == [SOUGHT]
    problem = reread_data(problem)
    assert "から next_observations を求める" in drafted(problem)[0]
    assert "actions" in drafted(problem)[0] and len(drafted(problem)) == 1
    assert told(problem, "仮に") == [] and stale_reading(problem) == []


@pytest.mark.parametrize("way", WAYS)
def test_pair_without_next_state(tmp_path: Path, way: str) -> None:
    """
    観測と動作の 2 つだけでも, 名前の順に関わらず動作を求める. 次の状態の配列が無けれ
    ば, 問いの説明は元のまま
    """
    source = placed(tmp_path, {"action": (4,), "obs": (10,)}, way)
    problem = attach_data(started(), str(source))
    assert origins(problem) == {"array": "obs", "target": "action"}
    [text] = [item["help"] for item in questions(problem)
              if item["id"] == SOUGHT]
    assert "次の状態" not in text
    assert len(drafted(problem)) == 1


@pytest.mark.parametrize("way", WAYS)
def test_earlier_direction_is_kept(tmp_path: Path, way: str) -> None:
    """
    前に作った問題は, 求めたい配列を選んであっても選んでいなくても, 読み直しと入れ直し
    で向きを変えない
    """
    source = placed(tmp_path, {"action": (4,), "obs": (10,)}, way)
    problem = made_before(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies")
    ))
    assert stale_reading(problem) == []
    for again in (
        reread_data(problem), attach_data(problem, str(source)),
        attach_data(problem, str(source), copy_to=str(tmp_path / "copies"))
    ):
        assert origins(again) == {"array": "action", "target": "obs"}
        assert "acts" not in sets_record(again)
        assert stale_reading(again) == [] == told(again, "仮に")
    chosen = reread_data(answer(problem, SOUGHT, "action"))
    assert origins(reread_data(chosen)) == {"array": "obs", "target": "action"}


def test_two_arrays_can_be_turned(tmp_path: Path) -> None:
    """
    場と答えた課題でも, 2 つの配列だけの .npz で求めたい配列を選び直せる. この決まりの
    前に読んだ問題は, 記録も読み方も変えない
    """
    source = write_log(tmp_path / "log.npz", {
        "pressure": (8, 8), "velocity": (8, 8)
    })
    problem = attach_data(started(materials=("field",)), str(source))
    assert labels(problem, SETS) == {}
    assert labels(problem, SOUGHT) == {
        "pressure": "pressure",
        "velocity": "velocity (名前から決められないので、仮に求めたい配列とし"
                    "ました)"
    }
    assert "pressure から velocity を求める" in drafted(problem)[0]
    turned = reread_data(answer(problem, SOUGHT, "pressure"))
    assert "velocity から pressure を求める" in drafted(turned)[0]
    assert stale_reading(turned) == []

    for name in (PACKS, "sets"):
        del problem["data"]["reading"][name]
    again = reread_data(problem)
    assert again == problem and stale_reading(again) == []
    assert labels(again, SOUGHT) == {}


def test_written_action_stays_usable(tmp_path: Path) -> None:
    """
    動作の配列の名前を式に書くと, 正解にせずに読み直し, その名前で使える
    """
    source = placed(tmp_path, {"qpos": (7,), "qvel": (7,), "action": (7,)},
                    "npz")
    problem = attach_data(started(), str(source))
    assert [*usable(problem)] == ["array", "target", "qvel"]
    written = answer(problem, NAMES, "合計 = array + qvel + action")
    for field in ("terms", "measures", "uses"):
        written = answer(written, f"ml.parts.0.compose.{field}", None)
    assert stale_reading(written) == [NAMES]
    written = reread_data(written)
    assert [*usable(written)] == ["array", "qvel", "action"]
    assert stale_reading(written) == [] == told(written, "仮に")

    # 先に書いてから入れても同じ
    early = answer(started(), NAMES, "合計 = array + qvel + action")
    early = attach_data(early, str(source))
    assert [*usable(early)] == ["array", "qvel", "action"]
    assert stale_reading(early) == []

    # 正解を使う式なら, 動作を正解にする
    aimed = answer(problem, NAMES, "差 = array - target\naction の差 = 差")
    assert stale_reading(aimed) == []


@pytest.mark.parametrize("way", WAYS)
def test_single_value_is_not_guessed(tmp_path: Path, way: str) -> None:
    """
    動作が 1 件に 1 つの値なら, 動きの種類の番号のこともあるので, 仮に選ばない. 自分で
    選べば, 報酬を除いた例が入る
    """
    source = placed(tmp_path, {"obs": (4,), "action": (), "reward": ()}, way)
    if way == "runs":
        for index in range(10):
            np.savez(source / f"run_{index:02}.npz", obs=np.arange(4.) + index,
                     action=index % 3, reward=index / 7)
    problem = attach_data(started(), str(source))
    assert usable(problem) == {"array": [1, 4], "action": [1], "reward": [1]}
    assert get_value(problem, NAMES) is None
    assert told(problem, "仮に") == [] and stale_reading(problem) == []
    assert reread_data(problem) == problem
    if "action" in labels(problem, SOUGHT):
        problem = reread_data(answer(problem, SOUGHT, "action"))
        assert "obs から action を求める" in drafted(problem)[0]
        assert drafted(problem)[1].startswith("# reward は、action の後で分かる")


@pytest.mark.parametrize("way", WAYS)
def test_other_roles_are_unchanged(tmp_path: Path, way: str) -> None:
    """
    予測に使う課題では今までの向きで読む. 役割を替えると, 読み直しを求める
    """
    source = placed(tmp_path, {"action": (4,), "obs": (10,)}, way)
    problem = answer(started("predict", ("field",)), "ml.parts.0.target.kind",
                     "array")
    problem = attach_data(problem, str(source))
    assert origins(problem) == {"array": "action", "target": "obs"}
    for role, target in (("compose", "action"), ("predict", "obs")):
        problem = answer(problem, ROLE, role)
        assert stale_reading(problem) == [ROLE]
        problem = reread_data(problem)
        assert origins(problem)["target"] == target
        assert stale_reading(problem) == []


def test_log_folder_reaches_inference(tmp_path: Path) -> None:
    """
    次の状態や報酬も入れたフォルダから, 何も選ばずに, 観測から動作を決めるモデルを学
    習し, 観測だけの新しい記録に動作を出せる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    numbers = np.random.default_rng(0)
    seen = numbers.uniform(-1.5, 1.5, (600, 11))
    push = np.sin(seen[:, :3]) - 0.4 * seen[:, 3:6]
    log = {"observations": seen, "actions": push,
           "next_observations": seen + 0.1 * numbers.normal(size=seen.shape),
           "rewards": -(push ** 2).sum(axis=1),
           "terminals": (numbers.random(600) < 0.02)}
    for name, count in (("log", slice(None, -8)), ("new", slice(-8, None))):
        (tmp_path / name).mkdir()
        for key, values in log.items():
            if name == "log" or key == "observations":
                np.save(tmp_path / name / f"{key}.npy",
                        values[count].astype("float32"))
    problem = attach_data(started(), str(tmp_path / "log"),
                          copy_to=str(tmp_path / "copies"))
    made = trained(problem, tmp_path, "new")
    truth = push[-8:]
    assert np.linalg.norm(made - truth) < 0.3 * np.linalg.norm(truth)
