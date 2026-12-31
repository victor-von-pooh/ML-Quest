"""
ロボットの記録で, 次の状態や報酬を求めるときの式の例のテスト
"""
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    answer, attach_data, check, questions, recipe_from, reread_data,
    stale_reading
)
from ml_quest.array_actions import follows_action, is_behind, state_pairs
from ml_quest.array_sets import sets_record
from ml_quest.problem import get_value
from ml_quest.questions import SOUGHT, SOUGHT_TITLE
from test_array_actions import WAYS, drafted, made_before, origins, placed
from test_array_tables import (
    NAMES, labels, started, told, trained, trained_all
)
from test_compose_training import TRAINING

np = pytest.importorskip("numpy")

# 腕の記録. 次の状態を 2 つに分けて残してある
ARM = {"next_qpos": (7,), "next_qvel": (7,), "qpos": (7,), "qvel": (7,),
       "action": (7,), "reward": (), "done": ()}


# 例の, 確かめる値の欄と, 比べる相手の行の頭
MEASURES = NAMES.replace("names", "measures")
STAY = "今の値のまま変わらないと答えたときの"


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
def test_staying_is_compared(tmp_path: Path, way: str) -> None:
    """
    次の状態を求める例では, 組の今の状態をそのまま答えたときの相対誤差も並べる. 組の
    形が違うか, 報酬や動作を求めるなら並べない
    """
    source = placed(tmp_path / "arm", ARM, way)
    problem = chosen(source, "next_qvel")
    first, second = get_value(problem, MEASURES).splitlines()
    assert first.startswith("相対誤差 (小さいほど良い): norm(予測 - target)")
    given = second.removeprefix(f"{STAY}相対誤差: norm(").removesuffix(
        " - target) / norm(target)"
    )
    assert given == "qvel" or given.startswith("reshape(qvel, -1, 1, ")
    assert not [item for item in check(problem) if item["level"] == "error"
                and ".compose." in item["id"]]
    for goal in ("reward", "action"):
        text = get_value(chosen(source, goal), MEASURES)
        assert STAY not in text

    # 粗くした次の写真のように, 形が違えば引き算できない
    source = placed(tmp_path / "coarse", {
        "field": (8, 8), "next_field": (4, 4), "push": (3,)
    }, way)
    problem = attach_data(started(), str(source))
    assert origins(problem) == {"array": "field", "target": "next_field"}
    assert STAY not in get_value(problem, MEASURES)


@pytest.mark.parametrize("way", WAYS)
def test_other_goals_are_unchanged(tmp_path: Path, way: str) -> None:
    """
    動作の結果でないものを求めるときと, 動作の配列も, 次の状態と今の状態の組も無い記
    録では, 全ての値を例の入力に入れる
    """
    problem = chosen(placed(tmp_path / "arm", ARM, way), "qpos")
    [text] = drafted(problem)
    assert "next_qvel" in text and "reward" in text

    still = {"next_qvel": (7,), "force": (7,), "torque": (7,), "reward": ()}
    problem = chosen(placed(tmp_path / "still", still, way), "next_qvel")
    [text] = drafted(problem)
    assert "force" in text and "torque" in text and "reward" in text


@pytest.mark.parametrize("way", ["items", "npz", "files", "folders"])
def test_field_is_sought_from_states(tmp_path: Path, way: str) -> None:
    """
    1 件に 1 つの数の状態と場の記録で, 場を選び直すと, 次の状態を仮に求める前と同じ
    に, 数だけを条件の値にして場を求める式になる
    """
    shapes = {"pos": (), "next_pos": (), "field": (16, 16)}
    if way == "items":
        pytest.importorskip("ml_eda")
        numbers, source = np.random.default_rng(0), tmp_path / "log"
        source.mkdir()
        for index in range(30):
            np.savez(source / f"run_{index:02}.npz", **{
                name: numbers.normal(size=shape).astype("float32")
                for name, shape in shapes.items()
            })
    else:
        source = placed(tmp_path, shapes, way)
    if way in ("items", "folders"):
        first = attach_data(started(), str(source))
        assert "next_pos と同じ" in get_value(first, NAMES)
    problem = chosen(source, "field")
    [text] = drafted(problem)
    assert "から field (array) を求めるモデル" in text
    [model] = [line for line in get_value(problem, NAMES).splitlines()
               if line.startswith("F: ")]
    # 1 つの .npz だけは, 中に書いた順に並ぶ
    given = "pos, next_pos" if way == "npz" else "next_pos, pos"
    assert model == f"F: モデル {given} -> array と同じ"


@pytest.mark.parametrize("way", WAYS)
def test_earlier_formula_is_unchanged(tmp_path: Path, way: str) -> None:
    """
    前に次の状態を選んで作った問題は, 読み直しと入れ直しで, 配列の名前と式を変えない
    """
    source = placed(tmp_path, ARM, way)
    problem = made_before(chosen(source, "next_qvel"))
    problem["data"]["options"]["target"] = "next_qvel"
    del problem["data"]["reading"]["sets"]["leads"]

    # .npz では, 書いた順で先頭の次の状態が入力になっていた
    first = "next_qpos" if way == "npz" else "action"
    problem["data"]["reading"]["sets"]["readings"][0]["main"] = first
    problem = reread_data(problem)
    assert "acts" not in sets_record(problem)
    assert origins(problem)["array"] == first
    text = get_value(problem, NAMES)
    for again in (reread_data(problem), attach_data(problem, str(source))):
        assert origins(again) == origins(problem)
        assert get_value(again, NAMES) == text

    # 動作を仮に選ぶようになった後で, この決まりの前に作った問題
    later = chosen(source, "next_qvel")
    del later["data"]["reading"]["sets"]["leads"]
    del later["data"]["options"]["input"]
    later["data"]["reading"]["sets"]["readings"][0]["main"] = first
    text = "F: モデル array, reward -> target と同じ\n予測 = F(array, reward)"
    later = reread_data(answer(later, NAMES, text))
    assert origins(later)["array"] == first
    assert get_value(later, NAMES) == text
    assert reread_data(later) == later and stale_reading(later) == []


@pytest.mark.parametrize("names, pair", [
    (["next_qpos", "qvel", "qpos"], ("next_qpos", "qpos")),
    (["goal", "nextObs", "obs"], ("nextObs", "obs")),
    (["obs", "next_state"], None), (["reward", "next_reward"], None),
    (["obs", "goal"], None), (["next", "obs"], None),
    (["流量", "next_温度"], None), (["s1", "next_s2"], None),
    (["next", "_"], None), (["x1", "x2", "next_x1"], ("next_x1", "x1")),
    (["位置", "速度", "next_位置"], ("next_位置", "位置")),
    (["obs/image", "obs/pose", "next_obs/pose"],
     ("next_obs/pose", "obs/pose")),
    (["vel", "pos", "pos_next"], ("pos_next", "pos")),
    (["Robot0_EefPos", "next_robot0_eef_pos"],
     ("next_robot0_eef_pos", "Robot0_EefPos"))
])
def test_next_state_is_paired(
    names: list[str], pair: Optional[tuple[str, str]]
) -> None:
    """
    next を除くと同じ名前になる配列があるときだけ, 次の状態と今の状態の組とみなす
    """
    assert state_pairs(names) == ([] if pair is None else [pair])


@pytest.mark.parametrize("way", WAYS)
def test_next_state_is_sought(tmp_path: Path, way: str) -> None:
    """
    動作の配列が無くても次の状態があれば, 今の状態を先頭の入力にして, 次の状態を求め
    る式の例が入る. 同じ時に分かるほかの次の状態と報酬は例の入力に入れず, 選び直して
    も同じにする. 力を求めるなら, 次の状態も使う
    """
    source = placed(tmp_path, {
        "goal": (3,), "qpos": (7,), "qvel": (7,), "tau": (7,),
        "next_qpos": (7,), "next_qvel": (7,), "reward": ()
    }, way)
    problem = attach_data(started(), str(source))
    assert origins(problem) == {"array": "qpos", "target": "next_qpos"}
    assert "tau から next_qpos と next_qvel を求める" in drafted(problem)[0]
    assert drafted(problem)[1].startswith(
        "# reward は、next_qpos と同じ時に分かる値なので、F に渡していません。"
    )
    assert told(problem, "仮に") == [("info", (
        "名前から、仮に next_qpos と next_qvel を求めたい配列としました。1 つだけを"
        "求めるか、ほかの配列を求めるなら、"
        f"「{SOUGHT_TITLE}」で選び直してください。"
    ))]
    [text] = [item["help"] for item in questions(problem)
              if item["id"] == SOUGHT]
    assert text.endswith(
        "選ぶまでは、次の状態 (next_qpos、next_qvel) をまとめて求めます。"
    )
    assert [name for name, label in labels(problem, SOUGHT).items()
            if "仮に" in label] == ["next_qpos", "next_qvel"]
    assert [line.split(": ")[0] for line
            in get_value(problem, MEASURES).splitlines()] == [
        "next_qpos の相対誤差 (小さいほど良い)", f"{STAY} next_qpos の相対誤差",
        "next_qvel の相対誤差 (小さいほど良い)", f"{STAY} next_qvel の相対誤差"
    ]
    assert not [item for item in check(problem) if ".compose." in item["id"]]
    assert stale_reading(problem) == [] and reread_data(problem) == problem

    turned = reread_data(answer(problem, SOUGHT, "next_qvel"))
    assert origins(turned) == {"array": "qpos", "target": "next_qvel"}
    assert "goal、qvel、tau から next_qvel を求める" in drafted(turned)[0]
    assert drafted(turned)[1].startswith("# next_qpos、reward は、next_qvel と")
    assert stale_reading(turned) == []

    turned = reread_data(answer(problem, SOUGHT, "tau"))
    assert "next_qpos、next_qvel" in drafted(turned)[0]
    assert "tau を求める" in drafted(turned)[0]


@pytest.mark.parametrize("way", WAYS[:3])
@pytest.mark.parametrize("after", ["next_obs", "next_state"])
def test_only_next_state_is_sought(
    tmp_path: Path, way: str, after: str
) -> None:
    """
    配列が今と次の状態の 2 種類だけで, 並びと名前から正解が次の状態に決まるときも, 報
    酬と終わりの印は例の入力に入れない. この決まりの前に作った問題は変えない
    """
    source = placed(tmp_path, {
        "obs": (4,), after: (4,), "reward": (), "done": ()
    }, way)
    problem = attach_data(started(), str(source))
    assert origins(problem) == {"array": "obs", "target": after}
    first, unused = drafted(problem)
    assert f"obs から {after} を求める" in first
    assert "reward" in unused and "done" in unused
    assert f"{after} と同じ時に分かる値" in unused
    assert (STAY in get_value(problem, MEASURES)) is (after == "next_obs")
    assert told(problem, f"仮に {after} を求めたい配列としました")
    assert not [item for item in check(problem) if ".compose." in item["id"]]
    assert stale_reading(problem) == [] and reread_data(problem) == problem

    text = "F: モデル array, reward -> target と同じ\n予測 = F(array, reward)"
    earlier = answer(made_before(problem), NAMES, text)
    earlier = reread_data(earlier)
    assert "acts" not in sets_record(earlier)
    assert origins(earlier) == {"array": "obs", "target": after}
    assert get_value(earlier, NAMES) == text
    assert reread_data(earlier) == earlier and stale_reading(earlier) == []


@pytest.mark.parametrize("after, before, shapes", [
    ("next_image", "state", {"next_image": (8, 8), "state": (4,)}),
    ("temperature_end", "temperature_start",
     {"temperature_end": (8, 8), "temperature_start": (8, 8)})
])
def test_earlier_turn_is_kept(
    tmp_path: Path, after: str, before: str, shapes: dict
) -> None:
    """
    名前の順で後の時刻の配列が入力になっていた前の問題は, 読み直しても, レシピの読み
    方でも, 入力を前のままにする. 組の読み方の記録が無い問題でも同じ
    """
    source = placed(tmp_path, shapes, "npz")
    problem = attach_data(started(), str(source))
    for name in ("options", "reading"):
        problem["data"][name] = None if name == "options" else {}
    for name, origin in (("array", after), ("target", before)):
        problem["data"]["shapes"][name] = {
            "shape": [1, *shapes[origin]], "origin": origin
        }
    text = "F: モデル array -> target と同じ\n予測 = F(array)"
    problem = answer(problem, NAMES, text)
    again = reread_data(problem)
    assert origins(again) == {"array": after, "target": before}
    assert get_value(again, NAMES) == text
    assert recipe_from(problem)["load"]["options"]["input"] == after

    # 同じ場所のファイルを別の配列に替えたら, 前の名前は使わない
    np.savez(source, stress=np.ones((40, 8, 8)), label=np.ones((40, 2)))
    other = attach_data(problem, str(source))
    assert origins(other) == {"array": "stress", "target": "label"}


def test_later_side_is_told_from_names() -> None:
    """
    後の時刻の側の名前の見分け方が, ML-EDA と同じ. 1 語だけが違う組でなければ, 関係
    の無い名前は変えない
    """
    turned = [("next_obs", "obs"), ("nextObs", "obs"), ("次の状態", "状態"),
              ("temperature_end", "temperature_start"), ("end", "start"),
              ("endPos", "startPos"), ("final_u", "initial_u"),
              ("終わりの温度", "始めの温度"), ("変形後", "変形前"),
              ("u_after", "u_before"), ("output_1", "input_1")]
    apart = [("depth", "rgb"), ("clean", "noisy"), ("u_end", "v_start"),
             ("end_2", "start_1"), ("extent", "start"), ("texts", "obs"),
             ("後方", "速度"), ("weekend", "weekstart"),
             ("圧力_end", "温度_start")]
    for pairs, behind in ((turned, True), (apart, False)):
        for name, other in pairs:
            assert is_behind(name, [other]) is behind
            assert is_behind(other, [name]) is False
    eda = pytest.importorskip("ml_eda")
    copied = getattr(eda.filepairs, "is_behind", None)
    if copied is not None:
        assert [copied(name, [other]) for name, other in turned + apart] == [
            *[True] * len(turned), *[False] * len(apart)
        ]


@pytest.mark.parametrize("way", WAYS)
def test_named_answer_is_before_next_state(tmp_path: Path, way: str) -> None:
    """
    正解だと分かる名前の配列があれば, 次の状態があっても今までのように正解にする
    """
    source = placed(tmp_path, {
        "obs": (6,), "next_obs": (6,), "target": (6,)
    }, way)
    problem = attach_data(started(), str(source))
    assert origins(problem)["target"] == "target"
    assert "acts" not in sets_record(problem)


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

    # 状態をそのまま答えるより近いことが, 結果の値でも分かる
    [run] = (tmp_path / "project/outputs/compose").glob("*/*/inference")
    [row] = [item["rows"][0] for item in pytest.importorskip(
        "ml_found"
    ).load_evaluations(str(run.parent)) if item["name"] == "measures"]
    stayed = np.linalg.norm(seen - after) / np.linalg.norm(after)
    assert row[f"{STAY}相対誤差"] == pytest.approx(stayed, rel=0.1)
    assert row["相対誤差"] < 0.5 * stayed


def test_joined_states_reach_inference(tmp_path: Path) -> None:
    """
    何も選ばずに, 位置と速度から次の位置と次の速度を 1 度に求めるモデルを学習し, 今の
    状態だけの新しい記録に 2 つとも出せる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    numbers = np.random.default_rng(0)
    spot, speed = numbers.uniform(-1.5, 1.5, (2, 1200, 3))
    speed *= 5
    after = 0.9 * speed - 2 * np.sin(spot)
    log = {"qpos": spot, "qvel": speed, "next_qpos": spot + 0.2 * after,
           "next_qvel": after}
    np.savez(tmp_path / "log.npz", **{
        name: values[:-8].astype("float32") for name, values in log.items()
    })
    np.savez(tmp_path / "new.npz", **{
        name: log[name][-8:].astype("float32") for name in ("qpos", "qvel")
    })
    problem = attach_data(started(), str(tmp_path / "log.npz"),
                          copy_to=str(tmp_path / "copies"))
    made = trained_all(problem, tmp_path, "new.npz")
    for values, name in zip(made, ("next_qpos", "next_qvel"), strict=True):
        truth = log[name][-8:]
        assert np.linalg.norm(values - truth) < 0.3 * np.linalg.norm(truth)
