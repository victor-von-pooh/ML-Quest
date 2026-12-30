"""
ロボットの記録で, 観測と正解と記録の番号を, 配列の名前で見分けるテスト
"""
import copy
from pathlib import Path

import pytest

from ml_quest import (
    answer, attach_data, check, reread_data, stale_reading
)
from ml_quest.array_actions import is_answer, is_counter
from ml_quest.array_sets import goal_name, sets_record
from ml_quest.content_shapes import is_counting
from ml_quest.problem import get_value
from ml_quest.questions import SOUGHT
from test_array_actions import drafted, made_before, origins, placed
from test_array_tables import NAMES, STEPS, started

np = pytest.importorskip("numpy")

# 記録の置き方. 1 つの .npz, 配列ごとの .npy, 配列ごとのフォルダ
WAYS = ("npz", "files", "folders")

# 5 種類の動作の番号と, 3 つの値の動作
MOVES = np.arange(STEPS) * 3 % 5
FORCES = (3,)

# 8 回の記録の, 何回目かと, その中の何番目か
EPISODES, FRAMES = np.divmod(np.arange(STEPS), STEPS // 8)

# LeRobot の形の記録
LOG = {
    "observation.state": (6,), "action": (6,), "episode_index": EPISODES,
    "frame_index": FRAMES, "index": np.arange(STEPS),
    "task_index": EPISODES % 2, "timestamp": FRAMES / 10
}


def given(problem: dict) -> set[str]:
    """
    入った式の例の, 入力の元の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: set[str]
        モデルに渡すと説明にある名前
    """
    text = drafted(problem)[0].split("F は、")[1].split(" から ")[0]
    names = {*text.split("、")}

    return names


@pytest.mark.parametrize("name, told", [
    ("target", True), ("y", True), ("gt_depth", True), ("labels", True),
    ("正解の深度", True), ("depth", False), ("mask", False),
    ("next_target", False), ("right", False), ("state", False)
])
def test_answers_are_told_apart(name: str, told: bool) -> None:
    """
    はっきり正解と書いた名前だけを, 正解の名前とみなす
    """
    assert is_answer(name) is told


@pytest.mark.parametrize("name, counts", [
    ("episode", True), ("episode_index", True), ("episodeId", True),
    ("traj_id", True), ("trajectory", True), ("run_id", True),
    ("index", True), ("frame_index", True), ("task_index", False),
    ("timestamp", False), ("step", False), ("episode_length", False),
    ("episode_return", False), ("run", False), ("obs", False)
])
def test_counters_are_told_apart(name: str, counts: bool) -> None:
    """
    何回目の記録か, 何番目の行かを表す番号だけを見分け, 課題の番号と時刻は残す
    """
    assert is_counter(name) is counts


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("moves", [MOVES, FORCES], ids=["kinds", "forces"])
@pytest.mark.parametrize("seen", [
    {"image": (3, 8, 8), "state": (4,)}, {"x": (4,), "state": (4,)},
    {"obs": (4,), "depth": (8, 8)}, {"photo": (3, 8, 8), "right": (3, 8, 8)}
], ids=lambda seen: "-".join(seen))
def test_observations_are_given(
    tmp_path: Path, seen: dict, moves: object, way: str
) -> None:
    """
    写真や深度のある記録でも, 動作を仮に求め, 残りの全てを例の入力に入れる
    """
    source = placed(tmp_path, {**seen, "action": moves}, way)
    problem = attach_data(started(), str(source))
    assert goal_name(sets_record(problem)) == "action"
    assert given(problem) == {*seen}
    assert stale_reading(problem) == [] and reread_data(problem) == problem


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("shapes, goal", [
    ({"image": (3, 8, 8), "target": (4,), "action": MOVES}, "target"),
    ({"obs": (4,), "y": (2,), "action": FORCES}, "y"),
    ({"image": (3, 8, 8), "depth": (8, 8)}, "depth"),
    ({"image": (3, 8, 8), "depth": (8, 8), "score": ()}, "depth")
], ids=["target", "y", "depth", "score"])
def test_other_answers_are_unchanged(
    tmp_path: Path, shapes: dict, goal: str, way: str
) -> None:
    """
    はっきり正解と書いた配列は動作より先にし, 動作の無い写真の課題の向きは変えない
    """
    problem = attach_data(started(), str(placed(tmp_path, shapes, way)))
    assert origins(problem)["target"] == goal
    assert given(problem) == {*shapes} - {goal}


@pytest.mark.parametrize("way", WAYS)
def test_counters_are_not_given(tmp_path: Path, way: str) -> None:
    """
    何回目の記録かと何番目の行かの番号は, 例の入力から外して伝える. 自分で足せば使え,
    求めたい値にも選べる
    """
    problem = attach_data(started(), str(placed(tmp_path, LOG, way)))
    assert given(problem) == {"observation.state", "task_index", "timestamp"}
    [note] = drafted(problem)[1:]
    names, text = note[2:].split(" は、", 1)
    assert {*names.split("、")} == {"episode_index", "frame_index", "index"}
    assert text.startswith("記録や行に付けた通し番号なので、F に渡していません。")
    assert stale_reading(problem) == [] and reread_data(problem) == problem

    text = get_value(problem, NAMES)
    fuller = answer(problem, NAMES, text.replace(
        "-> target", ", episode_index -> target"
    ).replace("timestamp)", "timestamp, episode_index)"))
    assert get_value(fuller, NAMES) != text
    assert not [item for item in check(fuller) if item["level"] == "error"
                and ".compose." in item["id"]]

    turned = reread_data(answer(problem, SOUGHT, "episode_index"))
    assert "から episode_index を求めるモデルです" in drafted(turned)[0]
    assert "action" in given(turned)
    assert reread_data(turned) == turned and stale_reading(turned) == []


def test_counter_series_are_not_given(tmp_path: Path) -> None:
    """
    回ごとの .npz に時刻ごとに並べた番号も, 例の入力に入れない. 番号らしい名前でも,
    小数の並びは入力に入れる
    """
    problem = attach_data(started(), str(
        placed(tmp_path / "log", LOG, "runs")
    ))
    assert given(problem) == {"observation.state", "task_index", "timestamp"}
    assert "episode_index、frame_index、index は、" in drafted(problem)[1]
    assert reread_data(problem) == problem

    shapes = {"field": (4,), "index": (), "target": (4,)}
    problem = attach_data(started(), str(
        placed(tmp_path / "field", shapes, "runs")
    ))
    assert given(problem) == {"field", "index"}


@pytest.mark.parametrize("items, run, row", [
    ([[2, 2, 2], [3, 3, 3]], True, True),
    ([[0, 1, 2], [3, 4, 5]], True, True), ([[0, 5, 10]], True, True),
    ([[0, 0, 1], [1, 1, 2]], True, False),
    ([[3, 4, 0], [1, 2, 3]], True, True), ([[0, 0, 1, 0]], True, False),
    ([[0, 1, 2], [0, 2, 4]], False, False), ([[2, 1, 0]], False, False),
    ([[3, 7, 1]], False, False), ([[0.5, 1.5]], False, False)
], ids=["same", "next", "paced", "two-runs", "restart", "marks", "uneven",
        "back", "kinds", "fraction"])
def test_counting_is_told_apart(items: list, run: bool, row: bool) -> None:
    """
    何回目かの番号では, 同じ値か次の値だけの並びを, 行の番号では, 同じ幅で増え続ける
    並びを通し番号とみなす. 0 に戻る所は, どちらでも次の回の初めとみなす
    """
    lines = [np.array(item, "float32") for item in items]
    assert is_counting(lines, True) is run
    assert is_counting(lines, False) is row


@pytest.mark.parametrize("uneven", [0, 1])
@pytest.mark.parametrize("pace", [1, 5])
def test_long_runs_leave_out_counters(
    tmp_path: Path, uneven: int, pace: int
) -> None:
    """
    回ごとの長さが違っても, 時刻を間引いてあっても, 番号の並びを例の入力に入れない
    """
    pytest.importorskip("ml_eda")
    numbers = np.random.default_rng(0)
    for index in range(12):
        steps = 20 + index * uneven
        np.savez(tmp_path / f"{index:03}.npz", **{
            "observation.state": numbers.normal(size=(steps, 6)),
            "action": numbers.normal(size=(steps, 3)),
            "episode_index": np.full(steps, index),
            "frame_index": np.arange(steps) * pace,
            "index": np.arange(steps) + index * 40
        })
    problem = attach_data(started(), str(tmp_path))
    assert given(problem) == {"observation.state"}
    assert "episode_index、frame_index、index は、" in drafted(problem)[1]
    assert reread_data(problem) == problem


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("size, make", [
    (6, lambda numbers: numbers.integers(0, 9, (STEPS, 2))),
    (6, lambda numbers: np.arange(STEPS)[:, None] + [0, 1]),
    (6, lambda numbers: np.arange(STEPS)[:, None] + [0, 1, 2]),
    (2, lambda numbers: numbers.integers(0, 9, (STEPS, 2))),
    (30, lambda numbers: numbers.integers(0, 9, (STEPS, 30))),
    (30, lambda numbers: np.sort(numbers.integers(0, 9, (STEPS, 30)), 1))
], ids=["pairs", "chain", "triples", "same-size", "kinds", "stages"])
def test_other_numbers_are_given(
    tmp_path: Path, size: int, make: object, way: str
) -> None:
    """
    つながる 2 点の番号や, 場所ごとの種類の番号は, idx や index という名前でも, 答え
    を決める値なので, 例の入力に入れる
    """
    shapes = {"obs": (size,), "idx": make(np.random.default_rng(0)),
              "target": (size,)}
    problem = attach_data(started(), str(placed(tmp_path, shapes, way)))
    assert given(problem) == {"obs", "idx"}
    assert "counters" not in problem["data"]["reading"]
    assert reread_data(problem) == problem


def test_added_counter_is_not_given(tmp_path: Path) -> None:
    """
    分割に使う番号を後から足して読み直しても, 例の入力は変わらない
    """
    shapes = {"obs": (4,), "action": FORCES}
    source = placed(tmp_path, shapes, "files")
    problem = attach_data(started(), str(source))
    np.save(source / "episode.npy", EPISODES)
    problem = reread_data(problem)
    assert given(problem) == {"obs"}
    assert drafted(problem)[1].startswith("# episode は、記録や行に付けた")
    assert reread_data(problem) == problem


def test_unknown_values_are_told_together(tmp_path: Path) -> None:
    """
    動作の後で分かる値と番号の両方を外したら, 渡し方は 1 度だけ書く
    """
    shapes = {**LOG, "next_state": (6,)}
    problem = attach_data(started(), str(placed(tmp_path, shapes, "npz")))
    first, second = drafted(problem)[1:]
    assert first == (
        "# next_state は、action の後で分かる値なので、F に渡していません"
    )
    assert second.endswith("同じ順で名前を足します")


@pytest.mark.parametrize("values", [
    np.linspace(0, 1, STEPS), np.where(FRAMES > 0, np.nan, EPISODES)
], ids=["fraction", "few"])
def test_other_values_are_not_counters(
    tmp_path: Path, values: "np.ndarray"
) -> None:
    """
    番号らしい名前でも, 小数の値と, 少しの件にしか無い値は, 番号とみなさない
    """
    shapes = {"obs": (4,), "action": FORCES, "episode": values}
    problem = attach_data(started(), str(placed(tmp_path, shapes, "npz")))
    assert "counters" not in problem["data"]["reading"]
    assert len(drafted(problem)) == 1


@pytest.mark.parametrize("way", WAYS[:2])
def test_counters_beside_pairs_are_not_given(
    tmp_path: Path, way: str
) -> None:
    """
    入力と正解の名前が決まっていて, どの配列を求めるかを聞かないデータでも, 番号は例
    の入力に入れない
    """
    shapes = {"inputs": (1, 8, 8), "targets": (1, 8, 8), "speed": (),
              "episode": EPISODES}
    problem = attach_data(started(), str(placed(tmp_path, shapes, way)))
    assert given(problem) == {"inputs", "speed"}
    assert drafted(problem)[1].startswith("# episode は、記録や行に付けた")
    assert reread_data(problem) == problem


def test_counters_do_not_lead(tmp_path: Path) -> None:
    """
    名前の順で番号が先頭になるフォルダでも, 番号でない配列を先頭の入力にする
    """
    shapes = {"episode": EPISODES, "field": (4,), "target": (3,)}
    problem = attach_data(started(), str(
        placed(tmp_path / "field", shapes, "folders")
    ))
    assert origins(problem) == {"array": "field", "target": "target"}
    assert given(problem) == {"field"}

    shapes = {"action": MOVES, "episode_id": EPISODES, "obs": (4,)}
    problem = attach_data(started(), str(
        placed(tmp_path / "log", shapes, "folders")
    ))
    assert origins(problem)["array"] == "obs"
    assert given(problem) == {"obs"}


@pytest.mark.parametrize("way", WAYS)
def test_earlier_formula_is_unchanged(tmp_path: Path, way: str) -> None:
    """
    前に作った問題は, 開いても, 読み直しと入れ直しをしても, 番号を使う式のまま
    """
    source = placed(tmp_path, LOG, way)
    problem = attach_data(started(), str(source))
    del problem["data"]["reading"]["counters"]
    text = ("F: モデル array, episode_index -> target と同じ\n"
            "予測 = F(array, episode_index)")
    problem = answer(problem, NAMES, text)
    for again in (reread_data(problem), attach_data(problem, str(source))):
        assert "counters" not in again["data"]["reading"]
        assert origins(again) == origins(problem)
        assert get_value(again, NAMES) == text


@pytest.mark.parametrize("way", WAYS)
def test_earlier_direction_is_kept(tmp_path: Path, way: str) -> None:
    """
    前に写真から状態を求める向きで読んだ記録は, 読み直しても向きを変えない
    """
    source = placed(tmp_path, {
        "image": (3, 8, 8), "state": (4,), "action": MOVES
    }, way)
    problem = made_before(attach_data(started(), str(source)))
    before = copy.deepcopy(problem)
    problem = reread_data(problem)
    assert problem != before and "acts" not in sets_record(problem)
    assert goal_name(sets_record(problem)) is None
    assert reread_data(problem) == problem
