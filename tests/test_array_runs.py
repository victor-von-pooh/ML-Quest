"""
何回目の記録かの番号がある配列で, 同じ回の件を同じ分割に入れるテスト
"""
from pathlib import Path

import pytest

from ml_quest import (
    answer, apply_recipe, attach_data, check, inspect_data, recipe_from,
    reread_data, stale_reading
)
from ml_quest.array_actions import is_run
from ml_quest.problem import PART, get_value
from ml_quest.questions import TOGETHER
from shared import exported_frames
from test_array_actions import placed
from test_array_tables import STEPS, started
from test_problem import example_problem

np = pytest.importorskip("numpy")

# 記録の置き方. 1 つの .npz, 配列ごとの .npy, 配列ごとのフォルダ
WAYS = ("npz", "files", "folders")

# 8 回の記録の, 何回目か
EPISODES = np.arange(STEPS) // 5


def attached(folder: Path, way: str = "npz", **shapes: object) -> dict:
    """
    記録を書いて, 式で組み立てる課題に入れる関数

    Parameters
    ----------
    folder: Path
        書く場所
    way: str = "npz"
        WAYS の置き方
    shapes: object
        名前から 1 件の形か, そのまま書く配列

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = attach_data(started(), str(placed(folder, shapes, way)))

    return problem


def told(problem: dict, words: str) -> list[dict]:
    """
    ある言葉の入った気付きを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    words: str
        探す言葉

    Returns
    ----------
    found: list[dict]
        文に言葉のある気付き
    """
    found = [item for item in inspect_data(problem)["findings"]
             if words in item["message"]]

    return found


def columns_missing(problem: dict) -> list[str]:
    """
    使えるデータの列に無い列を選んでいるという, 直す所の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    messages: list[str]
        直す所の文
    """
    messages = [item["message"] for item in check(problem)
                if item["level"] == "error"
                and "使えるデータの列" in item["message"]]

    return messages


@pytest.mark.parametrize("name, runs", [
    ("episode", True), ("episode_index", True), ("traj_id", True),
    ("frame_index", False), ("index", False), ("episode_length", False)
])
def test_runs_are_told_apart(name: str, runs: bool) -> None:
    """
    何番目の行かの番号と, 回ごとの量は, 回の番号とみなさない
    """
    assert is_run(name) is runs


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("shapes", [
    {"obs": (4,), "action": (2,)}, {"obs": (4,), "next_obs": (4,)}
], ids=["action", "state"])
def test_runs_are_kept_together(
    tmp_path: Path, shapes: dict, way: str
) -> None:
    """
    回の番号の列が, まとめて分ける列に初めから入り, 同じ回の件が分かれない. 動作の
    無い記録でも同じで, 空にすれば件ごとに分け, 読み直しても空のまま
    """
    problem = attached(tmp_path / "log", way, **shapes, episode_index=EPISODES)
    assert get_value(problem, TOGETHER) == "episode_index"
    assert stale_reading(problem) == [] and reread_data(problem) == problem
    [item] = told(problem, "回ごとにまとめて分けます")
    assert item["level"] == "info" and "episode_index" in item["message"]
    frames = exported_frames(problem, tmp_path / "out")
    held = [{*frame["episode_index"]} for frame in frames.values()]
    assert {*frames} == {"train", "valid", "test"}
    assert sum(map(len, held)) == len(set.union(*held)) == 8

    cleared = reread_data(answer(problem, TOGETHER, None))
    assert get_value(cleared, TOGETHER) is None
    assert recipe_from(cleared)["recipe"]["split"]["method"] == "random"
    assert not told(cleared, "回ごとにまとめて分けます")


def test_single_run_is_told(tmp_path: Path) -> None:
    """
    1 回分だけの記録では, 件ごとに分け, 値が良く出ることを伝える
    """
    problem = attached(tmp_path, obs=(4,), action=(2,),
                       episode=np.zeros(STEPS, int))
    assert get_value(problem, TOGETHER) is None
    assert recipe_from(problem)["recipe"]["split"]["method"] == "random"
    [item] = told(problem, "全ての件を 1 回の記録とみて")
    assert item["level"] == "warning"


@pytest.mark.parametrize("count", [2, 3])
def test_few_runs_are_kept_together(tmp_path: Path, count: int) -> None:
    """
    2 回か 3 回分の記録でも回ごとに分け, 確かめに使える回が少ないことを伝える
    """
    problem = attached(tmp_path / "log", obs=(4,), action=(2,),
                       episode=np.arange(STEPS) * count // STEPS)
    assert get_value(problem, TOGETHER) == "episode"
    [item] = told(problem, f"{count} 種類だけなので")
    assert item["id"] == TOGETHER
    frames = exported_frames(problem, tmp_path / "out")
    held = [{*frame["episode"]} for frame in frames.values()]
    assert {*frames} == {"train", "valid"}
    assert sum(map(len, held)) == count


@pytest.mark.parametrize("values", [
    np.arange(STEPS), np.linspace(0, 1, STEPS).round(1),
    np.where(np.arange(STEPS) < 5, np.nan, EPISODES)
], ids=["each", "fraction", "lacking"])
def test_other_values_are_not_runs(
    tmp_path: Path, values: "np.ndarray"
) -> None:
    """
    1 件ずつ違うか, 小数か, 無い件のある値では, まとめて分けない
    """
    problem = attached(tmp_path, obs=(4,), action=(2,), episode=values)
    assert "runs" not in problem["data"]["reading"]
    assert get_value(problem, TOGETHER) is None


@pytest.mark.parametrize("way", WAYS)
def test_episode_comes_before_other_runs(tmp_path: Path, way: str) -> None:
    """
    回の番号の列がいくつかあれば, 置き方によらず episode を選ぶ
    """
    problem = attached(tmp_path, way, obs=(4,), action=(2,),
                       run_id=EPISODES // 2, episode=EPISODES)
    assert get_value(problem, TOGETHER) == "episode"


def test_earlier_split_is_unchanged(tmp_path: Path) -> None:
    """
    前に作った問題は, 読み直しと入れ直しで, 分け方を変えない. 番号を後から足した
    ら, 回ごとに分ける
    """
    source = placed(tmp_path / "log", {
        "obs": (4,), "action": (2,), "episode": EPISODES
    }, "files")
    problem = answer(attach_data(started(), str(source)), TOGETHER, None)
    del problem["data"]["reading"]["runs"]
    for again in (reread_data(problem), attach_data(problem, str(source))):
        assert get_value(again, TOGETHER) is None
        assert "runs" not in again["data"]["reading"]

    source = placed(tmp_path / "later", {"obs": (4,), "action": (2,)}, "files")
    problem = attach_data(started(), str(source))
    assert get_value(problem, TOGETHER) is None
    np.save(source / "episode.npy", EPISODES)
    assert get_value(reread_data(problem), TOGETHER) == "episode"


@pytest.mark.parametrize("way", ("npz", "files"))
def test_counted_runs_are_kept_together(tmp_path: Path, way: str) -> None:
    """
    回の番号が無くても, 終わりの印から何回目かを数え, 回ごとに分ける. 数えた元を伝え,
    番号は式の例でモデルに渡さない
    """
    ends = np.arange(STEPS) % 5 == 4
    problem = attached(tmp_path, way, obs=(4,), action=(2,), terminals=ends)
    assert get_value(problem, TOGETHER) == "episode"
    assert recipe_from(problem)["recipe"]["split"]["column"] == "episode"
    assert len(told(problem, "回ごとにまとめて分けます")) == 1
    counted, = told(problem, "終わりの印 terminals が立った行の後で")
    assert "8 回分" in counted["message"]
    assert "行が時刻の順に並んでいない" in counted["message"]
    assert "グループごと" not in counted["message"]
    names = get_value(problem, f"{PART}.compose.names")
    assert not any("episode" in line for line in names.splitlines()
                   if not line.startswith("#"))
    assert not columns_missing(problem)


def test_earlier_record_is_counted_when_read_again(tmp_path: Path) -> None:
    """
    数える前に読んだ問題は, 読み直すまで分け方を変えずに, 読み直しを勧める. 読み直した
    ら, 何回目かの列を使えるデータに足し, そのまま書き出せる. 外した列は足し直さない
    """
    source = placed(tmp_path / "log", {"obs": (4,), "action": (2,)}, "files")
    problem = attach_data(started(), str(source))
    np.save(source / "terminals.npy", np.arange(STEPS) % 5 == 4)
    assert len(told(problem, "データを読み直すと、何回目かを列 episode に")) == 1
    assert recipe_from(problem)["recipe"]["split"]["method"] == "random"

    again = reread_data(problem)
    assert get_value(again, "information.columns") == [
        *get_value(problem, "information.columns"), "episode"
    ]
    assert get_value(again, TOGETHER) == "episode"
    assert not columns_missing(again)

    kept = get_value(problem, "information.columns")
    removed = reread_data(answer(again, "information.columns", kept))
    assert get_value(removed, "information.columns") == kept


def test_runs_with_target_arrays_are_kept_together(tmp_path: Path) -> None:
    """
    配列から配列を予測する課題でも, 回ごとに分け, 答えとの食い違いとは言わない
    """
    source = placed(tmp_path / "log", {
        "inputs": (1, 8, 8), "targets": (1, 8, 8), "traj_id": EPISODES
    }, "npz")
    problem = example_problem("解約の引き止め")
    for key in ("target.kind", "output"):
        problem = answer(problem, f"{PART}.{key}", "array")
    problem = attach_data(problem, str(source))
    for key, value in (("method", "scratch"), ("target.source", "files"),
                       ("evaluation.metric", "rmse")):
        problem = answer(problem, f"{PART}.{key}", value)
    made = recipe_from(problem)
    assert made["recipe"]["split"]["column"] == "traj_id"
    assert len(told(problem, "回ごとにまとめて分けます")) == 1
    assert not any("相手をまとめる列" in item["message"] for item
                   in apply_recipe(problem, made["recipe"])["conflicts"])
