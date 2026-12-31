"""
HDF5 を入れたときに, 同じ中身の .npz を入れたのと同じ問題の設定になり, 学習した後の値
も同じになることを確認するテスト
"""
from pathlib import Path
import shutil

import pytest

from ml_quest import (
    answer, answer_version, attach_data, inspect_data, reread_data,
    stale_reading
)
from ml_quest.problem import get_value
from ml_quest.questions import SOUGHT
from test_array_tables import NAMES, started, trained
from test_compose_training import TRAINING

np = pytest.importorskip("numpy")
eda = pytest.importorskip("ml_eda")
h5py = pytest.importorskip("h5py")
if not hasattr(eda, "unpack_hdf5"):
    pytest.skip("HDF5 を広げない ML-EDA", allow_module_level=True)

# 記録の数 (番号の桁が変わる数) と, 1 回の時刻の数
COUNT, STEPS = 12, 20

# HDF5 の置き方. 1 つのファイルに何回分もの記録, 1 回を 1 つのファイルにしたフォルダ,
# 記録に分かれていない 1 つのファイル
WAYS = ("demos", "episodes", "whole")


def record(seed: int) -> dict:
    """
    観測から動作が決まる, 1 回の記録を作る関数

    Parameters
    ----------
    seed: int
        乱数の種

    Returns
    ----------
    arrays: dict
        HDF5 の中の名前から配列
    """
    numbers = np.random.default_rng(seed)
    seen = numbers.uniform(-1, 1, (STEPS, 5)).astype("float32")
    arrays = {
        "actions": np.stack([seen[:, 0] - seen[:, 1], seen[:, 2] * 0.5], 1),
        "obs/object": seen,
        "rewards": seen[:, 3],
    }

    return arrays


def placed(folder: Path, way: str, count: int = COUNT) -> tuple[Path, Path]:
    """
    同じ中身を, HDF5 と .npz の両方で書く関数

    Parameters
    ----------
    folder: Path
        書く場所
    way: str
        WAYS の置き方
    count: int = COUNT
        記録の数

    Returns
    ----------
    places: tuple[Path, Path]
        HDF5 と .npz の, 入れるファイルかフォルダ
    """
    runs = [record(index) for index in range(count)]
    first, second = folder / "hdf5", folder / "npz"
    first.mkdir(parents=True)
    second.mkdir()
    if way == "whole":
        arrays = {name: np.concatenate([run[name] for run in runs])
                  for name in runs[0]}
        with h5py.File(first / "log.h5", "w") as file:
            for name, values in arrays.items():
                file[name] = values
        np.savez(second / "log.npz", **arrays)
        return first / "log.h5", second / "log.npz"

    # .npz のフォルダは, HDF5 を広げた物と同じ名前にする
    packed = second / "log"
    packed.mkdir()
    if way == "demos":
        with h5py.File(first / "log.h5", "w") as file:
            for index, run in enumerate(runs):
                for name, values in run.items():
                    file[f"data/demo_{index}/{name}"] = values
                np.savez(packed / f"demo_{index:02}.npz", **run)
        return first / "log.h5", packed
    held = first / "log"
    held.mkdir()
    for index, run in enumerate(runs):
        with h5py.File(held / f"episode_{index:02}.hdf5", "w") as file:
            for name, values in run.items():
                file[name] = values
        np.savez(packed / f"episode_{index:02}.npz", **run)

    return held, packed


def kept(problem: dict, copies: Path) -> dict:
    """
    問題の設定のうち, 元の場所と時刻によらないものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    copies: Path
        データをコピーした場所

    Returns
    ----------
    held: dict
        比べるもの (データの場所は, コピーした場所からの名前)
    """
    data = {key: value for key, value in problem["data"].items()
            if key not in ("source", "origin", "modified", "size", "opened")}
    found = [(item["level"], item["message"])
             for item in inspect_data(problem)["findings"]
             if item["message"] not in (problem["data"].get("opened") or [])]
    copied = Path(problem["data"]["source"])
    assert copied.is_relative_to(copies)
    held = {"data": data, "ml": problem["ml"], "found": found,
            "columns": problem["information"], "name": copied.name}

    return held


@pytest.mark.parametrize("way", WAYS)
def test_same_as_npz(tmp_path: Path, way: str) -> None:
    """
    読み方, 式の例, 気付きが .npz と同じになる. 元の HDF5 は写さず, どう読んだかを画面に
    出す
    """
    problems = []
    for place in placed(tmp_path, way):
        copies = tmp_path / f"copies_{len(problems)}"
        problem = attach_data(started(), str(place), copy_to=str(copies))
        assert problem["data"]["origin"] == str(place.resolve())
        problems.append((problem, copies))
    (problem, copies), (same, others) = problems
    assert "actions を求めるモデル" in get_value(problem, NAMES)
    assert kept(problem, copies) == kept(same, others)
    assert get_value(same, "data.opened") is None

    # コピーした物は .npz だけ
    names = [sorted(
        file.name for file in root.rglob("*") if file.is_file()
    ) for root in (copies, others)]
    assert names[0] == names[1]
    assert {Path(name).suffix for name in names[0]} == {".npz"}

    # どう読んだかの文は, 読み直しと, 今のコピーの入れ直しでも残る
    notes = get_value(problem, "data.opened")
    word = {"demos": f"グループ {COUNT} 個", "episodes": f"ファイル {COUNT} 個",
            "whole": "全ての配列を 1 つのファイルに"}[way]
    assert word in notes[0]
    again = attach_data(problem, problem["data"]["source"],
                        copy_to=str(copies))
    for item in (problem, reread_data(problem), again):
        assert get_value(item, "data.opened") == notes
        told = [found["message"] for found in inspect_data(item)["findings"]
                if found["level"] == "info"]
        assert set(notes) <= set(told)
        assert stale_reading(item) == []

    # 文は答えのバージョンに入れず, ほかのデータに替えたら消す
    silent = {**problem, "data": {**problem["data"], "opened": None}}
    assert answer_version(silent) == answer_version(problem)
    other = attach_data(problem, same["data"]["origin"], copy_to=str(copies))
    assert get_value(other, "data.opened") is None


@pytest.mark.parametrize("group,kinds,given,later", [
    # D4RL の形. 1 つのファイルに, 時刻を続けて並べる
    ("", {"observations": 11}, "observations",
     "next_observations、rewards、terminals、timeouts"),
    # robomimic の形. 1 回ごとのグループに, 観測の種類を分けて入れる
    ("data/demo_{}/", {"obs/object": 10, "obs/robot0_eef_pos": 3},
     "obs/object、obs/robot0_eef_pos",
     "dones、next_obs_object、next_obs_robot0_eef_pos、rewards"),
])
def test_public_shapes(
    tmp_path: Path, group: str, kinds: dict, given: str, later: str
) -> None:
    """
    公開の記録の形でも, 観測から動作を求める例になる. HDF5 の中は名前の順に並ぶので,
    動作が観測より先に来る
    """
    numbers = np.random.default_rng(0)
    path = tmp_path / "log.hdf5"
    with h5py.File(path, "w") as file:
        for index in range(COUNT if group else 1):
            root = file.require_group(group.format(index) or "/")
            root["actions"] = numbers.normal(size=(STEPS, 3))
            for name, size in kinds.items():
                after = name.replace("obs", "next_obs", 1)
                root[name] = numbers.normal(size=(STEPS, size))
                root[after] = numbers.normal(size=(STEPS, size))
            for name in later.split("、"):
                if not name.startswith("next"):
                    root[name] = np.arange(STEPS) == STEPS - 1
    problem = attach_data(started(), str(path),
                          copy_to=str(tmp_path / "copies"))
    text = get_value(problem, NAMES)
    assert f"F は、{given} から actions を求めるモデルです" in text
    assert f"{later} は、actions の後で分かる値なので" in text


def test_same_numbers(tmp_path: Path) -> None:
    """
    HDF5 と .npz で, 式の例のまま学習したモデルの予測が, 同じ値になる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    fresh = record(COUNT)
    made = []
    for place in placed(tmp_path, "demos"):
        folder = tmp_path / f"work_{len(made)}"
        folder.mkdir()
        np.savez(folder / "new.npz", **{
            name: fresh[name] for name in ("obs/object", "actions")
        })
        problem = attach_data(started(), str(place),
                              copy_to=str(folder / "copies"))
        made.append(trained(problem, folder, "new.npz"))
    np.testing.assert_array_equal(made[0], made[1])

    # 12 回分だけの学習でも, 動作を 0 と答えるより近い
    truth = fresh["actions"].reshape(1, -1)
    assert np.linalg.norm(made[0] - truth) < np.linalg.norm(truth)


def test_single_group(tmp_path: Path) -> None:
    """
    グループが 1 つだけの HDF5 は, 1 回の記録として読んだことを伝える
    """
    source, _ = placed(tmp_path, "demos", count=1)
    problem = attach_data(started(), str(source),
                          copy_to=str(tmp_path / "copies"))
    assert Path(problem["data"]["source"]).name == "demo_0.npz"
    assert "actions を求めるモデル" in get_value(problem, NAMES)
    assert [item["level"] for item in inspect_data(problem)["findings"]
            if "demo_0 の 1 つだけなので、その中の配列を 1 回の記録として"
            in item["message"]] == ["info"]


def test_copy_is_gone(tmp_path: Path) -> None:
    """
    コピーが消えていても, 元の HDF5 から読み直せる
    """
    source, _ = placed(tmp_path, "demos")
    copies = tmp_path / "copies"
    problem = attach_data(started(), str(source), copy_to=str(copies))
    shutil.rmtree(copies)
    changed = answer(problem, SOUGHT, "rewards")
    changed = reread_data(changed)
    assert "rewards を求めるモデル" in get_value(changed, NAMES)
    assert "error" not in {item["level"] for item
                           in inspect_data(changed)["findings"]}


@pytest.mark.parametrize("name", ["broken.h5", "table.h5", "inside.h5"])
def test_nothing_is_left(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めない HDF5 と, 広げる空きの無いときは, 理由を伝えて, コピー先に何も残さない
    """
    copies = tmp_path / "copies"
    copies.mkdir()
    source = tmp_path / name
    message = "空きを作ってから"
    if name == "broken.h5":
        source.write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(200))
        message = "broken.h5"
    elif name == "table.h5":
        with h5py.File(source, "w") as file:
            file["names"] = np.array([b"left", b"right"])
        message = "names"
    else:
        # 写す先の中に置いた HDF5 は, 広げて写す先が決まらない
        source = copies / name
        shutil.copy2(placed(tmp_path / "data", "whole")[0], source)
        message = "写す先のフォルダの外に置いた HDF5"
    left = sorted(copies.rglob("*"))
    with pytest.raises(ValueError, match=message):
        attach_data(started(), str(source), copy_to=str(copies))
    assert sorted(copies.rglob("*")) == left

    # 空きが足りない
    source, _ = placed(tmp_path / "room", "demos")
    monkeypatch.setattr(eda.hdf5files, "SPARE_BYTES", 2 ** 60)
    with pytest.raises(ValueError, match="空きを作ってから"):
        attach_data(started(), str(source), copy_to=str(copies))
    assert sorted(copies.rglob("*")) == left
