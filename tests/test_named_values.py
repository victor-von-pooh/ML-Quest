"""
X と y のように, 名前で入力と正解が分かる配列と 1 件に 1 つの値のデータで, 何も選ばな
くても式の例が入り, 学習まで進めることを確認するテスト
"""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, make_project, place_kinds, questions,
    reread_data
)
from ml_quest.questions import INTEGERS, SOUGHT
from test_array_sets import packed_kinds, started
from test_compose_training import TRAINING, export_dataset
from test_set_values import ITEMS

# 1 つの .npz, まとめた配列, 学習用とテスト用に分けてまとめた配列, 1 件ずつのファイル
WAYS = ("npz", "stacked", "split", "each")

# 1 件ごとの値. 並べても件の番号に見えないようにする
NUMBERS = np.linspace(1.0, 2.0, ITEMS)[::-1].astype("float32")
KINDS = np.arange(ITEMS) % 3


def written(
    root: Path, way: str, names: tuple[str, str], values: np.ndarray
) -> str:
    """
    場の配列と 1 件に 1 つの値を, 決めた置き方と名前で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    way: str
        置き方 (WAYS)
    names: tuple[str, str]
        場と値の名前
    values: np.ndarray
        件ごとの値 (場の平均が, この値から決まる)

    Returns
    ----------
    place: str
        入れるデータの場所
    """
    packed_kinds()
    pytest.importorskip("ml_eda.stacked")
    fields = np.random.default_rng(0).normal(size=(len(values), 8, 8)) * 0.1
    fields = (fields + values[:, None, None]).astype("float32")
    root.mkdir(parents=True)
    held = dict(zip(names, (fields, values)))
    if way == "npz":
        np.savez(root / "data.npz", **held)
        return str(root / "data.npz")
    for name, items in held.items():
        if way == "stacked":
            np.save(root / f"{name}.npy", items)
        elif way == "split":
            np.save(root / f"{name}_train.npy", items[:-4])
            np.save(root / f"{name}_test.npy", items[-4:])
        else:
            (root / name).mkdir()
            for index, item in enumerate(items):
                np.save(root / name / f"{index:03}.npy", item)

    return str(root)


def example(problem: dict) -> str:
    """
    入れてある式の例を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: str
        行 (例が無ければ空)
    """
    names = problem["ml"]["parts"][0].get("compose", {}).get("names") or ""

    return names


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("names", [("X", "y"), ("inputs", "targets")])
def test_named_numbers_have_example(
    tmp_path: Path, way: str, names: tuple[str, str]
) -> None:
    """
    正解と分かる名前の値を, 場から計算する, 直す所の無い例が入る. 名前で決まらない値
    には入れない
    """
    first, second = names
    problem = attach_data(started(), written(
        tmp_path / "data", way, names, NUMBERS
    ))
    assert example(problem).splitlines() == [
        "# 入れた配列に合わせてあります。F は、"
        f"{first} から {second} を求めるモデルです",
        f"F: モデル array -> {second} と同じ", "予測 = F(array)"
    ]
    assert [item for item in check(problem) if ".compose." in item["id"]] == []

    unknown = attach_data(started(), written(
        tmp_path / "unknown", way, ("heat", "speed"), NUMBERS
    ))
    assert example(unknown) == ""


@pytest.mark.parametrize("way", WAYS)
def test_named_kinds_have_example(tmp_path: Path, way: str) -> None:
    """
    正解と分かる名前の整数は, 名前で種類の番号か大きさのある数かを見分けて例を入れ,
    問いで選び直せる
    """
    problem = attach_data(started(), written(
        tmp_path / "data", way, ("X", "label"), KINDS
    ))
    assert "\nF: モデル array -> 3\n" in example(problem)
    assert "label は 0 から 2 の整数なので、3 種類の番号とみなしました" in (
        example(problem)
    )
    [asked] = [item for item in questions(problem) if item["id"] == INTEGERS]
    assert asked["applies"]
    problem = answer(problem, INTEGERS, "amounts")
    assert "\nF: モデル array -> label と同じ\n" in example(problem)
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


@pytest.mark.parametrize("way", WAYS)
def test_plain_answer_is_told_by_values(tmp_path: Path, way: str) -> None:
    """
    y のように何の値かは分からない名前では, 0 から抜けなく続き, 件も足りる整数だけを
    種類の番号とみなす. 抜けた番号があれば, 大きさのある数を求める例のまま
    """
    values = np.arange(24) % 3
    for name, given, line in (
        ("kinds", values, "F: モデル array -> 3"),
        ("gaps", values * 2, "F: モデル array -> y と同じ")
    ):
        problem = attach_data(started(), written(
            tmp_path / name, way, ("X", "y"), given
        ))
        assert line in example(problem).splitlines()
        assert [item for item in check(problem)
                if ".compose." in item["id"]] == []


def test_sought_plain_answer_is_told_by_values(tmp_path: Path) -> None:
    """
    2 種類の場と y があるデータで, 求めたい配列に y を選んだときも, 同じ決まりで見分け
    る
    """
    source = tmp_path / "data"
    values = np.arange(24) % 3
    written(source, "stacked", ("heat", "y"), values)
    np.save(source / "speed.npy", np.load(source / "heat.npy") + 1)
    problem = reread_data(answer(
        attach_data(started(), str(source)), SOUGHT, "y"
    ))
    assert "heat、speed から y を求めるモデルです" in example(problem)
    assert "\nF: モデル array, 画像 speed -> 3\n" in example(problem)


def test_older_example_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    値で見分ける前の版で作った問題の式の例は, データを読み直しても変わらず, 問いで選び
    直すと替わる
    """
    place = written(tmp_path / "data", "npz", ("X", "y"), np.arange(24) % 3)
    with monkeypatch.context() as older:
        older.setattr(place_kinds, "names_answer", lambda name: False)
        problem = attach_data(started(), place)
    first = example(problem)
    assert "F: モデル array -> y と同じ" in first
    problem = reread_data(answer(problem, "ml.parts.0.what", "熱の種類"))
    assert example(problem) == first
    problem = answer(problem, INTEGERS, "classes")
    assert "\nF: モデル array -> 3\n" in example(problem)


@pytest.mark.parametrize("names", [("x", "y"), ("speed", "target")])
def test_named_field_has_example(
    tmp_path: Path, names: tuple[str, str]
) -> None:
    """
    まとめた配列で, 正解の名前なのが場の方なら, 値から場を計算する例が入る. 値が件の
    番号だけなら, 場は決まらないので入れない
    """
    single, field = names
    problem = attach_data(started(), written(
        tmp_path / "data", "stacked", (field, single), NUMBERS
    ))
    assert example(problem).splitlines() == [
        "# 入れた配列に合わせてあります。F は、"
        f"{single} から {field} (array) を求めるモデルです",
        f"F: モデル {single} -> array と同じ", f"予測 = F({single})"
    ]
    assert [item for item in check(problem) if ".compose." in item["id"]] == []

    unknown = attach_data(started(), written(
        tmp_path / "unknown", "stacked", (field, "index"), np.arange(ITEMS)
    ))
    assert example(unknown) == ""


@pytest.mark.parametrize("way", WAYS)
def test_unusable_values_have_no_example(tmp_path: Path, way: str) -> None:
    """
    正解の名前でも, 件の番号に見える整数と, 種類の名前の文字では, 例を入れない
    """
    words = np.array(["steel", "tin", "wood"])[KINDS]
    for name, values in {"serial": np.arange(ITEMS), "words": words}.items():
        root = tmp_path / name
        place = written(root, way, ("X", "y"), np.arange(ITEMS))
        if name == "words":
            place = replaced(root, way, values)
        assert example(attach_data(started(), place)) == ""


def replaced(root: Path, way: str, values: np.ndarray) -> str:
    """
    書いたデータの, 値 y だけを文字に替える関数

    Parameters
    ----------
    root: Path
        written で書いたディレクトリ
    way: str
        置き方 (WAYS)
    values: np.ndarray
        件ごとの文字

    Returns
    ----------
    place: str
        入れるデータの場所
    """
    if way == "npz":
        held = dict(np.load(root / "data.npz"))
        np.savez(root / "data.npz", **{**held, "y": values})
        return str(root / "data.npz")
    if way == "stacked":
        np.save(root / "y.npy", values)
    elif way == "split":
        np.save(root / "y_train.npy", values[:-4])
        np.save(root / "y_test.npy", values[-4:])
    else:
        for index, value in enumerate(values):
            np.save(root / f"y/{index:03}.npy", value)

    return str(root)


def test_written_columns_and_classes_stay(tmp_path: Path) -> None:
    """
    表に書いた正解の列と, クラスのフォルダの名前は, 今までと同じ名前で 1 回だけ並ぶ
    """
    source = Path(written(tmp_path / "data", "each", ("X", "y"), NUMBERS))
    with (source / "X/metadata.csv").open("w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow(["file_name", "target"])
        rows.writerows([f"{index:03}.npy", value]
                       for index, value in enumerate(NUMBERS.tolist()))
    problem = attach_data(started(), str(source / "X"))
    assert [*problem["data"]["shapes"]] == ["array", "target"]
    assert "answer" not in problem["data"]["reading"]

    folders = tmp_path / "classes"
    for index, file in enumerate(sorted((source / "X").glob("*.npy"))):
        folder = folders / ("ok" if index % 2 else "ng")
        folder.mkdir(parents=True, exist_ok=True)
        file.rename(folder / file.name)
    problem = attach_data(started(), str(folders))
    assert [*problem["data"]["shapes"]] == ["array", "label"]
    assert "answer" not in problem["data"]["reading"]


@pytest.mark.parametrize(("way", "name"), [("each", "y"),
                                           ("stacked", "label")])
def test_train_on_named_values(tmp_path: Path, way: str, name: str) -> None:
    """
    データを入れただけの問題の学習が, 終わりまで通り, 正解に近づく
    """
    for module in TRAINING:
        pytest.importorskip(module)
    values = KINDS if name == "label" else NUMBERS
    place = written(tmp_path / "data", way, ("X", name), values)
    problem = attach_data(started(), place, copy_to=str(tmp_path / "copies"))
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=40", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [history] = (project / "outputs/compose").glob("*/*/history.csv")
    losses = [float(row.split(",")[1])
              for row in history.read_text("utf-8").splitlines()[1:]]
    assert losses[-1] < losses[0] * 0.5
