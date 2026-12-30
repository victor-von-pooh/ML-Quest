"""
1 件に 2 種類以上の配列を使う課題で, 計算ごとの速さのような 1 件に 1 つの値が, どの
置き方でも同じ名前で式に使え, 式の例に入ることを確認するテスト
"""
import importlib
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import attach_data, check, make_project, questions
from ml_quest.array_sets import KINDS_WAY, SINGLE_WAY
from ml_quest.compose_guide import known_names
from ml_quest.compose_set_drafts import set_draft
from ml_quest.content_shapes import content_shapes
from ml_quest.problem import set_names
from ml_quest.questions import SETS, SOUGHT
from test_array_sets import (
    ITEMS, answered, packed_kinds, reading, started, write_sets
)
from test_compose_training import TRAINING, export_dataset

# 1 件ずつのファイルの場所と, 全ての件をまとめた 2 つの置き方
# (1 件ずつのファイルの値は, それを表の列として読む ML-EDA があるときだけ確かめる.
# 無くても確かめられるように, 読んだ後の記録を渡すテストを別に置く)
PLACES = {"folder": "{kind}/{run:03}", "runs": "run_{run:03}/{kind}"} if (
    find_spec("ml_eda") and find_spec("ml_eda.arrayvalues")
) else {}
WAYS = ("npz", "stacked", *PLACES)

# 1 件に 1 つの値
SPEED = np.linspace(1.0, 2.0, ITEMS).astype("float32")


def written(root: Path, way: str, **values: Any) -> str:
    """
    3 つの場と 1 件に 1 つの値を, 決めた置き方で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    way: str
        置き方 (WAYS)
    **values: Any
        値の名前から, 件ごとの値 (None の件は, 1 件ずつのファイルを置かない. 場の名
        前なら, その場を替える)

    Returns
    ----------
    place: str
        入れるデータの場所 (その置き方を読めない ML-EDA では飛ばす)
    """
    packed_kinds()
    if way == "stacked":
        pytest.importorskip("ml_eda.stacked")
    numbers = np.random.default_rng(0)
    fields = {
        name: numbers.normal(size=(ITEMS, 8, 8)).astype("float32") * size
        for name, size in {"force": 1.0, "heat": 300.0, "moved": 0.01}.items()
    }
    root.mkdir(parents=True)
    if way == "npz":
        np.savez(root / "plates.npz", **{**fields, **values})
        return str(root / "plates.npz")
    for kind, items in {**fields, **values}.items():
        if way == "stacked":
            np.save(root / f"{kind}.npy", items)
            continue
        for run, item in enumerate(items):
            if item is not None:
                path = root / f"{PLACES[way].format(kind=kind, run=run)}.npy"
                path.parent.mkdir(exist_ok=True)
                np.save(path, item)

    return str(root)


def drafted(place: str, sought: Optional[str], **options: Any) -> dict:
    """
    データを入れて, 求めたい配列に答えた問題の設定を作る関数

    Parameters
    ----------
    place: str
        データの場所
    sought: Optional[str]
        求めたい配列 (None なら答えない)
    **options: Any
        attach_data に渡す引数

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = attach_data(started(), place, **options)
    if reading(problem)["way"] == SINGLE_WAY:
        problem = answered(problem, SETS, KINDS_WAY)
    if sought is not None:
        problem = answered(problem, SOUGHT, sought)

    return problem


def read_values(problem: dict, sought: str, **values: Any) -> dict:
    """
    1 件に 1 つの値を 1 件ずつの .npy に分けて置いたフォルダを, ML-EDA が読んだ後の
    記録に替えた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        3 つの場だけの, 問題の設定
    sought: str
        求めたい配列
    **values: Any
        値の列の名前から, 件ごとの値 (列の名前の後ろに _array が付いていれば, 付け
        る前が種類の名前)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    array = {"shape": [1, 8, 8], "dtype": "float32"}
    fields = {name: {"name": name, "column": name, "place": name,
                     "main": "force", "count": ITEMS, "shape": [8, 8]}
              for name in ("heat", "moved") if name != sought}
    shapes = content_shapes(SimpleNamespace(
        kind="array", roles={}, frame=pd.DataFrame({
            **{name: ["場所"] * ITEMS for name in ("path", *fields)}, **values
        }), source={
            "arrays": {"input": array,
                       "target": array if sought == "moved" else None},
            "array_choice": {"form": "folder", "stacked": None},
            "paired_arrays": [*fields.values()], "array_kinds": {
                "main": "force",
                "target": "moved" if sought == "moved" else None,
                "values": [{"column": name,
                            "place": name.removesuffix("_array")}
                           for name in values]
            }
        }
    ), {})
    held = problem["data"]["reading"]
    record = {**held["sets"], "sought": sought}
    problem = {**problem, "data": {
        **problem["data"], "shapes": shapes,
        "reading": {**held, "sets": record}
    }}

    return problem


def formulas(problem: dict) -> list[str]:
    """
    式の例の, 説明を除いた行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: list[str]
        行 (例が無ければ空)
    """
    names = problem["ml"]["parts"][0]["compose"]["names"] or ""
    lines = [line for line in names.splitlines() if not line.startswith("#")]

    return lines


@pytest.mark.parametrize("way", WAYS)
def test_values_are_in_example(tmp_path: Path, way: str) -> None:
    """
    1 件に 1 つの数が, どの置き方でも同じ名前で式に使え, 直す所の無い例に入る
    """
    problem = drafted(written(tmp_path / "data", way, speed=SPEED), "moved")
    assert formulas(problem) == [
        "F: モデル array, 画像 heat, speed -> target と同じ",
        "予測 = F(array, heat, speed)"
    ]
    assert "force、heat、speed から moved を求める" in (
        problem["ml"]["parts"][0]["compose"]["names"]
    )
    assert [item for item in check(problem) if ".compose." in item["id"]] == []
    [told] = [item["text"] for item in known_names(problem)
              if item["name"] == "speed"]
    assert told.endswith("に入れた、1 件に 1 つの値")
    assert ("同じファイル" in told) == (way == "npz")


@pytest.mark.parametrize("way", WAYS)
def test_values_left_out_of_example(tmp_path: Path, way: str) -> None:
    """
    件の番号に見える整数と, 種類の名前は, 式で使えるが, 例には入れない. 番号でない整
    数は例に入れる
    """
    problem = drafted(written(
        tmp_path / "data", way, case=np.arange(1, ITEMS + 1),
        kind=np.array(["steel", "tin"] * (ITEMS // 2)),
        layers=np.arange(ITEMS) % 4 + 1
    ), "moved")
    assert formulas(problem)[-1] == "予測 = F(array, heat, layers)"
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert "件の番号に見えるので、式の例には入れません" in texts["case"]
    assert "種類ごとの番号" in texts["kind"]
    assert "件の番号" not in texts["layers"]


def test_split_names_are_not_values(tmp_path: Path) -> None:
    """
    学習用とテスト用に分けて置いた配列の, 分け方の名前の列だけを, 式で使う値に並べな
    い. 同じ名前の数や種類の値と, 値が train と test でも読み込みの記録に無い列は残す.
    列を付けない ML-EDA でも確かめられるように, 読んだ後の表に足す
    """
    source = written(tmp_path / "data", "stacked", speed=SPEED,
                     folder_split=SPEED * 2)
    data = importlib.import_module("ml_eda").load_data(source)
    names = ["train"] * (ITEMS - 4) + ["test"] * 4
    # 同じ名前の値があるときに ML-EDA が付ける名前
    made = "folder_split_array"
    data.frame = data.frame.assign(**{made: names, "phase": names})
    shown = content_shapes(data, {})
    assert shown is not None
    assert {"speed", "folder_split", made, "phase"} <= {*shown}
    data.source["folder_split"] = {
        "column": made, "counts": {"train": ITEMS - 4, "test": 4}
    }
    assert content_shapes(data, {}) == {
        name: trait for name, trait in shown.items() if name != made
    }


@pytest.mark.parametrize("way", WAYS)
def test_values_beside_complex_fields(tmp_path: Path, way: str) -> None:
    """
    複素数の場と一緒でも, 1 件に 1 つの値はそのまま例に入る
    """
    wave = np.full((ITEMS, 8, 8), 1 + 2j, dtype="complex64")
    problem = drafted(written(tmp_path / "data", way, force=wave,
                              speed=SPEED), "moved")
    assert formulas(problem)[-2:] == [
        "F: モデル array_real, array_imag, 画像 heat, speed -> target と同じ",
        "予測 = F(array_real, array_imag, heat, speed)"
    ]
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


@pytest.mark.parametrize(("beside", "names"), [
    (("re",), ("real_part", "imag_part")),
    (("im", "real_part"), ("real_part_", "imag_part"))
])
def test_part_names_differ_from_data(
    tmp_path: Path, beside: tuple, names: tuple
) -> None:
    """
    複素数の場を求める例で, 実部と虚部に付ける名前は, データの名前と重ならない. レイノ
    ルズ数を re と書いたデータでも, 直す所の無い例が入る
    """
    wave = np.full((ITEMS, 8, 8), 1 + 2j, dtype="complex64")
    problem = drafted(written(tmp_path / "data", WAYS[0], moved=wave,
                              **{name: SPEED for name in beside}), "moved")
    [line] = [item for item in formulas(problem) if "モデル" in item]
    assert line.endswith(f"-> {names[0]} は target_real と同じ, "
                         f"{names[1]} は target_imag と同じ")
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


def test_values_of_separate_files(tmp_path: Path) -> None:
    """
    1 件ずつの .npy に分けて置いた値を表の列として読んだ記録からも, .npz と同じ名前と
    同じ例になる. 値を求めたいときは, 全ての場から値を計算する例になる
    """
    problem = drafted(written(tmp_path / "data", "npz"), "moved")
    held = read_values(problem, "moved", speed=SPEED, mean_array=SPEED,
                       case=np.arange(ITEMS),
                       rare=[1.0] + [np.nan] * (ITEMS - 1))
    draft = set_draft(set_names(held))
    assert "force、heat、speed、mean から moved を求める" in draft["names"]
    assert draft["names"].endswith("予測 = F(array, heat, speed, mean_array)")
    texts = {item["name"]: item["text"] for item in known_names(held)}
    assert texts["speed"].endswith("同じフォルダに入れた、1 件に 1 つの値")
    assert "件の番号に見えるので" in texts["case"]
    assert "12 件のうち 1 件にしか無い" in texts["rare"]

    held = read_values(problem, "mean", speed=SPEED, mean_array=SPEED)
    draft = set_draft(set_names(held))
    assert "force、heat、moved、speed から mean を求める" in draft["names"]
    assert ("F: モデル array, 画像 heat, 画像 moved, speed -> mean_array と"
            "同じ") in draft["names"]
    assert draft["uses"] == "mean (mean_array と並べる): 予測"

    # 列の名前が種類の名前と同じなら, 出す値には別の名前を付ける
    held = read_values(problem, "speed", speed=SPEED)
    assert set_draft(set_names(held))["uses"] == (
        "求めた値 (speed と並べる): 予測"
    )

    # 件の番号と, 少しの件にしか無い値を求めたいときは, 例を入れない
    for name, values in (("case", np.arange(ITEMS)),
                         ("rare", [1.0] + [np.nan] * (ITEMS - 1))):
        assert set_names(read_values(problem, name, **{name: values})) is None


@pytest.mark.parametrize("way", ["npz", *PLACES])
@pytest.mark.parametrize("lost", [2, ITEMS - 2])
def test_values_of_few_items(tmp_path: Path, way: str, lost: int) -> None:
    """
    半分より少ない件にしか無い値は例に入れず, 式で使うと残りの件を使わないことを伝え
    る. 少しの件だけに無い値は例に入れる
    """
    speed: Any = np.where(np.arange(ITEMS) < lost, np.nan, SPEED)
    if way in PLACES:
        speed = [None if np.isnan(item) else item for item in speed]
    place = written(tmp_path / "data", way, speed=speed)
    problem = drafted(place, "moved")
    few = lost > ITEMS / 2
    assert ("speed" in formulas(problem)[-1]) != few
    [told] = [item["text"] for item in known_names(problem)
              if item["name"] == "speed"]
    assert ("12 件のうち 2 件にしか無い" in told) == few


@pytest.mark.parametrize("name", ["speed", "max"])
def test_value_is_sought(tmp_path: Path, name: str) -> None:
    """
    1 件に 1 つの値も求めたい配列に選べて, 全ての場からその値を計算する, 直す所の無
    い例が入る (値を表の列として読む ML-EDA が無ければ, 確かめる置き方が無い)
    """
    if not PLACES:
        return
    place = written(tmp_path / "data", "runs",
                    **{name: SPEED, "layers": SPEED})
    problem = drafted(place, None)
    [asked] = [item for item in questions(problem) if item["id"] == SOUGHT]
    assert name in [item["value"] for item in asked["choices"]]
    problem = answered(problem, SOUGHT, name)
    held = next(key for key, trait in problem["data"]["shapes"].items()
                if name in (trait.get("origin"), trait.get("column")))
    assert formulas(problem) == [
        f"F: モデル array, 画像 heat, 画像 moved, layers -> {held} と同じ",
        "予測 = F(array, heat, moved, layers)"
    ]
    compose = problem["ml"]["parts"][0]["compose"]
    assert f"から {name} を求める" in compose["names"]
    assert compose["uses"].endswith(f" ({held} と並べる): 予測")
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


def test_condition_with_axes(tmp_path: Path) -> None:
    """
    計算ごとに保存した座標の x と y は, 入力にも正解にも選ばずに読む. 入力が条件の
    数だけになる課題でも, 座標の場は画像としてモデルに渡す
    """
    x, y = np.meshgrid(np.arange(8.0), np.arange(8.0))
    source = write_sets(tmp_path / "data", "run_{run}/{kind}", {"flow": 1.0})
    for place, speed in zip(sorted(source.iterdir()), SPEED):
        for name, value in {"x": x, "y": y, "speed": speed}.items():
            np.save(place / f"{name}.npy", value)
    problem = attach_data(started(), str(source))
    [guess] = reading(problem)["readings"]
    assert (guess["main"], guess["target"]) == ("flow", None)
    problem = answered(problem, SOUGHT, "flow")
    assert problem["data"]["shapes"]["array"]["origin"] == "speed"
    assert formulas(problem) == [
        "F: モデル array, 画像 x_other, 画像 y -> target と同じ",
        "予測 = F(array, x_other, y)"
    ]
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


@pytest.mark.parametrize(("way", "sought"), [("npz", "moved"), *(
    [("runs", "moved"), ("folder", "speed")] if PLACES else []
)])
def test_train_on_values(tmp_path: Path, way: str, sought: str) -> None:
    """
    求めたい配列を選んだだけの問題の学習が, 1 件に 1 つの値を使って終わりまで通り,
    選んだものに近づく
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(1)
    speed = numbers.uniform(0.5, 2.0, ITEMS).astype("float32")
    place = Path(written(tmp_path / "data", way, speed=speed))

    # 動いた量を, 力と速さから決まる値に替える
    if way == "npz":
        held = dict(np.load(place))
        held["moved"] = held["force"] * speed[:, None, None]
        np.savez(place, **held)
    for run in range(ITEMS if way != "npz" else 0):
        spots = {kind: place / f"{PLACES[way].format(kind=kind, run=run)}.npy"
                 for kind in ("force", "moved")}
        np.save(spots["moved"], np.load(spots["force"]) * speed[run])
    problem = drafted(str(place), sought, copy_to=str(tmp_path / "copies"))
    assert problem["ml"]["parts"][0]["compose"]["names"]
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
    shutil.rmtree(project)
