"""
風の速さや向きのような条件の値から, 計算した場の配列を求める課題で, 式の例が入り, 学
習と推論まで進めることを確認するテスト
"""
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, attach_data, check, inspect_data, make_project, questions,
    reread_data, stale_reading
)
from ml_quest.conditions import repeated_conditions
from ml_quest.problem import get_value
from ml_quest.questions import (
    INTEGERS, JOINED_COLUMNS, SOUGHT, SOUGHT_COLUMN, TOGETHER
)
from test_array_sets import packed_kinds, started
from test_compose_training import TRAINING, export_dataset

ITEMS, SIZE = 40, 8

# 1 つの .npz, まとめた配列, 種類ごとのフォルダ, 計算ごとのフォルダ, 場の .npy と条件
# の表 (metadata.csv)
WAYS = ("npz", "stacked", "each", "runs", "table")
FILES, TABLE = WAYS[:-1], WAYS[-1]

MATERIALS = "ml.parts.0.materials"
NAMES, TERMS, MEASURES, USES = [
    f"ml.parts.0.compose.{part}"
    for part in ("names", "terms", "measures", "uses")
]


def conditions(*names: str) -> dict[str, np.ndarray]:
    """
    件ごとに違う条件の値を作る関数

    Parameters
    ----------
    *names: str
        条件の名前

    Returns
    ----------
    held: dict[str, np.ndarray]
        名前から値 (0 から 1. material だけは材質の名前)
    """
    random = np.random.default_rng(0)
    held = {name: random.uniform(0, 1, ITEMS).round(4) for name in names}
    if "material" in held:
        held["material"] = np.where(held["material"] < 0.5, "cu", "fe")

    return held


def fields(held: dict[str, np.ndarray]) -> np.ndarray:
    """
    条件の値だけで決まる場を作る関数

    Parameters
    ----------
    held: dict[str, np.ndarray]
        条件の値

    Returns
    ----------
    heat: np.ndarray
        件ごとの場 (山の位置と高さと, 材質が fe なら向きが, 条件で変わる)
    """
    count = len(next(iter(held.values())))
    speed, angle = [held.get(name, np.full(count, 0.5))
                    for name in ("speed", "angle")]
    across, along = np.meshgrid(*[np.linspace(0, 1, SIZE)] * 2)
    away = (across - speed[:, None, None]) ** 2 + (
        along - angle[:, None, None]
    ) ** 2
    heat = ((1 + speed[:, None, None]) * np.exp(-8 * away)).astype("float32")
    if "material" in held:
        heat[held["material"] == "fe"] *= -1

    return heat


def written(root: Path, way: str, held: dict[str, np.ndarray],
            heat: np.ndarray) -> str:
    """
    場と条件の値を, 決めた置き方で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    way: str
        置き方 (WAYS)
    held: dict[str, np.ndarray]
        条件の値
    heat: np.ndarray
        件ごとの場

    Returns
    ----------
    place: str
        入れるデータの場所
    """
    packed_kinds()
    pytest.importorskip("ml_eda.stacked")
    root.mkdir(parents=True)
    whole = {**held, "heat": heat}
    if way == "npz":
        np.savez(root / "data.npz", **whole)
        return str(root / "data.npz")
    if way == TABLE:
        for index, field in enumerate(heat):
            np.save(root / f"{index:03}.npy", field)
        with (root / "metadata.csv").open("w", newline="") as file:
            rows = csv.writer(file)
            rows.writerow(["file_name", *held])
            rows.writerows([f"{index:03}.npy", *values] for index, values
                           in enumerate(zip(*held.values())))
        return str(root)
    for name, items in whole.items():
        if way == "stacked":
            np.save(root / f"{name}.npy", items)
            continue
        for index, item in enumerate(items):
            place = root / (f"{name}/{index:03}.npy" if way == "each"
                            else f"case_{index:03}/{name}.npy")
            place.parent.mkdir(exist_ok=True)
            np.save(place, item)

    return str(root)


def asked(problem: dict, key: str) -> dict:
    """
    今の答えでの, 1 つの問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    question: dict
        applies と choices のある問い
    """
    [question] = [item for item in questions(problem) if item["id"] == key]

    return question


def chosen(place: str, way: str, goal: str = "heat") -> dict:
    """
    データを入れて, 求めたいものを選んだ問題の設定を返す関数

    Parameters
    ----------
    place: str
        データの場所
    way: str
        置き方 (WAYS)
    goal: str = "heat"
        求めたい配列か値の名前

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = started()
    if way == TABLE:
        problem = answer(problem, MATERIALS, ["field", "table"])
    problem = attach_data(problem, place)
    if way == TABLE:
        goal = "array" if goal == "heat" else goal
        assert goal in [item["value"] for item
                        in asked(problem, SOUGHT_COLUMN)["choices"]]
        problem = answer(problem, SOUGHT_COLUMN, goal)
        return problem
    assert goal in [item["value"] for item
                    in asked(problem, SOUGHT)["choices"]]
    problem = reread_data(answer(problem, SOUGHT, goal))

    return problem


def lines(problem: dict) -> list[str]:
    """
    入った式の例の, 説明を除いた行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    held: list[str]
        「式で使うもの」の, # で始まらない行
    """
    held = [line for line in (get_value(problem, NAMES) or "").splitlines()
            if not line.startswith("#")]

    return held


def faults(problem: dict) -> list[str]:
    """
    式の欄の確認の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[str]
        check の結果のうち, 式の欄のもの
    """
    found = [item["message"] for item in check(problem)
             if ".compose." in item["id"]]

    return found


def noted(problem: dict) -> list[str]:
    """
    まとめて分ける列を選ぶように伝える, データの気付きを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[str]
        画面の文
    """
    found = [item["message"] for item in inspect_data(problem)["findings"]
             if "だけが違う件が" in item["message"]]

    return found


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("names", [
    ("speed",), ("speed", "tilt", "width"), ("speed", "material")
])
def test_field_is_sought(
    tmp_path: Path, way: str, names: tuple[str, ...]
) -> None:
    """
    どの置き方でも, 場を選ぶと, 条件の値だけから場を求める, 直す所の無い例が入る. い
    つも平均の場を答えたときの値も並ぶ
    """
    held = conditions(*names)
    place = written(tmp_path / "data", way, held, fields(held))
    problem = chosen(place, way)
    given = ", ".join(names)
    called = "1 件ごとの配列" if way == TABLE else "heat"
    assert get_value(problem, NAMES).startswith(
        f"# 入れた配列に合わせてあります。F は、{'、'.join(names)} から {called} "
        "(array) を求めるモデルです\n"
    )
    assert lines(problem) == [f"F: モデル {given} -> array と同じ",
                              f"予測 = F({given})"]
    assert get_value(problem, TERMS) == "差: mse(予測, array)"
    assert get_value(problem, MEASURES).splitlines() == [
        "相対誤差 (小さいほど良い): norm(予測 - array) / norm(array)",
        "いつも平均の配列を答えたときの相対誤差: "
        "norm(mean(array, dim=0, keepdim=True) - array) / norm(array)"
    ]
    assert get_value(problem, USES) == (
        ("求めた配列" if way == TABLE else "heat") + " (array と並べる): 予測"
    )
    assert faults(problem) == [] == stale_reading(problem)
    assert not asked(problem, INTEGERS)["applies"]
    assert reread_data(problem) == problem


@pytest.mark.parametrize("way", FILES)
def test_words_left_out_are_told(tmp_path: Path, way: str) -> None:
    """
    計算の名前と, まとめて分ける列に選んだ文字は, 渡していないことを伝える. 場から値
    を求めるときの文字も同じで, 伝えた渡し方で直すと, 直す所の無い式になる
    """
    held = {**conditions("speed", "material"),
            "run_name": np.repeat([f"run{index}" for index in range(8)], 5)}
    place = written(tmp_path / "data", way, held, fields(held))
    told = ("は、文字なので、F に渡していません。渡すなら、モデルの行と F(…) の両方"
            "に、同じ順で名前を足します")
    problem = chosen(place, way)
    assert get_value(problem, NAMES).splitlines()[1] == f"# run_name {told}"
    assert sorted(lines(problem)[-1][7:-1].split(", ")) == [
        "material", "speed"
    ]
    grouped = answer(problem, TOGETHER, "material")
    assert lines(grouped)[-1] == "予測 = F(speed)"
    assert get_value(grouped, NAMES).splitlines()[1] == (
        f"# material、run_name {told}"
    )

    turned = reread_data(answer(problem, SOUGHT, "speed"))
    text = get_value(turned, NAMES)
    assert lines(turned) == ["F: モデル array -> speed と同じ",
                             "予測 = F(array)"]
    assert text.splitlines()[1] == f"# material、run_name {told}"
    added = answer(turned, NAMES, text.replace(
        "モデル array", "モデル array, material"
    ).replace("F(array)", "F(array, material)"))
    assert faults(added) == [] == faults(turned) == faults(grouped)


@pytest.mark.parametrize("way", WAYS)
def test_direction_follows_answer(tmp_path: Path, way: str) -> None:
    """
    値を選べば, 場から値を求める例になり, 場を選び直すと, 向きが替わる
    """
    held = conditions("speed", "width")
    place = written(tmp_path / "data", way, held, fields(held))
    problem = chosen(place, way, "speed")
    assert lines(problem)[-2:] == ["F: モデル array, width -> speed と同じ",
                                   "予測 = F(array, width)"]
    if way == TABLE:
        problem = answer(problem, SOUGHT_COLUMN, "array")
    else:
        problem = reread_data(answer(problem, SOUGHT, "heat"))
    assert lines(problem) == ["F: モデル speed, width -> array と同じ",
                              "予測 = F(speed, width)"]

    # 自分で書いた式は変えない
    own = "F: モデル array -> speed と同じ\n答え = F(array)"
    problem = answer(problem, NAMES, own)
    problem = answer(problem, SOUGHT_COLUMN, "speed") if way == TABLE else (
        reread_data(answer(problem, SOUGHT, "speed"))
    )
    assert get_value(problem, NAMES) == own


@pytest.mark.parametrize("way", WAYS)
def test_numbered_field_is_kinds(tmp_path: Path, way: str) -> None:
    """
    0 と 1 だけの場は種類の番号とみなした例にし, 問いで選び直せる. 値を求めるときは
    聞かない
    """
    held = conditions("speed", "width")
    heat = (fields(held) > 0.5).astype("uint8")
    place = written(tmp_path / "data", way, held, heat)
    problem = chosen(place, way)
    assert lines(problem)[0] == f"F: モデル speed, width -> 2 x {SIZE} x {SIZE}"
    assert asked(problem, INTEGERS)["applies"]
    assert get_value(problem, INTEGERS) == "classes"
    problem = answer(problem, INTEGERS, "amounts")
    assert lines(problem) == ["F: モデル speed, width -> array と同じ",
                              "予測 = F(speed, width)"]
    assert faults(problem) == []
    problem = chosen(place, way, "speed")
    assert not asked(problem, INTEGERS)["applies"]


@pytest.mark.parametrize("way", ["npz", "each", TABLE])
def test_blank_places_are_not_counted(tmp_path: Path, way: str) -> None:
    """
    番号の場に -1 があれば, 種類と答えたときは, 種類を付けない所として誤差に数えない
    """
    held = conditions("speed")
    kinds = (fields(held) * 10).astype("int64") % 4
    kinds[:, :2] = -1
    problem = chosen(written(tmp_path / "data", way, held, kinds), way)
    problem = answer(problem, INTEGERS, "classes")
    assert lines(problem)[0] == f"F: モデル speed -> 4 x {SIZE} x {SIZE}"
    assert "-100" in get_value(problem, TERMS)
    assert faults(problem) == []


@pytest.mark.parametrize("way", ["npz", "each", TABLE])
def test_complex_field_is_split(tmp_path: Path, way: str) -> None:
    """
    複素数の場は, 実部と虚部に分けて求める
    """
    held = conditions("speed")
    heat = fields(held)
    place = written(tmp_path / "data", way, held,
                    (heat + 1j * heat[:, ::-1]).astype("complex64"))
    problem = chosen(place, way)
    assert "F: モデル speed -> re は array_real と同じ, im は array_imag と同じ" in (
        lines(problem)
    )
    assert faults(problem) == []


@pytest.mark.parametrize("way", ["each", "runs", TABLE])
def test_uneven_curves_leave_padding(tmp_path: Path, way: str) -> None:
    """
    件ごとに長さの違う曲線は, 埋めた所を誤差に数えない
    """
    held = conditions("speed")
    curves = np.empty(ITEMS, dtype=object)
    for index in range(ITEMS):
        curves[index] = np.sin(np.arange(12 + index % 5) * 0.3).astype(
            "float32"
        )
    problem = chosen(written(tmp_path / "data", way, held, curves), way)
    assert lines(problem)[0] == "F: モデル speed -> array と同じ"
    assert get_value(problem, TERMS) == (
        "差: mean(埋めていない所 * (予測 - array)^2)"
    )
    assert "平均の配列" not in get_value(problem, MEASURES)
    assert faults(problem) == []


@pytest.mark.parametrize("way", FILES)
def test_field_needs_conditions(tmp_path: Path, way: str) -> None:
    """
    場を決められる値の無いデータ (記録の番号か, 動作の後で分かる値だけ) では, 場を選べ
    ない
    """
    value = conditions("speed")["speed"]
    for name, values in {"episode": np.arange(ITEMS) // 4,
                         "reward": value}.items():
        held = {name: values}
        place = written(tmp_path / name, way, held, fields({"speed": value}))
        question = asked(attach_data(started(), place), SOUGHT)
        assert "heat" not in [item["value"] for item in question["choices"]]


def test_columns_are_chosen(tmp_path: Path) -> None:
    """
    表の列は, 渡すものだけを選べる. 同じ条件の件をまとめて分ける列は, 番号なら渡さず,
    条件の値なら渡す. array という名前の列があれば, 配列そのものは選べない
    """
    held = conditions("speed", "width")
    held = {name: np.repeat(values[::4], 4) for name, values in held.items()}
    held |= {"run_id": np.repeat(np.arange(ITEMS // 4), 4),
             "time": np.tile(np.linspace(0.1, 0.4, 4), ITEMS // 4)}
    place = written(tmp_path / "data", TABLE, held, fields(held))
    problem = answer(chosen(place, TABLE), TOGETHER, "speed")
    assert lines(problem)[-1] == "予測 = F(speed, width, run_id, time)"
    problem = answer(problem, TOGETHER, "run_id")
    assert lines(problem)[-1] == "予測 = F(speed, width, time)"
    problem = answer(problem, JOINED_COLUMNS, ["width", "time"])
    assert lines(problem)[-1] == "予測 = F(width, time)"
    assert faults(problem) == []

    held = {"speed": held["speed"], "array": held["width"]}
    place = written(tmp_path / "named", TABLE, held, fields(held))
    problem = attach_data(answer(started(), MATERIALS, ["field", "table"]),
                          place)
    assert [item["value"] for item
            in asked(problem, SOUGHT_COLUMN)["choices"]] == ["speed", "array"]
    problem = answer(problem, SOUGHT_COLUMN, "array")
    assert lines(problem) == ["F: モデル array, speed -> array_ と同じ",
                              "予測 = F(array, speed)"]


@pytest.mark.parametrize("way", WAYS)
def test_times_are_kept_together(tmp_path: Path, way: str) -> None:
    """
    時刻だけが違う件が並ぶデータでは, まとめて分ける列を勧め, 選ぶと消える. 件ごとに条
    件の違うデータと, 値を求める向きでは勧めない
    """
    once = {name: values[::4] for name, values
            in conditions("speed", "width").items()}
    held = {name: np.repeat(values, 4) for name, values in once.items()}
    held["time"] = np.tile(np.linspace(0.1, 0.4, 4), ITEMS // 4)
    problem = chosen(written(tmp_path / "data", way, held, fields(held)), way)
    [note] = noted(problem)
    assert note.startswith(
        "データの気付き: speed などの条件が同じで、time だけが違う件が、4 件ずつあり"
        "ます。"
    )
    assert note.endswith("で speed を選んでください。")
    problem = answer(problem, TOGETHER, "speed")
    assert noted(problem) == [] == faults(problem)
    given = lines(problem)[-1].removeprefix("予測 = F(").removesuffix(")")
    assert {*given.split(", ")} == {"speed", "width", "time"}
    assert noted(chosen(get_value(problem, "data.source"), way, "speed")) == []

    held = conditions("speed", "width", "time")
    problem = chosen(written(tmp_path / "apart", way, held, fields(held)), way)
    assert noted(problem) == []


@pytest.mark.parametrize(("columns", "found"), [
    ({"speed": 6, "time": 5}, ("speed", "time", 5)),
    ({"time": 5, "speed": 6}, ("speed", "time", 5)),
    ({"speed": 6, "angle": 5}, None), ({"speed": 3, "time": 5}, None),
    ({"speed": 6, "angle": 5, "time": 4}, None), ({"time": 30}, None)
])
def test_only_one_difference_is_told(
    columns: dict[str, int], found: Optional[tuple]
) -> None:
    """
    条件を全ての組み合わせで試したデータと, 時刻か分からない 2 つの条件と, 条件の種類が
    少ないデータでは, まとめて分ける列を勧めない
    """
    grid = np.meshgrid(*[np.arange(count) for count in columns.values()])
    frame = pd.DataFrame({name: values.ravel() * 0.1 for name, values
                          in zip(columns, grid)})
    assert repeated_conditions(frame, [*columns]) == found


@pytest.mark.parametrize("way", WAYS)
def test_answer_follows_data(tmp_path: Path, way: str) -> None:
    """
    同じ形のデータに入れ替えると, 選んだ場と例が残り, 値の無いデータに替えると, 答えが
    消える
    """
    held = conditions("speed", "width")
    problem = chosen(written(tmp_path / "data", way, held, fields(held)), way)
    more = {name: np.concatenate([values, values * 0.9])
            for name, values in held.items()}
    place = written(tmp_path / "more", way, more, fields(more))
    again = attach_data(problem, place)
    assert lines(again) == lines(problem)
    assert get_value(again, "data.source") == place

    # 場だけのデータ
    bare = tmp_path / "bare"
    bare.mkdir()
    for index, field in enumerate(fields(held)):
        np.save(bare / f"{index:03}.npy", field)
    left = attach_data(problem, str(bare))
    assert get_value(left, SOUGHT) is None is get_value(left, SOUGHT_COLUMN)


@pytest.mark.parametrize(("way", "names"), [
    ("npz", ("speed", "material")), ("each", ("speed", "angle", "width")),
    (TABLE, ("speed", "angle"))
])
def test_field_reaches_inference(
    tmp_path: Path, way: str, names: tuple[str, ...]
) -> None:
    """
    学習した推論パッケージに条件の表だけを渡すと, 場が返り, いつも平均の場を答えるより
    ずっと近い
    """
    for module in (*TRAINING, "ml_inference"):
        pytest.importorskip(module)
    held = conditions(*names)
    problem = chosen(written(tmp_path / "data", way, held, fields(held)), way)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=60", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [package] = (project / "outputs/compose").glob("*/*/inference")
    [formula] = json.loads(
        (package / "formulas.json").read_text("utf-8")
    )["formulas"]

    fresh = {name: values[::-1] if name == "material" else (
        values[::-1] * 0.8 + 0.1
    ) for name, values in conditions(*names).items()}
    with (tmp_path / "new.csv").open("w", newline="") as file:
        rows = csv.writer(file)
        rows.writerow([*fresh])
        rows.writerows(zip(*fresh.values()))
    import ml_inference

    answers = ml_inference.predict(package / formula["bundle"],
                                   tmp_path / "new.csv")["output"]
    truth = fields(fresh)
    found = np.stack([np.asarray(item, float) for item in answers]).reshape(
        truth.shape
    )
    usual = np.sqrt(np.mean((fields(held).mean(axis=0) - truth) ** 2))
    assert np.sqrt(np.mean((found - truth) ** 2)) < usual * 0.5
