"""
1 回の計算の全ての時刻を 1 つの .npy に並べたデータを, 役割「式で組み立てる」で, 時
刻ごとの件として使えることを確認するテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from composed import PART
from ml_quest import (
    answer, attach_data, get_value, inspect_data, new_problem, recipe_from
)
from ml_quest.compose_guide import known_names
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.questions import TOGETHER
from test_array_values import value_problem
from test_compose_camera_rows import near_problem
from test_compose_motion import finished
from test_compose_rows import train
from test_compose_together import exported
from test_compose_training import TRAINING

# 次の時刻の立体の場を使う式. 1 つの時刻ごとに値が 1 ずつ上がる
FIELDS = {
    "names": "次の場: array の次の行, file ごと\nF: モデル array -> array と同じ",
    "terms": "次の時刻: mse(array + F(array), 次の場)",
    "measures": "進み: max(abs(次の場 - array - 1))",
    "uses": "今の平均: mean(reshape(array, -1, 128), dim=1)"
}

# 次の時刻の場を予測する課題の形の答え
FORECAST = {"keeps": ["answers"], "materials": ["field"], "shapes": ["map"],
            "clues": ["simulation"]}


def write_runs(root: Path, runs: int, count: int = 6, first: int = 0) -> Path:
    """
    1 回の計算の時刻を先頭の軸に並べた立体の場を, 1 つずつ .npy に書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    runs: int
        計算の数
    count: int = 6
        1 回の計算の時刻の数
    first: int = 0
        始めの計算の, 始めの時刻の値 (時刻ごとに 1, 計算ごとに 20 ずつ上げる)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    root.mkdir(parents=True)
    for run in range(runs):
        steps = first + run * 20 + np.arange(count, dtype="float32")
        np.save(root / f"計算{run}.npy", np.broadcast_to(
            steps.reshape(-1, 1, 1, 1, 1), (count, 2, 4, 4, 4)
        ))

    return root


def frame_problem(root: Path, source: Path, **form: list) -> dict:
    """
    式で組み立てる問題に, 時刻を並べた配列のフォルダを入れる関数

    Parameters
    ----------
    root: Path
        データの写しを置く場所
    source: Path
        配列のフォルダ
    **form: list
        課題の形の答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    problem = answer(new_problem("流れ"), "ml.use", True)
    for key, value in {**form, "role": "compose"}.items():
        problem = answer(problem, f"{PART}.{key}", value)
    problem = attach_data(problem, str(source), copy_to=str(root / "copies"))

    return problem


def test_each_run_stays_together(tmp_path: Path) -> None:
    """
    時刻ごとの件に分かれ, 計算の名前と時刻の番号を式で使える. 前後の時刻を使わな
    い式でも計算ごとに分け, 空にすれば, 値が良く出ることを伝える
    """
    problem = frame_problem(tmp_path, write_runs(tmp_path / "flow", 8))
    shapes = problem["data"]["shapes"]
    assert shapes["array"]["shape"] == [2, 4, 4, 4]
    assert {"file", "frame"} <= set(shapes)
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert texts["file"].startswith("1 回の計算の名前")
    assert texts["frame"].startswith("1 回の計算の中の時刻の番号")
    assert get_value(problem, TOGETHER) == "file"

    for name, text in (("names", "E: モデル array -> 4\nD: モデル 4 -> array と"
                        "同じ"), ("terms", "元: mse(D(E(array)), array)")):
        problem = answer(problem, f"{PART}.compose.{name}", text)
    assert recipe_from(problem)["recipe"]["split"]["column"] == "file"
    frames = exported(problem, tmp_path / "out")
    runs = [set(frame["file"]) for frame in frames.values()]
    assert set(frames) == {"train", "valid", "test"}
    assert sum(map(len, runs)) == len(set.union(*runs)) == 8

    for value, words in (("file", "計算ごと (列 file) に分ける下書き"),
                         (None, "分割の下書きは、1 件ずつ無作為に分けます。")):
        told = [item["message"] for item in inspect_data(
            answer(problem, TOGETHER, value)
        )["findings"]]
        assert sum(words in message for message in told) == 1


@pytest.mark.parametrize("case, column, split, words", [
    ("wave_class", "種類", "stratified", "計算ごとではなく、件ごとに分けます。"),
    ("field_value", "強さ", "file", "計算ごと (列 file) に分ける下書き"),
    (None, "回", "回", "式に書いた回 (列 回) ごとに分けます。"),
    (None, "file", "file", "計算ごと (列 file) に分ける下書き"),
])
def test_split_of_runs_is_told(
    tmp_path: Path, case: Optional[str], column: str, split: str, words: str
) -> None:
    """
    計算ごとの値を表に書いた課題でも, 分割の下書きと, 画面の文が合う
    """
    source = write_runs(tmp_path / "flow", 8, count=5)
    lines = [f"計算{run}.npy,{'甲乙'[run % 2]},{run / 2},{run // 2}"
             for run in range(8)]
    (source / "metadata.csv").write_text(
        "\n".join(["file_name,種類,強さ,回", *lines]), encoding="utf-8"
    )
    if case:
        problem = value_problem(source, case, column)
    else:
        problem = frame_problem(tmp_path, source)
        for name, text in (("names", f"次: array の次の行, {column} ごと\nF: モ"
                            "デル array -> array と同じ"),
                           ("terms", "差: mse(F(array), 次)")):
            problem = answer(problem, f"{PART}.compose.{name}", text)
    made = recipe_from(problem)["recipe"]["split"]
    assert split in (made["method"], made.get("column"))
    [told] = [item["message"] for item in inspect_data(problem)["findings"]
              if "隣の時刻" in item["message"]]
    assert words in told


def test_one_run_is_split_by_time(tmp_path: Path) -> None:
    """
    計算が 1 つなら, 後ろの時刻を検証用とテスト用にし, 境目の時刻が似ていることを
    伝える. 課題の形に答えれば, 次の時刻の場を予測する例も入る
    """
    source = write_runs(tmp_path / "flow", 1, count=20)
    drafted = frame_problem(tmp_path, source, **FORECAST)
    assert "file ごと" in get_value(drafted, f"{PART}.compose.names")
    assert compose_faults(drafted) == []
    assert recipe_from(drafted)["recipe"]["split"]["method"] == "time"
    problem = frame_problem(tmp_path, source)
    assert get_value(problem, TOGETHER) is None
    for name, text in (("names", "次の場: array の次の行, file ごと\nF: モデル "
                        "array -> array と同じ"),
                       ("terms", "次: mse(F(array), 次の場)")):
        problem = answer(problem, f"{PART}.compose.{name}", text)
    made = recipe_from(problem)
    assert made["recipe"]["split"]["method"] == "time"
    assert any("境目の時刻" in note for note in made["notes"])
    frames = exported(problem, tmp_path / "out")
    held = [sorted(frame["frame"]) for frame in frames.values()]
    assert [*held[0], *held[1], *held[2]] == list(range(20))


def test_next_field_draft_fits_runs(tmp_path: Path) -> None:
    """
    計算の結果をまねて場を出すと答えて, 計算ごとの配列を入れると, 次の時刻の場を予
    測する例が入り, 直す所が無い. ほかのデータに替えると消え, 書き替えた後は残る
    """
    source = write_runs(tmp_path / "flow", 4)
    plain = frame_problem(tmp_path, source)
    assert not get_value(plain, f"{PART}.compose.names")
    problem = frame_problem(tmp_path, source, **FORECAST)
    written = get_value(problem, f"{PART}.compose.names")
    assert "次の場: array の次の行, file ごと" in written
    assert compose_faults(problem) == []
    assert recipe_from(problem)["recipe"]["split"]["column"] == "file"

    np.save(tmp_path / "one.npy", np.zeros((2, 4)))
    other = tmp_path / "other"
    other.mkdir()
    for index in range(4):
        np.save(other / f"{index}.npy", np.full((2, 4), index, "float32"))
    moved = attach_data(problem, str(other), copy_to=str(tmp_path / "copies"))
    assert not get_value(moved, f"{PART}.compose.names")
    changed = answer(problem, f"{PART}.compose.names", f"{written}\nk: 0.5")
    moved = attach_data(changed, str(other), copy_to=str(tmp_path / "copies"))
    assert get_value(moved, f"{PART}.compose.names").endswith("k: 0.5")


def test_run_of_each_file_is_offered(tmp_path: Path) -> None:
    """
    前後の時刻の行に分け方を書かなければ, 計算の名前で分ける書き方を伝える
    """
    problem = frame_problem(tmp_path, write_runs(tmp_path / "flow", 3))
    problem = answer(problem, f"{PART}.compose.names",
                     "次の場: array の次の行\nF: モデル array -> array と同じ")
    problem = answer(problem, f"{PART}.compose.terms",
                     "次: mse(F(array), 次の場)")
    assert "行の後に「, file ごと」" in str(compose_faults(problem))


@pytest.mark.parametrize("written", [False, True])
def test_file_column_of_table_is_not_offered(
    tmp_path: Path, written: bool
) -> None:
    """
    行ごとに違うファイルの名前の列 file が先にある表では, 回の番号の列で分ける書き
    方を勧める
    """
    pytest.importorskip("ml_eda")
    source = tmp_path / "photos.csv"
    pd.DataFrame({
        "file": [f"{index:03}.png" for index in range(40)],
        "episode": np.repeat(range(8), 5), "x": np.arange(40.0) % 7,
        "u": np.arange(40.0) % 3
    }).to_csv(source, index=False)
    problem = answer(new_problem("表"), "ml.use", True)
    model = "F: モデル x, u -> 1"
    for key, value in (("role", "compose"), ("compose.names", (
        f"次のx: x の次の行\n{model}" if written else model
    )), ("compose.terms", "差: mse(F(x, u), 次のx)")):
        problem = answer(problem, f"{PART}.{key}", value)
    problem = attach_data(problem, str(source))
    told = str([*compose_faults(problem), *compose_notes(problem)])
    assert "episode ごと" in told and "file ごと" not in told


def test_file_column_beside_photos_is_not_offered(tmp_path: Path) -> None:
    """
    写真と一緒に置いた表に, 写真ごとに違う列 file があっても, 回の番号の列を勧める
    """
    pytest.importorskip("ml_eda")
    image_module = pytest.importorskip("PIL.Image")
    names = [f"{index:03}.png" for index in range(12)]
    for index, name in enumerate(names):
        image_module.new("RGB", (16, 16), (index * 20, 0, 0)).save(
            tmp_path / name
        )
    pd.DataFrame({
        "file_name": names, "file": range(12),
        "episode": np.repeat(range(3), 4)
    }).to_csv(tmp_path / "metadata.csv", index=False)
    problem = answer(new_problem("写真"), "ml.use", True)
    for key, value in (("role", "compose"), (
        "compose.names", "次の写真: image の次の行\nF: モデル image -> image と同じ"
    ), ("compose.terms", "差: mse(F(image), 次の写真)")):
        problem = answer(problem, f"{PART}.{key}", value)
    problem = attach_data(problem, str(tmp_path))
    assert "行の後に「, episode ごと」" in str(compose_faults(problem))


@pytest.mark.parametrize("runs, count", [(6, 4), (1, 12)])
def test_train_reads_frames_in_order(
    runs: int, count: int, tmp_path: Path
) -> None:
    """
    学習に渡る次の時刻の場は, 同じ計算の 1 つ先のもの. 計算が 1 つで, 学習用と検
    証用の境目でつながる時刻でも同じ. 学習の後に, 新しい計算の .npy を渡すと, 時
    刻ごとに計算できる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    source = write_runs(tmp_path / "flow", runs, count)
    problem = near_problem(tmp_path, source, **FIELDS)
    _, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    assert measures["進み"] == pytest.approx(0, abs=1e-5)

    fresh = write_runs(tmp_path / "fresh", 1, 3, 50)
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    result = inference.predict(bundle, str(fresh))
    assert result["output"].map(np.mean).tolist() == pytest.approx(
        [50, 51, 52]
    )
