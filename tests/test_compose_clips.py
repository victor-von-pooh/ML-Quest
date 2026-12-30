"""
1 本の動画のコマを 1 つのフォルダに入れたデータで, 前後のコマを使う式を書け, 正しい
順のコマが組になることを確認するテスト
"""
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pytest

from composed import PART
from ml_quest import (
    answer, apply_recipe, attach_data, column_kinds, recipe_from
)
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.reread import reread_data, stale_reading
from test_compose_camera_rows import near_problem, write_runs
from test_compose_classes import class_text, started
from test_compose_motion import finished
from test_compose_rows import train
from test_compose_training import TRAINING

# 前のコマと次のコマの平均の明るさを使う式. 1 コマごとに明るさが 1 ずつ上がる
CLIPS = {
    "names": """次の写真: image の次の行, label ごと
直近: image の 1..0 行前, label ごと
次 = mean(reshape(次の写真, -1, 432), dim=1)
前 = mean(reshape(直近[:, :3], -1, 432), dim=1)
E: モデル 直近 -> 1""",
    "terms": "明るさ: mse(E(直近)[:, 0], 次)",
    "measures": "進み: max(abs(次 - 前 - 2 / 255))",
    "uses": "前の明るさ: 前"
}


# 次の時刻の立体の場を使う式. 1 つの時刻ごとに値が 1 ずつ上がる
FIELDS = {
    "names": """次の場: array の次の行, label ごと
F: モデル array -> array と同じ""",
    "terms": "次の時刻: mse(array + F(array), 次の場)",
    "measures": "進み: max(abs(次の場 - array - 1))",
    "uses": "今の平均: mean(reshape(array, -1, 128), dim=1)"
}


def write_clips(
    root: Path, clips: Iterable[str], frames: Iterable[str], first: int = 0
) -> Path:
    """
    動画ごとのフォルダに, 1 コマごとに明るくなる写真を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    clips: Iterable[str]
        動画の名前 (フォルダの名前)
    frames: Iterable[str]
        コマのファイルの名前 (時刻の順)
    first: int = 0
        始めの動画の, 始めのコマの明るさ (動画ごとに 20 ずつ明るくする)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    image = pytest.importorskip("PIL.Image")
    for clip, name in enumerate(clips):
        (root / name).mkdir(parents=True)
        for step, frame in enumerate(frames):
            level = first + clip * 20 + step
            image.new("RGB", (12, 12), (level, level, level)).save(
                root / name / frame
            )

    return root


@pytest.mark.parametrize(("frames", "told"), [
    ([f"{step}.png" for step in range(9, 12)],
     "動画0/11.png の次の行は 動画0/9.png です。名前の数字の大きさの順では"),
    ([f"{step:02}.png" for step in range(9, 12)], None),
    (["0.25.png", "0.5.png", "1.0.png"], None)
])
def test_number_order_is_told(
    frames: list, told: str, tmp_path: Path
) -> None:
    """
    フォルダのコマは名前の順に読むので, 数字の桁がそろっていなければ, 次の行が次の
    コマではないことを伝える. 桁のそろった名前と小数の名前では伝えない
    """
    folder = write_clips(tmp_path / "clips", ["動画0", "動画1"], frames)
    problem = near_problem(tmp_path, folder, **CLIPS)
    assert compose_faults(problem) == []
    notes = [text for _, text in compose_notes(problem)]
    assert len(notes) == (told is not None)
    assert told is None or told in notes[0]


def test_folders_are_offered_as_runs(tmp_path: Path) -> None:
    """
    回の分け方を書いていなければ, 動画ごとのフォルダでは, フォルダの名前で分ける書
    き方を伝える. フォルダの無いデータでは伝えない
    """
    names = "次の写真: image の次の行\nE: モデル 次の写真 -> 1"
    fields = {"names": names, "terms": "小さく: mean(E(次の写真)^2)",
              "measures": "", "uses": ""}
    folder = write_clips(tmp_path / "clips", ["動画0", "動画1"],
                         ["0.png", "1.png"])
    told = compose_faults(near_problem(tmp_path, folder, **fields))[0][1]
    assert "1 つのフォルダに 1 回の記録を入れたのなら" in told
    assert "「, label ごと」" in told

    flat = near_problem(tmp_path / "flat", write_runs(tmp_path), **fields)
    assert "label" not in compose_faults(flat)[0][1]


def test_many_clips_are_told_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    動画の数が, 番号を付ける種類の数の上限を超えても, フォルダの名前で回を分けら
    れる. 番号として使う式には, 上限を伝える
    """
    monkeypatch.setattr(column_kinds, "MAX_NAMES", 2)
    folder = write_clips(tmp_path / "clips", ["動画0", "動画1", "動画2"],
                         ["0.png", "1.png", "2.png"])
    problem = near_problem(tmp_path, folder, **CLIPS)
    assert "names" not in problem["data"]["shapes"]["label"]
    assert compose_faults(problem) == []

    numbered = near_problem(tmp_path / "numbered", folder, **{
        **CLIPS, "terms": "明るさ: mse(E(直近)[:, 0], 次) + mean(label)"
    })
    [(_, told)] = compose_faults(numbered)
    assert "label は、クラスの名前です。" in told


def test_long_names_split_runs(tmp_path: Path) -> None:
    """
    長くて番号の付かない回の名前を表に書いても, 写真を回ごとに分けられる
    """
    folder = write_runs(tmp_path)
    table = pd.read_csv(folder / "metadata.csv")
    table["回"] = table["回"].map(lambda run: f"{'続けて撮った' * 20}{run}")
    table.to_csv(folder / "metadata.csv", index=False)
    problem = near_problem(tmp_path, folder)
    assert problem["data"]["shapes"]["回"].get("text") is True
    assert compose_faults(problem) == []
    recipe = recipe_from(problem)["recipe"]
    assert recipe["split"]["column"] == "回"
    assert apply_recipe(problem, recipe)["conflicts"] == []

    bare = near_problem(tmp_path / "bare", folder, **{
        **CLIPS, "names": CLIPS["names"].replace(", label ごと", "")
    })
    assert "「, 回 ごと」を書いて" in compose_faults(bare)[0][1]


def test_train_reads_clips_in_order(tmp_path: Path) -> None:
    """
    学習に渡る前と次のコマは, 同じ動画の正しい順のもの. 学習の後に, 学習に無い名前
    の動画のフォルダを渡しても, 同じ組み方で計算できる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    frames = [f"{step:02}.png" for step in range(12)]
    folder = write_clips(tmp_path / "clips",
                         [f"動画{clip}" for clip in range(6)], frames)
    problem = near_problem(tmp_path, folder, **CLIPS)
    shown, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    assert "件のうち, 前後の行が同じ回に無い" in shown
    assert measures["進み"] == pytest.approx(0, abs=1e-6)

    fresh = write_clips(tmp_path / "fresh", ["甲", "乙"], frames[:4], 30)
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    result = inference.predict(bundle, str(fresh))
    held = result["status"] == "ok"
    assert held.tolist() == [False, True, True, True] * 2
    values = [float(np.mean(value)) * 255 for value in result["output"][held]]

    # 名前の順は 乙 (始めの明るさ 50), 甲 (30)
    assert values == pytest.approx([50, 51, 52, 30, 31, 32], abs=1e-3)


def write_fields(
    root: Path, runs: Iterable[str], count: int, first: int = 0, side: int = 4
) -> Path:
    """
    計算ごとのフォルダに, 時刻ごとに 1 ずつ上がる立体の場を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    runs: Iterable[str]
        計算の名前 (フォルダの名前)
    count: int
        1 回の計算の時刻の数
    first: int = 0
        始めの計算の, 始めの時刻の値 (計算ごとに 20 ずつ上げる)
    side: int = 4
        立体の一辺の点の数

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    for run, name in enumerate(runs):
        (root / name).mkdir(parents=True)
        for step in range(count):
            np.save(root / name / f"{step:02}.npy", np.full(
                (2, side, side, side), first + run * 20 + step, "float32"
            ))

    return root


def test_array_folders_are_runs(tmp_path: Path) -> None:
    """
    計算ごとのフォルダに分けた配列でも, フォルダの名前で次の時刻の行を選べ, 分割も
    計算ごとになる. 表に書いた列 label は, 今までどおり書いた値を使う
    """
    source = write_fields(tmp_path / "flow", ["計算0", "計算1", "計算2"], 3)
    before = attach_data(started(role="predict"), str(source))
    assert "label" not in before["data"]["shapes"]
    problem = answer(before, f"{PART}.role", "compose")
    assert stale_reading(problem) == [f"{PART}.role"]
    problem = reread_data(problem)
    assert stale_reading(problem) == []
    assert problem["data"]["shapes"]["label"]["names"] == [
        "計算0", "計算1", "計算2"
    ]
    assert class_text(problem).startswith("データの配列を入れたフォルダの名前")
    for name, text in FIELDS.items():
        problem = answer(problem, f"{PART}.compose.{name}", text)
    assert compose_faults(problem) == []
    recipe = recipe_from(problem)["recipe"]
    assert recipe["split"]["method"] == "group"
    assert recipe["split"]["column"] == "label"

    lines = ["file_name,label"] + [
        f"計算{run}/{step:02}.npy,{'甲乙'[run % 2]}"
        for run in range(3) for step in range(3)
    ]
    (source / "metadata.csv").write_text("\n".join(lines), "utf-8")
    problem = attach_data(started(), str(source))
    assert problem["data"]["shapes"]["label"]["names"] == ["乙", "甲"]
    assert "classes" not in problem["data"]["shapes"]["label"]
    assert stale_reading(problem) == []


def test_train_reads_fields_in_order(tmp_path: Path) -> None:
    """
    学習に渡る次の時刻の場は, 同じ計算の 1 つ先のもの. 学習の後に, 学習に無い名前の
    計算のフォルダを渡しても計算できる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    source = write_fields(tmp_path / "flow", [
        f"計算{run}" for run in range(6)
    ], 4)
    problem = near_problem(tmp_path, source, **FIELDS)
    shown, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    assert "件のうち, 前後の行が同じ回に無い" in shown
    assert measures["進み"] == pytest.approx(0, abs=1e-5)

    fresh = write_fields(tmp_path / "fresh", ["新しい計算"], 2, 50)
    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    result = inference.predict(bundle, str(fresh))
    assert result["output"].map(np.mean).tolist() == pytest.approx([50, 51])


def test_large_fields_fit_the_batch(tmp_path: Path) -> None:
    """
    1 回に渡す件数を 1 件の大きさから決める大きい場でも, 同じ計算の 1 つ先の場と組
    にして学習できる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    source = write_fields(tmp_path / "flow", [
        f"計算{run}" for run in range(6)
    ], 4, side=24)
    problem = near_problem(tmp_path, source, **{**FIELDS, "uses": ""})
    _, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    config = tmp_path / "project/configs/default/train.yaml"
    assert "batch_room:" in config.read_text("utf-8")
    assert measures["進み"] == pytest.approx(0, abs=1e-5)
