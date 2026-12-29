"""
カメラのあるロボットの実演の記録を入れると, 画像と状態と操作を式の名前で使え, 写
真を見て実演をまねる式の例が, 何も書かずに学習の終わりまで通ることを確認するテスト
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, check, get_value, make_project, questions,
    recipe_from
)
from ml_quest.compose import read_compose
from ml_quest.compose_guide import known_names
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import (
    MOTION_DRAFTS, Pictures, picture_draft
)
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.questions import (
    AHEAD, AHEAD_TITLE, FRAMES_TITLE, TOGETHER
)
from ml_quest.support import form_support
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_robot import attached
from test_compose_rows import train
from test_compose_training import TRAINING

# 状態と, 1 歩の操作の列
STATE = ["state_x", "state_y"]
FIRST = ["action_dx", "action_dy", "action_grip", "action_tilt"]


def pictured(
    root: Path, cameras: tuple = ("top",), tasks: int = 1, **form: list
) -> dict:
    """
    写真を見て実演をまねる課題に, カメラのある記録を入れる関数

    Parameters
    ----------
    root: Path
        記録を作る場所
    cameras: tuple = ("top",)
        カメラの名前
    tasks: int = 1
        作業の文の種類の数
    form: list
        替える部品の答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    problem = shaped(**{**FORMS["pictures"], **form})
    problem = answer(problem, f"{PART}.role", COMPOSE)
    problem = attached(problem, root, cameras, tasks)

    return problem


def test_record_columns_are_names(tmp_path: Path) -> None:
    """
    カメラの画像と, まとめた状態と操作と, 残りの列が式の名前になる. 作業の名前は
    種類ごとの番号になる. 画像のファイルの大きさの列は使えない
    """
    problem = pictured(tmp_path, ("top", "wrist"), 2)
    shapes = problem["data"]["shapes"]
    assert {name: trait.get("shape") for name, trait in shapes.items()} == {
        "image": [3, 8, 12], "camera_wrist": [3, 8, 12], "state": [2],
        "action": [4], "episode": [1], "frame": [1], "timestamp": [1],
        "task": [1]
    }
    assert shapes["state"]["columns"] == STATE
    assert {item["name"]: item["text"] for item in known_names(problem)
            if item["name"] in shapes} == {
        "image": "記録のカメラ「camera_top」の画像",
        "camera_wrist": "記録のカメラ「camera_wrist」の画像",
        "state": "記録の状態 (state_x、state_y の順)",
        "action": "その時刻の操作 (dx、dy、grip、tilt の順)",
        **{name: f"記録の列「{name}」"
           for name in ("episode", "frame", "timestamp")},
        "task": "記録の列「task」。種類ごとの番号で、0: move the box、1: open"
                " the lid"
    }

    # 1 本の実演は, 学習用と検証用に分かれない
    assert get_value(problem, TOGETHER) == "episode"
    other = tmp_path / "table.csv"
    pd.DataFrame({"位置": range(20), "力": range(20)}).to_csv(other)
    left = attach_data(problem, str(other), copy_to=str(tmp_path / "copies"))
    assert get_value(left, TOGETHER) is None


def test_cameras_are_resized_apart(tmp_path: Path) -> None:
    """
    カメラごとの大きさの手順と, 式で使う列だけがレシピに入る. 式の画像は 0 から 1
    の値なので, 画素の正規化は入れない. 公開のモデルに渡すカメラだけは, そのモデ
    ルの大きさにする
    """
    problem = pictured(tmp_path, ("top", "wrist"))
    start = recipe_from(problem)
    recipe = start["recipe"]
    size = {"op": "resize", "width": 12, "height": 8}
    assert recipe["item_steps"] == [size, {"op": "rgb"}]
    assert recipe["materials"] == [
        {"name": "camera_wrist", "kind": "image", "column": "camera_wrist",
         "item_steps": [size, {"op": "rgb"}]},
        {"name": "columns", "kind": "table", "columns": [*STATE, *FIRST]}
    ]
    assert recipe["split"]["method"] == "group"
    assert recipe["split"]["column"] == "episode" and recipe["steps"] == []
    assert "camera_top は 12 x 8、camera_wrist は 12 x 8" in (
        "".join(start["notes"])
    )
    for key, text in {
        "names": "E: 既製のモデル facebook/dinov2-small\nP: モデル 384 -> 4",
        "terms": "まね: mse(P(E(camera_wrist)), action)",
        "measures": None, "uses": None
    }.items():
        problem = answer(problem, f"{PART}.compose.{key}", text)
    recipe = recipe_from(problem)["recipe"]
    wide = {"op": "resize", "width": 224, "height": 224}
    assert recipe["item_steps"] == [size, {"op": "rgb"}]
    assert recipe["materials"][0]["item_steps"] == [wide, {"op": "rgb"}]


@pytest.mark.parametrize(("kind", "material"), [
    ("pictures", "image"), ("imitation", "trajectory")
])
def test_camera_record_fits_draft(
    kind: str, material: str, tmp_path: Path
) -> None:
    """
    カメラのある記録を入れると, 材料に画像を選んでいなくても, 例が記録の名前と値
    の大きさに替わり, 直す所が無い. まとめる歩数を答えて読み直すと, 例も同じ歩数
    になる. 別の表に替えると, 初めの例に戻る
    """
    problem = pictured(tmp_path, materials=[material])
    names = written_of(problem)["names"].splitlines()
    assert names[-3:] == [
        "今 = (state - 状態の中心) / 状態の幅",
        "先の操作 = (action - 操作の中心) / 操作の幅",
        "P: モデル image, 今 -> 4"
    ]
    assert compose_faults(problem) == compose_notes(problem) == []
    asked = next(item for item in questions(problem) if item["id"] == AHEAD)
    told = form_support(problem)["next"]
    assert asked["applies"] and f"「{AHEAD_TITLE}」" in "".join(told)
    assert "入れた記録のカメラと状態と操作に合わせて" in told[0]

    problem = answer(problem, AHEAD, 3)
    longer = attach_data(problem, str(tmp_path / "robot"),
                         copy_to=str(tmp_path / "copies"))
    written = written_of(longer)
    assert "P: モデル image, 今 -> 3 x 4" in written["names"]
    assert "動かす操作 (action[:, :4] と並べる)" in written["uses"]
    assert compose_faults(longer) == compose_notes(longer) == []
    assert f"「{AHEAD_TITLE}」" not in "".join(form_support(longer)["next"])
    assert next(item["text"] for item in known_names(longer)
                if item["name"] == "action") == (
        "その時刻から 3 歩分の操作。1 歩分は 4 個 (dx、dy、grip、tilt の順) で、"
        "1 歩目の全て、2 歩目の全て、の順に並ぶ"
    )
    table = tmp_path / "table.csv"
    pd.DataFrame({"位置": range(20), "力": range(20)}).to_csv(table)
    other = attach_data(longer, str(table), copy_to=str(tmp_path / "copies"))
    assert written_of(other) == MOTION_DRAFTS[kind]


@pytest.mark.parametrize(("size", "count", "steps"), [
    (0, 2, 1), (1, 1, 1), (2, 1, 4), (14, 14, 100)
])
def test_picture_drafts_are_read(size: int, count: int, steps: int) -> None:
    """
    状態の無い記録でも, 関節とまとめる歩数がいくつでも, カメラが 2 台でも, 例に直
    す所と, 確認を求める所は無い
    """
    draft = picture_draft(Pictures(
        ("image", "手先"), "state" if size else None, "action", steps,
        {"action": [(-0.25, 120.0)] * count,
         **({"state": [(3.0, 0.5)] * size} if size else {})}
    ))
    reading = read_compose(
        **{name: draft[name] for name in FIELDS},
        data={"image": [3, 32, 32], "手先": [3, 24, 32],
              **({"state": [size]} if size else {}),
              "action": [count * steps]}
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []


def test_unmeasured_moments_are_dropped(tmp_path: Path) -> None:
    """
    状態か操作の測れなかった時刻は, その行だけを書き出すときに除く
    """
    eda = pytest.importorskip("ml_eda")
    root = test_demonstrations.write_records(tmp_path / "robot", ("top",), 1)
    file = next((root / "data").rglob("*.parquet"))
    table = pd.read_parquet(file)
    table.at[3, "observation.state"] = [np.nan, 3.0]
    table.at[7, "action"] = [np.nan, 0.0, 0.0, 0.3]
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS["pictures"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    start = recipe_from(problem)
    assert start["recipe"]["steps"] == [
        {"op": "drop_missing", "columns": [STATE[0], FIRST[0]]}
    ]
    assert "測れなかった値がある時刻は" in "".join(start["notes"])
    data = eda.load_data(start["load"]["path"], **start["load"]["options"])
    eda.export_dataset(data, start["recipe"], tmp_path / "dataset")
    frames = eda.load_dataset(tmp_path / "dataset").frames
    assert sum(map(len, frames.values())) == len(table) - 2


@pytest.mark.parametrize(("cameras", "steps"), [
    (("top",), None), (("top", "wrist"), 3)
])
def test_camera_draft_is_trained(
    cameras: tuple, steps: Optional[int], tmp_path: Path
) -> None:
    """
    カメラのある記録を入れるだけで, 欄に何も書かずに学習の終わりまで通る. カメラ
    が 2 台でも, 何歩分かの操作をまとめて出しても同じ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = pictured(tmp_path, cameras)
    if steps:
        problem = attach_data(
            answer(problem, AHEAD, steps), str(tmp_path / "robot"),
            copy_to=str(tmp_path / "copies")
        )
    _, measures = train(finished(problem), tmp_path, "trainer.epochs=2")
    assert {"実演の操作との差", "いつも平均の操作を答えたときの差",
            "どの件にも平均の写真を渡したときの差"} <= set(measures)
    assert all(map(np.isfinite, measures.values()))


def test_task_names_choose_the_motion(tmp_path: Path) -> None:
    """
    作業の名前を番号にして, 同じ写真と状態からでも作業ごとに違う操作を学べる. 番
    号と作業の組は, 書き出すデータでも画面に出した通りになる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    root = test_demonstrations.write_records(tmp_path / "robot", ("top",))
    file = next((root / "data").rglob("*.parquet"))
    table = pd.read_parquet(file)

    # 作業だけで決まる操作. 2 つの作業で向きが逆
    table["observation.state"] = [[float(index % 3), 0.0]
                                  for index in range(len(table))]
    table["action"] = [[4.0 * index - 2, 0.0, 0.0, 0.3]
                       for index in table["task_index"]]
    table.to_parquet(file, index=False)
    problem = answer(shaped(**FORMS["pictures"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(root), copy_to=str(tmp_path / "copies"))
    for key, text in {
        "names": "作業の特徴: 求める 2 x 8\n作業 = 作業の特徴[task]\n"
                 "P: モデル image, state, 作業 -> 4",
        "terms": "実演のまね: mse(P(image, state, 作業), action)",
        "measures": "差 (小さいほど良い): mse(P(image, state, 作業), action)",
        "uses": "動かす操作 (action と並べる): P(image, state, 作業)"
    }.items():
        problem = answer(problem, f"{PART}.compose.{key}", text)
    assert compose_faults(problem) == compose_notes(problem) == []
    recipe = recipe_from(problem)["recipe"]
    assert recipe["steps"] == [{
        "op": "label_encode", "columns": ["task"],
        "categories": ["move the box", "open the lid"]
    }]
    _, measures = train(
        finished(problem), tmp_path, "trainer.epochs=60",
        "optimizer.params.lr=0.003"
    )
    assert measures["差"] < 0.1 * measures["差_baseline"]


@pytest.mark.parametrize("materials", [
    ["image", "trajectory"], ["trajectory"], ["image"]
])
@pytest.mark.parametrize("cameras", [
    (), ("top",), ("top", "wrist"), ("depth",), ("top", "depth")
])
def test_any_cameras_fit_any_materials(
    cameras: tuple, materials: list[str], tmp_path: Path
) -> None:
    """
    カメラの無い記録や, 深度のカメラだけの記録を入れても, 画像を選ぶかによらず,
    次にすることが出て止まらない. 使える写真が無ければ, 画像を外すよう伝え, その
    とおりに答えると学習のコードを書き出せる. 確認を求めるのは, 写真を使わない例
    で繰り返す, 最後の操作だけ
    """
    pytest.importorskip("ml_eda")
    records = test_demonstrations.write_records(tmp_path / "robot", cameras, 1)
    about = records / "meta" / "info.json"
    info = json.loads(about.read_text(encoding="utf-8"))
    for name in {"depth"} & {*cameras}:
        info["features"][f"observation.images.{name}"]["info"] = {
            "is_depth_map": True
        }
    about.write_text(json.dumps(info), encoding="utf-8")
    problem = answer(shaped(clues=["human"], materials=materials),
                     f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(records),
                          copy_to=str(tmp_path / "copies"))
    told = "".join(form_support(problem)["next"])

    # カメラのある記録では, 軌跡だけを選んでも, 写真を見る例が入る
    seen = "top" in cameras
    lost = "image" in materials and not seen
    assert (FRAMES_TITLE in told) == seen
    assert ("モデルに渡せる写真がありません" in told) == lost
    if lost:
        assert "深度をまだ使えない" in told
        assert "「軌跡」だけにしてください" in told
        problem = answer(problem, f"{PART}.materials", ["trajectory"])
        told = "".join(form_support(problem)["next"])
        assert "写真がありません" not in told
        assert "state_x" in written_of(problem)["names"]
    problem = finished(problem)
    asked = [item["message"] for item in check(problem)]
    assert len(asked) == (not seen)
    assert all("0 に近くありません" in message for message in asked)
    make_project(problem, tmp_path / "project")
    assert (tmp_path / "project" / "train.py").exists()
