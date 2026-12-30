"""
深度のカメラのあるロボットの実演の記録を入れると, 深度を測った距離のまま使う式の例と,
使い方に合った前処理の下書きが入り, 学習の終わりまで通ることを確認するテスト
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_demonstrations
from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, inspect_data, recipe_from, reread_data
)
from ml_quest.compose_guide import known_names
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.questions import FRAMES, GOAL
from ml_quest.support import form_support
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_rows import train
from test_compose_training import TRAINING

# 深度の画像の, 測れなかった画素の割合と, 測れた距離の範囲 (ミリメートル)
LOST, NEAREST, FARTHEST = 0.2, 700, 1500

# 測った距離のまま使う手順と, モデルの入力だけに使うときに足す設定
METERS = {"op": "raw_values", "scale": 0.001, "missing": 65535}
SIZE = {"op": "resize", "width": 12, "height": 8}
FILLED = [{**METERS, "fill": "near"}, {**SIZE, "method": "mean"}]


def depth_problem(
    root: Path, cameras: tuple = ("top", "depth"), kind: str = "pictures"
) -> dict:
    """
    深度のカメラのある記録を, 動き方を学ぶ課題に入れる関数

    Parameters
    ----------
    root: Path
        記録を作る場所
    cameras: tuple = ("top", "depth")
        カメラの名前. depth は, 測れなかった画素を 0 と書いた 16 ビットの画像にする
    kind: str = "pictures"
        課題の種類 (FORMS の名前)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    records = test_demonstrations.write_records(root / "robot", cameras, 1)
    image = pytest.importorskip("PIL.Image")
    rng, name = np.random.default_rng(0), "observation.images.depth"
    file = next((records / "data").rglob("*.parquet"))
    table, cells = pd.read_parquet(file), []
    for _ in range(len(table)):
        depth = rng.integers(NEAREST, FARTHEST, (8, 12)).astype(np.uint16)
        depth[rng.random(depth.shape) < LOST] = 0
        stream = io.BytesIO()
        image.fromarray(depth).save(stream, "PNG")
        cells.append({"bytes": stream.getvalue(), "path": None})
    table[name] = cells
    table.to_parquet(file, index=False)
    about = records / "meta" / "info.json"
    info = json.loads(about.read_text(encoding="utf-8"))
    info["features"][name] |= {"shape": [8, 12, 1],
                               "info": {"is_depth_map": True}}
    about.write_text(json.dumps(info), encoding="utf-8")
    problem = answer(shaped(**FORMS[kind]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(records),
                          copy_to=str(root / "copies"))

    return problem


def camera_steps(problem: dict) -> dict[str, list[dict]]:
    """
    レシピの下書きの, 画像の材料ごとの手順を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    steps: dict[str, list[dict]]
        材料の名前から手順 (先頭のカメラは image)
    """
    recipe = recipe_from(problem)["recipe"]
    steps = {"image": recipe["item_steps"], **{
        item["name"]: item["item_steps"]
        for item in recipe.get("materials", []) if item["kind"] == "image"
    }}

    return steps


@pytest.mark.parametrize(("cameras", "name"), [
    (("depth",), "image"), (("top", "depth"), "camera_depth")
])
def test_depth_camera_is_given_as_nearness(
    cameras: tuple, name: str, tmp_path: Path
) -> None:
    """
    深度は 1 色の距離で, 近い所ほど大きい値に直してモデルに渡す. 測れなかった所を埋
    めて平均で縮める手順が入り, そうしたことと単位を画面で伝える. カラーのカメラの扱
    いは変わらない. 続けて撮った写真と目標の写真にしても同じ
    """
    problem = depth_problem(tmp_path, cameras)
    assert problem["data"]["shapes"][name]["shape"] == [1, 8, 12]
    near = f"{name}の近さ = where({name} > 0, 1 / max({name}, 0.1), 0)"
    color = "image, " * (len(cameras) - 1)
    names = written_of(problem)["names"].splitlines()
    assert near in names
    assert f"P: モデル {color}{name}の近さ, 今 -> 4" in names
    assert compose_faults(problem) == compose_notes(problem) == []
    steps = camera_steps(problem)
    assert steps.pop(name) == FILLED
    assert steps == ({} if name == "image" else
                     {"image": [SIZE, {"op": "rgb"}]})

    # 画面の文
    told = form_support(problem)["next"][1]
    assert "カメラ camera_depth の値は、測った距離 (メートル)" in told
    assert "周りの測れた値で埋め" in told and f"{name}の近さ を渡します" in told
    assert told in "".join(recipe_from(problem)["notes"])
    assert next(item["text"] for item in known_names(problem)
                if item["name"] == name) == (
        "記録のカメラ「camera_depth」の深度 (測った距離。単位はメートル)"
    )
    [unit] = [item for item in inspect_data(problem)["findings"]
              if "深度のカメラです" in item["message"]]
    assert unit["level"] == "warning"
    assert "単位は記録に書いていない" in unit["message"]

    # 続けて撮った写真と, 目標の写真
    problem = reread_data(answer(problem, GOAL, "camera_depth"))
    problem = answer(problem, FRAMES, 3)
    names = written_of(problem)["names"]
    seen = "直近のimage, " * (len(cameras) - 1)
    assert f"P: モデル {seen}直近の{name}の近さ, camera_goalの近さ, 今" in names
    assert compose_faults(problem) == compose_notes(problem) == []
    steps = camera_steps(problem)
    assert steps[name] == steps["camera_goal"] == FILLED


@pytest.mark.parametrize(("names", "terms", "uses", "filled"), [
    # 深度を当てる
    ("D: モデル image -> 1 x 8 x 12",
     "差: sum((camera_depth > 0) * abs(D(image) - camera_depth))",
     "深度: D(image)", False),
    # 次の時刻の深度を当てる
    ("次の深度: camera_depth の次の行, episode ごと\n"
     "D: モデル camera_depth, action -> 1 x 8 x 12",
     "差: mse(D(camera_depth, action), 次の深度)",
     "次: D(camera_depth, action)", False),
    # 画素ごとの向きを掛けて, 3D の点にする
    ("横 = reshape(linspace(-1, 1, 12), 1, 1, 1, 12)\n"
     "縦 = reshape(linspace(-1, 1, 8), 1, 1, 8, 1)\n点 = cat(横 * camera_depth, "
     "縦 * camera_depth, camera_depth, dim=1)\nP: モデル 点, state -> 4",
     "まね: mse(P(点, state), action)", "操作: P(点, state)", False),
    # 1 つの数でそろえて, 写真に重ねる
    ("中心: 1.2\n幅: 0.5\n深さ = (camera_depth - 中心) / 幅\n"
     "合わせ = cat(image, 深さ, dim=1)\nP: モデル 合わせ, state -> 4",
     "まね: mse(P(合わせ, state), action)", "操作: P(合わせ, state)", True)
])
def test_depth_is_filled_only_for_models(
    names: str, terms: str, uses: str, filled: bool, tmp_path: Path
) -> None:
    """
    深度を正解か 3D の点に使う式では, 測れなかった所を埋めず, 平均もせず, 0 の所を除
    くように伝える. モデルに渡すだけなら, 書き替えた式でも埋める
    """
    problem = depth_problem(tmp_path)
    for key, text in {"names": names, "terms": terms, "measures": None,
                      "uses": uses}.items():
        problem = answer(problem, f"{PART}.compose.{key}", text)
    assert compose_faults(problem) == []
    assert camera_steps(problem)["camera_depth"] == (
        FILLED if filled else [METERS, SIZE]
    )
    told = "".join(form_support(problem)["next"])
    assert ("周りの測れた値で埋め" in told) == filled
    assert ("0 の所を除いてください" in told) != filled


@pytest.mark.parametrize(("lines", "given", "marks"), [
    ("見る = cat(camera_depth, camera_depth > 0, dim=1)", "見る",
     "camera_depth > 0"),
    ("印 = where(camera_depth == 0, 1, 0)", "camera_depth, 印",
     "camera_depth == 0"),
    # 測れなかった所を 0 にした値と, 前の行の深度を比べる
    ("近さ = where(camera_depth > 0, 1 / camera_depth, 0)\n印 = 近さ > 0",
     "近さ, 印", "近さ > 0"),
    ("前: camera_depth の 1 行前, episode ごと\n印 = 前 > 0",
     "camera_depth, 印", "前 > 0"),
    # 測れなかった所を 0 にするだけの式と, 距離で分ける式
    ("印 = camera_depth > 0\n近さ = where(印, 1 / camera_depth, 0)", "近さ", ""),
    ("近さ = (camera_depth > 0) * (2 - camera_depth)", "近さ", ""),
    ("手前 = camera_depth < 1.2", "camera_depth, 手前", ""),
    ("深さ = camera_depth - 1.2\n奥 = 深さ > 0", "深さ, 奥", "")
])
def test_filled_depth_tells_that_marks_are_same(
    lines: str, given: str, marks: str, tmp_path: Path
) -> None:
    """
    測れた所の印をモデルに渡す式では, 埋めた後はどの画素でも同じ値になることと, 見分
    けられるようにする手順を伝える. 印が値に残らない式では伝えない
    """
    problem = depth_problem(tmp_path)
    for key, text in {
        "names": f"{lines}\nP: モデル {given}, state -> 4",
        "terms": f"まね: mse(P({given}, state), action)",
        "measures": None, "uses": None
    }.items():
        problem = answer(problem, f"{PART}.compose.{key}", text)
    assert compose_faults(problem) == []
    assert camera_steps(problem)["camera_depth"] == FILLED
    told = "".join(form_support(problem)["next"])
    assert ("モデルは測れなかった所を見分けられません" in told) == bool(marks)
    assert f"式の {marks} はどの画素でも同じ値" in told or not marks


@pytest.mark.parametrize("name", ["image", "camera_depth"])
def test_marks_are_told_only_for_known_depth(
    name: str, tmp_path: Path
) -> None:
    """
    カラーのカメラと, 深度のカメラかを書いていない前の記録では, 0 と比べた値を渡す
    式を書いても, 深度の話をせずに進む
    """
    problem = depth_problem(tmp_path)
    for trait in problem["data"]["shapes"].values():
        trait.pop("depth", None)
    for key, text in {
        "names": f"見る = cat({name}, {name} > 0, dim=1)\n"
                 "P: モデル 見る, state -> 4",
        "terms": "まね: mse(P(見る, state), action)",
        "measures": None, "uses": None
    }.items():
        problem = answer(problem, f"{PART}.compose.{key}", text)
    assert compose_faults(problem) == compose_notes(problem) == []
    told = "".join([*form_support(problem)["next"],
                    *recipe_from(problem)["notes"]])
    assert "深度のカメラ" not in told and "どの画素でも" not in told


@pytest.mark.parametrize("kind", ["pictures", "world"])
def test_depth_draft_is_trained(kind: str, tmp_path: Path) -> None:
    """
    カラーと深度のカメラのある記録を入れるだけで, 欄に何も書かずに学習の終わりまで通
    る. 書き出した深度はメートルで, 測れなかった所が残らない
    """
    for module in TRAINING:
        pytest.importorskip(module)
    eda = pytest.importorskip("ml_eda")
    problem = depth_problem(tmp_path, kind=kind)
    assert compose_faults(problem) == compose_notes(problem) == []
    _, measures = train(finished(problem), tmp_path, "trainer.epochs=2")
    assert all(map(np.isfinite, measures.values()))
    dataset = eda.load_dataset(tmp_path / "project" / "outputs" / "dataset")
    depth = np.stack([*dataset.materials("train")["camera_depth"]])
    assert depth.shape[1:] == (1, 8, 12)
    assert NEAREST / 1000 <= depth.min() and depth.max() <= FARTHEST / 1000
