"""
写真のある実演の記録で, 次の時刻の写真や値を使う式を書け, 正しい行の値が学習に渡る
ことを確認するテスト
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from composed import PART
from ml_quest import (
    COMPOSE, answer, apply_recipe, attach_data, recipe_from
)
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import Pictures, picture_world
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.content_shapes import mark_jumps
from ml_quest.support import form_support
from test_compose_camera import FIRST, STATE
from test_compose_motion import FORMS, finished, shaped, written_of
from test_compose_robot import attached
from test_compose_rows import train
from test_compose_training import TRAINING

# 続けて撮った回の数と, 1 回の枚数
RUNS, LENGTH = 6, 6

# 次の写真, 直近の 3 枚, 次の明るさ, 前の 2 行の明るさを使う式. 写真の画素の値は, 表の
# 明るさと同じなので, どの行の写真かを画素で確かめられる
NEAR = {
    "names": """次の写真: image の次の行, 回 ごと
直近: image の 2..0 行前, 回 ごと
次の値: 明るさ の次の行, 回 ごと
前の値: 明るさ の 2..1 行前, 回 ごと
並び = cat(前の値, 明るさ, dim=1)
E: モデル 次の写真 -> 1""",
    "terms": "明るさ: mse(E(次の写真), 次の値)",
    "measures": """次のずれ: max(abs(次の写真 - reshape(次の値, -1, 1, 1, 1)))
直近のずれ: max(abs(reshape(直近, -1, 3, 3, 144) - reshape(並び, -1, 3, 1, 1)))
進み: max(abs(次の値 - 明るさ - 3 / 255))""",
    "uses": "次の明るさ: E(次の写真)"
}


def write_runs(
    root: Path, padded: bool = True, tested: bool = False
) -> Path:
    """
    続けて撮った写真と, 回の番号と時刻と明るさの表を, フォルダに置く関数

    Parameters
    ----------
    root: Path
        フォルダを作る場所
    padded: bool = True
        名前の数字の桁をそろえるか (そろえないと, 名前の順が時刻の順にならない)
    tested: bool = False
        最後の回をテスト用と書いた, 検証用の無い分け方の列も入れるか

    Returns
    ----------
    folder: Path
        写真のフォルダ
    """
    image = pytest.importorskip("PIL.Image")
    folder, rows = root / "shots", []
    folder.mkdir()
    for run in range(RUNS):
        for step in range(LENGTH):
            place, level = step * 9, run * 20 + step * 3
            name = f"{run}_{place:02}.png" if padded else f"{run}_{place}.png"
            image.new("RGB", (12, 12), (level, level, level)).save(
                folder / name
            )
            rows.append((name, run, place, level / 255,
                         "test" if run == RUNS - 1 else "train"))
    table = pd.DataFrame(rows, columns=[
        "file_name", "回", "時刻", "明るさ", "split"
    ])
    table.drop(columns=[] if tested else ["split"]).to_csv(
        folder / "metadata.csv", index=False
    )

    return folder


def near_problem(root: Path, folder: Path, **fields: str) -> dict:
    """
    写真のフォルダを入れ, 前後の行の値を使う式を書いた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データの写しを置く場所
    folder: Path
        写真のフォルダ
    fields: str
        替える欄の答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    problem = answer(shaped(**FORMS["pictures"]), f"{PART}.role", COMPOSE)
    problem = attach_data(problem, str(folder), copy_to=str(root / "copies"))
    for name, text in {**NEAR, **fields}.items():
        problem = answer(problem, f"{PART}.compose.{name}", text)

    return problem


def test_world_draft_fits_cameras(tmp_path: Path) -> None:
    """
    カメラのある記録を入れると, 動きのモデルの例が, 記録の名前と値の大きさに替わ
    り, 直す所が無い. 写真は 1 回だけ書き出し, 隣の行がどの写真のものかだけを並べ,
    使わない行の数を伝える
    """
    pytest.importorskip("ml_eda")
    problem = answer(shaped(**FORMS["world"]), f"{PART}.role", COMPOSE)
    problem = attached(problem, tmp_path, ("top", "wrist"))
    names = written_of(problem)["names"].splitlines()
    assert "次のimage: image の次の行, episode ごと" in names
    assert "次のcamera_wrist: camera_wrist の次の行, episode ごと" in names
    assert "次の状態: state の次の行, episode ごと" in names
    assert compose_faults(problem) == compose_notes(problem) == []
    told = form_support(problem)["next"]
    assert "入れた記録のカメラと操作と状態に合わせて" in told[0]
    assert "「動かないとしたときの次の状態のずれ」と比べて" in told[1]
    assert "「写真ごとの特徴の散らばり」が 0 に近いときは" in told[2]
    assert "「G: モデル image, 次のimage -> 4」" in told[4]
    assert "前と後の 2 枚の写真が要ります" in told[4]
    assert "10 行先" not in "".join(told)

    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["steps"] == [
        {"op": "neighbor_rows", "columns": ["camera_top"], "offsets": [1],
         "by": ["episode"]}
    ]
    assert recipe["split"]["method"] == "group"
    assert recipe["split"]["column"] == "episode"
    assert [item["name"] for item in recipe["materials"]] == [
        "camera_wrist", "columns"
    ]
    assert recipe["materials"][1]["columns"] == [*STATE, *FIRST]
    assert any("(1 回の記録につき 1 件。" in note for note in start["notes"])

    # 並べる手順を消したレシピは, 直す所として伝える
    changed = apply_recipe(problem, {**recipe, "steps": []})
    assert any("を作る手順が、レシピにありません" in item["message"]
               for item in changed["conflicts"])


@pytest.mark.parametrize(("size", "count", "steps"), [
    (0, 2, 1), (1, 1, 1), (2, 1, 4), (14, 14, 100)
])
def test_world_drafts_are_read(size: int, count: int, steps: int) -> None:
    """
    状態の無い記録でも, 関節とまとめる歩数がいくつでも, カメラが 2 台でも, 動きの
    モデルの例に直す所と, 確認を求める所は無い
    """
    pictures = Pictures(
        ("image", "手先"), "state" if size else None, "action", steps,
        {"action": [(-0.25, 120.0)] * count,
         **({"state": [(3.0, 0.5)] * size} if size else {})}, "回"
    )
    draft = picture_world(pictures)
    data = {"image": [3, 32, 32], "手先": [3, 24, 32], "回": [1],
            **({"state": [size]} if size else {}), "action": [count * steps]}
    reading = read_compose(
        **{name: draft[name] for name in FIELDS}, data=data,
        traits={name: {"shape": shape} for name, shape in data.items()}
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []


@pytest.mark.parametrize(("padded", "listed", "rest", "noted"), [
    (True, False, "回 ごと", False), (True, True, "回 ごと", False),
    (False, False, "回 ごと", True), (False, True, "回 ごと", True),
    (False, False, "回 ごと, 時刻 で区切る", False)
])
def test_file_order_is_told(
    padded: bool, listed: bool, rest: str, noted: bool, tmp_path: Path
) -> None:
    """
    フォルダの写真は名前の順に読むので, 数字の大きさの順と違えば, 次の行が次の時刻
    ではないことを伝える. 表も名前の順に書いてあっても気付ける. 時刻でも区切れば,
    続いていない行は組にならない
    """
    folder = write_runs(tmp_path, padded)
    if listed:
        table = pd.read_csv(folder / "metadata.csv")
        table.sort_values("file_name").to_csv(folder / "metadata.csv",
                                              index=False)
    names = NEAR["names"].replace("回 ごと", rest)
    problem = near_problem(tmp_path, folder, names=names)
    assert compose_faults(problem) == []
    notes = compose_notes(problem)
    assert [("0_45.png の次の行は 0_9.png です。名前の数字の大きさの順では" in (
        text
    ) and "「, 時刻 で区切る」" in text) for _, text in notes] == [True] * noted
    recipe = recipe_from(problem)["recipe"]

    # 区切った所の前後の写真も, 学習用と検証用に分けない
    assert recipe["split"]["column"] == "回"
    assert [step["op"] for step in recipe["steps"]] == [
        *(["cast"] if "時刻" in rest else []), "neighbor_rows", "cast"
    ]


@pytest.mark.parametrize(("files", "listed", "pair", "way"), [
    ("1_7 1_8 1_10 2_07 2_10", "", "", ""),
    ("1_10 1_7 1_8 2_07 2_10", "", "1_10 1_7", "number"),
    ("1_10a 1_10b 1_7a 1_7b", "", "1_10b 1_7a", "number"),
    ("1_0.25 1_0.5 1_1.0", "", "", ""),
    ("1_1700000000000000002 1_1700000000000000001", "",
     "1_1700000000000000002 1_1700000000000000001", "number"),
    ("1a 1b 1c", "1b 1a 1c", "1a 1b", "table"),
    ("1_b2 1_a10 1_c1", "", "", "")
])
def test_file_order_is_found(
    files: str, listed: str, pair: str, way: str
) -> None:
    """
    数字のほかの部分が同じ名前だけを, 数字の大きさで比べる. 桁のそろった名前と小数
    には何も言わず, 数字で順の決まらない名前は, 表の順と比べる
    """
    traits = {"回": {"column": "回", "beside": True}}
    frame = pd.DataFrame({"path": files.split()})
    frame["回"] = frame["path"].str[0]
    mark_jumps(traits, frame,
               pd.DataFrame({"file_name": (listed or files).split()}))
    found = traits["回"].get("jumps", {"files": [], "by": ""})
    assert found == {"files": pair.split(), "by": way}


@pytest.mark.parametrize(("names", "told"), [
    ("次の写真: image の次の行", "行の後に「, 回 ごと」を書いてください"),
    ("次の写真: image の次の行, 全体で 1 回", "回の番号が要ります"),
    ("次の写真: 無い写真 の次の行, 回 ごと", "無い写真 という列が"),
    ("", "「次のimage: image の次の行, 回 ごと」のように")
])
def test_runs_are_required(names: str, told: str, tmp_path: Path) -> None:
    """
    写真の記録では回の分け方が要る. 無ければ, 隣どうしの似た写真が学習用と検証用の
    両方に入る. 名前を付ける行が無ければ, 書き方を伝える
    """
    problem = near_problem(
        tmp_path, write_runs(tmp_path),
        names=f"{names}\nE: モデル 次の写真 -> 1",
        terms="小さく: mean(E(次の写真)^2)", measures="値: mean(E(次の写真))"
    )
    assert told in compose_faults(problem)[0][1]


@pytest.mark.parametrize(("tested", "clock"), [
    (False, False), (True, False), (False, True)
])
def test_near_pictures_are_right(
    tested: bool, clock: bool, tmp_path: Path
) -> None:
    """
    学習に渡る次の写真と直近の写真は, 同じ回の正しい行のもので, 行がそろわない件は
    数を出して除く. 検証用の無い分け方が書いてあれば, 回ごとに検証用を分ける
    """
    for module in TRAINING:
        pytest.importorskip(module)
    names = NEAR["names"].replace(
        "回 ごと", "回 ごと, 時刻 で区切る" if clock else "回 ごと"
    )
    problem = near_problem(tmp_path, write_runs(tmp_path, not clock, tested),
                           names=names)
    shown, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    assert "件のうち, 前後の行が同じ回に無い" in shown
    assert ("回を検証用に使います" in shown) == tested
    for name in ("次のずれ", "直近のずれ", "進み"):
        assert measures[name] == pytest.approx(0, abs=1e-6)


def test_near_items_in_a_file_are_right(tmp_path: Path) -> None:
    """
    1 つの .npz に続けて入れた件でも, 同じ回の次の件の配列と値を引ける. 回の番号が
    無ければ, 足し方を伝える
    """
    count, source = 60, tmp_path / "all.npz"
    fields = np.zeros((count, 1, 4, 4), dtype="float32")
    fields[:, 0, 0, 0] = np.arange(count)
    texts = {
        "names": "次: array の次の行, 回 ごと\n次の値: 値 の次の行, 回 ごと\n"
                 "F: モデル array -> 1",
        "terms": "予測: mse(F(array), 次の値)",
        "measures": "次のずれ: mean(abs(次 - array)[:, 0, 0, 0] - 1)\n値のずれ: "
                    "mean(abs(次の値 - 値 - 10))", "uses": ""
    }
    np.savez(source, x=fields, 値=10.0 * np.arange(count))
    told = compose_faults(near_problem(tmp_path, source, **{
        **texts, "names": "次: array の次の行\nF: モデル 次 -> 1",
        "terms": "予測: mean(F(次)^2)", "measures": ""
    }))
    assert "1 つの .npz なら件の順に並べた配列" in told[0][1]

    np.savez(source, x=fields, 値=10.0 * np.arange(count),
             回=np.arange(count) // 6)
    for module in TRAINING:
        pytest.importorskip(module)
    problem = near_problem(tmp_path, source, **texts)
    shown, measures = train(finished(problem), tmp_path, "trainer.epochs=1")
    assert "件のうち, 前後の行が同じ回に無い" in shown
    for name in ("次のずれ", "値のずれ"):
        assert measures[name] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("cameras", [("top",), ("top", "wrist")])
def test_world_draft_is_trained(cameras: tuple, tmp_path: Path) -> None:
    """
    カメラのある記録を入れるだけで, 動きのモデルを, 欄に何も書かずに学習の終わりま
    で通せる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = answer(shaped(**FORMS["world"]), f"{PART}.role", COMPOSE)
    problem = attached(problem, tmp_path, cameras)
    shown, measures = train(finished(problem), tmp_path, "trainer.epochs=2")
    assert "前後の行が同じ回に無い" in shown
    assert {"次の状態のずれ", "動かないとしたときの次の状態のずれ",
            "次の特徴との差", "写真ごとの特徴の散らばり"} <= set(measures)
    assert all(map(np.isfinite, measures.values()))
