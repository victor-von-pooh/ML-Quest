"""
役割「式で組み立てる」で, 同じ場所や同じ回の件をまとめて分ける列を選び, 学習用と
検証用に分かれないように書き出すことを確認するテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, PART, composed
from ml_quest import (
    answer, attach_data, check, get_value, inspect_data, new_problem,
    questions, recipe_from, reread_data
)
from ml_quest.data import together_text
from ml_quest.questions import TOGETHER
from test_camera_items import view_problem, write_scene
from test_compose_rows import moving


def write_scenes(root: Path, count: int = 8) -> Path:
    """
    場面のフォルダを並べて書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    count: int = 8
        場面の数 (1 つの場面の写真は 3 枚)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    for index in range(count):
        place = write_scene(root / f"room_{index}", {"train": 3})
        (place / "transforms_train.json").rename(place / "transforms.json")

    return root


def exported(problem: dict, root: Path) -> dict[str, pd.DataFrame]:
    """
    レシピの下書きのとおりに書き出し, 分割ごとの元の行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    frames: dict[str, pd.DataFrame]
        分割の名前から表
    """
    eda = pytest.importorskip("ml_eda")
    data = eda.load_data(
        problem["data"]["source"], loader=problem["data"]["loader"],
        **(problem["data"].get("options") or {})
    )
    eda.export_dataset(data, recipe_from(problem)["recipe"], root)
    frames = eda.load_dataset(root).frames

    return frames


def test_scenes_are_kept_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    場面のフォルダを並べたデータでは, 場面の列が初めから入り, 同じ場面の写真が分
    かれない
    """
    source = write_scenes(tmp_path / "rooms")
    problem = view_problem(monkeypatch, tmp_path, source)
    assert problem["data"]["scenes"] == {"column": "scene", "count": 8}
    assert get_value(problem, TOGETHER) == "scene"
    made = recipe_from(problem)
    assert made["recipe"]["split"]["method"] == "group"
    assert made["recipe"]["split"]["column"] == "scene"
    assert any("列「scene」の値が同じ件がいつも同じ側" in note
               for note in made["notes"])
    frames = exported(problem, tmp_path / "out")
    held = [set(frame["scene"]) for frame in frames.values()]
    assert set(frames) == {"train", "valid", "test"}
    assert sum(map(len, held)) == len(set.union(*held)) == 8

    # 空にすれば写真ごとに分け, 読み直しても空のまま
    cleared = answer(problem, TOGETHER, None)
    assert recipe_from(cleared)["recipe"]["split"]["method"] == "random"
    assert get_value(reread_data(cleared), TOGETHER) is None

    # 1 つの場面に替えたら, 自動で入れた答えは消える. 自分で選んだ列は残り, 新しい
    # データに無ければ直すように伝える
    single, copies = str(write_scene(tmp_path / "single")), tmp_path / "copy"
    other = attach_data(problem, single, copy_to=str(copies))
    assert get_value(other, TOGETHER) is None
    chosen = answer(problem, TOGETHER, "camera_pose")
    table = tmp_path / "table.csv"
    pd.DataFrame({"x": range(6), "y": range(6)}).to_csv(table, index=False)
    for place, lost in ((single, False), (str(table), True)):
        moved = attach_data(chosen, place, copy_to=str(copies))
        assert get_value(moved, TOGETHER) == "camera_pose"
        assert lost == any(item["id"] == TOGETHER and item["level"] == "error"
                           for item in check(moved))


def test_written_split_comes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データに分け方が書いてあれば, そのとおりに分け, 選んだ列を使わないことを伝える
    """
    source = write_scene(tmp_path / "scene", {"train": 6, "val": 2, "test": 2})
    problem = answer(view_problem(monkeypatch, tmp_path, source), TOGETHER,
                     "camera_pose")
    made = recipe_from(problem)
    assert made["recipe"]["split"]["method"] == "given"
    assert any("列「camera_pose」の値でまとめる分け方は使いません" in note
               for note in made["notes"])


@pytest.mark.parametrize("ways", ["", ", 回 ごと", ", 時刻 で区切る"])
def test_rows_of_a_table_stay_together(
    ways: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    式で使わない列でも, 表の行をまとめて分けられる. 前後の行の値を並べる課題でも,
    選んだ列を使う
    """
    pytest.importorskip("ml_eda")
    if ways:
        problem = moving(tmp_path, monkeypatch, ways)
        value = "位置"
    else:
        rng = np.random.default_rng(0)
        pd.DataFrame({
            "回": np.repeat([f"room_{index}" for index in range(20)], 10),
            "温度": rng.normal(size=200), "音": rng.normal(size=200)
        }).to_csv(tmp_path / "rooms.csv", index=False)
        monkeypatch.setitem(FORMULAS, "rooms", (
            "P: モデル 温度 -> 1", "ずれ: mse(P(温度), 音)", ""
        ))
        problem = composed("rooms", tmp_path / "rooms.csv", tmp_path / "copy")
        value = "温度"
    assert get_value(problem, TOGETHER) is None
    problem = answer(problem, TOGETHER, "回")
    made = recipe_from(problem)
    assert made["recipe"]["split"]["method"] == "group"
    assert made["recipe"]["split"]["column"] == "回"
    assert not [note for note in made["notes"] if "同じ回の行" in note]

    # 値から元の行の回を引き, 1 つの回が 2 つの分割に入らないことを見る
    frames = exported(problem, tmp_path / "out")
    assert set(frames) == {"train", "valid", "test"}
    table = pd.read_csv(problem["data"]["source"])
    owners = dict(zip(table[value].round(9), table["回"]))
    held = [{owners[number] for number in frame[value].round(9)}
            for frame in frames.values()]
    assert sum(map(len, held)) == len(set.union(*held)) == 20


@pytest.mark.parametrize("values, words", [
    (["a"] * 6, "1 種類だけなので、まとめて分けられません"),
    (list("abcdef"), "1 件ずつ違う"), (list("aabbbb"), "2 種類だけ"),
    (list("aabbcc"), "3 種類だけ"), (list("aabbccdd"), None)
])
def test_few_values_are_told(values: list, words: Optional[str]) -> None:
    """
    まとめて分ける列の値の種類が少ないか, 1 件ずつ違えば, 何が困るかを伝える
    """
    message = together_text(pd.DataFrame({"場所": values}), "場所")
    assert message is None if words is None else words in message


def test_question_needs_data(tmp_path: Path) -> None:
    """
    データを入れた, 式で組み立てる課題だけで問う. 値の種類の気付きは, この問いに
    付く
    """
    pytest.importorskip("ml_eda")
    asked = {item["id"]: item for item in questions(composed("heat"))}
    assert not asked[TOGETHER]["applies"]
    pd.DataFrame({"場所": list("aabbbb"), "x": range(6), "y": range(6)}).to_csv(
        tmp_path / "few.csv", index=False
    )
    problem = answer(answer(new_problem("少ない"), "ml.use", True),
                     f"{PART}.role", "compose")
    problem = attach_data(problem, str(tmp_path / "few.csv"),
                          copy_to=str(tmp_path / "copy"))
    asked = {item["id"]: item for item in questions(problem)}
    assert asked[TOGETHER]["applies"] and asked[TOGETHER]["ask"]
    problem = answer(problem, TOGETHER, "場所")
    assert [item["message"] for item in inspect_data(problem)["findings"]
            if item["id"] == TOGETHER]
