"""
データに書いてある分け方のうち, 正解が無くて書き出されない分割と, テスト用が無いこと
を, データの分析の下書きで伝えることを確認するテスト
"""
import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import pandas as pd
import pytest

from ml_quest import answer, attach_data, recipe_from
from ml_quest.bridge import split_notes
from ml_quest.given_split import given_split
from ml_quest.problem import get_value
from test_array_sets import started

MATERIALS = "ml.parts.0.materials"
NAMES = "ml.parts.0.compose.names"
TERMS = "ml.parts.0.compose.terms"

# 分割の名前から件数
COUNTS = {"train": 12, "val": 4, "test": 6}

# 配列から値を求める式と, 配列を縮めて戻す式
VALUE = ("F: モデル array -> price と同じ\n予測 = F(array)", "差: mse(予測, price)")
SQUEEZE = ("E: モデル array -> 4\nD: モデル 4 -> array と同じ\n"
           "戻した値 = D(E(array))", "差: mse(戻した値, array)")


def written(
    root: Path, splits: Sequence[str], unknown: Sequence[str] = ()
) -> str:
    """
    1 件ずつの配列と, 分け方と値を書いた表を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    splits: Sequence[str]
        書く分割の名前
    unknown: Sequence[str] = ()
        値を空にする分割の名前

    Returns
    ----------
    place: str
        入れるデータの場所
    """
    random = np.random.default_rng(0)
    root.mkdir()
    rows = []
    for split in splits:
        for _ in range(COUNTS[split]):
            item = random.random((8, 8)).astype("float32")
            name = f"{len(rows):03}.npy"
            np.save(root / name, item)
            rows.append([name, split, "" if split in unknown
                         else round(float(item.mean() * 5), 4)])
    with (root / "metadata.csv").open("w", newline="") as file:
        csv.writer(file).writerows([["file_name", "split", "price"], *rows])

    return str(root)


def notes_of(place: str, formula: tuple[str, str] = VALUE) -> list[str]:
    """
    式の課題の, データの分析の下書きの文を返す関数

    Parameters
    ----------
    place: str
        データの場所
    formula: tuple[str, str] = VALUE
        「式で使うもの」と「小さくする式」

    Returns
    ----------
    notes: list[str]
        画面の文
    """
    problem = answer(started(), MATERIALS, ["field", "table"])
    problem = attach_data(problem, place)
    for key, text in zip((NAMES, TERMS), formula):
        problem = answer(problem, key, text)
    start = recipe_from(problem)
    assert start["recipe"]["split"] == {"method": "given", "column": "split"}

    return start["notes"]


def test_splits_without_truth_are_told(tmp_path: Path) -> None:
    """
    正解の無いテスト用の件は, 分け方の件数に入れず, 書き出さないことと, 成績を測るの
    に要るものを伝える
    """
    notes = notes_of(written(
        tmp_path / "data", ["train", "val", "test"], ["test"]
    ))
    assert ("データに書いてある分け方 (学習用 12 件、検証用 4 件) のとおりに分けま"
            "す。") in notes
    assert "テスト用の 6 件には price が 1 件も無いので、書き出しません。" in notes
    assert any(note.endswith("後で測るには、price もある別のデータが要ります。")
               for note in notes)
    assert not any("検証用が無い" in note for note in notes)

    # 検証用にも無ければ, 学習用の一部を検証用にすることも伝える
    notes = notes_of(written(
        tmp_path / "both", ["train", "val", "test"], ["val", "test"]
    ))
    assert "データに書いてある分け方 (学習用 12 件) のとおりに分けます。" in notes
    assert "検証用の 4 件には price が 1 件も無いので、書き出しません。" in notes
    assert any("学習用から無作為に選んだ一部" in note for note in notes)


def test_missing_test_is_told(tmp_path: Path) -> None:
    """
    テスト用が無いことを伝える. あれば伝えない
    """
    notes = notes_of(written(tmp_path / "data", ["train", "val"]))
    assert ("書き出すデータにテスト用が無いので、学習に使っていないデータでの成績"
            "を後で測るには、別のデータが要ります。") in notes
    notes = notes_of(written(tmp_path / "whole", ["train", "val", "test"]))
    assert ("データに書いてある分け方 (学習用 12 件、検証用 4 件、テスト用 6 件) の"
            "とおりに分けます。") in notes
    assert not any("別のデータが要ります" in note for note in notes)


def test_unused_truth_is_not_needed(tmp_path: Path) -> None:
    """
    値を使わない式では, 値の無いテスト用も書き出すので, 件数に入れる
    """
    notes = notes_of(written(
        tmp_path / "data", ["train", "val", "test"], ["test"]
    ), SQUEEZE)
    assert any("テスト用 6 件) のとおりに" in note for note in notes)
    assert not any("書き出しません" in note for note in notes)


@pytest.mark.parametrize("used", [True, False])
def test_field_without_truth_is_told(used: bool) -> None:
    """
    正解が場の配列でも, 使う式だけで, 元の名前で伝える
    """
    given = {"column": "folder_split", "counts": {"train": 24, "test": 6},
             "absent": {"test": ["target", "target_min"]}}
    notes = split_notes(given, {"target": "y"} if used else {}, False)
    assert ("テスト用の 6 件には y が 1 件も無いので、書き出しません。" in notes
            ) == used
    assert ("テスト用 6 件" in notes[0]) != used


def test_only_whole_gaps_are_recorded(tmp_path: Path) -> None:
    """
    値が 1 件も無い分割だけを記録する. 一部の件だけ値が無い列と, どの分割にも値が無い
    列は入れない
    """
    frame = pd.DataFrame({
        "split": ["train", "train", "test", "test"],
        "price": [1.0, None, 2.0, None], "empty": [None] * 4,
        "truth": [1.0, None, None, None], "area": [1.0, 2.0, 3.0, 4.0]
    })
    found = given_split(SimpleNamespace(source={}, frame=frame),
                        {"train": "train", "test": "test"})
    assert found["split"] == {
        "column": "split", "counts": {"train": 2, "test": 2},
        "absent": {"test": ["truth"]}
    }
    problem = attach_data(started(), written(
        tmp_path / "data", ["train", "test"], ["test"]
    ))
    assert get_value(problem, "data.split.absent") == {"test": ["price"]}
