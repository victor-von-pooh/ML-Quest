"""
画像や音声と一緒に置いた表の列を求める課題で, 求めたい列を選ぶだけで, 画像とほかの
列を一緒に使う式の例が入り, 学習のコードを書き出せることを確認するテスト
"""
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, attach_data, check, inspect_data, make_project, new_problem
)
from ml_quest.compose_beside_drafts import named_column, usable_columns
from ml_quest.compose_guide import known_names
from ml_quest.problem import applies, get_value, worded
from ml_quest.questions import (
    BY_ID, JOINED_COLUMNS, PART, SOUGHT_COLUMN, TOGETHER
)
from ml_quest.reread import reread_data, stale_reading
from test_compose_training import TRAINING, export_dataset

# 写真の数
ITEMS = 24


def answered(problem: dict, key: str, value: Any) -> dict:
    """
    問いに答え, 要るときだけデータを読み直す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子 (段の中の項目の名前だけでも書ける)
    value: Any
        答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    key = key if key in BY_ID else f"{PART}.{key}"
    problem = answer(problem, key, value)
    if stale_reading(problem):
        problem = reread_data(problem)

    return problem


def started(what: str = "家の値段", materials: Any = ("image", "table")) -> dict:
    """
    課題の形に答えた, データを入れる前の問題の設定を作る関数

    Parameters
    ----------
    what: str = "家の値段"
        出させるもの
    materials: Any = ("image", "table")
        材料の種類

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("家の値段"), "ml.use", True)
    for key, value in {
        "keeps": ["model"], "what": what, "materials": [*materials],
        "arrival": ["each"], "shapes": ["value"], "clues": ["labels"]
    }.items():
        problem = answer(problem, f"{PART}.{key}", value)

    return problem


def houses(root: Path, sizes: Any = ((16, 16),), **columns: Any) -> Path:
    """
    家の写真と, 写真ごとの表を置いたフォルダを作る関数

    Parameters
    ----------
    root: Path
        作るディレクトリ
    sizes: Any = ((16, 16),)
        写真の縦と横 (順に使う)
    **columns: Any
        足すか替える列の値 (None なら除く)

    Returns
    ----------
    root: Path
        作ったディレクトリ. 値段は, 広さと, 写真にだけ写っている明るさで決まる
    """
    image = pytest.importorskip("PIL.Image")
    pytest.importorskip("ml_eda")
    root.mkdir(parents=True)
    numbers = np.random.default_rng(0)
    light, size = numbers.uniform(30, 220, ITEMS), numbers.uniform(2, 9, ITEMS)
    names = [f"{index:03}.png" for index in range(ITEMS)]
    for index, name in enumerate(names):
        pixels = np.full((*sizes[index % len(sizes)], 3), light[index])
        image.fromarray(pixels.astype("uint8")).save(root / name)
    table = {
        "file_name": names, "広さ": size.round(2),
        "駅から": [index % 7 + 1 for index in range(ITEMS)],
        "種類": ["戸建て", "マンション"] * (ITEMS // 2),
        "値段": (light / 50 + size).round(3), **columns
    }
    pd.DataFrame({
        name: values for name, values in table.items() if values is not None
    }).to_csv(root / "metadata.csv", index=False)

    return root


def compose_of(problem: dict) -> dict:
    """
    「式で組み立てる」の欄の答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    compose: dict
        欄の名前から答え
    """
    compose = get_value(problem, PART).get("compose") or {}

    return compose


def faults(problem: dict) -> list[str]:
    """
    「式で組み立てる」の欄の, 直す所の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    messages: list[str]
        文
    """
    messages = [item["message"] for item in check(problem)
                if ".compose." in item["id"]]

    return messages


def formulas(problem: dict) -> Optional[list[str]]:
    """
    式で使うものの欄の, 説明を除いた行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: Optional[list[str]]
        行 (空の欄なら None)
    """
    names = compose_of(problem).get("names")
    lines = None if names is None else [
        line for line in names.splitlines() if not line.startswith("#")
    ]

    return lines


def test_example_uses_picture_and_columns(tmp_path: Path) -> None:
    """
    役割を選ぶだけで, 出させるものに書いた列を求める, 直す所の無い例が入る. 種類の
    列を求めたいときは, 種類を当てる例に替わる
    """
    problem = attach_data(started(), str(houses(tmp_path / "data")))
    assert not compose_of(problem)
    problem = answered(problem, "role", "compose")
    assert get_value(problem, SOUGHT_COLUMN) == "値段"
    assert formulas(problem) == [
        "F: モデル image, 広さ, 駅から, 種類 -> 値段 と同じ",
        "予測 = F(image, 広さ, 駅から, 種類)"
    ]
    compose = compose_of(problem)
    assert "画像、広さ、駅から、種類 から 値段 を求める" in compose["names"]
    assert compose["terms"] == "差: mse(予測, 値段)"
    assert compose["uses"] == "値段 の予測 (値段 と並べる): 予測"
    assert faults(problem) == []

    asked = worded(problem, BY_ID[SOUGHT_COLUMN])
    assert [item["value"] for item in asked["choices"]] == [
        "広さ", "駅から", "種類", "値段"
    ]
    problem = answered(problem, SOUGHT_COLUMN, "種類")
    assert formulas(problem)[0] == "F: モデル image, 広さ, 駅から, 値段 -> 2"
    assert compose_of(problem)["terms"] == "差: ce(予測, 種類)"
    assert "accuracy" in compose_of(problem)["measures"]
    assert faults(problem) == []

    # 求める列が無い課題では, 例を入れない
    problem = answered(problem, SOUGHT_COLUMN, None)
    assert formulas(problem) is None


def test_columns_are_chosen(tmp_path: Path) -> None:
    """
    一緒に使う列を選ぶと, その列だけを渡す例に替わる. まとめて分ける列は渡さない. 自
    分で書いた式は変わらない
    """
    problem = attach_data(started(), str(houses(tmp_path / "data")))
    problem = answered(problem, "role", "compose")
    problem = answered(problem, JOINED_COLUMNS, ["種類", "広さ"])
    assert formulas(problem)[1] == "予測 = F(image, 広さ, 種類)"
    problem = answered(problem, JOINED_COLUMNS, None)
    problem = answered(problem, TOGETHER, "駅から")
    assert formulas(problem)[1] == "予測 = F(image, 広さ, 種類)"
    assert faults(problem) == []

    # 候補には使える列だけが並ぶ. 使えない列を選ぶと, 使える列を伝える
    [offered] = [item["values"] for item in inspect_data(problem)[
        "suggestions"
    ] if item["id"] == JOINED_COLUMNS]
    assert offered == ["広さ", "駅から", "種類"]
    wrong = answered(problem, JOINED_COLUMNS, ["広さ", "width"])
    [message] = [text for text in faults(wrong) if "width" in text]
    assert "広さ、駅から、種類、値段 から選んでください。" in message

    own = "F: モデル image -> 1\n予測 = F(image)"
    problem = answered(problem, "compose.names", own)
    problem = answered(problem, SOUGHT_COLUMN, "種類")
    assert compose_of(problem)["names"] == own


def test_columns_left_out(tmp_path: Path) -> None:
    """
    件の番号, 日付, 少しの件にしか無い列, 文の列, ファイルの場所の列は例に入れず,
    入れない理由が名前の説明に出る. 大きさの違う写真でも例が入る
    """
    source = houses(
        tmp_path / "data", sizes=((16, 16), (20, 30)),
        番号=[index + 1 for index in range(ITEMS)],
        撮影日=[f"2026-01-{index % 5 + 1:02}" for index in range(ITEMS)],
        改装費=[10.5] * 5 + [None] * (ITEMS - 5),
        説明=[f"{index} 番目に見た、日当たりの良い家" for index in range(ITEMS)],
        周りの音=[f"音/{index % 3}.wav" for index in range(ITEMS)]
    )
    problem = answered(attach_data(started(), str(source)), "role", "compose")
    assert formulas(problem)[1] == "予測 = F(image, 広さ, 駅から, 種類)"
    assert faults(problem) == []
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert "件の番号に見えるので、式の例には入れません" in texts["番号"]
    assert "24 件のうち 5 件にしか無い" in texts["改装費"]


def test_single_material_is_unchanged(tmp_path: Path) -> None:
    """
    材料が画像だけの課題と, 列が 1 つだけの表では, 列の問いを聞かず, 例も入れない.
    「予測する」の課題でも聞かない
    """
    source = str(houses(tmp_path / "data"))
    problem = attach_data(started(materials=["image"]), source)
    problem = answered(problem, "role", "compose")
    assert formulas(problem) is None
    assert get_value(problem, SOUGHT_COLUMN) is None
    predicted = attach_data(started(), source)
    lone = attach_data(started(), str(houses(
        tmp_path / "lone", 広さ=None, 駅から=None, 種類=None
    )))
    lone = answered(lone, "role", "compose")
    for held in (problem, predicted, lone):
        for key in (SOUGHT_COLUMN, JOINED_COLUMNS):
            assert not applies(held, BY_ID[key])


@pytest.mark.parametrize("packed", [False, True])
def test_column_comes_before_named_pair(tmp_path: Path, packed: bool) -> None:
    """
    入力と正解の組の配列に表を添えると, 組の例が入り, 求めたい列に答えると, その列
    を求める例に替わる. 答えを空に戻すと, 組の例に戻る
    """
    pytest.importorskip("ml_eda")
    source, numbers = tmp_path / "data", np.random.default_rng(0)
    source.mkdir()
    names = []
    for index in range(ITEMS):
        pair = {name: numbers.normal(size=(2, 12)).astype("float32")
                for name in ("input", "target")}
        names.append(f"{index:02}.npz" if packed else f"input/{index:02}.npy")
        if packed:
            np.savez(source / names[-1], **pair)
            continue
        for name, values in pair.items():
            (source / name).mkdir(exist_ok=True)
            np.save(source / name / f"{index:02}.npy", values)
    pd.DataFrame({
        "file_name": names, "temperature": numbers.normal(size=ITEMS),
        "width": numbers.normal(size=ITEMS)
    }).to_csv(source / "metadata.csv", index=False)
    problem = attach_data(started("動いた量", ["field", "table"]), str(source))
    problem = answered(problem, "role", "compose")
    pair = compose_of(problem)
    assert "F は、input から target を求めるモデルです" in pair["names"]
    assert pair["terms"] == "差: mse(予測, target)"
    problem = answered(problem, SOUGHT_COLUMN, "temperature")
    assert compose_of(problem)["terms"] == "差: mse(予測, temperature)"
    assert formulas(problem)[1] == "予測 = F(array, width)"
    assert compose_of(reread_data(problem)) == compose_of(problem)
    assert faults(problem) == []
    assert compose_of(answered(problem, SOUGHT_COLUMN, None)) == pair


def test_answers_follow_data(tmp_path: Path) -> None:
    """
    別のデータに替えると, 無くなった列の答えは消え, 残る列に合わせた例になる. 自分で
    空にした答えは, 読み直しても入れ直さない
    """
    problem = attach_data(started(), str(houses(tmp_path / "data")))
    problem = answered(problem, "role", "compose")
    problem = answered(problem, JOINED_COLUMNS, ["広さ", "駅から"])
    other = str(houses(tmp_path / "other", 駅から=None))
    problem = attach_data(problem, other)
    assert get_value(problem, JOINED_COLUMNS) == ["広さ"]
    assert formulas(problem)[1] == "予測 = F(image, 広さ)"
    problem = answered(problem, SOUGHT_COLUMN, None)
    assert get_value(reread_data(problem), SOUGHT_COLUMN) is None

    problem = answered(problem, SOUGHT_COLUMN, "値段")
    gone = str(houses(tmp_path / "gone", 値段=None))
    problem = attach_data(problem, gone)
    assert get_value(problem, SOUGHT_COLUMN) is None
    assert formulas(problem) is None


def test_predict_role_tells_the_way(tmp_path: Path) -> None:
    """
    「予測する」の課題では, 表の列を一緒に使うには, 式で組み立てる役割を選んで求めた
    い列に答えればよいことを伝える. 表の列が無い写真では伝えない
    """
    source = houses(tmp_path / "data")
    [told] = [item["message"] for item in check(attach_data(
        started(), str(source)
    )) if item["id"] == f"{PART}.materials"]
    assert "「式で組み立てる」を選び、「求めたい列はどれですか」に答える" in told
    (source / "metadata.csv").unlink()
    [told] = [item["message"] for item in check(attach_data(
        started(), str(source)
    )) if item["id"] == f"{PART}.materials"]
    assert "式で組み立てる" not in told


@pytest.mark.parametrize(("text", "column"), [
    ("家の値段", "値段"), ("price of a house", "price"), ("prices", None),
    ("広さと値段", None), ("庭の広さ", "庭の広さ"), (None, None),
])
def test_column_is_found_in_words(
    text: Optional[str], column: Optional[str]
) -> None:
    """
    出させるものの文に 1 つだけ出てくる列の名前を見つける
    """
    columns = ["値段", "price", "広さ", "庭の広さ"]
    assert named_column(text, columns) == column


def test_values_in_array_files_are_not_columns() -> None:
    """
    配列のファイルから読んだ値と時刻, ロボットの記録の状態は, 表の列に数えない
    """
    held = {"shape": [1], "beside": True}
    traits = {
        "speed": {**held, "column": "speed", "packed": True},
        "time": {**held, "column": "time", "framed": True},
        "state": {**held, "column": "state", "group": "state"},
        "size": {**held, "column": "広さ"}, "image": {"shape": [3, 8, 8]}
    }
    assert usable_columns(traits) == {"広さ": "size"}


def test_train_on_picture_and_columns(tmp_path: Path) -> None:
    """
    問いに答えただけの問題から書き出したコードが, 写真と表の列の両方を使って終わりま
    で学習し, 平均を答えるより良くなる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = attach_data(started(), str(houses(tmp_path / "data")),
                          copy_to=str(tmp_path / "copies"))
    problem = answered(problem, "role", "compose")
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=60", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [run] = [item for item in (project / "outputs").glob("*/*/*")
             if (item / "problem.yaml").is_file()]
    found = pytest.importorskip("ml_found")
    [rows] = [item["rows"] for item in found.load_evaluations(str(run))
              if item["name"] == "measures"]
    values = rows[0]
    assert values["RMSE"] < 0.5 * values[
        "いつも平均の 値段 を答えたときの RMSE"
    ]
    assert values["RMSE"] < values["どの件にも平均の画像を渡したときの RMSE"]
