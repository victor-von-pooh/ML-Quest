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
    answer, apply_recipe, attach_data, check, example_problem, get_value,
    inspect_data, new_problem, questions, recipe_from, reread_data
)
from ml_quest.data import together_text
from ml_quest.questions import TOGETHER
from test_array_values import value_problem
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


def write_folders(root: Path, near: bool, sides: tuple = ("",)) -> Path:
    """
    8 つのフォルダに, 5 件ずつの配列を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    near: bool
        同じフォルダの続く件が似ているか (1 回の計算の時刻の順の場). False なら
        1 件ずつ別の値
    sides: tuple = ("",)
        入力と正解のフォルダの名前 (空の文字なら, 直に置く)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    rng = np.random.default_rng(0)
    for run in range(8):
        start = rng.normal(size=(1, 8, 8))
        for step in range(5):
            item = start * 0.9 ** step if near else rng.normal(size=(1, 8, 8))
            for side in sides:
                place = root / side / f"条件{run}"
                place.mkdir(parents=True, exist_ok=True)
                np.save(place / f"{step}.npy", item.astype("float32"))

    return root


def test_runs_in_folders_are_kept_together(tmp_path: Path) -> None:
    """
    計算ごとのフォルダに時刻の順の配列を入れたデータでは, フォルダの名前の列が初
    めから入り, 同じ計算の時刻が分かれない. 続く件が似ていないフォルダなら入らな
    い
    """
    pytest.importorskip("ml_eda")
    start = answer(answer(new_problem("場を縮める"), "ml.use", True),
                   f"{PART}.role", "compose")
    held = {}
    for name, near in (("runs", True), ("kinds", False)):
        source = write_folders(tmp_path / name, near)
        problem = attach_data(start, str(source),
                              copy_to=str(tmp_path / "copy"))
        for part, text in (("names", "E: モデル array -> 4\nD: モデル 4 -> array と"
                            "同じ"), ("terms", "元: mse(D(E(array)), array)")):
            problem = answer(problem, f"{PART}.compose.{part}", text)
        held[name] = problem
    assert get_value(held["kinds"], TOGETHER) is None
    assert recipe_from(held["kinds"])["recipe"]["split"]["method"] == "random"

    problem = held["runs"]
    assert get_value(problem, TOGETHER) == "label"
    made = recipe_from(problem)
    assert made["recipe"]["split"]["column"] == "label"
    frames = exported(problem, tmp_path / "out")
    runs = [{Path(place).parent.name for place in frame["path"]}
            for frame in frames.values()]
    assert set(frames) == {"train", "valid", "test"}
    assert sum(map(len, runs)) == len(set.union(*runs)) == 8

    # まとめる理由を伝え, 空にすれば元の問いかけに戻る
    for value, words in (("label", "1 つのフォルダを 1 回の計算とみて"),
                         (None, "計算や対象の名前なら")):
        told = [item["message"] for item in inspect_data(
            answer(problem, TOGETHER, value)
        )["findings"]]
        assert sum(words in message for message in told) == 1

    # 計算の名前を番号として使う式では, 学習用に無い番号ができないように, 件ごと
    made = answer(problem, f"{PART}.compose.names",
                  "E: モデル array, label -> 4\nD: モデル 4 -> array と同じ")
    made = answer(made, f"{PART}.compose.terms",
                  "元: mse(D(E(array, label)), array)")
    told = [recipe_from(made)["notes"],
            [item["message"] for item in inspect_data(made)["findings"]]]
    assert recipe_from(made)["recipe"]["split"]["method"] == "random"
    assert all(sum("計算ごとにまとめず" in text for text in texts) == 1
               for texts in told)

    # 前後の時刻を使う式では, 式に書いた回で分ける
    lines = [f"条件{run}/{step}.npy,{run * 2 + step // 3}"
             for run in range(8) for step in range(5)]
    source = write_folders(tmp_path / "parts", True)
    (source / "metadata.csv").write_text(
        "\n".join(["file_name,回", *lines]), encoding="utf-8"
    )
    problem = attach_data(start, str(source), copy_to=str(tmp_path / "copy"))
    problem = answer(problem, f"{PART}.compose.names",
                     "次: array の次の行, 回 ごと\nF: モデル array -> array と同じ")
    problem = answer(problem, f"{PART}.compose.terms", "差: mse(F(array), 次)")
    assert get_value(problem, TOGETHER) == "label"
    for name, words in (("回", "いくつかの回に分けてあると"),
                        ("label", "1 件ずつ無作為に分けると")):
        chosen = answer(problem, f"{PART}.compose.names", (
            f"次: array の次の行, {name} ごと\nF: モデル array -> array と同じ"
        ))
        assert recipe_from(chosen)["recipe"]["split"]["column"] == name
        [told] = [item["message"] for item in inspect_data(chosen)["findings"]
                  if "ごとにまと" in item["message"]]
        assert f"式に書いた回 (列 {name}) ごとにまとめます" in told
        assert words in told and "計算ごとに" not in told


def test_runs_with_target_arrays_are_kept_together(tmp_path: Path) -> None:
    """
    配列から配列を予測する課題でも, 計算ごとのフォルダなら計算ごとに分け, 答えと
    の食い違いとは言わない
    """
    pytest.importorskip("ml_eda")
    source = write_folders(tmp_path / "pairs", True, ("input", "target"))
    problem = example_problem("解約の引き止め")
    for key in ("target.kind", "output"):
        problem = answer(problem, f"{PART}.{key}", "array")
    problem = attach_data(problem, str(source), copy_to=str(tmp_path / "copy"))
    for key, value in (("method", "scratch"), ("target.source", "files"),
                       ("evaluation.metric", "rmse")):
        problem = answer(problem, f"{PART}.{key}", value)
    made = recipe_from(problem)
    assert made["recipe"]["split"]["method"] == "group"
    assert made["recipe"]["split"]["column"] == "label"
    assert any("列「label」の値が同じ件" in note for note in made["notes"])
    assert any("分割を「無作為」にしてください" in item["message"]
               for item in inspect_data(problem)["findings"])
    told = apply_recipe(problem, made["recipe"])
    assert not any("相手をまとめる列" in item["message"]
                   for item in told["conflicts"])
    frames = exported(problem, tmp_path / "out")
    runs = [{Path(place).parent.name for place in frame["path"]}
            for frame in frames.values()]
    assert sum(map(len, runs)) == len(set.union(*runs)) == 8


@pytest.mark.parametrize("case, column, method, words", [
    ("wave_class", "label", "stratified", "取った件はありますか"),
    ("field_value", "強さ", "group", "計算ごとにまとめて分けます"),
])
def test_folders_as_answers_are_not_runs(
    tmp_path: Path, case: str, column: str, method: str, words: str
) -> None:
    """
    フォルダの名前を当てる課題では, 層化で分け, 計算ごとにまとめるとは言わない. 値
    を当てる課題では, 計算ごとにまとめる
    """
    pytest.importorskip("ml_eda")
    source = write_folders(tmp_path / "kinds", True)
    lines = [f"条件{run}/{step}.npy,{run + step / 10}"
             for run in range(8) for step in range(5)]
    (source / "metadata.csv").write_text(
        "\n".join(["file_name,強さ", *lines]), encoding="utf-8"
    )
    problem = value_problem(source, case, column)
    assert recipe_from(problem)["recipe"]["split"]["method"] == method
    told = [item["message"] for item in inspect_data(problem)["findings"]]
    assert sum(words in message for message in told) == 1
    assert sum("計算" in message for message in told) == 1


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
    (list("abcdef"), "1 件ずつ違う"), (list("aabbccdd"), None),
    (list("aabbbb"), "2 種類だけなので、確かめに使えるのは 1 種類だけです。"),
    (list("aabbcc"), "3 種類だけなので、確かめに使えるのは 1 種類か 2 種類です。")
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
