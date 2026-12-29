"""
表の文字の列 (材質や選手の名前など) を, 種類ごとの番号として, 式で組み立てる課題
の式に書けることを確認するテスト
"""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from composed import PART
from ml_quest import (
    answer, apply_recipe, attach_data, check, inspect_data, make_project,
    next_steps, recipe_from, reread_data, stale_reading
)
from ml_quest.column_kinds import kind_traits
from ml_quest.compose import read_compose
from ml_quest.compose_names import MAX_NAMES, kinds_text
from test_compose_training import TRAINING, export_dataset
from test_folder_pairs import exported, started, write_pictures, written

# 材質ごとの, 押した力に対する伸び. 並びは, 文字の順に付く番号の順
MATERIALS = {"アルミ": 3.0, "ゴム": 8.0, "木": 5.0, "氷": 1.0}
STRETCH = ("伸びやすさ: 求める 材質ごと, 0..10",
           "記録との差: mean((伸びやすさ[材質] * 力 - 伸び)^2)")

# 1 行に 1 つの値の, 文字の列と数の列
COLUMNS = {"材質": [1], "色": [1], "力": [1]}


def write_records(root: Path, blanks: int = 0) -> Path:
    """
    材質と力と伸びの表を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    blanks: int = 0
        材質を書かない行の数

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    names = [[*MATERIALS][index % 4] for index in range(80)]
    force = np.linspace(1, 3, 80)
    path = root / "records.csv"
    pd.DataFrame({
        "材質": [None] * blanks + names[blanks:], "力": force,
        "伸び": [MATERIALS[name] * push for name, push in zip(names, force)],
        "担当": [f"{index} 番の人" for index in range(80)]
    }).to_csv(path, index=False)

    return path


def traits_of(**names: list[str]) -> dict[str, dict]:
    """
    文字の列の, データを入れたときの記録を作る関数

    Parameters
    ----------
    names: list[str]
        列の名前から, 種類の並び

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前からの記録
    """
    traits = {name: {"shape": [1], "column": name, "kinds": len(kinds),
                     "names": kinds} for name, kinds in names.items()}

    return traits


def compose_errors(problem: dict) -> list[str]:
    """
    式の欄に出た, 直さないと進めない文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    messages: list[str]
        文の一覧 (ほかの問いの未回答は入れない)
    """
    messages = [item["message"] for item in check(problem)
                if item["level"] == "error"
                and item["id"].startswith(f"{PART}.compose")]

    return messages


def test_only_repeated_words_are_numbered() -> None:
    """
    同じ値が何度も出てくる文字の列にだけ番号を付ける. どの行も違う列, 1 種類だけ
    の列, 数の混ざる列, 長い文の列, 種類の多すぎる列には付けない
    """
    half = MAX_NAMES + 1
    frame = pd.DataFrame({
        "材質": ["木", "氷"] * half, "同じ": ["木"] * 2 * half,
        "番号": [f"{index} 番" for index in range(2 * half)],
        "混ざる": ["木", 3] * half, "文": ["長い文" * 40, "別の文"] * half,
        "多い": [f"{index} 番" for index in range(half)] * 2,
        "欠ける": ["赤", None] + ["青", "赤"] * (half - 1)
    })
    traits = kind_traits(frame, frame.columns)
    assert {column: trait["names"] for column, trait in traits.items()
            if "names" in trait} == {
        "材質": ["木", "氷"], "欠ける": ["赤", "青"]
    }
    assert traits["材質"]["kinds"] == 2 and "lacking" not in traits["材質"]
    assert traits["欠ける"]["lacking"] is True

    # 番号を付けない列は文として残し, 文の長さと, 同じ文の多さを数える
    assert {column for column, trait in traits.items()
            if trait.get("text")} == {"同じ", "番号", "混ざる", "文", "多い"}
    assert traits["文"]["longest"] == 120 and traits["文"]["different"] == 2
    assert traits["番号"]["alike"] == 0 and traits["同じ"]["alike"] == 1


def test_same_names_share_numbers() -> None:
    """
    同じものの名前が入った 2 つの列には, 同じ番号を付ける. 名前がほとんど重なら
    ない列とは分ける
    """
    frame = pd.DataFrame({
        "勝ち": ["b", "c", "d", "b"] * 5, "負け": ["a", "b", "c", "a"] * 5,
        "会場": ["c", "x", "y", "z", "w"] * 4
    })
    traits = kind_traits(frame, frame.columns)
    assert traits["勝ち"]["names"] == traits["負け"]["names"] == [
        "a", "b", "c", "d"
    ]
    assert traits["会場"]["names"] == ["c", "w", "x", "y", "z"]


def test_long_lists_are_shortened() -> None:
    """
    種類が多ければ, 番号と種類の組は, 初めの方と最後だけを画面に出す
    """
    assert kinds_text(["赤", "青"]) == "0: 赤、1: 青"
    assert kinds_text([*"abcdefgh"]) == (
        "0: a、1: b、2: c、3: d、4: e、…、7: h"
    )


@pytest.mark.parametrize("names, terms, wanted", [
    # 1 列に並んだ値を選ぶと, ほかの列と同じ (件数, 1) になるので, そのまま
    ("k: 求める 3", "差: mean((k[材質] - 力)^2)",
     {"terms": "mean((k[材質] - 力)**2)"}),
    ("k: 求める 3 x 8", "差: mean(sum(k[材質], dim=1, keepdim=True) - 力)",
     {"terms": "mean(sum(k[材質[:, 0]], dim=1, keepdim=True) - 力)"}),
    ("k: 求める 3 x 2", "差: mean((k[材質, 色] - 力)^2)",
     {"terms": "mean((k[材質, 色] - 力)**2)"}),
    ("k: 求める 3 x 1\n量 = one_hot(材質, 3) @ k", "差: mean((量 - 力)^2)",
     {"量": "one_hot(材質[:, 0], 3) @ k", "terms": "mean((量 - 力)**2)"}),
    # モデルには, 種類ごとに 0 と 1 を並べた値を渡す
    ("g: モデル 材質, 力 -> 1", "差: mean((g(材質, 力 / 3) - 力)^2)",
     {"材質の印": "one_hot(材質[:, 0], 3)",
      "terms": "mean((g(材質の印, 力 / 3) - 力)**2)"}),
    ("g: モデル 材質, 力 -> 1", "差: mean((g - 力)^2)",
     {"材質の印": "one_hot(材質[:, 0], 3)", "terms": "mean((g - 力)**2)"}),
    ("g: モデル 3, 1 -> 1", "差: mean((g(材質, 力) - 力)^2)",
     {"材質の印": "one_hot(材質[:, 0], 3)",
      "terms": "mean((g(材質の印, 力) - 力)**2)"}),
    ("材質の印 = 力 * 2\ng: モデル 材質 -> 1",
     "差: mean((g(材質) - 材質の印)^2)",
     {"材質の印": "力 * 2", "材質の印_": "one_hot(材質[:, 0], 3)",
      "terms": "mean((g(材質の印_) - 材質の印)**2)"}),
])
def test_columns_are_spelled_for_training(
    names: str, terms: str, wanted: dict
) -> None:
    """
    番号で選ぶ所とモデルに渡す所を, 学習のコードで計算できる書き方に直す. 書いた
    人は軸の数を考えなくてよい
    """
    reading = read_compose(names, terms, data=COLUMNS, traits=traits_of(
        材質=["木", "氷", "鉄"], 色=["赤", "青"]
    ))
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []
    texts = {name: text.replace("^", "**")
             for name, text in reading.values.items()}
    [term] = reading.terms.values()
    assert {**texts, "terms": term["formula"].replace("^", "**")} == wanted


@pytest.mark.parametrize("names, terms, words", [
    ("k: 求める 2", "差: mean((k[材質] - 力)^2)",
     "番号 材質 は 0 から 2 までですが、k にあるのは 0 から 1 までです。"),
    ("k: 求める 2 x 1", "差: mean((one_hot(材質, 2) @ k - 力)^2)",
     "材質 は 3 種類なので、one_hot(材質, 3) と書いてください (今は 2)。"),
    ("k: 求める 3", "差: mean((k[材質] - k[色] - 力)^2)",
     "k を、材質 と 色 の両方の番号で選んでいます。2 つの列には同じ名前がほとんど"
     "無いので、番号を別々に付けてあります (0 番は、材質 では「木」、色 では「赤」)"
     "。"),
    ("k: 求める", "差: mean((k * (材質 == transpose(色)) - 力)^2)",
     "材質 と 色 は比べられません。"),
    ("k: 求める", "差: mean((k * (材質 == 色) - 力)^2)",
     "材質 と 色 は比べられません。"),
    ("g: モデル 力 -> 材質 と同じ", "差: mean((g(力) - 材質)^2)",
     "「材質 と同じ」を種類の数の 3 に替え")
])
def test_mixed_numbers_are_refused(names: str, terms: str, words: str) -> None:
    """
    番号の数が足りない所と, 番号の付け方の違う列を混ぜる所は, 学習の前に止める
    """
    reading = read_compose(names, terms, data=COLUMNS, traits=traits_of(
        材質=["木", "氷", "鉄"], 色=["赤", "青", "黄"]
    ))
    assert words in "".join(fault.message for fault in reading.faults)


@pytest.mark.parametrize("terms, count", [
    ("差: mean((k * 材質 - 力)^2)", 1), ("差: mean((k - sin(材質) - 力)^2)", 1),
    ("差: mean((k * (材質 == 1) - 力)^2)", 0),
    ("差: mean((k * (材質 >= 1) - 力)^2)", 1)
])
def test_numbers_in_sums_are_asked(terms: str, count: int) -> None:
    """
    番号の大きさがそのまま計算に入る式では, それでよいかの確認を求める
    """
    reading = read_compose("k: 求める", terms, data=COLUMNS, traits=traits_of(
        材質=["木", "氷", "鉄"]
    ))
    assert reading.faults == []
    notes = [note.message for note in reading.notes
             if "大きさに意味はありません" in note.message]
    assert len(notes) == count
    assert all("材質 は種類に付けた番号 (0: 木、1: 氷、2: 鉄)" in text
               and "「係数: 求める 材質ごと」" in text for text in notes)


def test_results_carry_the_names() -> None:
    """
    番号で選ぶ求める値には, 結果の表で読めるように, 種類の名前を付ける. 書いた人
    が付けた名前は替えず, 余る番号があれば伝える
    """
    kinds = traits_of(材質=["木", "氷", "鉄"])
    for line, wanted in (("k: 求める 3", ["木", "氷", "鉄"]),
                         ("k: 求める [甲, 乙, 丙]", ["甲", "乙", "丙"]),
                         ("k: 求める 5", None)):
        reading = read_compose(line, "差: mean((k[材質] - 力)^2)",
                               data=COLUMNS, traits=kinds)
        assert reading.faults == []
        assert reading.unknowns["k"].get("rows") == wanted
        assert any("後ろの 2 個は使われません" in note.message
                   for note in reading.notes) is (wanted is None)


def test_records_become_numbers(tmp_path: Path) -> None:
    """
    式で使う文字の列は, 画面に出した番号のとおりに書き出される. 値の無い行は除
    き, 使わない文字の列は落とす
    """
    problem = written(attach_data(started(), str(
        write_records(tmp_path, blanks=6)
    )), STRETCH)
    shapes = problem["data"]["shapes"]
    assert set(shapes) == {"材質", "担当"} and shapes["担当"]["text"] is True
    assert {"shape": [1], "column": "材質", "kinds": 4, "lacking": True,
            "names": [*MATERIALS]}.items() <= shapes["材質"].items()
    draft = recipe_from(problem)
    assert draft["recipe"]["steps"] == [
        {"op": "filter_rows", "column": "材質", "compare": "notna"},
        {"op": "drop_columns", "columns": ["担当"]},
        {"op": "label_encode", "columns": ["材質"],
         "categories": [*MATERIALS]}
    ]
    assert "文字の列「材質」は、「ラベルエンコード」" in "".join(draft["notes"])
    assert not [item for item in inspect_data(problem)["findings"]
                if item["id"] == f"{PART}.compose.names"]
    make_project(problem, tmp_path / "project", accept_errors=True)
    export_dataset(problem, tmp_path / "project")
    [place] = (tmp_path / "project").rglob("train.parquet")
    frame = pd.read_parquet(place)
    assert len(frame) == 74
    rates = [*MATERIALS.values()]
    np.testing.assert_allclose(
        frame["伸び"], [rates[kind] for kind in frame["材質"]] * frame["力"]
    )


def test_changed_numbers_are_refused(tmp_path: Path) -> None:
    """
    データの分析から戻ったレシピで, 番号に直す手順を外したか, 種類の並びを変えて
    いたら, 学習の前に止める. そのまま学習すると, 別の材質の値を使っても気付けな
    い
    """
    problem = written(attach_data(started(), str(write_records(tmp_path))),
                      STRETCH)
    recipe = recipe_from(problem)["recipe"]
    assert apply_recipe(problem, recipe)["conflicts"] == []
    [step] = [item for item in recipe["steps"]
              if item["op"] == "label_encode"]
    order = "(0: アルミ、1: ゴム、2: 木、3: 氷) に戻してください。"
    for steps, words in (
        ([], "番号に直す手順が、レシピにありません"),
        ([{**step, "categories": [*MATERIALS][::-1]}], "番号の付け方が"),
        ([{"op": "label_encode", "columns": ["材質"]}], "番号の付け方が")
    ):
        told, = apply_recipe(problem, {**recipe, "steps": steps})["conflicts"]
        assert told["level"] == "error"
        assert words in told["message"] and order in told["message"]


def test_rows_before_are_numbered_too(tmp_path: Path) -> None:
    """
    前の行の値に付けた名前の列にも, 元の列と同じ番号を付ける
    """
    problem = written(attach_data(started(), str(write_records(tmp_path))), (
        "前の材質: 材質 の前の行, 全体で 1 回\nk: 求める 4",
        "差: mean((k[材質] - k[前の材質] - 力)^2)"
    ))
    assert compose_errors(problem) == []
    order = "0: アルミ、1: ゴム、2: 木、3: 氷"
    assert next_steps(problem)[0]["text"].count(
        "文字の列 材質 は、「ラベルエンコード」の手順で、種類ごとの番号 "
        f"({order}) に直してください。"
    ) == 1
    step = recipe_from(problem)["recipe"]["steps"][-1]
    assert step["columns"] == ["材質", "材質_prev1"]
    assert step["categories"] == [*MATERIALS]


def test_role_answered_later_reads_again(tmp_path: Path) -> None:
    """
    種類の並びは, 式で組み立てる課題でだけ残す. 後からこの役割に替えたら, 読み直
    しを求める
    """
    source = write_records(tmp_path)
    other = attach_data(answer(started(), f"{PART}.role", "own"), str(source))
    assert not other["data"].get("shapes") and stale_reading(other) == []
    changed = answer(other, f"{PART}.role", "compose")
    assert stale_reading(changed) == [f"{PART}.role"]
    again = reread_data(changed)
    assert again["data"]["shapes"]["材質"]["names"] == [*MATERIALS]
    assert stale_reading(again) == []

    # 番号を付ける前のバージョンで入れたデータでは, 入れ直すように伝える
    again["data"]["shapes"] = None
    told, = [item["message"] for item in inspect_data(
        written(again, (STRETCH[0].replace("材質ごと", "4"), STRETCH[1]))
    )["findings"] if item["id"] == f"{PART}.compose.names"]
    assert "データを入れ直すと、種類ごとに番号が付き" in told


def test_words_beside_pictures_become_numbers(tmp_path: Path) -> None:
    """
    写真と一緒に置いた表の文字の列も, 番号に直して, 数の列と同じ材料に入れる
    """
    source = write_pictures(tmp_path / "data", ("shots", "other"))
    for file in (source / "other").iterdir():
        file.unlink()
    (source / "other").rmdir()
    files = sorted((source / "shots").iterdir())
    skies = [["雨", "晴れ", "雪"][index % 3] for index in range(len(files))]
    pd.DataFrame({
        "file_name": [file.relative_to(source).as_posix() for file in files],
        "空模様": skies, "番目": range(len(files))
    }).to_csv(source / "metadata.csv", index=False)
    problem = written(attach_data(started(), str(source)), (
        "G: モデル 空模様, 番目 -> 3 x 12 x 16",
        "差: mse(G(空模様, 番目 / 9), image)"
    ))
    assert compose_errors(problem) == []
    arrays = exported(problem, tmp_path / "dataset")
    kinds, places = arrays["columns"].T
    assert [["晴れ", "雨", "雪"][int(kind)] for kind in kinds] == [
        skies[int(place)] for place in places
    ]


def test_train_finds_a_value_for_each_name(tmp_path: Path) -> None:
    """
    材質ごとの値が, 表の文字の列から学習の終わりまで進んで求まり, 結果の表に材質
    の名前が付く
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = attach_data(started(), str(write_records(tmp_path)))
    problem = answer(written(problem, STRETCH), f"{PART}.compose.uses",
                     "材質ごとの伸びやすさ: 伸びやすさ")
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=60"], cwd=project,
        capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr
    [run] = (project / "outputs/compose").glob("*/*")
    table = pd.read_csv(run / "samples/use_1/final.csv")
    assert table["名前"].tolist() == [*MATERIALS]
    np.testing.assert_allclose(table["材質ごとの伸びやすさ"],
                               [*MATERIALS.values()], atol=0.2)
