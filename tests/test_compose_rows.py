"""
式で組み立てる役割の, 続けて記録した表の前後の行の値を使うことを確認するテスト
"""

import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import (
    answer, apply_recipe, get_value, make_project, project_error, questions,
    recipe_from, record_project
)
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import Reading
from ml_quest.compose_role import (
    compose_faults, compose_notes, read_composed, takes_all_rows
)
from ml_quest.compose_rows import (
    far_rows, held_text, offset_columns, place_steps, row_faults, row_steps
)
from ml_quest.questions import PART
from shared import TRAINING, export_dataset

# 台車を何回も走らせた記録の, 列の式での名前から 1 件の形
DRIVES = {name: [1] for name in ("回", "時刻", "位置", "速さ", "力")}

# 記録から動きのモデルを学び, その中で動かし方を学ぶ課題
WORLD = ("""
次の位置, 次の速さ: 位置, 速さ の次の行{runs}
今 = cat(位置, 速さ, dim=1)
W: モデル 2, 1 -> 2, 幅 32
P: モデル 2 -> 1, 幅 32
変化 = cat(次の位置 - 位置, 次の速さ - 速さ, dim=1)
予測: 40 回, 始め 2 * uniform(64, 2) - 1, 次 予測 + W(予測, P(予測))
本物: 60 回, 始め 2 * uniform(64, 2) - 1, 次 本物 @ [[1, 0], [0.1, 1]] \
+ P(本物) * [[0, 0.1]]
""", """
まね (W だけ): 100 * mse(W(今, 力), 変化)
動かし方 (P だけ): mean(予測^2) + 0.1 * mean(P(予測)^2)
""", """
次の状態のずれ (小さいほど良い): sqrt(mse(W(今, 力), 変化))
止まった割合 (大きいほど良い、最良 1): mean(norm(本物[-1], dim=1) < 0.3)
""")

# 手本の続きの 5 回分をまとめて当てる課題 (回の番号の列が無い記録)
CHUNK = ("""
先の力: 力 の 0..4 行先, 時刻 で区切る
今まで: 位置 の 2..0 行前, 時刻 で区切る
P: モデル 今まで, 速さ -> 先の力 と同じ
""", "手本との差: mse(P(今まで, 速さ), 先の力)",
         "ずれ (小さいほど良い): sqrt(mse(P(今まで, 速さ), 先の力))",
         "先の 5 回分の力: P(今まで, 速さ)")

# 手本の最後まで, 先の 5 回分をまとめて当て, 同じ表から動きのモデルも学ぶ課題
ENDS = ("""
次の位置: 位置 の次の行, {runs}
先の力: 力 の 0..4 行先, {runs}, 足りない行は端の値
今まで: 位置 の {past}, {runs}, 足りない行は端の値
P: モデル {given}, 速さ -> 先の力 と同じ
W: モデル 位置, 力 -> 次の位置 と同じ
""", """
まね (P だけ): mse(P({given}, 速さ), 先の力)
動き (W だけ): mse(W(位置, 力), 次の位置)
""", "ずれ (小さいほど良い): sqrt(mse(P({given}, 速さ), 先の力))",
        "先の 5 回分の力: P({given}, 速さ)")


def read(names: str, data: Optional[dict] = DRIVES) -> Reading:
    """
    次の行の値を使う式と一緒に, 「式で使うもの」の行を読む関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    data: Optional[dict] = DRIVES
        入れたデータの名前から, 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(f"{names}\nk: 求める",
                           "差: (mean(a) - k * mean(位置))^2", data=data)

    return reading


def write_drives(
    root: Path, runs: int = 20, rows: int = 40, lost: tuple = ()
) -> Path:
    """
    台車を何回も走らせて, 続けて 1 つの表に残した記録を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    runs: int = 20
        走らせた回数
    rows: int = 40
        1 回の行の数
    lost: tuple = ()
        測れなかった値の, (回, 行, 列の名前) の並び

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    numbers, records = np.random.default_rng(0), []
    for run in range(runs):
        place, speed = numbers.uniform(-2, 2, 2)
        for step in range(rows):
            force = numbers.uniform(-3, 3)
            records.append((f"run_{run}", step * 0.1, place, speed, force))
            place, speed = place + 0.1 * speed, speed + 0.1 * force
    table = pd.DataFrame(records, columns=list(DRIVES))
    for run, step, name in lost:
        table.loc[run * rows + step, name] = np.nan
    path = root / "drives.csv"
    table.to_csv(path, index=False)

    return path


@pytest.mark.parametrize("body,offsets", [
    ("位置 の次の行", [1]), ("位置の次の時刻", [1]), ("位置 の前の行", [-1]),
    ("位置 の 3 行前", [-3]), ("位置 の 1 つ先の行", [1]),
    ("位置 の 0..3 行先", [0, 1, 2, 3]), ("位置 の 1..2 行後", [1, 2]),
    # 並びは, どちらの順に書いても古い行から
    ("位置 の 2..0 行前", [-2, -1, 0]), ("位置 の 0..2 行前", [-2, -1, 0]),
])
@pytest.mark.parametrize("runs,by,time", [
    (", 回 ごと", ["回"], None), ("、回ごとに", ["回"], None),
    (", 時刻 で区切る", [], "時刻"), (", 回, 力 ごと", ["回", "力"], None),
    (", 回 ごと, 時刻 で区切る", ["回"], "時刻"), (", 全体で 1 回", [], None)
])
def test_rows_are_read(
    body: str, offsets: list, runs: str, by: list, time: Optional[str]
) -> None:
    """
    次の行, 何行か前, 何行かの並びと, 回の分け方を読む. どれも確認を求めない
    """
    reading = read(f"a: {body}{runs}")
    assert [fault.sentence for fault in reading.faults + reading.notes] == []
    item = reading.rows["a"]
    assert (item["data"], item["offsets"]) == ("位置", offsets)
    assert (item["by"], item["time"]) == (by, time)

    # 学習のコードには, データの列として渡すので, 式の設定には入らない
    assert set(compose_config(reading)) == {"unknowns", "terms"}


@pytest.mark.parametrize("words,edge", [
    ("", "missing"), (", 足りない行は端の値", "repeat"),
    ("、足りない行は 端の行を繰り返す", "repeat"),
    (", 足りないコマには同じ回の端の行の値を使う", "repeat")
])
def test_edge_is_read(words: str, edge: str) -> None:
    """
    並べる相手の行が同じ回に無い行は, 何も書かなければ除く. 端の値を繰り返すこと
    は, 回の分け方の前にも後にも書ける
    """
    for ending in (f", 回 ごと{words}", f"{words}, 回 ごと"):
        reading = read(f"a: 位置 の 0..3 行先{ending}")
        assert [fault.sentence for fault in
                reading.faults + reading.notes] == []
        item = reading.rows["a"]
        assert (item["edge"], item["by"]) == (edge, ["回"])


def test_rows_of_two_columns() -> None:
    """
    2 つ以上の列は, 1 行に並べて書ける. 同じ名前は 2 度使えない
    """
    reading = read("a, b: 位置, 速さ の次の行, 回 ごと")
    assert {name: item["data"] for name, item in reading.rows.items()} == {
        "a": "位置", "b": "速さ"
    }
    twice = read("a: 位置 の次の行, 回 ごと\na: 0.5")
    assert "1 行目でも書いています" in twice.faults[0].sentence


@pytest.mark.parametrize("names,words", [
    ("a: 位置 の次の行, 回", "「回」が何かを読めません"),
    ("a: 位置 の次の行, 適当に", "「適当に」"),
    ("a: 位置 の次の行, 回 ごと, 全体で 1 回", "一緒に書けません"),
    ("a: 位置 の 0 行先, 回 ごと", "列の名前をそのまま"),
    ("a: 位置 の 1001 行先, 回 ごと", "1000 行より遠い行"),
    ("a: 位置 の次の次の行, 回 ごと", "前後の行の値の書き方が読めません"),
    ("a, b: 位置 の次の行, 回 ごと", "同じ数だけ"),
    ("a: 高さ の次の行, 回 ごと", "高さ という列が、入れたデータにありません"),
    ("a: 位置 の次の行, 実験 ごと", "実験 という列が"),
    ("a: 位置 の次の行, 秒 で区切る", "秒 という列が"),
    ("a: 位置 の次の行, 回 ごと\nb: 速さ の次の行", "回の分け方が、a の行と違い"),
    ("力: 位置 の次の行, 回 ごと\na: 1", "力 は、入れたデータの名前です"),
    ("a: 位置 の次の行, 回 ごと, 足りない行は捨てる", "何も書かなければ除きます"),
    ("a: 位置 の次の行, 回 ごと\n"
     "b: 位置 の 0..2 行先, 回 ごと, 足りない行は端の値",
     "a と b は、どちらも 1 行先の値を使うのに"),
])
def test_unread_rows_tell_how_to_write(names: str, words: str) -> None:
    """
    読めない行と, 無い列や食い違う分け方には, 直し方を伝える
    """
    faults = [fault.sentence for fault in read(names).faults]
    assert any(words in fault for fault in faults), faults


def test_rows_need_a_table() -> None:
    """
    前後の行の値は, データを入れてから使える. グラフなどの, 1 行も 1 件も時刻でな
    いデータでは断る
    """
    names = "a: 位置 の次の行, 回 ごと"
    assert "先にデータを入れて" in read(names, {}).faults[0].message
    pictures = {"image": [3, 8, 8], "位置": [3], "回": [1]}
    assert "写真や音や配列のデータだけです" in read(names, pictures).faults[0].message


def test_text_columns_keep_the_table() -> None:
    """
    文の列のある表も, 写真や音のデータと間違えない. 回の分け方を書いていなくても
    断らず, 確認だけを求める
    """
    reading = read_compose(
        names="次: 位置 の次の行\nF: モデル 位置 -> 1",
        terms="予測: mse(F(位置), 次)", measures="差: mse(F(位置), 次)", uses="",
        data={"位置": [1], "メモ": [1], "材質": [1]},
        traits={"メモ": {"text": True, "column": "メモ"},
                "材質": {"column": "材質", "kinds": 2, "names": ["木", "鉄"]}}
    )
    assert reading.faults == [] and len(reading.notes) == 1
    assert "全体で 1 回" in reading.notes[0].message


@pytest.mark.parametrize("columns,ways", [
    (("回", "時刻"), "「, 回 ごと」か「, 時刻 で区切る」"),
    (("run_id",), "「, run_id ごと」か「, 時刻の列 で区切る」"),
    (("timestamp",), "「, timestamp で区切る」"), ((), "「, 回の列 ごと」")
])
def test_runs_are_asked(columns: tuple, ways: str) -> None:
    """
    回の分け方を書いていなければ, 回の境目の行が組になることを, 書き出す前に伝
    える. 回や時刻に見える列があれば, その名前で書き方を示す
    """
    data = {name: [1] for name in ("位置", "速さ", *columns)}
    notes = read("a: 位置 の次の行\nb: 速さ の次の行", data).notes
    assert len(notes) == 1 and notes[0].line == 1
    assert ways in notes[0].message and "全体で 1 回" in notes[0].message


def test_steps_put_each_column_once() -> None:
    """
    同じ列から作る前後の行の値は 1 つの手順にまとめ, 行を除く手順は最後に 1 つだ
    け置く. 行を除く手順は, 並べた列と, 式で使う元の列を見る
    """
    rows = read("a: x の次の行, 回 ごと\nb: x の 1..0 行前, 回 ごと\n"
                "c: y の次の行, 回 ごと", {"x": [1], "y": [1], "回": [1]}).rows
    columns = {"x": "x [m]", "y": "y", "回": "run"}
    used = ["y", "x [m]_next1", "x [m]_prev1", "x [m]", "y_next1"]
    assert row_steps(rows, columns, used) == [
        {"op": "neighbor_rows", "columns": ["x [m]"], "offsets": [-1, 1],
         "by": ["run"]},
        {"op": "neighbor_rows", "columns": ["y"], "offsets": [1],
         "by": ["run"]},
        {"op": "drop_missing",
         "columns": ["x [m]_prev1", "x [m]_next1", "y_next1", "y", "x [m]"]}
    ]


def test_repeated_rows_have_their_own_step() -> None:
    """
    端の値を繰り返す行は, ほかの行と手順を分ける. 除く行の数は, 繰り返さない行だけ
    から数える
    """
    rows = read("""
a, b: 位置, 速さ の次の行, 回 ごと
c: 力 の 0..3 行先, 回 ごと, 足りない行は端の値
d: 位置 の 10 行先, 回 ごと, 足りない行は端の値""").rows
    columns = {name: name for name in DRIVES}
    step = {"op": "neighbor_rows", "by": ["回"]}
    assert row_steps(rows, columns, [])[:-1] == [
        {**step, "columns": ["位置", "速さ"], "offsets": [1]},
        {**step, "columns": ["力"], "offsets": [1, 2, 3], "edge": "repeat"},
        {**step, "columns": ["位置"], "offsets": [10], "edge": "repeat"}
    ]
    assert far_rows(rows) == 1
    told = held_text(rows)
    assert told.startswith("c、d では、") and "動き続ける" in told
    past = read("a: 位置 の 2..0 行前, 回 ごと, 足りない行は端の値").rows
    assert "動き続ける" not in held_text(past)
    held = {name: rows[name] for name in "cd"}
    assert (far_rows(held), held_text({"a": rows["a"]})) == (0, "")

    # 写真のある記録では, どの名前の行も, ファイルの場所の列から並べる. 列が違って
    # も, 同じ行の扱いは 1 つしか選べない
    assert place_steps(held, columns, "path") == [
        {**step, "columns": ["path"], "offsets": [1, 2, 3, 10],
         "edge": "repeat"}
    ]
    assert row_faults(held, DRIVES, {}, True) == []
    [fault] = row_faults(rows, DRIVES, {}, True)
    assert fault.message.startswith("a と c は、どちらも 1 行先の")


def test_step_makes_the_expected_columns() -> None:
    """
    手順の名前と, 手順が作る列の名前は, データの分析の段階と同じ
    """
    eda = pytest.importorskip("ml_eda")
    steps = row_steps(read("a: 位置 の 1..2 行先, 時刻 で区切る").rows,
                      {name: name for name in DRIVES}, [])
    made = eda.STEPS[steps[0]["op"]].apply(
        pd.DataFrame({"位置": [1.0, 2.0, 3.0], "時刻": [0.0, 1.0, 2.0]}),
        {key: value for key, value in steps[0].items() if key != "op"}, {}
    )
    assert list(made) == [
        "位置", "時刻", "回の番号", *offset_columns("位置", [1, 2])
    ]
    assert offset_columns("位置", [-1, 0, 1]) == [
        "位置_prev1", "位置", "位置_next1"
    ]


def ended(
    root: Path, monkeypatch: pytest.MonkeyPatch, path: Path,
    runs: str = "回 ごと", past: str = "2..0 行前"
) -> dict:
    """
    手本の最後まで先の 5 回分の力を当て, 動きのモデルも学ぶ問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データの写しを置く場所
    monkeypatch: pytest.MonkeyPatch
        課題を足すための, pytest の道具
    path: Path
        表
    runs: str = "回 ごと"
        回の分け方
    past: str = "2..0 行前"
        当てるときに見る行 (空なら今の行だけ)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    names, *rest = ENDS
    if not past:
        names = "\n".join(line for line in names.splitlines()
                          if not line.startswith("今まで"))
    monkeypatch.setitem(FORMULAS, "ends", [
        text.format(runs=runs, past=past, given="今まで" if past else "位置")
        for text in (names, *rest)
    ])
    problem = composed("ends", path, root / "copies")

    return problem


def test_repeated_rows_stay_in_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    繰り返すのは, 同じ回の続いた行の中の端の値だけで, 別の回や, 時刻が飛んだ先の
    行の値は入らない. 動きのモデルの正解は繰り返さず, 次の行が無い行を除く
    """
    eda = pytest.importorskip("ml_eda")
    path = write_drives(tmp_path)

    # 4 回目の記録は, 途中の 5 行が無い
    table = pd.read_csv(path).drop(range(3 * 40 + 15, 3 * 40 + 20))
    table = table.reset_index(drop=True)
    table.to_csv(path, index=False)
    problem = ended(tmp_path, monkeypatch, path, "回 ごと, 時刻 で区切る")
    assert compose_faults(problem) == compose_notes(problem) == []
    start = recipe_from(problem)
    told = "".join(start["notes"])
    assert "1 回の記録につき 1 行" in told
    assert "先の力、今まで では、並べる相手の行が同じ回に無い所に" in told

    rows = pd.concat(eda.prepare(
        eda.load_data(start["load"]["path"]), start["recipe"]
    ).frames.values()).set_index("位置")
    parts = [part for _, run in table.groupby("回", sort=False)
             for _, part in run.groupby(run["時刻"].diff().gt(0.15).cumsum())]
    assert len(parts) == 21
    assert len(rows) == len(table) - len(parts)
    for part in parts:
        force, place = part["力"].to_numpy(), part["位置"].to_numpy()
        for at in range(len(part) - 1):
            row = rows.loc[place[at]]
            assert row["位置_next1"] == place[at + 1]
            for shift in range(1, 5):
                assert row[f"力_next{shift}"] == force[at:][:shift + 1][-1]
            for shift in (1, 2):
                assert row[f"位置_prev{shift}"] == place[max(at - shift, 0)]


def moving(
    root: Path, monkeypatch: pytest.MonkeyPatch, runs: str, lost: tuple = ()
) -> dict:
    """
    走らせた記録を入れて, 動きのモデルと動かし方を学ぶ問題の設定を作る関数

    Parameters
    ----------
    root: Path
        表を書く場所
    monkeypatch: pytest.MonkeyPatch
        課題を足すための, pytest の道具
    runs: str
        次の行の後に書く, 回の分け方
    lost: tuple = ()
        測れなかった値 (write_drives に渡すもの)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    names, *rest = WORLD
    monkeypatch.setitem(FORMULAS, "world", (names.format(runs=runs), *rest))
    problem = composed("world", write_drives(root, lost=lost),
                       root / "copies")

    return problem


@pytest.mark.parametrize("runs,column", [
    (", 回 ごと", "回"), (", 時刻 で区切る", "回の番号")
])
def test_recipe_keeps_runs_together(
    runs: str, column: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    レシピの下書きは, 分ける前に次の行の値を並べ, 同じ回の行を同じ側に入れる.
    どの列に値が無い行を除くかも伝える. 並べる手順を消したレシピは, 食い違いと
    して伝える
    """
    problem = moving(tmp_path, monkeypatch, runs)
    assert compose_faults(problem) + compose_notes(problem) == []
    assert project_error(problem) is None
    drafted = recipe_from(problem)
    recipe = drafted["recipe"]
    ops = [step["op"] for step in recipe["steps"]]
    assert ops == ["neighbor_rows", "drop_missing", "drop_columns"]
    assert set(recipe["steps"][1]["columns"]) == {
        "位置_next1", "速さ_next1", "位置", "速さ", "力"
    }
    assert any("「位置」「速さ」「力」のどれかに値が無い行は" in note
               for note in drafted["notes"])
    assert set(recipe["steps"][2]["columns"]) == {"回", "時刻"}
    assert recipe["split"]["method"] == "group"
    assert recipe["split"]["column"] == column
    assert any("同じ回の行がいつも同じ側に" in note
               for note in drafted["notes"])
    assert apply_recipe(problem, recipe)["conflicts"] == []

    recipe["steps"] = recipe["steps"][1:]
    texts = [item["message"]
             for item in apply_recipe(problem, recipe)["conflicts"]]
    assert any("次の位置、次の速さ を作る手順" in text for text in texts)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_few_runs_leave_one_to_check(
    count: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    案内の文のとおり, 検証用に回が入らないのは, 回が 1 つだけのとき. 同じ回の行
    が学習用と検証用に分かれることも無い
    """
    eda = pytest.importorskip("ml_eda")
    monkeypatch.setitem(FORMULAS, "chunk", CHUNK)
    start = recipe_from(composed("chunk", write_drives(tmp_path, count),
                                 tmp_path / "copies"))
    assert any("回が 1 つだけだと、検証用に回せる回が無い" in note
               for note in start["notes"])
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))

    # 回の列は書き出さないので, 残しておいて見る
    steps = [step for step in start["recipe"]["steps"]
             if step["op"] != "drop_columns"]
    frames = eda.prepare(data, {**start["recipe"], "steps": steps}).frames
    seen = {name: set(rows["回"]) for name, rows in frames.items()}
    assert sum(map(len, seen.values())) == count
    assert bool(seen.get("valid")) == (count > 1)


def test_unknown_next_name_tells_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    「次の位置」のような無い名前を式に書いたときは, 次の行の値の書き方を, 入れた
    表の列の名前で示す
    """
    problem = moving(tmp_path, monkeypatch, ", 回 ごと")
    key = f"{PART}.compose.names"
    names = problem["ml"]["parts"][0]["compose"]["names"].splitlines()
    problem = answer(problem, key, "\n".join(names[1:]))
    texts = " ".join(text for _, text in compose_faults(problem))
    assert "「次の位置: 位置 の次の行, 回 ごと」の行を足して" in texts
    assert "決まった値なら" not in texts

    # 表の列でないものの次の行は, 列ごとに足してから計算
    problem = answer(problem, key, "\n".join([
        *names[1:4], "変化 = 次の今 - 今", *names[5:]
    ]))
    texts = " ".join(text for _, text in compose_faults(problem))
    assert "使う値ごとに行を足し" in texts


def test_known_names_show_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    次の行の値に付けた名前は, 式に書ける名前として, 書いた行と一緒に返す
    """
    problem = moving(tmp_path, monkeypatch, ", 回 ごと")
    items = {item["id"]: item for item in questions(problem)}
    known = {row["name"]: row["text"]
             for row in items[f"{PART}.compose.terms"]["known"]}
    assert known["次の位置"] == "次の位置, 次の速さ: 位置, 速さ の次の行, 回 ごと"
    assert known["位置"] == "データの列"


@pytest.mark.parametrize(("change", "whole"), [
    ("diff(次の位置, dim=0)", True), ("次の位置[1:] - 次の位置[:-1]", True),
    ("先の力[1:] - 先の力[:-1]", True), ("位置[1:] - 位置[:-1]", True),
    # 1 件の中に並べた 10 行分の値の差は, 渡す行が混ざっても変わらない
    ("先の力[:, 1:] - 先の力[:, :-1]", False), ("diff(先の力, dim=1)", False),
    ("次の位置 - 位置", False),
])
def test_order_of_row_values_is_found(
    change: str, whole: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前後の行の値でも, 行の順に頼る式があれば, 行を混ぜずに全ての行を渡す. 何行か
    を 1 件に並べた値があっても, 同じように見つける. 行の順に頼る式では, 値の無
    い行を除くと離れた行がつながるので, 除かない
    """
    problem = moving(tmp_path, monkeypatch, ", 回 ごと")
    for part, text in {
        "names": "次の位置: 位置 の次の行, 回 ごと\n先の力: 力 の 0..9 行先, 回 ごと"
                 "\n今 = cat(位置, 速さ, dim=1)\nP: モデル 2 -> 10",
        "terms": "まね: mse(P(今), 先の力) + mse(P(今)[:, :1], 次の位置)\n"
                 f"控えめ: mean(P(今)^2) * mean(({change})^2)",
        "measures": "", "uses": ""
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    assert compose_faults(problem) == []
    assert takes_all_rows(problem, read_composed(problem)) == whole
    drafted = recipe_from(problem)
    steps, split = (drafted["recipe"][key] for key in ("steps", "split"))
    assert split["method"] == ("none" if whole else "group")
    seen = next(step["columns"] for step in steps
                if step["op"] == "drop_missing")
    told = any("値が無い行は" in note for note in drafted["notes"])
    assert ("速さ" in seen, told) == (not whole, not whole)


def train(problem: dict, root: Path, *changes: str) -> tuple[str, dict]:
    """
    書き出して, データがあればデータセットを作り, 学習の終わりまで通す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        プロジェクトを書く場所
    *changes: str
        config の差分

    Returns
    ----------
    shown: str
        学習のコードが出した文
    measures: dict
        結果の確認に使う値
    """
    project = root / "project"
    make_project(problem, project)
    if get_value(problem, "data.source"):
        export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py", *changes], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    found = pytest.importorskip("ml_found")
    run = next((project / "outputs").glob("*/*/*"))
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}

    return done.stdout, rows["measures"][0]


def test_train_a_world_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    続けて記録した表から, 動きのモデルと, その中で決めた動かし方を学べる. 本物の
    式で続けて動かしても止まる. 次の行の値は, どの分割でも 1 つ先の時刻のもので,
    測れなかった値のある行は, 学習に使う組から抜ける
    """
    for module in TRAINING:
        pytest.importorskip(module)
    # 除く組は順に, 前の行との組も合わせて 2 つ, 1 つ, 前の行との組の 1 つ
    problem = moving(tmp_path, monkeypatch, ", 回 ごと", (
        (3, 10, "位置"), (5, 0, "力"), (7, 39, "速さ")
    ))
    _, measures = train(problem, tmp_path, "trainer.epochs=30")
    assert measures["次の状態のずれ"] < 0.02
    assert measures["止まった割合"] > 0.9

    eda = pytest.importorskip("ml_eda")
    place = record_project(problem, tmp_path / "project")["project"]["dataset"]
    frames = eda.load_dataset(place).frames
    assert sum(map(len, frames.values())) == 20 * 39 - 4
    for frame in frames.values():
        assert np.allclose(frame["位置_next1"],
                           frame["位置"] + 0.1 * frame["速さ"])


def test_train_a_chunk_of_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    何行か分を並べた値を, 1 件の並びとしてモデルに渡し, 当てさせられる. 回が 1 つ
    だけで検証用に回せなくても, 学習用の一部で確かめて終わる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    monkeypatch.setitem(FORMULAS, "chunk", CHUNK)
    problem = composed("chunk", write_drives(tmp_path, 1, 114),
                       tmp_path / "copies")
    shown, measures = train(problem, tmp_path, "trainer.epochs=2")
    assert "学習用の 108 件のうち 16 件を検証用に使います." in shown
    assert measures["ずれ"] > 0


@pytest.mark.parametrize("past", ["2..0 行前", ""])
def test_ends_of_the_run_are_predicted(
    past: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習した後に, 回の始めの 1 行だけや, 終わりの 1 行だけを渡しても計算できる.
    前の行も使う式では, 足りない行に, 学習と同じく端の行の値を使う
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    path = write_drives(tmp_path)
    problem = ended(tmp_path, monkeypatch, path, past=past)
    train(problem, tmp_path, "trainer.epochs=2")

    [bundle] = (tmp_path / "project/outputs/compose").glob("*/*/inference/1")
    run = pd.read_csv(path).iloc[:40].drop(columns="力")
    whole = inference.predict(bundle, run)
    assert whole["status"].eq("ok").all()
    names = [name for name in whole if name.startswith("先の 5 回分の力")]
    values = whole[names].to_numpy()
    assert values.shape == (40, 5)
    first, last = (inference.predict(bundle, part)[names].to_numpy()
                   for part in (run.iloc[:1], run.iloc[-1:]))
    assert first == pytest.approx(values[:1], abs=1e-5)

    # 終わりの 1 行だけなら, その行がずっと続いていたときの値になる
    still = pd.concat([run.iloc[-1:]] * 3)
    alone = inference.predict(bundle, still)[names].to_numpy()
    assert last == pytest.approx(alone[-1:], abs=1e-5)
    assert (last == pytest.approx(values[-1:], abs=1e-5)) == (not past)
