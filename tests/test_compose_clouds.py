"""
件ごとの点の集まり (点群) を dist と chamfer で比べる課題の, 形の確認と, 確認の文
と, 点の数をそろえる下書きと, 学習の終わりまで通ることを確認するテスト
"""
import csv
from pathlib import Path
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import attach_data, check, make_project, recipe_from
from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import network_rows
from ml_quest.questions import PART
from test_compose_training import TRAINING, export_dataset
from test_folder_pairs import started, written

# 点群と, 点群ごとの数の列のあるデータの, 1 件の形
SHAPES = {"幅": [1], "高さ": [1], "points": [256, 3]}

# 幅と高さから, 点か, 点の集まりを作るモデル
ONE = "G: モデル 幅, 高さ -> 3\nc = G(幅, 高さ)\n"
MANY = "G: モデル 幅, 高さ -> {} x 3\n形 = G(幅, 高さ)\n"

# 幅と高さから箱の形の点を作る課題と, 点群を 2 つの数に縮めて戻す課題
MADE = ("G: モデル 幅, 高さ -> 48 x 3\n形 = G(幅, 高さ)",
        "近さ: chamfer(形, points)")
SQUEEZED = ("E: モデル points (32 x 3) -> 2\nG: モデル 2 -> 48 x 3\n"
            "形 = G(E(points))", "近さ: chamfer(形, points)")


def read(
    names: str, terms: str, count: Optional[int] = 256,
    uneven: Optional[list] = None
) -> Reading:
    """
    点群のデータを使う 2 つの欄を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    terms: str
        小さくするもの
    count: Optional[int] = 256
        点の数 (点群ごとに違えば None)
    uneven: Optional[list] = None
        点群ごとに違うときの, 多い 2 つの形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    shape = None if count is None else [count, 3]
    traits = {"points": {"shape": shape} if uneven is None else {
        "uneven": uneven
    }}
    reading = read_compose(
        names, terms, data={**SHAPES, "points": shape}, traits=traits
    )

    return reading


def write_clouds(root: Path, table: bool, uneven: bool = True) -> Path:
    """
    幅と高さの違う箱の面の点群を書き, 頼まれれば, 幅と高さの表も置く関数

    Parameters
    ----------
    root: Path
        フォルダ
    table: bool
        幅と高さを書いた表 (metadata.csv) を置くか
    uneven: bool = True
        点の数を点群ごとに変えるか

    Returns
    ----------
    root: Path
        渡されたフォルダ
    """
    root.mkdir()
    rng, rows = np.random.default_rng(0), []
    for index in range(48):
        width, height = rng.uniform(0.5, 1.5, 2).round(3)
        count = 40 + index % 5 if uneven else 40
        points = rng.uniform(-0.5, 0.5, (count, 3))
        points[np.arange(count), rng.integers(0, 2, count)] = 0.5
        name = f"{index:02}.xyz"
        np.savetxt(root / name, points * [width, width, height], fmt="%.4f")
        rows.append((name, width, height))
    if table:
        pd.DataFrame(rows, columns=["file_name", "幅", "高さ"]).to_csv(
            root / "metadata.csv", index=False
        )

    return root


@pytest.mark.parametrize("terms", [
    "近さ: chamfer(c, points)", "近さ: chamfer(points, c)",
    "近さ: mean(min(dist(c, points), dim=-1))",
    "近さ: mean(min(dist(points, c), dim=1))"
])
@pytest.mark.parametrize("uneven", [None, [[300, 3], [410, 3]]])
def test_one_point_per_item_is_told(
    terms: str, uneven: Optional[list]
) -> None:
    """
    1 件に 1 つの点だけの値は, 止めずに, 全ての件の点を集めた 1 つの形として比べ
    ることと, 件ごとに比べる書き方を伝える. 書き方のとおりに直すと, 文は消える
    """
    count = 256 if uneven is None else None
    reading = read(ONE, terms, count, uneven)
    assert not reading.faults and not reading.unfit
    [note] = reading.notes
    assert note.message.startswith("c (件数 x 3) は、1 件に 1 つの点だけの値です。")
    assert "全ての件の点を集めた 1 つの形として" in note.message
    fixed = "reshape(c, -1, 1, 3)"
    assert f"c を {fixed} と書きます。" in note.message
    again = read(ONE, terms.replace("c,", f"{fixed},")
                 .replace(", c)", f", {fixed})"), count, uneven)
    assert not again.faults and not again.unfit and not again.notes


@pytest.mark.parametrize(("names", "terms"), [
    # 1 つの形を求める課題と, 件ごとの点の集まり
    ("形: 求める 200 x 3", "近さ: chamfer(形, points)"),
    (MANY.format(64), "近さ: chamfer(形, points)\n広がり: mean(dist(形))"),
    # 全ての件の点を, 1 つの形とみなすつもりで書いた式
    (ONE, "近さ: chamfer(c, reshape(points, -1, 3))"),
    (ONE + "形: 求める 200 x 3", "近さ: chamfer(c, 形)")
])
def test_right_clouds_are_accepted(names: str, terms: str) -> None:
    """
    点の集まりどうしを比べる式には, 直す所も確認の文も出さない
    """
    reading = read(names, terms)
    assert not reading.faults and not reading.unfit and not reading.notes


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("形: 求める 200 x 2", "近さ: chamfer(形, points)",
     "chamfer で比べる 形 (200 x 2) と points (件数 x 256 x 3) は、点の座標の"
     "数が違います。最後の軸を、点の座標にしてください。"),
    ("a: 求める 5 x 9 x 3\nb: 求める 4 x 9 x 3", "近さ: sum(dist(a, b))",
     "dist で比べる a (5 x 9 x 3) と b (4 x 9 x 3) は、件の数が違います。形は、"
     "件 × 点の数 × 次元 の順にしてください。"),
    ("b: 求める 4", "近さ: sum(dist(b))", "行と列のある表を渡してください。"),
    ("a: 求める 5 x 3\nb: 求める 3", "近さ: chamfer(a, b)",
     "行と列のある表を渡してください。b は 1 つの並びです。")
])
def test_misfit_clouds_are_told(names: str, terms: str, words: str) -> None:
    """
    座標の数か件の数の違う点の集まりと, 点の並びでない値は, 学習の前に伝える
    """
    reading = read(names, terms)
    [fault] = [*reading.faults, *reading.unfit]
    assert words in fault.message


@pytest.mark.parametrize(("count", "terms", "told"), [
    (2048, "近さ: mean(min(dist(形, points), dim=-1))", "約 7.0 GB"),
    (2048, "近さ: chamfer(形, points)", None),
    (256, "近さ: mean(min(dist(形, points), dim=-1))", None)
])
def test_big_tables_are_told(
    count: int, terms: str, told: Optional[str]
) -> None:
    """
    点どうしの距離の表が大きい dist は, 要るメモリと減らし方を伝える. 表を持たな
    い chamfer と, 小さい表では伝えない
    """
    notes = read(MANY.format(count), terms, count).notes
    assert [told in note.message for note in notes] == [True] * bool(told)
    if told:
        assert "「点の数の統一」" in notes[0].message
        assert "chamfer は少ないメモリで計算できます。" in notes[0].message


@pytest.mark.parametrize(("texts", "count"), [(MADE, 32), (SQUEEZED, 32), (
    ("E: モデル points (40 x 3) -> 2\nG: モデル 2 -> 48 x 3",
     "近さ: chamfer(G(E(points)), points)"), 40
)])
def test_uneven_clouds_are_evened(
    tmp_path: Path, texts: tuple, count: int
) -> None:
    """
    点の数が点群ごとに違えば, そろえる手順がレシピの下書きに入る. 数は, モデルの
    行に書いた数か, 同じ点を重ねずに済む数になる. そろっていれば入れない
    """
    source = write_clouds(tmp_path / "data", texts is MADE)
    problem = written(attach_data(started(), str(source)), texts)
    assert not [item for item in check(problem) if item["level"] == "error"
                and item["id"].startswith(f"{PART}.compose")]
    start = recipe_from(problem)
    assert start["recipe"]["item_steps"] == [
        {"op": "sample_points", "points": count}
    ]
    assert f"「点の数の統一」で {count} 点にそろえる手順を、書き出しの手順の下書" in (
        "".join(start["notes"])
    )

    source = write_clouds(tmp_path / "same", texts is MADE, uneven=False)
    problem = written(attach_data(started(), str(source)), MADE if (
        texts is MADE
    ) else ("G: モデル 2 -> 48 x 3\nE: モデル points -> 2",
            "近さ: chamfer(G(E(points)), points)"))
    start = recipe_from(problem)
    assert "item_steps" not in start["recipe"]


@pytest.mark.parametrize(("names", "terms", "kinds"), [
    # 作る所, 動かした所, 座標の列だけを比べる所, 2 つの出すもののうちの 1 つ
    ("G: モデル 幅, 高さ -> 48 x 3\n形 = G(幅, 高さ)", "近さ: chamfer(形, points)",
     {"G": [None, None, "points"]}),
    ("G: モデル 幅 -> 48 x 3\n中心: 求める 3", "近さ: chamfer(points, G(幅) + 中心)",
     {"G": [None, "points"]}),
    ("G: モデル 幅 -> 48 x 6", "近さ: chamfer(G(幅)[:, :, 0:3], points)",
     {"G": [None, "points"]}),
    ("G: モデル 幅 -> 波 (48 x 3), 形 (24 x 3)",
     "近さ: chamfer(G(幅)[1], points)\n波: mean(G(幅)[0]^2)",
     {"G": [None, None, "points"]}),
    ("G: モデル 幅 -> 形 (48 x 3), 波 (24 x 3)",
     "近さ: chamfer(形, points)\n小さく: mean(波^2)",
     {"G": [None, "points", None]}),
    # 点群のデータを受け取る所
    ("E: モデル points -> 2\nG: モデル 2 -> 48 x 3",
     "近さ: chamfer(G(E(points)), points)",
     {"E": ["points", None], "G": [None, "points"]}),
    # 書いた種類と, 1 点ずつ比べる値は変えない
    ("G: モデル 幅 -> 時系列 48 x 3", "近さ: chamfer(G(幅), points)",
     {"G": [None, "series"]}),
    ("G: モデル 幅 -> 40 x 3", "近さ: mse(G(幅), points)", {"G": [None, None]})
])
def test_clouds_have_their_kind(
    tmp_path: Path, names: str, terms: str, kinds: dict
) -> None:
    """
    点群のデータと, chamfer で比べる値は, 順番の無い点の集まりとして, モデルの形に
    種類が付く. 付かないと, 点の番号を時刻とみなすモデルになる
    """
    source = write_clouds(tmp_path / "data", True, uneven=False)
    problem = written(attach_data(started(), str(source)), (names, terms))
    reading = read_composed(problem)
    assert not reading.faults
    rows = network_rows(problem, reading)
    assert {name: [port.get("kind") for part in ("inputs", "outputs")
                   for port in row[part].values()]
            for name, row in rows.items()} == kinds


@pytest.mark.parametrize("texts", [MADE, SQUEEZED], ids=["made", "squeezed"])
def test_train_with_clouds(tmp_path: Path, texts: tuple) -> None:
    """
    件ごとの点群を chamfer で比べる学習が, 書き出したまま終わりまで通り, 点のずれ
    が, 全ての件で同じ形を答えたときより小さくなる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    source = write_clouds(tmp_path / "data", texts is MADE)
    problem = written(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies")
    ), texts)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=40", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [history] = (project / "outputs/compose").glob("*/*/history.csv")
    with open(history, encoding="utf-8", newline="") as file:
        losses = [float(row[1]) for row in list(csv.reader(file))[1:]]
    assert losses[-1] < losses[0] * 0.5
