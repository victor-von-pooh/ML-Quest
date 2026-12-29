"""
学習するモデルが細かい格子の配列を丸ごと計算する課題で, 書き出しの手順の下書きに格子
を粗くする手順を入れることと, 粗くすると値の意味が変わる課題では入れずに直し方を伝え
ることを確認するテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from ml_quest import attach_data, next_steps, recipe_from
from ml_quest.compose_grids import LEAST_POINTS, coarse_cells
from ml_quest.compose_photos import AMOUNTS
from test_compose_photos import exported, refitted
from test_folder_pairs import (
    started, write_arrays, write_pictures, written
)

# 同じ格子の配列を出す課題と, 正解の配列と比べる課題
SAME = "F: モデル array -> array と同じ"
PLAIN = (SAME, "差: mse(F(array), array)")
PAIRED = ("F: モデル array -> target と同じ", "差: mse(F(array), target)")

# 細かい立体
FINE = (128, 128, 128)


@pytest.fixture(autouse=True)
def fixed_amounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    1 回に渡す量の上限を, 測り直して変わってもテストの割合が変わらないように決める
    フィクスチャ

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        上限を差し替えるフィクスチャ

    Returns
    ----------
    None
    """
    monkeypatch.setitem(AMOUNTS, (2, True), 768 * 512)
    monkeypatch.setitem(AMOUNTS, (3, True), 2 * 64 ** 3)


def grid_problem(
    root: Path, texts: tuple, size: tuple = FINE,
    target: Optional[tuple] = None
) -> dict:
    """
    小さい配列を入れて, 1 件の大きさの記録だけを変えた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        配列を書く場所
    texts: tuple
        式で使うものと小さくするもの
    size: tuple = FINE
        軸ごとの点の数
    target: Optional[tuple] = None
        正解の軸ごとの点の数 (None なら正解の配列を入れない)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    small = (3, *(8 for _ in size))
    if target is None:
        write_arrays(root, "data", small)
    else:
        write_arrays(root / "data", "input", small)
        write_arrays(root / "data", "target", small)
    problem = attach_data(started(), str(root / "data"))
    shapes = problem["data"]["shapes"]
    shapes["array"]["shape"] = [3, *size]
    if target is not None:
        shapes["target"]["shape"] = [3, *target]

    return written(problem, texts)


def drafted(problem: dict) -> tuple[list, str]:
    """
    書き出しの手順の下書きと, 案内の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    steps: list
        1 件ごとの前処理
    told: str
        案内の文
    """
    start = recipe_from(problem)

    return start["recipe"].get("item_steps", []), "".join(start["notes"])


@pytest.mark.parametrize("size, cells, after, count", [
    (FINE, 2, "64 x 64 x 64", 2), ((100, 100, 100), 2, "50 x 50 x 50", 4),
    # 奥行きの短い立体では, 縦と横だけを粗くする
    ((16, 512, 512), [1, 4, 4], "16 x 128 x 128", 2),
    ((1024, 1024), 3, "341 x 341", 3),
    # 1 回に 2 件を渡せる格子は, そのまま使う
    ((64, 64, 64), None, "", 2), ((256, 256), None, "", 6)
])
def test_fine_grids_are_drafted_coarse(
    size: tuple, cells: Any, after: str, count: int, tmp_path: Path
) -> None:
    """
    細かい格子は粗くする手順を下書きに入れ, 粗くした後の大きさから件数を決める
    """
    problem = grid_problem(tmp_path, PLAIN, size)
    steps, told = drafted(problem)
    assert steps == ([] if cells is None else [
        {"op": "coarsen_array", "cells": cells}
    ])
    assert ("「格子を粗くする」" in told) is (cells is not None)
    assert f"で {after} にする手順を入れてあります" in told or cells is None
    config, _ = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == count

    # 書き出しの手順の画面と同じ文を, 次にすることでも伝える
    data = next(step["text"] for step in next_steps(problem)
                if step["stage"] == "data")
    assert ("「格子を粗くする」" in data) is (cells is not None)


def test_note_tells_spacing_and_answer(tmp_path: Path) -> None:
    """
    間隔が何倍になるかと, 正解と答えも粗い格子になることを伝える
    """
    _, told = drafted(grid_problem(tmp_path, PAIRED, target=FINE))
    for text in ("どの軸も 2 点を 1 点にまとめる",
                 "隣の点との間隔はどの軸も 2 倍になります",
                 "間隔の列を使っているなら、それに合わせて直してください",
                 "正解も同じ割合で粗くします。",
                 "学習した後の答えも、この粗い格子で出ます。",
                 "メモリに余裕のある PC や GPU で学習するとき",
                 "1 件ごとの前処理の「1 つにまとめる点の数」を小さくするか、手順"
                 "を外してください"):
        assert text in told
    _, told = drafted(grid_problem(tmp_path / "flat", PLAIN, (16, 512, 512)))
    assert "間隔は軸ごとに 1、4、4 倍になります" in told and "正解も" not in told


@pytest.mark.parametrize("names, terms", [
    # チャンネルを選ぶ, チャンネルだけを合計する, 合計どうしの割合
    (SAME, "差: mse(F(array)[:, 0], array[:, 0])"),
    (SAME, "差: mse(F(array)[:, 0:2, :, :, :], array[:, 0:2])"),
    (SAME + "\n速さ = sqrt(sum(array^2, dim=1))",
     "差: mse(norm(F(array), dim=1), 速さ)"),
    (SAME, "差: sum((F(array) - array)^2) / sum(array^2)"),
    (SAME, "差: norm(F(array) - array) / sqrt(sum(array^2) + 1e-8)"),
    (SAME, "差: mean((sum(F(array), dim=-1) / sum(array, dim=-1) - 1)^2)"),
    (SAME, "割合: (sum(sigmoid(F(array))) / count(array > 0) - 1)^2"),
    # 格子に関わらない数を, 列の 2 乗の合計で割る
    (SAME + "\nw: 求める 3", PLAIN[1] + "\n割合: (sum(w) / sum(w^2) - 1)^2"),
    # 途中の小さい形を数で書いたモデル
    ("E: モデル array -> 8 x 16 x 16 x 16\n"
     "D: モデル 8 x 16 x 16 x 16 -> array と同じ",
     "差: mse(D(E(array)), array)")
])
def test_formulas_free_of_the_grid_are_drafted(
    names: str, terms: str, tmp_path: Path
) -> None:
    """
    格子の細かさが変わっても同じ意味の式なら, 手順を下書きに入れる
    """
    problem = grid_problem(tmp_path, (names, terms))
    assert drafted(problem)[0] == [{"op": "coarsen_array", "cells": 2}]


@pytest.mark.parametrize("names, terms, row", [
    # 隣の点との差. 間隔を数で書いた式と, 途中の量に分けた式
    (SAME, "残差: mean((roll(F(array), -1) - roll(F(array), 1))^2) / 0.02^2",
     "残差"),
    (SAME + "\n傾き = diff(F(array)) / 0.01", "差: mean(傾き^2)", "傾き"),
    (SAME, "傾き: mean((F(array)[:, :, 1:] - F(array)[:, :, :-1])^2)",
     "傾き"),
    # 点の体積を掛けた合計
    (SAME, "総量: (sum(F(array)) * 0.01^3 - 1)^2", "総量"),
    # 格子の合計を, 点の数で変わらない合計で割るか, 混ぜた合計で割る式
    (SAME + "\nw: 求める 3",
     "割合: (sum(F(array)) / sum(w^2) - 2)^2", "割合"),
    (SAME + "\nw: 求める 3",
     "割合: (sum(F(array)) / (sum(array) + sum(w)) - 2)^2", "割合"),
    # 点の数への比例の仕方が違う合計と, まとめる軸が違う合計で割る式
    (SAME, "割合: (sum(F(array)) / norm(array) - 2)^2", "割合"),
    (SAME, "割合: (sum(F(array)) / sum(mean(array, dim=-1)) - 2)^2",
     "割合"),
    # 格子の大きさを数で書いたモデルと, 決まった点の数の先までを見るモデル
    ("F: モデル array -> 3 x 128 x 128 x 128", PLAIN[1], "F"),
    (SAME + ", 2 マス先まで", PLAIN[1], "F")
])
def test_formulas_tied_to_the_grid_are_told(
    names: str, terms: str, row: str, tmp_path: Path
) -> None:
    """
    格子の細かさで値の意味が変わる式では, 手順を入れず, どの行をどう直すかを伝える
    """
    problem = grid_problem(tmp_path, (names, terms))
    steps, told = drafted(problem)
    assert steps == []
    for text in ("格子が 128 x 128 x 128 と細かく",
                 f"粗くすると「{row}」の行の値の意味が変わる",
                 "隣の点との間隔はどの軸も 2 倍になるので",
                 "間隔がデータの列なら、式の中でその列に掛けます",
                 "「1 つにまとめる点の数」に 2 と書いてください"):
        assert text in told

    # 粗くしないので, 上限を 1 件で超えても, 1 件は渡す
    config, _ = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == 1


def test_other_grids_are_told(tmp_path: Path) -> None:
    """
    入力と正解の格子が違う課題と, 端がつながる割り切れない格子では, 手順を入れない理由
    と直し方を伝える
    """
    steps, told = drafted(grid_problem(
        tmp_path / "other", PAIRED, target=(64, 64, 64)
    ))
    assert steps == [] and "入力と正解の格子が違うので" in told
    assert "「正解で 1 つにまとめる点の数」の両方を書いてください" in told

    joined = (SAME + ", 端がつながる", PLAIN[1])
    problem = grid_problem(tmp_path / "joined", joined, (127, 127, 127))
    steps, told = drafted(problem)
    assert steps == [] and "合う数が無いので" in told
    problem = grid_problem(tmp_path / "divided", joined, (99, 99, 99))
    assert drafted(problem)[0] == [{"op": "coarsen_array", "cells": 3}]


def test_volumes_paired_with_photos_are_told(tmp_path: Path) -> None:
    """
    写真と組にした立体には手順がかからないので, 元のファイルを粗くするように伝える
    """
    write_pictures(tmp_path / "data", ("rgb", "depth"))
    write_arrays(tmp_path / "data", "volume", (1, 8, 8, 8))
    problem = attach_data(started(), str(tmp_path / "data"))
    texts = ("F: モデル image -> volume と同じ", "差: mse(F(image), volume)")
    assert "格子" not in drafted(written(problem, texts))[1]
    problem["data"]["shapes"]["volume"]["shape"] = [1, *FINE]
    steps, told = drafted(written(problem, texts))
    assert steps == []
    assert "組にした配列 (volume) にはかからない" in told
    assert "元のファイルの格子を粗くして、入れ直してください" in told


def test_written_volumes_are_left_alone(tmp_path: Path) -> None:
    """
    数で書いた大きさの立体を作るモデルだけが大きい課題では, データを粗くしても軽くなら
    ないので, 手順を入れず, 格子の案内も出さない
    """
    problem = grid_problem(tmp_path, (
        "z = noise(array[:, :1, 0, 0, 0] * ones(1, 8))\n"
        "G: モデル z -> 3 x 80 x 80 x 80\nE: モデル array -> 2",
        "大きさ: mean(G(z)^2)\n差: mean((E(array) - mean(array))^2)"
    ), (32, 32, 32))
    steps, told = drafted(problem)
    assert steps == [] and "格子" not in told


@pytest.mark.parametrize("sides, room, whole, cells", [
    ([128, 128, 128], 64 ** 3, False, [2, 2, 2]),
    # 短い軸は, 決めた点の数より少なくしない
    ([40, 400, 400], 64 ** 3, False, [2, 4, 4]),
    ([129, 129, 129], 64 ** 3, True, [3, 3, 3]),
    ([127, 127, 127], 64 ** 3, True, [])
])
def test_cells_follow_the_room(
    sides: list, room: int, whole: bool, cells: list
) -> None:
    """
    決めた大きさに収まる一番小さい割合を, 点の少ない軸を残しながら選ぶ
    """
    assert coarse_cells(sides, room, whole) == cells
    assert all(side // cell >= min(side, LEAST_POINTS)
               for side, cell in zip(sides, cells))


def test_export_coarsens_the_grid(tmp_path: Path) -> None:
    """
    下書きのとおりに書き出すと, 決めた大きさの格子になる
    """
    ml_eda = pytest.importorskip("ml_eda")
    pytest.importorskip("ml_eda.coarsen")
    (tmp_path / "data").mkdir()
    for index in range(12):
        np.save(tmp_path / f"data/{index:02}.npy",
                np.full((1, 80, 80, 80), index, dtype="float32"))
    problem = written(attach_data(started(), str(tmp_path / "data")), PLAIN)
    start = recipe_from(problem)
    load = start["load"]
    ml_eda.export_dataset(
        ml_eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {})),
        start["recipe"], tmp_path / "set"
    )
    side = ml_eda.load_dataset(tmp_path / "set").info["arrays"]["input"]
    assert side["shape"] == [1, 40, 40, 40]
    assert side["coarsened"]["shape"] == [1, 80, 80, 80]

    # 1 回に渡す件数も, 書き出した大きさから決めてある. 手順を外すと, 学習の始めに減
    # らす
    config, _ = exported(problem, tmp_path)
    count = AMOUNTS[3, True] // 40 ** 3
    assert config["data"]["batch_size"] == count
    assert refitted(tmp_path, config, {"array": (1, 40, 40, 40)}) == count
    assert refitted(tmp_path, config, {"array": (1, 80, 80, 80)}) == 1
