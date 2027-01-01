"""
学習するモデルが立体を丸ごと計算する課題で, 1 回に渡す件数を立体の大きさから決めるこ
とを確認するテスト
"""
import math
from pathlib import Path

import pytest

from ml_quest import attach_data
from ml_quest.compose_length import BATCH_SIZE
from ml_quest.compose_photos import AMOUNTS, KEPT_ITEMS, QUICK, VOLUME_SIDE
from shared import exported_config
from test_compose_photos import refitted
from test_folder_pairs import started, write_arrays, written

# 同じ大きさの立体を出す課題と, 立体から数だけを出す課題
MAPS = ("F: モデル array -> array と同じ", "差: mse(F(array), array)")
NUMBERS = ("E: モデル array -> 2", "差: mean((E(array) - mean(array))^2)")


def volume_problem(root: Path, texts: tuple, size: tuple) -> dict:
    """
    小さい立体を入れて, 1 件の大きさの記録だけを変えた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        立体を書く場所
    texts: tuple
        式で使うものと小さくするもの
    size: tuple
        奥行きと高さと幅

    Returns
    ----------
    problem: dict
        問題の設定
    """
    write_arrays(root, "data", (3, 8, 8, 8))
    problem = attach_data(started(), str(root / "data"))
    problem["data"]["shapes"]["array"]["shape"] = [3, *size]
    problem = written(problem, texts)

    return problem


@pytest.mark.parametrize("texts, size, few", [
    # 小さい立体の件数は変わらない
    (MAPS, (8, 8, 8), False), (MAPS, (32, 32, 32), True),
    (MAPS, (8, 64, 64), True), (MAPS, (64, 64, 64), True),
    # 数だけを出すモデルは軽い
    (NUMBERS, (32, 32, 32), False), (NUMBERS, (64, 64, 64), True)
])
def test_count_follows_volume_size(
    texts: tuple, size: tuple, few: bool, tmp_path: Path
) -> None:
    """
    大きい立体ほど件数を少なくし, 理由を手順の文で伝える
    """
    limits = QUICK if texts is MAPS else AMOUNTS
    count = max(
        limits[3, texts is MAPS] // math.prod(size), KEPT_ITEMS
    ) if few else BATCH_SIZE
    config, told = exported_config(
        volume_problem(tmp_path, texts, size), tmp_path
    )
    assert config["data"]["batch_size"] == count

    # 大きい立体では, 学習の始めに, 書き出した大きさから件数を決め直す
    room = AMOUNTS[3, texts is MAPS]
    assert config["data"].get("batch_room") == (
        {"array": room} if max(size) >= VOLUME_SIDE else None
    )
    assert config["data"].get("batch_light") == (
        {"array": QUICK[3, True]} if texts is MAPS and (
            max(size) >= VOLUME_SIDE
        ) else None
    )
    model = texts[0][0]
    assert (f"モデル {model} が丸ごと計算する 1 件が大きいので、1 回に渡す件数は、"
            f"{count} 件にしてあります" in told) is few
    assert "画像を小さくする" not in told


def test_models_of_both_kinds_use_the_smaller_count(tmp_path: Path) -> None:
    """
    立体を出すモデルと数だけを出すモデルがあれば, 少ない方に合わせる
    """
    both = tuple("\n".join(pair) for pair in zip(MAPS, (
        NUMBERS[0], NUMBERS[1].replace("差:", "平均の差:")
    )))
    problem = volume_problem(tmp_path, both, (32, 32, 32))
    config, _ = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == QUICK[3, True] // 32 ** 3


@pytest.mark.parametrize("size, count", [
    (32, 4), (16, 32), (8, BATCH_SIZE), (48, 2), (64, 2), (80, 1)
])
def test_changed_volumes_keep_the_time(
    size: int, count: int, tmp_path: Path
) -> None:
    """
    データの分析で立体の大きさを変えたら, 学習の始めに, 書き出すときと同じ決め方で件
    数を決め直す
    """
    config, _ = exported_config(
        volume_problem(tmp_path, MAPS, (24, 24, 24)), tmp_path
    )
    assert config["data"]["batch_size"] == 9
    assert refitted(tmp_path, config, {"array": (3, *[size] * 3)}) == count


@pytest.mark.parametrize("size, count", [
    # 書き出したときの大きさのまま, 半分に縮めたとき, 大きくしたとき
    (64, 4), (32, 4), (128, 1)
])
def test_written_sizes_hold_the_count(
    size: int, count: int, tmp_path: Path
) -> None:
    """
    大きい立体を見るモデルと, 数で書いた大きさの立体を作るモデルがあれば, データの立
    体を縮めても, 立体を作るモデルのメモリが足りなくなる件数まで増やさない
    """
    problem = volume_problem(tmp_path, (
        "z = noise(array[:, :1, 0, 0, 0] * ones(1, 8))\n"
        "G: モデル z -> 3 x 32 x 32 x 32\nE: モデル array -> 2",
        "大きさ: mean(G(z)^2)\n差: mean((E(array) - mean(array))^2)"
    ), (64, 64, 64))
    config, _ = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == 4
    assert refitted(tmp_path, config, {"array": (3, *[size] * 3)}) == count


@pytest.mark.parametrize("sides, count", [
    # 書き出したときのまま, 入力だけを縮めたとき, 正解も縮めたとき
    ((64, 32), 4), ((32, 32), 4), ((32, 16), 32)
])
def test_each_volume_has_its_own_room(
    sides: tuple, count: int, tmp_path: Path
) -> None:
    """
    大きさの違う立体が 2 つあれば, それぞれの大きさから決めた, 少ない方の件数にする
    """
    texts = (f"{NUMBERS[0]}\nz = noise(array[:, :1, 0, 0, 0] * ones(1, 8))\n"
             "D: モデル z -> target と同じ",
             f"{NUMBERS[1]}\n正解との差: mse(D(z), target)")
    for name in ("input", "target"):
        write_arrays(tmp_path / "data", name, (3, 8, 8, 8))
    problem = attach_data(started(), str(tmp_path / "data"))
    for name, side in (("array", 64), ("target", 32)):
        problem["data"]["shapes"][name]["shape"] = [3, *[side] * 3]
    config, _ = exported_config(written(problem, texts), tmp_path)
    assert config["data"]["batch_size"] == 4
    assert refitted(tmp_path, config, {
        name: (3, *[side] * 3)
        for name, side in zip(("array", "target"), sides)
    }) == count
