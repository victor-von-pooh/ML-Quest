"""
学習するモデルが立体を丸ごと計算する課題で, 1 回に渡す件数を立体の大きさから決めるこ
とを確認するテスト
"""
import math
from pathlib import Path

import pytest

from ml_quest import attach_data
from ml_quest.compose_photos import AMOUNTS, VOLUME_SIDE
from ml_quest.compose_skeleton import BATCH_SIZE
from test_compose_photos import exported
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
    (MAPS, (8, 64, 64), True),
    # 上限を 1 件で超える立体でも, 1 件は渡す
    (MAPS, (128, 128, 128), True),
    # 数だけを出すモデルは軽い
    (NUMBERS, (32, 32, 32), False), (NUMBERS, (64, 64, 64), True)
])
def test_count_follows_volume_size(
    texts: tuple, size: tuple, few: bool, tmp_path: Path
) -> None:
    """
    大きい立体ほど件数を少なくし, 理由を手順の文で伝える
    """
    count = max(AMOUNTS[3, texts is MAPS] // math.prod(size), 1) if few else (
        BATCH_SIZE
    )
    config, told = exported(volume_problem(tmp_path, texts, size), tmp_path)
    assert config["data"]["batch_size"] == count

    # 大きい立体では, 学習の始めに, 書き出した大きさから件数を決め直す
    room = AMOUNTS[3, texts is MAPS]
    assert config["data"].get("batch_room") == (
        room if max(size) >= VOLUME_SIDE else None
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
    config, _ = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == AMOUNTS[3, True] // 32 ** 3
