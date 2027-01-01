"""
学習するモデルが長い音を丸ごと計算する課題で, 1 回に渡す件数を音の長さに合わせ, 短く
するやり方を伝えることを確認するテスト
"""
from pathlib import Path
from typing import Any

import pytest

from ml_quest import attach_data, recipe_from
from ml_quest.compose_length import BATCH_SIZE
from ml_quest.compose_photos import AMOUNTS, LONG_WAVE
from shared import exported_config
from test_compose_photos import refitted
from test_folder_pairs import started, write_sounds, written

# 音から同じ長さの音を取り出す課題と, 音から 2 つの数を求める課題
PULLED = ("D: モデル audio -> low と同じ", "差: mean(abs(D(audio) - low))")
NUMBERS = ("P: モデル audio -> 2", "平均の差: mean((P(audio) - mean(low))^2)")

# 44.1 kHz の 10 分の録音の長さ
SONG = 44_100 * 600


def sound_problem(root: Path, texts: tuple, length: int) -> dict:
    """
    音の組を入れて, 1 件の長さの記録だけを長くした問題の設定を作る関数

    Parameters
    ----------
    root: Path
        音を書く場所
    texts: tuple
        式で使うものと小さくするもの
    length: int
        1 件のサンプルの数

    Returns
    ----------
    problem: dict
        問題の設定
    """
    write_sounds(root / "data")
    problem = attach_data(started(), str(root / "data"))
    for name in ("audio", "low", "high"):
        problem["data"]["shapes"][name]["shape"] = [1, length]

    return written(problem, texts)


@pytest.mark.parametrize("texts, length, count, over", [
    (PULLED, SONG, 1, True), (PULLED, 44_100 * 10, 1, False),
    (PULLED, 44_100 * 2, 5, None), (PULLED, 16_000, 27, None),
    (PULLED, 6_000, BATCH_SIZE, None),
    # 数だけを出すモデルは, 途中で小さくなるので多く渡せる
    (NUMBERS, SONG, 1, True), (NUMBERS, 44_100 * 10, 16, None),
    (NUMBERS, 44_100 * 2, BATCH_SIZE, None)
])
def test_count_fits_sound_length(
    texts: tuple, length: int, count: int, over: Any, tmp_path: Path
) -> None:
    """
    音が長いほど 1 回に渡す件数を少なくし, 4 件までになる長さなら, 短くするやり方と,
    1 件でもメモリが足りないことがあるかを伝える
    """
    problem = sound_problem(tmp_path, texts, length)
    notes = "".join(recipe_from(problem)["notes"])
    told = f"音が 1 件で {length:,} サンプルと長く、モデルが丸ごと計算するので"
    assert (told in notes) is (over is not None)
    assert ("1 件ずつ渡しても、メモリが足りないことがあります" in notes) is bool(
        over
    )
    assert "式の audio は、-1 から 1 の波形の値になります" in notes
    config, told = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == count
    assert (f"丸ごと計算する 1 件が大きいので、1 回に渡す件数は、{count} 件"
            in told) is (count < BATCH_SIZE)
    assert ("データの分析で音を短く切ると、メモリを減らせます" in told) is (
        count < 5
    )


def test_large_pictures_do_not_blame_sounds(tmp_path: Path) -> None:
    """
    件数を減らしたわけが, モデルの出す大きい画像のときは, 音が長いとは伝えない
    """
    texts = ("P: モデル audio -> 1 x 400 x 500", "大きさ: mean(P(audio)^2)")
    problem = sound_problem(tmp_path, texts, 16_000)
    config, _ = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == 1
    assert "サンプルと長く" not in "".join(recipe_from(problem)["notes"])


def test_steps_giving_pairs_are_light(tmp_path: Path) -> None:
    """
    音から 16 個の時刻の 2 つの数を出すモデルは, 音と同じ長さの値を作らないので, 数
    だけを出すモデルと同じ件数にする
    """
    texts = ("P: モデル audio -> 16 x 2",
             "平均の差: mean((P(audio) - mean(low))^2)")
    problem = sound_problem(tmp_path, texts, 44_100 * 10)
    config, _ = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == 16


@pytest.mark.parametrize("length, count", [
    # 手順を足して短くしたとき, 足さないとき, とても短くしたとき
    (44_100 * 2, 5), (SONG, 1), (800, BATCH_SIZE)
])
def test_count_follows_exported_sounds(
    length: int, count: int, tmp_path: Path
) -> None:
    """
    データの分析で音の長さを変えると, 書き出した学習のコードが, 1 回に渡す件数を決
    め直す
    """
    problem = sound_problem(tmp_path, PULLED, SONG)
    config, _ = exported_config(problem, tmp_path)
    assert config["data"]["batch_room"] == dict.fromkeys(
        ("audio", "low"), AMOUNTS[1, True]
    )
    assert refitted(
        tmp_path, config, dict.fromkeys(("audio", "low"), (1, length))
    ) == count


def test_short_sounds_keep_their_count(tmp_path: Path) -> None:
    """
    短い音の課題では, 件数を決め直す行を学習のコードに書かない
    """
    problem = sound_problem(tmp_path, PULLED, LONG_WAVE - 1)
    config, _ = exported_config(problem, tmp_path)
    assert "batch_room" not in config["data"]
    script = (tmp_path / "project/train.py").read_text("utf-8")
    assert "fit_batch" not in script
