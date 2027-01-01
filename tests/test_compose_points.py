"""
範囲の座標からモデルが画像や立体を作る課題で, 1 回に引く点の数を, 作るものの大きさか
ら決めることを確認するテスト
"""
from pathlib import Path

import pytest

from composed import FORMULAS, composed
from ml_quest.compose_photos import AMOUNTS, CHECK_TIMES, POINTS, QUICK
from shared import exported_config
from test_compose_volumes import MAPS, volume_problem

# 2 つの座標から立体を作る課題と, 点ごとに数だけを答える, 方程式を満たす課題
SOLID = ("a, b: -1..1\nG: モデル a, b -> 立体 1 x 24 x 24 x 24",
         "差: mean((G(a, b) - 0.5)^2)")
FIELD = ("x, t: 0..1\nu: モデル x, t -> 1", "方程式: d(u, t) = d(u, x, x)")


def lines_of(*parts: tuple) -> tuple:
    """
    課題の行をつないで, 1 つの課題にする関数

    Parameters
    ----------
    parts: tuple
        課題ごとの, 式で使うものと小さくするもの

    Returns
    ----------
    texts: tuple
        つないだ行
    """
    texts = tuple("\n".join(rows) for rows in zip(*parts))

    return texts


@pytest.mark.parametrize("texts, axes, size", [
    (SOLID, 3, 24 ** 3),
    (("a, b: -1..1\nG: モデル a, b -> 画像 1 x 64 x 64",
      "差: mean((G(a, b) - 0.5)^2)"), 2, 64 ** 2),
    (("a: 100..400\nG: モデル a -> 音 1 x 44100", "差: mean(G(a)^2)"),
     1, 44_100),
    # 座標を, 途中の量とほかのモデルにはさんで渡す
    (("a, b: -1..1\n条件 = cat(a, b, dim=1)\nH: モデル 2 -> 4\n"
      "G: モデル 4 -> 立体 1 x 24 x 24 x 24\n形 = G(H(条件))",
      "差: mean((形 - 0.5)^2)"), 3, 24 ** 3),
    # 作ったものを見て数を答えるモデルよりも, 作るモデルの方が重い
    ((f"{SOLID[0]}\nE: モデル 1 x 24 x 24 x 24 -> 2",
      f"{SOLID[1]}\n戻す: mean((E(G(a, b)) - cat(a, b, dim=1))^2)"),
     3, 24 ** 3),
    # 点ごとに数だけを答えるモデルもあれば, 少ない方に合わせる
    (lines_of(FIELD, SOLID), 3, 24 ** 3)
])
def test_points_follow_what_is_made(
    texts: tuple, axes: int, size: int, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    点ごとに大きいものを作るモデルでは, 学習と検証の点の数を減らし, 理由を伝える
    """
    most = QUICK.get((axes, True), AMOUNTS[axes, True])
    count, checks = most // size, most * CHECK_TIMES[axes] // size
    monkeypatch.setitem(FORMULAS, "作る", (*texts, "", ""))
    config, told = exported_config(composed("作る"), tmp_path)
    assert config["compose"]["points"] == count < POINTS
    assert config["compose"]["check_points"] == checks
    assert ("モデル G が丸ごと計算する 1 件が大きいので、範囲から 1 回に引く点の数は"
            f"、学習では {count} 点、検証とテストでは {checks} 点にしてあります。"
            ) in told


@pytest.mark.parametrize("texts", [
    FIELD,
    # 小さい画像
    ("a, b: -1..1\nG: モデル a, b -> 画像 1 x 16 x 16",
     "差: mean((G(a, b) - 0.5)^2)"),
    # 立体を作るモデルに渡すのは, 範囲の座標ではなく乱数
    lines_of(FIELD, ("G: モデル 4 -> 立体 1 x 24 x 24 x 24",
                     "大きさ: mean(G(normal(2, 4))^2)"))
])
def test_other_points_are_kept(
    texts: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    範囲の座標から大きいものを作らない課題では, 点の数を変えない
    """
    monkeypatch.setitem(FORMULAS, "解く", (*texts, "", ""))
    config, told = exported_config(composed("解く"), tmp_path)
    assert config["compose"]["points"] == POINTS
    assert "check_points" not in config["compose"]
    assert "1 回に引く点の数" not in told


def test_data_and_points_are_counted_apart(tmp_path: Path) -> None:
    """
    データの立体を計算するモデルがあっても, 数だけを答える点の数は減らさない
    """
    problem = volume_problem(tmp_path, lines_of(FIELD, MAPS), (32, 32, 32))
    config, told = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == QUICK[3, True] // 32 ** 3
    assert config["compose"]["points"] == POINTS
    assert "1 回に引く点の数" not in told
