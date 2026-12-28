"""
式で組み立てる役割の, 動きを 1 行ずつだけで確かめていて, 1 歩で障害物を飛び越え
ても気付けない式に, 行と行の間も見る書き方を伝えることを確認するテスト
"""

import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

import numpy as np
import pytest

from composed import FORMULAS, composed
from ml_quest import make_project
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_samples import (
    PATH_MEASURE_SAMPLES, PATH_NAME_SAMPLES, PATH_TERM_SAMPLES,
    PATH_USE_SAMPLES
)
from test_compose_training import TRAINING

# 柱を避けて進む道と, その道が時刻の順に並ぶと分かる式, 1 歩の大きさの上限
PATH = "柱: [[1, 0], [2, 0.1]]\np: 求める 8 x 2, -1..5\n"
LENGTH = "道のり: sum(diff(p, dim=0)^2)\n"
LIMIT = "歩幅: norm(diff(p, dim=0), dim=1) <= 0.5\n"

# 繰り返しで進める台車
CART = (
    "柱: [[1, 0]]\n力: 求める 40 x 2, -2..2\nx: 40 回, 始め [0, 0], 次 x + 0.1 *"
    " v\nv: 40 回, 始め [0, 0], 次 v + 0.1 * 力[step]\n"
)

# 2 つの関節の腕
ARM = """球: [[1.3, 1.1]]
q: 求める 40 x 2, -3..3
肘 = stack(cos(q[:, 0]), sin(q[:, 0]), dim=1)
手 = 肘 + stack(cos(q[:, 0] + q[:, 1]), sin(q[:, 0] + q[:, 1]), dim=1)
"""


# 障害物を避ける道を求める見本を写した, 4 つの欄の答え
SAMPLES = tuple("\n".join(row["write"] for row in rows) for rows in (
    PATH_NAME_SAMPLES, PATH_TERM_SAMPLES, PATH_MEASURE_SAMPLES,
    PATH_USE_SAMPLES
))


def noted(
    names: str, terms: str, measures: Optional[str] = None
) -> list[str]:
    """
    行と行の間を見ていないことを伝える文を並べる関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え

    Returns
    ----------
    texts: list[str]
        確認を求める文 (無ければ空)
    """
    reading = read_compose(names, terms, measures)
    assert [fault.sentence for fault in reading.faults] == []
    texts = [note.sentence for note in reading.notes
             if "1 行ずつだけを確かめます" in note.sentence
             or "1 歩の大きさの上限" in note.sentence]

    return texts


@pytest.mark.parametrize(("names", "row", "told"), [
    (PATH, "避ける: dist(p, 柱) >= 0.25",
     "避ける: dist(between(p, 10), 柱) >= 0.25"),
    (PATH, "避ける: 0.25 <= dist(柱, p)",
     "避ける: 0.25 <= dist(柱, between(p, 10))"),
    (PATH, "避ける: min(dist(p[1:], 柱)) >= 0.25",
     "避ける: min(dist(between(p[1:], 10), 柱)) >= 0.25"),
    # 条件にせずに, 近づいた分だけ費用にする書き方
    (PATH, "避ける: 9 * sum(relu(0.3 - dist(p, 柱))^2)",
     "避ける: 9 * sum(relu(0.3 - dist(between(p, 10), 柱))^2)"),
    (PATH, "避ける: sum(exp(-dist(p, 柱)))",
     "避ける: sum(exp(-dist(between(p, 10), 柱)))"),
    # 長さ, 2 乗, 絶対値で書いた距離
    (PATH, "避ける: norm(p - 柱[0], dim=1) >= 0.25",
     "避ける: norm(between(p - 柱[0], 10), dim=1) >= 0.25"),
    (PATH, "避ける: sum((p - 柱[0])^2, dim=1) >= 0.1",
     "避ける: sum(between(p - 柱[0], 10)^2, dim=1) >= 0.1"),
    (PATH, "避ける: (p[:, 0] - 1)^2 + p[:, 1]^2 >= 0.1",
     "避ける: between(p[:, 0] - 1, 10)^2 + between(p[:, 1], 10)^2 >= 0.1"),
    # 近いほど良い距離は, 1 行ずつのまま残す
    (PATH, "避ける: sum(norm(p - 柱[1], dim=1)) + sum(relu(1 - dist(p, 柱)))",
     "避ける: sum(norm(p - 柱[1], dim=1)) + sum(relu(1 - dist(between(p, 10)"
     ", 柱)))"),
    # 繰り返しで進めた位置と, 列を並べ直した位置
    (CART, "避ける: dist(x, 柱) >= 0.25",
     "避ける: dist(between(x, 10), 柱) >= 0.25"),
    (CART + "先 = stack(x[:, 0] + 0.2, x[:, 1], dim=1)\n",
     "避ける: dist(先, 柱) >= 0.25",
     "避ける: dist(between(先, 10), 柱) >= 0.25"),
])
def test_steps_over_obstacles_are_told(
    names: str, row: str, told: str
) -> None:
    """
    1 行ずつだけを見て障害物から離す式には, 間も見る 1 行を示す. 示した行はその
    まま読めて, もう伝えない
    """
    more = LENGTH + LIMIT if names is PATH else "動き: sum(力^2)\n"
    text, = noted(names, more + row)
    assert f"「{row}」" in text
    assert f"間も確かめるなら、「{told}」と書きます" in text
    assert noted(names, more + told) == []


def test_distance_in_names_is_told_once() -> None:
    """
    途中の量で計算した距離は, その行の直し方を 1 度だけ伝える
    """
    names, goal = PATH + "近さ = dist(p, 柱)\n", LENGTH + LIMIT
    text, = noted(names, goal + "避ける: 近さ >= 0.25",
                  "一番近い所 (大きいほど良い): min(近さ)")
    assert text.startswith("3 行目「近さ = dist(p, 柱)」")
    fixed = "近さ = dist(between(p, 10), 柱)"
    assert f"「{fixed}」と書きます" in text
    assert noted(PATH + fixed, goal + "避ける: 近さ >= 0.25",
                 "一番近い所 (大きいほど良い): min(近さ)") == []


def test_other_notes_stay() -> None:
    """
    ほかの確認を求める行があっても, 消さずに並べて伝える
    """
    terms = "まっすぐ: x[:, 1] = 0\n避ける: dist(x, 柱) >= 0.25"
    notes = read_compose(CART, terms).notes
    assert [note.line for note in notes] == [1, 2]
    assert "全ての時刻で" in notes[0].sentence
    assert "between(x, 10)" in notes[1].sentence


@pytest.mark.parametrize(("moved", "name"), [
    ("角度の動き", "q"), ("手先の動き", "手")
])
def test_joints_are_divided_before_the_hand(moved: str, name: str) -> None:
    """
    関節の角度から計算した手先は, 角度の方を先に分ける (手先の点を直線で結ぶと,
    腕の本当の動きと違う). 条件と確認に使う値の両方にあっても, 1 度だけ伝える
    """
    goal = (f"{moved}: sum(diff({name}, dim=0)^2)\n避ける: dist(手, 球) >= 0.3\n"
            "歩幅: norm(diff(q, dim=0), dim=1) <= 0.3")
    depth = "ぶつかった深さ (小さいほど良い): max(relu(0.3 - dist(手, 球)))"
    text, = noted(ARM, goal, depth)
    assert "「細かいq = between(q, 10)」の行を足し、肘、手 の中の q を 細かいq" in (
        text
    )
    lines = ARM.splitlines()
    fixed = [*lines[:2], "細かいq = between(q, 10)",
             *(line.replace("q[", "細かいq[") for line in lines[2:])]
    assert noted("\n".join(fixed), goal, depth) == []


@pytest.mark.parametrize(("measure", "found"), [
    ("近さ (大きいほど良い): min(dist(p, 柱))", True),
    ("近さ: min(dist(p, 柱))", True),
    ("深さ (小さいほど良い): max(relu(0.3 - dist(p, 柱)))", True),
    ("離れていた割合 (大きいほど良い): mean(dist(p, 柱) > 0.3)", True),
    ("近づいた割合 (小さいほど良い): mean(dist(p, 柱) < 0.3)", True),
    # 近いほど良い値と, 値を見るだけの平均
    ("柱までの遠さ (小さいほど良い): max(dist(p, 柱))", False),
    ("距離の平均: mean(dist(p, 柱))", False),
])
def test_measures_are_told(measure: str, found: bool) -> None:
    """
    確認に使う値では, 離れているほど良い値だけに伝える
    """
    assert bool(noted(PATH, LENGTH, measure)) is found


@pytest.mark.parametrize(("names", "terms"), [
    # 着く先, 進む速さ, 行の順に意味の無い点の並び
    (PATH, LENGTH + "着く: norm(p[-1] - 柱[1]) <= 0.1"),
    (PATH, LENGTH + "離れた所で止まる: norm(p[-1] - 柱[1]) >= 0.5"),
    (PATH, LENGTH + "近くを通る: sum(norm(p - 柱[1], dim=1))"),
    (PATH, LENGTH + "進む: norm(diff(p, dim=0), dim=1) >= 0.1"),
    (PATH, LENGTH + "進む: norm(p[1:] - p[:-1], dim=1) >= 0.1"),
    (PATH, "離す: dist(p) >= 1\n端: dist(p, 柱) >= 0.5"),
    # 直線の壁は, 行と行の間も離れている
    (PATH, LENGTH + "壁: p[:, 1] >= -0.5"),
    # 初めから細かい点を取り出している
    (PATH + "番号 = einsum('i,j->ij', ones(2), linspace(0, 7, 71))\n道 = trans"
     "pose(resample(transpose(p), reshape(番号, 2, 71, 1)))",
     LENGTH + "避ける: dist(道, 柱) >= 0.25"),
])
def test_other_formulas_are_not_told(names: str, terms: str) -> None:
    """
    1 歩で飛び越える心配の無い式には伝えない
    """
    assert noted(names, terms) == []


def test_examples_are_not_told() -> None:
    """
    障害物を避けない課題の例と, 避ける道を求める見本には伝えない
    """
    assert noted(*SAMPLES[:3]) == []
    for name, texts in FORMULAS.items():
        reading = read_compose(**dict(zip(FIELDS, texts)))
        assert "1 行ずつだけ" not in str(reading.notes), name


def test_rows_of_other_length_get_words() -> None:
    """
    時刻ごとに違う半径と比べる式は, 道だけを分けると行の数が合わなくなるので, 比
    べる値も分けることを伝える
    """
    names = PATH + "半径 = reshape(0.2 + 0.01 * arange(8), 8, 1)\n"
    text, = noted(names, LENGTH + LIMIT + "避ける: dist(p, 柱) >= 半径")
    assert "「細かいp = between(p, 10)」の行を足し" in text
    assert "比べる値も 1 行ずつ違うので" in text
    fixed = "避ける: dist(between(p, 10), 柱) >= between(半径, 10)"
    assert noted(names, LENGTH + LIMIT + fixed) == []


def test_large_steps_are_told() -> None:
    """
    1 歩の大きさの上限が無ければ, 等分した点の間で飛び越えられることも伝える.
    上限を書き足せば伝えない
    """
    apart, wide = "避ける: dist({0}, 柱) >= 0.25", "between(p, 10)"
    row = LIMIT.strip()
    for more in (LENGTH, "速さ: sum((p[1:] - p[:-1])^2)\n"):
        first, = noted(PATH, more + apart.format("p"))
        second, = noted(PATH, more + apart.format(wide))
        assert "1 行ずつだけを確かめます" in first and f"「{row}」" in first
        assert "等分した点を確かめます" in second and f"「{row}」" in second
        assert noted(PATH, more + row + "\n" + apart.format(wide)) == []

    # 途中の量に書いた速さの上限と, 1 つの数が並ぶ動き
    names = PATH + "v = diff(p, dim=0) / 0.1\n"
    limited = LENGTH + "速さ: norm(v, dim=1) <= 5\n" + apart.format(wide)
    assert noted(names, limited) == []
    text, = noted("h: 求める 9, 0..5", "動き: sum(diff(h)^2)\n高さ: abs(between("
                  "h, 10) - 2) >= 0.3")
    assert "「歩幅: abs(diff(h)) <= 0.5」" in text


def test_summed_speed_is_divided_as_position() -> None:
    """
    速さを足していった位置は, 位置の方を分ける
    """
    names = "柱: [[1, 0]]\nv: 求める 9 x 2\nx = 0.1 * cumsum(v, dim=0)\n"
    text, = noted(names, "滑らかさ: sum(diff(v, dim=0)^2)\n避ける: dist(x, 柱) >="
                  " 0.3\n歩幅: norm(diff(x, dim=0), dim=1) <= 0.5")
    assert "「避ける: dist(between(x, 10), 柱) >= 0.3」と書きます" in text


def test_path_samples_avoid_the_pillars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    見本の課題を学習まで通すと, 時刻と時刻の間も, 柱から離れた道になる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    monkeypatch.setitem(FORMULAS, "path", SAMPLES)
    project = tmp_path / "project"
    make_project(composed("path"), project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    path = np.array(json.loads(
        (run / "solution.json").read_text(encoding="utf-8")
    )["道"])

    # 時刻と時刻の間を, 式の 10 等分より細かい 100 等分で測る
    share = np.linspace(0, 1, 101)[:, None, None]
    every = (path[:-1] * (1 - share) + path[1:] * share).reshape(-1, 1, 2)
    pillars = np.array([[1, 1.2], [2, 1.6]])
    assert np.linalg.norm(every - pillars, axis=2).min() > 0.48
    assert np.allclose(path[[0, -1]], [[0, 0], [3, 3]], atol=0.02)
