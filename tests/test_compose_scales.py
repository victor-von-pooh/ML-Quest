"""
件ごとに大きさの大きく違う正解との差に, 件ごとの大きさで割った行を勧めることを確
かめるテスト
"""

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from test_content_shapes import messages, written

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading
from ml_quest.content_shapes import is_varied

NAMES = "F: モデル array -> target と同じ\n答え = F(array)"
SIZE = "大きさ = norm(norm(target, dim=3), dim=2)"
GAP = ("mean(norm(norm(答え - target, dim=3), dim=2) / "
       "max(大きさ, 0.1 * mean(大きさ, dim=0)))")
ITEMS = 60


def read(
    terms: str, names: str = NAMES, varied: bool = True,
    shape: tuple[int, ...] = (3, 24, 72)
) -> Reading:
    """
    正解の配列のある課題の式を読む関数

    Parameters
    ----------
    terms: str
        小さくするもの
    names: str = NAMES
        式で使うもの
    varied: bool = True
        正解の大きさが, 件ごとに大きく違うか
    shape: tuple[int, ...] = (3, 24, 72)
        正解の 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行 (直す所の無いことは確かめてある)
    """
    traits = {"array": {"shape": [1, 24, 72]}, "target": {
        "shape": [*shape], **({"varied": True} if varied else {})
    }}
    reading = read_compose(names, terms, "", {
        name: trait["shape"] for name, trait in traits.items()
    }, traits)
    assert reading.faults == []

    return reading


@pytest.mark.parametrize(("line", "size", "right"), [
    ("差: mse(答え, target)", SIZE, f"差: {GAP}"),
    ("差: mae(答え, target)", SIZE, f"差: {GAP}"),
    ("差: mean((答え - target)^2)", SIZE, f"差: {GAP}"),
    ("mean(abs(答え - target))", SIZE, GAP),
    # 重みと, 足してあるほかの式は残す
    ("差: 10 * huber(答え, target) + mean(答え^2)", SIZE,
     f"差: 10 * {GAP} + mean(答え^2)"),
    # 一部のチャンネルだけを比べる式では, その部分の大きさで割る
    ("圧: mse(答え[:, 2:3], target[:, 2:3])",
     SIZE.replace("target", "target[:, 2:3]"),
     "圧: " + GAP.replace("答え - target", "答え[:, 2:3] - target[:, 2:3]")),
    # チャンネルの軸の無い値では, 1 件の全体の大きさで割る
    ("圧: mse(答え[:, 2], target[:, 2])",
     "大きさ = norm(norm(target[:, 2], dim=2), dim=1)",
     "圧: mean(norm(norm(答え[:, 2] - target[:, 2], dim=2), dim=1) / "
     "max(大きさ, 0.1 * mean(大きさ)))")
])
def test_divided_row_is_advised(line: str, size: str, right: str) -> None:
    """
    正解との差をそのまま平均した式には, 件ごとの大きさで割った行を例に出す. 書き
    出しは止めない. 例のとおりに 2 行を書けば, 何も伝えない

    Parameters
    ----------
    line: str
        書いた式
    size: str
        「式で使うもの」に足すように勧める行
    right: str
        勧める行

    Returns
    ----------
    None
    """
    note, = read(line).notes
    assert (note.field, note.line, note.example) == ("terms", 1, right)
    assert f"「式で使うもの」に「{size}」を足し" in note.message
    assert read(right, f"{NAMES}\n{size}").notes == []


@pytest.mark.parametrize("line", [
    "差: mse(答え / 3, target / 3)", "差: mse(答え, log(target))",
    "差: mean(norm(答え - target, dim=1))", "小ささ: mean(答え^2)"
])
def test_other_formulas_stay_quiet(line: str) -> None:
    """
    大きさをそろえてから比べる式や, 正解と比べない式には, 何も伝えない
    """
    assert read(line).notes == []


def test_even_target_stays_quiet() -> None:
    """
    正解の大きさが件ごとに大きくは違わなければ, mse のままで何も伝えない
    """
    assert read("差: mse(答え, target)", varied=False).notes == []


def test_named_part_is_followed() -> None:
    """
    正解の一部に名前を付けて比べても伝える. 勧める行の名前は, 書いてある名前とも
    ほかの行に勧める名前とも重ならない
    """
    notes = read(
        "圧: mse(答え[:, 2:3], 圧力)\n速さ: mse(答え[:, :2], target[:, :2])",
        f"{NAMES}\n圧力 = target[:, 2:3]\n大きさ = mean(target)"
    ).notes
    assert ["「大きさ2 = norm(norm(圧力," in notes[0].message,
            "「大きさ3 = norm(norm(target[:, :2]," in notes[1].message,
            "大きさ3" in notes[0].message] == [True, True, False]


def sizes_of(name: str) -> np.ndarray:
    """
    件ごとの値の大きさを作る関数

    Parameters
    ----------
    name: str
        大きさの違い方

    Returns
    ----------
    sizes: np.ndarray
        1 件に 1 つの, 符号のある大きさ
    """
    order = np.array([NormalDist().inv_cdf((item + 0.5) / ITEMS)
                      for item in range(ITEMS)])
    sizes = {
        "大きく違う": np.exp(order * 1.1),
        "少し違う": np.exp(order * 0.4),
        "小さい件が 0 に近い": np.exp(order * 1.5),
        "同じ": np.ones(ITEMS),
        "0 を中心に揺れる": np.cos(np.linspace(0, 6 * np.pi, ITEMS)),
        "まれな出来事": np.where(np.arange(ITEMS) % 9, 1e-3, 1.0),
        "一部が 0 の近く": np.where(np.arange(ITEMS) % 7, np.exp(order), 1e-3),
        "全て 0": np.zeros(ITEMS)
    }[name]

    return sizes


@pytest.mark.parametrize(("name", "varied"), [
    ("大きく違う", True), ("少し違う", False), ("同じ", False),
    ("小さい件が 0 に近い", False),
    ("0 を中心に揺れる", False), ("まれな出来事", False),
    ("一部が 0 の近く", False), ("全て 0", False)
])
def test_only_widely_varied_sizes_are_marked(name: str, varied: bool) -> None:
    """
    大きさが大きく違うときだけ印を付ける. 0 に近い件の多い正解では, 割ると大きい
    件が合わなくなるので, 印を付けない

    Parameters
    ----------
    name: str
        大きさの違い方
    varied: bool
        印を付けるか

    Returns
    ----------
    None
    """
    sizes = sizes_of(name)
    frame = pd.DataFrame({"target_min": np.minimum(sizes, 0),
                          "target_max": np.maximum(sizes, 0)})
    assert is_varied(frame) is varied
    assert not is_varied(frame.iloc[:10])
    assert not is_varied(frame[["target_min"]].iloc[:0])


@pytest.mark.parametrize("name", ["大きく違う", "少し違う"])
def test_data_decides_advice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    """
    入れたデータの正解の大きさから, 確認を求める所に出すかを決める

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    tmp_path: Path
        データを置く場所
    name: str
        大きさの違い方

    Returns
    ----------
    None
    """
    random = np.random.default_rng(0)
    given = random.normal(size=(ITEMS, 1, 8, 8)).astype(np.float32)
    source = tmp_path / "fields.npz"
    np.savez(source, inputs=given, targets=np.tanh(given) * sizes_of(
        name
    ).astype(np.float32)[:, None, None, None])
    problem = written(monkeypatch, tmp_path, source, NAMES,
                      "差: mse(答え, target)")
    told = [text for text in messages(problem, "warning") if "大きさ = " in text]
    assert len(told) == (name == "大きく違う")
    assert messages(problem, "error") == []
