"""
選んだ種類の所だけを 1 にした並び (one-hot) の正解に, 種類を 1 つ選ぶ式の例が入り,
同じ並びで答えられることのテスト
"""
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

from ml_quest import answer, attach_data, reread_data, stale_reading
from ml_quest.place_kinds import (
    AMOUNTS, CLASSES, MOST_KINDS, target_integers
)
from ml_quest.problem import get_value
from ml_quest.questions import INTEGERS
from test_array_actions import WAYS, placed
from test_array_tables import NAMES, STEPS, started, trained
from test_compose_training import TRAINING
from test_place_kinds import compose_of, faults, shapes_of

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

# 4 つの動作のどれか 1 つだけを 1 にした記録
MOVES = np.arange(STEPS) * 7 % 4
MARKS = np.eye(4, dtype="float32")[MOVES]
LOG = {"obs": (6,), "action": MARKS}

# 1 件に 1 つの種類を選ぶ例の誤差
SINGLE_TERM = "差: ce(点数, 正解の番号)"


def seen(items: list, **trait: object) -> object:
    """
    正解の配列を読み込んだ ML-EDA の Data の代わりから, 見分けた結果を返す関数

    Parameters
    ----------
    items: list
        件ごとの, (チャンネル, 場所...) の配列
    **trait: object
        正解の配列の記録に足すもの

    Returns
    ----------
    record: object
        target_integers の結果
    """
    frame = pd.DataFrame({
        "length": items[0].shape[-1],
        "target": [str(place) for place in range(len(items))],
        **{f"target_{name}": [float(getattr(item, name)()) for item in items]
           for name in ("min", "max", "mean")}
    })
    data = SimpleNamespace(
        frame=frame, file_loader=lambda place: items[int(place)]
    )
    record = target_integers(data, {
        "shape": list(items[0].shape), "origin": "targets", **trait
    })

    return record


@pytest.mark.parametrize("make, count", [
    (lambda mark: mark[None], 4), (lambda mark: mark[None, :2] * 0 + [1, 0],
                                   2),
    (lambda mark: np.stack([mark, *[1 - mark], *[mark * 0] * 2]), 4)
], ids=["1 列", "2 種類", "場所ごと"])
def test_single_marks_are_found(make: Callable, count: int) -> None:
    """
    どの件も, 場所ごとに 1 が 1 つだけなら, 並びの長さかチャンネルの数を種類の数に
    する. 名前にはよらない
    """
    items = [make(mark) for mark in MARKS]
    assert seen(items) == {"count": count, "guess": CLASSES, "marks": True}


@pytest.mark.parametrize("make", [
    lambda mark: mark[None] * 0 + [1, 1, 0, 0],
    lambda mark: np.stack([mark, mark, 1 - mark, 1 - mark]),
    lambda mark: np.stack([mark, mark]),
    lambda mark: np.pad(mark, (0, MOST_KINDS))[None],
    lambda mark: np.stack([mark, 1 - mark])[None]
], ids=["2 つ選ぶ", "平均だけが合う", "選ばない所がある", "種類が多い", "面"])
def test_other_marks_are_not_single(make: Callable) -> None:
    """
    2 つ以上を選べる印や, 選ばない所のある印は, 今までと同じ 0 と 1 の番号とみなす
    """
    record = seen([make(mark) for mark in MARKS])
    assert record == {"count": 2, "guess": CLASSES}


def test_unknown_marks_are_not_single() -> None:
    """
    -1 が混ざると, 1 が 2 つあっても合計が 1 になる. 選んだ印とはみなさない
    """
    rows = np.array([[1, 1, -1], [-1, 1, 1], [1, -1, 1]])[:, None]
    assert "marks" not in (seen([*rows, *rows]) or {})


def test_padded_row_is_a_series() -> None:
    """
    長さをそろえた 1 列は, 種類でなく時刻の順なので, 0 と 1 の番号とみなす
    """
    items = [mark[None] for mark in MARKS]
    assert "marks" not in seen(items, padded={"axis": 1, "column": "length"})


@pytest.mark.parametrize("way", WAYS[:3])
def test_marked_action_is_chosen(tmp_path: Path, way: str) -> None:
    """
    どの置き方の記録でも, 動作を 1 つ選んで同じ並びで答える例が入り, 選び直す所が例
    の文に出る
    """
    source = placed(tmp_path, LOG, way)
    problem = attach_data(started(), str(source))
    assert stale_reading(problem) == [] and faults(problem) == []
    assert get_value(problem, INTEGERS) == CLASSES
    fields = compose_of(problem)
    chosen = "なので、4 種類から 1 つを選んだ印とみなしました。"
    assert chosen in fields["names"]
    assert "0 と 1 だけ" not in fields["names"]
    assert fields["terms"] == SINGLE_TERM and "-> 4\n" in fields["names"]
    assert fields["uses"] == (
        "action (target と並べる): one_hot(予測, 4)[:, None]"
    )
    assert "mIoU" not in fields["measures"]

    # 大きさに意味のある数と答え直すと, 差を小さくする例に替わり, 答えは残る
    changed = reread_data(answer(problem, INTEGERS, AMOUNTS))
    assert compose_of(changed)["terms"] == "差: mse(予測, target)"
    assert "種類を 1 つ選んだ印なら、" in compose_of(changed)["names"]
    assert faults(changed) == []
    assert compose_of(answer(changed, INTEGERS, CLASSES)) == fields


@pytest.mark.parametrize("uneven", [0, 1])
def test_marked_runs_are_chosen(tmp_path: Path, uneven: int) -> None:
    """
    回ごとの記録では, 時刻ごとに動作を 1 つ選ぶ. 長さが違えば, 後ろを埋めた所を番号
    にも誤差にも入れない
    """
    pytest.importorskip("ml_eda")
    numbers = np.random.default_rng(0)
    for index in range(12):
        steps = 20 + index * uneven
        np.savez(tmp_path / f"{index:03}.npz",
                 obs=numbers.normal(size=(steps, 6)).astype("float32"),
                 action=MARKS[:steps])
    problem = attach_data(started(), str(tmp_path))
    fields = compose_of(problem)
    known, right = (
        ("where(埋めていない所, target, 0)",
         "where(埋めていない所[:, 0], 正解の番号, -100)")
        if uneven else ("target", "正解の番号")
    )
    assert f"正解の番号 = argmax({known}, dim=1)" in fields["names"]
    assert fields["terms"] == f"差: ce(einsum('bcx->bxc', 点数), {right})"
    assert fields["uses"].endswith("einsum('bxc->bcx', one_hot(予測, 4))")
    assert faults(problem) == []


@pytest.mark.parametrize("last", [False, True])
def test_marked_pictures_are_chosen(tmp_path: Path, last: bool) -> None:
    """
    画素ごとに種類の所だけを 1 にした正解でも, 画素ごとに種類を選ぶ. 種類の軸が最後
    にあっても同じ
    """
    pytest.importorskip("ml_eda")
    numbers = np.random.default_rng(0)
    for name in ("images", "masks"):
        (tmp_path / name).mkdir()
    for index in range(12):
        mask = np.eye(4, dtype="uint8")[shapes_of(numbers)]
        photo = numbers.normal(size=(*mask.shape[:2], 3)).astype("float32")
        for name, item in (("images", photo), ("masks", mask)):
            np.save(tmp_path / name / f"{index:03}.npy",
                    item if last else item.transpose(2, 0, 1))
    problem = attach_data(started(), str(tmp_path))
    names = get_value(problem, NAMES)
    assert "masks は場所ごとに 1 が 1 つだけで残りが 0 なので、" in names
    assert "モデルは場所ごとに 4 個の点数を出し、" in names
    assert "正解の番号 = argmax(target, dim=1)" in names
    assert compose_of(problem)["measures"].startswith("mIoU")
    assert faults(problem) == []


def test_marked_log_reaches_inference(tmp_path: Path) -> None:
    """
    何も選ばずに学習し, 観測だけの新しい記録に, 1 つだけを 1 にした並びで答えられる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    numbers = np.random.default_rng(0)
    obs = numbers.uniform(-1, 1, (3000, 4)).astype("float32")
    moves = obs.argmax(axis=1)
    np.savez(tmp_path / "log.npz", obs=obs[:-60],
             action=np.eye(4, dtype="float32")[moves[:-60]])
    np.savez(tmp_path / "new.npz", obs=obs[-60:])
    problem = attach_data(started(), str(tmp_path / "log.npz"),
                          copy_to=str(tmp_path / "copies"))
    made = trained(problem, tmp_path, "new.npz")
    assert made.shape == (60, 4) and ((made == 1).sum(axis=1) == 1).all()
    assert ((made == 0).sum(axis=1) == 3).all()
    right = (made.argmax(axis=1) == moves[-60:]).mean()
    assert right > 0.85 > np.bincount(moves[-60:]).max() / 60
