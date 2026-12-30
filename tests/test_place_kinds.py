"""
正解の配列に入った整数が, 場所ごとの種類の番号か, 大きさに意味のある数かを見分けて,
それに合う式の下書きが入り, そのまま学習と推論まで進めることを確認するテスト
"""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, attach_data, check, make_project, questions, reread_data
)
from ml_quest.place_kinds import (
    AMOUNTS, BLANK, BLANKS, CLASSES, MOST_KINDS, PICKED, SKIPPED, UNKNOWN,
    is_class_name, target_integers
)
from ml_quest.problem import get_value
from ml_quest.questions import INTEGERS, SOUGHT
from test_array_sets import PART, answered, asked, started
from test_compose_training import TRAINING, export_dataset

# 作る件の数と, 正解の縦と横
ITEMS, SIZE = 12, 24

# 種類の番号の下書きの誤差と, 数の下書きの誤差
CHOSEN_TERM = "差: ce(einsum('bcxy->bxyc', 点数), 正解の番号)"
PLAIN_TERM = "差: mse(予測, target)"


def shapes_of(numbers: np.random.Generator, count: int = 4) -> np.ndarray:
    """
    背景の上に, 種類ごとに 1 つずつ四角を置いた, 画素ごとの種類の番号を作る関数

    Parameters
    ----------
    numbers: np.random.Generator
        乱数
    count: int = 4
        背景を含む種類の数

    Returns
    ----------
    mask: np.ndarray
        (SIZE, SIZE) の番号
    """
    mask = np.zeros((SIZE, SIZE), "uint8")
    for kind in numbers.permutation(np.arange(1, count)):
        top, left = numbers.integers(0, SIZE - 8, 2)
        mask[top:top + 8, left:left + 8] = kind

    return mask


def marked(item: np.ndarray, blank: int) -> np.ndarray:
    """
    初めの 1 割の場所を, 数えない所の番号にする関数

    Parameters
    ----------
    item: np.ndarray
        整数の正解
    blank: int
        数えない所の番号

    Returns
    ----------
    item: np.ndarray
        番号を替えた写し
    """
    item = item.copy()
    item[:max(len(item) // 10, 2)] = blank

    return item


def edged(mask: np.ndarray, blank: int = BLANK) -> np.ndarray:
    """
    番号の変わる境目の両側を, 数えない所の番号にする関数

    Parameters
    ----------
    mask: np.ndarray
        場所ごとの番号
    blank: int = BLANK
        数えない所の番号

    Returns
    ----------
    edged: np.ndarray
        境目を替えた番号
    """
    edges = np.zeros(mask.shape, bool)
    for axis in range(mask.ndim):
        turned, marks = np.moveaxis(mask, axis, 0), np.moveaxis(edges, axis, 0)
        apart = turned[1:] != turned[:-1]
        marks[1:] |= apart
        marks[:-1] |= apart

    return np.where(edges, blank, mask).astype(mask.dtype)


def holed(field: np.ndarray, numbers: np.random.Generator) -> np.ndarray:
    """
    値の分からない四角い所を, 数えない所の番号にする関数

    Parameters
    ----------
    field: np.ndarray
        (SIZE, SIZE) の値
    numbers: np.random.Generator
        乱数

    Returns
    ----------
    holed: np.ndarray
        一部を替えた値
    """
    field = field.copy()
    top, left = numbers.integers(0, SIZE - 6, 2)
    field[top:top + 6, left:left + 6] = BLANK

    return field


def smooth(numbers: np.random.Generator, levels: int) -> np.ndarray:
    """
    滑らかに変わる場 (高さや気温など) を, 整数の段にした配列を作る関数

    Parameters
    ----------
    numbers: np.random.Generator
        乱数
    levels: int
        段の数

    Returns
    ----------
    field: np.ndarray
        (SIZE, SIZE) の段の番号
    """
    down, across = np.mgrid[:SIZE, :SIZE] / SIZE
    start, turn = numbers.uniform(0, 6, 2)
    wave = np.sin(5 * down + start) + np.cos(4 * across + turn)

    return np.floor((wave + 2) / 4.001 * levels).astype("int64")


def segments(numbers: np.random.Generator, count: int = 5) -> np.ndarray:
    """
    時刻ごとの動作の番号の並びを作る関数

    Parameters
    ----------
    numbers: np.random.Generator
        乱数
    count: int = 5
        動作の数

    Returns
    ----------
    labels: np.ndarray
        1 列の番号
    """
    return np.repeat(numbers.integers(0, count, 8), numbers.integers(5, 15, 8))


def people(numbers: np.random.Generator, most: int = 2) -> np.ndarray:
    """
    1 人ずつ出入りする部屋の, 時刻ごとの人数を作る関数

    Parameters
    ----------
    numbers: np.random.Generator
        乱数
    most: int = 2
        一番多いときの人数

    Returns
    ----------
    counts: np.ndarray
        1 列の人数
    """
    steps = numbers.choice([-1, 0, 1], 200, p=[0.1, 0.8, 0.1])
    walk = np.cumsum(steps) % (2 * most)

    return np.minimum(walk, 2 * most - walk)


# 正解の作り方から, 1 件を作る関数と, 名前の手がかりが無いときの見分けた結果
WAYS: dict[str, tuple[Callable, str]] = {
    "図形": (shapes_of, CLASSES),
    "動作の区間": (segments, CLASSES),
    "0 と 1 の図形": (lambda numbers: shapes_of(numbers, 2), CLASSES),
    # 0 か 1 の個数は, 値だけでは種類の番号と区別できない
    "0 と 1 だけの個数": (
        lambda numbers: numbers.integers(0, 2, (SIZE, SIZE)), CLASSES
    ),
    "個数": (lambda numbers: numbers.poisson(1.5, (SIZE, SIZE)), AMOUNTS),
    "まれな個数": (
        lambda numbers: numbers.poisson(0.2, (SIZE, SIZE)), AMOUNTS
    ),
    "点数": (lambda numbers: numbers.integers(0, 6, (SIZE, SIZE)), AMOUNTS),
    "場所で密度の違う個数": (lambda numbers: numbers.poisson(
        np.exp(smooth(numbers, 40) / 10 - 3)
    ), AMOUNTS),
    "高さ": (lambda numbers: smooth(numbers, 40), AMOUNTS),
    "粗い明るさ": (lambda numbers: smooth(numbers, 8), AMOUNTS),
    "3 段だけの高さ": (lambda numbers: smooth(numbers, 3), AMOUNTS),
    "0 から 2 人までの人数": (people, AMOUNTS),
    "境目を数えない図形": (lambda numbers: edged(shapes_of(numbers)), CLASSES),
    "一部の分からない図形": (
        lambda numbers: holed(shapes_of(numbers), numbers), CLASSES
    ),
    "境目を数えない 0 と 1 の図形": (
        lambda numbers: edged(shapes_of(numbers, 2)), CLASSES
    ),
    "一部の分からない高さ": (
        lambda numbers: holed(smooth(numbers, 40), numbers), AMOUNTS
    ),
    "一部の分からない個数": (lambda numbers: holed(
        numbers.poisson(1.5, (SIZE, SIZE)), numbers
    ), AMOUNTS),
    # 次の 2 つは, 値だけでは逆のものと区別できない (名前か問いで決める)
    "番号の順に重なる層": (lambda numbers: np.repeat(np.digitize(
        np.arange(SIZE), np.sort(numbers.integers(4, 20, 2))
    )[:, None], SIZE, 1), AMOUNTS),
    "同じ数が続く個数": (
        lambda numbers: np.repeat(numbers.poisson(6, 20), 6), CLASSES
    )
}


def loaded(items: list[np.ndarray]) -> SimpleNamespace:
    """
    配列を, ML-EDA が読んだデータの形にする関数

    Parameters
    ----------
    items: list[np.ndarray]
        件ごとの正解

    Returns
    ----------
    data: SimpleNamespace
        frame と file_loader
    """
    frame = pd.DataFrame({
        "target": [str(place) for place in range(len(items))],
        "target_min": [float(item.min()) for item in items],
        "target_max": [float(item.max()) for item in items]
    })
    data = SimpleNamespace(
        frame=frame,
        file_loader=lambda place: items[int(place)][None].astype("float32")
    )

    return data


def guessed(way: str, origin: str = "targets") -> Optional[dict]:
    """
    正解の作り方と名前から, 見分けた結果を返す関数

    Parameters
    ----------
    way: str
        WAYS の名前
    origin: str = "targets"
        正解の名前

    Returns
    ----------
    record: Optional[dict]
        target_integers の結果
    """
    numbers = np.random.default_rng(3)
    items = [WAYS[way][0](numbers) for _ in range(ITEMS)]
    record = target_integers(loaded(items), {
        "shape": [1, *items[0].shape], "origin": origin
    })

    return record


@pytest.mark.parametrize("way", list(WAYS))
def test_integers_are_told_apart(way: str) -> None:
    """
    図形や区間に付けた番号は種類, 個数や点数や高さや明るさは数とみなす. 名前が種類
    を表せば, 値の並び方によらず種類とみなす
    """
    assert guessed(way)["guess"] == WAYS[way][1]
    assert guessed(way, "masks")["guess"] == CLASSES
    assert guessed(way)["count"] <= MOST_KINDS
    blank = BLANK if "数えない" in way or "分からない" in way else None
    assert guessed(way).get("blank") == blank


@pytest.mark.parametrize("change", [
    lambda item: item * 0, lambda item: item * BLANK // 3,
    lambda item: item * MOST_KINDS, lambda item: item * 0.5,
    lambda item: item + 2
], ids=["0 と 255 だけ", "明るさ", "種類が多い", "小数", "2 から始まる"])
def test_other_values_beside_255_are_plain(change: Callable) -> None:
    """
    255 のほかが, 0 か 1 から始まる, MOST_KINDS 種類までの整数でなければ, 255 を数えない
    所とみなさない. 0 と 255 だけの正解では, 255 が物の所のことが多い
    """
    numbers = np.random.default_rng(0)
    items = [change(shapes_of(numbers).astype("float64"))
             for _ in range(ITEMS)]
    for item in items:
        item[:2] = BLANK
    assert target_integers(loaded(items), {
        "shape": [1, SIZE, SIZE], "origin": "masks"
    }) is None


@pytest.mark.parametrize(("value", "count"), [
    (5, 6), (MOST_KINDS, None), (0.5, None)
])
@pytest.mark.parametrize("blank", [True, False])
def test_unseen_item_beside_255_is_counted(
    value: float, count: Optional[int], blank: bool
) -> None:
    """
    中身を見る件に無い値も, 255 のある件では読んで確かめる. ない件の最大は表にある
    """
    numbers = np.random.default_rng(0)
    items = [edged(shapes_of(numbers)).astype("float64")
             for _ in range(PICKED + 8)]
    spots = np.linspace(0, len(items) - 1, PICKED).astype(int)
    unseen = items[min({*range(len(items))} - {*spots.tolist()})]
    unseen[unseen == BLANK] = BLANK if blank else 0
    unseen[0, 0] = value
    record = target_integers(loaded(items), {"shape": [1, SIZE, SIZE]})
    if value % 1 and not blank:
        # 選んで見る件に無い小数は, 255 の無い件では確かめない
        count = 4
    assert record == (None if count is None else {
        "count": count, "guess": CLASSES, "blank": BLANK
    })


@pytest.mark.parametrize("change", [
    lambda item: item + 2, lambda item: item + 0.5, lambda item: item * 0,
    lambda item: item * MOST_KINDS, lambda item: item - 2,
    lambda item: item * -1, lambda item: item * 0 - 1
], ids=["2 から始まる", "小数", "1 つの値だけ", "種類が多い", "-2 から始まる",
        "負の数だけ", "-1 だけ"])
def test_other_values_are_plain_numbers(change: Callable) -> None:
    """
    0 か 1 から始まる, MOST_KINDS 種類までの整数でなければ, 名前によらず記録を作らな
    い
    """
    numbers = np.random.default_rng(0)
    items = [change(shapes_of(numbers).astype("float64"))
             for _ in range(ITEMS)]
    assert target_integers(loaded(items), {
        "shape": [1, SIZE, SIZE], "origin": "masks"
    }) is None


@pytest.mark.parametrize("way", [
    way for way in WAYS if "数えない" not in way and "分からない" not in way
])
@pytest.mark.parametrize("change, more", [
    (lambda item: item + 1, {"first": 1}),
    (lambda item: marked(item, SKIPPED), {"blank": SKIPPED}),
    (lambda item: marked(item, UNKNOWN), {"blank": UNKNOWN}),
    (lambda item: marked(item + 1, UNKNOWN), {"first": 1, "blank": UNKNOWN})
], ids=["1 から", "-100", "-1", "1 からと -1"])
def test_other_marks_keep_the_guess(
    way: str, change: Callable, more: dict
) -> None:
    """
    1 から始まる番号でも, 数えない所が -1 か -100 でも, 番号の付け方だけが違う正解と
    同じに見分ける. 0 と 1 に -1 が混ざるときは, 向きと区別できないので, 名前で決める
    """
    numbers = np.random.default_rng(3)
    items = [change(WAYS[way][0](numbers).astype("float64"))
             for _ in range(ITEMS)]
    count = 1 + int(max(item.max() for item in items))
    kinds = count - more.get("first", 0)
    for origin in ("targets", "masks"):
        record = target_integers(loaded(items), {
            "shape": [1, *items[0].shape], "origin": origin
        })
        guess = record.pop("guess")
        assert record == {"count": count, **more}
        if origin == "masks":
            assert guess == CLASSES
        elif kinds > 2 or more == {"blank": SKIPPED}:
            assert guess == WAYS[way][1]


@pytest.mark.parametrize("blank", [None, *BLANKS])
@pytest.mark.parametrize(("origin", "guess"), [
    ("action", CLASSES), ("robot_actions", CLASSES), ("targets", AMOUNTS),
    ("next_action", AMOUNTS)
])
def test_ordered_steps_are_named(
    origin: str, guess: str, blank: Optional[int]
) -> None:
    """
    順に進む段階の番号は, 値だけでは高さなどと区別できないので, 動作の名前なら種類と
    みなす. 名前の付いていない時刻の番号によって, 見分け方を変えない
    """
    items = [np.repeat(np.arange(5), 3 + place) for place in range(ITEMS)]
    items = [item if blank is None else marked(item, blank)
             for item in items]
    record = target_integers(loaded(items), {
        "shape": [1, len(items[0])], "origin": origin
    })
    assert record == {"count": 5, "guess": guess,
                      **({} if blank is None else {"blank": blank})}


@pytest.mark.parametrize("origin", ["direction", "action"])
def test_directions_are_told_with_their_range(
    tmp_path: Path, origin: str
) -> None:
    """
    -1 と 0 と 1 だけの正解は, 動作の名前でも向きのことが多いので, 数とみなす. 値の範
    囲は -1 から伝え, 種類と選び直すと, -1 を除いた範囲を伝える
    """
    numbers = np.random.default_rng(0)
    source = write_pairs(tmp_path / "data", "folders", [
        (photo, numbers.integers(-1, 2, (SIZE, SIZE))) for photo, _ in photos()
    ], ("inputs", origin))
    problem = answer(attach_data(started(), str(source)), SOUGHT, origin)
    problem = reread_data(problem)
    assert get_value(problem, INTEGERS) == AMOUNTS
    fields = compose_of(problem)
    assert f"# {origin} は -1 から 1 の整数ですが、個数や" in fields["names"]
    assert "0 と 1 だけ" not in fields["names"]
    fields = compose_of(answer(problem, INTEGERS, CLASSES))
    assert f"# {origin} は -1 を除くと 0 と 1 だけなので、2 種類の" in (
        fields["names"]
    )


def test_unseen_kind_is_not_needed() -> None:
    """
    中身を見る件に 0 と 1 しか無くても, ほかの件に 2 があれば 3 種類と数え, 止まらず
    に見分ける
    """
    numbers = np.random.default_rng(0)
    items = [shapes_of(numbers, 2) for _ in range(PICKED + 8)]
    spots = np.linspace(0, len(items) - 1, PICKED).astype(int)
    items[min({*range(len(items))} - {*spots.tolist()})][0, 0] = 2
    assert target_integers(loaded(items), {"shape": [1, SIZE, SIZE]}) == {
        "count": 3, "guess": CLASSES
    }


def test_fraction_inside_is_found() -> None:
    """
    最小と最大だけが整数の, 小数の混ざった正解は, 種類の番号とみなさない
    """
    items = [shapes_of(np.random.default_rng(0)).astype("float64")
             for _ in range(ITEMS)]
    items[0][0, 0] = 0.5
    assert target_integers(loaded(items), {
        "shape": [1, SIZE, SIZE], "origin": "masks"
    }) is None


def test_filled_part_is_not_seen() -> None:
    """
    長さをそろえるために後ろを平均で埋めた所の小数は, 見分けに使わない
    """
    numbers = np.random.default_rng(0)
    items = [segments(numbers) for _ in range(ITEMS)]
    size = max(map(len, items))
    data = loaded([np.pad(item.astype("float64"), (0, size - len(item)),
                          constant_values=1.7) for item in items])
    data.frame["target_max"] = [float(item.max()) for item in items]
    data.frame["length"] = [float(len(item)) for item in items]
    trait = {"shape": [1, size], "padded": {"axis": 1, "column": "length"}}
    assert target_integers(data, trait) == {"count": 5, "guess": CLASSES}
    assert target_integers(data, {"shape": [1, size]}) is None

    # 255 のある件を全て読むときも, 埋めた所は見ない
    for place in range(ITEMS):
        items[place][0] = BLANK
    held = loaded([np.pad(item.astype("float64"), (0, size - len(item)),
                          constant_values=1.7) for item in items])
    data = SimpleNamespace(file_loader=held.file_loader,
                           frame=held.frame.assign(
                               length=data.frame["length"]
                           ))
    assert target_integers(data, trait) == {
        "count": 5, "guess": CLASSES, "blank": BLANK
    }


@pytest.mark.parametrize(("name", "named"), [
    ("masks", True), ("gt_labels", True), ("class_ids", True),
    ("segMask", True), ("label-map", True), ("masks_2d", True),
    ("正解ラベル", True), ("動作の種類", True),
    ("segment_length", False), ("classes_per_week", False),
    ("num_classes", False), ("mask_area", False), ("label_count", False),
    ("glass", False), ("unmasked", False), ("ラベル数", False),
    ("targets", False), ("y", False), ("", False)
])
def test_names_are_read_by_words(name: str, named: bool) -> None:
    """
    名前の最後の語が種類の番号を表すときだけ種類とみなし, 語の一部や, 長さと個数の
    名前では決めない
    """
    assert is_class_name(name) == named


def write_pairs(
    root: Path, place: str, items: list[tuple[np.ndarray, np.ndarray]],
    names: tuple[str, str] = ("images", "masks")
) -> Path:
    """
    入力と正解の配列の組を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    place: str
        置き方. folders (種類ごとのフォルダ), packed (1 つの .npz), stacked
        (x.npy と y.npy), each (1 件ずつの .npz), three (それに, 別の入力 depth も)
    items: list[tuple[np.ndarray, np.ndarray]]
        件ごとの入力と正解
    names: tuple[str, str] = ("images", "masks")
        入力と正解の名前 (stacked では x と y)

    Returns
    ----------
    source: Path
        問題に入れる場所
    """
    root.mkdir(parents=True)
    sides = dict(zip(("x", "y") if place == "stacked" else names,
                     zip(*items)))
    if place == "packed":
        np.savez(root / "pair.npz",
                 **{name: np.stack(side) for name, side in sides.items()})
        return root / "pair.npz"
    for name, side in sides.items():
        if place == "stacked":
            np.save(root / f"{name}.npy", np.stack(side))
        elif place == "folders":
            (root / name).mkdir()
            for index, item in enumerate(side):
                np.save(root / name / f"{index:03}.npy", item)
    if place in ("each", "three"):
        for index, (first, second) in enumerate(items):
            more = {"depth": first.mean(0)} if place == "three" else {}
            np.savez(root / f"{index:03}.npz",
                     **{names[0]: first, names[1]: second}, **more)

    return root


def photos(count: int = ITEMS, seed: int = 0) -> list[tuple]:
    """
    図形の写真と, 画素ごとの図形の種類の組を作る関数

    Parameters
    ----------
    count: int = ITEMS
        件の数
    seed: int = 0
        乱数の種

    Returns
    ----------
    items: list[tuple]
        (3, SIZE, SIZE) の写真と, (SIZE, SIZE) の番号
    """
    numbers = np.random.default_rng(seed)
    tones = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "float32")
    masks = [shapes_of(numbers) for _ in range(count)]
    items = [(
        tones[mask].transpose(2, 0, 1)
        + numbers.normal(0, 0.2, (3, SIZE, SIZE)).astype("float32"), mask
    ) for mask in masks]

    return items


def compose_of(problem: dict) -> dict:
    """
    「式で組み立てる」の欄の中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    fields: dict
        欄の名前から, 今の中身
    """
    return get_value(problem, f"{PART}.compose") or {}


def faults(problem: dict) -> list[dict]:
    """
    式の欄の, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        check の結果のうち, 式の欄のもの
    """
    return [item for item in check(problem) if ".compose." in item["id"]]


@pytest.mark.parametrize("place", [
    "folders", "packed", "stacked", "each", "three"
])
def test_every_place_has_the_same_example(tmp_path: Path, place: str) -> None:
    """
    どの置き方でも, 画素ごとに種類を選ぶ同じ例が, 直す所の無いまま入り, 見分けた結
    果が問いの初めの答えになる
    """
    source = write_pairs(tmp_path / "data", place, photos())
    problem = attach_data(started(), str(source))
    if place == "three":
        problem = answered(problem, SOUGHT, "masks")
    fields, given = compose_of(problem), asked(problem, INTEGERS)
    assert given["applies"] and given["value"] == CLASSES
    assert given["ask"] and not given["required"]
    assert "なので、4 種類の番号とみなしました" in fields["names"]
    assert f"-> 4 x {SIZE} x {SIZE}" in fields["names"]
    assert fields["terms"] == CHOSEN_TERM
    assert fields["measures"].startswith("mIoU (大きいほど良い、最良 1): ")
    name = "y" if place == "stacked" else "masks"
    assert fields["uses"] == (
        f"{name} (array, target と並べる): 予測[:, None]"
    )
    assert faults(problem) == []


def test_answer_changes_the_example(tmp_path: Path) -> None:
    """
    問いに答え直すと, データを読み直さなくても例が替わり, 空に戻すと見分けた結果の
    例に戻る. 自分で書いた式は変わらない
    """
    source = write_pairs(tmp_path / "data", "folders", photos())
    problem = attach_data(started(), str(source))
    chosen = compose_of(problem)
    changed = answer(problem, INTEGERS, AMOUNTS)
    assert compose_of(changed)["terms"] == PLAIN_TERM
    assert "ですが、個数や明るさのように" in compose_of(changed)["names"]
    assert faults(changed) == []

    # 同じデータを読み直しても, 選び直した答えと, 空にした答えは残る
    changed = reread_data(changed)
    assert get_value(changed, INTEGERS) == AMOUNTS
    assert compose_of(changed)["terms"] == PLAIN_TERM
    emptied = reread_data(answer(changed, INTEGERS, None))
    assert get_value(emptied, INTEGERS) is None
    assert compose_of(emptied) == {name: text for name, text in chosen.items()
                                   if name != "integers"}

    own = answer(problem, f"{PART}.compose.terms", "差: mae(予測, target)")
    kept = answer(own, INTEGERS, AMOUNTS)
    assert compose_of(kept) == {**compose_of(own), "integers": AMOUNTS}


@pytest.mark.parametrize("form", ["photo", "motion"])
def test_blank_is_left_out(tmp_path: Path, form: str) -> None:
    """
    255 を数えない所とみなしたことと, 違うときにすることが例に出て, 誤差と確認の値の
    どちらからも除く. 種類の番号でも, 大きさに意味のある数でも, 直す所が無い
    """
    make, names = (photos, ("images", "masks")) if form == "photo" else (
        motions, ("signals", "labels")
    )
    source = write_pairs(tmp_path / "data", "folders", [
        (first, edged(second.astype("uint8"))) for first, second in make(12, 0)
    ], names)
    problem = attach_data(started(), str(source))
    count = 4 if form == "photo" else 3
    assert problem["data"]["shapes"]["target"]["integers"] == {
        "count": count, "guess": CLASSES, "blank": BLANK
    }
    fields = compose_of(problem)
    before = "" if form == "photo" else "埋めていない所 * ("
    mark = f"\n数える所 = {before}target != 255{')' if before else ''}\n"
    for text in (f"は 255 を除くと 0 から {count - 1} の整数なので", mark,
                 f"データの 255 を {count} に直してください"):
        assert text in fields["names"]
    assert fields["terms"].endswith("正解の番号, -100))")
    assert "数える所の正解 と並べる" in fields["uses"]
    assert faults(problem) == []

    changed = answer(problem, INTEGERS, AMOUNTS)
    fields = compose_of(changed)
    assert "は 255 を除くと 0 から" in fields["names"]
    assert mark in fields["names"]
    assert fields["terms"] == (
        "差: mean(数える所 * (予測 - 数える所の正解)^2)"
    )
    assert faults(changed) == []
    assert compose_of(answer(changed, INTEGERS, CLASSES)) == (
        compose_of(problem)
    )


def test_counts_stay_numbers(tmp_path: Path) -> None:
    """
    個数の正解には, 差を小さくする例が入り, 選び直す所が例の文に出る. 0 か 1 の個数
    のように見分けた結果が違っていれば, 選び直せる
    """
    numbers = np.random.default_rng(0)
    for most, guess in ((6, AMOUNTS), (2, CLASSES)):
        source = write_pairs(tmp_path / f"most{most}", "folders", [
            (photo, numbers.integers(0, most, (SIZE, SIZE)))
            for photo, _ in photos()
        ], ("inputs", "targets"))
        problem = attach_data(started(), str(source))
        assert get_value(problem, INTEGERS) == guess
        problem = answer(problem, INTEGERS, AMOUNTS)
        fields = compose_of(problem)
        assert fields["terms"] == PLAIN_TERM and faults(problem) == []
        assert asked(problem, INTEGERS)["title"] in fields["names"]


def test_other_data_forgets_the_answer(tmp_path: Path) -> None:
    """
    別の正解のデータに替えると, 前のデータへの答えを使わない. 整数でない正解では問い
    が出ず, 今までと同じ例が入る
    """
    first, second = [write_pairs(tmp_path / name, "folders", photos(),
                                 ("images", name))
                     for name in ("masks", "labels")]
    problem = answer(attach_data(started(), str(first)), INTEGERS, AMOUNTS)
    problem = attach_data(problem, str(second))
    assert get_value(problem, INTEGERS) == CLASSES
    assert compose_of(problem)["terms"] == CHOSEN_TERM

    plain = write_pairs(tmp_path / "plain", "folders", [
        (photo, photo[:1] * 0.5) for photo, _ in photos()
    ], ("noisy", "clean"))
    problem = attach_data(problem, str(plain))
    assert not asked(problem, INTEGERS)["applies"]
    assert get_value(problem, INTEGERS) is None
    fields = compose_of(problem)
    assert fields["terms"] == PLAIN_TERM and "整数" not in fields["names"]


def test_role_after_data_has_the_answer(tmp_path: Path) -> None:
    """
    データを入れた後で役割に答えても, 見分けた結果が初めの答えになり, 同じ例が入る
    """
    source = write_pairs(tmp_path / "data", "folders", photos())
    whole = attach_data(started(), str(source))
    problem = attach_data(started("predict"), str(source))
    assert INTEGERS not in [item["id"] for item in questions(problem)
                            if item["applies"]]
    problem = answer(problem, f"{PART}.role", "compose")
    assert compose_of(problem) == compose_of(whole)


def test_old_problem_changes_only_when_read_again(tmp_path: Path) -> None:
    """
    整数の記録の無いまま保存した問題は, 答え直しても前の例のままで, データを読み直す
    と種類の番号の例に替わる. 自分で書いた式は読み直しても残る
    """
    source = write_pairs(tmp_path / "data", "folders", photos())
    new = attach_data(started(), str(source))
    old = answer(new, INTEGERS, AMOUNTS)
    del old["data"]["shapes"]["target"]["integers"]
    old["ml"]["parts"][0]["compose"].pop("integers")
    fields = compose_of(old)
    fields["names"] = "\n".join(line for line in fields["names"].splitlines()
                                if "整数" not in line)
    assert [item for item in questions(old)
            if item["id"] == INTEGERS and item["applies"]] == []
    assert compose_of(answer(old, f"{PART}.what", "図形")) == fields
    assert compose_of(reread_data(old)) == compose_of(new)

    own = answer(old, f"{PART}.compose.terms", "差: mae(予測, target)")
    again = compose_of(reread_data(own))
    assert again == {**compose_of(own), "integers": CLASSES}


@pytest.mark.parametrize("shape", [
    (2, SIZE, SIZE), (SIZE // 2, SIZE // 2), (6, 8, 7), (5,)
], ids=["2 つの番号", "粗い正解", "立体", "5 つの番号"])
def test_example_fits_answer_shapes(tmp_path: Path, shape: tuple) -> None:
    """
    番号が 2 つ以上並ぶ正解, 入力より粗い正解, 立体の正解でも, 例に直す所が無い
    """
    numbers = np.random.default_rng(0)
    first = (3, *(shape if len(shape) == 3 and shape[0] > 3
                  else (SIZE, SIZE)))
    source = write_pairs(tmp_path / "data", "folders", [(
        numbers.normal(size=first).astype("float32"),
        numbers.integers(0, 3, shape).astype("uint8")
    ) for _ in range(ITEMS)])
    problem = attach_data(started(), str(source))
    assert "ce(" in compose_of(problem)["terms"] and faults(problem) == []


def test_example_avoids_data_names(tmp_path: Path) -> None:
    """
    例が値に付ける名前の配列がデータにあれば, 別の名前を使う
    """
    root = tmp_path / "data"
    root.mkdir()
    for index, (photo, mask) in enumerate(photos()):
        np.savez(root / f"{index:03}.npz", images=photo, masks=mask,
                 F=photo[0])
    problem = answered(attach_data(started(), str(root)), SOUGHT, "masks")
    fields = compose_of(problem)
    assert "点数 = G(array, F)" in fields["names"] and faults(problem) == []


def motions(count: int, seed: int) -> list[tuple]:
    """
    長さの違う 3 軸の動きの記録と, 時刻ごとの動作の番号の組を作る関数

    Parameters
    ----------
    count: int
        件の数
    seed: int
        乱数の種

    Returns
    ----------
    items: list[tuple]
        (3, 時刻) の記録と, (時刻,) の番号
    """
    numbers = np.random.default_rng(seed)
    labels = [segments(numbers, 3) for _ in range(count)]
    items = [(
        np.eye(3, dtype="float32")[label].T
        + numbers.normal(0, 0.2, (3, len(label))).astype("float32"), label
    ) for label in labels]

    return items


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("form", ["photo", "motion"])
def test_train_and_infer_from_the_example(
    tmp_path: Path, form: str, blank: bool
) -> None:
    """
    下書きのまま学習が終わり, 確認の値が, 埋めた所と数えない所を除いて数え直した値と
    合う. 推論では, 場所ごとの種類の番号を, 件ごとの元の長さで答える
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    make, names = (photos, ("images", "masks")) if form == "photo" else (
        motions, ("signals", "labels")
    )
    source = write_pairs(tmp_path / "data", "folders", [
        (first, edged(second.astype("uint8")) if blank else second)
        for first, second in make(40, 0)
    ], names)
    problem = attach_data(started(), str(source))
    assert ("-100" in compose_of(problem)["terms"]) == (
        blank or form == "motion"
    )
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=40"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]

    # 学習に使っていない件の答えは正解と同じ形で, 数え直した値が確認の値と合う
    [bundle] = project.rglob("inference/1")
    held = pd.read_parquet(project / "outputs" / "dataset" / "test.parquet")
    places = {Path(place).name for place in held["path"]}
    right, chosen = [], []
    table = inference.infer(bundle, str(source))["frame"]
    for place, output in zip(table["path"], table["output"]):
        if Path(place).name in places:
            label = np.load(source / names[1] / Path(place).name)
            assert output.shape == label.shape
            right.append(label[label != BLANK])
            chosen.append(output[label != BLANK])
    right, chosen = np.concatenate(right), np.concatenate(chosen)
    assert set(np.unique(chosen)) <= set(range(right.max() + 1))
    overlaps = [((right == kind) & (chosen == kind)).sum()
                / ((right == kind) | (chosen == kind)).sum()
                for kind in np.union1d(right, chosen)]
    usual = "いつも最も多い種類を答えたときの accuracy"
    counted = {"mIoU": np.mean(overlaps), "accuracy": (right == chosen).mean(),
               usual: np.bincount(right).max() / len(right)}
    found = pytest.importorskip("ml_found")
    run = next((project / "outputs").glob("*/*/*"))
    [measured] = next(item["rows"] for item in found.load_evaluations(str(run))
                      if item["name"] == "measures")
    for name, value in counted.items():
        assert measured[name] == pytest.approx(value, abs=1e-4)

    # 学習の前と, いつも同じ種類を答えるより良い
    assert measured["mIoU"] > measured["mIoU_baseline"] + 0.2
    assert measured["accuracy"] > measured[usual]
