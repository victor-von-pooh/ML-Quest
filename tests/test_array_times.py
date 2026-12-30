"""
時刻を並べた場の .npy を, 形を見せて聞いた答えで, 時刻ごとの件に分けて読むことを確認
するテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from composed import PART
from ml_quest import (
    answer, attach_data, data_changes, get_value, inspect_data, new_problem,
    questions, reread_data, stale_message, stale_reading
)
from ml_quest.array_times import TIMES_OPTION, field_shapes
from ml_quest.questions import STACKED, TOGETHER


def flow_problem(
    root: Path, shapes: list[tuple], role: str = "compose",
    before: Optional[dict] = None, targets: Optional[list[tuple]] = None
) -> dict:
    """
    形を決めた .npy を並べたフォルダを, 問題に入れる関数

    Parameters
    ----------
    root: Path
        データを書く場所
    shapes: list[tuple]
        ファイルごとの形
    role: str = "compose"
        役割
    before: Optional[dict] = None
        入れる前の問題の設定 (None なら新しい問題)
    targets: Optional[list[tuple]] = None
        組にする正解の, ファイルごとの形 (None なら正解の配列は無い)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    source = root / f"flow{len(list(root.iterdir()))}"
    sides = {"": shapes} if targets is None else {
        "inputs": shapes, "targets": targets
    }
    rng = np.random.default_rng(0)
    for name, sizes in sides.items():
        (source / name).mkdir(parents=True, exist_ok=True)
        for index, shape in enumerate(sizes):
            np.save(source / name / f"計算{index}.npy",
                    rng.normal(size=shape).astype("float32"))
    problem = before or answer(answer(
        new_problem("流れ"), "ml.use", True
    ), f"{PART}.role", role)
    problem = attach_data(problem, str(source))

    return problem


def asked(problem: dict) -> Optional[dict]:
    """
    先頭の軸が時刻かの問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    item: Optional[dict]
        流れで聞く問い (聞かなければ None)
    """
    item = next(item for item in questions(problem)
                if item["id"] == STACKED)

    return item if item["applies"] and item["ask"] else None


def test_shape_is_shown_and_answer_splits_times(tmp_path: Path) -> None:
    """
    本当の形と件の数を見せて聞き, 「はい」なら読み直して時刻ごとの件に分ける. 戻せ
    ば元の読み方に戻る
    """
    problem = flow_problem(tmp_path, [(12, 2, 16, 16)] * 5)
    item = asked(problem)
    assert item is not None
    assert item["title"] == (
        "1 つのファイルの形は 12 x 2 x 16 x 16 です。12 は時刻の数ですか"
    )
    assert [choice["label"] for choice in item["choices"]] == [
        "はい、時刻の数です (5 回の計算の 60 件として読み、学習用と検証用は計算ご"
        "とに分けます)",
        "いいえ、違います (1 つのファイルを 1 件とし、5 件として読みます)",
    ]
    told = [found for found in inspect_data(problem)["findings"]
            if found["id"] == STACKED]
    assert [found["level"] for found in told] == ["warning"]
    assert "5 件として読みました" in told[0]["message"]
    assert "「はい」を選んで" in told[0]["message"]
    assert not stale_reading(problem)
    whole = answer(problem, STACKED, "single")
    assert not stale_reading(whole)
    assert STACKED not in {found["id"] for found
                           in inspect_data(whole)["findings"]}

    yes = answer(problem, STACKED, "times")
    assert stale_reading(yes) == [STACKED]
    split = reread_data(yes)
    assert not stale_reading(split)
    assert get_value(split, "data.options")[TIMES_OPTION] is True
    assert get_value(split, "data.shapes")["array"]["shape"] == [2, 16, 16]
    assert get_value(split, TOGETHER) == "file"
    assert {"file", "frame"} <= set(get_value(split, "information.columns"))
    assert any("時刻として分ける」: 指定なし → はい" in change["text"]
               for change in data_changes(yes, split))
    told = [found["message"] for found in inspect_data(split)["findings"]]
    assert any("計算は 5 回、時刻の数は 12 です" in text for text in told)

    back = answer(split, STACKED, "single")
    assert stale_reading(back) == [STACKED]
    whole = reread_data(back)
    assert TIMES_OPTION not in (get_value(whole, "data.options") or {})
    assert get_value(whole, TOGETHER) is None
    assert "frame" not in get_value(whole, "information.columns")


def test_shapes_in_npz_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 回の計算の配列を 1 つの .npz にまとめて並べても, .npy と同じ形を調べられる.
    読めないファイルが 1 つでもあれば, 聞かない
    """
    eda = pytest.importorskip("ml_eda")
    sides: list[list] = [[], []]
    for index, steps in enumerate((12, 9)):
        wave = np.zeros((steps, 2, 16, 16), "float32")
        np.savez(tmp_path / f"run_{index}.npz", x=wave, y=wave[:, 0])
        np.savez(tmp_path / f"one_{index}.npz", wave)
        for side, name in zip(sides, "xy"):
            side.append(tmp_path / f"run_{index}.npz" / name)

    # ML-EDA が, .npz の中の配列の場所を 1 件ずつの場所として渡したとき
    monkeypatch.setattr(eda.arrays, "folder_pairs",
                        lambda *given: {"files": sides})
    shapes = [(12, 2, 16, 16), (9, 2, 16, 16)]
    assert field_shapes(tmp_path, {}, eda.arrays) == shapes
    sides[:] = [[tmp_path / f"one_{index}.npz" for index in range(2)]]
    assert field_shapes(tmp_path, {}, eda.arrays) == shapes
    for lost in ("run_0.npz/z", "none.npz"):
        sides[0][1] = tmp_path / lost
        assert field_shapes(tmp_path, {}, eda.arrays) == []


@pytest.mark.parametrize("shape, item", [
    # 値が 1 つの平面の場と立体の場と, 成分が 2 つある線の上の場
    ((24, 16, 16), [1, 16, 16]), ((12, 32, 32), [1, 32, 32]),
    ((10, 12, 12, 12), [1, 12, 12, 12]), ((24, 2, 40), [2, 40])
])
def test_fields_of_one_value_are_asked(
    tmp_path: Path, shape: tuple, item: list
) -> None:
    """
    成分の軸の無い (時刻, 縦, 横) のような場でも聞き, 答えなければ, 今までどおり 1
    件の立体として読む
    """
    problem = flow_problem(tmp_path, [shape] * 4)
    question = asked(problem)
    assert question is not None
    assert question["title"].endswith(
        f" x {shape[-1]} です。{shape[0]} は時刻の数ですか"
    )
    assert TIMES_OPTION not in (get_value(problem, "data.options") or {})
    assert get_value(problem, TOGETHER) is None
    split = reread_data(answer(problem, STACKED, "times"))
    assert get_value(split, "data.shapes")["array"]["shape"] == item
    assert get_value(split, "data.scenes")["count"] == 4
    assert get_value(split, TOGETHER) == "file"


@pytest.mark.parametrize("shape", [
    (3, 16, 16, 16), (1, 24, 24, 24), (1, 2, 16, 16), (3, 16, 16),
    (24, 32, 3), (16, 16)
])
def test_single_volumes_and_images_are_not_asked(
    tmp_path: Path, shape: tuple
) -> None:
    """
    1 件ずつの立体や画像では何も聞かず, 読み方も変えない
    """
    problem = flow_problem(tmp_path, [shape] * 4)
    assert asked(problem) is None
    assert "stacked" not in problem["data"]["reading"]
    assert TIMES_OPTION not in (get_value(problem, "data.options") or {})


def test_channel_last_planes_and_one_run(tmp_path: Path) -> None:
    """
    成分を最後の軸に置いた場でも聞き, 計算が 1 つなら時刻の順に分けると伝える
    """
    item = asked(flow_problem(tmp_path, [(20, 16, 16, 3)]))
    assert item is not None
    assert "20 x 16 x 16 x 3 です。20 は時刻の数ですか" in item["title"]
    assert "1 回の計算の 20 件" in item["choices"][0]["label"]
    assert "時刻の順に" in item["choices"][0]["label"]


def test_pairs_follow_times_of_both_sides(tmp_path: Path) -> None:
    """
    入力と正解の組では, 先頭の長さがそろっているときだけ聞く. 画像から枚数の違う地
    図を出す組は, 1 件ずつのまま読む
    """
    plain = flow_problem(tmp_path, [(3, 16, 16)] * 4,
                         targets=[(10, 16, 16)] * 4)
    deep = flow_problem(tmp_path, [(24, 16, 16)] * 4,
                        targets=[(1, 16, 16)] * 4)
    for problem in (plain, deep):
        assert asked(problem) is None
        assert TIMES_OPTION not in (get_value(problem, "data.options") or {})
        assert get_value(problem, TOGETHER) is None
    fields = flow_problem(tmp_path, [(24, 16, 16)] * 4,
                          targets=[(24, 16, 16)] * 4)
    assert asked(fields) is not None
    split = reread_data(answer(fields, STACKED, "times"))
    assert get_value(split, "data.shapes")["target"]["shape"] == [1, 16, 16]


@pytest.mark.parametrize("shape, words", [
    ((20, 2, 16, 16), "そのフォルダを選んで"),
    ((20, 16, 16), "そのフォルダを選んで"), ((3, 16, 16), None)
])
def test_single_file_tells_to_choose_folder(
    tmp_path: Path, shape: tuple, words: Optional[str]
) -> None:
    """
    フォルダでなく .npy を 1 つ選んだら, 独立した件として読んだことと, 計算の時刻
    ならフォルダを選ぶことを伝える. フォルダでも聞かない形では伝えない
    """
    pytest.importorskip("ml_eda")
    np.save(tmp_path / "計算.npy", np.random.default_rng(0).normal(size=shape))
    problem = answer(answer(new_problem("流れ"), "ml.use", True),
                     f"{PART}.role", "compose")
    problem = attach_data(problem, str(tmp_path / "計算.npy"))
    assert asked(problem) is None
    told = [found["message"] for found in inspect_data(problem)["findings"]]
    assert any("独立した件" in text for text in told) is bool(words)
    assert words is None or any(words in text for text in told)


@pytest.mark.parametrize("rest", [(2, 16, 16), (16, 16)])
def test_uneven_runs_are_split_without_asking(
    tmp_path: Path, rest: tuple
) -> None:
    """
    時刻の数が計算ごとに違えば, 1 件ずつには読めないので, 式で組み立てる課題では聞か
    ずに分ける
    """
    shapes = [(count, *rest) for count in (12, 9, 10)]
    problem = flow_problem(tmp_path, shapes)
    assert asked(problem) is None
    assert get_value(problem, TOGETHER) == "file"
    told = [found["message"] for found in inspect_data(problem)["findings"]]
    assert any("時刻の数は 9 から 12 です" in text and "同じ形にそろえて" in text
               and "「いいえ」" not in text for text in told)
    assert not stale_reading(problem)
    assert get_value(reread_data(problem), TOGETHER) == "file"

    # 1 つの動きに 1 つの答えを付ける課題などで, 1 コマずつに同じ答えを付けない
    with pytest.raises(ValueError, match="先頭の軸の長さだけが違います"):
        flow_problem(tmp_path, shapes, "predict")
    role = f"{PART}.role"
    plain = answer(problem, role, "predict")
    assert stale_reading(plain) == [role]
    assert "読み方が" in str(stale_message(plain))
    with pytest.raises(ValueError, match="先頭の軸の長さだけが違います"):
        reread_data(plain)


def test_answer_is_for_one_shape_and_composed_tasks(tmp_path: Path) -> None:
    """
    別の形のデータに替えたら聞き直し, 時刻の数だけが違えば答えを残す. 式で組み立
    てない課題では分けない
    """
    first = flow_problem(tmp_path, [(12, 2, 16, 16)] * 3)
    split = reread_data(answer(first, STACKED, "times"))
    longer = flow_problem(tmp_path, [(20, 2, 16, 16)] * 3, before=split)
    assert get_value(longer, STACKED) == "times"
    assert get_value(longer, "data.scenes")["count"] == 3
    assert get_value(longer, TOGETHER) == "file"

    other = flow_problem(tmp_path, [(4, 3, 16, 16)] * 3, before=split)
    assert get_value(other, STACKED) is None
    assert asked(other) is not None
    assert get_value(other, TOGETHER) is None

    role = f"{PART}.role"
    plain = answer(split, role, "predict")
    assert stale_reading(plain) == [role]
    assert TIMES_OPTION not in (
        get_value(reread_data(plain), "data.options") or {}
    )


def test_option_name_is_the_one_of_ml_eda() -> None:
    """
    設定の名前が ML-EDA と同じ
    """
    eda = pytest.importorskip("ml_eda")
    assert TIMES_OPTION in eda.OPTION_NAMES
