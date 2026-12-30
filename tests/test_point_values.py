"""
点群と, 点と同じ順に並んだ値の配列の組から, 点ごとの値か種類を求めるモデルを作る課題
で, 課題の形の答えだけから式の例が入り, 点の数がそろわなくても, 学習の終わりまで通せ
ることを確認するテスト
"""
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Optional

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, data, form_support, inspect_data,
    make_project, new_problem, next_steps, recipe_from
)
from ml_quest.compose_guide import known_names
from ml_quest.compose_role import read_composed
from ml_quest.compose_value_drafts import Goal, Values, values_draft
from ml_quest.content_shapes import content_shapes
from ml_quest.form import values_points
from ml_quest.place_kinds import AMOUNTS, CLASSES
from ml_quest.problem import applies, get_value, worded
from ml_quest.questions import BY_ID, JOINED_COLUMNS, POINT_GOALS
from test_compose_images import TRAINING
from test_compose_training import export_dataset
from test_folder_pairs import NAMES, PART, exported
from test_photo_clouds import compose_of, notes_of

items = pytest.importorskip("ml_eda.items")
pytestmark = pytest.mark.skipif(
    not importlib.util.find_spec("ml_eda.pointvalues"),
    reason="点群と点ごとの値の組を読めない ML-EDA"
)

# 組の数と, 件ごとに順に使う点の数と, 手順でそろえる数
ITEMS, COUNTS, EVEN = 12, (40, 70, 90), 32

# 値の名前から, 点の位置で決まる値の作り方
MAKERS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "pressure": lambda points: points[:, 0] * 3 + 1,
    "force": lambda points: points * [1000, 2000, 500],
    "part": lambda points: 1 + (points[:, 2] > 0) + (points[:, 1] > 0),
    "counts": lambda points: np.floor(np.abs(points[:, 0]) * 20),
    "face_id": lambda points: np.where(
        points[:, 2] > 0.5, 1, np.where(points[:, 2] < -0.5, 2, 0)
    ),
    "stress": lambda points: points[:, :, None] * points[:, None, :]
}

# 整数の値と, 出すものの形を選び直すように伝える文
WHOLE = ("part", "counts", "face_id")
AGAIN = "「どんな形で出しますか」で「位置ごとの{}」{}ください"


def write_values(
    root: Path, *names: str, counts: tuple[int, ...] = COUNTS,
    speed: bool = False
) -> Path:
    """
    点群と, 点ごとの値を, 種類ごとのフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    *names: str
        書く値 (MAKERS のキー)
    counts: tuple[int, ...] = COUNTS
        点の数 (件ごとに順に使う)
    speed: bool = False
        1 件に 1 つの値の列のある表も書くか

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    rows = [("file_name", "speed", "note")]
    for folder in ("shape", *names):
        (root / folder).mkdir(parents=True)
    for index in range(ITEMS):
        rng = np.random.default_rng(index)
        points = rng.uniform(-1, 1, size=(counts[index % len(counts)], 3))
        items.write_ply(root / f"shape/{index:03}.ply",
                        {"points": points.astype("float32")})
        rows.append((f"shape/{index:03}.ply", index / 4, f"memo {index}"))
        for name in names:
            values = MAKERS[name](points)
            np.save(root / f"{name}/{index:03}.npy", values.astype(
                "int64" if name in WHOLE else "float32"
            ))
    if speed:
        with (root / "metadata.csv").open("w", newline="",
                                          encoding="utf-8") as file:
            csv.writer(file).writerows(rows)

    return root


def asked(source: Optional[Path] = None, **changed: Any) -> dict:
    """
    形から点ごとの値を求める課題の形に答え, データを入れる関数

    Parameters
    ----------
    source: Optional[Path] = None
        データの場所 (None なら入れない)
    **changed: Any
        替える答え (names と terms は, 「式で組み立てる」の欄)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("部品の面の値を求める"), "ml.use", True)
    for key, value in {
        "keeps": ["answers"], "what": "面の点ごとの値",
        "materials": ["points"], "arrival": ["each"], "shapes": ["map"],
        "clues": ["labels"], "role": "compose", **changed
    }.items():
        place = "compose." * (key in ("names", "terms"))
        problem = answer(problem, f"{PART}.{place}{key}", value)
    if source is not None:
        problem = attach_data(problem, str(source))

    return problem


def faults_of(problem: dict) -> list[str]:
    """
    式の欄と問いの, 直さないと進めない所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    faults: list[str]
        確認の文
    """
    faults = [item["message"] for item in check(problem)
              if item["level"] == "error" and ".compose." in item["id"]]

    return faults


def choices_of(problem: dict, key: str) -> list[str]:
    """
    問いの選択肢を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    values: list[str]
        選択肢の値 (問いが出ないなら空)
    """
    question = BY_ID[key]
    values = [item["value"] for item in worded(problem, question)["choices"]
              ] if applies(problem, question) else []

    return values


def test_one_value_is_the_goal(tmp_path: Path) -> None:
    """
    点ごとの値が 1 つなら, 選ばなくてもそれを求める式の例が入る. 点の数はそろえ, 値
    も同じ点のものだけを使う
    """
    problem = asked(write_values(tmp_path / "data", "pressure"))
    shapes = problem["data"]["shapes"]
    assert [*shapes] == ["points", "pressure"]
    assert shapes["pressure"]["along"] == "points"
    assert "integers" not in shapes["pressure"]
    assert choices_of(problem, POINT_GOALS) == []
    compose = compose_of(problem)
    assert compose == values_draft(Values(
        "points", (Goal("pressure"),), (), (), ("points", "pressure")
    ))
    assert "F: モデル points -> pressure と同じ" in compose["names"]
    assert compose["terms"] == "差: mse(予測, pressure)"
    assert compose["uses"] == (
        "pressure の予測 (points, pressure と並べる): 予測"
    )
    assert "いつも平均の pressure を答えたときの RMSE: " in (
        compose["measures"]
    )
    assert faults_of(problem) == []
    recipe = recipe_from(problem)["recipe"]
    assert {"op": "sample_points", "points": EVEN} in recipe["item_steps"]
    told = notes_of(problem)
    assert ("点ごとの値 pressure も、使う点と同じ点の値だけを使います。"
            in told)
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (EVEN, 3)
    assert arrays["pressure"].shape[1:] == (EVEN, 1)
    assert np.allclose(arrays["pressure"][:, :, 0],
                       MAKERS["pressure"](arrays["x"].reshape(-1, 3))
                       .reshape(-1, EVEN), atol=1e-4)


def notes_in(problem: dict) -> list[str]:
    """
    例に入った, 整数だけの値をどちらとみなしたかの行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    notes: list[str]
        「式で使うもの」の欄の行 (初めの行を除く, # で始まる行)
    """
    lines = compose_of(problem)["names"].splitlines()
    notes = [line for line in lines[1:] if line.startswith("# ")]

    return notes


@pytest.mark.parametrize(("name", "shape", "guess", "kinds"), [
    ("part", ["map"], CLASSES, 0), ("part", ["dense"], CLASSES, 4),
    ("part", ["map", "dense"], CLASSES, 4),
    ("counts", ["map"], AMOUNTS, 0),
    ("counts", ["map", "dense"], AMOUNTS, 20),
    ("counts", ["dense"], AMOUNTS, 20)
])
def test_kinds_follow_the_answers(
    tmp_path: Path, name: str, shape: list[str], guess: str, kinds: int
) -> None:
    """
    整数だけの値を, 種類の番号として学ぶか, 大きさのある値として学ぶかは, 出すものの
    形の答えで決まる. どちらとみなしたかと, 選び直し方を, 例にいつも書く
    """
    source = write_values(tmp_path / "data", name)
    problem = asked(source, shapes=shape)
    found = problem["data"]["shapes"][name]["integers"]
    assert found["guess"] == guess
    if name == "part":
        assert found["count"] == 4
    compose = compose_of(problem)
    assert faults_of(problem) == []
    held = f"# {name} は 0 から {found['count'] - 1} の整数"
    if not kinds:
        assert compose["terms"] == f"差: mse(予測, {name})"
        assert notes_in(problem) == [
            f"{held}ですが、個数や明るさのように大きさに意味のある数とみなしました。"
            f"種類の番号なら、{AGAIN.format('クラス', 'だけを選び直して')}"
        ]
        return
    assert notes_in(problem) == [
        f"{held}なので、{kinds} 種類の番号とみなしました。モデルは点ごとに {kinds} "
        "個の点数を出し、一番大きい種類を答えにします。個数や明るさのように大きさに"
        f"意味のある数なら、{AGAIN.format('値', 'だけを選び直して')}"
    ]
    assert f"正解の印 = one_hot({name}[:, :, 0], {kinds})" in (
        compose["names"]
    )
    assert "F: モデル points -> 正解の印 と同じ" in compose["names"]
    assert compose["terms"] == f"差: ce(点数, {name}[:, :, 0])"
    assert "mIoU" in compose["measures"]


def blanked(name: str, blank: int) -> Callable[[np.ndarray], np.ndarray]:
    """
    点ごとの値の一部を, 数えない所の番号に替える作り方を返す関数

    Parameters
    ----------
    name: str
        MAKERS のキー
    blank: int
        数えない所の番号

    Returns
    ----------
    make: Callable[[np.ndarray], np.ndarray]
        点の位置から, 値を作る関数
    """
    return lambda points: np.where(
        points[:, 0] > 0.8, blank, MAKERS[name](points)
    )


@pytest.mark.parametrize("blank", [-1, -100, 255])
@pytest.mark.parametrize(("name", "guess"), [
    ("part", CLASSES), ("counts", AMOUNTS)
])
def test_blank_points_are_left_out(
    tmp_path: Path, name: str, guess: str, blank: int
) -> None:
    """
    点ごとの種類を求めるときは, 数えない所の番号の点を, 誤差と確認の値から除く. 値を
    求めるときは, 離れた番号の点だけを除き, -1 は値の 1 つとみなす
    """
    source = write_values(tmp_path / "data", name)
    numbers = blanked(name, blank)
    for index, place in enumerate(sorted((source / name).iterdir())):
        points = np.random.default_rng(index).uniform(
            -1, 1, size=(COUNTS[index % len(COUNTS)], 3)
        )
        np.save(place, numbers(points).astype("int64"))
    problem = asked(source, shapes=["dense"])
    record = problem["data"]["shapes"][name]["integers"]
    count = record["count"]
    assert record == {"count": count, "guess": guess, "blank": blank}
    fields = compose_of(problem)
    assert f"# {name} は {blank} を除くと 0 から {count - 1} の整数なので" in (
        fields["names"]
    )
    assert f"\n数える所 = {name} != {blank}\n" in fields["names"]
    assert "one_hot(数える所の正解[:, :, 0]" in fields["names"]
    assert fields["terms"].endswith(f"{name}[:, :, 0], -100))")
    assert faults_of(problem) == []

    problem = asked(source, shapes=["map"])
    fields = compose_of(problem)
    if blank == -1:
        assert fields["terms"] == f"差: mse(予測, {name})"
        assert f"# {name} は -1 から {count - 1} の整数です" in fields["names"]
    else:
        assert fields["terms"] == (
            "差: mean(数える所 * (予測 - 数える所の正解)^2)"
        )
        assert "数える所" in fields["measures"]
    assert faults_of(problem) == []


def test_unknown_points_are_told_apart(tmp_path: Path) -> None:
    """
    -1 と 0 と 1 だけの値は, 向きのことも多いので, 種類とも数えない所とも決めない. 数
    えない所の番号が 2 種類あれば, 整数の値とみなさない
    """
    for blanks, found in (((-1,), {"count": 2, "guess": AMOUNTS,
                                   "blank": -1}), ((-1, -100), None)):
        source = write_values(tmp_path / str(len(blanks)), "face_id")
        for place in (source / "face_id").iterdir():
            values = np.arange(len(np.load(place))) % 4 % 3
            values[values == 2] = -1
            values[:len(blanks)] = blanks
            np.save(place, values)
        problem = asked(source, shapes=["map"])
        assert problem["data"]["shapes"]["face_id"].get("integers") == found
        fields = compose_of(problem)
        assert fields["terms"] == "差: mse(予測, face_id)"
        assert ("# face_id は -1 から 1 の整数ですが、個数や" in (
            fields["names"]
        )) == (found is not None)
        assert "0 と 1 だけ" not in fields["names"]


def test_unnamed_kinds_are_learned_beside_values(tmp_path: Path) -> None:
    """
    値とクラスの両方を求めると答えていれば, 名前から見分けられなくても, 整数だけの値
    を種類の番号として学ぶ. 値だけなら, 整数を大きさのある数とみなしたことを伝える
    """
    source = write_values(tmp_path / "data", "face_id", "force")
    problem = answer(asked(source, shapes=["map", "dense"]), POINT_GOALS,
                     ["face_id", "force"])
    assert problem["data"]["shapes"]["face_id"]["integers"] == {
        "count": 3, "guess": AMOUNTS
    }
    terms = compose_of(problem)["terms"].splitlines()
    assert terms[0] == "face_id の差: ce(点数_face_id, face_id[:, :, 0])"
    assert terms[1].startswith("force の差: mse(予測_force, force) / ")
    note, = notes_in(problem)
    assert "なので、3 種類の番号とみなしました。" in note
    assert faults_of(problem) == []

    # 値だけを選べば大きさのある数になり, 伝えたとおりに選び足せば, 種類に戻る
    alone = answer(problem, f"{PART}.shapes", ["map"])
    assert "mse(予測_face_id, face_id)" in compose_of(alone)["terms"]
    note, = notes_in(alone)
    assert note.endswith("種類の番号なら、" + AGAIN.format("クラス", "も選んで"))
    again = answer(alone, f"{PART}.shapes", ["map", "dense"])
    assert compose_of(again) == compose_of(problem)


def test_mixed_integers_are_told_apart(tmp_path: Path) -> None:
    """
    整数だけの値が 2 つ以上あって見分けられなければ, 全て種類の番号とみなし, 名前に
    label を付ければ分けられることを伝える. そのとおりにすると, 分けて学ぶ
    """
    source = write_values(tmp_path / "data", "counts", "face_id", "pressure")
    goals = ["counts", "face_id", "pressure"]
    problem = answer(asked(source, shapes=["map", "dense"]), POINT_GOALS,
                     goals)
    terms = compose_of(problem)["terms"]
    assert "ce(点数_counts, " in terms and "ce(点数_face_id, " in terms
    *kinds, mixed = notes_in(problem)
    assert len(kinds) == 2
    assert mixed == (
        "# 種類の番号と、大きさに意味のある数が混ざっているなら、番号の方だけ、"
        "フォルダか列の名前に label を付けて (例: counts_label) 入れ直し、"
        "「どんな形で出しますか」で「位置ごとの値」と「位置ごとのクラス」の両方を"
        "選んでください"
    )

    (source / "face_id").rename(source / "face_id_label")
    split = answer(attach_data(problem, str(source)), POINT_GOALS,
                   ["counts", "face_id_label", "pressure"])
    terms = compose_of(split)["terms"]
    assert "mse(予測_counts, counts)" in terms
    assert "ce(点数_face_id_label, " in terms
    amount, kind = notes_in(split)
    assert "(例: counts_label) 入れ直し、" in amount
    assert kind.endswith(AGAIN.format("値", "だけを選び直して"))
    assert faults_of(split) == []


def test_values_without_kinds(tmp_path: Path) -> None:
    """
    点ごとのクラスを求めると答えたのに, 値が整数でなければ, 例を入れず, 番号の配列が
    要ることを伝える
    """
    problem = asked(write_values(tmp_path / "data", "pressure"),
                    shapes=["dense"])
    assert compose_of(problem) == {}
    told = form_support(problem)["next"][0]
    assert told.startswith("入れた値は 0 から 49 までの整数ではないので、")
    changed = answer(problem, f"{PART}.shapes", ["map"])
    assert "F: モデル points -> pressure と同じ" in (
        compose_of(changed)["names"]
    )


def test_goals_are_asked(tmp_path: Path) -> None:
    """
    点ごとの値が 2 つ以上なら, どれを求めるかを聞く. 選んだものを求め, 残りを入力に
    使う例が入り, 選び直すと, 手を入れていない例も変わる
    """
    source = write_values(tmp_path / "data", "force", "pressure")
    problem = asked(source)
    assert choices_of(problem, POINT_GOALS) == ["force", "pressure"]
    assert get_value(problem, POINT_GOALS) is None
    assert compose_of(problem) == {}
    assert "「求めたい点ごとの値はどれですか」に答えると、" in (
        form_support(problem)["next"][0]
    )

    problem = answer(problem, POINT_GOALS, ["pressure"])
    compose = compose_of(problem)
    assert "点と値 = cat([points, force], dim=2)" in compose["names"]
    assert "F: モデル 点の集まり 点と値 -> pressure と同じ" in (
        compose["names"]
    )
    assert faults_of(problem) == []
    recipe = recipe_from(problem)["recipe"]
    assert {"op": "sample_points", "points": EVEN} in recipe["item_steps"]
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["force"].shape[1:] == (EVEN, 3)
    assert arrays["pressure"].shape[1:] == (EVEN, 1)

    turned = compose_of(answer(problem, POINT_GOALS, ["force"]))
    assert "点と値 = cat([points, pressure], dim=2)" in turned["names"]
    own = answer(problem, NAMES, "F: モデル points -> pressure と同じ")
    kept = answer(own, POINT_GOALS, ["force"])
    assert compose_of(kept)["names"] == "F: モデル points -> pressure と同じ"

    # 選べない値を選ぶと, 直す所を伝える
    assert "heat は、入れたデータの点ごとの値ではありません。" in "\n".join(
        faults_of(answer(own, POINT_GOALS, ["heat"]))
    )


def flagged_shapes(read: Any, *rest: Any, **more: Any) -> Optional[dict]:
    """
    新しい ML-EDA が点群のファイルの中の値に付ける, 全ての点で同じ値の印を force に付
    けてから, データの形の記録を作る関数

    Parameters
    ----------
    read: Any
        ML-EDA で読んだデータ
    *rest: Any
        content_shapes に渡す残りの引数
    **more: Any
        content_shapes に渡す名前付きの引数

    Returns
    ----------
    shapes: Optional[dict]
        content_shapes の結果
    """
    for item in read.source["paired_arrays"]:
        if item["name"] == "force":
            item["aside"] = "constant"
    shapes = content_shapes(read, *rest, **more)

    return shapes


def test_values_same_everywhere_are_not_goals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    全ての点で同じ値 (ほかのソフトが点群のファイルに足す印の列など) は, 求める値の選
    択肢に出さず, 残りの値が 1 つなら, 聞かずに例を入れる. 手で書いた式では使える
    """
    monkeypatch.setattr(data, "content_shapes", flagged_shapes)
    problem = asked(write_values(tmp_path / "data", "force", "pressure"))
    assert get_value(problem, "data.shapes")["force"]["constant"] is True
    assert choices_of(problem, POINT_GOALS) == []
    names = compose_of(problem)["names"]
    assert "F: モデル points -> pressure と同じ" in names
    assert "force" not in names and faults_of(problem) == []
    own = answer(problem, NAMES, (
        "入力 = cat([points, force], dim=2)\n"
        "F: モデル 点の集まり 入力 -> pressure と同じ\n予測 = F(入力)"
    ))
    assert faults_of(own) == []


def test_told_goal_is_chosen(tmp_path: Path) -> None:
    """
    出させるものの答えに値の名前があれば, それを初めから選んでおく. 空にした答えは,
    入れ直さない
    """
    source = write_values(tmp_path / "data", "force", "pressure")
    problem = asked(source, what="面の点ごとの pressure")
    assert get_value(problem, POINT_GOALS) == ["pressure"]
    assert "pressure と同じ" in compose_of(problem)["names"]
    empty = answer(problem, POINT_GOALS, None)
    again = answer(empty, f"{PART}.arrival", ["each"])
    assert get_value(again, POINT_GOALS) is None


def test_two_goals_share_a_model(tmp_path: Path) -> None:
    """
    2 つ以上の値を選ぶと, 1 つのモデルで全てを求める. 単位が違っても片方だけを学ばな
    いように, 値の差は散らばりで割って足す. 1 点に行列の値も, 並べて使える
    """
    source = write_values(tmp_path / "data", "part", "pressure", "stress")
    problem = answer(asked(source, shapes=["map", "dense"]), POINT_GOALS,
                     ["part", "pressure", "stress"])
    compose = compose_of(problem)
    assert ("F: モデル points -> 出力_part は 正解の印_part と同じ, 出力_pressure "
            "は pressure と同じ, 出力_stress は stress と同じ") in (
        compose["names"]
    )
    assert "予測_stress = F(points)[2]" in compose["names"]
    assert compose["terms"].splitlines() == [
        "part の差: ce(点数_part, part[:, :, 0])",
        "pressure の差: mse(予測_pressure, pressure) / "
        "mean((pressure - mean(pressure))^2)",
        "stress の差: mse(予測_stress, stress) / "
        "mean((stress - mean(stress))^2)"
    ]
    assert len(compose["uses"].splitlines()) == 3
    assert faults_of(problem) == []
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert known["stress"] == (
        "データの点群と組にした配列。点ごとに 9 個の値。3 x 3 を行ごとに並べた順"
    )
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["stress"].shape[1:] == (EVEN, 9)


def test_columns_of_the_table_are_given(tmp_path: Path) -> None:
    """
    材料に表も選べば, 一緒に置いた表の数の列もモデルに渡す. 使う列は選べる. 表を選ん
    でいなければ渡さない
    """
    source = write_values(tmp_path / "data", "pressure", speed=True)
    alone = asked(source)
    assert "F: モデル points -> " in compose_of(alone)["names"]
    problem = asked(source, materials=["points", "table"])
    assert "F: モデル points, speed -> pressure と同じ" in (
        compose_of(problem)["names"]
    )
    assert applies(problem, BY_ID[JOINED_COLUMNS])
    assert not applies(alone, BY_ID[JOINED_COLUMNS])
    assert faults_of(problem) == []
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["columns"].shape[1:] == (1,)


def test_draft_follows_changed_answers(tmp_path: Path) -> None:
    """
    データを入れた後に材料か出すものの形を選び直すと, 手を入れていない例は今の答えに
    合わせて変わり, 合う例が無ければ消える. 手を入れた例は変えない
    """
    source = write_values(tmp_path / "data", "pressure", speed=True)
    problem = asked(source)
    first = compose_of(problem)
    joined = answer(problem, f"{PART}.materials", ["points", "table"])
    assert "F: モデル points, speed -> pressure と同じ" in (
        compose_of(joined)["names"]
    )
    again = answer(joined, f"{PART}.materials", ["points"])
    assert compose_of(again) == first
    gone = answer(problem, f"{PART}.shapes", ["class"])
    assert not any(compose_of(gone).values())
    own = answer(problem, NAMES, "G: モデル points -> pressure と同じ")
    kept = answer(own, f"{PART}.materials", ["points", "table"])
    assert compose_of(kept) == compose_of(own)


def test_goals_leave_with_the_data(tmp_path: Path) -> None:
    """
    別のデータに入れ替えると, 新しいデータに無い値の答えが消え, 手を入れていない例も
    新しい値の名前に変わる
    """
    first = write_values(tmp_path / "first", "force", "pressure")
    second = write_values(tmp_path / "second", "force", "stress")
    problem = answer(asked(first), POINT_GOALS, ["force", "pressure"])
    changed = attach_data(problem, str(second))
    assert get_value(changed, POINT_GOALS) == ["force"]
    assert "点と値 = cat([points, stress], dim=2)" in (
        compose_of(changed)["names"]
    )
    assert faults_of(changed) == []


@pytest.mark.parametrize(("line", "points"), [
    ("F: モデル points 24 x 3 -> 24 x 1", 24),
    ("F: モデル points -> 24 x 1", 24),
    ("H = cat([points, pressure], dim=2)\nF: モデル 点の集まり H 24 x 4 -> 24 x 1",
     24),
    ("F: モデル points -> pressure と同じ", EVEN)
])
def test_written_counts_are_followed(
    tmp_path: Path, line: str, points: int
) -> None:
    """
    モデルの行に点の数を書けば, 点と値の両方を, その数にそろえる
    """
    source = write_values(tmp_path / "data", "pressure")
    passed = "H" if "H = " in line else "points"
    problem = asked(source, names=line,
                    terms=f"差: mse(F({passed}), pressure)")
    assert not read_composed(problem).faults
    recipe = recipe_from(problem)["recipe"]
    assert {"op": "sample_points", "points": points} in recipe["item_steps"]
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (points, 3)
    assert arrays["pressure"].shape[1:] == (points, 1)


def test_even_clouds_are_kept(tmp_path: Path) -> None:
    """
    点の数がそろっていて多すぎなければ, 手順を入れず, 点と値を選ばない
    """
    problem = asked(write_values(tmp_path / "data", "pressure",
                                 counts=(64,)))
    assert not recipe_from(problem)["recipe"].get("item_steps")
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["pressure"].shape[1:] == (64, 1)


def test_other_answers_get_no_draft(tmp_path: Path) -> None:
    """
    出すものの形がほかのものなら, 例を入れない. 自分で書いた式は変えない
    """
    source = write_values(tmp_path / "data", "pressure")
    for shapes in (["class"], ["map", "class"], ["latent"]):
        assert compose_of(asked(source, shapes=shapes)) == {}
        assert not values_points({"materials": ["points"], "shapes": shapes})
    own = {"names": "G: モデル points -> pressure と同じ",
           "terms": "差: mse(G(points), pressure)"}
    assert compose_of(asked(source, **own)) == own
    assert not values_points({"materials": ["image"], "shapes": ["map"]})
    assert not values_points({"materials": None, "shapes": None})


def test_support_leads_to_the_draft(tmp_path: Path) -> None:
    """
    役割を選ぶ前は式の例の選び方を, 選んだ後はデータの置き方を, データを入れた後は例を
    入れたことを伝える. 例に手を入れた後は, 例の話をしない
    """
    before = form_support(asked(role=None))["next"]
    assert before[0].endswith("点ごとの値を求める式の例が入ります。")
    empty = form_support(asked())["next"]
    assert "001.ply と 001.npy など" in empty[0]
    problem = asked(write_values(tmp_path / "data", "pressure"))
    assert "入れたデータに合わせて入れました。" in (
        form_support(problem)["next"][0]
    )
    changed = answer(problem, NAMES, "G: モデル points -> pressure と同じ")
    assert form_support(changed)["next"] == [
        "残りの問いに答えると、学習のコードを書き出せます。"
    ]
    told = next_steps(problem)[0]["text"]
    assert "点ごとの値 pressure も、使う点と同じ点の値だけを使います。" in told


def told_of(source: Path, table: str, column: str, **answers: str) -> str:
    """
    点群と .npz の値の場所を書いた表を入れたときの, 確認の文をつないで返す関数

    Parameters
    ----------
    source: Path
        点群と値のフォルダ
    table: str
        表の名前 (metadata.csv ならフォルダを, ほかなら表だけを入れる)
    column: str
        点群の場所を書く列の名前
    **answers: str
        「式で組み立てる」の欄

    Returns
    ----------
    text: str
        式の直す所と, データの気付きの文
    """
    with (source / table).open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([(column, "value"), *(
            (f"shape/{index:03}.ply", f"pressure/{index:03}.npz")
            for index in range(ITEMS)
        )])
    whole = table == "metadata.csv"
    problem = asked(source if whole else source / table, **answers)
    text = "\n".join([
        *(fault.message for fault in read_composed(problem).faults),
        *(item["message"] for item in inspect_data(problem)["findings"])
    ])

    return text


@pytest.mark.parametrize(("table", "column", "answers", "words"), [
    ("metadata.csv", "file_name",
     {"names": "k: 求める 1", "terms": "差: mean(k * value ** 2)"},
     ("点群と組にして読み込めるのは、.npy の配列です。",
      "1 件ずつ、.npy の配列に変えて同じフォルダに置き、")),
    ("list.csv", "mesh", {},
     ("列 mesh の名前を file_name に変えて、点群と一緒に",
      "列 value の配列は、1 件ずつ、.npy の配列に変えて置き、"))
])
def test_other_arrays_are_turned(
    tmp_path: Path, table: str, column: str, answers: dict, words: tuple
) -> None:
    """
    組として読めない .npz の値を表に書いたときと, 表だけを入れたときは, 点群はそのま
    まにして, 値だけを .npy に変えて置くように伝える
    """
    source = write_values(tmp_path / "data", "pressure")
    for place in [*(source / "pressure").iterdir()]:
        np.savez(place.with_suffix(".npz"), value=np.load(place))
        place.unlink()
    text = told_of(source, table, column, **answers)
    for word in words:
        assert word in text


def test_names_of_the_draft_do_not_clash() -> None:
    """
    データに例と同じ名前があれば, 例では別の名前を使う
    """
    names = ("points", "F", "予測", "点と値", "出力_予測")
    draft = values_draft(Values("points", (Goal("F"), Goal("予測")),
                                ("点と値",), (), names))
    lines = draft["names"].splitlines()
    made = [line.split(" = ")[0] for line in lines if " = " in line]
    assert not {*made} & {*names} and len({*made}) == len(made)
    assert any(line.startswith("G: モデル ") for line in lines)


@pytest.mark.parametrize(("names", "goals", "shapes", "words"), [
    (("part",), None, ["dense"], ("mIoU", "accuracy")),
    (("force", "pressure", "stress"), ["pressure", "stress"], ["map"],
     ("pressure の RMSE", "いつも平均の stress を答えたときの RMSE")),
    (("face_id", "force"), ["face_id", "force"], ["map", "dense"],
     ("face_id の mIoU", "force の RMSE"))
])
def test_train_on_point_values(
    tmp_path: Path, names: tuple, goals: Optional[list[str]],
    shapes: list[str], words: tuple
) -> None:
    """
    点の数のそろわないデータの例が, 書き出したまま学習の終わりまで通り, 比べる相手の
    値と一緒に指標が並ぶ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = asked(write_values(tmp_path / "data", *names), shapes=shapes)
    if goals:
        problem = answer(problem, POINT_GOALS, goals)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    result = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    for word in words:
        assert word in result.stdout
