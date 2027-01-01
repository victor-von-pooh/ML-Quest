"""
式で組み立てる役割の, 値が 1 つしか無い軸に沿って計算する式に, 書き出す前に確認を
求めることを確認するテスト
"""

import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import answer, make_project, project_error
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_role import compose_notes, read_composed
from ml_quest.questions import PART
from shared import TRAINING, export_dataset
from test_compose_draws import SCENE
from test_compose_examples import SHAPES
from test_compose_uses import TASKS

# 1 列の番号と点, 6 列の状態, 白黒の画像
DATA = {name: [1] for name in ("今", "次", "向き", "人", "店", "点")}
DATA.update({"状態": [6], "絵": [1, 28, 28]})
MODELS = {
    "P": "P: モデル 25 -> 4", "Q": "Q: モデル 6 -> 4", "R": "R: モデル 29 -> 1",
    "S": "S: モデル 10 -> 1", "f": "f: モデル 6 -> 1", "E": "E: 求める 30 x 8",
    "F": "F: 求める 40 x 8", "C": "C: 求める 8 x 1 x 3 x 3"
}

# 迷路の壁と, 出口. マスは左上から右へ数える
WALLS, GOAL = {(1, 1), (1, 2), (1, 3), (3, 1), (3, 3), (3, 4)}, (4, 4)
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))

# 迷路を歩いた記録から, 進み方を学ぶ式
WALK = ("Q: モデル 25 -> 4\nT: モデル 25 -> 4, Q を 0.02 で追う\n"
        "先 = max(T(one_hot(次のマス, 25)), dim=1)\n"
        "目標 = 着いた[:, 0] + 0.9 * (1 - 着いた[:, 0]) * 先\n"
        "良さ = sum(Q(one_hot(今のマス, 25)) * one_hot(向き, 4), dim=1)",
        "合わせる: mse(良さ, stop(目標))",
        "左上のマスの良さ: max(Q(one_hot(zeros(1), 25)))",
        "進む向き: argmax(Q(one_hot(今のマス, 25)), dim=1)")

# 左上のマスから出口までは 8 歩なので, 良さは 0.9 の 7 乗になる. それと比べて,
# 結果に使う時点を選ぶ値
CHOSEN = ("\n左上のマスの良さのずれ (小さいほど良い、最良の時点を選ぶ): "
          "abs(max(Q(one_hot(zeros(1), 25))) - 0.9^7)")


def read(formula: str) -> tuple[list[str], list[str]]:
    """
    式を小さくする課題を読み, 直す所と確認を求める所の文を返す関数

    Parameters
    ----------
    formula: str
        小さくする式 (使う名前の行だけを足す)

    Returns
    ----------
    faults: list[str]
        直す所の文
    notes: list[str]
        確認を求める所の文
    """
    names = [line for name, line in MODELS.items()
             if re.search(rf"\b{name}\b", formula)]
    reading = read_compose("\n".join(names), f"a: {formula}", data=DATA)
    faults = [fault.message for fault in reading.faults]
    notes = [note.message for note in reading.notes]

    return faults, notes


@pytest.mark.parametrize(("formula", "shown", "words", "changes"), [
    ("mean(max(P(one_hot(次, 25)), dim=1))",
     "P(one_hot(次, 25)) (件数 x 1 x 4) は、2 つ目の軸に値が 1 つしかありませ"
     "ん。max の dim=1 は、その軸に沿った計算なので、",
     "並んだ 4 個の値はまとまりません。",
     {"one_hot(次, 25)": "one_hot(次[:, 0], 25)"}),
    ("mean(sum(P(one_hot(今, 25)) * one_hot(向き, 4), dim=1))",
     "(件数 x 1 x 4) は、", "並んだ 4 個の値はまとまりません。",
     {"one_hot(今, 25)": "one_hot(今[:, 0], 25)",
      "one_hot(向き, 4)": "one_hot(向き[:, 0], 4)"}),
    # 表の行を番号で選んだ値でも同じ
    ("mean(sum(E[人] * F[店], dim=1)^2)", "E[人] * F[店] (件数 x 1 x 8) は、",
     "並んだ 8 個の値はまとまりません。",
     {"E[人]": "E[人[:, 0]]", "F[店]": "F[店[:, 0]]"}),
    ("mean(norm(E[人], dim=1, keepdim=True))", "E[人] (件数 x 1 x 8) は、",
     "norm の dim=1 は、", {"E[人]": "E[人[:, 0]]"}),
    # 割合にする関数では, いつも同じ値になる
    ("mean(softmax(P(one_hot(今, 25)), dim=1)^2)", "(件数 x 1 x 4) は、",
     "いつも 1 になります。4 個の値に沿って計算するなら、",
     {"one_hot(今, 25)": "one_hot(今[:, 0], 25)"}),
    ("mean(log_softmax(P(one_hot(今, 25)), dim=1))", "(件数 x 1 x 4) は、",
     "いつも 0 になります。", {"one_hot(今, 25)": "one_hot(今[:, 0], 25)"}),
    ("mean(softmax(f(状態), dim=1))", "f(状態) (件数 x 1) は、",
     "いつも 1 になります。0 から 1 の値にするなら、",
     {"softmax(f(状態), dim=1)": "sigmoid(f(状態))"}),
    ("mean(softmax(f(状態), dim=-1))", "f(状態) (件数 x 1) は、",
     "softmax の dim=-1 は、", {"softmax(f(状態), dim=-1)": "sigmoid(f(状態))"}),
])
def test_calculations_along_one_value_are_noticed(
    formula: str, shown: str, words: str, changes: dict
) -> None:
    """
    値が 1 つしか無い軸に沿って計算すると, エラーにならずに, 並んだ値がまとまら
    ない. 止めずに確認を求め, 勧めた書き方に直すと, 確認を求めなくなる
    """
    faults, (note,) = read(formula)
    assert faults == [] and shown in note and words in note
    assert note.endswith("このままで構いません。")
    for before, after in changes.items():
        assert f"「{after}」" in note
        formula = formula.replace(before, after)
    assert read(formula) == ([], [])


def test_misfit_along_one_value_is_told() -> None:
    """
    まとまらなかった値を件ごとの数と比べる式は計算できないので, 確認でなく, 直
    す所にする. 比べる方の列の軸を残すと, 別の計算になるので勧めない
    """
    formula = "mean((sum({}, dim=1) - 点[:, 0])^2)"
    (fault,), notes = read(formula.format("E[人] * F[店]"))
    assert notes == [] and "点[:, 0:1]" not in fault
    assert fault.startswith("sum(E[人] * F[店], dim=1) (件数 x 8) と 点[:, 0] ("
                            "件数) は、大きさが違うので計算できません。E[人] * ")
    assert fault.endswith("8 個の値に沿って計算するなら、E[人] を「E[人[:, 0]]」"
                          "、F[店] を「F[店[:, 0]]」と書きます。")
    assert read(formula.format("E[人[:, 0]] * F[店[:, 0]]")) == ([], [])


@pytest.mark.parametrize("formula", [
    # 並んだ値に沿った計算
    "mean(max(P(one_hot(次[:, 0], 25)), dim=1))",
    "mean(max(P(one_hot(次, 25)), dim=2))",
    "mean(max(P(one_hot(次, 25)), dim=-1))",
    "mean(softmax(P(one_hot(今, 25)), dim=-1)^2)",
    "mean(norm(E[人[:, 0]], dim=1))",
    # 1 列の値を件ごとの数にする計算
    "mean(sum((f(状態) - 点)^2, dim=1))",
    # 白黒の画像の, 色の軸をまとめる計算
    "mean(mean(abs(conv(絵, C, pad=1)), dim=1)) + mean(sum(絵, dim=1))",
    # 番号の列を渡しても, 正しく計算できる式
    "ce(P(one_hot(今, 25)), 向き)"
])
def test_right_axes_are_accepted(formula: str) -> None:
    """
    つもりのとおりに計算できる式には, 確認を求めない
    """
    assert read(formula) == ([], [])


@pytest.mark.parametrize(("formula", "changes"), [
    ("mean(sum(Q(状態) * one_hot(向き, 4), dim=1))",
     {"one_hot(向き, 4)": "one_hot(向き[:, 0], 4)"}),
    ("mean(R(cat(one_hot(今, 25), one_hot(向き, 4), dim=1)))",
     {"one_hot(今, 25)": "one_hot(今[:, 0], 25)",
      "one_hot(向き, 4)": "one_hot(向き[:, 0], 4)"}),
    ("mean(S(cat(状態, one_hot(向き, 4), dim=1)))",
     {"one_hot(向き, 4)": "one_hot(向き[:, 0], 4)"}),
])
def test_columns_of_numbers_are_told_where_sizes_differ(
    formula: str, changes: dict
) -> None:
    """
    番号の列をそのまま渡したために大きさが合わない式では, 列を選ぶ書き方を伝える
    """
    (fault,), notes = read(formula)
    assert "と書くと、長さ 1 の軸が残らず、大きさがそろいます。" in fault
    for before, after in changes.items():
        assert f"{before} を「{after}」" in fault
        formula = formula.replace(before, after)
    assert notes == [] and read(formula) == ([], [])


def test_the_cause_of_other_faults_is_told() -> None:
    """
    まとまらずに残った値のために後の計算の大きさが合わないときは, 元の所を伝える.
    番号の列を直しても合わない式では, 今までどおりの文にする
    """
    (fault,), _ = read("mse(sum(E[人] * F[店], dim=1), 点)")
    assert "(件数 x 1) は、大きさが違うので計算できません。E[人] * F[店] " in fault
    assert fault.endswith("F[店] を「F[店[:, 0]]」と書きます。")
    (fault,), _ = read("mean(P(one_hot(今, 25)) * one_hot(向き[:, 0], 3))")
    assert "one_hot(" in fault and "「" not in fault


def test_the_line_with_the_calculation_is_told() -> None:
    """
    番号の印に名前を付けた課題では, 計算した行で確認を求め, 印の書き方を伝える
    """
    reading = read_compose(
        "P: モデル 25 -> 4\n印 = one_hot(今, 25)\n先 = max(P(印), dim=1)",
        "a: mean(先)", uses="向き: argmax(P(印), dim=1)", data={"今": [1]}
    )
    assert reading.faults == []
    assert [(note.field, note.line) for note in reading.notes] == [
        ("names", 3), ("uses", 1)
    ]
    for note in reading.notes:
        assert "one_hot(今, 25) を「one_hot(今[:, 0], 25)」と書" in note.message


def test_tasks_are_not_noticed() -> None:
    """
    テストの課題には, 間違って確認を求めない (写せる見本は test_compose_guide.py
    で確かめる)
    """
    shapes = {**SHAPES, "scene": SCENE}
    readings = [
        *(read_compose(**dict(zip(FIELDS, texts)), data=shapes.get(name))
          for name, texts in FORMULAS.items()),
        *(read_compose(**dict(zip(FIELDS, texts)), data=data)
          for *texts, data in TASKS.values())
    ]
    assert [reading.faults for reading in readings] == [[]] * len(readings)
    assert "値が 1 つしかありません" not in str([
        reading.notes for reading in readings
    ])


def write_walks(path: Path) -> None:
    """
    迷路をでたらめに歩いた記録を書く関数

    Parameters
    ----------
    path: Path
        表のファイル

    Returns
    ----------
    None
    """
    draws, rows = np.random.default_rng(0), []
    starts = [(row, column) for row in range(5) for column in range(5)
              if (row, column) not in WALLS | {GOAL}]
    for _ in range(600):
        here = starts[draws.integers(len(starts))]
        for _ in range(12):
            turn = int(draws.integers(4))
            there = tuple(int(place + step)
                          for place, step in zip(here, MOVES[turn]))
            if there in WALLS or not all(0 <= place < 5 for place in there):
                there = here
            rows.append((5 * here[0] + here[1], turn,
                         5 * there[0] + there[1], int(there == GOAL)))
            here = there
            if here == GOAL:
                break
    pd.DataFrame(rows, columns=["今のマス", "向き", "次のマス", "着いた"]).to_csv(
        path, index=False
    )


def test_train_after_the_noticed_lines_are_fixed(tmp_path: Path) -> None:
    """
    歩いた記録だけから迷路の進み方を学ぶ課題では, 書き出す前に直す所と確認を伝え
    る. 勧めた書き方に直すとどちらも消え, 左上のマスから出口までの歩数に合う良さに
    なる
    """
    for module in (*TRAINING, "ml_eda"):
        pytest.importorskip(module)
    write_walks(tmp_path / "walks.csv")
    problem = composed("transport", tmp_path / "walks.csv",
                       tmp_path / "copies")
    texts, told = dict(zip(FIELDS, WALK)), []
    for _ in range(5):
        for part, text in texts.items():
            problem = answer(problem, f"{PART}.compose.{part}", text)
        reading = read_composed(problem)
        assert (project_error(problem) is None) == (not reading.faults)
        for found in (reading.faults or reading.notes)[:1]:
            told.append((bool(reading.faults), found.field, found.line))

            # 案内の書き方を, 元の行にそのまま写す
            for before, after in re.findall(
                r"(one_hot\([^()]*\)) を「([^」]*)」", found.message
            ):
                part = next(part for part in texts if before in texts[part])
                texts[part] = texts[part].replace(before, after)

            # 目標は学習中のモデルを追いかけるモデルが出すので, 差は学習の初めに
            # も小さい. 時点を選ぶ値も書く
            if "学習中のモデルを追いかけるモデルが出した値から計算する" in (
                found.message
            ):
                assert "(小さいほど良い、最良の時点を選ぶ)" in found.message
                texts["measures"] += CHOSEN

    # まとまらなかった値を件ごとの数と計算する 2 つの行は, 計算できないので直す
    # 所. 時点を選ぶ値の無い式と, 番号を選ぶだけの行は確認
    assert told == [(True, "names", 4), (True, "terms", 1),
                    (False, "terms", 1), (False, "uses", 1)]
    assert compose_notes(problem) == []

    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    path, = (project / "outputs").glob("*/*/*/evaluations/measures.*")
    row, = json.loads(path.read_text("utf-8"))["rows"]

    # 左上のマスから出口までは 8 歩なので, 良さは 0.9 の 7 乗
    assert abs(row["左上のマスの良さ"] - 0.9 ** 7) < 0.05
