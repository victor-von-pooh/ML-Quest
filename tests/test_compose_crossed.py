"""
式で組み立てる役割の, 行と列の数が同じ表を行ごとにまとめた値で割る式に, 書き出す
前に確認を求めることを確認するテスト
"""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from composed import FORMULAS, composed
from ml_quest import answer, make_project, project_error
from ml_quest.compose import read_compose
from ml_quest.compose_language_drafts import DRAFTS
from ml_quest.compose_lines import FIELDS, Reading
from ml_quest.compose_role import compose_notes
from ml_quest.questions import PART
from shared import TRAINING
from test_compose_draws import SCENE
from test_compose_examples import SHAPES
from test_compose_language import COLUMNS
from test_compose_uses import TASKS

# 運ぶ元と行き先の数が同じ表, 数の違う表, 点どうしの近さの表
SQUARE = ("量: 求める 3 x 3, 1..9\n表: 求める 3 x 4, 1..9\n"
          "近さ = exp(-dist(表, 表)^2)\n合計 = sum(量, dim=1)\n"
          "半分 = 量 / 2\n")
TERM = "a: sum(({})^2) + sum(量) + sum(表) + sum(合計) + sum(近さ) + sum(半分)"

# 運ぶ元の量を行ごとに分ける計画. 運ぶ元と行き先が 3 つずつある
PLAN = ("供給: [[3], [5], [2]]\n需要: 3, 4, 3\n"
        "費用: [[1, 3, 5], [4, 2, 1], [2, 6, 3]]\nz: 求める 3 x 3\n"
        "量 = 供給 * exp(z) / sum(exp(z), dim=1)",
        "運ぶ費用: sum(費用 * 量)\n届ける: sum(量, dim=0) = 需要",
        "費用の合計: sum(費用 * 量)\n"
        "運ぶ元のずれ: max(abs(sum(量, dim=1) - 供給[:, 0]))", "運ぶ量: 量")


def crossed(reading: Reading) -> list[str]:
    """
    行ごとにまとめた値を列にそろえていることを伝える文を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    texts: list[str]
        文 (無ければ空)
    """
    texts = [note.message for note in reading.notes
             if "1 列目に 1 行目" in note.message]

    return texts


@pytest.mark.parametrize(("formula", "before", "words"), [
    ("量 / sum(量, dim=1)", "sum(量, dim=1)",
     "量 と sum(量, dim=1) の計算では、1 列目に 1 行目の合計、2 列目に 2 行"
     "目の合計を使います。行ごとの割合なら、"),
    ("量 / sum(量, dim=-1)", "sum(量, dim=-1)", "行ごとの割合なら、"),
    ("量 - mean(量, dim=1)", "mean(量, dim=1)",
     "1 行目の平均、2 列目に 2 行目の平均を使います。行ごとに計算するなら、"),
    ("量 / norm(量, dim=1)", "norm(量, dim=1)", "1 行目をまとめた値、"),
    ("量 >= max(量, dim=1)", "max(量, dim=1)", "1 行目の最大、"),
    ("1 / sum(量, dim=1) * 量", "sum(量, dim=1)", "行ごとに計算するなら、"),
    ("log(量) - log(sum(量, dim=1))", "sum(量, dim=1)",
     "行ごとに計算するなら、"),
    # 元の表が同じなら, まとめる前に足したり掛けたりしていても見つける
    ("表[:, :1] * 量 / sum(表[:, :1] * 量, dim=1)",
     "sum(表[:, :1] * 量, dim=1)", "行ごとの割合なら、"),
    ("(量 + eye(3)) / sum(量 + eye(3), dim=1)", "sum(量 + eye(3), dim=1)",
     "行ごとの割合なら、"),
    ("量 / sum(半分, dim=1)", "sum(半分, dim=1)", "行ごとの割合なら、"),
    # 対称な表でも, 行ごとの割合にはならず, 列ごとの割合になる
    ("近さ / sum(近さ, dim=1) @ 表", "sum(近さ, dim=1)",
     "行ごとの割合なら、"),
    # 片方だけを直した式では, 残った方を伝える
    ("(量 - mean(量, dim=1)) / std(量, dim=1, keepdim=True)",
     "mean(量, dim=1)", "行ごとに計算するなら、"),
])
def test_rows_matched_to_columns_are_noticed(
    formula: str, before: str, words: str
) -> None:
    """
    行と列の数が同じ表を, 行ごとにまとめた値で割ると, 1 列目を 1 行目の値で割
    る. エラーにならないので, 止めずに確認を求める
    """
    reading = read_compose(SQUARE, TERM.format(formula))
    note, = reading.notes
    after = f"{before[:-1]}, keepdim=True)"
    assert reading.faults == [] and words in note.message
    assert f"なら、{before} を「{after}」と書きます。" in note.message
    assert note.message.endswith("このままで構いません。")

    # 勧めた書き方にすると, 直す所も確認を求める所も無くなる
    fixed = read_compose(SQUARE, TERM.format(formula.replace(before, after)))
    assert fixed.faults == fixed.notes == []


def test_products_of_both_totals_are_noticed() -> None:
    """
    行の合計と列の合計の積で割る式 (相互情報量など) では, 両方の直し方を伝える
    """
    formula = "量 * log(量 / (sum(量, dim=1) * sum(量, dim=0)))"
    note, = read_compose(SQUARE, TERM.format(formula)).notes
    changes = [(f"sum(量, dim={axis})", f"sum(量, dim={axis}, keepdim=True)")
               for axis in (1, 0)]
    assert "行と列の組ごとに計算するなら、{} を「{}」、{} を「{}」と書".format(
        *changes[0], *changes[1]
    ) in note.message
    for before, after in changes:
        formula = formula.replace(before, after)
    fixed = read_compose(SQUARE, TERM.format(formula))
    assert fixed.faults == fixed.notes == []


@pytest.mark.parametrize("formula", [
    # 行にそろえた割合と, 列ごとの割合と, 全体の割合
    "量 / sum(量, dim=1, keepdim=True)", "量 / sum(量, dim=0)",
    "量 / sum(量, dim=0, keepdim=True)", "量 / sum(量)",
    "softmax(量, dim=1)", "近さ / sum(近さ, dim=0)",
    # 転置した表では, 列が元の行になる
    "transpose(transpose(量) / sum(量, dim=1))",
    # 次数の行列から引く式と, 両側を次数の平方根で割る式
    "合計 * eye(3) - 量", "量 / sqrt(合計) / sqrt(stack(合計, dim=1))",
    "近さ / sqrt(sum(近さ, dim=1)) / sqrt(sum(近さ, dim=1, keepdim=True))",
    # 行の平均と列の平均の両方を引く式
    "近さ - mean(近さ, dim=1) - mean(近さ, dim=1, keepdim=True) + mean(近さ)",
    # まとめた値どうし, 1 行だけを選んだ計算, 行列の積
    "sum(量, dim=1) - sum(量, dim=0)", "sum(量, dim=1) * sum(量, dim=0)",
    "量[0] / 合計", "量 @ 合計",
    # 別の表から作った, 列ごとの重み
    "量 * sum(表, dim=1)", "近さ / norm(表, dim=1)",
])
def test_right_tables_are_accepted(formula: str) -> None:
    """
    行と列の数が同じでも正しい式には, 確認を求めない
    """
    reading = read_compose(SQUARE, TERM.format(formula))
    assert reading.faults == reading.notes == []


def test_rows_are_noticed_where_they_are_written() -> None:
    """
    途中の量, 繰り返しの中の式, 学習の後に使う値では, 計算した行で 1 回ずつ確認
    を求める (繰り返しの中と外の両方で使う行も 1 回だけ). 件ごとの値から作った表
    でも見つける
    """
    reading = read_compose(
        "量: 求める 3 x 3, 1..9\n合計 = sum(量, dim=1)\n割合 = 量 / 合計\n"
        "K: 5 回, 始め 量, 次 割合 * K / sum(K, dim=1)",
        "a: sum(割合^2) + sum(K[-1])\nb: sum(割合) = 3",
        uses="使う割合: 量 / 合計"
    )
    assert reading.faults == []
    assert [(note.field, note.line) for note in reading.notes] == [
        ("names", 3), ("names", 4), ("uses", 1)
    ]
    assert "量 と 合計 の計算では、" in reading.notes[0].message
    near = read_compose(
        "近さ = exp(-dist(x, x)^2)\nf: モデル x -> 1",
        "a: mse(f(x), 近さ / sum(近さ, dim=1) @ y)", data={"x": [2], "y": [1]}
    )
    assert len(crossed(near)) == 1 and near.faults == []


def test_other_tables_stop_as_before() -> None:
    """
    行と列の数が違う表では計算できないので, 直す所だけを伝える
    """
    reading = read_compose(SQUARE, TERM.format("sum(表 / sum(表, dim=1))"))
    fault, = reading.faults
    assert "大きさが違うので計算できません。" in fault.message
    assert "「sum(表, dim=1, keepdim=True)」と書くと" in fault.message
    assert reading.notes == []


@pytest.mark.parametrize(("formula", "line"), [
    ("sum(差 / reshape(dist(p) + eye(3), 3, 3, 1)^3, dim=1)", "dist(p)"),
    ("1 / (dist(p)^2 + eye(3))", "dist(p)^2"),
    ("sum(差, dim=2) / dist(p)", "dist(p)"),
    ("where(sum(差^2, dim=2) <= dist(p), 1, 0)", "dist(p)"),
    ("dist(p, p) * dist(p)", "dist(p)"),
])
def test_pairs_of_three_points_are_noticed(formula: str, line: str) -> None:
    """
    点が 3 つだと, 2 点の組の並びと点どうしの表の大きさが偶然合う. 点が 4 つのと
    きに直す所として出る書き方を, 確認を求める文で伝える
    """
    names = ("p: 求める 3 x 3\n"
             "差 = reshape(p, 3, 1, 3) - reshape(p, 1, 3, 3)\n")
    term = "a: sum(({})^2) + sum(差^2)"
    reading = read_compose(names, term.format(formula))
    note, = reading.notes
    assert reading.faults == [] and f" と {line} の計算は" in note.message
    assert "全ての点どうしの表にするなら、dist(p, p) と書きます。" in note.message
    fixed = read_compose(names, term.format(
        formula.replace("dist(p)", "dist(p, p)")
    ))
    assert fixed.faults == fixed.notes == []

    # 点が 4 つなら, 書き出す前に止まる
    wide = read_compose(names.replace("3 x 3", "4 x 3").replace("3, 1", "4, 1")
                        .replace("1, 3", "1, 4"), term.format(
        formula.replace("eye(3)", "eye(4)").replace("3, 3, 1", "4, 4, 1")
    ))
    assert wide.faults != []


def test_pairs_of_three_points_in_a_loop() -> None:
    """
    3 つの星の動きのように, 途中の量を通して繰り返しの中で使う式でも見つける
    """
    reading = read_compose(
        "p: 求める 3 x 2\n離れ = dist(r) + 0.01\n"
        "差 = reshape(r, 3, 1, 2) - reshape(r, 1, 3, 2)\n"
        "引く力 = sum(差 / reshape(離れ + eye(3), 3, 3, 1)^3, dim=1)\n"
        "r: 9 回, 始め p, 次 r - 0.01 * 引く力", "a: sum(r[-1]^2)"
    )
    note, = reading.notes
    assert reading.faults == [] and (note.field, note.line) == ("names", 4)
    assert "dist(r, r) と書きます。" in note.message


@pytest.mark.parametrize("formula", [
    # 組ごとの値, まとめた値, 点どうしの表
    "relu(1 - dist(p))", "sum(dist(p)) * eye(3)", "dist(p, p) + eye(3)",
    # 組ごとの向きの, 座標 x 組 の表と 組 x 座標 の表
    "transpose(辺) / dist(p)", "辺 / reshape(dist(p), 3, 1)",
    # 組ごとの重みを列に並べた表
    "重み * dist(p)", "sum(重み * dist(p), dim=1)",
])
def test_right_pairs_of_three_points_are_accepted(formula: str) -> None:
    """
    2 点の組を 1 回ずつ使う正しい式には, 点が 3 つでも確認を求めない
    """
    reading = read_compose(
        "p: 求める 3 x 3\n重み: 求める 3 x 3\n"
        "辺 = stack(p[1] - p[0], p[2] - p[0], p[2] - p[1])",
        f"a: sum(({formula})^2) + sum(重み^2) + sum(辺^2)"
    )
    assert reading.faults == reading.notes == []


def test_drafts_and_tasks_are_not_noticed() -> None:
    """
    下書きとテストの課題には, 間違って確認を求めない (写せる見本は
    test_compose_guide.py で確かめる)
    """
    shapes = {**SHAPES, "scene": SCENE}
    readings = [
        *(read_compose(**dict(zip(FIELDS, texts)), data=shapes.get(name))
          for name, texts in FORMULAS.items()),
        *(read_compose(**{name: draft.get(name) for name in FIELDS},
                       data=COLUMNS) for draft in DRAFTS.values()),
        *(read_compose(**dict(zip(FIELDS, texts)), data=data)
          for *texts, data in TASKS.values())
    ]
    assert [reading.faults for reading in readings] == [[]] * len(readings)
    assert [crossed(reading) for reading in readings] == [[]] * len(readings)


def test_train_after_the_noticed_row_is_fixed(tmp_path: Path) -> None:
    """
    運ぶ元と行き先の数が同じ計画では, 書き出す前に確認を求める. 勧めた書き方に
    直すと確認が消え, 学習した計画は, 運ぶ元の量をちょうど使い切る
    """
    problem = composed("transport")
    for part, text in zip(FIELDS, PLAN):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    (key, text), = compose_notes(problem)
    assert key == f"{PART}.compose.names" and "5 行目" in text
    assert project_error(problem) is None

    before = "sum(exp(z), dim=1)"
    after = "sum(exp(z), dim=1, keepdim=True)"
    assert f"{before} を「{after}」と書きます。" in text
    problem = answer(problem, f"{PART}.compose.names",
                     PLAN[0].replace(before, after))
    assert compose_notes(problem) == []

    for module in TRAINING:
        pytest.importorskip(module)
    make_project(problem, tmp_path / "project")
    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=60"],
                          cwd=tmp_path / "project", capture_output=True,
                          text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    path, = (tmp_path / "project/outputs").glob("*/*/*/evaluations/measures.*")
    row, = json.loads(path.read_text("utf-8"))["rows"]

    # 整数の計画を全て試した最良は 18. 直す前の式では, 運ぶ元の量が 1 より大きく
    # ずれたまま, 18 より安い計画で学習が終わる
    assert 17.9 < row["費用の合計"] < 18.6
    assert row["運ぶ元のずれ"] < 1e-3
