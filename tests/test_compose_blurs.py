"""
役割「式で組み立てる」の, 値をぼかす関数 blur の書き方の確認と, ぼかした絵から順に
合わせる課題の学習を確かめるテスト
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ml_quest import attach_data, make_project
from ml_quest.compose import read_compose
from ml_quest.compose_shapes import OUTSIDE, Shapes
from ml_quest.folder_pairs import FOLDERS_OPTION, PAIR_WAY
from ml_quest.formula_syntax import parse_formula
from test_compose_training import export_dataset
from test_folder_pairs import TRAINING, started, written

DATA = {"image": [3, 32, 32], "before": [3, 32, 32], "slice": [32, 32],
        "wave": [64], "long": [16000], "y": [1], "焦点": [1]}
WIDTHS = {"幅": "幅: 求める 1, 0.1..20, 始め 1", "三": "三: 求める 3, 0.1..5",
          "四": "四: 求める 4, 0.1..5"}


def read_blur(formula: str, names: str = ""):
    """
    ぼかした値に数を掛けて, 決まった値に近づける課題を読む関数

    Parameters
    ----------
    formula: str
        blur の式
    names: str = ""
        広がりの行 (空なら, WIDTHS のうち式で使うもの)

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    rows = names or "\n".join(
        line for name, line in WIDTHS.items() if name in formula
    )
    reading = read_compose(
        f"k: 求める 1\n{rows}", f"差: mean((({formula}) * k - 1)^2)", data=DATA
    )

    return reading


@pytest.mark.parametrize("formula", [
    # 1 件の中だけをぼかす
    "blur(image, 2)", "blur(image, [2, 1])", "blur(image, 三)",
    "blur(image, 幅)", "blur(image, cat(幅, 2 * 幅))", "blur(image[0], 2)",
    "blur(slice, 2)", "blur(wave, 2, dim=1)", "blur(wave, [0, 2])",
    "blur(image, 8 * relu(1 - progress / 0.6))", "blur(image, mean(焦点))",

    # 順に並ぶ行をならすと書いた式と, 何もぼかさない式
    "blur(y, 2, dim=0)", "blur(wave, 2, dim=0)", "blur(long, 0, dim=1)"
])
def test_blurred_values_keep_their_size(formula: str) -> None:
    """
    ぼかした値の大きさは元のままで, 合っている書き方には何も伝えない
    """
    reading = read_blur(formula)
    assert reading.faults == reading.unfit == reading.notes == []
    tree = parse_formula(formula, (), True)
    shapes = Shapes(reading, DATA, OUTSIDE)
    assert shapes.tree(tree) == shapes.tree(tree.args[0])


@pytest.mark.parametrize("formula, words", [
    # 件ごとに違う広がり
    ("blur(image, 焦点)", "焦点 (件数 x 1) は、件ごとに違う値です。blur は、全て"
                        "の件を同じ広がりでぼかします (件ごとに違う広がりでぼか"
                        "す書き方は、今はありません)。"),
    ("blur(image, 焦点[:, 0])", "焦点[:, 0] (件数) は、件ごとに違う値です。"),
    ("blur(slice, 焦点[:, 0])", "焦点[:, 0] (件数) は、件ごとに違う値です。"),

    # 件の並ぶ軸もぼける書き方
    ("blur(wave, 2)", "wave (件数 x 64) の件数の軸もぼけて、別の件の値が混ざりま"
                      "す。1 件の中だけをぼかすなら「blur(wave, 2, dim=1)」、順に"
                      "並ぶ行を前後の行とならすなら「blur(wave, 2, dim=0)」と"),
    ("blur(y, 2)", "混ざります。順に並ぶ行を前後の行とならすなら"
                   "「blur(y, 2, dim=0)」と"),
    ("blur(wave[:, 0], 2)", "「blur(wave[:, 0], 2, dim=0)」と"),
    ("blur(wave, [1, 2])", "「blur(wave, 2, dim=1)」、順に並ぶ行を前後の行とならす"
                           "なら「blur(wave, 1, dim=0)」と"),
    ("blur(slice, [1, 2, 3])", "「blur(slice, [2, 3])」、順に並ぶ行を前後の行と"),
    ("blur(slice, 三)", "「blur(slice, 三[1:])」、順に並ぶ行を前後の行とならすなら"
                        "「blur(slice, 三[0], dim=0)」と"),

    # 広がりの数と軸の数, 並べ方, 長さ
    ("blur(wave, [1, 2, 3])", "広がり [1, 2, 3] (3) の数が、ぼかす軸の数と合いませ"
                              "ん。wave (件数 x 64) の最後の軸だけなら "
                              "blur(wave, 2, dim=1) のように"),
    ("blur(image[0], 四)", "最後の 2 つの軸を同じ広がりでぼかすなら "
                           "blur(image[0], 2)、別の広がりでぼかすなら "
                           "blur(image[0], [2, 1])、最後の軸だけなら "
                           "blur(image[0], 2, dim=2) のように"),
    ("blur(wave, [1, 2], dim=1)", "ぼかす軸の数と合いません。"),
    ("blur(image, [幅, 2 * 幅])", "「cat(幅, 2 * 幅)」と書くと、2 個の広がりが並び"
                                "ます。"),
    ("blur(wave, 2, dim=2)", "dim=2 に当たる軸がありません。"),
    ("blur(y, 2, dim=1)", "値が 1 つしか無い軸に沿ってぼかすので、元の値のままで"
                          "す。先頭の軸に沿ってぼかすなら、「blur(y, 2, dim=0)」"
                          "と書いてください。"),
    ("blur(3, 2)", "3 は 1 つの数です。"),
    ("blur(long, 2, dim=1)", "1 つの軸に並ぶ値が 4,096 個までです (long (件数 x "
                             "16000))。")
])
def test_blurred_axes_are_told(formula: str, words: str) -> None:
    """
    別の件の値が混ざる書き方と, 学習の始めに止まる書き方は, 書き出す前に伝える
    """
    reading = read_blur(formula)
    [fault] = [*reading.faults, *reading.unfit]
    assert words in fault.message


@pytest.mark.parametrize("names, width, words, example", [
    ("幅: 求める 1, 0..50, 始め 0", "幅", "幅 は、0 から始まります。",
     "幅: 求める 1, 0.1..50, 始め 1"),
    ("幅: 求める 1, 始め 0.02", "幅", "幅 は、0.02 から始まります。",
     "幅: 求める 1, 0.1..20, 始め 1"),
    ("幅: 求める 1, 0..0.02", "幅", "0.02 以下の値から始まります。",
     "幅: 求める 1, 0.1..2, 始め 1"),
    ("幅: 求める 2, 始め [2, 0]", "幅", "0 から始まります (一部の軸)。",
     "幅: 求める 2, 0.1..20, 始め 1"),
    ("t: 求める 1, 始め 0\nu: 求める 1, 始め 2", "cat(t, u)",
     "0 から始まります (一部の軸)。", ""),
    ("s: 求める 1, 始め 0\n幅 = 4 * s", "幅", "s の始めの値を書いてください。",
     ""),
    ("s: 求める 1, 始め 0", "s * (1 - progress)", "0 から始まります。", ""),

    # 範囲を書かなければ, 始めの乱数の半分は 0 より小さい
    ("幅: 求める 1", "幅", "幅 は、0 より小さい値から始まることがあります。",
     "幅: 求める 1, 0.1..20, 始め 1"),
    ("幅: 求める 1, -5..5", "幅", "0 より小さい値から始まることがあります。",
     "幅: 求める 1, 0.1..5, 始め 1"),
    ("s: 求める 1\n幅 = 4 * s", "幅", "s の範囲と始めの値を書いてください。", "")
])
def test_still_widths_are_told(
    names: str, width: str, words: str, example: str
) -> None:
    """
    求める広がりが, ぼかさない値から始まる書き方を伝える. 伝えた例のとおりに書く
    と, 何も伝えない
    """
    formula = f"blur(before, {width}) - image"
    [fault] = read_blur(formula, names).faults
    assert words in fault.message
    assert "0.025 以下の間は何もぼかさず" in fault.message
    assert fault.example == example
    if example:
        reading = read_blur(formula, example)
        assert reading.faults == reading.notes == []


@pytest.mark.parametrize("names, width", [
    ("幅: 求める 1, 0..20", "幅"), ("幅: 求める 1, 0..20, 始め 0.03", "幅"),
    ("幅: 求める 1, 0 以上", "幅"), ("幅: 求める 2, 始め [2, 1]", "幅"),
    ("s: 求める 1\n幅 = exp(s)", "幅"), ("s: 求める 1\n幅 = softplus(s)", "幅"),
    ("s: 求める 1", "abs(s)"), ("s: 求める 1, 始め 0", "s + 4 * (1 - progress)"),
    ("s: 求める 1, 0.1..9, 始め 4", "s * (1 - progress / 0.6)"),
    ("s: 求める 1, 0..9, 始め 4", "s * progress"),

    # ほかの式からも動く値
    ("幅: 求める 1, 始め 0\n近い = mean((幅 - 3)^2)", "幅) + 近い - blur(image, 1")
])
def test_moving_widths_are_not_told(names: str, width: str) -> None:
    """
    ぼかす値から始まる広がりと, ほかの式からも動く広がりには, 何も伝えない
    """
    reading = read_blur(f"blur(before, {width}) - image", names)
    assert reading.faults == reading.notes == []


@pytest.mark.parametrize("name, words", [
    ("gaussian_blur(image, 9, 2)", "blur(x, 2)"),
    ("gaussian_filter(image, 2)", "blur(x, 2)")
])
def test_other_names_are_told(name: str, words: str) -> None:
    """
    ほかのライブラリの名前で書いた人には, blur の書き方を伝える
    """
    [fault] = read_blur(name).faults
    assert words in fault.message


def test_train_finds_far_shift(tmp_path: Path) -> None:
    """
    細かい模様の 2 枚の絵を, 大きくぼかした絵から順に合わせると, 模様の大きさより
    ずっと遠いずれが見つかる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    image = pytest.importorskip("PIL.Image")

    # 3 画素ずつの, 色の違うマス. 2 枚目は, 横に 9, 縦に -6 画素ずれた所を写す
    tiles = np.random.default_rng(0).integers(0, 255, (24, 24, 3), "uint8")
    wide = tiles.repeat(3, axis=0).repeat(3, axis=1)
    source = tmp_path / "data"
    for name, top, left in (("first", 12, 12), ("second", 6, 21)):
        (source / name).mkdir(parents=True)
        image.fromarray(wide[top:top + 48, left:left + 48]).save(
            source / name / "0.png"
        )
    rows = "\n".join((
        "縦番 = reshape(arange(48), 48, 1) + zeros(48, 48)",
        "横番 = reshape(arange(48), 1, 48) + zeros(48, 48)",
        "ずれ: 求める [横, 縦], -16..16, 始め 0",
        "行き先 = reshape(stack(縦番 + ずれ[1], 横番 + ずれ[0], dim=2), 1, 48, "
        "48, 2)",
        "幅 = 8 * relu(1 - progress / 0.6)",
        "差 = resample(blur(second[0], 幅), 行き先) - blur(image[0], 幅)"
    ))
    problem = written(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies"),
        options={FOLDERS_OPTION: PAIR_WAY}
    ), (rows, "見た目: mean(sqrt(差^2 + 0.0001))"))
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=150"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [solution] = (project / "outputs/compose").glob("*/*/solution.json")
    found = json.loads(solution.read_text("utf-8"))["ずれ"]
    assert found == pytest.approx([-9, 6], abs=0.1)
