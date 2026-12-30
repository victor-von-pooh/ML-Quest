"""
役割「式で組み立てる」の, 測った値を渡す行で, 渡した値にもう一度乱数を混ぜる式を
伝える文を確認するテスト
"""

from typing import Optional

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Fault

# 雑音を足した観測から元の値に戻す課題と, 拡散モデルの混ぜ方と, 小さくするもの
SEEN = "観測 = {}\nR: モデル 観測 -> 3"
NEAR = "差: mse(R(観測), 元)"
MIXED = ("t = {}\na = cos(1.5 * t)\nb = sin(1.5 * t)\n雑音 = noise(元)\n"
         "混ぜた = a * 元 + b * 雑音\nE: モデル 混ぜた, t -> 3\n")
BACK = "戻し = (混ぜた - b * E(混ぜた, t)) / a"
GUESS = "差: mse(E(混ぜた, t), 雑音)"

# 文の一部
ADDED = "もう一度雑音を足します。"
SCALED = "乱数を掛けます。"


def told(names: str, term: str, uses: str) -> Optional[Fault]:
    """
    渡す値についての文を返す関数

    Parameters
    ----------
    names: str
        式で使うものの行
    term: str
        小さくするものの行
    uses: str
        学習の後に使う値の行

    Returns
    ----------
    note: Optional[Fault]
        渡す値についての, ただ 1 つの文 (無ければ None)
    """
    reading = read_compose(
        names, term, data={"元": [3], "条件": [2]}, uses=uses
    )
    found = [note for note in [*reading.faults, *reading.notes]
             if note.field == "uses"]
    assert len(found) < 2 and not [
        fault for fault in reading.faults if fault.field != "uses"
    ]

    return found[0] if found else None


@pytest.mark.parametrize(("line", "part"), [
    ("元 + 0.1 * noise(元)", ADDED),
    ("元 - 0.1 * noise(元)", ADDED),
    ("clip(0.5 * 元 + 0.1 * noise(元), -1, 1)", ADDED),
    # 明るさで大きさの変わる雑音を, 1 行で書いても, 別の行に書いても
    ("元 + 0.1 * abs(元) * noise(元)", ADDED),
    ("元 + ゆれ\nゆれ = 0.1 * abs(元) * noise(元)", ADDED),
    ("元 + ゆれ\nゆれ = 0.1 * noise(元)", ADDED),
    # 掛けるだけの式は, 雑音を足すとは言わない
    ("元 * (1 + 0.1 * noise(元))", SCALED),
    ("元 * (uniform_noise(元) > 0.5)", SCALED)
])
def test_noise_on_measured_values_is_told(line: str, part: str) -> None:
    """
    渡した値に乱数を足すか掛ける課題では, 測った値に当たる名前を渡す行を出し, 写す
    と何も伝えない

    Parameters
    ----------
    line: str
        観測の式 (と, 前に置く行)
    part: str
        伝える文の一部
    """
    first, _, before = line.partition("\n")
    names = "\n".join(filter(None, [before, SEEN.format(first)]))
    note = told(names, NEAR, "戻した (元 を渡す): R(観測)")
    assert note is not None and "観測 の式が" in note.message
    assert part in note.message
    assert note.example == "戻した (観測 を渡す): R(観測)"
    assert told(names, NEAR, note.example) is None


@pytest.mark.parametrize(("names", "term", "uses"), [
    # 条件と乱数から絵を作る. 乱数をモデルに渡す
    ("G: モデル 8, 2 -> 3\n絵 = G(noise(条件[:, :1] * ones(1, 8)), 条件)",
     "差: mse(絵, 元)", "作った (条件 を渡す): 絵"),
    ("入れる = cat(条件, noise(条件), dim=1)\nG: モデル 入れる -> 3\n絵 = G",
     "差: mse(絵, 元)", "作った (条件 を渡す): 絵"),
    # 乱数から始めて, 雑音を足しながら少しずつ動かす
    ("V: モデル 2, 2 -> 2\nx: 9 回, 始め noise(条件), "
     "次 x + 0.1 * V(x, 条件) + 0.1 * noise(x)", "差: mse(x[-1], 元[:, :2])",
     "作った (条件 を渡す): x[-1]"),
    # 渡した値に雑音を足した所から始めて作り直す
    (MIXED.format("uniform_noise(元[:, :1])") + "x: 9 回, 始め 元 + noise(元), "
     "次 x - 0.1 * E(x, 0 * 元[:, :1])", GUESS, "作り直した (元 を渡す): x[-1]"),
    # 行動に乱数を足して試す
    ("P: モデル 2 -> 2\n行動 = tanh(P(条件) + 0.1 * noise(条件))",
     "差: mse(行動, 元[:, :2])", "動き (条件 を渡す): 行動"),
    ("P: モデル 2 -> 2\ns: 9 回, 始め 条件, 次 s + 0.1 * P(s) + 0.1 * noise(s)",
     "差: mse(s[-1], 元[:, :2])", "動き (条件 を渡す): s[-1]")
], ids=["draw", "joined", "steps", "again", "action", "moves"])
def test_other_draws_are_not_told(names: str, term: str, uses: str) -> None:
    """
    モデルに渡す乱数, 繰り返しの始めの乱数, モデルの答えに足す乱数では伝えない

    Parameters
    ----------
    names: str
        式で使うものの行
    term: str
        小さくするものの行
    uses: str
        学習の後に使う値の行
    """
    assert told(names, term, uses) is None


@pytest.mark.parametrize("time", [
    "uniform(256, 1)", "uniform_noise(元[:, :1])"
])
def test_only_the_time_is_needed(time: str) -> None:
    """
    拡散モデルで混ぜた値から戻す課題では, 混ぜる前の値を渡すと混ぜた値を, 混ぜた値
    だけを渡すと時刻を渡すように伝え, 時刻から計算できる割合は求めない

    Parameters
    ----------
    time: str
        時刻の式
    """
    names, line = MIXED.format(time) + BACK, "戻した ({} を渡す): 戻し"
    note = told(names, GUESS, line.format("元"))
    assert note is not None and f"混ぜた の式が{ADDED}" in note.message
    assert note.example == line.format("混ぜた")
    note = told(names, GUESS, note.example)
    assert note is not None and note.example == line.format("混ぜた, t")
    assert told(names, GUESS, note.example) is None


def test_the_mark_is_needed_and_not_its_draw() -> None:
    """
    隠す印を作るためだけに引いた乱数は求めず, 印だけを渡すように伝えること

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = ("乱 = uniform_noise(元)\n印 = 乱 > 0.5\n隠した = 元 * 印\n"
             "R: モデル 3, 3 -> 3")
    term = "差: mse(R(隠した, 1.0 * 印), 元)"
    note = told(names, term, "戻した (隠した を渡す): R(隠した, 1.0 * 印)")
    assert note is not None
    assert note.example == "戻した (隠した, 印 を渡す): R(隠した, 1.0 * 印)"
    assert told(names, term, note.example) is None


def test_noise_inside_a_model_is_told() -> None:
    """
    モデルに渡す所で雑音を足す式では, 足す式を別の行に書くように伝えること

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = "R: モデル 3 -> 3\n戻し = R(元 + 0.1 * noise(元))"
    note = told(names, "差: mse(戻し, 元)", "戻した (元 を渡す): 戻し")
    assert note is not None and not note.example
    assert "戻し の式が、モデルに渡す所で雑音を足します。" in note.message
    fixed = "観測 = 元 + 0.1 * noise(元)\nR: モデル 3 -> 3\n戻し = R(観測)"
    assert told(
        fixed, "差: mse(戻し, 元)", "戻した (観測 を渡す): 戻し"
    ) is None
