"""
役割「式で組み立てる」で, 書きかけの行や読めない行が残っていても, 問題を読んで直す所
を伝えられることのテスト
"""

from typing import Optional

import pytest

from composed import FORMULAS, composed
from ml_quest import answer, check, questions
from ml_quest.compose_lines import FIELDS, Reading
from ml_quest.compose_sure import read_written
from ml_quest.questions import PART

# 入れたデータの名前から, 1 件の形. 1 件の値が 1 つの並びの配列には, チャンネルの軸
# が付く
DATA = {"array": [1, 3], "center": [4, 3], "gap": [1]}

# loss は, モデルの答え (件数 x 1 x 1) と正解 (件数 x 1) の軸の数だけが違う. 読むと
# きに自動でそろうので, 直す所は残らない
TEXTS = {
    "names": "u: モデル 3 -> 1\n真ん中 = center[:, 0]",
    "terms": "差: mse(u(array), gap)",
    "measures": "ずれ: mean(abs(u(array)[:, 0] - gap))",
    "uses": "見込み: u(array)"
}

# 書きかけの行と, 式として読めない行
UNREAD = ["center +", "(center", "center[", "center.T", "'赤'",
          "center if 1 else 2", ""]

# 書く欄によっては読める行
SOME_READ = ["5 center", "lambda q: q", "center = 3"]


def added(field: str, line: str) -> Reading:
    """
    1 つの欄の終わりに行を足した課題を読む関数

    Parameters
    ----------
    field: str
        欄の名前
    line: str
        足す行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({**TEXTS, field: f"{TEXTS[field]}\n{line}"},
                           data=DATA)

    return reading


@pytest.mark.parametrize(("formula", "told"), [
    ("center[:, None]", None), ("np.exp(center)", None),
    ("center.sum()", "全ての件で 1 つの数になっています"),
    ("center +", "この書き方は読めません")
])
def test_used_lines_are_read_beside_uneven_loss(
    formula: str, told: Optional[str]
) -> None:
    """
    loss の軸の数をそろえるときに, 使う値の行が読めなくても止まらず, 書き直さずに読
    める行はそのまま読み, 読めない行だけを伝える
    """
    reading = added("uses", f"中心: {formula}")
    assert reading.terms["差"]["formula"] == "mse(u(array)[:, 0], gap)"
    assert [(fault.field, fault.line) for fault in reading.faults] == (
        [] if told is None else [("uses", 2)]
    )
    assert told is None or told in reading.faults[0].message


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("formula", [*UNREAD, *SOME_READ])
def test_unread_lines_are_told(field: str, formula: str) -> None:
    """
    どの欄に書きかけの行があっても, その行の直す所として伝える. 読める欄では, ほかの
    行も含めて直す所が無い
    """
    lead = "途中 = " if field == "names" else "途中: "
    number = len(TEXTS[field].splitlines()) + 1
    told = {(fault.field, fault.line)
            for fault in added(field, lead + formula).faults}
    assert (field, number) in told if formula in UNREAD else (
        told <= {(field, number)}
    )


@pytest.mark.parametrize("formula", [
    "u(x).sum()", "u(x)[:, None]", "np.exp(u(x))", "u(x) +"
])
def test_answers_are_kept_while_loss_is_uneven(
    formula: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    loss の軸の数の違いを自動でそろえられない間も, 使う値の答えを受け取り, 問いと直
    す所を画面に出せる
    """
    monkeypatch.setitem(FORMULAS, "uneven", (
        "x: 0..1\nu: モデル 1 -> 1", "差: mse(stack(u(x), dim=1), sin(x))"
    ))
    problem = answer(composed("uneven"), f"{PART}.compose.uses",
                     f"答え: {formula}")
    assert any(item["id"] == f"{PART}.compose.uses" and item["answered"]
               for item in questions(problem))
    assert any("軸の数が違うので" in item["message"]
               for item in check(problem))


@pytest.mark.parametrize("user", [
    "ずれ = u(array)[:, 0] - gap", "g: u(array)",
    "s: 4 回, 始め array[:, 0], 次 s + u(s)"
])
@pytest.mark.parametrize("line", [
    "u", "u:", "u: モデル", "u: モデル ->", "u: モデル 3 ->"
])
def test_unfinished_model_is_told(line: str, user: str) -> None:
    """
    モデルの行を書いている途中で, 途中の量, 決まっている値, 繰り返しがそのモデルを
    使い, NumPy の書き方で軸を並べ替える行もあるときに, 止まらず, モデルの行を直す所
    として伝える
    """
    turned = "並び = np.swapaxes(center, 1, 2)"
    reading = read_written({
        "names": f"{line}\n{user}\n{turned}", "terms": "差: mean(gap ** 2)",
        "measures": "", "uses": "見込み: u(array)"
    }, data=DATA)
    assert ("names", 1) in {
        (fault.field, fault.line) for fault in reading.faults
    }
    assert reading.values["並び"] == "transpose(center)"


def test_answers_are_kept_while_model_is_unfinished(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    モデルの行を終わりから 1 文字ずつ消していく間も, 答えを受け取り, 問いと直す所を
    画面に出せる
    """
    model = "u: モデル 1 -> 1"
    names = (
        "x: 0..1\n{model}\n答え = u(x)\n格子 = np.ones((2, 3))\n"
        "向き = np.swapaxes(格子, 0, 1)"
    )
    monkeypatch.setitem(FORMULAS, "turned", (
        names.format(model=model), "差: mse(答え, sin(x))"
    ))
    problem = composed("turned")
    for length in range(len("u: モデル 1 -> "), -1, -1):
        problem = answer(problem, f"{PART}.compose.names",
                         names.format(model=model[:length]))
        shown = {item["id"]: item for item in questions(problem)}
        assert shown[f"{PART}.compose.names"]["answered"]
        assert any(item["id"].startswith(f"{PART}.compose")
                   for item in check(problem))
