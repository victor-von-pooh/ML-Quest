"""
データもある課題で, 範囲から引いた座標の数を調べる書き方を, データの件の数と取り違え
ずに読むことを確認するテスト
"""

from typing import Optional

import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written

DATA = {"P": [6], "x": [1]}

# 範囲の中の点 t と, 端の点 b. p は 2 列の座標, z はデータの行ごとに引く座標, h は 32
# 個の決まった値
NAMES = ("t: 0..1\nb: 0..2\np: 2 列, 0..1\nz = uniform_noise(P[:, :1])\n"
         "h = normal(32, 6)\nu: モデル 1 -> 1")

# 件の数を使う式. 書いたまま PyTorch で計算できる
COUNTED = [
    "(u(t)^2).sum() / t.shape[0]", "(u(t)^2).sum() / len(t)",
    "(u(b)^2).sum() / b.size(0) + (u(t)^2).sum() / t.shape[0]",
    "(p^2).sum() / p.shape[0]", "(u(t)^2).sum() / (t.shape[0] - 1)",
    "(P^2).sum() / P.shape[0] + (u(t)^2).sum() / len(t)",
    "(u(z)^2).sum() / z.shape[0]", "(u(z)^2).sum() / u(z).shape[0]",
    "(h^2).sum() / h.shape[0] + u(t).mean()",
    "(u(t)[1:]^2).sum() / t[1:].shape[0]",
    "u(b) - torch.zeros(b.shape[0], 1)", "u(t) * torch.ones(len(t), 1)",
    "u(t)[:, 0] + ones(t.shape[0])", "u(t) + torch.full((len(t), 1), 0.5)",
    "torch.eye(t.shape[0]) * (u(t) @ transpose(u(t)))",
    "u(t).reshape(t.shape[0], 1)", "torch.ones(P.shape[0], 1) * u(z)"
]

# 途中の行の値を調べる式
ROWS = [
    ("s = u(t)", "(s^2).sum() / s.shape[0]"),
    ("s = torch.cat([t, u(t)], 1)", "(s^2).sum() / s.shape[0]"),
    ("s = torch.cat([b, u(b)], 1)", "s - torch.ones(s.shape[0], 2)"),
    ("s = u(t).mean() * P", "(s^2).sum() / s.shape[0]"),
    ("s = z * u(z)", "(s^2).sum() / len(s)"),
    ("s = u(t)\nw = s * t", "(w^2).sum() / len(w)")
]


def placed_reading(
    rows: str, text: str, uses: Optional[str] = None,
    data: Optional[dict] = None
) -> Reading:
    """
    座標とデータがある課題で, 書いた式を読む関数

    Parameters
    ----------
    rows: str
        式の前に書く行 (無ければ空)
    text: str
        式
    uses: Optional[str] = None
        学習の後に使う値
    data: Optional[dict] = None
        データの名前から, 1 件の形 (書かなければ DATA)

    Returns
    ----------
    reading: Reading
        読んだ行. 式の名前は 答え
    """
    given = DATA if data is None else data
    used = "".join(f" + 0 * mean({name})" for name in given)
    lines = [NAMES if given else NAMES.replace("P[:, :1]", "t"), rows,
             f"答え = {text}"]
    reading = read_written({
        "names": "\n".join(filter(None, lines)), "measures": None,
        "terms": f"小さく: mean(答え) + 0 * mean(u(t)){used}", "uses": uses
    }, data=given)

    return reading


@pytest.mark.parametrize("lines, text", [
    *(("", text) for text in COUNTED), *ROWS
])
def test_places_are_counted_by_themselves(lines: str, text: str) -> None:
    """
    座標の数とデータの件の数が違っても, 書いたまま計算した値と同じになる
    """
    torch = pytest.importorskip("torch")
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    reading = placed_reading(lines, text)
    assert not [*reading.faults, *reading.unfit]
    drawn = torch.Generator().manual_seed(0)
    model = torch.nn.Linear(1, 1)
    for points, count in ((9, 4), (3, 7), (5, 1)):
        held = {name: torch.rand(rows, width, generator=drawn)
                for name, rows, width in (
                    ("t", points, 1), ("b", points, 1), ("p", points, 2),
                    ("z", count, 1), ("h", 32, 6), ("P", count, 6))}
        values = {name: value for name, value in reading.values.items()
                  if name not in held}
        value = scope.Scope(held, book.Book(
            {"u": None}, values, reading.loops
        ), {"u": model})["答え"]
        known = {"torch": torch, "ones": torch.ones, "len": len, "u": model,
                 "transpose": torch.t, **held}
        for row in filter(None, lines.split("\n")):
            name, body = row.split(" = ")
            known[name] = eval(body.replace("^", "**"), known)
        wanted = eval(text.replace("^", "**"), known)
        assert value.shape == wanted.shape
        assert torch.allclose(value, wanted)


@pytest.mark.parametrize("data", [DATA, {}])
def test_only_the_place_of_the_value_is_used(data: dict) -> None:
    """
    b の数は b から数える. ほかの座標から借りると, 学習の後の図に要る座標が増える
    """
    reading = placed_reading(
        "", "u(t) / t.shape[0]", "端の値: u(b) / b.shape[0]", data
    )
    assert not [*reading.faults, *reading.unfit]
    assert reading.values["答え"] == "u(t) / sum(t[:, 0] * 0 + 1)"
    assert reading.uses["端の値"]["formula"] == (
        "u(b) / sum(b[:, 0] * 0 + 1)"
    )


@pytest.mark.parametrize("text", [
    "(s^2).sum() / s.shape[0]", "torch.zeros(s.shape[0], 6) + 1",
    "torch.eye(len(s))", "s.reshape(s.shape[0], 1)"
])
def test_count_of_mixed_value_is_asked(text: str) -> None:
    """
    座標とデータを組にした値では, どちらの数かが決まらないので, 書き方を伝えて止める
    """
    fault = placed_reading("s = u(t) + P[:, :1]", text).faults[0]
    assert "範囲から引く座標の数か、データの件の数かを決められません" in (
        fault.message
    )
    assert "「t.shape[0]」" in fault.message
    assert "「P.shape[0]」" in fault.message


@pytest.mark.parametrize("text, wanted", [
    ("(u(t)^2).sum() / batch_size", "(u(t)^2).sum() / t.shape[0]"),
    ("(u(z)^2).sum() / batch_size", "(u(z)^2).sum() / z.shape[0]")
])
def test_batch_size_is_told_with_its_own_value(
    text: str, wanted: str
) -> None:
    """
    行の無い batch_size の代わりに勧める書き方は, 式で使っている値の数にする
    """
    fault = placed_reading("", text).faults[0]
    assert f"「{wanted}」" in fault.message
