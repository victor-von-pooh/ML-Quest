"""
役割「式で組み立てる」で, 名前を付けた条件で件や値を選ぶ式を, 成り立つ所だけを選んだと
きと同じ値で計算することのテスト
"""

import pytest

from test_compose_same_calls import read_value
from test_compose_sized import cases, sized_reading

# 条件の名前と式. 各 は件ごとでなく値ごとの条件で, 無い は成り立つ件の無い条件
ROWS = {
    "正": "P[:, 0] > 0", "両方": "(P[:, 0] > 0) & (x[:, 0] > 0)",
    "各": "P > 0", "他": "~正", "または": "正 | (x[:, 0] > 0)",
    "片方": "正 ^ (x[:, 0] > 0)", "どれか": "(P > 1).any(dim=1)",
    "全て": "(P > -1).all(dim=1)", "離した": "正.detach()",
    "選んだ": "torch.where(正, x[:, 0] > 0, 正)", "無い": "P[:, 0] > 100"
}


def masked_rows(text: str) -> str:
    """
    式と, 式が使う条件の行を並べた文を作る関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    rows: str
        式で使うものの行. 式の名前は 答え
    """
    used = [name for name in ROWS if name in text or (
        name == "正" and any(other in text for other in ROWS
                            if "正" in ROWS[other])
    )]
    rows = "".join(f"{name} = {ROWS[name]}\n" for name in used)

    return f"{rows}答え = {text}"


@pytest.mark.parametrize("text", [
    "P[正].mean(dim=0)", "P[正].mean()", "P[正].sum()", "P[~正].mean()",
    "P[両方].mean()", "P[他].sum(dim=0)", "P[各].mean()", "P[各].sum()",
    "P[正 & (x[:, 0] > 0)].mean()", "(P[正] ** 2).mean()",
    "P[正].sum() / 正.sum()", "Q[正].mean()", "P[:, 0][正].mean()",
    "P[正].mean() + P[~正].sum()", "P[または].mean()", "P[片方].sum(dim=0)",
    "P[どれか].mean()", "P[全て].sum()", "P[離した].mean()", "P[選んだ].sum()",
    # 成り立つ件が無いときの平均は, PyTorch と同じ NaN
    "P[無い].mean()", "P[無い].sum()", "(正 ^ (x[:, 0] > 0)) * x[:, 0]",
    # 件の並ぶ軸に沿って計算した条件
    "P[torch.cumsum(P[:, 0], dim=-1) > 0].mean()",
    "P[torch.softmax(P[:, 0], dim=-1) > 0.2].sum()",
    "P[P[:, 0] > P[:, 0].mean()].mean()",
    # 番号で選ぶ式は, 今までどおり読む
    "P[P[:, 0].argmax()]", "P[正.sum() * 0]"
])
def test_named_conditions_choose_rows(text: str) -> None:
    """
    条件の名前で選んだ値の計算は, PyTorch で成り立つ所だけを選んだ値と同じになる.
    0 番目と 1 番目を選ぶ計算にはならない
    """
    torch = pytest.importorskip("torch")
    reading = sized_reading(masked_rows(text))
    assert not reading.faults
    for count in (7, 3):
        held = cases(count)
        scope = {"torch": torch, **held}
        for name, row in ROWS.items():
            scope[name] = eval(row, scope)
        value, wanted = read_value(reading, held), eval(text, scope)
        assert value.shape == wanted.shape
        assert torch.allclose(value.double(), wanted.double(), equal_nan=True)


@pytest.mark.parametrize("call", ["f(P, 正)", "f(P, P[:, 0] > 0)"])
def test_conditions_passed_to_rules_choose_rows(call: str) -> None:
    """
    def の受け取る値に条件を渡しても, 成り立つ所だけを選んだ値と同じになる
    """
    torch = pytest.importorskip("torch")
    reading = sized_reading(
        "def f(u, m):\n    return (u[m] ** 2).sum() / m.sum()\n"
        + masked_rows(call)
    )
    assert not reading.faults
    held = cases(7)
    chosen = held["P"][held["P"][:, 0] > 0]
    assert torch.allclose(read_value(reading, held),
                          (chosen ** 2).sum() / len(chosen))


@pytest.mark.parametrize("text", [
    # 選んだ所の数が, 計算するまで決まらない値
    "P[正]", "P.sum() / P[正].shape[0]", "P.sum() / len(P[正])",
    "P.sum() / P[片方].shape[0]", "P[片方].sum() / len(P[片方])",
    "torch.zeros(len(P[片方]), 6) + P", "P.sum() * P[片方][:, 1].size(0)",
    "torch.ones(P[片方, 0].shape[0])", "P[:, 各[0]].sum()"
])
def test_chosen_rows_alone_stop(text: str) -> None:
    """
    条件の名前で選んだだけの値は, 番号で選ぶ式と読まずに止め, 条件を掛ける書き方を
    伝える
    """
    fault = sized_reading(masked_rows(text)).faults[0]
    assert "== 1」では、成り立つ所だけを取り出せません。" in fault.message


@pytest.mark.parametrize("text, word", [
    ("P[:, 1][正].max()", "最大は "), ("P[正].max()", "最大は "),
    ("P[各].min()", "最小は "), ("Q[正].min()", "最小は "),
    ("max(P[P[:, 0] > 0])", "最大は "), ("torch.max(P[正])", "最大は ")
])
def test_largest_of_chosen_rows_is_told(text: str, word: str) -> None:
    """
    条件で選んだ値の最大と最小は止め, 選ばずに求める書き方を伝える. 伝えた書き方の
    値は, 選んでから求めた値と同じになる
    """
    torch = pytest.importorskip("torch")
    message = sized_reading(masked_rows(text)).faults[0].message
    way = message.split(word)[1].split("、平均は")[0]
    reading = sized_reading(masked_rows(way))
    assert not reading.faults
    held = cases(7)
    scope = {"torch": torch, "max": torch.max, **held}
    scope["正"], scope["各"] = held["P"][:, 0] > 0, held["P"] > 0
    assert torch.equal(read_value(reading, held), eval(text, scope))


@pytest.mark.parametrize("text", [
    "P[各].mean(dim=0)", "P[P > 0].sum(0)", "mean(P[P > 0], dim=0)",
    "mse(P[各], (P * 2)[各], dim=0)"
])
def test_values_chosen_one_by_one_are_not_folded_by_rows(text: str) -> None:
    """
    値ごとの条件で選ぶと, PyTorch では値が 1 列に並ぶので, 軸 0 だけの計算とみなさず
    に止め, 全ての計算と軸 0 だけの計算の両方の書き方を伝える
    """
    message = sized_reading(masked_rows(text)).faults[0].message
    ways = message.split("選んだ値の全てなら ")[1].split("、成り立たない所")[0]
    total, by_rows = ways.split("、軸 0 だけでまとめるなら ")
    for way, sizes in ((total, []), (by_rows, [6])):
        reading = sized_reading(masked_rows(way))
        assert not reading.faults
        assert list(read_value(reading, cases(7)).shape) == sizes


@pytest.mark.parametrize("text", [
    "torch.zeros(P[1:].shape[0], 6) + P[1:]",
    "P[1:].view(P[1:].shape[0], 2, 3)"
])
def test_counts_of_chosen_rows_are_not_fixed(text: str) -> None:
    """
    件を選んだ後の件の数は, 渡した件の数で変わるので, 大きさには書けない. 書くと止めて, 平
    均の書き方を伝える
    """
    message = sized_reading(f"答え = {text}").faults[0].message
    assert "は、件を選んだ後の数です。" in message
    way = message.split("平均するなら「")[1].split("」")[0]
    assert not sized_reading(f"答え = {way}").faults


@pytest.mark.parametrize("text, wanted", [
    ("P * P[1:].shape[1]", "P * 6"), ("P * P[:1].shape[0]", "P * 1"),
    ("P * Q[:, 1:].shape[1]", "P * 4"), ("P / len(P.T)", "P / 6")
])
def test_counts_of_columns_stay(text: str, wanted: str) -> None:
    """
    件の数に依らない大きさは, 件を選んだ値でも, 決まった数として読む
    """
    reading = sized_reading(f"答え = {text}")
    assert not reading.faults
    assert reading.values["答え"] == wanted
