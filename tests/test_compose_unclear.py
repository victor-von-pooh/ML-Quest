"""
役割「式で組み立てる」で, 書いた式だけでは意味を決められない条件と番号の書き方を, 別
の値で計算せずに止めて, 書き方を伝えることのテスト
"""

from pathlib import Path

import pytest

from composed import composed
from ml_quest import answer, check, load_problem, save_problem
from ml_quest.compose_role import compose_faults
from ml_quest.questions import PART
from test_compose_sure import written_reading
from test_compose_same_calls import read_value
from test_compose_sized import cases, sized_reading


@pytest.mark.parametrize("names, text, either, count", [
    ("", "(P > 0) + (x > 0)", "(P > 0) | (x > 0)",
     "1 * (P > 0) + 1 * (x > 0)"),
    ("甲 = P > 0\n乙 = x > 0\n", "甲 + 乙", "(甲) | (乙)",
     "1 * (甲) + 1 * (乙)"),
    ("", "sum((P > 0) + (x > 0) + (P > 1), dim=1)",
     "(P > 0) | (x > 0) | (P > 1)",
     "1 * (P > 0) + 1 * (x > 0) + 1 * (P > 1)")
])
def test_added_conditions_stop(
    names: str, text: str, either: str, count: str
) -> None:
    """
    条件どうしの足し算は止め, 「または」と成り立つ数の両方の書き方を伝える. 伝えた書
    き方は, どちらもそのまま読める
    """
    message = sized_reading(f"{names}答え = {text}").faults[0].message
    assert f"「または」なら「{either}」" in message
    assert f"成り立つ数なら「{count}」" in message
    values = []
    for way in (either, count):
        reading = sized_reading(f"{names}答え = {way}")
        assert not reading.faults
        values.append(read_value(reading, cases(7)))
    assert values[0].max() == 1 < values[1].max()
    assert ((values[1] > 0) == values[0]).all()


@pytest.mark.parametrize("named", [False, True])
def test_added_conditions_in_where_have_a_way(named: bool) -> None:
    """
    where の条件に書いた足し算も止める. 伝えた「または」の書き方の値は, PyTorch で
    足し算のまま計算した値と同じになる
    """
    torch = pytest.importorskip("torch")
    joined = "(P[:, 0] > 0) + (P[:, 1] > 0)"
    rows = "答え = torch.where({}, P[:, 1], 0).mean()"
    text = f"印 = {joined}\n" + rows.format("印") if named else (
        rows.format(joined)
    )
    message = sized_reading(text).faults[0].message
    way = message.split("「または」なら「")[1].split("」、")[0]
    reading = sized_reading(text.replace(joined, way))
    assert not reading.faults
    held = cases(7)
    scope = {"torch": torch, **held}
    exec(text, scope)
    assert torch.allclose(read_value(reading, held), scope["答え"])


@pytest.mark.parametrize("text", [
    "1 * (P > 0) + (x > 0)", "(P > 0) + 2", "P + (P > 0)", "P ^ (x > 0)",
    "sum(P > 0) + sum(x > 0)", "(P > 0) * (x > 0)", "(P > 0) * 2 + (x > 0)"
])
def test_conditions_with_numbers_stay(text: str) -> None:
    """
    片方だけが条件の計算は, 今までどおり 0 か 1 の数とみなして計算する
    """
    reading = sized_reading(f"答え = {text}")
    assert not reading.faults
    assert reading.values["答え"] == text


@pytest.mark.parametrize("text, chosen, numbered", [
    ("P[x].mean()", "P[x == 1]", "P[int(x)]"),
    ("P[x[:, 0], 1:].sum()", "P[x[:, 0] == 1, 1:]", "P[int(x[:, 0]), 1:]"),
    ("mean(I[I])", "I[I == 1]", "I[int(I)]"),
    ("P[1 - x].mean()", "P[(1 - x) == 1]", "P[int(1 - x)]"),
    ("P[印].mean()", "P[印 == 1]", "P[int(印)]")
])
def test_columns_do_not_choose_rows(
    text: str, chosen: str, numbered: str
) -> None:
    """
    入れたデータの列は, 条件か番号かが分からないので, 件を選ぶ所に書くと止める
    """
    message = sized_reading(f"印 = x\n答え = {text}").faults[0].message
    assert f"だけを選ぶなら「{chosen}」、番号で選ぶなら「{numbered}」" in message


@pytest.mark.parametrize("names, text", [
    ("重み: 求める 2", "重み[x]"), ("", "P[int(x)]"), ("", "mean(P[x == 1])"),
    ("番号 = argmax(P[:, 0])", "P[番号]"), ("順 = argsort(P[:, 0])", "P[順]"),
    ("番号 = argmax(P[0])", "P[:, 番号]")
])
def test_numbers_choose_rows(names: str, text: str) -> None:
    """
    種類ごとの値を選ぶ列と, 番号を返す関数の値は, 今までどおり番号として読む
    """
    assert not sized_reading(f"{names}\n答え = {text}").faults


def test_choices_do_not_choose_values() -> None:
    """
    するかしないかを求める値で同じ数の値を選ぶ式は止め, 種類ごとの値を選ぶ式は読む
    """
    names = "する: 求める 4 するかしないか\n値段: 3, 4, 5, 6\n料金: 3, 4"
    fault = written_reading(names, "得: -sum(値段[する])").faults[0]
    assert "だけを使うなら「値段 * する」" in fault.message
    for text in ("値段 * する", "料金[する]"):
        assert not written_reading(names, f"得: -sum({text}) + 0 * sum(値段) "
                                          "+ 0 * sum(料金)").faults


@pytest.mark.parametrize("pair, text", [
    ("P.max(dim=1)", "組[0]"), ("P.max(dim=1)", "組[1]"),
    ("P.min(1)", "組.values"), ("P.max(axis=1)", "組.indices"),
    ("P.sort(1)", "組[0]"), ("P.sort(dim=1)", "組[1][:, 0]"),
    ("P.sort()", "組[0]"), ("P[:, 0].sort()", "組[1]")
])
def test_named_pairs_give_all_values(pair: str, text: str) -> None:
    """
    値と番号の組に名前を付けても, [0] は 1 件目でなく, 値の全てになる
    """
    torch = pytest.importorskip("torch")
    reading = sized_reading(f"組 = {pair}\n答え = {text}")
    assert not reading.faults
    held = cases(7)
    wanted = eval(text, {"組": eval(pair, dict(held))})
    assert torch.equal(read_value(reading, held) * 1.0, wanted * 1.0)


@pytest.mark.parametrize("pair, text, ways", [
    ("P.max(1)", "組[0].mean()", ("組.values", "max(P, dim=1)[0]")),
    ("P.min(axis=1)", "組[1]", ("組.indices", "min(P, dim=1)[1]"))
])
def test_pairs_of_both_tools_stop(
    pair: str, text: str, ways: tuple[str, str]
) -> None:
    """
    PyTorch では値の全て, NumPy では 1 件の値になる書き方は止め, 両方の書き方を伝える
    """
    faults = sized_reading(f"組 = {pair}\n答え = {text}").faults
    assert len(faults) == 1 and faults[0].line == 4
    assert all(f"「{way}」" in faults[0].message for way in ways)
    for way in ways:
        assert not sized_reading(f"組 = {pair}\n答え = {way} + 0 * mean(組)"
                                 ).faults


@pytest.mark.parametrize("names, text, told", [
    ("番号 = -1, 0", "x[番号]", ("「x[-1, 0]」", "「番号: -1, 0」")),
    ("番号 = (2, 1)", "mean(P[番号])", ("「P[2, 1]」", "「番号: 2, 1」")),
    ("番号 = argmax(P, dim=1)", "番号 ^ 1",
     ("「番号 + 1 - 2 * (番号 % 2)」", "1 乗"))
])
def test_numbers_with_two_meanings_stop(
    names: str, text: str, told: tuple[str, str]
) -> None:
    """
    番号の使い方のうち, PyTorch と式で違う値になる書き方は止め, 書き方を伝える
    """
    message = sized_reading(f"{names}\n答え = {text}").faults[0].message
    assert all(part in message for part in told)


@pytest.mark.parametrize("names, text", [
    ("番号: -1, 0", "x[番号]"), ("番号 = [2, 1]", "P[番号]"),
    ("番号 = 2, 1", "P[:, 番号]"), ("番号 = arange(6)", "番号 ^ 2 * P"),
    ("番号 = argmax(P, dim=1)", "番号 + 1 - 2 * (番号 % 2)"), ("", "P ^ 1")
])
def test_numbers_with_one_meaning_stay(names: str, text: str) -> None:
    """
    並べた番号の件を選ぶ書き方と, 累乗の書き方は, 今までどおり読む
    """
    assert not sized_reading(f"{names}\n答え = {text}").faults


def test_first_row_of_values_stays() -> None:
    """
    組を返さない max の結果に付けた [0] は, 今までどおり 1 件目の値になる
    """
    reading = sized_reading("組 = max(P, dim=1)\n答え = 組[0]")
    assert not reading.faults
    assert reading.values["答え"] == "組[0]"


def test_earlier_problem_opens_and_tells(tmp_path: Path) -> None:
    """
    前に保存した問題に条件どうしの足し算があっても, 開いて直す所を見られる
    """
    problem = composed("heat")
    key = f"{PART}.compose.measures"
    problem = answer(problem, key, "高い所: sum((x > 0.5) + (t > 0.5))")
    save_problem(problem, tmp_path / "problem.yaml")
    opened = load_problem(tmp_path / "problem.yaml")
    assert "条件どうしの足し算です" in dict(compose_faults(opened))[key]
    assert any(item["id"] == key for item in check(opened))
