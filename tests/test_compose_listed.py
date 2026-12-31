"""
役割「式で組み立てる」で, [x] * 3 や [0, 1] + [2] のように Python の書き方で並べた一
覧を, 値の掛け算や足し算と取り違えずに読むことのテスト
"""

from typing import Any

import pytest
from test_compose_same_calls import calls_reading, read_value, torch_values

# 並べる数が決まっている一覧. 答え の前の行は ; で区切る
LISTED_TEXTS = [
    # 値の一覧. torch. の無い 3 つは, 頭を付けた関数の値と比べる
    "答え = torch.cat([A] * 3, dim=1)", "答え = torch.cat(3 * [A], dim=1)",
    "答え = torch.cat((A,) * 3)", "答え = torch.cat([A, B] * 2, dim=1)",
    "答え = torch.cat([A] + [B] * 2, 1)",
    "答え = torch.cat([torch.stack([D] * 2)] * 2)",
    "答え = torch.stack([D] * 5) @ E",
    "答え = cat([A] * 2, dim=1)", "答え = stack([D, E] * 2, dim=1)",
    "答え = concat([A] + [B], dim=0)",
    # 選ぶ番号
    "番 = [0] * 4; 答え = A[:, 番]",
    "番 = 2 * [0, 3]; 答え = A[:, 番] @ C[0, 番]",
    # 大きさと, 数の一覧
    "答え = D.reshape([2] + [3])", "答え = A.reshape((1,) * 2 + (5, 5))",
    "答え = D.view(-1, *([1] * 2))", "答え = D[:5].expand(*[5] * 2)",
    "答え = torch.zeros([5] * 2) + A", "答え = torch.ones(*[5] * 2) * A",
    "答え = D * torch.tensor([0.5] * 6)", "答え = D * torch.tensor([1, 2] * 3)",
    "答え = A.permute([1] + [0])",
    # 名前を付けた数と一覧
    "n = 3; 答え = torch.cat([A] * (n - 1))",
    "組 = [A, B]; 答え = torch.cat(組 + [A], dim=1)",
    "組 = [A] * 2; 答え = torch.cat(組, dim=1)",
    # 繰り返しの中と, 決まりの中
    "z = 2 回、始めは D、次は torch.stack([z] * 2).mean(0) * E; 答え = z[-1]",
    "def 倍(u): return torch.cat([u] * 2); 答え = 倍(D) + 倍(E)",
    # 1 つの数の一覧は, 値ごとに足しても, 全てを足しても同じ
    "答え = sum([F.mse_loss(D, E), D.mean()]) * D"
]


def python_value(rows: list[str], held: dict[str, Any]) -> Any:
    """
    書いた行を, そのまま Python で実行した値を返す関数

    Parameters
    ----------
    rows: list[str]
        行 (最後の行の名前は 答え)
    held: dict[str, Any]
        名前から値

    Returns
    ----------
    value: Any
        答え の値
    """
    torch = pytest.importorskip("torch")
    names = {"torch": torch, "F": torch.nn.functional, "cat": torch.cat,
             "stack": torch.stack, "concat": torch.cat, **held}
    for row in rows:
        if "回" in row:
            # z = 2 回、始めは D、次は … の行
            start, body = (part.partition("は")[2]
                           for part in row.split("、")[1:])
            names["z"] = [eval(start, names)]
            for _ in range(2):
                last = {**names, "z": names["z"][-1]}
                names["z"].append(eval(body, last))
        else:
            exec(row, names)

    return names["答え"]


@pytest.mark.parametrize("text", LISTED_TEXTS)
def test_repeated_lists_keep_values(text: str) -> None:
    """
    一覧に付けた * と + は, Python と同じように, 並べて書いた一覧として読む
    """
    torch = pytest.importorskip("torch")
    rows = text.split("; ")
    reading = calls_reading("\n".join(rows))
    assert not [*reading.faults, *reading.unfit]
    found = []
    for way in ("read", "written"):
        held = torch_values()
        value = read_value(reading, {**{
            name: torch.tensor(item)
            for name, item in reading.constants.items()
        }, **held}) if way == "read" else python_value(rows, held)
        weight = torch.linspace(1, 2, value.numel()).reshape(value.shape)
        (value * weight).sum().backward()
        found.append((value, *(
            item.grad if item.grad is not None else torch.zeros(())
            for item in held.values()
        )))
    for ours, theirs in zip(*found):
        assert ours.shape == theirs.shape
        assert ours.detach().numpy() == pytest.approx(theirs.detach().numpy())


@pytest.mark.parametrize("text, wanted", [
    ("答え = D * [1, 2, 3, 4, 5, 6] * 2", "D * [1, 2, 3, 4, 5, 6] * 2"),
    ("答え = D - 2 * [1, 0, 1, 0, 1, 0]", "D - 2 * [1, 0, 1, 0, 1, 0]"),
    ("答え = cat(D, 2 * [1, 0])", "cat(D, 2 * [1, 0])"),
    ("答え = D * (torch.tensor([1, 2, 3, 4, 5, 6]) * 2)",
     "D * ([1, 2, 3, 4, 5, 6] * 2)")
])
def test_scaled_numbers_stay_scaled(text: str, wanted: str) -> None:
    """
    式の中で並べた数に付けた * は, 今までどおり, 値の掛け算として読む
    """
    reading = calls_reading(text)
    assert not reading.faults
    assert reading.values["答え"] == wanted


@pytest.mark.parametrize("text, words", [
    # 並べる数が決まらない一覧と, 並べた数だけ計算し直すことになる一覧
    ("答え = torch.cat([A] * len(D))", "「[A] * len(D)」は、Python では並べた"),
    ("答え = torch.cat([torch.randn_like(A)] * 2)", "先に名前を付けてから"),
    ("H: E を渡すと 3 つの値を返すモデル\n答え = torch.cat([H(E)] * 2)",
     "先に名前を付けてから"),
    # Python の一覧のつもりか, 値を 2 倍するつもりかが決まらない番号
    ("番 = [0, 1]\n答え = A[:, 番 * 2]", "「番 * 2」は、Python では並べた"),
    # Python の sum は値ごとに足す
    ("答え = sum([D, E])", "値ごとに足すなら D + E、全ての合計なら "
     "sum(D) + sum(E) と書いてください"),
    ("a = A.mean(1)\nb = B.mean(1)\n答え = sum([a, b])", "a + b"),
    # 選ぶ番号の並びには, 名前が要る
    ("答え = A[:, [0] * 3]", "[0, 0, 0]")
])
def test_lists_with_several_meanings_stop(text: str, words: str) -> None:
    """
    並べた一覧と決まらない書き方は, 何も言わずに別の値にせず, 書き方を伝えて止める
    """
    reading = calls_reading(text)
    assert words in reading.faults[0].message


def test_whole_sums_of_packages_are_read() -> None:
    """
    np.sum に渡した一覧は, NumPy でも全ての値の合計なので, 止めずに読む
    """
    reading = calls_reading("答え = np.sum([D, E])")
    assert not reading.faults
    assert reading.values["答え"] == "sum([D, E])"
