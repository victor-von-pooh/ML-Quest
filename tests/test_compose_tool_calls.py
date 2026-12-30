"""
役割「式で組み立てる」で, 論文の実装のように NumPy と PyTorch の関数で書いた式を,
書いたまま計算したときと同じ値の式として読むことのテスト
"""

from typing import Any, Iterator

import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written
from test_compose_same_calls import read_value

# 入れたデータの名前から, 1 件の形
DATA = {"P": [6], "R": [6], "I": [3, 8, 8], "k": [4], "i": [1]}

# 数の型と, 計算の中に書いた件の数. 割る数の違う 2 つの標準偏差
TYPE_TEXTS = [
    "k.float() / 3", "k.float().mean(dim=1)", "k / 2",
    "k.double() ** 2 / 7", "k.to(torch.float32) * 0.5", "i.float().mean()",
    "P.to(P.device) + torch.zeros(6, device=P.device)", "P.clone() * 2",
    "(k > 2).float().sum(dim=1)", "(k > 2).sum(dim=1) / 4",
    "P.where(P > 0, R)", "P[(P[:, 0] > 0).long() * 0].sum()",
    "P.sum() / P.shape[0]", "P.sum() / len(P)",
    "P.T @ P / (P.size(0) - 1)",
    "((P - R) ** 2).sum() / P.shape[0] / P.shape[1]",
    # 件を選んだ後の数
    "P[1:].sum() / P[1:].shape[0]", "P[:5].sum() / len(P[:5])",
    "P[::2].sum() / P[::2].size(0)", "P.sum() / P[1:, :3].shape[1]",
    "torch.std(P, dim=1)", "P.std(dim=1, unbiased=False)",
    "P.var(dim=1, correction=0)", "torch.var(P, 1, False)",
    "torch.std(P, 1, True)",
    # 番号と条件の型に合わせると, 端数が落ちる
    "P.type_as(P.argmax(1)) / 2", "P.to(P.argmax(1).dtype) / 2",
    "P.type_as(P > 0)", "(P > 0).type_as(P) / 2",
    "torch.zeros(6).type_as(P) + P"
]


@pytest.fixture(autouse=True)
def precise_numbers() -> Iterator[None]:
    """
    PyTorch の計算を, 値の違いを細かく比べられる 64 bit にする準備

    Yields
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    usual = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(usual)


def tool_reading(text: str) -> Reading:
    """
    入れたデータのある課題で, 1 つの式を読む関数

    Parameters
    ----------
    text: str
        式. M は 4 x 3 の求める値

    Returns
    ----------
    reading: Reading
        読んだ行. 式の名前は 答え
    """
    used = " + ".join(f"0 * sum({name})" for name in ("M", *DATA))
    reading = read_written({
        "names": f"M: 求める 4 x 3\n答え = {text.replace('**', '^')}",
        "terms": f"小さく: sum(real(1.0 * 答え)) + {used}",
        "measures": None, "uses": None
    }, data=DATA)

    return reading


def cases(count: int) -> dict[str, Any]:
    """
    決めた件の数の値を作る関数

    Parameters
    ----------
    count: int
        件の数

    Returns
    ----------
    held: dict[str, Any]
        名前から値
    """
    torch = pytest.importorskip("torch")
    drawn = torch.Generator().manual_seed(count)
    held = {name: torch.randn(count, *shape, generator=drawn)
            for name, shape in DATA.items()}
    held["P"][0], held["R"][-1] = 0, 0
    held["k"] = torch.arange(4 * count).reshape(count, 4) - 3
    held["i"] = torch.arange(count).reshape(count, 1) % 3
    held["M"] = torch.ones(4, 3)

    return held


def same_values(text: str, wanted_text: str) -> None:
    """
    読んだ式の値と勾配が, PyTorch で計算した値と勾配と同じかを確かめる関数

    Parameters
    ----------
    text: str
        読む式
    wanted_text: str
        PyTorch でそのまま計算する式

    Returns
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    reading = tool_reading(text)
    assert not [*reading.faults, *reading.unfit]
    for count in (7, 3, 1):
        given = [
            {name: value.clone().requires_grad_(value.is_floating_point())
             for name, value in cases(count).items()} for _ in range(2)
        ]
        value = read_value(reading, given[0]) * 1.0
        wanted = eval(wanted_text, {
            "torch": torch, "F": torch.nn.functional, "len": len,
            "件数": count, "batch_size": count, **given[1]
        }) * 1.0
        assert value.shape == wanted.shape
        assert torch.allclose(value.to(wanted.dtype), wanted, equal_nan=True)
        if not wanted.requires_grad:
            continue
        for item in (value, wanted):
            (item.abs() if item.is_complex() else item).cos().sum().backward()
        for name in ("P", "R", "I"):
            slopes = [torch.zeros(1) if held[name].grad is None else
                      held[name].grad for held in given]
            assert torch.allclose(*slopes, equal_nan=True)


@pytest.mark.parametrize("text", TYPE_TEXTS)
def test_tool_calls_keep_values(text: str) -> None:
    """
    関数で書いた式は, 件の数が変わっても, 書いたまま計算した値と勾配と同じになる
    """
    same_values(text, text)


@pytest.mark.parametrize("row, wanted", [
    ("相手 = P.softmax(1)", "P"), ("相手 = P.argmax(1)", "int(P)"),
    ("前 = P.argmax(1)\n相手 = 前", "int(P)"), ("相手 = P > 0", "P != 0")
])
def test_type_of_row_is_used(row: str, wanted: str) -> None:
    """
    途中の行の値の型に合わせる書き方は, その行の式が返す値の型に合わせる
    """
    readings = [read_written({
        "names": f"M: 求める 4 x 3\n{row}\n答え = {text}",
        "terms": "小さく: sum(M^2) * sum(答え)", "measures": None, "uses": None
    }, data=DATA) for text in ("P.type_as(相手)", "P.to(相手)", wanted)]
    assert not [fault for item in readings for fault in item.faults]
    assert len({item.values["答え"] for item in readings}) == 1


@pytest.mark.parametrize("text", [
    # 「件数」は, 小分けの件の数か, 全ての件の数かが決まらない
    "P.sum() / 件数",
    # 値が変わる数の型
    "P.to(torch.uint8)", "torch.full((6,), 2.7, dtype=torch.long) * P",
    # 条件でない値の any と, 選んだ所の数が値で変わる関数
    "P.any()", "P.nonzero()", "torch.where(P > 0)[0]",
    # 大きさの所に書いた, 値の後に付ける関数
    "torch.zeros(P.numel(), 6)", "zeros(P.max(), 6) + P"
])
def test_calls_without_the_same_formula_stop(text: str) -> None:
    """
    同じ値の式に直せない呼び出しは, 黙って近い式に読まずに止める
    """
    reading = tool_reading(text)
    assert [*reading.faults, *reading.unfit]


@pytest.mark.parametrize("text, wanted", [
    ("((P - R) ^ 2).sum() / batch_size",
     "((P - R) ^ 2).sum() / P.shape[0]"),
    ("P.view(batch_size, -1).sum() / batch_size",
     "P.view(batch_size, -1).sum() / P.shape[0]"),
    ("P.sum(1) / (bs - 1) + bs^2",
     "P.sum(1) / (P.shape[0] - 1) + P.shape[0]^2"),
    ("sum(P) * バッチサイズ", "sum(P) * P.shape[0]")
])
def test_unset_batch_size_is_not_calculated(text: str, wanted: str) -> None:
    """
    行の無い batch_size を計算に使うと, 決まった数か, 渡した件の数かが決まらないの
    で止める. 文に出す例は, 書いた式のほかの所を変えず, そのまま写すと読める
    """
    faults = tool_reading(text).faults
    name = "bs" if "bs" in text else (
        "batch_size" if "batch_size" in text else "バッチサイズ"
    )
    assert f"{name} という名前がありません。" in faults[0].message
    assert f"「{wanted}」" in faults[0].message
    assert f"「{name} = 64」" in faults[0].message
    fixed = tool_reading(wanted)
    assert not [*fixed.faults, *fixed.unfit]
