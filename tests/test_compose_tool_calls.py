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

# 引数で計算が変わる関数. P の 1 行目と R の終わりの行は, 全て 0
VALUE_TEXTS = [
    "F.normalize(P, dim=1)", "F.normalize(P) * R",
    "F.normalize(P, p=2, dim=-1, eps=1e-6)", "F.normalize(P, dim=0)",
    "F.cosine_similarity(P, R, dim=1)", "F.cosine_similarity(P, P * 1)",
    "F.cosine_similarity(P, R, dim=-1, eps=1e-6)",
    # 比べる軸か, ほかの軸で, 同じ大きさに広げてから比べる値
    "F.cosine_similarity(P, P.mean(0) + 1, dim=0)",
    "F.cosine_similarity(P, R[:, :1])", "F.cosine_similarity(P, R[0], dim=1)",
    "F.cosine_similarity(P[:, None], R[None], dim=-1)",
    "F.pairwise_distance(P, R)",
    "P / P.norm(dim=1, keepdim=True).clamp(min=1e-8)",
    "torch.norm(P, dim=1)", "torch.norm(P - R, p=2, dim=-1)",
    "torch.linalg.norm(P, dim=1, keepdim=True)", "torch.norm(P, p=1, dim=1)",
    "torch.linalg.norm(P, ord=1, dim=1)", "torch.linalg.norm(P, 1, 1)",
    "torch.norm(P, p=float('inf'), dim=1)", "torch.norm(I, dim=(2, 3))",
    "F.triplet_margin_loss(P, R, P * 2, margin=0.5)",
    "F.gaussian_nll_loss(P, R, torch.exp(R))",
    "F.gaussian_nll_loss(P, R, torch.exp(R), eps=0.5)",
    "F.mse_loss(P, R, reduction='none').mean(dim=1)",
    "F.l1_loss(P, R, reduction='sum')",
    "F.binary_cross_entropy_with_logits(P, (R > 0).float())",
    "F.nll_loss(F.log_softmax(P, dim=1), i[:, 0])",
    "F.kl_div(F.log_softmax(P, dim=1), F.softmax(R, dim=1), "
    "reduction='batchmean')",
    "F.leaky_relu(P, 0.2)", "F.elu(P)", "F.mish(P)", "F.softsign(P)",
    "torch.lerp(P, R, 0.3)", "torch.addcmul(P, P, R, value=0.5)",
    "torch.addcdiv(P, R, P ** 2 + 1, value=0.5)",
    "torch.trace(P.T @ R)", "(P.T @ R).trace()",
    # 個数で割る標準偏差と, 個数 - 1 で割る標準偏差
    "torch.std(P, dim=1)", "P.std(dim=1, unbiased=False)",
    "P.var(dim=1, correction=0)", "torch.var(P, 1, False)",
    "torch.std(P, 1, True)"
]

# 数の型, 条件, 件の数, 2 つ以上の軸のまとめ
TYPE_TEXTS = [
    "k.float() / 3", "k.float().mean(dim=1)", "k / 2", "k // 2",
    "(k - 1) // 2", "k * 3 // (k ** 2 + 1)", "-k // 2",
    "k.double() ** 2 / 7", "k.to(torch.float32) * 0.5", "i.float().mean()",
    "P.to(P.device) + torch.zeros(6, device=P.device)", "P.clone() * 2",
    "(k > 2).float().sum(dim=1)", "(k > 2).sum(dim=1) / 4",
    "torch.logical_and(P > 0, R > 0).float().mean()",
    "torch.logical_or(P > 1, R > 1).float()",
    "torch.logical_not(P > 0).float() * R",
    "((P > 0) & (R > 0)).any(dim=1).float()", "torch.isnan(P).any().float()",
    "P.masked_fill(P > 0, 0)", "P.where(P > 0, R)",
    "P[(P[:, 0] > 0).long() * 0].sum()",
    "P.sum() / P.shape[0]", "P.sum() / len(P)",
    "P.sum() / P.numel()", "P.T @ P / (P.size(0) - 1)",
    "((P - R) ** 2).sum() / P.shape[0] / P.shape[1]",
    # 件を選んだ後の数
    "P[1:].sum() / P[1:].shape[0]", "P[:5].sum() / len(P[:5])",
    "P[::2].sum() / P[::2].size(0)", "P.sum() / P[1:, :3].shape[1]",
    # 番号と条件の型に合わせると, 端数が落ちる
    "P.type_as(P.argmax(1)) / 2", "P.to(P.argmax(1).dtype) / 2",
    "P.type_as(P > 0)", "(P > 0).type_as(P) / 2",
    "torch.zeros(6).type_as(P) + P",
    # 2 つ以上の軸のまとめ
    "(P ** 2).sum(dim=(0, 1))", "(I ** 2).sum(dim=(1, 2, 3))",
    "I.pow(2).mean(dim=[-2, -1], keepdim=True)",
    "torch.logsumexp(I, dim=(2, 3))", "torch.amax(I * 2, dim=(1, 2))"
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


@pytest.mark.parametrize("text", [*VALUE_TEXTS, *TYPE_TEXTS])
def test_tool_calls_keep_values(text: str) -> None:
    """
    関数で書いた式は, 件の数が変わっても, 書いたまま計算した値と勾配と同じになる.
    0 だけの行の normalize と cosine_similarity も, 下限の値まで同じになる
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
    # 確率に log を取ると, 0 で勾配が計算できなくなる loss
    "F.binary_cross_entropy(R, P)", "F.kl_div(P, R)",
    # 行列の最大の特異値と, 軸の番号に見える長さの次数
    "torch.linalg.norm(I[:, 0], 2, dim=(1, 2))", "F.normalize(P, -1)",
    # 順に渡すと, PyTorch では前の並び順 (元の値, 倍率, 割られる値, 割る値) になる
    "torch.addcdiv(P, 0.5, R, P ** 2 + 1)",
    # NumPy では, 初めの 2 つの軸の対角の合計
    "np.trace(I[:, 0])", "I[:, 0].trace()",
    # 「件数」は, 小分けの件の数か, 全ての件の数かが決まらない
    "P.sum() / 件数",
    # 値が変わる数の型
    "P.to(torch.uint8)", "torch.full((6,), 2.7, dtype=torch.long) * P",
    # NumPy なら 1 件目の値, PyTorch なら値の全て
    "P.max(1)[0]", "torch.max(P, 1)",
    # 同じ軸を 2 度書いた式
    "(I ** 2).sum(dim=(1, 1))", "(I ** 2).sum(dim=(1, -1))",
    # 条件でない値の any と, 選んだ所の数が値で変わる関数
    "P.any()", "P.nonzero()", "torch.where(P > 0)[0]", "F.dropout(P)",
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
