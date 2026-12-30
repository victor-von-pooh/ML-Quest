"""
役割「式で組み立てる」で, NumPy と PyTorch の関数の呼び出しを, 書いたまま計算したと
きと同じ値の式として読むことのテスト
"""

from typing import Any, Mapping, Optional

import numpy as np
import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written

# 求める値. asin と log のどちらにも渡せるように, 0 と 1 の間の数にする
DRAWN = np.random.default_rng(0)
VALUES = {
    "A": DRAWN.uniform(0.2, 0.9, (5, 5)), "B": DRAWN.uniform(0.2, 0.9, (5, 5)),
    "C": DRAWN.uniform(0.2, 0.9, (4, 5, 5)), "D": DRAWN.uniform(0.2, 0.9, 6),
    "E": DRAWN.uniform(0.2, 0.9, 6)
}
GIVEN = "".join(
    f"{name}: 求める {' x '.join(map(str, value.shape))}\n"
    for name, value in VALUES.items()
)


def calls_reading(
    rows: str, terms: str = "", data: Optional[Mapping[str, list]] = None
) -> Reading:
    """
    求める値のある課題で, 書いた行を読む関数

    Parameters
    ----------
    rows: str
        式で使うものに足す行 (最後の行の名前は 答え)
    terms: str = ""
        小さくするものに足す行
    data: Optional[Mapping[str, list]] = None
        入れたデータの名前から, 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    used = " + ".join(f"sum({name})" for name in VALUES)
    reading = read_written({
        "names": GIVEN + rows, "measures": None, "uses": None,
        "terms": f"小さく: sum(abs(答え)^2) + {used}\n{terms}"
    }, data=data)

    return reading


def read_value(reading: Reading, held: Mapping[str, Any]) -> Any:
    """
    読んだ式の 答え を, 学習のコードと同じ部品を使って PyTorch で計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    held: Mapping[str, Any]
        名前から, 渡す値

    Returns
    ----------
    value: Any
        計算した値
    """
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    value = scope.Scope(
        held, book.Book({}, reading.values, reading.loops)
    )["答え"]

    return value


def torch_values() -> dict[str, Any]:
    """
    求める値を, 微分できる PyTorch の値にする関数

    Parameters
    ----------
    None

    Returns
    ----------
    held: dict[str, Any]
        名前から値
    """
    torch = pytest.importorskip("torch")
    held = {name: torch.tensor(value, requires_grad=True)
            for name, value in VALUES.items()}

    return held


# PyTorch の呼び方で書いた式
TORCH_TEXTS = [
    # 1 つの値と 2 つの値の計算
    "torch.asin(D)", "torch.acos(D)", "torch.atan(D)", "torch.acosh(1 / D)",
    "torch.atanh(D)", "torch.log2(D)", "torch.log10(D) * 20",
    "torch.log1p(D)", "torch.expm1(D)", "-torch.square(D)",
    "torch.reciprocal(D)", "torch.deg2rad(D)", "torch.rad2deg(D)",
    "F.gelu(D)", "F.silu(D)", "F.logsigmoid(D)", "torch.erf(D)",
    "torch.erfc(D)", "D.square()", "torch.pow(D, E)", "D / torch.mul(D, E)",
    "torch.remainder(D, 0.4)", "torch.fmod(-D, 0.4)", "torch.maximum(D, E)",
    "torch.hypot(D, E)", "torch.cdist(A, B)", "torch.bmm(C, C)",
    "torch.exp2(D)", "torch.negative(D)", "D.neg()", "torch.absolute(-D)",
    # 曲がり目を決める loss
    "F.mse_loss(D, E)", "F.l1_loss(D, E)", "F.huber_loss(D, E)",
    "F.huber_loss(D, E, delta=0.1)", "F.smooth_l1_loss(D, E)",
    "F.smooth_l1_loss(D, E, beta=0.1)",
    # 軸を選ぶ計算
    "torch.transpose(C, 0, 2)", "C.transpose(1, 2)", "C.transpose(-1, -2)",
    "C.permute(1, 2, 0)", "torch.permute(C, (2, 0, 1))", "D.flip(0)",
    "torch.flip(C, dims=(0, 2))", "torch.diag(D)", "torch.diag(A)",
    "torch.outer(D, E)", "torch.dot(D, E)", "torch.amax(C, dim=(1, 2))",
    "torch.max(C)", "torch.max(C, dim=1)[0]", "C.min(dim=2).values",
    "torch.sort(D, dim=0).values", "torch.softmax(C, dim=1)",
    "torch.cumsum(C, dim=0)", "torch.logsumexp(C, dim=1)",
    "torch.clamp(D, min=0.4)", "torch.clamp(D, 0.3, 0.6)",
    # 計算した値の後に続けて付ける書き方
    "(D - E).pow(2).mean()", "(A - B).abs().sum(1).sqrt()",
    "(A @ B).sum(dim=0, keepdim=True)", "A.T.exp().sum(-1)",
    "(D - E).abs().max()", "(D - E).min()", "(D - 0.5).clamp(0, 1).square()",
    # 1 列に並べる計算
    "C.flatten()", "torch.flatten(C)", "C.flatten(1)",
    "torch.flatten(C + 1, start_dim=1)",
    # フーリエ変換
    "torch.fft.fft2(A, norm='ortho').real",
    "torch.fft.fftshift(torch.fft.fft2(A, norm='ortho')).real",
    "torch.fft.fft(C, dim=1, norm='ortho').imag"
]


@pytest.mark.parametrize("text", TORCH_TEXTS)
def test_torch_calls_keep_values_and_slopes(text: str) -> None:
    """
    PyTorch の呼び方で書いた式は, 書いたまま計算した値と, 値も微分も同じになる
    """
    torch = pytest.importorskip("torch")
    reading = calls_reading(f"答え = {text}")
    assert not reading.faults
    found = []
    for way in ("read", "written"):
        held = torch_values()
        value = read_value(reading, held) if way == "read" else eval(
            text, {"torch": torch, "F": torch.nn.functional, **held}
        )
        weight = torch.linspace(1, 2, value.numel()).reshape(value.shape)
        (value * weight).sum().backward()
        found.append((value, *(
            item.grad if item.grad is not None else torch.zeros(())
            for item in held.values()
        )))
    for ours, theirs in zip(*found):
        assert ours.shape == theirs.shape
        assert ours.detach().numpy() == pytest.approx(theirs.detach().numpy())


# NumPy の呼び方で書いた式
NUMPY_TEXTS = [
    "np.arcsin(D)", "np.arccosh(1 / D)", "np.log10(np.abs(D))",
    "np.fmod(-D, 0.4)", "np.mod(-D, 0.4)", "np.fix(-3 * D)",
    "np.maximum(D, E)", "np.clip(D, 0.3, None)", "np.clip(D, a_min=0.3, "
    "a_max=0.6)", "np.max(C, axis=1)", "np.max(A, axis=1)[0]", "np.min(C)",
    "np.max(A, axis=0, keepdims=True)", "np.sort(D, axis=0)",
    "np.cumsum(C, axis=1)", "np.argmax(C, axis=2)", "np.any(D > 0.8)",
    "np.count_nonzero(C > 0.5, axis=1)", "np.transpose(C)",
    "np.transpose(C, (0, 2, 1))", "np.transpose(A, (0, 1))", "np.dot(A, B)",
    "np.outer(D, E)", "np.fft.fftshift(D)", "np.fft.ifftshift(A)",
    "np.fft.fft2(A, norm='ortho')", "np.fft.fft(C, norm='ortho', axis=1)",
    "A.T @ B", "np.sin(A).T", "np.exp2(D)", "np.negative(D)",
    "np.absolute(-D)", "(D - E).max()", "C.flatten()",
    # 掛け算の記号を省いた式と, 呼び出しの入れ子
    "np.arctan(np.log10(D)) + np.square(np.square(D))"
]


@pytest.mark.parametrize("text", NUMPY_TEXTS)
def test_numpy_calls_keep_values(text: str) -> None:
    """
    NumPy の呼び方で書いた式は, 書いたまま計算した値と同じになる
    """
    reading = calls_reading(f"答え = {text}")
    assert not reading.faults
    value = read_value(reading, torch_values()).detach().resolve_conj()
    wanted = np.asarray(eval(text, {"np": np, **VALUES}) * 1.0)
    assert value.shape == wanted.shape
    assert value.numpy() == pytest.approx(wanted)


@pytest.mark.parametrize("text", TORCH_TEXTS + NUMPY_TEXTS)
def test_other_calls_are_read_beside_each_call(text: str) -> None:
    """
    どの呼び出しも, 同じ式の前と後ろにある別の呼び出しを読めなくしない. 直した後と
    同じ書き方で返る呼び出しがあると, その先を直さずに終わる
    """
    single = calls_reading(f"答え = {text}").values["答え"]
    for whole in (f"np.log2(E).sum() * ({text})",
                  f"({text}) * torch.log2(E).sum()"):
        reading = calls_reading(f"答え = {whole}")
        assert not reading.faults
        read = reading.values["答え"].replace("sum((log(E) / log(2)))",
                                             "sum(log(E) / log(2))")
        assert "sum(log(E) / log(2))" in read
        assert single.strip("()") in read


def test_many_calls_in_one_formula_are_read() -> None:
    """
    1 つの式に多くの呼び出しがあっても, 途中で止めずに全て直す
    """
    reading = calls_reading(f"答え = stack({', '.join(['np.abs(D)'] * 30)}, "
                            f"{', '.join(['np.absolute(E)'] * 45)}, dim=0)")
    assert not reading.faults
    assert reading.values["答え"].count("abs(") == 75


@pytest.mark.parametrize("text", [
    # 値の大きさが違う割り方と, 平均でなく合計を返す loss
    "np.fft.fft2(A)", "fft2(A, norm='backward')",
    "huber_loss(D, E, reduction='sum')", "gelu(D, approximate='tanh')",
    # NumPy なら 1 行目の値, PyTorch なら値の全て
    "A.max(1)[0]", "torch.max(A, 1)",
    # 全体を 1 列に並べるかが, 道具と関数で違う
    "np.cumsum(A)", "np.argmax(A)", "np.sort(A)",
    # 条件でない値の any は, 最大値と違う
    "any(D)",
    # 3 つの軸の .T は, NumPy では全ての軸を逆の順にする
    "C.T",
    # 合わない軸と, 形
    "transpose(C, 1, 1)", "transpose(C, 0, 5)", "permute(C, 0, 1)",
    "diag(C)", "outer(A, D)", "asin(D, E)", "asin(*D)",
    # 2 度書くと, 別の乱数になる
    "asin(noise(D))",
    # 途中の軸だけを 1 列に並べる書き方
    "torch.flatten(C, 0, 1)", "C.flatten(end_dim=1)", "C.flatten(2)"
])
def test_calls_with_several_meanings_stop(text: str) -> None:
    """
    意味が 1 つに決まらない呼び出しは, 黙って読まずに止める
    """
    assert calls_reading(f"答え = {text}").faults


def test_loss_of_logits_keeps_its_value() -> None:
    """
    loss の欄に書いた binary_cross_entropy_with_logits を, 同じ値の bce として読む
    """
    torch = pytest.importorskip("torch")
    reading = calls_reading(
        "答え = D", "合わせる: F.binary_cross_entropy_with_logits(D, E)"
    )
    assert not reading.faults
    held = torch_values()
    reading.values["答え"] = reading.terms["合わせる"]["formula"]
    assert read_value(reading, held).item() == pytest.approx(float(
        torch.nn.functional.binary_cross_entropy_with_logits(
            held["D"], held["E"]
        )
    ))


def test_calls_after_left_out_products_are_read() -> None:
    """
    掛け算の記号を省いた式の中の呼び出しも読む
    """
    reading = calls_reading("答え = asin(D) + 2 pi D")
    assert not reading.faults
    assert reading.values["答え"] == "atan2(D, sqrt(1 - D^2)) + 2*pi*D"


@pytest.mark.parametrize("text, value, called", [
    ("np.asin(np.tanh(H(D)))", "np.tanh(H(D))", "np.asin(中の値)"),
    ("2 * gelu(H(D)^2)", "H(D)^2", "gelu(中の値)"),
    ("np.arcsin(noise(H(D)))", "noise(H(D))", "np.arcsin(中の値)")
])
def test_values_used_twice_are_named_first(
    text: str, value: str, called: str
) -> None:
    """
    モデルの出力と乱数を 2 度計算することになる呼び出しは, 先に名前を付ける書き方
    を伝える. 伝えたとおりに書くと読める
    """
    model = "H: モデル 6 -> 6\n"
    fault, *_ = calls_reading(f"{model}答え = {text}").faults
    assert f"に「中の値 = {value}」の行を足し、" in fault.message
    assert f"ここには {called} と書きます。" in fault.message
    named = calls_reading(
        f"{model}中の値 = {value}\n答え = {text.replace(value, '中の値')}"
    )
    assert not named.faults


@pytest.mark.parametrize("text, value", [
    ("np.fft.fftshift(G(絵), axes=(2, 3))",
     "roll(roll(G(絵), 4, dim=2), 3, dim=3)"),
    ("torch.flip(G(絵), [3])", "G(絵)[:, :, :, 5 - arange(6)]"),
    ("G(絵).flatten(1)", "reshape(G(絵), -1, 144)")
])
def test_outputs_like_images_have_known_sizes(text: str, value: str) -> None:
    """
    画像と同じ大きさを出すモデルの出力は, 小さくするものの欄に初めて書いた式でも,
    軸を並べ替えられる
    """
    reading = calls_reading(
        "G: モデル 絵 -> 絵 と同じ\n答え = D", f"ずれ: mean(({text})^2)",
        data={"絵": [3, 8, 6]}
    )
    assert not reading.faults
    assert reading.terms["ずれ"]["formula"] == f"mean(({value})**2)"


def test_names_of_users_come_first() -> None:
    """
    関数と同じ名前を付けた値とモデルは, 使う人の付けた名前として読む
    """
    reading = calls_reading("mod: 2\nflip: モデル 6 -> 6\n答え = flip(mod * D)")
    assert not reading.faults
    assert reading.values["答え"] == "flip(mod * D)"


@pytest.mark.parametrize("text, value", [
    ("F.max(1)", "max(F, dim=1)"), ("F.clamp(0.1, 0.5)", "clip(F, 0.1, 0.5)"),
    ("F.max(dim=1).values", "max(F, dim=1)"), ("F.T @ A", "transpose(F) @ A"),
    ("F.transpose(0, 1)", "transpose(F)"), ("F.square()", "F^2"),
    ("F.softmax(A, dim=1)", "")
])
def test_values_named_like_packages_are_values(text: str, value: str) -> None:
    """
    使う人が F と名付けた値の後に付けた関数は, PyTorch の F の関数でなく, その値の
    計算として読む. どちらとも合わない書き方は止める
    """
    reading = calls_reading(
        f"F: 求める 5 x 5\n答え = {text}", "縛り: sum(abs(F))"
    )
    assert bool(reading.faults) == (not value)
    assert not value or reading.values["答え"] == value


@pytest.mark.parametrize("row, value", [
    ("答え = flip(s[-1])", "s[-1][5 - arange(6)]"),
    ("答え = transpose(s, 0, 1)", "transpose(s)"), ("答え = flip(s)", None)
])
def test_states_are_turned_only_in_one_way(
    row: str, value: Optional[str]
) -> None:
    """
    繰り返しの状態は, 中では 1 回分, 外では全ての回の値なので, 書き方が 1 つに決ま
    る式だけを直す
    """
    reading = calls_reading(
        "s: 4 回, 始め flip(D), 次 0.5 * s + asin(s / 9)\n" + row
    )
    assert bool(reading.faults) == (value is None)
    assert reading.states["s"]["start"] == "D[5 - arange(6)]"
    assert reading.values.get("答え") == (value or "flip(s)")


def test_columns_of_tables_are_read_as_one_number_per_case() -> None:
    """
    表の列は 1 件に 1 つの数なので, outer と dot を 1 次元の配列の計算として読む.
    1 次元の配列なら変わらない転置と, 件の数が要る flip は止める
    """
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    torch = pytest.importorskip("torch")
    columns = {"x": VALUES["D"], "y": VALUES["E"]}
    held = {name: torch.tensor(value[:, None])
            for name, value in columns.items()}
    for text in ("np.outer(x, y)", "np.dot(x, y)", "np.arcsin(x) * y",
                 "np.outer(x, y) * y", "np.exp(-np.outer(x, x)) @ y"):
        reading = calls_reading(f"答え = {text}", data={"x": [1], "y": [1]})
        assert not reading.faults
        value = scope.Scope(
            held, book.Book({}, {"答え": reading.values["答え"]}, {})
        )["答え"]
        wanted = np.asarray(eval(text, {"np": np, **columns}))
        assert value.numel() == wanted.size
        assert value.reshape(wanted.shape).numpy() == pytest.approx(wanted)
    for text in ("np.flip(x)", "np.transpose(x) * y", "x.T @ y"):
        assert calls_reading(
            f"答え = {text}", data={"x": [1], "y": [1]}
        ).faults
