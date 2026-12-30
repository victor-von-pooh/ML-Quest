"""
役割「式で組み立てる」で, 表の列を 1 次元の配列として書いた式 (x[:, None] など) を,
NumPy で計算したときと同じ意味で読むことのテスト
"""

from typing import Any, Mapping, Optional

import numpy as np
import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written

# 件数, 表の列, 求める値, モデルの出力. 書いたままの式を NumPy で計算するときは, 列を
# 1 次元の配列, モデルの出力を 件数 x 出す数 の表とする
COUNT = 9
DRAWN = np.random.default_rng(0)
VALUES = {
    "x": DRAWN.normal(size=COUNT), "y": DRAWN.normal(size=COUNT),
    "a": DRAWN.normal(size=7), "k": np.linspace(-1, 1, 7),
    "S": DRAWN.normal(size=(2, 3)), "M": DRAWN.normal(size=(COUNT, 1)),
    "N": DRAWN.normal(size=(COUNT, 3))
}
GIVEN = ("k = linspace(-1, 1, 7)\na: 求める 7\nS: 求める 2 x 3\n"
         "M: モデル x -> 1\nN: モデル x -> 3\n")
USED = "sum(a) + sum(k) + sum(S) + mean(M) + mean(N) + mean(x) + mean(y)"
PAIRS = "K = np.exp(-(x[:, None] - x[None, :])^2)\n"


def columns_reading(
    rows: str, terms: str = "", traits: Optional[Mapping[str, Any]] = None
) -> Reading:
    """
    表の列 x と y のあるデータで, 書いた行を読む関数

    Parameters
    ----------
    rows: str
        式で使うものに足す行 (最後の行の名前は 答え)
    terms: str = ""
        小さくするものに足す行
    traits: Optional[Mapping[str, Any]] = None
        データの名前から, 入れたときの記録

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({
        "names": GIVEN + rows, "measures": None, "uses": None,
        "terms": f"残り: mean(答え^2) + {USED}\n{terms}"
    }, data={"x": [1], "y": [1]}, traits=traits)

    return reading


def torch_value(reading: Reading, name: str) -> np.ndarray:
    """
    読んだ式を, 学習のコードと同じ部品を使って PyTorch で計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    name: str
        値を求める途中の量の名前

    Returns
    ----------
    value: np.ndarray
        計算した値 (表の列は 件数 x 1 で渡す)
    """
    torch = pytest.importorskip("torch")
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    held = {key: torch.tensor(value[:, None] if key in "xy" else value)
            for key, value in VALUES.items()}
    rows = {key: text for key, text in reading.values.items() if key != "k"}
    value = scope.Scope(
        held, book.Book({"M": None, "N": None}, rows, reading.loops)
    )[name].numpy()

    return value


def numpy_value(rows: str) -> np.ndarray:
    """
    書いたままの行を, 表の列を 1 次元の配列として NumPy で計算する関数

    Parameters
    ----------
    rows: str
        途中の量の行

    Returns
    ----------
    value: np.ndarray
        最後の行の値
    """
    held: dict[str, Any] = {"np": np, **VALUES}
    for row in rows.splitlines():
        name, text = row.split(" = ", 1)
        held[name] = eval(text.replace("^", "**"), dict(held))
    value = held[name]

    return value


@pytest.mark.parametrize("rows", [
    # 山の形の和. 印を付けた列と, 7 つの位置の全ての組
    "山 = np.exp(-8 * (x[:, None] - k)^2)\n答え = np.sum(山 * a, axis=1)",
    "山 = np.exp(-8 * (np.expand_dims(x, 1) - k[None, :])^2)\n答え = 山 @ a",
    "答え = np.sum(np.sin(x[..., None] * k), axis=-1) - y",
    "答え = np.sin(k[:, None] * x)",
    "答え = x[:, None, None] * S", "答え = x[2, None] - k",
    # 途中の名前と, 列だけから計算した値
    "z = x\n答え = z[:, None] - k", "z = 2 * x + y\n答え = z[:, None] - k",
    "z = x * a[0] - np.mean(y)\n答え = np.exp(z)[:, None] * k",
    "答え = (x - y)[:, None] * k",
    # 件どうしの全ての組と, 行列の積
    PAIRS + "答え = K @ M", PAIRS + "答え = K @ y", PAIRS + "答え = y @ K",
    PAIRS + "z = K @ y\n答え = z[:, None] * k", "答え = x @ y",
    PAIRS + "答え = np.sum(K, axis=1) * y",
    # 1 次元の配列の y は, 件数 x 件数 の表の列ごとに使う
    PAIRS + "答え = np.sum(K * y, axis=1)", PAIRS + "答え = K - y",
    PAIRS + "z = K @ y - y\n答え = K * z",
    "横 = x[:, None]\n答え = 横 - x", "答え = x[None] * y",
    "答え = x[:, None] * y[:, None]", "答え = x[:, None] @ y[None]",
    # 2 つの列を並べた表
    "p = np.stack([x, y], axis=1)\n答え = p @ S",
    "p = np.stack([x, y], axis=-1)\n答え = np.sum(p^2, axis=-1)",
    "p = np.stack([x, y], 1)\nd2 = np.sum((p[:, None] - p[None])^2, -1)\n"
    "答え = np.exp(-d2) * y",
    "答え = np.array([x, y])",
    # モデルの出力は 件数 x 1 の表
    "答え = M[:, None] - k", "z = M[:, 0]\n答え = z[:, None] - z[None]",
    "答え = N[:, None] * N[None]", "答え = N * y[:, None]"
])
def test_columns_are_one_row_of_numbers(rows: str) -> None:
    """
    読んだ式を PyTorch で計算した値は, 書いたままの行を, 列を 1 次元の配列として
    NumPy で計算した値と同じ (1 件に 1 つの数は, 件数 x 1 でもよい)
    """
    reading = columns_reading(rows)
    assert not reading.faults
    value, wanted = torch_value(reading, "答え"), numpy_value(rows)
    assert value.shape in (wanted.shape, (*wanted.shape, 1))
    assert value.reshape(wanted.shape) == pytest.approx(wanted)


@pytest.mark.parametrize("rows, value", [
    ("答え = x[:, None] - k", "stack(x[:, 0], dim=1) - stack(k, dim=0)"),
    ("答え = unsqueeze(x, 1) * k", "stack(x[:, 0], dim=1) * stack(k, dim=0)"),
    ("答え = (x + y).unsqueeze(-1) * k",
     "stack((x + y)[:, 0], dim=-1) * stack(k, dim=0)"),
    (PAIRS + "答え = K * y", "K * y[:, 0]"),
    # 2 つ目の軸も選んだ式は, 件数 x 1 の表と分かって書いているので, そのまま
    ("答え = x[:, None, 0] - k", "stack(x[:, 0], dim=1) - stack(k, dim=0)"),
    ("答え = x[:, :, None]", "stack(x, dim=2)"),
    ("K = np.exp(-(x[:, None, 0] - x[None, :, 0])^2)\n答え = K * y", "K * y"),
    # モデルの出力と列は, 1 件ずつ計算
    ("r = M - y\n答え = np.sum(r^2, axis=-1)", "sum(r^2, dim=-1)"),
    ("p = cat(x, y, dim=1)\n答え = p[:, None] - p[None]",
     "stack(p, dim=1) - stack(p, dim=0)")
])
def test_written_axes_are_kept(rows: str, value: str) -> None:
    """
    表の列に 1 次元の配列のつもりで足した軸だけを, 列の軸を外してから足す
    """
    reading = columns_reading(rows)
    assert not reading.faults
    assert reading.values["答え"] == value


@pytest.mark.parametrize("rows, words", [
    # モデルの出力と列を計算した値と, 列の微分
    ("z = M - y\n答え = z[:, None] - k", "z[:, None, 0] のように"),
    ("z = d(M, x)\n答え = z[:, None] - k", "z[:, None, 0] のように"),
    ("p = stack(x, y, dim=1)\n答え = p[:, None] - p[None]",
     "cat(x, y, dim=1) で作って"),
    # 組にした値がモデルの出力なら, 列をどちらの向きに使うかを言い切れない
    ("z = M[:, 0]\n答え = (z[:, None] - z[None]) * y", "y[None, :, 0] と書い"),
    ("z = M[:, 0]\n答え = z[:, None] - y", "行ごとなら y[:, None, 0]"),
    (PAIRS + "z = x[:, 0]\n答え = K * y", "列ごとなら y[None, :, 0]"),
    # 1 次元の配列なら全ての合計, 件数 x 1 の表なら 1 件ずつの値
    ("答え = x.sum(-1)", "1 件ごとに計算するなら dim=1"),
    ("答え = np.mean(x, axis=-1)", "全ての件に沿って計算するなら dim=0"),
    ("答え = torch.cat([x, y], -1)", "1 件ごとに計算するなら dim=1")
])
def test_unclear_columns_still_stop(rows: str, words: str) -> None:
    """
    1 次元の配列と 件数 x 1 の表で答えが変わり, どちらのつもりかを言い切れない式
    は, 黙って読まずに, 書き分け方を伝えて止める
    """
    fault, = columns_reading(rows).faults
    assert words in fault.message
    assert not fault.example


def test_values_of_array_files_still_stop() -> None:
    """
    配列のファイルに入っていた 1 件に 1 つの値は, 並びで保存したか, 件数 x 1 の表
    で保存したかの記録が無いので, 軸を足す所を止める. 写真と一緒に置いた表の列は,
    表の列と同じ
    """
    beside = {"shape": [1], "beside": True}
    traits = {"x": {**beside, "column": "x", "packed": "folder"},
              "y": {**beside, "column": "y"}}
    fault, = columns_reading("答え = x[:, None] - k", traits=traits).faults
    assert "x[:, None, 0] のように" in fault.message
    for rows in ("答え = x[:, None, 0] - k", "答え = y[:, None] - k"):
        assert not columns_reading(rows, traits=traits).faults


def test_sampled_places_are_one_row_of_numbers() -> None:
    """
    範囲から引いた点も 1 件に 1 つの数なので, 軸を足す所を同じように読む
    """
    reading = read_written({
        "names": "x: 0..1\nu: モデル x -> 1\nk = linspace(0, 1, 7)\n"
                 "a: 求める 7\n山 = exp(-(x[:, None] - k)^2) @ a",
        "terms": "式: mean((u - 山)^2)", "measures": None, "uses": None
    })
    assert not reading.faults
    assert reading.values["山"] == (
        "exp(-(stack(x[:, 0], dim=1) - stack(k, dim=0))^2) @ a"
    )
    assert reading.terms["式"]["formula"] == "mean((u[:, 0] - 山)**2)"
