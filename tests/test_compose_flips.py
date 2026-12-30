"""
立体のどちら側が中かを, 小さくするものと守る条件から決められるかを確認するテスト
"""

import re

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading

# スキャンした点の表の列 (面の向きの列は nx)
SCANNED = {name: [1] for name in ("横", "奥", "高さ", "nx")}

# 測った点で 0 にする式と, 傾きの長さを 1 にする式. f の正負を逆にしても値は同じ
SURFACE = "表面: 10 * mean(abs(f(横, 奥, 高さ)))"
SLOPE = "傾き: mean((sqrt(d(f, x)^2 + d(f, y)^2 + d(f, z)^2 + 1e-6) - 1)^2)"


def read(
    uses: str, *terms: str, names: str = "x, y, z: -1..1", model: str = ""
) -> Reading:
    """
    3 つの座標から 1 つの値を出すモデルの課題を読む関数

    Parameters
    ----------
    uses: str
        使う値の行
    *terms: str
        小さくするものと守る条件の行
    names: str = "x, y, z: -1..1"
        座標の行
    model: str = ""
        モデルの行の後ろに足すもの

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(
        f"{names}\nf: モデル x, y, z -> 1{model}\ng = 2 * f - 0\nh = f - x",
        "\n".join(terms), uses=uses, data=SCANNED
    )

    return reading


@pytest.mark.parametrize("terms", [
    (SURFACE, SLOPE),
    ("表面: f(横, 奥, 高さ) = 0",
     "傾き: d(f, x)^2 + d(f, y)^2 + d(f, z)^2 = 1"),
    # 途中の量や, 大きさだけで決まる関数を通しても同じ
    ("表面: mean(at(g, x=横, y=奥, z=高さ)^2)",),
    ("表面: mse(f(横, 奥, 高さ), 0)", "余計な面: mean(exp(-20 * abs(g)))"),
    ("表面: norm(f(横, 奥, 高さ)[:, 0] / 3)", "形: mean(cos(f) * f^4)"),
    ("表面: mean(blur(f(横, 奥, 高さ), 2, dim=0)^2)",),
    ("向き: mean(abs(-d(f, x) * f * where(x > 0, 1, 2)))",
     "表面: mean(f(横, 奥, 高さ)^2)")
])
@pytest.mark.parametrize("use", ["形: f(x, y, z) <= 0", "形: g >= 0.1"])
def test_loose_side_is_told(use: str, terms: tuple[str, ...]) -> None:
    """
    全ての式の値が f の正負を逆にしても同じなら, 足す行を伝える. その行を写せば
    読める

    Parameters
    ----------
    use: str
        使う値の行
    terms: tuple[str, ...]
        小さくするものと守る条件の行

    Returns
    ----------
    None
    """
    fault, = read(use, *terms).faults
    assert fault.field == "uses"
    assert "どちら側が中かが決まりません" in fault.message
    row = re.search("「(外側: .+?)」", fault.message)[1]
    assert read(use, *terms, row).faults == []


@pytest.mark.parametrize("term", [
    "外側: 10 * mean(relu(0.1 - f(1, y, z)))",
    "端: f(1, y, z) >= 0.1",
    "中心: f(0, 0, 0) = -0.5",
    "距離: mean((f - x)^2)",
    "差: mse(f(横, 奥, 高さ), nx)",
    "途中の量: mean(h^2)",
    "割合: mean(sigmoid(f))",
    # 面の向きの列があれば, どちらが外かが決まる
    "向き: mean((at(d(f, x), x=横, y=奥, z=高さ) - nx)^2)"
])
def test_settled_side_is_not_told(term: str) -> None:
    """
    値の正負で変わる式が 1 つでもあれば, 伝えない

    Parameters
    ----------
    term: str
        足す行

    Returns
    ----------
    None
    """
    reading = read("形: f(x, y, z) <= 0", SURFACE, SLOPE, term)
    assert [fault.sentence for fault in reading.faults] == []


@pytest.mark.parametrize(("use", "model"), [
    # 面だけと, 面の近くを受け取る式は, 正負を逆にしても同じ形になる
    ("表面: f(x, y, z) = 0", ""), ("殻: abs(f) <= 0.05", ""),
    # 立体にしない式
    ("距離: f(x, y, z)", ""),
    # 始めから正負の決まっているモデル
    ("形: f(x, y, z) <= 0", ", 重み weights.pth"),
    ("形: x^2 + y^2 + z^2 <= 0.5", "")
])
def test_other_uses_are_not_told(use: str, model: str) -> None:
    """
    どちら側が中かに依らない使い方と, 重みを読むモデルでは, 伝えない

    Parameters
    ----------
    use: str
        使う値の行
    model: str
        モデルの行の後ろに足すもの

    Returns
    ----------
    None
    """
    reading = read(use, SURFACE, SLOPE, model=model)
    assert [fault.sentence for fault in reading.faults] == []


@pytest.mark.parametrize("turned", [
    "差 + 2 * cross(軸, cross(軸, 差) - 実部 * 差)",
    "差 - 2 * 実部 * cross(軸, 差) + 2 * einsum('bi,bj,bj->bi', 軸, 軸, 差) - "
    "2 * einsum('bi,bi,bj->bj', 軸, 軸, 差)"
])
def test_answered_quaternion_is_settled(turned: str) -> None:
    """
    四元数の正負を逆にしても, 表す向きは同じなので, 向きの差は正負に依らない式で
    書く. その向きで回した部品のどちら側が中かは, 寸法から決まるので, 伝えない

    Parameters
    ----------
    turned: str
        四元数で点を逆に回す式
    """
    reading = read_compose(
        "x, y, z: -1..1\nh: モデル 目印 -> 4\n"
        "四元数 = h(目印) / norm(h(目印), dim=1, keepdim=True)\n"
        "実部 = 四元数[:, :1]\n軸 = 四元数[:, 1:]\n差 = cat(x, y, z, dim=1)",
        "向きの差: 1 - mean(sum(四元数 * 正解, dim=1)^2)",
        uses=f"部品 (立体): max(abs({turned}) - 寸法, dim=1) <= 0",
        data={"目印": [9], "正解": [4], "寸法": [3]}
    )
    assert [fault.sentence for fault in reading.faults] == []


def test_even_problem_is_asked() -> None:
    """
    データを使わない課題では, どちらの側になっても正しい答えのことがある (2 つの
    相に分かれる計算など). 止めずに, 始めの値で決まることを伝える
    """
    terms = ("井戸: mean((f^2 - 1)^2)",
             "境目: 0.01 * mean(d(f, x)^2 + d(f, y)^2 + d(f, z)^2)",
             "量: mean(f) = 0")
    reading = read("相: f >= 0", *terms)
    note, = reading.notes
    assert reading.faults == [] and note.field == "uses"
    assert "どちら側が中になるかは、始めの値で決まります。" in note.message

    settled = read("相: f >= 0", *terms, "端: f(0, y, z) = 1")
    assert settled.faults == settled.notes == []


@pytest.mark.parametrize(("names", "use", "row"), [
    ("x, y, z: -1..1", "形: f(x, y, z) <= 0",
     "max(abs(x), abs(y), abs(z)) > 0.9, relu(0.1 - f(x, y, z)), 0))"),
    ("x, y, z: -1..1", "形: f >= 0",
     "max(abs(x), abs(y), abs(z)) > 0.9, relu(0.1 + f), 0))"),
    ("x: 0..200\ny: -30..-10\nz: -5..5", "形: f <= x^2",
     "max(abs(x - 100) / 100, abs(y + 20) / 10, abs(z) / 5) > 0.9, relu(0.1 - "
     "(f - (x ^ 2))), 0))")
])
def test_told_row_follows_the_range(names: str, use: str, row: str) -> None:
    """
    足す行は, 座標の範囲と, 比べる向きに合わせる

    Parameters
    ----------
    names: str
        座標の行
    use: str
        使う値の行
    row: str
        足す行の終わり

    Returns
    ----------
    None
    """
    fault, = read(use, SURFACE, SLOPE, names=names).faults
    assert f"「外側: 10 * mean(where({row}」" in fault.message
