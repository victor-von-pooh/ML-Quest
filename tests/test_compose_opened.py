"""
役割「式で組み立てる」で, 流量(k) = 上限 * k * (1 - k) のように値を受け取る形で書い
た決まりを, 呼んだ所の式に展開して読むことのテスト
"""

from typing import Optional

import numpy as np
import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written

DATA = {"x": [1], "y": [1], "image": [3, 8, 8]}
X, Y = np.random.default_rng(0).uniform(-1, 1, (2, 5, 1))
SCALE = 0.7


def opened_reading(
    rows: str, terms: str = "合わせる: mse(答え, 0)",
    uses: Optional[str] = None
) -> Reading:
    """
    表と画像のある課題で, 書いた行を読む関数

    Parameters
    ----------
    rows: str
        式で使うものに足す行
    terms: str = "合わせる: mse(答え, 0)"
        小さくするもの
    uses: Optional[str] = None
        学習の後に使う値

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({
        "names": f"a: 求める, 0..1\n{rows}", "terms": f"{terms} + 0 * a",
        "measures": None, "uses": uses
    }, data=DATA)

    return reading


def read_value(
    reading: Reading, name: str = "答え"
) -> np.ndarray:
    """
    読んだ式の値を, 学習のコードと同じ部品を使って計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    name: str = "答え"
        値の名前

    Returns
    ----------
    value: np.ndarray
        計算した値
    """
    torch = pytest.importorskip("torch")
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    held = {"x": X, "y": Y, "a": np.asarray(SCALE)}
    value = scope.Scope(
        {key: torch.as_tensor(item) for key, item in held.items()},
        book.Book({}, reading.values, reading.loops)
    )[name]

    return value.numpy()


def bell(value: np.ndarray) -> np.ndarray:
    """
    B スプラインの, 3 次の山の形を計算する関数

    Parameters
    ----------
    value: np.ndarray
        山の真ん中からの離れ方

    Returns
    ----------
    height: np.ndarray
        山の高さ
    """
    far = np.abs(value)
    height = np.where(far < 1, 2 / 3 - far ** 2 + far ** 3 / 2,
                      np.clip(2 - far, 0, None) ** 3 / 6)

    return height


@pytest.mark.parametrize("rows, wanted", [
    # 渡す値を替えて 2 度呼ぶ決まり. 計算の順は, 括弧で囲んだ値と同じ
    ("f(t) = a * t^2 - 1\n答え = 2 * f(x + 1) - f(-y)^2",
     2 * (SCALE * (X + 1) ** 2 - 1) - (SCALE * Y ** 2 - 1) ** 2),
    ("B(t) = relu(2 - abs(t))^3 / 6 - 4 * relu(1 - abs(t))^3 / 6\n"
     "i = reshape(arange(7) - 3, 1, 7)\n答え = B(2 * x - i) + B(y - i)",
     bell(2 * X - np.arange(-3, 4)) + bell(Y - np.arange(-3, 4))),
    # 値を 2 つ受け取る決まりと, 名前を付けて渡す値と, 渡さないときの値
    ("f(u, v) = u - 2 * v\n答え = f(x, y) + f(v=x, u=1)",
     X - 2 * Y + 1 - 2 * X),
    ("f(u, 強さ=3) = 強さ * u\n答え = f(x) + f(y, 5) + f(y, 強さ=2)",
     3 * X + 7 * Y),
    # 決まりの中で, 後ろの行の決まりを呼ぶ
    ("f(t) = g(t + 1) * g(2)\ng(t) = a * t\n答え = f(g(x))",
     SCALE * (SCALE * X + 1) * SCALE * 2),
    # 受け取る値の名前が, ほかの行の値か, 引数の名前と同じ
    ("k = 100 * x\nf(k, dim) = sum(k * x, dim=1) + dim\n答え = f(y, 2)",
     (Y * X).sum(1) + 2),
    # 名前だけを書いた式. 受け取る値が分かるか, 式に出てこなければ, その値
    ("f(x) = a * x\n答え = f + f(2)", SCALE * X + SCALE * 2),
    ("重さ(kg) = a * x\n答え = 重さ + 1", SCALE * X + 1),
    # NumPy の書き方と, 元からある関数と同じ名前
    ("f = lambda t, 幅=2: a * t / 幅\n答え = f(x) + f(y, 1)",
     SCALE * X / 2 + SCALE * Y),
    ("norm(t) = t / 4\n答え = norm(x)", X / 4)
])
def test_rules_are_read_where_they_are_called(
    rows: str, wanted: np.ndarray
) -> None:
    """
    値を受け取る形で書いた決まりは, 呼んだ所で, 渡した値を入れて計算する
    """
    reading = opened_reading(rows)
    assert not reading.faults
    assert read_value(reading) == pytest.approx(wanted)


def test_every_field_can_call_the_rule() -> None:
    """
    繰り返しの次の値と, 小さくするもの, 守る条件, 学習の後に使う値の式でも呼べる
    """
    reading = opened_reading(
        "流量(k) = a * k * (1 - k)\nr: 3 回, 始め x, 次 r + 流量(r)",
        "範囲: 流量(x) <= 2\n合わせる: mse(流量(r[-1]), y)", "流れ: 流量(x)"
    )
    assert not reading.faults
    assert reading.states["r"]["next"] == "r + (a * r * (1 - r))"
    assert reading.terms["合わせる"]["formula"] == (
        "mse(a * r[-1] * (1 - r[-1]), y) + 0 * a"
    )
    assert reading.uses["流れ"]["formula"] == "a * x * (1 - x)"
    assert reading.lines["uses", "流れ"] == (1, "流れ: 流量(x)")


def test_models_are_computed_once_for_a_value_used_twice() -> None:
    """
    受け取った値を 2 か所で使う決まりにモデルの値を渡しても, モデルは 1 度だけ計算
    する. 同じ値を渡した 2 つの呼び出しでも 1 度だけ
    """
    reading = opened_reading(
        "E: モデル x -> 4\n似(u, v) = sum(u * v, dim=1) / norm(u, dim=1)\n"
        "答え = 似(E(x), y) + 似(E(x), x)"
    )
    assert not reading.faults
    assert reading.values == {
        "答え": "(sum(似_u * y, dim=1) / norm(似_u, dim=1)) + "
                "(sum(似_u * x, dim=1) / norm(似_u, dim=1))",
        "似_u": "E(x)"
    }


@pytest.mark.parametrize("rows, name, wanted", [
    # 「始め」や「回」の字のある名前の行は, 繰り返しではない
    ("始めの値 = 差(noise(x))", "始めの値", "差_u - 差_u"),
    ("始め = 2 * x\n答え = 差(noise(始め))", "答え", "差_u - 差_u"),
    ("二回目 = 差(noise(x))", "二回目", "差_u - 差_u"),
    # PyTorch と NumPy の書き方の乱数と, 乱数を足した値
    ("答え = 差(torch.randn_like(x))", "答え", "差_u - 差_u"),
    ("答え = 差(np.random.randn(5, 1))", "答え", "差_u - 差_u"),
    ("答え = 差(x + 0.1 * torch.rand_like(x))", "答え", "差_u - 差_u"),
    # 始めの値は, 繰り返しの前に 1 度だけ計算する
    ("r: 3 回, 始め 差(noise(x)), 次 r + 差(r)", "r",
     "(差_u - 差_u)")
])
def test_draws_outside_the_steps_are_shared(
    rows: str, name: str, wanted: str
) -> None:
    """
    繰り返しの次の値の式でなければ, 受け取った値を 2 か所で使う決まりに乱数を渡せる
    """
    reading = opened_reading(f"差(u) = u - u\n{rows}",
                             f"合わせる: sum({name})")
    assert not reading.faults
    assert any(f"{word}(" in reading.values["差_u"]
               for word in ("noise", "uniform_noise", "normal"))
    assert wanted == (
        reading.states[name]["start"] if name in reading.states
        else reading.values[name]
    )


def test_data_named_like_a_step_is_not_a_step() -> None:
    """
    データの名前が「始め」でも, その値を使う行は繰り返しにならない
    """
    reading = read_written({
        "names": "差(u) = u^2 - u\n答え = 差(noise(始め))",
        "terms": "小さく: mean(答え)", "measures": None, "uses": None
    }, data={"始め": [1]})
    assert reading.values == {"答え": "差_u^2 - 差_u", "差_u": "noise(始め)"}
    assert not [fault for fault in reading.faults if "乱数" in fault.message]


def test_data_named_like_a_draw_is_not_a_draw() -> None:
    """
    データの名前が乱数の関数と同じでも, 呼んでいなければ, 繰り返しの中で渡せる
    """
    reading = read_written({
        "names": "a: 求める, 0..1\n差(u) = u^2 - u\n"
                 "r: 3 回, 始め 0 * sample, 次 r + a * 差(sample)",
        "terms": "合わせる: mean(r[-1]^2)", "measures": None, "uses": None
    }, data={"sample": [1]})
    assert not reading.faults
    assert reading.states["r"]["next"] == "r + a * (sample^2 - sample)"


def test_draws_are_shared_only_within_a_call() -> None:
    """
    受け取った値を 2 か所で使う決まりに乱数を渡すと, 1 度の呼び出しの中では同じ乱
    数を使い, 別の呼び出しでは引き直す
    """
    reading = opened_reading(
        "差(u) = u - u\n答え = 差(noise(x))\n別 = 差(noise(x))",
        "合わせる: mean(答え + 別)"
    )
    assert not reading.faults
    assert not read_value(reading).any()
    assert [text for name, text in reading.values.items()
            if name.startswith("差_u")] == ["noise(x)"] * 2


@pytest.mark.parametrize("rows, line, words", [
    ("f(u, v) = u - v\n答え = f(x)", 3,
     "f は、2 行目で、u、v の 2 つの値を受け取る式にしています。「f(x)」の渡し方"),
    ("f(u) = a * u\n答え = f(x, 幅=2)", 3, "「f(x, 幅=2)」の渡し方が合いません"),
    ("f(u) = a * u\n答え = f(x, u=2)", 3, "「f(x, u=2)」の渡し方が合いません"),
    # 終わらない計算
    ("f(n) = a * f(n - 1)\n答え = f(x)", 2, "f の式の中で f を呼ぶと、"),
    ("f(n) = g(n)\ng(n) = f(n) + 1\n答え = f(x)", 4,
     "f の計算の中で、また f を呼ぶことになるので、"),
    # 名前だけを書いた式で, 受け取る値が分からない決まり
    ("f(t) = a * t\n答え = f + x", 2, "f は、t を渡して使う式です。"),
    # 名前の重なり
    ("f(t) = a * t\nf(t) = a + t\n答え = f(x)", 3, "f は 2 行目でも書いています"),
    ("f = a * x\nf(t) = a + t\n答え = f(x)", 3, "f は 2 行目でも書いています"),
    ("x(t) = a * t\n答え = x(y)", 2, "x は、入れたデータの名前です。"),
    # 回ごとに引き直す乱数を, 2 か所で使う決まり
    ("f(u) = u^2 - u\nr: 3 回, 始め x, 次 r + a * f(noise(r))\n答え = r[-1]",
     3, "f の式は u を 2 か所で使うので、繰り返しの中で「noise(r)」を渡すと、"),
    ("f(u) = u^2 - u\nr: 3 回, 始め x, 次 r + f(torch.randn_like(r))\n"
     "答え = r[-1]", 3, "繰り返しの中で「torch.randn_like(r)」を渡すと、"),
    ("f(u) = " + " + ".join(["u * a"] * 9) + "\n"
     "答え = f(f(f(f(x))))", 3, "字を超えます。途中の値に名前を付けて、")
])
def test_calls_that_do_not_fit_are_told(
    rows: str, line: int, words: str
) -> None:
    """
    決まりと合わない呼び方は, 決まりの行の番号と, 呼んだ所を伝えて止める
    """
    faults = opened_reading(rows).faults
    assert [fault.line for fault in faults] == [line]
    assert words in faults[0].message


@pytest.mark.parametrize("rows, terms, spot, words", [
    # 決まりの式と, 渡した値の間違い
    ("f(t) = 強さ * t\n答え = f(x)", "合わせる: mse(答え, y)", ("names", 3),
     "「答え = 強さ * x」と読みました。強さ という名前がありません。"),
    ("E: モデル x -> 4\nf(u) = u^2 - u", "合わせる: mean(f(E(z)))",
     ("terms", 1), "z という名前がありません。")
])
def test_mistakes_are_told_at_the_written_line(
    rows: str, terms: str, spot: tuple[str, int], words: str
) -> None:
    """
    展開した式の間違いは, 使う人が書いた行の番号と文で伝える
    """
    fault, = opened_reading(rows, terms).faults
    assert (fault.field, fault.line) == spot
    assert fault.text == {**dict(enumerate(
        f"a\n{rows}".splitlines(), 1
    )), 1: f"{terms} + 0 * a"}[fault.line]
    assert words in fault.message


def test_other_lines_with_brackets_stay() -> None:
    """
    名前の後ろに単位などのメモを書いた行は, 決まりとは読まない
    """
    fault, = opened_reading("答え = a * x\n重さ (求める): 3").faults
    assert "名前に括弧は使えません" in fault.message
