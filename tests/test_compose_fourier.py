"""
役割「式で組み立てる」の, フーリエ変換で書いた畳み込みと相関の大きさが, 普通の決まり
と違うことを伝え, 直した行を出すことのテスト
"""

from typing import Any, Optional

import numpy as np
import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_fourier import Waves
from ml_quest.compose_lines import Fault, Reading

# 鳴らした音と録った音の組, 画像, 1 行が 1 つの時刻の表
SOUND = {"audio": [1, 64], "rec": [1, 64]}
IMAGE = {"image": [3, 12, 10]}
TABLE = {"入れた量": [1], "出た量": [1]}

# 音の長さを, データから数える式
COUNTED = "count(abs(audio) >= 0, dim=-1, keepdim=True)"


def waves(
    names: str, terms: str, data: dict[str, list[int]]
) -> tuple[Reading, list[Fault]]:
    """
    直す所の無い行を読み, フーリエ変換の大きさについての確認だけを選ぶ関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    data: dict[str, list[int]]
        データの名前から, 1 件の形

    Returns
    ----------
    found: tuple[Reading, list[Fault]]
        読んだ行と, 確認を求める所
    """
    reading = read_compose(names, terms, None, data)
    assert reading.faults == [] and reading.unfit == []
    notes = [note for note in reading.notes if "長さの平方根" in note.message]

    return reading, notes


def computed(
    reading: Reading, name: str, values: dict[str, np.ndarray]
) -> np.ndarray:
    """
    途中の量の値を, ML-ModelControl で計算する関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        途中の量の名前
    values: dict[str, np.ndarray]
        データと求める値の名前から, 値

    Returns
    ----------
    value: np.ndarray
        計算した値
    """
    torch = pytest.importorskip("torch")
    book = pytest.importorskip("ml_modelcontrol.formula.book")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    given: dict[str, Any] = {key: torch.tensor(value)
                             for key, value in values.items()}
    value = scope.Scope(given, book.Book(rows=reading.values))[name]

    return value.numpy()


def turned_sum(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    端をつないだ 2 次元の畳み込みを, フーリエ変換を使わずに計算する関数

    Parameters
    ----------
    image: np.ndarray
        最後の 2 つの軸が縦と横の値
    kernel: np.ndarray
        縦 x 横 の値

    Returns
    ----------
    total: np.ndarray
        image と同じ形の値
    """
    total = sum(
        kernel[row, column] * np.roll(image, (row, column), axis=(-2, -1))
        for row in range(kernel.shape[0]) for column in range(kernel.shape[1])
    )

    return total


@pytest.mark.parametrize(("names", "terms", "line", "example"), [
    # 1 行に書いた畳み込みと, 途中の量に分けた畳み込みと, 相関
    ("h: 求める 64\ny = real(ifft(fft(audio) * fft(h)))", "差: mse(y, rec)", 2,
     f"y = real(sqrt({COUNTED}) * ifft(fft(audio) * fft(h)))"),
    ("h: 求める 64\nX = fft(audio)\nH = fft(h)\ny = real(ifft(X * H))",
     "差: mse(y, rec)", 4, f"y = real(sqrt({COUNTED}) * ifft(X * H))"),
    ("h: 求める 64\ny = real(ifft(fft(audio) * conj(fft(h))))",
     "差: mse(y, rec)", 2,
     f"y = real(sqrt({COUNTED}) * ifft(fft(audio) * conj(fft(h))))"),
    # 自分との相関. 大きさの 2 乗も, fft した値を 2 つ掛けたもの
    ("k: 求める\ny = real(ifft(abs(fft(audio))^2))", "差: mse(k * y, rec)", 2,
     f"y = real(sqrt({COUNTED}) * ifft(abs(fft(audio))^2))"),
    # 高い周波数を落としても, 残りの大きさは同じ
    ("h: 求める 64\ny = real(ifft(where(arange(64) < 9, fft(audio) * fft(h), "
     "0)))", "差: mse(y, rec)", 2,
     f"y = real(sqrt({COUNTED}) * ifft(where(arange(64) < 9, fft(audio) * "
     "fft(h), 0)))"),
    # 掛けた数が, 長さの平方根とは違う
    ("h: 求める 64\ny = 0.5 * real(ifft(fft(audio) * fft(h)))",
     "差: mse(y, rec)", 2,
     f"y = 0.5 * real(sqrt({COUNTED}) * ifft(fft(audio) * fft(h)))"),
    # 繰り返しの中と, 小さくする式の中と, 2 乗する所
    ("h: 求める 64\nu: 5 回, 始め audio, 次 u + 0.1 * real(ifft(fft(u) * fft(h"
     ")))", "差: mse(u[-1], rec)", 2,
     "u: 5 回, 始め audio, 次 u + 0.1 * real(sqrt(count(abs(u) >= 0, dim=-1, "
     "keepdim=True)) * ifft(fft(u) * fft(h)))"),
    ("h: 求める 64", "差: mse(real(ifft(fft(audio) * fft(h))), rec)", 1,
     f"差: mse(real(sqrt({COUNTED}) * ifft(fft(audio) * fft(h))), rec)"),
    ("h: 求める 64\ny = abs(ifft(fft(audio) * fft(h))^2)", "差: mse(y, rec)", 2,
     f"y = abs((sqrt({COUNTED}) * ifft(fft(audio) * fft(h)))^2)"),
    # 3 つ掛けると, 長さの分だけ小さくなる
    ("h: 求める 64\ny = real(ifft(fft(audio) * fft(h) * fft(h)))",
     "差: mse(y, rec)", 2,
     f"y = real({COUNTED} * ifft(fft(audio) * fft(h) * fft(h)))")
])
def test_products_of_transforms_are_told(
    names: str, terms: str, line: int, example: str
) -> None:
    """
    fft した値どうしを掛けて ifft に渡す行に, 長さの平方根を掛けた行を出す. そのと
    おりに直すと, 直す所も同じ確認も出ない
    """
    _, [note] = waves(names, terms, SOUND)
    assert (note.line, note.example) == (line, example)
    size = "64" if "fft(h) * fft(h)" in names else "8"
    assert f"{size} 分の 1 の大きさになります。" in note.message
    if note.field == "terms":
        terms = example
    else:
        rows = names.split("\n")
        names = "\n".join([*rows[:line - 1], example, *rows[line:]])
    assert waves(names, terms, SOUND)[1] == []


@pytest.mark.parametrize("names", [
    # 片方だけが fft した値なら, 大きさはずれない
    "H: 求める 64, 複素数\ny = real(ifft(fft(audio) * H))",
    "k: 求める\ny = real(ifft(fft(audio) * exp(-k * arange(64))))",
    # もう直してある式. 掛ける所と, 長さの書き方はどれでもよい
    "h: 求める 64\ny = sqrt(64) * real(ifft(fft(audio) * fft(h)))",
    "h: 求める 64\ny = 64^0.5 / 2 * real(ifft(fft(audio) * fft(h)))",
    "h: 求める 64\ny = real(ifft(8 * fft(audio) * fft(h)))",
    "h: 求める 64\nX = sqrt(64) * fft(audio)\ny = real(ifft(X * fft(h)))",
    "h: 求める 64\nz = real(ifft(fft(audio) * fft(h)))\ny = z * sqrt(64)",
    "h: 求める 64\nz = real(ifft(fft(audio) * fft(h)))\ny = z / 0.125",
    f"h: 求める 64\ny = sqrt({COUNTED}) * real(ifft(fft(audio) * fft(h)))",
    # 一番大きい所の番号と, 一番大きい値で割った値は, 大きさが変わっても同じ
    "h: 求める\nずれ = argmax(real(ifft(fft(audio) * conj(fft(rec)))), "
    "dim=-1)\ny = h * audio + reshape(ずれ, -1, 1, 1)",
    "h: 求める 64\nz = real(ifft(fft(audio) * fft(h)))\ny = z / max(abs(z))",
    # 割り算では, 何倍になるかを決められない
    "h: 求める 64\ny = real(ifft(fft(rec) / (fft(h) + 0.1)))",
])
def test_right_sizes_are_not_told(names: str) -> None:
    """
    大きさがずれない式, もう直してある式, 大きさが結果に効かない式には, 何も伝えない
    """
    assert waves(names, "差: mse(y, rec)", SOUND)[1] == []


def test_length_without_data_is_a_number() -> None:
    """
    長さがデータで決まらない式では, 長さを数で書いた行を出す. 求める値が無い式では,
    求める値が大きく出ることは言わない
    """
    names = ("源: 求める 32 x 20\n核 = exp(-dist(ones(32, 1), ones(20, 1)))\n"
             "場 = real(ifft2(fft2(源) * fft2(核)))")
    _, [note] = waves(names, "差: mean((場 - 1)^2)", {})
    assert note.example == ("場 = real(sqrt(32 * 20) * ifft2(fft2(源) * "
                            "fft2(核)))")
    assert "求める値の 源 は、その分だけ大きく出ます。" in note.message
    assert "count" not in note.message
    _, [note] = waves(
        "k: 求める\ny = real(ifft(fft(audio) * fft(rec)))",
        "差: mean((k - y)^2)", SOUND
    )
    assert "求める値の" not in note.message
    assert "count(…) は、データから数えた長さです。" in note.message


@pytest.mark.parametrize("count", [64, 50])
@pytest.mark.parametrize("product", [
    "fft(長い音) * fft(長い響き)", "fft(長い響き) * conj(fft(長い音))"
])
def test_fixed_line_matches_numpy(product: str, count: int) -> None:
    """
    出した行で計算した値は, numpy の畳み込みと相関に等しい. データの長さが変わって
    も同じ
    """
    names = (f"h: 求める {count}\n"
             "長い響き = cat(h, 0 * h, dim=0)\n"
             "長い音 = cat(audio, 0 * audio, dim=2)\n"
             f"y = real(ifft({product}))")
    data = {name: [1, count] for name in SOUND}
    _, [note] = waves(names, "差: mean(y^2)", data)
    rows = [*names.split("\n")[:-1], note.example]
    reading, notes = waves("\n".join(rows), "差: mean(y^2)", data)
    assert notes == [] and "count(" in note.example
    draws = np.random.default_rng(0)
    sound, echo = draws.normal(size=(3, 1, count)), draws.normal(size=count)
    found = computed(reading, "y", {"audio": sound, "h": echo})
    if "conj" in product:
        wanted = [np.correlate(echo, row[0], "full")[count - 1:]
                  for row in sound]
        found = found[:, 0, :count]
    else:
        wanted = [np.convolve(row[0], echo) for row in sound]
        found = found[:, 0, :2 * count - 1]
    assert found == pytest.approx(np.stack(wanted))


@pytest.mark.parametrize(("names", "data", "kernel"), [
    ("ぼけ: 求める 12 x 10\ny = real(ifft2(fft2(image) * fft2(ぼけ)))", IMAGE,
     (12, 10)),
    # 縦と横を 1 つずつ変換する書き方では, ifft ごとに直す
    ("ぼけ: 求める 12 x 10\n"
     "y = real(ifft(ifft(fft(fft(image), dim=2) * fft(fft(ぼけ), dim=0)), "
     "dim=2))", IMAGE, (12, 10)),
    # 1 行が 1 つの時刻の表. 行の数は, 書き出す前には決まらない
    ("k: 求める\ny = k * real(ifft(fft(入れた量, dim=0) * fft(出た量, dim=0), "
     "dim=0))", TABLE, None)
])
def test_both_axes_and_rows_match(
    names: str, data: dict[str, list[int]], kernel: Optional[tuple[int, int]]
) -> None:
    """
    2 つの軸で変換する式と, 行に沿って変換する式でも, 出した行の値は, フーリエ変換
    を使わない畳み込みに等しい
    """
    _, [note] = waves(names, "差: mean(y^2)", data)
    fixed = f"{names[:names.index('y =')]}{note.example}"
    reading, notes = waves(fixed, "差: mean(y^2)", data)
    assert notes == []
    draws = np.random.default_rng(0)
    if kernel is None:
        assert "dim=0, keepdim=True" in note.example
        given, taken = draws.normal(size=(2, 30, 1))
        found = computed(reading, "y", {"入れた量": given, "出た量": taken,
                                        "k": np.array(1.0)})
        wanted = turned_sum(given.T, taken.T).T
    else:
        image, blur = draws.normal(size=(2, 3, 12, 10)), draws.normal(
            size=kernel
        )
        found = computed(reading, "y", {"image": image, "ぼけ": blur})
        wanted = turned_sum(image, blur)
    assert found == pytest.approx(wanted)


@pytest.mark.parametrize(("first", "last"), [
    # 畳み込みの値を掛け続け, 最後に一番大きい所の番号だけを使う式
    ("y0 = real(ifft(fft(audio) * fft(h)))", "z = argmax(y12, dim=-1)"),
    # 畳み込みの値に掛ける数を, 数だけで書いた式を重ねて決める式
    ("y0 = 1.001", "z = argmax(y12 * real(ifft(fft(audio) * fft(h))), dim=-1)")
])
def test_names_used_twice_are_looked_at_once(
    monkeypatch: pytest.MonkeyPatch, first: str, last: str
) -> None:
    """
    前の行の値を 2 回使う行が続いても, 同じ名前の式を何度もたどらない. 行ごとに 2 倍
    になる調べ方だと, この 12 行で 4,096 回を超える
    """
    called = []
    for name in ("is_felt", "number"):
        kept = getattr(Waves, name)
        monkeypatch.setattr(Waves, name, lambda *given, kept=kept: (
            called.append(1), kept(*given)
        )[1])
    lines = [f"y{order + 1} = y{order} * y{order}" for order in range(12)]
    names = "\n".join(["h: 求める 64", first, *lines, last])
    _, notes = waves(names, "差: mean((z * h[0])^2)", SOUND)
    assert notes == []
    assert 0 < len(called) < 1000
