"""
役割「式で組み立てる」で, 件数を名前で書いた乱数などの行に, 入れたデータの名前
を使った書き方を伝えることを確認するテスト
"""

import re
from typing import Optional

import pytest

from ml_quest.compose import read_compose

# 画像と, 表の 2 つの列 (需要を答える)
PHOTO = {"image": [3, 48, 48]}
TABLE = {"需要": [1], "気温": [1]}

# 画像と表を受け取るモデルの行と式
DRAWN = ("z = {}\nE: モデル 画像 3 x 48 x 48 -> 1",
         "a: mse(E(image * mean(z)), image[:, :1, 0, 0])")
FORECAST = ("z = {}\nG: モデル 気温 -> 1", "a: mse(G + mean(z), 需要)")


def told(names: str, terms: str, data: Optional[dict]) -> list[str]:
    """
    直す所の文を並べる関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    data: Optional[dict]
        データの名前から, 1 件の形

    Returns
    ----------
    texts: list[str]
        直す所の文 (無ければ空)
    """
    texts = [fault.message
             for fault in read_compose(names, terms, None, data).faults]

    return texts


@pytest.mark.parametrize("count", [
    "件数", "枚数", "バッチサイズ", "batch_size", "B", "-1", "len(image)",
    "size(image, 0)", "image.shape[0]", "image.size(0)"
])
def test_count_is_told_with_the_data_name(count: str) -> None:
    """
    件数のつもりの書き方には, 入れた画像の名前で, そのまま写せる書き方を伝える
    """
    names, terms = DRAWN
    message, = told(names.format(f"uniform({count}, 1, 1, 1)"), terms, PHOTO)
    assert message == (
        f"uniform({count}, 1, 1, 1) の {count} は、式では使えません。代わりに"
        "「uniform_noise(image[:, :1, :1, :1])」と書くと、1 件ごとに違う乱数に"
        "なります。"
    )


@pytest.mark.parametrize(("task", "data", "written", "fixed"), [
    # 書いた軸の数と大きさにそろえる
    (DRAWN, PHOTO, "normal(件数, 1)", "noise(image[:, :1, 0, 0])"),
    (DRAWN, PHOTO, "normal(件数, 3)",
     "noise(image[:, :1, 0, 0] * ones(1, 3))"),
    (DRAWN, PHOTO, "normal(件数, 3, 48, 48)", "noise(image)"),
    (DRAWN, PHOTO, "uniform(件数)", "uniform_noise(image[:, 0, 0, 0])"),
    (DRAWN, PHOTO, "uniform(件数, 1, 1, 1, 1)",
     "uniform_noise(reshape(image[:, 0, 0, 0], -1, 1, 1, 1, 1))"),
    # ほかの作り方と, PyTorch での名前
    (DRAWN, PHOTO, "zeros(件数, 1)", "image[:, :1, 0, 0] * 0"),
    (DRAWN, PHOTO, "ones(件数, 1)", "(image[:, :1, 0, 0] * 0 + 1)"),
    (DRAWN, PHOTO, "randint(10, 件数, 1)",
     "int(10 * uniform_noise(image[:, :1, 0, 0]))"),
    (DRAWN, PHOTO, "randn(件数, 1)", "noise(image[:, :1, 0, 0])"),
    (DRAWN, PHOTO, "uniform_noise(件数, 1)",
     "uniform_noise(image[:, :1, 0, 0])"),
    # 答えの列でなく, モデルに渡す列から作る
    (FORECAST, TABLE, "normal(件数, 1)", "noise(気温)"),
    (FORECAST, TABLE, "normal(件数, 4)", "noise(気温 * ones(1, 4))"),
    (FORECAST, TABLE, "normal(件数, 1, 1)", "noise(reshape(気温, -1, 1, 1))"),
    # 範囲から取る座標
    (("x: 0..1\nz = {}\nu: モデル x -> 1", "a: mse(u + mean(z), x)"), None,
     "uniform(件数, 1)", "uniform_noise(x)")
])
def test_shown_way_is_read(
    task: tuple[str, str], data: Optional[dict], written: str, fixed: str
) -> None:
    """
    書いた軸の数に合わせた書き方を伝える. そのとおりに書くと, 直す所が残らない
    """
    names, terms = task
    message, = told(names.format(written), terms, data)
    assert f"代わりに「{fixed}」と書くと、" in message
    assert told(names.format(fixed), terms, data) == []


def test_complex_data_gives_real_draws() -> None:
    """
    複素数のデータと同じ形の乱数は複素数になるので, 絶対値から作る
    """
    reading = read_compose(
        "z = uniform(件数, 1)\nG: モデル 8 -> 8",
        "a: mean(abs(G(real(array)) - z)^2)", None, {"array": [8]},
        {"array": {"complex": True}}
    )
    fault, = reading.faults
    assert "「uniform_noise(abs(array[:, :1]))」" in fault.message


def test_other_names_show_both_ways() -> None:
    """
    件数のつもりとは限らない名前には, 決まった数だけ作る書き方も伝える
    """
    names, terms = DRAWN
    message, = told(names.format("uniform(N, 1, 1, 1)"), terms, PHOTO)
    assert ("1 件ごとに違う乱数にするなら「uniform_noise(image[:, :1, :1, :1])」"
            "、決まった数だけ作るなら「uniform(256, 1, 1, 1)」と書きます。"
            ) in message
    for fixed in re.findall("「(.+?)」", message):
        assert told(names.format(fixed), terms, PHOTO) == []


@pytest.mark.parametrize("data", [
    # データも座標も無い課題と, 番号しか無い課題
    None, {"text": [16]}
])
def test_count_is_a_number_without_lenders(data: Optional[dict]) -> None:
    """
    同じ件数だけ値を作れるデータが無ければ, 作る数を数で書くように伝える
    """
    reading = read_compose(
        "z = normal(件数, 2)\nG: モデル 2 -> 1", "a: mean(G(z)^2)", None,
        data, data and {"text": {"text": True}}
    )
    assert reading.faults[0].message.endswith(
        "作る数を、「normal(256, 2)」のように数で書いてください。"
    )


@pytest.mark.parametrize(("written", "fixed"), [
    ("normal(件数, 件数)", "normal(256, 256)"),
    ("uniform(件数, N, 1)", "uniform(256, 256, 1)"),
    ("uniform(件数, -1)", "uniform(256, 256)"),
    ("randint(件数, 件数, 1)", "randint(256, 256, 1)")
])
def test_every_count_becomes_a_number(written: str, fixed: str) -> None:
    """
    2 つ目からの数にも使えない名前があれば, 全て数にした書き方だけを伝える. その
    とおりに書くと, 直す所が残らない
    """
    rows = "z = {}\nG: モデル 気温 -> 1"
    terms = "a: mse(G(気温), 需要) + 0 * mean(z)"
    message, = told(rows.format(written), terms, TABLE)
    assert message.endswith(
        f"作る数を、「{fixed}」のように数で書いてください。"
    )
    assert told(rows.format(fixed), terms, TABLE) == []


@pytest.mark.parametrize(("line", "words"), [
    ("作る点: G(normal(件数, 2))", ""),
    ("作る点: G(normal(N, 2))",
     "「normal(件数, 2)」と書くと、使うときに作る数を決められます。")
])
def test_count_is_usable_after_training(line: str, words: str) -> None:
    """
    学習の後に使う値では, 件数という名前で, 使うときに作る数を決められる
    """
    faults = read_compose("G: モデル 2 -> 1", "a: mean(G(normal(256, 2))^2)",
                          uses=line).faults
    assert bool(faults) == bool(words)
    assert all(words in fault.message for fault in faults)


@pytest.mark.parametrize(("rows", "words"), [
    # 数と, 数を付けた名前と, その計算
    ("z = normal(2^8, 1)", ""), ("点の数: 500\nz = normal(点の数, 1)", ""),
    ("点の数: 500\nz = normal(round(点の数 / 2), 1)", ""),
    ("z = noise(気温)", ""),
    # ある名前の書き間違いには, 近い名前を伝える
    ("点の数: 500\nz = normal(点数, 1)", "近い名前: 点の数。")
])
def test_written_counts_are_kept(rows: str, words: str) -> None:
    """
    決まった数を並べる正しい書き方は止めない
    """
    names, terms = FORECAST
    faults = told(names.replace("z = {}", rows), terms, TABLE)
    assert bool(faults) == bool(words)
    assert all(words in message for message in faults)


# 大きさの所に値を渡した式と, 直した式 (直せなければ空)
ALIKE = [
    ("mean((G(気温) - ones(需要))^2)", "mean((G(気温) - (需要 * 0 + 1))^2)"),
    ("mean((G(気温) - zeros(需要 - 気温))^2)",
     "mean((G(気温) - ((需要 - 気温) * 0))^2)"),
    ("mean((G(normal(気温)) - 需要)^2)", "mean((G(noise(気温)) - 需要)^2)"),
    ("mean((G(気温) - randint(5, 需要))^2)",
     "mean((G(気温) - int(5 * uniform_noise(需要)))^2)"),
    ("mean((G(気温) * ones(気温, 4) - 需要)^2)",
     "mean((G(気温) * (気温 * ones(1, 4) * 0 + 1) - 需要)^2)"),
    # 途中の量を通していても, 計算した値なら大きさには使えない
    ("mean((G(気温) - ones(差))^2)", "mean((G(気温) - (差 * 0 + 1))^2)"),
    ("mean((G(気温) - ones(12, 需要))^2)", "")
]


@pytest.mark.parametrize(("term", "fixed"), ALIKE)
def test_value_as_a_size_is_told(term: str, fixed: str) -> None:
    """
    ones(需要) のように, 大きさの所に値を渡した式は, 値と同じ件数だけ並べる書き方に
    直した行を出す. 直した行なら, 直す所が無くなる
    """
    names = "G: モデル 1 -> 1\n差 = 需要 - 気温"
    fault, = read_compose(names, f"a: {term}", "", data=TABLE).faults
    assert "は値なので、大きさには使えません。" in fault.message
    assert fault.example == (f"a: {fixed}" if fixed else "")
    if fixed:
        assert read_compose(names, f"a: {fixed}", "", data=TABLE).faults == []


def test_place_as_a_size_is_told_after_training() -> None:
    """
    学習の後に使う値で, 範囲から取る座標を大きさに渡した式も, 学習の前に伝える
    """
    names = "x, y: -1..1\nz: 求める 60 x 4, -3..3\nG: モデル 6 -> 1"
    term = "a: mse(G(cat(z[番号[:, 0]], 気温, 需要, dim=1)), 需要)"
    data = {**TABLE, "番号": [1]}
    shape = "3 番の形 (輪郭): G(cat(z[3:4] * {}, x, y, dim=1)) <= 0"
    fault, = read_compose(names, term, "", uses=shape.format("ones(x)"),
                          data=data).faults
    assert "x と同じ大きさで 1 を並べるなら、「(x * 0 + 1)」と" in fault.message
    assert fault.example == shape.format("(x * 0 + 1)")
    assert read_compose(names, term, "", uses=fault.example,
                        data=data).faults == []


@pytest.mark.parametrize("size", ["幅", "幅 + 1", "2 * 3", "len"])
def test_sizes_in_numbers_are_kept(size: str) -> None:
    """
    決まっている数の名前と, 数だけの式は, 大きさに使える
    """
    names = "G: モデル 気温 -> 1\n幅 = 4\nlen = 幅 * 2"
    term = f"a: mse(G, 需要) + 0 * mean(ones(1, {size}))"
    assert read_compose(names, term, "", data=TABLE).faults == []
