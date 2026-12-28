"""
役割「式で組み立てる」の直した行の例が, 書いた物を落とさず, 写せば読めるこ
とを確認するテスト
"""

import math
import re
from typing import Any, Iterator, Optional

import pytest

from composed import FORMULAS
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_hints import lost_words
from ml_quest.compose_lines import FIELDS, Fault, Reading

# データの名前を使う課題の, 名前から 1 件の形
SHAPES: dict[str, dict[str, Optional[list]]] = {
    "squeeze": {"image": [1, 28, 28]},
    "inverse": {"場所": None, "時刻": None, "温度": None},
    "stores": {"横": None, "縦": None, "量": None},
    "waves": {"array": [1, 32]}, "halves": {"image": [1, 16, 16]},
    "hologram": {"array": [1, 16, 16], "target": [1, 16, 16]},
}

# 上の見本に無い書き方 (種類の言葉, 対数, 名前を並べた行, 式ごとに動かすもの)
OTHERS = ("""
z = normal(64, 1, 8)
G: モデル 波形 1 x 8 -> 2, 幅 64, 深さ 2
C: モデル 2 -> 1, 固定
a, b: 求める 3 x 2, 1e-3..10, 対数, 始め 0.5
""", """
生成 (G だけ): 0.5 * mean(C(G(z))^2)
値 (a、b だけ): sum(a * b)
下限: a >= 0.1
""", "差 (小さいほど良い、最良 0): abs(sum(a) - sum(b))")

# 例の中で, 書いた数か名前をほかのものに替えてよいと, 文で伝える所
SWAPS = ("名前に使えません", "繰り返す回数「", "1 件の大きさは",
         "「と同じ」でなく数で", "大きさだけを書きます")


def broken_rows(row: str) -> Iterator[str]:
    """
    1 行の語と記号を 1 つずつ壊した行を返す関数

    Parameters
    ----------
    row: str
        読める行

    Returns
    ----------
    broken: Iterator[str]
        語か記号を消した行と 2 回書いた行. 語なら, 前に 3 を付けた行や, 別
        の語に替えた行なども含む
    """
    pieces = re.finditer(
        r"\d+\.?\d*(?:e-?\d+)?|[^\W\d]\w*|\.\.|->|>=|[^\s\w]", row
    )
    for piece in pieces:
        word = piece.group()
        head, tail = row[:piece.start()], row[piece.end():]
        others = (f"{word}, {word}", f"3{word}", f"2 {word}", f"{word}(3)",
                  "xyz", "7") if re.match(r"\w", word) else ("/",)
        for changed in ("", f"{word} {word}", *others):
            yield f"{head}{changed}{tail}"


def read_texts(name: str, texts: list[list[str]]) -> Reading:
    """
    課題の欄の行を読む関数

    Parameters
    ----------
    name: str
        課題の名前
    texts: list[list[str]]
        欄ごとの行 (「学習の後に使う値」が無い課題では 3 つ)

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    answers = dict(zip(FIELDS, ("\n".join(rows) for rows in texts)))
    reading = read_compose(**answers, data=SHAPES.get(name))

    return reading


def reread(
    name: str, texts: list[list[str]], fault: Fault
) -> list[Fault]:
    """
    直した行の例を写して, もう一度読む関数

    Parameters
    ----------
    name: str
        課題の名前
    texts: list[list[str]]
        欄ごとの行
    fault: Fault
        例のある直す所

    Returns
    ----------
    faults: list[Fault]
        写した行に残る直す所
    """
    place = FIELDS.index(fault.field)
    fixed = [list(rows) for rows in texts]
    fixed[place][fault.line - 1:fault.line] = (
        re.findall("「(.+?)」", fault.example)
        if fault.example.startswith("「") else [fault.example]
    )
    faults = [
        item for item in read_texts(name, fixed).faults
        if (item.field, item.line) == (fault.field, fault.line)
    ]

    return faults


# 行の多い 3D の課題は, 1 行ずつ崩して読み直すのに時間がかかるので除く
@pytest.mark.parametrize("name", [
    *(name for name in FORMULAS if name != "scene"), "others"
])
def test_example_keeps_everything_written(name: str) -> None:
    """
    読めない行に出す例は, 書いた名前と数を全て残す. 例はそのまま写されるの
    で, 1 つでも消えると, 黙って別の課題になる. 写した行は, 読めない行にも,
    また同じ例の出る行にもならない
    """
    texts = [text.strip().split("\n")
             for text in {**FORMULAS, "others": OTHERS}[name]]
    assert read_texts(name, texts).faults == []
    count = 0
    for place, row in ((place, row) for place in range(len(texts))
                       for row in range(len(texts[place]))):
        for broken in dict.fromkeys(broken_rows(texts[place][row])):
            tried = [list(rows) for rows in texts]
            tried[place][row] = broken
            for fault in read_texts(name, tried).faults:
                if not fault.example:
                    continue
                count += 1
                lost = lost_words(fault.text, fault.example)
                assert not lost or any(
                    words in fault.message for words in SWAPS
                ), fault.sentence
                for left in reread(name, tried, fault):
                    assert "を読めません" not in left.message, fault.sentence
                    assert "は読めません" not in left.message, fault.sentence
                    assert left.example != fault.example, fault.sentence
    assert count


@pytest.mark.parametrize(("row", "words", "example"), [
    # 読めない入力を除いた例を出すと, 写したときに入力が 1 つ消える
    ("u: モデル 3x, t -> 1", "受け取るもの「3x」を読めません。", ""),
    ("u: モデル x ->", "「->」の後に、出すものの大きさがありません。",
     "u: モデル x -> 1"),
    ("u: モデル x 1", "「受け取るもの -> 出すものの大きさ」の形で",
     "u: モデル x -> 1"),
    ("u: モデル x -> 1, 層 3", "「層 3」を読めません。層の数は「深さ」",
     "u: モデル x -> 1, 深さ 3"),
    ("u: モデル x -> 1, width 64", "途中の層の大きさは「幅」",
     "u: モデル x -> 1, 幅 64"),
    # 出すものの名前と読むと, 幅 64 のつもりの行が 2 つの値を出すモデルになる
    ("u: モデル x -> 速度 2, 幅 は 64", "途中の層の大きさは「幅」",
     "u: モデル x -> 速度 2, 幅 64"),
    ("u: モデル x -> 速度 2, 速度 1", "「速度」という名前を 2 回", ""),
    ("u: モデル x -> 速度 2, 1", "式では、平均 か f(x)[0] のように", ""),
    ("for i in range(3)", "for 文は書けません。繰り返しは、「pos: 100 回, ", ""),
    ("for i in range(3):", "for 文は書けません。繰り返しは、「pos: 100 回, ",
     ""),
    ("x, for: 0..1", "for は、式の中では名前に使えません。", "x, for_: 0..1"),
    # 1 つの名前にも, 「,」を忘れた 2 つの名前にも読める
    ("a b: 0..1", "「x, t」のように「,」で区切ります。", ""),
    ("a b = 3", "「a b」は名前に使えません。", "a_b = 3"),
    # 桁の区切りを, 数の並びの区切りと読むと, 1 と 0 の 2 つの数になる
    ("q: 1,000", "1,000 は 1000 と書いてください。", "q: 1000"),
    ("q: 求める 2, 0..1,000", "1,000 は 1000 と", "q: 求める 2, 0..1000"),
    ("q: 100,200", "1 つの数なら 100200、並べた数なら 100, 200", ""),
    # 数の後の語は, 単位だと言い切れるときだけメモに移す
    ("q: 5 kg", "数の後に単位は書けません。", "q: 5  # kg"),
    ("q: 1.2 * 10^-3 m/s^2", "数の後に単位は", "q: 1.2 * 10^-3  # m/s^2"),
    ("q (m^2/s): 5", "名前に括弧は使えません。", "q: 5  # m^2/s"),
    ("q (求める): 5", "名前に括弧は使えません。", ""),
    ("q: 0..5 秒", "数だけを書いた行の名前を書けます。", "q: 0..5  # 秒"),
    ("q: 1 + 2i", "虚数単位は、数の後に j を付けて", "q: 1 + 2j"),
    ("q: 5 万円", "「万」は書けません。", "q: 50000  # 円"),
    ("q: 50%", "割合なら 0.5、百分率の値のまま使うなら 50 と", ""),
    ("q: 30 度", "角度は、ラジアンで「30 * pi / 180」のように", ""),
    ("q: 2 pi", "掛け算は、間に * を書きます。", "q: 2 * pi"),
    ("q: 2 k + 1", "「k + 1」を読めません。", ""),
    ("q: 1/2 pi", "「pi」を読めません。", ""),
    ("q: -5 to 5", "範囲は「..」でつないでください。", "q: -5..5"),
    ("q: [1 2 3]", "並べた数は「A: 1, 2, 3」", "q: [1, 2, 3]"),
    ("q: [[1, 2], [3]]", "行ごとの数をそろえて書きます。", ""),
    # 平方根のつもりの式を, 黙って 2 で割る式にしない
    ("q = p^1/2", "1/2 乗なら、「^(1/2)」と括弧を付けてください。", ""),
    # 「次」や「回」を忘れただけの行
    ("pos: 5 回, 始め 0, pos + p[0]", "1 回進めた次の値を書いてください。",
     "pos: 5 回, 始め 0, 次 pos + p[0]"),
    ("pos: 5, 始め 0, 次 pos + p[0]", "繰り返す回数を「50 回」のように",
     "pos: 5 回, 始め 0, 次 pos + p[0]"),
])
def test_unread_row_tells_what_to_write(
    row: str, words: str, example: str
) -> None:
    """
    「式で使うもの」の読めない行は, 何を書けばよいかを伝え, 言い切れるときだ
    け, 写せば読める例を出す
    """
    fault, *_ = read_compose(f"p: 求める 3\nx: 0..1\n{row}".replace(
        "x: 0..1\nx, for", "x, for"
    ), "a: sum(p)").faults
    assert words in fault.sentence and fault.example == example


@pytest.mark.parametrize(("terms", "words", "example"), [
    ("a: sum(p) (p >= 1)", "別の行に「下限: p >= 1」のように", ""),
    ("a (p だけ): 2 sum(p)", "この書き方は読めません。",
     "a (p だけ): 2*sum(p)"),
    ("a (p だけ): 0 <= p <= 1", "条件は、1 行に 1 つずつ",
     "「a (p だけ): 0 <= p」と「a 2 (p だけ): p <= 1」の 2 行"),
    # 読めない決まりを, 黙って捨てない
    ("a (p だけ、重み 3): sum(p)", "「重み 3」を読めません。", ""),
    ("a (重み 3): sum(p)", "式の前に掛けてください。", "a: 3 * sum(p)"),
    ("a: sum(p) <= 1,000", "1,000 は 1000 と", "a: sum(p) <= 1000"),
    ("a: sum(p) + sin(30 度)", "角度は、ラジアンで書きます。", ""),
    ("a: sum(np.array([1, 2, 3]) * p)", "関数で囲まずに、[2, 0] のように",
     "a: sum([1, 2, 3] * p)"),
    ("a: sum(p^2)^1/2", "1/2 乗なら、「^(1/2)」と括弧を付けて", ""),
    # 大きくしたいものを, 黙って小さくしない
    ("利益 (大きいほど良い): sum(p)", "この欄に書いた式は、小さくします。",
     "利益 (大きいほど良い): -sum(p)"),
    ("max: sum(p)", "この欄に書いた式は、小さくします。", "max: -sum(p)"),
])
def test_unread_formula_keeps_its_note(
    terms: str, words: str, example: str
) -> None:
    """
    式を直した例は, 式ごとに動かすものの括弧を残す. 落とすと, 写したときに
    全てを動かす式に変わる
    """
    fault, *_ = read_compose("p: 求める 3", terms).faults
    assert words in fault.sentence and fault.example == example


@pytest.mark.parametrize("written", [
    "速度 2, 圧力 1", "速度 は 2, 圧力 は 1", "速度: 2, 圧力: 1",
    "速度 = 2, 圧力 = 1", "速度 (2), 圧力 (1)", "速度は 2, 圧力は 1"
])
def test_outputs_have_any_name(written: str) -> None:
    """
    モデルが出すものは, 日本語の名前でも, 名前と大きさの間に言葉や記号があっても
    読む. 式では, その名前か番号で使い, どちらでも大きさが分かる. モデルの定義に
    書く名前は英数字にする
    """
    names = f"x, y: 0..1\n流れ: モデル x, y -> {written}, 深さ 3"
    reading = read_compose(
        names, "a: mean(速度^2) + mean(流れ(x, y)[1]^2)\nb: 速度[:, 1] = 0"
    )
    assert reading.faults == []
    config = compose_config(reading)
    assert config["models"]["流れ"]["outputs"] == ["速度", "圧力"]
    assert reading.networks["流れ"]["outputs"] == {
        "out1": {"shape": [2]}, "out2": {"shape": [1]}
    }
    assert reading.networks["流れ"]["depth"] == 3

    # 大きさの違う値を足す式は, 名前で書いても番号で書いても止まる
    for wrong in ("速度 + zeros(5)", "流れ(x, y)[0] + zeros(5)"):
        fault, = read_compose(names, f"a: mean({wrong})").faults
        assert "大きさが違うので計算できません" in fault.message


def test_mixed_output_names_stay_apart() -> None:
    """
    定義に使える名前はそのまま使い, 使えない名前に付ける番号の名前は, 書いた名前
    と重ねない. 種類の言葉だけを付けた 1 つの値は, 名前の無い値のまま
    """
    reading = read_compose(
        "f: モデル 3 -> 平均 2, out1 4, self 1, scale 5\n"
        "g: モデル 3 -> 画像 (1 x 8 x 8)\nh: モデル 3 -> 温度 1\n"
        "e = normal(6, 3)",
        "a: mean(f(e)[0]) + mean(g(e)) + mean(h(e)^2)"
    )
    assert reading.faults == []
    assert reading.networks["f"]["outputs"] == {
        "out2": {"shape": [2]}, "out1": {"shape": [4]},
        "out3": {"shape": [1]}, "scale": {"shape": [5]}
    }
    assert reading.networks["g"]["outputs"] == {
        "out": {"shape": [1, 8, 8], "kind": "image"}
    }
    assert "outputs" not in compose_config(reading)["models"]["g"]


def test_output_named_after_data_loses_its_name() -> None:
    """
    出すものが 1 つのモデルで, 出すものに当てたいデータの名前を付けた行は, 名前を
    外した行を例に出す. 例は写せば読める
    """
    data = {"面積": [1], "価格": [1]}
    for port, size in (("価格 1", "1"), ("価格 は 1", "1"), ("価格 (1)", "(1)")):
        row = f"T: モデル 面積 -> {port}, 深さ 3"
        fault, = read_compose(row, "a: mse(T(面積), 価格)", data=data).faults
        assert "出すものが 1 つなら、大きさだけを" in fault.message
        assert fault.example == f"T: モデル 面積 -> {size}, 深さ 3"
        assert not read_compose(
            fault.example, "a: mse(T(面積), 価格)", data=data
        ).faults
    fault, = read_compose(
        "T: モデル 面積 -> 価格 1, 広さ 1", "a: mean(T(面積)[0])", data=data
    ).faults
    assert "名前を替えてください" in fault.message


def test_moved_parts_can_be_listed() -> None:
    """
    動かすものは, 並べて書いても, 1 つずつに「だけ」を付けても読める
    """
    for note in ("p、q だけ", "p と q だけ", "p だけ、q だけ", "p, q だけを動かす"):
        reading = read_compose("p, q: 求める 3", f"a ({note}): sum(p * q)")
        assert reading.faults == []
        assert compose_config(reading)["terms"]["a"]["moves"] == ["p", "q"]


def test_missing_data_is_told_once() -> None:
    """
    入れていないデータの名前を 2 回使っても, 直す所は 1 つで, 空の一覧を付け
    ない
    """
    faults = read_compose("f: モデル image -> image と同じ", "a: mean(f)").faults
    told = [fault.message for fault in faults if "image" in fault.message]
    assert len(told) == 1
    assert "ありません。名前の代わりに" in told[0]


def value_of(formula: str, **names: Any) -> Any:
    """
    式を, Python の計算で値にする関数

    Parameters
    ----------
    formula: str
        式
    names: Any
        式で使う名前の値

    Returns
    ----------
    value: Any
        値
    """
    value = eval(formula.replace("^", "**"), {
        "sum": sum, "sqrt": math.sqrt, "sin": math.sin, "log": math.log,
        "pi": math.pi, **names
    })

    return value


@pytest.mark.parametrize(("body", "value"), [
    ("2 pi", 2 * math.pi), ("2pi", 2 * math.pi), ("3 sqrt(2)", 3 * 2 ** 0.5),
    ("2 (3 + 1)", 8), ("3 k", 6), ("2 k + 1", 5), ("5 x 10^-3", 0.005),
    ("1 + 2i", 1 + 2j), ("2i", 2j), ("3 - 4i", 3 - 4j),
    ("1.2 * 10^-3 m", 0.0012), ("100 / 3 秒", 100 / 3), ("1 / 3 mm", 1 / 3),
    ("3 + 2 kg", 5), ("5kg", 5), ("9.8 m/s^2", 9.8), ("10 dB", 10),
    ("5 万", 50000), ("5万円", 50000), ("3 百万", 3000000),
    ("1,000", 1000), ("10,000", 10000), ("1,000,000", 1000000),
])
def test_example_has_the_intended_number(body: str, value: Any) -> None:
    """
    勧めた例を写すと, 書いた人の意図と同じ数になる
    """
    names, terms = "p: 求める 3\nk: 2\nq: ", "a: k * abs(q) * sum(p^2)"
    fault, = read_compose(names + body, terms).faults
    assert fault.example.startswith("q: "), fault.sentence
    reading = read_compose(names + fault.example.removeprefix("q: "), terms)
    assert reading.faults == []
    number = value_of(str(reading.constants["q"]), k=2)
    assert number == pytest.approx(value)


@pytest.mark.parametrize(("body", "bounds"), [
    ("-5 to 5", [-5, 5]), ("0 - 5", [0, 5]), ("0..5 秒", [0, 5]),
    ("求める 2, 0..1,000", [0, 1000]), ("求める 2, 0..1000 円", [0, 1000]),
    ("求める 2, 0-1", [0, 1]),
])
def test_example_has_the_intended_range(body: str, bounds: list) -> None:
    """
    範囲の直し方の例を写すと, 書いた人の意図と同じ下と上になる
    """
    names, terms = "p: 求める 3\nq: ", "a: sum(p^2) * mean(q)"
    fault, = read_compose(names + body, terms).faults
    assert fault.example.startswith("q: "), fault.sentence
    reading = read_compose(names + fault.example.removeprefix("q: "), terms)
    assert reading.faults == []
    unknown = reading.unknowns.get("q", {})
    assert bounds == reading.places.get(
        "q", [unknown.get("low"), unknown.get("high")]
    )


@pytest.mark.parametrize(("body", "words"), [
    # 2 つの意味に読めるか, 続きを読めない値には, 値の変わる例を出さない
    ("50%", "割合なら 0.5、百分率の値のまま使うなら 50"),
    ("35 度", "「35 * pi / 180」"), ("30°", "「30 * pi / 180」"),
    ("30deg", "「30 * pi / 180」"), ("1,500", "1500、並べた数なら 1, 500"),
    ("[1,000, 2,000]", "1,000 は 1000 と"), ("10,000 円", "10,000 は 10000 と"),
    # 「,」の後を空けた所と空けない所が混ざれば, 並べた数の中でも区切りに見える
    ("[1,200, 2,500]", "「1,200」は、1 つの数にも、並べた数にも読めます。"),
    ("[1,200、2,500]", "「1,200」は、1 つの数にも、並べた数にも読めます。"),
    ("[[1,200, 2,500], [3,100, 4,200]]", "「1,200」は、1 つの数にも、並べた数"),
    ("2 c + 1", "「c + 1」を読めません"), ("1/2 k", "「k」を読めません"),
    ("3 c", "「c」を読めません"), ("5 10^-3", "「10^-3」を読めません"),
    ("0 か 1 を 3 個", "0 か 1 か、いくつかの中のどれか"),
    ("5 ± 1", "「± 1」を読めません"), ("5 以上", "「以上」を読めません"),
    ("2 または 3", "「または 3」を読めません"),
    ("1 回あたり 5", "「回あたり 5」を読めません"),
    ("4 x 4 の単位行列", "「x 4 の単位行列」を読めません"),
])
def test_unclear_number_has_no_example(body: str, words: str) -> None:
    """
    意図を言い切れない値には, 直した行の例を出さず, 選び方を文で伝える
    """
    fault = read_compose(
        f"p: 求める 3\nk: 2\nq: {body}", "a: sum(p^2) * sum(q) * k"
    ).faults[0]
    assert words in fault.message and not fault.example, fault.sentence


def test_later_names_are_not_units() -> None:
    """
    後の行で書いた名前は, 単位と決めてメモに移さない. 移すと, 掛け算が消える
    """
    terms = "a: w * sum(p^2)"
    fault, = read_compose("p: 求める 3\nw: 2 m\nm: 3", terms).faults
    assert "掛け算なら「2 * m」、単位のメモなら「2  # m」" in fault.message
    assert fault.example == ""
    for names in ("w: 2 m", "w: 2 m\n長さ: 3", "w: 2 m\n長さ 3 m"):
        fault = read_compose(f"p: 求める 3\n{names}", terms).faults[0]
        assert fault.example == "w: 2  # m"
    fault, = read_compose("p: 求める 3\nm: 2 m", "a: m * sum(p^2)").faults
    assert fault.example == "m: 2  # m"

    # 入れたデータの列の名前も同じ
    fault, = read_compose("p: 求める 3\nw: 2 m", terms, None,
                          {"m": [1]}).faults
    assert fault.example == ""


@pytest.mark.parametrize(("row", "value"), [
    ("利益 (大きいほど良い): sum(p)", -6), ("利益 (最大): sum(p)", -6),
    ("利益 (大きく): sum(p)", -6), ("利益 (大きい方が良い): sum(p)", -6),
    ("利益 (MAX): sum(p)", -6), ("利益を最大限にする: sum(p)", -6),
    ("Maximize 利益: sum(p)", -6), ("利益 (円、大きいほど良い): sum(p)", -6),
    ("max: sum(p)", -6), ("利益の最大化: sum(p)", -6),
    ("大きくする: 2 * sum(p)", -12), ("a (重み 3): sum(p)", 18),
    ("a: ln(p[0])", math.log(2)), ("a: sum(p) - 1,000", -994),
    ("a: 2sum(p)", 12), ("a: 2 sum(p) + 3k", 27),
])
def test_example_has_the_intended_formula(row: str, value: float) -> None:
    """
    小さくする式の例を写すと, 書いた人の意図と同じ値を小さくする
    """
    fault, = read_compose("p: 求める 3\nk: 5", f"{row}\nb: k * p").faults[:1]
    assert fault.example, fault.sentence
    reading = read_compose("p: 求める 3\nk: 5", fault.example)
    assert reading.faults == [] or "k " in reading.faults[0].message
    term, = reading.terms.values()
    assert term.get("weight", 1) * value_of(
        term["formula"], p=[2, 1, 3], k=5
    ) == pytest.approx(value)


def test_plain_numbers_stay_readable() -> None:
    """
    関数に渡す値, 「、」で並べた数, 空白を空けて並べた数は, 桁の区切りと間違
    えない. 小さくするものの名前には「最大」も使える
    """
    reading = read_compose(
        "p: 求める 3\nA: 100, 200, 300\nB: 100、200、300\n"
        "C: [100,200,300]\nz = normal(256,128)\n"
        "D: [[120,250,300], [400,500,600]]",
        "a: sum((A + B + C) * p) * mean(z)\n最大の誤差: max(abs(p))\n"
        "b: sum(p)^(1/2) + sum(p)^2 / 3\nc: sum(D @ p)\n"
        "最大の長さ: max(p)\n長さ (最大): max(p)\n重み (大きさ): norm(p)"
    )
    assert reading.faults == []
    assert reading.constants["A"] == reading.constants["B"] == [100, 200, 300]
    assert reading.constants["C"] == [100, 200, 300]
    assert reading.constants["D"] == [[120, 250, 300], [400, 500, 600]]


def test_measure_may_share_name_with_term() -> None:
    """
    小さくする緩めた値と, 確認する本当の値は, 同じ名前で書ける. 見分けられるよう
    に言葉を足した名前と, 足したことを伝える文を返す. 同じ欄の中の同じ名前は止める
    """
    names, terms = "p: 求める 3", "距離: sum(p^2)\n広さ (dB): mean(p)"
    reading = read_compose(
        names, terms, "距離 (最良 0): norm(p)\n広さ (dB): max(p)\n幅: min(p)"
    )
    assert reading.faults == []
    assert list(reading.terms) == ["距離", "広さ (dB)"]
    assert compose_config(reading)["measures"] == {
        "距離 (確認)": {"formula": "norm(p)", "known": 0},
        "広さ (dB) (確認)": {"formula": "max(p)"}, "幅": {"formula": "min(p)"}
    }
    assert [(note.field, note.line) for note in reading.notes] == [
        ("measures", 1), ("measures", 2)
    ]
    assert "「距離 (確認)」と表示して" in reading.notes[0].message

    for goals, checks in (
        (terms, "距離: norm(p)\n距離: max(p)"),
        (terms, "幅: norm(p)\n幅: max(p)"),
        (f"{terms}\n距離: max(p)", None)
    ):
        fault, = read_compose(names, goals, checks).faults
        assert "という名前を 2 回使っています" in fault.message
        assert " 2: max(p)" in fault.example


def test_shared_name_can_choose_the_best() -> None:
    """
    小さくするものと同じ名前の値で最良の時点を選ぶと, 設定の best は, 言葉を足し
    た後の名前になる. ML-Found もその設定を断らない
    """
    reading = read_compose("p: 求める 3", "高さ: sum(p^2)", (
        "高さ (小さいほど良い、最良の時点を選ぶ): max(p^2)"
    ))
    assert reading.faults == []
    config = compose_config(reading)
    assert config["best"] == "高さ (確認)"
    assert list(config["measures"]) == ["高さ (確認)"]
    pytest.importorskip("torch")
    found = pytest.importorskip("ml_found.compose.definition")
    assert found.definition_errors(config) == []


@pytest.mark.parametrize(("terms", "row", "words"), [
    ("和: sum(arange(5) * x)", "和 (小さいほど良い、最良の時点を選ぶ): sum(x)",
     "いつも残すので、「最良の時点を選ぶ」は使いません。消してください。"),
    # 読めない行と, 直した行の例の名前は, 選ぶ値の名前にしない
    ("和: sum(arange(5) * x)", "量 (最良の時点を選ぶ): sum(x)",
     "値が小さいほど良いか、大きいほど良いかも書いてください。"),
    ("和: sum(arange(5) * x)\n和 (確認): sum(x)",
     "和 (小さいほど良い、最良の時点を選ぶ): sum(x)",
     "「和」という名前を 2 回使っています。")
])
def test_order_with_the_best_row_is_told(
    terms: str, row: str, words: str
) -> None:
    """
    順番を求める課題に「最良の時点を選ぶ」と書いた行は, 小さくするものと同じ名前
    でも, 読めない行でも, 途中で止まらずに直す所として伝える
    """
    fault, = read_compose("x: 求める 順列 5", terms, row).faults
    assert (fault.field, fault.line) == ("measures", 1)
    assert words in fault.message


def test_direction_of_measures_is_read() -> None:
    """
    確認に使う値の向きは, 「大きいほど」のほかの言い方でも読む. 向きの無い値
    には, 良し悪しを付けない. 最良の時点を選ぶ値には, 向きが要る
    """
    reading = read_compose(
        "p: 求める 3", "a: sum(p^2)",
        "利益 (最大化): sum(p)\n精度 (高いほど良い): max(p)\n"
        "合計 (大きく): sum(p)\n平均 (大きい方が良い、最良 1): mean(p)\n"
        "最小 (MAX): min(p)\n利益の最大化: sum(p)\n"
        "誤差 (最大): max(abs(p))\n長さ (短いほど良い): norm(p)\n"
        "誤差 (最小化、最良の時点を選ぶ): norm(p)\n重み (大きさ): norm(p)\n"
        "使ったお金: sum(p)\n着いた位置 (最良 3): p[0]\n"
        "お金 (安いほど良い): sum(p)\n時間 (早いほど良い): p[0]\n"
        "重さ (値が軽いほど良い): sum(p)\n二乗誤差 (↓): norm(p)\n"
        "err (lower is better): norm(p)\nrate (The higher the better): p[1]\n"
        "差 (0 に近いほど良い): mean(abs(p)) + p[0]^2"
    )
    assert reading.faults == []
    ways = {name: item.get("better")
            for name, item in reading.measures.items()}
    assert ways == {
        **dict.fromkeys(["利益", "精度", "合計", "平均", "最小", "利益の最大化",
                         "rate"], "higher"),
        **dict.fromkeys(["長さ", "誤差", "お金", "時間", "重さ", "二乗誤差",
                         "err", "差"], "lower"),
        **dict.fromkeys(["誤差 (最大)", "重み (大きさ)", "使ったお金",
                         "着いた位置"])
    }
    assert reading.measures["平均"]["known"] == 1
    assert compose_config(reading)["measures"]["着いた位置"] == {
        "formula": "p[0]", "known": 3
    }

    fault, = read_compose(
        "p: 求める 3", "a: sum(p^2)", "位置 (最良の時点を選ぶ): p[0]"
    ).faults
    assert "大きいほど良いかも書いて" in fault.message


@pytest.mark.parametrize(("better", "titles"), [
    ("lower", [
        "費用 (大きいほど悪い)", "費用 (高いほど困る)", "費用 (高いと悪い)",
        "費用 (大きくしたくない)", "費用 (大きくなるほど悪い)",
        "費用 (高くなると困る)", "費用 (大きい方が良くない)",
        "費用 (大きいほど望ましくない)", "費用 (大きいのは困る)",
        "費用 (大きいほど危険)", "費用が高いほど悪い", "費用 (最大にしたくない)",
        "費用 (小さいほど良い、大きいほど悪い)", "損失 (小さいほど良い)",
        "最大の費用 (小さいほど良い)", "利益の最大化 (小さいほど良い)",
        "悪い点の数 (少ないほど良い)", "err (higher is worse)",
        "err (lower is better, higher is worse)", "err (more is bad)",
        "差 (0 から遠いほど悪い)"
    ]),
    ("higher", [
        "ずれ (少ないほど悪い)", "速さ (低いほど困る)", "利益が少ないほど悪い",
        "利益 (小さくなると困る)", "利益 (大きいほど良くなる)",
        "利益 (大きいほど良く小さいほど悪い)", "余裕 (小さいほど危ない)",
        "余裕 (大きい値が良い)", "悪さ (大きいほど良い)",
        "acc (lower is worse)", "差 (0 に近いほど悪い)",
        "差 (0 から離れるほど良い)", "利益の最大化問題"
    ]),
    (None, [
        "上位の平均 (大きい 3 つ)", "平均 (高い所だけ)",
        "大きいほど選ばれやすい確率"
    ])
])
def test_bad_direction_is_turned(
    better: Optional[str], titles: list[str]
) -> None:
    """
    「少ないほど悪い」のように悪い方を書いた向きは, 良い方に直して読む
    """
    for title in titles:
        reading = read_compose(
            "p: 求める 3", "a: sum(p^2)", f"{title}: abs(p[0])"
        )
        assert reading.faults == [], title
        measure, = reading.measures.values()
        assert measure.get("better") == better, title


@pytest.mark.parametrize("title", [
    "利益 (大きいほど良いとは限らない)", "利益 (大きいほど悪くない)",
    "利益 (大きいほど良い、小さいほど良い)", "利益 (大きいほど安い)",
    "利益 (大きいほど損が少ない)", "お金 (増えるほど悪い)",
    "お金 (増えると困る)", "処理 (速いほど悪い)", "acc (larger is not better)",
    "差 (0 に近いほど良いとは限らない)"
])
def test_undecided_direction_is_asked(title: str) -> None:
    """
    良い向きを決められない書き方は, どちらかに決めずに書き直すように伝える
    """
    fault, = read_compose(
        "p: 求める 3", "a: sum(p^2)", f"{title}: abs(p[0])"
    ).faults
    assert "どちらが良いのかを読めません。" in fault.message
    assert "ほど良い」" in fault.message


@pytest.mark.parametrize("title", [
    "量 (多いほど良いが多すぎると悪い)", "量 (多いほど良い、多すぎると悪い)",
    "温度 (高すぎても低すぎても悪い)", "温度 (高すぎない)",
    "温度 (ちょうど良い所がある)", "量が多すぎると悪い",
    "量が多すぎると悪い (最良 3)"
])
def test_middle_direction_is_asked(title: str) -> None:
    """
    ちょうど良い所がある値は, 一番良い値との差の書き方を伝える. 書き方の例は,
    そのまま読める
    """
    fault, = read_compose(
        "p: 求める 3", "a: sum(p^2)", f"{title}: abs(p[0])"
    ).faults
    assert "値がいくつのときに一番良いのかを読めません。" in fault.message
    example = re.search("「([^「」]*: abs[^「」]*)」", fault.message)
    assert example is not None
    reading = read_compose("u: 求める 3", "a: sum(u^2)", example.group(1))
    assert reading.faults == []
    assert [item["better"] for item in reading.measures.values()] == ["lower"]


def test_passed_things_are_not_directions() -> None:
    """
    「過ぎ」が付いても, 良し悪しを書いていない名前は値の説明. 括弧の中に向きが
    あれば, その向きに読む
    """
    reading = read_compose(
        "p: 求める 3", "a: sum(p^2)", "通り過ぎない車の数: p[0]\n"
        "通り過ぎると止まる車の数 (少ないほど良い): p[1]"
    )
    assert reading.faults == []
    assert [item.get("better") for item in reading.measures.values()] == [
        None, "lower"
    ]


def test_term_with_bad_direction_is_kept() -> None:
    """
    小さくする式の名前に「大きいほど悪い」と書いても, 大きくしたい値とは読まな
    い. 「少ないほど悪い」は大きくしたい値と読んで伝える
    """
    kept = "費用 (大きいほど悪い): sum(p^2)"
    assert read_compose("p: 求める 3", kept, "").faults == []
    fault, = read_compose(
        "p: 求める 3", "利益 (少ないほど悪い): sum(p)\n下限: p >= 0", ""
    ).faults
    assert "大きくしたいものは、式の前に - を付けて" in fault.message
    assert fault.example == "利益 (少ないほど悪い): -sum(p)"


@pytest.mark.parametrize(("row", "example"), [
    ("処理 (速いほど良い): p[0]", ""),
    ("処理 (速いほど良い、学習の後だけ): p[0]", ""),
    ("点 (ほかより上がいい方が良い): p[0]", ""),
    ("score (faster is better): p[0]", ""),
    ("ずれ (0 に近いほど良い): mean(p)",
     "ずれ (小さいほど良い): abs(mean(p))"),
    ("比 (1 に近いほど良い): p[0] / p[1]",
     "比 (小さいほど良い): abs(p[0] / p[1] - 1)"),
    ("温度 (-3 に近い方が良い): p[0]", "温度 (小さいほど良い): abs(p[0] + 3)"),
    ("比 (1 に近いほど良い、最良 1): p[0]", ""),
    ("比 (1 から離れるほど悪い): p[0]", "比 (小さいほど良い): abs(p[0] - 1)"),
])
def test_unread_direction_is_asked(row: str, example: str) -> None:
    """
    向きを書いたのに読めないときは, 黙って捨てずに書き直すように伝える. 決まった
    値に近いほど良い値は, 差の大きさにした例を出す
    """
    fault, = read_compose("p: 求める 3", "a: sum(p^2)", row).faults
    assert "小さいほど良い" in fault.message
    assert fault.example == example
    if example:
        reading = read_compose("p: 求める 3", "a: sum(p^2)", example)
        assert reading.faults == []
        assert [item["better"] for item in reading.measures.values()] == [
            "lower"
        ]


def test_other_notes_are_not_directions() -> None:
    """
    向きでない注釈は, 名前の一部のまま残す
    """
    rows = ["個数 (3 割ほど): p[0]", "使い方がいろいろ: p[0]",
            "スピン↑: p[0]", "差 (0 に近い所): p[0]"]
    reading = read_compose("p: 求める 3", "a: sum(p^2)", "\n".join(rows))
    assert reading.faults == []
    assert list(reading.measures) == [row.split(":")[0] for row in rows]
    assert not any("better" in item for item in reading.measures.values())


@pytest.mark.parametrize(("title", "name", "item"), [
    ("音の比 (dB、大きいほど良い)", "音の比 (dB)", {"better": "higher"}),
    ("たわみ (最良 3.2、mm)", "たわみ (mm)", {"known": 3.2}),
    ("広さ (小さいほど良い、m^2、最良 4)", "広さ (m^2)",
     {"better": "lower", "known": 4}),
    ("費用 (1 日あたり) (円、学習の後だけ)", "費用 (1 日あたり) (円)",
     {"final": True}),
    # 「/」は学習の記録で名前を分けるので, 見た目の同じ割り算の記号で残す
    ("差 (対数、bit/s、小さいほど良い)", "差 (対数、bit\N{DIVISION SLASH}s)",
     {"better": "lower"}),
    ("速さ (m/s)", "速さ (m\N{DIVISION SLASH}s)", {})
])
def test_units_stay_in_names(title: str, name: str, item: dict) -> None:
    """
    向きや既知の値と一緒に書いた単位は, 結果の表でも見えるように名前に残す
    """
    reading = read_compose("p: 求める 3", "a: sum(p^2)", f"{title}: p[0]")
    assert reading.faults == []
    assert reading.measures == {name: {"formula": "p[0]", **item}}
    assert ("measures", name) in reading.lines


def test_best_moment_is_chosen_by_name_with_unit() -> None:
    """
    最良の時点を選ぶ値にも単位を書ける
    """
    row = "半径 (mm、大きいほど良い、最良の時点を選ぶ): p[0]"
    reading = read_compose("p: 求める 3", "a: sum(p^2)", row)
    assert reading.faults == []
    assert reading.best == "半径 (mm)" and reading.best in reading.measures


@pytest.mark.parametrize("note", [
    "最高値 3", "正解 5", "学習後だけ", "ベスト 12", "best"
])
def test_misspelled_notes_are_told(note: str) -> None:
    """
    既知の値や学習の決まりの書き間違いは, 単位と取り違えずに書き方を伝える
    """
    fault, = read_compose("p: 求める 3", "a: sum(p^2)",
                          f"半径 ({note}、大きいほど良い): p[0]").faults
    assert f"「{note}」を読めません。" in fault.message


@pytest.mark.parametrize("formula", ["sum(-p)", "0 - sum(p)", "3 * sum(-p)"])
def test_turned_formula_is_not_turned_again(formula: str) -> None:
    """
    既に - のある式には, もう 1 つ - を付ける例を出さず, 向きを確かめる文にす
    る. 写すと, 元の向きに戻ってしまう
    """
    fault, = read_compose("p: 求める 3", f"利益の最大化: {formula}").faults
    assert fault.example == ""
    assert "既に - を付けて" in fault.message
    assert "名前から「最大化」を外してください。" in fault.message
    assert read_compose("p: 求める 3", f"利益: {formula}").faults == []
    assert read_compose("p: 求める 3", "利益の最大化: -sum(p)").faults == []
