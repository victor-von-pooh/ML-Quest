"""
役割「式で組み立てる」の形の計算が, ML-Found で計算した値の形と同じになること
を確認するテスト
"""

import re
from typing import Any, Optional

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_shapes import ROWS, Shapes
from ml_quest.formula_syntax import FUNCTIONS, parse_formula

# 形の分かる値. 番号のほかは, 学習で求める値
NAMES = """
番号: 0, 2, 1, 1, 0, 2, 2
組: [[0, 1, 2], [2, 1, 0]]
数: 3
a: 求める 4 x 3
b: 求める 4 x 3
v: 求める 3
辺: 求める 7 x 2
横: 求める 5 x 7
正方: 求める 3 x 3
束: 求める 6 x 3 x 3
束の右: 求める 6 x 3
束の表: 求める 6 x 3 x 2
縦長: 求める 8 x 3
縦長の右: 求める 8
縦長の表: 求める 8 x 2
波: 求める 2 x 32
絵: 求める 2 x 8 x 9
窓: 求める 3 x 3
束の波: 求める 6 x 2 x 20
混ぜる: 求める 4 x 2 x 3
束の絵: 求める 6 x 2 x 9 x 8
混ぜる窓: 求める 4 x 2 x 3 x 3
立体: 求める 2 x 2 x 5 x 6 x 7
立体の窓: 求める 3 x 3 x 3
立体を混ぜる窓: 求める 4 x 2 x 3 x 3 x 3
場所: 求める 2 x 5 x 2
見込み: 求める 2 x 3 x 4
正しい番号: [[0, 1, 2], [3, 0, 1]]
カメラ: 求める 6 x 3 x 4
レンズ: 求める 6 x 4
"""

# 引数と同じ形の値を返す関数と, 1 つの数を返す関数
PLAIN = ("abs", "exp", "sin", "cos", "tan", "sinh", "cosh", "tanh",
         "sigmoid", "relu", "softplus", "softmax", "sign", "round", "floor",
         "ceil", "real", "conj", "angle", "sort", "fft", "ifft", "fft2",
         "ifft2", "roll", "stop", "noise", "sqrt", "log")
PAIRS = ("atan2", "complex", "polar")
WHOLE = ("mean", "sum", "prod", "max", "min", "var", "std", "norm",
         "logsumexp", "count")
LOSSES = ("mse", "mae", "huber", "bce", "kl", "gauss_kl", "nce", "chamfer")

# NAMES の値を使う式. 微分 (d) と場所を決めた値 (at) のほかの全ての関数を使う
FORMULAS = [
    *(f"{name}(a, 1)" if name == "roll" else f"{name}(a)" for name in PLAIN),
    *(f"{name}(a, b)" for name in (*PAIRS, *LOSSES)),
    *(f"{name}(a)" for name in WHOLE),
    *(f"{name}(a, dim=0)" for name in WHOLE),
    "imag(1j * a)", "max(a, b)", "min(a, 0)", "clip(a, 0, 1)",
    "where(a > 0, a, b)",
    "ce(縦長[0:7], 番号)", "diff(波)", "transpose(a)", "trace(束)",
    "det(正方)", "logdet(eye(3))", "inv(束)", "dist(a)", "dist(a, 縦長)",
    # 前に件の軸があれば, 件ごとの点の集まり
    "dist(束)", "dist(束, transpose(束の表))", "dist(束, a)",
    "dist(a, 束)", "chamfer(束, 束)", "chamfer(束, a)",
    "cosine(a, b)", "normal(5, 2)", "uniform(5, 2)",
    # まとめた軸を残す
    "sum(a, dim=1, keepdim=True)", "mean(a, dim=0, keepdim=True)",
    "max(a, dim=-1, keepdim=True)", "norm(a, keepdim=True)",
    "sum(a, dim=1, keepdim=False)", "argmax(a, dim=1, keepdim=True)",
    "argmin(a, dim=0)", "argmax(v)", "a / sum(a, dim=1, keepdim=True)",
    # 番号ごとにまとめる
    "sum_at(辺, 番号, 数)", "sum_at(辺[:, 0], 番号, v)", "sum_at(1, 番号, 数)",
    # 軸を決めてずらすか, 隣との差を取る
    "roll(絵, 1, dim=1)", "roll(a, 数, dim=0)", "roll(絵, 1, dim=-1)",
    "diff(絵, dim=1)", "diff(a, dim=0)", "diff(束の絵, dim=-2)",
    "max_at(横, 番号, 数, dim=1)", "min_at(横, 番号, 5, dim=-1)",
    "sum_at(正方[0:2], 組, 数)", "a[番号]", "put(a, 1, v)",
    # 形
    "reshape(a, 2, 6)", "reshape(a, 2, -1)", "reshape(a, -1)",
    "cat(a, b)", "cat(a, b, dim=1)", "cat(a, 縦長, dim=0)",
    "stack(a, b)", "stack(a, b, dim=1)", "stack(a, b, dim=-1)",
    "stack(v[0], 2, 3)", "zeros(2, 3)", "ones(数, 3)", "arange(数 + 2)",
    "arange(6) / 5",
    "linspace(0, 1, 9)", "one_hot(番号, 数)", "argsort(a, dim=0)",
    "log_softmax(a, dim=1)", "cdf(a)", "int(a)",
    # 行列
    "einsum('ij,kj->ik', a, b)", "einsum('ij->j', a)",
    "einsum('bij,bj->bi', 束, 束の右)", "einsum('ij,ij->', a, b)",
    "solve(正方, v)", "solve(正方, eye(3))", "solve(正方, 縦長の表[0:3])",
    "solve(束, 束の右)", "solve(束, 束の表)", "solve(束, v)",
    "lstsq(縦長, 縦長の右)", "lstsq(縦長, 縦長の表)",
    "lstsq(縦長, 縦長の右, 0.1)", "lstsq(束, 束の右, 0.1)",
    "expm(正方)", "cross(a, b)", "cross(a, v)", "svd(a)[0]", "svd(a)[1]",
    "svd(a)[2]", "svd(縦長)[0][:, 0]", "eigh(正方 + transpose(正方))[0]",
    "eigh(正方 + transpose(正方))[1]",
    # 波と画像
    "stft(波, 8, 4)", "abs(stft(波, 9, 3))", "stft(波, 5, 2)", "conv(波, v)",
    # 表から戻した波の長さは, 時刻の数か, 4 つ目に書いた数か波で決まる
    "istft(stft(波, 8, 4), 8, 4)", "istft(stft(波, 9, 3), 9, 3, 波)",
    "istft(polar(縦長[0:5], 縦長[3:8]), 8, 4, 数 + 7)",
    # 戻した波は実数なので, もう一度表にしたときの周波数の数も決まる
    "stft(istft(polar(縦長[0:5], 縦長[3:8]), 8, 4), 8, 4)",
    # 周波数の数が区間の長さと同じなら, 複素数の波の表
    "istft(polar(縦長, 縦長), 8, 4)",
    "conv(波, v, stride=2, pad=1)", "conv(絵, 窓, pad=1)",
    "conv(束の波, 混ぜる, stride=3)", "conv(束の絵, 混ぜる窓, pad=2)",
    # 3 つの軸の重みは, 値の軸が 4 つ以上なら立体のフィルタ
    "conv(立体, 立体の窓)", "conv(立体[0], 立体の窓, pad=1)",
    "conv(stack(立体[0, 0]), 立体の窓, stride=2)",
    "conv(立体, 立体を混ぜる窓, stride=2, pad=1)",
    "resample(絵, 場所)", "resample(波, 場所[:, :, 0:1])",
    "resample(正方, a[:, 0:2])", "blur(絵, 2)", "blur(束の絵, [1, 数, 0])",
    "blur(波, 0.5, dim=-1)", "between(a, 5)", "between(絵[0, :, 0], 1)",
    "between(束, 4)",
    # カメラと光線. 使う画素の番号は, 書いた数だけ並ぶ
    "rays(束の絵, カメラ, レンズ)[0]", "rays(束の絵, カメラ, レンズ)[2]",
    "rays(絵, カメラ[0], レンズ[0])[1]", "rays(絵, カメラ, レンズ)[2]",
    "rays(束の絵, カメラ, レンズ, [0, 9])[1]",
    "rays(束の絵, カメラ, レンズ, randint(72, 6, 5))[2]",
    # 確率と乱数
    "logp(見込み, 正しい番号)", "kl(a, b, a[:, 0] > 0)", "pick(a)",
    "uniform_noise(a)", "cumsum(a, dim=0)", "cumprod(a)", "cumprod(a, dim=0)"
]


def values_of(names: str) -> dict[str, Any]:
    """
    「式で使うもの」に書いた形の値を, 乱数で作る関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え

    Returns
    ----------
    values: dict[str, Any]
        名前から, 書いた数か, 形のとおりの乱数
    """
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    reading = read_compose(names, "")
    values = {
        **{name: torch.tensor(item) if isinstance(item, list) else item
           for name, item in reading.constants.items()},
        **{name: torch.randn(item["shape"], generator=generator)
           for name, item in reading.unknowns.items()}
    }

    return values


def test_every_function_has_a_shape() -> None:
    """
    形の決まりを足し忘れた関数が無い (乱数の件数だけは, 設定で決まる)
    """
    shapes = Shapes(read_compose(NAMES, ""), {})
    used = {name for formula in FORMULAS
            for name in re.findall(r"(\w+)\(", formula)}
    assert set(FUNCTIONS) - used == {"d", "at"}
    for formula in FORMULAS:
        sizes = shapes.tree(parse_formula(formula))
        assert sizes is not None and None not in sizes, formula
    assert shapes.tree(parse_formula("randint(3, 5, 2)")) == [ROWS, 2]

    # 画素の番号の乱数は, 名前を付けても, 書いた数だけ並ぶ
    named = Shapes(read_compose(
        f"{NAMES}光線 = rays(束の絵, カメラ, レンズ, 画素)\n"
        "画素 = randint(9 * 8, 5)", ""
    ), {})
    assert named.tree(parse_formula("光線[0]")) == [6, 5, 3]
    assert named.tree(parse_formula("光線[2]")) == [6, 5, 2]


@pytest.mark.parametrize("formula", FORMULAS)
def test_sizes_match_values(formula: str) -> None:
    """
    書き出す前に計算した形は, ML-ModelControl で計算した値の形と同じ
    """
    torch = pytest.importorskip("torch")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    found = pytest.importorskip("ml_modelcontrol.formula.compute")
    tree = parse_formula(formula)
    value = found.compute(tree, scope.Scope(
        values_of(NAMES), generator=torch.Generator().manual_seed(0)
    ))
    assert Shapes(read_compose(NAMES, ""), {}).tree(tree) == [*value.shape]


@pytest.mark.parametrize(("wave", "size"), [
    ("s + 0.5 * roll(s, 1, dim=1)", 64),
    ("diff(s, dim=1)", 63),
    ("transpose(roll(transpose(s), 1, dim=0))", 64)
])
def test_model_takes_shifted_values(wave: str, size: int) -> None:
    """
    軸を決めてずらした値も, 大きさを書かずにモデルに渡せる
    """
    reading = read_compose(
        f"s = normal(256, 64)\n波 = {wave}\nG: モデル 波 -> 64",
        "ずれ: mse(G(波), s)"
    )
    assert reading.faults == []
    assert Shapes(reading, {}).named("波") == [256, size]


@pytest.mark.parametrize(("names", "sizes"), [
    # 1 つの数で始めて, 係数の大きさになる. 途中の量を挟んでも同じ
    ("k: 求める\nx: 9 回, 始め 1, 次 x + v\nv: 9 回, 始め 0, 次 v - k * x",
     {"x": [], "v": []}),
    ("k: 求める 1\nx: 9 回, 始め 1, 次 x + v\nv: 9 回, 始め 0, 次 v - k * x",
     {"x": [1], "v": [1]}),
    ("k: 求める 3\nx: 9 回, 始め 1, 次 x + v\nv: 9 回, 始め 0, 次 v - 力\n"
     "力 = k * x", {"x": [3], "v": [3], "力": [3]}),
    # 大きさが 3 つ先の状態まで伝わる
    ("k: 求める 2\na: 9 回, 始め 1, 次 a + b\nb: 9 回, 始め 0, 次 b + c\n"
     "c: 9 回, 始め 0, 次 c + e\ne: 9 回, 始め 0, 次 e - k * a",
     dict.fromkeys("abce", [2])),
    ("k: 求める 3\nx: 9 回, 始め 1, 次 x + v\n"
     "v: 9 回, 始め 0, 次 v - sum(k * x)", {"x": [], "v": []}),
    # 進めるたびに長くなる状態だけは, 大きさが決まらない
    ("k: 求める 3\nx: 9 回, 始め zeros(1), 次 cat(x, k)\n"
     "y: 9 回, 始め 0, 次 y + k", {"x": None, "y": [3]}),
])
def test_states_reach_their_sizes(names: str, sizes: dict) -> None:
    """
    一緒に進む状態の 1 回分の大きさは, 何回か進めた後に決まる大きさになる
    """
    shapes = Shapes(read_compose(names, ""), {})
    assert {name: shapes.named(name) for name in sizes} == sizes


# 1 件が縦 6, 横 5 の場を, 9 回進める繰り返し
FIELD = ("始めの場 = normal(64, 6, 5)\n場: 9 回, 始め 始めの場, 次 場 + 0.2 * 差\n"
         "差 = roll(場, 1, dim=1) - 場\n")


@pytest.mark.parametrize(("names", "sizes"), [
    # 終わりの場と, 選んだ回の場と, 始めと 9 回を並べ替えたもの
    ("後 = 場[-1]", {"後": [64, 6, 5]}),
    ("間 = 場[2:5]\n後 = 間[0, :, 1:]", {"間": [3, 64, 6, 5],
                                      "後": [64, 5, 5]}),
    ("後 = transpose(場)", {"後": [10, 64, 5, 6]}),
    # 次の値の式で使う途中の量は, 1 回分のまま
    ("後 = 場[-1]", {"差": [64, 6, 5], "場": [64, 6, 5]}),
    # 別の繰り返しの始めの値に使う
    ("後 = 場[-1]\n続き: 4 回, 始め 後, 次 0.5 * 続き\n終わり = 続き[-1]",
     {"後": [64, 6, 5], "続き": [64, 6, 5], "終わり": [64, 6, 5]})
])
def test_rows_outside_a_loop_see_every_step(names: str, sizes: dict) -> None:
    """
    繰り返しの外でだけ使う途中の量は, 全ての回を並べた値から大きさを決める
    """
    shapes = Shapes(read_compose(FIELD + names, ""), {})
    assert {name: shapes.named(name) for name in sizes} == sizes


@pytest.mark.parametrize(("names", "shape"), [
    (f"{FIELD}後 = 場[-1]\nG: モデル 後 -> 始めの場 と同じ", [6, 5]),
    # 件と列だけの場でも決まる
    ("始めの場 = normal(64, 32)\n場: 9 回, 始め 始めの場, 次 0.9 * 場\n後 = 場[-1]"
     "\nG: モデル 後 -> 始めの場 と同じ", [32]),
    # 繰り返しの中で呼ぶモデルが受け取る途中の量は, 1 回分
    ("始めの場 = normal(64, 32)\n場: 9 回, 始め 始めの場, 次 場 + G(前半)\n"
     "前半 = 場[:, :8]\n後 = 場[-1]\nG: モデル 前半 -> 始めの場 と同じ", [8])
])
def test_last_step_is_given_to_a_model(names: str, shape: list) -> None:
    """
    繰り返しの終わりの値をモデルに渡しても, 大きさを書かずに決まる
    """
    reading = read_compose(names, "合わせる: mean(後^2)" if "前半" in names else
                           "合わせる: mse(G(後), 始めの場)")
    assert reading.faults == []
    assert reading.networks["G"]["inputs"]["in1"]["shape"] == shape


# 取り出す場所の軸が足りない式. 1 件ごとの場所と, 共通の値から取り出す場所
PLACES = """
絵: 求める 6 x 3 x 8 x 9
流れ: 求める 6 x 8 x 9 x 2
動き: 求める 6 x 2 x 8 x 9
地図: 求める 4 x 8 x 9
点: 求める 7 x 2
"""


@pytest.mark.parametrize(("formula", "words", "fixed", "shape"), [
    ("resample(絵, 流れ)", "絵 (6 x 3 x 8 x 9) の最後の 2 つの軸から",
     "resample(絵, reshape(流れ, 1, 1, 6, 8, 9, 2))", [6, 3, 6, 8, 9]),
    ("resample(地図, 点)", "その前の軸 (4) を付けて",
     "resample(地図, reshape(点, 1, 7, 2))", [4, 7]),
    ("resample(地図[0], 動き)", "2 つ目の軸に縦と横の番号が並ぶなら",
     "resample(地図[0], einsum('abcd->acdb', 動き))", [6, 8, 9]),
    ("resample(地図[0], 地図)", "並べてください (縦と横なら 2 つ)。", None, None)
])
def test_places_need_every_axis(
    formula: str, words: str, fixed: Optional[str], shape: Optional[list]
) -> None:
    """
    取り出す場所の軸が足りない式は, 学習の前に直し方を伝える. 伝えた書き方は, 計
    算できて, 大きさも合う
    """
    names = "\n".join(line for line in PLACES.split("\n")
                      if line and line.split(":")[0] in formula)
    [fault] = read_compose(names, f"小さく: sum({formula}^2)").faults
    assert words in fault.message
    compute = pytest.importorskip("ml_modelcontrol.formula.compute")
    scope = pytest.importorskip("ml_modelcontrol.formula.scope")
    values = values_of(names)
    with pytest.raises(ValueError):
        compute.compute(parse_formula(formula), scope.Scope(values))
    if fixed is None:
        return
    assert fixed.split(", ", 1)[1][:-1] in fault.message
    assert not read_compose(names, f"小さく: sum({fixed}^2)").faults
    result = compute.compute(parse_formula(fixed), scope.Scope(values))
    assert [*result.shape] == shape


def test_places_of_each_item() -> None:
    """
    画像ごとに求めた場所には, 件の軸を残したまま, 色の軸を足す書き方を伝える
    """
    data = {"image": [3, 32, 32], "next": [3, 32, 32]}
    names = "F: モデル image, next -> 32 x 32 x 2\n場所 = F(image, next)"
    reading = read_compose(
        names, "差: mse(resample(next, 場所), image)", data=data
    )
    [fault] = reading.faults
    assert "その前の軸 (件数 x 3) を付けて" in fault.message
    fixed = "reshape(場所, -1, 1, 32, 32, 2)"
    assert fixed in fault.message
    reading = read_compose(
        names, f"差: mse(resample(next, {fixed}), image)", data=data
    )
    assert not reading.faults and not reading.unfit
