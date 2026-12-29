"""
役割「式で組み立てる」の 3 つの欄の読み取りと, 直す所の文と, モデルの受け取
る大きさの推定を確認するテスト
"""

from typing import Optional

import pytest

from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import TAKEN_NAMES
from ml_quest.compose_names import column_names
from ml_quest.formula_syntax import CONSTANTS, FUNCTIONS

# 熱の方程式 (座標, 決まっている値, モデル, 途中の量, 守る条件)
HEAT = ("""
x, t: 0..1
D: 0.1
u: モデル x, t -> 1
正解 = exp(-D * π² * t) * sin(π * x)
""", """
方程式: d(u, t) = D * d(u, x, x)
始め: 10 * (u(x, 0) = sin(pi * x))
""", "相対誤差 (小さいほど良い): norm(u - 正解) / norm(正解)")

# 台車の制御 (繰り返し, 求める値, 既知の値)
CART = ("""
dt: 0.02  # 1 回に進む秒数
f: 求める 50, -20..20
pos: 50 回, 始め 0, 次 pos + dt * vel
vel: 50 回, 始め 0, 次 vel + dt * f[step]
""", """
力: dt * sum(f^2)
着く: 10 * (pos[-1] = 1)
""", "力の 2 乗 (最良 12): dt * sum(f^2)")


def test_heat_config() -> None:
    """
    書いた行が, ML-Found の compose の config になる
    """
    reading = read_compose(*HEAT)
    assert reading.faults == []
    config = compose_config(reading)
    assert config == {
        "places": {"x": [0, 1], "t": [0, 1]},
        "constants": {"D": 0.1},
        "models": {"u": {"inputs": ["x", "t"]}},
        "values": {"正解": "exp(-D * pi**2 * t) * sin(pi * x)"},
        "terms": {
            "方程式": {"formula": "d(u, t) == D * d(u, x, x)"},
            "始め": {"formula": "u(x, 0) == sin(pi * x)", "weight": 10},
        },
        "measures": {"相対誤差": {
            "formula": "norm(u - 正解) / norm(正解)", "better": "lower"
        }},
    }

    # 範囲を書いた座標は, 範囲をモデルの定義に渡す (境界の値 0 も渡す式)
    assert reading.networks["u"]["inputs"]["t"] == {
        "source": "t", "shape": [1], "kind": "coordinate", "low": 0,
        "high": 1
    }


def test_cart_config() -> None:
    """
    繰り返しと, メモと, 既知の値を読む
    """
    reading = read_compose(*CART)
    assert reading.faults == []
    config = compose_config(reading)
    loop, = config["loops"].values()
    assert loop["steps"] == 50
    assert loop["state"]["vel"] == {"start": "0", "next": "vel + dt * f[step]"}
    assert config["unknowns"] == {
        "f": {"shape": [50], "low": -20, "high": 20}
    }
    assert config["measures"]["力の 2 乗"]["known"] == 12


@pytest.mark.parametrize(("body", "shape"), [
    ("", []), ("0..5", []), ("始め 1", []), ("複素数", []), ("1", [1]),
    ("1 個, 0..5", [1]), ("8 x 2, -3..3", [8, 2]),
])
def test_unknown_without_count_is_one_number(body: str, shape: list) -> None:
    """
    個数を書かない求める値は 1 つの数で, 1 個と書いた値は 1 個の並び
    """
    reading = read_compose(f"k: 求める {body}", "a: sum(abs(k))")
    assert reading.faults == []
    assert compose_config(reading)["unknowns"]["k"]["shape"] == shape


@pytest.mark.parametrize(("row", "words"), [
    ("p: 求める, 始め zeros(3)", "「p: 求める 3, 始め zeros(3)」のように"),
    ("p: 求める -1..1, 始め zeros(3, 2)", "「p: 求める 3 x 2, -1..1, 始め"),
    ("p: 求める 2, 始め zeros(3)", "求める値の大きさと合いません。"),
    ("p: 求める 3, 始め zeros(3) + zeros(2)", "大きさが違うので計算できませ"),
    ("p: 求める 2 x 3, 始め zeros(2, 1)", ""),
    ("p: 求める 2 x 3, 始め zeros(3)", ""),
])
def test_size_of_start_is_checked(row: str, words: str) -> None:
    """
    始めの値の大きさが求める値に合わない行は, 学習を始める前に伝える
    """
    told = [fault.sentence
            for fault in read_compose(row, "a: sum(p^2)").faults]
    assert len(told) == bool(words) and words in "".join(told)


@pytest.mark.parametrize(("names", "terms", "field", "line", "words"), [
    ("x: 1..0\nu: モデル x -> 1", "a: u = 0", "names", 1, "「0..1」と書いて"),
    ("x: 0..1\nx: 0..2\nu: モデル x -> 1", "a: u = 0", "names", 2,
     "1 行目でも書いています"),
    ("x: 0..1\nlambda: モデル x -> 1", "a: x = 0", "names", 2,
     "名前に使えません"),
    ("x: 0..1\nu: モデル x", "a: u = 0", "names", 2, "「u: モデル x -> 1」"),
    ("x: 0..1\nu: モデル x, y -> 1", "a: u = 0", "names", 2,
     "y という名前がありません"),
    ("u(x, t): モデル x, t -> 1", "a: u = 0", "names", 1,
     "名前に括弧は使えません"),
    ("p: 求める 3", "a: smu(p)", "terms", 1, "近い名前の関数: sum。"),
    ("p: 求める 3", "a: 2 sum(p)", "terms", 1, "「a: 2*sum(p)」のように"),
    ("p: 求める 3", "a: |p|", "terms", 1, "「a: abs(p)」のように"),
    ("p: 求める 3", "a (q だけ): sum(p)", "terms", 1, "動かすもの q は"),
    ("p: 求める 3", "a: 0 <= p <= 1", "terms", 1, "の 2 行のように"),
    ("p: 求める 3\nq: 求める 2", "a: sum(p)", "names", 2,
     "q を使う式が"),
    ("f: 求める 50\npos: 50 回, 始め 0", "a: sum(f)", "names", 2,
     "「pos: 50 回, 始め 0, 次 pos + 1」"),
    ("G: モデル 2 -> 2", "a: mean(G(normal(64, 3)))", "names", 1,
     "「G: モデル 3 -> 2」のように"),
    ("a = b\nb = a\np: 求める 2", "c: sum(p) + sum(a)", "names", 1,
     "a 自身に戻ります"),
    ("D: 0.1", "a: D * 2", "names", 0, "学ぶものがありません"),
])
def test_faults_tell_how_to_fix(
    names: str, terms: str, field: str, line: int, words: str
) -> None:
    """
    合わない行は, 書き出す前に, 何行目のどこを直すかと直した例を伝える
    """
    faults = read_compose(names, terms).faults
    assert [(fault.field, fault.line) for fault in faults] == [(field, line)]
    assert words in faults[0].sentence
    assert faults[0].sentence.endswith("。")
    if line:
        assert faults[0].sentence.startswith(f"{line} 行目「")


@pytest.mark.parametrize(("names", "terms", "shapes"), [
    # 途中の量と, 雑音を並べて渡すモデル
    ("G: モデル -> 2\nC: モデル -> 1\nz = normal(64, 8)",
     "a (C だけ): mean(C(G(z)))\nb (G だけ): -mean(C(G(z)))",
     {"G": [[8]], "C": [[2]]}),
    # 座標を求める行列で広げてから渡すモデル
    ("x: 0..1\nw: 求める 1 x 6\nf: モデル -> 1", "a: mean(f(sin(x @ w)))",
     {"f": [[6]]}),
    # 画像をそのまま渡すモデルと, 出した値を渡すモデル
    ("E: モデル -> 16\nD: モデル -> 3 x 8 x 8\nv = uniform(32, 3, 8, 8)",
     "a: mse(D(E(v)), v)", {"E": [[3, 8, 8]], "D": [[16]]}),
])
def test_received_sizes_come_from_formulas(
    names: str, terms: str, shapes: dict
) -> None:
    """
    モデルが受け取る大きさは, 書かなくても式から決まる
    """
    reading = read_compose(names, terms)
    assert [fault.sentence for fault in reading.faults] == []
    found = {name: [port["shape"] for port in network["inputs"].values()]
             for name, network in reading.networks.items()}
    assert found == shapes


@pytest.mark.parametrize("shape", [[1], None])
def test_data_names_are_known(shape: Optional[list]) -> None:
    """
    入れたデータの名前は, 書かなくても式で使える. 形がデータを読むまで決まら
    なくても, 直す所にしない
    """
    reading = read_compose("f: モデル image -> 8", "a: mean(f(image)^2)",
                           None, {"image": shape})
    assert reading.faults == []
    assert reading.networks["f"]["inputs"]["image"]["data"] == "image"


def test_column_names() -> None:
    """
    表の列の名前は, 式で使える名前に直す
    """
    found = column_names(["温度 (℃)", "2 月", "sin", "for", "x", "x "])
    assert found == {"温度_C": "温度 (℃)", "x_2_月": "2 月", "sin_": "sin",
                     "for_": "for", "x": "x", "x_": "x "}


def test_functions_of_ml_modelcontrol() -> None:
    """
    式で使える関数と決まった数は, 全て ML-ModelControl で計算できる (先に増え
    た関数は, 写しを合わせるまで画面で使えないだけなので落とさない)
    """
    found = pytest.importorskip("ml_modelcontrol.formula.syntax")
    assert set(CONSTANTS) <= set(found.CONSTANTS)
    for name, entry in FUNCTIONS.items():
        wider = found.FUNCTIONS[name]
        least, most = entry["args"]
        assert wider["args"][0] <= least, name
        assert wider["args"][1] is None or (
            most is not None and most <= wider["args"][1]
        ), name
        assert set(entry["options"] or ()) <= set(wider["options"] or ()), name


@pytest.mark.parametrize(("body", "right", "expected"), [
    ("40, 2", "40 x 2", {"shape": [40, 2]}),
    ("40, 2, 0..1", "40 x 2, 0..1", {"shape": [40, 2], "low": 0, "high": 1}),
    ("40, 2, 始め 0.5", "40 x 2, 始め 0.5", {"shape": [40, 2], "start": 0.5}),
    ("40, 2, 0..1, 始め 0.1 * normal(40, 2) + 0.5",
     "40 x 2, 0..1, 始め 0.1 * normal(40, 2) + 0.5",
     {"shape": [40, 2], "low": 0, "high": 1,
      "start": "0.1 * normal(40, 2) + 0.5"}),
    ("3, 8, 8, 0 以上", "3 x 8 x 8, 0 以上", {"shape": [3, 8, 8], "low": 0}),
    # 同じ大きさを並べたもの, 「x」と「,」を混ぜたもの, 範囲や種類を間に書いたもの
    ("2, 2", "2 x 2", {"shape": [2, 2]}),
    ("3 x 8, 8", "3 x 8 x 8", {"shape": [3, 8, 8]}),
    ("40, 0..1, 2", "40 x 2, 0..1", {"shape": [40, 2], "low": 0, "high": 1}),
    ("整数, 40, 2, 0..5", "整数, 40 x 2, 0..5",
     {"shape": [40, 2], "low": 0, "high": 5, "integer": True}),
    # 行に名前を付けたもの
    ("[東, 西], 2", "[東, 西] x 2", {"shape": [2, 2], "rows": ["東", "西"]})
])
def test_sizes_are_joined(body: str, right: str, expected: dict) -> None:
    """
    求める値の大きさを「,」で並べると, 「x」でつなぐことを伝え, ほかの項目を変
    えずに直した行を出す. 直した行は, そのまま写せば読める
    """
    fault, = read_compose(f"p: 求める {body}", "合計: sum(p^2)").faults
    assert "大きさは、「,」ではなく「x」でつないで書きます。" in fault.message
    assert fault.example == f"p: 求める {right}"
    reading = read_compose(fault.example, "合計: sum(p^2)")
    assert reading.faults == []
    found = reading.unknowns["p"]
    assert {key: found.get(key) for key in expected} == expected


def test_taken_names_of_torch() -> None:
    """
    モデルに付けられない名前は, PyTorch の入れ物が使っている名前の全て. ほかの
    ライブラリが後から足した名前 (transformers の smart_apply など) は数えない
    (足されるかが, 先に動いたテストで変わるため)
    """
    nn = pytest.importorskip("torch.nn")
    for box in (nn.ModuleDict(), nn.ParameterDict()):
        names = {
            name for name in dir(box) if not name.startswith("_")
            and str(getattr(getattr(box, name), "__module__", None)
                    or "torch").startswith("torch")
        }
        assert names and names - TAKEN_NAMES == set(), box
