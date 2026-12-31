# 書き出すモデルの学習率を確かめる. 数の並びを受け取って出すモデルが, 正解に近づく
# だけの課題と, 方程式と守る条件だけから解を求める課題では大きくし, ほかの課題と, 使
# う人が決めた値は変えない
import importlib.util
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest
import yaml

from composed import composed
from ml_quest import answer, make_project
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_rates import (
    MANY, MANY_GUIDE, MODEL_RATE, NUMBERS_GUIDE, SOLVED_GUIDE, is_flat,
    numbers_guide
)
from ml_quest.questions import PART

# 欄の, 問いの識別子
KEYS = [f"{PART}.compose.{name}" for name in FIELDS]

# 課題の名前の行の始め
RANGE = "x: 0..1\nu: モデル x -> 1"


def exported(
    place: Path, names: str, terms: str, uses: Optional[str] = None,
    source: Optional[Path] = None
) -> tuple[dict, str, str]:
    """
    書いた行からプロジェクトを書き出す関数

    Parameters
    ----------
    place: Path
        書き出す場所
    names: str
        使うものの行
    terms: str
        小さくするものと, 守る条件の行
    uses: Optional[str] = None
        学習の後に使う値の行
    source: Optional[Path] = None
        入れるデータ

    Returns
    ----------
    written: tuple[dict, str, str]
        学習の設定, 学習のコード, README
    """
    problem = composed("heat", source, place / "copies")
    for key, text in zip(KEYS, (names, terms, None, uses)):
        problem = answer(problem, key, text)
    make_project(problem, place / "project")
    texts = [(place / "project" / name).read_text(encoding="utf-8") for name
             in ("configs/default/train.yaml", "train.py", "README.md")]

    return yaml.safe_load(texts[0]), texts[1], texts[2]


@pytest.mark.parametrize("names, terms", [
    (RANGE, "差: mse(u(x), sin(x))"), (RANGE, "差: mae(sin(x), u)"),
    # 同じ計算を, 自分で書いた式と, 途中の量に名前を付けた式
    (RANGE, "差: mean((u(x) - sin(x))^2)"),
    (RANGE, "差: mean(sum(abs(u(x) - sin(x)), dim=1))"),
    (f"{RANGE}\nずれ = u(x) - sin(x)\n重さ = 1 + x", "差: mean(重さ * ずれ^2)"),
    # 式を足したものと, 学ばない値で割ったもの
    (RANGE, "差: 10 * mse(u(x), sin(x)) / var(sin(x)) + mae(u(x), sin(x))"),
    (RANGE, "差: mse(u(x), sin(x))\n端: bce(u(x), x > 0.5)"),
    # つないだ 2 つのモデル, 複素数, 乱数から作る課題
    ("x = normal(256, 8)\nE: モデル 8 -> 2\nG: モデル 2 -> 8",
     "戻す: mse(G(E(x)), x)"),
    ("s = complex(normal(256, 4), normal(256, 4))\n"
     "G: モデル s -> 4, 複素数", "差: mean(abs(G(s) - s)^2)"),
    ("x = normal(256, 2)\ne = noise(x)\nt = uniform_noise(x[:, :1])\n"
     "V: モデル 3 -> 2", "速度: mse(V(cat((1 - t) * e + t * x, t, dim=1)), x - e)")
])
def test_models_of_numbers_learn_faster(
    names: str, terms: str, tmp_path: Path
) -> None:
    """
    数の並びを受け取って出すモデルが, 正解に近づくだけの課題では, 学習率を大きく
    する. 下げるときの目安と, 下げる関数も書く
    """
    config, script, readme = exported(tmp_path, names, terms)
    assert config["optimizer"]["params"]["lr"] == NUMBERS_GUIDE.rate
    assert config["rate_guide"].pop("used_for") == "データを使わない課題"
    assert config["rate_guide"] == {
        "lr": NUMBERS_GUIDE.rate, "width": NUMBERS_GUIDE.width,
        "least": MODEL_RATE
    }
    assert "rate_note = fit_rate(cfg, diff, networks)" in script
    assert "`rate_guide` に合わせて下げ" in readme


@pytest.mark.parametrize("names, terms", [
    # 方程式を途中の量に分けた式, 値が何度も上下する座標, 2 つの場, 複素数の場
    (f"{RANGE}\n流れ = -d(u, x)", "式: d(流れ, x) = sin(x)\n左: u(0) = 0\n"
     "右: u(1) = 0"),
    ("t: 0..9, 9 回上下\nu: モデル t -> 1",
     "揺れ: d(u, t, t) = -36 * u\n始め: u(0) = 1"),
    ("x, y: 0..1\n場: モデル x, y -> u 1, p 1",
     "動き: u * d(u, x) = -d(p, x)\n連続: d(u, x) + d(p, y) = 0\n"
     "左: at(u, x=0) = 1"),
    ("x, t: 0..1\nψ: モデル x, t -> 複素数 1",
     "波: 1j * d(ψ, t) = -d(ψ, x, x)\n始め: ψ(x, 0) = sin(pi * x)")
])
def test_solutions_of_laws_learn_faster(
    names: str, terms: str, tmp_path: Path
) -> None:
    """
    方程式と守る条件だけから解を求める課題でも, 学習率を大きくする. sin で計算する
    モデルでも下げないことと, 使った値の理由も書く
    """
    config, script, readme = exported(tmp_path, names, terms)
    assert config["optimizer"]["params"]["lr"] == SOLVED_GUIDE.rate
    assert config["rate_guide"] == {
        "lr": SOLVED_GUIDE.rate, "width": SOLVED_GUIDE.width,
        "least": MODEL_RATE, "sin": True,
        "used_for": "方程式と守る条件だけから解を求める課題"
    }
    assert "rate_note = fit_rate(cfg, diff, networks)" in script
    assert "`rate_guide` に合わせて下げ" in readme
    written = (tmp_path / "project/configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    assert "# 方程式と守る条件だけから解を求める課題なので" in written


@pytest.mark.parametrize("names, terms", [
    # 小さくする式にした方程式, 求める値のある方程式, 不等号の条件のある方程式, 微分
    # の無い条件だけの課題, 繰り返しの中のモデル
    (RANGE, "差: mse(d(u, x), cos(x))"),
    (f"{RANGE}\n幅: 求める 1, 0..5", "式: d(u, x) = 幅\n左: u(0) = 0\n"
     "右: u(1) = 1"),
    (RANGE, "式: d(u, x, x) = 1\n上: u(x) >= 0\n左: u(0) = 1"),
    (RANGE, "式: u(x) = sin(x)"),
    ("x: 0..1\nf: モデル 1 -> 1\ns: 5 回, 始め x, 次 s + f(s)",
     "式: d(s[-1], x) = 1"),
    (RANGE, "差: mse(u(x), sin(x))\n式: d(u, x) = cos(x)"),
    (RANGE, "差: mse(u(x), sin(x))\n端: at(u, x=0) = 0"),
    (f"{RANGE}\n幅: 求める 1, 0..5", "差: mse(u(x), sin(幅 * x))"),
    # 競い合う 2 つのモデルと, 良し悪しで学ぶ課題
    ("本物 = normal(256, 2)\nG: モデル 4 -> 2\nD: モデル 2 -> 1\n"
     "偽 = G(normal(256, 4))",
     "見分ける (D だけ動かす): bce(D(本物), 1) + bce(D(偽), 0)\n"
     "だます (G だけ動かす): bce(D(偽), 1)"),
    (f"{RANGE}", "良さ: -mean(u(x) * sin(x))"),
    ("x = normal(256, 2)\nf: モデル 2 -> 2\n手 = pick(f(x))",
     "差: mean(ce(f(x), 手) * (x[:, 0] - 手)^2)"),
    # 学ぶ値どうしを比べる式と, 勾配を止めた値に近づける式
    ("x = normal(256, 2)\nf: モデル 2 -> 2\ng: モデル 2 -> 2",
     "差: mse(f(x), g(x))\n合わせる: mse(g(x), x)"),
    (RANGE, "差: mse(u(x), stop(sin(x)))"),
    # 前の値を使って進める繰り返しの中のモデル
    ("x = normal(256, 2)\nf: モデル 2 -> 2\ns: 5 回, 始め x, 次 s + f(s)",
     "差: mse(s[-1], -x)"),
    # sin で計算するモデル, 画像か点の集まりを出すモデル
    ("x: 0..1, 9 回上下\nu: モデル x -> 1", "差: mse(u(x), sin(50 * x))"),
    ("x = normal(64, 3)\nG: モデル 3 -> 画像 1 x 8 x 8",
     "差: mse(G(x), zeros(64, 1, 8, 8))"),
    ("x = normal(64, 3)\nG: モデル 3 -> 32 x 3",
     "差: mse(G(x), zeros(64, 32, 3))"),
    # 始めの重みのままのモデルと, 平均を追うモデル
    ("x = normal(256, 2)\nr: モデル 2 -> 2, 固定\nf: モデル 2 -> 2",
     "差: mse(f(x), r(x))"),
    ("x = normal(256, 2)\nf: モデル 2 -> 2\ng: モデル 2 -> 2, f を 0.01 で追う",
     "差: mse(f(x), x + 0.1 * g(x))")
])
def test_other_models_keep_the_rate(
    names: str, terms: str, tmp_path: Path
) -> None:
    """
    大きい学習率で悪くなる課題があったか, 比べていない形の課題では, 学習率を変えず,
    下げる関数も書かない
    """
    config, script, readme = exported(tmp_path, names, terms)
    assert config["optimizer"]["params"]["lr"] == MODEL_RATE
    assert "rate_guide" not in config
    assert "fit_rate" not in script and "rate_guide" not in readme


@pytest.mark.parametrize("shape, flat", [
    ([5], True), ([1, 8, 8], False), (None, False)
])
def test_models_without_a_known_shape_keep_the_rate(
    shape: Optional[list], flat: bool
) -> None:
    """
    データの形の記録が無い, 前に作った問題では, 数の並びかが分からないので, 学習率を
    変えない
    """
    row = {"inputs": {"wave": {"data": "wave"}},
           "outputs": {"value": {"shape": [1]}}}
    assert is_flat(row, {"wave": shape}) == flat


def test_many_rows_learn_faster(tmp_path: Path) -> None:
    """
    学習用の件数が多ければ, もっと大きくする. 件数は, 分けた後の学習用で数える
    """
    assert numbers_guide(None) == numbers_guide(MANY - 1) == NUMBERS_GUIDE
    assert numbers_guide(MANY) == MANY_GUIDE
    pytest.importorskip("ml_eda")
    for rows, guide in ((14_000, NUMBERS_GUIDE), (15_000, MANY_GUIDE)):
        place = tmp_path / str(rows)
        place.mkdir()
        values = [row / rows for row in range(rows)]
        pd.DataFrame({"a": values, "b": values}).to_csv(
            place / "rows.csv", index=False
        )
        config, _, _ = exported(place, "u: モデル a -> 1", "差: mse(u(a), b)",
                                "予測: u(a)", place / "rows.csv")
        assert config["optimizer"]["params"]["lr"] == guide.rate
        assert config["rate_guide"]["width"] == guide.width
        text = (place / "project/configs/default/train.yaml").read_text(
            encoding="utf-8"
        )
        assert (f"(学習用が {MANY:,} 件以上)" in text) == (guide == MANY_GUIDE)
        assert config["rate_guide"]["used_for"] == (
            "学習用が 10,000 件" + ("以上の課題" if guide == MANY_GUIDE
                                    else "より少ない課題")
        )


@pytest.fixture(scope="module")
def script(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """
    書き出した学習のコードを読み込む関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        書き出す場所を作るもの

    Returns
    ----------
    script: Any
        読み込んだモジュール
    """
    for module in ("torch", "omegaconf", "ml_found.compose",
                   "ml_modelcontrol"):
        pytest.importorskip(module)
    place = tmp_path_factory.mktemp("rates")
    exported(place, RANGE, "差: mse(u(x), sin(x))")
    found = importlib.util.spec_from_file_location(
        "written_rates", place / "project/train.py"
    )
    script = importlib.util.module_from_spec(found)
    found.loader.exec_module(script)

    return script


def lowered(
    script: Any, networks: dict, diff: Optional[dict] = None,
    guide: Optional[dict] = None, rate: float = 0.003, name: str = "Adam"
) -> tuple[float, str, dict]:
    """
    組み立てたモデルに合わせて下げた学習率を返す関数

    Parameters
    ----------
    script: Any
        学習のコード
    networks: dict
        名前からモデル
    diff: Optional[dict] = None
        学習を始めるときに変えた値
    guide: Optional[dict] = None
        rate_guide の, 初めの値から変える所
    rate: float = 0.003
        config の学習率
    name: str = "Adam"
        最適化の方法

    Returns
    ----------
    result: tuple[float, str, dict]
        学習に使う学習率, 記録に残す文, 変えた値の記録
    """
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({
        "optimizer": {"name": name, "params": {"lr": rate}},
        "rate_guide": {"lr": 0.003, "width": 200, "least": 0.001,
                       "used_for": "データを使わない課題", **(guide or {})}
    })
    changed = {**(diff or {})}
    note = script.fit_rate(cfg, changed, networks)

    return cfg.optimizer.params.lr, note, changed


def layers(width: int, *more: Any) -> Any:
    """
    全結合の層を重ねたモデルを作る関数

    Parameters
    ----------
    width: int
        幅
    *more: Any
        間に足す層

    Returns
    ----------
    network: Any
        100 個の数から 300 個の数を出すモデル
    """
    from torch import nn

    network = nn.Sequential(nn.Linear(100, width), nn.GELU(), *more,
                            nn.Linear(width, width), nn.GELU(),
                            nn.Linear(width, 300))

    return network


@pytest.mark.parametrize("widths, rate", [
    # 受け取る数や出す数が多いだけでは下げない. 2 つあれば, 広い方に合わせる
    ((64,), 0.003), ((200,), 0.003), ((256,), 0.0023), ((512,), 0.0012),
    ((2048,), 0.001), ((64, 512), 0.0012)
])
def test_wide_models_learn_slower(
    widths: tuple, rate: float, script: Any
) -> None:
    """
    広いモデルでは学習率を下げ, 使った値を記録に残す
    """
    given = {f"m{width}": layers(width) for width in widths}
    used, note, diff = lowered(script, given)
    assert used == rate
    if rate == 0.003:
        assert diff == {} and note == (
            "学習率は 0.003 です。データを使わない課題で、数の並びだけを扱うモデルを"
            "学ぶときの目安です。"
        )
    else:
        assert diff == {"optimizer.params.lr": {"default": 0.003,
                                                "experiment": rate}}
        assert note == (
            f"学習率は {rate:g} です。モデル m{max(widths)} の一番広い層の幅が "
            f"{max(widths)} と広いので、0.003 から下げました。"
        )


def test_other_layers_learn_slower(script: Any) -> None:
    """
    数の並びのモデルに, 後から別の種類の層か sin を足したら, 学習率をほかの課題と
    同じにする
    """
    from torch import nn
    from ml_modelcontrol.ops import Sine

    for more in (nn.LayerNorm(64), nn.Sequential(
        nn.Unflatten(-1, (1, 64)), nn.Conv1d(1, 1, 3, padding=1), nn.Flatten()
    ), Sine()):
        used, note, _ = lowered(script, {"u": layers(64, more)})
        assert used == 0.001
        assert "モデル u に全結合でない部品" in note


def test_waves_of_laws_keep_the_rate(script: Any) -> None:
    """
    方程式を解く課題では, sin で計算するモデルでも下げない. ほかの種類の層を足した
    モデルと, 初めの幅より広いモデルでは下げる
    """
    from torch import nn
    from ml_modelcontrol.ops import Sine

    guide = {"sin": True, "width": SOLVED_GUIDE.width,
             "used_for": "方程式と守る条件だけから解を求める課題"}
    used, note, diff = lowered(script, {"u": layers(64, Sine())}, guide=guide)
    assert used == 0.003 and diff == {} and note == (
        "学習率は 0.003 です。方程式と守る条件だけから解を求める課題で、数の並びだけ"
        "を扱うモデルを学ぶときの目安です。"
    )
    for more, rate in ((nn.LayerNorm(64), 0.001), (nn.Linear(64, 64), 0.003)):
        given = {"u": layers(64, Sine(), more)}
        assert lowered(script, given, guide=guide)[0] == rate
    for width, rate in ((128, 0.0015), (256, 0.001)):
        given = {"u": layers(width, Sine())}
        assert lowered(script, given, guide=guide)[0] == rate


def test_own_rate_is_kept(script: Any) -> None:
    """
    使う人が決めた学習率は, 広いモデルでも変えない
    """
    wide = {"u": layers(512)}
    rate = "optimizer.params.lr"

    # 設定のファイルに書いた値と, 学習を始めるときに変えた値
    for given in (
        {"rate": 0.002},
        {"diff": {rate: {"default": 0.001, "experiment": 0.003}}}
    ):
        used, note, diff = lowered(script, wide, **given)
        assert used == given.get("rate", 0.003)
        assert diff == given.get("diff", {})
        assert note == f"学習率は、自分で決めた {used:g} のままです。"

    # 目安を測ったのとは別の最適化の方法
    used, note, diff = lowered(script, wide, name="SGD")
    assert used == 0.003 and diff == {}
    assert note == ("学習率は 0.003 です。最適化の方法を SGD に変えてあるので、モデル"
                    "に合わせて下げません。")

    # 下げずに, 目安の値のまま学習する書き方
    used, note, _ = lowered(script, wide, guide={"least": 0.003})
    assert used == 0.003 and "目安です" in note
