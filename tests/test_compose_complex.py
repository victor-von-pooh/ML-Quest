"""
式で組み立てる役割で, 値が複素数かを書いた行からたどり, 複素数のモデルを書き出せ
ることを確認するテスト
"""

from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from composed import FORMULAS
from ml_quest import make_project
from ml_quest.compose import read_compose
from ml_quest.compose_complex import CHOICE
from ml_quest.compose_lines import Reading
from ml_quest.questions import BY_ID
from test_compose_role import KEYS, composed

# 複素数の波と, 複素数の正解か実数の正解がある数値の配列
WAVES = {"array": {"shape": [1, 32], "complex": True},
         "target": {"shape": [1, 32], "complex": True}}
ANGLES = {"array": {"shape": [1, 32], "complex": True},
          "target": {"shape": [2]}}


def read(
    names: str, terms: str, traits: Optional[dict[str, Any]] = None
) -> Reading:
    """
    2 つの欄の答えを, 入れたデータの記録と合わせて読む関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    traits: Optional[dict[str, Any]] = None
        データの名前から, 1 件の形と, 複素数か

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    traits = traits or {}
    shapes = {name: trait["shape"] for name, trait in traits.items()}
    reading = read_compose(names, terms, None, shapes, traits)

    return reading


def marks(reading: Reading, name: str) -> tuple[list[bool], list[bool]]:
    """
    モデルの受け取るものと出すものが, 複素数かを並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    name: str
        モデルの名前

    Returns
    ----------
    inputs: list[bool]
        受け取るものが複素数か
    outputs: list[bool]
        出すものが複素数か
    """
    assert reading.faults == []
    inputs, outputs = (
        [bool(port.get("complex")) for port in ports.values()]
        for ports in (reading.networks[name]["inputs"],
                      reading.networks[name]["outputs"])
    )

    return inputs, outputs


@pytest.mark.parametrize("line, traits, found", [
    ("G: モデル 複素数 array -> target と同じ", WAVES, ([True], [True])),
    ("G: モデル array -> target と同じ, 複素数", WAVES, ([True], [True])),
    ("G: モデル 複素数 波形 1 x 32 -> 複素数 波形 1 x 32", WAVES,
     ([True], [True])),
    ("G: モデル 複素数の波形 1 x 32 -> 1 x 32, 複素数, 幅 32", WAVES,
     ([True], [True])),
    ("G: モデル 複素数 array -> 2", ANGLES, ([True], [False])),
    ("G: モデル 複素数 array -> a 2, 複素数 b 3", ANGLES,
     ([True], [False, True])),
])
def test_marked_ports(line: str, traits: dict, found: tuple) -> None:
    """
    「複素数」は, 前に付けたものだけに効き, 行の終わりに書くと, 出すもの全て
    と, 複素数を渡している受け取るものに効く. 複素数と同じ形のものも複素数

    Parameters
    ----------
    line: str
        モデルの行
    traits: dict
        データの記録
    found: tuple
        受け取るものと出すものが複素数か

    Returns
    ----------
    None
    """
    formula = "a" if " a 2" in line else "G(array)"
    reading = read(line, f"誤差: mse({formula}, target)", traits)
    assert marks(reading, "G") == found


@pytest.mark.parametrize("formula", [
    "z = 2 * array", "z = array + 1", "z = exp(1j * abs(array))",
    "z = fft(real(array))", "z = conj(array)", "z = array[:, :, 0:8]",
    "c: 求める 1, 複素数\nz = c * real(array)",
    "w = conj(array)\nz = w - 1",
    "z: 8 回, 始め 0, 次 z + array",
    "z = real(array) + mean(stft(real(array), 16, 8))",
    "z = eigh(array @ conj(transpose(array)))[1]",
    "z = svd(array @ conj(transpose(array)))[0]",
])
def test_complex_values_are_followed(formula: str) -> None:
    """
    複素数のデータから計算した量も, 複素数だとたどれる

    Parameters
    ----------
    formula: str
        途中の量 z の行

    Returns
    ----------
    None
    """
    reading = read(f"{formula}\nG: モデル z -> 2", "誤差: mse(G(z), target)",
                   ANGLES)
    assert len(reading.faults) == 1
    assert "z は複素数です。" in reading.faults[0].sentence


@pytest.mark.parametrize("formula", [
    "z = real(array)", "z = abs(array)", "z = angle(array)^2",
    "z = abs(fft(array)) + 1", "z = target",
    "z = istft(stft(real(array), 16, 8), 16, 8)",
    "z = eigh(array @ conj(transpose(array)))[0]",
    "z = svd(array @ conj(transpose(array)))[1]",
])
def test_real_values_are_not_stopped(formula: str) -> None:
    """
    実部, 大きさ, 位相, 固有値, 特異値, 表から戻した波は実数なので, そのまま実
    数のモデルに渡せる

    Parameters
    ----------
    formula: str
        途中の量 z の行

    Returns
    ----------
    None
    """
    reading = read(f"{formula}\nG: モデル z -> 2", "誤差: mse(G(z), target)",
                   ANGLES)
    assert marks(reading, "G") == ([False], [False])


def test_unmarked_complex_input_offers_both_ways() -> None:
    """
    複素数をそのまま渡すと, 複素数のまま計算する行と, 実部と虚部に分ける行の
    両方を, どちらが良いかは課題で違うことと一緒に伝える
    """
    drawn = "t = uniform_noise(target[:, :1])\n"
    reading = read(f"{drawn}G: モデル (1, 波形 1 x 32) -> 2",
                   "誤差: mse(G(t, array), target)", ANGLES)
    assert len(reading.faults) == 1
    sentence = reading.faults[0].sentence
    assert "「G: モデル (1, 複素数 波形 1 x 32) -> 2」と書きます" in sentence
    assert "「実部 = real(array)」「虚部 = imag(array)」" in sentence
    assert sentence.endswith(CHOICE)

    # 写した行は, どちらもそのまま読める
    marked = read(f"{drawn}G: モデル (1, 複素数 波形 1 x 32) -> 2",
                  "誤差: mse(G(t, array), target)", ANGLES)
    assert marks(marked, "G") == ([False, True], [False])
    split = read("実部 = real(array)\n虚部 = imag(array)\n"
                 "G: モデル 実部, 虚部 -> 2", "誤差: mse(G, target)", ANGLES)
    assert marks(split, "G") == ([False, False], [False])


def test_choice_is_told_where_the_model_is_written() -> None:
    """
    どちらが良いかは課題で違うことを, 式を書く欄の説明でも伝える
    """
    assert CHOICE in BY_ID[KEYS[0]]["help"]


def test_coordinates_stay_real() -> None:
    """
    座標から複素数を出すモデルは, 座標を実数のまま範囲と一緒に受け取る
    """
    for line in ("ψ: モデル x, t -> 複素数 1", "ψ: モデル x, t -> 1, 複素数"):
        reading = read(f"x: 0..1\nt: 0..2\n{line}",
                       "方程式: 1j * d(ψ, t) = -0.5 * d(ψ, x, x)")
        assert marks(reading, "ψ") == ([False, False], [True])
        ports = reading.networks["ψ"]["inputs"]
        assert ports["t"]["kind"] == "coordinate" and ports["t"]["high"] == 2
        assert reading.notes == []


def test_complex_model_does_not_take_cycles() -> None:
    """
    複素数を受け取るモデルの座標に, 上下する回数を書けないことを確かめる関数.
    複素数を出すだけのモデルには書ける

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = ("x: 0..1, 5 回上下\nz = complex(normal(8, 4), normal(8, 4))\n"
             "u: モデル 複素数 z, x -> 1")
    fault, = read_compose(names, "誤差: mean(u^2)").faults
    assert "複素数を受け取るので、上下する回数を使えません" in fault.message
    assert fault.line == 1

    reading = read_compose("x: 0..1, 5 回上下\nu: モデル x -> 複素数 1",
                           "左端: u(0) = 1")
    assert reading.faults == []
    assert reading.networks["u"]["inputs"]["x"]["cycles"] == 5


@pytest.mark.parametrize("terms, told", [
    ("方程式: 1j * d(ψ, t) = -0.5 * d(ψ, x, x)", True),
    ("はじめ: at(ψ, t=0) = exp(1j * x)", True),
    ("誤差: mse(ψ, exp(1j * x))", True),
    ("誤差: mean(abs(ψ - exp(1j * x))^2)", True),
    ("誤差: mse(ψ, abs(exp(1j * x)))", False),
    ("誤差: mean(abs(ψ * exp(1j * x)))", False),
])
def test_real_model_of_complex_answer_is_asked(terms: str, told: bool) -> None:
    """
    実数を出すモデルを複素数に合わせる式は, 虚部の差が残るので確認を求める

    Parameters
    ----------
    terms: str
        小さくするものか, 守る条件
    told: bool
        確認を求めるか

    Returns
    ----------
    None
    """
    reading = read("x: 0..1\nt: 0..2\nψ: モデル x, t -> 1", terms)
    assert reading.faults == []
    assert [note.sentence.count("「複素数 1」のように書くと")
            for note in reading.notes] == [1] * told


def test_project_of_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    複素数の波形を渡すモデルを書き出すと, config に受け取るものごとに複素数
    だと書き, README に, 実部と虚部に分ける形と比べるように書く
    """
    monkeypatch.setitem(FORMULAS, "waves", (
        "s = complex(normal(64, 1, 32), normal(64, 1, 32))\n"
        "G: モデル 波形 1 x 32 -> 波形 1 x 32, 複素数",
        "誤差: mse(G(s + roll(s, 1)), s)", ""
    ))
    project = tmp_path / "project"
    make_project(composed("waves"), project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    row = config["networks"]["G"]
    assert row["inputs"]["in1"] == {"shape": [1, 32], "kind": "wave",
                                    "complex": True}
    assert row["outputs"]["out"]["complex"] is True and "complex" not in row
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "モデル G は複素数のまま計算する" in readme

    # 実数だけのモデルには, 複素数の話を出さない
    plain = tmp_path / "plain"
    make_project(composed("heat"), plain)
    assert "複素数" not in (plain / "README.md").read_text(encoding="utf-8")
    assert "as_complex" not in (plain / "train.py").read_text(encoding="utf-8")
