"""
役割「式で組み立てる」で, 座標の行に書いた上下する回数を, モデルの定義まで渡せるこ
とを確認するテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import yaml

from composed import FORMULAS
from ml_quest import make_project
from ml_quest.compose import read_compose
from ml_quest.questions import BY_ID
from test_compose_role import KEYS, composed


def ports(names: str, terms: str = "誤差: mse(u, x)") -> dict[str, dict]:
    """
    2 つの欄の答えを読み, モデル u の受け取るものを返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str = "誤差: mse(u, x)"
        「小さくするものと、守る条件」の答え

    Returns
    ----------
    ports: dict[str, dict]
        受け取るものの名前から, 形, 範囲, 上下する回数
    """
    reading = read_compose(names, terms)
    assert reading.faults == [] and reading.notes == []
    inputs = reading.networks["u"]["inputs"]

    return inputs


@pytest.mark.parametrize("written, count", [
    ("20 回上下", 20), ("20 回上下する", 20), ("約 20 回上下", 20),
    ("上下 20 回", 20), ("20 回ほど上下", 20), ("20 回振動", 20),
    ("20 周期", 20), ("2.5 回上下", 2.5),
])
def test_written_cycles_reach_the_model(written: str, count: float) -> None:
    """
    座標の範囲の後に書いた上下する回数は, その座標だけに付き, 範囲は変わらない

    Parameters
    ----------
    written: str
        範囲の後に書いた文
    count: float
        回数

    Returns
    ----------
    None
    """
    inputs = ports(f"x: 0..10, {written}\nt: 0..1\nu: モデル x, t -> 1")
    assert inputs["x"] == {"source": "x", "shape": [1], "kind": "coordinate",
                           "low": 0, "high": 10, "cycles": count}
    assert "cycles" not in inputs["t"]


def test_places_written_together_share_cycles() -> None:
    """
    並べて書いた座標には同じ回数が付く. 列の数や, 式の中で呼ぶモデルとも一緒に
    書ける
    """
    inputs = ports("x, t: 0..1, 4 回上下\nu: モデル x, t -> 1")
    assert [port["cycles"] for port in inputs.values()] == [4, 4]
    inputs = ports("p: 2 列, -1..1 (6 回上下)\nu: モデル -> 1",
                   "誤差: mean(u(p)^2)")
    assert [port["cycles"] for port in inputs.values()] == [6]


@pytest.mark.parametrize("written, example", [
    ("20 回", "x: 0..10, 20 回上下"), ("20 個", ""), ("20", ""),
    ("何度も上下", ""),
])
def test_unclear_words_after_range(written: str, example: str) -> None:
    """
    範囲の後に読めない文があれば, 書けるのは上下する回数だけで, 山と谷の 1 組を 1
    回と数えることを伝える

    Parameters
    ----------
    written: str
        範囲の後に書いた文
    example: str
        直した行の例 (言い切れなければ空)

    Returns
    ----------
    None
    """
    fault, = read_compose(
        f"x: 0..10, {written}\nu: モデル x -> 1", "誤差: mse(u, x)"
    ).faults
    assert "範囲の中で値が上下するおよその回数だけです" in fault.message
    assert "山と谷の 1 組で 1 回" in fault.message
    assert fault.example == example


def test_zero_cycles_are_refused() -> None:
    """
    0 回は書けない
    """
    fault, = read_compose("x: 0..10, 0 回上下\nu: モデル x -> 1",
                          "誤差: mse(u, x)").faults
    assert "0 より大きい数で" in fault.message


@pytest.mark.parametrize("names, terms, told", [
    ("x: 0..10, 20 回上下\nu: モデル x -> 1", "誤差: mse(u, sin(x))", False),
    ("x: 0..10, 20 回上下\nu: モデル 1 -> 1", "誤差: mean(u(x / 2)^2)", True),
    ("x: 0..10, 20 回上下\na: 求める 1", "誤差: mean((a - x)^2)", True),
])
def test_unused_cycles_are_told(names: str, terms: str, told: bool) -> None:
    """
    どのモデルも座標をそのまま受け取らなければ, 回数が使われないことを伝える

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    told: bool
        伝えるか

    Returns
    ----------
    None
    """
    reading = read_compose(names, terms)
    assert reading.faults == []
    assert ["x の上下する回数は使われません" in note.sentence
            for note in reading.notes] == [True] * told


def test_cycles_are_told_where_places_are_written() -> None:
    """
    回数の書き方と数え方を, 式で使うものの欄の説明でも伝える
    """
    text = BY_ID[KEYS[0]]["help"]
    assert "「x: 0..10, 20 回上下」" in text
    assert "山と谷の 1 組で 1 回" in text


def project_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: Optional[int]
) -> tuple[dict, str]:
    """
    座標から細かい波を出す課題を書き出し, config と README を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        課題を足すフィクスチャ
    count: Optional[int]
        上下する回数 (書かなければ None)

    Returns
    ----------
    config: dict
        書き出した config
    readme: str
        README の文
    """
    written = "" if count is None else f", {count} 回上下"
    monkeypatch.setitem(FORMULAS, "ripple", (
        f"x: 0..10{written}\nu: モデル x -> 1",
        "誤差: mse(u, sin(4 * pi * x))\n始め: u(0) = 0", ""
    ))
    project = tmp_path / f"project{count}"
    make_project(composed("ripple"), project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    readme = (project / "README.md").read_text(encoding="utf-8")

    return config, readme


def test_project_of_fine_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いた回数は config に残し, 条件の重みの上げ方を README で伝える. 書いてい
    なければ, 書き足す所を README で伝える
    """
    config, readme = project_of(tmp_path, monkeypatch, 20)
    port = config["networks"]["u"]["inputs"]["x"]
    assert port["cycles"] == 20 and port["high"] == 10
    assert config["compose"]["places"] == {"x": [0, 10]}
    weight = "始めや端の値を決める条件の重みを 10 倍にする"
    assert "値が上下する回数" not in readme and weight in readme

    config, readme = project_of(tmp_path, monkeypatch, None)
    assert "cycles" not in config["networks"]["u"]["inputs"]["x"]
    assert "`x: 0..1, 20 回上下` の形" in readme and weight not in readme
    assert "`x` に `cycles: 20` を足し" in readme
