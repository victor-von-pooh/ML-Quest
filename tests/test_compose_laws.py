"""
役割「式で組み立てる」の, 測った値に合う式を形から探す課題のテスト
"""

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import FORMULAS, composed
from ml_quest import (
    answer, attach_data, inspect_data, make_project, recipe_from,
    record_project
)
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_guide import own_samples
from ml_quest.compose_lines import LAW_BUDGET, LAW_SIZE
from ml_quest.compose_role import compose_texts, read_composed, takes_all_rows
from ml_quest.handoff import stage_needs
from ml_quest.questions import PART
from ml_quest.verdict import Evaluation, Verdict, verdict_of
from ml_quest.verdict_files import read_verdict
from shared import export_dataset

# 測った値の表の列の, 1 件の形
TABLE = {"x": [1], "z": [1], "y": [1]}

# 書き出しと学習まで通す課題の, 4 つの欄の答え. 表の 1 行ずつで決まる値と, 揺れ
# る振り子の角度の記録から差分で求める加速度と, 落ちる物の速さの記録から差分で求め
# る加速度
TASKS = {
    "table": ("f: 求める式 x, z", "合わせる: f(x, z) = y",
              "ずれ (小さいほど良い): mean(abs(f(x, z) - y))",
              "予測 (y と並べる): f(x, z)"),
    "swing": ("""
dt: 0.01
速さ = (角度[2:] - 角度[:-2]) / (2 * dt)
加速度 = (角度[2:] - 2 * 角度[1:-1] + 角度[:-2]) / dt^2
f: 求める式 q, v, 関数 sin
""", "合わせる: f(角度[1:-1], 速さ) = 加速度", "",
              "予測 (加速度 と並べる): f(角度[1:-1], 速さ)"),
    "fall": ("f: 求める式 v", "合わせる: f(v[1:-1]) = (v[2:] - v[:-2]) / 0.04",
             "", "加速度: f(v)")
}

# 時刻の順に測った表の列の, 1 件の形
RECORD = {"t": [1], "x": [1], "y": [1], "角度": [1]}

# 測った列を微分した答えと, 書き直した行に入るもの
SLOPES = [
    ({"names": "f: 求める式 t, x", "terms": "合わせる: f(t, x) = d(y, t)"},
     "f(t[1:-1], x[1:-1]) = (y[2:] - y[:-2]) / (t[2:] - t[:-2])"),
    ({"names": "f: 求める式 t, x", "terms": "合わせる: f = d(y, t)"},
     "合わせる: f(t[1:-1], x[1:-1]) = "),
    ({"names": "f: 求める式 q", "terms": "合わせる: d(x, t) = f(x)"},
     "合わせる: (x[2:] - x[:-2]) / (t[2:] - t[:-2]) = f(x[1:-1])"),
    ({"names": "f: 求める式 q\ng = f(x)", "terms": "合わせる: g = d(y, t, t)",
      "uses": "予測 (y と並べる): g"},
     "f(x[1:-1]) = 2 * ((y[2:] - y[1:-1]) / (t[2:] - t[1:-1]) - (y[1:-1]"),
    ({"names": "f: 求める式 q", "terms": "2 * (f(x) = d(y^2 / x, t))"},
     "2 * (f(x[1:-1]) = (y[2:]^2 / x[2:] - y[:-2]^2 / x[:-2]) / (t[2:]"),
    ({"names": "f: 求める式 q",
      "terms": "合わせる: f(x[:, 0]) = d(y, t)[:, 0] / max(abs(y))"},
     "f(x[1:-1, 0]) = ((y[2:] - y[:-2]) / (t[2:] - t[:-2]))[:, 0] / max(ab"),
    ({"names": "f: 求める式 q, v",
      "terms": "合わせる: f(角度, d(角度, t)) = d(角度, t, t)"},
     "f(角度[1:-1], (角度[2:] - 角度[:-2]) / (t[2:] - t[:-2])) = 2 * ("),
    ({"names": "速さ = d(角度, t)\n加速度 = d(速さ, t)\nf: 求める式 q, v",
      "terms": "合わせる: f(角度, 速さ) = 加速度",
      "measures": "ずれ: mean(abs(f(角度, 速さ) - 加速度))",
      "uses": "予測 (加速度, 角度 と並べる): f(角度, 速さ)"},
     "予測 (加速度, 角度[1:-1] と並べる): f(角度[1:-1], 速さ)")
]

# 結論に使う, 長さごとの式の表の行 (長さ, 式, ずれ)
SHORT = (5, "2.1 * x * x", 0.4)
FOUND = (7, "2.1 * x^2 / z", 0.011)
LONG = (13, "2.1 * x^2 / z + 0.00001 * sin(x)", 0.0105)


def write_table(root: Path, name: str) -> Path:
    """
    測った値の表を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    name: str
        課題の名前 (TASKS の鍵)

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    path = root / f"{name}.csv"
    if name == "table":
        x, z = np.random.default_rng(0).uniform(1, 5, (2, 200))
        pd.DataFrame({"x": x, "z": z, "y": 2.1 * x ** 2 / z}).to_csv(
            path, index=False
        )
        return path
    if name == "fall":
        # 空気の抵抗を受けて落ちる物の速さを, 0.02 秒ごとに測った記録
        times = 0.02 * np.arange(200)
        pd.DataFrame({"v": 19.6 * (1 - np.exp(-0.5 * times))}).to_csv(
            path, index=False
        )
        return path

    # 空気の抵抗を受けて揺れる振り子. 記録する間を 10 に分けて進める
    angle, speed, step, angles = 2.0, 0.0, 0.001, []
    for index in range(10000):
        if index % 10 == 0:
            angles.append(angle)
        middle = speed + step / 2 * (-4 * math.sin(angle) - 0.3 * speed)
        angle += step * middle
        speed = (middle - 2 * step * math.sin(angle)) / (1 + 0.15 * step)
    pd.DataFrame({"角度": angles}).to_csv(path, index=False)

    return path


def law_problem(
    root: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> dict:
    """
    測った値の表を入れて, 合う式を探す問題の設定を作る関数

    Parameters
    ----------
    root: Path
        表を書く場所
    name: str
        課題の名前 (TASKS の鍵)
    monkeypatch: pytest.MonkeyPatch
        課題の表に足し, テストの後に戻すもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    monkeypatch.setitem(FORMULAS, name, TASKS[name])
    problem = composed(name, write_table(root, name), root / "copies")

    return problem


def read(names: str, terms: str, **more: Any) -> Any:
    """
    測った値の表があるときの, 4 つの欄の答えを読む関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと, 守る条件」の答え
    **more: Any
        read_compose のほかの引数

    Returns
    ----------
    reading: Any
        読んだ行
    """
    reading = read_compose(names, terms, **{"data": TABLE, **more})

    return reading


def faults_of(names: str, terms: str, **more: Any) -> list[str]:
    """
    直す所の文だけを返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと, 守る条件」の答え
    **more: Any
        read_compose のほかの引数

    Returns
    ----------
    faults: list[str]
        直す所の文
    """
    faults = [fault.sentence for fault in read(names, terms, **more).faults]

    return faults


@pytest.mark.parametrize(("line", "inputs", "written"), [
    ("f: 求める式 x, z", ["x", "z"], {}),
    ("f：求める式 x、z", ["x", "z"], {}),
    ("f: 求める関数 x, z", ["x", "z"], {}),
    ("f = 求める式 x, z", ["x", "z"], {}),
    ("f: 求める式 x, z, 関数 sin exp", ["x", "z"],
     {"functions": ["sin", "exp"]}),
    ("f: 求める式 x, z, 関数 sin, exp, 長さ 10 まで", ["x", "z"],
     {"functions": ["sin", "exp"], "size": 10}),
    ("f: 求める式 x, z, 四則だけ", ["x", "z"], {"functions": []}),
])
def test_line_is_read(line: str, inputs: list[str], written: dict) -> None:
    """
    式が受け取る値の名前と, 書いた探し方を読む. 書かなかった長さと試す式の数は,
    後から変えられるように, config に並べる
    """
    reading = read(line, "合わせる: f(x, z) = y")
    assert [fault.sentence for fault in reading.faults] == []
    assert (reading.law, reading.networks) == ("f", {})
    assert compose_config(reading)["models"] == {"f": {
        "inputs": inputs,
        "formula": {"size": LAW_SIZE, "budget": LAW_BUDGET, **written}
    }}


@pytest.mark.parametrize(("line", "told"), [
    ("f(x, z): 求める式", "「f: 求める式 x, z」のように書きます"),
    ("f: 求める式", "式が受け取る値の名前がありません"),
    ("f: 求める式 x, x", "x を 2 回書いています"),
    ("f: 求める式 x z", "「f: 求める式 x, z」のように書きます"),
    ("f: 求める式 x, z -> 1", "「->」の後は要りません"),
    ("f: 求める式 x, z, 関数 tan", "tan という関数は使えません"),
    ("f: 求める式 x, sin", "「関数 sin」と書きます"),
    ("f: 求める式 x, z, 長さ 99 まで", "1 から 30 の整数で書いてください"),
    ("sin: 求める式 x, z", "sin は、求める式には付けられない名前です"),
])
def test_line_is_corrected(line: str, told: str) -> None:
    """
    読めない行では, 何が違うかと, 直した行を伝える
    """
    assert told in "".join(faults_of(line, "合わせる: f(x, z) = y"))


@pytest.mark.parametrize("term", [
    "合わせる: f(x, z) = y", "合わせる: y = f(x, z)", "合わせる: f = y",
    "合わせる: g = y", "合わせる: f(x, z) = 2 * y - x"
])
def test_matching_forms_are_kept(term: str) -> None:
    """
    片方が求める式だけの等式は, 左右の順や, 途中の量の名前に関わらず使える
    """
    assert faults_of("f: 求める式 x, z\ng = f(x, z)", term) == []


@pytest.mark.parametrize(("term", "fixed"), [
    ("合わせる: mean((f(x, z) - y)^2)", "合わせる: f(x, z) = y"),
    ("mean((y - f(x, z))^2)", "f(x, z) = y"),
    ("合わせる: mse(f(x, z), y)", "合わせる: f(x, z) = y"),
    ("合わせる: mean(abs(f(x, z) - y))", "合わせる: f(x, z) = y"),
    ("合わせる: sqrt(mean((f(x, z) - y)**2))", "合わせる: f(x, z) = y"),
    ("合わせる: f(x, z) - y = 0", "合わせる: f(x, z) = y"),
    ("合わせる: 0 = y - f(x, z)", "合わせる: f(x, z) = y"),
    ("合わせる: 0 = mse(f(x, z), y)", "合わせる: f(x, z) = y"),
    ("合わせる: mean((g - y)^2)", "合わせる: g = y"),
    ("合わせる (f だけ): f(x, z) = y", "合わせる: f(x, z) = y"),
])
def test_other_forms_are_rewritten(term: str, fixed: str) -> None:
    """
    ずれを小さくする形などで書いた式には, 書き直した行を伝える. その行を写せば,
    直す所が無くなる
    """
    names = "f: 求める式 x, z\ng = f(x, z)"
    faults = faults_of(names, term)
    assert len(faults) == 1 and f"「{fixed}」のように書きます" in faults[0]
    assert faults_of(names, fixed) == []


@pytest.mark.parametrize(("term", "moved"), [
    ("合わせる: 2 * f(x, z) = y", True), ("合わせる: log(f(x, z)) = y", True),
    ("合わせる: 0 = 2 * f(x, z) - y", True),
    ("合わせる: f(x, z) <= y", False), ("合わせる: f(x, z) - y <= 0", False),
    ("合わせる: f(x, z) = f(z, x)", False),
    ("合わせる: mean((f(x, z) - y)^2) + 0.1 * mean(f(x, z)^2)", False)
])
def test_unsolvable_forms_are_told(term: str, moved: bool) -> None:
    """
    そのままでは書き直せない式では, 使える形を伝える. 掛けた数を移せば使えるとき
    だけ, 移し方も伝える
    """
    fault, = faults_of("f: 求める式 x, z", term)
    assert "「f(x, z) = y」の形の式で探します" in fault
    assert not fault.endswith("のように書きます。")
    assert ("「2 * f(x, z) = y」なら「f(x, z) = y / 2」" in fault) == moved


@pytest.mark.parametrize(("line", "told"), [
    ("u: モデル x -> 1", "学習するモデル u と、求める式 f は一緒に使えません"),
    ("a: 求める", "分かっている値なら、「a: 0.5」のように数で書きます"),
    ("順: 求める 順列 8", "順 の行を消してください"),
    ("a: 求める 件ごと", "式の形と一緒に探します。a の行を消してください。"),
    ("g: 求める式 x", "1 つの問題に 1 つだけ書けます (今は f と g)"),
    ("g, h: 求める式 x", "1 つの問題に 1 つだけ書けます。別の問題に分けて")
])
def test_lines_that_cannot_be_together(line: str, told: str) -> None:
    """
    一緒に探せないものを書いた行は, 書き出す前に, 消すように伝える
    """
    fault, = faults_of(f"f: 求める式 x, z\n{line}", "合わせる: f(x, z) = y")
    assert fault.startswith("2 行目") and told in fault


def test_loops_are_turned_into_changes() -> None:
    """
    繰り返しの中の求める式は, その行を指して, 前後の行の差から求めた変化の速さに
    合わせる書き方を伝える. その書き方は, そのまま使える
    """
    fault, = faults_of("""
dt: 0.01
f: 求める式 p, v
p: 100 回, 始め 1, 次 p + dt * v
v: 100 回, 始め 0, 次 v + dt * f(p, v)
""", "合わせる: p[1:] = y")
    line = "合わせる: f(p[1:-1], v[1:-1]) = (v[2:] - v[:-2]) / (2 * 0.01)"
    assert "v: 100 回" in fault and f"「{line}」" in fault
    assert faults_of("f: 求める式 p, v", line,
                     data={"p": [1], "v": [1]}) == []


def test_extra_terms_and_best_are_refused() -> None:
    """
    合わせる式は 1 つだけで, 残りの式と, 最良の時点の指定は消すように伝える
    """
    names, term = "f: 求める式 x, z", "合わせる: f(x, z) = y"
    fault, = faults_of(names, f"{term}\n正: f(x, z) >= 0")
    assert "2 行目「正: " in fault and f"「{term}」だけを残して" in fault
    fault, = faults_of(names, term, measures=(
        "ずれ (小さいほど良い、最良の時点を選ぶ): mean((f(x, z) - y)^2)"
    ))
    assert "「最良の時点を選ぶ」は使いません" in fault


def test_given_values_are_checked() -> None:
    """
    渡す値の数, 名前, 大きさ, 複素数の間違いを, 学習の前に伝える
    """
    names = "f: 求める式 q, v"
    fault, = faults_of(names, "合わせる: f(x) = y")
    assert "渡す値の数が合いません (1 つ)" in fault and "q、v の 2 つ" in fault
    fault, = faults_of(names, "合わせる: f = y")
    assert "q、v という名前が無いので、f(…) のように" in fault
    assert faults_of(names, "合わせる: f(x, z) = y") == []

    wide, one = {"s": [3], "y": [1]}, "f: 求める式 q"
    fault, = faults_of(one, "合わせる: f(s) = y", data=wide)
    assert "1 件に 3 個の数で、合わせる値 y は 1 個です" in fault
    assert faults_of(one, "合わせる: f(s[:, 0:1]) = y", data=wide) == []
    waves = {"data": {"s": [64], "y": [64]}, "traits": {"s": {
        "complex": True, "shape": [64]
    }}}
    fault, = faults_of(one, "合わせる: f(s) = y", **waves)
    assert "求める式 f が扱うのは実数だけです" in fault
    assert faults_of(one, "合わせる: f(abs(s)) = y", **waves) == []

    # 表の列と, 件だけが並ぶ値を一緒に渡すと, 全ての組の計算に広がる
    fault, = faults_of(names, "合わせる: f(x, z[:, 0]) = y[:, 0]")
    assert "軸の数が違います (x は 件数 x 1、z[:, 0] は 件数)" in fault
    assert "x[:, 0] と書くと" in fault
    assert faults_of(names, "合わせる: f(x[:, 0], z[:, 0]) = y[:, 0]") == []


@pytest.mark.parametrize(("term", "told"), [
    ("f(x, z) = mean(y)", "合わせる: f(x[:, 0], z[:, 0]) = mean(y, dim=1)"),
    ("max(y) = f", "合わせる: max(y, dim=1) = f(x[:, 0], z[:, 0])"),
    ("g = sum(y)", "合わせる: f(x[:, 0], z[:, 0]) = sum(y, dim=1)"),
    ("f(x, z) = y[:, 0]", "f(x[:, 0], z[:, 0])")
])
def test_column_hints_keep_the_form(term: str, told: str) -> None:
    """
    軸の数をそろえる案内でも, f(x, z)[:, 0] のように, 探せる形でなくなる書き方を
    勧めない
    """
    names = "f: 求める式 x, z\ng = f(x, z)"
    fault, = faults_of(names, f"合わせる: {term}")
    assert told in fault and ")[:, 0]" not in fault
    if told.startswith("合わせる"):
        assert faults_of(names, told) == []


def rewritten(**answers: str) -> dict[str, str]:
    """
    直す所の例の行を, 全て写した答えを作る関数

    Parameters
    ----------
    **answers: str
        read_compose の引数の名前ごとの, 4 つの欄の答え

    Returns
    ----------
    fixed: dict[str, str]
        書き直した答え (直す所は残っていない)
    """
    rows = {place: text.split("\n") for place, text in answers.items()}
    faults = read(**answers, data=RECORD).faults
    assert faults
    for fault in faults:
        assert rows[fault.field][fault.line - 1] == fault.text
        rows[fault.field][fault.line - 1] = fault.example
    fixed = {place: "\n".join(lines) for place, lines in rows.items()}
    assert faults_of(**fixed, data=RECORD) == []

    return fixed


@pytest.mark.parametrize(("answers", "wanted"), SLOPES)
def test_measured_slopes_become_changes(answers: dict, wanted: str) -> None:
    """
    測った列の微分は, 前後の行の差に書き直した行を伝える. 長さの変わる行も一緒に
    伝えるので, 写せば画面と ML-Found のどちらの検査も通る
    """
    fixed = rewritten(**answers)
    assert wanted in "\n".join(fixed.values())
    torch = pytest.importorskip("torch")
    found = pytest.importorskip("ml_found.compose.definition")
    pytest.importorskip("ml_found.compose.laws")
    tensors = {name: torch.tensor(value) for name, value in record().items()}
    definition = compose_config(read(**fixed, data=RECORD))
    assert found.definition_errors(definition, given=tensors) == []


def record() -> dict[str, np.ndarray]:
    """
    行の間隔が一定でない記録を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    values: dict[str, np.ndarray]
        列の名前から, 件数 x 1 の値 (y は t の 2 次式)
    """
    t = np.cumsum(np.random.default_rng(0).uniform(0.01, 0.03, (60, 1)), 0)
    values = {"t": t, "x": np.cos(t), "y": 3 * t ** 2 - t, "角度": np.sin(t)}

    return values


@pytest.mark.parametrize(("slope", "wanted", "near"), [
    ("d(y, t)", lambda t: 6 * t - 1, 0.1), ("d(y, t, t)", lambda t: 6, 1e-6),
    ("d(d(y, t), t)", lambda t: 6, 1e-6), ("d(速さ, t)", lambda t: 6, 1e-6),
    ("d(y, t, t, t)", lambda t: 0, 1e-4)
])
def test_changes_follow_the_true_slopes(
    slope: str, wanted: Callable, near: float
) -> None:
    """
    書き直した差は, 渡す値と同じ行の微分の値に近い. 2 回の微分は, 行の間隔が一定
    でなくても正しい
    """
    fixed = rewritten(names="速さ = d(y, t)\nf: 求める式 q",
                      terms=f"合わせる: f(t) = {slope}")
    left, right = fixed["terms"].removeprefix("合わせる: ").split(" = ")
    values = {**record(), "f": lambda t: t}
    given, found = (eval(text.replace("^", "**"), {}, values)
                    for text in (left, right))
    assert given.shape == found.shape
    assert np.abs(found - wanted(given)).max() < near


@pytest.mark.parametrize(("term", "told"), [
    # 1 件の中に時刻が並ぶ記録
    ("f(軌道) = d(軌道, 時刻)",
     "「(軌道[:, 2:] - 軌道[:, :-2]) / (時刻[:, 2:] - 時刻[:, :-2])」"),
    # 2 つの列で微分するので, 行の順が 1 つに決まらない
    ("f(x) = d(y, t) + d(y, x)", "「(y[2:] - y[:-2]) / (t[2:] - t[:-2])」"),
    ("f(x) = d(y, t, x)", "「(y[2:] - y[:-2]) / (t[2:] - t[:-2])」"),
    # 行の順に計算する値は, 範囲で選ぶと中身が変わる
    ("f(x) = d(cumsum(y, dim=0), t)", "(v は cumsum(y, dim=0) の値)")
])
def test_slopes_that_cannot_be_rewritten(term: str, told: str) -> None:
    """
    そのまま使える行を作れないときは, 差の書き方と, 長さのそろえ方だけを伝える
    """
    fault, = faults_of("f: 求める式 q", f"合わせる: {term}",
                       data={**RECORD, "軌道": [100], "時刻": [100]})
    assert told in fault and "長さをそろえてください" in fault
    assert not fault.endswith("のように書きます。")


@pytest.mark.parametrize("use", [
    "傾き: d(f(x, z), x)", "傾き: d(x^2, x)", "傾き: d(sum(f(x, z)), z)"
])
def test_slopes_of_formulas_are_kept(use: str) -> None:
    """
    求める式や, 微分する相手から計算した値の微分は計算できるので, 止めない
    """
    assert faults_of("f: 求める式 x, z", "合わせる: f(x, z) = y",
                     uses=use) == []


def test_project_splits_separate_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 行ずつで決まる式では, 使っていない行で確かめられるように分割する. 式の探し
    方は config で変えられ, かかる時間と式の選び方を手順に書く
    """
    problem = law_problem(tmp_path, "table", monkeypatch)
    assert not takes_all_rows(problem, read_composed(problem))
    assert recipe_from(problem)["recipe"]["split"]["method"] == "random"
    project = tmp_path / "project"
    make_project(problem, project)
    text = (project / "configs/default/train.yaml").read_text("utf-8")
    config = yaml.safe_load(text)
    assert not {"optimizer", "scheduler"} & set(config)
    assert set(config["compose"]) == {"models", "terms", "measures", "uses"}
    assert set(config["data"]) == {"dataset", "names"}
    script = (project / "train.py").read_text("utf-8")
    compile(script, "train.py", "exec")
    assert "definition_errors(definition, tensors=tensors, cfg=cfg)" in script
    assert "train_composition(cfg, experiment, tensors=tensors)" in script
    assert 'dtype="float64"' in script and "最も大きく破った量" not in script
    readme = (project / "README.md").read_text("utf-8")
    for part in ("1〜2 分ほどかかります", "誤差が同じくらいなら短い式を選べます",
                 "見つからないことがあります", "`compose.models.f.formula` の "
                 "`budget`", "データから見つける式: 「合わせる: f(x, z) = y」"):
        assert part in readme
    for part in ("学習率", "`weight`", "- 守る条件", "分割しないで"):
        assert part not in readme


def test_project_keeps_rows_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    隣の行を使う式では, 時刻の順が崩れないように, 分割も並べ替えもしないで, 全
    ての行を渡す
    """
    problem = law_problem(tmp_path, "swing", monkeypatch)
    assert takes_all_rows(problem, read_composed(problem))
    assert recipe_from(problem)["recipe"]["split"] == {"method": "none"}
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text("utf-8")
    compile(script, "train.py", "exec")
    assert "train_composition(cfg, experiment, given=tensors)" in script
    readme = (project / "README.md").read_text("utf-8")
    assert "分割も並べ替えもしないでください" in readme
    assert "使っていない行にも合うかは" in readme


@pytest.mark.parametrize(("names", "term", "whole"), [
    ("", "合わせる: f(x, z) = y", False),
    ("", "合わせる: f(x, z) = y / max(abs(y))", True),
    ("", "合わせる: f(x, z) = max(x, y)", False),
    ("幅 = max(y) - min(y)", "合わせる: f(x, z) = y / 幅", True),
    ("行の平均 = mean(cat(x, z, dim=1), dim=1)", "合わせる: f(x, z) = y", False),
    ("", "合わせる: f(x[:, 0], z[:, 0]) = y[:, 0]", False),
    ("", "合わせる: f(x[1:], z[1:]) = y[1:] - y[:-1]", True),
    ("", "合わせる: f(x, z) = roll(y, 1, dim=0)", True),
    ("累計 = cumsum(y[:, 0])", "合わせる: f(x[:, 0], z[:, 0]) = 累計", True),
    ("変化 = diff(y, dim=0)", "合わせる: f(x[1:], z[1:]) = 変化", True),
    ("ならす = blur(y, 2, dim=0)", "合わせる: f(x, z) = ならす", True),
    ("w: [1, 2, 3]", "合わせる: f(x, z) = w[0] * y", False),
])
def test_rows_are_split_only_when_separate(
    names: str, term: str, whole: bool, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    行を選ぶ式, 前後の行を使う関数, 行をまとめる関数がデータに掛かるときだけ, 分
    割しない
    """
    monkeypatch.setitem(TASKS, "table", (f"f: 求める式 a, b\n{names}", term))
    problem = law_problem(tmp_path, "table", monkeypatch)
    reading = read_composed(problem)
    assert [fault.sentence for fault in reading.faults] == []
    assert takes_all_rows(problem, reading) == whole


def test_problem_texts_name_the_law(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    要約と後ろの段階の文は, 式を見つける課題として伝える. 学習の後に使う値の候補
    は, そのまま写せる
    """
    problem = law_problem(tmp_path, "table", monkeypatch)
    texts = compose_texts(problem)
    assert "データから見つける式: 「合わせる: f(x, z) = y」" in texts
    assert not any(text.startswith("守る条件") for text in texts)
    sample, = own_samples(problem)
    assert sample["write"] == "f の値 (y と並べる): f(x, z)"
    assert faults_of("f: 求める式 x, z", "合わせる: f(x, z) = y",
                     uses=sample["write"]) == []

    # 使う値を書いた課題は, 見つけた式を推論の段階で新しい表に使える
    assert stage_needs(problem)["infer"]["needed"]
    problem = answer(problem, f"{PART}.compose.uses", None)
    needs = stage_needs(problem)
    assert not needs["infer"]["needed"]
    assert needs["infer"]["reason"].startswith("見つけた式そのものが答えです。")
    assert "answers" not in needs["infer"]


@pytest.mark.parametrize(("use", "usable"), [
    ("加速度: f(v)", True),
    ("加速度 (v と並べる): 2 * f(v)", True),
    # 前後の行の差に合わせた値は, 新しい表の 1 行ごとの値にならない
    ("加速度: f(v[1:-1])", False),
    ("加速度の平均: mean(f(v))", False)
])
def test_formula_from_slopes_is_told_as_usable(
    use: str, usable: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前後の行の差に合う式を探す課題でも, 見つけた式に列をそのまま渡す値は, 推論の
    段階で使えると伝える
    """
    monkeypatch.setitem(TASKS, "fall", (*TASKS["fall"][:3], use))
    problem = law_problem(tmp_path, "fall", monkeypatch)
    reading = read_composed(problem)
    assert [fault.sentence for fault in reading.faults] == []
    assert takes_all_rows(problem, reading)
    needs = stage_needs(problem)["infer"]
    assert needs["needed"] == usable
    assert ("reason" in needs) != usable


def test_formula_from_slopes_is_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前後の行の差から見つけた式を, 新しい速さの表に使うと, 結果の表に出た式を計算
    した値と同じになる
    """
    for module in ("torch", "ml_modelcontrol", "ml_found.compose.laws"):
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    problem = law_problem(tmp_path, "fall", monkeypatch)
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py",
                           "compose.models.f.formula.budget=5000"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "学習の後に使う値「加速度」: 推論の段階で使えます。" in done.stdout
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    laws, = (item["rows"] for item in pytest.importorskip(
        "ml_found"
    ).load_evaluations(str(run)) if item["name"] == "laws")
    best, = (row["formula"] for row in laws if row["chosen"])

    # 測っていない速さを渡す
    speeds = np.array([0.5, 7.0, 15.25])
    row, = json.loads(
        (run / "inference/formulas.json").read_text("utf-8")
    )["formulas"]
    frame = inference.predict(run / "inference" / row["bundle"],
                              pd.DataFrame({"v": speeds}))
    assert list(frame["status"]) == ["ok"] * 3
    values = frame["加速度"].to_numpy(dtype=float)
    written = eval(best.replace("^", "**"), {"v": speeds, "__builtins__": {}})
    assert values == pytest.approx(written, rel=1e-4)
    assert values == pytest.approx(9.8 - 0.5 * speeds, abs=0.05)


def test_few_rows_are_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    式を形から探すには少ない件数でも足りるので, 学べることが少ないとは言わない
    """
    problem = law_problem(tmp_path, "table", monkeypatch)
    path = tmp_path / "table.csv"
    pd.read_csv(path).head(40).to_csv(path, index=False)
    problem = attach_data(problem, str(path), copy_to=str(tmp_path / "few"))
    assert not any("と少なく" in item["message"]
                   for item in inspect_data(problem)["findings"])


def judge(
    rows: list[tuple], chosen: int, exact: bool = False
) -> Verdict:
    """
    長さごとの式の表の判定を返す関数

    Parameters
    ----------
    rows: list[tuple]
        長さ, 式, ずれの割合 (計算できなければ None) の行
    chosen: int
        結果に使った式の番号
    exact: bool = False
        結果に使った式が, 計算の丸めの範囲で全ての行に合ったか

    Returns
    ----------
    verdict: Verdict
        判定
    """
    laws = [{"chosen": index == chosen, "formula": text, "size": size,
             "error": error, "error_train": error,
             "exact": exact and index == chosen}
            for index, (size, text, error) in enumerate(rows)]
    terms = [{"name": "合わせる", "formula": "f(x, z) == y", "kind": "満たす",
              "value": 0.01, "value_baseline": 90.0, "worst": 0.3,
              "worst_share": 0.05}]
    verdict = verdict_of([
        Evaluation(name=name, split="test", kind="table", rows=table,
                   total_rows=len(table), columns=list(table[0]),
                   baseline="いつも平均を答える式")
        for name, table in (("laws", laws), ("terms", terms))
    ])

    return verdict


def test_conclusion_tells_the_formula() -> None:
    """
    結論には, 見つけた式と, ずれの大きさと, その読み方を書く. ずれの残る式を, 守
    れていない条件とは言わない
    """
    verdict = judge([SHORT, FOUND], 1)
    assert (verdict.level, verdict.title) == (
        "unknown", "見つけた式のずれは 1.1% です"
    )
    for part in ("見つけた式は「2.1 * x^2 / z」です。", "標準偏差に対する割合",
                 "測ったときの誤差と同じくらいなら", "見つからないことがあります",
                 "評価の「laws」の表"):
        assert part in verdict.text
    assert "条件" not in verdict.text and "もっと短い" not in verdict.text

    verdict = judge([SHORT, FOUND], 1, exact=True)
    assert verdict.title == "見つけた式のずれは 1.1% です"
    verdict = judge([SHORT, (*FOUND[:2], 0.0)], 1, exact=True)
    assert verdict.title == "全ての行に合う式が見つかりました"


def test_conclusion_offers_a_shorter_formula() -> None:
    """
    余分な項の付いた長い式が結果に使われても, 同じくらい合う短い式を伝える
    """
    text = judge([SHORT, FOUND, LONG], 2).text
    assert "もっと短い「2.1 * x^2 / z」でも、ずれは 1.1% です。" in text
    tiny = [SHORT, (*FOUND[:2], 0.0), (*LONG[:2], 1e-7)]
    text = judge(tiny, 2).text
    assert "もっと短い「2.1 * x^2 / z」でも、ずれは 0.001% 未満です。" in text


def test_conclusion_tells_what_was_not_found() -> None:
    """
    合う式が見つからなかったことと, 計算できない行があることは, 気を付ける色で伝
    える
    """
    verdict = judge([(1, "3.2", 1.0), (3, "x * z", 0.95)], 1)
    assert (verdict.level, verdict.title) == (
        "unclear", "値に合う式は見つかりませんでした"
    )
    assert "いつも平均を答えるのとほとんど変わりません" in verdict.text
    verdict = judge([SHORT, (*FOUND[:2], None)], 1)
    assert verdict.level == "unclear"
    assert "計算できない行があります" in verdict.text


@pytest.mark.parametrize(("name", "changes", "wanted"), [
    ("table", (), "x^2 / z"),
    # 角度の sin と速さの項を持つ, 短い式が候補に残る
    ("swing", ("compose.models.f.formula.budget=5000",), "sin(")
])
def test_train_finds_the_formula(
    name: str, changes: tuple, wanted: str, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    測った値の表と 2 行の答えから書き出したプロジェクトは, 書き換えずに, 見つけ
    た式の表と図まで残す
    """
    for module in ("torch", "ml_modelcontrol", "ml_found.compose.laws"):
        pytest.importorskip(module)
    problem = law_problem(tmp_path, name, monkeypatch)
    eda = pytest.importorskip("ml_eda")
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    eda.export_dataset(data, start["recipe"], Path(
        record_project(problem, project)["project"]["dataset"]
    ))
    done = subprocess.run([sys.executable, "train.py", *changes],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "長さごとに一番良かった式" in done.stdout
    assert "* の式を結果に使いました" in done.stdout
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}
    best, = (row for row in rows["laws"] if row["chosen"])
    assert best["error"] < 0.01
    assert any(wanted in row["formula"] for row in rows["laws"]
               if row["error"] is not None and row["error"] < 0.01)
    assert (run / "samples" / "use_1").is_dir()
    verdict = read_verdict(run)
    assert best["formula"] in verdict.text and "条件" not in verdict.text
