"""
役割「式で組み立てる」で, 読み方が 1 つに決まる書き方 (x[:, None] など) を, 式を
書き直さずに読むことのテスト
"""

import json
from pathlib import Path
import signal
from typing import Any, Iterator, Optional

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import make_project
from ml_quest.compose_axis_marks import spelled_marks
from ml_quest.compose_lines import Reading
from ml_quest.compose_role import compose_faults, read_composed
from ml_quest.compose_sure import read_written
from ml_quest.questions import PART
from shared import export_dataset
from test_compose_bundles import TRAINING, train

# 数の並びを, 山の形の和で表す課題. 山の中心ごとに計算するために, 表の列を 1 次元
# の配列として軸を足し, 件ごとに 1 つの数と, 表の列の差を取る
HILLS = ("""
中心 = linspace(-1, 1, 7)
高さ: 求める 7
山 = exp(-8 * (場所[:, None] - 中心)^2)  # 件ごとに 7 つ
見込み = 山 @ 高さ
""", "合わせる: mean((見込み - 値)^2)",
         "ずれ (小さいほど良い): sqrt(mean((見込み - 値)^2))",
         "見込みの値: 見込み")


def written_reading(
    names: str, terms: str, data: Optional[dict[str, list]] = None,
    **others: Any
) -> Reading:
    """
    書いた式を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    terms: str
        小さくするもの
    data: Optional[dict[str, list]] = None
        入れたデータの名前から, 1 件の形
    **others: Any
        ほかの欄の文

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({
        "names": names, "terms": terms, "measures": None, "uses": None,
        **others
    }, data=data)

    return reading


def stop_late(*_: Any) -> None:
    """
    決めた時間の中で終わらなかった読み取りを, 失敗にする関数

    Parameters
    ----------
    *_: Any
        合図の番号と, 止めた場所 (使わない)

    Returns
    ----------
    None
    """
    pytest.fail("読み取りが終わらない")


@pytest.fixture
def limited() -> Iterator[None]:
    """
    読み取りが終わらないときに, 20 秒で止める準備
    """
    before = signal.signal(signal.SIGALRM, stop_late)
    signal.alarm(20)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


@pytest.mark.parametrize("place", ["names", "terms", "measures", "uses"])
@pytest.mark.parametrize("use", [
    "r == w", "mean(r == arange(件数))", "argmax(r, dim=1) == k",
    "ce(w, arange(件数))", "one_hot(k, r)", "w @ r.T == r"
])
@pytest.mark.parametrize("rows", [
    "def f(u):\n    w = r = u\n    r = r\n    return w\ng = f(x)",
    "w = r\nr = w", "w = x\nr = r", "w = g(x)\nr = w\ng(u) = u + r"
])
def test_looping_names_end_reading(
    limited: None, rows: str, use: str, place: str
) -> None:
    """
    自分に戻る名前があっても, どの欄の読み取りも終わって, 直す所を伝える. def の
    中だけで使う名前 (r = r) は, 自分に戻る名前とみなさない
    """
    texts = {"names": f"E: モデル x -> 8\n{rows}", "terms": "a: mean(E(x))"}
    texts[place] = "\n".join(filter(None, [
        texts.get(place), f"c = {use}" if place == "names" else f"c: {use}"
    ]))
    reading = written_reading(**texts, data={"x": [8], "k": []})
    circled = any("自身に戻ります。" in fault.message
                  for fault in reading.faults)
    assert reading.faults
    assert not (circled and "def" in rows)


@pytest.mark.parametrize("rows", [
    # 書きかけのモデルの行と, 値を受け取る形で書いた決まり
    "E: モデル x ->\nw = E(x)", "f(u) = 2 * u\nw = f(x)",
    "def f(u):\n    return 2 * u\nw = f(x)"
])
@pytest.mark.parametrize("term", [
    "ce(w, arange(件数))", "sum(w.reshape(件数, -1) @ w.T == w)"
])
def test_unread_names_do_not_break_reading(rows: str, term: str) -> None:
    """
    まだ読めない行の名前を関数の形で呼んでいても, 例外にせずに直す所を伝える
    """
    reading = written_reading(rows, term, data={"x": [8]})
    assert reading.faults


@pytest.mark.parametrize("text, spelled", [
    ("p[:, None] - p[None]", "stack(p, dim=1) - stack(p, dim=0)"),
    ("p[:, np.newaxis, 1:3]", "stack(p[:, 1:3], dim=1)"),
    ("p[..., None]", "stack(p, dim=-1)"),
    ("p[None, :, None]", "stack(stack(p, dim=0), dim=2)"),
    ("x[step, None]", "stack(x[step], dim=0)"),
    ("(p + 1)[:, None]^2", "stack((p + 1), dim=1)^2"),
    ("unsqueeze(p, 1)", "stack(p, dim=1)"),
    ("p.unsqueeze(-1)", "stack(p, dim=-1)"),
    ("np.expand_dims(速さ, axis=0)", "stack(速さ, dim=0)"),
    # 名前で選んだ所の後ろは, 何番目の軸になるかを言い切れない
    ("p[番号, None]", "p[番号, None]"), ("p[None:2]", "p[None:2]"),
    ("unsqueeze(p, k)", "unsqueeze(p, k)")
])
def test_added_axes_are_stacked(text: str, spelled: str) -> None:
    """
    軸を足す書き方は, 同じ計算の stack に直る. 足す場所が決まらなければ直さない
    """
    assert spelled_marks(text) == spelled


def test_added_axes_match_numpy() -> None:
    """
    直した式の値は, 書いたままの式を NumPy で計算した値と同じ
    """
    values = {
        "x": np.arange(24.0).reshape(2, 3, 4), "番号": np.array([1, 0, 1]),
        "stack": lambda value, dim: np.expand_dims(value, dim)
    }
    for text in ("x[:, None]", "x[:, None, 0]", "x[0, None]",
                 "x[..., None, :]", "x[:, :, None, 1:3]",
                 "x[:, None, 番号]", "x[-1, :, None]",
                 "x[None, None, 0, None]", "x[1:, None, :, None, 0]",
                 "x[None, ..., None]", "x[..., 0, None]"):
        fixed = spelled_marks(text)
        assert "None" not in fixed
        first, second = (eval(item, dict(values)) for item in (text, fixed))
        assert first.shape == second.shape and (first == second).all()


@pytest.mark.parametrize("names, value", [
    ("差 = p[:, None] - k", "stack(p, dim=1) - stack(k, dim=0)"),
    ("差 = k[:, None]^2 + k^2 + p[0]",
     "stack(k, dim=1)^2 + stack(k^2, dim=0) + p[0]"),
    ("横 = k[:, None]\n差 = 横 * p", "横 * stack(p, dim=0)"),
    ("差 = max(abs(k[:, None]), abs(p))",
     "max(abs(stack(k, dim=1)), stack(abs(p), dim=0))"),
    ("差 = reshape(p, 8, 1) - m", "reshape(p, 8, 1) - stack(m, dim=0)"),
    ("差 = 表[:, 1:2] * p[:3]", "表[:, 1:2] * stack(p[:3], dim=0)"),
    ("差 = p[:, None, None] * 表", "stack(stack(p, dim=1), dim=2) * stack(表, "
                                   "dim=0)"),
    ("差 = np.sum(p[:, None] * m, axis=1)",
     "sum(stack(p, dim=1) * stack(m, dim=0), dim=1)")
])
def test_every_pair_is_read(names: str, value: str) -> None:
    """
    軸を足して書いた全ての組の計算は, 相手の前にも軸を足した式として読み, 直す所
    を出さない
    """
    reading = written_reading(
        f"p: 求める 8\nk = linspace(0, 1, 8)\nm = linspace(0, 1, 5)\n"
        f"表 = zeros(8, 2) + p[0]\n{names}",
        "小さく: sum(差^2) + sum(p) + sum(k) + sum(m) + sum(表)"
    )
    assert not reading.faults
    assert reading.values["差"].replace("**", "^") == value


@pytest.mark.parametrize("names, terms, words", [
    # 1 列の表を作る書き方と同じなので, どちらのつもりかを言い切れない
    ("差 = reshape(p, 8, 1) - p", "sum(差^2)", "1 つずつ計算するなら"),
    # 1 つずつ比べる loss は, 広げて比べると別の値になる
    ("差 = p[:, None]", "mse(差, k)", "大きさが違うので"),
    ("t: 0..1\nu: モデル t -> 1\n差 = u - k", "mean(差^2) + sum(p)",
     "軸の数が違うので")
])
def test_unclear_formulas_still_stop(
    names: str, terms: str, words: str
) -> None:
    """
    2 通りに読める式と, 1 つずつ比べる式は, 今までどおり直す所として出る
    """
    reading = written_reading(
        f"p: 求める 8\nk = linspace(0, 1, 8)\n{names}", f"小さく: {terms}"
    )
    assert words in reading.faults[0].message


@pytest.mark.parametrize("terms, value", [
    ("u_t = 0.1 * u_xx", "d(u, t) == 0.1 * d(u, x, x)"),
    ("dv/dx = 0", "d(v, x) == 0"), ("u = sin(2 pi x)", "u == sin(2*pi*x)"),
    ("u(x, t=0) = Exp(-x)", "u(x, 0) == exp(-x)"),
    # 縦線は長さ, v_x は向きの成分, 大文字の違う名前は書き忘れた行のこともある
    ("|v| = 1", None), ("v_x = 0", None), ("u = 重さx", None)
])
def test_known_slips_are_read(terms: str, value: Optional[str]) -> None:
    """
    前から直した例を出していた書き間違いも, ほかに読み方が無ければ止めない. 別の意
    味のこともあるものは, 今までどおり例を出して止める
    """
    reading = written_reading(
        "x, t: 0..1\n重さX: 2\nu: モデル x, t -> 1\nv: モデル x, t -> 2",
        f"式: {terms}\n残り: mean(u^2) + mean(v^2) + 重さX * mean(x)"
    )
    stopped = [fault for fault in reading.faults if fault.line == 1]
    assert bool(stopped) == (value is None)
    assert value is not None or stopped[0].example
    assert value is None or reading.terms["式"]["formula"] == value


@pytest.mark.parametrize("value, fixed", [
    ("p.max(1)", "max(p, dim=1)"), ("p.sum(1)[0]", "sum(p, dim=1)[0]"),
    ("p.max(1)[:, None]", "stack(max(p, dim=1), dim=1)"),
    ("p.max(1)[1:3]", "max(p, dim=1)[1:3]"),
    ("p.cumsum(0)", "cumsum(p, dim=0)"), ("p.sort()", "sort(p)"),
    ("np.stack([p, p])[0]", "stack(p, p)[0]"),
    # PyTorch の p.max(1)[0] は行ごとの最大の全て, NumPy では 1 つ目の行の最大
    ("p.max(1)[0]", None), ("p.min(axis=1)[1]", None), ("sort(p, 1)[0]", None),
    # NumPy の p.sort() は値を返さないので, 値と番号の組を返す PyTorch の書き方だけ
    ("p.sort()[0]", "sort(p)"), ("p.sort(1)[0]", "sort(p, dim=1)"),
    # 割る数, 1 列に並べてから計算するか, 軸の順, 1 つの長さか組ごとの長さか
    ("p.std(1)", None), ("p.roll(1)", None), ("p.cumsum()", None),
    ("p.transpose()", None), ("p.dist(p)", None), ("p.trace()", "trace(p)"),
    # 並びを渡さなければ, p の行を 1 つずつ取り出してつなぐ
    ("np.stack(p, axis=1)", None), ("np.concatenate(p)", None)
])
def test_calls_with_other_answers_still_stop(
    value: str, fixed: Optional[str]
) -> None:
    """
    NumPy か PyTorch で, このライブラリの同じ名前の関数と違う値になる呼び出し
    は, 黙って読まずに止める
    """
    reading = written_reading(f"p: 求める 6 x 4\n答え = {value}",
                              "小さく: sum(答え^2) + sum(p)")
    assert bool(reading.faults) == (fixed is None)
    assert fixed is None or reading.values["答え"] == fixed


def test_columns_meet_one_number_per_row() -> None:
    """
    件ごとに 1 つの数と計算する表の列は, 列の軸を外して読む. 件どうしの全ての組
    は, 軸を足して書いたときだけ計算する
    """
    data = {"x": [1], "y": [1]}
    reading = written_reading(
        "M: モデル x -> 3\nz = M[:, 0] * x + M[:, 1]",
        "合わせる: mean((z - y)^2)\nもう 1 つ: mse(M[:, 2], y)", data,
        uses="値: z"
    )
    assert not reading.faults
    assert reading.values["z"] == "M[:, 0] * x[:, 0] + M[:, 1]"
    assert reading.terms["もう 1 つ"]["formula"] == "mse(M[:, 2], y[:, 0])"
    reading = written_reading(
        "M: モデル x -> 3\nz = M[:, 0]\n差 = z[:, None] - z",
        "合わせる: mean(差^2) + mse(M, M * x)", data
    )
    assert not reading.faults
    assert reading.values["差"] == "stack(z, dim=1) - stack(z, dim=0)"


def test_lines_stay_as_written() -> None:
    """
    読んだ行には書いたままの文が残り, ほかに直す所があれば, その行だけを出す. 直
    した式について書く文には, どう読んだかを付ける
    """
    names = ("p: 求める 8 x 2\nx0: 0, 1, 2\n"
             "差 = p[:, None] - p  # 全ての組\n"
             "x: 5 回, 始め x0[:, None], 次 x + 0.1 * x0[:, None]")
    reading = written_reading(names, "離す: 3 * sum(差^2) + sum(x[-1])")
    assert not reading.faults
    assert reading.states["x"] == {
        "start": "stack(x0, dim=1)", "next": "x + 0.1 * stack(x0, dim=1)"
    }
    assert reading.lines["names", "差"] == (
        3, "差 = p[:, None] - p # 全ての組"
    )
    assert reading.lines["names", "x"][1] == names.splitlines()[-1]

    fault, = written_reading(names + "\nq = foo(p)",
                             "離す: sum(差^2) + sum(x[-1]) + sum(q)").faults
    assert fault.line == 5 and "foo という関数は使えません" in fault.message
    fault, = written_reading("p: 求める 8\nk = linspace(0, 1, 8)",
                             "小さく: mse(p[:, None], k)").faults
    assert fault.text == "小さく: mse(p[:, None], k)"
    assert fault.message.startswith(
        "「小さく: mse(stack(p, dim=1), k)」と読みました。"
    )


def test_hills_are_learned_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    普通の書き方のままの式で学習が終わり, 推論パッケージが, 新しい行で, 求めた値
    から NumPy で計算した値と同じ答えを出す. 画面の欄には書いた式が残る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    monkeypatch.setitem(FORMULAS, "hills", HILLS)
    places = np.linspace(-1, 1, 90).round(4)
    pd.DataFrame({"場所": places, "値": np.sin(3 * places).round(5)}).to_csv(
        tmp_path / "hills.csv", index=False
    )
    problem = composed("hills", tmp_path / "hills.csv", tmp_path / "copies")
    assert not compose_faults(problem)
    assert read_composed(problem).values["見込み"] == "山 @ 高さ"
    written = problem["ml"]["parts"][0]["compose"]
    assert "場所[:, None] - 中心" in written["names"]
    assert PART == "ml.parts.0"

    for module in TRAINING:
        pytest.importorskip(module)
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    train(project, ("trainer.epochs=300", "experiment.device=cpu",
                    "optimizer.params.lr=0.05"))
    run = next((project / "outputs").glob("*/*/*"))
    heights = np.array(json.loads(
        (run / "solution.json").read_text("utf-8")
    )["高さ"])
    row, = json.loads((run / "inference/formulas.json").read_text(
        "utf-8"
    ))["formulas"]
    inference = pytest.importorskip("ml_inference")
    fresh = np.array([-0.77, 0.123, 0.5])
    frame = inference.predict(run / "inference" / row["bundle"],
                              pd.DataFrame({"場所": fresh}))
    hills = np.exp(-8 * (fresh[:, None] - np.linspace(-1, 1, 7)) ** 2)
    assert frame["見込みの値"].to_numpy(float) == pytest.approx(
        hills @ heights, abs=1e-4
    )
    assert hills @ heights == pytest.approx(np.sin(3 * fresh), abs=0.1)
