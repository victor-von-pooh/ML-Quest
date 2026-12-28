"""
近くのマスだけを見る同じ規則で, 格子の値を決めるモデル (「1 マス先まで」と書いた行)
の書き方を確かめるテスト
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from composed import FORMULAS, composed
from ml_quest import make_project
from ml_quest.compose import read_compose
from test_compose_training import TRAINING, export_dataset

FIELDS = {"array": [1, 16, 16], "target": [1, 16, 16], "k": [1]}
ERROR = "誤差: mean((G(array) - target)^2)"
GROWN = "s: 5 回, 始め array, 次 s + G(s)"


@pytest.mark.parametrize(("words", "near"), [
    ("1 マス先まで", 1), ("12マス先まで", 12), ("端がつながる, 2 マス先まで", 2),
    ("複素数, 1 マス先まで, 幅 16", 1)
])
def test_near_model_is_read(words: str, near: int) -> None:
    """
    見る広さを書いたモデルは, 直す所が無い. 端がつながる格子や複素数とも一緒に書
    ける

    Parameters
    ----------
    words: str
        出すものの後の決まり
    near: int
        読んだ広さ

    Returns
    ----------
    None
    """
    reading = read_compose(f"G: モデル array -> target と同じ, {words}", (
        "誤差: mean(abs(G(array) - target)^2)"
    ), "", data=FIELDS)

    assert reading.faults == []
    assert reading.networks["G"]["near"] == near


@pytest.mark.parametrize(("words", "right"), [
    ("隣だけ", "1 マス先まで"), ("隣のマスまで見る", "1 マス先まで"),
    ("近くのマスだけを見る", "1 マス先まで"), ("局所的", "1 マス先まで"),
    ("2 マス先", "2 マス先まで"), ("3 セル先まで見る", "3 マス先まで"),
    ("半径 2", "2 マス先まで"), ("カーネル 5", "2 マス先まで"),
    ("kernel_size=3", "1 マス先まで"), ("8 近傍", "1 マス先まで")
])
def test_other_words_are_led(words: str, right: str) -> None:
    """
    ほかの言い方で書いたら, この画面の書き方に直した行を伝える. 写せば読める

    Parameters
    ----------
    words: str
        ほかの言い方
    right: str
        この画面の書き方

    Returns
    ----------
    None
    """
    row = f"G: モデル array -> target と同じ, {words}, 幅 16"
    fault, = read_compose(row, ERROR, "", data=FIELDS).faults
    assert f"「{words}」を読めません。近くのマスだけを" in fault.message
    assert fault.example == row.replace(words, right)

    reading = read_compose(fault.example, ERROR, "", data=FIELDS)
    assert reading.faults == []
    assert f"{reading.networks['G']['near']} マス先まで" == right


@pytest.mark.parametrize(("names", "term", "words"), [
    ("G: モデル array -> 4, 1 マス先まで", "a: mean(G(array)^2)",
     "チャンネルと格子が並ぶ大きさ"),
    ("G: モデル 点群 100 x 3 -> 100 x 3, 1 マス先まで",
     "a: mean(G(ones(1, 100, 3))^2)", "チャンネルと格子が並ぶ大きさ"),
    ("G: モデル array -> 1 x 8 x 8, 1 マス先まで", "a: mean(G(array)^2)",
     "格子の大きさをそろえてください (今は 1 x 16 x 16、1 x 8 x 8)"),
    ("G: モデル array -> target と同じ, 17 マス先まで", ERROR,
     "「17 マス先まで」は、格子の大きさ (16 x 16) より広く"),
    ("H: モデル array -> target と同じ\n"
     "G: モデル array -> target と同じ, H を追う, 1 マス先まで",
     f"{ERROR}\n手本: mean(H(array)^2)", "1 マス先まで (G だけに書いてある)"),
    ("H: モデル array -> target と同じ, 1 マス先まで\n"
     "G: モデル array -> target と同じ, H を追う, 2 マス先まで",
     f"{ERROR}\n手本: mean(H(array)^2)", "2 マス先まで (H は 1 マス先まで)")
])
def test_near_faults(names: str, term: str, words: str) -> None:
    """
    近くのマスだけを見るモデルに使えない形は, 書き出す前に直す所を示す

    Parameters
    ----------
    names: str
        式で使うもの
    term: str
        小さくするもの
    words: str
        直す所の文に入る語

    Returns
    ----------
    None
    """
    reading = read_compose(names, term, "", data=FIELDS)

    assert words in "".join(fault.sentence for fault in reading.faults)


def test_lone_number_can_be_spread() -> None:
    """
    1 件に 1 つの数も渡すモデルには, 格子の全てのマスに並べる行を伝える. そのと
    おりに書くと読める
    """
    row = "G: モデル array, {} -> target と同じ, 1 マス先まで"
    term = "誤差: mean((G(array, {}) - target)^2)"
    fault, = read_compose(row.format("k"), term.format("k"), "",
                          data=FIELDS).faults
    way = "k_grid = reshape(k, -1, 1, 1, 1) * ones(1, 1, 16, 16)"
    assert f"「{way}」の行を足して" in fault.message

    reading = read_compose(f"{way}\n{row.format('k_grid')}",
                           term.format("k_grid"), "", data=FIELDS)
    assert reading.faults == []
    assert reading.networks["G"]["near"] == 1


def test_growing_grids_are_led() -> None:
    """
    繰り返しで格子を進めるモデルが全体を見るときは, 止めずに, 近くのマスだけを見
    る書き方を伝える. 足した行には, もう伝えない
    """
    row = "G: モデル 1 x 16 x 16 -> 1 x 16 x 16"
    term = "誤差: mean((s[-1] - target)^2)"
    reading = read_compose(f"{row}\n{GROWN}", term, "", data=FIELDS)
    note, = reading.notes
    assert reading.faults == [] and note.line == 1
    assert "どのマスも、近くのマスだけを見る" in note.message
    assert note.example == f"{row}, 1 マス先まで"

    reading = read_compose(f"{note.example}\n{GROWN}", term, "", data=FIELDS)
    assert reading.faults == [] and reading.notes == []


@pytest.mark.parametrize(("names", "term"), [
    # 繰り返さないモデルと, 1 回だけ進めるモデル
    ("G: モデル array -> target と同じ", ERROR),
    ("G: モデル 1 x 16 x 16 -> 1 x 16 x 16\n" + GROWN.replace("5 回", "1 回"),
     "誤差: mean((s[-1] - target)^2)"),
    # 時刻も受け取るモデルと, 数の並びを進めるモデル
    ("G: モデル 1 x 16 x 16, 1 -> 1 x 16 x 16\n"
     "s: 5 回, 始め array, 次 s + G(s, ones(1) * step / 5)",
     "誤差: mean((s[-1] - target)^2)"),
    ("G: モデル 8 -> 8\ns: 5 回, 始め ones(1, 8), 次 s + G(s)",
     "誤差: mean((s[-1] - 2)^2)")
])
def test_other_models_are_not_led(names: str, term: str) -> None:
    """
    格子を繰り返して進めるのでないモデルには, 近くのマスだけを見る書き方を伝えない

    Parameters
    ----------
    names: str
        式で使うもの
    term: str
        小さくするもの

    Returns
    ----------
    None
    """
    reading = read_compose(names, term, "", data=FIELDS)

    assert reading.faults == []
    assert "マス先まで" not in str(reading.notes)


@pytest.mark.parametrize(("shape", "words", "kind", "mode"), [
    ((64,), "2 マス先まで", "波形", "zeros"),
    ((8, 8), "端がつながる, 1 マス先まで", "画像", "circular"),
    ((6, 6, 6), "1 マス先まで", "格子", "zeros")
])
def test_train_near_rules(
    shape: tuple, words: str, kind: str, mode: str, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    場の配列を入れて見る広さを書くと, 近くの点だけを見る定義で学習が終わる. 離れた
    点の値を変えても, 出す値は変わらない
    """
    for module in TRAINING:
        pytest.importorskip(module)
    import torch
    from ml_modelcontrol import build_model

    numbers = np.random.default_rng(0)
    given = numbers.standard_normal((60, 1, *shape)).astype("float32")
    path, project = tmp_path / "fields.npz", tmp_path / "project"
    np.savez(path, x=given, y=given * 0.5)
    monkeypatch.setitem(FORMULAS, "fields", (
        f"G: モデル array -> target と同じ, 幅 8, {words}", ERROR, ""
    ))
    problem = composed("fields", path, tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project)

    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=2"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)

    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    spec = next((project / "outputs").glob("*/*/*/models/G.yaml"))
    near = int(words.split(" マス")[0][-1])

    # 説明の長い文は, 途中の空白で改行されている
    text = " ".join(spec.read_text("utf-8").split())
    size = " × ".join(map(str, shape))
    assert f"{kind} 1 × {size}" in text and f"{near} 点先まで見る" in text
    assert ("circular" in text) == (mode == "circular")

    model = build_model(spec)
    first = torch.zeros(1, 1, *shape)
    second = first.clone()
    second[(0, 0, *([0] * len(shape)))] = 1.0
    moved = (model(second) - model(first)).abs()[0, 0] > 0
    far = torch.stack(torch.meshgrid(*[
        torch.arange(size) for size in shape
    ], indexing="ij"))
    if mode == "circular":
        far = torch.minimum(far, torch.tensor(shape[0]) - far)
    assert torch.equal(moved, far.amax(0) <= near)
