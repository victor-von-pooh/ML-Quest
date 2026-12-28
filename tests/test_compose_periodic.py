"""
端がつながる格子のモデル (作用素学習) の書き方を確かめるテスト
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

FIELDS = {"array": [1, 64], "target": [1, 64]}
ROW = "G: モデル array -> target と同じ, 端がつながる"


def test_periodic_model_is_read() -> None:
    """
    「端がつながる」と書いたモデルは, 直す所が無い
    """
    reading = read_compose(ROW, "誤差: mean((G(array) - target)^2)", "",
                           data=FIELDS)

    assert reading.faults == []
    assert reading.networks["G"]["periodic"] is True


@pytest.mark.parametrize(("names", "data", "words"), [
    ("G: モデル array -> 1 x 32, 端がつながる", FIELDS,
     "格子の大きさをそろえて"),
    ("G: モデル array -> 64, 端がつながる", FIELDS, "チャンネルと格子"),
    ("G: モデル array -> 1 x 2, 端がつながる",
     {"array": [1, 2], "target": [1, 2]}, "どの軸も 4 以上"),
    ("G: モデル array -> 複素数 1 x 64, 端がつながる", FIELDS,
     "複素数は使えません"),
    ("G: モデル array -> target と同じ, 端がつながる\n"
     "H: モデル array -> target と同じ\n"
     "K: モデル array -> target と同じ, H を追う, 端がつながる", FIELDS,
     "端がつながる (K だけに書いてある)")
])
def test_periodic_faults(names: str, data: dict, words: str) -> None:
    """
    端がつながるモデルに使えない形は, 書き出す前に直す所を示す
    """
    term = "誤差: mean((G(array) - target)^2)"
    if "K:" in names:
        term += "\n手本: mean((H(array) - target)^2)\n近さ: mean(K(array)^2)"
    reading = read_compose(names, term, "", data=data)

    assert words in "".join(fault.sentence for fault in reading.faults)


@pytest.mark.parametrize("words", [
    "周期", "周期境界", "周期的な境界条件", "端が繋がる", "端がつながっている",
    "両端をつなげる", "トーラス", "Periodic boundary", "circular"
])
def test_other_words_are_led(words: str) -> None:
    """
    ほかの言い方で書いたら, 「端がつながる」に直した行を伝える. 写せば読める

    Parameters
    ----------
    words: str
        ほかの言い方

    Returns
    ----------
    None
    """
    term = "誤差: mean((G(array) - target)^2)"
    row = f"G: モデル array -> target と同じ, {words}, 幅 16"
    fault, = read_compose(row, term, "", data=FIELDS).faults
    assert f"「{words}」を読めません。格子の端が" in fault.message
    assert fault.example == row.replace(words, "端がつながる")

    reading = read_compose(fault.example, term, "", data=FIELDS)
    assert reading.faults == [] and reading.networks["G"]["periodic"] is True


@pytest.mark.parametrize("row", [
    "G: モデル array -> 周期の場 と同じ",
    "G: モデル array -> periodic 1 x 64",
    "G: モデル array -> 1 x 64, 端がつながらない"
])
def test_other_items_are_not_led(row: str) -> None:
    """
    名前や大きさのある項目と, つながらないと書いた行には, 案内を出さない

    Parameters
    ----------
    row: str
        モデルの行

    Returns
    ----------
    None
    """
    reading = read_compose(row, "誤差: mean(G(array)^2)", "",
                           data={**FIELDS, "周期の場": [1, 64]})
    assert not any("格子の端が反対の端に" in fault.sentence
                   for fault in reading.faults)
    assert all("periodic" not in item for item in reading.networks.values())


@pytest.mark.parametrize(("shape", "kind"), [
    ((64,), "波形"), ((16, 16), "画像")
])
def test_train_periodic_fields(
    shape: tuple, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    場の配列を入れて「端がつながる」と書くと, 端をつなぐ定義で学習が終わる.
    チャンネルの軸が無い 2 次元の配列も, 1 チャンネルの画像として読む
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    given = numbers.standard_normal((60, *shape)).astype("float32")
    if len(shape) == 1:
        given = given[:, None]
    path, project = tmp_path / "fields.npz", tmp_path / "project"
    np.savez(path, x=given, y=np.roll(given, 1, axis=-1))
    monkeypatch.setitem(FORMULAS, "fields", (
        ROW, "誤差: mean((G(array) - target)^2)", ""
    ))
    problem = composed("fields", path, tmp_path / "copies")
    make_project(problem, project)
    export_dataset(problem, project)

    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=2"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)

    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    spec = next((project / "outputs").glob("*/*/*/models/G.yaml"))
    text = spec.read_text("utf-8")
    assert "circular" in text
    assert f"{kind} 1 × {' × '.join(map(str, shape))}、端がつながる" in text
