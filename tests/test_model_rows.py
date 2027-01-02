"""
式で使うモデルの行 (幅や層の数) を変えると, 手で直していない定義だけを新しい大きさで
書き直すことを確認するテスト
"""
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from ml_quest import attach_data, make_project, new_problem
from ml_quest.compose_definitions import AUTO_MARK, is_auto
from ml_quest.problem import set_value
from shared import TRAINING, export_dataset

# データを使わない問題の, 変える前の答え
FREE = {
    "names": "t: 0..2\nu: モデル t -> 1, 幅 16",
    "terms": "差: mse(u(t), exp(-t))", "measures": "", "uses": "",
    "what": "時刻ごとの値"
}

# 表のデータを使う問題の, 変える前の答え
TABLE = {
    "names": "f: モデル x -> 1, 幅 16\n予測 = f(x)",
    "terms": "差: mse(予測, y)", "measures": "",
    "uses": "y の値 (y と並べる): 予測", "what": "y の値"
}


def composed_problem(answers: dict[str, str]) -> dict:
    """
    式で組み立てる問題を作る関数

    Parameters
    ----------
    answers: dict[str, str]
        4 つの欄の答えと, 説明の答え

    Returns
    ----------
    problem: dict
        問題の設定 (データは入れていない)
    """
    problem = new_problem("値")
    set_value(problem, "ml.use", True)
    for key, value in (
        ("keeps", ["model"]), ("role", "compose"), ("what", answers["what"]),
        *((f"compose.{name}", answers[name])
          for name in ("names", "terms", "measures", "uses"))
    ):
        set_value(problem, f"ml.parts.0.{key}", value)

    return problem


def widths(place: Path) -> set[int]:
    """
    定義に書いてある層の幅を返す関数

    Parameters
    ----------
    place: Path
        定義の場所

    Returns
    ----------
    found: set[int]
        16 と 32 のうち, 定義の値にあるもの
    """
    waiting = [yaml.safe_load(place.read_text(encoding="utf-8"))]
    found = set()
    while waiting:
        value = waiting.pop()
        if isinstance(value, dict):
            waiting += value.values()
        elif isinstance(value, list):
            waiting += value
        elif isinstance(value, int) and value in (16, 32):
            found.add(value)

    return found


# 定義を読んでから組み立てるまでの間に, 別の学習が同じ定義を書き直した学習
CROSSED = """
import shutil
import sys

import train

checked = train.validate


def crossed(spec):
    shutil.copy("other.yaml", "models/u.yaml")
    return checked(spec)


train.validate = crossed
sys.argv = ["train.py", "experiment.device=cpu", "trainer.epochs=1"]
train.main()
"""


def write_free(project: Path, width: int = 16, turns: str = "") -> Path:
    """
    データを使わない問題を書き出す関数

    Parameters
    ----------
    project: Path
        書き出す場所
    width: int = 16
        モデルの幅
    turns: str = ""
        時刻の範囲の後ろに足す文 (値が上下する回数)

    Returns
    ----------
    place: Path
        モデルの定義の場所
    """
    names = FREE["names"].replace("幅 16", f"幅 {width}").replace(
        "0..2", f"0..2{turns}"
    )
    make_project(composed_problem({**FREE, "names": names}), project,
                 overwrite=True, accept_errors=True)

    return project / "models" / "u.yaml"


def test_changed_width(tmp_path: Path) -> None:
    """
    モデルの幅を変えて書き出し直すと, 手で直していない定義が新しい幅になり, 変え
    ずに書き出し直すと中身が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_modelcontrol")
    place = write_free(tmp_path)
    assert widths(place) == {16}
    assert is_auto(place.read_text("utf-8"))

    before = place.read_bytes()
    write_free(tmp_path)
    assert place.read_bytes() == before

    write_free(tmp_path, 32)
    assert widths(place) == {32}
    assert is_auto(place.read_text("utf-8"))


def test_added_cycles(tmp_path: Path) -> None:
    """
    座標の範囲の中で値が上下する回数を問題に足して書き出し直すと, 定義にも入ること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_modelcontrol")
    before = write_free(tmp_path).read_text(encoding="utf-8")
    place = write_free(tmp_path, turns=", 20 回上下")
    assert place.read_text(encoding="utf-8") != before
    assert is_auto(place.read_text("utf-8"))


@pytest.mark.parametrize("marked", [True, False])
def test_kept_by_hand(tmp_path: Path, marked: bool) -> None:
    """
    手で直した定義と, 印の無い定義 (印を付ける前の版が書いたものも含む) は, モデル
    の幅を変えて書き出し直しても残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    marked: bool
        1 行目の印を残したまま中身を直すか (偽なら, 中身を直さずに印だけ消す)

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_modelcontrol")
    place = write_free(tmp_path)
    mark, _, text = place.read_text(encoding="utf-8").partition("\n")
    assert mark.startswith(AUTO_MARK)
    own = f"{mark}\n{text}# 直した\n" if marked else text
    place.write_text(own, encoding="utf-8")
    assert not is_auto(place.read_text("utf-8"))

    write_free(tmp_path, 32)
    assert place.read_text(encoding="utf-8") == own


def test_renamed_back(tmp_path: Path) -> None:
    """
    モデルの名前を変えて書き出し, 元の名前に戻して幅を変えると, 残っていた前の定義
    を新しい幅で書き直すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_modelcontrol")
    place = write_free(tmp_path)
    renamed = {**FREE, "names": FREE["names"].replace("u:", "v:"),
               "terms": FREE["terms"].replace("u(t)", "v(t)")}
    make_project(composed_problem(renamed), tmp_path, overwrite=True,
                 accept_errors=True)
    assert widths(place) == {16}

    write_free(tmp_path, 32)
    assert widths(place) == {32}


def train_table(project: Path, *changes: str) -> None:
    """
    書き出した学習のコードを, 1 エポックだけ動かす関数

    Parameters
    ----------
    project: Path
        書き出した場所
    *changes: str
        上書きする config の項目

    Returns
    ----------
    None
    """
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=1", *changes],
        cwd=project, capture_output=True, text=True, timeout=300
    )
    assert ended.returncode == 0, ended.stderr[-3000:]


def test_trained_width(tmp_path: Path) -> None:
    """
    モデルの大きさがデータで決まる問題で, 学習のコードも定義に印を付け, 幅を変えると
    新しい幅のモデルを学習することを確かめる関数 (問題で変えて書き出し直したとき
    と, config の値だけを変えたとき)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    pd = pytest.importorskip("pandas")
    values = [number / 50 for number in range(50)]
    source = tmp_path / "values.csv"
    pd.DataFrame({
        "x": values, "y": [2 * value for value in values]
    }).to_csv(source, index=False)
    project = tmp_path / "project"
    place = project / "models" / "f.yaml"
    problems = {width: attach_data(
        composed_problem({**TABLE, "names": TABLE["names"].replace(
            "幅 16", f"幅 {width}"
        )}), str(source), copy_to=str(tmp_path / f"copies-{width}")
    ) for width in (16, 32)}

    # 書き出すときには形が決まらず, 学習のコードが書く
    make_project(problems[16], project, accept_errors=True)
    export_dataset(problems[16], project)
    assert not place.exists()
    train_table(project)
    assert widths(place) == {16}
    assert is_auto(place.read_text("utf-8"))

    # 行が同じなら, 書き出し直しても, 学習し直しても触らない
    before = place.read_bytes()
    make_project(problems[16], project, overwrite=True, accept_errors=True)
    assert place.read_bytes() == before
    train_table(project)
    assert place.read_bytes() == before

    # 問題で変えて書き出し直すと, 前の定義を消して, 次の学習で書く
    make_project(problems[32], project, overwrite=True, accept_errors=True)
    assert not place.exists()
    train_table(project)
    assert widths(place) == {32}

    # config の値だけを変えても, 次の学習で書き直す
    train_table(project, "networks.f.width=16")
    assert widths(place) == {16}
    assert is_auto(place.read_text("utf-8"))

    # 問題と違う幅で試した後に書き出し直すと, 問題に書いた幅に戻る
    make_project(problems[32], project, overwrite=True, accept_errors=True)
    train_table(project)
    assert widths(place) == {32}

    # 手で直した定義は, config の値を変えても残す
    own = place.read_text(encoding="utf-8") + "# 直した\n"
    place.write_text(own, encoding="utf-8")
    train_table(project, "networks.f.width=16")
    assert place.read_text(encoding="utf-8") == own


def test_crossed_trainings(tmp_path: Path) -> None:
    """
    幅の違う別の学習が同時に動いて定義を書き直しても, config の幅のモデルを学習し,
    実験にも学習した定義を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    other = write_free(tmp_path / "other", 32).read_bytes()
    project = tmp_path / "project"
    place = write_free(project)
    (project / "other.yaml").write_bytes(other)
    ended = subprocess.run(
        [sys.executable, "-c", CROSSED], cwd=project, capture_output=True,
        text=True, timeout=300
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    assert widths(place) == {32}

    # 重みの大きさは, 幅 16 の層のものだけ
    [weights] = (project / "outputs").rglob("final_model.pt")
    sizes, waiting = set(), [torch.load(weights, map_location="cpu")]
    while waiting:
        value = waiting.pop()
        if isinstance(value, dict):
            waiting += value.values()
        elif isinstance(value, torch.Tensor):
            sizes.update(value.shape)
    assert 16 in sizes and 32 not in sizes
    [kept] = (project / "outputs").rglob("models/u.yaml")
    assert widths(kept) == {16}


def test_told_rule(tmp_path: Path) -> None:
    """
    config の説明が, 自分で組み立てるモデルと学習済みのモデルで, 定義を書き直す決
    まりを書き分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    tuned = {
        **FREE, "names": "qa: 文 question に続けて answer\n"
        "policy: 学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8",
        "terms": "続き: ce(policy(qa, qa_mask), qa_labels)"
    }
    problem = composed_problem(tuned)
    for key, value in (
        ("data.source", "/data/values.csv"), ("data.loader", "csv"),
        ("information.columns", ["question", "answer"])
    ):
        set_value(problem, key, value)
    told = []
    for name, found in (("own", composed_problem(FREE)), ("tuned", problem)):
        make_project(found, tmp_path / name, accept_errors=True)
        told.append((
            tmp_path / name / "configs" / "default" / "train.yaml"
        ).read_text(encoding="utf-8"))
    words = ("ここを変えると, 次の学習で定義を書き直す",
             "ここを変えても定義を書き直さない")
    assert [[word in text for word in words] for text in told] == [
        [True, False], [False, True]
    ]
