"""
ロボットの実演の操作をまねる式では, 最後のエポックの重みを残す設定を書き出し, ほかの
式では書かないことと, 学習と再開の後に残る重みが, その設定のとおりになることを確認す
るテスト
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from composed import PART
from ml_quest import answer, make_project
from ml_quest.compose_imitated import action_names, keeps_last
from ml_quest.compose_role import compose_faults, read_composed
from ml_quest.questions import PAST
from test_compose_camera import pictured
from test_compose_motion import finished
from test_compose_past import imitated
from test_compose_rows import train
from test_compose_training import TRAINING

# 写真と状態から操作を出すモデルと, それを使う式
MODEL = "P: モデル image, state -> 4"
COPY = "まね: mse(P(image, state), action)"


def rewritten(problem: dict, names: str, terms: str, measures: str) -> dict:
    """
    問題の設定の式を書き替える関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: str
        式で使うもの
    terms: str
        小さくするものと, 守る条件
    measures: str
        結果の確認に使う値

    Returns
    ----------
    problem: dict
        問題の設定
    """
    for key, text in (("names", names), ("terms", terms),
                      ("measures", measures), ("uses", None)):
        problem = answer(problem, f"{PART}.compose.{key}", text or None)

    return problem


def written(problem: dict, project: Path) -> tuple[dict, str, str]:
    """
    書き出したプロジェクトの, 学習の設定と README を読む関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        プロジェクトを書く場所

    Returns
    ----------
    config: dict
        学習の設定
    text: str
        学習の設定のファイルの文
    readme: str
        README の文
    """
    make_project(finished(problem), project)
    text = (project / "configs" / "default" / "train.yaml").read_text(
        encoding="utf-8"
    )
    readme = (project / "README.md").read_text(encoding="utf-8")

    return yaml.safe_load(text), text, readme


@pytest.mark.parametrize(("cameras", "past"), [
    (("top",), None), (("top", "wrist"), 2), ((), 2)
])
def test_imitation_keeps_last_epoch(
    cameras: tuple, past: int, tmp_path: Path
) -> None:
    """
    実演の操作をまねる例は, カメラのある記録でも, 前の状態を渡す例でも, 最後のエ
    ポックを残す. 理由は, 設定の注釈と, 学習を起動する画面の説明と, README に出る
    """
    problem = imitated(tmp_path, cameras)
    if past:
        problem = answer(problem, PAST, past)
    config, text, readme = written(problem, tmp_path / "project")
    assert config["trainer"]["select_best"] is False
    assert config["hints"]["trainer"]["epochs"] == (
        "実演の操作をまねる学習なので、最後のエポックの重みを残します。検証の loss"
        " が最小のエポックより、続けて動かしたときの成功率が高いことが多いためで"
        "す。"
    )
    assert "ベストモデルを選ばずに, 最後のエポックの重みを残す" in (
        text.replace("\n  # ", "")
    )
    assert "- 残す重み: `trainer.select_best`" in readme
    assert max(map(len, text.split("\ncompose:")[0].splitlines())) < 80


def test_split_formulas_are_left_to_ml_found(tmp_path: Path) -> None:
    """
    動きのモデルも一緒に学ぶ例は, 式ごとに動かすものを分けていて, ML-Found がいつも
    最後のエポックを残すので, 何も書かない
    """
    config, text, readme = written(imitated(tmp_path), tmp_path / "project")
    assert all("moves" in term for term in config["compose"]["terms"].values())
    assert "select_best" not in text + readme and "hints" not in config


@pytest.mark.parametrize(("names", "terms", "measures", "last"), [
    (MODEL, COPY, "", True),
    (MODEL, "まね: mean(abs(action - state[:, :1] - P(image, state)))", "",
     True),
    # 操作に足した乱数を当てる式と, 操作と乱数の差を当てる式
    ("元 = noise(action)\nt = uniform_noise(state[:, :1])\n途中 = (1 - t) * 元 + "
     "t * action\nP: モデル 途中, t, state -> 4",
     "雑音を当てる: mse(P(途中, t, state), 元)", "", True),
    ("元 = noise(action)\nt = uniform_noise(state[:, :1])\n途中 = (1 - t) * 元 + "
     "t * action\nP: モデル 途中, t, state -> 4",
     "向き: mse(P(途中, t, state), action - 元)", "", True),
    # 次の状態を当てる式と, その差に操作を足した式
    ("先: state の次の行, episode ごと\nW: モデル state, action -> 2",
     "当てる: mse(W(state, action), 先 - state)", "", False),
    ("先: state の次の行, episode ごと\nW: モデル state, action -> 2",
     "当てる: mse(W(state, action), 先 - state - action[:, :2])", "", False),
    # 動いた後の状態から操作を当てる式と, 操作から操作を作り直す式
    ("先: state の次の行, episode ごと\nP: モデル state, 先 -> 4",
     "当てる: mse(P(state, 先), action)", "", False),
    ("E: モデル action -> 2\nD: モデル 2 -> 4",
     "作り直す: mse(D(E(action)), action)", "", False),
    # 使う人が選び方を書いた式と, ML-Found がいつも最後を残す式
    (MODEL, COPY, "差 (小さいほど良い、最良の時点を選ぶ): "
     "mae(P(image, state), action)", False),
    (MODEL, "まね (P だけ): mse(P(image, state), action)", "", False),
    (MODEL, f"{COPY}\n小さい: mean(P(image, state)^2) <= 1", "", False),
    ("Q: モデル image -> 1", "当てる: mse(Q(image), state[:, :1])", "", False)
])
def test_written_formulas_decide(
    names: str, terms: str, measures: str, last: bool, tmp_path: Path
) -> None:
    """
    例を書き替えると, 実演の操作に近づける式がある間だけ, 最後のエポックを残す
    """
    problem = rewritten(pictured(tmp_path), names, terms, measures)
    assert [text for _, text in compose_faults(problem)] == []
    assert "action" in action_names(problem)
    assert keeps_last(problem, read_composed(problem)) == last
    config, text, readme = written(problem, tmp_path / "project")
    assert ("select_best" in config["trainer"]) == last
    assert ("残す重み" in readme) == last
    assert ("最後のエポックの重みを残します" in json.dumps(
        config.get("hints", {}), ensure_ascii=False
    )) == last


def test_trained_weights_are_last(tmp_path: Path) -> None:
    """
    学習の後に残る重みと, 確認に使う値と, 推論パッケージは, 最後のエポックのものに
    なり, エポックを足して再開した後も同じ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    torch = pytest.importorskip("torch")
    found = pytest.importorskip("ml_found")
    problem = finished(pictured(tmp_path))
    train(problem, tmp_path, "trainer.epochs=3")
    project = tmp_path / "project"
    first = next((project / "outputs").glob("*/*/*"))
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=5",
         f"trainer.resume_from={first / 'last.pt'}",
         "trainer.resume_scheduler=config"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    second, = {*(project / "outputs").glob("*/*/*")} - {first}
    for run, epoch in ((first, 3), (second, 5)):
        status = json.loads((run / "run.json").read_text(encoding="utf-8"))
        assert status["select_best"] is False
        assert (status["best_epoch"], status["final_weights"]) == (
            None, "last"
        )
        assert not (run / "best.pt").exists()
        measures = {item["name"]: item for item
                    in found.load_evaluations(str(run))}["measures"]
        assert measures["epoch"] == epoch
        kept, last = (torch.load(run / name, map_location="cpu",
                                 weights_only=False)
                      for name in ("inference/1/final_model.pt", "last.pt"))
        assert last["epoch"] == epoch
        weights = {name: value for name, value in kept.items()
                   if name.startswith("models.")}
        assert weights and all(torch.equal(value, last["model"][
            name.replace("models.", "networks.", 1)
        ]) for name, value in weights.items())
