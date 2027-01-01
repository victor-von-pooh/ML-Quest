import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml

from ml_quest import (
    answer, check, example_problem, make_project, project_error,
    questions, recipe_from
)
from ml_quest.policy_skeleton import SAMPLE_MOTION, fallback_value

# 役割の場所
PART = "ml.parts.0"

# 学習と方策パッケージまで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found", "ml_modelcontrol", "gymnasium")

# 骨組みを書き換えずに短く学ぶ config の差分 (少ないエピソードと歩数)
SHORT = ["trainer.epochs=2", "rollout.episodes=4", "rollout.batch_episodes=2",
         "evaluation.episodes=2", "evaluation.guarded_episodes=2",
         "env.max_episode_steps=30"]

# 方策の守りの答え (行動の範囲と止める条件は環境ごと)
GUARDS = [("policy.fallback", "action"), ("policy.fallback_action", "0"),
          ("policy.approver", "設備の責任者")]

# 環境ごとの行動の範囲と止める条件の答え (CartPole は観測 4 と行動 2,
# Pendulum は観測 3 と連続の行動 1, 自作の環境のテンプレートは観測 2 と行動 3)
LIMITS = {
    "CartPole-v1": ("# 左右に押すだけ\n選んでよい行動の番号: 0, 1",
                    "# 台車が中心から 2 m を出たら\n"
                    "観測の下限: -2, , ,\n"
                    "観測の上限: 2, , ,"),
    "Pendulum-v1": ("# 押す力は 2 まで\n行動の下限: -2\n行動の上限: 2",
                    "# 速さが 8 を超えたら\n"
                    "観測の下限: , , -8\n"
                    "観測の上限: , , 8"),
    None: ("# 左右に押すか止まるだけ\n選んでよい行動の番号: 0, 1, 2",
           "# 台車が中心から 2 m を出たら\n観測の下限: -2,\n"
           "観測の上限: 2,"),
}


def policy_problem(env_id: str = None, metric: str = "reward") -> dict:
    """
    見本の課題から, 強化学習の問題の設定を作る関数

    Parameters
    ----------
    env_id: str = None
        Gymnasium の環境の登録名 (None なら答えない)
    metric: str = "reward"
        最良を選ぶ指標 (方策の既定の reward か, 古い設定の loss)

    Returns
    ----------
    problem: dict
        効果の見積もりで方策, シミュレータで集める問題の設定
    """
    # 1 から 4 と 9, 10 は見本のまま, 役割は作り直し
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"] = [{}]
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    for key, value in [("role", "effect"), ("unit", "row"),
                       ("output", "effect"), ("target.source", "feedback"),
                       ("method", "scratch"), ("what", "押す向きを選ぶ方策"),
                       ("baseline", "人の操作"),
                       ("evaluation.metric", metric),
                       ("autonomous", True), ("collect", "simulator"),
                       ("simulator", "other"), *GUARDS]:
        problem = answer(problem, f"{PART}.{key}", value)
    limits, stop = LIMITS.get(env_id, LIMITS[None])
    problem = answer(problem, f"{PART}.policy.action_limits", limits)
    problem = answer(problem, f"{PART}.policy.stop", stop)
    if env_id is not None:
        problem = answer(problem, f"{PART}.env_id", env_id)

    return problem


def rewrite_env(project: Path) -> None:
    """
    見本の環境 (env.py) の動きを, この課題の動きに書き換える関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    # 見本の動きの式はコメントに残す (残しても見本とみなさない)
    path = project / "env.py"
    text = path.read_text(encoding="utf-8")
    assert text.count(SAMPLE_MOTION) == 1
    path.write_text(text.replace(
        SAMPLE_MOTION, f"# {SAMPLE_MOTION}\n        "
        "self.velocity = 0.8 * self.velocity + 0.1 * self.push(action)"
    ), encoding="utf-8")


def train(project: Path, *overrides: str) -> Path:
    """
    書き出した学習のスクリプトを, 別のプロセスで短く動かす関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    *overrides: str
        短くする差分に足す config の差分

    Returns
    ----------
    run: Path
        実験のディレクトリ
    """
    # config の差分だけを渡す
    done = subprocess.run([sys.executable, "train.py", *SHORT, *overrides],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/train.log"))
    assert len(runs) == 1
    run = runs[0].parent

    return run


def test_policy_project(tmp_path: Path) -> None:
    """
    環境の登録名を答えた方策の問題の設定から, Gymnasium の環境で学ぶ
    テンプレートを書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # エラーが無く, 書き出せる. 自作の環境のテンプレートは書かない
    problem = policy_problem("CartPole-v1")
    assert [item for item in check(problem) if item["level"] == "error"] == []
    assert project_error(problem) is None
    project = tmp_path / "project"
    written = make_project(problem, project)
    assert set(written) == {
        "problem.yaml", "README.md", "configs/default/train.yaml",
        "configs/experiment/train.yaml", "train.py", "model.py",
        "environment_copy.py",
    }
    for name in ("train.py", "model.py", "environment_copy.py"):
        ast.parse((project / name).read_text(encoding="utf-8"))
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'APPROVER = "設備の責任者"' in script

    # config: 要る機能, 監視, 環境, 違反の信号, 守り
    config = yaml.safe_load((project / "configs" / "default" / "train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["requires"] == ["rl", "modelcontrol"]
    assert config["model"]["spec"] == "models/policy.yaml"
    assert not (project / "models" / "policy.yaml").exists()
    assert config["model"]["placeholder"] is True
    assert config["experiment"]["name"] == "CartPole-v1_policy"
    assert (config["trainer"]["monitor"], config["trainer"]["mode"]) == (
        "valid/reward", "max"
    )
    assert config["trainer"]["monitor_tiebreak"] == "train/reward"
    assert config["env"]["id"] == "CartPole-v1"
    assert "try_sample" not in config["env"]
    assert config["algorithm"] == "auto"
    assert config["safety_key"] == "cost"
    assert config["guards"] == {
        "action_low": None, "action_high": None, "allowed_actions": [0, 1],
        "observation_low": [-2, None, None, None],
        "observation_high": [2, None, None, None],
        "fallback": "action", "fallback_action": 0,
    }
    text = (project / "configs" / "default" / "train.yaml").read_text(
        encoding="utf-8"
    )
    assert "行動の範囲 (問題): 左右に押すだけ (選んでよい行動の番号: 0, 1)" in text
    assert "止める条件 (問題): 台車が中心から 2 m" in text
    assert "TODO" not in text.split("guards:")[1].split("fallback:")[0]

    # README: 環境, 守り, 方策パッケージ
    readme = (project / "README.md").read_text(encoding="utf-8")
    for words in ("`CartPole-v1`", "設備の責任者", "policy/",
                  "`valid/reward` (評価のエピソードの報酬の和の平均. 大きい",
                  "guarded_episodes", "データの分析の段階は無い",
                  "ML-ModelControl (`modelcontrol`)",
                  "全結合と Tanh を 2 段と, 行動の数の全結合",
                  "既にある定義は書き直さない"):
        assert words in readme, words
    assert "env.py" not in readme


def test_policy_loss_metric(tmp_path: Path) -> None:
    """
    指標に loss を選んだ古い方策の問題の設定も, 選択肢が強化学習の
    言葉で, 今まで通り valid/loss を min で監視するテンプレートを書き出せること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 指標の選択肢の loss は強化学習の言葉で 1 つ (方策でなければ loss)
    problem = policy_problem("CartPole-v1", metric="loss")
    for value, words in ((True, "loss (評価のエピソードの報酬の和の平均"
                                "の符号を反転した値"),
                         (False, "loss (検証用の分割")):
        items = {item["id"]: item for item in questions(
            answer(problem, f"{PART}.autonomous", value)
        )}
        labels = [choice["label"] for choice
                  in items[f"{PART}.evaluation.metric"]["choices"]
                  if choice["value"] == "loss"]
        assert len(labels) == 1 and labels[0].startswith(words), labels

    # エラーが無く, 監視と README の説明が loss の向き
    assert [item for item in check(problem) if item["level"] == "error"] == []
    assert project_error(problem) is None
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs" / "default" / "train.yaml")
                            .read_text(encoding="utf-8"))
    assert (config["trainer"]["monitor"], config["trainer"]["mode"]) == (
        "valid/loss", "min"
    )
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "`valid/loss` (評価のエピソードの報酬の和の平均の符号" in readme


def test_policy_env_template(tmp_path: Path) -> None:
    """
    環境の登録名を答えない方策では, 自作の環境のテンプレートを書き出すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # テンプレートの env.py に違反の信号の名前を書く. 決めた行動が番号でも値でも
    # ない文なら, 止める動きにして答えの文を添える
    problem = answer(policy_problem(), f"{PART}.policy.safety_key", "unsafe")
    problem = answer(problem, f"{PART}.policy.fallback_action", "止める")
    project = tmp_path / "project"
    written = make_project(problem, project)
    assert "env.py" in written
    env = (project / "env.py").read_text(encoding="utf-8")
    ast.parse(env)
    assert 'SAFETY_KEY = "unsafe"' in env and "class ProjectEnv" in env
    config = yaml.safe_load((project / "configs" / "default" / "train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["env"]["id"] is None
    assert config["experiment"]["name"] == "env_policy"
    assert config["safety_key"] == "unsafe"

    # 成功を知らせる名前は env.py と config で同じ
    assert config["success_key"] == "is_success"
    assert 'SUCCESS_KEY = "is_success"' in env
    assert config["guards"]["fallback_action"] is None
    assert config["guards"]["fallback"] == "stop"
    text = (project / "configs" / "default" / "train.yaml").read_text(
        encoding="utf-8"
    )
    assert "決めた行動 (問題): 止める" in text
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "env.py" in readme and "ProjectEnv" in readme

    # 見本のままでは学習が始まらないことを, README と config に書く
    assert ("見本の速さの式が残っていると, `python train.py` は学習を始めずに"
            "止まる") in readme
    assert "見本の速さの式が残っていると, 学習は始まらない" in text
    assert config["env"]["try_sample"] is False
    assert env.count(SAMPLE_MOTION) == 1
    assert "答えの決めた行動「止める」は番号でも値でもなく" in readme


def test_policy_errors(tmp_path: Path) -> None:
    """
    方策のテンプレートを書き出せない場合が make_project と同じ文になり, レシピの
    下書きが無いことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 今ある記録から集める, 指標が qini, 方策でない効果の見積もり
    logged = answer(policy_problem(), f"{PART}.collect", "log")
    qini = answer(policy_problem(), f"{PART}.evaluation.metric", "qini")
    uplift = answer(policy_problem(metric="loss"), f"{PART}.autonomous",
                    False)
    # 方策に Qini 係数は合わないので, 確認の error の文で止まる. 文は
    # 方策と答えたことと, 選び直す指標を書く
    unfit = ("指標「Qini 係数」は方策の問題に合いません。「機械学習が続けて"
             "自分で行動を選びますか (方策)」に「はい」と答えたので、最良"
             "を選ぶ指標を「報酬」か「loss」に選び直してください")
    assert unfit in project_error(qini)
    for problem, words in ((logged, "今ある記録"), (qini, "Qini"),
                           (uplift, "まだ扱えません")):
        message = project_error(problem)
        assert message is not None and words in message, message
        with pytest.raises(ValueError) as raised:
            make_project(problem, tmp_path / "project")
        assert str(raised.value) == message
    assert not (tmp_path / "project").exists()

    # 環境とやり取りして集めるので, データの分析の段階 (レシピ) は無い
    with pytest.raises(ValueError, match="データの分析の段階"):
        recipe_from(policy_problem())


def test_policy_approver_lines(tmp_path: Path) -> None:
    """
    改行のある承認する人と守りの文が, config の YAML を崩さないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 改行の後に YAML の行に見える文
    problem = answer(policy_problem(), f"{PART}.policy.approver",
                     "設備の\nfallback: stop\n責任者")
    problem = answer(problem, f"{PART}.policy.stop",
                     "# 2 m を出たら\n# guards: null\n観測の下限: -2, "
                     "null\n観測の上限: 2,")
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs" / "default" / "train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["guards"]["fallback"] == "action"
    assert isinstance(config["guards"], dict)
    assert "fallback" not in config
    script = (project / "train.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert 'APPROVER = "設備の fallback: stop 責任者"' in script

    # README の箇条も 1 行のまま
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "設備の fallback: stop 責任者 が決める" in readme
    assert "\nfallback: stop" not in readme and "\nguards: null" not in readme


def test_policy_config_errors(tmp_path: Path) -> None:
    """
    学習の方法の名前, 空間に合わない守り, 空の定義の場所のエラーが, 出力
    先を作る前に止まることを確かめる関数 (ML-Found と Gymnasium が無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 知らない方法, 行動の数を超える選んでよい行動, 定義の場所が空
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem("CartPole-v1"), project)
    for override, words in (("algorithm=ppo", "知らない方法"),
                            ("guards.allowed_actions=[0,5]",
                             "config の guards を直してください"),
                            ("model.spec=null",
                             "model.spec に定義の場所を書いてください")):
        done = subprocess.run([sys.executable, "train.py", override],
                              cwd=project, capture_output=True, text=True,
                              timeout=600)
        assert done.returncode == 1, override
        assert words in done.stdout, done.stdout
        assert "Traceback" not in done.stderr, done.stderr[-2000:]
    assert not (project / "outputs").exists()


def test_policy_definition_errors(tmp_path: Path) -> None:
    """
    方策の頭の定義のエラー (ノードと出力が無い, 出力が 2 つ, 行動の数と違う,
    観測を入れられない) が, 出力先を作る前に止まることを確かめる関数 (ML-Found, ML-ModelControl,
    Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # CartPole は観測 4, 行動 2
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem("CartPole-v1"), project)
    (project / "models").mkdir(exist_ok=True)
    linear = {"unit": "nn.Linear", "inputs": "x",
              "params": {"in_features": 4, "out_features": 3}}
    cases = (
        ({"inputs": {"x": {"shape": [1, 4]}}, "nodes": {}},
         "outputs に 1 つ以上の出力を書いてください"),
        ({"inputs": {"x": {"shape": [1, 4]}}, "nodes": {"fc": linear},
          "outputs": {"a": "fc", "b": "fc"}}, "1 つずつ"),
        ({"inputs": {"x": {"shape": [1, 4]}}, "nodes": {"fc": linear},
          "outputs": {"a": "fc"}}, "行動の数 2"),
        ({"inputs": {"x": {"shape": [1, 4]}},
          "nodes": {"fc": {**linear, "params": {"in_features": 5,
                                                 "out_features": 2}}},
          "outputs": {"a": "fc"}}, "入力の形を (1, 4) に"),
    )
    for definition, words in cases:
        (project / "models" / "policy.yaml").write_text(
            yaml.safe_dump(definition), encoding="utf-8"
        )
        done = subprocess.run([sys.executable, "train.py"], cwd=project,
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 1, done.stderr[-2000:]
        assert "定義にエラーがあります" in done.stdout, done.stdout
        assert "「次にすること」の 3" in done.stdout
        assert words in done.stdout, done.stdout
        assert "Traceback" not in done.stderr
    assert not (project / "outputs").exists()


# 扱えない空間の自作の環境 ({observation} と {action} に空間の式)
SPACE_ENV = """
import gymnasium
from gymnasium import spaces
import numpy as np


class ProjectEnv(gymnasium.Env):
    def __init__(self):
        super(ProjectEnv, self).__init__()
        self.observation_space = {observation}
        self.action_space = {action}
"""

# 扱える観測と, 扱えない行動の空間と, 扱えない観測の空間
BOX = "spaces.Box(-1.0, 1.0, (2,), np.float32)"
SPACES = {
    "dict": (BOX, 'spaces.Dict({"a": spaces.Discrete(2)})'),
    "scalar_box": (BOX, "spaces.Box(-1.0, 1.0, (), np.float32)"),
    "box_2d": (BOX, "spaces.Box(-1.0, 1.0, (2, 2), np.float32)"),
    "discrete_start": (BOX, "spaces.Discrete(3, start=1)"),
    "image_obs": ("spaces.Box(0, 255, (3, 8, 8), np.uint8)",
                  "spaces.Discrete(2)"),
    "tuple_obs": ("spaces.Tuple((spaces.Discrete(2), spaces.Discrete(3)))",
                  "spaces.Discrete(2)"),
}


@pytest.mark.parametrize("env_id", ["FrozenLake-v1", *SPACES])
def test_policy_space_errors(tmp_path: Path, env_id: str) -> None:
    """
    扱えない観測の空間 (Discrete) と行動の空間 (Dict) が, 出力先を作る前
    に「環境の空間を扱えません」で止まることを確かめる関数 (ML-Found と
    Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    env_id: str
        観測が Discrete の環境の登録名か, 自作の環境の空間の組の名前
        (SPACES)

    Returns
    ----------
    None
    """
    # 書き出して, 自作の環境は Dict の行動の空間に書き換える
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem(None if env_id in SPACES else env_id),
                 project)
    if env_id in SPACES:
        observation, action = SPACES[env_id]
        (project / "env.py").write_text(
            SPACE_ENV.replace("{observation}", observation)
            .replace("{action}", action), encoding="utf-8"
        )
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 1, done.stderr[-2000:]
    assert "環境の空間を扱えません" in done.stdout, done.stdout
    assert "guards" not in done.stdout and "形 None" not in done.stdout
    assert "Traceback" not in done.stderr
    assert not (project / "outputs").exists()


def test_policy_guards_numbers(tmp_path: Path) -> None:
    """
    守りに数を書くと, 守り付きの評価で clipped と fallback が数えられ,
    推論パッケージに守りを数にした目印が残ることを確かめる関数 (PyTorch, ML-Found,
    Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 問題の設定で, 選んでよい行動を 0 だけ, 棒の角度を狭く答える (外れ
    # たら決めた行動 0)
    for name in TRAINING:
        pytest.importorskip(name)
    problem = answer(policy_problem("CartPole-v1"),
                     f"{PART}.policy.action_limits", "選んでよい行動の番号: 0")
    problem = answer(problem, f"{PART}.policy.stop",
                     "観測の下限: , , -0.01,\n"
                     "観測の上限: , , 0.01,")
    project = tmp_path / "project"
    make_project(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", *SHORT], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/policy")).parent
    spec = json.loads((run / "policy" / "policy.json")
                      .read_text(encoding="utf-8"))
    assert spec["metadata"]["guards_set"] is True
    assert spec["guards"]["allowed_actions"] == [0]
    table = json.loads((run / "evaluations" / "guarded_episodes.json")
                       .read_text(encoding="utf-8"))
    assert sum(row["clipped"] + row["fallback"]
               for row in table["rows"]) > 0
    assert "数で書いていない" not in table["description"]
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "数で書いていない" not in log


def test_policy_guards_removed(tmp_path: Path) -> None:
    """
    config を手で直して守りの数を消すと, 止めずに学び, 守りを数にしていない
    目印と通知が残ることを確かめる関数 (PyTorch, ML-Found, Gymnasium が
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 範囲の項目を全て null にする差分
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem("CartPole-v1"), project)
    removed = [f"guards.{key}=null" for key in (
        "action_low", "action_high", "allowed_actions", "observation_low",
        "observation_high"
    )]
    done = subprocess.run(
        [sys.executable, "train.py", *SHORT, *removed], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/policy")).parent
    spec = json.loads((run / "policy" / "policy.json")
                      .read_text(encoding="utf-8"))
    assert spec["metadata"]["guards_set"] is False
    table = json.loads((run / "evaluations" / "guarded_episodes.json")
                       .read_text(encoding="utf-8"))
    assert "数で書いていない" in table["description"]
    assert "  " not in table["description"]
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "数で書いていない" in log


def test_fallback_value() -> None:
    """
    決めた行動の答えを config の数か数の並びにすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 数, 数の文, 区切りの数の文, 読めない文
    assert fallback_value(1) == 1
    assert fallback_value("0") == 0
    assert fallback_value("0.5, -1") == [0.5, -1]
    assert fallback_value([0, 1.5]) == [0, 1.5]
    for value in ("止める", None, True, "nan", "1,", ["a"]):
        assert fallback_value(value) is None, value


def test_env_reports_success(tmp_path: Path) -> None:
    """
    見本の環境は成功の条件を決めるまで成功を知らせず, 決めれば最後の歩の
    info で知らせることを確かめる関数 (Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("gymnasium")
    project = tmp_path / "project"
    make_project(policy_problem(), project)
    text = (project / "env.py").read_text(encoding="utf-8")
    assert text.count("success = None") == 1
    for code, told in [
        (text, [False]),
        (text.replace("success = None", "success = self.position < 9.0"),
         [True, True])
    ]:
        space = {}
        exec(compile(code, "env.py", "exec"), space)
        env = space["ProjectEnv"]()
        env.reset(seed=0)
        info = env.step(1)[4]
        found = ["is_success" in info]
        if found[0]:
            found.append(info["is_success"])
        assert found == told


@pytest.mark.parametrize("env_id", ["CartPole-v1", "Pendulum-v1", None])
def test_policy_training(tmp_path: Path, env_id: str) -> None:
    """
    登録名を答えた環境か, 書き換えた自作の環境で方策を学び, 守りと一緒に
    書き出した方策パッケージを守り付きで確かめることを確かめる関数
    (PyTorch, ML-Found, Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    env_id: str
        Gymnasium の環境の登録名 (None は動きを書き換えた自作の環境)

    Returns
    ----------
    None
    """
    # 書き出しと学習 (連続の行動の Pendulum は決めた行動を 0 の行動に)
    for name in TRAINING:
        pytest.importorskip(name)
    problem = policy_problem(env_id)
    if env_id == "Pendulum-v1":
        problem = answer(problem, f"{PART}.policy.fallback_action", None)
    project = tmp_path / "project"
    make_project(problem, project)
    if env_id is None:
        rewrite_env(project)
    run = train(project)

    # 評価の報酬 (valid/reward) を大きいほど良い向きで監視し, 記録する
    status = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert (status["monitor"], status["mode"]) == ("valid/reward", "max")
    header = (run / "history.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "valid/reward" in header.split(",")

    # 環境が成功を知らせなければ, 成功の割合は出さない
    assert "valid/success" not in header.split(",")

    # 環境のコピー. 登録名の環境は, 名前とバージョンだけを残す
    copied = json.loads((run / "environment" / "environment.json")
                        .read_text(encoding="utf-8"))
    assert copied["env_id"] == env_id and copied["left_out"] == []
    assert copied["packages"]["gymnasium"]
    names = [item["path"] for item in copied["files"]]
    assert names == ([] if env_id else ["env.py", "model.py"])

    # 何の実験か (環境の報酬)
    task = yaml.safe_load((run / "task.yaml").read_text(encoding="utf-8"))
    assert (task["role"], task["output"]) == ("effect", "action")
    assert task["target"]["kind"] == "reward"
    assert task["target"]["origin"]["type"] == "environment"
    assert task["target"]["origin"]["name"] == (env_id or "env:ProjectEnv")

    # 方策パッケージ: 守り, 組み立て方, 学習の方法
    spec = json.loads((run / "policy" / "policy.json")
                      .read_text(encoding="utf-8"))
    assert spec["guards"]["fallback"]["kind"] == "action"
    metadata = spec["metadata"]
    assert metadata["model"] == {"spec": "model.yaml"}
    assert metadata["approver"] == "設備の責任者"
    assert metadata["env_id"] == env_id
    assert ("entry_point" in metadata) == (env_id is None)
    assert metadata["guards_set"] is True
    limits, stop = LIMITS[env_id]
    assert metadata["guards_text"] == {"action_limits": limits, "stop": stop}
    assert metadata["algorithm"] == (
        "actor_critic" if env_id == "Pendulum-v1" else "reinforce"
    )
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "安全上の制約を付けた評価" in log and "数で書いていない" not in log
    assert "方策が出すもの: 押す向きを選ぶ方策" in log
    assert "予測すること" not in log

    # 守る指標の表 (守りを当てたエピソード)
    table = json.loads((run / "evaluations" / "guarded_episodes.json")
                       .read_text(encoding="utf-8"))
    assert table["guard"] is True and table["split"] == "environment"
    assert "数で書いていない" not in table["description"]
    assert "  " not in table["description"]
    assert table["better"] == {"fallback": "lower", "stop": "lower",
                               "handover": "lower"}
    assert len(table["rows"]) == 2
    assert {"reward", "length", "end", "ok", "fallback"} <= set(
        table["rows"][0]
    )

    # 既定の定義をプロジェクトに書き, 推論パッケージには実験に写した定義を写す
    definition = (project / "models" / "policy.yaml").read_bytes()
    assert (run / "model_spec.yaml").read_bytes() == definition
    assert (run / "policy" / "model.yaml").read_bytes() == definition

    # ML-Inference がモデルを渡さずに定義から組み立て, ML-Found と同じ守り
    # の行動を返す (方策の頭の重みだけなので余る重みは無い)
    ml_inference = pytest.importorskip("ml_inference")
    from ml_found.rl import load_policy
    from ml_modelcontrol import build_model
    read = ml_inference.read_policy_spec(run / "policy")
    assert read["metadata"]["model"]["spec"] == "model.yaml"
    inferred = ml_inference.load_policy(run / "policy")
    assert inferred.unused_keys == []
    found = load_policy(run / "policy", build_model(
        run / "policy" / "model.yaml", seed=0, load_weights=False
    ))
    size = read["observation_space"]["shape"][0]
    for observation in ([0.0] * size,
                        [0.1 * (index + 1) * (-1) ** index
                         for index in range(size)]):
        got = inferred.act(observation)
        want = found.act(observation)
        assert (got["status"], got["reasons"]) == (
            want["status"], want["reasons"]
        )
        assert got["action"] == pytest.approx(want["action"], abs=1e-5)


def test_stopped_episodes_do_not_look_good(tmp_path: Path) -> None:
    """
    安全上の制約で途中で止めたエピソードを報酬の平均に入れず, 止めた数を先に
    伝えることを確かめる関数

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
    project = tmp_path / "project"
    make_project(policy_problem("CartPole-v1"), project)

    # どの始まりの状態も外になる範囲では, 1 歩も動かない
    run = train(project, "guards.fallback=stop",
                "guards.observation_low=[2, -9, -9, -9]")
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "途中で止めたエピソード 2 / 2, 全て途中で止めたので" in log
    table = json.loads((run / "evaluations" / "guarded_episodes.json")
                       .read_text(encoding="utf-8"))
    assert "終わりまで動かしたものとは比べられない" in table["description"]

    # 止めたエピソードがあれば, 残りだけの平均
    rows = [{"end": end, "reward": reward, "length": 1, "ok": 1,
             "clipped": 0, "fallback": 0, "stop": 0, "handover": 0}
            for end, reward in (("stop", 0), ("handover", -1),
                                ("terminated", -30), ("max_steps", -50))]
    done = subprocess.run(
        [sys.executable, "-c",
         f"import json, train; print(json.dumps(train.summarize({rows})))"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    summary = json.loads(done.stdout.splitlines()[-1])
    assert (summary["stopped"], summary["finished"]) == (2, 2)
    assert summary["reward"] == -40


# 連続の行動の範囲と止める条件の答え (関節が 6 つのアームと, 手先の位置
# の 3 つの要素)
ARM = ("# 関節ごとの速さ\n行動の下限: -1, -1, -1, -1, -1, -1\n"
       "行動の上限: 1, 1, 1, 1, 1, 1",
       "# 手先が作業台の外\n観測の下限: -0.5, -0.5, 0\n"
       "観測の上限: 0.5, 0.5, 0.8")

# 番号でも値でもない決めた行動の答え
UNREAD = "アームを元の位置に戻す"


def arm_problem() -> dict:
    """
    自作の環境で, 連続の行動の範囲と 3 つの要素の止める条件を答えた方策の
    問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        決めた行動を番号でも値でもない文で答えた問題の設定
    """
    # 行動の範囲, 止める条件, 決めた行動を答え直す
    limits, stop = ARM
    problem = answer(policy_problem(), f"{PART}.policy.action_limits", limits)
    problem = answer(problem, f"{PART}.policy.stop", stop)
    problem = answer(problem, f"{PART}.policy.fallback_action", UNREAD)

    return problem


def test_policy_unread_fallback(tmp_path: Path) -> None:
    """
    決めた行動が番号でも値でもない文なら, 止める動きで書き出し, 答えの文
    と直し方を config と README に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # config は止める動きで, 答えの文と直し方をコメントに
    problem = answer(policy_problem("CartPole-v1"),
                     f"{PART}.policy.fallback_action", UNREAD)
    assert [item for item in check(problem) if item["level"] == "error"] == []
    project = tmp_path / "project"
    make_project(problem, project)
    path = project / "configs" / "default" / "train.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["guards"]["fallback"] == "stop"
    assert config["guards"]["fallback_action"] is None
    text = path.read_text(encoding="utf-8")
    assert f"決めた行動 (問題): {UNREAD}" in text
    assert "stop (止める) で書き出した" in text

    # README も同じ扱いを書き, 学習のスクリプトは答えを持つ
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "外れたときの動きは `stop` (止める)" in readme
    assert f"答えの決めた行動「{UNREAD}」は番号でも値でもなく" in readme
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'FALLBACK = "action"' in script
    assert f'FALLBACK_ACTION = "{UNREAD}"' in script

    # 番号の決めた行動はそのまま action. 空の決めた行動は action のまま
    # で, 空間で扱いが決まることを README に書く
    for value, fallback, words in (
        ("1", "action", None), (None, "action", "決めた行動が空なので")
    ):
        problem = answer(policy_problem("CartPole-v1"),
                         f"{PART}.policy.fallback_action", value)
        place = tmp_path / f"project_{value}"
        make_project(problem, place)
        config = yaml.safe_load((place / "configs" / "default" / "train.yaml")
                                .read_text(encoding="utf-8"))
        assert config["guards"]["fallback"] == fallback
        readme = (place / "README.md").read_text(encoding="utf-8")
        assert "番号でも値でもなく" not in readme
        assert (words is None) or words in readme


def test_policy_env_spaces(tmp_path: Path) -> None:
    """
    自作の環境のテンプレートの観測と行動の空間が, 安全上の制約の答えの要素の数と
    範囲に合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 連続の行動 6 要素と観測 3 要素, 選んでよい番号の最大が 4, 見本の
    # 答え (観測 2 要素と番号 3 つ)
    numbered = answer(policy_problem(), f"{PART}.policy.action_limits",
                      "選んでよい行動の番号: 0, 4")
    mixed = answer(policy_problem(), f"{PART}.policy.action_limits",
                   "行動の下限: -50, 0, 0\n行動の上限: 50, 0.08,")
    long = answer(policy_problem(), f"{PART}.policy.action_limits",
                  "行動の下限: " + ", ".join(["-100.25"] * 20))
    cases = ((arm_problem(), "OBS_DIM = 3", "low=np.array(["),
             (mixed, "OBS_DIM = 2",
              "high=np.array([50, 0.08, np.inf], dtype=np.float32)"),
             (long, "OBS_DIM = 2", "high=np.array([\n"),
             (numbered, "OBS_DIM = 2", "spaces.Discrete(5)"),
             (policy_problem(), "OBS_DIM = 2", "spaces.Discrete(3)"))
    for index, (problem, obs, action) in enumerate(cases):
        project = tmp_path / f"project_{index}"
        make_project(problem, project)
        env = (project / "env.py").read_text(encoding="utf-8")
        ast.parse(env)
        assert obs in env and action in env, env
        assert all(len(line) <= 79 for line in env.splitlines())

    # Gymnasium があれば, 作った環境の空間と 1 歩の観測の形を見る
    gymnasium = pytest.importorskip("gymnasium")
    sys.path.insert(0, str(tmp_path / "project_0"))
    try:
        from env import ProjectEnv
        made = ProjectEnv()
        observation, _ = made.reset(seed=0)
        assert observation.shape == (3,)
        assert isinstance(made.action_space, gymnasium.spaces.Box)
        assert made.action_space.shape == (6,)
        assert made.action_space.low.tolist() == [-1.0] * 6
        assert made.action_space.high.tolist() == [1.0] * 6
        result = made.step(made.action_space.sample())
        assert result[0].shape == (3,)
    finally:
        sys.path.remove(str(tmp_path / "project_0"))
        sys.modules.pop("env", None)


def range_functions(project: Path) -> dict[str, Any]:
    """
    書き出した train.py から, 行動の範囲の文を作る関数だけを読む関数
    (PyTorch と ML-Found が無くても確かめるため)

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    names: dict[str, Any]
        名前から関数
    """
    tree = ast.parse((project / "train.py").read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in (
        "same_range", "ranges_text", "widened_text", "range_notices"
    )]
    names = {"Any": Any, "Optional": Optional}
    exec(compile(tree, "train.py", "exec"), names)

    return names


@pytest.mark.parametrize(
    ("space", "guards", "model", "widened", "words", "silent"), [
        # 環境と安全上の制約とモデルの範囲が同じ (float32 の丸めは違いでない)
        ([(0, 100)], [(0, 100)], [(0, 100)],
         "行動を 0〜100 に広げて学習します。", [], []),
        ([(0, 0.08)] * 2, [(0, 0.08)] * 2, [(0, 0.07999999821186066)] * 2,
         "行動を 0〜0.08 に広げて学習します。", [], []),
        ([(-5, 5), (-5, 5), (0, 1)], [(-5, 5), (-5, 5), (0, 1)],
         [(-5, 5), (-5, 5), (0, 1)],
         "行動の要素 0, 1 を -5〜5、要素 2 を 0〜1 に広げて学習します (要素の"
         "番号は 0 から)。", [], []),
        # 安全上の制約だけを変えた (書いていない端は環境と同じ)
        ([(0, 100), (0, 1)], [(None, 50), (0, 1)], [(0, 100), (0, 1)],
         "行動の要素 0 を 0〜100、要素 1 を 0〜1 に広げて学習します (要素の番"
         "号は 0 から)。",
         ["config の guards の範囲 (要素 0 は 0〜50) は、env.py の "
          "action_space の範囲 (要素 0 は 0〜100) と違います。",
          "このままで構いません", "env.py の action_space も直し",
          "定義のファイル (models/policy.yaml) を消すか、その中の op.ToRange"],
         ["書いてあるものを使います"]),
        # 広げる部品の無い範囲でも, 安全上の制約だけを変えたことは伝える
        ([(-1, 1)], [(-0.5, 0.5)], None, None,
         ["範囲 (-0.5〜0.5) は", "定義のファイル (models/policy.yaml) を消し"
          "てから、学習し直してください"], ["op.ToRange"]),
        # 環境と安全上の制約を変えたのに, 前の定義が残っている
        ([(0, 200)], [(0, 200)], [(0, 100)],
         "行動を 0〜100 に広げて学習します。",
         ["行動を広げる範囲は、定義のファイル (models/policy.yaml) に書いてあ"
          "るものを使います。今の env.py の action_space と config の guards "
          "から読んだ範囲 (0〜200) とは違います。"], ["config の guards の範囲"]),
        # 端の無い環境で, 端を答え足した後も, 前の定義が残っている
        ([(None, None)], [(0, 100)], None, None,
         ["部品 (op.ToRange) がありません。", "範囲 (0〜100) に広げるなら"],
         ["下限か上限が無いので"]),
        ([(None, None), (0, 5)], [(None, 9), (0, 5)], [(-1, 1), (0, 5)],
         "行動の要素 1 を 0〜5 に広げて学習します (要素の番号は 0 から)。",
         ["行動の要素 0 (0 から数える) は、", "定義のファイル (models/policy."
          "yaml) を消して学習し直すと"], ["と違います", "とは違います"]),
        # 番号で選ぶ行動
        (None, [(None, None)], None, None, [], [])
    ]
)
def test_policy_range_words(
    tmp_path: Path, space: Optional[list], guards: list,
    model: Optional[list], widened: Optional[str], words: list[str],
    silent: list[str]
) -> None:
    """
    どの範囲に広げて学習するかと, 環境, 安全上の制約, 定義の範囲が違うときに
    直す所を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    space: Optional[list]
        環境の行動の空間の, 要素ごとの下限と上限 (番号で選ぶ行動なら None)
    guards: list
        安全上の制約の, 要素ごとの下限と上限
    model: Optional[list]
        定義の部品が広げる, 要素ごとの下限と上限 (部品が無ければ None)
    widened: Optional[str]
        広げる範囲の文 (広げなければ None)
    words: list[str]
        続く文に入る言葉 (空なら, 続く文は無い)
    silent: list[str]
        続く文に入らない言葉

    Returns
    ----------
    None
    """
    make_project(policy_problem(), tmp_path)
    functions = range_functions(tmp_path)
    limits = None if space is None else {
        side: [
            guard[index] if pair[index] is None else pair[index]
            for pair, guard in zip(space, guards)
        ] for index, side in enumerate(("low", "high"))
    }
    given = {
        f"action_{side}": [guard[index] for guard in guards]
        for index, side in enumerate(("low", "high"))
    }
    cfg = SimpleNamespace(env=SimpleNamespace(id=""),
                          model=SimpleNamespace(spec="models/policy.yaml"))
    assert functions["widened_text"](limits, model) == widened
    notices = functions["range_notices"](cfg, given, limits, model)
    assert bool(notices) == bool(words)
    said = "\n".join(notices)
    assert all(word in said for word in words), said
    assert not any(word in said for word in silent), said


@pytest.mark.parametrize(("limits", "params", "open_items"), [
    ("行動の下限: -50, 0, 0\n行動の上限: 50, 0.08,",
     {"low": [-50.0, 0.0, None], "high": [50.0, 0.08, None]}, "2"),
    ("行動の下限: -1, -1\n行動の上限: 1, 1", None, None),
    ("行動の下限: -1, 0\n行動の上限: 1,", None, "1")
])
def test_policy_action_range(
    tmp_path: Path, limits: str, params: Optional[dict],
    open_items: Optional[str]
) -> None:
    """
    連続の行動の範囲が -1 から 1 でなければ, 元の単位に広げる部品を置いて
    学習し, 方策パッケージからも同じ単位の行動が返ることを確かめる関数
    (PyTorch, ML-Found, Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    limits: str
        行動の範囲の答え
    params: Optional[dict]
        定義に書く範囲 (部品を置かなければ None)
    open_items: Optional[str]
        端が無いと伝える要素の番号 (無ければ None)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    problem = answer(policy_problem(), f"{PART}.policy.action_limits", limits)
    problem = answer(problem, f"{PART}.policy.fallback_action", None)
    project = tmp_path / "project"
    make_project(problem, project)
    rewrite_env(project)
    run = train(project)

    # 定義の最後の部品と, 端の無い要素の通知
    definition = yaml.safe_load((run / "policy" / "model.yaml").read_text(
        encoding="utf-8"
    ))
    part = definition["nodes"].get("range")
    assert (part or {}).get("params") == params
    assert definition["outputs"] == {"action": "range" if params else "head"}
    log = (run / "train.log").read_text(encoding="utf-8")
    assert ("行動の範囲に広げません" in log) == (open_items is not None)
    if open_items:
        assert f"行動の要素 {open_items} (0 から数える) は" in log
    assert ("行動の要素 0 を -50〜50、要素 1 を 0〜0.08 に広げて学習します"
            in log) == (params is not None)

    # 始めの行動が範囲に合っているので, ML-Found は警告しない
    assert "範囲に合っていません" not in log

    # 書き出した方策は, 学習したモデルの出力と同じ単位の行動を返す
    ml_inference = pytest.importorskip("ml_inference")
    import torch
    from ml_modelcontrol import build_model
    trained = torch.load(run / "final_model.pt", weights_only=True)
    actor = build_model(run / "policy" / "model.yaml", seed=0)
    actor.load_state_dict({
        key.removeprefix("actor."): value for key, value in trained.items()
        if key.startswith("actor.")
    })
    with torch.no_grad():
        want = actor(torch.tensor([[0.3, -0.2]]))[0].tolist()
    got = ml_inference.load_policy(run / "policy").act([0.3, -0.2])
    guards = json.loads((run / "policy" / "policy.json").read_text(
        encoding="utf-8"
    ))["guards"]
    for index, value in enumerate(want):
        low, high = (guards[side][index]
                     for side in ("action_low", "action_high"))
        value = value if low is None else max(value, low)
        value = value if high is None else min(value, high)
        assert got["action"][index] == pytest.approx(value, rel=1e-5)

    # 広げる幅と真ん中は, 推論パッケージの重みにも残る
    kept = torch.load(run / "policy" / "policy.pt", weights_only=True)
    assert ("nodes.range.action_scale" in kept) == (params is not None)
    if params:
        assert kept["nodes.range.action_scale"].tolist() == pytest.approx(
            [50, 0.04, 1]
        )


def test_policy_range_changed_later(tmp_path: Path) -> None:
    """
    環境の範囲だけを後から変えて, 前の定義と安全上の制約を残しても学習は通り,
    どの範囲に広げたかと直す所が残ることを確かめる関数 (PyTorch, ML-Found,
    Gymnasium が無ければ飛ばす)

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
    problem = answer(policy_problem(), f"{PART}.policy.action_limits",
                     "行動の下限: 0\n行動の上限: 100")
    problem = answer(problem, f"{PART}.policy.fallback_action", None)
    project = tmp_path / "project"
    make_project(problem, project)
    rewrite_env(project)
    logs = []
    for _ in range(2):
        logs.append((train(project) / "train.log").read_text("utf-8"))
        shutil.rmtree(project / "outputs")
        env = (project / "env.py").read_text(encoding="utf-8")
        (project / "env.py").write_text(
            env.replace("high=np.array([100]", "high=np.array([200]"),
            encoding="utf-8"
        )
    assert all("行動を 0〜100 に広げて学習します。" in log for log in logs)
    assert "違います" not in logs[0]
    assert "guards から読んだ範囲 (0〜200) とは違います" in logs[1]
    assert "config の guards の範囲 (0〜100) は" in logs[1]


@pytest.mark.parametrize("case", ["cartpole_text", "arm_text",
                                  "cartpole_blank"])
def test_policy_unread_fallback_training(tmp_path: Path, case: str) -> None:
    """
    決めた行動が番号でも値でもない文か空の問題でも, 学習が通り, 方策
    パッケージを止める動きで書き出して, 答えと違うことを train.log と
    ガードレール指標の表に残すことを確かめる関数 (PyTorch, ML-Found,
    Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        CartPole で文の決めた行動, 自作の環境で連続の行動のアームと文の
        決めた行動, CartPole で空の決めた行動

    Returns
    ----------
    None
    """
    # 書き出しと学習
    for name in TRAINING:
        pytest.importorskip(name)
    problem = {
        "cartpole_text": answer(policy_problem("CartPole-v1"),
                                f"{PART}.policy.fallback_action", UNREAD),
        "arm_text": arm_problem(),
        "cartpole_blank": answer(policy_problem("CartPole-v1"),
                                 f"{PART}.policy.fallback_action", None),
    }[case]
    project = tmp_path / "project"
    make_project(problem, project)
    if case == "arm_text":
        rewrite_env(project)
    run = train(project)

    # 方策パッケージは止める動き. 答えと違うことを記録と表の説明に
    spec = json.loads((run / "policy" / "policy.json")
                      .read_text(encoding="utf-8"))
    assert spec["guards"]["fallback"]["kind"] == "stop"
    answered = "決めた行動にする" + ("" if case == "cartpole_blank"
                                 else f" ({UNREAD})")
    words = f"問題の設定の答えは「{answered}」です"
    log = (run / "train.log").read_text(encoding="utf-8")
    assert words in log
    table = json.loads((run / "evaluations" / "guarded_episodes.json")
                       .read_text(encoding="utf-8"))
    assert words in table["description"]
    fix = ("guards.fallback_action に書くと" if case == "cartpole_blank"
           else "guards.fallback を action にする")
    assert fix in table["description"]
    if case == "arm_text":
        assert spec["action_space"]["shape"] == [6]
        assert spec["observation_space"]["shape"] == [3]


def test_policy_sample_stop(tmp_path: Path) -> None:
    """
    自作の環境のテンプレートが見本のままなら, 学習を始めずに直し方を伝えて止まる
    ことを確かめる関数 (ML-Found と Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書き出したままと, コメントと空白だけを直した見本 (動きは同じ)
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem(), project)
    path = project / "env.py"
    written = path.read_text(encoding="utf-8")
    touched = written.replace("# TODO: 課題の動きと報酬に直す", "# 直した")
    touched = touched.replace(
        SAMPLE_MOTION, SAMPLE_MOTION.replace(" * ", "*") + "  # 速さ"
    )
    assert touched != written and SAMPLE_MOTION not in touched
    for text in (written, touched):
        path.write_text(text, encoding="utf-8")
        done = subprocess.run([sys.executable, "train.py", *SHORT],
                              cwd=project, capture_output=True, text=True,
                              timeout=600)
        assert done.returncode == 1, done.stderr[-2000:]
        assert "Traceback" not in done.stderr
        for words in ("学習を始めませんでした。", "この課題の環境に書き換える",
                      "config の env.id に登録名を書く",
                      "env.try_sample=true"):
            assert words in done.stdout, done.stdout

    # 結果も方策の頭の定義も残さない
    for name in ("outputs", "trial_outputs", "models/policy.yaml"):
        assert not (project / name).exists(), name

    # 動きを書き換えれば, 見本の式をコメントに残しても見本とみなさない.
    # Gymnasium に登録した名前で見本を作っても見本とみなす
    path.write_text(written, encoding="utf-8")
    code = ("import gymnasium, train; from env import ProjectEnv; "
            "gymnasium.register('Own-v0', entry_point=ProjectEnv); "
            "print(train.is_sample(ProjectEnv()), "
            "train.is_sample(gymnasium.make('Own-v0')), "
            "train.is_sample(gymnasium.make('CartPole-v1')))")
    for expected in ("True True False", "False False False"):
        done = subprocess.run([sys.executable, "-c", code], cwd=project,
                              capture_output=True, text=True, timeout=600)
        assert done.stdout.split("\n")[-2] == expected, done.stderr[-2000:]
        if expected.startswith("True"):
            rewrite_env(project)


# 自分の環境の step (見本の式を使わない)
OWN_STEP = """
    def step(self, action):
        self.position = 0.7 * self.position + 0.3 * self.push(action)
        self.steps += 1
        return self.observe(), -abs(self.position), False, False, {}
"""

# 見本 (sample.py) を継承した環境の頭
INHERITED = """import numpy as np
from sample import ProjectEnv as Sample


class ProjectEnv(Sample):"""

# env.py の書き換え方 (見本の式の代わりか, ファイルの全て) と, 見本とみなすか.
# 書き換えた人を止めると先に進めないので, どちらか分からない形は止めない
REWRITES = {
    "括弧で折り返す": ("line", """self.velocity = (
            0.9 * self.velocity
            + 0.05 * self.push(action)
        )""", True),
    "型を書く": ("line", SAMPLE_MOTION.replace(" =", ": float =", 1), True),
    "報酬だけ直す": ("file", INHERITED + """
    def step(self, action):
        result = super().step(action)
        return (result[0], 2.0 * result[1], *result[2:])
""", True),
    "観測だけ直す": ("file", INHERITED + """
    def observe(self):
        return np.array([self.velocity, self.position], np.float32)
""", True),
    "コメントに残す": ("line", f"# {SAMPLE_MOTION}\n        "
                       "self.velocity = 0.5 * self.push(action)", False),
    "文字に残す": ("line", f'''"""
        {SAMPLE_MOTION}
        """
        self.velocity = 0.5 * self.push(action)''', False),
    "係数を変える": ("line", SAMPLE_MOTION.replace("0.9", "0.8"), False),
    "先に返す": ("line", "self.steps += 1\n        return self.observe(), "
                 f"0.0, False, False, {{}}\n        {SAMPLE_MOTION}", False),
    "使わない枝に残す": ("line", f"""if False:
            {SAMPLE_MOTION}
        self.velocity = 0.5 * self.push(action)""", False),
    "継承して step を書く": ("file", INHERITED + OWN_STEP, False),
}


def test_policy_sample_rewrites(tmp_path: Path) -> None:
    """
    env.py の書き換え方ごとに, 見本の動きのままかを正しく見分けることを
    確かめる関数 (ML-Found と Gymnasium が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 書き換え方ごとに別の名前のファイルにして, 1 回で見分ける
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem(), project)
    written = (project / "env.py").read_text(encoding="utf-8")
    (project / "sample.py").write_text(written, encoding="utf-8")
    for index, (kind, text, _) in enumerate(REWRITES.values()):
        (project / f"env_{index}.py").write_text(
            text if kind == "file" else written.replace(SAMPLE_MOTION, text),
            encoding="utf-8"
        )
    code = ("import importlib, json, train; print(json.dumps(["
            "train.is_sample(importlib.import_module(f'env_{index}')"
            f".ProjectEnv()) for index in range({len(REWRITES)})]))")
    done = subprocess.run([sys.executable, "-c", code], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout.split("\n")[-2])
    assert dict(zip(REWRITES, found)) == {
        name: sample for name, (_, _, sample) in REWRITES.items()
    }


def test_policy_sample_trial(tmp_path: Path) -> None:
    """
    見本の環境のまま試すと指定した学習の結果が, 課題の結果 (outputs の実験
    と方策パッケージ) として残らず, 観測の数の違う環境に書き換えた後の学習
    も止めないことを確かめる関数 (PyTorch, ML-Found, Gymnasium が無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 試すと指定すると最後まで動き, 結果は別の出力先に残る
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem(), project)
    done = subprocess.run(
        [sys.executable, "train.py", *SHORT, "env.try_sample=true"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert ("保存先にあるのは見本の環境で試した記録で、この課題の結果ではあり"
            "ません。方策パッケージは作っていません。") in done.stdout
    assert not (project / "outputs").exists()
    runs = sorted((project / "trial_outputs").glob("*/*/*/run.json"))
    assert len(runs) == 1

    # 後ろの段階が結果として読むもの (方策パッケージ, 安全上の制約を付けた
    # 評価の表, 問題の設定) は無く, 記録に見本の環境だったことが残る
    run = runs[0].parent
    for name in ("policy", "problem.yaml",
                 "evaluations/guarded_episodes.json"):
        assert not (run / name).exists(), name
    words = "この課題の結果ではありません。"
    task = yaml.safe_load((run / "task.yaml").read_text(encoding="utf-8"))
    assert words in task["what"]
    assert words in (run / "train.log").read_text(encoding="utf-8")

    # 見本に合わせた方策の頭の定義は, プロジェクトに残らない. 自分で用意した
    # 定義は, 試すのに使っても変わらない
    definition = project / "models" / "policy.yaml"
    assert not definition.exists()
    own = (project / "trial_outputs" / "policy.yaml").read_text(
        encoding="utf-8"
    ) + "# 自分の定義\n"
    definition.parent.mkdir(exist_ok=True)
    definition.write_text(own, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "train.py", *SHORT, "env.try_sample=true"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert definition.read_text(encoding="utf-8") == own
    definition.unlink()

    # 観測の数も違うこの課題の環境に書き換えた後は, 試す指定が残っていても
    # 課題の結果になる
    rewrite_env(project)
    for path, old, new in (
        (project / "env.py", "OBS_DIM = 2", "OBS_DIM = 3"),
        (project / "configs" / "default" / "train.yaml",
         "2, null]", "2, null, null]"),
    ):
        text = path.read_text(encoding="utf-8")
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")
    run = train(project, "env.try_sample=true")
    assert definition.is_file()
    assert (run / "policy" / "policy.json").is_file()
    task = yaml.safe_load((run / "task.yaml").read_text(encoding="utf-8"))
    assert task["what"] == "押す向きを選ぶ方策"
