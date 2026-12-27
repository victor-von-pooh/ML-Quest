import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from ml_quest import environment_copy, environment_limits, make_project
from ml_quest.environment_copy import (
    ReadFiles, add_late_files, copy_environment, copy_notice, may_hold_secret
)
from test_policy_skeleton import TRAINING, policy_problem, rewrite_env, train

# 隣のモジュール, 初めに読むデータ, 途中で初めて読むデータ, シミュレータが
# 読む形のファイル, 外のファイル, 鍵のファイルを使う環境. 成功の印を返す
ENV = '''import json
from pathlib import Path

import gymnasium
from gymnasium import spaces
import numpy as np
from sim.motion import pull

HERE = Path(__file__).resolve().parent


class ProjectEnv(gymnasium.Env):
    def __init__(self):
        super(ProjectEnv, self).__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self.wind = np.loadtxt("data/wind.csv", delimiter=",")
        self.table = json.loads(Path(OUTSIDE).read_text())
        self.key = json.loads((HERE / "credentials.json").read_text())
        self.count = 0

    def reset(self, seed=None, options=None):
        super(ProjectEnv, self).reset(seed=seed)
        self.count += 1
        self.slope = np.load(HERE / "maps" / f"{min(self.count, 3)}.npy")
        self.x = self.np_random.uniform(-1.0, 1.0, 2)
        self.steps = 0
        return self.x.astype(np.float32), {}

    def step(self, action):
        self.steps += 1
        self.x[1] = 0.8 * self.x[1] + 0.1 * (int(action) - 1) + pull(
            self.x[0], self.wind[0], float(self.slope[0])
        )
        self.x[0] += self.x[1]
        ended = self.steps >= 10
        info = {"is_success": bool(abs(self.x[0]) < 0.5)}
        return self.x.astype(np.float32), 1.0, False, ended, info
'''

# コピーだけで環境を動かし, 観測の並びを出すコード
ROLL = '''import json
import sys

sys.path.insert(0, "")
from env import ProjectEnv

env = ProjectEnv()
rows = []
for seed in range(5):
    rows.append(env.reset(seed=seed)[0].tolist())
    for index in range(10):
        rows.append(env.step(index % 3)[0].tolist())
print(json.dumps(rows))
'''


def large_project(tmp_path: Path) -> Path:
    """
    いくつものファイルを使う環境のプロジェクトを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    """
    # 環境が Python で読むファイル
    np = pytest.importorskip("numpy")
    project = tmp_path / "project"
    make_project(policy_problem(None), project)
    outside = tmp_path / "shared.json"
    outside.write_text("[1, 2]", encoding="utf-8")
    (project / "env.py").write_text(
        ENV.replace("OUTSIDE", repr(str(outside))), encoding="utf-8"
    )
    for folder in ("sim", "data", "maps", "robot/meshes"):
        (project / folder).mkdir(parents=True)
    (project / "sim" / "__init__.py").write_text("", encoding="utf-8")
    (project / "sim" / "motion.py").write_text(
        "def pull(x, wind, slope):\n    return 0.01 * (wind + slope) * x\n",
        encoding="utf-8"
    )
    (project / "data" / "wind.csv").write_text("1,2\n", encoding="utf-8")
    for index in range(1, 4):
        np.save(project / "maps" / f"{index}.npy", np.full(2, float(index)))
    (project / "credentials.json").write_text("{}", encoding="utf-8")

    # シミュレータが Python を通さずに読むファイル
    (project / "robot" / "arm.xml").write_text(
        '<mujoco><asset><mesh name="arm" file="arm.stl"/></asset></mujoco>',
        encoding="utf-8"
    )
    (project / "robot" / "meshes" / "arm.stl").write_bytes(b"solid")

    # 環境が使わないファイル
    (project / "customers.csv").write_text("name\n", encoding="utf-8")
    (project / "labels.xml").write_text(
        "<annotation><filename>customers.csv</filename></annotation>",
        encoding="utf-8"
    )
    (project / ".env").write_text("KEY=1", encoding="utf-8")
    (project / "api_token.txt").write_text("1", encoding="utf-8")

    return project


def roll(place: Path) -> list:
    """
    ディレクトリの環境を別のプロセスで動かす関数

    Parameters
    ----------
    place: Path
        env.py のあるディレクトリ

    Returns
    ----------
    rows: list
        観測の並び
    """
    done = subprocess.run([sys.executable, "-B", "-c", ROLL], cwd=place,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    rows = json.loads(done.stdout)

    return rows


def copy_list(run: Path) -> dict:
    """
    実験に残した環境のコピーの一覧を読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    record: dict
        一覧
    """
    record = json.loads((run / "environment" / "environment.json")
                        .read_text(encoding="utf-8"))

    return record


def test_copier_needs_no_library() -> None:
    """
    環境をコピーするスクリプトが, Python に付いているものだけで動くことを
    確かめる関数 (学習する Python に ML-Quest は無い)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    code = ast.parse(Path(environment_copy.__file__)
                     .read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(code):
        if isinstance(node, ast.Import):
            names |= {item.name.split(".")[0] for item in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module.split(".")[0])
    assert names <= set(sys.stdlib_module_names)


@pytest.mark.parametrize("name, secret", [
    (".env", True), (".aws/config", True), ("credentials.json", True),
    ("api_token.txt", True), ("service.pem", True), ("id_rsa", True),
    ("prod.env", True), ("env.py", False), ("tokenizer.py", False),
    ("keyboard.json", False), ("data/wind.csv", False)
])
def test_secret_names(name: str, secret: bool) -> None:
    """
    鍵や認証の情報が入っていそうなファイルを, 名前で見分けることを確かめる
    関数

    Parameters
    ----------
    name: str
        ファイルの場所
    secret: bool
        鍵が入っていそうとみなすか

    Returns
    ----------
    None
    """
    assert may_hold_secret(Path(name)) is secret


def test_copy_without_training(tmp_path: Path) -> None:
    """
    読んだ記録からコピーするファイルを選び, 後から読んだファイルを足すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の実験の結果は, 環境が読んだものだけをコピーする
    project = tmp_path / "project"
    outputs = project / "outputs"
    outputs.mkdir(parents=True)
    for name in ("env.py", "used.csv", "later.csv", "unused.csv",
                 "outputs/used.pt", "outputs/unused.py", "secret.json"):
        (project / name).write_text(name, encoding="utf-8")
    (tmp_path / "far.csv").write_text("1", encoding="utf-8")
    read = ReadFiles()
    with read:
        for name in ("env.py", "used.csv", "outputs/used.pt", "secret.json",
                     "../far.csv"):
            (project / name).read_text(encoding="utf-8")
        (project / "log.txt").write_text("1", encoding="utf-8")
    (project / "unused.csv").read_text(encoding="utf-8")
    place = tmp_path / "copy"
    record = copy_environment(project, place, read, {"env_id": None},
                              [outputs])
    assert {item["path"]: item["read"] for item in record["files"]} == {
        "env.py": True, "used.csv": True, "outputs/used.pt": True
    }
    left = {Path(item["path"]).name: item["reason"]
            for item in record["left_out"]}
    assert left == {"secret.json": "secret", "far.csv": "outside",
                    "later.csv": "unknown", "unused.csv": "unknown",
                    "log.txt": "unknown"}
    notice = copy_notice(record["left_out"])
    assert "secret.json は鍵や" in notice and "far.csv は" in notice
    assert "later.csv" not in notice

    # 学習の間に読んだもの. 実験の結果は ML-Found も読むので足さない
    with read:
        for name in ("later.csv", "outputs/unused.py"):
            (project / name).read_text(encoding="utf-8")
    assert add_late_files(place, record, read, [outputs]) == []
    written = json.loads((place / "environment.json")
                         .read_text(encoding="utf-8"))
    assert {item["path"] for item in written["files"]} == {
        "env.py", "used.csv", "outputs/used.pt", "later.csv"
    }
    assert "later.csv" not in {item["path"] for item in written["left_out"]}
    assert (place / "files" / "later.csv").read_text(
        encoding="utf-8"
    ) == "later.csv"


def test_environment_is_copied(tmp_path: Path) -> None:
    """
    環境が使うファイルを実験にコピーし, プロジェクトが無くなってもコピーだけ
    で同じ動きになることと, 鍵, 外のファイル, 使わないファイルをコピーしない
    ことを確かめる関数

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
    project = large_project(tmp_path)
    before = roll(project)
    run = train(project)

    # コピーしたもの (途中で初めて読んだ maps/2.npy と maps/3.npy も)
    record = copy_list(run)
    files = {item["path"]: item for item in record["files"]}
    assert set(files) == {
        "env.py", "model.py", "sim/__init__.py", "sim/motion.py",
        "data/wind.csv", "maps/1.npy", "maps/2.npy", "maps/3.npy",
        "robot/arm.xml", "robot/meshes/arm.stl"
    }
    assert files["maps/3.npy"]["read"] and files["maps/3.npy"]["sha256"]
    copied = run / "environment" / "files"
    assert {path.relative_to(copied).as_posix()
            for path in copied.rglob("*") if path.is_file()} == set(files)

    # コピーしなかったものと理由. 鍵らしいファイルは, 読んだものだけを挙げる
    left = {Path(item["path"]).name: item for item in record["left_out"]}
    assert {name: item["reason"] for name, item in left.items()} == {
        "credentials.json": "secret", "shared.json": "outside",
        "customers.csv": "unknown", "labels.xml": "unknown"
    }
    assert left["credentials.json"]["sha256"] is None
    assert left["shared.json"]["sha256"]
    assert record["left_out_count"] == 4
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "環境が読む credentials.json は鍵や認証の情報が" in log
    assert "shared.json はプロジェクトの外にあるので" in log
    assert "customers.csv、labels.xml" in log

    # 環境の名前と条件, 成功の割合
    assert record["env_id"] is None
    assert record["entry_point"] == "env:ProjectEnv"
    assert record["success_key"] == "is_success"
    assert {"gymnasium", "numpy"} <= set(record["packages"])
    header = (run / "history.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "valid/success" in header.split(",")

    # 推論に渡す方策パッケージには環境を入れない
    assert {path.name for path in (run / "policy").iterdir()} == {
        "policy.json", "policy.pt", "model.yaml"
    }

    # env.py を書き換えても, コピーと鍵だけで前と同じ動き
    place = tmp_path / "alone"
    shutil.copytree(copied, place)
    shutil.copy(project / "credentials.json", place)
    shutil.rmtree(project)
    assert roll(place) == before


def test_large_file_is_reported(tmp_path: Path) -> None:
    """
    環境が読むファイルが大きければ, コピーせずに名前を知らせて学習を続ける
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 上限を, env.py は入って風のデータは入らない大きさに
    for name in TRAINING:
        pytest.importorskip(name)
    project = large_project(tmp_path)
    (project / "data" / "wind.csv").write_text("1,2\n" * 20000,
                                               encoding="utf-8")
    env = (project / "env.py").read_text(encoding="utf-8")
    (project / "env.py").write_text(
        env.replace("self.wind[0]", "self.wind[0, 0]"), encoding="utf-8"
    )
    copier = project / "environment_copy.py"
    code = copier.read_text(encoding="utf-8")
    assert code.count("COPY_LIMIT = 50 * 1024 ** 2") == 1
    copier.write_text(code.replace(
        "COPY_LIMIT = 50 * 1024 ** 2", "COPY_LIMIT = 50 * 1024"
    ), encoding="utf-8")
    run = train(project)
    record = copy_list(run)
    large = [item for item in record["left_out"]
             if item["reason"] == "large"]
    assert [item["path"] for item in large] == ["data/wind.csv"]
    assert large[0]["read"] and large[0]["sha256"]
    assert not (run / "environment" / "files" / "data").exists()
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "環境が読む data/wind.csv は大きいので" in log


def test_failed_copy_keeps_training(tmp_path: Path) -> None:
    """
    環境をコピーできなくても, 知らせて学習を最後まで続け, 途中のコピーを
    残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 一覧と同じ名前のディレクトリを作らせて, 一覧の書き込みを失敗させる
    for name in TRAINING:
        pytest.importorskip(name)
    project = tmp_path / "project"
    make_project(policy_problem(None), project)
    rewrite_env(project)
    copier = project / "environment_copy.py"
    code = copier.read_text(encoding="utf-8")
    assert code.count('COPY_DIR = "files"') == 1
    copier.write_text(code.replace(
        'COPY_DIR = "files"', 'COPY_DIR = "environment.json"'
    ), encoding="utf-8")
    run = train(project)
    assert not (run / "environment").exists()
    assert (run / "policy" / "policy.json").exists()
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "環境のファイルを実験にコピーできませんでした" in log


def test_environment_limits() -> None:
    """
    環境で動かした結果の限界の文に, いつも入るものと, 条件が当てはまるとき
    だけ入るものを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 実機と学習の回数のことは, いつも入る
    always = environment_limits(100)
    assert len(always) == 2
    assert "実機" in always[0] and "学習し直しても" in always[1]
    assert environment_limits(100, starts=100) == always

    # 当てはまるものだけを足す
    for given, word in [
        ({"extended": True}, "100 回に増やして"),
        ({"compared": 3}, "3 個の方策"), ({"starts": 4}, "4 通り"),
        ({"repeated": False}, "動かすたびに"),
        ({"copied_late": True}, "学習が終わった後にコピー"),
        ({"changed": ["wind.csv", "mujoco"]}, "wind.csv、mujoco が"),
    ]:
        limits = environment_limits(100, **given)
        assert limits[:2] == always and len(limits) == 3
        assert word in limits[2]
