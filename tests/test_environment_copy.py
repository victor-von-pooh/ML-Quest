import ast
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

import pytest

from ml_quest import environment_copy, environment_limits, make_project
from ml_quest.environment_copy import (
    ReadFiles, add_late_files, copy_environment, copy_notice, may_hold_secret
)
from test_policy_skeleton import (
    SHORT, TRAINING, policy_problem, rewrite_env, train
)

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
    ("prod.env", True), ("api_key.txt", True), ("openai_key.json", True),
    ("private_key.txt", True), ("API-KEYS.yaml", True), ("api_key.py", True),
    ("service_account.json", True), ("serviceAccountKey.json", True),
    ("auth.json", True), ("accessToken.json", True), ("kaggle.json", True),
    ("secrets/db.json", True), ("env.py", False), ("tokenizer.py", False),
    ("keyboard.json", False), ("data/wind.csv", False),
    ("key_points.json", False), ("keyPoints.json", False),
    ("door_key.py", False), ("meshes/key.stl", False),
    ("monkey.json", False), ("kaggle_maps.csv", False),
    ("author.json", False), ("accounts.csv", False)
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


def put(project: Path, *names: str) -> None:
    """
    名前を中身にしたファイルを置く関数

    Parameters
    ----------
    project: Path
        置くディレクトリ
    *names: str
        ファイルの場所

    Returns
    ----------
    None
    """
    for name in names:
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")


def read_all(read: ReadFiles, project: Path, *names: str) -> None:
    """
    記録しながらファイルを読む関数

    Parameters
    ----------
    read: ReadFiles
        記録
    project: Path
        ファイルのあるディレクトリ
    *names: str
        ファイルの場所

    Returns
    ----------
    None
    """
    with read:
        for name in names:
            (project / name).read_bytes()


def reasons(record: dict) -> dict:
    """
    コピーしなかったファイルの名前と理由を返す関数

    Parameters
    ----------
    record: dict
        一覧

    Returns
    ----------
    found: dict
        ファイルの名前ごとの, 環境が読んだかと理由
    """
    found = {Path(item["path"]).name: (item["read"], item["reason"])
             for item in record["left_out"]}

    return found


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
    project, outputs = tmp_path / "project", tmp_path / "project" / "outputs"
    put(project, "env.py", "used.csv", "late/1.dat", "late/2.dat", "notes.md",
        "outputs/used.pt", "outputs/old.pt", "outputs/unused.py",
        "secret.json", "both.bin")
    put(tmp_path, "far/1.csv", "far/2.csv", ".hidden/3.csv",
        ".matplotlib/fonts.json")
    read = ReadFiles()
    read_all(read, project, "env.py", "used.csv", "outputs/used.pt",
             "secret.json", "../far/1.csv", "../.hidden/3.csv",
             "../.matplotlib/fonts.json")
    with read, (project / "both.bin").open("r+b"):
        (project / "log.txt").write_text("1", encoding="utf-8")
    (project / "notes.md").read_text(encoding="utf-8")
    place = tmp_path / "copy"
    record = copy_environment(project, place, read, {"env_id": None},
                              [outputs])
    assert {item["path"]: item["read"] for item in record["files"]} == {
        "env.py": True, "used.csv": True, "outputs/used.pt": True,
        "both.bin": True
    }
    assert reasons(record) == {
        "secret.json": (True, "secret"), "1.csv": (True, "outside"),
        "2.csv": (False, "outside"), "3.csv": (True, "outside"),
        "1.dat": (False, "unknown"), "2.dat": (False, "unknown"),
        "notes.md": (False, "unknown"), "log.txt": (False, "unknown")
    }
    notice = copy_notice(record["left_out"])
    assert "secret.json は鍵や" in notice and "3.csv、" in notice
    assert "1.csv はプロジェクトの外" in notice
    assert "log.txt、notes.md は、環境が使うか分からないので" in notice
    assert "2.csv" not in notice

    # 学習の間に読んだもの. 実験の結果は ML-Found も読むので足さない
    read.paths.clear()
    read_all(read, project, "used.csv", "late/1.dat", "outputs/unused.py")
    assert add_late_files(place, record, read, [outputs]) == []
    written = json.loads((place / "environment.json")
                         .read_text(encoding="utf-8"))
    assert {item["path"]: item["read"] for item in written["files"]} == {
        "env.py": True, "used.csv": True, "outputs/used.pt": True,
        "both.bin": True, "late/1.dat": True, "late/2.dat": False
    }
    assert set(reasons(written)) == {
        "secret.json", "1.csv", "2.csv", "3.csv", "notes.md", "log.txt"
    }
    assert (place / "files" / "late" / "1.dat").read_text(
        encoding="utf-8"
    ) == "late/1.dat"


def test_unread_maps_are_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    始まりのたびに選んで読む地図のうち, 学習の間に選ばれなかったものもコピー
    し, 上限で入らないものを知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        大きさの上限の差し替えに使用

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    maps = [f"maps/{index}.json" for index in range(8)]
    put(project, "env.py", "sim.py", "maps/readme.txt", *maps)
    read = ReadFiles()
    read_all(read, project, "env.py", "maps/5.json")
    record = copy_environment(project, tmp_path / "all", read, {}, [])
    assert {item["path"] for item in record["files"]} == {
        "env.py", "sim.py", *maps
    }

    # 読んだものとコードを先に入れ, 残りは入る分だけ
    size = sum(len(name) for name in ("env.py", "sim.py", *maps[:3]))
    monkeypatch.setattr(environment_copy, "COPY_LIMIT", size)
    record = copy_environment(project, tmp_path / "some", read, {}, [])
    assert {item["path"] for item in record["files"]} == {
        "env.py", "sim.py", "maps/5.json", "maps/0.json", "maps/1.json"
    }
    notice = copy_notice(record["left_out"])
    assert "環境が使うかもしれない maps/2.json、maps/3.json" in notice
    assert "コピーの合計が大きくなりすぎる" in notice


def test_loaded_environment_is_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    記録を始める前に読み込んだ環境のファイルも, プロジェクトがライブラリの
    場所の下にあってもコピーし, 中の仮想環境はコピーしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ライブラリの場所と読み込む場所の差し替えに使用

    Returns
    ----------
    None
    """
    project = tmp_path / "venv" / "project"
    put(project, "lib/site-packages/tool.py", "map.txt")
    (project / "early_env.py").write_text("class Env:\n    pass\n",
                                          encoding="utf-8")
    libraries = sysconfig.get_paths()
    monkeypatch.setattr(environment_copy.sysconfig, "get_paths", lambda: {
        **libraries, "data": str(tmp_path / "venv"),
        "purelib": str(project / "lib" / "site-packages")
    })
    monkeypatch.syspath_prepend(str(project))
    env = importlib.import_module("early_env").Env()
    monkeypatch.delitem(sys.modules, "early_env", raising=False)
    monkeypatch.setitem(sys.modules, "early_env", SimpleNamespace(
        __file__=str(project / "early_env.py")
    ))
    read = ReadFiles()
    read.add_classes(SimpleNamespace(env=env))
    read_all(read, project, "map.txt", "lib/site-packages/tool.py")
    record = copy_environment(project, tmp_path / "copy", read, {}, [])
    assert {item["path"]: item["read"] for item in record["files"]} == {
        "early_env.py": True, "map.txt": True
    }
    assert record["left_out"] == []


def test_rewritten_files_are_told(tmp_path: Path) -> None:
    """
    学習の途中で読んだファイルが書き換えられていれば, 学習に使った中身と違う
    かもしれないと知らせ, 読まなかったものは知らせないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    put(project, "env.py", "wind.csv", "late/slope.txt", "late/same.dat",
        "memo.md")
    put(tmp_path, "far.csv")
    read = ReadFiles()
    read_all(read, project, "env.py", "wind.csv", "../far.csv")
    place = tmp_path / "copy"
    record = copy_environment(project, place, read, {}, [])

    # 学習の間に読んだ後で, 書き換える (env.py は読み直していない)
    read.paths.clear()
    read_all(read, project, "wind.csv", "late/slope.txt", "late/same.dat",
             "../far.csv")
    for name in ("env.py", "wind.csv", "late/slope.txt", "memo.md",
                 "../far.csv"):
        (project / name).write_text("9.0", encoding="utf-8")
    told = add_late_files(place, record, read, [])
    names = {Path(item["path"]).name for item in told}
    assert names == {"wind.csv", "slope.txt", "far.csv"}
    notice = copy_notice(told)
    assert "late/slope.txt" in notice and "学習の途中で書き換え" in notice
    written = json.loads((place / "environment.json")
                         .read_text(encoding="utf-8"))
    assert {Path(item["path"]).name
            for item in [*written["files"], *written["left_out"]]
            if item["rewritten"]} == names


def test_unreadable_files_are_skipped(tmp_path: Path) -> None:
    """
    読めないファイルや変わった文字コードのファイルがあっても, ほかのファイル
    をコピーし, 読めなかったものを知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    put(project, "env.py", "closed.py", "broken.xml", "robot/arm.stl")
    head = '<?xml version="1.0" encoding="{}"?>\n<mujoco model="腕">'
    for name, code in (("jis.xml", "Shift_JIS"), ("odd.xml", "unknown-8")):
        (project / "robot" / name).write_bytes(
            (head.format(code) + '<mesh file="arm.stl"/></mujoco>')
            .encode("shift_jis")
        )
    (project / "closed.py").chmod(0)
    if os.access(project / "closed.py", os.R_OK):
        pytest.skip("どのファイルも読める利用者")
    read = ReadFiles()
    read_all(read, project, "env.py")
    record = copy_environment(project, tmp_path / "copy", read, {}, [])
    assert {item["path"] for item in record["files"]} == {
        "env.py", "robot/jis.xml", "robot/arm.stl"
    }
    assert reasons(record) == {
        "closed.py": (False, "failed"), "broken.xml": (False, "unknown"),
        "odd.xml": (False, "unknown")
    }
    assert "closed.py を読めなかったので" in copy_notice(record["left_out"])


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
    assert "customers.csv、labels.xml は、環境が使うか分からない" in log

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


def test_training_starts_are_kept(tmp_path: Path) -> None:
    """
    回をまたいで状態を持つ環境でも, 調べるために学習の始まりをずらさないこと
    と, model.py が先に環境を読み込んでも, そのとき読んだデータまでコピーする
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
    project = tmp_path / "project"
    make_project(policy_problem(None), project)
    rewrite_env(project)
    env = project / "env.py"
    code = env.read_text(encoding="utf-8")
    assert code.count("        self.steps = 0\n        result = ") == 1
    env.write_text(code.replace("class ProjectEnv", (
        "LEVEL = open('level.txt').read()\n\n\nclass ProjectEnv"
    )).replace("        self.steps = 0\n        result = ", (
        "        self.steps = 0\n"
        "        self.count = getattr(self, 'count', 0) + 1\n"
        "        with open('starts.log', 'a') as file:\n"
        "            file.write(f'{id(self)} {self.count} {seed}\\n')\n"
        "        result = "
    )), encoding="utf-8")
    (project / "level.txt").write_text("3", encoding="utf-8")
    model = project / "model.py"
    model.write_text(model.read_text(encoding="utf-8").replace(
        "import torch\n", "from env import ProjectEnv  # noqa: F401\n"
        "import torch\n", 1
    ), encoding="utf-8")
    run = train(project)

    # 初めの 1 回は調べるための環境, 次は学習用の環境の 1 回目
    starts = [line.split() for line in
              (project / "starts.log").read_text().splitlines()]
    assert starts[0][1:] == ["1", "0"] and starts[1][1:] == ["1", "0"]
    files = {item["path"] for item in copy_list(run)["files"]
             if item["read"]}
    assert {"env.py", "level.txt"} <= files


def test_environment_outside_project(tmp_path: Path) -> None:
    """
    自作の環境のファイルがプロジェクトの中に無ければ, コピーしていないことを
    画面にも知らせるのを確かめる関数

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
    make_project(policy_problem(None), project)
    rewrite_env(project)
    shared = tmp_path / "shared"
    shared.mkdir()
    shutil.move(project / "env.py", shared / "env.py")
    done = subprocess.run(
        [sys.executable, "train.py", *SHORT], cwd=project,
        capture_output=True, text=True, timeout=600,
        env={**os.environ, "PYTHONPATH": str(shared)}
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "を書いたファイルを、実験にコピーできませんでした" in done.stdout
    assert "env.py はプロジェクトの外にあるので" in done.stdout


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
    # 現場と学習の回数のことは, いつも入る
    always = environment_limits(100)
    assert len(always) == 2
    assert "実際の現場" in always[0] and "学習し直しても" in always[1]
    assert environment_limits(100, starts=100) == always

    # 当てはまるものだけを足す
    for given, word in [
        ({"extended": True}, "100 回に増やして"),
        ({"extended": True}, "2 倍ほど"),
        ({"compared": 3}, "3 個の方策"), ({"starts": 4}, "4 通り"),
        ({"repeated": False}, "動かすたびに"),
        ({"copied_late": True}, "学習が終わった後にコピー"),
        ({"changed": ["wind.csv", "mujoco"]}, "wind.csv、mujoco が"),
    ]:
        limits = environment_limits(100, **given)
        assert limits[:2] == always and len(limits) == 3
        assert word in limits[2]
