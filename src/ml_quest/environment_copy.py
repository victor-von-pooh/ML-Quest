"""
学習に使った環境のファイルを, 実験にコピーする

ML-Quest が方策を学ぶプロジェクトに書き出し, train.py が呼ぶ. 後で環境を
書き換えても, 学習したときの環境で前の方策と今の方策を比べられるように残す.
書き足す所は無い

- コピーするもの: 環境が読んだファイル, Python のコード, シミュレータが読む
  ロボットや物の形のファイル
- コピーせずに名前を残すもの: 大きいファイル, プロジェクトの外のファイル,
  鍵や認証の情報が入っていそうなファイル, 環境が使うか分からないファイル

実験の environment/ に, プロジェクトと同じ並びのコピー (files/) と, 一覧
(environment.json) を置く. 一覧の項目は次のとおり

- format_version: 一覧の形のバージョン (1)
- env_id, entry_point: 環境の登録名か, 自作の環境の場所 (使わないほうは null)
- max_episode_steps, success_key: 1 エピソードの歩数の上限と, 成功を知らせる
  info の名前
- copied_late: 学習が終わった後にコピーしたか
- project_dir: コピー元のプロジェクトのディレクトリ
- files, left_out: コピーしたファイルと, しなかったファイル (file_record).
  left_out_count は, コピーしなかったファイルの全ての数
- packages: 環境が使うライブラリのバージョン
"""
from functools import partial
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import sysconfig
from typing import Any, Optional
from xml.etree import ElementTree

# コピーを置くディレクトリの中の, ファイルのコピーと一覧の名前
COPY_DIR = "files"
COPY_LIST = "environment.json"

# コピーする大きさの合計の上限 (バイト) と, コピーしなかったファイルを一覧に
# 残す数の上限 (実験ごとに残るので, 大きなデータはコピーしない)
COPY_LIMIT = 50 * 1024 ** 2
LIST_LIMIT = 100

# 環境のファイルとみなさない, OS のファイルの場所とライブラリ (開発中の場所
# から読み込むことがあるもの)
SYSTEM_DIRS = ("/System", "/Library", "/usr", "/etc", "/private/etc", "/dev",
               "/proc", "/sys")
LIBRARIES = ("ml_found", "ml_modelcontrol")

# プロジェクトの雛形と一緒に書き出した, 環境が使わないファイルと設定の場所
PROJECT_FILES = ("train.py", "environment_copy.py", "README.md",
                 "problem.yaml", "models/policy.yaml")
PROJECT_DIRS = ("configs",)

# 鍵や認証の情報が入っていそうなファイルの名前の語と拡張子 (環境が読んでも
# コピーしない. 実験は人に渡すことがあるため)
SECRET_WORDS = {"secret", "secrets", "credential", "credentials", "password",
                "passwords", "passwd", "token", "tokens", "apikey", "rsa",
                "ed25519"}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".env", ".keystore"}

# シミュレータが読むモデルのファイル (MuJoCo, URDF, SDF) の拡張子と, 一番外の
# 要素の名前
MODEL_SUFFIXES = {".xml", ".urdf", ".sdf", ".mjcf"}
MODEL_TAGS = ("mujoco", "mujocoinclude", "robot", "sdf")

# 環境が読むのに, コピーしなかった理由の通知
LEFT_REASONS = {
    "large": "環境が読む {names} は大きいので、実験にコピーしていません。",
    "secret": "環境が読む {names} は鍵や認証の情報が入っているかもしれない"
              "ので、実験にコピーしていません。",
    "outside": "環境が読む {names} はプロジェクトの外にあるので、実験に"
               "コピーしていません。",
}


class ReadFiles:
    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(ReadFiles, self).__init__()

        # 読んだファイル, 記録しているか, 先に読み込んであるモジュールを保存
        self.paths = set()
        self.active = False
        self.loaded = set(sys.modules)
        sys.addaudithook(self.note)

    def __enter__(self) -> "ReadFiles":
        """
        記録を始める関数

        Parameters
        ----------
        None

        Returns
        ----------
        self: ReadFiles
            この記録
        """
        self.active = True

        return self

    def __exit__(self, *error: Any) -> None:
        """
        記録を止める関数

        Parameters
        ----------
        *error: Any
            with の中の例外 (使わない)

        Returns
        ----------
        None
        """
        self.active = False

    def note(self, event: str, args: tuple) -> None:
        """
        開いたファイルの場所を記録する関数 (Python が開くたびに呼ぶ)

        Parameters
        ----------
        event: str
            出来事の名前 (ファイルを開いたときは open)
        args: tuple
            出来事の引数 (open は場所, モード, フラグ)

        Returns
        ----------
        None
        """
        # 番号で開いたファイルと, 書くために開いたファイルは除く
        if not self.active or event != "open":
            return
        path, _, flags = args
        if not isinstance(path, (str, bytes)) or (
            flags & (os.O_WRONLY | os.O_RDWR)
        ):
            return
        self.paths.add(os.path.abspath(os.fsdecode(path)))


def file_record(
    path: Path, name: str, read: bool, reason: Optional[str] = None
) -> dict:
    """
    ファイルの一覧の 1 件を作る関数

    Parameters
    ----------
    path: Path
        ファイル
    name: str
        一覧に書く場所
    read: bool
        環境が読んだと分かっているか
    reason: Optional[str] = None
        コピーしなかった理由 (LEFT_REASONS のキー. コピーしたなら None)

    Returns
    ----------
    record: dict
        path, read, reason, size (バイト), modified (更新した時刻), sha256
        (読んでいないファイルと, 鍵が入っていそうなファイルは None)
    """
    # 後で書き換えたかを見分けるハッシュ. 大きなファイルは少しずつ読む
    digest = None
    if read and reason != "secret":
        total = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(partial(file.read, 1024 ** 2), b""):
                total.update(block)
        digest = total.hexdigest()
    state = path.stat()
    record = {"path": name, "read": read, "reason": reason,
              "size": state.st_size, "modified": state.st_mtime_ns,
              "sha256": digest}

    return record


def split_read(
    project: Path, paths: set[str]
) -> tuple[list[Path], list[Path]]:
    """
    環境が読んだファイルを, プロジェクトの中と外に分ける関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    paths: set[str]
        読んだファイルの絶対の場所

    Returns
    ----------
    inside: list[Path]
        プロジェクトの中のファイル (プロジェクトのディレクトリからの場所)
    outside: list[Path]
        外のファイル (ライブラリ, OS のファイル, 隠しフォルダの中は除く)
    """
    # ライブラリの場所
    libraries = [Path(place).resolve()
                 for place in sysconfig.get_paths().values()]
    libraries += [Path(place) for place in SYSTEM_DIRS]
    for name in LIBRARIES:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.origin:
            libraries.append(Path(spec.origin).resolve().parent)

    # 先にコンパイルしてあるモジュール (.pyc) は元のファイル. プロジェクトに
    # 置いた仮想環境の中のライブラリも除く
    inside, outside = set(), set()
    for text in paths:
        path = Path(text)
        if path.suffix == ".pyc" and path.parent.name == "__pycache__":
            path = Path(importlib.util.source_from_cache(text))
        real = path.resolve()
        if not path.is_file() or any(real.is_relative_to(place)
                                     for place in libraries):
            continue
        if path.is_relative_to(project):
            inside.add(path.relative_to(project))
        elif real.is_relative_to(project):
            inside.add(real.relative_to(project))
        elif not any(part.startswith(".") for part in real.parts):
            outside.add(real)

    return sorted(inside), sorted(outside)


def may_hold_secret(path: Path) -> bool:
    """
    鍵や認証の情報が入っていそうなファイルかを, 名前で見分ける関数

    Parameters
    ----------
    path: Path
        プロジェクトのディレクトリからの場所

    Returns
    ----------
    secret: bool
        . で始まる名前 (.env など) か, 鍵らしい名前や拡張子か
    """
    # tokenizer.py などを取り違えないように, 語に区切って比べる
    hidden = any(part.startswith(".") for part in path.parts)
    words = set(re.split("[^a-z0-9]+", path.stem.lower()))
    secret = (hidden or path.suffix.lower() in SECRET_SUFFIXES
              or bool(words & SECRET_WORDS))

    return secret


def project_files(project: Path, results: list[Path]) -> list[Path]:
    """
    環境が使うかもしれない, プロジェクトの中のファイルを集める関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    results: list[Path]
        実験の結果を置くディレクトリ

    Returns
    ----------
    files: list[Path]
        プロジェクトのディレクトリからの場所 (実験の結果, 仮想環境, 雛形と
        一緒に書き出した文書と設定, 鍵が入っていそうなファイルは除く)
    """
    # 中を見ない場所を除きながら, 下のディレクトリへ
    skipped = {*results, *(project / name for name in PROJECT_DIRS)}
    files = []
    for place, folders, names in os.walk(project):
        base = Path(place)
        folders[:] = [
            name for name in folders
            if not name.startswith(".") and name != "__pycache__"
            and base / name not in skipped
            and not (base / name / "pyvenv.cfg").exists()
        ]
        files += [(base / name).relative_to(project) for name in names
                  if (base / name).is_file()]
    files = [path for path in files if not may_hold_secret(path)
             and path.as_posix() not in PROJECT_FILES]

    return files


def simulator_files(project: Path, files: list[Path]) -> set[Path]:
    """
    シミュレータが読む, ロボットや物の形のファイルを選ぶ関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    files: list[Path]
        プロジェクトの中のファイル

    Returns
    ----------
    chosen: set[Path]
        MuJoCo や URDF や SDF のモデルのファイルと, その中に名前が書いて
        あるファイル (物の形や模様)
    """
    # シミュレータは Python を通さずに読むので, 読んだ記録に出ない
    chosen, named = set(), set()
    for path in files:
        if path.suffix.lower() not in MODEL_SUFFIXES:
            continue
        try:
            root = ElementTree.parse(project / path).getroot()
        except ElementTree.ParseError:
            continue
        if root.tag not in MODEL_TAGS:
            continue

        # 物の形や模様のファイルは, 属性か要素の中に名前が書いてある
        chosen.add(path)
        for node in root.iter():
            named |= {Path(value).name
                      for value in [*node.attrib.values(), node.text or ""]}
    chosen |= {path for path in files if path.name in named}

    return chosen


def copy_files(
    project: Path, place: Path, read: list[Path], others: list[Path],
    used: int = 0
) -> tuple[list[dict], list[dict]]:
    """
    プロジェクトのファイルのうち, 環境が使うものをコピーする関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    place: Path
        コピー先のディレクトリ
    read: list[Path]
        環境が読んだファイル
    others: list[Path]
        プロジェクトのほかのファイル. Python のコードと, シミュレータが読む
        ファイルだけをコピーする
    used: int = 0
        先にコピーしたファイルの大きさの合計 (バイト)

    Returns
    ----------
    files: list[dict]
        コピーしたファイルの一覧
    left: list[dict]
        コピーしなかったファイルの一覧
    """
    # 環境が読んだものを先に, 大きさの合計の上限まで
    simulator = simulator_files(project, others)
    files: list[dict] = []
    left: list[dict] = []
    for path in [*read, *sorted(set(others) - set(read))]:
        source = project / path
        name = path.as_posix()
        known = path in read
        size = source.stat().st_size
        reason = None
        if known and may_hold_secret(path):
            reason = "secret"
        elif not (known or path.suffix == ".py" or path in simulator):
            reason = "unknown"
        elif used + size > COPY_LIMIT:
            reason = "large"
        if reason:
            left.append(file_record(source, name, known, reason))
            continue
        target = place / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files.append(file_record(target, name, known))
        used += size

    return files, left


def package_versions(loaded: set[str]) -> dict[str, str]:
    """
    環境が使うライブラリのバージョンを返す関数

    Parameters
    ----------
    loaded: set[str]
        環境を作る前に読み込んであったモジュールの名前

    Returns
    ----------
    versions: dict[str, str]
        ライブラリの名前ごとのバージョン (Gymnasium と NumPy と, 環境を
        作るときに初めて読み込んだもの)
    """
    # モジュールの名前から, 配布されているライブラリの名前へ
    modules = {name.split(".")[0] for name in set(sys.modules) - loaded}
    owners = importlib.metadata.packages_distributions()
    names = {name for module in {"gymnasium", "numpy", *modules}
             for name in owners.get(module, [])}
    versions = {name: importlib.metadata.version(name)
                for name in sorted(names)}

    return versions


def copy_notice(left: list[dict]) -> str:
    """
    環境が使うのに, 実験にコピーしなかったファイルの通知を作る関数

    Parameters
    ----------
    left: list[dict]
        コピーしなかったファイルの一覧

    Returns
    ----------
    notice: str
        通知の文 (無ければ空)
    """
    # 理由ごとに名前を挙げる (使うか分からないものは一覧と train.log だけ)
    notice = ""
    for reason, text in LEFT_REASONS.items():
        names = [item["path"] for item in left if item["reason"] == reason]
        if names:
            notice += text.format(names=shown_names(names))
    if notice:
        notice += ("書き換えたり消したりすると、この方策を学習したときと同じ"
                   "環境で動かせなくなります。")

    return notice


def shown_names(names: list[str]) -> str:
    """
    通知に出すファイルの名前を並べる関数

    Parameters
    ----------
    names: list[str]
        ファイルの名前

    Returns
    ----------
    text: str
        初めの 5 つと, それより多ければ全ての数
    """
    more = f" など {len(names)} 個" if len(names) > 5 else ""
    text = "、".join(names[:5]) + more

    return text


def write_copy_list(place: Path, record: dict) -> None:
    """
    環境のコピーの一覧を書く関数

    Parameters
    ----------
    place: Path
        コピーを置くディレクトリ
    record: dict
        一覧 (left_out は多ければ初めの LIST_LIMIT 件だけを書く)

    Returns
    ----------
    None
    """
    # 環境が読んだと分かっているものを先に
    left = sorted(record["left_out"], key=lambda item: not item["read"])
    text = json.dumps({
        **record, "left_out": left[:LIST_LIMIT], "left_out_count": len(left)
    }, ensure_ascii=False, indent=2)
    (place / COPY_LIST).write_text(text, encoding="utf-8")


def copy_environment(
    project: Path, place: Path, read: ReadFiles, details: dict[str, Any],
    results: list[Path]
) -> dict:
    """
    環境のファイルをコピーして, 一覧を書く関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    place: Path
        コピーを置くディレクトリ (無ければ作る)
    read: ReadFiles
        環境を作って初めの状態にする間に読んだファイルの記録
    details: dict[str, Any]
        一覧に残す環境の名前と条件
    results: list[Path]
        実験の結果を置くディレクトリ (中のファイルは, 環境が読んだものだけを
        コピーする)

    Returns
    ----------
    record: dict
        コピーの一覧 (files, left_out, packages と, 渡した名前と条件)
    """
    # Gymnasium に登録された環境で, プロジェクトのファイルを読んでいなければ,
    # 名前とバージョンだけを残す
    project = project.resolve()
    inside, outside = split_read(project, read.paths)
    others = project_files(project, results) if inside else []
    place.mkdir(parents=True, exist_ok=True)
    files, left = copy_files(project, place / COPY_DIR, inside, others)
    left += [file_record(path, str(path), True, "outside")
             for path in outside]
    record = {
        "format_version": 1, **details, "project_dir": str(project),
        "files": files, "left_out": left,
        "packages": package_versions(read.loaded),
    }
    write_copy_list(place, record)

    return record


def add_late_files(
    place: Path, record: dict, read: ReadFiles, results: list[Path]
) -> list[dict]:
    """
    環境が学習の途中で初めて読んだファイルを, コピーに足す関数

    Parameters
    ----------
    place: Path
        コピーを置いたディレクトリ
    record: dict
        学習の前のコピーの一覧
    read: ReadFiles
        学習の間に読んだファイルも入った記録
    results: list[Path]
        実験の結果を置くディレクトリ (学習の間は ML-Found も中を読むので,
        ここのファイルは足さない)

    Returns
    ----------
    left: list[dict]
        途中で初めて読んだもののうち, コピーしなかったファイルの一覧
    """
    # 学習の前に, 読んだと分かっていたか, コピーしてあったものは除く
    project = Path(record["project_dir"])
    inside, outside = split_read(project, read.paths)
    known = {item["path"] for item in [*record["files"], *record["left_out"]]
             if item["read"] or item["reason"] is None}
    places = [folder.resolve() for folder in results]
    late = [path for path in inside if path.as_posix() not in known
            and not any((project / path).resolve().is_relative_to(folder)
                        for folder in places)]
    far = [path for path in outside if str(path) not in known
           and not any(path.is_relative_to(folder) for folder in places)]
    if not late and not far:
        return []

    # 使うか分からないとしていたファイルは, 読んだファイルとして書き直す
    names = {path.as_posix() for path in late}
    used = sum(item["size"] for item in record["files"])
    files, left = copy_files(project, place / COPY_DIR, late, [], used)
    left += [file_record(path, str(path), True, "outside") for path in far]
    kept = [item for item in record["left_out"] if item["path"] not in names]
    write_copy_list(place, {
        **record, "files": record["files"] + files, "left_out": kept + left
    })

    return left
