"""
学習に使った環境のファイルを, 実験にコピーする

ML-Quest が方策を学ぶプロジェクトに書き出し, train.py が呼ぶ. 後で環境を
書き換えても, 学習したときの環境で前の方策と今の方策を比べられるように残す.
書き足す所は無い

- コピーするもの: 環境が読んだファイルと, 同じフォルダの同じ拡張子のファイル
  (始まりのたびに選んで読む地図など), Python のコード, シミュレータが読む
  ロボットや物の形のファイル
- コピーせずに名前を残すもの: 大きいファイル, プロジェクトの外のファイル,
  鍵や認証の情報が入っていそうなファイル, 読めないファイル, 環境が使うか
  分からないファイル

実験の environment/ に, プロジェクトと同じ並びのコピー (files/) と, 一覧
(environment.json) を置く. 一覧の項目は次のとおり

- format_version: 一覧の形のバージョン (1)
- env_id, entry_point: 環境の登録名か, 自作の環境の場所 (使わないほうは null)
- max_episode_steps, success_key: 1 エピソードの歩数の上限と, 成功を知らせる
  info の名前
- copied_late: 学習が終わった後にコピーしたか
- project_dir: コピー元のプロジェクトのディレクトリ
- files, left_out: コピーしたファイルと, しなかったファイル (file_record).
  left_out_count は, コピーしなかったファイルの全ての数 (環境が使うか分から
  ないファイルは, 多ければ一覧に全ては残さない)
- packages: 環境が使うライブラリのバージョン
"""
from functools import partial
import hashlib
import importlib.metadata
import importlib.util
from itertools import islice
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

# コピーする大きさの合計の上限 (バイト. 実験ごとに残るので, 大きなデータは
# コピーしない) と, 環境が使うか分からないファイルを一覧に残す数の上限
COPY_LIMIT = 50 * 1024 ** 2
LIST_LIMIT = 1000

# 環境のファイルとみなさない, OS のファイルの場所とライブラリ (開発中の場所
# から読み込むことがあるもの)
SYSTEM_DIRS = ("/System", "/Library", "/usr", "/etc", "/private/etc", "/dev",
               "/proc", "/sys")
LIBRARIES = ("ml_found", "ml_modelcontrol")

# 図を描くライブラリなどが書くキャッシュのフォルダ (プロジェクトの外にあれば,
# 環境のファイルとみなさない)
CACHE_DIRS = {".matplotlib", "matplotlib", "fontconfig"}

# プロジェクトのテンプレートと一緒に書き出したか, ライブラリを入れるときに使う, 環境が
# 使わないファイルと設定の場所
PROJECT_FILES = ("train.py", "environment_copy.py", "README.md",
                 "problem.yaml", "models/policy.yaml", "pyproject.toml",
                 "uv.lock", "requirements.txt")
PROJECT_DIRS = ("configs",)

# 鍵や認証の情報が入っていそうなファイルの名前の語, 語の並び, 名前の全体,
# 拡張子, フォルダの名前 (環境が読んでもコピーしない. 実験は人に渡すことが
# あるため)
SECRET_WORDS = {"secret", "secrets", "credential", "credentials", "password",
                "passwords", "passwd", "token", "tokens", "apikey", "apikeys",
                "rsa", "ed25519", "auth", "oauth", "netrc", "htpasswd"}
SECRET_PHRASES = ("service account",)
SECRET_NAMES = {"kaggle"}
SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".env", ".keystore"}
SECRET_DIRS = {"secret", "secrets", "credential", "credentials"}

# 名前の最後が key か keys のとき, 鍵とみなす拡張子と, 前にある語 (door_key.py
# や key.stl のような, 環境の中の物を外さないため)
KEY_SUFFIXES = {"", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
                ".conf", ".csv"}
KEY_WORDS = {"api", "access", "private", "ssh", "encryption", "openai",
             "anthropic", "aws", "gcp", "azure", "google", "hf"}

# シミュレータが読むモデルのファイル (MuJoCo, URDF, SDF) の拡張子と, 一番外の
# 要素の名前
MODEL_SUFFIXES = {".xml", ".urdf", ".sdf", ".mjcf"}
MODEL_TAGS = ("mujoco", "mujocoinclude", "robot", "sdf")

# コピーしなかった理由ごとの通知. 環境が読んだと分かっているものと, 使うかも
# しれないもの (外のファイルは, 読んだものだけを知らせる)
READ_REASONS = {
    "large": "環境が読む {names} は大きいので、実験にコピーしていません。",
    "secret": "環境が読む {names} は鍵や認証の情報が入っているかもしれない"
              "ので、実験にコピーしていません。",
    "outside": "環境が読む {names} はプロジェクトの外にあるので、実験に"
               "コピーしていません。",
    "failed": "環境が読む {names} を読めなかったので、実験にコピーして"
              "いません。",
}
OTHER_REASONS = {
    "large": "環境が使うかもしれない {names} は、コピーの合計が大きくなり"
             "すぎるので、実験にコピーしていません。",
    "failed": "環境が使うかもしれない {names} を読めなかったので、実験に"
              "コピーしていません。",
    "unknown": "{names} は、環境が使うか分からないので、実験にコピーして"
               "いません。",
}
KEEP_THEM = (
    "環境が使うファイルを書き換えたり消したりすると、この方策を学習したときと"
    "同じ環境で動かせなくなります。"
)
REWRITTEN = (
    "環境が使う {names} が学習の途中で書き換えられたので、学習に使った中身と"
    "実験に残した中身が違うかもしれません。"
)


class ReadFiles:
    # 記録しているものと, ファイルを開いたことを受け取るフックを付けたか. フック
    # は外せず, 増えるほど Python 全体が遅くなるので, 1 つを全ての記録で使う
    active: list["ReadFiles"] = []
    hooked = False

    def __init__(self):
        # 親クラスのコンストラクタを呼び出す
        super(ReadFiles, self).__init__()

        # 読んだファイルと, 先に読み込んであるモジュールを保存
        self.paths = set()
        self.loaded = set(sys.modules)
        if not ReadFiles.hooked:
            sys.addaudithook(ReadFiles.note)
            ReadFiles.hooked = True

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
        ReadFiles.active.append(self)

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
        ReadFiles.active.remove(self)

    @staticmethod
    def note(event: str, args: tuple) -> None:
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
        # 番号で開いたファイルと, 書くために開いたファイルは除く. 今ある
        # ファイルを読み書き両方で開いたとき (np.memmap の既定など) は残す
        if event != "open" or not ReadFiles.active:
            return
        path, _, flags = args
        if not isinstance(path, (str, bytes)) or (
            flags & (os.O_WRONLY | os.O_CREAT)
        ):
            return
        for read in ReadFiles.active:
            read.paths.add(os.path.abspath(os.fsdecode(path)))

    def forget(self, name: str) -> None:
        """
        読み込んだモジュールのファイルを, 記録から除く関数

        Parameters
        ----------
        name: str
            モジュールの名前

        Returns
        ----------
        None
        """
        spec = sys.modules[name].__spec__
        self.paths -= {os.path.abspath(place)
                       for place in (spec.origin, spec.cached) if place}

    def add_classes(self, env: Any) -> None:
        """
        環境のクラスを書いたファイルを, 読んだファイルに足す関数

        記録を始める前に読み込んであると, 環境を作っても開かないため

        Parameters
        ----------
        env: Any
            環境 (包んだ環境なら, 中の環境のクラスも足す)

        Returns
        ----------
        None
        """
        seen: list = []
        while env is not None and not any(env is item for item in seen):
            seen.append(env)
            for kind in type(env).__mro__:
                module = sys.modules.get(kind.__module__)
                place = getattr(module, "__file__", None)
                if place:
                    self.paths.add(os.path.abspath(place))
            env = getattr(env, "__dict__", {}).get("env")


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
        コピーしなかった理由 (READ_REASONS か OTHER_REASONS のキー. コピー
        したなら None)

    Returns
    ----------
    record: dict
        path, read, reason, size (バイト), modified (更新した時刻), sha256
        (読んでいないファイルと, 鍵が入っていそうなファイルと, 読めない
        ファイルは None), rewritten (学習の途中で書き換えられたか)
    """
    # 後で書き換えたかを見分けるハッシュ. 大きなファイルは少しずつ読む
    digest = None
    if read and reason != "secret":
        total = hashlib.sha256()
        try:
            with path.open("rb") as file:
                for block in iter(partial(file.read, 1024 ** 2), b""):
                    total.update(block)
            digest = total.hexdigest()
        except OSError:
            digest = None
    size, modified = file_state(path)
    record = {"path": name, "read": read, "reason": reason, "size": size,
              "modified": modified, "sha256": digest, "rewritten": False}

    return record


def file_state(path: Path) -> tuple[int, int]:
    """
    ファイルの大きさと, 更新した時刻を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    state: tuple[int, int]
        大きさ (バイト) と, 更新した時刻 (ナノ秒). 調べられなければ 0
    """
    try:
        found = path.stat()
    except OSError:
        return 0, 0
    state = (found.st_size, found.st_mtime_ns)

    return state


def library_dirs() -> list[Path]:
    """
    ライブラリと OS のファイルの場所を集める関数

    Parameters
    ----------
    None

    Returns
    ----------
    places: list[Path]
        ディレクトリ
    """
    places = [Path(place).resolve()
              for place in sysconfig.get_paths().values()]
    places += [Path(place) for place in SYSTEM_DIRS]
    for name in LIBRARIES:
        spec = importlib.util.find_spec(name)
        if spec is not None and spec.origin:
            places.append(Path(spec.origin).resolve().parent)

    return places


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
        外のファイル (ライブラリ, OS のファイル, 図を描くライブラリの
        キャッシュは除く)
    """
    # 仮想環境のフォルダや /usr/src に置いたプロジェクトもあるので, プロジェ
    # クトの中かを先に見る. 中では, 置いてある仮想環境のライブラリだけを除く
    libraries = library_dirs()
    within = [place for place in libraries
              if place != project and place.is_relative_to(project)]

    # 先にコンパイルしてあるモジュール (.pyc) は元のファイル
    inside, outside = set(), set()
    for text in paths:
        path = Path(text)
        if path.suffix == ".pyc" and path.parent.name == "__pycache__":
            path = Path(importlib.util.source_from_cache(text))
        if not path.is_file():
            continue
        real = path.resolve()
        name = next((item.relative_to(project) for item in (path, real)
                     if item.is_relative_to(project)), None)
        places = libraries if name is None else within
        if any(item.is_relative_to(place) for item in (path, real)
               for place in places):
            continue
        if name is not None:
            inside.add(name)
        elif not CACHE_DIRS & set(real.parts):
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
    # tokenizer.py や key_points.json を取り違えないように, 語に区切って比べる
    # (accessToken のような, 大文字の区切りも)
    hidden = any(part.startswith(".") for part in path.parts)
    folders = {part.lower() for part in path.parts[:-1]}
    spaced = re.sub("([a-z0-9])([A-Z])", r"\1 \2", path.stem).lower()
    words = [word for word in re.split("[^a-z0-9]+", spaced) if word]
    phrase, suffix = " ".join(words), path.suffix.lower()
    ends = bool(words) and words[-1] in ("key", "keys") and (
        suffix in KEY_SUFFIXES or bool(KEY_WORDS & set(words))
    )
    secret = (hidden or ends or suffix in SECRET_SUFFIXES
              or bool(folders & SECRET_DIRS)
              or bool(SECRET_WORDS & set(words)) or phrase in SECRET_NAMES
              or any(item in phrase for item in SECRET_PHRASES))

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
        プロジェクトのディレクトリからの場所 (実験の結果, 仮想環境, テンプレートと
        一緒に書き出した文書と設定, 鍵が入っていそうなファイルは除く)
    """
    # 中を見ない場所を除きながら, 下のディレクトリへ
    skipped = {*results, *(project / name for name in PROJECT_DIRS),
               *library_dirs()}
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
        root = read_model(project / path)
        if root is None or root.tag not in MODEL_TAGS:
            continue

        # 物の形や模様のファイルは, 属性か要素の中に名前が書いてある
        chosen.add(path)
        for node in root.iter():
            named |= {Path(value).name
                      for value in [*node.attrib.values(), node.text or ""]}
    chosen |= {path for path in files if path.name in named}

    return chosen


def read_model(path: Path) -> Optional[ElementTree.Element]:
    """
    XML のファイルを読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    root: Optional[ElementTree.Element]
        一番外の要素 (XML として読めなければ None)
    """
    try:
        content = path.read_bytes()
        try:
            root = ElementTree.fromstring(content)
        except ValueError:
            # (Shift_JIS のような文字コードは, 文字に直してから読む)
            head = re.match(rb"\s*<\?xml[^>]*?encoding=.([\w.-]+)[^>]*>",
                            content)
            if head is None:
                return None
            text = content[head.end():].decode(head[1].decode())
            root = ElementTree.fromstring(text)
    except (OSError, ValueError, LookupError, ElementTree.ParseError):
        return None

    return root


def near_files(paths: list[Path]) -> list[Path]:
    """
    外のファイルと同じフォルダにある, 同じ拡張子のファイルを集める関数

    Parameters
    ----------
    paths: list[Path]
        環境が読んだ, プロジェクトの外のファイル

    Returns
    ----------
    near: list[Path]
        ほかのファイル (フォルダと拡張子ごとに LIST_LIMIT 個まで)
    """
    near: list[Path] = []
    for folder, suffix in sorted({(path.parent, path.suffix)
                                  for path in paths}):
        try:
            found = (item for item in folder.iterdir()
                     if item.suffix == suffix and item.is_file()
                     and item not in paths)
            near += islice(found, LIST_LIMIT)
        except OSError:
            continue

    return sorted(near)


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
        ファイルと, 環境が読んだものと同じフォルダの同じ拡張子のファイル
        だけをコピーする
    used: int = 0
        先にコピーしたファイルの大きさの合計 (バイト)

    Returns
    ----------
    files: list[dict]
        コピーしたファイルの一覧
    left: list[dict]
        コピーしなかったファイルの一覧
    """
    # 環境が読んだもの, コードとシミュレータが読むもの, 同じフォルダのものの
    # 順に, 大きさの合計の上限まで
    simulator = simulator_files(project, others)
    kinds = {(path.parent, path.suffix) for path in read}
    ranks = {path: 1 if path.suffix == ".py" or path in simulator
             else 2 if (path.parent, path.suffix) in kinds else 3
             for path in others}
    ranks.update(dict.fromkeys(read, 0))
    files: list[dict] = []
    left: list[dict] = []
    for path in sorted(ranks, key=lambda item: (ranks[item], item)):
        source, target = project / path, place / path
        name, known = path.as_posix(), ranks[path] == 0
        size, _ = file_state(source)
        reason = None
        if known and may_hold_secret(path):
            reason = "secret"
        elif ranks[path] == 3:
            reason = "unknown"
        elif used + size > COPY_LIMIT:
            reason = "large"
        else:
            # 読めないファイルがあっても, ほかのファイルはコピーする
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            except OSError:
                target.unlink(missing_ok=True)
                reason = "failed"
        if reason:
            left.append(file_record(source, name, known, reason))
            continue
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


def copy_notice(items: list[dict]) -> str:
    """
    環境が使うのに, 実験にコピーしなかったファイルの通知を作る関数

    Parameters
    ----------
    items: list[dict]
        コピーしなかったファイルと, 学習の途中で書き換えられたファイルの一覧

    Returns
    ----------
    notice: str
        通知の文 (無ければ空)
    """
    # 理由ごとに名前を挙げる
    notice = ""
    for read, reasons in ((True, READ_REASONS), (False, OTHER_REASONS)):
        for reason, text in reasons.items():
            names = [item["path"] for item in items
                     if item["read"] is read and item["reason"] == reason]
            if names:
                notice += text.format(names=shown_names(names))
    if notice:
        notice += KEEP_THEM
    names = [item["path"] for item in items if item["rewritten"]]
    if names:
        notice += REWRITTEN.format(names=shown_names(names))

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
        一覧 (環境が使うか分からないファイルは, 初めの LIST_LIMIT 件だけを
        書く)

    Returns
    ----------
    None
    """
    # 環境が読んだと分かっているものを先に
    left = sorted(record["left_out"], key=lambda item: not item["read"])
    unknown = [item for item in left if item["reason"] == "unknown"]
    shown = [item for item in left if item["reason"] != "unknown"]
    text = json.dumps({
        **record, "left_out": shown + unknown[:LIST_LIMIT],
        "left_out_count": len(left)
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
    left += outside_records(outside)
    record = {
        "format_version": 1, **details, "project_dir": str(project),
        "files": files, "left_out": left,
        "packages": package_versions(read.loaded),
    }
    write_copy_list(place, record)

    return record


def outside_records(paths: list[Path]) -> list[dict]:
    """
    プロジェクトの外のファイルの一覧を作る関数

    Parameters
    ----------
    paths: list[Path]
        環境が読んだ, 外のファイル

    Returns
    ----------
    records: list[dict]
        読んだファイルと, 同じフォルダの同じ拡張子のファイル (後で環境が
        初めて読んだときに, 学習のときと同じ中身かを確かめられるように)
    """
    records = [
        file_record(path, str(path), read,
                    "secret" if may_hold_secret(Path(path.name))
                    else "outside")
        for read, found in ((True, paths), (False, near_files(paths)))
        for path in found
    ]

    return records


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
        学習の間に読んだファイルの記録
    results: list[Path]
        実験の結果を置くディレクトリ (学習の間は ML-Found も中を読むので,
        ここのファイルは足さない)

    Returns
    ----------
    told: list[dict]
        使う人に知らせるもの (途中で初めて読んで, コピーしなかったファイルと,
        学習の途中で書き換えられたファイル) の一覧
    """
    # 読んだもののうち, 実験の結果でないもの
    project = Path(record["project_dir"])
    inside, outside = split_read(project, read.paths)
    places = [folder.resolve() for folder in results]
    found = {name: path for name, path in [
        *((path.as_posix(), project / path) for path in inside),
        *((str(path), path) for path in outside)
    ] if not any(path.resolve().is_relative_to(folder) for folder in places)}

    # 学習の前に, 読んだと分かっていたか, コピーしてあったもの. 学習の途中で
    # 書き換えられていれば, どちらの中身で学習したか分からない
    before = {item["path"]: item
              for item in [*record["files"], *record["left_out"]]}
    known = {name for name, item in before.items()
             if item["read"] or item["reason"] is None}
    changed = {name for name in known & set(found)
               if is_rewritten(found[name], before[name])}
    late = [path for path in inside if path.as_posix() in found
            and path.as_posix() not in known]
    far = [path for path in outside
           if str(path) in found and str(path) not in known]

    # 使うかもしれないとしてコピーしたもののうち, 学習で読んだもの
    copied = [
        file_record(place / COPY_DIR / item["path"], item["path"], True)
        if item["path"] in found and not item["read"] else item
        for item in record["files"]
    ]
    told = [item for item in [*copied, *record["left_out"]]
            if item["path"] in changed]

    # 使うか分からないとしていたファイルは, 選び直す
    unsure = [item for item in record["left_out"]
              if item["reason"] == "unknown"]
    used = sum(item["size"] for item in record["files"])
    files, left = copy_files(
        project, place / COPY_DIR, late,
        [Path(item["path"]) for item in unsure] if late else [], used
    )
    left += [item for item in outside_records(far)
             if item["read"] or item["path"] not in before]
    for item in [*files, *left]:
        first = before.get(item["path"])
        if (first is not None and item["read"]
                and is_rewritten(project / item["path"], first)):
            told.append(item)
    for item in told:
        item["rewritten"] = True
    if not late and not far and not told and copied == record["files"]:
        return []

    # 選び直しても使うか分からないものは, 学習の前の大きさと時刻のまま残す
    chosen = {item["path"] for item in [*files, *left]
              if item["reason"] != "unknown"}
    write_copy_list(place, {
        **record, "files": copied + files,
        "left_out": [
            *(item for item in record["left_out"]
              if item["path"] not in chosen),
            *(item for item in left if item["path"] in chosen)
        ]
    })
    told += [item for item in left if item["path"] in chosen
             and not item["rewritten"]]

    return told


def is_rewritten(source: Path, item: dict) -> bool:
    """
    ファイルが, 一覧を作ったときから書き換えられたかを返す関数

    Parameters
    ----------
    source: Path
        ファイル
    item: dict
        一覧の 1 件

    Returns
    ----------
    rewritten: bool
        大きさか, 更新した時刻が違うか
    """
    rewritten = file_state(source) != (item["size"], item["modified"])

    return rewritten
