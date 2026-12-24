"""
実験のディレクトリの評価のファイル (evaluations/trivial_<分割>.json と
損の差の表 decision_<分割>.json. 無ければ比べる相手との差の表) を読んで,
結果の良し悪しを判定する

判定の計算と文は ml_quest.verdict が持ち, ここは評価のファイルを安全に読んで
評価の表にして渡す. ML-Dashboard と ML-Provide が同じ読み方をするため, 読み方
の決まりはこのモジュールだけが持つ

- evaluations/ とファイルはリンクを辿らず (O_NOFOLLOW), 待たずに
  (O_NONBLOCK) 開き, 開いたものが普通のファイルかを確かめてから読む
- 1 つのファイルは MAX_EVALUATION_BYTES まで. 超えるファイルは飛ばす
- 一時ファイル (. で始まる) とディレクトリは数えず, 名前の順に読む
- 壊れた JSON, 辞書でない JSON, 形か名前の合わないファイルは飛ばす
"""

import json
import math
import os
import re
import stat
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import yaml

from ml_quest.problem import count_unit, upgrade_problem
from ml_quest.verdict import (
    DECISION_EVALUATIONS,
    NOT_RECORDED,
    UNREADABLE,
    UNTESTED_EVALUATION,
    VERDICT_EVALUATIONS,
    Evaluation,
    Verdict,
    ROW_UNIT,
    unknown,
    verdict_of,
)

# 評価の保存場所のディレクトリ (実験のディレクトリから)
EVALUATIONS_DIR = "evaluations"

# 実験にコピーした問題の設定のファイルと, 読む大きさの上限 (判定の文で
# 数える単位を決めるためだけに読む)
RUN_PROBLEM_FILE = "problem.yaml"
MAX_PROBLEM_BYTES = 1024 * 1024

# 読む評価のファイルの大きさの上限 (ML-Found の MAX_EVALUATION_BYTES と同じ値.
# このライブラリは ML-Found に依存しないので値をコピーする)
MAX_EVALUATION_BYTES = 20 * 1024 * 1024

# trivial_<分割> の表が無いときに, 比べる相手との差の表を探して読む評価の
# ファイルの数の上限 (名前の順に先頭から). 進捗の GET のたびに evaluations/
# の全てを見ないため. ML-Quest の雛形が書く評価は数個なので足りる
MAX_COMPARE_FILES = 64

# 差の表を探して読んだ結果のキャッシュ. キーはファイルの場所, デバイス,
# i-node, 大きさ, 更新の時刻 (mtime と ctime) と, 大文字と小文字だけが違う
# 名前が他にあるか.
# 値は 1 行の表の評価か None (差の表になれないファイル). 変わっていない
# ファイルを進捗の GET のたびに読み直さないため. 上限を超えたら空にする
COMPARE_CACHE: dict[tuple[Any, ...], Optional[Evaluation]] = {}
MAX_COMPARE_CACHE = 1024

# キャッシュに無いことを表す値 (値の None は「差の表になれない」の意味)
MISSING = object()

# 1 つの評価で残す行の上限 (多い場合は先頭だけ)
MAX_EVALUATION_ROWS = 2000

# 評価の名前の決まり (ML-Found の docs/FORMAT.md)
EVALUATION_NAME = re.compile(r"[A-Za-z0-9_@-][A-Za-z0-9_.@-]*")

# 評価のファイルを, リンクを辿らず (O_NOFOLLOW) 待たずに (O_NONBLOCK) 開くフラグと,
# ディレクトリをリンクを辿らずに開くフラグ. フラグの無い環境では 0
FILE_FLAGS = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)
DIR_FLAGS = (
    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
)


def text_or_none(value: Any) -> Optional[str]:
    """
    文字の値だけを取り出す関数

    Parameters
    ----------
    value: Any
        ファイルの値

    Returns
    ----------
    text: Optional[str]
        空でない文字, それ以外は None
    """
    text = value if isinstance(value, str) and value != "" else None

    return text


def to_cell(value: Any) -> Any:
    """
    評価の表の値を, 判定に渡す値にする関数

    Parameters
    ----------
    value: Any
        JSON の値

    Returns
    ----------
    cell: Any
        数, 文字, 真偽値, None. nan と無限大は None, 辞書や並びは文字
    """
    cell: Any
    if value is None or isinstance(value, (bool, int, str)):
        cell = value
    elif isinstance(value, float):
        cell = value if math.isfinite(value) else None
    else:
        cell = json.dumps(value, ensure_ascii=False, default=str)

    return cell


def has_evaluation_shape(data: dict[str, Any]) -> bool:
    """
    評価のファイルの中身の形 (名前, 列, 行) を確かめる関数

    Parameters
    ----------
    data: dict[str, Any]
        evaluations/<名前>.json の中身

    Returns
    ----------
    shaped: bool
        名前 (空でない文字), 列 (文字のリスト), 行 (辞書のリスト) を
        持つかどうか
    """
    columns = data.get("columns")
    rows = data.get("rows")
    shaped = (
        text_or_none(data.get("name")) is not None
        and isinstance(columns, list)
        and all(isinstance(column, str) for column in columns)
        and isinstance(rows, list)
        and all(isinstance(row, dict) for row in rows)
    )

    return shaped


def same_file(first: Path, second: Path) -> bool:
    """
    2 つのパスが同じ普通のファイルを指すかを判定する関数

    Parameters
    ----------
    first: Path
        1 つ目のパス
    second: Path
        2 つ目のパス

    Returns
    ----------
    same: bool
        どちらもリンクでない普通のファイルで, デバイスと i-node が同じか
    """
    try:
        first_stat = first.lstat()
        second_stat = second.lstat()
    except OSError:
        return False
    same = (
        stat.S_ISREG(first_stat.st_mode)
        and (first_stat.st_dev, first_stat.st_ino)
        == (second_stat.st_dev, second_stat.st_ino)
    )

    return same


def evaluation_problem(
    folder: Optional[Path], stem: str, data: dict[str, Any]
) -> Optional[str]:
    """
    評価のファイルの形と名前の問題を返す関数

    Parameters
    ----------
    folder: Optional[Path]
        evaluations/ (大文字と小文字を区別しない保存場所で, 名前の大文字と
        小文字だけが違う同じファイルを確かめるため. None なら確かめない)
    stem: str
        ファイルの名前 (.json を除く)
    data: dict[str, Any]
        evaluations/<名前>.json の中身

    Returns
    ----------
    problem: Optional[str]
        形が違う, 中の name がファイルの名前と違う, 名前が決まりに合わない
        のどれか. 問題が無ければ None
    """
    if not has_evaluation_shape(data):
        return "形が違います"
    name: str = data["name"]

    # 大文字と小文字だけが違い, 同じファイルを指す名前は同じ名前とみなす
    same = name == stem or (
        folder is not None and name.casefold() == stem.casefold()
        and EVALUATION_NAME.fullmatch(name) is not None
        and same_file(folder / f"{stem}.json", folder / f"{name}.json")
    )
    problem: Optional[str] = None
    if not same:
        problem = "中の name がファイルの名前と違います"
    elif EVALUATION_NAME.fullmatch(name) is None:
        problem = "名前が決まりに合っていません"

    return problem


def to_evaluation(data: dict[str, Any]) -> Evaluation:
    """
    形を確かめた評価のファイルの中身を, 判定に渡す形にする関数

    Parameters
    ----------
    data: dict[str, Any]
        evaluation_problem で問題の無かった evaluations/<名前>.json の中身

    Returns
    ----------
    evaluation: Evaluation
        列だけに絞った行を持つ評価 (曲線は横軸の列がある場合だけ)
    """
    columns: list[str] = data["columns"]
    rows: list[dict[str, Any]] = data["rows"]
    x = text_or_none(data.get("x"))
    kind = (
        "curve" if data.get("kind") == "curve" and x in columns else "table"
    )
    kept = [
        {column: to_cell(row.get(column)) for column in columns}
        for row in rows[:MAX_EVALUATION_ROWS]
    ]
    # 向きは表にある列の higher か lower だけ (他の欄は無視する)
    raw_better = data.get("better")
    better = {
        column: value for column, value in raw_better.items()
        if column in columns and value in ("higher", "lower")
    } if isinstance(raw_better, dict) else {}
    evaluation = Evaluation(
        name=data["name"], split=text_or_none(data.get("split")),
        kind=kind, rows=kept, total_rows=len(rows), columns=list(columns),
        better=better, baseline=text_or_none(data.get("baseline")),
        guard=data.get("guard") is True
    )

    return evaluation


def can_use_dir_fd() -> bool:
    """
    ディレクトリをリンクを辿らずに開き, dir_fd から開けるかを判定する関数

    Parameters
    ----------
    None

    Returns
    ----------
    usable: bool
        os.open が dir_fd を使え, O_NOFOLLOW があるか (Windows などは偽)
    """
    usable = os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW")

    return usable


def dir_identity(folder: Path) -> Optional[tuple[int, int]]:
    """
    リンクでないディレクトリのデバイスと i-node を返す関数

    Parameters
    ----------
    folder: Path
        ディレクトリ

    Returns
    ----------
    identity: Optional[tuple[int, int]]
        デバイスと i-node. リンクか, ディレクトリでないか, 無ければ None
    """
    try:
        folder_stat = folder.lstat()
    except OSError:
        return None
    identity = (
        (folder_stat.st_dev, folder_stat.st_ino)
        if stat.S_ISDIR(folder_stat.st_mode) else None
    )

    return identity


def open_plain_dir(folder: Path) -> Optional[int]:
    """
    ディレクトリをリンクを辿らずに開く関数

    Parameters
    ----------
    folder: Path
        ディレクトリ

    Returns
    ----------
    dir_fd: Optional[int]
        開いたディレクトリ. dir_fd を使えない環境と開けない場合は None
    """
    dir_fd: Optional[int] = None
    if not can_use_dir_fd():
        return dir_fd
    try:
        dir_fd = os.open(folder, DIR_FLAGS)
    except (OSError, NotImplementedError):
        dir_fd = None

    return dir_fd


def read_plain_file(
    path: Path, dir_fd: Optional[int], limit: int
) -> Optional[bytes]:
    """
    普通のファイルを, 上限の大きさまで読む関数

    確かめてから読むまでの間にリンクや FIFO に替わっても, 外のファイルを読まず,
    読み込みで待ち続けないように, リンクを辿らず待たずに開き, 開いたものが普通の
    ファイルかを確かめてから読む. dir_fd を使えない環境では, lstat で
    確かめたファイルと開いたファイルが同じかも比べる

    Parameters
    ----------
    path: Path
        ファイルのパス
    dir_fd: Optional[int]
        開いた親のディレクトリ (使えない環境では None)
    limit: int
        読む大きさの上限 (バイト)

    Returns
    ----------
    content: Optional[bytes]
        中身. リンク, 普通でないファイル, 上限を超えるファイル, 読めない
        ファイルは None
    """
    # 開く先 (dir_fd があれば名前, 無ければ lstat で確かめたパス)
    expected: Optional[tuple[int, int]] = None
    try:
        if dir_fd is not None:
            fd = os.open(path.name, FILE_FLAGS, dir_fd=dir_fd)
        else:
            link_stat = path.lstat()
            if not stat.S_ISREG(link_stat.st_mode):
                return None
            expected = (link_stat.st_dev, link_stat.st_ino)
            fd = os.open(path, FILE_FLAGS)
    except (OSError, NotImplementedError):
        return None

    # 上限 + 1 バイトまでの読み込み (超えれば None)
    chunks: list[bytes] = []
    total = 0
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (
            expected is not None
            and (opened.st_dev, opened.st_ino) != expected
        ):
            return None
        while total <= limit:
            chunk = os.read(fd, min(1024 * 1024, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    content = b"".join(chunks) if total <= limit else None

    return content


def verdict_file_paths(folder: Path, every: bool = False) -> list[Path]:
    """
    evaluations/ から判定に使う名前の評価のファイルを集める関数

    Parameters
    ----------
    folder: Path
        evaluations/
    every: bool = False
        真なら名前で絞らず全ての評価のファイル (比べる相手との差の表を
        探すため)

    Returns
    ----------
    files: list[Path]
        trivial_test.json と trivial_valid.json と, 損の差の表の
        decision_test.json と decision_valid.json と, 今のやり方と比べなかった
        ことの current_untested.json (current_untested.json だけなら空.
        大文字と小文字を区別しない.
        一時ファイルとディレクトリを除く. リンクは読まずに飛ばすため含める).
        evaluations/ が無いか, リンクなら空
    """
    files: list[Path] = []
    if folder.is_symlink() or not folder.is_dir():
        return files
    names = {
        f"{name}.json".casefold()
        for name, _ in VERDICT_EVALUATIONS + DECISION_EVALUATIONS
    }
    names.add(f"{UNTESTED_EVALUATION}.json".casefold())
    files = sorted(
        path for path in folder.glob("*.json")
        if (every or path.name.casefold() in names)
        and not path.name.startswith(".")
        and (path.is_symlink() or not path.is_dir())
    )

    # 今のやり方と比べなかったことの評価だけでは判定しない (差の表を探す)
    untested = f"{UNTESTED_EVALUATION}.json".casefold()
    if not every and all(path.name.casefold() == untested for path in files):
        files = []

    return files


def load_evaluations(
    folder: Path, files: list[Path], limit: int = MAX_EVALUATION_BYTES,
    names: Optional[set[str]] = None
) -> list[Evaluation]:
    """
    評価のファイルを読み, 読めて形と名前の合うものだけを返す関数

    悪いファイル (リンク, 普通でないファイル, 上限を超えるファイル, 読めない
    ファイル, JSON の辞書でないファイル, 形か名前の合わないファイル) だけを
    飛ばす

    Parameters
    ----------
    folder: Path
        evaluations/
    files: list[Path]
        verdict_file_paths が集めたファイル
    limit: int = MAX_EVALUATION_BYTES
        1 つのファイルの大きさの上限 (超えるファイルは飛ばす)
    names: Optional[set[str]] = None
        evaluations/ にあるファイルの名前 (大文字と小文字だけが違う name
        を見分けるため. None なら files の名前)

    Returns
    ----------
    evaluations: list[Evaluation]
        ファイルの名前の順の評価
    """
    # evaluations/ もリンクを辿らずに開き, 中のファイルはその dir_fd から.
    # dir_fd を使えない環境では, evaluations/ の入れ替わりをデバイスと
    # i-node で確かめる
    evaluations: list[Evaluation] = []
    dir_fd = open_plain_dir(folder)
    identity = dir_identity(folder) if dir_fd is None else None
    if dir_fd is None and (can_use_dir_fd() or identity is None):
        return evaluations
    if names is None:
        names = {path.name for path in files}
    try:
        for path in files:
            content = (
                read_plain_file(path, dir_fd, limit)
                if dir_fd is not None or dir_identity(folder) == identity
                else None
            )
            if content is None:
                continue
            try:
                data = json.loads(content.decode("utf-8"))
            except (ValueError, RecursionError):
                continue
            if not isinstance(data, dict):
                continue
            # 大文字と小文字だけが違う name は, <name>.json が別にあれば同じ
            # とみなさない (2 回数えないため)
            stem = path.stem
            problem = evaluation_problem(folder, stem, data)
            if problem is None and data["name"] != stem and (
                f"{data['name']}.json" in names
            ):
                problem = "中の name がファイルの名前と違います"
            if problem is None:
                evaluations.append(to_evaluation(data))
    finally:
        if dir_fd is not None:
            os.close(dir_fd)

    return evaluations


def compare_evaluations(folder: Path, files: list[Path]) -> list[Evaluation]:
    """
    比べる相手との差の表になれる評価 (1 行の表) を集める関数

    名前の順に先頭の MAX_COMPARE_FILES 個だけを見る. 読んだ結果は
    COMPARE_CACHE に残し, 変わっていないファイルは読み直さない. 大きさの
    上限は MAX_EVALUATION_BYTES (ML-Dashboard の評価のタブと同じ. 違うと,
    実験の画面は判定を出すのに進捗は灰になる)

    Parameters
    ----------
    folder: Path
        evaluations/
    files: list[Path]
        verdict_file_paths(folder, every=True) が集めたファイル

    Returns
    ----------
    evaluations: list[Evaluation]
        ファイルの名前の順の, 1 行の表の評価
    """
    names = {path.name for path in files}
    folded = Counter(name.casefold() for name in names)
    evaluations: list[Evaluation] = []
    for path in files[:MAX_COMPARE_FILES]:
        try:
            found = path.lstat()
        except OSError:
            continue
        key = (str(path), found.st_dev, found.st_ino, found.st_size,
               found.st_mtime_ns, found.st_ctime_ns,
               folded[path.name.casefold()] > 1)
        # 1 回だけ引いてローカル変数で使う (引いた後に別のスレッドが空に
        # しても KeyError にならないように)
        cached = COMPARE_CACHE.get(key, MISSING)
        if cached is MISSING:
            loaded = load_evaluations(folder, [path], names=names)
            cached = next((
                evaluation for evaluation in loaded
                if evaluation.kind == "table" and evaluation.total_rows == 1
            ), None)
            if len(COMPARE_CACHE) >= MAX_COMPARE_CACHE:
                COMPARE_CACHE.clear()
            COMPARE_CACHE[key] = cached
        if cached is not None:
            evaluations.append(cached)

    return evaluations


def read_verdict(run_dir: Path) -> Verdict:
    """
    実験の評価のファイル (evaluations/trivial_<分割>.json. 無ければ
    比べる相手との差の表) を読んで結果の良し悪しを判定する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    verdict: Verdict
        読めて形の合う評価で判定した結果. 悪いファイルは飛ばし, 判定に
        使う名前のファイルが無ければ記録していない. 調べられない場所や,
        深すぎる入れ子などの予期しないエラーは判定できない
    """
    folder = run_dir / EVALUATIONS_DIR
    try:
        files = verdict_file_paths(folder)
        if files:
            evaluations = load_evaluations(folder, files)
        else:
            # 比べる相手との差の表を探す (数を絞り, キャッシュを使う)
            files = verdict_file_paths(folder, every=True)
            if not files:
                return unknown(NOT_RECORDED)
            evaluations = compare_evaluations(folder, files)
    except (OSError, ValueError, RecursionError):
        return unknown(UNREADABLE)
    verdict = verdict_of(evaluations, run_unit(run_dir))

    return verdict


def run_unit(run_dir: Path) -> str:
    """
    実験にコピーした問題の設定から, 判定の文で数える単位を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    unit: str
        count_unit の単位. コピーが無い, リンクである, 大きすぎる, 読めない
        ときは行 (判定を止めないため)
    """
    content = read_plain_file(
        run_dir / RUN_PROBLEM_FILE, None, MAX_PROBLEM_BYTES
    )
    if content is None:
        return ROW_UNIT
    try:
        problem = yaml.safe_load(content.decode("utf-8"))
        version = problem.get("format_version") if isinstance(
            problem, dict
        ) else None
        if not isinstance(version, int) or isinstance(version, bool):
            return ROW_UNIT
        unit = count_unit(upgrade_problem(problem, RUN_PROBLEM_FILE))
    except (ValueError, TypeError, KeyError, AttributeError,
            RecursionError, yaml.YAMLError):
        unit = ROW_UNIT

    return unit
