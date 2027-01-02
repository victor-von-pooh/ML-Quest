"""
実験のディレクトリの評価のファイル (evaluations/trivial_<分割>.json と
損の差の表 decision_<分割>.json. 無ければ, 式を組み立てて学習した実験の表か,
グループの数と要約の表か, 比べる相手との差の表) を読んで, 結果の良し悪しを判定する

判定の計算と文は ml_quest.verdict が持ち, ここは評価のファイルを安全に読んで
評価の表にして渡す. 読み方の決まりはこのモジュールだけが持つ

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
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

from ml_quest.baseline_skeleton import EVALUATION_PREFIX, baseline_reason
from ml_quest.compose_flat import shared_rows
from ml_quest.compose_kept import kept_rows
from ml_quest.compose_tuned import tuned_rows
from ml_quest.composed import (
    COMPOSED_EVALUATIONS, COPIES_EVALUATION, FLAT_EVALUATION, KEPT_TABLE,
    RANGES_TABLE, SHARED_TABLE, STARTS_TABLE, STOPPED_TABLE, TUNED_TABLE,
    composed_reading, finite_of
)
from ml_quest.grouped import GROUPED_EVALUATIONS, grouped_reading
from ml_quest.handoff import build_stages
from ml_quest.problem import active_value, count_unit, upgrade_problem
from ml_quest.qini_interval import qini_interval, qini_value
from ml_quest.questions import PART
from ml_quest.range_ends import movable_ranges, range_rows
from ml_quest.start_rows import start_rows
from ml_quest.skeleton import (
    answers_payoff, needs_plain_rival, uncountable_reason
)
from ml_quest.verdict import (
    DECISION_EVALUATIONS,
    DIFF_ENDS,
    DIFF_SPLITS,
    MISSING_EVALUATION,
    NOT_RECORDED,
    PLAIN_ADVICE,
    PLAIN_EVALUATION,
    PLAIN_REASON,
    SILENT_ADVICE,
    SILENT_COUNT_ADVICE,
    SILENT_UNCOUNTED,
    UNCOUNTABLE_EVALUATION,
    UNREADABLE,
    UNTESTED_EVALUATION,
    VERDICT_EVALUATIONS,
    Evaluation,
    Verdict,
    ROW_UNIT,
    diff_columns,
    has_current_row,
    judged_tables,
    uncounted_row,
    unknown,
    verdict_of,
)

# 評価の保存場所のディレクトリ (実験のディレクトリから)
EVALUATIONS_DIR = "evaluations"

# 実験にコピーした問題の設定のファイルと, 読む大きさの上限 (判定の文で
# 数える単位と, 今のやり方をデータの上の決まりで答えたかを知るために読む)
RUN_PROBLEM_FILE = "problem.yaml"
MAX_PROBLEM_BYTES = 1024 * 1024

# 実験の設定と, 求めた値のファイルと, 読む大きさの上限. 求めた値は進捗の GET の
# たびに読むので, 8 万個ほどまでにする
RUN_CONFIG_FILE = "config.yaml"
MAX_CONFIG_BYTES = 1024 * 1024
SOLUTION_FILE = "solution.json"
MAX_SOLUTION_BYTES = 2 * 1024 * 1024

# 実験の状態のファイルと, 読む大きさの上限 (Early Stopping で早く終えたかを知る
# ために読む)
RUN_STATE_FILE = "run.json"
MAX_STATE_BYTES = 1024 * 1024

# 読む評価のファイルの大きさの上限 (ML-Found の MAX_EVALUATION_BYTES と同じ値.
# このライブラリは ML-Found に依存しないので値をコピーする)
MAX_EVALUATION_BYTES = 20 * 1024 * 1024

# 調整した言語モデルが書いた文の表の, ファイルの名前の始め (後ろは分割の名前)
WRITTEN_PREFIX = "written_"

# 式の実験の表を読めないときの画面の文
UNREAD_REASON = "評価の記録を読めないので、守る条件を満たしたかが分かりません。"

# trivial_<分割> の表が無いときに, 比べる相手との差の表を探して読む評価の
# ファイルの数の上限 (名前の順に先頭から). 進捗の GET のたびに evaluations/
# の全てを見ないため
MAX_COMPARE_FILES = 64

# 差の表を探して読んだ結果のキャッシュ. キーはファイルの場所, デバイス,
# i-node, 大きさ, 更新の時刻と, 大文字と小文字だけが違う名前が他にあるか. 値は
# 1 行の表の評価か None. 変わっていないファイルを進捗の GET のたびに読み直さ
# ないため. 上限を超えたら空にする
COMPARE_CACHE: dict[tuple[Any, ...], Optional[Evaluation]] = {}
MAX_COMPARE_CACHE = 1024

# 効果の見積もりの実験が書く行ごとの効果の表と, 読む列 (uplift_skeleton が書き出す
# 学習のスクリプトの EFFECTS_FILE) と, 読む大きさの上限 (約 250 万行. テスト用
# が 2 割なら, 初めて判定するときに 2 秒ほどで数え終わる)
EFFECTS_FILE = "uplift_effects.csv"
EFFECTS_COLUMNS = ("split", "effect", "treatment", "outcome")
MAX_EFFECTS_BYTES = 200 * 1024 * 1024

# 信頼区間を求める指標と, 行ごとの効果から数えた値を評価の表の値と同じとみなす幅
QINI = "qini"
QINI_TOLERANCE = 1e-6

# 行ごとの効果の表から求めた信頼区間のキャッシュ. キーは COMPARE_CACHE と同じ
# ファイルの値と分割の名前. 選び直しを進捗の GET のたびに繰り返さないため.
# 上限 (MAX_COMPARE_CACHE) を超えたら空にする
INTERVAL_CACHE: dict[tuple[Any, ...], Optional[dict[str, Any]]] = {}

# キャッシュに無いことを表す値 (値の None は「差の表になれない」か「信頼区間を
# 求められない」の意味)
MISSING = object()

# 実験にコピーした問題の設定や, 実験の設定と求めた値の形が違うときに出るエラー
# (手で直したファイルなど. 判定は止めずに, 無いものとして続ける)
PROBLEM_ERRORS = (
    ValueError, TypeError, KeyError, AttributeError, IndexError,
    RecursionError, yaml.YAMLError,
)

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
    読み込みで待ち続けないようにする. dir_fd を使えない環境では, lstat で確かめた
    ファイルと開いたファイルが同じかも比べる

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

    悪いファイルだけを飛ばす

    Parameters
    ----------
    folder: Path
        evaluations/
    files: list[Path]
        verdict_file_paths が集めたファイル
    limit: int = MAX_EVALUATION_BYTES
        1 つのファイルの大きさの上限
    names: Optional[set[str]] = None
        evaluations/ にあるファイルの名前 (None なら files の名前)

    Returns
    ----------
    evaluations: list[Evaluation]
        ファイルの名前の順の評価
    """
    # evaluations/ もリンクを辿らずに開き, 中のファイルはその dir_fd から.
    # dir_fd を使えない環境では, 入れ替わりをデバイスと i-node で確かめる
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


def composed_evaluations(folder: Path, files: list[Path]) -> list[Evaluation]:
    """
    式を組み立てて学習した実験の, 式ごとの値の表と測る値の表を読む関数

    Parameters
    ----------
    folder: Path
        evaluations/
    files: list[Path]
        verdict_file_paths(folder, every=True) が集めたファイル

    Returns
    ----------
    evaluations: list[Evaluation]
        式ごとの値の表と, 範囲の端で止まった求める値, 始めの値の試し方, 条件の
        守り具合, 早く終えた学習, 平均と比べた値, 言語モデルの調整の表. 式ごと
        の値の表が無い実験では空
    """
    names = {f"{name}.json" for name in COMPOSED_EVALUATIONS}
    evaluations = load_evaluations(
        folder, [path for path in files if path.name in names],
        names={path.name for path in files}
    )
    if composed_reading(
        {evaluation.name: evaluation for evaluation in evaluations}
    ) is None:
        return []
    evaluations += [*range_evaluations(folder.parent),
                    *start_evaluations(folder.parent, evaluations),
                    *kept_evaluations(folder.parent),
                    *stopped_evaluations(folder.parent)]
    if {FLAT_EVALUATION, COPIES_EVALUATION} <= {
        evaluation.name for evaluation in evaluations
    }:
        evaluations += shared_evaluations(folder.parent)
    if any(name.startswith(WRITTEN_PREFIX)
           for name in (path.name for path in files)):
        evaluations += tuned_evaluations(folder.parent)

    return evaluations


def grouped_evaluations(folder: Path, files: list[Path]) -> list[Evaluation]:
    """
    公開モデルの特徴でグループに分けた実験の, グループの数と要約の表を読む関数

    Parameters
    ----------
    folder: Path
        evaluations/
    files: list[Path]
        verdict_file_paths(folder, every=True) が集めたファイル

    Returns
    ----------
    evaluations: list[Evaluation]
        2 つの表. グループの数か, 分け直したときの一致を読めない実験では空
    """
    names = {f"{name}.json" for name in GROUPED_EVALUATIONS}
    evaluations = load_evaluations(
        folder, [path for path in files if path.name in names],
        names={path.name for path in files}
    )
    found = grouped_reading(
        {evaluation.name: evaluation for evaluation in evaluations}
    )

    return [] if found is None else evaluations


def read_unmet(run_dir: Path) -> Optional[str]:
    """
    式を組み立てて学習した実験の答えを, そのまま使えない理由を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    reason: Optional[str]
        守る条件を満たしていないか, 値が数にならなかったことを伝える画面の
        文. 使えるか, 式ごとの値の表が無い実験 (学習が最後まで進んでいない
        か, 式の実験でない) は None. 表を読めないときは, そのことを伝える文
    """
    folder = run_dir / EVALUATIONS_DIR
    try:
        evaluations = composed_evaluations(
            folder, verdict_file_paths(folder, every=True)
        )
    except (OSError, ValueError, RecursionError):
        return UNREAD_REASON
    reading = composed_reading(
        {evaluation.name: evaluation for evaluation in evaluations}
    )

    return reading.unmet if reading else None


def range_evaluations(run_dir: Path) -> list[Evaluation]:
    """
    求めた値が範囲の端で止まった実験の, 端にある値を数えた表を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    evaluations: list[Evaluation]
        1 つの表. 端で止まった値が無いか, 設定か求めた値を読めないときは空
        (判定を止めないため)
    """
    try:
        ranges = movable_ranges(yaml.safe_load(read_plain_file(
            run_dir / RUN_CONFIG_FILE, None, MAX_CONFIG_BYTES
        ) or b""))
        rows = range_rows(ranges, json.loads(read_plain_file(
            run_dir / SOLUTION_FILE, None, MAX_SOLUTION_BYTES
        ) or b"{}")) if ranges else []
    except PROBLEM_ERRORS:
        rows = []
    evaluations = [Evaluation(
        name=RANGES_TABLE, split=None, kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0])
    )] if rows else []

    return evaluations


def start_evaluations(
    run_dir: Path, evaluations: list[Evaluation]
) -> list[Evaluation]:
    """
    始めの値を何通り試し, いくつが同じ良さになったかの表を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    evaluations: list[Evaluation]
        実験が残した評価の表

    Returns
    ----------
    found: list[Evaluation]
        1 つの表. 始めの値を何通りも試せない課題か, 設定を読めないときは空
        (判定を止めないため)
    """
    try:
        rows = start_rows(
            yaml.safe_load(read_plain_file(
                run_dir / RUN_CONFIG_FILE, None, MAX_CONFIG_BYTES
            ) or b""), {item.name: item for item in evaluations}
        )
    except PROBLEM_ERRORS:
        rows = []
    found = [Evaluation(
        name=STARTS_TABLE, split=None, kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0])
    )] if rows else []

    return found


def kept_evaluations(run_dir: Path) -> list[Evaluation]:
    """
    守る条件の守り具合だけを測る値の表を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    evaluations: list[Evaluation]
        1 つの表. そのような値が無いか, 設定を読めないときは空 (判定を止めな
        いため)
    """
    try:
        rows = kept_rows(yaml.safe_load(read_plain_file(
            run_dir / RUN_CONFIG_FILE, None, MAX_CONFIG_BYTES
        ) or b""))
    except PROBLEM_ERRORS:
        rows = []
    evaluations = [Evaluation(
        name=KEPT_TABLE, split=None, kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0])
    )] if rows else []

    return evaluations


def shared_evaluations(run_dir: Path) -> list[Evaluation]:
    """
    正解と比べた式と同じモデルを使う, 学習の後に使う値の表を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    evaluations: list[Evaluation]
        1 つの表. そのような値が無いか, 設定を読めないときは空 (判定を止めな
        いため)
    """
    try:
        rows = shared_rows(yaml.safe_load(read_plain_file(
            run_dir / RUN_CONFIG_FILE, None, MAX_CONFIG_BYTES
        ) or b""))
    except PROBLEM_ERRORS:
        rows = []
    evaluations = [Evaluation(
        name=SHARED_TABLE, split=None, kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0])
    )] if rows else []

    return evaluations


def tuned_evaluations(run_dir: Path) -> list[Evaluation]:
    """
    言語モデルの調整で, 何の文に近づけたかの表を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    evaluations: list[Evaluation]
        1 つの表. 文の行が無いか, 設定を読めないときは空 (判定を止めないため)
    """
    try:
        rows = tuned_rows(yaml.safe_load(read_plain_file(
            run_dir / RUN_CONFIG_FILE, None, MAX_CONFIG_BYTES
        ) or b""))
    except PROBLEM_ERRORS:
        rows = []
    evaluations = [Evaluation(
        name=TUNED_TABLE, split=None, kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0])
    )] if rows else []

    return evaluations


def stopped_evaluations(run_dir: Path) -> list[Evaluation]:
    """
    Early Stopping で早く終えた学習の, 終えたエポックと, 良くならないときに待つ
    回数の表を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    evaluations: list[Evaluation]
        1 つの表 (設定を読めなければ, 待つ回数は None). 最後まで学習したか,
        状態を読めないときは空 (判定を止めないため)
    """
    try:
        epoch = json.loads(read_plain_file(
            run_dir / RUN_STATE_FILE, None, MAX_STATE_BYTES
        ) or b"{}").get("early_stopped_epoch")
    except PROBLEM_ERRORS:
        epoch = None
    if not is_count(epoch):
        return []
    try:
        patience = yaml.safe_load(read_plain_file(
            run_dir / RUN_CONFIG_FILE, None, MAX_CONFIG_BYTES
        ) or b"")["trainer"]["early_stopping"]["patience"]
    except PROBLEM_ERRORS:
        patience = None
    rows = [{"epoch": epoch,
             "patience": patience if is_count(patience) else None}]
    evaluations = [Evaluation(
        name=STOPPED_TABLE, split=None, kind="table", rows=rows,
        total_rows=1, columns=list(rows[0])
    )]

    return evaluations


def is_count(value: Any) -> bool:
    """
    1 以上の整数かを返す関数

    Parameters
    ----------
    value: Any
        ファイルから読んだ値

    Returns
    ----------
    count: bool
        1 以上の整数なら True (真偽値は除く)
    """
    count = isinstance(value, int) and not isinstance(value, bool) and (
        value >= 1
    )

    return count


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
    実験の評価のファイル (evaluations/trivial_<分割>.json. 無ければ, 式を
    組み立てて学習した実験の表か, グループの数と要約の表か, 比べる相手との差
    の表) を読んで結果の良し悪しを判定する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    verdict: Verdict
        読めて形の合う評価で判定した結果. 悪いファイルは飛ばし, 予期しない
        エラーは判定できない. 今のやり方を答えたのに比べたかどうかの記録が
        無ければ, 比べていないものとして判定する (note_silent_current).
        できていない評価の記録があれば緑にしない (note_missing). 効果の見積もり
        は Qini 係数の信頼区間で判定する (note_interval)
    """
    folder = run_dir / EVALUATIONS_DIR
    try:
        files = verdict_file_paths(folder)
        every = verdict_file_paths(folder, every=True)
        if files:
            evaluations = load_evaluations(folder, files)
        else:
            # 比べる相手との差の表を探す (数を絞り, キャッシュを使う)
            if not every:
                return unknown(NOT_RECORDED)
            evaluations = (
                composed_evaluations(folder, every)
                or grouped_evaluations(folder, every)
                or compare_evaluations(folder, every)
            )
        evaluations = note_missing(evaluations, folder, every)
    except (OSError, ValueError, RecursionError):
        return unknown(UNREADABLE)
    problem = run_problem(run_dir)
    evaluations = note_silent_current(
        evaluations, problem, {path.stem for path in every}
    )
    evaluations = note_interval(evaluations, run_dir)
    verdict = verdict_of(evaluations, problem_unit(problem))

    return verdict


def note_missing(
    evaluations: list[Evaluation], folder: Path, files: list[Path]
) -> list[Evaluation]:
    """
    できていない評価の記録 (evaluations/failed_evaluations.json) があれば,
    判定に渡す評価に足す関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        判定に使う評価
    folder: Path
        evaluations/
    files: list[Path]
        verdict_file_paths(folder, every=True) が集めたファイル

    Returns
    ----------
    noted: list[Evaluation]
        記録を足した並び. 記録を読めないか, 形が違えば, 行の無い記録を
        足す (読めないことを, 評価がそろっている印にしないため). 記録が
        無ければ evaluations のまま
    """
    wanted = f"{MISSING_EVALUATION}.json".casefold()
    found = [path for path in files if path.name.casefold() == wanted]
    if not found:
        return evaluations
    loaded = [
        evaluation for evaluation in load_evaluations(
            folder, found, names={path.name for path in files}
        ) if evaluation.name == MISSING_EVALUATION
    ]
    record = loaded[0] if loaded else Evaluation(
        name=MISSING_EVALUATION, split=None, kind="table", rows=[],
        total_rows=0
    )
    noted = [
        evaluation for evaluation in evaluations
        if evaluation.name != MISSING_EVALUATION
    ] + [record]

    return noted


def note_interval(
    evaluations: list[Evaluation], run_dir: Path
) -> list[Evaluation]:
    """
    効果の見積もりの実験の評価で, Qini 係数の差の表に, 差の信頼区間の列を足す関数

    学習のスクリプトは Qini 係数だけを評価に残すので, 差が偶然でも起きる大きさかは
    行ごとの効果の表 (uplift_effects.csv) から求める. ML-Dashboard の実験の画面
    とも判定が食い違わないよう, verdict_of に渡す前にこの関数を通す

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    noted: list[Evaluation]
        判定に使う分割 (テスト用が先) の Qini 係数の差の表に, qini_diff_low と
        qini_diff_high を足した並び. Qini 係数の差の表が無いか, 信頼区間を求め
        られなければ元のまま (ほかの差の表と同じく, 差の向きだけで判定し, 偶然で
        起きる見込みは求めていないと伝える)
    """
    splits = [evaluation.split for evaluation in evaluations
              if has_qini(evaluation)]
    split = next((name for name, _ in DIFF_SPLITS if name in splits), None)
    noted = [
        with_interval(evaluation, effect_interval(run_dir, split))
        if split is not None and evaluation.split == split
        and has_qini(evaluation) else evaluation
        for evaluation in evaluations
    ]

    return noted


def has_qini(evaluation: Evaluation) -> bool:
    """
    Qini 係数の差の列を持つ 1 行の表かを返す関数

    Parameters
    ----------
    evaluation: Evaluation
        実験の評価

    Returns
    ----------
    found: bool
        差の表の判定 (diff_verdict) が Qini 係数の差を読む表なら True
    """
    rows = evaluation.rows
    found = (
        evaluation.kind == "table" and isinstance(rows, list)
        and len(rows) == 1 and isinstance(rows[0], dict)
        and QINI in dict(diff_columns(evaluation))
    )

    return found


def with_interval(
    evaluation: Evaluation, interval: Optional[dict[str, Any]]
) -> Evaluation:
    """
    Qini 係数の差の表の行に, 差の信頼区間の両端の列を足す関数

    Parameters
    ----------
    evaluation: Evaluation
        Qini 係数の差の表
    interval: Optional[dict[str, Any]]
        effect_interval の信頼区間 (無ければ None)

    Returns
    ----------
    added: Evaluation
        列を足した評価 (元は変えない). 信頼区間が無いか, 行ごとの効果から数えた
        行の数か Qini 係数が表と違えば (書いている途中か, 別の学習の表), 元のまま
    """
    row = evaluation.rows[0]
    value = finite_of(row, QINI)
    if (
        interval is None or value is None
        or interval["rows"] != row.get("rows")
        or abs(interval["value"] - value) > QINI_TOLERANCE
    ):
        return evaluation

    # 相手の値 (無作為に配る場合の 0) を引いた, 差の信頼区間
    base = finite_of(row, f"{QINI}_baseline") or 0.0
    ends = {f"{QINI}{DIFF_ENDS[0]}": interval["low"] - base,
            f"{QINI}{DIFF_ENDS[1]}": interval["high"] - base}
    added = Evaluation(
        name=evaluation.name, split=evaluation.split, kind=evaluation.kind,
        rows=[{**row, **ends}], total_rows=evaluation.total_rows,
        columns=[*evaluation.columns, *ends],
        better=dict(evaluation.better), baseline=evaluation.baseline,
        guard=evaluation.guard
    )

    return added


def effect_interval(run_dir: Path, split: str) -> Optional[dict[str, Any]]:
    """
    実験の行ごとの効果の表から, 1 つの分割の Qini 係数の信頼区間を求める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    split: str
        分割の名前

    Returns
    ----------
    interval: Optional[dict[str, Any]]
        count_interval の値. 表が無いか, 求められなければ None. 変わっていない
        表は数え直さず, INTERVAL_CACHE の値を返す
    """
    path = run_dir / EFFECTS_FILE
    try:
        found = path.lstat()
    except OSError:
        return None
    key = (str(path), found.st_dev, found.st_ino, found.st_size,
           found.st_mtime_ns, found.st_ctime_ns, split)
    # 1 回だけ引いてローカル変数で使う (compare_evaluations と同じ)
    interval = INTERVAL_CACHE.get(key, MISSING)
    if interval is MISSING:
        interval = count_interval(
            read_plain_file(path, None, MAX_EFFECTS_BYTES), split
        )
        if len(INTERVAL_CACHE) >= MAX_COMPARE_CACHE:
            INTERVAL_CACHE.clear()
        INTERVAL_CACHE[key] = interval

    return interval


def count_interval(
    content: Optional[bytes], split: str
) -> Optional[dict[str, Any]]:
    """
    行ごとの効果の表の中身から, 1 つの分割の Qini 係数の信頼区間を数える関数

    Parameters
    ----------
    content: Optional[bytes]
        uplift_effects.csv の中身 (読めなければ None)
    split: str
        分割の名前

    Returns
    ----------
    interval: Optional[dict[str, Any]]
        qini_interval の値に, rows (数えた行の数) と value (Qini 係数) を足した
        もの. 表の形が違うか, 数でない値があるか, 分割に処置群と対照群の両方が
        無ければ None
    """
    if content is None:
        return None
    try:
        table = pd.read_csv(BytesIO(content), usecols=list(EFFECTS_COLUMNS))
        part = table[table["split"] == split]
        scores, treatment, outcome = (
            part[column].to_numpy(dtype=np.float64)
            for column in EFFECTS_COLUMNS[1:]
        )
    except (ValueError, TypeError):
        return None
    if set(treatment) != {0.0, 1.0} or not (
        np.isfinite(scores).all() and np.isfinite(outcome).all()
    ):
        return None
    interval = {
        **qini_interval(scores, treatment, outcome), "rows": len(part),
        "value": qini_value(scores, treatment, outcome)
    }

    return interval


def run_problem(run_dir: Path) -> Optional[dict]:
    """
    実験にコピーした問題の設定を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    problem: Optional[dict]
        今の形にそろえた問題の設定. コピーが無い, リンクである, 大きすぎる,
        読めないときは None (判定を止めないため)
    """
    content = read_plain_file(
        run_dir / RUN_PROBLEM_FILE, None, MAX_PROBLEM_BYTES
    )
    if content is None:
        return None
    try:
        problem = yaml.safe_load(content.decode("utf-8"))
        version = problem.get("format_version") if isinstance(
            problem, dict
        ) else None
        if not isinstance(version, int) or isinstance(version, bool):
            return None
        problem = upgrade_problem(problem, RUN_PROBLEM_FILE)
    except PROBLEM_ERRORS:
        problem = None

    return problem


def problem_unit(problem: Optional[dict]) -> str:
    """
    問題の設定から, 判定の文で数える単位を返す関数

    Parameters
    ----------
    problem: Optional[dict]
        run_problem が読んだ問題の設定

    Returns
    ----------
    unit: str
        count_unit の単位. 問題の設定が無いか, 形が違って決められなければ行
        (判定を止めないため)
    """
    try:
        unit = count_unit(problem)
    except PROBLEM_ERRORS:
        unit = ROW_UNIT

    return unit


def note_silent_current(
    evaluations: list[Evaluation], problem: Optional[dict],
    names: Optional[set[str]] = None
) -> list[Evaluation]:
    """
    今のやり方や損得を答えたのに, 比べたか, 数えたかを何も残していない実験の
    評価に, 比べなかったことと, 損得で数えなかったことの評価を足す関数

    前の学習のスクリプトは, 今のやり方の値を合わせられないときと損得で数えられ
    ないときに train.log へ書くだけで, 評価には何も残さない. そのまま判定すると,
    常に同じ値を返すモデルに指標で勝っただけで「比べる相手を上回りました」に
    なる. ML-Dashboard の実験の画面とも判定が食い違わないよう, verdict_of に渡す
    前にこの関数を通す

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    problem: Optional[dict]
        実験にコピーした問題の設定
    names: Optional[set[str]] = None
        実験の評価のファイルの名前 (拡張子を除く). evaluations が全ての評価
        なら要らない

    Returns
    ----------
    noted: list[Evaluation]
        次の評価を足した並び. どれも当たらなければ evaluations のまま

        - 比べなかったこと: 学習のスクリプトが比べられる問題
          (answers_current) なのに, 分割の表に今のやり方の行が無く, 今のやり方
          との差の表 (baseline_<分割>) も比べなかったことの評価も, できていな
          い評価の記録も無いとき
        - 損得で数えなかったこと (silent_payoff)
        - 予測を使わずに決める場合と比べていないこと (silent_plain)
    """
    found = (silent_payoff(evaluations, problem),
             silent_plain(evaluations, problem))
    noted = [*silent_current(evaluations, problem, names),
             *(evaluation for evaluation in found if evaluation is not None)]

    return noted


def silent_current(
    evaluations: list[Evaluation], problem: Optional[dict],
    names: Optional[set[str]]
) -> list[Evaluation]:
    """
    今のやり方と比べたかどうかを何も残していない実験の評価に, 比べなかった
    ことの評価を足す関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    problem: Optional[dict]
        実験にコピーした問題の設定 (無ければ None)
    names: Optional[set[str]]
        実験の評価のファイルの名前 (note_silent_current と同じ)

    Returns
    ----------
    noted: list[Evaluation]
        比べなかったことの評価を足した並び (note_silent_current に書いた条件
        のとき). 他は evaluations のまま
    """
    # 評価だけで分かることを先に見る (問題の受け渡しを作るのは, 今の
    # やり方の行も記録も無いときだけ)
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    tables = judged_tables(by_name)
    if tables is None or problem is None:
        return evaluations
    split, *judged = tables
    recorded = {UNTESTED_EVALUATION, f"{EVALUATION_PREFIX}{split}",
                MISSING_EVALUATION}
    if any(has_current_row(table) for table in judged) or (
        recorded & (set(by_name) | (names or set()))
    ) or not answers_current(problem):
        return evaluations

    # 学習のスクリプトの save_untested が書く評価と同じ形
    row = {"name": active_value(problem, f"{PART}.baseline") or "",
           "question": "", "reason": "", "next": SILENT_ADVICE}
    noted = [*evaluations, Evaluation(
        name=UNTESTED_EVALUATION, split=split, kind="table", rows=[row],
        total_rows=1, columns=list(row)
    )]

    return noted


def silent_payoff(
    evaluations: list[Evaluation], problem: Optional[dict]
) -> Optional[Evaluation]:
    """
    損得を答えたのに損の差の表が無い実験で, 損得で数えていないことの評価を
    作る関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    problem: Optional[dict]
        実験にコピーした問題の設定

    Returns
    ----------
    noted: Optional[Evaluation]
        今の学習のスクリプトなら数える課題 (answers_payoff) は, 数えたか分から
        ないという理由と次にすることの表 (decision_<分割>). 数える仕組みがまだ
        無い課題 (uncountable_reason) はその理由の表. 損の差の表があるか, 損得
        を答えていないか, 判定の表が無いか, 損得で数える評価の途中でエラーが
        出ていれば None
    """
    # 評価だけで分かることを先に見る (問題の受け渡しを作るのは, 損の差の表が
    # 無いときだけ)
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    tables = judged_tables(by_name)
    if tables is None or problem is None or tables[2] is not None:
        return None
    split, name = tables[0], UNCOUNTABLE_EVALUATION
    try:
        reason = uncountable_reason(problem)
        silent = MISSING_EVALUATION not in by_name and answers_payoff(problem)
    except PROBLEM_ERRORS:
        return None
    if reason is not None:
        row = {"reason": reason}
    elif silent:
        # 学習のスクリプトの save_uncounted が書く評価と同じ形
        name = next(name for name, part in DECISION_EVALUATIONS
                    if part == split)
        row = {"reason": SILENT_UNCOUNTED, "next": SILENT_COUNT_ADVICE}
    else:
        return None
    noted = Evaluation(name=name, split=split, kind="table", rows=[row],
                       total_rows=1, columns=list(row))

    return noted


def silent_plain(
    evaluations: list[Evaluation], problem: Optional[dict]
) -> Optional[Evaluation]:
    """
    損得を列の名前で書いた課題なのに, 損の差の表に予測を使わずに決める相手の
    行が無い実験で, その相手と比べていないことの評価を作る関数

    前の学習のスクリプトはいつも同じ行動をとる場合と今のやり方だけと比べて
    いたため

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    problem: Optional[dict]
        実験にコピーした問題の設定

    Returns
    ----------
    noted: Optional[Evaluation]
        理由と次にすることの 1 行の表 (decision_no_prediction). 相手の行が
        あるか, 損の差の表が無いか数えられなかった理由だけか, 相手の要らない
        課題 (needs_plain_rival) なら None
    """
    tables = judged_tables({evaluation.name: evaluation
                            for evaluation in evaluations})
    if tables is None or problem is None or tables[2] is None:
        return None
    split, _, table = tables
    if uncounted_row(table) is not None or any(
        isinstance(row, dict) and row.get("trivial_kind") == "no_prediction"
        for row in table.rows or []
    ):
        return None
    try:
        needed = needs_plain_rival(problem)
    except PROBLEM_ERRORS:
        needed = False
    if not needed:
        return None
    row = {"reason": PLAIN_REASON, "next": PLAIN_ADVICE}
    noted = Evaluation(name=PLAIN_EVALUATION, split=split, kind="table",
                       rows=[row], total_rows=1, columns=list(row))

    return noted


def answers_current(problem: dict) -> bool:
    """
    今のやり方をデータの上の決まりで答えていて, 学習のスクリプトがその値と
    比べられる問題かを返す関数

    Parameters
    ----------
    problem: dict
        実験にコピーした問題の設定

    Returns
    ----------
    answered: bool
        書き出す学習のスクリプトに今のやり方と比べる部分が入る
        (baseline_reason が None) なら True. 文だけで答えた, データを入れて
        いない, 今のやり方の値を作れないなどの問題と, 形が違って
        確かめられない問題は False
    """
    # 書き出すときと同じ関数で確かめる (実験のコピーではデータの場所が
    # プロジェクトの中を指す. ファイルが今もあるかは見ない)
    try:
        source = active_value(problem, "data.source")
        data_file = Path(source) if isinstance(source, str) else None
        answered = baseline_reason(
            problem, build_stages(problem), data_file
        ) is None
    except PROBLEM_ERRORS:
        answered = False

    return answered
