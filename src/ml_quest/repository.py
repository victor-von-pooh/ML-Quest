import copy
import os
from pathlib import Path
from typing import Any, Optional, Union

import yaml

from ml_quest.parts import parts_of
from ml_quest.problem import (
    FORMAT_VERSION, PART_TYPE, get_value, now_text, set_value,
    upgrade_problem
)
from ml_quest.types import TYPES_BY_VALUE, apply_type

# 使う人のリポジトリの直下に置く, 問題のファイルのディレクトリの名前
REPOSITORY_FOLDER = "ml-studio"

# 問題のファイルとして読む拡張子
PROBLEM_SUFFIXES = (".yaml", ".yml")

# 問題のファイルの大きさの上限 (バイト. 手で書く問題はこれより十分小さい)
MAX_PROBLEM_BYTES = 1024 * 1024


def list_repository_problems(root: Union[str, Path]) -> list[dict]:
    """
    リポジトリの ml-studio ディレクトリに置いた問題のファイルを一覧にする関数

    直下の .yaml と .yml のファイルを名前の順に並べ, それぞれを読んでみる.
    ml-studio ディレクトリが無ければ空の並びを返す

    Parameters
    ----------
    root: Union[str, Path]
        リポジトリのディレクトリ

    Returns
    ----------
    items: list[dict]
        ファイルごとの path (絶対パス), name (ファイルに書いた問題の名前.
        書いていなければ None), error (読めない理由. 読めれば None)
    """
    # ml-studio の直下のファイルだけ (中のディレクトリはたどらない)
    folder = Path(root).expanduser().absolute() / REPOSITORY_FOLDER
    items: list[dict] = []
    if not folder.is_dir():
        return items
    paths = sorted(path for path in folder.iterdir()
                   if path.suffix.lower() in PROBLEM_SUFFIXES
                   and path.is_file())

    # ファイルごとに読めるかと, 書いた名前
    for path in paths:
        name: Optional[str] = None
        error: Optional[str] = None
        try:
            raw = read_problem_file(path)
            name = written_name(raw)
            read_repository_problem(path)
        except ValueError as caught:
            error = str(caught)
        items.append({"path": str(path), "name": name, "error": error})

    return items


def read_repository_problem(path: Union[str, Path]) -> dict:
    """
    リポジトリに置いた問題のファイルを読んで, 問題の設定にする関数

    format_version が無ければ今のバージョンとして読む. 名前が無ければ
    ファイルの名前から付ける. 段に書いた型の答えを入れ (書いた答えが
    優先), 相対パスのデータの場所をリポジトリの直下 (ml-studio の 1 つ上)
    からの絶対パスにする. 書き間違いは止めずに確認 (check) で知らせる.
    返す問題の設定はコピーで, 元のファイルの場所は持たない

    Parameters
    ----------
    path: Union[str, Path]
        問題のファイル (リポジトリの ml-studio ディレクトリの中)

    Returns
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Raises
    ----------
    ValueError
        読めないファイル, 辞書でない中身, 知っているバージョンより新しい
        バージョンの場合
    """
    # 読んで, バージョン, 名前, 時刻を補う
    path = Path(path).expanduser().absolute()
    problem = copy.deepcopy(read_problem_file(path))
    if not isinstance(problem, dict):
        raise ValueError(
            f"{path.name} の中身が問題の形ではありません。"
            "「issue:」のような項目の並びで書いてください。"
        )
    stamp = now_text()
    head = {"format_version": problem.get("format_version", FORMAT_VERSION),
            "name": written_name(problem) or path.stem,
            "created_at": problem.get("created_at", stamp),
            "updated_at": problem.get("updated_at", stamp)}
    problem = {**head, **{key: value for key, value in problem.items()
                          if key not in head}}

    # バージョン 3 に移してから, 段の型の答えとデータの場所
    problem = upgrade_problem(problem, path.name)
    problem = with_written_types(problem)
    problem = with_absolute_sources(problem, path.parent.parent)

    return problem


def read_problem_file(path: Path) -> Any:
    """
    問題のファイルを, 大きさの上限を守って YAML として読む関数

    Parameters
    ----------
    path: Path
        問題のファイル

    Returns
    ----------
    content: Any
        YAML の中身

    Raises
    ----------
    ValueError
        読めない場合, 大きすぎる場合, YAML として読めない場合
    """
    # 上限より 1 バイト多く読んで大きさの確認
    try:
        with open(path, "rb") as file:
            data = file.read(MAX_PROBLEM_BYTES + 1)
    except OSError as error:
        raise ValueError(f"{path.name} を読めません: {error}") from error
    if len(data) > MAX_PROBLEM_BYTES:
        raise ValueError(
            f"{path.name} は問題のファイルとしては大きすぎます "
            f"({MAX_PROBLEM_BYTES // 1024} KB まで)。"
        )
    try:
        content = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError(
            f"{path.name} を YAML として読めません: {error}"
        ) from error

    return content


def written_name(content: Any) -> Optional[str]:
    """
    ファイルに書いた問題の名前を返す関数

    Parameters
    ----------
    content: Any
        YAML の中身

    Returns
    ----------
    name: Optional[str]
        空でない文字の名前 (前後の空白は除く). 無ければ None
    """
    # 辞書の name が空でない文字のときだけ
    value = content.get("name") if isinstance(content, dict) else None
    name = value.strip() if isinstance(value, str) and value.strip() else None

    return name


def with_written_types(problem: dict) -> dict:
    """
    段に書いた型の答えを入れた問題の設定を返す関数

    画面で型を選んだときと同じ答え (apply_type) を入れ, ファイルに書いた
    答えを戻す (書いた答えが型の答えより優先). 知らない型と, その段で
    選べない型は答えを入れない (確認で知らせる)

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 元は変えない)

    Returns
    ----------
    updated: dict
        型の答えを入れた問題の設定
    """
    # 段ごとに, 型を入れてから書いた答えを戻す
    updated = problem
    for index, part in enumerate(parts_of(problem)):
        value = part.get(PART_TYPE) if isinstance(part, dict) else None
        if not isinstance(value, str) or value not in TYPES_BY_VALUE:
            continue
        keys = [f"ml.parts.{index}.{key}"
                for key in TYPES_BY_VALUE[value]["answers"]]
        written = {key: get_value(problem, key) for key in keys}
        try:
            updated = apply_type(updated, index, value)
        except ValueError:
            continue
        for key, item in written.items():
            if item is not None:
                set_value(updated, key, copy.deepcopy(item))

    return updated


def with_absolute_sources(problem: dict, root: Path) -> dict:
    """
    相対パスのデータの場所を, リポジトリの直下からの絶対パスにする関数

    data.source と, 段に分けた問題の段の中の data.source を見る. ~ は
    展開する

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    root: Path
        リポジトリのディレクトリ (絶対パス)

    Returns
    ----------
    updated: dict
        データの場所を絶対パスにした問題の設定
    """
    # 問題の上と, 段の中のデータの場所
    updated = copy.deepcopy(problem)
    keys = ["data.source"] + [f"ml.parts.{index}.data.source"
                              for index in range(len(parts_of(problem)))]
    for key in keys:
        value = get_value(updated, key)
        if not isinstance(value, str) or not value.strip():
            continue
        place = Path(value.strip()).expanduser()
        if not place.is_absolute():
            place = root / place
        set_value(updated, key, os.path.normpath(str(place)))

    return updated
