import copy
from datetime import date, datetime
import os
from pathlib import Path
from typing import Any, Optional, Union

import yaml

from ml_quest.parts import is_chained, parts_of
from ml_quest.problem import (
    FORMAT_VERSION, PART_TYPE, get_value, now_text, set_value,
    upgrade_problem
)
from ml_quest.questions import (
    BY_ID, FINAL_PART_QUESTION, PART, PART_CURRENT_TEXTS, PART_LINKS_QUESTION,
    PART_NAME_QUESTION, PART_USES_QUESTION, QUESTIONS, SECTIONS
)
from ml_quest.theme import without_theme
from ml_quest.types import MANUAL, PART_TYPES, TYPES_BY_VALUE, apply_type

# 使う人のリポジトリの直下に置く, 問題のファイルのディレクトリの名前
REPOSITORY_FOLDER = "ml-studio"

# 問題のファイルとして読む拡張子
PROBLEM_SUFFIXES = (".yaml", ".yml")

# 問題のファイルの大きさの上限 (バイト. 手で書く問題はこれより十分小さい)
MAX_PROBLEM_BYTES = 1024 * 1024

# 大きさの上限の文
MAX_PROBLEM_TEXT = "1 MB"

# 作った時刻と直した時刻の項目
STAMP_KEYS = ("created_at", "updated_at")


class AliasFound(ValueError):
    pass


class NoAliasLoader(yaml.SafeLoader):

    def compose_node(self, parent: Any, index: Any) -> Any:
        """
        YAML のエイリアスを断って, 1 つの節を組み立てる関数

        小さなファイルがエイリアスでとても大きな中身になるのを防ぐ

        Parameters
        ----------
        parent: Any
            親の節
        index: Any
            親の中の位置

        Returns
        ----------
        node: Any
            組み立てた節

        Raises
        ----------
        AliasFound
            エイリアスがある場合
        """
        # エイリアス (*名前) は読まない
        if self.check_event(yaml.events.AliasEvent):
            mark = self.peek_event().start_mark
            raise AliasFound(
                f"{mark.line + 1} 行目でエイリアス (*名前) を使っています。"
                "問題のファイルではエイリアスを使わずに書いてください。"
            )
        node = super(NoAliasLoader, self).compose_node(parent, index)

        return node


def list_repository_problems(root: Union[str, Path]) -> list[dict]:
    """
    リポジトリの ml-studio ディレクトリに置いた問題のファイルを一覧にする関数

    直下の .yaml と .yml のファイル (. で始まる名前を除く) を名前の順に
    並べ, それぞれを読んでみる. ml-studio ディレクトリが無いか, リポジトリ
    の外を指すリンクなら空の並びを返す

    Parameters
    ----------
    root: Union[str, Path]
        リポジトリのディレクトリ

    Returns
    ----------
    items: list[dict]
        ファイルごとの file (read_repository_problem に渡すファイルの名前),
        path (絶対パス), name (ファイルに書いた問題の名前. 書いていなければ
        None), error (読めない理由. 読めれば None)
    """
    # ml-studio の直下のファイルだけ (中のディレクトリはたどらない)
    base = Path(root).expanduser().absolute()
    folder = base / REPOSITORY_FOLDER
    items: list[dict] = []
    if not folder.is_dir() or not inside(folder, base):
        return items
    names = sorted(path.name for path in folder.iterdir()
                   if path.suffix.lower() in PROBLEM_SUFFIXES
                   and not path.name.startswith(".")
                   and not path.is_dir())

    # ファイルごとに 1 回だけ読み, 書いた名前と読めるか
    for name in names:
        written: Optional[str] = None
        error: Optional[str] = None
        try:
            content = read_problem_file(base, name)
            written = written_name(content)
            problem_from(content, base, name)
        except ValueError as caught:
            error = str(caught)
        items.append({"file": name, "path": str(folder / name),
                      "name": written, "error": error})

    return items


def read_repository_problem(root: Union[str, Path], name: str) -> dict:
    """
    リポジトリに置いた問題のファイルを読んで, 問題の設定にする関数

    format_version が無ければ今のバージョンとして読む. 名前が無ければ
    ファイルの名前から付ける. 段に書いた型の答えを入れ (書いた答えが
    優先), 相対パスのデータの場所をリポジトリの直下からの絶対パスにする.
    書き間違いは止めずに確認 (check) で知らせる. 返す問題の設定はコピー
    で, 元のファイルの場所は持たない

    Parameters
    ----------
    root: Union[str, Path]
        リポジトリのディレクトリ
    name: str
        ml-studio ディレクトリの中のファイルの名前 (区切りと .. は不可)

    Returns
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Raises
    ----------
    ValueError
        ml-studio の中のファイルの名前でない場合, リポジトリの外を指す
        リンク, 読めないファイル, 辞書でない中身, バージョンが読めない場合
    """
    # ml-studio の中のファイルだけを読む
    base = Path(root).expanduser().absolute()
    problem = problem_from(read_problem_file(base, name), base, name)

    return problem


def problem_path(base: Path, name: Any) -> Path:
    """
    ml-studio ディレクトリの中のファイルの名前を確かめて, 場所を返す関数

    Parameters
    ----------
    base: Path
        リポジトリのディレクトリ (絶対パス)
    name: Any
        ファイルの名前

    Returns
    ----------
    path: Path
        ファイルの場所

    Raises
    ----------
    ValueError
        区切りや .. を含む名前, 問題のファイルの拡張子でない名前,
        リポジトリの外を指すリンク, ファイルでない場合
    """
    # 名前は ml-studio の直下の 1 つのファイルだけ
    separators = [os.sep, "/", "\\"] + ([os.altsep] if os.altsep else [])
    if not isinstance(name, str) or not name or name.startswith(".") or (
        any(mark in name for mark in separators) or ".." in name
    ):
        raise ValueError(
            "ファイルの名前は、ml-studio フォルダの直下のファイルの名前だけ"
            "で指定してください。"
        )
    if Path(name).suffix.lower() not in PROBLEM_SUFFIXES:
        raise ValueError(
            f"{name} は問題のファイルではありません "
            "(拡張子は .yaml か .yml にしてください)。"
        )

    # リンクはリポジトリの中を指すときだけ
    path = base / REPOSITORY_FOLDER / name
    if not inside(path, base):
        raise ValueError(
            f"{name} はリポジトリの外を指すリンクなので読みません。"
        )
    if not path.is_file():
        raise ValueError(f"{name} が ml-studio フォルダにありません。")

    return path


def inside(path: Path, base: Path) -> bool:
    """
    リンクをたどった場所が, リポジトリの中にあるかを返す関数

    Parameters
    ----------
    path: Path
        場所
    base: Path
        リポジトリのディレクトリ

    Returns
    ----------
    found: bool
        リポジトリの中なら True
    """
    # 両方のリンクをたどって比べる
    found = path.resolve().is_relative_to(base.resolve())

    return found


def read_problem_file(base: Path, name: Any) -> Any:
    """
    問題のファイルを, 大きさの上限を守り, エイリアスを断って読む関数

    Parameters
    ----------
    base: Path
        リポジトリのディレクトリ (絶対パス)
    name: Any
        ml-studio ディレクトリの中のファイルの名前

    Returns
    ----------
    content: Any
        YAML の中身

    Raises
    ----------
    ValueError
        名前が使えない場合, 読めない場合, 大きすぎる場合, YAML として
        読めない場合
    """
    # 上限より 1 バイト多く読んで大きさの確認
    path = problem_path(base, name)
    try:
        with open(path, "rb") as file:
            data = file.read(MAX_PROBLEM_BYTES + 1)
    except OSError as error:
        raise ValueError(f"{name} を読めません。") from error
    if len(data) > MAX_PROBLEM_BYTES:
        raise ValueError(
            f"{name} は問題のファイルとしては大きすぎます "
            f"({MAX_PROBLEM_TEXT} まで)。"
        )

    # UTF-8 の YAML (書き方の間違いは行と列だけを出す)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{name} は UTF-8 の文字として読めません。"
        ) from error
    try:
        content = yaml.load(text, Loader=NoAliasLoader)
    except yaml.YAMLError as error:
        raise ValueError(yaml_error_text(name, error)) from error
    except AliasFound as error:
        raise ValueError(f"{name} の {error}") from error
    except ValueError as error:
        raise ValueError(
            f"{name} に読めない値 (ありえない日付など) があります。"
        ) from error

    return content


def yaml_error_text(name: str, error: yaml.YAMLError) -> str:
    """
    YAML の書き方の間違いを, 行と列の日本語の文にする関数

    Parameters
    ----------
    name: str
        ファイルの名前
    error: yaml.YAMLError
        PyYAML のエラー

    Returns
    ----------
    text: str
        エラーの文 (問題の行の中身は出さない)
    """
    # 間違いの位置があれば行と列
    mark = getattr(error, "problem_mark", None)
    if mark is None:
        text = f"{name} は YAML の書き方になっていません。"
        return text
    text = (f"{name} の {mark.line + 1} 行目の {mark.column + 1} 文字目の"
            "あたりが YAML の書き方になっていません。")

    return text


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


def problem_from(content: Any, base: Path, name: str) -> dict:
    """
    読んだ YAML の中身を問題の設定にする関数

    Parameters
    ----------
    content: Any
        YAML の中身 (元は変えない)
    base: Path
        リポジトリのディレクトリ (絶対パス)
    name: str
        ファイルの名前

    Returns
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Raises
    ----------
    ValueError
        辞書でない中身と, バージョンが読めない場合
    """
    # 辞書だけ
    if not isinstance(content, dict):
        raise ValueError(
            f"{name} の中身が問題の形ではありません。"
            "「issue:」のような項目の並びで書いてください。"
        )

    # バージョン, 名前, 時刻を補って先頭に
    stamp = now_text()
    head = {"format_version": content.get("format_version", FORMAT_VERSION),
            "name": written_name(content) or Path(name).stem}
    for key in STAMP_KEYS:
        head[key] = stamp_text(content.get(key), stamp)
    problem = {**head, **{key: copy.deepcopy(value)
                          for key, value in content.items()
                          if key not in head}}

    # バージョン 3 に移してから, 段の型の答えとデータの場所
    # (テーマの写しは ML-Studio だけが書くので, 書いてあっても取り込まない)
    problem = without_theme(upgrade_problem(problem, name))
    problem = with_written_types(problem)
    problem = with_absolute_sources(problem, base)

    return problem


def stamp_text(value: Any, stamp: str) -> str:
    """
    ファイルに書いた時刻を文字にする関数

    Parameters
    ----------
    value: Any
        書いた時刻 (YAML の日付の型も)
    stamp: str
        書いていないときの時刻

    Returns
    ----------
    text: str
        時刻の文字
    """
    # 文字はそのまま, 日付の型は ISO 8601, 他は読んだ時刻
    text = stamp
    if isinstance(value, str) and value.strip():
        text = value
    elif isinstance(value, (datetime, date)):
        text = value.isoformat()

    return text


def broken_parents(part: dict, key: str) -> list[str]:
    """
    段の中の場所の途中の親のうち, 辞書でない値を持つ親を返す関数

    Parameters
    ----------
    part: dict
        段
    key: str
        段の中の場所 (target.kind など)

    Returns
    ----------
    parents: list[str]
        辞書でない値を持つ親の場所 (無いか 1 つ)
    """
    # 無い親はよく, 辞書でない値の親で止まる
    parents: list[str] = []
    node: Any = part
    names = key.split(".")
    for index in range(len(names) - 1):
        node = node.get(names[index])
        if node is None:
            break
        if not isinstance(node, dict):
            parents.append(".".join(names[:index + 1]))
            break

    return parents


def with_written_types(problem: dict) -> dict:
    """
    段に書いた型の答えを入れた問題の設定を返す関数

    画面で型を選んだときと同じ答え (apply_type) を入れ, ファイルに書いた
    答えを戻す (書いた答えが型の答えより優先). 途中の親が辞書でない
    場所は答えを入れず, 元の値を残す (確認の形の error で知らせる).
    知らない型と, その段で選べない型は答えを入れない (確認で知らせる)

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 元は変えない)

    Returns
    ----------
    updated: dict
        型の答えを入れた問題の設定
    """
    # 段ごとに, 書いた答えと辞書でない親を覚えてから型を入れる
    updated = problem
    for index, part in enumerate(parts_of(problem)):
        value = part.get(PART_TYPE) if isinstance(part, dict) else None
        if not isinstance(value, str) or value not in TYPES_BY_VALUE:
            continue
        answers = TYPES_BY_VALUE[value]["answers"]
        written = {f"ml.parts.{index}.{key}":
                   get_value(problem, f"ml.parts.{index}.{key}")
                   for key in answers}
        broken = {
            f"ml.parts.{index}.{parent}": copy.deepcopy(
                get_value(problem, f"ml.parts.{index}.{parent}")
            ) for key in answers for parent in broken_parents(part, key)
        }
        try:
            updated = apply_type(updated, index, value)
        except ValueError:
            continue

        # 書いた答えと, 辞書でない親の元の値を戻す
        for key, item in written.items():
            if item is not None:
                set_value(updated, key, copy.deepcopy(item))
        for key, item in broken.items():
            set_value(updated, key, item)

    return updated


def with_absolute_sources(problem: dict, root: Path) -> dict:
    """
    相対パスのデータの場所を, リポジトリの直下からの絶対パスにする関数

    段が 1 つの問題は問題の直下の data.source を, 段に分けた問題は段の中の
    data.source を見る. ~ は展開する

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
    # データを置く場所 (段が 1 つなら直下, 段に分けたなら段の中)
    updated = copy.deepcopy(problem)
    keys = ["data.source"]
    if is_chained(problem):
        keys = [f"ml.parts.{index}.data.source"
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

# 手引きの表で, 段の番号を伏せた段の問いの場所の頭
TABLE_PART = "ml.parts.N"

# 手引きの表に出す, 段の型の行 (問いでなく, 画面では型のカードで選ぶ.
# 選べる値は型の並びと 1 つずつ答える形)
TYPE_QUESTION = {
    "id": f"{PART}.{PART_TYPE}", "section": 5, "kind": "choice",
    "required": False, "title": "この段に近い型はどれですか",
    "choices": [*[{"value": item["value"], "label": item["label"]}
                  for item in PART_TYPES],
                {"value": MANUAL, "label": "どれにも近くない (1 つずつ答える)"}],
}

# 手引きの表に出す, 段に分けた問題だけの問い (段の名前, つなぎ, 最後でない
# 段の比べる相手, 最終の答えを決める段)
CHAINED_QUESTIONS = [
    PART_NAME_QUESTION, PART_LINKS_QUESTION, PART_USES_QUESTION,
    {**BY_ID["action.current"], "id": f"{PART}.current",
     **PART_CURRENT_TEXTS},
    FINAL_PART_QUESTION,
]

# 手引きの表に出す, はいかいいえの問いの選べる値
BOOLEAN_CHOICES = [{"value": True, "label": "はい"},
                   {"value": False, "label": "いいえ"}]


def question_table() -> list[dict]:
    """
    使う人向けの手引きに載せる, 問いの表を返す関数

    問いの並び (QUESTIONS) の順に, 段の型の行と, 段に分けた問題だけの
    問いを後ろに足す. 段の問いの場所は, 段の番号を伏せて ml.parts.N.<名前>
    にする

    Parameters
    ----------
    None

    Returns
    ----------
    rows: list[dict]
        行の並び. key (項目の場所), section (節の番号), section_title
        (節の名前), title (問いの題. 課題の種類やテンプレートの有無で題が替わる
        問いは, 全ての題を「 / 」でつないだもの), kind (問いの種類),
        required (必須か), choices (選べる値の value と label の並び. 選ぶ
        問い, はいかいいえの問い, 段の型, 意思決定の型, 今のやり方の書き方
        の他は空)
    """
    # 問いごとに場所, 節, 題, 種類, 必須か, 選べる値
    rows: list[dict] = []
    for question in [*QUESTIONS, TYPE_QUESTION, *CHAINED_QUESTIONS]:
        key = question["id"]
        if key.startswith(f"{PART}."):
            key = TABLE_PART + key[len(PART):]
        choices: list = []
        if question["kind"] == "boolean":
            choices = BOOLEAN_CHOICES
        elif isinstance(question.get("choices"), list):
            choices = question["choices"]
        titles = [question["title"], *(
            texts["title"] for texts in [
                *question.get("kind_texts", {}).values(),
                question.get("own_texts", {}),
            ] if "title" in texts
        )]
        rows.append({
            "key": key, "section": question["section"],
            "section_title": SECTIONS[question["section"]],
            "title": " / ".join(dict.fromkeys(titles)),
            "kind": question["kind"],
            "required": question["required"],
            "choices": [{"value": item["value"], "label": item["label"]}
                        for item in choices],
        })

    return rows
