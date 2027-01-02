"""
確かめ方の文から, 離れているかを比べる 2 組をデータの表で見つける

「A の曲と B の曲が離れた所に並ぶ」のような文の A と B を, データと一緒に置いた表の
列の値から探す. 表の値は文字として読む
"""

import functools
import re
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd

from ml_quest.problem import data_location, reading_options

# 表として読むファイルの拡張子と区切り
TABLE_SEPARATORS = {".csv": ",", ".tsv": "\t"}

# 表を読む文字コード (先に読めたもの)
ENCODINGS = ("utf-8-sig", "cp932")

# 読む表の大きさの上限 (バイト). 確認は答えるたびに動くので, 大きい表で画面を
# 待たせない
MAX_BYTES = 200_000_000

# 2 組が離れていることを言う言葉. 無い文では組を比べない (「近くに並ぶ」を, 離れて
# いるかで測ると逆になるため)
APART_WORDS = ("離れ", "分かれ", "別々", "別の", "遠", "違", "異な", "区別",
               "混ざら", "混じら")

# ファイルの場所の列かを見るために調べる行の数と, 中を探すフォルダの数の上限
CHECKED_ROWS, CHECKED_FOLDERS = 20, 50

# 組にする最も少ない件数 (1 件では, 同じ組の近い件が無い)
MIN_ROWS = 2


@functools.lru_cache(maxsize=8)
def read_table(path: str, stamp: tuple, separator: str) -> pd.DataFrame:
    """
    表を文字として読む関数

    Parameters
    ----------
    path: str
        表の場所
    stamp: tuple
        大きさと更新の時刻 (替わったら読み直すための印)
    separator: str
        区切りの文字

    Returns
    ----------
    frame: pd.DataFrame
        表 (読めなければ空. 返した表は書き換えない)
    """
    for encoding in ENCODINGS:
        try:
            frame = pd.read_csv(path, dtype=str, keep_default_na=False,
                                sep=separator, encoding=encoding)
        except (OSError, ValueError):
            continue
        return frame
    frame = pd.DataFrame()

    return frame


def tables_of(problem: dict) -> list[tuple[Path, pd.DataFrame]]:
    """
    データの場所にある表を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    tables: list[tuple[Path, pd.DataFrame]]
        表の場所と中身. データがフォルダなら直下の表, 表ならその 1 つ
    """
    source = data_location(problem)
    if source is None:
        return []
    place = Path(source).expanduser()
    options = reading_options(problem)
    told = (options if isinstance(options, dict) else {}).get("sep")
    tables = []
    for path in sorted(place.iterdir()) if place.is_dir() else [place]:
        separator = TABLE_SEPARATORS.get(path.suffix.lower())
        if separator is None or not path.is_file():
            continue
        state = path.stat()
        if state.st_size <= MAX_BYTES:
            separator = told if path == place and isinstance(
                told, str) else separator
            frame = read_table(str(path), (state.st_size, state.st_mtime_ns),
                               separator)
            tables.append((path, frame))

    return tables


def item_places(path: Path) -> list[Path]:
    """
    表に書いた相対の場所を探すフォルダを返す関数

    Parameters
    ----------
    path: Path
        表の場所

    Returns
    ----------
    places: list[Path]
        表のあるフォルダと, その直下のフォルダ
    """
    folders = sorted(item for item in path.parent.iterdir() if item.is_dir())
    places = [path.parent, *folders[:CHECKED_FOLDERS]]

    return places


def file_column(path: Path, frame: pd.DataFrame) -> Optional[str]:
    """
    1 件ごとのファイルの場所が入った列を見つける関数

    Parameters
    ----------
    path: Path
        表の場所
    frame: pd.DataFrame
        表の中身

    Returns
    ----------
    column: Optional[str]
        列の名前 (初めの行の値の半分より多くが, 在るファイルを指す列. 無ければ
        None)
    """
    places = item_places(path)
    for column in frame.columns:
        values = [value for value in frame[column].head(CHECKED_ROWS)
                  if value.strip()]
        found = [value for value in values if any(
            is_file(place / value) for place in places)]
        if values and len(found) * 2 > len(values):
            return str(column)

    return None


def is_file(path: Path) -> bool:
    """
    ファイルが在るかを返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    found: bool
        在るか (長い文のように, 場所にならない値なら False)
    """
    try:
        found = path.is_file()
    except (OSError, ValueError):
        found = False

    return found


def plain(text: str) -> str:
    """
    全角と半角, 大文字と小文字の違いをそろえる関数

    Parameters
    ----------
    text: str
        文

    Returns
    ----------
    same: str
        そろえた文
    """
    same = unicodedata.normalize("NFKC", text).strip().casefold()

    return same


def is_number(text: str) -> bool:
    """
    数だけの値かを返す関数

    Parameters
    ----------
    text: str
        値

    Returns
    ----------
    number: bool
        数として読めるか
    """
    try:
        float(text)
    except ValueError:
        return False

    return True


def named_values(text: str, values: list[str]) -> list[str]:
    """
    文に出てくる値を, 出てくる順に返す関数

    Parameters
    ----------
    text: str
        文
    values: list[str]
        表の列の値 (重なりの無いもの)

    Returns
    ----------
    names: list[str]
        値. 長い値から先に読む (「Gang Starr」の中の「Gang」を別の値と数え
        ない). 数だけの値と 1 文字の英字は, 別の意味で文に出やすいので読まない
    """
    rest, found = plain(text), {}
    for value in sorted(values, key=len, reverse=True):
        name = plain(value)
        if not name or is_number(name) or (len(name) < 2 and name.isascii()):
            continue
        # 英数字で始まるか終わる値は, 別の語の一部でないときだけ
        pattern = (r"(?<![0-9a-z])" if re.match("[0-9a-z]", name) else "") + (
            re.escape(name)) + (
            r"(?![0-9a-z])" if re.search("[0-9a-z]$", name) else "")
        match = re.search(pattern, rest)
        if match:
            found[value] = match.start()
            rest = re.sub(pattern, lambda part: "\0" * len(part[0]), rest)
    names = sorted(found, key=found.__getitem__)

    return names


def named_sets(
    text: str, frame: pd.DataFrame, skipped: Optional[str]
) -> Optional[tuple[str, list[str]]]:
    """
    文に値がちょうど 2 つ出てくる列を見つける関数

    Parameters
    ----------
    text: str
        確かめ方の文
    frame: pd.DataFrame
        表の中身
    skipped: Optional[str]
        見ない列 (ファイルの場所の列)

    Returns
    ----------
    found: Optional[tuple[str, list[str]]]
        列の名前と 2 つの値. 2 つ以上の列にあれば, 値の長い方 (短い値は, たまたま
        文に出やすいため). 無ければ None
    """
    found, longest = None, 0
    for column in frame.columns:
        if column == skipped:
            continue
        sizes = frame[column].value_counts()
        names = named_values(text, list(sizes[sizes >= MIN_ROWS].index))
        length = sum(map(len, names))
        if len(names) == 2 and length > longest:
            found, longest = (str(column), names), length

    return found


def together_column(
    frame: pd.DataFrame, column: str, names: list[str]
) -> Optional[str]:
    """
    一緒に作られた件の名前 (アルバムなど) が入った列を見つける関数

    一緒に作られた件は似ていて当然なので, 組が離れているかを測るときに除く

    Parameters
    ----------
    frame: pd.DataFrame
        表の中身
    column: str
        組の列
    names: list[str]
        2 つの組の値

    Returns
    ----------
    found: Optional[str]
        列の名前 (どの値も片方の組だけにあり, どちらの組にも 2 つ以上の値があり, 値
        の数が件数の半分以下の列のうち, 値の最も多いもの. 無ければ None)
    """
    sides = [frame[frame[column] == name] for name in names]
    found, most = None, 0
    for other in frame.columns:
        # 名前の無い件は, どの件とも一緒に作られていないとみなす
        values = [set(side[other]) - {""} for side in sides]
        count = len(values[0] | values[1])
        if other == column or values[0] & values[1] or (
            min(map(len, values)) < 2 or count * 2 > sum(map(len, sides))
        ):
            continue
        if count > most and not all(
            is_number(value) for value in values[0] | values[1]
        ):
            found, most = str(other), count

    return found


def compared_sets(problem: dict, text: str, written: dict) -> Optional[dict]:
    """
    比べる 2 組を, 表の列と値で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    text: str
        確かめ方の文
    written: dict
        部品の設定に書いた組 (column, first, second, together. 3 つがそろえば, 文
        から探さずに使う)

    Returns
    ----------
    sets: Optional[dict]
        table (表のファイルの名前), file_column (1 件ごとのファイルの場所の列. デー
        タの表そのものなら None), column, first, second, together, counts (組ごとの
        件数). 見つからなければ None
    """
    told = [written.get(key) for key in ("column", "first", "second")]
    if not all(told) and not any(word in text for word in APART_WORDS):
        return None
    for path, frame in tables_of(problem):
        # データの表そのものは 1 行が 1 件. フォルダの表は, ファイルの列で件と結ぶ
        alone = path == Path(str(data_location(problem))).expanduser()
        files = None if alone else file_column(path, frame)
        if files is None and not alone:
            continue
        found = ((told[0], told[1:]) if all(told) and told[0] in frame.columns
                 else None if all(told) else named_sets(text, frame, files))
        if found is None:
            continue
        column, names = found
        counts = [int((frame[column] == name).sum()) for name in names]
        if min(counts) < MIN_ROWS:
            continue
        together = written.get("together") or together_column(
            frame, column, names)
        if together is not None and together not in frame.columns:
            continue
        sets = {"table": path.name, "file_column": files, "column": column,
                "first": names[0], "second": names[1], "together": together,
                "counts": counts}
        return sets

    return None
