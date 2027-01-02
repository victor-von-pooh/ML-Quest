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

# 2 組が離れていることを言う言い方
APART = re.compile(
    "離れ|分かれ|別れ|分離|分け(?:られ|たい|る)|別々|遠[いく]|見分け|区別"
    "|(?:違う|異なる|別の)(?:所|場所|位置|まとまり|グループ|クラスタ)")

# 2 組の話でなく, グループの分け方そのものを指す言い方. 2 組の離れとして読まない
MANNER = re.compile("分かれ(?:方|かた)")

# 打ち消すと離れていることになる言い方. 先に「離れる」に置き換える
UNMIXED = re.compile(
    "(?:混[ざじ]ら|重なら|同じ(?:所|場所|位置|まとまり|グループ|クラスタ)に"
    "(?:入ら|なら|並ば))(?:ない|ず|ません)")

# 離れていると言い切らない言い方. ある文では比べない (「離れすぎない」や「離れた所では
# なく近くに並ぶ」を, 離れているかで測ると逆になるため)
UNSURE = re.compile(
    "近|ない|なく|なけ|なさ|ません|ず(?:に|$)|まい|すぎ|過ぎ|にく|づら|難し")

# 2 つの値を並べて挙げる言い方. 「A の曲と B の曲」「A、B」の形と, 「A は B と」の形
LISTED = re.compile(r"[^。]{0,30}(と|や|、|,|・|/|vs\.?)[\s「『\"'(]*")
AGAINST = (re.compile(r"[^。、]{0,10}[はが][\s「『\"'(]*"),
           re.compile(r"[\s」』\"')]*(の[^。、]{0,10}?)?(と|から)"))

# 相手を表さない「と」
ADVERBS = re.compile("(はっきり|くっきり|きっちり|きちん|ちゃん|しっかり|自然|もっ|ずっ)と")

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
        表 (値の前後の空白は除く. 読めなければ空. 返した表は書き換えない)
    """
    for encoding in ENCODINGS:
        try:
            frame = pd.read_csv(path, dtype=str, keep_default_na=False,
                                sep=separator, encoding=encoding)
        except (OSError, ValueError):
            continue
        frame = frame.apply(lambda column: column.str.strip())
        return frame
    frame = pd.DataFrame()

    return frame


def tables_of(problem: dict) -> list[tuple[str, tuple, str]]:
    """
    データの場所にある表を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    tables: list[tuple[str, tuple, str]]
        read_table に渡す値の並び. データがフォルダなら直下の表, 表ならその 1 つ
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
            stamp = (state.st_size, state.st_mtime_ns)
            tables.append((str(path), stamp, separator))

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


def script_of(letter: str) -> str:
    """
    文字の種類を返す関数

    Parameters
    ----------
    letter: str
        1 文字 (plain でそろえた文字. 空でもよい)

    Returns
    ----------
    script: str
        latin (英数字), kanji, katakana か, 語の切れ目が種類では分からないほかの文字
        の空
    """
    script = ("latin" if re.match("[0-9a-z]", letter)
              else "kanji" if re.match("[\u3005\u3400-\u9fff]", letter)
              else "katakana" if re.match("[\u30a1-\u30fa\u30fc]", letter)
              else "")

    return script


def places_of(name: str, text: str) -> list[int]:
    """
    値が, 別の語の一部でなく文に出てくる場所を返す関数

    「東京都」の中の「京都」や, 「面白い」の中の「白」を読まない

    Parameters
    ----------
    name: str
        値 (plain でそろえたもの)
    text: str
        文 (plain でそろえたもの)

    Returns
    ----------
    places: list[int]
        初めの文字の位置. 前後の文字が, 値の端の文字と同じ種類の所は除く
    """
    places, start = [], text.find(name)
    while start >= 0:
        end = start + len(name)
        before, after = text[max(start - 1, 0):start], text[end:end + 1]
        if not any(script_of(edge) and script_of(edge) == script_of(beside)
                   for edge, beside in ((name[0], before), (name[-1], after))):
            places.append(start)
        start = text.find(name, start + 1)

    return places


def named_values(text: str, values: list[str]) -> list[tuple[str, int]]:
    """
    文に出てくる値と場所を, 出てくる順に返す関数

    Parameters
    ----------
    text: str
        文 (plain でそろえたもの)
    values: list[str]
        表の列の値 (重なりの無いもの)

    Returns
    ----------
    found: list[tuple[str, int]]
        値と, 初めに出てくる場所. 長い値から先に読む (「Gang Starr」の中の「Gang」
        を別の値と数えない). 数だけの値と 1 文字の英字は, 別の意味で文に出やすい
        ので読まない
    """
    rest, found = text, []
    for value in sorted(values, key=len, reverse=True):
        name = plain(value)
        if not name or name not in rest or is_number(name) or (
            len(name) < 2 and name.isascii()
        ):
            continue
        places = places_of(name, rest)
        if places:
            found.append((value, places[0]))
        for place in places:
            rest = rest[:place] + "\0" * len(name) + rest[place + len(name):]
    found.sort(key=lambda item: item[1])

    return found


def is_apart(text: str, found: list[tuple[str, int]]) -> bool:
    """
    文が, 2 つの値の組は離れていると言い切っているかを返す関数

    Parameters
    ----------
    text: str
        1 つの文 (apart_sentences の結果)
    found: list[tuple[str, int]]
        2 つの値と場所 (named_values の結果)

    Returns
    ----------
    apart: bool
        「A の曲と B の曲が離れる」か「A の曲は B の曲と離れる」の形か. ほかの相手と
        離れる文と, 離れていると言い切らない文は False
    """
    (first, start), (second, place) = found
    between = text[start + len(plain(first)):place]
    after = text[place + len(plain(second)):]
    against = AGAINST[1].match(after)
    if LISTED.fullmatch(between) is None:
        if AGAINST[0].fullmatch(between) is None or against is None:
            return False
        after = after[against.end():]
    told = APART.search(after)
    if told is None:
        return False

    # 「鳥と離れる」のような別の相手と, 離れると言う前か直後の打ち消し
    head = ADVERBS.sub("", after[:told.start()])
    tail = re.split("[、,]", after[told.end():])[0]
    apart = not re.search("と|から", head) and not (
        "近" in between + head or UNSURE.search(tail))

    return apart


def apart_sentences(text: str) -> list[str]:
    """
    確かめ方の文のうち, 離れていることを言う文を返す関数

    Parameters
    ----------
    text: str
        確かめ方の文

    Returns
    ----------
    sentences: list[str]
        plain でそろえた文の並び (「混ざらない」は「離れる」に置き換える)
    """
    parts = re.split("[。\n!?]", plain(text))
    sentences = [UNMIXED.sub("離れる", MANNER.sub("", part))
                 for part in parts]
    sentences = [part for part in sentences if APART.search(part)]

    return sentences


@functools.lru_cache(maxsize=32)
def named_sets(
    path: str, stamp: tuple, separator: str, text: str, skipped: Optional[str]
) -> Optional[tuple[str, list[str]]]:
    """
    文に比べる 2 組の値が出てくる列を見つける関数

    Parameters
    ----------
    path: str
        表の場所
    stamp: tuple
        大きさと更新の時刻 (read_table と同じ)
    separator: str
        区切りの文字
    text: str
        1 つの文 (apart_sentences の結果)
    skipped: Optional[str]
        見ない列 (ファイルの場所の列)

    Returns
    ----------
    found: Optional[tuple[str, list[str]]]
        列の名前と 2 つの値. 同じ 2 つの値が別の列にもあれば, 件数の多い列. 違う値
        の列が 2 つ以上あれば, どちらを比べるか決められないので None
    """
    frame = read_table(path, stamp, separator)
    found: dict[str, tuple[int, list[str]]] = {}
    for column in frame.columns:
        if column == skipped:
            continue
        sizes = frame[column].value_counts()
        named = named_values(text, list(sizes[sizes >= MIN_ROWS].index))
        if len(named) == 2 and is_apart(text, named):
            names = [value for value, _ in named]
            found[str(column)] = int(sizes[names].sum()), names
    if len({tuple(map(plain, names)) for _, names in found.values()}) != 1:
        return None
    column = max(found, key=lambda name: found[name][0])
    sets = (column, found[column][1])

    return sets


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
        タの表そのものなら None), column, first, second, together (無いか, 書いた
        列が表に無ければ None), counts (組ごとの件数). 見つからなければ None
    """
    told = [written.get(key) for key in ("column", "first", "second")]
    sentences = apart_sentences(text)
    if not all(told) and not sentences:
        return None
    for table in tables_of(problem):
        path, frame = Path(table[0]), read_table(*table)
        # データの表そのものは 1 行が 1 件. フォルダの表は, ファイルの列で件と結ぶ
        alone = path == Path(str(data_location(problem))).expanduser()
        files = None if alone else file_column(path, frame)
        if files is None and not alone:
            continue
        found = ((told[0], told[1:]) if all(told) and told[0] in frame.columns
                 else None if all(told) else next(filter(None, (
                     named_sets(*table, sentence, files)
                     for sentence in sentences)), None))
        if found is None:
            continue
        column, names = found
        counts = [int((frame[column] == name).sum()) for name in names]
        if min(counts) < MIN_ROWS:
            continue
        together = written.get("together") or together_column(
            frame, column, names)
        if together not in frame.columns:
            together = None
        sets = {"table": path.name, "file_column": files, "column": column,
                "first": names[0], "second": names[1], "together": together,
                "counts": counts}
        return sets

    return None


def item_table(
    problem: dict, sets: Optional[dict]
) -> tuple[Optional[str], Optional[str]]:
    """
    件ごとの情報 (名前など) を持つ表を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    sets: Optional[dict]
        compared_sets の結果 (組を比べないなら None)

    Returns
    ----------
    table: tuple[Optional[str], Optional[str]]
        表のファイルの名前と, ファイルの場所の列. 比べる組があればその表, 無ければ
        データのフォルダにある初めの表 (データが表そのものか, 表が無ければ両方とも
        None)
    """
    if sets is not None:
        table = (sets["table"] if sets["file_column"] else None,
                 sets["file_column"])
        return table
    source = Path(str(data_location(problem))).expanduser()
    for path, *rest in tables_of(problem) if source.is_dir() else []:
        column = file_column(Path(path), read_table(path, *rest))
        if column is not None:
            return Path(path).name, column

    return None, None
