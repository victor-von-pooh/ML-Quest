# 写真や音声のフォルダに置いた表のうち, 読み込まれていないものを伝える部分. ML-EDA
# は, 直下の metadata.csv の, 列 file_name のある表だけを読み, ほかの名前の表は何も
# 言わずに飛ばす. 使う人からは, 表を一緒に置いたのに列が使えないだけに見える
import csv
import importlib
from pathlib import Path
from typing import Any, NamedTuple, Optional

from ml_quest.content_shapes import BESIDE_TABLE, FILE_COLUMN

# 列の名前をそのまま読める表と, 中を読まずに名前だけで表とみなすファイルの拡張子.
# .json は, カメラの位置や領域の印を書いたファイルのことが多いので入れない
PLAIN_TABLES = (".csv", ".tsv")
OTHER_TABLES = (".xlsx", ".xlsm", ".xls", ".parquet", ".jsonl")

# 音声のフォルダの, 時間の区間を書いた表の名前 (ML-EDA の SEGMENTS_TABLE の写し.
# 食い違いはテストで確かめる)
SEGMENTS_TABLE = "segments.csv"

# 1 件ずつの値の表とみなす, フォルダの中の表の数の上限. これより多ければ, 計測の
# 記録などが件ごとに 1 つずつ入っているとみなす
MOST_TABLES = 5

# ファイルの場所の列とみなす, 値がフォルダの中のファイルに当たる割合の下限
MATCHED = 0.5


class Loose(NamedTuple):
    # 読み込まれていない表の, フォルダから見た場所と, ファイルの場所が並ぶ列 (無いか,
    # 中を読まない表なら空), その列の値を書き直さずに使えるか
    place: str
    column: str
    exact: bool


def loose_message(data: Any, location: Optional[str]) -> tuple[str, str]:
    """
    フォルダに置いた表を読み込んでいないことと, 使うときの直し方を伝える関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    location: Optional[str]
        読んだデータの場所

    Returns
    ----------
    message: tuple[str, str]
        画面の文 (伝えることが無ければ空) と, 重大度. ファイルの場所の列が見つか
        った表は warning, 読んだファイルと関わりがあるか分からない表は info
    """
    media = importlib.import_module("ml_eda.media")
    root = Path(location) if location else None
    items = item_places(data)
    if root is None or not items or not root.is_dir() or (
        root / "dataset.yaml"
    ).is_file():
        return "", "info"
    source, noun = data.source or {}, media.METADATA_KINDS[data.kind]["noun"]
    label = source.get("label_table") or {}
    beside = bool(source.get("metadata"))
    found = loose_tables(data, root, items)
    matched = [item for item in found if item.column]
    if matched:
        message = matched_text(matched, noun, items[0], beside), "warning"
    elif label and label["table"] != BESIDE_TABLE:
        message = label_text(root / label["table"], label), "info"
    elif found and not beside:
        message = blank_text(found, noun, items[0]), "info"
    else:
        message = "", "info"

    return message


def item_places(data: Any) -> list[str]:
    """
    件ごとの, フォルダから見たファイルの場所を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    places: list[str]
        場所 (一緒に置いた表を読む種類のデータでなければ空)
    """
    kinds = importlib.import_module("ml_eda.media").METADATA_KINDS
    if data.kind not in kinds:
        return []

    # 長い録音を区間に分けたデータの path は, 区間の名前
    column = "file" if (data.source or {}).get("sound_split") else (
        kinds[data.kind]["column"]
    )
    places = [str(place) for place in data.frame[column].dropna()] \
        if column in data.frame else []

    return places


def loose_tables(data: Any, root: Path, items: list[str]) -> list[Loose]:
    """
    フォルダの中の, 読み込まれていない表を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    root: Path
        読んだフォルダ
    items: list[str]
        件ごとの, ファイルの場所 (1 つ以上)

    Returns
    ----------
    found: list[Loose]
        場所の順の表. 件として読んだファイルと, 件と同じ名前の表 (件ごとの計測の
        記録など) は除く. 表が多過ぎれば空
    """
    media = importlib.import_module("ml_eda.media")
    source = data.source or {}
    stems = {Path(place).stem for place in items}
    read = {str(place) for name in data.frame.columns
            for place in data.frame[name].dropna()
            if isinstance(place, str)
            and place.lower().endswith((*PLAIN_TABLES, *OTHER_TABLES))}
    read |= {(source.get("label_table") or {}).get("table")}
    if source.get("metadata") or source.get("unread_metadata"):
        read.add(BESIDE_TABLE)
    if data.kind == "audio":
        read.add(SEGMENTS_TABLE)
    places = [file.relative_to(root).as_posix() for file in media.list_files(
        root, (*PLAIN_TABLES, *OTHER_TABLES), media.IMAGE_LEVELS
    )]
    places = [place for place in places
              if place not in read and Path(place).stem not in stems]
    if not 0 < len(places) <= MOST_TABLES:
        return []
    files = media.list_files(
        root, tuple({Path(place).suffix.lower() for place in items} - {""}),
        media.IMAGE_LEVELS
    )
    keys = media.file_keys(root, files)
    found = [Loose(place, *file_column(root / place, keys))
             for place in places]

    # 名前も列もそろった表を読み込んでいないのは, 足す列が無いとき
    found = [item for item in found
             if (item.place, item.column) != (BESIDE_TABLE, FILE_COLUMN)]

    return found


def file_column(table: Path, keys: list[dict[str, int]]) -> tuple[str, bool]:
    """
    表の, フォルダの中のファイルの場所が並ぶ列を返す関数

    Parameters
    ----------
    table: Path
        表のファイル
    keys: list[dict[str, int]]
        場所, 名前, 拡張子を除いた名前からファイルを引く辞書 (ML-EDA の file_keys)

    Returns
    ----------
    column: tuple[str, bool]
        ファイルに一番多く当たる列 (無ければ空) と, 値が全て, フォルダから見た場所
        のままか
    """
    media = importlib.import_module("ml_eda.media")
    if table.suffix.lower() not in PLAIN_TABLES:
        return "", False
    try:
        header, rows = media.table_header(table), media.head_rows(table)
    except (OSError, ValueError, csv.Error):
        return "", False
    best, most, exact = "", 0, False
    for index, name in enumerate(header):
        values = [row[index] for row in rows
                  if len(row) > index and row[index].strip()]
        hits = sum(media.find_file(keys, value) >= 0 for value in values)
        if name and hits > most and hits >= MATCHED * len(values):
            best, most = name, hits
            exact = all(media.metadata_key(value) in keys[0]
                        for value in values)

    return best, exact


def matched_text(
    found: list[Loose], noun: str, example: str, beside: bool
) -> str:
    """
    ファイルの場所の列がある表の, 使い方を伝える文を作る関数

    Parameters
    ----------
    found: list[Loose]
        読み込まれていない表 (1 つ以上)
    noun: str
        件の呼び方 (例: 画像)
    example: str
        1 件目のファイルの, フォルダから見た場所
    beside: bool
        metadata.csv を読んだか

    Returns
    ----------
    text: str
        文
    """
    names = "、".join(item.place for item in found)
    exact = beside or all(item.exact for item in found)
    if beside:
        way = f"使う列を {BESIDE_TABLE} に移して、"
    elif len(found) > 1:
        way = (f"1 つの表にまとめて {BESIDE_TABLE} という名前の CSV で選んだフォル"
               f"ダの直下に置き、{noun}の場所の列の名前を {FILE_COLUMN} にして、")
    else:
        way = placed_text(found[0].place, found[0].column)
    text = (
        f"フォルダの中の表 {names} は、読み込んでいません。{noun}ごとの値とし"
        f"て使うなら、{way}フォルダごと入れ直してください。"
    ) + ("" if exact else (
        f"列 {FILE_COLUMN} には、選んだフォルダから見た{noun}の場所 (例: "
        f"{example}) を書きます。"
    ))

    return text


def placed_text(place: str, column: str) -> str:
    """
    1 つの表を, 読み込まれる名前と置き場所に直すやり方の文を作る関数

    Parameters
    ----------
    place: str
        フォルダから見た, 表の場所
    column: str
        ファイルの場所が並ぶ列

    Returns
    ----------
    text: str
        文 (「、」で終わり, 後ろに続ける形)
    """
    renamed = "" if column == FILE_COLUMN else (
        f"列 {column} の名前を {FILE_COLUMN} に変えて、"
    )
    if place == BESIDE_TABLE:
        text = renamed
    elif "/" in place or not place.lower().endswith(".csv"):
        text = (f"表を {BESIDE_TABLE} という名前の CSV で選んだフォルダの直下に"
                f"置き、{renamed}")
    elif renamed:
        text = f"表の名前を {BESIDE_TABLE} に、{renamed}"
    else:
        text = f"表の名前を {BESIDE_TABLE} に変えて、"

    return text


def label_text(table: Path, record: dict) -> str:
    """
    ラベルの列だけを読んだ表の, ほかの列の使い方を伝える文を作る関数

    Parameters
    ----------
    table: Path
        表のファイル
    record: dict
        ML-EDA が残した表の記録 (table, file_column, label_column)

    Returns
    ----------
    text: str
        文 (ほかの列が無ければ空)
    """
    media = importlib.import_module("ml_eda.media")
    place, label = record["file_column"], record["label_column"]
    others = [name for name in media.table_header(table)
              if name and name not in (place, label)]
    if not others:
        return ""
    shown = "、".join(others[:MOST_TABLES]) + (
        " など" if len(others) > MOST_TABLES else ""
    )
    text = (
        f"表 {table.name} からは、列 {label} だけを読みました。ほかの列 ({shown}"
        f") も使うなら、{placed_text(table.name, place)}フォルダごと入れ直して"
        "ください。"
    )

    return text


def blank_text(found: list[Loose], noun: str, example: str) -> str:
    """
    ファイルの場所の列が見つからない表の, 使い方を伝える文を作る関数

    Parameters
    ----------
    found: list[Loose]
        読み込まれていない表 (1 つ以上)
    noun: str
        件の呼び方 (例: 画像)
    example: str
        1 件目のファイルの, フォルダから見た場所

    Returns
    ----------
    text: str
        文
    """
    names = "、".join(item.place for item in found)
    text = (
        f"フォルダの中の表 {names} は、読み込んでいません。{noun}ごとの値を書いた"
        f"表なら、どの{noun}の行かを書いた列 {FILE_COLUMN} (例: {example}) を付け、"
        f"{BESIDE_TABLE} という名前の CSV で選んだフォルダの直下に置いて、フォルダ"
        "ごと入れ直してください。"
    )

    return text
