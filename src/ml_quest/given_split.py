# 入れたデータに書いてある, 学習用, 検証用, テスト用の分け方. 論文の結果と比べら
# れるように, 役割「式で組み立てる」のレシピの下書きは, 無作為に分けずにこの分け
# 方を使う. 全ての行を見るので, データを入れたときに 1 度だけ調べ, 問題の設定の
# data.split に残す. 分け方のようでも使えなかったものは, テスト用の件が学習用に黙
# って混ざらないように data.unused_split に残し, 無作為に分けることを伝える
from collections import Counter
from pathlib import PurePosixPath
from typing import Any, Mapping, Optional

import pandas as pd

# 分割の名前と, 画面に出す名前 (数える順)
SPLIT_TITLES = {"train": "学習用", "valid": "検証用", "test": "テスト用"}

# 学習用でない分け方を書いたとみなす値のうち, 分け方として読めないもの. eval や
# holdout は, データによって検証用のこともテスト用のこともあるので, どちらかに決
# めない
REST_WORDS = ("評価", "評価用", "eval", "evaluation", "holdout", "hold-out")

# 1 枚のグラフの, 答えのある頂点を分けるときの, 検証用とテスト用の割合
PART_RATIOS = {"valid": 0.15, "test": 0.15}

# 大きな表の全ての列を数えないように, 初めに見る値の数
SAMPLED = 200

# 分け方の列とみなす値の種類の上限と, 文に並べる値の数の上限
MOST_KINDS, LISTED = 10, 3

# 分け方ごとのカメラの位置のファイルの名前の, 分け方の前の部分
SCENE_FILE = "transforms_"


def given_split(data: Any, names: Mapping[str, str]) -> dict:
    """
    読んだデータに書いてある分け方を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    names: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前 (ML-EDA の GIVEN_SPLITS)

    Returns
    ----------
    found: dict
        split (column に分け方の列, counts に分割の名前から件数, 分け方の無い件
        があれば lacking に True, 値が 1 件も無い列のある分割があれば absent に
        absent_columns の結果. 使える分け方が無ければ None) と,
        unused_split (分け方のようでも使えないもの. unused_text の形. 無ければ
        None)
    """
    # 写真とカメラの位置のファイルに書いてある分け方は, ML-EDA が列にする
    cameras = (data.source or {}).get("cameras") or {}
    written = cameras.get("split_column")
    files = [] if written else unread_files(cameras.get("files") or [], names)
    if files:
        return {"split": None, "unused_split": {"files": files}}
    columns = [written] if written else [str(name) for name in data.frame]
    found = [item for name in columns
             if (item := column_split(data.frame, name, names))]

    # 分け方の同じ列が 2 つあれば, 先の列を使う
    usable: list[dict] = []
    for item in found:
        if "counts" in item and not any(
            split_names(data.frame[item["column"]], names).equals(
                split_names(data.frame[other["column"]], names)
            ) for other in usable
        ):
            usable.append(item)
    split = usable[0] if len(usable) == 1 else None
    unused = None
    if len(usable) > 1:
        unused = {"columns": [item["column"] for item in usable]}
    elif found and split is None:
        unused = found[0]
    absent = {} if split is None else absent_columns(data.frame, split, names)
    if absent:
        split = {**split, "absent": absent}

    return {"split": split, "unused_split": unused}


def absent_columns(
    frame: pd.DataFrame, split: Mapping[str, Any], names: Mapping[str, str]
) -> dict[str, list[str]]:
    """
    ほかの分割には値があるのに, その分割には値が 1 件も無い列を返す関数

    正解を付けずに配られたテスト用のデータなど. その列を使う課題では, その分割の件は書
    き出されない

    Parameters
    ----------
    frame: pd.DataFrame
        データの表
    split: Mapping[str, Any]
        column_split の結果 (counts のあるもの)
    names: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前

    Returns
    ----------
    absent: dict[str, list[str]]
        分割の名前から, 列の名前 (そのような列の無い分割は入れない)
    """
    named = split_names(frame[split["column"]], names)
    held = frame.notna()
    gaps = [column for column in frame
            if held[column].any() and not held[column].all()]
    absent = {}
    for name in split["counts"]:
        rows = held.loc[named == name, gaps]
        lost = [str(column) for column in gaps if not rows[column].any()]
        if lost:
            absent[name] = lost

    return absent


def split_names(values: pd.Series, names: Mapping[str, str]) -> pd.Series:
    """
    列の値を, 分割の名前にする関数

    Parameters
    ----------
    values: pd.Series
        分け方の列
    names: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前

    Returns
    ----------
    named: pd.Series
        行ごとの分割の名前 (分割の名前でない値と空の行は空の文字)
    """
    named = values.map(
        lambda value: names.get(str(value).strip().lower(), "")
    ).astype(object)

    return named


def unread_files(files: list[str], names: Mapping[str, str]) -> list[str]:
    """
    分け方ごとのカメラの位置のファイルのうち, どの分割か分からないものを返す関数

    ML-EDA は, そのようなファイルが 1 つでもあれば分け方の列を作らず, その写真も
    ほかの写真と同じように読む

    Parameters
    ----------
    files: list[str]
        読んだファイルの場所
    names: Mapping[str, str]
        ファイルの名前に書ける分け方から, 分割の名前

    Returns
    ----------
    unread: list[str]
        ファイルの名前 (分け方ごとに分けたファイルでなければ空)
    """
    titles = {
        path.name: path.stem[len(SCENE_FILE):].lower()
        for path in map(PurePosixPath, files)
        if path.name.lower().startswith(SCENE_FILE)
    }
    unread = [file for file, title in titles.items() if title not in names]
    known = any(title in names or title in REST_WORDS
                for title in titles.values())

    return unread if known and len(titles) > 1 else []


def column_split(
    frame: Any, column: str, names: Mapping[str, str]
) -> Optional[dict]:
    """
    列に分け方が書いてあれば, まとめる関数

    Parameters
    ----------
    frame: Any
        データの表
    column: str
        列の名前
    names: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前

    Returns
    ----------
    split: Optional[dict]
        given_split の split の形. 学習用と, それ以外を書いた列でも, どの分割か
        決められない値があれば, column と values (その値). 分け方の列でないか,
        学習用か, それ以外の片方しか無ければ None
    """
    # 大きな表の全ての列を数えないように, 一部の値で見分ける
    if column not in frame:
        return None
    train = {key for key in names if names[key] == "train"}
    rest = {*REST_WORDS, *(key for key in names if key not in train)}
    step = max(1, len(frame) // SAMPLED)
    first = frame[column].dropna().iloc[:1]
    if not any(
        isinstance(value, str) and value.strip().lower() in train | rest
        for value in (*first, *frame[column].iloc[::step])
    ):
        return None

    # 値の種類ごとに数え, どの分割かを決める
    kinds = {str(value): int(count) for value, count
             in frame[column].value_counts().items() if count}
    words = {value: value.strip().lower() for value in kinds}
    if len(kinds) > MOST_KINDS or not train & {*words.values()} or (
        not rest & {*words.values()}
    ):
        return None
    unread = [value for value in kinds if words[value] not in names]
    if unread:
        return {"column": column, "values": unread}
    counts: Counter = Counter()
    for value, count in kinds.items():
        counts[names[words[value]]] += count
    split: dict[str, Any] = {"column": column, "counts": {
        name: counts[name] for name in SPLIT_TITLES if counts[name]
    }}
    if frame[column].isna().any():
        split["lacking"] = True

    return split


def unused_text(unused: dict) -> str:
    """
    分け方のようでも使えなかったものと, 使えるようにする直し方を伝える文を作る
    関数

    Parameters
    ----------
    unused: dict
        given_split の unused_split. files (どの分割か分からないファイル),
        columns (分け方の列が 2 つ以上あるときの, その列), column と values (分
        け方の列と, どの分割か分からない値) のどれか

    Returns
    ----------
    text: str
        画面の文
    """
    if "files" in unused:
        text = (
            f"カメラの位置のファイル {listed(unused['files'])} の写真を、学習用、"
            "検証用、テスト用のどれにするか決められないので、全ての写真を無作為"
            "に分けます。元の分け方のとおりに分けるなら、ファイルの名前を "
            "transforms_train.json、transforms_val.json、transforms_test.json "
            "のどれかに直すか、使わないファイルを外してから、データを入れ直して"
            "ください。"
        )
        return text
    if "columns" in unused:
        names = "」「".join(unused["columns"][:LISTED])
        text = (
            f"分け方を書いた列が {len(unused['columns'])} つあり (「{names}」)、"
            "どれを使うか決められないので、無作為に分けます。書いてあるとおりに"
            "分けるなら、使わない方の列を除いてから、データを入れ直してください。"
        )
        return text
    text = (
        f"列「{unused['column']}」に分け方が書いてありますが、"
        f"{quoted_values(unused['values'])}を学習用、検証用、テスト用のどれに"
        "するか決められないので、無作為に分けます。書いてあるとおりに分けるなら"
        "、その値を train、valid、test のどれかに直してから、データを入れ直して"
        "ください。"
    )

    return text


def quoted_values(values: list[str]) -> str:
    """
    列の値を, かぎ括弧に入れて並べる関数

    Parameters
    ----------
    values: list[str]
        列の値

    Returns
    ----------
    text: str
        並べた文字 (空白だけの値は, 読んで分かる言い方にする)
    """
    text = listed([f"「{value}」" if value.strip() else "空白だけの値"
                   for value in values])

    return text


def listed(names: list[str]) -> str:
    """
    名前を, 初めのいくつかだけ並べる関数

    Parameters
    ----------
    names: list[str]
        名前

    Returns
    ----------
    text: str
        並べた文字 (多ければ「など」と数を付ける)
    """
    text = "、".join(names[:LISTED])
    if len(names) > LISTED:
        text += f" など {len(names)} 個"

    return text


def part_sizes(count: int) -> dict[str, int]:
    """
    値のある件数から, 学習用, 検証用, テスト用の件数を決める関数

    書き出す学習のコードの part_marks と同じ決め方

    Parameters
    ----------
    count: int
        値のある頂点か辺の数

    Returns
    ----------
    sizes: dict[str, int]
        分割の名前から件数 (3 つに分けられなければ空)
    """
    held = {part: max(1, round(count * ratio))
            for part, ratio in PART_RATIOS.items()}
    sizes = {"train": count - sum(held.values()), **held}
    if sizes["train"] < 1:
        sizes = {}

    return sizes
