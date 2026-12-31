# 1 件にそろう配列を入れた .npz (ロボットの記録の obs と action など) の, 読み方の決
# 定. 1 件が 1 列の並びの配列だけなら, ML-EDA の推定では, ファイルの初めの 1 つの配
# 列だけを表として読み, 残りの配列を使えない. 式で組み立てる課題では, 1 件にそろう全
# ての配列を読む. 表として読む方も問いで選べる. どちらを求めるかも問いで選べる. この
# 決まりの前に入れたデータの読み方は変えない
from pathlib import Path
from typing import Any, Optional

from ml_quest.array_sets import (
    EXTRA_OPTION, FILE_LOADER, FILE_SUFFIX, KINDS_WAY, TABLE_WAY, chosen_way,
    held_turns, is_named, is_seen, named, set_options, sets_record,
    with_action, with_goal
)
from ml_quest.compose_role import is_composed
from ml_quest.problem import applies, get_value
from ml_quest.questions import BY_ID, PART

# numpy のファイルを表として読む, ML-EDA の読み込みの名前
TABLE_LOADER = "npy"

# data.reading の, 役割で読み方が決まる .npz を, どちらの役割で読んだかの項目の名前
PACKS = "packs"

# 使っていない配列の後に続ける文. 前に表として読んだデータは, 入れ直すと全ての配列を
# 読める. 1 件に 1 つの値だけなら, 1 つの表にする. ほかは, 読めない型か形の配列
ATTACH_TEXT = (
    "使うには、データを外してから、同じファイルを入れ直してください。"
)
TABLE_TEXT = (
    "使うには、全ての列を 1 つの CSV にまとめて、入れ直してください。"
)
KINDS_TEXT = "使えるのは、数の配列と、1 件に 1 つの値の配列です。"


def table_guess(
    problem: dict, location: Path, options: dict, eda: Any,
    origin: Optional[Path] = None, arrays: bool = False
) -> Optional[dict]:
    """
    表としても, 1 件にそろう配列としても読める .npz の, 両方の読み方を返す関数

    配列としてしか読まない .npz でも, 名前で向きの決まらない 2 つの配列か, 1 件に 1
    つの値があれば, どれを求めるかを選べるように返す

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        読み方の設定
    eda: Any
        ML-EDA
    origin: Optional[Path] = None
        元のファイルの場所 (コピーして入れるときだけ)
    arrays: bool = False
        表に見えるファイルも, 数値の配列として読む課題か

    Returns
    ----------
    guess: Optional[dict]
        ML-EDA の guess_kinds の結果と同じ形の files, clear, readings と, table
        (表として読むときの name (配列の名前) と columns (列の数. 表にできなけれ
        ば None) と, 1 件に 1 つの値の配列の名前の values) か, 表として読まなけれ
        ば settled (True. まとめ方を聞かない). そろう配列が 1 つだけか, 3 つ以上で
        ML-EDA の guess_kinds が返すか, 読み方を設定で選んでいるか, この決まりの前
        に読んだデータを入れ直すところなら None. 表として読まないデータでは, 1 件に
        1 つの値が無くて, 名前で向きが決まるときも None
    """
    if options or location.suffix.lower() != FILE_SUFFIX or (
        not location.is_file()
    ):
        return None
    found = [item["loader"] for item in eda.detect(location)]
    tabled = found[:1] == [TABLE_LOADER] and not arrays
    if FILE_LOADER not in found or not (
        tabled or arrays or found[0] == FILE_LOADER
    ) or is_kept(
        problem, location, TABLE_LOADER if tabled else FILE_LOADER, origin
    ) or not tabled and eda.guess_kinds(location) is not None:
        return None

    # 入力と正解と, 件の数の同じ残りの配列
    headers = eda.arrays.file_headers(location)
    chosen = eda.arrays.choose_arrays(headers, {"extra": True}, location.name)
    main, target = chosen["input"], chosen["target"]
    names = [main, *(
        name for name in chosen["others"]
        if name != target and name not in chosen["held"]
    ), *([] if target is None else [target])]
    count = headers[main][0][:1]
    values = [name for name, (shape, dtype) in headers.items()
              if shape[:1] == count and eda.arrays.is_single(shape)
              and dtype.kind in eda.arrays.COLUMN_KINDS
              and name not in names]
    reading = {
        "names": names, "main": main, "target": target,
        "items": headers[main][0][0], "options": {EXTRA_OPTION: True}
    }
    reading["named"] = is_named(reading, eda)
    [reading] = held_turns(
        problem, {"readings": [reading]}, is_seen(problem, location, origin)
    )["readings"]
    if len(names) + len(values) < 2 or not tabled and not values and (
        reading["named"]
    ):
        return None
    first, (shape, _) = next(iter(headers.items()))
    guess = {"files": 1, "clear": True, "readings": [reading]}
    guess |= {"table": {"name": first, "values": values, "columns": (
        (*shape, 1)[1] if len(shape) in (1, 2) else None
    )}} if tabled else {"settled": True}

    return guess


def is_kept(
    problem: dict, location: Path, loader: str, origin: Optional[Path] = None
) -> bool:
    """
    この決まりの前に読んだデータを, 同じ読み込みでもう一度読むところかを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    location: Path
        これから読むデータの場所
    loader: str
        これから読むときの, 読み込みの名前
    origin: Optional[Path] = None
        元のファイルの場所 (コピーして入れるときだけ)

    Returns
    ----------
    kept: bool
        同じ場所か, 同じ元のファイルのデータを, 書いた式の名前と向きのまま読み直す
        なら True
    """
    reading = get_value(problem, "data.reading")
    kept = get_value(problem, "data.loader") == loader and (
        not isinstance(reading, dict) or PACKS not in reading
    ) and is_seen(problem, location, origin)

    return kept


def table_loader(problem: dict, guess: Optional[dict]) -> Optional[str]:
    """
    役割と, まとめ方の問いの答えで決まる, 読み込みの名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    guess: Optional[dict]
        table_guess の結果

    Returns
    ----------
    loader: Optional[str]
        全ての配列を読む読み込みの名前 (式で組み立てないか, 表として読むと答えてい
        れば None. None なら ML-EDA の推定のまま)
    """
    loader = FILE_LOADER if guess is not None and is_composed(problem) and (
        chosen_way(problem, guess) != TABLE_WAY
    ) else None

    return loader


def with_table(
    problem: dict, location: Path, options: dict, guess: dict,
    origin: Optional[Path] = None
) -> tuple[dict, Optional[dict]]:
    """
    1 件にそろう配列を全て読む設定と, 後で答え直されたかを調べる記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        これから読むデータの場所
    options: dict
        読み方の設定
    guess: dict
        table_guess の結果
    origin: Optional[Path] = None
        元のファイルの場所 (コピーして入れるときだけ)

    Returns
    ----------
    result: tuple[dict, Optional[dict]]
        読み方の設定と, array_sets の with_sets の記録と同じ形の記録 (式で組み立て
        ない課題では, 渡された設定と None)
    """
    if not is_composed(problem):
        return options, None
    # ほかの役割で読んだだけなら, 式の向きはまだ決まっていない
    seen = sets_record(problem) is not None and (
        is_seen(problem, location, origin)
    )
    record = with_action(problem, {
        **guess, "way": KINDS_WAY, "sought": None, "asks": True
    }, seen)
    record["way"] = chosen_way(problem, record)
    record = with_goal(problem, record, seen)
    options = set_options(options, record)

    return options, record


def packs_changed(problem: dict) -> bool:
    """
    役割で読み方が決まる .npz で, 式で組み立てるかが, 読んだときの役割から変わったか
    を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    changed: bool
        読み直しが要るか (この決まりの前に入れたデータには記録が無いので False. 機
        械学習を使わないと答えていれば, 役割の問いが無いので False)
    """
    reading = get_value(problem, "data.reading")
    read = reading.get(PACKS) if isinstance(reading, dict) else None
    changed = isinstance(read, bool) and (
        applies(problem, BY_ID[f"{PART}.role"])
        and is_composed(problem) != read
    )

    return changed


def unread_arrays_text(
    problem: dict, source: dict, rows: int, location: Path, eda: Any
) -> str:
    """
    表として読んだ .npz の, 式で使えない配列を伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    source: dict
        ML-EDA の読み込みの記録 (Data の source)
    rows: int
        読んだ表の行の数
    location: Path
        読んだデータの場所
    eda: Any
        ML-EDA

    Returns
    ----------
    text: str
        画面の文 (式で組み立てる課題でないか, 表として読むと自分で選んだか, 行と件
        の数の同じ配列がほかに無ければ空)
    """
    unread, record = source.get("unread_arrays"), sets_record(problem)
    names = [str(item["name"]) for item in (unread or {}).get("arrays") or []
             if item["shape"][:1] == [rows]]
    if not names or not is_composed(problem) or (
        record is not None and record["way"] == TABLE_WAY
    ):
        return ""
    if not unread["as_arrays"]:
        how = TABLE_TEXT
    else:
        # 新しく入れるときに, 全ての配列を読めるか
        again = table_guess({}, location, {}, eda) is not None
        how = ATTACH_TEXT if again else KINDS_TEXT
    text = (
        f"{unread['read']} だけを表として読みました。{named(names)} は使って"
        f"いません。{how}"
    )

    return text
