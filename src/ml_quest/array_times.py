# 1 回の計算の場を, 時刻の順に並べて 1 つの .npy に保存したデータを, 時刻ごとの件に
# 分けて読むかどうかの決定. 1 件ずつの立体と形だけでは見分けられないので, 式で組み
# 立てる課題では, そのデータの形を見せて聞く
from pathlib import Path
from typing import Any, Callable, Optional
from zipfile import BadZipFile

from ml_quest.compose_names import FRAME_WORDS
from ml_quest.compose_role import is_composed
from ml_quest.problem import applies, get_value, is_answered, set_value
from ml_quest.questions import BY_ID, PART, STACKED, STACKED_TITLE

# フォルダに並べた .npy か .npz の, ML-EDA の読み込みの名前
FOLDER_LOADER = "array_folder"

# 1 回の計算の配列を 1 つにまとめたファイルの拡張子. 中の配列の場所は
# run_000.npz/force の形
PACKED_SUFFIX = ".npz"

# 先頭の軸を時刻として分ける設定の名前 (ML-EDA の OPTION_NAMES の写し. 同じことを
# テストで確かめる)
TIMES_OPTION = "split_frames"

# 聞くことのある軸の数. (時刻, 縦, 横) の 3 つと, 成分か奥行の軸のある 4 つ. これよ
# り多ければ, ML-EDA が聞かずに分ける
TIMED_AXES = (3, 4)

# 時刻ごとに分けると答えたときの値
TIMES_WAY = "times"


def with_times(
    problem: dict, location: Path, options: dict, loader: Optional[str],
    eda: Any
) -> tuple[dict, Optional[dict]]:
    """
    時刻を並べた場の .npy を, 時刻ごとの件に分ける読み方の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        読み方の設定
    loader: Optional[str]
        答えから決まった読み込みの名前 (None なら ML-EDA の推定)
    eda: Any
        ML-EDA

    Returns
    ----------
    result: tuple[dict, Optional[dict]]
        読み方の設定 (分けなければ渡されたまま) と, 形だけでは決まらないときの記録
        shape (1 つのファイルの形. 時刻の数が違えば一番長いもの), files (ファイルの
        数), even (全てのファイルが同じ形か), split (分けるか). 時刻が並ぶようには
        見えないか, 設定で選んでいるか, 1 件としても時刻ごとにも読めなければ None
    """
    if TIMES_OPTION in options or not location.is_dir():
        return options, None
    name = loader or next(
        (item["loader"] for item in eda.detect(location, **options)), ""
    )
    listed = field_shapes(location, options, eda.arrays) if (
        name == FOLDER_LOADER
    ) else []
    shapes = set(listed)
    if not holds_times(shapes, eda.arrays.guess_channel_axis):
        return options, None

    # 先頭の長さがファイルごとに違えば, 1 件としては読めないので, 聞くことが無い
    shape, even = list(max(shapes)), len(shapes) == 1
    split = is_composed(problem) and (not even or wants_times(problem, shape))
    if shape[0] < 2 or not even and not split:
        return options, None
    if split:
        options = {**options, TIMES_OPTION: True}
    record = {"shape": shape, "files": len(listed), "even": even,
              "split": split}

    return options, record


def field_shapes(
    location: Path, options: dict, arrays: Any
) -> list[tuple[int, ...]]:
    """
    フォルダの配列の形を, 中身を読まずに返す関数

    Parameters
    ----------
    location: Path
        データの場所
    options: dict
        読み方の設定
    arrays: Any
        ML-EDA の arrays (入力と正解の決め方を, 読むときと同じにする)

    Returns
    ----------
    shapes: list[tuple[int, ...]]
        入力のファイルごとの形 (軸の数が TIMED_AXES に無いか, 組にした正解と先頭の
        長さが違うか, 読めないものが 1 つでもあれば空. 読めない理由は ML-EDA が伝え
        る)
    """
    table = location / arrays.METADATA_TABLE
    try:
        files = arrays.folder_pairs(location, arrays.read_metadata(
            table, "array"
        ) if table.is_file() else None, options)["files"]
        shapes, *others = [
            [None if file is None else file_shape(file, arrays)
             for file in side] for side in files
        ]
    except (OSError, ValueError, EOFError, KeyError, BadZipFile):
        return []
    # 組として読むと, 正解の無い件は None になる
    if any(len(shape) not in TIMED_AXES or 0 in shape for shape in shapes) or (
        any(other is not None and other[:1] != shape[:1]
            for side in others for shape, other in zip(shapes, side))
    ):
        shapes = []

    return shapes


def file_shape(file: Path, arrays: Any) -> tuple[int, ...]:
    """
    1 つの配列の形を, 中身を読まずに返す関数

    Parameters
    ----------
    file: Path
        .npy か, 配列が 1 つだけの .npz か, .npz の中の配列の場所
        (run_000.npz/force)
    arrays: Any
        ML-EDA の arrays

    Returns
    ----------
    shape: tuple[int, ...]
        形

    Raises
    ----------
    KeyError
        その名前の配列が .npz に無い場合
    """
    pack = next((place for place in file.parents if (
        place.suffix.lower() == PACKED_SUFFIX and place.is_file()
    )), None)
    headers = arrays.file_headers(pack or file)
    name = next(iter(headers), "") if pack is None else (
        file.relative_to(pack).as_posix()
    )
    shape = tuple(headers[name][0])

    return shape


def holds_times(
    shapes: set[tuple[int, ...]], guess: Callable[[tuple], Optional[int]]
) -> bool:
    """
    配列の先頭の軸が, 時刻かもしれないかを返す関数

    Parameters
    ----------
    shapes: set[tuple[int, ...]]
        ファイルの形の種類
    guess: Callable[[tuple], Optional[int]]
        1 件の形からチャンネルの軸を推定する関数 (ML-EDA の
        guess_channel_axis. 先頭なら 0, 最後なら -1, 無ければ None)

    Returns
    ----------
    held: bool
        先頭を除いた形がそろっていて, その中に成分の軸があるか, 先頭がチャンネルに
        見えなければ True
    """
    rests = {shape[1:] for shape in shapes}
    if len(rests) != 1:
        return False
    rest = rests.pop()
    if len(rest) > 2 and guess(rest) is not None:
        return True

    # 成分の軸の無い場. 1 枚の画像なら, 先頭か最後がチャンネルに見える
    places = {guess((shape[0], *rest[-2:])) for shape in shapes}
    held = None in places and -1 not in places

    return held


def wants_times(problem: dict, shape: list[int]) -> bool:
    """
    全てのファイルが同じ形のデータを, 今の答えでは, 時刻ごとの件に分けて読むかを返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    shape: list[int]
        今のデータの, 1 つのファイルの形

    Returns
    ----------
    wanted: bool
        分けて読むか (前に入れた, 1 つの時刻の形の違うデータへの答えでは False)
    """
    record = times_record(problem)
    wanted = get_value(problem, STACKED) == TIMES_WAY and (
        record is None or record["shape"][1:] == shape[1:]
    )

    return wanted


def times_record(problem: dict) -> Optional[dict]:
    """
    データを読んだときの, 時刻の軸か決まらない形の記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    record: Optional[dict]
        with_times の記録 (無いか, 手で崩してあれば None)
    """
    reading = get_value(problem, "data.reading")
    record = reading.get("stacked") if isinstance(reading, dict) else None
    if not isinstance(record, dict):
        return None
    shape = record.get("shape")
    whole = isinstance(shape, list) and len(shape) in TIMED_AXES and all(
        isinstance(size, int) for size in [*shape, record.get("files")]
    )
    record = record if whole else None

    return record


def times_changed(problem: dict) -> Optional[str]:
    """
    時刻ごとの件に分けるかどうかが, データを読んだときの答えから変わったかを返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    key: Optional[str]
        変えた答えの問いの識別子 (この問いか, 役割. 読み直しが要らなければ None.
        機械学習を使わないと答えていれば, 役割の問いが無いので None)
    """
    record, role = times_record(problem), f"{PART}.role"
    if record is None or not applies(problem, BY_ID[role]):
        return None
    composed = is_composed(problem)
    wanted = composed and (
        not record.get("even") or wants_times(problem, record["shape"])
    )
    key = STACKED if composed else role
    if bool(record.get("split")) == wanted:
        key = None

    return key


def forget_times(problem: dict, before: dict) -> None:
    """
    前に入れた別の形のデータへの, 先頭の軸が時刻かの答えを消す関数

    先頭の長さだけが違うデータは, 時刻の数だけを変えた計算とみて, 答えを残す

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定 (書き換える)
    before: dict
        入れる前の問題の設定

    Returns
    ----------
    None
    """
    old, new = times_record(before), times_record(problem)
    if old is not None and (
        new is None or new["shape"][1:] != old["shape"][1:]
    ):
        set_value(problem, STACKED, None)


def shape_text(shape: list[int]) -> str:
    """
    配列の形を, 画面の文で返す関数

    Parameters
    ----------
    shape: list[int]
        形

    Returns
    ----------
    text: str
        「50 x 2 x 64 x 64」の形の文
    """
    text = " x ".join(f"{size:,}" for size in shape)

    return text


def stacked_title(problem: dict) -> str:
    """
    先頭の軸が時刻かの問いの題を, 入れたデータの形で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    title: str
        問いの題 (形の記録が無ければ, 形を入れない題)
    """
    record = times_record(problem)
    title = STACKED_TITLE if record is None else (
        f"1 つのファイルの形は {shape_text(record['shape'])} です。"
        f"{record['shape'][0]:,} は時刻の数ですか"
    )

    return title


def stacked_label(problem: dict, value: Any) -> Optional[str]:
    """
    先頭の軸が時刻かの選択肢の言葉を, 入れたデータの件の数で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    value: Any
        選択肢の値

    Returns
    ----------
    label: Optional[str]
        選択肢の言葉 (記録が無ければ None. 問いの元の言葉のまま)
    """
    record = times_record(problem)
    if record is None:
        return None
    files, times = record["files"], record["shape"][0]
    if value == TIMES_WAY:
        aim = "計算ごとに" if files > 1 else "時刻の順に"
        label = (
            f"はい、時刻の数です ({files:,} 回の計算の {files * times:,} 件とし"
            f"て読み、学習用と検証用は{aim}分けます)"
        )
    else:
        label = ("いいえ、違います (1 つのファイルを 1 件とし、"
                 f"{files:,} 件として読みます)")

    return label


def times_note(
    problem: dict, source: dict, count: int,
    guess: Callable[[tuple], Optional[int]]
) -> Optional[tuple[str, str, str]]:
    """
    1 つのファイルの時刻を件に分けたかどうかを伝える, 気付きの中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    source: dict
        ML-EDA の Data の source
    count: int
        読んだ件の数
    guess: Callable[[tuple], Optional[int]]
        1 件の形からチャンネルの軸を推定する関数 (holds_times と同じ)

    Returns
    ----------
    note: Optional[tuple[str, str, str]]
        重大度 (時刻の数かに答えていなければ warning), 問いの識別子, 画面の文. 式
        で組み立てないか, 分けないと答えたか, 時刻が並ぶようには見えない配列なら
        None
    """
    if not is_composed(problem):
        return None
    record = times_record(problem)
    asked = record is not None and bool(record.get("even"))
    frames = (source.get("array_choice") or {}).get("frames")
    level, key = "info", STACKED if asked else "data.source"
    if frames is not None:
        text = split_text(frames)
        if asked:
            text += "時刻でなければ「いいえ」を選んでください。"
    elif asked:
        if is_answered(get_value(problem, STACKED)):
            return None
        level = "warning"
        text = (
            f"1 つのファイルを 1 件とし、{record['files']:,} 件として読みました。"
            "1 つのファイルに 1 回の計算の全ての時刻が並んでいるなら「はい」を選"
            "んでください。"
        )
    elif is_one_run(source, count, guess):
        text = (
            "選んだファイルの先頭の軸の 1 つずつを、独立した件として読みました。1 "
            "回の計算の時刻を並べたファイルなら、フォルダに入れて、そのフォルダを"
            "選んでください。"
        )
    else:
        return None

    return level, key, text


def split_text(frames: dict) -> str:
    """
    時刻ごとの件に分けて読んだことを, 画面の文で返す関数

    Parameters
    ----------
    frames: dict
        計算の数と, 時刻の数の幅 (ML-EDA の array_choice の frames)

    Returns
    ----------
    text: str
        画面の文 (時刻の数が計算ごとに違えば, 時刻でなかったときの直し方も)
    """
    run, time = FRAME_WORDS
    least, most = frames["least"], frames["most"]
    counted = f"{least:,}" if least == most else f"{least:,} から {most:,}"
    text = (
        "1 つのファイルを 1 回の計算とし、時刻ごとの件に分けて読みました。計算は "
        f"{frames['files']:,} 回、時刻の数は {counted} です。計算の名前は列 "
        f"{run}、時刻の番号は列 {time} に入っています。"
    )
    if least != most:
        text += ("時刻でなければ、全てのファイルを同じ形にそろえて入れ直してくだ"
                 "さい。")

    return text


def is_one_run(
    source: dict, count: int, guess: Callable[[tuple], Optional[int]]
) -> bool:
    """
    選んだ 1 つの .npy に, 1 回の計算の時刻が並んでいるかもしれないかを返す関数

    Parameters
    ----------
    source: dict
        ML-EDA の Data の source
    count: int
        読んだ件の数 (先頭の軸の長さ)
    guess: Callable[[tuple], Optional[int]]
        1 件の形からチャンネルの軸を推定する関数 (holds_times と同じ)

    Returns
    ----------
    held: bool
        フォルダに入れて選べば, 時刻の数かを聞く形か
    """
    side = (source.get("arrays") or {}).get("input") or {}
    if (source.get("array_choice") or {}).get("form") != ".npy" or not side:
        return False

    # 記録の形は, チャンネルの軸を先頭にそろえてある (無ければ長さ 1 を足してある)
    item = side["shape"][0 if side.get("channel_axis") is not None else 1:]
    held = len(item) > 1 and holds_times({(count, *item)}, guess)

    return held
