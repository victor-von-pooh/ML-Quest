# 1 回の計算の平面の場を, 時刻の順に並べて 1 つの .npy に保存したデータを, 時刻ごと
# の件に分けて読むかどうかの決定. チャンネルの多い立体と形だけでは見分けられない
# ので, 式で組み立てる課題では, そのデータの形を見せて聞く
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ml_quest.compose_names import FRAME_WORDS
from ml_quest.compose_role import is_composed
from ml_quest.problem import applies, get_value, is_answered, set_value
from ml_quest.questions import BY_ID, PART, STACKED, STACKED_TITLE

# フォルダに並べた .npy の, ML-EDA の読み込みの名前
FOLDER_LOADER = "array_folder"

# 先頭の軸を時刻として分ける設定の名前 (ML-EDA の OPTION_NAMES の写し. 同じことを
# テストで確かめる)
TIMES_OPTION = "split_frames"

# 時刻, 成分, 縦, 横の軸の数. これより多ければ, ML-EDA が聞かずに分ける
PLANE_AXES = 4

# 時刻ごとに分けると答えたときの値
TIMES_WAY = "times"


def with_times(
    problem: dict, location: Path, options: dict, loader: Optional[str],
    eda: Any
) -> tuple[dict, Optional[dict]]:
    """
    時刻を並べた平面の場の .npy を, 時刻ごとの件に分ける読み方の設定を返す関数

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
        shape (1 つのファイルの形), split (分けたか). 件の数は, 読んだ後に
        counted_times が足す. 形で決まるか, 設定で選んでいれば None
    """
    if TIMES_OPTION in options or not location.is_dir():
        return options, None
    name = loader or next(
        (item["loader"] for item in eda.detect(location, **options)), ""
    )
    shapes = plane_shapes(location) if name == FOLDER_LOADER else []
    rests = {shape[1:] for shape in shapes}
    if len(rests) != 1 or (
        eda.arrays.guess_channel_axis(next(iter(rests))) is None
    ):
        return options, None

    # 先頭の長さがファイルごとに違えば, 1 つのファイルを 1 件としては読めない
    if len(set(shapes)) > 1:
        return {**options, TIMES_OPTION: True}, None
    shape = list(shapes[0])
    if shape[0] < 2:
        return options, None
    record = {"shape": shape, "split": wants_times(problem, shape)}
    if record["split"]:
        options = {**options, TIMES_OPTION: True}

    return options, record


def plane_shapes(location: Path) -> list[tuple[int, ...]]:
    """
    フォルダの .npy の形を, 中身を読まずに返す関数

    Parameters
    ----------
    location: Path
        データの場所

    Returns
    ----------
    shapes: list[tuple[int, ...]]
        ファイルごとの形 (軸の数が 4 つでないものか, 形の読めないものが 1 つでも
        あれば空. 読めない理由は ML-EDA が伝える)
    """
    shapes = []
    for file in sorted(location.rglob("*.npy")):
        try:
            shape = np.load(file, mmap_mode="r").shape
        except (OSError, ValueError, EOFError):
            return []
        if len(shape) != PLANE_AXES or 0 in shape:
            return []
        shapes.append(tuple(int(size) for size in shape))

    return shapes


def wants_times(problem: dict, shape: list[int]) -> bool:
    """
    今の答えでは, 時刻ごとの件に分けて読むかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    shape: list[int]
        今のデータの, 1 つのファイルの形

    Returns
    ----------
    wanted: bool
        分けて読むか (式で組み立てない課題と, 前に入れた, 1 つの時刻の形の違うデ
        ータへの答えでは False)
    """
    record = times_record(problem)
    wanted = is_composed(problem) and (
        get_value(problem, STACKED) == TIMES_WAY
    ) and (record is None or record["shape"][1:] == shape[1:])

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
    whole = isinstance(shape, list) and len(shape) == PLANE_AXES and all(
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
    if record is None or not applies(problem, BY_ID[role]) or (
        bool(record.get("split")) == wants_times(problem, record["shape"])
    ):
        return None
    key = STACKED if is_composed(problem) else role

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


def times_note(problem: dict, source: dict) -> Optional[tuple[str, str, str]]:
    """
    1 つのファイルの時刻を件に分けたかどうかを伝える, 気付きの中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    source: dict
        ML-EDA の Data の source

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
    frames = (source.get("array_choice") or {}).get("frames")
    level, key = "info", "data.source" if record is None else STACKED
    if frames is not None:
        text = split_text(frames)
        if record is not None:
            text += "時刻でなければ「いいえ」を選んでください。"
    elif record is not None:
        if is_answered(get_value(problem, STACKED)):
            return None
        level = "warning"
        text = (
            f"1 つのファイルを 1 件とし、{record['files']:,} 件として読みました。"
            "1 つのファイルに 1 回の計算の全ての時刻が並んでいるなら「はい」を選"
            "んでください。"
        )
    elif holds_planes(source):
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


def holds_planes(source: dict) -> bool:
    """
    1 つの .npy に, 成分のある平面か立体が並んでいるかを返す関数

    Parameters
    ----------
    source: dict
        ML-EDA の Data の source

    Returns
    ----------
    held: bool
        フォルダに入れて選べば, 時刻ごとの件に分けられる形か
    """
    side = (source.get("arrays") or {}).get("input") or {}
    held = (source.get("array_choice") or {}).get("form") == ".npy" and (
        side.get("channel_axis") is not None and len(side["shape"]) > 2
    )

    return held
