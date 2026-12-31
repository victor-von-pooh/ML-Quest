import copy
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
from operator import attrgetter
import os
from pathlib import Path
import re
import shutil
from typing import Any, Iterable, Optional, Sequence, Union
import uuid

import numpy as np
import pandas as pd
import yaml

from ml_quest.alike_rows import rows_alike
from ml_quest.array_sets import (
    CLASS_WAY, FOLDERS_OPTION, INPUT_OPTION, SINGLE_WAY, TARGET_OPTION,
    action_note, apart_sets, forget_sets, goal_name, is_seen, named_field,
    role_note, set_options, sets_note, sets_record, told_sets, unsure_note,
    with_sets
)
from ml_quest.array_tables import (
    PACKS, table_guess, table_loader, unread_arrays_text, with_table
)
from ml_quest.array_times import forget_times, times_note, with_times
from ml_quest.check import (
    DECISION_TASKS, ITEMS_KINDS, finding, is_column_part, location_message
)
from ml_quest.column_kinds import (
    beside_kinds, column_levels, kind_traits, listed_kinds, table_traits
)
from ml_quest.compose_files import (
    TABLE_FILE, file_kind, table_way, with_files
)
from ml_quest.compose_hints import TEXT_EXAMPLE
from ml_quest.compose_language import is_nested
from ml_quest.compose_names import (
    CONTENT_NAMES, FILE_WORDS, FRAME_WORDS, MAX_NAMES
)
from ml_quest.compose_padded import LENGTH_FINDINGS, length_text
from ml_quest.compose_role import (
    data_columns, data_traits, file_columns, is_composed, joined_columns,
    loading_options, read_composed, row_count_message, takes_all_rows,
    talking_columns, talking_fronts, used_data, used_rows, written_columns,
    written_split
)
from ml_quest.compose_rows import run_column, source_names
from ml_quest.compose_talks import counted_text, joined_talk, read_talks
from ml_quest.conditions import repeated_conditions
from ml_quest.content_shapes import (
    CLASS_COLUMN, CLASSED_KINDS, COMPLEX_DTYPE, class_traits, content_shapes,
    counter_columns, mark_clocks, run_record, single_numbers
)
from ml_quest.demonstrations import demonstration_record
from ml_quest.folder_pairs import (
    PICTURE_LOADER, separate_text, unread_text, wave_text, with_pairs
)
from ml_quest.item_forms import is_drafted, with_forms
from ml_quest.long_sounds import (
    SECONDS_OPTION, recording_scenes, sounds_note, sounds_record
)
from ml_quest.loose_tables import loose_message
from ml_quest.form import CONTENT_MATERIALS
from ml_quest.given_split import given_split, unused_text
from ml_quest.materials import image_columns
from ml_quest.open_errors import missing_reason, open_reason
from ml_quest.parts import require_single
from ml_quest.place_kinds import value_integers
from ml_quest.problem import (
    DECISION_NAMES, GATHERED, active_value, alike_column, answer, applies,
    chosen_steps, content_kind_of, data_location,
    fill_demonstrations, fill_goals, fill_integers, fill_scenes, fill_sought,
    forget_columns, forget_demonstrations, get_value, holds_graphs,
    is_chained, live_cameras, place_draft, placed_columns, read_goal,
    reading_options, scene_column, seeks_whole, set_value, sets_drafted,
    settle_form, skips_payoff, upgrade_problem
)
from ml_quest.questions import (
    AHEAD, AHEAD_TITLE, BY_ID, CONTENT_LOADERS, DEMONSTRATION_LOADER,
    FILE_ID_COLUMNS, GOAL, JOINED_COLUMNS, PART, SOUGHT_COLUMN, SPLIT_NAMES,
    TEXT_COLUMN, TOGETHER
)

# まとめて分ける列の値の種類が, 確かめるのに少ないとみなす数 (ML-EDA は, これより
# 少ないと, テスト用を作らないことがある)
FEW_TOGETHER = 4

# 行が少ないとみなす行の数
FEW_ROWS = 100

# 1 行を表の行として数える ML-EDA の種類 (他の種類は 1 行が画像や撮影の
# 1 件なので件で数える)
ROW_KINDS = ("table", "timeseries")

# 系列を分ける列の候補とする, 値の種類の上限
SERIES_UNIQUE = 50

# 分類の目的の列の候補とする, 値の種類の上限
CLASS_UNIQUE = 20

# 文の列の候補とする ML-EDA の列の型. 短い文は種類の少ない列 (categorical)
# か, 行ごとに違う値 (id) と推定される
TEXT_TYPES = ("text", "categorical", "id")

# 時刻の列の候補の理由に出す, 読み込みの設定 time_column の名前. 持ち主は
# ML-EDA の OPTION_NAMES. ML-Quest の中心は ML-EDA に依存しないのでコピーを
# 置き, ML-EDA を入れた環境のテスト (tests/test_names.py) で同じことを
# 確かめる
TIME_COLUMN_NAME = "日時の列"

# 問題の設定に関わる ML-EDA の気付き (重大度はそのまま. 数値の配列は,
# 正解の配列が無い, 正解にした配列が推定, モデルの例が無い, 似た件がある
# か, 何回目の記録かを終わりの印などから数えたかの 5 つ. 軸の読み方などはデータの分
# 析の段階が伝える)
RELEVANT_FINDINGS = {
    "target_missing", "class_imbalance", "high_missing", "duplicate_rows",
    "irregular_interval", "no_target_array", "guessed_arrays", "space_3d",
    "grouped_items", "unread_metadata", "merged_splits", "missing_targets",
    "counted_runs",
}

# 写真と組にしたカメラの位置の, ML-EDA の気付きの名前の始まり. カメラの座標系の
# 向きを知らないと光線の式を書けないので, 式で組み立てる課題で伝える. ロボットの記録
# の深度のカメラの気付きも, 式の値の単位を決めているので, 同じに伝える
CAMERA_FINDINGS = ("camera", "depth_camera")

# 組にした画像や音声の相手が欠けたり, 大きさや周波数が違ったりすることの, ML-EDA
# の気付き. 相手を式で使うので, 式で組み立てる課題で伝える
PAIR_FINDINGS = {"paired_missing", "paired_extra", "paired_shapes",
                 "paired_rates", "unpaired_files", "paired_numbers",
                 "paired_zeros", "paired_marks"}

# 組の相手の形か周波数がそろっていない気付きと, その文のうち, 手順を足すように伝える
# 所. 手順はレシピの下書きに入れるので, 替える
UNEVEN_FINDINGS = {"paired_shapes", "paired_rates"}
MATERIAL_ADVICE = re.compile(r"(?:材料 \S+ の )?1 件ごとの前処理に.*$")
DRAFT_TEXT = "そろえる手順は、データの分析の下書きに入ります。"

# 何回目の記録かを数えて列に入れたという ML-EDA の文の, 分割の選び方の案内. 分け方は
# ML-Quest が下書きに入れるので替える. 数える前に読んだ問題では, 読み直しを勧める
RUNS_ADVICE = re.compile(r"と数え、何回目かを列 (\S+) に入れました。.*$")
COUNTED_TEXT = (
    r"と数え、何回目かを列 \1 に入れました。行が時刻の順に並んでいない記録では、回の"
    "数が本当と違うことがあります。"
)
UNCOUNTED_TEXT = (
    r"と数えられます。データを読み直すと、何回目かを列 \1 に入れるので、同じ回の件を"
    "まとめて分けられます。1 件ずつ無作為に分けると、学習に使った件とほとんど同じ件"
    "で確かめることになり、値が実際より良く出ます。"
)

# 計算の名前を種類の番号として使う式では, まとめて分けないことを伝える文
LEARNED_TEXT = (
    "式で {column} を種類の番号として使うので、計算ごとにまとめず、件ごとに分けま"
    "す。まとめると、検証用の計算の番号が学習されません。確かめられるのは、学習に"
    "使った計算の、別の時刻での値です。"
)

# 測れなかった所を 0 と書いた画像の気付きに足す, その所を除く式の例
ZEROS_TEXT = (
    "D を {name} を出すモデルとすると、「差: sum(({name} > 0) * abs(D(image) - {na"
    "me})) / count({name} > 0)」と書けます。"
)

# 数値の配列の同梱のモデルの例 (ML-ModelControl) がある空間の軸の数と,
# 例が受け付ける入力の空間の軸の長さの下限 (例は 1/4 まで縮めるため). 定義
# 元は ML-ModelControl. ML-Quest 本体は ML-ModelControl に依存しないので
# コピーを置き, ML-ModelControl を入れた環境のテストで同じことを確かめる
ARRAY_EXAMPLE_SPACES = (1, 2)
MIN_ARRAY_SIZE = 4

# 同じ形の配列を出す実数の例 (field_to_field) で, 入力のチャンネルの数を
# 受け取る層の名前. 定義元は ML-ModelControl の例で, 違えばテストが落ちる
FIELD_INPUT_LAYERS = ("enc1a", "skip")

# 読み方として持たない設定 (時刻の列は答えから毎回付ける)
VOLATILE_OPTIONS = {"time_column"}

# 実演の記録の読み込みの, 何歩分の行動をまとめるかの設定の名前
STEPS_OPTION = "chunk"

# 目標の写真にするカメラの, 読み込みの設定の名前 (同じ)
GOAL_OPTION = "goal"

# ファイルの組の正解の種類ごとの, 入力と正解のディレクトリの名前 (ML-EDA
# の合成の見本と同じ. recipe_from の下書きが使う)
PAIR_NAMES = {"mask": ("images", "masks"),
              "point_cloud": ("captures", "clouds")}

# ファイルの組の正解の種類ごとの, ML-EDA の書き出しの関数
EXPORT_FUNCTIONS = {"mask": "export_image_masks",
                    "point_cloud": "export_capture_clouds"}

# コピーごとのサブディレクトリの名前 (16 進の桁数. 片付けはこの名前だけ)
COPY_DIGITS = 12
COPY_NAME = re.compile(f"[0-9a-f]{{{COPY_DIGITS}}}")

# データの中には写せないことと, HDF5 は写さずには使えないことの, 画面の文
INSIDE_MESSAGE = "コピー先が元のフォルダの中です。外のフォルダを選んでください。"
HDF5_MESSAGE = (
    "HDF5 は中身を広げて写してから使うので、写す先のフォルダの外に置いた HDF5 "
    "を選んでください。"
)

# ML-EDA のファイルの組のデータセットの読み方の名前と, 読めるバージョンの組 (ML-EDA
# の ITEMS_FORMAT_VERSIONS のコピー. バージョン 3 はバージョン 2 に中身の手順を足したバージョン)
ITEMS_LOADER = "items"
ITEMS_VERSIONS = (2, 3)

# 1 つの場面の写真とカメラの位置のフォルダを, 1 回の撮影として読む読み込みと,
# 写真 1 枚を 1 件として読む読み込みの名前
CAPTURE_LOADER = "capture"
PHOTO_LOADER = "image_folder"

# データを読んだ結果で決まる data の項目 (put_reading が入れる. レシピと書き出し
# の設定のような, 読んだ結果でない項目は入れない). reading は, 読み方に効いた
# 答え (reading_of)
READING_KEYS = ("origin", "loader", "options", "size", "modified",
                "text_columns", "talk_columns", "continued_columns",
                "missing_depth", "shapes", "levels", "split",
                "unused_split", "scenes", "interval_seconds", "reading",
                 "demonstrations", "rows", "opened")

# 表の, ML-EDA の読み込みの名前 (ML-EDA の kind が table のもの. 表の生成の
# 骨組みが入れたデータを確かめる)
TABLE_LOADERS = ("csv", "json", "parquet", "excel", "npy")

# 会話の列かを見る行の数の上限 (会話でない行が混ざっていても見分けられる数)
TALK_ROWS = 100

# inspect_key がディレクトリの中で大きさと時刻を見るファイルの数の上限
# (超えた分は数だけを見る)
STAT_FILES = 10000



def import_eda() -> Any:
    """
    追加の依存の ML-EDA を読み込む関数

    Parameters
    ----------
    None

    Returns
    ----------
    module: Any
        ml_eda

    Raises
    ----------
    ValueError
        入っていない場合 (ml-quest[data] で入れる)
    """
    # 使うときだけの読み込み
    try:
        import ml_eda
    except ImportError as error:
        raise ValueError(
            "データを読むには ML-EDA が必要です (ml-quest[data] で入れてください)。"
        ) from error
    module = ml_eda

    return module


def read_data(
    path: Union[str, Path], loader: Optional[str], options: dict,
    time_column: Optional[str]
) -> tuple[Any, Optional[str]]:
    """
    ML-EDA の読み込みでデータを読み, 答えた時刻の列を合わせる関数

    Parameters
    ----------
    path: Union[str, Path]
        データの場所
    loader: Optional[str]
        読み込みの種類 (None なら ML-EDA が判定)
    options: dict
        読み込みの設定 (時刻の列を除く)
    time_column: Optional[str]
        答えた時刻の列

    Returns
    ----------
    result: tuple[Any, Optional[str]]
        ML-EDA の Data と, 時刻の列の通知 (答えた列が無い場合など)
    """
    # まず推定で読み (系列を分ける列も推定する), 時刻の列が答えと違えば
    # 答えた列を日時の列に指定して読み直し
    eda = import_eda()
    location = Path(path).expanduser()
    data = eda.load_data(location, loader=loader, **options)
    note = None
    columns = [str(name) for name in data.frame.columns]
    if time_column and time_column not in columns:
        note = (f"答えた時刻の列 {time_column} がデータにありません "
                "(時刻の列を答え直すか、データを入れ直してください)")
    elif time_column and data.roles.get("time") != time_column:
        data = eda.load_data(location, loader=loader,
                             **{**options, "time_column": time_column})
    result = (data, note)

    return result


def role_columns(problem: dict) -> dict[str, str]:
    """
    入れたデータの読み込みが役割を付けた列 (ファイルの場所の列など) を返す
    関数

    同じデータ (場所, 読み込み, 設定, 更新の時刻) は読み直さない. 読めない
    か, ML-EDA が無いか, データを入れていなければ空

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    roles: dict[str, str]
        列の名前から役割の名前 (ML-EDA の Data.roles の鍵) への辞書
    """
    # 鍵は読み方と更新の時刻
    data = get_value(problem, "data")
    if not isinstance(data, dict) or not data.get("source"):
        return {}
    options = json.dumps(reading_options(problem) or {}, sort_keys=True,
                         default=str)
    found = cached_roles(str(data["source"]), data.get("loader"), options,
                         data.get("modified"))
    roles = dict(found)

    return roles


@functools.lru_cache(maxsize=16)
def cached_roles(
    source: str, loader: Optional[str], options: str, modified: Any
) -> tuple[tuple[str, str], ...]:
    """
    データを読み, 役割を付けた列を覚えて返す関数

    Parameters
    ----------
    source: str
        データの場所
    loader: Optional[str]
        読み込みの種類
    options: str
        読み込みの設定 (JSON の文字)
    modified: Any
        更新の時刻 (変わったら読み直す)

    Returns
    ----------
    found: tuple[tuple[str, str], ...]
        列の名前と役割の名前の組 (読めなければ空)
    """
    # 役割の鍵と列の名前を, 列の名前から引けるように並べ替え
    try:
        data, _ = read_data(source, loader, json.loads(options), None)
    except (ValueError, OSError, ImportError):
        return ()
    found = tuple((str(column), str(role))
                  for role, column in (data.roles or {}).items()
                  if isinstance(column, str))

    return found


def array_input_shape(problem: dict) -> Optional[list[int]]:
    """
    入れた数値の配列のデータの, 1 件の入力の形を返す関数

    正解の配列の無いデータ (1 件に 1 つの値やクラスを予測する課題) でも使う

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    shape: Optional[list[int]]
        入力の (チャンネルの数, 空間...) の形. データを入れていないか, 数値の
        配列として読めなければ None
    """
    given = side_shapes_of(problem)[0]
    shape = None if given is None else list(given)

    return shape


def array_shapes(problem: dict) -> Optional[tuple[list[int], list[int]]]:
    """
    入れた数値の配列のデータの, 1 件の入力と正解の形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    shapes: Optional[tuple[list[int], list[int]]]
        入力と正解の (チャンネルの数, 空間...) の形. データを入れていない
        か, 数値の配列として読めないか, 正解の配列が無ければ None
    """
    given, target = side_shapes_of(problem)
    if given is None or target is None:
        return None
    shapes = (list(given), list(target))

    return shapes


def side_shapes_of(
    problem: dict
) -> tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]]:
    """
    入れた数値の配列のデータの, 1 件の入力と正解の形を返す関数

    正解の配列が無くても, 入力の形だけを返す

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    shapes: tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]]
        入力と正解の (チャンネルの数, 空間...) の形. データを入れていない
        か, 数値の配列として読めなければ, どちらも None
    """
    shapes = array_traits(problem)[0]

    return shapes


def complex_sides(problem: dict) -> tuple[bool, bool]:
    """
    入れた数値の配列のデータの, 入力と正解が複素数かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sides: tuple[bool, bool]
        入力の配列と正解の配列が複素数か (データを入れていないか, その配列が
        無ければ False)
    """
    sides = array_traits(problem)[1]

    return sides


def array_traits(problem: dict) -> tuple[
    tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]],
    tuple[bool, bool]
]:
    """
    入れた数値の配列のデータを読み, 1 件の形と, 複素数かを返す関数

    同じデータ (場所, 読み込み, 設定, 更新の時刻) は読み直さない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    traits: tuple
        入力と正解の形の組 (side_shapes_of と同じ) と, 入力と正解が複素数か
        の組 (complex_sides と同じ)
    """
    # コピーがまだ無ければ元の場所. どちらも無ければ読まない
    data = get_value(problem, "data")
    source = data_location(problem)
    if not isinstance(data, dict) or not source or (
        CONTENT_LOADERS.get(data.get("loader")) != "array"
        or not Path(source).exists()
    ):
        return (None, None), (False, False)
    options = json.dumps(reading_options(problem) or {}, sort_keys=True,
                         default=str)
    traits = cached_traits(source, data["loader"], options,
                           data.get("modified"))

    return traits


@functools.lru_cache(maxsize=16)
def cached_traits(
    source: str, loader: str, options: str, modified: Any
) -> tuple[
    tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]],
    tuple[bool, bool]
]:
    """
    数値の配列のデータを読み, 1 件の形と, 複素数かをキャッシュして返す関数

    Parameters
    ----------
    source: str
        データの場所
    loader: str
        読み込みの種類
    options: str
        読み込みの設定 (JSON の文字)
    modified: Any
        更新の時刻 (変わったら読み直す)

    Returns
    ----------
    traits: tuple
        入力と正解の形の組 (読めなければ, どちらも None) と, 入力と正解が
        複素数かの組 (読めなければ, どちらも False)
    """
    try:
        data, _ = read_data(source, loader, json.loads(options), None)
    except (ValueError, OSError, ImportError):
        return (None, None), (False, False)
    traits = (item_shapes(data), item_complex(data))

    return traits


def item_shapes(
    data: Any
) -> tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]]:
    """
    ML-EDA が読んだ数値の配列から, 1 件の入力と正解の形を取り出す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    shapes: tuple[Optional[tuple[int, ...]], Optional[tuple[int, ...]]]
        入力と正解の (チャンネルの数, 空間...) の形 (数値の配列でないか,
        正解の配列が無ければ, その側は None)
    """
    found = (data.source or {}).get("arrays") or {}
    given, target = (
        tuple(int(size) for size in side["shape"])
        if isinstance(side, dict) and side.get("shape") else None
        for side in (found.get("input"), found.get("target"))
    )

    return given, target


def item_complex(data: Any) -> tuple[bool, bool]:
    """
    ML-EDA が読んだ数値の配列から, 入力と正解が複素数かを取り出す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    sides: tuple[bool, bool]
        入力の配列と正解の配列が複素数か (数値の配列でないか, 正解の配列が
        無ければ, その側は False)
    """
    found = (data.source or {}).get("arrays") or {}
    given, target = (
        isinstance(side, dict) and side.get("dtype") == COMPLEX_DTYPE
        for side in (found.get("input"), found.get("target"))
    )

    return given, target


def array_example_gap(
    input_shape: Sequence[int], target_shape: Optional[Sequence[int]] = None,
    sides: tuple[bool, bool] = (False, False)
) -> Optional[str]:
    """
    数値の配列の 1 件の形に, 合う同梱のモデルの例が無い理由を返す関数

    Parameters
    ----------
    input_shape: Sequence[int]
        1 件の入力の (チャンネルの数, 空間...) の形
    target_shape: Optional[Sequence[int]] = None
        1 件の正解の形 (並びは入力と同じ. None は 1 件に 1 つの値かクラス)
    sides: tuple[bool, bool] = (False, False)
        入力と正解が複素数か (complex_sides)

    Returns
    ----------
    reason: Optional[str]
        「…なので」か「…ので」で終わる理由 (合う例があれば None)
    """
    # 空間の軸の数が同じで, 例のある数で, 縮められる長さの組だけに例がある
    given = len(input_shape) - 1
    target = given if target_shape is None else len(target_shape) - 1
    reason = None
    if given == target and given not in ARRAY_EXAMPLE_SPACES:
        sides = "入力" if target_shape is None else "入力と正解"
        reason = f"{sides}の空間が {given} 次元なので"
    elif math.prod(input_shape) == 1:
        reason = "入力が 1 件に 1 つの値なので"
    elif given != target:
        reason = (f"入力の空間は {given} 次元、正解の空間は {target} 次元で、"
                  "次元の数が違うので")
    elif not sides[1] and min(input_shape[1:]) < MIN_ARRAY_SIZE:
        size = " × ".join(str(length) for length in input_shape[1:])
        reason = (f"入力の空間 ({size}) に、長さが {MIN_ARRAY_SIZE} より"
                  "短い軸があるので")
    elif sides[0] and not sides[1]:
        reason = "入力が複素数" + (
            "なので" if target_shape is None else "、正解が実数なので"
        )

    return reason


def complex_model_hint(
    input_shape: Sequence[int], target_shape: Optional[Sequence[int]],
    sides: tuple[bool, bool]
) -> Optional[str]:
    """
    入力と正解の片方だけが複素数の課題で, 同梱のモデルの例のどこを替えれば
    使えるかを伝える文を作る関数

    Parameters
    ----------
    input_shape: Sequence[int]
        1 件の入力の (チャンネルの数, 空間...) の形
    target_shape: Optional[Sequence[int]]
        1 件の正解の形 (並びは入力と同じ. None は 1 件に 1 つの値かクラス)
    sides: tuple[bool, bool]
        入力と正解が複素数か (complex_sides)

    Returns
    ----------
    hint: Optional[str]
        例の名前と, 足す部品と, 替える所の文 (両方が複素数か実数なら例の
        まま使え, 形に合う例が無ければ替えても使えないので None)
    """
    if sides[0] == sides[1] or array_example_gap(
        input_shape, target_shape, (False, sides[1])
    ) is not None:
        return None

    # 複素数を受けるのに実数を出すなら実数の例, 逆なら複素数の例から
    space = len(input_shape) - 1
    if sides[0]:
        name = f"field_to_{'value' if target_shape is None else 'field'}"
        hint = (f"例の {name}_{space}d を元にするなら、入力の dtype を "
                "complex64 に替え、入力のすぐ後に、実部と虚部を別々の"
                "チャンネルに分ける部品 (complex.ToChannels) を足し、入力の"
                "チャンネル数を受け取っている層の in_channels を全て 2 倍に"
                "してください")
        if target_shape is not None:
            hint += (f" ({name} の例では {' と '.join(FIELD_INPUT_LAYERS)} の"
                     f" {len(FIELD_INPUT_LAYERS)} つです)")
    else:
        hint = (f"例の wave_to_wave_{space}d を使うときは、入力の dtype を "
                "float32 に替え、入力のすぐ後に、実数を複素数にする部品 "
                "(complex.FromRealImag) を足してください")

    return hint


def source_of(data: Any) -> dict:
    """
    ML-EDA の Data から, 問題の設定に持つ読み方を作る関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    source: dict
        loader, options (時刻の列を除く), size, modified
    """
    # 時刻の列は答えから毎回付けるので持たない
    raw = data.source or {}
    options = {key: value for key, value in (raw.get("options") or {}).items()
               if key not in VOLATILE_OPTIONS}
    if data.kind == "graph":
        options = {**graph_options(raw), **options}
    source = {"loader": raw.get("loader"), "options": options or None,
              "size": raw.get("size"), "modified": raw.get("modified")}

    return source


def graph_options(source: dict) -> dict:
    """
    グラフを分けた列を, 読み方の設定の形で返す関数

    グラフの番号の列は, ML-EDA が値からも見つける. 後から中身の違うデータを読む
    と違う分け方になることがあるので, 書き出しや読み直しで同じ列を使うために残す

    Parameters
    ----------
    source: dict
        ML-EDA の Data の source (グラフ)

    Returns
    ----------
    options: dict
        graph_column と node_column (表ごとに列の名前が違うか, 1 枚のグラフなら
        空)
    """
    used = source.get("name_columns") or {}
    groups = {used.get("node_graph"), used.get("edge_graph")}
    options = {}
    if len(groups) == 1 and None not in groups and used.get("node"):
        options = {"graph_column": groups.pop(), "node_column": used["node"]}

    return options


def content_kind(stages: dict) -> Optional[str]:
    """
    受け渡しの入力の種類を返す関数

    Parameters
    ----------
    stages: dict
        受け渡し (データの分析の content_kind. 問題の設定の
        problem.content_kind_of と同じ値)

    Returns
    ----------
    kind: Optional[str]
        image (画像), text (文), audio (音声), pointcloud (点群), array
        (数値の配列) か graph (グラフ). 表と時系列と, データを入れていなければ
        None
    """
    kind = stages["data"].get("content_kind")

    return kind


def letter_columns(frame: pd.DataFrame) -> list:
    """
    数でも真偽でも日時でもない, 文字の列の名前を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表

    Returns
    ----------
    names: list
        文字の列の名前 (表の列の順)
    """
    names = [name for name in frame.columns
             if not pd.api.types.is_numeric_dtype(frame[name])
             and not pd.api.types.is_bool_dtype(frame[name])
             and not pd.api.types.is_datetime64_any_dtype(frame[name])]

    return names


def added_columns(problem: dict, data: Any) -> set[str]:
    """
    入力の文の列を文として読んだときに増えた列の名前を返す関数

    ML-EDA は文の列を読むと, 文字の数と語の数の列を足す. 入れた表の列では
    ないので, 列の数と使えるデータの列との比べに含めない

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data

    Returns
    ----------
    names: set[str]
        増えた列の名前 (入力の文の列に答えていなければ空)
    """
    if not active_value(problem, TEXT_COLUMN):
        return set()
    names = {str(data.roles[role]) for role in ("length", "words")
             if role in data.roles}

    return names


def missing_depth_of(data: Any) -> Optional[int]:
    """
    入れた撮影のうち, 深度の画像が 1 枚も無いものを数える関数

    写真からカメラの位置だけを求めた撮影も読めるので, 深度を入力に使う雛形で
    学べるかを, データを入れたときに見分ける

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    count: Optional[int]
        深度の無い撮影の数 (撮影でないか, 全てに深度があるか, 深度を読めない
        環境で分からなければ None)
    """
    # 撮影の表の depth_source は, 位置の分かる枚に深度の画像が無ければ空. 読め
    # なかった撮影と, 位置の分かる枚が無い撮影は, 深度の有無が分からないので
    # 数えない
    source = data.source or {}
    if source.get("loader") != "capture" or not source.get("depth_read"):
        return None
    frame = data.frame
    lacking = (frame["depth_source"].isna() & frame["error"].isna()
               & (frame["tracked"] > 0))
    count = int(lacking.sum()) or None

    return count


def text_columns_of(eda: Any, data: Any) -> list[str]:
    """
    表のデータの, ML-EDA が文と見る列の名前を返す関数

    Parameters
    ----------
    eda: Any
        ML-EDA
    data: Any
        ML-EDA の Data

    Returns
    ----------
    names: list[str]
        文の列の名前 (表と時系列でないか, 文字の列が無ければ空)
    """
    # 文字の列だけを, ML-EDA の分析と同じ型の推定で見る (データの分析の段階
    # が文として読むかを決めるのと同じ推定)
    names: list[str] = []
    if data.kind not in ROW_KINDS:
        return names
    frame = data.frame
    picked = letter_columns(frame)
    if not picked:
        return names
    single = dataclasses.replace(data, kind="table", frame=frame[picked],
                                 roles={})
    try:
        columns = eda.profile(single)["columns"]
    except (ValueError, TypeError, KeyError):
        return names
    names = [str(name) for name, info in columns.items()
             if isinstance(info, dict) and info.get("type") == "text"]

    return names


def talk_columns_of(eda: Any, data: Any) -> list[str]:
    """
    表のデータの, 会話 (発言の並び) の入った列の名前を返す関数

    Parameters
    ----------
    eda: Any
        ML-EDA
    data: Any
        ML-EDA の Data

    Returns
    ----------
    names: list[str]
        列の名前 (表と時系列でないか, 会話の列が無ければ空). 欠損を除いた初め
        の TALK_ROWS 行に, 会話が 1 つでもある列
    """
    if data.kind not in ROW_KINDS:
        return []
    names = [
        str(name) for name in letter_columns(data.frame)
        if any(map(eda.is_conversation,
                   data.frame[name].dropna().head(TALK_ROWS)))
    ]

    return names


def continued_columns_of(eda: Any, data: Any, talks: list[str]) -> list[str]:
    """
    会話の入った列のうち, 途中からの会話だけが入った列の名前を返す関数

    問いを別の列に分けたデータでは, 答えの列の会話が assistant の発言から始ま
    る

    Parameters
    ----------
    eda: Any
        ML-EDA
    data: Any
        ML-EDA の Data
    talks: list[str]
        会話の入った列の名前 (talk_columns_of の値)

    Returns
    ----------
    names: list[str]
        列の名前 (初めの TALK_ROWS 行の会話の半分より多くが, assistant の発言
        から始まる列)
    """
    names = [
        str(name) for name in data.frame.columns if str(name) in talks
        and speaks_at(eda.conversations,
                      data.frame[name].dropna().head(TALK_ROWS),
                      0, "assistant")
    ] if talks else []

    return names


def speaks_at(tools: Any, values: Iterable, place: int, role: str) -> bool:
    """
    半分より多くの会話で, 決まった位置の発言が, 決まった役割かを返す関数

    形の違う会話が少しだけ混ざったデータでも, 列の使い方を見分けられるようにす
    る

    Parameters
    ----------
    tools: Any
        ml_eda.conversations
    values: Iterable
        会話の列の値 (会話として読めない値は見ない)
    place: int
        発言の位置 (0 なら初め, -1 なら最後)
    role: str
        役割 (user か assistant)

    Returns
    ----------
    spoken: bool
        その役割の会話の方が多ければ True (会話が無ければ False)
    """
    talks = list(filter(None, map(tools.messages_of, values)))
    count = sum(tools.role_of(talk[place]) == role for talk in talks)
    spoken = 2 * count > len(talks)

    return spoken


def dataset_info(location: Union[str, Path]) -> Optional[dict]:
    """
    ML-EDA の書き出したデータセットの説明を返す関数

    Parameters
    ----------
    location: Union[str, Path]
        データの場所

    Returns
    ----------
    info: Optional[dict]
        dataset.yaml の中身 (dataset.yaml が入ったディレクトリでなければ
        None)

    Raises
    ----------
    ValueError
        dataset.yaml が読めないか, 辞書でない場合
    """
    # ML-EDA に頼らない YAML の直接の読み込み (バージョンの確認は呼ぶ側)
    # 開けないフォルダでは, 在るかを見る所でエラーになる
    path = Path(location) / "dataset.yaml"
    try:
        if not path.is_file():
            info = None
            return info
        info = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(open_reason(error, path)) from error
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError(f"{path} を読めません: {error}") from error
    if not isinstance(info, dict):
        raise ValueError(f"{path} の中身が辞書ではありません。")

    return info


def items_message(problem: dict) -> Optional[str]:
    """
    入れたデータセットが役割に合わない理由を返す関数

    ファイルの組の役割 (予測の mask と point_cloud) には, 役割
    と正解の種類が同じバージョン 2 かバージョン 3 のデータセットだけが使える. 他の役割では
    データセットを見ない (列の予測が dataset.yaml で止まらないように)

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    message: Optional[str]
        合わない理由 (合うか, ファイルの組の役割でないか, データセット
        を入れていなければ None)
    """
    # ファイルの組の役割で, データセットを入れた場合だけ (元のファイル
    # は書き出す前)
    role = active_value(problem, f"{PART}.role")
    kind = active_value(problem, f"{PART}.target.kind")
    location = data_location(problem)
    if role != "predict" or kind not in ITEMS_KINDS:
        message: Optional[str] = None
        return message
    try:
        info = dataset_info(location) if location else None
    except ValueError as error:
        message = str(error)
        return message
    if info is None:
        message = None
        return message

    # バージョン, 役割, 正解の種類の比べ
    version = info.get("format_version")
    target = info.get("target")
    target = target if isinstance(target, dict) else {}
    message = None
    if isinstance(version, int) and version > max(ITEMS_VERSIONS):
        message = (f"入れたデータセットのバージョン {version} はこの ML-Quest では"
                   "読めません (新しい ML-Quest を使ってください)")
    elif not is_items_version(version):
        message = (f"入れたデータセットのバージョンが {version} です。正解の種類が "
                   f"{kind} の役割には、ML-EDA のバージョン 2 かバージョン 3 のデータ"
                   "セット (export_image_masks か export_capture_clouds の"
                   "書き出し) を入れてください")
    elif info.get("role") != role or target.get("kind") != kind:
        message = (f"入れたデータセットは役割 {info.get('role')}、正解の"
                   f"種類 {target.get('kind')} ですが、問題は役割 "
                   f"{role}、正解の種類 {kind} です (データを入れ直すか、"
                   "答えを直してください)")

    return message


def copy_opened(
    location: Path, copy_to: Path
) -> tuple[Path, Optional[list[str]]]:
    """
    データをコピー先に写す関数. HDF5 は, 同じ中身の .npz に広げて写す

    後ろの段階は, どれも .npz を読む所だけで済む. 元の HDF5 は写さないので, 同じ中身を
    2 つ持たない

    Parameters
    ----------
    location: Path
        元の場所 (resolve 済み)
    copy_to: Path
        コピー先のディレクトリ (絶対パス. 無ければ作る)

    Returns
    ----------
    copied: tuple[Path, Optional[list[str]]]
        写した場所と, HDF5 をどう読んだかの文 (HDF5 でなければ None)

    Raises
    ----------
    ValueError
        写せない場合 (copy_data と同じ) と, HDF5 を読めない場合
    """
    eda = import_eda()
    if not eda.is_hdf5(location):
        copied: tuple[Path, Optional[list[str]]] = (
            copy_data(location, copy_to), None
        )
        return copied
    if copy_to.resolve().is_relative_to(location):
        raise ValueError(INSIDE_MESSAGE)
    # リンクの先も写すのは, .npz を写すとき (copy_data) と同じ
    copied = eda.unpack_hdf5(location, copy_to, follow_links=True)

    return copied


def copy_data(
    location: Path, copy_to: Path, name: Optional[str] = None
) -> Path:
    """
    データのファイルかディレクトリを, コピー先のディレクトリに写す関数

    Parameters
    ----------
    location: Path
        元の場所
    copy_to: Path
        コピー先のディレクトリ (絶対パス. 無ければ作る. 同じ名前は置き換える)
    name: Optional[str] = None
        写した後の名前 (省くと, リンクをたどった後の元の名前)

    Returns
    ----------
    copied: Path
        写した場所

    Raises
    ----------
    ValueError
        コピー先が相対パスか, 元のディレクトリの中の場合, 元の場所に名前が
        無い場合, 空きが足りない場合
    """
    # コピー先の確認 (相対パスと元のディレクトリの中はエラー. .. などは正規化)
    if not copy_to.is_absolute():
        raise ValueError(f"{copy_to} は絶対パスにしてください。")
    location = location.resolve()
    copy_to = copy_to.resolve()
    if not location.name:
        raise ValueError(f"{location} はコピーできません。")
    copied = copy_to / (name or location.name)
    if copied == location:
        return copied
    if location.is_dir() and copy_to.is_relative_to(location):
        raise ValueError(INSIDE_MESSAGE)

    # 空きの確認. 他と重ならない一時の名前に写してから置き換え (途中で
    # 失敗しても前のコピーが残る. リンクは指す先をコピーし, 元から独立)
    copy_to.mkdir(parents=True, exist_ok=True)
    needed = size_of(location)
    free = shutil.disk_usage(copy_to).free
    if needed > free:
        raise ValueError(
            f"コピーするのに {needed:,} バイト必要ですが、空きは {free:,} バイト"
            "です。"
        )
    temporary = copy_to / f".{location.name}.{uuid.uuid4().hex}.copying"
    try:
        if location.is_dir():
            shutil.copytree(location, temporary)
            remove_path(copied)
        else:
            shutil.copy2(location, temporary)
        temporary.replace(copied)
    finally:
        remove_path(temporary)

    return copied


def image_files(problem: dict) -> Optional[dict]:
    """
    表の列に場所を書いた画像を足した課題で, 画像のファイルを集める関数

    表のファイルだけをコピーしたデータ (画面から入れたデータなど) では,
    コピーの隣に画像が無いので, 元の表の隣も見る

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. データを入れたもの)

    Returns
    ----------
    images: Optional[dict]
        columns (画像の列), files (列に書いた場所から元のファイル), size
        (合計のバイト), missing (表のファイルのあるフォルダの中に無い
        場所). 画像を足していないか, フォルダのデータ (コピーに画像も
        入る) か, 表が読めない (inspect_data の error に出る) なら None
    """
    # 表のファイルのデータだけ
    columns = image_columns(problem)
    source = data_location(problem)
    if not columns or source is None or not Path(source).is_file():
        return None
    try:
        data, _ = read_data(source, get_value(problem, "data.loader"),
                            dict(reading_options(problem) or {}), None)
    except (ValueError, OSError, ImportError):
        return None

    # 列に書いた場所 (欠けた値と, 表に無い列は, 書き出しで ML-EDA が止める)
    names = dict.fromkeys(
        value for column in columns if column in data.frame.columns
        for value in data.frame[column] if isinstance(value, str) and value
    )

    # 今のデータの隣, 元のデータの隣の順に探す
    origin = get_value(problem, "data.origin")
    places = [source, origin] if isinstance(origin, str) else [source]
    roots = [Path(place).expanduser().parent.resolve() for place in places]
    files, missing = {}, []
    for name in names:
        found = next((root / name for root in roots
                      if is_inside(root, name)), None)
        if found is None:
            missing.append(name)
        else:
            files[name] = found
    size = sum(file.stat().st_size for file in files.values())
    images = {"columns": columns, "files": files, "size": size,
              "missing": missing}

    return images


def is_inside(root: Path, name: str) -> bool:
    """
    フォルダから見た場所が, そのフォルダの中のファイルを指すかを返す関数

    Parameters
    ----------
    root: Path
        フォルダ (リンクをたどった絶対パス)
    name: str
        フォルダから見た場所

    Returns
    ----------
    inside: bool
        リンクをたどった後もフォルダの中にあるファイルか. 絶対パスと, 上の
        フォルダに戻る場所 (..) は, コピーした先で読めないので False
    """
    if Path(name).is_absolute() or ".." in Path(name).parts:
        return False
    try:
        place = (root / name).resolve()
        inside = place.is_relative_to(root) and place.is_file()
    except (OSError, RuntimeError, ValueError):
        inside = False

    return inside


def copy_images(images: dict, copy_to: Path) -> None:
    """
    image_files で集めた画像を, 列に書いた場所のままコピーする関数

    Parameters
    ----------
    images: dict
        image_files の結果
    copy_to: Path
        表のファイルをコピーしたディレクトリ (絶対パス. 同じ場所のファイルは
        置き換える)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        空きが足りない場合
    """
    # 1 件目をコピーする前に, 全ての件が入るかを確かめる
    copy_to.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(copy_to).free
    if images["size"] > free:
        raise ValueError(
            f"画像 {len(images['files']):,} 件をコピーするのに "
            f"{images['size']:,} バイト必要ですが、空きは {free:,} バイトです。"
        )
    for name, file in images["files"].items():
        place = copy_to / name
        if place != file:
            copy_data(file, place.parent, place.name)


def size_of(location: Path) -> int:
    """
    ファイルかディレクトリの大きさ (バイト) を返す関数

    Parameters
    ----------
    location: Path
        場所 (ディレクトリの中のリンクは指す先の大きさ)

    Returns
    ----------
    size: int
        大きさの合計
    """
    # ディレクトリは中のファイルの合計
    if not location.is_dir():
        size = location.stat().st_size
        return size
    size = sum(item.stat().st_size for item in location.rglob("*")
               if item.is_file())

    return size


def same_file(first: Path, second: Path) -> bool:
    """
    2 つのファイルの大きさと更新の時刻 (ナノ秒) が同じかを返す関数

    Parameters
    ----------
    first: Path
        1 つ目
    second: Path
        2 つ目

    Returns
    ----------
    same: bool
        どちらもファイルで, 大きさと更新の時刻が同じか
    """
    # ディレクトリは中を見ないので同じとしない
    if not (first.is_file() and second.is_file()):
        return False
    old, new = first.stat(), second.stat()
    same = (old.st_size, old.st_mtime_ns) == (new.st_size, new.st_mtime_ns)

    return same


def prune_copies(copy_to: Union[str, Path], keep: Optional[str]) -> None:
    """
    コピー先のディレクトリから, 今のデータの場所のコピー以外を消す関数

    Parameters
    ----------
    copy_to: Union[str, Path]
        attach_data に渡したコピー先のディレクトリ
    keep: Optional[str]
        残すデータの場所 (コピー先の外か None なら全て消す)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        残す場所が相対パスの場合
    """
    # attach_data が作ったコピーごとのサブディレクトリ (12 桁の 16 進の名前)
    # のうち, 今の場所を含むもの以外. 他のファイルは消さない
    root = Path(copy_to).expanduser()
    if keep and not Path(keep).expanduser().is_absolute():
        raise ValueError(f"{keep} は絶対パスにしてください。")
    if not root.is_dir():
        return
    kept = Path(keep).expanduser().resolve() if keep else None
    for child in root.iterdir():
        if not COPY_NAME.fullmatch(child.name) or child.is_symlink() or (
            not child.is_dir()
        ):
            continue
        if kept is not None and kept.is_relative_to(child.resolve()):
            continue
        remove_path(child)


def remove_path(path: Path) -> None:
    """
    ファイル, ディレクトリ, シンボリックリンクを消す関数

    Parameters
    ----------
    path: Path
        消す場所 (無ければ何もしない)

    Returns
    ----------
    None
    """
    # リンクは指す先を消さずにリンクだけを消去
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def interval_of(data: Any, time: Optional[str]) -> Optional[float]:
    """
    時刻の列の間隔 (秒) を, 最も多い差から求める関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    time: Optional[str]
        時刻の列

    Returns
    ----------
    seconds: Optional[float]
        間隔 (時刻の列が無いか読めなければ None)
    """
    # 重ならない時刻の差の最頻値
    if not time or time not in data.frame.columns:
        return None
    times = pd.to_datetime(data.frame[time], errors="coerce").dropna()
    steps = pd.Series(np.sort(times.unique())).diff().dropna()
    steps = steps[steps > pd.Timedelta(0)]
    if steps.empty:
        return None
    seconds = float(steps.mode().iloc[0].total_seconds())

    return seconds


def drafted_dirs(problem: dict) -> set[str]:
    """
    前のデータの場所から recipe_from が下書きしうる, 入力と正解のディレク
    トリを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (データを入れる前)

    Returns
    ----------
    places: set[str]
        データの場所 (コピーと元の場所) そのもの, その中の, と隣の, 入力と
        正解の名前のディレクトリ
    """
    # bridge.pair_dirs と同じ組み立て
    places: set[str] = set()
    names = [name for pair in PAIR_NAMES.values() for name in pair]
    for key in ("data.source", "data.origin"):
        value = get_value(problem, key)
        if not isinstance(value, str) or not value:
            continue
        place = Path(value)
        places |= {str(place), *(str(place / name) for name in names),
                   *(str(place.parent / name) for name in names)}

    return places


def reset_export_dirs(problem: dict, updated: dict) -> None:
    """
    データの場所を変えたときに, 前の場所から下書きした書き出しの入力と
    正解のディレクトリを空にする関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    updated: dict
        データを入れた問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    # データの場所 (data.source) が変わらない入れ直しと, ユーザーが選んだ他の
    # ディレクトリは残す. 同じ元の場所でも, 新しいコピーになれば下書きに戻す
    saved = get_value(updated, "data.export")
    if not isinstance(saved, dict) or get_value(
        updated, "data.source"
    ) == get_value(problem, "data.source"):
        return
    drafted = drafted_dirs(problem)
    for key in ("inputs", "targets"):
        if isinstance(saved.get(key), str) and saved[key] in drafted:
            saved[key] = None


def given_options(options: Optional[dict]) -> dict:
    """
    attach_data に渡した読み方の設定の形を確かめる関数

    Parameters
    ----------
    options: Optional[dict]
        ML-EDA の load_data に渡す読み方の設定 (None なら無し)

    Returns
    ----------
    given: dict
        読み方の設定のコピー

    Raises
    ----------
    ValueError
        辞書でない場合, 名前が文字でない場合, 時刻の列を含む場合, 問題の
        設定のファイルに書けない値の場合
    """
    # 時刻の列は答えから毎回付けるので, 読み方の設定では受け取らない
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("読み方の設定は名前から値の辞書で渡してください。")
    if not all(isinstance(key, str) for key in options):
        raise ValueError("読み方の設定の名前は文字で書いてください。")
    volatile = sorted(VOLATILE_OPTIONS & set(options))
    if volatile:
        raise ValueError(
            f"読み方の設定に {'、'.join(volatile)} は渡せません (時刻の列は"
            f"問い {PART}.time_column で答えてください)。"
        )
    try:
        yaml.safe_dump(options)
    except yaml.YAMLError as error:
        raise ValueError(
            f"読み方の設定に問題のファイルに書けない値があります: "
            f"{error}"
        ) from error
    given = copy.deepcopy(options)

    return given


def check_options(eda: Any, data: Any, given: dict) -> None:
    """
    渡した読み方の設定が, 読めた読み込みの設定にあるかを確かめる関数

    ML-EDA の load_data は知らない設定を黙って無視するので, ML-EDA の
    読み込みの一覧 (describe_loaders) の設定の名前と照らす

    Parameters
    ----------
    eda: Any
        ML-EDA
    data: Any
        ML-EDA の Data
    given: dict
        渡した読み方の設定

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        読めた読み込みに無い設定の名前がある場合
    """
    # 名前は ML-EDA の一覧から毎回読む (写して持たない)
    loader = (data.source or {}).get("loader")
    known = {entry["name"]: set(entry["options"])
             for entry in eda.describe_loaders()}.get(loader)
    unknown = sorted(set(given) - known) if known is not None else []
    if unknown:
        usable = "、".join(sorted(known - VOLATILE_OPTIONS)) or "無し"
        raise ValueError(
            f"読み込み {loader} に無い読み方の設定です: {'、'.join(unknown)} "
            f"(使える設定: {usable})。"
        )


def attach_data(
    problem: dict, path: Union[str, Path],
    copy_to: Optional[Union[str, Path]] = None,
    options: Optional[dict] = None
) -> dict:
    """
    手元のデータを読み, 場所と読み方と列の名前を入れる関数

    元の問題の設定は変えない. コピー先を渡すとデータをコピーし, 写した場所を
    データの場所にする

    Parameters
    ----------
    problem: dict
        問題の設定
    path: Union[str, Path]
        データの場所 (絶対パス)
    copy_to: Optional[Union[str, Path]] = None
        コピー先のディレクトリ (絶対パス. None なら写さない). コピーごとに
        名前が COPY_NAME の形のサブディレクトリを作り, その中に写す
    options: Optional[dict] = None
        ML-EDA の load_data に渡す読み方の設定 (区切り文字 sep, 文字
        コード encoding, Excel のシート sheet など. None なら ML-EDA の
        推定のまま)

    Returns
    ----------
    updated: dict
        data (source, origin, loader, options, size, modified,
        interval_seconds, text_columns, talk_columns, continued_columns,
        missing_depth, shapes, levels, split, unused_split, scenes, opened) と
        information.columns を入れた問題の設定. ロボットの実演の記録なら,
        data.demonstrations と, 記録から決まる答え (正解にする行動, 学習に
        使う列, 実演ごとの分割) も. 場面のフォルダを並べたデータなら, 場面ごと
        にまとめて分ける答えも

    Raises
    ----------
    ValueError
        相対パスの場合, ML-EDA が無い場合, 読めない場合, 読み方の設定の
        エラー (読めた読み込みに無い名前など) の場合
    """
    # 絶対パスだけ. コピーの前に読める読み込みがあるかを判定し, コピーしてから
    # 1 回だけ読み, 読めなければ新しいコピーを消す.
    # バージョン 1 は先にバージョン 2 へ移行
    # まとめる歩数を渡したら, 歩数の問いの答えにする
    problem = upgrade_problem(problem)
    require_single(problem, "データの読み込み")
    given = given_options(options)
    if STEPS_OPTION in given:
        problem = answer(problem, AHEAD, given[STEPS_OPTION])
    location = Path(path).expanduser()
    target = Path(copy_to).expanduser() if copy_to is not None else None
    if not location.is_absolute() or (target and not target.is_absolute()):
        raise ValueError(f"{path} とコピー先は絶対パスで書いてください。")
    location = location.resolve()
    copied, fresh = copy_place(problem, location, target)
    # コピー先が元のフォルダの中のときは, コピーのときのエラーを先に出す
    if fresh is not None and not fresh.is_relative_to(location):
        refuse_unreadable(location, given)
    # 今のコピーをもう一度入れたときは, 前に残した読み方の文
    opened = get_value(problem, "data.opened") if (
        str(copied) == get_value(problem, "data.source")
    ) else None
    try:
        if fresh is not None:
            copied, opened = copy_opened(location, fresh)
        elif import_eda().is_hdf5(location):
            raise ValueError(HDF5_MESSAGE)
        if is_items(copied or location):
            if given:
                raise ValueError(
                    "ファイルの組のデータセットには読み方の設定を渡せません。"
                )
            updated = attach_items(problem, location, copied)
            return updated
        values, columns = read_values(problem, copied or location, given,
                                      location)
    except Exception as error:
        if fresh is not None:
            remove_path(fresh)
        if isinstance(error, ValueError):
            raise
        root = fresh.parent if fresh is not None else None
        reason = open_reason(error, location, root)
        raise ValueError(f"データを読めません: {reason}") from error

    # 場所と読んだ結果 (コピーしたなら元の場所も)
    values |= {"origin": origin_of(problem, location, copied),
               "opened": opened}
    updated = put_reading(problem, str(copied or location), values, columns)
    if GOAL_OPTION in given:
        set_value(updated, GOAL, read_goal(updated))

    return updated


def read_apart(
    problem: dict, location: Path, loader: Optional[str], options: dict,
    sets: Optional[dict]
) -> Optional[tuple[Any, dict, dict]]:
    """
    1 つのファイルを 1 件としては読めなかった配列のフォルダを, 組として読み直す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    location: Path
        データの場所 (絶対パス)
    loader: Optional[str]
        読み込みの種類 (None なら ML-EDA が判定)
    options: dict
        読めなかったときの読み方の設定
    sets: Optional[dict]
        読めなかったときの with_sets の記録

    Returns
    ----------
    result: Optional[tuple[Any, dict, dict]]
        ML-EDA の Data, 読み方の設定, apart_sets の記録. 組にしても読めないか, 正解
        にする値も配列も決まらないなら None (元のエラーを伝える)
    """
    record = apart_sets(problem, sets)
    if record is None:
        return None
    options = set_options(options, record)
    try:
        data, _ = read_data(location, loader, options, None)
    except ValueError:
        return None

    # 形の違う 2 つのクラスのフォルダも組に見える. 値が無ければ, クラスの問題を組に
    # しない
    classed = get_value(problem, f"{PART}.shapes") == ["class"]
    kinds = data.source.get("array_kinds") or {}
    if not single_values(data) and (classed or kinds.get("target") is None):
        return None
    result = data, options, record

    return result


def read_single(
    location: Path, loader: Optional[str], options: dict, sets: Optional[dict]
) -> Optional[tuple[Any, dict, dict]]:
    """
    組にも見えるので止まった配列のフォルダを, 1 つのファイルを 1 件として読み直す関数

    件ごとに長さの違う配列では, 組に見えると, ML-EDA は長さをそろえずに読み方を選ぶ
    ように伝える. 1 つのファイルが 1 件と答えてあるか, クラスを当てる課題なら, もう
    決まっている

    Parameters
    ----------
    location: Path
        データの場所 (絶対パス)
    loader: Optional[str]
        読み込みの種類 (None なら ML-EDA が判定)
    options: dict
        読めなかったときの読み方の設定
    sets: Optional[dict]
        読めなかったときの with_sets の記録

    Returns
    ----------
    result: Optional[tuple[Any, dict, dict]]
        ML-EDA の Data, 読み方の設定, 渡した記録. 組として読んでいたか, それでも読め
        ないなら None (元のエラーを伝える)
    """
    if sets is None or sets["way"] != SINGLE_WAY or FOLDERS_OPTION in options:
        return None
    options = {**options, FOLDERS_OPTION: CLASS_WAY}
    try:
        data, _ = read_data(location, loader, options, None)
    except ValueError:
        return None
    result = data, options, sets

    return result


def single_values(data: Any) -> list[str]:
    """
    1 件に集めた種類のうち, 1 件に 1 つの値なので表の列にしたものの名前を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    names: list[str]
        種類の名前 (列の名前と同じ. 組にした配列のデータでなければ空)
    """
    kinds = (data.source or {}).get("array_kinds") or {}
    names = [str(item["column"]) for item in kinds.get("values") or []]

    return names


def goal_integers(
    problem: dict, record: dict, numbers: dict[str, str], data: Any,
    seen: bool
) -> dict:
    """
    求めたい 1 件に 1 つの値が整数だけのときに, 組の読み方の記録に足すものを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: dict
        told_sets の記録
    numbers: dict[str, str]
        single_numbers の結果
    data: Any
        ML-EDA の Data
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)

    Returns
    ----------
    held: dict
        integers (value_integers の結果). 1 件に 1 つの値を求めないか, 0 以上の整数
        でないか, この決まりの前に同じ値を選んで読んだデータなら, 前の式の例を変えな
        いように空
    """
    old, goal = sets_record(problem), goal_name(record)
    if goal not in numbers or seen and old is not None and (
        "numbers" not in old and goal_name(old) == goal
    ):
        return {}
    found = value_integers(goal, data.frame[numbers[goal]])
    held = {} if found is None else {"integers": found}

    return held


def named_value(data: Any, record: Optional[dict]) -> dict:
    """
    名前で正解と分かるものがあるときに, データの読み方の記録に足すものを返す関数

    X と y のように, ML-EDA が名前で正解を決めたデータでは, 求めたい配列を聞かない. 聞
    くデータでは, 選んだ配列を先に使う

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    record: Optional[dict]
        told_sets の記録 (配列の種類の数を聞かないデータなら None)

    Returns
    ----------
    held: dict
        answer (値の, フォルダかファイルに書いてあった名前 name と, 値が 0 以上の整数だ
        けなら value_integers の結果の integers. 場なら, 名前と whole (True)). 数の値
        でも場でもないか, 求めたい配列を選んでいれば空
    """
    choice = (data.source or {}).get("array_choice") or {}
    if goal_name(record) is not None:
        return {}
    numbers = single_numbers(data)
    if choice.get("single") is None:
        field = None if record else named_field(data.source, numbers)
        held = {} if field is None else {
            "answer": {"name": field, "whole": True}
        }
        return held
    name = next((name for name, column in numbers.items()
                 if column == choice["single"]), None)
    if name is None:
        return {}
    integers = value_integers(name, data.frame[numbers[name]])
    held = {"answer": {
        "name": name, **({"integers": integers} if integers else {})
    }}

    return held


def record_counters(
    problem: dict, record: Optional[dict], data: Any, seen: bool,
    shapes: Optional[dict[str, dict]]
) -> dict:
    """
    記録や行の番号の列があるときに, データの読み方の記録に足すものを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    record: Optional[dict]
        told_sets の記録 (配列の種類の数を聞かないデータなら None)
    data: Any
        ML-EDA の Data
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)
    shapes: Optional[dict[str, dict]]
        今のデータの content_shapes の結果

    Returns
    ----------
    held: dict
        counters (counter_columns の結果. 番号の列が無ければ空). 前に同じ配列を選ん
        で読んだときに式の例に入れていた番号は, 例を変えないように除く
    """
    columns = [] if data.kind != "array" else (
        counter_columns(data, shapes or {})
    )
    old = get_value(problem, "data.reading") or {}
    if seen and goal_name(old.get("sets")) == goal_name(record):
        before = get_value(problem, "data.shapes") or {}
        given = {trait.get("column") for trait in before.values()}
        columns = [column for column in columns if column not in given
                   or column in (old.get("counters") or [])]
    held = {"counters": columns} if columns else {}

    return held


def record_runs(problem: dict, data: Any, seen: bool) -> dict:
    """
    何回目の記録かの列があるときに, データの読み方の記録に足すものを返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    data: Any
        ML-EDA の Data
    seen: bool
        前に入れたデータを, もう一度読むところか (is_seen)

    Returns
    ----------
    held: dict
        runs (run_record の結果). 数値の配列でないか, 列が無いか, この決まりの前に同
        じ列のあるデータを読んでいれば, 前の分け方を変えないように空
    """
    found = run_record(data) if data.kind == "array" else None
    old = get_value(problem, "data.reading") or {}
    shapes = get_value(problem, "data.shapes") or {}
    kept = found is not None and seen and "runs" not in old and (
        found["column"] in [trait.get("column") for trait in shapes.values()]
    )
    held = {} if found is None or kept else {"runs": found}

    return held


def read_values(
    problem: dict, location: Path, options: dict,
    origin: Optional[Path] = None
) -> tuple[dict, list[str]]:
    """
    データを読み, 問題の設定に残す項目と列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    location: Path
        データの場所 (絶対パス)
    options: dict
        ML-EDA の load_data に渡す読み方の設定
    origin: Optional[Path] = None
        元のデータの場所 (読み直しなら None)

    Returns
    ----------
    result: tuple[dict, list[str]]
        READING_KEYS の項目 (origin を除く) と, データの列の名前

    Raises
    ----------
    ValueError
        ML-EDA が無い場合, 読み方の設定のエラーの場合 (読めない場合は,
        ML-EDA のエラーのまま. 歩数のエラーは, 画面に無い設定の名前を問いの
        題に替える)
    """
    # 読むのは 1 回だけ. 時刻の間隔は, 答えた列か, 無ければ ML-EDA の推定した列で
    # 求める
    eda = import_eda()
    options = with_steps(problem, location, options)
    guess = packed_guess(problem, location, options, origin)
    loader = table_loader(problem, guess) or answered_loader(
        problem, location, options
    )
    options, folders = with_pairs(problem, location, options, loader, eda)
    if folders and folders.get("led") and folders["paired"]:
        loader = PICTURE_LOADER
    options, sets = with_table(
        problem, location, options, guess, origin
    ) if guess else with_sets(
        problem, location, options, loader, eda, origin
    )
    options, stacked = with_times(problem, location, options, loader, eda)
    try:
        data, _ = read_data(location, loader, options, None)
    except ValueError as error:
        place = f"読み込みの設定の「{eda.OPTION_NAMES.get(STEPS_OPTION)}」"
        if place in str(error):
            raise ValueError(str(error).replace(
                place, f"問い「{AHEAD_TITLE}」の歩数"
            )) from error
        again = read_apart(problem, location, loader, options, sets) or (
            read_single(location, loader, options, sets)
        )
        if again is None:
            raise
        data, options, sets = again
    if sets is not None:
        # ほかの役割で表として読んだだけの .npz は, 式の向きがまだ決まっていない
        numbers = single_numbers(data)
        seen = is_seen(problem, location, origin) and not (
            guess and sets_record(problem) is None
        )
        sets = told_sets(
            problem, sets, single_values(data), [*numbers], seen
        )
        turned = set_options({
            key: value for key, value in options.items()
            if key not in (INPUT_OPTION, TARGET_OPTION)
        }, sets)
        if turned != options:
            # 求めたい配列に選んだか, 仮に選んだものが, 1 件に 1 つの値か, 目的変数
            # の列にする値だと, 読んで分かったとき
            options = turned
            data, _ = read_data(location, loader, options, None)
        sets |= goal_integers(problem, sets, numbers, data, seen)
    check_options(eda, data, options)
    reading = reading_of(problem, data.roles.get("time"))
    if loader == PHOTO_LOADER or data.source["loader"] == CAPTURE_LOADER:
        reading["photos"] = is_composed(problem)
    if folders is not None:
        reading["folders"] = folders
    if sets is not None:
        reading["sets"] = sets
    if guess is not None:
        reading[PACKS] = is_composed(problem)
    if stacked is not None:
        reading["stacked"] = stacked
    known = is_seen(problem, location, origin)
    reading |= record_runs(problem, data, known)
    talks = talk_columns_of(eda, data)
    record = demonstration_record(eda, data)
    shapes = content_shapes(data, eda.recipe.GIVEN_SPLITS, record)
    reading |= record_counters(problem, sets, data, known, shapes)
    reading |= named_value(data, sets)

    # 長い録音は, 値の列が無いと分かってから, 区間に分けて読み直す (どちらも音声の頭
    # だけを読むので速い). 区間の表や数値の配列を添えたデータは, 分けて読めない
    sounds = sounds_record(
        problem, data, with_kinds(problem, data, shapes), options
    )
    if sounds is not None and sounds["split"]:
        try:
            data, _ = read_data(location, loader, {
                **options, SECONDS_OPTION: sounds["seconds"]
            }, None)
            shapes = content_shapes(data, eda.recipe.GIVEN_SPLITS, record)
        except ValueError:
            sounds = None
    if sounds is not None:
        reading["sounds"] = sounds
    # 画像などのクラスの名前は, 番号を付けて読んだときだけ残す (分類などの課題の
    # 記録には, 使わないことも書かない)
    if lettered(data, shapes) or (
        is_composed(problem) and data.kind in CLASSED_KINDS
    ):
        reading["kinds"] = is_composed(problem)
    values = {
        **source_of(data),
        "text_columns": text_columns_of(eda, data) or None,
        "talk_columns": talks or None,
        "continued_columns": continued_columns_of(eda, data, talks) or None,
        "missing_depth": missing_depth_of(data),
        "shapes": with_forms(data, with_kinds(problem, data, shapes)),
        "levels": levels_of(problem, data, shapes),
        "interval_seconds": interval_of(data, reading.get("time_column")),
        "reading": reading,
        **given_split(data, eda.recipe.GIVEN_SPLITS),
        "scenes": scenes_of(data),
        "demonstrations": record,
        "rows": len(data.frame),
    }
    columns = [str(name) for name in data.frame.columns]
    result = (values, columns)

    return result


def lettered(data: Any, shapes: Optional[dict]) -> list[str]:
    """
    種類ごとの番号を付ける候補になる, 文字の列の名前を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    shapes: Optional[dict]
        content_shapes の結果

    Returns
    ----------
    names: list[str]
        表の文字の列か, 画像や音声と一緒に置いた表の文字の列
    """
    names = [
        name for name in letter_columns(data.frame) if isinstance(name, str)
    ] if data.kind in ROW_KINDS else [
        trait["column"] for trait in (shapes or {}).values()
        if trait.get("text")
    ]

    return names


def with_kinds(
    problem: dict, data: Any, shapes: Optional[dict]
) -> Optional[dict]:
    """
    1 件の形の記録に, 式で番号として使う文字の列の種類を足す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data
    shapes: Optional[dict]
        content_shapes の結果

    Returns
    ----------
    traits: Optional[dict]
        足した記録. 種類の並びは長いので, 使う課題 (式で組み立てる問題) だけに足
        す (表で, 番号を付ける列が無ければ None)
    """
    if not is_composed(problem):
        return shapes
    # 種類が多すぎて番号の付かないクラスの名前も, 1 本の動画を 1 つのフォルダに入
    # れたデータを分けるのには使える
    classes = class_traits(data, shapes) if shapes else {}
    kinds = kind_traits(data.frame, lettered(data, {**(shapes or {}),
                                                    **classes}))
    listed = data.kind in ROW_KINDS
    kinds = with_files(kinds, data.frame, file_endings(),
                       None if listed else data.kind)
    if listed:
        traits = table_traits(data.frame.columns, kinds) or None
    elif shapes:
        traits = beside_kinds({**shapes, **classes}, kinds)
        mark_clocks(traits, data.frame, import_eda().find_time_format)
    else:
        traits = shapes

    return traits


def levels_of(
    problem: dict, data: Any, shapes: Optional[dict]
) -> Optional[dict[str, int]]:
    """
    式で使う数の列のうち, 0 から離れた値の列の, 大体の平均を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data
    shapes: Optional[dict]
        content_shapes の結果

    Returns
    ----------
    levels: Optional[dict[str, int]]
        column_levels の結果 (式で組み立てる問題でなければ None)
    """
    if not is_composed(problem):
        return None
    columns = [
        column for column in data.frame
        if pd.api.types.is_numeric_dtype(data.frame[column])
        and not pd.api.types.is_complex_dtype(data.frame[column])
    ] if data.kind in ROW_KINDS else [
        trait["column"] for trait in (shapes or {}).values()
        if trait.get("beside") and {"shape", "column"} <= {*trait}
    ]

    return column_levels(data.frame, columns)


def scenes_of(data: Any) -> Optional[dict]:
    """
    場面のフォルダや計算ごとのフォルダを並べたデータの, まとまりの列と数を返す関
    数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    scenes: Optional[dict]
        column (場面か計算の名前を入れた列) と count (カメラの位置の付いた場面か,
        計算の数). 2 つ以上並んでいないか, 配列のフォルダの中で続く件が似ていな
        ければ (種類ごとのフォルダとみる) None. 1 つの .npy の時刻ごとに分けたデ
        ータでは, 計算が 1 つなら, column の代わりに time (時刻の番号の列). 区間
        に分けた録音では recording_scenes の結果
    """
    source = data.source or {}
    found = (source.get("cameras") or {}).get("scenes") or {}
    choice = source.get("array_choice") or {}
    frames = choice.get("frames")
    folders = data.frame[CLASS_COLUMN] if data.kind == "array" and (
        choice.get("labeled")
    ) else None
    scenes = recording_scenes(data)
    if found.get("column") in data.frame and found.get("count", 0) > 1:
        scenes = {"column": found["column"], "count": found["count"]}
    elif frames is not None:
        run, time = FRAME_WORDS
        scenes = {**({"column": run} if frames["files"] > 1 else
                     {"time": time}), "count": frames["files"]}
    elif folders is not None and folders.nunique() > 1 and (
        rows_alike(data, CLASS_COLUMN)
    ):
        scenes = {"column": CLASS_COLUMN, "count": int(folders.nunique())}

    return scenes


def with_steps(problem: dict, location: Path, options: dict) -> dict:
    """
    ロボットの実演の記録なら, 答えたまとめる歩数を足した読み方の設定を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        読み方の設定

    Returns
    ----------
    options: dict
        読み方の設定 (歩数に答えていないか, 実演の記録でなければ, 渡された
        まま)
    """
    # 1 歩なら, 答えていないときと同じ読み方. 1 以上の整数でない答えは,
    # 確認がエラーにする
    steps = chosen_steps(problem)
    if steps in (None, 1) or STEPS_OPTION in options:
        return options
    found = import_eda().detect(location, **options)
    if [item["loader"] for item in found[:1]] == [DEMONSTRATION_LOADER]:
        options = {**options, STEPS_OPTION: steps}

    return options


def reading_of(problem: dict, guessed: Optional[str]) -> dict:
    """
    後で答え直されたかを調べられるように, 読み方に効いた答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    guessed: Optional[str]
        ML-EDA が推定した時刻の列

    Returns
    ----------
    reading: dict
        time_column (時刻の間隔を求めた列), guessed_time (推定した時刻の列),
        arrays (数値の配列として読む課題か). 時刻の列が無ければ arrays だけ.
        撮影のフォルダでは, read_values が photos (写真 1 枚を 1 件として読む
        課題か) を足す. 組に見えるフォルダでは, 画像か音声なら folders
        (with_pairs の記録), 配列なら sets (with_sets の記録) を足す
    """
    # 答えが無ければ推定した列
    time = active_value(problem, f"{PART}.time_column") or guessed
    reading = {"time_column": time, "guessed_time": guessed,
               "arrays": needs_arrays(problem)}
    reading = {key: value for key, value in reading.items()
               if value is not None}

    return reading


def origin_of(
    problem: dict, location: Path, copied: Optional[Path]
) -> Optional[str]:
    """
    コピーしたデータの, 元の場所を返す関数

    Parameters
    ----------
    problem: dict
        データを入れる前の問題の設定
    location: Path
        元の場所 (resolve 済み)
    copied: Optional[Path]
        コピーした場所 (コピーしないなら None)

    Returns
    ----------
    origin: Optional[str]
        元の場所 (コピーしていないか, 分からなければ None)
    """
    # 今のコピーをもう一度入れたときは, 前に残した元の場所
    origin = None
    if copied == location:
        same = str(location) == get_value(problem, "data.source")
        origin = get_value(problem, "data.origin") if same else None
    elif copied is not None:
        origin = str(location)

    return origin


def put_reading(
    problem: dict, source: str, values: dict, columns: Optional[list[str]]
) -> dict:
    """
    データを読んだ結果を, 問題の設定に重ねる関数

    元の問題の設定は変えない. 読んだ結果で決まる項目だけを替え, ほかの答えは
    残す

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    source: str
        データの場所
    values: dict
        READING_KEYS の項目 (無い項目は消す)
    columns: Optional[list[str]]
        使えるデータの列 (None なら今の答えのまま)

    Returns
    ----------
    updated: dict
        重ねた問題の設定
    """
    # 場所と読んだ結果. 実演の記録でないデータに替わったら, 前の記録が自動で
    # 入れた答えは消す
    updated = answer(problem, "data.source", source)
    reset_export_dirs(problem, updated)
    if not values.get("demonstrations"):
        forget_demonstrations(updated)
    for key in READING_KEYS:
        set_value(updated, f"data.{key}", copy.deepcopy(values.get(key)))
    if columns is not None:
        updated = answer(updated, "information.columns", columns)

    # 前のデータの形への答えは, 別の形のデータに使わない
    forget_sets(updated, problem)
    forget_times(updated, problem)
    forget_columns(updated)

    # 実演の記録から決まる答え
    if values.get("demonstrations"):
        fill_demonstrations(updated, problem)

    # 場面や計算のフォルダを並べたデータでは, 場面や計算ごとにまとめて分ける
    fill_scenes(updated, problem)

    # グラフのデータに替わったか, ほかのデータに替わったら, 選べる役割が変わる
    if (holds_graphs(updated) != holds_graphs(problem) or get_value(
        updated, GATHERED
    ) != get_value(problem, GATHERED)) and not is_chained(updated):
        settle_form(updated, chosen=False)
    fill_sought(updated, problem)
    fill_integers(updated, problem)
    fill_goals(updated, problem)

    # 前のデータに合わせて入れた式の例を, 今のデータの列に合わせる. 例を入れる
    # かは役割で決まるので, 役割を決め直した後に行う
    place_draft(updated, problem)

    return updated


def needs_arrays(problem: dict) -> bool:
    """
    入力か正解が数値の配列の課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    arrays: bool
        正解の種類か材料の答えが, 数値の配列なら True
    """
    # 1 件が 1 次元の配列も表でなく配列として読むので, 答えだけで決める
    materials = active_value(problem, f"{PART}.materials")
    arrays = isinstance(materials, list) and any(
        name in materials for name in (*CONTENT_MATERIALS["array"], "wave")
    )
    arrays = arrays or active_value(
        problem, f"{PART}.target.kind"
    ) == "array"

    return arrays


def answered_loader(
    problem: dict, location: Path, options: dict
) -> Optional[str]:
    """
    答えに合わせて, ML-EDA の推定とは違う読み方をするときの読み込みを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        ML-EDA の読み込みの設定 (推定に使うものだけ ML-EDA が使う)

    Returns
    ----------
    loader: Optional[str]
        読み込みの名前 (None なら ML-EDA の推定のまま)
    """
    loader = array_loader(problem, location, options)
    if loader is None:
        loader = photo_loader(problem, location, options)

    return loader


def packed_guess(
    problem: dict, location: Path, options: dict,
    origin: Optional[Path] = None
) -> Optional[dict]:
    """
    表としても, 1 件にそろう配列としても読める .npz の, 両方の読み方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        ML-EDA の読み込みの設定
    origin: Optional[Path] = None
        元のデータの場所 (読み直しなら None)

    Returns
    ----------
    guess: Optional[dict]
        array_tables の table_guess の結果
    """
    guess = table_guess(
        problem, location, options, import_eda(), origin, needs_arrays(problem)
    )

    return guess


def photo_loader(
    problem: dict, location: Path, options: dict
) -> Optional[str]:
    """
    式で組み立てる課題で, 撮影の写真を 1 枚ずつ読む読み込みを返す関数

    写真とカメラの位置のフォルダは, ML-EDA の推定では 1 行が 1 回の撮影の表に
    なり, 式で写真もカメラの位置も使えない

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        ML-EDA の読み込みの設定 (推定に使うものだけ ML-EDA が使う)

    Returns
    ----------
    loader: Optional[str]
        読み込みの名前 (式で組み立てないか, 推定が撮影でないか, 写真が無ければ
        None)
    """
    if not is_composed(problem):
        return None
    found = [item["loader"]
             for item in import_eda().detect(location, **options)]
    capture = found[:1] == [CAPTURE_LOADER] and PHOTO_LOADER in found
    loader = PHOTO_LOADER if capture else None

    return loader


def photos_changed(problem: dict) -> bool:
    """
    撮影の写真を 1 枚ずつ読むかどうかが, データを読んだときの役割から変わったかを
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    changed: bool
        読み直しが要るか (写真を集めただけのフォルダは, 役割が変わっても読み方
        が変わらず, 記録 photos が無い. 機械学習を使わないと答えていれば, 役割の
        問いが無いので False)
    """
    reading = get_value(problem, "data.reading")
    reading = reading if isinstance(reading, dict) else {}
    read = get_value(problem, "data.loader") == CAPTURE_LOADER or (
        "photos" in reading
    )
    changed = read and applies(problem, BY_ID[f"{PART}.role"]) and (
        is_composed(problem) != reading.get("photos", False)
    )

    return changed


def kinds_changed(problem: dict) -> bool:
    """
    文字の列に種類ごとの番号を付けるかどうかが, データを読んだときの役割から変わ
    ったかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    changed: bool
        番号を付けるために読み直しが要るか (文字の列が無ければ, 記録 kinds が無
        い. ほかの役割に替わったときは, 残っていても使わないので False)
    """
    reading = get_value(problem, "data.reading")
    changed = isinstance(reading, dict) and (
        reading.get("kinds") is False and is_composed(problem)
    )

    return changed


def classes_unread(problem: dict) -> bool:
    """
    クラスの名前を式で使えるようにする前に読んだデータかを返す関数

    分類などの課題の記録には, クラスの名前を使うかどうかを残さない. 式で組み立て
    る役割に替えたときと, 前のバージョンで保存した問題の設定が当たる

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    unread: bool
        読み直すと, クラスの名前を式で使えるようになるか
    """
    reading = get_value(problem, "data.reading")
    columns = get_value(problem, "information.columns")
    loader = CONTENT_LOADERS.get(get_value(problem, "data.loader"))
    unread = isinstance(reading, dict) and "kinds" not in reading and (
        is_composed(problem) and loader in CLASSED_KINDS
    ) and isinstance(columns, list) and CLASS_COLUMN in columns

    return unread


def array_loader(
    problem: dict, location: Path, options: dict
) -> Optional[str]:
    """
    入力か正解が数値の配列の課題で, 数値の配列として読める読み込みを返す関数

    1 件が 1 次元の配列だと, 件を並べた配列は表と同じ 2 次元になり, ML-EDA
    の推定は表の読み込みを先にする. 正解の種類か材料の答えで見分ける

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        データの場所 (絶対パス)
    options: dict
        ML-EDA の読み込みの設定 (推定に使うものだけ ML-EDA が使う)

    Returns
    ----------
    loader: Optional[str]
        読み込みの名前 (入力も正解も数値の配列でないか, 配列として読める候補
        が無ければ None. None なら ML-EDA の推定のまま)
    """
    if not needs_arrays(problem):
        return None

    # 候補は確率の大きい順
    found = import_eda().detect(location, **options)
    loader = next((item["loader"] for item in found
                   if CONTENT_LOADERS.get(item["loader"]) == "array"), None)

    return loader


def refuse_unreadable(location: Path, options: dict) -> None:
    """
    コピーの前に, 読める読み込みが無い場所を止める関数

    大きな圧縮ファイルなどを, コピーし終えるまで待ってから読めないと分かる
    ことを避けるため. ファイルの組のデータセットは別に確認するので見ない

    Parameters
    ----------
    location: Path
        元の場所 (resolve 済み)
    options: dict
        ML-EDA の読み込みの設定 (推定に使うものだけ ML-EDA が使う)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        読める読み込みが無い場合 (理由と直し方は ML-EDA の文)
    """
    # 候補が無ければ, ML-EDA の読み込みに理由と直し方の文のエラーを出させる
    # (load_data は候補が無ければ必ず ValueError にする)
    if is_items(location):
        return
    # 無い場所や調べられない場所は, コピーのときのエラーに任せる
    eda = import_eda()
    try:
        if eda.detect(location, **options):
            return
    except OSError:
        return
    eda.load_data(location, **options)


def is_items_version(version: Any) -> bool:
    """
    dataset.yaml のバージョンがファイルの組のバージョン (2 か 3) かを返す関数

    Parameters
    ----------
    version: Any
        dataset.yaml の format_version

    Returns
    ----------
    items: bool
        読めるバージョンの組にある整数か (真偽値は除く)
    """
    # True == 1 などの取り違えを除く
    items = (isinstance(version, int) and not isinstance(version, bool)
             and version in ITEMS_VERSIONS)

    return items


def is_items(location: Path) -> bool:
    """
    データの場所が ML-EDA のファイルの組のデータセット (バージョン 2 かバージョン 3) かを
    返す関数

    Parameters
    ----------
    location: Path
        データの場所

    Returns
    ----------
    items: bool
        dataset.yaml のバージョンが 2 か 3 のディレクトリか (読めない説明は False.
        読むときに ML-EDA がエラーを出す)
    """
    # バージョン 1 は ML-EDA の読み込みへ
    try:
        info = dataset_info(location)
    except ValueError:
        info = None
    items = info is not None and is_items_version(info.get("format_version"))

    return items


def attach_items(
    problem: dict, location: Path, copied: Optional[Path]
) -> dict:
    """
    ファイルの組のデータセットを確かめ, 場所と読み方を入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    location: Path
        元の場所 (resolve 済み)
    copied: Optional[Path]
        コピーした場所 (コピーしないなら None)

    Returns
    ----------
    updated: dict
        data (source, origin, loader, options, size, modified,
        interval_seconds, text_columns, talk_columns, continued_columns,
        missing_depth, shapes, levels, split, unused_split) を入れた問題の設定
        (列の名前は入れない)
    """
    # 読めるかの確認 (読めなければ ML-EDA のエラー)
    place = copied or location
    import_eda().load_items(place)

    # 場所と読み方 (コピーしたなら元の場所も). 列と時刻は持たない
    values = {
        "origin": origin_of(problem, location, copied),
        "loader": ITEMS_LOADER, "size": size_of(place),
        "modified": (place / "dataset.yaml").stat().st_mtime,
    }
    updated = put_reading(problem, str(place), values, None)

    return updated


def items_overview(problem: dict, location: str) -> dict:
    """
    入れたファイルの組のデータセットの概要と確認を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    location: str
        データセットの場所

    Returns
    ----------
    result: dict
        overview (表でないので None), suggestions (空), findings (バージョン,
        件数, 正解の種類と出どころの info, バージョン 3 の中身の手順の info, 役割
        に合わなければ error)
    """
    # 説明から件数, 分割, 正解の種類と出どころ (無いか読めなければ error)
    place = Path(location)
    message = None
    try:
        info = dataset_info(place)
    except ValueError as error:
        info, message = None, str(error)
    if info is None:
        absent = place / "dataset.yaml" if place.is_dir() else place
        result = {"overview": None, "suggestions": [], "findings": [
            finding("error", "data.source", message or missing_reason(absent))
        ]}
        return result
    target = info.get("target")
    target = target if isinstance(target, dict) else {}
    origin = target.get("origin")
    origin = origin if isinstance(origin, dict) else {}
    splits = info.get("splits")
    splits = splits if isinstance(splits, dict) else {}
    counts = "、".join(f"{name} {value.get('items')}"
                       for name, value in splits.items()
                       if isinstance(value, dict))
    findings = [finding(
        "info", "data.source",
        f"ML-EDA のバージョン {info.get('format_version')} のデータセット "
        f"{info.get('name')}: 正解の種類 "
        f"{target.get('kind')}、分割 ({counts or 'なし'})、正解の出どころ "
        f"{origin.get('type', 'unknown')}"
        + (f" ({origin['name']})" if origin.get("name") else "")
    )]
    steps = entry_steps(info)
    if steps:
        findings.append(finding(
            "info", "data.source",
            "書き出しで 1 件ごとにかけた前処理: " + "。".join(
                f"{name}: {describe_steps(value)}"
                for name, value in steps.items()
            ) + " (推論でも新しい 1 件に同じ手順をかける)"
        ))

    # 役割に合うか (列の予測には使えないことも) と, 検証用の分割
    message = items_message(problem)
    if is_column_part(problem):
        message = ("ファイルの組のデータセットは列の予測には使えません (役割"
                   "と正解の種類を答え直すか、表のデータを入れてくださ"
                   "い)")
    if message is not None:
        findings.append(finding("error", "data.source", message))
    if "valid" not in splits:
        findings.append(finding(
            "warning", "data.source",
            "検証用の分割がありません。最も良いモデルを選ぶために、検証用の"
            "割合を 0 より大きくして書き出し直してください"
        ))
    result = {"overview": None, "suggestions": [], "findings": findings}

    return result


def entry_steps(info: dict) -> dict:
    """
    データセットの説明から, 項目ごとの中身の手順を集める関数

    Parameters
    ----------
    info: dict
        dataset.yaml の中身

    Returns
    ----------
    steps: dict
        項目の名前から手順の並び (バージョン 3 で手順を持つ項目だけ. 辞書でない
        手順は除く)
    """
    # バージョン 3 の entries.<名前>.steps (バージョン 2 は持たない)
    entries = info.get("entries")
    entries = entries if isinstance(entries, dict) else {}
    steps = {}
    for name, entry in entries.items():
        value = entry.get("steps") if isinstance(entry, dict) else None
        kept = [step for step in value or [] if isinstance(step, dict)]
        if kept:
            steps[str(name)] = kept

    return steps


def describe_steps(steps: list, separator: str = "、") -> str:
    """
    中身の手順の並びを, 人が読む文にする関数

    Parameters
    ----------
    steps: list
        手順の並び ({op: resize, width: 64, height: 64} など)
    separator: str
        1 つの手順の引数の区切り (画面の文は「、」, 文書は「, 」)

    Returns
    ----------
    text: str
        resize (width 64、height 64)、grayscale のような文
    """
    # 手順の名前と引数をかける順に
    parts = []
    for step in steps:
        values = separator.join(f"{key} {value}" for key, value in step.items()
                           if key != "op")
        parts.append(f"{step.get('op')}" + (f" ({values})" if values else ""))
    text = "、".join(parts)

    return text


def copy_place(
    problem: dict, location: Path, target: Optional[Path]
) -> tuple[Optional[Path], Optional[Path]]:
    """
    データを写す場所を決める関数

    コピーごとに別のサブディレクトリにするので, 入れ直しで読めなくても今の
    コピーは残る. 同じ元のファイルが変わっていなければ今のコピーを使う

    Parameters
    ----------
    problem: dict
        問題の設定
    location: Path
        元の場所 (resolve 済み)
    target: Optional[Path]
        コピー先のディレクトリ (None なら写さない)

    Returns
    ----------
    place: tuple[Optional[Path], Optional[Path]]
        使う今のコピー (あれば) と, 新しく写すサブディレクトリ (写さないなら
        None)

    Raises
    ----------
    ValueError
        コピー先そのものをデータにする場合
    """
    # 写さない, コピー先の中のデータ, 変わっていない同じ元のファイル
    if target is None:
        place: tuple[Optional[Path], Optional[Path]] = (None, None)
        return place
    root = target.resolve()
    if location == root:
        raise ValueError("コピー先そのものはデータにできません。中のファイルかフォルダを選んでください。")
    if location.is_relative_to(root):
        place = (location, None)
        return place
    source = get_value(problem, "data.source")
    current = Path(source) if isinstance(source, str) else None
    if current is not None and get_value(problem, "data.origin") == str(
        location
    ) and current.is_relative_to(root) and same_file(current, location):
        place = (current, None)
        return place
    place = (None, root / uuid.uuid4().hex[:COPY_DIGITS])

    return place


def is_label(info: dict) -> bool:
    """
    列が文字の値の種類の列 (店や品の名前など) かを返す関数

    Parameters
    ----------
    info: dict
        ML-EDA の profile の列の説明

    Returns
    ----------
    label: bool
        数でない, カテゴリか 2 値の列 (ML-EDA は種類の少ない整数の列も
        カテゴリとするので, 型の名前で数を除く)
    """
    # 2 種類だけの文字の列は boolean の判定
    dtype = str(info.get("dtype", "")).lower()
    numeric = dtype.startswith(("int", "uint", "float", "bool"))
    label = info.get("type") in ("categorical", "boolean") and not numeric

    return label


def is_panel(frame: pd.DataFrame, time: str, keys: list[str]) -> bool:
    """
    列 (の組み合わせ) が, 同じ時刻に複数の系列を並べる列かを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        データの表
    time: str
        時刻の列
    keys: list[str]
        確かめる列 (店, 品など)

    Returns
    ----------
    panel: bool
        同じ時刻に複数の組があり, 時刻と組にするとほとんど重ならないか
    """
    # 時刻ごとの組の数と, (時刻, 組) の重なり (5 % 未満)
    pairs = frame[[time, *keys]].dropna()
    if pairs.empty:
        return False
    several = pairs.groupby(time).size().max() > 1
    unique = pairs.duplicated().mean() < 0.05
    panel = bool(several and unique)

    return panel


def series_columns(
    problem: dict, profiled: dict, data: Any, skip: set[str]
) -> list[str]:
    """
    系列を分ける列の候補を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    profiled: dict
        ML-EDA の profile の結果
    data: Any
        ML-EDA の Data
    skip: set[str]
        除く列

    Returns
    ----------
    series: list[str]
        1 つで系列を分ける列か, 組み合わせで分ける列の並び (無ければ空)
    """
    # 時刻の列 (答え, ML-EDA の推定, 日時の列が 1 つならその列). 分から
    # なければ候補なし
    series: list[str] = []
    times = [str(n) for n, info in profiled["columns"].items()
             if info.get("type") == "datetime"]
    time = active_value(problem, f"{PART}.time_column") or data.roles.get(
        "time"
    ) or (times[0] if len(times) == 1 else None)
    target = active_value(problem, f"{PART}.target.column")
    frame = data.frame
    if not time or time not in frame.columns:
        return series
    labels = [
        str(n) for n, info in profiled["columns"].items()
        if is_label(info) and str(n) not in skip and n not in (target, time)
        and (info.get("unique") or 0) <= SERIES_UNIQUE
    ]
    series = [name for name in labels if is_panel(frame, time, [name])]
    if not series and len(labels) > 1 and is_panel(frame, time, labels):
        series = labels

    return series


def suggestion(key: str, values: list, reason: str) -> dict:
    """
    答えの候補の 1 件を作る関数

    Parameters
    ----------
    key: str
        問いの識別子
    values: list
        候補の値
    reason: str
        候補とした理由

    Returns
    ----------
    item: dict
        id, values, reason
    """
    # 画面にそのまま出す形
    item = {"id": key, "values": values, "reason": reason}

    return item


def flagged_columns(profiled: dict) -> dict[str, set[str]]:
    """
    ML-EDA の気付きの種類ごとに, 気付きの付いた列を集める関数

    Parameters
    ----------
    profiled: dict
        ML-EDA の profile の結果

    Returns
    ----------
    flagged: dict[str, set[str]]
        気付きの種類から列の名前
    """
    # 気付きの columns の和
    flagged: dict[str, set[str]] = {}
    for item in profiled["findings"]:
        flagged.setdefault(item["code"], set()).update(
            str(name) for name in item.get("columns") or []
        )

    return flagged


def target_candidates(
    profiled: dict, skip: set[str], task: Optional[str]
) -> list[str]:
    """
    目的の列の候補を, 答えたタスクに合う型で返す関数

    Parameters
    ----------
    profiled: dict
        ML-EDA の profile の結果
    skip: set[str]
        除く列 (ID のような列, 定数の列, 時刻と系列の列)
    task: Optional[str]
        答えたタスク (無ければ両方)

    Returns
    ----------
    names: list[str]
        候補の列の名前
    """
    # 回帰と予測は数, 分類は種類の少ない列
    names = []
    for name, info in profiled["columns"].items():
        if str(name) in skip:
            continue
        numeric = info.get("type") == "numeric" or (
            str(info.get("dtype", "")).lower().startswith(
                ("int", "uint", "float")
            )
        )
        few = info.get("type") in ("categorical", "boolean") and (
            info.get("unique") or 0
        ) <= CLASS_UNIQUE
        if task in ("regression", "forecasting") and numeric:
            names.append(str(name))
        elif task == "classification" and few:
            names.append(str(name))
        elif task is None and (numeric or few):
            names.append(str(name))

    return names


def made_columns(profiled: dict) -> set[str]:
    """
    数値の配列の読み込みが作った, 目的変数に選べない列を返す関数

    Parameters
    ----------
    profiled: dict
        ML-EDA の profile の結果

    Returns
    ----------
    names: set[str]
        件の名前と統計 (最小, 最大, 平均) などの列. 数値の配列でないか, 1 件に
        1 つの値の列を答えない ML-EDA なら空
    """
    # 1 件に 1 つの値の正解に選べる列は, ML-EDA が分析の結果で答える
    values = (profiled.get("items") or {}).get("value_columns")
    if values is None:
        return set()
    names = {str(name) for name in profiled["columns"]} - set(values)

    return names


def text_suggestions(
    problem: dict, profiled: dict, data: Any
) -> list[dict]:
    """
    正解が文の問題の, 目的変数と入力の文の列の候補を作る関数

    文の列は値が行ごとに違うので, 列の予測の候補 (数と種類の少ない列) には
    入らない. ID のような列も, 文と見分けられないので除かない

    Parameters
    ----------
    problem: dict
        問題の設定
    profiled: dict
        ML-EDA の profile の結果
    data: Any
        ML-EDA の Data

    Returns
    ----------
    items: list[dict]
        答えの候補の並び (文字の列が無ければ空)
    """
    # 文字の列のうち, 値が 1 つか無い列と, ファイルの場所の列は除く
    texts = [str(name) for name in letter_columns(data.frame)
             if profiled["columns"].get(name, {}).get("type") in TEXT_TYPES
             and str(name) not in FILE_ID_COLUMNS]
    column = active_value(problem, TEXT_COLUMN) or data.roles.get("text")
    target = active_value(problem, f"{PART}.target.column")
    items = [
        suggestion(key, [name for name in texts if name != other],
                   f"文字の列 (値が 1 つの列と、{role}に選んだ列は除く)")
        for key, other, role in (
            (f"{PART}.target.column", column, "入力の文"),
            (TEXT_COLUMN, target, "目的変数"),
        )
    ]
    items = [item for item in items if item["values"]]

    return items


def suggestions_of(
    problem: dict, profiled: dict, data: Any
) -> list[dict]:
    """
    データの分析から, 問いごとの答えの候補を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    profiled: dict
        ML-EDA の profile の結果
    data: Any
        ML-EDA の Data

    Returns
    ----------
    items: list[dict]
        答えの候補の並び (値を入れてよいものだけ. 漏れの疑いは確認で
        通知する)
    """
    # 除く列 (ID のような列, 定数の列) と, 時刻の列
    flagged = flagged_columns(profiled)
    columns = profiled["columns"]
    times = [str(n) for n, info in columns.items()
             if info.get("type") == "datetime"]
    time = active_value(problem, f"{PART}.time_column") or data.roles.get(
        "time"
    )
    task = active_value(problem, f"{PART}.task")
    target = active_value(problem, f"{PART}.target.column")
    skip = flagged.get("id_like", set()) | flagged.get("constant", set())
    items = []

    # 系列を分ける列 (同じ時刻に複数の値が並ぶ, 数でない列. 1 つで分け
    # られなければ, 店と品のような組み合わせ)
    series = series_columns(problem, profiled, data, skip)

    # 目的の列 (答えたタスクに合う型. 正解が数値の配列なら列を問わない)
    made = made_columns(profiled)
    unfit = skip | set(times) | set(series) | made
    cause = "読み込みが作った列" if made else "時刻と系列の列"
    candidates = target_candidates(profiled, unfit, task)
    kind = active_value(problem, f"{PART}.target.kind")
    if kind == "text":
        items += text_suggestions(problem, profiled, data)
    elif candidates and kind != "array":
        items.append(suggestion(
            f"{PART}.target.column", candidates,
            "答えたタスクに合う型の列 (回帰と予測は数、分類は種類の少ない"
            f"列。ID のような列、定数の列、{cause}は除く)"
        ))

    # まとめて予測する列 (回帰と時系列の予測. 数の列のうち, 目的変数と
    # 目的の列の候補から除く列は除く)
    if task in ("regression", "forecasting"):
        extra = [name for name in target_candidates(profiled, unfit, task)
                 if name not in (target, time)]
        if extra:
            items.append(suggestion(
                f"{PART}.target.extra", extra,
                "数の列 (目的変数、ID のような列、定数の列、"
                f"{cause}は除く)"
            ))

    # タスク (まだ答えていない場合だけ) と当たりのクラス
    if target and target in columns and not task:
        guess = (profiled.get("target") or {}).get("task")
        if guess == "regression" and data.kind == "timeseries":
            guess = "forecasting"
        if guess in ("classification", "regression", "forecasting"):
            items.append(suggestion(
                f"{PART}.task", [guess], "目的変数の型と、データが時系列か"
            ))
    if task == "classification" and target and target in data.frame.columns:
        values = class_values(data.frame[target])
        if 0 < len(values) <= CLASS_UNIQUE:
            items.append(suggestion(f"{PART}.positive", values,
                                    "目的変数の値 (多い順)"))

    # 時刻の列, 系列を分ける列, 使ってはいけない列
    if times:
        items.append(suggestion(f"{PART}.time_column", times,
                                TIME_COLUMN_NAME))
    if series:
        items.append(suggestion(
            f"{PART}.series_by", series,
            "同じ時刻に複数の値が並ぶ列 (店や品ごとの系列)"
        ))
    ids = sorted(flagged.get("id_like", set()))
    if ids:
        items.append(suggestion(
            "information.forbidden", ids,
            "ID のような列 (行ごとに違う値。学習に使っても汎化しない)"
        ))

    # 目標の写真にするカメラ
    cameras = live_cameras(problem)
    if cameras and applies(problem, BY_ID[GOAL]):
        items.append(suggestion(GOAL, cameras, "カメラの写真の列"))

    # 画像などと一緒にモデルに渡す列
    if applies(problem, BY_ID[JOINED_COLUMNS]):
        sought = get_value(problem, SOUGHT_COLUMN)
        items.append(suggestion(JOINED_COLUMNS, [
            column for column in placed_columns(problem) if column != sought
        ], "一緒に置いた表の、数の列と、同じ値が何度も出てくる文字の列 (求めたい"
           "列、日付や件の番号に見える列、少しの件にしか無い列は除く)"))

    return items


def class_values(column: pd.Series) -> list[str]:
    """
    目的の列の全ての値を, 多い順の文字列で返す関数

    Parameters
    ----------
    column: pd.Series
        目的の列

    Returns
    ----------
    values: list[str]
        値 (整数の小数 1.0 は 1 と書く)
    """
    # 欠損で小数になった整数のラベルは整数の形に
    counts = column.dropna().map(label_text).value_counts()
    values = [str(value) for value in counts.index]

    return values


def binary_message(
    problem: dict, task: Optional[str], values: list[str]
) -> Optional[str]:
    """
    分類で答える意思決定 (対象を選ぶ, 振り分ける) が, 2 クラスでない目的
    の列に付いていれば, そのエラーメッセージを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    task: Optional[str]
        タスク
    values: list[str]
        目的の列の値 (class_values)

    Returns
    ----------
    message: Optional[str]
        エラーメッセージ (食い違いが無ければ None)
    """
    # 推論の段階 (ML-Inference) は, 分類で答える意思決定を 2 クラスの分類の
    # 推論パッケージにだけ使う. 学習の後まで分からないので, データで先に通知する.
    # 意思決定しない (none) は推論の段階に渡らない
    message: Optional[str] = None
    decision = active_value(problem, "action.decision")
    kind = decision.get("type") if isinstance(decision, dict) else None
    if task == "classification" and "classification" in DECISION_TASKS.get(
        kind, []
    ) and len(values) != 2:
        message = (
            f"{DECISION_NAMES[kind]}意思決定は 2 クラスの分類にだけ使えます"
            f" (目的変数の値は {len(values)} 種類: "
            f"{'、'.join(values[:10])})。目的変数を 2 つの値 (当たりと、それ"
            "以外) にまとめた列に答え直すか、意思決定を「意思決定しない (人"
            "が予測を見て決める)」にしてください"
        )

    return message


def label_text(value: Any) -> str:
    """
    ラベルの値を文字列にする関数

    Parameters
    ----------
    value: Any
        ラベルの値

    Returns
    ----------
    text: str
        文字列 (整数の値の小数は整数の形)
    """
    # 1.0 は 1
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)

    return text


def value_array_findings(data: Any, ready: bool) -> list[dict]:
    """
    数値の配列から 1 件に 1 つの値やクラスを当てる課題で, 正解の列が無いこと
    と, 入力に使わない配列を伝える関数

    ML-EDA の気付きは, 組になる配列を正解と呼ぶので, 正解が列の課題では代わ
    りにこの文を使う

    Parameters
    ----------
    data: Any
        ML-EDA の Data (数値の配列)
    ready: bool
        目的変数に選べる列があるか

    Returns
    ----------
    found: list[dict]
        確認 (warning と info)
    """
    found = []
    if not ready:
        found.append(finding(
            "warning", "data.source",
            "目的変数に選べる列がありません。1 件に 1 つの値かクラスを、入力と"
            "同じ順に並べた 1 次元の配列にして、入力の配列と一緒に .npz に保存"
            "してください。フォルダのデータなら、metadata.csv に列を足してくだ"
            "さい。その後に、データを入れ直してください"
        ))

    # 組になる配列と, 使っていない残りの配列 (left は入力より軸の多いもので,
    # 座標の格子などを入力に選んだ疑いがある)
    source = data.source or {}
    arrays = source.get("arrays") or {}
    choice = source.get("array_choice") or {}
    paired = arrays.get("target") or {}
    left = list(choice.get("left") or [])
    names = [paired.get("name"), *(choice.get("others") or []), *left]
    columns = {*(choice.get("held") or []), *single_values(data)}
    unused = [
        str(name) for name in dict.fromkeys(names)
        if name and name not in columns
    ]
    if unused:
        # フォルダのデータの入力は名前で決まり, 読み込みの設定では替わらない
        swap = (
            "そのフォルダの名前を inputs に変えて、データを入れ直してください"
            if choice.get("form") == "folder" else
            "読み込みの設定の「入力の配列」で選び直してください"
        )
        found.append(finding(
            "warning" if left else "info", "data.source",
            f"入力に使う配列は {arrays['input']['name']} だけで、"
            f"{'、'.join(unused)} は使いません。一緒に入力にするなら、チャンネル"
            "として重ねて 1 つの配列にしてください。別の配列を入力にするなら、"
            f"{swap}"
        ))

    return found


def lettered_columns(problem: dict, data: Any) -> list[str]:
    """
    書いた式で使う列のうち, 数でなく, 種類ごとの番号も付けられない列の名前を返す
    関数

    文として学ぶ列は, 数に直すと学べないので除く

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data

    Returns
    ----------
    names: list[str]
        列の名前 (式で組み立てる問題でないか, 式に直す所が残るなら空)
    """
    if not is_composed(problem) or data.kind not in ROW_KINDS:
        return []
    reading, named = read_composed(problem), data_columns(problem)
    if reading.faults:
        return []
    written = written_columns(problem)
    used = source_names(reading.rows, used_data(problem, reading))
    names = [named[name] for name in used
             if name not in reading.encoded
             and named[name] in data.frame and named[name] not in written
             and name not in reading.kinds
             and data.frame[named[name]].dtype.kind not in "biuf"]

    return names


def file_endings() -> dict[str, tuple]:
    """
    表の列に書いたファイルの場所から, 種類を見分ける拡張子の表を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    endings: dict[str, tuple]
        種類 (FILE_WORDS の鍵) から, 小文字の拡張子
    """
    media = importlib.import_module("ml_eda.media")
    audio = importlib.import_module("ml_eda.audio")
    endings = {"image": media.IMAGE_EXTENSIONS,
               "audio": audio.AUDIO_EXTENSIONS,
               "array": (media.ARRAY_SUFFIX, ".npz"),
               "pointcloud": media.CLOUD_EXTENSIONS}

    return endings


def listed_files(
    problem: dict, data: Any, unread: Sequence[str]
) -> dict[str, dict]:
    """
    式で使うつもりの列のうち, 画像, 音声, 配列, 点群のファイルの名前が並ぶ列を返す
    関数

    書いた式に直す所が残るときは, 列の名前か, 中身の名前 (image や audio など) を
    書いてあれば, 使うつもりとみなす. 式をまだ書いていないときは, 全ての列を見る

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data
    unread: Sequence[str]
        式で使っていて, 数でない列の名前 (lettered_columns)

    Returns
    ----------
    listed: dict[str, dict]
        列の名前から, kind (種類) と example (値の例). 式で組み立てる問題か, 表の
        データでなければ空
    """
    if not is_composed(problem) or data.kind not in ROW_KINDS:
        return {}
    endings = file_endings()
    part = get_value(problem, f"{PART}.compose") or {}
    written = "\n".join(str(text) for text in part.values() if text)
    faults = bool(read_composed(problem).faults) or not written
    listed = {}
    for name in data.frame.columns:
        kind = file_kind(data.frame[name], endings)
        meant = name in unread or faults and (
            not written or str(name) in written or kind is not None
            and re.search(rf"(?<!\w){CONTENT_NAMES[kind]}(?!\w)", written)
        )
        if kind is not None and meant:
            listed[str(name)] = {
                "kind": kind,
                "example": str(data.frame[name].dropna().iloc[0])
            }

    return listed


def listed_message(listed: dict[str, dict], source: str) -> str:
    """
    ファイルの名前が並ぶ列の画像や音声などを, 式で使うやり方の文を作る関数

    名前に見えても, ファイルが手元に無いことがあるので, ある場合のやり方として書
    く. フォルダで読む表は CSV だけなので, ほかの形式の表は保存し直してもらう

    Parameters
    ----------
    listed: dict[str, dict]
        listed_files の結果 (1 つ以上)
    source: str
        入れた表の場所

    Returns
    ----------
    message: str
        文
    """
    renamed = f"表の名前を {TABLE_FILE} に" if (
        Path(source).suffix.lower() == ".csv"
    ) else f"表を {TABLE_FILE} という名前の CSV で保存し直し"
    examples = "、".join(item["example"] for item in listed.values())
    whats = [*dict.fromkeys(FILE_WORDS[item["kind"]]
                            for item in listed.values())]
    what = "と".join(whats)
    message = (
        f"列 {'、'.join(listed)} の値 (例: {examples}) は、{what}のファイルの名"
        f"前のようです。表だけを入れたときは、{what}は読み込みません。ファイルが手"
        f"元にあり、{what}を式で使うなら、{table_way(listed, renamed)}"
    )

    return message


def data_findings(
    problem: dict, profiled: dict, data: Any, note: Optional[str],
    suggestions: list[dict]
) -> list[dict]:
    """
    データと答えの食い違いと, 問題の設定に関わる気付きを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    profiled: dict
        ML-EDA の profile の結果
    data: Any
        ML-EDA の Data
    note: Optional[str]
        時刻の列の通知
    suggestions: list[dict]
        答えの候補 (系列の候補があるか)

    Returns
    ----------
    found: list[dict]
        確認 (error, warning と info)
    """
    # 時刻の列, 行の数, 入れた後のデータの変化
    found = []
    if note:
        found.append(finding("warning", f"{PART}.time_column", note))
    rows = len(data.frame)
    unit = "行" if data.kind in ROW_KINDS else "件"
    array = data.kind == "array"
    if array and rows < 2:
        # 1 件だけだと検証用に分ける件が無く, 学習を始められない
        found.append(finding(
            "error", "data.source",
            f"データが {rows} 件なので、学習用と検証用に分けられず、学習でき"
            "ません。2 件以上のデータを入れてください"
        ))
    elif rows < FEW_ROWS and not (
        # 全ての行で 1 つの答えを決める課題と, 式を形から探す課題では, 少なく
        # ても足りている
        is_composed(problem) and (
            read_composed(problem).law is not None
            or takes_all_rows(problem, read_composed(problem))
        )
    ):
        found.append(finding(
            "warning", "data.source",
            f"データが {rows} {unit}と少なく、機械学習で学べることは限られ"
            "ます。今のやり方やルールで足りないかも考えてください"
        ))
    raw = data.source or {}
    if get_value(problem, "data.modified") not in (None, raw.get(
        "modified"
    )) or get_value(problem, "data.size") not in (None, raw.get("size")):
        shaped = get_value(problem, "data.shapes") is not None
        found.append(finding(
            "warning", "data.source",
            "データを入れた後にファイルが変わりました。入れ直すと、使える"
            f"データの列{'と、1 件の形' if shaped else ''}も読み込み直します"
        ))
    added = added_columns(problem, data)
    columns = [str(name) for name in data.frame.columns
               if str(name) not in added]
    answered = get_value(problem, "information.columns") or []
    if answered and answered != columns:
        found.append(finding(
            "warning", "information.columns",
            "使えるデータの列が、入れたデータの列と違います "
            "(データを入れ直すか、列を答え直してください)"
        ))

    # 書いた式で使う列 (数に直す手順はデータの分析で足すので, 警告だけ)
    lettered = lettered_columns(problem, data)
    listed = listed_files(problem, data, lettered)
    if listed:
        found.append(finding(
            "warning", f"{PART}.compose.names",
            listed_message(listed, str(get_value(problem, "data.source")))
        ))
    unread = [name for name in lettered if name not in listed]
    if unread:
        again = all(listed_kinds(data.frame[name]) for name in unread)
        found.append(finding(
            "warning", f"{PART}.compose.names",
            f"式で使う列 {'、'.join(unread)} は、数の列ではありません。" + (
                "データを入れ直すと、種類ごとに番号が付き、このまま使えます。"
                if again else
                "文字の列に番号を付けて使えるのは、同じ値が何度も出てきて、種類が "
                f"2 から {MAX_NAMES:,} までの列です。日時の列などは、データの分"
                "析で数に直してください。文の中身を使うなら、公開の文のモデルの"
                f"行「{TEXT_EXAMPLE}」を足して、式では T({unread[0]}) と書きます"
                "。言語モデルに文として学ばせる列なら、「qa: 文 問いの列 に続けて"
                " 答えの列」のような行を足して使います。"
            )
        ))

    # 求める順番や選択の数と, データの件数
    counted = row_count_message(problem, rows) if is_composed(problem) else ""
    if counted:
        found.append(finding("warning", f"{PART}.compose.names", counted))

    # 目的の列と当たりのクラス (全ての値で, 数は数として比べる)
    target = active_value(problem, f"{PART}.target.column")
    positive = active_value(problem, f"{PART}.positive")
    if target and target not in columns:
        # 正解が文なら, 目的変数が無くても候補を出す (text_suggestions)
        texts = active_value(problem, f"{PART}.target.kind") == "text"
        found.append(finding(
            "warning", f"{PART}.target.column",
            f"目的変数 {target} がデータにありません。"
            + ("" if texts else "目的変数に関わる候補は出せません。")
            + "列の名前を答え直してください"
        ))
    elif target and positive:
        values = class_values(data.frame[target])
        if matched_value(positive, values) is None:
            found.append(finding(
                "warning", f"{PART}.positive",
                f"当たりのクラス {positive} が目的変数 {target} の値に"
                f"ありません (値: {'、'.join(values[:10])})。このままでは、"
                "学習を始めるときに止まります。値の中から選び直してください "
                "(前処理の「条件で列を作る」で付ける名前なら、このままで"
                "構いません)。"
            ))
        guess = (profiled.get("target") or {}).get("task")
        task = active_value(problem, f"{PART}.task")
        message = binary_message(problem, task, values)
        if message:
            found.append(finding("error", "action.decision", message))
        if task in ("regression", "forecasting") and guess == (
            "classification"
        ):
            found.append(finding(
                "info", f"{PART}.task",
                f"目的変数 {target} は種類の少ない値なので、分類とも読めます"
                " (量を決めるなら回帰か時系列の予測のまま)"
            ))

    # 漏れの疑い (値は入れさせず, 確かめてもらう. 既に分からない列か使っ
    # てはいけない列に入れた列は除く). 翻訳の原文と訳文のように, 分からない
    # 列を問わない問題では, 答える問いが無いので出さない
    asked = applies(problem, BY_ID["information.unknown"])
    decided = set(active_value(problem, "information.unknown") or []) | set(
        active_value(problem, "information.forbidden") or []
    )
    for item in profiled["findings"]:
        if item["code"] == "target_leak" and asked:
            names = [str(n) for n in item.get("columns") or []
                     if str(n) != target and str(n) not in decided]
            if not names:
                continue
            found.append(finding(
                "warning", "information.unknown",
                f"{'、'.join(names)} は目的変数とほぼ同じ動きです。予測の"
                "時点で分からないなら、分からない列に入れてください (分かる"
                "なら使ってよい)"
            ))

    # 材料を答える前に入れた 1 次元の配列は, 表として読まれている (正解も数値
    # の配列の課題では, 書き出せない理由の文が入れ直し方を伝える)
    source = data_location(problem)
    if (
        source and data.kind in ROW_KINDS
        and active_value(problem, f"{PART}.target.kind") != "array"
        and array_loader(problem, Path(source), {}) is not None
    ):
        found.append(finding(
            "warning", "data.source",
            "入れたデータを表として読んでいます。1 件が 1 つの波形や計測の"
            "配列なら、同じデータを入れ直してください。答えた材料に合わせて、"
            "数値の配列として読み直します"
        ))

    # 役割を答える前に入れた撮影は, 1 回の撮影が 1 件の表として読まれている
    if source and data.kind == CAPTURE_LOADER and (
        photo_loader(problem, Path(source), {}) is not None
    ):
        found.append(finding(
            "warning", "data.source",
            "入れたデータを、1 回の撮影を 1 件として読んでいるので、式で写真とカメ"
            "ラの位置を使えません。同じデータを入れ直してください。写真 1 枚を 1 "
            "件として読み直します"
        ))

    # 式で組み立てると答えて入れた撮影は, 写真 1 枚を 1 件として読まれている
    if data.kind != CAPTURE_LOADER and photos_changed(problem):
        found.append(finding(
            "warning", "data.source",
            "入れたデータを、写真 1 枚を 1 件として読んでいます。式で組み立てない"
            "課題では、1 回の撮影を 1 件として使います。同じデータを入れ直してくだ"
            "さい。1 回の撮影を 1 件として読み直します"
        ))

    # まとめて分ける列の値の種類が少ないか, 1 件ずつ違うとき
    column = active_value(problem, TOGETHER)
    message = together_text(data.frame, column) if column else None
    if message:
        found.append(finding("warning", TOGETHER, message))

    # HDF5 のグループの分け方をどう読んだかと, 使わないもの
    found += [finding("info", "data.source", note)
              for note in get_value(problem, "data.opened") or []]

    # 組にも見えるフォルダを, 1 つずつ別のデータとして読んだとき
    separate = separate_text(problem)
    if separate:
        found.append(finding("info", "data.source", separate))
    unread = unread_text(problem)
    if unread:
        found.append(finding("warning", "data.source", unread))

    # .npz の 1 つの配列だけを, 表として読んだとき
    left = unread_arrays_text(
        problem, raw, len(data.frame), Path(source), import_eda()
    ) if source else ""
    if left:
        found.append(finding("warning", "data.source", left))

    # 配列の種類の数から, 役割を自動で決めたとき
    decided = role_note(problem) if array else None
    if decided:
        found.append(finding(*decided))

    # どのファイルを集めて 1 件とするかの, 確認か答えが要るとき
    gathered = sets_note(problem) if array else None
    if gathered:
        found.append(finding(*gathered))

    # 名前から, 動作の配列を仮に求めたい配列にしたとき
    acted = action_note(problem) if array else None
    if acted:
        found.append(finding(*acted))

    # まとめた配列とみなしたファイルが, 1 件ずつのこともあるとき
    unsure = unsure_note(problem) if array else None
    if unsure:
        found.append(finding(*unsure))

    # 1 つのファイルに並んだ時刻を件に分けたかと, 分けていないかもしれないとき
    timed = times_note(
        problem, raw, len(data.frame),
        import_eda().arrays.guess_channel_axis
    ) if array else None
    if timed:
        found.append(finding(*timed))

    # 長い録音を区間に分けて読んだか, 分けられるとき
    parts = sounds_note(problem, len(data.frame))
    if parts:
        found.append(finding("info", "data.source", parts))

    # フォルダに置いた表を読み込んでいないとき
    loose, level = loose_message(data, source)
    if loose:
        found.append(finding(level, "data.source", loose))

    # 音の波形かもしれない配列を, 音声と組にして入れたとき
    waves = wave_text(problem)
    if waves:
        found.append(finding("warning", "data.source", waves))

    # 分け方が書いてあるようでも, 使えないとき
    unused = get_value(problem, "data.unused_split")
    if unused and is_composed(problem) and not takes_all_rows(
        problem, read_composed(problem)
    ):
        found.append(finding("warning", "data.source", unused_text(unused)))

    # 1 件に 1 つの値やクラスを予測する課題は, 正解の配列が無くてよい (選べる
    # 列があれば目的変数の候補に出る)
    valued = array and active_value(
        problem, f"{PART}.target.kind"
    ) == "column"
    single = valued and bool(
        (profiled.get("items") or {}).get("value_columns")
    )
    if valued:
        found += value_array_findings(data, single)

    # 数値の配列の形に合うモデルの例が無いこと (空間が 3 次元の配列は,
    # ML-EDA の気付き space_3d が伝える)
    given, answers = item_shapes(data) if array else (None, None)
    sides = item_complex(data) if array else (False, False)
    if single:
        answers, sides = None, (sides[0], False)
    if given is not None and (single or answers is not None) and max(
        len(given), len(answers or ())
    ) < 4:
        reason = array_example_gap(given, answers, sides)
        hint = complex_model_hint(given, answers, sides)
        goal = ("1 件に 1 つの値かクラスを" if single
                else "正解と同じ形の配列を")
        if reason is not None:
            found.append(finding(
                "info", "data.source",
                f"{reason}、選べるモデルの例がありません。モデルの作成の段階"
                f"で、{goal}出すモデルを組み立てれば、学習と推論に使えます"
                + (f"。{hint}" if hint else "")
            ))
        elif hint is not None:
            found.append(finding(
                "info", "data.source",
                f"入力が実数、正解が複素数です。モデルの作成の段階で{hint}"
            ))

    # 何期先 (データの間隔で数えた期の数との比べ)
    found += horizon_findings(problem, profiled)

    # 問題の設定に関わる ML-EDA の気付き (重大度はそのまま. 系列が並ぶ
    # データの「同じ時刻」は間隔の乱れではないので除く)
    paneled = bool(active_value(problem, f"{PART}.series_by")) or any(
        item["id"] == f"{PART}.series_by" for item in suggestions
    )
    joined = joined_columns(problem)
    for item in profiled["findings"]:
        if item["code"] == "irregular_interval" and paneled:
            continue
        # つないで問いにする列は, 空の件があってもよい
        if item["code"] == "high_missing" and item["columns"][0] in joined:
            continue
        # 値やクラスを当てる課題では, 正解の配列の代わりに
        # value_array_findings が伝える. 式で組み立てる課題では, 式が正解を使う
        # ときだけ要り, 無ければ式の確認が伝える
        if item["code"] == "no_target_array" and (
            valued or is_composed(problem)
        ):
            continue
        if item["code"] == "guessed_arrays" and valued and not (
            raw.get("array_choice") or {}
        ).get("missed"):
            continue
        # どの配列を使うかと, 求めたい配列は, 問いで選ぶ
        if item["code"] == "guessed_arrays" and is_composed(problem) and (
            sets_record(problem) is not None
        ):
            continue
        message, severity = item["message"], item["severity"]
        if item["code"] in LENGTH_FINDINGS:
            message = length_text(message, data_traits(problem), [
                active_value(problem, f"{PART}.compose.{field}")
                for field in ("names", "terms")
            ] if is_composed(problem) else None)
        if item["code"] == "paired_zeros" and is_composed(problem):
            name = next(pair["name"] for pair in data.source["paired_files"]
                        if pair["column"] == item["columns"][0])
            if leaves_out_zeros(problem, name):
                continue
            message += ZEROS_TEXT.format(name=name)
        if item["code"] in UNEVEN_FINDINGS and is_drafted(
            problem, item["columns"]
        ):
            message = MATERIAL_ADVICE.sub(DRAFT_TEXT, message)
        if item["code"] == "counted_runs":
            message = RUNS_ADVICE.sub(COUNTED_TEXT if (
                get_value(problem, "data.reading.runs.counted")
            ) else UNCOUNTED_TEXT, message)
        if item["code"] == "grouped_items" and data.kind == "array":
            told = None
            if (raw.get("array_choice") or {}).get("frames"):
                told = frames_text(problem)
            elif scene_column(problem):
                told = folders_text(problem)
            elif seeks_whole(problem):
                told = conditions_text(problem, data.frame)
                severity = "warning" if told else severity
            else:
                told = runs_text(problem)
                severity = "warning" if told and (
                    alike_column(problem) is None
                ) else severity
            if told == "":
                continue
            message = told or message
        if item["code"] in RELEVANT_FINDINGS | LENGTH_FINDINGS or (
            is_composed(problem) and (
                item["code"].startswith(CAMERA_FINDINGS)
                or item["code"] in PAIR_FINDINGS
            )
        ):
            found.append(finding(
                "warning" if severity == "warning" else "info",
                "data.source", f"データの気付き: {message}"
            ))

    return found


def learned_runs(problem: dict) -> Optional[str]:
    """
    計算ごとのフォルダの名前を, 式で種類の番号として使っていれば, その列の名前を
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式で組み立てる課題)

    Returns
    ----------
    column: Optional[str]
        まとめて分ける列に入っている, 計算の名前の列 (配列のデータでないか, 番号
        として使っていなければ None)
    """
    column = alike_column(problem)
    if content_kind_of(problem) != "array" or column is None or (
        active_value(problem, TOGETHER) != column
    ):
        return None
    reading, traits = read_composed(problem), data_traits(problem)
    used = {traits.get(name, {}).get("column")
            for name in used_data(problem, reading) if name in reading.kinds}
    learned = column if column in used else None

    return learned


def split_draft(problem: dict, task: Optional[str]) -> Optional[str]:
    """
    列の予測の課題の, 分割の下書きの方法を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    task: Optional[str]
        列の予測のタスク (列の予測でなければ None)

    Returns
    ----------
    method: Optional[str]
        ML-EDA の split の method (列の予測でなければ None)
    """
    if task is None:
        method = None
    elif task == "forecasting" or active_value(
        problem, f"{PART}.split_time_column"
    ):
        method = "time"
    elif active_value(problem, f"{PART}.group_column"):
        method = "group"
    else:
        method = "stratified" if task == "classification" else "random"

    return method


def drafts_runs(problem: dict) -> bool:
    """
    式で組み立てない配列の課題で, 分割の下書きが計算ごとになるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (続く件のよく似たフォルダのデータを入れたもの)

    Returns
    ----------
    runs: bool
        正解の配列を当てる課題か, 無作為に分ける, 値を当てる課題か (クラスを当て
        る課題は層化で分けるので, 計算ごとにしない)
    """
    arrays = active_value(problem, f"{PART}.target.kind") == "array"
    runs = active_value(problem, f"{PART}.role") == "predict" and (
        arrays or split_draft(
            problem, active_value(problem, f"{PART}.task")
        ) == "random"
    )

    return runs


def folders_text(problem: dict) -> Optional[str]:
    """
    計算ごとのフォルダに分けた配列の, 分割の下書きのまとめ方を伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (続く件のよく似たフォルダか, 計算の時刻ごとに分けた .npy を入
        れたもの)

    Returns
    ----------
    message: Optional[str]
        画面の文 (下書きが, フォルダも式に書いた回もまとめなければ None. 計算の名
        前を番号として使う式では, まとめないこと)
    """
    column, how = scene_column(problem), (
        f"データの分析の段階で、分割を「{SPLIT_NAMES['random']}」にしてください"
    )
    alike = (f"同じフォルダ (列 {column}) の中で続く件が、離れた件よりずっと似て"
             "い")
    same = ("学習に使った件とほとんど同じ件で確かめることになり、値が実際より良く"
            "出ます。")
    if is_composed(problem):
        reading, chosen = read_composed(problem), active_value(
            problem, TOGETHER
        )
        run = run_column(
            used_rows(reading, used_data(problem, reading)),
            file_columns(problem), True
        )
        if written_split(problem) or takes_all_rows(problem, reading) or (
            chosen != column and not (run and chosen is None)
        ):
            return None
        if run:
            return (
                "前後の行を使う式なので、分割も、式に書いた回 (列 "
                f"{run}) ごとにまとめます。"
            ) + (f"{alike}るので、1 件ずつ無作為に分けると、{same}"
                 if run == column else
                 f"{alike}ます。1 つのフォルダをいくつかの回に分けてあると、{same}")
        if learned_runs(problem):
            return LEARNED_TEXT.format(column=column)
        how = f"「{BY_ID[TOGETHER]['title']}」を空にしてください"
    elif not drafts_runs(problem):
        return None
    message = (
        f"{alike}るので、1 つのフォルダを 1 回の計算とみて、計算ごとにまとめて分"
        f"けます。1 件ずつ無作為に分けると、{same}フォルダが計算でなく、物の種類"
        f"などを表すなら、{how}。"
    )

    return message


def runs_text(problem: dict) -> Optional[str]:
    """
    何回目の記録かの列がある配列の, 分割の下書きのまとめ方を伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (場面や計算のフォルダを並べたデータでないもの)

    Returns
    ----------
    message: Optional[str]
        画面の文 (列が無いか, 下書きがその列でまとめなければ None. 列を種類の番号とし
        て使う式では, まとめないこと)
    """
    record = get_value(problem, "data.reading.runs")
    if record is None:
        return None
    column = record["column"]
    same = ("学習に使った件とほとんど同じ件で確かめることになり、値が実際より良く"
            "出ます。")
    if is_composed(problem):
        if written_split(problem) or takes_all_rows(
            problem, read_composed(problem)
        ):
            return None
        if learned_runs(problem):
            return LEARNED_TEXT.format(column=column)
        how, grouped = f"「{BY_ID[TOGETHER]['title']}」を空にしてください", (
            active_value(problem, TOGETHER) == column
        )
    else:
        how, grouped = (
            f"データの分析の段階で、分割を「{SPLIT_NAMES['random']}」にしてください"
        ), drafts_runs(problem)
    if record["count"] == 1:
        message = (
            f"列 {column} の値は 1 種類だけなので、全ての件を 1 回の記録とみて、件ご"
            f"とに無作為に分けます。{same}別の回の記録も入れると、回ごとに分けて確か"
            "められます。"
        )
        return message
    message = (
        f"列 {column} の値が同じ件を 1 回の記録とみて、回ごとにまとめて分けます。"
        f"1 件ずつ無作為に分けると、{same}この列が回を表さないなら、{how}。"
    ) if grouped else None

    return message


def conditions_text(problem: dict, frame: pd.DataFrame) -> Optional[str]:
    """
    条件の値から場を求める課題で, 時刻だけが違う件などをまとめて分けるように伝える文
    を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (求めたい配列に, 1 件の中身の配列を選んだもの)
    frame: pd.DataFrame
        データの表

    Returns
    ----------
    message: Optional[str]
        画面の文 (1 つを除いて同じ条件の件が並ばなければ None. まとめて分ける列を選ん
        であるか, 分け方がデータに書いてあれば空)
    """
    if active_value(problem, TOGETHER) or written_split(problem):
        return ""
    sets, traits = sets_drafted(problem), get_value(problem, "data.shapes")
    found = None if sets is None else repeated_conditions(frame, [
        traits[name]["column"] for name, _ in sets.inputs
    ])
    if found is None:
        return None
    even = found.count % 1 == 0
    message = (
        f"{found.column} などの条件が同じで、{found.moving} だけが違う件が、"
        f"{'' if even else '平均で '}{found.count:.{0 if even else 1}f} 件ずつあり"
        f"ます。1 件ずつ無作為に分けると、同じ条件の別の {found.moving} の件が学習"
        "用と検証用に分かれ、値が実際より良く出ます。初めての条件でも当たるかを確か"
        f"めるなら、「{BY_ID[TOGETHER]['title']}」で {found.column} を選んでくださ"
        "い。"
    )

    return message


def frames_text(problem: dict) -> Optional[str]:
    """
    1 回の計算の .npy を時刻ごとに分けた配列の, 分割の下書きに合う文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (時刻ごとに分けた配列を入れたもの)

    Returns
    ----------
    message: Optional[str]
        画面の文 (計算ごとか, 計算が 1 つで時刻の順に分けるなら, そう伝える
        ML-EDA の文で良いので None. 分割しない課題では空)
    """
    column = scene_column(problem)
    run, aim = next(iter(FRAME_WORDS)), "計算ごと" if column else "時刻の順"
    title = BY_ID[TOGETHER]["title"]
    if is_composed(problem):
        reading, chosen = read_composed(problem), active_value(
            problem, TOGETHER
        )
        if takes_all_rows(problem, reading):
            return ""
        written = run_column(
            used_rows(reading, used_data(problem, reading)),
            file_columns(problem), True
        ) if column and chosen in (None, column) else None
        if written_split(problem):
            where, how = "データに書いてある分け方で", ""
        elif (written or chosen) == column:
            learned = None if written else learned_runs(problem)
            return LEARNED_TEXT.format(column=learned) if learned else None
        elif written:
            where = f"前後の行を使う式なので、式に書いた回 (列 {written}) ごとに"
            how = f"式に「{run} ごと」と書いてください"
        else:
            where = "1 件ずつ無作為に" if chosen is None else (
                f"列 {chosen} の値ごとに"
            )
            how = (f"「{title}」を {run} にしてください" if column
                   else f"「{title}」を空にしてください")
    elif drafts_runs(problem):
        return None
    else:
        where, how = f"{aim}ではなく、件ごとに", (
            f"データの分析の段階で、分割を「{SPLIT_NAMES['group']}」にし、グルー"
            f"プの列に {run} を選んでください" if column else
            f"データの分析の段階で、分割を「{SPLIT_NAMES['time']}」にしてください"
        )
    message = (
        f"分割の下書きは、{where}分けます。同じ計算の隣の時刻どうしはよく似てい"
        "るので、学習用と検証用に分かれると、値が実際より良く出ます。"
    ) + (f"{aim}に分けるなら、{how}。" if how else "")

    return message


def together_text(frame: pd.DataFrame, column: str) -> Optional[str]:
    """
    まとめて分ける列の値の種類が, 確かめるのに向かないことを伝える文を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        データの表
    column: str
        まとめて分ける列

    Returns
    ----------
    message: Optional[str]
        画面の文 (列が無いか, 4 種類以上あって同じ値の件があれば None)
    """
    if column not in frame:
        return None
    count = frame[column].nunique()
    if count < 2:
        message: Optional[str] = (
            f"列「{column}」の値は 1 種類だけなので、まとめて分けられません。全ての"
            "件が学習用になり、初めてのデータで当たるかを確かめられません。別の列を"
            "選ぶか、空にしてください"
        )
    elif count == len(frame):
        message = (
            f"列「{column}」の値は 1 件ずつ違うので、まとめる件がありません。場所や"
            "動画のように、何件かで同じ値になる列を選んでください"
        )
    elif count < FEW_TOGETHER:
        # 1 種類は学習に使うので, 残りだけを確かめに使える
        kept = "1 種類だけ" if count == 2 else "1 種類か 2 種類"
        message = (
            f"列「{column}」の値は {count} 種類だけなので、確かめに使えるのは {kept}"
            "です。どれを使うかで値が大きく変わります。種類を増やせるなら、増やして"
            "ください"
        )
    else:
        message = None

    return message


def leaves_out_zeros(problem: dict, name: str) -> bool:
    """
    書いた式が, 画像の 0 の画素をもう除いているかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    name: str
        画像の, 式で使う名前

    Returns
    ----------
    left: bool
        0 より大きいか, 0 でないかを比べる式があれば True
    """
    texts = [active_value(problem, f"{PART}.compose.{field}") or ""
             for field in ("names", "terms")]
    left = re.search(rf"(?<!\w){re.escape(name)}\s*(?:>|!=)\s*0(?![.\d])",
                     "\n".join(texts)) is not None

    return left


def number_text(name: str) -> Optional[str]:
    """
    数の文字を, 同じ数なら同じになる文字にする関数

    Parameters
    ----------
    name: str
        値の文字

    Returns
    ----------
    text: Optional[str]
        小数の終わりの 0 を除いた, 半角の数字の文字 (1.0 は 1. 01 は番号
        かもしれないので 01 のまま). 数でなければ None
    """
    digits = "".join(str(int(letter)) if letter.isdecimal() else letter
                     for letter in name.strip())
    whole, _, rest = digits.partition(".")
    if not (whole.lstrip("+-") + rest).isdecimal():
        return None
    rest = rest.rstrip("0")
    text = f"{whole}.{rest}" if rest else whole

    return text


def matched_value(answer: Any, values: list[str]) -> Optional[str]:
    """
    当たりのクラスの答えと同じ値を, 目的の列の値から選ぶ関数

    学習のスクリプトの matched_name と同じ決まり (同じ文字が無ければ, 数と
    して同じもの (1 と 1.0, 全角の数字). 01 と 1 は, 値に 0 で始まる番号が
    無いときだけ同じ)

    Parameters
    ----------
    answer: Any
        当たりのクラスの答え
    values: list[str]
        目的の列の値 (class_values)

    Returns
    ----------
    value: Optional[str]
        選んだ値 (無いか, 1 つに決まらなければ None)
    """
    name = label_text(answer)
    if name in values:
        return name
    number = number_text(name)
    texts = [number]
    if number is not None and not any(
        value[:1] == "0" and value[1:2].isdigit() for value in values
    ):
        texts.append(number.lstrip("0") or "0")
    for text in texts:
        found = {value for value in values if text is not None
                 and number_text(value) == text}
        if len(found) == 1:
            return found.pop()

    return None


def number_or_text(text: str) -> Any:
    """
    文字列を, 数として読めれば数に, 読めなければそのまま返す関数 (ML-Dashboard
    が, 問題の答えと評価の表のクラスをそろえるのに使う)

    Parameters
    ----------
    text: str
        文字列

    Returns
    ----------
    value: Any
        数か文字列
    """
    # 1 と 1.0 を同じ値として比べるため
    try:
        value: Any = float(text)
    except ValueError:
        value = text

    return value


def horizon_findings(problem: dict, profiled: dict) -> list[dict]:
    """
    何期先がデータの期間に比べて長すぎないかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    profiled: dict
        ML-EDA の profile の結果

    Returns
    ----------
    found: list[dict]
        確認 (warning)
    """
    # データの間隔で数えた期の数 (予測の 1 期と間隔が違えば目安だけ)
    found: list[dict] = []
    series = profiled.get("timeseries") or {}
    horizon = active_value(problem, f"{PART}.horizon")
    interval = series.get("interval_seconds")
    if not (horizon and interval and series.get("start")
            and series.get("end")):
        return found
    span = (pd.Timestamp(series["end"]) - pd.Timestamp(series["start"])
            ).total_seconds()
    periods = span / interval + 1
    if horizon * 10 > periods:
        found.append(finding(
            "warning", f"{PART}.horizon",
            f"データは {interval / 86400:g} 日間隔で {periods:,.0f} 期分です。"
            f"{horizon} 期先の予測を確かめるには短めです (先の長さの "
            "10 倍ほどあるとよい。予測の 1 期とデータの間隔が違えば目安)"
        ))

    return found


def amount_values(frame: pd.DataFrame, value: Any) -> pd.Series:
    """
    損得の値を, 行ごとの数の並びにする関数

    Parameters
    ----------
    frame: pd.DataFrame
        データの表
    value: Any
        数か列の名前

    Returns
    ----------
    values: pd.Series
        行ごとの値 (列の値の欠損は欠損のまま)
    """
    # 列の名前なら列の値, 数なら全ての行に同じ値
    if isinstance(value, str):
        values = pd.to_numeric(frame[value], errors="coerce")
    else:
        values = pd.Series(float(value), index=frame.index)

    return values


def acted(column: pd.Series) -> pd.Series:
    """
    行動したかの列を真偽値にする関数

    Parameters
    ----------
    column: pd.Series
        列 (真偽値, 数, yes や true の文字)

    Returns
    ----------
    flags: pd.Series
        行動したか (読めない値と欠損は欠損)
    """
    # 数は 0 より大きいか, 文字は決まった言葉 (読めない文字は欠損)
    if pd.api.types.is_bool_dtype(column):
        flags = column.astype("boolean")
        return flags
    if pd.api.types.is_numeric_dtype(column):
        flags = (column > 0).astype("boolean").where(column.notna())
        return flags
    text = column.astype(str).str.strip().str.lower()
    yes = text.isin(["yes", "y", "true", "1", "はい", "済"])
    no = text.isin(["no", "n", "false", "0", "いいえ", "未"])
    flags = yes.astype("boolean").where(yes | no)

    return flags


def baseline_values(
    frame: pd.DataFrame, current: dict, target: str, series: list[str],
    time: str, interval: float
) -> pd.Series:
    """
    今のやり方の決まりから, 行ごとの今のやり方の量を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        データの表
    current: dict
        今のやり方 (lag, mean, column)
    target: str
        目的の列
    series: list[str]
        系列を分ける列
    time: str
        時刻の列
    interval: float
        時刻の間隔 (秒. 1 期)

    Returns
    ----------
    values: pd.Series
        今のやり方の量 (前の期の値が無い行は欠損)
    """
    # 列はそのまま. k 期前と平均は ML-EDA の時刻でずらす手順と同じ扱い
    # (休みで日が飛んでも暦の k 期前)
    if current["type"] == "column":
        values = pd.to_numeric(frame[current["column"]], errors="coerce")
        return values
    eda = import_eda()
    k = int(current["periods"])
    params = {"columns": [target], "by": series, "time": time,
              "freq": f"{int(interval)}s", "match": "exact"}
    if current["type"] == "lag":
        params["lags"] = [k]
        name = f"{target}_lag{k}"
    else:
        params.update(lags=[], windows=[k])
        name = f"{target}_mean{k}"
    shifted = eda.recipe.apply_lag(frame, params, {})
    values = pd.to_numeric(shifted[name], errors="coerce")

    return values


def baseline_result(problem: dict, data: Any) -> Optional[dict]:
    """
    データの上で, 今のやり方の実際の損を問題の設定の損得で求める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data

    Returns
    ----------
    result: Optional[dict]
        total, rows, days, per_30_days, sentence か, 求められない理由
        (reason だけ). 今のやり方を書いていなければ None
    """
    # 行ごとの部品と, 損得の値での損
    parts = loss_parts(problem, data)
    if parts is None or "reason" in parts:
        return parts
    decision = active_value(problem, "action.decision") or {}
    try:
        values = parts_loss(parts, decision)
    except (KeyError, ValueError, TypeError) as error:
        return {"reason": f"今のやり方の損を求められません: {error}"}
    if values.empty:
        return {"reason": "今のやり方の損を求められる行がありません。"}

    # 期間と 30 日あたり
    total = float(values.sum())
    days = period_days(parts, values.index)
    per_30 = total / days * 30 if days is not None and days >= 1 else None
    period = f"{days:,.0f} 日で" if days is not None else "データの全てで"
    sentence = (f"今のやり方の損は {period} {total:,.0f}"
                + (f" (30 日あたり {per_30:,.0f})" if per_30 is not None
                   else "")
                + f". {len(values):,} 行で求めた")
    result = {"total": total, "rows": int(len(values)), "days": days,
              "per_30_days": per_30, "sentence": sentence}

    return result


def loss_parts(problem: dict, data: Any) -> Optional[dict]:
    """
    今のやり方の損を損得の値から求めるための, 行ごとの部品を作る関数

    量は足りない量と余る量, 振り分けは回したかと当たりか. 損得の値を
    変えても部品は同じなので, 値ごとに求め直さずに済む

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data

    Returns
    ----------
    parts: Optional[dict]
        kind, frame, time, interval と, 量は short と excess, 振り分けは
        flagged と hit (部品の揃う行だけ) か, 求められない理由 (reason
        だけ). 今のやり方を書いていなければ None
    """
    # 目的の列, 行動, 今のやり方が揃うこと
    current = active_value(problem, "action.current")
    if not current:
        return None
    decision = active_value(problem, "action.decision") or {}
    kind = decision.get("type")
    target = active_value(problem, f"{PART}.target.column")
    frame = data.frame
    time = active_value(problem, f"{PART}.time_column") or data.roles.get(
        "time"
    )
    interval = get_value(problem, "data.interval_seconds") or interval_of(
        data, time
    )
    positive = active_value(problem, f"{PART}.positive")
    reason = None
    if not target or target not in frame.columns:
        reason = "目的変数がデータに無いので、今のやり方の損は求めません。"
    elif kind == "none":
        # 損得を聞かない課題では, 損には触れない
        reason = (
            "今のやり方は、学習の結果と比べる相手に使います。"
            if skips_payoff(problem) else
            "意思決定しないので、今のやり方の損は求めません (学習の結果と"
            "比べる相手には使います)。"
        )
    elif kind == "select":
        reason = ("対象を選ぶ行動は行動した行の結果が行動の後の値なので、"
                  "今のやり方の得は求めません (試して確かめます)。")
    elif current["type"] != "column" and (
        not time or time not in frame.columns or not interval
    ):
        reason = ("k 期前と平均は時刻の列で数えるので、時刻の列が必要です "
                  "(無ければ今のやり方の値の列で書いてください)。")
    elif current["type"] == "column" and current.get("column") not in (
        frame.columns
    ):
        reason = f"今のやり方の列 {current.get('column')} がデータにありません。"
    elif kind == "triage" and positive is None:
        reason = ("振り分けの当たりのクラスが決まっていないので、今のやり方の"
                  "損は求めません。")
    elif kind not in ("quantity", "triage"):
        reason = "今のやり方の損を求められる行がありません。"
    if reason:
        return {"reason": reason}

    # 量: 足りない量と余る量
    parts: dict = {"kind": kind, "frame": frame, "time": time,
                   "interval": interval}
    y = pd.to_numeric(frame[target], errors="coerce")
    try:
        if kind == "quantity":
            series = [name for name in active_value(
                problem, f"{PART}.series_by"
            ) or [] if name in frame.columns]
            placed = baseline_values(frame, current, target, series,
                                     str(time), float(interval or 0))
            keep = placed.notna() & y.notna()
            parts["short"] = np.maximum(y - placed, 0)[keep]
            parts["excess"] = np.maximum(placed - y, 0)[keep]
            return parts

        # 振り分け: 回したかの列と, 当たりか (読めない値は除く). 当たりの
        # クラスが値に無いと, 当たりが 0 行の損になるので求めない
        flags = acted(frame[current["column"]])
        value = matched_value(positive, class_values(frame[target]))
        if value is None:
            return {"reason": f"当たりのクラス {positive} が目的変数 {target} "
                              "の値に無いので、今のやり方の損は求めません。"}
        hit = frame[target].map(label_text) == value
        keep = (flags.notna() & frame[target].notna()).astype(bool)
        parts["flagged"] = flags.fillna(False).astype(bool)[keep]
        parts["hit"] = hit[keep]
    except (KeyError, ValueError, TypeError) as error:
        return {"reason": f"今のやり方の損を求められません: {error}"}

    return parts


def parts_loss(
    parts: dict, decision: dict, plan: str = "current"
) -> pd.Series:
    """
    行ごとの部品と損得の値から, 行ごとの損を求める関数

    Parameters
    ----------
    parts: dict
        loss_parts の部品
    decision: dict
        意思決定の型と損得
    plan: str = "current"
        今のやり方 (current) か, 振り分けで全てを回す (all) か, どれも
        回さない (none) か

    Returns
    ----------
    values: pd.Series
        行ごとの損 (損得の値が欠けた行は除く)
    """
    # 量: 足りない損と余る損
    frame = parts["frame"]
    if parts["kind"] == "quantity":
        index = parts["short"].index
        under = amount_values(frame, decision["under_cost"]).loc[index]
        over = amount_values(frame, decision["over_cost"]).loc[index]
        keep = under.notna() & over.notna()
        loss = under * parts["short"] + over * parts["excess"]
        values = loss[keep]
        return values

    # 振り分け: 当たりの見逃しと外れの空振り
    hit = parts["hit"]
    flagged = {"current": parts["flagged"], "all": hit | True,
               "none": hit & False}[plan]
    miss = amount_values(frame, decision["miss_cost"]).loc[hit.index]
    alarm = amount_values(frame, decision["false_alarm_cost"]).loc[hit.index]
    keep = miss.notna() & alarm.notna()
    loss = miss * (~flagged & hit) + alarm * (flagged & ~hit)
    values = loss[keep]

    return values


def period_days(parts: dict, index: pd.Index) -> Optional[float]:
    """
    損を求めた行の期間を日数で求める関数

    Parameters
    ----------
    parts: dict
        loss_parts の部品
    index: pd.Index
        損を求めた行

    Returns
    ----------
    days: Optional[float]
        時刻の範囲に間隔 1 つ分を足した日数 (時刻の列が無ければ None)
    """
    # 時刻の列があれば, 間隔 1 つ分を足した日数
    frame, time = parts["frame"], parts["time"]
    if not time or time not in frame.columns:
        return None
    times = pd.to_datetime(frame.loc[index, time], errors="coerce")
    if not times.notna().any():
        return None
    span = (times.max() - times.min()).total_seconds() + (
        parts["interval"] or 0
    )
    days = span / 86400

    return days


def inspect_data(problem: dict) -> Optional[dict]:
    """
    入れたデータを読み直して分析し, 概要, 答えの候補, 確認を返す関数

    結果の key に, どの問題の設定とデータから求めたかのハッシュ値 (inspect_key)
    を入れる (キャッシュした結果が今のものかを確かめられるように)

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    result: Optional[dict]
        analyze_data の結果に key を足したもの (データを入れていなければ
        None)
    """
    # 分析と, 求めた元のハッシュ値
    require_single(upgrade_problem(problem), "データの候補")
    result = analyze_data(problem)
    if result is not None:
        result["key"] = inspect_key(problem)

    return result


def inspect_key(problem: dict) -> str:
    """
    inspect_data の結果が, どの問題の設定とデータから求めたかのハッシュ値を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    key: str
        答え (作った時刻と直した時刻, プロジェクトの記録, 元の場所, テーマ
        の写しを除く), データの場所と大きさと更新の時刻 (data_stat),
        ML-EDA が入っているか, から作った 16 進の文字
    """
    # 分析に関わらない値を除いた答えと, データのファイルの値
    upgraded = upgrade_problem(problem)
    require_single(upgraded, "データの候補")
    answers = {key: value for key, value in upgraded.items()
               if key not in ("created_at", "updated_at", "project",
                              "origin", "theme")}
    source = data_location(upgraded)
    stat = data_stat(Path(source)) if source else None
    eda = importlib.util.find_spec("ml_eda") is not None
    text = json.dumps([answers, source, stat, eda], sort_keys=True,
                      default=str, ensure_ascii=False)
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return key


def data_stat(location: Path) -> Optional[list]:
    """
    データのファイルかディレクトリの, 大きさと更新の時刻の目印を返す関数

    Parameters
    ----------
    location: Path
        データの場所

    Returns
    ----------
    stat: Optional[list]
        ファイルなら [大きさ, 更新の時刻 (ナノ秒)]. ディレクトリなら中の
        ファイルの [相対パス, 大きさ, 更新の時刻] の並び (ディレクトリごとに
        名前の順にたどり, STAT_FILES まで) と, 最後にファイルの数
        (STAT_FILES を超えたら STAT_FILES + 1 で打ち切り). 無ければ None
    """
    # ファイルはその値 (見た後に消えたら無い扱い)
    if not location.is_dir():
        try:
            found = location.stat()
        except OSError:
            return None
        stat: list = [found.st_size, found.st_mtime_ns]
        return stat

    # ディレクトリは中のファイルの値 (多ければ STAT_FILES で打ち切り)
    stat = []
    pending = [location]
    while pending and len(stat) <= STAT_FILES:
        files, folders = directory_entries(pending.pop(),
                                           STAT_FILES - len(stat))
        stat += [[Path(entry.path).relative_to(location).as_posix(), size,
                  time] for entry, size, time in files]
        pending += reversed(folders)
    stat = stat[:STAT_FILES] + [min(len(stat), STAT_FILES + 1)]

    return stat


def directory_entries(folder: Path, limit: int) -> tuple[list, list]:
    """
    ディレクトリの直下のファイルの大きさと更新の時刻と, 直下のディレクトリ
    を名前の順に返す関数

    Parameters
    ----------
    folder: Path
        ディレクトリ
    limit: int
        大きさと時刻を見るファイルの数の上限 (超えたら 1 つ多く見て止める)

    Returns
    ----------
    files: list
        ファイルの (os.DirEntry, 大きさ, 更新の時刻 (ナノ秒)) の並び
        (limit + 1 件まで)
    folders: list
        ディレクトリの Path の並び (リンクのディレクトリはたどらない.
        ファイルが上限を超えたら, そこまで)
    """
    # 名前は全て読んで並べ, 大きさと時刻は上限まで見る (たどる間に消えた
    # ディレクトリとファイルは飛ばす)
    files: list = []
    folders: list = []
    try:
        with os.scandir(folder) as found:
            entries = sorted(found, key=attrgetter("name"))
    except OSError:
        return files, folders
    for entry in entries:
        if len(files) > limit:
            break
        try:
            if entry.is_dir(follow_symlinks=False):
                folders.append(Path(entry.path))
            elif entry.is_file():
                info = entry.stat()
                files.append((entry, info.st_size, info.st_mtime_ns))
        except OSError:
            continue

    return files, folders


def talk_findings(problem: dict, data: Any) -> list[dict]:
    """
    会話として学ぶ列の, 使えない行の数と理由を伝える確認を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    data: Any
        ML-EDA の Data (会話の列は, 文字のまま読んだもの)

    Returns
    ----------
    found: list[dict]
        確認 (全ての行をそのまま使えるか, 会話の列を使わなければ空). 1 行も使
        えなければ error, 半分以上を使えなければ warning, ほかは info
    """
    fronts = {column: front
              for column, front in talking_fronts(problem).items()
              if {column, front or column} <= set(data.frame)}
    if not fronts:
        return []
    columns = [column for column in talking_columns(problem)
               if column in (*fronts, *fronts.values())]
    frame = data.frame[columns].dropna()
    tools = importlib.import_module("ml_eda.conversations")
    _, lost, changed = read_talks(tools, {
        column: list(frame[column]) if front is None else [
            joined_talk(tools, *pair)
            for pair in zip(frame[front], frame[column])
        ] for column, front in fronts.items()
    })
    text = counted_text(len(frame), lost, changed)
    if not text:
        return []
    listed = "、".join(columns)
    level, advice = "info", ""
    if len(lost) == len(frame):
        level, advice = "error", "学習に使える会話がありません。" + (
            talk_advice(tools, frame, fronts)
            or "1 行に 1 つの会話を、role (user か assistant) と content の並び"
            "で入れた列を選んでください。1 つの文が入った列なら、「会話」でなく"
            "「文」の行に書きます。"
        )
    elif 2 * len(lost) >= len(frame):
        level, advice = "warning", "半分以上の会話を学習に使えません。" + (
            talk_advice(tools, frame, fronts)
            or "理由を見て、データを直してください。"
        )
    first = "" if not lost else (
        "使わない初めの行は、データの "
        f"{data.frame.index.get_loc(frame.index[min(lost)]) + 1:,} 行目です。"
    )
    found = [finding(level, f"{PART}.compose.names",
                     f"会話の列 {listed}: {text}{first}{advice}")]

    return found


def talk_advice(tools: Any, frame: pd.DataFrame, fronts: dict) -> str:
    """
    会話の列のほとんどを使えないときの, 式の行の直し方を返す関数

    Parameters
    ----------
    tools: Any
        ml_eda.conversations
    frame: pd.DataFrame
        会話の列の表
    fronts: dict
        会話を学ぶ列の名前から, その前に付ける列の名前 (talking_fronts の値)

    Returns
    ----------
    advice: str
        画面の文 (列の使い方が理由でなければ空)
    """
    for column, front in fronts.items():
        values = frame[column]
        if front is None and speaks_at(tools, values, 0, "assistant"):
            return (
                f"列 {column} の会話は、assistant の発言から始まっています。そ"
                "の前の発言が別の列にあるなら、「会話 prompt に続けて "
                f"{column}」のように、2 つの列をつないで書いてください。"
            )
        if front is None and speaks_at(tools, values, -1, "user"):
            return (
                f"列 {column} の会話は、user の発言で終わっています。その答え"
                f"が別の列にあるなら、「会話 {column} に続けて answer」のように"
                "、2 つの列をつないで書いてください。"
            )
        if front is not None and speaks_at(tools, values, 0, "user"):
            return (
                f"列 {column} の会話は、user の発言から始まっています。会話の全"
                f"体が入っているなら、{front} をつながずに「会話 {column}」と書"
                "いてください。"
            )

    return ""


def sentence_columns(problem: dict) -> list[str]:
    """
    書いた式で, 文として使う列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: list[str]
        「文」の行で使う列 (「会話」の行で使う列は除く. 並びが入っていてよい
        ため)
    """
    talks = talking_columns(problem)
    names = [name for name in written_columns(problem) if name not in talks]

    return names


def nested_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """
    1 つのセルに発言などの並びが入った列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        読んだ表
    columns: list[str]
        見る列の名前 (文として学ぶ列)

    Returns
    ----------
    nested: list[str]
        列の名前
    """
    nested = [column for column in columns
              if column in frame and any(map(is_nested, frame[column]))]

    return nested


def unwritten_result(problem: dict, source: str) -> Optional[dict]:
    """
    読めなかった理由が, 文字のまま読めない並びの列なら, それを伝える分析の結
    果を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    source: str
        データの場所

    Returns
    ----------
    result: Optional[dict]
        nested_result の値 (文か会話として学ぶ列が無いか, ほかの理由で読めな
        ければ None)
    """
    written = written_columns(problem)
    if not written:
        return None
    try:
        data, _ = read_data(source, get_value(problem, "data.loader"),
                            dict(reading_options(problem) or {}), None)
    except (ValueError, OSError, ImportError):
        return None

    # 会話の行の列は, 会話の並びなら直す所が無い
    talks, spoken = talking_columns(problem), import_eda().is_conversation
    nested = [column for column in nested_columns(data.frame, written)
              if column not in talks
              or not any(map(spoken, data.frame[column]))]
    result = nested_result(problem, data.frame, nested) if nested else None

    return result


def nested_result(problem: dict, frame: pd.DataFrame, columns: list) -> dict:
    """
    並びが入った列を文として学べないことを伝える, 分析の結果を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    frame: pd.DataFrame
        読んだ表
    columns: list
        並びの入った列の名前

    Returns
    ----------
    result: dict
        analyze_data の結果 (直す所だけ)
    """
    eda, listed = import_eda(), "、".join(columns)
    talks = [f"「会話 {name}」" for name, column in data_columns(
        problem
    ).items() if column in columns and any(
        map(eda.is_conversation, frame[column])
    )]
    message = (
        f"列 {listed} には、1 行に 1 つの文でなく、会話 (発言の並び) が入ってい"
        "ます。「文」の行では、かっこや引用符まで文として学びます。行を"
        f"{'、'.join(talks)}に替えると、会話のまま学べます。"
    ) if talks else (
        f"列 {listed} には、1 行に 1 つの文でも会話でもない並びが入っています。"
        "このままでは、かっこや引用符まで文として学びます。文の列か、role (user "
        "か assistant) と content の並びで会話を入れた列に直した表を、入れ直し"
        "てください。"
    )
    result = {"overview": None, "suggestions": [], "findings": [
        finding("error", f"{PART}.compose.names", message)
    ]}

    return result


def analyze_data(problem: dict) -> Optional[dict]:
    """
    入れたデータを読み直して分析し, 概要, 答えの候補, 確認を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    result: Optional[dict]
        overview (行, 列, 種類, 時刻の範囲と間隔, 見本で分析したか),
        suggestions, findings と, 表のデータを読めたときは baseline (データ
        で求めた今のやり方の損. baseline_result の値). データを入れて
        いなければ None
    """
    # 機械学習を使い, データを入れた場合だけ (バージョン 1 は先にバージョン 2 へ移行).
    # 文字でない場所は読まずに確認のエラーで返す
    problem = upgrade_problem(problem)
    messages = [(key, location_message(problem, key))
                for key in ("data", "data.source", "data.origin")]
    errors = [finding("error", key, message)
              for key, message in messages if message is not None]
    if errors:
        result = {"overview": None, "suggestions": [], "findings": errors}
        return result
    source = data_location(problem)
    if not source:
        return None
    if get_value(problem, "data.loader") == ITEMS_LOADER:
        result = items_overview(problem, source)
        return result
    try:
        eda = import_eda()
        data, note = read_data(
            source, get_value(problem, "data.loader"),
            dict(loading_options(problem) or {}),
            active_value(problem, f"{PART}.time_column")
        )
        target = active_value(problem, f"{PART}.target.column")
        columns = [str(name) for name in data.frame.columns]
        profiled = eda.profile(
            data, target=target if target in columns else None
        )
    except Exception as error:
        # 発言の並びの列が理由なら, 読み方でなく表の作り方で直す
        nested = unwritten_result(problem, source)
        if nested is not None:
            return nested

        # ML-EDA が無いだけなら, 入れれば消えることも
        message = f"データを読めません: {open_reason(error, Path(source))}"
        if importlib.util.find_spec("ml_eda") is None:
            message = (message.removesuffix("。")
                       + "。ML-EDA を入れると、この直すところは消えます")
        result = {"overview": None, "suggestions": [], "findings": [
            finding("error", "data.source", message)
        ]}
        return result

    # 文の行に書いた, 発言の並びの列
    nested = nested_columns(data.frame, sentence_columns(problem))
    if nested:
        return nested_result(problem, data.frame, nested)

    # 概要, 候補, 確認
    series = profiled.get("timeseries") or {}
    summary = profiled["overview"]
    width = summary.get("columns")
    if width is not None:
        width -= len(added_columns(problem, data))
    overview = {
        "rows": summary.get("rows"), "columns": width,
        "kind": summary.get("kind"), "sampled": summary.get("sampled"),
        "sample_rows": summary.get("sample_rows"),
        "start": series.get("start"), "end": series.get("end"),
        "interval_seconds": series.get("interval_seconds"),
    }
    suggestions = suggestions_of(problem, profiled, data)
    findings = data_findings(problem, profiled, data, note, suggestions)
    findings += talk_findings(problem, data)

    # 今のやり方の損 (指標の単位がお金か, まだ書いていなければ, 指標の
    # 今の値の候補にも. 指標を聞かない課題では損を求めないので,
    # 候補も出ない)
    baseline = baseline_result(problem, data)
    if baseline is not None and "reason" in baseline:
        findings.append(finding("info", "action.current",
                                baseline["reason"]))
    elif baseline is not None:
        findings.append(finding("info", "action.current",
                                baseline["sentence"]))
        unit = str(active_value(problem, "issue.kpi.unit") or "")
        if not unit or "円" in unit:
            monthly = baseline["per_30_days"] is not None
            value = baseline["per_30_days"] if monthly else baseline["total"]
            suggestions.append(suggestion(
                "issue.kpi.current", [f"{value:.0f}"],
                "今のやり方の損をデータで求めた値 ("
                + ("30 日あたり" if monthly else "データの全て")
                + "。指標が同じ定義で、単位が合う場合に)"
            ))
    result = {
        "overview": overview, "suggestions": suggestions,
        "findings": findings, "baseline": baseline,
    }

    return result
