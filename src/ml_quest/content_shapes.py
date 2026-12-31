# 入れたデータの 1 件の形. 役割「式で組み立てる」の式で, データを見れば分かる数
# を書かなくてよいように, データを入れたときに問題の設定の data.shapes に残す.
# 画像の一覧の表は件数が多いと読むのに時間がかかるので, 式を直すたびには読まない
import copy
import importlib
import keyword
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Container, Iterable, Mapping, Optional

import pandas as pd

from ml_quest.array_actions import (
    RUN_HEADS, is_counter, is_run, words_of
)
from ml_quest.compose_names import (
    ACTION, CONTENT_NAMES, EDGE_COUNT, FRAME_WORDS, LINK_NAMES, NODE_COUNT,
    OWNER, SOURCE_END, STACKED_PLACE, STATE, TARGET_END, TARGET_NAME,
    plain_name, usable_name
)
from ml_quest.given_split import column_split, part_sizes
from ml_quest.place_kinds import (
    main_integers, point_integers, read_items, target_integers
)

# 1 件の形の軸を持つ, ML-EDA の表の列 (並びは, 学習のコードに届く軸の順)
SIZE_COLUMNS = {
    "image": ("channels", "height", "width"), "audio": ("channels", "frames"),
    "pointcloud": ("points",),
}

# フォルダの名前がクラスの列になる種類
CLASSED_KINDS = (*SIZE_COLUMNS, "array")

# ML-EDA が画像のファイルから読んで表に足す, 式では使わない列
HEADER_COLUMNS = (*SIZE_COLUMNS["image"], "mode", "format")

# いくつもの配列を 1 つにまとめるファイルと, 1 件ずつのファイルのフォルダの, ML-EDA の
# 記録での呼び方
PACKED, FOLDERED = ".npz", "folder"

# 列に無い, 決まった大きさの軸 (点群の 1 点は x, y, z)
FIXED_SIZES = {"pointcloud": (3,)}

# 時刻ごとの並びが通し番号かを見るときに, 値を読む件の数
CHECKED_ITEMS = 3

# 複素数の配列の, ML-EDA の配列の説明の dtype の値 (実数の配列の説明には
# dtype が無い)
COMPLEX_DTYPE = "complex64"

# 写真や音のフォルダに置く表の名前と, 1 行がどのファイルのものかの列
BESIDE_TABLE, FILE_COLUMN = "metadata.csv", "file_name"

# ファイルの名前の中の数. 小数点でつながった数字は 1 つの数とみなす (0.25 は 0.5 よ
# り前)
NAME_NUMBER = re.compile(r"\d+(?:\.\d+)?")

# 日時かもしれない数の書き方. 欠けた値のある表では, 数字だけの日時の後に .0 が付く
DIGITS = r"\d+(?:\.0+)?"

# 値の大きさが件ごとに大きく違う正解とみなす条件. 大きい方の 1 割の件が 2 乗の合
# 計に占める割合の下限, 真ん中の件の, 大きい方から 1 割の所の件に対する比の下限,
# 小さい方から 1 割の所の件の, 真ん中の件に対する比の下限, 件数の下限. 比が小さい
# のは 0 に近い件の多い正解で (まれにだけ起きる出来事など), 件ごとの大きさで割る
# と, 大きい件が合わなくなる. 測った課題のうち, 割ると件ごとの誤差も全体の誤差も
# 小さくなったものだけが当てはまる値にしている
VARIED_SHARE, VARIED_MIDDLE, VARIED_LOW, VARIED_COUNT = 0.6, 0.1, 0.2, 20

# グラフの頂点か辺の文字の列を, 番号にして使える種類の数の上限と, 1 枚を 1 行に
# した表のうち, ML-EDA が数えて作る列 (どちらも ML-EDA の書き出しと同じ. 食い違
# いはテストで確かめる)
MAX_KINDS = 50
COUNTED_COLUMNS = (OWNER, NODE_COUNT, EDGE_COUNT, "network")

# 画像と音声と点群のクラスの名前が入る, ML-EDA の列. 分けて入れたフォルダの名前か,
# 一緒に置いた表のラベルの列から作る
CLASS_COLUMN = "label"

# 数値の配列の表のうち, ML-EDA が配列から作る列. target で始まる列は, 正解の配列
# があるときだけ作る (ML-EDA の読み込みと同じ. 食い違いはテストで確かめる)
ARRAY_COLUMNS = ("path", "min", "max", "mean", TARGET_NAME, "target_min",
                 "target_max", "target_mean")


def content_shapes(
    data: Any, splits: Mapping[str, str], record: Optional[dict] = None
) -> Optional[dict[str, dict]]:
    """
    読んだデータの, 式で使う名前ごとの 1 件の形を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    splits: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前 (ML-EDA の GIVEN_SPLITS)
    record: Optional[dict] = None
        ロボットの実演の記録 (demonstration_record の結果)

    Returns
    ----------
    shapes: Optional[dict[str, dict]]
        式で使う名前から, shape (1 件の形), uneven (件ごとに違うときだけ. 多い
        順に 2 つまでの形), complex (複素数なら True), padded (長さの違う件の後ろ
        を埋めてそろえた配列なら padded_side の結果), varied (正解の配列の値の大
        きさが件ごとに大きく違えば True), integers (正解の配列が 0 から始まる整数だ
        けなら target_integers の結果. 点ごとの値では point_integers の結果), along
        (点群の 1 点ずつの値なら points. 点の数は, そろえる前の, 最も多い件のもの),
        value_shape (1 点の値が行列なら, 並べる前の形), whole (組にした配列が全て
        ある件だけの形なら, 欠けることのある配列の列), folder (組の片方として読
        んだ画像か音声なら, そのフォルダの名前), origin (入力と正解の組として読ん
        だ配列の, side_names の名前). 画像や音声や配列と組にしたものでは,
        さらに material (データセットの中の名前), column (場所を持つ列), lacking
        (相手の無い件があれば True), few (2 種類以上の配列を集めた 1 件の, 半分よ
        り少ない件にしか無い種類なら few_items の結果). 組にしたのが画像か音声なら
        kind (種類) と, 件の側とそろえる手順があれば steps. 件と種類の違う相手なら,
        さらに main_kind (件の種類) と, 音声では rate (一番多い周波数) と, 周波数の
        違う件があれば rates (その件の数) と, 点群では cloud_marks の値, 長さがほとん
        どそろわない音声では sound_marks の値. 件と種類の違う相手は, 形が件ごとに違
        っても, レシピの下書きが 1 つの形にそろえるので, uneven のほかに, 最も多い形
        を shape に入れる. 一緒に置いた表の列では,
        beside (True), column (列の名前), 値の無い件があれば lacking, 数を文字
        として読んだ列なら cast (数の型の名前), 数でない文字の列なら text
        (True. 種類ごとの番号を付けるなら, column_kinds が kinds と names に替え
        る), 半分より少ない件にしか無ければ few (few_values の結果), 件の番号に見
        えれば serial (True), 1 つの .npy に並べた時刻ごとに分けて付けた列なら
        framed (True). 表でなく配列のファイルに入っていた 1 件に 1 つの値なら, さ
        らに packed (.npz なら True, フォルダなら STACKED_PLACE), 種類の名前が列
        の名前と違えば origin. 値が同じ件の中でファイルの名前の順が時刻の順に
        見えなければ jumps (mark_jumps の記録). 長さの違う配列をそろえたときの, 元
        の長さの列では lengths (そろえた配列の元の名前の並び). カメラのあるロボット
        の実演の記録では recorded_traits の記録. 形の分からないものは空の辞書. グ
        ラフでは graph_traits の記録. 表と文では None (表の列はどれも 1 つの値, 文の長さは
        語彙の手順で決まる)
    """
    if data.kind == "graph":
        shapes = graph_traits(data, splits)
        return shapes
    if record and record["cameras"]:
        shapes = recorded_traits(data, record)
        return shapes
    source, name = data.source or {}, CONTENT_NAMES.get(data.kind)
    shapes: dict[str, dict] = {}
    if data.kind == "array":
        sides = source.get("arrays") or {}
        for label, side in ((name, sides.get("input")),
                            (TARGET_NAME, sides.get("target"))):
            if side:
                shapes[label] = array_trait(side)
        # 入力と正解の, フォルダかファイルに書いてあった名前も残す
        for label, origin in zip((name, TARGET_NAME), side_names(source)):
            if origin and label in shapes:
                shapes[label]["origin"] = origin
        if TARGET_NAME in shapes:
            integers = target_integers(data, shapes[TARGET_NAME])
            shapes[TARGET_NAME] |= {
                **({"varied": True} if is_varied(data.frame) else {}),
                **({"integers": integers} if integers else {})
            }
    elif data.kind in SIZE_COLUMNS:
        shapes[name] = table_trait(data.kind, data.frame)

    # 画像や音声の 1 件ごとに組にした, 配列と画像と音声
    files = source.get("paired_files") or []
    if files and files[0].get("main"):
        shapes[name]["folder"] = files[0]["main"]
    paired = [*(source.get("paired_arrays") or []), *files]
    partial = [item["column"] for item in paired
               if item.get("missing") or item.get("unreadable")]
    for item in paired:
        shapes[usable_name(item["name"], shapes)] = {
            **array_trait(item), "material": item["name"],
            "column": item["column"],
            **({"lacking": True} if item["column"] in partial else {}),
            **({"few": few_items(item)} if few_items(item) else {}),
            **({"kind": item["kind"]} if item.get("kind") else {}),
            **{key: copy.deepcopy(item[key]) for key in (
                "shape", "main_kind", "rate", "rates"
            ) if item.get("main_kind") and item.get(key)},
            **({"steps": copy.deepcopy(item["steps"])}
               if item.get("steps") else {}), **cloud_marks(item),
            **sound_marks(item)
        }

        # 灰色とカラーの混ざる相手には, 3 つの色にそろえる手順がもう付いている
        if item.get("main_kind") and {"op": "rgb"} in item.get("steps", []):
            shapes[next(reversed(shapes))]["shape"][0] = 3

    # 点ごとの値が整数だけなら, 点ごとの種類の番号かもしれない
    for held in shapes.values():
        integers = point_integers(data, held) if "along" in held else None
        if integers:
            held["integers"] = integers

    # 撮影のフォルダには, 小さくした写真など, カメラの位置の無い画像も並ぶ. 組の
    # 相手の無い件を除くと形がそろうなら, その形を残す. 式で使わない相手の無い件ま
    # で除かないように, 見る列は, そろう所まで 1 つずつ足す
    for count in range(1, len(partial) + 1):
        if "uneven" not in shapes.get(name, {}):
            break
        trait = table_trait(
            data.kind, data.frame.dropna(subset=partial[:count])
        )
        if "shape" in trait:
            shapes[name] = {**trait, "whole": partial[:count]}
    if shapes:
        placed = (source.get("metadata") or {}).get("columns") or []
        beside = beside_traits(data.frame, shapes, [
            column for column in placed
            if column not in {item["column"] for item in paired}
        ])
        shapes |= {name: {**trait, **rare_marks(data.frame[trait["column"]])}
                   for name, trait in beside.items()}
        table = Path(source.get("root") or "") / BESIDE_TABLE
        if placed and table.is_file():
            # 表の文字コードは決まっていない (Windows の Excel で保存した表は cp932)
            # ので, ML-EDA が値を読んだときと同じ関数で読む
            media = importlib.import_module("ml_eda.media")
            mark_jumps(shapes, data.frame,
                       media.read_metadata(table, data.kind))

    # 1 つの .npy に並べた時刻ごとに分けたデータの, 計算の名前と時刻の番号
    choice = source.get("array_choice") or {}
    if choice.get("frames"):
        shapes |= {name: {**trait, "framed": True} for name, trait
                   in beside_traits(data.frame, shapes, FRAME_WORDS).items()}

    # 配列と一緒に入れた, 1 件に 1 つの値. ML-EDA は表の列にする
    columns, place = value_columns(data)
    for name, trait in beside_traits(data.frame, shapes, columns).items():
        origin, values = columns[trait["column"]], data.frame[trait["column"]]
        shapes[name] = {**trait, "packed": place, **rare_marks(values),
                        **({"origin": origin} if origin else {})}

    # 長さの違う配列を, 後ろを埋めるか切るかしてそろえたときの, 元の長さ
    lengths = length_columns(source)
    for name, trait in beside_traits(data.frame, shapes, lengths).items():
        shapes[name] = {**trait, "lengths": lengths[trait["column"]]}

    # 条件の値から求めることのある, 1 種類だけの配列に入った整数
    if data.kind == "array" and TARGET_NAME not in shapes and not paired and (
        any("beside" in trait for trait in shapes.values())
    ):
        main = shapes[CONTENT_NAMES[data.kind]]
        integers = main_integers(data, main)
        main |= {"integers": integers} if integers else {}

    return shapes or None


def side_names(
    source: Mapping[str, Any]
) -> tuple[Optional[str], Optional[str]]:
    """
    入力と正解の配列の, フォルダかファイルに書いてあった名前を返す関数

    Parameters
    ----------
    source: Mapping[str, Any]
        ML-EDA の読み込みの記録 (Data.source)

    Returns
    ----------
    names: tuple[Optional[str], Optional[str]]
        入力と正解の名前 (2 種類以上の配列を集めた 1 件では, 選んでいない正解は
        None. ほかは, 正解の配列も, lone_value の値も無ければどちらも None)
    """
    kinds, sides = source.get("array_kinds"), source.get("arrays") or {}
    if kinds:
        names = kinds.get("main"), kinds.get("target")
        return names
    single = lone_value(source)
    if not (sides.get("input") and (sides.get("target") or single)):
        return None, None

    # noisy と clean などのフォルダは, ML-EDA が inputs と targets の名前で読む
    folders = (source.get("array_choice") or {}).get("folders")
    first, second = folders or [
        sides["input"]["name"], single or sides["target"]["name"]
    ]
    names = str(first), str(second)

    return names


def lone_value(source: Mapping[str, Any]) -> Optional[str]:
    """
    X と y のように入力と正解のフォルダに分けて置いた, 1 件に 1 つの正解の値の列を返
    す関数

    Parameters
    ----------
    source: Mapping[str, Any]
        ML-EDA の読み込みの記録 (Data.source)

    Returns
    ----------
    column: Optional[str]
        列の名前 (そのような置き方でないか, 正解が, フォルダの名前のクラスか, 表に書
        いた列なら None)
    """
    choice = source.get("array_choice") or {}
    placed = (source.get("metadata") or {}).get("columns") or []
    column = choice.get("single")
    lone = choice.get("form") == FOLDERED and not (
        source.get("array_kinds") or choice.get("stacked") is not None
        or choice.get("labeled")
    )
    column = column if lone and column not in placed else None

    return column


def length_columns(source: Mapping[str, Any]) -> dict[str, list[str]]:
    """
    長さの違う配列をそろえたときの, 元の長さの列と, 長さをそろえた配列を返す関数

    Parameters
    ----------
    source: Mapping[str, Any]
        ML-EDA の読み込みの記録 (Data.source)

    Returns
    ----------
    columns: dict[str, list[str]]
        列の名前から, 配列の元の名前の並び (長さをそろえていなければ空. 入力と正解
        の長さがいつも同じなら, 列は 1 つ). 種類の名前の無い置き方では, 入力か正解
        か
    """
    sides, plain = source.get("arrays") or {}, not source.get("array_kinds")
    columns: dict[str, list[str]] = {}
    for side, word in ((sides.get("input"), "入力の配列"),
                       (sides.get("target"), "正解の配列"),
                       *((item, None) for item
                         in source.get("paired_arrays") or [])):
        if side and side.get("fitted"):
            columns.setdefault(side["fitted"]["column"], []).append(
                word if word and plain else str(side["name"])
            )

    return columns


def value_columns(data: Any) -> tuple[dict[str, Optional[str]], Any]:
    """
    配列と一緒に入れた, 1 件に 1 つの値の列と, 置き場所を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    values: tuple[dict[str, Optional[str]], Any]
        列の名前から種類の名前 (1 件ずつの .npy に分けて置いたとき. 列の名前と同じ
        なら None) と, 記録 packed の値 (.npz なら True, フォルダなら
        STACKED_PLACE). 値を 1 件ずつの .npy に分けて置いたフォルダは, 列にする
        ML-EDA でだけ読める
    """
    source = data.source or {}
    choice = source.get("array_choice") or {}
    packed = choice.get("form") == PACKED or choice.get("stacked") is not None
    if packed:
        paired = source.get("paired_arrays") or []
        answered = (source.get("arrays") or {}).get("target") is not None
        made = [column for column in ARRAY_COLUMNS
                if answered or not column.startswith(TARGET_NAME)]
        made += [item["column"] for item in paired]
        made += length_columns(source)
        # 学習用とテスト用に分けて置いたデータの, 分け方の名前の列
        made += [str((source.get("folder_split") or {}).get("column"))]
        columns = {column: None for column in data.frame if column not in made}
    else:
        listed = (source.get("array_kinds") or {}).get("values") or []
        columns = {
            item["column"]: None if item["place"] == item["column"]
            else item["place"] for item in listed
        }
        single = lone_value(source)
        if single is not None:
            columns.setdefault(single, None)
    values = columns, True if choice.get("form") == PACKED else STACKED_PLACE

    return values


def counted_column(data: Any) -> Optional[str]:
    """
    回の番号が無い記録で, ML-EDA が終わりの印などから何回目かを数えて足した列を返す
    関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data

    Returns
    ----------
    column: Optional[str]
        列の名前 (足していなければ None)
    """
    column = (data.source.get("counted_runs") or {}).get("column")

    return column


def single_numbers(data: Any) -> dict[str, str]:
    """
    配列と一緒に入れた, 1 件に 1 つの値のうち, 学習の正解にできる数を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (kind が array)

    Returns
    ----------
    numbers: dict[str, str]
        フォルダかファイルに書いてあった名前から, 列の名前 (文字の列と, 半分より少
        ない件にしか無い値と, 件の番号に見える値と, ML-EDA が数えて足した回の番号
        を除く)
    """
    columns, _ = value_columns(data)
    columns.pop(counted_column(data), None)
    numbers = {
        str(columns[column] or column): column
        for column in [trait["column"] for trait in beside_traits(
            data.frame, (), columns
        ).values() if "shape" in trait and "cast" not in trait]
        if not rare_marks(data.frame[column])
    }

    return numbers


def counter_columns(data: Any, shapes: Mapping[str, dict]) -> list[str]:
    """
    配列と一緒に入れた値と 1 列の並びのうち, 記録や行の番号の列を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (kind が array)
    shapes: Mapping[str, dict]
        content_shapes の結果

    Returns
    ----------
    found: list[str]
        episode や frame_index のような名前で, 整数だけの列の名前 (半分より少ない件
        にしか無い値は除く). 1 列の並びでは, 入力と正解の軸のどれかと同じ長さで, 初
        めの数件が is_counting のもの (回ごとの記録の, 時刻ごとの番号. つながる 2 点
        の番号のように, 答えを決める並びは入れない)
    """
    sizes = [{*shapes.get(name, {}).get("shape", [])} - {1}
             for name in (CONTENT_NAMES["array"], TARGET_NAME)]
    columns, _ = value_columns(data)
    found = [
        column for column, origin in columns.items()
        if is_counter(str(origin or column))
        and pd.api.types.is_numeric_dtype(data.frame[column])
        and few_values(data.frame[column]) is None
        and (data.frame[column].dropna() % 1 == 0).all()
    ]
    found += [
        item["column"] for item in data.source.get("paired_arrays") or []
        if is_counter(str(item["name"]))
        and sum(size != 1 for size in item.get("shape") or [0, 0]) <= 1
        and all({*item["shape"]} - {1} <= held for held in sizes if held)
        and is_counting(read_items(data, item["column"], CHECKED_ITEMS),
                        is_run(str(item["name"])))
    ]

    return found


def is_counting(items: Iterable[Any], run: bool) -> bool:
    """
    1 列の整数の並びが, 時刻ごとの通し番号に見えるかを返す関数

    Parameters
    ----------
    items: Iterable[Any]
        件ごとの, 1 列の並びの NumPy の配列
    run: bool
        何回目の記録かの番号か (何番目の行かの番号なら False)

    Returns
    ----------
    counting: bool
        何回目かの番号では, 同じ値のままか, 同じ幅で進む所があれば True. 行の番号で
        は, 全ての所が同じ幅 (0 なら同じ値のまま) で増えれば True. 1 件に 2 回分が
        入っていることもあるので, 0 に戻る所は比べない
    """
    steps: set[float] = set()
    for values in items:
        if (values % 1 != 0).any():
            return False
        line = pd.Series(values.reshape(-1))
        ahead = line.diff().dropna()
        steps |= {*ahead[(ahead >= 0) | (line[ahead.index] != 0)]}
    steps = steps - {0} if run else steps
    counting = len(steps) <= 1 and min(steps, default=0) >= 0

    return counting


def run_record(data: Any) -> Optional[dict]:
    """
    件が何回目の記録のものかを表す列と, 回の数を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (kind が array)

    Returns
    ----------
    record: Optional[dict]
        column (episode や traj_id のような名前の, 1 件に 1 つの値の列か, 一緒に置い
        た表の列. いくつかあれば RUN_HEADS の順) と count (値の種類の数. 1 回分だけ
        なら 1). ML-EDA が終わりの印などから数えて足した列なら counted (True) も. そ
        のような列が無いか, 値の無い件か整数でない数があるか, 1 件ずつ違えば None
    """
    columns, _ = value_columns(data)
    placed = (data.source.get("metadata") or {}).get("columns") or []
    named = {column: str(columns.get(column) or column)
             for column in (*columns, *placed)}
    ranks = {column: RUN_HEADS.index(words_of(name)[0])
             for column, name in named.items() if is_run(name)}
    for column in sorted(ranks, key=ranks.__getitem__):
        values = data.frame[column]
        whole = not pd.api.types.is_numeric_dtype(values) or (
            (values % 1 == 0).all()
        )
        count = int(values.nunique())
        if values.notna().all() and whole and count < len(values):
            record = {"column": column, "count": count} | (
                {"counted": True} if column == counted_column(data) else {}
            )
            return record

    return None


def rare_marks(values: pd.Series) -> dict[str, Any]:
    """
    1 件に 1 つの値の, 式の例に入れない理由の印を作る関数

    Parameters
    ----------
    values: pd.Series
        件ごとの値 (数を文字として読んだ列も渡せる)

    Returns
    ----------
    marks: dict[str, Any]
        few (few_values の結果) と serial (True). どちらでもなければ空
    """
    few = few_values(values)
    numbers = pd.to_numeric(values, errors="coerce")
    marks = {**({"few": few} if few else {}),
             **({"serial": True} if is_serial(numbers) else {})}

    return marks


def few_values(values: pd.Series) -> Optional[list[int]]:
    """
    1 件に 1 つの値が, 半分より少ない件にしか無いときに, 件の数を返す関数

    Parameters
    ----------
    values: pd.Series
        件ごとの値

    Returns
    ----------
    counts: Optional[list[int]]
        ある件の数と全ての件の数 (半分以上にあれば None)
    """
    held, total = int(values.notna().sum()), len(values)
    counts = [held, total] if held < total - held else None

    return counts


def is_serial(values: pd.Series) -> bool:
    """
    1 件に 1 つの値が, 件の番号に見えるかを返す関数

    Parameters
    ----------
    values: pd.Series
        件ごとの値

    Returns
    ----------
    serial: bool
        3 件以上に, 0 か 1 から 1 つずつ増える整数が 1 回ずつ入っていれば True (並
        びの順は問わない)
    """
    if len(values) < 3 or not pd.api.types.is_integer_dtype(values):
        return False
    ordered = values.sort_values().tolist()
    serial = ordered[0] in (0, 1) and ordered == list(
        range(ordered[0], ordered[0] + len(ordered))
    )

    return serial


def cloud_marks(item: dict) -> dict[str, int]:
    """
    件と組にした点群の, 点の数をそろえるための値を返す関数

    Parameters
    ----------
    item: dict
        組にした相手の, ML-EDA の記録

    Returns
    ----------
    marks: dict[str, int]
        points (そろえる点の数) と, 位置が数でない点のある件があれば lost (その件の
        数). 点群でないか, 点の数がそろっていて多すぎなければ空
    """
    # ML-EDA の書き出しの下書きと同じ数にする
    fit = (item.get("fit") or {}) if item.get("kind") == "pointcloud" else {}
    counts = [step["points"] for step in fit.get("steps", [])
              if step["op"] == "sample_points"]
    marks = {**({"points": counts[0]} if counts else {}),
             **({"lost": fit["lost"]} if counts and fit.get("lost") else {})}

    return marks


def sound_marks(item: dict) -> dict[str, Any]:
    """
    件と組にした音声の形がそろわないときに, どの形にそろえるかを返す関数

    Parameters
    ----------
    item: dict
        組にした相手の, ML-EDA の記録

    Returns
    ----------
    marks: dict[str, Any]
        shape (そろえる形) と, 長さがほとんどそろわず, 真ん中の長さにするなら
        scattered (True). 件と種類の違う音声でないか, 一番多い形のままでよいか, 決め
        た形を記録に残さない ML-EDA で読んだものなら空
    """
    # ML-EDA の書き出しの下書きと同じ形にする
    fit = (item.get("fit") or {}) if item.get("kind") == "audio" else {}
    marks = {**({"shape": [*fit["shape"]]} if fit.get("shape") else {}),
             **({"scattered": True} if fit.get("middle") else {})}

    return marks


def few_items(item: dict) -> Optional[list[int]]:
    """
    1 件に集めた配列の種類が, 半分より少ない件にしか無いときに, 件の数を返す関数

    Parameters
    ----------
    item: dict
        組にした配列の, ML-EDA の記録

    Returns
    ----------
    counts: Optional[list[int]]
        ある件の数と全ての件の数 (半分以上にあるか, 2 種類以上の配列を集めた 1 件
        でなければ None. 写真と組にしたカメラの位置や画像は, 相手のある写真だけを
        使うので当てはめない)
    """
    lost = item.get("missing", 0) + item.get("unreadable", 0)
    held = item.get("count", 0)
    gathered = "main" in item and "kind" not in item
    counts = [held, held + lost] if gathered and held < lost else None

    return counts


def recorded_traits(data: Any, record: dict) -> dict[str, dict]:
    """
    カメラのあるロボットの実演の記録の, 式で使う名前ごとの記録を作る関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (1 件が 1 つの時刻)
    record: dict
        ロボットの実演の記録 (demonstration_record の結果)

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, カメラの画像では shape (縮めた後の形), steps (縮める手
        順), camera (列の名前) と, 2 台目からは組にした画像と同じ material,
        column, kind. 測った距離で使う深度のカメラでは depth (True) も, 目標の写
        真では, goal (その写真を撮ったカメラの列の名前) も.
        状態と操作では shape (数の個数), columns (列の並び. 操作は 1 歩目の全て,
        2 歩目の全て, の順), group (STATE か ACTION), beside (True) と, 測れなか
        った値があれば lacking (その列の並び). ほかの列では beside_traits の記録
    """
    recipe = record["recipe"]
    drafts = {item["column"]: item["item_steps"]
              for item in recipe.get("materials") or []
              if item["kind"] == "image"}
    drafts[record["cameras"][0]] = recipe["item_steps"]

    # 式の画像は 0 から 1 の値なので, 画素の正規化は入れない
    traits: dict[str, dict] = {}
    for camera in record["cameras"]:
        steps = [copy.deepcopy(step) for step in drafts[camera]
                 if step["op"] != "normalize"]
        size = next(step for step in steps if step["op"] == "resize")
        depth = camera in record.get("depths", [])
        trait = {"shape": [1 if depth else 3, size["height"], size["width"]],
                 "steps": steps, "camera": camera,
                 **({"depth": True} if depth else {})}
        if camera in record["goals"]:
            trait["goal"] = record["goals"][camera]
        if traits:
            trait |= {"material": camera, "column": camera, "kind": "image"}
        name = usable_name(camera, traits) if traits else (
            CONTENT_NAMES["image"]
        )
        traits[name] = trait

    # 状態と操作. 値が 1 つも無い列は式で使えないので外す
    groups = {STATE: record["state"], ACTION: recipe["targets"]}
    for group, columns in groups.items():
        values = data.frame[columns].dropna(axis="columns", how="all")
        blank = [name for name in values if values[name].isna().any()]
        if len(values.columns):
            traits[usable_name(group, traits)] = {
                "shape": [len(values.columns)], "columns": [*values.columns],
                "group": group, "beside": True,
                **({"lacking": blank} if blank else {})
            }
    held = {*record["cameras"], *HEADER_COLUMNS, *groups[STATE],
            *groups[ACTION]}
    traits |= beside_traits(data.frame, traits, [
        column for column in data.frame if column not in held
    ])

    return traits


def beside_traits(
    frame: pd.DataFrame, taken: Container[str], columns: Iterable[str]
) -> dict[str, dict]:
    """
    画像や音声や配列と一緒に置いた表の, 列ごとの記録を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の表
    taken: Container[str]
        ほかのデータが使っている名前
    columns: Iterable[str]
        記録を作る列 (組にしたファイルの場所の列は渡さない)

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, shape (1 件に 1 つの数), column (列の名前), beside
        (True) と, 値の無い件があれば lacking と, 数を文字として読んだ列なら
        cast (float). 数でない文字の列では, shape の代わりに text (True). 表に
        無い列と, 値が 1 つも無い列は入れない
    """
    traits: dict[str, dict] = {}
    for column in columns:
        values = frame.get(column)
        if values is None or values.isna().all():
            continue
        # ML-EDA は, この表の値を全て文字のまま読む
        numbers = pd.to_numeric(values.dropna(), errors="coerce")
        numeric = bool(numbers.notna().all())
        traits[usable_name(column, {*taken, *traits})] = {
            **({"shape": [1]} if numeric else {"text": True}),
            "column": column, "beside": True,
            **({"cast": "float"} if numeric and (
                not pd.api.types.is_numeric_dtype(values)
            ) else {}),
            **({"lacking": True} if values.isna().any() else {})
        }

    return traits


def class_traits(data: Any, shapes: Mapping[str, dict]) -> dict[str, dict]:
    """
    画像や音声や点群や配列のクラスの名前の, 種類ごとの番号を付ける前の記録を作
    る関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    shapes: Mapping[str, dict]
        content_shapes の結果

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, text (True), column (列の名前), beside (True), classes
        (True) と, 表から付けたクラスなら written (表に書いてあった列の名前), ク
        ラスの無い件があれば lacking, クラスの中のファイルの名前の順が数字の大き
        さの順と違えば jumps (mark_jumps の記録). フォルダを, 同じ種類の組の片方
        として読んだデータ, クラスの無いデータ, 1 種類だけのクラス, どの件も違うクラス, 式で
        使える数の列から付けたクラスでは空
    """
    source = data.source or {}
    written = (source.get("label_table") or {}).get("label_column")
    renamed = (source.get("metadata") or {}).get("renamed") or {}
    # 配列の表に書いた列 label は, ほかの列と同じに読んである
    named = data.kind != "array" or (
        source.get("array_choice") or {}
    ).get("labeled")
    alike = any("main_kind" not in item
                for item in source.get("paired_files") or [])
    if data.kind not in CLASSED_KINDS or CLASS_COLUMN not in data.frame or (
        alike or written in renamed or not named
    ):
        return {}
    held = data.frame[CLASS_COLUMN]
    if not 1 < held.nunique() < held.count():
        return {}
    lacking = bool(held.isna().any())
    traits = {usable_name(CLASS_COLUMN, shapes): {
        "text": True, "column": CLASS_COLUMN, "beside": True, "classes": True,
        **({"written": str(written)} if written else {}),
        **({"lacking": True} if lacking else {})
    }}
    mark_jumps(traits, data.frame)

    return traits


def mark_jumps(
    traits: dict[str, dict], frame: pd.DataFrame,
    table: Optional[pd.DataFrame] = None
) -> None:
    """
    値が同じ件の中で, ファイルの名前の順が時刻の順に見えない列に, 印を付ける関数

    ML-EDA は, フォルダのファイルを名前の順に読む. 10.png は 2.png より前になるの
    で, 続けて撮った写真の次の行が, 次の時刻の写真とは限らない. 表も名前の順に書
    かれていることが多いので, 先に名前の中の数字の順と比べ, 次に表の順と比べる

    Parameters
    ----------
    traits: dict[str, dict]
        式で使う名前ごとの記録. 表の列の記録に jumps を足す. files は続けて読む
        2 つのファイルの名前で, by は, 数字の大きさの順と違えば number, 表の順と
        違えば table
    frame: pd.DataFrame
        ML-EDA が読んだ表 (path がファイルの場所)
    table: Optional[pd.DataFrame] = None
        フォルダに置いた表 (無ければ, 名前の中の数字の順とだけ比べる)

    Returns
    ----------
    None
    """
    names = [] if table is None else table.get(FILE_COLUMN)
    if names is None or "path" not in frame:
        return
    listed = {str(name).replace("\\", "/").removeprefix("./"): row
              for row, name in enumerate(names)}
    order = frame["path"].map(listed)
    for trait in traits.values():
        if not trait.get("beside") or trait.get("column") not in frame:
            continue
        runs = frame[trait["column"]]
        before = frame.groupby(runs, sort=False)["path"].shift()
        backs = {"number": number_backs(frame["path"], runs),
                 "table": order.groupby(runs, sort=False).diff() < 0}
        for way, back in backs.items():
            if back.any():
                row = back.idxmax()
                trait["jumps"] = {
                    "files": [before.loc[row], frame["path"].loc[row]],
                    "by": way
                }
                break


def mark_clocks(
    traits: Mapping[str, dict], frame: pd.DataFrame,
    find: Callable[[pd.Series], Optional[dict]]
) -> None:
    """
    一緒に置いた表の列に, 日時としての読み方の記録を付ける関数

    読めない値や, 読み方の決まらない値は, 式で時刻として使うときに伝える. どちらの
    読み方かを黙って選ぶと, 写真が違う順に並んでも気付けない

    Parameters
    ----------
    traits: Mapping[str, dict]
        式で使う名前ごとの記録. 日時に読める列に clock (read_clock の記録) を足
        す
    frame: pd.DataFrame
        ML-EDA が読んだ表
    find: Callable[[pd.Series], Optional[dict]]
        ML-EDA の find_time_format

    Returns
    ----------
    None
    """
    for trait in traits.values():
        if trait.get("beside") and not trait.get("classes") and (
            {"text", "kinds", "cast"} & {*trait}
        ):
            clock = read_clock(frame[trait["column"]], find)
            trait.update({"clock": clock} if clock else {})


def read_clock(
    values: pd.Series, find: Callable[[pd.Series], Optional[dict]]
) -> Optional[dict]:
    """
    文字のまま読んだ列を, 時刻としてどう読むかの記録を作る関数

    数のまま比べると, 20261130 と 20261201 の間が空いたように見えて, 月が替わる所
    で回が分かれてしまうので, 数字だけの日時の列も見る. 負の数や小数の列は, 測った
    値なので日時とみなさない (-3 は紀元前の年, 1013.5 は 1013 年 5 月とも読めてし
    まう). 日時の中に混ざった数字だけの値も, 年とも読めてしまうので (1201 は 1201
    年), 読めない値に数える

    Parameters
    ----------
    values: pd.Series
        文字の列
    find: Callable[[pd.Series], Optional[dict]]
        ML-EDA の find_time_format

    Returns
    ----------
    clock: Optional[dict]
        find の結果. 数の中に数でない値が混ざる列では numbers (その件数と初めの
        値の組). 日時でなければ None
    """
    held = values.dropna().astype(str).str.strip()
    plain = pd.to_numeric(held, errors="coerce").notna()
    if plain.all():
        clock = find(held) if held.str.fullmatch(DIGITS).all() else None
        return clock
    if plain.sum() > len(held) / 2:
        return {"numbers": [int((~plain).sum()), held[~plain].iloc[0]]}
    clock = find(held[~plain])
    if clock and plain.any():
        count, first = clock.get("unread", [0, None])
        lost = held[plain | (held == first)]
        clock["unread"] = [count + int(plain.sum()), lost.iloc[0]]

    return clock


def number_backs(paths: pd.Series, runs: pd.Series) -> pd.Series:
    """
    ファイルの名前の中の数字が, 1 つ前の件より小さくなる件を探す関数

    回の番号が同じで, 名前の数字のほかの部分も同じ件どうしを比べる. 数字が 2 か所
    以上ある名前は前の数字から順に比べるので, 回の番号のように変わらない数字は結果
    に効かない

    Parameters
    ----------
    paths: pd.Series
        読んだ順の, ファイルの名前
    runs: pd.Series
        件ごとの回の番号

    Returns
    ----------
    backs: pd.Series
        件ごとの, 数字が小さくなるか
    """
    last: dict[tuple, tuple] = {}
    backs = []
    for path, run in zip(paths.astype(str), runs):
        numbers = tuple(map(Decimal, NAME_NUMBER.findall(path)))
        key = (run, *NAME_NUMBER.split(path))
        backs.append(numbers < last.get(key, numbers))
        last[key] = numbers

    return pd.Series(backs, index=paths.index, dtype=bool)


def array_trait(side: dict) -> dict:
    """
    ML-EDA の配列の説明から, 1 件の形の記録を作る関数

    Parameters
    ----------
    side: dict
        入力か正解の配列か, 組にした配列の説明 (shape と, あれば dtype,
        チャンネルの軸の元の場所 channel_axis, 形の違う件の数 odd, 点ごとの値の印
        along と, 1 点の値が行列なら, 並べる前の形 value_shape と, 下書きに入れない
        理由 aside)

    Returns
    ----------
    trait: dict
        shape か uneven と, 複素数なら complex と, 最後の軸を先頭に移して読んだな
        ら stored (ファイルの軸の順の形) と, 短い件の後ろを埋めてあれば padded
        (padded_side の結果) と, 点ごとの値なら along と value_shape (渡したもののま
        ま) と, 全ての点で同じ値なら constant (True)
    """
    shape = [int(size) for size in side["shape"]]
    trait: dict = {"uneven": [shape]} if side.get("odd") else {"shape": shape}
    if side.get("dtype") == COMPLEX_DTYPE:
        trait["complex"] = True
    if side.get("along"):
        trait["along"] = side["along"]
        if side.get("value_shape"):
            trait["value_shape"] = [int(n) for n in side["value_shape"]]
        if side.get("aside") == "constant":
            trait["constant"] = True
    if side.get("channel_axis") == -1 and "shape" in trait:
        trait["stored"] = [*shape[1:], shape[0]]
    padded = padded_side(side)
    if padded and "shape" in trait:
        trait["padded"] = padded

    return trait


def padded_side(side: Mapping[str, Any]) -> Optional[dict]:
    """
    長さの違う件の後ろを埋めてそろえた配列の, 埋めた軸と元の長さの列を返す関数

    Parameters
    ----------
    side: Mapping[str, Any]
        入力か正解の配列か, 組にした配列の説明

    Returns
    ----------
    padded: Optional[dict]
        axis (1 件の形の中の, 長さをそろえた軸) と column (元の長さの列). 長さをそ
        ろえていないか, そろえた長さより短い件が無ければ None
    """
    fitted = side.get("fitted")
    if not fitted or fitted["shortest"] >= fitted["length"]:
        return None
    # そろえた軸の番号はファイルの軸の順. チャンネルの軸を先頭に移すか足した配列で
    # は, 1 つずれる
    moved = side.get("channel_axis", 0) != 0
    padded = {"axis": (fitted["axis"] + moved) % len(side["shape"]),
              "column": fitted["column"]}

    return padded


def is_varied(frame: pd.DataFrame) -> bool:
    """
    正解の値の大きさが, 件ごとに大きく違うかを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        1 行が 1 件の一覧の表 (ML-EDA が読んだ, 正解の最小と最大の列を使う)

    Returns
    ----------
    varied: bool
        大きい一部の件だけで, 2 乗した差の合計のほとんどが決まるなら True
    """
    sizes = frame.reindex(columns=["target_min", "target_max"]).abs().max(
        axis=1
    ).dropna().sort_values(ascending=False)
    if len(sizes) < VARIED_COUNT:
        return False
    powers = sizes ** 2
    low, middle, high = sizes.quantile([0.1, 0.5, 0.9])
    varied = bool(
        powers.iloc[:round(len(sizes) / 10)].sum() > (
            VARIED_SHARE * powers.sum()
        ) and middle >= VARIED_MIDDLE * high and low >= VARIED_LOW * middle
    )

    return varied


def table_trait(kind: str, frame: pd.DataFrame) -> dict:
    """
    画像, 音声, 点群の一覧の表から, 1 件の形の記録を作る関数

    Parameters
    ----------
    kind: str
        データの種類
    frame: pd.DataFrame
        1 行が 1 件の一覧の表

    Returns
    ----------
    trait: dict
        全ての件が同じなら shape, 違えば uneven (列が無いか, 読めた件が無ければ
        空)
    """
    columns = list(SIZE_COLUMNS[kind])
    if not set(columns) <= set(frame.columns):
        return {}

    # 読めなかった件は, 列が欠けている
    counts = frame[columns].dropna().value_counts()
    found = [[*(int(size) for size in row), *FIXED_SIZES.get(kind, ())]
             for row in counts.index[:2]]
    trait: dict = {}
    if found:
        trait = {"uneven": found} if len(found) > 1 else {"shape": found[0]}

    return trait


def graph_traits(data: Any, splits: Mapping[str, str]) -> dict[str, dict]:
    """
    グラフのデータの, 式で使う名前ごとの記録を作る関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (グラフ)
    splits: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, per (node, edge, graph のどれごとに 1 つか), shape
        (数の値は 1 列, 番号は空), array (書き出す配列の名前), column (元の
        列). 番号なら, 指す相手 points_to (node か graph) か, 種類の数 kinds
        (欠けた値があれば, それも 1 種類に数える).
        値のあるなしの印なら known_of. 名前 graph には, グラフの枚数 count,
        つながりの違う網の数 networks, 分けた列 column も入る. 1 枚だけのグラフ
        では, 名前 nodes と edges に頂点と辺の数 count と, mark_traits の印も
    """
    used = (data.source or {}).get("name_columns") or {}
    traits: dict[str, dict] = {
        "node": {"per": "node", "shape": [], "array": "node"},
        OWNER: {"per": "node", "shape": [], "array": OWNER,
                "points_to": "graph", "count": len(data.graphs),
                "networks": len(set(data.graphs.networks.tolist()))},
        SOURCE_END: {"per": "edge", "shape": [], "array": SOURCE_END,
                     "points_to": "node"},
        TARGET_END: {"per": "edge", "shape": [], "array": TARGET_END,
                     "points_to": "node"},
        NODE_COUNT: {"per": "graph", "shape": [1], "array": NODE_COUNT},
        EDGE_COUNT: {"per": "graph", "shape": [1], "array": EDGE_COUNT},
    }
    group = used.get("node_graph") or used.get("edge_graph")
    if group:
        traits[OWNER]["column"] = str(group)

    # 辺の両端は, データの列の名前でも使える
    for end, key in ((SOURCE_END, "from"), (TARGET_END, "to")):
        if used.get(key):
            name = usable_name(str(used[key]), ())
            traits.setdefault(name, {**traits[end], "column": str(used[key])})

    # 書き出せる列. 頂点と辺で同じ名前の列と, つながりの名前と同じ列は, node_
    # や edge_ を前に付ける
    columns, links = graph_columns(data), list(traits)
    owners: dict[str, set] = {name: {"link"} for name in links}
    for per, column, _ in columns:
        owners.setdefault(plain_name(column), set()).add(per)
    arrays: set[str] = set(LINK_NAMES)
    for per, column, values in columns:
        name = plain_name(column)
        name = usable_name(name if owners[name] == {per}
                           else f"{per}_{name}", traits)
        numeric = pd.api.types.is_numeric_dtype(values)
        empty = bool(values.isna().any())
        array = array_name(name, arrays)
        arrays.add(array)
        traits[name] = {
            "per": per, "shape": [1] if numeric else [], "array": array,
            "column": column,
            # 欠けた値は, 最後の番号になる
            **({} if numeric else {"kinds": int(values.nunique()) + empty})
        }
        if empty:
            traits[usable_name(f"{name}_known", traits)] = {
                "per": per, "shape": [1], "array": f"{array}_known",
                "known_of": name
            }
    if len(data.graphs) == 1:
        # 頂点と辺の数は, 頂点ごとに求める値の書き方を伝えるのに使う
        for name, table in ((NODE_COUNT, data.graphs.nodes),
                            (EDGE_COUNT, data.graphs.edges)):
            traits[name]["count"] = len(table)
        traits |= mark_traits(traits, columns, splits)

    return traits


def mark_traits(
    traits: dict[str, dict], columns: list[tuple[str, str, pd.Series]],
    splits: Mapping[str, str]
) -> dict[str, dict]:
    """
    1 枚のグラフの, 学習用, 検証用, テスト用の頂点か辺の印の記録を作る関数

    分け方の列があれば, そのとおりにする. 無ければ, 値の無い頂点か辺のある列ご
    とに, 値のあるものを分ける

    Parameters
    ----------
    traits: dict[str, dict]
        列ごとの記録
    columns: list[tuple[str, str, pd.Series]]
        graph_columns の結果
    splits: Mapping[str, str]
        分け方の列に書ける値から, 分割の名前

    Returns
    ----------
    marks: dict[str, dict]
        印の名前 (道のり_train など) から, per, shape, 分けた列の名前 part_of,
        分割の名前 part, 印の付く数 count と, 分け方の列なら, その分割を表す値
        words. どの分割か決められない値のある分け方の列からは印を作らず, 列の
        記録にその値 unread を足す
    """
    places = {(trait["per"], trait["column"]): name
              for name, trait in traits.items()
              if "column" in trait and "points_to" not in trait}
    counted: dict[str, dict[str, int]] = {}
    words: dict[str, dict[str, list]] = {}
    marks: dict[str, dict] = {}
    divided = set()
    for per, column, values in columns:
        split = None if per == "graph" else column_split(
            pd.DataFrame({column: values}), column, splits
        )
        name = places.get((per, column))
        if split is not None and "values" in split:
            marks[name] = {**traits[name], "unread": split["values"]}
        elif split is not None:
            divided.add(per)
            counted[name] = split["counts"]
            words[name] = {part: sorted(
                word for word in map(str, values.dropna().unique())
                if splits[word.strip().lower()] == part
            ) for part in split["counts"]}
    for per, column, values in columns:
        if per != "graph" and per not in divided and values.isna().any():
            counted[places[per, column]] = part_sizes(int(values.count()))
    for name, sizes in counted.items():
        for part, count in sizes.items():
            marks[usable_name(f"{name}_{part}", {**traits, **marks})] = {
                "per": traits[name]["per"], "shape": [1], "part_of": name,
                "part": part, "count": count,
                **({"words": words[name][part]} if name in words else {})
            }

    return marks


def graph_columns(data: Any) -> list[tuple[str, str, pd.Series]]:
    """
    グラフのデータの, 数か番号にして書き出せる列を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (グラフ)

    Returns
    ----------
    columns: list[tuple[str, str, pd.Series]]
        何ごとに 1 つの値か (node, edge, graph) と, 列の名前と, 値. 頂点か辺の
        列から作ったグラフの列は除く
    """
    frames = {"node": data.graphs.nodes, "edge": data.graphs.edges,
              "graph": data.frame}
    columns = []
    for per, frame in frames.items():
        held = {name for _, name, _ in columns}
        for name in frame.columns:
            if per == "graph" and (name in COUNTED_COLUMNS or name in held):
                continue
            values = frame[name]
            kinds = values.nunique()
            texts = values.dropna().map(lambda value: isinstance(value, str))
            if pd.api.types.is_numeric_dtype(values) or (
                texts.all() and kinds <= MAX_KINDS and kinds < len(texts)
            ):
                columns.append((per, str(name), values))

    return columns


def array_name(name: str, taken: Container[str]) -> str:
    """
    式で使う名前から, 書き出す配列の名前を決める関数

    Parameters
    ----------
    name: str
        式で使う名前
    taken: Container[str]
        ほかの配列の名前

    Returns
    ----------
    array: str
        同じ名前か, ML-EDA で使えない終わりの _ を外した名前 (ほかと重なれ
        ば, 前に x_ を付ける)
    """
    array = name.rstrip("_")
    while array in taken or keyword.iskeyword(array):
        array = f"x_{array}"

    return array
