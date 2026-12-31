# 正解の配列と点ごとの値に入った整数が, 場所ごとの種類の番号か, 大きさに意味のある数
# (個数や明るさなど) かを見分ける部分. 種類の番号を数として差の 2 乗で比べると, 1 と 3
# の間の答えが 2 になり, 学べたように見えても意味が無い
import importlib
import re
from types import SimpleNamespace
from typing import Any, Collection, Iterator, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ml_quest.array_actions import (
    ANSWER_LETTERS, ANSWER_WORDS, action_of, words_of
)
from ml_quest.compose_names import TARGET_NAME

# 見分けた結果 (問いの答えの値と同じ)
CLASSES, AMOUNTS = "classes", "amounts"

# 種類の番号とみなす値の数の上限 (文字の列を番号にするときと同じ. 明るさの 0 から 255
# は, 名前によらず入らない)
MOST_KINDS = 50

# 境目や, 何か分からない所のように, 種類を付けない所に付ける番号. 写真では 1 バイトの
# 整数の最大, 点群や部屋の計測では UNKNOWN, 学習のコードから書き出した正解では誤差の計
# 算が飛ばす番号をよく使う. UNKNOWN のほかは種類の番号より離れているので, 個数などに混
# ざっていても数えない所とみなす. UNKNOWN は 0 の隣なので, 個数などでは値の 1 つとみ
# なす
BLANK, UNKNOWN, SKIPPED = 255, -1, -100
BLANKS = (BLANK, UNKNOWN, SKIPPED)

# 中身を見る件の数と, 値の数の上限 (大きい立体でも, すぐ読み終わるように)
PICKED, MOST_VALUES = 32, 4_000_000

# 種類の番号とみなす, 隣と同じ値になる割合の下限 (偶然そうなる分を 0, 全てを 1 とす
# る) と, 隣と違うときの差の大きさの下限 (差が 1 だけなら 0, 無作為に選んだ 2 つの差と
# 同じなら 1 とする). ばらばらの個数は隣と同じ値になるのが偶然だけで, 高さや人数は隣と
# 1 ずつしか変わらない. 割合の下限をこれより下げると, 場所によって密度の違う個数が入る
LEAST_SAME, LEAST_GAP = 0.2, 0.5

# 種類の番号に付ける名前の最後の語と, その後ろに付くことのある語と, 個数などを表す語
CLASS_WORDS = {
    "mask", "masks", "label", "labels", "seg", "segs", "segmentation",
    "segmentations", "semantic", "class", "classes", "category",
    "categories", "annotation", "annotations"
}
CLASS_ENDS = ("マスク", "ラベル", "種類", "クラス", "区分")
TAIL_WORDS = {"map", "maps", "id", "ids", "index", "image", "images", "img",
              "array", "arrays", "true", "gt", "d"}
COUNT_WORDS = {"n", "num", "number", "count", "counts", "per"}

# 正解の名前に付いても, 何の値かは分からない語 (y_train や y_true)
PLAIN_WORDS = {"train", "true", "all", "data", "array", "arrays"}

# 正解だとだけ分かる名前の値を種類の番号とみなす, 1 種類あたりの件の数の平均の下限
LEAST_ITEMS = 5

# 点群の点ごとの番号だけで, 種類とみなす語 (形の部位の番号に付ける名前)
PART_WORDS = {"part", "parts", "region", "regions", "segment", "segments"}


def target_integers(data: Any, trait: Mapping) -> Optional[dict]:
    """
    正解の配列の値が整数だけのときに, 値の数と, 種類の番号に見えるかを返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (入力と正解の配列を読んだもの)
    trait: Mapping
        正解の配列の記録 (shape と, あれば complex, padded, origin)

    Returns
    ----------
    record: Optional[dict]
        count (最大の値に 1 を足した数) と guess (CLASSES か AMOUNTS) と, 1 から始ま
        れば first (1) と, 数えない所の番号とみなすものがあれば blank (BLANKS の 1
        つ. count に入れない. UNKNOWN は, 種類の番号のときだけ数えない所とみなす).
        選んだ種類の所だけを 1 にした並びなら, marks (True) と, count に種類の数. 値
        が 0 か 1 から始まる整数でないか, 1 つだけか, MOST_KINDS より多ければ None
    """
    frame = data.frame
    ends = frame.reindex(columns=["target_min", "target_max"]).dropna()
    if "shape" not in trait or trait.get("complex") or ends.empty or (
        (ends % 1 != 0).any(axis=None)
    ):
        return None
    least, most = int(ends["target_min"].min()), int(ends["target_max"].max())
    blank = next((end for end in (least, most) if end in BLANKS), None)
    if getattr(data, "file_loader", None) is None or blank is None and not (
        is_numbered(least, most)
    ):
        return None
    items = picked_items(data, trait.get("padded"))
    if any((item % 1 != 0).any() for item in items):
        return None
    if blank is not None:
        least, most = ends_beside_blank(
            data, items, trait.get("padded"), blank
        ) or (0, 0)
        if not is_numbered(least, most):
            return None
    kinds = marked_kinds(frame, trait, items) if blank is None else None
    if kinds is not None:
        return {"count": kinds, "guess": CLASSES, "marks": True}
    name, count = str(trait.get("origin") or ""), most + 1
    if blank == UNKNOWN:
        # 残りが 0 と 1 だけなら, 向き (-1, 0, 1) のことも多く, 向きを動作とすること
        # もあるので, 種類の番号に付ける名前だけで見分ける
        classes = is_class_name(name) or count > 2 and (
            names_kinds(name) or is_scattered(items, count, blank)
        )
    else:
        classes = count == 2 or names_kinds(name) or (
            is_scattered(items, count, blank)
        )
    record = {"count": count, "guess": CLASSES if classes else AMOUNTS,
              **({"first": least} if least else {}),
              **({"blank": blank} if blank is not None else {})}

    return record


def is_numbered(least: int, most: int) -> bool:
    """
    整数の範囲が, 種類の番号として使える範囲かを返す関数

    Parameters
    ----------
    least: int
        最小の値
    most: int
        最大の値

    Returns
    ----------
    numbered: bool
        0 か 1 から始まり, 2 つ以上の値があり, MOST_KINDS より小さければ True
    """
    return least in (0, 1) and least < most < MOST_KINDS


def main_integers(data: Any, trait: Mapping) -> Optional[dict]:
    """
    正解の無い配列のデータの, 1 件の中身の配列に target_integers を使う関数

    条件の値から場を求める課題では, 入力として読んだ配列が正解になる

    Parameters
    ----------
    data: Any
        ML-EDA の Data (kind が array)
    trait: Mapping
        1 件の中身の配列の記録 (shape と, あれば complex, padded, origin)

    Returns
    ----------
    record: Optional[dict]
        target_integers の結果
    """
    # 正解の配列は件の名前で, 入力の配列は行の番号で読む
    frame = data.frame.rename(columns={
        name: f"{TARGET_NAME}_{name}" for name in ("min", "max", "mean")
    }).assign(**{TARGET_NAME: range(len(data.frame))})
    held = SimpleNamespace(
        frame=frame, file_loader=getattr(data, "item_loader", None)
    )
    record = target_integers(held, trait)

    return record


def marked_kinds(
    frame: pd.DataFrame, trait: Mapping, items: Sequence[np.ndarray]
) -> Optional[int]:
    """
    正解の配列が, 選んだ種類の所だけを 1 にした並び (one-hot) なら, 種類の数を返す関
    数

    Parameters
    ----------
    frame: pd.DataFrame
        ML-EDA の表 (target_max と target_mean は, 件ごとの最大と平均)
    trait: Mapping
        正解の配列の記録 (値は 0 以上の整数だけ)
    items: Sequence[np.ndarray]
        picked_items で選んで読んだ配列

    Returns
    ----------
    count: Optional[int]
        1 列の並びならその長さ, ほかはチャンネルの数. どの件も, 場所ごとに 1 が 1 つ
        だけでなければ None (長さをそろえた 1 列は, 時刻の順のことが多いので None)
    """
    channels, *places = trait["shape"]
    single = channels == 1
    if single and (len(places) != 1 or trait.get("padded")):
        return None
    count = places[0] if single else channels
    means = frame.reindex(columns=["target_mean"]).dropna()["target_mean"]
    if not 2 <= count <= MOST_KINDS or means.empty or (
        frame["target_max"].max() != 1
        or ((means * count - 1).abs() >= 1e-3).any()
    ):
        return None

    # 平均だけでは, 1 の付いた軸が分からないので, 選んだ件の中身を見る
    once = all((item.sum(axis=int(single)) == 1).all() for item in items)

    return count if once else None


def ends_beside_blank(
    data: Any, items: Sequence[np.ndarray], padded: Optional[Mapping],
    blank: int
) -> Optional[tuple[int, int]]:
    """
    数えない所の番号のある正解の配列の, それを除いた最小と最大の値を返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    items: Sequence[np.ndarray]
        picked_items で選んで読んだ配列
    padded: Optional[Mapping]
        後ろを埋めてそろえた軸と, 元の長さの列
    blank: int
        数えない所の番号

    Returns
    ----------
    ends: Optional[tuple[int, int]]
        最小と最大の値. 選んだ件の値の範囲が種類の番号に使えなければ (明るさや, 正負
        の整数など), 残りを読まずに None. ほかの値が 0 だけなら, blank も種類の 1 つ
        なので None
    """
    held = [item[item != blank] for item in items]
    held = [item for item in held if item.size]
    if not held or min(item.min() for item in held) < 0 or not (
        1 <= max(item.max() for item in held) < MOST_KINDS
    ):
        return None

    # 少しの件にしか無い種類もあるので, blank のある件は全て読む
    rows = data.frame.dropna(subset=[TARGET_NAME, "target_max"])
    blanks = (rows[["target_min", "target_max"]] == blank).any(axis=1)
    ends = [*rows.loc[~blanks, "target_min"], *rows.loc[~blanks, "target_max"],
            *(float(item.min()) for item in held),
            *(float(item.max()) for item in held)]
    for _, row in rows[blanks].iterrows():
        item = read_item(data, row, padded)
        item = item[item != blank]
        if not item.size:
            continue
        if (item % 1 != 0).any() or item.min() < 0 or (
            item.max() >= MOST_KINDS
        ):
            return None
        ends += [float(item.min()), float(item.max())]

    return int(min(ends)), int(max(ends))


def point_integers(data: Any, trait: Mapping) -> Optional[dict]:
    """
    点群の点ごとの値が, 0 以上の整数だけのときに, 番号の数と, 種類の番号に見えるかを
    返す関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data (点群)
    trait: Mapping
        点ごとの値の記録 (shape と column と, あれば complex)

    Returns
    ----------
    record: Optional[dict]
        count (最大の値に 1 を足した数. 1 から始まる番号でも, そのまま使えるように)
        と guess (CLASSES か AMOUNTS. 点の並びの順には意味が無いので, 隣と同じかでな
        く名前で決める) と, 数えない所の番号とみなすものがあれば blank (BLANKS の 1
        つ. count に入れない). 1 点に 1 つの整数でないか, 全て 0 か, MOST_KINDS より多
        いか, BLANKS のほかに負の値があれば None
    """
    if trait.get("complex") or trait.get("shape", [0])[1:] != [1]:
        return None
    most = 0
    blanks: set[int] = set()

    # 少しの件にしか無い種類もあるので, 整数でない値が出るまで全て読む
    for values in read_items(data, trait["column"]):
        empty = np.isin(values, BLANKS)
        blanks |= {*values[empty].astype(int).tolist()}
        values = values[~empty]
        if (values % 1 != 0).any() or values.min(initial=0) < 0 or (
            values.max(initial=0) >= MOST_KINDS
        ):
            return None
        most = max(most, int(values.max(initial=0)))
    if not most or len(blanks) > 1:
        return None

    # -1 と 0 と 1 だけなら, 向きのことも多いので, 名前だけで見分ける
    classes = most == 1 and UNKNOWN not in blanks or (
        is_class_name(str(trait["column"]), PART_WORDS)
    )
    record = {"count": most + 1, "guess": CLASSES if classes else AMOUNTS,
              **({"blank": blanks.pop()} if blanks else {})}

    return record


def read_items(
    data: Any, column: str, most: Optional[int] = None
) -> Iterator[np.ndarray]:
    """
    組にした配列を, 件の順に 1 つずつ読む関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    column: str
        配列の場所を書いた列の名前
    most: Optional[int] = None
        読む件の数の上限 (None なら全て)

    Yields
    ----------
    values: np.ndarray
        1 件の配列 (無い件は飛ばす)
    """
    materials = importlib.import_module("ml_eda.materials")
    root = materials.material_root(data.source)
    for place in data.frame[column].dropna()[:most]:
        values = materials.read_material(
            {"kind": "array", "column": column}, place, root
        )
        yield values


def value_integers(name: str, values: pd.Series) -> Optional[dict]:
    """
    求めたい 1 件に 1 つの値が整数だけのときに, 値の数と, 種類の番号に見えるかを返す
    関数

    並びが無く, 値だけでは個数や点数と見分けられないので, 名前で見分ける. y のように正
    解だとだけ分かる名前では, 値で見分ける

    Parameters
    ----------
    name: str
        値の, フォルダかファイルに書いてあった名前
    values: pd.Series
        件ごとの値 (数か真偽)

    Returns
    ----------
    record: Optional[dict]
        name と, count (最大の値に 1 を足した数. 1 から始まる番号でも, そのまま使える
        ように) と, target_integers と同じ guess と, 0 から始まらなければ first (最小
        の値). 値が 0 以上の整数でないか, 1 つだけか, MOST_KINDS 以上の値があれば
        None
    """
    held = values.dropna().astype(float)
    if held.empty or (held % 1 != 0).any() or not (
        0 <= held.min() < held.max() < MOST_KINDS
    ):
        return None
    first, count = int(held.min()), int(held.max()) + 1
    classes = count == 2 or names_kinds(name) or (
        names_answer(name) and is_running(held, count)
    )
    record = {"name": name, "count": count,
              "guess": CLASSES if classes else AMOUNTS,
              **({"first": first} if first else {})}

    return record


def names_answer(name: str) -> bool:
    """
    正解だとだけ分かり, 何の値かは分からない名前かを返す関数

    Parameters
    ----------
    name: str
        値の, フォルダかファイルに書いてあった名前. 例: y, y_train, targets, 正解

    Returns
    ----------
    plain: bool
        ANSWER_WORDS の語があり, ほかは PLAIN_WORDS の語だけなら True (target_count
        や output_score は, 中身が分かるので False)
    """
    words = {*words_of(name)}
    plain = name in ANSWER_LETTERS or not words.isdisjoint(
        ANSWER_WORDS
    ) and words <= {*ANSWER_WORDS, *PLAIN_WORDS}

    return plain


def is_running(values: pd.Series, count: int) -> bool:
    """
    整数の値が, 種類に順に付けた番号に見えるかを返す関数

    0 から順に抜けなく付いていて, どの番号も何件もあるのは, 種類の番号であることがほ
    とんどになる. 数の差を小さくする例から始めると, 番号どうしの差を学んでいることに
    気付けないので, 個数がたまたまこの形になることより, こちらを先に防ぐ

    Parameters
    ----------
    values: pd.Series
        0 以上の整数の値 (欠けた値は除いたもの)
    count: int
        最大の値に 1 を足した数

    Returns
    ----------
    running: bool
        0 から始まり, 途中の番号に抜けが無く, 1 種類に平均 LEAST_ITEMS 件以上あれば
        True
    """
    running = values.nunique() == count and (
        len(values) >= LEAST_ITEMS * count
    )

    return running


def picked_items(data: Any, padded: Optional[Mapping]) -> list[np.ndarray]:
    """
    正解の配列を, 全体から等しい間隔で選んで読む関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    padded: Optional[Mapping]
        後ろを埋めてそろえた軸と, 元の長さの列 (padded_side の結果)

    Returns
    ----------
    items: list[np.ndarray]
        件ごとの配列 (埋めた所を除く)
    """
    rows = data.frame.dropna(subset=[TARGET_NAME])
    spots = np.unique(np.linspace(0, len(rows) - 1, PICKED).astype(int))
    items: list[np.ndarray] = []
    for spot in spots:
        items.append(read_item(data, rows.iloc[spot], padded))
        if sum(item.size for item in items) >= MOST_VALUES:
            break

    return items


def read_item(
    data: Any, row: pd.Series, padded: Optional[Mapping]
) -> np.ndarray:
    """
    正解の配列を 1 件読んで, 長さをそろえるために埋めた所を除く関数

    Parameters
    ----------
    data: Any
        ML-EDA の Data
    row: pd.Series
        件の行
    padded: Optional[Mapping]
        後ろを埋めてそろえた軸と, 元の長さの列

    Returns
    ----------
    item: np.ndarray
        1 件の配列
    """
    item = np.asarray(data.file_loader(row[TARGET_NAME]))
    if padded and pd.notna(row[padded["column"]]):
        item = item.take(range(min(
            int(row[padded["column"]]), item.shape[padded["axis"]]
        )), axis=padded["axis"])

    return item


def is_scattered(
    items: Sequence[np.ndarray], count: int, blank: Optional[int] = None
) -> bool:
    """
    隣どうしがほとんど同じ値で, 変わる所では離れた値にも移るかを返す関数

    Parameters
    ----------
    items: Sequence[np.ndarray]
        件ごとの, (チャンネル, 空間...) の整数の配列
    count: int
        値の数
    blank: Optional[int] = None
        数えない所の番号. その所と, 隣がその所の値は比べない

    Returns
    ----------
    scattered: bool
        図形や区間ごとに付けた種類の番号に見えれば True (違う値が全て blank で区切ら
        れているときも. 個数や高さなら, 隣と違う所がある)
    """
    held = np.zeros(count)
    same, total, gap = 0, 0, 0.0
    for item in items:
        if blank is not None:
            # NaN との差は NaN になるので, 隣がその所の値も除ける
            item = np.where(item == blank, np.nan, item)
        kept = item[~np.isnan(item)].astype(int)
        held += np.bincount(kept, minlength=count)
        for axis in range(1, item.ndim):
            steps = np.abs(np.diff(item, axis=axis))
            steps = steps[~np.isnan(steps)]
            same += int((steps == 0).sum())
            total += steps.size
            gap += float(steps.sum())

    # 同じ値の割合から, 2 か所を無作為に選んだときに同じになる割合と, 違うときの差
    share = held / held.sum()
    pairs = np.outer(share, share)
    gaps = np.abs(np.subtract.outer(np.arange(count), np.arange(count)))
    chance = float(np.trace(pairs))
    if total == same or chance == 1:
        return blank is not None and chance < 1
    usual = float((pairs * gaps).sum()) / (1 - chance)

    # 値の数が少ないと, 無作為に選んだ 2 つの差も 1 に近いので, 1 を引いて比べる. 見た
    # 件に 0 と 1 しか無ければ, 比べる 2 つがどちらも 0 になる. そのときも種類とみなせる
    # ように, 計算の丸めの分だけ下限を緩める
    far = gap / (total - same) - 1 >= LEAST_GAP * (usual - 1) - 1e-9
    scattered = far and (same / total - chance) / (1 - chance) >= LEAST_SAME

    return scattered


def names_kinds(name: str) -> bool:
    """
    整数だけの正解の名前が, 種類の番号を表す名前かを返す関数

    Parameters
    ----------
    name: str
        フォルダかファイルに書いてあった名前

    Returns
    ----------
    named: bool
        is_class_name か, ロボットの動作の名前なら True (整数の動作は, 止まる, 進む,
        曲がるなどの番号で, 大きさに意味は無いことが多い)
    """
    named = is_class_name(name) or action_of([name]) == name

    return named


def is_class_name(name: str, words: Collection[str] = ()) -> bool:
    """
    フォルダか配列の名前が, 種類の番号に付ける名前かを返す関数

    Parameters
    ----------
    name: str
        名前. 例: masks, gt_labels, class_ids, 正解ラベル
    words: Collection[str] = ()
        CLASS_WORDS のほかに, 種類の番号を表すとみなす語

    Returns
    ----------
    named: bool
        最後の語が種類の番号を表せば True (segment_length や classes_per_week や
        num_classes は, 長さや個数なので False)
    """
    if name.endswith(CLASS_ENDS):
        return True
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()
    found = re.findall(r"[^\W\d_]+", split)
    while found and found[-1] in TAIL_WORDS:
        found.pop()
    named = bool(found) and found[-1] in {*CLASS_WORDS, *words} and (
        COUNT_WORDS.isdisjoint(found)
    )

    return named
