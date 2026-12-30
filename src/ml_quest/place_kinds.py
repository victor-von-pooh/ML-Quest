# 正解の配列と点ごとの値に入った整数が, 場所ごとの種類の番号か, 大きさに意味のある数
# (個数や明るさなど) かを見分ける部分. 種類の番号を数として差の 2 乗で比べると, 1 と 3
# の間の答えが 2 になり, 学べたように見えても意味が無い
import importlib
import re
from typing import Any, Collection, Iterator, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ml_quest.array_actions import action_of
from ml_quest.compose_names import TARGET_NAME

# 見分けた結果 (問いの答えの値と同じ)
CLASSES, AMOUNTS = "classes", "amounts"

# 種類の番号とみなす値の数の上限 (文字の列を番号にするときと同じ. 明るさの 0 から 255
# は, 名前によらず入らない)
MOST_KINDS = 50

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
        count (値の数. 0 から count - 1 まで) と guess (CLASSES か AMOUNTS). 値が 0
        から始まる整数でないか, 1 つだけか, MOST_KINDS より多ければ None
    """
    frame = data.frame
    ends = frame.reindex(columns=["target_min", "target_max"]).dropna()
    if "shape" not in trait or trait.get("complex") or ends.empty or (
        (ends % 1 != 0).any(axis=None)
    ):
        return None
    count = int(ends["target_max"].max()) + 1
    if ends["target_min"].min() != 0 or not 2 <= count <= MOST_KINDS or (
        getattr(data, "file_loader", None) is None
    ):
        return None
    items = picked_items(data, trait.get("padded"))
    if any((item % 1 != 0).any() for item in items):
        return None
    classes = count == 2 or names_kinds(str(trait.get("origin") or "")) or (
        is_scattered(items, count)
    )
    record = {"count": count, "guess": CLASSES if classes else AMOUNTS}

    return record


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
        く名前で決める). 1 点に 1 つの整数でないか, 全て 0 か, MOST_KINDS より多ければ
        None
    """
    if trait.get("complex") or trait.get("shape", [0])[1:] != [1]:
        return None
    most = 0

    # 少しの件にしか無い種類もあるので, 整数でない値が出るまで全て読む
    for values in read_items(data, trait["column"]):
        if (values % 1 != 0).any() or values.min() < 0 or (
            values.max() >= MOST_KINDS
        ):
            return None
        most = max(most, int(values.max()))
    if not most:
        return None
    classes = most == 1 or is_class_name(str(trait["column"]), PART_WORDS)
    record = {"count": most + 1, "guess": CLASSES if classes else AMOUNTS}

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

    並びが無く, 値だけでは個数や点数と見分けられないので, 名前で見分ける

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
    classes = count == 2 or names_kinds(name)
    record = {"name": name, "count": count,
              "guess": CLASSES if classes else AMOUNTS,
              **({"first": first} if first else {})}

    return record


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
        row = rows.iloc[spot]
        item = np.asarray(data.file_loader(row[TARGET_NAME]))
        if padded and pd.notna(row[padded["column"]]):
            item = item.take(range(min(
                int(row[padded["column"]]), item.shape[padded["axis"]]
            )), axis=padded["axis"])
        items.append(item)
        if sum(item.size for item in items) >= MOST_VALUES:
            break

    return items


def is_scattered(items: Sequence[np.ndarray], count: int) -> bool:
    """
    隣どうしがほとんど同じ値で, 変わる所では離れた値にも移るかを返す関数

    Parameters
    ----------
    items: Sequence[np.ndarray]
        件ごとの, (チャンネル, 空間...) の整数の配列
    count: int
        値の数

    Returns
    ----------
    scattered: bool
        図形や区間ごとに付けた種類の番号に見えれば True
    """
    held = np.zeros(count)
    same, total, gap = 0, 0, 0.0
    for item in items:
        held += np.bincount(item.astype(int).ravel(), minlength=count)
        for axis in range(1, item.ndim):
            steps = np.abs(np.diff(item, axis=axis))
            same += int((steps == 0).sum())
            total += steps.size
            gap += float(steps.sum())

    # 同じ値の割合から, 2 か所を無作為に選んだときに同じになる割合と, 違うときの差
    share = held / held.sum()
    pairs = np.outer(share, share)
    gaps = np.abs(np.subtract.outer(np.arange(count), np.arange(count)))
    chance = float(np.trace(pairs))
    if total == same or chance == 1:
        return False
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
