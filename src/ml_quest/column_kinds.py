# 表の文字の列 (材質, 地点, 選手の名前など) を, 式の中で番号として使うための, 種
# 類の並び. 並びの中の位置が番号になる. 番号の決め方が画面と書き出したデータで違
# うと, 別の種類の値を使ったまま学習が終わるので, 並びはデータを入れたときに 1 度
# だけ決めて問題の設定に残し, データの分析の手順にも同じ並びを渡す. 文の列も, 公開
# の文のモデルに渡せるように, 文の長さと同じ文の多さを残す
import math
from typing import Any, Iterable, Mapping

import pandas as pd

from ml_quest.compose_names import MAX_NAMES, column_names

# 1 つの種類の文字の数の上限. 長い文は, 同じ文が何度も出てきても種類とはみなさな
# い
LONGEST_NAME = 100

# 種類の少ない方の列のうち, この割合以上がもう一方の列にもあれば, 同じものの名前
# とみなす
SHARED = 0.5

# 数の列の平均を残す, 平均の大きさの下限と上限. 求める値は 0 から学び始めるの
# で, 0 に近い平均には始めの値が要らない. 上限を超える数は, 1 の位まで表せない
LOW_LEVEL, HIGH_LEVEL = 2, 10 ** 15


def listed_kinds(values: pd.Series) -> list[str]:
    """
    文字の列の, 種類の並びを返す関数

    Parameters
    ----------
    values: pd.Series
        列の値

    Returns
    ----------
    names: list[str]
        文字の順に並べた種類 (数の混ざる列, 1 種類だけの列, どの行も違う値の列,
        種類が多すぎる列, 長い文の列では空)
    """
    held = values.dropna()
    if not held.map(lambda value: isinstance(value, str)).all():
        return []
    names = sorted(held.unique().tolist())
    usable = 2 <= len(names) <= MAX_NAMES and len(names) < len(held) and (
        max(map(len, names)) <= LONGEST_NAME
    )

    return names if usable else []


def text_facts(values: pd.Series) -> dict[str, Any]:
    """
    文字の列を公開の文のモデルに渡すときに要る, 文の長さと重なりを数える関数

    Parameters
    ----------
    values: pd.Series
        列の値

    Returns
    ----------
    facts: dict[str, Any]
        longest (一番長い文の文字の数), different (違う文の数), alike (2 つの件を
        選んだときに同じ文になる割合)
    """
    held = values.dropna().astype(str)
    counts, total = held.value_counts(), len(held)
    pairs = int((counts * (counts - 1)).sum())
    facts = {
        "longest": int(held.map(len).max()) if total else 0,
        "different": len(counts),
        "alike": round(pairs / max(total * (total - 1), 1), 6)
    }

    return facts


def shared_kinds(found: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """
    同じものの名前が入った列どうしの, 種類の並びをそろえる関数

    「勝った選手」と「負けた選手」に別々の番号を付けると, 強さ[勝った選手] と
    強さ[負けた選手] の同じ番号が, 違う選手を指す

    Parameters
    ----------
    found: Mapping[str, list[str]]
        列の名前から, 種類の並び

    Returns
    ----------
    shared: dict[str, list[str]]
        列の名前から, そろえた並び (合わせると種類が多すぎる列は除く)
    """
    groups: list[tuple[list[str], set[str]]] = []
    for column, names in found.items():
        columns, kinds = [column], set(names)
        near = [group for group in groups if len(group[1] & kinds)
                >= SHARED * min(len(group[1]), len(kinds))]
        for group in near:
            groups.remove(group)
            columns, kinds = [*group[0], *columns], kinds | group[1]
        groups.append((columns, kinds))
    listed = {column: sorted(kinds) for columns, kinds in groups
              for column in columns if len(kinds) <= MAX_NAMES}
    shared = {column: listed[column] for column in found if column in listed}

    return shared


def kind_traits(
    frame: pd.DataFrame, columns: Iterable[str]
) -> dict[str, dict]:
    """
    表の文字の列の, 式で番号として使うための記録を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    columns: Iterable[str]
        文字の列の名前

    Returns
    ----------
    traits: dict[str, dict]
        列の名前から, kinds (種類の数) と names (種類の並び. 位置が番号). 番号を
        付けない列では, 代わりに text (True). どちらにも, text_facts の値と, 値の
        無い行があれば lacking (True)
    """
    listed = {column: listed_kinds(frame[column]) for column in columns}
    shared = shared_kinds({column: names for column, names in listed.items()
                           if names})
    traits = {
        column: {
            **({"kinds": len(shared[column]), "names": shared[column]}
               if column in shared else {"text": True}),
            **text_facts(frame[column]),
            **({"lacking": True} if frame[column].isna().any() else {})
        } for column in listed
    }

    return traits


def column_levels(
    frame: pd.DataFrame, columns: Iterable[Any]
) -> dict[str, int]:
    """
    0 から離れた値の数の列の, 大体の平均を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    columns: Iterable[Any]
        数の列の名前 (数を文字として読んだ列も渡せる)

    Returns
    ----------
    levels: dict[str, int]
        列の名前から, 平均を 1 の位に丸めた数 (0 に近い列は入れない)
    """
    levels = {}
    for column in columns:
        mean = float(pd.to_numeric(frame[column], errors="coerce").mean())
        if math.isfinite(mean) and (
            LOW_LEVEL <= abs(round(mean)) < HIGH_LEVEL
        ):
            levels[str(column)] = round(mean)

    return levels


def table_traits(
    columns: Iterable[Any], kinds: Mapping[str, dict]
) -> dict[str, dict]:
    """
    表の文字の列の記録を, 式で使う名前から引けるようにする関数

    Parameters
    ----------
    columns: Iterable[Any]
        表の全ての列の名前
    kinds: Mapping[str, dict]
        kind_traits の結果

    Returns
    ----------
    traits: dict[str, dict]
        式で使う名前から, column (列の名前) と, 番号を付ける列なら shape (1 件に
        1 つの番号) と, kind_traits の記録
    """
    names = column_names([str(column) for column in columns])
    traits = {
        name: {**({"shape": [1]} if "names" in kinds[column] else {}),
               "column": column, **kinds[column]}
        for name, column in names.items() if column in kinds
    }

    return traits


def beside_kinds(
    shapes: Mapping[str, dict], kinds: Mapping[str, dict]
) -> dict[str, dict]:
    """
    画像や音声と一緒に置いた表の文字の列を, 式で使える記録に替える関数

    Parameters
    ----------
    shapes: Mapping[str, dict]
        content_shapes の結果
    kinds: Mapping[str, dict]
        kind_traits の結果

    Returns
    ----------
    traits: dict[str, dict]
        同じ名前から, 文字の列に kind_traits の記録を足したもの. 番号を付ける列で
        は, text の代わりに shape, kinds, names を入れる
    """
    traits = {}
    for name, trait in shapes.items():
        held = kinds.get(trait.get("column")) if trait.get("text") else None
        kept = {key: value for key, value in trait.items() if key != "text"}
        traits[name] = trait if held is None else {
            **({"shape": [1]} if "names" in held else {}), **kept, **held
        }

    return traits
