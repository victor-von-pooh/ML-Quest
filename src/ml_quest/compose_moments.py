# 役割「式で組み立てる」の, 学習の途中のどの時点の結果を残すかの確かめ. 「最良の
# 時点を選ぶ」を使えない課題は, 書き出す前に伝える. ML-Found が学習の前に測って決
# める所は, 止めずに確認を求める
from typing import Iterable, Mapping

from ml_quest.compose_joined import has_rows
from ml_quest.compose_lines import (
    BEST_MARK, Reading, plain_line, split_title, without_note
)
from ml_quest.compose_search import is_searched
from ml_quest.compose_shapes import Shapes
from ml_quest.compose_starts import starts_count
from ml_quest.formula_syntax import DRAWS, parse_formula, relation_of

# 印を消した後の行が, 結果の表に残ることの説明
KEPT = "消しても、この値は結果の表に出ます。"


def limits_of(reading: Reading) -> list[str]:
    """
    守る条件の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    limits: list[str]
        =, <=, >= のある式の名前
    """
    limits = [name for name, item in reading.terms.items()
              if relation_of(parse_formula(item["formula"], reading.models))]

    return limits


def steady_limits(
    reading: Reading, used: Mapping[tuple[str, str], set[str]],
    data: Iterable[str]
) -> list[str]:
    """
    学習の間いつも同じ条件になる, 守る条件の名前を返す関数

    1 つでもあると, ML-Found は最後の時点の結果を使うと決めていて, 最良の時点を
    選ぶ設定を断る

    Parameters
    ----------
    reading: Reading
        読んだ行
    used: Mapping[tuple[str, str], set[str]]
        欄 (terms か measures) と式の名前から, 式の計算に要る全ての名前
    data: Iterable[str]
        データの名前

    Returns
    ----------
    steady: list[str]
        範囲の点, モデル, データ, 文, 更新のたびに引く乱数のどれも使わない条件
    """
    moving = {*reading.places, *reading.models, *data, *DRAWS, *(
        name + ending for name in reading.sequences
        for ending in ("", "_mask", "_labels")
    )}
    steady = [name for name in limits_of(reading)
              if not used["terms", name] & moving]

    return steady


def growing_limits(
    shapes: Shapes, used: Mapping[tuple[str, str], set[str]]
) -> list[str]:
    """
    ML-Found が, 守らせる強さを学習しながら上げることのある条件の名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    used: Mapping[tuple[str, str], set[str]]
        欄 (terms か measures) と式の名前から, 式の計算に要る全ての名前

    Returns
    ----------
    growing: list[str]
        小さくする式と一緒に書いた, 重みの無い条件. 1 件ごとにデータと等しくす
        る条件は, 測った値に合わせる式として扱われるので除く
    """
    reading, data = shapes.reading, {*shapes.data}
    limits = limits_of(reading)
    special = (
        is_searched(reading) or reading.sequences or starts_count(reading) > 1
        or any("stop" in used["terms", name] for name in reading.terms)
    )
    if special or len(limits) == len(reading.terms):
        return []
    growing = []
    for name in limits:
        item = reading.terms[name]
        tree = parse_formula(item["formula"], reading.models)
        fitted = relation_of(tree) == "==" and used["terms", name] & data and (
            any(has_rows(shapes, side, 0)
                for side in (tree.left, *tree.comparators))
        )
        if "weight" not in item and not fitted:
            growing.append(name)

    return growing


def unmarked(reading: Reading, name: str) -> str:
    """
    「最良の時点を選ぶ」だけを消した行の例を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        「最良の時点を選ぶ」と書いた値の名前

    Returns
    ----------
    example: str
        直した行
    """
    number, shown = reading.lines["measures", name]
    title, formula = split_title(plain_line(shown), number)
    example = f"{without_note(title, BEST_MARK)}: {formula}"

    return example


def moment_faults(
    reading: Reading, steady: list[str]
) -> list[tuple[str, str, str]]:
    """
    「最良の時点を選ぶ」と書いた行の, 直す所を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ほかに直す所の無いもの)
    steady: list[str]
        学習の間いつも同じ条件になる, 守る条件の名前

    Returns
    ----------
    faults: list[tuple[str, str, str]]
        値の名前, 直す所の文, 直した行の例 (直す所が無ければ空)
    """
    marked = reading.marked
    if marked and steady:
        faults = [(name, (
            f"守る条件「{steady[0]}」がある課題では、「最良の時点を選ぶ」は使え"
            "ません。学習の途中には、条件を破ったまま値が良くなる時点があるの"
            "で、いつも最後の時点の結果を使います。「最良の時点を選ぶ」を消して"
            f"ください。{KEPT}"
        ), unmarked(reading, name)) for name in marked]
    elif len(marked) > 1:
        first, *others = marked
        number, _ = reading.lines["measures", first]
        faults = [(name, (
            "「最良の時点を選ぶ」を書けるのは 1 行だけです。学習の途中のどの時"
            f"点の結果を残すかは、1 つの値で決めるためです。{number} 行目の「"
            f"{first}」にも書いてあるので、どの値で選ぶかを 1 つに決めて、ほか"
            f"の行からは「最良の時点を選ぶ」を消してください。{KEPT}"
        ), unmarked(reading, name)) for name in others]
    else:
        faults = []

    return faults


def moment_note(growing: list[str]) -> str:
    """
    「最良の時点を選ぶ」が使われないことがある課題で, 確認を求める文を作る関数

    Parameters
    ----------
    growing: list[str]
        守らせる強さを学習しながら上げることのある条件の名前

    Returns
    ----------
    message: str
        どの時点の結果を使うかの文 (条件が無ければ空)
    """
    message = (
        f"守る条件「{growing[0]}」の強さを学習しながら上げるときは、「最良の時"
        "点を選ぶ」を使わず、最後の時点の結果を使います。学習の途中には、条件を"
        "破ったまま値が良くなる時点があるためです。強さを上げるかは、学習の前に"
        "測って決めます。上げないときは、この値が最も良い時点の結果を使います。"
    ) if growing else ""

    return message
