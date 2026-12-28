# 役割「式で組み立てる」の, 「=」で書いた決まった形を, 学習の前に 1 回だけ計算す
# る式で使えるようにする部品. 求める値の始めの形 (「筒 = cat(…)」と「膜: 求める
# 12x24x3, 始め 筒」) は, 「:」でも「=」でも自然に書けるので, どちらでも受け取る
import ast
from typing import Any, Container, Iterable, Mapping

from ml_quest.compose_lines import Reading, plain_numbers
from ml_quest.formula_book import draws_any, slope_names
from ml_quest.formula_syntax import (
    FormulaError, formula_names, parse_formula
)


def settle_rows(reading: Reading) -> None:
    """
    学習の前に計算する式が使う途中の量のうち, いつも同じ値のものを, 決まっている
    値に移す関数

    移すのは, 求める値の始めの値, 決まっている値, 最良の値の式が使うものだけ. ほ
    かの課題の設定は変わらない

    Parameters
    ----------
    reading: Reading
        読んだ行 (values から constants に移す)

    Returns
    ----------
    None
    """
    rows = read_trees(reading, reading.values)
    steady = steady_rows(reading, rows)
    early = {
        **{("", name): text for name, text in reading.constants.items()},
        **{("start", name): item.get("start")
           for name, item in reading.unknowns.items()},
        **{("known", name): item.get("known")
           for name, item in reading.measures.items()}
    }

    # 途中の量が使う途中の量も, 続けてたどる
    needed: set[str] = set()
    waiting = [*read_trees(reading, early).values()]
    while waiting:
        for name in formula_names(waiting.pop()):
            if name in steady and name not in needed:
                needed.add(name)
                waiting.append(rows[name])
    for name in [name for name in reading.values if name in needed]:
        text = reading.values.pop(name)
        numbers = plain_numbers(text)
        reading.constants[name] = text if numbers is None else numbers


def read_trees(reading: Reading, texts: Mapping[Any, Any]) -> dict:
    """
    式を読む関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    texts: Mapping[Any, Any]
        名前から, 式 (数と表は読み飛ばす)

    Returns
    ----------
    trees: dict
        名前から, 式の構文木 (読めない式は除く. 直す所は後で伝える)
    """
    trees = {}
    for name, text in texts.items():
        if not isinstance(text, str):
            continue
        try:
            trees[name] = parse_formula(text, reading.models, mixed=True)
        except FormulaError:
            continue

    return trees


def steady_rows(
    reading: Reading, rows: Mapping[str, ast.expr],
    allowed: Container[str] = ()
) -> set[str]:
    """
    いつ計算しても同じ値になる途中の量を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    rows: Mapping[str, ast.expr]
        途中の量の名前から, 式の構文木
    allowed: Container[str] = ()
        乱数や d で微分する相手でも, 除かない途中の量の名前

    Returns
    ----------
    steady: set[str]
        乱数, 求める値, モデル, データ, 座標のどれも使わず, d で微分する相手にも
        していない途中の量の名前
    """
    sloped = slope_names(every_tree(reading))
    left = {name: tree for name, tree in rows.items() if name in allowed
            or name not in sloped and not draws_any([tree])}

    # 直す所のある行の名前は, 直した後にどちらにもなるので, 妨げにしない
    settled = {*reading.constants, *reading.broken, *unread_rows(reading)}
    steady: set[str] = set()
    while True:
        more = {name for name, tree in left.items() if name not in steady
                and settled | steady >= {*formula_names(tree)}}
        if not more:
            return steady
        steady |= more


def every_tree(reading: Reading) -> Iterable[ast.expr]:
    """
    問いに書いた全ての式を読む関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    trees: Iterable[ast.expr]
        読めた式の構文木
    """
    texts = {
        **{("values", name): text for name, text in reading.values.items()},
        **{(key, name): item[key] for name, item in reading.states.items()
           for key in ("start", "next")},
        **{(part, name): item["formula"]
           for part in ("terms", "measures", "uses")
           for name, item in getattr(reading, part).items()}
    }
    trees = read_trees(reading, texts).values()

    return trees


def unread_rows(reading: Reading) -> list[str]:
    """
    式を読めない途中の量を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        名前 (直す所は, その行で伝える)
    """
    rows = read_trees(reading, reading.values)
    names = [name for name, text in reading.values.items()
             if isinstance(text, str) and name not in rows]

    return names


def moving_reason(
    reading: Reading, text: str, target: str
) -> tuple[str, str, str]:
    """
    学習の前に計算する式で使えない途中の量の, 理由と直し方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        学習の前に計算する式
    target: str
        式の呼び名. 例: x の始めの値

    Returns
    ----------
    reason: tuple[str, str, str]
        直す途中の量の名前 (式を書いた行の方を直すなら空), 文, 直した行の例.
        直し方を決められなければ, 全て空
    """
    # 式も 1 つの行として並べ, 使う途中の量をどう直せばいつも同じ値になるかを見る
    rows = {**read_trees(reading, reading.values),
            **read_trees(reading, {"": text})}
    inner = [row for row in inner_rows(rows, "") if row]
    drawn = [row for row in inner if draws_any([rows[row]])]
    sloped = [row for row in inner
              if row in slope_names(every_tree(reading))]
    row = next(iter(sloped or drawn), "")
    written = str(reading.values.get(row, "")).replace("**", "^")
    if not row or "" not in steady_rows(
        reading, rows, ("", *(sloped or drawn))
    ):
        reason = "", "", ""
    elif sloped:
        reason = "", (
            f"{row} は、d( ) で微分する相手にした量なので、{target}には使えませ"
            f"ん。「{row}の始め: {written}」の行を足して、{row} の代わりに使って"
            "ください。"
        ), ""
    else:
        # 「:」の行は学習の前に 1 回だけ計算するので, 乱数も使える
        reason = row, (
            f"{row} は、計算のたびに引き直す乱数なので、{target}には使えません。"
            "「=」を「:」に替えると、学習の前に 1 回だけ引き、ずっと同じ値を使い"
            "ます。"
        ), f"{row}: {written}"

    return reason


def inner_rows(rows: Mapping[str, ast.expr], name: str) -> list[str]:
    """
    途中の量を計算するのに使う, 途中の量を集める関数

    Parameters
    ----------
    rows: Mapping[str, ast.expr]
        途中の量の名前から, 式の構文木
    name: str
        途中の量の名前

    Returns
    ----------
    inner: list[str]
        たどった順の名前 (初めの名前を含む)
    """
    inner: list[str] = []
    waiting = [name]
    while waiting:
        row = waiting.pop()
        if row in rows and row not in inner:
            inner.append(row)
            waiting += formula_names(rows[row])

    return inner
