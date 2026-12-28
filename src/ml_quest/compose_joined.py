# 役割「式で組み立てる」の式のうち, 表の行の組か順に頼るもの. 学習では無作為に選
# んだ行を少しずつ渡すので, 組ごとの合計や前後の行の差は, 行がそろわないまま計算
# される. 見つけたら, 全ての行を元の順で渡す. 計算はしないので PyTorch を読まない
import ast
import contextlib
import math
from typing import Iterable, Mapping, Optional

from ml_quest.compose_laws import ORDERED_CALLS, is_whole
from ml_quest.compose_lines import Reading
from ml_quest.compose_shapes import (
    GROUPED, OUTSIDE, Shapes, is_rows, use_texts
)
from ml_quest.formula_syntax import (
    FormulaError, constant_number, formula_names, parse_formula
)

# 行の順で値が決まる関数. 並べ替え (sort) は, どの行を渡しても意味が変わらない
IN_ORDER = tuple(name for name in ORDERED_CALLS if name != "sort")


def joins_rows(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> bool:
    """
    行を組ごとにまとめる式か, 行の順に頼る式があるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所があってもよい. そのときは無いとみなす)
    data: Mapping[str, Optional[list]]
        データの名前と, 前後の行の値に付けた名前から, 1 件の形 (決まっていなけ
        れば None)

    Returns
    ----------
    joined: bool
        あれば True. 写真や音声のデータは, 並ぶ順に意味が無いので, 組の番号でま
        とめる式だけを探す. グラフのデータと文のデータは, いつもそろった形で渡す
        ので False
    """
    if reading.faults or not reading.networks or (
        reading.graph or reading.sequences
    ):
        return False

    # 表なら, どの列も 1 件に 1 つの値. 前後の何行かを 1 件に並べた値は, 表の列か
    # ら作るものなので見ない
    ordered = all(shape == [1] for name, shape in data.items()
                  if name not in reading.rows)
    fitted = [item["formula"] for item in reading.terms.values()]
    shown = [*(item["formula"] for item in reading.measures.values()),
             *use_texts(reading)]
    shapes = Shapes(reading, data, OUTSIDE)
    trees = [(shapes, tree, True) for tree in shapes.book.rows.values()]
    for texts, fits in ((fitted, True), (shown, False)):
        for text in texts:
            # 使う値の式は, 直す所を調べている途中のこともある
            with contextlib.suppress(FormulaError):
                trees.append((shapes, parse_formula(
                    text, reading.models, mixed=True
                ), fits))

    # 繰り返しの中では, 状態は 1 回分の値
    for name, loop in shapes.book.loops.items():
        inner = Shapes(reading, data, name)
        trees += [(inner, tree, True) for tree in (
            *loop.starts.values(), *loop.nexts.values()
        )]
    joined = any(
        is_joined(sizes, node, data, fits, ordered)
        for sizes, tree, fits in trees for node in ast.walk(tree)
    )

    return joined


def is_joined(
    shapes: Shapes, node: ast.AST, data: Iterable[str], fits: bool,
    ordered: bool
) -> bool:
    """
    行を組ごとにまとめるか, 行の順に頼る計算かを返す関数

    Parameters
    ----------
    shapes: Shapes
        値の大きさの計算
    node: ast.AST
        式の部分
    data: Iterable[str]
        データの名前
    fits: bool
        学習に使う式か. 確認に使う値と使う値では, 1 つの行を選ぶ f(x)[0] を数え
        ない
    ordered: bool
        行の順に頼る計算も数えるか

    Returns
    ----------
    joined: bool
        そうなら True
    """
    joined, value = False, node
    if isinstance(node, ast.Subscript):
        value = node.value
        joined = ordered and has_rows(shapes, value, 0) and picks_places(
            shapes, node.slice.elts[0] if isinstance(node.slice, ast.Tuple)
            else node.slice, fits
        )
    elif isinstance(node, ast.Call) and node.args:
        name = node.func.id
        axis = next((constant_number(item.value) for item in node.keywords
                     if item.arg == "dim"), None)
        if name in GROUPED:
            joined = not axis and any(
                has_rows(shapes, part, 0) for part in node.args[:2]
            )
        elif name in IN_ORDER:
            # between は, いつも始めの軸 (行) の間に点を足す
            last = 0 if name == "between" else -1
            joined = ordered and has_rows(
                shapes, node.args[0], last if axis is None else int(axis)
            )
        elif name == "reshape":
            joined = ordered and stacks_rows(shapes, node)
    joined = joined and any(
        set(data) & shapes.book.reach(name) for name in formula_names(value)
    )

    return joined


def has_rows(shapes: Shapes, node: ast.AST, axis: int) -> bool:
    """
    式の値の, ある軸に行が並ぶかを返す関数

    Parameters
    ----------
    shapes: Shapes
        値の大きさの計算
    node: ast.AST
        式の部分
    axis: int
        軸の番号 (負なら後ろから)

    Returns
    ----------
    found: bool
        並ぶなら True (大きさが分からなければ False)
    """
    sizes = shapes.tree(node)
    found = bool(sizes) and -len(sizes) <= axis < len(sizes) and (
        is_rows(sizes[axis])
    )

    return found


def picks_places(shapes: Shapes, index: ast.AST, fits: bool) -> bool:
    """
    行を, 何番目かで選ぶ添字かを返す関数

    Parameters
    ----------
    shapes: Shapes
        値の大きさの計算
    index: ast.AST
        [ ] の中の始めの軸
    fits: bool
        学習に使う式か. そうでなければ, 1 つの数だけの添字を数えない

    Returns
    ----------
    picks: bool
        1: のような範囲か, 決まった番号なら True. 行ごとに計算した番号や条件は,
        渡した行の中で選ぶので False
    """
    if isinstance(index, ast.Slice):
        return not is_whole(index)
    sizes = shapes.tree(index)
    picks = sizes is not None and not any(map(is_rows, sizes)) and (
        fits or constant_number(index) is None
    )

    return picks


def stacks_rows(shapes: Shapes, node: ast.Call) -> bool:
    """
    いくつかの行を 1 つに並べ直す reshape かを返す関数

    Parameters
    ----------
    shapes: Shapes
        値の大きさの計算
    node: ast.Call
        reshape の呼び出し

    Returns
    ----------
    stacks: bool
        始めの軸を除いた数の個数が, 1 行の数の個数より多くなるなら True
    """
    before, after = shapes.tree(node.args[0]), shapes.tree(node)
    known = has_rows(shapes, node.args[0], 0) and bool(after) and all(
        isinstance(size, int) for size in (*before[1:], *after[1:])
    )
    stacks = known and math.prod(after[1:]) > math.prod(before[1:])

    return stacks
