# 役割「式で組み立てる」の, 軸の数の違う値を計算する式の, 軸の数をそろえる部分.
# x[:, None] - k のように軸を足して書いた式は, 全ての組を計算するつもりなので, k
# の前にも軸を足す (NumPy と PyTorch の決まりと同じ計算). 表の列は件数 x 1 の表な
# ので, 件ごとに 1 つの数と計算する所では, 列の軸を外す
import ast
from dataclasses import replace
from typing import Callable, Optional

from ml_quest.compose_axis_sources import (
    added_by, is_doubtful, spread_nodes
)
from ml_quest.compose_check import Checker
from ml_quest.compose_columns import FIXED, LINE, ONE, value_view
from ml_quest.compose_fit import PAIRED, is_mixed, written_trees
from ml_quest.compose_kinds import parsed, spliced
from ml_quest.compose_shapes import Shapes, is_rows
from ml_quest.formula_syntax import List, clean_text, parse_formula

# 1 つの式の中で軸を足す回数の上限 (1 つ足すたびに, 残りの所を探し直す)
MOST_ADDED = 40

# 式の部分から, 直す値と, {} に値を入れる書き方を返す関数
Finder = Callable[[Shapes, ast.AST], Optional[tuple[ast.expr, str]]]


def aligned_formulas(
    shapes: Shapes, finder: Finder
) -> dict[tuple[str, str, str], str]:
    """
    軸の数の違う値を計算する式を, 軸の数をそろえた式に直す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (大きさのほかに直す所の無い行のもの)
    finder: Finder
        直す値を探す関数. 軸の数をそろえるなら uneven

    Returns
    ----------
    found: dict[tuple[str, str, str], str]
        欄の名前, 式の名前, 式から, 直した式 (どの組を計算するかが 1 つに決まら
        ない所を含む式と, 読めない使う値は除く)
    """
    # 読めない使う値も, 直す所を付けて行に残っている (ほかの欄の読めない式が残る間
    # は, 大きさを比べる段に進まない)
    reading, found = replace(shapes.reading, uses={
        name: item for name, item in shapes.reading.uses.items()
        if parsed(shapes.reading, item["formula"]) is not None
    }), {}
    for place, name, _, sizes, steps in written_trees(
        Shapes(reading, shapes.data, shapes.place),
        ("terms", "measures", "uses")
    ):
        state = reading.states.get(name) if place == "names" else None
        text = getattr(reading, place)[name]["formula"] if (
            place != "names"
        ) else reading.values.get(name) if state is None else (
            state["start" if steps is None else "next"]
        )
        fixed = aligned_text(sizes, text, finder) if isinstance(
            text, str
        ) else text
        if fixed != text:
            found.setdefault((place, name, text), fixed)

    return found


def aligned_text(shapes: Shapes, text: str, finder: Finder) -> str:
    """
    1 つの式の, 軸の数をそろえる関数

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    text: str
        式. 例: stack(k, dim=1)^2 + k^2
    finder: Finder
        直す値を探す関数

    Returns
    ----------
    aligned: str
        直した式. 例: stack(k, dim=1)^2 + stack(k^2, dim=0) (直す所が無ければ元
        の式)
    """
    models = shapes.reading.models
    aligned = text
    for _ in range(MOST_ADDED):
        tree = parse_formula(aligned, models, True)
        found = next(filter(None, (
            finder(shapes, item) for item in reversed(list(ast.walk(tree)))
        )), None)
        if found is None:
            break
        source, (node, form) = clean_text(aligned), found
        spot = written_span(tree, ast.parse(source, mode="eval").body, node)
        inner = source.encode()[slice(*spot)].decode()
        aligned = spliced(aligned, {spot: form.format(inner)}).replace(
            "**", "^"
        )

    return aligned


def written_span(
    tree: ast.AST, written: ast.AST, node: ast.AST
) -> Optional[tuple[int, int]]:
    """
    式の部分が, 書いた文の何バイト目から何バイト目かを返す関数

    [ ] で選ぶ所と値の並びは, 式を読むときに作り直すので, 位置が残っていない. 読
    んだままの構文木を並べてたどる

    Parameters
    ----------
    tree: ast.AST
        parse_formula が返した構文木
    written: ast.AST
        同じ式の, 読んだままの構文木
    node: ast.AST
        tree の中の, 位置を知りたい部分

    Returns
    ----------
    spot: Optional[tuple[int, int]]
        始めと終わり (tree の中に無ければ None)
    """
    if tree is node:
        return written.col_offset, written.end_col_offset
    pairs = zip(tree.args, written.elts) if isinstance(tree, List) else zip(
        ast.iter_child_nodes(tree), ast.iter_child_nodes(written)
    )
    spot = next(filter(None, (
        written_span(part, other, node) for part, other in pairs
    )), None)

    return spot


def uneven(
    checker: Checker, shapes: Shapes, node: ast.AST
) -> Optional[tuple[ast.expr, str]]:
    """
    軸の数をそろえるために直す値と, 直し方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        その場所での名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    found: Optional[tuple[ast.expr, str]]
        直す値と, {} に値を入れる書き方 (軸の数が合っているか, どの組を計算する
        かが 1 つに決まらなければ None)
    """
    strict = isinstance(node, ast.Call) and node.func.id in PAIRED
    nodes = node.args if strict else spread_nodes(node)
    given = [shapes.tree(item) for item in nodes]
    for few, count in zip(nodes, given):
        for wide, sizes in zip(nodes, given):
            if not count or not sizes or not is_mixed(count, sizes) or (
                len(count) > len(sizes)
            ):
                continue
            if is_rows(count[0]) and sizes == [*count, 1] and not added_by(
                shapes, wide, len(sizes)
            ):
                return wide, lined_form(wide)
            if not strict and is_paired(shapes, wide, count, sizes):
                # 表の列は, 1 次元の配列として, 最後の軸にそろえる
                view = value_view(checker, few)
                if view not in (LINE, FIXED, ONE) or is_doubtful(
                    shapes, wide, few, view == LINE
                ):
                    return None
                return few, lined_form(few) if view == LINE else (
                    "stack({}, dim=0)"
                )

    return None


def lined_form(node: ast.expr) -> str:
    """
    件数 x 1 の値から, 列の軸を外す書き方を返す関数

    Parameters
    ----------
    node: ast.expr
        値の構文木

    Returns
    ----------
    form: str
        {} に値を入れる書き方 (計算の途中の値なら, 括弧で囲む)
    """
    simple = isinstance(node, (ast.Name, ast.Call))
    form = "{}[:, 0]" if simple else "({})[:, 0]"

    return form


def is_paired(
    shapes: Shapes, wide: ast.expr, count: list, sizes: list
) -> bool:
    """
    全ての組を計算するつもりの式と言い切れるかを返す関数

    モデルの出力や, 1 列の表と並びの計算は, 1 つずつ計算するつもりの式の書き間違
    いのことがあるので, 式の中で長さ 1 の軸を足した値だけを, 組のつもりと読む

    Parameters
    ----------
    shapes: Shapes
        その場所での名前ごとの大きさ
    wide: ast.expr
        軸の多い値
    count: list
        軸の少ない値の大きさ
    sizes: list
        軸の多い値の大きさ

    Returns
    ----------
    paired: bool
        言い切れるなら True
    """
    made = added_by(shapes, wide, len(sizes))

    # reshape(x, 30, 1) は, 1 列の表を作る書き方でもある. 並びの数が同じなら, ど
    # ちらのつもりかを言い切れない
    numbers = [size for size in (*count, *sizes) if size != 1]
    paired = made == "stack" or bool(made) and not any(
        size is None or is_rows(size) for size in numbers
    ) and count[0] not in sizes[:-len(count)]

    return paired
