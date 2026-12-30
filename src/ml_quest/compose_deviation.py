# 役割「式で組み立てる」の, 潜在変数の散らばりの書き方. gauss_kl の 2 つ目は分散の
# log なのに, 潜在変数を作る式では同じ値を標準偏差の log として使うと, 止まらずに,
# 食い違う散らばりのまま学習が終わる
import ast
import math
from typing import Mapping, Optional

from ml_quest.compose_begin import every_row, written
from ml_quest.compose_shapes import Shapes, is_rows
from ml_quest.formula_syntax import parse_formula

# 標準正規分布の乱数. noise は値の形から, normal は書いた数から作る
DRAWN = ("noise", "normal")

# 括弧で囲まずに, 数を掛けられる式
SIMPLE = (ast.Name, ast.Call, ast.Subscript, ast.Constant)


def latent_message(shapes: Shapes, tree: ast.expr) -> str:
    """
    gauss_kl に渡した散らばりが, 潜在変数を作る式の散らばりと食い違うことと, sum で
    囲んでも合計にならないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        確認を求める文 (gauss_kl が無いか, 食い違わなければ空)
    """
    calls = [node for node in ast.walk(tree) if is_call(node, "gauss_kl")]
    reading = shapes.reading
    rows = every_row(reading)
    message = total_message(shapes, rows, tree)
    if message or not calls:
        return message
    products = [product for item in (*rows.values(), *(
        parse_formula(term["formula"], reading.models, True)
        for term in reading.terms.values()
    )) for product in drawn_products(rows, item)]
    for call in calls:
        spread = call.args[1]
        for product, factor in products:
            message = clash_message(rows, call, spread, product, factor)
            if message:
                return message

    return ""


def total_message(
    shapes: Shapes, rows: Mapping[str, ast.expr], tree: ast.expr
) -> str:
    """
    要素ごとの平均の gauss_kl を, sum で囲んでも合計にならないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    rows: Mapping[str, ast.expr]
        途中の量の名前から式
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        確認を求める文 (sum で囲んでいないか, 次元の数が分からなければ空)
    """
    for node in ast.walk(tree):
        if not is_call(node, "sum") or len(node.args) != 1 or not is_call(
            opened(rows, node.args[0]), "gauss_kl"
        ):
            continue
        call = opened(rows, node.args[0])
        sizes = [size for size in shapes.tree(call.args[0]) or []
                 if not is_rows(size)]
        count = math.prod(sizes) if sizes and None not in sizes else 1
        if count == 1:
            continue
        name = written(node.args[0])
        message = (
            f"{name} は要素ごとの平均で、1 つの数なので、sum で囲んでも合計にな"
            f"りません。1 件ごとに次元の合計を取るなら、{count} * {name} と書き"
            "ます。"
        )
        return message

    return ""


def clash_message(
    rows: Mapping[str, ast.expr], call: ast.Call, spread: ast.expr,
    product: ast.BinOp, factor: ast.expr
) -> str:
    """
    gauss_kl の 2 つ目と, 乱数に掛けた標準偏差が, 同じ値から作られているのに合わな
    いことを伝える関数

    Parameters
    ----------
    rows: Mapping[str, ast.expr]
        途中の量の名前から式
    call: ast.Call
        gauss_kl の呼び出し
    spread: ast.expr
        その 2 つ目 (分散の log のはずの値)
    product: ast.BinOp
        標準偏差と乱数の積
    factor: ast.expr
        標準偏差

    Returns
    ----------
    message: str
        確認を求める文 (別の値か, 食い違わなければ空)
    """
    log, deviation = opened(rows, spread), opened(rows, factor)
    same = ast.unparse(log)
    inner = opened(rows, deviation.args[0]) if is_call(deviation, "exp") else (
        None
    )
    message = ""
    if inner is not None and ast.unparse(inner) == same:
        # 潜在変数の側で, 分散の log から標準偏差を作る
        name = written(spread)
        halved = name if isinstance(spread, SIMPLE) else f"({name})"
        message = (
            f"{written(call)} は、{name} を分散の log として計算します。"
            f"{written(product)} では、{name} を標準偏差の log として使っている"
            f"ので、散らばりが合いません。{written(factor)} を "
            f"exp(0.5 * {halved}) と書くと、そろいます。"
        )
    elif ast.unparse(deviation) in (same, *(
        [ast.unparse(opened(rows, log.args[0]))] if is_call(log, "log") else []
    )):
        # 標準偏差そのものか, その log を渡している
        name = written(factor)
        message = (
            f"{written(call)} の 2 つ目には、分散の log を渡します。"
            f"{written(product)} では {name} を標準偏差として使っているので、散"
            f"らばりが合いません。gauss_kl({written(call.args[0])}, "
            f"2 * log({name})) と書くと、そろいます。"
        )

    return message


def drawn_products(
    rows: Mapping[str, ast.expr], tree: ast.expr
) -> list[tuple[ast.BinOp, ast.expr]]:
    """
    式の中の, 標準正規分布の乱数に掛けている値を集める関数

    Parameters
    ----------
    rows: Mapping[str, ast.expr]
        途中の量の名前から式
    tree: ast.expr
        式の構文木

    Returns
    ----------
    products: list[tuple[ast.BinOp, ast.expr]]
        積と, 乱数に掛けた値の組
    """
    products = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not (
            isinstance(node.op, ast.Mult)
        ):
            continue
        pair = [node.left, node.right]
        for noise, factor in (pair, pair[::-1]):
            if any(is_call(opened(rows, noise), name) for name in DRAWN):
                products.append((node, factor))

    return products


def opened(rows: Mapping[str, ast.expr], tree: ast.expr) -> ast.expr:
    """
    名前だけの式を, その名前の行に書いた式までたどる関数

    Parameters
    ----------
    rows: Mapping[str, ast.expr]
        途中の量の名前から式
    tree: ast.expr
        式の構文木

    Returns
    ----------
    source: ast.expr
        たどった先の式 (データや求める値の名前なら, そのまま)
    """
    source, seen = tree, set()
    while isinstance(source, ast.Name) and source.id in rows and (
        source.id not in seen
    ):
        seen.add(source.id)
        source = rows[source.id]

    return source


def is_call(tree: Optional[ast.expr], name: str) -> bool:
    """
    決まった名前の関数の呼び出しかを返す関数

    Parameters
    ----------
    tree: Optional[ast.expr]
        式の構文木
    name: str
        関数の名前

    Returns
    ----------
    found: bool
        その関数の呼び出しなら True
    """
    found = isinstance(tree, ast.Call) and tree.func.id == name

    return found
