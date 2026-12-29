# 役割「式で組み立てる」の, ぼかす広がり (blur の 2 つ目) を求める課題で, 学習が進ま
# ない始めの値. 広がりが小さすぎると blur は何もぼかさず, 少し変えても式の値が変わら
# ないので, 求める値は始めの値のまま終わる. 書き出す前に, 始めの値の書き方を伝える
import ast
import math
from typing import Callable, Iterable, Mapping, Optional

from ml_quest.compose_begin import written
from ml_quest.compose_fit import NARROW, written_trees
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_ranges import flat_numbers
from ml_quest.compose_search import is_searched
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_book import PROGRESS, Book
from ml_quest.formula_syntax import (
    List, constant_number, formula_names, parse_formula
)

# 値の下限と上限
Span = tuple[float, float]

# 学習の始めと, 学習の全体の, 進み具合の範囲
FIRST, WHOLE = (0.0, 0.0), (0.0, 1.0)

# 範囲も始めの値も無い求める値の, 始めの乱数 (標準正規分布) のばらつき
USUAL = (-1.0, 1.0)

# 1 つ目の値が大きいほど, 大きくなるか変わらない関数の計算
RISING: dict[str, Callable[[float], float]] = {
    **dict.fromkeys(("mean", "reshape", "stop"), float),
    "exp": math.exp, "tanh": math.tanh, "relu": lambda x: max(x, 0.0),
    "sqrt": lambda x: math.sqrt(max(x, 0.0)),
    "sigmoid": lambda x: 1 / (1 + math.exp(-x)),
    "softplus": lambda x: math.log1p(math.exp(x))
}

# 広がりが動かない始めの値を伝える文
STILL_TEXT = (
    "blur の広がり {width} は、{start}。広がりが {narrow} 以下の間は何もぼかさず、少"
    "し変えても式の値が変わらないので、学習しても動きません。ぼけの幅に近い値 (分か"
    "らなければ 1) から始まるように、{names} の始めの値を書いてください。"
)
LOOSE_TEXT = (
    "blur の広がり {width} は、0 より小さい値から始まることがあります。広がりが "
    "{narrow} 以下の間は何もぼかさず、少し変えても式の値が変わらないので、学習して"
    "も動きません。0 より大きい値から始まるように、{names} の範囲と始めの値を書いて"
    "ください。"
)


def check_widths(shapes: Shapes) -> None:
    """
    ぼかす広がりを求める課題で, 広がりが動かない始めの値を直す所に足す関数

    広がりのほかの所でも使う求める値は, そこから動くので伝えない. 試しながら探す課
    題は, 式の値の変わり方を使わないので伝えない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading, book = shapes.reading, shapes.book
    if is_searched(reading):
        return
    trees = [tree for _, _, tree, _, _ in written_trees(shapes, ("terms",))]
    widths = [node.args[1] for tree in trees for node in ast.walk(tree)
              if isinstance(node, ast.Call) and node.func.id == "blur"]
    moving = names_beside(reading, book) if widths else set()
    told = set()
    for width in widths:
        names = sorted(
            {found for name in formula_names(width)
             for found in {name, *book.reach(name)}} & {*reading.unknowns}
        )
        if not names or told.intersection(names) or moving.intersection(names):
            continue
        begun, during = (
            [span for span in start_spans(reading, book, width, done) if span]
            for done in (FIRST, WHOLE)
        )
        low, high = min(during, key=lambda span: span[1], default=USUAL)
        text = STILL_TEXT if high <= NARROW else LOOSE_TEXT if any(
            span[0] < 0 for span in begun
        ) else ""
        start = f"{high:g} {'' if low == high else '以下の値'}から始まり" + (
            "ます" if len(during) == 1 else "ます (一部の軸)"
        )
        message = text.format(width=written(width), start=start,
                              names="、".join(names), narrow=NARROW)
        if message:
            told.update(names)
            number, shown = reading.lines[("names", names[0])]
            reading.faults.append(Fault(
                "names", number, shown, message, width_example(
                    names[0], reading.unknowns[names[0]]
                ) if isinstance(width, ast.Name) and names == [width.id]
                else ""
            ))


def width_example(name: str, item: Mapping) -> str:
    """
    ぼかす広がりを求める行の, 範囲と始めの値を直した例を作る関数

    Parameters
    ----------
    name: str
        求める値の名前
    item: Mapping
        求める値の設定

    Returns
    ----------
    example: str
        例: 幅: 求める 1, 0.1..20, 始め 1
    """
    shape = " x ".join(map(str, item.get("shape", [1])))
    high = max(flat_numbers(item["high"])) if item.get("high") else 20
    example = f"{name}: 求める {shape}, 0.1..{max(high, 2):g}, 始め 1"

    return example


def names_beside(reading: Reading, book: Book) -> set[str]:
    """
    小さくする式で, ぼかす広がりのほかの所でも使っている名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        名前ごとの式

    Returns
    ----------
    names: set[str]
        名前 (途中の量もたどる)
    """
    names: set[str] = set()
    waiting: list[ast.AST] = [
        parse_formula(item["formula"], reading.models, True)
        for item in reading.terms.values()
    ]
    while waiting:
        node = waiting.pop()
        if isinstance(node, ast.Call) and node.func.id == "blur":
            waiting.append(node.args[0])
        elif isinstance(node, ast.Name) and node.id not in names:
            names.add(node.id)
            waiting += filter(None, [book.rows.get(node.id)])
            if node.id in book.owners:
                loop = book.owners[node.id]
                waiting += [loop.starts[node.id], loop.nexts[node.id]]
        else:
            waiting += ast.iter_child_nodes(node)

    return names


def start_spans(
    reading: Reading, book: Book, node: ast.expr, done: Span
) -> list[Optional[Span]]:
    """
    ぼかす軸ごとの広がりの, 求める値が始めの値のときの下限と上限を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        名前ごとの式
    node: ast.expr
        広がりの構文木
    done: Span
        学習の進み具合の範囲

    Returns
    ----------
    spans: list[Optional[Span]]
        1 つずつの広がりの下限と上限 (分からなければ None)
    """
    while isinstance(node, ast.Name) and node.id in book.rows:
        node = book.rows[node.id]
    start = reading.unknowns.get(node.id, {}).get("start") if isinstance(
        node, ast.Name
    ) else None
    if isinstance(start, str):
        spans = start_spans(reading, book, start_tree(reading, start), done)
    elif isinstance(start, list):
        spans = [(number, number) for number in flat_numbers(start)]
    elif isinstance(node, List) or (
        isinstance(node, ast.Call) and node.func.id == "cat"
    ):
        spans = [span for item in node.args
                 for span in start_spans(reading, book, item, done)]
    else:
        spans = [span_of(reading, book, node, done)]

    return spans


def start_tree(reading: Reading, start: str) -> ast.expr:
    """
    式で書いた始めの値の, 構文木を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    start: str
        始めの値の式

    Returns
    ----------
    tree: ast.expr
        式の構文木
    """
    tree = parse_formula(start, reading.models, True)

    return tree


def span_of(
    reading: Reading, book: Book, node: ast.expr, done: Span
) -> Optional[Span]:
    """
    求める値が始めの値のときの, 式の値の下限と上限を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        名前ごとの式
    node: ast.expr
        式の構文木
    done: Span
        学習の進み具合の範囲

    Returns
    ----------
    span: Optional[Span]
        下限と上限 (データやモデルの値で決まるなど, 分からなければ None)
    """
    number = constant_number(node)
    if number is not None:
        return number, number
    if isinstance(node, ast.Name):
        return named_span(reading, book, node.id, done)
    span = None
    parts = [
        span_of(reading, book, item, done) for item in (
            [node.left, node.right] if isinstance(node, ast.BinOp)
            else [node.operand] if isinstance(node, ast.UnaryOp)
            else [node.value] if isinstance(node, ast.Subscript)
            else node.args[:1] if isinstance(node, ast.Call) else []
        )
    ]
    if not parts or None in parts:
        return None
    low, high = parts[0]
    if isinstance(node, ast.BinOp):
        span = joined_span(node.op, parts[0], parts[1])
    elif isinstance(node, ast.UnaryOp):
        span = (-high, -low) if isinstance(node.op, ast.USub) else (low, high)
    elif isinstance(node, ast.Subscript):
        span = low, high
    elif node.func.id == "abs":
        span = (0.0 if low < 0 < high else min(abs(low), abs(high)),
                max(abs(low), abs(high)))
    elif node.func.id in RISING and max(abs(low), abs(high)) < 100:
        span = RISING[node.func.id](low), RISING[node.func.id](high)

    return span


def named_span(
    reading: Reading, book: Book, name: str, done: Span
) -> Optional[Span]:
    """
    名前の付いた値の, 学習の始めの下限と上限を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        名前ごとの式
    name: str
        値の名前
    done: Span
        学習の進み具合の範囲

    Returns
    ----------
    span: Optional[Span]
        下限と上限 (分からなければ None)
    """
    span, item = None, reading.unknowns.get(name)
    if name == PROGRESS:
        span = done
    elif name in book.rows:
        span = span_of(reading, book, book.rows[name], done)
    elif name in reading.constants:
        numbers = flat_numbers(reading.constants[name])
        span = min(numbers), max(numbers)
    elif item is not None and isinstance(item.get("start"), str):
        span = span_of(reading, book, start_tree(reading, item["start"]), done)
    elif item is not None and item.get("start") is not None:
        numbers = flat_numbers(item["start"])
        span = min(numbers), max(numbers)
    elif item is not None:
        ends = [None if item.get(end) is None else flat_numbers(item[end])
                for end in ("low", "high")]
        low = USUAL[0] if ends[0] is None else min(ends[0])
        high = USUAL[1] if ends[1] is None else max(ends[1])
        # 片側だけの範囲なら, その端から大きさ 1 ほどの所で始まる
        span = (low, max(high, low + 1)) if ends[1] is None else (
            min(low, high - 1) if ends[0] is None else low, high
        )

    return span


def joined_span(op: ast.operator, first: Span, second: Span) -> Optional[Span]:
    """
    2 つの値を足すか掛けるか割った値の, 下限と上限を返す関数

    Parameters
    ----------
    op: ast.operator
        計算の種類
    first: Span
        左の値の下限と上限
    second: Span
        右の値の下限と上限

    Returns
    ----------
    span: Optional[Span]
        下限と上限 (0 で割ることがあるか, 計算の種類が分からなければ None)
    """
    span: Optional[Span] = None
    ends: Iterable[float] = ()
    if isinstance(op, ast.Add):
        span = first[0] + second[0], first[1] + second[1]
    elif isinstance(op, ast.Sub):
        span = first[0] - second[1], first[1] - second[0]
    elif isinstance(op, ast.Mult):
        ends = [left * right for left in first for right in second]
    elif isinstance(op, ast.Div) and (second[0] > 0 or second[1] < 0):
        ends = [left / right for left in first for right in second]
    elif isinstance(op, ast.Pow) and first[0] >= 0 and (
        second[0] == second[1] > 0
    ):
        ends = [left ** second[0] for left in first]
    if ends:
        span = min(ends), max(ends)

    return span
