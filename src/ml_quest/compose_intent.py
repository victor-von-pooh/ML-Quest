# 役割「式で組み立てる」の, 計算はできるのに, 書いた人のつもりとは違う計算に
# なる所. 学習は最後まで進み, 結果からは気付けないので, 書き出す前に伝える
import ast
from typing import Optional

from ml_quest.compose_fit import PAIRED, first_column, outer_rows
from ml_quest.compose_lines import Fault
from ml_quest.compose_names import size_text
from ml_quest.compose_numbers import arithmetic
from ml_quest.compose_repair import like_written, titled
from ml_quest.compose_search import skipped_message
from ml_quest.compose_shapes import (
    OUTSIDE, REDUCED, ROWS, ROW_WORDS, SINGLE, Shapes, Sizes, is_rows
)
from ml_quest.formula_book import STEP, Loop
from ml_quest.formula_syntax import Lister, formula_names, parse_formula

# 座標や向きの成分に多い数. この数までの並びは, 同時に進めても確認を求めない
FEW = 4

# 全ての件をまとめる関数の, 画面での呼び名 (ほかは「まとめた値」)
POOLED_WORDS = {"sum": "合計", "mean": "平均", "max": "最大", "min": "最小"}


def check_intent(shapes: Shapes) -> None:
    """
    つもりと違う計算になる所を, 直す所か確認を求める所に足す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    for loop in shapes.book.loops.values():
        check_steps(shapes, loop)
    if reading.faults:
        return
    outer = Shapes(reading, shapes.data, OUTSIDE)
    trees = {(place, name): parse_formula(item["formula"], reading.models,
                                          True)
             for place in ("terms", "measures")
             for name, item in getattr(reading, place).items()}
    rows = {("names", name): outer.book.rows[name]
            for name in outer_rows(outer.book, trees.values())
            if name in reading.values}
    for (place, name), tree in {**trees, **rows}.items():
        message, wrong = next(filter(None, (
            pooled_message(outer, tree, node, place, name)
            for node in ast.walk(tree)
        )), ""), True
        if place == "terms" and not message:
            message, wrong = lasting_message(outer, tree, name)
        if not message:
            message, wrong = skipped_message(outer, tree), False
        if message:
            number, shown = reading.lines[(place, name)]
            (reading.faults if wrong else reading.notes).append(
                Fault(place, number, shown, message)
            )


def check_steps(shapes: Shapes, loop: Loop) -> None:
    """
    1 回に 1 つずつ使う並びを, 毎回まとめて使っている繰り返しを伝える関数

    「v: 40 回, 始め 0, 次 v + dt * a」の a が 40 個の並びだと, 一定の a で動く
    40 個を同時に進める, 別の課題になる

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    loop: Loop
        繰り返し

    Returns
    ----------
    None
    """
    reading, book = shapes.reading, shapes.book
    outer = Shapes(reading, shapes.data, OUTSIDE)
    starts = {name: outer.tree(tree) for name, tree in loop.starts.items()}

    # 1 回目の計算の大きさ (進めた後の大きさを使うと, 広がった状態を使うだけの
    # 行まで伝えてしまう)
    first = Shapes(reading, shapes.data, loop.name)
    first.found.update(starts)

    # 一緒に進む値は今の回の値だけなので, その値の大きさで広がるのは, 同時に進め
    # るつもりの式. 全て長さ 1 とみなして, ほかの並びで広がる所だけを探す
    alone = Shapes(reading, shapes.data, loop.name)
    alone.found.update({name: sizes and [1] * len(sizes)
                        for name, sizes in starts.items()})
    counts = (loop.steps, loop.steps + 1) if loop.steps > 1 else ()
    for name, tree in loop.nexts.items():
        after = first.tree(tree)
        seen = first if alone.tree(tree) is None else alone
        place, size = widened(starts[name], seen.tree(tree), counts)
        looped = any(STEP in book.reach(item, frozenset(loop.starts))
                     for item in formula_names(tree))
        if not place or size not in counts and (looped or size <= FEW):
            continue

        # 数が回数と同じで, step をどこにも使っていなければ, 1 回分のつもり.
        # ほかは, 初めから同時に進めるつもりのこともある. 回数の違う繰り返し
        # の状態は, 一緒に進めるつもりの書き間違い
        wide = wide_name(seen, tree, place, size)
        other = None if wide is None else book.owners.get(wide[0])
        wrong = size in counts and not looped or other is not None

        # 1 つの数でない始めの値は, 学習のコードが広げない. 同時に進めるつもりの
        # 式は, 始めの値の直し方と一緒に, 大きさの食い違いとして伝える
        if other is loop or not wrong and {*starts[name]} - {1}:
            continue
        number, shown = reading.lines[("names", name)]
        text = widened_text(starts[name], after) + (
            steps_text(loop, name, size, wide, wrong) if other is None else
            f"{wide[0]} は {other.steps} 回の繰り返しで、全ての回の値が並びま"
            f"す。一緒に進めるなら、{name} と {wide[0]} の回数を同じにしてくだ"
            f"さい。1 回分を使うなら、{wide[1]} のように番号で選びます。"
        )
        (reading.faults if wrong else reading.notes).append(
            Fault("names", number, shown, text)
        )


def widened(
    before: Sizes, after: Sizes, counts: tuple[int, ...]
) -> tuple[int, int]:
    """
    繰り返しの始めの値から次の値で, 1 つから 2 つ以上に広がった軸を返す関数

    Parameters
    ----------
    before: Sizes
        始めの値の大きさ
    after: Sizes
        次の値の大きさ
    counts: tuple[int, ...]
        先に選ぶ軸の大きさ (繰り返しの回数)

    Returns
    ----------
    place: int
        後ろから何番目の軸か (広がっていないか, 分からなければ 0)
    size: int
        軸の大きさ
    """
    if before is None or after is None:
        return 0, 0
    # 件数の軸は, 件ごとのデータを足すときに広がる
    wide = [
        (place, after[-place]) for place in range(len(after), 0, -1)
        if isinstance(after[-place], int) and after[-place] > 1
        and (len(before) < place or before[-place] == 1)
    ]
    place, size = next((item for item in wide if item[1] in counts),
                       wide[0] if wide else (0, 0))

    return place, size


def widened_text(before: list, after: list) -> str:
    """
    繰り返しで値の大きさが広がったことを伝える文を作る関数

    Parameters
    ----------
    before: list
        始めの値の大きさ
    after: list
        次の値の大きさ

    Returns
    ----------
    text: str
        例: 始めは 1 つの数なのに、次の値は 40 個並びます。
    """
    before, after = ([size if size is not None else "?" for size in sizes]
                     for sizes in (before, after))
    single = not {*before} - {1}
    text = (
        "始めは 1 つの数なのに、" if single
        else f"始めは {size_text(before)} 個なのに、"
    ) + (
        f"次の値は {after[0]} 個並びます。" if len(after) == 1
        else f"次の値は {size_text(after)} 個に広がります。"
    )

    return text


def steps_text(
    loop: Loop, name: str, size: int, wide: Optional[tuple[str, str]],
    wrong: bool
) -> str:
    """
    1 回分を使うときと, 並びを同時に進めるときの書き方の文を作る関数

    Parameters
    ----------
    loop: Loop
        繰り返し
    name: str
        進める値の名前
    size: int
        広がった軸の大きさ
    wide: Optional[tuple[str, str]]
        値を広げている並びと, その 1 回分 (名前が無ければ None)
    wrong: bool
        直す所として伝えるか (このままでもよいなら False)

    Returns
    ----------
    text: str
        書き方の文
    """
    text = "並びの 1 回分を使うなら、並びの後に [step] を付けます "
    moved = "も"
    if wide is not None:
        source, picked = wide
        text = f"{source} の 1 回分を使うなら、{picked} と書きます "
        start = written(loop.starts[name])
        moved = "を {} のように".format(
            f"{source} * 0" if start == "0" else f"{start} + {source} * 0"
        )
    text += f"({STEP} は 0 から {loop.steps - 1})。"
    if size < loop.steps:
        text += f"そのときは、並びを {loop.steps} 個に増やします。"
    text += f"{size} 個を同時に進めるなら、" + (
        f"始めの値{moved} {size} 個の並びにします。" if wrong
        else "このままで構いません。"
    )

    return text


def wide_name(
    shapes: Shapes, tree: ast.expr, place: int, size: int
) -> Optional[tuple[str, str]]:
    """
    式の中で, 値を広げている並びと, その 1 回分の書き方を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの, 1 回目の計算の大きさ
    tree: ast.expr
        次の値の式
    place: int
        広がった軸が, 後ろから何番目か
    size: int
        広がった軸の大きさ

    Returns
    ----------
    wide: Optional[tuple[str, str]]
        並びと 1 回分. 例: a, a[step] (名前の付いた並びが無ければ None)
    """
    waiting: list[ast.AST] = [tree]
    while waiting:
        node = waiting.pop(0)
        sizes = shapes.tree(node)
        if not sizes or len(sizes) < place or sizes[-place] != size:
            continue
        if isinstance(node, (ast.Name, ast.Subscript)):
            source = ast.unparse(node)
            skipped = ":, " * (len(sizes) - place)
            wide = source, f"{source}[{skipped}{STEP}]"

            return wide
        waiting += [*ast.iter_child_nodes(node)]

    return None


def compared(node: ast.AST) -> list[ast.expr]:
    """
    そろえるつもりで並べた 2 つの値を返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    pair: list[ast.expr]
        比べる記号, 引き算, mse などの loss の 2 つの値 (ほかなら空)
    """
    pair: list[ast.expr] = []
    if isinstance(node, ast.Compare):
        pair = [node.left, node.comparators[0]]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        pair = [node.left, node.right]
    elif isinstance(node, ast.Call) and node.func.id in PAIRED:
        pair = node.args[:2]

    return pair


def pooled_message(
    shapes: Shapes, tree: ast.expr, node: ast.AST, place: str, name: str
) -> str:
    """
    全体をまとめた 1 つの数を, 並んだ値の 1 つずつと比べていることを伝える関数

    「sum(p) = y」の p が 3 つの出力だと, 全ての件の合計を 1 件ずつの y と比べ
    るので, 件ごとには正しい答えでも, 件数が増えるほど条件を破る

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の全体
    node: ast.AST
        2 つの値を比べるかもしれない所
    place: str
        欄の名前
    name: str
        式の名前

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    pair = compared(node)
    given = [shapes.tree(side) for side in pair]
    side = next((index for index in range(len(pair)) if given[index] == []
                 and given[1 - index]), None)
    if side is None:
        return ""
    other, single = pair[1 - side], given[1 - side]
    listed = is_rows(single[0])
    pooled = pooled_call(shapes, pair[side], listed)
    if pooled is None or is_border(tree, node, pooled) or is_usual(
        shapes, node, pair[side], other, pooled
    ):
        return ""
    axes = pooled_axes(shapes, pooled, single)
    word = POOLED_WORDS.get(pooled.func.id, "まとめた値")
    joint = "を" if word == "まとめた値" else "の"

    # グラフのデータでは, まとめた値と比べる値が, 別のものごとのことがある
    each = ROW_WORDS.get(single[0], "件")
    whole = next((ROW_WORDS[sizes[0]] for sizes in map(
        shapes.tree, pooled.args
    ) if sizes and is_rows(sizes[0])), each)
    unit = "1 件" if single[0] == ROWS else each if listed else (
        "1 行" if axes[:1] == [1] else "1 列"
    )
    if listed:
        message = (f"{written(pooled)} は全ての{whole}{joint}{word}なので、"
                   f"{each}ごとの {written(other)} とは比べられません。")
    elif axes:
        message = (f"{written(pooled)} は全体{joint}{word}で、1 つの数です。"
                   f"{single[0]} 個並ぶ {written(other)} とは比べられません。")
    else:
        return ""
    if not axes:
        message += (
            f"{each}ごとの値どうしか、まとめた値どうしを比べてください。"
        )

        return message
    fixed = f"{written(pooled)[:-1]}, dim={axes[0]})"
    if not any(item is pooled for item in ast.walk(node)):
        message += f"{unit}ごとの{word}は、{fixed} と書きます。"

        return message
    changes = [(pooled, read_part(fixed))]
    if single[1:]:
        changes.append((other, read_part(first_column(shapes, other))))
    row = shown_row(shapes, place, name, Swapped(changes).visit(tree))
    message += f"{unit}ごとの{word}なら、「{row}」のように書きます。"
    if len(axes) > 1:
        message += f"1 列ごとなら、dim={axes[1]} にします。"

    return message


def is_border(tree: ast.expr, node: ast.AST, pooled: ast.Call) -> bool:
    """
    最大, 最小, 平均などを境目にして, 1 つずつの値との大小を見る所かを返す関数

    「mean(点数 > max(正常の点数))」は, 境目を超えた割合を数える普通の式. 式の
    全体が大小の条件なら, 件ごとにまとめるつもりの書き間違いのことがあり, 合計
    は件数が増えるほど大きくなるので, どちらも境目とはみなさない

    Parameters
    ----------
    tree: ast.expr
        式の全体
    node: ast.AST
        2 つの値を比べる所
    pooled: ast.Call
        1 つの数にまとめている所

    Returns
    ----------
    border: bool
        境目との大小を見る所なら True
    """
    border = (
        node is not tree and isinstance(node, ast.Compare)
        and not isinstance(node.ops[0], (ast.Eq, ast.NotEq))
        and pooled.func.id != "sum"
    )

    return border


def is_usual(
    shapes: Shapes, node: ast.AST, side: ast.expr, other: ast.expr,
    pooled: ast.Call
) -> bool:
    """
    まとめた値と並んだ値を比べる, 普通の計算かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        2 つの値を比べる所
    side: ast.expr
        1 つの数の側
    other: ast.expr
        並んだ値の側
    pooled: ast.Call
        1 つの数にまとめている所

    Returns
    ----------
    usual: bool
        平均にそろえる条件「u = mean(u)」, 平均で答えたときの誤差, 平均や最大
        からの差なら True
    """
    whole = pooled.func.id == "sum"
    if not isinstance(node, ast.BinOp):
        usual = not whole and set(formula_names(pooled)) == set(
            formula_names(other)
        )
        return usual
    # 引き算は, 合計をそのまま引くときだけを見る
    source = side
    while isinstance(source, ast.Name) and source.id in shapes.book.rows:
        source = shapes.book.rows[source.id]
    usual = not whole or source is not pooled

    return usual


def pooled_axes(shapes: Shapes, pooled: ast.Call, single: list) -> list[int]:
    """
    1 つだけまとめれば, 比べる値と同じ並びになる軸を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    pooled: ast.Call
        全体をまとめている所
    single: list
        比べる値の大きさ

    Returns
    ----------
    axes: list[int]
        まとめる軸 (2 つの軸のある値を, 1 列に並んだ値と比べるときだけ決まる)
    """
    sizes = shapes.tree(pooled.args[0])
    if pooled.func.id not in REDUCED or sizes is None or len(sizes) != 2 or (
        single[1:] not in ([], [1]) or single[0] in (1, None)
    ):
        return []
    axes = [axis for axis in (1, 0) if sizes[1 - axis] == single[0]]

    return axes


def read_part(text: str) -> ast.expr:
    """
    画面の書き方の式の部分を, 構文木に戻す関数

    Parameters
    ----------
    text: str
        例: sum(p^2, dim=1)

    Returns
    ----------
    node: ast.expr
        構文木
    """
    node = ast.parse(text.replace("^", "**"), mode="eval").body
    node = Lister().visit(node)

    return node


class Swapped(ast.NodeTransformer):
    def __init__(self, changes: list[tuple[ast.expr, ast.expr]]):
        # 親クラスのコンストラクタを呼び出す
        super(Swapped, self).__init__()

        # 替える前の部分と, 替えた後の部分の組を保存
        self.changes = changes

    def visit(self, node: ast.AST) -> ast.AST:
        """
        決めた部分だけを替える関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        changed: ast.AST
            替えた部分 (替えない所は, 中だけを替えたもの)
        """
        changed = next((after for before, after in self.changes
                        if before is node), None)
        if changed is None:
            changed = super(Swapped, self).visit(node)

        return changed


def shown_row(shapes: Shapes, place: str, name: str, tree: ast.expr) -> str:
    """
    式を替えた 1 行を, 書いた行の記号にそろえて作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    place: str
        欄の名前
    name: str
        式の名前
    tree: ast.expr
        替えた式の構文木

    Returns
    ----------
    row: str
        例: 需給 (p だけ): 10 * (sum(p, dim=1) = 需要[:, 0])
    """
    reading, formula = shapes.reading, written(tree)
    if place == "names":
        row = f"{name} = {formula}"
    else:
        # mse( ) のような関数 1 つには, 重みを掛けるときの括弧が要らない
        weight = getattr(reading, place)[name].get("weight", 1)
        part = formula if isinstance(tree, ast.Call) else f"({formula})"
        row = titled(reading, place, name,
                     formula if weight == 1 else f"{weight} * {part}")
    row = like_written(row, reading.lines[(place, name)][1])

    return row


def lasting_message(
    shapes: Shapes, tree: ast.expr, name: str
) -> tuple[str, bool]:
    """
    繰り返しで進めた値の, 全ての時刻の条件になっていることを伝える関数

    「着く: x = 3」の x は, 始めの値と全ての回の値が並んだもの. 最後だけのつも
    りなら, 途中も動けない別の課題になる

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        守る条件の構文木
    name: str
        式の名前

    Returns
    ----------
    message: str
        文 (1 つの値にそろえる条件でないか, 時刻ごとの値と比べていれば空)
    wrong: bool
        直す所として伝えるか (このままでもよいなら False)
    """
    if not isinstance(tree, ast.Compare) or not (
        isinstance(tree.ops[0], ast.Eq)
    ):
        return "", False
    pair = compared(tree)
    given = [shapes.tree(side) for side in pair]
    found = next(((index, loop) for index in (0, 1)
                  for loop in shapes.book.loops.values()
                  if None not in given and given[index]
                  and given[index][0] == loop.steps + 1
                  and len(given[1 - index]) < len(given[index])
                  and used_states(shapes, pair[index], loop)), None)
    if found is None:
        return "", False
    side, loop = found
    moved, goal = pair[side], pair[1 - side]
    last = shown_row(shapes, "terms", name, Swapped([
        (moved, last_value(moved))
    ]).visit(tree))
    message = (
        f"{written(moved)} は、始めの値と {loop.steps} 回分の値の並びです。こ"
        f"の式は、全ての時刻で {written(goal)} にする条件になります。"
    )

    # 始めの値が違う数だと, どう動かしても守れない
    begun = loop.starts.get(moved.id) if isinstance(moved, ast.Name) else None
    numbers = [None if item is None else known_number(shapes, item)
               for item in (begun, goal)]
    wrong = None not in numbers and numbers[0] != numbers[1]
    if wrong:
        message += (f"始めの値が {written(begun)} なので、この条件は守れませ"
                    f"ん。最後の時刻だけなら、「{last}」と書きます。")
    else:
        message += (f"最後の時刻だけなら、「{last}」と書きます。全ての時刻で守"
                    "るなら、このままで構いません。")

    return message, wrong


def used_states(shapes: Shapes, tree: ast.expr, loop: Loop) -> bool:
    """
    式が, 繰り返しで進めた値を使うかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木
    loop: Loop
        繰り返し

    Returns
    ----------
    used: bool
        途中の量をたどって, 繰り返しの状態に着けば True
    """
    waiting, seen = formula_names(tree), set()
    while waiting:
        name = waiting.pop()
        if name in loop.starts:
            return True
        if name not in seen and name in shapes.book.rows:
            waiting += formula_names(shapes.book.rows[name])
        seen.add(name)

    return False


def last_value(node: ast.expr) -> ast.expr:
    """
    全ての時刻が並んだ値から, 最後の時刻を選ぶ式を作る関数

    Parameters
    ----------
    node: ast.expr
        全ての時刻の値. 例: x, x[:, 0]

    Returns
    ----------
    chosen: ast.expr
        例: x[-1], x[-1, 0]
    """
    last = ast.parse("-1", mode="eval").body
    index = node.slice if isinstance(node, ast.Subscript) else None
    if isinstance(index, ast.Tuple) and isinstance(
        index.elts[0], ast.Slice
    ) and ast.unparse(index.elts[0]) == ":":
        chosen = ast.Subscript(
            value=node.value, slice=ast.Tuple([last, *index.elts[1:]]),
            ctx=ast.Load()
        )
    else:
        chosen = ast.Subscript(value=node, slice=last, ctx=ast.Load())

    return chosen


def known_number(shapes: Shapes, tree: ast.expr) -> Optional[float]:
    """
    書いた数か, 決まっている値の名前だけの式の数を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    number: Optional[float]
        数 (計算するまで分からなければ None)
    """
    number = shapes.reading.constants.get(tree.id) if (
        isinstance(tree, ast.Name)
    ) else arithmetic(tree)
    if not isinstance(number, (int, float)):
        number = None

    return number


def pooled_call(
    shapes: Shapes, tree: ast.expr, listed: bool
) -> Optional[ast.Call]:
    """
    並んだ値の全体を, 1 つの数にまとめている所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        1 つの数になる式
    listed: bool
        件ごとに並んだ値をまとめる所だけを探すか

    Returns
    ----------
    call: Optional[ast.Call]
        まとめる関数の呼び出し (途中の量の式の中も探す. 無ければ None)
    """
    waiting: list[ast.AST] = [tree]
    seen: set[str] = set()
    while waiting:
        node = waiting.pop(0)
        if isinstance(node, ast.Name):
            if node.id in shapes.book.rows and node.id not in seen:
                seen.add(node.id)
                waiting.append(shapes.book.rows[node.id])
            continue
        if isinstance(node, ast.Call) and not node.keywords and (
            node.func.id in SINGLE
            or node.func.id in REDUCED and len(node.args) == 1
        ) and (not listed or any(
            is_rows((shapes.tree(item) or [None])[0]) for item in node.args
        )):
            return node
        # x[番号] の番号は, どの値を選ぶかだけを決め, 値をまとめない
        waiting += [node.value] if isinstance(node, ast.Subscript) else [
            *ast.iter_child_nodes(node)
        ]

    return None


def written(node: ast.AST) -> str:
    """
    式の部分を, 画面の書き方の文字にする関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    text: str
        べき乗を ^ で書いた式
    """
    text = ast.unparse(node).replace(" ** ", "^")

    return text
