# 役割「式で組み立てる」の, 計算はできるのに, 書いた人のつもりとは違う計算に
# なる所. 学習は最後まで進み, 結果からは気付けないので, 書き出す前に伝える
import ast
from typing import Optional

from ml_quest.compose_fit import first_column
from ml_quest.compose_lines import Fault
from ml_quest.compose_names import size_text
from ml_quest.compose_repair import like_written, titled
from ml_quest.compose_shapes import (
    OUTSIDE, REDUCED, ROWS, SINGLE, Shapes, Sizes
)
from ml_quest.formula_book import STEP, Loop
from ml_quest.formula_syntax import formula_names, parse_formula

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
    for place in ("terms", "measures"):
        for name, item in getattr(reading, place).items():
            tree = parse_formula(item["formula"], reading.models, True)
            message = next(filter(None, (
                pooled_message(outer, node, place, name)
                for node in ast.walk(tree) if isinstance(node, ast.Compare)
            )), "")
            if message:
                number, shown = reading.lines[(place, name)]
                reading.faults.append(Fault(place, number, shown, message))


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
    counts = (loop.steps, loop.steps + 1) if loop.steps > 1 else ()
    for name, tree in loop.nexts.items():
        after = first.tree(tree)
        place, size = widened(starts[name], after, counts)
        looped = any(STEP in book.reach(item, frozenset(loop.starts))
                     for item in formula_names(tree))
        if not place or size not in counts and (looped or size <= FEW):
            continue

        # 数が回数と同じで, step をどこにも使っていなければ, 1 回分のつもり.
        # ほかは, 初めから同時に進めるつもりのこともある. 回数の違う繰り返し
        # の状態は, 一緒に進めるつもりの書き間違い
        wide = wide_name(first, tree, place, size)
        other = None if wide is None else book.owners.get(wide[0])
        wrong = size in counts and not looped or other is not None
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


def pooled_message(
    shapes: Shapes, node: ast.Compare, place: str, name: str
) -> str:
    """
    全ての件をまとめた値を, 件ごとの値と比べていることを伝える関数

    「sum(p) = y」の p が 3 つの出力だと, 全ての件の合計を 1 件ずつの y と比べ
    るので, 件ごとには正しい答えでも, 件数が増えるほど条件を破る

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Compare
        2 つの値を比べる所
    place: str
        欄の名前 (terms か measures)
    name: str
        式の名前

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    pair = [node.left, node.comparators[0]]
    given = [shapes.tree(side) for side in pair]
    side = next((index for index in (0, 1) if given[index] == [] and (
        given[1 - index] or [None]
    )[0] == ROWS), None)
    pooled = None if side is None else pooled_call(shapes, pair[side])
    if side is None or pooled is None:
        return ""
    other, function = pair[1 - side], pooled.func.id
    inner = pooled.args[0]
    # 「u = mean(u)」は, 全ての件を平均にそろえる条件
    if function != "sum" and ast.dump(inner) == ast.dump(other):
        return ""
    word = POOLED_WORDS.get(function, "まとめた値")
    message = (
        f"{written(pooled)} は全ての件{'の' if word != 'まとめた値' else 'を'}"
        f"{word}なので、件ごとの {written(other)} とは比べられません。"
    )

    # 1 件の中でまとめる書き方は, 件ごとに 1 列に並んだ値のときだけ決まる
    sizes, single = shapes.tree(inner), given[1 - side]
    if function not in REDUCED or sizes is None or len(sizes) != 2 or (
        single[1:] not in ([], [1])
    ):
        message += "件ごとの値どうしか、まとめた値どうしを比べてください。"

        return message
    whole = written(pooled)
    single_row = f"{whole[:-1]}, dim=1)"
    if not any(item is pooled for item in ast.walk(node)):
        message += f"1 件ごとの{word}は、{single_row} と書きます。"

        return message
    fixed = [written(item) for item in pair]
    fixed[side] = fixed[side].replace(whole, single_row, 1)
    if single[1:]:
        fixed[1 - side] = first_column(other)
    mark = ast.unparse(ast.Compare(
        left=ast.Name("a"), ops=node.ops, comparators=[ast.Name("b")]
    )).split()[1]
    formula = f"{fixed[0]} {mark} {fixed[1]}"
    item = getattr(shapes.reading, place)[name]
    shown = shapes.reading.lines[(place, name)][1]
    if place == "terms":
        weight = item.get("weight", 1)
        formula = titled(
            shapes.reading, place, name,
            formula if weight == 1 else f"{weight} * ({formula})"
        )
    message += (f"1 件ごとの{word}なら、「{like_written(formula, shown)}」のよう"
                "に書きます。")

    return message


def pooled_call(shapes: Shapes, tree: ast.expr) -> Optional[ast.Call]:
    """
    件ごとの値を, 全ての件でまとめている所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        1 つの数になる式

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
        ) and any((shapes.tree(item) or [None])[0] == ROWS
                  for item in node.args):
            return node
        waiting += [*ast.iter_child_nodes(node)]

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
    text = ast.unparse(node).replace("**", "^")

    return text
