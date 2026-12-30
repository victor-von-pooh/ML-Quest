# 役割「式で組み立てる」の, 式の値の大きさの食い違い. 書き出してから学習の始め
# で止まる前に, その行で伝える. 大きさがはっきり分かる所だけを確かめる (件数や,
# データを読むまで分からない大きさは, 学習のコードが始めに確かめる)
import ast
import copy
import itertools
import math
from typing import Callable, Iterable, Mapping, Optional

from ml_quest.compose_axis_sources import marked_hint
from ml_quest.compose_begin import begun_row, written
from ml_quest.compose_kinds import kind_advice, plain_text
from ml_quest.compose_laws import column_of, followed_row, law_column
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_search import number_span
from ml_quest.compose_written_sizes import SIZED, settled_message
from ml_quest.compose_shapes import (
    GROUPED, OUTSIDE, PARTS, PER_ROWS, REDUCED, ROW_WORDS, ROWS, SAME_SIZE,
    SOLVERS, Shapes, Size, Sizes, followed, is_listed, is_placed, is_rows,
    mixes_channels, named_row, spread
)
from ml_quest.compose_sides import (
    count_message, given_message, grouped_sides_message, number_message,
    side_of, sides_message
)
from ml_quest.compose_names import PER_NAMES, is_one_network, size_text
from ml_quest.formula_book import STEP, Book, Loop
from ml_quest.formula_syntax import (
    FUNCTIONS, List, constant_number, formula_names, parse_formula
)

# 2 つの値の大きさが, 広げずにそろっている必要のある loss
PAIRED = ("mse", "mae", "huber")

# 渡す値に必要な軸の数. 1 つの数か並びを渡すと, 計算の始めに止まる
AXES = {
    **dict.fromkeys(("between", "blur", "conv", "cross", "diff", "fft", "ifft",
                     "put", "resample", "roll"), 1),
    **dict.fromkeys(("chamfer", "det", "dist", "eigh", "expm", "fft2",
                     "ifft2", "inv", "istft", "logdet", "svd", "trace",
                     "transpose"), 2)
}

# dim= を書かなければ, 最後の軸に沿って計算する関数. 表の列 (件数 x 1) にその
# まま使うと, 1 つの値だけの計算になり, エラーも出ずに進む
LAST_AXIS = ("roll", "diff", "cumsum", "sort", "argsort", "fft", "ifft",
             "softmax", "log_softmax")

# dim= で書いた軸に値が 1 つしか無いと, 何を渡しても同じ値になる関数
SETTLED = {"softmax": 1, "log_softmax": 0, "argmax": 0, "argmin": 0,
           "argsort": 0}

# blur で, 広がりが小さすぎてぼかさない値の上限と, ぼかせる軸の長さの上限 (ML-
# ModelControl の決まりと同じ)
NARROW, LONGEST = 0.025, 4096

# 範囲で選んだ所が空のときの文. mean では学習の始めに止まるが, sum では 0 に
# なって黙って進む
EMPTY_HINT = "で選べる値がありません。"

# 画素の数より小さい範囲から光線を引くときの文. 学習は止まらずに進む
PARTLY_HINT = "個だけから選んでいます。"

# 食い違いの文の終わりに付ける, 式の直し方
ALIGN_HINT = "大きさをそろえてください。"
UNEVEN = "軸の数が違うので計算できません。"
SINGLE_HINT = (
    "式の全体を、合計なら sum( )、平均なら mean( ) で囲んでください。"
)

# 全ての要素の平均を返す関数
AVERAGED = ("mse", "mae", "huber", "bce", "gauss_kl")

# いくつかの値を返す関数の, よく使う値の番号と, 番号ごとの中身
PART_TEXTS = {
    "svd": (1, "特異値は [1]、左と右の特異ベクトルは [0] と [2] です。"),
    "eigh": (0, "固有値は [0]、固有ベクトルは [1] です。"),
    "rays": (0, "光線の始点は [0]、向きは [1]、画素の色は [2] です。")
}


def misfits(shapes: Shapes, today: Optional[Shapes] = None) -> list[Fault]:
    """
    全ての式の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    today: Optional[Shapes] = None
        今のデータの形で求めた大きさ. 食い違いは shapes だけで見つけ, 繰り返し
        の文に書く大きさと直し方をここから取る (無ければ shapes から取る)

    Returns
    ----------
    found: list[Fault]
        行ごとの食い違い (無いか, 大きさが分からなければ空)
    """
    reading, book = shapes.reading, shapes.book
    outer = Shapes(reading, shapes.data, OUTSIDE)
    found, told = start_misfits(outer), set()
    for place, name, tree, sizes, steps in written_trees(shapes):
        message = misfit(sizes, tree, steps) or (
            whole_message(sizes, tree) if place != "names" else ""
        )
        if steps is not None and message.endswith(ALIGN_HINT):
            message += state_hint(sizes, tree)

        # まとまらずに残った値は, 大きさが合わない元になる
        cause = message and (single_axis_message(sizes, tree) or (
            unmerged_message(sizes, tree) if message.endswith(ALIGN_HINT)
            else ""
        ))
        if cause:
            message = message.removesuffix(ALIGN_HINT) + cause
        if message and (place, name) not in told:
            told.add((place, name))
            number, shown = reading.lines[(place, name)]
            found.append(Fault(place, number, shown, message))

    # 繰り返しの式に直す所が無ければ, 進めても大きさが変わらないか
    for loop in book.loops.values():
        names = {*loop.starts, *loop_rows(book, loop)}
        if any(("names", name) in told for name in names):
            continue
        changed = changed_states(outer, loop)
        if changed and today is not None:
            told_today = changed_states(
                Shapes(reading, today.data, OUTSIDE), loop
            )
            changed = {name: told_today.get(name, message)
                       for name, message in changed.items()}
        for name, message in changed.items():
            number, shown = reading.lines[("names", name)]
            found.append(Fault("names", number, shown, message))

    return found


def written_trees(
    shapes: Shapes, places: Iterable[str] = ("terms", "measures")
) -> list[tuple[str, str, ast.expr, Shapes, Optional[int]]]:
    """
    欄に書いた全ての式と, その計算に使う途中の量の式を並べる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    places: Iterable[str] = ("terms", "measures")
        式を読む欄

    Returns
    ----------
    trees: list[tuple[str, str, ast.expr, Shapes, Optional[int]]]
        欄の名前, 式の名前, 構文木, その場所での名前ごとの大きさ, 繰り返す回
        数 (繰り返しの中の式でなければ None). 繰り返しの中と外の両方で使う途中
        の量は, 2 回並ぶ
    """
    reading, book = shapes.reading, shapes.book

    # 繰り返しの式と, その中で使う途中の量 (今の回数の最後の値も確かめる)
    inner = {loop.name: loop_shapes(shapes, loop)
             for loop in book.loops.values()}
    trees = [("names", name, loop.nexts[name], inner[loop.name], loop.steps)
             for name, loop in book.owners.items()]
    for loop in book.loops.values():
        trees += [("names", name, book.rows[name], inner[loop.name],
                   loop.steps) for name in loop_rows(book, loop)]

    # 繰り返しの外の式
    outer = Shapes(reading, shapes.data, OUTSIDE)
    written = [(place, name, parse_formula(item["formula"], reading.models,
                                           True))
               for place in places
               for name, item in getattr(reading, place).items()]
    trees += [
        *(("names", name, loop.starts[name], outer, None)
          for name, loop in book.owners.items()),
        *((*reading.row_place(name), book.rows[name], outer, None)
          for name in outer_rows(book, [tree for _, _, tree in written])),
        *((*item, outer, None) for item in written)
    ]

    return trees


def changed_states(outer: Shapes, loop: Loop) -> dict[str, str]:
    """
    進めると大きさが変わる状態を伝える関数

    学習のコードは, 始めの値が 1 つの数のときだけ, 次の値に合わせて広げる. ほか
    の状態の大きさが変わるか, 広げた後も変わり続けると, 学習の始めに止まる

    Parameters
    ----------
    outer: Shapes
        繰り返しの外の, 名前ごとの大きさ
    loop: Loop
        繰り返し

    Returns
    ----------
    messages: dict[str, str]
        状態の名前から, 直す所の文 (大きさが変わる状態だけ)
    """
    # 互いの値を使う繰り返しは, 片方の 1 回の中でもう片方を進めるので, 外から見
    # た大きさと違う
    book, name = outer.book, next(iter(loop.starts))
    if any(
        other.name != loop.name and book.reach(name) & set(other.starts)
        and book.reach(next(iter(other.starts))) & set(loop.starts)
        for other in book.loops.values()
    ):
        return {}

    # 1 つの数で始めた状態は, 一緒に進む状態を通しても広がるので, 状態の数だけ
    # 進めてから比べる
    inner = Shapes(outer.reading, outer.data, loop.name)
    now = {name: outer.tree(tree) for name, tree in loop.starts.items()}
    single = {name for name, sizes in now.items()
              if sizes is not None and all(size == 1 for size in sizes)}
    before, after = now, now
    for _ in range(len(now) + 1):
        before = now
        inner.found = {**inner.held, **before}
        after = {name: inner.tree(tree) for name, tree in loop.nexts.items()}
        now = {name: after[name] if name in single else sizes
               for name, sizes in before.items()}
    messages = {
        name: changed_message(inner, name, tree, before[name], after[name],
                              name in single)
        for name, tree in loop.nexts.items()
    }
    for name, text in messages.items():
        begin = text and name not in single and widened_start(
            outer, loop, name, before[name], after[name]
        )
        if begin:
            messages[name] += (
                f"始めの値を「{begin}」と書くと、次の値と同じ大きさになります。"
            )
    messages = {name: text for name, text in messages.items() if text}

    return messages


def changed_message(
    inner: Shapes, name: str, tree: ast.expr, before: Sizes, after: Sizes,
    single: bool
) -> str:
    """
    1 つの状態の大きさが, 進めると変わることを伝える文を作る関数

    Parameters
    ----------
    inner: Shapes
        繰り返しの中の, 名前ごとの大きさ
    name: str
        状態の名前
    tree: ast.expr
        次の値の式
    before: Sizes
        進める前の大きさ
    after: Sizes
        進めた後の大きさ
    single: bool
        始めの値が 1 つの数か

    Returns
    ----------
    message: str
        直す所の文 (変わらないか, 大きさが分からなければ空)
    """
    # 件数の軸へ広がるのは, 1 件ごとに違う値で進める式
    if before is None or after is None or (
        len(before) == len(after) and not any(
            differ(old, new) or old == 1 and is_rows(new)
            for old, new in zip(before, after)
        )
    ):
        return ""
    shown, moved = ([size if size is not None else "?" for size in sizes]
                    for sizes in (before, after))
    sizes = (f"{size_text(shown)} から "
             f"{size_text(moved) if moved else '1 つの数'}")
    message = (
        f"進めるたびに、{name} の大きさが変わります ({sizes})。次の値は、前の値"
        "と同じ大きさにしてください。" if single else
        f"1 回進めると、{name} の大きさが変わります ({sizes})。始めの値と次の値"
        "は、同じ大きさにしてください。"
    )

    # 端に 0 を足せば変わらなくなる畳み込みには, そのまま写せる書き方を添える
    keeper = EdgeKeeper(inner)
    kept = inner.tree(keeper.visit(copy.deepcopy(tree)))
    if keeper.is_few() and kept == before:
        message += keeper.told()
    elif isinstance(tree, ast.Call) and tree.func.id == "cat" and any(
        isinstance(item, ast.Name) and item.id == name for item in tree.args
    ):
        # 全ての回の値を残すために, つないで長くする書き方
        message += (
            f"全ての回の {name} は、つながなくても残ります。繰り返しの外で "
            f"{name} と書くと、始めの値から順に並んだ値になります。"
        )

    return message


def widened_start(
    outer: Shapes, loop: Loop, name: str, before: Sizes, after: Sizes
) -> str:
    """
    始めの値を, 次の値と同じ大きさに広げる式を返す関数

    次の値を広げている値を 0 倍して足すと, 始めの値は変わらず, 大きさだけがそろう

    Parameters
    ----------
    outer: Shapes
        繰り返しの外の, 名前ごとの大きさ
    loop: Loop
        繰り返し
    name: str
        状態の名前
    before: Sizes
        始めの値の大きさ
    after: Sizes
        次の値の大きさ

    Returns
    ----------
    text: str
        始めの値の式. 足す値は少ないものから選ぶ (広げるだけではそろわないか, 広げ
        ている値に名前が無ければ空)
    """
    given = {}
    for tree in outside_values(outer.book, loop, name):
        sizes = outer.tree(tree)
        if sizes and None not in sizes:
            given[written(tree)] = sizes
    begin = written(loop.starts[name])
    for count in range(1, 4):
        for chosen in itertools.combinations(given, count):
            if spread(before, *(given[text] for text in chosen)) == after:
                return " + ".join([
                    begin, *(f"{text} * 0" for text in chosen)
                ])

    return ""


def outside_values(book: Book, loop: Loop, name: str) -> list[ast.expr]:
    """
    状態の次の値の式が使う値のうち, 繰り返しの外でも計算できるものを並べる関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    loop: Loop
        繰り返し
    name: str
        状態の名前

    Returns
    ----------
    trees: list[ast.expr]
        名前か, 名前の後の [ ] で選んだ値. 一緒に進む値は, その始めの値 (名前か,
        名前の後の [ ] だけ). 回数か状態を使う途中の量は, その式の中の値
    """
    inside, trees, seen = {*loop.starts, STEP}, [], {name}
    waiting: list[ast.AST] = [loop.nexts[name]]
    while waiting:
        node = waiting.pop(0)
        if not isinstance(node, (ast.Name, ast.Subscript)):
            called = [node.func] if isinstance(node, ast.Call) else []
            waiting += [item for item in ast.iter_child_nodes(node)
                        if item not in called]
            continue
        moved = [item for item in formula_names(node)
                 if book.reach(item, frozenset(inside)) & inside]
        if not moved:
            trees.append(node)
        for item in moved:
            if item in seen:
                continue
            seen.add(item)
            waiting += [loop.starts[item]] if item in loop.starts else (
                [book.rows[item]] if item in book.rows else []
            )

    return trees


def state_hint(shapes: Shapes, tree: ast.AST) -> str:
    """
    繰り返しの中の式で, 前の回までの値を選ぶつもりの書き方があれば, 選べるもの
    を伝える関数

    Parameters
    ----------
    shapes: Shapes
        繰り返しの中の, 名前ごとの大きさ
    tree: ast.AST
        繰り返しの次の値の式か, その中で使う途中の量

    Returns
    ----------
    hint: str
        文 (状態から範囲で選んでいなければ空)
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript) or not isinstance(
            node.value, ast.Name
        ) or node.value.id not in shapes.book.owners:
            continue
        index = node.slice
        first = index.elts[0] if isinstance(index, ast.Tuple) else index
        if isinstance(first, ast.Slice):
            state = value_text(node.value, shapes.tree(node.value))
            hint = (f"繰り返しの中で使う式の {state} は、今の回の値だけです。"
                    "前の回までの値は選べません。")
            return hint

    return ""


def loop_shapes(shapes: Shapes, loop: Loop) -> Shapes:
    """
    繰り返しの中の式を確かめる, 名前ごとの大きさを返す関数

    次の値の式に食い違いがあると, 進めた後の状態の大きさが決まらず, 食い違いそ
    のものを見つけられない. 1 回目の計算では, 状態は始めの値の大きさをしている

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    loop: Loop
        繰り返し

    Returns
    ----------
    inner: Shapes
        繰り返しの中の, 名前ごとの大きさ. 状態の大きさが決まらなければ, 始めの
        値の大きさにしたもの (始めの値が 1 つの数なら, 次の値に合わせて広がるの
        で, 決まらないまま)
    """
    inner = Shapes(shapes.reading, shapes.data, loop.name)
    sizes = [inner.named(name) for name in loop.starts]
    if all(size is not None and None not in size for size in sizes):
        return inner
    outer = Shapes(shapes.reading, shapes.data, OUTSIDE)
    inner = Shapes(shapes.reading, shapes.data, loop.name)
    inner.found.update({name: outer.tree(tree) or None
                        for name, tree in loop.starts.items()})

    return inner


def empty_slices(shapes: Shapes) -> list[Fault]:
    """
    [ ] の範囲で選んだ所が空になる式を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    found: list[Fault]
        行ごとの食い違い (無ければ空)
    """
    found = [fault for fault in misfits(shapes)
             if EMPTY_HINT in fault.message]

    return found


def start_misfits(shapes: Shapes) -> list[Fault]:
    """
    求める値と, その始めの値の式の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        繰り返しの外の, 名前ごとの大きさ

    Returns
    ----------
    found: list[Fault]
        行ごとの食い違い (無いか, 大きさが分からなければ空)
    """
    reading, found = shapes.reading, []
    for name, item in reading.unknowns.items():
        if not isinstance(item.get("start"), str) or "shape" not in item:
            continue
        tree = parse_formula(item["start"], reading.models, True)
        message, count, example = misfit(shapes, tree, None), "", ""
        sizes = shapes.tree(tree)
        whole = [*shapes.count_axis(item), *item["shape"]]
        if not message and sizes and None not in sizes and (
            len(sizes) > len(whole)
            or any(size != 1 and (
                differ(size, axis) or lacks_rows(size, axis, item)
            ) for size, axis in zip(sizes, whole[len(whole) - len(sizes):]))
        ):
            # 個数を書き忘れた行だけ, 始めの値の大きさを足した行を見せる
            count = "" if whole else count_text(reading, sizes)
            hint, example = start_hint(reading, name, tree, sizes, whole) if (
                whole
            ) else ("", "")
            message = (
                f"始めの値 {value_text(tree, sizes)} の大きさが、求める値の"
                f"大きさと合いません。{hint}" if whole else
                f"個数を書かないと 1 つの数になり、始めの値 "
                f"{value_text(tree, sizes)} が入りません。"
            )
        if message:
            number, shown = reading.lines[("names", name)]
            head, word, rest = shown.partition("求める")
            mark = "" if rest.lstrip().startswith(",") else ","
            found.append(Fault(
                "names", number, shown, message,
                f"{head}{word} {count}{mark}{rest}" if count and word
                else example
            ))

    return found


def lacks_rows(size: Size, axis: Size, item: Mapping) -> bool:
    """
    始めの値の件数の軸が, 求める値の件数でない軸に当たるかを返す関数

    Parameters
    ----------
    size: Size
        始めの値の 1 つの軸の大きさ
    axis: Size
        求める値の, 同じ位置の軸の大きさ
    item: Mapping
        求める値の設定

    Returns
    ----------
    lacks: bool
        件数の軸が, 長さ 1 の軸か, 1 件ごとに求める値の中の軸に当たれば True. 求
        める数を書いた軸は, 件数と同じ数かもしれないので False
    """
    lacks = is_rows(size) and not is_rows(axis) and (
        axis == 1 or bool(item.get("each"))
    )

    return lacks


def count_text(reading: Reading, sizes: list[Size]) -> str:
    """
    始めの値の大きさを, 求める値の個数の書き方にする関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    sizes: list[Size]
        始めの値の大きさ (件数の軸を含む)

    Returns
    ----------
    text: str
        例: 件ごと x 2 (件数の軸が初めの 1 つでないか, 件が頂点や辺なら空)
    """
    first, *rest = sizes
    if any(map(is_rows, rest)) or is_rows(first) and reading.graph:
        text = ""
    else:
        text = size_text(["件ごと" if is_rows(first) else first, *rest])

    return text


def start_hint(
    reading: Reading, name: str, tree: ast.expr, sizes: Sizes,
    whole: list[Size]
) -> tuple[str, str]:
    """
    大きさの合わない始めの値の, 直し方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        求める値の名前
    tree: ast.expr
        始めの値の式の構文木
    sizes: Sizes
        始めの値の大きさ (全ての軸がはっきり分かるもの)
    whole: list[Size]
        求める値の大きさ (件数の軸を含む)

    Returns
    ----------
    hint: tuple[str, str]
        直し方の文と, 直した行の例 (例を作れなければ空)
    """
    # 表の列は, 1 行に 1 つの値でも (件数 x 1) で渡る
    if len(whole) == 1 and len(sizes) == 2 and sizes[1] == 1 and (
        is_rows(sizes[0])
    ):
        column = ast.parse("a[:, 0]", mode="eval").body
        column.value = tree
        hint = (
            "表の列は、1 列だけの表として渡すので、[:, 0] で値の並びにしてくださ"
            "い。"
        ), begun_row(reading, name, written(column))
    else:
        hint = (
            f"求める値の個数 ({size_text(whole)}) か、始めの値の式を直してくださ"
            "い。"
        ), ""

    return hint


def loop_rows(book: Book, loop: Loop) -> list[str]:
    """
    繰り返しの次の値の式が使う途中の量を, たどって集める関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    loop: Loop
        繰り返し

    Returns
    ----------
    rows: list[str]
        途中の量の名前
    """
    waiting = [name for tree in loop.nexts.values()
               for name in formula_names(tree)]
    rows: list[str] = []
    while waiting:
        name = waiting.pop()
        if name in book.rows and name not in rows:
            rows.append(name)
            waiting += formula_names(book.rows[name])

    return rows


def outer_rows(book: Book, trees: Iterable[ast.expr]) -> list[str]:
    """
    繰り返しの外で計算する途中の量を, 式からたどって集める関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    trees: Iterable[ast.expr]
        小さくするものと, 確認に使う値の構文木

    Returns
    ----------
    rows: list[str]
        途中の量の名前 (繰り返しの次の値の式だけで使うものは入らない)
    """
    seen: dict[str, None] = {}
    waiting = [name for tree in trees for name in formula_names(tree)]
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen[name] = None
        loop = book.owners.get(name)
        owner = book.outputs.get(name, name)
        inner = [book.rows[name]] if name in book.rows else (
            list(loop.starts.values()) if loop is not None else []
        )
        waiting += [*(item for tree in inner for item in formula_names(tree)),
                    *book.models.get(owner, ())]
    rows = [name for name in seen if name in book.rows]

    return rows


def misfit(shapes: Shapes, tree: ast.AST, steps: Optional[int]) -> str:
    """
    1 つの式の中で, 大きさの合わない所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        式の構文木
    steps: Optional[int]
        繰り返す回数 (繰り返しの中の式でなければ None)

    Returns
    ----------
    message: str
        直す所の文 (無いか, 大きさが分からなければ空)
    """
    chosen = [node.value for node in ast.walk(tree)
              if isinstance(node, ast.Subscript)]
    called = [node.func for node in ast.walk(tree)
              if isinstance(node, ast.Call)]
    reading = shapes.reading
    for node in reversed(list(ast.walk(tree))):
        message = "" if node is tree or node in chosen else (
            parts_message(shapes, node)
        )
        if message:
            return message
        if isinstance(node, ast.BinOp):
            pair = [node.left, node.right]
            message = (
                product_message(shapes, *pair)
                if isinstance(node.op, ast.MatMult)
                else spread_message(shapes, pair)
            )
        elif isinstance(node, ast.Compare):
            message = spread_message(shapes, [node.left, *node.comparators])
        elif isinstance(node, ast.Subscript):
            message = index_message(shapes, node, steps)
        elif isinstance(node, ast.Call):
            message = call_message(shapes, node)
        elif isinstance(node, ast.Name) and node not in called and (
            node.id in reading.models or node.id in reading.outputs
        ):
            # 名前だけで書いたモデルには, モデルの行に書いた値を渡す
            owner = reading.outputs.get(node.id, node.id)
            message = given_message(shapes, owner, [
                ast.Name(id=name)
                for name in reading.models[owner].get("inputs") or []
            ])
        else:
            message = ""
        if message:
            return message

    return ""


def parts_source(
    shapes: Shapes, node: ast.AST
) -> tuple[Optional[ast.Call], Optional[ast.Subscript]]:
    """
    いくつかの値を返す関数の呼び出しを, 名前と範囲をたどって探す関数

    範囲で選んでも値の組のままなので, 1 つの値にはならない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    call: Optional[ast.Call]
        関数の呼び出し (1 つの値なら None)
    ranged: Optional[ast.Subscript]
        範囲で選んだ所 (無ければ None)
    """
    source, ranged = node, None
    while True:
        if isinstance(source, ast.Name) and source.id in shapes.book.rows:
            source = shapes.book.rows[source.id]
        elif isinstance(source, ast.Subscript) and isinstance(
            source.slice, ast.Slice
        ):
            source, ranged = source.value, source
        else:
            break
    call = source if isinstance(source, ast.Call) and (
        source.func.id in PARTS
    ) else None

    return call, ranged


def parts_message(shapes: Shapes, node: ast.AST) -> str:
    """
    いくつかの値を返す関数を, 番号で選ばずに使っていることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        [ ] を付けていない, 式の部分

    Returns
    ----------
    message: str
        直す所の文 (1 つの値なら空)
    """
    call, ranged = parts_source(shapes, node)
    if call is None:
        return ""
    text = written(node)
    if ranged is not None:
        message = f"{text} は、いくつかの値の組です。" + first_text(
            shapes, call, ranged
        )
        return message
    place, parts = PART_TEXTS[call.func.id]
    message = (
        f"{text} は、いくつかの値の組です。{text}[{place}] のように、番号で選"
        f"んでください。{parts}"
    )

    return message


def first_text(shapes: Shapes, call: ast.Call, node: ast.Subscript) -> str:
    """
    範囲や並びで選ぶ前に, 値の組から 1 つを選ぶ書き方の文を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    call: ast.Call
        いくつかの値を返す関数の呼び出し
    node: ast.Subscript
        範囲や並びで選んだ所

    Returns
    ----------
    text: str
        書き方の文
    """
    place, parts = PART_TEXTS[call.func.id]
    count = len(node.slice.elts) if isinstance(node.slice, ast.Tuple) else 1
    given = PARTS[call.func.id](*map(shapes.drawn, call.args))
    # 書いた番号の数と軸の数が同じ値を, 例に出す
    place = next((number for number, sizes in enumerate(given)
                  if sizes and len(sizes) == count), place)
    first = ast.Name(id=f"{ast.unparse(node.value)}[{place}]")
    shown = written(ast.Subscript(value=first, slice=node.slice))
    text = (
        f"{shown} のように、先に番号で 1 つを選んでください。{parts}"
    )

    return text


def part_number_message(
    shapes: Shapes, call: ast.Call, node: ast.Subscript
) -> str:
    """
    値の組から 1 つを選ぶ番号が, 1 つの整数でないか, 無い番号なことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    call: ast.Call
        いくつかの値を返す関数の呼び出し
    node: ast.Subscript
        添字の構文木

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 番号が分からなければ空)
    """
    index, text = node.slice, written(node)
    number = shapes.count(index, signed=True)
    if number is not None:
        total = len(PARTS[call.func.id](*map(shapes.drawn, call.args)))
        message = "" if -total <= number < total else (
            f"{text} に当たる値がありません。{PART_TEXTS[call.func.id][1]}"
        )
    elif isinstance(index, ast.Tuple) or several(shapes.drawn(index)):
        message = (
            f"{text} では、値を選べません。{written(node.value)} は、いくつかの"
            "値の組です。" + first_text(shapes, call, node)
        )
    else:
        message = ""

    return message


def several(sizes: Sizes) -> bool:
    """
    番号が 2 つ以上並ぶと分かっているかを返す関数

    件数は 1 件のこともあるので, 数の分かる軸だけを見る

    Parameters
    ----------
    sizes: Sizes
        番号の大きさ

    Returns
    ----------
    found: bool
        2 つ以上なら True (1 つか, 分からなければ False)
    """
    found = any(isinstance(size, int) and size > 1 for size in sizes or [])

    return found


def value_text(node: ast.AST, sizes: Sizes) -> str:
    """
    式の部分と, その大きさを並べた文を作る関数

    Parameters
    ----------
    node: ast.AST
        式の部分
    sizes: Sizes
        大きさ (件数の軸を含む)

    Returns
    ----------
    text: str
        例: p (8 x 2)
    """
    shape = [size if size is not None else "?" for size in sizes or []]
    text = f"{ast.unparse(node).replace('**', '^')} ({size_text(shape)})"

    return text


def spread_message(
    shapes: Shapes, nodes: list[ast.expr], strict: bool = False
) -> str:
    """
    位置ごとに計算する値の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        計算する値
    strict: bool = False
        1 つだけの軸も広げないか

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    given = [shapes.tree(node) for node in nodes]
    message = sides_message(shapes, nodes)
    if message or None in given:
        return message
    longest = max(len(sizes) for sizes in given)

    # 1 枚だけのグラフの, 頂点か辺の数と, 数を決めた値
    for (left, first), (right, second) in itertools.permutations(
        zip(nodes, given), 2
    ):
        side = side_of(second[0]) if len(first) == len(second) > 0 else None
        message = side and count_message(shapes, left, first[0], side)
        if message:
            return message
    for index in range(1, longest + 1):
        axes = {sizes[-index] for sizes in given if len(sizes) >= index}
        known = {axis for axis in axes if isinstance(axis, int)}
        wrong = len(known if strict else known - {1}) > 1

        # 件数と数の組は, 件数しだいで計算できるので, 直し方が分かるときと, 件の
        # 並ぶ軸が別の軸と重なるときだけ
        hint = (
            kept_hint(shapes, nodes, given, strict)
            or crossed_hint(shapes, nodes, given, strict)
        ) if wrong or any(map(is_rows, axes)) and known - {1} else ""
        if wrong or hint:
            # 1 つの数は, どの大きさの値とも計算できるので並べない
            message = (
                " と ".join(value_text(node, sizes)
                         for node, sizes in zip(nodes, given) if sizes)
                + " は、大きさが違うので計算できません。" + (
                    hint or one_column_hint(shapes, list(zip(nodes, given)))
                    or point_table_hint(shapes, nodes, given) or ALIGN_HINT
                )
            )
            return message

    # 軸の数の違う値が掛け合わさって広がる所
    pairs = itertools.combinations(zip(nodes, given), 2)
    for (left, first), (right, second) in pairs:
        if is_mixed(first, second):
            pair = [(left, first), (right, second)]
            marked = marked_hint(
                shapes, left if len(first) > len(second) else right
            )
            aligned = (
                columns_hint(shapes, pair)
                if first[0] == second[0] and is_rows(first[0]) else
                one_column_hint(shapes, pair) or row_pair_hint(shapes, pair) or
                network_pair_hint(shapes, pair) or front_axes_hint(pair)
            )
            message = (
                f"{value_text(left, first)} と {value_text(right, second)} は、"
                f"{UNEVEN}"
                f"{every_pair_hint(shapes, pair) or marked or aligned}"
            )
            return message

    return ""


def kept_hint(
    shapes: Shapes, nodes: list[ast.expr], given: list[list], strict: bool
) -> str:
    """
    大きさがそろう書き方を返す関数

    dim でまとめた軸を残す, 畳み込みの端に 0 を足す, [:, 0] で選んだ列の軸を残
    す, の順に試す

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        計算する値
    given: list[list]
        値の大きさ
    strict: bool
        1 つだけの軸も広げないか

    Returns
    ----------
    hint: str
        書き方の文 (それでもそろわなければ空)
    """
    # まとまらずに残った値は, その元の所の直し方が後に付くので, 比べる方の列の軸を
    # 残すことは勧めない
    # 件数 x 件数 の表には, 終わりに軸を足すことを勧める
    lone = any(unmerged_message(shapes, node) for node in nodes) or any(
        pairs_cases(*pair) for pair in itertools.permutations(given, 2)
    )
    for keeper_type in (AxisKeeper, EdgeKeeper, *(
        () if lone else (ColumnKeeper,)
    )):
        for index, (node, before) in enumerate(zip(nodes, given)):
            other = spread(*given[:index], *given[index + 1:])

            # 軸の数が同じで, 件数と数だけが違う組は, 件数しだいで計算できる正し
            # い式かもしれない. 軸を残すと別の計算になるので勧めない
            if other is None or len(before) == len(other) and not any(
                differ(*pair) for pair in zip(before, other)
            ):
                continue
            keeper = keeper_type(shapes)
            sizes = shapes.tree(keeper.visit(copy.deepcopy(node)))
            if keeper.is_few() and sizes and keeper.suits(before, other) and (
                sizes == other if strict else is_fit(sizes, other)
            ):
                return keeper.told()

    return ""


def is_fit(sizes: list, other: list) -> bool:
    """
    2 つの値を, 広げてそろえて計算できるかを返す関数

    Parameters
    ----------
    sizes: list
        1 つ目の大きさ
    other: list
        2 つ目の大きさ

    Returns
    ----------
    fit: bool
        後ろから並べたどの軸も, 同じ大きさか 1 なら True
    """
    fit = all(size == axis or 1 in (size, axis)
              for size, axis in zip(reversed(sizes), reversed(other)))

    return fit


def pairs_cases(few: list, wide: list) -> bool:
    """
    件どうしの組ごとに 1 つの数と, 組ごとに並んだ数の組かを返す関数

    Parameters
    ----------
    few: list
        軸の少ない方の大きさ. 例: 件数 x 件数
    wide: list
        多い方の大きさ. 例: 件数 x 件数 x 2

    Returns
    ----------
    paired: bool
        多い方が, 少ない方と同じ 2 つの件の軸で始まるなら True
    """
    paired = len(few) == 2 < len(wide) and all(map(is_rows, few)) and (
        few == wide[:2]
    )

    return paired


def crosses_rows(few: list, wide: list) -> bool:
    """
    軸の少ない方の件の並ぶ軸が, 多い方の別の軸と重なるかを返す関数

    軸の数が同じ組と, 多い方に件の並ぶ軸が無い組 (128 件の値と 128 x 128 の表)
    は, 件数しだいで計算できる正しい式かもしれないので除く. 件数 x 件数 の表も,
    件数 x 件数 x 2 のように, 多い方が同じ 2 つの軸で始まる組のほかは, どちらの件
    とそろえるつもりかが分からないので除く

    Parameters
    ----------
    few: list
        軸の少ない方の大きさ
    wide: list
        多い方の大きさ

    Returns
    ----------
    crosses: bool
        件数 と 件数 x 3 のように, 件を 3 つの列と 1 つずつ掛け合わせることにな
        るなら True
    """
    rows = [[size for size in sizes if is_rows(size)]
            for sizes in (few, wide)]
    paired = pairs_cases(few, wide)
    if len(few) >= len(wide) or rows[0] != rows[1] or (
        len(rows[0]) != 1 and not paired
    ):
        return False
    faced = wide[-1 if paired else few.index(rows[0][0]) - len(few)]
    crosses = isinstance(faced, int) and faced > 1

    return crosses


def crossed_lines(shapes: Shapes) -> set[tuple[str, int]]:
    """
    件の並ぶ軸が別の軸と重なる足し引きや掛け算のある行を集める関数

    image - C(image) のように, 1 件に 1 つの値へ長さ 1 の軸を足し忘れた式は, 画像
    をどの大きさにしても計算できない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    lines: set[tuple[str, int]]
        欄の名前と行の番号
    """
    lines = set()
    for place, name, tree, sizes, _ in written_trees(shapes):
        pairs = [(node.left, node.right) for node in ast.walk(tree)
                 if isinstance(node, ast.BinOp)
                 and not isinstance(node.op, ast.MatMult)]
        given = [[sizes.tree(node) for node in pair] for pair in pairs]
        if any(None not in pair and (
            crosses_rows(*pair) or crosses_rows(*reversed(pair))
        ) for pair in given):
            lines.add((place, shapes.reading.lines[(place, name)][0]))

    return lines


def crossed_hint(
    shapes: Shapes, nodes: list[ast.expr], given: list[list], strict: bool
) -> str:
    """
    件の並ぶ軸が別の軸と重なる 2 つの値の, 軸のそろえ方を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        計算する値
    given: list[list]
        値の大きさ
    strict: bool
        1 つだけの軸も広げないか

    Returns
    ----------
    hint: str
        そろえ方の文 (重ならなければ空)
    """
    for (node, few), (_, wide) in itertools.permutations(zip(nodes, given), 2):
        if not crosses_rows(few, wide):
            continue

        # 長さ 1 の軸を, 件の軸のすぐ後ろか, 終わりに足す. どちらでもそろうとき
        # と, 多い方の長さ 1 の軸も広がるときは, どちらのつもりかを言い切れない
        place = next(index for index, size in enumerate(few) if is_rows(size))
        gap = [1] * (len(wide) - len(few))
        fits = [
            sizes for sizes in ([*few[:place + 1], *gap, *few[place + 1:]],
                                [*few, *gap]) if is_fit(sizes, wide)
        ]
        known = all(is_rows(size) or isinstance(size, int) for size in few)
        both = bool(fits) and any(
            size != 1 and whole == 1 for size, whole in zip(fits[0], wide)
        )
        if strict or not known or not fits or fits[0] != fits[-1] or both or (
            any(unmerged_message(shapes, item) for item in nodes)
        ):
            return ALIGN_HINT
        text = ast.unparse(node).replace("**", "^")
        parts = ", ".join(str(-1 if is_rows(size) else size)
                          for size in fits[0])

        # -1 は 1 つしか書けないので, 件数 x 件数 の表では, 終わりに軸を足す書き方
        remade = f"reshape({text}, {parts})" if parts.count("-1") == 1 else (
            (text if isinstance(node, (ast.Name, ast.Call)) else f"({text})")
            + f"[{':, ' * len(few)}{', '.join(['None'] * len(gap))}]"
        )
        hint = (
            f"{text} を「{remade}」と書くと、"
            f"{ROW_WORDS[few[place]]}の並ぶ軸がそろいます。"
        )
        return hint

    return ""


class AxisKeeper(ast.NodeTransformer):
    # 直す呼び出しの数の上限と, 直すと何が良くなるかの文
    most, gain = 1, "まとめた軸が長さ 1 で残って"

    def __init__(self, shapes: Shapes):
        # 親クラスのコンストラクタを呼び出す
        super().__init__()

        # 名前ごとの大きさと, 直した呼び出しの前と後の文と, 直さずに残した所の文
        self.shapes, self.kept, self.left = shapes, {}, set()

    def is_few(self) -> bool:
        """
        直した呼び出しがあり, 勧めてよい数に収まるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        few: bool
            1 つ以上, 上限以下で, 直さずに残した所に同じ書き方が無ければ True
        """
        few = 0 < len(self.kept) <= self.most and not (
            self.left & self.kept.keys()
        )

        return few

    def suits(self, sizes: list, other: list) -> bool:
        """
        軸を残す直し方を, 勧めてよい組かを返す関数

        Parameters
        ----------
        sizes: list
            直す前の値の大きさ
        other: list
            もう 1 つの値の大きさ

        Returns
        ----------
        suits: bool
            まとめた軸は, どの組でも残してよいので True
        """
        suits = True

        return suits

    def told(self) -> str:
        """
        直した呼び出しの前と後の書き方を並べた文を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        hint: str
            文
        """
        hint = f"{self.changes()}と書くと、{self.gain}、大きさがそろいます。"

        return hint

    def changes(self) -> str:
        """
        直した呼び出しの前と後の書き方を並べる関数

        Parameters
        ----------
        None

        Returns
        ----------
        text: str
            例: sum(p, dim=1) を「sum(p, dim=1, keepdim=True)」
        """
        # 重ねて書いた呼び出しは, 外側の書き方に内側の直し方も入る
        text = "、".join(
            f"{before} を「{after}」" for before, after in self.kept.items()
            if not any(before != other and before in other
                       for other in self.kept)
        )

        return text

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        途中の量の名前を, まとめた軸を残した式に替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        kept: ast.expr
            軸を残した式 (直す所の無い名前は, そのまま)
        """
        row, count = self.shapes.book.rows.get(node.id), len(self.kept)
        tree = self.visit(copy.deepcopy(row)) if row is not None else node
        kept = tree if len(self.kept) > count else node

        return kept

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """
        dim を書いてまとめた呼び出しに, keepdim=True を足す関数

        Parameters
        ----------
        node: ast.Call
            呼び出しの構文木

        Returns
        ----------
        node: ast.expr
            keepdim=True を足した呼び出し (まとめる関数でなければ, そのまま)
        """
        before, options = ast.unparse(node), {
            item.arg: item.value for item in node.keywords
        }
        node.args = self.passed(node)
        if node.func.id in REDUCED and "dim" in options and (
            "keepdim" in FUNCTIONS[node.func.id]["options"]
        ) and not getattr(options.get("keepdim"), "value", False):
            node.keywords = [
                ast.keyword(arg="dim", value=options["dim"]),
                ast.keyword(arg="keepdim", value=ast.Constant(value=True))
            ]
            self.kept[before.replace("**", "^")] = (
                ast.unparse(node).replace("**", "^")
            )

        return node

    def passed(self, node: ast.Call) -> list[ast.expr]:
        """
        呼び出しに渡す値を, 中の直す所を直して返す関数

        softmax(z[:, 0], dim=-1) の z[:, 0] を z[:, 0:1] にすると, 件の並ぶ軸でなく
        長さ 1 の軸に沿った計算になる. dim= の軸の長さが変わる値は直さない

        Parameters
        ----------
        node: ast.Call
            呼び出しの構文木

        Returns
        ----------
        args: list[ast.expr]
            渡す値
        """
        kept, self.kept = self.kept, {}
        args = [self.visit(copy.deepcopy(item)) for item in node.args]
        dim = next((item.value for item in node.keywords
                    if item.arg == "dim"), None)
        axis = self.shapes.count(dim, signed=True) if dim is not None else (
            -1 if node.func.id in LAST_AXIS else None
        )

        # stack の dim は, これから作る軸
        if axis is not None and node.func.id != "stack" and any(
            self.length(before, axis) != self.length(after, axis)
            for before, after in zip(node.args, args)
        ):
            self.left |= self.kept.keys()
            args = node.args
        else:
            kept = {**kept, **self.kept}
        self.kept = kept

        return args

    def length(self, node: ast.expr, axis: int) -> object:
        """
        値の, 1 つの軸の長さを返す関数

        Parameters
        ----------
        node: ast.expr
            値の構文木
        axis: int
            軸の番号

        Returns
        ----------
        length: object
            長さ (大きさか軸が無ければ None)
        """
        sizes = self.shapes.tree(node) or []
        length = sizes[axis] if -len(sizes) <= axis < len(sizes) else None

        return length


class EdgeKeeper(AxisKeeper):
    # 畳み込みを重ねた式では, 全ての畳み込みを直す
    most, gain = 4, "端で小さくならず"

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """
        端に 0 を足していない畳み込みに, 元の大きさを保つ pad= を足す関数

        Parameters
        ----------
        node: ast.Call
            呼び出しの構文木

        Returns
        ----------
        node: ast.expr
            pad= を足した呼び出し (幅が偶数か 1 のフィルタ, 軸ごとに幅の違うフ
            ィルタ, 動かす幅を書いた畳み込みでは, そのまま)
        """
        before = ast.unparse(node)
        sizes = [self.shapes.tree(item) for item in node.args[:2]]
        node.args = [self.visit(item) for item in node.args]
        if node.func.id != "conv" or node.keywords or not all(sizes):
            return node
        widths = set(sizes[1][2 * mixes_channels(*sizes):])
        width = widths.pop() if len(widths) == 1 else None
        if isinstance(width, int) and width > 1 and width % 2:
            node.keywords = [
                ast.keyword(arg="pad", value=ast.Constant(value=width // 2))
            ]
            self.kept[before.replace("**", "^")] = (
                ast.unparse(node).replace("**", "^")
            )

        return node


class ColumnKeeper(AxisKeeper):
    # 条件を組み合わせた式では, 列を選んだ所を全て直す
    most, gain = 8, "選んだ列の軸が長さ 1 で残って"

    def suits(self, sizes: list, other: list) -> bool:
        """
        選んだ列の軸を残す直し方を, 勧めてよい組かを返す関数

        Parameters
        ----------
        sizes: list
            直す前の値の大きさ
        other: list
            もう 1 つの値の大きさ

        Returns
        ----------
        suits: bool
            件の並ぶ軸が別の軸と重なるか, 件の軸が無く, 数だけで食い違うなら
            True
        """
        suits = crosses_rows(sizes, other) or not any(
            map(is_rows, [*sizes, *other])
        )

        return suits

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """
        渡した値の中の, 列を選んだ所を直す関数

        Parameters
        ----------
        node: ast.Call
            呼び出しの構文木

        Returns
        ----------
        node: ast.expr
            渡す値を直した呼び出し
        """
        node.args = self.passed(node)

        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """
        [:, 0] で選んだ列を, 軸の残る [:, 0:1] にする関数

        Parameters
        ----------
        node: ast.Subscript
            [ ] で選ぶ所の構文木

        Returns
        ----------
        node: ast.expr
            軸を残す選び方 (数で書いた番号が 1 つでなければ, そのまま)
        """
        before, parts = ast.unparse(node), (
            node.slice.elts if isinstance(node.slice, ast.Tuple) else []
        )
        places = [index for index, part in enumerate(parts)
                  if isinstance(part, (ast.Constant, ast.UnaryOp))]
        start = self.shapes.count(parts[places[0]], signed=True) if (
            len(places) == 1 and isinstance(parts[0], ast.Slice)
        ) else None
        if start is None:
            return node
        end = None if start == -1 else ast.Constant(value=start + 1)
        node.slice.elts[places[0]] = ast.Slice(
            lower=parts[places[0]], upper=end
        )
        self.kept[before.replace("**", "^")] = (
            ast.unparse(node).replace("**", "^")
        )

        return node


class ColumnPicker(AxisKeeper):
    # 式の中の, 番号の列を使う所を全て直す
    most, gain = 8, "長さ 1 の軸が残らず"

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """
        one_hot に渡した 1 列の番号を, 件ごとの番号にする関数

        Parameters
        ----------
        node: ast.Call
            呼び出しの構文木

        Returns
        ----------
        node: ast.expr
            列を選んだ呼び出し. 例: one_hot(向き[:, 0], 4) (1 列の番号を渡して
            いなければ, そのまま)
        """
        before = ast.unparse(node)
        node.args = [self.visit(item) for item in node.args]
        if node.func.id == "one_hot" and self.is_column(node.args[0]):
            node.args[0] = column_of(node.args[0])
            self.keep(before, node)

        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        """
        表の行を選ぶ 1 列の番号を, 件ごとの番号にする関数

        Parameters
        ----------
        node: ast.Subscript
            [ ] で選ぶ所の構文木

        Returns
        ----------
        node: ast.expr
            列を選んだ番号で選ぶ式. 例: 特徴[人[:, 0]] (1 列の番号で選んでいな
            ければ, そのまま)
        """
        before = ast.unparse(node)
        node.value = self.visit(node.value)
        if self.is_column(node.slice):
            node.slice = column_of(node.slice)
            self.keep(before, node)

        return node

    def is_column(self, node: ast.AST) -> bool:
        """
        件ごとに 1 つの数が, 1 列の表に並んでいるかを返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        column: bool
            件数 x 1 の値なら True
        """
        sizes = None if isinstance(node, (ast.Slice, ast.Tuple)) else (
            self.shapes.tree(node)
        )
        column = sizes is not None and len(sizes) == 2 and (
            is_rows(sizes[0]) and sizes[1] == 1
        )

        return column

    def keep(self, before: str, node: ast.expr) -> None:
        """
        直した所の, 前と後の書き方を残す関数

        Parameters
        ----------
        before: str
            直す前の式
        node: ast.expr
            直した後の構文木

        Returns
        ----------
        None
        """
        self.kept[before.replace("**", "^")] = written(node)


def picked_hint(shapes: Shapes, node: ast.expr) -> str:
    """
    1 列の番号をそのまま渡した所を直すと計算できる式の, 書き方を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        大きさの合わない式

    Returns
    ----------
    hint: str
        書き方の文 (番号の列を渡していないか, 直しても合わなければ空)
    """
    picker = ColumnPicker(shapes)
    picked = picker.visit(copy.deepcopy(node))
    right = picker.is_few() and shapes.tree(picked) is not None and (
        not misfit(shapes, picked, None)
    )
    hint = picker.told() if right else ""

    return hint


def columns_hint(shapes: Shapes, pair: list[tuple[ast.expr, list]]) -> str:
    """
    件ごとに 1 つの数と, 件ごとに並んだ数の, 軸の数のそろえ方を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ (どちらも件数の軸で始まる)

    Returns
    ----------
    hint: str
        そろえ方の文
    """
    left, right = (node for node, _ in pair)
    hint = one_column_hint(shapes, pair) or picked_hint(
        shapes, ast.BinOp(left, ast.Mult(), right)
    ) or "[:, 0] で選んだ所を [:, 0:1] と書くと、軸の数がそろいます。"

    return hint


def one_column_hint(
    shapes: Shapes, pair: list[tuple[ast.expr, list]]
) -> str:
    """
    1 列の表と, 同じ数だけ並んだ値の, 軸の数のそろえ方を返す関数

    1 個と書いた値 (k: 求める 1) は 1 個の並びなので, それを使って進めた状態は
    1 列の表になり, 時刻ごとの記録と並べ方が違う. 1 つの数を出すモデルの出力も
    1 列の表になる

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ

    Returns
    ----------
    hint: str
        そろえ方の文 (1 列の表と並びの組でなければ空)
    """
    if len(pair) != 2:
        return ""

    # 1 列の値は, 列を選ぶと件ごとに 1 つの数になる
    (_, few), (wide, sizes) = sorted(pair, key=lambda item: len(item[1]))
    hint = (f"{first_column(shapes, wide)} と書くと、軸の数がそろいます。"
            if len(few) == 1 and sizes == [*few, 1] else "")

    return hint


def every_pair_hint(
    shapes: Shapes, pair: list[tuple[ast.expr, list]]
) -> str:
    """
    並びの全ての組を計算するつもりの式に, 組の作り方を伝える文を返す関数

    reshape(x, 30, 1) - x は, 30 個の x の全ての組の差のつもりの式. 1 列の値を並
    びに戻すことだけを勧めると, 差が全て 0 の計算が, 止まらずに進んでしまう

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ

    Returns
    ----------
    hint: str
        書き方の文 (同じ値を使う式か, 形を変えて長さ 1 の軸を作った式でなければ
        空. データの件どうしの組は, 形を変えた式だけ)
    """
    (few, count), (wide, sizes) = sorted(pair, key=lambda item: len(item[1]))
    if sizes[1:] != [1, *count[1:]] or 1 in (count[0], sizes[0]) or (
        is_rows(count[0]) != is_rows(sizes[0])
    ):
        return ""

    # reshape で作った軸は, 組を作るためのもの. 同じ値を使う式は, どちらのつもり
    # かを言い切れないので, 両方の書き方を並べる
    made = followed_row(shapes.book, wide)
    turned = isinstance(made, ast.Call) and made.func.id == "reshape"
    used, others = (
        {name for word in formula_names(node)
         for name in shapes.book.reach(word)} for node in (few, wide)
    )
    if not turned and (is_rows(count[0]) or not used & others):
        return ""
    shape = ", ".join(str(-1 if is_rows(size) else size) for size in count)
    texts = [ast.unparse(node).replace("**", "^") for node in (few, wide)]
    hint = (
        f"全ての組を計算するなら、{texts[0]} を reshape({texts[0]}, 1, {shape}) "
        "と書きます。"
    ) + (
        f"1 つずつ計算するなら、{texts[1]} を {first_column(shapes, wide)} と書"
        "きます。" if sizes[0] == count[0] else ""
    )

    return hint


def front_axes_hint(pair: list[tuple[ast.expr, list]]) -> str:
    """
    軸の少ない方の値の前に, 長さ 1 の軸を足す書き方を返す関数

    番号や座標の並びは, 計算して作ることが多く, 数を並べた表に書き直せない. 書い
    た式をそのまま使える書き方を伝える

    Parameters
    ----------
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ

    Returns
    ----------
    hint: str
        書き方の文
    """
    (few, count), (_, sizes) = sorted(pair, key=lambda item: len(item[1]))
    if sum(map(is_rows, count)) > 1:
        return "軸の数をそろえてください。"
    shape = ", ".join([*["1"] * (len(sizes) - len(count)), *(
        "-1" if is_rows(size) else str(size) for size in count
    )])
    text = ast.unparse(few).replace("**", "^")
    hint = (
        f"件ごとに並びの全てと計算するなら、{text} を reshape({text}, {shape}) "
        "と書きます。" if is_rows(sizes[0]) and len(count) == 1 else
        f"{text} を reshape({text}, {shape}) と書くと、軸の数がそろいます。"
    )

    return hint


def point_table_hint(
    shapes: Shapes, nodes: list[ast.expr], given: list[list]
) -> str:
    """
    点どうしの表のつもりで, 1 つの点の並びだけを dist に渡した式の, 直し方を返す
    関数

    dist(p) は, 2 点の組を 1 回ずつ並べた値 (20 点なら 190 個) で, 20 x 20 の表
    ではない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        計算する値
    given: list[list]
        値の大きさ

    Returns
    ----------
    hint: str
        書き方の文 (点の数の表と計算する, dist を使う式でなければ空)
    """
    # 途中の量の名前で書いた値も, 式までたどる
    rows = shapes.book.rows
    used = {name for node in nodes for word in formula_names(node)
            for name in shapes.book.reach(word) if name in rows}
    trees = [*nodes, *(rows[name] for name in sorted(used))]
    calls = [item for tree in trees for item in ast.walk(tree)
             if isinstance(item, ast.Call) and item.func.id == "dist"
             and len(item.args) == 1]
    for call in calls:
        points = shapes.tree(call.args[0])
        if points and [*points[:-2], *points[-2:-1] * 2] in given:
            text = ast.unparse(call.args[0]).replace("**", "^")
            hint = (
                f"dist({text}) は、2 点の組を 1 回ずつ並べた値です。全ての点ど"
                f"うしの表にするなら、dist({text}, {text}) と書きます。"
            )
            return hint

    return ""


def row_pair_hint(
    shapes: Shapes, pair: list[tuple[ast.expr, list]]
) -> str:
    """
    データの 1 列と, 求める値の並びの, 計算のしかたの選び方を返す関数

    荷物の表の価値と, 荷物ごとに積むかどうかのように, 行と 1 つずつ対応すること
    が多い. 並びを 1 行の表に直すことだけを勧めると, 全ての行と全ての求める値を
    掛け合わせた別の計算が, 止まらずに進んでしまう

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ

    Returns
    ----------
    hint: str
        選び方の文 (件数 x 1 の値と, 求める値の並びの組でなければ空)
    """
    (few, count), (column, sizes) = sorted(pair, key=lambda item: len(item[1]))
    unknowns = shapes.reading.unknowns
    found = [name for name in unknowns if any(
        name in shapes.book.reach(used) for used in formula_names(few)
    )]
    if len(count) != 1 or sizes != [ROWS, 1] or not found:
        return ""

    # 順列は, 形を 1 行の表に変えて書けない
    wide = [name for name in found if unknowns[name].get("shape") == count
            and "order" not in unknowns[name]]
    hint = (
        f"1 件ごとに 1 つずつ計算するなら、{first_column(shapes, column)} と書"
        "きます。"
    ) + (
        f"どの件でも {wide[0]} の全てと計算するなら、{wide[0]} の形を "
        f"1 x {count[0]} と書きます。" if wide else ""
    )

    return hint


def network_pair_hint(
    shapes: Shapes, pair: list[tuple[ast.expr, list]]
) -> str:
    """
    1 枚だけのグラフの頂点か辺の値と, 求める値の並びの, そろえ方を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    pair: list[tuple[ast.expr, list]]
        2 つの値と, その大きさ

    Returns
    ----------
    hint: str
        求める値の書き方の文 (1 枚だけのグラフの値と, 求める値の並びの組でなけ
        れば空)
    """
    (few, count), (_, sizes) = sorted(pair, key=lambda item: len(item[1]))
    side, unknowns = side_of(sizes[0]), shapes.reading.unknowns
    name = next((name for name in formula_names(few)
                 if name in unknowns and unknowns[name].get("shape") == count
                 and "order" not in unknowns[name]), None)
    if name is None or side is None or len(count) != 1 or (
        not is_one_network(shapes.reading.graph)
    ):
        return ""
    hint = (
        f"{PER_NAMES[side]}ごとに 1 つずつ計算するなら、「{name}: 求める "
        f"{count[0]} x 1」と書きます。"
    )

    return hint


def first_column(shapes: Shapes, node: ast.expr) -> str:
    """
    1 列の値から, 件ごとの数を選ぶ式を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        1 列の値

    Returns
    ----------
    text: str
        例: y[:, 0], (a - b)[:, 0], f(x[:, 0]) (f は形から探す式)
    """
    chosen = law_column(shapes, node) or column_of(node)
    text = ast.unparse(chosen).replace("**", "^")

    return text


def is_mixed(first: list, second: list) -> bool:
    """
    軸の数の違う 2 つの値が, 計算すると両方より大きく広がるかを返す関数

    Parameters
    ----------
    first: list
        1 つ目の大きさ
    second: list
        2 つ目の大きさ

    Returns
    ----------
    mixed: bool
        (件数, 1) と (4,) のように, 全ての組を計算することになるなら True
        (学習のコードは, 別の件どうしを混ぜる書き間違いとして止まる)
    """
    full = spread(first, second)
    if len(first) == len(second) or not first or not second or None in full:
        return False
    mixed = all(
        any(size != 1 and (index >= len(sizes) or sizes[-1 - index] == 1)
            for index, size in enumerate(reversed(full)))
        for sizes in (first, second)
    )

    return mixed


def product_message(shapes: Shapes, left: ast.expr, right: ast.expr) -> str:
    """
    行列の積の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    left: ast.expr
        左の値
    right: ast.expr
        右の値

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    first, second = shapes.tree(left), shapes.tree(right)
    if first is None or second is None:
        return ""
    message = ""
    pair = f"{value_text(left, first)} と {value_text(right, second)}"
    if not first or not second:
        message = f"{pair} は、行列の積 @ で計算できません。1 つの数は * で掛けま" \
                  "す。"
        return message
    each = each_product(shapes, left, right)
    if len(first) > len(second) and (each or (
        len(second) == 2 and is_rows(second[0]) and first[0] == second[0]
        and isinstance(first[-1], int)
    )):
        # 件の並ぶ軸が行列の行とみなされるので, 件数が行列の大きさと同じときしか計算
        # できず, 計算できても別の値になる
        message = f"{pair} は、行列の積 @ で計算できません。" + (
            f"同じ件どうしで掛けるなら、「{each}」と書いてください。" if each
            else ALIGN_HINT
        )
        return message
    ends = (first[-1], second[0] if len(second) == 1 else second[-2])
    if differ(*ends):
        message = (
            f"{pair} は、行列の積 @ で計算できません。左の最後の {ends[0]} と、"
            f"右の{'行の数' if len(second) > 1 else '数'} {ends[1]} が違いま"
            "す。" + ALIGN_HINT
        )
        return message

    # 行列の前に並ぶ軸は, 後ろから順に, 同じ番号の行列どうしを掛ける
    for sizes in zip(reversed(first[:-2]), reversed(second[:-2])):
        if 1 not in sizes and differ(*sizes):
            hint = stacked_hint([(left, first), (right, second)])
            message = (
                f"{pair} は、行列の積 @ で計算できません。行列を並べた軸の大きさ"
                f"が、左は {sizes[0]}、右は {sizes[1]} で違います。{hint}"
            )
            return message

    return ""


def each_product(shapes: Shapes, left: ast.expr, right: ast.expr) -> str:
    """
    件ごとの行列と, 件ごとの 1 つの並びを @ で掛けた式を, 同じ件どうしで掛ける式に
    直す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    left: ast.expr
        左の値. 例: 回転 (件数 x 3 x 3)
    right: ast.expr
        右の値. 例: 点 (件数 x 3)

    Returns
    ----------
    text: str
        例: einsum('bij,bj->bi', 回転, 点) (ほかの組なら空)
    """
    first, second = shapes.tree(left) or [], shapes.tree(right) or []
    turned = len(first) < len(second)
    table, row = (second, first) if turned else (first, second)
    side = -2 if turned else -1
    if len(table) not in (3, 4) or None in table or not is_rows(table[0]) or (
        [*table[:-2], table[side]] != row or row[-1] == 1
    ):
        return ""
    front = "bk"[:len(row) - 1]
    marks = f"{front}i,{front}ij->{front}j" if turned else (
        f"{front}ij,{front}j->{front}i"
    )
    text = written(ast.Call(ast.Name("einsum"), [
        ast.Constant(marks), left, right
    ], []))

    return text


def stacked_hint(pair: list[tuple[ast.expr, list]]) -> str:
    """
    行列を並べた軸の大きさが違う行列の積の, 直し方を返す関数

    64 個の行列を, 64 x 5 個の行列に掛けるつもりの式では, 軸を後ろからそろえるの
    で, 64 と 5 を比べることになる. 前の軸が同じなら, 足りない軸を足して合わせる

    Parameters
    ----------
    pair: list[tuple[ast.expr, list]]
        左と右の値と, その大きさ

    Returns
    ----------
    hint: str
        書き方の文
    """
    (few, count), (_, sizes) = sorted(pair, key=lambda item: len(item[1]))
    front, lack = count[:-2], len(sizes) - len(count)
    if not lack or None in count or sum(map(is_rows, count)) > 1 or (
        front != sizes[:len(front)]
    ):
        return ALIGN_HINT
    shape = ", ".join("-1" if is_rows(size) else str(size)
                      for size in [*front, *[1] * lack, *count[-2:]])
    text = ast.unparse(few).replace("**", "^")
    hint = f"{text} を reshape({text}, {shape}) と書くと、軸がそろいます。"

    return hint


def index_message(
    shapes: Shapes, node: ast.Subscript, steps: Optional[int]
) -> str:
    """
    [ ] の番号や範囲に当たる値が無いことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Subscript
        添字の構文木
    steps: Optional[int]
        繰り返す回数

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    call = parts_source(shapes, node.value)[0]
    if call is not None and not isinstance(node.slice, ast.Slice):
        return part_number_message(shapes, call, node)
    # 2 つ以上を出すモデルの, 何番目かは対象外
    source = named_row(shapes.book.rows, node.value)
    if isinstance(source, ast.Call) and len(
        followed(shapes.reading, source.func.id).get("outputs") or {}
    ) > 1:
        return ""
    sizes = shapes.tree(node.value)
    index = node.slice
    parts = index.elts if isinstance(index, ast.Tuple) else [index]
    if sizes is None:
        return ""
    if len(parts) > len(sizes):
        return extra_message(shapes, node, sizes)
    message = number_message(shapes, node)
    if message:
        return message
    for axis, (size, part) in enumerate(zip(sizes, parts), 1):
        if not isinstance(size, int):
            continue
        if isinstance(part, ast.Slice):
            if size and shapes.ranged(size, part) == 0:
                last = f"から {size - 1} まで" if size > 1 else "だけ"
                message = (
                    f"{ast.unparse(node)} {EMPTY_HINT}"
                    f"{value_text(node.value, sizes)} の {axis} つ目の軸にある"
                    f"番号は 0 {last}です。"
                )
                return message
            continue
        looped = any(isinstance(item, ast.Name) and item.id == STEP
                     for item in ast.walk(part))
        places = [part] if not looped else [] if steps is None else [
            LastStep(place).visit(ast.parse(ast.unparse(part), mode="eval")
                                  .body) for place in (0, steps - 1)
        ]
        span = None if looped else number_span(shapes, part)
        if span is not None and span[0] < span[1] and (
            span[0] < -size or span[1] >= size
        ):
            message = plain_text(shapes.reading, (
                f"{ast.unparse(node)} の番号 {ast.unparse(part)} は {span[0]} "
                f"から {span[1]} までですが、{ast.unparse(node.value)} にあるの"
                f"は 0 から {size - 1} までです。"
            )) + kind_advice(
                shapes.reading, ast.unparse(node.value), ast.unparse(part)
            )
            return message
        for place in places:
            number = shapes.count(place, signed=True)
            if number is None or -size <= number < size:
                continue
            when = "" if not looped else (
                f" ({STEP} は 0 から {steps - 1} まで進みます)"
            )
            message = (
                f"{ast.unparse(node)} の番号が {number} になりますが、"
                f"{ast.unparse(node.value)} にあるのは 0 から {size - 1} まで"
                f"です{when}。"
            )
            return message

    return ""


def extra_message(shapes: Shapes, node: ast.Subscript, sizes: list) -> str:
    """
    軸の数より多い [ ] の番号の, 直し方を伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Subscript
        添字の構文木
    sizes: list
        選ばれる値の大きさ

    Returns
    ----------
    message: str
        直す所の文
    """
    index, name = node.slice, ast.unparse(node.value)
    parts = index.elts if isinstance(index, ast.Tuple) else [index]

    # 余った番号が 1 つ目か全てを選ぶだけのものなら, 外すと同じ値になる
    spare = all(ast.unparse(part) == ":" or shapes.count(part, True)
                in (0, -1) for part in parts[len(sizes):])
    kept = parts[:len(sizes)]
    if all(ast.unparse(part) == ":" for part in kept):
        plain = name
    else:
        plain = ast.unparse(ast.Subscript(
            value=node.value, ctx=ast.Load(), slice=kept[0]
            if len(kept) == 1 else ast.Tuple(elts=kept, ctx=ast.Load())
        ))
    if not sizes:
        shown = ast.unparse(ast.Subscript(
            value=ast.Name(id="x"), slice=index, ctx=ast.Load()
        ))[1:]
        number = shapes.count(index, True)
        count = 3 if number is None else max(number + 1, -number)
        message = f"{name} は 1 つの数なので、{shown} " + (
            "は要りません。" if spare else "で選べません。" + (
                f"いくつか求めるなら、「{name}: 求める {count}」のように、個数"
                "を書いてください。" if name in shapes.reading.unknowns else ""
            )
        )
    else:
        message = (
            f"{value_text(node.value, sizes)} から [ ] で選べる番号は "
            f"{len(sizes)} つまでです ({len(parts)} つ書いてあります)。"
            + (f"「{plain}」と書いてください。" if spare else "")
        )

    return message.replace("**", "^")


class LastStep(ast.NodeTransformer):
    def __init__(self, place: int):
        # 親クラスのコンストラクタを呼び出す
        super(LastStep, self).__init__()

        # 今の回数に入れる数を保存
        self.place = place

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        今の回数の名前を, 数に替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        replaced: ast.expr
            数 (ほかの名前なら, そのまま)
        """
        replaced: ast.expr = node
        if node.id == STEP:
            replaced = ast.Constant(value=self.place)

        return replaced


def call_message(shapes: Shapes, node: ast.Call) -> str:
    """
    関数に渡した値の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        呼び出しの構文木

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    name = node.func.id
    if name in shapes.reading.models:
        return given_message(shapes, name, node.args)
    if not node.args:
        return ""
    message = axes_message(shapes, node)
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    if message:
        return message
    if name in ("max", "min") and node.keywords and len(node.args) > 1:
        message = (f"{name} に値を 2 つ以上並べるときは、dim と keepdim を書け"
                   "ません。")
    elif dim is not None and name in (*REDUCED, *SAME_SIZE, "diff", "roll"):
        message = dim_message(shapes, node, dim)
    elif dim is None and name in LAST_AXIS:
        message = lone_axis_message(shapes, node)
    elif name in PAIRED:
        message = spread_message(shapes, node.args, strict=True)
    elif name in (*SAME_SIZE, "max", "min") and len(node.args) > 1:
        message = spread_message(shapes, node.args)
    elif name in CHECKS:
        message = CHECKS[name](shapes, node)

    return message


def dim_message(shapes: Shapes, node: ast.Call, dim: ast.expr) -> str:
    """
    dim= に, 値に無い軸の番号を書いていることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        呼び出しの構文木
    dim: ast.expr
        dim= に書いた番号の構文木

    Returns
    ----------
    message: str
        直す所の文 (番号の軸があるか, 大きさが分からなければ空)
    """
    message = ""
    sizes, axis = shapes.tree(node.args[0]), shapes.count(dim, True)
    if sizes is not None and axis is not None and not (
        -len(sizes) <= axis < len(sizes)
    ):
        last = len(sizes) - 1
        message = f"dim={axis} に当たる軸がありません。" + (
            f"{value_text(node.args[0], sizes)} に付けられるのは、dim=0 "
            + (f"から dim={last} まで" if last else "だけ") + "です。"
            if sizes else
            f"{ast.unparse(node.args[0])} は 1 つの数なので、dim は要りません。"
            f"{averaged_text(shapes, node, axis)}"
        )

    return message


def averaged_text(shapes: Shapes, node: ast.Call, axis: int) -> str:
    """
    要素ごとの平均を返す関数の値を, 軸に沿って合計するつもりの式の, 書き方の文を
    作る関数

    dim を外すだけだと, 合計のつもりの値が平均になり, 論文の重みのままでは効きが弱
    くなる (6 次元なら 1/6)

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        dim= を書いた呼び出し
    axis: int
        dim= に書いた番号

    Returns
    ----------
    text: str
        書き方の文 (合計でないか, 平均の関数でないか, 数が分からなければ空)
    """
    source = named_row(shapes.book.rows, node.args[0])
    if node.func.id != "sum" or not isinstance(source, ast.Call) or (
        source.func.id not in AVERAGED
    ):
        return ""
    sizes = shapes.tree(source.args[0]) or []
    count = sizes[axis] if -len(sizes) <= axis < len(sizes) else None
    name = ast.unparse(node.args[0])
    text = (
        f"要素ごとの平均なので、その軸の合計にするなら、{count} * {name} と書きま"
        "す。"
    ) if isinstance(count, int) and count > 1 else ""

    return text


def axes_message(shapes: Shapes, node: ast.Call) -> str:
    """
    並びか表が必要な関数に, 軸の足りない値を渡していることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        呼び出しの構文木

    Returns
    ----------
    message: str
        直す所の文 (足りているか, 大きさが分からなければ空)
    """
    name = node.func.id
    need = AXES.get(name, 0)
    given = node.args[:2 if name in (
        "chamfer", "conv", "cross", "dist", "resample"
    ) else 1]
    for item in given:
        sizes = shapes.tree(item)
        if sizes is not None and len(sizes) < need:
            text = ast.unparse(item).replace("**", "^")
            kind = "1 つの並び" if sizes else "1 つの数"
            message = (
                f"{name} には、{'並んだ値' if need == 1 else '行と列のある表'}"
                f"を渡してください。{text} は {kind}です。"
            )
            return message

    return ""


def filter_message(shapes: Shapes, node: ast.Call) -> str:
    """
    畳み込みのフィルタか重みの大きさが, 値に合わないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        conv の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 大きさが分からなければ空)
    """
    sizes, kernel = (shapes.tree(item) for item in node.args[:2])
    if sizes is None or kernel is None:
        return ""
    mixes = mixes_channels(sizes, kernel)
    axes = len(kernel) - 2 * mixes
    value, weight = map(value_text, node.args, (sizes, kernel))
    message = ""
    if axes > 3 or len(sizes) != len(kernel) and mixes or len(sizes) < axes:
        message = (
            f"{value} と {weight} の軸の数が合いません。w が 長さ、縦 x 横、奥行"
            "き x 縦 x 横 なら、x の最後の軸に掛けるフィルタです。w が 出す数 "
            "x 入れる数 x 縦 x 横 なら、x は 件数 x 入れる数 x 縦 x 横 です。"
        )
    elif mixes and differ(sizes[1], kernel[1]):
        message = (
            f"{weight} の 2 つ目の {kernel[1]} は入れる数なので、{value} の 2 つ"
            f"目の {sizes[1]} と同じにしてください。" + (
                "立体 1 つに 奥行き x 縦 x 横 のフィルタを掛けるなら、"
                f"stack({ast.unparse(node.args[0]).replace('**', '^')}) のように"
                "先頭に軸を 1 つ足してください。" if len(kernel) == 3 else ""
            )
        )

    return message


def places_message(shapes: Shapes, node: ast.Call) -> str:
    """
    値を取り出す場所に, 縦と横の番号の軸か, 値の前の軸が足りないことを伝える関数

    画像の値には色の軸があるので, 1 件ごとに 縦 x 横 x 2 の場所を求めたモデルは,
    そのままでは使えない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        resample の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 大きさが分からなければ空)
    """
    sizes, places = (shapes.tree(item) for item in node.args[:2])
    if not sizes or not places or places[-1] is None:
        return ""
    value, spots = map(value_text, node.args, (sizes, places))
    text = ast.unparse(node.args[1]).replace("**", "^")
    axes = places[-1]
    if is_rows(axes) or axes > min(3, len(sizes)):
        message = (
            f"{spots} の最後の軸には、取り出す場所の番号を並べてください (縦と横"
            f"なら 2 つ)。{moved_text(text, places)}"
        )
        return message
    if is_placed(sizes, places):
        return ""
    lead = sizes[:len(sizes) - axes]
    kept = int(is_rows(lead[0]) and is_rows(places[0]))
    form = [*places[:kept], *[1] * (len(lead) - kept), *places[kept:]]
    written = [size if isinstance(size, int) else -1 for size in form]
    whole = "前の軸のどれにも" if len(lead) - kept != 1 or not isinstance(
        lead[-1], int
    ) else f"{lead[-1]} つのどれにも"
    fixed = "" if written.count(-1) > 1 else (
        f"{whole}同じ場所を使うなら、"
        f"reshape({text}, {', '.join(map(str, written))}) と書きます。"
    )
    message = (
        f"resample は、{value} の最後の{f' {axes} つの' if axes > 1 else ''}軸か"
        f"ら値を取り出します。{spots} にも、その前の軸 ({size_text(lead)}) を付け"
        f"てください。{fixed}"
    )

    return message


def put_message(shapes: Shapes, node: ast.Call) -> str:
    """
    1 か所を替える put に, いくつもの番号を渡していることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        put の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (番号が 1 つか, 大きさが分からなければ空)
    """
    places = shapes.drawn(node.args[1])
    if not several(places):
        return ""
    message = (
        "put で替えられるのは 1 か所だけです。"
        f"{value_text(node.args[1], places)} には、番号がいくつも並んでいます。"
        + scattered_text(shapes, node, places)
    )

    return message


def scattered_text(shapes: Shapes, node: ast.Call, places: list) -> str:
    """
    いくつもの番号の所を, まとめて替える書き方の文を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        put の呼び出し
    places: list
        番号の大きさ

    Returns
    ----------
    text: str
        書き方の文 (同じ値になる書き方が決まらなければ空)
    """
    base, value = shapes.tree(node.args[0]), shapes.tree(node.args[2])
    if not base or value is None or not all(
        isinstance(size, int) for size in (*base, *places)
    ):
        return ""
    source = named_row(shapes.book.rows, node.args[0])
    blank = isinstance(source, ast.Call) and source.func.id == "zeros"
    whole, spots, given = map(written, node.args)
    if not value and len(places) == 1:
        # 番号に当たる所だけを, 同じ値に替える
        marks = f"sum(one_hot({spots}, {base[0]}), dim=0)"
        if len(base) > 1:
            ones = ", ".join(["1"] * (len(base) - 1))
            marks = f"reshape({marks}, -1, {ones})"
        text = (
            f"where({marks} > 0, {given}, {whole}) と書くと、番号の所をまとめて替"
            "えられます。"
        )
    elif blank and len(places) == 1 and value == [*places, *base[1:]]:
        text = (
            f"sum_at({given}, {spots}, {base[0]}) と書くと、番号の所に値が入りま"
            "す (同じ番号の値は足します)。"
        )
    elif blank and len(base) == 2 and value == places and (
        len(places) == 2 and base[0] == places[0]
    ):
        text = (
            f"sum(one_hot({spots}, {base[1]}) * reshape({given}, {places[0]}, "
            f"{places[1]}, 1), dim=1) と書くと、行ごとに、番号の所に値が入ります"
            " (同じ番号の値は足します)。"
        )
    else:
        text = ""

    return text


def blur_message(shapes: Shapes, node: ast.Call) -> str:
    """
    ぼかす軸と広がりの, 書き方の間違いを伝える関数

    件が並ぶ軸をぼかすと, 別の件の値が混ざったまま, 止まらずに学習が進む. 軸を
    書いていないときだけ伝え, dim=0 と書いた式 (順に並ぶ行をならす) は止めない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        blur の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 大きさが分からなければ空)
    """
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    message = "" if dim is None else dim_message(shapes, node, dim)
    message = message or width_message(shapes, node)
    sizes, counts = map(shapes.tree, node.args[:2])
    if message or not sizes or counts is None:
        return message

    # ぼかす軸の番号 (前から数える) と, その軸の広がり. 広がりが 0 の軸は除く
    count = min(max([2, *filter(None, counts)]), len(sizes))
    axes = [shapes.count(dim, True)] if dim is not None else [
        *range(len(sizes) - count, len(sizes))
    ]
    blurred = {
        axis: width for axis, width in zip(axes, widths_of(node, counts, axes))
        if axis is not None and (
            constant_number(width) is None or constant_number(width) > NARROW
        )
    }
    rows = next((axis for axis in blurred if is_rows(sizes[axis])), None)
    others = [axis for axis, size in enumerate(sizes) if size != 1]
    if dim is None and rows is not None:
        message = blended_message(node, sizes, blurred, rows)
    elif blurred and all(sizes[axis] == 1 for axis in blurred) and others:
        call = (f"blur({written(node.args[0])}, {written(node.args[1])}, "
                f"dim={others[-1]})")
        message = (
            f"{written(node)} は、{value_text(node.args[0], sizes)} の、値が 1 つ"
            "しか無い軸に沿ってぼかすので、元の値のままです。"
            f"{'先頭' if others[-1] == 0 else f'{others[-1] + 1} つ目'}の軸に沿っ"
            f"てぼかすなら、「{call}」と書いてください。"
        )
    elif any(isinstance(sizes[axis], int) and sizes[axis] > LONGEST
             for axis in blurred):
        message = (
            "blur でぼかせるのは、1 つの軸に並ぶ値が "
            f"{LONGEST:,} 個までです ({value_text(node.args[0], sizes)})。長い"
            "波形は、近くの値に掛ける重み w を作って、conv(x, w) でぼかしてくだ"
            "さい。"
        )

    return message


def widths_of(node: ast.Call, counts: list, axes: list) -> list[ast.expr]:
    """
    ぼかす軸ごとの広がりを返す関数

    Parameters
    ----------
    node: ast.Call
        blur の呼び出し
    counts: list
        広がりの大きさ
    axes: list
        ぼかす軸の番号

    Returns
    ----------
    widths: list[ast.expr]
        軸ごとの広がりの構文木. 例: [2, 1] なら 2 と 1, 値が 2 個の s なら s[0]
        と s[1]
    """
    width = node.args[1]
    if isinstance(width, List):
        widths = width.elts
    elif counts in ([], [1]) or len(axes) == 1:
        widths = [width] * len(axes)
    else:
        widths = [
            ast.Subscript(value=width, slice=ast.Constant(place))
            for place in range(len(axes))
        ]

    return widths


def width_message(shapes: Shapes, node: ast.Call) -> str:
    """
    ぼかす広がりが, 全ての件で同じ 1 つの数か, 軸の数だけ並べた数でないことを伝え
    る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        blur の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 大きさが分からなければ空)
    """
    value, width = node.args[:2]
    sizes, counts = shapes.tree(value), shapes.tree(width)
    shown = value_text(width, counts)
    listed = width.elts if isinstance(width, List) else []
    message = ""
    if any(map(is_rows, counts or [])):
        message = (
            f"blur の広がり {shown} は、件ごとに違う値です。blur は、全ての件を同"
            "じ広がりでぼかします (件ごとに違う広がりでぼかす書き方は、今はありませ"
            "ん)。1 つの数か、全ての件で共通の「求める 1」の値を書いてください。"
        )
    elif listed and all(shapes.tree(part) == [1] for part in listed):
        parts = ", ".join(map(written, listed))
        message = (
            f"[{parts}] は、値が 1 個の並びを並べたものです。「cat({parts})」と"
            f"書くと、{len(listed)} 個の広がりが並びます。"
        )
    elif sizes and counts and None not in counts and (
        math.prod(counts) > 1 and (
            bool(node.keywords) or len(counts) > 1
            or counts[0] > min(3, len(sizes))
        )
    ):
        text = written(value)
        ways = [f"最後の軸だけなら blur({text}, 2, dim={len(sizes) - 1})"]
        if len(sizes) > 1 and not is_rows(sizes[-2]):
            ways[:0] = [
                f"最後の 2 つの軸を同じ広がりでぼかすなら blur({text}, 2)",
                f"別の広がりでぼかすなら blur({text}, [2, 1])"
            ]
        message = (
            f"blur の広がり {shown} の数が、ぼかす軸の数と合いません。"
            f"{value_text(value, sizes)} の{'、'.join(ways)} のように書いてくださ"
            "い。"
        )

    return message


def blended_message(
    node: ast.Call, sizes: list, widths: Mapping[int, ast.expr], rows: int
) -> str:
    """
    ぼかす軸に件が並び, 別の件の値が混ざることと, その直し方を伝える関数

    Parameters
    ----------
    node: ast.Call
        blur の呼び出し (dim= の無いもの)
    sizes: list
        ぼかす値の大きさ
    widths: Mapping[int, ast.expr]
        ぼかす軸の番号から, 広がりの構文木
    rows: int
        件が並ぶ軸の番号

    Returns
    ----------
    message: str
        直す所の文
    """
    text, width = map(written, node.args[:2])
    inner = {axis: written(item) for axis, item in widths.items()
             if axis != rows and sizes[axis] != 1}
    if len(inner) == 1:
        (axis, width), = inner.items()
        inside = f"blur({text}, {width}, dim={axis})"
    elif isinstance(node.args[1], List):
        inside = f"blur({text}, [{', '.join(inner.values())}])"
    else:
        inside = f"blur({text}, {width}[1:])"
    ways = [f"1 件の中だけをぼかすなら「{inside}」"] if inner else []
    ways.append(
        "順に並ぶ行を前後の行とならすなら"
        f"「blur({text}, {written(widths[rows])}, dim={rows})」"
    )
    message = (
        f"{written(node)} では、{value_text(node.args[0], sizes)} の"
        f"{sizes[rows]}の軸もぼけて、別の件の値が混ざります。{'、'.join(ways)}と"
        "書いてください。"
    )

    return message


def moved_text(text: str, places: list) -> str:
    """
    縦と横の番号が途中の軸に並ぶ場所の, 最後の軸に移す書き方の文を作る関数

    Parameters
    ----------
    text: str
        場所の式
    places: list
        場所の大きさ

    Returns
    ----------
    hint: str
        書き方の文 (どの軸に並ぶかを 1 つに決められなければ空)
    """
    found = [place for place, size in enumerate(places) if size == 2]
    if len(found) != 1:
        return ""
    letters = "abcdefgh"[:len(places)]
    letter = letters[found[0]]
    hint = (
        f"{found[0] + 1} つ目の軸に縦と横の番号が並ぶなら、"
        f"einsum('{letters}->{letters.replace(letter, '')}{letter}', {text}) で"
        "最後の軸に移せます。"
    )

    return hint


def rays_message(shapes: Shapes, node: ast.Call) -> str:
    """
    光線を作る関数に, 画像, カメラの位置, 焦点距離と主点を, この順で渡していな
    いことと, 写真の画素の数と違う範囲から画素を引いていることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        rays の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 大きさが分からなければ空)
    """
    wanted = (("画像", ("色", "縦", "横")),
              ("カメラの位置 (camera_pose)", (3, 4)),
              ("焦点距離と主点 (camera_intrinsics)", (4,)))
    for place, (item, (name, form)) in enumerate(zip(node.args, wanted), 1):
        sizes = shapes.tree(item)
        if sizes is None:
            continue
        tail = sizes[len(sizes) - len(form):] if len(sizes) >= len(form) else (
            None
        )
        if tail is None or place > 1 and any(map(differ, tail, form)):
            message = (
                f"rays の {place} つ目には、{name}を渡してください。1 件が "
                f"{' x '.join(map(str, form))} の値です。{value_text(item, sizes)}"
                " は使えません。"
            )
            return message

    # 数を 1 つだけ書いたら, 選ぶ数を書いたつもりとみなす
    if len(node.args) < 4:
        return ""
    if shapes.drawn(node.args[3]) == []:
        return (
            "rays の 4 つ目には、使う画素の番号を並べて渡してください。32 x 32 の"
            "画像から 64 本を選ぶなら、randint(32 * 32, 64) と書きます。"
        )

    # 画素の数より小さい範囲から引くと, 写真の上の方だけを学んで進む
    source = named_row(shapes.book.rows, node.args[3])
    limit = shapes.count(source.args[0]) if (
        isinstance(source, ast.Call) and source.func.id == "randint"
    ) else None
    high, wide = (shapes.tree(node.args[0]) or [None] * 3)[-2:]
    message = ""
    if limit is not None and isinstance(high, int) and isinstance(
        wide, int
    ) and limit != high * wide:
        message = (
            f"縦 {high}、横 {wide} の画像の画素は {high * wide:,} 個 ({high} * "
            f"{wide}) なのに、{limit:,} "
        ) + (
            PARTLY_HINT if limit < high * wide else
            "個から選ぶので、無い画素の番号が出ます。"
        )

    return message


def lone_axis_message(shapes: Shapes, node: ast.Call) -> str:
    """
    最後の軸に値が 1 つしか無いのに, その軸に沿って計算することを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        LAST_AXIS の関数の, dim= の無い呼び出し

    Returns
    ----------
    message: str
        直す所の文 (値が並んでいるか, 大きさが分からなければ空)
    """
    sizes = shapes.tree(node.args[0])
    if not sizes or sizes[-1] != 1:
        return ""
    axes = [axis for axis, size in enumerate(sizes) if size != 1]
    if not axes:
        return ""
    right = copy.deepcopy(node)
    right.keywords.append(ast.keyword("dim", ast.Constant(axes[-1])))
    message = (
        f"{ast.unparse(node)} は最後の軸に沿って計算しますが、"
        f"{value_text(node.args[0], sizes)} の最後の軸には、値が 1 つしかあり"
        f"ません。{'先頭' if axes[-1] == 0 else f'{axes[-1] + 1} つ目'}の軸に沿"
        f"って計算するなら、「{ast.unparse(right)}」と書いてください。"
    )

    return message


def single_axis_message(shapes: Shapes, tree: ast.AST) -> str:
    """
    dim= で書いた軸に値が 1 つしか無く, つもりの計算になっていない所を伝える関数

    1 列の番号の表を one_hot に渡すと 件数 x 1 x 種類の数 になり, dim=1 で合計や
    最大を求めても, 並んだ値はまとまらない. エラーにならずに学習が終わり, 答えだ
    けが違う. 1 列の表の値を件ごとに足す式や, 白黒の画像の色の軸をまとめる式は正
    しいので, 番号の列から作った値だけを伝える

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        式の構文木

    Returns
    ----------
    message: str
        何が起きるかと, 書き方の文 (そう計算する所が無ければ空)
    """
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and node.func.id in (*REDUCED, *LAST_AXIS)]
    for node in calls:
        name, value = node.func.id, node.args[0]
        dim = next((item.value for item in node.keywords
                    if item.arg == "dim"), None)
        sizes = shapes.tree(value) if len(node.args) == 1 else None
        axis = shapes.count(dim, signed=True) if sizes else None
        if axis is None or not -len(sizes) <= axis < len(sizes) or (
            sizes[axis] != 1
        ):
            continue

        # 番号の列を件ごとの番号にすると, 同じ dim= で並んだ値に沿った計算になる
        picker, place = ColumnPicker(shapes), axis % len(sizes)
        picked = shapes.tree(picker.visit(copy.deepcopy(value)))
        rest = sizes[:place] + sizes[place + 1:]
        fixed = axis >= 0 and picker.is_few() and picked == rest and (
            place < len(rest)
        )
        if not fixed and name not in SETTLED:
            continue
        message = (
            f"{value_text(value, sizes)} は、{place + 1} つ目の軸に値が 1 つし"
            f"かありません。{name} の dim={axis} は、その軸に沿った計算なので、"
        ) + (
            f"いつも {SETTLED[name]} になります。" if name in SETTLED
            else f"並んだ {rest[place]} 個の値はまとまりません。"
        )
        if fixed:
            message += (f"{rest[place]} 個の値に沿って計算するなら、"
                        f"{picker.changes()}と書きます。")
        elif name == "softmax" and place == len(sizes) - 1:
            message += (f"0 から 1 の値にするなら、「sigmoid({written(value)})」"
                        "と書きます。")

        return message

    return ""


def unmerged_message(shapes: Shapes, tree: ast.AST) -> str:
    """
    1 つしか値の無い軸に沿った計算を, 式に使う途中の量もたどって探す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        式の構文木

    Returns
    ----------
    message: str
        single_axis_message の文 (式と途中の量のどこにも無ければ空)
    """
    used = {name for word in formula_names(tree)
            for name in shapes.book.reach(word)}
    rows = [row for name, row in shapes.book.rows.items() if name in used]
    message = next(filter(None, (
        single_axis_message(shapes, item) for item in [tree, *rows]
    )), "")

    return message


def differ(*sizes: object) -> bool:
    """
    はっきり分かる軸の大きさが, そろっていないかを返す関数

    Parameters
    ----------
    sizes: object
        比べる軸の大きさ (分からない軸は比べない. 件数の軸は, 頂点の数と辺の
        数のように, グラフのデータのものどうしだけ比べる)

    Returns
    ----------
    different: bool
        違うものがあれば True
    """
    kinds = [{size for size in sizes if isinstance(size, int)},
             {size for size in sizes if size in PER_ROWS.values()}]
    different = any(len(kind) > 1 for kind in kinds)

    return different


def place_message(shapes: Shapes, node: ast.Call) -> str:
    """
    最大か最小の番号を, どの軸で取るかを書いていないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        argmax か argmin の呼び出し (dim の無いもの)

    Returns
    ----------
    message: str
        直す所の文 (軸が 1 つなら空)
    """
    name, value = node.func.id, node.args[0]
    sizes = shapes.tree(value)
    message = (
        f"{value_text(value, sizes)} には軸が {len(sizes)} つあります。どの軸"
        f"で番号を取るかを、{name}({ast.unparse(value).replace('**', '^')}, "
        "dim=-1) のように書いてください。"
    ) if sizes and len(sizes) > 1 else ""

    return message


def joined_message(shapes: Shapes, node: ast.Call) -> str:
    """
    つなぐ値か並べる値の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        cat か stack の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    name = node.func.id
    given = [shapes.tree(item) for item in node.args]
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               ast.Constant(value=0))
    axis = shapes.count(dim, signed=True)
    if None in given or axis is None:
        return ""
    texts = " と ".join(map(value_text, node.args, given))
    count = len(given[0]) + (name == "stack")
    if name == "cat" and [] in given or len({*map(len, given)}) > 1:
        hint = lined_hint(node, given) or picked_hint(shapes, node)
        message = f"{texts} は、軸の数をそろえてください。{hint}"
    elif not -count <= axis < count:
        message = (f"dim={axis} に当たる軸がありません。{name} の dim に書ける"
                   f"のは、{-count} から {count - 1} までです。")
    else:
        others = [place for place in range(len(given[0]))
                  if name == "stack" or place != axis % count]
        called = "" if isinstance(node, List) else f" {name} で"
        message = (
            f"{texts} は、大きさが違うので{called}"
            f"{'並べ' if name == 'stack' else 'つなげ'}られません。"
        ) + (
            picked_hint(shapes, node)
            or f"{'' if name == 'stack' else 'つなぐ軸のほかの'}大きさをそろえ"
            "てください。"
        ) if any(differ(*(sizes[place] for sizes in given))
                 for place in others) else ""
        message = message and (sides_message(shapes, node.args) or message)

    return message


def lined_hint(node: ast.Call, given: list[list]) -> str:
    """
    1 つの数を並べる書き方を返す関数

    Parameters
    ----------
    node: ast.Call
        cat か stack の呼び出し
    given: list[list]
        渡した値の大きさ

    Returns
    ----------
    hint: str
        書き方の文 (1 つの数が無いか, 表に足すものなら空)
    """
    texts = [ast.unparse(item).replace("**", "^") for item in node.args]
    if [] not in given or max(map(len, given)) > 1:
        return ""

    # 並びに足すときは, 1 個の並びにする
    mixed = any(given)
    listed = ", ".join(f"[{text}]" if mixed and not sizes else text
                       for text, sizes in zip(texts, given))
    whole = f"cat({listed})" if mixed else f"[{listed}]"
    hint = f"「{whole}」と書くと、1 つの並びになります。"

    return hint


def reshape_message(shapes: Shapes, node: ast.Call) -> str:
    """
    変えた後の形が, 値の数と合わないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        reshape の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 数が決まらなければ空)
    """
    value, *counts = node.args
    sizes = shapes.tree(value)
    counts = [shapes.count(item, signed=True) for item in counts]
    if counts.count(-1) > 1:
        return "reshape の -1 は、1 か所だけに書いてください。"
    unsettled = settled_message(shapes, node)
    if unsettled:
        return unsettled
    if sizes is None or not all(
        isinstance(size, int) for size in (*sizes, *counts)
    ):
        return ""
    total = math.prod(sizes)
    fixed = math.prod(count for count in counts if count != -1)
    fits = not total % max(fixed, 1) if -1 in counts else fixed == total
    message = "" if fits else (
        f"reshape の大きさ ({size_text(counts)}) が、"
        f"{value_text(value, sizes)} の値の数 {total} と合いません。掛けて "
        f"{total} になる大きさか、1 か所に -1 を書いてください。"
    )

    return message


def grouped_message(shapes: Shapes, node: ast.Call) -> str:
    """
    番号と, まとめる値の数が合わないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        sum_at, min_at, max_at の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    message = grouped_sides_message(shapes, node) or (
        settled_message(shapes, node)
    )
    if message:
        return message
    name = node.func.id
    value, index = (shapes.tree(item) for item in node.args[:2])
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    axis = 0 if dim is None else shapes.count(dim, signed=True)
    if index == []:
        return f"{name} の 2 つ目には、番号の並びを書いてください。"
    span = number_span(shapes, node.args[1])
    count = shapes.slots(node.args[2]) if len(node.args) > 2 else None
    if span and isinstance(count, int) and span[1] >= count:
        message = (
            f"{name} の番号 {ast.unparse(node.args[1])} は {span[0]} から "
            f"{span[1]} までなので、3 つ目の数は {span[1] + 1} 以上にしてくだ"
            f"さい (今は {count})。"
        )
        return message
    if not value or index is None or axis is None:
        return ""
    if not -len(value) <= axis < len(value):
        message = (f"dim={axis} に当たる軸が、"
                   f"{value_text(node.args[0], value)} にありません。")
        return message
    part = value[axis % len(value):][:len(index)]
    message = "" if len(part) == len(index) and not any(
        map(differ, part, index)
    ) else (
        f"{value_text(node.args[0], value)} と、番号の並び "
        f"{value_text(node.args[1], index)} の数が合いません。"
        f"{'先頭' if dim is None else f'dim={axis} '}の軸に、番号と同じ数だけ"
        "値を並べてください。" + (
            "番号の軸が先頭でなければ、dim= で指定してください。"
            if dim is None and len(value) > len(index) else ""
        )
    )

    return message


def contracted_message(shapes: Shapes, node: ast.Call) -> str:
    """
    einsum に書いた軸の名前と, 渡した値の大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        einsum の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    terms = node.args[0].value.replace(" ", "").split("->")[0].split(",")
    known: dict[str, list] = {}
    for term, item in zip(terms, node.args[1:]):
        sizes = shapes.tree(item)
        if sizes is None:
            continue
        if len(term) != len(sizes):
            message = (
                f"einsum の {term} は軸が {len(term)} つの書き方ですが、渡した"
                f" {value_text(item, sizes)} の軸は {len(sizes)} つです。"
            )
            return message
        for name, size in zip(term, sizes):
            known.setdefault(name, []).append(size)
    wrong = next((name for name, sizes in known.items() if differ(*sizes)),
                 None)
    message = "" if wrong is None else (
        f"einsum の軸 {wrong} の大きさが、値によって違います ("
        + " と ".join(str(size) for size in dict.fromkeys(known[wrong])
                      if size not in (None, ROWS)) + ")。"
    )

    return message


def solved_message(shapes: Shapes, node: ast.Call) -> str:
    """
    方程式の左の行列と右の値の, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        solve か lstsq の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    name = node.func.id
    table, target = (shapes.tree(item) for item in node.args[:2])
    if table is None:
        return ""
    left = value_text(node.args[0], table)
    if len(table) < 2:
        message = (f"{name} の 1 つ目には、行と列のある表を渡してください "
                   f"({left})。")
        return message
    if name == "solve" and differ(*table[-2:]):
        message = (
            "solve の 1 つ目には、行と列の数が同じ表を渡してください "
            f"({left})。違うときは、lstsq で、差が最小になる解を求められます。"
        )
        return message
    right = ast.unparse(node.args[1])
    if not target:
        message = (
            f"{name} の 2 つ目には、並んだ値を渡してください。{right} は 1 つ"
            "の数です。"
        ) if target == [] and differ(table[-2], 1) else ""
        return message
    listed = is_listed(table, target)
    rows = target[-1] if listed else target[-2]
    if differ(rows, table[-2]):
        turned = solved_text(node, f"transpose({right})", "transpose({})")
        advice = "" if len(target) < 2 or target[-1] != table[-2] else (
            f"{right} の行ごとに解くなら、「{turned}」と書いてください。"
        )
        message = (f"{left} と {value_text(node.args[1], target)} は、行の数が"
                   f"違うので、{name} で解けません。{advice}")
        return message

    # 行列の枚数は, 同じか, どちらかが 1 枚
    fits = not any(differ(*pair) and 1 not in pair for pair in zip(
        reversed(table[:-2]), reversed(target[:-2])
    ))
    if not listed and not fits:
        message = (f"{left} と {value_text(node.args[1], target)} は、行列の枚"
                   f"数が違うので、{name} で解けません。")
        return message

    # 行列ごとの並びとも, どの行列にも使う表とも読める形は, ML-Found が断る
    shape = ", ".join(map(str, target[1:]))
    axes = ", ".join(":" * len(target))
    single = solved_text(node, f"reshape({right}, -1, {shape}, 1)")
    whole = solved_text(node, f"reshape({right}, 1, {target[0]}, {shape})")
    message = (
        f"{value_text(node.args[1], target)} は、行列ごとに 1 つずつの並びと"
        f"も、どの行列にも使う {rows} 行の表とも読めます。1 つずつの並びなら「"
        f"{single}[{axes}, 0]」、どの行列にも使う表なら「{whole}」と書いてくだ"
        "さい。"
    ) if listed and fits and target[-2:-1] == [rows] != [1] and all(
        isinstance(size, int) for size in target
    ) else ""

    return message


def clouds_message(shapes: Shapes, node: ast.Call) -> str:
    """
    比べる 2 つの点の集まりの, 大きさの食い違いを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        dist か chamfer の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    name, sizes = node.func.id, [shapes.tree(item) for item in node.args]
    if len(sizes) < 2 or None in sizes:
        return ""
    texts = [value_text(*pair) for pair in zip(node.args, sizes)]
    if differ(sizes[0][-1], sizes[1][-1]):
        message = (
            f"{name} で比べる {texts[0]} と {texts[1]} は、点の座標の数が違い"
            "ます。最後の軸を、点の座標にしてください。"
        )
        return message
    items = (reversed(size[:-2]) for size in sizes)
    message = "" if not any(
        differ(*pair) and 1 not in pair for pair in zip(*items)
    ) else (
        f"{name} で比べる {texts[0]} と {texts[1]} は、件の数が違います。形は、"
        "件 × 点の数 × 次元 の順にしてください。"
    )

    return message


def solved_text(node: ast.Call, right: str, form: str = "{}") -> str:
    """
    右の値を書き換えた, 方程式を解く式を返す関数

    Parameters
    ----------
    node: ast.Call
        solve か lstsq の呼び出し
    right: str
        右の値の新しい書き方
    form: str = "{}"
        解いた値を囲む書き方

    Returns
    ----------
    text: str
        書き換えた式
    """
    given = [ast.unparse(item) for item in node.args]
    given[1] = right
    text = form.format(f"{node.func.id}({', '.join(given)})")
    text = text.replace("**", "^")

    return text


def eye_message(shapes: Shapes, node: ast.Call) -> str:
    """
    単位行列の行の数に, 数でない値を渡していることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        eye の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (1 以上の整数か, 大きさが分からなければ空)
    """
    unsettled = settled_message(shapes, node)
    if unsettled:
        return unsettled
    item = node.args[0]

    # 件数を count で数えても, 計算した値なので行の数には使えない
    counted = [call.args[0] for call in ast.walk(item)
               if isinstance(call, ast.Call) and call.args]
    given = next((part for part in (item, *counted)
                  if shapes.tree(part)), None)
    if given is None:
        return ""
    sizes = shapes.tree(given)
    message = "eye の括弧の中には、行の数を整数で書いてください (例: eye(3))。" + (
        f"{value_text(item, sizes)} は、1 つの数ではありません。"
        if given is item else
        f"{ast.unparse(item).replace('**', '^')} は、計算して決まる値なので使え"
        "ません。"
    )
    column = next((part.id for part in ast.walk(given)
                   if isinstance(part, ast.Name)
                   and len(shapes.tree(part) or []) == 2), None)
    if is_rows(sizes[0]) and column is not None:
        message += (
            f"件どうしの表で、同じ件の所だけを 1 にするなら、where(dist({column}"
            f", {column}) == 0, 1, 0) と書きます ({column} が同じ値の件どうしも "
            "1 になります)。"
        )
    elif isinstance(sizes[0], int):
        message += f"{value_text(given, sizes)} の行の数なら、eye({sizes[0]}) です。"

    return message


# 関数から, 渡した値の大きさの確かめ方
CHECKS: dict[str, Callable[[Shapes, ast.Call], str]] = {
    **dict.fromkeys(SIZED, settled_message),
    "chamfer": clouds_message, "dist": clouds_message, "rays": rays_message,
    "argmax": place_message, "argmin": place_message, "cat": joined_message,
    "stack": joined_message, "reshape": reshape_message,
    "einsum": contracted_message, "conv": filter_message, "eye": eye_message,
    "blur": blur_message, "resample": places_message,
    "put": put_message,
    **dict.fromkeys(GROUPED, grouped_message),
    **dict.fromkeys(SOLVERS, solved_message)
}


def whole_message(shapes: Shapes, tree: ast.expr) -> str:
    """
    小さくする式か確認に使う値が, 1 つの数にならないことを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        直す所の文 (守る条件か, 1 つの数になるか, 分からなければ空)
    """
    sizes = shapes.tree(tree)
    if isinstance(tree, ast.Compare) or not sizes or all(
        size in (1, None) for size in sizes
    ):
        return ""
    shape = size_text([size for size in sizes if size is not None])
    rows = f"{sizes[0]}の分だけ" if is_rows(sizes[0]) else f"{shape} 個"
    message = (
        f"式の値が 1 つの数になりません ({rows}並びます)。" + SINGLE_HINT
    )

    return message
