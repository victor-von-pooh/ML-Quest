# 役割「式で組み立てる」の, 学習の後に測った値を渡す行 (推定した向き (波 を渡す):
# A(波)) の, 渡す件の数. 乱数で作る値は件の数を式に書くので, その後の式にも同じ数を
# 書ける. 学習はそのまま進むが, 使うときに違う数の件を渡すと計算できない. 学習のコ
# ードは 1 件だけを渡して先に試し, 学習の始めで止まるので, その前に行で伝える
import ast
import copy
import math
import re
from typing import Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_check import Checker, used_names
from ml_quest.compose_chosen import parsed, wrapped
from ml_quest.compose_counts import MADE, picked
from ml_quest.compose_fit import changed_states, misfit, written_trees
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_shapes import OUTSIDE, Shapes, Size, Sizes, is_rows
from ml_quest.compose_takes import (
    SHAPED, cut_book, reached, shared_message, taken_message, taken_title
)
from ml_quest.formula_book import draws_any
from ml_quest.formula_syntax import parse_formula

# 試す件の数を決めるときに足し合わせる, 式に書いた数の上限 (光の速さのような, 大
# きさではない数を除く)
MOST_SIZE = 1_000_000


class Passed(NamedTuple):
    # 測った値を渡す行 1 つ分の, 読んだ行, データの名前から 1 件の形, 使う値の式
    # (横に並べる値も含む), 渡す名前から学習のときの大きさ, 学習のときの件の数
    reading: Reading
    data: Mapping[str, Optional[list]]
    texts: list[str]
    sizes: dict[str, list[int]]
    count: int


class Change(NamedTuple):
    # 行 1 つの中の直し方. 欄の名前, 行の名前, 書いた呼び出し, 直した呼び出し, 画
    # 面で伝える言い方
    place: str
    name: str
    old: str
    new: str
    told: str


def check_evens(checker: Checker) -> None:
    """
    測った値を渡す全ての行で, 一緒に渡す値の件の数が同じかを確かめ, 直す所を足す関
    数

    渡す値は, 学習の後に 1 件ずつ組にして読むので, 件の数が違うと組にできない. 1 件
    だけ作る値は, 学習のコードが, ほかの値の件の数に合わせて広げる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの (直す所の無い行. 直す所を faults に足す)

    Returns
    ----------
    None
    """
    reading = checker.reading
    shapes = Shapes(drawn_reading(reading), checker.data, OUTSIDE)
    for name, item in reading.uses.items():
        sizes = {key: shapes.tree(ast.Name(id=key))
                 for key in item.get("takes") or ()}
        counts = {key: size[0] for key, size in sizes.items()
                  if size and size[0] not in (None, 1)}
        if len({*counts.values()}) < 2:
            continue

        # 答えと件の数が違う値は, どの件にも同じ値として, 渡さずに使える. 答えの件
        # の数がどの値とも違う式では, どれを渡すのかが分からない
        made = shapes.tree(parse_formula(item["formula"], reading.models,
                                         mixed=True))
        others = [key for key, count in counts.items() if count != made[0]
                  ] if made and made[0] in counts.values() else []
        reading.faults.append(Fault(
            "uses", *reading.lines[("uses", name)],
            *uneven_message(checker, name, item, counts, others)
        ))


def uneven_message(
    checker: Checker, name: str, item: Mapping, counts: Mapping[str, Size],
    others: list[str]
) -> tuple[str, str]:
    """
    件の数が違う値を一緒に渡す行の, 直し方を伝える文を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前
    counts: Mapping[str, Size]
        渡す名前から件の数
    others: list[str]
        答えと件の数が違う名前 (答えの件の数がどの値とも違えば空)

    Returns
    ----------
    message: str
        直す所の文
    example: str
        直した行 (決まった値にする値が分からないか, できなければ空)
    """
    told = "、".join(
        f"{key} は " + ("1 回の学習で使う件数" if is_rows(count) else
                       f"{count} 件") for key, count in counts.items()
    )
    head = (f"一緒に渡す値は、件数をそろえてください。{told}なので、推論の段階で "
            "1 件ずつ組にして渡せません。")
    kept = [key for key in item["takes"] if key not in others]
    rows = fixed_values(checker, name, item, kept)
    if not rows:
        return f"{head}1 件に 1 つずつ並ぶ値だけを渡す式にしてください。", ""
    places = "、".join(
        f"「{checker.reading.lines[('names', key)][1]}」を「{row}」に"
        for key, row in rows.items()
    )
    apart, whole = "、".join(others), "、".join(
        key for key in counts if key not in others
    )
    message = (
        f"{head}1 件ごとに違う {apart} を渡すなら、{whole} と同じ件数だけ作ってくだ"
        f"さい。どの件にも同じ {apart} を使うなら、「式で使うもの」の{places}替えて"
        f"決まった値にし、{apart} を渡す名前から外してください。"
    )

    return message, taken_title(name, item, kept)


def fixed_values(
    checker: Checker, name: str, item: Mapping, kept: list[str]
) -> dict[str, str]:
    """
    件の数が違う値を, 初めに 1 度だけ作る決まった値にする行を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前
    kept: list[str]
        渡すままにする名前 (答えと件の数が同じ値と, 1 件だけ作る値)

    Returns
    ----------
    rows: dict[str, str]
        「式で使うもの」の行の名前から, 直した行 (決まった値から作れない値があるか,
        直しても渡せなければ空)
    """
    reading, data = checker.reading, checker.data
    book = Shapes(reading, data, OUTSIDE).book
    others = [key for key in item["takes"] if key not in kept]
    moved = [row for row in reading.values
             if any(row in reached(key, book) for key in others)]
    if not others or not {*others} <= {*moved} or any(
        {*moved} & reached(key, book) for key in kept
    ):
        return {}
    fixed = copy.copy(reading)
    fixed.values = {row: text for row, text in reading.values.items()
                    if row not in moved}
    fixed.constants = {**reading.constants,
                       **{row: reading.values[row] for row in moved}}
    settled = Checker(fixed, data, checker.traits)
    if any(settled.settled_message(reading.values[row]) for row in moved) or (
        taken_message(fixed, data, name,
                      {**item, "takes": dict.fromkeys(kept)})[0]
    ):
        return {}
    rows = {
        row: re.sub(r"\s*[=＝]", ":", reading.lines[("names", row)][1], count=1)
        for row in moved
    }

    return rows


def check_counts(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> set[str]:
    """
    測った値を渡す全ての行で, 学習のときと違う数の件を渡しても計算できるかを確か
    め, 直す所を足す関数

    渡す値を 1 件だけで作る課題は, 学習はできて, 学習の後に使えないだけなので, 止
    めずに, 確認を求める所に足す

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの. 直す所を faults か notes に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    names: set[str]
        直す所のあった使う値の名前
    """
    told, names = set(), set()
    for name, item in reading.uses.items():
        passed = passed_part(reading, data, item)
        if passed is None:
            continue
        found = reading.faults if passed.count > 1 else reading.notes
        faults = count_faults(passed, name, item)
        if faults:
            names.add(name)
        for fault in faults:
            if (fault.field, fault.line) not in told and fault not in found:
                told.add((fault.field, fault.line))
                found.append(fault)

    # 乱数を一緒に渡す案内は, 確認を求める所にも出ているので, 1 度だけ伝える
    reading.notes[:] = [note for note in reading.notes
                        if note not in reading.faults]

    return names


def count_faults(
    passed: Passed, name: str, item: Mapping
) -> list[Fault]:
    """
    学習のときと違う数の件を渡すと計算できない行を返す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    faults: list[Fault]
        直す所 (どの数の件を渡しても計算できれば空)
    """
    if misfit_rows(passed, passed.count):
        return []
    other = other_count(passed)
    found = misfit_rows(passed, other)
    if not found:
        return []

    # 渡す値を作った乱数を後でも使う式は, 件の数をそろえても, 引き直すと渡した値と
    # 合わなくなる
    reading, count = passed.reading, passed.count
    changes = needed_changes(passed, other)
    shared = redrawn_rows(passed, changes)
    if shared:
        return [Fault("uses", *reading.lines[("uses", name)],
                      *shared_message(name, item, shared))]
    head = (
        f"「{name}」で渡す {'、'.join(passed.sizes)} の件数は、学習のときの "
        f"{count} 件と同じとは限りません。" if count > 1 else
        f"学習はできますが、このままでは「{name}」を推論の段階で使えません。"
    ) + f"この行は {count} 件のときしか計算できないので、"
    faults = []
    for place, row in dict.fromkeys(
        [change[:2] for change in changes] or found
    ):
        own = [change for change in changes if change[:2] == (place, row)]
        field, line = reading.row_place(row) if place == "names" else (
            "uses", name
        )
        number, shown = reading.lines[field, line]
        way = "、".join(change.told for change in own) or (
            f"{written_count(passed, (place, row))}どの件数を渡しても計算できる式に"
        )
        faults.append(Fault(
            field, number, shown, f"{head}{way}替えてください。",
            changed_line(shown, own)
        ))

    return faults


def passed_part(
    reading: Reading, data: Mapping[str, Optional[list]], item: Mapping
) -> Optional[Passed]:
    """
    測った値を渡す行から, 件の数を確かめるのに要るものを集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    passed: Optional[Passed]
        確かめるのに要るもの (件の数を式に書いた値を渡す行でなければ None)
    """
    shapes = Shapes(drawn_reading(reading), data, OUTSIDE)
    sizes = {name: shapes.tree(ast.Name(id=name))
             for name in item.get("takes") or ()}
    if not sizes or not all(
        size and all(isinstance(axis, int) for axis in size)
        for size in sizes.values()
    ):
        return None

    # 長さ 1 の軸は, ほかの値の件の数に合わせて広がる
    counts = {size[0] for size in sizes.values()} - {1} or {1}
    passed = Passed(
        reading, data, [item["formula"], *item.get("beside", [])], sizes,
        *counts
    ) if len(counts) == 1 else None

    return passed


def drawn_reading(reading: Reading) -> Reading:
    """
    整数の乱数を, 書いた数だけ並ぶ値に替えた行を返す関数

    整数の乱数は, データの件を選ぶためにも引くので, 1 つ目の軸が, ふつうは入れた
    データの件数とみなされる

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    drawn: Reading
        大きさを求めるためだけの行 (値は違う)
    """
    drawn = copy.copy(reading)
    drawn.values = {}
    for name, text in reading.values.items():
        source, tree = parsed(text)
        changed = source
        for node in ast.walk(tree or ast.Constant(0)):
            if isinstance(node, ast.Call) and node.func.id == "randint":
                sizes = [ast.get_source_segment(source, item)
                         for item in node.args[1:]]
                changed = changed.replace(
                    ast.get_source_segment(source, node),
                    f"zeros({', '.join(sizes)})"
                )
        drawn.values[name] = changed

    return drawn


def given_reading(
    reading: Reading, data: Mapping[str, Optional[list]], item: Mapping
) -> tuple[Reading, dict[str, Optional[list]]]:
    """
    測った値を渡す名前を, 入れたデータとみなした行を返す関数

    学習の後には, 渡す値はデータの列と同じように, 1 件に 1 つずつ並ぶ

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    given: tuple[Reading, dict[str, Optional[list]]]
        渡す値を求める式を除いた行と, 渡す名前の 1 件の形を足したデータ (形が分
        からない値では None)
    """
    names, shown = {*item["takes"]}, dict(data)
    shapes = Shapes(drawn_reading(reading), data, OUTSIDE)
    for name in names:
        size = shapes.tree(ast.Name(id=name))
        shown[name] = size[1:] if size and all(
            isinstance(axis, int) for axis in size[1:]
        ) else None
    made = copy.copy(reading)
    made.values = {name: text for name, text in reading.values.items()
                   if name not in names}
    made.loops = {name: loop for name, loop in reading.loops.items()
                  if not names & {*loop["state"]}}

    return made, shown


def narrowed(
    passed: Passed, count: int, changes: Iterable[Change] = ()
) -> Reading:
    """
    測った値を決まった件の数だけ渡したときの, 使う値の計算に要る行だけを残す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    count: int
        渡す件の数
    changes: Iterable[Change] = ()
        行の直し方

    Returns
    ----------
    reading: Reading
        渡す名前を, 渡す件の数だけ並べた値に替え, 渡した後の計算に要る行だけを残
        したもの (使う値は, 式の番号で引く)
    """
    whole, sizes = passed.reading, passed.sizes
    shapes = Shapes(whole, passed.data, OUTSIDE)
    cut = cut_book(shapes.book, sizes)
    used = set().union(*(
        used_names(parse_formula(text, whole.models, mixed=True), cut)
        for text in passed.texts
    ))
    changes, reading = [*changes], copy.copy(whole)
    reading.values = {
        name: rewritten("names", name, text, changes)
        for name, text in whole.values.items()
        if name in used and name not in sizes
    }
    for name, (first, *rest) in sizes.items():
        axes = [count if first == passed.count else first, *rest]
        made = f"zeros({', '.join(map(str, axes))})"
        reading.values[name] = made if shapes.is_real(
            ast.Name(id=name)
        ) else f"{made} * 1j"
    reading.constants = {
        name: rewritten("names", name, item, changes)
        if isinstance(item, str) else item
        for name, item in whole.constants.items()
    }
    reading.loops = {
        key: {**loop, "state": {
            name: {part: rewritten("names", name, str(text), changes)
                   for part, text in item.items()}
            for name, item in loop["state"].items()
        }} for key, loop in whole.loops.items()
        if used & {*loop["state"]} and not {*sizes} & {*loop["state"]}
    }
    reading.uses = {
        str(index): {"formula": rewritten("uses", "", text, changes)}
        for index, text in enumerate(passed.texts)
    }

    return reading


def rewritten(
    place: str, name: str, text: str, changes: Iterable[Change]
) -> str:
    """
    式 1 つに, その行の直し方を当てはめる関数

    Parameters
    ----------
    place: str
        欄の名前
    name: str
        行の名前 (使う値の欄では空)
    text: str
        式
    changes: Iterable[Change]
        全ての行の直し方

    Returns
    ----------
    changed: str
        直した式 (その行の直し方が無ければ, 書いたままの式)
    """
    own = [change for change in changes if change[:2] == (place, name)]
    changed = parsed(text)[0] if own else text
    for change in own:
        changed = changed.replace(change.old, change.new)

    return changed


def changed_line(shown: str, changes: Iterable[Change]) -> str:
    """
    直した行の例を作る関数

    Parameters
    ----------
    shown: str
        書いた行
    changes: Iterable[Change]
        その行の直し方

    Returns
    ----------
    line: str
        直した行 (直し方が無いか, 記号の書き方が違って替えられなければ空)
    """
    line = shown
    for change in changes:
        if change.old not in line:
            return ""
        line = line.replace(change.old, change.new)

    return line if line != shown else ""


def misfit_rows(
    passed: Passed, count: int, changes: Iterable[Change] = ()
) -> list[tuple[str, str]]:
    """
    測った値を決まった件の数だけ渡したときに, 大きさの合わない行を返す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    count: int
        渡す件の数
    changes: Iterable[Change] = ()
        行の直し方

    Returns
    ----------
    rows: list[tuple[str, str]]
        欄の名前と, 行の名前 (使う値の欄では空)
    """
    reading = narrowed(passed, count, changes)
    rows = [
        (place, name if place == "names" else "")
        for place, name, tree, sizes, steps in written_trees(
            Shapes(reading, passed.data), ("uses",)
        ) if misfit(sizes, tree, steps) or is_uneven(sizes, tree)
    ]
    outer = Shapes(reading, passed.data, OUTSIDE)
    rows += [("names", name) for loop in outer.book.loops.values()
             for name in changed_states(outer, loop)]

    return rows


def is_uneven(shapes: Shapes, tree: ast.expr) -> bool:
    """
    件の数の違う値を, 1 つのモデルに一緒に渡すか, 1 つの値の番号に並べているかを返
    す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Returns
    ----------
    uneven: bool
        そうしていれば True (件の数が分からない値と, 1 件だけの値は比べない)
    """
    reading, book = shapes.reading, shapes.book
    called = [node.func for node in ast.walk(tree)
              if isinstance(node, ast.Call)]
    for node in ast.walk(tree):
        given = []
        if isinstance(node, ast.Call) and node.func.id in reading.models:
            given = node.args
        elif isinstance(node, ast.Name) and node not in called:
            # 名前だけで書いたモデルには, モデルの行に書いた値を渡す
            owner = reading.outputs.get(node.id, node.id)
            given = [ast.Name(id=name) for name in book.models.get(owner, ())]
        elif isinstance(node, ast.Subscript) and isinstance(
            node.slice, ast.Tuple
        ):
            given = [item for item in node.slice.elts
                     if not isinstance(item, ast.Slice)]
        sizes = [shapes.tree(item) for item in given]
        counts = {size[0] for size in sizes
                  if size and isinstance(size[0], int)}
        if len(counts - {1}) > 1:
            return True

    return False


def use_sizes(passed: Passed, changes: Iterable[Change] = ()) -> list[Sizes]:
    """
    学習のときと同じ数の件を渡したときの, 使う値の大きさを返す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    changes: Iterable[Change] = ()
        行の直し方

    Returns
    ----------
    sizes: list[Sizes]
        使う値と, 横に並べる値の大きさ
    """
    reading = narrowed(passed, passed.count, changes)
    shapes = Shapes(reading, passed.data, OUTSIDE)
    sizes = [
        shapes.tree(parse_formula(item["formula"], reading.models, True))
        for item in reading.uses.values()
    ]

    return sizes


def other_count(passed: Passed) -> int:
    """
    学習のときの代わりに渡してみる, 件の数を決める関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    count: int
        式とモデルの行に書いた数と, 値の大きさを全て足したものより大きい素数. 式に
        出てくる大きさとも, それをつないだり掛けたりした大きさとも同じにならない
    """
    reading = narrowed(passed, passed.count)
    shapes = Shapes(reading, passed.data, OUTSIDE)
    trees = [
        *(parse_formula(text, reading.models, mixed=True)
          for _, _, text in row_texts(reading, ())),
        *(ast.Name(id=name) for name in (*reading.constants, *reading.models,
                                         *reading.outputs, *passed.data))
    ]
    numbers = [node.value for tree in trees for node in ast.walk(tree)
               if isinstance(node, ast.Constant)]
    numbers += [size for tree in trees for size in shapes.tree(tree) or []]
    numbers += map(int, re.findall(r"\d+", str(reading.networks)))
    count = 1 + sum(number for number in numbers
                    if isinstance(number, int) and number < MOST_SIZE)
    while any(count % part == 0 for part in range(2, math.isqrt(count) + 1)):
        count += 1

    return count


def needed_changes(passed: Passed, other: int) -> list[Change]:
    """
    違う数の件を渡しても計算できるようになる, 一番少ない直し方を選ぶ関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    other: int
        学習のときと違う件の数

    Returns
    ----------
    kept: list[Change]
        直し方 (全て直しても計算できないか, 学習のときの大きさが変わるなら空)
    """
    kept, sizes = row_changes(passed), use_sizes(passed)
    if not is_enough(passed, other, sizes, kept):
        return []
    for change in [*kept]:
        fewer = [item for item in kept if item != change]
        if is_enough(passed, other, sizes, fewer):
            kept = fewer

    return kept


def is_enough(
    passed: Passed, other: int, sizes: list[Sizes], changes: list[Change]
) -> bool:
    """
    直した行で, 学習のときの数の件も, 違う数の件も計算できるかを返す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    other: int
        学習のときと違う件の数
    sizes: list[Sizes]
        学習のときの, 使う値の大きさ
    changes: list[Change]
        行の直し方

    Returns
    ----------
    enough: bool
        どちらも計算でき, 学習のときの大きさが変わらなければ True
    """
    enough = not misfit_rows(passed, other, changes) and not misfit_rows(
        passed, passed.count, changes
    ) and use_sizes(passed, changes) == sizes

    return enough


def row_changes(passed: Passed) -> list[Change]:
    """
    件の数を書いた全ての呼び出しと, 大きさだけを借りる所の, 直し方を集める関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    changes: list[Change]
        直し方 (外側の呼び出しから並ぶ. 同じ行の同じ書き方は 1 つにまとめる)
    """
    reading = narrowed(passed, passed.count)
    shapes = Shapes(reading, passed.data, OUTSIDE)
    changes = [
        Change(place, name, *change)
        for place, name, text in row_texts(reading, passed.sizes)
        for change in call_changes(
            shapes, text, passed, name not in reading.constants
        )
    ]

    return [*dict.fromkeys(changes)]


def redrawn_rows(passed: Passed, changes: Iterable[Change]) -> list[str]:
    """
    直すと, 渡す値を作るときに引いた乱数をもう 1 度引くことになる行を返す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    changes: Iterable[Change]
        行の直し方

    Returns
    ----------
    rows: list[str]
        行の名前 (渡す値のもとになる行に, 乱数を引く直し方が無ければ空)
    """
    reading = passed.reading
    book = Shapes(reading, passed.data, OUTSIDE).book
    made = set().union(*(used_names(ast.Name(id=name), book)
                         for name in passed.sizes))
    rows = [
        change.name for change in changes if change.name in made
        and draws_any([parse_formula(change.new, reading.models, mixed=True)])
    ]

    return [*dict.fromkeys(rows)]


def written_count(passed: Passed, row: tuple[str, str]) -> str:
    """
    計算できない行の直し方が決まらないときに, 使わないほうがよい件の数の言い方を返
    す関数

    Parameters
    ----------
    passed: Passed
        測った値を渡す行
    row: tuple[str, str]
        計算できない行の, 欄の名前と行の名前

    Returns
    ----------
    told: str
        例: 台 に書いた 256 を使わず、 (件の数をどこにも書いていない課題と, 1 がほ
        かの大きさにも出てくる 1 件だけの課題では空)
    """
    found = [
        (place, name) for place, name, text in row_texts(
            narrowed(passed, passed.count), passed.sizes
        ) if any(isinstance(node, ast.Constant) and node.value == passed.count
                 for node in ast.walk(parsed(text)[1] or ast.Constant(0)))
    ] if passed.count > 1 else []
    names = "、".join(dict.fromkeys(name for _, name in found if name))
    where = "" if row in found or not names else f"{names} に書いた "

    return f"{where}{passed.count} を使わず、" if found else ""


def row_texts(
    reading: Reading, names: Iterable[str]
) -> list[tuple[str, str, str]]:
    """
    渡した後の計算に要る式を並べる関数

    Parameters
    ----------
    reading: Reading
        渡した後の計算に要る行だけを残したもの
    names: Iterable[str]
        渡す名前

    Returns
    ----------
    texts: list[tuple[str, str, str]]
        欄の名前, 行の名前 (使う値の欄では空), 式
    """
    names = {*names}
    texts = [
        *(("names", name, text) for name, text in reading.values.items()
          if name not in names),
        *(("names", name, text) for name, text in reading.constants.items()
          if isinstance(text, str)),
        *(("names", name, str(text)) for name, item in reading.states.items()
          for text in item.values()),
        *(("uses", "", item["formula"]) for item in reading.uses.values())
    ]

    return texts


def call_changes(
    shapes: Shapes, text: str, passed: Passed, moves: bool
) -> list[tuple[str, str, str]]:
    """
    式 1 つの中で, 件の数を書いた呼び出しと, 大きさだけを借りる所の直し方を集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    text: str
        式
    passed: Passed
        測った値を渡す行
    moves: bool
        渡す値を使える行か (初めに 1 度だけ計算する「:」の行なら False)

    Returns
    ----------
    changes: list[tuple[str, str, str]]
        書いた呼び出し, 直した呼び出し, 画面で伝える言い方
    """
    source, tree = parsed(text)
    nodes = sorted(
        (node for node in ast.walk(tree or ast.Constant(0))
         if isinstance(node, (ast.Call, ast.Subscript, ast.BinOp))),
        key=lambda node: (node.col_offset, -node.end_col_offset)
    )

    # 関数の括弧の中と式の全体では, 掛け算や足し算を括弧で囲まなくてよい
    alone = [tree, *(item for node in nodes if isinstance(node, ast.Call)
                     for item in node.args)]
    changes = []
    for node in nodes:
        old = ast.get_source_segment(source, node)
        name = node.func.id if isinstance(node, ast.Call) else ""
        new = borrowed_alike(shapes, node, passed) if moves else ""
        if isinstance(node, ast.Subscript):
            new = picked_alike(shapes, source, node, passed)
        if new:
            changes.append((old, new, f"{old} を {new} に"))
        elif name == "reshape":
            size = next((item for item in node.args[1:]
                         if shapes.count(item) == passed.count), None)
            if size is None or any(shapes.count(item, signed=True) == -1
                                   for item in node.args[1:]):
                continue
            sizes = [ast.get_source_segment(source, item)
                     for item in node.args]
            sizes[node.args.index(size)] = "-1"
            changes.append((
                old, f"reshape({', '.join(sizes)})",
                f"{old} の {ast.get_source_segment(source, size)} を -1 に"
            ))
        elif name in MADE:
            new = made_alike(shapes, source, node, passed) if moves else (
                made_once(shapes, source, node, passed)
            )
            if new:
                changes.append((
                    old, new if node in alone or not is_summed(new) else
                    f"({new})", f"{old} を {new} に"
                ))

    return changes


def picked_alike(
    shapes: Shapes, source: str, node: ast.Subscript, passed: Passed
) -> str:
    """
    件ごとに 1 列を番号で選ぶ書き方を, 件の数を書かない式に替える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    source: str
        式の全体
    node: ast.Subscript
        [ ] で選ぶ所
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    text: str
        式. 例: 点数[arange(64), 番号] なら sum(点数 * one_hot(番号, 5), dim=1) (ほか
        の選び方なら空)
    """
    places = node.slice.elts if isinstance(node.slice, ast.Tuple) else []
    sizes = shapes.tree(node.value)
    if len(places) != 2 or not sizes or len(sizes) != 2 or not (
        isinstance(places[0], ast.Call) and places[0].func.id == "arange"
        and [*map(shapes.count, places[0].args)] == [passed.count] == sizes[:1]
        and isinstance(sizes[1], int)
        and shapes.tree(places[1]) == [passed.count]
    ):
        return ""
    value, index = (ast.get_source_segment(source, item)
                    for item in (node.value, places[1]))

    return f"sum({wrapped(value)} * one_hot({index}, {sizes[1]}), dim=1)"


def is_summed(text: str) -> bool:
    """
    ほかの計算の中に書くときに, 括弧で囲む式かを返す関数

    Parameters
    ----------
    text: str
        式

    Returns
    ----------
    summed: bool
        足し算や掛け算なら True (関数の呼び出しなら False)
    """
    summed = isinstance(ast.parse(text, mode="eval").body, ast.BinOp)

    return summed


def made_once(
    shapes: Shapes, source: str, node: ast.Call, passed: Passed
) -> str:
    """
    初めに 1 度だけ作る, 件の数だけ同じ値を並べた表を, 1 件分の表に替える関数

    長さ 1 の軸は, ほかの値の件の数に合わせて広がるので, 計算の答えは変わらない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    source: str
        式の全体
    node: ast.Call
        zeros や normal の呼び出し
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    text: str
        式. 例: zeros(64, 3) なら zeros(1, 3) (件ごとに違う乱数の表か, 件の数を書
        いた呼び出しでなければ空)
    """
    name = node.func.id
    if name not in ("zeros", "ones") or len(node.args) < 2 or (
        shapes.count(node.args[0]) != passed.count
    ):
        return ""
    sizes = [ast.get_source_segment(source, item) for item in node.args[1:]]

    return f"{name}({', '.join(['1', *sizes])})"


def made_alike(
    shapes: Shapes, source: str, node: ast.Call, passed: Passed
) -> str:
    """
    決まった件の数だけ値を並べる呼び出しを, 渡した値と同じ件の数だけ並べる式に替え
    る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    source: str
        式の全体
    node: ast.Call
        zeros や normal の呼び出し
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    text: str
        式. 例: zeros(64, 32, 1) なら reshape(力, -1, 32, 1) * 0 (件の数を書いた呼
        び出しでなければ空)
    """
    place, alike, _ = MADE[node.func.id]
    counts = [shapes.count(item) for item in node.args[place:]]
    if counts[:1] != [passed.count] or None in counts:
        return ""

    text = alike.format(
        like=alike_text(shapes, counts[1:], passed),
        most=wrapped(ast.get_source_segment(source, node.args[0]))
    )

    # ones の書き方は, 括弧で囲んである
    return text[1:-1] if node.func.id == "ones" else text


def borrowed_alike(
    shapes: Shapes, node: ast.expr, passed: Passed
) -> str:
    """
    noise(元) や 0 * 元 のように, 大きさだけを借りる所を, 渡した値から借りる式に替
    える関数

    渡す値を作るときに使った値 (元) は, 学習の後には無いので, 渡してもらえない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        関数の呼び出しか計算
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    text: str
        式. 例: noise(見た), 0 * 見た (大きさだけを借りる所でなければ空)
    """
    lent = None
    if isinstance(node, ast.Call) and len(node.args) == 1:
        lent = node.args[0] if node.func.id in SHAPED else None
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        lent = next((side for side, zero in (
            (node.right, node.left), (node.left, node.right)
        ) if isinstance(zero, ast.Constant) and zero.value == 0), None)
    sizes = shapes.tree(lent) if lent is not None else None
    if not sizes or sizes[0] != passed.count or None in sizes:
        return ""
    like = alike_text(shapes, sizes[1:], passed)
    if isinstance(node, ast.Call):
        return f"{node.func.id}({like})"

    return f"0 * ({like})" if is_summed(like) else f"0 * {like}"


def alike_text(shapes: Shapes, rest: list[int], passed: Passed) -> str:
    """
    渡した値と同じ件の数だけ並ぶ, 決まった形の値の式を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    rest: list[int]
        1 件の形
    passed: Passed
        測った値を渡す行

    Returns
    ----------
    text: str
        式. 例: 見た[:, :1] * ones(1, 8) (値そのものは使わない)
    """
    # 件の数だけ並ぶ値から, 1 件の形が同じもの, 値の数が同じもの, 残りの順に選ぶ
    owns = {name: size[1:] for name, size in passed.sizes.items()
            if size[0] == passed.count}
    name = min(owns, key=lambda name: (
        owns[name] != rest, math.prod(owns[name]) != math.prod(rest)
    ))
    own, shown = owns[name], ", ".join(map(str, rest))
    if own == rest:
        like = name
    elif math.prod(own) == math.prod(rest):
        like = f"reshape({', '.join([name, '-1', *filter(None, [shown])])})"
    elif len(rest) > len(own):
        first = picked(name, len(own), 0) if own else name
        like = f"reshape({first}, -1{', 1' * len(rest)})"
    else:
        like = picked(name, len(own), len(rest))
    if math.prod(own) != math.prod(rest) and {*rest} - {1}:
        like += f" * ones(1, {shown})"
    text = like if shapes.is_real(ast.Name(id=name)) else f"abs({like})"

    return text
