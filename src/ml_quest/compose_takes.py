# 役割「式で組み立てる」の, 学習の後に使う値で, 途中の名前に測った値を渡す書き方
# (推定した向き (波 を渡す): A(波)). 式で作った値から元の量を当てる課題では, この
# 書き方が無いと, 学習の後の画面が, 答えを知りたい元の量のほうを聞く. 書いた行を確
# かめ, 書いていない課題では写せる 1 行を作る. 計算はしないので PyTorch を読まない
import ast
import copy
from typing import Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_check import called_names, used_names
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_shapes import OUTSIDE, Shapes, is_rows
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import DRAWS, formula_names, parse_formula

# 渡した値の形だけを使う, 乱数を引く関数 (値には依らない)
SHAPED = ("noise", "uniform_noise")

# モデルの答えを近づける関数と, 値を並べるか形を変えるだけの関数
NEARED = ("mse", "mae", "huber")
PLAIN = ("cat", "stack", "reshape")

# 足す, 引く, 掛ける, 割る
LINEAR = (ast.Add, ast.Sub, ast.Mult, ast.Div)


class Taken(NamedTuple):
    # 測った値を渡す名前, 当てたい元の量の名前, 渡す名前を書かないときに計算に要る
    # 座標とデータの名前 (元の量が乱数だけなら空)
    names: list[str]
    roots: list[str]
    needed: list[str]


class Emptied(ast.NodeTransformer):
    # noise(x) の x のように, 形だけを使う引数を外す部分
    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        形だけを使う関数から, 引数を外す関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        turned: ast.AST
            引数を外した呼び出し (ほかの関数なら, 中を調べたもの)
        """
        if isinstance(node.func, ast.Name) and node.func.id in SHAPED:
            return ast.Call(func=node.func, args=[], keywords=[])

        return self.generic_visit(node)


def emptied(tree: ast.expr) -> ast.expr:
    """
    形だけを使う引数を外した式を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木 (変えない)

    Returns
    ----------
    turned: ast.expr
        外した構文木
    """
    turned = Emptied().visit(copy.deepcopy(tree))

    return turned


def value_book(reading: Reading, book: Book) -> Book:
    """
    値の依り方だけを残した途中の量の表を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        途中の量と繰り返しの式 (変えない)

    Returns
    ----------
    made: Book
        形だけを使う引数を外し, ずっと同じ値を使う「:」の行を除いた表
    """
    made = copy.copy(book)
    made.rows = {name: emptied(tree) for name, tree in book.rows.items()
                 if name not in reading.constants}
    made.loops, made.owners, made.found = {}, {}, {}
    for name, loop in book.loops.items():
        turned = copy.copy(loop)
        turned.starts, turned.nexts = (
            {state: emptied(tree) for state, tree in part.items()}
            for part in (loop.starts, loop.nexts)
        )
        made.loops[name] = turned
        made.owners.update(dict.fromkeys(loop.starts, turned))

    return made


def cut_book(book: Book, names: Iterable[str]) -> Book:
    """
    測った値を渡す名前の先をたどらない, 途中の量の表を返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式 (変えない)
    names: Iterable[str]
        渡す名前

    Returns
    ----------
    made: Book
        渡す名前を, 計算して求める名前から除いた表
    """
    names, made = {*names}, copy.copy(book)
    made.rows, made.owners, made.outputs = (
        {name: item for name, item in part.items() if name not in names}
        for part in (book.rows, book.owners, book.outputs)
    )
    made.found = {}

    return made


def reached(name: str, book: Book) -> set[str]:
    """
    名前の値に関わる全ての名前を返す関数

    Parameters
    ----------
    name: str
        名前
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: set[str]
        名前 (関数とモデルも含む)
    """
    names = used_names(ast.Name(id=name), book)

    return names


def trees_of(name: str, book: Book) -> list[ast.expr]:
    """
    途中の量か繰り返しの状態の, 書いた式を返す関数

    Parameters
    ----------
    name: str
        名前
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    trees: list[ast.expr]
        式の構文木 (どちらでもない名前なら空)
    """
    if name in book.rows:
        return [book.rows[name]]
    loop = book.owners.get(name)
    trees = [] if loop is None else [*loop.starts.values(),
                                     *loop.nexts.values()]

    return trees


def moving_names(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> set[str]:
    """
    件ごとに変わる, 計算の元になる名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    names: set[str]
        範囲から取る座標と, データの名前
    """
    names = {*reading.places, *({*data} - {*reading.defined})}

    return names


def is_drawn(
    name: str, book: Book, moving: set[str]
) -> bool:
    """
    乱数だけから作る途中の量かを返す関数

    Parameters
    ----------
    name: str
        名前
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    drawn: bool
        乱数を引き, 座標とデータの値を使わなければ True
    """
    used = reached(name, book) if name in book else set()
    drawn = bool(used & {*DRAWS}) and not used & {*moving, *book.models}

    return drawn


def row_counts(
    name: str, shapes: Shapes, book: Book, moving: set[str]
) -> set[int]:
    """
    uniform(256, 3) のように件の数を数で書いた乱数の, 件の数を集める関数

    Parameters
    ----------
    name: str
        途中の量の名前
    shapes: Shapes
        名前ごとの大きさ
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    counts: set[int]
        件の数 (座標かデータを使う途中の量では, 件の数が決まっていないので空)
    """
    used = reached(name, book)
    if used & moving:
        return set()
    sizes = [shapes.tree(ast.Name(id=part)) for part in used
             if part in book.rows and is_drawn(part, book, moving)]
    counts = {size[0] for size in sizes if size}

    return counts


def plain_roots(
    reading: Reading, tree: ast.AST, book: Book, moving: set[str]
) -> set[str]:
    """
    元の量を足す, 掛ける, 並べるだけで作った式の, 元の量の名前を返す関数

    向き / 60 のように, 値の大きさをそろえた相手も, 向きそのものを当てる課題とみ
    なす. sin(3 * x) のように形の変わる相手では, x を当てる課題とは言えない

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.AST
        式の構文木
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    roots: set[str]
        座標, データ, 乱数だけから作る途中の量の名前 (ほかの作り方なら空)
    """
    if isinstance(tree, ast.Name):
        name = tree.id
        if name in moving or is_drawn(name, book, moving):
            return {name}
        return plain_roots(reading, book.rows[name], book, moving) if (
            name in book.rows
        ) else set()
    parts: list = []
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, LINEAR):
        parts = [tree.left, tree.right]
    elif isinstance(tree, ast.UnaryOp):
        parts = [tree.operand]
    elif isinstance(tree, ast.Subscript):
        parts = [tree.value]
    elif isinstance(tree, ast.Call) and tree.func.id in PLAIN:
        parts = tree.args

    # 決まっている値だけの所は, 元の量が無くてよい
    roots: set[str] = set()
    for part in parts:
        used = used_names(part, book)
        if not used & {*moving, *DRAWS}:
            if used & {*reading.unknowns, *book.models}:
                return set()
            continue
        found = plain_roots(reading, part, book, moving)
        if not found:
            return set()
        roots |= found

    return roots


def passed_values(
    tree: ast.expr, book: Book
) -> list[tuple[str, ast.expr]]:
    """
    式の計算で, モデルに渡す値を集める関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    passed: list[tuple[str, ast.expr]]
        モデルの名前と, 渡す値の構文木
    """
    trees = [tree]
    for name in sorted(used_names(tree, book)):
        trees += trees_of(name, book)
    passed = []
    for part in trees:
        for node in ast.walk(part):
            if isinstance(node, ast.Call) and node.func.id in book.models:
                passed += [(node.func.id, item) for item in node.args]
            elif isinstance(node, ast.Name) and node.id in book.models:
                passed += [(node.id, ast.Name(id=item))
                           for item in book.models[node.id]]

    return passed


def aimed_roots(
    reading: Reading, book: Book, moving: set[str]
) -> dict[str, set[str]]:
    """
    モデルごとに, 答えを近づける相手の元の量を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    aims: dict[str, set[str]]
        モデルの名前から, 元の量の名前
    """
    aims: dict[str, set[str]] = {}
    for item in (*reading.terms.values(), *reading.measures.values()):
        tree = parse_formula(item["formula"], reading.models, mixed=True)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.func.id in NEARED:
                pair = node.args[:2]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                pair = [node.left, node.right]
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and (
                isinstance(node.ops[0], ast.Eq)
            ):
                pair = [node.left, node.comparators[0]]
            else:
                continue
            for side, other in (pair, pair[::-1]):
                if not used_names(side, book) & {*book.models}:
                    continue
                roots = plain_roots(reading, other, book, moving)
                for name, _ in passed_values(side, book) if roots else ():
                    aims.setdefault(name, set()).update(roots)

    return aims


def measured_row(
    rows: list[str], value: ast.expr, roots: set[str], book: Book,
    moving: set[str]
) -> list[str]:
    """
    モデルに渡すまでの途中の量から, 測る値に当たるものを選ぶ関数

    測った値には雑音が入っているので, 雑音を足した所を選ぶ. 雑音を足さない式で
    は, モデルに渡す値を選ぶ

    Parameters
    ----------
    rows: list[str]
        元の量から作る途中の量の名前
    value: ast.expr
        モデルに渡す値
    roots: set[str]
        元の量の名前
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    names: list[str]
        測る値の名前
    """
    noisy = [name for name in rows if any(
        {*called_names(tree)} & {*DRAWS} or any(
            is_drawn(part, book, moving)
            for part in {*formula_names(tree)} - roots
        ) for tree in trees_of(name, book)
    )]
    if noisy:
        # 雑音を何度も足すなら, モデルに一番近い所
        return [max(noisy, key=lambda name: len(reached(name, book)))]
    names = [name for name in dict.fromkeys(formula_names(value))
             if name in rows]

    return names


def taken_for(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> Optional[Taken]:
    """
    式で作った値から元の量を当てる課題で, 測った値を渡す名前を選ぶ関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    tree: ast.expr
        学習の後に使う値の構文木

    Returns
    ----------
    taken: Optional[Taken]
        渡す名前 (元の量を当てる課題でないか, 測る値が 1 件に 1 つの数だけなら
        None)
    """
    if reading.graph or reading.sequences or not reading.networks:
        return None
    shapes = Shapes(reading, data, OUTSIDE)
    moving = moving_names(reading, data)
    book = value_book(reading, shapes.book)
    aims = aimed_roots(reading, book, moving)
    tree = emptied(tree)
    names: list[str] = []
    roots: set[str] = set()
    needed: set[str] = set()
    for model, value in passed_values(tree, book):
        used = used_names(value, book)
        aimed = used & aims.get(model, set())
        if not aimed or used & {*book.models} or (
            isinstance(value, ast.Name) and value.id in aimed
        ):
            continue

        # データに混ぜた雑音を当てるモデルは, 雑音から作るためのもの
        if used & {*data} - {*reading.defined} and any(
            is_drawn(name, book, moving) for name in aimed
        ):
            continue
        rows = sorted(name for name in used - aimed if trees_of(name, book)
                      and reached(name, book) & aimed)
        names += measured_row(rows, value, aimed, book, moving)
        roots |= aimed
        needed |= used & moving
    names = list(dict.fromkeys(names))
    left = left_names(reading, tree, names, book, moving)
    if not names or roots & {*left}:
        return None

    # 件が先頭に並ばない値は渡せない. 1 つの数を測って別の 1 つの数を当てる課題
    # は, 座標を伸び縮みさせただけの課題と見分けられない
    sizes = {name: shapes.tree(ast.Name(id=name)) for name in names}
    if any(size is not None and not (size and (
        size[0] is None or is_rows(size[0])
        or size[0] in row_counts(name, shapes, book, moving)
    )) for name, size in sizes.items()) or all(
        size is not None and all(part == 1 for part in size[1:])
        for size in sizes.values()
    ):
        return None

    return Taken([*names, *left], sorted(roots), sorted(needed - {*left}))


def left_names(
    reading: Reading, tree: ast.expr, names: list[str], book: Book,
    moving: set[str]
) -> list[str]:
    """
    測った値を渡しても, 計算にまだ要る値の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        学習の後に使う値の構文木
    names: list[str]
        渡す名前
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    left: list[str]
        座標とデータの名前と, 渡す値を作るときにも使った乱数の途中の量 (隠した所
        の印など. 引き直すと, 渡した値と合わなくなる)
    """
    used = used_names(tree, cut_book(book, names))
    before = set().union(*(reached(name, book) for name in names))
    left = [
        *(name for name in (*reading.places, *sorted(moving))
          if name in used and name not in names),
        *(name for name in reading.values
          if name in used & before and name not in names
          and is_drawn(name, book, moving))
    ]

    return list(dict.fromkeys(left))


def use_line(
    name: str, formula: str, names: Iterable[str], beside: Iterable[str],
    rate: Optional[int] = None, path: bool = False
) -> str:
    """
    学習の後に使う値の行を作る関数

    Parameters
    ----------
    name: str
        使う値の名前
    formula: str
        式
    names: Iterable[str]
        測った値を渡す名前
    beside: Iterable[str]
        並べて見せる値
    rate: Optional[int] = None
        音として聞くときのサンプリング周波数
    path: bool = False
        道の形の図でも残すなら True

    Returns
    ----------
    line: str
        そのまま写せる行
    """
    notes = [f"{', '.join(items)} {word}" for items, word in (
        (names, "を渡す"), (beside, "と並べる")
    ) if items] + ([f"音 {rate} Hz"] if rate else ["道"] if path else [])
    note = f" ({'、'.join(notes)})" if notes else ""
    line = f"{name}{note}: {formula}"

    return line


def taken_title(name: str, item: Mapping, names: Iterable[str]) -> str:
    """
    書いた行の, 測った値を渡す名前を替える関数

    Parameters
    ----------
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 並べて見せる値と, 音か道の決まり
    names: Iterable[str]
        渡す名前

    Returns
    ----------
    line: str
        そのまま写せる行
    """
    line = use_line(name, item["formula"], names, item.get("beside", []),
                    item.get("sound"), item.get("path", False))

    return line


def taken_message(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: Mapping
) -> tuple[str, str]:
    """
    測った値を渡す行の, 直す所を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    example: str
        直した行の例 (無ければ空)
    """
    names = [*item["takes"]]
    if reading.graph or reading.sequences or not reading.networks:
        return (
            "この課題では、学習の後に測った値を渡して計算できません。「を渡す」を消"
            "してください。渡せるのは、文とグラフのほかのデータか座標から計算し、"
            "学習するモデルに渡す値だけです。"
        ), ""
    shapes = Shapes(reading, data, OUTSIDE)
    book, moving = shapes.book, moving_names(reading, data)
    usable = [*reading.places, *sorted(moving - {*reading.places}),
              *reading.values, *reading.states]
    wrong = [key for key in names if key not in usable]
    if wrong:
        return (
            f"「{'、'.join(wrong)}」には、測った値を渡せません。渡せるのは、範囲から"
            f"取る座標、データ、「=」で計算した値です: {'、'.join(usable)}。"
        ), ""
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    used = used_names(tree, cut_book(book, names))
    unused = [key for key in names if key not in used]
    kept = [key for key in names if key in used]
    if unused:
        return (
            f"「{'、'.join(unused)}」は、この式の計算に使わないので、渡しても答えが"
            "変わりません。渡す名前から外してください。"
        ), taken_title(name, item, kept) if kept else ""
    left = [key for key in (*reading.places, *sorted(moving))
            if key in used and key not in names]
    if left:
        # 隠した所の印のように, 形だけを使って引いた乱数は, 引いた値を渡す
        plain = value_book(reading, book)
        kept = used_names(emptied(tree), cut_book(plain, names))
        needed = [key for key in left if key in kept] + [
            row for row in reading.values
            if row in used and row not in names
            and is_drawn(row, plain, moving) and reached(row, book) & {*left}
        ]
        message = "" if needed else noise_message(reading, data, name, item)
        if message and message[0]:
            return message
        left = list(dict.fromkeys(needed or left))
        return (
            f"{'、'.join(names)} を渡しても、計算には {'、'.join(left)} も要りま"
            f"す。{'、'.join(left)} も測った値として一緒に渡すか、使わない式にしてく"
            "ださい。"
        ), taken_title(name, item, [*names, *left])
    tied = [state for key in names if key in book.owners
            for state in book.owners[key].starts
            if state in used and state not in names]
    if tied:
        return (
            f"{'、'.join(tied)} は、{'、'.join(names)} と同じ繰り返しで計算する値"
            "です。片方だけを渡すと、もう片方を計算し直せないので、一緒に渡してくだ"
            "さい。"
        ), taken_title(name, item, [*names, *dict.fromkeys(tied)])
    for key in names:
        size = shapes.tree(ast.Name(id=key))
        counts = row_counts(key, shapes, value_book(reading, book), moving)
        turned = [] if size is None else [
            axis for axis, part in enumerate(size)
            if is_rows(part) or part in counts
        ]
        if size is not None and turned[:1] != [0] and None not in size:
            axes = "abcdefgh"[:len(size)]
            axis = turned[0] if turned else 0
            fix = f"「{key}2 = einsum('{axes}->{axes[axis]}" + (
                f"{axes.replace(axes[axis], '')}', {key})」のように、件を先頭に"
                "並べ直した値に名前を付けて、それを渡してください。"
            ) if turned else "1 件ごとに変わる値を渡してください。"
            return f"{key} は、先頭に件が並ぶ値ではありません。{fix}", ""

    return "", ""


def noise_message(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: Mapping
) -> tuple[str, str]:
    """
    渡した後の計算に, 渡す値を作るときの乱数が残っていることを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    message: str
        確認を求める文 (残っていなければ空)
    example: str
        直した行の例 (無ければ空)
    """
    names = [*item["takes"]]
    book = value_book(reading, Shapes(reading, data, OUTSIDE).book)
    moving, cut = moving_names(reading, data), cut_book(book, names)
    tree = emptied(parse_formula(item["formula"], reading.models, mixed=True))
    used = used_names(tree, cut)
    rows = [row for row in used if trees_of(row, cut)
            and reached(row, cut) & {*names}]
    again = measured_row(rows, ast.Constant(0), {*names}, cut,
                         {*moving, *names})
    if again:
        return (
            f"渡した {'、'.join(names)} に、{again[0]} の式がもう一度雑音を足しま"
            f"す。本当に測った値には始めから雑音が入っているので、雑音を足した後の "
            f"{again[0]} を渡してください。"
        ), taken_title(name, item, again)
    shared = [row for row in left_names(reading, tree, names, book, moving)
              if row not in moving]
    if shared:
        return (
            f"{'、'.join(shared)} は、{'、'.join(names)} を作るときにも使った乱数で"
            "す。学習の後に引き直すと、渡した値と合わなくなります。測るときに決まっ"
            "ている値なら、一緒に渡してください。"
        ), taken_title(name, item, [*names, *shared])

    return "", ""


def advice_message(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: Mapping
) -> tuple[str, str]:
    """
    式で作った値から元の量を当てる課題で, 測った値を渡す書き方を伝える文を返す関
    数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    name: str
        使う値の名前
    item: Mapping
        使う値の式 (渡す名前を書いていないもの)

    Returns
    ----------
    message: str
        確認を求める文 (元の量を当てる課題でなければ空)
    example: str
        写せる行 (無ければ空)
    """
    taken = taken_for(reading, data, parse_formula(
        item["formula"], reading.models, mixed=True
    ))
    if taken is None:
        return "", ""
    names, roots = "、".join(taken.names), "、".join(taken.roots)
    way = f"{'、'.join(taken.needed)} を渡すことになり、" if taken.needed else (
        f"{roots} を乱数で作るので、"
    )
    message = (
        f"このままでは、学習の後に使うときも {way}{names} は式で計算した値になり"
        f"ます。{roots} が分からず、本当に測った {names} か"
        "ら答えを知りたいなら、渡す名前を書いてください。測る値が違うなら、その名"
        "前に替えてください。"
    )

    return message, taken_title(name, item, taken.names)


def check_takes(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> None:
    """
    学習の後に使う値の全ての行で, 測った値を渡す書き方の確認を求める所を足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの. 確認を求める所を notes に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    None
    """
    for name, item in reading.uses.items():
        tell = noise_message if item.get("takes") else advice_message
        message, example = tell(reading, data, name, item)
        if message:
            number, shown = reading.lines[("uses", name)]
            reading.notes.append(
                Fault("uses", number, shown, message, example)
            )
