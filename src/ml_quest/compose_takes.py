# 役割「式で組み立てる」の, 学習の後に使う値で, 途中の名前に測った値を渡す書き方
# (推定した向き (波 を渡す): A(波)). 式で作った値から元の量を当てる課題では, この
# 書き方が無いと, 学習の後の画面が, 答えを知りたい元の量のほうを聞く. 書いた行を確
# かめ, 書いていない課題では写せる 1 行を作る. 計算はしないので PyTorch を読まない
import ast
import copy
from itertools import chain
from typing import Iterable, Mapping, NamedTuple, Optional

from ml_quest.compose_check import called_names, used_names
from ml_quest.compose_complex import complex_names, is_complex
from ml_quest.compose_lines import (
    AUDIO, IMAGE, Fault, Reading, form_words
)
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, Shapes, is_rows
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import DRAWS, formula_names, parse_formula

# 渡した値の形だけを使う, 乱数を引く関数 (値には依らない)
SHAPED = ("noise", "uniform_noise")

# モデルの答えを近づける関数と, 値を並べるか形を変えるだけの関数
NEARED = ("mse", "mae", "huber")
PLAIN = ("cat", "stack", "reshape")

# ファイルで渡せる値の種類の言い方と, 1 件の軸の数
FILES = {IMAGE: "画像", AUDIO: "音"}
AXES = {IMAGE: 3, AUDIO: 2}

# 名前を使っている行を, 1 つの文に並べる数の上限
MOST_ROWS = 3

# 足す, 引く, 掛ける, 割る
LINEAR = (ast.Add, ast.Sub, ast.Mult, ast.Div)

# 渡した値に乱数を混ぜる 2 つの混ぜ方の言い方と, 混ぜた大きさが 0 のまわりに散る乱
# 数を引く関数 (元 + 元 * noise(元) は, 雑音を足す式とみなす)
ADDED, SCALED = "雑音を足し", "乱数を掛け"
RIPPLES = ("noise", "normal")


class Taken(NamedTuple):
    # 測った値を渡す名前, 当てたい元の量の名前 (データを崩した値を渡すだけなら空),
    # 渡す名前を書かないときに計算に要る座標とデータの名前 (元の量が乱数だけなら
    # 空). データを崩した値では, 崩さないデータをそのまま使う式 (書けなければ空)
    # と, 崩し方か元のデータを当てる課題か
    names: list[str]
    roots: list[str]
    needed: list[str]
    plain: str = ""
    restores: bool = True


class Unsized(ast.NodeTransformer):
    # 0 * image のように, 値を使わずに大きさだけを借りる所を外す部分
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """
        0 との掛け算を, 0 に替える関数

        Parameters
        ----------
        node: ast.BinOp
            計算

        Returns
        ----------
        turned: ast.AST
            替えた値 (ほかの計算なら, 中を調べたもの)
        """
        if isinstance(node.op, ast.Mult) and any(
            isinstance(side, ast.Constant) and side.value == 0
            for side in (node.left, node.right)
        ):
            return ast.Constant(0)

        return self.generic_visit(node)


class Emptied(Unsized):
    # noise(x) の x のように, 形だけを使う引数も外す部分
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
    noise(x) や 0 * x のように, 形だけを使う値を外した式を返す関数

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
        形だけを使う値を外し, ずっと同じ値を使う「:」の行を除いた表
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
    drawn = name in book and is_random(ast.Name(id=name), book, moving)

    return drawn


def is_random(tree: ast.expr, book: Book, moving: set[str]) -> bool:
    """
    乱数だけから計算する式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        値の依り方だけを残した表
    moving: set[str]
        座標とデータの名前

    Returns
    ----------
    drawn: bool
        乱数を引き, 座標とデータの値と, 学習するモデルを使わなければ True
    """
    used = used_names(tree, book)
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
        # 渡す値を ( ) に書いたモデルには, 定義の行に書いた値を渡さない
        called = {node.func for node in ast.walk(part)
                  if isinstance(node, ast.Call)}
        for node in ast.walk(part):
            if isinstance(node, ast.Call) and node.func.id in book.models:
                passed += [(node.func.id, item) for item in node.args]
            elif isinstance(node, ast.Name) and node.id in book.models and (
                node not in called
            ):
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
                passed = passed_values(side, book) if roots else []

                # 次の行の値を当てる課題の「次 - 今」の今は, 当てる量ではない
                given = {part for _, value in passed
                         for part in used_names(value, book)}
                if roots & {*reading.rows} - given:
                    continue
                for name, _ in passed:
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
    if not is_takeable(reading):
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
    if not names or roots & used_names(tree, cut_book(book, names)):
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


def remade_for(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> Optional[Taken]:
    """
    データを乱数で崩した値だけから計算する式で, 崩した値の名前を選ぶ関数

    ゆがませた写真から強さを当て, 式で元に戻す課題のように, モデルがデータそのも
    のを当てなくても, 使うときに渡したいのは崩れたデータのほうのことがある. 乱数を
    使わない前処理は, 渡したデータに同じ計算をすればよいので選ばない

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
        渡す名前 (崩した値のほかにも要るものがあれば None. 雑音から作る課題の,
        混ぜた割合など)
    """
    if not is_takeable(reading):
        return None
    shapes = Shapes(reading, data, OUTSIDE)
    moving = moving_names(reading, data)
    book, written, tree = value_book(reading, shapes.book), tree, emptied(tree)
    used, held = used_names(tree, book), moving - {*reading.places}

    # カメラの向きから決めた光線の上の点は, 乱数で選んでも測れる値ではない
    rows = [name for name in sorted(used & {*book.rows})
            if (parts := reached(name, book)) & held and not (
                parts & {*book.models, *reading.unknowns, *reading.places,
                         "rays"}
            )]
    names = measured_row(rows, ast.Constant(0), set(), book, moving)
    if not names or left_names(reading, tree, names, book, moving):
        return None

    # 件が先頭に並ばない値は渡せない
    size = shapes.tree(ast.Name(id=names[0]))
    if size is not None and not (
        size and (size[0] is None or is_rows(size[0]))
    ):
        return None
    before = reached(names[0], book)
    needed = sorted(before & held)

    # 水増しのように, 崩しても答えが変わらない課題では, 使うときは崩さない. モデル
    # に渡すほかの使い方のあるデータか, 崩し方の乱数を式で使えば, 戻す課題とみなす
    told = cut_book(book, rows)
    told.models = dict.fromkeys(book.models, ())
    told.rows = {name: Unfed(book.models).visit(copy.deepcopy(part))
                 for name, part in told.rows.items()}
    aims = set().union(*(used_names(Unfed(book.models).visit(emptied(
        parse_formula(item["formula"], reading.models, mixed=True)
    )), told) for item in reading.terms.values()))
    restores = bool(aims & before & {*moving, *reading.values} - {*rows})
    plain = "" if len(needed) != 1 or size is None or (
        shapes.tree(ast.Name(id=needed[0])) != size
    ) else plain_text(shapes.book, written, names[0], needed[0], restores)

    return Taken(names, [], needed, plain, restores)


class Unfed(ast.NodeTransformer):
    # モデルの呼び出しから, 渡す値を外す部分
    def __init__(self, models: Iterable[str]):
        # モデルの名前
        self.models = {*models}

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        モデルの呼び出しから, 引数を外す関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        turned: ast.AST
            引数を外した呼び出し (関数なら, 中を調べたもの)
        """
        if isinstance(node.func, ast.Name) and node.func.id in self.models:
            return ast.Call(func=node.func, args=[], keywords=[])

        return self.generic_visit(node)


class Plain(ast.NodeTransformer):
    # 崩した値を, 元のデータに替える部分. 途中の量は, 書いた式を中に開く
    def __init__(self, book: Book, name: str, base: str):
        # 途中の量の式と, 替える名前と, 元のデータの名前. opened は途中の量を開いた
        # か, failed は替えられない所 (繰り返しなど) があったか
        self.book, self.name, self.base = book, name, base
        self.opened = self.failed = False

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """
        名前を替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        turned: ast.AST
            替えた式 (崩した値に依らない名前なら受け取ったもの)
        """
        name, book = node.id, self.book
        if name == self.name:
            return ast.Name(id=self.base)
        if name not in book or self.name not in reached(name, book):
            return node
        if name in book.rows:
            self.opened = True
            return self.visit(copy.deepcopy(book.rows[name]))
        self.failed = self.failed or name not in book.models
        given = [self.visit(ast.Name(id=item))
                 for item in book.models.get(name, ())]
        turned = ast.Call(func=node, args=given, keywords=[])

        return turned

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        呼び出しの, 渡す値だけを替える関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        turned: ast.AST
            替えた呼び出し
        """
        turned = ast.Call(
            func=node.func, args=[self.visit(item) for item in node.args],
            keywords=[ast.keyword(arg=item.arg, value=self.visit(item.value))
                      for item in node.keywords]
        )

        return turned


def plain_text(
    book: Book, tree: ast.expr, name: str, base: str, short: bool
) -> str:
    """
    崩した値の代わりに, 元のデータをそのまま使う式を作る関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返しの式
    tree: ast.expr
        学習の後に使う値の構文木
    name: str
        崩した値の名前
    base: str
        元のデータの名前
    short: bool
        途中の量を開かずに書ける式だけにするか

    Returns
    ----------
    text: str
        式 (書けなければ空)
    """
    turning = Plain(book, name, base)
    text = ast.unparse(turning.visit(copy.deepcopy(tree))).replace("**", "^")
    refused = turning.failed or short and turning.opened

    return "" if refused else text


def handed_for(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> Optional[Taken]:
    """
    学習の後に使う値の式で, 手元の値を渡す名前を選ぶ関数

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
        渡す名前 (データか座標をそのまま渡せばよい課題と, 雑音から作る課題では
        None)
    """
    taken = (taken_for(reading, data, tree)
             or remade_for(reading, data, tree))

    return taken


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
    cut, fixed = cut_book(book, names), {*moving, *names}
    used = used_names(tree, cut)
    before = set().union(*(reached(name, book) for name in names))
    left = [
        *(name for name in (*reading.places, *sorted(moving))
          if name in used and name not in names),
        *parted_draws(tree, [
            name for name in reading.values
            if name in used & before and is_drawn(name, cut, fixed)
        ], cut, fixed)
    ]

    return list(dict.fromkeys(left))


def parted_draws(
    tree: ast.expr, draws: list[str], book: Book, fixed: set[str]
) -> list[str]:
    """
    引き直すと渡した値と合わなくなる乱数から, 渡せば足りるものだけを選ぶ関数

    混ぜる割合を時刻から計算する課題では, 時刻を渡せば割合も決まる. 印を作るため
    だけに引いた乱数は測れないので, 印のほうを選ぶ

    Parameters
    ----------
    tree: ast.expr
        学習の後に使う値の構文木
    draws: list[str]
        乱数だけから作る途中の量の名前
    book: Book
        値の依り方だけを残し, 渡す名前の先をたどらない表
    fixed: set[str]
        座標とデータの名前と, 渡す名前

    Returns
    ----------
    parted: list[str]
        ほかの乱数を作る式だけで使うものと, 残したものから計算できるものを除いた名
        前
    """
    users = [tree, *(part for name in used_names(tree, book) - {*draws}
                     for part in trees_of(name, book))]
    shown = {name for part in users for name in formula_names(part)}
    shown |= {item for name in shown & {*book.models}
              for item in book.models[name]}
    direct = [name for name in draws if name in shown]
    parted = [name for name in direct if is_drawn(
        name, cut_book(book, {*direct} - {name}), fixed
    )]

    return parted


def use_line(
    name: str, formula: str, names: Iterable[str], beside: Iterable[str],
    rate: Optional[int] = None, path: bool = False, lent: Optional[str] = None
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
    lent: Optional[str] = None
        ファイルで渡すときの, 種類か, 読み方を借りるデータの名前

    Returns
    ----------
    line: str
        そのまま写せる行
    """
    way = "を渡す" if lent is None else (
        f"を{FILES[lent]}のファイルで渡す" if lent in FILES else
        f"を {lent} と同じ読み方で渡す"
    )
    notes = [f"{', '.join(items)} {word}" for items, word in (
        (names, way), (beside, "と並べる")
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
        使う値の式と, 並べて見せる値と, 音か道か形の決まりと, ファイルで渡すか
    names: Iterable[str]
        渡す名前 (2 つ以上なら, 配列か表で渡す行にする)

    Returns
    ----------
    line: str
        そのまま写せる行
    """
    names, form = [*names], form_words(item)
    name = f"{name} ({form})" if form else name
    line = use_line(name, item["formula"], names, item.get("beside", []),
                    item.get("sound"), item.get("path", False),
                    item.get("lent") if len(names) == 1 else None)

    return line


def size_lender(
    shapes: Shapes, tree: ast.expr, names: list[str],
    rows: Mapping[str, Mapping[str, list[ast.expr]]]
) -> str:
    """
    ほかに要る値が, どれも大きさをそろえるためだけのもので, 渡す値で代わりになる
    ときに, 代わりになる渡す名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        学習の後に使う値の構文木
    names: list[str]
        渡す名前
    rows: Mapping[str, Mapping[str, list[ast.expr]]]
        ほかに要る名前から, 使っている行の名前と式

    Returns
    ----------
    lender: str
        渡す名前 (ほかに要る名前に, 1 つでも値を使うものか, どの渡す値とも大きさの
        違うものがあれば空)
    """
    turned = [Unsized().visit(copy.deepcopy(part)) for part in (
        tree, *(part for found in rows.values() for trees in found.values()
                for part in trees)
    )]
    used = {name for part in turned for name in formula_names(part)}
    if used & {*rows} or not all(rows.values()):
        return ""
    sizes = [shapes.tree(ast.Name(id=key)) for key in rows]

    # 渡す値を求めるのにも使う行は, 渡す値に替えると計算が回ってしまうため除く
    lender = next((
        name for name in names
        if None not in (shapes.tree(ast.Name(id=name)) or [None])
        and all(size == shapes.tree(ast.Name(id=name)) for size in sizes)
        and not reached(name, shapes.book) & {*chain(*rows.values())}
    ), "")

    return lender


def written_rows(
    reading: Reading, book: Book, tree: ast.expr, key: str
) -> dict[str, list[ast.expr]]:
    """
    学習の後に使う値の計算で, 名前を直に使っている行を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        渡す名前の先をたどらない, 途中の量と繰り返しの式
    tree: ast.expr
        学習の後に使う値の構文木
    key: str
        探す名前

    Returns
    ----------
    rows: dict[str, list[ast.expr]]
        行の名前から, 書いた式 (上の行から順に並ぶ)
    """
    # 渡す値を括弧に書いて呼んだモデルは, 行に書いた値を使わないため, たどらない
    rows, seen, waiting = {}, set(), [tree]
    while waiting:
        names = [book.outputs.get(name, name)
                 for name in formula_names(waiting.pop())]
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            loop = book.owners.get(name)
            trees = [part[name] for part in (loop.starts, loop.nexts)] if (
                loop is not None
            ) else [ast.Name(id=item) for item in book.models[name]] if (
                name in book.models
            ) else trees_of(name, book)
            waiting += trees
            if name not in reading.spread and any(
                key in formula_names(part) for part in trees
            ):
                rows[name] = trees
    found = {name: rows[name] for name in sorted(
        rows, key=lambda name: (reading.lines[("names", name)][0], name)
    )}

    return found


def place_text(reading: Reading, key: str, rows: Iterable[str]) -> str:
    """
    名前をどの行で使っているかを伝える文を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    key: str
        名前
    rows: Iterable[str]
        使っている行の名前

    Returns
    ----------
    text: str
        画面の文. 例: image は、「式で使うもの」の 8 行目 (元の縦) で使っています。
        (使う値の式に直に書いただけなら空)
    """
    shown = [f"{reading.lines[('names', name)][0]} 行目 ({name})"
             for name in rows]
    text = (
        f"{key} は、「式で使うもの」の {' と '.join(shown[:MOST_ROWS])} "
        f"{'などで' if len(shown) > MOST_ROWS else 'で'}使っています。"
    ) if shown else ""

    return text


def is_takeable(reading: Reading) -> bool:
    """
    学習の後に測った値を渡して計算できる課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    takeable: bool
        文もグラフも使わず, 学習するモデルがあれば True
    """
    takeable = bool(reading.networks) and not (
        reading.graph or reading.sequences
    )

    return takeable


def taken_message(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    item: Mapping, spread: Iterable[str] = ()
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
    spread: Iterable[str] = ()
        範囲全体に並べるので, 渡さなくてよい座標

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    example: str
        直した行の例 (無ければ空)
    """
    names = [*item["takes"]]
    if not is_takeable(reading):
        return (
            "この課題では、学習の後に測った値を渡して計算できません。「を渡す」を消"
            "してください。渡せるのは、文とグラフのほかのデータか座標から計算し、"
            "学習するモデルに渡す値だけです。"
        ), ""
    shapes = Shapes(reading, data, OUTSIDE)
    book, moving = shapes.book, moving_names(reading, data)
    usable = [*reading.places, *sorted(moving - {*reading.places}),
              *(row for row in reading.values if row not in reading.spread),
              *reading.states]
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
            if key in used and key not in (*names, *spread)]
    if left:
        # 隠した所の印のように, 形だけを使って引いた乱数は, 引いた値を渡す
        cut, fixed = cut_book(value_book(reading, book), names), {
            *moving, *names
        }
        kept = used_names(emptied(tree), cut)
        needed = [key for key in left if key in kept] + parted_draws(
            emptied(tree), [
                row for row in reading.values
                if row in used and is_drawn(row, cut, fixed)
                and reached(row, book) & {*left}
            ], cut, fixed
        )
        message = "" if needed else noise_message(reading, data, name, item)
        if message and message[0]:
            return message
        left = list(dict.fromkeys(needed or left))
        rows = {key: written_rows(reading, cut_book(book, names), tree, key)
                for key in left}
        places = "".join(place_text(reading, key, found)
                         for key, found in rows.items())
        given, others = "、".join(names), "、".join(left)
        lender = size_lender(shapes, tree, names, rows)
        if lender:
            return (
                f"{given} を渡しても、計算には {others} も要ります。{places}"
                f"{others} は大きさをそろえるためだけに使っているので、その行の "
                f"{others} を {lender} に替えると、{given} だけで計算できます。"
            ), ""
        return (
            f"{given} を渡しても、計算には {others} も要ります。{places}{others} も"
            "測った値として一緒に渡すか、使わない式にしてください。"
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


def file_kinds(traits: Mapping[str, Mapping]) -> dict[str, str]:
    """
    写真か音のファイルから読んだデータの, 名前と種類を集める関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    kinds: dict[str, str]
        式で使う名前から, IMAGE か AUDIO
    """
    kinds = {name: trait.get("kind") or name for name, trait in traits.items()}
    kinds = {name: kind for name, kind in kinds.items() if kind in FILES}

    return kinds


def is_wave(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], key: str
) -> bool:
    """
    途中の値が複素数かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録 (complex を読む)
    key: str
        途中の値の名前

    Returns
    ----------
    found: bool
        複素数なら True
    """
    waves = {name for name, trait in traits.items() if trait.get("complex")}
    names = complex_names(Shapes(reading, data, OUTSIDE), waves)
    found = is_complex(reading, ast.Name(id=key), names)

    return found


def lending(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], key: str
) -> list[str]:
    """
    途中の値を, 同じ読み方のファイルで渡せるデータの名前を集める関数

    チャンネルの数は, データと同じか 1 つなら合わせられ, 画像は縦と横も合わせられ
    る. 長さの違う音は, 前だけを切ったのか間引いたのかが分からない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    key: str
        渡す名前

    Returns
    ----------
    names: list[str]
        データの名前 (値を作るのに使ったものが先. 大きさか種類が合わなければ空)
    """
    shapes = Shapes(reading, data, OUTSIDE)
    size = (shapes.tree(ast.Name(id=key)) or [])[1:]
    if None in size or is_wave(reading, data, traits, key):
        return []
    used = reached(key, shapes.book)
    names = [name for name, kind in file_kinds(traits).items()
             if (whole := data.get(name)) and len(whole) == len(size)
             == AXES[kind] and size[0] in (1, whole[0])
             and (kind == IMAGE or size[1] == whole[1])]
    names.sort(key=lambda name: name not in used)

    return names


def lend_files(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], name: str, item: dict
) -> tuple[str, str]:
    """
    ファイルで渡す値の, 読み方を借りるデータを決める関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    name: str
        使う値の名前
    item: dict
        使う値 (lent があれば取り出し, takes に読み方を借りるデータの名前を入れる)

    Returns
    ----------
    message: str
        直す所の文 (ファイルで渡さないか, 決められれば空)
    example: str
        配列か表で渡す行
    """
    lent, names = item.pop("lent", None), [*item.get("takes", {})]
    if lent is None:
        return "", ""
    example, kinds = taken_title(name, item, names), file_kinds(traits)
    asked = [key for key, kind in kinds.items() if lent in (key, kind)]
    if not asked:
        usable = f"写真か音のデータの名前: {'、'.join(kinds)}。" if kinds else ""
        what = f"{FILES[lent]}のデータが無い" if lent in FILES else (
            f"「{lent}」は写真や音のデータの名前ではない"
        )
        return (
            f"{what}ので、ファイルをどの大きさや周波数で読めばよいかを決められませ"
            f"ん。{usable}配列か表で渡すなら、"
        ), example
    if len(names) > 1:
        return (
            f"ファイルで渡せる値は 1 つだけです。{'、'.join(names)} の全てを渡すな"
            "ら、配列にして、"
        ), example
    key, = names
    fits = [data_name for data_name in lending(reading, data, traits, key)
            if data_name in asked]
    if not fits and is_wave(reading, data, traits, key):
        return (
            f"{key} は複素数なので、{FILES[kinds[asked[0]]]}のファイルでは渡せませ"
            "ん。配列で渡すなら、"
        ), example
    if not fits:
        size = Shapes(reading, data, OUTSIDE).tree(ast.Name(id=key))
        sizes = [f"{part} は {size_text(shape)}" for part, shape in (
            (key, (size or [])[1:]), (asked[0], data.get(asked[0]))
        ) if shape and None not in shape]
        shown = f" (1 件の大きさは、{'、'.join(sizes)})" if sizes else ""
        length = "と長さ" if kinds[asked[0]] == AUDIO else ""
        return (
            f"{key} は、{asked[0]} と同じ読み方のファイルでは渡せません{shown}。渡"
            f"せるのは、チャンネルの数{length}が {asked[0]} と同じ値です (チャンネ"
            "ルは 1 つでも構いません)。配列で渡すなら、"
        ), example
    item["takes"] = {key: fits[0]}

    return "", ""


def handed_file(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], names: list[str]
) -> Optional[str]:
    """
    案内する行で, 測った値をファイルで渡すかを決める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    names: list[str]
        渡す名前

    Returns
    ----------
    kind: Optional[str]
        IMAGE か AUDIO (配列か表で渡すなら None)
    """
    fits = lending(reading, data, traits, names[0]) if len(names) == 1 else []
    kind = file_kinds(traits)[fits[0]] if fits else None

    return kind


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
    moving, tree = moving_names(reading, data), emptied(
        parse_formula(item["formula"], reading.models, mixed=True)
    )
    row, way, inside = Stirred(names, book, moving).last(tree)
    given = "、".join(names)
    if inside:
        return (
            f"渡した {given} に、{row} の式が、モデルに渡す所で{way}ます。本当に測っ"
            f"た値が{way}た後のものなら、{way}た値を計算する式を別の行に書き、その"
            "名前を渡してください。"
        ), ""
    if row:
        return (
            f"渡した {given} に、{row} の式がもう一度{way}ます。本当に測った値には始"
            f"めから雑音が入っているので、{way}た後の {row} を渡してください。"
            if way == ADDED else
            f"渡した {given} に、{row} の式が{way}ます。本当に測った値が{way}た後の"
            f"ものなら、{way}た後の {row} を渡してください。"
        ), taken_title(name, item, [row])
    shared = [row for row in left_names(reading, tree, names, book, moving)
              if row not in moving]

    return shared_message(name, item, shared) if shared else ("", "")


class Stirred:
    # 渡した値に, もう一度乱数を混ぜる途中の量を選ぶ部分. モデルに渡すだけの乱数,
    # 繰り返しの始めの乱数, 行動のようなモデルの答えに足す乱数は, 測った値に入って
    # いる雑音ではないので選ばない
    def __init__(self, names: Iterable[str], book: Book, moving: set[str]):
        # 渡す名前, 値の依り方だけを残して渡す名前の先をたどらない表, 乱数だけの
        # 式が使わない名前, 調べ終えた途中の量の混ぜ方
        self.names, self.book = {*names}, cut_book(book, names)
        self.fixed = {*moving, *names}
        self.ways: dict[str, str] = {}

    def last(self, tree: ast.expr) -> tuple[str, str, bool]:
        """
        乱数を混ぜる途中の量のうち, 使う値に一番近いものを返す関数

        Parameters
        ----------
        tree: ast.expr
            学習の後に使う値の構文木

        Returns
        ----------
        row: str
            途中の量の名前 (無ければ空)
        way: str
            混ぜ方の言い方 (ADDED か SCALED. 無ければ空)
        inside: bool
            モデルに渡す所の式の中で混ぜているか
        """
        rows = {row: reached(row, self.book)
                for row in used_names(tree, self.book)
                if trees_of(row, self.book)}
        found = ("", "", False)
        for row in sorted(rows, key=lambda row: (len(rows[row]), row)):
            models = rows[row] & {*self.book.models}
            trees = trees_of(row, self.book)
            if models:
                trees = [
                    item for tree in trees for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and node.func.id in models
                    for item in node.args
                    if not used_names(item, self.book) & models
                ]
            way = strongest(self.way(tree) for tree in trees)
            if not models:
                self.ways[row] = way
            if way:
                found = (row, way, bool(models))

        return found

    def way(self, tree: ast.expr) -> str:
        """
        渡した値に乱数を混ぜる式の, 混ぜ方を返す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木

        Returns
        ----------
        way: str
            ADDED か SCALED (混ぜない式なら空)
        """
        ways, held = [], {}

        # 内側の式から順に調べる
        for node in reversed([*ast.walk(tree)]):
            if isinstance(node, ast.Name):
                held[node] = self.ways.get(node.id, "")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, LINEAR):
                held[node] = self.joined(node, held)
                ways.append(held[node])

        return strongest(ways)

    def joined(self, node: ast.BinOp, held: Mapping[ast.AST, str]) -> str:
        """
        1 つの足し算か掛け算で, 渡した値に乱数を混ぜる混ぜ方を返す関数

        Parameters
        ----------
        node: ast.BinOp
            足す, 引く, 掛ける, 割る式の構文木
        held: Mapping[ast.AST, str]
            中の式と名前の, 混ぜ方

        Returns
        ----------
        way: str
            ADDED か SCALED (混ぜない式なら空)
        """
        added = isinstance(node.op, (ast.Add, ast.Sub))
        for value, other in ((node.left, node.right), (node.right, node.left)):
            if not used_names(value, self.book) & self.names:
                continue
            if is_random(other, self.book, self.fixed):
                return ADDED if added else SCALED
            if added and self.is_ripple(other, held) and (
                not self.is_ripple(value, held)
            ):
                return ADDED

        return ""

    def is_ripple(self, tree: ast.expr, held: Mapping[ast.AST, str]) -> bool:
        """
        明るさで大きさの変わる雑音のように, 雑音に渡した値を掛けただけの式かを返
        す関数

        Parameters
        ----------
        tree: ast.expr
            式の構文木
        held: Mapping[ast.AST, str]
            中の式と名前の, 混ぜ方

        Returns
        ----------
        ripple: bool
            雑音に渡した値を掛けただけの式なら True
        """
        ways = {held.get(node, "") for node in ast.walk(tree)}
        ripple = ways - {""} == {SCALED} and bool(
            used_names(tree, self.book) & {*RIPPLES}
        )

        return ripple


def strongest(ways: Iterable[str]) -> str:
    """
    いくつかの混ぜ方から, 伝えるものを選ぶ関数

    Parameters
    ----------
    ways: Iterable[str]
        混ぜ方 (混ぜないものは空)

    Returns
    ----------
    way: str
        足すものがあれば ADDED, 掛けるものだけなら SCALED (無ければ空)
    """
    found = {*ways}
    way = next((way for way in (ADDED, SCALED) if way in found), "")

    return way


def shared_message(
    name: str, item: Mapping, shared: Iterable[str]
) -> tuple[str, str]:
    """
    渡す値を作るときにも使った乱数を, 一緒に渡す書き方を伝える文を返す関数

    Parameters
    ----------
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前
    shared: Iterable[str]
        渡す値を作るときと, 渡した後の計算の両方で使う乱数の名前

    Returns
    ----------
    message: str
        確認を求める文
    example: str
        直した行の例
    """
    names, shared = [*item["takes"]], [*shared]
    message = (
        f"{'、'.join(shared)} は、{'、'.join(names)} を作るときにも使った乱数です。"
        "学習の後に引き直すと、渡した値と合わなくなります。測るときに決まっている値"
        "なら、一緒に渡してください。"
    )

    return message, taken_title(name, item, [*names, *shared])


def advice_message(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], name: str, item: Mapping
) -> tuple[str, str]:
    """
    式で作った値から元の量を当てる課題と, データを崩した値から計算する課題で, 測っ
    た値を渡す書き方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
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
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    taken = handed_for(reading, data, tree)
    if taken is None:
        return "", ""
    names, roots = "、".join(taken.names), "、".join(taken.roots)
    lent = handed_file(reading, data, traits, taken.names)
    given = taken_title(name, {**item, "lent": lent}, taken.names)
    plain = taken.plain and taken_title(
        name, {**item, "formula": taken.plain}, []
    )
    way = f"{'、'.join(taken.needed)} を渡すことになり、" if taken.needed else (
        f"{roots} を乱数で作るので、"
    )
    drawn = (f"このままでは、学習の後に使うときも {way}{names} は乱数を引き直し"
             "て計算した値になります。")
    if plain and not taken.restores:
        return (
            f"{drawn}手元にある {names} を渡して答えを知りたいなら「{given}」と書"
            f"きます。乱数を使わず、{taken.needed[0]} をそのまま渡して答えを知りた"
            "いなら、"
        ), plain
    message = drawn + (
        f"乱数を使わず、{taken.needed[0]} をそのまま渡して計算するなら「{plain}」"
        "と書きます。" if plain else ""
    ) + (
        f"手元にある {names} を渡して答えを知りたいなら、渡す名前を書いてくださ"
        "い。"
    ) if not roots else (
        f"このままでは、学習の後に使うときも {way}{names} は式で計算した値になり"
        f"ます。{roots} が分からず、本当に測った {names} か"
        "ら答えを知りたいなら、渡す名前を書いてください。測る値が違うなら、その名"
        "前に替えてください。"
    )
    if lent:
        message += f"配列で渡すなら「{names} を渡す」とだけ書きます。"

    return message, given


def check_takes(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> None:
    """
    学習の後に使う値の全ての行で, 測った値を渡す書き方の確認を求める所を足し, フ
    ァイルで渡す値の読み方を決める関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの. 直す所を faults に, 確認を求める所を notes に
        足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    None
    """
    for name, item in reading.uses.items():
        number, shown = reading.lines[("uses", name)]
        for found, (message, example) in (
            (reading.notes, noise_message(reading, data, name, item) if (
                item.get("takes")
            ) else advice_message(reading, data, traits, name, item)),
            (reading.faults, lend_files(reading, data, traits, name, item))
        ):
            if message:
                found.append(Fault("uses", number, shown, message, example))
