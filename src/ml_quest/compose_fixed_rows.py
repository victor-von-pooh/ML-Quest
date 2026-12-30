# 役割「式で組み立てる」の, 学習の後に使う値で, 行の数が決まっている求める値 (品ご
# との特徴の表など) を, 件や点ごとの値とそのままつなぐ式. 件や点の数は使うときに変
# わるので, 学習の始めに試す所で止まる. ここでは書いた行だけで見つけ, 1 行を選ぶ書き
# 方を伝える
import ast
import copy
from typing import TYPE_CHECKING, Iterator, Mapping, NamedTuple, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_intent import written
from ml_quest.compose_kinds import plain_text
from ml_quest.compose_lines import Reading
from ml_quest.compose_shapes import OUTSIDE, Shapes, is_rows
from ml_quest.formula_syntax import DRAWS, FUNCTIONS, parse_formula

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker


class Table(NamedTuple):
    """
    行の数が決まっている値

    Attributes
    ----------
    part: ast.expr
        式の部分. 例: z, z[2:3]
    count: int
        行の数
    """

    part: ast.expr
    count: int


class Clash(NamedTuple):
    """
    行の数が合わない所

    Attributes
    ----------
    tables: list[Table]
        行の数が決まっている値
    others: list[ast.expr]
        件や点ごとの値の式
    joins: bool
        値をつなぐか, モデルに一緒に渡す所なら True (足し算や比べる所なら False)
    """

    tables: list[Table]
    others: list[ast.expr]
    joins: bool


class Swapped(ast.NodeTransformer):
    # 式の中の選んだ部分だけを, 別の式に替える部分
    def __init__(self, made: Mapping[int, ast.expr]):
        # 親クラスのコンストラクタを呼び出す
        super(Swapped, self).__init__()

        # 替える部分の id から, 替えた後の式を保存
        self.made = made

    def visit(self, node: ast.AST) -> ast.AST:
        """
        替える部分なら, 替えた後の式を返す関数

        Parameters
        ----------
        node: ast.AST
            式の部分

        Returns
        ----------
        turned: ast.AST
            替えた式 (ほかの部分なら, 中を調べたもの)
        """
        turned = self.made[id(node)] if id(node) in self.made else (
            self.generic_visit(node)
        )

        return turned


def swapped(tree: ast.expr, made: Mapping[int, ast.expr]) -> ast.expr:
    """
    式の中の選んだ部分だけを, 別の式に替えた式を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木 (変えない)
    made: Mapping[int, ast.expr]
        替える部分の id から, 替えた後の式

    Returns
    ----------
    turned: ast.expr
        替えた構文木
    """
    # 替える部分だけは, 写さずに元の部分のまま残して見分ける
    kept = {id(node): node for node in ast.walk(tree) if id(node) in made}
    turned = Swapped(made).visit(copy.deepcopy(tree, kept))

    return turned


def fixed_rows(
    checker: "Checker", tree: ast.expr, joined: bool = False
) -> tuple[str, list[tuple[str, str]]]:
    """
    行の数が決まっている求める値を, 件や点ごとの値とつなぐ所を伝える関数

    Parameters
    ----------
    checker: Checker
        名前の表と, データの形を持つもの
    tree: ast.expr
        使う値の構文木 (変えない)
    joined: bool = False
        値をつなぐ所とモデルに一緒に渡す所だけを調べるか

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    fixes: list[tuple[str, str]]
        直し方の文と, 直した式. 勧める順に並べる (作れなければ空)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    clash = next((clash for clash in clashes(shapes, tree)
                  if clash.joins or not joined), None)
    if clash is None or reading.graph:
        return "", []
    names = "、".join(shown_text(reading, item) for item in clash.others)
    used = {name for item in clash.others
            for name in used_names(item, shapes.book)}
    each = "範囲の点ごと" if used & {*reading.places} else " 1 件ごと"
    counts = "、".join(f"{shown_text(reading, part)} は {count} 行"
                      for part, count in clash.tables)
    message = (
        f"{counts}と決まっていますが、{names} は{each}の値なので、行の数が合わ"
        f"ず、{'一緒に渡せ' if clash.joins else '計算でき'}ません。"
    )
    lone = {count for _, count in clash.tables} == {1}
    fixes = []
    for made, way in (
        ([chosen_rows(shapes, table) for table in clash.tables],
         "学習の式と同じように {} と書くと、1 件に 1 行を選べます。"),
        ([lined_rows(shapes, clash, table) for table in clash.tables],
         f"{{}} と書くと、{'その 1 行' if lone else '1 行目'}を、合う数だけ並べ"
         "られます。")
    ):
        if None not in made:
            texts = [shown_text(reading, part) for part in made]
            fixes.append((way.format("、".join(texts)), written(swapped(
                tree, {id(table.part): part
                       for table, part in zip(clash.tables, made)}
            ))))

    return message, fixes


def shown_text(reading: Reading, node: ast.expr) -> str:
    """
    式の部分を, 書いた人の書き方の文字にする関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    node: ast.expr
        式の部分

    Returns
    ----------
    text: str
        文字
    """
    text = plain_text(reading, written(node))

    return text


def clashes(shapes: Shapes, tree: ast.expr) -> Iterator[Clash]:
    """
    行の数が決まっている求める値と, 件や点ごとの値を一緒に使う所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Yields
    ----------
    clash: Clash
        行の数が合わない所
    """
    for node in ast.walk(tree):
        joins, parts = False, []
        if isinstance(node, ast.Call):
            joins = joins_columns(shapes, node)
            parts = node.args if joins else []
        elif isinstance(node, ast.Compare):
            parts = [node.left, *node.comparators]
        elif isinstance(node, ast.BinOp) and not (
            isinstance(node.op, ast.MatMult)
        ):
            parts = [node.left, node.right]
        sizes = [shapes.tree(part) for part in parts]

        # 後ろからそろえるので, 軸の数が違う値どうしの行は並ばない
        if len(sizes) < 2 or None in sizes or len({*map(len, sizes)}) > 1 or (
            not sizes[0]
        ):
            continue
        others = [part for part, size in zip(parts, sizes)
                  if is_rows(size[0])]
        tables = [
            Table(part, size[0]) for part, size in zip(parts, sizes)
            if isinstance(size[0], int) and (joins or size[0] > 1)
            and is_fixed(shapes, Table(part, size[0]), others)
        ]
        if others and tables:
            yield Clash(tables, others, joins)


def joins_columns(shapes: Shapes, node: ast.Call) -> bool:
    """
    行をそろえて値をつなぐか, モデルに一緒に渡す呼び出しかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        関数かモデルの呼び出し

    Returns
    ----------
    joins: bool
        cat の dim が行の軸でないか, モデルなら True
    """
    name = node.func.id
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    axis = None if dim is None else shapes.count(dim, signed=True)
    sizes = shapes.tree(node.args[0]) if node.args else None
    joins = name in shapes.reading.models or (
        name == "cat" and bool(axis) and sizes is not None
        and axis != -len(sizes)
    )

    return joins


def is_fixed(
    shapes: Shapes, table: Table, others: list[ast.expr]
) -> bool:
    """
    求める値だけから決まり, 一緒に使う値と行の数が合わない値かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    table: Table
        行の数が決まっている値
    others: list[ast.expr]
        一緒に使う, 件や点ごとの値の式

    Returns
    ----------
    fixed: bool
        求める値を使い, データも座標も乱数も使わなければ True. 相手がデータだけの
        ときは, 学習の式が番号で行を選んでいる表と, 1 行の値に限る. 荷物ごとに積
        むかを求める課題のように, 表の全ての行を 1 度に使うなら, 求める値の行とデ
        ータの行がそろっている
    """
    reading, book = shapes.reading, shapes.book
    used = used_names(table.part, book)
    known = {*reading.defined, *FUNCTIONS} - {*reading.places, *DRAWS}
    tables = [name for name in reading.unknowns if name in used]
    placed = any({*reading.places} & used_names(other, book)
                 for other in others)
    fixed = bool(tables) and used <= known and (
        placed or None not in [chosen_row(shapes, name) for name in tables]
        or table.count == 1 and not joins_lone_row(shapes)
    )

    return fixed


def joins_lone_row(shapes: Shapes) -> bool:
    """
    学習の式が, 求める値の 1 行をデータの行とそのままつないでいるかを返す関数

    1 件しか無いデータで学習する課題では, 1 行の値とデータの行の数がそろう

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    joins: bool
        つないでいれば True
    """
    unknowns, joins = {*shapes.reading.unknowns}, False
    for node in (part for tree in learned_trees(shapes)
                 for part in ast.walk(tree)):
        if not isinstance(node, ast.Call) or not joins_columns(shapes, node):
            continue
        rows = [(shapes.tree(part) or [None])[0] for part in node.args]
        lone = [part for part, count in zip(node.args, rows) if count == 1]
        joins = any(map(is_rows, rows)) and any(
            unknowns & used_names(part, shapes.book) for part in lone
        )
        if joins:
            break

    return joins


def learned_trees(shapes: Shapes) -> list[ast.expr]:
    """
    学習で計算する式の構文木を, 途中の量と繰り返しをたどって集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ

    Returns
    ----------
    trees: list[ast.expr]
        構文木
    """
    reading, book = shapes.reading, shapes.book
    trees = [parse_formula(item["formula"], reading.models, mixed=True)
             for item in reading.terms.values()]
    names = {name for tree in trees for name in used_names(tree, book)}
    trees += [row for name, row in book.rows.items() if name in names]
    for loop in book.loops.values():
        if names & {*loop.starts}:
            trees += [*loop.starts.values(), *loop.nexts.values()]

    return trees


def whole_names(shapes: Shapes, table: Table) -> Optional[list[ast.Name]]:
    """
    行の数が決まっている値の中で, 全ての行をそのまま使う求める値の名前を集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    table: Table
        行の数が決まっている値

    Returns
    ----------
    names: Optional[list[ast.Name]]
        名前の部分. 例: tanh(z[:, :2]) の z (一部の行を選んでいる値や, 途中の量が
        あれば None)
    """
    called = {id(node.func) for node in ast.walk(table.part)
              if isinstance(node, ast.Call)}
    picked = {
        id(node.value) for node in ast.walk(table.part)
        if isinstance(node, ast.Subscript) and not (
            isinstance(node.slice, ast.Tuple)
            and ast.unparse(node.slice.elts[0]) == ":"
        )
    }
    names = []
    for node in ast.walk(table.part):
        if not isinstance(node, ast.Name) or id(node) in called:
            continue
        sizes = shapes.tree(node)
        if sizes is None or node.id in shapes.book.rows or id(node) in picked:
            return None
        if sizes[:1] == [table.count] and node.id in shapes.reading.unknowns:
            names.append(node)

    return names or None


def chosen_rows(shapes: Shapes, table: Table) -> Optional[ast.expr]:
    """
    学習の式と同じ番号で, 1 件に 1 行を選ぶ式を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    table: Table
        行の数が決まっている値

    Returns
    ----------
    chosen: Optional[ast.expr]
        例: z[品] (学習の式が行を選んでいなければ None)
    """
    made = {id(name): chosen_row(shapes, name.id)
            for name in whole_names(shapes, table) or []}
    chosen = swapped(table.part, made) if (
        made and None not in made.values()
    ) else None

    return chosen


def chosen_row(shapes: Shapes, name: str) -> Optional[ast.Subscript]:
    """
    学習の式で, 求める値の行をデータの番号で選んでいる所を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        求める値の名前

    Returns
    ----------
    chosen: Optional[ast.Subscript]
        例: z[品] (無ければ None)
    """
    book = shapes.book
    for node in (part for tree in learned_trees(shapes)
                 for part in ast.walk(tree)):
        if not isinstance(node, ast.Subscript) or (
            ast.unparse(node.value) != name
        ):
            continue
        sizes, used = shapes.tree(node), used_names(node.slice, book)
        if sizes and is_rows(sizes[0]) and used & {*shapes.data}:
            return node

    return None


def lined_rows(
    shapes: Shapes, clash: Clash, table: Table
) -> Optional[ast.expr]:
    """
    求める値の 1 行を, 件や点の数だけ並べる式を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    clash: Clash
        行の数が合わない所
    table: Table
        行の数が決まっている値

    Returns
    ----------
    lined: Optional[ast.expr]
        例: z[0:1] * (x * 0 + 1) (合わせる相手の列が決まらなければ None)
    """
    row = table.part
    if table.count > 1:
        names = whole_names(shapes, table)
        if names is None:
            return None
        row = swapped(row, {
            id(name): ast.parse(f"{name.id}[0:1]", mode="eval").body
            for name in names
        })

    # 足し算や比べる所の 1 行は, そのまま広がる
    if not clash.joins:
        return row
    other = next((item for item in clash.others
                  if isinstance(item, ast.Name)), None)
    sizes = other and shapes.tree(other)
    if not sizes or len(sizes) != 2:
        return None
    column = other.id if sizes[1] == 1 else f"{other.id}[:, :1]"
    lined = ast.BinOp(row, ast.Mult(), ast.parse(
        f"{column} * 0 + 1", mode="eval"
    ).body)

    return lined


def row_trees(shapes: Shapes, tree: ast.expr) -> dict[str, ast.expr]:
    """
    使う値の計算に要り, 学習では使わない途中の量の式を集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        使う値の構文木

    Returns
    ----------
    trees: dict[str, ast.expr]
        途中の量の名前から, その式
    """
    reading, book = shapes.reading, shapes.book
    learned = {
        name for item in reading.terms.values() for name in used_names(
            parse_formula(item["formula"], reading.models, mixed=True), book
        )
    }
    used = used_names(tree, book)
    trees = {name: row for name, row in book.rows.items()
             if name in used and name not in learned}

    return trees
