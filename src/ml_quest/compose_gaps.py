# 役割「式で組み立てる」の, 障害物から離れる式のうち, 動きを 1 行ずつだけで確か
# めているもの. 1 歩で障害物を飛び越えた動きも離れていることになり, 結果の数から
# は気付けないので, 行と行の間も確かめる書き方を伝える
import ast
import copy
from typing import Iterable, NamedTuple, Optional

from ml_quest.compose_intent import shown_row, written
from ml_quest.compose_lines import Fault
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_syntax import formula_names, parse_formula

# 行と行の間を分ける数の例. 確認に使う値は学習を遅くしないので, 解く式より細かく
# 分ける (解く式の点の間で飛び越えた動きにも気付ける)
PIECES = {"terms": 10, "names": 10, "measures": 100}

# 渡した値が大きいほど, 大きくなるか変わらない関数 (値を並べ直すだけの関数も)
RISING = (
    "cat", "clip", "cumsum", "exp", "log", "log1p", "logsumexp", "max", "mean",
    "min", "relu", "reshape", "sigmoid", "softplus", "sort", "sqrt", "stack",
    "sum", "tanh", "transpose"
)

# 負にならない値を返す関数. 2 乗しても, 大きいほど大きい
POSITIVE = ("exp", "norm", "relu", "sigmoid", "softplus", "sqrt")

# 行と行の間を足した点か, 隣との差を返す関数. 中の値は, もう 1 行ずつではない
STEPPED = ("between", "diff", "resample")

NOTE = (
    "この式は、{names} の 1 行ずつだけを確かめます。隣り合う行の間で障害物を飛び"
    "越えていても気付けません。間も確かめるなら、{way}{limit}行の間隔が障害物より"
    "ずっと小さければ、このままで構いません。"
)

# 間を等分した点は見ているが, 1 歩の大きさを決めていない式の文
WIDE_NOTE = (
    "この式は、{names} の行の間を等分した点を確かめます。1 歩がとても大きいと、等分"
    "した点の間で障害物を飛び越えていても気付けません。{limit}"
)
LIMIT_WAY = (
    "「歩幅: {row} <= 0.5」のように、1 歩の大きさの上限も足してください (0.5 は、1 歩"
    "を等分した間隔が障害物より小さくなる値に替えます)。"
)


class Far(NamedTuple):
    # 離れているほど良い値を計算している所. 構文木と, 書いてある「式で使うもの」
    # の行の名前 (小さくする式, 守る条件, 確認に使う値の中なら None)
    node: ast.expr
    row: Optional[str]


def check_gaps(shapes: Shapes) -> None:
    """
    動きの行と行の間を見ていない式を, 確認を求める所に足す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの. 繰り返しの外の式)

    Returns
    ----------
    None
    """
    reading = shapes.reading
    trees = {(place, name): parse_formula(item["formula"], reading.models,
                                          True)
             for place in ("terms", "measures")
             for name, item in getattr(reading, place).items()}
    moving = moving_names(shapes, [*trees.values(),
                                   *shapes.book.rows.values()])
    free = moving - {*shapes.book.owners} - limited_names(shapes, [
        tree for (place, _), tree in trees.items() if place == "terms"
    ])
    told: set = {(note.field, note.line) for note in reading.notes}
    for (place, name), tree in trees.items():
        found: dict[Optional[str], list[ast.expr]] = {}
        better = getattr(reading, place)[name].get("better")
        for far in far_places(shapes, tree, place == "terms", better):
            found.setdefault(far.row, []).append(far.node)
        for row, nodes in found.items():
            spot = (place, name) if row is None else ("names", row)
            number, shown = reading.lines[spot]
            text, once = gap_text(
                shapes, spot, tree if row is None else shapes.book.rows[row],
                nodes, moving, free if place == "terms" else set()
            )

            # 計算し直す行を伝える文は, どの式から見ても同じ
            if not text or (spot[0], number) in told or once in told:
                continue
            told |= {(spot[0], number), once} - {None}
            reading.notes.append(Fault(spot[0], number, shown, text))


def gap_text(
    shapes: Shapes, spot: tuple[str, str], tree: ast.expr,
    nodes: list[ast.expr], moving: set[str], free: set[str]
) -> tuple[str, Optional[str]]:
    """
    行の間を見ていないか, 1 歩の大きさを決めていないことを伝える文を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    spot: tuple[str, str]
        欄の名前と, 行の名前
    tree: ast.expr
        行の式の全体
    nodes: list[ast.expr]
        その中の, 離れているほど良い値を計算している所
    moving: set[str]
        動きの名前
    free: set[str]
        そのうち, 1 歩の大きさの上限が無い名前

    Returns
    ----------
    text: str
        確認を求める文 (伝えることが無ければ空)
    once: Optional[str]
        ほかの式から見ても同じ文になるとき, 重ねて出さないための目印
    """
    bases = [far_base(node) for node in nodes]
    names = passed_names(shapes, bases, moving)
    wide = [] if names else [name for name in passed_names(
        shapes, bases, moving, ("diff", "resample")
    ) if name in free]
    limit = "".join(
        LIMIT_WAY.format(row=row) for row in (
            step_row(shapes, name) for name in names or wide if name in free
        ) if row
    )
    if not names:
        text = WIDE_NOTE.format(names="、".join(wide), limit=limit)
        return (text, f"{wide}") if limit else ("", None)
    held = [node for node, base in zip(nodes, bases)
            if passed_names(shapes, [base], moving)]
    way, once = way_text(shapes, spot, tree, held, moving)
    text = NOTE.format(names="、".join(names), way=way, limit=limit)

    return text, once


def limited_names(shapes: Shapes, trees: Iterable[ast.expr]) -> set[str]:
    """
    1 歩の大きさの上限を, 守る条件に書いてある名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    trees: Iterable[ast.expr]
        小さくする式と守る条件の構文木

    Returns
    ----------
    limited: set[str]
        隣の行との差を, 決まった値と比べている名前 (途中の量もたどる)
    """
    rows, seen = shapes.book.rows, set()
    limited: set[str] = set()
    waiting: list[ast.AST] = [
        tree for tree in trees
        if isinstance(tree, ast.Compare)
        and not isinstance(tree.ops[0], (ast.Eq, ast.NotEq))
    ]
    while waiting:
        node = waiting.pop()
        limited.update(stepped_names(shapes, node))
        if isinstance(node, ast.Name):
            if node.id in rows and node.id not in seen:
                seen.add(node.id)
                waiting.append(rows[node.id])
            continue
        waiting += ast.iter_child_nodes(node)

    return limited


def step_row(shapes: Shapes, name: str) -> str:
    """
    1 歩の大きさを計算する式を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        動きの名前

    Returns
    ----------
    row: str
        例: norm(diff(p, dim=0), dim=1). 行ごとに 1 つの長さにならない値なら空
    """
    axes = len(shapes.named(name) or [])
    row = {1: f"abs(diff({name}))",
           2: f"norm(diff({name}, dim=0), dim=1)"}.get(axes, "")

    return row


def moving_names(shapes: Shapes, trees: Iterable[ast.expr]) -> set[str]:
    """
    1 行が 1 つの時刻の動きになっている名前を返す関数

    繰り返しで進めた値と, 隣の行との差か累積和を取っている値. ほかの表は, 行の
    順に意味があるかが分からないので, 動きとはみなさない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    trees: Iterable[ast.expr]
        全ての式と, 途中の量の構文木

    Returns
    ----------
    moving: set[str]
        名前
    """
    moving = {*shapes.book.owners}
    waiting = [name for tree in trees for node in ast.walk(tree)
               for name in stepped_names(shapes, node)]
    waiting += [name for name, tree in shapes.book.rows.items()
                if is_summed(shapes, tree)]
    while waiting:
        name = waiting.pop()
        if name in moving or name not in (
            {*shapes.book.rows, *shapes.reading.unknowns}
        ):
            continue
        moving.add(name)

        # 差を取った途中の量が, 求める値をそのまま使っていれば, 求める値も動き
        row, asked = shapes.book.rows.get(name), {*shapes.reading.unknowns}
        if row is not None and is_even(shapes, row, asked):
            waiting += passed_names(shapes, [row], asked)

    return moving


def stepped_names(shapes: Shapes, node: ast.AST) -> list[str]:
    """
    隣の行との差を取っている名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式の部分. 例: diff(p, dim=0), p[1:] - p[:-1]

    Returns
    ----------
    names: list[str]
        名前 (隣の行との差でなければ空)
    """
    names: list[str] = []
    if isinstance(node, ast.Call) and node.func.id == "diff" and (
        is_down(shapes, node)
    ):
        names = formula_names(node.args[0])
    elif is_shifted(node):
        names = formula_names(node.left.value)

    return names


def is_down(shapes: Shapes, node: ast.Call) -> bool:
    """
    1 つの軸に沿う計算が, 行の並ぶ向きかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        diff か cumsum の呼び出し

    Returns
    ----------
    down: bool
        dim=0 と書いているか, 値が 1 列に並んでいれば True
    """
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    down = shapes.count(dim, signed=True) == 0 if dim is not None else (
        len(shapes.tree(node.args[0]) or [None, None]) == 1
    )

    return down


def is_summed(shapes: Shapes, tree: ast.expr) -> bool:
    """
    行の順に足していく式かを返す関数

    速さを足していった位置は, 速さの方を等分しても, 間の位置にはならない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        途中の量の式

    Returns
    ----------
    summed: bool
        行の向きの cumsum を使っていれば True
    """
    summed = any(
        isinstance(node, ast.Call) and node.func.id == "cumsum"
        and is_down(shapes, node) for node in ast.walk(tree)
    )

    return summed


def is_shifted(node: ast.AST) -> bool:
    """
    同じ値の, ずらした行どうしの差かを返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    shifted: bool
        p[1:] - p[:-1] のような式なら True
    """
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Sub):
        return False
    pair = (node.left, node.right)
    if not all(isinstance(item, ast.Subscript) for item in pair):
        return False
    first, second = (first_index(item) for item in pair)
    shifted = (
        ast.dump(pair[0].value) == ast.dump(pair[1].value)
        and isinstance(first, ast.Slice) and isinstance(second, ast.Slice)
        and ast.dump(first) != ast.dump(second)
    )

    return shifted


def first_index(node: ast.Subscript) -> ast.expr:
    """
    [ ] の中の, 行を選ぶ部分を返す関数

    Parameters
    ----------
    node: ast.Subscript
        添字の構文木

    Returns
    ----------
    index: ast.expr
        1 つ目の番号か範囲
    """
    index = node.slice.elts[0] if (
        isinstance(node.slice, ast.Tuple)
    ) else node.slice

    return index


def far_places(
    shapes: Shapes, tree: ast.expr, term: bool, better: Optional[str]
) -> list[Far]:
    """
    離れているほど良い値を計算している所を返す関数

    式の全体を小さくしたいとして, 距離が大きいほど全体が小さくなる所を探す.
    「着く先までの距離」のような, 近いほど良い値は返さない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の全体
    term: bool
        小さくする式か守る条件か (確認に使う値なら False)
    better: Optional[str]
        確認に使う値の, 良い向き (higher か lower. 書いていなければ None)

    Returns
    ----------
    places: list[Far]
        距離, 長さ, 絶対値, 2 乗のうち, 大きいほど良いもの
    """
    places: list[Far] = []
    seen: set[str] = set()

    # 守る条件は, 成り立つほど良い. 良い向きを書いていない確認に使う値は, 最小
    # の距離だけを, 離れているほど良い値とみなす
    small = not isinstance(tree, ast.Compare) if term else better != "higher"
    if not term and better is None and isinstance(tree, ast.Call) and (
        tree.func.id == "min"
    ):
        small = False
    waiting: list[tuple] = [(tree, small, None)]
    while waiting:
        node, small, row = waiting.pop(0)
        if isinstance(node, ast.Name):
            if node.id in shapes.book.rows and node.id not in seen:
                seen.add(node.id)
                waiting.append((shapes.book.rows[node.id], small, node.id))
            continue
        base = far_base(node)
        if base is not None and not small:
            places.append(Far(node, row))
            continue
        waiting += [(item, small if same else not small, row)
                    for item, same in inner_values(node, base)]

    return places


def far_base(node: ast.AST) -> Optional[ast.expr]:
    """
    距離, 長さ, 絶対値, 2 乗の, 元の値を返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分

    Returns
    ----------
    base: Optional[ast.expr]
        dist(p, c) なら 2 つを並べた組, norm(x), abs(x), x^2 なら x (ほかの式な
        ら None)
    """
    base = None
    if isinstance(node, ast.Call) and node.func.id == "dist":
        base = ast.Tuple(node.args, ast.Load()) if len(node.args) > 1 else None
    elif isinstance(node, ast.Call) and node.func.id in ("norm", "abs"):
        base = node.args[0]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and (
        isinstance(node.right, ast.Constant) and node.right.value in (2, 4)
    ):
        base = node.left

    return base


def inner_values(
    node: ast.AST, base: Optional[ast.expr]
) -> list[tuple[ast.expr, bool]]:
    """
    式の部分の, 中の値と, 大きくする向きが同じかを返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分
    base: Optional[ast.expr]
        node が長さか 2 乗なら, 元の値

    Returns
    ----------
    values: list[tuple[ast.expr, bool]]
        中の値と, その値が大きいほど node も大きいか (向きの分からない値は除く)
    """
    values: list[tuple[ast.expr, bool]] = []
    if base is not None:
        # 0 より小さくならない値だけは, 2 乗しても向きが変わらない
        values = [(base, True)] if isinstance(base, ast.Call) and (
            base.func.id in POSITIVE
        ) else []
    elif isinstance(node, ast.Compare):
        more = isinstance(node.ops[0], (ast.Gt, ast.GtE))
        values = [] if isinstance(node.ops[0], (ast.Eq, ast.NotEq)) else [
            (node.left, more), (node.comparators[0], not more)
        ]
    elif isinstance(node, ast.UnaryOp):
        values = [(node.operand, not isinstance(node.op, ast.USub))]
    elif isinstance(node, ast.BinOp):
        second = not isinstance(node.op, (ast.Sub, ast.Div))
        signs = [isinstance(item, ast.UnaryOp)
                 and isinstance(item.op, ast.USub)
                 and isinstance(node.op, (ast.Mult, ast.Div))
                 for item in (node.left, node.right)]
        values = [] if isinstance(node.op, ast.Pow) else [
            (node.left, not signs[1]), (node.right, second != signs[0])
        ]
    elif isinstance(node, ast.Subscript):
        values = [(node.value, True)]
    elif isinstance(node, ast.Call) and node.func.id in RISING:
        values = [(item, True) for item in node.args]

    return values


def passed_names(
    shapes: Shapes, nodes: Iterable[Optional[ast.expr]], moving: set[str],
    closed: tuple[str, ...] = STEPPED
) -> list[str]:
    """
    式の部分が 1 行ずつ使う, 動きの名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: Iterable[Optional[ast.expr]]
        式の部分
    moving: set[str]
        動きの名前
    closed: tuple[str, ...] = STEPPED
        中の値をたどらない関数

    Returns
    ----------
    names: list[str]
        途中の量をたどって着いた名前 (1 つの行だけ, 差, 間を足した点を使うとき
        は除く)
    """
    names: list[str] = []
    waiting: list[Optional[ast.AST]] = [*nodes]
    seen: set[str] = set()
    while waiting:
        item = waiting.pop(0)
        if isinstance(item, ast.Name):
            row = shapes.book.rows.get(item.id)
            if item.id in seen:
                continue
            seen.add(item.id)

            # 関節の角度から計算した手先は, 手先の差を取っていても, 角度まで戻る.
            # 角度の行の間を分けてから計算した手先は, もう 1 行ずつではない
            summed = row is not None and is_summed(shapes, row)
            if row is not None and not summed and (
                item.id not in moving
                or passed_names(shapes, [row], moving, ("diff",))
            ):
                waiting.append(row)
            elif item.id in moving:
                names.append(item.id)
        elif item is not None and not is_shifted(item) and not (
            isinstance(item, ast.Call) and item.func.id in closed
        ) and not (
            isinstance(item, ast.Subscript)
            and shapes.count(first_index(item), signed=True) is not None
        ):
            waiting += ast.iter_child_nodes(item)

    return names


def is_even(shapes: Shapes, node: ast.expr, moving: set[str]) -> bool:
    """
    動きの行と行の間を等分すると, 式の値の間も等分になるかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        式の部分
    moving: set[str]
        動きの名前

    Returns
    ----------
    even: bool
        行の並びを変えず, 足し算, 引き算, 決まった数との掛け算と割り算, 列の選
        び, 列を並べる関数だけで作っていれば True
    """
    even = False
    if not passed_names(shapes, [node], moving):
        even = True
    elif isinstance(node, ast.Name):
        # 動きの名前まで戻れば, そこから先は等分した点そのもの
        even = passed_names(shapes, [node], moving) == [node.id] or is_even(
            shapes, shapes.book.rows[node.id], moving
        )
    elif isinstance(node, ast.UnaryOp):
        even = is_even(shapes, node.operand, moving)
    elif isinstance(node, ast.BinOp):
        pair = (node.left, node.right)
        fixed = [not passed_names(shapes, [item], moving) for item in pair]
        even = all(is_even(shapes, item, moving) for item in pair) and (
            isinstance(node.op, (ast.Add, ast.Sub))
            or isinstance(node.op, (ast.Mult, ast.Div, ast.MatMult))
            and fixed[1]
            or isinstance(node.op, ast.Mult) and fixed[0]
        )
    elif isinstance(node, ast.Subscript):
        even = isinstance(first_index(node), ast.Slice) and is_even(
            shapes, node.value, moving
        )
    elif isinstance(node, ast.Call) and node.func.id in ("stack", "cat"):
        dim = next((item.value for item in node.keywords
                    if item.arg == "dim"), None)
        axis = None if dim is None else shapes.count(dim, signed=True)
        even = bool(axis) and all(is_even(shapes, item, moving)
                                  for item in node.args)

    return even


def way_text(
    shapes: Shapes, spot: tuple[str, str], tree: ast.expr,
    nodes: list[ast.expr], moving: set[str]
) -> tuple[str, Optional[str]]:
    """
    行と行の間も確かめる書き方の文を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    spot: tuple[str, str]
        欄の名前と, 行の名前
    tree: ast.expr
        行の式の全体
    nodes: list[ast.expr]
        その中の, 離れているほど良い値を計算している所
    moving: set[str]
        動きの名前

    Returns
    ----------
    way: str
        直し方の文
    once: Optional[str]
        ほかの式から見ても同じ文になるとき, 重ねて出さないための目印
    """
    pieces = PIECES[spot[0]]
    changed = widened(shapes, tree, nodes, moving, pieces)
    if changed is not None and is_fitting(shapes, changed):
        row = shown_row(shapes, *spot, changed)
        way = f"「{row}」と書きます (間を {pieces} 等分した点も見ます)。"

        return way, None

    # 関節の角度から手先を計算するような式は, 計算の前の値の間を分ける
    names = passed_names(shapes, map(far_base, nodes), moving)
    users, pieces = using_rows(shapes, nodes, names), PIECES["names"]
    fine = "".join(f"「細かい{name} = between({name}, {pieces})」"
                   for name in names)
    way = (
        f"{fine}の行を足し、{'、'.join(users) + ' の中' if users else 'この式'}の "
        f"{'、'.join(names)} を {'、'.join(f'細かい{name}' for name in names)} "
        f"に替えます (間を {pieces} 等分した点も見ます)。"
    ) + ("" if changed is None else (
        f"比べる値も 1 行ずつ違うので、同じように between( , {pieces}) で分けま"
        "す。"
    ))

    return way, f"{names} {users}"


def using_rows(
    shapes: Shapes, nodes: list[ast.expr], names: list[str]
) -> list[str]:
    """
    動きの名前を直に使う, 途中の量の名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        たどり始める式の部分
    names: list[str]
        1 行ずつ使っている, 動きの名前

    Returns
    ----------
    users: list[str]
        途中の量の名前 (書いた順)
    """
    rows, found = shapes.book.rows, set()
    waiting = [name for node in nodes for name in formula_names(node)]
    seen: set[str] = set()
    while waiting:
        name = waiting.pop()
        if name in seen or name in names or name not in rows:
            continue
        seen.add(name)
        inner = formula_names(rows[name])
        if set(inner) & set(names):
            found.add(name)
        waiting += inner
    users = [name for name in rows if name in found]

    return users


def widened(
    shapes: Shapes, tree: ast.expr, nodes: list[ast.expr], moving: set[str],
    pieces: int
) -> Optional[ast.expr]:
    """
    離れているかを見る値の行を, 間を等分した点に増やした式を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        行の式の全体
    nodes: list[ast.expr]
        その中の, 離れているほど良い値を計算している所
    moving: set[str]
        動きの名前
    pieces: int
        行と行の間を分ける数

    Returns
    ----------
    changed: Optional[ast.expr]
        dist(p, c) >= r なら dist(between(p, 10), c) >= r. 動きの行の間を等分
        しても, 値の間が等分にならなければ None
    """
    changed = copy.deepcopy(tree)
    copies = dict(zip(map(id, ast.walk(tree)), ast.walk(changed)))
    for node in nodes:
        base, copied = far_base(node), copies[id(node)]
        values = base.elts if isinstance(base, ast.Tuple) else [base]
        for index, value in enumerate(values):
            if not passed_names(shapes, [value], moving):
                continue
            if not is_even(shapes, value, moving):
                return None
            wide = ast.Call(ast.Name("between", ast.Load()),
                            [value, ast.Constant(pieces)], [])
            if isinstance(copied, ast.Call):
                copied.args[index] = wide
            else:
                copied.left = wide

    return changed


def is_fitting(shapes: Shapes, tree: ast.expr) -> bool:
    """
    行を増やした式の中で, 2 つの値の大きさがそろっているかを返す関数

    「dist(p, 柱) >= 半径」の半径が時刻ごとの表だと, 行を増やした p とは比べら
    れない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        行を増やした式

    Returns
    ----------
    fitting: bool
        どの計算でも, 大きさが決まっていれば True
    """
    sizes = [shapes.tree(node) for node in ast.walk(tree)
             if isinstance(node, (ast.BinOp, ast.Compare))]
    fitting = not any(item is None or None in item for item in sizes)

    return fitting
