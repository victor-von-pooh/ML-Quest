# 役割「式で組み立てる」の, グラフのデータの, 頂点ごとと辺ごとと, グラフごとの値
# の取り違え. 数が違うと学習の始めに止まり, たまたま同じだと違う値のまま進むので,
# どの名前が何ごとの値かと, そろえた式を, その行で伝える
import ast
import itertools
from typing import Mapping, Optional

from ml_quest.compose_names import (
    EDGE_COUNT, LINK_NAMES, NODE_COUNT, OWNER, PER_NAMES, end_names,
    is_one_network, size_text
)
from ml_quest.compose_shapes import PER_ROWS, Shapes, Size, Sizes, spread

# 何ごとの値かの, 細かい順. 右の値は, 番号で選ぶだけで左のものごとの値になる
FINER = ("edge", "node", "graph")


def shown(node: ast.AST) -> str:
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


def side_of(size: Size) -> Optional[str]:
    """
    軸の大きさから, 何ごとに 1 つ並ぶ軸かを返す関数

    Parameters
    ----------
    size: Size
        1 つの軸の大きさ

    Returns
    ----------
    side: Optional[str]
        node, edge, graph のどれか (ほかの軸か, 分からなければ None)
    """
    side = next((per for per, rows in PER_ROWS.items() if rows == size), None)

    return side


def first_side(sizes: Sizes) -> Optional[str]:
    """
    値の大きさから, 何ごとに 1 つの値かを返す関数

    Parameters
    ----------
    sizes: Sizes
        値の大きさ

    Returns
    ----------
    side: Optional[str]
        node, edge, graph のどれか (1 つの数か, 分からなければ None)
    """
    side = side_of(sizes[0]) if sizes else None

    return side


def pointed(shapes: Shapes, node: ast.AST) -> Optional[str]:
    """
    番号の並びが, 何の番号かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        番号の並びの構文木 (名前を付けた途中の量, 番号で選んだ番号と, cat でつ
        ないだ番号もたどる)

    Returns
    ----------
    side: Optional[str]
        頂点の番号なら node, グラフの番号なら graph (ほかは None)
    """
    side = None
    if isinstance(node, ast.Name) and node.id in shapes.book.rows:
        side = pointed(shapes, shapes.book.rows[node.id])
    elif isinstance(node, ast.Name):
        side = shapes.reading.graph.get(node.id, {}).get("points_to")
    elif isinstance(node, ast.Subscript):
        side = pointed(shapes, node.value)
    elif isinstance(node, ast.Call) and node.func.id == "cat":
        sides = {pointed(shapes, item) for item in node.args}
        side = sides.pop() if len(sides) == 1 else None

    return side


def counted_name(traits: Mapping[str, Mapping], side: str) -> str:
    """
    まとめた後の数をそろえる値の例として, 名前を 1 つ選ぶ関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録
    side: str
        node か graph

    Returns
    ----------
    name: str
        頂点の値の名前 (番号のほかに無ければ node) か nodes
    """
    name = NODE_COUNT if side == "graph" else next(
        (name for name, trait in traits.items() if trait["per"] == side
         and trait["shape"] and name not in LINK_NAMES), "node"
    )

    return name


def carried(
    traits: Mapping[str, Mapping], node: ast.AST, sides: tuple[str, str],
    likes: Mapping[str, ast.AST], end: int = 0
) -> str:
    """
    値を, 別のものごとの値にそろえた式を作る関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録
    node: ast.AST
        値の構文木
    sides: tuple[str, str]
        今が何ごとの値かと, 何ごとの値にするか (node, edge, graph)
    likes: Mapping[str, ast.AST]
        何ごとの値かから, まとめた後の数をそろえるのに使える値
    end: int = 0
        頂点の値を, 辺のどちらの端で選ぶか (0 なら始まり, 1 なら終わり)

    Returns
    ----------
    text: str
        例: 高さ[始点], sum_at(長さ, 終点, 高さ), 使う水[graph[始点]]
    """
    start, goal = sides
    ends = end_names(traits)
    if FINER.index(goal) < FINER.index(start):
        index = {("node", "edge"): ends[end], ("graph", "node"): OWNER,
                 ("graph", "edge"): f"{OWNER}[{ends[end]}]"}[sides]
        text = shown(ast.Subscript(
            value=node, slice=ast.parse(index, mode="eval").body,
            ctx=ast.Load()
        ))
    else:
        index = {("edge", "node"): ends[1], ("node", "graph"): OWNER,
                 ("edge", "graph"): f"{OWNER}[{ends[0]}]"}[sides]
        like = likes.get(goal)
        count = like.id if isinstance(like, ast.Name) else (
            counted_name(traits, goal)
        )
        text = f"sum_at({shown(node)}, {index}, {count})"

    return text


def sides_message(shapes: Shapes, nodes: list[ast.expr]) -> str:
    """
    位置ごとに計算する値が, 頂点ごとと辺ごとのように, 違うものごとの値なことを
    伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    nodes: list[ast.expr]
        計算する値

    Returns
    ----------
    message: str
        直す所の文 (合っているか, グラフのデータの値でなければ空)
    """
    pairs = itertools.combinations(
        [(node, shapes.tree(node)) for node in nodes], 2
    )
    for pair in pairs:
        (left, first), (right, second) = pair
        start, goal = first_side(first), first_side(second)

        # 頂点と頂点の組の表に, 頂点の並びを足すような計算は, 広げてそろう
        if None in (start, goal) or start == goal or spread(
            first, second
        ) in (first, second):
            continue
        traits, likes = shapes.reading.graph, {start: left, goal: right}
        held = sorted([(start, left), (goal, right)],
                      key=lambda item: FINER.index(item[0]))
        (fine, many), (coarse, few) = held
        words = {side: PER_NAMES[side] for side in (start, goal)}
        message = (
            f"{shown(left)} は{words[start]}ごとの値、{shown(right)} は"
            f"{words[goal]}ごとの値なので、そのままでは計算できません。"
            f"{words[fine]}ごとに計算するなら {shown(few)} を「"
            f"{carried(traits, few, (coarse, fine), likes)}」に、"
            f"{words[coarse]}ごとに計算するなら {shown(many)} を「"
            f"{carried(traits, many, (fine, coarse), likes)}」に替えてくださ"
            "い。"
        )
        return message

    return ""


def given_message(
    shapes: Shapes, model: str, nodes: list[ast.expr]
) -> str:
    """
    モデルに, 頂点ごとと辺ごとのように, 違うものごとの値を一緒に渡していること
    を伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    model: str
        モデルの名前
    nodes: list[ast.expr]
        モデルに渡す値

    Returns
    ----------
    message: str
        直す所の文 (合っているか, グラフのデータの値でなければ空)
    """
    sides = [first_side(shapes.tree(node)) for node in nodes]
    found = {side: node for side, node in zip(sides, nodes) if side}
    if len(found) < 2:
        return ""
    goal = min(found, key=FINER.index)
    texts = [shown(node) if side in (None, goal) else carried(
        shapes.reading.graph, node, (side, goal), found
    ) for side, node in zip(sides, nodes)]
    listed = "、".join(f"{shown(node)} は{PER_NAMES[side]}ごとの値"
                      for side, node in found.items())
    message = (
        f"{listed}なので、モデル {model} に一緒には渡せません。"
        f"「{model}({', '.join(texts)})」のように、{PER_NAMES[goal]}ごとの値"
        "にそろえて渡してください。"
    )

    return message


def is_fixed(shapes: Shapes, size: Size) -> bool:
    """
    軸の大きさが, 渡すグラフの枚数に依らない数かを返す関数

    モデルの無い課題と, 1 枚だけのグラフでは, 全ての頂点と辺を一度に渡すので,
    番号は数え直されない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    size: Size
        1 つの軸の大きさ

    Returns
    ----------
    fixed: bool
        何枚かずつ渡す課題で, 数の決まった軸なら True
    """
    reading = shapes.reading
    fixed = isinstance(size, int) and bool(reading.networks) and not (
        is_one_network(reading.graph)
    )

    return fixed


def count_message(
    shapes: Shapes, node: ast.AST, size: Size, side: str
) -> str:
    """
    1 枚だけのグラフの, 頂点か辺の数と違う数の値を書いていることを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        値の構文木
    size: Size
        値の並ぶ数
    side: str
        何ごとに並ぶはずの値か (node, edge, graph)

    Returns
    ----------
    message: str
        直す所の文 (数が合っているか, 1 枚だけのグラフの頂点と辺でなければ空)
    """
    count = shapes.reading.graph.get(
        {"node": NODE_COUNT, "edge": EDGE_COUNT}.get(side), {}
    ).get("count")
    if count is None or not isinstance(size, int) or size in (1, count):
        return ""
    name = held_unknown(shapes, node, size)
    message = (f"{PER_NAMES[side]}は {count:,} 個ですが、{shown(node)} は "
               f"{size:,} 個の値です。")
    if name is None:
        message += "数をそろえてください。"
    else:
        form = list(shapes.reading.unknowns[name]["shape"])
        form[form.index(size)] = count
        message += (f"{PER_NAMES[side]}ごとに求めるなら、「{name}: 求める "
                    f"{size_text(form)}」と書いてください。")

    return message


def held_unknown(
    shapes: Shapes, node: ast.AST, size: Size
) -> Optional[str]:
    """
    値の計算に使う, 数を決めて求める値の名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        値の構文木 (名前を付けた途中の量もたどる)
    size: Size
        選ぶ軸の大きさ

    Returns
    ----------
    name: Optional[str]
        その大きさの軸を持つ求める値の名前 (無ければ None)
    """
    names = [item.id for item in ast.walk(node) if isinstance(item, ast.Name)]
    for name in names:
        item = shapes.reading.unknowns.get(name) or {}
        if size in (item.get("shape") or []):
            return name
        row = shapes.book.rows.get(name)
        found = None if row is None else held_unknown(shapes, row, size)
        if found:
            return found

    return None


def recounted_message(
    shapes: Shapes, value: ast.AST, part: ast.AST, size: int
) -> str:
    """
    数を決めた値を, 渡すたびに数え直す番号で選んでいることを伝える関数

    学習では, 何枚かのグラフをつなげて渡す. 番号はその中の何番目かなので, 止まら
    ずに, 別のグラフか頂点の値を選ぶ

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    value: ast.AST
        選ばれる値の構文木
    part: ast.AST
        番号の構文木 (頂点かグラフの番号)
    size: int
        選ぶ軸の大きさ

    Returns
    ----------
    message: str
        直す所の文
    """
    text, index = shown(value), shown(part)
    if pointed(shapes, part) == "node":
        message = (
            f"学習ではグラフを何枚かつなげて渡すので、{index} は、つなげた全ての"
            f"頂点の中の番号です。数を決めた {text} からは、別の頂点の値を選んで"
            f"しまいます。どのグラフも頂点が同じなら、{index} の代わりに、グラフ"
            f"の中での番号の「node[{index}]」で選んでください。"
        )
        return message
    message = (
        f"学習ではグラフを何枚かずつ渡し、{index} の番号は、そのたびに 0 から数"
        f"え直します。数を決めた {text} からは、別のグラフの値を選んでしまいます"
        "。"
    )
    name = held_unknown(shapes, value, size)
    if name is None:
        message += ("グラフごとに決まった値は、グラフごとの表に列として入れて、そ"
                    "の名前を使ってください。")
        return message
    rest = list(shapes.reading.unknowns[name]["shape"])
    rest.remove(size)
    form = " x ".join(map(str, rest))
    message += (
        f"グラフ 1 枚ごとに求めるなら、「{name}: 求める 件ごと"
        f"{f' {form}' if form else ''}」と書いて、「{name}[{index}]」のように選"
        "んでください。"
    )

    return message


def number_message(shapes: Shapes, node: ast.Subscript) -> str:
    """
    [ ] の番号が, 選ばれる値の並びとは別のものの番号なことを伝える関数

    頂点の番号で辺ごとの値を選んでも, 辺の方が多ければ止まらず, 関係の無い辺の
    値になる. 数を決めた値を選んだときも, 渡すたびに番号を数え直すので同じ

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Subscript
        添字の構文木

    Returns
    ----------
    message: str
        直す所の文 (合っているか, グラフのデータの番号でなければ空)
    """
    parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [
        node.slice
    ]
    text = shown(node.value)
    loop = shapes.book.owners.get(getattr(node.value, "id", None))
    for axis, (size, part) in enumerate(
        zip(shapes.tree(node.value) or [], parts)
    ):
        target, side = pointed(shapes, part), side_of(size)
        if target is None or side == target:
            continue

        # 繰り返しの外では, 状態は回数ごとに並ぶ
        if not axis and loop is not None and size == loop.steps + 1:
            message = (
                f"{text} は、始めの値と {loop.steps} 回分の値の並びなので、"
                f"{PER_NAMES[target]}の番号の {shown(part)} では選べません。最"
                f"後の回の値なら、「{text}[-1][{shown(part)}]」と書いてくださ"
                "い。"
            )
            return message
        message = "" if side else (
            count_message(shapes, node.value, size, target)
        )
        if message:
            return message
        if side is None and is_fixed(shapes, size):
            return recounted_message(shapes, node.value, part, size)
        if side is None:
            continue
        wanted = first_side(shapes.tree(part))
        message = (f"{shown(part)} は{PER_NAMES[target]}の番号なので、"
                   f"{PER_NAMES[side]}ごとの値の {text} からは選べません。")
        if wanted == side:
            message += f"「{text}」とだけ書いてください。"
        elif wanted is not None and not axis:
            fixed = carried(shapes.reading.graph, node.value,
                            (side, wanted), {})
            message += (f"{PER_NAMES[wanted]}ごとの値にするなら、「{fixed}」と"
                        "書いてください。")
        return message

    return ""


def grouped_sides_message(shapes: Shapes, node: ast.Call) -> str:
    """
    番号ごとにまとめる関数の, 値と番号と, まとめた後の数の取り違えを伝える関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.Call
        sum_at, min_at, max_at の呼び出し

    Returns
    ----------
    message: str
        直す所の文 (合っているか, グラフのデータの値でなければ空)
    """
    name, traits = node.func.id, shapes.reading.graph
    value, index, count = node.args
    sizes = [shapes.tree(item) for item in node.args]
    sides = [first_side(item) for item in sizes]
    target = pointed(shapes, index)
    message = ""
    if None not in sides[:2] and sides[0] != sides[1] and not node.keywords:
        # 番号の並びに値をそろえる. 番号の方が粗ければ, 番号の方をそろえる.
        # 辺の終わりごとにまとめるなら, 値は始まりの頂点で選ぶ
        texts = [shown(item) for item in node.args]
        ends = end_names(traits)
        place = int(FINER.index(sides[0]) < FINER.index(sides[1]))
        texts[place] = carried(
            traits, node.args[place], (sides[place], sides[1 - place]), {},
            int(place == 0 and shown(index) == ends[0])
        )
        message = (
            f"{shown(value)} は{PER_NAMES[sides[0]]}ごとの値、{shown(index)} "
            f"は{PER_NAMES[sides[1]]}ごとの番号なので、{name} でまとめられませ"
            f"ん。「{name}({', '.join(texts)})」と書いてください。"
        )
    elif target is not None and sides[2] != target and (
        sides[2] or sizes[2] and is_fixed(shapes, sizes[2][0])
    ):
        fixed = (f"{name}({shown(value)}, {shown(index)}, "
                 f"{counted_name(traits, target)})")
        held = f"{PER_NAMES[sides[2]]}ごとの値" if sides[2] else (
            "数を決めた値で、渡したグラフの数と合いません"
        )
        message = (
            f"{shown(index)} は{PER_NAMES[target]}の番号なので、{name} の 3 つ"
            f"目には、{PER_NAMES[target]}ごとの値を書いてください ("
            f"{shown(count)} は{held}{'です' if sides[2] else ''})。例: {fixed}"
        )

    return message
