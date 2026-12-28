# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 立体の表面を受け取る行. 立
# 体にする式かを決め, 座標の数を確かめる. 計算はしないので PyTorch を読まない
import ast
import copy
import math
from typing import Mapping, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_flips import loose_models
from ml_quest.compose_lines import Reading
from ml_quest.compose_shapes import OUTSIDE, ROWS, Shapes
from ml_quest.formula_syntax import (
    constant_number, parse_formula, relation_of
)

# 整数を返す関数. 正解の番号と等しいかを 1 件ごとに見る式と, 表面の式を見分ける
WHOLE_NUMBERS = {"argmax", "argmin", "round", "floor", "ceil", "sign",
                 "randint"}

# 範囲の真ん中から端までのうち, 物があってよい所の割合. 残りは必ず物の外側にする
BOXED = 0.9

# 立体にする式の書き方
SOLID_WAY = (
    "表面だけなら「表面: f(x, y, z) = 0」、中の詰まった立体なら「形: f(x, y, z) "
    "<= 0」のように書いてください。"
)


def is_solid(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> bool:
    """
    使う値の式を, 立体の表面として受け取るかを返す関数

    印を書かなくても, 範囲を決めた 3 つの座標を比べる式は立体にする. 座標がデー
    タの列の式では, 「<= 0.5」は 1 件ごとの判定としても読めるので, 決まった数と
    等しい所だけを立体の表面とみなす

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (formula, 書いてあれば surface)

    Returns
    ----------
    solid: bool
        立体の表面として受け取るなら True
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    relation = relation_of(tree)
    if "surface" in item or relation is None or "beside" in item:
        return "surface" in item
    given = given_names(reading, data, tree)
    if not given:
        solid = place_count(reading, data, tree) == 3
        return solid
    sides = [given_names(reading, data, side)
             for side in (tree.left, tree.comparators[0])]
    called = {node.func.id for node in ast.walk(tree)
              if isinstance(node, ast.Call)}
    solid = relation == "==" and not all(sides) and (
        not called & WHOLE_NUMBERS and given_count(data, given) == 3
    )

    return solid


def solid_message(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> str:
    """
    立体の表面を受け取れない式の, 直す所の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (formula と surface)

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    if relation_of(tree) is None:
        message = f"立体にする式には、= か <= か >= が必要です。{SOLID_WAY}"
        return message
    given = given_names(reading, data, tree)
    count = given_count(data, given) if given else (
        place_count(reading, data, tree)
    )
    if count is not None and count != 3:
        message = (
            f"立体にするには、座標が 3 つ必要です (この式の座標は {count} つ)。"
            "「式で使うもの」に「x, y, z: -1..1」のような行を書いて、その名前で"
            "式を書いてください。"
        )
        if not given and count > 3:
            message = (
                f"立体にするには、座標が 3 つの式にします (この式の座標は {count} "
                f"つ)。{fixed_way(reading, tree)}"
            )
        return message
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    held = [size for size in sizes or [] if size != ROWS]
    message = ""
    if None not in held and math.prod(held) != 1:
        message = (
            f"1 点の値が {math.prod(held)} 個あるので、表面を決められません。"
            "f(x, y, z)[:, 0] のように、1 つを選んでください。"
        )

    return message


def line_message(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> str:
    """
    立体にならない座標の数で, 等しい所だけを受け取ろうとした式を伝える文を返す関
    数

    点ごとに等しいかを調べる図では, ほとんどの点が 0 になり, 何も見えない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (立体にしないもの)

    Returns
    ----------
    message: str
        直す所の文 (範囲を決めた座標を = で比べる式でなければ空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    count = place_count(reading, data, tree)
    if relation_of(tree) != "==" or not count or given_names(
        reading, data, tree
    ):
        return ""
    if count > 3:
        message = (
            f"= で表面を受け取れるのは、座標が 3 つの式です (この式の座標は {count}"
            f" つ)。{fixed_way(reading, tree)}"
        )
        return message
    lower = f"{ast.unparse(tree.left)} <= {ast.unparse(tree.comparators[0])}"
    message = (
        f"= で表面を受け取れるのは、座標が 3 つの式です (この式の座標は {count} "
        f"つ)。「{lower}」と書くと、条件を満たす所が 1、ほかが 0 の図になり、そ"
        "の境目が等しい所です。"
    )

    return message


def slice_note(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> str:
    """
    座標が 4 つ以上ある式で, 立体を受け取る書き方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (立体にしないもの)

    Returns
    ----------
    note: str
        確認を求める文 (4 つ以上の座標を比べる式でなければ空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    if relation_of(tree) is None or place_count(reading, data, tree) <= 3:
        return ""
    note = (
        "座標が 4 つ以上あるので、1 つの断面で、条件を満たす所を示す図になります"
        f"。立体の図と STL のファイルを受け取るなら、{fixed_way(reading, tree)}"
    )

    return note


def fixed_way(reading: Reading, tree: ast.Compare) -> str:
    """
    座標を 3 つに減らす書き方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.Compare
        4 つ以上の座標を比べる式

    Returns
    ----------
    way: str
        時刻などを決まった数に替えた式を添えた文
    """
    used = used_names(tree, Shapes(reading, {}).book)
    names = [name for name in reading.places if name in used]
    if any(isinstance(reading.places[name], dict) for name in names):
        return "残りの座標を、決まった数に替えてください。"

    # x, y, z と書いた座標を残す. 無ければ, 初めに書いた 3 つを残す
    kept = sorted(names, key=lambda name: name not in ("x", "y", "z"))[:3]
    middles = {name: sum(reading.places[name]) / 2
               for name in names if name not in kept}
    left = Fixed(reading, middles).visit(copy.deepcopy(tree.left))
    right = Fixed(reading, middles).visit(copy.deepcopy(tree.comparators[0]))
    shown = f"{ast.unparse(left)} {relation_of(tree)} {ast.unparse(right)}"
    way = (
        f"{'、'.join(middles)} を決まった数に替えて、「"
        f"{shown.replace('==', '=').replace('**', '^')}」のように書いてください。"
    )

    return way


class Fixed(ast.NodeTransformer):
    # 座標を決まった数に替える部分. 座標を書かずに使うモデルと途中の量は, モデル
    # は f(x, y, z, 0.5), 途中の量は at(u, t=0.5) の形にする
    def __init__(self, reading: Reading, middles: Mapping[str, float]):
        # 読んだ行と, 座標の名前から決まった数
        self.reading, self.middles = reading, middles

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """
        座標か, 座標から決まる値の名前を替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        turned: ast.AST
            替えた式 (決めた座標に依らない名前なら受け取ったもの)
        """
        if node.id in self.middles:
            turned = ast.parse(f"{self.middles[node.id]:g}", mode="eval").body
            return turned
        used = used_names(node, Shapes(self.reading, {}).book)
        inputs = self.reading.models.get(node.id, {}).get("inputs", [])
        fixed = {name: value for name, value in self.middles.items()
                 if name in used or name in inputs}
        text = node.id
        if fixed and all(name in self.reading.places for name in inputs) and (
            inputs
        ):
            shown = [f"{fixed[name]:g}" if name in fixed else name
                     for name in inputs]
            text = f"{node.id}({', '.join(shown)})"
        elif fixed:
            shown = [f"{name}={value:g}" for name, value in fixed.items()]
            text = f"at({node.id}, {', '.join(shown)})"
        turned = ast.parse(text, mode="eval").body

        return turned

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        引数の中の座標を替える関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        turned: ast.AST
            替えた呼び出し (関数の名前は替えない. 微分してから場所を決める式
            は, at で囲む)
        """
        used = used_names(node, Shapes(self.reading, {}).book)
        ends = [ast.keyword(arg=name, value=ast.Constant(value))
                for name, value in self.middles.items() if name in used]
        if node.func.id == "d" and ends:
            turned = ast.Call(func=ast.Name("at"), args=[node], keywords=ends)
            return turned
        args = [self.visit(item) for item in node.args]
        turned = ast.Call(func=node.func, args=args, keywords=node.keywords)

        return turned


def side_message(reading: Reading, item: dict) -> str:
    """
    学習しても, 立体のどちら側が中かが決まらないことを伝える文を返す関数

    測った点で値が 0 になることと, 傾きの長さが 1 になることは, モデルの値の正負
    を逆にしても同じように満たせる. 点の座標だけから表面を学ぶと, 範囲の外側ま
    で中になったり, 余計な面が残ったりする

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    item: dict
        使う値 (立体にするもの)

    Returns
    ----------
    message: str
        直す所の文 (どちら側が中かが決まるなら空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    names = loose_models(reading, tree)
    if not names:
        return ""
    row = outside_row(reading, tree)
    message = (
        f"{names[0]} の値の正負を逆にしても、「小さくするものと守る条件」の値はど"
        "れも変わらないので、学習しても、どちら側が中かが決まりません。" + (
            f"「{row}」を「小さくするものと守る条件」に足してください。範囲の端"
            "の近くを、必ず物の外側にする式です。" if row else
            "物の外側になる所の値を決める式を、「小さくするものと守る条件」に足し"
            "てください。"
        )
    )

    return message


def outside_row(reading: Reading, tree: ast.Compare) -> str:
    """
    範囲の端の近くを必ず物の外側にする, 小さくするものの行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.Compare
        立体の表面の式

    Returns
    ----------
    row: str
        そのまま写せる行 (範囲を決めた 3 つの座標の式でなければ空)
    """
    used = used_names(tree, Shapes(reading, {}).book)
    ends = {name: limits for name, limits in reading.places.items()
            if name in used and isinstance(limits, list)}
    if len(ends) != 3:
        return ""
    parts = []
    for name, (low, high) in ends.items():
        middle, half = (low + high) / 2, (high - low) / 2
        part = name if middle == 0 else (
            f"{name} {'-' if middle > 0 else '+'} {abs(middle):g}"
        )
        parts.append(f"abs({part})" + ("" if half == 1 else f" / {half:g}"))

    # 物の外側で正になる向きにそろえる
    left, limit = ast.unparse(tree.left), tree.comparators[0]
    if constant_number(limit) != 0:
        right = ast.unparse(limit)
        if constant_number(limit) is None:
            right = f"({right})"
        left = f"({left} - {right})"
    sign = "+" if relation_of(tree) == ">=" else "-"
    row = (f"外側: 10 * mean(where(max({', '.join(parts)}) > {BOXED:g}, "
           f"relu(0.1 {sign} {left}), 0))").replace("**", "^")

    return row


def given_names(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> set[str]:
    """
    式が使うデータの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    tree: ast.expr
        式の構文木

    Returns
    ----------
    names: set[str]
        途中の量をたどって集めた名前
    """
    used = used_names(tree, Shapes(reading, data).book)
    names = used & set(data) - set(reading.defined)

    return names


def given_count(
    data: Mapping[str, Optional[list]], names: set[str]
) -> Optional[int]:
    """
    データの列を座標とみなしたときの, 座標の数を返す関数

    Parameters
    ----------
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    names: set[str]
        式が使うデータの名前

    Returns
    ----------
    count: Optional[int]
        座標の数 (形が決まっていないデータがあれば None)
    """
    shapes = [data[name] for name in names]
    if any(shape is None or None in shape for shape in shapes):
        return None
    count = sum(math.prod(shape) for shape in shapes)

    return count


def place_count(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> int:
    """
    立体の軸になる, 範囲を決めた座標の数を返す関数

    x^2 + y^2 <= 0.25 のように 3 つの座標の 1 つを省いた式は, 省いた向きに長い
    柱になるので, 省いた座標も数える. 4 つ以上の座標を使う式では, at(u, t=1) の
    ように場所を決めた座標を数えない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    tree: ast.expr
        式の構文木

    Returns
    ----------
    count: int
        座標の数 (座標を使わない式では 0)
    """
    used = used_names(tree, Shapes(reading, data).book)
    sizes = {name: item.get("size", 1) if isinstance(item, dict) else 1
             for name, item in reading.places.items()}
    count = sum(size for name, size in sizes.items() if name in used)
    if count and sum(sizes.values()) == 3:
        count = 3
    elif count > 3:
        fixed = {part.arg for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and node.func.id == "at"
                 for part in node.keywords}
        count -= sum(sizes[name] for name in fixed & sizes.keys())

    return count
