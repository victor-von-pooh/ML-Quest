# 役割「式で組み立てる」の, 立体か輪郭を受け取る行で, 決めていない座標の名前
# (x, y, z) を使った式と, 配列に座標を混ぜた式. 座標の名前を書かずに済む式か, 足す行
# を伝える. 計算はしないので PyTorch を読まない
import ast
import copy
import math
from typing import Optional

from ml_quest.compose_check import Checker, called_names, used_names
from ml_quest.compose_lines import FLAT, Form, form_of
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, ROWS, Shapes
from ml_quest.compose_solids import given_names
from ml_quest.compose_voxels import MIDDLE
from ml_quest.formula_syntax import (
    formula_names, normal_name, parse_formula, relation_of
)

# 左右を入れ替えた比べ方
TURNED = {">=": "<=", "<=": ">=", "==": "=="}


class Handed(ast.NodeTransformer):
    # モデルに座標を 1 つずつ渡した呼び出しを, モデルが受け取る値に替える部分
    def __init__(self, checker: Checker, axes: list[str]):
        # 名前の表を持つものと, 座標の名前. inputs は替えて渡した名前, joined は座
        # 標を並べて渡す形にしたか
        self.checker, self.axes, self.joined = checker, axes, False
        self.inputs: list[str] = []

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        モデルの呼び出しの, 渡す値を替える関数

        Parameters
        ----------
        node: ast.Call
            呼び出し

        Returns
        ----------
        turned: ast.AST
            替えた呼び出し (モデルが受け取る値の数の合計が座標の数と違えば, 受け取
            ったもの)
        """
        reading, data = self.checker.reading, self.checker.data
        given = [ast.unparse(part) for part in node.args]
        inputs = reading.models.get(node.func.id, {}).get("inputs", [])
        if given != self.axes or not inputs:
            return self.generic_visit(node)
        shapes = Shapes(reading, data, OUTSIDE)
        sizes = [shapes.tree(ast.Name(id=name)) for name in inputs]
        if any(size is None or len(size) != 2 or size[1] is None
               for size in sizes) or (
            sum(size[1] for size in sizes) != len(self.axes)
        ):
            return node
        turned = copy.copy(node)
        if all(name in reading.places or name in data for name in inputs):
            self.inputs = inputs
            turned.args = [ast.Name(id=name) for name in inputs]
        elif len(inputs) == 1:
            self.joined = True
            turned.args = [ast.parse(f"cat({', '.join(self.axes)}, dim=1)",
                                     mode="eval").body]

        return turned


def is_axis_lost(item: dict, message: str) -> bool:
    """
    立体か輪郭の式の直す所が, 決めていない座標の名前かを返す関数

    Parameters
    ----------
    item: dict
        使う値 (書いてあれば surface か outline)
    message: str
        式の直す所の文

    Returns
    ----------
    lost: bool
        座標の名前なら True (読めない式の文は, 名前の無いことから始まらない)
    """
    form, first = form_of(item), message.split(" ")[0]
    lost = form is not None and first in form.axes.split(", ") and (
        message.startswith(f"{first} という名前がありません。")
    )

    return lost


def axes_message(
    checker: Checker, name: str, item: dict, message: str
) -> tuple[str, str]:
    """
    立体か輪郭の式に, 決めていない座標の名前があるときの, 直し方を伝える文を返す
    関数

    求めた表のような配列は, マスの並びのまま形になるので, 座標の名前が要らない.
    「y: 3, 5, 8」のような行を足しても, 形にはならない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値 (formula, 書いてあれば surface か outline)
    message: str
        式の直す所の文

    Returns
    ----------
    message: str
        画面の文 (ほかの直す所か, 直し方を決められない式なら空)
    fixed: str
        直した式 (足す行だけで直るなら空)
    """
    if not is_axis_lost(item, message):
        return "", ""
    form, reading = form_of(item), checker.reading
    axes = form.axes.split(", ")
    told = f"{message.split(' ')[0]} という名前がありません。"
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    known = {normal_name(key) for key in checker.names}
    lost = [key for key in axes
            if key in formula_names(tree) and key not in known]
    if {*formula_names(tree)} - known - {*lost}:
        return "", ""
    handed = Handed(checker, axes)
    turned = handed.visit(copy.deepcopy(tree))
    fixed, near = written(turned), "近い名前" in message
    if relation_of(tree) is None:
        # モデルの出す距離は, 中身のある所で 0 以下
        fixed = f"{fixed} <= 0"
    row = f"「式で使うもの」に「{', '.join(axes)}: -1..1」のような行を足して"
    if handed.joined:
        return f"{told}{row}、", fixed
    if not {*formula_names(turned)} & {*lost}:
        return (
            f"{told}モデルに渡す {'、'.join(handed.inputs)} の数が、{form.mark}"
            "の座標になります。"
        ), fixed

    # 近い名前があれば, 書き間違いのこともある
    if near:
        return "", ""

    # 座標を決めたとして, 1 つの点に 1 つの値になる式では, 途中に行列 (点を回す表な
    # ど) があっても, 配列の形ではない
    whole = Shapes(reading, checker.data, OUTSIDE, {
        key: [ROWS, 1] for key in lost
    }).tree(tree)
    single = None not in (whole or [None]) and value_count(whole) == 1
    part, text, sizes = (None, "", []) if single else array_part(
        checker, tree, lost, form.size
    )
    if part is not None:
        rows, meaning = axis_rows(sizes, lost, form)
        message = (
            f"{told}{text} ({size_text(sizes)}) の{form.mark}は、マスの並びのまま"
            f"描きます。{'、'.join(lost)} に{meaning}を使うなら、「式で使うもの」"
            f"に{rows}の行を足してください。{'、'.join(lost)} を使わないなら、"
        )
        return message, f"{text} {level_text(checker, tree, part)}"
    message = "" if single else flat_message(checker, name, tree, lost, form)
    if message:
        return f"{told}{message}", ""
    if whole is not None and None in whole:
        return "", ""
    others = [key for key in reading.places if key not in axes]
    if others or {*axes} & known - {*reading.places} or (
        {*called_names(tree)} & {*reading.models}
    ) or given_names(reading, checker.data, tree):
        return "", ""
    row = row.replace(", ".join(axes), ", ".join(
        key for key in axes if key not in known
    ))
    message = (
        f"{told}座標の式から{form.mark}を作るには、範囲を決めた座標が要ります。"
        f"{row}ください。"
    )

    return message, ""


def value_count(sizes: list) -> int:
    """
    1 つの点にある値の数を返す関数

    Parameters
    ----------
    sizes: list
        点の並ぶ軸を含む大きさ

    Returns
    ----------
    count: int
        値の数 (長さの分からない軸は 1 とみなすので, 少なくともこれだけある)
    """
    count = math.prod(size for size in sizes if isinstance(size, int))

    return count


def flat_message(
    checker: Checker, name: str, tree: ast.expr, lost: list[str], form: Form
) -> str:
    """
    縦と横だけの配列を立体で受け取ろうとした式に, 輪郭の書き方を伝える文を返す関
    数

    座標の行を足しても, 配列は点ごとの座標と計算できないので, 立体にはならない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    tree: ast.expr
        使う値の式
    lost: list[str]
        座標の名前と, 座標から計算する名前
    form: Form
        受け取る形

    Returns
    ----------
    message: str
        画面の文 (縦と横だけの配列が無いか, 輪郭で受け取る行なら空)
    """
    part, text, sizes = (None, "", []) if form is FLAT else array_part(
        checker, tree, lost, FLAT.size
    )
    message = "" if part is None else (
        f"{text} ({size_text(sizes)}) は軸が 2 つなので、{form.mark}にはできませ"
        f"ん。{FLAT.mark}なら「{name} ({FLAT.mark}): {text} "
        f"{level_text(checker, tree, part)}」のように書きます。"
    )

    return message


def mixed_message(checker: Checker, name: str, item: dict) -> tuple[str, str]:
    """
    範囲を決めた座標を配列に混ぜた, 立体か輪郭の式を伝える文を返す関数

    座標の式では, 1 つの点に 1 つの値が要る. 配列に座標を掛けた値は, 点の数だけ配
    列が並ぶか, 大きさが合わずに止まる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値 (座標から形を作る式)

    Returns
    ----------
    message: str
        画面の文 (1 つの点に 1 つの値になるか, 大きさの分からない式なら空)
    fixed: str
        直した式 (立体を輪郭に替えるときは文の中に書き, 式に配列が無ければ作れないの
        で, どちらも空)
    """
    form, reading, data = form_of(item), checker.reading, checker.data
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    shapes = Shapes(reading, data, OUTSIDE)
    if value_count(shapes.tree(tree) or []) == 1:
        return "", ""
    moving = {*reading.places, *({*data} - {*reading.defined})}
    mixed = [key for key in formula_names(tree)
             if used_names(ast.Name(id=key), shapes.book) & moving]
    part, text, sizes = array_part(checker, tree, mixed, form.size)
    if part is None:
        message = flat_message(checker, name, tree, mixed, form) or (
            f"1 点の値が 1 つに決まらないので、{form.edge}を決められません。マスの"
            "並ぶ配列には、点ごとに決まる座標を混ぜられません。"
        )
        return message, ""
    message = (
        f"{text} ({size_text(sizes)}) はマスの並ぶ配列なので、点ごとに決まる座標"
        f"とは計算できません。配列の{form.mark}は、座標を使わずに、マスの並びのま"
        "ま描きます。"
    )

    return message, f"{text} {level_text(checker, tree, part)}"


def written(tree: ast.AST) -> str:
    """
    構文木を, 画面の書き方の式にする関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木

    Returns
    ----------
    text: str
        例: 濃さ^2 >= 0.5
    """
    text = ast.unparse(tree).replace("==", "=").replace("**", "^")

    return text


def array_part(
    checker: Checker, tree: ast.expr, lost: list[str], count: int
) -> tuple[Optional[ast.expr], str, list]:
    """
    座標の名前を使わずに, 決めた数の軸を持つ配列になる部分を返す関数

    合計や番号で選んだ値のように, 座標を使わない部分は, その中を調べない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    tree: ast.expr
        使う値の式
    lost: list[str]
        座標の名前と, 座標から計算する名前
    count: int
        軸の数

    Returns
    ----------
    part: Optional[ast.expr]
        式の部分 (左のものから探す. 無ければ None)
    text: str
        画面の書き方. 1 件に配列がいくつもあれば, 初めの 1 つを選ぶ
    sizes: list
        形 1 つ分の大きさ
    """
    shapes = Shapes(checker.reading, checker.data, OUTSIDE)
    for part in free_parts(tree, lost):
        whole = shapes.tree(part) or []
        sizes = whole[-count:]
        if len(whole) < count or not all(
            isinstance(size, int) and size > 1 for size in sizes
        ):
            continue
        text = written(part)
        front = whole[:-count]
        if len(front) == 2 and front[1] not in (1, None):
            text = f"{text if is_unit(part) else f'({text})'}[:, 0]"
        if len(front) < 3:
            return part, text, sizes

    return None, "", []


def free_parts(tree: ast.AST, lost: list[str]) -> list[ast.expr]:
    """
    座標の名前を使わない部分を, なるべく大きく取り出す関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木
    lost: list[str]
        座標の名前と, 座標から計算する名前

    Returns
    ----------
    parts: list[ast.expr]
        式の部分 (左から並ぶ. 比べる式は, 両側に分ける)
    """
    if isinstance(tree, ast.expr) and not isinstance(tree, ast.Compare) and (
        not {*formula_names(tree)} & {*lost}
    ):
        return [tree]
    parts = [part for node in ast.iter_child_nodes(tree)
             for part in free_parts(node, lost)]

    return parts


def is_unit(part: ast.expr) -> bool:
    """
    括弧で囲まずに, 後ろに [:, 0] を付けられる部分かを返す関数

    Parameters
    ----------
    part: ast.expr
        式の部分

    Returns
    ----------
    unit: bool
        名前, 呼び出し, 一部を選んだ値なら True
    """
    unit = isinstance(part, (ast.Name, ast.Call, ast.Subscript))

    return unit


def axis_rows(
    sizes: list[int], lost: list[str], form: Form
) -> tuple[str, str]:
    """
    マスの番号を座標の名前で使えるようにする行を返す関数

    輪郭は画像と同じ向きに描くので, y は下の行から数える

    Parameters
    ----------
    sizes: list[int]
        配列の大きさ
    lost: list[str]
        決めていない名前
    form: Form
        受け取る形

    Returns
    ----------
    rows: str
        「 」で囲んだ行の並び
    meaning: str
        番号の数え方
    """
    axes = form.axes.split(", ")
    rows = []
    for name in lost:
        axis = axes.index(name)
        axis = len(axes) - 1 - axis if form is FLAT else axis
        shape = ["1"] * len(sizes)
        shape[axis] = str(sizes[axis])
        row = f"reshape(arange({sizes[axis]}), {', '.join(shape)})"
        if form is FLAT and name == "y":
            row = f"{sizes[axis] - 1} - {row}"
        rows.append(f"「{name} = {row}」")
    meaning = "マスの番号" if form is not FLAT else "、".join(
        "左" if name == "x" else "下" for name in lost
    ) + "から数えたマスの番号"

    return "と".join(rows), meaning


def level_text(checker: Checker, tree: ast.expr, part: ast.expr) -> str:
    """
    配列だけの式にしたときの, 比べる記号と数を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    tree: ast.expr
        書いた式
    part: ast.expr
        配列になる部分

    Returns
    ----------
    text: str
        例: >= 0.5 (書いた数が, 求める値の範囲の外なら範囲の真ん中)
    """
    item = checker.reading.unknowns.get(written(part), {})
    ends = [item.get(end) for end in ("low", "high")]
    known = all(isinstance(end, (int, float)) for end in ends)
    middle = sum(ends) / 2 if known else MIDDLE
    relation = relation_of(tree)
    if relation is None:
        return f">= {middle:g}"
    left, right = tree.left, tree.comparators[0]
    if any(node is part for node in ast.walk(right)):
        left, right, relation = right, left, TURNED[relation]
    try:
        level = float(ast.literal_eval(right))
    except ValueError:
        # 数でないもの (ほかの量など) と比べた式
        level = middle
    if known and not ends[0] < level < ends[1]:
        level = middle
    text = f"{relation} {level:g}".replace("==", "=")

    return text
