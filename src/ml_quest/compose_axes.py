# 役割「式で組み立てる」の, 立体か輪郭を受け取る行で, 決めていない座標の名前
# (x, y, z) を使った式. 座標の名前を書かずに済む式か, 足す行を伝える. 計算はしないの
# で PyTorch を読まない
import ast
import copy
from typing import Optional

from ml_quest.compose_check import Checker, called_names
from ml_quest.compose_lines import FLAT, Form, form_of
from ml_quest.compose_names import size_text
from ml_quest.compose_shapes import OUTSIDE, Shapes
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
    form, reading = form_of(item), checker.reading
    axes = form.axes.split(", ") if form else []
    first = message.split(" ")[0]
    told = f"{first} という名前がありません。"
    if first not in axes or not message.startswith(told):
        return "", ""
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    known = {normal_name(key) for key in checker.names}
    lost = [key for key in axes
            if key in formula_names(tree) and key not in known]
    if {*formula_names(tree)} - known - {*lost}:
        return "", ""
    handed = Handed(checker, axes)
    turned = handed.visit(copy.deepcopy(tree))
    fixed, near = written(turned), "近い名前" in message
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
    part, text, sizes = array_part(checker, tree, lost, form)
    if part is not None:
        rows, meaning = axis_rows(sizes, lost, form)
        message = (
            f"{told}{text} ({size_text(sizes)}) の{form.mark}は、マスの並びのまま"
            f"描きます。{'、'.join(lost)} に{meaning}を使うなら、「式で使うもの」"
            f"に{rows}の行を足してください。{'、'.join(lost)} を使わないなら、"
        )
        return message, f"{text} {level_text(checker, tree, part)}"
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
    checker: Checker, tree: ast.expr, lost: list[str], form: Form
) -> tuple[Optional[ast.expr], str, list]:
    """
    決めていない名前を使わずに, 形の軸の数だけ軸を持つ配列になる部分を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    tree: ast.expr
        使う値の式
    lost: list[str]
        決めていない名前
    form: Form
        受け取る形

    Returns
    ----------
    part: Optional[ast.expr]
        式の部分 (外側のものから探す. 無ければ None)
    text: str
        画面の書き方. 1 件に配列がいくつもあれば, 初めの 1 つを選ぶ
    sizes: list
        形 1 つ分の大きさ
    """
    shapes = Shapes(checker.reading, checker.data, OUTSIDE)
    for part in ast.walk(tree):
        if not isinstance(part, ast.expr) or isinstance(
            part, (ast.Compare, ast.Constant)
        ) or {*formula_names(part)} & {*lost}:
            continue
        whole = shapes.tree(part) or []
        sizes = whole[-form.size:]
        if len(whole) < form.size or not all(
            isinstance(size, int) and size > 1 for size in sizes
        ):
            continue
        text = written(part)
        front = whole[:-form.size]
        if len(front) == 2 and front[1] not in (1, None):
            text = f"{text if is_unit(part) else f'({text})'}[:, 0]"
        if len(front) < 3:
            return part, text, sizes

    return None, "", []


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
