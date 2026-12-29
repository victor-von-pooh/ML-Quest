"""
式で組み立てる課題で, 確認に使う値のうち, 守る条件の守り具合だけを測るものを見
分ける

「破った量: max(max(abs(到着[終点] - 到着[始点]) - 分, 0))」のように, 条件をどれ
だけ破ったかを測る値は, 条件を守れば必ず 0 になる. 小さくなっても, 答えが良くな
ったとは言えない. 条件を守れたかは別に伝えるので, 結論では良くなった値に数えない.
ここでは見分けるだけにする. 伝える文は ml_quest.composed が持つ

式を読むだけで, 値は計算しない. 書き方が違うだけの同じ式を全て見分けることはでき
ないので, 見分けられなかった値は, 今までどおり比べる値として伝わる
"""

import ast
from itertools import product
from typing import Any, Iterable, Mapping

from ml_quest.formula_syntax import (
    constant_number, normal_name, parse_formula, relation_of
)

# 全てが 0 のときだけ 0 になる, 0 以上の値のまとめ方
FOLDS = ("max", "mean", "sum", "norm", "sqrt")

# 途中の量の名前を, その式に置き換える大きさの上限 (構文木の節の数) と, 1 つの式
# から分ける形の数の上限. 超えたものは, 置き換えたり分けたりせずに名前のまま比べる
MAX_FILLED = 200
MAX_FORMS = 16

# 定数だけの項の名前
ALONE = ""

# 項ごとの倍率 (「2 * a - b + 3」なら a が 2, b が -1, 定数が 3)
Form = dict[str, float]


class Filler(ast.NodeTransformer):
    """
    途中の量の名前を, その式に置き換えるもの
    """

    def __init__(self, values: Mapping[str, ast.expr]) -> None:
        """
        置き換える式を受け取る関数

        Parameters
        ----------
        values: Mapping[str, ast.expr]
            途中の量の名前から式

        Returns
        ----------
        None
        """
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """
        名前を式に置き換える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        filled: ast.expr
            式 (途中の量でなければ名前のまま)
        """
        filled = self.values.get(node.id, node)

        return filled


def kept_rows(config: Any) -> list[dict[str, Any]]:
    """
    守る条件の守り具合だけを測る値を選ぶ関数

    Parameters
    ----------
    config: Any
        実験の設定

    Returns
    ----------
    rows: list[dict[str, Any]]
        値の名前 (name) の行. 無ければ空

    Raises
    ----------
    ValueError
        式を読めない場合
    """
    compose = config.get("compose") if isinstance(config, dict) else None
    parts = compose if isinstance(compose, dict) else {}
    models = [str(name) for name in parts.get("models") or {}]
    values: dict[str, ast.expr] = {}
    for name, text in (parts.get("values") or {}).items():
        tree = filled_tree(text, models, values)
        if sum(1 for _ in ast.walk(tree)) <= MAX_FILLED:
            values[normal_name(name)] = tree
    limits = limit_forms(
        filled_tree(item["formula"], models, values)
        for item in (parts.get("terms") or {}).values()
    )
    rows = [
        {"name": str(name)}
        for name, item in (parts.get("measures") or {}).items()
        if limits and is_kept(
            filled_tree(item["formula"], models, values), limits
        )
    ]

    return rows


def filled_tree(
    text: Any, models: Iterable[str], values: Mapping[str, ast.expr]
) -> ast.expr:
    """
    式を読み, 途中の量の名前を, その式に置き換える関数

    Parameters
    ----------
    text: Any
        式
    models: Iterable[str]
        学習するモデルの名前
    values: Mapping[str, ast.expr]
        途中の量の名前から式

    Returns
    ----------
    tree: ast.expr
        構文木
    """
    tree = Filler(values).visit(parse_formula(str(text), models, True))

    return tree


def limit_forms(trees: Iterable[ast.expr]) -> set[tuple]:
    """
    守る条件を, 「0 以下」の形にそろえる関数

    等しくする条件は, 両側からの 2 つの条件とみなす

    Parameters
    ----------
    trees: Iterable[ast.expr]
        小さくする式と守る条件

    Returns
    ----------
    limits: set[tuple]
        0 以下にする式の形
    """
    limits = set()
    for tree in trees:
        relation = relation_of(tree)
        if relation is None:
            continue
        gap = ast.BinOp(tree.left, ast.Sub(), tree.comparators[0])
        for scale in {"<=": (1,), ">=": (-1,)}.get(relation, (1, -1)):
            limits |= {shape_of(form) for form in forms_of(gap, scale)}

    return limits


def is_kept(tree: ast.expr, limits: set[tuple]) -> bool:
    """
    条件を全て守れば必ず 0 になり, 破ると 0 より大きくなる式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        測る値の式
    limits: set[tuple]
        守る条件の, 0 以下にする式の形

    Returns
    ----------
    kept: bool
        条件の守り具合だけを測る式なら True
    """
    # 0 か, 正負の両方の形があれば, 最も大きいものは 0 より小さくならない
    shapes = {shape_of(form) for form in forms_of(tree, 1)}
    turned = {tuple((name, -scale) for name, scale in shape)
              for shape in shapes}
    if shapes - {()} and shapes - {()} <= limits and (
        () in shapes or shapes == turned
    ):
        return True
    if isinstance(tree, ast.BinOp):
        left, right = tree.left, tree.right
        if isinstance(tree.op, ast.Add):
            return is_kept(left, limits) and is_kept(right, limits)
        number = constant_number(right)
        if isinstance(tree.op, ast.Pow):
            return is_kept(left, limits) or (
                number is not None and number > 0 and number % 2 == 0
                and is_kept(size_of(left), limits)
            )
        if isinstance(tree.op, ast.Div):
            return number is not None and number > 0 and is_kept(left, limits)
        number = constant_number(left)

        return isinstance(tree.op, ast.Mult) and number is not None \
            and number > 0 and is_kept(right, limits)
    called = called_name(tree)
    if called == "mse":
        gap = ast.BinOp(tree.args[0], ast.Sub(), tree.args[1])

        return is_kept(size_of(gap), limits)
    inner = tree.args if called in FOLDS else []
    kept = bool(inner) and all(
        is_kept(item, limits)
        or (called == "norm" and is_kept(size_of(item), limits))
        for item in inner
    )

    return kept


def size_of(tree: ast.expr) -> ast.expr:
    """
    式の絶対値の構文木を返す関数

    Parameters
    ----------
    tree: ast.expr
        式

    Returns
    ----------
    size: ast.expr
        abs で囲んだ式
    """
    size = ast.Call(ast.Name("abs", ast.Load()), [tree], [])

    return size


def called_name(tree: ast.expr) -> str:
    """
    関数を呼ぶ式なら, 関数の名前を返す関数

    Parameters
    ----------
    tree: ast.expr
        式

    Returns
    ----------
    name: str
        名前 (関数を呼ぶ式でなければ空)
    """
    name = tree.func.id if isinstance(tree, ast.Call) \
        and isinstance(tree.func, ast.Name) else ""

    return name


def forms_of(tree: ast.expr, scale: float) -> list[Form]:
    """
    式を, 項ごとの倍率に分ける関数. abs と max は, 中の式の場合分けにする

    Parameters
    ----------
    tree: ast.expr
        式
    scale: float
        式に掛ける倍率

    Returns
    ----------
    forms: list[Form]
        分けた形. 式の値は, この中で最も大きいもの
    """
    called, number = called_name(tree), constant_number(tree)
    if number is not None:
        return [{ALONE: scale * number} if number else {}]
    if called == "stop":
        return forms_of(tree.args[0], scale)
    if isinstance(tree, ast.UnaryOp):
        sign = -1 if isinstance(tree.op, ast.USub) else 1

        return forms_of(tree.operand, sign * scale)
    if isinstance(tree, ast.BinOp):
        if isinstance(tree.op, (ast.Add, ast.Sub)):
            sign = -1 if isinstance(tree.op, ast.Sub) else 1
            pairs = list(product(forms_of(tree.left, scale),
                                 forms_of(tree.right, sign * scale)))
            if len(pairs) <= MAX_FORMS:
                return [added(left, right) for left, right in pairs]
        elif isinstance(tree.op, (ast.Mult, ast.Div)):
            return product_forms(tree, scale)
    elif scale > 0 and (called in ("abs", "relu") or (
        called == "max" and len(tree.args) > 1 and not tree.keywords
    )):
        forms = [form for item in tree.args for form in forms_of(item, scale)]
        if called == "abs":
            forms += forms_of(tree.args[0], -scale)
        elif called == "relu":
            forms.append({})
        if len(forms) <= MAX_FORMS:
            return forms

    return [{ast.unparse(tree): scale}]


def product_forms(tree: ast.BinOp, scale: float) -> list[Form]:
    """
    掛け算と割り算の式を, 数の倍率と, 残りの項に分ける関数

    Parameters
    ----------
    tree: ast.BinOp
        掛け算か割り算の式
    scale: float
        式に掛ける倍率

    Returns
    ----------
    forms: list[Form]
        分けた形
    """
    number = constant_number(tree.right)
    if isinstance(tree.op, ast.Div):
        if number:
            return forms_of(tree.left, scale / number)

        return [{ast.unparse(tree): scale}]

    # 「a * b」と「b * a」を同じ項にする
    factors, rest = [tree.left, tree.right], []
    while factors:
        factor = factors.pop()
        number = constant_number(factor)
        if number is not None:
            scale *= number
        elif isinstance(factor, ast.BinOp) and isinstance(factor.op, ast.Mult):
            factors += [factor.left, factor.right]
        else:
            rest.append(factor)
    if len(rest) == 1:
        return forms_of(rest[0], scale)

    return [{" * ".join(sorted(ast.unparse(item) for item in rest)): scale}]


def added(left: Form, right: Form) -> Form:
    """
    2 つの形を足す関数

    Parameters
    ----------
    left: Form
        項ごとの倍率
    right: Form
        足す項ごとの倍率

    Returns
    ----------
    total: Form
        足した形
    """
    total = {name: left.get(name, 0) + right.get(name, 0)
             for name in {**left, **right}}

    return total


def shape_of(form: Form) -> tuple:
    """
    正の倍率だけが違う形を, 同じものとして比べられるようにする関数

    Parameters
    ----------
    form: Form
        項ごとの倍率

    Returns
    ----------
    shape: tuple
        最も大きい倍率を 1 か -1 にそろえた, 名前の順の項 (0 の形は空)
    """
    most = max((abs(scale) for scale in form.values()), default=0)
    shape = tuple(sorted(
        (name, round(scale / most, 6)) for name, scale in form.items()
        if abs(scale) > 1e-9 * most
    )) if most else ()

    return shape
