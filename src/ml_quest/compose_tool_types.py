# 役割「式で組み立てる」の, PyTorch と NumPy の式に付く, 数の型と置き場所を決める書き
# 方 (x.float(), zeros(3, device=x.device)) を外し, 割る数の違う標準偏差と分散を, 同
# じ値になる書き方に直す部分. 軸の渡し方 (axis= と dim=) から道具が分かるので, ほかの
# 書き間違いより先に直す
import ast
import functools
from typing import TYPE_CHECKING, Iterator, Mapping

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_chosen import bracketed
from ml_quest.compose_masks import is_condition
from ml_quest.compose_same_calls import (
    ARRAYS, TENSORS, bound, called, constant, folded, repeated_value, respelled
)
from ml_quest.compose_unclear import WHOLE as NUMBERING, row_tree

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 値を変えない, 後に付ける関数. 引数の無いものと, 型か置き場所か相手の値を渡すもの
KEEPING = ("clone", "contiguous", "cpu", "cuda", "numpy", "requires_grad_",
           "float", "double", "half")
CASTING = ("to", "type", "astype", "type_as", "cuda")
WHOLE = ("long", "int")

# 数の型の名前. 例: torch.float32, np.int64. uint8 にすると, 負の数が 255 などに替わ
# るので読まない
FLOATS = ("float", "double", "half", "float16", "float32", "float64",
          "bfloat16")
WHOLES = ("int", "long", "int8", "int16", "int32", "int64")

# 値を変えずに外せる引数と, 初めから整数を並べる関数
PLACING = ("device", "requires_grad", "pin_memory", "non_blocking", "copy",
           "memory_format", "layout", "generator")
COUNTING = ("arange", "randint", "zeros", "ones", "eye", "tensor", "array",
            "asarray", "full", "zeros_like", "ones_like")

# 標準偏差と分散. 式の std と var は, 個数 - 1 で割る. 個数で割るときの書き方
SPREADS = {"std": "sqrt(mean(({x} - mean({x}{kept}))^2{given}))",
           "var": "mean(({x} - mean({x}{kept}))^2{given})"}


def spelled_types(checker: "Checker", text: str) -> str:
    """
    数の型と置き場所を決める書き方を外し, 標準偏差と分散を式の書き方に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: (x > 0).float().mean(), x.std(dim=1, unbiased=False)

    Returns
    ----------
    spelled: str
        直した式. 例: int(x > 0).mean(), sqrt(mean((x - mean(x, dim=1,
        keepdim=True))^2, dim=1)) (直す所が無ければ元の式)
    """
    spelled = respelled(text, functools.partial(rewritten_types, checker))

    return spelled


def rewritten_types(
    checker: "Checker", source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    数の型と置き場所を決める所と, 標準偏差と分散を, 内側から順に返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    tree: ast.AST
        その構文木

    Yields
    ----------
    node: ast.expr
        直す所
    fixed: str
        同じ値になる書き方
    """
    for node in reversed(list(ast.walk(tree))):
        if not isinstance(node, ast.Call):
            continue
        name, package, given = called(checker, node)
        if not name or name in (*checker.names, *checker.models):
            continue
        fixed = unplaced_text(source, node, name)
        if not fixed and package == ".":
            fixed = cast_text(checker, source, name, given, node.keywords)
        if not fixed and name in SPREADS:
            fixed = spread_text(checker, source, name, package, given, {
                item.arg or "": item.value for item in node.keywords
            })
        if fixed:
            yield node, fixed


def unplaced_text(source: str, node: ast.Call, name: str) -> str:
    """
    device= のように値を変えない引数を外した, 呼び出しの書き方を返す関数

    Parameters
    ----------
    source: str
        式
    node: ast.Call
        呼び出し. 例: torch.zeros(8, 3, device=x.device)
    name: str
        関数の名前

    Returns
    ----------
    fixed: str
        書き方. 例: torch.zeros(8, 3) (外す引数が無ければ空)
    """
    # 書いた数が小数なら, 整数の型にすると端数が落ちる
    whole = name in COUNTING and not any(
        isinstance(part, ast.Constant) and isinstance(part.value, float)
        for part in ast.walk(node)
    )
    kept = [item for item in node.keywords if item.arg not in PLACING and not (
        item.arg == "dtype" and (
            type_kind(item.value) == "float"
            or type_kind(item.value) == "whole" and whole
        )
    )]
    if len(kept) == len(node.keywords):
        return ""
    parts = [ast.get_source_segment(source, item) or "" for item in node.args]
    parts += [f"{item.arg}={ast.get_source_segment(source, item.value)}"
              for item in kept]
    fixed = (f"{ast.get_source_segment(source, node.func)}"
             f"({', '.join(parts)})")

    return fixed


def type_kind(node: ast.expr) -> str:
    """
    型か置き場所を渡す引数の, 種類を返す関数

    Parameters
    ----------
    node: ast.expr
        引数. 例: torch.float32, "cuda", x.device

    Returns
    ----------
    kind: str
        float (小数の型), whole (整数の型), bool (条件の型), place (置き場所) のど
        れか (分からなければ空)
    """
    word = node.attr if isinstance(node, ast.Attribute) else (
        node.id if isinstance(node, ast.Name) else str(constant(node))
    )
    kind = (
        "float" if word in (*FLOATS, "dtype") else
        "whole" if word in WHOLES else
        "bool" if word in ("bool", "bool_") else
        "place" if word.split(":")[0] in ("device", "cpu", "cuda", "mps")
        else ""
    )

    return kind


def cast_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    options: list[ast.keyword]
) -> str:
    """
    値の後に付けた, 型か置き場所を変える関数の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前. 例: float, to
    given: list[ast.expr]
        値と, 渡した引数
    options: list[ast.keyword]
        名前を付けて渡した引数

    Returns
    ----------
    fixed: str
        書き方. 小数にするなら値のまま, 整数にするなら int(x) (型を変える関数でな
        いか, 型が分からなければ空)
    """
    value, *rest = given
    kinds = {
        value_kind(checker, item.value)
        if isinstance(item, ast.Attribute) and item.attr == "dtype"
        else type_kind(item) for item in rest
    }
    if len(rest) == 1 and (name == "type_as" or name == "to" and (
        isinstance(rest[0], ast.Name) and rest[0].id in checker.names
    )):
        kinds = {value_kind(checker, rest[0])}
    elif not rest:
        kinds = {"float"} if name in KEEPING else {"whole"} if (
            name in WHOLE
        ) else {"bool"} if name == "bool" else set()
    elif name not in CASTING:
        return ""
    if options or not kinds or "" in kinds:
        return ""
    shown, asked = bracketed(source, value), is_condition(checker, value)
    same = name in ("clone", "contiguous", "cpu", "cuda", "numpy") or (
        kinds == {"place"}
    )
    if same or "bool" in kinds and asked:
        fixed = shown
    elif "bool" in kinds:
        fixed = f"({shown} != 0)"
    elif asked or "whole" in kinds:
        # 条件は, 0 か 1 の数にしてから計算に使う
        fixed = f"int({ast.get_source_segment(source, value)})"
    else:
        fixed = shown

    return fixed


def value_kind(checker: "Checker", node: ast.expr) -> str:
    """
    型を合わせる相手の値の, 数の型を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        値. 例: x > 0, argmax(x, dim=1), 種類

    Returns
    ----------
    kind: str
        条件なら bool, 番号を返す関数の値か種類の番号の列なら whole, ほかは float
        (途中の量の名前なら, その式を見る. その式をまだ直していなければ空)
    """
    seen: set[str] = set()
    while isinstance(node, ast.Name) and node.id not in seen:
        seen.add(node.id)
        node = row_tree(checker, node.id) or node
    # 入れたデータと計算した値は, 学習では全て小数
    reading = checker.reading
    kind = (
        "" if isinstance(node, ast.Name)
        and node.id in (*reading.values, *reading.broken) else
        "bool" if is_condition(checker, node) else
        "whole" if isinstance(node, ast.Call)
        and called(checker, node)[0] in (*NUMBERING, *WHOLE)
        or isinstance(node, ast.Name)
        and "kinds" in checker.traits.get(node.id, {}) else "float"
    )

    return kind


def spread_text(
    checker: "Checker", source: str, name: str, package: str,
    given: list[ast.expr], options: Mapping[str, ast.expr]
) -> str:
    """
    標準偏差か分散の, 同じ値になる書き方を返す関数

    PyTorch は 個数 - 1 で, NumPy は個数で割る. x.std(1) と x.std(axis=1) は, どち
    らの書き方かが決まらないので読まない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        std か var
    package: str
        道具の名前 (値の後に付けたら .)
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    fixed: str
        書き方 (割る数か軸が決まらなければ空)
    """
    tensor = package in TENSORS or package == "." and bool(
        {"dim", "keepdim", "unbiased", "correction"} & {*options}
    )
    array = package in ARRAYS or package == "." and "ddof" in options
    if tensor == array or package == "." and len(given) > 1:
        return ""
    # 順に渡す 3 つ目は, PyTorch では 個数 - 1 で割るか, NumPy では数の型
    if array and len(given) > 2:
        return ""
    values = bound("x, dim=, less=, keepdim=", given, {
        {"axis": "dim", "keepdims": "keepdim", "unbiased": "less",
         "correction": "less", "ddof": "less"}.get(key, key): value
        for key, value in options.items()
    })
    if values is None:
        return ""
    less, axis = values.pop("less"), values["dim"]
    count = constant(less) if less is not None else int(tensor)
    listed = axis.elts if isinstance(axis, (ast.List, ast.Tuple)) else (
        [] if axis is None else [axis]
    )
    if count not in (0, 1) or None in [numbered(item) for item in listed]:
        return ""
    if count:
        return folded(source, name, values)
    way = SPREADS[name]
    if repeated_value(checker, way, values) is not None:
        return ""
    kept = "" if axis is None else (
        f", dim={ast.get_source_segment(source, axis)}"
    )
    keeping = values["keepdim"]
    given = kept if keeping is None else (
        f"{kept}, keepdim={ast.get_source_segment(source, keeping)}"
    )
    fixed = way.format(
        x=bracketed(source, values["x"]), given=given,
        kept=kept and f"{kept}, keepdim=True"
    )

    return fixed
