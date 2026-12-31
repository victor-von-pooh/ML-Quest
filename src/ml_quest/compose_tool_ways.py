# 役割「式で組み立てる」の, NumPy と PyTorch の関数のうち, 渡した引数で計算が変わるも
# の (F.normalize の長さの下限, loss のまとめ方, torch.norm の p) を, 同じ値になる式
# に直す部分. 書いていない引数は, 道具の既定の値で読む
import ast
from typing import TYPE_CHECKING, Iterator, Mapping, Optional

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_chosen import bracketed
from ml_quest.compose_masks import is_condition
from ml_quest.compose_same_calls import (
    ASKING, FOLDS, TENSORS, bound, called, constant, folded, repeated_value
)
from ml_quest.compose_sized import CountedShapes, likely_sizes

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

Values = Mapping[str, Optional[ast.expr]]

# 下限より小さい分散は下限に替えるが, 勾配は元の分散にそのまま渡す書き方. PyTorch の
# gaussian_nll_loss と同じ
FLOORED = "(max(stop({z}), {eps}) + ({z} - stop({z})))"

# 関数の名前から, 引数の名前と, 同じ値になる書き方. 書いていない引数は = の後の値で読
# む
TOOL_WAYS = {
    "normalize": (
        "x, p=2, dim=1, eps=1e-12",
        "({x} / max(norm({x}, dim={dim}, keepdim=True), {eps}))"
    ),
    "cosine_similarity": (
        "x, y, dim=1, eps=1e-8",
        "(sum({x} * {y}, dim={dim}) / (max(norm({x}, dim={dim}), {eps}) * "
        "max(norm({y}, dim={dim}), {eps})))"
    ),
    "pairwise_distance": (
        "x, y, p=2, eps=1e-6", "norm({x} - {y} + {eps}, dim=-1)"
    ),
    "triplet_margin_loss": (
        "x, y, z, margin=1, p=2, eps=1e-6, reduction='mean'",
        "mean(relu(norm({x} - {y} + {eps}, dim=-1) - "
        "norm({x} - {z} + {eps}, dim=-1) + {margin}))"
    ),
    "gaussian_nll_loss": (
        "x, y, z, full=False, eps=1e-6, reduction='mean'",
        f"(mean(log({FLOORED}) + ({{x}} - {{y}})^2 / {FLOORED}) / 2)"
    )
}

# 平均する前の, 値ごとの loss
EACH_LOSS = {
    "mse_loss": "({x} - {y})^2", "l1_loss": "abs({x} - {y})",
    "binary_cross_entropy_with_logits": "(softplus({x}) - {x} * {y})"
}

# 条件を組み合わせる関数と, 同じ値になる計算 (条件の値は 0 か 1)
JOINED = {"logical_and": "({} * {})", "logical_or": "max({}, {})",
          "logical_not": "(1 - {})"}

# 軸を 1 つずつまとめても同じ値になる関数と, 2 つ目の軸からまとめる関数
NESTED = {**{name: name for name in (
    "sum", "mean", "prod", "max", "min", "logsumexp"
)}, **FOLDS, "count": "sum", "count_nonzero": "sum"}

# 長さ (ノルム) を求める関数. 2 つ目の引数は, ベクトルの長さの次数
LENGTHS = ("norm", "vector_norm")


def rewritten_tools(
    checker: "Checker", looped: bool, source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    引数で計算が変わる呼び出しを, 内側から順に返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    looped: bool
        繰り返しの中で計算することがある式か
    source: str
        式
    tree: ast.AST
        その構文木

    Yields
    ----------
    node: ast.expr
        呼び出し
    fixed: str
        同じ値になる書き方
    """
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.BinOp):
            fixed = floored_text(source, node)
            if fixed:
                yield node, fixed
        if not isinstance(node, ast.Call):
            continue
        name, package, given = called(checker, node)
        if not name or name in (*checker.names, *checker.models):
            continue
        options = {item.arg or "": item.value for item in node.keywords}
        tooled = package in TENSORS
        nested = nested_text(checker, source, name, given, options)
        if nested:
            fixed = nested
        elif name in TOOL_WAYS and (tooled or "dim" in options):
            fixed = tool_text(checker, source, name, given, options, looped)
        elif name in EACH_LOSS and "reduction" in options:
            fixed = each_text(checker, source, name, given, options)
        elif name in LENGTHS:
            fixed = length_text(source, package, given, options)
        elif name in JOINED:
            fixed = joined_text(checker, source, name, given)
        elif name in ASKING and package and given and not isinstance(
            given[0], ast.Compare
        ) and is_condition(checker, given[0]):
            values = bound("x, dim=, keepdim=", given, {
                {"axis": "dim", "keepdims": "keepdim"}.get(key, key): value
                for key, value in options.items()
            })
            fixed = folded(source, FOLDS[name], values) if values else ""
        elif name in ("masked_fill", "where") and len(given) == 3 and (
            not options
        ):
            fixed = filled_text(source, name, package, given)
        elif name in ("nll_loss", "kl_div", "binary_cross_entropy"):
            fixed = paired_text(checker, source, name, given, options, looped)
        else:
            fixed = ""
        if fixed:
            yield node, fixed


def tool_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    options: Mapping[str, ast.expr], looped: bool
) -> str:
    """
    表にある関数の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方 (引数が合わないか, 長さの次数が 2 でないか, 乱数やモデルの値を 2 度
        計算することになれば空)
    """
    names, way = TOOL_WAYS[name]
    values = bound(names, given, {
        {"axis": "dim"}.get(key, key): value for key, value in options.items()
    })
    if values is None or (
        values.get("p") is not None and constant(values["p"]) != 2
        or values.get("full") is not None
        or values.get("dim") is not None and numbered(values["dim"]) is None
        or repeated_value(checker, way, values) is not None
    ):
        return ""
    usual = dict(item.strip().partition("=")[::2] for item in names.split(","))
    texts = {key: usual[key] if value is None else bracketed(source, value)
             for key, value in values.items()}
    axis = 1 if values.get("dim") is None else numbered(values["dim"])
    if name == "cosine_similarity" and not is_even(
        checker, [texts["x"], texts["y"]], axis or 0, looped
    ):
        # PyTorch は, 2 つを同じ大きさに広げてから長さを測る
        first, second = texts["x"], texts["y"]
        texts |= {"x": f"({first} + 0 * {second})",
                  "y": f"({second} + 0 * {first})"}
    fixed = way.format(**texts)

    return fixed


def is_even(
    checker: "Checker", texts: list[str], axis: int, looped: bool
) -> bool:
    """
    向きを比べる 2 つの値の長さが, 比べる軸で同じと分かるかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    texts: list[str]
        2 つの値の式
    axis: int
        比べる軸の番号
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    even: bool
        同じと分かるなら True (ほかの軸だけで広がる P[:, None] と P[None] を含む)
    """
    found = [likely_sizes(checker, text, looped) for text in texts]
    if any(len(sizes) != 1 for sizes in found):
        return False
    first, second = (sizes[0] for sizes in found)
    even = len(first) == len(second) and -len(first) <= axis < len(first) and (
        first[axis] is not None and first[axis] == second[axis]
    )

    return even


def floored_text(source: str, node: ast.BinOp) -> str:
    """
    切り捨てる割り算の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    source: str
        式
    node: ast.BinOp
        計算. 例: x // 2, 6 // 2

    Returns
    ----------
    fixed: str
        書き方. 例: floor(x / 2), 3 (ほかの計算か, 値の大きさを先に数に直すときは
        空)
    """
    if not isinstance(node.op, ast.FloorDiv):
        return ""
    first, second = numbered(node.left), numbered(node.right)
    if first is not None and second:
        return str(first // second)
    sized = any(
        isinstance(item, ast.Attribute) and item.attr in ("shape", "size")
        or isinstance(item, ast.Name) and item.id == "len"
        for item in ast.walk(node)
    )
    fixed = "" if sized else (
        f"floor({bracketed(source, node.left)} / "
        f"{bracketed(source, node.right)})"
    )

    return fixed


def nested_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    options: Mapping[str, ast.expr]
) -> str:
    """
    2 つ以上の軸を一度にまとめる呼び出しを, 1 つずつまとめる書き方にする関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前. 例: sum
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値. 例: dim=(1, 2)

    Returns
    ----------
    fixed: str
        書き方. 例: sum(sum(x, dim=2), dim=1) (軸を並べて書いていないか, 1 つずつ
        まとめると値の変わる関数なら空)
    """
    values = bound("x, dim, keepdim=", given, {
        {"axis": "dim", "keepdims": "keepdim"}.get(key, key): value
        for key, value in options.items()
    }) if name in NESTED else None
    if values is None or not isinstance(
        values["dim"], (ast.List, ast.Tuple)
    ) or name in ASKING and not is_condition(checker, values["x"]):
        return ""
    fixed = folded_axes(
        ast.get_source_segment(source, given[0]) or "",
        [FOLDS.get(name, name), NESTED[name]],
        [numbered(item) for item in values["dim"].elts],
        "" if values["keepdim"] is None else (
            f", keepdim={ast.get_source_segment(source, values['keepdim'])}"
        )
    )

    return fixed


def folded_axes(
    text: str, names: list[str], axes: list[Optional[int]], kept: str
) -> str:
    """
    2 つ以上の軸を, 1 つずつまとめる書き方を返す関数

    Parameters
    ----------
    text: str
        まとめる値の式
    names: list[str]
        初めの軸と, 残りの軸をまとめる関数の名前
    axes: list[Optional[int]]
        軸の番号
    kept: str
        軸を残す書き方. 例: , keepdim=True (残さなければ空)

    Returns
    ----------
    fixed: str
        書き方. 例: sum(sum(x, dim=2), dim=1) (軸の番号が分からないか, 前と後ろか
        ら数えた番号が混ざっていれば空)
    """
    places = [place for place in axes if place is not None]
    if len({*places}) != len(axes) or (
        len({place >= 0 for place in places}) != 1
    ):
        return ""

    # 残りの軸の番号がずれない順. 前から数えた番号は大きい方から, 後ろから数えた番
    # 号は小さい方からまとめる
    fixed = text
    for past, place in enumerate(sorted(places, reverse=places[0] >= 0)):
        fixed = f"{names[min(past, 1)]}({fixed}, dim={place}{kept})"

    return fixed


def each_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    options: Mapping[str, ast.expr]
) -> str:
    """
    合計する loss と, 平均しない loss の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前. 例: mse_loss
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    fixed: str
        書き方. 例: sum((x - y)^2) (引数が合わなければ空)
    """
    rest = {key: value for key, value in options.items()
            if key != "reduction"}
    values = bound("x, y", given, rest)
    way = {"sum": "sum({})", "none": "({})"}.get(
        str(constant(options["reduction"])), ""
    ).format(EACH_LOSS[name])
    if values is None or not way or (
        repeated_value(checker, way, values) is not None
    ):
        return ""
    fixed = way.format(**{key: bracketed(source, value)
                          for key, value in values.items()})

    return fixed


def length_text(
    source: str, package: str, given: list[ast.expr],
    options: Mapping[str, ast.expr]
) -> str:
    """
    長さ (ノルム) の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    source: str
        式
    package: str
        道具の名前 (値の後に付けたら .). torch.linalg. は先に外してあるので, 空な
        ら, 次数と軸の両方を書いた所だけを読む
    given: list[ast.expr]
        順に渡した値. PyTorch と NumPy では, 2 つ目は軸でなく次数
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    fixed: str
        書き方. 例: norm(x, dim=1), sum(abs(x), dim=1) (次数か軸が決まらなければ
        空)
    """
    values = bound("x, p=, dim=, keepdim=", given, {
        {"axis": "dim", "keepdims": "keepdim", "ord": "p"}.get(key, key): value
        for key, value in options.items()
    })
    if values is None or not package and None in (values["p"], values["dim"]):
        return ""
    axis, power = values["dim"], values["p"]
    listed = axis.elts if isinstance(axis, (ast.List, ast.Tuple)) else (
        [] if axis is None else [axis]
    )
    axes = [numbered(item) for item in listed]
    order = constant(power)
    usual = power is None or order == "fro" or order == 2 and len(axes) == 1
    if None in axes or not usual and (
        len(axes) != 1 or order != 1 and not is_endless(power)
    ):
        return ""
    keeping = values["keepdim"]
    kept = "" if keeping is None else (
        f", keepdim={ast.get_source_segment(source, keeping)}"
    )
    text = ast.get_source_segment(source, given[0]) or ""
    name = "norm" if usual else "max" if is_endless(power) else "sum"
    fixed = folded_axes(
        text if usual else f"abs({text})", [name, name], axes, kept
    ) if axes else f"norm({text})"

    return fixed


def is_endless(node: Optional[ast.expr]) -> bool:
    """
    無限大を表す書き方かを返す関数

    Parameters
    ----------
    node: Optional[ast.expr]
        値. 例: float("inf"), np.inf

    Returns
    ----------
    endless: bool
        無限大なら True
    """
    endless = isinstance(node, ast.Attribute) and node.attr == "inf" or (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "float" and len(node.args) == 1
        and constant(node.args[0]) == "inf"
    )

    return endless


def joined_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr]
) -> str:
    """
    条件を組み合わせる関数の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前. 例: logical_and
    given: list[ast.expr]
        渡した条件 (数なら, 0 でないこと)

    Returns
    ----------
    fixed: str
        書き方. 例: ((x > 0) * (x < 1)) (値の数が合わなければ空)
    """
    texts = [
        bracketed(source, item) if is_condition(checker, item) else
        f"(1 - ({ast.get_source_segment(source, item)} == 0))"
        for item in given
    ]
    way = JOINED[name]
    fixed = way.format(*texts) if len(texts) == way.count("{}") else ""

    return fixed


def filled_text(
    source: str, name: str, package: str, given: list[ast.expr]
) -> str:
    """
    条件の成り立つ所を替える関数の書き方を返す関数

    Parameters
    ----------
    source: str
        式
    name: str
        masked_fill か where
    package: str
        道具の名前 (値の後に付けたら .)
    given: list[ast.expr]
        渡した値. x.masked_fill(条件, 値) と x.where(条件, 値) では x が初め

    Returns
    ----------
    fixed: str
        書き方. 例: where(x > 0, 0, x) (x の後に付けていない where なら空)
    """
    value, asked, other = [ast.get_source_segment(source, item) or ""
                           for item in given]
    fixed = f"where({asked}, {other}, {value})" if name == "masked_fill" else (
        f"where({asked}, {value}, {other})" if package == "." else ""
    )

    return fixed


def paired_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    options: Mapping[str, ast.expr], looped: bool
) -> str:
    """
    確率か log の確率を渡す loss の, 同じ値になる書き方を返す関数

    式の ce, bce, kl は softmax や sigmoid に通す前の値を受け取る. 通した所まで含め
    て書いてあれば, 通す前の値を渡す書き方にする. 確率だけを渡した loss は, log(0)
    で勾配が計算できなくなることがあるので読まない

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    name: str
        関数の名前
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方. 例: ce(z, i), bce(z, y), kl(t, s) (通す前の値が分からなければ空)
    """
    reduction = constant(options.get("reduction"))
    if len(given) != 2 or set(options) - {"reduction"}:
        return ""
    wanted = {"nll_loss": ("log_softmax", ""), "kl_div": (
        "log_softmax", "softmax"
    ), "binary_cross_entropy": ("sigmoid", "")}[name]
    inner = [opened_call(checker, source, item, made, looped)
             for item, made in zip(given, wanted)]
    if "" in inner or reduction != ("batchmean" if name == "kl_div" else None):
        return ""
    fixed = {"nll_loss": "ce({}, {})", "kl_div": "kl({1}, {0})",
             "binary_cross_entropy": "bce({}, {})"}[name].format(*inner)

    return fixed


def opened_call(
    checker: "Checker", source: str, node: ast.expr, wanted: str,
    looped: bool
) -> str:
    """
    softmax などに通した値の, 通す前の式を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.expr
        渡した値. 例: log_softmax(z, dim=1)
    wanted: str
        通した関数の名前 (空なら, 値をそのまま返す)
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    inner: str
        通す前の式 (その関数に通していないか, 件ごとに 1 列に並ぶ値の, 終わりの軸
        に沿った計算でなければ空)
    """
    if not wanted:
        return ast.get_source_segment(source, node) or ""
    name, _, given = called(checker, node) if isinstance(
        node, ast.Call
    ) else ("", "", [])
    if name != wanted or not given:
        return ""
    inner = ast.get_source_segment(source, given[0]) or ""
    if wanted == "sigmoid":
        return inner
    axis = [*given[1:], *(item.value for item in node.keywords)]
    sizes = likely_sizes(checker, inner, looped)
    flat = len(sizes) == 1 and len(sizes[0]) == 2 and (
        sizes[0][0] == CountedShapes.rows
    )

    return inner if flat and len(axis) == 1 and (
        numbered(axis[0]) in (1, -1)
    ) else ""
