# 役割「式で組み立てる」の, NumPy と PyTorch の関数の呼び出しを, 同じ値になる式の書
# き方に直す部分. asin(x), huber(x, y, delta=5), transpose(x, 1, 2) は, どれも意
# 味が 1 つに決まるので, 書き直してもらわずに読む
import ast
import functools
import itertools
import math
from dataclasses import replace
from typing import (
    TYPE_CHECKING, Callable, Iterator, Mapping, Optional, Union
)

from ml_quest.compose_axis_marks import numbered
from ml_quest.compose_chosen import bracketed
from ml_quest.compose_columns import LINE, text_view
from ml_quest.compose_kinds import spliced
from ml_quest.compose_shapes import OUTSIDE, ROWS, Shapes, Sizes
from ml_quest.formula_syntax import (
    DRAWS, FormulaError, clean_text, parse_formula
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker
    from ml_quest.compose_lines import Reading

# 関数の前に付ける, 道具の名前. 例: np.arcsin, torch.nn.functional.gelu
ARRAYS = ("np", "numpy", "jnp")
TENSORS = ("torch", "F", "nn")
PACKAGES = (*ARRAYS, *TENSORS, "math", "scipy")

# 直して読み直す回数の上限 (1 回に 1 つの呼び出しを直す)
MOST_CALLS = 40

# 関数の名前から, 引数の名前 (省ける引数は = の後に既定の値) と, 同じ値になる書き
# 方. * の後の引数は, 名前を付けて渡したときだけ読む. {x} には, 書いた引数が, 要る
# ときだけ括弧で囲まれて入る
WAYS = {name: (given, way) for names, given, way in (
    # 1 つの値の計算
    ("asin arcsin", "x", "atan2({x}, sqrt(1 - {x}^2))"),
    ("acos arccos", "x", "atan2(sqrt(1 - {x}^2), {x})"),
    ("atan arctan", "x", "atan2({x}, 1)"),
    ("acosh arccosh", "x", "log({x} + sqrt({x}^2 - 1))"),
    ("atanh arctanh", "x", "(log((1 + {x}) / (1 - {x})) / 2)"),
    ("log2", "x", "(log({x}) / log(2))"),
    ("log10", "x", "(log({x}) / log(10))"),
    ("log1p", "x", "log(1 + {x})"), ("expm1", "x", "(exp({x}) - 1)"),
    ("square", "x", "({x}^2)"), ("reciprocal", "x", "(1 / {x})"),
    ("trunc fix", "x", "int({x})"),
    ("deg2rad radians", "x", "({x} * pi / 180)"),
    ("rad2deg degrees", "x", "({x} * 180 / pi)"),
    ("gelu", "x", "({x} * cdf({x}))"),
    ("silu swish", "x", "({x} * sigmoid({x}))"),
    ("logsigmoid", "x", "(-softplus(-{x}))"),
    ("cot", "x", "(1 / tan({x}))"), ("rms", "x", "sqrt(mean({x}^2))"),
    ("erf", "x", "(2 * cdf(sqrt(2) * {x}) - 1)"),
    ("erfc", "x", "(2 * cdf(-sqrt(2) * {x}))"),
    ("zeros_like", "x", "(0 * {x})"), ("ones_like", "x", "(1 + 0 * {x})"),
    ("rand_like", "x", "uniform_noise({x})"),
    ("randn_like", "x", "noise({x})"),
    ("detach stop_gradient", "x", "stop({x})"),
    ("ravel flatten", "x", "reshape({x}, -1)"),
    ("matrix_exp", "x", "expm({x})"), ("absolute", "x", "abs({x})"),
    ("negative neg", "x", "(-{x})"), ("exp2", "x", "(2^{x})"),
    ("eigvalsh", "x", "eigh({x})[0]"), ("svdvals", "x", "svd({x})[1]"),
    ("relu", "x", "relu({x})"), ("softplus", "x", "softplus({x})"),
    ("det", "x", "det({x})"), ("logdet", "x", "logdet({x})"),
    ("inverse", "x", "inv({x})"), ("eigh", "x", "eigh({x})"),
    ("isnan", "x", "(1 - ({x} == {x}))"),
    ("numel", "x", "sum({x} * 0 + 1)"), ("relu6", "x", "clip({x}, 0, 6)"),
    ("softsign", "x", "({x} / (1 + abs({x})))"),
    ("mish", "x", "({x} * tanh(softplus({x})))"),
    ("leaky_relu", "x, negative_slope=0.01",
     "where({x} > 0, {x}, {negative_slope} * {x})"),
    ("elu", "x, alpha=1", "(relu({x}) + {alpha} * (exp(min({x}, 0)) - 1))"),

    # 2 つの値の計算. mod と remainder は, 答えの符号が割る数と同じで, fmod は割ら
    # れる数と同じ
    ("pow power", "x, y", "({x}^{y})"), ("add", "x, y", "({x} + {y})"),
    ("subtract sub", "x, y", "({x} - {y})"),
    ("multiply mul", "x, y", "({x} * {y})"),
    ("divide div true_divide", "x, y", "({x} / {y})"),
    ("floor_divide", "x, y", "floor({x} / {y})"),
    ("mod remainder", "x, y", "({x} % {y})"),
    ("fmod", "x, y", "({x} - {y} * int({x} / {y}))"),
    ("maximum", "x, y", "max({x}, {y})"), ("minimum", "x, y", "min({x}, {y})"),
    ("hypot", "x, y", "sqrt({x}^2 + {y}^2)"),
    ("matmul mm bmm", "x, y", "({x} @ {y})"),
    ("cdist", "x, y", "dist({x}, {y})"),
    ("mv", "x, y", "({x} @ {y})"), ("polar", "x, y", "polar({x}, {y})"),
    ("complex", "x, y", "complex({x}, {y})"),
    ("clamp_min", "x, min", "max({x}, {min})"),
    ("clamp_max", "x, max", "min({x}, {max})"),
    ("full_like", "x, fill_value", "(0 * {x} + {fill_value})"),
    ("one_hot", "x, num_classes", "one_hot({x}, {num_classes})"),
    ("lerp", "x, y, weight", "({x} + {weight} * ({y} - {x}))"),
    ("addcmul", "x, y, z, *, value=1", "({x} + {value} * {y} * {z})"),
    ("addcdiv", "x, y, z, *, value=1", "({x} + {value} * {y} / {z})"),
    ("addmm baddbmm addmv", "x, y, z", "({x} + {y} @ {z})"),
    ("gt greater", "x, y", "({x} > {y})"), ("lt less", "x, y", "({x} < {y})"),
    ("ge greater_equal", "x, y", "({x} >= {y})"),
    ("le less_equal", "x, y", "({x} <= {y})"),
    ("eq", "x, y", "({x} == {y})"),
    ("ne not_equal", "x, y", "(1 - ({x} == {y}))"),
    ("mse_loss", "x, y, reduction='mean'", "mse({x}, {y})"),
    ("l1_loss", "x, y, reduction='mean'", "mae({x}, {y})"),
    ("rmse", "x, y", "sqrt(mse({x}, {y}))"),
    ("binary_cross_entropy_with_logits", "x, y, reduction='mean'",
     "bce({x}, {y})"),

    # 曲がり目を決める loss. PyTorch の huber_loss は, 差が delta までなら差の 2 乗
    # の半分, それより大きければ delta * (差の大きさ - delta / 2) で, smooth_l1_loss
    # は, その beta 分の 1
    ("huber", "x, y, delta", "({delta}^2 * huber({x} / {delta}, "
                             "{y} / {delta}))"),
    ("huber_loss", "x, y, reduction='mean', delta=1",
     "({delta}^2 * huber({x} / {delta}, {y} / {delta}))"),
    ("smooth_l1_loss", "x, y, *, reduction='mean', beta=1",
     "({beta} * huber({x} / {beta}, {y} / {beta}))")
) for name in names.split()}

# 引数を書かなければ, 上の式より短く書けるもの
PLAIN_WAYS = {"huber_loss": "huber({x}, {y})",
              "smooth_l1_loss": "huber({x}, {y})"}

# 名前だけが違い, 後ろの引数 (dim と keepdim) の書き方は同じ関数. any と all と
# count_nonzero は, 条件を渡したときだけ同じ値になる
FOLDS = {"amax": "max", "amin": "min", "any": "max", "all": "min",
         "count_nonzero": "count"}
ASKING = ("any", "all", "count_nonzero")

# 道具の名前を付けて軸も渡せば, NumPy と PyTorch のどちらでも, 式の同じ名前の関数
# と同じ値になる関数 (軸を書かないと, 全体を 1 列に並べるかが道具と関数で違う)
TOOL_FOLDS = ("argmax", "argmin", "argsort", "cumsum", "cumprod", "prod",
              "softmax", "log_softmax", "logsumexp")

# NumPy では値だけを返し, PyTorch では, 軸を渡すと値と番号の組を返す関数と, その番
# 号を返す関数
PAIRED_FOLDS = {"max": "argmax", "min": "argmin", "sort": "argsort"}

# 軸の番号か数で書き方が決まる関数
AXIS_CALLS = ("transpose", "swapaxes", "swapdims", "permute", "flip",
              "fftshift", "ifftshift", "diag", "diagonal", "trace", "outer",
              "dot", "cross_entropy")

# 大きさを保つフーリエ変換. 式の fft と同じ割り方の norm だけを読む
WAVES = ("fft", "ifft", "fft2", "ifft2")
KEPT_NORM = "ortho"

# (u - v).abs().mean() のように, 計算した値の後に続けて付けても, 式の同じ名前の関数
# と同じ値になる関数. 後ろの 3 つは軸を渡せる
CHAINED = ("abs", "angle", "ceil", "conj", "cos", "cosh", "exp", "floor",
           "log", "sigmoid", "sign", "sin", "sinh", "sqrt", "tan", "tanh")
CHAINED_FOLDS = ("sum", "mean", "prod")

# 値の後に括弧を付けずに書く, 複素数の部分と転置
PARTS = {"real": "real", "imag": "imag", "T": "transpose", "mT": "transpose"}

# 上限と下限を書く引数の名前
LOWER = ("min", "a_min", "amin")
UPPER = ("max", "a_max", "amax")

# 軸に付ける名前
LETTERS = "abcdefgh"

# 式と構文木から, 直す所と, 同じ値になる書き方を順に返す関数
Finder = Callable[[str, ast.AST], Iterator[tuple[ast.expr, str]]]


def spelled_picks(checker: "Checker", text: str) -> str:
    """
    PyTorch の max と min が返す組から選んだ所を, 1 つの値を返す関数に直す関数

    axis= を dim= に直した後では, PyTorch の書き方かを見分けられないので, ほかの書
    き間違いより先に直す

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: torch.max(x, dim=1)[0]

    Returns
    ----------
    spelled: str
        直した式. 例: max(x, dim=1) (直す所が無ければ元の式)
    """
    spelled = respelled(text, functools.partial(rewritten_picks, checker))

    return spelled


def respelled(text: str, finder: Finder) -> str:
    """
    直す所が無くなるまで, 式を 1 か所ずつ直す関数

    Parameters
    ----------
    text: str
        式
    finder: Finder
        式と構文木から, 直す所と書き方を順に返す関数

    Returns
    ----------
    spelled: str
        直した式 (読めない式は元のまま)
    """
    spelled = text
    for _ in range(MOST_CALLS):
        source = clean_text(spelled)
        try:
            tree = ast.parse(source, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return text

        # clip(x, 0, 1) のように, 直した後と同じ書き方で返る所では止まらずに, 次の
        # 所を直す
        found = next((
            (node, fixed) for node, fixed in finder(source, tree)
            if fixed != ast.get_source_segment(source, node)
        ), None)
        if found is None:
            break
        node, fixed = found

        # ( で始まり ) で終わる書き方は, どれも全体を囲んでいる. 式の全体を直したと
        # きは要らない
        if node is tree and fixed[0] + fixed[-1] == "()":
            fixed = fixed[1:-1]
        spelled = spliced(spelled, {
            (node.col_offset, node.end_col_offset or 0): fixed
        }).replace("**", "^")

    return spelled


def rewritten_picks(
    checker: "Checker", source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    PyTorch の max と min が返す組から選んだ所を, 内側から順に返す関数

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
        選んだ所
    fixed: str
        同じ値になる書き方
    """
    for node in reversed(list(ast.walk(tree))):
        fixed = chosen_text(checker, source, node) if isinstance(
            node, (ast.Subscript, ast.Attribute)
        ) else ""
        if fixed:
            yield node, fixed


def rewritten_calls(
    checker: "Checker", looped: bool, source: str, tree: ast.AST
) -> Iterator[tuple[ast.expr, str]]:
    """
    直せる呼び出しを, 内側から順に返す関数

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
        呼び出しか, A.T のように値の後に書いた所
    fixed: str
        同じ値になる書き方
    """
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.Attribute):
            fixed = part_text(checker, source, node, looped)
            if fixed:
                yield node, fixed
        if not isinstance(node, ast.Call):
            continue
        name, package, given = called(checker, node)

        # 使う人が同じ名前を付けていれば, その値かモデル
        if not name or name in checker.names or name in checker.models:
            continue
        options = {item.arg or "": item.value for item in node.keywords}
        fixed = (
            axis_text(checker, source, node, looped)
            if name in AXIS_CALLS
            or name == "flatten" and len(given) + len(options) > 1 else
            fold_text(source, name, package, given, options) if name in (
                *FOLDS, *TOOL_FOLDS, *PAIRED_FOLDS, *CHAINED_FOLDS
            ) else
            f"{name}({ast.get_source_segment(source, given[0])})"
            if name in CHAINED and package == "." and len(given) == 1
            and not options else
            clip_text(source, given, options) if name in ("clamp", "clip") else
            wave_text(source, name, given, options) if name in WAVES else
            way_text(checker, source, name, given, options)
        )
        if fixed:
            yield node, fixed


def is_package(checker: "Checker", node: ast.expr) -> bool:
    """
    関数の前に付けた, 道具の名前かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        関数の前に書いたもの. 例: F.gelu(x) の F

    Returns
    ----------
    packaged: bool
        道具の名前なら True (使う人が F などを値かモデルの名前にしていれば, その値)
    """
    packaged = isinstance(node, ast.Name) and node.id in PACKAGES and (
        node.id not in checker.names and node.id not in checker.models
    )

    return packaged


def called(
    checker: "Checker", node: ast.Call
) -> tuple[str, str, list[ast.expr]]:
    """
    呼び出した関数の名前, 道具の名前, 順に渡した値を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.Call
        呼び出し. 例: np.arcsin(x), x.square()

    Returns
    ----------
    name: str
        関数の名前. 例: arcsin (読めなければ空)
    package: str
        道具の名前. 例: np (x.square() のように値の後に付けて書いたら ., 名前だけ
        なら空)
    given: list[ast.expr]
        渡した値 (x.square() なら x)
    """
    given = [item for item in node.args]
    if any(isinstance(item, ast.Starred) for item in given) or any(
        item.arg is None for item in node.keywords
    ):
        return "", "", given
    if isinstance(node.func, ast.Name):
        return node.func.id, "", given
    if not isinstance(node.func, ast.Attribute):
        return "", "", given
    owner: ast.expr = node.func.value
    root = owner
    while isinstance(root, ast.Attribute):
        root = root.value
    package = root.id if isinstance(root, ast.Name) and (
        is_package(checker, root)
    ) else "."
    if package == ".":
        given = [owner, *given]

    return node.func.attr, package, given


def part_text(
    checker: "Checker", source: str, node: ast.Attribute, looped: bool
) -> str:
    """
    F.real や A.T のように, 値の後に括弧を付けずに書いた所の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Attribute
        書いた所
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方. 例: real(F), transpose(A) (表にない書き方か, .T を付けた値が 2 つの
        軸の表と言い切れなければ空)
    """
    name = PARTS.get(node.attr, "")
    if not name or is_package(checker, node.value):
        return ""
    text = ast.get_source_segment(source, node.value) or ""

    # 1 次元の配列は .T で変わらず, 3 つより多い軸では, 全ての軸が逆の順になる
    turned = node.attr != "T" or text_view(checker, text) != LINE and all(
        len(known_sizes(checker, text, place) or []) == 2
        for place in ((None, OUTSIDE) if looped else (OUTSIDE,))
    )
    fixed = f"{name}({text})" if turned else ""

    return fixed


def chosen_text(
    checker: "Checker", source: str,
    node: Union[ast.Subscript, ast.Attribute]
) -> str:
    """
    PyTorch の max と min が返す, 値と番号の組から 1 つを選んだ所の書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: Union[ast.Subscript, ast.Attribute]
        選んだ所. 例: torch.max(x, dim=1)[0], x.max(dim=1).values

    Returns
    ----------
    fixed: str
        書き方. 例: max(x, dim=1) (PyTorch の書き方と言い切れなければ空)
    """
    ways, certain = picked_ways(checker, source, node)
    fixed = ways[0] if certain else ""

    return fixed


def picked_ways(
    checker: "Checker", source: str,
    node: Union[ast.Subscript, ast.Attribute]
) -> tuple[tuple[str, str], bool]:
    """
    max, min, sort の結果に [0] か [1] を付けた所の, 2 通りの読み方を返す関数

    x.max(1)[0] は, PyTorch では値の全て, NumPy では 1 件目の値になる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: Union[ast.Subscript, ast.Attribute]
        選んだ所. 例: x.max(1)[0], 良い[0] (良い = x.max(1))

    Returns
    ----------
    ways: tuple[str, str]
        PyTorch と NumPy での書き方. 例: max(x, dim=1), max(x, dim=1)[0] (そういう
        所でなければ空)
    certain: bool
        PyTorch の書き方と言い切れるか
    """
    pick = {"values": 0, "indices": 1}.get(node.attr) if isinstance(
        node, ast.Attribute
    ) else constant(node.slice)
    call, written = pair_of(checker, source, node.value)
    if call is None or pick not in (0, 1):
        return ("", ""), False
    name, package, given = called(checker, call)
    options = {item.arg or "": item.value for item in call.keywords}
    options = {"dim" if key == "axis" else key: value
               for key, value in options.items()}

    # 軸を省ける関数は sort だけ. PyTorch と同じく, 最後の軸になる
    names = "x, dim=, keepdim=" if name == "sort" else "x, dim, keepdim="
    values = bound(names, given, options)
    if name not in PAIRED_FOLDS or package not in (".", *TENSORS) or (
        values is None
    ) or values["dim"] is not None and numbered(values["dim"]) is None:
        return ("", ""), False

    # dim= と .values は, PyTorch だけの書き方. NumPy の x.sort() は値を返さない
    certain = package in TENSORS or name == "sort" or isinstance(
        node, ast.Attribute
    ) or any(item.arg == "dim" for item in call.keywords)

    # 組に名前を付けた行は, 値だけの行に直して読む
    ways = (node.value.id if isinstance(node.value, ast.Name) and pick == 0
            else folded(written, (name, PAIRED_FOLDS[name])[pick], values),
            f"{folded(written, name, values)}[{pick}]")

    return ways, certain


def pair_of(
    checker: "Checker", source: str, node: ast.expr
) -> tuple[Optional[ast.Call], str]:
    """
    値と番号の組を返すかもしれない呼び出しを, 名前を付けた行もたどって返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.expr
        組. 例: torch.max(x, dim=1), 良い (良い = x.max(dim=1))

    Returns
    ----------
    call: Optional[ast.Call]
        呼び出し (呼び出しでも, 呼び出しだけの行の名前でもなければ None)
    written: str
        呼び出しを書いた式
    """
    written, call = source, node
    if isinstance(node, ast.Name):
        written = clean_text(checker.reading.values.get(node.id, ""))
        try:
            call = ast.parse(written, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            call = None
    pair = call if isinstance(call, ast.Call) else None

    return pair, written


def paired_message(checker: "Checker", text: str) -> str:
    """
    組に名前を付けて, その中の 1 つを選んだ所の, 直す所の文を返す関数

    組の行は値だけの行に直して読むので, [0] を残すと, 1 件目の値を選んでしまう

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: mean(良い[0]) (良い = x.max(dim=1))

    Returns
    ----------
    message: str
        直す所と書き方の文 (無ければ空)
    """
    source = clean_text(text)
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ""
    node, fixed = next((
        (node, fixed) for node, fixed in rewritten_picks(checker, source, tree)
        if isinstance(node.value, ast.Name)
    ), (None, ""))
    message = (f"「{ast.get_source_segment(source, node)}」は、「{fixed}」と書い"
               "てください。") if node is not None else ""

    return message


def folded(
    source: str, name: str, values: Mapping[str, Optional[ast.expr]]
) -> str:
    """
    軸を dim= に書いた, まとめる関数の呼び出しを返す関数

    Parameters
    ----------
    source: str
        式
    name: str
        関数の名前
    values: Mapping[str, Optional[ast.expr]]
        引数の名前から値 (x は, 名前を付けずに書く値)

    Returns
    ----------
    text: str
        呼び出し. 例: max(a, dim=1, keepdim=True)
    """
    text = f"{name}(" + ", ".join(
        ("" if key == "x" else f"{key}=")
        + (ast.get_source_segment(source, value) or "")
        for key, value in values.items() if value is not None
    ) + ")"

    return text


def bound(
    names: str, given: list[ast.expr], options: Mapping[str, ast.expr]
) -> Optional[dict[str, Optional[ast.expr]]]:
    """
    渡した値を, 引数の名前に当てはめる関数

    Parameters
    ----------
    names: str
        引数の名前. 例: x, y, *, delta=1 (* の後は, 順に渡した値を受け取らない)
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    values: Optional[dict[str, Optional[ast.expr]]]
        引数の名前から値 (省いた引数は None. 数か名前が合わなければ, 全体が None)
    """
    listed = [item.strip() for item in names.split(",")]
    most = listed.index("*") if "*" in listed else len(listed)
    wanted = [item.partition("=") for item in listed if item != "*"]
    keys = [name for name, _, _ in wanted]
    pairs = [*zip(keys, given), *options.items()]
    values: dict[str, Optional[ast.expr]] = dict.fromkeys(keys)
    if len(given) > most or len(dict(pairs)) < len(pairs) or (
        any(name not in keys for name in options)
    ):
        return None
    values.update(pairs)
    missing = any(values[name] is None and not sign
                  for name, sign, _ in wanted)

    # 平均でなく合計を返す loss などは, 書き方が変わる
    usual = {name: ast.literal_eval(value)
             for name, _, value in wanted if value.startswith("'")}
    others = any(
        values[name] is not None and constant(values[name]) != value
        for name, value in usual.items()
    )

    return None if missing or others else values


def constant(node: Optional[ast.expr]) -> object:
    """
    そのまま書いた文字か数を返す関数

    Parameters
    ----------
    node: Optional[ast.expr]
        値

    Returns
    ----------
    value: object
        文字か数 (式なら None)
    """
    value = node.value if isinstance(node, ast.Constant) else None

    return value


def way_text(
    checker: "Checker", source: str, name: str, given: list[ast.expr],
    options: Mapping[str, ast.expr]
) -> str:
    """
    名前と引数だけが違う関数の, 同じ値になる書き方を返す関数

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

    Returns
    ----------
    fixed: str
        書き方 (表に無い関数か, 引数が合わなければ空)
    """
    names, way = WAYS.get(name, ("", ""))
    values = bound(names, given, options) if way else None
    if values is None:
        return ""
    usual = dict(item.strip().partition("=")[::2] for item in names.split(","))
    short = PLAIN_WAYS.get(name, "")
    if short and all(values[key] is None for key in ("delta", "beta")
                     if key in values):
        way = short

    if repeated_value(checker, way, values) is not None:
        return ""
    fixed = way.format(**{
        key: usual[key] if value is None else bracketed(source, value)
        for key, value in values.items()
    })

    return fixed


def repeated_value(
    checker: "Checker", way: str, values: Mapping[str, Optional[ast.expr]]
) -> Optional[ast.expr]:
    """
    直した式に 2 度書くと, 2 つの別の値になることのある引数を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    way: str
        直した式の書き方. 例: atan2({x}, sqrt(1 - {x}^2))
    values: Mapping[str, Optional[ast.expr]]
        引数の名前から, 渡した値

    Returns
    ----------
    found: Optional[ast.expr]
        乱数を引く値か, モデルの値 (無ければ None)
    """
    found = next((
        value for key, value in values.items()
        if value is not None and way.count(f"{{{key}}}") > 1
        and draws_or_calls(checker, value)
    ), None)

    return found


def repeated_message(checker: "Checker", text: str) -> str:
    """
    乱数やモデルの値を 2 度書くことになって直せない呼び出しの, 書き方の文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: asin(H(x))

    Returns
    ----------
    message: str
        先に名前を付ける書き方の文 (当てはまる呼び出しが無ければ空)
    """
    source = clean_text(text)
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name, _, given = called(checker, node)
        names, way = WAYS.get(name, ("", ""))
        values = bound(names, given, {
            item.arg or "": item.value for item in node.keywords
        }) if way and name not in (*checker.names, *checker.models) else None
        value = None if values is None else repeated_value(
            checker, way, values
        )
        if value is None:
            continue
        held = next(f"中の値{count or ''}" for count in itertools.count()
                    if f"中の値{count or ''}" not in checker.names)
        shown = ast.get_source_segment(source, value) or ""
        whole = ast.get_source_segment(source, node) or ""
        message = (
            f"{name} は、渡した値を 2 度使う式に直して読みます。モデルの出力と乱"
            "数は、計算するたびに値が変わることがあるので、先に名前を付けてくださ"
            f"い。「式で使うもの」に「{held} = {shown}」の行を足し、ここには "
            f"{whole.replace(shown, held, 1)} と書きます。"
        ).replace("**", "^")
        return message

    return ""


def draws_or_calls(checker: "Checker", node: ast.expr) -> bool:
    """
    計算するたびに値の変わることのある式かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        式の部分

    Returns
    ----------
    changing: bool
        乱数を引く関数か, モデルを呼ぶなら True
    """
    changing = any(
        isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
        and item.func.id in (*DRAWS, *checker.models)
        for item in ast.walk(node)
    )

    return changing


def fold_text(
    source: str, name: str, package: str, given: list[ast.expr],
    options: Mapping[str, ast.expr]
) -> str:
    """
    まとめる関数の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    source: str
        式
    name: str
        関数の名前
    package: str
        道具の名前 (付けていなければ空か .)
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    fixed: str
        書き方. 例: max(x > 0, dim=1) (引数が合わないか, 式の同じ名前の関数なら空)
    """
    values = bound("x, dim=, keepdim=", given, {
        {"axis": "dim", "keepdims": "keepdim"}.get(key, key): value
        for key, value in options.items()
    })
    if values is None or name in ASKING and not isinstance(
        values["x"], ast.Compare
    ):
        return ""

    # 値を 2 つ渡した torch.max(x, y) は, 位置ごとの大きい方. 軸を渡した x.max(1)
    # は, 道具によって返すものが違う
    axis, whole = values["dim"], ("max", "min", *CHAINED_FOLDS)
    if name not in FOLDS and (
        package not in (*ARRAYS, *TENSORS) and (
            package != "."
            or name not in (whole if axis is None else CHAINED_FOLDS)
        )
        or axis is not None and numbered(axis) is None
        or axis is None and name not in whole
        or axis is not None and name in PAIRED_FOLDS and package in TENSORS
    ):
        return ""
    fixed = folded(source, FOLDS.get(name, name), values)

    return fixed


def clip_text(
    source: str, given: list[ast.expr], options: Mapping[str, ast.expr]
) -> str:
    """
    clamp と clip の, 上限と下限を渡した書き方を返す関数

    Parameters
    ----------
    source: str
        式
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    fixed: str
        書き方. 例: clip(x, 0, 1), max(x, 0) (引数が合わなければ空)
    """
    values = bound("x, min=, max=", given, {
        "min" if key in LOWER else "max" if key in UPPER else key: value
        for key, value in options.items()
    })
    if values is None:
        return ""
    lower, upper = (
        None if value is None or isinstance(value, ast.Constant)
        and value.value is None else bracketed(source, value)
        for value in (values["min"], values["max"])
    )
    shown = bracketed(source, values["x"])
    fixed = f"clip({shown}, {lower}, {upper})" if lower and upper else (
        f"max({shown}, {lower})" if lower else
        f"min({shown}, {upper})" if upper else ""
    )

    return fixed


def wave_text(
    source: str, name: str, given: list[ast.expr],
    options: Mapping[str, ast.expr]
) -> str:
    """
    大きさを保つフーリエ変換の, norm を外した書き方を返す関数

    式の fft2 は, NumPy と PyTorch の norm="ortho" と同じ割り方. norm を書かない
    np.fft.fft2(x) と, ほかの norm は, 値の大きさが違うので読まない

    Parameters
    ----------
    source: str
        式
    name: str
        関数の名前
    given: list[ast.expr]
        順に渡した値
    options: Mapping[str, ast.expr]
        名前を付けて渡した値

    Returns
    ----------
    fixed: str
        書き方. 例: fft2(x) (引数が合わなければ空)
    """
    rest = {"dim" if key == "axis" else key: value
            for key, value in options.items() if key != "norm"}
    if len(given) != 1 or constant(options.get("norm")) != KEPT_NORM or (
        set(rest) - ({"dim"} if name in ("fft", "ifft") else set())
    ):
        return ""
    fixed = f"{name}(" + ", ".join([
        ast.get_source_segment(source, given[0]) or "",
        *(f"{key}={ast.get_source_segment(source, value)}"
          for key, value in rest.items())
    ]) + ")"

    return fixed


def axis_text(
    checker: "Checker", source: str, node: ast.Call, looped: bool
) -> str:
    """
    軸の番号か数で書き方が決まる関数の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Call
        呼び出し
    looped: bool
        繰り返しの中で計算することがある式か

    Returns
    ----------
    fixed: str
        書き方 (軸の番号が数でないか, 要る大きさが分からなければ空)
    """
    name, _, given = called(checker, node)
    texts = [ast.get_source_segment(source, item) or "" for item in given]

    # 表の列は, 1 次元の配列なら軸を並べ替えても変わらず, 件数 x 1 の表なら変わる
    if name not in ("outer", "dot") and any(
        text_view(checker, text) == LINE for text in texts[:1]
    ):
        return ""

    # 繰り返しの状態は, 中では 1 回分, 外では全ての回の値. 途中の量はどちらでも使
    # えるので, 書き方が 1 つに決まるときだけ直す
    found = {sized_text(checker, source, node, [
        known_sizes(checker, text, place) for text in texts
    ]) for place in ((None, OUTSIDE) if looped else (OUTSIDE,))} - {""}
    fixed = found.pop() if len(found) == 1 else ""

    return fixed


def sized_text(
    checker: "Checker", source: str, node: ast.Call, sizes: list[Sizes]
) -> str:
    """
    渡した値の大きさから, 同じ値になる書き方を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        式
    node: ast.Call
        呼び出し
    sizes: list[Sizes]
        渡した値の大きさ

    Returns
    ----------
    fixed: str
        書き方 (大きさか軸の番号が合わなければ空)
    """
    name, package, given = called(checker, node)
    options = {item.arg or "": item.value for item in node.keywords}
    if not given:
        return ""
    value, *rest = given
    shown = bracketed(source, value)
    texts = [ast.get_source_segment(source, item) or "" for item in given]
    if name in ("outer", "dot"):
        return paired_text(name, [bracketed(source, item) for item in given],
                           sizes) if not options else ""
    if name in ("diag", "diagonal"):
        return diagonal_text(shown, sizes[0], name) if (
            not rest and not options
        ) else ""
    if name == "trace":
        # 軸が 3 つ以上なら, NumPy は初めの 2 つの軸, 式の trace は終わりの 2 つの軸
        # の対角を足す
        return f"trace({texts[0]})" if len(sizes[0] or []) == 2 and (
            not rest and not options
        ) else ""
    if name == "cross_entropy":
        # 軸が 3 つ以上なら, クラスの軸は PyTorch では 2 つ目, 式の ce では終わり
        return f"ce({', '.join(texts)})" if not options and [
            len(size or []) for size in sizes
        ] == [2, 1] else ""
    axes = written_axes([*rest, *options.values()], set(options))
    if axes is None:
        return ""
    if name == "flatten":
        return flattened_text(shown, sizes[0], axes)
    if name in ("transpose", "swapaxes", "swapdims", "permute"):
        # PyTorch の transpose(x, 0, 1) は 2 つの軸を入れ替え, NumPy の
        # transpose(x, (0, 2, 1)) は並べ替えた後の順. x.transpose(0, 1) は, NumPy
        # では何も変えない式になるので, PyTorch の書き方と読む. 軸を書かない NumPy
        # の transpose(x) は, 全ての軸を逆の順に並べる
        listed = any(isinstance(part, (ast.List, ast.Tuple))
                     for part in (*rest, *options.values()))
        if not axes and package in ARRAYS and sizes[0]:
            axes = list(reversed(range(len(sizes[0]))))
            listed = True
        fixed = turned_text(shown, sizes[0], axes, (
            name != "permute" and not listed and len(axes) == 2
        ))
    else:
        fixed = moved_text(shown, sizes[0], axes, name)

    return fixed


def written_axes(
    given: list[ast.expr], named: set[str]
) -> Optional[list[int]]:
    """
    軸の番号として渡した数を返す関数

    Parameters
    ----------
    given: list[ast.expr]
        値の後に渡したもの. 例: 1, 2 か (1, 2)
    named: set[str]
        付けた引数の名前

    Returns
    ----------
    axes: Optional[list[int]]
        軸の番号 (数でないものがあれば None)
    """
    listed = [item for part in given for item in (
        part.elts if isinstance(part, (ast.List, ast.Tuple)) else [part]
    )]
    axes = [numbered(item) for item in listed]
    known = {"dim", "dims", "axis", "axes", "dim0", "dim1", "axis1", "axis2",
             "start_dim"}
    if None in axes or named - known:
        return None

    return [axis for axis in axes if axis is not None]


def known_sizes(
    checker: "Checker", text: str, place: Optional[str],
    sizing: type[Shapes] = Shapes
) -> Sizes:
    """
    式の一部の値の大きさを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式の一部
    place: Optional[str]
        繰り返しの外の式なら OUTSIDE, 中の式なら None
    sizing: type[Shapes] = Shapes
        大きさを求めるもの

    Returns
    ----------
    sizes: Sizes
        大きさ (読めなければ None)
    """
    try:
        tree = parse_formula(text, checker.models, True)
    except FormulaError:
        return None
    sizes = sizing(parsed_rows(checker), checker.data, place).tree(tree)

    return sizes


def parsed_rows(checker: "Checker") -> "Reading":
    """
    式の形を読める行だけを残した, 読んだ行を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    kept: Reading
        読んだ行 (直す所のある式と, その式を使う繰り返しは除いたもの)
    """
    reading, models = checker.reading, list(checker.reading.models)
    kept = replace(reading, constants={
        name: value for name, value in reading.constants.items()
        if not isinstance(value, str) or is_parsed(value, models)
    }, values={
        name: row for name, row in reading.values.items()
        if is_parsed(row, models)
    }, loops={
        name: loop for name, loop in reading.loops.items() if all(
            is_parsed(str(row), models) for state in loop["state"].values()
            for row in state.values()
        )
    })

    return kept


def is_parsed(text: str, models: list[str]) -> bool:
    """
    式の形を読めるかを返す関数

    Parameters
    ----------
    text: str
        式
    models: list[str]
        モデルの名前

    Returns
    ----------
    parsed: bool
        読めるなら True
    """
    try:
        parse_formula(text, models, True)
    except FormulaError:
        return False

    return True


def turned_text(
    shown: str, sizes: Sizes, axes: list[int], swapped: bool
) -> str:
    """
    軸を並べ替える関数の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    shown: str
        並べ替える値
    sizes: Sizes
        その大きさ (分からなければ None)
    axes: list[int]
        軸の番号
    swapped: bool
        2 つの軸を入れ替えるか (そうでなければ, 番号は並べ替えた後の順)

    Returns
    ----------
    fixed: str
        書き方. 例: transpose(x), einsum('abcd->acbd', x) (軸の数が分からないか,
        番号が合わなければ空)
    """
    if swapped and sizes is None and set(axes) == {-1, -2}:
        return f"transpose({shown})"
    count = len(sizes) if sizes is not None else 0 if swapped else len(axes)
    places = [axis + count if axis < 0 else axis for axis in axes]
    if len(set(places)) < len(places) or not places or not all(
        0 <= place < count for place in places
    ) or count > len(LETTERS):
        return ""
    order = places
    if swapped:
        first, second = places
        order = [second if axis == first else first if axis == second
                 else axis for axis in range(count)]
    if len(order) != count:
        return ""
    letters = LETTERS[:count]
    after = "".join(letters[axis] for axis in order)
    last = [*range(count - 2), count - 1, count - 2]
    fixed = f"transpose({shown})" if count > 1 and order == last else (
        f"einsum('{letters}->{after}', {shown})"
    )

    return fixed


def moved_text(
    shown: str, sizes: Sizes, axes: list[int], name: str
) -> str:
    """
    並びを逆にする関数と, 半分ずらす関数の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    shown: str
        並びを替える値
    sizes: Sizes
        その大きさ (分からなければ None)
    axes: list[int]
        軸の番号 (空なら全ての軸)
    name: str
        関数の名前 (flip, fftshift, ifftshift)

    Returns
    ----------
    fixed: str
        書き方. 例: x[4 - arange(5)], roll(x, 2, dim=0) (件の軸か, 大きさの分から
        ない軸を替えるなら空)
    """
    if not sizes:
        return ""
    places = [axis + len(sizes) if axis < 0 else axis
              for axis in axes or range(len(sizes))]
    if len(set(places)) < len(places) or not all(
        0 <= place < len(sizes) and isinstance(sizes[place], int)
        for place in places
    ):
        return ""
    fixed = shown
    for place in places:
        size = int(sizes[place] or 0)
        half = size // 2 if name == "fftshift" else size - size // 2
        fixed = f"{fixed}[{':, ' * place}{size - 1} - arange({size})]" if (
            name == "flip"
        ) else f"roll({fixed}, {half}, dim={place})"

    return fixed


def flattened_text(shown: str, sizes: Sizes, axes: list[int]) -> str:
    """
    始めの軸を渡した flatten の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    shown: str
        並びを替える値
    sizes: Sizes
        その大きさ (分からなければ None)
    axes: list[int]
        1 列に並べる始めの軸の番号

    Returns
    ----------
    fixed: str
        書き方. 例: reshape(x, -1, 768) (件ごとに 1 列に並べる 1 でないか, 大き
        さが分からなければ空)
    """
    inner = [size for size in (sizes or [])[1:] if isinstance(size, int)]
    fixed = f"reshape({shown}, -1, {math.prod(inner)})" if (
        axes == [1] and inner and len(inner) == len(sizes or []) - 1
    ) else ""

    return fixed


def diagonal_text(shown: str, sizes: Sizes, name: str) -> str:
    """
    diag と diagonal の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    shown: str
        渡した値
    sizes: Sizes
        その大きさ (分からなければ None)
    name: str
        関数の名前

    Returns
    ----------
    fixed: str
        書き方. 並びの diag なら x * eye(5), 正方形の表なら einsum('ii->i', x)
        (ほかの形なら空)
    """
    fixed = ""
    if sizes and None not in sizes and len(set(sizes)) == 1:
        if len(sizes) == 2:
            fixed = f"einsum('ii->i', {shown})"
        elif len(sizes) == 1 and name == "diag" and sizes != [ROWS]:
            fixed = f"({shown} * eye({sizes[0]}))"

    return fixed


def paired_text(name: str, shown: list[str], sizes: list[Sizes]) -> str:
    """
    2 つの並びか表を掛ける関数の, 同じ値になる書き方を返す関数

    Parameters
    ----------
    name: str
        関数の名前 (outer, dot)
    shown: list[str]
        渡した値
    sizes: list[Sizes]
        その大きさ

    Returns
    ----------
    fixed: str
        書き方. 例: (stack(x, dim=1) * stack(y, dim=0)), (x @ y) (大きさが分から
        ないか, 道具によって値の違う形なら空)
    """
    fixed = ""
    if len(sizes) != 2 or None in sizes:
        return fixed
    axes = [len(size or []) for size in sizes]
    if name == "dot" and set(axes) <= {1, 2}:
        fixed = f"({' @ '.join(shown)})"

    # 表の列 (件数 x 1) は, 列の軸を外してから, 件どうしの全ての組にする
    lined = all(count == 1 or count == 2 and (size or [])[1] == 1
                for count, size in zip(axes, sizes))
    if name == "outer" and lined:
        rows, columns = (
            f"stack({text}{'' if count == 1 else '[:, 0]'}, dim={axis})"
            for axis, text, count in zip((1, 0), shown, axes)
        )
        fixed = f"({rows} * {columns})"

    return fixed
