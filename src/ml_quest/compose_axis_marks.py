# 役割「式で組み立てる」の, 長さ 1 の軸を足す書き方を読む部分. NumPy と PyTorch の
# x[:, None], x[np.newaxis], unsqueeze(x, 1) は, どれも stack(x, dim=1) と同じ計算
import ast
import re
from typing import Callable, Iterator, Optional

from ml_quest.formula_book import STEP
from ml_quest.formula_syntax import clean_text

# 軸を足す印と, 足す軸の番号を渡す関数
MARKS = re.compile(r"(?<!\w)(?:None|newaxis|unsqueeze|expand_dims)(?!\w)")
ADDING = ("unsqueeze", "expand_dims")

# 全ての組の表を作る, 軸を足す書き方. outer(x, y) は x[:, None] * y[None]
PAIRING = re.compile(MARKS.pattern + r"|(?<!\w)outer(?=\()")

# 軸を足す所の全体, 軸を足す値, 足す軸の番号から, 値の後に付ける書き方を返す関数
Lined = Callable[[ast.expr, ast.expr, int], Optional[str]]


def spelled_marks(text: str, lined: Optional[Lined] = None) -> str:
    """
    軸を足す書き方を, stack に直す関数

    Parameters
    ----------
    text: str
        式. 例: r[:, None] - r[None]
    lined: Optional[Lined] = None
        軸を足す所の全体, 軸を足す値, 足す軸の番号から, 値の後に付ける書き方を返す
        関数 (足す場所が決まらなければ None を返す). 無ければ, 何も付けない

    Returns
    ----------
    spelled: str
        直した式. 例: stack(r, dim=1) - stack(r, dim=0) (足す場所が決まらない書
        き方か, 読めない式なら, 元の式)
    """
    spelled = text
    while MARKS.search(spelled):
        source = clean_text(spelled)
        try:
            tree = ast.parse(source, mode="eval").body
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return text
        found = next(added_places(tree), None)
        if found is None:
            return text
        node, value, place, kept = found
        part = "" if lined is None else lined(node, value, place)
        if part is None:
            return text

        # 構文木の位置は, 文字でなく UTF-8 のバイトで数えた数
        whole = source.encode()
        inner = whole[node.col_offset:whole.index(
            b"[", value.end_col_offset
        )] if isinstance(node, ast.Subscript) else (
            whole[value.col_offset:value.end_col_offset]
        )

        # x[:, None] の値を囲む括弧は inner に入っているが, unsqueeze(x + y, 1) の値
        # には付いていない
        held = inner.decode()
        if part and not isinstance(node, ast.Subscript) and isinstance(
            value, (ast.BinOp, ast.UnaryOp, ast.Compare)
        ):
            held = f"({held})"
        fixed = f"stack({held}{part}{kept}, dim={place})"
        spelled = (whole[:node.col_offset] + fixed.encode()
                   + whole[node.end_col_offset:]).decode().replace("**", "^")

    return spelled


def added_places(
    tree: ast.AST
) -> Iterator[tuple[ast.expr, ast.expr, int, str]]:
    """
    軸を足す所を, 内側から順に返す関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木

    Yields
    ----------
    node: ast.expr
        軸を足す所の全体. 例: x[:, None]
    value: ast.expr
        軸を足す値. 例: x
    place: int
        足す軸の番号
    kept: str
        軸を 1 つ足した後に残る, 値を選ぶ書き方. 例: x[0, None] なら [0] (全て
        の値を使うなら空)
    """
    for node in reversed(list(ast.walk(tree))):
        if isinstance(node, ast.Subscript):
            found = marked_place(node)
            if found is not None:
                yield node, node.value, *found
        elif isinstance(node, ast.Call):
            called = called_place(node)
            if called is not None:
                yield node, *called, ""


def called_place(node: ast.Call) -> Optional[tuple[ast.expr, int]]:
    """
    unsqueeze(x, 1) と x.unsqueeze(1) の, 値と軸の番号を返す関数

    Parameters
    ----------
    node: ast.Call
        呼び出しの構文木

    Returns
    ----------
    found: Optional[tuple[ast.expr, int]]
        軸を足す値と, 足す軸の番号 (軸を足す呼び出しでないか, 番号が数でなければ
        None)
    """
    # torch.unsqueeze(x, 1) の torch と np は, 値でなく道具の名前
    owner = node.func.value if isinstance(node.func, ast.Attribute) else None
    packed = isinstance(owner, ast.Name) and owner.id in (
        "np", "numpy", "jnp", "torch"
    )
    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
    given = [*([owner] if owner is not None and not packed else []),
             *node.args, *(item.value for item in node.keywords
                           if item.arg in ("dim", "axis"))]
    if name not in ADDING or len(given) != 2 or (
        len(node.args) + len(node.keywords) + (owner is not None)
        - packed != 2
    ):
        return None
    place = numbered(given[1])
    found = None if place is None else (given[0], place)

    return found


def numbered(node: ast.AST) -> Optional[int]:
    """
    数だけを書いた式の, 整数を返す関数

    Parameters
    ----------
    node: ast.AST
        式の構文木

    Returns
    ----------
    number: Optional[int]
        整数. 例: -1 (整数だけの式でなければ None)
    """
    inner = node.operand if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, ast.USub
    ) else node
    number = inner.value if isinstance(inner, ast.Constant) and (
        type(inner.value) is int
    ) else None
    if number is not None and inner is not node:
        number = -number

    return number


def is_mark(node: ast.AST) -> bool:
    """
    軸を足す印 (None, np.newaxis) かを返す関数

    Parameters
    ----------
    node: ast.AST
        [ ] の中の 1 つ

    Returns
    ----------
    mark: bool
        軸を足す印なら True
    """
    mark = (isinstance(node, ast.Constant) and node.value is None
            or getattr(node, "attr", getattr(node, "id", "")) == "newaxis")

    return mark


def marked_place(node: ast.Subscript) -> Optional[tuple[int, str]]:
    """
    x[:, None] の, 足す軸の番号と, 残りの選び方を返す関数

    Parameters
    ----------
    node: ast.Subscript
        [ ] で選んだ所の構文木

    Returns
    ----------
    found: Optional[tuple[int, str]]
        初めに足す軸の番号と, 残りの選び方 (印が無いか, 軸の番号を決められなけれ
        ば None)
    """
    pieces = (node.slice.elts if isinstance(node.slice, ast.Tuple)
              else [node.slice])
    marks = [index for index, piece in enumerate(pieces) if is_mark(piece)]
    if not marks:
        return None
    dotted = [index for index, piece in enumerate(pieces)
              if isinstance(piece, ast.Constant) and piece.value is Ellipsis]

    # 「...」の後ろの印は, 後ろから数える. 後ろの印から足すと, 前の印の番号が,
    # 足した軸も数えた番号になる
    last = marks[-1]
    behind = bool(dotted) and dotted[0] < last
    counted = pieces[last + 1:] if behind else pieces[:last]
    rest = [piece for index, piece in enumerate(pieces) if index != last]

    # 番号と今の回数で選んだ軸は無くなる. ほかの名前で選んだ所は, 軸が残るかを言
    # い切れない
    chosen = [piece for piece in pieces if numbered(piece) is not None
              or isinstance(piece, ast.Name) and piece.id == STEP]
    plain = [piece for piece in pieces if piece in chosen or is_mark(piece)
             or isinstance(piece, ast.Slice)]
    if len(dotted) > 1 or not all(piece in plain for piece in counted) or (
        chosen and len(plain) + len(dotted) < len(pieces)
    ):
        return None
    standing = sum(piece not in chosen for piece in counted)
    place = -1 - standing if behind else standing
    whole = all(
        isinstance(piece, ast.Slice) and piece.lower is None
        and piece.upper is None and piece.step is None
        or piece in [pieces[index] for index in dotted] for piece in rest
    )
    kept = "" if whole else (
        f"[{', '.join(ast.unparse(piece) for piece in rest)}]"
    )
    found = place, kept

    return found
