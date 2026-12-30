# 役割「式で組み立てる」の, 学習の後に使う値の中で, ほかの件の値をまとめている計
# 算. 学習では渡した件の平均になっても, 推論では 1 件だけを渡すので, 答えが変わ
# る. ML-Found は学習の前に計算して止めるので, 書き出す前に伝える. 平均なら, 1
# つに決まる値 (求める値) にして学ぶ式に書き直せる
import ast
import copy
import itertools
import math
from typing import TYPE_CHECKING, NamedTuple, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_complex import complex_names, is_complex
from ml_quest.compose_intent import written
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import size_text
from ml_quest.compose_repair import like_written, titled
from ml_quest.compose_shapes import OUTSIDE, REDUCED, Shapes, is_rows
from ml_quest.formula_syntax import (
    constant_number, formula_names, parse_formula
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker

# 1 つの軸に沿って計算し, 大きさを変えない関数と隣との差. 軸を書かなければ最後の軸
ALONG = ("softmax", "log_softmax", "sort", "argsort", "cumsum", "cumprod",
         "roll", "diff", "fft", "ifft")

# 2 つの値から, 全ての件の平均を 1 つ返す関数
COMPARED = ("mse", "mae", "huber", "ce", "bce", "kl", "gauss_kl")

# 書いた式に平均が無いときに出す, 1 つに決まる値にする書き方
SETTLED = ("この計算を外すか、平均のように、学習で 1 つに決まる値に替えてくだ"
           "さい。例えば、「式で使うもの」に「真ん中: 求める 1 x 8」、「小さく"
           "するもの」に「真ん中を求める: mean((stop(z) - 真ん中)^2)」と書くと"
           "、真ん中 は z の平均になります。")


# 平均を取る値の大きさが分からないときに足す, 始めの値の書き方
BEGUN = ("求める値は 0 から学び始めるので、平均が 0 から大きく離れているときは"
         "、「{}, 始め 300」のように、大体の平均も書いてください。")


class Pooled(NamedTuple):
    """
    件をまとめている所

    Attributes
    ----------
    node: ast.expr
        まとめている式
    row: str
        その式を書いた途中の量の名前 (使う値の行なら空)
    target: Optional[ast.expr] = None
        平均を取る値 (平均でなければ None)
    weight: Optional[ast.expr] = None
        件ごとに掛ける重み (重みの付いた平均でなければ None)
    sloped: bool = False
        d(mean(f(x)), x) のように, 合計でない値を微分していれば True
    """

    node: ast.expr
    row: str
    target: Optional[ast.expr] = None
    weight: Optional[ast.expr] = None
    sloped: bool = False


class Swapper(ast.NodeTransformer):
    """
    式の中の, 決めた所を名前に替えるもの
    """

    def __init__(self, names: dict[int, str]):
        """
        替える所と名前を受け取る関数

        Parameters
        ----------
        names: dict[int, str]
            替える構文木の番号 (id) から, 名前
        """
        self.names = names

    def visit(self, node: ast.AST) -> ast.AST:
        """
        構文木を 1 つずつ見て, 決めた所なら名前に替える関数

        Parameters
        ----------
        node: ast.AST
            構文木

        Returns
        ----------
        node: ast.AST
            替えた構文木
        """
        name = self.names.get(id(node))
        changed = ast.Name(name, ast.Load()) if name else (
            self.generic_visit(node)
        )

        return changed


def swapped(tree: ast.expr, names: dict[int, str]) -> str:
    """
    決めた所を名前に替えた式の文字を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木 (変えない)
    names: dict[int, str]
        替える構文木の番号 (id) から, 名前

    Returns
    ----------
    text: str
        替えた式
    """
    memo: dict[int, ast.AST] = {}
    made = copy.deepcopy(tree, memo)
    text = written(Swapper({
        id(memo[place]): name for place, name in names.items()
        if place in memo
    }).visit(made))

    return text


def pooled_message(checker: "Checker", name: str) -> tuple[str, str]:
    """
    ほかの件の値をまとめる計算のある使う値に, 書き直し方を伝える文を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前 (データの件ごとに決まるもの)

    Returns
    ----------
    message: str
        直す所の文 (まとめる計算が無ければ空)
    example: str
        直した行 (この行を直さなくてよいか, 書き直せなければ空)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    tree = parse_formula(reading.uses[name]["formula"], reading.models,
                         mixed=True)
    found = pooled_parts(shapes, tree)
    if not found:
        return "", ""
    sloped = [part for part in found if part.sloped]
    if sloped:
        return sloped_message(checker, name, tree, sloped)
    told = "と".join(f"「{written(part.node)}」" for part in found)
    head = (f"{told}は、ほかの件の値も使って計算するので、1 件だけを渡す推論の"
            "段階では答えが変わります。")
    paired = {id(part.node): paired_rows(shapes, part.node) for part in found}
    if all(paired.values()):
        # 件の軸に違う文字を付けると, 全ての件どうしを掛けて足し合わせる
        ways = "と".join(f"「{text}」" for text in dict.fromkeys(
            paired.values()
        ))
        message = (f"{head}同じ件どうしを掛けるなら、件の並ぶ軸に同じ文字を付け"
                   f"て、{ways}と書いてください。")
        example = "" if any(part.row for part in found) else titled(
            reading, "uses", name, like_written(
                swapped(tree, paired), reading.lines["uses", name][1]
            )
        )
        return message, example
    lost = lost_slopes(shapes, tree, found)
    if lost:
        way, example = alone_line(checker, name, tree, found, lost)
        return f"{head}{way}", example
    rest = settled_rows(checker, shapes, found)
    if rest is None:
        return f"{head}{SETTLED}", ""

    # 途中の量の行は替え, 使う値の行に直に書いた所は, 新しい名前にする
    names, added, changed, terms, unsure = rest
    lines = [
        *(f"「式で使うもの」の「{before}」を「{after}」に替え"
          for before, after in changed),
        *([f"「式で使うもの」に{'と'.join(added)}を足し"] if added else []),
        f"「小さくするもの」に{'と'.join(terms)}を足し"
    ]
    message = (f"{head}学習で 1 つに決まる値にしてください。"
               f"{'、'.join(lines)}てください。"
               f"{BEGUN.format(unsure) if unsure else ''}")
    shown = reading.lines["uses", name][1]
    example = titled(reading, "uses", name, like_written(
        swapped(tree, names), shown
    )) if any(not part.row for part in found) else ""

    return message, example


def sloped_message(
    checker: "Checker", name: str, tree: ast.expr, found: list[Pooled]
) -> tuple[str, str]:
    """
    件をまとめた値を微分する使う値に, 合計の微分に直すように伝える文を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    tree: ast.expr
        使う値の構文木
    found: list[Pooled]
        微分する, 件をまとめた値

    Returns
    ----------
    message: str
        直す所の文
    example: str
        直した行 (合計に書き直せないか, 途中の量の行に書いていれば空)
    """
    reading = checker.reading
    totals = [summed(checker, part.node) for part in found]
    told = "と".join(f"「{written(part.node)}」" for part in found)
    counts = "と".join(dict.fromkeys(
        str(count) for text, count in totals if text and count > 1
    ))
    kept = (
        f"1 件の中の {counts} 個の値でも割っているので、合計を {counts} で割る"
        "と、1 件だけを渡したときと同じ大きさになります。"
    ) if counts else ""
    message = (f"{told}の微分は、一緒に渡した件の数で変わるので、1 件だけを渡す"
               "推論の段階では答えが変わります。合計 (sum) を微分すると、1 件ご"
               f"との傾きになります。{kept}")
    example = titled(reading, "uses", name, like_written(
        swapped(tree, {id(part.node): text
                       for part, (text, _) in zip(found, totals)}),
        reading.lines["uses", name][1]
    )) if all(text and not part.row
              for part, (text, _) in zip(found, totals)) else ""

    return message, example


def summed(checker: "Checker", node: ast.expr) -> tuple[str, int]:
    """
    件の平均を, 1 件だけのときに同じ値になる合計に書き直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    node: ast.expr
        件をまとめる関数の呼び出し. 例: mean(A(x)^2), mse(A(x), y)

    Returns
    ----------
    text: str
        合計の式. 例: sum(A(x)^2) / 3 (合計で書けない関数なら空)
    count: int
        1 件の中の, 割っていた値の数 (割っていないか, 分からなければ 1)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    inner, text = averaged_part(checker, shapes, node)
    if inner is None or is_call(node, "sum"):
        return "", 1
    options = [f"{item.arg}={written(item.value)}" for item in node.keywords]
    text = f"sum({', '.join([text, *options])})"
    sizes = [size for size in shapes.tree(inner) or [None]
             if not is_rows(size)]
    count = 1 if options or None in sizes else math.prod(sizes)
    text += f" / {count}" if count > 1 else ""

    return text, count


def averaged_part(
    checker: "Checker", shapes: Shapes, node: ast.expr
) -> tuple[Optional[ast.expr], str]:
    """
    平均か合計を取る前の, 要素ごとの値の式を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        件をまとめる関数の呼び出し. 例: mean(A(x)^2), mse(A(x), y)

    Returns
    ----------
    inner: Optional[ast.expr]
        要素ごとの値と同じ大きさの構文木 (要素ごとの式に書き直せない関数なら
        None)
    text: str
        要素ごとの値の式. 例: A(x)^2, (A(x) - y)^2
    """
    if is_call(node, "mean") or is_call(node, "sum"):
        return node.args[0], written(node.args[0])
    if not is_call(node, "mse") and not is_call(node, "mae"):
        return None, ""
    inner = ast.BinOp(node.args[0], ast.Sub(), node.args[1])
    waves = complex_names(shapes, {
        key for key, trait in checker.traits.items() if trait.get("complex")
    })
    turned = node.func.id == "mae" or is_complex(
        checker.reading, inner, waves
    )
    text = f"abs({written(inner)})" if turned else f"({written(inner)})"
    text += "^2" if node.func.id == "mse" else ""

    return inner, text


def lost_slopes(
    shapes: Shapes, tree: ast.expr, found: list[Pooled]
) -> list[ast.expr]:
    """
    件をまとめた値を 1 つに決まる値に替えると, 微分が 0 になる項を集める関数

    d(log(mean(f(x))), x) の平均を求める値に替えると, x を使わない式の微分にな
    り, 学習は終わっても, 答えが全て 0 になる

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        使う値の構文木
    found: list[Pooled]
        件をまとめている所

    Returns
    ----------
    lost: list[ast.expr]
        微分する式の項. 例: log(mean(f(x)))
    """
    rows = shapes.book.rows
    parts = {id(part.node) for part in found
             if gathers(shapes, part.node) or averages(shapes, part.node)}
    used = {name for word in formula_names(tree)
            for name in shapes.book.reach(word) if name in rows}
    lost = []
    for item in (tree, *(rows[name] for name in sorted(used))):
        for call in ast.walk(item):
            if not is_call(call, "d") or len(call.args) < 2:
                continue
            goal = written(call.args[1])
            lost += [
                term for term in added_terms(shapes, call.args[0], goal)
                if needs(shapes, term, goal, set())
                and not needs(shapes, term, goal, parts)
            ]

    return lost


def added_terms(shapes: Shapes, tree: ast.expr, goal: str) -> list[ast.expr]:
    """
    式を, 足し引きしている項に分ける関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        微分する式
    goal: str
        微分する名前 (その行の式まではたどらない)

    Returns
    ----------
    terms: list[ast.expr]
        途中の量の行までたどった項
    """
    terms, waiting, seen = [], [tree], {goal}
    while waiting:
        node = waiting.pop(0)
        if isinstance(node, ast.UnaryOp):
            waiting.insert(0, node.operand)
        elif isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub)
        ):
            waiting[:0] = [node.left, node.right]
        elif isinstance(node, ast.Name) and node.id not in seen and (
            node.id in shapes.book.rows
        ):
            seen.add(node.id)
            waiting.insert(0, shapes.book.rows[node.id])
        else:
            terms.append(node)

    return terms


def needs(
    shapes: Shapes, tree: ast.expr, goal: str, skipped: set[int]
) -> bool:
    """
    式の値が, 決めた所を除いても, 名前の値で変わるかを返す関数 (途中の量と繰り返
    しもたどる)

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木
    goal: str
        名前
    skipped: set[int]
        除く構文木の番号 (id)

    Returns
    ----------
    needed: bool
        変わるなら True
    """
    book = shapes.book
    waiting, seen = [tree], set()
    while waiting:
        node = waiting.pop()
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Name):
            if node.id == goal:
                return True
            if node.id in seen:
                continue
            seen.add(node.id)
            if node.id in book.rows:
                waiting.append(book.rows[node.id])
            elif node.id in book.owners:
                loop = book.owners[node.id]
                waiting += [*loop.starts.values(), *loop.nexts.values()]
        waiting += ast.iter_child_nodes(node)

    return False


def alone_line(
    checker: "Checker", name: str, tree: ast.expr, found: list[Pooled],
    lost: list[ast.expr]
) -> tuple[str, str]:
    """
    1 件の中だけでまとめてから, 全ての件を合計して微分する書き方を伝える関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    tree: ast.expr
        その構文木
    found: list[Pooled]
        件をまとめている所
    lost: list[ast.expr]
        微分する式の項. 例: log(mean(f(x)))

    Returns
    ----------
    way: str
        書き方の文
    example: str
        直した行 (途中の量の行に書いているか, 書き直せなければ空)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    texts = {id(part.node): alone(checker, shapes, part.node)
             for part in found}
    example = ""
    if all(texts.values()) and not any(part.row for part in found):
        changed = swapped(tree, {
            id(term): f"sum({swapped(term, texts)})" for term in lost
        })
        made = parse_formula(changed, reading.models, mixed=True)
        if not pooled_parts(shapes, made):
            example = titled(reading, "uses", name, like_written(
                written(made), reading.lines["uses", name][1]
            ))
    way = ("平均や合計は、まず 1 件の中だけで取ってください。それを全ての件で合"
           "計 (sum) してから微分すると、1 件ごとの傾きになります。")
    way += "" if example else (
        "例えば、d(log(mean(z^2)), x) は、d(sum(log(mean(z^2, dim=1))), x) と"
        "書きます。"
    )

    return way, example


def alone(checker: "Checker", shapes: Shapes, node: ast.expr) -> str:
    """
    全ての件の平均か合計を, 1 件の中だけの平均か合計に書き直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        件をまとめる関数の呼び出し

    Returns
    ----------
    text: str
        例: mean(A(x)^2) なら mean(A(x)^2, dim=1) (軸を決めた計算か, 大きさが分か
        らなければ空)
    """
    inner, text = averaged_part(checker, shapes, node)
    sizes = (shapes.tree(inner) or []) if inner is not None else []
    if node.keywords or not sizes or not is_rows(sizes[0]) or not all(
        isinstance(size, int) for size in sizes[1:]
    ):
        return ""
    if len(sizes) == 1:
        # 1 件に 1 つの値なので, まとめる軸が無い
        return f"({text})"
    if len(sizes) > 2:
        text = f"reshape({text}, -1, {math.prod(sizes[1:])})"
    text = f"{'sum' if is_call(node, 'sum') else 'mean'}({text}, dim=1)"

    return text


def pooled_parts(shapes: Shapes, tree: ast.expr) -> list[Pooled]:
    """
    式と, その計算に使う途中の量から, 件をまとめている所を集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        使う値の構文木

    Returns
    ----------
    found: list[Pooled]
        まとめている所 (書いた順. 繰り返しの中は見ない). d(sum(f(x)), x) の合計
        は, 微分すると 1 件ずつの値に戻るので除く. 0 を掛けて大きさだけを使う値
        も, 答えに関わらないので除く
    """
    found: list[Pooled] = []
    seen: set[str] = set()
    waiting: list[tuple[ast.AST, str, bool]] = [(tree, "", False)]
    while waiting:
        node, row, sloped = waiting.pop(0)
        if isinstance(node, ast.Name):
            if node.id in shapes.book.rows and node.id not in seen:
                seen.add(node.id)
                waiting.append((shapes.book.rows[node.id], node.id, sloped))
            continue
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and (
            0 in (constant_number(node.left), constant_number(node.right))
        ):
            continue
        mixed = mixes(shapes, node)
        part = Pooled(node, row) if mixed else pooled_part(shapes, node, row)
        if part is not None and sloped and not mixed:
            part = None if is_call(node, "sum") or is_call(
                node, "einsum"
            ) else Pooled(node, row, sloped=True)
        if part is not None:
            found.append(part)
            continue
        slope = is_call(node, "d")
        waiting[:0] = [
            (child, row, slope and child is node.args[0]
             or sloped and keeps_slope(shapes, node, child))
            for child in ast.iter_child_nodes(node)
        ]

    return found


def keeps_slope(shapes: Shapes, node: ast.AST, child: ast.AST) -> bool:
    """
    合計を使う計算が, 微分すると 1 件ずつの値に戻るままかを返す関数

    合計を足し引きするか, 決まった数を掛けるだけなら, 1 件の傾きは, ほかの件の値に
    も渡した件の数にも依らない. 例: d(sum(f(x)) / 2, x)

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        微分する式の部分
    child: ast.AST
        その中の, 合計を使う側

    Returns
    ----------
    kept: bool
        そのままなら True. 2 つの合計を掛ける式や, 合計を 2 乗する式では False
    """
    if isinstance(node, ast.UnaryOp):
        return True
    if isinstance(node, ast.Subscript):
        return child is node.value
    if isinstance(node, ast.Call):
        return node.func.id in ("sum", "mean") and child is node.args[0] and (
            not gathers(shapes, node)
        )
    if not isinstance(node, ast.BinOp):
        return False
    if isinstance(node.op, (ast.Add, ast.Sub)):
        return True
    other = node.right if child is node.left else node.left
    sizes = shapes.tree(other) if isinstance(node.op, ast.Mult) or (
        isinstance(node.op, ast.Div) and child is node.left
    ) else None
    kept = sizes is not None and not any(map(is_rows, sizes)) and (
        not pooled_parts(shapes, other)
    )

    return kept


def pooled_part(
    shapes: Shapes, node: ast.AST, row: str
) -> Optional[Pooled]:
    """
    構文木 1 つが, 件をまとめる計算かを調べる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        構文木
    row: str
        書いた途中の量の名前

    Returns
    ----------
    part: Optional[Pooled]
        まとめている所 (平均なら, 平均を取る値と重みも. まとめていなければ
        None)
    """
    if gathers(shapes, node):
        keeps = node.func.id == "mean" and is_even(node)
        return Pooled(node, row, node.args[0] if keeps else None)
    lines = row_letters(shapes, node)
    if averages(shapes, node) or lines and not (
        lines & set(node.args[0].value.split("->")[1])
    ):
        return Pooled(node, row)

    # sum(値 * 重み, dim=0) / sum(重み) は, 重みの付いた平均
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
        return None
    above, below = (opened_row(shapes, side)
                    for side in (node.left, node.right))
    if not all(gathers(shapes, side) and is_even(side)
               and side.func.id in ("sum", "mean") for side in (above, below)):
        return None
    product, weight = above.args[0], below.args[0]
    if above.func.id != below.func.id or not isinstance(
        product, ast.BinOp
    ) or not isinstance(product.op, ast.Mult):
        return None
    for target, other in ((product.left, product.right),
                          (product.right, product.left)):
        if ast.dump(other) == ast.dump(weight) and is_weighted(
            shapes, above, below, target
        ):
            return Pooled(node, row, target, weight)

    return None


def opened_row(shapes: Shapes, node: ast.expr) -> ast.expr:
    """
    途中の量の名前なら, その式を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        式の構文木

    Returns
    ----------
    node: ast.expr
        名前をたどった先の構文木
    """
    while isinstance(node, ast.Name) and node.id in shapes.book.rows:
        node = shapes.book.rows[node.id]

    return node


def is_weighted(
    shapes: Shapes, above: ast.Call, below: ast.Call, target: ast.expr
) -> bool:
    """
    重みを掛けた合計と, 重みの合計の比が, 重みの付いた平均になるかを返す関数

    重みを横に広げて掛けたのに, 重みの合計は広げる前のまま取ると, 比は平均より大
    きくなる

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    above: ast.Call
        重みを掛けた値の合計か平均
    below: ast.Call
        重みの合計か平均
    target: ast.expr
        重みを掛ける前の値

    Returns
    ----------
    weighted: bool
        同じ数の値をまとめていれば True
    """
    value, weight = shapes.tree(target), shapes.tree(below.args[0])
    if not value or not weight:
        return False
    listed = [any(item.arg == "dim" for item in call.keywords)
              for call in (above, below)]
    single = all(size == 1 for size in weight[1:])
    if listed[0]:
        weighted = listed[1] or single
    else:
        weighted = not listed[1] and (
            value == weight or above.func.id == "mean"
        )

    return weighted


def is_call(node: ast.AST, name: str) -> bool:
    """
    決めた関数の呼び出しかを返す関数

    Parameters
    ----------
    node: ast.AST
        構文木
    name: str
        関数の名前

    Returns
    ----------
    found: bool
        その関数の呼び出しなら True
    """
    found = isinstance(node, ast.Call) and node.func.id == name

    return found


def gathers(shapes: Shapes, node: ast.AST) -> bool:
    """
    件の軸をまとめる関数の呼び出しかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        構文木

    Returns
    ----------
    found: bool
        まとめる軸に件の軸が入っていれば True (大きさが分からなければ False)
    """
    if not isinstance(node, ast.Call) or node.func.id not in REDUCED or (
        len(node.args) != 1
    ):
        return False
    sizes = shapes.tree(node.args[0])
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    axis = None if dim is None else shapes.count(dim, signed=True)
    if not sizes or dim is not None and (
        axis is None or not -len(sizes) <= axis < len(sizes)
    ):
        return False
    found = any(map(is_rows, sizes if dim is None else [sizes[axis]]))

    return found


def averages(shapes: Shapes, node: ast.AST) -> bool:
    """
    2 つの値の違いを, 全ての件で平均する関数の呼び出しかを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        構文木

    Returns
    ----------
    found: bool
        比べる値に件が並んでいれば True (大きさが分からなければ False)
    """
    found = isinstance(node, ast.Call) and node.func.id in COMPARED and any(
        any(map(is_rows, shapes.tree(value) or [])) for value in node.args[:2]
    )

    return found


def row_letters(shapes: Shapes, node: ast.AST) -> set[str]:
    """
    einsum で, 件の並ぶ軸に付けた文字を集める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        構文木

    Returns
    ----------
    letters: set[str]
        例: einsum('ij,kj->i', A(x), x) なら i と k (einsum でないか, 件の並ぶ値
        が無ければ空)
    """
    if not is_call(node, "einsum"):
        return set()
    terms = node.args[0].value.replace(" ", "").split("->")[0].split(",")
    letters = {
        letter for term, value in zip(terms, node.args[1:])
        for letter, size in zip(term, shapes.tree(value) or [])
        if is_rows(size)
    }

    return letters


def paired_rows(shapes: Shapes, node: ast.expr) -> str:
    """
    全ての件どうしを掛けて足す einsum を, 同じ件どうしを掛ける式に直す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        件をまとめている式

    Returns
    ----------
    text: str
        例: einsum('ij,kj->i', a, b) なら einsum('ij,ij->i', a, b) (件の軸を 1 つ
        だけ残す einsum でなければ空)
    """
    letters = row_letters(shapes, node)
    if len(letters) < 2:
        return ""
    before, after = node.args[0].value.replace(" ", "").split("->")
    kept = [letter for letter in after if letter in letters]
    if len(kept) != 1:
        return ""
    named = "".join(kept[0] if letter in letters else letter
                    for letter in before)
    text = written(ast.Call(
        node.func, [ast.Constant(f"{named}->{after}"), *node.args[1:]], []
    ))

    return text


def mixes(shapes: Shapes, node: ast.AST) -> bool:
    """
    件の間で並べ替えるか, 足し合わせるか, 決まった件を選ぶ計算かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        構文木

    Returns
    ----------
    mixed: bool
        そうなら True. 例: sort(z, dim=0), transpose(z) @ z, z[0], z[2:5],
        einsum('ij,kj->i', z, z) (大きさが分からなければ False)
    """
    if len(row_letters(shapes, node)) > 1:
        # 違う文字を付けた件どうしは, 全ての組で掛ける
        return True
    picked, axis = None, -1
    if isinstance(node, ast.Call) and node.func.id in ALONG:
        picked = node.args[0]
        axis = next((shapes.count(item.value, signed=True)
                     for item in node.keywords if item.arg == "dim"), -1)
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        picked = node.left
    elif isinstance(node, ast.Subscript):
        index = node.slice
        first = index.elts[0] if isinstance(index, ast.Tuple) else index
        low, high = (constant_number(end) if end else None for end in (
            (first.lower, first.upper) if isinstance(first, ast.Slice)
            else (first, None)
        ))
        # z[:8] のように始めから選ぶ範囲は, 1 件だけでもその件の値になる
        picked, axis = (node.value, 0) if low or high == 1 or (
            low is not None and not isinstance(first, ast.Slice)
        ) else (None, 0)
    sizes = None if picked is None else shapes.tree(picked)
    if not sizes or axis is None or not -len(sizes) <= axis < len(sizes):
        return False

    return is_rows(sizes[axis])


def is_even(node: ast.Call) -> bool:
    """
    まとめた値を, 元の値から件ごとに引ける形かを返す関数

    Parameters
    ----------
    node: ast.Call
        件の軸をまとめる関数の呼び出し

    Returns
    ----------
    even: bool
        全体をまとめるか, 先頭の軸だけをまとめれば True
    """
    dim = next((item.value for item in node.keywords if item.arg == "dim"),
               None)
    even = dim is None or isinstance(dim, ast.Constant) and dim.value == 0

    return even


def settled_rows(
    checker: "Checker", shapes: Shapes, found: list[Pooled]
) -> Optional[tuple[dict[int, str], list[str], list[tuple[str, str]],
                    list[str], str]]:
    """
    件をまとめた値を, 求める値にして学ぶ行を作る関数

    重みの付いた平均は, 重みを掛けた差の 2 乗が一番小さくなる値. 学習するモデル
    が出す値は, 平均の方へ引かれないように stop で止める. 0 から離れた値の列の平
    均は, 0 から学び始めると学習が終わるまでに届かないので, 大体の平均から始める.
    複素数の平均は, 差の大きさの 2 乗が一番小さくなる複素数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shapes: Shapes
        名前ごとの大きさ
    found: list[Pooled]
        まとめている所

    Returns
    ----------
    rows: Optional[tuple[dict[int, str], list[str], list[tuple[str, str]],
                         list[str], str]]
        替える構文木の番号から名前, 足す「式で使うもの」の行, 替える行の前と
        後, 足す「小さくするもの」の行, 大体の平均が分からない初めの行 (無けれ
        ば空). 平均でない所があるか, 大きさが分からなければ None
    """
    reading = checker.reading
    learned = {*reading.models, *reading.unknowns}
    apart = [part for part in found if not is_whole(shapes, part)]
    marks = itertools.count(1) if len(apart) > 1 else itertools.chain(
        [""], itertools.count(2)
    )
    free = (f"平均{mark}" for mark in marks)
    names, added, changed, terms, unsure = {}, [], [], [], ""
    waves = complex_names(shapes, {key for key, trait in checker.traits.items()
                                   if trait.get("complex")})
    for part in found:
        sizes = shapes.tree(part.node)
        if part.target is None or sizes is None or not all(
            isinstance(size, int) for size in sizes
        ):
            return None
        whole = is_whole(shapes, part)
        name = part.row if whole else next(
            name for name in free
            if name not in checker.names and name not in reading.terms
        )
        row = f"{name}: 求める" + (f" {size_text(sizes)}" if sizes else "")
        turning = is_complex(reading, part.target, waves)
        row += (", 複素数" if sizes else " 複素数") if turning else ""
        level = usual_level(checker, opened_row(shapes, part.target))
        if level is None:
            unsure = unsure or row
        elif level:
            row += f", 始め {level}"
        if whole:
            changed.append((row_text(reading, name), row))
        else:
            names[id(part.node)] = name
            added.append(f"「{row}」")
        held = f"stop({written(part.target)})" if learned & used_names(
            part.target, shapes.book
        ) else bracketed(part.target)
        weight = "" if part.weight is None else f"{bracketed(part.weight)} * "
        gap = f"{'abs' if turning else ''}({held} - {name})^2"
        terms.append(f"「{name}を求める: mean({weight}{gap})」")

    # 式の一部でまとめている途中の量は, その所だけを名前に替える
    for row in dict.fromkeys(part.row for part in apart if part.row):
        before = row_text(reading, row)
        after = like_written(swapped(shapes.book.rows[row], names), before)
        changed.append((before, f"{row} = {after}"))

    return names, added, changed, terms, unsure


def usual_level(checker: "Checker", target: ast.expr) -> Optional[int]:
    """
    平均を取る値の, 大体の平均を返す関数

    Parameters
    ----------
    checker: Checker
        データの形と, 列の大体の平均を持つもの
    target: ast.expr
        平均を取る値の構文木

    Returns
    ----------
    level: Optional[int]
        数の列か, その前後の行の値なら, 列の大体の平均 (0 に近ければ 0). ほかの
        値か, 列の記録が無ければ None
    """
    if checker.levels is None or not isinstance(target, ast.Name):
        return None
    name = target.id
    column = checker.reading.rows.get(name, {}).get("data", name)
    level = checker.levels.get(column, 0) if (
        checker.data.get(column) == [1]
    ) else None

    return level


def is_whole(shapes: Shapes, part: Pooled) -> bool:
    """
    途中の量の行の式の全体が, 件をまとめている所かを返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    part: Pooled
        件をまとめている所

    Returns
    ----------
    whole: bool
        「名前 = 平均」の行なら True
    """
    whole = bool(part.row) and shapes.book.rows[part.row] is part.node

    return whole


def row_text(reading: Reading, name: str) -> str:
    """
    途中の量を書いた行を, 書いたとおりに返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        途中の量の名前

    Returns
    ----------
    text: str
        書いた行
    """
    text = reading.lines["names", name][1].strip()

    return text


def bracketed(node: ast.expr) -> str:
    """
    ほかの値と掛けたり引いたりできるように, 要るときだけ括弧で囲む関数

    Parameters
    ----------
    node: ast.expr
        式の部分

    Returns
    ----------
    text: str
        式の文字
    """
    text = written(node)
    if isinstance(node, (ast.BinOp, ast.Compare, ast.UnaryOp)):
        text = f"({text})"

    return text
