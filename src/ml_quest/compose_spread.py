# 役割「式で組み立てる」の, 番号を続けて選びながら, 選び方を学ぶ課題の確かめ.
# 選ぶ確率を散らす式も温度も書いていなければ, 早いうちに同じ番号ばかりを選ぶ
# ようになることがあるので, 足す行の例を出して確認を求める
import ast
from typing import Optional

from ml_quest.compose_lines import Fault
from ml_quest.compose_moments import every_part, learned_names, names_in
from ml_quest.compose_search import is_searched
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_book import PROGRESS, Book
from ml_quest.formula_syntax import parse_formula

# 足す行の名前と, 確率の log に付ける名前 (使ってあれば, 後ろに番号を付ける)
SPREAD, LOG = "散らす", "確率のlog"

# 確率を散らす式の重み. 報酬が 1 くらいの大きさの課題 (三目並べ) で確かめた値
STRENGTH = 0.2


def spread_note(shapes: Shapes) -> Optional[Fault]:
    """
    番号を続けて選びながら学ぶ課題で, 選ぶ確率を散らす行を勧める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    note: Optional[Fault]
        確認を求める所 (勧めなくてよければ None)
    """
    # 文の課題の学び方は, 別の部品が確かめる
    reading, book = shapes.reading, shapes.book
    if reading.sequences or is_searched(reading):
        return None

    learned = learned_names(reading, book)
    trees = {name: parse_formula(item["formula"], reading.models)
             for name, item in reading.terms.items()}
    if any(is_spread(part, book) for tree in trees.values()
           for part in every_part(tree, book)):
        return None

    found = {name: chosen_log(tree, book, learned)
             for name, tree in trees.items()
             if chooses_in_turn(tree, book, learned)}
    note = next((spread_row(shapes, name, log)
                 for name, log in found.items() if log is not None), None)

    return note


def spread_row(shapes: Shapes, name: str, log: ast.Call) -> Fault:
    """
    書いてある名前を使って, 確率を散らす行の例を出す, 確認を求める所を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    name: str
        選び方を学ぶ, 小さくする式の名前
    log: ast.Call
        選ぶ確率の log を計算する所

    Returns
    ----------
    note: Fault
        確認を求める所
    """
    reading, book = shapes.reading, shapes.book
    taken = {*reading.terms, *reading.places, *reading.constants,
             *reading.unknowns, *reading.models, *shapes.data, *book.rows,
             *book.owners}
    named = next((row for row, tree in book.rows.items()
                  if ast.dump(tree) == ast.dump(log)), "")
    value = named or free_name(LOG, taken)
    first = "" if named else (
        f"先に、「式で使うもの」に「{value} = {ast.unparse(log)}」を足します。"
    )
    axis = next((ast.unparse(item.value) for item in log.keywords
                 if item.arg == "dim"), "-1")
    moves = reading.terms[name].get("moves")
    title = free_name(SPREAD, taken) + (
        f" ({'、'.join(moves)} だけ)" if moves else ""
    )
    number, shown = reading.lines["terms", name]
    message = (
        f"「{name}」は、続けて選んだ番号の結果から、選び方を学びます。選ぶ確"
        "率を散らす式が無いと、早いうちに同じ番号ばかりを選ぶようになり、ほか"
        "の番号の良さを学べないことがあります。始めに強く散らし、学習が進むほ"
        f"ど弱める式を足すと、防げることがあります。{STRENGTH} は報酬が 1 くら"
        "いのときの強さなので、報酬の大きさに合わせて変えます。"
        f"{first}この行を残したまま、1 行足して、"
    )
    spread = f"mean(sum(exp({value}) * {value}, dim={axis}))"
    note = Fault("terms", number, shown, message, (
        f"{title}: {STRENGTH} * (1 - {PROGRESS}) * {spread}"
    ))

    return note


def free_name(name: str, taken: set[str]) -> str:
    """
    まだ使っていない名前を作る関数

    Parameters
    ----------
    name: str
        付けたい名前
    taken: set[str]
        使ってある名前

    Returns
    ----------
    free: str
        付けたい名前か, その後ろに 2 からの番号を付けた名前
    """
    free, number = name, 2
    while free in taken:
        free, number = f"{name}{number}", number + 1

    return free


def outer_parts(tree: ast.expr, book: Book) -> list[ast.expr]:
    """
    式の計算に要る式を, 途中の量だけをたどって集める関数

    繰り返しの状態の先はたどらないので, その場で計算する式だけが残る

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    parts: list[ast.expr]
        渡した式と, たどった途中の量の構文木
    """
    parts, seen, waiting = [], set(), [tree]
    while waiting:
        part = waiting.pop()
        parts.append(part)
        found = [name for name in sorted(names_in([part]) - seen)
                 if name in book.rows]
        seen.update(found)
        waiting += [book.rows[name] for name in found]

    return parts


def uses_learned(tree: ast.expr, book: Book, learned: set[str]) -> bool:
    """
    学習中のモデルの出力から, その場で計算する式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習中のモデルの名前

    Returns
    ----------
    uses: bool
        学習中のモデルを使えば True (繰り返しの状態を通して使うだけなら False)
    """
    uses = bool(names_in(outer_parts(tree, book)) & learned)

    return uses


def value_of(tree: ast.expr, book: Book) -> ast.expr:
    """
    途中の量の名前と, 番号で取り出す書き方と, 符号を外した, 元の式を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    value: ast.expr
        元の式の構文木
    """
    value = tree
    while True:
        if isinstance(value, ast.Name) and value.id in book.rows:
            value = book.rows[value.id]
        elif isinstance(value, ast.Subscript):
            value = value.value
        elif isinstance(value, ast.UnaryOp):
            value = value.operand
        else:
            break

    return value


def called(tree: ast.expr, book: Book) -> tuple[str, list[ast.expr]]:
    """
    元の式が関数の呼び出しなら, その名前と渡す値を返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    name: str
        関数の名前 (呼び出しでなければ空)
    given: list[ast.expr]
        渡す値の構文木
    """
    value = value_of(tree, book)
    name, given = (value.func.id, value.args) if isinstance(
        value, ast.Call
    ) else ("", [])

    return name, given


def is_log(tree: ast.expr, book: Book) -> bool:
    """
    確率の log の式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    log: bool
        log_softmax か, softmax の log なら True
    """
    name, given = called(tree, book)
    log = name == "log_softmax" or name == "log" and any(
        called(node, book)[0] == "softmax" for node in ast.walk(given[0])
        if isinstance(node, (ast.Call, ast.Name, ast.Subscript))
    )

    return log


def is_share(tree: ast.expr, book: Book) -> bool:
    """
    確率の式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    share: bool
        softmax か, 確率の log を exp に渡した式なら True
    """
    name, given = called(tree, book)
    share = name == "softmax" or name == "exp" and is_log(given[0], book)

    return share


def factors(tree: ast.expr) -> list[ast.expr]:
    """
    掛け算でつないだ式を, 1 つずつに分ける関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    parts: list[ast.expr]
        掛け合わせる式
    """
    joined = isinstance(tree, ast.BinOp) and isinstance(
        tree.op, (ast.Mult, ast.MatMult)
    )
    parts = [*factors(tree.left), *factors(tree.right)] if joined else [tree]

    return parts


def is_spread(tree: ast.expr, book: Book) -> bool:
    """
    確率と, 確率の log を掛ける所 (エントロピー) が中にあるかを返す関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    spread: bool
        掛け算か, einsum などに一緒に渡す所があれば True
    """
    groups = [node.args if isinstance(node, ast.Call) else factors(node)
              for node in ast.walk(tree)
              if isinstance(node, (ast.Call, ast.BinOp))]
    spread = any(
        any(is_share(part, book) for part in group)
        and any(is_log(part, book) for part in group) for group in groups
    )

    return spread


def chosen_log(
    tree: ast.expr, book: Book, learned: set[str]
) -> Optional[ast.Call]:
    """
    学習中のモデルの点数から, 選ぶ確率の log を計算する所を探す関数

    Parameters
    ----------
    tree: ast.expr
        小さくする式の構文木
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習中のモデルの名前

    Returns
    ----------
    log: Optional[ast.Call]
        log_softmax の呼び出し (無いか, 繰り返しの中にしか無ければ None)
    """
    log = next((
        node for part in outer_parts(tree, book) for node in ast.walk(part)
        if isinstance(node, ast.Call) and node.func.id == "log_softmax"
        and uses_learned(node, book, learned)
    ), None)

    return log


def chooses_in_turn(tree: ast.expr, book: Book, learned: set[str]) -> bool:
    """
    学習中のモデルの点数から, 番号を続けて選んだ結果を使う式かを返す関数

    Parameters
    ----------
    tree: ast.expr
        小さくする式の構文木
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習中のモデルの名前

    Returns
    ----------
    chooses: bool
        繰り返しの中で pick で選べば True. 1 回だけ選ぶ課題と, 選ぶ点数に温度を
        掛けた課題では False
    """
    used = names_in(every_part(tree, book))
    scores = [
        node.args[0] for loop in book.loops.values()
        if loop.steps > 1 and used & {*loop.nexts}
        for following in loop.nexts.values()
        for part in outer_parts(following, book) for node in ast.walk(part)
        if isinstance(node, ast.Call) and node.func.id == "pick"
        and uses_learned(node, book, learned)
    ]
    chooses = bool(scores) and not any(
        is_tempered(score, book, learned) for score in scores
    )

    return chooses


def is_tempered(score: ast.expr, book: Book, learned: set[str]) -> bool:
    """
    選ぶ点数に, 散らし方を変える温度が掛かっているかを返す関数

    Parameters
    ----------
    score: ast.expr
        pick に渡す点数の構文木
    book: Book
        途中の量と繰り返しの式
    learned: set[str]
        学習中のモデルの名前

    Returns
    ----------
    tempered: bool
        モデルの点数をほかの数で割るか掛けるか, 学習の進み具合を使えば True
    """
    value = value_of(score, book)
    if PROGRESS in names_in(outer_parts(value, book)):
        return True
    if isinstance(value, ast.Call):
        inner = value.args[:1] if value.func.id in (
            "log_softmax", "softmax", "log"
        ) else []
        scaled = False
    elif isinstance(value, ast.BinOp):
        inner = [side for side in (value.left, value.right)
                 if uses_learned(side, book, learned)]
        scaled = isinstance(value.op, (ast.Mult, ast.Div)) and len(inner) == 1
    else:
        inner, scaled = [], False
    tempered = scaled or any(is_tempered(part, book, learned)
                             for part in inner)

    return tempered
