# 役割「式で組み立てる」の, 学習の途中のどの時点の結果を残すかの確かめ. 「最良の
# 時点を選ぶ」を使えない課題は, 書き出す前に伝える. ML-Found が学習の前に測って決
# める所は, 止めずに確認を求める
import ast
from typing import Iterable, Mapping, Optional

from ml_quest.compose_joined import has_rows
from ml_quest.compose_lines import (
    BEST_MARK, Fault, LineError, Reading, measure_of, plain_line, split_note,
    split_outside, split_title, without_note
)
from ml_quest.compose_search import is_searched
from ml_quest.compose_shapes import Shapes
from ml_quest.compose_starts import starts_count
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import DRAWS, parse_formula, relation_of

# 印を消した後の行が, 結果の表に残ることの説明
KEPT = "消しても、この値は結果の表に出ます。"

# 途中の時点を選ぶ値の行に付ける印
CHOOSES = "最良の時点を選ぶ"

# 学習中のモデルの出力から pick で選んだ番号の呼び名
PICKED = "学習中のモデルが選んだ番号"


def limits_of(reading: Reading) -> list[str]:
    """
    守る条件の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    limits: list[str]
        =, <=, >= のある式の名前
    """
    limits = [name for name, item in reading.terms.items()
              if relation_of(parse_formula(item["formula"], reading.models))]

    return limits


def steady_limits(
    reading: Reading, used: Mapping[tuple[str, str], set[str]],
    data: Iterable[str]
) -> list[str]:
    """
    学習の間いつも同じ条件になる, 守る条件の名前を返す関数

    1 つでもあると, ML-Found は最後の時点の結果を使うと決めていて, 最良の時点を
    選ぶ設定を断る

    Parameters
    ----------
    reading: Reading
        読んだ行
    used: Mapping[tuple[str, str], set[str]]
        欄 (terms か measures) と式の名前から, 式の計算に要る全ての名前
    data: Iterable[str]
        データの名前

    Returns
    ----------
    steady: list[str]
        範囲の点, モデル, データ, 文, 更新のたびに引く乱数のどれも使わない条件
    """
    moving = {*reading.places, *reading.models, *data, *DRAWS, *(
        name + ending for name in reading.sequences
        for ending in ("", "_mask", "_labels")
    )}
    steady = [name for name in limits_of(reading)
              if not used["terms", name] & moving]

    return steady


def growing_limits(
    shapes: Shapes, used: Mapping[tuple[str, str], set[str]]
) -> list[str]:
    """
    ML-Found が, 守らせる強さを学習しながら上げることのある条件の名前を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    used: Mapping[tuple[str, str], set[str]]
        欄 (terms か measures) と式の名前から, 式の計算に要る全ての名前

    Returns
    ----------
    growing: list[str]
        小さくする式と一緒に書いた, 重みの無い条件. 1 件ごとにデータと等しくす
        る条件は, 測った値に合わせる式として扱われるので除く
    """
    reading, data = shapes.reading, {*shapes.data}
    limits = limits_of(reading)
    special = (
        is_searched(reading) or reading.sequences or starts_count(reading) > 1
        or any("stop" in used["terms", name] for name in reading.terms)
    )
    if special or len(limits) == len(reading.terms):
        return []
    growing = []
    for name in limits:
        item = reading.terms[name]
        tree = parse_formula(item["formula"], reading.models)
        fitted = relation_of(tree) == "==" and used["terms", name] & data and (
            any(has_rows(shapes, side, 0)
                for side in (tree.left, *tree.comparators))
        )
        if "weight" not in item and not fitted:
            growing.append(name)

    return growing


def unmarked(reading: Reading, name: str) -> str:
    """
    「最良の時点を選ぶ」だけを消した行の例を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        「最良の時点を選ぶ」と書いた値の名前

    Returns
    ----------
    example: str
        直した行
    """
    number, shown = reading.lines["measures", name]
    title, formula = split_title(plain_line(shown), number)
    example = f"{without_note(title, BEST_MARK)}: {formula}"

    return example


def moment_faults(
    reading: Reading, steady: list[str]
) -> list[tuple[str, str, str]]:
    """
    「最良の時点を選ぶ」と書いた行の, 直す所を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ほかに直す所の無いもの)
    steady: list[str]
        学習の間いつも同じ条件になる, 守る条件の名前

    Returns
    ----------
    faults: list[tuple[str, str, str]]
        値の名前, 直す所の文, 直した行の例 (直す所が無ければ空)
    """
    marked = reading.marked
    if marked and steady:
        faults = [(name, (
            f"守る条件「{steady[0]}」がある課題では、「最良の時点を選ぶ」は使え"
            "ません。学習の途中には、条件を破ったまま値が良くなる時点があるの"
            "で、いつも最後の時点の結果を使います。「最良の時点を選ぶ」を消して"
            f"ください。{KEPT}"
        ), unmarked(reading, name)) for name in marked]
    elif len(marked) > 1:
        first, *others = marked
        number, _ = reading.lines["measures", first]
        faults = [(name, (
            "「最良の時点を選ぶ」を書けるのは 1 行だけです。学習の途中のどの時"
            f"点の結果を残すかは、1 つの値で決めるためです。{number} 行目の「"
            f"{first}」にも書いてあるので、どの値で選ぶかを 1 つに決めて、ほか"
            f"の行からは「最良の時点を選ぶ」を消してください。{KEPT}"
        ), unmarked(reading, name)) for name in others]
    else:
        faults = []

    return faults


def moment_note(growing: list[str]) -> str:
    """
    「最良の時点を選ぶ」が使われないことがある課題で, 確認を求める文を作る関数

    Parameters
    ----------
    growing: list[str]
        守らせる強さを学習しながら上げることのある条件の名前

    Returns
    ----------
    message: str
        どの時点の結果を使うかの文 (条件が無ければ空)
    """
    message = (
        f"守る条件「{growing[0]}」の強さを学習しながら上げるときは、「最良の時"
        "点を選ぶ」を使わず、最後の時点の結果を使います。学習の途中には、条件を"
        "破ったまま値が良くなる時点があるためです。強さを上げるかは、学習の前に"
        "測って決めます。上げないときは、この値が最も良い時点の結果を使います。"
    ) if growing else ""

    return message


def every_part(tree: ast.expr, book: Book) -> list[ast.expr]:
    """
    式の計算に要る全ての式を, 途中の量と繰り返しをたどって集める関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    parts: list[ast.expr]
        渡した式と, たどった式の構文木
    """
    parts, seen, waiting = [], set(), [tree]
    while waiting:
        part = waiting.pop()
        parts.append(part)
        for name in names_in([part]) - seen:
            seen.add(name)
            loop = book.owners.get(name)
            waiting += [book.rows[name]] if name in book.rows else (
                [*loop.starts.values(), *loop.nexts.values()]
                if loop is not None else []
            )

    return parts


def names_in(trees: Iterable[ast.expr]) -> set[str]:
    """
    式に書いた全ての名前を返す関数

    Parameters
    ----------
    trees: Iterable[ast.expr]
        式の構文木

    Returns
    ----------
    names: set[str]
        変数, 関数, モデルの名前
    """
    names = {node.id for tree in trees for node in ast.walk(tree)
             if isinstance(node, ast.Name)}

    return names


def learned_names(reading: Reading, book: Book) -> set[str]:
    """
    学習中のモデルと, その出力に付けた名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        途中の量と繰り返しの式

    Returns
    ----------
    names: set[str]
        固定したモデルと, 別のモデルを追いかけるか写したモデルを除いた名前
    """
    names = {name for name, item in reading.models.items()
             if not any(item.get(key) for key in ("frozen", "follows", "of"))}
    names |= {name for name, owner in book.outputs.items() if owner in names}

    return names


def self_made(tree: ast.expr, book: Book, reading: Reading) -> str:
    """
    学習中のモデルが出した値を, 正解や重みのように使う式かを調べる関数

    選んだ手や目標がモデルと一緒に変わるので, 式の値が小さいことは, モデルが良い
    ことを表さない

    Parameters
    ----------
    tree: ast.expr
        小さくする式の構文木
    book: Book
        途中の量と繰り返しの式
    reading: Reading
        読んだ行

    Returns
    ----------
    source: str
        使う値の呼び名 (使わなければ空)
    """
    learned = learned_names(reading, book)
    followers = {name for name, item in reading.models.items()
                 if item.get("follows")}
    followers |= {name for name, owner in book.outputs.items()
                  if owner in followers}
    parts = every_part(tree, book)
    passed = {id(node) for part in parts for node in passed_through(part)}
    kinds = {
        node.func.id for part in parts for node in ast.walk(part)
        if isinstance(node, ast.Call) and node.func.id in ("pick", "stop")
        and id(node) not in passed
        and names_in(every_part(node, book)) & learned
    }
    if "pick" in kinds:
        source = PICKED
    elif "stop" in kinds:
        source = "学習中のモデルが出して stop で止めた値"
    elif names_in(parts) & followers and names_in(parts) & learned:
        source = "学習中のモデルを追いかけるモデルが出した値"
    else:
        source = ""

    return source


def passed_through(tree: ast.expr) -> list[ast.Call]:
    """
    値だけを置き換えて傾きをそのまま通す書き方 (z + stop(q - z)) の stop を集め
    る関数

    番号に置き換える課題などで使う書き方で, 目標や重みではない

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    calls: list[ast.Call]
        stop の呼び出し
    """
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
            continue
        for call, other in ((node.left, node.right), (node.right, node.left)):
            inner = call.args[0] if isinstance(call, ast.Call) and (
                call.func.id == "stop"
            ) else None
            if isinstance(inner, ast.BinOp) and isinstance(
                inner.op, ast.Sub
            ) and ast.dump(inner.right) == ast.dump(other):
                calls.append(call)

    return calls


def addends(tree: ast.expr) -> list[ast.expr]:
    """
    足し算と引き算でつないだ式を, 1 つずつに分ける関数

    Parameters
    ----------
    tree: ast.expr
        式の構文木

    Returns
    ----------
    parts: list[ast.expr]
        足し合わせる式
    """
    linked = isinstance(tree, ast.BinOp) and isinstance(
        tree.op, (ast.Add, ast.Sub)
    )
    parts = [*addends(tree.left), *addends(tree.right)] if linked else [tree]

    return parts


def choice_note(shapes: Shapes) -> Optional[Fault]:
    """
    小さくする値が良さを表さない課題で, 「最良の時点を選ぶ」を勧める関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)

    Returns
    ----------
    note: Optional[Fault]
        確認を求める所 (勧めなくてよければ None)
    """
    # 条件のある課題と, 式ごとに動かすものを分けた課題では, ML-Found は最後の時点
    # を使う. 文の課題の学び方は, 別の部品が確かめる
    reading, book = shapes.reading, shapes.book
    if reading.best is not None or reading.sequences or limits_of(reading) or (
        is_searched(reading)
    ) or any(item.get("moves") for item in reading.terms.values()):
        return None

    found = [
        (name, self_made(part, book, reading))
        for name, item in reading.terms.items()
        for part in addends(parse_formula(item["formula"], reading.models))
    ]
    term, source = next(
        (item for item in found if item[1] == PICKED),
        next((item for item in found if item[1]), ("", ""))
    )

    # 正解との差も一緒に小さくする課題では, 合計が良さを表す. 番号を選ばせて学習す
    # る課題では, 選び方の散らばりなどを足しても, 合計は良さを表さない
    if not source or source != PICKED and not all(item[1] for item in found):
        return None
    value = "この値" if len(reading.terms) == 1 else "小さくする値の合計"
    reason = (
        f"「{term}」は、{source}から計算するので、小さいほど良いモデルとは限りませ"
        f"ん。今のままだと、{value}が最も小さい時点の結果を使うので、良くなる前のモ"
        "デルが残ることがあります。"
    )
    early = [name for name, item in reading.measures.items()
             if not item.get("final")]
    chosen = next((name for name in early
                   if "better" in reading.measures[name]), None)
    if chosen is not None:
        number, shown = reading.lines["measures", chosen]
        note = Fault("measures", number, shown, (
            f"{reason}「{CHOOSES}」を書くと、「{chosen}」が最も良い時点の結果を使"
            "います。"
        ), marked_row(shown, number))
    elif source != PICKED:
        # 目標にする値を stop で止めただけの課題では, 良さを測る値を求めない
        note = None
    elif early:
        number, shown = reading.lines["measures", early[0]]
        note = Fault("measures", number, shown, (
            f"{reason}「{early[0]}」で選ぶなら、名前の後の括弧に、「大きいほど良い"
            f"」か「小さいほど良い」と、「{CHOOSES}」を書いてください。"
        ))
    else:
        number, shown = reading.lines["terms", term]
        note = Fault("terms", number, shown, (
            f"{reason}「結果の確認に使う値」に、良さを表す値を「成功の割合 (大きい"
            f"ほど良い、{CHOOSES}): mean(…)」のように書いてください。"
        ))

    return note


def marked_row(shown: str, number: int) -> str:
    """
    「最良の時点を選ぶ」を書き足した行の例を作る関数

    Parameters
    ----------
    shown: str
        書いた行
    number: int
        行の番号

    Returns
    ----------
    example: str
        書き足した行
    """
    title, formula = split_title(plain_line(shown), number)
    name, note = split_note(title)
    pieces = [*filter(None, split_outside(note, ",")), CHOOSES]
    marked = f"{name} ({'、'.join(pieces)})"
    try:
        chosen = "best" in measure_of(plain_line(marked), formula)[1]
    except LineError:
        chosen = False

    # 括弧の中が名前の続きなら, 新しい括弧に書く
    example = f"{marked if chosen else f'{title} ({CHOOSES})'}: {formula}"

    return example
