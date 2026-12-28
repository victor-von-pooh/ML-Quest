# 役割「式で組み立てる」の, 測った値に合う式を形から探す課題. ML-Found が探せるの
# は「f(x, z) = y」の形だけなので, ほかの形で書いた式は, 書き出す前に, この形への
# 書き直し方を伝える. 計算はしないので PyTorch を読まない
import ast
from math import prod
from typing import Collection, Mapping, Optional

from ml_quest.compose_complex import complex_names, is_complex
from ml_quest.compose_lines import (
    LAW_FUNCTIONS, Fault, Reading, split_outside
)
from ml_quest.compose_names import size_text
from ml_quest.compose_repair import titled
from ml_quest.compose_shapes import REDUCED, ROWS, Shapes
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import (
    constant_number, parse_formula, relation_of
)

# 2 つの値のずれを 1 つの数にする関数と, ずれを包んで 1 つの数にする関数
GAPS = ("mse", "mae", "huber")
WRAPPED = ("mean", "sum", "abs", "sqrt", "norm")

# 前か後ろの行の値を使う関数
ORDERED_CALLS = ("roll", "diff", "cumsum", "cumprod", "sort", "fft", "ifft",
                 "conv", "stft", "istft", "between")

# 学習の前に伝える, かかる時間と, 見つけた式の選び方
LAW_STEP = (
    "式を探すのに、1〜2 分ほどかかります。長さごとに一番良かった式が表に残るの"
    "で、誤差が同じくらいなら短い式を選べます。長い式は、見つからないことがあり"
    "ます。"
)


def check_law(reading: Reading) -> None:
    """
    形から探す式がある課題で, 一緒に使えないものと, 探せない形の式を直す所に足す
    関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所を faults に足す)

    Returns
    ----------
    None
    """
    law = reading.law
    if law is None:
        return
    found = [*beside_faults(reading, law), *loop_faults(reading, law)]
    if not found:
        found = form_faults(reading, law)
    for place, name, message, example in found:
        number, shown = reading.lines[(place, name)]
        reading.faults.append(Fault(place, number, shown, message, example))


def law_message(
    reading: Reading, tree: ast.AST, names: Collection[str]
) -> str:
    """
    形から探す式の, 値の渡し方の直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.AST
        式の構文木
    names: Collection[str]
        式で使える名前

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    law = reading.law
    if law is None:
        return ""
    inputs = reading.models[law]["inputs"]
    called = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
              and node.func.id == law]
    wrong = next((len(node.args) for node in called
                  if len(node.args) != len(inputs)), None)
    if wrong is not None:
        return (
            f"求める式 {law} に渡す値の数が合いません ({wrong} つ)。受け取るの"
            f"は、{'、'.join(inputs)} の {len(inputs)} つです。"
        )

    # 括弧なしの f は, 受け取る値の名前をそのまま渡す書き方
    heads = {id(node.func) for node in called}
    bare = any(isinstance(node, ast.Name) and node.id == law
               and id(node) not in heads for node in ast.walk(tree))
    missing = [name for name in inputs if name not in names]
    message = (
        f"括弧なしの {law} は、{law}({', '.join(inputs)}) と同じ意味です。"
        f"{'、'.join(missing)} という名前が無いので、{law}(…) のように、渡す値"
        "を括弧の中に書いてください。"
    ) if bare and missing else ""

    return message


def check_given(shapes: Shapes, traits: Mapping[str, Mapping]) -> None:
    """
    形から探す式に渡す値が, 合わせる値と同じ数の実数かを確かめる関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ (直す所の無い行のもの)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録 (complex を読む)

    Returns
    ----------
    None
    """
    reading, law = shapes.reading, shapes.reading.law
    if law is None or not reading.terms:
        return
    name, item = next(iter(reading.terms.items()))
    tree = parse_formula(item["formula"], reading.models)
    called, value = law_pair(shapes.book, tree.left, tree.comparators[0], law)
    waves = complex_names(shapes, {key for key, trait in traits.items()
                                   if trait.get("complex")})
    given, wanted = shapes.tree(called), shapes.tree(value)
    written = ast.unparse(value).replace("**", "^")
    inner, message = followed_row(shapes.book, called), ""
    sides = [value, *(inner.args if isinstance(inner, ast.Call) else [
        ast.Name(id=source) for source in reading.models[law]["inputs"]
    ])]
    # y[:, 0] のように件だけが並ぶ値と, 表の列は, 広げると全ての組の計算になる
    sizes = {ast.unparse(side): shapes.tree(side) or [] for side in sides[1:]}
    wide = [text for text, axes in sizes.items() if len(axes) == 2]
    flat = [text for text, axes in sizes.items()
            if len(axes) == 1 and not isinstance(axes[0], int)]
    if any(is_complex(reading, side, waves) for side in sides):
        message = (
            f"複素数の値があります。求める式 {law} が扱うのは実数だけです。"
            "real(…) か imag(…) で実数にしてください。"
        )
    elif wide and flat:
        column = ast.unparse(column_of(ast.parse(wide[0]).body[0].value))
        message = (
            f"{law} に渡す値の、軸の数が違います ({wide[0]} は {ROWS} x "
            f"{sizes[wide[0]][1]}、{flat[0]} は {ROWS})。{column} と書くと、軸の"
            "数がそろいます。"
        ).replace("**", "^")
    elif None not in (given, wanted) and None not in given[1:] and (
        None not in wanted[1:]
        and prod(given[1:]) > prod(wanted[1:])
        and len(given) > 1
    ):
        message = (
            f"{law} に渡す値は 1 件に {size_text(given[1:])} 個の数で、合わせる"
            f"値 {written} は {size_text(wanted[1:])} 個です。{law} は数を "
            "1 つずつ受け取るので、数がそろうように「v[:, 0:1]」のように列を選"
            "んで渡してください。"
        )
    if message:
        number, shown = reading.lines[("terms", name)]
        reading.faults.append(Fault("terms", number, shown, message))


def beside_faults(
    reading: Reading, law: str
) -> list[tuple[str, str, str, str]]:
    """
    形から探す式と一緒に使えない行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    law: str
        形から探す式の名前

    Returns
    ----------
    faults: list[tuple[str, str, str, str]]
        欄, 行の名前, 文, 直した行の例 (無ければ空)
    """
    form = wanted_form(reading, law)
    faults = []
    for name, item in reading.models.items():
        if "formula" in item and name != law:
            faults.append(("names", name, (
                f"求める式は、1 つの問題に 1 つだけ書けます (今は {law} と {name}"
                ")。別の問題に分けて、1 つずつ探してください。"
            ), ""))
        elif name != law and not item.get("frozen"):
            faults.append(("names", name, (
                f"学習するモデル {name} と、求める式 {law} は一緒に使えません。"
                f"{name} の行を消し、測った値を使って「{form}」の形で書いてくだ"
                "さい。"
            ), ""))
    faults += [("names", name, (
        f"求める値 {name} と、求める式 {law} は一緒に使えません。式の中の数は、"
        f"式の形と一緒に探します。{name} の行を消してください。" + (
            "" if item.get("shape") or {"order", "each"} & set(item) else
            f"分かっている値なら、「{name}: 0.5」のように数で書きます。"
        )
    ), "") for name, item in reading.unknowns.items()]
    faults += [("names", name, (
        f"求める式 {law} が受け取るのは数だけなので、文と会話は一緒に使えませ"
        "ん。この行を消してください。"
    ), "") for name in reading.sequences]
    if reading.best is not None:
        faults.append(("measures", reading.best, (
            "試した中で最も良い式をいつも残すので、「最良の時点を選ぶ」は使いま"
            "せん。消してください。"
        ), ""))

    return faults


def loop_faults(
    reading: Reading, law: str
) -> list[tuple[str, str, str, str]]:
    """
    繰り返しの中で, 形から探す式を使っている行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    law: str
        形から探す式の名前

    Returns
    ----------
    faults: list[tuple[str, str, str, str]]
        欄, 行の名前, 文, 直した行の例 (いつも空)
    """
    # ほかの状態を通して使う行でなく, 式をそのまま書いた行を指す
    book = law_book(reading)
    rows = Book(reading.models, reading.values)
    state = next((name for name, loop in book.owners.items() if any(
        reaches(rows, tree, law) for tree in (loop.starts[name],
                                              loop.nexts[name])
    )), None)
    if state is None:
        return []
    inputs = reading.models[law]["inputs"]
    moved = state if state in inputs else inputs[0]
    given = ", ".join(f"{name}[1:-1]" for name in inputs)
    message = (
        f"繰り返しの中では、求める式 {law} を使えません。時刻の順に測った値が"
        "表にあれば、繰り返しを使わずに、前後の行の差から求めた変化の速さを合わ"
        f"せる値にできます。例: 「合わせる: {law}({given}) = ({moved}[2:] - "
        f"{moved}[:-2]) / (2 * 0.01)」 ({'、'.join(inputs)} は測った値の列、"
        "0.01 は行の間の時間)。"
    )

    return [("names", state, message, "")]


def form_faults(
    reading: Reading, law: str
) -> list[tuple[str, str, str, str]]:
    """
    「f(x, z) = y」の形でない式を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    law: str
        形から探す式の名前

    Returns
    ----------
    faults: list[tuple[str, str, str, str]]
        欄, 式の名前, 文, 書き直した行の例 (決められなければ空)
    """
    book, form = law_book(reading), wanted_form(reading, law)
    trees = {name: parse_formula(item["formula"], reading.models)
             for name, item in reading.terms.items()}
    good = [name for name, tree in trees.items()
            if relation_of(tree) == "==" and law_pair(
                book, tree.left, tree.comparators[0], law
            )]
    kept, faults = (good or [None])[0], []
    for name, tree in trees.items():
        shown = reading.lines[("terms", name)][1]
        if name in good and "moves" in reading.terms[name]:
            faults.append(("terms", name, (
                f"動かすのは {law} だけなので、「(… だけ)」は要りません。消して"
                "ください。"
            ), f"{name}: {split_outside(shown, ':：', 1)[-1]}"))
        elif name in good and name == kept:
            continue
        elif kept:
            faults.append(("terms", name, (
                f"求める式 {law} がある課題では、この欄に書く式は 1 つだけです。"
                f"「{reading.lines[('terms', kept)][1]}」だけを残してください。"
                "値を見たいだけなら、「結果の確認に使う値」に書きます。"
            ), ""))
        else:
            row = law_row(book, tree, law)
            sides = [tree.left, *tree.comparators] if (
                relation_of(tree) == "=="
            ) else []
            moved = "" if row or sum(
                reaches(book, side, law) for side in sides
            ) != 1 else (
                f"{law} に掛けた数や、{law} を包んだ log などは、もう片方に移せ"
                f"ます (例: 「2 * {form}」なら「{form} / 2」)。"
            )
            faults.append(("terms", name, (
                f"求める式 {law} は、「{form}」の形の式で探します。片方を {law}("
                f"…) だけにし、もう片方には {law} を使わないでください。{moved}"
            ), titled(reading, "terms", name, row.replace("**", "^"))
                if row else ""))

    return faults


def wanted_form(reading: Reading, law: str) -> str:
    """
    形から探す式の行の, 書き方の見本を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    law: str
        形から探す式の名前

    Returns
    ----------
    form: str
        例: f(x, z) = y (受け取る値に y があれば, 右の名前を替える)
    """
    inputs = reading.models[law]["inputs"]
    right = next(name for name in ("y", "w", "測った値", "合わせる値", "右の値")
                 if name not in inputs)
    form = f"{law}({', '.join(inputs)}) = {right}"

    return form


def law_book(reading: Reading) -> Book:
    """
    途中の量と繰り返しの式の構文木をまとめる関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (式はどれも読めたもの)

    Returns
    ----------
    book: Book
        途中の量と繰り返し
    """
    settled = {name: text for name, text in reading.constants.items()
               if isinstance(text, str)}
    book = Book(reading.models, {**settled, **reading.values}, reading.loops)

    return book


def reaches(book: Book, tree: ast.AST, name: str) -> bool:
    """
    式の値を計算するのに, ある名前の値が要るかを返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    tree: ast.AST
        式の構文木
    name: str
        名前

    Returns
    ----------
    reached: bool
        途中の量をたどった先も含めて, 使っていれば True
    """
    seen, waiting = set(), [tree]
    while waiting:
        for node in ast.walk(waiting.pop()):
            if not isinstance(node, ast.Name) or node.id in seen:
                continue
            seen.add(node.id)
            if node.id in book.rows:
                waiting.append(book.rows[node.id])
            elif node.id in book.owners:
                loop = book.owners[node.id]
                waiting += [*loop.starts.values(), *loop.nexts.values()]
    reached = name in seen

    return reached


def followed_row(book: Book, tree: ast.AST) -> ast.AST:
    """
    途中の量の名前だけの式を, その量の式までたどって返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    tree: ast.AST
        式の構文木

    Returns
    ----------
    inner: ast.AST
        名前の付いていない式 (たどる先が無ければ, 受け取ったもの)
    """
    inner = tree
    while isinstance(inner, ast.Name) and inner.id in book.rows:
        inner = book.rows[inner.id]

    return inner


def law_pair(
    book: Book, left: ast.AST, right: ast.AST, law: str
) -> Optional[tuple[ast.AST, ast.AST]]:
    """
    2 つの値が, 形から探す式と, 合わせる値の組になっているかを調べる関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    left: ast.AST
        片方の値の構文木
    right: ast.AST
        もう片方の値の構文木
    law: str
        形から探す式の名前

    Returns
    ----------
    pair: Optional[tuple[ast.AST, ast.AST]]
        式の呼び出しと合わせる値 (この組でなければ None)
    """
    for called, value in ((left, right), (right, left)):
        inner = followed_row(book, called)
        alone = isinstance(inner, ast.Name) and inner.id == law or (
            isinstance(inner, ast.Call) and inner.func.id == law
            and not any(reaches(book, item, law) for item in inner.args)
        )
        if alone and not reaches(book, value, law):
            return called, value

    return None


def law_row(book: Book, tree: ast.AST, law: str) -> str:
    """
    ずれを小さくする形などで書いた式を, 「f(x, z) = y」の形に直す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    tree: ast.AST
        式の構文木. 例: mean((f(x, z) - y)^2), mse(y, f(x, z)), 0 = f(x) - y
    law: str
        形から探す式の名前

    Returns
    ----------
    row: str
        直した式 (ずれを取る 2 つの値を決められなければ空)
    """
    pair = None
    if relation_of(tree) == "==":
        # y - f(x) = 0 と 0 = y - f(x) は, 0 でない側を見る
        sides = [tree.left, *tree.comparators]
        tree = next((side for side, other in zip(sides, reversed(sides))
                     if constant_number(other) == 0), tree)
    while pair is None:
        if isinstance(tree, ast.Call) and tree.func.id in GAPS:
            pair = law_pair(book, *tree.args[:2], law)
            break
        if isinstance(tree, ast.Call) and tree.func.id in WRAPPED:
            tree = tree.args[0]
        elif isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Sub):
            pair = law_pair(book, tree.left, tree.right, law)
            break
        elif isinstance(tree, ast.BinOp) and isinstance(tree.op, ast.Pow):
            tree = tree.left
        else:
            break
    row = "" if pair is None else " = ".join(map(ast.unparse, pair))

    return row


def law_column(shapes: Shapes, node: ast.expr) -> Optional[ast.expr]:
    """
    形から探す式の 1 列の値から, 件ごとの数を選ぶ式を作る関数

    f(x, z)[:, 0] と書くと「f(x, z) = y」の形でなくなるので, 渡す値の列を選ぶ

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.expr
        1 列の値

    Returns
    ----------
    chosen: Optional[ast.expr]
        例: f(x[:, 0], z[:, 0]) (形から探す式だけの値でなければ None)
    """
    law, inner = shapes.reading.law, followed_row(shapes.book, node)
    if isinstance(inner, ast.Name) and inner.id == law:
        given = [ast.Name(id=name)
                 for name in shapes.reading.models[law]["inputs"]]
    elif isinstance(inner, ast.Call) and inner.func.id == law:
        given = inner.args
    else:
        return None
    chosen = ast.Call(func=ast.Name(id=law), keywords=[], args=[
        column_of(item) if len(shapes.tree(item) or []) == 2 else item
        for item in given
    ])

    return chosen


def column_of(node: ast.expr) -> ast.Subscript:
    """
    値の初めの列を選ぶ式を作る関数

    Parameters
    ----------
    node: ast.expr
        件ごとに並んだ値

    Returns
    ----------
    chosen: ast.Subscript
        例: y[:, 0]
    """
    index = ast.Tuple(elts=[ast.Slice(), ast.Constant(value=0)])
    chosen = ast.Subscript(value=node, slice=index)

    return chosen


def splits_rows(reading: Reading, data: Collection[str]) -> bool:
    """
    形から探す式の課題で, データを学習用, 検証用, テスト用に分けられるかを返す
    関数

    1 行ずつで計算できる式なら, 使っていない行で確かめられるように分ける. 前や
    後ろの行の値を使う式 (差分で速さを求めるなど) では, 分けると隣の行が別の時刻
    になるので, 全ての行をまとめて使う

    Parameters
    ----------
    reading: Reading
        読んだ行 (形から探す式のあるもの)
    data: Collection[str]
        式が使うデータの名前

    Returns
    ----------
    splits: bool
        どの式も, 行の並びを使わなければ True
    """
    # 合わせる式で使う量と, ほかの量に分ける. 確認に使う値で全ての行の平均を取る
    # のは, 分割ごとに計算してよい
    book = law_book(reading)
    fitted, shown = ([
        parse_formula(item["formula"], reading.models, mixed=True)
        for item in part.values()
    ] for part in (reading.terms, reading.measures))
    for name, tree in book.rows.items():
        used = any(reaches(book, other, name) for other in fitted)
        (fitted if used else shown).append(tree)
    splits = not any(
        crosses_rows(book, node, data, folded)
        for trees, folded in ((fitted, True), (shown, False))
        for tree in trees for node in ast.walk(tree)
    )

    return splits


def crosses_rows(
    book: Book, node: ast.AST, data: Collection[str], folded: bool
) -> bool:
    """
    データのほかの行の値を使う計算かを返す関数

    Parameters
    ----------
    book: Book
        途中の量と繰り返し
    node: ast.AST
        式の部分
    data: Collection[str]
        式が使うデータの名前
    folded: bool
        平均や最大のように, 全ての行を 1 つにまとめる計算も数えるか

    Returns
    ----------
    crosses: bool
        行を番号で選ぶか, 前後の行を使うか, 行をまとめるなら True
    """
    if isinstance(node, ast.Subscript):
        index = node.slice
        crosses, value = not is_whole(
            index.elts[0] if isinstance(index, ast.Tuple) else index
        ), node.value
    elif isinstance(node, ast.Call) and (
        node.func.id in ORDERED_CALLS
        or folded and node.func.id in REDUCED and len(node.args) == 1
    ):
        # 軸を書かなければ, 全ての軸か最後の軸に沿って計算する. y[:, 0] のよう
        # に件だけが並ぶ値では, 最後の軸も件の軸
        dim = next((constant_number(item.value) for item in node.keywords
                    if item.arg == "dim"), None)
        crosses, value = dim is None or dim == 0 or dim < -1, node
    else:
        return False
    crosses = crosses and any(reaches(book, value, name) for name in data)

    return crosses


def is_whole(index: ast.AST) -> bool:
    """
    軸の全てを選ぶ「:」かを返す関数

    Parameters
    ----------
    index: ast.AST
        [ ] の中の 1 つの軸の構文木

    Returns
    ----------
    whole: bool
        始めも終わりも間隔も書いていない範囲なら True
    """
    whole = isinstance(index, ast.Slice) and not any(
        (index.lower, index.upper, index.step)
    )

    return whole


def law_samples(reading: Reading) -> list[dict]:
    """
    形から探す式がある課題の, 学習の後に使う値の書き方の候補を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    samples: list[dict]
        候補の write (そのまま写せる行) と means (画面の文)
    """
    law, book = reading.law, law_book(reading)
    tree = parse_formula(next(iter(reading.terms.values()))["formula"],
                         reading.models)
    called, value = law_pair(book, tree.left, tree.comparators[0], law)
    note = f" ({value.id} と並べる)" if isinstance(value, ast.Name) else ""
    samples = [{
        "write": f"{law} の値{note}: "
                 + ast.unparse(called).replace("**", "^"),
        "means": f"見つけた式 {law} の値です。名前は、中身の分かるものに替えら"
                 "れます。"
    }]

    return samples


def law_results(law: str) -> list[str]:
    """
    README の「結果のどこを見るか」に足す, 見つけた式の行を作る関数

    Parameters
    ----------
    law: str
        形から探した式の名前

    Returns
    ----------
    lines: list[str]
        箇条書きの行
    """
    lines = [
        f"- `laws`: 長さごとに一番良かった `{law}` の式. まずここを見る. `chos"
        "en` の付いた式が, ほかの表と図に使った式",
        "  - `error` は, ずれを合わせる値の標準偏差で割った誤差. 0 なら全ての"
        "行に合い, 1 ならいつも平均を答えるのと同じ. 測ったときの誤差と同じく"
        "らいなら, 十分に合っている",
        "  - 短い式でも `error` が同じくらいなら, 短い方が元の式に近いことが多"
        "い. 長い式には, 余分な項が付いていることがある",
        "  - 長い式は, 見つからないことがある. 見つからなかったことは, 式が無い"
        "ことを意味しない"
    ]

    return lines


def law_changes(law: str) -> list[str]:
    """
    README の「直すときに変える所」に足す, 式の探し方の行を作る関数

    Parameters
    ----------
    law: str
        形から探す式の名前

    Returns
    ----------
    lines: list[str]
        箇条書きの行
    """
    place = f"`compose.models.{law}.formula`"
    lines = [
        f"- 試す式の数: {place} の `budget`. `error` が大きいままなら 10 倍にす"
        "る. 時間も 10 倍ほどかかる",
        f"- 式の長さの上限: {place} の `size` (30 まで). 名前, 数, 四則, 累乗, "
        "関数を 1 つずつ数える. 候補の表の短い式を結果に使うなら, その式の長さ"
        "に下げて学習し直す",
        f"- 使う関数: {place} に `functions: [sin, cos]` のように書く. 使えるの"
        f"は {', '.join(LAW_FUNCTIONS)} (書かなければ全て). 式に出ないと分かる"
        "関数を減らすと, 見つけやすくなる",
        "- 乱数の種: `experiment.seed`. 種を変えて同じ式が見つかれば, より確か"
        "といえる"
    ]

    return lines
