# 役割「式で組み立てる」の, 件数を名前で書いて値を並べた式を見る部分. 学習は件を
# 小分けにして進めるので, 件数は式に書けない. 入れたデータと同じ件数だけ値を作る
# 書き方を伝える
import ast
import copy
import re
from typing import TYPE_CHECKING, Optional

from ml_quest.compose_chosen import parsed, spliced, wrapped
from ml_quest.compose_lines import NAME
from ml_quest.compose_names import TARGET_NAME
from ml_quest.compose_shapes import calls_of
from ml_quest.formula_book import PROGRESS, STEP
from ml_quest.formula_syntax import (
    CONSTANTS, FUNCTIONS, FormulaError, formula_names, near_names,
    normal_name, parse_formula
)

if TYPE_CHECKING:
    from ml_quest.compose_check import Checker
    from ml_quest.compose_lines import Reading

# 1 件ごとの値を作ることの言い方 (結果と, そうしたい場合)
DRAWN = ("1 件ごとに違う乱数になります", "1 件ごとに違う乱数にするなら")
ZEROS = ("件数だけ 0 が並びます", "件数だけ 0 を並べるなら")
ONES = ("件数だけ 1 が並びます", "件数だけ 1 を並べるなら")

# 並べる数を書いて値を作る関数から, 件数を書く場所と, ほかの値と同じ形に作る書き
# 方と, 言い方. rand と randn は PyTorch での名前
MADE = {
    **dict.fromkeys(("uniform", "rand", "uniform_noise"),
                    (0, "uniform_noise({like})", DRAWN)),
    **dict.fromkeys(("normal", "randn", "noise"),
                    (0, "noise({like})", DRAWN)),
    "randint": (1, "int({most} * uniform_noise({like}))", DRAWN),
    "zeros": (0, "{like} * 0", ZEROS),
    "ones": (0, "({like} * 0 + 1)", ONES)
}

# 並べる数を渡せない関数を, 渡せる関数に替えたもの
COUNTED_NAMES = {"rand": "uniform", "uniform_noise": "uniform",
                 "randn": "normal", "noise": "normal"}

# 件数のつもりとしか読めない書き方. ほかの名前は, 決まった数を並べるつもりのこと
# もある
COUNTS = re.compile(
    r"件数|枚数|バッチ\w*|[Bb]atch\w*|BATCH\w*|[Bb]s|B|-1"
    r"|(?:len|size)\s*\(.*|.*\.\s*(?:shape|size)\b.*"
)

# 学習の後に使う値の式で, 作る件の数を表す名前 (ML-Found が見本を作るときに渡す)
COUNT = "件数"

# 数で書く例に使う件数
EXAMPLE_COUNT = 256


def counted_message(checker: "Checker", text: str, used: bool = False) -> str:
    """
    件数を名前で書いて値を並べた式を断り, 書き方を伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: 0.4 * uniform(件数, 1, 1, 1)
    used: bool = False
        学習の後に使う値の式か (作る数を, 使うときに決められる)

    Returns
    ----------
    message: str
        直す所と書き方の文 (そういう所が無ければ空)
    """
    source, tree = parsed(text)
    known = {normal_name(name)
             for name in (*checker.names, PROGRESS, STEP)}
    usable = {*known, *FUNCTIONS}
    node = next((node for node in ast.walk(tree or ast.Constant(0))
                 if is_counted(node, usable)), None)
    if node is None:
        return ""
    name = node.func.id
    place, _, (made, making) = MADE[name]
    count = spliced(source, node.args[place])

    # ほかの数にも使えない名前があれば, 数に替えた例だけを出す
    others = [item for item in node.args if item is not node.args[place]]
    broken = any(is_refused(item, usable) for item in others)
    texts = [str(EXAMPLE_COUNT) if is_refused(item, usable)
             else spliced(source, item) for item in node.args]
    sizes = texts[place + 1:]
    clear = COUNTS.fullmatch(count)
    if not clear and any(
        near_names(item, known) for item in formula_names(node.args[place])
        if normal_name(item) not in known
    ):
        # ある名前の書き間違い. 近い名前を伝える文に任せる
        return ""
    written = COUNT if used else str(EXAMPLE_COUNT)
    fixed = (f"{COUNTED_NAMES.get(name, name)}("
             f"{', '.join([*texts[:place], written, *sizes])})")
    refused = f"{spliced(source, node)} の {count} は、式では使えません。"
    if used:
        return f"{refused}「{fixed}」と書くと、使うときに作る数を決められます。"
    each = "" if broken else lent_text(checker, name, texts)
    if not each:
        return f"{refused}作る数を、「{fixed}」のように数で書いてください。"
    message = refused + (
        f"代わりに「{each}」と書くと、{made}。" if clear else
        f"{making}「{each}」、決まった数だけ作るなら「{fixed}」と書きます。"
    )

    return message


def lent_text(checker: "Checker", name: str, given: list[str]) -> str:
    """
    入れたデータと同じ件数だけ値を作る式を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        並べる数を書いて値を作る関数の名前
    given: list[str]
        渡した値 (件数を書いた所も含む). 例: ["件数", "1"]

    Returns
    ----------
    text: str
        式. 例: (image[:, :1, 0, 0] * 0 + 1) (件数を借りられる値が無ければ空)
    """
    place, alike, _ = MADE[name]
    like = like_text(checker, given[place + 1:])
    text = alike.format(like=like, most=wrapped(given[0])) if like else ""

    return text


def later_names(reading: "Reading") -> set[str]:
    """
    学習した後に使う値だけのために計算する, 途中の量の名前を返す関数

    学習の間は計算しないので, 使う値の式と同じように, 作る数を「件数」で書ける. 繰
    り返しは, 進み方の図を学習の終わりに残すために, 学習の間の件数でも計算する

    Parameters
    ----------
    reading: Reading
        読んだ行 (式に直す所が残っていてもよい)

    Returns
    ----------
    names: set[str]
        名前 (小さくする式, 確認に使う値, 繰り返しやモデルなどの行からもたどれる
        ものは除く)
    """
    made = {*reading.values}
    trained, later = (
        {word for spot, (_, line) in reading.lines.items()
         if (spot[0] == "uses") == wanted and not (
             spot[0] == "names" and spot[1] in made
         )
         for word in map(normal_name, re.findall(NAME, line))}
        for wanted in (False, True)
    )
    for found in (trained, later):
        waiting = [*found & made]
        while waiting:
            line = reading.lines[("names", waiting.pop())][1]
            fresh = {
                normal_name(word) for word in re.findall(NAME, line)
            } - found
            found |= fresh
            waiting += fresh & made
    names = later & made - trained

    return names


def counting(checker: "Checker") -> "Checker":
    """
    作る数を表す「件数」を, 式で使える名前に足した表を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    counted: Checker
        「件数」も使える表 (使う人がその名前を付けていれば, 元の表)
    """
    if COUNT in checker.names:
        return checker
    counted = copy.copy(checker)
    counted.names = [*checker.names, COUNT]
    counted.moving = [*checker.moving, COUNT]
    counted.views = {}

    return counted


def alike_message(checker: "Checker", text: str) -> str:
    """
    ones(x) のように, 大きさを書く所に値を渡した式を断り, 書き方を伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: z[3:4] * ones(x)

    Returns
    ----------
    message: str
        直す所と書き方の文 (そういう所が無ければ空)
    """
    source, call, item = alike_call(checker, text)
    if call is None:
        return ""
    value, name = spliced(source, item), call.func.id
    message = (f"{spliced(source, call)} の {value} は値なので、大きさには使えませ"
               "ん。大きさは、軸ごとの数で書きます。")
    fixed = alike_text(checker, source, call, item)
    if fixed:
        alike = "件数" if len(call.args) > MADE[name][0] + 1 else "大きさ"
        making = {"zeros": " 0 を並べる", "ones": " 1 を並べる"}.get(
            name, "乱数を引く"
        )
        message += f"{value} と同じ{alike}で{making}なら、「{fixed}」と書きます。"

    return message


def spelled_alike(checker: "Checker", text: str) -> str:
    """
    大きさを書く所に値を渡した式を, 値と同じ件数だけ並べる書き方に直す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式. 例: z[3:4] * ones(x)

    Returns
    ----------
    spelled: str
        直した式. 例: z[3:4] * (x * 0 + 1) (直す所が無いか, 1 つでも直せない所が
        あれば, 元の式)
    """
    spelled = text
    while True:
        source, call, item = alike_call(checker, spelled)
        if call is None:
            return spelled
        fixed = alike_text(checker, source, call, item)
        if not fixed:
            return text
        whole = source.encode()
        spelled = (whole[:call.col_offset] + fixed.encode()
                   + whole[call.end_col_offset:]).decode()


def alike_call(
    checker: "Checker", text: str
) -> tuple[str, Optional[ast.Call], Optional[ast.expr]]:
    """
    大きさを書く所に値を渡した呼び出しを, 式から探す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    source: str
        書き方をそろえた式
    call: Optional[ast.Call]
        初めに見つけた呼び出し (無ければ None)
    item: Optional[ast.expr]
        大きさの所に書いた値
    """
    source, tree = parsed(text)
    for node in ast.walk(tree or ast.Constant(0)):
        name = getattr(getattr(node, "func", None), "id", "")
        if name not in ("zeros", "ones", "normal", "uniform", "randint"):
            continue
        for item in node.args[MADE[name][0]:]:
            if is_measured(checker, item):
                # zeros(*x) は, x だけを式として伝える
                value = item.value if isinstance(item, ast.Starred) else item
                return source, node, value

    return source, None, None


def is_measured(checker: "Checker", item: ast.expr) -> bool:
    """
    データか座標か学習で決まる値から計算する値かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    item: ast.expr
        大きさを書く所の構文木

    Returns
    ----------
    measured: bool
        そうなら True (決まっている数と, 件数や step だけの式なら False)
    """
    reading, seen = checker.reading, set()
    values = {*checker.data, *reading.places, *reading.unknowns,
              *reading.models, *reading.outputs} - {*reading.constants}
    waiting: list[ast.AST] = [item]
    while waiting:
        names = {normal_name(node.id) for node in ast.walk(waiting.pop())
                 if isinstance(node, ast.Name)}
        if names & values:
            return True
        rows = [parsed(reading.values[name])[1] for name in names - seen
                if name in reading.values]
        waiting += [row for row in rows if row is not None]
        seen |= names

    return False


def alike_text(
    checker: "Checker", source: str, call: ast.Call, item: ast.expr
) -> str:
    """
    値と同じ件数だけ並べる, 直した書き方を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    source: str
        書き方をそろえた式
    call: ast.Call
        大きさを書く所に値を渡した呼び出し
    item: ast.expr
        その値

    Returns
    ----------
    text: str
        式. 例: ones(x, 4) なら (x * ones(1, 4) * 0 + 1) (値の後に数だけが並ばな
        いか, 1 件に 1 つの値でないものを広げるなら空)
    """
    name = call.func.id
    place, alike, _ = MADE[name]
    others = [spliced(source, size) for size in call.args[place + 1:]]
    if item is not call.args[place] or not all(
        size.isdecimal() for size in others
    ):
        return ""
    like = spliced(source, item)
    if others and (like in checker.reading.places
                   or checker.data.get(like) == [1]):
        like += f" * ones(1, {', '.join(others)})"
    elif others:
        return ""
    elif name in ("zeros", "ones"):
        like = wrapped(like)
    text = alike.format(like=like, most=wrapped(
        spliced(source, call.args[0])
    ))

    return f"({text})" if name == "zeros" else text


def is_counted(node: ast.AST, known: set[str]) -> bool:
    """
    件数を書く場所に, 式で使えないものを書いた呼び出しかを返す関数

    Parameters
    ----------
    node: ast.AST
        式の部分
    known: set[str]
        式で使える名前 (値, モデル, 関数)

    Returns
    ----------
    counted: bool
        使えない名前, 形を調べる書き方, -1 のどれかなら True
    """
    name = getattr(node.func, "id", "") if isinstance(node, ast.Call) else ""
    if name not in MADE:
        return False
    place = MADE[name][0]

    # 形をまねる関数に渡す値が 1 つなら, 書き方は合っている
    if len(node.args) <= place or (
        name in ("noise", "uniform_noise") and len(node.args) == 1
    ):
        return False

    return is_refused(node.args[place], known)


def is_refused(count: ast.expr, known: set[str]) -> bool:
    """
    並べる数に, 式で使えないものを書いたかを返す関数

    Parameters
    ----------
    count: ast.expr
        並べる数の式
    known: set[str]
        式で使える名前 (値, モデル, 関数)

    Returns
    ----------
    refused: bool
        使えない名前, 形を調べる書き方, -1 のどれかなら True
    """
    refused = ast.unparse(count) == "-1" or any(
        isinstance(item, ast.Attribute) or isinstance(item, ast.Name)
        and normal_name(item.id) not in {*known, *CONSTANTS}
        for item in ast.walk(count)
    )

    return refused


def like_text(checker: "Checker", sizes: list[str]) -> str:
    """
    入れたデータと同じ件数で, 書いた大きさに並ぶ値の式を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    sizes: list[str]
        件数の後に書いた, 軸ごとの大きさ. 例: ["1", "1", "1"]

    Returns
    ----------
    text: str
        式. 例: image[:, :1, :1, :1] (件数を借りられる値が無ければ空)
    """
    name, shape = lender(checker)
    if not name:
        return ""

    # 書いた大きさのままの値か, 1 件に 1 つの値を, 書いた軸の数だけの軸で選ぶ
    if sizes == [str(size) for size in shape]:
        text = name
    elif len(sizes) > len(shape):
        text = name if shape == [1] else picked(name, len(shape), 0)
        text = f"reshape({text}, -1{', 1' * len(sizes)})"
    elif len(sizes) == 1 and shape == [1]:
        text = name
    else:
        text = picked(name, len(shape), len(sizes))
    whole = text == name and len(sizes) == len(shape) and shape != [1]

    # 複素数の値から作る乱数は, 複素数になる
    if checker.traits.get(name, {}).get("complex"):
        text = f"abs({text})"
    if not whole and set(sizes) - {"1"}:
        text += f" * ones(1, {', '.join(sizes)})"

    return text


def picked(name: str, axes: int, kept: int) -> str:
    """
    1 件に 1 つの値を選ぶ式を作る関数

    Parameters
    ----------
    name: str
        データの名前
    axes: int
        1 件の軸の数
    kept: int
        1 つだけの軸として残す数 (残りの軸は, 番号で選んで無くす)

    Returns
    ----------
    text: str
        式. 例: image[:, :1, 0, 0]
    """
    text = f"{name}[:{', :1' * kept}{', 0' * (axes - kept)}]"

    return text


def lender(checker: "Checker") -> tuple[str, list[int]]:
    """
    同じ件数だけ値を作るのに使う, データか座標を選ぶ関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    name: str
        名前 (無ければ空)
    shape: list[int]
        1 件の形
    """
    reading = checker.reading
    if reading.graph:
        # グラフのデータは, 頂点や辺ごとの値で件数が違う
        return "", []
    if not checker.data:
        return next((
            (name, [place["size"] if isinstance(place, dict) else 1])
            for name, place in reading.places.items()
        ), ("", []))

    # 番号や文からは, 乱数を作れない
    usable = {
        name: shape for name, shape in checker.data.items()
        if shape and all(isinstance(size, int) for size in shape)
        and name not in (*reading.kinds, *checker.words)
        and not checker.traits.get(name, {}).get("classes")
    }
    if not usable:
        return "", []

    # モデルに渡す値を先に選ぶ. 答えの列から作ると, 使うときにも答えが要る
    fed = fed_names(checker)
    name = min(usable, key=lambda name: (name not in fed, name == TARGET_NAME))

    return name, usable[name]


def fed_names(checker: "Checker") -> set[str]:
    """
    モデルに渡す値の計算に使う, 全ての名前を集める関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの

    Returns
    ----------
    names: set[str]
        名前 (途中の量は, その式に出てくる名前まで)
    """
    reading, names = checker.reading, set()
    waiting = [name for item in reading.models.values()
               for name in item.get("inputs") or [] if name]
    waiting += [name for model in reading.models
                for call in calls_of(reading, model)
                for value in call.args for name in formula_names(value)]
    while waiting:
        name = waiting.pop()
        if name in names:
            continue
        names.add(name)
        try:
            waiting += formula_names(parse_formula(
                reading.values.get(name, "0"), checker.models, mixed=True
            ))
        except FormulaError:
            # 直す所のある行. その行は, 別に伝える
            continue

    return names
