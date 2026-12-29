# 役割「式で組み立てる」の, 順番, 選択, するかしないか, 整数を求める課題と, 連続
# の値を「試しながら探す」と書いた課題. ML-Found は勾配を使わず, 試しながら良い組
# を探す. ここでは, 一緒に使えないものと, 番号が表の外に出る所を, 書き出す前に伝
# える
import ast
import itertools
import math
import operator
import re
from typing import Any, Optional, Union

from ml_quest.compose_lines import (
    MOST_TRIES, TRY_PIECE, Fault, Reading, plain_line, row_of, split_head,
    split_outside
)
from ml_quest.compose_ranges import flat_numbers
from ml_quest.compose_shapes import Shapes
from ml_quest.compose_steps import stepped_terms

# 試しながら探す求める値の種類と, 画面での呼び名
SEARCHED: dict[str, str] = {
    "order": "順番", "choice": "選択", "binary": "するかしないか",
    "integer": "整数"
}

# モデルの学習と一緒には求められないときの, 代わりの書き方. 順番は, 途中の値で
# 近づける書き方が無い
SMOOTH_WAYS = {
    "choice": "選ぶ割合でもよければ、「w: 求める 6 x 3」と書いて softmax(w, dim"
              "=1) を使うと、モデルと一緒に学習できます。",
    "binary": "0 から 1 の途中の値でもよければ、「z: 求める 20, 0..1」と書くと、"
              "モデルと一緒に学習できます。",
    "integer": "途中の値でもよければ、「n: 求める 5, 0..10」と書くと、モデルと一"
               "緒に学習できます。"
}

# とびとびに変わる式で, モデルを学習しようとしたときの, 代わりの書き方
MODEL_WAYS = (
    "モデルを使う課題は、少しずつ動かして学習するので、このままでは学習できませ"
    "ん。個数は sum(sigmoid(10 * x))、どれを選ぶかは softmax(x) のように、滑らか"
    "に変わる式にしてください。pick で引いた番号で決まる点数を大きくするなら、引"
    "いた番号の log 確率を点数に掛けて、「-mean(点数 * sum(log_softmax(x) * one_"
    "hot(番号, 3), dim=1))」のように書きます。値を見るだけなら、「結果の確認に使"
    "う値」に移してください。"
)

# 「試しながら探す」と書いて, 回数を書かなかったときの試す回数. 求める値が多けれ
# ば, ML-Found が数から決める回数の方が多いので任せる. 1,000 回進める繰り返しのあ
# る式では, 1 回試すのに 0.007 秒ほどかかるので, 繰り返しが長いときも任せる
USUAL_TRIES = 100_000
FEW_VALUES = 40
SHORT_STEPS = 100

# もっと良い答えを探すときに, 次に試す回数の倍率
MORE_TIMES = 10

# 「試しながら探す」と書いた求める値の数がこれより多ければ, 書かない方が良い式も
# あると伝える. ML-Found の探し方が, 谷の形に合わせて範囲を絞るものから, 少しず
# つ変えて試すものに替わる数と, そのときの試す回数 (どちらも ML-Found と同じ)
MANY_VALUES = 300
MANY_TRIES = 300_000

# 求める値の数の上限 (ML-Found と同じ)
MOST_SEARCHED = 100_000

# 値を変えずに並べ替えるか, 整数にする関数 (番号の範囲は 1 つ目の値と同じ)
KEEPING = ("int", "roll", "reshape", "round", "transpose")

# 番号どうしの計算
WORKS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def searched_kind(item: dict) -> str:
    """
    求める値の, 試しながら探す種類を返す関数

    Parameters
    ----------
    item: dict
        求める値の設定 (ML-Found の unknowns の 1 つ)

    Returns
    ----------
    kind: str
        SEARCHED の鍵 (連続の値なら空)
    """
    kind = next((key for key in SEARCHED if key in item), "")

    return kind


def is_searched(reading: Reading) -> bool:
    """
    勾配を使わず, 試しながら探す課題かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    searched: bool
        順番, 選択, するかしないか, 整数のどれかを求めるか, 小さくする式の値が
        とびとびに変わるか, 「試しながら探す」と書いたなら True
    """
    searched = bool(reading.stepped or reading.tries) or any(
        map(searched_kind, reading.unknowns.values())
    )

    return searched


def stepped_message(term: str, learned: str) -> str:
    """
    値がとびとびにしか変わらない式を伝える文を返す関数

    Parameters
    ----------
    term: str
        小さくするものか, 守る条件の名前
    learned: str
        求める値か, 学習するモデルの名前

    Returns
    ----------
    message: str
        画面の文
    """
    message = (
        f"「{learned}」を少しだけ動かしても、「{term}」の値は変わりません。個数"
        "や順位、大小の比べのように、値がとびとびに変わるためです。"
    )

    return message


def check_searched(reading: Reading) -> None:
    """
    試しながら探す課題で, 一緒に使えないものを直す所に足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所を faults に足す)

    Returns
    ----------
    None
    """
    kind = next(filter(None, map(searched_kind, reading.unknowns.values())),
                "")
    untried = untriable(reading)
    if untried:
        name, message = untried
        number, shown = reading.lines[("names", name)]
        reading.faults.append(Fault("names", number, shown, message,
                                    untried_line(reading, name)))
    elif kind:
        add_faults(reading, unsearchable(reading, (
            f"{SEARCHED[kind]}と一緒に求める値には、範囲が必要です。範囲の中を試"
            "しながら探すためです。"
        )))
    elif reading.tries:
        add_faults(reading, unsearchable(reading, (
            "試しながら探す課題では、どの求める値にも範囲が必要です。範囲の中を"
            "探すためです。"
        ), "試しながら探す課題では、"))


def untriable(reading: Reading) -> Optional[tuple[str, str]]:
    """
    「試しながら探す」と書いた行が, その課題では使えない理由を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    found: Optional[tuple[str, str]]
        求める値の名前と, 直す所の文 (書いていないか, 使えるなら None)
    """
    if not reading.tries:
        return None
    first = next(iter(reading.tries))
    counts = {name: count for name, count in reading.tries.items() if count}
    message = ""
    if reading.models:
        message = (
            "「試しながら探す」は、求める値だけで決まる課題で使えます。モデルは"
            "、少しずつ動かして学習するので、モデルを使う課題では使えません。こ"
            "の書き方を消してください。始め方で答えが変わるなら、学習の画面で「"
            "乱数シード」を変えて何回か学習し、良い答えを選びます。"
        )
    elif any(item.get("each") for item in reading.unknowns.values()):
        message = (
            "データの 1 件ごとに求める値は、件の数だけ増えます。数が多いと、試し"
            "ながら探しても良い答えに届かないので、「件ごと」と「試しながら探す"
            "」は一緒に使えません。「試しながら探す」を消してください。"
        )
    elif len({*counts.values()}) > 1:
        first = list(counts)[1]
        message = (
            "全ての求める値をまとめて探すので、試す回数は 1 つだけです。どれか "
            "1 つの行にだけ書いてください。"
        )
    found = (first, message) if message else None

    return found


def untried_line(reading: Reading, name: str) -> str:
    """
    求める値の行から, 「試しながら探す」の項目を消した行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        求める値の名前

    Returns
    ----------
    line: str
        そのまま写せる行
    """
    _, line = reading.lines[("names", name)]
    head, sign, body = split_head(plain_line(line))
    written = re.sub(r"^求める\s*[,:]?\s*", "", body)
    pieces = [piece for piece in split_outside(written, ",")
              if not TRY_PIECE.fullmatch(piece)]
    line = row_of(head, sign, f"求める {', '.join(pieces)}".strip())

    return line


def search_config(reading: Reading) -> Union[bool, dict]:
    """
    ML-Found の config の compose に書く, 探し方の設定を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    search: Union[bool, dict]
        勾配を使わずに探すか. 試す回数を決めるなら, budget に回数を入れた辞書
    """
    written = max(reading.tries.values(), default=0)
    kinds = any(map(searched_kind, reading.unknowns.values()))
    steps = math.prod(loop["steps"] for loop in reading.loops.values())
    quick = value_count(reading) <= FEW_VALUES and steps <= SHORT_STEPS
    count = written or (
        USUAL_TRIES if reading.tries and quick and not kinds else 0
    )
    search = {"budget": count} if count else bool(
        reading.stepped or reading.tries
    )

    return search


def more_tries(count: int) -> int:
    """
    もっと良い答えを探すときに, 次に試す回数を返す関数

    Parameters
    ----------
    count: int
        今の回数

    Returns
    ----------
    more: int
        10 倍の回数 (上限まで)
    """
    more = min(count * MORE_TIMES, MOST_TRIES)

    return more


def tries_example(count: int) -> str:
    """
    試しながら探す, 画面での書き方を返す関数

    Parameters
    ----------
    count: int
        試す回数

    Returns
    ----------
    example: str
        求める値の行に書く項目. 例: 試しながら探す 100 万回
    """
    whole, rest = divmod(count, 10_000)
    text = f"{whole} 万" if whole and not rest else f"{count} "
    example = f"試しながら探す {text}回"

    return example


def value_count(reading: Reading) -> int:
    """
    求める値の数を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    count: int
        全ての求める値の要素の数 (順番は, 並べるものの数)
    """
    count = sum(
        math.prod(item.get("shape") or [1]) * item.get("order", 1)
        for item in reading.unknowns.values()
    )

    return count


def check_stepped(reading: Reading) -> None:
    """
    値がとびとびに変わる式を見つけ, 試しながら探す課題にする関数

    求める値だけの課題は, 試しながら探せるように, 範囲があるかを確かめる. モデル
    は勾配でしか学習できないので, 滑らかに変わる書き方を伝える

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの. stepped と, 直す所を faults に足す)

    Returns
    ----------
    None
    """
    if reading.law is not None or is_searched(reading):
        return
    stepped = stepped_terms(reading)
    messages = {name: stepped_message(name, key)
                for name, key in stepped.items()}
    if reading.models:
        add_faults(reading, [("terms", name, message + MODEL_WAYS)
                             for name, message in messages.items()])
    elif stepped:
        reading.stepped = stepped
        cause = next(iter(messages.values()))
        add_faults(reading, unsearchable(reading, (
            f"{cause}範囲の中を試しながら探すので、範囲を書いてください。"
        ), cause))


def add_faults(reading: Reading, found: list[tuple[str, str, str]]) -> None:
    """
    見つけた直す所を, 書いた行と一緒に足す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (faults に足す)
    found: list[tuple[str, str, str]]
        欄, 付けた名前, 文

    Returns
    ----------
    None
    """
    for place, name, message in found:
        number, shown = reading.lines[(place, name)]
        reading.faults.append(Fault(place, number, shown, message))


def unsearchable(
    reading: Reading, together: str, cause: str = ""
) -> list[tuple[str, str, str]]:
    """
    試しながら探す課題で, 一緒に使えないものを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    together: str
        範囲の無い求める値に伝える文
    cause: str = ""
        始めの値を書いた求める値に, 先に伝える理由

    Returns
    ----------
    found: list[tuple[str, str, str]]
        欄, 付けた名前, 文
    """
    found: list[tuple[str, str, str]] = []
    kinds = {name: searched_kind(item)
             for name, item in reading.unknowns.items()}
    for name, item in reading.unknowns.items():
        kind = kinds[name]
        if kind and reading.models:
            found.append(("names", name, (
                f"{SEARCHED[kind]}を求めながら、モデルを学習することはできませ"
                "ん。課題を 2 つに分けて、先にモデルを学習し、出た値を「c: 3, "
                "5, 8」のように並べて使ってください。"
                + SMOOTH_WAYS.get(kind, "")
            )))
        elif not kind and not {"low", "high"} <= set(item):
            found.append(("names", name, (
                f"{together}例: 「q: 求める 5, 0..100」。"
            )))
        elif not kind and "start" in item:
            found.append(("names", name, (
                f"{cause}範囲の全体から探すので、始めの値は使いません。「始め」"
                "を消してください。"
            )))
    total = value_count(reading)
    if total > MOST_SEARCHED:
        largest = next(filter(kinds.get, kinds), next(iter(kinds)))
        found.append(("names", largest, (
            f"求める値が {total:,} 個あります。試しながら探せるのは、合わせて "
            f"{MOST_SEARCHED:,} 個までです。"
        )))
    for name, item in reading.terms.items():
        if "moves" in item:
            found.append(("terms", name, (
                "全ての式の合計が最も小さくなる組を探すので、式ごとに動かすもの"
                "は選べません。「(… だけ)」を消してください。"
            )))
    found += [("measures", name, (
        "試した中で最も良い組をいつも残すので、「最良の時点を選ぶ」は使いませ"
        "ん。消してください。"
    )) for name in reading.marked]

    return found


def note_named_rows(reading: Reading) -> None:
    """
    番号の数と同じ数だけ並べた名前を, 結果の表の行の名前と読んだことを伝える関数

    「道順: 求める 順列 4, [倉庫, 駅, 港, 北]」は, 4 つの順番を求め, 1 つずつに
    付けた名前と読む. 並べるものの名前のつもりなら, 別の課題になる

    Parameters
    ----------
    reading: Reading
        読んだ行 (確認を求める文を notes に足す)

    Returns
    ----------
    None
    """
    for name, item in reading.unknowns.items():
        count = item.get("order") or item.get("choice")
        labels = item.get("rows")
        if not count or not labels or "names" in item or (
            item["shape"] != [count]
        ):
            continue
        shown = ", ".join([*labels[:3], *(["…"] if count > 3 else [])])
        number, line = reading.lines[("names", name)]
        reading.notes.append(Fault("names", number, line, (
            f"[{shown}] を、求める {count} つの順番の、1 つずつの名前と読みまし"
            f"た。1 つの順番を求めるなら、並べるものの名前を「{name}: 求める 順"
            f"列 [{shown}]」のように書いてください。"
        ) if "order" in item else (
            f"[{shown}] を、選んで決める {count} か所の名前と読みました。選ばれ"
            f"るものの名前なら、「選択 [{shown}]」のように書いてください。"
        )))


def note_many(reading: Reading) -> None:
    """
    「試しながら探す」と書いた求める値がとても多いときに, 書かない方が良いことが
    あると伝える関数

    1,000 個を求めて 1 回ずつ比べると, 谷がたくさんある式では試しながら探す方が
    良い答えになり, 谷が 1 つの式では, 書かない方が短い時間で良い答えになった.
    式からは谷の数が分からないので, 直す所にはしない. 回数も書いてあれば, 決めて
    書いたとみなす

    Parameters
    ----------
    reading: Reading
        読んだ行 (確認を求める文を notes に足す)

    Returns
    ----------
    None
    """
    count = value_count(reading)
    kinds = any(map(searched_kind, reading.unknowns.values()))
    if any(reading.tries.values()) or kinds or count <= MANY_VALUES:
        return
    for name in list(reading.tries)[:1]:
        number, line = reading.lines[("names", name)]
        reading.notes.append(Fault("names", number, line, (
            f"求める値が {count:,} 個あります。谷が 1 つの式で 1,000 個を求め"
            "て比べたときは、「試しながら探す」を書かない方が、短い時間で良い答"
            "えになりました。谷がたくさんある式では、書いた方が良い答えでした。"
            "どちらの式か分からなければ、両方を試して比べてください。このまま探"
            f"すなら、「{tries_example(MANY_TRIES)}」のように回数も書くと、この"
            "確認は出ません。"
        )))


def searched_span(item: dict) -> Optional[tuple[int, int]]:
    """
    試しながら探す求める値が取る, 最小と最大を返す関数

    Parameters
    ----------
    item: dict
        求める値の設定

    Returns
    ----------
    span: Optional[tuple[int, int]]
        最小と最大 (連続の値なら None)
    """
    kind = searched_kind(item)
    if kind == "integer":
        # 1 つずつ違う範囲では, 全ての中の最小と最大
        span: Any = (int(min(flat_numbers(item["low"]))),
                     int(max(flat_numbers(item["high"]))))
    else:
        span = {"": None, "binary": (0, 1)}.get(
            kind, (0, item.get(kind, 1) - 1)
        )

    return span


def number_span(shapes: Shapes, node: ast.AST) -> Optional[tuple[int, int]]:
    """
    番号に使う式の値の, 最小と最大を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        番号の式の構文木

    Returns
    ----------
    span: Optional[tuple[int, int]]
        最小と最大 (求める値か種類ごとの番号でないか, 決められなければ None)
    """
    number = shapes.count(node, signed=True)
    if number is not None:
        return number, number
    spans: list[Optional[tuple[int, int]]] = [None]
    if isinstance(node, ast.Name):
        item = shapes.reading.unknowns.get(node.id)
        if node.id in shapes.book.rows:
            spans = [number_span(shapes, shapes.book.rows[node.id])]
        elif item is not None:
            spans = [searched_span(item)]
        elif node.id in shapes.reading.kinds:
            spans = [(0, len(shapes.reading.kinds[node.id]) - 1)]
    elif isinstance(node, ast.Subscript):
        spans = [number_span(shapes, node.value)]
    elif isinstance(node, ast.Call) and node.args:
        name, first = node.func.id, node.args[0]
        count = shapes.count(first)
        if name == "arange" and count:
            spans = [(0, count - 1)]
        elif name == "cat":
            spans = [number_span(shapes, item) for item in node.args]
        elif name in KEEPING:
            spans = [number_span(shapes, first)]
    elif isinstance(node, ast.BinOp) and type(node.op) in WORKS:
        pair = [number_span(shapes, item) for item in (node.left, node.right)]
        if None not in pair:
            ends = [WORKS[type(node.op)](*ends)
                    for ends in itertools.product(*pair)]
            spans = [(min(ends), max(ends))]
    if None in spans:
        return None
    span = (min(low for low, _ in spans), max(high for _, high in spans))

    return span


def skipped_message(shapes: Shapes, tree: ast.AST) -> str:
    """
    順番や選択の数が, 選ぶ並びより少ないことを伝える関数

    「順: 求める 順列 8」で 10 か所の表から選ぶと, 残りの 2 か所を回らない答え
    になる. 計算はできるので, 書いたとおりでよいかの確認を求める

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        式の構文木

    Returns
    ----------
    message: str
        確認を求める文 (選ばれない所が無ければ空)
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        index = node.slice
        parts = index.elts if isinstance(index, ast.Tuple) else [index]
        for size, part in zip(shapes.tree(node.value) or [], parts):
            source = part
            while isinstance(source, ast.Name) and (
                source.id in shapes.book.rows
            ):
                source = shapes.book.rows[source.id]
            item = shapes.reading.unknowns.get(
                source.id if isinstance(source, ast.Name) else None, {}
            )
            count = item.get("order") or item.get("choice")
            if not count or not isinstance(size, int) or size <= count:
                continue
            name, value = ast.unparse(source), ast.unparse(node.value)
            right = f"順列 {size}" if "order" in item else f"{size} 択"
            message = (
                f"{name} の番号は 0 から {count - 1} までなので、{value} の "
                f"{size} 個のうち、後ろの {size - count} 個は選ばれません。全て"
                f"を使うなら、{name} の行に「{right}」と書いてください。"
            )
            return message

    return ""
