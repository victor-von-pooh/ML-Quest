# 役割「式で組み立てる」の, 範囲から取る座標とデータの行を 1 つずつの組にしている
# 式を伝える部分. 座標は, データとは別に何百個も引くので, 行と数がそろわず, 学習の
# 始めで止まる. 行ごとに座標を 1 つずつ引けば, 設計ごとに違う答えになるモデルを,
# どの場所でも学習できる
import ast
from typing import Any, Mapping, Optional

from ml_quest.compose_fit import written_trees
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_shapes import OUTSIDE, SAME_SIZE, Shapes, is_rows
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import formula_names, parse_formula

# 範囲から引いた座標の並ぶ軸 (データの件数と見分けるための大きさ)
POINTS = "座標の数"

# モデルのほかに, 渡した値を同じ位置どうしで組にする関数. cat と stack は, 先頭で
# ない軸につなぐときだけ
PAIRED = (*SAME_SIZE, "max", "min", "mse", "mae", "huber", "ce", "bce", "kl",
          "gauss_kl", "logp", "cat", "stack")


def place_faults(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[Fault]:
    """
    座標とデータの行を組にしている課題の, 直す行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ほかに直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)

    Returns
    ----------
    faults: list[Fault]
        座標の行と, その座標とデータの両方を使う, 学習の後に使う値の行 (組にし
        ていなければ空)
    """
    mixed = mixed_places(reading, data)
    if not mixed:
        return []

    # 1 行に並べて書いた座標は, 1 つの文で伝える
    lines: dict[int, list[str]] = {}
    for name in mixed:
        lines.setdefault(reading.lines[("names", name)][0], []).append(name)
    faults = []
    for number, names in lines.items():
        shown = reading.lines[("names", names[0])][1]
        given = "、".join(mixed[names[0]])
        rows = [place_row(reading, data, name, mixed[name][0])
                for name in names]
        faults.append(Fault(
            "names", number, shown,
            f"{'、'.join(names)} は、データの行とは別に、範囲から 1 回に何百個"
            f"も引く座標です。データの {given} とは数がそろわないので、組にして"
            "計算できません。行ごとに 1 つずつ引くと、組にできます。" + (
                "この書き方では、上下する回数は書けません。"
                if names[0] in reading.cycles else ""
            ),
            rows[0] if len(rows) == 1 else
            "と".join(f"「{row}」" for row in rows)
        ))

    return [*faults, *use_faults(reading, data, [*mixed])]


def mixed_places(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> dict[str, list[str]]:
    """
    データの行と組にしている座標を探す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    mixed: dict[str, list[str]]
        座標の名前から, 組にしているデータの名前 (1 件の形が分かるものだけ. 組
        にしている座標があれば, ほかの座標も並べる)
    """
    mixed: dict[str, list[str]] = {}
    if not reading.places or not data:
        return mixed

    # 座標の並ぶ軸を, 件数と違う大きさにして, 式の中の大きさを求め直す
    marks = {
        name: [POINTS, place.get("size", 1) if isinstance(place, dict) else 1]
        for name, place in reading.places.items()
    }
    outer = Shapes(reading, data, OUTSIDE, marks)
    for _, _, tree, sizes, _ in written_trees(Shapes(reading, data)):
        # 繰り返しの中の式では, 状態は始めの値の大きさをしている
        begun = {
            name: outer.tree(start) for loop in outer.book.loops.values()
            if loop.name == sizes.place for name, start in loop.starts.items()
        }
        shapes = Shapes(reading, data, sizes.place, {**marks, **begun})
        for node in ast.walk(tree):
            points, rows = [], []
            for item in paired_values(reading, shapes, node):
                first = (shapes.tree(item) or [None])[0]
                (points if first == POINTS else rows if is_rows(first)
                 else []).append(item)
            if not points or not rows:
                continue
            for name in used_in(points, shapes.book, reading.places):
                given = mixed.setdefault(name, [])
                given += [
                    column for column in used_in(rows, shapes.book, data)
                    if data[column] is not None and column not in given
                ]

    # 残した座標は, 行ごとに引く座標とも数がそろわないので, 全て一緒に直す
    found = [column for given in mixed.values() for column in given]
    mixed = {name: mixed.get(name) or found for name in reading.places
             if found}

    return mixed


def paired_values(
    reading: Reading, shapes: Shapes, node: ast.AST
) -> list[ast.expr]:
    """
    式の部分が, 同じ位置どうしで組にして計算する値を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    shapes: Shapes
        名前ごとの大きさ
    node: ast.AST
        式の部分

    Returns
    ----------
    values: list[ast.expr]
        組にする値 (組にする計算でなければ空)
    """
    values: list[ast.expr] = []
    if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
        values = [node.left, node.right]
    elif isinstance(node, ast.Compare):
        values = [node.left, *node.comparators]
    elif isinstance(node, ast.Name) and node.id in reading.models:
        # 名前だけで書いたモデルには, モデルの行に書いた値を渡す
        values = [ast.Name(id=name) for name in
                  reading.models[node.id].get("inputs") or []]
    elif isinstance(node, ast.Call) and (
        node.func.id in PAIRED or node.func.id in reading.models
    ):
        dim = next((item.value for item in node.keywords
                    if item.arg == "dim"), ast.Constant(value=0))
        joined = node.func.id in ("cat", "stack")
        values = [] if joined and shapes.count(dim, signed=True) == 0 else (
            node.args
        )

    return values


def used_in(
    trees: list[ast.expr], book: Book, names: Mapping[str, Any]
) -> list[str]:
    """
    式の計算に使う名前のうち, 渡した名前にあるものを並べる関数

    Parameters
    ----------
    trees: list[ast.expr]
        式の構文木
    book: Book
        途中の量と繰り返しの式
    names: Mapping[str, Any]
        探す名前

    Returns
    ----------
    found: list[str]
        使っている名前 (names の順)
    """
    used = {name for tree in trees for word in formula_names(tree)
            for name in book.reach(word)}
    found = [name for name in names if name in used]

    return found


def place_row(
    reading: Reading, data: Mapping[str, Optional[list]], name: str,
    column: str
) -> str:
    """
    データの行ごとに, 座標を 1 つずつ引く行を書く関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    name: str
        座標の名前
    column: str
        行の数をそろえるデータの名前

    Returns
    ----------
    row: str
        例: x = -1 + 2 * uniform_noise(左)
    """
    shape, place = data[column], reading.places[name]

    # 1 件の中身が多いデータでは, 1 つ目の値だけを使って行の数をそろえる
    rest = "".join(", 0" for _ in shape[1:])
    single = column if shape == [1] else f"{column}[:, :1{rest}]"
    low, high, size = (
        [place["low"], place["high"], place["size"]]
        if isinstance(place, dict) else [*place, 1]
    )
    drawn = f"uniform_noise({single})" if size == 1 else (
        f"uniform_noise({single} * ones(1, {size}))"
    )
    width = "" if high - low == 1 else f"{high - low:g} * "
    row = f"{name} = {'' if low == 0 else f'{low:g} + '}{width}{drawn}"

    return row


def use_faults(
    reading: Reading, data: Mapping[str, Optional[list]], places: list[str]
) -> list[Fault]:
    """
    行ごとに引く座標とデータから決まる使う値で, 座標も渡す書き方を伝える関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    places: list[str]
        データの行と組にしている座標の名前

    Returns
    ----------
    faults: list[Fault]
        使う値の行ごとの直す所 (もう渡しているか, 座標を使わない行は除く)
    """
    book, faults = Shapes(reading, data, OUTSIDE).book, []
    for name, item in reading.uses.items():
        tree = [parse_formula(item["formula"], reading.models, True)]
        kept = used_in(tree, book, dict.fromkeys(places))
        if kept and not item.get("takes"):
            number, shown = reading.lines[("uses", name)]
            title, sign, formula = shown.partition(":")
            taken = ", ".join([*kept, *used_in(tree, book, data)])
            faults.append(Fault(
                "uses", number, shown,
                f"学習の後は、{'、'.join(kept)} も、データと同じ表の列で渡しま"
                "す。",
                "" if "(" in title or not sign else
                f"{title.strip()} ({taken} を渡す): {formula.strip()}"
            ))

    return faults
