# 役割「式で組み立てる」の式で, 種類ごとの番号を付けた文字の列 (材質, 地点など)
# を使えるようにする所. 表の列はどれも (件数, 1) の並びなので, 番号として選ぶ所と
# モデルに渡す所を, 書いた人が軸の数を考えなくてよいように直す
import ast
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional

from ml_quest.compose_lines import (
    Fault, Reading, countable, is_port_name, kind_labels
)
from ml_quest.compose_names import kinds_text
from ml_quest.compose_shapes import Shapes, formula_texts, use_texts
from ml_quest.formula_syntax import (
    FUNCTIONS, FormulaError, clean_text, parse_formula
)

# 番号を受け取る関数の, 番号を渡す引数の位置
NUMBERED = {"one_hot": 0, "ce": 1, "nce": 1, "sum_at": 1, "min_at": 1,
            "max_at": 1}

# モデルに渡すために, 種類ごとに 0 と 1 を並べた値に付ける名前の終わり
MARKS = "の印"


def settle_kinds(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> None:
    """
    種類ごとの番号を付けた列を使う式を, 学習のコードで計算できる形に直す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (kinds に列の種類を残し, 式を替える. モデルに渡す列があれば, 種
        類ごとに 0 と 1 を並べた値の行を足す)
    data: Mapping[str, Optional[list]]
        データと, 前後の行の値の名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    None
    """
    # 文として読む列は, 番号に直すと読めなくなる
    written = set(reading.text_columns)
    kinds = {name: trait["names"] for name, trait in traits.items()
             if "names" in trait and name not in written}
    kinds |= {name: kinds[item["data"]] for name, item in reading.rows.items()
              if item["data"] in kinds}
    reading.kinds = {name: names for name, names in kinds.items()
                     if name not in reading.defined}
    if not reading.kinds:
        return
    marks = passed_marks(reading, data)
    name_sides(reading)
    try:
        shapes = Shapes(reading, data)
    except FormulaError:
        # 読めない式の直す所は, 後の突き合わせで伝える
        return
    respell(reading, lambda text: numbered_text(shapes, marks, text))
    for name, mark in marks.items():
        formula = f"one_hot({name}[:, 0], {len(reading.kinds[name])})"
        reading.values[mark] = formula
        reading.lines["names", mark] = (0, f"{mark} = {formula}")


def name_sides(reading: Reading) -> None:
    """
    番号を付けた列で選ぶ求める値の, 結果の表の行と列に, 種類の名前を付ける関数

    名前が無いと, 結果の表の行は 1 からの番号になり, 0 からの種類の番号と 1 つず
    れて読める

    Parameters
    ----------
    reading: Reading
        読んだ行 (書いた人が名前を付けていない求める値にだけ付ける)

    Returns
    ----------
    None
    """
    trees = [parsed(reading, text)
             for text in [*formula_texts(reading), *use_texts(reading)]]
    for tree in filter(None, trees):
        for held, axis, column in picks_in(reading, tree):
            item, names = reading.unknowns.get(held), reading.kinds[column]
            shape = (item or {}).get("shape") or []
            if axis < len(shape) and shape[axis] == len(names) and not (
                {"each", "order", "choice"} & set(item)
            ):
                item.update(kind_labels(item, {axis: names}))


def per_kind(reading: Reading, column: str) -> str:
    """
    求める値を, 列の種類の数だけ求める書き方を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    column: str
        番号を付けた列か, その前後の行の値の名前

    Returns
    ----------
    text: str
        例: 材質ごと (件 のように, 名前の後に「ごと」と書けない列では, 種類の数)
    """
    source = reading.rows.get(column, {}).get("data", column)
    names = reading.kinds[column]
    text = f"{source}ごと" if countable({source: names}) else str(len(names))

    return text


def kind_advice(reading: Reading, held: str, column: str) -> str:
    """
    求める値の数を, 列の種類の数に合わせる書き方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    held: str
        番号で選ぶ値の名前
    column: str
        番号に使った式

    Returns
    ----------
    text: str
        画面の文 (求める値を, 種類ごとの番号で選ぶ所でなければ空)
    """
    column = plain_text(reading, column)
    if held not in reading.unknowns or column not in reading.kinds:
        return ""
    size = per_kind(reading, column)
    text = (
        f"「{held}: 求める {size}」のように、数の代わりに「{size}」と書くと、い"
        "つも種類の数に合います。"
    ) if not size.isdigit() else ""

    return text


def plain_text(reading: Reading, text: str) -> str:
    """
    計算できる形に直した式を, 書いた人の書き方に戻す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        式. 例: k[材質[:, 0]]

    Returns
    ----------
    plain: str
        例: k[材質]
    """
    for name in reading.kinds:
        text = text.replace(f"{name}[:, 0]", name)

    return text


def passed_marks(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> dict[str, str]:
    """
    モデルにそのまま渡す列を, 種類ごとに 0 と 1 を並べた値に替える関数

    番号の大きさには意味が無いので, 番号のまま渡すと, 3 番が 1 番の 3 倍のように
    扱われる

    Parameters
    ----------
    reading: Reading
        読んだ行 (モデルの受け取るものの名前を替える)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    marks: dict[str, str]
        モデルにそのまま渡す列の名前から, 並べた値の名前
    """
    given = {name for item in reading.models.values()
             for name in item.get("inputs") or []}
    for text in [*formula_texts(reading), *use_texts(reading)]:
        given |= {item.id for item, _ in passed_names(reading, text)}
    taken = {*data, *reading.defined, *reading.broken, *FUNCTIONS}
    marks = {}
    for name in reading.kinds:
        # 前後の何行かを並べた値は, 1 件に 1 つの番号ではない
        if name in given and data.get(name) == [1]:
            marks[name] = f"{name}{MARKS}"
            while marks[name] in taken:
                marks[name] += "_"
    for name, network in reading.networks.items():
        inputs = reading.models[name].get("inputs")
        if not inputs or not marks.keys() & set(inputs):
            continue
        reading.models[name]["inputs"] = [marks.get(item, item)
                                          for item in inputs]
        ports = {}
        for index, port in enumerate(network["inputs"].values(), 1):
            source = marks.get(port["source"], port["source"])
            key = source if is_port_name(source) else f"in{index}"
            ports[key] = {**port, "source": source}
        network["inputs"] = ports

    return marks


def parsed(reading: Reading, text: str) -> Optional[ast.expr]:
    """
    式の構文木を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        式

    Returns
    ----------
    tree: Optional[ast.expr]
        構文木 (読めない式では None. 直す所は, 後の突き合わせで伝える)
    """
    try:
        tree = parse_formula(text, reading.models, mixed=True)
    except FormulaError:
        return None

    return tree


def passed_names(
    reading: Reading, text: str
) -> Iterator[tuple[ast.Name, ast.Call]]:
    """
    式の中で, 番号を付けた列をそのままモデルに渡す所を, 1 つずつ返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        式

    Yields
    ----------
    found: tuple[ast.Name, ast.Call]
        列の名前と, モデルの呼び出し
    """
    tree = parsed(reading, text)
    for node in ast.walk(tree) if tree is not None else ():
        if isinstance(node, ast.Call) and node.func.id in reading.models:
            for item in node.args:
                if isinstance(item, ast.Name) and item.id in reading.kinds:
                    yield item, node


def respell(reading: Reading, spell: Callable[[str], str]) -> None:
    """
    読んだ行の中の全ての式を直す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (途中の量, 繰り返し, 小さくするもの, 確認に使う値, 学習の後に使
        う値の式を替える)
    spell: Callable[[str], str]
        式を受け取り, 直した式を返す関数

    Returns
    ----------
    None
    """
    for part in ("values", "loops", "terms", "measures", "uses"):
        setattr(reading, part, respelled(spell, getattr(reading, part)))


def respelled(spell: Callable[[str], str], value: Any) -> Any:
    """
    辞書と並びの中の, 全ての式を直す関数

    Parameters
    ----------
    spell: Callable[[str], str]
        式を受け取り, 直した式を返す関数
    value: Any
        式か, 式を並べた辞書か並び

    Returns
    ----------
    changed: Any
        同じ形で, 式だけを直したもの
    """
    changed = value
    if isinstance(value, dict):
        changed = {key: respelled(spell, item) for key, item in value.items()}
    elif isinstance(value, list):
        changed = [respelled(spell, item) for item in value]
    elif isinstance(value, str):
        changed = spell(value)

    return changed


def spliced(text: str, changes: Mapping[tuple[int, int], str]) -> str:
    """
    式の中の, 名前の書いてある所だけを替える関数

    Parameters
    ----------
    text: str
        式
    changes: Mapping[tuple[int, int], str]
        構文木の位置 (始めと終わり) から, 替えた後の書き方

    Returns
    ----------
    spelled: str
        替えた式 (替える所が無ければ元の式)
    """
    if not changes:
        return text

    # 構文木の位置は, UTF-8 にしたときの何文字目か
    spelled = clean_text(text).encode()
    for (start, end), fixed in sorted(changes.items(), reverse=True):
        spelled = spelled[:start] + fixed.encode() + spelled[end:]

    return spelled.decode()


def numbered_text(shapes: Shapes, marks: Mapping[str, str], text: str) -> str:
    """
    番号を付けた列を使う所を, 学習のコードで計算できる書き方に直す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    marks: Mapping[str, str]
        モデルに渡す列の名前から, 種類ごとに 0 と 1 を並べた値の名前
    text: str
        式. 例: g(材質, 角度), one_hot(材質, 4), 特徴[材質]

    Returns
    ----------
    spelled: str
        直した式. 例: g(材質の印, 角度), one_hot(材質[:, 0], 4), 特徴[材質[:, 0]]
        (直す所が無ければ元の式)
    """
    reading = shapes.reading
    tree = parsed(reading, text) if any(
        name in text for name in reading.kinds
    ) else None
    if tree is None:
        return text
    changes = {
        (item.col_offset, item.end_col_offset): marks[item.id]
        for item, _ in passed_names(reading, text) if item.id in marks
    }
    for item in picked_names(shapes, tree):
        if shapes.data.get(item.id) == [1]:
            changes[item.col_offset, item.end_col_offset] = f"{item.id}[:, 0]"
    spelled = spliced(text, changes)

    return spelled


def picked_names(shapes: Shapes, tree: ast.expr) -> Iterator[ast.Name]:
    """
    番号を付けた列を, 1 件に 1 つの番号として渡す所を, 1 つずつ返す関数

    列は (件数, 1) の並びなので, 4 x 8 の表の行を選ぶと (件数, 1, 8) になり, 長さ
    1 の軸が残る. 1 列に並んだ値を選ぶ 摩擦[材質] は, ほかの列と同じ (件数, 1) に
    なるので, 直さない

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.expr
        式の構文木

    Yields
    ----------
    name: ast.Name
        列の名前
    """
    for node in ast.walk(tree):
        given: Iterable[ast.expr] = ()
        if isinstance(node, ast.Call) and node.func.id in NUMBERED:
            place = NUMBERED[node.func.id]
            given = node.args[place:place + 1]
        elif isinstance(node, ast.Subscript):
            parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [
                node.slice
            ]
            sizes = shapes.tree(node.value)
            if sizes is not None and (len(parts) < len(sizes) or any(
                isinstance(part, ast.Slice) for part in parts
            )):
                given = parts
        for item in given:
            if isinstance(item, ast.Name) and item.id in shapes.reading.kinds:
                yield item


def written_trees(reading: Reading) -> Iterator[tuple[str, str, ast.expr]]:
    """
    全ての式の構文木を, 書いた行と一緒に 1 つずつ返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Yields
    ----------
    found: tuple[str, str, ast.expr]
        欄の名前, 行の名前, 式の構文木
    """
    for place, name, text in written_formulas(reading):
        tree = parsed(reading, text)
        if tree is not None:
            yield place, name, tree


def written_formulas(reading: Reading) -> Iterator[tuple[str, str, str]]:
    """
    全ての式を, 書いた行と一緒に 1 つずつ返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Yields
    ----------
    found: tuple[str, str, str]
        欄の名前, 行の名前, 式
    """
    for name, text in reading.values.items():
        yield *reading.row_place(name), text
    for name, item in reading.states.items():
        for text in item.values():
            yield "names", name, text
    for place in ("terms", "measures", "uses"):
        for name, item in getattr(reading, place).items():
            for text in (item["formula"], *item.get("beside", [])):
                yield place, name, text


def column_of(reading: Reading, node: ast.AST) -> Optional[str]:
    """
    番号を付けた列をそのまま使う所なら, その列の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    node: ast.AST
        式の部分

    Returns
    ----------
    name: Optional[str]
        材質 か 材質[:, 0] か transpose(材質) なら, 列の名前 (ほかの式では None)
    """
    if isinstance(node, ast.Call) and node.func.id == "transpose" and (
        node.args
    ):
        node = node.args[0]
    source = node.value if isinstance(node, ast.Subscript) else node
    name = source.id if isinstance(source, ast.Name) and (
        source.id in reading.kinds
    ) else None

    return name


def picks_in(
    reading: Reading, tree: ast.expr
) -> Iterator[tuple[str, int, str]]:
    """
    番号を付けた列で値を選ぶ所を, 1 つずつ返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木

    Yields
    ----------
    found: tuple[str, int, str]
        選ばれる値の名前, 選ぶ軸の番号, 列の名前
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript) or not isinstance(
            node.value, ast.Name
        ):
            continue
        parts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [
            node.slice
        ]
        for axis, part in enumerate(parts):
            column = column_of(reading, part)
            if column is not None:
                yield node.value.id, axis, column


def calculated_columns(reading: Reading, node: ast.AST) -> Iterator[str]:
    """
    番号の大きさがそのまま計算に入る列を, 1 つずつ返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    node: ast.AST
        式の構文木

    Yields
    ----------
    name: str
        列の名前 (値を選ぶ番号, 番号を受け取る関数, 等しいかを比べる所に書いたも
        のは除く)
    """
    parts: list[ast.AST] = []
    direct = True
    if isinstance(node, (ast.BinOp, ast.UnaryOp)):
        parts = [getattr(node, side) for side in ("left", "right", "operand")
                 if hasattr(node, side)]
    elif isinstance(node, ast.Compare):
        parts = [node.left, *node.comparators]
        direct = not all(isinstance(sign, (ast.Eq, ast.NotEq))
                         for sign in node.ops)
    elif isinstance(node, ast.Subscript):
        parts, direct = [node.value], False
    elif isinstance(node, ast.Call):
        place = NUMBERED.get(node.func.id)
        parts = [item for index, item in enumerate(node.args)
                 if index != place]
        direct = node.func.id not in ("reshape", "int")
    for part in parts:
        name = column_of(reading, part)
        if name is None:
            yield from calculated_columns(reading, part)
        elif direct:
            yield name


def kind_faults(reading: Reading) -> list[Fault]:
    """
    番号を付けた列の使い方の, 直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ほかに直す所の無いもの)

    Returns
    ----------
    faults: list[Fault]
        初めに見つけた直す所 (無ければ空)
    """
    picked: dict[tuple[str, int], str] = {}
    for place, name, tree in written_trees(reading) if reading.kinds else ():
        message = few_message(reading, tree) or apart_message(reading, tree)
        for held, axis, column in picks_in(reading, tree):
            first = picked.setdefault((held, axis), column)
            if reading.kinds[first] != reading.kinds[column]:
                message = message or (
                    f"{held} を、{first} と {column} の両方の番号で選んでいます"
                    f"。{apart_text(reading, first, column)}列ごとに、{held} を"
                    "分けて求めてください。"
                )
        if message:
            return [Fault(place, *reading.lines[place, name], message)]

    return []


def few_message(reading: Reading, tree: ast.expr) -> str:
    """
    one_hot に渡す種類の数が, 列の種類より少ないことを伝える関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        直す所の文 (合っていれば空)
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or node.func.id != "one_hot":
            continue
        column = column_of(reading, node.args[0])
        count = node.args[1].value if isinstance(node.args[1], ast.Constant) \
            else None
        if column is not None and isinstance(count, int) and (
            count < len(reading.kinds[column])
        ):
            message = (
                f"{column} は {len(reading.kinds[column])} 種類なので、one_hot("
                f"{column}, {len(reading.kinds[column])}) と書いてください (今"
                f"は {count})。"
            )
            return message

    return ""


def apart_text(reading: Reading, first: str, second: str) -> str:
    """
    2 つの列に別々の番号を付けていることの説明を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    first: str
        列の名前
    second: str
        もう 1 つの列の名前

    Returns
    ----------
    text: str
        画面の文
    """
    text = (
        "2 つの列には同じ名前がほとんど無いので、番号を別々に付けてあります (0 番"
        f"は、{first} では「{reading.kinds[first][0]}」、{second} では「"
        f"{reading.kinds[second][0]}」)。"
    )

    return text


def apart_message(reading: Reading, tree: ast.expr) -> str:
    """
    別々に番号を付けた 2 つの列を比べていることを伝える関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木

    Returns
    ----------
    message: str
        直す所の文 (比べていなければ空)
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        first, second = (column_of(reading, side)
                         for side in (node.left, node.comparators[0]))
        if None not in (first, second) and (
            reading.kinds[first] != reading.kinds[second]
        ):
            message = (
                f"{first} と {second} は比べられません。"
                f"{apart_text(reading, first, second)}"
            )
            return message

    return ""


def kind_notes(reading: Reading) -> list[Fault]:
    """
    番号を付けた列の使い方の, 確認を求める所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    notes: list[Fault]
        確認を求める所 (1 つの列か値につき, 初めの 1 つ)
    """
    notes: dict[str, Fault] = {}
    for place, name, tree in written_trees(reading) if reading.kinds else ():
        line = reading.lines[place, name]
        for column in calculated_columns(reading, tree):
            names = reading.kinds[column]
            notes.setdefault(column, Fault(place, *line, (
                f"{column} は種類に付けた番号 ({kinds_text(names)}) なので、大き"
                "さに意味はありません。種類ごとに違う数を使うなら、「係数: 求め"
                f"る {per_kind(reading, column)}」の行を足して、係数[{column}] "
                "と書いてください。番号の順に意味があるなら、このままで構いませ"
                "ん。"
            )))
        for held, axis, column in picks_in(reading, tree):
            shape = reading.unknowns.get(held, {}).get("shape") or []
            count = len(reading.kinds[column])
            if reading.unknowns.get(held, {}).get("each") or not (
                axis < len(shape) and shape[axis] > count
            ):
                continue
            notes.setdefault(held, Fault(place, *line, (
                f"{column} は {count} 種類なので、{held} の {shape[axis]} 個のう"
                f"ち、後ろの {shape[axis] - count} 個は使われません。"
                f"{kind_advice(reading, held, column)}"
            )))
    for name, item in reading.unknowns.items():
        same = [column for column in reading.kinds if "each" in item
                and f"{column}ごと" in reading.lines["names", name][1]
                and not countable({column: reading.kinds[column]})]
        if same:
            notes.setdefault(name, Fault(
                "names", *reading.lines["names", name], (
                    f"「{same[0]}ごと」は、データの 1 件ごとに求める書き方なので"
                    f"、{same[0]} の列の種類ごとではありません。種類ごとに求め"
                    "るなら、入れるデータの列の名前を、「〜の名前」のように変え"
                    "てください。1 件ごとなら、このままで構いません。"
                )
            ))

    return list(notes.values())
