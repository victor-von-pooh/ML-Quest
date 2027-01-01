# 役割「式で組み立てる」の, 学習の後に使う値の行. 並べて見せる値を読み, 式を確か
# め, 書いた式から書き方の候補を作る. 計算はしないので PyTorch を読まない
import ast
import copy
from dataclasses import replace
from typing import Iterable, Mapping, Optional

from ml_quest.compose_axes import (
    axes_message, is_axis_lost, mixed_message
)
from ml_quest.compose_check import (
    Checker, called_names, movable_parts, used_names
)
from ml_quest.compose_compared import compared_message
from ml_quest.compose_counts import COUNT, counted_message, counting
from ml_quest.compose_file_axes import placed_note
from ml_quest.compose_fit import misfit
from ml_quest.compose_fixed_rows import fixed_rows, row_trees
from ml_quest.compose_handed import (
    check_counts, check_evens, drawn_reading, given_reading
)
from ml_quest.compose_heights import (
    height_message, height_samples, place_message
)
from ml_quest.compose_joined import joins_rows
from ml_quest.compose_kinds import plain_text
from ml_quest.compose_language import is_language, writing_names
from ml_quest.compose_laws import law_samples, splits_rows
from ml_quest.compose_lines import (
    Fault, Reading, form_of, plain_line, split_outside
)
from ml_quest.compose_names import PER_NAMES, is_one_network, size_text
from ml_quest.compose_pooled import is_call, opened_row, pooled_message
from ml_quest.compose_range_shapes import item_form_note, range_form_way
from ml_quest.compose_ranged import (
    keep_ranged, mixed_places_text, ranged_note, ranged_use, spread_places,
    spread_use
)
from ml_quest.compose_repair import (
    like_written, repaired, short_message, sure_line, titled
)
from ml_quest.compose_routes import name_columns, route_message, route_note
from ml_quest.compose_row_names import is_parted, rows_side
from ml_quest.compose_shapes import (
    OUTSIDE, Shapes, formula_texts, is_rows, opened, passed_trees
)
from ml_quest.compose_sides import carried, first_side, side_of
from ml_quest.compose_solids import (
    form_message, given_names, line_message, side_message, slice_note,
    written_form
)
from ml_quest.compose_sounds import add_beside, sound_message
from ml_quest.compose_takes import (
    NEARED, Taken, check_takes, cut_book, handed_file, handed_for,
    is_takeable, is_wave, taken_message, taken_title, use_line
)
from ml_quest.compose_voxels import (
    DATA, DRAWN, FIXED, PLACES, array_message, array_note, array_samples,
    is_array
)
from ml_quest.formula_book import STEP, Book
from ml_quest.formula_syntax import DRAWS, FUNCTIONS, parse_formula
from ml_quest.graph_parts import known_mark

# 候補の数の上限
MOST_SAMPLES = 3

# 1 件ごとに求める値から作った値の候補に添える, どの件の値かを伝える文
SEEN = "学習に使った件で計算した値です。初めて見る件の結果ではありません。"

# 数を決めて乱数を引く関数から, 引数の何番目が件の数か
PLACED = {"normal": 0, "uniform": 0, "randint": 1}


def check_uses(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping],
    levels: Optional[Mapping[str, int]] = None
) -> None:
    """
    学習の後に使う値の式を確かめ, 直す所を足す関数

    ML-Found は, 使うときと違う答えになる式 (ほかの件の値を使うものなど) を,
    学習の前に試して止める. ここでは, 書いた行だけで分かるものを先に伝える

    Parameters
    ----------
    reading: Reading
        読んだ行 (faults か unfit に足す)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        画像や配列の名前から, データを入れたときの形の記録
    levels: Optional[Mapping[str, int]] = None
        0 から離れた値の数の列の名前から, 大体の平均 (分からなければ None)

    Returns
    ----------
    None
    """
    if not reading.uses:
        return
    checker = counting(Checker(reading, data, traits, levels))
    texts = {name: item["formula"] for name, item in reading.uses.items()}
    for name, item in reading.uses.items():
        fault = use_fault(checker, name, item)
        if fault is not None:
            reading.faults.append(fault)
    if reading.faults:
        return

    # 直した行の例が書いた行と同じ形になるように, 横に並べる音を足す前に確かめる
    check_takes(reading, data, traits)
    if not reading.faults:
        check_evens(checker)
    counted = set() if reading.faults else check_counts(reading, data)
    if not reading.faults:
        check_mixed(checker, counted, texts)
    if reading.faults:
        return
    for item in reading.uses.values():
        if use_kind(checker, item["formula"])[0] == DATA:
            add_beside(reading, data, traits, item)

    # 大きさの食い違い. 形を変えられるデータの今の形とだけ合わない所は, 分け
    # て伝える
    fixed, current = (
        Shapes(reading, sizes, OUTSIDE)
        for sizes in (opened(data, movable_parts(data, traits)), data)
    )
    measured = any(
        given_names(reading, data, parse_formula(item["formula"],
                                                 reading.models))
        for item in reading.terms.values()
    )
    for name, item in reading.uses.items():
        number, shown = reading.lines[("uses", name)]
        for text in (item["formula"], *item.get("beside", [])):
            tree = parse_formula(text, reading.models, mixed=True)
            for shapes, found in (
                (fixed, reading.faults), (current, reading.unfit)
            ):
                message = misfit(shapes, tree, None) or (
                    passed_message(shapes, tree)
                )
                if message:
                    found.append(Fault("uses", number, shown, message))
                    break
        side = rows_side(current, parse_formula(item["formula"],
                                                reading.models, mixed=True))
        if side is not None:
            item["rows"] = side
        name_columns(fixed, item)
        lost = route_message(fixed, item)
        if lost:
            reading.faults.append(Fault("uses", number, shown, lost))
            continue
        note, example = route_note(fixed, name, item)
        if note:
            reading.notes.append(Fault("uses", number, shown, note, example))
        formed = form_of(item) is not None
        kind = use_kind(checker, item["formula"])[0]
        silent = sound_message(reading, data, item) if kind == DATA else ""
        if silent:
            reading.faults.append(Fault("uses", number, shown, silent))
            continue
        ranged = reading.ranged.get(item["formula"])
        if ranged is not None:
            message = item_form_note(form_of(item), ranged) if formed else (
                ranged_note(reading, item["formula"])
                + range_form_way(reading, item, ranged)
            )
            reading.notes.append(Fault("uses", number, shown, message))
            if not formed:
                continue
        turned = placed_note(reading, data, item)
        if turned:
            reading.notes.append(Fault("uses", number, shown, turned))
        message = side_message(reading, item, measured) if formed else (
            slice_note(reading, data, item) or array_note(
                reading, data, name, item, kind
            )
        )
        if message:
            (reading.faults if formed and measured else reading.notes).append(
                Fault("uses", number, shown, message)
            )


def passed_message(shapes: Shapes, tree: ast.AST) -> str:
    """
    モデルに渡している値の大きさが, 学習のときと違うことを伝える文を返す関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        使う値の構文木

    Returns
    ----------
    message: str
        直す所の文 (合っているか, 大きさが分からなければ空)
    """
    for node in ast.walk(tree):
        network = shapes.reading.networks.get(
            node.func.id if isinstance(node, ast.Call) else None, {}
        )
        ports = network.get("inputs", {}).values()
        for port, given in zip(ports, getattr(node, "args", [])):
            written, sizes = port.get("shape"), shapes.tree(given)

            # 画像や波形のモデルは, 大きさが違っても使える
            if not (written and sizes) or len(written) > 1 or (
                sizes[-1] in (*written, None)
            ):
                continue
            message = (
                f"モデル {node.func.id} が受け取る値は 1 件に "
                f"{size_text(written)} 個ですが、{ast.unparse(given)} は 1 件"
                f"に {sizes[-1]} 個です。"
            )
            return message

    return ""


def check_mixed(
    checker: Checker, counted: set[str], texts: Mapping[str, str]
) -> None:
    """
    測った値を渡す全ての行で, 渡した件の間で混ぜる計算が無いかを確かめ, 直す所を足
    す関数

    乱数で作る値を渡す課題では, 学習のときの件がデータの件ではないので, 渡す値を
    データとみなして確かめる. 渡す値を 1 件だけで作る課題は, 学習はできて, 学習の
    後に使えないだけなので, 止めずに, 確認を求める所に足す

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの (直す所の無い行. 直す所を faults か notes に足す)
    counted: set[str]
        件の数の書き方を先に直す, 使う値の名前 (直した後の式で確かめる)
    texts: Mapping[str, str]
        使う値の名前から, 書いた式 (範囲全体の図にする式も, 点を並べる前のまま)

    Returns
    ----------
    None
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    for name, item in reading.uses.items():
        message, example = mixed_rows_message(
            checker, name, {**item, "formula": texts[name]}
        ) if item.get("takes") and name not in counted else ("", "")
        if not message:
            continue
        single = all((shapes.tree(ast.Name(id=key)) or [None])[0] == 1
                     for key in item["takes"])
        head = (f"学習はできますが、このままでは「{name}」を推論の段階で使えませ"
                "ん。") if single else ""
        (reading.notes if single else reading.faults).append(Fault(
            "uses", *reading.lines[("uses", name)], f"{head}{message}", example
        ))


def mixed_rows_message(
    checker: Checker, name: str, item: Mapping
) -> tuple[str, str]:
    """
    測った値を渡す行の中で, 渡した件の間で混ぜる計算の直し方を伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    message: str
        直す所の文 (混ぜる計算が無ければ空)
    example: str
        直した行 (この行を直さなくてよいか, 書き直せなければ空)
    """
    message, example, traits = "", "", dict(checker.traits)
    traits.update({
        key: {**traits.get(key, {}), "complex": True} for key in item["takes"]
        if is_wave(checker.reading, checker.data, checker.traits, key)
    })

    # 整数の乱数は, 件を選ぶために引いたのかが分からない. 書いた数だけ並ぶ値とみな
    # しても混ぜているときだけ, 書いたとおりの行で伝える
    for reading in (drawn_reading(checker.reading), checker.reading):
        made, data = given_reading(reading, checker.data, item)
        made.uses = {name: item}
        given = Checker(made, data, traits, checker.levels)
        message, example = gathered_message(given, item["formula"], DATA), ""
        if not message:
            message, example = compared_message(given, name)
        if not message:
            message, example = pooled_message(given, name)
        if not message:
            break

    return message, example


def beside_line(checker: Checker, shown: str, text: str) -> str:
    """
    「残り (耳 と並べる): 残り」の, 並べる値の式だけを直した行を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    shown: str
        書いた行
    text: str
        並べる値の式

    Returns
    ----------
    line: str
        直した行 (直し方を言い切れないか, 行の中のどこが式かを決められなければ空)
    """
    fixed = repaired(checker, text, mixed=True, sure=True)
    title, *rest = split_outside(plain_line(shown), ":", 1)
    name, opening, noted = title.partition("(")
    line = f"{name}{opening}{noted.replace(text, fixed)}: {''.join(rest)}" if (
        fixed and noted.count(text) == 1
    ) else ""

    return line


def use_fault(checker: Checker, name: str, item: dict) -> Optional[Fault]:
    """
    使う値 1 つの, 直す所を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値の式と, 並べて見せる値の式 (立体にする式なら surface, 輪郭にする
        式なら outline を足す)

    Returns
    ----------
    fault: Optional[Fault]
        直す所 (無ければ None)
    """
    reading, formula = checker.reading, item["formula"]
    number, shown = reading.lines[("uses", name)]
    message = (counted_message(checker, formula, used=True)
               or checker.formula_message(formula))
    if message:
        told, plain = place_message(
            checker, name, item, use_kind(checker, formula)[0]
        ) if is_axis_lost(item, message) else ("", "")
        if told:
            return Fault("uses", number, shown, told, plain)
        fixed = like_written(repaired(checker, formula, mixed=True), shown)
        told, plain = axes_message(checker, name, item, message)
        if told:
            message, fixed = told, plain
        return Fault(
            "uses", number, shown, short_message(message, fixed),
            titled(reading, "uses", name, fixed) if fixed else "",
            "" if told else sure_line(checker, ("uses", name), formula)
        )
    for text in item.get("beside", []):
        message = checker.formula_message(text)
        if message:
            return Fault("uses", number, shown, f"並べる値「{text}」の書き方が"
                         f"合いません。{message}",
                         sure=beside_line(checker, shown, text))

    # 式や途中の量に直す所が残る間は, 何から決まる値かを決められない
    if reading.faults:
        return None
    if uses_text(checker, formula):
        return Fault("uses", number, shown,
                     text_message(checker, name, formula))
    texts = [text for text in item.get("beside", [])
             if uses_text(checker, text)]
    if texts:
        plain = [text for text in item["beside"] if text not in texts]
        return Fault(
            "uses", number, shown,
            f"並べる値「{'」と「'.join(texts)}」は、文か言語モデルを使うので、新"
            f"しい文を渡す推論の段階では計算できません。「{name}」は、並べる値か"
            "ら外せば使えます。",
            taken_title(name, {**item, "beside": plain},
                        item.get("takes", []))
        )
    # 式と同じ名前は, 名前だけの式なら同じ値を指すので使える. 範囲全体の図にする式
    # は, 点を並べる式に書き換えるので, 同じ値にならない
    kind, places = use_kind(checker, formula)
    if name in checker.names and (formula.strip() != name or (
        kind == DATA and places
    )):
        return Fault(
            "uses", number, shown,
            f"「{name}」は、式で使っている名前と同じです。図や表で見分けられる"
            "ように、別の名前にしてください。",
            taken_title(f"{name}の見本", item, item.get("takes", []))
        )
    fault = fixed_fault(checker, name, item)
    if fault is not None:
        return fault
    if item.get("takes"):
        message, example = dropped_message(checker, name, item)
        if not message and kind == DATA and places:
            message, example = untaken_message(checker, name, item, places)
        spread = spread_places(checker, item)
        if not message and kind == DATA and {*places} - {*spread}:
            message, example = mixed_takes_message(checker, name, item)
        places = spread
        if not message:
            message, example = taken_message(
                reading, checker.data, name, item, places
            )
        if message:
            return Fault("uses", number, shown, message, example)
    message = "" if kind == FIXED else gathered_message(checker, formula, kind)
    if kind == DATA and not message and not reading.graph:
        message, example = compared_message(checker, name)
        if not message:
            message, example = pooled_message(checker, name)
        if message:
            return Fault("uses", number, shown, message, example)
    if places and not message and (kind == DATA or item.get("takes")):
        message, example = spread_use(checker, name, item, places)
        if message:
            return Fault("uses", number, shown, message, example)
        formula = item["formula"]
    form = None if message else written_form(reading, checker.data, item)
    if form_of(item) and form and kind != PLACES:
        told, plain = height_message(checker, name, item, kind)
        if told:
            return Fault("uses", number, shown, told, plain)
    if form_of(item) and form and is_array(reading, checker.data, item):
        message = array_message(reading, checker.data, name, item, kind)
        if formula not in reading.ranged:
            item.setdefault("cell", 1)
    elif form:
        message = form_message(reading, checker.data, item, form)
        item.setdefault(form.key, True)
        told, plain = place_message(checker, name, item, kind)
        if told:
            return Fault("uses", number, shown, told, plain)
        told, plain = ("", "") if message else mixed_message(
            checker, name, item
        )
        if told:
            return Fault("uses", number, shown, short_message(told, plain),
                         titled(reading, "uses", name, plain) if plain else "")
    elif not message:
        message = line_message(reading, checker.data, item)
    others = [(text, *use_kind(checker, text))
              for text in spread_beside(checker, name, item)]

    # 1 件ごとに求める値のある課題では, 求めた値とデータの行がそろえば並べられる
    joined = each_names(reading) and {DATA, FIXED} <= {
        kind, *(other for _, other, _ in others)
    }
    for text, other, mixed in others:
        paired = other == kind or {other, kind} == {DATA, DRAWN}
        if joined and {other, kind} <= {DATA, FIXED}:
            paired = meets_rows(checker, formula, text)
        if not message and (not paired or mixed and other == DATA):
            message = (
                f"並べる値「{text}」は、使う値と件や点がそろわないので、並べら"
                "れません。同じデータか、同じ座標から決まる値を書いてください。"
            ) + each_advice(checker, {formula: kind, text: other})
        elif not message and kind == other == DATA:
            message = unpaired_message(checker, formula, text) or (
                compared_message(checker, name, text)[0]
            )
    fault = Fault("uses", number, shown, message) if message else None

    return fault


def fixed_fault(
    checker: Checker, name: str, item: dict
) -> Optional[Fault]:
    """
    行の数が決まっている求める値を, 件や点ごとの値とつなぐ使う値の, 直す所を返す関
    数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値の設定

    Returns
    ----------
    fault: Optional[Fault]
        直す所 (無ければ None). 学習では使わない途中の量の中にあれば, その行を指す
    """
    reading = checker.reading
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    rows = row_trees(Shapes(reading, checker.data, OUTSIDE), tree)

    # 立体と輪郭の行の掛け算は, 後で, 格子の配列とみなして確かめる
    formed = form_of(item) is not None
    for place, key, part in (
        *(("names", row, part) for row, part in rows.items()),
        ("uses", name, tree)
    ):
        message, fixes = fixed_rows(checker, part, formed)
        if not message:
            continue
        number, shown = reading.lines[(place, key)]

        # 直した行にも直す所があるなら, 写しても進めないので, 次の直し方を出す
        fixes = [
            (way, text) for way, text in fixes if place == "names"
            or use_fault(checker, name, {**item, "formula": text}) is None
        ]
        if not fixes:
            return Fault(place, number, shown, message)
        way, text = fixes[0]
        text = like_written(plain_text(reading, text), shown)
        example = f"{key} = {text}" if place == "names" else (
            titled(reading, place, name, text)
        )
        return Fault(place, number, shown, message + way, example)

    return None


def untaken_message(
    checker: Checker, name: str, item: dict, places: list[str]
) -> tuple[str, str]:
    """
    データと範囲の座標の両方を使う行で, 測った値を渡さずに書けば, 範囲全体の図にな
    ることを伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値の式と, 渡す名前
    places: list[str]
        式が使う座標の名前

    Returns
    ----------
    message: str
        直す所の文 (途中の量に測った値を渡す行では空)
    example: str
        直した行 (決まらなければ空)
    """
    names = item["takes"]
    if not {*names} <= {*places, *checker.data}:
        return "", ""
    plain = {key: value for key, value in item.items()
             if key not in ("takes", "lent")}
    message, example = spread_use(checker, name, plain, places)
    if message:
        return message, example
    given = "、".join(key for key in names if key not in places)
    form, ranged = form_of(plain), checker.reading.ranged[plain["formula"]]
    made = f"1 件につき {size_text(ranged.counts)} の、範囲全体の値" if (
        form is None
    ) else f"1 件につき 1 つずつ、{form.file}"
    message = f"「を渡す」を消すと、{made}になります。" + (
        f"{given} は、書かなくても、学習の後に新しい値を渡せます。" if given else ""
    )
    line = taken_title(name, item, [])

    return message, plain_text(checker.reading, line)


def mixed_takes_message(
    checker: Checker, name: str, item: Mapping
) -> tuple[str, str]:
    """
    データから決まる値と, 範囲から取る座標を一緒に渡す行の, 直す所を伝える文を返す
    関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    message: str
        直す所の文
    example: str
        座標を渡さず, 範囲全体の図にした行 (図にできなければ空)
    """
    reading = checker.reading
    given = [key for key in item["takes"] if key not in reading.places]
    placed = [key for key in item["takes"] if key in reading.places]
    kept = {**item, "takes": dict.fromkeys(given)}
    places = spread_places(checker, kept) if given and placed else []
    if not places:
        return mixed_places_text(use_kind(checker, item["formula"])[1]), ""
    ranged = ranged_use(checker, item["formula"], places, given)
    message = (
        f"{'、'.join(placed)} は範囲から取る座標なので、データから計算する "
        f"{'、'.join(given)} と一緒には渡せません。{'、'.join(placed)} を渡す名前か"
        f"ら外すと、1 件につき {size_text(ranged.counts)} の、範囲全体の値になりま"
        "す。"
    )

    return message, plain_text(reading, taken_title(name, item, given))


def dropped_message(
    checker: Checker, name: str, item: Mapping
) -> tuple[str, str]:
    """
    測った値を渡せない課題で, 渡さない行に直せば, 新しいデータに使えることを伝える
    文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: Mapping
        使う値の式と, 渡す名前

    Returns
    ----------
    message: str
        直す所の文 (測った値を渡せる課題と, 直しても新しいデータに使えない値では
        空)
    example: str
        直した行 (文が空なら空)
    """
    reading, data = checker.reading, checker.data
    if is_takeable(reading):
        return "", ""
    tree = parse_formula(item["formula"], reading.models, mixed=True)

    # グラフのデータでは, 1 行が何の値かが分かるときだけ, 新しいデータに使える
    plain = {"rows": rows_side(Shapes(reading, data, OUTSIDE), tree), **{
        key: value for key, value in item.items()
        if key not in ("takes", "lent")
    }}
    kinds = use_kinds(replace(reading, uses={name: plain}), data)
    if kinds[name] != DATA or use_fault(checker, name, plain) is not None:
        return "", ""
    used = used_names(tree, Shapes(reading, data).book)
    given = [key for key in data if key in used and key not in reading.defined]
    made = [key for key in item["takes"] if key not in given]
    reason = (
        f"この課題では、{'、'.join(made)} に測った値を渡せません。" if made else
        "この課題では、「を渡す」を書かなくても、新しいデータに使えます。"
    )
    message = (
        f"{reason}「を渡す」を消すと、学習の後に、新しい {'、'.join(given)} から"
        "計算できます。"
    )

    return message, taken_title(name, item, [])


def spread_beside(checker: Checker, name: str, item: dict) -> list[str]:
    """
    使う値の横に並べる値も, データと座標の両方を使うなら範囲全体の図にする関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    item: dict
        使う値の設定 (beside の式を, 書き換えたものに替える)

    Returns
    ----------
    texts: list[str]
        並べる値の式 (無ければ空)
    """
    texts, takes = [], item.get("takes")
    main = checker.reading.ranged.get(item["formula"])
    for text in item.get("beside", []):
        kind, places = use_kind(checker, text)
        if takes:
            # 測った値を渡す行では, 並べる値も, 主な値の図にした座標だけを広げる
            axes = {axis.name for axis in main.axes} if main else {}
            places = [name for name in places if name in axes]
        ranged = ranged_use(checker, text, places, takes or ()) if (
            places and (kind == DATA or takes)
        ) else None
        ranged = None if ranged is None or ranged.crowded else ranged
        if ranged is not None:
            keep_ranged(checker.reading, name, ranged)
        texts.append(text if ranged is None else ranged.formula)
    if texts:
        item["beside"] = texts

    return texts


def use_kind(checker: Checker, text: str) -> tuple[str, list[str]]:
    """
    式の値が何から決まるかと, 使っている座標を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    kind: str
        DATA, PLACES, DRAWN, FIXED のどれか
    places: list[str]
        使っている, 範囲から取る座標の名前
    """
    reading, book = checker.reading, Shapes(checker.reading, checker.data).book
    tree = parse_formula(text, reading.models, mixed=True)
    used = used_names(tree, book)
    places = [name for name in reading.places if name in used]

    # 学習するモデルの無い課題では, いつも全ての件を一度に使うので, データは決ま
    # っている値と同じ. 件をまとめた値 (新しい点での予測など) も, 座標と一緒に計
    # 算した値も, 求めた値の横に並べたデータも残せる. 形から探す式の課題と, 行の
    # 組か順に頼る式のある課題は, 行を学習用とテスト用に分けるときだけ, 件ごとの
    # 値になる
    parted = splits_rows(reading, checker.data) if (
        reading.law is not None
    ) else reading.networks and not joins_rows(reading, checker.data)
    given = used & set(checker.data) - set(reading.defined)

    # 「件数」はその課題では表の行の数に決まるので, 乱数で作る値に数えない
    counted = bool(reading.networks) and COUNT in used
    kind = (
        DATA if parted and given else PLACES if places
        else DRAWN if counted or redrawn(reading, book, tree, used) else FIXED
    )

    return kind, places


def use_kinds(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> dict[str, str]:
    """
    学習の後に使う値ごとに, 何から計算し直せるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所が無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    kinds: dict[str, str]
        使う値の名前から, DATA, PLACES, DRAWN, FIXED のどれか. 測った値を渡して計
        算する値は, 何から作って学習したかに依らず DATA. 学習に使った件と 1 つず
        つ対応する値と, 作る数を「件数」で書いていない乱数の値は, 計算し直せない
        ので空. グラフのデータから計算する値は, 1 枚ずつに分けて学習し, 1 行が何
        の値かが分かるときだけ DATA
    """
    checker, book = Checker(reading, data, {}), Shapes(reading, data).book
    each = each_names(reading)
    kinds = {}
    for name, item in reading.uses.items():
        takes = item.get("takes", {})
        tree = parse_formula(item["formula"], reading.models, mixed=True)
        used = used_names(tree, cut_book(book, takes))
        kind = DATA if takes else use_kind(checker, item["formula"])[0]
        if kind == FIXED and is_rowed(checker, tree, used):
            kind = DATA
        held = kind == DATA and used & each or (
            kind == DRAWN and COUNT not in used
        ) or reading.graph and kind == DATA and not (
            is_parted(reading) and item.get("rows")
        )
        kinds[name] = "" if held else kind

    return kinds


def is_rowed(checker: Checker, tree: ast.expr, used: set[str]) -> bool:
    """
    求めた値とデータから, 1 件ごとに計算する値かを返す関数

    モデルを学習しない課題では, 全ての件を一度に使うので, 学習の間は決まった値と
    して扱う. 学習の後は, 新しい件を渡して計算し直せる

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    tree: ast.expr
        式の構文木
    used: set[str]
        式の計算に要る全ての名前

    Returns
    ----------
    rowed: bool
        データを使い, 件数の軸があるなら True. 件数の軸が先頭に無い値も, ML-Found
        が件を先頭に移して残すので True. 大きさが分からない値も True で, 作れな
        いときは, ML-Found が学習の終わりに理由を伝える. 繰り返しの状態は, 全ての回数の値を並べた大きさで見る. 学習の件と
        1 つずつ対応する値を使う式は除く. 前後の行の差に合う式を探す課題でも,
        見つけた式に列をそのまま渡す値は, 1 件ごとに計算し直せる
    """
    reading = checker.reading
    given = used & set(checker.data) - set(reading.defined)
    paired = any(reading.unknowns.get(name, {}).get("each") for name in used)
    if not given or paired or reading.networks:
        return False
    sizes = Shapes(reading, checker.data, OUTSIDE).tree(tree)
    rowed = sizes is None or any(map(is_rows, sizes))

    return rowed


def redrawn(
    reading: Reading, book: Book, tree: ast.expr, used: set[str]
) -> bool:
    """
    計算するたびに乱数を引き直す値かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    book: Book
        途中の量と繰り返しの式
    tree: ast.expr
        式の構文木
    used: set[str]
        式の計算に要る全ての名前

    Returns
    ----------
    fresh: bool
        式か, 「=」の行か, 繰り返しの中で乱数を引くなら True. 「:」の行の乱数
        は, 1 度だけ引いてずっと同じ値を使うので, 決まっている値と同じ
    """
    loops = {id(loop): loop for name, loop in book.owners.items()
             if name in used}
    trees = [
        tree, *(row for name, row in book.rows.items()
                if name in used and name not in reading.constants),
        *(row for loop in loops.values()
          for row in (*loop.starts.values(), *loop.nexts.values()))
    ]
    fresh = any(name in DRAWS for row in trees for name in called_names(row))

    return fresh


def meets_rows(checker: Checker, *texts: str) -> bool:
    """
    データの 1 件ごとに求める値かデータから作った値の, 行がそろうかを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    *texts: str
        横に並べる値の式

    Returns
    ----------
    met: bool
        どれも全ての件の値か, どれも選んだ件の値なら True (大きさが分からない式
        は, そろうとみなす. ML-Found が, 学習の前に行の数を確かめる)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    rowed = each_names(reading) | {*checker.data} - {*reading.defined}
    trees = [parse_formula(text, reading.models, mixed=True)
             for text in texts]
    if not all(used_names(tree, shapes.book) & rowed for tree in trees):
        return False

    # 始めの 8 件のように選んだ値では, 先頭の軸だけが分からない (None)
    sizes = [shapes.tree(tree) for tree in trees]
    met = None in sizes or all(sizes) and len({size[0] for size in sizes}) == 1

    return met


def each_advice(checker: Checker, kinds: Mapping[str, str]) -> str:
    """
    件の数を数で書いた求める値に, 1 件ごとに求める書き方を伝える文を作る関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    kinds: Mapping[str, str]
        並べられない 2 つの式から, 何から決まるか

    Returns
    ----------
    advice: str
        書き方を伝える文 (データの横に, 112 x 4 のように件の数から書いた求める値
        を使う値を並べる行でなければ空)
    """
    reading = checker.reading
    if {*kinds.values()} != {DATA, FIXED} or reading.graph or (
        reading.law is not None
    ):
        return ""
    text = next(text for text, kind in kinds.items() if kind == FIXED)
    used = used_names(parse_formula(text, reading.models, mixed=True),
                      Shapes(reading, checker.data).book)
    for name, item in reading.unknowns.items():
        count, *rest = item.get("shape") or [1]
        if name in used and count > 1 and rest and not item.get("each"):
            advice = (
                f"{name} の {count} がデータの件の数なら、「{name}: 求める 件ご"
                f"と {size_text(rest)}」のように書くと、データと並べられます。"
            )
            return advice

    return ""


def each_names(reading: Reading) -> set[str]:
    """
    学習するモデルと一緒に, データの 1 件ごとに求める値の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: set[str]
        名前 (グラフのデータでは, 1 件が何行かになるので空)
    """
    if reading.graph or reading.law is not None or not reading.networks:
        return set()
    names = {name for name, item in reading.unknowns.items()
             if item.get("each")}

    return names


def uses_text(checker: Checker, text: str) -> bool:
    """
    文か学習済みの言語モデルを使う式かを返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式

    Returns
    ----------
    used: bool
        文の行の名前か学習済みの言語モデルを, 途中の量を通してでも使っていれば
        True
    """
    reading = checker.reading
    names = used_names(parse_formula(text, reading.models, mixed=True),
                       Shapes(reading, checker.data).book)
    used = not names.isdisjoint(reading.texts) or any(
        name in names and is_language(reading, name)
        for name in reading.models
    )

    return used


def text_message(checker: Checker, name: str, text: str) -> str:
    """
    文か言語モデルを使う値を, 使う値の欄には書けないことを伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    name: str
        使う値の名前
    text: str
        文か学習済みの言語モデルを使う式

    Returns
    ----------
    message: str
        モデルが書く文なら, 書かなくても受け取れること. 答えの文の点数のように, モ
        デルの出す値から計算する式なら, 学習の中で測る書き方
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    tree = parse_formula(text, reading.models, mixed=True)
    node = opened_row(shapes, tree)
    if is_call(node, "argmax") or is_call(node, "pick"):
        # 一番高い語を選ぶ式は, 続きを書くのと同じ
        node = opened_row(shapes, node.args[0])
    written = isinstance(node, ast.Name) or isinstance(node, ast.Call) and (
        node.func.id in reading.models
    )
    if written:
        message = (
            "調整した言語モデルが書く文は、この欄に書かなくても、推論の段階で受"
            "け取れます。学習が終わると推論パッケージができ、新しい文を渡すと続"
            "きを書きます。この行を消してください。"
        ) if writing_names(reading) else (
            "学習済みのモデルが書く文は、この欄に書きません。学習に使っていない件に"
            "実際に書かせた答えが、書かなくても表になります。この行を消してくだ"
            "さい。"
        )
    else:
        # logp は 1 件ごとの点数なので, 平均すると 1 つの数になる
        rows = [tree, *(shapes.book.rows[item] for item
                        in used_names(tree, shapes.book)
                        if item in shapes.book.rows)]
        measure = text if shapes.tree(tree) == [] else f"mean({text})" if any(
            "logp" in called_names(row) for row in rows
        ) else ""
        message = (
            f"「{text}」のように、言語モデルの出す値から計算する値は、新しい文を"
            "渡す推論の段階では計算できません。学習に使っていない件で測るなら、こ"
            "の行を消し、「結果の確認に使う値」に" + (
                f"「{name}: {measure}」と書いてください。" if measure else
                "、平均のように 1 つの数になる式を書いてください。"
            )
        )

    return message


def gathered_message(checker: Checker, text: str, kind: str) -> str:
    """
    全ての件か点か乱数をまとめた値になっていることを伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        式
    kind: str
        値が何から決まるか (DATA, PLACES, DRAWN のどれか)

    Returns
    ----------
    message: str
        直す所の文 (件ごとに並ぶか, 大きさが分からなければ空). 作る数を式に決め
        た乱数の値は, 先頭の軸を件とみなすので, 1 つの数になるときだけ
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    tree = parse_formula(text, reading.models, mixed=True)
    sizes = shapes.tree(tree)
    if sizes is None or None in sizes or any(map(is_rows, sizes)):
        return ""
    unit = "件" if kind == DATA else "点"
    whole = f" {size_text(sizes)} の値 1 つ" if sizes else " 1 つの数"
    if kind == DRAWN:
        if sizes and COUNT not in used_names(tree, shapes.book):
            return ""
        message = (
            f"乱数で作る 1 件ごとの値にならず、全体で{whole}になっています。作る"
            " 1 件ごとに値が決まる式にしてください。まとめた値を見たいときは、「"
            "結果の確認に使う値」に書いてください。"
        )
        return message
    if kind == DATA and reading.graph:
        message = (
            f"頂点や辺ごとの値にならず、全てのグラフで{whole}になっています。"
            "頂点、辺、グラフのどれかの 1 つごとに値が決まる式にしてください。"
            f"{graph_total(shapes, tree)}全てをまとめた値を見たいときは、「結果"
            "の確認に使う値」に書いてください。"
        )
        return message
    message = (
        f"{unit}ごとの値にならず、全ての{unit}で{whole}になっています。1 {unit}"
        "ごとに値が決まる式にしてください。まとめた値を見たいときは、「結果の確"
        "認に使う値」に書いてください。"
    )

    return message


def graph_total(shapes: Shapes, tree: ast.AST) -> str:
    """
    全てのグラフの平均か合計を取る式から, グラフごとの合計の書き方を作る関数

    Parameters
    ----------
    shapes: Shapes
        名前ごとの大きさ
    tree: ast.AST
        使う値の構文木

    Returns
    ----------
    advice: str
        書き方を伝える文 (頂点ごとか辺ごとの値の, 平均か合計でなければ空)
    """
    inside = tree.args[0] if isinstance(tree, ast.Call) and tree.args and (
        tree.func.id in ("mean", "sum")
    ) else None
    side = None if inside is None else first_side(shapes.tree(inside))
    if side not in ("node", "edge"):
        return ""
    text = carried(shapes.reading.graph, inside, (side, "graph"), {})
    advice = f"グラフごとの合計なら、「{text}」と書きます。"

    return advice


def unpaired_message(checker: Checker, text: str, other: str) -> str:
    """
    使う値と横に並べる値が, 頂点ごとと辺ごとのように, 違うものごとの値なことを
    伝える文を返す関数

    Parameters
    ----------
    checker: Checker
        名前の表を持つもの
    text: str
        使う値の式
    other: str
        並べる値の式

    Returns
    ----------
    message: str
        直す所の文 (同じものごとの値か, グラフのデータでなければ空)
    """
    reading = checker.reading
    shapes = Shapes(reading, checker.data, OUTSIDE)
    main, beside = (parse_formula(item, reading.models, mixed=True)
                    for item in (text, other))
    sizes = [shapes.tree(tree) or [] for tree in (main, beside)]
    mains, others = ({*map(side_of, size)} - {None} for size in sizes)
    if not mains or not others or mains & others:
        return ""
    goal = next(side for side in map(side_of, sizes[0]) if side)
    start = next(side for side in map(side_of, sizes[1]) if side)
    message = (
        f"使う値は{PER_NAMES[goal]}ごとの値、並べる値「{other}」は"
        f"{PER_NAMES[start]}ごとの値なので、横に並べられません。別の行に分けて"
        "書いてください。"
    )

    # 繰り返しの全ての回の値は, 先頭の軸に回が並ぶので, 例には使わない
    if first_side(sizes[1]) is not None:
        likes = {first_side(sizes[0]): main}
        fixed = carried(reading.graph, beside, (start, goal), likes)
        message += (
            f"「{fixed}」のように{PER_NAMES[goal]}ごとの値にすると、並べられま"
            "す。"
        )

    return message


def use_samples(
    reading: Reading, data: Optional[Mapping[str, Optional[list]]] = None,
    traits: Optional[Mapping[str, Mapping]] = None
) -> list[dict]:
    """
    書いた式で使っているモデルと求める値から, 使う値の書き方の候補を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Optional[Mapping[str, Optional[list]]] = None
        データの名前から, 1 件の形 (決まっていなければ None). 1 件ごとに求める値
        から作った値の横に並べるデータを探すときに使う
    traits: Optional[Mapping[str, Mapping]] = None
        データの名前から, データを入れたときの形の記録. 写真か音のファイルで渡せる
        値を探すときに使う

    Returns
    ----------
    samples: list[dict]
        候補ごとの write (そのまま写せる行) と means (画面の文). 学習するモデル
        も, 立体か輪郭になる求める値も, 形から探す式も無い課題と, 文を書く学習済みの
        モデルでは空
    """
    if reading.law is not None:
        return law_samples(reading)
    calls = [call for name, network in reading.networks.items()
             if "inputs" in network
             for call in [model_use(reading, name)] if call is not None]
    solids = [*array_samples(reading, calls), *height_samples(reading)]

    # ほかのモデルに渡す途中の値より, 最後に出る値を先に並べる. 雑音から作る課
    # 題では, 作った値を見分けるモデルより, 作るモデルを先に並べる
    # (同じ式かは文字で比べる. 組み立てた構文木は, Python のバージョンで ast.dump
    # の中身が変わる)
    inner = {ast.unparse(node) for call in calls for item in call.args
             for node in ast.walk(item) if isinstance(node, ast.Call)}
    calls.sort(key=lambda call: (ast.unparse(call) in inner) != any(
        isinstance(node, ast.Name) and node.id == COUNT
        for node in ast.walk(call)
    ))
    data, traits = data or {}, traits or {}

    # 式で作った値から元の量を当てるモデルと, 崩したデータを受け取るモデルには, 手
    # 元の値を渡す
    given = {call.func.id: taken for call in calls
             if (taken := handed_for(
                 reading, data, written_call(reading, call.func.id)
             )) is not None}
    calls = [written_call(reading, call.func.id)
             if call.func.id in given else call for call in calls]
    samples = aimed_samples(reading, data, traits, calls)
    for call in calls:
        name, beside = call.func.id, beside_names(reading, data, call)
        samples += [{
            "write": line,
            "means": f"学習したモデル {name} の計算です。"
                     f"{SEEN if uses_each(reading, call) else seen}名前は、中身の"
                     "分かるものに替えられます。"
        } for line, seen in handed_lines(
            reading, data, traits, f"{name} の値", ast.unparse(call),
            given.get(name), beside
        )]
    samples = [*samples[:MOST_SAMPLES], *solids[:MOST_SAMPLES]]

    return samples


def handed_text(names: list[str]) -> str:
    """
    測った値を渡して計算できることを伝える文を返す関数

    Parameters
    ----------
    names: list[str]
        渡す名前

    Returns
    ----------
    text: str
        画面の文 (渡す名前が無ければ空)
    """
    text = (
        f"学習の後に、本当に測った {'、'.join(names)} を渡して計算できます。"
    ) if names else ""

    return text


def handed_lines(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], title: str, text: str,
    taken: Optional[Taken], beside: list[str]
) -> list[tuple[str, str]]:
    """
    式 1 つから, 測った値を渡す行と, 崩さないデータをそのまま使う行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    title: str
        使う値の名前
    text: str
        式
    taken: Optional[Taken]
        渡す名前 (渡す所が無ければ None)
    beside: list[str]
        並べて見せる値

    Returns
    ----------
    lines: list[tuple[str, str]]
        そのまま写せる行と, 何を渡すかの文. 崩しても答えが変わらない課題では, デ
        ータをそのまま使う行を先に並べる
    """
    names = taken.names if taken else []
    lines = [(use_line(title, text, names, beside,
                       lent=handed_file(reading, data, traits, names)),
              handed_text(names))]
    if taken and taken.plain:
        base = taken.needed[0]
        lines.append((
            use_line(f"元の {base} での {title}", taken.plain, [], beside),
            f"{base} を乱数で変えずに、そのまま渡して計算します。"
        ))
    lines = lines if taken is None or taken.restores else lines[::-1]

    return lines


def aimed_samples(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping], calls: list[ast.Call]
) -> list[dict]:
    """
    データに近づける式から, 学習の後に使う値の書き方の候補を作る関数

    モデルを繰り返しの中で使う課題 (グラフのつながりに沿って値を伝えるものなど)
    では, モデルの出す値そのものでなく, 繰り返しの最後の値が答えになる

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録
    calls: list[ast.Call]
        学習の後にモデルを使う呼び出し (同じ式は候補にしない)

    Returns
    ----------
    samples: list[dict]
        候補ごとの write (そのまま写せる行) と means (画面の文). 学習するモデル
        の値を使わない式と, 範囲から取る座標の式は除く
    """
    book = Shapes(reading, {}).book
    models = {name for name, network in reading.networks.items()
              if "inputs" in network}
    learned = models | {output for output, owner in reading.outputs.items()
                        if owner in models}
    made = {ast.unparse(call) for call in calls}
    found: dict[str, ast.expr] = {}
    for written, side, aim in nearings(reading, data, [
        item["formula"] for item in (*reading.terms.values(),
                                     *reading.measures.values())
    ]):
        used = used_names(side, book)
        if ast.unparse(side) not in made and used & learned and not (
            used & {*reading.places}
        ):
            found.setdefault(aim, written)

    # 1 件ごとに求める値のある課題では, ほかの件に対応する値が無い. 1 枚だけの
    # グラフは, 分けずに毎回全て使う. 行の組か順に頼る式のある課題では, 全ての
    # 行を学習に使う
    if is_one_network(reading.graph):
        rows = "全ての頂点と辺"
    elif each_names(reading) or joins_rows(reading, data):
        rows = "学習に使った件"
    else:
        rows = "学習に使っていないデータ"
    samples = []
    for aim, written in list(found.items())[:MOST_SAMPLES - 1]:
        title = f"{aim} の予想" if aim.isidentifier() else "データの予想"

        # 値の無い所は 0 と出るので, 値があるかの印も並べる
        known = known_mark(reading.graph, aim)
        samples += [{
            "write": line,
            "means": f"{aim} に近づけた値です。{rows}で計算し、{aim} と並べ"
                     "ます。" + (
                         f"{aim} の値の無い所は 0、{known} も 0 と出ます。"
                         if known else ""
                     ) + f"{seen}名前は、中身の分かるものに替えられます。"
        } for line, seen in handed_lines(
            reading, data, traits, title, ast.unparse(written),
            handed_for(reading, data, written),
            [aim, known] if known else [aim]
        )]

    return samples


def written_call(reading: Reading, name: str) -> Optional[ast.Call]:
    """
    書いた式から, 繰り返しの外でモデルを使う呼び出しを探す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    call: Optional[ast.Call]
        書いたとおりの呼び出し (繰り返しの中だけで使うモデルなら None)
    """
    inside = {STEP, *reading.states}
    for trees in zip(*passed_trees(reading, name)):
        used = {node.id for tree in trees for node in ast.walk(tree)
                if isinstance(node, ast.Name)}
        if not used & inside:
            return ast.Call(func=ast.Name(id=name), args=[*trees],
                            keywords=[])

    return None


def model_use(reading: Reading, name: str) -> Optional[ast.Call]:
    """
    書いた式から, 学習の後にモデルを使うときの呼び出しを作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        モデルの名前

    Returns
    ----------
    call: Optional[ast.Call]
        呼び出し. 雑音を渡すモデルでは, 作る数を件数に替えたもの (繰り返しの中
        だけで使うモデルなら None)
    """
    call = written_call(reading, name)
    if call is None:
        return None
    args = [Counted(reading).visit(copy.deepcopy(tree)) for tree in call.args]
    turned = ast.Call(func=call.func, args=args, keywords=[])

    return turned


class Counted(ast.NodeTransformer):
    # 決まった数の雑音を, 件数の数だけの雑音に替える部分. 例: z = normal(256, 4)
    # の z を normal(件数, 4) にする
    def __init__(self, reading: Reading):
        # 読んだ行を保存
        self.reading = reading

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """
        途中の量の名前が決まった数の雑音なら, 式に替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        turned: ast.AST
            替えた式 (雑音でなければ受け取ったもの)
        """
        text = self.reading.values.get(node.id)
        drawn = None if text is None else (
            parse_formula(text, self.reading.models, True)
        )
        turned = self.visit_Call(drawn) if isinstance(drawn, ast.Call) and (
            drawn.func.id in PLACED
        ) else node

        return turned

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        雑音を引く数を替える関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        turned: ast.AST
            替えた呼び出し
        """
        args = [self.visit(item) for item in node.args]
        place = PLACED.get(node.func.id)
        if place is not None and isinstance(args[place], ast.Constant):
            args[place] = ast.Name(id=COUNT)
        turned = ast.Call(func=node.func, args=args, keywords=node.keywords)

        return turned


def beside_names(
    reading: Reading, data: Mapping[str, Optional[list]], call: ast.Call
) -> list[str]:
    """
    モデルの計算と並べて見せると分かりやすい, データの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    call: ast.Call
        モデルの呼び出し

    Returns
    ----------
    names: list[str]
        渡したデータと, 近づける相手のデータと, その値があるかの印 (近づける相
        手が無ければ空. ML-Found が, 渡したデータだけを並べる). 件の数を数で書
        いた求める値だけを渡す呼び出しは, データと並べられないので空
    """
    made = {*reading.defined, *reading.broken}
    if is_settled(reading, call):
        return []
    aims = [aim for _, side, aim
            in nearings(reading, data, formula_texts(reading))
            if ast.unparse(side) == ast.unparse(call)]
    given = [item.id for item in call.args
             if isinstance(item, ast.Name) and item.id not in made]
    known = [mark for aim in aims
             if (mark := known_mark(reading.graph, aim)) is not None]
    names = list(dict.fromkeys([*given, *aims, *known])) if aims else []

    return names


def nearings(
    reading: Reading, data: Mapping[str, Optional[list]],
    texts: Iterable[str]
) -> list[tuple[ast.expr, ast.expr, str]]:
    """
    データに近づける値と, 近づける相手の組を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    texts: Iterable[str]
        調べる式

    Returns
    ----------
    found: list[tuple[ast.expr, ast.expr, str]]
        書いたとおりの式, 途中の量の名前なら中身に替えた式, 相手のデータの名前.
        値のあるなしなどの印を掛けた差では, 引き算で近づけた相手も含む. 1 件ご
        とに求める値から作った値では, 引き算で近づけた相手と, データから計算し
        た相手の式も含む
    """
    made = {*reading.defined, *reading.broken}
    found = []
    for text in texts:
        tree = parse_formula(text, reading.models, True)
        marked = marked_gaps(reading, tree)
        for node in ast.walk(tree):
            called = isinstance(node, ast.Call) and node.func.id in NEARED
            if called:
                first, second = node.args[:2]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                first, second = node.left, node.right
            else:
                continue
            for written, other in ((first, second), (second, first)):
                side = written
                if isinstance(side, ast.Name) and side.id in reading.values:
                    side = parse_formula(reading.values[side.id],
                                         reading.models, True)
                named = isinstance(other, ast.Name) and other.id not in made
                near = called or node in marked
                if near and named or uses_each(reading, side) and (
                    is_given(reading, data, other)
                ):
                    aim = ast.unparse(other).replace("**", "^")
                    found.append((written, side, aim))

    return found


def marked_gaps(reading: Reading, tree: ast.expr) -> list[ast.BinOp]:
    """
    グラフの値のあるなしか, 学習用などの印を掛けた引き算を集める関数

    答えが一部の頂点にだけあるグラフでは, sum(印 * (予測 - 答え)^2) / sum(印) の
    ように, mse を使わずに答えに近づける

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木

    Returns
    ----------
    gaps: list[ast.BinOp]
        印を掛けた式の中の引き算
    """
    marks = {name for name, trait in reading.graph.items()
             if "part" in trait or "known_of" in trait}
    gaps = [
        item for node in ast.walk(tree)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
        for mark, rest in ((node.left, node.right), (node.right, node.left))
        if isinstance(mark, ast.Name) and mark.id in marks
        for item in ast.walk(rest)
        if isinstance(item, ast.BinOp) and isinstance(item.op, ast.Sub)
    ]

    return gaps


def uses_each(reading: Reading, tree: ast.expr) -> bool:
    """
    式が, 学習するモデルと一緒に 1 件ごとに求める値を使うかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木

    Returns
    ----------
    used: bool
        途中の量を通してでも使っていれば True
    """
    each = each_names(reading)
    used = bool(each and used_names(tree, Shapes(reading, {}).book) & each)

    return used


def is_settled(reading: Reading, tree: ast.expr) -> bool:
    """
    式が, 件の数を数で書いた求める値だけから決まるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.expr
        式の構文木

    Returns
    ----------
    settled: bool
        求める値を使い, 1 件ごとに求める値も, データも, 座標も, 乱数も使わなけれ
        ば True
    """
    used = used_names(tree, Shapes(reading, {}).book)
    fixed = {*reading.defined, *FUNCTIONS} - {*reading.places, *DRAWS}
    settled = not used.isdisjoint(reading.unknowns) and used <= fixed and (
        not uses_each(reading, tree)
    )

    return settled


def is_given(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> bool:
    """
    式が, データだけから決まる件ごとの値かを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    tree: ast.expr
        式の構文木

    Returns
    ----------
    given: bool
        データを使い, 求める値もモデルも座標も使わず, 先頭の軸に件が並べば True
        (大きさが分からない式は, 並ぶとみなす)
    """
    shapes = Shapes(reading, data, OUTSIDE)
    used = used_names(tree, shapes.book)
    learned = {*reading.unknowns, *reading.models, *reading.networks,
               *reading.outputs, *reading.places, *reading.states}
    if used & learned or not used & {*data}:
        return False
    sizes = shapes.tree(tree)
    given = sizes is None or bool(sizes) and (
        sizes[0] is None or is_rows(sizes[0])
    )

    return given
