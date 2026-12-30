# 役割「式で組み立てる」の課題で, 学習するモデルが細かい格子の配列 (立体や平面の場) を
# 丸ごと計算するときに, データの分析の手順の下書きで格子を粗くする部分. 粗くすると値の
# 意味が変わる課題では手順を入れず, 理由と直し方を伝える
import ast
import math
from typing import NamedTuple, Optional, Union

from ml_quest.compose_draws import Draws
from ml_quest.compose_length import learning_length
from ml_quest.compose_lines import Reading
from ml_quest.compose_making import makes_new
from ml_quest.compose_names import CONTENT_NAMES
from ml_quest.compose_photos import (
    AMOUNTS, KEPT_ITEMS, QUICK, STEADY, has_sides, is_tied, learned_ports,
    model_amounts, resized_problem, shrunk_problem, sizing_data
)
from ml_quest.compose_role import (
    data_traits, is_target_array, paired_names, read_composed, read_shapes,
    takes_all_rows, used_data, written_split
)
from ml_quest.compose_rows import source_names
from ml_quest.compose_shapes import Shapes
from ml_quest.formula_syntax import constant_number, parse_formula
from ml_quest.item_fit import fitted_items
from ml_quest.mixed_pairs import fitted_partners
from ml_quest.problem import content_kind_of, get_value

# 1 件の中身が数値の配列の種類
ARRAY = "array"

# 粗くする手順の名前 (ML-EDA の COARSE_STEP と同じ)
COARSE_STEP = "coarsen_array"

# 粗くした後の軸に残す点の数の下限. 奥行きの短い立体などで, 短い軸まで同じ割合で粗く
# すると, その向きの変化が消える
LEAST_POINTS = 16

# 粗くした格子でも同じ意味になる関数. 番号の列の log 確率は, 位置の数だけ足すので外す
STEADY_HERE = STEADY - {"logp"}

# 位置の軸をまとめると値が点の数に比例する関数と, 点の数の何乗に比例するか. 点の間隔を
# 掛けて積分にした式は, 粗くすると値が変わる
SUMMED = {"sum": 1, "count": 1, "norm": 0.5}

# 渡した値を何倍かにすると, 返す値も同じだけ何倍か (sqrt ではその平方根) になる関数
PROPORTIONAL = (
    *SUMMED, "mean", "max", "min", "std", "abs", "real", "imag", "conj",
    "stop", "sqrt"
)

# 0 で割らないように足す数の上限
TINY = 1e-3

# 手順を下書きに入れたときの, データの分析と書き出しの手順の文
COARSE_NOTE = (
    "格子が {before} と細かいので、書き出しの手順の下書きに、「格子を粗くする」で "
    "{after} にする手順を入れてあります。{cells}を 1 点にまとめるので、隣の点との間"
    "隔は{rates}になります。式に点の間隔や数を書いているか、間隔の列を使っているなら"
    "、それに合わせて直してください。{results}メモリに余裕のある PC や GPU で学習する"
    "ときと、細かい変化を見分ける課題では、1 件ごとの前処理の「1 つにまとめる点の数」"
    "を小さくするか、手順を外してください。格子の大きさを変えると、1 回に渡す件数も、"
    "学習の始めに自動で変わります。"
)
# 粗くせずに学べるが, 粗くするより時間とメモリを使う立体の文
SLOW_NOTE = (
    "格子が {before} と細かいままでも学習できますが、時間とメモリを多く使います。"
)
TIME_NOTE = (
    "この課題の更新は約 {updates} 回なので、8 GB の Mac では学習に {time}ほどかかりま"
    "す。"
)
# 件数が分からないときの文と, その中で時間を伝える件数
TIMES_NOTE = (
    "更新の回数はデータの件数で変わります。8 GB の Mac では学習に、{times}ほどかかりま"
    "す。"
)
TIMES_ROWS = (200, 1000, 5000)
# 学習の前の確認から, 推論パッケージの書き出しまでで一番多い量
MEMORY_NOTE = "メモリは 64 x 64 x 64 の立体で約 3.6 GB 使います。"
# 乱数から立体を作る課題では, 学習の後に作る計算をして書き出すときに一番多い
MAKING_NOTE = (
    "メモリは 64 x 64 x 64 の立体で、学習の後に推論パッケージを書き出すときに 4 GB を"
    "超えます。"
)

# 一辺が 64 の立体を 2 件渡したときの, 更新 1 回あたりの秒. 8 GB の Mac で, 立体から同
# じ大きさの立体を求める初めの形のモデルを学習し, エポックごとの検証も入れて測った.
# ほかの大きさでは, 点の数と件数に比例させる
SECONDS = 0.87

QUICK_NOTE = (
    "ほかのアプリも開いていてメモリが足りないときと、学習を短くしたいときは、1 件ごと"
    "の前処理に「格子を粗くする」の手順を足して、「1 つにまとめる点の数」に {written} "
    "と書いてください。格子は {after} になり、隣の点との間隔は{rates}になります。式に"
    "点の間隔や数を書いているか、間隔の列を使っているなら、それに合わせて直してくださ"
    "い。{results}"
)
QUICKER_NOTE = (
    "ほかのアプリも開いていてメモリが足りないときと、学習を短くしたいときは、「1 つに"
    "まとめる点の数」に {written} と書くと、{after} まで粗くなります。"
)

COARSE_TARGET = "正解も同じ割合で粗くします。"
COARSE_ANSWER = "学習した後の答えも、この粗い格子で出ます。"

# 手順を下書きに入れないときの文. 後ろに, 入れない理由と直し方を続ける
FINE_NOTE = (
    "格子が {before} と細かく、モデルが丸ごと計算するので、このままでは学習のメモリが"
    "足りないことがあります。"
)
TIED_NOTE = (
    "「格子を粗くする」の手順で {after} にできますが、粗くすると{rows}の値の意味が変"
    "わるので、下書きには入れていません。隣の点との差、点の値の合計、点の番号、格子の"
    "大きさの数は、格子の細かさで変わります。使うときは、先に式を直してください。隣の"
    "点との間隔は{rates}になるので、式に書いた間隔も同じだけ大きくします (間隔がデー"
    "タの列なら、式の中でその列に掛けます)。点の番号と数は、粗くした後の格子に合わせ"
    "ます。次に手順を足して、「1 つにまとめる点の数」に {written} と書いてください。"
)
PAIRED_NOTE = (
    "「格子を粗くする」の手順は、組にした配列 ({names}) にはかからないので、下書きに"
    "入れていません。{aim}には、元のファイルの格子を粗くして、入れ直してください。組"
    "にした配列が 2 つ以上あるなら、同じ割合で粗くします。"
)
DIFFERENT_NOTE = (
    "入力と正解の格子が違うので、「格子を粗くする」の手順は、下書きに入れていません。"
    "使うときは手順を足して、「1 つにまとめる点の数」と「正解で 1 つにまとめる点の数」"
    "の両方を書いてください。隣の点との間隔も変わるので、式に点の間隔や番号、数を書い"
    "ているなら、粗くした後の格子に合わせて直してください。"
)
JOINED_NOTE = (
    "端がつながる格子は、軸の点の数を割り切れる数でしか粗くできません。合う数が無いの"
    "で、「格子を粗くする」の手順は、下書きに入れていません。{aim}には、計算の結果を"
    "保存するときに格子を粗くして、入れ直してください。"
)

# 粗くする理由
FIT_AIM, QUICK_AIM = "学習できるようにする", "時間とメモリを減らす"


class Coarse(NamedTuple):
    # 一番細かい格子の軸ごとの点の数, 1 つにまとめる軸ごとの点の数 (合う数が無ければ
    # 空), 手順がかかるデータの名前, 手順を下書きに入れない理由と直し方の文 (入れるなら
    # 空)
    sides: list[int]
    cells: list[int]
    names: list[str]
    reason: str


def coarse_plan(problem: dict, quick: bool = False) -> Optional[Coarse]:
    """
    細かい格子を粗くする割合と, 手順を下書きに入れられるかを決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    quick: bool = False
        メモリに収まる大きさでなく, 学習が長くならない大きさまで粗くするか

    Returns
    ----------
    plan: Optional[Coarse]
        決めたこと (KEPT_ITEMS 件を 1 回に渡せる格子の課題と, 数値の配列を使わない課
        題では None)
    """
    reading, whole = read_composed(problem), content_kind_of(problem) == ARRAY
    used = source_names(reading.rows, used_data(problem, reading))
    traits = data_traits(problem)
    paired = [name for name in paired_names(problem, used)
              if "kind" not in traits[name]]
    if not whole and not paired:
        return None

    # データを粗くしても大きさの変わらない値は見ない. 写真や音声の課題で見るのは, 組
    # にした立体だけ (平面の配列は, 写真と同じ大きさにそろえて使う)
    shapes = Shapes(reading, read_shapes(problem, reading))
    ports = learned_ports(reading, shapes)
    amounts, large = model_amounts(
        ports, {**AMOUNTS, **QUICK} if quick else AMOUNTS
    ), []
    for port, origins in zip(ports, sizing_data(problem, reading, ports)):
        sides = list(port.shape or [])[1:]
        room = amounts[port.model].get(len(sides), 0) // KEPT_ITEMS
        if (origins and len(sides) > 1 if whole else (
            len(sides) == 3 and {*origins} & {*paired}
        )) and room and math.prod(sides) > room:
            large.append((sides, room))
    if not large:
        return None
    sides = max((sides for sides, _ in large), key=math.prod)
    cells = coarse_cells(
        sides, min(room for _, room in large),
        any(network.get("periodic") for network in reading.networks.values())
    )

    # 件の側の手順がかかるのは, 件の配列と正解の配列だけ (位置の軸の無い正解は, その
    # まま使う)
    grids = {name: list(shapes.data.get(name) or [])[1:] for name in used}
    names = [name for name in used if grids[name] and (
        name == CONTENT_NAMES[ARRAY] or is_target_array(problem, name)
    )]
    fine = [name for name in paired if grids[name] == sides]
    aim = QUICK_AIM if quick else FIT_AIM
    if fine:
        reason = PAIRED_NOTE.format(names="、".join(fine), aim=aim)
    elif any(grids[name] != sides for name in names):
        reason = DIFFERENT_NOTE
    elif not cells:
        reason = JOINED_NOTE.format(aim=aim)
    else:
        rows = tied_rows(problem, reading, shapes, names, sides, cells)
        reason = "" if rows is None else TIED_NOTE.format(
            after=grid_text(coarse_sides(sides, cells)),
            rows="、".join(f"「{row}」" for row in rows) + "の行" if rows
            else "式かモデルの行", rates=each_text(cells, "倍"),
            written=written_cells(cells)
        )
    plan = Coarse(sides, cells, names, reason)

    return plan


def coarse_cells(sides: list[int], room: int, whole: bool) -> list[int]:
    """
    格子が決めた大きさに収まる, 一番小さい割合を返す関数

    点の間隔の比が変わらないように, どの軸も同じ割合にする. 点の少ない軸だけは,
    LEAST_POINTS より少なくならない割合にする

    Parameters
    ----------
    sides: list[int]
        軸ごとの点の数
    room: int
        粗くした後の点の数の上限
    whole: bool
        軸の点の数を割り切れる割合だけを使うか (端がつながる格子で, 端の点を使わない
        と, つなぎ目の間隔だけが変わる)

    Returns
    ----------
    cells: list[int]
        1 つにまとめる, 軸ごとの点の数 (合う割合が無ければ空)
    """
    for rate in range(2, max(sides) // LEAST_POINTS + 1):
        cells = [max(min(rate, side // LEAST_POINTS), 1) for side in sides]
        if math.prod(coarse_sides(sides, cells)) <= room and not (
            whole and any(side % cell for side, cell in zip(sides, cells))
        ):
            return cells

    return []


def written_cells(cells: list[int]) -> Union[int, list[int]]:
    """
    1 つにまとめる点の数を, 手順に書く形にする関数

    Parameters
    ----------
    cells: list[int]
        軸ごとの点の数

    Returns
    ----------
    written: Union[int, list[int]]
        どの軸も同じなら 1 つの数, 違うなら軸ごとの並び
    """
    written = cells[0] if len({*cells}) == 1 else cells

    return written


def coarse_sides(sides: list[int], cells: list[int]) -> list[int]:
    """
    粗くした後の, 軸ごとの点の数を返す関数

    Parameters
    ----------
    sides: list[int]
        軸ごとの点の数
    cells: list[int]
        1 つにまとめる, 軸ごとの点の数

    Returns
    ----------
    after: list[int]
        軸ごとの点の数 (割り切れずに余る終わりの点は使わない)
    """
    after = [side // cell for side, cell in zip(sides, cells)]

    return after


def tied_rows(
    problem: dict, reading: Reading, shapes: Shapes, names: list[str],
    sides: list[int], cells: list[int]
) -> Optional[list[str]]:
    """
    格子を粗くすると別の計算になるか, 大きさが合わなくなる行の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所の無いもの)
    shapes: Shapes
        名前ごとの大きさ
    names: list[str]
        手順がかかるデータの名前
    sides: list[int]
        軸ごとの点の数
    cells: list[int]
        1 つにまとめる, 軸ごとの点の数

    Returns
    ----------
    rows: Optional[list[str]]
        行の名前 (どの行も同じ意味のままなら None. 合わないことだけが分かり, 行が分
        からなければ空)
    """
    formulas = {name: [text] for name, text in reading.values.items()
                if name not in reading.spread}
    formulas |= {name: [*item.values()]
                 for name, item in reading.states.items()}
    for group in (reading.terms, reading.measures, reading.uses):
        formulas |= {name: [item["formula"], *item.get("beside", [])]
                     for name, item in group.items()}
    for name, use in reading.spread.items():
        formulas[use].append(reading.values[name])
    rows = [name for name, texts in formulas.items()
            if any(is_tied(text, shapes, [sides], STEADY_HERE)
                   or is_summed(text, shapes, sides) for text in texts)]

    # 決まった点の数の先までを見るモデルと, 粗くした後も元の大きさのままのモデルと求め
    # る値
    after = resized_problem(problem, names, coarse_sides(sides, cells))
    fresh = read_composed(after)
    rows += [name for name, network in reading.networks.items()
             if "near" in network]
    rows += [port.model for port in learned_ports(
        fresh, Shapes(fresh, read_shapes(after, fresh))
    ) if has_sides(port.shape, [sides])]
    rows += [name for name, item in reading.unknowns.items()
             if has_sides(item.get("shape"), [sides])]
    fits = not (fresh.faults or fresh.unfit)

    return None if fits and not rows else [*dict.fromkeys(rows)]


def is_summed(text: str, shapes: Shapes, sides: list[int]) -> bool:
    """
    格子の点の数に比例する値が, 式に残るかを返す関数

    Parameters
    ----------
    text: str
        式
    shapes: Shapes
        名前ごとの大きさ
    sides: list[int]
        軸ごとの点の数

    Returns
    ----------
    summed: bool
        残るなら True (格子の合計どうしの割合のように, 打ち消し合うなら False. 打ち消
        し合うかが分からなければ True)
    """
    tree = parse_formula(text, shapes.reading.models, mixed=True)
    powers = grid_powers(tree, shapes, sides)

    return powers is None or any(powers)


def grid_powers(
    tree: ast.AST, shapes: Shapes, sides: list[int]
) -> Optional[list[float]]:
    """
    式の値が, 格子の軸ごとの点の数の何乗に比例するかを返す関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木
    shapes: Shapes
        名前ごとの大きさ
    sides: list[int]
        軸ごとの点の数

    Returns
    ----------
    powers: Optional[list[float]]
        軸ごとに何乗か. 点の数で変わらないなら 0 の列 (決まらなければ None)
    """
    sign = getattr(tree, "op", None)
    scaled = isinstance(sign, (ast.Mult, ast.Div, ast.Pow))
    name = tree.func.id if isinstance(tree, ast.Call) else ""
    linear = name in PROPORTIONAL or isinstance(
        sign, (ast.Add, ast.Sub, ast.UAdd, ast.USub)
    )
    parts = tree.args if name in PROPORTIONAL else [
        *ast.iter_child_nodes(tree)
    ]
    found = [grid_powers(part, shapes, sides) for part in parts
             if isinstance(part, (ast.expr, ast.keyword))
             and (scaled or not is_tiny(part))]
    flat = [0.0] * len(sides)
    if None in found:
        return None

    # 比例の仕方が違う値を足した式と, 比例する値を曲げる関数は, 決まらない
    powers = next(iter(found), flat)
    if isinstance(sign, (ast.Mult, ast.Div)):
        turn = 1 if isinstance(sign, ast.Mult) else -1
        powers = [left + turn * right for left, right in zip(*found)]
    elif isinstance(sign, ast.Pow) and not any(found[1]):
        times = constant_number(tree.right)
        powers = powers if not any(powers) else (
            None if times is None else [times * power for power in powers]
        )
    elif any(part != powers for part in found) or (
        any(powers) and not linear
    ):
        powers = None
    elif name == "sqrt":
        powers = [power / 2 for power in powers]
    elif name in SUMMED:
        added = summed_powers(tree, shapes, sides)
        powers = None if added is None else [
            power + SUMMED[name] * more for power, more in zip(powers, added)
        ]

    return powers


def is_tiny(tree: ast.AST) -> bool:
    """
    0 で割らないように足す, 小さい数かを返す関数

    Parameters
    ----------
    tree: ast.AST
        式の構文木

    Returns
    ----------
    tiny: bool
        大きさが TINY までの数なら True
    """
    number = constant_number(tree)

    return number is not None and abs(number) <= TINY


def summed_powers(
    call: ast.Call, shapes: Shapes, sides: list[int]
) -> Optional[list[float]]:
    """
    合計する呼び出しが, 格子のどの軸をまとめるかを返す関数

    Parameters
    ----------
    call: ast.Call
        SUMMED の関数の呼び出し
    shapes: Shapes
        名前ごとの大きさ
    sides: list[int]
        軸ごとの点の数

    Returns
    ----------
    powers: Optional[list[float]]
        まとめる軸を 1, ほかの軸を 0 とした列 (決まらなければ None)
    """
    sizes = shapes.tree(call.args[0])
    dim = next((item.value for item in call.keywords if item.arg == "dim"),
               None)
    axis = None if dim is None else shapes.count(dim, signed=True)
    grids = {name for name, shape in shapes.data.items()
             if has_sides(shape, [sides])}
    powers: Optional[list[float]] = [0.0] * len(sides)
    if sizes is None and grids & Draws(shapes.reading, {}).used(call.args[0]):
        # 大きさが分からない値は, 格子から計算したかで見分ける
        powers = [1.0] * len(sides) if dim is None else None
    elif has_sides(sizes, [sides]) and dim is None:
        powers = [1.0] * len(sides)
    elif has_sides(sizes, [sides]):
        places = range(len(sizes) - len(sides), len(sizes))
        powers = None if axis is None else [
            float(place == axis % len(sizes)) for place in places
        ]
    elif any(side in (sizes or [])[2:] for side in sides):
        # 格子の軸の一部だけが残っている値
        powers = None

    return powers


def coarse_step(problem: dict) -> Optional[dict]:
    """
    格子を粗くする, データの分析の手順を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    step: Optional[dict]
        「格子を粗くする」の手順 (下書きに入れない課題では None)
    """
    plan, step = coarse_plan(problem), None
    if plan is not None and not plan.reason:
        step = {"op": COARSE_STEP, "cells": written_cells(plan.cells)}

    return step


def fitted_problem(problem: dict) -> dict:
    """
    下書きで, 写真を縮めるか, 件か相手の形をそろえるか, 格子を粗くする課題なら, その後
    の大きさにした問題の設定を返す関数

    学習のコードと config は, 下書きの手順をかけた後の大きさに合わせて書き出す

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    fitted: dict
        問題の設定 (どれもしなければ, 渡したもの)
    """
    fitted, plan = shrunk_problem(fitted_items(problem)), coarse_plan(problem)
    if plan is not None and not plan.reason:
        fitted = resized_problem(
            problem, plan.names, coarse_sides(plan.sides, plan.cells)
        )
    fitted = fitted_partners(fitted)

    return fitted


def grids_text(problem: dict) -> str:
    """
    細かい格子のそろえ方か, 下書きに手順を入れない理由と直し方を伝える文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)

    Returns
    ----------
    text: str
        画面の文 (細かい格子をモデルが丸ごと計算する課題でなければ空)
    """
    plan, quick = coarse_plan(problem), coarse_plan(problem, True)
    if plan is None and quick is None:
        return ""
    before = grid_text((plan or quick).sides)
    if plan is not None and plan.reason:
        return FINE_NOTE.format(before=before) + plan.reason
    slow = SLOW_NOTE.format(before=before) + time_text(
        problem, quick.sides
    ) if plan is None else ""
    if plan is None and quick.reason:
        return slow + quick.reason

    # 粗くした後の格子と, 粗くすると変わるもの
    reading = read_composed(problem)
    ports = learned_ports(reading, Shapes(
        reading, read_shapes(problem, reading)
    ))
    used = plan or quick
    results = [text for text, found in (
        (COARSE_TARGET, len(used.names) > 1),
        (COARSE_ANSWER, any(
            port.made and has_sides(port.shape, [used.sides])
            for port in ports
        ))
    ) if found]
    words = {
        "before": before, "cells": each_text(used.cells, "点"),
        "after": grid_text(coarse_sides(used.sides, used.cells)),
        "rates": each_text(used.cells, "倍"), "results": "".join(results),
        "written": written_cells(used.cells)
    }
    text = slow + QUICK_NOTE.format(**words) if plan is None else (
        COARSE_NOTE.format(**words)
    )
    if plan is not None and quick.cells not in ([], plan.cells):
        text += time_text(
            problem, coarse_sides(plan.sides, plan.cells)
        ) + QUICKER_NOTE.format(
            written=written_cells(quick.cells),
            after=grid_text(coarse_sides(quick.sides, quick.cells))
        )

    return text


def time_text(problem: dict, sides: list[int]) -> str:
    """
    立体を丸ごと計算する課題の, 学習にかかる時間と使うメモリを伝える文を作る関数

    更新の回数は, 学習の設定 (train.yaml) に書く数と同じ決め方で出す

    Parameters
    ----------
    problem: dict
        問題の設定 (式に直す所の無いもの)
    sides: list[int]
        学習に渡す格子の, 軸ごとの点の数

    Returns
    ----------
    text: str
        画面の文 (全ての件を 1 度に使う課題では, 件数で大きく変わるので空)
    """
    fitted = fitted_problem(problem)
    reading, rows = read_composed(fitted), get_value(problem, "data.rows")
    if takes_all_rows(problem, reading):
        return ""
    share = math.prod(sides) / AMOUNTS[len(sides), True]
    known = rows is not None or written_split(problem) is not None
    lengths = [learning_length(fitted, reading, count)
               for count in ([rows] if known else TIMES_ROWS)]
    updates = [rounded(length.updates) for length in lengths]
    times = [hours_text(count * length.batch * share * SECONDS)
             for count, length in zip(updates, lengths)]
    text = TIME_NOTE.format(
        updates=f"{updates[0]:,}", time=times[0]
    ) if known else TIMES_NOTE.format(times="、".join(
        f"{count:,} 件なら {time}" for count, time in zip(TIMES_ROWS, times)
    ))

    return text + (MAKING_NOTE if makes_new(reading) else MEMORY_NOTE)


def rounded(value: int) -> int:
    """
    大体の数を伝えるために, 上の 2 桁だけを残す関数

    Parameters
    ----------
    value: int
        0 より大きい数

    Returns
    ----------
    rough: int
        例: 3,010 なら 3,000
    """
    rough = round(value, 2 - len(str(value)))

    return rough


def hours_text(seconds: float) -> str:
    """
    かかる時間を, 画面に出す文字にする関数

    Parameters
    ----------
    seconds: float
        秒

    Returns
    ----------
    text: str
        1 時間までは 5 分, その後は 10 分の区切りで丸めたもの. 例: 45 分, 1 時間 40 分
    """
    minutes = max(round(seconds / 60 / 5) * 5, 5)
    if minutes >= 60:
        minutes = round(seconds / 60 / 10) * 10
    hours, rest = divmod(minutes, 60)
    text = " ".join(part for part, found in (
        (f"{hours:,} 時間", hours), (f"{rest} 分", rest)
    ) if found)

    return text


def each_text(cells: list[int], unit: str) -> str:
    """
    軸ごとの数を, 画面に出す文字にする関数

    Parameters
    ----------
    cells: list[int]
        軸ごとの数
    unit: str
        数の後ろに付ける言葉

    Returns
    ----------
    text: str
        例: どの軸も 2 点, 軸ごとに 1、4、4 点
    """
    text = f"どの軸も {cells[0]} {unit}" if len({*cells}) == 1 else (
        f"軸ごとに {'、'.join(map(str, cells))} {unit}"
    )

    return text


def grid_text(sides: list[int]) -> str:
    """
    格子の大きさを, 画面に出す文字にする関数

    Parameters
    ----------
    sides: list[int]
        軸ごとの点の数

    Returns
    ----------
    text: str
        例: 128 x 128 x 128
    """
    text = " x ".join(f"{side:,}" for side in sides)

    return text
