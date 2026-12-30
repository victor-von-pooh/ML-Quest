# 役割「式で組み立てる」の, 学習の後に使う値の行のうち, 立体の表面か平面の形の輪郭
# を受け取る行. 形にする式かを決め, 座標の数を確かめる. 計算はしないので PyTorch を
# 読まない
import ast
import copy
import math
import re
from typing import Mapping, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_flips import loose_models
from ml_quest.compose_lines import (
    FLAT, FLAT_WAY, FORMED, SOLID, Form, Reading, form_of
)
from ml_quest.compose_shapes import OUTSIDE, ROWS, Shapes
from ml_quest.formula_syntax import (
    constant_number, parse_formula, relation_of
)

# 整数を返す関数. 正解の番号と等しいかを 1 件ごとに見る式と, 形の式を見分ける
WHOLE_NUMBERS = {"argmax", "argmin", "round", "floor", "ceil", "sign",
                 "randint"}

# 時刻を表す座標の名前. 平面と時刻の式は, 書かれるとおりの図のままにし, 時刻を高さ
# にした立体は, 印を書いたときだけにする
TIME_NAME = re.compile(
    r"t|tau|τ|日時|[秒分日月年]|.*(?:時刻|時間|time).*", re.IGNORECASE
)

# 範囲の真ん中から端までのうち, 物があってよい所の割合. 残りは必ず物の外側にする
BOXED = 0.9


def written_form(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> Optional[Form]:
    """
    使う値の式を, 立体の表面か平面の形の輪郭として受け取るかを返す関数

    印を書かなくても, 範囲を決めた 3 つの座標を比べる式は立体にする. ただし, 平面
    の図を時刻や条件の値ごとに見る課題と見分けられるように, x, y, z という名前
    か, 1 行にまとめて書いた 3 つの座標だけにする. 2 つの座標の式では, 「<= 0.5」
    は条件を満たす所の図としても読めるので, 決まった数と等しい所だけを線にする.
    座標がデータの列の式も, 1 件ごとの判定と見分けられるように, 同じ扱いにする

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (formula, 書いてあれば surface か outline)

    Returns
    ----------
    form: Optional[Form]
        受け取る形 (図か表のままなら None)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    relation = relation_of(tree)
    if form_of(item) or relation is None or "beside" in item:
        return form_of(item)
    given = column_axes(reading, data, tree)
    sides = [given_names(reading, data, side)
             for side in (tree.left, tree.comparators[0])]
    called = {node.func.id for node in ast.walk(tree)
              if isinstance(node, ast.Call)}
    lone = relation == "==" and not all(sides) and not called & WHOLE_NUMBERS
    for form in FORMED:
        axes = given or axis_sizes(reading, data, tree, form.size)
        if any(map(TIME_NAME.fullmatch, axes)):
            continue
        if given:
            fits = lone and given_count(data, given) == form.size
        elif form is SOLID:
            rows = {reading.lines["names", name][0] for name in axes}
            fits = sum(axes.values()) == 3 and (
                len(rows) == 1 or {name.lower() for name in axes} <= {*"xyz"}
            )
        else:
            fits = relation == "==" and sum(axes.values()) == form.size
        if fits:
            return form

    return None


def form_message(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict,
    form: Form
) -> str:
    """
    立体の表面か平面の形の輪郭を受け取れない式の, 直す所の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (formula と, 書いてあれば surface, outline, cell)
    form: Form
        受け取る形

    Returns
    ----------
    message: str
        直す所の文 (無ければ空)
    """
    tree, mark = parse_formula(item["formula"], reading.models, mixed=True), (
        form.mark
    )
    if relation_of(tree) is None:
        noted = "" if form is SOLID else f" ({mark})"
        message = (
            f"{mark}にする式には、= か <= か >= が必要です。{form.edge}だけなら"
            f"「{form.edge}: {form.call} = 0」、{form.whole}なら「形{noted}: "
            f"{form.call} <= 0」のように書いてください。"
        )
        return message
    given = column_axes(reading, data, tree)
    count = given_count(data, given) if given else (
        sum(axis_sizes(reading, data, tree, form.size).values())
    )
    if "cell" in item:
        return cell_message(form)
    if count is not None and count != form.size:
        return count_message(reading, tree, form, count, bool(given))
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    held = [size for size in sizes or [] if size != ROWS]
    message = ""
    if None not in held and math.prod(held) != 1:
        message = wide_message(form, math.prod(held))

    return message


def cell_message(form: Form) -> str:
    """
    座標の式の形に, 1 マスの大きさを書いたことを伝える文を返す関数

    Parameters
    ----------
    form: Form
        受け取る形

    Returns
    ----------
    message: str
        直す所の文
    """
    message = (
        f"1 マスの大きさを書けるのは、{form.size} つの軸を持つ配列の{form.mark}で"
        f"す。この式の{form.mark}の大きさは、座標の範囲で決まるので、「1 マス …」"
        "を消してください。"
    )

    return message


def count_message(
    reading: Reading, tree: ast.Compare, form: Form, count: int,
    given: bool = False, flat_way: str = FLAT_WAY
) -> str:
    """
    座標の数が形の座標の数と違うことを伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.Compare
        形の式
    form: Form
        受け取る形
    count: int
        式の座標の数
    given: bool = False
        座標がデータの列なら True (決まった数に替える書き方を伝えない)
    flat_way: str = FLAT_WAY
        立体のつもりの式の座標が 2 つのときに伝える, 輪郭の書き方

    Returns
    ----------
    message: str
        直す所の文
    """
    mark = form.mark
    message = (
        f"{mark}にするには、座標が {form.size} つ必要です (この式の座標は {count} "
        f"つ)。「式で使うもの」に「{form.axes}: -1..1」のような行を書いて、その名前"
        "で式を書いてください。"
    )
    if not given and count > form.size:
        message = (
            f"{mark}にするには、座標が {form.size} つの式にします (この式の座標は "
            f"{count} つ)。{fixed_way(reading, tree, form.size)}"
        )
    elif form is SOLID and count == FLAT.size:
        message += flat_way

    return message


def wide_message(form: Form, width: int) -> str:
    """
    1 つの点に値がいくつもあって, 形が決まらないことを伝える文を返す関数

    Parameters
    ----------
    form: Form
        受け取る形
    width: int
        1 つの点での値の数

    Returns
    ----------
    message: str
        直す所の文
    """
    message = (
        f"1 点の値が {width} 個あるので、{form.edge}を決められません。{form.call}[:"
        ", 0] のように、1 つを選んでください。"
    )

    return message


def line_message(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> str:
    """
    立体にも輪郭にもならない座標で, 等しい所だけを受け取ろうとした式を伝える文を
    返す関数

    点ごとに等しいかを調べる図では, ほとんどの点が 0 になり, 何も見えない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (立体にも輪郭にもしないもの)

    Returns
    ----------
    message: str
        直す所の文 (範囲を決めた座標を = で比べる式でなければ空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    count = sum(axis_sizes(reading, data, tree).values())
    if relation_of(tree) != "==" or not count:
        return ""
    if count > 3:
        message = (
            f"= で表面を受け取れるのは、座標が 3 つの式です (この式の座標は {count}"
            f" つ)。{fixed_way(reading, tree)}"
        )
        return message
    left, right = ast.unparse(tree.left), ast.unparse(tree.comparators[0])
    message = (
        "= で等しい所を受け取れるのは、座標が 2 つか 3 つの式です (この式の座標は"
        f" {count} つ)。" if count == 1 else
        ("この式は、1 つの断面の図になります。" if count == 3 else "")
        + "等しい所だけの図では、ほとんどの点が 0 で何も見えません。"
    ) + (
        f"「{left} <= {right}」と書くと、条件を満たす所が 1、ほかが 0 の図になり"
        "、その境目が等しい所です。"
    )
    if count > 1:
        form = SOLID if count == 3 else FLAT
        message += (
            f"{count} つの座標を軸にした{form.file}で受け取るなら、名前の後に「("
            f"{form.mark})」と書いてください。"
        )

    return message


def slice_note(
    reading: Reading, data: Mapping[str, Optional[list]], item: dict
) -> str:
    """
    条件を満たす所の図になる式で, 立体か輪郭を受け取る書き方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形 (決まっていなければ None)
    item: dict
        使う値 (立体にも輪郭にもしないもの)

    Returns
    ----------
    note: str
        確認を求める文 (2 つ以上の座標を比べる式でないか, 3 つまでの座標に時刻が
        入る式なら空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    axes = axis_sizes(reading, data, tree)
    count = sum(axes.values())
    timed = any(map(TIME_NAME.fullmatch, axes))
    if relation_of(tree) is None or "beside" in item or (
        count < 2 or count <= 3 and timed
    ):
        return ""
    if count == 2:
        note = (
            f"条件を満たす所を示す図になります。{FLAT.file}を受け取るなら、名前の"
            f"後に「({FLAT.mark})」と書いてください。"
        )
        return note
    note = (
        "1 つの断面で、条件を満たす所を示す図になります。立体の図と STL のファイ"
        "ルを受け取るなら、" + (
            f"{fixed_way(reading, tree)}" if count > 3 else
            f"{'、'.join(axes)} を軸にすることを、名前の後の「(立体)」で伝えて"
            "ください。"
        )
    )

    return note


def fixed_way(
    reading: Reading, tree: ast.Compare, size: int = SOLID.size
) -> str:
    """
    座標を 3 つか 2 つに減らす書き方を伝える文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.Compare
        座標の多過ぎる, 比べる式
    size: int = SOLID.size
        残す座標の数

    Returns
    ----------
    way: str
        時刻などを決まった数に替えた式を添えた文
    """
    used = used_names(tree, Shapes(reading, {}).book)
    names = [name for name in reading.places if name in used]
    if any(isinstance(reading.places[name], dict) for name in names):
        return "残りの座標を、決まった数に替えてください。"

    # 時刻を先に決める. ほかの座標は, 初めに書いたものから残す
    kept = sorted(
        names, key=lambda name: bool(TIME_NAME.fullmatch(name))
    )[:size]
    middles = {name: sum(reading.places[name]) / 2
               for name in names if name not in kept}
    left = Fixed(reading, middles).visit(copy.deepcopy(tree.left))
    right = Fixed(reading, middles).visit(copy.deepcopy(tree.comparators[0]))
    shown = f"{ast.unparse(left)} {relation_of(tree)} {ast.unparse(right)}"
    way = (
        f"{'、'.join(middles)} を決まった数に替えて、「"
        f"{shown.replace('==', '=').replace('**', '^')}」のように書いてください。"
    )

    return way


class Fixed(ast.NodeTransformer):
    # 座標を決まった数に替える部分. 座標を書かずに使うモデルと途中の量は, モデル
    # は f(x, y, z, 0.5), 途中の量は at(u, t=0.5) の形にする. 横に並べた座標は,
    # cat(x, y, z, 0 * x + 0.5) の形にする
    def __init__(self, reading: Reading, middles: Mapping[str, float]):
        # 読んだ行と, 座標の名前から決まった数
        self.reading, self.middles = reading, middles

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """
        座標か, 座標から決まる値の名前を替える関数

        Parameters
        ----------
        node: ast.Name
            名前

        Returns
        ----------
        turned: ast.AST
            替えた式 (決めた座標に依らない名前なら受け取ったもの)
        """
        if node.id in self.middles:
            turned = ast.parse(f"{self.middles[node.id]:g}", mode="eval").body
            return turned
        used = used_names(node, Shapes(self.reading, {}).book)
        inputs = self.reading.models.get(node.id, {}).get("inputs", [])
        fixed = {name: value for name, value in self.middles.items()
                 if name in used or name in inputs}
        text = node.id
        if fixed and all(name in self.reading.places for name in inputs) and (
            inputs
        ):
            shown = [f"{fixed[name]:g}" if name in fixed else name
                     for name in inputs]
            text = f"{node.id}({', '.join(shown)})"
        elif fixed:
            shown = [f"{name}={value:g}" for name, value in fixed.items()]
            text = f"at({node.id}, {', '.join(shown)})"
        turned = ast.parse(text, mode="eval").body

        return turned

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """
        引数の中の座標を替える関数

        Parameters
        ----------
        node: ast.Call
            関数かモデルの呼び出し

        Returns
        ----------
        turned: ast.AST
            替えた呼び出し (関数の名前は替えない. 微分してから場所を決める式
            は, at で囲む)
        """
        used = used_names(node, Shapes(self.reading, {}).book)
        ends = [ast.keyword(arg=name, value=ast.Constant(value))
                for name, value in self.middles.items() if name in used]
        if node.func.id == "d" and ends:
            turned = ast.Call(func=ast.Name("at"), args=[node], keywords=ends)
            return turned
        args = [self.visit(item) for item in node.args]
        kept = next((
            item.id for item in node.args if isinstance(item, ast.Name)
            and item.id in {*self.reading.places} - {*self.middles}
        ), None)
        if node.func.id == "cat" and kept is not None:
            # 横に並べる値には軸が要るので, 残した座標と同じ形の値にする
            args = [item if (number := constant_number(item)) is None else
                    ast.parse(f"0 * {kept}" + (
                        f" {'+' if number > 0 else '-'} {abs(number):g}"
                        if number else ""
                    ), mode="eval").body for item in args]
        turned = ast.Call(func=node.func, args=args, keywords=node.keywords)

        return turned


def side_message(reading: Reading, item: dict, measured: bool) -> str:
    """
    学習しても, 形のどちら側が中かが決まらないことを伝える文を返す関数

    測った点で値が 0 になることと, 傾きの長さが 1 になることは, モデルの値の正負
    を逆にしても同じように満たせる. 点の座標だけから表面を学ぶと, 範囲の外側ま
    で中になったり, 余計な面が残ったりする. データを使わない課題では, 2 つの相に
    分かれる計算のように, どちらの側になっても正しい答えのことがある

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    item: dict
        使う値 (立体か輪郭にするもの)
    measured: bool
        データを使って学ぶ課題か

    Returns
    ----------
    message: str
        データを使う課題では直す所の文, 使わない課題では確認を求める文 (どちら
        側が中かが決まるなら空)
    """
    tree = parse_formula(item["formula"], reading.models, mixed=True)
    names = loose_models(reading, tree)
    if not names:
        return ""
    message = (
        f"{names[0]} の値の正負を逆にしても、「小さくするものと守る条件」の値はど"
        "れも変わらないので、"
    )
    row = outside_row(reading, tree, form_of(item).size)
    if not measured:
        message += (
            "どちら側が中になるかは、始めの値で決まります。決めたいときは、中か外"
            "になる所の値を決める式を、「小さくするものと守る条件」に足してくださ"
            "い。"
        )
    elif row:
        message += (
            f"学習しても、どちら側が中かが決まりません。「{row}」を「小さくするも"
            "のと守る条件」に足してください。範囲の端の近くを、必ず物の外側にする"
            "式です。"
        )
    else:
        message += (
            "学習しても、どちら側が中かが決まりません。物の外側になる所の値を決め"
            "る式を、「小さくするものと守る条件」に足してください。"
        )

    return message


def outside_row(reading: Reading, tree: ast.Compare, size: int) -> str:
    """
    範囲の端の近くを必ず物の外側にする, 小さくするものの行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    tree: ast.Compare
        形の式
    size: int
        形の座標の数

    Returns
    ----------
    row: str
        そのまま写せる行 (範囲を決めた座標の数が合わなければ空)
    """
    used = used_names(tree, Shapes(reading, {}).book)
    ends = {name: limits for name, limits in reading.places.items()
            if name in used and isinstance(limits, list)}
    if len(ends) != size:
        return ""
    parts = []
    for name, (low, high) in ends.items():
        middle, half = (low + high) / 2, (high - low) / 2
        part = name if middle == 0 else (
            f"{name} {'-' if middle > 0 else '+'} {abs(middle):g}"
        )
        parts.append(f"abs({part})" + ("" if half == 1 else f" / {half:g}"))

    # 物の外側で正になる向きにそろえる
    left, limit = ast.unparse(tree.left), tree.comparators[0]
    if constant_number(limit) != 0:
        right = ast.unparse(limit)
        if constant_number(limit) is None:
            right = f"({right})"
        left = f"({left} - {right})"
    sign = "+" if relation_of(tree) == ">=" else "-"
    row = (f"外側: 10 * mean(where(max({', '.join(parts)}) > {BOXED:g}, "
           f"relu(0.1 {sign} {left}), 0))").replace("**", "^")

    return row


def column_axes(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> set[str]:
    """
    形の軸とみなす, データの列の名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    tree: ast.expr
        式の構文木

    Returns
    ----------
    names: set[str]
        式が使うデータの名前. 範囲を決めた座標も使う式では, その座標が軸になる
        ので空. 学習するモデルが無く, 座標のある課題でも, データは決まっている
        値で, 軸の範囲を決められないので空. 件ごとに並ばない値の式 (全ての件の
        合計など) でも空
    """
    # 大きさの中に件の数も分からない所も無ければ, 値は件ごとに並ばない
    sizes = Shapes(reading, data, OUTSIDE).tree(tree)
    settled = reading.places and not reading.networks or (
        sizes is not None and not {ROWS, None} & {*sizes}
    )
    names = set() if settled or axis_sizes(reading, data, tree) else (
        given_names(reading, data, tree)
    )

    return names


def given_names(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr
) -> set[str]:
    """
    式が使うデータの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    tree: ast.expr
        式の構文木

    Returns
    ----------
    names: set[str]
        途中の量をたどって集めた名前
    """
    used = used_names(tree, Shapes(reading, data).book)
    names = used & set(data) - set(reading.defined)

    return names


def given_count(
    data: Mapping[str, Optional[list]], names: set[str]
) -> Optional[int]:
    """
    データの列を座標とみなしたときの, 座標の数を返す関数

    Parameters
    ----------
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    names: set[str]
        式が使うデータの名前

    Returns
    ----------
    count: Optional[int]
        座標の数 (形が決まっていないデータがあれば None)
    """
    shapes = [data[name] for name in names]
    if any(shape is None or None in shape for shape in shapes):
        return None
    count = sum(math.prod(shape) for shape in shapes)

    return count


def axis_sizes(
    reading: Reading, data: Mapping[str, Optional[list]], tree: ast.expr,
    count: int = SOLID.size
) -> dict[str, int]:
    """
    立体か輪郭の軸になる, 範囲を決めた座標を返す関数

    x^2 + y^2 <= 0.25 のように 3 つの座標の 1 つを省いた式は, 省いた向きに長い
    柱になるので, 省いた座標も数える. 座標を多く使う式では, at(u, t=1) のように
    場所を決めた座標を数えない

    Parameters
    ----------
    reading: Reading
        読んだ行
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    tree: ast.expr
        式の構文木
    count: int = SOLID.size
        形の軸の数

    Returns
    ----------
    sizes: dict[str, int]
        座標の名前から, その名前が持つ軸の数 (座標を使わない式では空)
    """
    used = used_names(tree, Shapes(reading, data).book)
    whole = {name: item.get("size", 1) if isinstance(item, dict) else 1
             for name, item in reading.places.items()}
    sizes = {name: size for name, size in whole.items() if name in used}
    if sizes and sum(whole.values()) == count:
        sizes = whole
    elif sum(sizes.values()) > count:
        fixed = {part.arg for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and node.func.id == "at"
                 for part in node.keywords}
        sizes = {name: size for name, size in sizes.items()
                 if name not in fixed}

    return sizes
