# 1 件に 2 種類以上の配列を使う課題 (部品にかかる力, 形, 温度の分布から, 部品が動い
# た量を求める計算など) の, 役割「式で組み立てる」の欄に入れる式の例
import math
import re
from typing import Container, NamedTuple, Optional, Sequence

from ml_quest.array_actions import follows_action
from ml_quest.compose_class_drafts import (
    Integers, class_lines, integers_note
)
from ml_quest.compose_names import CONTENT_NAMES, TARGET_NAME, free_name
from ml_quest.compose_padded import (
    CLEARED_NAME, COUNTED_NAME, Padded, blank_lines, kept_line, kept_name,
    kept_term
)

# 例の名前
SETS_KIND = "sets"

# 使う値の名前に入れると, 欄の書き方と紛れる文字
MARKS = re.compile(r"[:=()#、,]")

# 例のモデルと予測した値に付ける名前の候補 (配列の名前と重ならない, 先頭のもの. 力を
# F, 温度を T と書いた計算の結果もある)
MODEL_NAMES = ("F", "G", "H", "Model")
VALUE_NAMES = ("予測", "予測した値")

# 複素数の値を, 実部と虚部に分けて出すモデルの, 出すものの名前の候補 (レイノルズ数を re
# と書いた計算の結果もある)
PART_NAMES = (("re", "im"), ("real_part", "imag_part"))

# 条件の列から求める, 名前の無い 1 件の配列の呼び名と, 求めたい列の問いの選択肢の言葉
WHOLE_NAME = "1 件ごとの配列"
WHOLE_LABEL = "表の列でなく、1 件ごとの配列そのもの (array)"

# まとめて求めるモデルの, 出すものの名前の頭と, 差を割る訳
PORT_NAME = "値"
JOINED_NOTE = (
    "# 大きさの違う配列でも同じくらい重く見るように、それぞれの大きさで割ります。"
    "1e-6 は、0 で割らないために足す小さな数です"
)

# 次の状態を求めるときに, 比べる相手の値の名前の頭
STAY_LABEL = "今の値のまま変わらないと答えたときの"

# 縦と横の場とみる, 縦と横の長さの下限 (3 x 4 や 4 x 4 は, 回転や移動の行列が多い)
FIELD_LEAST = 5


class Sets(NamedTuple):
    """
    1 件にそろえた配列の, 式の例に入れる名前と形

    Attributes
    ----------
    inputs: tuple[tuple[str, tuple[int, ...]], ...]
        入力の配列と, 1 件に 1 つの値の, 式で使う名前と 1 件の形 (先頭だけは, チャ
        ンネルの軸を必ず持つ)
    origins: tuple[str, ...]
        入力の配列の, フォルダかファイルに書いてあった名前
    target: str
        求めたい配列の, 式で使う名前 (1 件に 1 つの値なら, その列の名前)
    sought: str
        求めたい配列の, フォルダかファイルに書いてあった名前
    names: tuple[str, ...]
        式で使えるデータの名前の全て (表の列なども含む)
    waves: tuple[str, ...]
        複素数の配列の, 式で使う名前 (入力と, 求めたい配列)
    padded: Optional[Padded]
        求めたい配列に, 後ろを埋めた件があれば, 元の長さの名前と軸 (無ければ None)
    shape: tuple[int, ...]
        求めたい配列の 1 件の形
    integers: Optional[Integers]
        求めたい配列か値に入っている, 0 から始まる整数 (整数だけでなければ None)
    later: tuple[str, ...]
        動作の後か, 求める配列と同じ時に分かるので, 入力から除いた配列と値の, 式で使
        う名前
    action: str
        動作の配列 (無ければ求める次の状態) の, フォルダかファイルに書いてあった名前
        (除いたものがあるときだけ使う)
    counters: tuple[str, ...]
        記録や行の番号なので, 入力から除いた値の, 式で使う名前
    words: tuple[str, ...]
        種類ごとの番号を付けた文字のうち, 入力から除いたものの, 式で使う名前
    joined: tuple[tuple[str, str], ...]
        求めたい配列と一緒に求める配列の, 式で使う名前と, 書いてあった名前
    stays: tuple[tuple[str, str], ...]
        求める次の状態の, 式で使う名前と, 組になっている今の状態の式 (stay_of)
    """
    inputs: tuple[tuple[str, tuple[int, ...]], ...]
    origins: tuple[str, ...]
    target: str
    sought: str
    names: tuple[str, ...]
    waves: tuple[str, ...] = ()
    padded: Optional[Padded] = None
    shape: tuple[int, ...] = ()
    integers: Optional[Integers] = None
    later: tuple[str, ...] = ()
    action: str = ""
    counters: tuple[str, ...] = ()
    words: tuple[str, ...] = ()
    joined: tuple[tuple[str, str], ...] = ()
    stays: tuple[tuple[str, str], ...] = ()


def set_draft(sets: Sets) -> dict[str, str]:
    """
    そろえた配列の全てから, 求めたい配列を計算する式の例を作る関数

    Parameters
    ----------
    sets: Sets
        配列の名前と形

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    model, value = [free_name(names, sets.names)
                    for names in (MODEL_NAMES, VALUE_NAMES)]
    ports, given, made = given_ports(sets.inputs, sets.waves)
    used = {*sets.names, *made_names(sets), model, value}
    whole = sets.target == CONTENT_NAMES["array"]
    plain = "求めた配列" if whole or sets.target == TARGET_NAME else "求めた値"
    label = plain if MARKS.search(sets.sought) or (
        sets.sought in {*used, WHOLE_NAME}
    ) else sets.sought
    called = f"{model}({', '.join(given)})"
    goals = " と ".join([sets.sought, *(name for _, name in sets.joined)])
    lines = [f"# 入れた配列に合わせてあります。{model} は、"
             f"{'、'.join(sets.origins)} から {goals}"
             f"{f' ({sets.target})' * whole} を求めるモデルです"]
    unused = [(names, reason) for names, reason in (
        (sets.later, f"{sets.action} と同じ時に分かる値" if follows_action(
            sets.action
        ) else f"{sets.action} の後で分かる値"),
        (sets.counters, "記録や行に付けた通し番号"), (sets.words, "文字")
    ) if names]
    lines += [f"# {'、'.join(names)} は、{reason}なので、{model} に渡していません"
              for names, reason in unused]
    if unused:
        lines[-1] += (f"。渡すなら、モデルの行と {model}(…) の両方に、同じ順で名前"
                      "を足します")
    if sets.waves:
        lines.append("# 複素数の配列は、実部と虚部に分けて計算します")
    # 選んだ種類だけを 1 にした 1 列の並びは, 1 件に 1 つの種類で, 場所が無い
    placed = len(sets.shape) > 1 and not (
        sets.integers is not None and sets.integers.marks
        and sets.shape[0] == 1
    )
    if sets.integers is not None:
        lines.append(integers_note(
            sets.sought, sets.integers, "場所" if placed else ""
        ))
    if sets.integers is not None and sets.integers.classes:
        # 場所ごとの種類の番号は, それだけを見ても当たっているかが分からないので,
        # 元の写真や配列とも並べる
        draft = class_lines(
            f"{model}: モデル {', '.join(ports)}", called, value, sets.target,
            sets.shape, sets.integers, sets.padded, label,
            [sets.inputs[0][0]] * (placed and not whole), used
        )
        draft["names"] = "\n".join([*lines, *made, draft["names"]])
        return draft
    if sets.joined:
        draft = joined_lines(
            sets, f"{model}: モデル {', '.join(ports)}", called, used
        )
        draft["names"] = "\n".join([*lines, *made, draft["names"]])
        return draft
    result, answer = f"{sets.target} と同じ", called
    if sets.target in sets.waves:
        parts = real_parts(sets.target, True)
        made += [f"{part} = {formula}" for part, formula in parts]
        names = next((pair for pair in PART_NAMES if used.isdisjoint(pair)), [
            free_name([name], used) for name in PART_NAMES[-1]
        ])
        result = ", ".join(f"{name} は {part} と同じ" for name, (part, _)
                           in zip(names, parts))
        answer = f"complex({called}[0], {called}[1])"
    lines += [*made, f"{model}: モデル {', '.join(ports)} -> {result}",
              f"{value} = {answer}"]
    term = f"mse({value}, {sets.target})"
    gap, right, padded = f"{{}} - {sets.target}", sets.target, sets.padded
    beside = sets.target
    blank = sets.integers.blank if sets.integers is not None else None
    kept = kept_name(used) if padded is not None else None
    if padded is not None:
        size = padded.shape[padded.axis]
        lines += [
            f"# {sets.sought} は、短い件の後ろを埋めて {size} の長さにそろえてあり"
            f"ます。埋めた所を誤差に数えないように、元の長さ {padded.length} までを "
            "1、その後ろを 0 にします", kept_line(padded, kept)
        ]
        term = kept_term(padded, kept, gap.format(value))
    if blank is not None:
        marked, beside = [free_name([name], used)
                          for name in (COUNTED_NAME, CLEARED_NAME)]
        lines += blank_lines(
            sets.target, blank, kept, (marked, beside),
            f"{blank} も値の 1 つなら、{beside} を {sets.target} に替え、{marked} "
            "を掛けた所を消してください"
        )
        gap, right = f"{marked} * ({{}} - {beside})", beside
        term = f"mean({marked} * ({value} - {beside})^2)"
    elif kept is not None:
        gap, right = f"{kept} * ({gap})", f"{kept} * {right}"
    measures = [
        f"相対誤差 (小さいほど良い): norm({gap.format(value)}) / norm({right})",
        # 次の状態は今の状態と似ているので, 変わらないと答えたときと比べる
        *(f"{STAY_LABEL}相対誤差: norm({gap.format(state)}) / norm({right})"
          for _, state in sets.stays)
    ]
    if whole and right == sets.target and right not in sets.waves:
        # 場は, 条件が違っても似ていることが多いので, いつも同じ場の答えと比べる
        measures.append(
            "いつも平均の配列を答えたときの相対誤差: "
            f"norm(mean({right}, dim=0, keepdim=True) - {right}) / "
            f"norm({right})"
        )
    draft = {
        "names": "\n".join(lines), "terms": f"差: {term}",
        "measures": "\n".join(measures),
        "uses": f"{label} ({beside} と並べる): {value}"
    }

    return draft


def joined_lines(
    sets: Sets, model: str, called: str, used: Container[str]
) -> dict[str, str]:
    """
    1 つのモデルで, 2 つ以上の配列をまとめて求める式の例を作る関数

    Parameters
    ----------
    sets: Sets
        配列の名前と形 (joined のあるもの)
    model: str
        出すものの前までの, モデルの行
    called: str
        モデルに値を渡す式
    used: Container[str]
        例とデータで使っている名前

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例 (names はモデルの行から)
    """
    goals = [(sets.target, sets.sought), *sets.joined]
    ports, values = [[free_name([f"{word}{place}"], used)
                      for place in range(1, len(goals) + 1)]
                     for word in (PORT_NAME, VALUE_NAMES[0])]
    shapes = ", ".join(f"{port} は {name} と同じ"
                       for port, (name, _) in zip(ports, goals))
    texts = [name if MARKS.search(name) is None else f"{place} つ目"
             for place, (_, name) in enumerate(goals, 1)]
    rows = [*zip(values, (name for name, _ in goals), texts)]
    stays = dict(sets.stays)
    draft = {
        "names": "\n".join([f"{model} -> {shapes}", *(
            f"{value} = {called}[{place}]"
            for place, value in enumerate(values)
        )]),
        "terms": "\n".join([JOINED_NOTE, *(
            f"{text} の差: mse({value}, {name}) / "
            f"(mean({name}^2) + 1e-6)"
            for value, name, text in rows
        )]),
        "measures": "\n".join(
            f"{label}: norm({given} - {name}) / norm({name})"
            for value, name, text in rows for label, given in (
                (f"{text} の相対誤差 (小さいほど良い)", value),
                (f"{STAY_LABEL} {text} の相対誤差", stays.get(name))
            ) if given is not None
        ),
        "uses": "\n".join(f"求めた {text} ({name} と並べる): {value}"
                          for value, name, text in rows)
    }

    return draft


def stay_of(
    state: str, shape: Sequence[int], goal: Sequence[int]
) -> Optional[str]:
    """
    今の状態を, 次の状態と引き算できる形に書く関数

    Parameters
    ----------
    state: str
        今の状態の, 式で使う名前
    shape: Sequence[int]
        今の状態の 1 件の形
    goal: Sequence[int]
        次の状態の 1 件の形

    Returns
    ----------
    formula: Optional[str]
        式 (先頭の, 長さ 1 のチャンネルの軸だけが違えばそろえる. ほかの違いがあれば
        None)
    """
    if [*shape] == [*goal]:
        return state
    sizes = ", ".join(map(str, (-1, *goal)))
    formula = f"reshape({state}, {sizes})" if (
        [1, *shape] == [*goal] or [*shape] == [1, *goal]
    ) else None

    return formula


def given_ports(
    inputs: Sequence[tuple[str, tuple[int, ...]]], waves: Container[str],
    grided: bool = True
) -> tuple[list[str], list[str], list[str]]:
    """
    そろえた値を, モデルに渡す形に書く関数

    Parameters
    ----------
    inputs: Sequence[tuple[str, tuple[int, ...]]]
        値の, 式で使う名前と 1 件の形
    waves: Container[str]
        複素数の配列の名前
    grided: bool = True
        先頭の値の, 初めの軸がチャンネルか (点群のように違えば, ほかの値の形をそ
        ろえない)

    Returns
    ----------
    lines: tuple[list[str], list[str], list[str]]
        モデルの行に書く値, 式で渡す値の名前, その前に置く, 値を作る行
    """
    (_, grid), *_ = inputs
    grid = grid if grided else ()
    ports, given, made = [], [], []

    # 先頭の値が, 場でも, 条件の数のような 1 つの値でも, 縦と横の場は画像として渡す.
    # 1 列に並べて渡すと, 隣り合う場所の関係を使えない
    beside = len(grid) == 3 or grided and math.prod(grid) == 1
    for place, (name, shape) in enumerate(inputs):
        flat = place > 0 and shape == grid[1:]
        pictured = place > 0 and len(shape) == 2 and (
            flat or beside and min(shape) >= FIELD_LEAST
        )
        for part, formula in real_parts(name, name in waves):
            if flat and not pictured:
                # 先頭の入力と同じ格子の場. チャンネルの軸を足して, 形をそろえる
                sizes = ", ".join(map(str, (1, *shape)))
                part = f"{name}_field" if part == name else part
                formula = f"reshape({formula}, -1, {sizes})"
            if part != name:
                made.append(f"{part} = {formula}")
            # 縦と横だけの配列は, そのままだと時系列と紛れる
            ports.append(f"画像 {part}" if pictured else part)
            given.append(part)
    lines = ports, given, made

    return lines


def real_parts(name: str, wave: bool) -> list[tuple[str, str]]:
    """
    配列を, モデルに渡す実数の値に分ける関数

    Parameters
    ----------
    name: str
        配列の, 式で使う名前
    wave: bool
        複素数の配列か

    Returns
    ----------
    parts: list[tuple[str, str]]
        値に付ける名前と式 (複素数は実部と虚部の 2 つ. 実数はそのまま)
    """
    parts = [(f"{name}_real", f"real({name})"),
             (f"{name}_imag", f"imag({name})")] if wave else [(name, name)]

    return parts


def made_names(sets: Sets) -> list[str]:
    """
    例が, 分けるか形をそろえた配列に付ける名前を返す関数

    Parameters
    ----------
    sets: Sets
        配列の名前と形

    Returns
    ----------
    made: list[str]
        名前 (データの名前と重なれば, 例は使えない)
    """
    made = [part for name in sets.waves for part, _ in real_parts(name, True)]
    made += [f"{name}_field" for name, _ in sets.inputs[1:]
             if name not in sets.waves]

    return made
