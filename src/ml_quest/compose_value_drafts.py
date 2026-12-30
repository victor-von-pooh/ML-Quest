# 点群と, その 1 点ずつの値の組から, 点ごとの値 (面の圧力や温度など) か, 点ごとの種類
# (部品のどの部分かなど) を求める課題の, 役割「式で組み立てる」の欄に入れる式の例
from typing import NamedTuple, Optional

from ml_quest.compose_class_drafts import (
    GUESSES, SCORES, SHARED, TRUTHS, Integers, class_measures, integers_note
)
from ml_quest.compose_names import free_name
from ml_quest.compose_padded import (
    CLEARED_NAME, COUNTED_NAME, blank_lines
)
from ml_quest.compose_set_drafts import MODEL_NAMES, VALUE_NAMES
from ml_quest.questions import SHAPES_TITLE

# 例の名前
VALUES_KIND = "values"

# 点の位置と, 入力に使う点ごとの値を並べたものと, 正解の種類の所だけを 1 にしたものに
# 付ける名前と, 出すものの名前. モデルの行に点の数を書くと, 点の数をそろえる手順の数を
# 変えたときに合わなくなるので, これらの名前で大きさを決める
JOINED_NAME, MARKED, MADE = "点と値", "正解の印", "出力"

# 2 つ以上の値のうち, 1 つだけを種類の番号にするときにすること
LABELLED = (
    "フォルダか列の名前に label を付けて (例: {name}_label) 入れ直し、「"
    + SHAPES_TITLE + "」で「位置ごとの値」と「位置ごとのクラス」の両方を選んでください"
)


class Goal(NamedTuple):
    """
    求めたい点ごとの値

    Attributes
    ----------
    name: str
        式で使う名前
    integers: Optional[Integers]
        1 点に 1 つの, 0 以上の整数だけなら, 番号の最大の値に 1 を足した数と, 種類の
        番号とみなすか
    named: bool
        名前か値 (0 と 1 だけ) から, 種類の番号と見分けたか
    """
    name: str
    integers: Optional[Integers] = None
    named: bool = False


class Values(NamedTuple):
    """
    点ごとの値を求める式の例に入れる名前と形

    Attributes
    ----------
    cloud: str
        点群の, 式で使う名前
    goals: tuple[Goal, ...]
        求めたい値
    given: tuple[str, ...]
        入力に使う点ごとの値の, 式で使う名前
    columns: tuple[str, ...]
        入力に使う, 1 件に 1 つの値の列の, 式で使う名前
    names: tuple[str, ...]
        式で使えるデータの名前の全て
    """
    cloud: str
    goals: tuple[Goal, ...]
    given: tuple[str, ...]
    columns: tuple[str, ...]
    names: tuple[str, ...]


def kinds_of(goal: Goal) -> int:
    """
    点ごとに選ぶ種類の数を返す関数

    Parameters
    ----------
    goal: Goal
        求めたい値

    Returns
    ----------
    kinds: int
        種類の数 (大きさに意味のある値なら 0)
    """
    held = goal.integers
    kinds = held.count if held and held.classes else 0

    return kinds


def goal_notes(goals: tuple[Goal, ...]) -> list[str]:
    """
    整数だけの値を, 種類の番号と, 大きさに意味のある数のどちらとみなしたかと, 違うと
    きにすることを伝える行を作る関数

    Parameters
    ----------
    goals: tuple[Goal, ...]
        求めたい値

    Returns
    ----------
    notes: list[str]
        「式で使うもの」の欄に書く, 覚え書きの行 (整数だけの値が無ければ空)
    """
    whole = [goal for goal in goals if goal.integers]
    named, notes = any(goal.named for goal in goals), []
    for goal in whole:
        if goal.integers.classes:
            again = f"「{SHAPES_TITLE}」で「位置ごとの値」だけを選び直してください"
        elif len(whole) == len(goals):
            again = f"「{SHAPES_TITLE}」で「位置ごとのクラス」だけを選び直してください"
        elif goal.named or not named:
            again = f"「{SHAPES_TITLE}」で「位置ごとのクラス」も選んでください"
        else:
            # 整数でない値と, 名前で種類と見分けた値も一緒に求めるので, 形の答えだけ
            # では, この値を種類にできない
            again = LABELLED.format(name=goal.name)
        notes.append(integers_note(goal.name, goal.integers, "点", again))
    if len(whole) > 1 and len({goal.integers.classes for goal in whole}) == 1:
        first = next((goal for goal in whole if not goal.named), whole[0])
        notes.append("# 種類の番号と、大きさに意味のある数が混ざっているなら、番号の方"
                     f"だけ、{LABELLED.format(name=first.name)}")

    return notes


def values_draft(values: Values) -> dict[str, str]:
    """
    点の位置から, 点ごとの値を求める式の例を作る関数

    Parameters
    ----------
    values: Values
        名前と形

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    model, value, joined = [
        free_name(names, values.names)
        for names in (MODEL_NAMES, VALUE_NAMES, [JOINED_NAME])
    ]
    cloud, goals, made = values.cloud, values.goals, []
    port = given = cloud
    if values.given:
        # 別々に渡すと, 点ごとの値が 1 件の特徴にまとめられ, 点との対応が消える
        made.append(f"{joined} = cat([{', '.join([cloud, *values.given])}], "
                    "dim=2)")
        port, given = f"点の集まり {joined}", joined
    # 求めたい値が 2 つ以上なら, 途中の量の名前に, 値の名前を付けて分ける
    several = len(goals) > 1
    tails = {goal: f"_{goal.name}" if several else "" for goal in goals}
    marks = {goal: free_name([f"{MARKED}{tails[goal]}"], values.names)
             for goal in goals if kinds_of(goal)}
    made += goal_notes(goals)
    counts: dict[Goal, tuple[str, str]] = {}
    for goal in goals:
        if goal.integers is None or goal.integers.blank is None:
            continue
        blank, kinds = goal.integers.blank, kinds_of(goal)
        counts[goal] = kept, right = tuple(
            free_name([f"{name}{tails[goal]}"], values.names)
            for name in (COUNTED_NAME, CLEARED_NAME)
        )
        made += blank_lines(goal.name, blank, None, counts[goal], (
            f"{blank} も種類の 1 つなら、データの {blank} を {kinds} に直してください"
            if kinds else f"{blank} も値の 1 つなら、{right} を {goal.name} に替え、"
            f"{kept} を掛けた所を消してください"
        ))
    for goal, mark in marks.items():
        kept, right = counts.get(goal, ("", goal.name))
        made.append(f"{mark} = one_hot({right}[:, :, 0], {kinds_of(goal)})"
                    + (f" * {kept}" if kept else ""))
    # 2 つ以上のものを出すモデルでは, 出すものごとに名前が要る
    results = ", ".join(
        f"{free_name([f'{MADE}{tails[goal]}'], values.names)} は " * several
        + f"{marks.get(goal, goal.name)} と同じ" for goal in goals
    )
    others = "、".join([*values.given, *values.columns])
    told = f"点の位置と {others} から" if others else "点の位置から"
    called = f"{model}({', '.join([given, *values.columns])})"
    lines = [
        f"# 入れたデータに合わせてあります。{model} は、{told}、点ごとの "
        f"{'、'.join(goal.name for goal in goals)} を求めるモデルです", *made,
        f"{model}: モデル {', '.join([port, *values.columns])} -> {results}"
    ]
    draft: dict[str, list[str]] = {
        "names": lines, "terms": [], "measures": [], "uses": []
    }
    for place, goal in enumerate(goals):
        tail = tails[goal]
        result = f"{called}[{place}]" if several else called
        added = kind_lines(
            values, goal, result, tail, marks[goal], counts.get(goal)
        ) if goal in marks else (
            size_lines(values, goal, result, f"{value}{tail}",
                       counts.get(goal))
        )
        for name, rows in added.items():
            draft[name] += rows
    written = {name: "\n".join(rows) for name, rows in draft.items()}

    return written


def size_lines(
    values: Values, goal: Goal, result: str, value: str,
    counted: Optional[tuple[str, str]]
) -> dict[str, list[str]]:
    """
    大きさに意味のある値を求める行を作る関数

    Parameters
    ----------
    values: Values
        名前と形
    goal: Goal
        求めたい値
    result: str
        モデルの出した値の式
    value: str
        求めた値に付ける名前
    counted: Optional[tuple[str, str]]
        数えない所の番号があれば, 数える所を 1 にする値と, 数えない所を 0 にした正解
        の名前

    Returns
    ----------
    lines: dict[str, list[str]]
        欄の名前から, 足す行
    """
    name, several = goal.name, len(values.goals) > 1
    shown = f"{name} の" if several else ""
    spread, error = f"mean(({name} - mean({name}))^2)", f"mse({value}, {name})"
    gap, right = error, name
    if counted is not None:
        # 1 件も数えない集まりでも, 0 で割らない
        kept, right = counted
        size = f"max(sum({kept}), 1)"
        middle = f"sum({right}) / {size}"
        spread = f"sum({kept} * ({right} - {middle})^2) / {size}"
        gap = f"mean({kept} * ({value} - {right})^2)"
        error = f"sum({kept} * ({value} - {right})^2) / {size}"

    # 単位の違う値 (圧力と温度など) は, 散らばりで割って足す. 割らないと, 数の大きい
    # 方だけを学ぶ
    term = gap + (f" / ({spread})" if several and counted else (
        f" / {spread}" if several else ""
    ))
    lines = {
        "names": [f"{value} = {result}"],
        "terms": [f"{shown}差: {term}"],
        "measures": [
            f"{shown} RMSE (小さいほど良い、最良 0): sqrt({error})".strip(),
            f"いつも平均の {name} を答えたときの RMSE: sqrt({spread})"
        ],
        "uses": [f"{name} の予測 ({values.cloud}, {right} と並べる): {value}"]
    }

    return lines


def kind_lines(
    values: Values, goal: Goal, result: str, tail: str, mark: str,
    counted: Optional[tuple[str, str]]
) -> dict[str, list[str]]:
    """
    点ごとに種類を 1 つ選ぶ行を作る関数

    Parameters
    ----------
    values: Values
        名前と形
    goal: Goal
        求めたい種類の番号
    result: str
        モデルの出した点数の式
    tail: str
        途中の量の名前の後ろに付ける文字
    mark: str
        正解の種類の所だけを 1 にしたものの名前
    counted: Optional[tuple[str, str]]
        数えない所の番号があれば, 数える所を 1 にする値と, 数えない所を 0 にした正解
        の名前

    Returns
    ----------
    lines: dict[str, list[str]]
        欄の名前から, 足す行
    """
    name, kinds = goal.name, kinds_of(goal)
    scores, value, truths, guesses, shared = [
        free_name([f"{word}{tail}"], values.names)
        for word in (SCORES, VALUE_NAMES[0], TRUTHS, GUESSES, SHARED)
    ]
    chosen = guess = f"one_hot({value}, {kinds})"
    shown = f"{name} の" if tail else ""
    truth, right = f"{name}[:, :, 0]", name
    if counted is not None:
        kept, right = counted
        guess = f"{chosen} * {kept}"
        truth = f"where({kept}[:, :, 0], {truth}, -100)"
    lines = {
        "names": [
            f"{scores} = {result}", f"{value} = argmax({scores}, dim=2)",
            f"{truths} = sum({mark}, dim=(0, 1))",
            f"{guesses} = sum({guess}, dim=(0, 1))",
            f"{shared} = sum({mark} * {chosen}, dim=(0, 1))"
        ],
        "terms": [f"{shown}差: ce({scores}, {truth})"],
        "measures": [f"{shown} {row}".strip()
                     for row in class_measures(truths, guesses, shared)],
        "uses": [f"{name} の予測 ({values.cloud}, {right} と並べる): "
                 f"{value}[:, :, None]"]
    }

    return lines
