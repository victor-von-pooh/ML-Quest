# 点群と, その 1 点ずつの値の組から, 点ごとの値 (面の圧力や温度など) か, 点ごとの種類
# (部品のどの部分かなど) を求める課題の, 役割「式で組み立てる」の欄に入れる式の例
from typing import NamedTuple

from ml_quest.compose_class_drafts import (
    GUESSES, SCORES, SHARED, TRUTHS, class_measures
)
from ml_quest.compose_names import free_name
from ml_quest.compose_set_drafts import MODEL_NAMES, VALUE_NAMES

# 例の名前
VALUES_KIND = "values"

# 点の位置と, 入力に使う点ごとの値を並べたものと, 正解の種類の所だけを 1 にしたものに
# 付ける名前と, 出すものの名前. モデルの行に点の数を書くと, 点の数をそろえる手順の数を
# 変えたときに合わなくなるので, これらの名前で大きさを決める
JOINED_NAME, MARKED, MADE = "点と値", "正解の印", "出力"


class Goal(NamedTuple):
    """
    求めたい点ごとの値

    Attributes
    ----------
    name: str
        式で使う名前
    kinds: int
        1 点に 1 つの種類の番号なら, 番号の最大の値に 1 を足した数 (大きさに意味のあ
        る値なら 0)
    """
    name: str
    kinds: int = 0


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
             for goal in goals if goal.kinds}
    for goal, mark in marks.items():
        made += [
            f"# {goal.name} は種類の番号なので、モデルは点ごとに {goal.kinds} 個の"
            "点数を出し、一番大きい種類を答えにします",
            f"{mark} = one_hot({goal.name}[:, :, 0], {goal.kinds})"
        ]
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
            values, goal, result, tail, marks[goal]
        ) if goal.kinds else (
            size_lines(values, goal, result, f"{value}{tail}")
        )
        for name, rows in added.items():
            draft[name] += rows
    written = {name: "\n".join(rows) for name, rows in draft.items()}

    return written


def size_lines(
    values: Values, goal: Goal, result: str, value: str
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

    Returns
    ----------
    lines: dict[str, list[str]]
        欄の名前から, 足す行
    """
    name, several = goal.name, len(values.goals) > 1
    spread, shown = f"mean(({name} - mean({name}))^2)", (
        f"{name} の" if several else ""
    )

    # 単位の違う値 (圧力と温度など) は, 散らばりで割って足す. 割らないと, 数の大きい
    # 方だけを学ぶ
    term = f"mse({value}, {name})" + (f" / {spread}" if several else "")
    lines = {
        "names": [f"{value} = {result}"],
        "terms": [f"{shown}差: {term}"],
        "measures": [
            f"{shown} RMSE (小さいほど良い、最良 0): sqrt(mse({value}, {name}))"
            .strip(),
            f"いつも平均の {name} を答えたときの RMSE: sqrt({spread})"
        ],
        "uses": [f"{name} の予測 ({values.cloud}, {name} と並べる): {value}"]
    }

    return lines


def kind_lines(
    values: Values, goal: Goal, result: str, tail: str, mark: str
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

    Returns
    ----------
    lines: dict[str, list[str]]
        欄の名前から, 足す行
    """
    name, kinds = goal.name, goal.kinds
    scores, value, truths, guesses, shared = [
        free_name([f"{word}{tail}"], values.names)
        for word in (SCORES, VALUE_NAMES[0], TRUTHS, GUESSES, SHARED)
    ]
    chosen = f"one_hot({value}, {kinds})"
    shown = f"{name} の" if tail else ""
    lines = {
        "names": [
            f"{scores} = {result}", f"{value} = argmax({scores}, dim=2)",
            f"{truths} = sum({mark}, dim=(0, 1))",
            f"{guesses} = sum({chosen}, dim=(0, 1))",
            f"{shared} = sum({mark} * {chosen}, dim=(0, 1))"
        ],
        "terms": [f"{shown}差: ce({scores}, {name}[:, :, 0])"],
        "measures": [f"{shown} {row}".strip()
                     for row in class_measures(truths, guesses, shared)],
        "uses": [f"{name} の予測 ({values.cloud}, {name} と並べる): "
                 f"{value}[:, :, None]"]
    }

    return lines
