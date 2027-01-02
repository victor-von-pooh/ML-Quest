"""
学習の目標の式を, アプリがデータから作る問題を扱う

点ごとに答えを出す課題や, 場の時間変化を予測する課題は, 式で組み立てる段として学
習のコードにする. 式は入れたデータの名前と形に合わせて作り (place_draft), 使う人
には見せない. 足りないデータや答えだけを伝える
"""

from typing import Optional

from ml_quest.array_sets import (
    SINGLE_WAY, TABLE_WAY, has_many_inputs, is_goal_open
)
from ml_quest.compose_role import COMPOSE_KEYS
from ml_quest.form import forecasts_field
from ml_quest.known_kinds import (
    ARRAY_MARKS, ARRAYS, DRAFTED_DATA, KIND_ANSWERS, KIND_MARKS
)
from ml_quest.problem import (
    PART_DRAFTED, applies, draft_kind, drafted_kind, fill_goals,
    fill_integers, form_answers, get_value, is_answered, place_draft,
    set_value, worded
)
from ml_quest.questions import (
    BY_ID, COMPOSE, PART, POINT_GOALS, SETS, SETS_TITLE, SOUGHT, STACKED
)

# アプリが「式で組み立てる」にすることのある問題
MADE_KINDS = (*DRAFTED_DATA, ARRAYS)

# 式を作る前に, 使う人の答えが要ることのある問い
OPEN_KEYS = {"点群の領域分割": POINT_GOALS, "点ごとの値の予測": POINT_GOALS,
             "場の時間変化の予測": STACKED, ARRAYS: SOUGHT}


def has_own_lines(problem: dict) -> bool:
    """
    使う人が自分で書いた式があるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    own: bool
        欄が空か, アプリの入れた式のままなら False
    """
    own = any(is_answered(get_value(problem, key))
              for key in COMPOSE_KEYS.values()
              ) and drafted_kind(problem) is None

    return own


def fits_form(problem: dict, kind: str) -> bool:
    """
    形の答えが, アプリが式を作る問題に合うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kind: str
        問題の名前 (DRAFTED_DATA のものか ARRAYS)

    Returns
    ----------
    fits: bool
        その問題の式が入る答えか
    """
    # 出すものの形は, ほかの形も選ぶと別の式になるので, 同じときだけ
    answers = form_answers(problem)
    marks = ARRAY_MARKS if kind == ARRAYS else KIND_MARKS[kind]
    fits = answers["shapes"] == marks["shapes"] and all(
        set(mark) <= set(answers[axis] or []) for axis, mark in marks.items()
    ) and (kind != "場の時間変化の予測" or forecasts_field(answers))

    return fits


def drafted_problem(problem: dict) -> Optional[str]:
    """
    アプリが式を作っている問題の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    kind: Optional[str]
        今の形の答えに合う, MADE_KINDS の名前 (使う人が自分で組み立てる段か, 式を書き
        直した段か, 合う問題が無ければ None)
    """
    # 形の答えを後から変えると, 別の問題の式に替わる
    kind = get_value(problem, f"{PART}.{PART_DRAFTED}")
    held = is_made(problem) and not has_own_lines(problem)
    found = next((name for name in (kind, *DRAFTED_DATA)
                  if fits_form(problem, name)), None) if held else None

    return found


def is_made(problem: dict) -> bool:
    """
    アプリが「式で組み立てる」にした段かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    made: bool
        何の問題かの名前から役割を入れたか (使う人が自分で選んだ役割なら False)
    """
    made = get_value(problem, f"{PART}.{PART_DRAFTED}") in MADE_KINDS and (
        get_value(problem, f"{PART}.role") == COMPOSE)

    return made


def release_arrays(problem: dict) -> None:
    """
    式で組んでいる数値の配列の予測を, テンプレートで組む答えに戻す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える. 式で組んでいなければ変えない)

    Returns
    ----------
    None
    """
    kind = get_value(problem, f"{PART}.{PART_DRAFTED}")
    if is_made(problem) and kind == ARRAYS:
        for key in (*ARRAY_MARKS, PART_DRAFTED):
            set_value(problem, f"{PART}.{key}", None)
        for key, value in KIND_ANSWERS[ARRAYS].items():
            set_value(problem, f"{PART}.{key}", value)


def compose_arrays(problem: dict) -> None:
    """
    数値の配列の予測で, 入力が 2 種類以上あれば, 全てを使う式で組む答えにする関数

    テンプレートは入力の配列を 1 種類しか使わないので, そのまま書き出すと, 残りの
    配列を使わないモデルになる

    Parameters
    ----------
    problem: dict
        テンプレートで組む答えの入った問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    role = get_value(problem, f"{PART}.role")
    if role != "predict" or not has_many_inputs(problem):
        return
    for key in KIND_ANSWERS[ARRAYS]:
        set_value(problem, f"{PART}.{key}", None)
    for key, value in {**ARRAY_MARKS, "role": COMPOSE,
                       PART_DRAFTED: ARRAYS}.items():
        set_value(problem, f"{PART}.{key}", value)


def keeps_apart(problem: dict) -> bool:
    """
    数値の配列の予測を式で組んだ後に, 使う人が配列を集めないと答えたかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    apart: bool
        1 つのファイルを 1 件とするか, 初めの配列だけを読む答えか (入力と正解の組が無
        くなるので, 式を作れない)
    """
    apart = drafted_problem(problem) == ARRAYS and get_value(
        problem, SETS) in (SINGLE_WAY, TABLE_WAY)

    return apart


def settle_draft(problem: dict, before: dict, known: str) -> None:
    """
    何の問題かを書いた後に, データに合う式を入れる関数

    Parameters
    ----------
    problem: dict
        段の答えを入れた後の問題の設定 (書き換える)
    before: dict
        何の問題かを書く前の問題の設定
    known: str
        書いた問題

    Returns
    ----------
    None
    """
    set_value(problem, f"{PART}.{PART_DRAFTED}",
              known if known in DRAFTED_DATA else None)
    if known == ARRAYS:
        compose_arrays(problem)
    if drafted_problem(problem) is not None:
        fill_goals(problem, before)
        fill_integers(problem, before)

    # 前の問題のために入れた式は, 今の問題の式と入れ替えるか, 消去. 欄が空なら入
    # れ直す
    place_draft(problem, before if drafted_kind(before) else None)


def draft_fault(problem: dict, kind: str, written: str) -> Optional[str]:
    """
    式を作るのに足りないデータか答えを伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kind: str
        問題の名前 (DRAFTED_DATA のものか ARRAYS)
    written: str
        使う人が書いた名前

    Returns
    ----------
    message: Optional[str]
        文 (足りていれば None)
    """
    # データと食い違う読み方のままかを調べるモジュールは, このモジュールを読む
    from ml_quest.reread import stale_reading

    asked = BY_ID[OPEN_KEYS[kind]]
    title = worded(problem, asked)["title"]
    data = DRAFTED_DATA.get(kind, "1 件ごとに数値の配列がそろったデータ")
    if is_goal_open(problem) and kind == ARRAYS:
        message = f"「{title}」に答えてください。"
        return message
    if keeps_apart(problem):
        message = f"「{SETS_TITLE}」では、配列を集めて 1 件にする答えを選んでください。"
        return message
    if drafted_problem(problem) is None or drafted_kind(problem):
        return None
    if not get_value(problem, "data.loader"):
        message = f"「{written}」の学習のコードを作るには、{data}を入れてください。"
    elif draft_kind(problem):
        message = ("学習の目標の式が空です。何の問題かを保存し直すと、もう一度入り"
                   "ます。")
    elif stale_reading(problem):
        message = f"「{written}」に合わせて、データを読み直してください。"
    elif applies(problem, asked) and not is_answered(
        get_value(problem, asked["id"])
    ):
        message = f"「{title}」に答えてください。"
    elif applies(problem, asked) and asked["id"] == POINT_GOALS:
        message = f"「{title}」では、クラスの番号が入った値だけを選んでください。"
    else:
        message = (f"「{written}」の学習のコードは、{data}からだけ作れます。入れたデー"
                   "タからは作れません。")

    return message
