"""
前に答えた内容から, 帰着の 6 項目の下書きを作る

6 項目が無い問題の設定でも, 画面に 6 項目を出せるようにする. 答えの無い項目は
空のままにする. 問題の設定は変えない (使う人が直して保存したときだけ書く)
"""

from pathlib import Path
from typing import Optional

from ml_quest.handoff import (
    action_text, decision_text, inline_value, number_text
)
from ml_quest.known_kinds import CONTENT_WORDS
from ml_quest.parts import is_chained, part_problem, parts_of
from ml_quest.problem import (
    DECISION_NAMES, active_value, content_kind_of, get_value, upgrade_problem
)
from ml_quest.questions import KINDS_WITHOUT_DECISION, PART
from ml_quest.reduction import WITHOUT_LEARNING, filled_reduction
from ml_quest.reduction_values import (
    OTHER_PROBLEM, answered_kind, assumed_entries, reduction_of
)

# 「上がる」「下がる」と言う数の名前の終わり
LEVEL_ENDS = ("率", "割合", "点数", "得点", "精度", "度")

# 「増える」「減る」と言う数の名前の終わり (LEVEL_ENDS でないもの)
AMOUNT_ENDS = ("数", "量", "額", "時間", "売上")


def shown_reduction(problem: dict) -> Optional[dict]:
    """
    画面に出す 6 項目を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)

    Returns
    ----------
    reduction: Optional[dict]
        書いてある 6 項目. 無ければ答えから作った下書き (答えも無ければ
        None)

    Raises
    ----------
    ValueError
        手で書いた 6 項目の形が違う場合
    """
    upgraded = upgrade_problem(problem)
    reduction = reduction_of(upgraded) or drafted_reduction(upgraded) or None

    return reduction


def drafted_reduction(problem: dict) -> dict:
    """
    答えから 6 項目の下書きを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    reduction: dict
        答えた項目だけの 6 項目
    """
    # 段に分けた問題は, 何の問題かを段の順に並べ, データは最初の段, 結果の使い
    # 方は最後の段から
    parts = [part_problem(problem, index)
             for index in range(len(parts_of(problem)))
             ] if is_chained(problem) else [problem]
    problems = [draft for part in parts for draft in drafted_problem(part)]
    last = parts[-1]
    reduction = filled_reduction({
        "solved": {"text": solved_text(problem),
                   "conditions": drafted_conditions(problem)},
        "problems": problems,
        "data": {"text": data_text(parts[0])},
        "use": {"text": use_text(last)},
        "check": {"text": plain_text(problem, "verification.success")},
        "assumed": assumed_entries(problem),
    })

    return reduction


def solved_text(problem: dict) -> Optional[str]:
    """
    解決した状態の文を, 指標か困りごとから作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: Optional[str]
        文 (どちらにも答えていなければ None)
    """
    # 指標の向きと, 分かれば今の値と目指す値
    name = plain_text(problem, "issue.kpi.name")
    better = inline_value(problem, "issue.kpi.better")
    unit = inline_value(problem, "issue.kpi.unit")
    values = [
        f"{label} {number_text(value)}" + (f" {unit}" if unit else "")
        for label, key in (("今は", "current"), ("目指すのは", "target"))
        if (value := inline_value(problem, f"issue.kpi.{key}")) is not None
    ]
    pain = plain_text(problem, "issue.pain")
    text = None
    if name:
        # 件数は増えるか減る, 割合は上がるか下がる
        level = name.endswith(LEVEL_ENDS)
        change = ("が良くなる" if better not in ("lower", "higher")
                  else "が今より下がる" if better == "lower" and level
                  else "が今より減る" if better == "lower"
                  else "が今より増える"
                  if name.endswith(AMOUNT_ENDS) and not level
                  else "が今より上がる")
        text = f"{name}{change}" + (
            f" ({'、'.join(values)})" if values else "")
    elif pain and get_value(problem, "issue.kind") in KINDS_WITHOUT_DECISION:
        text = pain
    elif pain:
        text = f"次の困りごとが無くなる: {pain}"

    return text


def drafted_conditions(problem: dict) -> list[dict]:
    """
    守る条件を, ガードレール指標と守る制約から作る関数

    緩めてもよいかは聞いていないので書かない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    conditions: list[dict]
        守る条件 (text) の並び
    """
    # ガードレール指標 (線があればその値まで. 向きに答えていなければ書かない)
    # と, 守る制約
    name = plain_text(problem, "issue.guard.name")
    line = inline_value(problem, "issue.guard.line")
    unit = plain_text(problem, "issue.guard.unit")
    texts = []
    if name and line is not None:
        better = inline_value(problem, "issue.guard.better")
        limit = ("を下回らない" if better == "higher"
                 else "を超えない" if better == "lower"
                 else "より悪くならない")
        texts.append(f"{name}が {number_text(line)} {unit or ''}{limit}")
    elif name:
        texts.append(f"{name}が悪くならない")
    constraints = inline_value(problem, "ml.constraints")
    texts += constraints if isinstance(constraints, list) else []
    conditions = [{"text": str(text)} for text in texts]

    return conditions


def plain_text(problem: dict, key: str) -> Optional[str]:
    """
    文に埋め込む答えを文字列で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    text: Optional[str]
        答え (末尾の「。」を外す). 空か, 手で書いた並びや辞書なら None
    """
    value = inline_value(problem, key)
    text = (str(value).strip() or None) if isinstance(
        value, (str, int, float)) else None

    return text


def column_names(problem: dict, key: str) -> list[str]:
    """
    列の名前の並びを読む関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        場所

    Returns
    ----------
    names: list[str]
        名前 (答えていないか, 手で書いた形の違う値なら空)
    """
    value = active_value(problem, key)
    names = [str(name) for name in value] if isinstance(value, list) else []

    return names


def drafted_problem(problem: dict) -> list[dict]:
    """
    何の問題かを, 1 つの段の答えから作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つのもの)

    Returns
    ----------
    problems: list[dict]
        kind と text を 1 つだけ持つ並び (役割に答えていなければ空)
    """
    # 機械学習を使わない課題
    if get_value(problem, "ml.use") is False:
        problems = [{"kind": WITHOUT_LEARNING,
                     "text": plain_text(problem, "ml.reason")}]
        return problems
    if not active_value(problem, f"{PART}.role"):
        return []
    problems = [{"kind": problem_name(problem),
                 "text": plain_text(problem, f"{PART}.what")}]

    return problems


def problem_name(problem: dict) -> str:
    """
    何の問題かの名前を, 段の答えから決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つで, 役割に答えたもの)

    Returns
    ----------
    name: str
        名前 (分類は, 1 件の中身の種類を頭に付ける)
    """
    name = answered_kind(problem) or OTHER_PROBLEM
    if name != "分類":
        return name

    # 何を分けるか (表で使うのが文の列だけなら文章)
    known = column_names(problem, "information.known")
    texts = column_names(problem, "data.text_columns")
    content = "text" if known and set(known) <= set(texts) else (
        content_kind_of(problem))
    name = (f"{CONTENT_WORDS[content]}の分類" if content in CONTENT_WORDS
            else "クラス分類")

    return name


def data_text(problem: dict) -> Optional[str]:
    """
    データと前処理の文を, 入れたデータと列の答えから作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つのもの)

    Returns
    ----------
    text: Optional[str]
        文 (データを入れていなければ None)
    """
    # 元の場所の名前 (写した場所の名前は写すたびに替わるため)
    source = get_value(problem, "data.origin") or get_value(
        problem, "data.source")
    if not source:
        return None
    name = Path(str(source)).name
    target = plain_text(problem, f"{PART}.target.column")
    forbidden = column_names(problem, "information.forbidden")
    known = [column for column in column_names(problem, "information.known")
             if column not in forbidden]
    unused = [
        column for column in dict.fromkeys(
            [*column_names(problem, "information.unknown"), *forbidden])
        if column not in known and column != target
    ]
    content = CONTENT_WORDS.get(str(content_kind_of(problem)))

    # 使うもの, 使わない列 (正解の列は除く), 正解
    used = f" {'、'.join(known)} の列" if known else content
    sentences = [f"{name} の{used}を使う" if used else f"{name} を使う"]
    if unused:
        sentences.append(f"{'、'.join(unused)} は使わない")
    if target:
        sentences.append(f"正解は {target} の列")
    text = "。".join(sentences)

    return text


def use_text(problem: dict) -> Optional[str]:
    """
    結果の使い方の文を, 決めることと行動の損得から作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つのもの)

    Returns
    ----------
    text: Optional[str]
        文 (決めることに答えていなければ None)
    """
    if not plain_text(problem, "action.what"):
        return None
    decision = active_value(problem, "action.decision")
    kinds = [kind for kind in DECISION_NAMES if kind != "none"]
    chosen = isinstance(decision, dict) and decision.get("type") in kinds
    text = action_text(problem).removeprefix("決めること: ") + (
        f"。{decision_text(decision)}" if chosen else "")

    return text
