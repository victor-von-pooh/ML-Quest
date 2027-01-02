import copy
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Optional, Union
import uuid

import pandas as pd
import yaml

from ml_quest.array_actions import (
    is_behind, is_counter, is_later, state_pairs
)
from ml_quest.compose_beside_drafts import (
    BESIDE_KIND, CONTENT_WORDS, Beside, named_column, usable_columns
)
from ml_quest.compose_class_drafts import Integers, integers_from
from ml_quest.compose_cloud_drafts import CLOUD_KIND, Clouds
from ml_quest.compose_clouds import CLOUD
from ml_quest.compose_defs import kept_indents
from ml_quest.compose_drafts import example_of, placed_kind
from ml_quest.compose_field_drafts import FIELD_KIND, Runs
from ml_quest.compose_language_drafts import (
    REPLY_WORDS, Words, guessed_asking, guessed_reply, only_column
)
from ml_quest.compose_lines import FIELDS, READY_NAME
from ml_quest.compose_motion_drafts import Columns, Pictures
from ml_quest.compose_pair_drafts import (
    MAIN_COLUMN, PAIR_KIND, Pairs, guessed_file
)
from ml_quest.compose_names import (
    ACTION, CONTENT_NAMES, FRAME_WORDS, STATE, TARGET_NAME, TASK_COLUMN,
    column_names, kind_columns, names_text
)
from ml_quest.compose_padded import padded_target
from ml_quest.compose_set_drafts import (
    SETS_KIND, WHOLE_LABEL, WHOLE_NAME, Sets, made_names, stay_of
)
from ml_quest.compose_value_drafts import VALUES_KIND, Goal, Values
from ml_quest.conditions import is_record
from ml_quest.form import (
    AXES, COLUMN_MATERIALS, COMPOSE, CONTENT_MATERIALS, DECIDING, FREE_ROLES,
    GIVEN, GIVES, OWN, SHORT, SOLVED, SOLVED_KEEPS, TEMPLATES, derived_values,
    distance, exact_templates, forecasts_field, gives_places, implied_keeps,
    is_exact, is_near, known_values, language_kind, makes_solid,
    matched_values, misfit_text, missing_needs, motion_kind, near_templates,
    needs_text, role_label, role_rows, shared_label, short_label,
    tunes_language, uncovered, unused_text
)
from ml_quest.known_kinds import LANGUAGE_NAMES, PAIRED_NAMES
from ml_quest.names import (
    DECISION_FIELD_NAMES, DECISION_OPTION_NAMES, DECISION_TYPE_FIELD_NAMES,
    METRIC_ALIASES
)
from ml_quest.parts import (
    PART_LINKS, PART_SECTIONS, chained_key, is_chained, is_final,
    link_choices, links_columns, links_of, local_key, merge_part, must_join,
    part_key, part_name, part_problem, parts_of, passes_any
)
from ml_quest.place_kinds import CLASSES
from ml_quest.verdict import ITEM_UNIT, ROW_UNIT
from ml_quest.questions import (
    AHEAD, ASKING, BASE_MODEL, BASELINE_TYPES, BUILDS_OR_LEARNS, BY_ID,
    CONTENT_LOADERS,
    DEMONSTRATION_LOADER, FINAL_PART_QUESTION, FRAMES, FREE_ROLE, GOAL,
    IMPLIED, INPUT_LOADERS, INTEGERS, JOINED_COLUMNS, MAX_ACTIONS,
    METRIC_EXTRA_BETTER, METRIC_EXTRA_NOTES, METRIC_EXTRA_RANGES,
    METRIC_SHARED_NOTES,
    METRIC_TITLES, METRICS, PAIRED, PAIRED_TEXTS, PART,
    PART_CURRENT_TEXTS, PAST,
    PART_LINKS_QUESTION,
    PART_NAME_QUESTION, PART_USES_QUESTION, POINT_GOALS, QUESTIONS, REFUSED,
    REPLY, REPLY_TITLES,
    SECTION_CHECKED, SECTION_COMPARED,
    SECTION_LIMITED,
    SECTIONS, SETS, SOUGHT, SOUGHT_COLUMN, STACKED, TEACHER_MODEL,
    TEXT_COLUMN, TOGETHER,
    USES_ML,
    V1_METRICS
)

# 問題の設定の形のバージョン
FORMAT_VERSION = 3

# 成果物の問いの識別子
KEEPS_KEY = f"{PART}.keeps"

# 入れた配列のデータに, 正解のほかに 2 種類以上の配列がそろうかの記録 (array_sets)
GATHERED = "data.reading.sets.gathered"

# 式で使うものの問いの識別子 (説明に, 入れたデータの名前を足す)
NAMES_KEY = f"{PART}.compose.names"

# データを読む式を書いた課題の, データの問いの説明
READING_HELP = (
    "書いた式が手元のデータを読むので、この課題にはデータが要ります。{check}画面"
    "では、データを問題の設定の保存場所にコピーします。元のファイルは変えません。"
)

# 式を書く問いのうち, 「式で使うもの」に書いた名前を使うものの識別子
FORMULA_KEYS = (f"{PART}.compose.terms", f"{PART}.compose.measures",
                f"{PART}.compose.uses")

# 学習の後に使う値の問いの識別子 (書き方の見本の前に, 書いた式から作った候補
# を足す)
USES_KEY = f"{PART}.compose.uses"

# 観測から動作を決める役割に添える文 (この役割の値を持つテンプレートは無いので,
# 課題の形に答えてテンプレートを決めてもらう)
ACT_NOTE = (
    "この役割を選んだだけでは、書き出せるテンプレートは決まりません。入力データ、出すものの"
    "形、手がかりに答えると、使えるテンプレートがあるかが分かります。"
)

# 環境やシミュレータがあると分かる, 行動の結果のデータの集め方
IN_ENVIRONMENT = ("simulator", "online")

# 答えたら, テンプレートに渡す細かい答えをそろえ直す問い
FORM_KEYS = tuple(f"{PART}.{name}" for name in (*AXES, "traits", "role"))

# 課題の形から決まる, テンプレートに渡す細かい答え (段の中の項目の名前. 決める順)
FORM_DETAILS = ("role", "target.kind", "output", "target.source",
                "autonomous", "collect")

# 出すものの形か手がかりの選んだ値から決まる答えと, その部品の名前
FORM_PAIRS = {"output": "shapes", "target.source": "clues"}

# 選択肢を今の答えと入れたデータの種類で絞る目印. どれも持たない選択肢は,
# when の条件だけで決まる (choice_fits)
CHOICE_MARKS = {"roles", "fits", "inputs"}

# バージョン 1 の場所と, バージョン 2 で移した先 (バージョン 1 の名前でも読み書きできるように)
LEGACY_KEYS = {
    "ml.predict": f"{PART}.what",
    "ml.task": f"{PART}.task", "ml.target": f"{PART}.target.column",
    "ml.positive": f"{PART}.positive",
    "ml.group_column": f"{PART}.group_column",
    "ml.split_time_column": f"{PART}.split_time_column",
    "ml.time_column": f"{PART}.time_column",
    "ml.series_by": f"{PART}.series_by",
    "ml.available_lag": f"{PART}.available_lag",
    "ml.horizon": f"{PART}.horizon", "ml.baseline": f"{PART}.baseline",
    "ml.consumer": f"{PART}.consumer",
    "ml.downstream": f"{PART}.downstream",
    "evaluation.metric": f"{PART}.evaluation.metric",
}

# バージョン 1 の場所のうち, 問いを無くした答えの場所と移した先. 移す答えが
# これだけでも, バージョン 1 からは前と同じく段を作る (移した後に捨てる)
RETIRED_LEGACY_KEYS = {
    "ml.row": f"{PART}.item", "evaluation.link": f"{PART}.evaluation.link",
}

# 問いを無くした答えの場所 (どこにも読まれない答え. 読むときに捨てる).
# バージョン 1 の場所 (ml.row, evaluation.link) も含める. 運用の節は問いが
# 1 つも残らないので, 節ごと捨てる
RETIRED_KEYS = (
    "ml.row", "evaluation.link", "data.missing", "verification.method",
    "verification.backtest", "verification.holdout", "verification.trial",
    "operation"
)

# 問いを無くした答えの, 段の中の場所
RETIRED_PART_KEYS = ("item", "evaluation.link", "data.missing")

# 意思決定の型ごとの損得と制約の項目 (True は要る項目. ML-Inference の形).
# search は問いの選択肢 (DECISION_TYPES) には無い. move は ML-Inference に
# まだ無いので, 推論の受け渡しには渡さない
DECISION_FIELDS = {
    "quantity": {"under_cost": True, "over_cost": True, "stock": False,
                 "step": False},
    "select": {"value": True, "cost": True, "effect": True,
               "budget": False, "budget_cost": False},
    "triage": {"miss_cost": True, "false_alarm_cost": True,
               "capacity": False},
    "move": {"tolerance": True, "failure_cost": True},
    "none": {},
    "treat": {"budget": True},
    "price": {"candidates": True, "max_change": True},
    "order": {"shortage_cost": True, "holding_cost": True,
              "max_order": True},
    "search": {"k": True, "max_latency_ms": False},
}

# 意思決定の型ごとの, 数の並びで書く項目 (値段の候補の変える割合)
DECISION_LISTS = {"price": ("candidates",)}

# 意思決定の項目ごとの下限 (件数の項目は整数. 列の名前で書いた項目は範囲を
# 見ない). 効果は書き方で変わるので別 (decision_range の効果の範囲)
DECISION_MINIMUMS = {
    "under_cost": 0, "over_cost": 0, "stock": 0, "step": 0, "value": 0,
    "cost": 0, "budget": 0, "budget_cost": 0, "miss_cost": 0,
    "false_alarm_cost": 0, "capacity": 0, "max_change": 0,
    "shortage_cost": 0, "holding_cost": 0, "max_order": 0, "k": 1,
    "max_latency_ms": 0, "tolerance": 0, "failure_cost": 0,
}
DECISION_INTEGERS = ("budget", "capacity", "k")

# 意思決定の型ごとの, 選んで書く項目と選択肢 (ML-Inference の形). 対象を選ぶ
# 型の効果の渡し方 (share は防げる割合, uplift は行動したときとしないときの
# 当たりの確率の差) と, uplift の向き
DECISION_OPTIONS = {
    "select": {"effect_kind": ("share", "uplift"),
               "effect_goal": ("reduce", "raise")},
}

# 選んで書く項目の値の名前 (要約の文に使う)
OPTION_NAMES = DECISION_OPTION_NAMES

# エラーの文に出す問いの題 (損得と制約, 今のやり方, 要因と施策)
DECISION_TITLE = BY_ID["action.decision"]["title"]
CURRENT_TITLE = BY_ID["action.current"]["title"]
LEVERS_TITLE = BY_ID["decomposition"]["title"]

# 桁区切りのカンマ付きの数 (1,200,000 など)
GROUPED_NUMBER = re.compile(r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$")

# 数の並びを半角のカンマ以外で区切った目印 (読点, 全角のカンマ, 空白)
OTHER_SEPARATORS = re.compile(r"[、，\s]")

# 数として読まない文字 (無限大と非数)
NOT_NUMBERS = {"nan", "inf", "+inf", "-inf", "infinity", "-infinity"}

# 意思決定の型の名前
DECISION_NAMES = {
    "quantity": "量を決める", "select": "対象を選ぶ",
    "triage": "振り分ける", "move": "位置を決めて動かす",
    "none": "意思決定しない",
    "treat": "効果の上位から配る", "price": "利益が最も大きい値段を選ぶ",
    "order": "損の比で発注の数を決める",
    "search": "近い順に上位 K 件を返す",
}


def now_text() -> str:
    """
    今の時刻を, 時差付きの ISO 8601 の文字列で返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    text: str
        秒までの時刻
    """
    # 手元の時差付き
    text = datetime.now().astimezone().isoformat(timespec="seconds")

    return text


def new_problem(name: str) -> dict:
    """
    空の問題の設定を作る関数

    Parameters
    ----------
    name: str
        問題の名前

    Returns
    ----------
    problem: dict
        バージョンと名前と時刻だけを持つ問題の設定
    """
    # 名前の空はエラー
    if not str(name).strip():
        raise ValueError("問題の名前を書いてください。")
    stamp = now_text()
    problem = {"format_version": FORMAT_VERSION, "name": str(name).strip(),
               "created_at": stamp, "updated_at": stamp}

    return problem


def get_value(problem: dict, key: str) -> Any:
    """
    問題の設定の項目の値を, 点でつないだ場所から返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        項目の場所 (issue.kpi.name など)

    Returns
    ----------
    value: Any
        値 (無ければ None)
    """
    # 辞書の順のたどり (並びは番号で). バージョン 2 ではバージョン 1 の名前は移した先
    key = current_key(problem, key)
    value: Any = problem
    for part in key.split("."):
        if isinstance(value, list) and part.isdigit():
            if int(part) >= len(value):
                return None
            value = value[int(part)]
            continue
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]

    return value


def current_key(problem: Any, key: str) -> str:
    """
    バージョン 1 の項目の場所を, バージョン 2 の問題の設定での場所にする関数

    Parameters
    ----------
    problem: Any
        問題の設定
    key: str
        項目の場所

    Returns
    ----------
    resolved: str
        バージョン 2 の問題の設定でバージョン 1 の名前なら移した先, 他はそのまま
    """
    # バージョン 1 の問題の設定はバージョン 1 の場所のまま
    version = problem.get("format_version") if isinstance(
        problem, dict
    ) else None
    resolved = key
    if key in LEGACY_KEYS and version != 1:
        resolved = LEGACY_KEYS[key]

    return resolved


def set_value(problem: dict, key: str, value: Any) -> None:
    """
    問題の設定の項目に, 点でつないだ場所で値を入れる関数

    値が None なら項目を消す

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    key: str
        項目の場所
    value: Any
        値

    Returns
    ----------
    None
    """
    # 消す場合は, 空になった親の辞書も消去. 次が番号なら並び (役割).
    # バージョン 2 ではバージョン 1 の名前は移した先
    parts = current_key(problem, key).split(".")
    if value is None:
        remove_value(problem, parts)
        return
    node: Any = problem
    for part, following in zip(parts[:-1], parts[1:]):
        empty: Any = [] if following.isdigit() else {}
        node = child_of(node, part, empty)
    if isinstance(node, list):
        child_of(node, parts[-1], None)
        node[int(parts[-1])] = value
    else:
        node[parts[-1]] = value


def child_of(node: Any, part: str, empty: Any) -> Any:
    """
    辞書か並びの子を, 無ければ空のものを入れて返す関数

    Parameters
    ----------
    node: Any
        辞書か並び (書き換える)
    part: str
        項目の名前か並びの番号
    empty: Any
        無いときに入れる空の辞書か並び

    Returns
    ----------
    child: Any
        子

    Raises
    ----------
    ValueError
        並びの中で, 番号でない名前か, 辞書でない要素の場合
    """
    # 並びは番号まで空の辞書で伸長. 番号でない名前と, 手で書いた辞書で
    # ない要素はエラー (黙って置き換えないため)
    if isinstance(node, list):
        if not part.isdigit():
            raise ValueError(f"並びの中の {part} は番号ではありません。")
        index = int(part)
        while len(node) <= index:
            node.append({})
        if empty is not None and not isinstance(node[index], type(empty)):
            raise ValueError(
                f"並びの {index} 番目が辞書でないので、答えを入れられません。"
            )
        child = node[index]
        return child
    if isinstance(node.get(part), list) and isinstance(empty, dict):
        raise ValueError(f"{part} は並びなので、次は番号で書いてください。")
    if not isinstance(node.get(part), type(empty)):
        node[part] = empty
    child = node[part]

    return child


def remove_value(node: Any, parts: list[str]) -> bool:
    """
    点でつないだ場所の項目を消し, 空になった辞書かを返す関数

    Parameters
    ----------
    node: Any
        たどる辞書か並び (書き換える)
    parts: list[str]
        項目の場所を点で分けた並び

    Returns
    ----------
    empty: bool
        消した後に node が空か
    """
    # 末端の消去と, 空になった途中の辞書と並びの消去 (並びは最後の空の
    # 要素だけを除く. 他の要素の番号を変えないため)
    head = parts[0]
    if isinstance(node, list):
        index = int(head) if head.isdigit() else len(node)
        last = index == len(node) - 1
        if last and (len(parts) == 1 or (
            isinstance(node[index], dict)
            and remove_value(node[index], parts[1:])
        )):
            node.pop()
        elif index < len(node) - 1 and len(parts) > 1 and isinstance(
            node[index], dict
        ):
            remove_value(node[index], parts[1:])
        empty = not node
        return empty
    if len(parts) == 1:
        node.pop(head, None)
    elif isinstance(node.get(head), (dict, list)) and remove_value(
        node[head], parts[1:]
    ):
        node.pop(head)
    empty = not node

    return empty


def applies(problem: dict, question: dict) -> bool:
    """
    問いが今の答えのもとで要るかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        問い

    Returns
    ----------
    needed: bool
        要るか (when の条件が無いか, 満たすか)
    """
    # 条件の並びの全てで, 項目の値が等しいか, 並びに入るか, 答えたか
    #
    # - any, none, all: その中のどれかか, どれも満たさないか, 全てか
    # - content: 入力の種類が決まるか
    # - has: 複数選ぶ問いの答えに, どれかの値が入るか
    # - beside: 一緒に置いた表の, 求めるか渡す列にできる列がその数だけあるか
    # - along, goals: 点群と組にした点ごとの値と, 求めたい値の数
    # - whole: 1 件の中身の配列そのものを求めるか
    # - asks: 言語モデルに, 答えの前に読ませる列が要るか
    # - paired: アプリが式を作る課題で, 組にしたファイルのフォルダがその数だけあるか
    when = question.get("when") or []
    conditions = when if isinstance(when, list) else [when]
    needed = True
    for condition in conditions:
        if "content" in condition:
            found = content_kind_of(problem) is not None
            needed = needed and found == condition["content"]
            continue
        if "beside" in condition:
            needed = needed and (
                len(sought_columns(problem)) >= condition["beside"]
            )
            continue
        if "whole" in condition:
            needed = needed and seeks_whole(problem) == condition["whole"]
            continue
        if "paired" in condition:
            needed = needed and (
                len(paired_places(problem)) >= condition["paired"])
            continue
        if "asks" in condition:
            needed = needed and asks_first(problem) == condition["asks"]
            continue
        if "along" in condition:
            needed = needed and (
                len(point_values(problem)) >= condition["along"]
            )
            continue
        if "goals" in condition:
            needed = needed and (
                len(point_goals(problem)) >= condition["goals"]
            )
            continue
        if "all" in condition:
            needed = needed and applies(problem, {"when": condition["all"]})
            continue
        if "any" in condition or "none" in condition:
            hit = any(applies(problem, {"when": [item]})
                      for item in condition.get("any", condition.get("none")))
            needed = needed and hit == ("any" in condition)
            continue
        value = used_value(problem, condition["id"])
        if "equals" in condition:
            needed = needed and value == condition["equals"]
        elif "filled" in condition:
            needed = needed and is_answered(value) == condition["filled"]
        elif "has" in condition:
            needed = needed and isinstance(value, list) and any(
                item in condition["has"] for item in value
            )
        else:
            needed = needed and value in condition["in"]

    return needed


def used_value(problem: dict, key: str) -> Any:
    """
    聞かない問いの代わりの答え (IMPLIED) があればそれを, 無ければ答えを
    返す関数

    課題の種類を変える前に答えた損得が残っていても, 他の問いの条件や
    選択肢が変わらないように, 条件と選択肢はこの値で決める

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        項目の場所 (action.decision.type など)

    Returns
    ----------
    value: Any
        代わりの答えか, その中の項目の値. 無ければ保存されている答え
    """
    # 代わりの答えの中の項目は点でつないだ残りの場所から
    for name, item in IMPLIED.items():
        if (key == name or key.startswith(f"{name}.")) and applies(
            problem, item
        ):
            value = copy.deepcopy(item["value"])
            if key != name:
                value = get_value(value, key[len(name) + 1:])
            return value
    value = get_value(problem, key)
    if key == KEEPS_KEY and not is_answered(value):
        value = implied_keeps(
            "act" if imitates(problem) else get_value(problem,
                                                      f"{PART}.role"),
            get_value(problem, f"{PART}.autonomous")
        ) or None

    return value


def skips_payoff(problem: dict) -> bool:
    """
    課題の種類のために, 行動の損得を聞かない問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    skips: bool
        作る課題か知る課題で, 損得を聞かないか. 決める課題は役割や出力の
        ために損得を聞かない問題でも偽
    """
    skips = applies(problem, {"when": [BUILDS_OR_LEARNS]}) and not applies(
        problem, BY_ID["action.decision"]
    )

    return skips


def section_titles(problem: dict) -> dict[int, str]:
    """
    節の番号から名前を, 今の問題で聞く問いに合わせて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    titles: dict[int, str]
        節の番号から名前 (作る課題と知る課題で損得を聞かなければ, 7 の節の
        名前は損得を含まない. テンプレートを使わない問題なら, 8 の節は確かめ方. 他は
        SECTIONS と同じ)
    """
    # 損得は最後の段の答えで決まる
    problem = upgrade_problem(problem)
    if is_chained(problem):
        problem = part_problem(problem, len(parts_of(problem)) - 1)
    titles = dict(SECTIONS)
    if skips_payoff(problem):
        titles[7] = (SECTION_COMPARED if applies(
            problem, BY_ID["action.current"]
        ) else SECTION_LIMITED)

    if applies(problem, {"when": [USES_ML, FREE_ROLE]}):
        titles[8] = SECTION_CHECKED

    return titles


def worded(problem: dict, question: dict) -> dict:
    """
    問いの題と説明を, 課題の種類とテンプレートの有無に合う文にして返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        問い

    Returns
    ----------
    item: dict
        次のように題, 説明, 選択肢を替えた問い. どれも当たらなければ受け取
        ったまま

        - kind_texts, own_texts: 題と説明をその文に替える
        - 式で使うもの: 説明にデータの名前を足す
        - データを読む式の課題のデータ: 要る理由の説明にする
        - 1 件に集めるファイル, 求めたい配列: 選択肢と説明をデータに合わせる
        - 求めたい列, 点ごとの値: 選択肢を表の列と点ごとの値にする
        - 言語モデルの答えの列: 題を何を学ぶかに合わせる
        - 組にしたファイル: 題と選択肢を問題とフォルダに合わせる
    """
    # 書いた行と読んだ形を見るモジュールは, この問題の設定を読む
    from ml_quest.array_sets import (
        sets_choices, sets_help, sought_choices, sought_help
    )
    from ml_quest.array_times import stacked_title
    from ml_quest.compose_role import needed_keys, waiting_names

    # 種類を答えていない問題では, 何かを決める課題の文 (元の文) のまま
    texts = question.get("kind_texts", {}).get(
        str(get_value(problem, "issue.kind"))
    )
    if "own_texts" in question and applies(problem, {"when": FREE_ROLE}):
        texts = {**(texts or {}), **question["own_texts"]}
    item = {**question, **texts} if texts else question
    # 段の比べる相手の文 (PART_CURRENT_TEXTS) は, 識別子を持たない
    if question.get("id") == NAMES_KEY and (
        get_value(problem, "data.source")
    ):
        given = names_text(content_kind_of(problem),
                           get_value(problem, "information.columns"),
                           get_value(problem, "data.shapes"))
        item = {**item, "help": item["help"] + given}
    elif question.get("id") == "data.source" and needed_keys(problem):
        item = {**item, "help": READING_HELP.format(
            check=waiting_text(waiting_names(problem))
        )}
    elif question.get("id") == STACKED:
        item = {**item, "title": stacked_title(problem)}
    elif question.get("id") == SETS:
        item = {**item, "choices": sets_choices(problem, item["choices"]),
                "help": sets_help(problem, item["help"])}
    elif question.get("id") == SOUGHT:
        item = {**item, "choices": sought_choices(problem),
                "help": sought_help(problem, item["help"])}
    elif question.get("id") == SOUGHT_COLUMN:
        item = {**item, "choices": [
            {"value": column, "label": label}
            for column, label in sought_columns(problem).items()
        ]}
    elif question.get("id") == POINT_GOALS:
        item = {**item, "choices": [{"value": column, "label": column}
                                    for column in point_values(problem)]}
    elif question.get("id") == PAIRED:
        item = {**item, **PAIRED_TEXTS.get(str(paired_kind(problem)), {}),
                "choices": [{"value": label, "label": label}
                            for label in paired_places(problem)]}
    elif question.get("id") == REPLY:
        item = {**item, "title": REPLY_TITLES.get(
            tuned_kind(problem) or "", item["title"]
        )}

    return item


def waiting_text(names: list[str]) -> str:
    """
    データを入れると確かめることを, 画面の文で返す関数

    Parameters
    ----------
    names: list[str]
        入れるデータの名前とみなすもの (compose_role の waiting_names)

    Returns
    ----------
    text: str
        画面の文 (確かめる名前が無ければ空)
    """
    text = (f"データを入れると、書いた名前 ({'、'.join(names)}) がデータにあるか"
            "を確かめます。") if names else ""

    return text


def ahead_help(problem: dict, question: dict, choices: list[dict]) -> str:
    """
    先の値を当てる問題で, 今のやり方の列をどの行から読むかの文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        問い (ahead_help の文を持つもの)
    choices: list[dict]
        今の問題で選べるもの (choices_of)

    Returns
    ----------
    text: str
        当てる期を入れた ahead_help の文. 先の値を当てない問題か, 列を
        選べない問題なら空
    """
    # 時系列の予測で何期先かを答え, 列で書ける問題だけ
    text = ""
    ahead = active_value(problem, f"{PART}.horizon")
    if ahead and any(item["value"] == "column" for item in choices):
        ranged = active_value(problem, f"{PART}.horizon_mode") == "range"
        text = question["ahead_help"].format(
            ahead=f"1〜{ahead}" if ranged and ahead != 1 else ahead
        )

    return text


def choices_of(problem: dict, question: dict) -> list[dict]:
    """
    問いの選択肢を, 今の答えのもとで選べるものに絞って返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        問い

    Returns
    ----------
    choices: list[dict]
        値と説明の並び (出力の形と指標は役割, 正解の種類, タスクに合う
        ものだけ. 同じ値は最初のもの). 指標は意味の文 (note) も持つ
    """
    # 読んだ形を見るモジュールは, この問題の設定を読む
    from ml_quest.array_times import stacked_label

    # 今の答えに合う選択肢. 意思決定の型と今のやり方の書き方は欄も. 今の
    # やり方の書き方は, 答えた意思決定の型に使えるものだけ
    choices: list[dict] = []
    decision = used_value(problem, "action.decision")
    kind = decision.get("type") if isinstance(decision, dict) else None
    for choice in question.get("choices", []):
        if not choice_fits(problem, choice) or choice["value"] in [
            item["value"] for item in choices
        ] or not form_allows(problem, question["id"], choice["value"]):
            continue
        if "decisions" in choice and kind in DECISION_NAMES and (
            kind not in choice["decisions"]
        ):
            continue
        # 指標の選択肢には, 結果を読む画面と同じ意味の文 (範囲と, 上限に
        # 届かない文を含む)
        # 役割には, テンプレートが使わない答えと, テンプレートに足りないもの
        note = (metric_note(choice["value"], problem)
                if "note" in choice else None)
        if question["id"] == f"{PART}.role":
            note = role_note(problem, choice["value"])
        label = template_label(problem, question["id"], choice["value"])
        if question["id"] == STACKED:
            label = stacked_label(problem, choice["value"])
        choices.append(
            {"value": choice["value"], "label": label or choice["label"]}
            | ({"fields": copy.deepcopy(choice["fields"])}
               if "fields" in choice else {})
            | ({"note": note} if note is not None else {})
        )

    return choices


def holds_captures(problem: dict) -> bool:
    """
    カメラの位置と深度のある撮影のデータを入れているかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    held: bool
        全てに深度のある撮影のフォルダか, 撮影と点群の対を書き出した
        データセットを入れているか
    """
    # 書き出したデータセットは正解の種類で中身を見分ける
    loader = get_value(problem, "data.loader")
    lacking = get_value(problem, "data.missing_depth")
    held = (loader == "capture" and not lacking) or (
        loader == "items"
        and get_value(problem, f"{PART}.target.kind") == "point_cloud"
    )

    return held


def holds_graphs(problem: dict) -> bool:
    """
    頂点と辺のグラフのデータを入れているかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    held: bool
        グラフのデータを入れているか. グラフから学ぶテンプレートはまだ無いので, True な
        ら, ほかの答えにかかわらず, 式で組み立てる道だけがある
    """
    held = content_kind_of(problem) == "graph"

    return held


def form_answers(problem: dict) -> dict:
    """
    課題の形の部品の答えを, 部品の名前ごとに返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    answers: dict
        部品の名前 (form.py の AXES と traits) から答え. 無ければ None (成果物
        は役割から決まるもの). 入力データは, グラフを入れていれば答えにかかわら
        ずグラフ. GIVEN は選んでいなくてもあると分かるもの, SHORT は入れた
        データに足りないもの
    """
    # 部品の名前は段の中の項目の名前と同じ
    answers = {axis: used_value(problem, f"{PART}.{axis}")
               for axis in (*AXES, "traits")}
    if holds_graphs(problem):
        answers["materials"] = ["graph"]

    # 入力データに選んでいなくても, 環境で試して集めるか, 環境の登録名を答えていれば
    # あると分かる環境と, 入れたデータから分かる, カメラの位置と深度のある撮影
    given = []
    if active_value(problem, f"{PART}.collect") in IN_ENVIRONMENT or (
        is_answered(active_value(problem, f"{PART}.env_id"))
    ):
        given.append("environment")
    if holds_captures(problem):
        given.append("capture")
    if given:
        answers[GIVEN] = {"materials": given}

    # 入力データに撮影を選んでいても, 入れた撮影に深度が無ければ, 足りないもの
    count = get_value(problem, "data.missing_depth")
    if count:
        answers[SHORT] = {"materials": {
            "capture": f"入れた撮影のうち {count} 件には深度が無いので"
        }}

    return answers


def form_values(
    problem: dict, key: str, also: bool = True
) -> Optional[list]:
    """
    テンプレートに渡す細かい答えのうち, 課題の形から選べる値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)
    key: str
        問いの識別子
    also: bool = True
        自動では入れないが選べる値 (テンプレートの表の also) も含めるか

    Returns
    ----------
    values: Optional[list]
        選べる値の並び. テンプレートを決める部品に答え切っていないか, 部品で
        絞らない問いなら None
    """
    # テンプレートを決める部品の全てに答えるまでは絞らない (役割から答えた問題の
    # 答えを, 部品に答える途中で消さないため)
    name = key.removeprefix(f"{PART}.")
    if name == "role" and holds_graphs(problem):
        # どう答えても合うテンプレートが無いので, 答え終わるのを待たない
        values = list(FREE_ROLES)
        return values
    if name not in FORM_DETAILS or not all(
        is_answered(used_value(problem, f"{PART}.{axis}"))
        for axis in DECIDING
    ):
        return None
    answers = form_answers(problem)
    role = get_value(problem, f"{PART}.role")
    kept = is_answered(get_value(problem, KEEPS_KEY))
    if name == "role":
        values = list(dict.fromkeys(
            ([] if kept or role is None else [role])
            + [item["role"] for item in near_templates(answers)]
            + list(FREE_ROLES)
        ))
        return values
    moving = picks_behavior(problem)
    if not kept and not moving:
        return None

    # 選んだ役割のテンプレート. 答えの全てを使うテンプレートがあれば, それだけ.
    # 成果物だけが違うテンプレートなら, 自分で選んだ役割の答えが消えないように,
    # 近いテンプレートの値も選べるまま. 自動で決まった役割では, 部品を答え直した
    # 後も前のテンプレートが残るので残さない
    kind = get_value(problem, f"{PART}.target.kind")
    near = [item for item in near_templates(answers)
            if role in (None, item["role"])
            and (kept or "behavior" in item["keeps"])]
    exact = [item for item in near if is_exact(item, answers)]
    chosen = get_value(problem, f"{PART}.{PART_SETTLED}") is None
    templates = near if chosen and any(
        derived_values(item, answers) for item in exact
    ) else exact or near

    # 役割の値が同じ効果の見積もりと強化学習は, 画面に出ている名前のほうだけ
    if role is not None and len(policy_answers(templates)) > 1:
        shown = policy_answers(fitting_rows(problem, role))
        templates = role_rows(role, shown.pop() if len(shown) == 1 else None,
                              templates)

    # 答えた正解の種類のテンプレート. 自動で入れる値は答えの全てに合うテンプレートから
    templates = [item for item in templates if name == "target.kind"
                 or kind is None or item["kind"] in (None, kind)]
    if not also:
        templates = [item for item in templates
                     if is_exact(item, answers)] or templates

    # 出力の形は出すものの形, 正解の出どころは手がかりで選んだものに当たる
    # 値 (当たるものが無ければ, テンプレートの受けるもの全て)
    values = []
    for template in templates:
        if name == "target.kind":
            found = [template["kind"]]
        elif name in template["answers"]:
            found = [template["answers"][name]]
        elif name in FORM_PAIRS:
            axis = FORM_PAIRS[name]
            chosen = matched_values(template, axis, answers[axis])
            found = [value for part, value in template[axis].items()
                     if not chosen or part in chosen]
        else:
            found = []
        if also:
            found = [*found, *template.get("also", {}).get(name, ())]
        values += [value for value in found
                   if value is not None and value not in values]

    return values or None


def picks_behavior(problem: dict) -> bool:
    """
    成果物が, 役割の答えから方策と分かるかを返す関数

    方策は答えとして書き込まず, 役割から補う (used_value). 役割を替えた
    ときに, 答えた覚えの無い方策が残らないため

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    behavior: bool
        観測から動作を決める役割か, そこから決まった実演をまねるテンプレートか, 強化
        学習 (続けて行動を選ぶと答えた効果の見積もり) か
    """
    role = get_value(problem, f"{PART}.role")
    behavior = role == "act" or imitates(problem) or (
        role == "effect"
        and get_value(problem, f"{PART}.autonomous") is True
    )

    return behavior


def imitates(problem: dict) -> bool:
    """
    観測から動作を決める役割から自動で決まった, 実演をまねるテンプレートかを返す関数

    このテンプレートの役割の値は予測と同じなので, 成果物に答えていないと
    きは役割を自動で決めた印だけが, 方策を残すことを覚えている

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: bool
        役割が予測で, 観測から動作を決める役割から自動で決まったか
    """
    found = (get_value(problem, f"{PART}.role") == "predict"
             and get_value(problem, f"{PART}.{PART_SETTLED}") == "act")

    return found


def policy_answers(rows: list[dict]) -> set:
    """
    テンプレートの, 続けて自分で行動を選ぶか (方策か) の答えを集める関数

    Parameters
    ----------
    rows: list[dict]
        テンプレートの行

    Returns
    ----------
    found: set
        答え (方策かを問わないテンプレートは None)
    """
    found = {row["answers"].get("autonomous") for row in rows}

    return found


def form_allows(problem: dict, key: str, value: Any) -> bool:
    """
    選択肢の値を, 課題の形から選べるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子
    value: Any
        選択肢の値

    Returns
    ----------
    allowed: bool
        選べるか (部品で絞らない問いなら True)
    """
    # 選べる値が決まる問いだけで絞る
    values = form_values(problem, key)
    allowed = values is None or value in values

    return allowed


def reading_rows(problem: dict, role: Any) -> list[dict]:
    """
    役割の近いテンプレートのうち, 入れたデータを読むものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    rows: list[dict]
        テンプレートの行 (正解の種類と, 続けて行動を選ぶか (方策か) に答えていれば,
        その答えに合うものだけ. 近いテンプレートが無ければ空)
    """
    # 正解の種類や, 続けて行動を選ぶか (方策か) まで決まっていれば, そのテンプレート
    # だけ
    kind = get_value(problem, f"{PART}.target.kind")
    templates = role_rows(role, active_value(problem, f"{PART}.autonomous"),
                          near_templates(form_answers(problem)))
    chosen = [item for item in templates if item["kind"] == kind] or templates

    # 入力データを 2 種類選んでいれば, 入れたデータを読むテンプレート
    materials = CONTENT_MATERIALS.get(content_kind_of(problem), ())
    rows = [item for item in chosen
            if set(materials) & set(item["materials"])] or chosen

    return rows


def unused_answers(problem: dict, role: Any) -> dict[str, list[str]]:
    """
    課題の形の答えのうち, 役割のテンプレートが使わないものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    left: dict[str, list[str]]
        部品の名前から, 使わない答えの並び (同じ役割のテンプレートのうち, 使わない
        答えが最も少ないもの. 答えていない部品は入れない. 近いテンプレートが
        無ければ空)
    """
    # 足りないものがあるテンプレートは, そろえば答えの全てに合うときと, 学べるテンプレートが
    # ほかに無いときだけ
    answers = form_answers(problem)
    items = reading_rows(problem, role)
    items = [item for item in items if not missing_needs(item, answers)
             or not uncovered(item, answers)] or items
    lefts = [uncovered(item, answers) for item in items]
    left = min(lefts, key=count_values, default={})

    # 役割から補った成果物は使う人の答えではないので, テンプレートを
    # 選ぶのには使っても伝えない
    if not is_answered(get_value(problem, KEEPS_KEY)):
        left = {axis: names for axis, names in left.items()
                if axis != "keeps"}

    return left


def closest_rows(problem: dict, role: Any) -> list[dict]:
    """
    役割のテンプレートのうち, 課題の形の答えに一番近いものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    rows: list[dict]
        distance が最も小さいテンプレートの行 (同じなら全て. 続けて行動を選ぶか
        (方策か) に答えていれば, その答えに合うテンプレートだけ. 近いテンプレートが無ければ,
        役割のテンプレートの全てから選ぶ)
    """
    # 「予測する」を選ぶと, 役割から補う成果物も替わる
    answers = form_answers(problem)
    if role == "predict" and not imitates(problem) and not is_answered(
        get_value(problem, KEEPS_KEY)
    ):
        answers["keeps"] = implied_keeps(role)
    chosen = role_rows(role, active_value(problem, f"{PART}.autonomous"))
    rows = [row for row in chosen if is_near(row, answers)] or chosen
    costs = [distance(row, answers) for row in rows]
    rows = [row for row, cost in zip(rows, costs) if cost == min(costs)]

    return rows


def fitting_rows(problem: dict, role: Any) -> list[dict]:
    """
    役割のテンプレートのうち, 画面の名前を決めるのに使うものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    rows: list[dict]
        効果の見積もりで, 続けて行動を選ぶか (方策か) に答えていれば, その
        答えに合うテンプレートの行. 他は課題の形に一番近いテンプレートの行
    """
    chosen = active_value(problem, f"{PART}.autonomous")
    rows = (role_rows(role, chosen) if role == "effect"
            and isinstance(chosen, bool) else closest_rows(problem, role))

    return rows


def lacking_needs(problem: dict, role: Any) -> dict[str, list[str]]:
    """
    役割のテンプレートが学習するのに要るのに, 課題の形の答えに無いものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    lacking: dict[str, list[str]]
        部品の名前から, 答えに無い値の並び (一番近いテンプレートのもの. 役割のテンプレートが
        無ければ空)
    """
    answers = form_answers(problem)
    lacking = next((missing_needs(row, answers)
                    for row in closest_rows(problem, role)), {})

    return lacking


def template_label(problem: dict, key: str, value: Any) -> Optional[str]:
    """
    選択肢の言葉がテンプレートの中身と違うときに, 代わりに出す言葉を返す関数

    方策のテンプレートは保存する役割の値が効果の見積もりと同じなので, 名前を値だけ
    では決められない. 値は変えずに, 画面の言葉だけをテンプレートに合わせる

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子
    value: Any
        選択肢の値

    Returns
    ----------
    label: Optional[str]
        テンプレートの表の labels の言葉 (言葉を替えない選択肢なら None)
    """
    # 役割の選択肢はその役割のテンプレート, 出力の形は今の役割のテンプレート
    name = key.removeprefix(f"{PART}.")
    role = value if name == "role" else get_value(problem, f"{PART}.role")
    if not isinstance(value, str) or not any(
        row["role"] == role and value in row.get("labels", {}).get(name, {})
        for row in TEMPLATES
    ):
        return None
    label = shared_label(name, value, fitting_rows(problem, role))

    return label


def role_name(problem: dict, role: Any) -> str:
    """
    役割の値から, 今の答えのもとでの画面の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    name: str
        名前 (方策のテンプレートなら「強化学習」. 知らない値はそのままの文字)
    """
    name = role_label(str(role), fitting_rows(problem, role))

    return name


def count_values(left: dict[str, list[str]]) -> int:
    """
    部品ごとの答えの数を足す関数

    Parameters
    ----------
    left: dict[str, list[str]]
        部品の名前から答えの並び

    Returns
    ----------
    count: int
        答えの数の合計
    """
    # 部品をまたいで数える
    count = sum(len(values) for values in left.values())

    return count


def role_note(problem: dict, role: Any) -> Optional[str]:
    """
    役割の選択肢に添える, テンプレートが使わない答えと足りないものの文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        役割の値

    Returns
    ----------
    note: Optional[str]
        使わない答えの文と足りないものの文 (全てを使い, 足りないものも無いか,
        テンプレートを決める部品の全てには答えていないなら None). 観測から動作を
        決める役割では, 次に答えると良い問いの文
    """
    # 観測から動作を決める役割は, 役割を選ぶ前か, 選んだ後だけ (ほかの役割に
    # 答えた問題の画面は変えない)
    if role == "act" and get_value(problem, f"{PART}.role") in (None, "act"):
        return ACT_NOTE

    # 使わない答えか足りないものがあるときだけ (成果物を今の
    # 役割から補っている間は, ほかの役割と比べても意味が無いので None)
    if form_values(problem, f"{PART}.role") is None:
        return None
    left = unused_answers(problem, role)
    unused = f"このテンプレートが使わない答え: {unused_text(left)}" if left else ""
    needs = needs_text(lacking_needs(problem, role), form_answers(problem))
    note = (f"{unused}。{needs}" if unused and needs
            else unused or needs or None)

    return note


def settled_role(problem: dict) -> Optional[str]:
    """
    課題の形の答えから 1 つに決まる役割を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    role: Optional[str]
        次のどれか. 1 つに決まらないか, テンプレートを決める部品に自分で答え
        終えていなければ None

        - 答えの全てを使うテンプレートの役割
        - 「式で組み立てる」: 言語モデルの調整と, 式の例がある動きの課題
        - 「合うテンプレートは無い」: 近いテンプレートも無く学ばない課題
    """
    # 役割から補った答えでは決めない. 観測から動作を決める役割だけは, 方策を
    # 残すと答えたのと同じ扱い (その値を持つテンプレートは無いため)
    key = f"{PART}.role"
    values = form_values(problem, key)
    if values is None or (
        get_value(problem, key) != "act"
        and not is_answered(get_value(problem, KEEPS_KEY))
    ):
        return None
    exact = {item["role"] for item in exact_templates(form_answers(problem))}

    # 式の例は成果物に自分で答えてから入れる. 役割から補った答え
    # のまま式で組み立てる役割に替えると, テンプレートがあるかを答えられなくなる
    drafted = is_answered(get_value(problem, KEEPS_KEY)) and not exact and (
        motion_kind(form_answers(problem)) is not None
    )
    if tunes_language(form_answers(problem)) or drafted:
        role = COMPOSE
    elif values == list(FREE_ROLES):
        # 学ぶ課題と, 式を解いて決められる課題では, 式で組み立てるかを自分で
        # 選ぶ
        unlearned = used_value(problem, f"{PART}.clues") == ["unlearned"]
        kept = used_value(problem, KEEPS_KEY) or []
        role = OWN if unlearned and not set(SOLVED_KEEPS) & set(kept) else None
    else:
        role = exact.pop() if len(exact) == 1 else None
        # 入力の配列が 2 種類以上あるデータでは, 1 種類しか使わないテンプレートにしない
        if role == "predict" and get_value(problem, GATHERED) is True and all(
            item["kind"] == "array"
            for item in exact_templates(form_answers(problem))
        ):
            role = COMPOSE

    return role


def talk_names(problem: dict) -> dict[str, bool]:
    """
    入れた表の, 会話 (発言の並び) の入った列の, 式で使う名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: dict[str, bool]
        式で使う名前 (列の並びの順. 会話の列が無ければ空) から, 途中からの会話
        だけが入っているか
    """
    talks, continued = (
        value if isinstance(value, list) else [] for value in (
            get_value(problem, f"data.{key}")
            for key in ("talk_columns", "continued_columns")
        )
    )
    columns = column_names(get_value(problem, "information.columns"))
    names = {name: column in continued for name, column in columns.items()
             if column in talks}

    return names


def recorded_columns(problem: dict) -> Union[Columns, Pictures, None]:
    """
    入れたロボットの実演の記録の, 式の例に入れる列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: Union[Columns, Pictures, None]
        状態と行動と実演の番号の列 (行動は, まとめた歩のうち初めの 1 歩) か, カ
        メラのある記録なら, 画像と, まとめた状態と行動の名前 (実演の記録を入れて
        いないか, 値が 1 つも無い状態か行動の列があれば None)
    """
    record = demonstrations_of(problem)
    if record.get("cameras"):
        return recorded_pictures(problem)
    names = {column: name for name, column in column_names(
        get_value(problem, "information.columns")
    ).items()}

    # 使えるデータの列の答えから外した列があれば, 記録の列に合わせられない
    sizes, rating = record.get("sizes") or {}, record.get("rating") or {}
    run = record["recipe"]["split"]["column"] if sizes else None
    if not sizes or not {run, *sizes, *rating.values()} <= set(names):
        return None
    actions = record["recipe"]["targets"][:len(record["action"]["names"])]
    columns = Columns(
        tuple(names[column] for column in record["state"]),
        tuple(names[column] for column in actions), names[run],
        {names[column]: tuple(size) for column, size in sizes.items()},
        past=chosen_count(problem, PAST, 0) or 0,
        **{key: names[column] for key, column in rating.items()},
        **numbered_task(problem)
    )

    return columns


def numbered_task(problem: dict) -> dict[str, Any]:
    """
    入れたロボットの実演の記録で, 作業ごとに違う動きを学ぶのに使う, 作業の文の列
    と文の並びを返す関数

    ほとんどの実演の文が違う記録では, 学習に出てきた文が検証用の実演に出てこない
    ので, 作業を区別しても役に立たない

    Parameters
    ----------
    problem: dict
        問題の設定 (実演の記録を入れたもの)

    Returns
    ----------
    held: dict[str, Any]
        task (式で使う名前) と tasks (番号の順の作業の文). 作業が 1 種類か,
        1 種類あたりの実演が 2 回より少ないか, 種類ごとの番号が付いていなけ
        れば空
    """
    record = demonstrations_of(problem)
    if not 2 <= record.get("tasks", 0) <= record.get("episodes", 0) / 2:
        return {}
    traits = get_value(problem, "data.shapes") or {}
    if not record.get("cameras"):
        traits = kind_columns(get_value(problem, "information.columns"),
                              traits)
    held = next((
        {"task": name, "tasks": tuple(trait["names"])}
        for name, trait in traits.items()
        if trait.get("column") == TASK_COLUMN and "names" in trait
    ), {})

    return held


def recorded_pictures(problem: dict) -> Optional[Pictures]:
    """
    入れたカメラのある実演の記録の, 式の例に入れる名前と数を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (カメラのある実演の記録を入れたもの)

    Returns
    ----------
    pictures: Optional[Pictures]
        名前と数 (名前の記録が無い前の問題の設定か, 値が 1 つも無い状態か行動の列
        があれば None)
    """
    record = demonstrations_of(problem)
    traits = get_value(problem, "data.shapes") or {}
    names = {trait["group"]: name for name, trait in traits.items()
             if "group" in trait}
    images = tuple(name for name, trait in traits.items()
                   if "camera" in trait and "goal" not in trait)
    actions = record["recipe"]["targets"][:len(record["action"]["names"])]
    run = next((name for name, column in column_names(
        get_value(problem, "information.columns")
    ).items() if column == record["recipe"]["split"]["column"]), "episode")
    kept = record.get("sizes") or {}
    if not images or ACTION not in names or not (
        {*record["state"], *actions} <= set(kept)
    ):
        return None
    sizes = {names[group]: [tuple(kept[name]) for name in columns]
             for group, columns in ((STATE, record["state"]),
                                    (ACTION, actions)) if columns}
    pictures = Pictures(
        images, names.get(STATE), names[ACTION], record["action"]["steps"],
        sizes, run, numbered_task(problem).get("task"),
        chosen_count(problem, FRAMES) or 1,
        record["state"].index(record["still"][0]) if (
            record.get("still")
        ) else None,
        tuple(name for name, trait in traits.items() if "goal" in trait),
        chosen_count(problem, PAST, 0) or 0,
        tuple(name for name, trait in traits.items() if trait.get("depth"))
    )

    return pictures


def run_names(problem: dict) -> Optional[Runs]:
    """
    計算ごとに時刻の順に並べた配列の, 式の例に入れる名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    runs: Optional[Runs]
        配列と計算の名前 (計算ごとに分けた配列だけのデータでないか, 正解の配列も
        あれば None. 計算が 1 つだけの .npy でも, 計算の名前を返す)
    """
    column, traits = scene_column(problem) or (
        next(iter(FRAME_WORDS)) if single_run(problem) else None
    ), get_value(problem, "data.shapes")
    array = CONTENT_NAMES["array"]
    if content_kind_of(problem) != "array" or not traits or (
        TARGET_NAME in traits or array not in traits
    ):
        return None
    run = next((name for name, trait in traits.items()
                if trait.get("column") == column), None)
    runs = None if column is None or run is None else Runs(array, run)

    return runs


def set_names(problem: dict) -> Optional[Sets]:
    """
    1 件に 2 種類以上の配列を集めたデータの, 式の例に入れる名前と形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sets: Optional[Sets]
        配列と, 1 件に 1 つの数の名前と形. 例のままでは学習に使えないもの
        (少しの件にしか無い名前, 件や行の番号, まだ分からない次の状態や報酬)
        は除く. 求めたい配列が決まっていないか, 形のそろわない配列があれば None
    """
    # どの配列を求めるかを決めるモジュールは, この問題の設定を読む
    from ml_quest.array_sets import (
        action_before, joined_states, sets_record
    )

    traits, main = get_value(problem, "data.shapes"), CONTENT_NAMES["array"]
    if content_kind_of(problem) != "array" or not isinstance(traits, dict):
        return None
    numbers = {name: trait for name, trait in traits.items()
               if trait.get("packed") and trait.get("shape")
               and not {"cast", "kinds", "few", "serial"} & {*trait}}

    # 1 件に 1 つの値を求めるときは, 表の列が正解
    acts = get_value(problem, "data.reading.sets.acts") is True
    sought = get_value(problem, "data.options.target" if acts
                       else "data.reading.sets.sought") or (
        get_value(problem, "data.reading.answer.name")
    )
    whole = seeks_whole(problem)
    goal = main if whole else next((
        name for name, trait in numbers.items()
        if sought and sought in (trait.get("origin"), trait["column"])
    ), TARGET_NAME)
    target = traits.get(goal) or {}
    origin = target.get("origin") or (sought if goal in numbers else None)
    others = {name: trait for name, trait in traits.items()
              if name in numbers or "material" in trait
              and not trait.get("few")}
    words = [name for name, trait in traits.items() if trait.get("packed")
             and "kinds" in trait and not trait.get("few")]
    if whole:
        # 材質のように, 場を決める条件. 記録の名前と, まとめて分ける列は新しい件で
        # は初めて見る文字になるので渡さない
        together = active_value(problem, TOGETHER)
        others |= {name: traits[name] for name in words if not (
            traits[name]["column"] == together or is_record(name)
        )}
        words = [name for name in words if name not in others]
    others.pop(goal, None)
    called = {name: str(trait.get("origin") or trait.get("column") or name)
              for name, trait in {main: traits.get(main) or {},
                                  **others}.items()}

    # 動作をした後で分かる値は動作を決めるときにも, その結果を予測するときにも使えない
    action = action_before(sets_record(problem))
    joined = [name for origin in joined_states(problem) for name in others
              if called[name] == origin]
    later = [name for name in others if action and is_later(called[name])]
    columns = get_value(problem, "data.reading.counters") or []
    counters = [name for name, trait in traits.items()
                if name != goal and trait.get("column") in columns]
    held = {**({} if whole else {main: traits.get(main) or {}}), **{
        name: trait for name, trait in others.items()
        if name not in (*later, *counters, *joined)
    }}
    if not origin or not held or not all(
        trait.get("shape") for trait in (*held.values(), target)
    ):
        return None
    # 次の状態と組の, 今の状態
    pairs = dict(state_pairs([*called.values(), str(origin)]))
    goals = {goal: str(origin), **{name: called[name] for name in joined}}
    stays = [
        (name, stay_of(state, held[state]["shape"], traits[name]["shape"]))
        for name, title in goals.items() for state in held
        if called[state] == pairs.get(title)
    ]
    sets = Sets(
        tuple((name, tuple(trait["shape"])) for name, trait in held.items()),
        tuple(called[name] for name in held),
        goal, str(origin), tuple(traits),
        tuple(name for name, trait in {**held, goal: target}.items()
              if trait.get("complex")), padded_target(traits, goal),
        tuple(target["shape"]), integers_of(problem),
        tuple(name for name in later if name not in joined), action or "",
        tuple(counters), tuple(words),
        tuple((name, called[name]) for name in joined),
        tuple(pair for pair in stays if pair[1] is not None)
    )
    sets = None if {*traits} & {*made_names(sets)} else sets

    return sets


def sought_columns(problem: dict) -> dict[str, str]:
    """
    求めたい列の問いの選択肢を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: dict[str, str]
        問いの値から, 選択肢の言葉 (placed_columns の列と, 1 件が 1 つの配列なら, 条
        件の列から場を求める課題で選ぶ, 配列そのもの. 正解の配列もあるか, 同じ名前の
        列があれば入れない)
    """
    main, traits = CONTENT_NAMES["array"], get_value(problem, "data.shapes")
    columns = {column: column for column in placed_columns(problem)}
    if columns and content_kind_of(problem) == "array" and (
        "shape" in traits.get(main, {}) and TARGET_NAME not in traits
        and main not in columns
    ):
        columns[main] = WHOLE_LABEL

    return columns


def seeks_whole(problem: dict) -> bool:
    """
    1 件の中身の配列そのものを, 条件の値から求めるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    whole: bool
        1 種類だけの配列を求めたい配列に選んだか, 名前で正解と分かるか, 求めたい列
        の問いで配列そのものを選んでいれば True
    """
    # 式で組み立てる課題かを決めるモジュールは, この問題の設定を読む
    from ml_quest.compose_role import is_composed

    if content_kind_of(problem) != "array" or not is_composed(problem):
        return False
    main = CONTENT_NAMES["array"]
    chosen = get_value(problem, SOUGHT_COLUMN) == main and (
        main in sought_columns(problem)
        and applies(problem, BY_ID[SOUGHT_COLUMN])
    )
    named = get_value(problem, "data.reading.answer.whole") is True
    whole = chosen or (
        (named or get_value(problem, "data.reading.sets.alone") is True)
        and get_value(problem, "data.reading.sets.acts") is not True
        and get_value(problem, f"data.shapes.{TARGET_NAME}") is None
    )

    return whole


def whole_names(problem: dict) -> Optional[Sets]:
    """
    表の列に書いた条件から, 1 件の中身の配列を求める課題の, 式の例に入れる名前と形を
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sets: Optional[Sets]
        条件の列と, 求めたい配列の名前と形 (求めたい列の問いで配列を選んでいないか,
        渡せる列が無ければ None). 同じ条件の件をまとめて分ける列も, 番号でなければ,
        場を決める条件なので渡す
    """
    columns, main = placed_columns(problem), CONTENT_NAMES["array"]
    if not columns or not seeks_whole(problem):
        return None
    traits = get_value(problem, "data.shapes")
    chosen = get_value(problem, JOINED_COLUMNS) or [*columns]
    together, trait = active_value(problem, TOGETHER), traits[main]
    given = {name: column for column, name in columns.items()
             if column in chosen and not (column == together and (
                 "kinds" in traits[name] or is_counter(column)
             ))}
    sets = Sets(
        tuple((name, tuple(traits[name].get("shape") or (1,)))
              for name in given), tuple(given.values()), main, WHOLE_NAME,
        tuple(traits), (main,) if trait.get("complex") else (),
        padded_target(traits, main), tuple(trait["shape"]),
        integers_of(problem)
    )
    sets = sets if given and {*traits}.isdisjoint(made_names(sets)) else None

    return sets


def sets_drafted(problem: dict) -> Optional[Sets]:
    """
    配列の全てから 1 つを求める式の例に入れる, 名前と形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sets: Optional[Sets]
        表の列から求めるなら whole_names, ほかは set_names の結果
    """
    sets = whole_names(problem) or set_names(problem)

    return sets


def seen_integers(problem: dict) -> tuple[Any, Any, Any, Any, Any, Any]:
    """
    正解の配列か, 求めたい 1 件に 1 つの値に入っている, 整数の記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    seen: tuple[Any, Any, Any, Any, Any, Any]
        正解の元の名前, 値の数, 種類の番号に見えるかの guess, 0 から始まらなければ一
        番小さい値の first, 数えない所の番号の blank, 1 件ごとに 1 が 1 つだけの並び
        かの marks (整数だけの正解でなければ, 名前のほかは None)
    """
    whole = seeks_whole(problem)
    target = f"data.shapes.{CONTENT_NAMES['array'] if whole else TARGET_NAME}"
    name = get_value(problem, f"{target}.origin")
    record = get_value(problem, f"{target}.integers")
    if record is None:
        record = get_value(problem, "data.reading.sets.integers") or (
            get_value(problem, "data.reading.answer.integers")
        )
        name = (record or {}).get("name") or name
    record = record if isinstance(record, dict) else {}
    seen = name, *(
        record.get(key)
        for key in ("count", "guess", "first", "blank", "marks")
    )

    return seen


def integers_of(problem: dict) -> Optional[Integers]:
    """
    正解に入っている, 0 以上の整数の記録と答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    integers: Optional[Integers]
        値の数と, 種類の番号とみなすか (答えていなければ, データを入れたときに見分
        けた結果. 整数だけの正解でなければ None)
    """
    _, count, guess, first, blank, marks = seen_integers(problem)
    if count is None:
        return None
    chosen = get_value(problem, INTEGERS) or guess
    integers = integers_from({
        "count": count, "first": first, "blank": blank, "marks": marks
    }, chosen == CLASSES)

    return integers


def fill_integers(problem: dict, before: dict) -> None:
    """
    正解の整数が何を表すかの問いに, 見分けた結果を初めの答えとして入れる関数

    Parameters
    ----------
    problem: dict
        データを入れるか, 答えを変えた後の問題の設定 (書き換える)
    before: dict
        その前の問題の設定 (同じ配列で見分けた結果も同じか, 同じデータの読み直しな
        ら, 選び直した答えと, 空にした答えを変えない)

    Returns
    ----------
    None
    """
    question = BY_ID[INTEGERS]
    seen, held = [seen_integers(data)[::2] for data in (problem, before)]
    now, past = [{get_value(data, f"data.{key}") for key in (
        "source", "origin"
    )} - {None} for data in (problem, before)]
    again = seen[0] == held[0] and None not in (seen[1], held[1])
    moved = seen != held and not (again and now & past)
    if moved:
        # 別の配列への答えは使わない
        set_value(problem, INTEGERS, None)
    asked = applies(problem, question) and (
        moved or not applies(before, question)
    )
    if asked and get_value(problem, INTEGERS) is None:
        set_value(problem, INTEGERS, seen[1])


def placed_columns(problem: dict) -> dict[str, str]:
    """
    画像などと一緒に置いた表の, 求めるか, モデルに渡す列にできる列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: dict[str, str]
        列の名前から, 式で使う名前 (2 種類以上の配列を集めた 1 件では, 求めたい配列
        を別の問いで選ぶので空)
    """
    traits = get_value(problem, "data.shapes")
    joined = isinstance(traits, dict) and (
        content_kind_of(problem) in CONTENT_WORDS
    ) and not is_answered(get_value(problem, "data.reading.sets.files"))
    columns = usable_columns(traits) if joined else {}

    return columns


def fill_sought(problem: dict, before: dict) -> None:
    """
    求めたい列の問いが新しく出るときに, ほかの答えから分かる列を入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    before: dict
        データを入れるか, 答えを変える前の問題の設定 (前から出ていた問いを空にし
        た答えは入れ直さない)

    Returns
    ----------
    None
    """
    question = BY_ID[SOUGHT_COLUMN]
    if not applies(problem, question) or applies(before, question) or (
        is_answered(get_value(problem, SOUGHT_COLUMN))
    ):
        return
    columns = placed_columns(problem)
    target = get_value(problem, f"{PART}.target.column")
    column = target if target in columns else named_column(
        get_value(problem, f"{PART}.what"), columns
    )
    set_value(problem, SOUGHT_COLUMN, column)


def forget_columns(problem: dict) -> None:
    """
    入れ替えたデータに無い列の, 求めたい列と点ごとの値と, 一緒に使う列の答えを消す関
    数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    columns = get_value(problem, "information.columns") or []
    sought = get_value(problem, SOUGHT_COLUMN)
    if is_answered(sought) and sought not in (
        *columns, *sought_columns(problem)
    ):
        set_value(problem, SOUGHT_COLUMN, None)
    chosen = get_value(problem, JOINED_COLUMNS)
    if isinstance(chosen, list):
        kept = [column for column in chosen if column in columns]
        set_value(problem, JOINED_COLUMNS, kept or None)
    chosen, held = get_value(problem, POINT_GOALS), point_values(problem)
    if isinstance(chosen, list):
        set_value(problem, POINT_GOALS,
                  [column for column in chosen if column in held] or None)
    for key in (REPLY, REFUSED):
        if get_value(problem, key) not in columns:
            set_value(problem, key, None)
    if get_value(problem, PAIRED) not in paired_places(problem):
        set_value(problem, PAIRED, None)
    chosen = get_value(problem, ASKING)
    if isinstance(chosen, list):
        set_value(problem, ASKING,
                  [column for column in chosen if column in columns] or None)


def columns_fault(problem: dict, key: str) -> Optional[str]:
    """
    求めたい列か, 一緒に使う列の答えの, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子 (SOUGHT_COLUMN か JOINED_COLUMNS)

    Returns
    ----------
    reason: Optional[str]
        選べない列を選んでいることを伝える画面の文 (直す所が無ければ None)
    """
    held, columns = get_value(problem, key), sought_columns(problem) if (
        key == SOUGHT_COLUMN
    ) else placed_columns(problem)
    chosen = held if isinstance(held, list) else [held] * is_answered(held)
    lost = [str(column) for column in chosen if column not in columns]
    reason = (
        f"{'、'.join(lost)} は画像などと一緒に使える列ではありません。使えるの"
        "は一緒に置いた表の、数の列と、同じ値が何度も出てくる文字の列です。"
        f"{'、'.join(columns)} から選んでください。"
    ) if lost else None

    return reason


def beside_names(problem: dict) -> Optional[Beside]:
    """
    画像などと一緒に置いた表の列を求める課題の, 式の例に入れる名前と形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    beside: Optional[Beside]
        1 件の中身と, 組にした配列と, 表の列の名前 (求めたい列に答えていないか,
        例に使えない列なら None). まとめて分ける列は初めて見る値で確かめるので,
        モデルに渡さない
    """
    columns, content = placed_columns(problem), content_kind_of(problem)
    sought = columns.get(get_value(problem, SOUGHT_COLUMN))
    if sought is None or not applies(problem, BY_ID[SOUGHT_COLUMN]):
        return None
    traits, main = get_value(problem, "data.shapes"), CONTENT_NAMES[content]
    chosen = get_value(problem, JOINED_COLUMNS) or [*columns]
    together = active_value(problem, TOGETHER)

    # 点ごとの値は求めたい列と同じ計算の結果のことが多いので渡さない
    paired = [name for name, trait in traits.items()
              if "material" in trait and trait.get("shape")
              and not {"few", "along"} & {*trait}]
    given = [main, *paired, *(
        name for column, name in columns.items()
        if column in chosen and name != sought and column != together
    )]
    beside = Beside(
        content, tuple((name, tuple(traits[name].get("shape") or (1,)))
                       for name in given),
        sought, int(traits[sought].get("kinds") or 0), tuple(traits),
        tuple(name for name in given if traits[name].get("complex"))
    )

    return beside


def cloud_names(problem: dict) -> Optional[Clouds]:
    """
    写真と点群の組の, 式の例に入れる名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    clouds: Optional[Clouds]
        写真と, 組にした点群の名前と, ほかの組の写真の名前 (写真を件にして, 点群を
        1 つだけ組にしたデータでなければ None)
    """
    traits = get_value(problem, "data.shapes")
    if content_kind_of(problem) != "image" or not isinstance(traits, dict):
        return None
    found = [name for name, trait in traits.items()
             if trait.get("kind") == CLOUD and trait.get("shape")]
    main = CONTENT_NAMES["image"]
    others = tuple(name for name, trait in traits.items() if name != main
                   and trait.get("kind") == "image" and trait.get("shape"))
    clouds = Clouds(main, found[0], tuple(traits), others) if (
        len(found) == 1
    ) else None

    return clouds


def point_values(problem: dict) -> dict[str, str]:
    """
    点群と組にした, 求めるか, モデルに渡す値にできる, 点ごとの値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    values: dict[str, str]
        列の名前から, 式で使う名前 (複素数と, 1 点の値の数が件ごとに違うものと, ほか
        のソフトが足す印の列のように全ての点で同じ値は入れない. 点群のデータでなけれ
        ば空)
    """
    traits = get_value(problem, "data.shapes")
    held = content_kind_of(problem) == CLOUD and isinstance(traits, dict)
    values = {
        str(trait["column"]): name for name, trait in traits.items()
        if "along" in trait and trait.get("shape")
        and not {"complex", "constant"} & {*trait}
    } if held else {}

    return values


def point_goals(problem: dict) -> list[str]:
    """
    点ごとの値のうち, 求めたいものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    goals: list[str]
        列の名前 (1 つしか無いときは, 出すものの形が点ごとの値かクラスなら, それ. 2
        つ以上あるときは, 答えたもの)
    """
    values = [*point_values(problem)]
    shapes = get_value(problem, f"{PART}.shapes")
    if len(values) == 1:
        goals = values if gives_places({"shapes": shapes}) else []
    else:
        chosen = get_value(problem, POINT_GOALS) or []
        goals = [column for column in values if column in chosen]

    return goals


def goals_fault(problem: dict) -> Optional[str]:
    """
    求めたい点ごとの値の答えの, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        選べない値を選んでいることを伝える画面の文 (直す所が無ければ None)
    """
    values = point_values(problem)
    lost = [str(column) for column in get_value(problem, POINT_GOALS) or []
            if column not in values]
    reason = (
        f"{'、'.join(lost)} は入れたデータの点ごとの値ではありません。"
        f"{'、'.join(values)} から選んでください。"
    ) if lost else None

    return reason


def fill_goals(problem: dict, before: dict) -> None:
    """
    求めたい点ごとの値の問いが新しく出るときに, 出させるものの答えにある値を入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    before: dict
        データを入れるか, 答えを変える前の問題の設定 (前から出ていた問いを空にし
        た答えは入れ直さない)

    Returns
    ----------
    None
    """
    question = BY_ID[POINT_GOALS]
    if not applies(problem, question) or applies(before, question) or (
        is_answered(get_value(problem, POINT_GOALS))
    ):
        return
    told = get_value(problem, f"{PART}.what")
    goals = [column for column in point_values(problem)
             if named_column(told, [column])]
    set_value(problem, POINT_GOALS, goals or None)


def value_names(problem: dict) -> Optional[Values]:
    """
    点ごとの値を求める課題の, 式の例に入れる名前と形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    values: Optional[Values]
        点群と, 点ごとの値と, 表の列の名前 (求めたい値が決まらないか, 点ごとのクラス
        を求めるのに, 値が番号でなければ None). 表の列は入力データに表などを選んだときだ
        け渡す
    """
    held, goals = point_values(problem), point_goals(problem)
    if not goals:
        return None
    traits, cloud = get_value(problem, "data.shapes"), CONTENT_NAMES[CLOUD]
    asked = {"dense", "map"} & {*known_values(
        "shapes", get_value(problem, f"{PART}.shapes")
    )}
    records = {held[column]: traits[held[column]].get("integers")
               for column in goals}
    if asked == {"dense"} and not all(records.values()):
        return None
    named = {name for name, record in records.items()
             if record and record["guess"] == CLASSES}

    # 値かクラスかは出すものの形の答えで決める. 両方を選んでいれば, 見分けた種類
    # の番号だけをクラスにする. 1 つも見分けられなければ, 整数だけの値を全て
    # クラスにする
    sought = [Goal(name, integers_from(record, "dense" in asked and (
        len(asked) == 1 or not named or name in named
    )) if record else None, name in named) for name, record in records.items()]
    placed, together = {}, active_value(problem, TOGETHER)
    if {*COLUMN_MATERIALS} & {*known_values(
        "materials", get_value(problem, f"{PART}.materials")
    )}:
        placed = placed_columns(problem)
    chosen = get_value(problem, JOINED_COLUMNS) or [*placed]
    values = Values(
        cloud, tuple(sought),
        tuple(name for column, name in held.items() if column not in goals),
        tuple(name for column, name in placed.items()
              if column in chosen and column != together), tuple(traits)
    )

    return values


def tuned_kind(problem: dict) -> Optional[str]:
    """
    アプリが式を作る, 言語モデルを調整する課題の, 学ぶ答えの出どころを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        form.language_kind の値 (使う人が自分で組み立てる課題と, ほかの課題なら None)
    """
    made = get_value(problem, f"{PART}.role") == COMPOSE and get_value(
        problem, f"{PART}.{PART_DRAFTED}") in LANGUAGE_NAMES
    kind = language_kind(form_answers(problem)) if made else None

    return kind


def spoken_columns(problem: dict) -> dict[str, bool]:
    """
    会話の入った列の, 表での名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    spoken: dict[str, bool]
        列の名前から, 途中からの会話だけが入っているか
    """
    names = column_names(get_value(problem, "information.columns"))
    spoken = {names[name]: parted
              for name, parted in talk_names(problem).items()}

    return spoken


def table_columns(problem: dict) -> list[str]:
    """
    表の列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: list[str]
        列の名前 (表を入れていなければ空)
    """
    columns = get_value(problem, "information.columns")
    columns = [*columns] if isinstance(columns, list) else []

    return columns


def asks_first(problem: dict) -> bool:
    """
    言語モデルに, 答えの前に読ませる列が要る課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    asks: bool
        要るか (文の続きを学ぶ課題と, 答えの列に会話の初めからが入っている課題なら
        False)
    """
    kind, spoken = tuned_kind(problem), spoken_columns(problem)
    learned = [get_value(problem, key) for key in (
        REPLY, *((REFUSED,) if kind == "preference" else ()))]
    answered = [column for column in learned if is_answered(column)]
    asks = bool(table_columns(problem)) and kind not in (None, "texts") and (
        not answered or any(spoken.get(column, True) for column in answered))

    return asks


def fill_words(problem: dict, before: dict) -> None:
    """
    言語モデルを調整する課題の, 式に入れる列を, 列の名前から入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    before: dict
        データを入れるか, 答えを変える前の問題の設定 (課題も列も答えの列も同じなら,
        空にした答えを入れ直さない)

    Returns
    ----------
    None
    """
    kind, past = tuned_kind(problem), tuned_kind(before)
    now, old = ([table_columns(item), spoken_columns(item),
                 get_value(item, REPLY), get_value(item, REFUSED)]
                for item in (problem, before))
    if kind is None or (kind, now) == (past, old):
        return
    columns, spoken = table_columns(problem), spoken_columns(problem)
    if past is not None and REPLY_WORDS[past] != REPLY_WORDS[kind]:
        # 学ぶ文の意味が替わるので, 前の課題の列は使わない
        for key in (REPLY, REFUSED):
            set_value(problem, key, None)
    for key, column in zip((REPLY, REFUSED),
                           guessed_reply(kind, columns, spoken)):
        if not is_answered(get_value(problem, key)):
            set_value(problem, key, column)
    reply, refused = (get_value(problem, key) for key in (REPLY, REFUSED))
    if asks_first(problem) and not is_answered(get_value(problem, ASKING)):
        # 文の答えの前に, 会話は付けられない
        set_value(problem, ASKING, guessed_asking(
            [column for column in columns if column not in (reply, refused)],
            [] if reply in spoken or refused in spoken else [*spoken]
        ) or None)
    asking = get_value(problem, ASKING) or []
    left = only_column([name for name in columns if name not in asking])
    if kind in ("answers", "distill") and reply is None and asking and (
        left not in spoken
    ):
        set_value(problem, REPLY, left)


def words_fault(problem: dict) -> Optional[str]:
    """
    言語モデルを調整する課題で, 選んだ列の組み合わせの, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    fault: Optional[str]
        画面の文 (直す所が無いか, ほかの課題なら None)
    """
    spoken = spoken_columns(problem)
    reply, refused, asking = (active_value(problem, key)
                              for key in (REPLY, REFUSED, ASKING))
    asked = [column for column in asking or [] if column in spoken]
    fault = None
    if tuned_kind(problem) is None or reply is None:
        return None
    if reply == refused:
        fault = "選ばれた答えと、選ばれなかった答えには、別の列を選んでください。"
    elif {reply, refused} & {*(asking or [])}:
        fault = "答えの列と、モデルに渡す文の列には、別の列を選んでください。"
    elif refused is not None and (reply in spoken) != (refused in spoken):
        talk, text = (reply, refused) if reply in spoken else (refused, reply)
        fault = (f"{talk} には会話が、{text} には文が入っています。2 つの答えを比べるには、"
                 "どちらも会話か、どちらも文の列にしてください。")
    elif asked and reply not in spoken:
        fault = (f"{asked[0]} には会話が入っているので、文の列の {reply} の前に読ませること"
                 f"ができません。「{BY_ID[ASKING]['title']}」で {asked[0]} を外してくだ"
                 "さい。")
    elif asked and len(asking) > 1:
        fault = (f"{asked[0]} には会話が入っているので、ほかの列とつなげられません。"
                 f"{asked[0]} だけを選ぶか、{asked[0]} を外してください。")

    return fault


def language_words(problem: dict) -> Optional[Words]:
    """
    アプリが式を作る, 言語モデルを調整する課題の, 式に入れる列とモデルを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    words: Optional[Words]
        列は式で使う名前 (要る列の答えがそろっていないか, ほかの課題なら None)
    """
    kind = tuned_kind(problem)
    names = {column: name for name, column in column_names(
        get_value(problem, "information.columns")).items()}
    reply, refused = (names.get(str(active_value(problem, key)))
                      for key in (REPLY, REFUSED))
    asking = tuple(names[column] for column in active_value(
        problem, ASKING) or [] if column in names)
    if kind is None or reply is None or asks_first(problem) and not asking or (
        kind == "preference" and refused is None
    ) or words_fault(problem) is not None:
        return None
    models = {part: active_value(problem, key) for part, key in (
        ("base", BASE_MODEL), ("teacher", TEACHER_MODEL))}
    words = Words(
        asking, reply, refused if kind == "preference" else None,
        names=tuple(names.values()),
        **{part: name for part, name in models.items() if is_answered(name)})

    return words


def paired_kind(problem: dict) -> Optional[str]:
    """
    アプリが式を作る, 組にしたファイルから学ぶ問題の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        known_kinds の PAIRED_NAMES の名前 (使う人が自分で組み立てる課題と, ほかの課
        題なら None)
    """
    name = get_value(problem, f"{PART}.{PART_DRAFTED}")
    kind = name if name in PAIRED_NAMES and (
        get_value(problem, f"{PART}.role") == COMPOSE) else None

    return kind


def paired_places(problem: dict) -> dict[str, str]:
    """
    組にしたファイルを分けたフォルダか, 場所を書いた列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    places: dict[str, str]
        名前から, 式で使う名前 (初めは件の側. 組にしたファイルから学ぶ問題でない
        か, 問題に合う種類のファイルでなければ空)
    """
    kind, traits = paired_kind(problem), get_value(problem, "data.shapes")
    content = content_kind_of(problem)
    wanted = {"画像の変換": "image", "音源分離": "audio"}.get(str(kind))
    if wanted is None or content != wanted or not isinstance(traits, dict):
        return {}
    main = CONTENT_NAMES[wanted]
    places = {str(traits[name].get("folder") or traits[name].get("column")
                  or MAIN_COLUMN): name for name in traits
              if name == main or traits[name].get("kind") == wanted}

    return places


def fill_paired(problem: dict, before: dict) -> None:
    """
    求めたい画像か, 混ざった音のフォルダを, 名前から入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    before: dict
        データを入れるか, 答えを変える前の問題の設定 (問題もフォルダも同じなら, 空に
        した答えを入れ直さない)

    Returns
    ----------
    None
    """
    now, past = ((paired_kind(held), [*paired_places(held)])
                 for held in (problem, before))
    if now == past:
        return
    if now[0] != past[0]:
        # 聞くフォルダが替わるので, 前の答えは消去
        set_value(problem, PAIRED, None)
    if now[1] and not is_answered(get_value(problem, PAIRED)):
        set_value(problem, PAIRED,
                  guessed_file(str(content_kind_of(problem)), now[1]))


def pair_names(problem: dict) -> Optional[Pairs]:
    """
    組にしたファイルから学ぶ問題の, 式の例に入れる名前と形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    pairs: Optional[Pairs]
        名前と形 (フォルダが決まらないか, 組が無ければ None)
    """
    files, chosen = paired_places(problem), get_value(problem, PAIRED)
    if len(files) < 2 or chosen not in files:
        return None
    traits = get_value(problem, "data.shapes")
    names = [files[chosen], *(name for label, name in files.items()
                              if label != chosen)]
    shapes = [tuple(traits[name].get("shape") or ()) for name in names]
    kind = str(content_kind_of(problem))
    goals, inputs = (names[:1], names[1:]) if kind == "image" else (
        names[1:], names[:1])
    if not all(shapes):
        return None
    alike = bool(get_value(problem, "data.reading.folders.alike"))
    pairs = Pairs(kind, tuple(inputs), tuple(goals), tuple(traits),
                  alike and shapes[0] == shapes[1])

    return pairs


def worded_draft(problem: dict) -> Optional[str]:
    """
    言語モデルを調整する課題の式の例を, 入れたデータに使えるときだけ返す関数

    例は表の文の列を使う. 数値の配列や画像では, 例の列の名前を書き替えても使えな
    い

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        例の名前 (form.language_kind の値. 表か文でないデータを入れているか, アプリ
        が式を作る課題で, 式に入れる列が決まっていなければ None)
    """
    made = tuned_kind(problem) is not None
    kind = language_kind(form_answers(problem)) if (
        content_kind_of(problem) in (None, "text")
        and not (made and language_words(problem) is None)
    ) else None

    return kind


def moving_draft(problem: dict) -> Optional[str]:
    """
    方策を決める課題の式の例を, 入れたデータに使えるときだけ返す関数

    例は 1 行が 1 つの時刻の表の列を使う. 数値の配列や音では, 例の列の名前を書き替え
    ても使えない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        例の名前 (form.motion_kind の値). データを入れる前と, 表か実演の記録
        ではそのまま. 写真では写真を見る例だけ. ほかのデータなら None
    """
    kind = motion_kind(form_answers(problem))
    content = content_kind_of(problem)
    used = kind in SOLVED or content is None or (
        bool(demonstrations_of(problem))
    ) or (
        kind == "pictures" and content == "image"
        and beside_names(problem) is None
    )

    return kind if used else None


def draft_kind(problem: dict) -> Optional[str]:
    """
    入れる式の例を, 役割と課題の形の答えと, 入れたデータから決める関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        例の名前 (compose_drafts を参照. 式で組み立てる役割でないか, 例のある
        課題でなければ None)
    """
    answers = form_answers(problem)
    kind = worded_draft(problem) or moving_draft(problem) or (
        FIELD_KIND if forecasts_field(answers) and run_names(problem) else None
    ) or (
        # 求めたい列に答えた課題では, 入力と正解の組の配列でも, その列を求める
        BESIDE_KIND if beside_names(problem) else None
    ) or (
        SETS_KIND if sets_drafted(problem) else None
    ) or (
        CLOUD_KIND if makes_solid(answers) and cloud_names(problem) else None
    ) or (
        VALUES_KIND if value_names(problem) else None
    ) or (
        PAIR_KIND if pair_names(problem) else None
    ) if get_value(problem, f"{PART}.role") == COMPOSE else None

    return kind


def draft_names(problem: dict) -> tuple:
    """
    式の例に入れる, データの名前と形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: tuple
        compose_drafts の example_of と placed_kind に, 例の名前か欄の次に渡すもの
    """
    names = (talk_names(problem), recorded_columns(problem),
             run_names(problem), sets_drafted(problem), beside_names(problem),
             cloud_names(problem), value_names(problem),
             language_words(problem), pair_names(problem))

    return names


def drafted_kind(problem: dict, held: Optional[dict] = None) -> Optional[str]:
    """
    「式で組み立てる」の 4 つの欄が, 手を入れていない例のままかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    held: Optional[dict] = None
        例を合わせたデータと答えを持つ問題の設定 (同じ問題なら None)

    Returns
    ----------
    kind: Optional[str]
        例の名前 (書き直してあるか, 空なら None)
    """
    kind = placed_kind({
        name: get_value(problem, f"{PART}.compose.{name}") for name in FIELDS
    }, *draft_names(held or problem))

    return kind


def place_draft(problem: dict, before: Optional[dict] = None) -> None:
    """
    「式で組み立てる」の 4 つの欄に, 課題とデータに合う式の例を入れる関数

    書いた式は消さない. 入れるのは例を入れる欄が全て空か, 前に入れた例のま
    まのときだけ. 合う例が無くなれば, 例のままの欄を空に戻す

    Parameters
    ----------
    problem: dict
        答えを入れた後の問題の設定 (書き換える)
    before: Optional[dict] = None
        データを読んだ後か, 例に入れる数か列に答えた後なら, その前の問題の設定.
        例が入るはずなのに空だった欄は自分で消したものなので入れ直さない

    Returns
    ----------
    None
    """
    fields = {name: get_value(problem, f"{PART}.compose.{name}")
              for name in FIELDS}
    past, now = [draft_names(held) for held in (before or problem, problem)]
    drafted = drafted_kind(problem, before)
    kind = draft_kind(problem)
    draft = example_of(kind, *now)
    emptied = before is not None and draft_kind(before) is not None
    if drafted is None and (emptied or any(
        is_answered(text) for name, text in fields.items()
        if name in draft or name != "uses"
    )):
        return
    if kind == drafted and (before is None or kind is None):
        return
    for name in {**example_of(drafted, *past), **draft}:
        set_value(problem, f"{PART}.compose.{name}", draft.get(name))


def settle_form(problem: dict, chosen: bool) -> None:
    """
    課題の形の答えを変えた後に, テンプレートに渡す細かい答えをそろえる関数

    答えの全てを使うテンプレートが 1 つに決まる答えは入れ, 選べなくなった答えは
    消す (同じ事を 2 回聞かず, 合わないテンプレートを書き出さないため). 近いテン
    プレートが使わない答えを含むときは, 何を使わないかを見て選んでもらうので,
    役割を自動では入れない

    Parameters
    ----------
    problem: dict
        答えを入れた後の問題の設定 (書き換える)
    chosen: bool
        役割そのものに答えた後か (自分で選んだ役割として残す)

    Returns
    ----------
    None
    """
    # 答える順で結果を変えないため, 自動で入れた役割は答えから決まらなくなった
    # ら消す. 自分で選んだ役割と, 前からの問題の役割は選べなくなったときだけ消す
    key = f"{PART}.role"
    part = next(iter(parts_of(problem)), {})
    moving = picks_behavior(problem)
    kept = ({name: get_value(problem, f"{PART}.{name}")
             for name in FORM_DETAILS} if imitates(problem) else {})
    mark = part.pop(PART_SETTLED, None)
    if mark == "act" and not chosen and moving:
        restore_act(problem)
    role = part.get("role")
    settled = settled_role(problem)
    values = form_values(problem, key)

    # 観測から動作を決める役割は, テンプレートが決まれば, そのテンプレートの役割に. 決まら
    # ない間は, 選んだ役割のまま
    rows = exact_templates(form_answers(problem))
    moved = role == "act" and settled is not None
    automatic = mark == role != "act" and not chosen
    if role is not None and (
        moved or (automatic and role != settled)
        or (values is not None and role not in values)
    ):
        set_value(problem, key, None)
        role = None
    if role is None and settled is not None:
        role = settled
        automatic = True
        set_value(problem, key, role)
    if moved and rows:
        pick_template(problem, rows)
    if automatic and role is not None:
        part[PART_SETTLED] = "act" if moved and not is_answered(
            get_value(problem, KEEPS_KEY)
        ) else role
    if role in (None, *FREE_ROLES):
        return

    # 細かい答えも, 選べないものは消し, 1 つに決まるものは入れる. 実演をまねる
    # テンプレートに決め直したときは, 選んでいた答えを戻す
    for name in FORM_DETAILS:
        place = f"{PART}.{name}"
        values = form_values(problem, place)
        if name == "role" or values is None:
            continue
        value = get_value(problem, place)
        if value is not None and value not in values:
            set_value(problem, place, None)
            value = None
        if value is None and kept.get(name) in values:
            value = kept[name]
            set_value(problem, place, value)
        usual = form_values(problem, place, also=False) or []
        if value is None and len(usual) == 1:
            set_value(problem, place, usual[0])


def restore_act(problem: dict) -> None:
    """
    観測から動作を決める役割から自動で決めたテンプレート (強化学習か, 実演をまねる
    テンプレート) を, 選んだ役割に戻す関数

    答えを変えた後に決め直すため. テンプレートから決まった答えも消す (また決まれば
    入る)

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    for name in ("autonomous", "output", "target.source", "target.kind"):
        set_value(problem, f"{PART}.{name}", None)
    set_value(problem, f"{PART}.role", "act")


def pick_template(problem: dict, rows: list[dict]) -> None:
    """
    役割を選んだ後に, 続けて自分で行動を選ぶか (方策か) の答えを, 画面に
    出した名前のテンプレートに合わせる関数

    効果の見積もりと強化学習は役割の値が同じため

    Parameters
    ----------
    problem: dict
        役割の答えを入れた後の問題の設定 (書き換える)
    rows: list[dict]
        選択肢の名前を決めたテンプレートの行 (fitting_rows の結果)

    Returns
    ----------
    None
    """
    # 強化学習でない名前を選んだときは, 前の役割で残った答えだけを消す
    key = f"{PART}.autonomous"
    if policy_answers(rows) == {True}:
        set_value(problem, key, True)
    elif get_value(problem, key) is True:
        set_value(problem, key, None)


def value_label(
    problem: dict, question: dict, value: Any
) -> Optional[str]:
    """
    選ぶ問いの答えの名前を, 絞る前の選択肢から返す関数

    今の選択肢から外れた古い答えも, 英字の値でなく名前で出すため. 同じ値の
    選択肢 (指標の loss) は今の答えに合うものを選び, 無ければ値を返す

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        問い (choices は絞る前のもの)
    value: Any
        今の答え

    Returns
    ----------
    label: Optional[str]
        選択肢の名前 (説明の括弧の前). 答えが選択肢の値でなければ None
    """
    # テンプレートごとに言葉を替える選択肢は, 画面の選択肢と同じ名前
    shown = template_label(problem, question["id"], value)
    if shown is not None:
        label = short_label({"label": shown})
        return label

    # 今の答えに合う選択肢があればその名前 (画面の選択肢と同じ). 合う
    # 選択肢が無く, 同じ値の選択肢の名前がそろわないとき (分類の
    # cross-entropy loss と他の役割の loss) は, どれの答えか分からない
    # ので値のまま
    same = [choice for choice in question.get("choices", [])
            if isinstance(value, str) and choice.get("value") == value
            and isinstance(choice.get("label"), str)]
    fitting = [choice for choice in same if choice_fits(problem, choice)]
    names = list(dict.fromkeys(choice["label"].split(" (")[0]
                               for choice in fitting or same))
    label = None if not names else names[0] if (
        fitting or len(names) == 1
    ) else value

    return label


def choice_fits(problem: dict, choice: dict) -> bool:
    """
    選択肢が今の答え (役割, 正解の種類, タスク, 正解の出どころ, 作り
    方, 方策か, 行動の損得と制約の型, 入れたデータの種類) に合うかを返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    choice: dict
        選択肢 (roles か fits を持てば絞る. inputs を持てば入れたデータの
        種類でも絞る. when を持てば, 問いの when と同じ条件で絞る)

    Returns
    ----------
    fits: bool
        合うか (答えていない項目では絞らない. ただし行動の損得と制約の
        型の目印 decisions は, 型を答えるまで合わない)
    """
    # 問いと同じ形の条件 (確認の方法を入れたデータの種類で絞るなど)
    if "when" in choice and not applies(problem, choice):
        fits = False
        return fits
    # 絞る目印の無い選択肢では, 答えとデータの種類を調べない (ほとんどの
    # 選択肢に目印が無く, 問いを並べるたびに全ての選択肢を見るため)
    if not CHOICE_MARKS & choice.keys():
        fits = True
        return fits

    # 答えた項目だけでの比較
    answers = {"role": get_value(problem, f"{PART}.role"),
               "kinds": get_value(problem, f"{PART}.target.kind"),
               "tasks": get_value(problem, f"{PART}.task"),
               "sources": get_value(problem, f"{PART}.target.source"),
               "methods": get_value(problem, f"{PART}.method")}
    autonomous = get_value(problem, f"{PART}.autonomous")
    decision = used_value(problem, "action.decision")
    decided = decision.get("type") if isinstance(decision, dict) else None
    varied = active_value(problem, f"{PART}.varied") or (
        "treat" if active_value(problem, f"{PART}.collect") == "log"
        and autonomous is not True else None
    )
    if "roles" in choice:
        fits = (answers["role"] is None
                or answers["role"] in choice["roles"]) and (
            input_fits(problem, choice)
        )
        return fits
    if not input_fits(problem, choice):
        fits = False
        return fits
    fits = "fits" not in choice or any(
        (answers["role"] is None or item.get("role") in (None,
                                                         answers["role"]))
        and all(answers[name] is None or name not in item
                or answers[name] in item[name]
                for name in ("kinds", "tasks", "sources", "methods"))
        and ("policy" not in item or not isinstance(autonomous, bool)
             or autonomous is item["policy"])
        and ("varied" not in item or varied is None
             or varied in item["varied"])
        and ("decisions" not in item or decided in item["decisions"])
        and applies(problem, item)
        for item in choice["fits"]
    )

    return fits


def input_fits(problem: dict, choice: dict) -> bool:
    """
    出力の形か正解の種類の選択肢が, 入れたデータの種類に合うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    choice: dict
        選択肢 (inputs を持てば絞る)

    Returns
    ----------
    fits: bool
        合うか (inputs が無いか, 入れたデータの種類が分からなければ True)
    """
    # 種類で絞らない選択肢では, 入れたデータの種類を調べない
    if "inputs" not in choice:
        fits = True
        return fits

    # データを入れる前と, 種類の決まらない読み込みでは絞らない
    kind = input_kind_of(problem)
    fits = kind is None or kind in choice["inputs"]

    return fits


def metric_note(
    metric: str, problem: Optional[dict] = None
) -> Optional[str]:
    """
    指標の意味の文を, 問題の設定に合う行 (METRICS) から返す関数

    同じ値の行 (loss) は役割ごとに意味の文が違うので, 問いの選択肢と同じ絞り方
    (choice_fits) で行を選ぶ. 1 つに決まらなければ, その値のどの行にも当てはま
    る文を返す. 段に分けた問題は part_problem で段を取り出してから渡す. 問題の
    設定, 学習・評価, 結論の画面が同じ文を出すように, データによっては上限に
    届かない指標には metric_range の ceiling を後ろに添える

    Parameters
    ----------
    metric: str
        指標の値 (METRICS の値, METRIC_ALIASES の別名か,
        METRIC_EXTRA_NOTES の指標)
    problem: Optional[dict] = None
        問題の設定 (段が 1 つのもの. 段が 2 つ以上なら行を選ばない)

    Returns
    ----------
    note: Optional[str]
        意味の文. 表に無い値と other は None
    """
    # 別名を値に読み替えた, 同じ値の行. 行が無ければ選べない指標の文
    value = METRIC_ALIASES.get(metric, metric)
    rows = [item for item in METRICS if item["value"] == value]
    if not rows:
        return METRIC_EXTRA_NOTES.get(value)

    # 問題の設定に合う行の文が 1 つならその文. 決まらなければ全ての行に
    # 当てはまる文 (全ての行が同じ文ならその文). 段が 2 つ以上の問題は
    # どの段の行か分からないので選ばない (choice_fits は 0 番の段を読む)
    single = problem is not None and len(parts_of(problem)) <= 1
    fitting = [item for item in rows
               if single and choice_fits(problem, item)]
    notes = {item["note"] for item in fitting}
    if len(notes) != 1:
        notes = {item["note"] for item in rows}
    note: Optional[str] = (
        next(iter(notes)) if len(notes) == 1
        else METRIC_SHARED_NOTES[value]
    )

    # 上限に届かないことがある指標は, その文を添える
    bounds = metric_range(metric, problem)
    if note is not None and bounds is not None and bounds["ceiling"]:
        note += bounds["ceiling"]

    return note


def metric_better(metric: str) -> Optional[str]:
    """
    指標の良い向きを表 (METRICS と METRIC_EXTRA_BETTER) から返す関数

    Parameters
    ----------
    metric: str
        指標の値 (METRICS の値, METRIC_ALIASES の別名か,
        METRIC_EXTRA_BETTER の指標)

    Returns
    ----------
    better: Optional[str]
        higher か lower. 表に無い値, other, 行どうしで向きが食い違う値は
        None
    """
    # 別名を値に読み替えた, 同じ値の行の向き. 行が無ければ選べない指標の向き
    value = METRIC_ALIASES.get(metric, metric)
    betters = {item["better"] for item in METRICS if item["value"] == value}
    if not betters:
        return METRIC_EXTRA_BETTER.get(value)
    better: Optional[str] = (
        next(iter(betters)) if len(betters) == 1 else None
    )

    return better


def metric_rows(metric: str, problem: Optional[dict]) -> list[dict]:
    """
    指標の値の行 (METRICS) のうち, 問題の設定に合う行を返す関数

    問題の設定が無い, 段が 2 つ以上ある, または設定に合う行が無いときは,
    その値の全ての行を返す (どの行にも当てはまる値を作るため)

    Parameters
    ----------
    metric: str
        指標の値 (METRICS の値か METRIC_ALIASES の別名)
    problem: Optional[dict]
        問題の設定 (段が 1 つのもの. 段が 2 つ以上なら行を選ばない)

    Returns
    ----------
    rows: list[dict]
        行の並び (表に無い値と other は空)
    """
    # 別名を値に読み替えた, 同じ値の行と, そのうち問題の設定に合う行
    value = METRIC_ALIASES.get(metric, metric)
    rows = [item for item in METRICS
            if item["value"] == value and value != "other"]
    single = problem is not None and len(parts_of(problem)) <= 1
    fitting = [item for item in rows
               if single and choice_fits(problem, item)]
    rows = fitting or rows

    return rows


def metric_range(
    metric: str, problem: Optional[dict] = None
) -> Optional[dict]:
    """
    指標の取りうる範囲を表 (METRICS と METRIC_EXTRA_RANGES) から返す関数

    同じ値の行 (loss) は問題の設定に合う行から引く. 1 つに決まらなければ,
    それらの行の範囲を全て含む範囲を返す

    Parameters
    ----------
    metric: str
        指標の値 (METRICS の値, METRIC_ALIASES の別名か,
        METRIC_EXTRA_RANGES の指標)
    problem: Optional[dict] = None
        問題の設定 (段が 1 つのもの. 段が 2 つ以上なら行を選ばない)

    Returns
    ----------
    bounds: Optional[dict]
        low (下限), high (上限), ceiling (データによっては上限に届かない
        ことを伝える文. 無ければ None). 表に無い値と other は None
    """
    # 行が無ければ選べない指標の範囲
    rows = metric_rows(metric, problem)
    value = METRIC_ALIASES.get(metric, metric)
    if not rows:
        extra = METRIC_EXTRA_RANGES.get(value)
        if extra is None:
            return None
        bounds: Optional[dict] = {**extra, "ceiling": None}
        return bounds

    # 行の範囲を全て含む範囲. 上限に届かない文は行で 1 つに決まるときだけ
    lows = [item["range"]["low"] for item in rows]
    highs = [item["range"]["high"] for item in rows]
    ceilings = {item.get("ceiling") for item in rows}
    bounds = {
        "low": None if None in lows else min(lows),
        "high": None if None in highs else max(highs),
        "ceiling": next(iter(ceilings)) if len(ceilings) == 1 else None,
    }

    return bounds


def metric_figures(metric: str, problem: Optional[dict] = None) -> list[str]:
    """
    指標の評価で出す図の名前の並びを表 (METRICS) から返す関数

    同じ値の行 (loss) は問題の設定に合う行から引く. 合う行が 1 つに
    決まらなければ, それらの全ての行にある図だけを返す

    Parameters
    ----------
    metric: str
        指標の値 (METRICS の値か METRIC_ALIASES の別名)
    problem: Optional[dict] = None
        問題の設定 (段が 1 つのもの. 段が 2 つ以上なら行を選ばない)

    Returns
    ----------
    figures: list[str]
        図の名前 (FIGURE_NAMES のキー) の並び. 表に無い値と other は空
    """
    # 先頭の行の並びのうち, 全ての行にある図
    rows = metric_rows(metric, problem)
    figures = [name for name in (rows[0]["figures"] if rows else [])
               if all(name in item["figures"] for item in rows)]

    return figures


def metric_recorded(problem: dict, metric: str) -> bool:
    """
    書き出すテンプレートが, 今の答えでその指標を記録するかを返す関数

    指標の表 (METRICS) の行のうち, 今の答えに合う組に recorded: False が
    無いものがあれば記録する

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つのもの. 段に分けた問題は part_problem で段を
        取り出してから渡す)
    metric: str
        指標の値 (METRICS の値か METRIC_ALIASES の別名)

    Returns
    ----------
    recorded: bool
        記録するか (表に無い値と other は False)
    """
    # 組ごとに, 問いの選択肢と同じ絞り方で合うかを見る
    value = METRIC_ALIASES.get(metric, metric)
    recorded = any(
        fit.get("recorded", True)
        and choice_fits(problem, {**item, "fits": [fit]})
        for item in METRICS
        if item["value"] == value and value != "other"
        for fit in item["fits"]
    )

    return recorded


def active_value(problem: dict, key: str) -> Any:
    """
    問いが今の答えのもとで要る場合だけ, その答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    value: Any
        答え (要らない問いの古い答えは None. 代わりの答え (IMPLIED) がある
        問いはその値)
    """
    # タスクを変えた後の時刻の列などの除外 (バージョン 1 は先にバージョン 2 へ移行)
    if isinstance(problem, dict) and problem.get("format_version") == 1:
        problem = upgrade_problem(problem)
    if is_chained(problem):
        value = chained_value(problem, key)
        return value
    key = current_key(problem, key)
    question = BY_ID.get(key)
    value = used_value(problem, key)
    implied = key in IMPLIED and applies(problem, IMPLIED[key])
    if question is not None and not implied and not applies(
        problem, question
    ):
        value = None

    return value


def reading_options(problem: dict) -> Any:
    """
    入れたデータの読み込みの設定を, 入力の文の列の答えを足して返す関数

    入力の文の列に答えた表はその列を文として読む. 問いが要らなくなったら表と
    して読む設定に戻るように, 答えは data.options に写さず読むたびに足す. 列の
    名前が違う表に入れ直したときに止まらないよう, 使えるデータの列に無い答えは
    足さない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    options: Any
        data.options の値 (無ければ None). 入力の文の列に答えているか, 表の文から
        特徴を取り出す問題なら, その列の名前を text_column に足した辞書
    """
    # 循環の import を避けるため, ここで読む
    from ml_quest.blocks import text_column_of

    # 手で崩した列の名前と, 表に無い列は足さない (確認がエラーにする)
    options = active_value(problem, "data.options")
    column = active_value(problem, TEXT_COLUMN) or text_column_of(problem)
    columns = get_value(problem, "information.columns")
    missing = isinstance(columns, list) and bool(columns) and (
        column not in columns
    )
    if isinstance(column, str) and column and not missing:
        known = options if isinstance(options, dict) else {}
        options = {**known, "text_column": column}

    return options


def held_input(problem: dict) -> dict[str, str]:
    """
    前に入れたデータの先頭の入力が, 新しい ML-EDA では正解の側になる名前なら, 入力を
    前のままにする読み込みの設定を返す関数

    入力を設定で選んでいない問題を新しい ML-EDA で読むと, 何も言わずに時刻の向きが
    入れ替わり, 書いた式の名前が別の配列を指してしまう

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    options: dict[str, str]
        input に, 前に読んだときの先頭の入力の名前. 入れ替わらない問題では空
    """
    options = get_value(problem, "data.options")
    traits = get_value(problem, "data.shapes")
    if content_kind_of(problem) != "array" or not isinstance(traits, dict) or (
        isinstance(options, dict) and options.get("input")
    ):
        return {}
    main = (traits.get(CONTENT_NAMES["array"]) or {}).get("origin")
    others = [str(trait.get("origin") or name)
              for name, trait in traits.items() if name != main]
    held = {"input": main} if isinstance(main, str) and (
        is_behind(main, others)
    ) else {}

    return held


def content_kind_of(problem: dict) -> Optional[str]:
    """
    入れたデータが 1 件の中身で学ぶ種類なら, その入力の種類を返す関数

    問いの条件, 受け渡し, 学習のスクリプトのテンプレートは全てこの値で入力の
    種類を決める

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        image (画像), text (文), audio (音声), pointcloud (点群), array
        (数値の配列) か graph (グラフ). 表と時系列と, データを入れていなければ
        None
    """
    # 実演の記録はカメラがあれば画像
    if demonstrations_of(problem).get("cameras"):
        return "image"

    # 読み込みの名前と, 表の中の文の列を文として読む設定 (入力の文の列の
    # 答えも含む)
    loader = get_value(problem, "data.loader")
    options = reading_options(problem)
    kind = CONTENT_LOADERS.get(loader) if isinstance(loader, str) else None
    if kind is None and isinstance(options, dict) and (
        options.get("text_column")
    ):
        kind = "text"
    if kind is not None:
        return kind

    # 表で, 学習に使ってよい列が目的の列でない文の列 1 つだけなら, 文として
    # 読む (データの分析の段階も同じ答えから文として読む)
    texts = get_value(problem, "data.text_columns")
    known = active_value(problem, "information.known")
    target = active_value(problem, f"{PART}.target.column")
    if isinstance(texts, list) and isinstance(known, list) and (
        len(known) == 1 and known[0] != target and known[0] in texts
    ):
        kind = "text"

    return kind


def demonstrations_of(problem: dict) -> dict:
    """
    入れた実演の記録から, 問題の設定に残したものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    record: dict
        demonstrations.demonstration_record の結果 (実演の記録を入れていなけ
        れば空)
    """
    record = get_value(problem, "data.demonstrations")
    record = (record if isinstance(record, dict) and get_value(
        problem, "data.loader"
    ) == DEMONSTRATION_LOADER else {})

    return record


def chosen_steps(problem: dict) -> Optional[int]:
    """
    答えた, 1 度に出す行動の歩数を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    steps: Optional[int]
        歩数 (答えていなければ 1. 1 以上の整数でなければ None)
    """
    steps = chosen_count(problem, AHEAD)

    return steps


def chosen_count(problem: dict, key: str, least: int = 1) -> Optional[int]:
    """
    答えなければ最も小さい数とみなす, 個数の答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子
    least: int = 1
        最も小さい数

    Returns
    ----------
    count: Optional[int]
        個数 (least 以上の整数でなければ None)
    """
    count = get_value(problem, key)
    if count is None:
        count = least
    elif not isinstance(count, int) or isinstance(count, bool) or (
        count < least
    ):
        count = None

    return count


def live_cameras(problem: dict) -> list[str]:
    """
    入れた実演の記録の, その時刻の写真を持つカメラの列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    cameras: list[str]
        目標の写真の列を除いた, カメラの列 (カメラのある記録を入れていなければ
        空)
    """
    record = demonstrations_of(problem)
    goals = record.get("goals") or {}
    cameras = [name for name in record.get("cameras") or []
               if name not in goals]

    return cameras


def read_goal(problem: dict) -> Optional[str]:
    """
    入れた実演の記録を読んだときに, 目標の写真にしたカメラの列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    camera: Optional[str]
        カメラの列 (目標の写真を付けていなければ None)
    """
    goals = demonstrations_of(problem).get("goals") or {}
    camera = next(iter(goals.values()), None)

    return camera


def chosen_goal(problem: dict) -> Optional[str]:
    """
    目標の写真にすると答えたカメラの列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    camera: Optional[str]
        カメラの列 (答えていないか, 入れた記録のカメラでなければ None)
    """
    camera = get_value(problem, GOAL)
    camera = camera if camera in live_cameras(problem) else None

    return camera


def goal_fault(problem: dict) -> Optional[str]:
    """
    答えた目標の写真にするカメラの, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        入れた記録のカメラでないことを伝える画面の文 (直す所が無ければ None)
    """
    camera = get_value(problem, GOAL)
    reason = f"{camera} は入れた記録のカメラの写真の列ではありません。" + (
        f"{'、'.join(live_cameras(problem))} から選んでください。"
    ) if is_answered(camera) and chosen_goal(problem) is None else None

    return reason


def frames_fault(problem: dict) -> Optional[str]:
    """
    答えた続けて撮った写真の枚数の, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        1 以上の整数でないか, 1 回の実演の行の数より多いことを伝える画面の文 (直
        す所が無ければ None. 実演の行の数の記録が無い前の問題の設定では, 多すぎ
        るかを見ない)
    """
    longest = (demonstrations_of(problem).get("length") or {}).get("max")
    frames = chosen_count(problem, FRAMES)
    reason = None
    if frames is None:
        reason = "続けて撮った写真の枚数は 1 以上の整数にしてください。"
    elif longest is not None and frames > longest:
        reason = (f"1 回の実演は長くても {longest:,} 行なので、続けて撮った写真は "
                  f"{longest:,} 枚以下にしてください。")

    return reason


def past_fault(problem: dict) -> Optional[str]:
    """
    答えた前の状態の行の数の, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        0 以上の整数でないか, 1 回の実演の中に前の行がそれだけ無いことを伝える画
        面の文 (直す所が無ければ None. 実演の行の数の記録が無い前の問題の設定で
        は多すぎるかを見ない)
    """
    longest = (demonstrations_of(problem).get("length") or {}).get("max")
    past = chosen_count(problem, PAST, 0)
    reason = None
    if past is None:
        reason = "前の状態の行の数は 0 以上の整数にしてください。"
    elif longest is not None and past >= longest:
        reason = (f"1 回の実演は長くても {longest:,} 行なので、前の状態は "
                  f"{longest - 1:,} 行分以下にしてください。")

    return reason


def steps_fault(problem: dict) -> Optional[str]:
    """
    答えた 1 度に出す行動の歩数が, 入れた実演の記録と合わない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reason: Optional[str]
        多すぎて読めないか, まだ読み直していないことを伝える画面の文 (合って
        いるか, 実演の記録を入れていないか, 1 以上の整数でない答えなら None)
    """
    action = demonstrations_of(problem).get("action")
    steps = chosen_steps(problem)
    if not action or steps in (None, action["steps"]):
        return None
    most = MAX_ACTIONS // len(action["names"])
    if steps > most:
        reason = (f"1 歩の行動が {len(action['names'])} 個なので、1 度に出す行動"
                  f"の歩数は {most} 以下にしてください。")
    else:
        reason = (f"データは 1 度に {action['steps']} 歩分の行動を出す形で読み"
                  f"込んであります。{steps} 歩分にするには、データを読み直して"
                  "ください。")

    return reason


def follows_demonstrations(problem: dict) -> bool:
    """
    人の実演をまねて行動を出す課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    found: bool
        役割が予測で, 手がかりに人の実演を選び, 方策を残すか動作の系列を
        出すか
    """
    answers = form_answers(problem)
    found = (active_value(problem, f"{PART}.role") == "predict"
             and "human" in (answers["clues"] or [])
             and ("behavior" in (answers["keeps"] or [])
                  or "motion" in (answers["shapes"] or [])))

    return found


def demonstration_answers(problem: dict) -> dict:
    """
    実演の記録から決まる答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    answers: dict
        問いの識別子から答え. 正解はこれからの行動, 学習に使うのはカメラと状態と
        指示の文, 分割は実演ごと. 残りの列 (実演の番号や時刻) は使ってはいけ
        ない列 (実演の記録を入れていなければ空)
    """
    record = demonstrations_of(problem)
    if not record:
        return {}
    recipe = record["recipe"]
    first, *extra = recipe["targets"]
    texts = [item["column"] for item in recipe.get("materials") or []
             if item["kind"] == "text"]
    known = [*record["cameras"], *record["state"], *texts]
    columns = get_value(problem, "information.columns") or []
    answers = {
        f"{PART}.task": recipe["task"], f"{PART}.target.column": first,
        f"{PART}.target.extra": extra,
        f"{PART}.group_column": recipe["split"]["column"],
        "information.known": known,
        "information.forbidden": [name for name in columns
                                  if name not in (*recipe["targets"], *known)]
    }

    return answers


def left_actions(problem: dict) -> list[str]:
    """
    実演をまねる課題で, 正解に入っていない行動の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: list[str]
        1 歩でも正解に無い行動の名前 (実演の記録を入れていないか, 目的変数を
        行動でない列に変えていれば空)
    """
    actions = action_columns(demonstrations_of(problem))
    first, *extra = chosen_targets(problem)
    if first not in actions or not follows_demonstrations(problem):
        return []
    names = list(dict.fromkeys(
        name for column, name in actions.items()
        if column not in (first, *extra)
    ))

    return names


def action_columns(record: dict) -> dict[str, str]:
    """
    実演の記録の, 正解にする列から, 行動の名前を引く辞書を作る関数

    Parameters
    ----------
    record: dict
        実演の記録 (demonstrations_of の結果)

    Returns
    ----------
    actions: dict[str, str]
        列の名前 (歩の順に, その中を行動の順に並べる) から行動の名前 (記録が
        空なら空)
    """
    if not record:
        return {}
    names = record["action"]["names"] * record["action"]["steps"]
    actions = dict(zip(record["recipe"]["targets"], names))

    return actions


def chosen_targets(problem: dict) -> list:
    """
    答えた正解の列を, 目的変数から順に返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    targets: list
        列の名前 (目的変数に答えていなければ, 先頭は None)
    """
    targets = [get_value(problem, f"{PART}.target.column"),
               *(get_value(problem, f"{PART}.target.extra") or [])]

    return targets


def widened_targets(problem: dict, before: dict) -> list[str]:
    """
    前の記録で選んでいた行動を, 入れ直した記録の歩数に広げた正解を返す関数

    Parameters
    ----------
    problem: dict
        新しい記録を入れた問題の設定 (正解の答えは前のまま)
    before: dict
        前の問題の設定

    Returns
    ----------
    targets: list[str]
        1 歩でも正解にしていた行動の, 新しい記録の全ての歩の列と, 選んで
        いた行動でない列 (同じ名前の行動が無ければ空)
    """
    old = action_columns(demonstrations_of(before))
    new = action_columns(demonstrations_of(problem))
    columns = get_value(problem, "information.columns") or []
    chosen = chosen_targets(problem)
    names = {old[column] for column in chosen if column in old}
    targets = [column for column, name in new.items() if name in names]
    if targets:
        targets += [column for column in chosen
                    if column in columns and column not in {*old, *new}]

    return targets


def fill_demonstrations(problem: dict, before: Optional[dict] = None) -> None:
    """
    実演をまねる課題で, 実演の記録から決まる答えを入れる関数

    使う人が決めた答えは変えない. 記録を入れ直したときは, 選んでいた行動を
    新しい歩数に広げ, 使う列と使わない列は無くなった列を外して新しく増えた
    列を足す

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    before: Optional[dict] = None
        記録を入れ直す前の問題の設定 (自動で入れた答えだけを替えるため)

    Returns
    ----------
    None
    """
    if not demonstrations_of(problem) or not follows_demonstrations(problem):
        return
    old = demonstration_answers(before) if before else {}
    found = demonstration_answers(problem)
    columns = get_value(problem, "information.columns") or []
    first, extra = f"{PART}.target.column", f"{PART}.target.extra"

    # 正解は目的変数とまとめて予測する列を 1 組として, 変えたかを見る
    chosen = chosen_targets(problem)
    if old and chosen[0] in action_columns(demonstrations_of(before)) and (
        chosen != [old[first], *old[extra]]
    ):
        same = all(name in columns for name in chosen) and (
            demonstrations_of(before)["action"]
            == demonstrations_of(problem)["action"]
        )
        kept = chosen if same else widened_targets(problem, before)
        if kept:
            found[first], *found[extra] = kept
            for key in (first, extra):
                set_value(problem, key, None)

    # 使う列と使わない列の順
    for key, value in found.items():
        current = get_value(problem, key)
        names = current if isinstance(current, list) else [current]
        gone = [name for name in names if name not in columns]
        if key.startswith("information.") and old and is_answered(
            current
        ) and current != old[key]:
            value = merged_columns(problem, before, key, value)
        elif is_answered(current) and current != old.get(key) and (
            not gone or key == f"{PART}.task"
        ):
            continue
        set_value(problem, key, copy.deepcopy(value) or None)


def merged_columns(
    problem: dict, before: dict, key: str, value: list[str]
) -> list[str]:
    """
    使う人が変えた列の答えを, 入れ直した記録の列に合わせて返す関数

    Parameters
    ----------
    problem: dict
        新しい記録を入れた問題の設定
    before: dict
        前の問題の設定
    key: str
        問いの識別子 (information.known か information.forbidden)
    value: list[str]
        新しい記録から決まる答え

    Returns
    ----------
    names: list[str]
        前の答えのうち新しい記録にもある列と, 新しく増えた列 (使わない列には,
        増えた行動の列のうち正解にしないものも)
    """
    columns = get_value(problem, "information.columns") or []
    added = [name for name in columns
             if name not in (get_value(before, "information.columns") or [])]
    if key == "information.forbidden":
        used = {*chosen_targets(problem),
                *(get_value(problem, "information.known") or [])}
        value = [name for name in columns if name not in used]
    names = [name for name in get_value(problem, key) if name in columns]
    names += [name for name in value if name in added and name not in names]

    return names or value


def forget_demonstrations(problem: dict) -> None:
    """
    実演の記録と, 記録が自動で入れた答えを消す関数 (別のデータに替えるとき)

    使う人が変えた答えは残す. 正解の列は目的変数とまとめて予測する列を
    1 組として見る

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える. 実演の記録が無ければ変えない)

    Returns
    ----------
    None
    """
    pair = {f"{PART}.target.column", f"{PART}.target.extra"}
    same = {key for key, value in demonstration_answers(problem).items()
            if get_value(problem, key) == (value or None)}
    for key in same if pair <= same else same - pair:
        set_value(problem, key, None)
    if isinstance(problem.get("data"), dict):
        problem["data"].pop("demonstrations", None)


def fill_scenes(problem: dict, before: dict) -> None:
    """
    場面や計算のフォルダを並べたデータと, カメラのある実演の記録と, 何回目の記録か
    の列がある配列で, まとめて分ける列の答えを入れる関数

    1 本の動画のコマや 1 回の計算の時刻は隣どうしがほとんど同じなので, 1 件ずつ
    分けると評価が実際より良く出る. 使う人が決めた答えと, 同じデータを読み直す
    前に空にした答えは変えない. 別のデータに替わったら, 自動で入れた答えは消す

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定 (書き換える)
    before: dict
        入れる前の問題の設定

    Returns
    ----------
    None
    """
    old, column = alike_column(before), alike_column(problem)
    current = get_value(problem, TOGETHER)
    if column == old or (is_answered(current) and current != old):
        return
    if column or current:
        set_value(problem, TOGETHER, column)


def scene_column(problem: dict) -> Optional[str]:
    """
    入れたデータの, まとめて分けると良い件の列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    column: Optional[str]
        場面や計算のフォルダを並べたデータなら, その名前の列, カメラのある実演の
        記録なら実演の番号の列 (ほかのデータなら None)
    """
    record = demonstrations_of(problem)
    column = record["recipe"]["split"]["column"] if (
        record.get("cameras")
    ) else (get_value(problem, "data.scenes") or {}).get("column")

    return column


def alike_column(problem: dict) -> Optional[str]:
    """
    入れたデータの, 値が同じ件がよく似ているので, まとめて分ける列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    column: Optional[str]
        scene_column の結果か, 無ければ, 2 回分以上ある記録の, 何回目かの列 (どちら
        も無ければ None)
    """
    runs = get_value(problem, "data.reading.runs") or {"count": 0}
    column = scene_column(problem) or (
        runs["column"] if runs["count"] > 1 else None
    )

    return column


def single_run(problem: dict) -> Optional[str]:
    """
    1 つの .npy に並べた 1 回の計算の時刻だけを入れたデータなら, 時刻の番号の列を
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    column: Optional[str]
        時刻の番号の列 (計算が 2 つ以上あるデータと, ほかのデータなら None)
    """
    column = (get_value(problem, "data.scenes") or {}).get("time")

    return column


def input_kind_of(problem: dict) -> Optional[str]:
    """
    入れたデータの種類を, 出力の形と正解の種類の選択肢を絞るために返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kind: Optional[str]
        content_kind_of の種類, table (表) か capture (多視点の撮影).
        データを入れていないか, 種類の決まらない読み込み (npy, 書き出した
        データセット) なら None
    """
    # 1 件の中身で学ぶ種類を先に (表の中の文の列を文として読む場合も)
    loader = get_value(problem, "data.loader")
    kind = content_kind_of(problem) or (
        "table" if loader == DEMONSTRATION_LOADER
        else INPUT_LOADERS.get(loader) if isinstance(loader, str) else None
    )

    return kind


def count_unit(problem: Optional[dict]) -> str:
    """
    判定の文と評価の表で数える単位を, 入れたデータの種類から返す関数

    表のデータは 1 行を, 音声や画像などのファイルは 1 件を数える (ファイル
    のデータを「行」と呼ばないため). ml_quest.verdict.verdict_of に渡す

    Parameters
    ----------
    problem: Optional[dict]
        問題の設定 (無ければ None)

    Returns
    ----------
    unit: str
        入れたデータの種類 (input_kind_of) が表か, 決まらない (データを
        入れていない, 書き出したデータセットなど) なら行 (ROW_UNIT). 他は
        件 (ITEM_UNIT)
    """
    kind = input_kind_of(problem) if isinstance(problem, dict) else None
    unit = ROW_UNIT if kind in (None, "table") else ITEM_UNIT

    return unit


def data_location(problem: dict) -> Optional[str]:
    """
    読むデータの場所を返す関数

    コピーが消えていれば元の場所 (data.origin) を使う

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    location: Optional[str]
        データの場所 (データを入れていなければ None)
    """
    # コピーが在ればそれ, 無ければ在る元の場所. 文字でない場所は無いもの
    # として扱う (確認がエラーにする)
    location = active_value(problem, "data.source")
    origin = get_value(problem, "data.origin")
    location = location if isinstance(location, str) else None
    origin = origin if isinstance(origin, str) else None
    if location and origin and not Path(location).exists() and (
        Path(origin).exists()
    ):
        location = origin

    return location


def is_answered(value: Any) -> bool:
    """
    答えが空でないかを返す関数

    Parameters
    ----------
    value: Any
        答え

    Returns
    ----------
    answered: bool
        None, 空の文字列, 空の並びと辞書でなければ True
    """
    # 0 と False は答え
    answered = value is not None and not (
        isinstance(value, (str, list, dict)) and not value
    )

    return answered


def questions(problem: dict) -> list[dict]:
    """
    問いの並びを, 今の答え, 答えたか, 要るかと一緒に返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: list[dict]
        問い (id, section, kind, multiline, ask, title, help, required,
        choices) に,
        value, answered, applies を足したものの並び. 選ぶ問いで答えが
        選択肢の値なら, その名前 (value_label) も足す. 式を書く問いには, 書
        き方の見本 (examples. write はそのまま写せる 1 行, means は意味) も
        あり, 式に書ける名前 (known. name と, 書いた行かデータの何かを表す
        text) も足す
    """
    # 式に書ける名前と, 帰着の 6 項目で要らなくなる問いは, この問題の設定を
    # 読むモジュールが作る
    from ml_quest.compose_guide import known_names, own_samples
    from ml_quest.compose_role import needed_keys, unneeded_keys
    from ml_quest.block_questions import block_questions
    from ml_quest.reduction_values import worded_keys

    # 画面に出す順 (バージョン 1 とバージョン 2 は先にバージョン 3 へ移行).
    # 段に分けた問題は段ごとに
    problem = upgrade_problem(problem)
    if is_chained(problem):
        items = chained_questions(problem)
        return items
    items: list[dict] = []
    known: Optional[list[dict]] = None
    needed = needed_keys(problem)
    unneeded = (*unneeded_keys(problem), *worded_keys(problem))
    for question in QUESTIONS:
        value = get_value(problem, question["id"])
        asked = worded(problem, question)
        item = {key: item for key, item in asked.items()
                if key not in ("when", "ask_when", "choices",
                               "title_metric", "kind_texts", "own_texts",
                               "ahead_help")}
        if question["id"] == KEEPS_KEY:
            value = used_value(problem, KEEPS_KEY)
        metric = METRIC_TITLES.get(str(get_value(
            problem, f"{PART}.evaluation.metric"
        )))
        if question.get("title_metric") and metric:
            # 英字で終わる名前 (accuracy など) は, 後ろに文字 (記号と空白で
            # ない) が続くときだけ空白を入れる
            space = " " if metric[-1:].isascii() else ""
            item["title"] = re.sub(r"この指標(?=\w)", metric + space,
                                   item["title"]).replace("この指標", metric)
        item["choices"] = choices_of(problem, asked)
        if "ahead_help" in question:
            item["help"] += ahead_help(problem, question, item["choices"])
        label = value_label(problem, asked, value)
        if label is not None:
            item["value_label"] = label
        item["value"] = copy.deepcopy(value)
        item["answered"] = is_answered(value)
        item["applies"] = applies(problem, question)
        item["required"] = item["id"] in needed or (
            item["required"] and item["id"] not in unneeded
        )
        if "examples" in item:
            item["examples"] = copy.deepcopy(item["examples"])
        if question["id"] in FORMULA_KEYS:
            # どの欄でも同じ名前を使うので, 式を読むのは 1 回にする
            if item["applies"] and known is None:
                known = known_names(problem)
            item["known"] = copy.deepcopy(known) if item["applies"] else []
        if question["id"] == USES_KEY and item["applies"]:
            item["examples"] = [*own_samples(problem), *item["examples"]]
        # 流れで問う印は ask_when の条件を満たすときだけ残す
        item["ask"] = question["ask"] and applies(
            problem, {"when": question.get("ask_when")}
        )
        items.append(item)

    return [*items, *block_questions(problem)]


def is_part_item(key: str) -> bool:
    """
    段が 1 つの問題の問いの識別子が, 段ごとの問いかを返す関数

    Parameters
    ----------
    key: str
        問いの識別子

    Returns
    ----------
    own: bool
        役割の答えか, 段の中に置く項目 (data, information) なら True
    """
    # 役割の場所と段の中の項目
    own = key.startswith(f"{PART}.") or key.split(".")[0] in PART_SECTIONS

    return own


def part_item(template: dict, index: int, problem: dict) -> dict:
    """
    段に分けた問題だけの問いを, 段の場所と今の答えで作る関数

    Parameters
    ----------
    template: dict
        問いのテンプレート (PART_NAME_QUESTION など)
    index: int
        段の番号 (段に関係のない問いは None)
    problem: dict
        問題の設定

    Returns
    ----------
    item: dict
        問い (段の場所の識別子, 今の答え, 答えたか, 要るか, 段の番号)
    """
    # 識別子の番号を段の番号に
    item = copy.deepcopy(worded(problem, template))
    item.pop("kind_texts", None)
    if index is not None:
        item["id"] = part_key(index, item["id"])
    value = get_value(problem, item["id"])
    item.setdefault("choices", [])
    item["value"] = copy.deepcopy(value)
    item["answered"] = is_answered(value)
    item["applies"] = get_value(problem, "ml.use") is True
    item["part"] = index

    return item


def link_items(problem: dict, index: int) -> list[dict]:
    """
    段のつなぎの問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号

    Returns
    ----------
    items: list[dict]
        前の段の出力の列とのつなぎと, ほかの段から受け取るもの (parts は
        選べる段の名前) の問い. つなぎは列だけを渡せる問題で, 前の段の
        出力を必ず使う課題 (must_join) なら必須
    """
    # 何でも渡せる問題では, 何も受け取らずに渡すだけの段もあるので任意に
    # し, 2 段目からは流れで聞く (列をつないだ段には聞かない). 段を並べて
    # よい課題のつなぎも, 任意にして流れで聞く
    items = []
    free = passes_any(problem)
    joined = False
    if links_columns(problem, index):
        links = part_item(PART_LINKS_QUESTION, index, problem)
        links["choices"] = link_choices(problem, index)
        # 出力の列を持たない段を指すつなぎは読まないので, 答えに数えない
        if free and isinstance(links["value"], list):
            links["value"] = links_of(problem, index, "from") or None
            links["answered"] = bool(links["value"])
        links["required"] = must_join(problem) and not free
        links["ask"] = not links["required"]
        items.append(links)
        joined = links["answered"]
    if free:
        uses = part_item(PART_USES_QUESTION, index, problem)
        uses["parts"] = [part_name(problem, other)
                         for other in range(len(parts_of(problem)))
                         if other != index]
        uses["ask"] = index > 0 and not joined
        items.append(uses)

    return items


def chained_questions(problem: dict) -> list[dict]:
    """
    段に分けた問題の問いの並びを返す関数

    課題に 1 つの問いの前半, 段ごとの問い, 課題に 1 つの問いの後半の順

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上)

    Returns
    ----------
    items: list[dict]
        問い (questions と同じ形に段の番号 part を足したもの)
    """
    # 課題に 1 つの問いは最後の段の答えで決める. 機械学習を使うかまでが前半
    count = len(parts_of(problem))
    final = part_problem(problem, count - 1)
    common = [{**item, "part": None} for item in questions(final)
              if not is_part_item(item["id"])]
    early = [item for item in common
             if item["section"] <= 4 or item["id"] in ("ml.use", "ml.reason")]
    late = [item for item in common if item not in early]

    # 段ごとの問い (段の名前, つなぎ, 段の問い, 最後でない段は比べる相手)
    middle = []
    compared = {key: text for key, text in
                worded(problem, PART_CURRENT_TEXTS).items()
                if key != "kind_texts"}
    for index in range(count):
        middle.append(part_item(PART_NAME_QUESTION, index, problem))
        middle += link_items(problem, index)
        own = questions(part_problem(problem, index))
        middle += [{**item, "id": part_key(index, item["id"]),
                    "part": index}
                   for item in own if is_part_item(item["id"])]
        if index < count - 1:
            middle += [{**item, **compared,
                        "id": chained_key(problem, index, item["id"]),
                        "part": index}
                       for item in own if item["id"] == "action.current"]

    # 最終の答えを決める段は損得の前
    names = [part_name(problem, index) for index in range(count)]
    final_part = part_item(FINAL_PART_QUESTION, None, problem)
    final_part["choices"] = [{"value": name, "label": name}
                             for name in names]
    place = next((number for number, item in enumerate(late)
                  if item["section"] >= 7), len(late))
    late.insert(place, final_part)
    items = early + middle + late

    return items


def clean_text(
    value: Any, key: str, coded: bool = False
) -> Optional[str]:
    """
    文の答えを確かめ, 前後の空白を除いて返す関数

    Parameters
    ----------
    value: Any
        答え
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題など)
    coded: bool = False
        def の関数を書ける答えか (def の中の行の字下げを残す)

    Returns
    ----------
    text: Optional[str]
        文 (空なら None)
    """
    # 数も文にする (画面からは文で来る)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"{key}は文で答えてください。")
    # 行ごとの前後の空白と, 続く空の行を除く (改行は残す)
    lines = [" ".join(line.split()) for line in str(value).splitlines()]
    if coded:
        lines = [f"{indent}{line}" for indent, line
                 in zip(kept_indents(str(value)), lines)]
    text = "\n".join(line for index, line in enumerate(lines)
                     if line or (index and lines[index - 1]))
    cleaned = text.strip() or None

    return cleaned


def clean_number(value: Any, key: str) -> Optional[Union[int, float]]:
    """
    数の答えを確かめて返す関数

    Parameters
    ----------
    value: Any
        答え (数か, 数として読める文字列)
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題など)

    Returns
    ----------
    number: Optional[Union[int, float]]
        数 (空なら None. 整数は整数のまま)
    """
    # 空の文字列は空, 真偽値は数ではない. カンマは桁区切りだけ
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    text = str(value).strip()
    if isinstance(value, bool) or text.lower() in NOT_NUMBERS or (
        "," in text and not GROUPED_NUMBER.match(text)
    ):
        raise ValueError(f"{key}は有限の数で答えてください。")
    try:
        number: Union[int, float] = float(text.replace(",", ""))
    except ValueError:
        raise ValueError(f"{key}は数で答えてください。") from None
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"{key}は有限の数で答えてください。")
    if float(number).is_integer():
        number = int(number)

    return number


def clean_names(value: Any, key: str) -> Optional[list[str]]:
    """
    文の並びの答えを確かめ, 空白を除き, 重複を除いて返す関数

    Parameters
    ----------
    value: Any
        答え (文字列の並び)
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題など)

    Returns
    ----------
    names: Optional[list[str]]
        並び (空なら None)
    """
    # 並びでなければエラー
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{key}は並びで答えてください。")
    names: list[str] = []
    for item in value:
        text = clean_text(item, key)
        if text and text not in names:
            names.append(text)
    cleaned = names or None

    return cleaned


def clean_choices(
    choices: list[dict], value: Any, key: str
) -> Optional[list[str]]:
    """
    複数選ぶ問いの答えを確かめ, 選択肢の順にそろえて返す関数

    Parameters
    ----------
    choices: list[dict]
        選択肢
    value: Any
        答え (選択肢の値か, 選択肢に無いものを自分の言葉で書いた文の並び)
    key: str
        エラーの文で項目を指す名前

    Returns
    ----------
    cleaned: Optional[list[str]]
        選択肢の値を選択肢の順に並べ, 後ろに自分の言葉の文を足した並び
        (空なら None. 選んだ順で答えのバージョンが変わらないように並べる)
    """
    # 選択肢の名前 (説明の括弧の前) をそのまま書いた答えは, その値に
    labels = {short_label(choice): choice["value"] for choice in choices}
    order = [choice["value"] for choice in choices]
    names = clean_names(value, key) or []
    names = list(dict.fromkeys(labels.get(name, name) for name in names))
    cleaned = [name for name in order if name in names] + [
        name for name in names if name not in order
    ]

    return cleaned or None


def clean_levers(value: Any) -> Optional[list[dict]]:
    """
    要因と施策の並びの答えを確認して返す関数

    Parameters
    ----------
    value: Any
        答え (cause, lever, ml を持つ辞書の並び)

    Returns
    ----------
    levers: Optional[list[dict]]
        並び (要因も手も空の行は除く. 空なら None)
    """
    # 1 行ずつの確認
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{quoted(LEVERS_TITLE)}は要因と施策の並びで"
                         "答えてください。")
    levers = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{quoted(LEVERS_TITLE)}の 1 行は、要因、施策、"
                             "機械学習で手伝うかを持つ形にしてください。")
        cause = clean_text(item.get("cause"), "「要因」")
        lever = clean_text(item.get("lever"), "「施策」")
        if not cause and not lever:
            continue
        ml = item.get("ml", False)
        if not isinstance(ml, bool):
            raise ValueError("「機械学習で手伝うか」は「はい」か「いいえ」で"
                             "答えてください。")
        levers.append({"cause": cause or "", "lever": lever or "", "ml": ml})
    cleaned = levers or None

    return cleaned


def clean_decision(value: Any) -> Optional[dict]:
    """
    意思決定の型と損得と制約の答えを確かめて返す関数

    Parameters
    ----------
    value: Any
        答え (type と, 型ごとの項目を持つ辞書. 値は数か列の名前)

    Returns
    ----------
    decision: Optional[dict]
        意思決定 (空の項目は除く. 空なら None)
    """
    # 型と, 型ごとに知っている項目だけ
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(
            f"{quoted(DECISION_TITLE)}は辞書で答えてください。"
        )
    kind = value.get("type")
    if kind not in DECISION_FIELDS:
        raise ValueError(
            f"{quoted(DECISION_TITLE)}の型は選択肢から選んでください。"
        )
    options = DECISION_OPTIONS.get(kind, {})
    unknown = sorted(
        set(value) - {"type"} - set(DECISION_FIELDS[kind]) - set(options)
    )
    if unknown:
        names = "、".join(decision_name(kind, field) for field in unknown)
        raise ValueError(
            f"{quoted(DECISION_NAMES[kind])}には{names}を書けません。"
        )
    decision: dict = {"type": kind}
    chosen = {}
    for field, choices in options.items():
        item = value.get(field)
        if item is None or item == "":
            continue
        if item not in choices:
            raise ValueError(
                f"{decision_name(kind, field)}は選択肢から選んでください。"
            )
        chosen[field] = item
    for field in DECISION_FIELDS[kind]:
        item = value.get(field)
        if field in DECISION_LISTS.get(kind, ()):
            ratios = clean_ratios(item, decision_name(kind, field))
            if ratios is not None:
                if any(ratio <= -1 for ratio in ratios):
                    raise ValueError(
                        f"{decision_name(kind, field)}は全て -1 より"
                        "大きい数にしてください。"
                    )
                decision[field] = ratios
            continue
        decision_value = clean_amount(item, decision_name(kind, field))
        if decision_value is not None:
            check_decision_range(field, decision_value, value)
            decision[field] = decision_value
    decision.update(chosen)

    return decision


def quoted(title: str) -> str:
    """
    エラーの文で項目を指す名前を「」で囲む関数

    Parameters
    ----------
    title: str
        問いの題か項目の日本語の名前

    Returns
    ----------
    text: str
        「」で囲んだ名前 (中の「」は『』にして重ねない)
    """
    # 中の「」を『』に
    inner = title.replace("「", "『").replace("」", "』")
    text = f"「{inner}」"

    return text


def decision_name(kind: str, field: str) -> str:
    """
    意思決定の項目を, エラーの文に出す日本語の名前にする関数

    Parameters
    ----------
    kind: str
        意思決定の型
    field: str
        項目の名前

    Returns
    ----------
    name: str
        「」で囲んだ日本語の名前 (DECISION_FIELD_NAMES の名前. 型で名前の
        変わる欄は型の名前. 表に無ければ英名)
    """
    # 型で名前の変わる欄 (配る型の件数は配る数の上限) は型の名前
    label = DECISION_TYPE_FIELD_NAMES.get(kind, {}).get(
        field, DECISION_FIELD_NAMES.get(field, field)
    )
    name = quoted(label)

    return name


def check_decision_range(field: str, number: Any, value: dict) -> None:
    """
    意思決定の数の項目が範囲の中にあるかを確かめる関数

    列の名前で書いた項目は見ない. 範囲は 0 を含めて緩く決め, 0 や 1 の
    端が使えるかは問題の設定の確認 (check) が決める

    Parameters
    ----------
    field: str
        項目の名前
    number: Any
        確かめた後の値 (数か列の名前)
    value: dict
        答えの意思決定 (効果の渡し方を見る)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        数が範囲の外か, 件数が整数でない場合
    """
    # 効果は割合なら 0 から 1, 確率の差なら -1 から 1. 他は下限だけ
    if isinstance(number, str):
        return
    name = decision_name(value["type"], field)
    if field == "effect":
        low = -1 if value.get("effect_kind") == "uplift" else 0
        if not low <= number <= 1:
            raise ValueError(
                f"{name}は {low} から 1 の間の数にしてください "
                f"(今は {number})。"
            )
        return
    low = DECISION_MINIMUMS.get(field)
    if low is None:
        return
    if field in DECISION_INTEGERS and not float(number).is_integer():
        raise ValueError(
            f"{name}は整数にしてください (今は {number})。"
        )
    if number < low:
        raise ValueError(
            f"{name}は {low} 以上にしてください (今は {number})。"
        )


def clean_ratios(value: Any, key: str) -> Optional[list]:
    """
    数の並びの答え (値段の候補の変える割合, 分位点の水準) を確かめて返す
    関数

    Parameters
    ----------
    value: Any
        答え (数の並びか, カンマで区切った数の文字列)
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題など)

    Returns
    ----------
    ratios: Optional[list]
        答えの順の数の並び (空なら None)
    """
    # 文字列はカンマで区切り, 並びの要素は数だけ (列の名前は書けない)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    listed = isinstance(value, str)
    items = value.split(",") if listed else value
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"{key}は数の並びで答えてください。")
    ratios = []
    for item in items:
        number = ratio_number(item, key, listed)
        if number is None:
            raise ValueError(f"{key}に空の要素があります。")
        ratios.append(number)
    if not ratios:
        return None

    return ratios


def ratio_number(
    item: Any, key: str, listed: bool
) -> Optional[Union[int, float]]:
    """
    数の並びの 1 つの要素を数にする関数

    Parameters
    ----------
    item: Any
        要素 (数か, 数として読める文字列)
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題など)
    listed: bool
        答えがカンマで区切った文字列か

    Returns
    ----------
    number: Optional[Union[int, float]]
        数 (空なら None)
    """
    # 文字列の答えで, 数として読めない要素に読点, 全角のカンマ, 空白が入って
    # いれば, 半角のカンマ以外で区切ったので区切り方を添える (他のエラーは
    # そのまま)
    try:
        number = clean_number(item, key)
    except ValueError:
        text = str(item).strip()
        if not listed or OTHER_SEPARATORS.search(text) is None:
            raise
        try:
            float(text)
        except ValueError:
            raise ValueError(
                f"{key}は数を半角のカンマで区切って答えてください "
                "(例: 0.1, 0.5)。"
            ) from None
        raise

    return number


def clean_amount(value: Any, key: str) -> Union[int, float, str, None]:
    """
    損得の値を, 数か行ごとの列の名前として確かめる関数

    Parameters
    ----------
    value: Any
        答え (数, 数として読める文字列, 列の名前)
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題など)

    Returns
    ----------
    amount: Union[int, float, str, None]
        数か列の名前 (空なら None)
    """
    # 数として読めれば数, 読めない文字列は列の名前 (無限大と非数はエラー)
    try:
        amount: Union[int, float, str, None] = clean_number(value, key)
    except ValueError:
        text = clean_text(value, key) if isinstance(value, str) else None
        if text is None or text.lower() in NOT_NUMBERS or re.fullmatch(
            r"[\d,.+\-\s]+", text
        ) or text[0] in "+-.":
            raise
        amount = text

    return amount


def clean_baseline(problem: dict, value: Any) -> Optional[dict]:
    """
    今のやり方をデータで書いた答えを確かめて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    value: Any
        答え (type と, periods か column を持つ辞書)

    Returns
    ----------
    baseline: Optional[dict]
        今のやり方 (空なら None)
    """
    # 種類ごとの項目 (期の数は 1 以上の整数, 列は使えるデータの列から)
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("type") not in [
        item["value"] for item in BASELINE_TYPES
    ]:
        raise ValueError(f"{quoted(CURRENT_TITLE)}は選択肢から選んで"
                         "ください。")
    kind = value["type"]
    if kind == "column":
        column = clean_text(value.get("column"), "「今のやり方の列」")
        columns = get_value(problem, "information.columns") or []
        if not column:
            raise ValueError("「今のやり方の列」を書いてください。")
        if columns and column not in columns:
            raise ValueError(f"{column} は使えるデータの列にありません。")
        baseline: dict = {"type": kind, "column": column}
        return baseline
    periods = clean_number(value.get("periods"), "「期の数」")
    if not isinstance(periods, int) or periods < 1:
        raise ValueError("「期の数」は 1 以上の整数にしてください。")
    baseline = {"type": kind, "periods": periods}

    return baseline


def clean_answer(problem: dict, question: dict, value: Any) -> Any:
    """
    問いの種類に合わせて答えを確かめ, 入れる形にする関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        問い
    value: Any
        答え

    Returns
    ----------
    cleaned: Any
        入れる値 (空なら None)
    """
    # 種類ごとの形 (空の文字列は答えの消去). エラーの文は識別子でなく問いの題
    key, kind = quoted(question["title"]), question["kind"]
    if isinstance(value, str) and not value.strip() and kind != "text":
        value = None
    cleaned: Any
    if kind == "text":
        coded = question["id"].endswith(".compose.names")
        cleaned = clean_text(value, key, coded)
        if cleaned is not None and not question.get("multiline", True):
            cleaned = " ".join(cleaned.split())
        if question["id"] in (BASE_MODEL, TEACHER_MODEL) and cleaned and (
            "," in cleaned or not READY_NAME.match(cleaned)
        ):
            raise ValueError(f"{key}は、Hugging Face の「持ち主/名前」の形で書い"
                             "てください。")
        return cleaned
    if kind == "number":
        cleaned = clean_number(value, key)
        return cleaned
    if kind == "numbers":
        cleaned = clean_ratios(value, key)
        return cleaned
    if kind == "boolean":
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"{key}は「はい」か「いいえ」で答えてください。")
        return value
    if kind == "choice":
        allowed = [choice["value"] for choice in question["choices"]]
        if value is not None and value not in allowed:
            raise ValueError(f"{key}は選択肢から選んでください。")
        return value
    if kind == "choices":
        cleaned = clean_choices(question["choices"], value, key)
        return cleaned
    if kind == "levers":
        cleaned = clean_levers(value)
        return cleaned
    if kind == "decision":
        cleaned = clean_decision(value)
        return cleaned
    if kind == "baseline":
        cleaned = clean_baseline(problem, value)
        return cleaned
    if kind == "source":
        cleaned = clean_text(value, key)
        if cleaned is not None:
            location = Path(cleaned).expanduser()
            if not location.is_absolute():
                raise ValueError(f"{key}は絶対パスで答えてください。")
            cleaned = str(location)
        return cleaned
    if kind == "column":
        cleaned = clean_text(value, key)
        names = [cleaned] if cleaned else []
    else:
        names = clean_names(value, key) or []
        cleaned = names or None

    # 列の名前は使える列が決まっていればその中から
    columns = get_value(problem, "information.columns")
    if kind in ("column", "columns") and columns:
        missing = [name for name in names if name not in columns]
        if missing:
            raise ValueError(
                f"{key}の {'、'.join(missing)} は使えるデータの列にありません。"
            )

    return cleaned


def answer(problem: dict, key: str, value: Any) -> dict:
    """
    問いに答えて, 新しい問題の設定を返す関数

    元の問題の設定は変えない

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子 (項目の場所. バージョン 1 の名前も使える)
    value: Any
        答え (None か空で答えを消す)

    Returns
    ----------
    updated: dict
        答えを入れた問題の設定 (バージョン 2)
    """
    # バージョン 1 は先にバージョン 2 へ移行 (バージョン 1 の名前の問いは移した先). 知らない問いはエラー
    problem = upgrade_problem(problem)
    if is_chained(problem):
        updated = chained_answer(problem, key, value)
        return updated
    key = current_key(problem, key)
    if key.startswith("blocks."):
        from ml_quest.block_questions import block_answer
        updated = block_answer(problem, key, value)
        return updated
    if key not in BY_ID:
        raise ValueError(f"{key} という問いはありません。")
    cleaned = clean_answer(problem, worded(problem, BY_ID[key]), value)
    if key == f"{PART}.role" and cleaned is not None and (
        is_answered(get_value(problem, KEEPS_KEY)) or holds_graphs(problem)
    ) and not form_allows(problem, key, cleaned):
        raise ValueError(misfit_text(
            cleaned, form_answers(problem),
            active_value(problem, f"{PART}.autonomous")
        ))
    updated = copy.deepcopy(problem)
    set_value(updated, key, cleaned)
    if key == f"{PART}.role" and cleaned == "effect":
        pick_template(updated, fitting_rows(problem, cleaned))
    # 今と同じ「実演をまねる」を選び直しても, 方策を残すことは変わらない
    if key in FORM_KEYS:
        settle_form(updated, chosen=key == f"{PART}.role" and not (
            imitates(problem) and cleaned == "predict"
        ))
        # 実演をまねる課題になったときだけ (後で空にした答えを, 入れ直さない)
        if not follows_demonstrations(problem):
            fill_demonstrations(updated)
        fill_sought(updated, problem)
        fill_integers(updated, problem)
        fill_goals(updated, problem)
        fill_words(updated, problem)
        fill_paired(updated, problem)
        place_draft(updated)
        if value_names(problem):
            # 点ごとの値の例は, 出すものの形と入力データの答えで中身が変わる. 前の答えに合
            # わせた例のままなら, 今の答えに合わせて入れ直す
            place_draft(updated, problem)
    if key == SOUGHT_COLUMN and seeks_whole(updated) != seeks_whole(problem):
        fill_integers(updated, problem)
    if key in (REPLY, REFUSED) and cleaned is not None:
        # 答えの列が決まると, 読ませる列も決まることがある
        fill_words(updated, problem)
    if key in (FRAMES, PAST, SOUGHT_COLUMN, JOINED_COLUMNS, TOGETHER,
               INTEGERS, POINT_GOALS, ASKING, REPLY, REFUSED, BASE_MODEL,
               TEACHER_MODEL, PAIRED):
        place_draft(updated, problem)

    # 最良を選ぶ指標に答えたら, バージョン 1 の場所に残した知らない指標は削除
    stale = updated.get("evaluation")
    if key == f"{PART}.evaluation.metric" and isinstance(stale, dict):
        stale.pop("metric", None)
        if not stale:
            updated.pop("evaluation")

    # データの場所を変えたら, 前の読み方は使わない (attach_data で読み直す)
    if key == "data.source" and get_value(problem, key) != cleaned:
        forget_demonstrations(updated)
        for name in ("loader", "options", "size", "modified"):
            set_value(updated, f"data.{name}", None)
        if cleaned is None:
            # 外したデータに合わせた例は, 次に入れるデータには合わない
            place_draft(updated, problem)

    return updated


def chained_value(problem: dict, key: str) -> Any:
    """
    段に分けた問題で, 問いが今の答えのもとで要る場合だけ答えを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    key: str
        問いの識別子 (段の場所)

    Returns
    ----------
    value: Any
        答え (要らない問いの古い答えは None. 段の問いはその段の答え,
        課題に 1 つの問いは最後の段の答えで決める)
    """
    # 段の名前, つなぎ, 最終の答えの段はそのまま
    index, local = local_key(key)
    count = len(parts_of(problem))
    if key == "action.part" or local in (
        f"{PART}.id", *(f"{PART}.{name}" for name in PART_LINKS)
    ) or (
        index is not None and index >= count
    ):
        value = get_value(problem, key)
        return value
    chosen = count - 1 if index is None else index
    value = active_value(part_problem(problem, chosen), local)

    return value


def chained_answer(problem: dict, key: str, value: Any) -> dict:
    """
    段に分けた問題の問いに答えて, 新しい問題の設定を返す関数

    段ごとの問いは段を取り出して答えてから戻す. 元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上)
    key: str
        問いの識別子 (段の場所)
    value: Any
        答え (None か空で答えを消す)

    Returns
    ----------
    updated: dict
        答えを入れた問題の設定
    """
    # 最終の答えを決める段と, 段の名前とつなぎ
    count = len(parts_of(problem))
    index, local = local_key(key)
    if key == "action.part":
        updated = final_part_answer(problem, value)
        return updated
    if index is not None and index >= count:
        raise ValueError(f"{key} という問いはありません。")
    if index is not None and local == f"{PART}.id":
        updated = part_name_answer(problem, index, value)
        return updated
    if index is not None and local == f"{PART}.from":
        if index == 0:
            raise ValueError("1 段目には前の段が無いので、つなぎは書けません。")
        updated = copy.deepcopy(problem)
        label = quoted(PART_LINKS_QUESTION["title"])
        set_value(updated, key, clean_links(value, label))
        return updated
    if index is not None and local == f"{PART}.uses":
        updated = copy.deepcopy(problem)
        set_value(updated, key, clean_uses(problem, index, value))
        return updated

    # バージョン 1 の名前は段を決められない. 段ごとの問いは段から, 課題に
    # 1 つの問いは最後の段から
    if key in LEGACY_KEYS:
        raise ValueError(
            f"{key} はバージョン 1 の名前です。段に分けた問題では "
            "ml.parts.<番号>。から始まる名前で答えてください。"
        )
    chosen = count - 1 if index is None else index
    if index is not None and local == "action.current" and is_final(
        problem, index
    ):
        raise ValueError(
            "最後の段の比べる相手は「今のやり方をデータでどう書きますか」"
            "で答えてください。"
        )
    if index is None and is_part_item(local):
        raise ValueError(
            f"{key} は段ごとの問いです。ml.parts.<番号>.{key} で答えて"
            "ください。"
        )
    projected = answer(part_problem(problem, chosen), local, value)
    updated = merge_part(problem, chosen, projected)

    return updated


def final_part_answer(problem: dict, value: Any) -> dict:
    """
    最終の答えを決める段の答えを入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    value: Any
        段の名前 (None か空で答えを消す)

    Returns
    ----------
    updated: dict
        答えを入れた問題の設定
    """
    # 段の名前のどれか
    value = clean_text(value, quoted(FINAL_PART_QUESTION["title"]))
    names = [part_name(problem, index)
             for index in range(len(parts_of(problem)))]
    if value is not None and value not in names:
        raise ValueError(f"「{value}」という段はありません。")
    updated = copy.deepcopy(problem)
    set_value(updated, "action.part", value)

    return updated


def part_name_answer(problem: dict, index: int, value: Any) -> dict:
    """
    段の名前の答えを入れ, その段を指す名前も替える関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号
    value: Any
        段の名前

    Returns
    ----------
    updated: dict
        答えを入れた問題の設定 (つなぎと最終の答えの段の名前も新しい名前)
    """
    # 空と重なる名前は断る (段が 2 つ以上なら名前は必須)
    name = clean_text(value, quoted(PART_NAME_QUESTION["title"]))
    name = " ".join(name.split()) if name else None
    if name is None:
        raise ValueError("「段の名前」を書いてください。")
    others = [part_name(problem, other)
              for other in range(len(parts_of(problem))) if other != index]
    if name in others:
        raise ValueError(f"「{name}」という段は既にあります。")

    # 古い名前を指すつなぎと最終の答えの段
    old = part_name(problem, index)
    updated = copy.deepcopy(problem)
    set_value(updated, f"ml.parts.{index}.id", name)
    for part in parts_of(updated):
        given = [part.get(key) for key in PART_LINKS
                 ] if isinstance(part, dict) else []
        for link in [item for links in given if isinstance(links, list)
                     for item in links]:
            if isinstance(link, dict) and link.get("part") == old:
                link["part"] = name
    if get_value(updated, "action.part") == old:
        set_value(updated, "action.part", name)

    return updated


def clean_links(value: Any, key: str) -> Optional[list[dict]]:
    """
    段のつなぎの答えを確かめ, 入れる形にする関数

    Parameters
    ----------
    value: Any
        part, output, column の辞書の並び
    key: str
        エラーの文で項目を指す名前 (「」で囲んだ問いの題)

    Returns
    ----------
    links: Optional[list[dict]]
        前後の空白を除いたつなぎの並び (空なら None)
    """
    # 3 つの項目が全て空でない文字
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{key}は前の段の出力と入力の列の組の並びにして"
                         "ください。")
    links = []
    for item in value:
        names = [item.get(name) if isinstance(item, dict) else None
                 for name in ("part", "output", "column")]
        if not all(isinstance(name, str) and name.strip()
                   for name in names):
            raise ValueError(
                "段のつなぎの組は前の段の名前、前の段の出力の列、この段の"
                "入力の列を全て書いてください。"
            )
        links.append(dict(zip(("part", "output", "column"),
                              [str(name).strip() for name in names])))
    links = links or None

    return links


def clean_uses(problem: dict, index: int, value: Any) -> Optional[list[dict]]:
    """
    ほかの段から受け取るものの答えを確かめ, 入れる形にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        答える段の番号
    value: Any
        part (段の名前), gives (受け取るもの. 選択肢の値か自分の言葉), how
        (使い方の文. 任意) の辞書の並び

    Returns
    ----------
    uses: Optional[list[dict]]
        前後の空白を除いた並び (空なら None)

    Raises
    ----------
    ValueError
        並びでない場合と, 段か受け取るものが空の場合, ほかの段に無い名前の
        場合
    """
    # 受け取るものの選択肢の名前を書いた答えは, その値に
    label = quoted(PART_USES_QUESTION["title"])
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{label}は段と受け取るものの組の並びにして"
                         "ください。")
    others = [part_name(problem, other)
              for other in range(len(parts_of(problem))) if other != index]
    values = {short_label(choice): choice["value"] for choice in GIVES}
    uses = []
    for item in value:
        given = item if isinstance(item, dict) else {}
        source = clean_text(given.get("part"), "段の名前")
        gives = clean_text(given.get("gives"), "受け取るもの")
        how = clean_text(given.get("how"), "使い方")
        if source is None or gives is None:
            raise ValueError(f"{label}は段と受け取るものの両方を書いて"
                             "ください。")
        if source not in others:
            raise ValueError(f"「{source}」という段はほかの段にありません。")
        uses.append({"part": source, "gives": values.get(gives, gives)}
                    | ({"how": how} if how else {}))

    return uses or None


def load_problem(path: Union[str, Path]) -> dict:
    """
    問題の設定のファイルを読む関数

    Parameters
    ----------
    path: Union[str, Path]
        problem.yaml か, それが入ったディレクトリ

    Returns
    ----------
    problem: dict
        問題の設定 (バージョン 1 はバージョン 2 に移す. ファイルは変えない)

    Raises
    ----------
    ValueError
        問題の設定のファイルでない場合と, 知っているバージョンより新しい場合
    """
    # ディレクトリなら中の problem.yaml
    path = Path(path)
    if path.is_dir():
        path = path / "problem.yaml"
    with open(path, encoding="utf-8") as file:
        problem = yaml.safe_load(file)
    version = problem.get("format_version") if isinstance(
        problem, dict
    ) else None
    if not isinstance(version, int) or isinstance(version, bool) or (
        version < 1
    ):
        raise ValueError(
            f"{path.name} は問題のファイルではありません "
            "(format_version がありません)。"
        )
    problem = upgrade_problem(problem, str(path.name))

    return problem


def upgrade_problem(problem: dict, name: str = "") -> dict:
    """
    バージョン 1 とバージョン 2 の問題の設定をバージョン 3 に移す関数

    バージョン 2 は format_version だけを替える. バージョン 1 の値は全て移し,
    前提にしていた答え (列の予測, 1 件は行, 正解はデータの列, 一から学習) は
    埋める. 問いを無くした答えは捨てる (drop_retired). 元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定
    name: str = ""
        エラーメッセージに使うファイルの名前 (空なら名前を出さない)

    Returns
    ----------
    upgraded: dict
        バージョン 3 の問題の設定 (バージョン 3 なら受け取ったもの)

    Raises
    ----------
    ValueError
        バージョンが 1 以上の整数でない場合と, 知っているバージョンより新しい場合
    """
    # バージョンでない値と新しいバージョンは読み込み無し (黙って読み違え
    # ないように). 問いを無くした答えは移した後に捨てる
    message = version_message(problem, name)
    if message:
        raise ValueError(message)
    upgraded = drop_retired(moved_problem(problem))

    return upgraded


def moved_problem(problem: dict) -> dict:
    """
    バージョンを確かめた問題の設定を, バージョン 3 の形に移す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョンは確かめ済み. 元は変えない)

    Returns
    ----------
    upgraded: dict
        バージョン 3 の問題の設定 (バージョン 3 なら受け取ったもの)
    """
    # バージョン 2 はそのまま
    if problem["format_version"] == FORMAT_VERSION:
        return problem
    upgraded = copy.deepcopy(problem)
    upgraded["format_version"] = FORMAT_VERSION
    if problem["format_version"] == 2:
        return upgraded

    # 役割の項目の取り出し (空の項目も元の場所から削除. 知らない項目は
    # ml に残す). バージョン 1 の 4 つの他の指標は移さず, バージョン 1 の場所に残して確認
    # で知らない指標に
    moved: dict = {}
    for old, new in {**LEGACY_KEYS, **RETIRED_LEGACY_KEYS}.items():
        value = get_value(problem, old)
        if old == "evaluation.metric" and isinstance(value, str) and (
            value not in V1_METRICS
        ):
            continue
        if value is not None:
            moved[new] = value
        remove_value(upgraded, old.split("."))
    ml = upgraded.get("ml")
    if not moved and not (isinstance(ml, dict) and ml.get("use") is True):
        return upgraded

    # バージョン 1 に手で書いた役割の並びが崩れていれば, 移さずに元のまま
    # (確認で形のエラー)
    parts = ml.get("parts") if isinstance(ml, dict) else None
    if parts not in (None, []) and not (
        isinstance(parts, list) and isinstance(parts[0], dict)
    ):
        upgraded = copy.deepcopy(problem)
        upgraded["format_version"] = FORMAT_VERSION
        return upgraded

    # バージョン 1 が前提にしていた答えと, 移した値
    task = moved.get(f"{PART}.task")
    defaults = {
        f"{PART}.role": "predict", f"{PART}.unit": "row",
        f"{PART}.output": "class" if task == "classification"
        else "value" if task in ("regression", "forecasting") else None,
        f"{PART}.target.source": "column", f"{PART}.target.kind": "column",
        f"{PART}.method": "scratch",
    }
    if not isinstance(upgraded.get("ml"), dict):
        upgraded["ml"] = {}
    if not upgraded["ml"].get("parts"):
        upgraded["ml"]["parts"] = [{}]
    for key, value in {**defaults, **moved}.items():
        if get_value(upgraded, key) is None:
            set_value(upgraded, key, value)

    return upgraded


def drop_retired(problem: dict) -> dict:
    """
    問いを無くした答えを捨てた問題の設定を返す関数

    RETIRED_KEYS と, 段の中の RETIRED_PART_KEYS を捨てる. 機械学習を使う
    問題の ml.reason も捨てる (理由は使わないと答えたときだけ問う). 捨てる
    答えが無ければ受け取ったものをそのまま返す

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)

    Returns
    ----------
    dropped: dict
        捨てる答えを除いた問題の設定
    """
    # 捨てる場所 (機械学習を使う問題の理由も)
    places = [key.split(".") for key in RETIRED_KEYS]
    if get_value(problem, "ml.use") is True:
        places.append(["ml", "reason"])
    part_places = [key.split(".") for key in RETIRED_PART_KEYS]
    parts = [part for part in parts_of(problem) if isinstance(part, dict)]
    if not any(has_place(problem, place) for place in places) and not any(
        has_place(part, place) for part in parts for place in part_places
    ):
        return problem

    # コピーから消去 (段は並びから消さず, 中の項目だけを消す)
    dropped = copy.deepcopy(problem)
    for place in places:
        remove_value(dropped, place)
    for part in parts_of(dropped):
        for place in part_places if isinstance(part, dict) else []:
            remove_value(part, place)

    return dropped


def has_place(node: Any, parts: list[str]) -> bool:
    """
    辞書をたどって, 点で分けた場所に項目があるかを返す関数

    Parameters
    ----------
    node: Any
        たどる辞書
    parts: list[str]
        項目の場所を点で分けた並び

    Returns
    ----------
    found: bool
        項目があれば True (値が None でも)
    """
    # 辞書だけをたどる
    for part in parts[:-1]:
        node = node.get(part) if isinstance(node, dict) else None
    found = isinstance(node, dict) and parts[-1] in node

    return found


# 答えのバージョンから除く項目 (名前, 時刻, 場所の記録, 人が読むだけの
# 帰着の 6 項目, データの場所, 読み方に効いた答えの記録, 1 件の形と件数と
# 書いてある分け方 (データの大きさと更新の時刻から決まる), データの分析の
# 段階の書き出しの結果)
VERSION_EXCLUDED = (
    "name", "created_at", "updated_at", "project", "origin", "origin_part",
    "theme", "reduction", "data.source", "data.origin", "data.reading",
    "data.shapes", "data.levels", "data.split", "data.unused_split",
    "data.scenes", "data.rows", "data.opened", "data.recipe", "data.export"
)

# 段の型を残す段の中の項目 (問いでなく, 全ての答えのバージョンから除く)
PART_TYPE = "type"

# 部品の答えから自動で入れた役割を残す段の中の項目 (同じく問いでなく, 全ての
# 答えのバージョンから除く. 観測から動作を決める役割から決めたときは, その
# 役割の値 act. ほかの値が役割の答えと違えば, 後から選び直した役割)
PART_SETTLED = "settled"

# アプリが式を作った問題の名前を残す段の中の項目 (同じく問いでなく, 全ての答えの
# バージョンから除く. 使う人が自分で選んだ「式で組み立てる」と見分ける)
PART_DRAFTED = "drafted"


# データセットに効く答えのバージョンで, VERSION_EXCLUDED に加えて除く項目.
# データセットを作るときに読まない答え (課題, 施策, 意思決定と損得,
# 成功の基準, 理由と制約, 元にする公開のモデルの層)
DATASET_EXCLUDED = (
    "issue", "decomposition", "action", "verification", "ml.reason",
    "ml.constraints", "ml.gpu", "ml.assumptions", "ml.upkeep", "base.layer"
)

# 段の中で除く項目 (段の名前, 比べる相手, 説明の文, 選べない作り方の
# 学習済みのモデルの答え, 方策と環境, 評価の指標, 比べる相手と使う側, 陽性クラス, 学習と評価の設定, 課題の形の部品 (データセットに効くのは,
# 部品から
# 決まる役割と出力の形と正解の種類), 求めたい点ごとの値と, 言語モデルに渡す列と, 組に
# したファイルの役割 (データセットに効くのは, 答えから入れる式))
DATASET_PART_EXCLUDED = (
    "keeps", "receives", "materials", "arrival", "shapes", "traits", "clues",
    "movable", "builds", "checks", "truth", "held", "safety",
    "id", "uses", "current", "what", "ready", "policy", "simulator",
    "env_id", "ros2", "evaluation", "baseline", "consumer", "downstream",
    "positive", "rank.k", "group.k", "group.stability", "uplift.k",
    "uplift.learner", "anomaly.score", "anomaly.capacity", "demand.levels",
    "compose.goals", "compose.asking", "compose.reply", "compose.refused",
    "compose.base", "compose.teacher", "compose.paired"
)


def normalize_value(value: Any) -> Any:
    """
    バージョンを求める前に値を JSON にできる形へそろえる関数

    Parameters
    ----------
    value: Any
        問題の設定の値

    Returns
    ----------
    normalized: Any
        集合は並べたリスト, 日付と日時は isoformat, 整数の値の float は
        int, 鍵は str にそろえた値

    Raises
    ----------
    ValueError
        鍵を str にすると衝突する場合
    TypeError
        JSON にできない値の場合
    """
    # 辞書と並びは中まで, 集合は文字列にした順に並べる
    if isinstance(value, dict):
        normalized: dict = {}
        for key, item in value.items():
            name = str(key)
            if name in normalized:
                raise ValueError(f"キー {name} は str にすると別のキーと同じになります。")
            normalized[name] = normalize_value(item)
        return normalized
    if isinstance(value, (list, tuple)):
        return [normalize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [normalize_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(
            item, sort_keys=True, ensure_ascii=False
        ))
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"{type(value).__name__} はバージョンに使えない値です。")


def answer_version(problem: dict) -> str:
    """
    問題の設定の答えだけのバージョン (中身の sha256) を返す関数

    バージョン 2 に移してから VERSION_EXCLUDED の項目を除き, 鍵の順をそろえた
    JSON から求める. 名前や場所の記録, 時刻を変えても替わらず, 答えを
    変えると替わる

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 は先にバージョン 2 へ移す. 元は変えない)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)
    """
    # 部品をつなぐ問題は, 何の問題かと確かめ方の文が学習のコードを決めるので, それ
    # だけを残す. 前に別の問題として答えたものは見ない
    from ml_quest.blocks import block_problem, uses_blocks, written_reduction

    told = upgrade_problem(problem)
    if uses_blocks(told):
        written = written_reduction(told)
        told = {**block_problem(told), "told": [
            [entry["kind"] for entry in written["problems"]],
            (written.get("check") or {}).get("text")]}
    version = version_without(told, VERSION_EXCLUDED, ())

    return version


def dataset_answer_version(problem: dict) -> str:
    """
    問題の設定の答えのうち, データセットに効くものだけのバージョン (中身の
    sha256) を返す関数

    answer_version の除く項目に加えて, DATASET_EXCLUDED と, 段の中の
    DATASET_PART_EXCLUDED を除く. 損得の値, 意思決定, 結論の決め方を変えても
    替わらず, 目的変数, タスク, 列の役割, 分け方を変えると替わる

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 は先にバージョン 2 へ移す. 元は変えない)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)
    """
    # 答えのバージョンの除く項目と, データセットに効かない項目
    version = version_without(
        problem, VERSION_EXCLUDED + DATASET_EXCLUDED, DATASET_PART_EXCLUDED
    )

    return version


def version_without(
    problem: dict, excluded: tuple[str, ...], part_excluded: tuple[str, ...]
) -> str:
    """
    問題の設定から項目を除いた中身の sha256 を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    excluded: tuple[str, ...]
        除く項目の場所 (段の中に置く節の項目は, 段の中からも除く)
    part_excluded: tuple[str, ...]
        段の中だけで除く項目の場所 (段の中からの場所)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)
    """
    # 除く項目の消去 (コピーと元で同じ答えが同じバージョンになるように). 実演
    # をまねるテンプレートの, 印だけが覚えている方策は答えた問題と同じように書く
    content = copy.deepcopy(upgrade_problem(problem))
    for part in parts_of(content):
        if isinstance(part, dict) and part.get("role") == "predict" and (
            part.get(PART_SETTLED) == "act"
            and not is_answered(part.get("keeps"))
        ):
            part["keeps"] = implied_keeps("act")
    for key in excluded:
        remove_value(content, key.split("."))

    # type だけの段 (役割に答える前に型を書いた段) の番号. 除いた後に落とす
    typed_only = [
        index for index, part in enumerate(parts_of(content))
        if isinstance(part, dict) and list(part) == [PART_TYPE]
    ]

    # 段の中の場所の記録とデータの場所も除く. 段が 1 つの問題はバージョン 2
    # として (移す前と同じバージョンに)
    for part in parts_of(content):
        if not isinstance(part, dict):
            continue
        for key in excluded:
            if key.split(".")[0] in PART_SECTIONS:
                remove_value(part, key.split("."))
        for key in (
            PART_TYPE, PART_SETTLED, PART_DRAFTED, *part_excluded
        ):
            remove_value(part, key.split("."))
        # 役割から決まる, 成果物 (役割だけに答えた問題と同じ
        # バージョンに)
        if part.get("keeps") == implied_keeps(
            part.get("role"), part.get("autonomous")
        ):
            part.pop("keeps", None)
    drop_typed_parts(content, typed_only)
    if not is_chained(content):
        content["format_version"] = 2
    version = content_version(content)

    return version


def drop_typed_parts(content: Any, typed_only: list[int]) -> None:
    """
    type だけを持っていた段を消す関数

    役割に答える前に段の型だけを書いた問題を, 段の無い問題と同じバージョン
    にするため. 元から空の段と, 他の項目を除いて空になった段は残す. 消した
    結果で段の並びが空になれば並びを, ml が空になれば ml も消す

    Parameters
    ----------
    content: Any
        問題の設定のコピー (書き換える. type は除いた後)
    typed_only: list[int]
        type だけを持っていた段の番号

    Returns
    ----------
    None
    """
    # type だけの段が無ければ何もしない
    if not typed_only:
        return

    # その段の除外と, 空になった並びと ml の消去
    ml = content["ml"]
    ml["parts"] = [part for index, part in enumerate(ml["parts"])
                   if index not in typed_only]
    if ml["parts"]:
        return
    ml.pop("parts")
    if not ml:
        content.pop("ml")


def content_version(content: Any) -> str:
    """
    値をそろえて, 鍵の順をそろえた JSON の sha256 を返す関数

    Parameters
    ----------
    content: Any
        バージョンを求める値 (normalize_value でそろえられる値)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)
    """
    # 値の正規化と, 鍵の順をそろえた文字列の sha256
    text = json.dumps(normalize_value(content), sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"))
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return version


def closed(text: str) -> str:
    """
    画面に出す文を「。」で閉じる関数

    Parameters
    ----------
    text: str
        文

    Returns
    ----------
    sentence: str
        末尾が「。」の文 (空の文と, 既に「。」で閉じた文はそのまま)
    """
    # 空の文に句点だけを残さない
    sentence = text if not text or text.endswith("。") else text + "。"

    return sentence


def inline(value: Any) -> Any:
    """
    文の途中に埋め込む答えから, 末尾の「。」を外す関数

    Parameters
    ----------
    value: Any
        答え (文字列でなければそのまま返す)

    Returns
    ----------
    text: Any
        末尾の「。」と空白を外した文 (文の途中の「。」は残す)
    """
    # 「私。の課題」や「回。。今」にしない
    if not isinstance(value, str):
        return value
    text = re.sub(r"[。\s]+$", "", value)

    return text


def version_message(problem: Any, name: str) -> Optional[str]:
    """
    問題の設定のバージョンが読めないときのエラーメッセージを作る関数

    Parameters
    ----------
    problem: Any
        問題の設定
    name: str
        エラーメッセージに使う名前

    Returns
    ----------
    message: Optional[str]
        バージョンが 1 以上の整数でないか, 知っているバージョンより新しい場合の文 (読める
        なら None)
    """
    # 真偽値と小数と文字列はバージョンではない
    version = problem.get("format_version") if isinstance(
        problem, dict
    ) else None
    message: Optional[str] = None
    if not isinstance(version, int) or isinstance(version, bool) or (
        version < 1
    ):
        where = f"{name} は" if name else ""
        message = (f"{where}問題のファイルではありません (format_version "
                   "が 1 以上の整数でありません)")
    elif version > FORMAT_VERSION:
        message = newer_message(version, name)
    elif version < 3 and len(parts_of(problem)) > 1:
        where = f" ({name})" if name else ""
        message = (f"バージョン {version} の問題のファイル{where}には、機械学習の"
                   "役割を 1 つだけ書けます。段に分けるなら format_version "
                   "を 3 にしてください。")

    return message


def newer_message(version: int, name: str) -> str:
    """
    知っているバージョンより新しい問題の設定のエラーメッセージを作る関数

    Parameters
    ----------
    version: int
        ファイルのバージョン
    name: str
        ファイルの名前

    Returns
    ----------
    message: str
        何をすればよいかの文
    """
    # 読めるバージョンと, 直し方
    message = (
        f"新しいバージョン (format_version: {version}) の問題のファイルです"
        f"{f' ({name})' if name else ''}。"
        f"この ML-Quest が読めるのはバージョン {FORMAT_VERSION} までです。ML-Quest "
        "を新しくしてください"
    )

    return message


def save_problem(problem: dict, path: Union[str, Path]) -> dict:
    """
    問題の設定を, 更新の時刻を今にして YAML で書く関数

    Parameters
    ----------
    problem: dict
        問題の設定
    path: Union[str, Path]
        書くファイルか, ディレクトリ (中の problem.yaml)

    Returns
    ----------
    saved: dict
        書いた問題の設定
    """
    # 一時ファイルに書いてから置き換え (途中で止まっても壊れない).
    # 拡張子の無い場所はディレクトリ
    path = Path(path)
    if path.is_dir() or not path.suffix:
        path = path / "problem.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = copy.deepcopy(problem)
    saved["updated_at"] = now_text()
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            yaml.safe_dump(saved, file, allow_unicode=True, sort_keys=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    return saved


def read_columns(path: Union[str, Path]) -> list[str]:
    """
    データのファイルの先頭から列の名前を読む関数

    Parameters
    ----------
    path: Union[str, Path]
        csv, tsv, Excel, parquet のファイル

    Returns
    ----------
    columns: list[str]
        列の名前 (UTF-8 で読めない csv は Shift_JIS で読む)
    """
    # 形式は拡張子から. 中身は読まずに列の名前だけ
    path = Path(path)
    suffix = path.suffix.lower()
    try:
        columns = header_of(path, suffix)
    except ImportError as error:
        raise ValueError(
            f"{path.name} を読むライブラリがありません (Excel は openpyxl、"
            f"parquet は pyarrow): {error}"
        ) from error
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path.name} は空です。中身のあるファイルを選んでください。") from error
    if not columns:
        raise ValueError(f"{path.name} に列がありません。1 行目に列の名前のあるファイルを選んでください。")
    repeated = sorted({name for name in columns if columns.count(name) > 1})
    if repeated:
        raise ValueError(
            f"{path.name} に同じ名前の列があります: {'、'.join(repeated)}。"
        )

    return columns


def header_of(path: Path, suffix: str) -> list[str]:
    """
    形式ごとに, ファイルの先頭から列の名前を読む関数

    Parameters
    ----------
    path: Path
        ファイル
    suffix: str
        小文字の拡張子

    Returns
    ----------
    columns: list[str]
        列の名前 (同じ名前もそのまま)
    """
    # parquet は形の情報だけ, csv は UTF-8 で読めなければ Shift_JIS
    if suffix == ".parquet":
        import pyarrow.parquet

        columns = [str(name) for name in
                   pyarrow.parquet.read_schema(path).names]
    elif suffix in (".xlsx", ".xls"):
        frame = pd.read_excel(path, nrows=0, header=None)
        columns = [str(name) for name in pd.read_excel(
            path, nrows=1, header=None
        ).iloc[0]] if frame.shape[1] else []
    elif suffix in (".csv", ".tsv"):
        columns = csv_header(path, "\t" if suffix == ".tsv" else ",")
    else:
        raise ValueError(
            f"{path.name} の列を読めません (csv、tsv、Excel、parquet)。"
        )

    return columns


def csv_header(path: Path, separator: str) -> list[str]:
    """
    区切りの文字のファイルの 1 行目を, 同じ名前を変えずに読む関数

    Parameters
    ----------
    path: Path
        ファイル
    separator: str
        区切りの文字

    Returns
    ----------
    columns: list[str]
        列の名前
    """
    # pandas は同じ名前に .1 を付けるので, 1 行目を値として読み込み
    try:
        frame = pd.read_csv(path, nrows=1, header=None, sep=separator,
                            encoding="utf-8-sig", dtype=str)
    except UnicodeDecodeError:
        frame = pd.read_csv(path, nrows=1, header=None, sep=separator,
                            encoding="cp932", dtype=str)
    columns = [str(name) for name in frame.iloc[0]] if len(frame) else []

    return columns
