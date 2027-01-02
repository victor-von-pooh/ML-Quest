"""
困りごとを何の問題に帰着させたかの 6 項目 (reduction)

項目はどの課題でも同じで, 中身を課題ごとに書く. 人が読む文なので, 答えの
バージョンには入れない. 後の段階に渡す値は, 今までどおり他の項目から決まる
"""

import copy
from typing import Any, Optional

from ml_quest.parts import REDUCTION_KEY

# 6 項目 (画面に出す順) と, まだ決まっていないときの文. 仮に決めたことは
# 無くてもよいので, 文を持たない
REDUCTION_ITEMS = [
    {"id": "solved", "title": "解決した状態",
     "missing": "どうなれば解決したと言えるかがまだ決まっていません。"},
    {"id": "problems", "title": "何の問題か",
     "missing": "何の問題として解くかがまだ決まっていません。"},
    {"id": "data", "title": "データと前処理",
     "missing": "どのデータをどう整えて使うかがまだ決まっていません。"},
    {"id": "use", "title": "結果の使い方",
     "missing": "出た結果を誰がどう使うかがまだ決まっていません。"},
    {"id": "check", "title": "確かめ方",
     "missing": "うまくいったかをどう確かめるかがまだ決まっていません。"},
    {"id": "assumed", "title": "仮に決めたこと", "missing": None},
]

# 項目の識別子から画面の名前
ITEM_TITLES = {item["id"]: item["title"] for item in REDUCTION_ITEMS}

# 仮に決めたことが指せる項目
POINTED_ITEMS = tuple(item for item in ITEM_TITLES if item != "assumed")

# 1 つの文で書く項目と, 中に書けるもの
TEXT_ITEMS = {"solved": ("text", "conditions"), "data": ("text",),
              "use": ("text",), "check": ("text",)}

# 並びで書く項目と, 1 つずつの中に書けるもの (先頭は必ず書くもの)
LIST_ITEMS = {"problems": ("kind", "text"), "assumed": ("text", "item")}

# 守る条件の中に書けるもの (fixed は譲れなければ True, 緩めてもよければ
# False, まだ聞いていなければ書かない)
CONDITION_KEYS = ("text", "fixed")

# 機械学習を使わずに解くときの, 何の問題かの名前
WITHOUT_LEARNING = "機械学習は使わない"


def item_label(item: str) -> str:
    """
    項目の画面の名前に, ファイルでの名前を添える関数

    Parameters
    ----------
    item: str
        項目の識別子

    Returns
    ----------
    label: str
        名前 (「解決した状態」(solved) の形)
    """
    label = f"「{ITEM_TITLES[item]}」({item})"

    return label


def entry_fault(entry: Any, keys: tuple[str, ...], label: str) -> str:
    """
    文を持つ 1 つの辞書の, 形の間違いを文にする関数

    Parameters
    ----------
    entry: Any
        辞書 (fixed と conditions のほかは文で書く)
    keys: tuple[str, ...]
        書ける名前
    label: str
        間違いの文に出す場所の名前

    Returns
    ----------
    fault: str
        間違いの文 (無ければ空)
    """
    # 辞書か, 知らない名前が無いか, 値が文かの確認
    shown = "、".join(keys)
    fault = ""
    if not isinstance(entry, dict):
        fault = f"{label}は {shown} の名前を付けて書いてください。"
    elif set(entry) - set(keys):
        unknown = "、".join(str(key) for key in entry if key not in keys)
        fault = (f"{label}に「{unknown}」は書けません。書けるのは {shown} "
                 "です。")
    elif not isinstance(entry.get("fixed"), (bool, type(None))):
        fault = (f"{label}の fixed は譲れなければ true、緩めてもよければ "
                 "false と書いてください。")
    elif any(not isinstance(value, (str, type(None)))
             for key, value in entry.items()
             if key not in ("fixed", "conditions")):
        wrong = "、".join(key for key, content in entry.items()
                         if key not in ("fixed", "conditions")
                         and not isinstance(content, (str, type(None))))
        fault = f"{label}の {wrong} は文で書いてください。"

    return fault


def entries_fault(entries: Any, keys: tuple[str, ...], label: str) -> str:
    """
    辞書の並びの, 形の間違いを文にする関数

    Parameters
    ----------
    entries: Any
        辞書の並び (None は書いていないのと同じ)
    keys: tuple[str, ...]
        1 つずつに書ける名前 (先頭は必ず書くもの)
    label: str
        間違いの文に出す場所の名前

    Returns
    ----------
    fault: str
        初めに見つけた間違いの文 (無ければ空)
    """
    # 並びか, 1 つずつの形, 必ず書くものがあるかの確認 (全て空の行は, 保存の
    # ときに消すので断らない)
    if entries is None:
        return ""
    if not isinstance(entries, list):
        fault = f"{label}は並びで書いてください。"
        return fault
    faults = [entry_fault(entry, keys, label) for entry in entries]
    fault = next((text for text in faults if text), "")
    if not fault and any(filled_entry(entry) and not (
        entry.get(keys[0]) or ""
    ).strip() for entry in entries):
        fault = f"{label}の {keys[0]} が空です。"

    return fault


def reduction_fault(value: Any) -> str:
    """
    6 項目の形の間違いを文にする関数

    Parameters
    ----------
    value: Any
        6 項目

    Returns
    ----------
    fault: str
        初めに見つけた間違いの文 (無ければ空)
    """
    # 項目の名前
    names = "、".join(ITEM_TITLES)
    if not isinstance(value, dict):
        fault = (f"{REDUCTION_KEY} の中は、{names} の名前を付けて書いて"
                 "ください。")
        return fault
    unknown = [str(key) or "空の名前" for key in value
               if key not in ITEM_TITLES]
    if unknown:
        fault = (f"{REDUCTION_KEY} の中に「{'、'.join(unknown)}」は書けま"
                 f"せん。書けるのは {names} です。")
        return fault

    # 項目ごとの中身
    faults = [entry_fault(value[item], keys, item_label(item))
              for item, keys in TEXT_ITEMS.items()
              if value.get(item) is not None]
    faults += [entries_fault(value.get(item), keys, item_label(item))
               for item, keys in LIST_ITEMS.items()]
    fault = next((text for text in faults if text), "")
    if fault:
        return fault

    # 守る条件, 機械学習を使わない答え, 仮に決めたことが指す項目
    conditions = (value.get("solved") or {}).get("conditions")
    fault = entries_fault(conditions, CONDITION_KEYS, "守る条件 (conditions)")
    kinds = [(entry.get("kind") or "").strip()
             for entry in value.get("problems") or [] if filled_entry(entry)]
    pointed = {(entry.get("item") or "").strip()
               for entry in value.get("assumed") or []}
    if not fault and WITHOUT_LEARNING in kinds and len(kinds) > 1:
        fault = (f"「{WITHOUT_LEARNING}」はほかの問題と並べて書けません。"
                 "どちらかを消してください。")
    elif not fault and pointed - {""} - set(POINTED_ITEMS):
        fault = (f"{item_label('assumed')}の item には "
                 f"{'、'.join(POINTED_ITEMS)} のどれかを書いてください。")

    return fault


def filled_entry(entry: dict) -> dict:
    """
    辞書の文の前後の空白を除き, 空の項目を消す関数

    Parameters
    ----------
    entry: dict
        文と真偽値と, 辞書の並びを持つ辞書 (元は変えない)

    Returns
    ----------
    filled: dict
        中身のある項目だけの辞書
    """
    # 並びの中も同じ (全て空の行は消去)
    filled = {}
    for key, value in entry.items():
        if isinstance(value, str):
            value = value.strip()
        elif isinstance(value, list):
            rows = [filled_entry(item) for item in value]
            value = [row for row in rows if row]
        if value is not None and value not in ("", []):
            filled[key] = value

    return filled


def filled_reduction(value: dict) -> dict:
    """
    形を確かめた 6 項目を, 項目の順にそろえて空の項目を消す関数

    Parameters
    ----------
    value: dict
        6 項目 (元は変えない)

    Returns
    ----------
    filled: dict
        中身のある項目だけの 6 項目
    """
    # 項目の順に並べてから, 並びで書く項目も同じ決まりで空を消去
    ordered = {item: value.get(item) for item in ITEM_TITLES}
    texts = {item: filled_entry(ordered[item] or {}) or None
             for item in TEXT_ITEMS}
    filled = filled_entry({**ordered, **texts})

    return filled


def with_reduction(problem: dict, value: dict) -> dict:
    """
    6 項目を入れた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    value: dict
        6 項目. 書いていない項目は省いてよい. 全て空なら 6 項目を消す

        - solved: text と conditions (守る条件 text と fixed の並び)
        - problems: kind (何の問題かの名前) と text の, 解く順の並び
        - data, use, check: text
        - assumed: text と, どの項目のことか (item) の並び

    Returns
    ----------
    written: dict
        6 項目を入れた問題の設定

    Raises
    ----------
    ValueError
        6 項目の形が違う場合
    """
    fault = reduction_fault(value)
    if fault:
        raise ValueError(fault)

    # 全て空なら場所ごと消去
    written = copy.deepcopy(problem)
    written.pop(REDUCTION_KEY, None)
    filled = filled_reduction(value)
    if filled:
        written[REDUCTION_KEY] = filled

    return written


def reduction_of(problem: dict) -> Optional[dict]:
    """
    問題の設定から 6 項目を読む関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reduction: Optional[dict]
        中身のある項目だけの 6 項目 (まだ 1 つも無ければ None)

    Raises
    ----------
    ValueError
        手で書いた 6 項目の形が違う場合 (黙って捨てると, 次の保存で消える
        ため)
    """
    value = problem.get(REDUCTION_KEY)
    if value is None:
        return None
    fault = reduction_fault(value)
    if fault:
        raise ValueError(fault)
    reduction = filled_reduction(value) or None

    return reduction


def reduction_gaps(reduction: Optional[dict]) -> list[dict]:
    """
    6 項目のうち, まだ決まっていないものを一覧にする関数

    Parameters
    ----------
    reduction: Optional[dict]
        6 項目 (reduction_of の結果)

    Returns
    ----------
    gaps: list[dict]
        項目の識別子 item と文 message の並び (項目の順). 緩めてもよいかを
        聞いていない守る条件は, 解決した状態の後に 1 つずつ入る. 機械学習を
        使わない課題では, データと前処理を求めない
    """
    # 項目ごとの空きと, 守る条件の空き
    filled = reduction or {}
    gaps = []
    for item in REDUCTION_ITEMS:
        content = filled.get(item["id"])
        written = content.get("text") if isinstance(content, dict) else content
        if item["missing"] and not written:
            gaps.append({"item": item["id"], "message": item["missing"]})
        if item["id"] == "solved":
            gaps += [
                {"item": "solved",
                 "message": f"守る条件「{condition['text']}」を緩めてもよいか"
                 "がまだ決まっていません。"}
                for condition in (content or {}).get("conditions", [])
                if condition.get("fixed") is None
            ]

    # 機械学習を使わない課題
    if [entry["kind"] for entry in filled.get("problems", [])] == [
        WITHOUT_LEARNING
    ]:
        gaps = [gap for gap in gaps if gap["item"] != "data"]

    return gaps
