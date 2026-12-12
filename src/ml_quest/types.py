import copy
from typing import Any, Optional

from ml_quest.parts import parts_of, part_index
from ml_quest.problem import PART_TYPE, answer, get_value, upgrade_problem
from ml_quest.questions import (
    COLLECTS, METHODS, OUTPUTS, READY_LIBRARIES, ROLES, TARGET_KINDS,
    TARGET_SOURCES, TASKS, UNITS
)

# 1 つずつ答える形を選んだ段の type の値
MANUAL = "manual"

# 段の型の定義 (画面に出す順). answers は段の中の場所から値への辞書で,
# 入れる順 (役割が先). former は後ろに段がある段 (前の段) に置けるか.
# unshown はカードの一覧に出さない答え
TYPE_DEFINITIONS = [
    {"value": "forecasting", "label": "時系列予測",
     "description": "時刻の順に並んだ過去の値から、表の列の将来の値を予測する。",
     "former": True,
     "answers": {"role": "predict", "unit": "row", "output": "value",
                 "target.source": "column", "method": "scratch",
                 "target.kind": "column", "task": "forecasting"}},
    {"value": "classification", "label": "クラス分類",
     "description": "表の行を、決まったクラスのどれかに分ける。2 クラス分類と"
     "多クラス分類の両方に使える。フォルダの名前でクラス分けした画像の表も"
     "含む。",
     "former": True,
     "answers": {"role": "predict", "unit": "row", "output": "class",
                 "target.source": "column", "method": "scratch",
                 "target.kind": "column", "task": "classification"}},
    {"value": "uplift", "label": "アップリフトモデリング",
     "description": "無作為に割り付けたデータから、介入の効果を行ごとに"
     "見積もる。効果とは、介入を受けたときと受けないときの結果の差のこと。",
     "former": False,
     "answers": {"role": "effect", "unit": "row", "output": "effect",
                 "target.source": "intervention", "method": "scratch",
                 "autonomous": False, "collect": "log"}},
    {"value": "ready_classification", "label": "既製のモデルで画像を分類する",
     "description": "学習済みの画像分類のモデルを、学習せずにそのまま使う。",
     "former": False, "unshown": ("target.kind",),
     "answers": {"role": "predict", "unit": "row", "output": "class",
                 "target.source": "none", "method": "pretrained",
                 "target.kind": "column", "ready.library": "torchvision"}},
    {"value": "ready_clustering",
     "label": "既製のモデルの埋め込みで画像をクラスタリングする",
     "description": "既製のモデルの埋め込みで、写真を見た目の近いグループに"
     "分ける。学習しない。",
     "former": False,
     "answers": {"role": "group", "unit": "row", "output": "cluster",
                 "target.source": "none", "method": "pretrained",
                 "ready.library": "torchvision"}},
    {"value": "ready_search",
     "label": "既製のモデルの埋め込みで似た画像を検索する",
     "description": "既製のモデルの埋め込みで、クエリの写真に見た目の近い写真を"
     "上位 K 件返す。学習しない。",
     "former": False,
     "answers": {"role": "rank", "unit": "query", "output": "ranking",
                 "target.source": "none", "method": "pretrained",
                 "ready.library": "torchvision"}},
]

# カードの一覧に出す問いの短い名前と選択肢 (答えの言葉は括弧の前まで)
SHOWN_NAMES = {
    "role": ("役割", ROLES), "unit": ("1 件の単位", UNITS),
    "output": ("出力の形", OUTPUTS),
    "target.source": ("正解の出どころ", TARGET_SOURCES),
    "method": ("作り方", METHODS), "target.kind": ("正解の種類", TARGET_KINDS),
    "task": ("問題の種類", TASKS), "collect": ("結果の集め方", COLLECTS),
    "ready.library": ("既製のモデルの出どころ", READY_LIBRARIES),
}

# はい/いいえの問いの言葉
SHOWN_FLAGS = {
    "autonomous": ("行動", {True: "機械が続けて決める", False: "人が決める"})
}

# 正解を使わない型の, 正解の出どころの言葉
NO_TARGET = "正解: 使わない"


def shown_text(key: str, value: Any) -> str:
    """
    型が入れる答えの 1 つを, カードに出す短い文にする関数

    Parameters
    ----------
    key: str
        段の中の場所 (role など)
    value: Any
        型が入れる値

    Returns
    ----------
    text: str
        「役割: 予測する」の形の文
    """
    # はいかいいえの問いは決まった言葉
    if key in SHOWN_FLAGS:
        name, words = SHOWN_FLAGS[key]
        text = f"{name}: {words[value]}"
        return text

    # 選択肢の言葉の括弧の前まで
    name, choices = SHOWN_NAMES[key]
    label = next(item["label"] for item in choices
                 if item["value"] == value)
    text = f"{name}: {label.split(' (')[0]}"

    return text


def shown_list(item: dict) -> list[str]:
    """
    型の定義から, カードに出す答えの一覧を作る関数

    Parameters
    ----------
    item: dict
        TYPE_DEFINITIONS の 1 つ

    Returns
    ----------
    shown: list[str]
        「役割: 予測する」の形の文の並び (入れる答えの順)
    """
    # 出さない答えの除外と, 問題の種類と正解の出どころの言い換え
    shown = []
    for key, value in item["answers"].items():
        if key in item.get("unshown", ()):
            continue
        if key == "task":
            shown.append(f"問題の種類: {item['label']}")
        elif key == "target.source" and value == "none":
            shown.append(NO_TARGET)
        else:
            shown.append(shown_text(key, value))

    return shown


# 段の型の並び (定義に, カードに出す一覧 shown を足したもの)
PART_TYPES = [{**item, "shown": shown_list(item)}
              for item in TYPE_DEFINITIONS]

# 型の値から, 型の定義 (PART_TYPES の 1 つ) を引く辞書
TYPES_BY_VALUE = {item["value"]: item for item in PART_TYPES}


def type_index(problem: Any, part: int) -> int:
    """
    型を扱う段の番号を確かめて返す関数

    役割にまだ答えていない問題 (段が無い) では番号 0 を受け付ける

    Parameters
    ----------
    problem: Any
        問題の設定
    part: int
        段の番号

    Returns
    ----------
    index: int
        段の番号

    Raises
    ----------
    ValueError
        番号でない場合と, その段が無い場合
    """
    # 番号だけ. 段が無い問題の 0 は役割を答える前の 1 段目
    if not isinstance(part, int) or isinstance(part, bool):
        raise ValueError(f"段の番号は整数で指定してください ({part})。")
    if not parts_of(problem) and part == 0:
        return part
    index = part_index(problem, part)

    return index


def part_types(problem: dict, part: int) -> list[dict]:
    """
    段で選べる型の並びを返す関数

    後ろに段がある段では, 前の段に置ける型だけを返す

    Parameters
    ----------
    problem: dict
        問題の設定
    part: int
        段の番号

    Returns
    ----------
    types: list[dict]
        PART_TYPES の項目をコピーした並び (画面に出す順)

    Raises
    ----------
    ValueError
        その段が無い場合
    """
    # 最後の段でなければ前の段に置ける型だけ
    problem = upgrade_problem(problem)
    index = type_index(problem, part)
    former = index < len(parts_of(problem)) - 1
    types = [copy.deepcopy(item) for item in PART_TYPES
             if item["former"] or not former]

    return types


def apply_type(problem: dict, part: int, value: Optional[str]) -> dict:
    """
    段に型を入れて, 新しい問題の設定を返す関数

    型の答えを順に入れ, 段の中の type に型の値を書く. 型が答えを入れない
    問いの答えは消さない. None は型を外して 1 つずつ答える形にする
    (答えは変えない). 元は変えない

    Parameters
    ----------
    problem: dict
        問題の設定
    part: int
        段の番号
    value: Optional[str]
        型の値 (PART_TYPES の value) か None

    Returns
    ----------
    updated: dict
        型を入れた問題の設定

    Raises
    ----------
    ValueError
        知らない型, その段で選べない型, その段が無い場合
    """
    # 型を外すなら type だけを manual に
    problem = upgrade_problem(problem)
    index = type_index(problem, part)
    if value is None:
        updated = with_type(problem, index, MANUAL)
        return updated

    # 知らない型と, その段で選べない型
    if not isinstance(value, str) or value not in TYPES_BY_VALUE:
        raise ValueError(f"「{value}」という型はありません。")
    allowed = [item["value"] for item in part_types(problem, index)]
    if value not in allowed:
        raise ValueError(
            f"「{TYPES_BY_VALUE[value]['label']}」は、後ろに段がある段では"
            "選べません。時系列予測かクラス分類を選んでください。"
        )

    # 型の答えを順に入れてから型の値
    updated = problem
    for key, item in TYPES_BY_VALUE[value]["answers"].items():
        updated = answer(updated, f"ml.parts.{index}.{key}", item)
    updated = with_type(updated, index, value)

    return updated


def with_type(problem: dict, index: int, value: str) -> dict:
    """
    段の中の type に値を書いた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    index: int
        段の番号 (段が無い問題では 0)
    value: str
        型の値か manual

    Returns
    ----------
    updated: dict
        type を書いた問題の設定
    """
    # 段が無ければ 1 段目を作ってから type の書き込み
    updated = copy.deepcopy(problem)
    ml = updated.get("ml")
    if not isinstance(ml, dict):
        ml = {}
        updated["ml"] = ml
    if not isinstance(ml.get("parts"), list) or not ml["parts"]:
        ml["parts"] = [{}]
    target = ml["parts"][index]
    if not isinstance(target, dict):
        raise ValueError(f"{index} 番の段の中身が正しくありません。")
    target[PART_TYPE] = value

    return updated


def matches(problem: dict, index: int, item: dict) -> bool:
    """
    段の今の答えが型の答えと全て同じかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    index: int
        段の番号
    item: dict
        PART_TYPES の 1 つ

    Returns
    ----------
    same: bool
        全ての答えが型の答えと同じなら True
    """
    # ファイルにある答えとの比較 (機械学習を使うと答える前も同じ)
    same = all(
        get_value(problem, f"ml.parts.{index}.{key}") == value
        for key, value in item["answers"].items()
    )

    return same


def part_type(problem: dict, part: int) -> dict:
    """
    段で選んでいる型と, 型から外れた問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    part: int
        段の番号

    Returns
    ----------
    state: dict
        value (型の値か None), chosen (type に型の値を書いてあるか),
        manual (type が manual か), keys (型が答えを入れる問いの識別子),
        changed (keys のうち, ファイルにある答え (get_value) が型の答えと
        違う問い. 型から外れた問い)

    Raises
    ----------
    ValueError
        その段が無い場合
    """
    # 段の中の type. 段が無い問題は type も答えも無い段
    problem = upgrade_problem(problem)
    index = type_index(problem, part)
    parts = parts_of(problem)
    stored = parts[index].get(PART_TYPE) if (
        index < len(parts) and isinstance(parts[index], dict)
    ) else None
    state: dict = {"value": None, "chosen": False,
                   "manual": stored == MANUAL, "keys": [], "changed": []}

    # 書いてある型か, type が無ければ答えが全て同じ型
    item: Optional[dict] = None
    if isinstance(stored, str) and stored in TYPES_BY_VALUE:
        item = TYPES_BY_VALUE[stored]
        state["chosen"] = True
    elif stored is None and parts:
        item = next((entry for entry in PART_TYPES
                     if matches(problem, index, entry)), None)
    if item is None:
        return state

    # 型が答えを入れる問いと, 型から外れた問い
    state["value"] = item["value"]
    for key, value in item["answers"].items():
        name = f"ml.parts.{index}.{key}"
        state["keys"].append(name)
        if get_value(problem, name) != value:
            state["changed"].append(name)

    return state
