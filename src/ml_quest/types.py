import copy
from typing import Any, Optional

from ml_quest.base_model import base_of, based_method
from ml_quest.form import (
    AXES, TEMPLATES, WIDER_TEMPLATES, matched_values, own_words
)
from ml_quest.parts import (
    is_chained, part_index, part_problem, parts_of
)
from ml_quest.problem import (
    KEEPS_KEY, PART_TYPE, answer, form_allows, get_value, upgrade_problem
)
from ml_quest.questions import (
    COLLECTS, METHODS, OUTPUTS, PART, ROLES, TARGET_KINDS,
    TARGET_SOURCES, TASKS, UNITS
)

# 1 つずつ答える形を選んだ段の type の値
MANUAL = "manual"

# 段の型の定義 (画面に出す順). answers は段の中の場所から値への辞書で,
# 入れる順 (役割が先)
TYPE_DEFINITIONS = [
    {"value": "forecasting", "label": "時系列予測",
     "description": "時刻の順に並んだ過去の値から、表の列の将来の値を予測する。",
     "answers": {"role": "predict", "unit": "row", "output": "value",
                 "target.source": "column", "method": "scratch",
                 "target.kind": "column", "task": "forecasting"}},
    {"value": "classification", "label": "クラス分類",
     "description": "表の行を、決まったクラスのどれかに分ける。2 クラス分類にも"
     "多クラス分類にも使える。画像をフォルダの名前でクラス分けした表でも"
     "使える。",
     "answers": {"role": "predict", "unit": "row", "output": "class",
                 "target.source": "column", "method": "scratch",
                 "target.kind": "column", "task": "classification"}},
    {"value": "uplift", "label": "アップリフトモデリング",
     "description": "無作為に割り付けたデータから、処置の効果を行ごとに"
     "見積もる。効果は、処置を受けたときと受けないときの結果の差。",
     "answers": {"role": "effect", "unit": "row", "output": "effect",
                 "target.source": "intervention", "method": "scratch",
                 "autonomous": False, "collect": "log"}},
]

# カードの一覧に出す問いの短い名前と選択肢 (答えの言葉は括弧の前まで)
SHOWN_NAMES = {
    "role": ("役割", ROLES), "unit": ("1 件の単位", UNITS),
    "output": ("出力の形", OUTPUTS),
    "target.source": ("正解の出どころ", TARGET_SOURCES),
    "method": ("作り方", METHODS), "target.kind": ("正解の種類", TARGET_KINDS),
    "task": ("問題の種類", TASKS), "collect": ("結果の集め方", COLLECTS),
}

# はい/いいえの問いの言葉
SHOWN_FLAGS = {
    "autonomous": ("行動", {True: "機械が続けて決める", False: "人が決める"})
}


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
    # 問題の種類は型の名前で言い換え
    shown = []
    for key, value in item["answers"].items():
        if key == "task":
            shown.append(f"問題の種類: {item['label']}")
        else:
            shown.append(shown_text(key, value))

    return shown


# 段の型の並び (定義に, カードに出す一覧 shown を足したもの)
PART_TYPES = [{**item, "shown": shown_list(item)}
              for item in TYPE_DEFINITIONS]

# 型の値から, 型の定義 (PART_TYPES の 1 つ) を引く辞書
TYPES_BY_VALUE = {item["value"]: item for item in PART_TYPES}


def fitted_type(problem: dict, index: int, item: dict) -> dict:
    """
    型の定義を, 問題の設定に合わせて返す関数

    元にする公開のモデルと層の記録 (base) がある問題では, 作り方を, 記録を使う
    ものに替える. 一から学習する答えを入れると, 選んだ層を使わないモデルを学
    習してしまうため

    Parameters
    ----------
    problem: dict
        問題の設定
    index: int
        段の番号
    item: dict
        PART_TYPES の 1 つ (元は変えない)

    Returns
    ----------
    fitted: dict
        answers と shown を合わせた型の定義. 記録を使わなければ, 同じ中身
    """
    # 記録が無いか, 役割を課題の形から選べない型は, そのまま
    fitted = copy.deepcopy(item)
    before = part_problem(problem, index)
    if base_of(before) is None or not form_allows(
        before, f"{PART}.role", item["answers"].get("role")
    ):
        return fitted

    # 使えるデータかは, 型の答えを入れた後に聞く問いの答えでも変わる
    after = part_problem(with_type_answers(problem, index, item), index)
    method = based_method(after, item["answers"].get("task"),
                          get_value(before, f"{PART}.method"),
                          not is_chained(problem))
    if method is not None:
        fitted["answers"]["method"] = method
        fitted["shown"] = shown_list(fitted)

    return fitted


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

    課題の形 (手元に残したいもの, 出すものの形, 手がかりなど) に答えた段
    では, それに近い雛形の型だけを返す

    Parameters
    ----------
    problem: dict
        問題の設定
    part: int
        段の番号

    Returns
    ----------
    types: list[dict]
        PART_TYPES の項目を問題に合わせた (fitted_type) 並び (画面に出す順)

    Raises
    ----------
    ValueError
        その段が無い場合
    """
    # 出力の列を持たない型の段からも, 後ろの段は受け取るもの (uses) で受け取
    # れるので, 後ろに段がある段でも型を絞らない
    problem = upgrade_problem(problem)
    index = type_index(problem, part)
    types = [item for item in (fitted_type(problem, index, entry)
                               for entry in PART_TYPES)
             if type_fits(problem, index, item)]

    return types


def type_fits(problem: dict, index: int, item: dict) -> bool:
    """
    型の答えを, 段の課題の形の答えのもとで全て選べるかを返す関数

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
    fits: bool
        型の答えを入れても, どれも課題の形から選べる答えのままか
    """
    # 課題の形に合わない役割は入れられない. 他の答えは入れた後に選べるかを
    # 見る
    if not form_allows(part_problem(problem, index), f"{PART}.role",
                       item["answers"].get("role")):
        return False
    updated = with_type_answers(problem, index, item)
    part = part_problem(updated, index)
    fits = all(
        get_value(part, f"{PART}.{key}") == value
        and form_allows(part, f"{PART}.{key}", value)
        for key, value in item["answers"].items()
    )

    return fits


def without_unfit_keeps(problem: dict, index: int, item: dict) -> dict:
    """
    手元に残したいものが, 型の雛形と合わなければ消した問題の設定を返す関数

    ほかの部品に答える前に型を選び直した人のため. 消すと, 型の役割から
    補う. 自分の言葉で書いた答えと, ほかの部品にも答えた後の答えは, 合わなく
    ても消さない (確認が, 雛形が使わない値を伝える)

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    index: int
        段の番号
    item: dict
        PART_TYPES の 1 つ

    Returns
    ----------
    updated: dict
        問題の設定 (消さないときはそのまま)
    """
    # 書いた課題の形として残す答え
    projected = part_problem(problem, index)
    keeps = get_value(projected, KEEPS_KEY)
    others = [axis for axis in AXES
              if axis != "keeps" and get_value(projected, f"{PART}.{axis}")]
    if others or own_words("keeps", keeps):
        return problem

    # 型の役割と正解の種類の雛形
    rows = [row for row in (*TEMPLATES, *WIDER_TEMPLATES)
            if row["role"] == item["answers"].get("role")
            and row["kind"] == item["answers"].get("target.kind")]
    if not keeps or any(matched_values(row, "keeps", keeps) for row in rows):
        return problem
    updated = answer(problem, f"ml.parts.{index}.keeps", None)

    return updated


def with_type_answers(problem: dict, index: int, item: dict) -> dict:
    """
    型の答えを順に入れた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    index: int
        段の番号
    item: dict
        PART_TYPES の 1 つ

    Returns
    ----------
    updated: dict
        型の答えを入れた問題の設定
    """
    # 入れる順は型の定義の順 (役割が先)
    updated = problem
    for key, value in item["answers"].items():
        updated = answer(updated, f"ml.parts.{index}.{key}", value)

    return updated


def apply_type(problem: dict, part: int, value: Optional[str]) -> dict:
    """
    段に型を入れて, 新しい問題の設定を返す関数

    型の答えを順に入れ, 段の中の type に型の値を書く. 型が答えを入れない
    問いの答えは消さない (型の雛形と合わない, 手元に残したいものは除く).
    None は型を外して 1 つずつ答える形にする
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
            f"「{TYPES_BY_VALUE[value]['label']}」は、手元に残したいものや出すものの形などの"
            "答えと合いません。答えを直すか、1 つずつ答えてください。"
        )

    # 型の答えを順に入れてから型の値
    updated = without_unfit_keeps(problem, index, TYPES_BY_VALUE[value])
    item = fitted_type(updated, index, TYPES_BY_VALUE[value])
    updated = with_type_answers(updated, index, item)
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
        item = fitted_type(problem, index, TYPES_BY_VALUE[stored])
        state["chosen"] = True
    elif stored is None and parts:
        item = next((entry for entry in (
            fitted_type(problem, index, entry) for entry in PART_TYPES
        ) if matches(problem, index, entry)), None)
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
