"""
部品で組む問題の, 仮に決めた設定を変える問い

部品の設定は既定の値で動くので, 答えなくてよい. 画面では, 今使う値を答えとして見せ
る
"""

import copy
from typing import Any

from ml_quest.blocks import (
    BLOCKS, BLOCKS_KEY, RULE_TEXTS, SETTING_RULES, planned_blocks, rule_fits,
    settings_fault, block_fault, text_column_of, uses_blocks
)
from ml_quest.compose_lines import READY_NAME
from ml_quest.problem import clean_answer, content_kind_of, set_value

# 部品と設定の名前から, 問いの題と説明. 比べる 2 組は, 確かめ方の文から決めるので問
# いを持たない
SETTING_QUESTIONS = {
    ("read_items", "text_column"): (
        "文は、表のどの列を使いますか", ""),
    ("public_features", "model"): (
        "特徴を取り出す公開モデルはどれですか",
        "Hugging Face の「持ち主/名前」の形で書きます。"),
    ("public_features", "layer"): (
        "何層目の特徴を使いますか", "空なら最後の層の特徴を使います。"),
    ("public_features", "seconds"): (
        "音声は 1 件ごとに、真ん中の何秒を使いますか", ""),
    ("split_clusters", "min_count"): (
        "グループの数の下限はいくつにしますか",
        "下限から上限までの数を試して、1 つに決めます。"),
    ("split_clusters", "max_count"): (
        "グループの数の上限はいくつにしますか",
        "下限と同じ数にすると、グループの数がその数に決まります。"),
    ("compare_sets", "near"): (
        "1 件ごとに、近い何件を見ますか", "近い件が同じ組かどうかを数えます。"),
    ("compare_sets", "wanted"): (
        "近い件のうちどれだけが同じ組なら、離れているとみなしますか",
        "0 より大きく 1 以下の割合で書きます。"),
    ("show_representatives", "count"): (
        "グループごとに、代表を何件見せますか", ""),
}

# 公開モデルの名前の場所
MODEL = f"{BLOCKS_KEY}.public_features.model"

# 設定の決まりから, 欄の種類
RULE_KINDS = {"text": "text", "count": "number", "positive": "number",
              "share": "number"}


def block_questions(problem: dict) -> list[dict]:
    """
    部品で組む問題の, 設定を変える問いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: list[dict]
        問い (questions と同じ形. 値は今使う設定). 部品で組まない問題, 部品がつなが
        らない問題, データを入れていない問題では空
    """
    if not uses_blocks(problem) or settings_fault(
        problem.get(BLOCKS_KEY)
    ) or block_fault(problem) or content_kind_of(problem) is None:
        return []
    # 今使う設定を答えとして持つ問い
    settings = {block["name"]: block["settings"]
                for block in planned_blocks(problem)}
    column = text_column_of(problem)
    items = []
    for (name, key), (title, help_text) in SETTING_QUESTIONS.items():
        if name not in settings or key == "text_column" and not column or (
            key == "seconds" and content_kind_of(problem) != "audio"
        ):
            continue
        value = column if key == "text_column" else settings[name][key]
        items.append({
            "id": f"{BLOCKS_KEY}.{name}.{key}", "section": 5,
            "kind": ("column" if key == "text_column"
                     else RULE_KINDS[SETTING_RULES[key]]),
            "title": title, "help": help_text, "required": False,
            "multiline": False, "ask": False, "choices": [],
            "value": value, "answered": value is not None, "applies": True,
        })

    return items


def block_answer(problem: dict, key: str, value: Any) -> dict:
    """
    部品の設定の問いに答えて, 新しい問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    key: str
        問いの識別子 (blocks.<部品>.<設定>)
    value: Any
        答え (空なら既定の値に戻す)

    Returns
    ----------
    updated: dict
        答えを入れた問題の設定

    Raises
    ----------
    ValueError
        今の問題に無い問いか, 設定に使えない値の場合
    """
    # 今の問題に出ている問いだけを受け付ける
    question = next((item for item in block_questions(problem)
                     if item["id"] == key), None)
    if question is None:
        raise ValueError(f"{key} という問いはありません。")
    cleaned = clean_answer(problem, question, value)
    if key == MODEL and cleaned is not None and (
        "," in cleaned or not READY_NAME.match(cleaned)
    ):
        raise ValueError(f"「{question['title']}」には、Hugging Face の「持ち主/名前」の形"
                         "で書いてください。")
    rule = SETTING_RULES[key.split(".")[-1]]
    if cleaned is not None and not rule_fits(rule, cleaned):
        raise ValueError(f"「{question['title']}」には、{RULE_TEXTS[rule]}を入れて"
                         "ください。")
    # ほかの設定と合わない値 (下限より小さい上限など) も断る
    updated = copy.deepcopy(problem)
    set_value(updated, key, cleaned)
    fault = settings_fault(updated.get(BLOCKS_KEY))
    if fault:
        raise ValueError(fault)

    return updated


def block_key(key: str) -> str:
    """
    部品の設定の問いの識別子から, 仮に決めたことの文の key を返す関数

    Parameters
    ----------
    key: str
        問いの識別子 (blocks.<部品>.<設定>)

    Returns
    ----------
    place: str
        文の key. 秒数は特徴の取り出し方とは別の文に出るので, 設定の名前まで持つ
    """
    # 秒数だけが, 部品の文とは別の文に出る
    place = key if key.endswith(".seconds") else key.rsplit(".", 1)[0]

    return place


def block_item(key: str) -> str:
    """
    部品の設定の問いが, 6 項目のどれのことかを返す関数

    Parameters
    ----------
    key: str
        問いの識別子 (blocks.<部品>.<設定>)

    Returns
    ----------
    item: str
        項目の識別子
    """
    # 秒数はデータの使い方なので, 部品の項目 (何の問題か) に置かない
    item = "data" if key.endswith(".seconds") else (
        BLOCKS[key.split(".")[1]]["item"])

    return item
