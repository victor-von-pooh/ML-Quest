from pathlib import Path
from typing import Any

import pytest
from ml_quest import (
    answer, check, get_value, item_questions, new_problem, questions,
    reduction_of, with_reduction
)
from ml_quest.block_questions import SETTING_QUESTIONS
from ml_quest.blocks import (
    BLOCKS, BLOCKS_KEY, block_fault, planned_blocks, settle_blocks
)
from ml_quest.known_kinds import KIND_ANSWERS
from ml_quest.questions import PART

# 読み込みの名前ごとの, 仮に決めた設定を変える問い
ASKED = {
    "image_folder": ["public_features.model", "public_features.layer",
                     "split_clusters.min_count", "split_clusters.max_count",
                     "show_representatives.count"],
    "audio_folder": ["public_features.model", "public_features.layer",
                     "public_features.seconds", "split_clusters.min_count",
                     "split_clusters.max_count", "show_representatives.count"],
}


def grouped(
    folder: Path, loader: str = "image_folder",
    check: str = "分け直しても同じ分かれ方になる"
) -> dict:
    """
    写真か音声をグループに分ける問題を作る関数

    Parameters
    ----------
    folder: Path
        データの場所
    loader: str = "image_folder"
        読み込みの名前
    check: str = "分け直しても同じ分かれ方になる"
        確かめ方の文

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = with_reduction(new_problem("写真"), {
        "solved": {"text": "似た写真がまとまる"},
        "problems": [{"kind": "クラスタリング"}],
        "data": {"text": "写真のフォルダ"}, "use": {"text": "棚に並べる"},
        "check": {"text": check}})
    problem = {**problem, "data": {"source": str(folder), "loader": loader,
                                   "options": {}}}

    return problem


@pytest.mark.parametrize("loader", ASKED)
def test_settings_can_be_changed_by_questions(
    loader: str, tmp_path: Path
) -> None:
    """
    仮に決めた文のどれからも, その設定を変える問いを引けるかの確認

    Parameters
    ----------
    loader: str
        読み込みの名前
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    problem = grouped(tmp_path, loader)
    asked = [item for item in questions(problem)
             if item["id"].startswith("blocks.")]
    assert [item["id"] for item in asked] == [
        f"blocks.{key}" for key in ASKED[loader]]
    # 空にすると最後の層を使う設定のほかは, 今使う値が出る
    assert [item["id"] for item in asked if not item["answered"]] == [
        "blocks.public_features.layer"]
    placed = {item["key"]: item["item"] for item in item_questions(problem)
              if item["state"] == "assumed"}
    told = {entry["key"]: entry["item"]
            for entry in reduction_of(problem)["assumed"]}
    # 2 組を比べるかは, 確かめ方の文を書き直して変える
    assert told.pop("blocks.compare_sets") == "check"
    assert placed == told


def test_answer_changes_setting(tmp_path: Path) -> None:
    """
    答えた値を使い, 空にすると既定の値に戻るかの確認

    Parameters
    ----------
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    key = "blocks.split_clusters.max_count"
    problem = answer(grouped(tmp_path), key, "5")
    settings = {block["name"]: block["settings"]
                for block in planned_blocks(problem)}
    assert settings["split_clusters"] == {"min_count": 3, "max_count": 5}
    assert any("3 から 5 の中" in entry["text"]
               for entry in reduction_of(problem)["assumed"])
    emptied = answer(problem, key, "")
    assert get_value(emptied, key) is None
    assert emptied == grouped(tmp_path)


@pytest.mark.parametrize("key,value,message", [
    ("split_clusters.max_count", "2.5", "1 以上の整数を入れてください"),
    ("split_clusters.max_count", "2", "下限以上"),
    ("split_clusters.min_count", "1", "下限"),
    ("show_representatives.count", "0", "1 以上の整数を入れてください"),
    ("public_features.model", "abc", "「持ち主/名前」の形"),
    # 写真に音声の長さは無い
    ("public_features.seconds", "10", "という問いはありません"),
    ("compare_sets.column", "店", "という問いはありません"),
])
def test_unusable_setting_is_refused(
    key: str, value: Any, message: str, tmp_path: Path
) -> None:
    """
    設定に使えない値と, 今の問題に無い問いを断るかの確認

    Parameters
    ----------
    key: str
        部品と設定の名前
    value: Any
        答え
    message: str
        断る文の一部
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=message):
        answer(grouped(tmp_path), f"blocks.{key}", value)


def test_every_question_is_known_setting() -> None:
    """
    問いのある設定が, 部品の設定にあるかの確認

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert all(key in BLOCKS[name]["settings"]
               for name, key in SETTING_QUESTIONS)


@pytest.mark.parametrize("text,asked", [
    ("分け直しても同じ分かれ方になる", False),
    ("分かれかたが安定している", False),
    ("犬と猫が分かれる", True),
])
def test_manner_is_not_two_sets(
    text: str, asked: bool, tmp_path: Path
) -> None:
    """
    分かれ方の話を, 比べる 2 組の話と読み違えないかの確認

    Parameters
    ----------
    text: str
        確かめ方の文
    asked: bool
        2 組の書き方を伝えるか
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    reduction = reduction_of(grouped(tmp_path, check=text))
    told = [entry["text"] for entry in reduction["assumed"]]
    assert any("2 組を読み取れない" in line for line in told) is asked


def test_table_groups_need_only_columns_and_count(tmp_path: Path) -> None:
    """
    表のクラスタリングで, 使う列とグループの数だけを聞くかの確認

    Parameters
    ----------
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    problem = grouped(tmp_path, "csv")
    problem["information"] = {"columns": ["spend", "visits"]}
    problem = with_reduction(problem, problem["reduction"])
    placed = item_questions(problem)
    assert [item["id"] for item in placed if item["state"] == "needed"] == [
        f"{PART}.group.columns", f"{PART}.group.k"]
    assert {item["id"] for item in placed if item["state"] == "assumed"} == {
        f"{PART}.method", f"{PART}.group.stability",
        f"{PART}.evaluation.metric"}
    # 答えた値は, 6 項目を保存し直しても変えない
    problem = answer(problem, f"{PART}.group.stability", "seed")
    again = with_reduction(problem, reduction_of(problem))
    assert get_value(again, f"{PART}.group.stability") == "seed"


def test_group_values_leave_with_problem(tmp_path: Path) -> None:
    """
    表のクラスタリングを別の問題に書き直すと, 仮に入れた値が残らないかの確認

    Parameters
    ----------
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    problem = grouped(tmp_path, "csv")
    problem["information"] = {"columns": ["spend", "visits"]}
    problem = with_reduction(problem, problem["reduction"])
    assert get_value(problem, f"{PART}.target.source") == "none"
    problem = with_reduction(problem, {"problems": [{"kind": "回帰"}]})
    assert get_value(problem, f"{PART}.target.source") == "column"
    assert get_value(problem, f"{PART}.evaluation.metric") == "mae"
    assert get_value(problem, f"{PART}.role") == "predict"


@pytest.mark.parametrize("kind", KIND_ANSWERS)
def test_group_values_return_with_problem(kind: str, tmp_path: Path) -> None:
    """
    表のクラスタリングを別の問題に書き直して戻しても, 別の問題の値が残らないかの
    確認

    Parameters
    ----------
    kind: str
        途中で書いた問題の名前
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    problem = grouped(tmp_path, "csv")
    problem["information"] = {"columns": ["spend", "visits"]}
    problem = with_reduction(problem, problem["reduction"])
    other = with_reduction(problem, {
        **problem["reduction"], "problems": [{"kind": kind}]})
    again = with_reduction(other, problem["reduction"])
    assert item_questions(again) == item_questions(problem)
    assert check(again) == check(problem)


@pytest.mark.parametrize("loader,left", [
    ("image_folder", {}),
    # 同じ音声なら, モデルも長さもそのまま使える
    ("audio_folder", {"public_features": {
        "model": "someone/speech", "layer": 2, "seconds": 10}}),
])
def test_settings_follow_new_data(
    loader: str, left: dict, tmp_path: Path
) -> None:
    """
    データを入れ替えると, 新しいデータで使えない設定だけが消え, 部品がつながるかの
    確認

    Parameters
    ----------
    loader: str
        入れ替えた後の読み込みの名前
    left: dict
        残る設定
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    before = grouped(tmp_path, "audio_folder")
    for key, value in (("model", "someone/speech"), ("layer", 2),
                       ("seconds", 10)):
        before = answer(before, f"{BLOCKS_KEY}.public_features.{key}", value)
    after = {**before, "data": {**before["data"], "loader": loader}}
    settle_blocks(before, after)
    assert after.get(BLOCKS_KEY, {}) == left
    assert not block_fault(after)


def test_missing_text_column_is_dropped(tmp_path: Path) -> None:
    """
    入れ替えた表に無い文の列を, 部品の設定から消すかの確認

    Parameters
    ----------
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    before = grouped(tmp_path, "csv")
    before["information"] = {"columns": ["memo", "day"]}
    before[BLOCKS_KEY] = {"read_items": {"text_column": "memo"}}
    same = {**before, BLOCKS_KEY: {"read_items": {"text_column": "memo"}}}
    settle_blocks(before, same)
    assert same[BLOCKS_KEY] == {"read_items": {"text_column": "memo"}}
    after = {**same, "information": {"columns": ["note", "day"]}}
    settle_blocks(before, after)
    assert not after.get(BLOCKS_KEY)
