"""
帰着の 6 項目を部品に置き換え, つながるかを確かめるテスト
"""
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest

from ml_quest import (
    answer, answer_version, attach_data, check, describe, get_value, handoff,
    is_ready, make_project, new_problem, questions, reduction_of, stage_needs,
    with_reduction
)
from ml_quest.block_sets import APART, is_listed, named_values
from ml_quest.blocks import block_of, settings_fault, uses_blocks
from ml_quest.questions import PART

# 離れているかを比べる確かめ方の文
CHECK = "Gang Starr の曲と Bone Thugs の曲が離れた所に並ぶ"

# 部品の順
CHAIN = ["read_items", "public_features", "split_clusters", "compare_sets",
         "show_representatives"]


def written(kinds: list[str], text: str = CHECK) -> dict:
    """
    文を全て書いた 6 項目を返す関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び
    text: str = CHECK
        確かめ方の文

    Returns
    ----------
    reduction: dict
        6 項目
    """
    reduction = {
        "solved": {"text": "どんな系統に分かれるかが分かる"},
        "problems": [{"kind": kind} for kind in kinds],
        "data": {"text": "曲の音声と、曲名の表"},
        "use": {"text": "まとまりごとに聴いて言葉にする"},
        "check": {"text": text},
    }

    return reduction


def tracks(folder: Path, column: str = "path") -> pd.DataFrame:
    """
    曲のファイルと, 曲名などの表を作る関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    column: str = "path"
        ファイルの場所の列の名前

    Returns
    ----------
    frame: pd.DataFrame
        書いた表 (2 つの組が 6 曲ずつと, ほかの 2 曲)
    """
    (folder / "audio").mkdir(parents=True)
    rows = []
    artists = ["Gang Starr"] * 6 + ["Bone Thugs"] * 6 + ["Gang", "Gang"]
    for index, artist in enumerate(artists):
        name = f"{index:02d}.wav"
        (folder / "audio" / name).write_bytes(b"")
        rows.append({column: name, "title": f"曲 {index}", "artist": artist,
                     "album": f"{artist} {index // 3}", "year": "1994"})
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "tracks.csv", index=False)

    return frame


def given(
    problem: dict, source: Path, loader: str = "audio_folder",
    options: Optional[dict] = None
) -> dict:
    """
    データを読まずに, 入れたデータの場所と読み込みの種類を書く関数

    Parameters
    ----------
    problem: dict
        問題の設定
    source: Path
        データの場所
    loader: str = "audio_folder"
        読み込みの名前
    options: Optional[dict] = None
        読み込みの設定

    Returns
    ----------
    given: dict
        データを入れた問題の設定
    """
    data = {"source": str(source), "loader": loader}
    given = {**problem, "data": {**data, "options": options or {}},
             "information": {"columns": ["path"]}}

    return given


def songs(folder: Path, kinds: Optional[list[str]] = None,
          text: str = CHECK) -> dict:
    """
    曲をまとまりに分ける問題を作る関数

    Parameters
    ----------
    folder: Path
        データを作るフォルダ
    kinds: Optional[list[str]] = None
        何の問題かの名前の並び (None なら表現学習とクラスタリング)
    text: str = CHECK
        確かめ方の文

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if not folder.exists():
        tracks(folder)
    problem = with_reduction(new_problem("曲"), written(
        kinds or ["表現学習", "クラスタリング"], text))
    problem = given(problem, folder)

    return problem


def told(problem: dict, key: str) -> str:
    """
    1 つの場所の error の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        場所

    Returns
    ----------
    message: str
        文 (無ければ空)
    """
    message = "".join(item["message"] for item in check(problem)
                      if item["id"] == key and item["level"] == "error")

    return message


@pytest.mark.parametrize("kinds", [
    ["表現学習", "クラスタリング"], ["クラスタリング"],
    ["曲の表現学習", "曲のグループ分け"],
    ["特徴抽出", "埋め込み", "クラスタリング", "クラスタリング"],
])
def test_six_items_become_blocks(kinds, tmp_path) -> None:
    """
    6 項目とデータだけで部品がつながり, 問いに答えなくても渡せることと, 書いていな
    い特徴の部品を足すことを確かめる関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    problem = songs(tmp_path / "songs", kinds)
    assert check(problem) == [] and is_ready(problem)
    assert not any(item["applies"] and item["required"]
                   and not item["answered"] for item in questions(problem))
    stages = handoff(problem)
    assert [block["name"] for block in stages["blocks"]] == CHAIN
    settings = {block["name"]: block["settings"]
                for block in stages["blocks"]}
    assert settings["public_features"] == {
        "model": "facebook/hubert-base-ls960", "layer": None, "seconds": 30}
    assert settings["compare_sets"] == {
        "table": "tracks.csv", "file_column": "path", "column": "artist",
        "first": "Gang Starr", "second": "Bone Thugs", "together": "album",
        "counts": [6, 6], "near": 10, "wanted": 0.8}
    assert stages["part"]["role"] == "group"
    assert stages["part"]["output"] == "cluster"
    assert [name for name, need in stage_needs(problem).items()
            if need["needed"]] == ["train", "infer"]

    # 選んでもらっていない値を, 全て見せること
    texts = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    for part in ("facebook/hubert-base-ls960", "30 秒", "3 から 12", "5 件",
                 "「Gang Starr」の 6 件", "album が同じ件どうしは比べない"):
        assert any(part in text for text in texts), part
    saved = with_reduction(problem, reduction_of(problem))
    assert "assumed" not in saved["reduction"]


def test_code_is_not_written_yet(tmp_path) -> None:
    """
    部品がつながっても, 学習のコードはまだ書き出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="部品はそろっていますが"):
        make_project(songs(tmp_path / "songs"), tmp_path / "project")
    assert not (tmp_path / "project").exists()


@pytest.mark.parametrize("kinds, message", [
    (["表現学習", "異常検知"], "「異常検知」を解く部品がまだありません"),
    (["表現学習", "分類"], "「分類」をほかの問題とつなぐ部品がまだありません"),
    (["表現学習"], "次に「クラスタリング」を書いてください"),
    (["クラスタリング", "表現学習"], "並べる順を見直してください"),
])
def test_missing_block_is_named(kinds, message, tmp_path) -> None:
    """
    部品が無いかつながらないときは, どの問題のことかを伝え, 問いの催促と混ぜないこと
    を確かめる関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び
    message: str
        伝える文の一部
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    # 初めから書いた場合と, つながる問題から書き直した場合
    fresh = songs(tmp_path / "songs", kinds)
    changed = with_reduction(songs(tmp_path / "songs"), written(kinds))
    for problem in (fresh, changed):
        assert [item["id"] for item in check(problem)] == [
            "reduction.problems"]
        assert message in told(problem, "reduction.problems")
        assert not is_ready(problem)


@pytest.mark.parametrize("loader, options, word", [
    ("csv", {}, "「クラスタリング」だけを書いてください"),
    ("graph", {}, "入れたデータはグラフです"),
])
def test_other_data_is_refused(loader, options, word, tmp_path) -> None:
    """
    部品が受け取れないデータは, 何を受け取れるかを伝え, 前の答えを消さないことを
    確かめる関数

    Parameters
    ----------
    loader: str
        読み込みの名前
    options: dict
        読み込みの設定
    word: str
        伝える文の一部
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("表"), written(["分類"]))
    problem = given(problem, tmp_path, loader, options)
    parts = problem["ml"]["parts"]
    problem = with_reduction(problem, written(["表現学習", "クラスタリング"]))
    message = told(problem, "reduction.problems")
    assert "受け取れるのは画像、文、音声です" in message and word in message
    assert problem["ml"]["parts"] == parts


def test_table_clustering_keeps_questions(tmp_path) -> None:
    """
    表のクラスタリングは部品で組まず, 分けるのに使う列などの問いに答えるテンプレート
    で解くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データの場所

    Returns
    ----------
    None
    """
    problem = given(new_problem("表"), tmp_path, "csv")
    problem = with_reduction(problem, written(["クラスタリング"]))
    assert not uses_blocks(problem)
    assert get_value(problem, f"{PART}.role") == "group"
    assert told(problem, f"{PART}.group.columns")
    assert not told(problem, "reduction.problems")


@pytest.mark.parametrize("attached", [True, False])
def test_other_answers_are_kept(attached, tmp_path) -> None:
    """
    部品で組む問題に書き直しても, 前の問題の答えを消さず, 後の段階にも渡さないことを
    確かめる関数

    Parameters
    ----------
    attached: bool
        書き直す前にデータを入れているか
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    tracks(tmp_path / "songs")
    problem = with_reduction(new_problem("曲"), written(["音の分類"]))
    problem = answer(problem, f"{PART}.method", "partial")
    if attached:
        problem = given(problem, tmp_path / "songs")
    parts = problem["ml"]["parts"]
    grouped = with_reduction(problem, written(["クラスタリング"]))
    assert grouped["ml"]["parts"] == parts
    grouped = given(grouped, tmp_path / "songs")
    stages = handoff(grouped)
    assert [block["name"] for block in stages["blocks"]] == CHAIN
    assert (stages["part"]["role"], stages["part"]["output"]) == (
        "group", "cluster")
    assert stages["training"]["monitor"] is None
    assert not any("分類" in text for text in describe(grouped))
    again = with_reduction(grouped, written(["音の分類"]))
    assert again["ml"]["parts"] == parts


def test_table_is_attached_after_words(tmp_path) -> None:
    """
    何の問題かを書いた後で表を入れても, 役割を聞き直さないことと, 文の列から特徴を取
    り出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    place = tmp_path / "voices.csv"
    pd.DataFrame({
        "店": ["駅前店", "本店"] * 20, "点": range(40),
        "声": [f"店員の説明がとても丁寧で、{index} 回目の来店でも安心して選べま"
               "した。次に来るときも、同じ人に相談しながら、ゆっくり時間をかけて"
               "選びたいと思います。" for index in range(40)]
    }).to_csv(place, index=False)
    problem = with_reduction(new_problem("声"), written(["客のグループ化"]))
    problem = attach_data(problem, place)
    assert get_value(problem, f"{PART}.role") == "group"
    assert not uses_blocks(problem)
    assert not told(problem, "reduction.problems")

    # 文の列を 1 件の中身として読む問題
    problem = with_reduction(new_problem("声"), written(
        ["文の埋め込み", "クラスタリング"], "駅前店の声と本店の声が分かれる"))
    problem = attach_data(problem, place)
    blocks = handoff(problem)["blocks"]
    assert [block["name"] for block in blocks] == CHAIN
    assert blocks[1]["settings"]["model"] == "intfloat/multilingual-e5-small"
    assert "文は、表の「声」の列を使う" in [
        entry["text"] for entry in reduction_of(problem)["assumed"]]
    wrong = {**problem, "blocks": {"read_items": {"text_column": "無い"}}}
    assert "文の列「無い」が" in told(wrong, "reduction.problems")


@pytest.mark.parametrize("role", ["compose", "own"])
def test_own_way_is_kept(role, tmp_path) -> None:
    """
    式か自分のコードで解くと答えた問題は, 部品で組まないことを確かめる関数

    Parameters
    ----------
    role: str
        役割の答え
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    problem = answer(songs(tmp_path / "songs"), f"{PART}.role", role)
    again = with_reduction(problem, reduction_of(problem))
    assert get_value(again, f"{PART}.role") == role
    assert not uses_blocks(again)


@pytest.mark.parametrize("text", [
    "聴いてみて、まとまりごとに雰囲気が似ている",
    "Gang Starr の曲と Bone Thugs の曲が近くに並ぶ",
    "Gang Starr の曲とほかの曲が離れた所に並ぶ",
    "Gangster の曲と Bone の曲が離れた所に並ぶ",
])
def test_unread_sets_are_told(text, tmp_path) -> None:
    """
    比べる 2 組が読み取れない文と, 離れていることを言わない文では, 組を比べず,
    そのことを仮に決めたこととして見せることを確かめる関数

    Parameters
    ----------
    text: str
        確かめ方の文
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    problem = songs(tmp_path / "songs", text=text)
    assert [block["name"] for block in handoff(problem)["blocks"]] == [
        name for name in CHAIN if name != "compare_sets"]
    assert any("読み取れないので" in entry["text"]
               for entry in reduction_of(problem)["assumed"])


def test_table_needs_files(tmp_path) -> None:
    """
    1 件ごとのファイルと結べない表からは組を読まず, 大文字と全角の違いは同じ値と
    みなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    folder = tmp_path / "songs"
    frame = tracks(folder)
    text = "ＧＡＮＧ ＳＴＡＲＲ と bone thugs が分かれる"
    sets = handoff(songs(folder, text=text))["blocks"][3]["settings"]
    assert (sets["first"], sets["second"]) == ("Gang Starr", "Bone Thugs")
    frame.assign(path="無い.wav").to_csv(folder / "tracks.csv", index=False)
    assert len(handoff(songs(folder, text=text))["blocks"]) == 4


def test_text_table_is_its_own_sets(tmp_path) -> None:
    """
    表の 1 列を文として読むデータでは, 同じ表の別の列から組を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    place = tmp_path / "voices.tsv"
    pd.DataFrame({"文": [f"声 {index}" for index in range(8)],
                  "店": ["駅前店"] * 4 + ["本店"] * 4}).to_csv(
        place, index=False, sep="\t", encoding="cp932")
    problem = with_reduction(new_problem("声"), written(
        ["クラスタリング"], "駅前店の声と本店の声が分かれる"))
    problem = given(problem, place, "csv", {"text_column": "文"})
    blocks = handoff(problem)["blocks"]
    assert blocks[1]["settings"]["model"] == "intfloat/multilingual-e5-small"
    assert blocks[1]["settings"]["seconds"] is None
    assert blocks[3]["settings"]["file_column"] is None
    assert blocks[3]["settings"]["first"] == "駅前店"


def test_longer_name_wins() -> None:
    """
    長い値の中の短い値と, 別の語の一部と, 数だけの値を拾わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = ["Gang", "Gang Starr", "10", "a", "猫", "犬", "京都", "白", "ロック"]
    for text, names in (
        ("gang starr の 10 曲と a", ["Gang Starr"]), ("gangster", []),
        ("犬と猫", ["犬", "猫"]), ("東京都と面白い猫", ["猫"]),
        ("ロックンロールと白い京都", ["白", "京都"]),
    ):
        assert [name for name, _ in named_values(text, values)] == names


@pytest.mark.parametrize("text, apart, listed", [
    ("犬の写真と猫の写真が離れた所に並ぶ", True, True),
    ("犬、猫が別々のまとまりに入る", True, True),
    ("犬は「猫」と区別できる", True, True),
    ("「犬」と「猫」が混ざらない", True, True),
    ("色違いの犬と猫が近くに並ぶ", False, True),
    ("犬と猫の違いを気にせず近くに並ぶ", False, True),
    ("犬と猫は離れなくてよい", False, True),
    ("犬でも猫でも、昼と夜が分かれる", True, False),
])
def test_only_clear_words_are_compared(text, apart, listed) -> None:
    """
    離れていると言い切る文の, 並べて挙げた 2 つだけを比べることを確かめる関数

    Parameters
    ----------
    text: str
        確かめ方の文
    apart: bool
        離れていると言い切る文か
    listed: bool
        2 つを並べて挙げているか

    Returns
    ----------
    None
    """
    assert bool(APART.search(text)) is apart
    assert is_listed(text, named_values(text, ["犬", "猫"])) is listed


def test_two_possible_columns_are_not_compared(tmp_path) -> None:
    """
    2 つの列の違う値が並ぶ文では, どちらを比べるかを決めつけないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    folder = tmp_path / "songs"
    frame = tracks(folder)
    frame["mood"] = ["暗い", "明るい"] * 7
    frame["singer"] = frame["artist"].str.upper() + " "
    frame.to_csv(folder / "tracks.csv", index=False)
    clear = handoff(songs(folder))["blocks"]
    assert clear[3]["settings"]["counts"] == [6, 6]
    text = "暗い曲と明るい曲で、Gang Starr と Bone Thugs が離れる"
    assert len(handoff(songs(folder, text=text))["blocks"]) == 4


@pytest.mark.parametrize("value, word", [
    ("文", "部品の名前を付けて"), ({"無い部品": {}}, "「無い部品」は書けません"),
    ({"read_items": {"path": "x"}}, "書けるのは text_column です"),
    ({"split_clusters": 3}, "書けるのは min_count、max_count です"),
    ({"split_clusters": {"k": 3}}, "書けるのは min_count、max_count です"),
    ({"split_clusters": {"min_count": 1}}, "2 以上"),
    ({"split_clusters": {"min_count": 5, "max_count": 4}}, "min_count 以上"),
    ({"split_clusters": {"min_count": 2.5}}, "1 以上の整数"),
    ({"public_features": {"seconds": 0}}, "0 より大きい数"),
    ({"public_features": {"model": 3}}, "文字で"),
    ({"compare_sets": {"wanted": 80}}, "1 以下の数"),
    ({"compare_sets": {"column": "artist"}}, "そろえて書いてください"),
])
def test_wrong_settings_are_told(value: Any, word, tmp_path) -> None:
    """
    部品の設定の間違いを, 直し方の分かる文で伝えて止めることを確かめる関数

    Parameters
    ----------
    value: Any
        部品の設定
    word: str
        伝える文の一部
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    problem = {**songs(tmp_path / "songs"), "blocks": value}
    assert word in told(problem, "blocks")
    assert "assumed" not in reduction_of(problem)
    with pytest.raises(ValueError):
        handoff(problem)


def test_written_settings_are_used(tmp_path) -> None:
    """
    書いた設定が既定値に代わり, 見つからない組と, 音声でないデータの長さは断ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    folder = tmp_path / "songs"
    sets = {"column": "artist", "first": "Gang", "second": "Gang Starr"}
    problem = {**songs(folder, text="聴いて確かめる"), "blocks": {
        "public_features": {"model": "org/model", "layer": 4},
        "split_clusters": {"min_count": 4, "max_count": 4},
        "compare_sets": sets}}
    assert settings_fault(problem["blocks"]) == ""
    settings = {block["name"]: block["settings"]
                for block in handoff(problem)["blocks"]}
    assert settings["public_features"] == {"model": "org/model", "layer": 4,
                                           "seconds": 30}
    assert settings["compare_sets"]["counts"] == [2, 6]
    texts = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    assert "まとまりの数は 4 にする" in texts
    assert any("org/model の 4 層目で" in text for text in texts)

    wrong = {**problem, "blocks": {"compare_sets": {**sets, "first": "無い"}}}
    assert "「無い」と「Gang Starr」が 2 件以上ずつ" in told(
        wrong, "reduction.problems")
    wrong = {**songs(folder), "blocks": {"compare_sets": {"together": "x"}}}
    assert "「x」が、tracks.csv にありません" in told(wrong, "reduction.problems")
    photos = given({**problem, "blocks": {"public_features": {"seconds": 3}}},
                   folder, "image_folder")
    assert "音声だけです" in told(photos, "reduction.problems")


def test_empty_items_and_data_are_told() -> None:
    """
    データと, 空の項目を伝え, データを入れるまでは渡せないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("曲"), {
        "problems": [{"kind": "クラスタリング"}]})
    assert {item["id"] for item in check(problem)} == {
        "data.source", "reduction.solved", "reduction.data", "reduction.use",
        "reduction.check"}
    assert not is_ready(problem)


def test_version_follows_words(tmp_path) -> None:
    """
    学習のコードを決める文を変えたときだけ, 答えのバージョンが替わることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    problem = songs(tmp_path / "songs")
    version = answer_version(problem)
    same = with_reduction(problem, {**written(
        ["表現学習", "クラスタリング"]), "use": {"text": "別の使い方"}})
    other = with_reduction(problem, written(
        ["表現学習", "クラスタリング"], "聴いて確かめる"))
    assert answer_version(same) == version
    assert answer_version(other) != version
    assert answer_version({**problem, "blocks": {
        "split_clusters": {"max_count": 5}}}) != version


@pytest.mark.parametrize("kind, block", [
    ("曲 の クラスタリング", "split_clusters"), ("表現 学習", "public_features"),
    ("表現学習と分類", None), ("反クラスタリング", None),
])
def test_block_names_are_read(kind, block) -> None:
    """
    決まった言い方だけを, 部品のある問題として読むことを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    block: Optional[str]
        部品の名前

    Returns
    ----------
    None
    """
    assert block_of(kind) == block
