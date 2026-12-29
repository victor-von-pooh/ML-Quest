"""
役割「式で組み立てる」の, 表の文字の列の種類ごとに求める値 (材質ごと) の読み取りと,
数が種類の数と合わないときの案内を確認するテスト
"""
from pathlib import Path

import pandas as pd
import pytest

from ml_quest import attach_data, reread_data
from ml_quest.compose import read_compose
from ml_quest.compose_role import read_composed
from test_compose_kinds import (
    COLUMNS, STRETCH, compose_errors, traits_of, write_records
)
from test_folder_pairs import started, written

MATERIALS, SHOPS = ["ゴム", "木", "鉄"], ["北", "南"]
KINDS = traits_of(材質=MATERIALS, 店=SHOPS, 産地の店=["東", "西"],
                  label=["低い", "高い"], 件=["甲", "乙"])
DATA = {**COLUMNS, **dict.fromkeys(KINDS, [1]), "番号": [1]}
RUBBED = {"shape": [3], "rows": MATERIALS}


def read_line(body: str, terms: str = "差: mean(k^2)"):
    """
    求める値の 1 行と式を読む関数

    Parameters
    ----------
    body: str
        「k: 求める」の後
    terms: str = "差: mean(k^2)"
        小さくするもの

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(
        f"k: 求める {body}", terms, data=DATA,
        traits={**KINDS, "メモ": {"text": True, "column": "メモ"}}
    )

    return reading


@pytest.mark.parametrize("body, wanted", [
    ("材質ごと", RUBBED),
    ("材質ごと, 0..2", {**RUBBED, "low": 0, "high": 2}),
    ("0..2, 材質 ごとに", {**RUBBED, "low": 0, "high": 2}),
    ("材質の種類ごと", RUBBED),
    ("材質毎, 複素数", {**RUBBED, "complex": True}),
    ("材質ごと, 3 択", {**RUBBED, "choice": 3}),
    ("材質ごと, 始め 16 通り", RUBBED),

    # 種類ごとに何個もの値. 間の x は省いてもよい
    ("材質ごと x 8", {**RUBBED, "shape": [3, 8]}),
    ("材質ごとに 8 個", {**RUBBED, "shape": [3, 8]}),
    ("材質ごと x [横, 縦]", {**RUBBED, "shape": [3, 2],
                            "columns": ["横", "縦"]}),
    ("8x材質ごと", {"shape": [8, 3], "columns": MATERIALS}),
    ("材質ごと x 店ごと", {**RUBBED, "shape": [3, 2], "columns": SHOPS}),
    ("材質ごと店ごと", {**RUBBED, "shape": [3, 2], "columns": SHOPS}),

    # 英字の名前と, ほかの列の名前で終わる名前
    ("labelごと x 8", {"shape": [2, 8], "rows": ["低い", "高い"]}),
    ("label ごと x 8", {"shape": [2, 8], "rows": ["低い", "高い"]}),
    ("産地の店ごと", {"shape": [2], "rows": ["東", "西"]}),

    # 並べた名前の中の語は, 名前のまま
    ("[材質ごと, 店ごと]", {"shape": [2], "rows": ["材質ごと", "店ごと"]})
])
def test_kinds_are_counted(body: str, wanted: dict) -> None:
    """
    「材質ごと」は種類の数になり, 結果の表の行か列に種類の名前が付く
    """
    reading = read_line(body)
    assert reading.faults == []
    assert reading.unknowns["k"] == wanted


@pytest.mark.parametrize("body, words", [
    ("素材ごと", "「k: 求める 材質ごと」のように、文字の列の名前を書きます (使える"
                 "列: 材質、店、産地の店、label)。"),
    ("店", "種類ごとに求めるなら、「k: 求める 店ごと」のように"),
    ("画像ごとに 16", "「k: 求める 件ごと 16」のように"),
    ("材質ごと x 件ごと", "「k: 求める 件ごと 16」のように"),
    ("番号ごと", "番号 には種類ごとの番号が付いていないので、種類の数が分かりません"
                 "。"),
    ("メモごと x 8", "メモ には種類ごとの番号が付いていないので")
])
def test_unknown_kinds_are_told(body: str, words: str) -> None:
    """
    種類の数が分からない書き方には, 使える列と, 数で書く書き方と, データの 1 件ごと
    に求める書き方を伝える
    """
    [fault] = read_line(body).faults
    assert words in fault.sentence


def test_kinds_need_data() -> None:
    """
    データを入れる前に「材質ごと」と書いた人には, 先に入れるように伝える
    """
    [fault] = read_compose("k: 求める 材質ごと", "差: mean(k^2)").faults
    assert "その列のあるデータを先に入れてください" in fault.sentence


@pytest.mark.parametrize("body, words", [
    ("2", "k[材質] の番号 材質 は 0 から 2 までですが、k にあるのは 0 から 1 までで"
          "す。"),
    ("[ゴム, 木]", "k[材質] の番号 材質 は 0 から 2 までですが"),
    ("5", "材質 は 3 種類なので、k の 5 個のうち、後ろの 2 個は使われません。")
])
def test_other_counts_are_told(body: str, words: str) -> None:
    """
    求める数が種類の数と違えば, 「材質ごと」と書けば合うことを伝える. 伝えた通りに
    書くと, 直す所も確認を求める所も無くなる
    """
    terms = "差: mean((k[材質] * 力 - 力)^2)"
    reading = read_line(body, terms)
    [told] = reading.faults or reading.notes
    assert bool(reading.faults) is (body != "5")
    assert words in told.message
    fixed = told.message.split("「k: 求める ")[1].split("」")[0]
    assert fixed == "材質ごと"
    reading = read_line(fixed, terms)
    assert reading.faults == reading.notes == []


def test_each_item_comes_first() -> None:
    """
    「件ごと」は, 件という名前の列があっても, データの 1 件ごとと読む. その列の種類
    ごとに求めたい人には, 列の名前を変えるように伝える
    """
    terms = "差: mean((k * 力[:, 0] - 1)^2)"
    reading = read_line("件ごと", terms)
    assert reading.unknowns["k"] == {"each": True, "shape": []}
    [note] = reading.notes
    assert "件 の列の種類ごとではありません" in note.message
    assert "列の名前を" in note.message
    assert read_line("材質ごと", "差: mean((k[材質] - k[件])^2)").faults

    # 件という名前の列が無ければ, 何も伝えない
    reading = read_compose("k: 求める 件ごと", terms, data=COLUMNS)
    assert reading.faults == reading.notes == []


def test_added_kinds_need_no_change(tmp_path: Path) -> None:
    """
    データに新しい材質の行を足しても, 答えを書き直さずに, 種類の数だけ求める
    """
    path = write_records(tmp_path)
    problem = written(attach_data(started(), str(path)), STRETCH)
    counted = written(problem, (STRETCH[0].replace("材質ごと", "4"),
                                STRETCH[1]))
    assert read_composed(problem).unknowns == read_composed(counted).unknowns
    table = pd.read_csv(path)
    added = table.tail(2).assign(材質="鉄")
    pd.concat([table, added]).to_csv(path, index=False)
    problem, counted = reread_data(problem), reread_data(counted)
    assert compose_errors(problem) == []
    held = read_composed(problem).unknowns["伸びやすさ"]
    assert held["shape"] == [5] and held["rows"][-1] == "鉄"
    [message] = compose_errors(counted)
    assert "「伸びやすさ: 求める 材質ごと」のように" in message
