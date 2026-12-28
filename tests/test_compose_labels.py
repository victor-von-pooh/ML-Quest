"""
役割「式で組み立てる」の, 求める値の行と列に付ける名前の読み取り, 直す所, 式に名
前を書いたときの直す案, 書き出すファイルを確認するテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import yaml

from composed import PART, composed
from ml_quest import answer, make_project
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_skeleton import compose_readme

# 装置の置き場所, 時間ごとの出力, 計算をそろえるために長さ 1 の軸を足した表
NAMES = """
p: 求める [旋盤, 炉, 検査台] x [横 (m), 縦 (m)], 0..10
P: 求める 24 x [1 号機, 2 号機], 0..600
q: 求める [東, 西], 0..1
w: 求める 1 x [東, 西] x [朝, 夜], 0..1
"""
TERMS = "合計: sum(p^2) + sum(P^2) + sum(q^2) + sum(w^2)"


@pytest.mark.parametrize(("body", "expected"), [
    ("[旋盤, 炉, 検査台] x [横 (m), 縦 (m)], 0..10",
     {"shape": [3, 2], "rows": ["旋盤", "炉", "検査台"],
      "columns": ["横 (m)", "縦 (m)"], "low": 0, "high": 10}),
    # 片方だけに付けた名前
    ("24 x [1 号機, 2 号機]", {"shape": [24, 2],
                         "columns": ["1 号機", "2 号機"]}),
    ("[A, B, C] x 2", {"shape": [3, 2], "rows": ["A", "B", "C"]}),
    ("[A, B, C]", {"shape": [3], "rows": ["A", "B", "C"]}),
    ("[A, B] x 2 x 3", {"shape": [2, 2, 3], "rows": ["A", "B"]}),
    ("2 x 3 x [A, B]", {"shape": [2, 3, 2], "columns": ["A", "B"]}),
    # 計算をそろえるために足した, 長さ 1 の軸
    ("1 x [A, B] x [朝, 夜]", {"shape": [1, 2, 2], "rows": ["A", "B"],
                           "columns": ["朝", "夜"]}),
    ("1 x [横, 縦]", {"shape": [1, 2], "columns": ["横", "縦"]}),
    ("[A, B, C] x 1", {"shape": [3, 1], "rows": ["A", "B", "C"]}),
    # 範囲の後に書いた名前, 全角の記号, 引用符, 数の名前
    ("0..1、［「月」、'火'］ × [1, 2]",
     {"shape": [2, 2], "low": 0, "high": 1, "rows": ["月", "火"],
      "columns": ["1", "2"]}),
    # 名前の中の x や種類の語は, 区切りや種類とは読まない
    ("[対数の列, max] x [x 軸, y*z], 複素数",
     {"shape": [2, 2], "rows": ["対数の列", "max"],
      "columns": ["x 軸", "y*z"], "complex": True})
])
def test_labels_become_table_titles(body: str, expected: dict) -> None:
    """
    数の代わりに並べた名前から, 形と, 結果の表の行と列の名前を読む
    """
    reading = read_compose(f"p: 求める {body}", "合計: sum(abs(p)^2)")
    assert reading.faults == []
    assert compose_config(reading)["unknowns"] == {"p": expected}


@pytest.mark.parametrize("body", ["3 x 2, 0..10", "5", "0..1", ""])
def test_plain_shapes_have_no_labels(body: str) -> None:
    """
    名前を付けなければ, 今までと同じ項目だけを書き出す. 名前を知らない ML-Found
    でも学習できる
    """
    reading = read_compose(f"p: 求める {body}", "合計: sum(p^2)")
    assert reading.faults == []
    assert not {"rows", "columns"} & set(reading.unknowns["p"])


@pytest.mark.parametrize(("body", "words", "example"), [
    ("[A, B, A]", "同じ名前が 2 つ以上あります (A)", ""),
    ("[A, , B]", "「[A, , B]」に、空の名前があります", ""),
    ("[]", "「[]」に、名前がありません", ""),
    ("3 x 2, [A, B, C]", "行や列の名前は、数の代わりに書きます", ""),
    # 結果の 1 つの表の, 行にも列にもならない所
    ("2 x [A, B] x 3", "行になる 1 つ目の並びと、列になる最後の並びだけ", ""),
    ("[A, B] x 2 x [C, D]", "間にほかの並びを書けません", ""),
    ("[A, B] x [C, D] x [E, F]", "間にほかの並びを書けません", ""),
    # 数だけを並べたものは, 形のつもりで書いたもの
    ("[8, 2]", "「[8, 2]」を読めません", "p: 求める 8 x 2"),
    ("[A, B] x 朝", "名前を並べた [東, 西] x 2", "")
])
def test_unusable_labels_are_told(
    body: str, words: str, example: str
) -> None:
    """
    表の見出しにできない名前は, 書いた時点で直し方を伝える
    """
    faults = read_compose(f"p: 求める {body}", "合計: sum(p^2)").faults
    found = next(fault for fault in faults if fault.field == "names")
    assert words in found.message and found.example == example


@pytest.mark.parametrize(("formula", "fixed"), [
    ("p[旋盤, 横] - p[1, 0] >= 2", "p[0, 0] - p[1, 0] >= 2"),
    ("p[検査台] - p[炉] >= 2", "p[2] - p[1] >= 2"),
    ("p['旋盤', '縦 (m)'] >= 2", "p[0, 1] >= 2"),
    # 列の名前だけなら, 全ての行のその列
    ("p[横] >= 2", "p[:, 0] >= 2"),
    ("sum(P[2 号機]) >= 2", "sum(P[:, 1]) >= 2"),
    ("P[0:12, 1 号機] >= 2", "P[0:12, 0] >= 2"),
    ("q[東] <= q[西]", "q[0] <= q[1]"),
    ("w[0, 西, 夜] >= 1", "w[0, 1, 1] >= 1"),
    # 行と列が逆のものと, 名前だけのものは, 直した式を決められない
    ("p[横, 旋盤] >= 2", None), ("旋盤 >= 2", None)
])
def test_labels_in_formulas_are_numbered(
    formula: str, fixed: Optional[str]
) -> None:
    """
    式に行や列の名前を書いたら, 番号で書くことと, 直した式を伝える
    """
    faults = read_compose(NAMES, f"{TERMS}\n間: {formula}").faults
    assert [fault.line for fault in faults] == [2]
    assert "0 から数えた番号で" in faults[0].message
    assert faults[0].example == (f"間: {fixed}" if fixed else "")
    if fixed:
        assert read_compose(NAMES, f"{TERMS}\n間: {fixed}").faults == []


def test_defined_names_win_over_labels() -> None:
    """
    行の名前と同じ名前を式で使うものに書いていれば, 式ではその値を使う
    """
    names = "東: 1\nq: 求める [東, 西], 0..1"
    assert read_compose(names, "合計: q[東] + q[0]").faults == []
    faults = read_compose(names, "合計: q[東] + q[西]").faults
    assert faults[0].example == "合計: q[東] + q[1]"


def test_project_keeps_labels(tmp_path: Path) -> None:
    """
    書き出した設定に名前が入り, README に, 名前を付けた表の置き場を書く
    """
    problem = answer(composed("layout"), f"{PART}.compose.names",
                     "p: 求める [1 台目, 2 台目, 3 台目] x [横, 縦], -3..3")
    make_project(problem, tmp_path)
    config = yaml.safe_load(
        (tmp_path / "configs/default/train.yaml").read_text(encoding="utf-8")
    )
    assert config["compose"]["unknowns"]["p"]["rows"] == [
        "1 台目", "2 台目", "3 台目"
    ]
    assert "`solution_<名前>`" in compose_readme(problem)

    # 名前を付けなければ, 無い表のことは書かない
    plain = answer(problem, f"{PART}.compose.names", "p: 求める 3 x 2, -3..3")
    assert "`solution_<名前>`" not in compose_readme(plain)
