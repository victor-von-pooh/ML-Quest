"""
役割「式で組み立てる」の, データの 1 件ごとに求める値 (件ごと) の読み取り, 直す所,
大きさの確認を確かめるテスト
"""
from typing import Optional

import pytest

from ml_quest.compose import compose_config, read_compose

# 16 x 16 の画像と, 商品の表の列 (値段は 1 列の表)
DATA = {"image": [1, 16, 16], "値段": [1], "重さ": []}

# 枚数の違うグラフのデータ
GRAPH = {"頂点_x": {"per": "node", "shape": [2]},
         "枚": {"per": "node", "shape": []},
         "正解": {"per": "graph", "shape": [1]}}


@pytest.mark.parametrize(("body", "expected"), [
    ("件ごと 16", {"each": True, "shape": [16]}),
    ("件ごと x 16", {"each": True, "shape": [16]}),
    ("1 件ごとに 16 個", {"each": True, "shape": [16]}),
    ("データの 1 行ごと, 16", {"each": True, "shape": [16]}),
    ("件ごと 3 x 64, -1..1", {"each": True, "shape": [3, 64], "low": -1,
                             "high": 1}),
    # 形を書かなければ, 1 件に 1 つの数
    ("件ごと", {"each": True, "shape": []}),
    ("0..1, 件ごと", {"each": True, "shape": [], "low": 0, "high": 1}),
    ("件ごと, 0/1", {"each": True, "shape": [], "binary": True}),
    ("件ごと, 3 択", {"each": True, "shape": [], "choice": 3}),
    ("件ごと, 順列 4", {"each": True, "order": 4}),
    ("件ごと, 整数, 0..5", {"each": True, "shape": [], "integer": True,
                           "low": 0, "high": 5}),
    # 名前は, 結果の表の列の見出しになる
    ("件ごと x [横, 縦]", {"each": True, "shape": [2],
                          "columns": ["横", "縦"]}),
    ("件ごと [横, 縦]", {"each": True, "shape": [2],
                        "columns": ["横", "縦"]}),
    ("件ごと 3 x [横, 縦]", {"each": True, "shape": [3, 2],
                            "columns": ["横", "縦"]}),
    # 名前の並びを先に書いても同じ
    ("[横, 縦], 件ごと", {"each": True, "shape": [2],
                         "columns": ["横", "縦"]}),
    ("3 x [横, 縦], 0..1, 件ごと", {"each": True, "shape": [3, 2], "low": 0,
                                   "high": 1, "columns": ["横", "縦"]}),
    # 今までどおり, 数を書いた形
    ("500 x 16", {"shape": [500, 16]})
])
def test_values_for_each_row_are_read(body: str, expected: dict) -> None:
    """
    件の数を書かずに, 1 件分の形だけを書いた求める値を読む
    """
    reading = read_compose(f"w: 求める {body}", "計: sum(w) + sum(重さ)", "",
                           DATA)
    assert reading.faults == []
    assert compose_config(reading)["unknowns"] == {"w": expected}


@pytest.mark.parametrize(("body", "words"), [
    ("画像ごとに 16", "「z: 求める 件ごと 16」のように"),
    ("16 件ごと", "「z: 求める 件ごと 16」のように"),
    ("件ごと [横, 縦] x 3", "名前を付けられるのは、結果の表の列になる"),
    ("[赤, 青] x [横, 縦], 件ごと", "名前を付けられるのは、結果の表の列になる"),
    ("件ごと [横, 横]", "同じ名前が 2 つ以上あります"),
    ("件ごと, 整数", "整数を求めるには、範囲が必要です")
])
def test_unreadable_rows_are_told(body: str, words: str) -> None:
    """
    件ごとのつもりで書いた読めない形には, 書き方を伝える
    """
    reading = read_compose(f"w: 求める {body}", "計: sum(重さ)", "", DATA)
    assert words in reading.faults[0].message


def test_forgotten_word_is_told() -> None:
    """
    「求める」を付け忘れた行には, 付けた書き方を伝える
    """
    reading = read_compose("w: 件ごと 16", "計: sum(重さ)", "", DATA)
    assert "「求める」を付けて" in reading.faults[0].message


@pytest.mark.parametrize(("terms", "data", "words"), [
    ("計: sum(w^2)", DATA, "どの式もデータを使っていないので"),
    ("計: sum(w^2)", {}, "データが無いので"),
    ("計: sum((w - 重さ)^2)", DATA, None)
])
def test_rows_need_data(terms: str, data: dict, words: str) -> None:
    """
    件の数を決めるデータの無い課題では, 書き出す前に伝える
    """
    reading = read_compose("w: 求める 件ごと", terms, "", data)
    assert len(reading.faults) == int(words is not None)
    assert words is None or words in reading.faults[0].message


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("z: 求める 件ごと 8\nG: モデル z -> image と同じ",
     "差: mse(G(z), image)", None),
    ("a, b: 求める 件ごと", "差: mean((a * 重さ + b)^2)", None),
    # 件の数だけの並びと, 1 列の表は, そのままでは計算できない
    ("w: 求める 件ごと", "差: mean((w - 値段)^2)", "値段[:, 0] と書くと"),
    ("w: 求める 件ごと", "差: mean((w - 値段[:, 0])^2)", None),
    ("w: 求める 件ごと 3", "差: mean((w[:, 0] - 重さ)^2)", None),
    # 始めの値は, 1 件分の形に合わせて書ける
    ("c: 1, 2, 3\nw: 求める 件ごと 3, 始め c",
     "差: mean((w[:, 0] - 重さ)^2)", None),
    ("c: 1, 2\nw: 求める 件ごと 3, 始め c",
     "差: mean((w[:, 0] - 重さ)^2)", "求める値の大きさと合いません")
])
def test_rows_are_as_many_as_data(
    names: str, terms: str, words: str
) -> None:
    """
    件ごとの値を, データと同じ件数の値として, 式の大きさを確かめる
    """
    reading = read_compose(names, terms, "", DATA)
    assert len(reading.faults) == int(words is not None)
    assert words is None or words in reading.faults[0].message


@pytest.mark.parametrize(("formula", "fits"), [
    ("mean((G(z[枚], 頂点_x) - 正解[枚])^2)", True),
    ("mean((G(z, 頂点_x) - 正解[枚])^2)", False)
])
def test_rows_of_graphs(formula: str, fits: bool) -> None:
    """
    グラフのデータでは, 1 枚のグラフを 1 件とみなす
    """
    data = {name: trait["shape"] for name, trait in GRAPH.items()}
    reading = read_compose("z: 求める 件ごと 4\nG: モデル 4, 2 -> 1",
                           f"差: {formula}", "", data, GRAPH)
    assert (reading.faults == []) == fits
    assert fits or "グラフごとの値" in reading.faults[0].message


@pytest.mark.parametrize(("names", "formula", "words"), [
    ("s: 求める 30 x 1", "M(高さ) * s[graph]",
     "「s: 求める 件ごと 1」と書いて、「s[graph]」のように"),
    ("s: 求める 30, 0..2", "M(高さ)[:, 0] * s[graph]", "「s: 求める 件ごと」"),
    ("s: 求める 30 x 1\n倍 = exp(s)", "M(高さ) * 倍[graph]",
     "「s: 求める 件ごと 1」"),
    ("s: 求める 3 x 30", "M(高さ)[:, 0] * s[0, graph]",
     "「s: 求める 件ごと 3」"),
    ("s: 求める 30 x 1", "M(長さ) * s[graph[始点]]", "「s[graph[始点]]」"),
    ("c: 1, 2, 3", "M(高さ)[:, 0] * c[graph]", "グラフごとの表に列として"),
    ("s: 求める 30 x 1", "sum_at(M(高さ), graph, s) - s",
     "s は数を決めた値で、渡したグラフの数と合いません"),
    ("p: 求める 50 x 1", "M(p[始点]) - 長さ", "番号の「node[始点]」で選んで"),
    # 渡すたびに数え直されない選び方
    ("s: 求める 件ごと 1", "M(高さ) * s[graph]", None),
    ("s: 求める 件ごと 1", "sum_at(M(高さ), graph, s) - s", None),
    ("p: 求める 50 x 1", "M(p[node[始点]]) - 長さ", None),
    ("s: 求める 4 x 1", "M(高さ) * s[0]", None)
])
def test_fixed_rows_are_not_chosen_by_graph(
    names: str, formula: str, words: Optional[str]
) -> None:
    """
    何枚かずつ渡すグラフの番号は渡すたびに数え直すので, 数を決めた値を選ぶ式に
    は, グラフ 1 枚ごとに求める書き方を伝える
    """
    link = {"per": "edge", "shape": [], "points_to": "node"}
    traits = {
        "高さ": {"per": "node", "shape": [1]},
        "長さ": {"per": "edge", "shape": [1]},
        "node": {"per": "node", "shape": []},
        "graph": {"per": "node", "shape": [], "points_to": "graph"},
        "始点": link, "終点": link, "nodes": {"per": "graph", "shape": [1]}
    }
    data = {name: trait["shape"] for name, trait in traits.items()}
    reading = read_compose(f"{names}\nM: モデル 1 -> 1",
                           f"差: mean(({formula})^2)", "", data, traits)
    assert len(reading.faults) == int(words is not None)
    assert words is None or words in reading.faults[0].message


def test_fixed_rows_fit_when_all_graphs_are_given() -> None:
    """
    モデルの無い課題では, 全てのグラフを一度に渡すので, 数を決めた値も選べる
    """
    traits = {"高さ": {"per": "node", "shape": [1]},
              "graph": {"per": "node", "shape": [], "points_to": "graph"}}
    data = {name: trait["shape"] for name, trait in traits.items()}
    reading = read_compose("s: 求める 30 x 1",
                           "差: mean((s[graph] - 高さ)^2)", "", data, traits)
    assert reading.faults == []


@pytest.mark.parametrize(("body", "written", "right"), [
    ("件ごと x [横, 縦]", "w[横]", "w[:, 0]"),
    ("件ごと x [横, 縦]", "w[:, 縦]", "w[:, 1]"),
    ("24 x [横, 縦]", "w[0, 縦]", "w[0, 1]")
])
def test_column_names_in_formulas_are_numbered(
    body: str, written: str, right: str
) -> None:
    """
    列の名前で値を選んだ式には, 件の軸を数えた番号で直した例を見せる
    """
    reading = read_compose(f"w: 求める {body}",
                           f"差: mean({written}^2) + sum(重さ)", "", DATA)
    assert reading.faults[0].example == f"差: mean({right}^2) + sum(重さ)"


def test_column_names_are_placed_after_rows() -> None:
    """
    直した例を作れないときも, 列の番号を選ぶ書き方を伝える
    """
    reading = read_compose("w: 求める 件ごと 3 x [横, 縦]",
                           "差: mean(w[0, 横]^2) + sum(重さ)", "", DATA)
    assert "w[:, :, 0] のように" in reading.faults[0].message
