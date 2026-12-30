"""
大きさの違うグラフが何枚も入ったデータを, 役割「式で組み立てる」で, 頂点と辺の
列の名前のまま式に書き, 学習の終わりまで進めることを確認するテスト
"""

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import PART
from ml_quest import (
    answer, apply_recipe, attach_data, check, form_support, make_project,
    new_problem, next_steps, project_error, questions, recipe_from,
    record_project, stage_needs
)
from ml_quest.bridge import graph_recipe
from ml_quest.compose_guide import own_samples
from ml_quest.compose_role import compose_faults
from ml_quest.content_shapes import COUNTED_COLUMNS, MAX_KINDS

pytest.importorskip("ml_eda.graphset")

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose", "ml_modelcontrol",
            "ml_inference.formula_tables")

# 分け方
SPLIT = {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}

# 道のりの短い方を, 辺の両方の向きに何度も伝える式
WAYS = (
    "M: モデル 1 -> 1\n"
    "t: 5 回, 始め 5 * (1 - 駅), 次 min(t, "
    "min_at(t[始点] + M(長さ), 終点, t), min_at(t[終点] + M(長さ), 始点, t))"
)
FAR = "差との比 (小さいほど良い): " \
      "norm(t[-1] - 道のり) / norm(道のり - mean(道のり))"

# 課題の名前から, 式で使うもの, 小さくするものと守る条件, 確認に使う値, 確認に
# 使う値の上限, config の差分. 答えのある課題, 答えが無く条件だけの課題, モデル
# の無い課題, モデルを使わずに町ごとの値を求める課題 (辺に配る値, 頂点に配る値,
# 町ごとにまとめた値と比べる値)
TASKS = {
    "ways": (WAYS, "差: mse(t[-1], 道のり)", FAR, 0.2,
             ("trainer.epochs=150",)),
    "rules": (WAYS + "\nu = t[-1]",
              "大きく: -mean(u)\n行き: 100 * (u[終点] - u[始点] <= 長さ)\n"
              "帰り: 100 * (u[始点] - u[終点] <= 長さ)", FAR, 0.2,
              ("trainer.epochs=150",)),
    "ratio": ("k: 求める 1, 0..5",
              "差: mean((abs(道のり[終点] - 道のり[始点]) - k * 長さ)^2)",
              "1 とのずれ (小さいほど良い): abs(k - 1)", 0.01, ()),
    "towns": ("s: 求める 件ごと 1\nu: 求める 件ごと 1\nv: 求める 件ごと 1",
              "道: mean((長さ - s[graph[始点]])^2)\n"
              "点: mean((道のり - u[graph])^2)\n"
              "町: mean((v * nodes - sum_at(道のり, graph, v))^2)",
              "平均とのずれ (小さいほど良い): "
              "max(abs(s - sum_at(長さ, graph[始点], s) / edges)) + "
              "max(abs(u - sum_at(道のり, graph, u) / nodes)) + "
              "max(abs(u - v))", 0.01, ()),
}


def write_water(root: Path) -> Path:
    """
    名前のぶつかる列, 文字の列, 欠けた値と, 網ごとの表を持つ, 水道の網を書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    path: Path
        頂点, 辺, 網の表のあるフォルダ
    """
    path = root / "water"
    path.mkdir()
    sizes = {f"地区{index}": 4 + index for index in range(6)}
    pd.DataFrame([
        {"地区": town, "弁": index, "高さ": index * 0.5, "max": 1.5,
         "種類": ("タンク", "蛇口", "継ぎ目")[index % 3], "重さ": index + 1.0,
         "水 圧": index * 0.1 if index else None, "nodes": 2.0,
         "メモ": f"{town}-{index}"}
        for town, size in sizes.items() for index in range(size)
    ]).to_csv(path / "nodes.csv", index=False)
    pd.DataFrame([
        {"地区": town, "from": index - 1, "to": index, "重さ": index * 2.0,
         "材": ("鉄", "樹脂")[index % 2]}
        for town, size in sizes.items() for index in range(1, size)
    ]).to_csv(path / "edges.csv", index=False)
    pd.DataFrame({"地区": list(sizes), "使う水": np.arange(6) * 1.5}).to_csv(
        path / "graphs.csv", index=False
    )

    return path


def write_roads(root: Path, count: int = 30) -> Path:
    """
    町ごとに大きさの違う道の網と, 駅までの道のりを書く関数

    Parameters
    ----------
    root: Path
        書く場所
    count: int = 30
        町の数

    Returns
    ----------
    path: Path
        頂点と辺の表のあるフォルダ
    """
    path, numbers = root / "roads", np.random.default_rng(0)
    path.mkdir()
    nodes, edges = [], []
    for town in range(count):
        # 駅から枝分かれする道. 辺を書く向きは 1 つおきに逆
        size, far = 6 + town % 5, [0.0]
        for index in range(1, size):
            start = (index - 1) // 2
            length = float(numbers.uniform(0.2, 1.0))
            far.append(far[start] + length)
            ends = (start, index) if index % 2 else (index, start)
            edges.append({"町": f"町{town}", "始点": f"P{ends[0]}",
                          "終点": f"P{ends[1]}", "長さ": length})
        nodes += [{"町": f"町{town}", "交差点": f"P{index}",
                   "駅": int(index == 0), "道のり": way}
                  for index, way in enumerate(far)]
    pd.DataFrame(nodes).to_csv(path / "nodes.csv", index=False)
    pd.DataFrame(edges).to_csv(path / "edges.csv", index=False)

    return path


def graph_problem(
    source: Path, names: str = "", terms: str = "", measures: str = "",
    copies: Optional[Path] = None
) -> dict:
    """
    グラフのデータを入れ, 式で組み立てる問題の設定を作る関数

    Parameters
    ----------
    source: Path
        グラフのデータ
    names: str = ""
        式で使うもの (空なら, 式の問いに答えない)
    terms: str = ""
        小さくするものと守る条件
    measures: str = ""
        結果の確認に使う値
    copies: Optional[Path] = None
        データをコピーする場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("道の網")
    for key, value in (
        ("issue.kind", "build"), ("issue.pain", "駅までの道のりを知りたい。"),
        ("ml.use", True), (f"{PART}.keeps", ["solution"]),
        (f"{PART}.what", "交差点ごとの道のり"), (f"{PART}.role", "compose")
    ):
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(source),
                          copy_to=str(copies) if copies else None)
    for key, value in (
        ("compose.names", names), ("compose.terms", terms),
        ("compose.measures", measures), ("baseline", "今の解き方")
    ):
        problem = answer(problem, f"{PART}.{key}", value) if value else problem
    problem = answer(problem, "verification.success", "今の解き方より良い")

    return problem


def names_help(problem: dict) -> str:
    """
    「式で使うものは何ですか」の説明を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        問いの説明
    """
    text = next(item["help"] for item in questions(problem)
                if item["id"] == f"{PART}.compose.names")

    return text


def loaded(problem: dict) -> Any:
    """
    レシピの下書きに書いた読み方で, データを読む関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定

    Returns
    ----------
    data: Any
        ML-EDA の Data
    """
    import ml_eda

    load = recipe_from(problem)["load"]
    data = ml_eda.load_data(load["path"], loader=load["loader"],
                            **(load["options"] or {}))

    return data


def test_names_match_dataset(tmp_path: Path) -> None:
    """
    式で使えると伝えた名前は, ML-EDA が書き出す配列と 1 つずつ合い, 何ごとの値か
    と種類の数も同じになる
    """
    import ml_eda
    from ml_eda import graphset

    problem = graph_problem(write_water(tmp_path), "p: 求める 1",
                            "差: mean((高さ - p)^2)")
    traits = problem["data"]["shapes"]
    assert {"高さ", "max_", "node_重さ", "edge_重さ", "node_nodes", "水_圧",
            "水_圧_known", "種類", "材", "使う水", "from_", "to"} <= set(traits)
    assert "メモ" not in traits and "地区" not in traits

    # 使える名前を全て書き出す
    recipe = graph_recipe(problem, list(traits), SPLIT)
    data = loaded(problem)
    ml_eda.export_dataset(data, recipe, tmp_path / "dataset")
    dataset = ml_eda.load_dataset(tmp_path / "dataset")
    assert set(dataset.joined("train", numpy=True)) == {
        trait["array"] for trait in traits.values()
    }
    for item in dataset.info["arrays"]:
        trait = next(trait for trait in traits.values()
                     if trait["array"] == item["name"])
        assert trait["per"] == item["per"]
        assert trait.get("kinds") == (len(item["kinds"]) if "kinds" in item
                                      else None)

    # 書き写した上限と, ML-EDA が数えて作る列
    assert MAX_KINDS == graphset.MAX_KINDS
    assert set(data.frame.columns) - {"使う水", "地区"} >= set(COUNTED_COLUMNS)


def test_help_shows_both_ways(tmp_path: Path) -> None:
    """
    問いの説明は, グラフの枚数と, 頂点と辺の列の名前と, どちらの向きにもつなが
    る道の書き方を伝える
    """
    text = names_help(graph_problem(write_roads(tmp_path)))
    for words in (
        "列「町」の値ごとに分けた 30 枚のグラフです。",
        "頂点ごとの値: 駅、道のり。辺ごとの値: 長さ。",
        "辺の両端の頂点の番号: 始点、終点。",
        "「sum_at(駅[始点], 終点, 駅) + sum_at(駅[終点], 始点, 駅)」のように",
    ):
        assert words in text

    # 名前の替わった列と, 文字の列の使い方
    text = names_help(graph_problem(write_water(tmp_path)))
    for words in ("max_ (元の名前は「max」)", "node_重さ (元の名前は「重さ」)",
                  "モデルには one_hot(種類, 3) を渡す",
                  "水_圧_known (水_圧 の値があれば 1、欠けていれば 0)"):
        assert words in text


def test_known_names_tell_what_they_belong_to(tmp_path: Path) -> None:
    """
    使える名前の一覧は, 1 つずつ, 頂点と辺とグラフのどれごとの値かを伝える
    """
    problem = graph_problem(write_water(tmp_path), "p: 求める 1")
    known = next(item["known"] for item in questions(problem)
                 if item["id"] == f"{PART}.compose.terms")
    texts = {item["name"]: item["text"] for item in known}
    assert texts["p"] == "p: 求める 1"
    assert texts["高さ"] == "頂点ごとの値"
    assert texts["edge_重さ"] == "辺ごとの値 (元の名前は「重さ」)"
    assert texts["使う水"] == "グラフごとの値"
    assert texts["種類"].startswith("頂点ごとの値 (3 種類の番号。")
    assert texts["from_"] == "辺の始まりの頂点の番号"
    assert texts["graph"] == "頂点がどのグラフのものかの番号"

    # 辺の両端は, 列の名前だけを出す. ほかに抜けている名前は無い
    assert set(problem["data"]["shapes"]) - set(texts) == {"src", "dst"}


def test_dividing_column_is_kept(tmp_path: Path) -> None:
    """
    グラフを分けた列は設定に残し, 後から分け方の変わるデータを読んでも同じ列で
    分ける
    """
    source = write_roads(tmp_path)
    problem = graph_problem(source, *TASKS["ways"][:3])
    kept = {"graph_column": "町", "node_column": "交差点"}
    assert problem["data"]["options"] == kept
    assert recipe_from(problem)["load"]["options"] == kept

    # 別の列でも分けられる表に替わっても, 残した列で読む
    for name in ("nodes.csv", "edges.csv"):
        table = pd.read_csv(source / name)
        table.insert(0, "graph", 0)
        table.to_csv(source / name, index=False)
    assert loaded(problem).source["name_columns"]["node_graph"] == "町"


def test_recipe_holds_used_columns(tmp_path: Path) -> None:
    """
    レシピの下書きは, 式で使う列だけを書き出し, 抜けた列と, 分けられない課題の
    分け方を食い違いとして伝える
    """
    source = write_roads(tmp_path)
    problem = graph_problem(source, *TASKS["ways"][:3])
    recipe = recipe_from(problem)["recipe"]
    assert recipe["unit"] == "graph"
    assert recipe["nodes"] == ["駅", "道のり"] and recipe["edges"] == ["長さ"]
    assert apply_recipe(problem, recipe)["conflicts"] == []
    found = apply_recipe(problem, {**recipe, "nodes": ["駅"]})["conflicts"]
    assert "式で使う頂点の列「道のり」が、書き出す列にありません。" in (
        found[0]["message"]
    )

    # モデルの無い課題は, 全てのグラフを使う
    problem = graph_problem(source, *TASKS["ratio"][:3])
    recipe = recipe_from(problem)["recipe"]
    assert recipe["split"]["method"] == "none"
    found = apply_recipe(problem, {**recipe, "split": SPLIT})["conflicts"]
    assert "グラフを分けられません。" in found[0]["message"]


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("M: モデル from_, 高さ -> 1", "差: mean(M(from_, 高さ)^2)",
     "from_ は番号なので、モデル M にはそのまま渡せません。"
     "高さ[from_] のように、番号で選んだ値を渡してください。"),
    ("M: モデル 種類, 高さ -> 1", "差: mean(M(種類, 高さ)^2)",
     "「種類の印 = one_hot(種類, 3)」の行を足し、"),
    ("M: モデル 高さ -> 種類 と同じ", "差: ce(M(高さ), 種類)",
     "「種類 と同じ」を種類の数の 3 に替え、"),
    ("M: モデル 高さ, max -> 1", "差: mean(M(高さ, max_)^2)",
     "入れたデータの「max」は、式では max_ と書きます。"),
    ("M: モデル 高さ -> 1", "差: mse(M(高さ), 重さ)",
     "式では node_重さ か edge_重さ と書きます。"),
])
def test_misused_names_are_told(
    tmp_path: Path, names: str, terms: str, words: str
) -> None:
    """
    番号をそのままモデルに渡す行と, 元の列の名前のままのモデルの行に, 直し方を伝
    える
    """
    problem = graph_problem(write_water(tmp_path), names, terms)
    assert words in "".join(text for _, text in compose_faults(problem))


# 頂点ごとの値と辺ごとの値と, 網ごとの値を取り違えた式と, 伝える文. 右端は, 文
# に出る直し方から, そのとおりに直した式. M は 1 つの数を 3 つ受け取るモデル
MIXED = [
    # 位置ごとの計算. 頂点と辺と網の, 3 つの組
    ("高さ + edge_重さ", "高さ は頂点ごとの値、edge_重さ は辺ごとの値なので、", {
        "高さ[from_]": "高さ[from_] + edge_重さ",
        "sum_at(edge_重さ, to, 高さ)": "高さ + sum_at(edge_重さ, to, 高さ)"
    }),
    ("高さ * p - 使う水", "高さ * p は頂点ごとの値、使う水 はグラフごとの値な", {
        "使う水[graph]": "高さ * p - 使う水[graph]",
        "sum_at(高さ * p, graph, 使う水)":
            "sum_at(高さ * p, graph, 使う水) - 使う水"
    }),
    ("edge_重さ - 使う水", "edge_重さ は辺ごとの値、使う水 はグラフごとの値な", {
        "使う水[graph[from_]]": "edge_重さ - 使う水[graph[from_]]",
        "sum_at(edge_重さ, graph[from_], 使う水)":
            "sum_at(edge_重さ, graph[from_], 使う水) - 使う水"
    }),
    ("max(高さ, edge_重さ)", "高さ は頂点ごとの値、edge_重さ は辺ごとの値なの",
     {"高さ[from_]": "max(高さ[from_], edge_重さ)"}),
    ("cat(高さ, edge_重さ, dim=1)", "高さ は頂点ごとの値、edge_重さ は辺ごと",
     {"高さ[from_]": "cat(高さ[from_], edge_重さ, dim=1)"}),

    # モデルに一緒に渡す値
    ("M(高さ, edge_重さ, 使う水)", "モデル M に一緒には渡せません。", {
        "M(高さ[from_], edge_重さ, 使う水[graph[from_]])":
            "M(高さ[from_], edge_重さ, 使う水[graph[from_]])"
    }),

    # 番号で選ぶ値. 数の多い方から選ぶと, 学習では止まらない
    ("edge_重さ[from_]", "from_ は頂点の番号なので、辺ごとの値の edge_重さ か",
     {"edge_重さ": "edge_重さ"}),
    ("使う水[from_]", "from_ は頂点の番号なので、グラフごとの値の 使う水 から",
     {"使う水[graph[from_]]": "使う水[graph[from_]]"}),

    # 番号ごとにまとめる値と, まとめた後の数
    ("sum_at(高さ, to, 高さ)", "高さ は頂点ごとの値、to は辺ごとの番号なので",
     {"sum_at(高さ[from_], to, 高さ)": "sum_at(高さ[from_], to, 高さ)"}),
    ("sum_at(高さ, from_, 高さ)", "高さ は頂点ごとの値、from_ は辺ごとの番号",
     {"sum_at(高さ[to], from_, 高さ)": "sum_at(高さ[to], from_, 高さ)"}),
    ("sum_at(edge_重さ, graph, nodes)", "graph は頂点ごとの番号なので、", {
        "sum_at(edge_重さ, graph[from_], nodes)":
            "sum_at(edge_重さ, graph[from_], nodes)"
    }),
    ("sum_at(edge_重さ, to, edge_重さ)", "to は頂点の番号なので、sum_at の 3",
     {"sum_at(edge_重さ, to, 高さ)": "sum_at(edge_重さ, to, 高さ)"}),
]


@pytest.fixture(scope="module")
def water(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """
    水道の網を入れた問題の設定を返す関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        ファイルを置く場所を作るもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = graph_problem(write_water(tmp_path_factory.mktemp("water")))

    return problem


def faults_of(problem: dict, names: str, terms: str) -> str:
    """
    2 つの欄に答えたときの, 直す所の文をつないで返す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    names: str
        式で使うもの
    terms: str
        小さくするものと守る条件

    Returns
    ----------
    text: str
        直す所の文 (無ければ空)
    """
    for key, value in (("names", names), ("terms", terms)):
        problem = answer(problem, f"{PART}.compose.{key}", value)
    text = "".join(text for _, text in compose_faults(problem))

    return text


@pytest.mark.parametrize(("formula", "words", "fixes"), MIXED)
def test_mixed_sides_are_told(
    water: dict, formula: str, words: str, fixes: dict
) -> None:
    """
    頂点ごとの値と辺ごとの値の取り違えは, どの名前が何ごとの値かと, そろえた式
    を伝え, そのとおりに直すと直す所が無くなる
    """
    names = "p: 求める 1\nM: モデル 1, 1, 1 -> 1"
    used = "\n使う: mean(M(高さ, 高さ, 高さ)^2)"
    text = faults_of(water, names, f"差: mean(({formula} - p)^2){used}")
    assert words in text
    for shown, fixed in fixes.items():
        assert f"「{shown}」" in text or text.endswith(shown)
        assert faults_of(water, names,
                         f"差: mean(({fixed} - p)^2){used}") == ""


def test_model_named_alone_tells_its_values(water: dict) -> None:
    """
    名前だけで書いたモデルは, モデルの行に書いた値の取り違えを伝える
    """
    names = "M: モデル 高さ, edge_重さ -> 1"
    text = faults_of(water, names, "差: mean(M^2)")
    assert "モデル M に一緒には渡せません。「M(高さ[from_], edge_重さ)」" in text

    # 呼び出しでそろえていれば, 行の書き方は大きさだけに使う
    assert faults_of(water, names,
                     "差: mean(M(高さ[from_], edge_重さ)^2)") == ""


def test_stacked_values_are_lined_by_edges(water: dict) -> None:
    """
    頂点ごとか辺ごとの値を stack で並べてモデルに渡すと, cat で並べる書き方を伝
    える. 頂点ごとの値と辺ごとの値を混ぜていれば, 先にその取り違えを伝える
    """
    names = "w: モデル 2 -> 1"
    for given in ("高さ, 高さ^2", "edge_重さ, 高さ[from_]"):
        fixed = f"cat({given.replace('^', ' ^ ')}, dim=1)"
        text = faults_of(water, names, f"差: mean(w(stack({given}))^2)")
        assert f"「{fixed}」と書くと、1 件ごとに並びます。" in text
        assert faults_of(water, names, f"差: mean(w({fixed})^2)") == ""
    text = faults_of(water, names, "差: mean(w(stack(edge_重さ, 高さ)))")
    assert "高さ は頂点ごとの値" in text and "1 件ごとに並びます" not in text


def test_history_is_not_chosen_by_nodes(tmp_path: Path) -> None:
    """
    繰り返しの外で, 状態を頂点の番号で選ぶと, 何回目の値かを先に選ぶ書き方を伝
    える
    """
    problem = graph_problem(write_roads(tmp_path))
    text = faults_of(problem, WAYS, "差: mse(t[終点], 道のり[終点])")
    assert "t は、始めの値と 5 回分の値の並びなので、頂点の番号の 終点 で" in text
    assert "「t[-1][終点]」" in text
    assert faults_of(problem, WAYS,
                     "差: mse(t[-1][終点], 道のり[終点])") == ""


# 学習の後に使う値の行と, 伝える文 (そのまま使える行では空). 頂点ごと, 辺ごと,
# グラフごとの値と, 違うものごとの値を並べた行, 全てのグラフをまとめた行
USES = [
    ("予想 (道のり と並べる): t[-1]", ""),
    ("道の重み (長さ, 道のり[始点] と並べる): M(長さ)", ""),
    ("町ごとの合計 (nodes と並べる): sum_at(t[-1], graph, nodes)", ""),
    ("全ての回: t", ""),
    ("近い所: t[-1] <= 1", ""),
    ("予想 (長さ と並べる): t[-1]",
     "使う値は頂点ごとの値、並べる値「長さ」は辺ごとの値なので、横に並べられま"
     "せん。別の行に分けて書いてください。「sum_at(長さ, 終点, 駅)」のように頂"
     "点ごとの値にすると、並べられます。"),
    ("道の重み (道のり と並べる): M(長さ)", "「道のり[始点]」のように辺ごとの"),
    ("合計 (道のり と並べる): sum_at(t[-1], graph, nodes)",
     "「sum_at(道のり, graph, nodes)」のようにグラフごとの値にすると、"),
    # 繰り返しの全ての回の値は, 先頭の軸が頂点でないので, 直し方の例を出さない
    ("道の重み (t と並べる): M(長さ)",
     "並べる値「t」は頂点ごとの値なので、横に並べられません。別の行に分けて書い"
     "てください。"),
    ("全ての回 (長さ と並べる): t", "「sum_at(長さ, 終点, 駅)」のように頂点"),
    ("平均: mean(t[-1])",
     "頂点や辺ごとの値にならず、全てのグラフで 1 つの数になっています。頂点、辺"
     "、グラフのどれかの 1 つごとに値が決まる式にしてください。グラフごとの合計"
     "なら、「sum_at(t[-1], graph, nodes)」と書きます。"),
    ("合計: sum(M(長さ))", "「sum_at(M(長さ), graph[始点], nodes)」と書きます"),
    ("一番遠い所: max(t[-1])", "決まる式にしてください。全てをまとめた値を"),
]


@pytest.fixture(scope="module")
def roads(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """
    道の網から道のりを学ぶ問題の設定を返す関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        ファイルを置く場所を作るもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = graph_problem(write_roads(tmp_path_factory.mktemp("roads")),
                            *TASKS["ways"][:3])

    return problem


def use_faults(problem: dict, line: str) -> str:
    """
    学習の後に使う値に 1 行だけ書いたときの, 直す所の文をつないで返す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    line: str
        使う値の行

    Returns
    ----------
    text: str
        直す所の文 (無ければ空)
    """
    text = "".join(text for _, text in compose_faults(
        answer(problem, f"{PART}.compose.uses", line)
    ))

    return text


@pytest.mark.parametrize(("line", "words"), USES)
def test_values_of_each_side_are_used(
    roads: dict, line: str, words: str
) -> None:
    """
    頂点ごと, 辺ごと, グラフごとの値は, 学習の後に使う値に書ける. 違うものごと
    の値を並べた行と, 全てのグラフをまとめた行には, 直し方を伝える
    """
    text = use_faults(roads, line)
    assert words in text and bool(words) == bool(text)

    # 文に出る直し方のとおりに書くと, 直す所が無くなる
    for fixed in re.findall(
        r"「([^「」]*[(\[][^「」]*)」(?:のように|と書き)", text
    ):
        head, formula = line.split(": ", 1)
        note = re.search(r"\((.*) と並べる\)", head)
        again = f"{head}: {fixed}" if note is None else (
            f"{head.replace(note.group(1), fixed)}: {formula}"
        )
        assert use_faults(roads, again) == ""


def test_measured_values_are_not_taken(roads: dict) -> None:
    """
    グラフのデータでは, 途中の値に測った値を渡せないので, 渡さない行に直せば新しいグ
    ラフに使えることを伝える
    """
    text = use_faults(roads, "予想 (長さ を渡す): t[-1]")
    assert "「を渡す」を書かなくても、新しいデータに使えます。" in text
    assert "新しい 始点、終点、駅、長さ から計算できます。" in text
    assert "「予想: t[-1]」のように書きます。" in text
    assert "測った値を渡して計算できません。" in use_faults(
        roads, "平均 (長さ を渡す): mean(t[-1])"
    )


@pytest.mark.parametrize(("names", "terms", "lines"), [
    # 繰り返しの中で使うモデルは, 繰り返しの最後の値が答え
    (WAYS, "差: mse(t[-1], 道のり)",
     ["道のり の予想 (道のり と並べる): t[-1]", "M の値: M(長さ)"]),
    ("M: モデル 駅 -> 1\n遠さ = 3 * M(駅)",
     "差: mse(遠さ, 道のり)\n長さの差: mae(遠さ[終点] - 遠さ[始点], 長さ)",
     ["道のり の予想 (道のり と並べる): 遠さ",
      "長さ の予想 (長さ と並べる): 遠さ[終点] - 遠さ[始点]",
      "M の値: M(駅)"]),
    # モデルの出す値をそのまま近づける課題は, モデルの候補に並べるデータを足す
    ("M: モデル 駅 -> 1", "差: mse(M(駅), 道のり)",
     ["M の値 (駅, 道のり と並べる): M(駅)"]),
])
def test_answers_of_graphs_are_suggested(
    roads: dict, names: str, terms: str, lines: list[str]
) -> None:
    """
    データに近づけた値を, そのまま写せる候補の先頭に出す. 写した行に直す所は無い
    """
    problem = answer(roads, f"{PART}.compose.names", names)
    problem = answer(answer(problem, f"{PART}.compose.terms", terms),
                     f"{PART}.compose.measures", None)
    assert [row["write"] for row in own_samples(problem)] == lines
    assert use_faults(problem, "\n".join(lines)) == ""


# 値を当てる課題として, 雛形の全てに合う答え
VALUES = {
    "keeps": ["answers"], "shapes": ["value"], "clues": ["labels"],
    "materials": ["table"], "role": "predict", "target.kind": "column",
    "target.source": "column", "output": "value", "task": "regression",
    "method": "scratch", "evaluation.metric": "mae", "unit": "row"
}


def answered(problem: dict, values: dict) -> dict:
    """
    段の中の問いに, 続けて答える関数

    Parameters
    ----------
    problem: dict
        問題の設定
    values: dict
        問いの名前から答え

    Returns
    ----------
    problem: dict
        答えた後の問題の設定
    """
    for key, value in values.items():
        problem = answer(problem, f"{PART}.{key}", value)

    return problem


def role_of(problem: dict) -> tuple:
    """
    役割の問いの, 今の答えと選択肢を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    role: tuple
        答えと, 選択肢の値の並び
    """
    item = next(item for item in questions(problem)
                if item["id"] == f"{PART}.role")
    role = (item["value"], [choice["value"] for choice in item["choices"]])

    return role


def test_graphs_alone_point_to_formulas(tmp_path: Path) -> None:
    """
    グラフのデータだけを入れた課題でも, 課題の形に答えた後でも, 雛形が合うと言
    わずに, 式で組み立てることを理由と一緒に勧める
    """
    problem = answer(new_problem("道の網"), "ml.use", True)
    assert form_support(problem) is None
    problem = attach_data(problem, str(write_roads(tmp_path)))
    for given in ({}, {"keeps": ["answers"]}, {
        key: VALUES[key] for key in ("keeps", "shapes", "clues", "materials")
    }):
        support = form_support(answered(problem, given))
        assert support["status"] == "missing" and support["templates"] == []
        assert support["text"].startswith("入れたデータは、頂点と辺のグラフ")
        assert "材料の「グラフ」に対応する雛形は、まだ" in support["text"]
        assert "「式で組み立てる」を選びます" in support["next"][0]
        assert role_of(answered(problem, given)) == (None, ["compose", "own"])
    with pytest.raises(ValueError, match="「予測する」の雛形は、材料の「グラ"):
        answer(problem, f"{PART}.role", "predict")


def test_order_of_answers_does_not_matter(tmp_path: Path) -> None:
    """
    値を当てる課題として答え終えてからグラフのデータを入れても, 同じ案内になり,
    表のデータに入れ直せば, 決まっていた役割に戻る
    """
    table = tmp_path / "table.csv"
    pd.DataFrame({"a": range(30), "b": range(30)}).to_csv(table, index=False)
    problem = attach_data(answer(new_problem("値"), "ml.use", True), str(table))
    problem = answered(problem, {
        key: VALUES[key] for key in ("keeps", "shapes", "clues")
    })
    assert role_of(problem)[0] == "predict"
    swapped = attach_data(problem, str(write_roads(tmp_path)))
    assert role_of(swapped) == (None, ["compose", "own"])
    assert form_support(swapped)["status"] == "missing"
    assert role_of(attach_data(swapped, str(table)))[0] == "predict"

    # 自分で選んだ「式で組み立てる」は, データを入れ直しても残る
    chosen = answer(swapped, f"{PART}.role", "compose")
    assert role_of(attach_data(chosen, str(table)))[0] == "compose"


def test_saved_roles_do_not_break_export(tmp_path: Path) -> None:
    """
    前に保存した, ほかの役割で答え終えた設定でも, 書き出しで落ちず, 式で組み立
    てる道を伝える
    """
    table = tmp_path / "table.csv"
    pd.DataFrame({"使う水": range(30), "b": range(30)}).to_csv(table,
                                                            index=False)
    problem = attach_data(answer(new_problem("値"), "ml.use", True), str(table))
    problem = answered(problem, {**VALUES, "target.column": "使う水"})
    graphs = graph_problem(write_water(tmp_path))
    problem = {**problem, "data": graphs["data"],
               "information": graphs["information"]}
    message = project_error(problem)
    assert message is not None and "材料の「グラフ」という答えに合" in message
    assert "「式で組み立てる」を選ぶと" in message
    with pytest.raises(ValueError, match="「式で組み立てる」を選ぶと"):
        make_project(problem, tmp_path / "project")


def test_single_network_is_told(tmp_path: Path) -> None:
    """
    頂点の名前が町ごとに違うので 1 枚と読まれた表では, 問いの説明が, 何枚もの
    グラフとして読ませる直し方を伝える. そのとおりに直せば, 町ごとに分かれる
    """
    source = write_roads(tmp_path, 8)
    for name, columns in (("nodes", ["交差点"]), ("edges", ["始点", "終点"])):
        table = pd.read_csv(source / f"{name}.csv")
        for column in columns:
            table[column] = table["町"] + table[column]
        table.to_csv(source / f"{name}.csv", index=False)
    told = names_help(graph_problem(source))
    assert "1 枚のグラフです。頂点は " in told and "両方で graph_id に" in told
    for name in ("nodes", "edges"):
        table = pd.read_csv(source / f"{name}.csv")
        table.rename(columns={"町": "graph_id"}).to_csv(
            source / f"{name}.csv", index=False
        )
    problem = graph_problem(source, *TASKS["ways"][:3])
    assert project_error(problem) is None
    assert "の値ごとに分けた 8 枚のグラフです。頂点ごとの" in names_help(problem)


def write_split(source: Path, splits: list[Optional[str]]) -> None:
    """
    グラフごとの表に, 分け方の列を書く関数

    Parameters
    ----------
    source: Path
        頂点と辺の表のあるフォルダ (write_roads の結果)
    splits: list[Optional[str]]
        町ごとの分け方

    Returns
    ----------
    None
    """
    pd.DataFrame({
        "町": [f"町{index}" for index in range(len(splits))], "split": splits
    }).to_csv(source / "graphs.csv", index=False)


@pytest.mark.parametrize("splits, words", [
    (["train"] * 18 + ["val"] * 6 + ["test"] * 6, "学習用 18 件、検証用 6 件"),
    (["train"] * 20 + ["test"] * 10, "検証用が無いので"),
])
def test_written_split_is_drafted(
    tmp_path: Path, splits: list[str], words: str
) -> None:
    """
    グラフごとの表に書いてある分け方を, レシピの下書きで使い, そのとおりに書き出
    せる. モデルの無い課題では, 全てのグラフを使うので分けない
    """
    import ml_eda

    source = write_roads(tmp_path)
    write_split(source, splits)
    problem = graph_problem(source, *TASKS["ways"][:3])
    drafted = recipe_from(problem)
    assert drafted["recipe"]["split"] == {"method": "given", "column": "split"}
    assert words in "".join(drafted["notes"])
    assert "列「split」に書いてある分け方" in next_steps(problem)[0]["text"]
    assert apply_recipe(problem, drafted["recipe"])["conflicts"] == []
    info = ml_eda.export_dataset(loaded(problem), drafted["recipe"],
                                 tmp_path / "dataset")
    assert info["splits"]["train"]["graphs"] == splits.count("train")
    assert info["splits"]["test"]["graphs"] == splits.count("test")

    whole = graph_problem(source, *TASKS["ratio"][:3])
    assert recipe_from(whole)["recipe"]["split"] == {"method": "none"}


def test_partly_written_split_is_told(tmp_path: Path) -> None:
    """
    分け方の書いていないグラフがあれば, 無作為に分けることと, 使えるようにする直
    し方を伝える
    """
    source = write_roads(tmp_path)
    write_split(source, ["train"] * 20 + ["test"] * 8 + [None] * 2)
    problem = graph_problem(source, *TASKS["ways"][:3])
    drafted = recipe_from(problem)
    assert drafted["recipe"]["split"]["method"] == "random"
    assert any("列「split」に分け方の書いていないグラフがある" in note
               for note in drafted["notes"])


@pytest.mark.parametrize(("names", "terms", "filled"), [
    ("s: 求める 件ごと 1", "差: mean((道のり - s[graph])^2)", True),
    ("k: 求める 1", "差: mean((k * 長さ - 1)^2)", True),
    ("s: 求める 件ごと 1\nM: モデル 1 -> 1",
     "差: mean((M(道のり) - s[graph])^2)", False)
])
def test_values_of_graphs_follow_their_count(
    names: str, terms: str, filled: bool, tmp_path: Path
) -> None:
    """
    グラフをつなげて使う課題では, 1 枚ごとに求める値の数を, 頂点の数でなくデータ
    セットに書いてあるグラフの枚数にする. 分割する課題では, 学習用のグラフの数に
    なるので決めない
    """
    problem = graph_problem(write_roads(tmp_path), names, terms)
    assert compose_faults(problem) == []
    make_project(problem, tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    line = 'count = info["splits"]["train"]["graphs"]'
    assert (line in script) == filled


@pytest.mark.parametrize(("line", "side"), [
    ("予想 (道のり と並べる): t[-1]", "node"),
    ("道の重み (長さ と並べる): M(長さ)", "edge"),
    ("町ごとの合計: sum_at(t[-1], graph, nodes)", "graph"),
    ("全ての回: t", None)
])
def test_rows_of_uses_are_named(
    roads: dict, line: str, side: Optional[str], tmp_path: Path
) -> None:
    """
    使う値の表には, その行が指す頂点, 辺, グラフの名前を並べる. 1 行がどれでも
    ない値には並べず, 名前を取り出すコードも書き出さない
    """
    problem = answer(roads, f"{PART}.compose.uses", line)
    make_project(problem, tmp_path / "project")
    config = yaml.safe_load((
        tmp_path / "project/configs/default/train.yaml"
    ).read_text(encoding="utf-8"))
    script, readme = (
        (tmp_path / "project" / name).read_text(encoding="utf-8")
        for name in ("train.py", "README.md")
    )
    use = next(iter(config["compose"]["uses"].values()))
    assert use.get("rows") == side
    assert ("def read_names(" in script) == (side is not None)
    assert ("row_names={" in script) == (side is not None)
    assert ("どの頂点や辺の値かは, 名前の列で分かる" in readme) == (
        side is not None
    )
    assert "全ての件が並ぶ" in readme


def test_tables_are_written_for_inference(tmp_path: Path) -> None:
    """
    2 枚以上のグラフから学習する課題は, 名前ごとの表と, 使う値の答えの表を config
    に書き, 推論の段階へ進む. モデルを学習しない課題では, どちらも書かず, 進めな
    い理由を伝える
    """
    source = write_roads(tmp_path)
    problem = graph_problem(source, *TASKS["ways"][:3])
    uses = "\n".join(row["write"] for row in own_samples(problem))
    problem = answer(problem, f"{PART}.compose.uses",
                     f"{uses}\n合計: sum_at(t[-1], graph, nodes)")
    make_project(problem, tmp_path / "ways")
    config = yaml.safe_load(
        (tmp_path / "ways/configs/default/train.yaml").read_text("utf-8")
    )
    ends = {"table": "edges", "points_to": "nodes"}
    assert config["data"]["tables"] == {
        "駅": {"table": "nodes"}, "道のり": {"table": "nodes"},
        "長さ": {"table": "edges"}, "始点": ends, "終点": ends,
        "graph": {"table": "nodes", "points_to": "graphs"},
        "nodes": {"table": "graphs"}
    }
    assert [use["table"] for use in config["compose"]["uses"].values()] == [
        "nodes", "edges", "graphs"
    ]
    assert stage_needs(problem)["infer"]["needed"]
    text, = [step["text"] for step in next_steps(problem)
             if step["stage"] == "infer"]
    assert "新しいグラフの頂点の表と辺の表を、学習に使った表と同じ列の名前" in text

    problem = answer(graph_problem(source, *TASKS["ratio"][:3]),
                     f"{PART}.compose.uses", "見込み: k * 長さ")
    make_project(problem, tmp_path / "ratio")
    config = yaml.safe_load(
        (tmp_path / "ratio/configs/default/train.yaml").read_text("utf-8")
    )
    assert "tables" not in config["data"]
    assert "table" not in config["compose"]["uses"]["見込み"]
    assert not stage_needs(problem)["infer"]["needed"]
    told = "".join(item["message"] for item in check(problem))
    assert "「見込み」は、全てのグラフをまとめて使う課題の値なので" in told


def new_towns(root: Path) -> dict[str, pd.DataFrame]:
    """
    学習に使っていない 6 つの町の, 行の順が混ざった表を作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    tables: dict[str, pd.DataFrame]
        nodes と edges の表
    """
    (root / "new").mkdir()
    source = write_roads(root / "new", 36)
    seen = {f"町{town}" for town in range(30)}
    tables = {
        side: table[~table["町"].isin(seen)].sample(frac=1.0, random_state=1)
        for side in ("nodes", "edges")
        for table in [pd.read_csv(source / f"{side}.csv")]
    }

    return tables


def check_new_towns(run: Path, tables: dict[str, pd.DataFrame]) -> None:
    """
    学習に使っていない町の表を推論パッケージに渡すと, 渡した行の順のまま, 本当の道
    のりに近い値が返ることを確かめる関数

    Parameters
    ----------
    run: Path
        学習を終えた実験のディレクトリ
    tables: dict[str, pd.DataFrame]
        学習に使っていない町の表

    Returns
    ----------
    None
    """
    from ml_inference import infer

    # 答えの列は渡さない. 辺の表には, 学習に使っていない列があってもよい
    nodes, edges = tables["nodes"], tables["edges"].assign(車線=2)
    given = {"nodes": nodes.drop(columns="道のり"), "edges": edges}
    results = {}
    for index, table in enumerate((nodes, edges), 1):
        result = infer(run / f"inference/{index}", given)
        rows = result["frame"]
        assert len(rows) == len(table) and {*rows["status"]} == {"ok"}
        assert [*rows["町"]] == [*table["町"]]
        results[index] = rows
    gap = results[1]["道のり の予想"] - nodes["道のり"].to_numpy()
    assert gap.abs().mean() < 0.2 and "M の値" in results[2]


@pytest.mark.parametrize("name, written", [
    *((name, False) for name in TASKS), ("ways", True)
])
def test_train_from_tables(name: str, written: bool, tmp_path: Path) -> None:
    """
    頂点と辺の表を入れて式に答えると, 書き出した学習のコードが書き換えずに終わ
    り, 確認に使う値が良くなる. 検証用の無い分け方が書いてあれば, 学習用の一部を
    検証用に使う. 使う値に候補の行を写すと, 学習に使っていないグラフの, 頂点ごと
    と辺ごとの表が, 入れた表の名前と一緒に残る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    import ml_eda
    import ml_found

    names, terms, measures, most, changes = TASKS[name]
    source = write_roads(tmp_path)
    if written:
        write_split(source, ["train"] * 24 + ["test"] * 6)
    problem = graph_problem(source, names, terms, measures,
                            tmp_path / "copies")
    lines = [row["write"] for row in own_samples(problem)] + (
        ["町の平均: u"] if name == "towns" else []
    )
    problem = answer(problem, f"{PART}.compose.uses", "\n".join(lines) or None)
    assert compose_faults(problem) == []
    project = tmp_path / "project"
    make_project(problem, project)
    place = record_project(problem, project)["project"]["dataset"]
    ml_eda.export_dataset(loaded(problem), recipe_from(problem)["recipe"],
                          Path(place))
    done = subprocess.run([sys.executable, "train.py", *changes],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert ("24 件のうち 4 件を検証用に" in done.stdout) == written
    run = next((project / "outputs").glob("*/*/*"))
    rows = {item["name"]: item["rows"]
            for item in ml_found.load_evaluations(str(run))}
    reached = next(iter(rows["measures"][0].values()))
    assert 0 <= reached <= most, rows["measures"]
    if name in ("ways", "rules"):
        assert done.stdout.count("推論の段階で使えます。") == len(lines)
        assert stage_needs(problem)["infer"]["needed"]
    if name == "ways":
        check_new_towns(run, new_towns(tmp_path))
        tables = [pd.read_csv(run / f"samples/use_{index}/final.csv")
                  for index in (1, 2)]
        counts = [table.groupby("件").size().tolist() for table in tables]
        gap = tables[0]["道のり の予想"] - tables[0]["道のり"]
        assert len(counts[0]) == 6 and {*tables[1]} >= {"長さ", "M の値"}
        assert counts[0] == [count + 1 for count in counts[1]]
        assert gap.abs().max() < 1

        # 並べた名前から, 入れた表の同じ行に戻れる
        for table, side, keys, value in (
            (tables[0], "nodes", {"頂点の名前": "交差点"}, "道のり"),
            (tables[1], "edges", {"始点の名前": "始点",
                                  "終点の名前": "終点"}, "長さ")
        ):
            keys = {"グラフの名前": "町", **keys}
            found = table[[*keys, value]].rename(columns=keys).merge(
                pd.read_csv(source / f"{side}.csv"), on=[*keys.values()],
                suffixes=("", "_元")
            )
            assert len(found) == len(table)
            assert np.allclose(found[value], found[f"{value}_元"], atol=1e-5)
    if name == "towns":
        solved = json.loads((run / "solution.json").read_text())
        assert {key: len(value) for key, value in solved.items()} == {
            "s": 30, "u": 30, "v": 30
        }
        table = pd.read_csv(run / "samples/use_1/final.csv")
        ways = pd.read_csv(source / "nodes.csv").groupby("町")["道のり"].mean()
        assert len(table) == 30
        assert np.allclose(table["町の平均"], ways[table["グラフの名前"]],
                           atol=0.01)
    text = next_steps(problem)[0]["text"]
    assert "グラフの 1 枚を 1 件にし" in text
