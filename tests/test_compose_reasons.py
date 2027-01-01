"""
式で組み立てる役割の, 推論パッケージにならない使う値の理由を, 学習を始める前の確認
と学習の終わりの表示の両方で伝えることを確認するテスト
"""

import ast
from pathlib import Path
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from composed import composed
from ml_quest import answer, check, make_project, stage_needs
from ml_quest.compose import read_compose
from ml_quest.compose_reasons import unbundled_reasons
from ml_quest.compose_role import bundled_uses, read_composed
from ml_quest.compose_uses import DATA, use_kinds
from ml_quest.questions import PART
from shared import TRAINING, export_dataset

# 理由の文に続く, 値を見る場所
SEE = "値は、学習・評価の段階の結果で見てください。"

# 機械の使われ方と動いた日数の表の, 1 件の形
MACHINES = {name: [1] for name in ("日数", "負荷")}

# 負荷で変わる寿命の尺度を, 動いた日数から求める課題
WEAR = ("係数: 求める 2, -5..10, 始め 0\n尺度 = exp(係数[0] + 係数[1] * 負荷)",
        "合わせる: mean(日数 / 尺度 + log(尺度))")

# 新しい機械の答えも出す書き方
MORE = ("新しい行の答えも推論の段階で要るなら、求めた値とデータの列から計算する値"
        "も、1 行足してください。例: 「尺度の値: 尺度」。")

# 頂点の量と, 辺の両端の番号があるグラフのデータ
LINK = {"per": "edge", "shape": [], "points_to": "node"}
GRAPH = {"量": {"per": "node", "shape": [1]}, "始点": LINK, "終点": LINK}

# 1 枚の網だけを, 分けずに使う印
SINGLE = {"graph": {"per": "node", "shape": [], "points_to": "graph",
                    "count": 1},
          "nodes": {"per": "graph", "shape": [1], "count": 9},
          "edges": {"per": "graph", "shape": [1], "count": 8}}

# 問いへの答え方を調整しながら, 数の列から点も学ぶ課題の, 式で使うものと, 小さくす
# るものと, データの形
TALKS = ("qa: 文 question に続けて answer\n"
         "policy: 学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8\n"
         "R: モデル length -> 1\n見積もり = R(length)\n"
         "書きやすさ = logp(policy(qa, qa_mask), qa_labels)",
         "a: ce(policy(qa, qa_mask), qa_labels) + mean(R(length)^2)",
         {"question": [1], "answer": [1], "length": [1]})

# グラフの課題と, 件ごとに値を求める課題の, 式で使うもの, 小さくするもの, データの
# 形, 学習の後に使う値, 理由
LEARNED = {
    "graph": ("P: モデル 量 -> 1\np = sigmoid(P)",
              "広がり: mean((p[始点] - p[終点])^2)",
              {name: trait["shape"] for name, trait in GRAPH.items()},
              "点: p",
              "1 枚のグラフを分けずに使う課題の値なので、まだ推論パッケージにで"
              f"きません。{SEE}"),
    "each": ("z: 求める 件ごと 4\nG: モデル z -> 1", "a: mse(G(z), 日数)",
             MACHINES, "点: G(z) - 日数",
             "学習に使った件と 1 つずつ対応する z を使うので、推論パッケージに"
             f"なりません。{SEE}"),
}


@pytest.mark.parametrize("name", list(LEARNED))
def test_reason_of_each_kind_is_told(name: str) -> None:
    """
    計算し直せない値は, 使うものごとの理由を伝える
    """
    names, terms, data, uses, reason = LEARNED[name]
    reading = read_compose(names, terms, None, data,
                           GRAPH | SINGLE if name == "graph" else None, uses)
    assert reading.faults == []
    assert unbundled_reasons(reading, data) == [f"「点」は、{reason}"]


@pytest.mark.parametrize(("names", "uses", "words"), [
    (None, "点: p", None), (None, "差: p[始点] - p[終点]", None),
    (None, "揺らした値: p + 0.1 * noise(p)", None),
    (None, "点: P(normal(件数, 1))", None),
    (None, "点: p + normal(件数, 1)",
     "「点」は、1 行が頂点、辺、グラフのどれの値かが式から決まらないので、まだ"),
    (None, "点: P(normal(5, 1))",
     "「点」は、作る数が決まっているので、推論パッケージになりません。"),
    ("k: 求める 1\np = k * 量", "点: p",
     "「点」は、全てのグラフをまとめて使う課題の値なので、まだ推論パッケージに"),
])
def test_values_of_parted_graphs_are_usable(
    names: Optional[str], uses: str, words: Optional[str]
) -> None:
    """
    2 枚以上のグラフを 1 枚ずつ学習する課題では, 頂点ごとと辺ごとの値は推論パッケー
    ジになるので, 何も伝えない. ならない値は, 1 つずつ合う理由を伝える
    """
    rows, terms, *_ = LEARNED["graph"]
    traits = GRAPH | {"graph": {**SINGLE["graph"], "count": 5}}
    data = {name: trait["shape"] for name, trait in traits.items()}
    reading = read_compose(names or rows, terms, None, data, traits, uses)
    assert reading.faults == []
    lines = unbundled_reasons(reading, data)
    assert [line.startswith(words or "") for line in lines] == (
        [True] if words else []
    )


@pytest.mark.parametrize(("use", "usable"), [
    ("点: R(length)", True), ("点 (length と並べる): 2 * 見積もり", True),
    # 文か言語モデルを, 途中の量を通してでも使う
    ("点: 書きやすさ", False), ("点: 見積もり + 書きやすさ", False),
    ("点: mean(policy(qa, qa_mask), dim=2)", False)
])
def test_values_beside_texts_are_usable(use: str, usable: bool) -> None:
    """
    文を学ぶ課題でも, 計算に文の要らない値は推論パッケージになるので, 何も伝えな
    い. 文か言語モデルを使う値は, 学習の前に直す所として伝える
    """
    names, terms, data = TALKS
    reading = read_compose(names, terms, None, data, uses=use)
    assert unbundled_reasons(reading, data) == []
    if usable:
        assert reading.faults == []
        assert use_kinds(reading, data) == {"点": DATA}
    else:
        fault, = reading.faults
        assert "この行を消し" in fault.sentence


@pytest.mark.parametrize(("beside", "told", "plain"), [
    ("書きやすさ", "「書きやすさ」", ""),
    ("length, 書きやすさ, qa", "「書きやすさ」と「qa」", " (length と並べる)")
])
def test_texts_beside_values_are_told_to_be_left_out(
    beside: str, told: str, plain: str
) -> None:
    """
    並べる値だけが文か言語モデルを使うときは, 使う値そのものは消さずに, 並べる値を
    外した行を伝える. その行に直すと, 推論パッケージになる
    """
    names, terms, data = TALKS
    fault, = read_compose(names, terms, None, data,
                          uses=f"点 ({beside} と並べる): 見積もり").faults
    assert f"並べる値{told}は、" in fault.sentence
    assert "「点」は、並べる値から外せば使えます。" in fault.sentence
    assert "この行を消し" not in fault.sentence
    assert fault.example == f"点{plain}: 見積もり"
    reading = read_compose(names, terms, None, data, uses=fault.example)
    assert reading.faults == []
    assert use_kinds(reading, data) == {"点": DATA}


@pytest.mark.parametrize(("option", "feature"), [
    ("", "E(image)"), (", LoRA 8", "E(image)"),
    # 調整の前のモデルとの差
    (", LoRA 8\n前: E の調整の前", "E(image) - 前(image)")
])
def test_values_of_public_models_are_usable(option: str, feature: str) -> None:
    """
    公開のモデルは, 固定しても, 部品を足して調整しても, 使う値が推論パッケージにな
    るので, 何も伝えない
    """
    data = {"image": [3, 224, 224]}
    reading = read_compose(
        f"E: 学習済みのモデル facebook/dinov2-small{option}\nP: モデル f -> 2\n"
        f"f = {feature}", "a: mean(P(f)^2)", None, data, uses="点: P(f)"
    )
    assert reading.faults == []
    assert unbundled_reasons(reading, data) == []


def test_only_unusable_values_are_told() -> None:
    """
    同じ理由の値は 1 つの文にまとめ, 推論パッケージになる値は挙げない
    """
    names, terms, data, *_ = LEARNED["each"]
    reading = read_compose(f"{names}\nR: モデル 負荷 -> 1",
                           f"{terms}\nb: mse(R(負荷), 日数)", None, data,
                           uses="点: G(z) - 日数\n次: R(負荷)\n差: G(z) - 負荷")
    assert reading.faults == []
    line, = unbundled_reasons(reading, data)
    assert line.startswith("「点」と「差」は、学習に使った件と")


@pytest.mark.parametrize(("line", "reason"), [
    ("新しい点: G(normal(256, 8))",
     "作る数が決まっているので、推論パッケージになりません。推論の段階で好きな"
     "数だけ作るなら、乱数を「normal(件数, 8)」のように書いてください。"),
    ("新しい点: G(uniform(5, 8))",
     "作る数が決まっているので、推論パッケージになりません。推論の段階で好きな"
     "数だけ作るなら、乱数を「uniform(件数, 8)」のように書いてください。")
])
def test_fixed_count_is_told_with_the_way_to_write(
    line: str, reason: str
) -> None:
    """
    作る数を決めて引いた乱数の値は, 好きな数だけ作れる書き方も伝える. そのとおり
    に書くと推論パッケージになる
    """
    names, terms = "G: モデル 8 -> 2", "a: mean((G(normal(64, 8)) - 1)^2)"
    reading = read_compose(names, terms, uses=line)
    assert reading.faults == []
    assert unbundled_reasons(reading, {}) == [f"「新しい点」は、{reason}"]

    drawn = reason.split("「")[1].split("」")[0]
    fixed = read_compose(names, terms, uses=f"新しい点: G({drawn})")
    assert fixed.faults == [] and unbundled_reasons(fixed, {}) == []


@pytest.mark.parametrize("row", [
    "元 = normal(16, 8)", "元: 5 回, 始め normal(16, 8), 次 0.9 * 元"
])
def test_fixed_count_is_found_in_other_rows(row: str) -> None:
    """
    乱数を途中の量か繰り返しの始めの値で引いたときも, その行の大きさに合わせた書
    き方を伝える
    """
    last = "元[-1]" if "回" in row else "元"
    reading = read_compose(f"G: モデル 8 -> 2\n{row}",
                           "a: mean((G(normal(64, 8)) - 1)^2)",
                           uses=f"新しい点: G({last})")
    assert reading.faults == []
    line, = unbundled_reasons(reading, {})
    assert "「normal(件数, 8)」のように書いてください。" in line


def test_noise_on_found_values_is_told() -> None:
    """
    モデルを学習しない課題で, データと乱数の両方を使う値には, 作る数の書き方を勧
    めない (数はデータの行で決まっている)
    """
    uses = "揺らした値: 尺度 + 0.1 * noise(負荷)"
    reading = read_compose(*WEAR, None, MACHINES, uses=uses)
    assert unbundled_reasons(reading, MACHINES) == [
        "「揺らした値」は、データと乱数の両方から計算するので、まだ推論パッケー"
        f"ジにできません。{SEE}"
    ]


def test_found_values_alone_are_told_with_the_way_to_add() -> None:
    """
    データから求めた値だけを使うと書いた課題では, 新しい行の答えを足す書き方も伝
    える. そのとおりに足すと, 何も伝えない
    """
    reading = read_compose(*WEAR, None, MACHINES,
                           uses="係数の値: 係数\n1 つ目: 係数[0]")
    line, = unbundled_reasons(reading, MACHINES)
    assert line == ("「係数の値」と「1 つ目」は、学習で 1 つに決まるので、推論パ"
                    f"ッケージになりません。{SEE}{MORE}")

    added = MORE.split("「")[1].split("」")[0]
    fixed = read_compose(*WEAR, None, MACHINES, uses=f"係数の値: 係数\n{added}")
    assert fixed.faults == [] and unbundled_reasons(fixed, MACHINES) == []

    # 行ごとの途中の量が無い課題には, 足せる行が無い
    reading = read_compose("割合: 求める 0..1", "a: mean((割合 - 負荷)^2)",
                           None, MACHINES, uses="割合の値: 割合")
    assert unbundled_reasons(reading, MACHINES) == [
        f"「割合の値」は、学習で 1 つに決まるので、推論パッケージになりません。{SEE}"
    ]


@pytest.mark.parametrize(("text", "usable"), [
    # 最後の回の値, 件を先頭に並べた全ての回の値, 全ての回の中で一番大きい値
    ("残り[-1]", True), ("einsum('abc->bac', 残り)", True),
    ("max(残り[:, :, 1], dim=0)", True),
    # 件が先頭に無い値は, ML-Found が件を先頭に移して残す
    ("残り", True),
    # 全ての件をまとめた値
    ("mean(残り, dim=1)", False), ("mean(残り[-1])", False)
])
def test_looped_values_of_rows_are_usable(text: str, usable: bool) -> None:
    """
    1 件ごとに繰り返して計算する値は, 新しい件で計算し直せるので, 何も伝えない.
    全ての件をまとめた値は, 学習で 1 つに決まると伝える
    """
    names = ("減り方: 求める 0..1\n"
             "残り: 9 回, 始め cat(日数, 負荷, dim=1), 次 残り * (1 - 減り方)")
    reading = read_compose(names, "a: mean((残り[-1, :, 0] - 1)^2)", None,
                           MACHINES, uses=f"見る値: {text}")
    assert reading.faults == []
    lines = unbundled_reasons(reading, MACHINES)
    assert lines == [] if usable else lines[0].startswith(
        "「見る値」は、学習で 1 つに決まるので、"
    )


@pytest.mark.parametrize(("name", "uses"), [
    # データを使わない課題の, 1 つに決まる値
    ("heat", "真ん中の温度: u(0.5, 0.5)"), ("layout", "配置: p"),
    # 計算し直せる値
    ("heat", "温度: u(x, t)")
])
def test_expected_answers_are_not_told(name: str, uses: str) -> None:
    """
    答えが 1 つに決まることが初めから分かる課題と, 推論パッケージになる値では, 何
    も伝えない
    """
    problem = answer(composed(name), f"{PART}.compose.uses", uses)
    assert [item for item in check(problem) if item["level"] == "info"
            and "推論パッケージ" in item["message"]] == []


def test_reason_is_told_before_and_after_training(tmp_path: Path) -> None:
    """
    推論パッケージができない課題は, 学習を始める前の確認で理由を伝える. 学習の終わ
    りにも同じ理由を表示する. 求めた値は今までどおり結果に残る
    """
    for module in (*TRAINING, "ml_eda"):
        pytest.importorskip(module)
    draws = np.random.default_rng(0)
    load = draws.uniform(0, 1, 200)
    pd.DataFrame({
        "日数": np.exp(2 - load) * draws.exponential(size=200), "負荷": load
    }).to_csv(tmp_path / "machines.csv", index=False)
    problem = composed("transport", tmp_path / "machines.csv",
                       tmp_path / "copies")
    for part, text in zip(("names", "terms", "measures", "uses"),
                          (*WEAR, None, "係数の値: 係数")):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    line = ("「係数の値」は、学習で 1 つに決まるので、推論パッケージになりませ"
            f"ん。{SEE}{MORE}")
    assert [(item["level"], item["message"]) for item in check(problem)
            if item["id"] == f"{PART}.compose.uses"] == [("info", line)]
    assert not stage_needs(problem)["infer"]["needed"]

    # 書き出すコードには, 理由の文をそのまま入れる
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    assert max(map(len, script.splitlines())) < 80
    told, = [ast.literal_eval(node.value) for node in ast.parse(script).body
             if isinstance(node, ast.Assign)
             and node.targets[0].id == "UNBUNDLED"]
    assert told == line
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "- `inference/`: 作られない. 理由は, 学習の終わりに" in readme

    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=2"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert line in done.stdout.splitlines()
    run, = (project / "outputs").glob("*/*/*")
    assert not (run / "inference").exists()

    # 勧めた行を足すと, 確認は消えて, 推論パッケージを作るコードになる
    added = MORE.split("「")[1].split("」")[0]
    problem = answer(problem, f"{PART}.compose.uses", f"係数の値: 係数\n{added}")
    assert [item for item in check(problem)
            if item["id"] == f"{PART}.compose.uses"] == []
    assert bundled_uses(problem, read_composed(problem)) == ["尺度の値"]
    make_project(problem, tmp_path / "more")
    script = (tmp_path / "more/train.py").read_text(encoding="utf-8")
    assert "UNBUNDLED" not in script and "make_formula_bundles" in script
