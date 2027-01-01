"""
道の網や電力の網のように, 1 枚だけの大きなグラフのデータを, 役割「式で組み立て
る」で, 分けずに毎回全て渡して学習できることを確認するテスト. 答えが一部の頂点
か辺にだけある課題では, どの答えを学習に使い, どの答えで確かめるかを, 印で書く
"""

from pathlib import Path
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_quest import (
    answer, apply_recipe, check, make_project, next_steps, project_error,
    questions, recipe_from, record_project
)
from ml_quest.compose_guide import own_samples
from ml_quest.compose_role import (
    compose_faults, compose_notes, read_composed
)
from ml_quest.questions import PART
from shared import loaded
from test_compose_graphs import TRAINING, graph_problem, names_help

pytest.importorskip("ml_eda.graphset")

# 頂点と辺の数
SPOTS, STATIONS = 80, 40

# かかる時間の短い方を, 道の両方の向きに何度も伝える式
WAYS = (
    "M: モデル 2 -> 1\n"
    "かかる時間 = M(cat(長さ, 坂, dim=1))\n"
    "t: 15 回, 始め 20 * (1 - 駅), 次 min(t, "
    "min_at(t[始点] + かかる時間, 終点, t), "
    "min_at(t[終点] + かかる時間, 始点, t))"
)
FLOW = "Q: モデル 2 -> 1\n台数 = Q(cat(長さ, 坂, dim=1))"
LEFT = "電力 - sum_at(流れ, 始点, a) + sum_at(流れ, 終点, a)"


def gap(mark: str, guess: str, name: str, power: str = "") -> str:
    """
    印の付いた答えとの差の平均の式を返す関数

    Parameters
    ----------
    mark: str
        印の名前
    guess: str
        予測の式
    name: str
        答えの名前
    power: str = ""
        差に付けるもの (^2 なら 2 乗. 空なら絶対値)

    Returns
    ----------
    formula: str
        式
    """
    apart = f"({guess} - {name}){power}" if power else f"abs({guess} - {name})"
    formula = f"sum({mark} * {apart}) / sum({mark})"

    return formula


def measured(mark: str, guess: str, name: str) -> str:
    """
    検証用とテスト用の答えとの差を, 確認に使う 2 つの値にする関数

    Parameters
    ----------
    mark: str
        印の名前の, 分割の前の部分
    guess: str
        予測の式
    name: str
        答えの名前

    Returns
    ----------
    lines: str
        「結果の確認に使う値」の答え
    """
    lines = "\n".join(
        f"{title}の差 (小さいほど良い): {gap(f'{mark}_{part}', guess, name)}"
        for title, part in (("検証", "valid"), ("テスト", "test"))
    )

    return lines


# 課題の名前から, 網, 式で使うもの, 小さくするものと守る条件, 確認に使う値, 最
# 後の値の上限, config の差分. 一部の頂点に答えのある課題, 分け方の列のある課題
# , 一部の辺に答えのある課題, 答えの無い 2 つの課題 (釣り合う値と, 守る条件の中
# で最も大きい値)
TASKS = {
    "nodes": ("roads", WAYS,
              "差: " + gap("所要時間_train", "t[-1]", "所要時間", "^2"),
              measured("所要時間", "t[-1]", "所要時間"), 1.0,
              ("trainer.epochs=60",)),
    "column": ("given", WAYS,
               "差: " + gap("使い方_train", "t[-1]", "所要時間", "^2"),
               measured("使い方", "t[-1]", "所要時間"), 1.0,
               ("trainer.epochs=60",)),
    "edges": ("roads", FLOW,
              "差: " + gap("交通量_train", "台数", "交通量", "^2"),
              measured("交通量", "台数", "交通量"), 0.3,
              ("trainer.epochs=60",)),
    "balance": ("power", f"a: 求める {STATIONS} x 1\n"
                "流れ = 通しやすさ * (a[始点] - a[終点])",
                f"釣り合い: mean(({LEFT})^2)\n基準の点: sum(基準 * a^2)",
                f"最も大きいずれ (小さいほど良い): max(abs({LEFT}))", 0.05, ()),
    "limits": ("roads", f"u: 求める {SPOTS} x 1, 0..20",
               "大きく: -mean(u)\n駅の値: 100 * sum(駅 * u^2)\n"
               "行き: 100 * (u[終点] - u[始点] <= 長さ)\n"
               "帰り: 100 * (u[始点] - u[終点] <= 長さ)",
               "破った量 (小さいほど良い): "
               "max(max(abs(u[終点] - u[始点]) - 長さ, 0))", 0.1,
               ("trainer.epochs=150",)),
}


# 候補の行が出ない, モデルの無い課題の, 学習の後に使う値
SEEN = {"balance": ["角度: a", f"残ったずれ: {LEFT}", "流れる量: 流れ"],
        "limits": ["時間: u", "余り: 長さ - abs(u[終点] - u[始点])"]}


def write_network(root: Path, name: str) -> Path:
    """
    1 枚の網の, 頂点と辺の表を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    name: str
        roads (駅からの時間が, 半分ほどの交差点でだけ分かる道の網), given (全
        ての交差点で分かり, 分け方の列もある道の網), odd (given の分け方の列に,
        どの分割か分からない値がある), power (答えの無い電力の網)

    Returns
    ----------
    path: Path
        頂点と辺の表のあるフォルダ
    """
    path, numbers = root / "network", np.random.default_rng(0)
    path.mkdir()
    size = STATIONS if name == "power" else SPOTS
    starts = [int(numbers.integers((index - 1) // 2, index))
              for index in range(1, size)]
    goals = np.arange(1, size)
    if name == "power":
        # 遠回りの線もある網と, 足すと 0 になる, 作る電力と使う電力
        starts += [7 * index % size for index in range(size)]
        goals = np.append(goals, (np.arange(size) + 1) * 7 % size)
        power = numbers.uniform(-0.5, 0.5, size)
        nodes = {"変電所": [f"S{index}" for index in range(size)],
                 "基準": (np.arange(size) == 0).astype(int),
                 "電力": power - power.mean()}
        edges = {"始点": [f"S{index}" for index in starts],
                 "終点": [f"S{index}" for index in goals],
                 "通しやすさ": numbers.uniform(1, 3, len(goals))}
    else:
        length, slope = numbers.uniform(0.2, 1, (2, len(goals)))
        far = [0.0]
        for start, cost in zip(starts, length * (1 + slope)):
            far.append(far[start] + cost)
        nodes = {"交差点": [f"P{index}" for index in range(size)],
                 "駅": (np.arange(size) == 0).astype(int),
                 "所要時間": np.array(far)}
        edges = {"始点": [f"P{index}" for index in starts],
                 "終点": [f"P{index}" for index in goals],
                 "長さ": length, "坂": slope,
                 "交通量": np.where(goals % 3 == 0, np.nan, length + 2 * slope)}
        if name == "roads":
            nodes["所要時間"][1::2] = np.nan
        else:
            nodes["使い方"] = numbers.permutation(
                ["train"] * (size - 24) + ["val"] * 12 + ["test"] * 12
            )
        if name == "odd":
            nodes["使い方"][0] = "eval"
    pd.DataFrame(nodes).to_csv(path / "nodes.csv", index=False)
    pd.DataFrame(edges).to_csv(path / "edges.csv", index=False)

    return path


@pytest.fixture(scope="module")
def roads(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """
    一部の交差点でだけ時間の分かる道の網を入れた問題の設定を返す関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        ファイルを置く場所を作るもの

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = graph_problem(
        write_network(tmp_path_factory.mktemp("roads"), "roads")
    )

    return problem


def network_problem(
    root: Path, name: str, copies: Optional[Path] = None
) -> dict:
    """
    課題の名前から, 網のデータを入れて式の問いに答えた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        網のデータを書く場所
    name: str
        TASKS の課題の名前
    copies: Optional[Path] = None
        データをコピーする場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    network, names, terms, measures = TASKS[name][:4]
    problem = graph_problem(write_network(root, network), names, terms,
                            measures, copies)

    return problem


def written_config(problem: dict, root: Path) -> dict:
    """
    書き出したプロジェクトの config を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    config: dict
        config の中身
    """
    make_project(problem, root)
    path = root / "configs/default/train.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    return config


def test_help_tells_marks(roads: dict) -> None:
    """
    値の無い頂点と辺のある列では, 値のあるものを分けた数と, 印の使い方を伝える
    """
    text = names_help(roads)
    for words in (
        "1 枚のグラフです。頂点は 80 個、辺は 79 個です。分けずに、毎回全ての頂"
        "点と辺を使います。頂点ごとに求める値は「u: 求める 80 x 1」と書きます。",
        "値のある頂点を、学習用 28 個 (所要時間_train)、検証用 6 個 (所要時間_v"
        "alid)、テスト用 6 個 (所要時間_test) に分けます。",
        "交通量 には値の無い辺があるので、値のある辺を、",
        "「sum(所要時間_train * (予測 - 所要時間)^2) / sum(所要時間_train)」",
        "「検証の差 (小さいほど良い): sum(所要時間_valid * abs(予測 - 所要時間))"
        " / sum(所要時間_valid)」と書くと、この値が最も良い時点の結果を残します",
    ):
        assert words in text

    # 印の使い方は 1 度だけ伝え, 値の一覧には印を並べない
    assert text.count("括弧の中は、その分割なら 1") == 1
    assert "頂点ごとの値: 駅、所要時間、所要時間_known (" in text


def test_help_tells_written_parts(tmp_path: Path) -> None:
    """
    分け方の列があれば, 書いてあるとおりの印を作る. どの分割か分からない値があ
    れば, 印を作らずに, 直し方を伝える
    """
    text = names_help(graph_problem(write_network(tmp_path, "given")))
    assert ("列「使い方」に書いてある頂点の分け方は、学習用 56 個 (使い方_train"
            ")、検証用 12 個 (使い方_valid)、テスト用 12 個 (使い方_test) です。"
            in text)
    assert "sum(使い方_train * (予測 - 答え)^2) / sum(使い方_train)" in text
    odd = tmp_path / "odd"
    odd.mkdir()
    problem = graph_problem(write_network(odd, "odd"))
    assert ("列「使い方」に分け方が書いてありますが、「eval」を学習用、検証用、"
            "テスト用のどれにするか決められないので、" in names_help(problem))
    assert "使い方_train" not in problem["data"]["shapes"]


def test_known_names_hold_marks(tmp_path: Path) -> None:
    """
    使える名前の一覧には, 印も, 何の印かと一緒に並ぶ. 値の無い列が多ければ, 説
    明の文には初めの 3 列の数だけを書く
    """
    source = write_network(tmp_path, "roads")
    table = pd.read_csv(source / "nodes.csv")
    for index in range(3):
        table[f"測った値{index}"] = table["所要時間"] * index
    table.to_csv(source / "nodes.csv", index=False)
    problem = graph_problem(source, "p: 求める 1")
    known = next(item["known"] for item in questions(problem)
                 if item["id"] == f"{PART}.compose.terms")
    texts = {item["name"]: item["text"] for item in known}
    assert texts["所要時間_valid"] == (
        "頂点ごとの値 (検証用の 6 個なら 1、ほかは 0)"
    )
    assert texts["交通量_train"].startswith("辺ごとの値 (学習用の ")
    text = names_help(problem)
    assert "測った値1_train" in text and "測った値2_train" not in text
    assert "ほかの 2 列も同じように分け、名前の後ろに _train、" in text


@pytest.mark.parametrize(("names", "terms", "words"), [
    # 頂点の数だけ求める値は, 番号で選べて, モデルにも渡せる
    ("u: 求める 80 x 1", "差: mean((u[始点] - u[終点] - 長さ)^2)", None),
    ("u: 求める 79 x 1", "差: mean((u - 長さ)^2)", None),
    ("z: 求める 80 x 8\nM: モデル 8 -> 1\n"
     "h = z + sum_at(z[始点], 終点, z)", "差: mean((M(h) - 駅)^2)", None),
    # 数か形が合わなければ, 書き方を伝える
    ("u: 求める 50 x 1", "差: mean((u - 駅)^2)", "頂点は 80 個ですが、u は 50 個"
     "の値です。頂点ごとに求めるなら、「u: 求める 80 x 1」と書いてください。"),
    ("z: 求める 50 x 8\nM: モデル 8 -> 1",
     "差: mean((M(z[始点]) - 長さ)^2)", "「z: 求める 80 x 8」と書いて"),
    ("c: 1, 2, 3", "差: mean((M(駅)[:, 0] * c[始点])^2)",
     "c は 3 個の値です。数をそろえてください。"),
    ("u: 求める 80", "差: mean((u - 駅)^2)",
     "頂点ごとに 1 つずつ計算するなら、「u: 求める 80 x 1」と書きます。"),
    ("z: 求める 件ごと 8\nM: モデル 8 -> 1", "差: mean((M(z) - 駅)^2)",
     "頂点ごとに求めるなら、「z: 求める 80 x 8」のように、"),
])
def test_values_of_spots_are_sized(
    roads: dict, names: str, terms: str, words: Optional[str]
) -> None:
    """
    頂点ごとに求める値は, 頂点の数で書く. 分けずに毎回全て渡すので, 頂点の番号で
    そのまま選べる
    """
    names += "\nM: モデル 1 -> 1" if "M(駅)" in terms else ""
    problem = answer(answer(roads, f"{PART}.compose.names", names),
                     f"{PART}.compose.terms", terms)
    told = [text for _, text in compose_faults(problem)]
    assert (told == []) == (words is None)
    assert words is None or words in told[0]


@pytest.mark.parametrize("name", TASKS)
def test_network_is_not_divided(name: str, tmp_path: Path) -> None:
    """
    式を書けば書き出せて, レシピの下書きは網を分けず, 分けて書き出すレシピは断る
    """
    problem = network_problem(tmp_path, name)
    assert compose_faults(problem) == [] == compose_notes(problem)
    assert project_error(problem) is None
    drafted = recipe_from(problem)
    recipe = drafted["recipe"]
    assert recipe["unit"] == "whole"
    assert recipe.get("split", {}).get("method", "none") == "none"
    assert apply_recipe(problem, recipe)["conflicts"] == []
    parts = name in ("nodes", "column", "edges")
    assert any("書き出した値から決めます。" in note
               for note in drafted["notes"]) == parts
    found = apply_recipe(problem, {**recipe, "unit": "graph"})["conflicts"]
    assert "1 件にするものを「分けない」に" in found[0]["message"]
    assert "1 件にするものは「分けない」にし" in next_steps(problem)[0]["text"]


def test_marks_are_written_in_config(tmp_path: Path) -> None:
    """
    式で使う印だけを, 作り方と一緒に config に書く. 最良の時点は, 検証用の答え
    で測る値で選ぶ
    """
    problem = network_problem(tmp_path, "nodes")
    config = written_config(problem, tmp_path / "drawn")
    assert config["data"]["parts"] == [{
        "marks": {"train": "所要時間_train", "valid": "所要時間_valid",
                  "test": "所要時間_test"},
        "known": "所要時間_known", "valid": 0.15, "test": 0.15, "seed": 0
    }]
    assert "所要時間_train" not in config["data"]["names"]
    assert "batch_size" not in config["data"]
    assert config["compose"]["best"] == "検証の差"
    given = tmp_path / "given"
    given.mkdir()
    config = written_config(network_problem(given, "column"), given / "made")
    assert config["data"]["parts"] == [{
        "marks": {"train": "使い方_train", "valid": "使い方_valid",
                  "test": "使い方_test"},
        "column": "使い方",
        "words": {"train": ["train"], "valid": ["val"], "test": ["test"]}
    }]


def test_steady_limit_keeps_the_last_moment(tmp_path: Path) -> None:
    """
    いつも同じ条件がある課題では, 検証用の答えで測る値があっても, 最良の時点を選
    ぶ設定を書き出さない. 書き出すと, ML-Found が学習の前に断る
    """
    names, _, measures = TASKS["nodes"][1:4]
    goal = "差: " + gap("所要時間_train", "(t[-1] + w)", "所要時間", "^2")
    source = write_network(tmp_path, "roads")
    for limit, best in (("", "検証の差"), ("\n上限: w <= 1", None)):
        reading = read_composed(graph_problem(
            source, f"{names}\nw: 求める 0..2", goal + limit, measures
        ))
        assert reading.faults == [] and reading.best == best


@pytest.mark.parametrize("terms, measures, words", [
    # 値の無い頂点を 0 として学ぶ式
    ("差: mse(t[-1], 所要時間)", "", "そこでは 0 として計算します。値のある頂点だ"
     "けを使うなら、「sum(所要時間_train * (予測 - 所要時間)^2)"),
    ("差: " + gap("所要時間_train", "t[-1]", "所要時間"),
     "差の平均: mean(abs(t[-1] - 所要時間))", "「sum(所要時間_valid * (予測"),

    # 確かめるための答えまで学習に使う式
    ("差: " + gap("所要時間_known", "t[-1]", "所要時間"), "",
     "所要時間_known の代わりに 所要時間_train を使ってください。"),
    ("差: " + gap("所要時間_valid", "t[-1]", "所要時間"), "",
     "小さくする式には 所要時間_train だけを使ってください。"),
])
def test_misused_answers_are_asked(
    tmp_path: Path, terms: str, measures: str, words: str
) -> None:
    """
    値の無い所を 0 のまま使う式と, 確かめるための答えまで学習に使う式は, 書いた
    とおりでよいかを確認する. 書き出しは止めない
    """
    problem = graph_problem(write_network(tmp_path, "roads"), WAYS, terms,
                            measures)
    assert project_error(problem) is None
    told = "".join(item["message"] for item in check(problem))
    assert words in told


@pytest.mark.parametrize(("line", "side"), [
    ("角度: a", "node"), (f"残ったずれ: {LEFT}", "node"), ("流れる量: 流れ", "edge"),
    ("全体: sum(a^2)", None)
])
def test_rows_of_one_network_are_named(
    line: str, side: Optional[str], tmp_path: Path
) -> None:
    """
    数を書いて求める値と, それを使う式の値も, どの頂点や辺の値かが表で分かる.
    全体で 1 つの値には, 名前を並べない
    """
    problem = answer(network_problem(tmp_path, "balance"),
                     f"{PART}.compose.uses", line)
    config = written_config(problem, tmp_path / "project")
    use = next(iter(config["compose"]["uses"].values()))
    assert use.get("rows") == side
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert ("row_names=read_names(cfg))" in script) == (side is not None)


@pytest.mark.parametrize("name", TASKS)
def test_train_one_network(name: str, tmp_path: Path) -> None:
    """
    1 枚の網の表を入れて式に答えると, 書き出した学習のコードが書き換えずに終わ
    り, 学習に使っていない答えとの差か, 条件を破った量が小さくなる. 使う値の表
    には全ての頂点か辺が, 入れた表の順に, 名前と一緒に並ぶ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    import ml_eda
    import ml_found

    most, changes = TASKS[name][4:]
    problem = network_problem(tmp_path, name, tmp_path / "copies")
    lines = [row["write"] for row in own_samples(problem)] or SEEN[name]
    problem = answer(problem, f"{PART}.compose.uses", "\n".join(lines))
    assert compose_faults(problem) == []
    guesses = {
        "nodes": "所要時間 の予想 (所要時間, 所要時間_known と並べる): t[-1]",
        "column": "所要時間 の予想 (所要時間 と並べる): t[-1]"
    }
    assert lines[0] == guesses.get(name, lines[0])
    project = tmp_path / "project"
    make_project(problem, project)
    place = record_project(problem, project)["project"]["dataset"]
    ml_eda.export_dataset(loaded(problem), recipe_from(problem)["recipe"],
                          Path(place))
    done = subprocess.run([sys.executable, "train.py", *changes],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))
    rows = {item["name"]: item["rows"]
            for item in ml_found.load_evaluations(str(run))}
    reached = [value for key, value in rows["measures"][0].items()
               if not key.endswith("_baseline")]
    assert reached and max(reached) <= most, rows["measures"]

    # 答えの無い頂点も含めた, 全ての頂点の予想
    if name in guesses:
        table = pd.read_csv(run / "samples/use_1/final.csv")
        assert len(table) == SPOTS and "所要時間 の予想" in table
    for index in range(1, len(lines) + 1):
        table = pd.read_csv(run / f"samples/use_{index}/final.csv")
        side, titles = ("nodes", ["頂点の名前"]) if "頂点の名前" in table else (
            "edges", ["始点の名前", "終点の名前"]
        )
        wanted = pd.read_csv(tmp_path / f"network/{side}.csv")
        wanted = wanted[wanted.columns[:len(titles)]]
        assert table[titles].values.tolist() == wanted.values.tolist()
