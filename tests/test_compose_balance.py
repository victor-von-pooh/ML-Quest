"""
問いの画面に書いていない重みを config に書き出さないことと, 重みの決め方の案内
が, 強さの決まり方の違う課題ごとに分かれていることを確認するテスト
"""

from pathlib import Path

import pytest
import yaml

from composed import PART
from ml_quest import make_project
from ml_quest.compose import (
    balanced_names, compose_config, is_held, read_compose
)
from ml_quest.compose_samples import TERM_SAMPLES
from ml_quest.compose_skeleton import compose_readme
from ml_quest.questions import BY_ID
from test_compose_role import KEYS, answer, composed
from test_composed import aim, condition, judge

# 熱の課題の, 使うものと条件
NAMES = "x, t: 0..1\nu: モデル x, t -> 1"
TERMS = {"方程式": "d(u, t) = d(u, x, x)", "始め": "u(x, 0) = sin(pi * x)",
         "左端": "u(0, t) = 0"}


def weights_of(names: str, terms: str) -> dict[str, float]:
    """
    書き出す config の, 式ごとの重みを返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え

    Returns
    ----------
    weights: dict[str, float]
        式の名前から重み (書き出さない式は入れない)
    """
    reading = read_compose(names, terms)
    assert reading.faults == []
    weights = {name: term["weight"] for name, term
               in compose_config(reading)["terms"].items() if "weight" in term}

    return weights


def written(**changes: str) -> str:
    """
    熱の課題の条件を, 一部だけ替えて 1 行ずつ並べる関数

    Parameters
    ----------
    **changes: str
        条件の名前から, 替える式

    Returns
    ----------
    text: str
        「小さくするものと、守る条件」の答え
    """
    text = "\n".join(f"{name}: {formula}"
                     for name, formula in {**TERMS, **changes}.items())

    return text


def test_weights_are_left_to_training(tmp_path: Path) -> None:
    """
    方程式と端と始めの値でモデルを学習する課題では, 書いていない重みを config
    に書き出さず, 自動で決まることをコメントで伝える
    """
    make_project(composed("heat"), tmp_path / "project")
    text = (tmp_path / "project/configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    terms = yaml.safe_load(text)["compose"]["terms"]
    assert len(terms) == 4
    assert all(list(term) == ["formula"] for term in terms.values())
    assert "学習の前に自動で" in text and "weight: 10 のように書く" in text

    # 小さくする式も, 書いた重みだけを書き出す
    assert weights_of(NAMES, written(
        滑らかさ="mean(d(u, x)^2)", 上限="u <= 1"
    )) == {}
    assert weights_of(NAMES, written(滑らかさ="0.1 * mean(d(u, x)^2)")) == {
        "滑らかさ": 0.1
    }


@pytest.mark.parametrize("names, terms, weights", [
    # 1 つでも重みを書いた課題 (1 と書いても, 書いた重みで学習する)
    (NAMES, written(始め="10 * (u(x, 0) = sin(pi * x))"), {"始め": 10}),
    (NAMES, written(左端="1 * (u(0, t) = 0)"), {"左端": 1}),
    # 満たす式が 1 つだけの課題
    (NAMES, "方程式: d(u, t) = d(u, x, x)\n上限: u <= 1", {}),
    # 式ごとに動かすものを分けた課題
    (f"{NAMES}\nv: モデル x -> 1",
     "a (u だけ): d(u, t) = v\nb (v だけ): 3 * (at(u, t=0) = v)", {"b": 3}),
    # 値だけを求める課題
    ("p: 求める 3", "a: sum(p) = 1\nb: p[0] = p[1]", {}),
    # 学習するモデルの無い課題
    ("x: 0..1\nk: 求める 1", "a: k * x = 2 * x\nb: k * x^2 = 2 * x^2", {}),
    # 小さくする式と一緒に書いた課題. 書いた重みは, 条件でも残す
    (NAMES, "滑らかさ: 2 * mean(d(u, x)^2)\n上限: 5 * (u <= 1)\n端: u(0, t) = 1",
     {"滑らかさ": 2, "上限": 5})
])
def test_written_weights_are_kept(
    names: str, terms: str, weights: dict[str, float]
) -> None:
    """
    = の条件どうしの重みを自動で決めない課題でも, 画面に書いた重みだけを書き出す

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    weights: dict[str, float]
        書き出す重み

    Returns
    ----------
    None
    """
    assert weights_of(names, terms) == weights
    assert balanced_names(read_compose(names, terms)) == []


HELD = "滑らかさ: mean(d(u, x)^2)\n端: u(0, t) = 1"

# 座標を使う条件のある, 値だけを求める課題 (山にかけたひも)
STRING = "t: 0..1\nc: 求める 2{}\nf = c[0] * sin(pi * t) + c[1] * sin(3 * pi * t)"
PEAK = "伸び: mean(d(f, t)^2)\n山: f >= 1 - 8 * (t - 0.5)^2"


@pytest.mark.parametrize("names, terms, held", [
    (NAMES, HELD, True),
    # 条件に重みを書いても, 消せば自動になる
    (NAMES, f"{HELD}\n上限: 5 * (u <= 1)", True),
    # 小さくする式だけの課題と, 条件だけの課題
    (NAMES, "滑らかさ: mean(d(u, x)^2)", False), (NAMES, written(), False),
    # 決まった数として扱う値を使う課題 (途中の量と繰り返しを通しても同じ)
    (NAMES, f"{HELD}\n差: mean((u - stop(u))^2)", False),
    (f"{NAMES}\n前 = stop(u)", f"{HELD}\n差: mean((u - 前)^2)", False),
    (f"{NAMES}\n前 = stop(u)", HELD, True),
    # 整数を試しながら探す課題
    ("n: 求める 整数 3, 0..5", "費用: sum(n)\n量: sum(n) >= 4", False),
    # 始めの値を何通りも試す課題では, 書いていない重みは 1 のままになる
    (STRING.format(""), PEAK, True), (STRING.format(", 始め 4 通り"), PEAK, False)
])
def test_tasks_of_learned_strength(
    names: str, terms: str, held: bool
) -> None:
    """
    条件の強さを学習しながら決める課題を見分ける

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    held: bool
        学習しながら決める課題か

    Returns
    ----------
    None
    """
    reading = read_compose(names, terms)
    assert reading.faults == []
    assert is_held(reading) == held


def test_readme_leaves_weights_to_training() -> None:
    """
    = の条件どうしの重みを自動で決める課題の README では, 条件の重みを上げるよ
    うには書かず, 学習の長さを変えるように書く
    """
    longer = "超えている: `trainer.epochs` を 3 倍にする"
    plain = compose_readme(composed("heat"))
    assert "= の条件どうしの重みは, 学習の前に自動で決まる" in plain
    assert longer in plain and "学習しながら" not in plain
    assert "10 倍にする" not in plain and "0.0003" not in plain

    # 不等式があれば, その重みの決め方も書く
    problem = answer(composed("heat"), KEYS[1], written(上限="u <= 1"))
    text = compose_readme(problem)
    assert longer in text
    assert "`<=` と `>=` の条件の重みは, 自動では決まらない" in text
    assert "`… / 0.0003 >= 1` と書く" in text

    # 重みを書いた課題では, 消すと自動で決まることを先に書く
    problem = answer(composed("heat"), KEYS[1],
                     written(始め="10 * (u(x, 0) = sin(pi * x))"))
    text = compose_readme(problem)
    assert "まず = の条件の `weight` を全て消す" in text
    assert "自動では決まらない" not in text and longer in text


def test_guide_of_learned_strength(tmp_path: Path) -> None:
    """
    小さくする式と条件を一緒に書いた課題では, config と README で, 条件の強さが
    学習しながら自動で上がることと, 自動で上がらない条件を伝える
    """
    problem = answer(composed("heat"), KEYS[1], written(
        滑らかさ="mean(d(u, x)^2)", 上限="u <= 1"
    ))
    make_project(problem, tmp_path / "project")
    config = (tmp_path / "project/configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    assert "学習しながら, 守れていない分だけ自動で" in config
    assert "weight: 10 のように書く" in config
    assert "学習の前に自動で" not in config
    text = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    assert "学習しながら, 守れていない分だけ自動で上がる" in text
    assert "消し, `trainer.epochs` を 3 倍にする. それでも超える条件には" in (
        text
    ) and "`worst_share`" in text
    assert "両辺を比べる値で" not in text and "自動では" not in text
    assert "どれを優先するか" not in text

    # 競わせるモデルの条件は自動で上がらない. 小さくする式どうしは比で決める
    pair = compose_readme(answer(answer(
        composed("heat"), KEYS[0], f"{NAMES}\nv: モデル x, t -> 1"
    ), KEYS[1], (
        "a (u だけ): mean((u - v)^2)\nb (v だけ): mean((v + u)^2)\n"
        "上限 (v だけ): v <= 1"
    )))
    assert "自動では上がらない条件: 互いに相手が動かすものを使う式" in pair
    assert "それでも超える条件と, 自動では上がらない条件には" in pair
    assert "どれを優先するかは, その式どうしの `weight` の比で決める" in pair


def test_guide_of_strength_with_many_starts(tmp_path: Path) -> None:
    """
    始めの値を何通りも試すと, 座標を使う条件の強さは自動では上がらない. 1 通り
    の課題では増やす前に伝え, 何通りも試す課題では自動で上がるとは書かない
    """
    told = "2 通り以上にすると, 座標を使う条件の強さは自動では上がらない"
    for more in ("", ", 始め 4 通り"):
        problem = composed("layout")
        for part, text in (("names", STRING.format(more)), ("terms", PEAK),
                           ("measures", None), ("uses", None)):
            problem = answer(problem, f"{PART}.compose.{part}", text)
        project = tmp_path / f"project{len(more)}"
        make_project(problem, project)
        config = (project / "configs/default/train.yaml").read_text(
            encoding="utf-8"
        )
        text = (project / "README.md").read_text(encoding="utf-8")
        assert ("学習しながら, 守れていない分だけ自動で" in config) == (not more)
        assert ("座標を使う条件は自動では上がらず" in config) == (not more)
        assert ("守れていない分だけ自動で上がる" in text) == (not more)
        assert (told in text) == (not more)
        assert ("その条件の重みを 10 倍にする" in text) == bool(more)

    # 座標を使わない課題の条件は, 何通り試しても自動で決まる
    assert told not in compose_readme(composed("layout"))


def test_other_configs_tell_where_to_write_weight(tmp_path: Path) -> None:
    """
    重みを書き出さなくても, 重みを足す所が config のコメントから分かる
    """
    make_project(composed("matrix"), tmp_path / "project")
    text = (tmp_path / "project/configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    assert "その式に weight: 10 のように書く (書いていない式は 1)" in text
    assert "自動で" not in text


def test_questions_do_not_suggest_weights() -> None:
    """
    問いの画面の見本に, 重みを掛けた条件を出さず, 書かなくてよいことを伝える
    """
    limits = [sample["write"] for sample in TERM_SAMPLES
              if any(mark in sample["write"] for mark in (" = ", "<=", ">="))]
    assert limits
    assert not [write for write in limits if "* (" in write]
    text = BY_ID[KEYS[1]]["help"]
    assert "守る条件の重みは、初めは書きません。" in text
    assert "ほとんどの課題で自動で決まります。" in text


def test_conclusion_leaves_weights_to_training() -> None:
    """
    条件を守れていないときの結論では, 先に学習を長くし, 書いた重みを消すように
    伝える. 重みを大きくするのは, それでも守れないときだけにする
    """
    rows = [
        condition("方程式", 0.2, 0.5, 1.5, formula="d(u, t) == d(u, x, x)"),
        condition("始め", 0.02, 0.5, 0.3, formula="at(u, t=0) = 1")
    ]
    erase = "条件に重みを書いているなら、消すと自動で決まります。"
    text = judge(rows).text
    assert f"学習の回数を増やして、学習し直してください。{erase}" in text

    # 小さくする式と一緒に書いた課題. = の条件の数では変わらない
    for limits in (rows, rows[:1]):
        text = judge([*limits, aim("滑らかさ", 0.1, 0.5)]).text
        assert (
            "学習の回数を増やして、学習し直してください。条件に重みを書いてい"
            "るなら、消すと自動で決まることがあります。それでも守れない条件に"
            "は、大きな重みを書いてください。"
        ) in text and "10 分の 1" not in text

    # = の条件が 1 つの課題では, 重みを大きくする
    text = judge([
        rows[0], condition("上限", 0.1, 0.5, 0.3, formula="u <= 1")
    ]).text
    assert "その条件の重みを大きくして" in text and erase not in text
