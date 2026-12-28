"""
条件ごとの重みを ML-Found が自動で決める課題で, config に重みを書き出さないこと
と, 重みの決め方の案内を確認するテスト
"""

from pathlib import Path

import pytest
import yaml

from ml_quest import make_project
from ml_quest.compose import balanced_names, compose_config, read_compose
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

    # 小さくする式と不等式の重みは自動で決まらないので, 書き出す
    assert weights_of(NAMES, written(
        滑らかさ="mean(d(u, x)^2)", 上限="u <= 1"
    )) == {"滑らかさ": 1, "上限": 1}
    assert weights_of(NAMES, written(滑らかさ="0.1 * mean(d(u, x)^2)")) == {
        "滑らかさ": 0.1
    }


@pytest.mark.parametrize("names, terms, weights", [
    # 1 つでも重みを書いた課題 (1 と書いても, 書いた重みで学習する)
    (NAMES, written(始め="10 * (u(x, 0) = sin(pi * x))"), [1, 10, 1]),
    (NAMES, written(左端="1 * (u(0, t) = 0)"), [1, 1, 1]),
    # 満たす式が 1 つだけの課題
    (NAMES, "方程式: d(u, t) = d(u, x, x)\n上限: u <= 1", [1, 1]),
    # 式ごとに動かすものを分けた課題
    (f"{NAMES}\nv: モデル x -> 1",
     "a (u だけ): d(u, t) = v\nb (v だけ): at(u, t=0) = v", [1, 1]),
    # 値だけを求める課題
    ("p: 求める 3", "a: sum(p) = 1\nb: p[0] = p[1]", [1, 1]),
    # 学習するモデルの無い課題
    ("x: 0..1\nk: 求める 1", "a: k * x = 2 * x\nb: k * x^2 = 2 * x^2",
     [1, 1]),
])
def test_other_tasks_keep_weights(
    names: str, terms: str, weights: list[float]
) -> None:
    """
    自動で決まらない課題の config には, 書いていない重みも 1 と書き出す

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    weights: list[float]
        書き出す重み

    Returns
    ----------
    None
    """
    assert list(weights_of(names, terms).values()) == weights
    assert balanced_names(read_compose(names, terms)) == []


def test_readme_leaves_weights_to_training() -> None:
    """
    重みを自動で決められる課題の README では, 条件の重みを上げるようには書かず,
    学習の長さと, 小さくする式の重みを変えるように書く
    """
    longer = "超えている: `trainer.epochs` を 3 倍にする"
    lower = "小さくする式の `weight` を 1/10 にする"
    plain = compose_readme(composed("heat"))
    assert "= の条件どうしの重みは, 学習の前に自動で決まる" in plain
    assert longer in plain and lower not in plain
    assert "10 倍にする" not in plain and "0.0003" not in plain

    # 小さくする式と不等式があれば, その重みの決め方も書く
    problem = answer(composed("heat"), KEYS[1], written(
        滑らかさ="mean(d(u, x)^2)", 上限="u <= 1"
    ))
    text = compose_readme(problem)
    assert lower in text and longer not in text
    assert "`<=` と `>=` の条件の重みは, 自動では決まらない" in text
    assert "`… / 0.0003 >= 1` と書く" in text

    # 重みを書いた課題では, 消すと自動で決まることを先に書く
    problem = answer(composed("heat"), KEYS[1],
                     written(始め="10 * (u(x, 0) = sin(pi * x))"))
    text = compose_readme(problem)
    assert "まず = の条件の `weight` を全て消す" in text
    assert "自動では決まらない" not in text and longer in text


def test_questions_do_not_suggest_weights() -> None:
    """
    問いの画面の見本に, 重みを掛けた条件を出さず, 書かなくてよいことを伝える
    """
    assert not [sample for sample in TERM_SAMPLES
                if "* (" in sample["write"] and "=" in sample["write"]]
    text = BY_ID[KEYS[1]]["help"]
    assert "守る条件の重みは、初めは書きません。" in text


def test_conclusion_leaves_weights_to_training() -> None:
    """
    方程式と端の条件を守れていないときの結論では, 重みを大きくするようには言わ
    ず, 学習の長さか, 小さくする式の重みを変えるように伝える
    """
    rows = [
        condition("方程式", 0.2, 0.5, 1.5, formula="d(u, t) == d(u, x, x)"),
        condition("始め", 0.02, 0.5, 0.3, formula="at(u, t=0) = 1")
    ]
    erase = "条件に重みを書いているなら、消すと自動で決まります。"
    text = judge(rows).text
    assert f"学習の回数を増やして、学習し直してください。{erase}" in text
    text = judge([*rows, aim("滑らかさ", 0.1, 0.5)]).text
    assert "小さくする式の重みを 10 分の 1 にして、学習し直してください。" in (
        text
    ) and erase in text

    # = の条件が 1 つの課題では, 重みを大きくする
    text = judge([
        rows[0], condition("上限", 0.1, 0.5, 0.3, formula="u <= 1")
    ]).text
    assert "その条件の重みを大きくして" in text and erase not in text
