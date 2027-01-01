from itertools import product

import pytest

from composed import composed
from ml_quest import (
    METHODS, ROLES, TARGET_KINDS, answer, check, example_problem, handoff,
    new_problem, stage_needs
)
from ml_quest.form import FREE_ROLES
from ml_quest.problem import set_value

# 役割の場所
PART = "ml.parts.0"


def needs_of(needed: list[bool], training: bool) -> dict:
    """
    要否の期待する値を作る関数

    Parameters
    ----------
    needed: list[bool]
        data, model, train, infer の順の要るか
    training: bool
        infer の学習を要するか

    Returns
    ----------
    needs: dict
        stage_needs と同じ形の値
    """
    # 段階の鍵ごとの辞書
    keys = ("data", "model", "train", "infer")
    needs = {key: {"needed": value} for key, value in zip(keys, needed)}
    needs["infer"]["training"] = training

    return needs


def with_answers(problem: dict, answers: dict) -> dict:
    """
    答えを順に入れた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    answers: dict
        問いの鍵と答え

    Returns
    ----------
    problem: dict
        答えを入れた問題の設定
    """
    # 1 つずつ答える
    for key, value in answers.items():
        problem = answer(problem, key, value)

    return problem


def test_stage_needs_parts() -> None:
    """
    役割ごとの要否を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    base = example_problem("総菜を作る量")
    cases = [
        ({}, [True, True, True, True], True),
        ({f"{PART}.target.kind": "mask"}, [True, True, True, True], True),
        ({f"{PART}.role": "effect", f"{PART}.autonomous": True},
         [False, True, True, True], True),
        ({f"{PART}.target.kind": "anomaly", f"{PART}.anomaly.score":
          "distance"}, [True, False, True, True], True),
        ({f"{PART}.target.kind": "anomaly", f"{PART}.anomaly.score":
          "autoencoder"}, [True, True, True, True], True),
        # 異常の検知でない問題の distance の無視
        ({f"{PART}.anomaly.score": "distance"},
         [True, True, True, True], True),
        # 方策でない (autonomous が偽か未回答) 問題の data の要否
        ({f"{PART}.role": "effect", f"{PART}.autonomous": False},
         [True, True, True, True], True),
        ({f"{PART}.role": "effect"}, [True, True, True, True], True),
    ]
    for answers, needed, training in cases:
        problem = with_answers(base, answers)
        assert stage_needs(problem) == needs_of(needed, training), answers


def test_stage_needs_without_handoff() -> None:
    """
    handoff がエラーを出す問題でも要否を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 使わない: 全て要らない
    off = example_problem("問い合わせの振り分け (機械学習なし)")
    assert stage_needs(off) == needs_of([False] * 4, False)

    # 答えていない: 全て要る
    assert stage_needs(new_problem("x")) == needs_of([True] * 4, True)

    # 使わない・答えていない問題の handoff のエラー
    for problem in (off, new_problem("x")):
        with pytest.raises(ValueError):
            handoff(problem)

    # 確認に error が残る問題の handoff のエラーと要否
    broken = with_answers(example_problem("総菜を作る量"),
                          {f"{PART}.target.kind": "anomaly"})
    assert any(item["level"] == "error" for item in check(broken))
    with pytest.raises(ValueError):
        handoff(broken)
    assert stage_needs(broken) == needs_of([True] * 4, True)


def test_handoff_needs() -> None:
    """
    handoff の needs が stage_needs と同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 見本のうち機械学習を使うもの
    for name in ("総菜を作る量", "解約の引き止め",
                 "図形の写真の仕分け (自前の学習)"):
        problem = example_problem(name)
        assert handoff(problem)["needs"] == stage_needs(problem), name


def test_every_method_trains() -> None:
    """
    テンプレートを使う問題では, 役割, 作り方, 正解の種類のどの組でも推論が学習を
    要することを確かめる関数 (合うテンプレートが無い問題は test_form.py)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 役割, 作り方, 正解の種類の全ての組 (機械学習を使う問題で)
    base = example_problem("総菜を作る量")
    roles = [item["value"] for item in ROLES
             if item["value"] not in FREE_ROLES]
    methods = [item["value"] for item in METHODS]
    kinds = [item["value"] for item in TARGET_KINDS]
    assert roles and methods and kinds
    for role, method, kind in product(roles, methods, kinds):
        problem = with_answers(base, {f"{PART}.role": role,
                                      f"{PART}.method": method,
                                      f"{PART}.target.kind": kind})
        needs = stage_needs(problem)
        assert needs["infer"] == {"needed": True, "training": True}, (
            role, method, kind
        )
        assert needs["train"]["needed"], (role, method, kind)


def test_retired_method_needs() -> None:
    """
    選べない作り方 (規則と学習済みのモデルをそのまま) の答えが残った古い問題
    でも, 段階を要らないとしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 手で書いた古い答え (answer は選択肢に無い値を断るので直に書く)
    for role in ("predict", "group", "rank"):
        for method in ("rule", "pretrained"):
            problem = with_answers(example_problem("総菜を作る量"),
                                   {f"{PART}.role": role})
            set_value(problem, f"{PART}.method", method)
            assert stage_needs(problem) == needs_of([True] * 4, True), (
                role, method
            )


@pytest.mark.parametrize("name, answers", [
    ("layout", True), ("cart", True), ("heat", False)
])
def test_solved_values_are_the_answer(name: str, answers: bool) -> None:
    """
    求める値があって学習するモデルが無い式の問題は, 推論の段階が要らない理由
    を「求めた値そのものが答え」にし, 答えの表があると返す

    Parameters
    ----------
    name: str
        課題の名前
    answers: bool
        答えの表があるか

    Returns
    ----------
    None
    """
    infer = stage_needs(composed(name))["infer"]
    assert infer.get("answers", False) is answers
    assert (infer.get("reason") == "求めた値そのものが答えです。") is answers
