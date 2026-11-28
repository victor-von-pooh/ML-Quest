from itertools import product

import pytest

from ml_quest import (
    METHODS, ROLES, TARGET_KINDS, answer, check, example_problem, handoff,
    new_problem, skeleton_type, stage_needs
)
from ml_quest.check import is_pretrained_part
from ml_quest.handoff import ready_of

# 受け持ちの場所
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
    受け持ちごとの要否を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    base = example_problem("総菜の作る量")
    cases = [
        ({}, [True, True, True, True], True),
        ({f"{PART}.target.kind": "mask"}, [True, True, True, True], True),
        ({f"{PART}.method": "pretrained", f"{PART}.target.kind": "mask"},
         [False, False, False, True], False),
        ({f"{PART}.role": "group", f"{PART}.method": "pretrained"},
         [False, False, False, True], False),
        ({f"{PART}.role": "rank", f"{PART}.method": "pretrained"},
         [False, False, False, True], False),
        ({f"{PART}.role": "effect", f"{PART}.autonomous": True},
         [False, True, True, True], True),
        ({f"{PART}.target.kind": "anomaly", f"{PART}.anomaly.score":
          "distance"}, [True, False, True, True], True),
        ({f"{PART}.target.kind": "anomaly", f"{PART}.anomaly.score":
          "autoencoder"}, [True, True, True, True], True),
        # 異常の検知でない問題の distance は無視
        ({f"{PART}.anomaly.score": "distance"},
         [True, True, True, True], True),
        # 方策でない (autonomous が偽か未回答) と data は要る
        ({f"{PART}.role": "effect", f"{PART}.autonomous": False},
         [True, True, True, True], True),
        ({f"{PART}.role": "effect"}, [True, True, True, True], True),
    ]
    for answers, needed, training in cases:
        problem = with_answers(base, answers)
        assert stage_needs(problem) == needs_of(needed, training), answers


def test_stage_needs_without_handoff() -> None:
    """
    handoff が誤りを出す問題でも要否を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 使わない: 全て要らない
    off = example_problem("問い合わせの振り分け (機械学習を使わない)")
    assert stage_needs(off) == needs_of([False] * 4, False)

    # 答えていない: 全て要る
    assert stage_needs(new_problem("x")) == needs_of([True] * 4, True)

    # 使わない・答えていない問題の handoff は誤り
    for problem in (off, new_problem("x")):
        with pytest.raises(ValueError):
            handoff(problem)

    # 確かめに error が残る: handoff は誤りで, 要否は返す
    broken = with_answers(example_problem("総菜の作る量"),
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
    for name in ("総菜の作る量", "解約の引き止め",
                 "写真の仕分け (既製のモデル)",
                 "商品の写真の群分け (既製の埋め込み)",
                 "似た商品の写真を探す (既製の埋め込み)"):
        problem = example_problem(name)
        assert handoff(problem)["needs"] == stage_needs(problem), name


def test_pretrained_part_forms_agree() -> None:
    """
    既製のモデルをそのまま使う受け持ちの 3 つの式が同じ問題を選ぶことを
    受け持ちの全ての組で確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 受け持ち, 作り方, 正解の種類の全ての組 (機械学習を使う問題で)
    base = example_problem("総菜の作る量")
    roles = [item["value"] if isinstance(item, dict) else item
             for item in ROLES]
    methods = [item["value"] if isinstance(item, dict) else item
               for item in METHODS]
    kinds = [item["value"] if isinstance(item, dict) else item
             for item in TARGET_KINDS]
    assert roles and methods and kinds
    for role, method, kind in product(roles, methods, kinds):
        problem = with_answers(base, {f"{PART}.role": role,
                                      f"{PART}.method": method,
                                      f"{PART}.target.kind": kind})
        by_pretrained = is_pretrained_part(problem)
        # ready_of は is_pretrained_part を使うので構造上同じ式
        by_ready = ready_of(problem) is not None
        by_type = skeleton_type(problem) in ("ready", "group_ready",
                                             "search")
        assert by_pretrained == by_ready == by_type, (role, method, kind)
        assert (stage_needs(problem)["infer"]["training"]
                is not by_pretrained)
