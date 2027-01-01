"""
返した段の分け方のとおりに進めると, 残りの問いに答え終えて, 段ごとに学習の
コードを書き出せることを確認するテスト
"""

from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    add_part, answer, check, example_problem, form_support, make_project,
    part_problem, questions
)
from ml_quest.form import AXES, TEMPLATES
from ml_quest.problem import set_value
from ml_quest.questions import PART
from ml_quest.support import ends_chain

# 表の列
COLUMNS = ["shop", "item", "day", "price", "stock", "coupon", "bought",
           "sold"]

# テンプレートごとの, 段の問いの答え (課題の形の部品のほか)
STAGE_ANSWERS = {
    "column": {
        "role": "predict", "target.kind": "column", "output": "class",
        "information.columns": COLUMNS, "task": "classification",
        "target.column": "bought",
        "information.known": ["shop", "item", "price"],
        "evaluation.metric": "accuracy",
    },
    "rank": {
        "role": "rank", "information.columns": COLUMNS,
        "rank.user": "shop", "rank.item": "item", "rank.time": "day",
        "rank.k": 5, "evaluation.metric": "loss",
    },
    "demand": {
        "role": "predict", "target.kind": "demand",
        "target.source": "column",
        "information.columns": COLUMNS, "demand.product": "item",
        "demand.date": "day", "demand.units": "sold",
        "evaluation.metric": "mae",
    },
    "price": {
        "role": "effect", "autonomous": False, "collect": "log",
        "varied": "price", "information.columns": COLUMNS,
        "price.price": "price", "price.units": "sold",
        "price.columns": ["shop", "stock"],
        "evaluation.metric": "mae",
    },
    "uplift": {
        "role": "effect", "autonomous": False, "collect": "log",
        "varied": "treat", "information.columns": COLUMNS,
        "uplift.treatment": "coupon", "uplift.outcome": "bought",
        "uplift.outcome_kind": "binary",
        "uplift.columns": ["shop", "stock"], "uplift.k": 0.3,
        "evaluation.metric": "loss",
    },
    "policy": {
        "role": "effect", "autonomous": True,
        "policy.action_limits": "選んでよい行動の番号: 0, 1, 2",
        "policy.stop": "観測の下限: , 0\n観測の上限: , 0.3",
        "policy.fallback": "stop", "policy.approver": "店長",
        "evaluation.metric": "reward",
    },
}

# どの段でも同じ答え
SAME_ANSWERS = {"what": "試しの出力", "unit": "row", "method": "scratch",
                "baseline": "今のやり方"}

# 最後の段のテンプレートごとの, 損得と制約
DECISIONS = {
    "demand": {"type": "order", "shortage_cost": 5, "holding_cost": 1,
               "max_order": 100},
    "price": {"type": "price", "candidates": [0, 0.1], "max_change": 0.2},
    "uplift": {"type": "treat", "budget": 10},
}

# 成果物, 入力データ, 出すものの形, 手がかりの答えと, 返る段のテンプレート
CASES = {
    "並び順と発注の数": (
        (["answers", "solution"], ["table"], ["value", "order"],
         ["labels", "reward"]), ("rank", "demand")),
    "買うかと値段": (
        (["answers", "solution"], ["table"], ["class", "value"],
         ["labels", "experiment"]), ("column", "price")),
    "買うかと配る効果": (
        (["answers", "finding"], ["table"], ["class", "value"],
         ["labels", "experiment"]), ("column", "uplift")),
    "買うかと動作": (
        (["answers", "behavior"], None, ["class", "motion"],
         ["labels", "reward"]), ("column", "policy")),
}


def split_problem(kind: Optional[str], answers: tuple) -> dict:
    """
    課題の形の部品だけに答えた問題の設定を作る関数

    Parameters
    ----------
    kind: Optional[str]
        課題の種類 (答えていないなら None)
    answers: tuple
        成果物, 入力データ, 出すものの形, 手がかりの答え

    Returns
    ----------
    problem: dict
        問題の設定 (段の外の問いは見本の答え)
    """
    problem = example_problem("総菜を作る量")
    problem["ml"]["parts"] = [{}]
    problem.pop("data", None)
    problem.pop("information", None)
    for key in ("decision", "basis", "current"):
        problem["action"].pop(key, None)
    problem = answer(problem, "issue.kind", kind)
    for axis, values in zip(AXES, answers):
        problem = answer(problem, f"{PART}.{axis}", values)

    return problem


def follow_stages(problem: dict) -> dict:
    """
    返した段の分け方のとおりに段を足し, 段ごとの部品に答える関数

    Parameters
    ----------
    problem: dict
        問題の設定 (split_problem の結果)

    Returns
    ----------
    problem: dict
        段に分けた問題の設定
    """
    # 段ごとに選び直すものが無ければ, 分ける前の答えのまま
    stages = form_support(problem)["stages"]
    whole = problem["ml"]["parts"][0]
    for number in range(2, len(stages) + 1):
        problem = add_part(problem, f"段 {number}")
    for index, stage in enumerate(stages):
        picks = {axis: [item["value"] for item in stage[axis]] or whole[axis]
                 for axis in ("keeps", "clues")}
        for axis, values in (("keeps", picks["keeps"]),
                             ("materials", whole.get("materials")),
                             ("shapes", stage["shapes"]),
                             ("clues", picks["clues"])):
            problem = answer(problem, f"ml.parts.{index}.{axis}", values)

    return problem


def answer_stages(problem: dict, skeletons: tuple) -> dict:
    """
    段に分けた問題の, 残りの必須の問いに答える関数

    Parameters
    ----------
    problem: dict
        段に分けた問題の設定
    skeletons: tuple
        段ごとのテンプレートの型

    Returns
    ----------
    problem: dict
        答えた問題の設定 (前の段の出力の列をつなげるなら, つなぐ)
    """
    for index, skeleton in enumerate(skeletons):
        for key, value in {**STAGE_ANSWERS[skeleton], **SAME_ANSWERS}.items():
            problem = answer(problem, f"ml.parts.{index}.{key}", value)
    items = {item["id"]: item for item in questions(problem)}
    problem = answer(problem, "action.part",
                     items["action.part"]["choices"][-1]["value"])
    links = items.get("ml.parts.1.from")
    if links is not None and links["required"]:
        problem = answer(problem, links["id"], [
            {**links["choices"][0], "column": "bought"}
        ])
    for item in questions(problem):
        if item["id"] == "action.decision" and item["applies"]:
            problem = answer(problem, item["id"],
                             DECISIONS.get(skeletons[-1], {"type": "none"}))

    return problem


def errors_of(problem: dict) -> list[tuple]:
    """
    確認の error を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    errors: list[tuple]
        項目の場所と文の組の並び
    """
    errors = [(item["id"], item["message"]) for item in check(problem)
              if item["level"] == "error"]

    return errors


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("kind", ["build", "decide"])
def test_every_stage_is_exported(
    name: str, kind: str, tmp_path: Path
) -> None:
    """
    段ごとに違う成果物と手がかりを, 返した値のとおりに答えると, どの
    段も書き出せる. 最後の段にしか置けない段は, 最後に並べて文でも伝える
    """
    answers, skeletons = CASES[name]
    problem = split_problem(kind, answers)
    support = form_support(problem)
    assert support["status"] == "stages"

    # 段に分ける前に, どの段で何を選ぶかを文でも伝える
    stages = support["stages"]
    for axis in ("keeps", "clues"):
        advice = next(text for text in support["next"]
                      if text.endswith("を選んでください。") and all(
                          f"「{stage['labels'][0]}」を出す段では"
                          f"「{stage[axis][0]['label']}」" in text
                          for stage in stages))
        assert advice in support["next"]
    last = [text for text in support["next"]
            if text.endswith("最後に置いてください。")]
    ends = skeletons[-1] in ("demand", "price") or (
        kind == "decide" and skeletons[-1] == "uplift"
    )
    assert last == ([
        f"「{stages[-1]['labels'][0]}」を出す段は、最後に置いてください。"
    ] if ends else [])

    # 段を取り出した問題でも, 書き出せるという答えは同じ
    problem = follow_stages(problem)
    for index, stage in enumerate(stages):
        found = form_support(part_problem(problem, index))
        assert found["status"] == "ready"
        assert (stage["role"], stage["role_name"]) in [
            (item["role"], item["role_name"]) for item in found["templates"]
        ]

    # 残りの問いに答えて書き出す
    problem = answer_stages(problem, skeletons)
    assert [item["id"] for item in questions(problem) if item["applies"]
            and item["required"] and not item["answered"]] == []
    assert errors_of(problem) == []
    for index in range(len(stages)):
        written = make_project(problem, tmp_path / str(index), part=index)
        assert "train.py" in [Path(file).name for file in written]


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("kind", ["build", "decide"])
def test_wrong_order_is_told(name: str, kind: str, tmp_path: Path) -> None:
    """
    最後の段にしか置けないテンプレートを途中の段に置くと, 書き出す前の確認が 1 つの
    error で伝える. 書き出せない段と, error の付く段は同じ
    """
    answers, skeletons = CASES[name]
    problem = split_problem(kind, answers)
    problem = follow_stages(problem)
    parts = problem["ml"]["parts"]
    parts.reverse()
    problem = answer_stages(problem, skeletons[::-1])
    found = [key for key, message in errors_of(problem)
             if "最後の段にだけ置けます" in message]
    ends = skeletons[-1] in ("demand", "price") or (
        kind == "decide" and skeletons[-1] == "uplift"
    )
    assert found == (["ml.parts.0.role"] if ends else [])
    if ends:
        with pytest.raises(ValueError):
            make_project(problem, tmp_path / "x", part=0)
    else:
        assert make_project(problem, tmp_path / "x", part=0)


@pytest.mark.parametrize("name", ["総菜を作る量", "解約の引き止め"])
def test_rule_can_stay_in_the_middle(name: str) -> None:
    """
    使い道が決まりで自動に決めることでも, 列の予測は途中の段に置けるので,
    最後の段にしか置けないとは伝えない
    """
    problem = example_problem(name)
    assert problem["ml"]["parts"][0]["consumer"] == "rule"
    problem = add_part(problem, "次の段")
    assert [item for item in check(problem)
            if "最後の段にだけ置けます" in item["message"]] == []


@pytest.mark.parametrize("kind", ["build", "learn", "decide", None])
def test_check_agrees_with_the_table(kind: Optional[str]) -> None:
    """
    段の分け方で最後の段に置くテンプレートと, 途中の段に置くと確認が error にする
    テンプレートは, テンプレートの表の全ての行で同じ
    """
    for row in TEMPLATES:
        problem = split_problem(kind, (None,) * 4)
        varied = {"price": "price", "uplift": "treat"}.get(row["skeleton"])
        for key, value in (("role", row["role"]),
                           ("target.kind", row["kind"]),
                           ("varied", varied), *row["answers"].items()):
            set_value(problem, f"{PART}.{key}", value)
        problem = add_part(problem, "次の段")
        found = [key for key, message in errors_of(problem)
                 if "最後の段にだけ置けます" in message]
        ends = ends_chain(row, kind not in ("build", "learn"))
        assert found == (["ml.parts.0.role"] if ends else []), row


def test_two_final_stages_are_not_promised() -> None:
    """
    最後の段にしか置けない段が 2 つ要る課題には, 段に分ければ学べるとは
    言わない
    """
    problem = split_problem("build", (
        ["solution"], ["table"], ["value", "distribution"],
        ["reward", "experiment"]
    ))
    support = form_support(problem)
    assert support["stages"] == [] and support["status"] == "partial"
    assert "段に分け" not in support["text"]
