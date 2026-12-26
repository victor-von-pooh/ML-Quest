"""
作る課題と知る課題で, 行動の損得を聞かず, 意思決定しない問題と同じように
動くことを確認するテスト
"""

from pathlib import Path
import re

import pytest

from ml_quest import (
    EXAMPLES, SECTIONS, active_value, answer, check, describe,
    example_problem, get_value, handoff, make_project, part_problem,
    project_error, questions, section_titles
)
from ml_quest.questions import KINDS_WITHOUT_DECISION, PART, TOLERANCE
from ml_quest.skeleton import position_lines
from test_anomaly_skeleton import anomaly_problem
from test_column_position import placement_answers
from test_demand import demand_problem
from test_group_skeleton import group_problem
from test_issue_kind import shown
from test_parts import umbrella_problem
from test_price import price_problem

# 量を決める例, 対象を選ぶ例と, 効果の見積もりの例
QUANTITY = "総菜を作る量"
SELECT = "解約の引き止め"
EFFECT = next(name for name in EXAMPLES if get_value(
    example_problem(name), "action.decision.type"
) == "treat")

# 損得と一緒に聞く問い
PAYOFFS = {"action.decision", "action.terms.action", "action.terms.unit",
           "action.terms.loss_unit", "action.basis", "issue.guard.counted"}

# 聞かない損得を指す文
DANGLING = re.compile(
    r"損得|意思決定|7 の節|行動を決める|決めて動かす|配る数の上限"
)


def levels(problem: dict, key: str) -> list[str]:
    """
    1 つの問いを指す確認の重さを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    found: list[str]
        確認の重さの並び
    """
    found = [item["level"] for item in check(problem) if item["id"] == key]

    return found


def coordinates(kind: str, metric: str) -> dict:
    """
    座標の列 x, y を当てる, 前に答えた損得の無い問題の設定を作る関数

    Parameters
    ----------
    kind: str
        課題の種類
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = placement_answers(example_problem(SELECT), metric, kind)
    for key in ("action.decision", TOLERANCE):
        problem = answer(problem, key, None)

    return problem


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
@pytest.mark.parametrize("name", [QUANTITY, SELECT])
def test_column_decision_is_not_asked(name: str, kind: str) -> None:
    """
    列の予測では損得を聞かず, 前の損得が残っていても, 意思決定しないと
    答えた問題と同じ値を後ろの段階に渡すことを確かめる関数

    Parameters
    ----------
    name: str
        例の名前
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 損得の問いは 1 つも出ず, 答えが無くても直すところにならない
    base = example_problem(name)
    problem = answer(base, "issue.kind", kind)
    empty = answer(problem, "action.decision", None)
    for current in (problem, empty):
        assert not PAYOFFS & set(shown(current))
        assert active_value(current, "action.decision") == {"type": "none"}
        assert not [item for item in check(current)
                    if item["level"] == "error"]
        assert not any("意思決定" in line for line in describe(current))

    # 受け渡しは, 損得を消した問題とも, 意思決定しないと答えた問題とも同じ
    none = answer(problem, "action.decision", {"type": "none"})
    assert handoff(problem) == handoff(empty) == handoff(none)
    assert handoff(problem)["inference"]["decision"] is None
    assert handoff(problem)["inference"]["terms"] is None

    # 前の答えは書き換えない. 種類を戻せば元のまま使える
    assert get_value(problem, "action.decision") == get_value(
        base, "action.decision"
    )
    back = answer(problem, "issue.kind", "decide")
    assert handoff(back) == handoff(base)
    assert describe(back) == describe(base)


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_unused_payoff_is_told(kind: str) -> None:
    """
    前に答えた損得を使わないことを伝え, 使われない損得が無ければ何も
    出さないことを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 列の予測の損得と, 効果の見積もりの配る数の上限
    for name in (QUANTITY, SELECT, EFFECT):
        base = example_problem(name)
        problem = answer(base, "issue.kind", kind)
        found = [item for item in check(problem)
                 if item["id"] == "issue.kind"]
        assert [item["level"] for item in found] == ["info"], name
        assert "前に答えた行動の損得と制約は" in found[0]["message"]
        assert levels(base, "issue.kind") == []
        for value in (None, {"type": "none"}):
            assert levels(answer(problem, "action.decision", value),
                          "issue.kind") == [], name

    # 損得を使う課題と, 種類に関わらず損得を使わない課題では出さない
    stale = group_problem()
    stale.setdefault("action", {})["decision"] = {"type": "treat", "budget": 1}
    for problem in (price_problem(), demand_problem(), stale):
        assert levels(answer(problem, "issue.kind", kind),
                      "issue.kind") == []


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_old_payoff_does_not_change_questions(kind: str) -> None:
    """
    残っている前の損得で, 他の問いと選択肢と確認が変わらないことを
    確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 問いの並びは, 損得の答えの欄の他は同じ
    for name in (QUANTITY, SELECT):
        problem = answer(example_problem(name), "issue.kind", kind)
        empty = answer(problem, "action.decision", None)
        old, new = ([item for item in questions(current)
                     if item["id"] != "action.decision"]
                    for current in (problem, empty))
        assert old == new

        # 比べる相手の問いは残り, 意思決定しない問題と同じ書き方を選べる
        current = shown(problem)["action.current"]
        assert [item["value"] for item in current["choices"]] == [
            "lag", "mean"
        ]

    # 当たりのクラスは流れで聞く. 題は行動を決める場合に限らない
    positive = shown(problem)[f"{PART}.positive"]
    assert positive["ask"] is True and "行動" not in positive["title"]

    # 正解が複数でも, 画面に無い損得を直すように言わない
    many = answer(answer(example_problem(QUANTITY), "issue.kind", kind),
                  f"{PART}.target.extra", ["customers"])
    assert not [item for item in check(many) if "意思決定" in item["message"]]


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_effect_needs_no_budget(tmp_path: Path, kind: str) -> None:
    """
    効果の見積もりは配る数の上限を聞かず, 上限が空のまま書き出せることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 前の上限が残っていても使わない (推論の段階で後から書ける)
    problem = answer(example_problem(EFFECT), "issue.kind", kind)
    assert not PAYOFFS & set(shown(problem))
    assert active_value(problem, "action.decision") is None
    assert handoff(problem)["inference"]["decision"] is None

    # README は, 直すところが残っているとは書かない
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text("utf-8")
    assert "推論の段階で上限を書くと, 効果の高い順に上限まで配る" in readme
    assert "配る数の上限 (" not in readme
    assert "直すところが残っている" not in readme
    config = (project / "configs/default/train.yaml").read_text("utf-8")
    assert "budget: null" in config


def test_readme_tells_default_decision(tmp_path: Path) -> None:
    """
    列の予測の README が, 損得を聞かない課題だけで, 意思決定の既定値を
    付けないと伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    used = "意思決定の既定値は問題の損得と制約"
    unused = "意思決定の既定値は付けない (この種類の課題では損得を聞かないため)"
    for kind in ("decide", *KINDS_WITHOUT_DECISION):
        project = tmp_path / kind
        make_project(answer(example_problem(SELECT), "issue.kind", kind),
                     project)
        readme = (project / "README.md").read_text("utf-8")
        assert (used in readme) is (kind == "decide")
        assert (unused in readme) is (kind != "decide")


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
@pytest.mark.parametrize("make", [price_problem, demand_problem])
def test_needed_values_are_asked(make, kind: str) -> None:
    """
    値が無いと学習も推論もできない課題では, 損得の値を種類に合う題で
    必須のまま聞くことを確かめる関数

    Parameters
    ----------
    make: Callable
        問題の設定を作る関数
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 値はそのまま使う. 結論の言い方は聞かない
    base = make()
    problem = answer(base, "issue.kind", kind)
    asked = shown(problem)["action.decision"]
    assert asked["required"] is True
    assert asked["title"] == "値段や発注の数を決めるのに必要な数値は何ですか"
    assert not {"action.terms.action", "action.terms.unit"} & set(
        shown(problem)
    )
    assert active_value(problem, "action.decision") == get_value(
        base, "action.decision"
    )
    empty = answer(problem, "action.decision", None)
    messages = [item["message"] for item in check(empty)
                if item["id"] == "action.decision"]
    assert messages == [f"「{asked['title']}」に答えてください。"]
    assert section_titles(problem)[7] == SECTIONS[7]


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_anomaly_count_is_asked(kind: str) -> None:
    """
    異常の検知の件数は評価にも使うので, 種類に合う題で必須のまま聞く
    ことを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    problem = answer(anomaly_problem(), "issue.kind", kind)
    asked = shown(problem)[f"{PART}.anomaly.capacity"]
    assert asked["required"] is True
    assert asked["title"].startswith("異常スコアの高い順に")
    assert handoff(problem)["anomaly"]["k"] == asked["value"]


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_coordinates_without_payoff(tmp_path: Path, kind: str) -> None:
    """
    座標を当てる課題は, 損得を答えずに位置の指標を選べ, 許容範囲に入った
    割合を選んだときだけずれの上限を聞くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 座標系を聞く. 平均位置誤差は上限を聞かない
    problem = coordinates(kind, "position_error")
    items = shown(problem)
    assert f"{PART}.target.frame" in items and TOLERANCE not in items
    assert project_error(problem) is None

    # 割合は, 上限に答えるまで画面に出ている問いを指して止める
    share = answer(problem, f"{PART}.evaluation.metric", "within_tolerance")
    assert shown(share)[TOLERANCE]["required"] is True
    assert levels(share, TOLERANCE) == ["error"]
    assert project_error(share) is not None
    assert levels(answer(share, TOLERANCE, -1), TOLERANCE) == ["error"]
    ready = answer(share, TOLERANCE, 0.05)
    assert not [item for item in check(ready) if item["level"] == "error"]
    assert "distance <= 0.05" in position_lines(ready, "within_tolerance", "")
    project = tmp_path / "project"
    make_project(ready, project)
    assert "distance <= 0.05" in (project / "train.py").read_text("utf-8")

    # 出力の形が座標でなければ, 位置の指標は選べない. 位置を決めて動かす
    # 損得が残っていても同じ
    value = answer(share, f"{PART}.output", "value")
    stale = answer(value, "action.decision", {
        "type": "move", "tolerance": 0.05, "failure_cost": 1
    })
    for current in (value, stale):
        metrics = [item["value"] for item in
                   shown(current)[f"{PART}.evaluation.metric"]["choices"]]
        assert not {"position_error", "within_tolerance"} & set(metrics)
        assert TOLERANCE not in shown(current)
        assert levels(current, f"{PART}.evaluation.metric") == ["error"]

    # 分類に変えると, 出力の形と指標の答えが残っていてもずれの上限は聞かない
    classes = answer(share, f"{PART}.task", "classification")
    assert TOLERANCE not in shown(classes)


def test_decide_asks_tolerance_in_payoff() -> None:
    """
    使って何かを決める課題では, ずれの上限を今までどおり損得の中で聞く
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 損得が空なら, 出力の形が座標でも位置の指標は出ない
    problem = coordinates("decide", "position_error")
    metrics = [item["value"] for item in
               shown(problem)[f"{PART}.evaluation.metric"]["choices"]]
    assert "position_error" not in metrics
    moved = placement_answers(problem, "within_tolerance")
    assert TOLERANCE not in shown(moved)
    assert "distance <= 0.05" in position_lines(moved, "within_tolerance", "")


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_rule_consumer_is_for_decisions(kind: str) -> None:
    """
    使い道の「決まりで自動に決める」は, 使って何かを決める課題だけで選べ,
    前の答えが残っていれば選び直してもらうことを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    key = f"{PART}.consumer"
    base = answer(example_problem(QUANTITY), key, "rule")
    problem = answer(base, "issue.kind", kind)
    for current, offered in ((base, True), (problem, False)):
        choices = [item["value"] for item in shown(current)[key]["choices"]]
        assert ("rule" in choices) is offered
        assert levels(current, key) == ([] if offered else ["warning"])
    assert levels(problem, "action.decision") == []


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_texts_do_not_point_to_payoffs(kind: str) -> None:
    """
    損得を聞かない課題の問いと節の名前が, 損得を指さないことを確かめる
    関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 例, 段に分けた問題, 座標と異常の検知, 価格と需要の問い
    problems = [answer(example_problem(name), "issue.kind", kind)
                for name in EXAMPLES]
    problems += [answer(make(), "issue.kind", kind) for make in (
        umbrella_problem, anomaly_problem, price_problem, demand_problem)]
    problems.append(coordinates(kind, "within_tolerance"))
    for problem in problems:
        title = (SECTIONS[7] if "action.decision" in shown(problem)
                 else "比べる相手と制約" if "action.current" in shown(problem)
                 else "制約")
        assert section_titles(problem)[7] == title
        for key, item in shown(problem).items():
            for text in (item["title"], item["help"]):
                assert not DANGLING.search(text), (key, text)

    # 使って何かを決める課題の節の名前は変えない
    assert section_titles(example_problem(QUANTITY)) == SECTIONS


@pytest.mark.parametrize("kind", KINDS_WITHOUT_DECISION)
def test_chained_decision_is_not_asked(kind: str) -> None:
    """
    段に分けた問題でも, 最後の段の損得を聞かないことを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 損得は 1 つも聞かず, 使わない損得は 1 回だけ伝える
    base = answer(umbrella_problem(), "ml.parts.1.positive", "1")
    base = answer(base, "action.decision", {
        "type": "triage", "miss_cost": 5, "false_alarm_cost": 1
    })
    assert handoff(part_problem(base, 1))["inference"]["decision"]
    problem = answer(base, "issue.kind", kind)
    items = shown(problem)
    assert not PAYOFFS & set(items)
    assert items["action.part"]["title"] == "最終の答えは、どの段の出力ですか"
    assert "kind_texts" not in items["action.part"]
    assert levels(problem, "issue.kind") == ["info"]
    assert not [item for item in check(problem) if item["level"] == "error"]
    last = part_problem(problem, 1)
    assert handoff(last)["inference"]["decision"] is None

    # 7 の節の名前は最後の段で決まる (異常の検知の段は, 今のやり方をデータで
    # 書く問いが無い)
    assert section_titles(problem)[7] == "比べる相手と制約"
    ends = answer(problem, "ml.parts.1.target.kind", "anomaly")
    assert section_titles(ends)[7] == "制約"
