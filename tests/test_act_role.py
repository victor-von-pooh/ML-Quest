"""
観測から動作を決める役割と, 位置を決めて動かす意思決定の型の選択肢と,
テンプレートが無い役割で書き出すときに返す文を確認するテスト
"""

import re
from typing import Optional

import pytest

from ml_quest import (
    DECISION_TYPE_NAMES, OUTPUT_NAMES, OUTPUTS, ROLE_NAMES, ROLES,
    TARGET_KINDS, check, example_problem, get_value, new_problem,
    project_error, questions
)
from ml_quest.form import AXIS_CHOICES, FORM_NAMES, short_label
from ml_quest.problem import role_name, set_value

# 役割の場所
PART = "ml.parts.0"

# 観測から動作を決める役割の回り道のうち, 強化学習の方策の回り道の文の
# 始まり (前は, 人の実演をまねる回り道)
POLICY_DETOUR = "観測が数値の並び (関節の角度など) で、"

# 位置を決めて動かす型の答え (損得は数で書く)
MOVE = {"type": "move", "tolerance": 0.02, "failure_cost": 300}


def with_answers(name: str, answers: dict) -> dict:
    """
    例の問題に答えを直に書いた問題の設定を作る関数

    Parameters
    ----------
    name: str
        例の問題の名前
    answers: dict
        問いの識別子と答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # answer は選択肢に無い組を断るので, 確認を見るために直に書く
    problem = example_problem(name)
    for key, value in answers.items():
        set_value(problem, key, value)

    return problem


def choice_values(problem: dict, key: str) -> list[str]:
    """
    問いの今の選択肢の値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    values: list[str]
        選択肢の値 (問いが要らなければ空)
    """
    # 問いの並びから, 要る問いで同じ識別子の問い
    values = [choice["value"] for item in questions(problem)
              if item["id"] == key and item["applies"]
              for choice in item.get("choices", [])]

    return values


def test_act_choices() -> None:
    """
    役割の並びの最後は, 観測から動作を決める, 式で組み立てる, 合うテンプレートは
    無い, の順で, 出力の形と
    正解の種類の行動はその役割だけに合う
    """
    assert [item["value"] for item in ROLES[-3:]] == ["act", "compose",
                                                      "own"]
    assert ROLES[-3]["label"].startswith(f"{ROLE_NAMES['act']} (")
    outputs = {item["value"]: item for item in OUTPUTS}
    kinds = {item["value"]: item for item in TARGET_KINDS}
    for item in (outputs["action"], kinds["action"]):
        assert item["roles"] == ["act"]
        assert item["label"].startswith(f"{OUTPUT_NAMES['action']} (")


def test_inference_action_name_matches() -> None:
    """
    行動の名前は, ML-Inference の出力の形の名前と同じ
    """
    names = pytest.importorskip("ml_inference.names")
    assert OUTPUT_NAMES["action"] == names.FORM_NAMES["action"]


def test_act_narrows_later_choices() -> None:
    """
    観測から動作を決める役割では, 正解の種類を問い, 出力の形と正解の
    種類の選択肢は行動だけになる
    """
    problem = with_answers("総菜を作る量", {f"{PART}.role": "act"})
    assert choice_values(problem, f"{PART}.output") == ["action"]
    assert choice_values(problem, f"{PART}.target.kind") == ["action"]


def test_act_is_reported_with_detour() -> None:
    """
    観測から動作を決める役割は, 書き出すときに役割の文で理由と回り道を
    返す
    """
    problem = with_answers("総菜を作る量", {
        f"{PART}.role": "act", f"{PART}.target.kind": "action",
        f"{PART}.output": "action",
    })
    message = project_error(problem)
    assert message is not None
    assert message.startswith(
        "役割が「観測から動作を決める」のテンプレートはまだありません。"
    ), message
    assert "ためです。" in message
    assert "回帰のテンプレートを書き出せます" in message
    assert message.endswith("。")


def act_problem() -> dict:
    """
    役割, 正解の種類, 出力の形を全てテンプレートの無い値にした問題の設定を作る
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        観測から動作を決める役割の問題の設定 (書き出せない)
    """
    # 例の問題の役割と出力だけを変える
    problem = with_answers("総菜を作る量", {
        f"{PART}.role": "act", f"{PART}.target.kind": "action",
        f"{PART}.output": "action",
    })

    return problem


def detour_answers(detour: str) -> dict[str, list[str]]:
    """
    回り道の文に書いた, 課題の形の部品の答えを読む関数

    Parameters
    ----------
    detour: str
        回り道の文 (「<部品の名前>は」の後, 次の部品の名前までの「」の中に,
        選択肢の名前を書いたもの)

    Returns
    ----------
    asked: dict[str, list[str]]
        部品の名前から, 選択肢の値の並び
    """
    heads = {axis: f"{FORM_NAMES[axis]}は"
             for axis in ("keeps", "materials", "shapes", "clues")}
    asked = {}
    for axis, head in heads.items():
        assert head in detour, axis
        after = detour.split(head, 1)[1].split("と答えると", 1)[0]
        after = min((after.split(other, 1)[0] for other in heads.values()),
                    key=len)
        values = {short_label(item): item["value"]
                  for item in AXIS_CHOICES[axis]}
        asked[axis] = [values[label] for label
                       in re.findall("「(.*?)」", after)]

    return asked


@pytest.mark.parametrize("skipped", [None, "keeps"])
def test_act_imitation_detour(skipped: Optional[str]) -> None:
    """
    観測から動作を決める役割の, 人の実演があるときの回り道の文のとおりに
    答えると, テンプレートが「実演をまねる」に決まり, 続いて出る問いに答えると書き
    出せる. 成果物は, 答えなくても同じ
    """
    from ml_quest import answer
    from ml_quest.form import IMITATION_NAME
    from ml_quest.skeleton import UNWRITTEN

    detour = UNWRITTEN["act"][1].split(POLICY_DETOUR, 1)[0]
    asked = detour_answers(detour)
    assert asked == {"keeps": ["behavior"], "materials": ["image", "series"],
                     "shapes": ["motion"], "clues": ["human"]}
    assert f"「{IMITATION_NAME}」に決まり" in detour
    asked.pop(skipped, None)

    problem = answer(new_problem("腕の動き"), "issue.kind", "build")
    problem = answer(problem, "ml.use", True)
    problem = answer(problem, f"{PART}.role", "act")
    for axis, values in asked.items():
        assert get_value(problem, f"{PART}.role") == "act", axis
        problem = answer(problem, f"{PART}.{axis}", values)
    assert get_value(problem, f"{PART}.role") == "predict"
    assert role_name(problem, "predict").startswith(IMITATION_NAME)

    # 1 時刻を 1 行にした表の列を答えて, 残りの必須の問いに答える
    assert project_error(problem) is not None
    given = {"information.columns": ["x", "y", "dx", "dy"],
             "information.known": ["x", "y"],
             f"{PART}.target.column": "dx", f"{PART}.task": "regression",
             f"{PART}.method": "scratch", f"{PART}.evaluation.metric": "mae"}
    while left := [item for item in questions(problem) if item["applies"]
                   and item["required"] and not item["answered"]]:
        choices = left[0].get("choices") or [{"value": "試しの答え"}]
        problem = answer(problem, left[0]["id"], given.get(
            left[0]["id"], choices[0]["value"]
        ))
    assert project_error(problem) is None


@pytest.mark.parametrize("skipped", [None, "keeps"])
def test_act_policy_detour(skipped: Optional[str]) -> None:
    """
    観測から動作を決める役割の強化学習の回り道の文のとおりに答えると,
    テンプレートが強化学習に決まり, 続いて出る問いに答えると書き出せる. 成果物は, 流れで聞かれないので, 答えなくても同じ
    """
    from ml_quest import answer
    from ml_quest.skeleton import UNWRITTEN

    detour = UNWRITTEN["act"][1].split(POLICY_DETOUR, 1)[1]
    asked = detour_answers(detour)
    assert asked["materials"] == ["series", "environment"]
    assert "画像や点群の観測は、まだ使えません" in detour
    asked.pop(skipped, None)

    # 役割から答えた問題と, テンプレートの無い答えを直に書いた問題
    for problem in (answer(new_problem("歩く動き"), "ml.use", True),
                    act_problem()):
        set_value(problem, f"{PART}.role", "act")
        for axis, values in asked.items():
            assert get_value(problem, f"{PART}.role") == "act", axis
            problem = answer(problem, f"{PART}.{axis}", values)
        assert get_value(problem, f"{PART}.role") == "effect"
        assert get_value(problem, f"{PART}.autonomous") is True
        assert get_value(problem, f"{PART}.keeps") == asked.get("keeps")
        assert f"「{role_name(problem, 'effect')}」に決まります" in detour

    # 続いて出る問い (集め方と安全上の制約) に答えると書き出せる
    assert project_error(problem) is not None
    for key, value in (
        ("collect", "simulator"), ("simulator", "other"),
        ("evaluation.metric", "reward"),
        ("policy.action_limits", "選んでよい行動の番号: 0, 1, 2"),
        ("policy.stop", "観測の下限: -2,\n観測の上限: 2,"),
        ("policy.fallback", "stop"), ("policy.approver", "設備の責任者"),
    ):
        problem = answer(problem, f"{PART}.{key}", value)
    assert project_error(problem) is None


def test_act_asks_form() -> None:
    """
    観測から動作を決める役割を先に選んだ人にも, テンプレートを決める部品の問いを
    流れで聞き, 選択肢には次にすることを添える
    """
    from ml_quest import answer

    # 添える文は, 役割を選ぶ前にも出す
    problem = answer(new_problem("歩く動き"), "ml.use", True)
    for chosen in (None, "act"):
        problem = answer(problem, f"{PART}.role", chosen)
        items = {item["id"]: item for item in questions(problem)}
        note = next(item["note"] for item in items[f"{PART}.role"]["choices"]
                    if item["value"] == "act")
        assert note.startswith("この役割を選んだだけでは、書き出せるテンプレートは")
        for axis in ("materials", "shapes", "clues"):
            assert items[f"{PART}.{axis}"]["ask"], axis
            assert FORM_NAMES[axis] in note

    # テンプレートのある役割では, これまでどおり流れで聞かない
    problem = answer(problem, f"{PART}.role", "predict")
    items = {item["id"]: item for item in questions(problem)}
    assert not items[f"{PART}.shapes"]["ask"]


def test_move_answer_rejects_negative() -> None:
    """
    位置を決めて動かす型の項目は, 書くときに負の値を断る
    """
    from ml_quest import answer

    problem = with_answers("総菜を作る量", {f"{PART}.task": "regression"})
    for field in ("tolerance", "failure_cost"):
        with pytest.raises(ValueError):
            answer(problem, "action.decision", {**MOVE, field: -1})


@pytest.mark.parametrize("task, shown", [
    ("regression", True), ("forecasting", False),
    ("classification", False),
])
def test_move_fits_regression(task: str, shown: bool) -> None:
    """
    位置を決めて動かす型は, 列の予測の回帰だけで選択肢に出る
    """
    problem = with_answers("総菜を作る量", {f"{PART}.task": task})
    assert ("move" in choice_values(problem, "action.decision")) is shown


def test_move_needs_regression() -> None:
    """
    回帰でないタスクで位置を決めて動かす型を選ぶと error にする
    """
    problem = with_answers("総菜を作る量", {"action.decision": MOVE})
    messages = [item["message"] for item in check(problem)
                if item["level"] == "error"
                and item["id"] == "action.decision"]
    assert messages == [
        f"「{DECISION_TYPE_NAMES['move']}」判断には、回帰のタスクが必要です"
        " (今は時系列の予測)。"
    ]


def test_move_fields_are_checked() -> None:
    """
    位置を決めて動かす型は, 成功とみなすずれの上限と失敗したときの損が
    要り, どちらも正の数にする
    """
    problem = with_answers("総菜を作る量", {
        f"{PART}.task": "regression",
        "action.decision": {"type": "move", "tolerance": 0},
    })
    messages = [item["message"] for item in check(problem)
                if item["level"] == "error"
                and item["id"] == "action.decision"]
    assert any("failure_cost" in message for message in messages)
    assert any(message.startswith("tolerance ") for message in messages)


def test_move_is_exported() -> None:
    """
    位置を決めて動かす型は書き出せて, 推論の受け渡しには意思決定を
    渡さない (ML-Inference にまだ無い型のため)
    """
    from ml_quest import handoff

    problem = with_answers("総菜を作る量", {
        f"{PART}.task": "regression", "action.decision": MOVE,
        f"{PART}.target.frame": "robot",
    })
    assert project_error(problem) is None
    assert handoff(problem)["inference"]["decision"] is None


def test_act_other_metric_names_loss() -> None:
    """
    観測から動作を決める役割でその他の指標を選ぶと, 代わりに選ぶ指標は
    検証用の分割の loss で, 確認の warning もその名前で呼ぶ (分類の
    cross-entropy の名前を出さない)
    """
    from ml_quest.check import stand_in_metric

    problem = act_problem()
    for key, value in (("evaluation.metric", "other"),
                       ("evaluation.name", "place_rate"),
                       ("evaluation.better", "higher")):
        set_value(problem, f"{PART}.{key}", value)
    assert stand_in_metric(problem) == "loss"
    messages = [item["message"] for item in check(problem)
                if item["level"] == "warning"
                and item["id"] == f"{PART}.evaluation.metric"]
    assert messages == [
        "その他の指標 place_rate は書き出す学習のスクリプトが記録しない"
        "ので、最良のモデルは候補の「loss」で選びます。成功の基準を "
        "place_rate で書いていると、学習・評価と推論の段階ではその基準を"
        "満たしたかを判定できません。"
    ]
    assert "cross-entropy" not in messages[0]


def test_act_success_rate() -> None:
    """
    観測から動作を決める役割では, 最良を選ぶ指標に成功率が出て, テンプレートが
    記録しない指標として代わりの loss で最良を選ぶことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_quest import (
        METRIC_NAMES, metric_better, metric_note, metric_recorded
    )
    from ml_quest.check import stand_in_metric
    from ml_quest.handoff import training_of

    # 選択肢は表の順に loss, 成功率, その他. 名前, 向き, 意味の文は表から
    problem = act_problem()
    assert choice_values(problem, f"{PART}.evaluation.metric") == [
        "loss", "success_rate", "other"
    ]
    assert METRIC_NAMES["success_rate"] == "成功率"
    assert metric_better("success_rate") == "higher"
    assert metric_note("success_rate", problem).endswith("0 から 1。")

    # テンプレートが無いので記録せず, 代わりの loss で監視して名前と向きを残す
    set_value(problem, f"{PART}.evaluation.metric", "success_rate")
    assert not metric_recorded(problem, "success_rate")
    assert stand_in_metric(problem) == "loss"
    assert training_of(problem)["other"] == {"name": "success_rate",
                                             "better": "higher"}

    # 他の役割の選択肢には出ない
    column = example_problem("総菜を作る量")
    assert "success_rate" not in choice_values(
        column, f"{PART}.evaluation.metric"
    )
