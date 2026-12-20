"""
観測から動作を決める役割と, 位置を決めて動かす意思決定の型の選択肢と,
雛形が無いために書き出すときに返す文を確認するテスト
"""

import pytest

from ml_quest import (
    DECISION_TYPE_NAMES, OUTPUT_NAMES, OUTPUTS, ROLE_NAMES, ROLES,
    TARGET_KINDS, check, example_problem, project_error, questions
)
from ml_quest.problem import set_value

# 役割の場所
PART = "ml.parts.0"

# 観測から動作を決める役割の回り道のうち, 強化学習の方策の回り道の文の
# 始まり (前は模倣学習の回り道)
POLICY_DETOUR = "環境を Python で書いて強化学習で学ぶ方策なら"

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
    役割の最後に観測から動作を決める役割があり, 出力の形と正解の種類の
    行動はその役割だけに合う
    """
    assert ROLES[-1]["value"] == "act"
    assert ROLES[-1]["label"].startswith(f"{ROLE_NAMES['act']} (")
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
        "役割が「観測から動作を決める」の雛形はまだありません。"
    ), message
    assert "ためです。" in message
    assert "回帰の雛形を書き出せます" in message
    assert message.endswith("。")


def act_problem() -> dict:
    """
    役割, 正解の種類, 出力の形を全て雛形の無い値にした問題の設定を作る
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


def test_act_detour_names_all_answers() -> None:
    """
    観測から動作を決める役割の模倣学習の回り道の文は変える
    答えを全て書き, その答えにすると書き出せる (最初の問題は, 役割,
    正解の種類, 出力の形を全て雛形の無い値にする)
    """
    from ml_quest.skeleton import UNWRITTEN

    # 文に書いた答え (画面の選択肢の名前. 模倣学習の回り道の「<問いの
    # 名前>は」の後, 次の問いの名前までに書く)
    changed = {"役割": "予測する", "正解の種類": "表の列", "出力の形": "値"}
    detour = UNWRITTEN["act"][1].split(POLICY_DETOUR, 1)[0]
    for title, label in changed.items():
        assert f"{title}は" in detour, title
        after = detour.split(f"{title}は", 1)[1]
        after = min((after.split(f"{other}は", 1)[0] for other in changed),
                    key=len)
        assert f"「{label}」" in after, title

    # 文に書いた名前を値に戻して答えると書き出せる
    tables = {"役割": (f"{PART}.role", ROLES),
              "正解の種類": (f"{PART}.target.kind", TARGET_KINDS),
              "出力の形": (f"{PART}.output", OUTPUTS)}
    problem = act_problem()
    assert project_error(problem) is not None
    for title, label in changed.items():
        key, choices = tables[title]
        value = next(item["value"] for item in choices
                     if item["label"].split(" (")[0] == label)
        set_value(problem, key, value)
    assert project_error(problem) is None


def label_value(choices: list[dict], label: str) -> str:
    """
    選択肢の名前 (括弧の前) から値を返す関数

    Parameters
    ----------
    choices: list[dict]
        選択肢
    label: str
        画面の選択肢の名前

    Returns
    ----------
    value: str
        選択肢の値
    """
    # 括弧の前の名前が同じ選択肢
    value = next(item["value"] for item in choices
                 if item["label"].split(" (")[0] == label)

    return value


def test_act_policy_detour() -> None:
    """
    観測から動作を決める役割の強化学習の方策の回り道の文の
    とおりに答え, 続いて出る問いに答えると書き出せる
    """
    from ml_quest.questions import COLLECTS, METRICS, QUESTIONS
    from ml_quest.skeleton import UNWRITTEN

    # 強化学習の回り道に書いた答え (「<問いの名前>は」か, 括弧の前までの
    # 問いの題の「」の後の「には」に続く「」の中)
    detour = POLICY_DETOUR + UNWRITTEN["act"][1].split(POLICY_DETOUR, 1)[1]
    titles = {item["id"]: item["title"].split(" (")[0]
              for item in QUESTIONS}
    asked = {
        f"{PART}.role": ("役割は", ROLES),
        f"{PART}.output": ("出力の形は", OUTPUTS),
        f"{PART}.evaluation.metric": ("最良を選ぶ指標は", METRICS),
        f"{PART}.autonomous": (f"「{titles[f'{PART}.autonomous']}」には",
                               None),
        f"{PART}.collect": (f"「{titles[f'{PART}.collect']}」には",
                            COLLECTS),
    }
    problem = act_problem()
    for key, (head, choices) in asked.items():
        assert head in detour, key
        label = detour.split(head, 1)[1].split("「", 1)[1].split("」", 1)[0]
        value = (label == "はい" if choices is None
                 else label_value(choices, label))
        set_value(problem, key, value)
    assert project_error(problem) is not None

    # 続いて出る問い (シミュレータと安全上の制約) に答えると書き出せる
    for key, value in (
        ("simulator", "other"),
        ("policy.action_limits", "選んでよい行動の番号: 0, 1, 2"),
        ("policy.stop", "観測の下限: -2,\n観測の上限: 2,"),
        ("policy.fallback", "stop"), ("policy.approver", "設備の責任者"),
    ):
        set_value(problem, f"{PART}.{key}", value)
    assert project_error(problem) is None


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


def test_move_is_reported_with_detour() -> None:
    """
    位置を決めて動かす型は, 書き出すときに理由と回り道を返し, 文の
    とおりに意思決定しないにすると書き出せる
    """
    from ml_quest.questions import DECISION_TYPES

    problem = with_answers("総菜を作る量", {
        f"{PART}.task": "regression", "action.decision": MOVE,
    })
    message = project_error(problem)
    assert message is not None
    assert message.startswith(
        "行動の損得と制約が「位置を決めて動かす」の雛形はまだありません。"
    ), message
    assert message.endswith("。")

    # 文に書いた名前を値に戻して答える
    label = message.split("行動の損得と制約を「", 1)[1].split("」", 1)[0]
    value = next(item["value"] for item in DECISION_TYPES
                 if item["label"].split(" (")[0] == label)
    set_value(problem, "action.decision", {"type": value})
    assert project_error(problem) is None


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
    観測から動作を決める役割では, 最良を選ぶ指標に成功率が出て, 雛形が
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

    # 雛形が無いので記録せず, 代わりの loss で監視して名前と向きを残す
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
