from ml_quest import (
    answer, check, example_problem, handoff, questions
)
from test_parts import umbrella_problem

# 見本 (総菜の量を決める意思決定がある列の予測と, 意思決定しない問題)
DISHES = "総菜を作る量"
SORTING = "問い合わせの振り分け (機械学習なし)"

# 振り分ける意思決定 (傘を持たずに濡れる損と, 持って行って使わない手間)
TRIAGE = {"type": "triage", "miss_cost": 9, "false_alarm_cost": 1,
          "capacity": 10}


def terms_questions(problem: dict) -> dict:
    """
    結論の文に使う言葉の 2 つの問いを, 識別子から引ける形で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: dict
        識別子から問い
    """
    items = {item["id"]: item for item in questions(problem)}
    found = {key: items[key] for key in ("action.terms.action",
                                         "action.terms.unit")}

    return found


def test_terms_questions_apply() -> None:
    """
    意思決定のある問題だけ, 行動の言い方と数え方を問い, 答えなくてよい
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 意思決定のある問題は問う (任意)
    problem = example_problem(DISHES)
    for item in terms_questions(problem).values():
        assert item["applies"] and not item["required"]
        assert item["section"] == 7 and item["kind"] == "text"
        assert not item["multiline"] and item["answered"] is False

    # 意思決定しないと答えたか, 機械学習を使わない問題は問わない
    quiet = answer(problem, "action.decision", {"type": "none"})
    for item in terms_questions(quiet).values():
        assert not item["applies"]
    for item in terms_questions(example_problem(SORTING)).values():
        assert not item["applies"]


def test_terms_handoff() -> None:
    """
    答えた言葉を推論の受け渡しに渡し, 答えなければ None で渡すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 答えなければ今の形 (確認も変わらない)
    problem = example_problem(DISHES)
    assert handoff(problem)["inference"]["terms"] is None

    # 前後の空白は除き, 片方だけでも渡す
    problem = answer(problem, "action.terms.action", " 発注する ")
    assert handoff(problem)["inference"]["terms"] == {
        "action": "発注する", "unit": None}
    problem = answer(problem, "action.terms.unit", "品")
    assert handoff(problem)["inference"]["terms"] == {
        "action": "発注する", "unit": "品"}
    assert not [item for item in check(problem)
                if item["level"] == "error"]

    # 答えを消せば None
    for key in ("action.terms.action", "action.terms.unit"):
        problem = answer(problem, key, "")
    assert handoff(problem)["inference"]["terms"] is None

    # 意思決定しないと答え直した問題は, 古い答えを使わない
    problem = answer(problem, "action.terms.action", "発注する")
    problem = answer(problem, "action.decision", {"type": "none"})
    assert handoff(problem)["inference"]["terms"] is None


def test_terms_chained() -> None:
    """
    段に分けた問題の言葉は, 問題に 1 つで最終の答えを決める段の
    受け渡しに渡すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 最終の答えの段に意思決定があれば問い, 答えは問題の action に入る
    problem = answer(umbrella_problem(), "action.decision", TRIAGE)
    items = terms_questions(problem)
    assert all(item["applies"] for item in items.values())
    problem = answer(problem, "action.terms.action", "持っていく")
    problem = answer(problem, "action.terms.unit", "日")
    assert problem["action"]["terms"] == {"action": "持っていく",
                                           "unit": "日"}

    # 最終の段の受け渡しだけが言葉を持つ (前の段は意思決定しない)
    expected = {"action": "持っていく", "unit": "日"}
    assert handoff(problem, "傘")["inference"]["terms"] == expected
    assert handoff(problem, "天気")["inference"]["terms"] is None
