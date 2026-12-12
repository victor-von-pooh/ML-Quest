from ml_quest import answer, describe, example_problem
from ml_quest.problem import inline


def test_inline() -> None:
    """
    埋め込む答えから末尾の「。」だけを外すことを確かめる関数

    Returns
    ----------
    None
    """
    # 末尾の「。」と空白は外し, 文の途中の「。」と文字列でない値は残す
    assert inline("私。") == "私"
    assert inline("回。。 ") == "回"
    assert inline("前の日。17 時") == "前の日。17 時"
    assert inline(5) == 5
    assert inline(None) is None


def test_describe_drops_answer_period() -> None:
    """
    「。」で終わる答えを筋道の文の途中に埋め込んでも, 「。」が文の途中に
    入らないことを確かめる関数

    Returns
    ----------
    None
    """
    # 12/12 のテストで出た「私。の課題」と「回。。」
    problem = example_problem("解約の引き止め")
    problem = answer(problem, "issue.owner", "私。")
    problem = answer(problem, "issue.kpi.unit", "回。")
    problem = answer(problem, "issue.guard.measure", "苦情を数える。")
    problem = answer(problem, "action.when", "前の日の 17 時。")
    problem = answer(problem, "verification.success", "解約が減る。")
    summary = describe(problem)
    assert summary[0].startswith("私の課題: ")
    assert any("(回。今 400。" in text for text in summary)
    assert any("測り方: 苦情を数える)。" in text for text in summary)
    assert any("前の日の 17 時に" in text for text in summary)
    assert "成功の基準: 解約が減る。" in summary
    assert not any("。。" in text or "。の" in text or "。に" in text
                   or "。)" in text for text in summary)
