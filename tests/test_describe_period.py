from ml_quest import answer, describe, example_problem
from ml_quest.problem import inline
from test_parts import umbrella_problem


def broken(summary: list[str]) -> list[str]:
    """
    要約の文のうち, 「。」が文の途中に入った文を返す関数

    Parameters
    ----------
    summary: list[str]
        要約の文

    Returns
    ----------
    texts: list[str]
        「。。」「。の」「。に」「。)」「。、」を含む文
    """
    # 埋め込んだ答えの「。」の後ろに続きやすい文字
    texts = [text for text in summary
             if any(mark in text for mark in ("。。", "。の", "。に", "。)",
                                              "。、", "。 "))]

    return texts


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
    assert inline("文。 。") == "文"
    assert inline("。") == ""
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
    assert any("決める時点 前の日の 17 時)" in text for text in summary)
    assert "成功の基準: 解約が減る。" in summary
    assert broken(summary) == []


def test_describe_drops_period_in_lists() -> None:
    """
    守る制約の並びと, 「。」だけの答えでも, 「。」が文の途中に入らない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    # 制約の並びの各項目の「。」は外す
    problem = example_problem("解約の引き止め")
    problem = answer(problem, "ml.constraints",
                     ["社外に出さない。", "夜は連絡しない。 。"])
    summary = describe(problem)
    assert "守る制約: 社外に出さない、夜は連絡しない。" in summary
    assert broken(summary) == []

    # 「。」だけの持ち主と答えの無い持ち主 (None) は, どちらも「誰か」
    for owner in ("。", None):
        only = answer(example_problem("解約の引き止め"), "issue.owner",
                      owner)
        assert describe(only)[0].startswith("誰かの課題: ")
        assert broken(describe(only)) == []


def test_describe_drops_period_in_parts() -> None:
    """
    段に分けた問題の要約でも, 答えの「。」が文の途中に入らないことを
    確かめる関数

    Returns
    ----------
    None
    """
    # 課題に 1 つの答えと, 段ごとの答え
    problem = umbrella_problem()
    problem = answer(problem, "issue.owner", "私。")
    problem = answer(problem, "ml.parts.0.what", "3 日後の天気の状態。")
    problem = answer(problem, "ml.parts.1.what", "傘が要るか。 。")
    summary = describe(problem)
    assert summary[0].startswith("私の課題: ")
    assert ("「天気」の段: 機械学習で予測すること: 3 日後の天気の状態 ("
            in "".join(summary))
    assert "「傘」の段: 機械学習で予測すること: 傘が要るか (" in "".join(
        summary
    )
    assert broken(summary) == []
