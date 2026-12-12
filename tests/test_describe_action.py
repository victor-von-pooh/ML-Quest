from ml_quest import answer, describe, example_problem


def test_describe_action_with_verb() -> None:
    """
    決めることの答えが動詞で終わっても, 筋道の文が崩れないことを確かめる
    関数

    Returns
    ----------
    None
    """
    # 12/12 のテストで出た「〜を意思決定するを決める」
    problem = example_problem("解約の引き止め")
    problem = answer(problem, "action.who", "私")
    problem = answer(problem, "action.when", "予測直後。")
    for what in ("傘を持って行くかを意思決定する。", "作る量を決める",
                 "連絡する人を選ぶ", "品ごとの作る量"):
        summary = describe(answer(problem, "action.what", what))
        text = next(text for text in summary
                    if text.startswith("決めること: "))
        assert text == (f"決めること: {what.rstrip('。')} (決める人 私、"
                        "決める時点 予測直後)。")
        assert not any("るを" in text or "うを" in text or "ぶを" in text
                       for text in summary)


def test_describe_action_without_who() -> None:
    """
    決める人と時点を答えていなければ, 「誰か」「いつか」で埋めずに, 決める
    ことだけの文にすることを確かめる関数

    Returns
    ----------
    None
    """
    # 決める人と時点を消す
    problem = example_problem("解約の引き止め")
    problem = answer(problem, "action.who", None)
    problem = answer(problem, "action.when", None)
    summary = describe(problem)
    assert "決めること: 引き止めの連絡をする会員。" in summary
    assert not any("誰か" in text or "いつか" in text for text in summary)
