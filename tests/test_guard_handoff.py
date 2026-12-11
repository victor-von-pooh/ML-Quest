from ml_quest import describe, example_problem, handoff

# 効果の見積もりの見本 (ガードレール指標は配ったクーポンの数) と, 列の予測
# の見本 (ガードレール指標をバックテストで数える)
COUPONS = "クーポンを配る相手 (効果の見積もり)"
DISHES = "総菜を作る量"

# 推論の段階で数えないことの文の頭
BY_USER = "ガードレール指標は推論の段階では数えません。"


def test_guard_passed_uncounted() -> None:
    """
    列の予測でない役割でも, ガードレール指標を数えない形 (counted が None)
    で受け渡しに渡し, 要約の文に, 確認はユーザーが行うと書くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = example_problem(COUPONS)
    guard = handoff(problem)["inference"]["guard"]
    assert guard is not None
    assert guard["name"] == problem["issue"]["guard"]["name"]
    assert guard["counted"] is None
    assert any(sentence.startswith(BY_USER)
               for sentence in describe(problem))


def test_column_guard_without_note() -> None:
    """
    列の予測では, 要約の文に数えないことの文を足さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = example_problem(DISHES)
    assert not any(sentence.startswith(BY_USER)
                   for sentence in describe(problem))
