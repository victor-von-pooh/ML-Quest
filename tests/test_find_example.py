import pytest

from ml_quest import PART, active_value, example_problem, find_example


def test_find_example_by_answers() -> None:
    """
    見本の名前を写さずに, 作り方と役割とタスクの答えで見本を選べることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 選んだ見本の答えは, 指定したものと同じ
    cases = [
        ("scratch", "predict", "classification"),
        ("scratch", "predict", "forecasting"),
        ("scratch", "effect", None),
        (None, None, None),
    ]
    for method, role, task in cases:
        problem = example_problem(find_example(method, role, task))
        assert active_value(problem, f"{PART}.method") == method
        assert active_value(problem, f"{PART}.role") == role
        if task is not None:
            assert active_value(problem, f"{PART}.task") == task

    # 役割の既定は予測する. 並びで最初に合うものを返す
    assert find_example("scratch") == find_example("scratch", "predict")
    assert find_example("scratch", "predict", "classification") == (
        find_example("scratch", task="classification")
    )

    # 作り方, 役割, タスクが同じ見本 (表の分類と画像の分類) は, 問いの
    # 識別子と値の組で分かれる
    table = find_example(
        "scratch", "predict", "classification",
        {f"{PART}.consumer": "rule"}
    )
    image = find_example(
        "scratch", "predict", "classification",
        {f"{PART}.consumer": "human"}
    )
    assert table != image
    assert active_value(example_problem(table), f"{PART}.consumer") == "rule"
    assert active_value(example_problem(image), f"{PART}.consumer") == "human"
    # 答えの組が全て合うものだけ
    with pytest.raises(LookupError):
        find_example(
            "scratch", "predict", "classification",
            {f"{PART}.consumer": "human", f"{PART}.target.kind": "image"}
        )

    # 合う見本が無ければ LookupError
    with pytest.raises(LookupError):
        find_example("finetune", "predict")
    # 選べない作り方 (学習しない作り方) の見本は無い
    for method in ("rule", "pretrained"):
        with pytest.raises(LookupError):
            find_example(method, "predict")
    with pytest.raises(LookupError):
        find_example("scratch", "predict", "no_such_task")
