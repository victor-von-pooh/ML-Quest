import copy

import pytest
from ml_quest import (
    answer_version, check, dataset_answer_version, evaluation_version,
    example_problem, inspect_key, make_project, load_problem, save_problem,
    theme_of, with_theme, without_theme
)
from ml_quest.repository import problem_from

QUESTION = {"id": "q1", "text": "この予測を発注に使ってよいか",
            "kind": "usable", "line": 3.0, "margin": None}
EVALUATION = {
    "id": "e1", "name": "店の 1 年分", "method": "fixed",
    "metric": {"name": "mae", "better": "lower"},
    "guards": [{"name": "rmse", "better": "lower", "line": 5.0}],
    "data": {"source": "/data/shop.csv"},
}


def themed() -> dict:
    """
    テーマの写しを入れた例題を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = with_theme(example_problem("総菜を作る量"), "t1", QUESTION,
                         EVALUATION)

    return problem


def test_theme_keeps_answer_versions() -> None:
    """
    テーマを写しても, 前の結果が「古い」にならないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain = example_problem("総菜を作る量")
    before = copy.deepcopy(plain)
    problem = with_theme(plain, "t1", QUESTION, EVALUATION)
    assert plain == before
    assert answer_version(problem) == answer_version(plain)
    assert dataset_answer_version(problem) == dataset_answer_version(plain)
    assert without_theme(problem) == plain


def test_theme_is_known_key() -> None:
    """
    テーマの写しが, 知らない項目と言われないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert check(themed()) == check(example_problem("総菜を作る量"))


def test_theme_survives_saving(tmp_path) -> None:
    """
    保存して読み直しても, 同じ写しを読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ

    Returns
    ----------
    None
    """
    save_problem(themed(), tmp_path / "problem.yaml")
    theme = theme_of(load_problem(tmp_path / "problem.yaml"))
    assert theme["id"] == "t1"
    assert theme["question"] == QUESTION
    assert theme["evaluation"]["version"] == evaluation_version(EVALUATION)


def test_theme_not_copied(tmp_path) -> None:
    """
    書き出したプロジェクトと, 取り込んだ問題に写しを残さないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時のディレクトリ

    Returns
    ----------
    None
    """
    problem = with_theme(example_problem("解約の引き止め"), "t1", QUESTION,
                         EVALUATION)
    make_project(problem, tmp_path / "project", accept_errors=True)
    copied = load_problem(tmp_path / "project" / "problem.yaml")
    assert theme_of(problem) is not None
    assert "theme" not in copied
    assert "theme" not in problem_from(problem, tmp_path, "problem.yaml")


def test_theme_does_not_reinspect() -> None:
    """
    テーマを写しても, データの候補を求め直さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain = example_problem("解約の引き止め")
    problem = with_theme(plain, "t1", QUESTION, EVALUATION)
    assert inspect_key(problem) == inspect_key(plain)


def test_evaluation_version() -> None:
    """
    評価のバージョンが, 測り方を変えたときだけ替わることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    version = evaluation_version(EVALUATION)
    assert evaluation_version({**EVALUATION, "name": "別の名前"}) == version
    assert evaluation_version({**EVALUATION, "id": "e2"}) == version
    for changed in (
        {"method": "moving"}, {"guards": []},
        {"metric": {"name": "rmse", "better": "lower"}},
        {"data": {"source": "/data/other.csv"}},
    ):
        assert evaluation_version({**EVALUATION, **changed}) != version


@pytest.mark.parametrize("place, value", [
    ("question", {**QUESTION, "kind": "other"}),
    ("question", {**QUESTION, "text": " "}),
    ("question", {**QUESTION, "margin": -1}),
    ("question", {**QUESTION, "line": float("nan")}),
    ("evaluation", {**EVALUATION, "method": "guess"}),
    ("evaluation", {**EVALUATION, "metric": {"name": "mae"}}),
    ("evaluation", {**EVALUATION, "guards": [
        {"name": "rmse", "better": "lower"}
    ]}),
])
def test_broken_theme(place: str, value: dict) -> None:
    """
    形の違う問いと評価を, 書くときは断り, 読むときは無いとすることを確かめる
    関数

    Parameters
    ----------
    place: str
        違う形にする場所
    value: dict
        違う形の値

    Returns
    ----------
    None
    """
    given = {"question": QUESTION, "evaluation": EVALUATION, place: value}
    with pytest.raises(ValueError):
        with_theme(example_problem("総菜を作る量"), "t1", **given)
    problem = themed()
    problem["theme"][place] = value
    assert theme_of(problem) is None


def test_edited_evaluation_is_ignored() -> None:
    """
    手で書き換えた評価を, 元の評価として読まないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = themed()
    problem["theme"]["evaluation"]["data"]["source"] = "/data/other.csv"
    assert theme_of(problem) is None
    assert theme_of({"name": "写しの無い問題"}) is None
    assert theme_of(None) is None
