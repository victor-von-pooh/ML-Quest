import copy

import pytest
from ml_quest import (
    EXAMPLES, WITHOUT_LEARNING, add_part, check, example_problem, get_value,
    handoff, is_ready, new_problem, reduction_of, shown_reduction,
    with_reduction
)

# ユーザーが前に作った, 論文を選ぶ問題 (データは場所の名前だけ)
PAPERS = {
    "format_version": 3, "name": "論文を見分ける",
    "issue": {
        "owner": "私", "pain": "論文が多すぎて、関係する論文を見落とす。",
        "current": "題を目で追う。",
        "kpi": {"name": "関係する論文の見落としの件数", "better": "lower"}
    },
    "action": {
        "what": "新着の論文ごとに、要旨まで読むかどうか", "who": "私",
        "when": "毎週月曜の朝",
        "decision": {"type": "triage", "miss_cost": 10,
                     "false_alarm_cost": 1, "capacity": 30}
    },
    "ml": {"use": True, "parts": [{
        "role": "predict", "unit": "row", "output": "class",
        "target": {"source": "column", "kind": "column", "column": "label"},
        "method": "scratch", "what": "論文ごとに、関係するか",
        "task": "classification", "positive": "関係する",
        "evaluation": {"metric": "loss"}
    }]},
    "data": {"source": "/work/3f2a/train.csv", "origin": "/papers/train.csv",
             "loader": "csv", "text_columns": ["title", "abstract"]},
    "information": {
        "columns": ["id", "title", "abstract", "label"],
        "known": ["title", "abstract"], "forbidden": ["id"]
    },
    "verification": {"success": "見逃しがキーワードの一致より少ない。"},
}


def test_answers_become_items() -> None:
    """
    前に答えた内容が, 6 項目の文になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    before = copy.deepcopy(PAPERS)
    shown = shown_reduction(PAPERS)
    assert PAPERS == before
    texts = [entry["text"] for entry in shown.pop("assumed")]
    assert shown == {
        "solved": {"text": "関係する論文の見落としの件数が今より減る"},
        "problems": [{"kind": "文章の分類",
                      "text": "論文ごとに、関係するか"}],
        "data": {"text": "train.csv の title、abstract の列を使う。id は使わ"
                 "ない。正解は label の列"},
        "use": {"text": "新着の論文ごとに、要旨まで読むかどうか (決める人 私、"
                "決める時点 毎週月曜の朝)。意思決定: 振り分ける (当たりを見逃す"
                "損 10、外れを回す損 1、回せる件数の上限 30)"},
        "check": {"text": "見逃しがキーワードの一致より少ない"},
    }
    assert texts == ["公開されているモデルは使わず、一から学習する",
                     "最も良いモデルは loss で選ぶ"]


@pytest.mark.parametrize("name", EXAMPLES)
def test_saving_draft_changes_no_answer(name) -> None:
    """
    下書きをそのまま保存しても, 前の答えが変わらず, 書き出せる問題が書き出せな
    くならないことを確かめる関数

    Parameters
    ----------
    name: str
        例題の名前

    Returns
    ----------
    None
    """
    original = example_problem(name)
    saved = with_reduction(original, shown_reduction(original))
    assert {**saved, "reduction": None} == {**original, "reduction": None}
    assert shown_reduction(saved) == reduction_of(saved) == (
        shown_reduction(original))
    assert all(item["level"] != "error" for item in check(saved))
    if get_value(original, "ml.use") is not False:
        assert handoff(saved) == handoff(original)


@pytest.mark.parametrize("kind", ["build", "learn"])
def test_unasked_item_does_not_stop_export(kind) -> None:
    """
    決めることを聞かない課題 (作る, 知る) は, 下書きを保存しても書き出せるまま
    であることを確かめる関数

    Parameters
    ----------
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    original = example_problem("図形の写真の仕分け (自前の学習)")
    original["issue"] = {"kind": kind, "pain": "写真を見分けるモデルが無い。"}
    del original["action"]
    assert is_ready(original)
    saved = with_reduction(original, shown_reduction(original))
    assert is_ready(saved)
    assert saved["reduction"]["solved"]["text"] == (
        "写真を見分けるモデルが無い")


def test_written_items_are_shown_as_written() -> None:
    """
    書いてある 6 項目は, 前の答えで上書きせずに見せることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(PAPERS, {"solved": {"text": "見落としが無い"}})
    shown = shown_reduction(problem)
    assert shown["solved"] == {"text": "見落としが無い"}
    assert "use" not in shown


def test_unanswered_items_stay_empty() -> None:
    """
    答えの無い項目は下書きに入れず, 何も答えていなければ None を返すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = new_problem("例")
    assert shown_reduction(problem) is None
    problem["issue"] = {"pain": "傘を持っていくか決められない。"}
    assert shown_reduction(problem) == {"solved": {
        "text": "次の困りごとが無くなる: 傘を持っていくか決められない"}}


def test_limits_become_open_conditions() -> None:
    """
    ガードレール指標と守る制約が, 緩めてもよいかを聞いていない守る条件になる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = example_problem("解約の引き止め")
    assert shown_reduction(problem)["solved"]["conditions"] == [
        {"text": "引き止めの連絡への苦情が 5 件 / 月を超えない"},
        {"text": "会員の情報を社外のサービスに出さない"},
    ]

    # 良い向きを答えていない指標は, 上か下かを決めずに書く
    problem["issue"]["guard"] = {"name": "満足度", "line": 80}
    assert shown_reduction(problem)["solved"]["conditions"][0] == {
        "text": "満足度が 80 より悪くならない"}


@pytest.mark.parametrize("name, better, text", [
    ("文字誤り率", "lower", "文字誤り率が今より下がる"),
    ("外した日の割合", "lower", "外した日の割合が今より下がる"),
    ("待つ時間", "lower", "待つ時間が今より減る"),
    ("テストの点数", "higher", "テストの点数が今より上がる"),
    ("売れた数", "higher", "売れた数が今より増える"),
    ("満足度", None, "満足度が良くなる"),
])
def test_change_word_fits_measure(name, better, text) -> None:
    """
    解決した状態の文で, 指標に合う言葉 (減る, 下がるなど) を使うことを確かめる
    関数

    Parameters
    ----------
    name: str
        指標の名前
    better: Optional[str]
        良い向き
    text: str
        解決した状態の文

    Returns
    ----------
    None
    """
    problem = {**new_problem("例"),
               "issue": {"kpi": {"name": name, "better": better}}}
    assert shown_reduction(problem)["solved"]["text"] == text


def test_target_is_not_listed_as_unused() -> None:
    """
    正解の列は予測の時点で分からなくても, 使わない列に並べないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = copy.deepcopy(PAPERS)
    problem["information"]["unknown"] = ["label", "abstract"]
    problem["information"]["known"] = ["title"]
    assert shown_reduction(problem)["data"]["text"] == (
        "train.csv の title の列を使う。abstract、id は使わない。正解は label "
        "の列")


@pytest.mark.parametrize("section, value", [
    ("action", {"what": "作る量", "decision": {"type": ["quantity"]}}),
    ("action", {"what": "作る量", "decision": {"type": "foo"}}),
    ("issue", {"kpi": {"name": 5, "better": "higher"}}),
    ("issue", {"guard": {"name": ["a"], "line": [1]}}),
    ("information", {"known": "title", "forbidden": 3}),
    ("ml", {"use": True, "parts": [{"role": "predict", "method": ["x"]}]}),
])
def test_broken_answers_do_not_stop_draft(section, value) -> None:
    """
    手で書いた答えの形が違っても, 例外で止まらずに残りの下書きを返すことを確か
    める関数

    Parameters
    ----------
    section: str
        答えの節
    value: dict
        形の違う答え

    Returns
    ----------
    None
    """
    shown = shown_reduction({**PAPERS, section: value})
    assert shown["check"] == {"text": "見逃しがキーワードの一致より少ない"}


def test_problem_without_learning_is_named() -> None:
    """
    機械学習を使わない問題は, その理由と一緒に見せることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    shown = shown_reduction(example_problem(
        "問い合わせの振り分け (機械学習なし)"))
    assert shown["problems"][0]["kind"] == WITHOUT_LEARNING
    assert shown["problems"][0]["text"]
    assert "assumed" not in shown


def test_chained_problem_lists_each_part() -> None:
    """
    段に分けた問題は, 何の問題かを段の順に並べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    chained = add_part(example_problem("総菜を作る量"), "前の予測")
    added = chained["ml"]["parts"][-1]
    added.update(copy.deepcopy(PAPERS["ml"]["parts"][0]), id=added["id"])
    shown = shown_reduction(chained)
    assert [entry["kind"] for entry in shown["problems"]] == [
        "時系列予測", "クラス分類"]
    saved = with_reduction(chained, shown)
    assert saved["ml"] == chained["ml"]
    assert all(item["id"] != "reduction.problems" for item in check(saved))
