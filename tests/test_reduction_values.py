import copy
from typing import Any, Optional

import pytest
from ml_quest import (
    WITHOUT_LEARNING, add_part, answer, check, example_problem, get_value,
    handoff, is_ready, new_problem, questions, reduction_of, with_reduction
)
from ml_quest.questions import PART
from ml_quest.names import METHOD_NAMES
from ml_quest.reduction_values import (
    KIND_KEYS, LATER_KEYS, WORD_KEYS, worded_keys
)

# 6 項目の文から決められず, 問いで答える値
PICKS = (
    "action.decision", "information.known", "information.unknown",
    "information.forbidden", f"{PART}.target.column", f"{PART}.time_column",
    f"{PART}.split_time_column", f"{PART}.positive", f"{PART}.series_by",
    f"{PART}.available_lag", f"{PART}.horizon", f"{PART}.horizon_mode",
    f"{PART}.group_column", f"{PART}.evaluation.metric"
)


def reduced(kinds: list[str], **others: Any) -> dict:
    """
    文を全て書いた 6 項目を返す関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び
    others: Any
        書き替える項目

    Returns
    ----------
    reduction: dict
        6 項目
    """
    reduction = {
        "solved": {"text": "無駄が減る"},
        "problems": [{"kind": kind} for kind in kinds],
        "data": {"text": "手元の表を使う"},
        "use": {"text": "担当が毎朝決める"},
        "check": {"text": "今のやり方より良い"},
        **others
    }

    return reduction


def rebuilt(original: dict, kind: str) -> dict:
    """
    例題を, 6 項目とデータと PICKS の答えだけから作り直す関数

    Parameters
    ----------
    original: dict
        例題
    kind: str
        何の問題かの名前

    Returns
    ----------
    problem: dict
        作り直した問題の設定
    """
    problem = with_reduction(new_problem("例"), reduced([kind]))
    for key in ("data", "information.columns"):
        value = get_value(original, key)
        if value is not None and key == "data":
            problem["data"] = copy.deepcopy(value)
        elif value is not None:
            problem = answer(problem, key, value)
    for key in PICKS:
        if get_value(original, key) is not None:
            problem = answer(problem, key, get_value(original, key))
    problem = with_reduction(problem, reduction_of(problem))

    return problem


def assumed_texts(problem: dict) -> list[str]:
    """
    仮に決めたことの文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    texts: list[str]
        文の並び
    """
    texts = [entry["text"] for entry in reduction_of(problem)["assumed"]]

    return texts


def errors(problem: dict) -> list[str]:
    """
    確認の error の場所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    places: list[str]
        場所の並び
    """
    places = [item["id"] for item in check(problem)
              if item["level"] == "error"]

    return places


@pytest.mark.parametrize("name, kind", [
    ("総菜を作る量", "時系列予測"),
    ("解約の引き止め", "クラス分類"),
    ("図形の写真の仕分け (自前の学習)", "画像の分類"),
])
def test_handoff_is_same_from_reduction(name, kind) -> None:
    """
    6 項目と列の名前などの答えだけから, 145 の問いに答えたときと同じ値を後の
    段階に渡すことを確かめる関数

    Parameters
    ----------
    name: str
        例題の名前
    kind: str
        何の問題かの名前

    Returns
    ----------
    None
    """
    original = example_problem(name)
    for key in ("issue.guard", "ml.constraints", "ml.gpu",
                f"{PART}.consumer", f"{PART}.evaluation.current",
                "action.current", "action.terms"):
        # 6 項目にも PICKS にも無い, 答えなくてよい問い
        if get_value(original, key) is not None:
            section, _, rest = key.rpartition(".")
            get_value(original, section).pop(rest)
    problem = rebuilt(original, kind)
    assert errors(problem) == []
    assert handoff(problem) == handoff(original)


def test_only_data_answers_are_asked() -> None:
    """
    6 項目を書くと, 必ず答える問いがデータから選ぶものだけになることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(["文章の分類"]))
    asked = [item["id"] for item in questions(problem)
             if item["required"] and item["applies"] and not item["answered"]]
    assert asked == ["information.columns", f"{PART}.target.column",
                     "information.known"]
    assert errors(problem) == asked
    assert not is_ready(problem)


def test_assumed_values_are_told() -> None:
    """
    使う人に選んでもらっていない値を仮に決めたことに出し, 値を答え直すと文も
    替わることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    written = reduced(["分類"], assumed=[{"text": "祝日は考えない"}])
    problem = with_reduction(new_problem("例"), written)
    assert assumed_texts(problem) == [
        "祝日は考えない", "公開されているモデルは使わず、一から学習する",
        "行動の損得は決めず、予測だけを出す",
        "最も良いモデルは accuracy で選ぶ"
    ]
    problem = answer(problem, f"{PART}.evaluation.metric", "loss")
    problem = answer(problem, "action.decision", {
        "type": "triage", "miss_cost": 10, "false_alarm_cost": 1,
        "capacity": 30
    })
    assert assumed_texts(problem) == [
        "祝日は考えない", "公開されているモデルは使わず、一から学習する",
        "最も良いモデルは loss で選ぶ"
    ]


def test_assumed_texts_are_not_saved() -> None:
    """
    値から作った文は, 送り返しても印を落としても保存せず, 2 つに増えないこと
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(["分類"]))
    assert "assumed" not in problem["reduction"]
    shown = reduction_of(problem)
    bare = [{"text": entry["text"]} for entry in shown["assumed"]]
    for assumed in (shown["assumed"], bare):
        again = with_reduction(problem, {**shown, "assumed": assumed})
        assert again["reduction"] == problem["reduction"]
        assert reduction_of(again) == shown
    emptied = with_reduction(problem, {})
    assert reduction_of(with_reduction(emptied, reduced(["分類"]))) == shown

    # 値が替わった後に, 前の値の文を送り返した場合
    changed = with_reduction(problem, reduced(["回帰"], assumed=bare))
    assert "assumed" not in changed["reduction"]
    assert assumed_texts(changed)[-1] == "最も良いモデルは mae で選ぶ"


@pytest.mark.parametrize("kinds", [
    ["表現学習", "異常検知"], ["画像の異常検知"], ["分類", "回帰"],
    ["ロジスティック回帰"], ["時系列の分類"], ["表現学習と分類"],
    ["動画の領域分割"], ["動画の生成"], ["物体検出"],
])
def test_unbuilt_problem_is_kept_and_told(kinds) -> None:
    """
    まだ学習のコードを作れない問題は, 似た名前の別の問題として扱わず, 作れない
    ことだけを伝えることを確かめる関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(kinds))
    assert [entry["kind"] for entry in reduction_of(problem)["problems"]
            ] == kinds
    assert errors(problem) == ["reduction.problems"]
    with pytest.raises(ValueError, match="部品がまだありません"):
        handoff(problem)


@pytest.mark.parametrize("kind, task", [
    ("分類", "classification"), ("2 クラス分類", "classification"),
    ("画像分類", "classification"), ("文章の分類", "classification"),
    ("回帰", "regression"), ("時系列の予測", "forecasting"),
])
def test_known_names_are_read(kind, task) -> None:
    """
    よく使う言い方から, 問題の種類を読むことを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    task: str
        問題の種類

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced([kind]))
    assert get_value(problem, f"{PART}.task") == task


@pytest.mark.parametrize("between", [None, {}, {"solved": {"text": "文"}}])
@pytest.mark.parametrize("start", ["new", "answered"])
def test_changing_problem_replaces_answers(start, between) -> None:
    """
    何の問題かを書き直すと, 間に 6 項目を消しても, 問いに答えてあっても, 段の
    答えが新しい問題のものに替わることを確かめる関数

    Parameters
    ----------
    start: str
        新しい問題か, 答えてある問題か
    between: Optional[dict]
        間に一度書く 6 項目 (None なら書かない)

    Returns
    ----------
    None
    """
    problem = new_problem("例") if start == "new" else example_problem(
        "解約の引き止め")
    problem = with_reduction(problem, reduced(["分類"]))
    assert get_value(problem, f"{PART}.task") == "classification"
    if between is not None:
        problem = with_reduction(problem, between)
    problem = with_reduction(problem, reduced(["回帰"]))
    assert get_value(problem, f"{PART}.task") == "regression"
    assert get_value(problem, f"{PART}.output") == "value"
    assert get_value(problem, f"{PART}.evaluation.metric") == "mae"


@pytest.mark.parametrize("name, kinds, right", [
    ("解約の引き止め", ["解約する人の分類"], "分類"),
    ("解約の引き止め", ["因果推論"], "分類"),
    ("解約の引き止め", [WITHOUT_LEARNING], "分類"),
    ("総菜を作る量", ["需要予測"], "時系列予測"),
    ("クーポンを配る相手 (効果の見積もり)", ["因果効果の推定"],
     "効果の見積もり"),
])
def test_unread_name_erases_nothing(name, kinds, right) -> None:
    """
    名前を読めないときは食い違いを伝えるだけで, 名前を直せば前と同じ値を渡せる
    ことを確かめる関数

    Parameters
    ----------
    name: str
        例題の名前
    kinds: list[str]
        読めない名前か, 機械学習を使わないこと
    right: str
        答えと合う名前

    Returns
    ----------
    None
    """
    original = example_problem(name)
    problem = with_reduction(original, reduced(kinds))
    assert problem["ml"]["parts"] == original["ml"]["parts"]
    if kinds != [WITHOUT_LEARNING]:
        # 直し方が分かる文と, 別の問題の値を見せないこと
        message = next(item["message"] for item in check(problem)
                       if item["id"] == "reduction.problems")
        assert f"何の問題かも「{right}」と書いてください" in message
        assert "assumed" not in reduction_of(problem)
    with pytest.raises(ValueError):
        handoff(problem)
    fixed = with_reduction(problem, reduced([right]))
    assert handoff(fixed) == handoff(original)


@pytest.mark.parametrize("kinds, answers, message", [
    (["分類", "回帰"], {}, "何の問題かは 2 つ (「分類 → 回帰」) ですが、前に答"
     "えた内容は 1 つ (「分類」) です"),
    (["分類"], {f"{PART}.task": "regression"}, "前に答えた内容は「回帰」のまま"
     "です"),
    (["分類"], {"ml.use": False}, "前に機械学習は使わないと答えています"),
])
def test_mismatch_message_fits_case(kinds, answers, message) -> None:
    """
    何の問題かと答えが食い違うときに, 何が合わないかを伝えることを確かめる関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び
    answers: dict
        6 項目を書いた後で答え直す値
    message: str
        伝える文の一部

    Returns
    ----------
    None
    """
    problem = with_reduction(example_problem("解約の引き止め"), reduced(kinds))
    for key, value in answers.items():
        problem = answer(problem, key, value)
    found = [item["message"] for item in check(problem)
             if item["id"] == "reduction.problems"]
    assert len(found) == 1 and message in found[0]


def test_output_of_same_problem_is_kept() -> None:
    """
    分布を出す時系列予測のように, 同じ問題で選べる出力の形は変えず, 前の問題の
    形が残ったときだけ直すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    original = answer(example_problem("総菜を作る量"), f"{PART}.output",
                      "distribution")
    problem = with_reduction(original, reduced(["時系列予測"]))
    assert problem["ml"]["parts"] == original["ml"]["parts"]

    # 分類から, 種類だけを回帰に答え直した場合
    problem = with_reduction(new_problem("例"), reduced(["分類"]))
    problem = answer(problem, f"{PART}.task", "regression")
    problem = with_reduction(problem, reduced(["回帰"]))
    assert get_value(problem, f"{PART}.output") == "value"

    # 位置を出す回帰
    problem = answer(problem, f"{PART}.output", "position")
    problem = with_reduction(problem, reduced(["回帰"]))
    assert get_value(problem, f"{PART}.output") == "position"


@pytest.mark.parametrize("role", ["own", "compose"])
def test_own_part_is_not_replaced(role) -> None:
    """
    使う人が自分で組み立てる段は, 読める名前を書いても予測の段に替えないことを
    確かめる関数

    Parameters
    ----------
    role: str
        役割

    Returns
    ----------
    None
    """
    original = answer(new_problem("例"), "ml.use", True)
    original = answer(original, f"{PART}.role", role)
    problem = with_reduction(original, reduced(["分類"]))
    assert problem["ml"]["parts"] == original["ml"]["parts"]
    assert "reduction.problems" not in errors(problem)


@pytest.mark.parametrize("key", KIND_KEYS)
def test_emptied_answer_is_told(key) -> None:
    """
    6 項目を書いた後で段の答えを空にしたら, 空のまま書き出さないことを確かめる
    関数

    Parameters
    ----------
    key: str
        空にする問い

    Returns
    ----------
    None
    """
    original = example_problem("総菜を作る量")
    problem = with_reduction(original, reduced(["時系列予測"]))
    assert errors(problem) == []
    assert errors(answer(problem, key, None))


def test_role_alone_does_not_hide_missing_answers() -> None:
    """
    作れない問題で役割だけに答えても, 残りの空の答えを隠さないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(["物体検出"]))
    problem = answer(problem, f"{PART}.role", "predict")
    found = errors(problem)
    assert {f"{PART}.output", f"{PART}.target.kind"} <= set(found)
    fixed = with_reduction(problem, reduced(["分類"]))
    assert get_value(fixed, f"{PART}.task") == "classification"


def test_rewording_keeps_answers() -> None:
    """
    前からある答えは, 6 項目を少しずつ書いても, 言い方だけを直しても変わらな
    いことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    original = example_problem("話した数字の聞き分け (学習済みの重みを元に学ぶ)")
    problem = with_reduction(original, {"solved": {"text": "文"}})
    for kind in ("音声の分類", "音の分類", "クラス分類"):
        problem = with_reduction(problem, reduced([kind]))
        assert handoff(problem) == handoff(original)
    assert METHOD_NAMES["partial"] in assumed_texts(problem)[0]


def test_other_problem_keeps_answers() -> None:
    """
    名前から段の答えを決められない問題でも, 答えが同じ問題を指していれば
    書き出せることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    original = example_problem("クーポンを配る相手 (効果の見積もり)")
    problem = with_reduction(original, reduced(["クーポンの効果の見積もり"]))
    assert errors(problem) == []
    assert handoff(problem) == handoff(original)


def test_own_training_goes_on() -> None:
    """
    学習のコードを自分で作ると答えた問題は, どんな名前でも先へ進めることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(
        ["表現学習", "クラスタリング"]))
    problem = answer(problem, f"{PART}.role", "own")
    again = with_reduction(problem, reduction_of(problem))
    assert get_value(again, f"{PART}.role") == "own"
    assert errors(again) == []


def test_problem_without_learning() -> None:
    """
    機械学習を使わない課題は, 問いに答えなくても error が無いことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced([WITHOUT_LEARNING],
                                                       data=None))
    assert get_value(problem, "ml.use") is False
    assert errors(problem) == []
    with pytest.raises(ValueError):
        handoff(problem)
    turned = answer(answer(problem, "ml.use", True), f"{PART}.role", "own")
    assert errors(turned) == ["reduction.problems"]


@pytest.mark.parametrize("item", [None, "solved", "use", "check"])
def test_answered_problem_gets_no_new_error(item: Optional[str]) -> None:
    """
    今の問いに全て答えた問題は, 6 項目を一部だけ書いても書き出せることを確か
    める関数

    Parameters
    ----------
    item: Optional[str]
        書く項目 (None なら仮に決めたことだけ)

    Returns
    ----------
    None
    """
    original = example_problem("総菜を作る量")
    value = {item: {"text": "文"}} if item else {"assumed": [{"text": "文"}]}
    problem = with_reduction(original, value)
    assert errors(problem) == []
    assert handoff(problem) == handoff(original)


def test_open_items_are_errors() -> None:
    """
    問いにも 6 項目にも答えていない所だけが error になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), {"solved": {"text": "文"}})
    assert errors(problem) == [
        "reduction.problems", "reduction.data", "reduction.use",
        "reduction.check"
    ]
    with pytest.raises(ValueError, match="何の問題として解くか"):
        handoff(problem)
    assert errors(new_problem("例"))[0].startswith("issue.")


def test_chained_problem_keeps_parts() -> None:
    """
    段が 2 つの問題では, 6 項目を書いても段の答えに触らず, 問題の名前と段の
    答えの食い違いを 1 回だけ伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    chained = add_part(example_problem("総菜を作る量"), "前の予測")
    problem = with_reduction(chained, reduced(["回帰", "分類"]))
    assert problem["ml"]["parts"] == chained["ml"]["parts"]
    found = [item for item in check(problem)
             if item["id"].startswith("reduction.")]
    assert [item["id"] for item in found] == ["reduction.problems"]
    assert "時系列予測" in found[0]["message"]


def test_every_word_key_is_question() -> None:
    """
    6 項目が代わりになる問いが, 今の問いにあることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    known = {item["id"] for item in questions(new_problem("例"))}
    assert {key for keys in WORD_KEYS.values() for key in keys} <= known
    assert set(LATER_KEYS) <= known
    assert worded_keys(new_problem("例")) == ()
