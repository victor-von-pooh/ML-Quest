from ml_quest import (
    TERMS_PARTICLES, answer, check, example_problem, handoff, questions
)
from test_parts import umbrella_problem

# 見本 (総菜の量を決める意思決定がある列の予測と, 意思決定しない問題)
DISHES = "総菜を作る量"
SORTING = "問い合わせの振り分け (機械学習なし)"

# 振り分ける意思決定 (傘を持たずに濡れる損と, 持って行って使わない手間)
TRIAGE = {"type": "triage", "miss_cost": 9, "false_alarm_cost": 1,
          "capacity": 10}

# 対象を選ぶ意思決定がある見本 (解約しそうな会員に連絡する)
CHURN = "解約の引き止め"

# 結論の文に使う言葉を聞く問いの識別子
TERMS_KEYS = ("action.terms.action", "action.terms.unit",
              "action.terms.loss_unit")


def terms_questions(problem: dict) -> dict:
    """
    結論の文に使う言葉の 3 つの問いを, 識別子から引ける形で返す関数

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
    found = {key: items[key] for key in TERMS_KEYS}

    return found


def test_terms_questions_apply() -> None:
    """
    意思決定のある問題だけ, 行動の言い方, 数え方, 損の単位を問い, 答えなくてよい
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
        "action": "発注する", "unit": None, "loss_unit": None}
    problem = answer(problem, "action.terms.unit", "品")
    problem = answer(problem, "action.terms.loss_unit", "円")
    assert handoff(problem)["inference"]["terms"] == {
        "action": "発注する", "unit": "品", "loss_unit": "円"}
    assert not [item for item in check(problem)
                if item["level"] == "error"]

    # 答えを消せば None
    for key in TERMS_KEYS:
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
    expected = {"action": "持っていく", "unit": "日", "loss_unit": None}
    assert handoff(problem, "傘")["inference"]["terms"] == expected
    assert handoff(problem, "天気")["inference"]["terms"] is None


def terms_findings(problem: dict) -> list[dict]:
    """
    結論の文に使う言葉の問いを指す確認だけを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (level, id, message) の並び
    """
    found = [item for item in check(problem)
             if str(item["id"]).startswith("action.terms.")]

    return found


def test_loss_unit_applies() -> None:
    """
    損の単位は, 損得の値がある意思決定の型を答えたときだけ問うことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 量を決める型は問う
    problem = example_problem(DISHES)
    assert terms_questions(problem)["action.terms.loss_unit"]["applies"]

    # 型をまだ答えていなければ, 行動の言い方は問うが損の単位は問わない
    problem = answer(problem, "action.decision", None)
    items = terms_questions(problem)
    assert items["action.terms.action"]["applies"]
    assert not items["action.terms.loss_unit"]["applies"]


def test_terms_warnings() -> None:
    """
    対象を選ぶか振り分ける意思決定で, 結論の文に使う言葉が空なら確認
    (warning) を出し, 答えれば消えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 見本は全て答えてあるので, 言葉の確認は無い
    problem = example_problem(CHURN)
    assert problem["action"]["decision"]["type"] == "select"
    assert terms_findings(problem) == []

    # 空にすると, 3 つの問いをそれぞれ指す確認 (warning) を出す
    for key in TERMS_KEYS:
        problem = answer(problem, key, "")
    found = terms_findings(problem)
    assert {item["id"] for item in found} == set(TERMS_KEYS)
    assert all(item["level"] == "warning" for item in found)

    # 振り分けるでも同じ. 空白だけの答えも空とみなす
    problem = answer(problem, "action.decision", {
        "type": "triage", "miss_cost": 10, "false_alarm_cost": 1,
        "capacity": 30})
    problem = answer(problem, "action.terms.unit", "  ")
    found = terms_findings(problem)
    assert {item["id"] for item in found} == set(TERMS_KEYS)

    # 答えれば消える (「の」から始まる言い方も助詞から書いたことになる)
    problem = answer(problem, "action.terms.action", "の要旨を読む")
    problem = answer(problem, "action.terms.unit", "本")
    problem = answer(problem, "action.terms.loss_unit", "分")
    assert terms_findings(problem) == []

    # 量を決める型は, 空でも確認 (warning) を出さない (結論が件数の文で
    # ないため)
    assert terms_findings(example_problem(DISHES)) == []


def test_terms_particle() -> None:
    """
    対象を選ぶか振り分ける意思決定で, 行動の言い方が助詞から始まらなけれ
    ば確認 (warning) を出し, 他の型では出さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 頭に書ける助詞の組. 「の要旨を読む」と書けるように「の」を含む
    assert set(TERMS_PARTICLES) == set("にをへでとの")

    # 対象を選ぶ型で, 助詞の無い言い方には確認 (warning) を出す
    problem = answer(example_problem(CHURN), "action.terms.action", "読む")
    found = terms_findings(problem)
    assert [item["id"] for item in found] == ["action.terms.action"]
    assert found[0]["level"] == "warning"
    assert "「読む」" in found[0]["message"]

    # 助詞から書けば出ない
    for text in ("を読む", "の要旨を読む", "に連絡する"):
        problem = answer(problem, "action.terms.action", text)
        assert terms_findings(problem) == []

    # 量を決める型は, 助詞の無い言い方でも空でも出さない
    for text in ("発注する", "読む", ""):
        problem = answer(example_problem(DISHES), "action.terms.action",
                         text)
        assert terms_findings(problem) == []


def test_terms_warnings_chained() -> None:
    """
    段に分けた問題でも, 最終の答えを決める段の振り分けに対して, 問題に
    1 つの言葉の問いを指す確認 (warning) を出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 確認は段の場所でなく問題の action を指し, 1 回だけ出る
    problem = answer(umbrella_problem(), "action.decision", TRIAGE)
    found = terms_findings(problem)
    assert sorted(item["id"] for item in found) == sorted(TERMS_KEYS)
    for key, text in zip(TERMS_KEYS, ("を持っていく", "日", "分")):
        problem = answer(problem, key, text)
    assert terms_findings(problem) == []
