"""
損得を列の名前で書いた分類で, 予測を使わずに決める場合と比べることと, その
相手と比べていない前の実験を「上回りました」と判定しないことのテスト
"""
from pathlib import Path
from typing import Any

import pytest

from ml_quest.skeleton import needs_plain_rival
from ml_quest.verdict import (
    KIND_NAMES, PLAIN_ADVICE, PLAIN_EVALUATION, PLAIN_REASON, PLAIN_TITLE,
    PLAIN_UNCLEAR, SILENT_ADVICE, verdict_of
)
from ml_quest.verdict_files import note_silent_current, read_verdict

from test_failed_evaluations import AMOUNT, ROWS, run_script, tables_of
from test_missing_evaluations import table
from test_uncounted_payoff import (
    CLASS, NAMED, SELECT, UNCOUNTED_ROW, exported, written_problem
)

# 損得を列の名前で書いた決め方 (loss と waste は行ごとに大きく違う)
FORMS = {
    "損が両方": {"type": "triage", "miss_cost": "loss",
             "false_alarm_cost": "waste"},
    "見逃しだけ": {"type": "triage", "miss_cost": "loss",
              "false_alarm_cost": 200},
    "価値": {"type": "select", "value": "loss", "effect": 0.5, "cost": 100},
    "価値と上限": {"type": "select", "value": "loss", "effect": 0.5,
              "cost": 100, "budget": 5},
}

# 損の差の表の行 (差の値と行の数の組は, モデル − 相手)
SPREAD = {"good": [[-10.0, 60], [0.0, 60]], "bad": [[10.0, 60], [0.0, 60]],
          "unclear": [[-10.0, 60], [10.0, 60]]}


def drawn(learns: bool) -> Any:
    """
    会員の表の, 行ごとの損と解約を決める関数を返す関数

    Parameters
    ----------
    learns: bool
        解約が signal で決まるか (偽なら, 他の列と関係なく決まる)

    Returns
    ----------
    change: Any
        会員の表を受け取り, 変えた表を返す関数
    """
    def change(frame: Any) -> Any:
        import numpy as np
        rng = np.random.default_rng(11)
        churned = frame["signal"] > 0
        if not learns:
            churned = rng.random(ROWS) < 0.45
        return frame.assign(
            churned=np.where(churned, "yes", "no"),
            loss=rng.choice([50.0, 900.0], ROWS),
            waste=rng.choice([40.0, 1000.0], ROWS)
        )

    return change


def row_of(kind: str, name: str, level: str) -> dict[str, Any]:
    """
    120 行で数えた損の差の表の 1 行を作る関数

    Parameters
    ----------
    kind: str
        相手の種類 (trivial_kind)
    name: str
        相手の名前
    level: str
        この相手と比べた判定

    Returns
    ----------
    row: dict[str, Any]
        損の差の表の 1 行
    """
    counts = SPREAD[level]
    mean = sum(value * count for value, count in counts) / 120
    row = {
        "rows": 120, "value": 5000.0, "trivial_value": 5000.0 - mean * 120,
        "trivial_name": name, "trivial_kind": kind, "diff_mean": mean,
        "diff_sd": 5.0, "diff_counts": counts, "better": "lower",
        "unit": "人", "where": "損得の値が分かるテスト用の",
    }

    return row


@pytest.mark.parametrize("form", list(FORMS))
def test_plain_row(tmp_path: Path, monkeypatch: Any, form: str) -> None:
    """
    予測を使わずに決める相手の損得が, どの行の確率も学習用の当たりの割合に
    して, 損得の式から決めた行動の損得と合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    form: str
        決め方の名前 (FORMS)

    Returns
    ----------
    None
    """
    pd = pytest.importorskip("pandas")
    module, project = exported(
        tmp_path, {**CLASS, "action.decision": FORMS[form]}, drawn(False)
    )
    code, run = run_script(module, project, monkeypatch)
    assert code == 0
    rows = tables_of(run)["decision_test"]
    assert [row["trivial_kind"] for row in rows] == [
        "constant", "constant", "no_prediction"
    ]

    # 会員は months の値で見分ける
    import ml_eda
    frames = ml_eda.load_dataset(project / "outputs" / "dataset").frames
    source = pd.read_csv(tmp_path / "members.csv")
    yes = source["churned"] == "yes"
    rate = yes[source["months"].isin(frames["train"]["months"])].mean()
    test = source["months"].isin(frames["test"]["months"])
    loss, waste = source["loss"], source["waste"]
    if FORMS[form]["type"] == "triage":
        alarm = waste if form == "損が両方" else waste * 0 + 200
        act = rate * loss >= (1 - rate) * alarm
        values = (loss * (yes & ~act) + alarm * (~yes & act))
    else:
        # 上限があっても, モデルと同じく上限を使わずに決める
        act = rate * loss * 0.5 > 100
        values = (loss * 0.5 * yes - 100) * act
    row = rows[-1]
    assert test.sum() == row["rows"] == len(frames["test"])
    assert 0 < act[test].sum() < test.sum()
    assert row["trivial_value"] == pytest.approx(values[test].sum())
    assert row["trivial_name"] == (
        f"予測を使わずにいつもの「yes」の割合 ({rate:.1%}) だけで決める場合"
    )


@pytest.mark.parametrize("form", list(FORMS))
@pytest.mark.parametrize("learns", [True, False])
def test_rule_alone_is_not_good(
    tmp_path: Path, monkeypatch: Any, form: str, learns: bool
) -> None:
    """
    何も学べていないモデルは, 行ごとの損得に合わせて行動を変えるだけでは緑に
    ならず, 学べたモデルは緑になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    form: str
        決め方の名前 (FORMS)
    learns: bool
        特徴量から解約を当てられる表か

    Returns
    ----------
    None
    """
    module, project = exported(
        tmp_path, {**CLASS, "action.decision": FORMS[form]}, drawn(learns)
    )
    code, run = run_script(module, project, monkeypatch)
    verdict = read_verdict(run)
    assert code == 0 and verdict.measure == "decision"
    assert (verdict.level == "good") == learns
    assert KIND_NAMES["no_prediction"] in verdict.title


@pytest.mark.parametrize("level", list(SPREAD))
def test_older_experiment(level: str) -> None:
    """
    いつも同じ行動をとる場合とだけ比べた前の実験は, 緑だけを黄にして理由と
    次にすることを伝え, 黄と赤は何も変えないことを確かめる関数

    Parameters
    ----------
    level: str
        いつも同じ行動をとる場合と比べた判定

    Returns
    ----------
    None
    """
    always = row_of("constant", "いつも連絡する場合", level)
    given = [table("decision_test", [always])]
    before = verdict_of(given)
    assert before.level == level
    after = verdict_of(note_silent_current(given, written_problem(NAMED)))
    if level != "good":
        assert after == before
        return
    assert (after.level, after.title) == ("unclear", PLAIN_TITLE)
    assert after.chance is None and after.p_value is None
    assert after.text == (
        f"{before.text}{PLAIN_REASON}{PLAIN_ADVICE}{PLAIN_UNCLEAR}"
    )


def test_older_experiment_without_current() -> None:
    """
    今のやり方と比べられなかった前の実験でも, 予測を使わずに決める場合と比べて
    いないことを見出しと文で伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    always = row_of("constant", "いつも連絡する場合", "good")
    untested = {"name": "", "question": "", "reason": "",
                "next": SILENT_ADVICE}
    given = [table("decision_test", [always]),
             table("current_untested", [untested])]
    after = verdict_of(note_silent_current(given, written_problem(NAMED)))
    assert (after.level, after.title) == ("unclear", PLAIN_TITLE)
    assert SILENT_ADVICE in after.text
    assert after.text.endswith(f"{PLAIN_REASON}{PLAIN_ADVICE}{PLAIN_UNCLEAR}")


def test_told_only_when_needed() -> None:
    """
    予測を使わずに決める相手の行がある実験, 損得を数で書いた課題, 「量を
    決める」課題, 損得で数えられなかった実験の判定は変えないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    always = row_of("constant", "いつも連絡する場合", "good")
    plain = row_of("no_prediction", "予測を使わずに決める場合", "good")
    number = {**CLASS, "action.decision": {
        "type": "triage", "miss_cost": 500, "false_alarm_cost": 200
    }}
    amount = {**AMOUNT, "action.decision": {
        "type": "quantity", "under_cost": "loss", "over_cost": 1
    }}
    trivial = row_of("constant", "常に「no」を返すモデル", "good")
    for answers, rows, needed in (
        (NAMED, [always, plain], True), (number, [always], False),
        (amount, [always], False), (NAMED, [UNCOUNTED_ROW], True),
        ({**CLASS, "action.decision": SELECT}, [always, plain], True),
    ):
        problem = written_problem(answers)
        assert needs_plain_rival(problem) == needed
        given = [table("trivial_test", [trivial]),
                 table("decision_test", rows)]
        noted = note_silent_current(given, problem)
        assert PLAIN_EVALUATION not in {item.name for item in noted}
        assert verdict_of(noted) == verdict_of(given)


def test_numbers_need_no_plain_rival() -> None:
    """
    損得が全て数なら, 予測を使わずに決めてもどの行も同じ行動になり, 今まで
    の相手 (いつも行動するかしない) と同じになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    decision = pytest.importorskip("ml_inference.decision")
    ok = np.ones(20, dtype=bool)
    seen = set()
    for rate in np.linspace(0, 1, 21):
        frame = pd.DataFrame({"p:yes": np.full(20, rate)})
        for cost in (0.0, 1.0, 40.0, 300.0):
            for decide, given in (
                (decision.decide_triage, {
                    "type": "triage", "miss_cost": 100.0,
                    "false_alarm_cost": cost
                }),
                (decision.decide_select, {
                    "type": "select", "value": 100.0, "effect": 0.5,
                    "cost": cost
                }),
            ):
                columns, _ = decide(None, frame, {**given, "positive": "yes"},
                                    ok)
                act = columns["action"].astype(bool)
                assert act.all() or not act.any()
                seen.add((given["type"], bool(act.all())))
    assert len(seen) == 4
