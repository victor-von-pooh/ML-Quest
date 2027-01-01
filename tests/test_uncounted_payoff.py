"""
問題の設定で答えた損得で数えられなかった実験を, 指標で勝っただけで「上回り
ました」と判定せず, 理由と直し方を伝えることのテスト
"""

import copy
import itertools
import json
import shutil
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
import yaml

from ml_quest import (
    EXAMPLES, answer, attach_data, example_problem, make_project,
    recipe_from, record_project, upgrade_problem
)
from ml_quest.problem import set_value
from ml_quest.skeleton import (
    UNCOUNTABLE, answers_payoff, skeleton_type, uncountable_reason
)
from ml_quest.verdict import (
    SILENT_COUNT_ADVICE, SILENT_UNCOUNTED, UNCOUNTABLE_NOTE,
    UNCOUNTED_NOTE, UNCOUNTED_SAME, UNCOUNTED_TITLE, UNCOUNTED_UNCLEAR,
    UNTESTED_UNCLEAR, verdict_of
)
from ml_quest.verdict_files import note_silent_current, read_verdict

from test_assembly import load_script
from test_failed_evaluations import (
    AMOUNT, ROWS, run_script, tables_of, write_members
)
from test_missing_evaluations import (
    CURRENT_FAILED, TRIVIALS, UNTESTED, greens, table
)
from test_trivial_skeleton import TRAINING
from test_verdict_files import (
    CONSTANT_ROWS, SILENT_ADVICE, current_problem
)

# 学習のスクリプトが書く, 数えられなかった理由の行
REASON = "まとめる行の中で「loss」の値が違います。"
ADVICE = "集計する列に「loss」を足してください。"
UNCOUNTED_ROW = {"rows": 120, "reason": REASON, "next": ADVICE}


def test_never_better_without_payoff() -> None:
    """
    数えられなかった理由があれば, 指標の判定がどうであっても, 緑がどこにも
    無く, 赤は赤のままで, 理由と直し方が文に 1 度ずつ入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    whole = 0
    for trivial, untested, failed in itertools.product(
        TRIVIALS, UNTESTED, (False, True)
    ):
        row = UNTESTED[untested]
        given = [
            table(name, rows) for name, rows in (
                ("trivial_test", TRIVIALS[trivial]),
                ("current_untested", [row] if row else None),
                ("failed_evaluations", [CURRENT_FAILED] if failed else None),
            ) if rows is not None
        ]
        before = verdict_of(given)
        whole += before.level == "good"
        after = verdict_of([*given, table("decision_test", [UNCOUNTED_ROW])])
        case = (trivial, untested, failed)
        told = after.text or after.reason or ""
        assert not greens(after.to_dict()), case
        assert (after.level == "bad") == (before.level == "bad"), case
        assert told.count(REASON) == told.count(ADVICE) == 1, case
        if before.level == "good":
            assert after.level == "unclear", case
            assert after.title == UNCOUNTED_TITLE, case
            assert after.chance is None and after.p_value is None, case
            assert UNCOUNTED_UNCLEAR in told, case
        elif before.level == "bad":
            assert after.title == before.title, case
            assert UNCOUNTED_UNCLEAR not in told, case
        elif UNTESTED_UNCLEAR in told and not failed:
            assert after.title == UNCOUNTED_TITLE, case
    assert whole > 5


def test_uncounted_texts() -> None:
    """
    判定の文の並びと, 今のやり方と比べていない理由が同じときに理由を繰り返さ
    ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = table("trivial_test", CONSTANT_ROWS["good"])
    plain = verdict_of([rows]).text or ""
    count = table("decision_test", [UNCOUNTED_ROW])
    assert verdict_of([rows, count]).text == (
        f"{plain}{UNCOUNTED_NOTE}{REASON}{ADVICE}{UNCOUNTED_UNCLEAR}"
    )
    same = {"name": "", "question": "", "reason": REASON, "next": ADVICE}
    text = verdict_of(
        [rows, count, table("current_untested", [same])]
    ).text or ""
    assert text.endswith(f"{UNTESTED_UNCLEAR}{UNCOUNTED_SAME}")
    assert text.count(REASON) == text.count(ADVICE) == 1

    # 指標の判定が無ければ, 理由と次にすることだけの灰
    alone = verdict_of([count])
    assert (alone.level, alone.reason) == ("unknown", f"{REASON}{ADVICE}")

    # 次にすることの無い理由だけの行 (前の学習のスクリプトと, 値段と発注の
    # テンプレート) は灰のまま
    old = verdict_of([rows, table("decision_test", [
        {"rows": 120, "reason": REASON}
    ])])
    assert (old.level, old.reason) == ("unknown", REASON)


def payoff_problem(
    root: Optional[Path], answers: dict[str, Any],
    change: Optional[Callable[[Any], Any]] = None
) -> dict:
    """
    解約の見本から, 損得を答えた問題の設定を作る関数

    Parameters
    ----------
    root: Optional[Path]
        会員の表とコピーを置く場所 (None ならデータを入れない)
    answers: dict[str, Any]
        見本から変える答え
    change: Optional[Callable[[Any], Any]] = None
        会員の表の変え方

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = example_problem("解約の引き止め")
    if root is not None:
        path = write_members(root)
        if change is not None:
            import pandas as pd
            change(pd.read_csv(path)).to_csv(path, index=False)
        problem = attach_data(problem, str(path),
                              copy_to=str(root / "copies"))
        problem = answer(problem, "information.known", ["signal", "months"])
    problem = answer(problem, "action.current", None)
    for key, value in answers.items():
        problem = answer(problem, key, value)

    return problem


# 損得の答え方ごとの, 意思決定と課題の答え
CLASS = {"ml.parts.0.evaluation.metric": "accuracy"}
TRIAGE = {"type": "triage", "miss_cost": 500, "false_alarm_cost": 200}
SELECT = {"type": "select", "value": "loss", "effect": 0.5, "cost": 20}
QUANTITY = {"type": "quantity", "under_cost": 3, "over_cost": 1}
NAMED = {**CLASS, "action.decision": {**TRIAGE, "miss_cost": "loss"}}
COUNTABLE = {
    "数の振り分け": {**CLASS, "action.decision": TRIAGE},
    "列の振り分け": NAMED,
    "列の選択": {**CLASS, "action.decision": SELECT},
    "数の量": {**AMOUNT, "action.decision": QUANTITY},
    "列の量": {**AMOUNT, "action.decision": {**QUANTITY,
                                          "under_cost": "loss"}},
    "今ある量が列": {**AMOUNT, "action.decision": {**QUANTITY,
                                             "stock": "loss"}},
}
UNCOUNTED = {
    "確率の差": ("uplift", {**CLASS, "action.decision": {
        **SELECT, "effect_kind": "uplift", "effect_goal": "reduce"
    }}),
    "文から学ぶ": ("content", NAMED),
}


def written_problem(answers: dict[str, Any]) -> dict:
    """
    データを読まずに, データの場所の文字だけを入れた問題の設定を作る関数 (判定
    は問題の設定に書いた値だけを見るので, ML-EDA の無い環境でも確かめられる)

    Parameters
    ----------
    answers: dict[str, Any]
        見本から変える答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = example_problem("解約の引き止め")
    for key, value in {**answers, "action.current": None,
                       "data.source": "data/data.csv"}.items():
        set_value(problem, key, copy.deepcopy(value))

    return problem


@pytest.mark.parametrize("form", [*COUNTABLE, *UNCOUNTED, "決めない"])
def test_silent_payoff(form: str) -> None:
    """
    損得を答えたのに損の差の表も理由も無い実験は, 今の学習のスクリプトなら
    数える課題だけを黄にして学習し直すように伝え, まだ数えられない課題は色と
    見出しを変えずに文だけを足すことを確かめる関数

    Parameters
    ----------
    form: str
        損得の答え方 (COUNTABLE か UNCOUNTED の名前か, 意思決定しない)

    Returns
    ----------
    None
    """
    kind, answers = UNCOUNTED.get(form, (None, COUNTABLE.get(
        form, {**CLASS, "action.decision": {"type": "none"}}
    )))
    problem = written_problem(answers)
    if kind == "content":
        set_value(problem, "data.options", {"text_column": "called"})
    assert answers_payoff(problem) == (form in COUNTABLE)
    assert uncountable_reason(problem) == UNCOUNTABLE.get(str(kind))

    for level, rows in CONSTANT_ROWS.items():
        given = [table("trivial_test", rows)]
        before = verdict_of(given)
        after = verdict_of(note_silent_current(given, problem))
        assert len(given) == 1
        if form in COUNTABLE:
            assert after.level == ("unclear" if level == "good" else level)
            assert f"{SILENT_UNCOUNTED}{SILENT_COUNT_ADVICE}" in (
                after.text or ""
            )
        elif kind is not None:
            assert (after.level, after.title) == (level, before.title)
            assert after.text == (
                f"{before.text}{UNCOUNTABLE_NOTE}{UNCOUNTABLE[kind]}"
            )
            assert after.p_value == before.p_value
        else:
            assert after == before

        # 損の差の表があれば足さない. 数える途中のエラーの記録があれば, 数えた
        # か分からないとは言わない
        counted = [*given, table("decision_test", [UNCOUNTED_ROW])]
        assert note_silent_current(counted, problem) == counted
        failed = [*given, table("failed_evaluations", [CURRENT_FAILED])]
        assert SILENT_UNCOUNTED not in (
            verdict_of(note_silent_current(failed, problem)).text or ""
        )


def test_uncounted_row_is_not_current() -> None:
    """
    損得で数えられなかった理由だけの行を, 今のやり方と比べた行とみなさず,
    比べた記録が無いことも伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    given = [table("trivial_test", CONSTANT_ROWS["good"]),
             table("decision_test", [UNCOUNTED_ROW])]
    verdict = verdict_of(note_silent_current(given, current_problem()))
    assert (verdict.level, verdict.title) == ("unclear", UNCOUNTED_TITLE)
    assert SILENT_ADVICE in (verdict.text or "")
    assert f"{REASON}{ADVICE}" in (verdict.text or "")


def test_other_forms_are_not_told() -> None:
    """
    損得を聞かない課題 (部品を組み合わせて書き出す課題など) と, 自分のテンプレートで
    数える課題は, 前に答えた損得が残っていても何も足さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    given = [table("trivial_test", CONSTANT_ROWS["good"])]
    told = 0
    for name in EXAMPLES:
        problem = upgrade_problem(example_problem(name))
        for kind in ("column", "sequence", "audio", "array"):
            changed = copy.deepcopy(problem)
            changed["action"]["decision"] = {**QUANTITY, "stock": "loss"}
            if changed["ml"].get("parts"):
                changed["ml"]["parts"][0]["target"]["kind"] = kind
            counted = skeleton_type(changed) == "column" and kind == "column"
            noted = note_silent_current(given, changed)
            if not counted:
                assert noted == given, (name, kind)
            told += noted != given
    assert told


def exported(
    root: Path, answers: dict[str, Any],
    change: Optional[Callable[[Any], Any]] = None,
    shape: Optional[dict[str, Any]] = None, attached: bool = True
) -> tuple[Any, Path]:
    """
    学習のプロジェクトとデータセットとモデルの定義を書き出し, 学習の
    スクリプトを読む関数

    Parameters
    ----------
    root: Path
        書き出す場所
    answers: dict[str, Any]
        見本から変える答え
    change: Optional[Callable[[Any], Any]] = None
        会員の表の変え方
    shape: Optional[dict[str, Any]] = None
        データセットを書き出すときの, 表を整える手順
    attached: bool = True
        問題の設定にデータを入れたまま書き出すか (偽なら, 答えた後にデータの
        場所が空になった問題)

    Returns
    ----------
    found: tuple[Any, Path]
        train.py のモジュールと, プロジェクトの場所
    """
    for name in (*TRAINING, "ml_eda"):
        pytest.importorskip(name)
    import ml_eda
    filled = payoff_problem(root, answers, change)
    problem = copy.deepcopy(filled)
    if not attached:
        set_value(problem, "data.source", None)
    project = root / "project"
    make_project(problem, project, accept_errors=True)

    # 学習に使う列と目的変数だけのデータセット
    start = recipe_from(filled)
    recipe, load = start["recipe"], start["load"]
    data = ml_eda.load_data(load["path"], loader=load["loader"],
                            **(load["options"] or {}))
    used = {"signal", "months",
            filled["ml"]["parts"][0]["target"]["column"]}
    recipe["steps"] = ([shape] if shape else []) + [{
        "op": "drop_columns",
        "columns": [name for name in data.frame if name not in used]
    }]
    recipe["split"] = {"method": "random", "seed": 0, "valid": 0.2,
                       "test": 0.2}
    places = record_project(problem, project)["project"]
    ml_eda.export_dataset(data, recipe, Path(places["dataset"]))
    outputs = ml_eda.model_inputs(Path(places["dataset"]))["outputs"]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": [2, 2]}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": 2,
                                      "out_features": outputs}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    found = (load_script(project, "uncounted_payoff"), project)

    return found


def aggregated(columns: list[str], *extra: str) -> dict[str, Any]:
    """
    会員ごとに行をまとめる手順を作る関数

    Parameters
    ----------
    columns: list[str]
        足し合わせる列
    extra: str
        会員の列のほかに, まとめる列

    Returns
    ----------
    step: dict[str, Any]
        レシピの手順
    """
    step = {"op": "aggregate_rows", "how": "sum", "columns": columns,
            "by": ["member_id", "signal", "months", "churned", *extra]}

    return step


def twice(gap: int) -> Callable[[Any], Any]:
    """
    会員ごとに 2 日分の行がある表にする関数を返す関数

    Parameters
    ----------
    gap: int
        2 日目の損に足す値 (0 ならどちらの日も同じ損)

    Returns
    ----------
    change: Callable[[Any], Any]
        会員の表の変え方
    """
    def change(frame: Any) -> Any:
        import pandas as pd
        second = frame.assign(visits=2, loss=frame["loss"] + gap)
        return pd.concat([frame.assign(visits=1), second],
                         ignore_index=True)

    return change


# 損得で数えられない形ごとの, 答え, 会員の表の変え方, 表を整える手順,
# 問題の設定にデータを入れるか, 理由と次にすることに入る言葉
BLOCKED: dict[str, tuple[Any, ...]] = {
    "空の列": (NAMED, lambda frame: frame.assign(loss=None), None, True,
             "使える値が入っていません", "「loss」に 0 以上の数を入れて"),
    "負の列": (NAMED, lambda frame: frame.assign(loss=-1), None, True,
             "使える値が入っていません", "「loss」に 0 以上の数を入れて"),
    "空の割合": (
        {**CLASS, "action.decision": {**SELECT, "effect": "share"}},
        lambda frame: frame.assign(share=30), None, True,
        "使える値が入っていません",
        "「loss」に 0 以上の数、「share」に 0 から 1 の数を入れて"
    ),
    "集計": (NAMED, twice(100), aggregated(["visits"]), True,
           "まとめる行の中で値が違います", "集計する列に「loss」を足して"),
    "直すところが残る": (
        {**CLASS, "action.decision": {**TRIAGE, "miss_cost": 0,
                                      "false_alarm_cost": 0}},
        None, None, True, "直すところを残したまま", "答えを直して"
    ),
    "量の直すところが残る": (
        {**AMOUNT, "action.decision": {**QUANTITY, "under_cost": 0,
                                       "over_cost": 0}},
        None, None, True, "直すところを残したまま", "答えを直して"
    ),
    "量の空の列": (
        COUNTABLE["列の量"], lambda frame: frame.assign(loss=None), None,
        True, "どの行でも、損得の列に使える値が", "「loss」に 0 以上の数を入れて"
    ),
    "今ある量の空の列": (
        COUNTABLE["今ある量が列"], lambda frame: frame.assign(loss=-1), None,
        True, "どの行でも、今ある量の列に使える値が",
        "「loss」に 0 以上の数を入れて"
    ),
    "データの無い量の列": (
        COUNTABLE["列の量"], None, None, False,
        "損得を列の名前で書いていますが", "データを入れて"
    ),
    "データの無い列": (
        {"information.known": ["signal", "months", "loss"], **NAMED},
        None, None, False, "元のデータが入っていません", "データを入れて"
    ),
}


def test_blocked_forms(tmp_path: Path, monkeypatch: Any) -> None:
    """
    答えやデータを直せば損得で数えられる形では, 学習のスクリプトが終了コード
    0 で終わり, 数えられなかった理由と直し方を残して, 指標で勝っていても
    「上回りました」と判定しないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具

    Returns
    ----------
    None
    """
    for number, (form, case) in enumerate(BLOCKED.items()):
        answers, change, shape, attached, reason, advice = case
        root = tmp_path / str(number)
        root.mkdir()
        module, project = exported(root, answers, change, shape, attached)
        code, run = run_script(module, project, monkeypatch)
        found = tables_of(run)
        assert code == 0 and "failed_evaluations" not in found, form
        assert (run / "inference" / "inference.yaml").is_file(), form
        row, = json.loads((run / "evaluations" / "decision_test.json")
                          .read_text(encoding="utf-8"))["rows"]
        assert set(row) == {"rows", "reason", "next"}, form
        assert reason in row["reason"] and advice in row["next"], form
        log = (run / "train.log").read_text(encoding="utf-8")
        assert f"{row['reason']}{row['next']}" in log, form

        # 指標だけなら緑になる
        verdict = read_verdict(run)
        assert (verdict.level, verdict.title) == (
            "unclear", UNCOUNTED_TITLE
        ), form
        assert f"{UNCOUNTED_NOTE}{row['reason']}{row['next']}" in (
            verdict.text or ""
        ), form
        shutil.rmtree(root)


@pytest.mark.parametrize("decision", [
    TRIAGE, {**TRIAGE, "miss_cost": "loss"}
], ids=["数", "列"])
def test_three_classes(
    tmp_path: Path, monkeypatch: Any, decision: dict[str, Any]
) -> None:
    """
    問題の設定に元のデータが無く, データセットが 3 つのクラスに分かれて
    いるときは, 推論パッケージを作る所で止まる前に, 数えられなかった理由を
    残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    decision: dict[str, Any]
        損得を数か列の名前で書いた意思決定

    Returns
    ----------
    None
    """
    module, project = exported(
        tmp_path, {**CLASS, "action.decision": decision},
        lambda frame: frame.assign(churned=[
            "maybe" if number % 7 == 0 else value
            for number, value in enumerate(frame["churned"])
        ]), attached=False
    )
    with pytest.raises(ValueError, match="2 クラスの分類"):
        run_script(module, project, monkeypatch)
    log, = (project / "outputs").glob("*/*/*/train.log")
    verdict = read_verdict(log.parent)
    assert not greens(verdict.to_dict())
    told = f"{verdict.text}{verdict.reason}"
    if isinstance(decision["miss_cost"], str):
        assert "元のデータが入っていません" in told
    else:
        assert "ほかの 1 つのクラスだけに分かれるデータセットでは" in told
        assert "2 つのクラスになるように" in told


def test_advice_counts_payoff(tmp_path: Path, monkeypatch: Any) -> None:
    """
    集計する列に損得の列を足すか, まとめる行の損得が同じか, まとめる列に損得の
    列があれば, まとめた行の損得で数え, 相手の損が元のデータから数え直した値と
    同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具

    Returns
    ----------
    None
    """
    pd = pytest.importorskip("pandas")
    pytest.importorskip("ml_eda")
    from ml_eda import load_dataset
    keys = ["signal", "months", "churned"]
    cases = {
        "足す": (twice(100), aggregated(["visits", "loss"]), "sum"),
        "同じ値": (twice(0), aggregated(["visits"]), "first"),
        "まとめる列": (twice(100), aggregated(["visits"], "loss"), None),
    }
    for number, (form, (change, shape, how)) in enumerate(cases.items()):
        root = tmp_path / str(number)
        root.mkdir()
        module, project = exported(root, NAMED, change, shape)
        code, run = run_script(module, project, monkeypatch)
        rows = tables_of(run)["decision_test"]
        members = ROWS // 5
        assert code == 0 and read_verdict(run).measure == "decision", form
        if how is None:
            assert [row["rows"] for row in rows] == [members * 2] * 3, form
            continue

        # テスト用の会員を, 会員ごとに違う months の値で元の表から探す
        source = pd.read_csv(root / "members.csv").groupby(
            ["member_id", *keys], as_index=False
        )["loss"].agg(how)
        frame = load_dataset(project / "outputs" / "dataset").frames["test"]
        kept = source[source["months"].isin(frame["months"])]
        assert len(kept) == members, form
        assert [(row["rows"], row["trivial_value"]) for row in rows[:2]] == [
            (members, (kept["churned"] == "no").sum() * 200),
            (members, kept.loc[kept["churned"] == "yes", "loss"].sum()),
        ], form
        shutil.rmtree(root)


def test_filled_rows_have_no_payoff(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """
    記録の無い日の 0 埋めで足した行は, 前の日の損得を使わずに, 数えない行に
    入れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具

    Returns
    ----------
    None
    """
    pd = pytest.importorskip("pandas")
    pytest.importorskip("ml_eda")
    from ml_eda import load_dataset

    # 5 日に 1 日の記録を除いた表 (目的の値は前の日の値を引き継ぐ)
    def dated(frame: Any) -> Any:
        days = pd.date_range("2026-01-01", periods=len(frame))
        frame = frame.assign(day=days.astype(str), visits=1)
        return frame[(frame.index % 5 != 3)]

    module, project = exported(tmp_path, NAMED, dated, {
        "op": "fill_dates", "time": "day", "columns": ["visits"], "by": []
    })
    code, run = run_script(module, project, monkeypatch)
    rows = tables_of(run)["decision_test"]
    frame = load_dataset(project / "outputs" / "dataset").frames["test"]
    source = pd.read_csv(tmp_path / "members.csv")
    kept = int((~frame["months"].duplicated()).sum())
    assert code == 0 and len(rows) == 3
    assert all(row["split_rows"] == len(frame) for row in rows)
    assert 0 < rows[0]["rows"] < len(frame)
    assert rows[0]["rows"] <= kept and len(source) < ROWS
