"""
できていない評価がある実験を, 残りの評価だけで「上回りました」と判定しない
ことのテスト
"""

import itertools
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import pytest

from ml_quest.evaluation_names import EVALUATION_TITLES
from ml_quest.verdict import (
    MISSING_CURRENT, MISSING_EVALUATION, MISSING_TITLE, MISSING_UNCLEAR,
    Evaluation, verdict_of
)
from ml_quest.verdict_files import read_verdict

from test_verdict_files import CONSTANT_ROWS, CURRENT_ROW, write_evaluation

# 学習のスクリプトが書く, できていない評価の行
ADVICE = "学習し直す前に、エラーの内容を train.log で確かめてください。"
CURRENT_FAILED = {"name": MISSING_CURRENT, "next": ADVICE,
                  "reason": "FileNotFoundError: 'plan.csv'"}
RIVAL_FAILED = {"name": EVALUATION_TITLES["trivial"], "next": ADVICE,
                "reason": "ValueError: 形が違います"}

# 今のやり方と比べられなかったことの評価 (順に, 評価の途中のエラー, 値が
# データに無い, 問いに答えていない)
STOPPED = {"name": "計画の値", "question": "",
           "reason": "比べる途中でエラーが出ました。", "next": ADVICE}
UNTESTED: dict[str, Optional[dict[str, Any]]] = {
    "none": None, "stopped": STOPPED,
    "unread": {**STOPPED, "reason": "計画の値が入っていません。",
               "next": "データを直してください。"},
    "question": {"name": "", "question": "今のやり方は?", "reason": "",
                 "next": ""},
}


def metric_rows(level: str) -> list[dict[str, Any]]:
    """
    正解の列ごとに MAE で比べた行を作る関数 (1 列目は上回り, 2 列目は level)

    Parameters
    ----------
    level: str
        2 列目の判定 (good, unclear, bad)

    Returns
    ----------
    rows: list[dict[str, Any]]
        trivial_<分割> の行
    """
    means = {"good": -5.0, "unclear": 0.0, "bad": 5.0}
    rows = [{
        **CONSTANT_ROWS[level][0], "metric": None
    }] + [{
        "rows": 120, "better_rows": None, "worse_rows": None,
        "trivial_answer": None, "trivial_kind": "constant",
        "trivial_name": "常に平均値 (7.5) を返すモデル",
        "metric": "mae", "metric_name": "MAE", "column": column,
        "value": 10.0 + mean, "trivial_value": 10.0, "diff_mean": mean,
        "diff_sd": 3.0,
    } for column, mean in (("sales", -5.0), ("customers", means[level]))]

    return rows


def decision_rows(level: str) -> list[dict[str, Any]]:
    """
    損の差の表の行を作る関数

    Parameters
    ----------
    level: str
        判定 (good, unclear, bad)

    Returns
    ----------
    rows: list[dict[str, Any]]
        decision_<分割> の行
    """
    mean = {"good": -3.0, "unclear": 0.0, "bad": 3.0}[level]
    rows = [{
        "rows": 120, "value": 455.0 + 120 * mean, "trivial_value": 455.0,
        "diff_mean": mean, "diff_sd": 4.0, "better": "lower",
        "trivial_answer": 9.0, "trivial_kind": "constant",
        "trivial_name": "常に学習用データの 75% 分位点 (9) を答える場合",
    }]

    return rows


def table(
    name: str, rows: list[dict[str, Any]], **changes: Any
) -> Evaluation:
    """
    テスト用の分割の評価を作る関数

    Parameters
    ----------
    name: str
        評価の名前
    rows: list[dict[str, Any]]
        表の行
    changes: Any
        評価の他の項目

    Returns
    ----------
    made: Evaluation
        表の評価
    """
    made = replace(Evaluation(
        name=name, split="test", kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0]) if rows else []
    ), **changes)

    return made


def difference(level: str) -> Evaluation:
    """
    今のやり方との差の表を作る関数

    Parameters
    ----------
    level: str
        good (モデルの MAE の方が小さい) か bad

    Returns
    ----------
    made: Evaluation
        baseline_test の評価
    """
    value = {"good": 3.0, "bad": 30.0}[level]
    lower = {name: "lower" for name in ("mae", "mae_baseline", "mae_diff")}
    made = table("baseline_test", [{
        "rows": 120, "mae": value, "mae_baseline": 10.0,
        "mae_diff": value - 10.0
    }], better=lower, baseline="計画の値")

    return made


def greens(value: Any) -> list[str]:
    """
    判定の辞書から, 緑 (good) の所を全て集める関数

    Parameters
    ----------
    value: Any
        Verdict.to_dict の辞書か, その中の値

    Returns
    ----------
    found: list[str]
        緑の項目の名前 (列ごとの結果と指標の判定の中も見る)
    """
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            found += [key] if key == "level" and item == "good" else (
                greens(item)
            )
    elif isinstance(value, (list, tuple)):
        for item in value:
            found += greens(item)

    return found


# 判定の表, 損の差の表, 今のやり方との差の表の, 出来ているものの全ての組
TRIVIALS: dict[str, Optional[list[dict[str, Any]]]] = {
    "none": None, "broken": [{"rows": "120"}], "empty": [],
    **CONSTANT_ROWS,
    "current": CONSTANT_ROWS["good"] + [CURRENT_ROW],
    **{f"columns_{level}": metric_rows(level) for level in CONSTANT_ROWS},
}
DECISIONS: dict[str, Optional[list[dict[str, Any]]]] = {
    "none": None, "broken": [{"rows": "120"}],
    **{level: decision_rows(level) for level in CONSTANT_ROWS},
}
RECORDS: dict[str, list[Any]] = {
    "current": [CURRENT_FAILED], "rival": [RIVAL_FAILED],
    "both": [CURRENT_FAILED, RIVAL_FAILED], "empty": [],
    "broken": [{"name": 3}, "形の違う行"],
}


@pytest.mark.parametrize("record", list(RECORDS))
def test_never_better(record: str) -> None:
    """
    どの評価が出来ていても, できていない評価の記録があれば, 判定のどこにも
    緑が無く, 赤は赤のままで, 欠けていることが文から分かることを確かめる
    関数

    Parameters
    ----------
    record: str
        できていない評価の記録の種類

    Returns
    ----------
    None
    """
    failed = table(MISSING_EVALUATION, RECORDS[record])
    whole = 0
    for trivial, decision, current, untested in itertools.product(
        TRIVIALS, DECISIONS, ("none", "good", "bad"), UNTESTED
    ):
        row = UNTESTED[untested]
        found = [
            table(name, rows) for name, rows in (
                ("trivial_test", TRIVIALS[trivial]),
                ("decision_test", DECISIONS[decision]),
                ("current_untested", [row] if row else None),
            ) if rows is not None
        ] + ([difference(current)] if current != "none" else [])
        before = verdict_of(found)
        whole += before.level == "good"
        after = verdict_of([*found, failed])
        case = (trivial, decision, current, untested)
        assert after.level == (
            "bad" if before.level == "bad" else "unclear"
        ), case
        assert not greens(after.to_dict()), case
        assert after.text and after.reason is None, case

        # 緑か灰から下げたときは, 見出しと偶然の見込みにも残さない
        if before.level in ("good", "unknown"):
            assert after.title == MISSING_TITLE, case
            assert after.chance is None and after.p_value is None, case
        elif before.level == "bad":
            assert after.title == before.title, case

        # 何ができていないかは 1 度だけ言う (今のやり方と比べていないことを
        # 言っていれば, 今のやり方との比較とは言わない)
        told = row is not None and row["next"] and row["reason"] in after.text
        for name in (MISSING_CURRENT, RIVAL_FAILED["name"]):
            listed = any(isinstance(item, dict) and item["name"] == name
                         for item in RECORDS[record])
            wanted = listed and not (told and name == MISSING_CURRENT)
            assert after.text.count(f"「{name}」") == wanted, case
        if record in ("empty", "broken"):
            assert "できていないものがあります。" in after.text, case
        assert after.text.count(ADVICE) <= 1, case
    assert whole > 50


def test_missing_texts() -> None:
    """
    できていない評価があるときの判定の文を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    good = table("trivial_test", CONSTANT_ROWS["good"])
    stopped = table("current_untested", [STOPPED])
    both = table(MISSING_EVALUATION, [CURRENT_FAILED, RIVAL_FAILED])

    # 判定の表も差の表も無い
    verdict = verdict_of([both])
    assert (verdict.level, verdict.title) == ("unclear", MISSING_TITLE)
    assert verdict.text == (
        "学習の後の評価のうち、「今のやり方との比較」と「比べる相手との"
        "比較」ができていません。" + MISSING_UNCLEAR + ADVICE
    )

    # 今のやり方との比較だけができていない (比べていないことは 1 度だけ)
    verdict = verdict_of([
        good, stopped, table(MISSING_EVALUATION, [CURRENT_FAILED])
    ])
    assert (verdict.level, verdict.title) == ("unclear", MISSING_TITLE)
    assert verdict.text is not None and verdict.text.endswith(
        "問題の設定で答えた比べる相手「計画の値」とは比べていません。"
        "比べる途中でエラーが出ました。" + ADVICE
        + "比べるまでは、今のやり方より良いとは言えません。"
    )
    assert "学習の後の評価のうち" not in verdict.text

    # 今のやり方との差の表だけで負けていれば, 赤のまま
    verdict = verdict_of([
        difference("bad"), table(MISSING_EVALUATION, [RIVAL_FAILED])
    ])
    assert (verdict.level, verdict.title) == (
        "bad", "比べる相手を下回りました"
    )
    assert verdict.text is not None and verdict.text.endswith(
        "学習の後の評価のうち、「比べる相手との比較」ができていません。"
        + ADVICE
    )


@pytest.mark.parametrize("tables", [
    {"trivial_test": CONSTANT_ROWS["good"]},
    {"trivial_valid": CONSTANT_ROWS["good"]},
    {"decision_test": decision_rows("good")},
    {"baseline_test": difference("good").rows}, {},
], ids=["trivial", "valid", "decision", "baseline", "none"])
@pytest.mark.parametrize("broken", [
    "", "{", "[]", '{"name": "failed_evaluations"}',
    '{"name": "別の名前", "columns": [], "rows": []}', "link", "case",
])
def test_unreadable_record(
    tmp_path: Path, tables: dict[str, list[dict[str, Any]]], broken: str
) -> None:
    """
    できていない評価の記録があるのに読めない実験も, 緑にしないことを確かめる
    関数 (読めないことを, 評価がそろっている印にしないため)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    tables: dict[str, list[dict[str, Any]]]
        出来ている評価の名前から行
    broken: str
        記録のファイルの中身 (link は別のファイルへのリンク, case は
        大文字の混ざった名前のファイル)

    Returns
    ----------
    None
    """
    for name, rows in tables.items():
        path = write_evaluation(tmp_path, name, rows,
                                name.rpartition("_")[2])
        if name == "baseline_test":
            data = json.loads(path.read_text(encoding="utf-8"))
            data["better"] = difference("good").better
            path.write_text(json.dumps(data), encoding="utf-8")
    if tables:
        assert read_verdict(tmp_path).level == "good"
    folder = tmp_path / "evaluations"
    folder.mkdir(exist_ok=True)
    record = folder / f"{MISSING_EVALUATION}.json"
    if broken == "link":
        outside = write_evaluation(tmp_path / "other", MISSING_EVALUATION,
                                   [RIVAL_FAILED])
        os.symlink(outside, record)
    elif broken == "case":
        (folder / "Failed_Evaluations.json").write_text("{")
    else:
        record.write_text(broken, encoding="utf-8")
    verdict = read_verdict(tmp_path)
    assert (verdict.level, verdict.title) == ("unclear", MISSING_TITLE)
    assert not greens(verdict.to_dict())
    assert "できていないものがあります。" in (verdict.text or "")


def test_record_read_with_differences(tmp_path: Path) -> None:
    """
    判定の表が無い実験でも, 行が 2 つ以上の記録と今のやり方との差の表の両方を
    読むことと, 一時ファイルとディレクトリは記録とみなさないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for level, wanted in (("bad", "bad"), ("good", "unclear")):
        run = tmp_path / level
        path = write_evaluation(run, "baseline_test",
                                difference(level).rows)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["better"] = difference(level).better
        path.write_text(json.dumps(data), encoding="utf-8")
        folder = run / "evaluations"
        (folder / f".{MISSING_EVALUATION}.json").write_text("{")
        assert read_verdict(run).level == level
        write_evaluation(run, MISSING_EVALUATION,
                         [RIVAL_FAILED, {**RIVAL_FAILED, "name": "他"}])
        verdict = read_verdict(run)
        assert verdict.level == wanted
        assert "「比べる相手との比較」と「他」ができていません。" in (
            verdict.text or ""
        )
