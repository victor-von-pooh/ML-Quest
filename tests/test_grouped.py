"""
公開モデルの特徴でグループに分けた実験の, 結果を伝える文の確認
"""

import json
from pathlib import Path

import pytest

from ml_quest.verdict import Evaluation, verdict_of
from ml_quest.verdict_files import read_verdict


def table(name: str, rows: list[dict], total: int | None = None) -> Evaluation:
    """
    全ての件の表の評価を作る関数

    Parameters
    ----------
    name: str
        評価の名前
    rows: list[dict]
        表の行
    total: int | None = None
        元の表の行の数 (None なら rows の数)

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    evaluation = Evaluation(
        name, "all", "table", rows, len(rows) if total is None else total
    )

    return evaluation


def group_tables(count: int, alike: float | None) -> list[Evaluation]:
    """
    グループに分けた実験の, 2 つの評価を作る関数

    Parameters
    ----------
    count: int
        選んだグループの数
    alike: float | None
        その数で分け直したときの一致

    Returns
    ----------
    evaluations: list[Evaluation]
        グループの数ごとの値と, グループの要約
    """
    tried = [{"count": number, "silhouette": 0.3,
              "stability": alike if number == count else 0.1}
             for number in range(2, 13)]
    groups = [{"group": group, "rows": 5} for group in (*range(count), "全体")]
    evaluations = [table("group_counts", tried),
                   table("group_summary", groups)]

    return evaluations


def test_steady_groups() -> None:
    """
    分け直しても同じグループになる実験は, いくつに分かれたかを伝え, 良し悪しは決め
    ないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    verdict = verdict_of(group_tables(3, 0.934))
    assert verdict.level == "unknown" and verdict.reason is None
    assert verdict.title == "3 つのグループに分かれました"
    assert "分け直す前と後の一致は 0.93 です" in verdict.text
    assert "グループごとの中身を見て" in verdict.text


@pytest.mark.parametrize("count, shown", [(5, "5 つ"), (12, "12 個")])
def test_loose_groups(count: int, shown: str) -> None:
    """
    分け直すとグループが変わる実験は, 境目が見つからないことを注意として伝えることを
    確かめる関数

    Parameters
    ----------
    count: int
        グループの数
    shown: str
        見出しの頭に出るグループの数

    Returns
    ----------
    None
    """
    verdict = verdict_of(group_tables(count, 0.799))
    assert verdict.level == "unclear"
    assert verdict.title.startswith(f"{shown}に分けましたが")
    assert "分け直すとグループが変わります" in verdict.text


def test_groups_are_told_from_files(tmp_path: Path) -> None:
    """
    実験のフォルダだけを読む一覧の画面でも, いくつに分かれたかを伝えることを確かめる
    関数. できていない評価があれば, 見出しを残したまま注意にして名前を伝える

    Parameters
    ----------
    tmp_path: Path
        実験のディレクトリ

    Returns
    ----------
    None
    """
    failed = table("failed_evaluations", [
        {"name": "比べた結果", "reason": "止まった", "next": "やり直してください。"}
    ])
    folder = tmp_path / "evaluations"
    folder.mkdir()
    for number, tables in enumerate((group_tables(3, 0.934), [failed])):
        for found in tables:
            (folder / f"{found.name}.json").write_text(json.dumps({
                "name": found.name, "split": "all", "kind": "table",
                "columns": list(found.rows[0]), "rows": found.rows
            }, ensure_ascii=False), encoding="utf-8")
        verdict = read_verdict(tmp_path)
        assert verdict.title == "3 つのグループに分かれました"
        assert verdict.level == ("unclear" if number else "unknown")
        assert "上回った" not in verdict.text
        assert ("「比べた結果」ができていません" in verdict.text) == bool(number)


@pytest.mark.parametrize("evaluations", [
    group_tables(3, None),
    group_tables(3, 0.9)[:1],
    group_tables(3, 0.9)[1:],
    group_tables(1, 0.9),
    [group_tables(3, 0.9)[0],
     table("group_summary", [{"group": 0}, {"group": 1}, {"group": 2}], 4)],
    [table("group_counts", [{"count": 2, "stability": "高い"}]),
     group_tables(2, 0.9)[1]],
])
def test_unreadable_groups(evaluations: list[Evaluation]) -> None:
    """
    グループの数か一致を読めない実験は, 前と同じく判定できないと伝えることを確かめる
    関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        足りない値のある評価

    Returns
    ----------
    None
    """
    verdict = verdict_of(evaluations)
    assert verdict.level == "unknown" and verdict.text is None
    assert verdict.reason
