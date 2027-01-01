"""
判定の文で数える単位 (表のデータは行, ファイルは件) のテスト
"""

import json
from pathlib import Path
from typing import Any

import yaml

from ml_quest import ITEM_COLUMN_NAMES, count_unit, example_problem
from ml_quest.evaluation_names import EVALUATION_COLUMN_NAMES
from ml_quest.verdict import (
    NO_ITEMS,
    NO_ROWS,
    Evaluation,
    judge_classification,
    verdict_of,
)
from ml_quest.verdict_files import (
    problem_unit, read_verdict, run_problem
)


def trivial(rows: list[dict[str, Any]]) -> Evaluation:
    """
    テスト用の分割の判定の表を作る関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        表の行

    Returns
    ----------
    evaluation: Evaluation
        trivial_test の評価
    """
    evaluation = Evaluation(
        name="trivial_test", split="test", kind="table", rows=rows,
        total_rows=len(rows)
    )

    return evaluation


# 当たりの数で比べた分類の行と, 誤差の大小で比べた回帰の行
CLASS_ROW = {"rows": 120, "correct": 100, "trivial_correct": 40,
             "trivial_answer": "cat", "trivial_kind": "constant"}
VALUE_ROW = {"rows": 50, "better_rows": 40, "worse_rows": 10,
             "trivial_answer": 1.5, "trivial_kind": "constant"}


def test_count_unit() -> None:
    """
    入れたデータの種類から, 表は行, 画像と音声は件を返すことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert count_unit(example_problem("解約の引き止め")) == "行"
    assert count_unit(example_problem("図形の写真の仕分け (自前の学習)")) == "件"
    assert count_unit(
        example_problem("話した数字の聞き分け (学習済みの重みを元に学ぶ)")
    ) == "件"
    # 問題の設定が無いときは行 (今までの文のまま)
    assert count_unit(None) == "行"


def test_verdict_counts_items() -> None:
    """
    件を渡した判定が, 分類と回帰の文を件で数え, 単位を返すことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分類
    verdict = verdict_of([trivial([CLASS_ROW])], "件")
    assert verdict.unit == "件"
    assert verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 120 件で、accuracy は 83.3% (100/120) でした。同じ 120 件で、"
    )
    assert "行" not in verdict.text

    # 回帰
    verdict = verdict_of([trivial([VALUE_ROW])], "件")
    assert verdict.unit == "件" and verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 50 件のうち、常に平均値 (1.5) を返すモデルより誤差が"
        "小さい件が 40 件、大きい件が 10 件でした。"
    )

    # 渡さなければ今までどおり行
    verdict = verdict_of([trivial([CLASS_ROW])])
    assert verdict.unit == "行" and verdict.text is not None
    assert verdict.text.startswith("テスト用の 120 行で、")

    # 行に unit の列があれば, そちらを使う
    verdict = verdict_of([trivial([{**CLASS_ROW, "unit": "日"}])], "件")
    assert verdict.text is not None
    assert verdict.text.startswith("テスト用の 120 日で、")


def test_unknown_keeps_unit() -> None:
    """
    判定できないときも, 渡した単位を返し, 件の理由で言うことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert judge_classification(0, 0, 0, "test", unit="件").reason == NO_ITEMS
    assert judge_classification(0, 0, 0, "test").reason == NO_ROWS
    verdict = verdict_of([trivial([{**CLASS_ROW, "rows": 0, "correct": 0,
                                    "trivial_correct": 0}])], "件")
    assert verdict.level == "unknown" and verdict.unit == "件"
    assert verdict.reason == NO_ITEMS
    # 判定の表の無い実験も, 渡した単位を返す
    assert verdict_of([], "件").unit == "件"


def test_problem_unit(tmp_path: Path) -> None:
    """
    実験にコピーした問題の設定から単位を決め, 判定の文をその単位で数える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        実験のディレクトリ

    Returns
    ----------
    None
    """
    # 判定の表だけの実験は行
    folder = tmp_path / "evaluations"
    folder.mkdir()
    (folder / "trivial_test.json").write_text(json.dumps({
        "name": "trivial_test", "split": "test", "kind": "table",
        "columns": list(CLASS_ROW), "rows": [CLASS_ROW],
    }), encoding="utf-8")
    assert problem_unit(run_problem(tmp_path)) == "行"
    assert (read_verdict(tmp_path).text or "").startswith("テスト用の 120 行")

    # 音声の問題の設定のコピーがあれば件
    problem = example_problem("話した数字の聞き分け (学習済みの重みを元に学ぶ)")
    (tmp_path / "problem.yaml").write_text(
        yaml.safe_dump(problem, allow_unicode=True), encoding="utf-8"
    )
    assert problem_unit(run_problem(tmp_path)) == "件"
    verdict = read_verdict(tmp_path)
    assert verdict.unit == "件"
    assert (verdict.text or "").startswith("テスト用の 120 件")

    # 読めないコピーは行 (判定を止めない)
    (tmp_path / "problem.yaml").write_text("- [", encoding="utf-8")
    assert problem_unit(run_problem(tmp_path)) == "行"
    (tmp_path / "problem.yaml").write_text("name: x\n", encoding="utf-8")
    assert problem_unit(run_problem(tmp_path)) == "行"


def test_item_column_names() -> None:
    """
    件で数える実験の列の名前が, 行の名前と同じ列を言い換え, 行とずれの
    言葉を使わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for kind, columns in ITEM_COLUMN_NAMES.items():
        for column, name in columns.items():
            assert column in EVALUATION_COLUMN_NAMES[kind]
            assert "行" not in name and "ずれ" not in name
