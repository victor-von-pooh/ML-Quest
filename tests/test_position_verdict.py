"""
平均位置誤差を選んだ回帰で, 判定の表に平均位置誤差で相手と比べた行を
書き, 判定もその行で数えることを確認するテスト

学習・評価の判定と推論の結論が, 問題の設定で選んだ指標の名前と値で出る
ことを確かめる
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

from ml_quest import answer
from ml_quest.skeleton import metric_constants
from ml_quest.verdict import table_verdict
from ml_quest.verdict_files import read_verdict
from test_trivial_skeleton import (
    TRAINING, member_problem, read_metric_rows, train_project
)

# 役割の場所
PART = "ml.parts.0"


def position_rows(dataset: SimpleNamespace, pred: list, y: list,
                  y_train: list, center: list,
                  current: Optional[dict] = None) -> list:
    """
    テンプレートの判定の表の行を作る関数を, 平均位置誤差で読み込んで呼ぶ関数

    Parameters
    ----------
    dataset: SimpleNamespace
        正解の列の名前だけを持つデータセットの代わり
    pred: list
        元の単位の予測
    y: list
        正解
    y_train: list
        学習用の分割の目的の値
    center: list
        学習用の列ごとの平均
    current: Optional[dict] = None
        save_trivial の current

    Returns
    ----------
    rows: list
        regression_metric_rows の行
    """
    # テンプレートの関数だけを読み込む (PyTorch が無ければ飛ばす)
    torch = pytest.importorskip("torch")
    from ml_quest.skeleton import METRIC_COMMON, REGRESSION_METRIC_ROWS

    space = {"torch": torch, "nn": torch.nn, "Optional": Optional,
             "Dataset": SimpleNamespace,
             "TRIVIAL_METRIC": "position_error",
             "TRIVIAL_METRIC_NAME": "平均位置誤差"}
    exec(METRIC_COMMON + REGRESSION_METRIC_ROWS, space)
    rows = space["regression_metric_rows"](
        dataset, "test", torch.tensor(pred), torch.tensor(y),
        torch.tensor(y_train), torch.tensor(center), current
    )

    return rows


def test_position_rows_join_columns() -> None:
    """
    座標の列が複数なら, 列をまとめたユークリッド距離で, 列ごとの平均値
    と中央値を常に返す相手と比べた行を 1 つの列として書くことを確かめる
    関数

    Returns
    ----------
    None
    """
    # 予測と正解の距離は 5 と 0. 学習用の平均は (0, 0), 中央値は (1, 1)
    pandas = pytest.importorskip("pandas")
    dataset = SimpleNamespace(target=None, targets=["x", "y"])
    rows = position_rows(
        dataset, pred=[[3.0, 4.0], [1.0, 1.0]], y=[[0.0, 0.0], [1.0, 1.0]],
        y_train=[[-1.0, -1.0], [1.0, 1.0], [1.0, 1.0]],
        center=[1.0 / 3, 1.0 / 3],
        current={"label": "今のやり方", "splits": {"test": pandas.DataFrame(
            {"x": [0.0, None], "y": [3.0, 1.0]}
        )}}
    )
    assert [row["trivial_name"] for row in rows] == [
        "常に列ごとの平均値 (0.3333, 0.3333) を返すモデル",
        "常に列ごとの中央値 (1, 1) を返すモデル",
        "今のやり方",
    ]
    for row in rows:
        assert (row["metric"], row["metric_name"], row["column"]) == (
            "position_error", "平均位置誤差", "x, y"
        )
    assert rows[0]["value"] == pytest.approx(2.5)
    assert rows[0]["trivial_value"] == pytest.approx(
        ((1 / 3) * 2 ** 0.5 + (2 / 3) * 2 ** 0.5) / 2
    )
    assert rows[1]["trivial_value"] == pytest.approx(2 ** 0.5 / 2)

    # 今のやり方は, 全ての座標の列の値が分かる 1 行目だけ (距離 3 と 5)
    assert rows[2]["rows"] == 1
    assert rows[2]["trivial_value"] == pytest.approx(3.0)
    assert rows[2]["value"] == pytest.approx(5.0)


def test_position_rows_one_column() -> None:
    """
    座標の列が 1 つなら, 列の予測と同じ相手と名前で, 絶対誤差の平均
    (MAE と同じ値) を書くことを確かめる関数

    Returns
    ----------
    None
    """
    dataset = SimpleNamespace(target="place_x", targets=[])
    rows = position_rows(dataset, pred=[1.0, 5.0], y=[2.0, 2.0],
                         y_train=[0.0, 2.0, 2.0, 4.0], center=[2.0])
    assert [row["trivial_name"] for row in rows] == [
        "常に平均値 (2) を返すモデル"
    ]
    assert rows[0]["column"] == "place_x"
    assert rows[0]["value"] == pytest.approx(2.0)
    assert rows[0]["trivial_value"] == pytest.approx(0.0)


def test_position_metric_note() -> None:
    """
    判定の表の説明の文が, 平均位置誤差では座標の列をまとめて比べたこと
    を言い, 日本語の名前の前後に空白を入れないことを確かめる関数

    Returns
    ----------
    None
    """
    space: dict = {}
    exec(metric_constants("position_error"), space)
    assert space["TRIVIAL_METRIC"] == "position_error"
    assert space["TRIVIAL_METRIC_NAME"] == "平均位置誤差"
    assert space["METRIC_NOTE"].startswith(
        "指標のある行は、問題の設定で選んだ平均位置誤差で、座標の列を"
        "まとめて、モデルと相手を比べた結果です。差はモデル − 相手で、"
        "行ごとのユークリッド距離 (正解の座標との距離) の差の平均と標準"
        "偏差です。"
    )
    exec(metric_constants("mae"), space)
    assert "選んだ MAE で、モデルと相手を正解の列ごとに" in (
        space["METRIC_NOTE"]
    )
    assert "行ごとの絶対誤差の差の平均" in space["METRIC_NOTE"]


def test_position_verdict_names_metric() -> None:
    """
    判定の表に平均位置誤差の行があれば, 判定の文がその名前と値で書かれ
    ることを確かめる関数

    Returns
    ----------
    None
    """
    rows = [{"metric": "position_error", "metric_name": "平均位置誤差",
             "column": "place_x, place_y", "value": 2.0,
             "trivial_value": 9.0, "diff_mean": -7.0, "diff_sd": 1.0,
             "rows": 45, "trivial_name": "常に列ごとの平均値 (1, 2) を返す"
             "モデル"}]
    verdict = table_verdict(rows, "test")
    assert verdict.level == "good"
    assert verdict.text is not None
    assert "問題の設定で選んだ平均位置誤差は 2 でした。" in verdict.text


def test_position_error_trains_verdict(tmp_path: Path) -> None:
    """
    平均位置誤差を選んだ回帰を書き出して学習し, 判定の表に平均位置誤差の
    行が残り, 判定の文がその名前で書かれることを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 月の料金の回帰を, 位置を決めて動かす型にする
    for name in TRAINING:
        pytest.importorskip(name)
    problem = member_problem(tmp_path, "regression")
    problem = answer(problem, "action.decision",
                     {"type": "move", "tolerance": 1e9, "failure_cost": 1})
    problem = answer(problem, f"{PART}.target.frame", "robot")
    problem = answer(problem, f"{PART}.evaluation.metric", "position_error")
    run = train_project(problem, tmp_path / "project", 0.2,
                        ["trainer.epochs=2"])

    # 判定の表 (テスト用の分割) の指標の行は平均位置誤差だけ
    added = read_metric_rows(run, "test")
    assert added
    assert {(row["metric"], row["metric_name"], row["column"])
            for row in added} == {
        ("position_error", "平均位置誤差", "monthly_fee")
    }
    text = read_verdict(run).text
    assert text is not None and "平均位置誤差" in text
