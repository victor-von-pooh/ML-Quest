"""
問題の設定で選んだ指標で, 正解の列ごとに決める判定のテスト
"""

import math
from typing import Any, Optional

import pytest

from ml_quest.verdict import (
    COLUMN_LABELS,
    SMALL_SKILL,
    Evaluation,
    Verdict,
    column_label,
    normal_tails,
    skill_of,
    verdict_of,
)


def judge(rows: list[dict[str, Any]]) -> Verdict:
    """
    評価のファイルを読んだときと同じく, 他の行にだけある列を None で
    埋めた表で判定する関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        表の行

    Returns
    ----------
    verdict: Verdict
        テスト用の trivial_test の表の判定
    """
    # 列は全ての行の列を出た順に並べたもの (ML-Found の save_evaluation)
    columns: list[str] = []
    for row in rows:
        columns += [column for column in row if column not in columns]
    filled = [{column: row.get(column) for column in columns}
              for row in rows]
    evaluation = Evaluation(
        name="trivial_test", split="test", kind="table", rows=filled,
        total_rows=len(filled), columns=columns
    )
    verdict = verdict_of([evaluation])

    return verdict


def metric_row(
    column: str, value: float, rival: float, name: str,
    sd: Optional[float], rows: int = 547, metric: str = "mae",
    label: str = "MAE"
) -> dict[str, Any]:
    """
    選んだ指標で比べた評価の 1 行を作る関数

    Parameters
    ----------
    column: str
        正解の列の名前
    value: float
        モデルの値
    rival: float
        相手の値
    name: str
        相手の名前
    sd: Optional[float]
        行ごとの差の標準偏差 (None なら問題で答えた今のやり方の行)
    rows: int = 547
        行の数
    metric: str = "mae"
        指標
    label: str = "MAE"
        指標の画面の名前

    Returns
    ----------
    row: dict[str, Any]
        評価の 1 行 (差の平均はモデル - 相手)
    """
    row = {
        "metric": metric, "metric_name": label, "column": column,
        "value": value, "trivial_value": rival,
        "diff_mean": None if sd is None else value - rival,
        "diff_sd": sd, "rows": rows, "trivial_name": name,
    }

    return row


def umbrella_rows() -> list[dict[str, Any]]:
    """
    傘の課題の 1 段目に近い表 (3 列の回帰. temp_mean は今のやり方と差が
    無く, pressure は平均との差が小さい) を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    rows: list[dict[str, Any]]
        metric の無い行 (列をまとめた誤差の符号検定) と, MAE の行
    """
    # temp_mean の今のやり方との差は, 片側の確率が 0.088 になる標準偏差
    current = "今のやり方 (前の日と同じ)"
    temp_sd = 0.072 * math.sqrt(547) / 1.3532
    rows = [
        {"rows": 547, "better_rows": 420, "worse_rows": 127,
         "trivial_answer": "15.1, 70.2, 1013",
         "trivial_name": "常に列ごとの平均値 (15.1, 70.2, 1013) を返すモデル"},
        {"rows": 547, "better_rows": 350, "worse_rows": 197,
         "trivial_answer": None, "trivial_name": current},
        metric_row("temp_mean", 2.514, 7.812, "常に平均値 (15.1) を返すモデル",
                   4.0),
        metric_row("temp_mean", 2.514, 7.5, "常に中央値 (15.3) を返すモデル",
                   4.0),
        metric_row("temp_mean", 2.514, 2.442, current, temp_sd),
        metric_row("humidity", 9.474, 12.28, "常に平均値 (70.2) を返すモデル",
                   8.0),
        metric_row("humidity", 9.474, 12.18, current, 8.0),
        metric_row("pressure", 4.865, 5.352, "常に平均値 (1013) を返すモデル",
                   2.0),
        metric_row("pressure", 4.865, 6.26, current, 2.0),
    ]

    return rows


def test_umbrella_first_stage() -> None:
    """
    傘の課題の 1 段目に近い表で, 全体が黄になり, 列ごとの結果が正しい
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    verdict = judge(umbrella_rows())
    assert verdict.level == "unclear"
    assert verdict.title == "比べる相手と差があるとは言えません"
    assert verdict.text == (
        "テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。"
        "temp_mean は、今のやり方 (前の日と同じ) と差があるとは言えません。"
        "この判定は、常に同じ値を返すモデルと、今のやり方 (前の日と同じ) と"
        "だけ比べています。"
    )
    assert verdict.chance == "temp_mean の差が偶然で起きる見込み: 10 回に 1 回ほど。"
    assert verdict.p_value == pytest.approx(0.088, abs=1e-3)
    assert verdict.rows == 547

    # 列ごとの結果 (相手は差の割合が最も小さい相手)
    temp, humidity, pressure = verdict.columns
    assert (temp.column, temp.level, temp.small) == (
        "temp_mean", "unclear", False
    )
    assert temp.trivial_name == "今のやり方 (前の日と同じ)"
    assert temp.skill == pytest.approx(1 - 2.514 / 2.442)
    assert (humidity.level, humidity.small) == ("good", False)
    assert humidity.trivial_value == 12.18
    assert humidity.skill == pytest.approx(0.222, abs=1e-3)
    assert (pressure.level, pressure.small) == ("good", True)
    assert pressure.trivial_name == "常に平均値 (1013) を返すモデル"
    assert pressure.skill == pytest.approx(0.091, abs=1e-3)
    assert pressure.metric_name == "MAE"

    # 応答の辞書では列ごとの結果は並び
    data = verdict.to_dict()
    assert isinstance(data["columns"], list)
    assert data["columns"][2]["small"] is True

    # 列ごとに画面に出す語も持つ (差が小さい列は差の割合を付ける)
    assert [column["label"] for column in data["columns"]] == [
        "差がはっきりしない", "上回る", "差が小さい (9%)"
    ]


def test_all_columns_good_and_bad_column() -> None:
    """
    全ての列が緑のときと, 1 つの列が赤のときの判定と文を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 全て緑 (差が小さい列があっても全体は緑. 文に出す列は確率の大きい列)
    rows = [row for row in umbrella_rows() if row.get("column") != "temp_mean"]
    verdict = judge(rows)
    assert verdict.level == "good"
    assert verdict.text is not None
    assert verdict.text.endswith("列ごとの結果は次のとおりです。")
    assert verdict.chance is not None
    assert verdict.chance.startswith("pressure の差が")

    # 1 つの列が相手を明らかに下回れば, 全体は赤
    rows = umbrella_rows()
    rows[4] = metric_row("temp_mean", 3.0, 2.442, "今のやり方 (前の日と同じ)",
                         1.0)
    verdict = judge(rows)
    assert verdict.level == "bad"
    assert verdict.title == "比べる相手を明らかに下回りました"
    assert verdict.text is not None
    assert "temp_mean は、今のやり方 (前の日と同じ) より悪い値です。" in (
        verdict.text
    )
    assert verdict.columns[0].small is False


def test_loss_classification() -> None:
    """
    cross-entropy loss を選んだ分類を, accuracy でなく loss で判定する
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    name = "常に学習用の割合 (no 70.8%、yes 29.2%) を返すモデル"
    rows = [
        {"rows": 548, "correct": 477, "trivial_correct": 414,
         "trivial_answer": "no"},
        {**metric_row("umbrella", 0.297, 0.562, name, 0.5, rows=548,
                      metric="loss", label="cross-entropy loss"),
         "correct": 477},
    ]
    verdict = judge(rows)
    assert verdict.level == "good"
    assert verdict.text == (
        "テスト用の 548 行で、問題の設定で選んだ cross-entropy loss は 0.297"
        " でした。同じ 548 行で、この値は、常に学習用の割合 (no 70.8%、"
        "yes 29.2%) を返すモデルの 0.562 より良い値です。"
    )
    assert verdict.chance == "この差が偶然で起きる見込み: 1000 回に 1 回もない。"
    (column,) = verdict.columns
    assert column.skill == pytest.approx(1 - 0.297 / 0.562)
    assert column.small is False

    # accuracy で勝っていても, loss が相手と変わらなければ黄
    rows[1] = {**metric_row("umbrella", 0.56, 0.562, name, 0.5, rows=548,
                            metric="loss", label="cross-entropy loss"),
               "correct": 477}
    verdict = judge(rows)
    assert verdict.level == "unclear"
    assert verdict.text is not None
    assert verdict.text.endswith(
        f"{name}は 0.562 で、差があるとは言えません。"
    )


def test_accuracy_classification_keeps_binomial() -> None:
    """
    accuracy を選んだ分類は, 今の二項分布の判定のままで, 列ごとの結果
    だけが足されることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain = [{"rows": 120, "correct": 102, "trivial_correct": 90,
              "trivial_answer": "no"}]
    added = [{**metric_row("label", 0.85, 0.75, "常に「no」を返すモデル",
                           0.4, rows=120, metric="accuracy",
                           label="accuracy"), "correct": 102}]
    before = judge(plain)
    after = judge(plain + added)
    assert (after.level, after.title, after.text, after.chance) == (
        before.level, before.title, before.text, before.chance
    )
    assert before.columns == ()
    (column,) = after.columns
    assert column.level == before.level == "good"
    # 誤り率で 1 - 0.15 / 0.25 = 0.4
    assert column.skill == pytest.approx(0.4)
    assert column.small is False
    assert column.p_value == before.p_value


def test_few_rows_fall_back_to_sign_test() -> None:
    """
    行が 30 行未満なら, 今の符号検定で判定することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain = [{"rows": 20, "better_rows": 15, "worse_rows": 5,
              "trivial_answer": 3.2}]
    added = [metric_row("y", 1.0, 3.0, "常に平均値 (3.2) を返すモデル", 0.5,
                        rows=20)]
    before = judge(plain)
    after = judge(plain + added)
    assert after == before
    assert after.text is not None
    assert "誤差が小さい行が 15 行" in after.text


def test_old_table_unchanged_and_reported_rows() -> None:
    """
    指標の無い前の表の判定が変わらず, 問題で答えた今のやり方の行で
    同じ行の相手を飛ばさないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 前の表: 列が None で埋まっても, 平均の行を飛ばさずに判定する
    rows: list[dict[str, Any]] = [
        {"rows": 50, "better_rows": 26, "worse_rows": 24,
         "trivial_answer": 3.0},
        {"rows": 50, "error": 5.0, "trivial_error": 8.0,
         "error_name": "MAE", "trivial_name": "今のやり方"},
    ]
    verdict = judge(rows)
    assert verdict.level == "unclear"
    assert verdict.columns == ()

    # 選んだ指標の行: 問題で答えた今のやり方に勝っても, 平均との判定が残る
    plain = [{"rows": 100, "better_rows": 60, "worse_rows": 40}]
    mean = metric_row("y", 2.0, 2.05, "常に平均値 (3) を返すモデル", 2.0,
                      rows=100)
    reported = metric_row("y", 2.0, 4.0, "今のやり方", None, rows=100)
    verdict = judge(plain + [mean, reported])
    assert verdict.level == "unclear"
    assert verdict.columns[0].trivial_name == "常に平均値 (3) を返すモデル"

    # 問題で答えた今のやり方に負ければ赤 (確率は求めず目安と書く)
    reported = metric_row("y", 2.0, 1.5, "今のやり方", None, rows=100)
    verdict = judge(plain + [mean, reported])
    assert verdict.level == "bad"
    assert verdict.title == "比べる相手を下回りました"
    assert verdict.p_value is None
    assert verdict.text == (
        "テスト用の 100 行で、問題の設定で選んだ MAE は 2 でした。"
        "今のやり方 (1.5) より悪い値です。今のやり方の値は別のデータで"
        "数えたので、目安です。この判定は、常に同じ値を返すモデルと、"
        "今のやり方とだけ比べています。"
    )

    # 同じ値なら「同じ値です」
    reported = metric_row("y", 2.0, 2.0, "今のやり方", None, rows=100)
    verdict = judge(plain + [mean, reported])
    assert verdict.level == "bad"
    assert verdict.text is not None
    assert "今のやり方 (2) と同じ値です。" in verdict.text
    assert verdict.chance is not None
    assert verdict.chance.startswith("別のデータで数えた値との比較")


def test_skill_and_tails() -> None:
    """
    差の割合と, 差の平均の片側の確率の計算を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert skill_of("mae", 1.0, 4.0) == pytest.approx(0.75)
    assert skill_of("accuracy", 0.9, 0.8) == pytest.approx(0.5)
    assert skill_of("mae", 0.0, 0.0) == 0.0
    assert skill_of("mae", 1.0, 0.0) is None
    upper, lower = normal_tails(-1.0, 10.0, 100)
    assert upper == pytest.approx(0.1587, abs=1e-4)
    assert upper + lower == pytest.approx(1.0)
    assert normal_tails(0.0, 0.0, 50) == (0.5, 0.5)
    assert normal_tails(-0.1, 0.0, 50) == (0.0, 1.0)


def test_accuracy_rival_matches_overall() -> None:
    """
    accuracy の列の相手が, 全体の判定を決めた相手 (上回る側の片側の確率
    が最も大きい相手) と同じであることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 差の割合は一番多い答えが小さいが, 確率は今のやり方 (n = 30) が大きい
    plain = [
        {"rows": 1000, "correct": 800, "trivial_correct": 780,
         "trivial_answer": "no"},
        {"rows": 30, "correct": 28, "trivial_correct": 25,
         "trivial_name": "今のやり方 (天気予報)"},
    ]
    added = [
        {**metric_row("label", 0.8, 0.78, "常に「no」を返すモデル", 0.4,
                      rows=1000, metric="accuracy", label="accuracy"),
         "correct": 800},
        {**metric_row("label", 28 / 30, 25 / 30, "今のやり方 (天気予報)",
                      0.4, rows=30, metric="accuracy", label="accuracy"),
         "correct": 28},
    ]
    before = judge(plain)
    after = judge(plain + added)
    assert after.level == before.level == "unclear"
    assert before.text is not None
    assert "今のやり方 (天気予報)" in before.text
    (column,) = after.columns
    assert column.trivial_name == "今のやり方 (天気予報)"
    assert column.level == "unclear"


def test_plain_reported_loss_marks_column() -> None:
    """
    metric の無い行の問題で答えた今のやり方に負けて全体が赤になったとき,
    列の結果でも負けたことが分かることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [
        {"rows": 100, "better_rows": 80, "worse_rows": 20,
         "trivial_answer": 3.0},
        {"rows": 100, "error": 2.5, "trivial_error": 2.0,
         "error_name": "RMSE", "trivial_name": "今のやり方"},
        metric_row("y", 2.0, 4.0, "常に平均値 (3) を返すモデル", 1.0,
                   rows=100),
    ]
    verdict = judge(rows)
    assert verdict.level == "bad"
    assert verdict.title == "比べる相手を下回りました"
    (column,) = verdict.columns
    assert (column.column, column.level, column.metric_name) == (
        "y", "bad", "RMSE"
    )
    assert (column.value, column.trivial_value) == (2.5, 2.0)
    assert column.trivial_name == "今のやり方"
    assert column.p_value is None

    # 分類で今のやり方の accuracy に負けたときも, 列の p_value は None
    rows = [
        {"rows": 548, "correct": 450, "trivial_correct": 414,
         "trivial_answer": "no"},
        {"rows": 548, "correct": 450, "trivial_rate": 0.86,
         "trivial_name": "今のやり方"},
        {**metric_row("umbrella", 0.3, 0.56, "常に学習用の割合を返すモデル",
                      0.5, rows=548, metric="loss",
                      label="cross-entropy loss"), "correct": 450},
    ]
    verdict = judge(rows)
    assert verdict.level == "bad"
    assert verdict.p_value is not None
    (column,) = verdict.columns
    assert (column.metric, column.level) == ("accuracy", "bad")
    assert column.p_value is None


def test_broken_diff_and_small_with_reported() -> None:
    """
    差の値が壊れた行を飛ばすことと, 勝った問題で答えた今のやり方との
    差の割合も「差が小さい」の印に使うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain = [{"rows": 100, "better_rows": 80, "worse_rows": 20}]
    mean = metric_row("y", 2.0, 4.0, "常に平均値 (3) を返すモデル", 1.0,
                      rows=100)

    # 差が文字の行は, 問題で答えた今のやり方の行として扱わずに飛ばす
    broken = {**metric_row("y", 2.0, 1.0, "今のやり方 (前の日)", 1.0,
                           rows=100), "diff_mean": "nan"}
    verdict = judge(plain + [mean, broken])
    assert verdict.level == "good"
    assert verdict.columns[0].trivial_name == "常に平均値 (3) を返すモデル"

    # 今のやり方に 1% しか勝っていなければ, 判定は緑のまま印が付く
    reported = metric_row("y", 2.0, 2.02, "今のやり方", None, rows=100)
    verdict = judge(plain + [mean, reported])
    assert verdict.level == "good"
    (column,) = verdict.columns
    assert column.small is True
    assert column.skill == pytest.approx(0.5)
    # 表の相手との割合は境以上なので, 語に割合を付けない
    assert column.label() == "差が小さい"


def test_column_label() -> None:
    """
    列ごとの判定の語を, 判定, 差が小さいか, 差の割合から決めることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 判定ごとの語. 知らない判定は「判定できない」
    assert [column_label(level, False, 0.5) for level in COLUMN_LABELS] == [
        "上回る", "差がはっきりしない", "下回る", "判定できない"
    ]
    assert column_label("other", False, None) == "判定できない"
    assert column_label(None, None, None) == "判定できない"

    # 緑で差が小さい列は割合を四捨五入して付ける (画面の Math.round と同じ)
    assert column_label("good", True, 0.125) == "差が小さい (13%)"
    assert column_label("good", True, 0.004) == "差が小さい (0%)"
    assert column_label("good", True, -0.05) == "差が小さい (-5%)"

    # 割合が境以上か, 数でないときは割合を付けない
    assert column_label("good", True, SMALL_SKILL) == "差が小さい"
    assert column_label("good", True, None) == "差が小さい"
    assert column_label("good", True, "0.1") == "差が小さい"
    assert column_label("good", True, True) == "差が小さい"
    assert column_label("good", True, math.nan) == "差が小さい"

    # 緑でないか, small が True でなければ判定の語のまま
    assert column_label("unclear", True, 0.1) == "差がはっきりしない"
    assert column_label("good", "true", 0.1) == "上回る"


def transcription_rows(rows: int) -> list[dict[str, Any]]:
    """
    文字起こしの判定の表 (部品の組の文の出力) の行を作る関数

    Parameters
    ----------
    rows: int
        件の数 (4 以上)

    Returns
    ----------
    found: list[dict[str, Any]]
        常に同じ文を返すモデルと微調整の前のモデルの, 誤った文字の数で
        文ごとに比べた行と CER の行
    """
    constant = "常に学習用で最も多い文「low」を返すモデル"
    before = "微調整の前の学習済みのモデル (whisper: tiny)"
    found = [
        {"rows": rows, "better_rows": 0, "worse_rows": rows,
         "trivial_answer": "low", "trivial_name": constant,
         "trivial_kind": "constant"},
        {"rows": rows, "better_rows": 1, "worse_rows": rows - 2,
         "trivial_answer": None, "trivial_name": before,
         "trivial_kind": "before"},
        {**metric_row("text", 0.9, 0.5, constant, 1.0, rows, "cer", "CER"),
         "diff_mean": 3.0, "trivial_kind": "constant"},
        {**metric_row("text", 0.9, 0.8, before, 1.0, rows, "cer", "CER"),
         "diff_mean": 1.0, "trivial_kind": "before"},
    ]

    return found


def test_transcription_text() -> None:
    """
    文字起こしの判定の文が, 件と誤った文字の数で数え, 比べた相手と最も
    手強い相手を呼び方で言うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 件が 30 より少なければ, 誤った文字の数で文ごとに比べた行で判定
    verdict = judge(transcription_rows(4))
    assert verdict.level == "unclear"
    assert verdict.title == "比べる相手と差があるとは言えません"
    assert verdict.text == (
        "テスト用の 4 件のうち、常に同じ文を返すモデルより誤った文字の数が"
        "少ない件が 0 件、多い件が 4 件でした。比べた相手のうち、最も手強"
        "かったのは常に同じ文を返すモデルです。この判定は、常に同じ文を返す"
        "モデルと、微調整の前のモデルとだけ比べています。"
    )

    # 全ての件で同じなら, 誤った文字の数が同じことを理由に判定しない
    rows = transcription_rows(4)
    same = [{**rows[0], "better_rows": 0, "worse_rows": 0}, rows[2]]
    assert judge(same).reason == "全ての件で誤った文字の数が同じです。"

    # 件が 30 以上なら CER の行で判定し, 件で数える
    verdict = judge(transcription_rows(40))
    assert verdict.level == "bad"
    assert verdict.text == (
        "テスト用の 40 件で、問題の設定で選んだ CER は 0.9 でした。"
        "同じ 40 件で、この値は、常に同じ文を返すモデルの 0.5 より悪い値"
        "です。比べた相手のうち、最も手強かったのは常に同じ文を返すモデル"
        "です。この判定は、常に同じ文を返すモデルと、微調整の前のモデルと"
        "だけ比べています。"
    )

    # 色を決めた相手が微調整の前のモデルなら, その呼び方で言う
    rows = transcription_rows(4)
    rows[0] = {**rows[0], "better_rows": 4, "worse_rows": 0}
    verdict = judge(rows)
    assert verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 4 件のうち、微調整の前の学習済みのモデル (whisper: tiny) より"
    )
    assert "最も手強かったのは微調整の前のモデルです。" in verdict.text


def test_reference_wer_rows_do_not_judge() -> None:
    """
    CER の行の後ろに参考の WER の行があっても, 判定は CER の行で決まり,
    文と色を決めた行が変わらないことを確かめる関数 (文の出力の部品は,
    空白で区切られた正解の文で WER の行を後ろに足す)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for count in (4, 40):
        rows = transcription_rows(count)
        # WER では逆にモデルが良く見える行 (判定に効けば色が変わる)
        references = [
            {**row, "metric": "wer", "metric_name": "WER", "value": 0.1,
             "diff_mean": -5.0}
            for row in rows if row.get("metric") == "cer"
        ]
        expected = judge(rows)
        found = judge(rows + references)
        assert found.level == expected.level
        assert found.text == expected.text
        assert [column.metric for column in found.columns] == [
            column.metric for column in expected.columns
        ]


def segment_rows(rows: int) -> list[dict[str, Any]]:
    """
    時間の区間の判定の表 (部品の組の時間の区間の出力) の行を作る関数

    Parameters
    ----------
    rows: int
        件の数 (4 以上)

    Returns
    ----------
    found: list[dict[str, Any]]
        区間を出さないモデルと頭だけ学習したモデルの, 誤った秒で件ごとに
        比べた行と区間の誤り率の行
    """
    constant = "常に区間を出さないモデル"
    head = "学習済みの特徴の上に頭だけ学習したモデル (backbone: tiny)"
    found = [
        {"rows": rows, "better_rows": rows - 1, "worse_rows": 0,
         "trivial_answer": None, "trivial_name": constant,
         "trivial_kind": "constant"},
        {"rows": rows, "better_rows": 1, "worse_rows": rows - 2,
         "trivial_answer": None, "trivial_name": head,
         "trivial_kind": "head"},
        {**metric_row("segments", 0.4, 1.0, constant, 0.2, rows,
                      "segment_error", "区間の誤り率"),
         "diff_mean": -0.5, "trivial_kind": "constant"},
        {**metric_row("segments", 0.4, 0.3, head, 0.2, rows,
                      "segment_error", "区間の誤り率"),
         "diff_mean": 0.1, "trivial_kind": "head"},
    ]

    return found


def test_segment_error_text() -> None:
    """
    時間の区間の判定の文が, 文字起こしと同じく件で数え, 誤差の代わりに
    誤った秒で言うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 件が 30 より少なければ, 誤った秒で件ごとに比べた行で判定し, 最も手強い
    # 相手 (頭だけ学習したモデル) で言う
    verdict = judge(segment_rows(4))
    assert verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 4 件のうち、学習済みの特徴の上に頭だけ学習したモデル "
        "(backbone: tiny) より誤った秒が短い件が 1 件、長い件が 2 件でした。"
    )

    # 全ての件で同じなら, 誤った秒が同じことを理由に判定しない
    rows = segment_rows(4)
    same = [{**rows[0], "better_rows": 0, "worse_rows": 0}, rows[2]]
    assert judge(same).reason == "全ての件で誤った秒が同じです。"

    # 件が 30 以上なら区間の誤り率の行で判定し, 件で数える
    verdict = judge(segment_rows(40))
    assert verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 40 件で、問題の設定で選んだ区間の誤り率は 0.4 でした。"
        "同じ 40 件で、"
    )


def test_segment_constant_name() -> None:
    """
    時間の区間の判定の文が, 常に同じ答えを返す相手を, 文の全ての所で 1 つ
    の呼び方 (常に同じ区間を返すモデル) で言うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 区間を出さないモデルだけと比べた 4 件の判定 (件ごとに比べた行)
    rows = [row for row in segment_rows(4)
            if row["trivial_kind"] == "constant"]
    verdict = judge(rows)
    assert verdict.text is not None and verdict.title is not None
    assert verdict.text.startswith(
        "テスト用の 4 件のうち、常に同じ区間を返すモデルより誤った秒が短い件"
    )
    assert "常に区間を出さないモデル" not in verdict.text
    assert "常に同じ値を返すモデル" not in verdict.text + verdict.title

    # 頭だけ学習したモデルとも比べると, 並べる文と最も手強い相手の文も同じ
    # 呼び方で言う
    for count in (4, 40):
        verdict = judge(segment_rows(count))
        assert verdict.text is not None
        assert "常に区間を出さないモデル" not in verdict.text
        assert "常に同じ値を返すモデル" not in verdict.text
        assert verdict.unit == "件"
    verdict = judge(segment_rows(4))
    assert verdict.text is not None
    assert (
        "この判定は、常に同じ区間を返すモデルと、学習済みの特徴の上に頭だけ学習"
        "したモデルとだけ比べています。"
    ) in verdict.text


def test_broken_metric_rows() -> None:
    """
    指標の名前が文字でない壊れた行があっても, 件で数える指標の見分けで
    止まらずに判定することを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 指標が並びや辞書の行 (読めない名前) は, 件で数える指標とみなさない.
    # 指標の見分けは前の行から見るので, 壊れた行を先頭に置く
    for broken in (["cer"], {"name": "cer"}):
        rows = transcription_rows(4)
        rows.insert(0, {**rows[2], "metric": broken})
        verdict = judge(rows)
        assert verdict.text is not None and "件のうち" in verdict.text


def test_compared_before_columns_follow() -> None:
    """
    全ての列が緑で列ごとの結果を並べるときは, 比べた相手を並べた文を
    前置きの前に入れることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [row for row in umbrella_rows() if row.get("column") != "temp_mean"]
    verdict = judge(rows)
    assert verdict.text == (
        "テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。"
        "この判定は、常に同じ値を返すモデルと、今のやり方 (前の日と同じ) と"
        "だけ比べています。列ごとの結果は次のとおりです。"
    )


def test_compared_only_judged_rivals() -> None:
    """
    比べた相手を並べる文が, 判定できた相手だけを並べることと, 名前のまま
    並べる相手の空白の付け方が並べる文とそろうことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 微調整の前のモデルと全ての件で差が無ければ, その相手は並べない
    rows = transcription_rows(4)
    rows[1] = {**rows[1], "better_rows": 0, "worse_rows": 0}
    verdict = judge(rows)
    assert verdict.text == (
        "テスト用の 4 件のうち、常に同じ文を返すモデルより誤った文字の数が"
        "少ない件が 0 件、多い件が 4 件でした。"
    )

    # 今のやり方と比べなかったことの評価があっても同じ決まり
    columns = list(dict.fromkeys(column for row in rows for column in row))
    table = Evaluation(
        name="trivial_test", split="test", kind="table",
        rows=[{column: row.get(column) for column in columns}
              for row in rows],
        total_rows=len(rows), columns=columns
    )
    untested = Evaluation(
        name="current_untested", split="test", kind="table",
        rows=[{"name": "", "question": "", "reason": "答えていない"}],
        total_rows=1, columns=["name", "question", "reason"]
    )
    found = verdict_of([table, untested])
    assert found.text is not None
    assert found.text.endswith(
        "この判定は、学習用のデータから作った、常に同じ文を返すモデルと"
        "だけ比べています。"
    )

    # 選んだ指標の行で, 検定できなかった列の相手は並べない
    plain = [
        row for row in umbrella_rows() if row.get("column") != "temp_mean"
    ]
    broken = metric_row("temp_mean", 2.0, 2.5, "手作りの規則", None)
    broken["diff_mean"] = "nan"
    verdict = judge(plain + [broken])
    assert verdict.text is not None
    assert "手作りの規則" not in verdict.text

    # 種類の無い行の名前は, 英数字で終われば並べる文と同じく空白を置く
    rows = transcription_rows(4)
    rows[1] = {**rows[1], "trivial_kind": None, "trivial_name": "Whisper",
               "better_rows": 0, "worse_rows": 4}
    rows[0] = {**rows[0], "better_rows": 4, "worse_rows": 0}
    verdict = judge([rows[0], rows[1], rows[2]])
    assert verdict.text is not None
    assert "最も手強かったのは Whisper です。" in verdict.text
    assert "この判定は、常に同じ文を返すモデルと、Whisper とだけ" in (
        verdict.text
    )


def denoise_rows(
    rows: int, value: float = 8.0, rival: float = 5.0, sd: float = 2.0,
    extra: Optional[list[dict[str, Any]]] = None
) -> list[dict[str, Any]]:
    """
    雑音の除去の判定の表 (部品の組の雑音の除去の出力) の行を作る関数

    Parameters
    ----------
    rows: int
        件の数 (2 以上)
    value: float = 8.0
        モデルの SI-SDR (dB)
    rival: float = 5.0
        入力をそのまま返すモデルの SI-SDR (dB)
    sd: float = 2.0
        件ごとの差の標準偏差
    extra: Optional[list[dict[str, Any]]] = None
        後ろに足す行

    Returns
    ----------
    found: list[dict[str, Any]]
        入力をそのまま返すモデルと SI-SDR で件ごとに比べた行と, SI-SDR の
        行
    """
    name = "入力をそのまま返すモデル"
    found = [
        {"rows": rows, "better_rows": rows - 1, "worse_rows": 0,
         "trivial_answer": None, "trivial_name": name,
         "trivial_kind": "constant"},
        {**metric_row("clean", value, rival, name, sd, rows, "si_sdr",
                      "SI-SDR"), "trivial_kind": "constant"},
        *(extra or []),
    ]

    return found


def test_si_sdr_text() -> None:
    """
    雑音の除去の判定の文が, 件で数えて SI-SDR が高い件と低い件で言い,
    学習しない相手を入力をそのまま返すモデルと呼ぶことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 件が 30 より少なければ, SI-SDR で件ごとに比べた行で判定する
    verdict = judge(denoise_rows(4))
    assert verdict.text == (
        "テスト用の 4 件のうち、入力をそのまま返すモデルより SI-SDR が高い件"
        "が 3 件、低い件が 0 件でした。"
    )
    assert verdict.unit == "件"
    rows = denoise_rows(4)
    same = [{**rows[0], "better_rows": 0, "worse_rows": 0}, rows[1]]
    assert judge(same).reason == "全ての件で SI-SDR が同じです。"

    # 件が 30 以上なら SI-SDR の行で判定する. 常に同じ答えの相手ではない
    # ので, 「常に同じ値を返すモデル」とは呼ばない
    verdict = judge(denoise_rows(40))
    assert verdict.level == "good"
    assert verdict.text == (
        "テスト用の 40 件で、問題の設定で選んだ SI-SDR は 8 でした。同じ "
        "40 件で、この値は、入力をそのまま返すモデルの 5 より良い値です。"
    )
    assert verdict.title is not None
    assert "常に同じ値を返すモデル" not in verdict.text + verdict.title


def test_si_sdr_higher_is_better() -> None:
    """
    大きいほど良く, 負の値もとる SI-SDR で, 差の向きを逆にして判定し, 差の
    割合を出さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # モデルの値が小さければ赤. 割合は出さず, 差が小さい印も付けない
    verdict = judge(denoise_rows(40, 4.0, 5.0))
    assert verdict.level == "bad"
    assert verdict.columns[0].skill is None
    near = judge(denoise_rows(40, 5.05, 5.0, 0.01))
    assert near.level == "good"
    assert near.columns[0].skill is None and not near.columns[0].small

    # 負の値も読み, 向きのとおりに判定する (入力の音声の SI-SDR は, 雑音が
    # 大きいと負になる)
    assert judge(denoise_rows(40, -1.0, -3.0)).level == "good"
    assert judge(denoise_rows(40, -3.0, -1.0)).level == "bad"
    assert skill_of("si_sdr", -1.0, -3.0) is None

    # 最も手強い相手は, 良い向きにそろえた差が最も小さい相手 (割合で選ぶ
    # と, 負の値の相手で順が逆になる)
    head = "学習済みの特徴の上に頭だけ学習したモデル (backbone: tiny)"
    close = {**metric_row("clean", 8.0, 7.5, head, 2.0, 40, "si_sdr",
                          "SI-SDR"), "trivial_kind": "head"}
    far = {**metric_row("clean", 8.0, -7.5, head, 2.0, 40, "si_sdr",
                        "SI-SDR"), "trivial_kind": "head"}
    assert judge(denoise_rows(40, extra=[close])).columns[0].trivial_name == (
        head
    )
    assert judge(denoise_rows(40, extra=[far])).columns[0].trivial_name == (
        "入力をそのまま返すモデル"
    )

    # 問題で答えた今のやり方は, モデルより大きい値なら負けで赤
    current = metric_row("clean", 8.0, 9.0, "今のやり方", None, 40, "si_sdr",
                         "SI-SDR")
    assert judge(denoise_rows(40, extra=[current])).level == "bad"
    current = {**current, "trivial_value": 7.0}
    assert judge(denoise_rows(40, extra=[current])).level == "good"


def field_rows(
    count: int, channels: dict[str, tuple[float, float, float]]
) -> list[dict[str, Any]]:
    """
    数値の配列の判定の表 (部品の組の数値の配列の出力) の行を作る関数

    Parameters
    ----------
    count: int
        件の数 (2 以上)
    channels: dict[str, tuple[float, float, float]]
        チャンネルの名前から, モデル, 位置ごとの平均, 入力そのままの RMSE

    Returns
    ----------
    found: list[dict[str, Any]]
        1 件ごとの誤差で比べた行と, RMSE の行 (どちらもチャンネルと相手
        ごと. チャンネルが 1 つなら前者は列の名前を持たない)
    """
    # 差は 1 件ごとの二乗誤差の差なので, 値の 2 乗の差
    names = ("位置ごとの平均を返すモデル", "入力をそのまま返すモデル")
    pairs = [(column, value, name, rival)
             for column, (value, *others) in channels.items()
             for name, rival in zip(names, others)]
    kind = {"trivial_kind": "constant", "unit": "item"}
    plain = [{"rows": count, "better_rows": count - 1, "worse_rows": 1,
              "trivial_answer": None, "trivial_name": name,
              **({"column": column} if len(channels) > 1 else {}), **kind}
             for column, _, name, _ in pairs]
    measured = [{**metric_row(column, value, rival, name,
                              0.2 * abs(value ** 2 - rival ** 2), count,
                              "rmse", "RMSE"),
                 "diff_mean": value ** 2 - rival ** 2, **kind}
                for column, value, name, rival in pairs]
    found = [*plain, *measured]

    return found


def test_field_text() -> None:
    """
    unit が item の行は件で数え, 学習しない相手を 1 つの呼び方にまとめずに
    名前のまま呼び, チャンネルが 2 つ以上ならチャンネルごとと言うことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # チャンネルが 1 つ. 最も手強い相手を名前で呼ぶ
    verdict = judge(field_rows(40, {"y": (0.8, 17.7, 10.7)}))
    assert (verdict.level, verdict.unit) == ("good", "件")
    assert verdict.text is not None and verdict.title is not None
    assert "テスト用の 40 件で" in verdict.text
    assert "入力をそのまま返すモデルの 10.7 より良い値です。" in verdict.text
    assert "行" not in verdict.text
    assert "常に同じ" not in verdict.text + verdict.title
    assert "最も手強かったのは入力をそのまま返すモデルです。" in verdict.text
    assert ("この判定は、位置ごとの平均を返すモデルと、入力をそのまま返す"
            "モデルとだけ比べています。") in verdict.text

    # チャンネルが 2 つで, 片方だけ相手に負ければ赤. 単位の違うチャンネル
    # をまとめないので, 数の小さいチャンネルの負けも見える
    both = {"温度": (0.8, 17.7, 10.7), "流速": (0.02, 0.009, 0.03)}
    verdict = judge(field_rows(40, both))
    assert verdict.level == "bad"
    assert verdict.text is not None
    assert "RMSE をチャンネルごとに比べました。" in verdict.text
    assert "流速 は、位置ごとの平均を返すモデルより悪い値です。" in (
        verdict.text
    )
    assert "列" not in verdict.text

    # 全てのチャンネルで勝てば, 結果を並べる前置きで終わる
    both["流速"] = (0.002, 0.009, 0.03)
    verdict = judge(field_rows(40, both))
    assert verdict.level == "good" and verdict.text is not None
    assert verdict.text.endswith("チャンネルごとの結果は次のとおりです。")


def test_few_fields_name_channel() -> None:
    """
    件が 30 より少ないときは 1 件ごとの誤差で比べ, チャンネルが 2 つ以上
    ならどのチャンネルの数かを頭に付けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    one = judge(field_rows(12, {"y": (0.8, 17.7, 10.7)}))
    assert one.text is not None and one.unit == "件"
    assert one.text.startswith("テスト用の 12 件のうち、")
    assert "位置ごとの平均を返すモデル" in one.text
    two = judge(field_rows(12, {"温度": (0.8, 17.7, 10.7),
                                "流速": (0.02, 0.009, 0.03)}))
    assert two.text is not None and two.chance is not None
    assert two.text.startswith("温度では、テスト用の 12 件のうち、")
    assert two.chance.startswith("温度 の差が偶然で起きる見込み")


def test_few_fields_show_every_channel() -> None:
    """
    件が 30 より少なくても, チャンネルごとの値と判定を全て出し, 色は最も
    手強いチャンネルのまま変えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 温度は 12 件のうち 11 件で勝ち, 流速は全ての相手に 11 件で負ける
    rows = field_rows(12, {"温度": (0.8, 17.7, 10.7),
                           "流速": (0.02, 0.009, 0.03)})
    for row in rows:
        if row["column"] == "流速" and "metric" not in row:
            row.update(better_rows=1, worse_rows=11)
    verdict = judge(rows)
    assert verdict.level == "bad" and verdict.text is not None
    assert verdict.text.startswith("流速では、テスト用の 12 件のうち、")
    assert verdict.text.endswith("チャンネルごとの結果は次のとおりです。")
    assert [(item.column, item.level, item.value, item.trivial_name,
             item.trivial_value, item.rows) for item in verdict.columns] == [
        ("温度", "good", 0.8, "位置ごとの平均を返すモデル", 17.7, 12),
        ("流速", "bad", 0.02, "位置ごとの平均を返すモデル", 0.009, 12),
    ]
    assert [item.small for item in verdict.columns] == [False, False]

    # チャンネルが 1 つなら, 結果を並べる前置きも列ごとの結果も無い
    one = judge(field_rows(12, {"y": (0.8, 17.7, 10.7)}))
    assert one.columns == () and one.text is not None
    assert "次のとおり" not in one.text


def test_needless_channel_is_left_out() -> None:
    """
    判定に使わない理由のあるチャンネルの行は色を決めず, 理由を文で伝え,
    残ったチャンネルが 1 つでも名前を言うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 圧力は全ての件で同じ値なので, 平均を返す相手の誤差が 0
    reason = "全ての件で同じ値なので、予測する必要がありません。"
    channels = {"温度": (0.8, 17.7, 10.7), "圧力": (0.01, 0.0, 2.0)}
    for count, head in ((40, "温度では、テスト用の 40 件で、"),
                        (12, "温度では、テスト用の 12 件のうち、")):
        rows = field_rows(count, channels)
        assert judge(rows).level == ("bad" if count == 40 else "good")
        for row in rows:
            if row["column"] == "圧力":
                row["reason"] = reason
        verdict = judge(rows)
        assert verdict.level == "good" and verdict.text is not None
        assert verdict.text.startswith(head)
        assert f"圧力 は、{reason}" in verdict.text
        assert "次のとおり" not in verdict.text
        assert "圧力" not in str(verdict.chance)
        assert [item.column for item in verdict.columns] == (
            ["温度"] if count == 40 else []
        )

    # 残りが 2 つ以上なら, 理由は結果を並べる前置きの前に入る. 理由が同じ
    # チャンネルはまとめる
    rows = field_rows(40, {**channels, "流速": (0.002, 0.009, 0.03),
                           "密度": (0.01, 0.0, 2.0)})
    for row in rows:
        if row["column"] in ("圧力", "密度"):
            row["reason"] = reason
    verdict = judge(rows)
    assert verdict.level == "good" and verdict.text is not None
    assert f"圧力、密度 は、{reason}" in verdict.text
    assert verdict.text.endswith("チャンネルごとの結果は次のとおりです。")
    assert [item.column for item in verdict.columns] == ["温度", "流速"]


@pytest.mark.parametrize(("value", "side"), [
    (5.02101, "悪い"), (5.02099, "良い"),
])
def test_nearly_same_value(value: float, side: str) -> None:
    """
    文に出す桁では相手と同じ値になるときに, 「5.021 は 5.021 より悪い値」
    のような読めない文にしないことを確かめる関数

    Parameters
    ----------
    value: float
        モデルの値 (相手は 5.021)
    side: str
        値の良し悪しの言葉

    Returns
    ----------
    None
    """
    # 件ごとの差はどの件でも同じ向き
    name = "全ての位置で同じ平均を返すモデル"
    row = metric_row("y", value, 5.021, name, 1e-9, 40, "rmse", "RMSE")
    text = judge([row]).text
    assert text is not None and "より" + side not in text
    assert f"{name}の 5.021 とほぼ同じで、わずかに{side}値です。" in text

    # 列が 2 つ以上のときの, 相手を下回った列の文
    if side == "悪い":
        both = [row, {**row, "column": "z", "value": 6.0, "diff_mean": 1.0}]
        text = judge(both).text
        assert text is not None
        assert f"y は、{name}とほぼ同じで、わずかに悪い値です。" in text
        assert f"z は、{name}より悪い値です。" in text
