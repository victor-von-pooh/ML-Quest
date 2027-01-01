# 学ぶものが無く, 書いた計算の答えだけを見る課題のテスト
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional

import pandas as pd
import pytest

from composed import composed
from ml_quest import answer, check, make_project, questions
from ml_quest.compose import read_compose
from ml_quest.questions import PART
from ml_quest.verdict import Evaluation, NOT_RECORDED, verdict_of
from ml_quest.verdict_files import read_verdict
from shared import TRAINING, export_dataset

# 道の表から, 近い町を順に広げて最短経路を出す計算
ROADS = {"出発": [0, 1, 0, 2, 1, 2, 1, 3, 2, 3, 3, 4],
         "到着": [1, 0, 2, 0, 2, 1, 3, 1, 3, 2, 4, 3],
         "長さ": [4.0, 4, 1, 1, 2, 2, 1, 1, 5, 5, 2, 2]}
SPREAD = ("遠さ: 5 回, 始め 99 * (1 - one_hot(0, 5)), "
          "次 min(遠さ, min_at(遠さ[出発] + 長さ, 到着, 5))")
FARTHEST = "一番遠い町 (最良 6): max(遠さ[-1])"

# 乱数で値段を出す計算
DRAWN = "終わりの値段 = 100 * exp(-0.02 + 0.2 * normal(200000, 1))"
PRICE = "値段 (最良 7.97): mean(relu(終わりの値段 - 100))"

GOAL_TITLE = "小さくするものと、守る条件は何ですか"


def calculated(
    names: str, measures: Optional[str] = None, uses: Optional[str] = None,
    terms: Optional[str] = None, source: Optional[Path] = None
) -> dict:
    """
    小さくするものと比べる相手に答えない問題の設定を作る関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え
    uses: Optional[str] = None
        「学習の後に使う値」の答え
    terms: Optional[str] = None
        「小さくするものと、守る条件」の答え
    source: Optional[Path] = None
        手元のデータ

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = composed("cart") if source is None else composed(
        "stores", source, source.parent / "copies"
    )
    for part, text in (("compose.names", names), ("compose.terms", terms),
                       ("compose.measures", measures), ("compose.uses", uses),
                       ("baseline", None)):
        problem = answer(problem, f"{PART}.{part}", text)

    return problem


def errors_of(problem: dict) -> list[str]:
    """
    画面に出る, 直す所の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    errors: list[str]
        文 (無ければ空)
    """
    errors = [item["message"] for item in check(problem)
              if item["level"] == "error"]

    return errors


@pytest.mark.parametrize(("measures", "uses"), [
    (PRICE, None), (None, "値段の並び: 終わりの値段")
])
def test_calculation_is_written_without_a_goal(
    measures: Optional[str], uses: Optional[str], tmp_path: Path
) -> None:
    """
    小さくするものも比べる相手も無い計算は, 答えの抜けにせず, 1 回だけ計算する
    プロジェクトとして書き出す
    """
    problem = calculated(DRAWN, measures, uses)
    assert errors_of(problem) == []
    needed = {item["id"]: item["required"] for item in questions(problem)}
    assert not needed[f"{PART}.compose.terms"]
    assert not needed[f"{PART}.baseline"]

    make_project(problem, tmp_path / "project")
    config, script, readme = (
        (tmp_path / "project" / name).read_text(encoding="utf-8") for name in
        ("configs/default/train.yaml", "train.py", "README.md")
    )
    assert "epochs: 1\n" in config
    for word in ("terms:", "optimizer:", "steps:", "学習率"):
        assert word not in config
    assert "_baseline" not in script and "学習率" not in script
    assert "比べる相手は無い" in readme and "`terms`" not in readme
    compile(script, "train.py", "exec")


@pytest.mark.parametrize(("names", "measures", "missing"), [
    # 求める値かモデルがあれば, 小さくするものが要る
    ("p: 求める 3", "合計: sum(p)", True),
    ("x: 0..1\nu: モデル x -> 1", "平均: mean(u)", True),
    # 求める値の行を読めなかっただけの課題
    ("p: 求める 3 x\nD: 2", "倍: 2 * D", True),
    # 見る値が無い
    ("D: 2", None, True),
    ("D: 2", "倍: 2 * D", False)
])
def test_goal_is_needed_unless_only_calculated(
    names: str, measures: Optional[str], missing: bool
) -> None:
    """
    計算だけの課題とみなすのは, 見る値があり, 学ぶものが無いときだけ
    """
    problem = calculated(names, measures)
    asked = f"「{GOAL_TITLE}」に答えてください。"
    assert (asked in errors_of(problem)) == missing
    needed = {item["id"]: item["required"] for item in questions(problem)}
    assert needed[f"{PART}.compose.terms"] == missing
    assert needed[f"{PART}.baseline"] == missing


@pytest.mark.parametrize(("terms", "words"), [
    ("高さ: x[-1]^2", "「小さくするものと、守る条件」を空にして、「結果の確認に"
                      "使う値」に式を書いてください。"),
    (None, "計算した値を見るだけなら、「結果の確認に使う値」に式を書いて")
])
def test_goal_without_anything_to_learn_tells_the_way(
    terms: Optional[str], words: str
) -> None:
    """
    学ぶものが無いのに小さくするものを書いたときは, 値を見るだけの書き方と, 学ぶ
    ものの書き方を伝えて止める
    """
    fault, = read_compose("x: 100 回, 始め 5, 次 0.8 * x", terms).faults
    assert words in fault.sentence
    assert "学習するなら、求める値か、学ぶモデルを" in fault.sentence


def tables(
    row: dict, better: Optional[dict] = None, **spread: Any
) -> list[Evaluation]:
    """
    計算だけの実験が残す, 測る値の表と計算した式の表を作る関数

    Parameters
    ----------
    row: dict
        測る値の表の行 (空なら, 学習の後に使う値だけの課題)
    better: Optional[dict] = None
        測る値の向き
    spread: Any
        乱数を変えて計算した値の幅の列

    Returns
    ----------
    evaluations: list[Evaluation]
        評価
    """
    rows = [{"name": name, "formula": "sum(a)", "kind": "確認に使う値",
             "value": value, **spread}
            for name, value in row.items() if not name.endswith("_known")]
    rows = rows or [{"name": "2 乗", "formula": "a^2",
                     "kind": "学習の後に使う値", "value": None}]
    evaluations = [Evaluation(
        name=name, split="test", kind="table", rows=item,
        total_rows=len(item), columns=list(item[0]), better=side
    ) for name, item, side in (
        ("calculated", rows, {}), ("measures", [row], better or {})
    ) if item[0]]

    return evaluations


@pytest.mark.parametrize(("row", "better", "level", "title", "told"), [
    ({"長さ": 6.0, "長さ_known": 6.0}, {}, "unknown", "既知の値に届きました",
     "「長さ」は既知の値に届きました。値は「長さ」が 6 (既知の値は 6) です。"),
    ({"長さ": 7.0, "長さ_known": 6.0}, {}, "unknown",
     "既知の値とは違う値があります", "「長さ」は既知の値とは違う値です。"),
    ({"利益": 5.0, "利益_known": 6.0}, {"利益": "higher"}, "unknown",
     "既知の値とは違う値があります", "「利益」は既知の値とは違う値です。"),
    ({"長さ": 7.0}, {"長さ": "lower"}, "unknown", "計算が終わりました",
     "値は「長さ」が 7 です。"),
    ({}, {}, "unknown", "計算が終わりました",
     "「2 乗」は、「見本」で見られます。"),
    ({"割合": None, "長さ": 7.0}, {}, "unclear", "計算できなかった値があります",
     "「割合」は数になりませんでした (nan か無限大)。0 で割る所や、")
])
def test_calculated_values_are_told(
    row: dict, better: dict, level: str, title: str, told: str
) -> None:
    """
    比べる相手の無い計算の結果は, 既知の値に届いたかと, 値だけを伝える
    """
    verdict = verdict_of(tables(row, better))
    assert (verdict.level, verdict.title) == (level, title)
    assert verdict.text.startswith(told) and verdict.reason is None
    assert "比べ" not in verdict.text and "学習" not in verdict.text


def test_spread_of_drawn_values_is_told() -> None:
    """
    乱数を使う計算では, 乱数を変えて計算した値の幅も伝える
    """
    drawn = tables({"値段": 7.93}, None, lowest=7.93, highest=8.01, mean=7.97,
                   count=5)
    told = "乱数を変えて 5 回計算すると、「値段」が 7.93 から 8.01 (平均 7.97) で"
    assert told in verdict_of(drawn).text
    assert "乱数" not in verdict_of(tables({"値段": 7.93})).text

    # 測る値の表だけでは, 計算だけの課題とは分からない
    assert verdict_of(drawn[1:]).reason == NOT_RECORDED


@pytest.mark.parametrize("handed", [True, False])
def test_calculation_runs_to_the_result(
    handed: bool, tmp_path: Path
) -> None:
    """
    入れた道の表から最短経路を出す計算と, 乱数で値段を出す計算を, 書き出した
    ままで動かすと, 正しい値と結果の文が残る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    source = tmp_path / "roads.csv"
    pd.DataFrame(ROADS).to_csv(source, index=False)
    problem = calculated(SPREAD, FARTHEST, "町ごとの遠さ: 遠さ[-1]",
                         source=source) if handed else calculated(DRAWN, PRICE)
    assert errors_of(problem) == []
    project = tmp_path / "project"
    make_project(problem, project)
    if handed:
        export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py"], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    verdict = read_verdict(next((project / "outputs").glob("*/*/*")))
    assert verdict.title == "既知の値に届きました"
    if handed:
        assert "確認に使う値 一番遠い町: 6 (既知の値 6)" in done.stdout
        assert "乱数" not in done.stdout + verdict.text
    else:
        assert "乱数を変えて 5 回計算した 値段: 7." in done.stdout
        assert "乱数を変えて 5 回計算すると、「値段」が 7." in verdict.text
