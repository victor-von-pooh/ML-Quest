"""
効果の見積もりの実験を, Qini 係数の信頼区間で判定するテスト
"""

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import qini_interval as intervals
from ml_quest import verdict_files
from ml_quest.qini_interval import qini_interval, qini_value
from ml_quest.verdict import DIFF_CHANCE, Evaluation, verdict_of
from ml_quest.verdict_files import note_interval, read_verdict

# 差の表の列の向き (学習のスクリプトの save_evaluation が書くもの)
BETTER = {"qini": "higher", "qini_baseline": "higher", "qini_diff": "higher"}


@pytest.fixture(autouse=True)
def clear_caches() -> None:
    """
    テストごとに, 読んだ評価と信頼区間のキャッシュを空にする関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    verdict_files.COMPARE_CACHE.clear()
    verdict_files.INTERVAL_CACHE.clear()


def effect_rows(
    case: str, rows: int = 400, split: str = "test"
) -> pd.DataFrame:
    """
    行ごとの効果の表 (学習のスクリプトが書く uplift_effects.csv の 1 つの
    分割) を作る関数

    Parameters
    ----------
    case: str
        good (見積もりの高い行ほど処置で結果が増える), bad (逆), chance (効果は
        どの行にも無いが, Qini 係数はたまたま 0 より大きい)
    rows: int = 400
        行の数
    split: str = "test"
        分割の名前

    Returns
    ----------
    table: pd.DataFrame
        列と並びは uplift_skeleton の write_results と同じ
    """
    rng = np.random.default_rng(4)
    score = rng.uniform(0, 1, rows)
    treatment = rng.integers(0, 2, rows)
    lift = 0.0 if case == "chance" else 0.6
    chance = 0.1 + lift * treatment * (score > 0.5)
    table = pd.DataFrame({
        "customer_id": [f"c{number:04d}" for number in range(rows)],
        "split": split, "effect": -score if case == "bad" else score,
        "treated": 0.5, "control": 0.4, "treatment": treatment,
        "outcome": (rng.uniform(size=rows) < chance).astype(int)
    })

    return table


def qini_of(table: pd.DataFrame) -> float:
    """
    行ごとの効果の表の Qini 係数を返す関数

    Parameters
    ----------
    table: pd.DataFrame
        effect_rows の表

    Returns
    ----------
    qini: float
        Qini 係数
    """
    qini = qini_value(*(
        table[column].to_numpy(dtype=np.float64)
        for column in ("effect", "treatment", "outcome")
    ))

    return qini


def write_run(
    run_dir: Path, tables: list[pd.DataFrame], effects: bool = True
) -> Path:
    """
    効果の見積もりの実験が残す評価と, 行ごとの効果の表を書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    tables: list[pd.DataFrame]
        分割ごとの effect_rows の表
    effects: bool = True
        行ごとの効果の表を書くか

    Returns
    ----------
    run_dir: Path
        実験のディレクトリ
    """
    folder = run_dir / "evaluations"
    folder.mkdir(parents=True, exist_ok=True)
    for table in tables:
        split, qini = table["split"].iloc[0], qini_of(table)
        row = {"rows": len(table), "k": 0.3, "qini": qini,
               "qini_baseline": 0.0, "qini_diff": qini}
        data = {"name": f"uplift_{split}", "split": split, "kind": "table",
                "x": None, "columns": list(row), "rows": [row],
                "baseline": "無作為に配る場合", "guard": False,
                "better": BETTER}
        (folder / f"uplift_{split}.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )
    if effects:
        pd.concat(tables).to_csv(run_dir / "uplift_effects.csv", index=False)

    return run_dir


def qini_table(
    diff: float, ends: Optional[tuple[float, float]], rows: int = 300,
    extra: Optional[dict[str, Any]] = None
) -> Evaluation:
    """
    Qini 係数の差の表を作る関数

    Parameters
    ----------
    diff: float
        無作為に配る場合との差
    ends: Optional[tuple[float, float]]
        差の信頼区間の両端 (None なら列を足さない)
    rows: int = 300
        数えた行の数
    extra: Optional[dict[str, Any]] = None
        足す列

    Returns
    ----------
    evaluation: Evaluation
        テスト用の分割の 1 行の表
    """
    row = {"rows": rows, "qini": diff, "qini_baseline": 0.0,
           "qini_diff": diff, **(extra or {})}
    if ends is not None:
        row["qini_diff_low"], row["qini_diff_high"] = ends
    evaluation = Evaluation(
        name="uplift_test", split="test", kind="table", rows=[row],
        total_rows=1, columns=list(row),
        better={**BETTER, "uplift_at_k_diff": "higher"},
        baseline="無作為に配る場合"
    )

    return evaluation


@pytest.mark.parametrize("diff, ends, level, title, side, chance", [
    (0.1081, (-0.0461, 0.2514), "unclear",
     "比べる相手と差があるとは言えません", "と差があるとは言えません",
     "Qini 係数の差の 95% 信頼区間は -0.0461 から 0.2514 で、0 を含むので、"
     "偶然でも起きる大きさの差です。"),
    (-0.1, (-0.3, 0.05), "unclear", "比べる相手と差があるとは言えません",
     "と差があるとは言えません",
     "Qini 係数の差の 95% 信頼区間は -0.3 から 0.05 で、0 を含むので、"
     "偶然でも起きる大きさの差です。"),
    (0.3, (0.1, 0.5), "good", "比べる相手を上回りました",
     "より良い値でした",
     "Qini 係数の差の 95% 信頼区間は 0.1 から 0.5 で、0 を含まないので、"
     "偶然では起きにくい大きさの差です。"),
    (-0.3, (-0.5, -0.1), "bad", "比べる相手を下回りました",
     "より悪い値でした",
     "Qini 係数の差の 95% 信頼区間は -0.5 から -0.1 で、0 を含まないので、"
     "偶然では起きにくい大きさの差です。"),
    (0.3, None, "good", "比べる相手を上回りました", "より良い値でした",
     DIFF_CHANCE),
    (-0.3, None, "bad", "比べる相手を下回りました", "より悪い値でした",
     DIFF_CHANCE),
])
def test_level_from_interval(
    diff: float, ends: Optional[tuple[float, float]], level: str,
    title: str, side: str, chance: str
) -> None:
    """
    差の信頼区間が 0 を含めば差がはっきりしない判定, 含まなければ差の向きの判定に
    なり, 信頼区間の無い表は差の向きだけで判定することを確かめる関数

    Parameters
    ----------
    diff: float
        無作為に配る場合との差
    ends: Optional[tuple[float, float]]
        差の信頼区間の両端
    level: str
        判定
    title: str
        見出し
    side: str
        文の終わり
    chance: str
        偶然の見込みの文

    Returns
    ----------
    None
    """
    verdict = verdict_of([qini_table(diff, ends)])
    assert (verdict.level, verdict.title) == (level, title)
    assert verdict.text == (
        f"テスト用で数えた Qini 係数は {diff:.4g} で、無作為に配る場合 (0) "
        f"{side}。"
    )
    assert verdict.chance == chance


@pytest.mark.parametrize("rows, diff, ends, level", [
    (29, 0.3, (0.1, 0.5), "unclear"), (30, 0.3, (0.1, 0.5), "good"),
    (29, -0.3, (-0.5, -0.1), "bad"),
])
def test_few_rows_are_not_good(
    rows: int, diff: float, ends: tuple[float, float], level: str
) -> None:
    """
    行が 30 行未満の信頼区間では, 良いと言い切らないことを確かめる関数

    Parameters
    ----------
    rows: int
        数えた行の数
    diff: float
        無作為に配る場合との差
    ends: tuple[float, float]
        差の信頼区間の両端
    level: str
        判定

    Returns
    ----------
    None
    """
    verdict = verdict_of([qini_table(diff, ends, rows)])
    assert verdict.level == level
    assert (verdict.chance == (
        "Qini 係数を数えた行が 29 行と少ないので、差の 95% 信頼区間 (0.1 から "
        "0.5) は目安です。良いと言い切るには 30 行以上必要です。"
    )) is (level == "unclear")


def test_interval_with_other_metrics() -> None:
    """
    信頼区間の無い指標が混ざれば, 偶然の見込みは求めていないと伝え, 判定は最も
    悪い指標で決めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    extra = {"uplift_at_k": 0.2, "uplift_at_k_diff": 0.1}
    verdict = verdict_of([qini_table(0.1, (-0.1, 0.3), extra=extra)])
    assert verdict.level == "unclear" and verdict.chance == DIFF_CHANCE

    # 片方の端だけの信頼区間は使わない
    half = qini_table(0.1, None, extra={"qini_diff_low": -0.1})
    assert verdict_of([half]).level == "good"


@pytest.mark.parametrize("case, level, words", [
    ("chance", "unclear", "0 を含むので"), ("good", "good", "0 を含まない"),
    ("bad", "bad", "0 を含まない"),
])
def test_read_verdict_from_effects(
    tmp_path: Path, case: str, level: str, words: str
) -> None:
    """
    実験のディレクトリから判定を読むと, 行ごとの効果の表から求めた信頼区間で判定
    することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        effect_rows の表の種類
    level: str
        判定
    words: str
        偶然の見込みの文の一部

    Returns
    ----------
    None
    """
    table = effect_rows(case)
    assert (qini_of(table) > 0) is (case != "bad")
    verdict = read_verdict(write_run(tmp_path, [table]))
    assert verdict.level == level and verdict.split == "test"
    assert words in (verdict.chance or "")


def test_interval_uses_judged_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    テスト用があればテスト用の行だけ, 無ければ検証用の行から信頼区間を求め, 変わって
    いない表は数え直さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        数えた回数を数えるため

    Returns
    ----------
    None
    """
    calls: list[str] = []
    original = verdict_files.count_interval

    def counted(content: Optional[bytes], split: str) -> Any:
        calls.append(split)
        return original(content, split)

    monkeypatch.setattr(verdict_files, "count_interval", counted)
    good = effect_rows("good", split="valid")
    run_dir = write_run(tmp_path / "both", [good, effect_rows("chance")])
    for _ in range(2):
        assert read_verdict(run_dir).level == "unclear"
    assert calls == ["test"]

    # 書き直した表は数え直す
    write_run(run_dir, [good, effect_rows("good", 500)])
    assert read_verdict(run_dir).level == "good"
    assert calls == ["test", "test"]
    found = read_verdict(write_run(tmp_path / "valid", [
        effect_rows("chance", split="valid")
    ]))
    assert (found.level, found.split) == ("unclear", "valid")
    assert calls[2:] == ["valid"]


@pytest.mark.parametrize("broken", [
    "missing", "link", "large", "text", "columns", "values", "groups", "rows",
    "other",
])
def test_unusable_effects_fall_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    """
    行ごとの効果の表から信頼区間を求められない実験は, ほかの差の表と同じく差の向き
    だけで判定し, 偶然で起きる見込みは求めていないと伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読む大きさの上限を下げるため
    broken: str
        使えない理由

    Returns
    ----------
    None
    """
    table = effect_rows("chance")
    run_dir = write_run(tmp_path / "run", [table], broken != "missing")
    path = run_dir / "uplift_effects.csv"
    if broken == "link":
        path.rename(tmp_path / "outside.csv")
        os.symlink(tmp_path / "outside.csv", path)
    elif broken == "large":
        monkeypatch.setattr(verdict_files, "MAX_EFFECTS_BYTES", 1000)
    elif broken == "text":
        path.write_bytes(b"\xff\xfe\x00")
    elif broken != "missing":
        changed = {
            "columns": table.drop(columns="treatment"),
            "values": table.assign(outcome="yes"),
            "groups": table.assign(treatment=1),
            # 書いている途中の表と, 別の学習の表
            "rows": table.iloc[:-1],
            "other": table.assign(effect=table["effect"].to_numpy()[::-1]),
        }[broken]
        changed.to_csv(path, index=False)
    verdict = read_verdict(run_dir)
    assert verdict.level == "good" and verdict.chance == DIFF_CHANCE


def test_note_interval_keeps_given(tmp_path: Path) -> None:
    """
    評価を自分で読んだ側が渡しても read_verdict と同じ信頼区間を足し, 元の評価と
    関係のない評価は変えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = effect_rows("chance")
    run_dir = write_run(tmp_path, [table])
    given = [qini_table(qini_of(table), None, len(table)), Evaluation(
        name="group_stability", split="test", kind="table",
        rows=[{"ari": 0.9, "ari_diff": 0.1}], total_rows=1,
        columns=["ari", "ari_diff"], better={"ari": "higher"}
    )]
    noted = note_interval(given, run_dir)
    assert noted[1] is given[1]
    assert "qini_diff_low" not in given[0].rows[0]
    assert verdict_of(noted[:1]) == read_verdict(run_dir)
    assert note_interval(given[1:], run_dir) == given[1:]


def test_qini_value_matches_found() -> None:
    """
    Qini 係数の数え方が, 学習のスクリプトが使う ML-Found と同じことを確かめる関数
    (同点, 額の結果, 片方のグループから始まる並びを含む)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pytest.importorskip("torch")
    found = pytest.importorskip("ml_found")
    rng = np.random.default_rng(0)
    for rows in (2, 7, 60, 500):
        for digits in (1, 12):
            scores = np.round(rng.normal(size=rows), digits)
            treatment = rng.permutation(np.arange(rows) % 2).astype(float)
            for outcome in (rng.integers(0, 2, rows).astype(float),
                            rng.normal(10, 2, rows)):
                assert qini_value(scores, treatment, outcome) == (
                    pytest.approx(found.qini_coefficient(
                        scores, treatment, outcome
                    ), abs=1e-9)
                )


def test_interval_is_repeatable(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    同じ表なら同じ信頼区間になり, 選び直しの少ない大きい表では正規近似の信頼区間に
    なることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        選び直す回数を減らすため

    Returns
    ----------
    None
    """
    table = effect_rows("good")
    values = [table[column].to_numpy(dtype=np.float64)
              for column in ("effect", "treatment", "outcome")]
    first = qini_interval(*values)
    assert first == qini_interval(*values)
    assert (first["method"], first["draws"]) == ("percentile", 1000)
    assert 0 < first["low"] < qini_of(table) < first["high"]
    monkeypatch.setattr(intervals, "CELLS", 400 * 60)
    near = qini_interval(*values)
    assert (near["method"], near["draws"]) == ("normal", 60)
    assert near["low"] == pytest.approx(first["low"], abs=0.05)
    assert near["high"] == pytest.approx(first["high"], abs=0.05)
