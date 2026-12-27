"""
「量を決める」の損得と今ある量を列の名前で書いた課題で, 学習のスクリプトが
行ごとの損得で損の差の表を書くことを確かめるテスト
"""
from pathlib import Path
from typing import Any

import pytest

from ml_quest.skeleton import payoff_columns, payoff_name, quantity_costs
from ml_quest.verdict import KIND_NAMES, has_current_row, verdict_of
from ml_quest.verdict_files import read_verdict

from test_failed_evaluations import AMOUNT, ROWS, run_script, tables_of
from test_missing_evaluations import table
from test_uncounted_payoff import exported

# 行ごとに違う, 足りない損, 余る損, 今ある量の列
NAMED = {"type": "quantity", "under_cost": "loss", "over_cost": "waste",
         "stock": "kept", "step": 10}
PLANNED = {"type": "column", "column": "planned"}


def varied(frame: Any) -> Any:
    """
    会員の表に, 余る損と今ある量の列を足し, 使えない値を混ぜる関数

    Parameters
    ----------
    frame: Any
        会員の表

    Returns
    ----------
    changed: Any
        loss が空の行, waste が負の行, kept が空の行, planned が空の行が
        ある表
    """
    import numpy as np
    rng = np.random.default_rng(3)
    changed = frame.assign(
        loss=rng.choice([50.0, 900.0], ROWS),
        waste=rng.choice([40.0, 1000.0], ROWS),
        kept=rng.integers(0, 7, ROWS) * 10.0
    )
    for number, (column, value) in enumerate((
        ("loss", None), ("waste", -1), ("kept", None), ("planned", None)
    )):
        changed.loc[changed.index % 20 == number, column] = value

    return changed


def placed(goals: Any, row: Any) -> float:
    """
    ありうる値の 1 % から 99 % の点から, 1 行の置く量を決める関数

    Parameters
    ----------
    goals: Any
        小さい順の 99 個の点
    row: Any
        loss, waste, kept の列を持つ行

    Returns
    ----------
    level: float
        損の比の点を刻み 10 で挟む 2 つの量のうち, 損の平均の小さい方
    """
    def loss(level: float) -> float:
        return sum(row.loss * max(value - level, 0)
                   + row.waste * max(level - value, 0) for value in goals)

    ratio = round(100 * row.loss / (row.loss + row.waste))
    goal = goals[min(max(ratio, 1), 99) - 1]
    low = max((goal - row.kept) // 10, 0) * 10 + row.kept
    level = min((low, max(low, low + 10 if goal > low else low)), key=loss)

    return level


@pytest.mark.parametrize("form", ["point", "distribution"])
def test_matches_inference(
    tmp_path: Path, monkeypatch: Any, form: str
) -> None:
    """
    損得と今ある量の値が全て分かる行だけで, 推論の段階と同じ置く量の損を
    数え, 予測を使わずに決める場合と今のやり方の損と比べることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    form: str
        出力の形 (点の予測か分布)

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    answers = {**AMOUNT, "action.decision": NAMED, "action.current": PLANNED}
    if form == "distribution":
        answers["ml.parts.0.output"] = form
    module, project = exported(tmp_path, answers, varied)
    if form == "distribution":
        # 分布の出力の大きさは, 学ぶ水準の数 (3 つ)
        spec = project / "models" / "model.yaml"
        spec.write_text(spec.read_text(encoding="utf-8").replace(
            "out_features: 1", "out_features: 3"
        ), encoding="utf-8")

    # 足りない損が 0 の行は, 推論の段階と同じく足さない
    level = module.placed_levels(np.tile(np.arange(101.0, 200.0), (2, 1)), {
        "under_cost": np.array([0.0, 3.0]), "over_cost": np.ones(2),
        "stock": np.full(2, 20.0)
    })
    assert level[0] == 20 and level[1] > 100

    code, run = run_script(module, project, monkeypatch)
    assert code == 0
    rows = tables_of(run)["decision_test"]
    assert [row["trivial_kind"] for row in rows] == [
        "no_prediction", "current"
    ]

    # 推論の段階が元の表の行に決める量 (会員は months の値で見分ける)
    import ml_eda
    import ml_inference
    frames = ml_eda.load_dataset(project / "outputs" / "dataset").frames
    source = pd.read_csv(tmp_path / "members.csv")
    bundle = ml_inference.load_bundle(run / "inference")
    decided = ml_inference.decide(
        bundle, ml_inference.predict(bundle, source), NAMED
    )["frame"]
    known = (source["loss"].notna() & (source["waste"] >= 0)
             & source["kept"].notna())
    test = source["months"].isin(frames["test"]["months"])
    assert test.sum() == len(frames["test"]) and (~known & test).any()
    assert decided.loc[known, "level"].notna().all()
    assert decided.loc[~known, "level"].isna().all()

    def losses(level: Any, part: Any) -> Any:
        return (part["loss"] * np.maximum(part["amount"] - level, 0)
                + part["waste"] * np.maximum(level - part["amount"], 0))

    part = source[known & test]
    model = losses(decided.loc[part.index, "level"], part)
    learned = source.loc[source["months"].isin(frames["train"]["months"]),
                         "amount"]
    goals = np.percentile(learned, np.arange(1, 100))
    rival = losses(np.array([placed(goals, row)
                             for row in part.itertuples()]), part)
    first, second = rows
    assert (first["rows"], first["split_rows"]) == (len(part), test.sum())
    assert first["value"] == pytest.approx(model.sum(), rel=1e-4)
    assert first["trivial_value"] == pytest.approx(rival.sum(), rel=1e-4)
    assert first["trivial_answer"] is None
    left = ("損得と今ある量の列 (loss、waste、kept) の値が無いか、使えない"
            "値の行")
    assert first["left_out"] == left

    # 今のやり方は, 値の分かる行だけ. 今ある量より少なければ今ある量
    part = part[part["planned"].notna()]
    base = losses(np.maximum(part["planned"], part["kept"]), part)
    assert (second["rows"], second["split_rows"]) == (len(part), test.sum())
    assert second["value"] == pytest.approx(model[part.index].sum(),
                                            rel=1e-4)
    assert second["trivial_value"] == pytest.approx(base.sum(), rel=1e-4)
    assert second["left_out"].startswith(f"{left}と、")

    verdict = read_verdict(run)
    assert (verdict.level, verdict.measure) == ("good", "decision")
    assert "損得と今ある量の値が分かるテスト用の" in verdict.text


@pytest.mark.parametrize("learns", [True, False])
def test_rule_alone_is_not_good(
    tmp_path: Path, monkeypatch: Any, learns: bool
) -> None:
    """
    何も学べていないモデルは, 行ごとの損に合わせて量を変えるだけでは緑に
    ならず, 学べたモデルは緑になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具
    learns: bool
        特徴量から量を当てられる表か

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")

    def change(frame: Any) -> Any:
        changed = varied(frame)
        if not learns:
            rng = np.random.default_rng(9)
            changed["signal"] = rng.permutation(changed["signal"])
        return changed

    module, project = exported(
        tmp_path, {**AMOUNT, "action.decision": NAMED}, change
    )
    code, run = run_script(module, project, monkeypatch)
    verdict = read_verdict(run)
    assert code == 0 and verdict.measure == "decision"
    assert (verdict.level == "good") == learns

    # 見出しと文は, いつも同じ行動をとる相手とは言わない
    name = KIND_NAMES["no_prediction"]
    assert name in verdict.title and f"{name}とだけ比べて" in verdict.text
    assert "同じ行動" not in f"{verdict.title}{verdict.text}"


def test_only_stock_is_named(tmp_path: Path, monkeypatch: Any) -> None:
    """
    今ある量だけを列の名前で書いた課題は, 目指す点がどの行も同じなので, 常に
    学習用の分位点を答える場合と比べることを確かめる関数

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
    module, project = exported(tmp_path, {**AMOUNT, "action.decision": {
        "type": "quantity", "under_cost": 3, "over_cost": 1, "stock": "kept"
    }}, varied)
    code, run = run_script(module, project, monkeypatch)
    row, = tables_of(run)["decision_test"]
    assert code == 0 and row["trivial_kind"] == "constant"
    assert row["trivial_name"].startswith("常に学習用データの 75% 分位点 (")
    assert row["trivial_answer"] is not None
    assert row["left_out"] == "今ある量の列 (kept) の値が無いか、使えない値の行"
    assert read_verdict(run).level == "good"


def test_named_columns() -> None:
    """
    「量を決める」で列の名前で書いた項目を, 書いた順に重なりなしで返し, 呼び
    方を書いた項目に合わせることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert payoff_columns(NAMED) == ["loss", "waste", "kept"]
    assert payoff_name(NAMED) == "損得と今ある量"
    stock = {**NAMED, "under_cost": 3, "over_cost": 1}
    assert (payoff_columns(stock), payoff_name(stock)) == (
        ["kept"], "今ある量"
    )
    same = {"type": "quantity", "under_cost": "loss", "over_cost": "loss"}
    assert (payoff_columns(same), payoff_name(same)) == (["loss"], "損得")

    # 全て数の課題と, 刻みを列の名前で書いた課題 (推論の段階も読まない)
    assert payoff_columns({**stock, "stock": 2}) is None
    assert quantity_costs({**NAMED, "step": "loss"}) is None
    assert payoff_columns({**NAMED, "step": "loss"}) is None


def test_rule_row_is_not_current() -> None:
    """
    予測を使わずに決める場合の行を, 今のやり方と比べた行とみなさないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    row = {"rows": 9, "trivial_kind": "no_prediction",
           "trivial_answer": None,
           "trivial_name": "予測を使わずにいつもの量の分布だけで決める場合"}
    assert not has_current_row(table("decision_test", [row]))
    assert has_current_row(table("decision_test", [
        row, {**row, "trivial_kind": "current"}
    ]))


def test_left_rows_are_not_told_as_current() -> None:
    """
    予測を使わずに決める場合とだけ, 値の分かる行で比べた判定が, 今のやり方と
    比べたと言わないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    left = "損得の列 (short) の値が無いか、使えない値の行"
    row = {
        "rows": 80, "value": 800.0, "trivial_value": 1600.0,
        "trivial_name": "予測を使わずにいつもの量の分布だけで決める場合",
        "trivial_kind": "no_prediction", "diff_mean": -10.0, "diff_sd": 1.0,
        "diff_counts": [[-9.0, 40], [-11.0, 40]], "better": "lower",
        "unit": "件", "where": "損得の値が分かるテスト用の",
        "split_rows": 100, "left_out": left,
    }
    verdict = verdict_of([table("decision_test", [row])])
    assert verdict.level == "good"
    assert verdict.text.endswith(
        "損得は、テスト用の 100 件のうち、80 件で数えました。数えていない 20 "
        f"件は、{left}です。"
    )
    assert "今のやり方とは" not in verdict.text
