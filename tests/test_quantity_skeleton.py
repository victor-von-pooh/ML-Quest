import json
from pathlib import Path
import sys

import pytest

from ml_quest import answer
from ml_quest.evaluation_names import EVALUATION_COLUMN_NAMES
from ml_quest.skeleton import quantity_costs
from ml_quest.verdict_files import read_verdict

# 会員の表の作り方と学習の呼び方は, 結果の良し悪しの判定のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trivial_skeleton import (  # noqa: E402
    DECISION_COLUMNS, TRAINING, member_problem, read_decision, train_project
)

# 量を決める損得 (足りない損 3, 余る損 1 で τ = 0.75. 刻みは 10)
DECISION = {"type": "quantity", "under_cost": 3, "over_cost": 1,
            "step": 10}


@pytest.mark.parametrize("decision, expected", [
    (DECISION, {"under_cost": 3.0, "over_cost": 1.0, "stock": 0.0,
                "step": 10.0}),
    ({"type": "quantity", "under_cost": 2, "over_cost": 1, "stock": 5},
     {"under_cost": 2.0, "over_cost": 1.0, "stock": 5.0, "step": 1.0}),
    ({"type": "quantity", "under_cost": "loss", "over_cost": 0},
     {"under_cost": "loss", "over_cost": 0.0, "stock": 0.0, "step": 1.0}),
    ({"type": "quantity", "under_cost": 1, "over_cost": 1,
      "stock": "stock"},
     {"under_cost": 1.0, "over_cost": 1.0, "stock": "stock", "step": 1.0}),
    ({"type": "quantity", "under_cost": 0, "over_cost": 0,
      "stock": "stock"}, None),
    ({"type": "quantity", "under_cost": "loss"}, None),
    ({"type": "quantity", "under_cost": 0, "over_cost": 0}, None),
    ({"type": "quantity", "under_cost": 1, "over_cost": 1, "step": 0},
     None),
    ({"type": "triage", "miss_cost": 1, "false_alarm_cost": 1}, None),
    (None, None),
])
def test_quantity_costs(decision: dict, expected: dict) -> None:
    """
    量の損の差の表を書くのは, 量を決める型で損得が決まるときだけで, 列の
    名前で書いた損得と今ある量は列の名前のまま返すことを確かめる関数

    Parameters
    ----------
    decision: dict
        受け渡しの推論の意思決定
    expected: dict
        書き出す損得 (書かないなら None)

    Returns
    ----------
    None
    """
    assert quantity_costs(decision) == expected


@pytest.mark.parametrize("form", ["point", "distribution"])
def test_decision_table_quantity(tmp_path: Path, form: str) -> None:
    """
    量を決める型の回帰のテンプレートが, 推論の段階 (ML-Inference の decide) と
    同じ置く量で損の差の表を書き, 判定がその表で決まることを確かめる
    関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        出力の形 (点の予測か分布)

    Returns
    ----------
    None
    """
    # 月の料金を量として決める (点の予測は今のやり方を続けた月の数の列で)
    for name in TRAINING:
        pytest.importorskip(name)
    np = pytest.importorskip("numpy")
    import torch
    from ml_eda import load_dataset
    import ml_inference

    problem = answer(member_problem(tmp_path, "regression"),
                     "action.decision", DECISION)
    outputs = None
    if form == "distribution":
        problem = answer(problem, "ml.parts.0.output", "distribution")
        outputs = 3
    else:
        problem = answer(problem, "action.current",
                         {"type": "column", "column": "months"})
    project = tmp_path / "project"
    run = train_project(problem, project, 0.2,
                        ["trainer.epochs=20", "optimizer.params.lr=0.05"],
                        outputs)
    script = (project / "train.py").read_text(encoding="utf-8")
    assert "from ml_inference.decision import" in script

    # 推論パッケージが同じ行で決める置く量と, その損
    dataset_dir = project / "outputs" / "dataset"
    _, y = load_dataset(dataset_dir).tensors("test")
    _, y_train = load_dataset(dataset_dir).tensors("train")
    bundle = ml_inference.load_bundle(run / "inference")
    table = ml_inference.predict(bundle, {"dataset": str(dataset_dir),
                                          "split": "test"})
    decided = ml_inference.decide(bundle, table, DECISION)
    level = decided["frame"]["level"].to_numpy(dtype=float)
    actual = y.double().numpy()
    losses = (3 * np.maximum(actual - level, 0)
              + np.maximum(level - actual, 0))

    # 1 行目は常に学習用の 75% 点を答える相手
    rows = read_decision(run, "test", DECISION_COLUMNS + ["trivial_answer"])
    first = rows[0]
    answer_value = float(np.percentile(y_train.double().numpy(), 75))
    rival = 10 * np.maximum(np.round(answer_value / 10), 0)
    rival_losses = (3 * np.maximum(actual - rival, 0)
                    + np.maximum(rival - actual, 0))
    assert first["rows"] == len(actual)
    assert first["value"] == pytest.approx(float(losses.sum()), rel=1e-6)
    assert first["trivial_name"] == (
        f"常に学習用データの 75% 分位点 ({answer_value:.4g}) を答える場合"
    )
    assert first["trivial_answer"] == pytest.approx(answer_value, rel=1e-12)
    # 評価のタブの見出しに名前の無い列を書かない
    for row in rows:
        assert set(row) <= set(EVALUATION_COLUMN_NAMES["decision"])
    assert first["trivial_value"] == pytest.approx(
        float(rival_losses.sum()), rel=1e-9
    )
    assert first["diff_mean"] == pytest.approx(
        float((losses - rival_losses).mean()), rel=1e-6, abs=1e-6
    )
    assert first["better"] == "lower" and first["unit"] == "人"
    if first["diff_counts"] is not None:
        counts = json.loads(first["diff_counts"])
        assert sum(count for _, count in counts) == len(actual)

    # 点の予測は今のやり方 (列の値を置いた量) も同じ行で比べる
    if form == "point":
        assert len(rows) == 2
        assert rows[1]["trivial_name"].startswith("今のやり方")
        assert rows[1]["value"] == pytest.approx(first["value"], rel=1e-6)
        assert rows[1]["trivial_answer"] is None
    else:
        assert len(rows) == 1

    # 判定は損の差の表で決める
    verdict = read_verdict(run)
    assert verdict.measure == "decision"
    assert verdict.level in ("good", "unclear", "bad")
    assert verdict.text is not None
    assert verdict.text.startswith("問題の設定で決めた損得で数えると、")
    assert torch.isfinite(y).all()
