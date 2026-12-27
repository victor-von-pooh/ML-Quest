"""
目的変数を元の単位に戻す決まりが, 学習のスクリプトと推論パッケージで同じこと
と, 元の値に戻せない手順の後の値を, 元の単位と書かないことのテスト
"""
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from ml_quest import ORIGINAL_UNIT, REBUILT_UNIT, target_error_unit

from test_same_rows import (
    constant_model, exported, judged, order_problem, write_orders
)
from test_trivial_skeleton import TRAINING

# ML-EDA に後から登録する, 値を半分にする手順の名前
HALVED = "halved"


def on_column(op: str, column: str) -> dict:
    """
    データセットのレシピと同じ形の, 1 つの列にかけた手順を作る関数

    Parameters
    ----------
    op: str
        手順の名前
    column: str
        値を変える列 (条件で列を作る手順は, 作る列)

    Returns
    ----------
    spec: dict
        手順 (standardize と minmax は, 引いた値 0.2 と割った値 0.5)
    """
    if op == "condition":
        return {"op": op, "column": "other", "compare": ">", "value": 1,
                "name": column}
    if op == "filter_rows":
        return {"op": op, "column": column, "compare": ">", "value": 1}
    state: dict[str, Any] = {"columns": [column]}
    if op in ("standardize", "minmax"):
        state["values"] = {column: [0.2, 0.5]}
    spec = {"op": op, "columns": [column], "state": state}

    return spec


@pytest.mark.parametrize("recipe, names, lead", [
    ({"target": "y"}, ["y"], None),
    ({"target": "y", "targets": ["y", "z"]}, ["y", "z"], None),
    ({"target": "y"}, ["y"], {"op": "lead", "horizon": 2}),
    ({"target": "y"}, ["y_lead1", "y_lead2"],
     {"op": "lead", "horizon": 2, "mode": "range"}),
])
def test_same_rule_as_bundle(
    tmp_path: Path, recipe: dict, names: list[str], lead: Optional[dict]
) -> None:
    """
    ML-EDA の全ての手順と後から登録した手順のどの組でも, 学習のスクリプトと
    推論パッケージが, 目的変数を同じ値に戻し, 戻せない手順も同じに分ける
    ことを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    同じ決まりを ML-Inference の target_unit.py にも書いているので, 片方だけを
    変えると落ちる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    recipe: dict
        レシピの, 目的変数の列
    names: list[str]
        正解の列
    lead: Optional[dict]
        先へずらす手順 (None なら無し)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    rule = pytest.importorskip("ml_inference.target_unit")
    from ml_eda import STEPS

    write_orders(tmp_path)
    module, _ = exported(order_problem(tmp_path, "regression"),
                         tmp_path / "project")
    values = module.torch.tensor([0.5, 1.0, 2.0], dtype=module.torch.float64)
    ops = [op for op in STEPS if op != "lead"] + [HALVED]
    differ, rebuilt = [], set()
    for first, second in itertools.product(ops, repeat=2):
        # 先へずらす手順より前は元の目的変数に, 後は最初の正解の列にかける
        steps = [on_column("log", recipe["target"]),
                 on_column(first, recipe["target"]),
                 *([lead] if lead else []), on_column(second, names[0]),
                 on_column("minmax", names[-1])]
        dataset = SimpleNamespace(recipe={**recipe, "steps": steps})
        for name in names:
            found = module.undone(dataset, name, values).numpy()
            wanted = rule.original_unit(dataset.recipe, values.numpy(), name)
            lost = bool(rule.unrestorable_steps(dataset.recipe, [name]))
            unit = module.value_unit(dataset, name)
            if found.tolist() != pytest.approx(wanted.tolist()) or unit != (
                REBUILT_UNIT if lost else ORIGINAL_UNIT
            ):
                differ.append((first, second, name))
            rebuilt |= {first} if lost and first == second else set()
    assert differ == []
    assert rebuilt == {"condition", "label_encode", HALVED}


@pytest.mark.parametrize("ops, value", [
    (("log", "label_encode"), 9.0), (("log", HALVED), 1.2),
    (("minmax", HALVED, "log"), 0.3),
])
def test_rebuilt_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ops: tuple, value: float
) -> None:
    """
    元の値に戻せない手順をかけた目的変数は, その手順の後の値で誤差を数え,
    元の単位と書かず, 今のやり方とも比べないことを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        手順の登録を元に戻す道具
    ops: tuple
        目的変数にかける手順
    value: float
        モデルがどの行にも返す, データセットの単位の値

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    from ml_eda import STEPS, Step

    np = pytest.importorskip("numpy")
    monkeypatch.setitem(STEPS, HALVED, Step(
        name=HALVED, description="半分にする", params={"columns": "列"},
        fit=None, apply=lambda frame, params, state: frame.assign(
            **{name: frame[name] / 2 for name in params["columns"]}
        ),
    ))
    write_orders(tmp_path)
    module, dataset = exported(
        order_problem(tmp_path, "regression"), tmp_path / "project",
        tuple({"op": op, "columns": ["amount"]} for op in ops)
    )
    verdict, tables = judged(module, dataset, tmp_path / "run", value)

    # 最後の対数だけは戻し, 作り直す手順より前の手順は戻さない
    saved = dataset.frames["test"]["amount"].to_numpy(dtype="float64")
    after = np.expm1 if ops[-1] == "log" else np.asarray
    error = float(np.abs(after(value) - after(saved)).mean())
    rows = tables["target_errors_test"]
    assert rows[0]["mae"] == pytest.approx(error, rel=1e-5)
    assert rows[0]["value_unit"] == target_error_unit(rows) == REBUILT_UNIT
    table = json.loads(next(
        (tmp_path / "run" / "evaluations").glob("target_errors_test.json")
    ).read_text(encoding="utf-8"))
    assert f"正解の列ごとに{REBUILT_UNIT}で数えた値" in table["description"]
    assert ORIGINAL_UNIT not in table["description"]

    # 元のデータの値で書いてある今のやり方とは比べない
    assert "baseline_test" not in tables
    changed = [module.STEP_NAMES.get(op, op) for op in ops
               if op in ("label_encode", HALVED)]
    assert tables["current_untested"][0]["reason"].endswith(
        f"元に戻せません (値を変えた手順: {changed[0]})。"
    )

    # train.log に書くテスト用の MAE も同じ値
    log: list = []
    module.evaluate_test(constant_model(module, dataset, value), dataset,
                         SimpleNamespace(logger=SimpleNamespace(
                             info=log.append
                         )), 0.0, 1.0)
    assert log == [f"テスト用の MAE: {rows[0]['mae']:,.4f}"]
