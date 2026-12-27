import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from ml_quest import (
    ORIGINAL_UNIT, answer, attach_data, example_problem, make_project,
    recipe_from, target_error_unit
)
from ml_quest.verdict import UNCOUNTED_SAME
from ml_quest.verdict_files import read_verdict

from test_assembly import fake_experiment, load_script
from test_trivial_skeleton import TRAINING

# 会員の表の行の数 (検証用とテスト用は 2 割ずつの 120 行)
ROWS = 600

# 今のやり方の値を空にする行
BLANKS = range(0, ROWS, 7)


def write_orders(root: Path) -> Any:
    """
    学習に使う列の値が同じ行がいくつもある, 会員の表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    frame: pd.DataFrame
        書いた表 (member_id は行の番号の文字. 学習に使う plan と months は 6 通り.
        amount は目的の値, planned は今のやり方の値で, どちらも同じ特徴の
        行の間で違う)
    """
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(3)
    months = rng.integers(1, 4, ROWS)
    amount = rng.integers(1, 5, ROWS) * 10.0 + months
    frame = pd.DataFrame({
        "member_id": [f"r{number}" for number in range(ROWS)],
        "plan": rng.choice(["a", "b"], ROWS), "months": months,
        "amount": amount, "planned": amount + rng.integers(-9, 10, ROWS),
        "called": rng.choice(["yes", "no"], ROWS),
        "save_value": rng.integers(1, 9, ROWS) * 100,
        "churned": rng.choice(["yes", "no"], ROWS, p=[0.4, 0.6]),
    })
    frame.to_csv(root / "orders.csv", index=False)

    return frame


def order_problem(root: Path, task: str, payoff: bool = False) -> dict:
    """
    会員の表を入れ, 今のやり方を列で書いた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        write_orders で書いた場所
    task: str
        classification (解約するか. 今のやり方は called) か regression
        (量. 今のやり方は planned)
    payoff: bool = False
        見逃しの損を save_value の列で書くか

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = attach_data(example_problem("解約の引き止め"),
                          str(root / "orders.csv"),
                          copy_to=str(root / "copies"))
    answers = [("information.known", ["plan", "months"])]
    if task == "regression":
        answers += [("ml.parts.0.task", "regression"),
                    ("ml.parts.0.output", "value"),
                    ("ml.parts.0.target.column", "amount"),
                    ("ml.parts.0.evaluation.metric", "mae")]
    else:
        answers.append(("ml.parts.0.evaluation.metric", "accuracy"))
    for key, value in answers:
        problem = answer(problem, key, value)
    column = "planned" if task == "regression" else "called"
    problem["action"]["current"] = {"type": "column", "column": column}
    problem["action"]["decision"] = {
        "type": "quantity", "under_cost": 3, "over_cost": 1
    } if task == "regression" else {
        "type": "triage", "miss_cost": "save_value" if payoff else 500,
        "false_alarm_cost": 200,
    }

    return problem


def exported(
    problem: dict, project: Path, steps: tuple = (), kept: tuple = ()
) -> tuple[Any, Any]:
    """
    学習のスクリプトとデータセットを書き出し, 学習せずに読む関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        プロジェクトを書き出す場所
    steps: tuple = ()
        レシピに足す手順 (先へずらす手順は, 値を学ぶ手順の前に置く)
    kept: tuple = ()
        データセットに残す, 学習に使わない列

    Returns
    ----------
    found: tuple[Any, Any]
        train.py のモジュールとデータセット
    """
    eda = pytest.importorskip("ml_eda")
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    target = problem["ml"]["parts"][0]["target"]["column"]
    used = ["plan", "months", target, *kept]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    recipe["steps"] = [
        {"op": "drop_columns",
         "columns": [name for name in data.frame if name not in used]},
        *(step for step in steps if step["op"] == "lead"),
        {"op": "one_hot", "columns": ["plan"]},
        *(step for step in steps if step["op"] != "lead"),
    ]
    recipe["split"] = {**recipe["split"], "valid": 0.2, "test": 0.2}
    folder = project / "outputs" / "dataset"
    eda.export_dataset(data, recipe, folder, overwrite=folder.exists())
    module = load_script(project, f"same_{project.name}_{len(kept)}")
    found = (module, eda.load_dataset(folder))

    return found


def constant_model(module: Any, dataset: Any, value: float) -> Any:
    """
    どの行にも同じ値を返すモデルを作る関数

    Parameters
    ----------
    module: Any
        学習のスクリプト
    dataset: Any
        データセット
    value: float
        返す値 (分類は当たりのクラスの点)

    Returns
    ----------
    model: Any
        全結合 1 層のモデル
    """
    outputs = len(dataset.info["classes"]) or 1
    model = module.nn.Linear(len(dataset.features), outputs)
    module.nn.init.zeros_(model.weight)
    module.nn.init.zeros_(model.bias)
    with module.torch.no_grad():
        model.bias[-1] = value

    return model


def judged(
    module: Any, dataset: Any, run: Path, value: float, log: Optional[list]
    = None
) -> tuple[Any, dict[str, list]]:
    """
    学習した後の評価だけを動かし, 判定と評価の表を返す関数

    Parameters
    ----------
    module: Any
        学習のスクリプト
    dataset: Any
        データセット
    run: Path
        評価の表を書くディレクトリ
    value: float
        モデルがどの行にも返す値 (constant_model)
    log: Optional[list] = None
        train.log に書く文を足す並び

    Returns
    ----------
    found: tuple[Any, dict[str, list]]
        判定と, 評価の表の名前から行
    """
    experiment = fake_experiment(run)
    if log is not None:
        experiment.logger = SimpleNamespace(info=log.append)
    # 回帰は, 学習のスクリプトと同じように目的の値の中心を足して値にする
    _, y_train = dataset.tensors("train")
    center = 0.0 if dataset.info["classes"] else y_train.double().mean().item()
    model = constant_model(module, dataset, value - center)
    current = module.compare_baseline(model, dataset, experiment, center, 1.0)
    module.save_trivial(model, dataset, experiment, y_train, center, 1.0,
                        current)
    tables = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))["rows"]
        for path in (run / "evaluations").glob("*.json")
    }
    found = (read_verdict(run), tables)

    return found


@pytest.mark.parametrize("name, reads", [
    ("図形の写真の仕分け (自前の学習)", False), ("総菜を作る量", False),
    ("解約の引き止め", False), ("表", True),
])
def test_imports_for_rows(tmp_path: Path, name: str, reads: bool) -> None:
    """
    元のデータの行と比べる課題の学習のスクリプトだけが, 手順をかけ直す関数を
    読み込み, どの課題でも使わない名前を読み込まないことを確かめる関数
    (データのある問題は, ML-EDA が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        例題の名前 (「表」は, データのある会員の表の問題)
    reads: bool
        元のデータの行と比べる課題か

    Returns
    ----------
    None
    """
    if reads:
        pytest.importorskip("ml_eda")
        write_orders(tmp_path)
        problem = order_problem(tmp_path, "classification")
    else:
        problem = example_problem(name)
    make_project(problem, tmp_path / "project", accept_errors=True)
    tree = ast.parse((tmp_path / "project" / "train.py").read_text(
        encoding="utf-8"
    ))
    imported = {
        (alias.asname or alias.name).split(".")[0]
        for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

    assert imported <= used
    assert ("prepare" in imported) is reads


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_repeated_rows(tmp_path: Path, task: str) -> None:
    """
    学習に使う列と目的の値が同じ行がいくつもあっても, 分割の全ての行に,
    元のデータの同じ行の今のやり方の値を引くことを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    task: str
        タスク

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path).set_index("member_id")
    problem = order_problem(tmp_path, task)
    module, dataset = exported(problem, tmp_path / "project")

    # 正しい行は, 行の番号の列を残して書き出した同じ分割から
    _, marked = exported(problem, tmp_path / "marked", kept=("member_id",))
    verdict, tables = judged(module, dataset, tmp_path / "run", 20.0)
    found, left_out = module.current_rows(
        dataset, fake_experiment(tmp_path / "again")
    )
    column, target = (("planned", "amount") if task == "regression"
                      else ("called", "churned"))
    for split in ("valid", "test"):
        rows = raw.loc[marked.frames[split]["member_id"]]
        assert len(rows) == 120 and left_out[split] is None
        wanted = rows[column] if task == "regression" else (
            (rows[column] == "yes").astype(float)
        )
        assert found[split].tolist() == wanted.tolist()

    # 評価の表の値は, 元の表から数えた値. 全ての行で比べたので断りは無い
    current = tables["trivial_test"][-1]
    assert current["trivial_kind"] == "current" and current["rows"] == 120
    assert current["trivial_value"] == pytest.approx(
        (rows[column] - rows[target]).abs().mean() if task == "regression"
        else (rows[column] == rows[target]).mean()
    )
    assert "split_rows" not in current
    assert "のうち、" not in verdict.text and "いない" not in verdict.text


@pytest.mark.parametrize("case, gap", [
    ("value", "学習用の列「months」の値が違います"),
    ("order", "の値が違います"), ("added", "行です"),
    ("dropped", "同じ手順をかけられません"),
])
def test_changed_source(tmp_path: Path, case: str, gap: str) -> None:
    """
    データセットを書き出した後に元のデータが変わっていれば, 近い行を探さず
    に, 比べないことと理由と次にすることを判定の文に出すことを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        元のデータの変え方 (学習に使う 1 つの値, 行の順, 行の追加, 学習に
        使う列の削除)
    gap: str
        違いの文に入る言葉

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    pd = pytest.importorskip("pandas")
    raw = write_orders(tmp_path)
    module, dataset = exported(order_problem(tmp_path, "classification"),
                               tmp_path / "project")
    if case == "value":
        kept = dataset.frames["train"]
        same = raw[raw["months"] == kept["months"].iloc[0]].index
        raw.loc[same, "months"] = 9
    elif case == "order":
        raw = raw.sample(frac=1.0, random_state=0)
    elif case == "added":
        raw = pd.concat([raw, raw.tail(10)])
    else:
        raw = raw.drop(columns="plan")
    raw.to_csv(module.DATA_FILE, index=False)

    log: list = []
    verdict, tables = judged(module, dataset, tmp_path / "run", 1.0, log)
    assert "baseline_test" not in tables
    assert [row["trivial_kind"] for row in tables["trivial_test"]] == [
        "constant", "constant"
    ]
    row = tables["current_untested"][0]
    assert "元のデータ (orders.csv) から作り直した表が、データセット" in (
        row["reason"]
    )
    assert gap in row["reason"]
    assert "pandas か ML-EDA のバージョンが違うためです。" in row["reason"]
    assert row["next"] == module.REWRITE + module.SAME_VERSION
    assert verdict.text.endswith(row["reason"] + row["next"])
    assert verdict.metric_verdict.text.endswith(row["next"])
    assert "いつも同じ行動をとる場合とだけ比べています。" in verdict.text
    assert any(row["reason"] in line for line in log)


def test_wrong_dataset(tmp_path: Path) -> None:
    """
    元のデータが無いか, 目的変数が問題の設定と違えば, 比べないことと理由と
    次にすることを判定の文に出すことを確かめる関数 (PyTorch と段階の
    ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    write_orders(tmp_path)
    module, dataset = exported(order_problem(tmp_path, "regression"),
                               tmp_path / "project")
    target, module.TARGET = module.TARGET, "別の列"
    verdict, tables = judged(module, dataset, tmp_path / "target", 20.0)
    assert "baseline_test" not in tables
    assert (f"データセットの目的変数 ({target}) が、問題の設定の目的変数 "
            "(別の列) と違います。目的変数を同じ列にして") in verdict.text

    module.TARGET = target
    module.DATA_FILE.unlink()
    verdict, tables = judged(module, dataset, tmp_path / "gone", 20.0)
    assert "baseline_test" not in tables
    assert verdict.text.endswith(
        "学習のプロジェクトに元のデータ (orders.csv) がありません。学習の"
        "プロジェクトを書き出し直してから、学習し直してください。"
    )


def test_changed_source_payoff(tmp_path: Path) -> None:
    """
    損得を列の名前で書いた問題で, 元のデータがデータセットと合わなければ,
    損得では判定せず, 理由と次にすることを出すことを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path)
    module, dataset = exported(
        order_problem(tmp_path, "classification", True), tmp_path / "project"
    )
    verdict, tables = judged(module, dataset, tmp_path / "run", 1.0)
    assert [row["rows"] for row in tables["decision_test"]] == [120] * 3
    assert verdict.measure == "decision" and verdict.level != "unknown"

    raw.iloc[::-1].to_csv(module.DATA_FILE, index=False)
    verdict, tables = judged(module, dataset, tmp_path / "changed", 1.0)
    assert list(tables["decision_test"][0]) == ["rows", "reason", "next"]
    assert verdict.measure == "metric" and verdict.level != "good"
    assert "データセットと合いません" in verdict.text
    assert verdict.text.endswith(
        f"{module.REWRITE}{module.SAME_VERSION}{UNCOUNTED_SAME}"
    )


@pytest.mark.parametrize("ops, value", [
    (("log",), 3.0), (("minmax",), 0.4), (("standardize",), 0.4),
    (("log", "standardize"), 0.4), (("clip", "log"), 3.0),
])
def test_original_unit(tmp_path: Path, ops: tuple, value: float) -> None:
    """
    目的変数を対数などに変えたデータセットでも, 判定の表と損の差の表を元の
    単位の値で書くことを確かめる関数 (PyTorch と段階のライブラリが無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    ops: tuple
        目的変数にかける手順 (clip は, 切り詰める値が無い幅)
    value: float
        モデルがどの行にも返す, データセットの単位の値

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path).set_index("member_id")
    problem = order_problem(tmp_path, "regression")
    steps = tuple({"op": op, "columns": ["amount"],
                   **({"factor": 9.0} if op == "clip" else {})}
                  for op in ops)
    module, dataset = exported(problem, tmp_path / "project", steps)
    _, marked = exported(problem, tmp_path / "marked", steps,
                         ("member_id",))
    plain, original = exported(problem, tmp_path / "plain")

    # 目的変数を変えずに書き出し, 元の単位で同じ値を返すモデルと同じ表
    torch = module.torch
    wanted = module.restored(dataset, torch.tensor([value])).item()
    _, tables = judged(module, dataset, tmp_path / "run", value)
    _, same = judged(plain, original, tmp_path / "same", wanted)
    rows = raw.loc[marked.frames["test"]["member_id"]]
    for name in ("trivial_test", "decision_test", "target_errors_test",
                 "baseline_test"):
        assert len(tables[name]) == len(same[name])
        for found, other in zip(tables[name], same[name]):
            assert set(found) == set(other)
            for key in {"value", "trivial_value", "mae", "trivial_mae",
                        "mae_baseline", "rows", "better_rows"} & set(found):
                if other[key] is None:
                    assert found[key] is None, key
                    continue
                assert found[key] == pytest.approx(other[key], rel=1e-4), key

            # 置く量と今のやり方の損は, 戻した跡の残らない同じ値になる
            for key in {"trivial_value", "diff_counts"} & set(found):
                if name == "decision_test":
                    assert found[key] == other[key], key
    assert target_error_unit(tables["target_errors_test"]) == ORIGINAL_UNIT
    current = tables["baseline_test"][0]
    assert current["mae"] == pytest.approx(
        (rows["amount"] - wanted).abs().mean(), rel=1e-5
    )
    assert current["mae_baseline"] == pytest.approx(
        (rows["amount"] - rows["planned"]).abs().mean()
    )

    # train.log に書くテスト用の MAE も元の単位
    log: list = []
    module.evaluate_test(constant_model(module, dataset, value), dataset,
                         SimpleNamespace(logger=SimpleNamespace(
                             info=log.append
                         )), 0.0, 1.0)
    assert log == [f"テスト用の MAE: {current['mae']:,.4f}"]


@pytest.mark.parametrize("steps", [
    (), ({"op": "lead", "horizon": 2},),
])
def test_lost_unit(tmp_path: Path, steps: tuple) -> None:
    """
    外れ値を切り詰めた目的変数は元の値に戻せないので, 今のやり方と比べず,
    理由と次にすることを出すことと, 目的変数にかかっていても値を変えない
    手順は理由に並べないことを確かめる関数 (PyTorch と段階のライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: tuple
        外れ値の切り詰めより前の手順

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    write_orders(tmp_path)
    module, dataset = exported(
        order_problem(tmp_path, "regression"), tmp_path / "project",
        (*steps, {"op": "filter_rows", "column": "amount", "compare": ">",
                  "value": 12},
         {"op": "drop_missing", "columns": ["amount"]},
         {"op": "cast", "columns": ["amount"], "to": "float"},
         {"op": "clip", "columns": ["amount"], "factor": 0.0},
         {"op": "standardize", "columns": ["amount"]})
    )
    verdict, tables = judged(module, dataset, tmp_path / "run", 20.0)
    assert "baseline_test" not in tables
    row = tables["current_untested"][0]
    assert row["reason"].endswith(
        f"元に戻せません (値を変えた手順: {module.STEP_NAMES['clip']})。"
    )
    assert "目的変数の値を変える手順を外して" in row["next"]
    assert verdict.text.endswith(row["reason"] + row["next"])


@pytest.mark.parametrize("op", ["standardize", "minmax", "log"])
def test_zero_answers(tmp_path: Path, op: str) -> None:
    """
    評価の行の正解が全て 0 でも, 元の単位に戻して今のやり方と比べ, 戻した
    0 に丸めの跡が残らないことを確かめる関数 (PyTorch と段階のライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    op: str
        目的変数にかける手順

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path)
    problem = order_problem(tmp_path, "regression")
    _, marked = exported(problem, tmp_path / "marked", kept=("member_id",))
    rows = raw["member_id"].isin(marked.frames["test"]["member_id"])
    # 標準化を戻した 0 が 1.4e-14 になる値
    raw["amount"] *= 3.3
    raw.loc[rows, "amount"] = 0.0
    raw.to_csv(tmp_path / "orders.csv", index=False)
    problem = order_problem(tmp_path, "regression")
    module, dataset = exported(problem, tmp_path / "project",
                               ({"op": op, "columns": ["amount"]},))
    _, tables = judged(module, dataset, tmp_path / "run", 0.5)
    assert tables["baseline_test"][0]["rows"] == 120
    assert (module.true_values(dataset, "test") == 0).all()


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_partly_compared(tmp_path: Path, task: str) -> None:
    """
    今のやり方の値が無い行があれば, 判定の文が, 何行のうち何行で比べたかと
    除いた行を言うことを確かめる関数 (PyTorch と段階のライブラリが無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    task: str
        タスク

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path)
    raw.loc[BLANKS, ["planned", "called"]] = None
    raw.to_csv(tmp_path / "orders.csv", index=False)
    problem = order_problem(tmp_path, task)
    module, dataset = exported(problem, tmp_path / "project")
    _, marked = exported(problem, tmp_path / "marked", kept=("member_id",))
    blanks = {f"r{number}" for number in BLANKS}
    known = 120 - marked.frames["test"]["member_id"].isin(blanks).sum()
    assert 0 < known < 120

    verdict, tables = judged(module, dataset, tmp_path / "run", 20.0)
    left = ("「planned」の列に数が入っていない行" if task == "regression"
            else "「called」の列が、行動したかを読み取れる書き方 (yes と no、"
            "はいといいえ、済と未、1 と 0 のどれか) でない行")
    for name in ("trivial_test", "decision_test"):
        for row in tables[name]:
            part = row.get("trivial_kind") == "current"
            assert row["rows"] == (known if part else 120)
            assert row.get("split_rows") == (120 if part else None)
            assert row.get("left_out") == (left if part else None)
    unit = tables["decision_test"][0]["unit"]
    assert f"比べられた {known} {unit}" in verdict.text
    assert verdict.text.endswith(
        f"今のやり方と比べていない {120 - known} {unit}は、{left}です。"
    )
    assert "今のやり方とは、テスト用の" not in verdict.text
    assert (f"今のやり方とは、テスト用の 120 行のうち、{known} 行で比べまし"
            f"た。今のやり方と比べていない {120 - known} 行は、{left}です。"
            ) in verdict.metric_verdict.text


@pytest.mark.parametrize("task, column, value, left", [
    ("regression", "planned", "未定", "に数が入っていない行です。"),
    ("classification", "called", "対応済み",
     " (yes と no、はいといいえ、済と未、1 と 0 のどれか) でない行です。"),
])
def test_nothing_known(
    tmp_path: Path, task: str, column: str, value: str, left: str
) -> None:
    """
    今のやり方の値がどの行にも無ければ, 比べなかったことと次にすることを
    判定の文に出すことを確かめる関数 (PyTorch と段階のライブラリが無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    task: str
        タスク
    column: str
        今のやり方の列
    value: str
        どの行にも書く, 今のやり方の値として読めない文字
    left: str
        どんな行かの文の終わり

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path)
    module, dataset = exported(order_problem(tmp_path, task),
                               tmp_path / "project")
    raw.assign(**{column: value}).to_csv(module.DATA_FILE, index=False)
    verdict, tables = judged(module, dataset, tmp_path / "run", 1.0)
    assert "baseline_test" not in tables
    assert ("テスト用の分割に、今のやり方の値が分かる行がありません。どの行も"
            f"、「{column}」の列") in verdict.text
    assert f"{left}今のやり方の書き方か、" in verdict.text
    assert verdict.text.endswith("見直してから、学習し直してください。")


def test_partly_known_payoff(tmp_path: Path) -> None:
    """
    損得の列の値が無い行があれば, 判定の文が, 何人のうち何人で損得を数えた
    かを言い, 今のやり方の値も無い行があれば, それも言うことを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_orders(tmp_path)
    raw.loc[range(0, ROWS, 5), "save_value"] = None
    raw.to_csv(tmp_path / "orders.csv", index=False)
    module, dataset = exported(
        order_problem(tmp_path, "classification", True), tmp_path / "project"
    )
    verdict, tables = judged(module, dataset, tmp_path / "run", 1.0)
    counts = [row["rows"] for row in tables["decision_test"]]
    assert len(set(counts)) == 1 and counts[0] < 120
    left = "損得の列 (save_value) の値が無いか、使えない値の行"
    counted = (f"損得は、テスト用の 120 人のうち、{counts[0]} 人で数えました。"
               f"数えていない {120 - counts[0]} 人は、{left}です。")
    assert verdict.text.endswith(counted)

    # 今のやり方の値も無い行があれば, 今のやり方と比べた人の数も言う
    raw.loc[BLANKS, "called"] = None
    raw.to_csv(module.DATA_FILE, index=False)
    verdict, tables = judged(module, dataset, tmp_path / "less", 1.0)
    fewer = tables["decision_test"][-1]["rows"]
    assert fewer < counts[0]
    assert f"{counts[0]} 人のうち、今のやり方" in verdict.text
    assert f"と比べられた {fewer} 人の損は" in verdict.text
    assert (f"{counted}今のやり方と比べていない {120 - fewer} 人は、{left}と"
            "、「called」の列が") in verdict.text


def test_written_as_csv(tmp_path: Path) -> None:
    """
    csv で書き出したデータセットでも, 元のデータと同じことを確かめて比べる
    ことを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    write_orders(tmp_path)
    module, dataset = exported(
        order_problem(tmp_path, "regression"), tmp_path / "project",
        ({"op": "standardize", "columns": ["months"]},)
    )
    folder = tmp_path / "project" / "outputs" / "dataset"
    text = (folder / "dataset.yaml").read_text(encoding="utf-8")
    for split, frame in dataset.frames.items():
        frame.to_csv(folder / f"{split}.csv", index=False)
    (folder / "dataset.yaml").write_text(text.replace(".parquet", ".csv"),
                                         encoding="utf-8")
    written = eda.load_dataset(folder)
    assert written.info["splits"]["test"]["file"] == "test.csv"
    found, _ = module.current_rows(written, fake_experiment(tmp_path / "run"))
    wanted, _ = module.current_rows(dataset,
                                    fake_experiment(tmp_path / "same"))
    assert found["test"].tolist() == wanted["test"].tolist()

    # 0 で始まる番号や NA という文字は, csv から読むと数や欠損になる
    pd = pytest.importorskip("pandas")
    made = {"test": pd.DataFrame({"code": ["01", "02"],
                                  "area": ["NA", "EU"]})}
    path = tmp_path / "codes.csv"
    made["test"].to_csv(path, index=False)
    for name, saved, gap in (
        ("test.csv", pd.read_csv(path), None),
        ("test.csv", pd.read_csv(path).iloc[::-1], "テスト用の列「code」の値"
         "が違います"),
        ("test.parquet", made["test"], None),
        ("test.parquet", pd.read_csv(path), "テスト用の列「code」の値が違い"
         "ます"),
    ):
        assert module.table_gap(made, SimpleNamespace(
            frames={"test": saved}, info={"splits": {"test": {"file": name}}}
        )) == gap


def test_same_values(tmp_path: Path) -> None:
    """
    かけ直した列とデータセットの列が同じかを, 丸めの違いだけを除いて見る
    ことを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    pd = pytest.importorskip("pandas")
    write_orders(tmp_path)
    module, _ = exported(order_problem(tmp_path, "regression"),
                         tmp_path / "project")
    share, whole = pd.Series([0.25, -1.5, None]), pd.Series([1, 10 ** 12])
    days = pd.to_datetime(pd.Series(["2026-01-01", None]))
    words = pd.Series(["a", None, "b"])
    for made, saved, same in (
        (share, share + 1e-13, True), (share, share + 1e-6, False),
        (share, share.fillna(0.0), False), (whole, whole.astype(float), True),
        (whole + [0, 1], whole, False), (days, days.copy(), True),
        (days, days + pd.Timedelta("1s"), False),
        (words, words.astype("category"), True),
        (words, words.fillna("None"), False),
        (words, pd.Series(["a", None, "c"]), False),
    ):
        assert module.same_values(made, saved) is same


def test_unlabeled_ignored(tmp_path: Path) -> None:
    """
    比べに使わない分割 unlabeled (正解の無い行) の違いでは断らず, 比べに使う
    分割の違いは探すことを確かめる関数 (PyTorch と段階のライブラリが無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    write_orders(tmp_path)
    module, dataset = exported(order_problem(tmp_path, "regression"),
                               tmp_path / "project")
    made = {name: frame.copy() for name, frame in dataset.frames.items()}
    assert module.table_gap(made, dataset) is None
    extra = made["test"].head(3)
    assert module.table_gap({**made, "unlabeled": extra}, dataset) is None
    dataset.frames["unlabeled"] = extra.assign(months=0)
    assert module.table_gap(made, dataset) is None
    assert module.table_gap({**made, "unlabeled": extra}, dataset) is None

    made["test"]["months"] = 0
    assert "テスト用の列「months」" in module.table_gap(made, dataset)
    del made["test"]
    assert module.table_gap(made, dataset) == "分割の分け方が違います"


def test_answer_rows_checked(tmp_path: Path) -> None:
    """
    正解を読む行の値がデータセットの正解と違えば, 比べないことを確かめる
    関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    write_orders(tmp_path)
    lead = {"op": "lead", "horizon": 2}
    for task in ("classification", "regression"):
        module, dataset = exported(order_problem(tmp_path, task),
                                   tmp_path / task, (lead,))
        experiment = fake_experiment(tmp_path / f"run_{task}")
        assert module.current_rows(dataset, experiment)[1]["test"] is None
        data = module.load_data(module.DATA_FILE)
        places = module.source_rows(dataset, data, data.frame)
        places = {"test": places["test"]}
        answers = module.answer_rows(dataset, data.frame)
        module.check_truth(dataset, data.frame, answers, places)
        with pytest.raises(module.NotComparable):
            module.check_truth(dataset, data.frame, answers - 1, places)
