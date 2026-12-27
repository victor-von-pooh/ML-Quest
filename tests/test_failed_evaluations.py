"""
学習の後の評価でエラーが出ても推論パッケージを作り, 評価が欠けたことを
判定と終了コードに残すことのテスト
"""

import ast
import errno
import itertools
import json
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
import yaml

from ml_quest import (
    EXAMPLES, answer, attach_data, example_problem, make_project,
    project_error, recipe_from, record_project
)
from ml_quest.evaluation_names import EVALUATION_TITLES
from ml_quest.verdict import MISSING_CURRENT, MISSING_TITLE
from ml_quest.verdict_files import read_verdict

from test_assembly import load_script
from test_missing_evaluations import greens
from test_one_ahead import train
from test_trivial_skeleton import TRAINING

# 会員の表の行の数 (検証用とテスト用は 2 割ずつ)
ROWS = 500

# 途中で止まったときに残る行の評価の名前
REST = "残りの評価"

# 名前の付いた表を書かない評価の名前 (他は EVALUATION_TITLES の名前)
UNNAMED = ("テスト用の分割の指標", "分位点の区間に入った割合")

# 課題の形ごとの, 解約の見本から変える答え
AMOUNT = {
    "ml.parts.0.task": "regression", "ml.parts.0.output": "value",
    "ml.parts.0.target.column": "amount",
    "ml.parts.0.evaluation.metric": "mae",
}
FORMS: dict[str, dict[str, Any]] = {
    "quantity": {
        **AMOUNT,
        "action.decision": {"type": "quantity", "under_cost": 3,
                            "over_cost": 1},
        "action.current": {"type": "column", "column": "planned"},
    },
    "distribution": {
        **AMOUNT, "ml.parts.0.output": "distribution",
        "action.decision": {"type": "none"},
        "action.current": {"type": "column", "column": "planned"},
    },
    "alone": {**AMOUNT, "action.decision": {"type": "none"}},
    "triage": {
        "ml.parts.0.evaluation.metric": "accuracy",
        "action.decision": {"type": "triage", "miss_cost": 500,
                            "false_alarm_cost": 200},
        "action.current": {"type": "column", "column": "called"},
    },
    "payoff": {
        "ml.parts.0.evaluation.metric": "accuracy",
        "action.decision": {"type": "triage", "miss_cost": "loss",
                            "false_alarm_cost": 200},
        "action.current": {"type": "column", "column": "called"},
    },
}


def write_members(root: Path) -> Path:
    """
    signal の列から答えがほぼ決まり, 今のやり方は当てずっぽうの, 会員の表の
    CSV を作る関数 (全ての評価がそろえば, 比べる相手を上回るように)

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        CSV のファイル
    """
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(5)
    signal = rng.choice([-1.0, 1.0], ROWS)
    amount = 50 + 20 * signal + rng.normal(0, 2, ROWS)
    frame = pd.DataFrame({
        "member_id": [f"m{number}" for number in range(ROWS)],
        "signal": signal, "months": rng.normal(0, 1, ROWS),
        "churned": np.where(signal > 0, "yes", "no"), "amount": amount,
        "planned": rng.permutation(amount),
        "called": rng.choice(["yes", "no"], ROWS),
        "loss": rng.integers(3, 9, ROWS) * 100,
    })
    path = root / "members.csv"
    frame.to_csv(path, index=False)

    return path


def exported(root: Path, form: str) -> tuple[Any, Path]:
    """
    学習のプロジェクトとデータセットとモデルの定義を書き出し, 学習の
    スクリプトを読む関数

    Parameters
    ----------
    root: Path
        書き出す場所
    form: str
        課題の形 (FORMS の名前)

    Returns
    ----------
    found: tuple[Any, Path]
        train.py のモジュールと, プロジェクトの場所
    """
    for name in (*TRAINING, "ml_eda"):
        pytest.importorskip(name)
    import ml_eda
    problem = attach_data(example_problem("解約の引き止め"),
                          str(write_members(root)),
                          copy_to=str(root / "copies"))
    problem = answer(problem, "information.known", ["signal", "months"])
    problem = answer(problem, "action.current", None)
    for key, value in FORMS[form].items():
        problem = answer(problem, key, value)
    project = root / "project"
    make_project(problem, project, accept_errors=True)

    # 学習に使う 2 つの列と目的変数だけのデータセット
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    data = ml_eda.load_data(load["path"], loader=load["loader"],
                            **(load["options"] or {}))
    used = {"signal", "months", problem["ml"]["parts"][0]["target"]["column"]}
    recipe["steps"] = [{"op": "drop_columns", "columns": [
        name for name in data.frame if name not in used
    ]}]
    recipe["split"] = {**recipe["split"], "valid": 0.2, "test": 0.2}
    places = record_project(problem, project)["project"]
    ml_eda.export_dataset(data, recipe, Path(places["dataset"]))
    outputs = 3 if form == "distribution" else (
        ml_eda.model_inputs(Path(places["dataset"]))["outputs"]
    )
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": [2, 2]}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": 2,
                                      "out_features": outputs}}},
        "outputs": {"y": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    found = (load_script(project, f"failed_{form}"), project)

    return found


def attempts(script: str) -> dict[str, str]:
    """
    学習のスクリプトが attempt で行う評価を集める関数

    Parameters
    ----------
    script: str
        学習のスクリプト

    Returns
    ----------
    found: dict[str, str]
        評価を行う関数の名前から, 評価の名前
    """
    found: dict[str, str] = {}
    for node in ast.walk(ast.parse(script)):
        if isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name) and node.func.id == "attempt"
        ):
            name, evaluate = node.args[1:3]
            assert isinstance(name, ast.Constant)
            assert isinstance(evaluate, ast.Name)
            found[evaluate.id] = name.value

    return found


def run_script(
    module: Any, project: Path, monkeypatch: Any
) -> tuple[Any, Path]:
    """
    学習のスクリプトを最後まで動かし, 終了コードと実験を返す関数

    Parameters
    ----------
    module: Any
        学習のスクリプト
    project: Path
        プロジェクトの場所
    monkeypatch: Any
        引数と今の場所を, テストの後に戻す pytest の道具

    Returns
    ----------
    found: tuple[Any, Path]
        終了コード (最後まで進めば 0) と, 実験のディレクトリ
    """
    before = set((project / "outputs").glob("*/*/*/train.log"))
    code: Any = 0
    try:
        train(module, project, monkeypatch, (
            "trainer.epochs=9", "optimizer.params.lr=0.5"
        ))
    except SystemExit as stopped:
        code = stopped.code
    run, = set((project / "outputs").glob("*/*/*/train.log")) - before
    found = (code, run.parent)

    return found


def tables_of(run: Path) -> dict[str, Any]:
    """
    実験の評価の表を全て読む関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    tables: dict[str, Any]
        評価の名前から行
    """
    tables = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))["rows"]
        for path in (run / "evaluations").glob("*.json")
    }

    return tables


def failing(error: BaseException, evaluate: Optional[Callable]) -> Callable:
    """
    エラーを出す評価の関数を作る関数

    Parameters
    ----------
    error: BaseException
        出すエラー
    evaluate: Optional[Callable]
        エラーの前に行う評価 (None なら何もせずにエラーを出す)

    Returns
    ----------
    failed: Callable
        評価の代わりに使う関数
    """
    def failed(*values: Any) -> None:
        if evaluate is not None:
            evaluate(*values)
        raise error

    return failed


@pytest.mark.parametrize("form", list(FORMS))
def test_bundle_without_evaluations(
    tmp_path: Path, monkeypatch: Any, capsys: Any, form: str
) -> None:
    """
    学習の後の評価のどれでエラーが出ても, 推論パッケージが出来て, 残りの
    評価が残り, 終了コードと最後の文と判定で欠けたことが分かることを確かめる
    関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        評価の関数を替え, テストの後に戻す pytest の道具
    capsys: Any
        表示を読む pytest の道具
    form: str
        課題の形 (FORMS の名前)

    Returns
    ----------
    None
    """
    module, project = exported(tmp_path, form)
    found = attempts((project / "train.py").read_text(encoding="utf-8"))
    assert {"evaluate_test", "save_trivial"} <= set(found)
    assert ("compare_baseline" in found) == ("action.current" in FORMS[form])
    assert set(found.values()) <= {*EVALUATION_TITLES.values(), *UNNAMED}

    # 全ての評価がそろえば, 今までどおり上回ったと判定し, 記録は残らない
    code, run = run_script(module, project, monkeypatch)
    whole = tables_of(run)
    assert code == 0 and read_verdict(run).level == "good"
    assert "failed_evaluations" not in whole
    assert (run / "inference" / "inference.yaml").is_file()

    # 1 つずつ (始めと終わりのエラー) と, 2 つの組
    missing = FileNotFoundError(errno.ENOENT, "No such file", "members.csv")
    cases = [((name,), late) for name in found for late in (False, True)]
    cases += [(pair, False) for pair in itertools.combinations(found, 2)]
    for names, late in cases:
        capsys.readouterr()
        with monkeypatch.context() as patch:
            for name in names:
                patch.setattr(module, name, failing(
                    missing, getattr(module, name) if late else None
                ))
            code, run = run_script(module, project, patch)
        case = (names, late)
        assert code == 1, case
        assert (run / "inference" / "inference.yaml").is_file(), case

        # 記録 (比べる相手との比較をやめれば, その中の評価は始まらない)
        tables = tables_of(run)
        rows = tables.pop("failed_evaluations")
        shown = [found[name] for name in names if name in {
            "evaluate_test", "evaluate_interval", "compare_baseline",
            "save_trivial"
        } or "save_trivial" not in names]
        assert sorted(row["name"] for row in rows) == sorted(shown), case
        assert all("FileNotFoundError" in row["reason"] for row in rows)
        assert all(row["next"].endswith("確かめてください。") for row in rows)

        # 残った評価の値は, 全てそろったときと同じ
        for name, table in tables.items():
            if name.startswith(("trivial_", "decision_")):
                assert all(row in whole[name] for row in table), case
            elif name != "current_untested":
                assert table == whole[name], case

        # 最後の 1 行と判定
        last = capsys.readouterr().out.strip().splitlines()[-1]
        assert "推論パッケージは" in last and "Traceback" not in last
        assert all(last.count(f"「{name}」") == 1 for name in shown), case
        verdict = read_verdict(run)
        assert not greens(verdict.to_dict()), case
        assert (verdict.level, verdict.title) == (
            "unclear", MISSING_TITLE
        ), case
        for name in shown:
            assert f"「{name}」" in verdict.text or (
                name == MISSING_CURRENT
                and "とは比べていません。" in verdict.text
            ), case
        assert "Traceback" in (run / "train.log").read_text("utf-8")


def test_unit_with_verdict_table(tmp_path: Path, monkeypatch: Any) -> None:
    """
    値の単位を書いた列ごとのずれの表を書けなければ, 判定の表と損の差の表も
    書かないことを確かめる関数 (単位の分からない表だけが残ると, 推論の段階が
    単位を取り違えて比べるため. PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        評価の関数を替え, テストの後に戻す pytest の道具

    Returns
    ----------
    None
    """
    module, project = exported(tmp_path, "quantity")
    monkeypatch.setattr(module, "save_target_errors",
                        failing(ValueError("形が違います"), None))
    code, run = run_script(module, project, monkeypatch)
    tables = tables_of(run)
    assert code == 1 and (run / "inference" / "inference.yaml").is_file()
    assert [row["name"] for row in tables["failed_evaluations"]] == [
        EVALUATION_TITLES["trivial"]
    ]
    assert not [name for name in tables
                if name.startswith(("trivial_", "decision_"))]
    assert not greens(read_verdict(run).to_dict())


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(3)],
                         ids=["ctrl_c", "exit"])
def test_stopped_by_user(
    tmp_path: Path, monkeypatch: Any, error: BaseException
) -> None:
    """
    評価の途中で使う人が止めれば, 学習のスクリプトもそこで止まり, 残りの
    評価ができていないことが実験に残ることを確かめる関数 (PyTorch と
    段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        評価の関数を替え, テストの後に戻す pytest の道具
    error: BaseException
        止まり方

    Returns
    ----------
    None
    """
    module, project = exported(tmp_path, "quantity")
    script = (project / "train.py").read_text(encoding="utf-8")
    for name in attempts(script):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, failing(error,
                                                getattr(module, name)))
            before = set((project / "outputs").glob("*/*/*/train.log"))
            with pytest.raises(type(error)):
                train(module, project, patch, (
                    "trainer.epochs=9", "optimizer.params.lr=0.5"
                ))
        run, = set((project / "outputs").glob("*/*/*/train.log")) - before
        rows = tables_of(run.parent)["failed_evaluations"]
        assert [row["name"] for row in rows] == [REST]
        assert not (run.parent / "inference").exists()
        verdict = read_verdict(run.parent)
        assert not greens(verdict.to_dict())
        assert f"「{REST}」" in (verdict.text or "")


def test_other_errors_stop(tmp_path: Path, monkeypatch: Any) -> None:
    """
    学習のエラー, 評価の表を書けないエラー, 推論パッケージ作りのエラーは,
    今までどおり止まることを確かめる関数 (PyTorch と段階のライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        関数を替え, テストの後に戻す pytest の道具

    Returns
    ----------
    None
    """
    module, project = exported(tmp_path, "quantity")
    full = OSError(errno.ENOSPC, "No space left on device")
    save, wrote = module.save_evaluation, []

    def filled(*values: Any, **options: Any) -> Any:
        # 2 つ目の表からディスクがいっぱい
        wrote.append(values[1])
        if len(wrote) > 1:
            raise full
        return save(*values, **options)

    broken = failing(RuntimeError("壊れた"), None)
    for name, replaced, error, recorded in (
        ("feed", broken, RuntimeError, False),
        ("save_evaluation", failing(full, None), OSError, False),
        ("save_evaluation", filled, OSError, True),
        ("make_bundle", broken, RuntimeError, False),
    ):
        before = set((project / "outputs").glob("*/*/*/train.log"))
        with monkeypatch.context() as patch:
            patch.setattr(module, name, replaced if replaced is filled else (
                lambda *values, **options: replaced()
            ))
            with pytest.raises(error):
                train(module, project, patch)
        run, = set((project / "outputs").glob("*/*/*/train.log")) - before
        assert not (run.parent / "inference").exists()
        assert ("failed_evaluations" in tables_of(run.parent)) == recorded


def test_every_evaluation_attempted(tmp_path: Path) -> None:
    """
    評価を 1 つずつ行う学習のスクリプトでは, 評価の表を書く関数を attempt
    を通さずに呼ばないことと, 評価の中で自分から sys.exit で止めないことと,
    README にエラーが出たときの動きを書くことを, 例の課題の全てで確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    checked = []
    for number, name in enumerate(EXAMPLES):
        problem = example_problem(name)
        if project_error(problem) is not None:
            continue
        make_project(problem, tmp_path / str(number), accept_errors=True)
        path = tmp_path / str(number) / "train.py"
        script = path.read_text(encoding="utf-8") if path.is_file() else ""
        if "def attempt(" not in script:
            continue
        checked.append(name)
        readme = (path.parent / "README.md").read_text(encoding="utf-8")
        assert "`evaluations/failed_evaluations.json` に残して" in readme

        # 関数から呼ぶ関数 (attempt と記録を書く関数の先は見ない)
        calls = {
            node.name: {
                ast.unparse(item.func) for item in ast.walk(node)
                if isinstance(item, ast.Call)
            } for node in ast.parse(script).body
            if isinstance(node, ast.FunctionDef)
            and node.name not in ("attempt", "save_missing")
        }
        found = attempts(script)
        assert "save_trivial" in found, name
        assert "save_evaluation" not in reached(calls, "main"), name
        for evaluate in found:
            assert "sys.exit" not in reached(calls, evaluate), (
                name, evaluate
            )
    assert len(checked) >= 3


def reached(calls: dict[str, set[str]], start: str) -> set[str]:
    """
    関数から, 直接か他の関数を通して呼ぶ関数を全て集める関数

    Parameters
    ----------
    calls: dict[str, set[str]]
        関数の名前から, その中で呼ぶ関数の名前
    start: str
        始める関数の名前

    Returns
    ----------
    found: set[str]
        呼ぶ関数の名前
    """
    found: set[str] = set()
    waiting = [start]
    while waiting:
        for name in calls.get(waiting.pop(), set()) - found:
            found.add(name)
            waiting.append(name)

    return found
