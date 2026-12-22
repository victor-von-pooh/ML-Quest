import ast
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

from ml_quest import answer, example_problem
from ml_quest.assembly import (
    ENTRIES, MAIN, assembly_files, assembly_script, write_assembly
)
from ml_quest.assembly_parts import (
    ASSEMBLY_METHODS, ASSEMBLY_OUTPUTS, METHOD_PORTS, OUTPUT_PORTS
)
from ml_quest.frames import METHOD_PARTS, OUTPUT_PARTS
from ml_quest.handoff import build_stages
from ml_quest.problem import upgrade_problem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trivial_skeleton import (  # noqa: E402
    TRAINING, member_problem, train_project, trained_model
)

# 判定の表の, 指標のある行で比べる列 (数は許容の幅で比べる)
METRIC_KEYS = ("metric", "metric_name", "column", "value", "trivial_value",
               "diff_mean", "diff_sd", "rows", "trivial_name", "correct")

# -log p などを numpy と PyTorch で数えたときの, 最後の桁のずれの許容の幅
CLOSE = 1e-12

# float32 で数えた今の雛形の値と比べるときの許容の幅 (相対)
FLOAT32 = 1e-6

# 比べる組 (タスクと指標)
PAIRS = [("classification", "loss"), ("classification", "accuracy"),
         ("regression", "mae"), ("regression", "rmse")]


def member(root: Path, task: str) -> dict:
    """
    会員の表の問題の設定を, 出力の形もタスクに合わせて作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    task: str
        classification か regression

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (回帰は出力の形を値にする. 今の雛形は
        タスクで決め, 出力の形を見ない)
    """
    # データを入れるには ML-EDA が要る
    pytest.importorskip("ml_eda")
    problem = member_problem(root, task)
    if task == "regression":
        problem = answer(problem, "ml.parts.0.output", "value")

    return problem


def chosen_problem(root: Path, task: str, metric: str) -> dict:
    """
    会員の表の問題の設定で, 選ぶ指標を変えたものを作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    task: str
        classification か regression
    metric: str
        選ぶ指標

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = answer(member(root, task),
                     "ml.parts.0.evaluation.metric", metric)

    return problem


def load_script(project: Path, name: str) -> Any:
    """
    書き出した学習のスクリプトを, 動かさずにモジュールとして読む関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    name: str
        モジュールの名前 (読むスクリプトごとに変える)

    Returns
    ----------
    module: Any
        train.py のモジュール (main は呼ばない)
    """
    # 名前を __main__ にしない読み込み
    spec = importlib.util.spec_from_file_location(name, project / "train.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def fake_experiment(run: Path) -> SimpleNamespace:
    """
    評価の表を書くのに要る所だけを持つ実験を作る関数

    Parameters
    ----------
    run: Path
        評価の表を書くディレクトリ

    Returns
    ----------
    experiment: SimpleNamespace
        run_dir と logger を持つ実験
    """
    run.mkdir(parents=True)
    experiment = SimpleNamespace(run_dir=str(run),
                                 logger=logging.getLogger("assembly"))

    return experiment


def read_table(run: Path, name: str) -> list[dict]:
    """
    評価の表の行を読む関数

    Parameters
    ----------
    run: Path
        評価の表を書いたディレクトリ
    name: str
        評価の名前

    Returns
    ----------
    rows: list[dict]
        evaluations/<名前>.json の行
    """
    rows = json.loads((run / "evaluations" / f"{name}.json")
                      .read_text(encoding="utf-8"))["rows"]

    return rows


def assert_same(found: Any, expected: Any, relative: float) -> None:
    """
    数は許容の幅で, 他はそのまま同じかを確かめる関数

    Parameters
    ----------
    found: Any
        部品の組の値
    expected: Any
        今の雛形の値
    relative: float
        数の相対の許容の幅 (絶対の幅は CLOSE)

    Returns
    ----------
    None
    """
    if isinstance(expected, float) and not isinstance(found, bool):
        assert found == pytest.approx(expected, rel=relative, abs=CLOSE)
        return
    assert found == expected


def near_ties(model: Any, dataset: Any, column: Any, rows: list) -> int:
    """
    1 列の回帰で, 今の雛形の float32 の比べと float64 の比べで, 相手より
    小さいか大きいかが変わりうる行の数を数える関数

    Parameters
    ----------
    model: Any
        比べるモデル
    dataset: Any
        ML-EDA のデータセット
    column: Any
        今の雛形の学習のスクリプトのモジュール
    rows: list
        今の雛形の判定の表の指標の無い行

    Returns
    ----------
    count: int
        相手ごとの, 絶対誤差の差が float32 の丸めの幅に入る行の数の最大
    """
    # 今の雛形と同じ float32 の予測
    import torch

    split = "test" if "test" in dataset.frames else "valid"
    _, y_train = dataset.tensors("train")
    x, y = dataset.tensors(split)
    center, scale = y_train.mean().item(), y_train.std().item()
    with torch.no_grad():
        pred = column.feed(model, x).squeeze(-1) * scale + center
    error = (pred.double() - y.double()).abs()
    counts = []
    for row in rows:
        trivial = (row["trivial_answer"] - y.double()).abs()
        width = 1e-5 * (error + trivial + 1.0)
        counts.append(int(((error - trivial).abs() <= width).sum()))
    count = max(counts)

    return count


def trained_column(cache: dict, task: str) -> tuple[Path, Path]:
    """
    今の column の雛形を書き出して短く学習した学習のプロジェクトを, タスク
    ごとに 1 度だけ作る関数

    Parameters
    ----------
    cache: dict
        作る場所 (root) と, 作ったプロジェクト (タスクから (プロジェクト,
        実験))
    task: str
        classification か regression

    Returns
    ----------
    found: tuple[Path, Path]
        学習したプロジェクトと実験の組
    """
    # 1 度作ったら使い回す
    if task not in cache:
        place = cache["root"] / task
        place.mkdir()
        project = place / "project"
        run = train_project(member(place, task), project, 0.15,
                            ["trainer.epochs=3"])
        cache[task] = (project, run)
    found = cache[task]

    return found


def copy_inputs(trained: Path, project: Path) -> None:
    """
    学習したプロジェクトのデータセットとモデルの定義を, 別のプロジェクトに
    写す関数

    Parameters
    ----------
    trained: Path
        学習したプロジェクト
    project: Path
        写す先のプロジェクト

    Returns
    ----------
    None
    """
    shutil.copytree(trained / "outputs" / "dataset",
                    project / "outputs" / "dataset")
    (project / "models").mkdir(exist_ok=True)
    shutil.copy(trained / "models" / "model.yaml",
                project / "models" / "model.yaml")


def write_project(problem: dict, project: Path, outputs: Any) -> None:
    """
    部品の組で書き出し, 今の雛形のテストと同じデータセットと全結合 1 層の
    定義を置く関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出す場所
    outputs: Any
        定義の出力の大きさ (None ならデータセットの出力の大きさ)

    Returns
    ----------
    None
    """
    # テスト用の分割も作るレシピ
    import ml_eda
    from ml_quest import recipe_from

    write_assembly(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["split"]["test"] = 0.15
    recipe["steps"][0]["columns"] += [
        name for name in ("plan", "churned") if name != recipe["target"]
    ]
    load = start["load"]
    data = ml_eda.load_data(load["path"], loader=load["loader"],
                            **(load["options"] or {}))
    ml_eda.export_dataset(data, recipe, project / "outputs" / "dataset")

    # 入力の幅とデータセットの出力の大きさに合わせた定義
    inputs = ml_eda.model_inputs(project / "outputs" / "dataset")
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": shape}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": shape[1],
                                      "out_features": outputs
                                      or inputs["outputs"]}}},
        "outputs": {"y": "head"},
    }
    (project / "models" / "model.yaml").write_text(yaml.safe_dump(spec),
                                                   encoding="utf-8")


@pytest.fixture(scope="module")
def column_cache(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """
    タスクごとに学習した今の雛形のプロジェクトを持つ辞書を返す関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        pytest の一時ディレクトリを作るもの

    Returns
    ----------
    cache: dict
        作る場所 (root) だけを持つ辞書 (trained_column が埋める)
    """
    cache: dict = {"root": tmp_path_factory.mktemp("column")}

    return cache


def test_parts_declare_ports() -> None:
    """
    出力の部品と作り方の部品が, 骨の呼ぶ決まった口を全て定め, 互いの口を
    使わず, 文書の部品の表と同じ組を名乗ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 部品のコードの口 (関数か定数の定義)
    problem = example_problem("解約の引き止め")
    stages = build_stages(upgrade_problem(problem))
    stages["training"]["metric"] = "mae"
    for name, part in ASSEMBLY_OUTPUTS.items():
        code = part["code"](problem, stages)
        tree = ast.parse(code)
        defined = {node.name for node in tree.body
                   if isinstance(node, ast.FunctionDef)}
        defined |= {target.id for node in tree.body
                    if isinstance(node, ast.Assign)
                    for target in node.targets
                    if isinstance(target, ast.Name)}
        assert set(OUTPUT_PORTS) <= defined, name
        assert not any(port in code for port in METHOD_PORTS), name

        # 文書の出力の形の部品の表と同じ枠, 出力の形, 正解の種類
        assert OUTPUT_PARTS[name][:3] == (part["frame"], part["output"],
                                          part["kind"])
        assert part["id"] == part["output"]
    for key, part in ASSEMBLY_METHODS.items():
        code = part["code"](problem)
        assert all(port in code for port in METHOD_PORTS), key
        assert not any(f"def {port}" in code for port in OUTPUT_PORTS)
        assert part["methods"] == cast(dict, METHOD_PARTS[key])["methods"]

    # 骨は部品の口を呼ぶだけで, 定めない
    skeleton = ENTRIES + MAIN
    assert not any(f"def {port}(" in skeleton for port in OUTPUT_PORTS)


@pytest.mark.parametrize("task,metric", PAIRS)
def test_script_lines(tmp_path: Path, task: str, metric: str) -> None:
    """
    部品の組で書き出す学習のスクリプトが Python として読め, 1 行が 79 文字
    以内であることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ
    task: str
        classification か regression
    metric: str
        選ぶ指標

    Returns
    ----------
    None
    """
    problem = upgrade_problem(chosen_problem(tmp_path, task, metric))
    files = assembly_files(problem, build_stages(problem))
    ast.parse(files["train.py"])
    long = [line for line in files["train.py"].splitlines()
            if len(line) > 79]
    assert long == []
    assert "出力の大きさは" in files["README.md"]


def test_missing_part(tmp_path: Path) -> None:
    """
    出力の部品が無い組と, 部品が記録できない指標で, 部品の名前を添えて
    止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分布の出力は部品がまだ無い
    problem = upgrade_problem(member(tmp_path, "regression"))
    shaped = answer(problem, "ml.parts.0.output", "distribution")
    with pytest.raises(ValueError, match="出力の部品がありません"):
        assembly_script(shaped, build_stages(shaped))

    # 値の部品は r2 を記録できない
    stages = build_stages(problem)
    stages["training"]["metric"] = "r2"
    with pytest.raises(ValueError, match="出力の部品「値」は指標 r2"):
        assembly_script(problem, stages)


@pytest.mark.parametrize("task,metric", PAIRS)
def test_same_as_column(
    tmp_path: Path, column_cache: dict, task: str, metric: str
) -> None:
    """
    同じ問題, データセット, 重みで, 部品の組の学習のスクリプトが今の column
    の雛形と同じ判定の表, 列ごとのずれの表, 見逃しと空振りの表を書くことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ
    column_cache: dict
        タスクごとに学習した今の雛形のプロジェクト
    task: str
        classification か regression
    metric: str
        選ぶ指標

    Returns
    ----------
    None
    """
    # 今の雛形を 1 度だけ学び, 同じデータセットと定義で 2 つを書き出す
    for name in TRAINING:
        pytest.importorskip(name)
    from ml_quest import make_project

    trained, run = trained_column(column_cache, task)
    problem = chosen_problem(tmp_path, task, metric)
    column_dir, assembly_dir = tmp_path / "column", tmp_path / "assembly"
    make_project(problem, column_dir, accept_errors=True)
    write_assembly(problem, assembly_dir, accept_errors=True)
    copy_inputs(trained, column_dir)
    copy_inputs(trained, assembly_dir)
    column = load_script(column_dir, f"column_{task}_{metric}")
    assembly = load_script(assembly_dir, f"assembly_{task}_{metric}")
    model = trained_model(run)

    # 今の雛形の判定の表 (今のやり方とは比べない)
    dataset = column.load_dataset(column_dir / "outputs" / "dataset")
    _, y_train = dataset.tensors("train")
    center, scale = 0.0, 1.0
    if task == "regression":
        center, scale = y_train.mean().item(), y_train.std().item()
    old = tmp_path / "old_run"
    column.save_trivial(model, dataset, fake_experiment(old), y_train,
                        center, scale, None)

    # 部品の組の判定の表
    new = tmp_path / "new_run"
    width = int(assembly.model_inputs(assembly_dir / "outputs"
                                      / "dataset")["outputs"])
    state = assembly.target_state(dataset, y_train, width)
    caller = assembly.ModelCaller(model, state)
    assembly.save_verdict(caller, dataset, fake_experiment(new), state)

    # 指標のある行は件の値まで同じ (数は許容の幅で)
    split = "test"
    old_rows = read_table(old, f"trivial_{split}")
    new_rows = read_table(new, f"trivial_{split}")
    old_metric = [row for row in old_rows if row.get("metric") is not None]
    new_metric = [row for row in new_rows if row.get("metric") is not None]
    assert len(old_metric) == len(new_metric) >= 1
    for found, expected in zip(new_metric, old_metric):
        for key in METRIC_KEYS:
            assert_same(found.get(key), expected.get(key), CLOSE)

    # 指標の無い行 (1 列の回帰の better_rows と worse_rows は, 今の雛形が
    # float32 で比べるので, 丸めの幅に入る行の数だけずれてよい)
    old_plain = [row for row in old_rows if row.get("metric") is None]
    new_plain = [row for row in new_rows if row.get("metric") is None]
    assert len(old_plain) == len(new_plain) >= 1
    ties = (near_ties(model, dataset, column, old_plain)
            if task == "regression" else 0)
    for found, expected in zip(new_plain, old_plain):
        for key, value in expected.items():
            if key in ("better_rows", "worse_rows"):
                assert abs(found[key] - value) <= ties
                continue
            assert_same(found.get(key), value, CLOSE)

    # 追加の評価の表 (列ごとのずれの表は, 今の雛形が float32 で平均する)
    if task == "regression":
        old_errors = read_table(old, f"target_errors_{split}")
        new_errors = read_table(new, f"target_errors_{split}")
        assert len(old_errors) == len(new_errors) == 1
        for found, expected in zip(new_errors, old_errors):
            for key, value in expected.items():
                assert_same(found[key], value, FLOAT32)
        return
    assert read_table(new, f"outcomes_{split}") == read_table(
        old, f"outcomes_{split}"
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_assembly_trains(tmp_path: Path, task: str) -> None:
    """
    部品の組で書き出した学習のプロジェクトが, 学習, 判定の表, 推論
    パッケージまで最後まで動くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ
    task: str
        classification か regression

    Returns
    ----------
    None
    """
    # 今の雛形のテストと同じデータセットと全結合 1 層の定義
    for name in TRAINING:
        pytest.importorskip(name)
    pytest.importorskip("ml_eda")
    from ml_quest.verdict_files import read_verdict

    project = tmp_path / "project"
    write_project(member(tmp_path, task), project, None)

    # 2 エポックの学習 (別のプロセスで)
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=2"],
        cwd=project, capture_output=True, text=True, timeout=600,
        check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*"))
    assert len(runs) == 1
    run = runs[0]

    # 判定の表と追加の評価の表, 判定, 推論パッケージ
    rows = read_table(run, "trivial_test")
    assert any(row.get("metric") is not None for row in rows)
    extra = "target_errors_test" if task == "regression" else (
        "outcomes_test"
    )
    assert (run / "evaluations" / f"{extra}.json").is_file()
    verdict = read_verdict(run)
    assert verdict.level in ("good", "unclear", "bad")
    assert (run / "inference" / "inference.yaml").is_file()
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "出力の部品: " in log and "作り方: 一から学習" in log
    assert "推論パッケージ: " in log


def test_wrong_width(tmp_path: Path) -> None:
    """
    1 バッチの確認で, 出力の大きさがクラスの数と合わないと, 出力先を
    作る前に直し方を示して止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # 出力を 3 にした定義 (クラスは 2 つ)
    for name in TRAINING:
        pytest.importorskip(name)
    pytest.importorskip("ml_eda")
    project = tmp_path / "project"
    write_project(member(tmp_path, "classification"), project, 3)
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600,
        check=False
    )
    assert done.returncode == 1
    assert "クラスの数 2 と合いません" in done.stdout
    assert not list((project / "outputs").glob("*/*/*/train.log"))
