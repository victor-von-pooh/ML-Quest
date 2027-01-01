import ast
import copy
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import wave

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_quest import (
    OUTDATED_ANSWERS, OUTDATED_MATERIALS, add_part, answer, answer_version,
    apply_recipe, attach_data, example_problem, get_value, is_composed,
    load_problem, make_project, outdated_code, project_error,
    project_finding, recipe_from, record_project, resolve_choice,
    skeleton_type
)
from ml_quest.bridge import recipe_features
from ml_quest.materials import single_forms, size_text

from test_array_values import value_problem, write_values
from test_assembly import load_script
from test_contract import problem_of

# 件数と, 学習と推論パッケージまで通すのに要るもの (CI の train のジョブで
# 入れる)
COUNT = 40
TRAINING = ("torch", "ml_found", "ml_modelcontrol", "ml_inference")

# 足す入力データ
COLUMNS = {"name": "columns", "kind": "table", "columns": ["price"]}
WORDS = [{"op": "vocabulary", "length": 6}]
TEXT = {"name": "text", "kind": "text", "column": "description",
        "item_steps": WORDS}
PHOTO = {"name": "photo", "kind": "image", "column": "file_name",
         "item_steps": []}

# 入力データの組ごとの, 先頭の入力データの種類と足す入力データ
CASES = {
    "photo_columns": ("image", [COLUMNS]),
    "photo_text": ("image", [TEXT]),
    "text_columns": ("text", [COLUMNS]),
}

# 当てるものごとの答え
TASKS: dict[str, dict[str, Any]] = {
    "classification": {
        "ml.parts.0.target.column": "sold",
        "ml.parts.0.task": "classification",
        "ml.parts.0.positive": "yes",
        "ml.parts.0.evaluation.metric": "accuracy",
    },
    "regression": {
        "ml.parts.0.target.column": "amount",
        "ml.parts.0.task": "regression",
        "ml.parts.0.output": "value",
        "ml.parts.0.evaluation.metric": "mae",
        "action.decision": {"type": "none"},
    },
}

# 評価の書き方が違う, 表に文を足した問題の答え (量の損, 分位点, 行ごとの
# 損得)
FORMS: dict[str, dict[str, Any]] = {
    "quantity": {
        **TASKS["regression"],
        "action.decision": {"type": "quantity", "under_cost": 3,
                            "over_cost": 1},
        "action.current": {"type": "column", "column": "planned"},
    },
    "distribution": {
        **TASKS["regression"], "ml.parts.0.output": "distribution",
        "action.current": {"type": "column", "column": "planned"},
    },
    "payoff": {
        **TASKS["classification"],
        "action.decision": {"type": "triage", "miss_cost": "loss",
                            "false_alarm_cost": 200},
        "action.current": {"type": "column", "column": "called"},
    },
}


def write_goods(root: Path) -> Path:
    """
    商品の写真と, 説明文, 値段, 売れたか, 売れた数の表を持つフォルダを作る
    関数

    Parameters
    ----------
    root: Path
        データを置く場所

    Returns
    ----------
    folder: Path
        画像と metadata.csv のフォルダ
    """
    image = pytest.importorskip("PIL.Image")
    folder = root / "goods"
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for index in range(COUNT):
        name = f"item_{index:02d}.png"
        pixels = rng.integers(0, 255, size=(8, 8, 3), dtype=np.uint8)
        image.fromarray(pixels).save(folder / name)
        rows.append({
            "file_name": name, "sold": ["no", "yes"][index % 2],
            "amount": 5.0 * (index % 5) + float(rng.uniform(0, 1)),
            "price": round(float(rng.uniform(100, 1000)), 2),
            "description": f"item {index % 7} on the shelf",
            "planned": float(index % 3 * 10),
            "called": ["yes", "no", "no"][index % 3],
            "loss": 500 + index,
        })
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)

    return folder


def goods_problem(root: Path, kind: str, answers: dict) -> dict:
    """
    商品のデータを入れた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データを置く場所
    kind: str
        先頭の入力データの種類 (image は写真のフォルダ, text と table は表の
        ファイル)
    answers: dict
        問いの識別子から答え

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    pytest.importorskip("ml_eda")
    folder = write_goods(root)
    source = folder if kind == "image" else folder / "metadata.csv"
    problem = attach_data(
        example_problem("解約の引き止め"), str(source),
        options={"text_column": "description"} if kind == "text" else None
    )
    used = ["description"] if kind == "text" else ["price"]
    for key, value in [("information.known", used),
                       ("information.forbidden", []),
                       ("action.current", None), *answers.items()]:
        problem = answer(problem, key, value)

    return problem


def with_materials(problem: dict, kind: str, materials: list) -> dict:
    """
    テンプレートのレシピに入力データを足して, 問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kind: str
        先頭の入力データの種類
    materials: list
        足す入力データ

    Returns
    ----------
    problem: dict
        入力データを足したレシピを持つ問題の設定
    """
    # 画像のフォルダの表の値は文字で読まれるので, 先に数にする
    recipe = recipe_from(problem)["recipe"]
    numbers = ["price"]
    if recipe["task"] == "regression" and kind == "image":
        numbers.append(recipe["target"])
    recipe["steps"] = [
        {"op": "cast", "columns": numbers, "to": "float"},
        {"op": "standardize", "columns": ["price"]},
    ]
    if kind == "table":
        used = {"price", recipe["target"]}
        recipe["steps"].append({"op": "drop_columns", "columns": sorted(
            {"file_name", "sold", "amount", "description", "planned",
             "called", "loss"} - used
        )})
    if kind == "text":
        recipe["item_steps"] = copy.deepcopy(WORDS)
    recipe["materials"] = copy.deepcopy(materials)
    problem = apply_recipe(problem, recipe)["problem"]

    return problem


def write_shelves(root: Path) -> Path:
    """
    写真を下のフォルダに分けて置き, 表の列にその場所を書いたデータを作る
    関数

    Parameters
    ----------
    root: Path
        データを置く場所

    Returns
    ----------
    table: Path
        表のファイル (写真の列は photo. 隣の shelf_0 と shelf_1 に写真がある)
    """
    folder = write_goods(root)
    data = pd.read_csv(folder / "metadata.csv")
    data["photo"] = [f"shelf_{index % 2}/{name}"
                     for index, name in enumerate(data.pop("file_name"))]
    for index, name in enumerate(data["photo"]):
        place = folder / name
        place.parent.mkdir(exist_ok=True)
        (folder / f"item_{index:02d}.png").rename(place)
    (folder / "metadata.csv").unlink()
    table = folder / "goods.csv"
    data.to_csv(table, index=False)

    return table


def shelves_problem(table: Path, **options: Any) -> dict:
    """
    write_shelves の表に, 写真を足した分類の問題の設定を作る関数

    Parameters
    ----------
    table: Path
        表のファイル
    options: Any
        attach_data に渡す引数

    Returns
    ----------
    problem: dict
        データとレシピを入れた問題の設定
    """
    pytest.importorskip("ml_eda")
    problem = attach_data(example_problem("解約の引き止め"), str(table),
                          **options)
    for key, value in [("information.known", ["price"]),
                       ("information.forbidden", []),
                       ("action.current", None),
                       *TASKS["classification"].items()]:
        problem = answer(problem, key, value)
    recipe = recipe_from(problem)["recipe"]
    recipe["steps"] = [{"op": "drop_columns", "columns": [
        "amount", "description", "planned", "called", "loss", "photo"
    ]}]
    recipe["materials"] = [{**PHOTO, "column": "photo"}]
    problem = apply_recipe(problem, recipe)["problem"]

    return problem


def joined_spec(inputs: list, outputs: int) -> dict:
    """
    入力データごとの枝をつないで答えるモデルの定義を作る関数

    Parameters
    ----------
    inputs: list
        ML-EDA の model_inputs の inputs
    outputs: int
        出力の幅

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 (入力はデータセットの入力データと逆の順に書く.
        名前で渡すので, 順は問わないことを確かめるため)
    """
    nodes: dict[str, dict] = {}
    ends = []
    width = 0
    for item in inputs:
        name, shape = item["name"], item["shape"][1:]
        end, size = name, int(np.prod(shape))
        if len(shape) == 3:
            end = f"{name}_flat"
            nodes[end] = {"unit": "nn.Flatten", "inputs": name}
        elif item["dtype"] == "int64":
            nodes[f"{name}_words"] = {
                "unit": "nn.Embedding", "inputs": name, "params": {
                    "num_embeddings": item["vocabulary"], "embedding_dim": 4
                }
            }
            end, size = f"{name}_mean", 4
            nodes[end] = {"unit": "op.Mean", "inputs": f"{name}_words",
                          "params": {"dim": 1}}
        ends.append(end)
        width += size
    nodes["join"] = {"unit": "op.Concat", "params": {"dim": 1},
                     "inputs": {"xs": ends}}
    nodes["head"] = {"unit": "nn.Linear", "inputs": "join", "params": {
        "in_features": width, "out_features": outputs}}
    spec = {
        "format_version": 1, "name": "goods", "nodes": nodes,
        "inputs": {
            item["name"]: {"shape": [2, *item["shape"][1:]],
                           "dtype": item["dtype"]}
            for item in reversed(inputs)
        },
        "outputs": {"logits": "head"},
    }

    return spec


def prepared_project(
    root: Path, kind: str, materials: list, answers: dict, outputs: int
) -> tuple[Path, dict, Path]:
    """
    入力データを足した問題のプロジェクトと, データセットとモデルの定義を置く関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    kind: str
        先頭の入力データの種類
    materials: list
        足す入力データ
    answers: dict
        問いの識別子から答え
    outputs: int
        モデルの出力の幅

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    spec: dict
        置いたモデルの定義
    source: Path
        元のデータの場所
    """
    # 問題の設定とプロジェクト, データの分析, モデルの順
    eda = pytest.importorskip("ml_eda")
    problem = with_materials(goods_problem(root, kind, answers), kind,
                             materials)
    project = root / "project"
    make_project(problem, project, accept_errors=True)
    start = recipe_from(problem)
    places = record_project(problem, project)["project"]
    source = Path(start["load"]["path"])
    data = eda.load_data(source, loader=start["load"]["loader"],
                         **(start["load"]["options"] or {}))
    eda.export_dataset(data, problem["data"]["recipe"],
                       Path(places["dataset"]))
    spec = joined_spec(eda.model_inputs(places["dataset"])["inputs"], outputs)
    Path(places["model_spec"]).write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )

    return project, spec, source


def run_train(project: Path) -> subprocess.CompletedProcess:
    """
    書き出した学習のスクリプトを, 別のプロセスで短く動かす関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    done: subprocess.CompletedProcess
        終わったプロセス
    """
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )

    return done


def trained_run(project: Path) -> Path:
    """
    学習が全ての評価と推論パッケージまで終わることを確かめ, 実験の場所を
    返す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    run: Path
        実験のディレクトリ
    """
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/inference")).parent
    assert not (run / "evaluations" / "failed_evaluations.json").exists()
    info = yaml.safe_load((run / "inference" / "inference.yaml")
                          .read_text(encoding="utf-8"))
    assert info["format_version"] == 24

    return run


@pytest.mark.parametrize("task", list(TASKS))
@pytest.mark.parametrize("case", list(CASES))
def test_materials_training(tmp_path: Path, case: str, task: str) -> None:
    """
    種類の違う入力データの組を学習し, 推論パッケージが元のデータから出す予測が,
    学習したモデルにデータセットを渡した予測と 1 件ずつ一致することを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        入力データの組の名前
    task: str
        タスク

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    inference = pytest.importorskip("ml_inference")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    eda = pytest.importorskip("ml_eda")
    kind, materials = CASES[case]
    project, spec, source = prepared_project(
        tmp_path, kind, materials, TASKS[task],
        2 if task == "classification" else 1
    )
    run = trained_run(project)
    info = yaml.safe_load((run / "inference" / "inference.yaml")
                          .read_text(encoding="utf-8"))
    assert info["check"]["matches"] is True

    # 元のデータからの予測
    result = inference.predict(run / "inference", source)
    assert (result["status"] == "ok").all()

    # 学習したモデルに, 入力データを名前で渡した予測. 値段は 1 件ずつ違うので,
    # 標準化した値段で件を合わせる
    model = modelcontrol.build_model(spec)
    model.load_state_dict(torch.load(run / "final_model.pt",
                                     weights_only=True))
    model.eval()
    dataset = eda.load_dataset(project / "outputs" / "dataset")
    names = [item["name"] for item in dataset.info["materials"]]
    mean, std = next(
        step for step in dataset.recipe["steps"]
        if step["op"] == "standardize"
    )["state"]["values"]["price"]
    prices = (pd.to_numeric(result["price"]).to_numpy() - mean) / std
    _, y_train = dataset.tensors("train")
    for split, frame in dataset.frames.items():
        with torch.no_grad():
            output = model(**dict(zip(names, dataset.tensors(split)[0])))
        places = [int(np.argmin(np.abs(prices - value)))
                  for value in frame["price"]]
        assert len(set(places)) == len(frame)
        rows = result.iloc[places]
        if task == "classification":
            inside = output.softmax(dim=1)[:, 1].numpy()
            outside = rows["p:yes"].to_numpy()
        else:
            inside = (output[:, 0] * y_train.std() + y_train.mean()).numpy()
            outside = rows["prediction"].to_numpy()
        assert np.allclose(inside, outside, atol=1e-4)


@pytest.mark.parametrize("form", list(FORMS))
def test_materials_evaluations(tmp_path: Path, form: str) -> None:
    """
    表に文を足した問題で, 量の損, 分位点, 行ごとの損得と, 今のやり方との
    比べまで止まらずに終わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        評価の書き方の名前 (FORMS)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    outputs = {"quantity": 1, "distribution": 3, "payoff": 2}[form]
    project, _, _ = prepared_project(tmp_path, "table", [TEXT], FORMS[form],
                                     outputs)
    run = trained_run(project)
    script = (project / "train.py").read_text(encoding="utf-8")
    assert "compare_baseline(" in script
    names = {path.name for path in (run / "evaluations").glob("*.json")}
    assert "trivial_test.json" in names
    assert any(name.endswith("test.json") and "trivial" not in name
               for name in names)


@pytest.mark.parametrize("method", ["partial", "finetune"])
def test_materials_finetune(tmp_path: Path, method: str) -> None:
    """
    写真に表の列を足し, 学習済みの重みを元に一部か全体を微調整する分類で, 頭だけ
    学習したモデルとの比べまで止まらずに終わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    method: str
        作り方

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    project, spec, _ = prepared_project(
        tmp_path, "image", [COLUMNS],
        {**TASKS["classification"], "ml.parts.0.method": method}, 2
    )

    # 学習済みの重みの代わりに, 写真を受ける畳み込みの重みを保存して定義で読む
    params = {"in_channels": 3, "out_channels": 3, "kernel_size": 3,
              "padding": 1}
    torch.save(torch.nn.Conv2d(**params).state_dict(),
               project / "models" / "base.pt")
    spec["format_version"] = 2
    spec["nodes"] = {
        "conv": {"unit": "nn.Conv2d", "inputs": "x", "params": params,
                 "weights": {"path": "base.pt"}},
        **spec["nodes"], "x_flat": {"unit": "nn.Flatten", "inputs": "conv"},
    }
    (project / "models" / "model.yaml").write_text(
        yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8"
    )
    run = trained_run(project)
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "学習済みの重みを読むノード: conv" in log
    assert ("学習する所: nodes.conv\n" in log) == (method == "partial")
    assert "本体の出力は 1 度だけ求めて使い回しました" in log


def test_materials_table_photo(tmp_path: Path) -> None:
    """
    表に写真を足した問題で, 元のデータが無くなっても, プロジェクトにコピー
    した表と写真だけで, 行ごとの損得と今のやり方との比べまで終わることを
    確かめる関数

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
    project, _, source = prepared_project(tmp_path, "table", [PHOTO],
                                          FORMS["payoff"], 2)
    shutil.rmtree(source.parent)
    problem = yaml.safe_load((project / "problem.yaml")
                             .read_text(encoding="utf-8"))
    eda.export_dataset(
        eda.load_data(project / "data" / "metadata.csv"),
        problem["data"]["recipe"], project / "outputs" / "dataset",
        overwrite=True
    )
    run = trained_run(project)

    names = {path.name for path in (run / "evaluations").glob("*.json")}
    assert {"decision_test.json", "baseline_test.json"} <= names
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "入力データごとの 1 件の形: x (1,), photo (3, 8, 8)" in log


def sounds_project(root: Path, rates: dict) -> tuple[Path, Any]:
    """
    表に音声の列を 2 つ足した問題の, データセットを置いたプロジェクトを作る
    関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    rates: dict
        音声の列から, リサンプリングでそろえる周波数 (None なら, そろえる手順
        を置かない)

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    script: Any
        学習のスクリプトのモジュール
    """
    # どの音声も 16000 Hz の短い音
    eda = pytest.importorskip("ml_eda")
    folder = root / "sounds"
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for index in range(COUNT):
        row = {"price": float(index % 7), "sold": ["no", "yes"][index % 2]}
        for name in rates:
            row[name] = f"{name}_{index:02d}.wav"
            with wave.open(str(folder / row[name]), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(rng.integers(-999, 999, 1600)
                                .astype("<i2").tobytes())
        rows.append(row)
    table = folder / "sounds.csv"
    pd.DataFrame(rows).to_csv(table, index=False)

    # 表の列と, 音声ごとの手順
    problem = attach_data(example_problem("解約の引き止め"), str(table))
    for key, value in [("information.known", ["price"]),
                       ("information.forbidden", []),
                       ("action.current", None),
                       *TASKS["classification"].items(),
                       ("ml.parts.0.method", "finetune")]:
        problem = answer(problem, key, value)
    recipe = recipe_from(problem)["recipe"]
    recipe["steps"] = [{"op": "drop_columns", "columns": list(rates)}]
    recipe["materials"] = [{
        "name": name, "kind": "audio", "column": name,
        "item_steps": [
            *([] if rate is None else [{"op": "resample", "rate": rate}]),
            {"op": "mix_channels", "channels": 1},
            {"op": "fix_length", "seconds": 0.1},
        ],
    } for name, rate in rates.items()]
    problem = apply_recipe(problem, recipe)["problem"]
    project = root / "project"
    make_project(problem, project, accept_errors=True)
    eda.export_dataset(eda.load_data(table), problem["data"]["recipe"],
                       project / "outputs" / "dataset")
    script = load_script(project, f"{root.name}_sounds")

    return project, script


def test_sound_rates_by_material(tmp_path: Path) -> None:
    """
    音声の入力データが 2 つあれば, 部品の受け取る周波数を, つながる入力データの手順と
    比べることを確かめる関数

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
    project, script = sounds_project(tmp_path, {"near": 16000, "far": 8000,
                                                "raw": None})
    dataset = project / "outputs" / "dataset"
    place = project / "models" / "model.yaml"

    def told(**wanted: int) -> tuple[Any, list]:
        """部品の周波数を書いた定義で比べ, 止める文と残す文を返す関数"""
        # 定義の入力は, データセットの入力データと逆の順に書く
        nodes = {f"{name}_body": {
            "unit": "hf.PretrainedLayer", "inputs": {"input_values": name},
            "params": {"model_name": "someone/speech", "sampling_rate": rate},
        } for name, rate in wanted.items()}
        place.write_text(yaml.safe_dump({
            "format_version": 1, "name": "sounds", "nodes": nodes,
            "inputs": {name: {"shape": [2, 1, 1600]}
                       for name in ("raw", "far", "near", "x")},
            "outputs": {"y": "near_body"},
        }), encoding="utf-8")
        problem = script.recipe_problems(place, dataset, list(nodes))

        return problem, list(script.METHOD_NOTES)

    # 合っていれば何も言わない. 違えば, その入力データの周波数で伝える
    assert told(near=16000, far=8000) == (None, [])
    for wanted, name, rates in (
        ({"near": 16000, "far": 16000}, "far", (8000, 16000)),
        ({"near": 8000, "far": 8000}, "near", (16000, 8000)),
    ):
        problem, notes = told(**wanted)
        assert f"データセットの音声は {rates[0]} Hz" in problem and not notes
        assert f"ノード {name}_body は {rates[1]} Hz" in problem

    # そろえる手順の無い入力データだけを, 確かめられないと伝える
    problem, notes = told(near=16000, raw=16000)
    assert problem is None and len(notes) == 1 and "raw_body" in notes[0]


def test_materials_array_columns(tmp_path: Path) -> None:
    """
    数値の配列に表の列を足した問題も, 学習と推論パッケージまで止まらずに
    終わることを確かめる関数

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
    source = write_values(tmp_path / "field.npz")
    problem = value_problem(source)
    recipe = recipe_from(problem)["recipe"]
    recipe["materials"] = [{**COLUMNS, "columns": ["lift"]}]
    problem = apply_recipe(problem, recipe)["problem"]
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    text = (project / "README.md").read_text(encoding="utf-8")
    assert "`x` (数値の配列), `columns` (表の列)" in text

    dataset = project / "outputs" / "dataset"
    eda.export_dataset(eda.load_data(source), recipe, dataset)
    (project / "models" / "model.yaml").write_text(yaml.safe_dump(
        joined_spec(eda.model_inputs(dataset)["inputs"], 1)
    ), encoding="utf-8")
    log = (trained_run(project) / "train.log").read_text(encoding="utf-8")
    assert "1 件の形: x (1, 16, 16), columns (1,)" in log


def test_materials_photo_copy(tmp_path: Path) -> None:
    """
    表に場所を書いた写真を, 同じ位置関係で data にコピーし, README に件数と
    大きさを書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = write_shelves(tmp_path)
    names = pd.read_csv(table)["photo"]
    size = sum((table.parent / name).stat().st_size for name in names)
    project = tmp_path / "project"
    written = make_project(shelves_problem(table), project,
                           accept_errors=True)
    assert written[-3:] == ["data/goods.csv", "data/shelf_0", "data/shelf_1"]
    for name in names:
        assert (project / "data" / name).read_bytes() == (
            table.parent / name).read_bytes()
    text = (project / "README.md").read_text(encoding="utf-8")
    assert f"({COUNT} 件, 合計 {size_text(size)})" in text
    assert "見つからず" not in text

    # プロジェクトの問題の設定から, 同じ場所にも別の場所にも書き出せる
    copied = yaml.safe_load((project / "problem.yaml")
                            .read_text(encoding="utf-8"))
    make_project(copied, project, overwrite=True, accept_errors=True)
    make_project(copied, tmp_path / "again", accept_errors=True)
    assert (tmp_path / "again" / "data" / names[0]).is_file()

    # 写真だけが先にある場所は, 上書きする前に止まる
    other = tmp_path / "other" / "data" / "shelf_0"
    other.mkdir(parents=True)
    (other / "item_00.png").write_bytes(b"")
    with pytest.raises(ValueError, match="shelf_0/item_00.png が既に"):
        make_project(copied, tmp_path / "other", accept_errors=True)
    assert (other / "item_00.png").read_bytes() == b""


def test_materials_photo_missing(tmp_path: Path) -> None:
    """
    写真が見つからないか, 表のフォルダの外を指すときは, コピーせずに README
    で伝え, 名前の違うファイルへのリンクは中身をコピーすることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = write_shelves(tmp_path)
    data = pd.read_csv(table)
    (table.parent / data["photo"][0]).unlink()
    outside = tmp_path / "outside.png"
    shutil.copy(table.parent / data["photo"][1], outside)
    (table.parent / "linked.png").symlink_to(
        table.parent / data["photo"][2]
    )
    data.loc[1, "photo"] = "../outside.png"
    data.loc[2, "photo"] = "linked.png"
    data.to_csv(table, index=False)

    project = tmp_path / "project"
    make_project(shelves_problem(table), project, accept_errors=True)
    text = (project / "README.md").read_text(encoding="utf-8")
    assert f"({COUNT - 2} 件, 合計" in text
    assert "2 件は, 表のファイルのあるフォルダの中に見つからず" in text
    assert "`shelf_0/item_00.png` など" in text
    linked = project / "data" / "linked.png"
    assert linked.is_file() and not linked.is_symlink()
    assert not (project / "outside.png").exists()


def test_materials_photo_origin(tmp_path: Path) -> None:
    """
    表のファイルだけをコピーした問題の設定 (画面から入れたデータ) でも, 元の
    表の隣から写真をコピーすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    table = write_shelves(tmp_path)
    problem = shelves_problem(table, copy_to=tmp_path / "copied")
    assert not (tmp_path / "copied" / "shelf_0").exists()
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    assert len(list((project / "data").glob("shelf_*/*.png"))) == COUNT


@pytest.mark.parametrize("material", [TEXT, PHOTO, {
    **COLUMNS, "columns": ["price", "description"]
}])
def test_materials_columns_used(tmp_path: Path, material: dict) -> None:
    """
    使ってはいけない列と分からない列を入力データに選ぶと, 手順で落としていても
    食い違いとして伝え, 「削除する」で入力データからも外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    material: dict
        足す入力データ

    Returns
    ----------
    None
    """
    column = material.get("column", "description")
    problem = goods_problem(tmp_path, "table", TASKS["classification"])
    recipe = with_materials(problem, "table", [material])["data"]["recipe"]
    dropped = recipe["steps"][-1]["columns"]
    assert column in dropped

    # 使ってはいけない列
    banned = answer(problem, "information.forbidden", [column])
    conflicts = [item for item in apply_recipe(banned, recipe)["conflicts"]
                 if item["id"] == "information.forbidden"]
    assert [item["level"] for item in conflicts] == ["error"]
    assert f"{column} は足した入力データにも選んでいる" in conflicts[0]["message"]

    # 分からない列. 削除すると, 入力データからも外れる
    unknown = answer(problem, "information.unknown", [column])
    result = apply_recipe(unknown, recipe)
    assert column in [item["column"] for item in result["choices"]]
    settled = resolve_choice(result["problem"], column, "drop")
    left = get_value(settled, "data.recipe")
    assert left.get("materials") == (
        [{**material, "columns": ["price"]}] if "columns" in material
        else None
    )
    assert left["steps"][-1]["columns"] == dropped
    again = apply_recipe(settled, left)
    assert column not in [item["column"] for item in again["choices"]]

    # 分かる列に移せば, 入力データのまま使う
    kept = resolve_choice(result["problem"], column, "known")
    assert get_value(kept, "data.recipe")["materials"] == [material]
    assert column in kept["information"]["known"]


def test_materials_features() -> None:
    """
    学習済みの tokenizer をかけた入力データを足したときも, 学習に要る機能に
    huggingface が入ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    step = {"op": "pretrained_tokenizer", "model": "some/model", "length": 8}
    assert recipe_features({"materials": [TEXT]}) == []
    assert recipe_features(
        {"materials": [{**TEXT, "item_steps": [step]}]}
    ) == ["huggingface"]


@pytest.mark.parametrize("task", list(TASKS))
@pytest.mark.parametrize("method", [
    "scratch", "head", "partial", "finetune"
])
def test_materials_script(tmp_path: Path, task: str, method: str) -> None:
    """
    入力データを足したときだけ, 入力データの組を受け取る学習のコードになり, 配列が 1 つ
    のつもりの書き方が残らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    task: str
        タスク
    method: str
        作り方

    Returns
    ----------
    None
    """
    problem = goods_problem(tmp_path, "image", {
        **TASKS[task], "ml.parts.0.method": method
    })
    make_project(problem, tmp_path / "single", accept_errors=True)
    single = (tmp_path / "single" / "train.py").read_text(encoding="utf-8")
    assert "INPUT_ROWS" in single and "INPUT_PLACES" not in single

    make_project(with_materials(problem, "image", [COLUMNS, TEXT]),
                 tmp_path / "several", accept_errors=True)
    script = (tmp_path / "several" / "train.py").read_text(encoding="utf-8")
    ast.parse(script)
    assert "INPUT_PLACES" in script
    assert single_forms(script) == []


@pytest.mark.parametrize("kind, sets", [
    ("image", [[COLUMNS], [TEXT], [COLUMNS, TEXT]]),
    ("text", [[COLUMNS]]), ("table", [[TEXT], [PHOTO], [PHOTO, TEXT]]),
])
def test_outdated_code(tmp_path: Path, kind: str, sets: list) -> None:
    """
    書き出した学習のコードが古いという答えが, 今の問題の設定から書き出し直し
    たコードとの違いに合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        先頭の入力データの種類
    sets: list
        足す入力データの組

    Returns
    ----------
    None
    """
    plain = goods_problem(tmp_path, kind, TASKS["classification"])
    problems = [plain, *(with_materials(plain, kind, item) for item in sets)]
    # 入力データを足さずに反映したレシピ
    problems.append(apply_recipe(
        plain, recipe_from(plain)["recipe"]
    )["problem"])
    written = []
    for index, problem in enumerate(problems):
        place = tmp_path / f"project{index}"
        make_project(problem, place, accept_errors=True)
        codes = {path.relative_to(place): path.read_text(encoding="utf-8")
                 for path in place.rglob("*.py")}
        written.append((load_problem(place / "problem.yaml"), codes))
    assert len({answer_version(problem) for problem in problems}) == 1
    for before, codes in written:
        for problem, (_, fresh) in zip(problems, written):
            reason = None if codes == fresh else OUTDATED_MATERIALS
            assert outdated_code(before, problem) == reason
    assert outdated_code(written[0][0], problems[1]) == OUTDATED_MATERIALS

    # 答えが変わっていれば, 入力データよりも先に伝える
    changed = answer(problems[1], "ml.parts.0.positive", "no")
    assert outdated_code(written[0][0], changed) == OUTDATED_ANSWERS
    assert outdated_code(written[1][0], changed) == OUTDATED_ANSWERS


def test_outdated_code_of_parts() -> None:
    """
    式で組み立てる問題では答えだけを比べ, 段が 2 つ以上の問題は, 段を取り出し
    て渡すよう断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 同じ入力データの違いでも, 式で組み立てない問題では古いと答える
    added = {"data": {"recipe": {"materials": [COLUMNS]}}}
    problem = example_problem("総菜を作る量")
    assert outdated_code(problem, {**problem, **added}) == OUTDATED_MATERIALS
    composed = answer(problem, "ml.parts.0.role", "compose")
    assert is_composed(composed)
    assert outdated_code(composed, {**composed, **added}) is None

    chained = add_part(example_problem("総菜を作る量"), "仕上げ")
    with pytest.raises(ValueError, match="書き出した学習のコードとの比較"):
        outdated_code(chained, chained)


def test_materials_readme(tmp_path: Path) -> None:
    """
    README が, 足した入力データの列と, モデルの入力の名前を案内することを確かめる
    関数. 入力データが 1 つなら, 入力 1 つのモデルの案内のまま

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = goods_problem(tmp_path, "image", TASKS["classification"])
    make_project(problem, tmp_path / "single", accept_errors=True)
    single = (tmp_path / "single" / "README.md").read_text(encoding="utf-8")
    assert "入力 1 つと出力 1 つのモデル" in single
    assert "materials" not in single

    make_project(with_materials(problem, "image", [COLUMNS, TEXT]),
                 tmp_path / "several", accept_errors=True)
    text = (tmp_path / "several" / "README.md").read_text(encoding="utf-8")
    assert "入力データごとの入力と出力 1 つのモデル" in text
    assert "`columns` (表の列 `price`), `text` (文の列 `description`)" in text
    assert "`x` (画像), `columns` (表の列), `text` (文)" in text
    assert "`num_embeddings` は, `model_inputs` の `inputs` の" in text
    assert "同梱の例は入力が 1 つ" not in text


def test_materials_readme_columns(tmp_path: Path) -> None:
    """
    README の学習に使わない列に, 入力データに選んだ列を書かず, 学習済みの重みを元にする
    ときは同梱の例に入力を足すことを案内することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = goods_problem(tmp_path, "table", {
        **TASKS["classification"], "ml.parts.0.method": "finetune",
        "information.unknown": ["description", "loss"],
    })
    make_project(problem, tmp_path / "single", accept_errors=True)
    single = (tmp_path / "single" / "README.md").read_text(encoding="utf-8")
    assert "使ってはいけない列): `description`, `loss`" in single

    make_project(with_materials(problem, "table", [TEXT]),
                 tmp_path / "several", accept_errors=True)
    text = (tmp_path / "several" / "README.md").read_text(encoding="utf-8")
    assert "使ってはいけない列): `loss`" in text
    assert "同梱の例は入力が 1 つ" in text


def test_materials_uncompared(tmp_path: Path) -> None:
    """
    写真に表の列を足した問題で, 今のやり方と比べない理由に, 学習に使う列が
    無いと書かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = goods_problem(tmp_path, "image", {
        **TASKS["classification"],
        "action.current": {"type": "column", "column": "called"},
    })
    make_project(problem, tmp_path / "single", accept_errors=True)
    make_project(with_materials(problem, "image", [COLUMNS]),
                 tmp_path / "several", accept_errors=True)
    single, several = (
        (tmp_path / name / "README.md").read_text(encoding="utf-8")
        for name in ("single", "several")
    )
    assert "データセットに学習に使う列が無く" in single
    assert "データセットに学習に使う列が無く" not in several
    assert "元のデータの同じ行で比べるコードをまだ書き出せない" in several


def test_materials_stopped(tmp_path: Path) -> None:
    """
    定義の入力の名前が入力データの名前と違うときと, データセットの入力データが 1 つの
    ときは, 学習の前に直し方を示して止まることを確かめる関数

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
    project, spec, source = prepared_project(
        tmp_path, "image", [COLUMNS], TASKS["classification"], 2
    )
    renamed = copy.deepcopy(spec)
    renamed["inputs"]["price"] = renamed["inputs"].pop("columns")
    renamed["nodes"]["join"]["inputs"]["xs"][1] = "price"
    place = project / "models" / "model.yaml"
    place.write_text(yaml.safe_dump(renamed), encoding="utf-8")
    done = run_train(project)
    assert done.returncode == 1 and "['price', 'x']" in done.stdout
    assert "['columns', 'x']" in done.stdout

    # 入力データを足さずに書き出し直したデータセット
    recipe = yaml.safe_load((project / "problem.yaml")
                            .read_text(encoding="utf-8"))["data"]["recipe"]
    del recipe["materials"]
    recipe["steps"] = []
    eda.export_dataset(eda.load_data(source, loader="image_folder"), recipe,
                       project / "outputs" / "dataset", overwrite=True)
    done = run_train(project)
    assert done.returncode == 1 and "入力データが 1 つだけ" in done.stdout
    assert not list((project / "outputs").glob("*/*/*/run.json"))


def test_materials_refused(tmp_path: Path) -> None:
    """
    値やクラスを当てない問題 (部品を組む学習のコード) では, 入力データを足した
    レシピのプロジェクトを書き出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 音声から文を出す問題
    problem = problem_of("assembly", {"ml.parts.0.evaluation.metric": "cer"})
    assert skeleton_type(problem) == "assembly"
    make_project(problem, tmp_path / "single", accept_errors=True)
    problem["data"]["recipe"] = {"materials": [COLUMNS]}
    with pytest.raises(ValueError, match="値かクラスを当てる問題だけ"):
        make_project(problem, tmp_path / "several", accept_errors=True)

    # 書き出す前の確認も, 同じ理由を伝える
    assert "値かクラスを当てる問題だけ" in str(project_error(problem))
    found = project_finding(problem)
    assert found is not None and found["id"] == "data.recipe"
    assert not (tmp_path / "several").exists()
