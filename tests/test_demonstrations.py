"""
ロボットの実演の記録 (LeRobot の形のフォルダ) を入れて, 人の実演をまねる課題の
判定, 答え, レシピの下書き, 学習のコードを確認するテスト
"""
import io
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_quest import (
    answer, apply_recipe, attach_data, check, form_support, get_value,
    handoff, make_project, new_problem, project_error, questions,
    recipe_from, record_project, resolve_choice
)
from ml_quest.form import IMITATION_CAUTION, IMITATION_NAME
from ml_quest.materials import added_materials
from ml_quest.questions import DEMONSTRATION_LOADER

from test_materials import TRAINING, joined_spec, trained_run

PART = "ml.parts.0"
ROLE = f"{PART}.role"

# 実演の数, 1 つの実演の時刻の数, 状態と行動の名前 (tilt は動かさない軸)
EPISODES, LENGTH = 6, 10
STATE, ACTION = ["x", "y"], ["dx", "dy", "grip", "tilt"]

# 状態とカメラのほかに, 記録に入る列
OTHERS = ["episode", "frame", "timestamp"]

# 残りの必須の問いのうち, 選択肢の先頭でない値で答えるもの
GIVEN = {f"{PART}.method": "scratch", f"{PART}.evaluation.metric": "mae"}


def write_records(root: Path, cameras: tuple = (), tasks: int = 2) -> Path:
    """
    小さな LeRobot の形のフォルダを作る関数

    Parameters
    ----------
    root: Path
        作る場所
    cameras: tuple = ()
        カメラの名前 (画像は parquet の中に入れる)
    tasks: int = 2
        指示の文の種類の数

    Returns
    ----------
    root: Path
        作った場所
    """
    pytest.importorskip("pyarrow")
    image = pytest.importorskip("PIL.Image")
    rng = np.random.default_rng(0)
    rows = []
    for episode in range(EPISODES):
        for step in range(LENGTH):
            row: dict[str, Any] = {
                "observation.state": [float(episode), float(step)],
                "action": [episode + step / 100, float(-step), step % 2,
                           0.3],
                "timestamp": step / 10, "frame_index": step,
                "episode_index": episode, "task_index": episode % tasks,
            }
            for name in cameras:
                stream = io.BytesIO()
                pixels = rng.integers(0, 255, (8, 12, 3), dtype=np.uint8)
                image.fromarray(pixels).save(stream, "PNG")
                row[f"observation.images.{name}"] = {
                    "bytes": stream.getvalue(), "path": None
                }
            rows.append(row)
    file = root / "data" / "chunk-000" / "file-000.parquet"
    file.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(file, index=False)

    # 形の説明と指示の文
    (root / "meta").mkdir()
    pd.DataFrame({"task_index": range(tasks)}, index=[
        "move the box", "open the lid"
    ][:tasks]).to_parquet(root / "meta" / "tasks.parquet")
    features = {
        "observation.state": {"dtype": "float32", "shape": [2],
                              "names": STATE},
        "action": {"dtype": "float32", "shape": [4], "names": ACTION},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        **{name: {"dtype": "int64", "shape": [1], "names": None}
           for name in ("frame_index", "episode_index", "task_index")},
        **{f"observation.images.{name}": {
            "dtype": "image", "shape": [8, 12, 3],
            "names": ["height", "width", "channels"]
        } for name in cameras},
    }
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 10, "total_episodes": EPISODES,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}"
                     ".parquet",
        "features": features,
    }), encoding="utf-8")

    return root


def robot_problem(
    materials: list[str], records: Optional[Path] = None, steps: int = 2,
    first: Optional[str] = None
) -> dict:
    """
    ロボットの動きを実演から学ぶ課題の形に答えた問題の設定を作る関数

    Parameters
    ----------
    materials: list[str]
        材料
    records: Optional[Path] = None
        実演の記録のフォルダ (None なら入れない)
    steps: int = 2
        まとめて出す歩数
    first: Optional[str] = None
        data なら記録を先に入れ, act なら「観測から動作を決める」の役割を先に
        選ぶ (None なら, 形に答えた後で記録を入れる)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if records is not None:
        eda = pytest.importorskip("ml_eda")
        if DEMONSTRATION_LOADER not in eda.LOADERS:
            pytest.skip("実演の記録を読める ML-EDA が要る")
    problem = answer(new_problem("腕の動き"), "issue.kind", "build")
    problem = answer(problem, "ml.use", True)
    if records is not None and first is not None:
        problem = attach_data(problem, records, options={"chunk": steps})
    if first == "act":
        problem = answer(problem, ROLE, "act")
    for axis, values in (("keeps", ["behavior"]), ("materials", materials),
                         ("shapes", ["motion"]), ("clues", ["human"])):
        if first != "act" or axis != "keeps":
            problem = answer(problem, f"{PART}.{axis}", values)
    if records is not None and first is None:
        problem = attach_data(problem, records, options={"chunk": steps})

    return problem


def finished(problem: dict) -> dict:
    """
    残りの必須の問いに答えた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    problem: dict
        必須の問いに全て答えた問題の設定
    """
    for _ in range(30):
        left = [item for item in questions(problem) if item["applies"]
                and item["required"] and not item["answered"]]
        if not left:
            break
        choices = left[0].get("choices") or [{"value": "試しの答え"}]
        problem = answer(problem, left[0]["id"], GIVEN.get(
            left[0]["id"], choices[0]["value"]
        ))

    return problem


def action_names(steps: int) -> list[str]:
    """
    まとめる歩数から, 正解の列の名前の並びを返す関数

    Parameters
    ----------
    steps: int
        まとめる歩数

    Returns
    ----------
    names: list[str]
        歩の順に, その中を行動の順に並べた名前 (1 歩なら歩の番号が無い)
    """
    names = [f"action_{name}" for name in ACTION] if steps == 1 else [
        f"action_{step}_{name}" for step in range(steps) for name in ACTION
    ]

    return names


@pytest.mark.parametrize("materials", [
    ["image", "series"], ["image", "series", "text"], ["trajectory"],
    ["series"], ["points"],
])
def test_robot_answers_are_ready(materials: list[str]) -> None:
    """
    ロボットの課題として自然に答えると, 「実演をまねる」の雛形に決まる.
    評価の値が良くても成功は分からないことと, 記録の入れ方を伝える

    Parameters
    ----------
    materials: list[str]
        材料

    Returns
    ----------
    None
    """
    problem = robot_problem(materials)
    assert get_value(problem, ROLE) == "predict"
    support = form_support(problem)
    assert support["status"] == "ready"
    assert f"「{IMITATION_NAME}」" in support["text"]
    assert IMITATION_CAUTION in support["text"]
    assert any("LeRobot" in text for text in support["next"])
    assert any(item["level"] == "info"
               and item["id"] == f"{PART}.evaluation.metric"
               and "成功するとは限りません" in item["message"]
               for item in check(problem))


def test_other_robots_are_not_ready() -> None:
    """
    実演でなく報酬から学ぶ課題, 手がかりが正解だけの課題, 点群と関節の角度を
    一緒に使う課題は, 実演をまねる雛形に決めない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problems = [answer(robot_problem(["image"]), f"{PART}.clues", [clue])
                for clue in ("reward", "labels")]
    for problem in [*problems, robot_problem(["points", "series"])]:
        assert get_value(problem, ROLE) != "predict"
        assert form_support(problem)["status"] != "ready"


@pytest.mark.parametrize("cameras, materials, first", [
    (("top", "wrist"), ["image", "series", "text"], None),
    (("top", "wrist"), ["image", "series", "text"], "act"),
    ((), ["trajectory"], None), ((), ["trajectory"], "act"),
])
def test_records_decide_answers(
    tmp_path: Path, cameras: tuple, materials: list[str],
    first: Optional[str]
) -> None:
    """
    実演の記録を入れると, 先に役割を選んでも後からでも, 正解にする行動, 学習に
    使う列, 実演ごとの分割, 材料の組が決まり, 残りの問いに答えると, そのまま
    書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cameras: tuple
        カメラの名前
    materials: list[str]
        材料
    first: Optional[str]
        先に入れるもの (robot_problem)

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records", cameras)
    problem = robot_problem(materials, records, first=first)
    targets = action_names(2)
    images = [f"camera_{name}" for name in cameras]
    assert get_value(problem, ROLE) == "predict"
    assert [get_value(problem, f"{PART}.target.column"),
            *get_value(problem, f"{PART}.target.extra")] == targets
    assert get_value(problem, f"{PART}.group_column") == "episode"
    assert get_value(problem, "information.known") == [
        *images, *(f"state_{name}" for name in STATE), "task"
    ]
    assert set(OTHERS) <= set(get_value(problem, "information.forbidden"))

    # 下書きをそのまま反映しても, 食い違いも選ぶ問いも出ない
    problem = finished(problem)
    assert project_error(problem) is None
    assert not [item for item in check(problem) if item["level"] != "info"]
    recipe = recipe_from(problem)["recipe"]
    assert recipe["targets"] == targets
    assert (recipe["split"]["method"], recipe["split"]["column"]) == (
        "group", "episode"
    )
    result = apply_recipe(problem, recipe)
    assert (result["changes"], result["conflicts"], result["choices"]) == (
        [], [], []
    )
    names = [item["name"] for item in added_materials(problem)]
    assert names == ([*(["robot_state"] if cameras else []), *images[1:],
                      "instruction"])
    assert added_materials(result["problem"]) == added_materials(problem)


def test_chosen_columns_reach_recipe(tmp_path: Path) -> None:
    """
    正解の行動を減らし, 使わない列を決めると, レシピの下書きに入る. 正解は
    選んだ順でなく歩と行動の順に並び, 後で空にした答えは入れ直さない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records", ("top", "wrist"))
    problem = robot_problem(["image", "series"], records)
    extra = f"{PART}.target.extra"
    problem = answer(problem, extra, action_names(2)[:0:-1])
    problem = answer(problem, "information.known", ["camera_top", "state_x"])
    problem = finished(answer(problem, "information.forbidden", None))
    recipe = recipe_from(problem)["recipe"]
    assert recipe["targets"] == action_names(2)
    assert recipe["materials"] == [
        {"name": "robot_state", "kind": "table", "columns": ["state_x"]}
    ]
    assert apply_recipe(problem, recipe)["choices"] == []

    # 正解が 1 つだけなら targets を書かない (ML-EDA の決まり)
    single = answer(problem, extra, None)
    single = answer(single, f"{PART}.materials", ["image", "series", "text"])
    assert not get_value(single, extra)
    recipe = recipe_from(single)["recipe"]
    assert "targets" not in recipe and recipe["target"] == "action_0_dx"


def test_step_count_can_change(tmp_path: Path) -> None:
    """
    まとめる歩数を変えて記録を入れ直すと, 正解の列だけが替わり, 自分で決めた
    使う列は残る. 表のデータに替えると, 記録の分は消える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records")
    problem = robot_problem(["trajectory"], records)
    problem = answer(problem, "information.known", ["state_x"])
    for steps in (3, 1):
        problem = attach_data(problem, records, options={"chunk": steps})
        assert [get_value(problem, f"{PART}.target.column"),
                *get_value(problem, f"{PART}.target.extra")] == (
                    action_names(steps))
        assert get_value(problem, "information.known") == ["state_x"]

    table = tmp_path / "table.csv"
    pd.DataFrame({"x": [1.0, 2.0], "dx": [0.1, 0.2]}).to_csv(table,
                                                             index=False)
    assert get_value(attach_data(problem, table),
                     "data.demonstrations") is None


@pytest.mark.parametrize("known, dropped", [
    (["x", "y"], ["member"]), (["x", "y", "member"], []),
])
def test_split_column_is_not_learned(
    known: list[str], dropped: list[str]
) -> None:
    """
    ロボットでない表の課題でも, 分割に使う列は下書きで学習に入れない. 使う
    列に入れたときと, レシピで使ったときは, 外すように伝えて外せる

    Parameters
    ----------
    known: list[str]
        予測の時点で分かる列
    dropped: list[str]
        下書きが落とす列

    Returns
    ----------
    None
    """
    problem = answer(new_problem("値の予測"), "issue.kind", "build")
    problem = answer(problem, "ml.use", True)
    for key, value in {
        ROLE: "predict", f"{PART}.target.kind": "column",
        "information.columns": ["x", "y", "member", "amount"],
        f"{PART}.target.column": "amount", f"{PART}.task": "regression",
        "information.known": known, f"{PART}.group_column": "member",
    }.items():
        problem = answer(problem, key, value)
    problem = finished(problem)
    assert handoff(problem)["data"]["drop"] == dropped
    told = [item["message"] for item in check(problem)
            if item["id"] == "information.known"
            and "分割に使う列" in item["message"]]
    assert bool(told) == ("member" in known)
    assert all("外してください" in text for text in told)

    # レシピで使うと, 削除を先に勧める. 削除しても分割の列は残る
    recipe = recipe_from(problem)["recipe"]
    used = {**recipe, "steps": [step for step in recipe["steps"]
                                if step["op"] != "drop_columns"]}
    result = apply_recipe(problem, used)
    asked = [(item["column"], item["options"]) for item in result["choices"]]
    assert asked == [("member", ["drop", "known"])][:len(dropped)]
    if dropped:
        assert "分割には使えます" in result["choices"][0]["message"]
        fixed = resolve_choice(result["problem"], "member", "drop")
        recipe = get_value(fixed, "data.recipe")
        assert recipe["split"]["column"] == "member"
        assert recipe["steps"][-1] == {"op": "drop_columns",
                                       "columns": ["member"]}
        assert apply_recipe(fixed, recipe)["choices"] == []


@pytest.mark.parametrize("cameras, materials", [
    (("top", "wrist"), ["image", "series", "text"]), ((), ["trajectory"]),
])
def test_robot_train_script_runs(
    tmp_path: Path, cameras: tuple, materials: list[str]
) -> None:
    """
    実演の記録から書き出したコードで学習が推論パッケージまで終わり, 記録の
    フォルダから出した行動の並びが, 学習したモデルの出力と一致することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cameras: tuple
        カメラの名前
    materials: list[str]
        材料

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    inference = pytest.importorskip("ml_inference")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    torch = pytest.importorskip("torch")
    if not hasattr(inference, "actions_of"):
        pytest.skip("行動の並びを返せる ML-Inference が要る")
    records = write_records(tmp_path / "records", cameras)
    problem = finished(robot_problem(materials, records))
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "出力の大きさは 8." in readme
    assert "(件数, 2, 4) の配列" in readme
    assert "成功するとは限らない" in readme

    # データの分析とモデルの作成・選定の段階の代わり
    places = record_project(problem, project)["project"]
    stage = recipe_from(problem)
    data = eda.load_data(stage["load"]["path"], loader=stage["load"]["loader"],
                         **stage["load"]["options"])
    eda.export_dataset(data, stage["recipe"], Path(places["dataset"]))
    inputs = eda.model_inputs(places["dataset"])
    assert inputs["outputs"] == 8
    spec = joined_spec(inputs["inputs"], 8)
    Path(places["model_spec"]).parent.mkdir(exist_ok=True)
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")
    run = trained_run(project)

    # 推論パッケージに記録のフォルダを渡すと, 歩ごとの行動になる
    bundle = inference.load_bundle(run / "inference")
    result = inference.predict(bundle, records)
    actions = inference.actions_of(bundle, result)
    assert actions.shape == (EPISODES * LENGTH, 2, len(ACTION))
    assert inference.describe_bundle(bundle)["actions"] == {
        "names": ACTION, "steps": 2
    }

    # 学習したモデルに, 材料を名前で渡した出力. 状態の組は 1 件ずつ違うので,
    # 標準化した状態で件を合わせる
    model = modelcontrol.build_model(spec)
    model.load_state_dict(torch.load(run / "final_model.pt",
                                     weights_only=True))
    model.eval()
    dataset = eda.load_dataset(places["dataset"])
    learned = [item["name"] for item in dataset.info.get("features") or []]
    assert learned == ["state_x", "state_y"]
    names = [item["name"] for item in inputs["inputs"]]
    center = next(step for step in dataset.recipe["steps"]
                  if step["op"] == "standardize")["state"]["values"]
    states = np.stack([
        (result[name] - center[name][0]) / center[name][1]
        for name in learned
    ], axis=1)
    _, y_train = dataset.tensors("train")
    for split, frame in dataset.frames.items():
        with torch.no_grad():
            output = model(**dict(zip(names, dataset.tensors(split)[0])))
        width = y_train.std(dim=0)
        width[ACTION.index("tilt")::len(ACTION)] = 1.0
        output = output * width + y_train.mean(dim=0)
        places = [int(np.abs(states - row).sum(axis=1).argmin())
                  for row in frame[learned].to_numpy()]
        assert len(set(places)) == len(frame)
        assert np.allclose(output.numpy().reshape(-1, 2, len(ACTION)),
                           actions[places], atol=1e-3)
