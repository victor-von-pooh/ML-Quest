"""
正解の種類が表の列で出力の形が座標の問題 (座標の列 x, y を当てる回帰) を,
列の予測の枠に座標の部品を差して書き出し, 学習から推論パッケージまで
通すことを確認するテスト

画像と指示の文からつかむ位置や置く位置を決める課題 (VLM のピックアンド
プレイス) の回り道として, 1 回の動作を 1 行にした表で座標の列を当てる形
"""

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from ml_quest import (
    answer, attach_data, check, example_problem, make_project, project_error,
    recipe_from, record_project
)
from ml_quest.frames import missing_part
from ml_quest.questions import TOLERANCE
from ml_quest.skeleton import UNWRITTEN

# 学習の呼び方は, 他の骨組みのテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_content_skeleton import TRAINING  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 表の行の数
ROWS = 200

# 表の列
COLUMNS = ("pick_id", "object_x", "object_y", "direction", "x", "y")

# 位置の指標
POSITION_METRICS = ["position_error", "within_tolerance"]


def write_placements(root: Path) -> Path:
    """
    1 回の置く動作を 1 行にした表の CSV を作る関数

    Parameters
    ----------
    root: Path
        書き出す場所

    Returns
    ----------
    path: Path
        CSV のファイル (pick_id, object_x, object_y, direction, x, y. 置く
        位置 x, y は, 物の位置から指示の向き (左は -1, 右は 1) に 0.1
        ずらした位置)
    """
    # 物の位置と指示の向きから置く位置が決まる表
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    object_x = rng.uniform(0.0, 1.0, ROWS)
    object_y = rng.uniform(0.0, 1.0, ROWS)
    direction = rng.choice([-1, 1], ROWS)
    frame = pd.DataFrame({
        "pick_id": range(ROWS), "object_x": object_x, "object_y": object_y,
        "direction": direction, "x": object_x + 0.1 * direction,
        "y": object_y + rng.normal(0.0, 0.01, ROWS),
    })
    path = root / "placements.csv"
    frame.to_csv(path, index=False)

    return path


def placement_answers(
    problem: dict, metric: str, kind: str = "decide"
) -> dict:
    """
    問題の設定に, 座標の列 x, y を出力の形が座標の回帰で当てる答えを
    入れる関数

    Parameters
    ----------
    problem: dict
        列の予測の問題の設定
    metric: str
        最良を選ぶ指標
    kind: str = "decide"
        課題の種類 (decide の他では損得を聞かないので, ずれの上限は指標の
        問いに答える)

    Returns
    ----------
    problem: dict
        答えを入れた問題の設定
    """
    # 表の列, 回り道の答え (表の列, 座標, 回帰), 位置を決めて動かす型
    problem = answer(problem, "issue.kind", kind)
    decides = kind == "decide"
    tolerance = 0.05 if metric == "within_tolerance" and not decides else None
    for key, value in (
        ("information.columns", list(COLUMNS)),
        (f"{PART}.target.kind", "column"), (f"{PART}.output", "position"),
        (f"{PART}.task", "regression"), (f"{PART}.target.column", "x"),
        (f"{PART}.target.extra", ["y"]),
        ("information.known", ["object_x", "object_y", "direction"]),
        ("information.forbidden", ["pick_id"]),
        ("action.decision", {"type": "move", "tolerance": 0.05,
                             "failure_cost": 300} if decides else None),
        (f"{PART}.target.frame", "normalized"),
        (f"{PART}.evaluation.metric", metric), (TOLERANCE, tolerance),
    ):
        problem = answer(problem, key, value)

    return problem


def test_position_is_not_missing() -> None:
    """
    出力の形の座標は無い部品でなく, 正解の種類の座標だけが無い部品で
    止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert missing_part("output", "position") is None
    assert missing_part("target.kind", "position") is not None
    assert "position" in UNWRITTEN


def test_position_tasks_match_inference() -> None:
    """
    出力の形を座標にできるタスク (回帰だけ) が, ML-Inference の推論
    パッケージの座標の形を作れるタスクと同じことを確かめる関数
    (ML-Inference が無ければ飛ばす)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 依存できないので, 入っているときだけ比べる
    bundle = pytest.importorskip("ml_inference.bundle")
    assert tuple(bundle.FORM_TASKS["position"]) == ("regression",)

    # 回帰の他のタスクでは, 確認が出力の形に error を出す
    problem = placement_answers(example_problem("解約の引き止め"),
                                "position_error")
    for task in ("classification", "forecasting"):
        changed = answer(problem, f"{PART}.task", task)
        assert [item for item in check(changed)
                if item["id"] == f"{PART}.output"
                and item["level"] == "error"], task


@pytest.mark.parametrize("metric", POSITION_METRICS)
def test_column_position_writes(metric: str) -> None:
    """
    座標の列 x, y を出力の形が座標の回帰で当てる問題は, 位置を決めて
    動かす型と位置の指標を選んでも, error 無しで書き出せることを確かめる
    関数

    Parameters
    ----------
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    None
    """
    # 正解が複数でも位置を決めて動かす型は止めない
    problem = placement_answers(example_problem("解約の引き止め"), metric)
    errors = [item for item in check(problem) if item["level"] == "error"]
    assert errors == []
    assert project_error(problem) is None


def test_other_decisions_stop_with_extra() -> None:
    """
    正解が複数のとき, 位置を決めて動かす型の他の意思決定は今までどおり
    止めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 量を決める型は複数の正解では選べない
    problem = placement_answers(example_problem("解約の引き止め"),
                                "position_error")
    problem = answer(problem, "action.decision", {
        "type": "quantity", "under_cost": 1, "over_cost": 1,
    })
    messages = [item["message"] for item in check(problem)
                if item["id"] == f"{PART}.target.extra"
                and item["level"] == "error"]
    assert len(messages) == 1
    assert messages[0].startswith("正解が複数のときは")


@pytest.mark.parametrize("metric", POSITION_METRICS)
def test_one_column_compared(tmp_path: Path, metric: str) -> None:
    """
    座標の列が 1 つで, 今のやり方を列で書いた課題も書き出せて, 今のやり方
    との差の表を MAE で書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    metric: str
        最良を選ぶ指標

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = attach_data(example_problem("解約の引き止め"),
                          str(write_placements(tmp_path)),
                          copy_to=str(tmp_path / "copies"))
    problem = placement_answers(problem, metric, "build")
    problem = answer(problem, f"{PART}.target.extra", None)
    problem = answer(problem, "action.current",
                     {"type": "column", "column": "object_x"})
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project" / "train.py").read_text(encoding="utf-8")
    assert '"今のやり方との比較", compare_baseline,' in script
    assert "BETTER = {'mae': 'lower'}" in script


@pytest.mark.parametrize("metric, kind", [
    ("position_error", "decide"), ("within_tolerance", "decide"),
    ("within_tolerance", "build"),
])
def test_column_position_trains(
    tmp_path: Path, metric: str, kind: str
) -> None:
    """
    座標の列 x, y を当てるテンプレートを書き出して 1 エポック学習し, 位置の指標を
    記録して, 推論パッケージの出力の形が座標になることを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    metric: str
        最良を選ぶ指標
    kind: str
        課題の種類

    Returns
    ----------
    None
    """
    # 表を入れた問題の設定を書き出す
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    problem = attach_data(example_problem("解約の引き止め"),
                          str(write_placements(tmp_path)),
                          copy_to=str(tmp_path / "copies"))
    problem = placement_answers(problem, metric, kind)
    assert project_error(problem) is None
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'form="position"' in script

    # データセットと, 座標の列の数を出す全結合 1 層の定義
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    places = record_project(problem, project)["project"]
    eda.export_dataset(data, start["recipe"], Path(places["dataset"]))
    inputs = eda.model_inputs(Path(places["dataset"]))
    assert inputs["outputs"] == 2
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": shape}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": shape[1],
                                      "out_features": 2}}},
        "outputs": {"position": "head"},
    }
    Path(places["model_spec"]).write_text(yaml.safe_dump(spec),
                                          encoding="utf-8")

    # 1 エポックで推論パッケージまで
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=1"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    history = (runs[0].parent / "history.csv").read_text(encoding="utf-8")
    assert f"valid/{metric}" in history.splitlines()[0]
    bundle = yaml.safe_load(
        (runs[0].parent / "inference/inference.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert bundle["output"]["form"] == "position"
