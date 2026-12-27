from pathlib import Path
from typing import Any

import pytest

from ml_quest import (
    answer, attach_data, example_problem, make_project, recipe_from
)

from test_assembly import fake_experiment, load_script
from test_project_data import daily_csv
from test_trivial_skeleton import TRAINING

# 学習に使う列 (続けた週の数, 問い合わせの回数, 会員と週ごとに違う料金)
FEATURES = ["months", "inquiries", "monthly_fee"]

# 週ごとにずらす手順の引数
WEEKLY = {"by": ["member_id"], "time": "week", "freq": "7D"}


def write_weeks(root: Path, case: str) -> Any:
    """
    会員の週ごとの表の CSV を作る関数. 解約と電話は週ごとに無作為に決まり,
    次の週には値が変わることが多い

    Parameters
    ----------
    root: Path
        書き出す場所
    case: str
        missing なら解約の値を 1 割の行で欠損にし, counted なら問い合わせが
        3 回以上の週を 2 行に分ける

    Returns
    ----------
    frame: pd.DataFrame
        会員と週ごとに 1 行の表 (counted の問い合わせの回数は行の数)
    """
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    count = 40 * 12
    frame = pd.DataFrame({
        "member_id": np.repeat(range(40), 12),
        "week": np.tile(pd.date_range("2026-01-05", periods=12, freq="7D")
                        .strftime("%Y-%m-%d"), 40),
        "months": np.tile(range(1, 13), 40),
        "inquiries": rng.integers(0, 6, count),
        "monthly_fee": 1000 + np.arange(count),
        "save_value": 10 * np.arange(count),
        "called": rng.choice(["yes", "no"], count),
        "churned": rng.choice(["yes", "no"], count, p=[0.4, 0.6]),
    })
    if case == "missing":
        frame.loc[rng.random(count) < 0.1, "churned"] = None
    written = frame
    if case == "counted":
        frame["inquiries"] = 1 + (frame["inquiries"] >= 3)
        written = frame.loc[frame.index.repeat(frame["inquiries"])]
    written.to_csv(root / "members.csv", index=False)

    return frame


def week_problem(root: Path) -> dict:
    """
    会員の週ごとの表を入れ, 電話したかの列を今のやり方, 防げる損の列を
    見逃しの損にした分類の問題の設定を作る関数

    Parameters
    ----------
    root: Path
        write_weeks で書いた場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = attach_data(example_problem("解約の引き止め"),
                          str(root / "members.csv"),
                          copy_to=str(root / "copies"))
    for key, value in (
        ("information.known", FEATURES),
        ("action.current", {"type": "column", "column": "called"}),
        ("ml.parts.0.evaluation.metric", "accuracy"),
    ):
        problem = answer(problem, key, value)
    problem["action"]["decision"] = {
        "type": "triage", "miss_cost": "save_value", "false_alarm_cost": 800
    }

    return problem


def script_rows(
    problem: dict, project: Path, recipe: dict, load: dict
) -> tuple[Any, Any, Any]:
    """
    学習のスクリプトとデータセットを書き出し, 学習せずに読む関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        プロジェクトを書き出す場所
    recipe: dict
        データセットを書き出すレシピ
    load: dict
        データの読み方 (recipe_from の load)

    Returns
    ----------
    found: tuple[Any, Any, Any]
        train.py のモジュール, データセット, 学習のスクリプトが読む元の
        データの表
    """
    eda = pytest.importorskip("ml_eda")
    make_project(problem, project, accept_errors=True)
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    folder = project / "outputs" / "dataset"
    eda.export_dataset(data, recipe, folder)
    module = load_script(project, f"lead_{project.name}")
    frame = module.load_data(module.DATA_FILE, loader=module.LOADER,
                             **module.OPTIONS).frame
    found = (module, eda.load_dataset(folder), frame.reset_index(drop=True))

    return found


@pytest.mark.parametrize("case", [
    "time", "rows", "dropped", "missing", "counted"
])
def test_future_class_rows(tmp_path: Path, case: str) -> None:
    """
    正解を先へずらしたデータセットの分類で, 分割の全ての行に, 正解と同じ
    期先の行の今のやり方と, 予測する行の損得の値を引くことを確かめる関数
    (PyTorch と段階のライブラリが無ければ飛ばす). 今と先で正解が変わる行が
    抜けると, 当てるのが難しい行を除いて比べることになる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        time は時刻で 2 週先へ, 他は行で 1 つ先へずらす. dropped は先に
        問い合わせの少ない行を落とし, missing は解約の値の欠けた行がある
        表, counted は行の数を数える集計の後に, 数の少ない行を落とす

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    raw = write_weeks(tmp_path, case)
    problem = week_problem(tmp_path)
    start = recipe_from(problem)
    recipe = start["recipe"]
    drop = {"member_id", "week", "called", "save_value"}
    recipe["steps"][0]["columns"] = sorted(drop)
    shift = 2 if case == "time" else 1
    lead = {"op": "lead", "horizon": shift, "by": ["member_id"],
            **(WEEKLY if case == "time" else {})}
    keep = {"op": "filter_rows", "column": "inquiries", "compare": ">",
            "value": 1}
    first = {
        "dropped": [{"op": "normalize_text", "columns": "auto"}, keep],
        "counted": [{"op": "aggregate_rows", "by": ["member_id", "week"],
                     "columns": ["inquiries"], "how": "count"}, keep],
    }
    recipe["steps"] = [*first.get(case, []), lead, *recipe["steps"]]
    module, dataset, frame = script_rows(
        problem, tmp_path / "project", recipe, start["load"]
    )

    # 正しい値は, 学習に使った行だけを並べた会員ごとの次の行から. 料金は
    # 1 円ずつ違うので, 標準化を戻すと元の行が分かる
    used = raw[raw["churned"].notna()]
    if case in first:
        used = used[used["inquiries"] > 1]
    later = used.groupby("member_id")[["churned", "called"]].shift(-shift)
    later.index = used["monthly_fee"]
    mean, sd = next(
        step for step in dataset.recipe["steps"] if step["op"] == "standardize"
    )["state"]["values"]["monthly_fee"]
    names = module.class_names(dataset.info["classes"])
    frame, shaped = module.shaped_frame(dataset, frame)
    target = module.target_values(frame, dataset)
    current = module.current_values(frame, dataset)
    assert f"今のやり方には、{shift} 期先の行の「called」の値を" in (
        module.ahead_note(dataset)
    )
    experiment = fake_experiment(tmp_path / "run")
    for split, table in dataset.frames.items():
        fees = (table["monthly_fee"] * sd + mean).round().astype(int)
        wanted = later.loc[fees]
        labels = [names[int(value)] for value in dataset.tensors(split)[1]]
        assert labels == wanted["churned"].tolist()
        found = module.matched_current(dataset, split, frame, current, target,
                                       shaped)
        assert found.notna().all()
        assert [names[int(value)] for value in found] == (
            wanted["called"].tolist()
        )

        # 損得の列は, 推論で渡す行 (予測する行) の値. 表を整えると読まない
        payoffs = module.payoff_values(dataset, experiment, split)
        if shaped:
            assert payoffs is None
            continue
        assert payoffs["save_value"].tolist() == (
            (fees - 1000) * 10
        ).tolist()


@pytest.mark.parametrize("current", [
    {"type": "column", "column": "planned"}, {"type": "lag", "periods": 7},
])
def test_horizon_from_dataset(tmp_path: Path, current: dict) -> None:
    """
    問題では 1 期先と答えたまま, データの分析の段階で 3 期先に変えて書き
    出したデータセットでも, 全ての行を 3 期先の正解で今のやり方と比べる
    ことを確かめる関数 (PyTorch と段階のライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    current: dict
        今のやり方 (売れた数と同じ計画の列か, 前の週の同じ曜日と同じ数.
        売れた数は曜日で決まるので, どちらも正解と同じ値になる)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    pd = pytest.importorskip("pandas")
    path = daily_csv(tmp_path)
    table = pd.read_csv(path)
    table["planned"] = table["sales"]
    table.to_csv(path, index=False)
    problem = attach_data(example_problem("総菜を作る量"), str(path),
                          copy_to=str(tmp_path / "copies"))
    problem = answer(problem, "action.current", current)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["steps"][0]["columns"].append("planned")
    recipe["steps"].append({"op": "one_hot", "columns": ["store", "item"]})
    next(step for step in recipe["steps"]
         if step["op"] == "lead")["horizon"] = 3
    module, dataset, frame = script_rows(
        problem, tmp_path / "project", recipe, start["load"]
    )
    for split in ("valid", "test"):
        found = module.matched_current(
            dataset, split, frame, module.current_values(frame, dataset),
            module.target_values(frame, dataset)
        )
        assert found.tolist() == dataset.frames[split]["sales"].tolist()

    # 読んだ行を言うのは, 列で書いたときだけ. 期先はデータセットの値
    note = module.ahead_note(dataset)
    assert ("3 期先の行の「planned」の値を" in note) == (
        current["type"] == "column"
    )
    assert bool(note) == (current["type"] == "column")
