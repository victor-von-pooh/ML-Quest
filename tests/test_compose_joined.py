"""
役割「式で組み立てる」で, 表の行を組ごとにまとめる式と, 行の順に頼る式を見つけ,
全ての行を元の順で渡す課題にするテスト
"""

import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import composed
from ml_quest import answer, apply_recipe, make_project, recipe_from
from ml_quest.compose import read_compose
from ml_quest.compose_joined import joins_rows
from ml_quest.compose_role import read_composed, takes_all_rows
from ml_quest.questions import PART
from test_compose_training import TRAINING, export_dataset

# 表の列. どれも 1 行に 1 つの値
TABLE = {name: [1] for name in ("x", "y", "組")}

# 組の番号の列で合計する式
SUMMED = "合わせる: mean((sum_at(f(x)[:, 0], round(組[:, 0]), 50) - 3)^2)"
PLAIN = "合わせる: mse(f(x), y)"


@pytest.mark.parametrize(("names", "term", "shown", "joined"), [
    # 組ごとの合計, 行の番号で作った組, 何行かを 1 つに並べ直す
    ("", SUMMED, {}, True),
    ("番 = floor(arange(200) / 4)",
     "合わせる: mean((sum_at(f(x)[:, 0], 番, 50) - 3)^2)", {}, True),
    ("", "合わせる: mean((sum(reshape(f(x), 50, 4), dim=1) - 3)^2)", {}, True),
    ("", "合わせる: mean((sum(reshape(f(x), -1, 4), dim=1) - 3)^2)", {}, True),
    # 前後の行, 決まった行, 行の順の足し上げ, 回数で行を選ぶ繰り返し
    ("", "合わせる: mean((f(x)[1:] - f(x)[:-1])^2)", {}, True),
    ("", f"{PLAIN} + (f(x)[0, 0] - 1)^2", {}, True),
    ("", "合わせる: mse(cumsum(f(x), dim=0), y)", {}, True),
    ("", "合わせる: mse(blur(f(x), 2, dim=0), y)", {}, True),
    ("s: 50 回, 始め 0, 次 s + 0.1 * (f(s) - y[step, 0])", "合わせる: s[-1]^2",
     {}, True),
    # 行と行の間に足した点
    ("", "合わせる: mean(max(0, 0.3 - abs(between(f(x), 10) - 1))^2)", {}, True),
    # 確認に使う値と, 学習の後に使う値
    ("", PLAIN, {"measures": "粗さ: mean(abs(f(x)[1:] - f(x)[:-1]))"}, True),
    ("", PLAIN, {"uses": "変化: f(x)[1:] - f(x)[:-1]"}, True),
    ("", PLAIN, {"measures": "1 つ目の行: f(x)[0, 0]"}, False),
    # 1 行ずつで決まる式, 渡した行の中で混ぜる式, 行ごとの組の値を引く式
    ("", PLAIN, {}, False),
    ("", "合わせる: mse(reshape(f(x), -1), y[:, 0])", {}, False),
    ("順 = argsort(uniform_noise(x)[:, 0])",
     "合わせる: mse(f(0.5 * x + 0.5 * x[順]), 0.5 * y + 0.5 * y[順])", {}, False),
    ("効果: 求める 50",
     "合わせる: mean((f(x)[:, 0] + 効果[round(組[:, 0])] - y[:, 0])^2)", {},
     False),
    # 範囲から取る点の順は, データの行の順ではない
    ("t: 0..1", f"{PLAIN}\nなめらか: mean((f(t)[1:] - f(t)[:-1])^2)", {}, False),
    ("t: 0..1", f"{PLAIN}\n離す: mean(between(f(t), 10)^2)", {}, False),
])
def test_joined_rows_are_found(
    names: str, term: str, shown: dict, joined: bool
) -> None:
    """
    組か順に頼る式だけを見つけ, 渡した行だけで正しく決まる式は数えない
    """
    reading = read_compose(f"f: モデル x -> 1\n{names}", term, data=TABLE,
                           **shown)
    assert [fault.sentence for fault in reading.faults] == []
    assert joins_rows(reading, TABLE) == joined


@pytest.mark.parametrize(("term", "joined"), [
    ("合わせる: mean((sum_at(f(画像)[:, 0], 組[:, 0], 9) - 2)^2)", True),
    ("合わせる: mean((f(画像)[1:] - f(画像)[:-1])^2)", False),
])
def test_order_of_images_has_no_meaning(term: str, joined: bool) -> None:
    """
    写真が並ぶ順には意味が無いので, 組の番号でまとめる式だけを数える
    """
    data: dict[str, Optional[list]] = {"画像": [1, 8, 8], "組": [1]}
    reading = read_compose("f: モデル 画像 -> 1", term, data=data)
    assert [fault.sentence for fault in reading.faults] == []
    assert joins_rows(reading, data) == joined


def grouped_problem(folder: Path) -> tuple[dict, pd.DataFrame]:
    """
    4 行ずつの合計だけが分かっている量を, 1 行ずつ当てる課題を作る関数

    Parameters
    ----------
    folder: Path
        表を置く場所

    Returns
    ----------
    problem: dict
        問題の設定
    table: pd.DataFrame
        行の順を混ぜた表
    """
    # 表を読むには ML-EDA が要る
    pytest.importorskip("ml_eda")
    numbers = np.random.default_rng(0)
    x, group = numbers.uniform(-1, 1, 200), np.arange(200) // 4
    y = 2 * x + 1
    table = pd.DataFrame({
        "x": x, "y": y, "組": group, "合計": np.bincount(group, y)[group]
    }).sample(frac=1, random_state=0)
    path = folder / "table.csv"
    table.to_csv(path, index=False)
    problem = composed("stores", path, folder / "copies")
    for part, text in {
        "names": "f: モデル x -> 1\n番 = round(組[:, 0])\n"
                 "組の和 = sum_at(f(x)[:, 0], 番, 50)",
        "terms": "合わせる: mean((組の和[番] - 合計[:, 0])^2)",
        "measures": "1 行ずつの差: sqrt(mse(f(x), y))",
        "uses": "1 行ずつの量 (y と並べる): f(x)"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem, table


def test_joined_rows_are_not_divided(tmp_path: Path) -> None:
    """
    行の組に頼る課題では, 分割しないレシピと, 全ての行を渡す学習のコードを書き,
    使っていない行で確かめていないことを伝える. 分けるレシピは断る
    """
    problem, _ = grouped_problem(tmp_path)
    assert takes_all_rows(problem, read_composed(problem))
    made = recipe_from(problem)
    assert made["recipe"]["split"] == {"method": "none"}
    text = "".join(made["notes"])
    assert "全ての行を元の順で一度に使います。" in text
    assert "使っていない行にも合うかは、この学習の結果からは分かりません。" in text
    assert "学習するモデルが無く" not in text
    assert apply_recipe(problem, made["recipe"])["conflicts"] == []
    split = {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0}
    conflicts = apply_recipe(problem, {**made["recipe"], "split": split})[
        "conflicts"
    ]
    assert ["行を分けると正しく計算できません。" in item["message"]
            for item in conflicts] == [True]

    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text("utf-8")
    )
    assert "batch_size" not in config["data"]
    readme = (project / "README.md").read_text("utf-8")
    assert "分割も並べ替えもしないでください" in readme
    assert "検証用の分割を必ず作って" not in readme
    assert "使っていない行にも合うかは" in readme


def test_grouped_sums_are_learned(tmp_path: Path) -> None:
    """
    組の行がそろって計算されるので, 合計だけから 1 行ずつの量が当たる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem, table = grouped_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=60",
         "optimizer.params.lr=0.01"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    shown = pd.read_csv(run / "samples" / "use_1" / "final.csv")
    assert len(shown) == len(table)
    assert np.sqrt(((shown.iloc[:, -1] - shown["y"]) ** 2).mean()) < 0.1
