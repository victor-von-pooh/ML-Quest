"""
式で組み立てる役割の, 範囲から取る座標とデータの行を組にする式に, 行ごとに座標を引
く書き方を伝えることを確認するテスト
"""

import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import answer, make_project, project_error
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS, Reading
from ml_quest.questions import PART
from shared import TRAINING, export_dataset
from test_compose_draws import SCENE
from test_compose_examples import SHAPES
from test_compose_uses import TASKS

# 設計ごとの表 (両端の温度, 発熱の強さ, 3 つの寸法, 写真)
DATA = {"左": [1], "右": [1], "熱": [1], "寸法": [3], "写真": [3, 8, 8]}

# 発熱する棒の, どの場所の温度も答えるモデル. 温度の答えはデータに無い
ROD = ("x: 0..1\nu: モデル x, 左, 右, 熱 -> 1\n"
       "温度 = 左 * (1 - x) + 右 * x + x * (1 - x) * u(x, 左, 右, 熱)",
       "伝わり方: d(温度, x, x) = -熱",
       "正しい温度とのずれ: sqrt(mean((温度 - (左 * (1 - x) + 右 * x"
       " + 熱 * x * (1 - x) / 2))^2))",
       "場所ごとの温度: 温度")


def read(names: str, terms: str, uses: Optional[str] = None) -> Reading:
    """
    設計ごとの表がある課題を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    terms: str
        小さくするものと守る条件
    uses: Optional[str] = None
        学習の後に使う値

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names, terms, data=DATA, uses=uses)

    return reading


@pytest.mark.parametrize(("names", "terms", "given", "rows"), [
    (ROD[0], ROD[1], "左、右、熱", ["x = uniform_noise(左)"]),
    # 名前だけで書いたモデルと, 直接に計算する所
    ("x: -1..1\nu: モデル x, 熱 -> 1", "a: mean(u^2)", "熱",
     ["x = -1 + 2 * uniform_noise(熱)"]),
    ("x: 0..0.5\nk: 求める 0..1", "a: mean((k * x - 左)^2)", "左",
     ["x = 0.5 * uniform_noise(左)"]),
    ("x: 0..1\nu: モデル x -> 1", "a: mse(u(x), 右)", "右",
     ["x = uniform_noise(右)"]),
    ("x: 0..1\nu: モデル 2 -> 1", "a: mean(u(cat(x, 右, dim=1)))", "右",
     ["x = uniform_noise(右)"]),
    # 1 行に並べた座標は 1 つの文で伝え, 分けて書いた座標は行ごとに伝える
    ("x, t: 2..3\nu: モデル x, t, 左 -> 1", "a: d(u, t) = d(u, x, x)", "左",
     ["x = 2 + uniform_noise(左)", "t = 2 + uniform_noise(左)"]),
    # 片方だけがデータと組になる座標も, 一緒に直さないと数がそろわない
    ("x, t: 0..1\nu: モデル x, t -> 1",
     "a: mean((d(u, t) - d(u, x, x))^2) + mean((x - 左)^2)", "左",
     ["x = uniform_noise(左)", "t = uniform_noise(左)"]),
    # 点の座標と, 1 件の中身が多いデータ
    ("p: 3 列, 0..2\nu: モデル p, 寸法 -> 1", "a: mean(u^2)", "寸法",
     ["p = 2 * uniform_noise(寸法[:, :1] * ones(1, 3))"]),
    ("x: 0..1\nu: モデル x, 写真 -> 1", "a: mean(u^2)", "写真",
     ["x = uniform_noise(写真[:, :1, 0, 0])"]),
    # 繰り返しで進める値
    ("x: 0..1\nu: モデル x -> 1\nh: 3 回, 始め 左, 次 h + 0.1 * u(x)",
     "a: mean(h[-1]^2)", "左", ["x = uniform_noise(左)"])
])
def test_coordinates_beside_rows_are_told(
    names: str, terms: str, given: str, rows: list[str]
) -> None:
    """
    範囲から引く座標は, データの行と数がそろわず, 学習の始めで止まる. 書き出す前
    に, 行ごとに 1 つずつ引く書き方を伝える. そのとおりに書くと通る
    """
    fault, = read(names, terms).faults
    line, _, rest = names.partition("\n")
    assert (fault.field, fault.line, fault.text) == ("names", 1, line)
    assert f"データの {given} とは数がそろわないので、" in fault.message
    assert fault.example.strip("「」").split("」と「") == rows
    fixed = read("\n".join([*rows, rest]), terms)
    assert fixed.faults == [], [fault.sentence for fault in fixed.faults]


@pytest.mark.parametrize(("names", "terms", "uses"), [
    # 座標の式とデータの式を分けた課題
    ("x: 0..1\nu: モデル x -> 1",
     "式: d(u(x), x, x) = -3\n測定: mse(u(左), 右)", "値: u(x)"),
    # 全ての座標と全ての行の組を作る式と, 縦につなぐ式
    ("x: 0..1\nk: 求める 0.1..3\n重み = softmax(-(x - transpose(左))^2 / k, "
     "dim=1)", "a: mean((重み @ 右 - x)^2)", None),
    ("x: 0..1\nu: モデル x -> 1",
     "a: mean((u(cat(x, 左, dim=0)) - cat(x, 右, dim=0))^2)", "値: u(x)"),
    # データをまとめた値
    ("x: 0..1\nu: モデル x -> 1", "a: mean((u(x) - mean(右) * x)^2)",
     "値: u(x)")
])
def test_separate_coordinates_are_accepted(
    names: str, terms: str, uses: Optional[str]
) -> None:
    """
    座標とデータの行を組にしない課題は, 今までどおりに書ける
    """
    assert read(names, terms, uses).faults == []


def test_values_to_use_are_told_to_take_coordinates() -> None:
    """
    使う値にも座標とデータの両方が要る課題では, 座標も表の列で渡す書き方を, 座標
    の行と一緒に伝える
    """
    faults = read(ROD[0], ROD[1], ROD[3]).faults
    assert [(fault.field, fault.example) for fault in faults] == [
        ("names", "x = uniform_noise(左)"),
        ("uses", "場所ごとの温度 (x, 左, 右, 熱 を渡す): 温度")
    ]
    assert "学習の後は、x も、データと同じ表の列で渡します。" in faults[1].message

    # もう渡している値と, 座標を使わない値は, そのままで通る
    for uses in (faults[1].example, "両端の差 (左, 右 を渡す): 左 - 右"):
        assert [fault.field for fault in read(ROD[0], ROD[1], uses).faults
                ] == ["names"]


def test_lost_settings_are_told() -> None:
    """
    範囲の後に書いた上下する回数は, 勧めた書き方では残らないので伝える
    """
    names = "x: 0..1, 20 回上下\nu: モデル x, 左 -> 1"
    fault, = read(names, "a: mean(u^2)").faults
    assert fault.example == "x = uniform_noise(左)"
    assert fault.message.endswith("上下する回数は書けません。")


def test_tasks_with_coordinates_are_accepted() -> None:
    """
    テストの課題には, 間違って伝えない
    """
    shapes = {**SHAPES, "scene": SCENE}
    readings = [
        *(read_compose(**dict(zip(FIELDS, texts)), data=shapes.get(name))
          for name, texts in FORMULAS.items()),
        *(read_compose(**dict(zip(FIELDS, texts)), data=data)
          for *texts, data in TASKS.values())
    ]
    assert [reading.faults for reading in readings] == [[]] * len(readings)


def test_train_rods_of_every_design(tmp_path: Path) -> None:
    """
    設計ごとに両端の温度と発熱の違う棒で, 勧めた書き方に直すと, 温度の答えの無い
    データから学習が終わり, 新しい設計のどの場所の温度も答えられる
    """
    for module in (*TRAINING, "ml_eda"):
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    draws = np.random.default_rng(3)
    pd.DataFrame({
        name: draws.uniform(*ends, 256)
        for name, ends in (("左", (-1, 1)), ("右", (-1, 1)), ("熱", (0, 4)))
    }).to_csv(tmp_path / "rods.csv", index=False)
    problem = composed("transport", tmp_path / "rods.csv",
                       tmp_path / "copies")
    for part, text in zip(FIELDS, ROD):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    assert "x は、データの行とは別に、" in str(project_error(problem))

    # 案内の行を, そのまま写す
    faults = read_compose(**dict(zip(FIELDS, ROD)), data=DATA).faults
    for fault in faults:
        text = ROD[FIELDS.index(fault.field)]
        problem = answer(problem, f"{PART}.compose.{fault.field}",
                         text.replace(fault.text, fault.example))
    assert project_error(problem) is None

    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py", "trainer.epochs=300"],
                          cwd=project, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run, = (project / "outputs").glob("*/*/*")
    path, = (run / "evaluations").glob("measures.*")
    row, = json.loads(path.read_text("utf-8"))["rows"]
    assert row["正しい温度とのずれ"] < 0.02

    # 学習に無い設計の, 5 つの場所
    place = np.linspace(0, 1, 5)
    pd.DataFrame({"x": place, "左": 0.8, "右": 0.1, "熱": 3.5}).to_csv(
        tmp_path / "rod.csv", index=False
    )
    bundle = inference.load_bundle(run / "inference" / "1")
    told = inference.predict(bundle, str(tmp_path / "rod.csv"))
    right = 0.8 * (1 - place) + 0.1 * place + 3.5 * place * (1 - place) / 2
    assert np.abs(told["場所ごとの温度"] - right).max() < 0.05
