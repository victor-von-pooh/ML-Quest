"""
役割「式で組み立てる」で書き出したプロジェクトが, 学習の後に使う値ごとの推論パ
ッケージを作ることのテスト
"""

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Optional, Sequence
import wave

import numpy as np
import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import answer, make_project, next_steps, stage_needs
from ml_quest.compose_role import bundled_uses, read_composed
from ml_quest.compose_samples import (
    PLAY_MEASURE_SAMPLES, PLAY_NAME_SAMPLES, PLAY_TERM_SAMPLES,
    PLAY_USE_SAMPLES, WAVE_NAME_SAMPLES, WAVE_TERM_SAMPLES, WAVE_USE_SAMPLES
)
from ml_quest.questions import PART
from shared import export_dataset
from test_compose_calculated import calculated

# 学習して推論パッケージを作るまで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose", "ml_modelcontrol", "ml_inference")

# 作るときに出る文の一部
MADE = "学習の後に使う値「{}」: 推論の段階で使えます。"

# 学習するモデルの無い課題. 部品の広さと外側の大きさから, 輪の半径と太さを決める
RING = ("""
x: -2..2
y: -2..2
半径: 求める 1, 0.2..1.8
太さ: 求める 1, 0.05..0.6
形 = abs(sqrt(x^2 + y^2) - 半径) - 太さ
""", """
広さ: (16 * mean(sigmoid(-20 * 形)) - 3)^2
外側: (半径 + 太さ - 1.2)^2
""", "外側の半径: 半径 + 太さ", "部品 (輪郭): 形 <= 0\n半径の値: 半径")

# 壁の 8 か所で測った温度から, 壁の熱の伝わりやすさを求める課題
WALL = ("""
伝わりやすさ: 求める 1, 0.1..1
両どなり = cat(温度[1:], ones(1)) + cat(ones(1), 温度[:-1])
温度: 20 回, 始め zeros(8), 次 温度 + 0.4 * 伝わりやすさ * (両どなり - 2 * 温度)
""", "測った温度との差: mse(温度[回, 場所], 測った温度)",
        "温度の差の平均: mean(abs(温度[回, 場所] - 測った温度))",
        "知りたい温度: 温度[回, 場所]\n伝わりやすさの値: 伝わりやすさ")

# 冷める物の温度を 8 回に分けて計算し, 測った温度から冷めやすさを求める課題
COOLING = ("""
冷めやすさ: 求める 0..0.5
温度: 8 回, 始め 始めの温度, 次 温度 - 冷めやすさ * (温度 - 室温)
""", "測った温度との差: mse(温度[-1], 後の温度)",
           "温度の差の平均: mean(abs(温度[-1] - 後の温度))",
           "8 分後: 温度[-1]\n途中の温度: transpose(温度[:, :, 0])\n"
           "平均の動き: mean(温度, dim=1)")

# 左右に別の楽器を録った音を重ねて, 重ねた音から左の楽器を取り出す課題
BAND = ("""
重ねた音 = sum(audio, dim=1, keepdim=True)
左の音 = audio[:, 0:1]
S: モデル 波形 1 x 800 -> 波形 1 x 800, 幅 8
""", "差: mse(S(重ねた音), 左の音)", "",
        "分けた音 (重ねた音 を音のファイルで渡す): S(重ねた音)")

# 押す強さと, 板の上の 1 か所で測ったたわみから, 板全体のたわみを出す課題
PLATE = ("""
x: 0..1
y: 0..2
b: モデル 押す強さ, 縦の強さ -> 8
c: モデル 2 -> 8
""", "差: mse(sum(b * c(cat(横, 縦, dim=1)), dim=1, keepdim=True), たわみ)", "",
         "板全体のたわみ: sum(b * c(cat(x, y, dim=1)), dim=1)\n大きい所: sum(b *"
         " c(cat(x, y, dim=1)), dim=1) >= 0\n1 か所のたわみ: sum(b * c(cat(横, "
         "縦, dim=1)), dim=1)")


@pytest.fixture(autouse=True)
def tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    輪の形, 壁の温度, 冷める物, 重なった音の課題を, 課題の例に足す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setitem(FORMULAS, "ring", RING)
    monkeypatch.setitem(FORMULAS, "wall", WALL)
    monkeypatch.setitem(FORMULAS, "cooling", COOLING)
    monkeypatch.setitem(FORMULAS, "plate", PLATE)
    monkeypatch.setitem(FORMULAS, "band", BAND)


def wall_temperature(rate: float) -> np.ndarray:
    """
    壁の温度を, 式と同じ計算で求める関数

    Parameters
    ----------
    rate: float
        熱の伝わりやすさ

    Returns
    ----------
    temperature: np.ndarray
        (21 回, 8 か所) の温度
    """
    steps = [np.zeros(8)]
    for _ in range(20):
        ends = np.concatenate([[1.0], steps[-1], [1.0]])
        steps.append(steps[-1] + 0.4 * rate * np.diff(ends, 2))

    return np.stack(steps)


def write_sounds(folder: Path, count: int, joined: bool) -> Path:
    """
    低い音と高い音を録った, 0.1 秒の WAV のファイルを書く関数

    Parameters
    ----------
    folder: Path
        書く場所
    count: int
        ファイルの数
    joined: bool
        2 つの音を重ねて 1 つのチャンネルにするか (しなければ左右に分ける)

    Returns
    ----------
    folder: Path
        書いた場所
    """
    numbers = np.random.default_rng(count)
    times = np.arange(800) / 8000
    folder.mkdir()
    for index in range(count):
        sounds = np.stack([
            0.3 * np.sin(2 * np.pi * rate * times + numbers.uniform(0, 6))
            for rate in (numbers.uniform(100, 250), numbers.uniform(600, 1200))
        ], axis=1)
        if joined:
            sounds = sounds.sum(axis=1, keepdims=True)
        with wave.open(str(folder / f"{index:03}.wav"), "wb") as file:
            file.setnchannels(sounds.shape[1])
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes((sounds * 32767).astype("<i2").tobytes())

    return folder


def write_wall(root: Path) -> Path:
    """
    5 回目, 10 回目, 20 回目に測った壁の温度の表を書く関数

    Parameters
    ----------
    root: Path
        表を書く場所

    Returns
    ----------
    file: Path
        表のファイル
    """
    truth, file = wall_temperature(0.6), root / "wall.csv"
    pd.DataFrame([
        {"回": time, "場所": place, "測った温度": truth[time, place]}
        for time in (5, 10, 20) for place in range(8)
    ]).to_csv(file, index=False)

    return file


@pytest.mark.parametrize("name, uses, usable, told", [
    ("heat", "温度: u(x, t)", ["温度"], ""),
    ("heat", None, [], "新しいデータで計算する値を書いていない"),
    ("heat", "真ん中の温度: u(0.5, 0.5)", [],
     "新しいデータや座標から計算する値ではない"),
    ("ring", RING[-1], ["部品"], ""),
    ("ring", "半径の値: 半径", [], "求めた値そのものが答えです。"),
    ("layout", "真ん中からの距離: norm(p, dim=1)", [],
     "求めた値そのものが答えです。"),
])
def test_infer_stage_follows_uses(
    name: str, uses: str, usable: list[str], told: str, tmp_path: Path
) -> None:
    """
    新しい座標などから計算する値がある課題だけが, 推論の段階へ進む. モデルの無い
    課題は, 進むときも求めた値の答えの表がある. 進まない課題には理由を伝え, 書き
    出すコードも推論パッケージを作らない

    Parameters
    ----------
    name: str
        課題の名前
    uses: str
        学習の後に使う値 (None なら書かない)
    usable: list[str]
        推論パッケージになる値の名前
    told: str
        要らない理由の一部
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = answer(composed(name), f"{PART}.compose.uses", uses)
    needed = bool(usable)
    assert bundled_uses(problem, read_composed(problem)) == usable
    infer = stage_needs(problem)["infer"]
    assert infer["needed"] == needed and told in infer.get("reason", "")
    solved = name != "heat"
    assert infer.get("answers", False) == solved
    steps = {step["stage"]: step["text"] for step in next_steps(problem)}
    listed = f"使う値 ({'、'.join(usable)}) ごとに"
    assert (listed in steps.get("infer", "")) == needed
    assert ("「答え」の表" in steps.get("infer", "")) == (solved and needed)

    make_project(problem, tmp_path)
    script = (tmp_path / "train.py").read_text(encoding="utf-8")
    config = (tmp_path / "configs/default/train.yaml").read_text("utf-8")
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert ("make_formula_bundles" in script) == needed
    requires = next(line for line in config.splitlines()
                    if line.startswith("requires:"))
    assert ("inference" in requires) == needed
    assert ("- `inference/`: " in readme) == needed


@pytest.mark.parametrize("names, uses, usable", [
    (None, WALL[-1], ["知りたい温度"]),
    (None, "ずれ: 測った温度 - 温度[回, 場所]", ["ずれ"]),
    (None, "全ての温度: 温度", []),
    (None, "ずれの平均: mean(温度[回, 場所] - 測った温度)", []),
    ("補正: 求める 1 件ごとに 1\n温度 = zeros(21, 8) + mean(補正)",
     "直した温度: 測った温度 + 補正", [])
], ids=["row", "gap", "whole", "mean", "each"])
def test_measured_rows_are_usable(
    names: Optional[str], uses: str, usable: list[str], tmp_path: Path
) -> None:
    """
    学習するモデルの無い課題でも, 測った表の列から 1 行ごとに計算する値があれば推
    論の段階へ進む. 全ての行をまとめた値と, 学習の行と 1 つずつ対応する値は, 新し
    い行で計算できないので進まない

    Parameters
    ----------
    names: Optional[str]
        式で使うもの (None なら壁の課題のまま)
    uses: str
        学習の後に使う値
    usable: list[str]
        推論パッケージになる値の名前
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = composed("wall", write_wall(tmp_path), tmp_path / "copies")
    problem = answer(problem, f"{PART}.compose.uses", uses)
    if names is not None:
        problem = answer(problem, f"{PART}.compose.names", names)
    reading = read_composed(problem)
    assert not reading.faults
    assert bundled_uses(problem, reading) == usable
    infer = stage_needs(problem)["infer"]
    assert infer["needed"] == bool(usable) and infer["answers"] is True


def test_trained_formula_is_usable(tmp_path: Path) -> None:
    """
    学習した後に, 使う値の推論パッケージが実験の中にでき, 新しい座標の表で計算で
    きる. 作れないときも学習は終わり, 理由を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for module in TRAINING:
        pytest.importorskip(module)
    make_project(composed("heat"), tmp_path)
    text = train(tmp_path)
    assert MADE.format("温度") in text
    place = next((tmp_path / "outputs").glob("*/*/*")) / "inference"
    row, = json.loads((place / "formulas.json").read_text("utf-8"))["formulas"]
    inference = pytest.importorskip("ml_inference")
    table = pd.DataFrame({"x": [0.0, 0.5], "t": [0.2, 0.4]})
    frame = inference.predict(place / row["bundle"], table)
    assert list(frame["status"]) == ["ok", "ok"]
    assert frame["温度"].notna().all()

    # 使う値を config から消した後の学習では, 推論パッケージを作れない
    file = tmp_path / "configs/default/train.yaml"
    config = file.read_text("utf-8")
    written = "  uses:\n    温度:\n      formula: u(x, t)\n"
    assert written in config
    file.write_text(config.replace(written, ""), "utf-8")
    text = train(tmp_path)
    assert "推論パッケージを作れませんでした (ValueError): " in text
    assert "保存先: " in text


def test_measured_values_are_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    式で作った電波から向きを当てる見本を写した課題は, 学習した後に, 向きの分から
    ない電波の配列を渡して計算できる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setitem(FORMULAS, "waves", tuple(
        "\n".join(row["write"] for row in rows)
        for rows in (WAVE_NAME_SAMPLES, WAVE_TERM_SAMPLES, [],
                     WAVE_USE_SAMPLES)
    ))
    problem = composed("waves")
    assert stage_needs(problem)["infer"]["needed"]
    for module in TRAINING:
        pytest.importorskip(module)
    make_project(problem, tmp_path)
    assert MADE.format("推定した向き") in train(tmp_path)
    place = next((tmp_path / "outputs").glob("*/*/*")) / "inference"
    row, = json.loads((place / "formulas.json").read_text("utf-8"))["formulas"]
    inference = pytest.importorskip("ml_inference")
    numpy = pytest.importorskip("numpy")
    numbers = numpy.random.default_rng(0)
    waves = numpy.exp(1j * numbers.uniform(-3, 3, (5, 8))).astype("complex64")
    frame = inference.predict(place / row["bundle"], waves)
    assert list(frame["status"]) == ["ok"] * 5
    assert frame["推定した向き"].notna().all()


def test_measured_sounds_are_usable(tmp_path: Path) -> None:
    """
    左右に分けて録った音から作った, 重ねた音を分ける課題は, 学習した後に, 初めか
    ら重なっている音のファイルを渡して計算できる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for module in (*TRAINING, "ml_eda"):
        pytest.importorskip(module)
    problem = composed("band", write_sounds(tmp_path / "sounds", 40, False),
                       tmp_path / "copies")
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    assert MADE.format("分けた音") in train(project, ("trainer.epochs=2",))
    place = next((project / "outputs").glob("*/*/*")) / "inference"
    row, = json.loads((place / "formulas.json").read_text("utf-8"))["formulas"]
    inference = pytest.importorskip("ml_inference")
    frame = inference.predict(place / row["bundle"],
                              write_sounds(tmp_path / "joined", 3, True))
    assert list(frame["status"]) == ["ok"] * 3


def test_self_play_learns_the_winning_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    自分どうしの対戦で石取りの手を学ぶ見本を写した課題は, 学習した後に石の数を渡
    すと, 必ず勝てる局面で, 4 で割った余りを取る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setitem(FORMULAS, "stones", tuple(
        "\n".join(row["write"] for row in rows)
        for rows in (PLAY_NAME_SAMPLES, PLAY_TERM_SAMPLES,
                     PLAY_MEASURE_SAMPLES, PLAY_USE_SAMPLES)
    ))
    problem = composed("stones")
    assert stage_needs(problem)["infer"]["needed"]
    for module in TRAINING:
        pytest.importorskip(module)
    make_project(problem, tmp_path)
    text = train(tmp_path, ("trainer.epochs=30", "experiment.device=cpu"))
    assert MADE.format("取る数") in text
    place = next((tmp_path / "outputs").glob("*/*/*")) / "inference"
    row, = json.loads((place / "formulas.json").read_text("utf-8"))["formulas"]
    inference = pytest.importorskip("ml_inference")
    pandas = pytest.importorskip("pandas")
    frame = inference.predict(place / row["bundle"],
                              pandas.DataFrame({"石の数": range(1, 11)}))
    assert list(frame["status"]) == ["ok"] * 10
    taken = dict(zip(frame["石の数"], frame["取る数"]))
    assert {count: taken[count] for count in taken if count % 4} == {
        count: count % 4 for count in range(1, 11) if count % 4
    }


def test_solved_shape_is_usable(tmp_path: Path) -> None:
    """
    学習するモデルの無い課題でも, 求めた半径と太さの形から, 新しい座標の表で外形
    までの距離を計算できる. 半径そのものは推論パッケージにせず, 理由を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for module in TRAINING:
        pytest.importorskip(module)
    make_project(composed("ring"), tmp_path)
    text = train(tmp_path)
    assert MADE.format("部品") in text
    assert "「半径の値」: 新しいデータや座標から計算する値ではありません" in text
    run = next((tmp_path / "outputs").glob("*/*/*"))
    row, other = json.loads(
        (run / "inference/formulas.json").read_text("utf-8")
    )["formulas"]
    assert other["bundle"] is None
    inference = pytest.importorskip("ml_inference")
    frame = inference.predict(
        run / "inference" / row["bundle"],
        pd.DataFrame({"x": [0.0, 0.6, 2.0], "y": [0.0, 0.8, 0.0]})
    )

    # 中心, 半径 1 の点, 外側の点の値から, 求めた半径と太さに戻る
    center, near, far = frame["部品"]
    radius, half = (2 - far + center) / 2, (2 - far - center) / 2
    assert near == pytest.approx(abs(1 - radius) - half, abs=1e-5)
    assert 0.2 <= radius <= 1.8 and 0.05 <= half <= 0.6


def test_measured_table_is_usable(tmp_path: Path) -> None:
    """
    測った温度から熱の伝わりやすさを求めた後に, 測っていない回の温度を, 新しい表
    で計算できる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for module in ("ml_eda", *TRAINING):
        pytest.importorskip(module)
    problem = composed("wall", write_wall(tmp_path), tmp_path / "copies")
    make_project(problem, tmp_path / "project")
    export_dataset(problem, tmp_path / "project")
    text = train(tmp_path / "project", ("trainer.epochs=5",))
    assert MADE.format("知りたい温度") in text
    run = next((tmp_path / "project/outputs").glob("*/*/*"))
    solution = json.loads((run / "solution.json").read_text("utf-8"))
    rate, = np.ravel(solution["伝わりやすさ"])

    # 後ろに, 値を求め直す推論パッケージの行が続くことがある
    row, other, *_ = json.loads(
        (run / "inference/formulas.json").read_text("utf-8")
    )["formulas"]
    assert other["bundle"] is None
    inference = pytest.importorskip("ml_inference")
    frame = inference.predict(
        run / "inference" / row["bundle"],
        pd.DataFrame({"回": [7, 15, 15], "場所": [0, 3, 6]})
    )
    assert list(frame["status"]) == ["ok"] * 3
    assert frame["知りたい温度"].to_numpy(dtype=float) == pytest.approx(
        wall_temperature(rate)[[7, 15, 15], [0, 3, 6]], abs=1e-4
    )


def test_whole_range_of_each_item_is_usable(tmp_path: Path) -> None:
    """
    データと範囲の座標の両方を使う値は, 新しい件を 1 行渡すと, 範囲全体の値の配列に
    なる. 配列の値は, 同じ場所を 1 つずつ渡して計算した値と合う

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for module in ("ml_eda", *TRAINING):
        pytest.importorskip(module)
    numbers, file = np.random.default_rng(0), tmp_path / "plates.csv"
    highs = {"押す強さ": 1, "縦の強さ": 1, "横": 1, "縦": 2}
    frame = pd.DataFrame({
        name: numbers.uniform(0, high, 40) for name, high in highs.items()
    })
    frame["たわみ"] = frame["押す強さ"] * frame["横"] - (
        frame["縦の強さ"] * frame["縦"]
    )
    frame.to_csv(file, index=False)
    problem = composed("plate", file, tmp_path / "copies")
    make_project(problem, tmp_path / "project")
    export_dataset(problem, tmp_path / "project")
    train(tmp_path / "project", ("trainer.epochs=2",))
    place = next(
        (tmp_path / "project/outputs").glob("*/*/*")
    ) / "inference"
    whole, large, single = [place / row["bundle"] for row in json.loads(
        (place / "formulas.json").read_text("utf-8")
    )["formulas"]]
    inference = pytest.importorskip("ml_inference")
    table = pd.DataFrame({"押す強さ": [0.2, 0.9], "縦の強さ": [0.7, 0.1]})
    fields, marks = [], []
    for bundle, found in [(whole, fields), (large, marks)]:
        folder = tmp_path / bundle.name
        inference.write_result(inference.infer(bundle, table), folder)
        found += [np.load(path) for path in sorted(folder.rglob("*.npy"))]
    assert [field.shape for field in fields] == [(1, 128, 128)] * 2
    assert all(np.array_equal(mark, field >= 0)
               for mark, field in zip(marks, fields))

    # 縦の軸が x, 横の軸が y
    rows, columns = [0, 40, 127], [3, 64, 127]
    for field, (_, row) in zip(fields, table.iterrows()):
        spots = pd.DataFrame([{**row, "横": x, "縦": y} for x in
                              np.linspace(0, 1, 128)[rows] for y in
                              np.linspace(0, 2, 128)[columns]])
        values = inference.predict(single, spots)["1 か所のたわみ"]
        assert values.to_numpy(dtype=float) == pytest.approx(
            field[0][np.ix_(rows, columns)].ravel(), abs=1e-5
        )


def test_looped_values_are_usable(tmp_path: Path) -> None:
    """
    1 件ごとに繰り返して計算した値を, 新しい件で計算し直せる. 最後の回の値も, 件
    を先頭に並べた全ての回の値も推論パッケージになり, 全ての件をまとめた値はなら
    ない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for module in ("ml_eda", *TRAINING):
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    first, room = numbers.uniform(50, 90, 40), numbers.uniform(10, 30, 40)
    file = tmp_path / "cups.csv"
    pd.DataFrame({
        "始めの温度": first, "室温": room,
        "後の温度": room + (first - room) * 0.9**8
    }).to_csv(file, index=False)
    problem = composed("cooling", file, tmp_path / "copies")
    make_project(problem, tmp_path / "project")
    export_dataset(problem, tmp_path / "project")
    text = train(tmp_path / "project", ("trainer.epochs=5",))
    assert MADE.format("8 分後") in text and MADE.format("途中の温度") in text
    run = next((tmp_path / "project/outputs").glob("*/*/*"))
    rate, = np.ravel(json.loads(
        (run / "solution.json").read_text("utf-8")
    )["冷めやすさ"])
    last, path, mean, *_ = json.loads(
        (run / "inference/formulas.json").read_text("utf-8")
    )["formulas"]
    assert mean["bundle"] is None

    # 学習に使っていない 3 件を渡し, 同じ計算を別にした値と比べる
    table = pd.DataFrame({"始めの温度": [60.0, 75.0, 88.0],
                          "室温": [12.0, 20.0, 28.0]})
    left = (1 - rate)**np.arange(9)
    wanted = table["室温"].to_numpy()[:, None] + (
        table["始めの温度"] - table["室温"]
    ).to_numpy()[:, None] * left
    inference = pytest.importorskip("ml_inference")
    frame = inference.predict(run / "inference" / last["bundle"], table)
    assert list(frame["status"]) == ["ok"] * 3
    assert frame["8 分後"].to_numpy(dtype=float) == pytest.approx(
        wanted[:, -1], abs=1e-3
    )
    frame = inference.predict(run / "inference" / path["bundle"], table)
    columns = [f"途中の温度 {number}" for number in range(1, 10)]
    assert frame[columns].to_numpy(dtype=float) == pytest.approx(
        wanted, abs=1e-3
    )


def test_calculated_values_are_usable(tmp_path: Path) -> None:
    """
    学ぶものの無い計算だけの課題でも, 座標と乱数から計算する値は推論パッケージに
    なり, 新しい座標と件数で計算し直せる. 1 つに決まった値と, 作る数を選べない乱
    数の値だけなら, 推論の段階へ進まない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = "幅: 0.2\nx: 0..1\n高さ = 幅 * sin(pi * x)"
    for uses in ("倍の幅: 幅 * 2", "値段の並び: 100 * exp(幅 * normal(9, 1))"):
        infer = stage_needs(calculated(names, None, uses))["infer"]
        assert not infer["needed"] and "計算した値そのもの" in infer["reason"]

    problem = calculated(names, None, "波の高さ: 高さ\n値段の並び: 100 * exp(幅"
                         " * normal(件数, 1))\n倍の幅: 幅 * 2")
    assert stage_needs(problem)["infer"] == {"needed": True, "training": True}
    told = {step["stage"]: step["text"] for step in next_steps(problem)}
    assert told["infer"].startswith("計算が終わると、学習の後に使う値 (波の高さ、"
                                    "値段の並び) ごとに")
    project = tmp_path / "project"
    make_project(problem, project)
    assert "- `inference/`: " in (project / "README.md").read_text("utf-8")

    for module in TRAINING:
        pytest.importorskip(module)
    text = train(project, ())
    assert MADE.format("波の高さ") in text and MADE.format("値段の並び") in text
    assert "「倍の幅」: 新しいデータや座標から計算する値ではありません" in text
    place = next((project / "outputs").glob("*/*/*")) / "inference"
    wave, price, _ = json.loads(
        (place / "formulas.json").read_text("utf-8")
    )["formulas"]
    inference = pytest.importorskip("ml_inference")
    frame = inference.predict(place / wave["bundle"],
                              pd.DataFrame({"x": [0.25, 0.5]}))
    assert list(frame["波の高さ"]) == pytest.approx(
        [0.2 * math.sin(math.pi / 4), 0.2], abs=1e-6
    )
    drawn = inference.predict(place / price["bundle"],
                              {"count": 7, "seed": 0})
    assert len(drawn) == 7 and (drawn["値段の並び"] > 0).all()


def train(
    project: Path, changes: Sequence[str] = ("trainer.epochs=2",
                                             "compose.points=16")
) -> str:
    """
    短い学習を最後まで通し, 端末に出た文を返す関数

    Parameters
    ----------
    project: Path
        書き出したプロジェクト
    changes: Sequence[str] = ("trainer.epochs=2", "compose.points=16")
        学習を短くする設定 (計算だけの課題には無い)

    Returns
    ----------
    text: str
        端末に出た文
    """
    done = subprocess.run(
        [sys.executable, "train.py", *changes], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]

    return done.stdout
