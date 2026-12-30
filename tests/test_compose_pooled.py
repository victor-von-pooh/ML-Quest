# 学習の後に使う値の中で, ほかの件の値をまとめている計算を画面の問いで断り, 同じ
# 値になる, 求める値の書き方を出すことを確かめるテスト
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from ml_quest import answer, attach_data
from ml_quest.compose import Reading, read_compose
from ml_quest.compose_role import PART, read_composed
from test_demonstrations import write_records
from test_folder_pairs import started, write_pictures

NAMES = "E: モデル x -> 3\nD: モデル 3 -> 3\nz = E(x)"
TERMS = "戻す: mse(D(z), x)"
MEASURES = "戻した差 (小さいほど良い、最良の時点を選ぶ): mse(D(z), x)"
DATA = {"x": [3], "笑顔": [1], "絵": [3, 4, 4]}

# 使う値の式, 足す「求める値」の行と, 平均を小さくする式で求める行
POOLED = [
    ("D(z - mean(z, dim=0, keepdim=True))", ["平均: 求める 1 x 3"],
     ["平均を求める: mean((stop(z) - 平均)^2)"], "D(z - 平均)"),
    ("z - mean(z)", ["平均: 求める"],
     ["平均を求める: mean((stop(z) - 平均)^2)"], "z - 平均"),
    ("D(z + mean(z * 笑顔, dim=0) - mean(z * (1 - 笑顔), dim=0))",
     ["平均1: 求める 3", "平均2: 求める 3"],
     ["平均1を求める: mean((stop(z * 笑顔) - 平均1)^2)",
      "平均2を求める: mean((stop(z * (1 - 笑顔)) - 平均2)^2)"],
     "D(z + 平均1 - 平均2)"),
    # 重みの付いた平均. 条件を掛けて, 印の付いた件だけを選ぶ書き方
    ("D(z + sum(z * (笑顔 == 1), dim=0) / sum(笑顔 == 1, dim=0))",
     ["平均: 求める 3"],
     ["平均を求める: mean((笑顔 == 1) * (stop(z) - 平均)^2)"],
     "D(z + 平均)"),
    ("z - sum(笑顔 * z, dim=0, keepdim=True) / sum(笑顔)",
     ["平均: 求める 1 x 3"],
     ["平均を求める: mean(笑顔 * (stop(z) - 平均)^2)"], "z - 平均"),
    ("z - mean(z * 笑顔) / mean(笑顔)", ["平均: 求める"],
     ["平均を求める: mean(笑顔 * (stop(z) - 平均)^2)"], "z - 平均"),
    # 学習しない値は, 止めなくても平均の方へ引かれない
    ("D(z) + mean(x - 1, dim=0)", ["平均: 求める 3"],
     ["平均を求める: mean(((x - 1) - 平均)^2)"], "D(z) + 平均")
]


def used(formula: str, more: str = "", terms: str = "") -> Reading:
    """
    学習の後に使う値に式を書いた課題を読む関数

    Parameters
    ----------
    formula: str
        使う値の式
    more: str = ""
        「式で使うもの」に足す行
    terms: str = ""
        「小さくするもの」に足す行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(f"{NAMES}\n{more}", f"{TERMS}\n{terms}", MEASURES,
                           uses=f"変えた絵: {formula}", data=DATA)

    return reading


def composed_reading(problem: dict, lines: dict[str, str]) -> Reading:
    """
    データを入れた問題の設定に式を答えて, 読んだ行を返す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    lines: dict[str, str]
        欄の名前から, 書く行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    for part, text in lines.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    reading = read_composed(problem)

    return reading


def told(reading: Reading) -> str:
    """
    1 つだけある直す所の文を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    message: str
        直す所の文
    """
    fault, = reading.faults
    assert fault.field == "uses"

    return fault.message


def computed(formula: str, table: dict) -> np.ndarray:
    """
    式の値を NumPy で計算する関数

    Parameters
    ----------
    formula: str
        式
    table: dict
        名前から値

    Returns
    ----------
    value: np.ndarray
        値
    """
    names = {**table, "stop": np.asarray}
    for name in ("mean", "sum"):
        names[name] = lambda value, dim=None, keepdim=False, name=name: (
            getattr(np, name)(value, axis=dim, keepdims=keepdim)
        )
    value = eval(formula.replace("^", "**"), names)

    return value


@pytest.mark.parametrize(("formula", "names", "terms", "fixed"), POOLED)
def test_pooled_value_becomes_an_unknown(
    formula: str, names: list[str], terms: list[str], fixed: str
) -> None:
    """
    件をまとめた値を, 求める値にする行を伝える. 伝えたとおりに書くと直す所が無
    くなり, 小さくする式が一番小さくなるのは, 元の式でまとめた値のとき. 値の大
    きさが分からないので, 始めの値の書き方も出す
    """
    message = told(used(formula))
    assert "1 件だけを渡す推論の段階では答えが変わります" in message
    assert re.findall("「(平均[^」]*)」", message) == [
        *names, *terms, f"{names[0]}, 始め 300"
    ]
    fault, = used(formula).faults
    assert fault.example == f"変えた絵: {fixed}"
    again = used(fixed, "\n".join(names), "\n".join(terms))
    assert again.faults == [] and again.notes == []

    draws = np.random.default_rng(0)
    table = {"z": draws.normal(size=(40, 3)), "x": draws.normal(size=(40, 3)),
             "笑顔": draws.integers(0, 2, (40, 1))}
    parts = re.findall("「([^」]*)」", message.partition("は、ほかの件")[0])
    for part, line in zip(parts, terms):
        name, _, term = line.partition("を求める: ")
        best = computed(part, table)
        least = computed(term, {**table, name: best})
        for _ in range(5):
            moved = best + 0.1 * draws.normal(size=np.shape(best))
            assert computed(term, {**table, name: moved}) > least


def test_named_rows_are_replaced() -> None:
    """
    途中の量に書いた平均は, その行を求める値の行に替えるように伝える. 行の一部で
    まとめているときは, その所だけを名前に替える
    """
    row = "笑顔の平均 = sum(z * 笑顔, dim=0) / sum(笑顔)"
    message = told(used("D(z + 笑顔の平均)", row))
    assert f"「{row}」を「笑顔の平均: 求める 3」に替え、" in message
    term = "笑顔の平均を求める: mean(笑顔 * (stop(z) - 笑顔の平均)^2)"
    assert f"「小さくするもの」に「{term}」を足して" in message
    again = used("D(z + 笑顔の平均)", "笑顔の平均: 求める 3", term)
    assert again.faults == [] and again.notes == []

    row = "向き = mean(z * 笑顔, dim=0) - mean(z, dim=0)"
    message = told(used("D(z + 向き)", row))
    assert f"「{row}」を「向き = 平均1 - 平均2」に替え、" in message


def test_unknown_begins_at_usual_level(tmp_path: Path) -> None:
    """
    0 から離れた値の数の列の平均は, 学習が終わるまでに 0 からは届かないので, 記
    録に残した大体の平均から始める行を伝える. 名前を付けた列でも同じ
    """
    pytest.importorskip("ml_eda")
    table = tmp_path / "table.csv"
    pd.DataFrame({
        "湿度": [0.4, 0.5, 0.6] * 10, "気温 (K)": [299.2, 300.1, 301.0] * 10,
        "標高": [-40, -41, -42] * 10, "地点": ["北", "南", "東"] * 10
    }).to_csv(table, index=False)
    problem = attach_data(started(), str(table))
    assert problem["data"]["levels"] == {"気温 (K)": 300, "標高": -41}

    names = "f: モデル 湿度 -> 1\n高さ = 標高"
    lines = {"names": names, "terms": "差: mse(f(湿度), 気温_K)"}
    message = told(composed_reading(problem, {
        **lines, "uses": "ずれ: 湿度 - mean(湿度) + 気温_K - mean(気温_K)"
                         " + 高さ - mean(高さ)"
    }))
    rows = ["平均1: 求める", "平均2: 求める, 始め 300",
            "平均3: 求める, 始め -41"]
    assert re.findall("「(平均.: [^」]*)」", message) == rows
    assert "0 から学び始める" not in message
    again = composed_reading(problem, {
        "names": "\n".join([names, *rows]),
        "terms": "\n".join([lines["terms"], *re.findall(
            "「(平均.を求める: [^」]*)」", message
        )]),
        "uses": "ずれ: 湿度 - 平均1 + 気温_K - 平均2 + 高さ - 平均3"
    })
    assert again.faults == [] and again.notes == []

    # 記録の無い前の問題の設定では, 始めの値の書き方を出す
    del problem["data"]["levels"]
    message = told(composed_reading(problem, {
        **lines, "uses": "ずれ: 気温_K - mean(気温_K)"
    }))
    assert "「平均: 求める, 始め 300」のように、大体の平均も" in message


def test_levels_beside_pictures(tmp_path: Path) -> None:
    """
    写真と一緒に置いた表では, 式に使う数の列だけの, 大体の平均を残す
    """
    source = write_pictures(tmp_path / "data", ("shots", "other"))
    root = source / "shots"
    files = sorted(root.iterdir())
    pd.DataFrame({
        "file_name": [file.name for file in files],
        "気圧": [1013.2] * len(files), "明るさ": [0.5] * len(files)
    }).to_csv(root / "metadata.csv", index=False)
    problem = attach_data(started(), str(root))
    assert problem["data"]["levels"] == {"気圧": 1013}


def test_levels_of_camera_records(tmp_path: Path) -> None:
    """
    カメラのあるロボットの実演の記録では, 状態と操作のように何列かをまとめた名前
    には, 大体の平均を残さない
    """
    records = write_records(tmp_path / "records", ("front",))
    data = attach_data(started(), str(records))["data"]
    grouped = [trait for trait in data["shapes"].values()
               if "columns" in trait]
    assert len(grouped) == 2
    assert data["levels"] == {"episode": 2, "frame": 4}


@pytest.mark.parametrize("formula", [
    "z / max(abs(z))", "z / std(z, dim=0, keepdim=True)",
    "z - sum(z * 笑顔) / sum(笑顔)"
])
def test_other_totals_are_told_without_rows(formula: str) -> None:
    """
    平均でない値と, 重みの付いた平均にならない比では, 書き直した行を出さずに,
    外すか平均に替えるように伝える
    """
    fault, = used(formula).faults
    assert "1 件だけを渡す推論の段階では答えが変わります" in fault.message
    assert "この計算を外すか、" in fault.message and fault.example == ""


@pytest.mark.parametrize("formula", [
    "z - mean(z, dim=1, keepdim=True)", "mean(絵, dim=1)", "D(z)",
    "sum(z^2, dim=-1) / norm(x, dim=1)", "x + d(sum(D(x)^2), x)"
])
def test_totals_inside_an_item_are_free(formula: str) -> None:
    """
    1 件の中でまとめる計算と, 微分すると 1 件ずつの値に戻る合計は, 推論でも同じ
    答えになるので断らない
    """
    assert used(formula).faults == []


def test_slope_of_mean_becomes_a_sum() -> None:
    """
    平均の微分は, 渡した件の数で割った値になるので, 合計の微分に直すように伝え
    る. 途中の量に平均を書いていれば, 直した行は出さない
    """
    fault, = used("x - d(mean(D(x)^2), x)").faults
    assert "「mean(D(x)^2)」の微分は、一緒に渡した件の数で変わる" in (
        fault.message
    )
    assert fault.example == "変えた絵: x - d(sum(D(x)^2) / 3, x)"
    assert "合計を 3 で割ると、1 件だけを渡したときと同じ" in fault.message
    assert used("x - d(sum(D(x)^2) / 3, x)").faults == []
    fault, = used("x - d(大きさ, x)", "大きさ = mean(D(x)^2)").faults
    assert "合計 (sum) を微分すると" in fault.message and not fault.example

    fault, = used("d(mean(x * 笑顔) / mean(笑顔), x)").faults
    assert "合計 (sum) を微分すると" in fault.message and not fault.example

    # 合計の中で, さらに件をまとめていれば伝える
    message = told(used("d(sum(z - mean(z, dim=0)), x)"))
    assert "「mean(z, dim=0)」は、ほかの件の値も使って計算する" in message
