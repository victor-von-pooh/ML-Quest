# 式で組み立てる課題のテストと, ほかの課題のテストの両方で使う部品. 学習まで通す
# のに要るものの並び, データセットと学習の設定の書き出し, 動き方を決める課題の形
# の答えと, 動かした記録の表
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import yaml

from ml_quest import make_project, next_steps, recipe_from, record_project

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose", "ml_modelcontrol")

# 言語モデルや公開の画像のモデルを調整する課題で, 学習まで通すのに要るもの
TUNING = ("torch", "transformers", "peft", "PIL.Image", "ml_eda",
          "ml_found.compose", "ml_modelcontrol")

# 台車を動かした記録の表の列の名前から, 1 件の形
CART_SHAPES = {name: [1] for name in ("回", "位置", "速さ", "力", "行動", "報酬")}

# 写真を見て動く例の, 写真のフォルダと表の列の名前から, 1 件の形
SHOT_SHAPES = {"image": [3, 24, 24], **{name: [1] for name in (
    "肩の角度", "肘の角度", "肩の操作", "肘の操作"
)}}

# 動き方を決める課題の例の名前から, その例が入る課題の形の答え
FORMS = {
    "rewards": {"clues": ["reward"]},
    "choices": {"clues": ["reward"], "shapes": ["class"]},
    "model": {"clues": ["reward", "self"]},
    "world": {"clues": ["self"], "keeps": ["foundation"],
              "shapes": ["environment"]},
    "imitation": {"clues": ["human"]},
    "pictures": {"clues": ["human"], "materials": ["image", "series"]},
    "plan": {"clues": ["formula"], "keeps": ["solution"],
             "materials": ["model"]},
    "path": {"clues": ["formula"], "keeps": ["solution"],
             "materials": ["rules"]},
}


def export_dataset(
    problem: dict, project: Path, changes: Optional[dict] = None
) -> None:
    """
    レシピの下書きから, データセットを書き出す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出したプロジェクトのディレクトリ
    changes: Optional[dict] = None
        レシピの下書きから変える項目 (無ければ下書きのまま)

    Returns
    ----------
    None
    """
    eda = pytest.importorskip("ml_eda")
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = record_project(problem, project)["project"]["dataset"]
    eda.export_dataset(data, {**start["recipe"], **(changes or {})},
                       Path(place))


def loaded(problem: dict) -> Any:
    """
    レシピの下書きに書いた読み方で, データを読む関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定

    Returns
    ----------
    data: Any
        ML-EDA の Data
    """
    import ml_eda

    load = recipe_from(problem)["load"]
    data = ml_eda.load_data(load["path"], loader=load["loader"],
                            **(load["options"] or {}))

    return data


def write_records(root: Path, kind: str) -> Path:
    """
    例と同じ列の名前で, 台車を何回も動かした記録の表を書く関数

    Parameters
    ----------
    root: Path
        表を書く場所
    kind: str
        例の名前. imitation は良い動かし方の記録, choices は 3 つの力から番号で
        選んだ記録, ほかは毎回でたらめに力を選んだ記録にする

    Returns
    ----------
    path: Path
        表の場所 (1 行が 0.1 秒)
    """
    dice = np.random.default_rng(0)
    rows = []
    for run in range(20):
        place, speed = dice.uniform(-2, 2, 2)
        for _ in range(40):
            pick = int(dice.integers(3))
            force = {"imitation": -0.9 * place - 1.7 * speed,
                     "choices": 2.0 * (pick - 1)}.get(kind,
                                                      dice.uniform(-3, 3))
            cost = place ** 2 + speed ** 2 + force ** 2
            rows.append((run, place, speed, force, pick, -cost))
            place, speed = place + 0.1 * speed, speed + 0.1 * force
    path = root / "records.csv"
    pd.DataFrame(rows, columns=list(CART_SHAPES)).to_csv(path, index=False)

    return path


def write_shots(root: Path) -> Path:
    """
    写真ごとの関節の角度と操作の表を置いた, 写真のフォルダを作る関数

    Parameters
    ----------
    root: Path
        フォルダを作る場所

    Returns
    ----------
    folder: Path
        写真のフォルダ
    """
    image = pytest.importorskip("PIL.Image")
    dice, rows = np.random.default_rng(0), []
    folder = root / "shots"
    folder.mkdir()
    for number in range(40):
        red, *angles = dice.uniform(0, 1, 3)
        name = f"{number:02}.png"
        image.new("RGB", (24, 24), (int(red * 255), 80, 80)).save(
            folder / name
        )
        rows.append((name, *angles, red - angles[0], red - angles[1]))
    pd.DataFrame(rows, columns=["file_name", *list(SHOT_SHAPES)[1:]]).to_csv(
        folder / "metadata.csv", index=False
    )

    return folder


def exported_frames(problem: dict, root: Path) -> dict[str, pd.DataFrame]:
    """
    レシピの下書きのとおりに書き出し, 分割ごとの元の行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    frames: dict[str, pd.DataFrame]
        分割の名前から表
    """
    eda = pytest.importorskip("ml_eda")
    data = eda.load_data(
        problem["data"]["source"], loader=problem["data"]["loader"],
        **(problem["data"].get("options") or {})
    )
    eda.export_dataset(data, recipe_from(problem)["recipe"], root)
    frames = eda.load_dataset(root).frames

    return frames


def exported_config(problem: dict, root: Path) -> tuple[dict, str]:
    """
    プロジェクトを書き出し, 学習の設定と, 学習の段階の手順の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    config: dict
        学習の設定
    told: str
        手順の文
    """
    make_project(problem, root / "project", accept_errors=True)
    text = (root / "project/configs/default/train.yaml").read_text("utf-8")
    told = next(step["text"] for step in next_steps(problem)
                if step["stage"] == "train")

    return yaml.safe_load(text), told
