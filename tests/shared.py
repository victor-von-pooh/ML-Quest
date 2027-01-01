# 複数のテストで使う部品. 学習まで通すのに要るものの並びと, データセットと学習
# の設定の書き出し
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest
import yaml

from ml_quest import make_project, next_steps, recipe_from, record_project

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "ml_found.compose", "ml_modelcontrol")

# 言語モデルや公開の画像のモデルを調整する課題で, 学習まで通すのに要るもの
TUNING = ("torch", "transformers", "peft", "PIL.Image", "ml_eda",
          "ml_found.compose", "ml_modelcontrol")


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
