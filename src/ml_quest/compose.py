# 役割「式で組み立てる」の答えの, 読み取りの入口. 4 つの欄に 1 行ずつ書いた
# 文を読み, 直す所か, ML-Found の compose に渡す config を返す. 画面が書いた行
# をその場で確かめるので, PyTorch を読まない
from typing import Any, Mapping, Optional

from ml_quest.compose_check import check_reading, config_formula
from ml_quest.compose_lines import (
    LAW_BUDGET, LAW_SIZE, Reading, read_formulas, read_names
)
from ml_quest.compose_uses import check_uses


def read_compose(
    names: Optional[str], terms: Optional[str],
    measures: Optional[str] = None,
    data: Optional[Mapping[str, Optional[list]]] = None,
    traits: Optional[Mapping[str, Mapping]] = None,
    uses: Optional[str] = None
) -> Reading:
    """
    4 つの欄の文を読み, 直す所を確かめる関数

    Parameters
    ----------
    names: Optional[str]
        「式で使うもの」の答え
    terms: Optional[str]
        「小さくするものと、守る条件」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え
    data: Optional[Mapping[str, Optional[list]]] = None
        書かなくても式で使えるデータの名前から, 1 件の形 (決まっていなければ
        None)
    traits: Optional[Mapping[str, Mapping]] = None
        画像や配列の名前から, データを入れたときの形の記録 (data.shapes. 件ご
        とに形が違うことと, 複素数かを読む)
    uses: Optional[str] = None
        「学習の後に使う値」の答え

    Returns
    ----------
    reading: Reading
        読んだ行 (直す所は faults. 無ければ compose_config に渡せる. データの
        今の形とだけ合わない所は notes)
    """
    reading = Reading(heads=set(data or {}), graph={
        name: trait for name, trait in (traits or {}).items()
        if "per" in trait
    })
    read_names(names, reading)
    read_formulas(terms, "terms", reading)
    read_formulas(measures, "measures", reading)
    read_formulas(uses, "uses", reading)
    check_reading(reading, data or {}, traits or {})
    check_uses(reading, data or {}, traits or {})

    return reading


def law_config(law: dict) -> dict:
    """
    形から探す式の行に, 書いていない決まりを足す関数

    書き出した後で, 長さと試す式の数を config から変えられるように, 書かなかった
    ときの値もそのまま並べる

    Parameters
    ----------
    law: dict
        読んだ行の models の 1 つ (inputs と formula)

    Returns
    ----------
    config: dict
        ML-Found の models の 1 つ
    """
    written = law["formula"] if isinstance(law["formula"], dict) else {}
    config = {"inputs": law["inputs"], "formula": {
        "size": LAW_SIZE, "budget": LAW_BUDGET, **written
    }}

    return config


def compose_config(reading: Reading) -> dict:
    """
    読んだ行を, ML-Found の config の compose の形にする関数

    Parameters
    ----------
    reading: Reading
        read_compose の結果 (直す所の無いもの)

    Returns
    ----------
    config: dict
        places, constants, unknowns, sequences, models, values, loops,
        terms, measures, uses, best のうち, 書いたもの
    """
    config: dict[str, Any] = {
        "places": reading.places,
        "constants": {name: config_formula(item) if isinstance(item, str)
                      else item for name, item in reading.constants.items()},
        "unknowns": reading.unknowns, "sequences": reading.sequences,
        "models": {name: law_config(item) if "formula" in item else item
                   for name, item in reading.models.items()},
        "values": {name: config_formula(text)
                   for name, text in reading.values.items()},
        "loops": {
            name: {"steps": loop["steps"], "state": {
                state: {key: config_formula(text)
                        for key, text in item.items()}
                for state, item in loop["state"].items()
            }} for name, loop in reading.loops.items()
        },
        **{part: {name: {**item, "formula": config_formula(item["formula"])}
                  for name, item in getattr(reading, part).items()}
           for part in ("terms", "measures")},
        "uses": {name: {key: list(map(config_formula, value))
                        if key == "beside" else config_formula(value)
                        if key == "formula" else value
                        for key, value in item.items()}
                 for name, item in reading.uses.items()},
        "best": reading.best
    }
    config = {name: part for name, part in config.items() if part}

    return config
