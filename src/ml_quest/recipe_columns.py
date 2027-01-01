"""
ML-EDA のレシピが使う列を調べ, レシピから列を外す部分 (問題の設定は読まない)
"""
from typing import Any


def material_columns(recipe: Any) -> set[str]:
    """
    レシピの足した入力データに選んだ列を返す関数

    文と画像の入力データは元の表から中身を読むので, 手順で落とした列でも学習に入る

    Parameters
    ----------
    recipe: Any
        ML-EDA のレシピ (無ければ None)

    Returns
    ----------
    columns: set[str]
        列の名前 (入力データを足していなければ空)
    """
    materials = recipe.get("materials") if isinstance(recipe, dict) else None
    columns = set()
    for item in materials if isinstance(materials, list) else []:
        if isinstance(item, dict):
            names = item.get("columns") or [item.get("column")]
            columns |= {name for name in names if isinstance(name, str)}

    return columns


def without_column(steps: list, column: str) -> list:
    """
    過去の値と落とす手順の他の手順の対象から, 列を外す関数

    Parameters
    ----------
    steps: list
        レシピの手順
    column: str
        外す列

    Returns
    ----------
    kept: list
        外した後の手順 (対象が無くなった手順は除く)
    """
    # columns を持つ手順は列を外し, 1 つの列 (column) の手順は除く
    kept = []
    for step in steps:
        if step.get("op") in ("lag", "drop_columns"):
            kept.append(step)
            continue
        if step.get("column") == column:
            continue
        names = step.get("columns")
        if isinstance(names, list) and column in names:
            rest = [name for name in names if name != column]
            if not rest:
                continue
            step = {**step, "columns": rest}
        kept.append(step)

    return kept


def without_material(materials: list, column: str) -> list:
    """
    足した入力データから, 1 つの列を外す関数

    Parameters
    ----------
    materials: list
        レシピの materials
    column: str
        外す列

    Returns
    ----------
    kept: list
        外した後の入力データ (使う列が無くなった入力データは除く)
    """
    kept = []
    for item in materials:
        if item.get("column") == column:
            continue
        names = item.get("columns")
        if isinstance(names, list) and column in names:
            rest = [name for name in names if name != column]
            if not rest:
                continue
            item = {**item, "columns": rest}
        kept.append(item)

    return kept
