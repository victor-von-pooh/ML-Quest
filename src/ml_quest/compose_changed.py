# 役割「式で組み立てる」で学習した後に, 問題の式か数が変わったと言い切れるかを返す.
# 学習・評価の段階と推論の段階が, 前の式で学習した結果を今の結果として見せないために
# 使う. どちらも同じ判定になるように, 比べ方はここにだけ書く
import functools
import json
from pathlib import Path
from typing import Any, Optional

import yaml

from ml_quest.compose import compose_config
from ml_quest.compose_role import COMPOSE_KEYS, is_composed, read_composed
from ml_quest.compose_skeleton import network_rows
from ml_quest.problem import active_value, upgrade_problem
from ml_quest.verdict_files import (
    PROBLEM_ERRORS, RUN_CONFIG_FILE, RUN_PROBLEM_FILE, read_plain_file
)

# 式の設定を読めないときの例外 (小数にできない大きさの数を含む)
READ_ERRORS = (*PROBLEM_ERRORS, OverflowError)

# 中身をそのまま比べる, config の compose の項目
SAME_PARTS = ("places", "constants", "sequences", "models", "values")

# 名前や並べ方だけで, 答えが変わらない項目 (求める値の行と列の名前, 学習の後に使う
# 値の横に並べるもの)
LABEL_KEYS = ("rows", "columns")
BESIDE_KEYS = ("beside",)

# 実験が残したファイルの中身ごとに, 読み取りの結果を使い回す数の上限. 進み具合は何
# 度も読み直され, 実験の写しは変わらないため
COPIES_KEPT = 64

# 読むファイルの大きさの上限. 費用の表を式の欄に書くと, 300 x 300 で 1 MiB を超える
MAX_FORMULA_BYTES = 20 * 1024 * 1024


def without(item: dict, keys: tuple[str, ...]) -> dict:
    """
    辞書から, 比べない項目を除く関数

    Parameters
    ----------
    item: dict
        config の 1 つの行
    keys: tuple[str, ...]
        除く項目

    Returns
    ----------
    rest: dict
        残りの項目
    """
    rest = {key: value for key, value in item.items() if key not in keys}

    return rest


def even(value: Any) -> Any:
    """
    式の設定を, YAML を通した値と比べられる形にそろえる関数

    Parameters
    ----------
    value: Any
        式の設定

    Returns
    ----------
    evened: Any
        JSON で書ける形にして, 空白を除き, 累乗の ^ を ** にそろえた値 (空白だけを
        変えた式は同じ式. config を上書きするときは, 累乗をどちらでも書ける)
    """
    evened = json.loads(
        json.dumps(value).replace(" ", "").replace("^", "**")
    )

    return evened


def answer_parts(config: dict[str, Any]) -> dict[str, Any]:
    """
    式の設定から, 学習の結果が変わる所だけを取り出す関数

    Parameters
    ----------
    config: dict[str, Any]
        config の compose の節

    Returns
    ----------
    parts: dict[str, Any]
        範囲, 使う数, モデル, 計算, 求める値, 小さくするものと守る条件, 学習の後に
        使う値, 最良の時点を選ぶ値 (行と列の名前, 式の名前, ほかの確認に使う値, 試
        す回数は除く)
    """
    config = even(config)
    parts: dict[str, Any] = {
        key: config.get(key) or {} for key in SAME_PARTS
    }
    parts["unknowns"] = {
        name: without(item, LABEL_KEYS)
        for name, item in (config.get("unknowns") or {}).items()
    }
    # 繰り返しの名前は回数から付くので, 回数だけを上書きした実験の名前は違う
    # (行を並べ替えただけで並びが変わらないように, 中の行の名前の順もそろえる)
    parts["loops"] = sorted(
        (config.get("loops") or {}).values(),
        key=lambda item: json.dumps(item, sort_keys=True)
    )
    # 重みを書いた式があると重みの自動の調整が止まるので, 書いていないことと 1 を
    # 分ける
    terms = [
        [str(item.get("formula")), float(item["weight"])
         if item.get("weight") is not None else None, item.get("moves") or []]
        for item in (config.get("terms") or {}).values()
    ]
    parts["terms"] = sorted(terms, key=json.dumps)
    parts["uses"] = sorted(
        json.dumps(without(item, BESIDE_KEYS), sort_keys=True)
        for item in (config.get("uses") or {}).values()
    )
    chosen = (config.get("measures") or {}).get(config.get("best")) or {}
    parts["best"] = [chosen.get("formula"), chosen.get("better")]

    return parts


def problem_parts(problem: dict) -> Optional[dict[str, Any]]:
    """
    問題の設定から書き出される式の, 学習の結果が変わる所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    parts: Optional[dict[str, Any]]
        written (4 つの欄に書いた文), config (answer_parts の値), shapes (config
        の compose の外に書き出す, モデルの大きさと, 前後の行とつないだ列の決まり).
        式で組み立てない問題か, 式に直す所があるか, 読めなければ None
    """
    try:
        problem = upgrade_problem(problem)
        reading = read_composed(problem) if is_composed(problem) else None
        if reading is None or reading.faults:
            return None
        parts: dict[str, Any] = {
            "written": {name: active_value(problem, key)
                        for name, key in COMPOSE_KEYS.items()},
            "config": answer_parts(compose_config(reading)),
            "shapes": even([network_rows(problem, reading), reading.rows,
                            reading.joints])
        }
    except READ_ERRORS:
        return None

    return parts


@functools.lru_cache(maxsize=COPIES_KEPT)
def copied_parts(content: bytes) -> str:
    """
    実験が残した問題の設定の, 学習の結果が変わる所を返す関数

    Parameters
    ----------
    content: bytes
        問題の設定のファイルの中身

    Returns
    ----------
    parts: str
        problem_parts の値の JSON (残した結果を呼び出し側が書き換えないように, 文字
        列で返す)
    """
    try:
        problem = yaml.safe_load(content.decode("utf-8"))
    except READ_ERRORS:
        problem = None
    parts = json.dumps(
        problem_parts(problem) if isinstance(problem, dict) else None
    )

    return parts


@functools.lru_cache(maxsize=COPIES_KEPT)
def used_parts(content: bytes) -> str:
    """
    実験が学習に使った式の設定の, 学習の結果が変わる所を返す関数

    Parameters
    ----------
    content: bytes
        実験の config のファイルの中身

    Returns
    ----------
    parts: str
        answer_parts の値の JSON (読めなければ null)
    """
    try:
        config = yaml.safe_load(content.decode("utf-8"))
        parts = json.dumps(answer_parts(config["compose"]))
    except READ_ERRORS:
        parts = json.dumps(None)

    return parts


def changed_since(run_dir: Path, current: Optional[dict[str, Any]]) -> bool:
    """
    実験の後で, 問題の式か数が変わったと言い切れるかを返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    current: Optional[dict[str, Any]]
        今の問題の式 (problem_parts の値. 読めなければ None)

    Returns
    ----------
    changed: bool
        書き出した後に問題の式が変わり, 学習に使った式が今の問題の式と違えば True.
        式を手で書き換えたか上書きして学習した実験も, 使った式を今の問題と比べる.
        問題の式が変わっていない実験と, 式を残していない実験は False
    """
    copied = read_plain_file(
        run_dir / RUN_PROBLEM_FILE, None, MAX_FORMULA_BYTES
    )
    if current is None or copied is None:
        return False

    # 書いた文が同じなら, 入れたデータの形だけが違っていても, 式は変わっていない
    exported = json.loads(copied_parts(copied))
    if exported is None or exported["written"] == current["written"]:
        return False
    if all(exported[key] == current[key] for key in ("config", "shapes")):
        return False

    # 学習に使った式が今の問題と同じなら, 先に上書きして試した式を問題に書いたとき
    content = read_plain_file(
        run_dir / RUN_CONFIG_FILE, None, MAX_FORMULA_BYTES
    )
    used = None if content is None else json.loads(used_parts(content))
    if used is None:
        return False

    # モデルの大きさなどは config の compose に無い. 書き出したままの式で学習した
    # 実験だけ, 書き出したときの大きさを比べられる
    changed = used != current["config"] or (
        used == exported["config"] and exported["shapes"] != current["shapes"]
    )

    return bool(changed)
