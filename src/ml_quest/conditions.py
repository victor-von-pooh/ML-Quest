"""
条件の値から場を求める課題で, 時刻だけが違う件のように, 1 つを除いた条件が同じ件が並ぶ
データを見分けるモジュール

風の速さと向きを決めた 1 回の計算から, 時刻ごとの場を何件も取り出したデータを無作為に分
けると, 検証用の件と同じ条件の別の時刻が学習用に入り, 評価が実際より良く出る
"""
from typing import NamedTuple, Optional, Sequence

import pandas as pd

from ml_quest.array_actions import NUMBER_WORDS, RUN_HEADS, words_of

# まとめて分けるのに要る, 条件の種類の数の下限. これより少ないと, どれを検証用にするかで
# 値が大きく変わる
LEAST_CONDITIONS = 4

# 時刻の列の名前の語. 条件が時刻のほかに 1 つだけだと, どちらが 1 回の計算を表すかが値だ
# けでは分からないので, 名前で決める
TIME_WORDS = {"time", "times", "t", "step", "steps", "timestep", "timesteps"}
TIME_LETTERS = ("時刻", "時間", "経過")

# 1 回の計算や記録の名前を入れた, 文字の列の名前の語と, 後ろに続く語
RECORD_WORDS = (*RUN_HEADS, "case", "sim", "simulation", "file", "filename")
RECORD_ENDS = (*NUMBER_WORDS, "name")


class Repeated(NamedTuple):
    """
    1 つを除いて同じ条件の件が並ぶデータの, 列の名前と件の数

    Attributes
    ----------
    column: str
        値が同じなら, ほかの条件も同じになる列
    moving: str
        同じ条件の件の中で違う列
    count: float
        同じ条件の件の数の平均
    """
    column: str
    moving: str
    count: float


def is_time(name: str) -> bool:
    """
    時刻の列の名前かを返す関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    time: bool
        時刻の語があれば True
    """
    time = not TIME_WORDS.isdisjoint(words_of(name)) or any(
        word in name for word in TIME_LETTERS
    )

    return time


def is_record(name: str) -> bool:
    """
    1 回の計算や記録の名前を入れた, 文字の列の名前かを返す関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    record: bool
        run, case_name, sim_id などなら True. run_type のように, 計算の種類を表す語
        が続けば False
    """
    first, *rest = words_of(name) or [""]
    record = first in RECORD_WORDS and {*rest} <= {*RECORD_ENDS}

    return record


def repeated_conditions(
    frame: pd.DataFrame, columns: Sequence[str]
) -> Optional[Repeated]:
    """
    1 つを除いて同じ条件の件が並ぶなら, まとめて分けるのに使える列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        データの表
    columns: Sequence[str]
        条件の列

    Returns
    ----------
    found: Optional[Repeated]
        列の名前と件の数. 条件が 1 つだけか, 同じ条件の件が平均で 2 件に満たないか,
        条件を全ての組み合わせで試したデータのように, 1 つの列では条件が決まらなけれ
        ば None
    """
    for moving in columns:
        rest = [column for column in columns if column != moving]
        if not rest or len(rest) == 1 and not is_time(moving):
            continue
        kinds = len(frame[rest].drop_duplicates())
        column = next((name for name in rest
                       if frame[name].nunique() == kinds), None)
        if column is not None and kinds >= LEAST_CONDITIONS and (
            len(frame) >= 2 * kinds
        ):
            found = Repeated(column, moving, len(frame) / kinds)
            return found

    return None
