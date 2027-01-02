import os
from typing import Iterator, Optional

from ml_quest.parts import require_single
from ml_quest.problem import (
    active_value, content_kind_of, data_location, get_value, upgrade_problem
)
from ml_quest.questions import PART

# 問題の設定から要るかが決まる機能. 名前は ML-Found の登録簿
# (describe_requirements) の名前と同じ (ML-Found には依存しないので,
# 名前が登録簿にあるかはテストで確認)
FEATURES = [
    {"value": "rl", "label": "強化学習 (環境とのやり取り。Gymnasium)"},
    {"value": "mujoco", "label": "MuJoCo (物理のシミュレータ)"},
    {"value": "ros2", "label": "ROS2 (機械とのやり取り)"},
    {"value": "cuda", "label": "CUDA (GPU で学習)"},
    {"value": "audio", "label": "音声の読み込み (FLAC、MP3、m4a など)"},
]

# ML-EDA が, 追加のライブラリを使って読む音声の拡張子 (WAVE は無くても読める)
PACKED_SOUNDS = (".flac", ".mp3", ".ogg", ".opus", ".aif", ".aiff", ".m4a")

# 試して集める集め方 (環境とのやり取りが要る)
TRIAL_COLLECTS = ["online", "simulator"]


def required_features(problem: dict) -> list[str]:
    """
    問題の設定の答えから, 要る機能の名前を返す関数

    答えの途中でも返す (確認のエラーがあっても, 画面が早めに入れ方の
    カードを出せるように)

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: list[str]
        要る機能の名前 (FEATURES の順. 要らなくなった問いの古い答えは
        使わない)

    Raises
    ----------
    ValueError
        バージョンが 1 以上の整数でないか, 知っているバージョンより新しい場合
    """
    # バージョン 1 は先にバージョン 2 へ移行
    problem = upgrade_problem(problem)
    require_single(problem, "必要な機能の判定")
    value = active_value

    # 答えごとに要る機能
    needed = {
        "rl": value(problem, f"{PART}.collect") in TRIAL_COLLECTS,
        "mujoco": value(problem, f"{PART}.simulator") == "mujoco",
        "ros2": value(problem, f"{PART}.ros2") is True,
        "cuda": value(problem, "ml.gpu") is True,
        "audio": uses_sounds(problem) and holds_packed_sounds(
            data_location(problem)),
    }
    names = [item["value"] for item in FEATURES if needed[item["value"]]]

    return names


def uses_sounds(problem: dict) -> bool:
    """
    学習に音声を使うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    sounds: bool
        1 件の中身が音声か, 画像などと組にした音声があるか
    """
    traits = get_value(problem, "data.shapes")
    sounds = content_kind_of(problem) == "audio" or (
        isinstance(traits, dict) and any(
            isinstance(trait, dict) and trait.get("kind") == "audio"
            for trait in traits.values())
    )

    return sounds


def holds_packed_sounds(location: Optional[str]) -> bool:
    """
    データに, 追加のライブラリを使って読む音声があるかを返す関数

    Parameters
    ----------
    location: Optional[str]
        データの場所 (入れていなければ None)

    Returns
    ----------
    packed: bool
        WAVE でない音声が 1 つでもあるか
    """
    packed = location is not None and any(
        name.lower().endswith(PACKED_SOUNDS)
        for name in file_names(os.path.expanduser(location))
    )

    return packed


def file_names(location: str) -> Iterator[str]:
    """
    フォルダの中のファイルの名前を, リンクの先のフォルダも含めて順に返す関数

    Parameters
    ----------
    location: str
        フォルダかファイルの場所 (ファイルなら, その名前だけ)

    Yields
    ----------
    name: str
        ファイルの名前
    """
    if not os.path.isdir(location):
        yield os.path.basename(location)
        return
    seen = set()
    for folder, folders, names in os.walk(location, followlinks=True):
        # 上のフォルダを指すリンクでは, 同じ所を回り続けるので, 先に進まない
        place = os.path.realpath(folder)
        if place in seen:
            folders.clear()
            continue
        seen.add(place)
        yield from names
