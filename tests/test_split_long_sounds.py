"""
長い録音を入れた, 式で組み立てる課題で, 録音を区間に分けて読む下書きを出すことを確認
するテスト
"""
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, get_value, recipe_from, reread_data, stale_reading
)
from ml_quest.long_sounds import SECONDS_NAME, SECONDS_OPTION, WHOLE_SAMPLES
from ml_quest.questions import PART, TOGETHER
from shared import exported_config
from test_folder_pairs import messages, started, written

eda = pytest.importorskip("ml_eda")

# 録音の周波数と, 1 件ではメモリに入らない長さ
RATE = 8000
LONG = WHOLE_SAMPLES + RATE

# 音から同じ長さの音を取り出す課題
PULLED = ("D: モデル audio -> low と同じ", "差: mean(abs(D(audio) - low))")


def save_sounds(
    root: Path, counts: list[int], sides: tuple[str, ...], rate: int = RATE
) -> Path:
    """
    同じ名前の録音を, フォルダごとに書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    counts: list[int]
        録音ごとのサンプルの数
    sides: tuple[str, ...]
        フォルダの名前 (空なら root に書く)
    rate: int = RATE
        周波数

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    for index, count in enumerate(counts):
        values = np.random.default_rng(index).integers(-9000, 9000, count)
        for scale, side in enumerate(sides or ("",), 1):
            file = root / side / f"{index:02d}.wav"
            file.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(file), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(rate)
                stream.writeframes((values // scale).astype("<i2").tobytes())

    return root


@pytest.mark.parametrize("files, split", [
    (5, {"method": "group", "column": "file"}),
    (2, {"method": "time", "time": "frame"})
])
def test_long_recordings_are_split(
    files: int, split: dict, tmp_path: Path
) -> None:
    """
    長さの違う長い録音の組を, 同じ長さの区間に分けて読み, 学習用と検証用を録音ごとに
    分ける. 録音が 2 本までなら, 時刻の後ろを検証用にする
    """
    counts = [LONG + 777 * index for index in range(files)]
    root = save_sounds(tmp_path / "data", counts, ("mix", "low"))

    # 録音が少ないと, 式に相手の名前を書くまでは組と決まらない. 組にする案内だけを出す
    first = attach_data(started(), str(root))
    assert SECONDS_OPTION not in (get_value(first, "data.options") or {})
    assert "相手の名前 low を式に書いてから" in messages(first)
    assert "録音が最長" not in messages(first)
    first = written(first, PULLED)
    assert stale_reading(first)
    problem = reread_data(first)
    assert get_value(problem, "data.options")[SECONDS_OPTION] == 8
    shapes = get_value(problem, "data.shapes")
    assert shapes["audio"]["shape"] == shapes["low"]["shape"] == [1, 64_000]
    assert get_value(problem, TOGETHER) == split.get("column")
    text = messages(problem)
    assert f"録音が最長 {max(counts) / RATE:.0f} 秒と長く" in text
    assert f"録音 {files} 本が {7 * files + files:,} 件になります" in text
    assert f"読み込みの設定「{SECONDS_NAME}」で変えられます" in text
    assert not stale_reading(problem)

    # 下書きのまま書き出すと, 1 本の録音の区間は 1 つの分割に入る
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    assert {key: recipe["split"][key] for key in split} == split
    data = eda.load_data(load["path"], loader=load["loader"],
                         **load["options"])
    wanted = eda.profile(data)["items"]["recommended"]["split"]
    assert {key: wanted[key] for key in split} == split
    eda.export_dataset(data, recipe, tmp_path / "dataset")

    # 分けた後は軽いので, 長い音の注意は出さず, 6 件ずつ渡す
    assert "モデルが丸ごと計算するので" not in "".join(start["notes"])
    config, _ = exported_config(problem, tmp_path)
    assert config["data"]["batch_size"] == 6


@pytest.mark.parametrize("sides, table, labels", [
    # 値を書いた表と, 種類ごとのフォルダ
    ((), "file_name,mood\n00.wav,1.5\n01.wav,2.5\n02.wav,4.0\n", ["mood"]),
    (("dog", "cat"), None, ["label"])
])
def test_recordings_with_values_stay_whole(
    sides: tuple, table: Optional[str], labels: list, tmp_path: Path
) -> None:
    """
    録音 1 本に 1 つの値か種類を付けたデータは分けず, 分けられることだけを伝える
    """
    root = save_sounds(tmp_path / "data", [LONG] * 3, sides)
    if table:
        (root / "metadata.csv").write_text(table, "utf-8")
    else:
        # 組に見えないように, 番号の無い名前に変える
        for name, file in zip("abc", sorted((root / "cat").iterdir())):
            file.rename(file.with_name(f"{name}.wav"))
    problem = attach_data(started(), str(root))
    assert SECONDS_OPTION not in (get_value(problem, "data.options") or {})
    assert get_value(problem, "data.reading")["sounds"]["labels"] == labels
    text = messages(problem)
    assert f"録音 1 本ごとの値の列「{labels[0]}」があるので" in text
    assert f"読み込みの設定「{SECONDS_NAME}」に秒数を入れて" in text


def test_other_tasks_read_recordings_whole(tmp_path: Path) -> None:
    """
    式で組み立てない課題では分けない. 役割を変えたら, 読み直しを勧め, 読み直すと分け方
    が替わる
    """
    root, role = save_sounds(tmp_path / "data", [LONG] * 3, ()), f"{PART}.role"
    problem = attach_data(started(), str(root))
    assert get_value(problem, TOGETHER) == "file"
    assert "start" in get_value(problem, "information.columns")
    plain = answer(problem, role, "predict")
    assert stale_reading(plain) == [role]
    whole = reread_data(plain)
    assert SECONDS_OPTION not in (get_value(whole, "data.options") or {})
    assert "start" not in get_value(whole, "information.columns")
    assert "録音が最長" not in messages(whole)
    assert not stale_reading(whole)
    back = answer(whole, role, "compose")
    assert stale_reading(back) == [role]
    again = reread_data(back)
    assert get_value(again, "data.options") == {SECONDS_OPTION: 8}
    assert "start" in get_value(again, "information.columns")


def test_short_recordings_are_not_split(tmp_path: Path) -> None:
    """
    1 件でメモリに入る録音は分けない
    """
    root = save_sounds(tmp_path / "data", [WHOLE_SAMPLES] * 3, ())
    problem = attach_data(started(), str(root))
    assert "sounds" not in get_value(problem, "data.reading")
    assert get_value(problem, "data.shapes")["audio"]["shape"] == [
        1, WHOLE_SAMPLES
    ]


def test_chosen_seconds_are_kept(tmp_path: Path) -> None:
    """
    使う人が決めた秒数は変えず, 学習用と検証用は録音ごとに分ける
    """
    root = save_sounds(tmp_path / "data", [LONG] * 3, ())
    problem = attach_data(started(), str(root), options={SECONDS_OPTION: 4})
    assert get_value(problem, "data.shapes")["audio"]["shape"] == [1, 32_000]
    assert get_value(problem, TOGETHER) == "file"
    again = reread_data(problem)
    assert get_value(again, "data.options") == {SECONDS_OPTION: 4}


@pytest.mark.parametrize("rate, chosen, samples, told", [
    # 自動で分けた区間は, もう十分に短いので, 短くする案内を出さない
    (48_000, None, 96_000, None), (44_100, None, 88_200, None),
    (48_000, 4, 192_000, "今は 4 秒ずつの区間に分けています。もっと短い音で"),
    (48_000, 1, 48_000, None)
])
def test_split_recordings_are_not_asked_to_be_split(
    rate: int, chosen: Optional[int], samples: int, told: Optional[str],
    tmp_path: Path
) -> None:
    """
    もう分けた録音には, 秒数を入れて分ける案内を出さない. 使う人が決めた秒数でまだ長
    いときは, 今の長さと, 秒数を小さくできることを伝える
    """
    root = save_sounds(tmp_path / "data", [WHOLE_SAMPLES + rate] * 3,
                       ("mix", "low"), rate)
    options = {} if chosen is None else {SECONDS_OPTION: chosen}
    problem = attach_data(
        started(), str(root), options={"folders": "pair", **options}
    )
    problem = written(problem, PULLED)
    assert get_value(problem, "data.shapes")["audio"]["shape"] == [1, samples]
    notes = "".join(recipe_from(problem)["notes"])
    assert "に秒数を入れて" not in notes
    assert ("サンプルと長く" in notes) is (told is not None)
    assert told is None or told in notes
    assert ("2 秒ずつの区間に分けて読みました" in messages(problem)) is (
        chosen is None
    )


def test_data_that_cannot_be_split_is_read_whole(tmp_path: Path) -> None:
    """
    数値の配列と組にした録音は分けられないので, 止めずに, 1 本ずつ読む
    """
    root = save_sounds(tmp_path / "data", [LONG] * 3, ("mix",))
    for index in range(3):
        (root / "curve").mkdir(exist_ok=True)
        np.save(root / f"curve/{index:02d}.npy", np.zeros(8, "float32"))
    problem = attach_data(started(), str(root))
    assert SECONDS_OPTION not in (get_value(problem, "data.options") or {})
    assert get_value(problem, "data.shapes")["audio"]["shape"] == [1, LONG]


def test_names_are_the_ones_of_ml_eda() -> None:
    """
    設定の名前と画面の名前が ML-EDA と同じ
    """
    assert eda.OPTION_NAMES[SECONDS_OPTION] == SECONDS_NAME
