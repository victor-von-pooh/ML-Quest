"""
音になる値を, もとの音や近づけた相手の音と並べて聞けるように書き出すことを確認す
るテスト
"""
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Optional
import wave

import numpy as np
import pytest
import yaml

from ml_quest import answer, attach_data, make_project
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import LEAST_RATE, MOST_RATE, sound_note
from ml_quest.compose_sounds import (
    LEAST_SAMPLES, MOST_CHANNELS, RATES_PART
)
from test_compose_training import TRAINING, export_dataset
from test_folder_pairs import (
    PART, RESTORE, UNMIX, started, write_pictures, write_sounds, written
)

# 混ざった音を 2 つに分ける課題の, 式で使うものと小さくするもの
NAMES = "S: モデル audio -> 2 x 1024"
TERMS = "差: mse(S(audio)[:, 0:1], high) + mse(S(audio)[:, 1:2], low)"


def used(
    uses: str, names: str = NAMES, terms: str = TERMS,
    measures: Optional[str] = None, partner: Optional[str] = "audio"
) -> Any:
    """
    混ざった音と 2 つの相手のある課題の, 学習の後に使う値を読む関数

    Parameters
    ----------
    uses: str
        学習の後に使う値の答え
    names: str = NAMES
        式で使うものの答え
    terms: str = TERMS
        小さくするものの答え
    measures: Optional[str] = None
        確認に使う値の答え
    partner: Optional[str] = "audio"
        相手のデータの種類 (None なら配列)

    Returns
    ----------
    read: Any
        config の uses (直す所があれば, その文)
    """
    shape = [1, 1024]
    traits = {name: {"shape": shape, "material": name,
                     **({"kind": partner} if partner else {})}
              for name in ("high", "low")}
    traits["audio"] = {"shape": shape, "folder": "mix"}
    reading = read_compose(
        names=names, terms=terms, measures=measures, uses=uses,
        data={name: shape for name in traits}, traits=traits
    )
    read = "".join(fault.message for fault in reading.faults) or (
        compose_config(reading)["uses"]
    )

    return read


@pytest.mark.parametrize("note, expected", [
    ("音 16000 Hz", (16000, "")), ("音 16,000Hz", (16000, "")),
    ("音 22.05 kHz", (22050, "")), ("音 16000", (16000, "")),
    ("音として聞く: 8 kHz", (8000, "")),
    ("サンプリング周波数 44100 Hz", (44100, "")),
    ("high と並べる、音 8000 Hz", (8000, "high と並べる")),
    ("音 8000 Hz, high と並べる", (8000, "high と並べる")),
    # 音の名前や番号は, 周波数と読まない
    ("低い音", (None, "低い音")), ("音 2", (None, "音 2")), ("", (None, ""))
])
def test_sound_notes(note: str, expected: tuple) -> None:
    """
    名前の括弧の中から, サンプリング周波数と残りを読む
    """
    assert sound_note(note) == expected


@pytest.mark.parametrize("uses, item", [
    ("高い音: S(audio)[:, 0:1]",
     {"formula": "S(audio)[:, 0:1]", "beside": ["audio", "high"]}),
    # 2 つの音をまとめて受け取る行では, 相手も 2 つ
    ("高い音: S(audio)",
     {"formula": "S(audio)", "beside": ["audio", "high", "low"]}),
    # 並べる値を書いた行は, 書いたまま
    ("高い音 (high と並べる、音 8 kHz): S(audio)[:, 0:1]",
     {"formula": "S(audio)[:, 0:1]", "sound": 8000, "beside": ["high"]}),
    ("高い音 (音 4000 Hz): S(audio)[:, 0:1, 0:512]",
     {"formula": "S(audio)[:, 0:1, 0:512]", "sound": 4000,
      "beside": ["audio"]}),
    # 音にならない値には並べない
    ("高い音: mean(S(audio), dim=2)", {"formula": "mean(S(audio), dim=2)"}),
    ("高い音: S(audio)[:, 0:1, 0:512]",
     {"formula": "S(audio)[:, 0:1, 0:512]"})
])
def test_sounds_beside(uses: str, item: dict) -> None:
    """
    音になる値の横に, もとの音と近づけた相手の音を並べる
    """
    assert used(uses) == {"高い音": item}


def test_beside_through_names() -> None:
    """
    途中の量の名前で書いた式でも, 近づけた相手の音を見つける
    """
    names = f"{NAMES}\n高 = S(audio)[:, 0:1]\n残り = S(audio)[:, 1:2] - low"
    terms = "差: mse(高, high) + mean(残り^2)"
    read = used("高い音: S(audio)[:, 0:1]\n低い音: S(audio)[:, 1:2]\n"
                "同じ高い音: 高", names, terms)
    assert {name: item["beside"] for name, item in read.items()} == {
        "高い音": ["audio", "high"], "低い音": ["audio", "low"],
        "同じ高い音": ["audio", "high"]
    }


def test_beside_long_chain() -> None:
    """
    前の値を 2 回使う行が何十行も続く式でも, すぐに相手の音を見つける
    """
    count = 60
    rows = [f"a{row + 1} = a{row} + 0.5 * tanh(a{row})"
            for row in range(count)]
    names = "\n".join([NAMES, "a0 = S(audio)[:, 0:1]", *rows])
    started_at = perf_counter()
    read = used(f"直した音: a{count}\n"
                f"同じ音: a{count - 1} + 0.5 * tanh(a{count - 1})\n"
                "途中の音: a3", names, f"差: mse(a{count}, high)")
    assert perf_counter() - started_at < 10
    assert {name: item["beside"] for name, item in read.items()} == (
        dict.fromkeys(["直した音", "同じ音", "途中の音"], ["audio", "high"])
    )


@pytest.mark.parametrize("names, value, right", [
    # モデルが出すものに付けた名前
    ("S: モデル audio -> 高 1 x 1024, 低 1 x 1024", "高", "high"),
    # 強さと位相の表から戻した波形
    ("S: モデル 強さ -> 65 x 65\n表 = stft(audio[:, 0], 128, 16)\n"
     "強さ = abs(表)\n"
     "戻す = istft(polar(S(強さ), angle(表)), 128, 16, 1024)",
     "戻す", "high[:, 0]")
])
def test_beside_other_values(names: str, value: str, right: str) -> None:
    """
    モデルが出すものの名前で書いた音や, 表から戻した音にも, もとの音と近づけた相
    手の音を並べる
    """
    read = used(f"高い音: {value}", names, f"差: mse({value}, {right})")
    assert read["高い音"]["beside"] == ["audio", "high"]


def test_beside_single_sound() -> None:
    """
    雑音を足した音から元の音に戻す課題では, 元の音を並べる. 組が配列なら, 音とみ
    なさない
    """
    names = "D: モデル 受け -> 1 x 1024\n受け = audio + 0.1 * noise(audio)"
    read = used("戻した音: D(受け)", names, "差: mse(D(受け), audio)")
    assert read["戻した音"]["beside"] == ["audio"]
    read = used("高い音: S(audio)[:, 0:1]", partner=None)
    assert read["高い音"]["beside"] == ["audio"]


@pytest.mark.parametrize("uses, words", [
    ("高い音 (音 16 Hz): S(audio)[:, 0:1]", "1,000 から 384,000 の整数で"),
    ("高い音 (音 22.0501 kHz): S(audio)[:, 0:1]", "「(音 16000 Hz)」のように"),
    ("高い音 (音 16000 Hz、立体): S(audio) > 0", "どちらか 1 つだけ"),
    ("高い音 (音 16000 Hz): mean(S(audio), dim=2)", "この値は、1 件が 2 です"),
    ("高い音 (音 16000 Hz): reshape(S(audio), -1, 2, 32, 32)",
     "この値は、1 件が 2 x 32 x 32 です")
])
def test_sound_faults(uses: str, words: str) -> None:
    """
    音にできない値と読めない周波数は, 書き出す前に伝える
    """
    read = used(uses)
    assert isinstance(read, str) and words in read


@pytest.mark.parametrize("files, steps, others, length, expected", [
    # 元のファイルの周波数のまま
    ([8000, 8000], [], [], 64, {"audio": 8000, "high": 8000}),
    # 周波数をそろえた後の数
    ([8000, 44100], [16000], [16000], 64, {"audio": 16000, "high": 16000}),
    ([8000, 8000], [16000], [], 64, {"audio": 16000, "high": 16000}),
    # 組の相手だけ周波数が高い (長さが 2 倍)
    ([4000, 4000], [], [], 128, {"audio": 4000, "high": 8000}),
    # 長さを変える手順があれば, 長さの比は周波数の比とは限らない
    ([8000, 8000], [None], [], 128, {"audio": 8000}),
    # 件ごとに違う周波数は, 1 つに決まらない
    ([8000, 16000], [], [], 64, {}), ([8000, None], [], [], 64, {
        "audio": 8000, "high": 8000
    })
])
def test_sample_rates(
    tmp_path: Path, files: list, steps: list, others: list, length: int,
    expected: dict
) -> None:
    """
    書き出すコードは, データセットの表と手順から音の周波数を調べる
    """
    pandas = pytest.importorskip("pandas")
    omegaconf = pytest.importorskip("omegaconf")

    def made(rates: list) -> list:
        # 周波数をそろえる手順 (None なら, 長さをそろえる手順)
        return [{"op": "resample", "rate": rate} if rate else
                {"op": "fix_length", "length": 64} for rate in rates]

    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump({
        "item_steps": made(steps), "materials": [
            {"name": "high", "kind": "audio", "item_steps": made(others)},
            {"name": "map", "kind": "array"}
        ]
    }))
    rows = pandas.DataFrame({"sample_rate": files})
    space = {
        "Any": Any, "PROJECT_DIR": tmp_path, "OmegaConf": omegaconf.OmegaConf,
        "load_dataset": lambda _: SimpleNamespace(frames={"train": rows})
    }
    exec(RATES_PART, space)
    cfg = omegaconf.OmegaConf.create({"data": {
        "dataset": ".", "names": {"audio": "x", "high": "high", "map": "map"}
    }})
    tensors = {"train": {"audio": np.zeros((2, 1, 64)),
                         "high": np.zeros((2, 1, length)),
                         "map": np.zeros((2, 3))}}
    assert space["sample_rates"](cfg, tensors) == expected


@pytest.mark.parametrize("uses, learned, titles", [
    ("高い音: S(audio)[:, 0:1]", True,
     ["もとの音「audio」", "求めた音「高い音」", "比べる音「high」"]),
    # 学ぶものの無い, 計算だけの課題
    ("重ねた音: 重み * (high + low)", False,
     ["もとの音「high」", "もとの音「low」", "求めた音「重ねた音」"])
])
def test_listen_to_results(
    tmp_path: Path, uses: str, learned: bool, titles: list[str]
) -> None:
    """
    音の組を入れて学習か計算をすると, もとの音, 求めた音, 正解の音が, 元の周波数
    の WAV で残る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = written(attach_data(
        started(), str(write_sounds(tmp_path / "data")),
        copy_to=str(tmp_path / "copies")
    ), UNMIX)
    problem = answer(problem, f"{PART}.compose.uses", uses)
    if not learned:
        for part, text in (("compose.names", "重み: 0.5"),
                           ("compose.terms", None), ("baseline", None)):
            problem = answer(problem, f"{PART}.{part}", text)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    assert "もとの音, 求めた音, 比べる音の順に" in (
        (project / "README.md").read_text("utf-8")
    )
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         *(["trainer.epochs=2"] if learned else [])],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [run] = (project / "outputs/compose").glob("*/*/samples")
    items = {item["name"]: item for item
             in yaml.safe_load((run / "index.json").read_text())["samples"]
             if item["kind"] == "audio"}
    assert [items[f"use_1_1_sound_{order}"]["caption"].split("(")[0]
            for order in (1, 2, 3)] == titles
    for item in items.values():
        with wave.open(str(run / item["file"])) as file:
            assert (file.getframerate(), file.getnframes()) == (8000, 64)


@pytest.mark.parametrize("kind, uses, asked", [
    ("audio", "高い音: S(audio)[:, 0:1]", True), ("audio", None, False),
    ("image", "戻した画像: G(image)", False)
])
def test_script_asks_rates(
    tmp_path: Path, kind: str, uses: Optional[str], asked: bool
) -> None:
    """
    周波数を調べるコードを書くのは, 音のデータを使い, 学習の後に使う値がある課題
    だけ
    """
    source, texts = (
        (write_sounds(tmp_path / "data"), UNMIX) if kind == "audio"
        else (write_pictures(tmp_path / "data", ("blur", "sharp")), RESTORE)
    )
    problem = written(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies")
    ), texts)
    if uses:
        problem = answer(problem, f"{PART}.compose.uses", uses)
    make_project(problem, tmp_path / "project", accept_errors=True)
    script = (tmp_path / "project/train.py").read_text("utf-8")
    assert ("def sample_rates(" in script) == asked
    assert ("sample_rates=rates" in script) == asked
    assert max(map(len, script.splitlines())) <= 79


def test_limits_match_found() -> None:
    """
    音として聞ける値の決まりは, ML-Found と同じ
    """
    uses = pytest.importorskip("ml_found.compose.uses")
    sounds = pytest.importorskip("ml_found.compose.sounds")
    assert (LEAST_RATE, MOST_RATE) == (uses.LEAST_RATE, uses.MOST_RATE)
    assert (LEAST_SAMPLES, MOST_CHANNELS) == (
        sounds.LEAST_SAMPLES, sounds.MOST_CHANNELS
    )
