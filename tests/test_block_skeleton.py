"""
つないだ部品から学習のコードを書き出し, 最後まで動くかを確かめるテスト
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from typing import Any
import unicodedata
import wave

import numpy as np
import pandas as pd
import pytest
import yaml

from test_blocks import given, written

from ml_quest import (
    check, default_name, load_problem, make_project, model_contract,
    new_problem, next_steps, skeleton_type, with_reduction
)

# 書き出す前の確認でデータを読むので, ML-EDA の無い環境では全て飛ばす
pytest.importorskip("ml_eda")

# 部品のコードが読み込む, ML-Inference の名前
NAMES = ("extract_features", "split_clusters", "compare_sets",
         "make_feature_group")

# 離れているかを比べる確かめ方の文
CHECK = "送風機の音とポンプの音が離れた所に並ぶ"


def record_table(folder: Path) -> pd.DataFrame:
    """
    機械の音のファイルと, 録音ごとの情報の表を作る関数

    Parameters
    ----------
    folder: Path
        作るフォルダ

    Returns
    ----------
    frame: pd.DataFrame
        書いた表 (2 つの機械の録音が 6 件ずつと, ほかの 2 件)
    """
    (folder / "audio").mkdir(parents=True)
    rows = []
    machines = ["送風機"] * 6 + ["ポンプ"] * 6 + ["ほか"] * 2
    for index, machine in enumerate(machines):
        name = f"{index:02d}.wav"
        (folder / "audio" / name).write_bytes(b"")
        rows.append({"path": name, "title": f"録音 {index}",
                     "machine": machine, "year": "2024",
                     "session": f"{machine} {index // 3}"})
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "records.csv", index=False)

    return frame


def sounds(folder: Path, text: str = CHECK) -> dict:
    """
    機械の音をグループに分ける問題を作る関数

    Parameters
    ----------
    folder: Path
        データのフォルダ (無ければ作る)
    text: str = CHECK
        確かめ方の文

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if not folder.exists():
        record_table(folder)
    problem = given(with_reduction(new_problem("機械の音"), written(
        ["表現学習", "クラスタリング"], text)), folder)

    return problem


def config_of(project: Path) -> dict:
    """
    書き出した config を読む関数

    Parameters
    ----------
    project: Path
        プロジェクトのフォルダ

    Returns
    ----------
    config: dict
        config
    """
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8"))

    return config


def load_script(project: Path) -> dict:
    """
    書き出した train.py を, 実行せずに読む関数

    Parameters
    ----------
    project: Path
        プロジェクトのフォルダ

    Returns
    ----------
    names: dict
        train.py の名前 (段階のライブラリが無ければテストを飛ばす)
    """
    found = pytest.importorskip("ml_found")
    inference = pytest.importorskip("ml_inference")
    for library, name in [(found, "track_run"),
                          *((inference, name) for name in NAMES)]:
        if not hasattr(library, name):
            pytest.skip(f"{library.__name__} に {name} が無い")

    # dataclass が読み込んだ場所を探すので, モジュールとして登録
    spec = importlib.util.spec_from_file_location(
        "block_train", project / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["block_train"] = module
    spec.loader.exec_module(module)
    names = vars(module)

    return names


def save_model(folder: Path) -> Path:
    """
    音の高さで特徴が変わる, 重みが乱数の小さな音のモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存するフォルダ

    Returns
    ----------
    folder: Path
        保存したフォルダ
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    transformers.HubertModel(transformers.HubertConfig(
        hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, conv_dim=(16, 16), conv_stride=(5, 4),
        conv_kernel=(10, 8), num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2
    )).save_pretrained(folder)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=16000, do_normalize=False
    ).save_pretrained(folder)

    return folder


def write_sound(path: Path, pitch: float) -> None:
    """
    0.5 秒の音のファイルを書く関数

    Parameters
    ----------
    path: Path
        書く場所
    pitch: float
        音の高さ (Hz)

    Returns
    ----------
    None
    """
    values = [int(12000 * math.sin(2 * math.pi * pitch * step / 16000))
              for step in range(8000)]
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(struct.pack(f"<{len(values)}h", *values))


def test_blocks_become_project(tmp_path) -> None:
    """
    つないだ部品だけを動かす学習のコード, config, README を書き出し, データはコピ
    ーしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    problem, project = sounds(tmp_path / "sounds"), tmp_path / "project"
    assert skeleton_type(problem) == "blocks"
    assert default_name(problem) == "audio_group"
    assert model_contract(problem) is None
    assert [step["stage"] for step in next_steps(problem)] == [
        "train", "infer"]
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert ("BLOCKS = (take_features, make_groups, measure_sets, "
            "show_examples,)") in script
    config = config_of(project)
    assert config["requires"] == ["eda", "inference", "huggingface"]
    assert config["experiment"] == {"name": "audio_group", "seed": 0}
    assert config["data"] == {
        "dataset": str(tmp_path / "sounds"), "table": "records.csv",
        "file_column": "path", "features": "outputs/features.npz",
        "trial": 40}
    assert config["blocks"]["public_features"] == {
        "model": "facebook/hubert-base-ls960", "layer": None, "seconds": 30,
        "batch_size": 8}
    assert config["blocks"]["compare_sets"] == {
        "column": "machine", "first": "送風機", "second": "ポンプ",
        "together": "session", "near": 10, "wanted": 0.8}

    # データは元の場所のまま読むこと
    assert not (project / "data").exists()
    assert load_problem(project / "problem.yaml")["data"]["source"] == str(
        tmp_path / "sounds")
    readme = (project / "README.md").read_text(encoding="utf-8")
    for told in ("## 帰着した形", "## つないだ部品", "`python train.py`",
                 "「送風機」の 6 件", "データはコピーせず"):
        assert told in readme, told


def test_only_chained_blocks_are_written(tmp_path) -> None:
    """
    組を読み取れない問題では, 組を比べるコードを書き出さず, 件ごとの情報の表は残す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    problem = sounds(tmp_path / "sounds", text="聴いて確かめる")
    make_project(problem, tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert "BLOCKS = (take_features, make_groups, show_examples,)" in script
    assert "compare_sets" not in script and "VERDICTS" not in script
    readme = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    assert "分け直しても同じグループになるかで測る" in readme
    assert "2 組" not in readme
    config = config_of(tmp_path / "project")
    assert "compare_sets" not in config["blocks"]
    assert config["data"]["table"] == "records.csv"


def test_long_or_odd_words_stay_in_place(tmp_path) -> None:
    """
    問題の名前や組の名前に, コードや設定の書き方に見える文字があっても, 書いた文字の
    まま残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    config_library = pytest.importorskip("omegaconf")
    folder = tmp_path / "${sounds}"
    frame = record_table(folder)
    odd = '送風"$機 ${name}: #1'
    frame["machine"] = [odd] * 6 + ["ポンプ"] * 8
    frame.to_csv(folder / "records.csv", index=False)
    problem = {**sounds(folder, text="聴いて確かめる"),
               "name": '音"""\n${x} \\ $name', "blocks": {"compare_sets": {
                   "column": "machine", "first": odd,
                   "second": "ポンプ"}}}
    make_project(problem, tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    names: dict[str, Any] = {}
    exec("\n".join(line for line in script.splitlines()
                   if line.startswith("PROBLEM_NAME")), names)
    assert names["PROBLEM_NAME"] == problem["name"]
    config = config_library.OmegaConf.load(
        tmp_path / "project/configs/default/train.yaml")
    assert config.blocks.compare_sets.first == odd
    assert config.data.dataset == str(folder)


@pytest.mark.parametrize("kind", ["text", "image"])
def test_other_kinds_are_written(kind, tmp_path) -> None:
    """
    表の中の文と, 画像のデータでも書き出せることを確かめる関数

    Parameters
    ----------
    kind: str
        データの種類
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("もの"), written(
        ["クラスタリング"], "見て確かめる"))
    if kind == "text":
        place = tmp_path / "voices.csv"
        pd.DataFrame({"文": ["良い", "悪い"], "店": ["駅前店", "本店"]}).to_csv(
            place, index=False)
        problem = given(problem, place, "csv", {"text_column": "文"})
    else:
        place = tmp_path / "photos"
        place.mkdir()
        (place / "0.png").write_bytes(b"")
        problem = given(problem, place, "image_folder")
    assert check(problem) == []
    make_project(problem, tmp_path / "project")
    config = config_of(tmp_path / "project")
    assert config["experiment"]["name"] == f"{kind}_group"
    assert config["data"]["dataset"] == str(place)
    assert config["data"]["table"] is None
    assert config["blocks"]["public_features"]["seconds"] is None


def test_table_follows_files(tmp_path) -> None:
    """
    件ごとの情報の表を, 行の順や場所の書き方が違っても, 読んだファイルの順に並べる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを作るフォルダ

    Returns
    ----------
    None
    """
    folder = tmp_path / "sounds"
    problem = sounds(folder, text="聴いて確かめる")
    make_project(problem, tmp_path / "project")
    names = load_script(tmp_path / "project")
    sound = folder / "audio"
    (sound / "00.wav").rename(sound / unicodedata.normalize("NFD", "が.wav"))
    frame = pd.DataFrame({
        "path": [unicodedata.normalize("NFC", "が.wav"), "audio/03.wav",
                 str(sound / "01.wav"), "無い.wav", "", "01.wav"],
        "number": ["007", "010", "2", "4", "5", "6"],
        "year": ["1994", " 1995 ", "", "3", "4", "5"],
    }).iloc[::-1]
    frame.to_csv(folder / "records.csv", index=False, encoding="cp932")
    data = pytest.importorskip("ml_eda").load_data(folder)
    config = pytest.importorskip("omegaconf").OmegaConf.load(
        tmp_path / "project/configs/default/train.yaml")
    table = names["item_table"](config, data)
    places = [Path(name).name for name in data.frame[data.roles["path"]]]
    found = dict(zip(places, table.to_dict("records")))
    assert list(table.columns) == ["number", "year"]
    assert len(table) == len(places) == 14
    assert found["03.wav"] == {"number": "010", "year": "1995"}
    assert found["02.wav"] == {"number": "", "year": ""}
    assert next(row["number"] for name, row in found.items()
                if unicodedata.normalize("NFC", name) == "が.wav") == "007"

    # 同じファイルの行が 2 つあれば初めの行. 0 で始まる番号は数にしないこと
    assert found["01.wav"]["number"] == "6"
    numbers = names["numbered"](table)
    assert sorted(numbers["year"].dropna()) == [5, 1994, 1995]
    assert "007" in numbers["number"].tolist()
    assert names["numbered"](None) is None


def sound_project(root: Path, **changes: Any) -> Path:
    """
    音のファイル 84 個と手元の小さなモデルで, 動かせるプロジェクトを作る関数

    Parameters
    ----------
    root: Path
        作るフォルダ
    **changes: Any
        部品の設定に足すもの

    Returns
    ----------
    project: Path
        プロジェクトのフォルダ
    """
    folder = root / "sounds"
    (folder / "audio").mkdir(parents=True)
    rows = []
    for number in range(84):
        low = number % 2 == 0
        name = f"{number:02d}.wav"
        write_sound(folder / "audio" / name,
                    (200 if low else 3000) + 3 * number)
        side = "低い声" if low else "高い声"
        rows.append({"path": name, "title": f"録音 {number}", "year": 1990 + low,
                     "speaker": side if number < 48 else "ほか",
                     "session": f"{side} {number // 6}"})
    (folder / "audio/broken.wav").write_bytes(b"RIFF broken")
    pd.DataFrame(rows).to_csv(folder / "records.csv", index=False)
    problem = given(with_reduction(new_problem("声"), written(
        ["表現学習", "クラスタリング"], "低い声と高い声の録音が離れた所に並ぶ"
    )), folder)
    problem["blocks"] = {
        "public_features": {"model": str(save_model(root / "model"))},
        "split_clusters": {"min_count": 2, "max_count": 3}, **changes
    }
    assert check(problem) == []
    make_project(problem, root / "project")

    return root / "project"


def run_project(project: Path, *extra: str) -> tuple[Path, str]:
    """
    書き出した学習を別のプロセスで動かし, 実験のフォルダを返す関数

    Parameters
    ----------
    project: Path
        プロジェクトのフォルダ
    *extra: str
        config の差分

    Returns
    ----------
    run: tuple[Path, str]
        実験のフォルダと, train.log の中身
    """
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu", "data.trial=4",
         *extra], cwd=project, capture_output=True, text=True, timeout=300,
        env={**os.environ, "HF_HUB_OFFLINE": "1"}
    )
    assert done.returncode == 0, done.stdout + done.stderr
    folder = Path(done.stdout.rsplit("保存先: ", 1)[1].strip())
    run = folder, (folder / "train.log").read_text(encoding="utf-8")

    return run


def evaluation(run: Path, name: str) -> dict:
    """
    実験の評価を読む関数

    Parameters
    ----------
    run: Path
        実験のフォルダ
    name: str
        評価の名前

    Returns
    ----------
    found: dict
        評価
    """
    path = run / "evaluations" / f"{name}.json"
    found = json.loads(path.read_text(encoding="utf-8"))

    return found


def test_project_runs_to_the_end(tmp_path) -> None:
    """
    少ない件数で試した後に全ての件に進み, 評価と推論パッケージを残すことと, 2 回目は
    取り出した特徴を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    project = sound_project(tmp_path)
    load_script(project)
    run, told = run_project(project)
    assert "最後まで動くかを試します" in told
    assert "最後まで動いたので、85 件の全てに進みます" in told
    # 進み具合は, 試した件を含めない
    counts = re.findall(r"(\d+) / (\d+) 件を終えました", told)
    assert counts[-1] == ("85", "85")
    assert {total for _, total in counts} == {"85"}
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed"

    # 組ごとの行と, 両方を合わせた判定
    sets = evaluation(run, "group_sets")["rows"]
    assert [row["set"] for row in sets] == ["低い声", "高い声", "全体"]
    assert [row["rows"] for row in sets] == [24, 24, 48]
    assert sets[2]["verdict"] == "離れている" and sets[2]["wanted"] == 0.8
    assert [row["verdict"] for row in sets[:2]] == [None, None]
    assert [row["count"] for row in
            evaluation(run, "group_counts")["rows"]] == [2, 3]
    summary = evaluation(run, "group_summary")["rows"]
    assert sum(row["rows"] for row in summary[:-1]) == 84
    examples = evaluation(run, "group_examples")["rows"]
    assert {"group", "rank", "item", "title", "distance"} <= set(examples[0])
    assert (run / "inference").is_dir() and (run / "problem.yaml").exists()
    assert not (run / "evaluations/failed_evaluations.json").exists()

    # 2 倍に書き換えた特徴がそのまま残るので, もう一度モデルに通していないこと
    place = project / "outputs/features.npz"
    with np.load(place) as saved:
        kept = {name: saved[name] for name in saved.files}
    np.savez(place, **{**kept, "values": kept["values"] * 2})
    again, _ = run_project(project, "blocks.split_clusters.min_count=3")
    with np.load(place) as saved:
        np.testing.assert_array_equal(saved["values"], kept["values"] * 2)
    assert [row["count"] for row in
            evaluation(again, "group_counts")["rows"]] == [3]


def test_uncomparable_sets_are_recorded(tmp_path) -> None:
    """
    組を比べられないときも, グループ分けの結果を残し, 理由と次にすることを残すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    project = sound_project(tmp_path)
    load_script(project)
    run, told = run_project(project, "blocks.compare_sets.first=無い声")
    assert "「無い声」と「高い声」を比べられませんでした" in told
    failed = evaluation(run, "failed_evaluations")["rows"]
    assert failed[0]["name"] == "挙げた 2 組の比較" and failed[0]["reason"]
    assert not (run / "evaluations/group_sets.json").exists()
    assert (run / "evaluations/group_examples.json").exists()
    assert (run / "inference").is_dir()

    # 表に無い列の名前を書いた場合と, グループの数を決めた場合
    run, _ = run_project(project, "blocks.compare_sets.column=speakers",
                         "blocks.split_clusters.max_count=2")
    failed = evaluation(run, "failed_evaluations")["rows"]
    assert "「speakers」の列がありません" in failed[0]["reason"]
    told = evaluation(run, "group_counts")["description"]
    assert "config で 2 に決めています" in told
