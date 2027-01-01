"""
出力が時間の区間の課題 (音声の中の, いつからいつまで何が起きたか) を,
型 assembly で書き出して学習するテスト

小さな Wav2Vec2Model と feature extractor を手元に保存し (ネットワークを
使わない), 合成の音声と区間の表でデータセットを書き出して, 学習済みの本体の
後ろに刻みごとの正規化と頭を置いた定義を 2 エポック学習する. 判定の表,
推論パッケージの出力の設定, 推論パッケージで予測した区間が学習の
スクリプトの予測と同じになることまでを見る
"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest
import yaml

import ml_quest
from ml_quest import (
    answer, apply_recipe, attach_data, check_model_contract, example_problem,
    handoff, is_segments_target, is_text_target, make_project,
    model_contract, project_error, recipe_from, record_project, skeleton_type
)
from ml_quest.assembly_parts import ASSEMBLY_OUTPUTS
from ml_quest.evaluation_names import EVALUATION_COLUMN_NAMES
from ml_quest.verdict_files import read_verdict

# 学習の呼び方と組み立ての読み方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import load_script  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 学習に要るライブラリ
TRAINING = ("torch", "transformers", "ml_eda", "ml_found", "ml_inference",
            "ml_modelcontrol")

# 合成の音声の件数, 1 件の秒, 標本の数の割合と, そろえる秒 (音声より
# 短くし, そろえた秒より後ろにかかる区間を作る)
CLIPS = 24
LENGTH = 1.2
RATE = 16000
SECONDS = 1.0

# 合成の音声の区間 (件の番号の余りごと. 低い音と高い音で, 重なる件と
# 区間の無い件と, そろえた秒より後ろにかかる件もある)
PATTERNS = [
    [("high", 0.2, 0.6)],
    [("low", 0.4, 0.9)],
    [("high", 0.1, 0.5), ("low", 0.3, 0.8)],
    [],
    [("low", 0.7, 1.1)],
]

# 区間のラベルごとの音の高さ (Hz)
TONES = {"low": 300, "high": 1200}


def write_segments(root: Path) -> Path:
    """
    低い音と高い音を区間に鳴らした音声と, 区間の表のフォルダを書く関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    folder: Path
        16 kHz の WAV と segments.csv (file_name, start, end, label) の
        フォルダ
    """
    np = pytest.importorskip("numpy")
    folder = root / "sounds"
    folder.mkdir(parents=True)
    times = np.arange(int(RATE * LENGTH)) / RATE
    lines = ["file_name,start,end,label"]
    for number in range(CLIPS):
        values = np.zeros_like(times)
        for label, start, end in PATTERNS[number % len(PATTERNS)]:
            inside = (times >= start) & (times < end)
            values += inside * 0.4 * np.sin(2 * np.pi * TONES[label] * times)
            lines.append(f"{number}.wav,{start},{end},{label}")
        with wave.open(str(folder / f"{number}.wav"), "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(RATE)
            sound.writeframes(
                np.round(values * 32767).astype("<i2").tobytes()
            )
    (folder / "segments.csv").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")

    return folder


def segments_problem(root: Path, method: str = "partial") -> dict:
    """
    音声の時間の区間を出す問題の設定を作り, 音声のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    method: str = "partial"
        作り方

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (正解の種類と出力の形は時間の区間, 指標は
        segment_error)
    """
    eda = pytest.importorskip("ml_eda")
    folder = write_segments(root)
    columns = [str(name) for name in eda.load_data(folder).frame.columns]
    problem = example_problem("解約の引き止め")
    for key, value in [
        ("information.columns", columns),
        (f"{PART}.target.kind", "segments"), (f"{PART}.output", "segments"),
        (f"{PART}.target.column", "segments"),
        ("information.known",
         [name for name in columns if name != "segments"]),
        ("information.forbidden", []), (f"{PART}.method", method),
        (f"{PART}.evaluation.metric", "segment_error"),
    ]:
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(folder), copy_to=str(root / "copies"))

    return problem


def fake_dataset(root: Path, splits: dict) -> SimpleNamespace:
    """
    分割の表の区間の列だけを持つ, 部品の関数を確かめる仮のデータセットを
    作る関数

    Parameters
    ----------
    root: Path
        書き出した場所の代わり
    splits: dict
        分割の名前から, 件ごとの区間 ((start, end, label) の並び) の並び

    Returns
    ----------
    dataset: SimpleNamespace
        path, frames (分割ごとの列 segments の表), target を持つもの
    """
    pandas = pytest.importorskip("pandas")
    frames = {
        split: pandas.DataFrame({"segments": [
            json.dumps([{"start": start, "end": end, "label": label}
                        for start, end, label in item])
            for item in items
        ]})
        for split, items in splits.items()
    }
    dataset = SimpleNamespace(path=root, frames=frames, target="segments")

    return dataset


def save_tiny_wav2vec2(root: Path, transformers: object) -> Path:
    """
    小さな Wav2Vec2Model と feature extractor を保存する関数 (学習済みの重みの
    代わり)

    Parameters
    ----------
    root: Path
        保存する場所
    transformers: object
        transformers のモジュール

    Returns
    ----------
    path: Path
        保存したディレクトリ (モデルの名前に使う)
    """
    # 隠れ層 16 の 1 層. 前段の畳み込みは 4 層で標本を 320 分の 1 に縮める
    # (wav2vec2-base と同じ 1 刻みが 0.02 秒ほど)
    path = root / "tiny-wav2vec2"
    module: object = transformers
    config = module.Wav2Vec2Config(  # type: ignore
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, conv_dim=(16, 16, 16, 16),
        conv_stride=(5, 4, 4, 4), conv_kernel=(10, 4, 4, 4),
        num_feat_extract_layers=4, num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2
    )
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    module.Wav2Vec2Model(config).save_pretrained(path)  # type: ignore
    module.Wav2Vec2FeatureExtractor(  # type: ignore
        feature_size=1, sampling_rate=RATE, return_attention_mask=False
    ).save_pretrained(path)

    return path


def test_segments_target_is_public() -> None:
    """
    正解が時間の区間の問題かの見分けを, 文の見分けと同じくパッケージから
    読めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 他の段階が同じ決まりを書き写さずに使えるよう, 公開の名前に置く
    assert "is_segments_target" in ml_quest.__all__
    problem = example_problem("解約の引き止め")
    assert not is_segments_target(problem)
    segments = answer(problem, f"{PART}.target.kind", "segments")
    assert is_segments_target(segments)
    assert not is_text_target(segments)

    # 予測でない役割では区間の問題と見ない
    generate = answer(segments, f"{PART}.role", "generate")
    assert not is_segments_target(generate)


def test_segments_problem_is_assembly(tmp_path: Path) -> None:
    """
    音声の時間の区間を出す問題が型 assembly になり, 受け渡し, テンプレートの約束,
    レシピの下書き, 書き出したファイルが部品の組に合うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 型と受け渡し (部品の組, 勧める例, 監視は loss)
    problem = segments_problem(tmp_path)
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    stages = handoff(problem)
    assert stages["assembly"] == {"output_part": "segments",
                                  "method_part": "based",
                                  "shape": "sequence", "width": "classes"}
    assert stages["model"]["example"] == "pretrained_audio_segments"
    assert stages["training"]["metric"] == "segment_error"
    assert stages["training"]["monitor"] == "valid/loss"
    assert stages["data"]["target"] == "segments"

    # テンプレートの約束 (音声の入力 1 つと, 刻みごとのクラスの logits. 戻し方と
    # 手順は無く, 入力にそろう)
    contract = model_contract(problem)
    assert contract is not None
    assert (contract["frame"], contract["form"], contract["procedure"],
            contract["decoding"]) == ("items", "segments", None, None)
    assert [item["name"] for item in contract["inputs"]] == [None]
    assert len(contract["outputs"]) == 1
    assert contract["outputs"][0]["aligned"] is True
    assert contract["outputs"][0]["label"] == "クラス数"
    spec = {"inputs": {"input_values": {"shape": [2, 16000]}},
            "outputs": {"logits": "head"}}
    assert check_model_contract(problem, spec) == []

    # レシピの下書き (区間を刻みにする手順と, 学習済みのモデルの特徴の抽出で
    # 長さをそろえる前処理)
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["task"] == "none" and recipe["target"] == "segments"
    assert recipe["target_steps"] == [{"op": "segment_frames"}]
    assert recipe["item_steps"][-1] == {
        "op": "pretrained_feature_extractor",
        "model": "facebook/wav2vec2-base", "seconds": 10,
    }
    assert any("10 秒" in note for note in start["notes"])

    # レシピの反映 (区間の手順の無いレシピは注意, タスクを決めたレシピは
    # 直すところ)
    applied = apply_recipe(problem, recipe)
    assert applied["conflicts"] == []
    broken = {**recipe, "task": "classification", "target_steps": []}
    levels = {item["level"] for item in apply_recipe(
        problem, broken
    )["conflicts"]}
    assert levels == {"error", "warning"}

    # 一から学ぶなら, 例が無く, 波形の長さを先頭からそろえる
    scratch = answer(problem, f"{PART}.method", "scratch")
    assert handoff(scratch)["model"]["example"] is None
    assert recipe_from(scratch)["recipe"]["item_steps"][-1] == {
        "op": "fix_length", "seconds": 10, "align": "start",
    }

    # 書き出したファイル (config に区間に戻す設定, README に例と手順)
    project = tmp_path / "project"
    make_project(problem, project)
    written = (project / "configs/default/train.yaml").read_text(
        encoding="utf-8"
    )
    config = yaml.safe_load(written)
    assert config["output"] == {"threshold": None, "min_seconds": None}
    assert "区間に戻して数えるので, 学習では loss で選ぶ" in written
    assert config["trainer"]["monitor"] == "valid/loss"
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "出力の部品「時間の区間」(`segments`)" in readme
    assert "`pretrained_audio_segments`" in readme
    assert "`segment_frames`" in readme
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'OUTPUT_PART = "segments"' in script
    assert 'TRIVIAL_METRIC = "segment_error"' in script
    assert "HEAD_RIVAL = True" in script
    head = answer(problem, f"{PART}.method", "head")
    make_project(head, tmp_path / "head")
    assert "HEAD_RIVAL = False" in (tmp_path / "head/train.py").read_text(
        encoding="utf-8"
    )
    assert script.count("def count_target(") == 1
    compile(script, "train.py", "exec")

    # 部品が受けるのは音声の入力と予測する役割だけ. 生成する役割に変えると,
    # 出力の形と正解の種類と指標が合わないと伝える
    assert ASSEMBLY_OUTPUTS["時間の区間"]["inputs"] == ("audio",)
    generate = answer(problem, f"{PART}.role", "generate")
    message = project_error(generate)
    assert message is not None
    assert "「時間の区間 (いつからいつまで何が起きたか)」は役割" in message


def test_segments_script_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き出したスクリプトの, 正解の刻みの読み方, 正解の刻みをモデルの刻みに
    合わせる関数, 数える正解, 学習しない相手, 1 バッチの確認を, 学習を
    動かさずに確かめる関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    make_project(segments_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "segments_train")

    # クラス, 正解の刻みの秒, そろえた秒は ML-EDA の model_inputs から読む.
    # 区間の正解の手順が無いデータセットと, 刻みを返さない古い ML-EDA は
    # 直し方の文で止める
    one = [[(0.0, 0.5, "high")]]
    fake = fake_dataset(tmp_path, {"train": one, "valid": one,
                                   "test": one})
    y = torch.tensor([[[1, 0], [1, 0], [0, 0]]], dtype=torch.uint8)
    found = {"target_kind": "segments", "classes": ["high", "low"],
             "target_segments": {"step": 0.25, "seconds": 0.75,
                                 "frames": 3}}
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: {**found, "target_kind": None})
    with pytest.raises(ValueError, match="segment_frames"):
        script.target_state(fake, y, 2)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: {**found, "target_segments": None})
    with pytest.raises(ValueError, match="ML-EDA を新しいバージョン"):
        script.target_state(fake, y, 2)

    # 学習用で high だけが半分以上の刻みで立つので, 学習しない相手は音声の
    # 全体を high の区間にする
    monkeypatch.setattr(script, "model_inputs", lambda path: found)
    state = script.target_state(fake, y, 2)
    assert (state["classes"], state["seconds"], state["source_step"]) == (
        ["high", "low"], 0.75, 0.25
    )
    assert state["answer"] == [{"start": 0.0, "end": 0.75, "label": "high"}]
    assert state["empty"] == []

    # 2 つのクラスが半分以上の刻みで立てば, 両方の区間を出す (区間は重なって
    # よい). どちらも立たなければ区間を出さない
    both = torch.tensor([[[1, 1], [1, 1], [0, 0]]], dtype=torch.uint8)
    state = script.target_state(fake, both, 2)
    assert state["answer_labels"] == ["high", "low"]
    assert [item["label"] for item in state["answer"]] == ["high", "low"]
    rivals = script.rivals(state)
    assert rivals[0]["name"] == (
        "常に音声の全体を「high」と「low」の区間にするモデル"
    )
    assert rivals[0]["answer"] == "high、low"
    state = script.target_state(fake, torch.zeros_like(both), 2)
    assert state["answer"] == []
    rivals = script.rivals(state)
    assert rivals[0]["name"] == "常に区間を出さないモデル"
    assert rivals[0]["answer"] is None

    # 判定に使う分割 (テスト用) にそろえた秒までの区間が無ければ, 分け方と
    # そろえる秒の直し方を書いて止める (後ろにしか区間が無い場合も)
    late = [[(0.8, 1.0, "high")], []]
    stopped = fake_dataset(tmp_path, {"train": one, "valid": one,
                                      "test": late})
    with pytest.raises(ValueError, match="判定に使うテスト用の分割") as error:
        script.target_state(stopped, y, 2)
    assert "分け方" in str(error.value) and "そろえる秒" in str(error.value)

    # テスト用が無ければ検証用で判定する. 判定に使わない分割に区間が無けれ
    # ば止めずに覚えておき, 1 バッチの確認で注意にする
    no_test = fake_dataset(tmp_path, {"train": one, "valid": late})
    with pytest.raises(ValueError, match="判定に使う検証用の分割"):
        script.target_state(no_test, y, 2)
    quiet = fake_dataset(tmp_path, {"train": one, "valid": late,
                                    "test": one})
    state = script.target_state(quiet, y, 2)
    assert state["empty"] == ["valid"]
    _, checked = script.check_output(torch.zeros(1, 30, 2), None, None, {},
                                     state)
    assert checked["note"].endswith(
        ". 検証用の分割に, 音声をそろえた 0.75 秒までの正解の区間が 1 秒"
        "もありません. この分割の区間の誤り率は出しません"
    )

    # 同じ刻みなら正解のまま. 刻みが 2 倍の細かさなら, モデルの 1 刻みは
    # 正解の刻みの半分で, 立つ刻みの中なら 1
    state = {"seconds": 1.0, "source_step": 0.25}
    y = torch.tensor([[[1], [0], [0], [1]]], dtype=torch.uint8)
    assert script.model_frames(y, 4, state)[0, :, 0].tolist() == [
        1, 0, 0, 1
    ]
    assert script.model_frames(y, 8, state)[0, :, 0].tolist() == [
        1, 1, 0, 0, 0, 0, 1, 1
    ]

    # 粗い刻みでは, モデルの刻みの半分以上が立つ正解の刻みに入れば 1
    # (モデルの 1 刻みは正解の 2 刻みで, 片方だけ立てば半分で 1)
    y = torch.tensor([[[1], [0], [0], [1]]], dtype=torch.uint8)
    coarse = {"seconds": 1.0, "source_step": 0.25}
    assert script.model_frames(y, 2, coarse)[0, :, 0].tolist() == [1, 1]
    y = torch.tensor([[[1], [1], [0], [1]]], dtype=torch.uint8)
    assert script.model_frames(y, 2, coarse)[0, :, 0].tolist() == [1, 1]
    y = torch.tensor([[[0], [1], [0], [0]]], dtype=torch.uint8)
    assert script.model_frames(y, 2, coarse)[0, :, 0].tolist() == [1, 0]
    y = torch.tensor([[[0], [0], [0], [1]]], dtype=torch.uint8)
    assert script.model_frames(y, 2, coarse)[0, :, 0].tolist() == [0, 1]

    # 刻みが割り切れなくても, 重なる秒で決める (0.3 秒の刻みの 2 つ目は
    # 0.3〜0.6 秒で, 0.2 秒の刻みの 0.2〜0.4 秒と 0.1 秒重なる. 4 つ目は
    # そろえた 1 秒で切れる 0.9〜1.0 秒で, 0.8〜1.0 秒と半分重なる)
    odd = {"seconds": 1.0, "source_step": 0.3}
    y = torch.tensor([[[0], [1], [0], [0]]], dtype=torch.uint8)
    assert script.model_frames(y, 5, odd)[0, :, 0].tolist() == [
        0, 1, 1, 0, 0
    ]
    y = torch.tensor([[[0], [0], [0], [1]]], dtype=torch.uint8)
    assert script.model_frames(y, 5, odd)[0, :, 0].tolist() == [
        0, 0, 0, 0, 1
    ]
    assert script.model_frames(y, 4, odd)[0, :, 0].tolist() == [0, 0, 0, 0]

    # loss は正解に合う logits ほど小さい
    y = torch.tensor([[[1, 0], [0, 1]]], dtype=torch.uint8)
    pair = {"seconds": 1.0, "source_step": 0.5}
    good = torch.tensor([[[5.0, -5.0], [-5.0, 5.0]]])
    small = script.batch_values(good, (y,), pair)["loss"]
    large = script.batch_values(-good, (y,), pair)["loss"]
    assert float(small) < float(large)

    # 1 バッチの確認: 形が合わなければ直し方の文, 合えば 1 刻みの秒と既定の
    # 境目と除く秒. config の境目が範囲の外なら止める
    state = {"width": 2, "classes": ["high", "low"], "seconds": 1.0,
             "outside": {"train": 2, "valid": 0}, "empty": []}
    problem, found = script.check_output(torch.zeros(2, 50, 3), None, None,
                                         {}, state)
    assert "クラスの数 2" in problem and found == {}
    problem, found = script.check_output(torch.zeros(2, 50, 2), None, None,
                                         {}, state)
    assert problem is None
    assert found["step"] == pytest.approx(0.02)
    assert (found["threshold"], found["min_seconds"]) == (0.5, 0.1)
    assert found["note"].startswith("音声をそろえた 1 秒より後ろにかかる"
                                    "区間が学習用に 2 個あります")
    assert "後ろの区間は出ません" in found["note"]
    problem, _ = script.check_output(
        torch.zeros(2, 50, 2), None, None,
        {"output": {"threshold": 1.5, "min_seconds": None}}, state
    )
    assert "config の output.threshold" in problem

    # 学習しない相手: クラスが 1 つなら, 音声の全体をそのクラスにする
    rivals = script.rivals({
        "answer_labels": ["low"],
        "answer": [{"start": 0.0, "end": 1.0, "label": "low"}],
    })
    assert rivals[0]["name"] == "常に音声の全体を「low」の区間にするモデル"

    # 重なりの行列は刻みの数と機器ごとに 1 度だけ作って使い回す
    script.FRAME_WEIGHTS.clear()
    y = torch.tensor([[[1], [0], [0], [1]]], dtype=torch.uint8)
    first = script.model_frames(y, 8, coarse)
    second = script.model_frames(y, 8, coarse)
    assert len(script.FRAME_WEIGHTS) == 1
    assert torch.equal(first, second)
    script.model_frames(y, 2, coarse)
    assert len(script.FRAME_WEIGHTS) == 2

    # 数えるのは区間の秒 (正解に無い秒と見逃した秒の和を正解の秒で割る)
    errors, totals = script.item_values(
        [[{"start": 0.0, "end": 0.5, "label": "low"}]],
        [[{"start": 0.25, "end": 0.75, "label": "low"}]],
        "segment_error", {}
    )
    assert errors.tolist() == [[0.5]] and totals.tolist() == [[0.5]]
    with pytest.raises(ValueError, match="正解の区間が 1 つも無い"):
        script.metric_value(errors, totals * 0, "segment_error")


def test_segments_count_target(tmp_path: Path) -> None:
    """
    判定とテスト用の評価で数える正解の区間を, 0 秒からそろえた秒までで切り,
    そろえた秒より後ろだけの区間を除くことを確かめる関数 (ライブラリが無け
    れば飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    make_project(segments_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "segments_count")

    # 1 件目は後ろにかかる区間を 1 秒で切り, 2 件目は後ろだけの区間 (ちょうど
    # 1 秒から始まる区間も) を除く. 区間の無い件は空のまま
    dataset = fake_dataset(tmp_path, {"test": [
        [(0.2, 0.6, "high"), (0.7, 1.3, "low")],
        [(1.0, 1.4, "low"), (1.1, 1.2, "high")],
        [],
        [(0.0, 1.0, "low")],
    ]})
    target = script.count_target(dataset, "test", {"seconds": 1.0})
    assert target == [
        [{"start": 0.2, "end": 0.6, "label": "high"},
         {"start": 0.7, "end": 1.0, "label": "low"}],
        [],
        [],
        [{"start": 0.0, "end": 1.0, "label": "low"}],
    ]


def test_segments_before_rival_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    微調整の前の学習済みのモデルを相手にするかを, 区間のラベル (出力の部品の
    state のクラス) と学習済みのモデルの id2label で決めることを確かめる関数
    (ライブラリが無ければ飛ばす)

    頭を作り直さない hf.AutoModelForAudioFrameClassification の重みで,
    ラベルの違うモデルを相手に入れないため

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    make_project(segments_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "segments_rival")

    # 全てのパラメータが学習済みの重みを読むノードの中で, 作り直した層も無い
    # モデル. データセットのクラスは空 (区間のラベルは state にだけある)
    model = torch.nn.Module()
    model.nodes = torch.nn.ModuleDict({"backbone": torch.nn.Linear(2, 2)})
    monkeypatch.setattr(script, "load_spec", lambda spec: {"nodes": {}})
    monkeypatch.setattr(script, "rebuilt_counts", lambda *args: [])
    data = SimpleNamespace(info={})
    state = {"classes": ["high", "low"]}

    # ラベルが区間のラベルと違えば相手にせず, 同じ順で同じなら相手にする
    monkeypatch.setattr(script, "model_labels",
                        lambda *args: ["LABEL_0", "LABEL_1"])
    reason = script.rival_reason(model, Path("spec"), ["backbone"], data,
                                 state)
    assert reason is not None
    assert "['LABEL_0', 'LABEL_1']" in reason and "['high', 'low']" in reason
    monkeypatch.setattr(script, "model_labels",
                        lambda *args: ["high", "low"])
    assert script.rival_reason(model, Path("spec"), ["backbone"], data,
                               state) is None


def test_segments_finetune_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    合成の音声と区間で, 小さな wav2vec2 の本体と刻みごとの頭を 2 エポック
    学習し, 判定の表, 推論パッケージの出力の設定, 推論パッケージの予測が
    学習のスクリプトの予測と同じことまで通すことを確かめる関数 (ライブラリ
    が無ければ飛ばす. ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # Hugging Face に取りに行かない設定 (学習のプロセスにも渡る)
    for name in TRAINING:
        pytest.importorskip(name)
    transformers = pytest.importorskip("transformers")
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    inference = pytest.importorskip("ml_inference")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = save_tiny_wav2vec2(tmp_path, transformers)

    # 問題の設定の段階: 書き出しとレシピの下書き
    problem = segments_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)

    # データの分析の段階: 下書きの特徴の抽出を保存したモデルに替え, 音声より
    # 短い秒にそろえる. 件が少ないので検証用とテスト用を多めに
    recipe = start["recipe"]
    recipe["item_steps"][-1].update(model=str(saved), seconds=SECONDS)
    recipe["split"].update(valid=0.25, test=0.25)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)

    # モデルの作成・選定の段階: 勧める例の本体を保存したモデルに, 正規化と
    # 頭の幅を隠れ層 16 に, 頭の出力をクラスの数にする
    spec = modelcontrol.load_example(handoff(problem)["model"]["example"])
    spec["nodes"]["backbone"]["params"]["model_name"] = str(saved)
    spec["nodes"]["norm"]["params"]["num_features"] = 16
    spec["nodes"]["head"]["params"].update(in_features=16, out_features=2)
    spec["inputs"]["input_values"]["shape"] = [2, int(RATE * SECONDS)]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")
    assert check_model_contract(problem, spec) == []

    # 学習・評価の段階: 2 エポック. 判定の表は推論パッケージより前に書く
    done = run_train(project)
    runs = sorted((project / "outputs").glob("*/*/*/train.log"))
    assert len(runs) == 1, done.stdout[-2000:] + done.stderr[-2000:]
    run = runs[0].parent
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    table = json.loads((run / "evaluations/trivial_test.json")
                       .read_text(encoding="utf-8"))
    rows = table["rows"] if isinstance(table, dict) else table
    kinds = {(row.get("metric"), row["trivial_kind"]) for row in rows}
    assert {(None, "constant"), (None, "head"),
            ("segment_error", "constant"),
            ("segment_error", "head")} <= kinds
    constant = next(row for row in rows if row.get("metric") is None
                    and row["trivial_kind"] == "constant")
    assert constant["trivial_name"] in (
        "常に区間を出さないモデル",
        "常に音声の全体を「high」の区間にするモデル",
        "常に音声の全体を「low」の区間にするモデル",
    )
    head = next(row for row in rows if row["trivial_kind"] == "head")
    assert head["trivial_name"].startswith("学習済みの特徴の上に頭だけ学習した"
                                           "モデル")

    # 判定の文は件ごとの誤った秒で比べる
    verdict = read_verdict(run)
    assert verdict.text is not None, verdict.reason
    assert "誤った秒が" in verdict.text

    # train.log: テスト用の区間の誤り率, 1 刻みの秒と区間に戻す設定,
    # そろえた秒より後ろにかかる区間の注意
    log = runs[0].read_text(encoding="utf-8")
    assert "テスト用の区間の誤り率" in log
    assert "'step':" in log and "'threshold': 0.5" in log
    assert "より後ろにかかる区間が" in log
    tested = float(log.split("テスト用の区間の誤り率: ")[1].split()[0])

    # 推論パッケージは時間の区間の出力の形で, 学習のスクリプトと同じ戻し方
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["format_version"] == 21
    output = bundle["output"]
    assert output["form"] == "segments"
    assert output["classes"] == ["high", "low"]
    assert (output["threshold"], output["min_seconds"]) == (0.5, 0.1)
    assert output["step"] == pytest.approx(SECONDS / 49)

    # 推論パッケージがテスト用の音声から出す区間は, 学習のスクリプトの予測と
    # 同じ (クラスごとの予測の秒と, 区間の誤り率が同じ)
    dataset = eda.load_dataset(place)
    test_files = [Path(str(value)).name
                  for value in dataset.frames["test"]["path"]]
    frame = inference.predict(run / "inference", load["path"])
    predicted = {name: [] for name in test_files}
    for item in frame.to_dict("records"):
        name = Path(str(item["path"])).name
        if name in predicted and isinstance(item.get("label"), str):
            predicted[name].append({"start": item["start"],
                                    "end": item["end"],
                                    "label": item["label"]})
    script = load_script(project, "segments_trained")
    state = {"seconds": SECONDS}
    truth = script.count_target(dataset, "test", state)
    items = [predicted[name] for name in test_files]
    errors, totals = inference.segment_error(items, truth)
    assert float(errors.sum() / totals.sum()) == pytest.approx(tested,
                                                               abs=1e-4)
    seconds = json.loads((run / "evaluations/segment_errors_test.json")
                         .read_text(encoding="utf-8"))
    by_class = seconds["rows"] if isinstance(seconds, dict) else seconds
    # 表の全ての列に画面の名前がある
    names = EVALUATION_COLUMN_NAMES["segment_errors"]
    assert all(set(row) <= set(names) for row in by_class)
    given = inference.segment_seconds(items, ["high", "low"])
    for row in by_class:
        assert row["predicted_seconds"] == pytest.approx(
            given[row["label"]], abs=1e-5
        ), row
