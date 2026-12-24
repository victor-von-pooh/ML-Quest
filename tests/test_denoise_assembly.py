"""
音声から雑音を除く課題 (入力も出力も音声) を, 型 assembly で書き出して
学習するテスト

合成の音 (正解) に雑音を足した音声と, 正解の音声の場所を書いた正解の表で
データセットを書き出し, ML-ModelControl の同梱の例 denoise_audio を
2 エポック学習する. 判定の表, 判定の文, 推論パッケージの出力の形までを見る
"""

from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest
import yaml

import ml_quest
from ml_quest import (
    answer, apply_recipe, attach_data, check_model_contract, example_problem,
    handoff, is_audio_target, is_segments_target, is_text_target,
    make_project, model_contract, project_error, questions, recipe_from,
    record_project, skeleton_type
)
from ml_quest.assembly_parts import ASSEMBLY_OUTPUTS
from ml_quest.problem import choices_of
from ml_quest.verdict_files import read_verdict

# 学習の呼び方と組み立ての読み方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import load_script  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 学習に要るライブラリ
TRAINING = ("torch", "ml_eda", "ml_found", "ml_inference", "ml_modelcontrol")

# 合成の音声の件数, 1 件の秒, 標本の数の割合
CLIPS = 12
LENGTH = 0.5
RATE = 16000

# 学習しない相手の名前
INPUT_RIVAL = "入力をそのまま返すモデル"


def write_sounds(root: Path) -> Path:
    """
    雑音の入った音声と雑音の無い正解の音声と, 正解の表のフォルダを書く
    関数

    Parameters
    ----------
    root: Path
        書く場所

    Returns
    ----------
    folder: Path
        noisy/ と clean/ の 16 kHz の WAV と, metadata.csv (file_name に
        雑音の入った音声, clean に正解の音声のフォルダからの相対パス) の
        フォルダ
    """
    np = pytest.importorskip("numpy")
    folder = root / "sounds"
    for name in ("noisy", "clean"):
        (folder / name).mkdir(parents=True)
    generator = np.random.default_rng(0)
    times = np.arange(int(RATE * LENGTH)) / RATE
    lines = ["file_name,clean"]
    for number in range(CLIPS):
        clean = 0.3 * np.sin(2 * np.pi * (200 + 40 * number) * times)
        noisy = clean + 0.1 * generator.standard_normal(times.size)
        for name, values in (("noisy", noisy), ("clean", clean)):
            with wave.open(str(folder / name / f"{number}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(
                    np.round(np.clip(values, -1, 1) * 32767)
                    .astype("<i2").tobytes()
                )
        lines.append(f"noisy/{number}.wav,clean/{number}.wav")
    (folder / "metadata.csv").write_text("\n".join(lines) + "\n",
                                         encoding="utf-8")

    return folder


def denoise_problem(root: Path) -> dict:
    """
    音声から雑音を除く問題の設定を作り, 音声のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (正解の種類と出力の形は音声, 正解は列
        clean, 一から学習, 指標は SI-SDR)
    """
    eda = pytest.importorskip("ml_eda")
    folder = write_sounds(root)
    columns = [str(name) for name in eda.load_data(folder).frame.columns]
    problem = example_problem("解約の引き止め")
    for key, value in [
        ("information.columns", columns),
        (f"{PART}.target.kind", "audio"), (f"{PART}.output", "audio"),
    ]:
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(folder), copy_to=str(root / "copies"))
    for key, value in [
        (f"{PART}.target.column", "clean"),
        ("information.known", [name for name in columns if name != "clean"]),
        ("information.forbidden", []), (f"{PART}.method", "scratch"),
        (f"{PART}.evaluation.metric", "si_sdr"),
    ]:
        problem = answer(problem, key, value)

    return problem


def test_audio_target_is_public() -> None:
    """
    正解が音声の問題かの見分けを, 文や区間の見分けと同じくパッケージから
    読めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 他の段階が同じ決まりを書き写さずに使えるよう, 公開の名前に置く
    assert "is_audio_target" in ml_quest.__all__
    problem = example_problem("解約の引き止め")
    assert not is_audio_target(problem)
    audio = answer(problem, f"{PART}.target.kind", "audio")
    assert is_audio_target(audio)
    assert not is_segments_target(audio) and not is_text_target(audio)

    # 予測でない役割では音声の問題と見ない
    generate = answer(audio, f"{PART}.role", "generate")
    assert not is_audio_target(generate)


def test_denoise_problem_is_assembly(tmp_path: Path) -> None:
    """
    音声から雑音を除く問題が型 assembly になり, 指標の既定, 受け渡し,
    雛形の約束, レシピの下書きと反映, 書き出したファイルが部品の組に合う
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 最良を選ぶ指標の選択肢の先頭 (既定) は SI-SDR
    problem = denoise_problem(tmp_path)
    asked = next(item for item in questions(problem)
                 if item["id"] == f"{PART}.evaluation.metric")
    assert [item["value"] for item in choices_of(problem, asked)] == [
        "si_sdr", "loss", "other"
    ]

    # 型と受け渡し (部品の組, 勧める例, 監視は大きいほど良い SI-SDR)
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    stages = handoff(problem)
    assert stages["assembly"] == {"output_part": "denoise",
                                  "method_part": "scratch",
                                  "shape": "sequence", "width": "channels"}
    assert stages["model"]["example"] == "denoise_audio"
    assert stages["training"]["metric"] == "si_sdr"
    assert stages["training"]["monitor"] == "valid/si_sdr"
    assert stages["training"]["mode"] == "max"
    assert stages["data"]["target"] == "clean"

    # 雛形の約束 (音声の入力 1 つと, 入力にそろう同じ形の波形. 戻し方と
    # 手順は無い)
    contract = model_contract(problem)
    assert contract is not None
    assert (contract["frame"], contract["form"], contract["procedure"],
            contract["decoding"]) == ("generate", "audio", None, None)
    assert [item["name"] for item in contract["inputs"]] == [None]
    assert contract["outputs"][0]["aligned"] is True
    assert contract["outputs"][0]["label"] == "チャンネル数"
    spec = {"inputs": {"waveform": {"shape": [2, 1, 16000]}},
            "outputs": {"denoised": "add"}}
    assert check_model_contract(problem, spec) == []

    # レシピの下書き (正解の音声を入力にそろえる手順, 正解の音声ごとの
    # 分割, 16 kHz の 1 チャンネルを 4 秒にそろえる前処理)
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert recipe["task"] == "none" and recipe["target"] == "clean"
    assert recipe["target_steps"] == [{"op": "align_audio"}]
    assert (recipe["split"]["method"], recipe["split"]["column"]) == (
        "group", "clean"
    )
    assert recipe["item_steps"] == [
        {"op": "resample", "rate": 16000},
        {"op": "mix_channels", "channels": 1},
        {"op": "fix_length", "seconds": 4},
    ]
    assert any("4 秒" in note for note in start["notes"])
    assert any("正解の音声ごとに分けます" in note for note in start["notes"])

    # レシピの反映 (正解の音声をそろえる手順が無ければ注意, 目的変数が
    # 無いかタスクを決めたレシピは直すところ)
    assert apply_recipe(problem, recipe)["conflicts"] == []
    levels = [item["level"] for item in apply_recipe(
        problem, {**recipe, "target_steps": []}
    )["conflicts"]]
    assert levels == ["warning"]
    broken = {key: value for key, value in recipe.items() if key != "target"}
    levels = [item["level"] for item in apply_recipe(
        problem, {**broken, "task": "regression"}
    )["conflicts"]]
    assert levels.count("error") == 2

    # 書き出したファイル (監視は SI-SDR, README に例と手順)
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["trainer"]["monitor"] == "valid/si_sdr"
    assert config["trainer"]["mode"] == "max"
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "出力の部品「雑音の除去」(`denoise`)" in readme
    assert "`denoise_audio`" in readme and "`align_audio`" in readme
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'OUTPUT_PART = "denoise"' in script
    assert 'TRIVIAL_METRIC = "si_sdr"' in script
    assert "from ml_inference import make_bundle, si_sdr" in script
    compile(script, "train.py", "exec")

    # 部品が受けるのは音声の入力と予測する役割だけ. 生成する役割に変えると,
    # 出力の形と正解の種類と指標が合わないと伝える
    assert ASSEMBLY_OUTPUTS["雑音の除去"]["inputs"] == ("audio",)
    generate = answer(problem, f"{PART}.role", "generate")
    message = project_error(generate)
    assert message is not None
    assert "役割" in message


def test_denoise_script_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き出したスクリプトの, 正解の読み方, loss と SI-SDR, 学習しない相手,
    判定の表の指標の無い行, 1 バッチの確認を, 学習を動かさずに確かめる
    関数 (ライブラリが無ければ飛ばす)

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
    make_project(denoise_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "denoise_train")

    # 正解の音声を入力にそろえていないデータセットと, 形の合わない正解は
    # 直し方の文で止める
    fake = SimpleNamespace(path=tmp_path)
    y = torch.zeros(3, 1, 80)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: {"target_kind": None})
    with pytest.raises(ValueError, match="align_audio"):
        script.target_state(fake, y, 1)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: {"target_kind": "audio", "outputs": 1})
    with pytest.raises(ValueError, match="チャンネルの数 2"):
        script.target_state(fake, y, 2)
    state = script.target_state(fake, y, 1)
    assert state == {"width": 1, "samples": 80}
    assert script.output_width(fake, {"outputs": 1}) == 1

    # loss は正解の波形に近いほど小さく, SI-SDR は大きい. 音量を変えると
    # loss は変わるが, SI-SDR は変わらない
    times = torch.arange(80, dtype=torch.float32) / 80
    clean = torch.sin(2 * torch.pi * 4 * times).reshape(1, 1, 80)
    hum = torch.cos(2 * torch.pi * 17 * times)
    near, noisy = clean + 0.05 * hum, clean + 0.3 * hum
    good = script.batch_values(near, (clean,), state)
    bad = script.batch_values(noisy, (clean,), state)
    assert float(good["loss"]) < float(bad["loss"])
    assert good["si_sdr"] > bad["si_sdr"]
    quiet = script.batch_values(near * 0.5, (clean,), state)
    assert float(quiet["loss"]) > float(good["loss"])
    assert quiet["si_sdr"] == pytest.approx(good["si_sdr"], abs=1e-3)

    # 学習しない相手は入力をそのまま返す. 指標の無い行は, 件ごとの SI-SDR
    # が相手より高い件と低い件の数
    inputs = torch.cat([noisy, noisy, clean])
    targets = torch.cat([clean, clean, clean])
    dataset = SimpleNamespace(tensors=lambda split: (inputs, targets))
    rivals = script.rivals(state)
    assert [item["name"] for item in rivals] == [INPUT_RIVAL]
    assert torch.equal(rivals[0]["caller"].predictions(dataset, "test"),
                       inputs)
    model = SimpleNamespace(
        predictions=lambda data, split: torch.cat([clean, noisy, noisy])
    )
    rows = script.plain_rows(model, dataset, "test", state, [])
    assert rows == [{
        "rows": 3, "better_rows": 1, "worse_rows": 1, "trivial_answer": None,
        "trivial_name": INPUT_RIVAL, "trivial_kind": "constant",
    }]
    scores, totals = script.item_values(inputs, targets, "si_sdr", state)
    assert scores.shape == (3, 1) and totals.tolist() == [[1], [1], [1]]
    with pytest.raises(ValueError):
        script.metric_value(scores, totals * 0, "si_sdr")

    # 1 バッチの確認: 入力の形と, 出力が入力と同じ形か
    x = torch.zeros(2, 1, 80)
    problem, found = script.check_output(torch.zeros(2, 1, 40), x, None, {},
                                         state)
    assert problem is not None and found == {}
    problem, _ = script.check_output(torch.zeros(2, 2, 80),
                                     torch.zeros(2, 2, 80), None, {}, state)
    assert problem is not None
    assert script.check_output(torch.zeros(2, 1, 80), x, None, {},
                               state) == (None, {})
    assert script.bundle_options(state) == {"form": "audio"}


def test_denoise_trains(tmp_path: Path) -> None:
    """
    合成の音声で同梱の例 denoise_audio を 2 エポック学習し, 判定の表,
    判定の文, 推論パッケージまで通し, 推論パッケージが出した音声の SI-SDR
    が学習のスクリプトの値と同じことを確かめる関数 (ライブラリが無ければ
    飛ばす. ネットワークを使わない)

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
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    inference = pytest.importorskip("ml_inference")
    np = pytest.importorskip("numpy")

    # 問題の設定の段階: 書き出しとレシピの下書き
    problem = denoise_problem(tmp_path)
    project = tmp_path / "project"
    make_project(problem, project)
    start = recipe_from(problem)

    # データの分析の段階: 音声の長さにそろえる. 件が少ないので検証用と
    # テスト用を多めに
    recipe = start["recipe"]
    recipe["item_steps"][-1]["seconds"] = LENGTH
    recipe["split"].update(valid=0.25, test=0.25)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)

    # モデルの作成・選定の段階: 勧める例の入力の長さを音声に合わせる
    spec = modelcontrol.load_example(handoff(problem)["model"]["example"])
    spec["inputs"]["waveform"]["shape"] = [2, 1, int(RATE * LENGTH)]
    folder = project / "models"
    folder.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, folder / "model.yaml")
    assert check_model_contract(problem, spec) == []

    # 学習・評価の段階: 2 エポック. 判定の表は推論パッケージより前に書く
    done = run_train(project)
    runs = sorted((project / "outputs").glob("*/*/*/train.log"))
    assert len(runs) == 1, done.stdout[-2000:] + done.stderr[-2000:]
    run = runs[0].parent
    table = yaml.safe_load((run / "evaluations/trivial_test.json")
                           .read_text(encoding="utf-8"))
    rows = table["rows"] if isinstance(table, dict) else table
    assert {(row.get("metric"), row["trivial_kind"]) for row in rows} == {
        (None, "constant"), ("si_sdr", "constant")
    }
    assert {row["trivial_name"] for row in rows} == {INPUT_RIVAL}

    # 判定の文は件ごとの SI-SDR で比べる
    verdict = read_verdict(run)
    assert verdict.text is not None, verdict.reason
    assert f"{INPUT_RIVAL}より SI-SDR が高い件が" in verdict.text
    assert verdict.unit == "件"
    log = runs[0].read_text(encoding="utf-8")
    tested = float(log.split("テスト用の SI-SDR: ")[1].split()[0])

    # 推論パッケージは音声の出力の形
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "audio"

    # 推論パッケージがテスト用の音声から出す波形の SI-SDR は, 学習の
    # スクリプトが数えた値と同じ (前処理と正解のそろえ方が同じ)
    dataset = eda.load_dataset(place)
    names = [Path(str(value)).name
             for value in dataset.frames["test"]["path"]]
    frame = inference.predict(run / "inference", load["path"])
    outputs = {Path(str(item["path"])).name: item["output"]
               for item in frame.to_dict("records")}
    estimates = np.stack([outputs[name] for name in names])
    _, targets = dataset.tensors("test")
    scores = inference.si_sdr(estimates, targets.numpy())
    assert float(scores.mean()) == pytest.approx(tested, abs=1e-3)
