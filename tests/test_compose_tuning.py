"""
続きを書く形の言語モデルの調整を, 問いに答える所から学習の終わりまで通し, 学
習に使っていない問いに実際に書かせた答えで確かめるテスト
"""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import pandas as pd
import pytest

from ml_quest import answer, get_value, make_project, stage_needs
from speaking import PART, save_speaker, tuned, write_talks
from test_assembly import load_script
from test_compose_training import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "transformers", "tokenizers", "peft",
            "ml_found.compose", "ml_modelcontrol", "ml_inference")

# 小さなモデルを短い時間で変えるための, config の差分
QUICK = ("experiment.device=cpu", "optimizer.params.lr=0.003",
         "language.max_tokens=32", "language.new_tokens=8",
         "trainer.epochs=2")


@pytest.fixture(scope="module")
def speaker(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    既製のモデルの代わりの, 小さなモデルを 1 回だけ作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作るもの

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    for module in TRAINING:
        pytest.importorskip(module)
    path = save_speaker(tmp_path_factory.mktemp("speaker"))

    return path


def train(problem: dict, project: Path, *changes: str) -> Path:
    """
    書き出したプロジェクトを, 書き換えずに学習する関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        書き出す場所
    changes: str
        config の差分

    Returns
    ----------
    run: Path
        実験の出力のディレクトリ
    """
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", *QUICK, *changes], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    run = next((project / "outputs").glob("*/*/*"))

    return run


def results_of(run: Path) -> dict:
    """
    残した評価を名前で引けるようにする関数

    Parameters
    ----------
    run: Path
        実験の出力のディレクトリ

    Returns
    ----------
    rows: dict
        評価の名前から行
    """
    found = pytest.importorskip("ml_found")
    rows = {item["name"]: item["rows"]
            for item in found.load_evaluations(str(run))}

    return rows


def bundle_of(run: Path) -> Any:
    """
    学習の終わりにできた, 言語モデルの推論パッケージを読む関数

    Parameters
    ----------
    run: Path
        実験の出力のディレクトリ

    Returns
    ----------
    bundle: Any
        推論パッケージ (1 つだけできていて, 学習の後に書いた文と同じ文を書くこと
        を確かめたもの)
    """
    inference = pytest.importorskip("ml_inference")
    row, = inference.read_formula_bundles(run / "inference")
    assert row["reason"] is None and row["name"].endswith("が書く文")
    bundle = inference.load_bundle(row["bundle"])
    check = bundle.info["language"]["check"]
    assert check is None or check["same"] == check["count"] == 2

    return bundle


def merged_texts(project: Path, run: Path, asks: list) -> list:
    """
    README のコードで LoRA の重みを足したモデルに, 続きを書かせる関数

    Parameters
    ----------
    project: Path
        書き出したプロジェクト
    run: Path
        実験の出力のディレクトリ
    asks: list
        問いの文

    Returns
    ----------
    texts: list
        書いた文
    """
    transformers = pytest.importorskip("transformers")
    readme = (project / "README.md").read_text(encoding="utf-8")
    code = readme.split("```python\n")[1].split("```")[0]
    example = "outputs/compose/日付/時刻"
    assert example in code
    subprocess.run(
        [sys.executable, "-c",
         code.replace(example, str(run.relative_to(project)))],
        cwd=project, check=True, timeout=600
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(project / "tuned")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        project / "tuned"
    )
    texts = []
    for ask in asks:
        given = tokenizer(ask, return_tensors="pt")["input_ids"]
        ids = model.generate(given, max_new_tokens=8, do_sample=False)
        texts.append(tokenizer.decode(ids[0, given.shape[1]:],
                                      skip_special_tokens=True))

    return texts


@pytest.mark.parametrize("kind", ["answers", "preference", "texts"])
def test_model_writes_wanted_answers(
    kind: str, speaker: Path, tmp_path: Path
) -> None:
    """
    調整したモデルは, 学習に使っていない問いに, 決めた形の答えを書く
    """
    table = write_talks(tmp_path)
    run = train(tuned(kind, table, tmp_path / "copies", speaker),
                tmp_path / "project")
    rows = results_of(run)["written_test"]
    assert len(rows) == 8

    # 学習の前は, 最後の数字を 2 回で答えることが多い
    before, after = (sum(row[key] == row["target"] for row in rows)
                     for key in ("before", "prediction"))
    assert after >= 7 and before < after - 2

    # LoRA の足した重みだけを残す
    weights, whole = (sum(file.stat().st_size for file in place.glob(name))
                      for place, name in ((run, "**/trained_weights.pt"),
                                          (speaker, "*.safetensors")))
    assert 0 < weights < whole

    # README のとおりに元のモデルへ足せば, 学習の終わりと同じ文を書く
    written = merged_texts(tmp_path / "project", run,
                           [row["prompt"] for row in rows])
    assert written == [row["prediction"] for row in rows]

    # 推論の段階で同じ文を渡しても, 学習の終わりと同じ文を書く
    bundle = bundle_of(run)
    column = "talk" if kind == "texts" else "question"
    table = pd.DataFrame({column: [row["prompt"] for row in rows]})
    frame = pytest.importorskip("ml_inference").predict(bundle, table)
    assert list(frame["prediction"]) == written


def test_value_beside_texts_is_usable(speaker: Path, tmp_path: Path) -> None:
    """
    言語モデルを調整しながら, 数の列から点も学ぶ課題では, 点の値と, 調整した言語
    モデルの両方が推論パッケージになる. 点の計算には, 文の列は要らない
    """
    problem = tuned("answers", write_talks(tmp_path), tmp_path / "copies",
                    speaker)
    for part, line in (("names", "R: モデル score -> 1"),
                       ("terms", "点: mse(R(score), 2 * score + 1)"),
                       ("uses", "見積もり: R(score)")):
        path = f"{PART}.compose.{part}"
        written = get_value(problem, path) or ""
        problem = answer(problem, path, f"{written}\n{line}".strip())
    needs = stage_needs(problem)["infer"]
    assert needs["needed"] and needs["written"]
    run = train(problem, tmp_path / "project")
    inference = pytest.importorskip("ml_inference")
    value, words = inference.read_formula_bundles(run / "inference")
    assert [row["name"] for row in (value, words)] == [
        "見積もり", "policy が書く文"
    ]
    assert value["reason"] is None and words["reason"] is None

    # 学習に使っていない点と問いを渡す
    scores = [0.125, 0.5, 0.875]
    frame = inference.predict(value["bundle"], pd.DataFrame({"score": scores}))
    assert frame["見積もり"].to_numpy(dtype=float) == pytest.approx(
        [2 * score + 1 for score in scores], abs=0.2
    )
    frame = inference.predict(words["bundle"], pd.DataFrame(
        {"question": ["4712>", "39>"]}
    ))
    assert frame["prediction"].str.len().gt(0).all()


@pytest.mark.parametrize(("kind", "chat", "settings"), [
    ("answers", None, {"column": "question", "chat": False}),
    ("answers", "auto", {"column": "question", "chat": True}),
    ("texts", "auto", {"column": "talk", "chat": False})
])
def test_bundle_reads_as_trained(
    kind: str, chat: Optional[str], settings: dict, speaker: Path,
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """
    推論パッケージには, 学習と同じ読み方を渡す. 作れなくても学習の結果は残し, 要
    らないと決めれば作らない
    """
    omegaconf = pytest.importorskip("omegaconf")
    project = tmp_path / "project"
    make_project(tuned(kind, write_talks(tmp_path, count=60),
                       tmp_path / "copies", speaker), project)
    script: Any = load_script(project, "bundled_train")
    cfg = omegaconf.OmegaConf.load(project / "configs/default/train.yaml")
    assert cfg.language.inference is True
    script.add_language_bundle = made = Mock(return_value={"reason": None})
    given = (cfg, SimpleNamespace(run_dir=str(tmp_path), logger=Mock()),
             SimpleNamespace(chat_template=chat), {"policy": "モデル"},
             [{"ids": [1], "text": "72>"}, {"ids": [2]}],
             {"policy": ["222", "333"]})
    script.make_inference(*given)
    call, = made.call_args_list
    assert call.args == (tmp_path / "inference", "policy が書く文", "policy")
    assert {**call.kwargs, **settings} == call.kwargs
    assert call.kwargs["written"] == [{"text": "72>", "reply": "222"}]
    assert call.kwargs["spec"] == project / "models/policy.yaml"
    assert "policy が書く文: 推論の段階で" in capsys.readouterr().out

    made.side_effect = OSError("容量が足りない")
    script.make_inference(*given)
    assert "作れませんでした (OSError): 容量" in capsys.readouterr().out
    cfg.language.inference = False
    script.make_inference(*given)
    assert made.call_count == 2 and capsys.readouterr().out == ""


def test_questions_are_held_out_together(
    speaker: Path, tmp_path: Path
) -> None:
    """
    検証用の無い分け方が書いてある表では, 同じ問いの行を分けずに学習用の一部を検
    証用にして, 学習が終わる. 答えは, テスト用の問いに書かせる
    """
    table = write_talks(tmp_path, count=60)
    talks = pd.read_csv(table)
    talks["split"] = ["train"] * 40 + ["test"] * 20
    pd.concat([talks, talks]).to_csv(table, index=False)
    run = train(tuned("answers", table, tmp_path / "copies", speaker),
                tmp_path / "project")
    asked = {row["prompt"] for row in results_of(run)["written_test"]}
    assert asked <= set(talks["question"][40:])
    logs = "".join(path.read_text(encoding="utf-8")
                   for path in run.glob("**/*.log"))
    assert logs and "学習用にもある" not in logs


def test_student_copies_teacher(speaker: Path, tmp_path: Path) -> None:
    """
    蒸留では, 出力の数が違う小さなモデルが, 固定した教師と同じ答えに近付く
    """
    table = write_talks(tmp_path)
    student = save_speaker(tmp_path, width=32, steps=20, spare=3)
    run = train(tuned("distill", table, tmp_path / "copies", student,
                      speaker), tmp_path / "project")
    rows = results_of(run)
    measured, = rows["measures"]
    name = "教師と同じトークンを選ぶ割合"
    assert measured[name] > measured[f"{name}_baseline"]
    torch = pytest.importorskip("torch")
    kept = torch.load(run / "trained_weights.pt", weights_only=True)
    assert not any("teacher" in key for key in kept.get("model", kept))

    # 表の答えでなく, 教師の書いた文に近付く
    written = rows["written_test"]
    assert sum(row["prediction"] == row["teacher_text"]
               for row in written) > len(written) / 2


def test_other_vocabulary_stops(speaker: Path, tmp_path: Path) -> None:
    """
    番号の付け方が違うモデルどうしは, 学習の前に止めて直し方を伝える
    """
    table = write_talks(tmp_path, count=60)
    teacher = save_speaker(tmp_path, steps=0, letters="9876543210>")
    project = tmp_path / "project"
    problem = tuned("distill", table, tmp_path / "copies", speaker, teacher)
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run([sys.executable, "train.py", *QUICK], cwd=project,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode != 0
    assert "同じ系列のモデル" in done.stdout + done.stderr
    assert not (project / "outputs/compose").exists()


def test_unreadable_model_is_told(speaker: Path, tmp_path: Path) -> None:
    """
    既製のモデルを読み込めないときは, 直す行と, ネットワークにつながらないと
    きのことを伝えて, 学習の前に止まる
    """
    problem = tuned("answers", write_talks(tmp_path, count=60),
                    tmp_path / "copies", "nobody/no-such-model")
    project = tmp_path / "project"
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", *QUICK], cwd=project, text=True,
        capture_output=True, timeout=600,
        env={**os.environ, "HF_HUB_OFFLINE": "1"}
    )
    told = done.stdout + done.stderr
    assert done.returncode != 0 and "Traceback" not in told
    for words in ("policy「nobody/no-such-model」を読み込めません",
                  "「式で使うものは何ですか」の policy の行を直して",
                  "ネットワークを使わない設定"):
        assert words in told
    assert not (project / "outputs/compose").exists()


def test_other_definition_stops(
    speaker: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """
    定義のモデルの名前が問題の設定と違えば, 違うモデルを学習せずに止まる
    """
    problem = tuned("answers", write_talks(tmp_path, count=60),
                    tmp_path / "copies", speaker)
    project = tmp_path / "project"
    make_project(problem, project)
    script = load_script(project, "named_train")
    spec = project / "models/policy.yaml"
    row = {"pretrained": str(speaker)}
    script.build_ready("policy", row, spec)
    spec.write_text(spec.read_text(encoding="utf-8").replace(
        str(speaker), "Qwen/Other"
    ), encoding="utf-8")
    with pytest.raises(SystemExit):
        script.build_ready("policy", row, spec)
    assert "定義の名前は Qwen/Other" in capsys.readouterr().out


def test_repeated_questions_are_counted(speaker: Path, tmp_path: Path) -> None:
    """
    学習用と同じ問いが検証用やテスト用にもあれば, その件数を伝える
    """
    omegaconf = pytest.importorskip("omegaconf")
    project = tmp_path / "project"
    make_project(tuned("answers", write_talks(tmp_path, count=60),
                       tmp_path / "copies", speaker), project)
    script = load_script(project, "repeated_train")
    cfg = omegaconf.OmegaConf.create({"compose": {"sequences": {
        "qa": {"prompt": "question", "answer": "answer"}
    }}})
    tensors = {"train": {"question": ["1>", "2>"]},
               "valid": {"question": ["3>", "1>", "1>"]},
               "test": {"question": ["4>"]}}
    note, = script.repeated_notes(cfg, tensors)
    assert note.startswith("valid: 3 件のうち 2 件は")


def test_chat_form_wraps_question(speaker: Path, tmp_path: Path) -> None:
    """
    対話の書き方を持つモデルでは, 問いをその書き方で包み, 答えは終わりの印まで
    を学ぶ. 前後の空白は除く. 使わないと決めれば, 問いのすぐ後に答えを続け, 空白
    も残す
    """
    transformers = pytest.importorskip("transformers")
    table = write_talks(tmp_path, count=60)
    project = tmp_path / "project"
    make_project(tuned("answers", table, tmp_path / "copies", speaker),
                 project)
    script = load_script(project, "chat_train")
    tokenizer = transformers.AutoTokenizer.from_pretrained(speaker)
    tokenizer.chat_template = (
        "{% for message in messages %}00{{ message.content }}{% endfor %}"
        "{% if add_generation_prompt %}11{% endif %}"
    )
    end = tokenizer.eos_token_id
    ask = tokenizer("72>")["input_ids"]
    assert script.numbered(tokenizer, "prompt", "72>", True) == [
        0, 0, *ask, 1, 1
    ]
    assert script.numbered(tokenizer, "prompt", "72>", False) == ask
    for use, chat, dropped in (("prompt", True, True), ("answer", True, True),
                               ("prompt", False, False),
                               ("answer", False, False),
                               ("whole", True, False)):
        ids, spaced = (script.numbered(tokenizer, use, text, chat)
                       for text in ("72>", " 72> \n"))
        assert (ids == spaced) is dropped
    assert script.numbered(tokenizer, "answer", "222", True) == [
        2, 2, 2, end
    ]
    assert script.numbered(tokenizer, "whole", "72>222", True) == [
        *ask, 2, 2, 2, end
    ]
