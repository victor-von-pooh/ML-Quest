from pathlib import Path

import yaml

from ml_quest import (
    PART, active_value, check, column_model_example, content_kind_of,
    example_problem, find_example, handoff, make_project, part_type,
    recipe_from
)

# 勧める例に合う下書きの最後の手順 (openai/whisper-tiny の特徴の抽出)
WHISPER = {"op": "pretrained_feature_extractor",
           "model": "openai/whisper-tiny"}


def test_audio_example_is_partial_classification() -> None:
    """
    学習済みの重みを元に学ぶ音声の分類の見本が, 一部の微調整の 10 クラスの
    分類で, 開いた直後から音声の問題になり, 確認に error を出さずに渡せる
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 名前を写さず, 作り方で選ぶ
    name = find_example("partial", "predict", "classification")
    problem = example_problem(name)
    assert active_value(problem, f"{PART}.method") == "partial"
    assert active_value(problem, f"{PART}.target.column") == "label"
    assert content_kind_of(problem) == "audio"

    # 確認に error が無く, 受け渡しの値を作れる
    assert [item for item in check(problem)
            if item["level"] == "error"] == []
    assert handoff(problem)["data"]["content_kind"] == "audio"

    # 型に無い組み合わせなので, 型は無い
    assert part_type(problem, 0)["value"] is None


def test_audio_example_recommends_whisper(tmp_path: Path) -> None:
    """
    音声の分類の見本で, 勧める例が pretrained_audio_classifier になり,
    レシピの下書きに openai/whisper-tiny の特徴の抽出が入り, 書き出した
    config の requires に huggingface が入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = example_problem(find_example("partial", "predict",
                                           "classification"))
    assert column_model_example(
        problem, content_kind_of(problem)
    ) == "pretrained_audio_classifier"

    # 特徴の抽出を最後に置き, 前に周波数とチャンネルをそろえる
    steps = recipe_from(problem)["recipe"]["item_steps"]
    assert steps[-1] == WHISPER
    assert [step["op"] for step in steps[:-1]] == ["resample",
                                                   "mix_channels"]

    # 書き出したテンプレートは transformers を要る
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert "huggingface" in config["requires"]
