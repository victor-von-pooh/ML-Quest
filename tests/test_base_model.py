import copy
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import pytest
import yaml

from ml_quest import (
    add_part, answer, answer_version, apply_recipe, apply_type,
    attach_data, base_of, check, column_model_applies, column_model_example,
    dataset_answer_version, example_params, example_problem, get_value,
    handoff, is_chained, make_project, merge_part, new_problem, part_problem,
    part_type, part_types, project_error, recipe_from,
    recipe_model_example, record_project, with_base
)

# データを入れた問題, 保存する小さなモデル, 学習の呼び方は, ほかのテストと
# 同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import load_script  # noqa: E402
from test_based_layers import HIDDEN, save_layers  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402
from test_based_text import LENGTH  # noqa: E402
from test_content_skeleton import TRAINING, content_problem  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 入力の種類ごとの, 元にする公開のモデル
BASES = {
    "audio": {"kind": "audio", "name": "someone/speech",
              "revision": "c0ffee", "layer": 6, "rate": 24000},
    "image": {"kind": "image", "name": "someone/picture",
              "revision": "c0ffee", "layer": 3},
    "text": {"kind": "text", "name": "someone/words",
             "revision": "c0ffee", "layer": 0},
}

# 入力の種類ごとの, レシピの下書きの 1 件ごとの前処理
STEPS = {
    "audio": [{"op": "resample", "rate": 24000},
              {"op": "mix_channels", "channels": 1},
              {"op": "fix_length", "seconds": 5}],
    "image": [{"op": "rgb"}, {"op": "resize", "height": 224, "width": 224}],
    "text": [{"op": "pretrained_tokenizer", "model": "someone/words",
              "revision": "c0ffee", "length": 128}],
}


def based_problem(
    root: Path, kind: str, method: str = "head", task: str = "classification"
) -> dict:
    """
    学習済みの重みを元に学ぶ問題を, 元にするモデルの記録を付けずに作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    kind: str
        データの種類
    method: str = "head"
        作り方
    task: str = "classification"
        タスク (classification か regression)

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = answer(content_problem(kind, root), f"{PART}.method", method)
    if task == "regression":
        problem = answer(problem, f"{PART}.task", task)
        problem = answer(problem, f"{PART}.evaluation.metric", "mae")
    assert project_error(problem) is None

    return problem


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("kind", ["audio", "image", "text"])
def test_recipe_and_example_follow_base(
    tmp_path: Path, kind: str, task: str
) -> None:
    """
    元にする公開のモデルと層を選ぶと, レシピの下書き, 勧める例, 例の部品に
    入れる値が, どれも選んだモデルになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類
    task: str
        タスク

    Returns
    ----------
    None
    """
    plain = based_problem(tmp_path, kind, task=task)
    problem = with_base(plain, BASES[kind])
    assert plain == with_base(problem, None) and "base" not in plain
    assert project_error(problem) is None

    # 勧める例. レシピで決め直しても替わらない
    role = {"classification": "classifier", "regression": "regressor"}[task]
    example = column_model_example(problem, kind)
    assert example == f"pretrained_layer_{kind}_{role}"
    assert column_model_applies(problem)
    drafted = recipe_from(problem)
    assert drafted["recipe"]["item_steps"] == STEPS[kind]
    assert recipe_model_example(example, drafted["recipe"]) == example

    # 部品に入れる値 (周波数は音声だけ)
    base = BASES[kind]
    values = {"model_name": base["name"], "revision": "c0ffee",
              "layer": base["layer"]}
    if kind == "audio":
        values["sampling_rate"] = 24000
    assert example_params(problem, kind) == {"backbone": values}

    # ほかの種類の入力では, 今までの例のまま
    for other in {"audio", "image", "text", "table", None} - {kind}:
        assert column_model_example(problem, other) == (
            column_model_example(plain, other)
        )
        assert example_params(problem, other) == {}

    # 長さは音声だけ, 合わせて変えることを伝える
    notes = [note for note in drafted["notes"] if "5 秒にそろえます" in note]
    assert len(notes) == (1 if kind == "audio" else 0)
    assert len(drafted["notes"]) == (
        len(recipe_from(plain)["notes"]) + len(notes)
    )


@pytest.mark.parametrize("kind", ["audio", "image", "text"])
def test_project_follows_base(tmp_path: Path, kind: str) -> None:
    """
    書き出すプロジェクトの案内と, 学習に要る機能が, 選んだモデルと層に
    なり, 学習済みのモデルの前処理を足す案内が消えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    problem = with_base(based_problem(tmp_path, kind, "partial"),
                        BASES[kind])
    project = tmp_path / "project"
    make_project(problem, project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    layer = {"audio": "の 6 番目の層の後 (層 6)",
             "image": "の 3 番目の層の後 (層 3)",
             "text": "の最初の層に入る前 (層 0)"}[kind]
    assert f"`{BASES[kind]['name']}` {layer}" in readme
    assert f"`pretrained_layer_{kind}_classifier`" in readme
    assert f"`layer: {BASES[kind]['layer']}`" in readme
    assert "openai/whisper-tiny}]" not in readme

    # 部品に渡す形は, その種類のものだけ
    line = next(line for line in readme.splitlines()
                if "元にする公開のモデルと層を選んである" in line)
    given = {"audio": "`sampling_rate` に, チャンネルを 1 つに",
             "image": "0 から 1 の画像を渡す",
             "text": "同じモデルの tokenizer"}
    assert [name for name, words in given.items() if words in line] == [kind]
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["requires"].count("huggingface") == 1

    # プロジェクトに置く問題の設定にも残る
    copies = [yaml.safe_load(path.read_text(encoding="utf-8"))
              for path in project.rglob("problem.yaml")]
    assert copies and all(
        base_of(item) == base_of(problem) for item in copies
    )


def test_unused_base_changes_nothing(tmp_path: Path) -> None:
    """
    一から学習する問題と, 別の種類のデータの問題では, 記録があってもレシピ,
    テンプレート, 書き出すプロジェクトが変わらず, 使わないことを確認で伝えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    cases = [
        (based_problem(tmp_path / "scratch", "audio", "scratch"), "audio",
         "作り方が「一から学習」なので、使いません"),
        (based_problem(tmp_path / "image", "image"), "image",
         "音声のモデルなので、入れたデータでは使いません"),
    ]
    for index, (plain, kind, reason) in enumerate(cases):
        problem = with_base(plain, BASES["audio"])
        assert example_params(problem, kind) == {}
        assert recipe_from(problem)["recipe"] == recipe_from(plain)["recipe"]
        assert recipe_from(problem)["notes"] == recipe_from(plain)["notes"]
        assert column_model_example(problem, kind) == (
            column_model_example(plain, kind)
        )
        found = [item for item in check(problem) if item not in check(plain)]
        assert [item["level"] for item in found] == ["info"]
        assert "someone/speech の 6 番目の層の後" in found[0]["message"]
        assert reason in found[0]["message"]

        # 書き出すプロジェクトは, 問題の設定のコピーのほかは同じ
        texts = []
        for side, item in (("plain", plain), ("based", problem)):
            place = tmp_path / f"{side}{index}"
            make_project(item, place)
            texts.append({
                str(path.relative_to(place)): path.read_bytes()
                for path in place.rglob("*")
                if path.is_file() and path.name != "problem.yaml"
            })
        assert texts[0] == texts[1] and texts[0]


@pytest.mark.parametrize("change", [
    {"role": "generate"}, {"task": "forecasting"}, {"method": "scratch"},
    {"target": {"kind": "array"}}
])
def test_base_needs_matching_answers(tmp_path: Path, change: dict) -> None:
    """
    データの種類が合っても, 列を予測し, 層から組む例のあるタスクで, 学習済みの
    重みを元に学ぶのでなければ, 記録を使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        替える答え

    Returns
    ----------
    None
    """
    problem = with_base(based_problem(tmp_path, "audio"), BASES["audio"])
    assert example_params(problem, "audio") != {}
    part = problem["ml"]["parts"][0]
    for key, value in change.items():
        part[key] = ({**part[key], **value} if isinstance(value, dict)
                     else value)
    assert example_params(problem, "audio") == {}


def test_used_base_has_no_finding(tmp_path: Path) -> None:
    """
    記録を使う問題では確認が増えず, 作り方を答える前は使う作り方だけを伝え,
    読めない記録は警告になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    plain = based_problem(tmp_path, "audio")
    problem = with_base(plain, BASES["audio"])
    assert check(problem) == check(plain)

    # 作り方が決まる前
    waiting = copy.deepcopy(problem)
    waiting["ml"]["parts"][0].pop("method")
    before = copy.deepcopy(plain)
    before["ml"]["parts"][0].pop("method")
    found = [item for item in check(waiting) if item not in check(before)]
    assert [(item["level"], item["id"]) for item in found] == [
        ("info", "ml.parts.0.method")
    ]
    assert ("6 番目の層の後 (層 6)) は、作り方で「学習済みの特徴の上に頭だけ学習」"
            in found[0]["message"])

    # タスクもまだ答えていなければ, 同じことを伝える
    for item in (waiting, before):
        item["ml"]["parts"][0].pop("task")
    message = found[0]["message"]
    found = [item for item in check(waiting) if item not in check(before)]
    assert [item["message"] for item in found] == [message]

    # 列でないものを当てるなら, タスクが無くても伝えない
    for item in (waiting, before):
        item["ml"]["parts"][0]["target"]["kind"] = "text"
    assert not [item for item in check(waiting) if item not in check(before)
                and "選ぶと使います" in item["message"]]

    # 何を当てるかが決まる前は, 作り方の問いも無いので伝えない
    for item in (waiting, before):
        item["ml"]["parts"][0]["target"]["kind"] = "column"
        item["ml"]["parts"][0].pop("role")
    assert check(waiting) == check(before)

    # 作り方を聞かない課題 (自分で書く)
    for item in (waiting, before):
        item["ml"]["parts"][0]["role"] = "own"
    found = [item for item in check(waiting) if item not in check(before)]
    assert [(item["level"], item["id"]) for item in found] == [
        ("info", "base")
    ]
    assert "この課題では使いません" in found[0]["message"]

    # 手で書いて崩れた記録
    broken = {**plain, "base": {"kind": "video", "name": "someone/speech"}}
    assert base_of(broken) is None
    assert recipe_from(broken)["recipe"] == recipe_from(plain)["recipe"]
    found = [item for item in check(broken) if item not in check(plain)]
    assert [(item["level"], item["id"]) for item in found] == [
        ("warning", "base")
    ]
    assert "選び直してください" in found[0]["message"]


@pytest.mark.parametrize("changes", [
    {"kind": "video"}, {"kind": None}, {"name": ""}, {"name": "  "},
    {"name": 3}, {"revision": ""}, {"revision": 1}, {"layer": -1},
    {"layer": 1.0}, {"layer": True}, {"layer": "6"}, {"rate": 0},
    {"rate": 16000.0}, {"rate": True},
])
def test_wrong_base_is_refused(changes: dict) -> None:
    """
    形の違う記録は書けず, 手で書かれていても使わないことを確かめる関数

    Parameters
    ----------
    changes: dict
        元の記録から変える項目

    Returns
    ----------
    None
    """
    problem = example_problem("解約の引き止め")
    base = {**BASES["audio"], **changes}
    with pytest.raises(ValueError, match="元にする公開のモデルには"):
        with_base(problem, base)
    assert base_of({**problem, "base": base}) is None


def test_base_record_is_plain() -> None:
    """
    省いた項目を書かず, 知らない項目と前後の空白を残さず, 元の問題を変えない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = example_problem("解約の引き止め")
    before = copy.deepcopy(problem)
    written = with_base(problem, {
        "kind": "image", "name": " someone/picture ", "revision": None,
        "rate": 16000, "note": "知らない項目"
    })
    assert problem == before
    assert written["base"] == {"kind": "image", "name": "someone/picture"}
    assert base_of(written) == {
        "kind": "image", "name": "someone/picture", "revision": None,
        "layer": None, "rate": None
    }
    assert base_of(problem) is None and base_of("problem") is None
    assert with_base(written, None) == before
    assert with_base(problem, None) == before


def test_defaults_without_optional_values(tmp_path: Path) -> None:
    """
    層と版と周波数を書いていない記録では, 例の既定 (最後の層, 16 kHz) に
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    sound = with_base(based_problem(tmp_path / "audio", "audio"),
                      {"kind": "audio", "name": "someone/speech"})
    assert example_params(sound, "audio") == {"backbone": {
        "model_name": "someone/speech", "sampling_rate": 16000
    }}
    assert recipe_from(sound)["recipe"]["item_steps"][0] == {
        "op": "resample", "rate": 16000
    }
    words = with_base(based_problem(tmp_path / "text", "text"),
                      {"kind": "text", "name": "someone/words"})
    assert recipe_from(words)["recipe"]["item_steps"] == [
        {"op": "pretrained_tokenizer", "model": "someone/words",
         "length": 128}
    ]


def test_versions_follow_base(tmp_path: Path) -> None:
    """
    モデルか層を選び直すと答えのバージョンが替わり, 層だけを選び直したとき
    は, 書き出したデータセットが古くならないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    plain = based_problem(tmp_path, "text")
    first = with_base(plain, BASES["text"])
    layer = with_base(plain, {**BASES["text"], "layer": 2})
    model = with_base(plain, {**BASES["text"], "name": "someone/other"})
    versions = [answer_version(item) for item in (plain, first, layer, model)]
    assert len(set(versions)) == 4
    versions = [dataset_answer_version(item)
                for item in (first, layer, model)]
    assert versions[0] == versions[1] != versions[2]


def test_base_in_chained_problem(tmp_path: Path) -> None:
    """
    段に分けた問題では, 記録に合う段だけが選んだモデルと層を使い, どの段も
    使わなければ確認で伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    plain = based_problem(tmp_path, "audio")
    chained = add_part(plain, "決める")
    assert is_chained(chained)
    problem = with_base(chained, BASES["audio"])
    first = part_problem(problem, 0)
    assert base_of(first) == base_of(problem)
    assert base_of(merge_part(problem, 0, first)) == base_of(problem)
    assert column_model_example(first, "audio") == (
        "pretrained_layer_audio_classifier"
    )
    assert check(problem) == check(chained)
    unused = with_base(chained, BASES["image"])
    found = [item for item in check(unused) if item not in check(chained)]
    assert [(item["level"], item["id"]) for item in found] == [
        ("info", "base")
    ]
    assert "どの段でも使いません" in found[0]["message"]


def test_base_survives_later_steps(tmp_path: Path) -> None:
    """
    答えを直しても, データの分析のレシピを反映しても, 記録が残り, 受け渡しが
    今までと同じ形であることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    plain = based_problem(tmp_path, "audio")
    problem = with_base(plain, BASES["audio"])
    base = base_of(problem)
    assert base_of(answer(problem, f"{PART}.method", "partial")) == base
    recipe = recipe_from(problem)["recipe"]
    recipe["item_steps"][-1]["seconds"] = 2.0
    applied = apply_recipe(problem, recipe)["problem"]
    assert base_of(applied) == base
    kept, usual = handoff(problem), handoff(plain)
    assert set(kept["stages"] if "stages" in kept else kept) == set(
        usual["stages"] if "stages" in usual else usual
    )


def told(problem: dict, plain: dict) -> list[str]:
    """
    比べる問題には無い確認の文を返す関数. 同じ文が, 反映したレシピを開くとき
    の通知と, もう一度反映したときの食い違いにもあることを確かめる

    Parameters
    ----------
    problem: dict
        レシピを反映した問題
    plain: dict
        比べる問題

    Returns
    ----------
    texts: list[str]
        確認の文
    """
    found = [item for item in check(problem) if item not in check(plain)]
    assert all((item["level"], item["id"]) == ("warning", f"{PART}.method")
               for item in found)
    texts = [item["message"] for item in found]
    drafted = recipe_from(problem)
    applied = apply_recipe(problem, drafted["recipe"])["conflicts"]
    for messages in (drafted["notes"],
                     [item["message"] for item in applied]):
        assert [text for text in messages
                if text.startswith("反映したレシピは")] == texts

    return texts


@pytest.mark.parametrize("kind, late, other", [
    ("audio",
     "「学習済みのモデルの特徴の抽出」を「長さの統一」に替え、「リサンプリング」の"
     "「標本化の周波数」を 24000 にし、データ",
     "段階で、「リサンプリング」の「標本化の周波数」を 8000 にし、データ"),
    ("image",
     "「学習済みのモデルの画像の前処理」を「画像のリサイズ」に替え、データ", None),
    ("text",
     "「学習済みのモデルの tokenizer でトークン化」を足して、「学習済みのモデルの名前」"
     "を someone/words、「モデルのリビジョン」を c0ffee にし、データ",
     "段階で、「学習済みのモデルの tokenizer でトークン化」の「学習済みのモデルの名前」"
     "を someone/other にし、データ"),
])
def test_applied_recipe_must_fit_base(
    tmp_path: Path, kind: str, late: str, other: Optional[str]
) -> None:
    """
    レシピを反映した後にモデルを選ぶか選び直すと, レシピは替わらないので,
    直す所を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類
    late: str
        反映した後にモデルを選んだときの文の一部
    other: Optional[str]
        反映した後に別のモデルを選び直したときの文の一部 (レシピが合ったま
        まなら None)

    Returns
    ----------
    None
    """
    # 反映した後にモデルを選ぶ
    plain = based_problem(tmp_path, kind)
    recipe = recipe_from(plain)["recipe"]
    if kind == "image":
        recipe["item_steps"] = [{"op": "pretrained_image_processor",
                                 "model": "someone/picture"}]
    applied = apply_recipe(plain, recipe)["problem"]
    assert told(applied, plain) == []
    texts = told(with_base(applied, BASES[kind]), applied)
    assert len(texts) == 1 and late in texts[0]
    assert f"元にする公開のモデル ({BASES[kind]['name']} の" in texts[0]
    assert texts[0].endswith("データセットを書き出し直してください。")

    # 選んでから反映すれば合う. 層だけを選び直しても合ったまま
    chosen = with_base(plain, BASES[kind])
    fitted = apply_recipe(chosen, recipe_from(chosen)["recipe"])["problem"]
    assert told(fitted, chosen) == []
    assert told(with_base(fitted, {**BASES[kind], "layer": 1}), chosen) == []

    # 別のモデルを選び直す
    changed = {**BASES[kind], "name": "someone/other"}
    if kind == "audio":
        changed["rate"] = 8000
    texts = told(with_base(fitted, changed), chosen)
    if other is None:
        assert texts == []
    else:
        assert len(texts) == 1 and other in texts[0]
        assert "に合っていません。" in texts[0]

    # 使わない作り方では, 直す所は伝えない
    scratch = answer(with_base(fitted, changed), f"{PART}.method", "scratch")
    assert not [item for item in check(scratch)
                if "反映したレシピは" in item["message"]]


def test_applied_recipe_edge_cases(tmp_path: Path) -> None:
    """
    番号を書いていない手順は main とみなすこと, 周波数をそろえる手順が無け
    れば足すように伝えること, 手で書いて崩れた手順でも止まらないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    words = with_base(based_problem(tmp_path / "text", "text"),
                      {**BASES["text"], "revision": "main"})
    recipe = recipe_from(words)["recipe"]
    recipe["item_steps"][0].pop("revision")
    assert told(apply_recipe(words, recipe)["problem"], words) == []

    # 最後にそろえた周波数を見る
    sound = with_base(based_problem(tmp_path / "audio", "audio"),
                      BASES["audio"])
    recipe = recipe_from(sound)["recipe"]
    recipe["item_steps"].insert(0, {"op": "resample", "rate": 8000})
    assert told(apply_recipe(sound, recipe)["problem"], sound) == []
    for steps in ([], None, 3, "resample", ["resample"]):
        written = copy.deepcopy(sound)
        written["data"]["recipe"] = {**recipe, "item_steps": steps}
        texts = [item["message"] for item in check(written)
                 if "「リサンプリング」を足して、「標本化の周波数」を 24000 に"
                 in item["message"]]
        assert len(texts) == 1 and "合うかを確かめられません。" in texts[0]

    # ほかにも直す所があれば, 合っていないと分かる
    written = copy.deepcopy(sound)
    written["data"]["recipe"] = {**recipe, "item_steps": [
        {"op": "pretrained_feature_extractor", "model": "someone/speech"}
    ]}
    texts = told(written, sound)
    assert len(texts) == 1 and "に合っていません。" in texts[0]


def test_table_does_not_use_base(tmp_path: Path) -> None:
    """
    表のデータでは記録を使わないので, 作り方にかかわらず使わないと伝え, 文の
    列だけを使えば文として読む表では, 列を答えるまで決めないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    plain = based_problem(tmp_path, "text_table")
    unused = "モデルなので、入れたデータでは使いません"

    def told_unused(problem: dict, kind: str) -> list[str]:
        """記録を足すと増える確認の文を返す関数"""
        return [item["message"] for item in
                check(with_base(problem, BASES[kind]))
                if item not in check(problem)]

    # 文の列だけを使う表は文として読むので, 使う
    assert told_unused(plain, "text") == []

    # 使ってよい列を答える前は, 文のモデルを使うかが決まらない
    waiting = copy.deepcopy(plain)
    del waiting["information"]["known"]
    assert not [text for text in told_unused(waiting, "text")
                if unused in text]
    assert [f"音声の{unused}" in text
            for text in told_unused(waiting, "audio")] == [True]

    # 数の列も使えば表のまま. 作り方にかかわらず伝える
    table = answer(plain, "information.columns", ["text", "size", "label"])
    table = answer(table, "information.known", ["text", "size"])
    for method in ("head", "finetune", "scratch"):
        problem = answer(table, f"{PART}.method", method)
        for kind, name in (("audio", "音声"), ("text", "文")):
            texts = told_unused(problem, kind)
            assert len(texts) == 1 and f"{name}の{unused}" in texts[0]

            # 表に学習済みのモデルの作り方が残ると学習が始まらないので, 直す所を
            # 警告で伝える
            based = with_base(problem, BASES[kind])
            found = next(item for item in check(based)
                         if item["message"] == texts[0])
            stuck = method != "scratch"
            assert found["level"] == ("warning" if stuck else "info")
            assert found["id"] == f"{PART}.method"
            assert ("作り方を「一から学習」に直してください"
                    in texts[0]) == stuck


def untyped_problem(root: Path, kind: str) -> dict:
    """
    データと, 元にするモデルの記録だけを入れ, 型も作り方も選んでいない問題を
    作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    kind: str
        データの種類

    Returns
    ----------
    problem: dict
        段の答えの無い問題の設定
    """
    problem = with_base(content_problem(kind, root), BASES[kind])
    problem["ml"]["parts"] = [{}]
    problem = answer(problem, f"{PART}.target.column", "label")

    return problem


@pytest.mark.parametrize("kind", ["audio", "image", "text"])
def test_type_keeps_base(tmp_path: Path, kind: str) -> None:
    """
    元にする公開のモデルと層を選んだ問題で型を選ぶと, 選んだ層を使う作り方が
    入り, カードにも同じ答えが出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # 記録が無ければ, 今までどおり一から学習
    problem = untyped_problem(tmp_path, kind)
    plain = apply_type(with_base(problem, None), 0, "classification")
    assert get_value(plain, f"{PART}.method") == "scratch"

    # カードの一覧と, 選んだ後の答え
    shown = {item["value"]: item["shown"] for item in part_types(problem, 0)}
    assert "作り方: 学習済みの特徴の上に頭だけ学習" in shown["classification"]
    assert "作り方: 一から学習" in shown["forecasting"]
    typed = apply_type(problem, 0, "classification")
    assert get_value(typed, f"{PART}.method") == "head"
    assert column_model_example(typed, kind) == (
        f"pretrained_layer_{kind}_classifier"
    )
    assert not [item for item in check(typed) if "使いません" in
                item["message"] or "使います" in item["message"]]

    # ほかの答えは, 記録の無い問題と同じ
    assert answer(with_base(typed, None), f"{PART}.method", "scratch") == plain

    # 型を書いていなくても, 答えが同じなら同じ型
    unnamed = copy.deepcopy(typed)
    del unnamed["ml"]["parts"][0]["type"]
    state = part_type(unnamed, 0)
    assert (state["value"], state["chosen"]) == ("classification", False)


def test_type_follows_based_method(tmp_path: Path) -> None:
    """
    記録を使う作り方ならどれでも型のままで, 使わない作り方だけが型から外れ,
    型を選び直すと使う作り方に戻ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = untyped_problem(tmp_path, "audio")
    key = f"{PART}.method"
    for method in ("head", "partial", "finetune"):
        # 型を選ぶ前に答えても, 選んだ後に直しても同じ
        early = apply_type(answer(problem, key, method), 0, "classification")
        late = answer(apply_type(problem, 0, "classification"), key, method)
        for typed in (early, late):
            assert get_value(typed, key) == method
            assert part_type(typed, 0)["changed"] == []
            again = apply_type(typed, 0, "classification")
            assert get_value(again, key) == method

    # 一から学習に直すと外れ, 選び直すと戻る
    typed = answer(apply_type(problem, 0, "classification"), key, "scratch")
    state = part_type(typed, 0)
    assert (state["value"], state["changed"]) == ("classification", [key])
    assert get_value(apply_type(typed, 0, "classification"), key) == "head"

    # 記録を使えない型に替えると, その型の作り方
    assert get_value(apply_type(typed, 0, "forecasting"), key) == "scratch"
    assert get_value(apply_type(typed, 0, "uplift"), key) == "scratch"


def test_type_ignores_unfit_base(tmp_path: Path) -> None:
    """
    記録を使えない問題では, 型の作り方が今までどおり一から学習になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    key = f"{PART}.method"

    # データの種類が違うか, 記録の形が違う
    problem = untyped_problem(tmp_path, "audio")
    broken = {**problem, "base": {"kind": "audio"}}
    for unfit in (with_base(problem, BASES["image"]), broken):
        typed = apply_type(unfit, 0, "classification")
        assert get_value(typed, key) == "scratch"

    # 数の列も使う表と, 音声のモデルを選んだ文の表
    root = tmp_path / "table"
    root.mkdir()
    texts = content_problem("text_table", root)
    table = answer(texts, "information.columns", ["text", "size", "label"])
    table = answer(table, "information.known", ["text", "size"])
    for unfit in (with_base(table, BASES["text"]),
                  with_base(texts, BASES["audio"])):
        typed = apply_type(answer(unfit, key, None), 0, "classification")
        assert get_value(typed, key) == "scratch"

    # データをまだ入れていなければ, 記録を使う作り方
    empty = with_base(new_problem("空の問題"), BASES["audio"])
    typed = apply_type(empty, 0, "classification")
    assert get_value(typed, key) == "head"


@pytest.mark.parametrize("kind, level, method", [
    ("numbers", "warning", "scratch"), ("pointcloud", "warning", "scratch"),
    ("image", "info", "scratch"), ("audio", None, "head")
])
def test_type_before_data(
    tmp_path: Path, kind: str, level: Optional[str], method: str
) -> None:
    """
    音声のモデルの記録がある問題で型を選んだ後に, 学習済みのモデルの例が無い種類
    のデータを入れると, 作り方を直すよう警告し, 型を選び直すと一から学習にな
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        後から入れるデータの種類 (numbers は数だけを並べた .npy)
    level: Optional[str]
        使わないことを伝える確認の強さ. 記録を使うなら None
    method: str
        型を選び直した後の作り方

    Returns
    ----------
    None
    """
    empty = answer(new_problem("空の問題"), "issue.kind", "build")
    empty = with_base(answer(empty, "ml.use", True), BASES["audio"])
    early = apply_type(empty, 0, "classification")
    assert get_value(early, f"{PART}.method") == "head"
    if kind == "numbers":
        pytest.importorskip("ml_eda")
        np.save(tmp_path / "numbers.npy", np.zeros((60, 5)))
        problem = attach_data(early, str(tmp_path / "numbers.npy"))
    else:
        problem = {**early, "data": content_problem(kind, tmp_path)["data"]}
    found = [item for item in check(problem)
             if "入れたデータでは使いません" in item["message"]]
    assert [item["level"] for item in found] == ([level] if level else [])
    assert [("「一から学習」に直してください" in item["message"])
            for item in found] == ([level == "warning"] if level else [])

    # 型を選び直すか, データの後に選ぶ
    typed = apply_type(problem, 0, "classification")
    assert get_value(typed, f"{PART}.method") == method
    assert part_type(typed, 0)["changed"] == []


def test_type_returns_after_another(tmp_path: Path) -> None:
    """
    文の列のほかに数の列も使う表では, 使ってよい列を聞かない型に替えてから戻
    しても, 使えない記録のための作り方を入れず, 選んだ直後に答えを直したこと
    にならないのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = based_problem(tmp_path, "text_table")
    for key, value in (("columns", ["text", "size", "label"]),
                       ("known", ["text", "size"])):
        problem = answer(problem, f"information.{key}", value)
    problem = with_base(problem, BASES["text"])
    for value in ("classification", "uplift", "classification"):
        problem = apply_type(problem, 0, value)
        assert get_value(problem, f"{PART}.method") == "scratch"
        assert part_type(problem, 0)["changed"] == []


def test_type_in_chained_problem(tmp_path: Path) -> None:
    """
    段に分けた問題では, 記録と同じ種類のデータを読む段だけが, 記録を使う作り
    方になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    chained = add_part(untyped_problem(tmp_path, "audio"), "決める")
    methods = [
        get_value(apply_type(chained, index, "classification"),
                  f"ml.parts.{index}.method") for index in (0, 1)
    ]
    assert methods == ["head", "scratch"]


def check_rates(project: Path, modelcontrol: Any) -> None:
    """
    書き出した音声の周波数が部品の受け取る周波数と違えば, 学習の前に止まり,
    レシピから分からなければ, 止まらずに伝えることを確かめる関数

    Parameters
    ----------
    project: Path
        データセットとモデルの定義 (どちらも 16000 Hz) を置いたプロジェクト
    modelcontrol: Any
        ML-ModelControl

    Returns
    ----------
    None
    """
    # 重みの無い部品の後ろにあっても, 波形を読むノードと分かる
    path = project / "models" / "model.yaml"
    good = path.read_text(encoding="utf-8")
    spec = modelcontrol.load_spec(path)
    spec["nodes"]["backbone"]["params"]["sampling_rate"] = 8000
    spec["nodes"]["same"] = {"unit": "op.Scale", "inputs": "x",
                             "params": {"factor": 1.0}}
    spec["nodes"]["backbone"]["inputs"] = "same"
    modelcontrol.dump_spec(spec, path)
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 1, done.stdout[-2000:] + done.stderr[-2000:]
    assert "データセットの音声は 16000 Hz にそろえてありますが" in done.stdout
    assert "backbone は 8000 Hz" in done.stdout
    assert [item.name for item in (project / "outputs").iterdir()] == [
        "dataset"
    ]
    path.write_text(good, encoding="utf-8")

    # そろえた手順が無ければ, 止めずに伝える
    script = load_script(project, "rates_script")
    recipe = project / "outputs" / "dataset" / "recipe.yaml"
    kept = recipe.read_text(encoding="utf-8")
    content = yaml.safe_load(kept)
    content["item_steps"] = [step for step in content["item_steps"]
                             if step["op"] != "resample"]
    for text, count in ((kept, 0),
                        (yaml.safe_dump(content, allow_unicode=True), 1)):
        recipe.write_text(text, encoding="utf-8")
        assert script.recipe_problems(path, recipe.parent, ["backbone"]) is (
            None
        )
        assert len([note for note in script.METHOD_NOTES
                    if "backbone は 16000 Hz" in note
                    and "resample の rate を 16000 に" in note]) == count
    recipe.write_text(kept, encoding="utf-8")


@pytest.mark.parametrize("kind", ["text", "image", "audio"])
def test_chosen_layer_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    選んだモデルと層を書いた問題から, 下書きのレシピで書き出し, 勧める例に
    値を入れるだけで, 選んだ層の特徴の上の頭を推論パッケージまで学習できる
    ことを確かめる関数 (PyTorch, transformers, 段階のライブラリが無ければ
    飛ばす. ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    kind: str
        データの種類

    Returns
    ----------
    None
    """
    # Hugging Face に取りに行かない設定 (学習のプロセスにも渡る)
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    eda = pytest.importorskip("ml_eda")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    saved = save_layers(tmp_path, transformers, kind)

    # 問題の設定の段階: 手元に保存したモデルの 2 番目の層
    problem = with_base(based_problem(tmp_path, kind),
                        {"kind": kind, "name": str(saved), "layer": 2})
    project = tmp_path / "project"
    make_project(problem, project)

    # データの分析の段階: 下書きのまま書き出す (小さなモデルが読める文の
    # 長さだけ合わせる)
    start = recipe_from(problem)
    recipe, load = start["recipe"], start["load"]
    if kind == "text":
        recipe["item_steps"][0]["length"] = LENGTH
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe, place)
    inputs = eda.model_inputs(place)

    # モデルの作成・選定の段階: 勧める例に, 値と特徴の数とデータの形を入れる
    spec = modelcontrol.load_example(column_model_example(problem, kind))
    for node, values in example_params(problem, kind).items():
        spec["nodes"][node]["params"].update(values)
    spec["nodes"]["norm"]["params"]["num_features"] = HIDDEN
    spec["nodes"]["head"]["params"].update(in_features=HIDDEN,
                                           out_features=inputs["outputs"])
    assert list(spec["inputs"]) == [
        item["name"] for item in inputs["inputs"]
    ] or len(spec["inputs"]) == 1
    for name, item in zip(spec["inputs"], inputs["inputs"]):
        spec["inputs"][name]["shape"] = [2, *item["shape"][1:]]
    path = project / "models" / "model.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, path)

    if kind == "audio":
        check_rates(project, modelcontrol)

    # 1 エポックで推論パッケージまで. 本体は読んだ重みのまま
    done = run_train(project, "trainer.epochs=1")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*/final_model.pt"))
    assert len(runs) == 1
    assert (runs[0].parent / "inference" / "inference.yaml").is_file()
    final = torch.load(runs[0], weights_only=True)
    body = transformers.AutoModel.from_pretrained(saved)
    assert all(
        torch.equal(final[f"nodes.backbone.body.model.{key}"], value)
        for key, value in body.named_parameters()
    )
