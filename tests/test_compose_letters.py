"""
表の文の列を公開の文のモデルに渡す式の, 行の読み取り, 直す所の伝え方, レシピの下書
きを確認し, 画像と文を結び付ける課題と, 表の文から数を求める課題を学習の終わりまで
通すテスト. 本物の重みは読まず, 重みが乱数の小さなモデルを使う
"""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from composed import composed
from looking import save_reader, write_captions
from ml_quest import (
    answer, apply_recipe, check, make_project, next_steps, recipe_from,
    record_project
)
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_guide import known_names
from ml_quest.compose_letters import token_step
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import network_rows
from ml_quest.questions import PART
from shared import export_dataset

# 学習まで通すのに要るもの (CI の train のジョブで入れる)
TRAINING = ("torch", "transformers", "PIL.Image", "ml_eda",
            "ml_found.compose", "ml_modelcontrol")

# 日本語も読める公開の文のモデルと, 文の前に決まった言葉を付けるモデル
READER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ASKING = "intfloat/multilingual-e5-small"

# 画像と, 一緒に置いた表の列 (説明は文, 明るさは数)
SHAPES = {"image": [3, 8, 8], "明るさ": [1]}
TRAITS = {
    "image": {"shape": [3, 8, 8]},
    "明るさ": {"shape": [1], "column": "明るさ", "beside": True},
    "説明": {"text": True, "column": "説明", "beside": True, "longest": 10,
             "different": 900, "alike": 0.0001}
}
LINKED = "G: モデル image -> 4\nH: モデル t -> 4\nt = T(説明)"
PAIR = "組: nce(G(image), H(t), temperature=0.07)"


def test_texts_are_read() -> None:
    """
    文のモデルに文の列を渡すと, 1 件に 1 本の特徴になる. 重みは配られたまま使う
    """
    reading = read_compose(f"T: 学習済みのモデル {READER}\n{LINKED}", PAIR, None,
                           SHAPES, traits=TRAITS)
    assert reading.faults == reading.notes == []
    assert reading.networks["T"] == {"pretrained": READER, "reads": "text"}
    assert compose_config(reading)["models"]["T"] == {"frozen": True}
    assert token_step(reading, "説明の文") == {
        "op": "pretrained_tokenizer", "model": READER, "length": 16
    }


@pytest.mark.parametrize(("option", "terms", "words"), [
    ("", "a: mean(T(image)^2)",
     "T は文のモデルなので、image は渡せません。渡せるのは、文字の列を 1 つだけ"
     "です: 説明。"),
    (", LoRA 8", "a: mean(T(説明)^2)", "文のモデルなので、LoRA は足せません。"),
    # 文の中身は, モデルに渡さずには計算できない
    ("", "a: mean(説明)", f"「T: 学習済みのモデル {READER}」の行を足して、式では "
                          "T(説明) と書いてください。"),
    ("", "a: mean(G(説明)^2)", "式では T(説明) と書いてください。")
])
def test_faults_of_text_model(option: str, terms: str, words: str) -> None:
    """
    文のモデルと文の列の使い方の間違いは, 書き出す前に, 直し方を伝える
    """
    faults = read_compose(
        f"T: 学習済みのモデル {READER}{option}\nG: モデル image -> 1",
        f"{terms} + mean(G(image)^2)", None, SHAPES, traits=TRAITS
    ).faults
    assert words in faults[0].sentence


def test_same_texts_are_asked() -> None:
    """
    同じ文が何度も出てくる列を nce に使うと, 正しく学べても 0 まで下がらないことを
    伝える. 伝えた通りに書き直すと, 直す所も確認を求める所も無くなる. 同じ文が少な
    ければ, 何も伝えない
    """
    names = [f"{index} 番の色" for index in range(6)]
    again = {"kinds": 6, "names": names, "shape": [1], "column": "説明",
             "beside": True, "longest": 6, "different": 6, "alike": 0.17}
    given = {"data": {**SHAPES, "説明": [1]},
             "traits": {**TRAITS, "説明": again}}
    lines = f"T: 学習済みのモデル {READER}\n{LINKED}"
    note, = read_compose(lines, PAIR, None, **given).notes
    assert "同じ文が何度も出てきます (違う文は 6 種類)" in note.sentence
    assert "組 は 0 まで下がりません" in note.sentence
    rare = {**given, "traits": {**TRAITS, "説明": {**again, "alike": 0.004}}}
    assert read_compose(lines, PAIR, None, **rare).notes == []

    # 「式で使うもの」に足す 4 行と, 書き直した 1 行
    *added, fixed = [part.split("」")[0]
                     for part in note.sentence.split("「")[-5:]]
    assert added[0] == "前 = G(image)" and added[1] == "後 = H(t)"
    reading = read_compose("\n".join([lines, *added]), fixed, None, **given)
    assert reading.faults == reading.notes == []


def picture_problem(root: Path, place: str, count: int = 48) -> dict:
    """
    画像と, 画像ごとの文を入れて, 結び付ける式に答えた問題の設定を作る関数

    Parameters
    ----------
    root: Path
        画像を書く場所
    place: str
        文のモデルの名前か, 重みのフォルダ
    count: int = 48
        画像の数 (文は 12 種類なので, 12 までなら同じ文が無い)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    write_captions(root / "pictures", count)
    problem = composed("squeeze", root / "pictures", root / "copies")
    for part, text in {
        "names": f"T: 学習済みのモデル {place}\n{LINKED}", "terms": PAIR,
        "measures": None, "uses": "画像の特徴: G(image)\n文の特徴: H(t)"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


def test_texts_become_tokens(tmp_path: Path) -> None:
    """
    文の列は, モデルの区切り方で番号の並びにする入力データとしてレシピに入る. 使える名前
    の一覧と, 次にすることの文にも出る. 決まった言葉を付けて学習したモデルでは, そ
    の言葉も付ける
    """
    problem = picture_problem(tmp_path, READER, 12)
    step = {"op": "pretrained_tokenizer", "model": READER, "length": 16}
    start = recipe_from(problem)
    assert start["recipe"]["materials"] == [
        {"name": "text", "kind": "text", "column": "説明",
         "item_steps": [step]}
    ]
    assert "長すぎる文は後ろを切り" in "".join(start["notes"])
    assert "入力データに、文の列 説明 (名前は text) を足してください" in "".join(
        item["text"] for item in next_steps(problem)
    )
    assert next(
        item["text"] for item in known_names(problem) if item["name"] == "説明"
    ).endswith("公開の文のモデルに渡す (例: T(説明))")
    assert not [item for item in check(problem) if item["level"] == "error"]

    # 別のモデルの区切り方で番号にすると, 止まらずに意味の無い特徴になる
    recipe = start["recipe"]
    assert apply_recipe(problem, recipe)["conflicts"] == []
    recipe["materials"][0]["item_steps"] = [{**step, "model": ASKING}]
    assert f"モデルに {READER} を選んで" in apply_recipe(
        problem, recipe
    )["conflicts"][0]["message"]
    recipe["materials"] = []
    assert "文の列「説明」を選んで" in apply_recipe(
        problem, recipe
    )["conflicts"][0]["message"]

    asking = answer(problem, f"{PART}.compose.names",
                    f"T: 学習済みのモデル {ASKING}\n{LINKED}")
    start = recipe_from(asking)
    assert start["recipe"]["materials"][0]["item_steps"] == [
        {**step, "model": ASKING, "length": 24, "prefix": "query: "}
    ]
    assert "「passage: 」に変えてください" in "".join(start["notes"])
    row = network_rows(asking, read_composed(asking))["T"]
    assert row["reads"] == "text"


def trained(problem: dict, project: Path, *changes: str) -> Path:
    """
    書き出したプロジェクトを学習し, 結果のフォルダを返す関数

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
        結果のフォルダ
    """
    make_project(problem, project)
    export_dataset(problem, project)
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu", *changes],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
    run = next((project / "outputs/compose").glob("*/*"))

    return run


def test_train_links_pictures_and_texts(tmp_path: Path) -> None:
    """
    画像と文を結び付ける学習が, 問いの答えだけで終わりまで通る. 推論の段階では, 新
    しい文だけと, 新しい画像だけのどちらを渡しても特徴を計算でき, 合う組が近い
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    texts = write_captions(tmp_path / "new")
    place = save_reader(tmp_path / "reader", texts)
    problem = picture_problem(tmp_path, str(place))

    # 学習率を 0.02 まで上げると, 始めの値によっては特徴を見分けないまま終わる
    run = trained(problem, tmp_path / "project", "trainer.epochs=300",
                  "optimizer.params.lr=0.005")

    # 違う文は違う番号の並びになり, 同じ文は同じ並びになる
    place = record_project(problem, tmp_path / "project")["project"]["dataset"]
    dataset = pytest.importorskip("ml_eda").load_dataset(place)
    numbers = {tuple(row.ravel().tolist()) for split in ("train", "valid")
               for row in np.asarray(dataset.materials(split)["text"])}
    assert len(numbers) == len({*texts})
    pictures, words = [run / "inference" / name for name in ("1", "2")]
    assert inference.describe_bundle(words)["features"] == ["説明"]
    for file in (tmp_path / "new").glob("metadata.csv"):
        file.unlink()
    seen = inference.predict(pictures, tmp_path / "new")
    said = inference.predict(words, pd.DataFrame({"説明": texts[:12]}))
    assert {*seen["status"], *said["status"]} == {"ok"}

    # 向きの近さが一番大きい画像は, その文を付けた画像と同じ色と場所
    sides = []
    for table in (said, seen):
        values = table[[name for name in table if "の特徴" in str(name)]]
        values = values.to_numpy(dtype=float) if len(values.columns) else (
            np.stack([*table["output"]])
        )
        sides.append(values / np.linalg.norm(values, axis=1, keepdims=True))
    best = np.argmax(sides[0] @ sides[1].T, axis=1)
    found = [texts[index] == text for index, text in zip(best, texts)]

    # 文は 12 種類なので, でたらめに選ぶと 0.08 ほどになる
    assert np.mean(found) >= 0.75


def test_train_texts_in_a_table(tmp_path: Path) -> None:
    """
    画像の無い表でも, 文の列から数を求めるモデルを学習できる. 文の無い行は除く
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    words = {"とても重い": 3.0, "少し重い": 2.0, "軽い": 1.0}
    texts = [f"{word}箱 {index}" for index in range(20) for word in words]
    lengths = np.linspace(1, 2, 60)
    table = pd.DataFrame({
        "説明": texts, "長さ": lengths,
        "力": lengths * np.tile([*words.values()], 20)
    })
    table.loc[5, "説明"] = None
    table.to_csv(tmp_path / "boxes.csv", index=False)
    place = save_reader(tmp_path / "reader", texts)
    problem = composed("squeeze", tmp_path / "boxes.csv", tmp_path / "copies")
    for part, text in {
        "names": f"T: 学習済みのモデル {place}\nF: モデル t, 長さ -> 1\n"
                 "t = T(説明)",
        "terms": "合わせる: mse(F(t, 長さ), 力)",
        "measures": "差 (小さいほど良い): mse(F(t, 長さ), 力)",
        "uses": "押す力: F(t, 長さ)"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    run = trained(problem, tmp_path / "project", "trainer.epochs=300",
                  "optimizer.params.lr=0.005")
    rows = inference.predict(run / "inference/1", table[["説明", "長さ"]])
    assert [*rows["status"]].count("skipped") == 1
    kept = rows["status"] == "ok"
    gap = np.abs(rows["押す力"][kept].astype(float) - table["力"][kept])
    assert gap.mean() < np.abs(table["力"] - table["力"].mean()).mean() / 2


def test_train_texts_with_next_rows(tmp_path: Path) -> None:
    """
    文の列と回の列のある普通の表で, 文の特徴と次の行の値を一緒に使える. 回の最後の
    行は次の行が無いので除き, 回をまたいだ行は組にしない
    """
    for module in TRAINING:
        pytest.importorskip(module)
    moves = {"右へ速く": 2.0, "右へ": 1.0, "止まる": 0.0, "左へ": -1.0}
    rng = np.random.default_rng(0)
    rows = []
    for run in range(24):
        place = rng.uniform(-50, 50)
        for step in range(6):
            word = str(rng.choice([*moves]))
            rows.append((run, step, f"{word}動く {step}", place))
            place += moves[word]
    table = pd.DataFrame(rows, columns=["回", "番", "指示", "位置"])
    table.to_csv(tmp_path / "moves.csv", index=False)
    reader = save_reader(tmp_path / "reader", table["指示"])
    problem = composed("squeeze", tmp_path / "moves.csv", tmp_path / "copies")
    for part, text in {
        "names": f"T: 学習済みのモデル {reader}\nW: モデル t -> 1\nt = T(指示)\n"
                 "次の位置: 位置 の次の行, 回 ごと",
        "terms": "合わせる: mse(W(t), 次の位置 - 位置)",
        "measures": "差 (小さいほど良い): mse(W(t), 次の位置 - 位置)",
        "uses": "進む長さ: W(t)"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    reading = read_composed(problem)
    assert reading.faults == reading.notes == []
    run = trained(problem, tmp_path / "project", "trainer.epochs=200",
                  "optimizer.params.lr=0.02")

    # 1 回 6 行のうち, 次の行のある 5 行だけが残る
    place = record_project(problem, tmp_path / "project")["project"]["dataset"]
    dataset = pytest.importorskip("ml_eda").load_dataset(place)
    kept = [len(dataset.materials(split)["text"])
            for split in ("train", "valid", "test")]
    assert sum(kept) == 24 * 5 and min(kept) > 0
    said = pytest.importorskip("ml_inference").predict(
        run / "inference/1", pd.DataFrame({
            "指示": [f"{word}動く 1" for word in moves]
        })
    )
    assert np.abs(said["進む長さ"] - [*moves.values()]).max() < 0.5
