"""
動き方を決める課題で, 課題の形の答えから入れる式の例と, その案内を確認するテス
ト. 例の列の名前のままの表なら, 欄に何も書かずに学習まで通る
"""

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from composed import PART
from ml_quest import (
    COMPOSE, answer, attach_data, get_value, new_problem, questions
)
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_motion_drafts import MOTION_DRAFTS
from ml_quest.compose_role import compose_faults, compose_notes
from ml_quest.support import SOLVED, form_support
from test_compose_rows import train
from test_compose_training import TRAINING

# 例の表の列の名前から, 1 件の形
COLUMNS = {name: [1] for name in ("回", "位置", "速さ", "力", "行動", "報酬")}

# 写真を見て動く例の, 写真のフォルダと表の列の名前から, 1 件の形
SHOTS = {"image": [3, 24, 24], **{name: [1] for name in (
    "肩の角度", "肘の角度", "肩の操作", "肘の操作"
)}}

# 例の名前から, その例が入る課題の形の答え
FORMS = {
    "rewards": {"clues": ["reward"]},
    "choices": {"clues": ["reward"], "shapes": ["class"]},
    "model": {"clues": ["reward", "self"]},
    "world": {"clues": ["self"], "keeps": ["foundation"],
              "shapes": ["environment"]},
    "imitation": {"clues": ["human"]},
    "pictures": {"clues": ["human"], "materials": ["image", "series"]},
    "plan": {"clues": ["formula"], "keeps": ["solution"],
             "materials": ["model"]},
    "path": {"clues": ["formula"], "keeps": ["solution"],
             "materials": ["rules"]},
}


def shaped(**form: list) -> dict:
    """
    動かした記録から動き方を決める課題の形に答えた, 問題の設定を作る関数

    Parameters
    ----------
    form: list
        部品の名前 (keeps, clues など) から答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("x"), "issue.kind", "build")
    problem = answer(problem, "ml.use", True)
    for axis, values in {"keeps": ["behavior"], "materials": ["trajectory"],
                         "shapes": ["motion"], **form}.items():
        problem = answer(problem, f"{PART}.{axis}", values)

    return problem


def written_of(problem: dict) -> dict[str, Optional[str]]:
    """
    式の 4 つの欄の中身を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    written: dict[str, Optional[str]]
        欄の名前から, 今の答え
    """
    written = {name: get_value(problem, f"{PART}.compose.{name}")
               for name in FIELDS}

    return written


def write_records(root: Path, kind: str) -> Path:
    """
    例と同じ列の名前で, 台車を何回も動かした記録の表を書く関数

    Parameters
    ----------
    root: Path
        表を書く場所
    kind: str
        例の名前. imitation は良い動かし方の記録, choices は 3 つの力から番号で
        選んだ記録, ほかは毎回でたらめに力を選んだ記録にする

    Returns
    ----------
    path: Path
        表の場所 (1 行が 0.1 秒)
    """
    dice = np.random.default_rng(0)
    rows = []
    for run in range(20):
        place, speed = dice.uniform(-2, 2, 2)
        for _ in range(40):
            pick = int(dice.integers(3))
            force = {"imitation": -0.9 * place - 1.7 * speed,
                     "choices": 2.0 * (pick - 1)}.get(kind,
                                                      dice.uniform(-3, 3))
            cost = place ** 2 + speed ** 2 + force ** 2
            rows.append((run, place, speed, force, pick, -cost))
            place, speed = place + 0.1 * speed, speed + 0.1 * force
    path = root / "records.csv"
    pd.DataFrame(rows, columns=list(COLUMNS)).to_csv(path, index=False)

    return path


def write_shots(root: Path) -> Path:
    """
    写真ごとの関節の角度と操作の表を置いた, 写真のフォルダを作る関数

    Parameters
    ----------
    root: Path
        フォルダを作る場所

    Returns
    ----------
    folder: Path
        写真のフォルダ
    """
    image = pytest.importorskip("PIL.Image")
    dice, rows = np.random.default_rng(0), []
    folder = root / "shots"
    folder.mkdir()
    for number in range(40):
        red, *angles = dice.uniform(0, 1, 3)
        name = f"{number:02}.png"
        image.new("RGB", (24, 24), (int(red * 255), 80, 80)).save(
            folder / name
        )
        rows.append((name, *angles, red - angles[0], red - angles[1]))
    pd.DataFrame(rows, columns=["file_name", *list(SHOTS)[1:]]).to_csv(
        folder / "metadata.csv", index=False
    )

    return folder


def finished(problem: dict) -> dict:
    """
    残りの必須の問いに答え, 答え残しが無いことを確認する関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    problem: dict
        必須の問いに全て答えた問題の設定
    """
    for key, value in (
        ("issue.pain", "動き方を決めたい。"), (f"{PART}.what", "動き方"),
        (f"{PART}.baseline", "今の動かし方"),
        ("verification.success", "今の動かし方より良い")
    ):
        problem = answer(problem, key, value)
    assert [item["id"] for item in questions(problem) if item["applies"]
            and item["required"] and not item["answered"]] == []

    return problem


@pytest.mark.parametrize("kind", list(MOTION_DRAFTS))
def test_draft_is_correct(kind: str) -> None:
    """
    入れる式の例は, そのままで直す所も, 確認を求める所も無い
    """
    reading = read_compose(
        **{name: MOTION_DRAFTS[kind][name] for name in FIELDS},
        data=None if kind in SOLVED else (
            SHOTS if kind == "pictures" else COLUMNS
        )
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert [note.sentence for note in reading.notes] == []


def test_success_reward_is_told() -> None:
    """
    報酬の付いた記録の例には, 成功した行にだけ報酬が付く記録での書き替え方を伝
    える. そのとおりに書き替えた式には, 直す所も, 確認を求める所も無い
    """
    problem = answer(shaped(**FORMS["rewards"]), f"{PART}.role", COMPOSE)
    told = next(text for text in form_support(problem)["next"]
                if text.startswith("成功した行にだけ"))
    named, before, after = re.findall("「(.+?)」", told)
    before, after = before.removesuffix("(…)"), after.removesuffix("(…)")
    draft = MOTION_DRAFTS["rewards"]
    assert before in draft["terms"]
    reading = read_compose(**{
        **draft, "names": f"{draft['names']}\n{named}",
        "terms": draft["terms"].replace(before, after)
    }, data=COLUMNS)
    assert reading.faults == reading.notes == []
    assert "成功した行にだけ" not in "".join(
        form_support(shaped(**FORMS["model"]))["next"]
    )


@pytest.mark.parametrize(("kind", "form"), [
    *FORMS.items(),
    ("rewards", {"clues": ["reward", "experiment"], "materials": ["table"],
                 "shapes": ["value"]}),
    ("rewards", {"clues": ["reward"], "keeps": ["behavior", "model"]}),
    ("path", {"clues": ["unlearned"], "keeps": ["solution"],
              "materials": ["rules"]}),
])
def test_motion_is_guided_to_formulas(kind: str, form: dict) -> None:
    """
    合う雛形の無い動きの課題は, 式で組み立てる役割と, 答えに合う例になる. 実演
    をまねる課題は雛形が合うので, 式で組み立てることを選んだときだけ例が入る
    """
    problem = shaped(**form)
    told = {"imitation": "動きのモデルも学び",
            "pictures": "モデルの定義も自動で決まる式の例"}.get(kind)
    if told:
        assert get_value(problem, f"{PART}.role") == "predict"
        assert set(written_of(problem).values()) == {None}
        support = form_support(problem)
        assert support["status"] == "ready"
        assert any(told in note for note in support["notes"])
        problem = answer(problem, f"{PART}.role", COMPOSE)
    assert get_value(problem, f"{PART}.role") == COMPOSE
    assert written_of(problem) == MOTION_DRAFTS[kind]
    support = form_support(problem)
    assert (support["status"], support["needs"]) == ("partial", [])
    assert support["text"].endswith("学習のコードを組み立てます。")
    assert "例を入れました" in support["next"][0]
    assert all(text.endswith("。") for text in support["next"])


@pytest.mark.parametrize("form", [
    {"clues": ["reward"], "materials": ["trajectory", "environment"]},
    {"clues": ["reward"], "materials": ["image"]},
    {"clues": ["reward"], "shapes": ["order"]},
    {"clues": ["reward"], "keeps": ["solution"]},
    {"clues": ["reward", "量"]},
    {"clues": ["labels"], "keeps": ["foundation"], "materials": ["table"],
     "shapes": ["value"]},
])
def test_other_forms_have_no_draft(form: dict) -> None:
    """
    試せる環境がある課題, 画像を見て報酬から学ぶ課題, 順番を決める課題, 自分の
    言葉の手がかりがある課題には, 式で組み立てることを選んでも例を入れない
    """
    problem = shaped(**form)
    assert get_value(problem, f"{PART}.role") != COMPOSE
    assert set(written_of(problem).values()) == {None}
    chosen = answer(problem, f"{PART}.role", COMPOSE)
    assert set(written_of(chosen).values()) == {None}


def test_draft_follows_answers() -> None:
    """
    手を入れていない例は, 答え直すと 4 つの欄とも入れ替わり, 合わなくなれば消え
    る. 書き替えた式と, 例より前に書いた調べたい値は残る
    """
    problem = shaped(**FORMS["rewards"])
    again = answer(problem, f"{PART}.clues", ["reward", "self"])
    assert written_of(again) == MOTION_DRAFTS["model"]
    image = answer(problem, f"{PART}.materials", ["image"])
    assert set(written_of(image).values()) == {None}
    own = answer(problem, f"{PART}.compose.uses", "良さ: Q(今, 力)")
    later = answer(own, f"{PART}.clues", ["reward", "self"])
    assert written_of(later) == written_of(own)
    assert not any("例を入れました" in text
                   for text in form_support(later)["next"])
    first = answer(image, f"{PART}.role", COMPOSE)
    first = answer(first, f"{PART}.compose.uses", "良さ: Q(今, 力)")
    first = answer(first, f"{PART}.materials", ["trajectory"])
    assert written_of(first) == {
        **dict.fromkeys(FIELDS), "uses": "良さ: Q(今, 力)"
    }


def test_records_without_environment_are_told() -> None:
    """
    環境の要る雛形に近い課題でも, 記録だけから学ぶなら式の例があると伝える
    """
    support = form_support(shaped(clues=["reward"], shapes=["order"],
                                  materials=["table"]))
    assert "「式で組み立てる」に式の例があります" in support["text"]


@pytest.mark.parametrize("kind", [
    kind for kind in MOTION_DRAFTS if kind != "plan"
])
def test_draft_is_trained(kind: str, tmp_path: Path) -> None:
    """
    課題の形に答えてデータを入れるだけで, 欄に何も書かずに学習の終わりまで通る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = shaped(**FORMS[kind])
    problem = answer(problem, f"{PART}.role", COMPOSE)
    if kind != "path":
        place = write_shots(tmp_path) if kind == "pictures" else (
            write_records(tmp_path, kind)
        )
        problem = attach_data(problem, str(place),
                              copy_to=str(tmp_path / "copies"))
    problem = finished(problem)
    assert compose_faults(problem) == compose_notes(problem) == []
    _, measures = train(problem, tmp_path, "trainer.epochs=2")
    assert measures and all(map(np.isfinite, measures.values()))


def test_planning_is_told_after_world() -> None:
    """
    動きのモデルを学ぶ課題の案内に出る答えを選ぶと, 計画の式の例が入る
    """
    learned = answer(shaped(**FORMS["world"]), f"{PART}.role", COMPOSE)
    told = "".join(form_support(learned)["next"])
    assert "「良い解」" in told and "「学習済みのモデル」" in told
    assert "「動作の系列」" in told
    planned = answer(shaped(**FORMS["plan"]), f"{PART}.role", COMPOSE)
    assert get_value(planned, f"{PART}.shapes") == ["motion"]
    assert written_of(planned) == MOTION_DRAFTS["plan"]


def test_learned_model_plans(tmp_path: Path) -> None:
    """
    記録から学んだ動きのモデルを, 重みの場所を書くだけで計画に使える. 求めた操
    作で台車を本物の式で動かすと, 何もしないときより目標に近付く
    """
    for module in TRAINING:
        pytest.importorskip(module)
    learned = answer(shaped(**FORMS["world"]), f"{PART}.role", COMPOSE)
    learned = attach_data(learned, str(write_records(tmp_path, "world")),
                          copy_to=str(tmp_path / "copies"))
    train(finished(learned), tmp_path / "learned", "trainer.epochs=30")
    weights = next((tmp_path / "learned").rglob("final_model.pt"))
    problem = answer(shaped(**FORMS["plan"]), f"{PART}.role", COMPOSE)
    names = written_of(problem)["names"]
    assert "重み outputs/final_model.pt" in names

    # 短い時間で解くために, 3 秒分だけを計画する
    problem = answer(problem, f"{PART}.compose.names", names.replace(
        "outputs/final_model.pt", str(weights)
    ).replace("60", "30") + "\n本物: 30 回, 始め 始めの状態, 次 本物 @ [[1, 0],"
        " [0.1, 1]] + 操作[step] * [[0, 0.1]]")
    problem = answer(problem, f"{PART}.compose.measures",
                     "本物で着いた先: norm(本物[-1])")
    _, measures = train(finished(problem), tmp_path / "plan",
                        "optimizer.params.lr=0.02", "trainer.epochs=10")

    # 何もしないと, 速さ -0.5 のまま位置 -0.7 まで進み, 大きさは 0.86 になる
    assert measures["本物で着いた先"] < 0.3
