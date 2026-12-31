"""
動き方や言語モデルの課題の答えで入った式の例を, 入れたデータに合う例に替えるテスト
"""
from pathlib import Path
from typing import Optional

import pytest

from composed import PART
from looking import write_sounds
from ml_quest import (
    COMPOSE, answer, attach_data, check, new_problem, reread_data,
    stale_reading
)
from ml_quest.compose_motion_drafts import MOTION_DRAFTS
from ml_quest.form import motion_kind
from ml_quest.problem import form_answers, get_value
from ml_quest.questions import SOUGHT_COLUMN
from ml_quest.support import form_support
from test_array_actions import LOG, drafted, origins, placed
from test_array_tables import trained
from test_compose_motion import FORMS, write_records, write_shots, written_of
from test_compose_training import TRAINING

np = pytest.importorskip("numpy")

# 答えに合う式の例が, 表の列を使う課題の形の答え
TABLED = {name: FORMS[name] for name in (
    "rewards", "choices", "model", "world", "imitation", "pictures"
)} | {"language": {"keeps": ["answers"], "materials": ["text"],
                   "shapes": ["text"], "clues": ["labels"]}}

# 答える順. 問いごとに, 答えていれば読み直す
AXES = ("keeps", "materials", "shapes", "clues")

# 場から場を求める計算と, 名前に手がかりの無い 2 つの場
FIELDS = {"inputs": (8, 8), "targets": (8, 8)}
UNNAMED = {"stress": (8, 8), "shape": (8, 8)}


def formed(form: Optional[dict], problem: Optional[dict] = None) -> dict:
    """
    課題の形と, 式で組み立てることに答えた問題の設定を作る関数

    Parameters
    ----------
    form: Optional[dict]
        部品の名前から答え (None なら, 残したいものにだけ答える)
    problem: Optional[dict] = None
        答える前の問題の設定 (データを入れてあれば, 答えるたびに読み直す. None なら
        新しく作る)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = problem or answer(new_problem("腕の動き"), "ml.use", True)
    chosen = {"keeps": ["behavior"]} if form is None else {
        "keeps": ["behavior"], "materials": ["trajectory"],
        "shapes": ["motion"], **form
    }
    for axis in (*AXES, "role"):
        value = COMPOSE if axis == "role" else chosen.get(axis)
        if value is None or get_value(problem, f"{PART}.{axis}") == value:
            continue
        problem = answer(problem, f"{PART}.{axis}", value)
        if stale_reading(problem):
            problem = reread_data(problem)

    return problem


def faults(problem: dict) -> list[str]:
    """
    式の 4 つの欄の直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    messages: list[str]
        画面の文
    """
    messages = [item["message"] for item in check(problem)
                if item["level"] == "error" and ".compose." in item["id"]]

    return messages


@pytest.mark.parametrize("name", TABLED)
@pytest.mark.parametrize("shapes, target", [
    (LOG, "actions"), (FIELDS, "targets"), (UNNAMED, "shape")
])
def test_arrays_replace_table_drafts(
    tmp_path: Path, name: str, shapes: dict, target: str
) -> None:
    """
    表の列を使う例が先に入っていても, 配列を入れると, 材料などに答えないときと同じ
    例に替わる. データを先に入れても, 後で答え直しても同じ
    """
    source = str(placed(tmp_path, shapes, "npz"))
    plain = attach_data(formed(None), source)
    before = formed(TABLED[name])
    assert None not in list(written_of(before).values())[:2]

    problem = attach_data(before, source)
    assert origins(problem)["target"] == target
    assert written_of(problem) == written_of(plain)
    assert faults(problem) == []
    blank = answer(new_problem("腕の動き"), "ml.use", True)
    later = formed(TABLED[name], attach_data(blank, source))
    again = answer(problem, f"{PART}.materials", ["experiment"])
    again = answer(again, f"{PART}.materials",
                   get_value(before, f"{PART}.materials"))
    for other in (later, again):
        assert written_of(other) == written_of(plain)
        assert origins(other) == origins(plain)


@pytest.mark.parametrize("name", TABLED)
def test_written_formulas_are_kept(tmp_path: Path, name: str) -> None:
    """
    例を 1 行でも書き替えていれば, 配列を入れても, 外しても消さない
    """
    before = formed(TABLED[name])
    key = f"{PART}.compose.names"
    before = answer(before, key, f"{get_value(before, key)}\n幅 = 2")
    problem = attach_data(before, str(placed(tmp_path, LOG, "npz")))
    assert written_of(problem) == written_of(before)
    problem = answer(problem, "data.source", None)
    assert written_of(problem) == written_of(before)


@pytest.mark.parametrize("name", TABLED)
def test_removed_data_restores_draft(tmp_path: Path, name: str) -> None:
    """
    配列を外すと, 前の答えに合う例に戻る. 続けて表を入れても, 配列の例は残らない
    """
    before = formed(TABLED[name])
    problem = attach_data(before, str(placed(tmp_path, LOG, "npz")))
    problem = answer(problem, "data.source", None)
    assert written_of(problem) == written_of(before)
    problem = attach_data(problem, str(write_records(tmp_path, name)))
    assert written_of(problem) == written_of(before)


def test_solving_drafts_do_not_need_data(tmp_path: Path) -> None:
    """
    記録を使わない例は, 配列を入れても替わらず, 直す所も無い
    """
    source = str(placed(tmp_path, LOG, "npz"))
    for name in ("plan", "path"):
        problem = attach_data(formed(FORMS[name]), source)
        assert written_of(problem) == MOTION_DRAFTS[name]
        assert faults(problem) == []


def test_photo_draft_is_kept_for_photos(tmp_path: Path) -> None:
    """
    写真では写真を見る例だけを残し, 表の列だけを使う例は残さない. 音では, 写真を見
    る例も残さない. 求めたい列に答えると, その列を求める例に替わる
    """
    photos, sounds = str(write_shots(tmp_path)), str(write_sounds(tmp_path))
    problem = attach_data(formed(FORMS["pictures"]), photos)
    assert written_of(problem) == MOTION_DRAFTS["pictures"]
    assert faults(problem) == []
    for name, source in (("imitation", photos), ("pictures", sounds)):
        other = attach_data(formed(FORMS[name]), source)
        assert set(written_of(other).values()) == {None}

    asked = answer(problem, SOUGHT_COLUMN, "肩の操作")
    names = get_value(asked, f"{PART}.compose.names")
    assert "肩の操作" in names and faults(asked) == []
    assert written_of(asked) != written_of(problem)


def test_first_reading_as_table_does_not_hide_action(tmp_path: Path) -> None:
    """
    表として読んだ後に, 波形などの材料に答えて配列として読み直しても, 動作を仮に求
    める. データを後に入れたときと同じ例になる
    """
    form = {"keeps": ["answers"], "materials": ["wave"], "shapes": ["map"],
            "clues": ["simulation"]}
    source = str(placed(tmp_path, LOG, "npz"))
    blank = answer(new_problem("腕の動き"), "ml.use", True)
    problem = formed(form, attach_data(blank, source))
    assert origins(problem) == {"array": "observations", "target": "actions"}
    assert written_of(problem) == written_of(attach_data(formed(form), source))


def test_guides_follow_data(tmp_path: Path) -> None:
    """
    配列の例に替わった課題では, 表の列の書き替え方を案内しない
    """
    before = formed(FORMS["imitation"])
    assert "例を入れました" in form_support(before)["next"][0]
    problem = attach_data(before, str(placed(tmp_path, LOG, "npz")))
    assert motion_kind(form_answers(problem)) == "imitation"
    support = form_support(problem)
    assert support["next"] == [
        "残りの問いに答えると、学習のコードを書き出せます。"
    ]
    assert drafted(problem)[0].startswith("# 入れた配列に合わせてあります")


def test_arm_is_trained_after_motion_answers(tmp_path: Path) -> None:
    """
    実演をまねると答えてから腕の記録を入れても, 例のまま学習し, 新しい観測から動作を
    求められる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    numbers = np.random.default_rng(0)
    states = numbers.normal(size=(400, 4)).astype("float32")
    actions = np.tanh(states @ numbers.normal(size=(4, 2))).astype("float32")
    source = tmp_path / "log/arm.npz"
    source.parent.mkdir()
    np.savez(source, observations=states[:360], actions=actions[:360],
             rewards=states[:360, 0])
    problem = attach_data(formed(FORMS["imitation"]), str(source))
    np.savez(tmp_path / "new.npz", observations=states[360:])
    made = trained(problem, tmp_path, "new.npz").reshape(40, 2)
    error = np.abs(made - actions[360:]).mean()
    assert error < 0.5 * np.abs(actions[360:] - actions[:360].mean(0)).mean()
