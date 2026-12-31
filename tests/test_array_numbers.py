"""
1 件に 1 つの値 (ロボットの動作の番号など) を, 求めたい配列に選べることのテスト
"""
import copy
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    answer, attach_data, check, questions, reread_data, stale_reading
)
from ml_quest.array_sets import sets_record
from ml_quest.place_kinds import AMOUNTS, CLASSES, value_integers
from ml_quest.problem import get_value
from ml_quest.questions import (
    INTEGERS, INTEGERS_TITLE, SOUGHT, SOUGHT_TITLE
)
from test_array_actions import WAYS, drafted, made_before, origins, placed
from test_array_tables import (
    NAMES, ROLE, STEPS, labels, started, told, trained, usable
)
from test_compose_training import TRAINING

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

TERMS, MEASURES = "ml.parts.0.compose.terms", "ml.parts.0.compose.measures"

# 動作の番号と, 作業が終わったかの印
MOVES = np.arange(STEPS) * 7 % 3
ENDED = np.arange(STEPS) % 10 == 9

# 動作が番号の記録. 値は 1 件に 1 つ
LOG = {"obs": (4,), "action": MOVES, "reward": (), "done": ENDED}

# 置き方のうち, 1 件に 1 つの値が表の列になるもの (回ごとの .npz では時刻の並び)
VALUED = WAYS[:3]


def lines_of(problem: dict) -> list[str]:
    """
    入った式の例の, 説明を除いた行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: list[str]
        「式で使うもの」の, # で始まらない行
    """
    lines = [line for line in (get_value(problem, NAMES) or "").splitlines()
             if not line.startswith("#")]

    return lines


def faults(problem: dict) -> list[dict]:
    """
    式の欄の, 直す所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        check の結果のうち, 式の欄のエラー
    """
    found = [item for item in check(problem) if item["level"] == "error"
             and ".compose." in item["id"]]

    return found


@pytest.mark.parametrize("name, values, found", [
    ("action", [0, 2, 1, 2], (3, CLASSES)),
    ("robot/actions", [0.0, 3.0, None, 1.0], (4, CLASSES)),
    ("label", [0, 5, 1], (6, CLASSES)), ("n_items", [0, 5, 1], (6, AMOUNTS)),
    ("n_items", [0, 1, 1], (2, CLASSES)),
    ("done", [True, False], (2, CLASSES)),
    ("action", [1, 2, 3], (4, CLASSES, 1)),
    ("n_items", [2, 5], (6, AMOUNTS, 2)),
    ("action", [0, 0], None), ("action", [3, 3], None),
    ("action", [0, 0.5, 1], None), ("action", [0, -1, 1], None),
    ("action", [0, 49], (50, CLASSES)), ("action", [0, 50], None)
])
def test_integers_are_told_apart(
    name: str, values: list, found: Optional[tuple]
) -> None:
    """
    0 以上 50 未満の整数だけを見分け, 種類の番号かは名前で決める. 0 から始まらない番
    号は, 最小の値も残す
    """
    record = value_integers(name, pd.Series(values))
    assert record == (None if found is None else {
        "name": name, **dict(zip(("count", "guess", "first"), found))
    })


@pytest.mark.parametrize("name, values, guess", [
    ("y", [0, 1, 2] * 5, CLASSES), ("y_train", [0, 1, 2] * 5, CLASSES),
    ("Targets", [0, 1, 2] * 5, CLASSES), ("正解", [0, 1, 2] * 5, CLASSES),
    # 抜けた番号がある, 件が少ない, 1 から始まる, 種類が多くて件が足りない
    ("y", [0, 1, 3] * 5, AMOUNTS), ("y", [0, 1, 2] * 4, AMOUNTS),
    ("y", [1, 2, 3] * 9, AMOUNTS), ("y", [*range(30)] * 4, AMOUNTS),
    ("y", [*range(30)] * 5, CLASSES), ("y", [0, 0, 0, 1, 2] * 3, CLASSES),
    # 中身の分かる名前
    ("count", [0, 1, 2] * 5, AMOUNTS), ("score", [0, 1, 2] * 5, AMOUNTS),
    ("target_age", [0, 1, 2] * 5, AMOUNTS)
])
def test_plain_answers_are_told_by_values(
    name: str, values: list[int], guess: str
) -> None:
    """
    正解だとだけ分かる名前の整数は, 0 から抜けなく続き, 1 種類に平均 5 件以上あるとき
    だけ種類の番号とみなす. 中身の分かる名前では, 値が同じでも大きさのある数とみなす
    """
    record = value_integers(name, pd.Series(values))
    assert record is not None and record["guess"] == guess


@pytest.mark.parametrize("way", VALUED)
@pytest.mark.parametrize("material", ["trajectory", "field"])
def test_numbered_action_is_sought(
    tmp_path: Path, way: str, material: str
) -> None:
    """
    動作が 1 件に 1 つの番号でも, 観測から動作を選ぶ式の例が入る. 数とみなすように答
    え直すと, 値の差を小さくする例に替わる
    """
    source = placed(tmp_path, LOG, way)
    problem = attach_data(started(materials=(material,)), str(source))
    # 時刻の順に並ぶ置き方では, 終わりの印から数えた回の番号も入る
    counts = way != "folders"
    assert usable(problem) == {
        "array": [1, 4], "action": [1], "reward": [1], "done": [1]
    } | ({"episode": [1]} if counts else {})
    first, later, *counted, note = drafted(problem)
    assert "F は、obs から action を求めるモデルです" in first
    assert {*later[2:].split(" は、")[0].split("、")} == {"reward", "done"}
    assert len(counted) == counts and all(line.startswith(
        "# episode は、記録や行に付けた通し番号なので"
    ) for line in counted)
    assert note == (
        "# action は 0 から 2 の整数なので、3 種類の番号とみなしました。モデルは 3 "
        "個の点数を出し、一番大きい種類を答えにします。個数や明るさのように大きさに意味"
        f"のある数なら、「{INTEGERS_TITLE}」で選び直してください"
    )
    assert lines_of(problem) == [
        "F: モデル array -> 3", "点数 = F(array)", "正解の番号 = action[:, 0]",
        "予測 = argmax(点数, dim=1)",
        "正解の数 = sum(one_hot(正解の番号, 3), dim=0)",
        "重なり = sum(one_hot(正解の番号, 3) * one_hot(予測, 3), dim=0)"
    ]
    assert get_value(problem, TERMS) == "差: ce(点数, 正解の番号)"
    assert "mIoU" not in get_value(problem, MEASURES)
    assert faults(problem) == []

    # 仮に選んだことを伝える. 観測は, ほかに配列が無いので選べない
    assert labels(problem, SOUGHT) == {
        "action": "action (名前から、仮に求めたい配列としました)",
        "reward": "reward", "done": "done"
    }
    assert told(problem, "仮に") == [("info", (
        "名前から、仮に action を求めたい配列としました。違うなら、"
        f"「{SOUGHT_TITLE}」で選び直してください。"
    ))]
    assert stale_reading(problem) == []
    assert reread_data(problem) == problem

    assert get_value(problem, INTEGERS) == CLASSES
    problem = answer(problem, INTEGERS, AMOUNTS)
    assert lines_of(problem) == ["F: モデル array -> action と同じ",
                                 "予測 = F(array)"]
    assert "大きさに意味のある数とみなしました" in drafted(problem)[-1]
    assert get_value(problem, TERMS) == "差: mse(予測, action)"
    assert faults(problem) == [] == stale_reading(problem)
    assert reread_data(problem) == problem


@pytest.mark.parametrize("way", VALUED)
def test_numbers_from_one_are_kinds(tmp_path: Path, way: str) -> None:
    """
    1 から始まる動作の番号も, そのままの番号で選ぶ例が入る. 次の状態は入力にしない
    """
    source = placed(tmp_path, {**LOG, "action": MOVES + 1, "next_obs": (4,)},
                    way)
    problem = attach_data(started(), str(source))
    first, later, note = drafted(problem)
    assert "F は、obs から action を求めるモデルです" in first
    assert "next_obs" in later
    assert note.startswith(
        "# action は 1 から 3 の整数なので、3 種類の番号とみなしました。モデルは 0 "
        "から 3 の 4 個の点数を出し、一番大きい種類を答えにします。"
    )
    assert lines_of(problem)[0] == "F: モデル array -> 4"
    assert get_value(problem, TERMS) == "差: ce(点数, 正解の番号)"
    assert faults(problem) == [] == stale_reading(problem)
    assert reread_data(problem) == problem


@pytest.mark.parametrize("way", VALUED)
def test_other_values_can_be_sought(tmp_path: Path, way: str) -> None:
    """
    動作のほかの値も選べて, 選んだ値に合う例が入る
    """
    source = placed(tmp_path, LOG, way)
    problem = attach_data(started(), str(source))
    problem = answer(problem, SOUGHT, "reward")
    assert stale_reading(problem) == [SOUGHT]
    problem = reread_data(problem)
    assert stale_reading(problem) == [] == told(problem, "仮に")
    later = "# done は、action の後で分かる値なので、F に渡していません"
    counted = "\n# episode は、記録や行に付けた通し番号なので、F に渡していません"
    assert "\n".join(drafted(problem)[1:]) == (
        f"{later}{counted if way != 'folders' else ''}。渡すなら、モデルの行と F(…) "
        "の両方に、同じ順で名前を足します"
    )
    assert get_value(problem, TERMS) == "差: mse(予測, reward)"
    assert "action" in lines_of(problem)[0]
    assert get_value(problem, INTEGERS) is None

    problem = reread_data(answer(problem, SOUGHT, "done"))
    assert "0 と 1 だけなので、2 種類の番号" in drafted(problem)[-1]
    assert faults(problem) == [] == stale_reading(problem)
    problem = reread_data(answer(problem, SOUGHT, None))
    assert get_value(problem, TERMS) == "差: ce(点数, 正解の番号)"
    assert "action を求める" in drafted(problem)[0]


@pytest.mark.parametrize("way", VALUED)
@pytest.mark.parametrize("shape", [(4,), (3, 8, 8)])
def test_action_comes_before_next_state(
    tmp_path: Path, way: str, shape: tuple
) -> None:
    """
    次の状態の配列があっても, 動作の番号を仮に求める. 次の状態も選び直せる
    """
    source = placed(tmp_path, {
        "next_obs": shape, "obs": shape, "action": MOVES
    }, way)
    problem = attach_data(started(), str(source))
    assert origins(problem) == {"array": "obs"}
    assert "obs から action を求める" in drafted(problem)[0]
    assert drafted(problem)[1].startswith("# next_obs は、action の後で")
    assert stale_reading(problem) == [] == faults(problem)
    [text] = [item["help"] for item in questions(problem)
              if item["id"] == SOUGHT]
    assert text.endswith("次の状態 (next_obs) を求めるなら、ここで選び直します。")

    problem = reread_data(answer(problem, SOUGHT, "next_obs"))
    assert origins(problem) == {"array": "obs", "target": "next_obs"}
    assert "obs、action から next_obs を求める" in drafted(problem)[0]
    assert stale_reading(problem) == [] == faults(problem)


def test_single_picture_log(tmp_path: Path) -> None:
    """
    配列としてしか読まない, 写真の観測が 1 つだけの .npz でも, 動作を選ぶ例が入る
    """
    source = placed(tmp_path, {**LOG, "obs": (3, 8, 8)}, "npz")
    problem = attach_data(started(), str(source))
    assert lines_of(problem)[0] == "F: モデル array -> 3"
    assert [*labels(problem, SOUGHT)] == ["action", "reward", "done"]
    assert stale_reading(problem) == []


def test_action_series_are_kinds(tmp_path: Path) -> None:
    """
    回ごとに並べた動作の番号は, ばらばらに変わっても種類の番号とみなす. 前に数とみな
    して作った例は, 読み直しでは変えない
    """
    source = placed(tmp_path, LOG, "runs")
    problem = attach_data(started(), str(source))
    assert origins(problem) == {"array": "obs", "target": "action"}
    assert lines_of(problem)[0] == "F: モデル array -> 3 x 4"
    assert get_value(problem, INTEGERS) == CLASSES

    earlier = copy.deepcopy(problem)
    earlier["data"]["shapes"]["target"]["integers"]["guess"] = AMOUNTS
    earlier = answer(earlier, INTEGERS, AMOUNTS)
    for again in (reread_data(earlier), attach_data(earlier, str(source))):
        assert get_value(again, INTEGERS) == AMOUNTS
        assert lines_of(again)[0] == "F: モデル array -> target と同じ"


@pytest.mark.parametrize("way", VALUED)
def test_unfit_actions_are_not_sought(tmp_path: Path, way: str) -> None:
    """
    文字の動作は正解にできないので仮に選ばない. 番号でない数の動作は, 数として求める
    """
    source = placed(tmp_path / "words", {
        "obs": (4,), "action": np.array(["left", "right"])[MOVES % 2]
    }, way)
    problem = attach_data(started(), str(source))
    assert get_value(problem, NAMES) is None
    assert stale_reading(problem) == [] == told(problem, "仮に")

    source = placed(tmp_path / "amounts", {"obs": (4,), "action": ()}, way)
    problem = attach_data(started(), str(source))
    assert get_value(problem, TERMS) == "差: mse(予測, action)"
    assert get_value(problem, INTEGERS) is None


@pytest.mark.parametrize("way", VALUED)
def test_written_formula_is_kept(tmp_path: Path, way: str) -> None:
    """
    動作を使って別のものを求める式を書いてあれば, 動作を仮に選ばない
    """
    source = placed(tmp_path, {
        "obs": (4,), "next_obs": (4,), "action": MOVES
    }, way)
    model = "F: モデル array, action -> {}\n予測 = F(array, action)"
    problem = answer(started(), NAMES, model.format("target と同じ"))
    problem = attach_data(problem, str(source))
    assert origins(problem) == {"array": "obs", "target": "next_obs"}
    assert stale_reading(problem) == [] == told(problem, "仮に")

    problem = answer(started(), NAMES, model.format("1"))
    problem = answer(problem, "ml.parts.0.compose.uses", "値: 予測")
    problem = attach_data(problem, str(source))
    assert stale_reading(problem) == [] == told(problem, "仮に")


@pytest.mark.parametrize("way", VALUED)
def test_earlier_problem_is_unchanged(tmp_path: Path, way: str) -> None:
    """
    前に作った問題は, 読み直しと入れ直しで, 動作を仮に選ばず, 選んであった動作の例も
    変えない
    """
    source = placed(tmp_path, LOG, way)
    before = attach_data(started(), str(source))
    problem = made_before(before)
    record = problem["data"]["reading"]["sets"]
    for name in ("numbers", "integers"):
        del record[name]
    for name in ("names", "terms", "measures", "uses", "integers"):
        problem = answer(problem, f"ml.parts.0.compose.{name}", None)
    for again in (reread_data(problem), attach_data(problem, str(source))):
        assert get_value(again, NAMES) is None
        assert "acts" not in sets_record(again)
        assert stale_reading(again) == [] == told(again, "仮に")

    # 値も選べた置き方では, 数として求める例が入っていた
    chosen = copy.deepcopy(problem)
    chosen["data"]["reading"]["sets"]["sought"] = "action"
    chosen["data"]["options"]["target"] = "action"
    chosen = answer(chosen, SOUGHT, "action") if (
        "action" in record["readings"][0]["names"]
    ) else None
    if chosen is not None:
        again = reread_data(chosen)
        assert get_value(again, INTEGERS) is None
        assert "integers" not in sets_record(again)

    # 新しく選べば, 種類の番号の例が入る
    again = reread_data(problem)
    again = reread_data(answer(again, SOUGHT, "action"))
    assert get_value(again, TERMS) == "差: ce(点数, 正解の番号)"


@pytest.mark.parametrize("way", VALUED)
def test_prediction_is_unchanged(tmp_path: Path, way: str) -> None:
    """
    予測に使う課題では, 1 件に 1 つの値は目的変数で選ぶので, ここでは聞かない
    """
    source = placed(tmp_path, LOG, way)
    problem = attach_data(started("predict"), str(source))
    assert labels(problem, SOUGHT) == {}
    problem = answer(problem, ROLE, "compose")
    assert stale_reading(problem) != []
    problem = reread_data(problem)
    assert stale_reading(problem) == []
    assert get_value(problem, TERMS) == "差: ce(点数, 正解の番号)"


def test_numbered_log_reaches_inference(tmp_path: Path) -> None:
    """
    何も選ばずに, 観測から動作の番号を選ぶモデルを学習し, 観測だけの新しい記録に番号
    を出せる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    numbers = np.random.default_rng(0)
    seen = numbers.uniform(-1, 1, (3000, 4)).astype("float32")
    gap = seen[:, 2:] - seen[:, :2]
    moves = np.where(np.abs(gap).max(axis=1) < 0.2, 0, np.where(
        np.abs(gap[:, 0]) > np.abs(gap[:, 1]), 1, 2
    ))
    np.savez(tmp_path / "log.npz", obs=seen[:-60], action=moves[:-60],
             reward=-np.abs(gap[:-60]).sum(axis=1), done=moves[:-60] == 0)
    np.savez(tmp_path / "new.npz", obs=seen[-60:])
    problem = attach_data(started(), str(tmp_path / "log.npz"),
                          copy_to=str(tmp_path / "copies"))
    made = trained(problem, tmp_path, "new.npz")
    right = (made[:, 0] == moves[-60:]).mean()
    assert right > 0.85 > (moves[-60:] == 1).mean()
