"""
1 件が 1 列の並びの配列だけを入れた .npz (ロボットの記録など) で, 全ての配列を式で
使えることと, 前に入れたデータの読み方が変わらないことを確認するテスト
"""
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional

import pytest

from ml_quest import (
    answer, attach_data, inspect_data, make_project, new_problem, questions,
    reread_data, stale_reading
)
from ml_quest.array_sets import FILE_LOADER, KINDS_WAY, TABLE_WAY
from ml_quest.array_tables import PACKS, TABLE_LOADER
from ml_quest.problem import get_value
from ml_quest.questions import MATERIALS, SETS, SETS_TITLE, SOUGHT
from test_compose_training import TRAINING, export_dataset

np = pytest.importorskip("numpy")
eda = pytest.importorskip("ml_eda")

PART = "ml.parts.0"
ROLE, NAMES = f"{PART}.role", f"{PART}.compose.names"

# 時刻の数と, 腕の関節の数
STEPS, JOINTS = 40, 7

# 1 列の並びでない配列や値だけの配列も含む, 記録の中身. 名前ごとに 1 件の形 (件数が
# 違うものは, 件数も含めた形を "whole" と組にする)
ARM = {"qpos": (JOINTS,), "qvel": (JOINTS,), "action": (JOINTS,)}
PAIR = {"obs": (10,), "action": (4,)}


def write_log(path: Path, shapes: dict, steps: int = STEPS) -> Path:
    """
    名前ごとの配列を, 1 つの .npz に入れて書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    shapes: dict
        名前から 1 件の形 (そのまま書く配列なら, NumPy の配列. ファイルに入れる順)
    steps: int = STEPS
        件数

    Returns
    ----------
    path: Path
        書いたファイル
    """
    numbers = np.random.default_rng(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{
        name: numbers.normal(size=(steps, *shape)).astype("float32")
        if isinstance(shape, tuple) else shape
        for name, shape in shapes.items()
    })

    return path


def started(
    role: Optional[str] = "compose", materials: tuple = ("trajectory",)
) -> dict:
    """
    データを入れる前の問題の設定を作る関数

    Parameters
    ----------
    role: Optional[str] = "compose"
        役割 (None なら答えない)
    materials: tuple = ("trajectory",)
        材料の答え (空なら答えない)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("腕の動き"), "ml.use", True)
    if materials:
        problem = answer(problem, f"{PART}.materials", list(materials))
    if role:
        problem = answer(problem, ROLE, role)

    return problem


def made_before(source: Path, copies: Path) -> dict:
    """
    全ての配列を読むようになる前に, 表として読んだ問題の設定を作る関数

    Parameters
    ----------
    source: Path
        データ
    copies: Path
        データをコピーする場所

    Returns
    ----------
    problem: dict
        表の列を式で使う問題の設定
    """
    problem = attach_data(started("predict"), str(source),
                          copy_to=str(copies))
    del problem["data"]["reading"][PACKS]
    problem = answer(problem, ROLE, "compose")
    problem = answer(problem, NAMES, "合計 = x0 + x1")

    return problem


def usable(problem: dict) -> dict:
    """
    式で使えるデータの名前と 1 件の形を返す関数 (文字の列は除く)

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    shapes: dict
        名前から形 (表として読んでいれば空)
    """
    shapes = {name: item["shape"] for name, item
              in (problem["data"].get("shapes") or {}).items()
              if "shape" in item}

    return shapes


def labels(problem: dict, key: str) -> dict:
    """
    画面に出る選択肢の言葉を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    found: dict
        値から言葉 (聞かない問いなら空)
    """
    found = {choice["value"]: choice["label"] for item in questions(problem)
             if item["id"] == key and item["applies"]
             for choice in item["choices"]}

    return found


def told(problem: dict, word: str) -> list[tuple[str, str]]:
    """
    入れたデータの気付きのうち, 語を含むものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    word: str
        語

    Returns
    ----------
    found: list[tuple[str, str]]
        重大度と文
    """
    found = [(item["level"], item["message"])
             for item in inspect_data(problem)["findings"]
             if word in item["message"]]

    return found


def trained_all(
    problem: dict, folder: Path, name: str
) -> list["np.ndarray"]:
    """
    式の例のまま学習し, 学習の後に使う値の全てで, 新しいデータに予測を出す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    folder: Path
        学習のコードと結果を書き出す場所
    name: str
        新しいデータの, folder の中の名前

    Returns
    ----------
    made: list[np.ndarray]
        使う値ごとの, 1 件が 1 列の並びの予測 (件の順)
    """
    inference = pytest.importorskip("ml_inference")
    project = folder / "project"
    # 困りごとなど, 学習のコードに関わらない問いには答えていない
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=40"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]

    [place] = (project / "outputs/compose").glob("*/*/inference")
    rows = json.loads(
        (place / "formulas.json").read_text("utf-8")
    )["formulas"]
    made = []
    for number, row in enumerate(rows):
        out = folder / f"made_{number}"
        inference.write_result(
            inference.infer(place / row["bundle"], folder / name), out
        )
        made.append(np.stack([np.load(path).reshape(-1) for path in sorted(
            (out / "artifacts").glob("*.npy")
        )]))

    return made


def trained(problem: dict, folder: Path, name: str) -> "np.ndarray":
    """
    式の例のまま学習し, 学習の後に使う 1 つの値で, 新しいデータに予測を出す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    folder: Path
        学習のコードと結果を書き出す場所
    name: str
        新しいデータの, folder の中の名前

    Returns
    ----------
    made: np.ndarray
        1 件が 1 列の並びの予測 (件の順)
    """
    [made] = trained_all(problem, folder, name)

    return made


@pytest.mark.parametrize("materials", [
    (), ("trajectory",), ("table",), ("series",), ("trajectory", "image")
])
def test_every_array_is_usable(tmp_path: Path, materials: tuple) -> None:
    """
    材料に何を答えても, 1 つの .npz に入れた全ての配列を式で使え, どれを使えるかと, 初
    めの配列だけの表に選び直す所を伝える
    """
    source = write_log(tmp_path / "arm.npz", ARM)
    problem = attach_data(started(materials=materials), str(source))
    assert problem["data"]["loader"] == FILE_LOADER
    assert usable(problem) == {
        "array": [1, JOINTS], "target": [1, JOINTS], "qvel": [JOINTS]
    }
    assert labels(problem, SETS) == {
        KINDS_WAY: "qpos、qvel、action を使う (40 件として読みます)",
        TABLE_WAY: "qpos だけを表として読む (列は x0、x1、…、x6)"
    }
    [text] = [item["help"] for item in questions(problem)
              if item["id"] == SETS]
    assert text == (
        "式で使う配列を選びます。画面では、答えるとデータを読み直します。"
    )
    assert told(problem, "使えます。") == [("info", (
        "qpos、qvel、action を使えます。式では、qpos は array、action は target と書"
        "きます。qpos だけを表の列 (x0、x1、…、x6) として使うなら、"
        f"「{SETS_TITLE}」で選び直してください。"
    ))]
    assert stale_reading(problem) == []

    # 求めたい配列を選ぶと, 残りの配列から求める式の例が入る
    assert [*labels(problem, SOUGHT)] == [*ARM]
    problem = reread_data(answer(problem, SOUGHT, "qvel"))
    assert usable(problem) == {
        "array": [1, JOINTS], "target": [1, JOINTS], "action": [JOINTS]
    }
    assert "qpos、action から qvel を求める" in get_value(problem, NAMES)


def test_pair_is_drafted(tmp_path: Path) -> None:
    """
    観測と動作の 2 つだけの .npz では, 入れただけで式の例が入り, 求めたい配列を選び
    直せる. 件の数が違う配列と, 名前や平均は数えない
    """
    source = write_log(tmp_path / "log.npz", {
        **PAIR, "episode_ends": np.array([10, 25, STEPS]),
        "obs_mean": np.zeros(10), "task": np.array("reach")
    })
    problem = attach_data(started(), str(source))
    assert usable(problem) == {"array": [1, 10], "target": [1, 4]}
    assert "obs から action を求める" in get_value(problem, NAMES)
    [(level, text)] = told(problem, "使えます。")
    assert text.startswith("obs、action を使えます。式では、obs は array、"
                           "action は target と書きます。")
    problem = reread_data(answer(problem, SOUGHT, "obs"))
    assert usable(problem) == {"array": [1, 4], "target": [1, 10]}
    assert "action から obs を求める" in get_value(problem, NAMES)


def test_values_are_listed(tmp_path: Path) -> None:
    """
    1 件に 1 つの値の配列も, 使える名前と, 求めたい配列の選択肢に並べる. ほかに配列が
    無ければ, 入力に要る配列は選択肢に出さない
    """
    source = write_log(tmp_path / "log.npz", {
        "observations": (3,), "rewards": (), "terminals": ()
    })
    problem = attach_data(started(), str(source))
    assert usable(problem) == {
        "array": [1, 3], "rewards": [1], "terminals": [1]
    }
    assert labels(problem, SETS)[KINDS_WAY] == (
        "observations、rewards、terminals を使う (40 件として読みます)"
    )
    assert labels(problem, SETS)[TABLE_WAY].endswith("(列は x0、x1、x2)")
    assert labels(problem, SOUGHT) == {
        "rewards": "rewards", "terminals": "terminals"
    }


@pytest.mark.parametrize("shapes, names", [
    ({"obs": (5,)}, "obs、task"),
    ({"obs": (5,), "action": (3,)}, "obs、action、task")
])
@pytest.mark.parametrize("words", [
    ["カップを取る", "皿を置く"], ["カップを取る"],
    [f"{index} 番の箱を取る" for index in range(STEPS)], [b"pick", b"place"],
    [np.datetime64("2026-01-01"), np.datetime64("2026-01-02")]
])
def test_words_are_usable(
    tmp_path: Path, shapes: dict, names: str, words: list
) -> None:
    """
    1 件に 1 つの文字 (指示の文など) と日時の配列も, 使える名前に数える. 値が 1 通りで
    もよい
    """
    source = write_log(tmp_path / "log.npz", {
        **shapes, "task": np.resize(np.array(words), STEPS)
    })
    problem = attach_data(started(), str(source))
    assert problem["data"]["loader"] == FILE_LOADER
    assert "task" in problem["data"]["shapes"]
    assert labels(problem, SETS)[KINDS_WAY] == (
        f"{names} を使う (40 件として読みます)"
    )
    [(_, text)] = told(problem, "使えます。")
    assert text.startswith(f"{names} を使えます。")
    assert told(problem, "使って") == []


def test_unreadable_array_is_told(tmp_path: Path) -> None:
    """
    入れ直しても読めない配列には, 入れ直す手順でなく, 使える配列の種類を伝える
    """
    source = write_log(tmp_path / "log.npz", {
        "obs": (5,), "tasks": np.full((STEPS, 2), "取る")
    })
    problem = attach_data(started(), str(source))
    assert problem["data"]["loader"] == TABLE_LOADER
    assert told(problem, "使って") == [("warning", (
        "obs だけを表として読みました。tasks は使っていません。使えるのは、数の配列"
        "と、1 件に 1 つの値の配列です。"
    ))]


def test_changed_names_are_told(tmp_path: Path) -> None:
    """
    / のある名前や, 式の名前と重なる名前は, 式での書き方を全て伝える
    """
    source = write_log(tmp_path / "log.npz", {
        "observations/qpos": (JOINTS,), "observations/qvel": (JOINTS,),
        "norm": (2,), "info/reward": (), "action": (JOINTS,)
    })
    problem = attach_data(started(), str(source))
    [(_, text)] = told(problem, "使えます。")
    assert (
        "式では、observations/qpos は array、action は target、observations/qvel は"
        " observations_qvel、norm は norm_、info/reward は info_reward と書きます。"
    ) in text
    assert {"observations_qvel", "norm_", "info_reward"} <= {*usable(problem)}


def test_table_can_be_chosen(tmp_path: Path) -> None:
    """
    初めの配列だけの表として読むと答えると, 列を式で使える. 答えを消すか役割を替え
    ると, 読み直しを求める
    """
    source = write_log(tmp_path / "log.npz", PAIR)
    problem = answer(attach_data(started(), str(source)), SETS, TABLE_WAY)
    assert stale_reading(problem) == [SETS]
    problem = reread_data(problem)
    assert problem["data"]["loader"] == TABLE_LOADER
    assert problem["information"]["columns"] == [f"x{i}" for i in range(10)]
    assert stale_reading(problem) == [] and get_value(problem, NAMES) is None
    assert [*labels(problem, SETS)] == [KINDS_WAY, TABLE_WAY]
    assert labels(problem, SOUGHT) == {}

    # 自分で選んだ読み方には, 使っていない配列を伝えない
    assert told(problem, "使って") == told(problem, "使えます。") == []

    cleared = answer(problem, SETS, None)
    assert stale_reading(cleared) == [SETS]
    assert reread_data(cleared)["data"]["loader"] == FILE_LOADER
    moved = answer(problem, ROLE, "predict")
    assert stale_reading(moved) == [ROLE]
    moved = reread_data(moved)
    assert stale_reading(moved) == [] and "sets" not in (
        moved["data"]["reading"]
    )


def test_role_decides_reading(tmp_path: Path) -> None:
    """
    データを先に入れても, 式で組み立てると答えると読み直しを求め, 全ての配列を読む.
    ほかの役割では, 今までどおり初めの配列の表として読む
    """
    source = write_log(tmp_path / "arm.npz", ARM)
    problem = attach_data(started(None, ()), str(source))
    assert problem["data"]["loader"] == TABLE_LOADER
    assert stale_reading(problem) == [] and labels(problem, SETS) == {}
    for role, loader in (("compose", FILE_LOADER), ("predict", TABLE_LOADER),
                         ("compose", FILE_LOADER)):
        problem = answer(problem, ROLE, role)
        assert stale_reading(problem) == [ROLE]
        problem = reread_data(problem)
        assert problem["data"]["loader"] == loader
        assert stale_reading(problem) == []


@pytest.mark.parametrize("changed", [False, True])
def test_earlier_problem_is_kept(tmp_path: Path, changed: bool) -> None:
    """
    前に表として読んだ問題は, 開いても, 読み直しても, 同じファイルを入れ直しても
    (中身が新しくなっていても) 表のままで, 列を使う式が動く. 使っていない配列と, 使
    えるようにする手順は伝える
    """
    source = write_log(tmp_path / "arm.npz", ARM)
    problem = made_before(source, tmp_path / "copies")
    columns = [f"x{index}" for index in range(JOINTS)]
    assert stale_reading(problem) == [] and labels(problem, SETS) == {}
    assert told(problem, "使って") == [("warning", (
        "qpos だけを表として読みました。qvel、action は使っていません。使うには、デー"
        "タを外してから、同じファイルを入れ直してください。"
    ))]
    if changed:
        write_log(source, ARM, STEPS + 5)
    for again in (
        reread_data(problem), attach_data(problem, str(source)),
        attach_data(problem, str(source), copy_to=str(tmp_path / "copies"))
    ):
        assert again["data"]["loader"] == TABLE_LOADER
        assert again["information"]["columns"] == columns
        assert get_value(again, NAMES) == "合計 = x0 + x1"
        assert stale_reading(again) == []
        assert {PACKS, "sets"}.isdisjoint(again["data"]["reading"])

    # 伝えた手順で, 全ての配列を使える
    problem = attach_data(answer(problem, "data.source", None), str(source),
                          copy_to=str(tmp_path / "copies"))
    assert [*usable(problem)] == ["array", "target", "qvel"]


def test_values_alone_are_told(tmp_path: Path) -> None:
    """
    1 件に 1 つの値だけの .npz は, 配列としては読めないので, 使っていない配列と, 1 つ
    の表にまとめる手順を伝える
    """
    source = write_log(tmp_path / "log.npz", {"state": (1,), "action": (1,)})
    problem = attach_data(started(), str(source))
    assert problem["data"]["loader"] == TABLE_LOADER
    assert told(problem, "使って") == [("warning", (
        "state だけを表として読みました。action は使っていません。使うには、全ての列"
        "を 1 つの CSV にまとめて、入れ直してください。"
    ))]
    problem = reread_data(answer(problem, ROLE, "predict"))
    assert told(problem, "使って") == []


@pytest.mark.parametrize("shapes", [
    {"marks": (9,)},
    {"marks": (9,), "mean": np.zeros(9), "fps": np.float32(30)}
])
def test_single_array_stays_table(tmp_path: Path, shapes: dict) -> None:
    """
    件の数のそろう配列が 1 つだけの .npz は, 今までどおり列を式で使う
    """
    source = write_log(tmp_path / "log.npz", shapes)
    problem = attach_data(started(), str(source))
    assert problem["data"]["loader"] == TABLE_LOADER
    assert problem["information"]["columns"] == [f"x{i}" for i in range(9)]
    assert PACKS not in problem["data"]["reading"]
    assert told(problem, "使って") == []


def test_table_is_not_offered_for_single_number(tmp_path: Path) -> None:
    """
    初めに 1 つの数を入れた .npz は, 表としては読めないので, 表の選択肢を出さない
    """
    source = write_log(tmp_path / "log.npz", {"fps": np.float32(30), **PAIR})
    problem = attach_data(started(), str(source))
    assert usable(problem) == {"array": [1, 10], "target": [1, 4]}
    assert [*labels(problem, SETS)] == [KINDS_WAY]
    [(_, text)] = told(problem, "使えます。")
    assert text.endswith("と書きます。")


@pytest.mark.parametrize("material", ["field", "signal"])
def test_array_material_is_unchanged(tmp_path: Path, material: str) -> None:
    """
    場か計測の生データと答えた課題は, 今までと同じ読み方と問いのまま
    """
    assert material in {item["value"] for item in MATERIALS}
    source = write_log(tmp_path / "arm.npz", ARM)
    problem = attach_data(started(materials=(material,)), str(source))
    assert problem["data"]["loader"] == FILE_LOADER
    assert PACKS not in problem["data"]["reading"]
    assert labels(problem, SETS) == {
        KINDS_WAY: "qpos、qvel、action の 3 つで 1 件 (40 件として読みます)",
        "single": "qpos の 1 つだけで 1 件 (40 件として読みます)"
    }
    assert told(problem, "使えます。") == []


def test_given_options_are_kept(tmp_path: Path) -> None:
    """
    読む配列や列の名前を設定で渡したデータは, その設定のまま表として読む
    """
    source = write_log(tmp_path / "arm.npz", ARM)
    problem = attach_data(started(), str(source), options={"key": "action"})
    assert problem["data"]["loader"] == TABLE_LOADER
    assert problem["data"]["options"] == {"key": "action"}
    [(_, text)] = told(problem, "使って")
    assert text.startswith("action だけを表として読みました。qpos、qvel は")


@pytest.mark.parametrize("shapes, lead", [
    ({"x": (4,), "y": (3,)}, "y"), ({"x": (4,), "y": (3,), "z": (2,)}, "y"),
    ({"inputs": (1, 8, 8), "targets": (1, 8, 8), "speed": ()}, "targets")
], ids=lambda value: "-".join(value) if isinstance(value, dict) else "")
def test_input_can_be_sought(
    tmp_path: Path, shapes: dict, lead: str
) -> None:
    """
    x や inputs のように入力らしい名前の配列も, 求めたい配列に選べる. 残りから逆向き
    に求める例になり, 選び直せば元の向きに戻る
    """
    source = write_log(tmp_path / "log.npz", shapes)
    problem = attach_data(started(), str(source))
    first, *rest = shapes
    turned = reread_data(answer(problem, SOUGHT, first))
    assert stale_reading(turned) == [] and reread_data(turned) == turned
    names = turned["data"]["shapes"]
    assert names["array"]["origin"] == lead
    assert names["target"]["origin"] == first
    assert get_value(turned, NAMES).splitlines()[0].endswith(
        f"F は、{'、'.join(rest)} から {first} を求めるモデルです"
    )
    again = reread_data(answer(turned, SOUGHT, lead))
    assert again["data"]["shapes"]["array"]["origin"] == first


def test_names_match_eda(tmp_path: Path) -> None:
    """
    表の読み込みの名前と, 使っていない配列の記録の項目の名前が, ML-EDA と同じ
    """
    source = write_log(tmp_path / "arm.npz", ARM)
    assert [item["loader"] for item in eda.detect(source)] == [
        TABLE_LOADER, FILE_LOADER
    ]
    unread = eda.load_data(source).source["unread_arrays"]
    assert unread["read"] == "qpos" and unread["as_arrays"] is True
    assert unread["arrays"] == [
        {"name": name, "shape": [STEPS, JOINTS]} for name in ("qvel", "action")
    ]


def test_robot_log_reaches_inference(tmp_path: Path) -> None:
    """
    軌跡と答えたまま, 姿勢, 速さ, 動作を 1 つの .npz に入れた記録から, 式の例のまま
    学習し, 動作の無い新しい記録に動作を出せる
    """
    for name in TRAINING:
        pytest.importorskip(name)
    numbers = np.random.default_rng(0)
    pose, speed = numbers.uniform(-1.5, 1.5, (2, 600, JOINTS))
    push = -2 * np.sin(pose) - 0.4 * speed
    log = {"qpos": pose, "qvel": speed, "action": push}
    log = {name: item.astype("float32") for name, item in log.items()}
    np.savez(tmp_path / "arm.npz",
             **{name: item[:-8] for name, item in log.items()})
    np.savez(tmp_path / "new.npz",
             **{name: log[name][-8:] for name in ("qpos", "qvel")})

    problem = attach_data(started(), str(tmp_path / "arm.npz"),
                          copy_to=str(tmp_path / "copies"))
    problem = reread_data(answer(problem, SOUGHT, "action"))
    made, truth = trained(problem, tmp_path, "new.npz"), log["action"][-8:]
    assert np.linalg.norm(made - truth) < 0.3 * np.linalg.norm(truth)
