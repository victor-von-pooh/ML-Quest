"""
1 件に 2 種類以上の配列を使う課題で, 種類ごとや計算ごとに置いた数値の配列を, 問い
に答えるだけで 1 件に集めて, 学習まで進めることを確認するテスト
"""
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, inspect_data, make_project, new_problem,
    questions, recipe_from, reread_data, stale_reading
)
from ml_quest.array_sets import (
    EXTRA_OPTION, FILE_LOADER, FILE_SUFFIX, INPUT_OPTION, KINDS_WAY,
    SINGLE_WAY, STACKED_WAY, SWAPPED_WAY, TARGET_KIND, TARGET_OPTION
)
from ml_quest.compose_guide import known_names
from ml_quest.compose_skeleton import data_names
from ml_quest.folder_pairs import EVERY_WAY, FOLDERS_OPTION
from ml_quest.form import COMPOSE
from ml_quest.problem import get_value
from ml_quest.questions import SETS, SETS_TITLE, SOUGHT, SOUGHT_TITLE
from ml_quest.reread import OPTION_VALUES
from test_compose_training import TRAINING, export_dataset

PART = "ml.parts.0"
ROLE, NAMES = f"{PART}.role", f"{PART}.compose.names"
USES = f"{PART}.compose.uses"

# 件の数と, 種類ごとの値の大きさ
ITEMS = 12
KINDS = {"force": 1.0, "heat": 300.0, "moved": 0.01}

# 値の大きさでは種類を見分けられない配列と, 言葉で付けた計算の名前
ALIKE = dict.fromkeys(KINDS, 1.0)
RUNS = ("alpha", "beta", "gamma", "delta")


def write_sets(
    root: Path, place: str, kinds: Optional[dict] = None,
    runs: Optional[tuple] = None, shape: tuple = (8, 8), waves: tuple = ()
) -> Path:
    """
    1 件に 2 種類以上の配列がある計算の結果を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    place: str
        {kind} と {run} を入れた, ファイルの場所
    kinds: Optional[dict] = None
        種類の名前から値の大きさ (None なら KINDS)
    runs: Optional[tuple] = None
        計算の名前 (None なら ITEMS 件の番号)
    shape: tuple = (8, 8)
        配列の形
    waves: tuple = ()
        複素数で書く種類の名前

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    numbers = np.random.default_rng(0)
    for run in runs or [f"{index:03}" for index in range(ITEMS)]:
        for kind, size in (kinds or KINDS).items():
            path = root / f"{place.format(kind=kind, run=run)}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            values = numbers.normal(size=shape).astype("float32") * size
            np.save(path, values * np.complex64(1 + 2j) if (
                kind in waves
            ) else values)

    return root


def write_runs(root: Path, grid: bool) -> tuple[Path, Path]:
    """
    同じ計算の結果を, 計算ごとのフォルダと, 計算ごとの .npz で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    grid: bool
        格子の座標の x と y を入れた grid.npz も, .npz の横に書くか

    Returns
    ----------
    apart: Path
        計算ごとのフォルダ (run_000/force.npy など) を並べたディレクトリ
    packed: Path
        計算ごとの .npz (run_000.npz など) を並べたディレクトリ
    """
    apart, packed = root / "apart", root / "packed"
    packed.mkdir(parents=True)
    for run in sorted(write_sets(apart, "run_{run}/{kind}").iterdir()):
        np.savez(packed / f"{run.name}.npz", **{
            path.stem: np.load(path) for path in sorted(run.iterdir())
        })
    if grid:
        x, y = np.meshgrid(np.arange(8.0), np.arange(8.0))
        np.savez(packed / "grid.npz", x=x, y=y)

    return apart, packed


def write_packed(path: Path, kinds: dict) -> Path:
    """
    全ての種類の配列を 1 つの .npz に入れて書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    kinds: dict
        種類の名前から値の大きさ (ファイルに入れる順)

    Returns
    ----------
    path: Path
        書いたファイル
    """
    numbers = np.random.default_rng(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{
        kind: numbers.normal(size=(ITEMS, 8, 8)).astype("float32") * size
        for kind, size in kinds.items()
    })

    return path


def packed_kinds() -> None:
    """
    .npz の残りの配列を読めない ML-EDA では, テストを飛ばす関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda.packed")


def started(role: str = "compose") -> dict:
    """
    役割に答えた, データを入れる前の問題の設定を作る関数

    Parameters
    ----------
    role: str = "compose"
        役割

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda.arraykinds")
    problem = answer(new_problem("試し"), "ml.use", True)
    problem = answer(problem, ROLE, role)

    return problem


def reading(problem: dict) -> dict:
    """
    どのファイルを集めて 1 件にしたかの記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    record: dict
        記録 (無ければ空)
    """
    record = problem["data"]["reading"].get("sets") or {}

    return record


def asked(problem: dict, key: str) -> dict:
    """
    画面に出る問いを 1 つ返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    item: dict
        問い
    """
    [item] = [item for item in questions(problem) if item["id"] == key]

    return item


def notes(problem: dict, key: str) -> list[str]:
    """
    データの気付きのうち, 問いの所に出る文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    texts: list[str]
        文
    """
    texts = [item["message"] for item in inspect_data(problem)["findings"]
             if item["id"] == key]

    return texts


def answered(problem: dict, key: str, value: Optional[str]) -> dict:
    """
    問いに答え, 求められたとおりにデータを読み直す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子
    value: Optional[str]
        答え

    Returns
    ----------
    problem: dict
        読み直した問題の設定
    """
    problem = answer(problem, key, value)
    assert stale_reading(problem) == [key]
    problem = reread_data(problem)
    assert stale_reading(problem) == []

    return problem


@pytest.mark.parametrize("place", [
    "{kind}/{run}", "run_{run}/{kind}", "{run}_{kind}"
])
def test_kinds_are_gathered(tmp_path: Path, place: str) -> None:
    """
    種類ごとのフォルダ, 計算ごとのフォルダ, 名前の終わりに種類を書いた 1 つのフォ
    ルダのどれも, 種類の数でなく計算の数の件として読む. 求めたい配列を選ぶと, そ
    の配列を正解にした式の例が入る
    """
    problem = attach_data(started(), str(write_sets(tmp_path / "data", place)))
    assert reading(problem)["way"] == KINDS_WAY
    assert list(problem["data"]["shapes"]) == ["array", "heat", "moved"]
    assert notes(problem, SETS) == []
    choices = asked(problem, SETS)["choices"]
    assert [item["value"] for item in choices] == [KINDS_WAY, SINGLE_WAY]
    assert choices[0]["label"] == (
        "force、heat、moved の 3 つで 1 件 (12 件として読みます)"
    )
    assert choices[1]["label"] == "1 つのファイルが 1 件 (36 件として読みます)"

    # 求めたい配列
    assert [item["value"] for item in asked(problem, SOUGHT)["choices"]] == [
        *KINDS
    ]
    problem = answered(problem, SOUGHT, "moved")
    assert asked(problem, SOUGHT)["value"] == "moved"
    compose = problem["ml"]["parts"][0]["compose"]
    assert "F: モデル array, 画像 heat -> target と同じ" in compose["names"]
    assert "force、heat から moved を求める" in compose["names"]
    assert compose["uses"] == "moved (target と並べる): 予測"
    assert [item for item in check(problem) if ".compose." in item["id"]] == []
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert "force" in texts["array"] and "moved" in texts["target"]

    # 書き出す材料の下書きは, 正解を除いた種類
    recipe = recipe_from(problem)["recipe"]
    assert [item["name"] for item in recipe["materials"]] == ["heat"]


@pytest.mark.parametrize("grid", [False, True])
def test_run_files_are_gathered(tmp_path: Path, grid: bool) -> None:
    """
    計算ごとに 1 つの .npz に入れた配列も, 計算ごとのフォルダと同じ問いと式の例に
    なる. 横に置いた座標 (grid.npz の x と y) は, 種類にも件にも数えない
    """
    apart, packed = [
        attach_data(started(), str(place))
        for place in write_runs(tmp_path, grid)
    ]
    assert reading(packed)["way"] == KINDS_WAY
    assert packed["data"]["shapes"] == apart["data"]["shapes"]
    assert asked(packed, SETS)["choices"][0] == (
        asked(apart, SETS)["choices"][0]
    )
    assert asked(packed, SOUGHT)["choices"] == asked(apart, SOUGHT)["choices"]
    apart, packed = [
        answered(problem, SOUGHT, "moved") for problem in (apart, packed)
    ]
    assert packed["ml"] == apart["ml"]


def test_mixed_up_runs_and_kinds_are_corrected(tmp_path: Path) -> None:
    """
    名前にも値の大きさにも手がかりが無いと, 1 つのファイルを 1 件として読んで聞
    く. 種類と計算を取り違えて選んでも, 選択肢に並ぶ名前と件の数で気付けて, 同じ
    問いを選び直すだけで直る
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}", ALIKE, RUNS)
    problem = attach_data(started(), str(source))
    assert reading(problem)["way"] == SINGLE_WAY
    [text] = notes(problem, SETS)
    assert "12 件として読みました" in text and SETS_TITLE in text
    assert "force、heat、moved の 3 つ" in text
    assert not asked(problem, SOUGHT)["applies"]

    # 取り違えた読み方
    mixed = answered(problem, SETS, SWAPPED_WAY)
    labels = {item["value"]: item["label"]
              for item in asked(mixed, SETS)["choices"]}
    assert labels[SWAPPED_WAY] == (
        "alpha、beta、delta、gamma の 4 つで 1 件 (3 件として読みます)"
    )
    assert labels[KINDS_WAY] == (
        "force、heat、moved の 3 つで 1 件 (4 件として読みます)"
    )
    assert asked(mixed, SETS)["value_label"] == (
        "alpha、beta、delta、gamma の 4 つで 1 件"
    )
    assert [item["value"] for item in asked(mixed, SOUGHT)["choices"]] == [
        "alpha", "beta", "delta", "gamma"
    ]

    # 選び直した結果は, 初めから正しく選んだのと同じ
    fixed = answered(answered(mixed, SOUGHT, "beta"), SETS, KINDS_WAY)
    right = answered(problem, SETS, KINDS_WAY)
    assert fixed["data"] == right["data"]
    [fault] = [item["message"] for item in check(fixed)
               if item["id"] == SOUGHT]
    assert "beta" in fault and "force、heat、moved から選んで" in fault
    assert [item["id"] for item in check(answered(fixed, SOUGHT, "moved"))
            if item["id"] in (SETS, SOUGHT) or ".compose." in item["id"]] == []


def test_kind_beside_a_pair_is_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    入力と正解の組として読めるフォルダに 3 つ目の種類があると, 使っていないこと
    と, 一緒に使える読み方を, 件の数と一緒に伝える
    """
    eda = pytest.importorskip("ml_eda")
    names = ["inputs", "mask", "targets"]
    source = write_sets(tmp_path / "data", "{kind}/{run}",
                        dict.fromkeys(names, 1.0))
    problem = started()
    monkeypatch.setattr(eda, "guess_kinds", lambda path: {
        "files": 36, "clear": False,
        "plain": {"names": ["inputs", "targets"], "items": ITEMS},
        "readings": [{"names": names, "main": "inputs", "target": "targets",
                      "items": ITEMS, "options": {FOLDERS_OPTION: "pair"}}]
    })
    problem = attach_data(problem, str(source))
    assert list(problem["data"]["shapes"]) == ["array", "target"]
    [text] = notes(problem, SETS)
    assert text.startswith("inputs、targets だけを使い、12 件として読みました。")
    assert [item["label"] for item in asked(problem, SETS)["choices"]] == [
        "inputs、mask、targets の 3 つで 1 件 (12 件として読みます)",
        "inputs、targets の 2 つだけで 1 件 (12 件として読みます)"
    ]
    problem = answered(problem, SETS, KINDS_WAY)
    assert list(problem["data"]["shapes"]) == ["array", "target", "mask"]
    names = problem["ml"]["parts"][0]["compose"]["names"]
    assert "inputs、mask から targets を求める" in names


def test_packed_arrays_are_gathered(tmp_path: Path) -> None:
    """
    1 つの .npz に全ての種類の配列を入れたデータも, フォルダと同じ問いで, 同じ式の
    例になる. 一緒に入れた 1 件に 1 つの値は, 表の列のまま例に入る
    """
    packed_kinds()
    source = write_packed(tmp_path / "plate.npz",
                          {"moved": 0.01, "force": 1.0, "heat": 300.0})
    with np.load(source) as held:
        np.savez(source, **held, speed=np.arange(ITEMS) / 7)
    problem = attach_data(started(), str(source))
    assert problem["data"]["loader"] == FILE_LOADER
    assert problem["data"]["options"] == {EXTRA_OPTION: True}
    assert reading(problem)["way"] == KINDS_WAY and notes(problem, SETS) == []
    assert [item["label"] for item in asked(problem, SETS)["choices"]] == [
        "moved、force、heat の 3 つで 1 件 (12 件として読みます)",
        "moved の 1 つだけで 1 件 (12 件として読みます)"
    ]
    assert [*problem["data"]["shapes"]] == ["array", "force", "heat", "speed"]

    # 先頭の配列を選んでも, 残りの配列が入力になる
    problem = answered(problem, SOUGHT, "moved")
    assert list(problem["data"]["shapes"]) == [
        "array", "target", "heat", "speed"
    ]
    names = problem["ml"]["parts"][0]["compose"]["names"]
    assert "force、heat、speed から moved を求める" in names
    assert [item for item in check(problem) if ".compose." in item["id"]] == []

    # 同じ種類のフォルダに入れ替えても, 答えは残る
    folder = write_sets(tmp_path / "folder", "{kind}/{run}")
    again = attach_data(problem, str(folder))
    assert asked(again, SOUGHT)["value"] == "moved"
    assert again["data"]["options"] == {FOLDERS_OPTION: "pair",
                                        TARGET_OPTION: "moved"}

    # 1 種類だけを使う読み方に戻す
    problem = answered(problem, SETS, SINGLE_WAY)
    assert problem["data"].get("options") is None
    assert "heat" not in problem["data"]["shapes"]


def test_packed_pair_is_kept(tmp_path: Path) -> None:
    """
    入力と正解の名前が分かる .npz は, 今までと同じ 2 つだけを読み, 残りの配列を使う
    ときの答え方を伝える. 2 つだけの .npz では聞かない
    """
    packed_kinds()
    source = write_packed(tmp_path / "grid.npz",
                          {"x": 1.0, "y": 0.01, "heat": 300.0})
    problem = attach_data(started(), str(source))
    assert problem["data"].get("options") is None
    assert list(problem["data"]["shapes"]) == ["array", "target"]
    [text] = notes(problem, SETS)
    assert text.startswith("x、y だけを使い、12 件として読みました。")

    # 問いで選べることは, 読み込みの設定では伝えない
    assert not [text for text in notes(problem, "data.source")
                if "読み込みの設定" in text]
    problem = answered(problem, SETS, KINDS_WAY)
    assert list(problem["data"]["shapes"]) == ["array", "target", "heat"]
    assert notes(problem, SETS) == []

    # 予測する課題では, 読み方を変えず, 勧めもしない
    problem = attach_data(started("predict"), str(source))
    assert problem["data"].get("options") is None
    assert not [text for text in notes(problem, "data.source")
                if "式で組み立てる" in text]

    plain = write_packed(tmp_path / "plain.npz", {"x": 1.0, "y": 0.01})
    problem = attach_data(started(), str(plain))
    assert reading(problem) == {} and not asked(problem, SETS)["applies"]


@pytest.mark.parametrize(("place", "first", "second"), [
    ("{kind}/{run}", "noisy", "clean"), ("{kind}/{run}", "input", "target"),
    ("{kind}/{run}", "inputs", "targets"),
    ("train/{kind}/{run}", "noisy", "clean"),
    ("pair.npz", "noisy", "clean"), ("pair.npz", "input", "target"),
    ("stacked", "x", "y")
])
def test_named_pair_has_example(
    tmp_path: Path, place: str, first: str, second: str
) -> None:
    """
    名前だけで入力と正解が決まる組でも, 置き方によらず, フォルダかファイルに書いて
    あった名前の入った式の例が, 直す所の無いまま入る. 役割とデータのどちらを先に答
    えても同じ
    """
    kinds = {first: 1.0, second: 0.01}
    if place.endswith(FILE_SUFFIX):
        source = write_packed(tmp_path / place, kinds)
    elif place == "stacked":
        source = write_stacked(tmp_path / "data", kinds)
    else:
        source = write_sets(tmp_path / "data", place, kinds)
    problem = attach_data(started(), str(source))
    fields = problem["ml"]["parts"][0]["compose"]
    assert f"F は、{first} から {second} を求めるモデルです" in fields["names"]
    assert fields["terms"] == "差: mse(予測, target)"
    assert "norm(予測 - target) / norm(target)" in fields["measures"]
    label = "求めた配列" if second == "target" else second
    assert fields["uses"] == f"{label} (target と並べる): 予測"
    assert [item for item in check(problem) if ".compose." in item["id"]] == []
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert f"「{first}」" in texts["array"] and f"「{second}」" in texts["target"]

    problem = answer(new_problem("試し"), "ml.use", True)
    problem = answer(attach_data(problem, str(source)), ROLE, COMPOSE)
    assert problem["ml"]["parts"][0]["compose"] == fields


def test_named_pair_leaves_out_filled_part(tmp_path: Path) -> None:
    """
    名前だけで入力と正解が決まる, 長さの違う配列の組では, 短い件の後ろを埋めた所を
    誤差に数えない式の例が入る
    """
    numbers = np.random.default_rng(0)
    for index in range(ITEMS):
        for name in ("noisy", "clean"):
            path = tmp_path / "data" / name / f"{index:03}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, numbers.normal(size=(3, 9 + index % 4)))
    problem = attach_data(started(), str(tmp_path / "data"))
    fields = problem["ml"]["parts"][0]["compose"]
    assert "F は、noisy から clean を求めるモデルです" in fields["names"]
    assert "# clean は、短い件の後ろを埋めて 12 の長さ" in fields["names"]
    assert fields["terms"] == "差: mean(埋めていない所 * (予測 - target)^2)"
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


@pytest.mark.parametrize("written", [None, "差: mae(G(array), target)"])
def test_named_pair_is_filled_when_read_again(
    tmp_path: Path, written: Optional[str]
) -> None:
    """
    例の無いまま保存した, 名前で決まる組の問題は, 開いただけでは変わらず, データを
    読み直すと例が入る. 自分で書いた式と, 例を消した欄はそのまま残す
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}",
                        {"noisy": 1.0, "clean": 1.0})
    full = attach_data(started(), str(source))
    empty = full
    for part in ("names", "terms", "measures", "uses"):
        empty = answer(empty, f"{PART}.compose.{part}", None)
    fields = reread_data(empty)["ml"]["parts"][0].get("compose") or {}
    assert not any(fields.values())

    # 元の名前を残していなかったときの記録
    for trait in empty["data"]["shapes"].values():
        del trait["origin"]
    assert [item["id"] for item in check(empty) if ".compose." in item["id"]]
    if written is not None:
        empty = answer(empty, f"{PART}.compose.terms", written)
    again = reread_data(empty)["ml"]["parts"][0]["compose"]
    if written is None:
        assert again == full["ml"]["parts"][0]["compose"]
    else:
        assert again["terms"] == written and not again.get("names")


def test_packed_arrays_in_prediction(tmp_path: Path) -> None:
    """
    予測する課題に, 正解の決まらない .npz を入れると, 残りの配列も使える役割を伝え
    る
    """
    packed_kinds()
    source = write_packed(tmp_path / "plate.npz", KINDS)
    problem = attach_data(started("predict"), str(source))
    assert problem["data"].get("options") is None
    [text] = [text for text in notes(problem, "data.source")
              if "式で組み立てる" in text]
    assert text.startswith(
        "1 件に使える配列が 3 つ (force、heat、moved) あります。"
    )


def write_stacked(
    root: Path, kinds: dict, sides: tuple = ("",)
) -> Path:
    """
    全ての件を 1 つにまとめた .npy を, 種類ごとに書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    kinds: dict
        種類の名前から値の大きさ
    sides: tuple = ("",)
        ファイルの名前の前に付ける場所 (train/ など). 件の数は 1 つずつ減らす

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    pytest.importorskip("ml_eda.stacked")
    numbers = np.random.default_rng(0)
    for lost, side in enumerate(sides):
        for kind, size in kinds.items():
            path = root / f"{side}{kind}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, numbers.normal(
                size=(ITEMS - lost, 8, 8)
            ).astype("float32") * size)

    return root


def test_stacked_pair_is_read(tmp_path: Path) -> None:
    """
    入力と正解を別々にまとめた .npy は, 学習用とテスト用に分けてあっても, 件の数の
    違いを時刻の数の違いと取り違えずに, 聞かずに組として読む. 一緒に置いた 1 件に
    1 つの値も, 式で使える
    """
    source = write_stacked(tmp_path / "data", {"X": 1.0, "y": 0.01},
                           ("train/", "test/"))
    for side, count in (("train", ITEMS), ("test", ITEMS - 1)):
        np.save(source / side / "speed.npy", np.arange(count) / 7)
    problem = attach_data(started(), str(source))
    assert problem["data"].get("options") is None
    assert [*problem["data"]["shapes"]] == ["array", "target", "speed"]
    assert reading(problem) == {} and not asked(problem, SETS)["applies"]
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert texts["speed"].endswith("同じフォルダに入れた、1 件に 1 つの値")
    assert "正解の配列「y」" in texts["target"]
    assert any("train に分けた配列をまとめて読みました" in text
               for text in notes(problem, "data.source"))


@pytest.mark.parametrize("sides", [("",), ("train/", "test/")])
def test_stacked_kinds_are_gathered(tmp_path: Path, sides: tuple) -> None:
    """
    3 種類の配列を別々にまとめた .npy も, 求めたい配列を選ぶだけで, フォルダと同じ
    式の例になる. 1 つのファイルを 1 件とも読めるときだけ, まとめ方を聞く
    """
    source = write_stacked(tmp_path / "data", KINDS, sides)
    problem = attach_data(started(), str(source))
    assert problem["data"]["options"] == {FOLDERS_OPTION: STACKED_WAY}
    assert reading(problem)["way"] == KINDS_WAY
    assert asked(problem, SETS)["applies"] == (len(sides) == 1)
    problem = answered(problem, SOUGHT, "moved")
    assert [*problem["data"]["shapes"]] == ["array", "target", "heat"]
    names = problem["ml"]["parts"][0]["compose"]["names"]
    assert "force、heat から moved を求める" in names
    assert [item for item in check(problem) if ".compose." in item["id"]] == []

    # 1 件ずつのファイルに入れ替えても, 答えは残る
    folder = write_sets(tmp_path / "folder", "{kind}/{run}")
    again = attach_data(problem, str(folder))
    assert asked(again, SOUGHT)["value"] == "moved"
    assert again["data"]["options"] == {FOLDERS_OPTION: "pair",
                                        TARGET_OPTION: "moved"}

    # 予測する課題では, 残りの配列を使える役割を伝える
    problem = attach_data(started("predict"), str(source))
    [text] = [text for text in notes(problem, "data.source")
              if "式で組み立てる" in text and "使える配列" in text]
    assert text.startswith(
        "1 件に使える配列が 3 つ (force、heat、moved) あります。"
    )


def test_packed_names_match_eda(tmp_path: Path) -> None:
    """
    .npz の読み込みの名前と設定の名前が, ML-EDA と同じ
    """
    packed_kinds()
    eda = pytest.importorskip("ml_eda")
    source = write_packed(tmp_path / f"plate{FILE_SUFFIX}", KINDS)
    assert eda.detect(source)[0]["loader"] == FILE_LOADER
    [entry] = [item for item in eda.describe_loaders()
               if item["name"] == FILE_LOADER]
    assert {EXTRA_OPTION, INPUT_OPTION, TARGET_OPTION} <= {*entry["options"]}


def test_classes_stay_classes(tmp_path: Path) -> None:
    """
    中のファイルの名前がそろうだけのクラスごとのフォルダは, 今までどおり 1 つの
    ファイルを 1 件として読む. 答えると, 聞かなくなる
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}",
                        {"cube": 1.0, "ball": 1.0})
    problem = attach_data(started(), str(source))
    assert list(problem["data"]["shapes"]) == ["array", "label"]
    assert problem["data"]["shapes"]["label"]["names"] == ["ball", "cube"]
    assert problem["data"].get("options") is None
    assert len(notes(problem, SETS)) == 1
    problem = answer(problem, SETS, SINGLE_WAY)
    assert stale_reading(problem) == [] and notes(problem, SETS) == []


def test_written_name_gathers(tmp_path: Path) -> None:
    """
    手がかりの無いフォルダでも, 種類の名前を式に書けば 1 件に集める
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}", ALIKE)
    problem = attach_data(started(), str(source))
    assert reading(problem)["way"] == SINGLE_WAY
    problem = answer(problem, NAMES, "F: モデル array, 画像 heat -> 1")
    assert stale_reading(problem) != []
    problem = reread_data(problem)
    assert list(problem["data"]["shapes"]) == ["array", "heat", "moved"]
    assert stale_reading(problem) == []


def test_role_decides_sets(tmp_path: Path) -> None:
    """
    予測などの学習のコードを使う課題では読み方を変えず, 2 種類以上の配列に見え
    るときだけ, 使える役割を伝える. 役割を変えると読み直しを求める
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}")
    problem = attach_data(started("predict"), str(source))
    assert problem["data"].get("options") is None
    assert not asked(problem, SETS)["applies"]
    [text] = [text for text in notes(problem, "data.source")
              if "12 組あります" in text]
    assert "force、heat、moved" in text and "「式で組み立てる」" in text

    # 役割を変えて読み直した結果は, 答えてから入れたのと同じ
    changed = answered(problem, ROLE, "compose")
    assert changed["data"] == attach_data(started(), str(source))["data"]
    assert answered(changed, ROLE, "predict")["data"] == problem["data"]

    # クラスごとのフォルダには勧めない
    source = write_sets(tmp_path / "classes", "{kind}/{run}",
                        {"cube": 1.0, "ball": 1.0})
    problem = attach_data(started("predict"), str(source))
    assert not [text for text in notes(problem, "data.source")
                if "組あります" in text]


def test_unused_first_array_is_told(tmp_path: Path) -> None:
    """
    求めたい配列が先頭に置かれると, 新しいデータの計算にもその配列が要るので, 使
    う値の式に出てこないことを伝える. 選ぶと, 別の配列が先頭になる
    """
    kinds = {"deform": 0.01, "force": 1.0, "heat": 300.0}
    source = write_sets(tmp_path / "data", "{kind}/{run}", kinds)
    problem = attach_data(started(), str(source))
    for part, text in {
        "names": "F: モデル 画像 force, 画像 heat -> array と同じ",
        "terms": "差: mse(F(force, heat), array)",
        "uses": "ずれ: F(force, heat)"
    }.items():
        problem = answer(problem, f"{PART}.compose.{part}", text)
    [text] = notes(problem, SOUGHT)
    assert "array (deform の配列)" in text and SOUGHT_TITLE in text

    # 自分で書いた式は変わらない
    chosen = answered(problem, SOUGHT, "deform")
    assert notes(chosen, SOUGHT) == []
    assert chosen["ml"]["parts"][0]["compose"] == (
        problem["ml"]["parts"][0]["compose"]
    )
    assert "target" in chosen["data"]["shapes"]


def test_lacking_items_are_left_out(tmp_path: Path) -> None:
    """
    種類の足りない計算は, 画像の組と同じように除いて読み, 選択肢の件の数にも入れ
    ない
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}")
    (source / "003/heat.npy").unlink()
    problem = attach_data(started(), str(source))
    assert reading(problem)["way"] == KINDS_WAY
    assert "(11 件として読みます)" in asked(problem, SETS)["choices"][0]["label"]
    assert any("heat" in text for text in notes(problem, "data.source"))


@pytest.mark.parametrize("held", [6, 5])
def test_few_items_stay_out_of_example(tmp_path: Path, held: int) -> None:
    """
    半分より少ない件にしか無い種類は, 式の例に入れない (入れると, 残りの件を学習に
    使えない). 式で使える名前には残し, 使うとどうなるかを伝える
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}")
    for index in range(held, ITEMS):
        (source / f"heat/{index:03}.npy").unlink()
    problem = attach_data(started(), str(source))
    if reading(problem)["way"] != KINDS_WAY:
        problem = answered(problem, SETS, KINDS_WAY)
    problem = answered(problem, SOUGHT, "moved")
    few = held < ITEMS // 2
    names = problem["ml"]["parts"][0]["compose"]["names"]
    assert ("heat" in names) != few
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert ("12 件のうち 5 件にしか無い" in texts["heat"]) == few

    # 書き出す件は, 式で使う種類がそろうもの
    recipe = recipe_from(problem)["recipe"]
    assert ("heat" in [
        item["name"] for item in recipe.get("materials", [])
    ]) != few
    assert ("heat" in [
        item.get("column") for item in recipe.get("steps", [])
    ]) != few


def formed(shape: str = "field") -> dict:
    """
    計算の結果をまねる課題の形に答えた, データを入れる前の問題の設定を作る関数

    Parameters
    ----------
    shape: str = "field"
        出すものの形

    Returns
    ----------
    problem: dict
        問題の設定 (役割は, 自動で「予測する」に決まる)
    """
    pytest.importorskip("ml_eda.arraykinds")
    problem = answer(new_problem("試し"), "ml.use", True)
    for name, value in (("keeps", ["answers"]), ("materials", ["field"]),
                        ("shapes", [shape]), ("clues", ["simulation"])):
        problem = answer(problem, f"{PART}.{name}", value)
    assert get_value(problem, ROLE) == "predict"

    return problem


def test_role_follows_inputs(tmp_path: Path) -> None:
    """
    自動で決まる役割は, 正解のほかに 2 種類以上の配列があるデータなら「式で組み立て
    る」, 入力が 1 種類のデータなら「予測する」にする. データを先に入れても同じ
    """
    source = str(write_sets(tmp_path / "many", "{kind}/{run}"))
    pair = write_sets(tmp_path / "pair", "{kind}/{run}")
    shutil.rmtree(pair / "heat")
    problem = attach_data(formed(), source)
    assert get_value(problem, ROLE) == COMPOSE
    assert reading(problem)["way"] == KINDS_WAY
    assert stale_reading(problem) == []
    [text] = [text for text in notes(problem, "data.source")
              if "役割を「式で組み立てる」にしました" in text]
    assert "force、heat、moved の 3 つの配列" in text
    problem = answered(problem, SOUGHT, "moved")
    assert "force、heat から moved を求める" in (
        problem["ml"]["parts"][0]["compose"]["names"]
    )

    # 入力が 1 種類のデータに替えれば戻る
    assert get_value(attach_data(problem, str(pair)), ROLE) == "predict"
    assert get_value(attach_data(formed(), str(pair)), ROLE) == "predict"

    # 先にデータを入れて, 課題の形に後で答えたとき
    late = attach_data(answer(new_problem("試し"), "ml.use", True), source)
    assert get_value(late, ROLE) is None
    for name in ("keeps", "materials", "shapes", "clues"):
        key = f"{PART}.{name}"
        late = answer(late, key, get_value(formed(), key))
    assert get_value(late, ROLE) == COMPOSE
    assert reading(reread_data(late))["way"] == KINDS_WAY


@pytest.mark.parametrize("shape", ["value", "class", "field"])
@pytest.mark.parametrize("place", ["{run}/{kind}", "{kind}/{run}"])
def test_value_beside_field_is_read(
    tmp_path: Path, place: str, shape: str
) -> None:
    """
    場と 1 件に 1 つの値を分けて置いたフォルダは, 1 つのファイルを 1 件としては読
    めないので, 「予測する」でも 1 件に集めて読む. 値は, 目的変数に選べる列になる
    """
    pytest.importorskip("ml_eda.arrayvalues")
    source = write_sets(tmp_path / "data", place, {"force": 1.0})
    write_sets(source, place, {"speed": 1.0}, shape=(1,))
    problem = attach_data(formed(shape), str(source))
    assert get_value(problem, ROLE) == "predict"
    assert problem["data"]["options"] == {FOLDERS_OPTION: "pair"}
    assert problem["data"]["shapes"]["array"]["shape"] == [1, 8, 8]
    assert "speed" in get_value(problem, "information.columns")
    record = reading(problem)
    assert (record["way"], record["values"]) == (KINDS_WAY, ["speed"])

    # 値は使えるので, 使わないとも, 役割を変えるようにとも伝えない
    texts = notes(problem, "data.source")
    assert not [text for text in texts
                if "使いません" in text or "組あります" in text]

    # 読み直しても同じで, 役割を替えて戻しても止まらない
    assert stale_reading(problem) == []
    assert reread_data(problem)["data"] == problem["data"]
    composed = reread_data(answer(problem, ROLE, "compose"))
    assert list(composed["data"]["shapes"])[0] == "array"

    # 「式で組み立てる」で値を求めたい配列に選んでいても, 予測では目的変数に選ぶ
    composed = answered(composed, SOUGHT, "speed")
    back = reread_data(answer(composed, ROLE, "predict"))
    assert back["data"] == problem["data"]


@pytest.mark.parametrize(("first", "second", "told"), [
    ("section", "size", "どれを求めるかは、名前から決められません"),
    ("before", "after", "名前から、after を求めたい配列 (正解) としました")
])
def test_apart_arrays_ask_the_answer(
    tmp_path: Path, first: str, second: str, told: str
) -> None:
    """
    形の違う 2 種類の配列を分けて置いたフォルダも, 「予測する」で 1 件に集めて読む.
    どちらを正解にしたかと, 名前で決めたのかを伝え, 選ぶと入れ替える
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}", {first: 1.0})
    write_sets(source, "{run}/{kind}", {second: 1.0}, shape=(3,))
    problem = attach_data(formed(), str(source))
    assert get_value(problem, ROLE) == "predict"
    shapes = problem["data"]["shapes"]
    assert shapes["array"]["shape"] == [1, 8, 8]
    assert shapes["target"]["shape"] == [1, 3]
    [found] = [item for item in inspect_data(problem)["findings"]
               if item["id"] == SOUGHT]
    assert told in found["message"] and f"「{SOUGHT_TITLE}」" in (
        found["message"]
    )
    assert found["level"] == ("info" if "名前から、" in told else "warning")

    # 選ぶと, もう一方が入力になる. 選んだ後は伝えない
    item = asked(problem, SOUGHT)
    assert item["applies"] and "式の例" not in item["help"]
    problem = answered(problem, SOUGHT, first)
    shapes = problem["data"]["shapes"]
    assert shapes["array"]["shape"] == [1, 3]
    assert shapes["target"]["shape"] == [1, 8, 8]
    assert notes(problem, SOUGHT) == []
    assert reread_data(problem)["data"] == problem["data"]


@pytest.mark.parametrize("place", ["{kind}/{run}", "run_{run}/{kind}", None])
def test_same_shapes_ask_the_answer(
    tmp_path: Path, place: Optional[str]
) -> None:
    """
    同じ形の 2 種類の配列も, 配列を出す課題なら「予測する」で 1 件に集めて読む. 1
    つのファイルを 1 件とすると, 入力ごとの正解が無く学習できない. どちらを求めるか
    を, 選ぶまで警告で聞く
    """
    kinds = {"force": 1.0, "moved": 0.01}
    source = str(write_stacked(tmp_path / "data", kinds) if place is None else
                 write_sets(tmp_path / "data", place, kinds))
    problem = attach_data(formed(), source)
    assert get_value(problem, ROLE) == "predict"
    assert stale_reading(problem) == []
    [found] = [item for item in inspect_data(problem)["findings"]
               if item["id"] == SOUGHT]
    assert found["level"] == "warning"
    assert "どれを求めるかは、名前から決められません" in found["message"]
    for sought, other in (("force", "moved"), ("moved", "force")):
        problem = answered(problem, SOUGHT, sought)
        shapes = problem["data"]["shapes"]
        assert (shapes["array"]["origin"], shapes["target"]["origin"]) == (
            other, sought
        )
        assert notes(problem, SOUGHT) == []

    # 1 件に 1 つの値を出す課題に答え直すと, 今までと同じ読み方に戻す
    valued = answer(problem, f"{PART}.shapes", ["value"])
    assert stale_reading(valued) == [ROLE]
    valued = reread_data(valued)
    assert reading(valued)["way"] == SINGLE_WAY
    assert not asked(valued, SOUGHT)["applies"]

    # 前に入れたデータの記録には asks が無い. 読み方を変えない
    valued["data"]["reading"]["sets"].pop("asks")
    old = answer(valued, f"{PART}.shapes", ["field"])
    assert stale_reading(old) == []
    assert reread_data(old)["data"] == old["data"]


@pytest.mark.parametrize("shape", ["value", "field"])
def test_run_files_are_settled(tmp_path: Path, shape: str) -> None:
    """
    計算ごとの .npz は, 何も選ばなくても 1 件に集まる. 値を出す課題では, 読み直しを
    求めない. 配列を出す課題では, どちらを求めるかを聞く
    """
    apart = write_sets(tmp_path / "apart", "{run}/{kind}", {"force": 1.0})
    second, size = ("speed", (1,)) if shape == "value" else ("moved", (8, 8))
    write_sets(apart, "{run}/{kind}", {second: 1.0}, shape=size)
    place = tmp_path / "runs"
    place.mkdir()
    for run in sorted(apart.iterdir()):
        np.savez(place / f"{run.name}.npz", **{
            path.stem: np.load(path) for path in sorted(run.iterdir())
        })
    problem = attach_data(formed(shape), str(place))
    assert stale_reading(problem) == []
    assert reread_data(problem)["data"] == problem["data"]
    assert asked(problem, SOUGHT)["applies"] == (shape == "field")
    if shape == "field":
        problem = answered(problem, SOUGHT, "force")
        assert problem["data"]["shapes"]["target"]["origin"] == "force"
    else:
        assert "speed" in get_value(problem, "information.columns")


def test_doubtful_names_are_paired(tmp_path: Path) -> None:
    """
    クラスごとのフォルダかもしれない名前でも, 配列を出す課題では 1 件に集めて読む.
    種類と件のどちらで集めたのか分からない名前では, 選び直せる
    """
    kinds = {"plate": 1.0, "shell": 1.0}
    source = write_sets(tmp_path / "data", "{kind}/{run}", kinds)
    problem = attach_data(formed(), str(source))
    assert not reading(problem)["clear"]
    assert not asked(problem, SETS)["applies"]
    problem = answered(problem, SOUGHT, "plate")
    assert problem["data"]["shapes"]["target"]["origin"] == "plate"
    classed = attach_data(formed("class"), str(source))
    assert reading(classed)["way"] == SINGLE_WAY
    assert notes(classed, SOUGHT) == []

    # 計算の名前も言葉のとき
    source = write_sets(tmp_path / "words", "{run}/{kind}", kinds, runs=RUNS)
    problem = attach_data(formed(), str(source))
    choices = asked(problem, SETS)["choices"]
    assert [item["value"] for item in choices] == [KINDS_WAY, SWAPPED_WAY]
    names = [reading_names(problem)]
    [text] = notes(problem, SOUGHT)
    assert f"「{SETS_TITLE}」" in text
    problem = answered(problem, SETS, SWAPPED_WAY)
    names.append(reading_names(problem))
    assert sorted(map(sorted, names)) == [[*sorted(RUNS)], [*kinds]]


def reading_names(problem: dict) -> list[str]:
    """
    求めたい配列に選べる, 種類の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: list[str]
        名前
    """
    names = [item["value"] for item in asked(problem, SOUGHT)["choices"]]

    return names


def test_chosen_prediction_asks_the_answer(tmp_path: Path) -> None:
    """
    3 種類の配列のデータで「予測する」を選び直すと, 正解が付くまで学習できないこと
    と, 残りの配列は入力に使わないことを伝える
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}")
    problem = answer(attach_data(formed(), str(source)), ROLE, "predict")
    problem = reread_data(problem) if stale_reading(problem) else problem
    assert reading(problem)["way"] == KINDS_WAY
    [text] = notes(problem, SOUGHT)
    assert "選ぶまでは、正解が無いので学習できません" in text
    problem = answered(problem, SOUGHT, "moved")
    shapes = problem["data"]["shapes"]
    assert shapes["target"]["origin"] == "moved"
    [text] = notes(problem, SOUGHT)
    assert "入力に 1 種類の配列だけを使います" in text


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("values", [("level",), ("level", "done")])
def test_single_array_settles(
    tmp_path: Path, values: tuple, early: bool
) -> None:
    """
    配列 1 つと 1 件に 1 つの値を並べたフォルダで, 予測で配列を出すと答えても, 読み直
    しを求め続けない. 選ぶ配列が 1 種類なので, 求めたい配列は聞かない
    """
    numbers, source = np.random.default_rng(0), tmp_path / "data"
    source.mkdir()
    np.save(source / "obs.npy", numbers.normal(size=(40, 4)))
    for name in values:
        np.save(source / f"{name}.npy", numbers.normal(size=40))
    predicting = answer(started(), ROLE, "predict")
    plain = attach_data(predicting, str(source))
    problem = attach_data(
        answer(predicting, TARGET_KIND, "array"), str(source)
    ) if early else reread_data(answer(plain, TARGET_KIND, "array"))
    assert stale_reading(problem) == []
    assert not asked(problem, SOUGHT)["applies"]
    for found in (plain, problem):
        assert inspect_data(found)["overview"]["rows"] == 40


def test_apart_arrays_stay_apart(tmp_path: Path) -> None:
    """
    形の違う 2 つのフォルダでも, クラスを出す課題では, クラスごとのフォルダかもし
    れないので, 今までどおり止まる. 値を出す課題では, 求めたい配列を聞かない
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}", {"cube": 1.0})
    write_sets(source, "{kind}/{run}", {"ball": 1.0}, shape=(3,))
    with pytest.raises(ValueError, match="件ごとに大きさが違います"):
        attach_data(formed("class"), str(source))
    problem = attach_data(formed("value"), str(source))
    assert not asked(problem, SOUGHT)["applies"]
    assert notes(problem, SOUGHT) == []


@pytest.mark.parametrize("kinds, role", [
    (KINDS, COMPOSE), ({"x": 1.0, "y": 0.01, "heat": 300.0}, "predict")
])
def test_role_follows_packed_arrays(
    tmp_path: Path, kinds: dict, role: str
) -> None:
    """
    1 つの .npz でも, 自動で決まる役割は同じ. 入力と正解の名前が分かるファイルの残
    りの配列は, 座標の格子のこともあるので, 役割を変えない
    """
    packed_kinds()
    source = write_packed(tmp_path / "plate.npz", kinds)
    problem = attach_data(formed(), str(source))
    assert get_value(problem, ROLE) == role
    assert (problem["data"].get("options") is None) == (role == "predict")


def test_chosen_role_is_kept(tmp_path: Path) -> None:
    """
    自分で選んだ「予測する」と, 役割をデータから決める前に入れたデータの問題の役割
    は, 入力の配列が 2 種類以上あっても変えない
    """
    source = str(write_sets(tmp_path / "many", "{kind}/{run}"))
    chosen = attach_data(answer(formed(), ROLE, "predict"), source)
    assert get_value(chosen, ROLE) == "predict"
    again = answer(attach_data(formed(), source), ROLE, "predict")
    assert get_value(reread_data(again), ROLE) == "predict"

    # 前の問題には, 種類がそろうかの記録が無い
    old = attach_data(formed(), source)
    old["ml"]["parts"][0] |= {"role": "predict", "settled": "predict"}
    old["data"]["reading"]["sets"] |= {"way": SINGLE_WAY}
    old["data"]["reading"]["sets"].pop("gathered")
    old["data"]["options"] = None
    assert get_value(reread_data(old), ROLE) == "predict"
    assert get_value(attach_data(old, source), ROLE) == "predict"
    assert get_value(
        answer(old, f"{PART}.clues", ["labels"]), ROLE
    ) == "predict"


def test_other_data_forgets_answers(tmp_path: Path) -> None:
    """
    別の種類の配列のデータを入れると, 前のデータへの答えを消す. 同じ種類なら残す
    """
    first = write_sets(tmp_path / "first", "{run}/{kind}")
    problem = answered(attach_data(started(), str(first)), SOUGHT, "moved")
    more = write_sets(tmp_path / "more", "{kind}/{run}")
    kept = attach_data(problem, str(more))
    assert asked(kept, SOUGHT)["value"] == "moved"
    assert "target" in kept["data"]["shapes"] and stale_reading(kept) == []

    other = write_sets(tmp_path / "other", "{run}/{kind}",
                       {"load": 1000.0, "stress": 1.0})
    problem = attach_data(problem, str(other))
    assert asked(problem, SOUGHT)["value"] is None

    # 2 種類なら, 選ばなくても片方を正解にする. 名前で決めたのでなければ, そう書く
    assert list(problem["data"]["shapes"]) == ["array", "target"]
    assert [item["label"] for item in asked(problem, SOUGHT)["choices"]] == [
        "load", "stress (名前から決められないので、仮に求めたい配列としました)"
    ]


def test_chosen_way_is_kept(tmp_path: Path) -> None:
    """
    読み方を設定で選んでいれば, 答えで替えない
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}")
    problem = attach_data(started(), str(source),
                          options={FOLDERS_OPTION: "class"})
    assert problem["data"]["options"] == {FOLDERS_OPTION: "class"}
    assert reading(problem) == {} and stale_reading(problem) == []
    assert not asked(problem, SETS)["applies"]


def test_unknown_answers_are_refused(tmp_path: Path) -> None:
    """
    入れたデータの種類の名前でないものは, 求めたい配列に選べない
    """
    problem = attach_data(started(), str(
        write_sets(tmp_path / "data", "{run}/{kind}")
    ))
    for key, value in ((SOUGHT, "cold"), (SETS, "each")):
        with pytest.raises(ValueError, match="選択肢から選んで"):
            answer(problem, key, value)


@pytest.mark.parametrize(("shape", "line"), [
    ((16,), "heat_field = reshape(heat, -1, 1, 16)"),
    ((6, 6, 6), "heat_field = reshape(heat, -1, 1, 6, 6, 6)"),
    ((3, 8, 8), "F: モデル array, heat -> target と同じ")
])
def test_example_fits_shapes(tmp_path: Path, shape: tuple, line: str) -> None:
    """
    式の例は, 配列の空間の次元の数に合わせてあり, 直す所が無い
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}", shape=shape)
    problem = answered(attach_data(started(), str(source)), SOUGHT, "moved")
    compose = problem["ml"]["parts"][0]["compose"]
    assert line in compose["names"].splitlines()
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


@pytest.mark.parametrize(("waves", "shape", "lines"), [
    (("force",), (8, 8), (
        "array_real = real(array)", "array_imag = imag(array)",
        "F: モデル array_real, array_imag, 画像 heat -> target と同じ",
        "予測 = F(array_real, array_imag, heat)"
    )),
    (("heat",), (16,), (
        "heat_real = reshape(real(heat), -1, 1, 16)",
        "heat_imag = reshape(imag(heat), -1, 1, 16)",
        "F: モデル array, heat_real, heat_imag -> target と同じ"
    )),
    (("moved",), (8, 8), (
        "target_real = real(target)", "target_imag = imag(target)",
        "F: モデル array, 画像 heat -> re は target_real と同じ, "
        "im は target_imag と同じ",
        "予測 = complex(F(array, heat)[0], F(array, heat)[1])"
    )),
    (("force", "heat", "moved"), (3, 8, 8), (
        "F: モデル array_real, array_imag, heat_real, heat_imag -> "
        "re は target_real と同じ, im は target_imag と同じ",
    ))
])
def test_example_splits_complex(
    tmp_path: Path, waves: tuple, shape: tuple, lines: tuple
) -> None:
    """
    複素数の配列がある組でも, 実部と虚部に分けて渡す, 直す所の無い例が入る
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}", shape=shape,
                        waves=waves)
    problem = answered(attach_data(started(), str(source)), SOUGHT, "moved")
    compose = problem["ml"]["parts"][0]["compose"]
    assert {*lines} <= {*compose["names"].splitlines()}
    assert "実部と虚部に分けて計算します" in compose["names"]
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


def test_example_avoids_complex_parts(tmp_path: Path) -> None:
    """
    実部と虚部に付ける名前がデータの名前と重なれば, 別の値を使う例は入れない. 実数
    の配列だけなら, 重ならない
    """
    kinds = {"force": 1.0, "heat": 300.0, "heat_real": 300.0, "moved": 0.01}
    for name, waves in (("apart", ()), ("same", ("heat",))):
        source = write_sets(tmp_path / name, "{run}/{kind}", kinds,
                            waves=waves)
        problem = answered(attach_data(started(), str(source)), SOUGHT,
                           "moved")
        compose = problem["ml"]["parts"][0].get("compose") or {}
        assert bool(compose.get("names")) == (not waves), name


@pytest.mark.parametrize(("sought", "label"), [
    ("target", "求めた配列"), ("予測", "求めた配列"), ("F", "求めた配列"),
    ("array", "求めた配列"), ("heat_field", "求めた配列"), ("mask", "mask")
])
def test_example_avoids_names(
    tmp_path: Path, sought: str, label: str
) -> None:
    """
    求めたい配列の名前が, 例の式で使う名前と同じでも, 直す所の無い例が入る
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}",
                        {"force": 1.0, "heat": 300.0, sought: 0.01})
    problem = attach_data(started(), str(source))
    if reading(problem)["way"] == SINGLE_WAY:
        problem = answered(problem, SETS, KINDS_WAY)
    problem = answered(problem, SOUGHT, sought)
    compose = problem["ml"]["parts"][0]["compose"]
    assert compose["uses"] == f"{label} (target と並べる): 予測"
    assert f"から {sought} を求める" in compose["names"]
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


def test_example_avoids_data_names(tmp_path: Path) -> None:
    """
    入力の配列や表の列の名前が, 例のモデルや予測した値の名前と同じなら, 例の側の名
    前を替える
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}",
                        {"A": 1.0, "F": 30.0, "u": 0.01})
    (source / "metadata.csv").write_text("file_name,予測\n" + "".join(
        f"{index:03}/A.npy,{index / 7}\n" for index in range(ITEMS)
    ), "utf-8")
    problem = answered(attach_data(started(), str(source)), SOUGHT, "u")
    assert "予測" in problem["data"]["shapes"]
    compose = problem["ml"]["parts"][0]["compose"]
    assert "G は、A、F から u を求めるモデルです" in compose["names"]
    assert "G: モデル array, 画像 F -> target と同じ" in compose["names"]
    assert compose["uses"] == "u (target と並べる): 予測した値"
    assert [item for item in check(problem) if ".compose." in item["id"]] == []


@pytest.mark.parametrize(("size", "port"), [
    ((5, 6), "画像 heat"), ((16, 16), "画像 heat"), ((4, 4), "heat"),
    ((3, 4), "heat"), ((9,), "heat")
])
def test_example_reads_coarse_fields(
    tmp_path: Path, size: tuple, port: str
) -> None:
    """
    格子の細かさが違う場も, 縦と横の場として式の例に入れる. 回転や移動の行列に多い
    大きさは, 場とみなさない
    """
    source = write_sets(tmp_path / "data", "{run}/{kind}")
    for path in source.rglob("heat.npy"):
        np.save(path, np.random.default_rng(0).normal(size=size) * 300)
    problem = answered(attach_data(started(), str(source)), SOUGHT, "moved")
    names = problem["ml"]["parts"][0]["compose"]["names"]
    assert f"F: モデル array, {port} -> target と同じ" in names


def test_kind_named_like_target_is_apart(tmp_path: Path) -> None:
    """
    種類の名前に y があっても, 選んだ正解と取り違えない
    """
    source = write_sets(tmp_path / "data", "{kind}/{run}",
                        {"x": 1.0, "y": 1.0, "q": 100.0})
    problem = attach_data(started(), str(source))
    if reading(problem)["way"] == SINGLE_WAY:
        problem = answered(problem, SETS, KINDS_WAY)
    problem = answered(problem, SOUGHT, "q")
    assert data_names(problem, ["array", "y", "target"]) == {
        "array": "x", "y": "y", "target": "target"
    }

    # y という種類の無いデータでは, 今までと同じ名前
    problem = attach_data(started(), str(
        write_sets(tmp_path / "plain", "{run}/{kind}")
    ))
    problem = answered(problem, SOUGHT, "moved")
    assert data_names(problem, ["array", "heat", "target"]) == {
        "array": "x", "heat": "heat", "target": "y"
    }


@pytest.mark.parametrize("dropped", ["shapes", "origin"])
@pytest.mark.parametrize("place", [None, "{kind}/{run}", "plate.npz"])
def test_old_records_are_read(
    tmp_path: Path, place: Optional[str], dropped: str
) -> None:
    """
    前に作った問題の設定のように, 形の記録が無いか, 記録に種類の名前が無くても,
    問いの一覧, 使える名前, 式の例, 書き出しのどれも止まらない. 求めたい配列を選
    んだのかが分からないときに, 選ぶようにも勧めない
    """
    if place is None:
        path = tmp_path / "waves.npz"
        wave = np.random.default_rng(0).normal(size=(12, 1, 16))
        np.savez(path, x=wave.astype("float32"), y=wave.astype("float32"))
        problem = attach_data(started(), str(path))
    else:
        if place.endswith(FILE_SUFFIX):
            packed_kinds()
            path = write_packed(tmp_path / place, KINDS)
        else:
            path = write_sets(tmp_path / "data", place)
        problem = attach_data(started(), str(path))
        problem = answered(problem, SOUGHT, "moved")
    if dropped == "shapes":
        problem["data"].pop("shapes")
    else:
        for trait in problem["data"]["shapes"].values():
            trait.pop("origin", None)

    # 名前は出せないが, 正解の配列であることは伝わる
    texts = {item["name"]: item["text"] for item in known_names(problem)}
    assert texts["target"] == "正解の配列"
    assert questions(problem) and check(problem)
    for part, text in (
        ("names", "G: モデル array -> target と同じ"),
        ("terms", "差: mse(G(array), target)"), ("measures", None),
        ("uses", "結果: 2 * target")
    ):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    if dropped == "shapes":
        assert notes(problem, SOUGHT) == []
    make_project(problem, tmp_path / "project", accept_errors=True)
    assert (tmp_path / "project" / "train.py").is_file()

    # 役割を選び直しても, 読み直しても止まらない
    again = answer(answer(problem, ROLE, "predict"), ROLE, "compose")
    assert questions(again)
    assert "target" in reread_data(problem)["data"]["shapes"]


@pytest.mark.parametrize(("place", "kinds", "sought", "waves"), [
    ("{run}/{kind}", KINDS, "moved", ()),
    ("{kind}/{run}", {"x": 1.0, "y": 1.0, "q": 100.0}, "q", ()),
    ("{run}/{kind}", KINDS, "moved", ("heat",))
])
def test_train_on_sets(
    tmp_path: Path, place: str, kinds: dict, sought: str, waves: tuple
) -> None:
    """
    求めたい配列を選んだだけの問題から書き出したプロジェクトの学習が, 書き換え
    ずに終わりまで通り, 選んだ配列に近づく. 複素数の配列と実数の配列が混ざってい
    ても同じ (正解も複素数になる)
    """
    for module in TRAINING:
        pytest.importorskip(module)
    source = write_sets(tmp_path / "data", place, kinds, waves=waves)

    # 正解を, ほかの配列から決まる値に替える
    first, second = [name for name in kinds if name != sought]
    for path in sorted(source.rglob("*.npy")):
        if sought in path.relative_to(source).with_suffix("").parts:
            place = path.relative_to(source).as_posix()
            left, right = [np.load(source / place.replace(sought, name))
                           for name in (first, second)]
            np.save(path, left / kinds[first] + right / kinds[second])
    problem = attach_data(started(), str(source),
                          copy_to=str(tmp_path / "copies"))
    if reading(problem)["way"] == SINGLE_WAY:
        problem = answered(problem, SETS, KINDS_WAY)
    problem = answered(problem, SOUGHT, sought)
    project = tmp_path / "project"
    # 困りごとなど, 学習のコードに関わらない問いには答えていない
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=60", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [history] = (project / "outputs/compose").glob("*/*/history.csv")
    losses = [float(row.split(",")[1])
              for row in history.read_text("utf-8").splitlines()[1:]]
    assert losses[-1] < losses[0] * 0.5
    shutil.rmtree(project)


def test_names_match_eda() -> None:
    """
    読み方の設定の名前と値は, ML-EDA のものと同じ
    """
    eda = pytest.importorskip("ml_eda")
    pairs = pytest.importorskip("ml_eda.filepairs")
    pytest.importorskip("ml_eda.arraykinds")
    assert {INPUT_OPTION, TARGET_OPTION} <= {*eda.OPTION_NAMES}
    named = {**OPTION_VALUES[FOLDERS_OPTION]}
    name = named.pop(STACKED_WAY)
    # 種類の違うファイルも足す読み方の値と名前は, test_every_kind.py で確かめる
    named.pop(EVERY_WAY)
    assert named == pairs.FOLDER_WAYS

    # まとめた配列を読める ML-EDA では, その値と名前も
    stacked = pytest.importorskip("ml_eda.stacked")
    assert (STACKED_WAY, name) == (stacked.STACKED_WAY, stacked.STACKED_NAME)
