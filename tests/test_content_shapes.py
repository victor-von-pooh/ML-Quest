"""
入れたデータの 1 件の形を求めて残すことを確認するテスト
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, answer_version, attach_data, new_problem, questions, reread_data
)
from ml_quest.compose import read_compose
from ml_quest.compose_check import UNEVEN_CHANNELS, UNEVEN_PARTS
from ml_quest.compose_role import (
    FIT_HINT, LOST_HINT, PART_HINT, STOP_HINT, movable_step, unfit_sentence
)
from ml_quest.content_shapes import content_shapes
from ml_quest.questions import PART

# 式で使うものの問い
NAMES = f"{PART}.compose.names"

# 画像の課題で, 形を変えて合わせる場合の文
RESIZED = FIT_HINT.format(step="画像のリサイズ")

# 件数
ITEMS = 12


def read(kind: str, rows: Optional[dict] = None, **source: Any) -> Any:
    """
    ML-EDA の Data の代わりに, 形を求めるのに要る所だけを持つものを作る関数

    Parameters
    ----------
    kind: str
        データの種類
    rows: Optional[dict] = None
        一覧の表の列
    **source: Any
        読み込みの記録

    Returns
    ----------
    data: Any
        kind, frame, source を持つもの
    """
    data = SimpleNamespace(kind=kind, frame=pd.DataFrame(rows or {}),
                           source=source)

    return data


def pair(name: str, shape: list, **record: Any) -> dict:
    """
    画像や音声と組にした配列の, ML-EDA の記録を作る関数

    Parameters
    ----------
    name: str
        入力データの名前
    shape: list
        1 件の形
    **record: Any
        ほかの項目

    Returns
    ----------
    item: dict
        paired_arrays の 1 つ
    """
    item = {"name": name, "column": f"{name} の列", "shape": shape,
            "dtype": "float32", "missing": 0, "unreadable": 0, "odd": 0,
            **record}

    return item


def write_images(path: Path, shapes: list[tuple]) -> Path:
    """
    大きさを順に替えながら, 画像を書く関数

    Parameters
    ----------
    path: Path
        書くディレクトリ
    shapes: list[tuple]
        画像の (高さ, 幅) か (高さ, 幅, 3)

    Returns
    ----------
    path: Path
        書いたディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    path.mkdir(parents=True)
    numbers = np.random.default_rng(0)
    for index in range(ITEMS):
        pixels = numbers.integers(0, 255, shapes[index % len(shapes)])
        image_module.fromarray(pixels.astype("uint8")).save(
            path / f"{index:02}.png"
        )

    return path


def write_waves(path: Path, target: bool = False) -> Path:
    """
    1 チャンネルの複素数の波を書く関数

    Parameters
    ----------
    path: Path
        書くファイル (.npz)
    target: bool = False
        正解の配列 (実数) も書くか

    Returns
    ----------
    path: Path
        書いたファイル
    """
    waves = np.exp(1j * np.random.default_rng(0).normal(size=(ITEMS, 1, 32)))
    arrays = {"x": waves.astype("complex64")}
    if target:
        arrays["y"] = waves.real.astype("float32")
    np.savez(path, **arrays)

    return path


@pytest.mark.parametrize(("data", "expected"), [
    # 画像は (チャンネル, 高さ, 幅). 読めなかった件は見ない
    (read("image", {"width": [20, 20, None], "height": [16, 16, None],
                    "channels": [3, 3, None]}),
     {"image": {"shape": [3, 16, 20]}}),
    (read("image", {"width": [20, 20, 20], "height": [16, 18, 18],
                    "channels": [1, 1, 1]}),
     {"image": {"uneven": [[1, 18, 20], [1, 16, 20]]}}),
    (read("image", {"width": [None], "height": [None], "channels": [None]}),
     {"image": {}}),
    (read("audio", {"channels": [2, 2], "frames": [400, 400]}),
     {"audio": {"shape": [2, 400]}}),
    (read("pointcloud", {"points": [30, 30]}), {"points": {"shape": [30, 3]}}),
    # 正解の配列は, あるときだけ. 組になるときは, 元の名前も残す
    (read("array", arrays={
        "input": {"name": "x", "shape": [1, 32], "dtype": "complex64"},
        "target": {"name": "y", "shape": [2, 8]}
    }), {"array": {"shape": [1, 32], "complex": True, "origin": "x"},
         "target": {"shape": [2, 8], "origin": "y"}}),
    (read("array", arrays={"input": {"shape": [1, 32]}, "target": None}),
     {"array": {"shape": [1, 32]}}),
    # 最後の軸を先頭に移して読んだ配列だけに, ファイルの軸の順も残す
    (read("array", arrays={
        "input": {"name": "inputs", "shape": [3, 24, 15],
                  "channel_axis": -1},
        "target": {"name": "targets", "shape": [3, 24, 15],
                   "channel_axis": 0}
    }, array_choice={"folders": ["noisy", "clean"]}),
     {"array": {"shape": [3, 24, 15], "stored": [24, 15, 3],
                "origin": "noisy"},
      "target": {"shape": [3, 24, 15], "origin": "clean"}}),
    # 関数と同じ名前には _ を付ける
    (read("image", {"width": [8], "height": [8], "channels": [3]},
          paired_arrays=[pair("poses", [3, 4], missing=1),
                         pair("angle", [5], dtype="complex64"),
                         pair("depth", [8, 8], odd=2)]),
     {"image": {"shape": [3, 8, 8]},
      "poses": {"shape": [3, 4], "material": "poses", "column": "poses の列",
                "lacking": True},
      "angle_": {"shape": [5], "complex": True, "material": "angle",
                 "column": "angle の列"},
      "depth": {"uneven": [[8, 8]], "material": "depth",
                "column": "depth の列"}}),
    (read("table", {"width": [1], "height": [1], "channels": [1]}), None),
    (read("text", {"text": ["a"]}), None),
])
def test_shapes_by_kind(data: Any, expected: Optional[dict]) -> None:
    """
    データの種類ごとに, 1 件の形, 件ごとに違うこと, 複素数かを残す
    """
    assert content_shapes(data, {}) == expected


@pytest.mark.parametrize("name", ["gray", "color", "waves"])
def test_shapes_match_dataset(tmp_path: Path, name: str) -> None:
    """
    データを入れたときに残す形は, 書き出したデータセットから学習のコードに届く
    形と同じ
    """
    eda = pytest.importorskip("ml_eda")
    pytest.importorskip("torch")
    source = write_waves(tmp_path / "waves.npz") if name == "waves" else (
        write_images(tmp_path / "images", [
            (16, 20) if name == "gray" else (16, 20, 3)
        ])
    )
    problem = attach_data(new_problem("試し"), str(source))
    trait, = problem["data"]["shapes"].values()
    data = eda.load_data(str(source), loader=problem["data"]["loader"])
    eda.export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [],
        "split": {"method": "none"}
    }, tmp_path / "dataset")
    values, *_ = eda.load_dataset(tmp_path / "dataset").tensors("train")
    assert list(values.shape[1:]) == trait["shape"]
    assert values.is_complex() == trait.get("complex", False)


def test_names_show_shapes(tmp_path: Path) -> None:
    """
    式で使うものの問いに, 名前と 1 件の形が出る. 無い正解の配列は出さない
    """
    pytest.importorskip("ml_eda")
    problem = answer(answer(answer(
        new_problem("試し"), "issue.kind", "build"
    ), "ml.use", True), f"{PART}.role", "compose")
    head = "入れたデータで使える名前 (括弧の中は 1 件の形): "
    for source, shown in (
        (write_waves(tmp_path / "one.npz"), "array (1 x 32、複素数)。"),
        (write_waves(tmp_path / "two.npz", target=True),
         "array (1 x 32、複素数、x の配列)、target (1 x 32、y の配列)。"),
        (write_images(tmp_path / "images", [(16, 20), (16, 24)]),
         "image (件ごとに違う形)。"),
    ):
        given = attach_data(problem, str(source))
        text = next(item["help"] for item in questions(given)
                    if item["id"] == NAMES)
        assert text.endswith(head + shown)

    # 表に入れ替えると, 前の形は残らない
    table = tmp_path / "table.csv"
    pd.DataFrame({"a": range(9), "b": range(9)}).to_csv(table, index=False)
    given = attach_data(given, str(table))
    assert given["data"].get("shapes") is None


def test_way_to_reshape_follows_data() -> None:
    """
    形を変えて合わせる手順の名前は, データの種類に合わせる
    """
    reading = read_compose(
        "音 = audio[:, 0]\nw: 求める 4000", "差: mean((音 - w)^2)", None,
        {"audio": [1, 8000]}
    )
    note, = reading.unfit
    text = unfit_sentence(note, movable_step("audio"))
    assert "合わせるなら (長さの統一など)、" in text
    assert movable_step("points") == "点の数の統一"
    assert movable_step("array") == movable_step(None) == ""


@pytest.mark.parametrize(("row", "shape"), [
    ("点 = 向き @ transpose(poses[:, :, 0:3])[:, 行]", [3]),
    # 件数の軸だけが後ろに残る値は, 何が 1 件かを決められない
    ("点 = image[:, 0, 番号]", None),
])
def test_points_in_each_item_have_last_size(
    row: str, shape: Optional[list]
) -> None:
    """
    写真ごとに選んだ光線のように, 1 件の中にまた件数の軸がある値では, その後ろ
    を 1 件の形とする
    """
    reading = read_compose(f"""
行: [[0, 1, 2]]
番号 = randint(8, 32, 1)
向き = normal(3, 3)[番号[:, 0]]
{row}
F: モデル -> 4
""", "差: mean(F(点)^2)", None, {"image": [3, 8, 8], "poses": [3, 4]})
    ports = reading.networks["F"]["inputs"]
    if shape is None:
        assert "決められませんでした" in reading.faults[0].message
        assert reading.faults[0].example == "F: モデル 16 -> 4"
    else:
        assert reading.faults == []
        assert ports == {"in1": {"shape": shape}}


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("w: 求める 3 x 64 x 64", "差: mean((image - w)^2)", [
        "大きさが違うので計算できません。", "式を直してください。"
    ]),
    ("w: 求める 64 x 2", "差: mean((image @ w)^2)", [
        "左の最後の 8 と、右の行の数 64 が違います。", "式を直してください。"
    ]),
    ("左 = image[:, 0, 0]\nG: モデル 左 64 -> 1", "差: mean(G^2)", [
        "渡している値 左 の 1 件の大きさは 8 です。",
        "「G: モデル 左 8 -> 1」のように直してください。"
    ]),
    ("a: 求める", "差: a * mean(image, dim=0)[0, 0]", [
        "1 つの数になりません (8 個並びます)。",
        "式の全体を、合計なら sum( )、平均なら mean( ) で囲んでください。"
    ])
])
def test_unfit_tells_both_ways(names: str, terms: str, words: list) -> None:
    """
    今の形と合わない所は, 何が合わないか, 形を変えて合わせる場合, 式を直す場合
    の順に伝える. 直し方を先に言ってから「このままで構いません」とは続けない
    """
    reading = read_compose(names, terms, None, {"image": [3, 8, 8]})
    assert reading.faults == []
    note, = reading.unfit
    fact, repair = words
    assert unfit_sentence(note, "画像のリサイズ").endswith(
        f"{fact}{RESIZED}{repair}{STOP_HINT}"
    )


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("s = array[:, 0]\nG: モデル 16 -> 1", "差: mean(G(s)^2)",
     "渡している値 s の 1 件の大きさは 32 です。"),
    ("G: モデル array -> 1 x 16", "差: mse(G(array), array)",
     "G(array) (件数 x 1 x 16) と array (件数 x 1 x 32) は、大きさが違う"),
    ("w: 求める 3 x 3", "差: mean((poses @ w)^2)",
     "左の最後の 4 と、右の行の数 3 が違います。")
])
def test_array_misfits_stop(names: str, terms: str, words: str) -> None:
    """
    配列には, 形を変えるデータの分析の手順が無いので, 今の形と合わない所を,
    書き出す前に直す所にする. 形を変えればよいとは言わない
    """
    reading = read_compose(names, terms, None,
                           {"array": [1, 32], "poses": [3, 4]})
    fault, = reading.faults
    assert words in fault.sentence and "データの分析" not in fault.sentence
    assert reading.unfit == []


def test_empty_selection_is_told() -> None:
    """
    範囲で選んだ所が空になる式は, 選べる番号を伝える. 配列では直す所にし, 画
    像では, 形を変えて合わせる場合の書き方も伝える. 大きさを 0 とは決めない
    """
    names = "上 = {}[:, 6:12]\nG: モデル 上 -> 上 と同じ"
    terms = "差: mean((G - 上)^2)"
    reading = read_compose(names.format("array"), terms, None,
                           {"array": [1, 12, 12, 12]})
    fault, = reading.faults
    assert fault.message == (
        "array[:, 6:12] で選べる値がありません。array (件数 x 1 x 12 x 12 x 12)"
        " の 2 つ目の軸にある番号は 0 だけです。"
    )
    fault, = read_compose(names.format("image"), terms, None,
                          {"image": [3, 8, 8]}).faults
    assert "2 つ目の軸にある番号は 0 から 2 までです。" in fault.message
    assert "モデル G の行に、変えた後の 上 の大きさを数で書いて" in fault.message

    # 大きさを数で書けば, 知らせるだけで書き出せる. 色の軸に 6 番以降は無いので,
    # リサイズしても選べない式は直す所にする
    sized = names.format("image").replace(
        "上 -> 上 と同じ", "上 6 x 8 x 8 -> 6 x 8 x 8"
    )
    reading = read_compose(sized, terms, None, {"image": [3, 8, 8]})
    assert ["で選べる値がありません。" in fault.message
            for fault in reading.faults] == [True]
    assert reading.unfit == []
    lower = sized.replace("[:, 6:12]", "[:, :, 9:12]").replace(
        "6 x 8 x 8", "3 x 3 x 8"
    )
    reading = read_compose(lower, terms, None, {"image": [3, 8, 8]})
    assert reading.faults == []
    note, = reading.unfit
    assert unfit_sentence(note, "画像のリサイズ").endswith(
        f"{RESIZED}式を直してください。{LOST_HINT}"
    )

    # 選ぶ所が空でなくても, 計算した値が 1 つも無いとき
    reading = read_compose(
        "差分 = diff(array[:, 0], dim=1)\nG: モデル 差分 -> 3",
        "差: mean(G^2)", None, {"array": [4, 1]}
    )
    assert "決められませんでした" in reading.faults[0].message


# 画像の全ての色で, 同じ場所の値を取り出す課題. 場所に色の軸が無い
PLACED = ("横 = reshape(linspace(0, 7, 8), 1, 1, 8)\n"
          "ずれ = uniform_noise(image[:, :1, :1, 0])\n"
          "場所 = stack(ずれ * ones(1, 8, 8), 横 * ones(1, 8, 8) + ずれ, dim=3)\n"
          "動いた = resample(image, 場所)\nE: モデル 画像 3 x 8 x 8 -> 1")


@pytest.mark.parametrize("uses", [
    None, "直した (動いた を画像のファイルで渡す): E(動いた)"
])
def test_missing_axis_stops(uses: Optional[str]) -> None:
    """
    画像の大きさをどう変えても合わない式は, 直す所として伝える. 使う値の行に, そ
    の式から来る別の直す所があっても隠れない. 伝えた書き方にすると, 全て通る
    """
    given = {"data": {"image": [3, 8, 8]},
             "traits": {"image": {"kind": "image"}}, "uses": uses}
    terms = "差: mse(E(動いた), ずれ[:, :, 0])"
    reading = read_compose(PLACED, terms, **given)
    fault, = reading.faults
    fixed = "reshape(場所, -1, 1, 8, 8, 2)"
    assert (fault.field, fault.line, reading.unfit) == ("names", 4, [])
    assert "その前の軸 (件数 x 3) を付けてください。" in fault.message
    assert f"3 つのどれにも同じ場所を使うなら、{fixed} と書き" in fault.message

    reading = read_compose(
        PLACED.replace("(image, 場所)", f"(image, {fixed})"), terms, **given
    )
    assert reading.faults == reading.unfit == []


@pytest.mark.parametrize("formula, fixed", [
    ("image - C(image)", "image - reshape(C(image), -1, 1, 1, 1)"),
    ("image * (1 + C(image))",
     "image * reshape(1 + C(image), -1, 1, 1, 1)")
])
def test_value_per_photo_stops(formula: str, fixed: str) -> None:
    """
    1 枚に 1 つの値を, 軸を足さずに画像と計算する式は, 画像の大きさを変えても直ら
    ないので, 直す所として伝える. 伝えた書き方にすると通る
    """
    names = "C: モデル image -> 1\n差 = "
    given = {"data": {"image": [3, 8, 8]}}
    reading = read_compose(names + formula, "平均: mean(差^2)", **given)
    fault, = reading.faults
    assert (fault.line, reading.unfit) == (2, [])
    assert "と書くと、件の並ぶ軸がそろいます。" in fault.message
    reading = read_compose(names + fixed, "平均: mean(差^2)", **given)
    assert reading.faults == reading.unfit == []


@pytest.mark.parametrize("count, ending", [
    ("64 * 64", None), ("32 * 32", PART_HINT), ("99 * 99", STOP_HINT)
])
def test_rays_of_part_of_photo_are_told(
    count: str, ending: Optional[str]
) -> None:
    """
    写真の画素の数と違う範囲から光線を引くと, 一部だけで学習することか, 学習の
    始めに止まることを伝える. 写真を縮めれば合うので, 書き出しは止めない
    """
    reading = read_compose(
        "F: モデル 3 -> 3\n光線 = rays(image, camera_pose, camera_intrinsics, "
        f"randint({count}, 8))", "差: mse(F(光線[1]), 光線[2])", None,
        {"image": [3, 64, 64], "camera_pose": [3, 4], "camera_intrinsics": [4]}
    )
    assert reading.faults == []
    told = [unfit_sentence(note, "画像のリサイズ") for note in reading.unfit]
    assert len(told) == (ending is not None)
    assert all("4,096 個 (64 * 64) なのに" in text and text.endswith(ending)
               for text in told)


def test_fixed_sizes_still_stop() -> None:
    """
    データの形によらない食い違いは, データがあっても書き出す前に止める. 形の
    分からないデータから計算した値では, 軸の数を決め付けない
    """
    data = {"image": [3, 8, 8], "poses": None}
    reading = read_compose("""
z = normal(64, 16)
G: モデル 8 -> 1
""", "差: mean(G(z)^2) + mean(image)", None, data)
    assert ["受け取る大きさは 8" in fault.message
            for fault in reading.faults] == [True]
    assert reading.unfit == []
    reading = read_compose("""
z = normal(64, 16)
s: 求める 64 x 8
""", "差: mean((z - s)^2) + mean(image)", None, data)
    assert ["z (64 x 16) と s (64 x 8)" in fault.message
            for fault in reading.faults] == [True]
    assert reading.unfit == []
    reading = read_compose("""
目 = transpose(poses[:, :, 3:4])
F: モデル 3 -> 4
""", "差: mean(F(目)[:, :, 0:1]^2)", None, data)
    assert reading.faults == [] and reading.unfit == []


def test_uneven_sizes_are_named() -> None:
    """
    受け取るものと出すものの両方の大きさが決まらないときは, 数で書く値を 2 つ
    とも名前で伝える
    """
    reading = read_compose("""
左 = image[:, :, 0:8]
右 = image[:, :, 8:16]
G: モデル 左 -> 右 と同じ
""", "差: mean((G - 右)^2)", None, {"image": None},
                           {"image": {"uneven": [[3, 16, 20], [3, 18, 20]]}})
    fault, = reading.faults
    assert fault.message.endswith(
        "モデルの行には、そろえた後の 左 と 右 の大きさを数で書いてください。"
    )
    assert fault.example == "G: モデル 左 3 x 8 x 20 -> 3 x 8 x 20"


def test_uneven_pairs_are_told() -> None:
    """
    組にした配列の形がそろわないときは, 保存し直すことを伝える
    """
    reading = read_compose(
        "目 = poses[:, :, 3]\nG: モデル 目 -> 1", "差: mean(G^2)", None,
        {"image": [3, 8, 8], "poses": None}, {"poses": {"uneven": [[3, 4]]}}
    )
    fault, = reading.faults
    assert "配列 poses の形が件ごとに違う" in fault.message
    assert "最も多い形は 3 x 4" in fault.message
    assert fault.example == "G: モデル 目 3 -> 1"


def test_uneven_step_names_match() -> None:
    """
    そろえる手順の名前は, ML-EDA の画面の名前と同じ (ML-EDA を入れた環境で確か
    める)
    """
    names = pytest.importorskip("ml_eda.names")
    known = set(names.STEP_NAMES.values())
    for parts in (UNEVEN_PARTS, UNEVEN_CHANNELS):
        for _, steps in parts.values():
            assert set(steps) <= known


def test_shapes_do_not_make_project_old(tmp_path: Path) -> None:
    """
    形の記録が増えただけでは, 書き出したプロジェクトが古いことにならない
    """
    pytest.importorskip("ml_eda")
    problem = attach_data(new_problem("試し"),
                          str(write_waves(tmp_path / "waves.npz")))
    version = answer_version(problem)
    assert problem["data"].pop("shapes")
    assert answer_version(problem) == version


def test_shapes_follow_the_reading(tmp_path: Path) -> None:
    """
    表として読んだデータを, 数値の配列と答えた後に読み直すと, 1 件の形も入る
    """
    pytest.importorskip("ml_eda")
    source = tmp_path / "waves.npz"
    np.savez(source, x=np.zeros((ITEMS, 16), dtype="float32"),
             force=np.zeros(ITEMS, dtype="float32"))
    problem = attach_data(new_problem("試し"), str(source))
    assert "shapes" not in problem["data"]
    problem = answer(problem, "ml.use", True)
    problem = answer(problem, f"{PART}.materials", ["signal"])
    again = reread_data(problem)
    assert again["data"]["shapes"]["array"]["shape"] == [1, 16]
    assert again == {**attach_data(problem, str(source)),
                     "updated_at": again["updated_at"]}
