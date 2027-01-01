"""
入れたデータの 1 件の形を残し, 役割「式で組み立てる」の式の側で使うことを確認
するテスト (学習は test_compose_training.py)
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import pytest
import yaml

from composed import FORMULAS, composed
from ml_quest import (
    answer, answer_version, apply_recipe, attach_data, check, inspect_data,
    make_project, new_problem, next_steps, project_error, questions,
    recipe_from, reread_data
)
from ml_quest.compose import read_compose
from ml_quest.compose_check import UNEVEN_CHANNELS, UNEVEN_PARTS
from ml_quest.compose_guide import known_names
from ml_quest.compose_role import (
    FIT_HINT, LOST_HINT, PART_HINT, RESIZE_HINT, STOP_HINT, movable_step,
    unfit_sentence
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


def written(
    monkeypatch: pytest.MonkeyPatch, root: Path, source: Optional[Path],
    names: str, terms: str, unanswered: Sequence[str] = ()
) -> dict:
    """
    式を書いた問題の設定を作る関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    root: Path
        データをコピーする場所
    source: Optional[Path]
        手元のデータ
    names: str
        式で使うもの
    terms: str
        小さくするもの
    unanswered: Sequence[str] = ()
        答えないまま残る, 必須の問いの識別子

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    monkeypatch.setitem(FORMULAS, "shapes", (names, terms, ""))
    problem = composed("shapes", source, root / "copies", unanswered)

    return problem


def messages(problem: dict, level: str) -> list[str]:
    """
    式の問いの確認の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    level: str
        確認の重さ (error か warning)

    Returns
    ----------
    texts: list[str]
        文
    """
    texts = [item["message"] for item in check(problem)
             if item["level"] == level and ".compose." in item["id"]]

    return texts


def config_of(problem: dict, project: Path) -> dict:
    """
    プロジェクトを書き出して, config を読む関数

    Parameters
    ----------
    problem: dict
        問題の設定
    project: Path
        書き出す場所

    Returns
    ----------
    config: dict
        configs/default/train.yaml の中身
    """
    make_project(problem, project)
    config = yaml.safe_load(
        (project / "configs/default/train.yaml").read_text(encoding="utf-8")
    )

    return config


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


def test_missing_target_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    正解の配列が無いデータで target を使うと, 書き出す前に伝える. 使わない式で
    は, 正解の配列が無いことを気付きに出さない
    """
    source = write_waves(tmp_path / "waves.npz")
    problem = written(monkeypatch, tmp_path, source,
                      "z = real(array)\nG: モデル z -> target と同じ",
                      "差: mse(G, target)")
    text = "".join(messages(problem, "error"))
    assert "target という名前がありません" in text and "array" in text
    texts = [item["message"] for item in inspect_data(problem)["findings"]]
    assert texts and not any("正解の配列" in text for text in texts)


@pytest.mark.parametrize("name, row", [
    ("target", False), ("image", False), ("weight", True)
])
def test_data_names_are_not_written_as_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, row: bool
) -> None:
    """
    データを入れた後は, 入れていない正解や画像の名前を書いても, 決まった値の行
    を足すようには勧めない. そのほかの名前と, データを入れる前には勧める

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    name: str
        式に書く, 無い名前
    row: bool
        行を足すように伝えるか

    Returns
    ----------
    None
    """
    source = write_waves(tmp_path / "waves.npz")
    problem = written(monkeypatch, tmp_path, source,
                      "z = real(array)\nG: モデル z -> 1",
                      f"差: mean((G(z) - {name})^2)")
    text, = messages(problem, "error")
    assert f"{name} という名前がありません。使える名前: array" in text
    assert ("この名前の行を足してください。" in text) is row

    # データを入れていなければ, 目標の位置などを target と書いていることもある.
    # image はデータの名前なので, データの場所だけが必須の問いとして残る
    text, = messages(written(
        monkeypatch, tmp_path, None, "x: 求める 3",
        f"差: mean((x - {name})^2)", ["data.source"] * (name == "image")
    ), "error")
    assert f"「{name}: 3, 5, 8」" in text


def test_sizes_come_from_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データから計算した値を渡すモデルの大きさは, データの形から決まる. config
    には, 決めるのに使った形も残す
    """
    problem = written(monkeypatch, tmp_path, write_waves(
        tmp_path / "waves.npz"
    ), """
実部 = real(array)
虚部 = imag(array)
s = array[:, 0]
E: モデル 実部, 虚部 -> 3
D: モデル 3 -> re は 実部 と同じ, im は 実部 と同じ
W: モデル s -> s と同じ, 複素数
""", "差: mean(abs(D(E)[0] - 実部)^2) + mean(abs(D(E)[1] - 虚部)^2)\n"
         "差2: mean(abs(W - s)^2)")
    assert messages(problem, "error") == messages(problem, "warning") == []
    config = config_of(problem, tmp_path / "project")
    sizes = {name: [[port["shape"] for port in row[part].values()]
                    for part in ("inputs", "outputs")]
             for name, row in config["networks"].items()}
    assert sizes == {"E": [[[1, 32], [1, 32]], [[3]]],
                     "D": [[[3]], [[1, 32], [1, 32]]], "W": [[[32]], [[32]]]}
    assert config["data"]["shapes"] == {"array": [1, 32]}

    # 配列には形を変える手順が無いので, 変えるときの案内は出さない
    text = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    assert "から決めてある" not in text
    assert "から決めて" not in "".join(recipe_from(problem)["notes"])


def test_resizing_is_told_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像の形からモデルの大きさを決めた課題では, 前処理で形を変えるときにするこ
    とを, README とデータの分析の案内に書く
    """
    problem = written(monkeypatch, tmp_path, write_images(
        tmp_path / "images", [(16, 16)]
    ), "左 = image[:, :, :, 0:8]\nG: モデル 左 -> 左 と同じ",
        "差: mse(G(左), 左)")
    assert messages(problem, "error") == []
    make_project(problem, tmp_path / "project")
    text = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    assert "(`image` は 1 x 16 x 16) から決めてあります. " in text
    assert next_steps(problem)[0]["text"].endswith(
        f"(image は 1 x 16 x 16) から決めてあります。{RESIZE_HINT}"
    )
    note = "".join(recipe_from(problem)["notes"])
    assert "入れたデータの 1 件の形から決めて" in note
    assert note.endswith(RESIZE_HINT)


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


def test_known_last_size_is_shown() -> None:
    """
    1 件の形は決まらなくても, 最後の軸の数が分かっていれば, 例にその数を出す
    """
    names, *texts = FORMULAS["scene"]
    fault, = read_compose(
        names.replace("向き = (", "向き = normal(32, 3) + 0 * ("), *texts,
        {"image": [3, 8, 8], "poses": [3, 4]}
    ).faults
    assert fault.example == "F: モデル 3 -> 4"


def test_whole_data_keeps_no_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データをそのまま渡すモデルには, 形の数でなくデータの名前だけを残す (データ
    の分析で大きさを変えても, 学習のコードが実際の形で埋める)
    """
    problem = written(monkeypatch, tmp_path, write_images(
        tmp_path / "images", [(16, 20)]
    ), "E: モデル -> 8\nD: モデル 8 -> image と同じ",
        "差: mse(D(E(image)), image)")
    assert messages(problem, "error") == []
    config = config_of(problem, tmp_path / "project")
    rows = config["networks"]
    assert rows["E"]["inputs"] == {"in1": {"data": "image"}}
    assert rows["D"]["outputs"] == {"out": {"data": "image"}}
    assert "shapes" not in config["data"]
    text = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert "changed_shapes" not in text


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("s = image[:, 0, 0]\nG: モデル 16 -> 1", "差: mean(G(s)^2)",
     ["受け取る大きさは 16", "1 件の大きさは 32", "G: モデル 32 -> 1"]),
    ("s = image[:, 0, 0]\nz = normal(64, 16)\nG: モデル z -> 16",
     "差: mean((G - s)^2)", ["G (64 x 16) と s (件数 x 32)"]),
    # 画像をそのまま受け取るモデルの, 出す大きさ
    ("G: モデル image -> 1 x 32 x 16", "差: mse(G(image), image)",
     ["G(image) (件数 x 1 x 32 x 16) と image (件数 x 1 x 32 x 32)"]),
])
def test_current_shape_only_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: str, terms: str,
    words: list
) -> None:
    """
    今のデータの形とだけ合わない式は, データの分析で形を変えれば合うので, 伝え
    るだけで書き出しは止めない. ほかに直す所が残る間は伝えない
    """
    problem = written(monkeypatch, tmp_path, write_images(
        tmp_path / "images", [(32, 32)]
    ), names, terms)
    assert messages(problem, "error") == []
    text, = messages(problem, "warning")
    assert [word for word in words if word not in text] == []
    assert RESIZED in text and text.endswith(STOP_HINT)
    assert project_error(problem) is None
    make_project(problem, tmp_path / "project")

    # 直す所が残る間は, 直す所だけを伝える
    problem = answer(problem, f"{PART}.compose.names",
                     f"{names}\nw = normal(64, 5)\nH: モデル 8 -> 1")
    problem = answer(problem, f"{PART}.compose.terms",
                     f"{terms} + mean(H(w)^2)")
    assert len(messages(problem, "error")) == 1
    assert messages(problem, "warning") == []


def test_steps_of_data_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像の 1 行を 1 回に 1 つずつ使う繰り返しで, step を付け忘れたら, 入れた画
    像の幅から気付いて伝える. 今の形と合わないだけの所と違い, 形を変えればよ
    いとは言わない
    """
    source = write_images(tmp_path / "images", [(8, 32)])
    names = "a: 求める\nv: {} 回, 始め 0, 次 v + a * 波{}\n波 = image[:, 0, 0]"
    terms = "差: mean(v[-1]^2) + mean((image[:, 0, 0, 0:9] - 波)^2)"
    problem = written(monkeypatch, tmp_path, source, names.format(32, ""),
                      "差: mean(v[-1]^2)")
    told, = messages(problem, "error")
    assert "次の値は 件数 x 32 個に広がります。" in told
    problem = answer(problem, f"{PART}.compose.names",
                     names.format(32, "[:, step]"))
    assert messages(problem, "error") == messages(problem, "warning") == []

    # 回数が画像の幅と違えば, 止めずに確かめる
    problem = answer(problem, f"{PART}.compose.names", names.format(8, ""))
    problem = answer(problem, f"{PART}.compose.terms", terms)
    assert messages(problem, "error") == []
    asked, unfit = messages(problem, "warning")
    assert asked.endswith("32 個を同時に進めるなら、このままで構いません。")
    assert unfit.endswith(f"{RESIZED}式を直してください。{STOP_HINT}")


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


@pytest.mark.parametrize(("shapes", "words"), [
    ([(16, 20, 3), (18, 20, 3)],
     ["画像の大きさがそろっていないので", "3 x 16 x 20 と 3 x 18 x 20",
      "「画像のリサイズ」", "G: モデル 明るさ 16 x 20 -> 3"]),
    ([(16, 20), (16, 20, 3)],
     ["色の形式が違う画像が混ざっているので", "「グレースケール化」"]),
])
def test_uneven_images_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shapes: list,
    words: list
) -> None:
    """
    画像の大きさがそろわなくても, そろえる手順が下書きに入るので, 直す所は出ない. そ
    ろえる値の記録が無い, 前に入れたデータでは, データが無いことと分けて, そろえる手
    順と, 数で書いた例を伝える. 例のとおりに書けば書き出せる
    """
    names = "明るさ = mean(image, dim=1)\nG: モデル 明るさ -> 3"
    problem = written(monkeypatch, tmp_path,
                      write_images(tmp_path / "images", shapes), names,
                      "差: mean(G^2)")
    assert messages(problem, "error") == []

    # 形がそろわないことだけを記録した, 前の問題の設定
    for key in ("shape", "forms"):
        problem["data"]["shapes"]["image"].pop(key)
    text, = messages(problem, "error")
    assert [word for word in words if word not in text] == []
    assert "そろえた後の 明るさ の大きさを数で書いて" in text
    assert "という名前がありません" not in text
    fixed = names.replace("明るさ ->", "明るさ 16 x 20 ->")
    assert messages(answer(problem, NAMES, fixed), "error") == []

    # 形の記録が無い, 前の問題の設定
    problem["data"].pop("shapes")
    text, = messages(problem, "error")
    assert "データを入れ直すと、形を読み込みます" in text
    assert "モデルの行に、明るさ の大きさを数で書いてください。" in text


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


def test_complex_data_is_told_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    複素数の配列をそのままモデルに渡すと, 書き出す前に, 複素数のまま計算する書
    き方と, 実部と虚部に分ける書き方を伝える. どちらの文のとおりに直しても書き
    出せる
    """
    problem = written(monkeypatch, tmp_path,
                      write_waves(tmp_path / "waves.npz"),
                      "E: モデル array -> 3\nD: モデル 3 -> array と同じ",
                      "差: mean(abs(D(E) - array)^2)")
    told, = messages(problem, "error")
    marked = "E: モデル 複素数 array -> 3"
    rows = ["実部 = real(array)", "虚部 = imag(array)"]
    assert all(f"「{row}」" in told for row in (marked, *rows))
    for lines in ([marked], [*rows, "E: モデル 実部, 虚部 -> 3"]):
        fixed = answer(problem, NAMES, "\n".join([
            *lines, "D: モデル 3 -> array と同じ"
        ]))
        assert messages(fixed, "error") == messages(fixed, "warning") == []
        assert project_error(fixed) is None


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


def test_changed_file_asks_for_shapes_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データを入れた後にファイルが変わったら, 1 件の形も読み直すように伝える
    """
    source = write_waves(tmp_path / "waves.npz")
    problem = written(monkeypatch, tmp_path, source,
                      "z = real(array)\nG: モデル z -> 3", "差: mean(G^2)")
    write_waves(Path(problem["data"]["source"]), target=True)
    assert any(
        "使えるデータの列と、1 件の形も読み込み直します" in item["message"]
        for item in inspect_data(problem)["findings"]
    )


def pose_problem(
    monkeypatch: pytest.MonkeyPatch, root: Path, count: int = ITEMS
) -> dict:
    """
    写真とカメラの位置を組にしたデータで, 位置を式に使う問題の設定を作る関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    root: Path
        データとコピーを置く場所
    count: int = ITEMS
        カメラの位置のある写真の数

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda.paired")
    write_images(root / "scene/images", [(8, 8, 3)])
    for name, shape in (("poses", (3, 4)), ("extra", (2,))):
        (root / "scene" / name).mkdir()
        for index in range(count):
            np.save(root / "scene" / name / f"{index:02}.npy",
                    np.full(shape, index, dtype="float32"))
    problem = written(monkeypatch, root, root / "scene", """
目 = poses[:, :, 3]
G: モデル 目 -> 3
""", "差: mse(G(目), mean(mean(image, dim=3), dim=2))")

    return problem


def test_paired_arrays_have_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    写真と組にしたカメラの位置を, 式から名前で引ける. レシピは, 式で使う配列だ
    けを入力データに足し, 学習のコードは入力データの名前で受け取る
    """
    problem = pose_problem(monkeypatch, tmp_path)
    assert messages(problem, "error") == []
    text = next(item["help"] for item in questions(problem)
                if item["id"] == NAMES)
    assert "image (3 x 8 x 8)" in text and "poses (3 x 4)" in text
    recipe = recipe_from(problem)["recipe"]
    assert recipe["steps"] == [] and recipe["materials"] == [
        {"name": "poses", "kind": "array", "column": "poses"}
    ]
    first = next_steps(problem)[0]["text"]
    assert "入力データに、組にした配列 poses を足してください。" in first
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert known["image"] == "データの画像"
    assert known["poses"] == "データの画像と組にした配列"
    config = config_of(problem, tmp_path / "project")
    assert config["data"]["names"] == {"image": "x", "poses": "poses"}
    assert config["networks"]["G"]["inputs"]["in1"]["shape"] == [3]
    text = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert "dataset.materials(split)" in text
    assert "dataset.arrays(split)" not in text

    # 式で使う配列を入力データから外したレシピは, 直す所
    assert apply_recipe(problem, recipe)["conflicts"] == []
    found, = apply_recipe(problem, {**recipe, "materials": []})["conflicts"]
    assert found["level"] == "error"
    assert "「書き出す入力データ」で、「poses」を選んでください" in found["message"]


def test_renamed_arrays_are_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    フォルダの名前のままでは式に書けない配列は, 問いの説明に元の名前も出す. 元の
    名前を書いた式はそのまま読み, モデルの行では, 式で使う名前と直した行を伝える
    """
    pytest.importorskip("ml_eda.paired")
    root = write_images(tmp_path / "scene/images", [(8, 8, 3)]).parent
    for name in ("カメラの位置", "target"):
        (root / name).mkdir()
        for index in range(ITEMS):
            np.save(root / name / f"{index:02}.npy",
                    np.zeros((3, 4), dtype="float32"))
    problem = written(monkeypatch, tmp_path, root, """
目 = カメラの位置[:, :, 3]
G: モデル target -> 3
""", "差: mean((G(目) - target[:, :, 0])^2)")
    text = next(item["help"] for item in questions(problem)
                if item["id"] == NAMES)
    assert "array (3 x 4、元の名前は「カメラの位置」)" in text
    assert "target_array (3 x 4、元の名前は「target」)" in text
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert known["image"] == "データの画像"
    assert known["array"] == "データの画像と組にした配列「カメラの位置」"
    assert known["target_array"] == "データの画像と組にした配列「target」"
    found, = messages(problem, "error")
    assert "入れたデータの「target」は、式では target_array と書きます。" in found
    assert "「G: モデル target_array -> 3」" in found

    # モデルの行を直すと, 元の名前の式のままで, 使う配列が入力データに入る
    problem = answer(problem, NAMES,
                     "目 = カメラの位置[:, :, 3]\nG: モデル 目 -> 3")
    assert messages(problem, "error") == []
    materials = recipe_from(problem)["recipe"]["materials"]
    assert {item["name"] for item in materials} == {"array", "target_array"}


def test_photos_without_pose_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    カメラの位置の無い写真は, 書き出しで止まらないようにレシピで除く
    """
    problem = pose_problem(monkeypatch, tmp_path, count=ITEMS - 2)
    recipe = recipe_from(problem)["recipe"]
    assert recipe["steps"] == [
        {"op": "filter_rows", "column": "poses", "compare": "notna"}
    ]


def test_single_material_script_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    入力データが 1 つのデータでは, 学習のコードは, 入力データの名前を使わずに中身の配列を受
    け取る
    """
    problem = written(monkeypatch, tmp_path,
                      write_images(tmp_path / "images", [(8, 8, 3)]),
                      "E: モデル image -> 8\nD: モデル 8 -> image と同じ",
                      "差: mse(D(E), image)")
    make_project(problem, tmp_path / "project")
    text = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert "dataset.arrays(split)" in text and "materials" not in text
    assert "materials" not in recipe_from(problem)["recipe"]
    first = next_steps(problem)[0]["text"]
    assert "組にした配列" not in first and "モデルの大きさは" not in first
