"""
写真と, 写した物の点群の組から, 写真を渡すと 3D の形を出すモデルを作る課題で, 課題の
形の答えだけから chamfer を使う式の例が入り, 点の数がそろわなくても, 学習の終わりまで
通せることを確認するテスト
"""
import csv
import importlib
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional, Sequence

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, form_support, inspect_data, make_project,
    new_problem, next_steps, recipe_from, reread_data, stale_reading
)
from ml_quest.compose_cloud_drafts import Clouds, cloud_draft
from ml_quest.compose_guide import known_names
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import network_rows
from ml_quest.form import makes_solid
from ml_quest.mixed_pairs import points_reason
from ml_quest.problem import get_value
from test_compose_images import TRAINING
from test_compose_training import export_dataset
from test_folder_pairs import NAMES, PART, exported, started, written
from test_mixed_pairs import write_picture

mixedkinds = pytest.importorskip("ml_eda.mixedkinds")
pytestmark = pytest.mark.skipif(
    "pointcloud" not in mixedkinds.PARTNER_KINDS["image"],
    reason="画像と点群の組を読めない ML-EDA"
)

# 組の数と, 点の数のそろわない件の点の数, 手順でそろえる数
ITEMS, COUNTS, EVEN = 12, (40, 70, 90), 32

# 置き方の名前から, 写真と点群の場所と, 相手の式で使う名前. 表に書く置き方では, 名
# 前がそろっていない
WAYS = {
    "folders": ("photo/{0:03}.png", "cloud/{0:03}.ply", "cloud"),
    "endings": ("{0:03}.png", "{0:03}.ply", "pointcloud"),
    "table": ("{0:03}.png", "shapes/part{0:03}.ply", "shape")
}


def write_solid(path: Path, index: int, count: int, lost: int = 0) -> None:
    """
    番号で大きさの決まる, 球の面の点を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    index: int
        件の番号
    count: int
        点の数
    lost: int = 0
        位置を数でない値にする点の数

    Returns
    ----------
    None
    """
    points = np.random.default_rng(index).normal(size=(count, 3))
    points *= (index + 2) / 10 / np.linalg.norm(points, axis=1, keepdims=True)
    points[:lost] = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    importlib.import_module("ml_eda.items").write_ply(
        path, {"points": points.astype("float32")}
    )


def write_solids(
    root: Path, way: str = "folders", counts: Sequence[int] = (64,),
    **options: Any
) -> Path:
    """
    写真と点群の組を, 決めた置き方で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    way: str = "folders"
        置き方 (WAYS のキー)
    counts: Sequence[int] = (64,)
        点の数 (件ごとに順に使う)
    **options: Any
        write_solid に渡すもの

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    picture, cloud, name = WAYS[way]
    rows = [("file_name", name)]
    for index in range(ITEMS):
        rows.append((picture.format(index), cloud.format(index)))
        write_picture(root / rows[-1][0], index, (16, 16))
        write_solid(root / rows[-1][1], index, counts[index % len(counts)],
                    **options)
    if way == "table":
        with (root / "metadata.csv").open("w", newline="",
                                          encoding="utf-8") as file:
            csv.writer(file).writerows(rows)

    return root


def asked(source: Optional[Path] = None, **changed: Any) -> dict:
    """
    写真から 3D の形を作る課題の形に答え, データを入れる関数

    Parameters
    ----------
    source: Optional[Path] = None
        データの場所 (None なら入れない)
    **changed: Any
        替える答え (names と terms は, 「式で組み立てる」の欄)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answer(new_problem("写真から部品の形を作る"), "ml.use", True)
    for key, value in {
        "keeps": ["answers"], "what": "部品の 3D の形",
        "materials": ["image", "points"], "arrival": ["each"],
        "shapes": ["three_d"], "clues": ["labels"], "role": "compose",
        **changed
    }.items():
        place = "compose." * (key in ("names", "terms"))
        problem = answer(problem, f"{PART}.{place}{key}", value)
    if source is not None:
        problem = attach_data(problem, str(source))

    return problem


def compose_of(problem: dict) -> dict:
    """
    「式で組み立てる」の, 答えの入った欄を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    compose: dict
        欄の名前から答え
    """
    compose = {name: text for name, text in (
        get_value(problem, PART).get("compose") or {}
    ).items() if text}

    return compose


def notes_of(problem: dict) -> str:
    """
    レシピの下書きの通知を, つないで返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        通知の文
    """
    text = "\n".join(recipe_from(problem)["notes"])

    return text


@pytest.mark.parametrize("way", [*WAYS])
def test_draft_fits_every_way(tmp_path: Path, way: str) -> None:
    """
    どの置き方でも, 課題の形に答えてデータを入れるだけで, 写真から点群を作る式の例が
    入り, 点の数のそろわないまま書き出せる. 点の並びの順に意味が無いので, 近さは
    chamfer で測る
    """
    problem = asked(write_solids(tmp_path / "data", way, COUNTS))
    name = WAYS[way][2]
    shapes = problem["data"]["shapes"]
    assert [*shapes] == ["image", name]
    assert problem["data"]["loader"] == "image_folder"
    assert shapes[name]["points"] == EVEN
    compose = compose_of(problem)
    assert compose == cloud_draft(Clouds("image", name, ("image", name)))
    assert f"近さ: chamfer(予測, {name})" in compose["terms"]
    assert f"F: モデル image -> {name} と同じ" in compose["names"]
    assert not [item for item in check(problem) if item["level"] == "error"
                and ".compose." in item["id"]]
    [item] = recipe_from(problem)["recipe"]["materials"]
    assert item == {
        "name": name, "kind": "pointcloud", "column": name,
        "item_steps": [{"op": "sample_points", "points": EVEN}]
    }
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (3, 16, 16)
    assert arrays[name].shape[1:] == (EVEN, 3)


def test_words_name_the_cloud(tmp_path: Path) -> None:
    """
    名前の説明, 書き出しの手順, 通知のどれでも, 相手を点群と呼び, そろえる点の数と,
    数を変えた方がよい課題を伝える
    """
    problem = asked(write_solids(tmp_path / "data", counts=COUNTS))
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert known["cloud"] == "データの画像と組にした点群「cloud」"
    told = next_steps(problem)[0]["text"]
    assert "組にした点群 cloud を足してください。" in told
    for text in (told, notes_of(problem)):
        assert (f"組にした点群 cloud は、「点の数の統一」で {EVEN} 点にそろえま"
                "す。") in text
        assert "点の数が件ごとに違うので、ほとんどの件で" in text
        assert "細かい形まで比べる課題なら、点の数を大きくしてください。" in text


def test_even_clouds_are_kept(tmp_path: Path) -> None:
    """
    点の数がそろっていて多すぎなければ, 手順を入れず, 件の写真の手順もかけない
    """
    problem = asked(write_solids(tmp_path / "data"))
    assert "points" not in problem["data"]["shapes"]["cloud"]
    [item] = recipe_from(problem)["recipe"]["materials"]
    assert "item_steps" not in item
    assert "点の数の統一" not in notes_of(problem)
    assert exported(problem, tmp_path / "dataset")["cloud"].shape[1:] == (
        64, 3
    )


@pytest.mark.parametrize(("counts", "options", "points", "reason"), [
    ((2100,), {}, 1024, "点が多いと、近さの計算に時間がかかるので、"),
    ((64,), {"lost": 3}, 32, "位置が数でない点を除くので、")
])
def test_reasons_of_the_step(
    tmp_path: Path, counts: tuple, options: dict, points: int, reason: str
) -> None:
    """
    点の数がそろっていても, 点が多すぎるか, 位置が数でない点があれば手順を入れ, 理由を
    伝える
    """
    problem = asked(write_solids(tmp_path / "data", counts=counts, **options))
    trait = problem["data"]["shapes"]["cloud"]
    assert trait["points"] == points
    assert points_reason(trait).startswith(reason)
    assert reason in notes_of(problem)
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["cloud"].shape[1:] == (points, 3)
    assert np.isfinite(arrays["cloud"]).all()


@pytest.mark.parametrize(("texts", "points"), [
    # 1 点ずつ比べる式と, 点群をそのまま受け取るモデルでは, 書いた数に合わせる
    (("G: モデル image -> 24 x 3", "差: mse(G(image), cloud)"), 24),
    (("H: モデル cloud 24 x 3 -> 8\nG: モデル image -> 8",
      "組: nce(G(image), H(cloud))"), 24),
    # 近さの式では, 作る点の数と違ってもよい
    (("G: モデル image -> 24 x 3", "近さ: chamfer(G(image), cloud)"), EVEN),
    (("H: モデル cloud -> 8\nG: モデル image -> 8",
      "組: nce(G(image), H(cloud))"), EVEN)
])
def test_written_counts_are_followed(
    tmp_path: Path, texts: tuple, points: int
) -> None:
    """
    モデルの行に点の数を書き, その数でないと式に合わなければ, 手順もその数にする.
    点群を受け取るモデルと, 出した点を近さで比べるモデルは, 順番の無い点の集まりとし
    て扱う
    """
    source = write_solids(tmp_path / "data", counts=COUNTS)
    problem = written(attach_data(started(), str(source)), texts)
    assert not read_composed(problem).faults
    [item] = recipe_from(problem)["recipe"]["materials"]
    assert item["item_steps"] == [{"op": "sample_points", "points": points}]
    ports = [port for row in network_rows(problem, read_composed(
        problem
    )).values() for part in ("inputs", "outputs")
        for port in row[part].values()
        if port.get("data") == "cloud" or len(port.get("shape") or []) == 2]
    assert ports and "mse" in texts[1] or all(
        port["kind"] == "points" for port in ports
    )
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["cloud"].shape[1:] == (points, 3)


def test_clouds_alone_are_read_as_before(tmp_path: Path) -> None:
    """
    表に写真と点群の場所を書いたフォルダは, 点群だけのデータとしても使えるので, 式に
    image と書くか, 写真から 3D の形を作る課題と答えるまでは, 点群だけを読む
    """
    source = write_solids(tmp_path / "data", "table")
    problem = attach_data(started(), str(source))
    assert [*problem["data"]["shapes"]][0] == "points"
    text = "\n".join(item["message"]
                     for item in inspect_data(problem)["findings"])
    assert "点群だけを読みました。点群と組になる画像も 12 件あります。" in text
    assert "image と、組の相手の名前 shape を式に書いてから、" in text
    alone = answer(problem, NAMES, "E: モデル points -> 4")
    assert stale_reading(alone) == []

    named = answer(problem, NAMES, "G: モデル image -> shape と同じ")
    assert stale_reading(named) == [NAMES]
    again = reread_data(named)
    assert [*again["data"]["shapes"]] == ["image", "shape"]
    assert stale_reading(again) == []
    text = "\n".join(item["message"]
                     for item in inspect_data(again)["findings"])
    assert "点群だけを読みました" not in text

    # 点群だけを使う式を書いてあれば, 課題の形に答えても読み方を変えない
    kept = asked(source, names="E: モデル points -> 4",
                 terms="小さく: mean(E(points)^2)")
    assert [*kept["data"]["shapes"]][0] == "points"


def test_other_answers_get_no_draft(tmp_path: Path) -> None:
    """
    3D の形を出す課題でないか, 自分で式を書いてあれば, 例を入れない. 写真を材料に選
    んでいない課題と, 形を 2 つ選んだ課題にも入れない
    """
    source = write_solids(tmp_path / "data")
    assert compose_of(asked(source, shapes=["latent"])) == {}
    own = {"names": "G: モデル image -> 24 x 3",
           "terms": "近さ: chamfer(G(image), cloud)"}
    assert compose_of(asked(source, **own)) == own
    for answers in ({"materials": ["points"], "shapes": ["three_d"]},
                    {"materials": ["image"], "shapes": ["three_d", "class"]},
                    {"materials": None, "shapes": None}):
        assert not makes_solid(answers)


def test_support_leads_to_the_draft(tmp_path: Path) -> None:
    """
    役割を選ぶ前は式の例の選び方を, 選んだ後はデータの置き方を, データを入れた後は例を
    入れたことを伝える. 例に手を入れた後は, 例の話をしない
    """
    before = form_support(asked(role=None))["next"]
    assert before[0].endswith("画像から点群を作る式の例が入ります。")
    empty = form_support(asked())["next"]
    assert "001.png と 001.ply など" in empty[0]
    problem = asked(write_solids(tmp_path / "data"))
    assert "入れたデータに合わせて入れました。" in (
        form_support(problem)["next"][0]
    )
    changed = answer(problem, NAMES, "G: モデル image -> 24 x 3")
    assert form_support(changed)["next"] == [
        "残りの問いに答えると、学習のコードを書き出せます。"
    ]


def test_names_of_the_draft_do_not_clash() -> None:
    """
    データに F や予測という名前があれば, 例では別の名前を使う
    """
    draft = cloud_draft(Clouds("image", "F", ("image", "F", "予測")))
    assert "G: モデル image -> F と同じ" in draft["names"]
    assert "予測した値 = G(image)" in draft["names"]


def test_train_on_photo_clouds(tmp_path: Path) -> None:
    """
    点の数のそろわないデータの例が, 書き出したまま学習の終わりまで通り, 写真を見ずに出
    せる答えと比べる値が並ぶ. 新しい写真だけを渡すと, 点の位置が返る
    """
    for module in (*TRAINING, "ml_inference"):
        pytest.importorskip(module)
    problem = asked(write_solids(tmp_path / "data", counts=COUNTS))
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    result = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=2",
         "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]
    for words in ("Chamfer 距離: ", "どの件にも平均の画像を渡したとき",
                  "ほかの件の形をそのまま答えたとき"):
        assert words in result.stdout
    bundle, = (project / "outputs").glob("*/*/*/inference/1")
    for index in range(3):
        write_picture(tmp_path / "new" / f"{index}.png", index, (16, 16))
    predict = importlib.import_module("ml_inference").predict
    table = predict(bundle, tmp_path / "new")
    assert [*table["status"]] == ["ok"] * 3
    assert {np.asarray(value).reshape(-1, 3).shape
            for value in table["output"]} == {(EVEN, 3)}
