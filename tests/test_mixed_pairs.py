"""
写真と音声のように, 種類の違うファイルの組を, 式で組み立てる課題で組として読み, 相手
だけにかける手順を下書きに入れ, 学習の終わりまで通せることを確認するテスト
"""
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional, Sequence
import wave

import numpy as np
import pytest

from looking import save_ears
from ml_quest import (
    answer, attach_data, check, make_project, next_steps, recipe_from,
    reread_data, stale_reading
)
from ml_quest.compose import read_compose
from ml_quest.compose_grids import fitted_problem
from ml_quest.compose_guide import known_names
from ml_quest.content_shapes import sound_marks
from ml_quest.long_sounds import WHOLE_SAMPLES
from ml_quest.mixed_pairs import even_seconds
from test_compose_images import TRAINING
from test_compose_training import export_dataset
from test_folder_pairs import (
    NAMES, PART, exported, messages, started, written
)

# 組の数と, 写真と音の共通の潜在空間を学ぶ式
ITEMS = 12
LINKED = ("G: モデル image -> 16\nH: モデル {other} -> 16",
          "組: nce(G(image), H({other}))")
HEARD = ("G: モデル {other} -> 16\nH: モデル audio -> 16",
         "組: nce(G({other}), H(audio))")

# 置き方の名前から, 写真と音声の場所
WAYS = {
    "folders": ("photo/{0:03}.png", "sound/{0:03}.wav"),
    "scenes": ("{0:03}/photo.png", "{0:03}/sound.wav"),
    "names": ("{0:03}_photo.png", "{0:03}_sound.wav"),
    "endings": ("{0:03}.png", "{0:03}.wav")
}


def write_picture(
    path: Path, index: int, sides: Sequence[int] = (12, 16)
) -> None:
    """
    番号で縞の数の決まる写真を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    index: int
        件の番号
    sides: Sequence[int] = (12, 16)
        高さと幅

    Returns
    ----------
    None
    """
    image_module = pytest.importorskip("PIL.Image")
    waves = np.sin(np.arange(sides[1]) / sides[1] * 2 * np.pi * (index + 1))
    pixels = np.empty((*sides, 3), dtype="uint8")
    pixels[...] = (waves[None, :, None] + 1) * 100 + index
    path.parent.mkdir(parents=True, exist_ok=True)
    image_module.fromarray(pixels).save(path)


def write_sound(
    path: Path, index: int, count: int = 512, rate: int = 8000,
    channels: int = 1
) -> None:
    """
    番号で高さの決まる音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    index: int
        件の番号
    count: int = 512
        サンプルの数
    rate: int = 8000
        サンプリング周波数
    channels: int = 1
        チャンネルの数

    Returns
    ----------
    None
    """
    times = np.arange(count) / rate
    values = 9000 * np.sin(2 * np.pi * (20 + 10 * index) * times)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(
            np.repeat(values[:, None], channels, axis=1).astype("<i2")
            .tobytes()
        )


def write_pairs(
    root: Path, way: str = "folders", sizes: Sequence = ((12, 16),),
    sounds: Sequence = ({},), more: int = 0, items: int = ITEMS
) -> Path:
    """
    写真と音声の組を, 決めた置き方で書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    way: str = "folders"
        置き方 (WAYS のキー)
    sizes: Sequence = ((12, 16),)
        写真の高さと幅 (件ごとに順に使う)
    sounds: Sequence = ({},)
        write_sound に渡すもの (件ごとに順に使う)
    more: int = 0
        写真の無い音声の数
    items: int = ITEMS
        組の数

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    picture, sound = WAYS[way]
    for index in range(items + more):
        if index < items:
            write_picture(root / picture.format(index), index,
                          sizes[index % len(sizes)])
        write_sound(root / sound.format(index), index,
                    **sounds[index % len(sounds)])

    return root


def attached(source: Path, texts: Optional[tuple] = None) -> dict:
    """
    データを入れ, 相手の名前を入れた式に答える関数

    Parameters
    ----------
    source: Path
        データの場所
    texts: Optional[tuple] = None
        式で使うものと小さくするもの ({other} に相手の名前が入る. None なら共通の潜
        在空間を学ぶ式)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = attach_data(started(), str(source))
    shapes = problem["data"]["shapes"]
    other = next(name for name, trait in shapes.items()
                 if "main_kind" in trait)
    texts = texts or (LINKED if "image" in shapes else HEARD)
    problem = written(problem, tuple(
        text.replace("{other}", other) for text in texts
    ))

    return problem


def materials_of(problem: dict) -> list[dict]:
    """
    レシピの下書きの材料を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    materials: list[dict]
        材料
    """
    materials = recipe_from(problem)["recipe"]["materials"]

    return materials


@pytest.mark.parametrize("way", [*WAYS])
def test_every_way_is_read(tmp_path: Path, way: str) -> None:
    """
    どの置き方でも, 写真と音声の両方の名前が式で使え, 下書きのまま書き出せる. 大き
    さの単位が違うので, 写真の手順は音声にかけない
    """
    problem = attached(write_pairs(tmp_path / "data", way))
    shapes = problem["data"]["shapes"]
    other, trait = next((name, trait) for name, trait in shapes.items()
                        if name != "image")
    assert problem["data"]["options"] == {"folders": "pair"}
    assert shapes["image"]["shape"] == [3, 12, 16]
    assert trait["shape"] == [1, 512]
    assert (trait["kind"], trait["main_kind"]) == ("audio", "image")
    assert materials_of(problem) == [
        {"name": trait["material"], "kind": "audio",
         "column": trait["column"]}
    ]
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert "データの画像と組にした音声" in known[other]
    assert f"組にした音声 {other} を" in next_steps(problem)[0]["text"]
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (3, 12, 16)
    assert arrays[trait["material"]].shape[1:] == (1, 512)


def test_sounds_can_be_items(tmp_path: Path) -> None:
    """
    音声の方が多いデータでは, 音声が件で, 写真が相手になる. 写真の無い音声は書き出
    さない
    """
    problem = attached(write_pairs(tmp_path / "data", more=4))
    assert [*problem["data"]["shapes"]] == ["audio", "photo"]
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["photo"].shape[1:] == (3, 12, 16)
    assert len(arrays["photo"]) == len(arrays["x"]) < ITEMS


def test_classes_are_kept(tmp_path: Path) -> None:
    """
    クラスのフォルダの中に写真と音声があるデータでは, クラスの名前も使えるまま, 音
    声が足される
    """
    for index in range(ITEMS):
        place = tmp_path / "data" / ("rain" if index % 2 else "wind")
        write_picture(place / f"{index:03}.png", index)
        write_sound(place / f"{index:03}.wav", index)
    problem = attach_data(started(), str(tmp_path / "data"))
    shapes = problem["data"]["shapes"]
    assert {*shapes} == {"image", "audio", "label"}
    assert shapes["label"]["names"] == ["rain", "wind"]


def test_other_roles_read_as_before(tmp_path: Path) -> None:
    """
    式で組み立てない課題では音声を足さない. 役割を変えると, 読み直しを求める
    """
    source = write_pairs(tmp_path / "data")
    problem = attach_data(started(role="predict"), str(source))
    assert problem["data"].get("options") is None
    assert stale_reading(problem) == []
    changed = answer(problem, f"{PART}.role", "compose")
    assert stale_reading(changed) == [f"{PART}.role"]
    again = reread_data(changed)
    assert [*again["data"]["shapes"]] == ["image", "sound"]
    assert stale_reading(again) == []


def test_lost_partners_wait_for_the_name(tmp_path: Path) -> None:
    """
    組にすると使えなくなる写真があるデータでは, 写真だけを読み, 組にするやり方を伝える.
    相手の名前を式に書くと, 読み直しを求める
    """
    source = write_pairs(tmp_path / "data")
    for index in range(ITEMS, ITEMS + 4):
        write_picture(source / f"cover{index}.png", index)
    problem = attach_data(started(), str(source))
    assert "sound" not in problem["data"]["shapes"]
    text = messages(problem)
    assert "画像だけを読みました。名前か番号が同じ音声が 12 件あります。" in text
    assert "相手の名前 sound を式に書いてから、" in text
    assert "相手の無い画像は使いません。" in text

    asked = answer(problem, NAMES, "H: モデル sound -> 4")
    assert stale_reading(asked) == [NAMES]
    again = reread_data(asked)
    assert [*again["data"]["shapes"]] == ["image", "sound"]
    assert "画像だけを読みました" not in messages(again)


def test_columns_of_a_table_are_pairs(tmp_path: Path) -> None:
    """
    表の列に場所を書いた音声は, 何枚もの写真で同じ音声を使っていても, 書いたとおり
    の組になる. 列を種類ごとの番号として使う式があれば, 文字の列のまま読む
    """
    source = tmp_path / "data"
    rows = [("file_name", "音")]
    for index in range(ITEMS):
        write_picture(source / f"photo/{index:03}.png", index)
        write_sound(source / f"sound/scene{index // 4}.wav", index // 4)
        rows.append((f"photo/{index:03}.png", f"sound/scene{index // 4}.wav"))
    with (source / "metadata.csv").open("w", newline="",
                                        encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
    problem = attached(source)
    [item] = materials_of(problem)
    assert (item["kind"], item["column"]) == ("audio", "音")
    arrays = exported(problem, tmp_path / "dataset")
    assert len(np.unique(arrays[item["name"]], axis=0)) == 3

    numbered = answer(started(), NAMES, "k: 求める 音ごと")
    shapes = attach_data(numbered, str(source))["data"]["shapes"]
    assert shapes["音"]["names"] == [
        f"sound/scene{index}.wav" for index in range(3)
    ]


def test_arrays_join_the_pairs(tmp_path: Path) -> None:
    """
    写真と音声に, 名前のそろった数値の配列もあるデータでは, 3 つを一緒に使える
    """
    source = write_pairs(tmp_path / "data")
    (source / "heat").mkdir()
    for index in range(ITEMS):
        np.save(source / f"heat/{index:03}.npy",
                np.full((1, 8, 8), index, dtype="float32"))
    problem = attached(source, (
        "G: モデル image -> 16\nH: モデル {other} -> 16\nK: モデル heat -> 16",
        "組: nce(G(image), H({other}))\n形: nce(G(image), K(heat))"
    ))
    arrays = exported(problem, tmp_path / "dataset")
    assert [arrays[name].shape[1:] for name in ("x", "sound", "heat")] == [
        (3, 12, 16), (1, 512), (1, 8, 8)
    ]


def test_unread_sounds_are_told(tmp_path: Path) -> None:
    """
    写真と深度と音声の 3 種類があるデータでは, 写真と深度の組として読み, 音声を読ん
    でいないことを伝える. 部品が全ての種類を足す読み方を知っていれば, 伝えたとおり式
    に名前を書いて読み直すと, 音声も同じ件に入る
    """
    source = write_pairs(tmp_path / "data")
    image_module = pytest.importorskip("PIL.Image")
    (source / "depth").mkdir()
    for index in range(ITEMS):
        values = np.arange(192, dtype="uint16").reshape(12, 16) * 9 + index
        image_module.fromarray(values).save(source / f"depth/{index:03}.png")
    problem = attach_data(started(), str(source))
    assert [*problem["data"]["shapes"]] == ["image", "depth"]
    text = messages(problem)
    assert "同じ音声も 12 件ありますが、読んでいません。" in text
    if hasattr(pytest.importorskip("ml_eda"), "guess_every"):
        assert "画像どうしの組と音声を一緒に使うなら、sound という名前を" in text
        named = reread_data(answer(problem, NAMES, "H: モデル sound -> 4"))
        assert {*named["data"]["shapes"]} == {"image", "depth", "sound"}
        assert "読んでいません" not in messages(named)
    else:
        assert "画像どうしの組 (image、depth) と音声は、まだ一緒に" in text
    plain = attach_data(started(), str(write_pairs(tmp_path / "plain")))
    assert "読んでいません" not in messages(plain)


def test_unread_pictures_are_told(tmp_path: Path) -> None:
    """
    写真が 1 種類と音声が 2 種類あるデータでは, 音声を 1 つずつ読んだときも, 音声ど
    うしの組として読んだときも, 写真を読んでいないことを伝える
    """
    for index in range(ITEMS):
        write_picture(tmp_path / f"data/cam/{index:03}.png", index)
        for place, more in (("rain", 0), ("wind", 5)):
            write_sound(tmp_path / f"data/{place}/{index:03}.wav",
                        index + more)
    problem = attach_data(started(), str(tmp_path / "data"))
    named = reread_data(answer(problem, NAMES, "H: モデル wind -> 4"))
    assert [*named["data"]["shapes"]] == ["audio", "wind"]
    for item, shown in ((problem, ""), (named, " (audio、wind) ")):
        text = messages(item)
        assert "同じ画像も 12 件ありますが、読んでいません。" in text
        assert (
            "音声どうしの組と画像を一緒に使うなら、cam という名前を"
            if hasattr(pytest.importorskip("ml_eda"), "guess_every")
            else f"音声どうしの組{shown}と画像は、まだ一緒に使えません。"
        ) in text


@pytest.mark.parametrize(("sounds", "model", "steps"), [
    (({"count": 500}, {"count": 512}, {"count": 500}), "{other}",
     [{"op": "mix_channels", "channels": 1},
      {"op": "fix_length", "seconds": 0.0625}]),
    (({"count": 500}, {"count": 512}), "{other}(1 x 400)",
     [{"op": "mix_channels", "channels": 1},
      {"op": "fix_length", "seconds": 0.05}]),
    (({},), "{other}(1 x 400)",
     [{"op": "mix_channels", "channels": 1},
      {"op": "fix_length", "seconds": 0.05}]),
    (({}, {"rate": 16000}, {}), "{other}",
     [{"op": "resample", "rate": 8000}, {"op": "mix_channels", "channels": 1},
      {"op": "fix_length", "seconds": 0.064}]),
    (({}, {"count": 1024, "rate": 16000}, {}), "{other}",
     [{"op": "resample", "rate": 8000}, {"op": "mix_channels", "channels": 1},
      {"op": "fix_length", "seconds": 0.064}]),
    (({"channels": 2}, {"channels": 1}, {"channels": 2}), "{other}(1 x 512)",
     [{"op": "mix_channels", "channels": 1},
      {"op": "fix_length", "seconds": 0.064}])
])
def test_uneven_sounds_are_evened(
    tmp_path: Path, sounds: tuple, model: str, steps: list
) -> None:
    """
    長さ, 周波数, チャンネルの数のそろわない音声の相手は, その材料だけにかける手順
    を下書きに入れ, そのまま書き出せる. モデルの行に大きさを書けば, そろっている音
    声でも, それに合わせる
    """
    source = write_pairs(tmp_path / "data", sounds=sounds)
    told = messages(attach_data(started(), str(source)))
    assert len(sounds) == 1 or (
        "そろえる手順は、データの分析の下書きに入ります。" in told
    )
    problem = attached(source, (
        f"G: モデル image -> 16\nH: モデル {model} -> 16", LINKED[1]
    ))
    [item] = materials_of(problem)
    assert item["item_steps"] == steps
    note = next(note for note in recipe_from(problem)["notes"]
                if "組にした音声 sound は、" in note)
    assert "「長さの統一」で" in note
    assert "「書き出す材料」の下書きに入れてあります。" in note
    arrays = exported(problem, tmp_path / "dataset")
    count = round(steps[-1]["seconds"] * 8000)
    assert arrays["sound"].shape[1:] == (1, count)
    assert not [issue for issue in check(problem)
                if issue["level"] == "error" and ".compose." in issue["id"]]


def test_lonely_sounds_follow_the_record(tmp_path: Path) -> None:
    """
    長さのそろわない音声の相手は, ML-EDA の記録に決めた形があれば, その形にそろえ, 真
    ん中の長さに合わせたことを伝える. 記録に無ければ, 今までと同じ形にする
    """
    source = write_pairs(tmp_path / "data", sounds=[
        {"count": 400 + 16 * index} for index in range(ITEMS)
    ])
    problem = attached(source, ("S: モデル image -> {other} と同じ",
                                "差: mse(S(image), {other})"))
    shapes = problem["data"]["shapes"]
    item = {"kind": "audio", "fit": {"shape": [1, 496], "middle": True}}
    assert sound_marks(item) == {"shape": [1, 496], "scattered": True}
    assert sound_marks({**item, "kind": "image"}) == {}
    assert sound_marks({"kind": "audio", "fit": {"steps": []}}) == {}
    marked = {**problem, "data": {**problem["data"], "shapes": {
        **shapes, "sound": {**shapes["sound"], **sound_marks(item)}
    }}}
    assert materials_of(marked)[0]["item_steps"] == [
        {"op": "mix_channels", "channels": 1},
        {"op": "fix_length", "seconds": 0.062}
    ]
    assert fitted_problem(marked)["data"]["shapes"]["sound"]["shape"] == (
        [1, 496]
    )
    notes = "".join(recipe_from(marked)["notes"])
    assert "長さがほとんどそろっていないので、真ん中の長さに合わせて" in notes
    assert exported(marked, tmp_path / "out")["sound"].shape[1:] == (1, 496)

    # 記録を読んだだけのときも, 書き出しの下書きと, 式で使う形が同じ
    seconds = materials_of(problem)[0]["item_steps"][-1]["seconds"]
    assert fitted_problem(problem)["data"]["shapes"]["sound"]["shape"] == (
        [1, round(seconds * 8000)]
    )


@pytest.mark.parametrize(("texts", "seconds"), [
    (("S: モデル image -> 1 x 400", "差: mse(S(image), {other})"), 0.05),
    (("G: モデル image -> 1 x 16\nH: モデル {other} -> 1 x 16",
      "組: mse(G(image), H({other}))"), 0.064)
])
@pytest.mark.parametrize("sounds", [({},), ({}, {"count": 500}, {})])
def test_compared_sizes_are_fitted(
    tmp_path: Path, texts: tuple, seconds: float, sounds: tuple
) -> None:
    """
    音声と比べる値を出すモデルに長さを書けば, 音声をそれに合わせる. 音声と同じ軸の数
    で書いた潜在変数の大きさには合わせない
    """
    problem = attached(write_pairs(tmp_path / "data", sounds=sounds), texts)
    [item] = materials_of(problem)
    assert not [note for note in check(problem) if ".compose." in note["id"]]
    kept = len(sounds) == 1 and "H(" in texts[1]
    assert item.get("item_steps") == (None if kept else [
        {"op": "mix_channels", "channels": 1},
        {"op": "fix_length", "seconds": seconds}
    ])


@pytest.mark.parametrize("sounds", [
    ({"count": 4000},), ({"count": 4000}, {"count": 4100}, {"count": 4000})
])
def test_computed_sizes_follow_the_draft(
    tmp_path: Path, sounds: tuple
) -> None:
    """
    音声から計算した値を受け取るモデルの大きさは, 長さのそろわない音声でも, 下書きで
    そろえた後の長さから決まる. 違う大きさを数で書くと, 学習を始める前に伝える. 長
    さ 1 の軸を書かないモデルも, 学習の始めに止まるので伝える
    """
    problem = attach_data(started(), str(
        write_pairs(tmp_path / "data", sounds=sounds)
    ))
    texts = []
    for size in ("", " 1 x 129 x 32", " 129 x 32", " 1 x 129 x 63"):
        found = check(written(problem, (
            "S = abs(stft(sound, 256, 128))\nG: モデル image -> 16\n"
            f"H: モデル S{size} -> 16", "組: nce(G(image), H(S))"
        )))
        texts.append("".join(item["message"] for item in found
                             if ".compose." in item["id"]))
    assert texts[:2] == ["", ""]
    for text in texts[2:]:
        assert "渡している値 S の 1 件の大きさは 1 x 129 x 32 です。" in text
        assert "「H: モデル S 1 x 129 x 32 -> 16」のように直して" in text


@pytest.mark.parametrize(("sizes", "model", "expected"), [
    (((12, 16), (16, 12), (12, 16)), "{other}", (12, 16)),
    (((12, 16), (16, 12)), "{other}(3 x 8 x 8)", (8, 8)),
    (((12, 16),), "{other}(3 x 8 x 8)", (8, 8)),
    (((300, 400), (400, 300), (300, 400)), "{other}", (192, 256)),
    (((300, 400),), "{other}", (192, 256))
])
def test_uneven_and_large_pictures(
    tmp_path: Path, sizes: tuple, model: str, expected: tuple
) -> None:
    """
    音声が件のとき, 大きさのそろわない写真と大きい写真は, 写真だけにかける手順でそろ
    えるか縮める. 音声には手順をかけない
    """
    problem = attached(write_pairs(tmp_path / "data", sizes=sizes, more=3), (
        f"G: モデル {model} -> 16\nH: モデル audio -> 16", HEARD[1]
    ))
    start = recipe_from(problem)
    assert not start["recipe"].get("item_steps")
    assert start["recipe"]["materials"][0]["item_steps"][-1] == {
        "op": "resize", "width": expected[1], "height": expected[0]
    }
    assert "「書き出す材料」の下書きに" in "".join(start["notes"])
    assert "手順を外して" not in "".join(start["notes"])
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["photo"].shape[1:] == (3, *expected)
    assert arrays["x"].shape[1:] == (1, 512)


def test_long_sounds_are_shortened(tmp_path: Path) -> None:
    """
    そのままではメモリが足りなくなる長い音声の相手は, 始めの所だけを使う下書きにし,
    理由を伝える. 学習の設定も, 短くした長さか, モデルの行に書いた長さで決める
    """
    source = write_pairs(tmp_path / "data", items=3, sounds=(
        {"count": WHOLE_SAMPLES + 4000, "rate": 44100},
    ))
    formula = "差: mse(S(image), {other})"
    problem = attached(source, ("S: モデル image -> {other} と同じ", formula))
    start = recipe_from(problem)
    assert start["recipe"]["materials"][0]["item_steps"] == [
        {"op": "fix_length", "seconds": 2}
    ]
    assert "元の音声は 10 秒と長く、" in "".join(start["notes"])
    sized = attached(source, ("S: モデル image -> 1 x 16000", formula))
    assert [fitted_problem(item)["data"]["shapes"]["sound"]["shape"]
            for item in (problem, sized)] == [[1, 88200], [1, 16000]]


@pytest.mark.parametrize("more", [0, 3])
def test_partners_fit_public_models(tmp_path: Path, more: int) -> None:
    """
    公開の画像と音のモデルに渡す写真と音声は, どちらが件でも, それぞれのモデルに合う
    形になる. 相手にかける手順は, 使う人に足すように頼まない
    """
    source = write_pairs(tmp_path / "data", more=more, sounds=(
        {"count": 8000, "channels": 2},
    ))
    picture, sound = ("photo", "audio") if more else ("image", "sound")
    problem = attached(source, (
        "E: 既製のモデル facebook/dinov2-small\n"
        "A: 既製のモデル facebook/wav2vec2-base\n"
        "G: モデル 384 -> 16\nH: モデル 768 -> 16",
        f"組: nce(G(E({picture})), H(A({sound})))"
    ))
    start = recipe_from(problem)
    text = "".join(start["notes"])
    other, model = ("画像 photo", "画像のモデル E") if more else (
        "音声 sound", "音のモデル A"
    )
    assert f"組にした{other} は、" in text
    assert f"公開の{model} に渡せる形です。" in text
    assert "配列にしておいてください" not in text
    arrays = exported(problem, tmp_path / "dataset")
    shapes = {name: values.shape[1:] for name, values in arrays.items()}
    assert {*shapes.values()} == {(3, 224, 224), (1, 16000)}


@pytest.mark.parametrize(("given", "kind"), [("photo", "image"),
                                             ("audio", "audio")])
def test_unknown_models_follow_what_is_given(given: str, kind: str) -> None:
    """
    名前から種類の分からない公開のモデルは, 渡しているものが写真か音かで決める
    """
    reading = read_compose(
        "E: 既製のモデル someone/original-net", f"a: mean(E({given})^2)",
        data={"audio": [1, 8000], "photo": [3, 32, 32]}
    )
    assert reading.networks["E"]["reads"] == kind


def test_seconds_give_the_same_count() -> None:
    """
    長さの統一に書く短い秒数は, ML-EDA が四捨五入すると, 元のサンプルの数に戻る
    """
    for count, rate in ((40000, 44100), (512, 8000), (1, 48000),
                        (22051, 22050)):
        seconds = even_seconds(count, rate)
        assert int(seconds * rate + 0.5) == count
        assert len(str(seconds)) <= 10


@pytest.mark.parametrize("texts", [
    LINKED, ("S: モデル image -> {other} と同じ", "差: mse(S(image), {other})"),
    ("T = abs(stft({other}[:, 0], 64, 32))[:, None]\nG: モデル image -> 16\n"
     "H: モデル T -> 16", "組: nce(G(image), H(T))")
])
def test_train_on_mixed_pairs(tmp_path: Path, texts: tuple) -> None:
    """
    写真と音声の共通の潜在空間を学ぶ課題 (波形のままと, 周波数の表に軸を足したもの)
    と, 写真から音を作る課題の学習が, 書き換えずに終わりまで通る. 作った音は, 相手の
    音声の周波数で聞ける
    """
    for module in TRAINING:
        pytest.importorskip(module)
    problem = attached(write_pairs(tmp_path / "data", sounds=(
        {"count": 500}, {"count": 512}
    )), texts)
    used = "音: S(image)" if "S:" in texts[0] else (
        f"特徴: H({'T' if 'T =' in texts[0] else 'sound'})"
    )
    problem = answer(problem, f"{PART}.compose.uses", used)
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=80", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [run] = (project / "outputs/compose").glob("*/*")
    rows = (run / "history.csv").read_text("utf-8").splitlines()
    losses = [float(row.split(",")[1]) for row in rows[1:]]
    assert losses[-1] < losses[0] * 0.8
    script = (project / "train.py").read_text("utf-8")
    assert "rates = sample_rates(cfg)" in script
    if "S:" in texts[0]:
        index = json.loads((run / "samples/index.json").read_text("utf-8"))
        assert all(item["kind"] == "audio" and "8,000 Hz" in item["caption"]
                   for item in index["samples"])
        assert index["samples"]


def test_public_sound_model_takes_partners(tmp_path: Path) -> None:
    """
    公開の音のモデルに, 写真の相手の音声を渡す学習が, 終わりまで通る. 周波数は, 材料
    だけにかけた手順から読む
    """
    for module in TRAINING:
        pytest.importorskip(module)
    ears = save_ears(tmp_path / "ears")
    problem = attached(write_pairs(tmp_path / "data", sounds=(
        {"count": 4000},
    )), (f"A: 既製のモデル {ears}\nG: モデル image -> 16\nf = A({{other}})\n"
         "H: モデル f -> 16", "組: nce(G(image), H(f))"))
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=3"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
