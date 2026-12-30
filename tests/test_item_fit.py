"""
写真の大きさ, 音声の長さ, 点群の点の数が件ごとに違うデータを, 式で組み立てる課題に入
れると, そろえる手順が書き出しの下書きに入り, そのまま新しいデータの推論まで通ること
を確認するテスト
"""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

import numpy as np
import pytest

from ml_quest import answer, attach_data, check, make_project, recipe_from
from ml_quest.compose_grids import fitted_problem
from ml_quest.item_fit import item_fit
from ml_quest.item_forms import MOST_FORMS, sound_form
from ml_quest.long_sounds import WHOLE_SAMPLES
from test_compose_images import TRAINING
from test_compose_training import export_dataset
from test_folder_pairs import PART, exported, messages, started, written
from test_mixed_pairs import ITEMS, write_pairs, write_picture, write_sound

# データを 1 つだけ使う, 元に戻す課題の式
RESTORE = ("E: モデル {name} -> 8\nD: モデル 8 -> {name} と同じ",
           "差: mse(D(E({name})), {name})")
SIZED = ("E: モデル {name} -> 8\nD: モデル 8 -> {size}",
         "差: mse(D(E({name})), {name})")
CLOUDED = ("E: モデル points -> 8\nD: モデル 8 -> {size}",
           "近さ: chamfer(D(E(points)), points)")

# 3 件に 1 件だけ形の違う, 写真の大きさと音声
SIDES = ((24, 24), (24, 24), (28, 20))
SOUNDS = ({}, {}, {"count": 700})

# 長さが 1 件ごとに全て違い, 先頭の件が一番短い音声
LONELY = tuple({"count": 400 + 16 * (5 * index % ITEMS)}
               for index in range(ITEMS))


def write_pictures(
    root: Path, sizes: Sequence, colors: Sequence[str] = ("RGB",),
    items: int = ITEMS
) -> Path:
    """
    大きさと色の形式を件ごとに順に変えて, 写真を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    sizes: Sequence
        高さと幅 (件ごとに順に使う)
    colors: Sequence[str] = ("RGB",)
        Pillow の色の形式 (件ごとに順に使う. depth は 16 bit の深度)
    items: int = ITEMS
        件の数

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    for index in range(items):
        path, color = root / f"{index:03}.png", colors[index % len(colors)]
        write_picture(path, index, sizes[index % len(sizes)])
        picture = image_module.open(path)
        if color == "depth":
            values = np.asarray(picture.convert("L")).astype("uint16")
            image_module.fromarray(values * 20 + 500).save(path)
        else:
            picture.convert(color).save(path)

    return root


def write_sounds(root: Path, sounds: Sequence, items: int = ITEMS) -> Path:
    """
    長さや周波数を件ごとに順に変えて, 音声を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    sounds: Sequence
        write_sound に渡すもの (件ごとに順に使う)
    items: int = ITEMS
        件の数

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    for index in range(items):
        write_sound(root / f"{index:03}.wav", index,
                    **sounds[index % len(sounds)])

    return root


def write_clouds(root: Path, counts: Sequence[int]) -> Path:
    """
    点の数を件ごとに順に変えて, 点群を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    counts: Sequence[int]
        点の数 (件ごとに順に使う)

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(ITEMS):
        np.savetxt(root / f"{index:03}.xyz",
                   rng.normal(size=(counts[index % len(counts)], 3)),
                   fmt="%.4f")

    return root


def attached(source: Path, texts: tuple, size: str = "") -> dict:
    """
    データを入れ, データの名前を入れた式に答える関数

    Parameters
    ----------
    source: Path
        データの場所
    texts: tuple
        式で使うものと小さくするもの ({name} に件の名前, {size} に size が入る)
    size: str = ""
        モデルの行に書く大きさ

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = attach_data(started(), str(source))
    name = next(iter(problem["data"]["shapes"]))
    problem = written(problem, tuple(
        text.format(name=name, size=size) for text in texts
    ))

    return problem


def drafted(problem: dict) -> tuple[list[dict], str]:
    """
    件の側の手順の下書きと, 通知の文を返す関数. 直す所が無く, 手順を使う人に足させる
    文が出ないことも確かめる

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    steps: list[dict]
        手順
    text: str
        通知の文をつないだもの
    """
    assert not [item for item in check(problem) if ".compose." in item["id"]]
    start = recipe_from(problem)
    steps, text = start["recipe"]["item_steps"], "".join(start["notes"])
    assert "書き出しの手順の下書きに入れてあります。" in text
    assert "足してください" not in text and "そろえてください" not in text

    return steps, text


def resize(height: int, width: int) -> dict:
    """
    画像の大きさをそろえる手順を返す関数

    Parameters
    ----------
    height: int
        高さ
    width: int
        幅

    Returns
    ----------
    step: dict
        ML-EDA の手順
    """
    step = {"op": "resize", "width": width, "height": height}

    return step


def sounded(
    seconds: float, rate: int = 8000, channels: int = 1
) -> list[dict]:
    """
    音声の形をそろえる手順を返す関数

    Parameters
    ----------
    seconds: float
        長さ
    rate: int = 8000
        サンプリング周波数
    channels: int = 1
        チャンネルの数

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順
    """
    steps = [{"op": "resample", "rate": rate},
             {"op": "mix_channels", "channels": channels},
             {"op": "fix_length", "seconds": seconds}]

    return steps


@pytest.mark.parametrize(("sizes", "colors", "size", "steps", "words"), [
    (SIDES, ("RGB",), "", [{"op": "rgb"}, resize(24, 24)],
     ["画像の大きさが件ごとに違うので", "一番多い形に合わせてあります。",
      "大きさの違う 4 件を伸び縮みさせます。", "4 件は、形がゆがみます。"]),
    (((24, 24), (24, 24), (32, 32)), ("RGB",), "3 x 16 x 16",
     [{"op": "rgb"}, resize(16, 16)],
     ["モデルの行に書いた大きさに合わせてあります。",
      "大きさの違う 12 件を伸び縮みさせます。"]),
    (((24, 24),), ("RGBA", "RGBA", "RGB"), "",
     [{"op": "rgb"}, resize(24, 24)], ["画像の色の形式が件ごとに違うので"]),
    (((24, 24),), ("L", "L", "RGB"), "",
     [{"op": "grayscale"}, resize(24, 24)], ["「グレースケール化」で白黒に"]),
    (((300, 400), (300, 400), (400, 300)), ("RGB",), "",
     [{"op": "rgb"}, resize(192, 256)],
     ["元の画像は 400 x 300 と大きいので、縮めてあります。"]),
    ([(24 + index, 40 - index) for index in range(ITEMS)], ("RGB",), "",
     [{"op": "rgb"}, resize(24, 40)],
     ["同じ形の件が無いので、先頭の件に合わせてあります。"])
])
def test_uneven_pictures_are_evened(
    tmp_path: Path, sizes: tuple, colors: tuple, size: str, steps: list,
    words: list
) -> None:
    """
    大きさか色の形式のそろわない写真は, モデルの行に書いた形か, 一番多い形にそろえる
    手順が下書きに入り, そのまま書き出せる. 大きすぎる写真は縮める
    """
    source = write_pictures(tmp_path / "data", sizes, colors)
    problem = attached(source, SIZED if size else RESTORE, size)
    found, text = drafted(problem)
    assert found == steps
    assert [word for word in words if word not in text] == []
    assert ("ゆがみます" in text) == any(
        a * sizes[0][1] != b * sizes[0][0] for a, b in sizes
    )
    shape = (1 if steps[0]["op"] == "grayscale" else 3,
             steps[1]["height"], steps[1]["width"])
    assert fitted_problem(problem)["data"]["shapes"]["image"]["shape"] == (
        [*shape]
    )
    assert exported(problem, tmp_path / "dataset")["x"].shape[1:] == shape


@pytest.mark.parametrize(("sounds", "size", "steps", "words"), [
    (SOUNDS, "", sounded(0.064),
     ["音声の長さが件ごとに違うので", "長い 4 件は、終わりを切ります。"]),
    (({}, {}, {"count": 400}), "", sounded(0.064),
     ["短い 4 件は、足りない所を無音にします。"]),
    (SOUNDS, "1 x 400", sounded(0.05),
     ["モデルの行に書いた大きさに合わせてあります。"]),
    (({}, {}, {"count": 1024, "rate": 16000}), "", sounded(0.064),
     ["音声のサンプリング周波数が件ごとに違うので", "8,000 Hz に"]),
    (({}, {}, {"channels": 2}), "", sounded(0.064),
     ["音声のチャンネルの数が件ごとに違うので"]),
    (({"channels": 2}, {"channels": 2}, {"channels": 4}), "",
     sounded(0.064), ["「チャンネル数の統一」で 1 チャンネルに"]),
    (LONELY, "", sounded(0.062),
     ["長さがほとんどそろっていないので、真ん中の長さに合わせてあります。",
      "長い 5 件は、終わりを切ります。",
      "短い 6 件は、足りない所を無音にします。"]),
    (({"channels": 2, "count": 400}, *LONELY[1:]), "", sounded(0.062),
     ["真ん中の長さに合わせてあります。"]),
    # たまたま同じ長さの 2 件には合わせず, 4 分の 1 の件がそろえば合わせる
    ((LONELY[0], LONELY[0], *LONELY[2:]), "", sounded(0.062),
     ["真ん中の長さに合わせてあります。"]),
    (({"count": 800, "rate": 16000}, *LONELY[1:10], *LONELY[:1] * 2), "",
     sounded(0.05), ["一番多い形に合わせてあります。"]),
    # 形が同じ 2 件も, 周波数をそろえると違う長さになる
    (({"count": 400, "rate": 16000}, *LONELY[:11]), "", sounded(0.06),
     ["真ん中の長さに合わせてあります。"])
])
def test_uneven_sounds_are_evened(
    tmp_path: Path, sounds: tuple, size: str, steps: list, words: list
) -> None:
    """
    長さ, 周波数, チャンネルの数のそろわない音声は, そろえる手順が下書きに入り, その
    まま書き出せる
    """
    problem = attached(write_sounds(tmp_path / "data", sounds),
                       SIZED if size else RESTORE, size)
    found, text = drafted(problem)
    assert found == steps
    assert [word for word in words if word not in text] == []
    shape = (1, round(steps[-1]["seconds"] * 8000))
    assert exported(problem, tmp_path / "dataset")["x"].shape[1:] == shape


@pytest.mark.parametrize(("lengths", "length", "middle"), [
    ([3], 3, False), ([3, 3], 3, False), ([3, 9], 9, True),
    ([3, 9, 5], 5, True), ([3, 3, 9], 3, False), ([3, 9, 5, 7], 7, True),
    ([3, 3, *range(10, 16)], 3, False), ([3, 3, *range(10, 17)], 12, True),
    ([3, 3, 3, *range(10, 19)], 3, False),
    ([3, 3, 3, *range(10, 20)], 13, True)
])
def test_common_length_or_middle(
    lengths: list[int], length: int, middle: bool
) -> None:
    """
    一番多い長さが全体の 4 分の 1 以上ならその長さ, 満たないか 1 件だけなら真ん中の長
    さにする. チャンネルは, 真ん中の長さにするときと, 同じ形の件が無いときは, 一番多い
    数にする. ML-EDA のテストと同じ境目
    """
    forms = Counter((1, item) for item in lengths)
    assert sound_form(forms) == ([1, length], middle)
    forms = Counter((1 if place else 2, item)
                    for place, item in enumerate(lengths))
    [found, _], told = sound_form(forms)
    assert told == middle and found == (2 if len(lengths) < 3 else 1)


def test_long_uneven_sounds_are_shortened(tmp_path: Path) -> None:
    """
    そのままではメモリが足りなくなる長い音声は, 始めの所だけにそろえ, 理由と, 長くす
    るときに変える所を伝える
    """
    problem = attached(write_sounds(tmp_path / "data", (
        {"count": WHOLE_SAMPLES + 9, "rate": 16000},
        {"count": WHOLE_SAMPLES + 9, "rate": 16000}, {"count": 3000}
    ), 3), RESTORE)
    steps, text = drafted(problem)
    assert steps == sounded(4, 16000)
    assert "始めの所だけを使います。" in text
    assert "長い音が要る課題なら、秒数を大きくしてください。" in text


@pytest.mark.parametrize(("texts", "size", "count"), [
    (CLOUDED, "48 x 3", 32),
    (("E: モデル points -> 8\nD: モデル 8 -> {size}",
      "差: mse(D(E(points)), points)"), "48 x 3", 48)
])
def test_uneven_clouds_are_evened(
    tmp_path: Path, texts: tuple, size: str, count: int
) -> None:
    """
    点の数のそろわない点群は, 点の数をそろえる手順が下書きに入る. 点どうしの近さで比
    べるなら, 出す点の数と違ってよい. 1 点ずつ比べるなら, 書いた数に合わせる
    """
    problem = attached(write_clouds(tmp_path / "data", (60, 60, 40)), texts,
                       size)
    steps, text = drafted(problem)
    assert steps == [{"op": "sample_points", "points": count}]
    assert "点群の点の数が件ごとに違うので" in text
    assert "選んだ点だけを使います。" in text
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (count, 3)


@pytest.mark.parametrize(("other", "colors", "output"), [
    ("sharp", ("RGB",), "sharp と同じ"), ("depth", ("depth",), "depth と同じ"),
    ("depth", ("depth",), "1 x 16 x 16")
])
def test_pairs_of_pictures_stay_together(
    tmp_path: Path, other: str, colors: tuple, output: str
) -> None:
    """
    組にした写真と深度は, 件の側と同じ大きさになる. 件の側の手順を相手にもかける印は,
    大きさのそろった組と同じなので, 深度の縮め方は変わらない
    """
    materials = []
    for name, sizes in (("even", SIDES[:1]), ("uneven", SIDES)):
        write_pictures(tmp_path / name / "photo", sizes)
        write_pictures(tmp_path / name / other, sizes, colors)
        problem = attached(tmp_path / name, (
            f"F: モデル {{name}} -> {output}", f"差: mse(F({{name}}), {other})"
        ))
        if name == "uneven" or output[0] != "1":
            materials.append(recipe_from(problem)["recipe"]["materials"])
    assert materials[0] == materials[-1]
    steps, text = drafted(problem)
    side = 16 if output[0] == "1" else 24
    assert steps == [{"op": "rgb"}, resize(side, side)]
    assert f"組にした画像 {other} も、同じ大きさになります。" in text
    assert "そろえる手順は、データの分析の下書きに入ります。" in messages(problem)
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (3, side, side)
    channels = 1 if other == "depth" else 3
    assert arrays[other].shape[1:] == (channels, side, side)


@pytest.mark.parametrize("sizes", [SIDES[:1], SIDES])
def test_finer_pictures_keep_their_size(tmp_path: Path, sizes: tuple) -> None:
    """
    粗い写真から細かい写真を作る組は, 大きさがそろわなくても, 同じ大きさにしない. 別
    々の一番多い形にそろえる
    """
    write_pictures(tmp_path / "data/low", sizes)
    write_pictures(tmp_path / "data/high",
                   [(2 * height, 2 * width) for height, width in sizes])
    problem = attached(tmp_path / "data", (
        "F: モデル {name} -> high と同じ", "差: mse(F({name}), high)"
    ))
    if len(sizes) > 1:
        steps, text = drafted(problem)
        assert steps == [{"op": "rgb"}, resize(24, 24)]
        assert "組にした画像 high は、「画像のリサイズ」で 48 x 48 に" in text
        [item] = recipe_from(problem)["recipe"]["materials"]
        assert "align" not in item and item["item_steps"] == [resize(48, 48)]
    else:
        assert item_fit(problem) is None
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (3, 24, 24)
    assert arrays["high"].shape[1:] == (3, 48, 48)


@pytest.mark.parametrize(("change", "shape"), [
    ({}, (1, 512)), ({"channels": 2}, (2, 512)),
    ({"rate": 16000}, (1, 1024))
])
def test_pairs_of_sounds_stay_together(
    tmp_path: Path, change: dict, shape: tuple
) -> None:
    """
    組にした音声は, 件の側と同じ時刻までになる. 周波数を上げる組や, チャンネルを増や
    す組では, 相手の周波数とチャンネルの数を残す
    """
    write_sounds(tmp_path / "data/mix", SOUNDS)
    write_sounds(tmp_path / "data/clean", [{
        **change, "count": item.get("count", 512) * shape[1] // 512
    } for item in SOUNDS])
    problem = attached(tmp_path / "data", (
        "F: モデル {name} -> clean と同じ", "差: mse(F({name}), clean)"
    ))
    steps, text = drafted(problem)
    assert steps[-1] == {"op": "fix_length", "seconds": 0.064}
    [item] = recipe_from(problem)["recipe"]["materials"]
    assert item.get("align", False) is not bool(change)
    assert item.get("item_steps") == (sounded(
        0.064, change.get("rate", 8000), shape[0]
    ) if change else None)
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (1, 512)
    assert arrays["clean"].shape[1:] == shape


def test_pictures_and_sounds_are_both_evened(tmp_path: Path) -> None:
    """
    写真と音声の組で, どちらもそろわなければ, それぞれの手順が下書きに入る
    """
    problem = attached(write_pairs(
        tmp_path / "data", sizes=SIDES, sounds=SOUNDS
    ), ("G: モデル {name} -> 8\nH: モデル sound -> 8",
        "組: nce(G({name}), H(sound))"))
    steps, _ = drafted(problem)
    assert steps == [{"op": "rgb"}, resize(24, 24)]
    [item] = recipe_from(problem)["recipe"]["materials"]
    assert item["item_steps"] == sounded(0.064)[1:]
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == (3, 24, 24)
    assert arrays["sound"].shape[1:] == (1, 512)


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_public_models_decide_the_form(tmp_path: Path, kind: str) -> None:
    """
    公開のモデルに渡す写真と音声は, そのモデルに合う形にそろえ, 使う人に足すように頼
    まない
    """
    if kind == "image":
        source = write_pictures(tmp_path / "data", SIDES)
        texts = ("E: 既製のモデル facebook/dinov2-small\nG: モデル 384 -> 4",
                 "小さく: mean(G(E({name}))^2)")
        shape = (3, 224, 224)
    else:
        source = write_sounds(tmp_path / "data", (
            {"count": 8000}, {"count": 8000}, {"count": 9000}
        ))
        texts = ("E: 既製のモデル facebook/wav2vec2-base\n"
                 "G: モデル 768 -> 4", "小さく: mean(G(E({name}))^2)")
        shape = (1, 16000)
    problem = attached(source, texts)
    _, text = drafted(problem)
    assert "のモデル E に渡せる形です。" in text
    assert "は足さないでください。" in text or "ので足さないでください。" in text
    assert exported(problem, tmp_path / "dataset")["x"].shape[1:] == shape


def test_many_forms_are_counted(tmp_path: Path) -> None:
    """
    形の種類が多いデータでは, 形ごとの件の数を設定に残さず, 変わる件の数だけを残す
    """
    items = MOST_FORMS + 4
    source = write_pictures(tmp_path / "data", [
        (24 + index, 50 - index) for index in range(items - 1)
    ], items=items)
    problem = attached(source, RESTORE)
    trait = problem["data"]["shapes"]["image"]
    assert "forms" not in trait and "scattered" not in trait
    assert trait["shape"] == [3, 24, 50]
    assert trait["changes"] == {"changed": items - 2, "bent": items - 2}
    _, text = drafted(problem)
    assert f"大きさの違う {items - 2} 件を伸び縮みさせます。" in text


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_settings_kept_before_do_not_change(
    tmp_path: Path, kind: str
) -> None:
    """
    前に入れたデータの設定は, 開いただけでは下書きが変わらず, 入れ直すと手順が入ること
    を伝える. そろっているデータの記録と下書きには, 何も足さない
    """
    if kind == "image":
        source = write_pictures(tmp_path / "data", SIDES)
        even = write_pictures(tmp_path / "even", SIDES[:1])
    else:
        source = write_sounds(tmp_path / "data", SOUNDS)
        even = write_sounds(tmp_path / "even", SOUNDS[:1])
    problem = attached(source, RESTORE)
    [(name, trait)] = problem["data"]["shapes"].items()
    problem["data"]["shapes"] = {name: {"uneven": trait["uneven"]}}
    assert item_fit(problem) is None
    start = recipe_from(problem)
    assert "item_steps" not in start["recipe"]
    assert "データを入れ直すと、下書きに入ります。" in "".join(start["notes"])

    problem = attached(even, RESTORE)
    assert [*problem["data"]["shapes"][name]] == ["shape"]
    start = recipe_from(problem)
    assert "item_steps" not in start["recipe"]
    assert "件ごとに" not in "".join(start["notes"])


@pytest.mark.parametrize("ray", [False, True])
def test_lenses_keep_the_size(tmp_path: Path, ray: bool) -> None:
    """
    カメラの焦点距離から光線を作る式では, 写真の大きさを変えると画素の位置が合わなく
    なるので, 手順を入れずに理由を伝える. 使わない式では, ほかの写真と同じにする
    """
    frames = []
    for index in range(ITEMS):
        write_picture(tmp_path / f"data/images/{index:03}.png", index,
                      SIDES[index % 3])
        pose = np.eye(4)
        pose[0, 3] = index / 10
        frames.append({"file_path": f"images/{index:03}.png",
                       "transform_matrix": pose.tolist()})
    (tmp_path / "data/transforms.json").write_text(
        json.dumps({"camera_angle_x": 0.8, "frames": frames}), "utf-8"
    )
    texts = (
        "光線 = rays(image, camera_pose, camera_intrinsics, "
        "randint(24 * 24, 16))\nE: モデル 6 -> 3",
        "差: mse(E(cat(光線[0], 光線[1], dim=2)), 光線[2])"
    ) if ray else RESTORE
    problem = attached(tmp_path / "data", texts)
    if not ray:
        assert drafted(problem)[0] == [{"op": "rgb"}, resize(24, 24)]
        return
    start = recipe_from(problem)
    assert "item_steps" not in start["recipe"]
    text = "".join(start["notes"])
    assert "そろえる手順は下書きに入れていません。" in text
    assert "同じ大きさの画像だけにして、データを入れ直してください。" in text


@pytest.mark.parametrize("kind", ["image", "audio", "pointcloud"])
def test_new_items_are_evened(tmp_path: Path, kind: str) -> None:
    """
    そろわないデータで, 下書きのまま学習が終わりまで通り, 学習のときには無かった形の
    新しいデータにも, 同じ手順がかかって, 決めた大きさの答えが出る
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    if kind == "image":
        source = write_pictures(tmp_path / "data", SIDES)
        given = write_pictures(tmp_path / "new", ((40, 30), (16, 16)))
        texts, size, count = RESTORE, "", 3 * 24 * 24
    elif kind == "audio":
        source = write_sounds(tmp_path / "data", SOUNDS)
        given = write_sounds(tmp_path / "new", (
            {"count": 2000, "rate": 16000, "channels": 2}, {"count": 300}
        ))
        texts, size, count = RESTORE, "", 512
    else:
        source = write_clouds(tmp_path / "data", (60, 60, 40))
        given = write_clouds(tmp_path / "new", (90, 35))
        texts, size, count = CLOUDED, "48 x 3", 48 * 3
    problem = attached(source, texts, size)
    name = next(iter(problem["data"]["shapes"]))
    problem = answer(problem, f"{PART}.compose.uses", f"復元: D(E({name}))")
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=30", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [run] = (project / "outputs/compose").glob("*/*")
    rows = (run / "history.csv").read_text("utf-8").splitlines()
    losses = [float(row.split(",")[1]) for row in rows[1:]]
    assert losses[-1] < losses[0]
    formulas = json.loads(
        (run / "inference/formulas.json").read_text("utf-8")
    )["formulas"]
    frame = inference.predict(run / "inference" / formulas[0]["bundle"], given)
    assert [*frame["status"]] == ["ok"] * ITEMS, [*frame["reason"]]
    assert {np.size(values) for values in frame["output"]} == {count}
