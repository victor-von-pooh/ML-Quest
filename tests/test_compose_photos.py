"""
学習するモデルが大きい写真を丸ごと計算する課題で, 書き出しの手順の下書きで写真を縮
め, 1 回に渡す件数を写真の大きさに合わせることを確認するテスト
"""
import importlib.util
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from ml_quest import attach_data, make_project, next_steps, recipe_from
from ml_quest.compose_length import BATCH_SIZE, EPOCH_LIMITS
from ml_quest.compose_photos import AMOUNTS, LONG_SIDE
from test_folder_pairs import started, write_arrays, write_pictures, written

# 写真から同じ大きさの画像を出す課題と, 2 枚をつないで渡す課題
PLAIN = ("D: モデル image -> depth と同じ", "差: mean(abs(D(image) - depth))")
JOINED = ("D: モデル -> depth と同じ",
          "差: mse(D(cat(image, depth, dim=1)), depth)")

# スマホの写真の高さと幅と, 縮めた後
LARGE, SMALL = (768, 1024), (192, 256)


def photo_problem(
    root: Path, texts: tuple = PLAIN, size: tuple = LARGE,
    other: Optional[tuple] = None
) -> dict:
    """
    写真と深度の組を入れて, 1 件の大きさの記録だけを大きくした問題の設定を作る関数

    Parameters
    ----------
    root: Path
        画像を書く場所
    texts: tuple = PLAIN
        式で使うものと小さくするもの
    size: tuple = LARGE
        高さと幅
    other: Optional[tuple] = None
        組にした画像の高さと幅 (None なら size と同じ)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    write_pictures(root / "data", ("rgb", "depth"))
    problem = attach_data(started(), str(root / "data"))
    for name, trait in problem["data"]["shapes"].items():
        if "kind" in trait or name == "image":
            trait["shape"] = [3, *(size if name == "image" else other or size)]

    return written(problem, texts)


def exported(problem: dict, root: Path) -> tuple[dict, str]:
    """
    プロジェクトを書き出し, 学習の設定と, 学習の段階の手順の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    root: Path
        書き出す場所

    Returns
    ----------
    config: dict
        学習の設定
    told: str
        手順の文
    """
    make_project(problem, root / "project", accept_errors=True)
    text = (root / "project/configs/default/train.yaml").read_text("utf-8")
    told = next(step["text"] for step in next_steps(problem)
                if step["stage"] == "train")

    return yaml.safe_load(text), told


def learning_tools() -> tuple[Any, Any]:
    """
    書き出した学習のコードを読み込むのに要る部品があるかを見る関数 (無ければ飛ばす)

    Returns
    ----------
    tools: tuple[Any, Any]
        torch と omegaconf
    """
    for module in ("ml_found.compose", "ml_modelcontrol"):
        pytest.importorskip(module)
    tools = (pytest.importorskip("torch"), pytest.importorskip("omegaconf"))

    return tools


def written_script(root: Path) -> Any:
    """
    exported が書き出した学習のコードを読み込む関数

    Parameters
    ----------
    root: Path
        exported に渡した場所

    Returns
    ----------
    script: Any
        読み込んだモジュール
    """
    place = importlib.util.spec_from_file_location(
        "written_train", root / "project/train.py"
    )
    script = importlib.util.module_from_spec(place)
    place.loader.exec_module(script)

    return script


def refitted(root: Path, config: dict, sizes: dict[str, tuple]) -> int:
    """
    書き出した学習のコードが, データの 1 件の形を見て決め直した件数を返す関数

    Parameters
    ----------
    root: Path
        exported に渡した場所
    config: dict
        exported が返した学習の設定
    sizes: dict[str, tuple]
        データの名前から, 1 件の形

    Returns
    ----------
    count: int
        1 回に渡す件数
    """
    torch, omegaconf = learning_tools()
    cfg, diff = omegaconf.OmegaConf.create(config), {}
    written_script(root).fit_batch(cfg, diff, {"train": {
        name: torch.zeros(1).expand(320, *size)
        for name, size in sizes.items()
    }})
    count = cfg.data.batch_size
    assert ("data.batch_size" in diff) is (
        count != config["data"]["batch_size"]
    )

    return count


@pytest.mark.parametrize("size, small, count", [
    (LARGE, SMALL, 8), ((1024, 768), (256, 192), 8), ((480, 640), SMALL, 8),
    ((1080, 1920), (144, 256), 10), ((512, 512), (256, 256), 6),
    # もう小さい写真は, 件数だけを合わせる
    (SMALL, None, 8), ((96, 128), None, 32), ((48, 64), None, BATCH_SIZE)
])
def test_large_photos_are_drafted_small(
    size: tuple, small: Optional[tuple], count: int, tmp_path: Path
) -> None:
    """
    大きい写真は, 縦と横の比を変えずに縮める手順を下書きに入れ, 縮めた後の大きさか
    ら件数を決めて, 縮めたことを伝える
    """
    problem = photo_problem(tmp_path, size=size)
    start = recipe_from(problem)
    steps = start["recipe"].get("item_steps", [])
    assert steps == ([] if small is None else [
        {"op": "resize", "width": small[1], "height": small[0]}
    ])
    assert start["recipe"]["materials"][0]["align"] is True
    notes = "".join(start["notes"])
    assert ("に縮める手順を入れてあります。組にした画像も、モデルが出す画像も、こ"
            "の大きさになります。" in notes) is bool(small)
    if small:
        assert (f"写真が {size[1]:,} x {size[0]:,} と大きいので" in notes
                and f"で {small[1]} x {small[0]} に縮める" in notes)
    config, told = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == count
    assert (f"モデル D が丸ごと計算する 1 件が大きいので、1 回に渡す件数は、{count}"
            " 件にしてあります" in told) is (count < BATCH_SIZE)


def test_photos_made_from_noise_are_drafted_small(tmp_path: Path) -> None:
    """
    乱数から写真を作る課題でも, 1 件に 1 つの時刻や印は写真の大きさで変わらないので,
    縮める手順を下書きに入れる
    """
    problem = photo_problem(tmp_path, (
        "n = noise(image)\nt = uniform(件数, 1)\n印 = randint(10, 件数, 1) / 10\n"
        "混ぜ = (1 - t[:, :, None, None]) * image + t[:, :, None, None] * n\n"
        "D: モデル 混ぜ, t, 印 -> image と同じ",
        "差: mse(D(混ぜ, t, 印), n - image)"
    ))
    assert recipe_from(problem)["recipe"]["item_steps"] == [
        {"op": "resize", "width": SMALL[1], "height": SMALL[0]}
    ]


def test_photos_shrink_to_coarse_depth(tmp_path: Path) -> None:
    """
    深度の画像が写真より粗い組では, 写真を縮めて, 深度の画像はその大きさのまま使う
    """
    problem = photo_problem(tmp_path, other=SMALL)
    assert recipe_from(problem)["recipe"]["item_steps"] == [
        {"op": "resize", "width": SMALL[1], "height": SMALL[0]}
    ]
    config, _ = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == 8


@pytest.mark.parametrize("texts, other", [
    # 画素の番号で選ぶ式, 画素の数で幅を決めるぼかし, 写真の大きさを数で書いたモデル
    ((PLAIN[0], "差: mse(D(image)[:, :, 0:384], depth[:, :, 0:384])"), None),
    ((PLAIN[0] + "\nk = ones(3, 3, 5, 5) / 75",
      "差: mse(conv(D(image), k), conv(depth, k))"), None),
    (("D: モデル image -> 3 x 768 x 1024", PLAIN[1]), None),
    # 粗い写真から 2 倍の大きさの写真を作る課題と, 縦と横の比が違う組と, 縮めた後よ
    # り小さい画像との組
    (PLAIN, (1536, 2048)), (PLAIN, (512, 512)), (PLAIN, (96, 128))
])
def test_photos_tied_to_pixels_are_kept(
    texts: tuple, other: Optional[tuple], tmp_path: Path
) -> None:
    """
    縮めると別の計算になる課題では縮めず, 件数を 1 件にして, 小さくするやり方を伝え
    る
    """
    problem = photo_problem(tmp_path, texts, other=other)
    start = recipe_from(problem)
    assert "item_steps" not in start["recipe"]
    notes = "".join(start["notes"])
    assert "モデルが丸ごと計算するので、学習に多くのメモリと時間が要ります" in notes
    assert "縮める手順を入れてあります" not in notes
    config, told = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == 1
    assert "データの分析で画像を小さくすると、メモリを減らせます" in told


def test_arrays_beside_photos_keep_their_size(tmp_path: Path) -> None:
    """
    写真と同じ大きさの配列には縮める手順がかからないので, 写真も縮めない. ほかの大
    きさの配列なら縮める
    """
    write_arrays(tmp_path / "data", "pose", (4, 4))
    texts = (PLAIN[0].replace("image ->", "image, pose ->"),
             PLAIN[1].replace("D(image)", "D(image, pose)"))
    problem = photo_problem(tmp_path, texts)
    assert recipe_from(problem)["recipe"]["item_steps"][0]["width"] == 256
    problem["data"]["shapes"]["pose"]["shape"] = [*LARGE]
    assert "item_steps" not in recipe_from(problem)["recipe"]


def test_joined_photos_get_small_models(tmp_path: Path) -> None:
    """
    写真をつないで渡すモデルのように, 大きさを今の写真から決めるモデルは, 縮めた後
    の大きさで書き出す
    """
    problem = photo_problem(tmp_path, JOINED)
    assert recipe_from(problem)["recipe"]["item_steps"] == [
        {"op": "resize", "width": SMALL[1], "height": SMALL[0]}
    ]
    config, _ = exported(problem, tmp_path)
    assert config["networks"]["D"]["inputs"]["in1"]["shape"] == [6, *SMALL]
    assert config["data"]["shapes"] == {"image": [3, *SMALL],
                                        "depth": [3, *SMALL]}
    assert config["data"]["batch_size"] == 8


@pytest.mark.parametrize("size, changes, count", [
    # 手順を外したとき, 大きくしたとき, 小さくしたとき, 下書きのまま
    (LARGE, {}, 1), ((384, 512), {}, 2), ((48, 64), {}, BATCH_SIZE),
    (SMALL, {}, 8),
    # 学習を始めるときに変えた値は, そのまま使う
    (LARGE, {"data.batch_size": 4}, 4), (LARGE, {"trainer.epochs": 30}, 1)
])
def test_count_follows_exported_photos(
    size: tuple, changes: dict, count: int, tmp_path: Path
) -> None:
    """
    データの分析で写真の大きさを変えると, 書き出した学習のコードが, 1 回に渡す件数
    とエポック数を決め直し, 変えた値を実験の記録に残す
    """
    torch, omegaconf = learning_tools()
    problem = photo_problem(tmp_path)
    config, _ = exported(problem, tmp_path)
    assert config["data"]["batch_room"] == dict.fromkeys(
        ("image", "depth"), AMOUNTS[2, True]
    )
    script = written_script(tmp_path)

    cfg = omegaconf.OmegaConf.create(config)
    diff: dict[str, Any] = {}
    for key, value in changes.items():
        diff[key] = {"default": omegaconf.OmegaConf.select(cfg, key),
                     "experiment": value}
        omegaconf.OmegaConf.update(cfg, key, value)
    before, given = cfg.copy(), dict(diff)
    rows = 320
    script.fit_batch(cfg, diff, {"train": {
        name: torch.zeros(1).expand(rows, 3, *size)
        for name in ("image", "depth")
    }})
    assert cfg.data.batch_size == count
    assert (diff == given) is (count == before.data.batch_size)
    if diff == given or "trainer.epochs" in changes:
        assert cfg.trainer.epochs == before.trainer.epochs
        return

    # 更新の回数は, エポック数の下と上に届くまで変わらない
    updates = [each.trainer.epochs * -(-rows // each.data.batch_size)
               for each in (before, cfg)]
    assert cfg.trainer.epochs in EPOCH_LIMITS or (
        updates[0] <= updates[1] < updates[0] + rows
    )
    assert diff["data.batch_size"] == {
        "default": before.data.batch_size, "experiment": count
    }


def test_photos_giving_numbers_are_light(tmp_path: Path) -> None:
    """
    写真から数だけを出すモデルは軽いので, 縮めた写真なら件数を減らさず, 学習のコード
    に渡す上限も多くする. 画像を出すモデルもあれば, 少ない方に合わせる
    """
    texts = ("P: モデル image -> 2", "平均の差: mean((P(image) - mean(depth))^2)")
    problem = photo_problem(tmp_path, texts)
    assert recipe_from(problem)["recipe"]["item_steps"][0]["width"] == 256
    config, told = exported(problem, tmp_path / "light")
    assert config["data"]["batch_size"] == BATCH_SIZE
    assert config["data"]["batch_room"] == {"image": AMOUNTS[2, False]}
    assert "件にしてあります" not in told
    both = [f"{line}\n{other}" for line, other in zip(texts, PLAIN)]
    config, _ = exported(written(problem, tuple(both)), tmp_path / "both")
    assert config["data"]["batch_size"] == 8
    assert config["data"]["batch_room"] == dict.fromkeys(
        ("image", "depth"), AMOUNTS[2, True]
    )


@pytest.mark.parametrize("made, size, count", [
    # 下書きで縮めた大きさのまま, もっと縮めたとき, 縮める手順を外したとき
    ("z -> 3 x 256 x 256", SMALL, 6), ("z -> 3 x 256 x 256", (48, 64), 6),
    ("z -> 3 x 256 x 256", (3072, 4096), 1),
    # ノイズを足した写真を受け取るモデルの計算は, 写真を縮めると軽くなる
    ("noisy -> 3 x 48 x 64", SMALL, 8), ("noisy -> 3 x 48 x 64", (96, 128), 32)
])
def test_written_sizes_hold_the_count(
    made: str, size: tuple, count: int, tmp_path: Path
) -> None:
    """
    写真を見るモデルと, 数で書いた大きさの画像を作るモデルがあれば, 写真を縮めても,
    画像を作るモデルのメモリが足りなくなる件数まで増やさない
    """
    problem = photo_problem(tmp_path, (
        "z = noise(image[:, :1, 0, 0] * ones(1, 8))\n"
        "noisy = image + noise(image)\n"
        f"G: モデル {made}\nP: モデル image -> 2",
        "平均の差: mean((P(image) - mean(depth))^2)\n"
        f"大きさ: mean(G({made.split()[0]})^2)"
    ), size=SMALL)
    config, _ = exported(problem, tmp_path)
    assert config["data"]["batch_size"] == (6 if made[0] == "z" else 8)
    assert refitted(tmp_path, config, dict.fromkeys(
        config["data"]["batch_room"], (3, *size)
    )) == count


def test_small_photos_keep_their_count(tmp_path: Path) -> None:
    """
    小さい写真の課題では, 件数を決め直す行を学習のコードに書かない
    """
    problem = photo_problem(tmp_path, size=(48, 64))
    config, _ = exported(problem, tmp_path)
    assert "batch_room" not in config["data"] and 64 < LONG_SIDE
    script = (tmp_path / "project/train.py").read_text("utf-8")
    assert "fit_batch" not in script
