"""
公開のモデルの計算がメモリを多く使う課題で, 1 回に渡す件数を 1 件の大きさから少な
く決めることを確認するテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import yaml

from ml_quest import make_project, next_steps
from ml_quest.compose_batch import FEW, SECONDS, batch_limit, item_size
from ml_quest.compose_public import SOUND, SOUND_RATE
from ml_quest.compose_role import read_composed
from ml_quest.compose_skeleton import BATCH_SIZE, TUNED_BATCH
from test_compose_latents import (
    FLOW, MADE, NEAR, REPAIRED, SEEN, flowing, latent_problem
)
from test_compose_sounds import sound_problem

# 学習するモデルの答えを, 画像に戻してから入れた画像と比べる
DECODED = "画像の差: mse(Dec(x - w * V(x, t)), image)"


def written(problem: dict, tmp_path: Path) -> tuple[int, str, str]:
    """
    プロジェクトを書き出し, 1 回に渡す件数と, 学習の設定と手順の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    tmp_path: Path
        書き出す場所

    Returns
    ----------
    count: int
        1 回に渡す件数
    text: str
        学習の設定の, 書いたままの文
    told: str
        学習の段階の手順の文
    """
    project = tmp_path / "project"
    make_project(problem, project)
    text = (project / "configs/default/train.yaml").read_text("utf-8")
    told = next(step["text"] for step in next_steps(problem)
                if step["stage"] == "train")

    return yaml.safe_load(text)["data"]["batch_size"], text, told


@pytest.mark.parametrize("side, count", [
    (32, 64), (64, 64), (128, 16), (256, 4), (512, 1)
])
def test_count_fits_pictures(side: int, count: int, tmp_path: Path) -> None:
    """
    学習するモデルが作った画像を VAE に通す課題では, 画像の大きさから件数を決め,
    減らしたときだけ理由を書くことを確かめる関数
    """
    problem = latent_problem(tmp_path, flowing(), DECODED, side=side)
    found, text, told = written(problem, tmp_path)
    assert found == count
    fewer = count < BATCH_SIZE
    assert ("モデル Dec の計算はメモリを多く使う" in text) is fewer
    assert (f"大きさに合わせて {count} 件にしてあります" in told) is fewer
    assert ("バッチサイズを減らしてください" in told) is (1 < count < 64)
    assert ("画像を小さくすると、メモリを減らせます" in told) is (count == 1)


@pytest.mark.parametrize("option, seconds, ways", [
    (", LoRA 4", 10, "音を短く切るか, モデル E の行の LoRA を外して重みを固定する"),
    (", LoRA 4", 1, None), ("", 10, None)
])
def test_few_rows_are_told(
    option: str, seconds: int, ways: Optional[str], tmp_path: Path
) -> None:
    """
    1 回に渡す件数がとても少ないときだけ, 件どうしを比べる式では学びにくいこと
    と, 件数を増やす方法を, 学習の設定と README に書くことを確かめる関数
    """
    problem = sound_problem(tmp_path, option=option)
    for trait in problem["data"]["shapes"].values():
        trait["shape"] = [1, seconds * SOUND_RATE]
    count, text, _ = written(problem, tmp_path)
    assert (count <= FEW) is bool(ways)
    readme = (tmp_path / "project/README.md").read_text("utf-8")
    for place in (text, readme):
        assert ("ほかの件と比べる式 (対照学習など)" in place) is bool(ways)
        assert not ways or f"{ways}と, 件数を増やせる" in place


def test_made_pictures_need_a_smaller_model(tmp_path: Path) -> None:
    """
    学習で変わる画像を通すモデルでは, 重みを固定しても多くは渡せないので, その方
    法を書かないことを確かめる関数
    """
    seen = SEEN.replace("facebook/dinov2-small", "google/vit-base-patch16-384")
    problem = latent_problem(tmp_path, seen.strip() + REPAIRED, NEAR, None)
    count, text, _ = written(problem, tmp_path)
    assert count == 2
    assert "  # モデル E を小さい画像を読むモデルに替えると, 件数を" in text


@pytest.mark.parametrize("names, terms, count", [
    # 作った画像の特徴を近づける課題と, 入れた画像の特徴だけを使う課題. 1 つ目は,
    # 画像のモデルよりも, 画像を作るモデルに通せる件数の方が少ない
    (SEEN.strip() + REPAIRED, NEAR, 6),
    (SEEN.strip() + "\nG: モデル f -> 3", "当てる: mean(G(f)^2)", 64),
    # 入れた画像を縮めるだけの課題と, 学習の後に画像に戻すだけの課題
    (flowing(), FLOW, 64),
    (flowing(), FLOW + " + mean((Dec(z) - image)^2)", 64)
])
def test_only_made_pictures_are_counted(
    names: str, terms: str, count: int, tmp_path: Path
) -> None:
    """
    画像のモデルは, 学習するモデルが作った画像を通すときだけ件数を減らすことを確
    かめる関数
    """
    uses = MADE if "Dec" in names else None
    problem = latent_problem(tmp_path, names, terms, uses, side=256)
    found, text, told = written(problem, tmp_path)
    assert found == count
    assert ("少なくしてある" in text) is (count < BATCH_SIZE)
    assert ("件にしてあります" in told) is (count < BATCH_SIZE)


@pytest.mark.parametrize("option, seconds, count", [
    # 重みを変えないモデルは, 部品が何件かずつに分けて計算するので減らさない
    ("", 10, 64), (", LoRA 4", 1, 16), (", LoRA 4", 4, 4), (", LoRA 4", 20, 1)
])
def test_count_fits_sounds(
    option: str, seconds: int, count: int, tmp_path: Path
) -> None:
    """
    音のモデルは, 重みも学習するときだけ, 音の長さから件数を決めることを確かめる
    関数
    """
    problem = sound_problem(tmp_path, option=option)
    for trait in problem["data"]["shapes"].values():
        trait["shape"] = [1, seconds * SOUND_RATE]
    reading = read_composed(problem)
    usual = TUNED_BATCH if option else BATCH_SIZE
    limit = batch_limit(reading, problem["data"]["shapes"], usual)
    assert (limit.count if limit else usual) == count


def test_sound_length_is_the_longest(tmp_path: Path) -> None:
    """
    長さの違う音は一番長いもので数え, 長さが分からなければ決めた長さとみなすこと
    を確かめる関数
    """
    reading = read_composed(sound_problem(tmp_path))
    name = next(name for name, network in reading.networks.items()
                if network.get("reads") == SOUND)
    for trait, seconds in (
        ({"shape": [2, 3 * SOUND_RATE]}, 3), ({"shape": None}, SECONDS),
        ({"uneven": [[1, SOUND_RATE], [1, 2 * SOUND_RATE]]}, 2)
    ):
        size = item_size(reading, name, {"audio": trait})
        assert size == seconds * SOUND_RATE


@pytest.mark.parametrize("place, count", [
    ("facebook/dinov2-small", 16), ("google/vit-base-patch16-384", 5)
])
def test_count_fits_tuned_pictures(
    place: str, count: int, tmp_path: Path
) -> None:
    """
    画像のモデルの重みも学習するときは, 入れた画像を渡すだけでも, モデルが読む画
    像の大きさから件数を決めることを確かめる関数
    """
    names = f"E: 既製のモデル {place}, 全体, LoRA 4\nG: モデル f -> 3\nf = E(image)"
    problem = latent_problem(tmp_path, names, "当てる: mean(G(f)^2)", None)
    assert written(problem, tmp_path)[0] == count


@pytest.mark.parametrize("option", [None, "LoRA 4"])
def test_tuned_count_is_the_limit(
    option: Optional[str], tmp_path: Path
) -> None:
    """
    公開のモデルも学習する課題では, その件数を超えないことを確かめる関数
    """
    seen = SEEN.replace("全体", f"全体, {option}") if option else SEEN
    problem = latent_problem(tmp_path, seen.strip() + REPAIRED, NEAR, None,
                             side=64)
    count = written(problem, tmp_path)[0]
    assert count == 8 <= TUNED_BATCH
