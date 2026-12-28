# 画像の公開のモデルを式で使う課題の, 手元で作る小さな画像のモデルと, 同じ形で色
# の違う 2 枚を組にした画像 (テストで使う)
from pathlib import Path

import numpy as np
import pytest

# 小さなモデルが読む画像の高さと幅と, 特徴の数
SIDE, WIDTH = 224, 12

# 2 枚の画像の特徴を結び付ける課題. 特徴の数は, 式のどこにも書かない
PULL = (
    "結び付ける: mean(logsumexp(S, dim=1) - sum(za * zb, dim=1) / 0.1)"
)


def linked(place: str, option: str = "", second: str = "views") -> str:
    """
    2 枚の画像の特徴を結び付ける課題の, 使うものを書く関数

    Parameters
    ----------
    place: str
        画像のモデルの名前か, 重みのフォルダ
    option: str = ""
        モデルの名前の後に書くこと (例: LoRA 8)
    second: str = "views"
        2 枚目の画像の式

    Returns
    ----------
    names: str
        「式で使うもの」に書く行
    """
    names = "\n".join([
        # 特徴を受け取るモデルを先に書いても, 公開のモデルから組み立てる
        "P: モデル h -> 8", f"E: 既製のモデル {place}, 全体{option}",
        "h = E(image)", f"g = E({second})",
        "za = P(h) / norm(P(h), dim=1, keepdim=True)",
        "zb = P(g) / norm(P(g), dim=1, keepdim=True)",
        "S = za @ transpose(zb) / 0.1"
    ])

    return names


def save_eyes(path: Path) -> Path:
    """
    重みが乱数の, 小さな画像のモデルを保存する関数

    Parameters
    ----------
    path: Path
        書く場所

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    # 乱数の重みを大きめにして, 画像ごとに違う特徴を出す
    config = transformers.Dinov2Config(
        image_size=SIDE, patch_size=14, hidden_size=WIDTH, mlp_ratio=2,
        num_hidden_layers=1, num_attention_heads=2, initializer_range=0.5
    )
    transformers.Dinov2Model(config).save_pretrained(path)
    transformers.BitImageProcessor(
        size={"shortest_edge": SIDE},
        crop_size={"height": SIDE, "width": SIDE},
        image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225]
    ).save_pretrained(path)

    return path


def write_pictures(
    root: Path, count: int = 24, side: int = SIDE, mode: str = "RGB",
    paired: bool = True
) -> Path:
    """
    四角の場所が同じで色の違う 2 枚を, 画像と, 組にした配列に書く関数

    Parameters
    ----------
    root: Path
        書く場所
    count: int = 24
        組の数
    side: int = SIDE
        画像の高さと幅 (配列はいつも SIDE)
    mode: str = "RGB"
        画像の色 (L なら灰色)
    paired: bool = True
        組にした配列も書くか

    Returns
    ----------
    path: Path
        images と views のあるディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    path, numbers = root / "pairs", np.random.default_rng(0)
    for name in ("images", "views") if paired else ("images",):
        (path / name).mkdir(parents=True)
    for index in range(count):
        top, left = numbers.integers(0, SIDE // 2, 2)
        views = []
        for _ in range(2):
            view = np.ones((SIDE, SIDE, 3)) * numbers.random(3)
            view[top:top + SIDE // 2, left:left + SIDE // 2] = (
                numbers.random(3)
            )
            views.append(view)
        image_module.fromarray((views[0] * 255).astype("uint8")).resize(
            (side, side)
        ).convert(mode).save(path / "images" / f"{index:03}.png")
        if paired:
            np.save(path / "views" / f"{index:03}.npy",
                    views[1].transpose(2, 0, 1).astype("float32"))

    return path
