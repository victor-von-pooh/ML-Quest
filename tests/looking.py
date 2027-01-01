# 公開のモデルを式で使う課題の, 手元で作る小さなモデル (画像, 音, 文, 潜在表現) と,
# 組にしたデータ (同じ形で色の違う 2 枚の画像と, 同じ高さの並びで音色の違う
# 2 本の音. テストで使う)
import wave
from pathlib import Path
from typing import Iterable

import numpy as np
import pytest

# 小さなモデルが読む画像の高さと幅と, 特徴の数
SIDE, WIDTH = 224, 12

# 音の長さ (秒) と, 元の音のサンプリング周波数
SECONDS, RATE = 1, 8000

# 2 つの特徴を結び付ける課題. 特徴の数は, 式のどこにも書かない
PULL = (
    "結び付ける: mean(logsumexp(S, dim=1) - sum(za * zb, dim=1) / 0.1)"
)


def linked(
    place: str, option: str = "", second: str = "views", first: str = "image"
) -> str:
    """
    2 枚の画像か 2 本の音の特徴を結び付ける課題の, 使うものを書く関数

    Parameters
    ----------
    place: str
        公開のモデルの名前か, 重みのフォルダ
    option: str = ""
        モデルの名前の後に書くこと (例: LoRA 8)
    second: str = "views"
        2 つ目の画像か音の式
    first: str = "image"
        1 つ目の画像か音の式

    Returns
    ----------
    names: str
        「式で使うもの」に書く行
    """
    names = "\n".join([
        # 特徴を受け取るモデルを先に書いても, 公開のモデルから組み立てる
        "P: モデル h -> 8", f"E: 学習済みのモデル {place}, 全体{option}",
        f"h = E({first})", f"g = E({second})",
        "za = P(h) / norm(P(h), dim=1, keepdim=True)",
        "zb = P(g) / norm(P(g), dim=1, keepdim=True)",
        "S = za @ transpose(zb) / 0.1"
    ])

    return names


def save_eyes(path: Path, depth: int = 1) -> Path:
    """
    重みが乱数の, 小さな画像のモデルを保存する関数

    Parameters
    ----------
    path: Path
        書く場所
    depth: int = 1
        層の数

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
        num_hidden_layers=depth, num_attention_heads=2, initializer_range=0.5
    )
    transformers.Dinov2Model(config).save_pretrained(path)
    transformers.BitImageProcessor(
        size={"shortest_edge": SIDE},
        crop_size={"height": SIDE, "width": SIDE},
        image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225]
    ).save_pretrained(path)

    return path


def save_vae(path: Path) -> Path:
    """
    重みが乱数の, 縦横を 8 分の 1 に縮める小さな VAE を保存する関数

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
    diffusers = pytest.importorskip("diffusers")
    torch.manual_seed(0)
    diffusers.AutoencoderKL(
        block_out_channels=(4, 4, 4, 4), layers_per_block=1,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4, norm_num_groups=2,
        latent_channels=4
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


def save_ears(path: Path, rate: int = 16000) -> Path:
    """
    重みが乱数の, 小さな音のモデルを保存する関数

    Parameters
    ----------
    path: Path
        書く場所
    rate: int = 16000
        モデルが学習した音のサンプリング周波数

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    # 乱数の重みを大きめにして, 音ごとに違う特徴を出す
    config = transformers.HubertConfig(
        hidden_size=WIDTH, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=24, conv_dim=(8, 8), conv_stride=(20, 16),
        conv_kernel=(40, 16), num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2,
        initializer_range=0.5
    )
    transformers.HubertModel(config).save_pretrained(path)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=rate, do_normalize=True
    ).save_pretrained(path)

    return path


def write_sounds(root: Path, count: int = 24, channels: int = 1) -> Path:
    """
    高さの並びが同じで音色の違う 2 本を, 音声と, 組にした配列に書く関数

    Parameters
    ----------
    root: Path
        書く場所
    count: int = 24
        組の数
    channels: int = 1
        音声のチャンネルの数

    Returns
    ----------
    path: Path
        sounds (WAV. 8,000 Hz) と views (16,000 Hz の波形の配列) のあるディレク
        トリ
    """
    path, numbers = root / "pairs", np.random.default_rng(0)
    for name in ("sounds", "views"):
        (path / name).mkdir(parents=True)
    for index in range(count):
        pitches = 200 * 2 ** (numbers.integers(0, 24, 4) / 12)
        waves = []
        for rate in (RATE, 2 * RATE):
            times = np.arange(SECONDS * rate) / rate
            steps = pitches[(times * 4 / SECONDS).astype(int)]
            waves.append(sum(
                part * np.sin(2 * np.pi * steps * times * number)
                for number, part in enumerate(numbers.uniform(0.05, 0.3, 3), 1)
            ))
        with wave.open(str(path / "sounds" / f"{index:03}.wav"), "wb") as file:
            file.setnchannels(channels)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(
                (waves[0] * 32767).astype("<i2").repeat(channels).tobytes()
            )
        np.save(path / "views" / f"{index:03}.npy",
                waves[1].astype("float32"))

    return path


def save_reader(path: Path, texts: Iterable[str]) -> Path:
    """
    重みが乱数の, 1 文字ずつ読む小さな文のモデルを保存する関数

    Parameters
    ----------
    path: Path
        書く場所
    texts: Iterable[str]
        読む文 (中の文字を語彙にする)

    Returns
    ----------
    path: Path
        モデルのフォルダ
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]",
             *sorted({letter for text in texts for letter in text})]
    inner = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {word: index for index, word in enumerate(words)}, unk_token="[UNK]"
    ))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Split("", "isolated")
    inner.post_processor = tokenizers.processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=inner, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]"
    ).save_pretrained(path)
    torch.manual_seed(0)
    config = transformers.BertConfig(
        vocab_size=len(words), hidden_size=2 * WIDTH, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=128, initializer_range=1.0
    )
    transformers.BertModel(config).save_pretrained(path)

    return path


def write_captions(root: Path, count: int = 48) -> list[str]:
    """
    4 つの隅のどれか 1 つに色を塗った画像と, 色と場所を書いた文の表を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ (文は metadata.csv の「説明」の列)
    count: int = 48
        画像の数

    Returns
    ----------
    texts: list[str]
        画像ごとの文
    """
    image_module = pytest.importorskip("PIL.Image")
    colors = {"赤": (1, 0, 0), "緑": (0, 1, 0), "青": (0, 0, 1)}
    places = ("左上", "右上", "左下", "右下")
    texts, rows = [], ["file_name,説明"]
    root.mkdir(parents=True)
    for index in range(count):
        name, place = [*colors][index % 3], index // 3 % 4
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        top, left = place // 2 * 4, place % 2 * 4
        pixels[top:top + 4, left:left + 4] = np.multiply(colors[name], 255)
        image_module.fromarray(pixels).save(root / f"{index:02}.png")
        texts.append(f"{places[place]}が{name}い絵")
        rows.append(f"{index:02}.png,{texts[-1]}")
    (root / "metadata.csv").write_text("\n".join(rows), encoding="utf-8")

    return texts
