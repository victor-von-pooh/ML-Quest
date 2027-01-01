# 手元で作る小さな音のモデル (テストで使う)
from pathlib import Path

import pytest

# 小さなモデルが出す特徴の数
WIDTH = 12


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
