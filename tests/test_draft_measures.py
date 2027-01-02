"""
データに合わせる例の測る値が, 実際には届かない値と比べないことの確認
"""

import pytest

from ml_quest.compose_language_drafts import DRAFTS
from ml_quest.compose_pair_drafts import Pairs, pair_draft


@pytest.mark.parametrize("draft", [
    *DRAFTS.values(),
    pair_draft(Pairs("image", ("image",), ("clean",), ("image", "clean"),
                     True)),
    pair_draft(Pairs("audio", ("audio",), ("voice", "noise"),
                     ("audio", "voice", "noise"), False)),
])
def test_measures_have_no_unreachable_best(draft: dict[str, str]) -> None:
    """
    言語モデル, 画像の変換, 音源分離の例が, 測る値の向きを書き, 差 0 や正解率 1 を
    最良の値として書かないことを確かめる関数

    Parameters
    ----------
    draft: dict[str, str]
        欄の名前から, 例

    Returns
    ----------
    None
    """
    assert "ほど良い): " in draft["measures"]
    assert "最良" not in draft["measures"]
