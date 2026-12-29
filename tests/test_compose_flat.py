"""
学習の後に使う値が, 正解と比べた式と同じモデルを使うかを見分けるテスト
"""

from typing import Any

import pytest

from ml_quest.compose_flat import shared_rows

# 速度のモデルで, 乱数から絵を作る課題
MODELS: dict[str, Any] = {"V": {}, "D": None}
TERMS = {"速度": "mse(V(途中, t), 向き)", "印": "mse(D(image), y)"}


@pytest.mark.parametrize("use, more, terms", [
    ("V(noise(image), 0)", {}, ["速度"]),
    ("D(V(image, 0))", {}, ["速度", "印"]),
    ("mean(image)", {}, []),
    # 途中の量と, 繰り返しで変わる値の元までたどる
    ("2 * 絵", {"values": {"絵": "V(元, 0)", "元": "noise(image)"}}, ["速度"]),
    ("x[-1]", {"loops": {"作る": {"steps": 5, "state": {"x": {
        "start": "noise(image)", "next": "x + 0.2 * V(x, step / 5)"
    }}}}}, ["速度"]),
    # 後から追いかけるモデルは, 元のモデルとみなす
    ("E(image, 0)", {"models": {**MODELS, "E": {"follows": "V"}}}, ["速度"])
])
def test_uses_of_the_same_model_are_found(
    use: str, more: dict[str, Any], terms: list[str]
) -> None:
    """
    式と同じモデルを使う値だけを, 式の名前と一緒に返す
    """
    rows = shared_rows({"compose": {
        "models": MODELS, "uses": {"作った絵": {"formula": use}},
        "terms": {name: {"formula": text} for name, text in TERMS.items()},
        **more
    }})
    assert rows == [{"use": "作った絵", "term": term} for term in terms]


@pytest.mark.parametrize("config", [None, {}, {"compose": {}}, {"compose": {
    "models": {"V": {}}, "terms": {"差": {"formula": "mse(V(x), y)"}}
}}])
def test_config_without_uses_has_no_rows(config: Any) -> None:
    """
    式で組み立てる課題でないか, 使う値が無ければ空
    """
    assert shared_rows(config) == []
