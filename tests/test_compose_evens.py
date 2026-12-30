"""
役割「式で組み立てる」の, 学習の後に測った値を渡す行で, 件の数が違う値を一緒に渡せな
いことを書き出す前に伝えることを確認するテスト
"""

from typing import Optional

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading

# 点ごとに, 物それぞれとの近さを求める課題の, 式で使うものと式
POINTS = "点 = uniform(64, 2)\n物 = uniform(8, 3)\nK: モデル 2 -> 3"
NEAR = "K(点) @ transpose(物)"


def read(
    names: str, takes: str, formula: str, term: Optional[str] = None,
    data: Optional[dict] = None
) -> Reading:
    """
    値を渡す課題を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    takes: str
        渡す名前
    formula: str
        使う値の式
    term: Optional[str] = None
        小さくする式 (無ければ, 使う値の 2 乗の平均)
    data: Optional[dict] = None
        データの名前から, 1 件の形

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(names, f"差: {term or f'mean(({formula})^2)'}",
                           uses=f"答え ({takes} を渡す): {formula}", data=data)

    return reading


@pytest.mark.parametrize("names, takes, formula, words, kept, data", [
    (POINTS, "点, 物", NEAR, "点 は 64 件、物 は 8 件なので", "点", None),
    (POINTS, "点, 物", "物 @ transpose(K(点))",
     "点 は 64 件、物 は 8 件なので", "物", None),
    ("物 = uniform(8, 3)\nK: モデル 2 -> 3", "x, 物",
     "K(x) @ transpose(物)", "x は 1 回の学習で使う件数、物 は 8 件なので",
     "x", {"x": [2]}),
    (POINTS.replace("物 =", "基 = uniform(8, 3)\n物 = 基 +"), "点, 物", NEAR,
     "点 は 64 件、物 は 8 件なので", "点", None)
])
def test_values_shared_by_all_items_are_not_given(
    names: str, takes: str, formula: str, words: str, kept: str,
    data: Optional[dict]
) -> None:
    """
    答えと件の数が違う値は, 決まった値にして渡さない書き方を伝え, そのとおりに直すと
    直す所が無くなること

    Parameters
    ----------
    names: str
        式で使うもの
    takes: str
        渡す名前
    formula: str
        使う値の式
    words: str
        件の数の言い方
    kept: str
        渡すままにする名前
    data: Optional[dict]
        データの名前から, 1 件の形

    Returns
    ----------
    None
    """
    fault, = read(names, takes, formula, data=data).faults
    assert fault.field == "uses" and words in fault.message
    assert "一緒に渡す値は、件数をそろえてください" in fault.message
    assert fault.example == f"答え ({kept} を渡す): {formula}"
    rows = names.split("\n")
    for index, row in enumerate(rows):
        fixed = row.replace(" =", ":")
        if f"「{row}」を「{fixed}」に" in fault.message:
            rows[index] = fixed
    assert rows != names.split("\n")
    assert not read("\n".join(rows), kept, formula, data=data).faults


@pytest.mark.parametrize("names, formula, count", [
    ("点 = uniform(64, 2)\n物 = transpose(点) @ 点\nK: モデル 2 -> 2", NEAR, 2),
    # 答えの件の数がどの値とも違うと, どれを決まった値にするのかが分からない
    (POINTS, "K(点)[:4] + 物[:4]", 8), (POINTS, f"reshape({NEAR}, 512, 1)", 8)
])
def test_values_that_cannot_be_settled_are_told(
    names: str, formula: str, count: int
) -> None:
    """
    決まった値にする値が分からないか, できないときは, 直した行を出さずに, 件数が違う
    ことだけを伝えること

    Parameters
    ----------
    names: str
        式で使うもの
    formula: str
        使う値の式
    count: int
        物 の件の数

    Returns
    ----------
    None
    """
    fault, = read(names, "点, 物", formula).faults
    assert fault.message.endswith(
        f"点 は 64 件、物 は {count} 件なので、推論の段階で 1 件ずつ組にして渡せませ"
        "ん。1 件に 1 つずつ並ぶ値だけを渡す式にしてください。"
    )
    assert fault.example == ""


@pytest.mark.parametrize("rows, data", [
    ("点 = uniform(64, 2)\nz = normal(64, 2)", None),
    # 1 件だけ作る値は, ほかの値の件の数に合わせて広がる
    ("点 = uniform(64, 2)\nz = normal(1, 2)", None),
    ("z = 2 * normal(1, 2)", {"点": [2]}),
    ("z = noise(点)", {"点": [2]}),
    ("点 = uniform(64, 2)\n番 = randint(2, 64)\nz = one_hot(番, 2)", None)
])
def test_even_values_are_free(rows: str, data: Optional[dict]) -> None:
    """
    件の数が同じ値と, 1 件だけ作る値は, 一緒に渡せること

    Parameters
    ----------
    rows: str
        値を作る行
    data: Optional[dict]
        データの名前から, 1 件の形

    Returns
    ----------
    None
    """
    reading = read(f"{rows}\nK: モデル 2 -> 3", "点, z", "K(点 + z)",
                   data=data)
    assert not reading.faults
