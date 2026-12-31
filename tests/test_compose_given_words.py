"""
役割「式で組み立てる」で, 「画像ごと」と, 予約語と同じ名前の列と, 並べる値に書い
た元の列の名前を, 書き直さずに読むことのテスト
"""

from typing import Mapping, Optional

import pytest

from ml_quest.compose_lines import Reading
from ml_quest.compose_sure import read_written

# 予約語と同じ名前の列のある表と, 録音と, 元の列の名前が「耳」の録音の組
LINKS = {"from_": [1], "to": [1], "in_": [1], "if_": [1], "y": [1]}
LINK_TRAITS = {"from_": {"column": "from", "names": ["A", "B", "C"]},
               "to": {"column": "to", "names": ["A", "B", "C"]}}
SOUNDS = {"audio": [1, 800], "sound": [1, 800]}
SOUND_TRAITS = {"audio": {"shape": [1, 800]},
                "sound": {"shape": [1, 800], "column": "耳", "kind": "audio"}}


def given_reading(
    names: str, terms: str, data: Mapping[str, list],
    traits: Optional[Mapping[str, Mapping]] = None, uses: Optional[str] = None
) -> Reading:
    """
    データのある課題で, 書いた式を読む関数

    Parameters
    ----------
    names: str
        式で使うもの
    terms: str
        小さくするもの
    data: Mapping[str, list]
        入れたデータの名前から, 1 件の形
    traits: Optional[Mapping[str, Mapping]] = None
        入れたデータの名前から, 入れたときの記録
    uses: Optional[str] = None
        学習の後に使う値

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_written({"names": names, "terms": terms, "measures": None,
                            "uses": uses}, data=data, traits=traits)

    return reading


@pytest.mark.parametrize("written, data", [
    ("画像ごと x 2, 0..1", {"image": [1, 8, 8]}),
    ("写真ごと 2", {"image": [1, 8, 8]}), ("-1..1, 録音ごと x 2", SOUNDS),
    ("データごと x 2", {"x": [1]}), ("サンプル ごと x 2", {"x": [1]})
])
def test_words_for_a_case_are_read(
    written: str, data: Mapping[str, list]
) -> None:
    """
    1 件が画像か録音のデータでは, 画像ごと, 録音ごとを, 件ごとと読む
    """
    reading = given_reading(
        f"z: 求める {written}", f"合わせる: mean(z^2) + mean({[*data][0]})", data
    )
    assert not reading.faults
    assert reading.unknowns["z"]["each"]
    assert reading.unknowns["z"]["shape"] == [2]
    assert reading.lines["names", "z"][1] == f"z: 求める {written}"


def test_columns_come_before_the_words() -> None:
    """
    「写真」という文字の列があれば, 写真ごとは, その種類ごとに求める値のまま. デー
    タに無い種類の言葉は, 件ごとと読み替えない
    """
    reading = given_reading(
        "z: 求める 写真ごと x 2", "合わせる: mean((z[写真] - x)^2)",
        {"写真": [1], "x": [1], "image": [1, 8, 8]},
        {"写真": {"column": "写真", "names": ["a", "b", "c"]}}
    )
    assert not reading.faults
    assert reading.unknowns["z"]["shape"] == [3, 2]
    fault, = given_reading("z: 求める 画像ごと x 2", "合わせる: mean(z^2)",
                           {"x": [1]}).faults
    assert "「画像ごと x 2」を読めません。" in fault.message


@pytest.mark.parametrize("text, spelled", [
    ("mean((z[to] - z[from] - y)^2)", "mean((z[to] - z[from_] - y)**2)"),
    # 数だけの列には, 元の名前の記録が無い
    ("mean((z[from] * in - y)^2)", "mean((z[from_] * in_ - y)**2)")
])
def test_reserved_columns_are_read(text: str, spelled: str) -> None:
    """
    from や in のような, 式では名前に使えない語と同じ名前の列も, 元の名前で読む
    """
    reading = given_reading("z: 求める 3", f"合わせる: {text}", LINKS,
                            LINK_TRAITS)
    assert not reading.faults
    assert reading.terms["合わせる"]["formula"] == spelled


@pytest.mark.parametrize("text, word", [
    # その名前の列が無い語と, 式で意味のある語
    ("mean((z[from] * class - y)^2)", "は、式の中では名前に使えません。"),
    ("mean((z[to] * if - y)^2)", "この書き方は読めません。")
])
def test_other_reserved_words_still_stop(text: str, word: str) -> None:
    """
    その名前の列が無い予約語と, 条件の書き方に使う語は, 列の名前とは読まない
    """
    fault, = given_reading("z: 求める 3", f"合わせる: {text}", LINKS,
                           LINK_TRAITS).faults
    assert word in fault.message and not fault.sure


@pytest.mark.parametrize("title", [
    "残った音 (耳 と並べる)", "残った音（耳と並べる）"
])
def test_beside_values_take_the_first_names(title: str) -> None:
    """
    使う値と並べる値にも, 元の列の名前を書ける
    """
    reading = given_reading("w: 求める, 0..1\n残り = w * audio + 耳",
                            "静かに: mean(残り^2)", SOUNDS, SOUND_TRAITS,
                            f"{title}: 残り")
    assert not reading.faults
    assert reading.uses["残った音"]["beside"] == ["sound"]
    assert reading.lines["uses", "残った音"][1] == f"{title}: 残り"


def test_unknown_beside_values_still_stop() -> None:
    """
    並べる値の名前がデータに無ければ, 今までどおり止める
    """
    fault, = given_reading("w: 求める, 0..1\n残り = w * audio + 耳",
                           "静かに: mean(残り^2)", SOUNDS, SOUND_TRAITS,
                           "残った音 (口 と並べる): 残り").faults
    assert "並べる値「口」の書き方が合いません。" in fault.message
