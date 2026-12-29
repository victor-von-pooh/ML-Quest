"""
役割「式で組み立てる」で, 縦と横に並ぶ 1 枚の場や立体を「格子 64 x 64」のように
チャンネルの軸の無いまま書いたときに, 読まれ方の違いを伝える文のテスト
"""

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Fault


def noted(size: str, model: str) -> list[Fault]:
    """
    値の大きさとモデルの行から, 確認を求める文を返す関数

    Parameters
    ----------
    size: str
        渡す値の, 件数を含む大きさ
    model: str
        「G: モデル」の後

    Returns
    ----------
    notes: list[Fault]
        確認を求める文 (無ければ空)
    """
    reading = read_compose(f"値 = normal({size})\nG: モデル {model}",
                           "合わせる: mean(abs(G(値))^2)")
    assert reading.faults == reading.unfit == []

    return reading.notes


@pytest.mark.parametrize(("size", "model", "fixed", "kept"), [
    ("8, 24, 24", "格子 24 x 24 -> 格子 24 x 24", "画像 24 x 24 -> 画像 24 x 24",
     "波形 24 x 24 -> 波形 24 x 24"),
    # 縦が長さとして大きければ, 横と違っていても伝える
    ("8, 20, 48", "格子 20 x 48 -> 3, 幅 32", "画像 20 x 48 -> 3, 幅 32",
     "波形 20 x 48 -> 3, 幅 32"),
    # 種類を書いていない行と, 渡す値の名前を書いた行
    ("8, 24, 24", "24 x 24 -> 24 x 24", "画像 24 x 24 -> 画像 24 x 24",
     "波形 24 x 24 -> 波形 24 x 24"),
    ("8, 24, 24", "値 -> 値 と同じ, 深さ 4",
     "画像 値 24 x 24 -> 画像 24 x 24, 深さ 4",
     "波形 値 24 x 24 -> 波形 24 x 24, 深さ 4")
])
def test_field_readings_are_told(
    size: str, model: str, fixed: str, kept: str
) -> None:
    """
    今の読み方と, 1 枚の場として読む行を伝える. 場の行に直すか, 今の読み方をはっ
    きり書けば, 伝えなくなる
    """
    note, = noted(size, model)
    first, second = size.split(", ")[1:]
    assert f"1 点が {first} 個の値を持つ {second} 点の並びと読みます。" in note.message
    assert f"「波形 {first} x {second}」と書くと、この確認は出ません。" in (
        note.message
    )
    assert note.example == f"G: モデル {fixed}"
    assert noted(size, fixed) == noted(size, kept) == []


def test_solid_readings_are_told() -> None:
    """
    縦と横と奥行きが同じ格子は, チャンネルの数の 1 を足した行と, 値のそろえ方を
    伝える
    """
    note, = noted("8, 12, 12, 12", "格子 12 x 12 x 12 -> 1")
    assert "1 点が 12 個の値を持つ 12 x 12 の画像と読みます。" in note.message
    assert "「reshape(値, -1, 1, 12, 12, 12)」" in note.message
    assert note.example == "G: モデル 格子 1 x 12 x 12 x 12 -> 1"
    assert noted("8, 1, 12, 12, 12", "格子 1 x 12 x 12 x 12 -> 1") == []


@pytest.mark.parametrize(("size", "model"), [
    # 初めの数が小さく, ほかと違えば, チャンネルの数とみなす
    ("8, 3, 48", "格子 3 x 48 -> 格子 3 x 48"),
    ("8, 8, 24, 24", "格子 8 x 24 x 24 -> 格子 8 x 24 x 24"),
    ("8, 2, 12, 12, 12", "格子 2 x 12 x 12 x 12 -> 1"),
    ("8, 48", "格子 48 -> 格子 48"),
    # 種類を書いていない行は, 小さい表や, 縦と横の違う表では伝えない
    ("8, 5, 5", "5 x 5 -> 5 x 5"),
    ("8, 40, 24", "40 x 24 -> 40 x 24"),
    ("8, 24, 24, 24", "24 x 24 x 24 -> 1"),
    # 場として書いた行. 出すものに種類を書いていなくても, 受け取るものに合わせる
    ("8, 24, 24", "画像 24 x 24 -> 24 x 24")
])
def test_clear_sizes_are_silent(size: str, model: str) -> None:
    """
    読まれ方が書いた人のつもりと同じとみなせる行では伝えない
    """
    assert noted(size, model) == []
