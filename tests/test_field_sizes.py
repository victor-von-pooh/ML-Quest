"""
役割「式で組み立てる」で, 画像, 波形, 時系列, 格子, 点の集まりを受け取るモデルに,
軸の数かチャンネルの数の違う値を渡したことを, 書き出す前に伝える文のテスト
"""

from typing import Optional

import pytest

from ml_quest.compose import read_compose

# 1 件ごとに渡す値の大きさから, 式で使うものの行
VALUE = "値 = normal({})\nG: モデル {}"
TERM = "合わせる: mean(abs(G(値))^2)"


def told(
    size: str, model: str, data: Optional[dict] = None
) -> tuple[str, str]:
    """
    値の大きさとモデルの行から, 直す所の文と直した行を返す関数

    Parameters
    ----------
    size: str
        渡す値の, 件数を含む大きさ
    model: str
        「G: モデル」の後
    data: Optional[dict] = None
        入れたデータの, 1 件の形

    Returns
    ----------
    fault: tuple[str, str]
        文と, 直した行 (直す所が無ければ, どちらも空)
    """
    faults = read_compose(VALUE.format(size, model), TERM, None, data).faults
    if not faults:
        return "", ""
    fault, = faults

    return fault.message, fault.example


@pytest.mark.parametrize(("size", "model", "shape", "fixed"), [
    # 1 つだけのチャンネルの軸を, 行にだけ書いたか, 値だけが持つ. 同じものを出
    # す所も一緒に直す
    ("64, 28, 28", "画像 1 x 28 x 28 -> 画像 1 x 28 x 28", "28 x 28",
     "画像 28 x 28 -> 画像 28 x 28"),
    ("64, 28, 28", "画像 1 x 28 x 28 -> 10, 幅 32", "28 x 28",
     "画像 28 x 28 -> 10, 幅 32"),
    ("64, 1, 28, 28", "画像 28 x 28 -> 画像 28 x 28", "1 x 28 x 28",
     "画像 1 x 28 x 28 -> 画像 1 x 28 x 28"),
    ("64, 128", "波形 1 x 128 -> 波形 1 x 128", "128",
     "波形 128 -> 波形 128"),
    ("64, 1, 128", "波形 128 -> 波形 128", "1 x 128",
     "波形 1 x 128 -> 波形 1 x 128"),
    ("64, 40", "時系列 40 x 1 -> 時系列 40 x 1", "40",
     "時系列 40 -> 時系列 40"),
    ("64, 1, 16", "格子 16 -> 3", "1 x 16", "格子 1 x 16 -> 3"),
    # 縦と横だけの格子は, 同じように読む画像で書く
    ("8, 16, 16", "格子 1 x 16 x 16 -> 格子 1 x 16 x 16", "16 x 16",
     "画像 16 x 16 -> 画像 16 x 16"),
    # チャンネルか列の数が違う. 出すものは変えない
    ("64, 1, 28, 28", "画像 3 x 28 x 28 -> 画像 3 x 28 x 28", "1 x 28 x 28",
     "画像 1 x 28 x 28 -> 画像 3 x 28 x 28"),
    ("64, 3, 128", "波形 1 x 128 -> 4", "3 x 128", "波形 3 x 128 -> 4"),
    ("64, 40, 5", "時系列 40 x 3 -> 1", "40 x 5", "時系列 40 x 5 -> 1"),
    ("8, 2, 6, 6, 6", "格子 1 x 6 x 6 x 6 -> 1", "2 x 6 x 6 x 6",
     "格子 2 x 6 x 6 x 6 -> 1"),
    ("8, 50, 2", "点の集まり 100 x 3 -> 1", "50 x 2",
     "点の集まり 50 x 2 -> 1"),
    # 種類を書いていない行は, 軸の数から決まる種類で比べる
    ("64, 4, 28", "3 x 28 -> 10", "4 x 28", "4 x 28 -> 10"),
    ("64, 28", "3 x 28 -> 10", "28", "28 -> 10"),
    # 縦と横を 1 列に並べた値は, 画像としては読めない
    ("64, 784", "画像 28 x 28 -> 10", "784", "784 -> 10")
])
def test_unreadable_values_are_told(
    size: str, model: str, shape: str, fixed: str
) -> None:
    """
    軸の数かチャンネルの数が合わなければ, 渡している値の大きさと, 写せば直る行を
    伝える
    """
    message, example = told(size, model)
    assert f"と書いてありますが、渡している値 値 の 1 件の大きさは {shape} です" in (
        message
    )
    assert example == f"G: モデル {fixed}"
    assert told(size, fixed) == ("", "")


def test_solid_is_reshaped() -> None:
    """
    立体の格子は, 初めの軸をチャンネルと読むので, 行でなく値の方に軸を足す
    """
    message, example = told("8, 6, 6, 6", "格子 1 x 6 x 6 x 6 -> 1")
    assert example == ""
    assert "「reshape(値, -1, 1, 6, 6, 6)」のように" in message
    assert read_compose(
        VALUE.format("8, 6, 6, 6", "格子 1 x 6 x 6 x 6 -> 1"),
        TERM.replace("値", "reshape(値, -1, 1, 6, 6, 6)")
    ).faults == []


@pytest.mark.parametrize(("size", "model"), [
    # 縦と横, 長さ, 点の数は, 違っていても使えることがある
    ("64, 3, 32, 32", "画像 3 x 28 x 28 -> 10"),
    ("64, 32, 32", "画像 28 x 28 -> 10"),
    ("64, 100", "波形 128 -> 4"),
    ("8, 50, 3", "点の集まり 100 x 3 -> 1"),
    # 件数の軸の無い 1 件だけの値
    ("3, 28, 28", "画像 3 x 28 x 28 -> 10"),
    ("28, 28", "画像 28 x 28 -> 10"),
    ("1, 128", "波形 1 x 128 -> 4"),
    # ほかの軸も並べた値は, どこまでが 1 件かを決められない
    ("8, 5, 3, 28, 28", "画像 3 x 28 x 28 -> 10"),
    ("8, 5, 100, 3", "点の集まり 100 x 3 -> 1"),
    ("8, 5, 4, 2", "4 x 2 -> 1")
])
def test_readable_or_unclear_values_are_silent(size: str, model: str) -> None:
    """
    受け取れるか, 受け取れるかが分からない値では止めない
    """
    assert told(size, model) == ("", "")


def test_complex_word_stays() -> None:
    """
    直した行にも「複素数」を残し, そのまま写せる
    """
    names = ("値 = complex(normal(4, 8, 8), normal(4, 8, 8))\nG: モデル 複素数 "
             "画像 {} -> 複素数 画像 {}")
    fault, = read_compose(names.format(*["1 x 8 x 8"] * 2), TERM).faults
    assert fault.example == (
        "G: モデル 複素数 画像 8 x 8 -> 複素数 画像 8 x 8"
    )
    assert read_compose(names.format(*["8 x 8"] * 2), TERM).faults == []


def test_current_data_only_warns() -> None:
    """
    入れた画像の形は変えられるので, 今の形とだけ合わない行は止めずに伝える. 形の
    決まっていないデータでは伝えない
    """
    names, terms = "G: モデル 画像 28 x 28 -> 1", "差: mean(G(image)^2)"
    reading = read_compose(names, terms, None, {"image": [1, 28, 28]})
    fault, = reading.unfit
    assert reading.faults == []
    assert fault.example == "G: モデル 画像 1 x 28 x 28 -> 1"
    reading = read_compose(names, terms, None, {"image": None})
    assert reading.faults == reading.unfit == []


def test_follower_is_compared_by_kind() -> None:
    """
    ほかのモデルの重みを追うモデルに渡す値も, 種類に合わせて比べる
    """
    names = ("値 = normal(64, 28, 28)\nG: モデル 画像 28 x 28 -> 8\nH: モデル G を "
             "0.01 で追う\n別 = normal(64, {}28, 28)")
    terms = "差: mean((G(値) - H(別))^2)"
    assert read_compose(names.format(""), terms).faults == []
    fault, = read_compose(names.format("1, "), terms).faults
    assert "渡している値 別 の 1 件の大きさは 1 x 28 x 28 なので、合いません。" in (
        fault.message
    )


# 3 つのチャンネルの波を, 9 回進める繰り返し
STEPS = "始めの波 = normal(64, 3, 128)\n波: 9 回, 始め 始めの波, 次 {}\nG: モデル {}"


@pytest.mark.parametrize(("after", "model", "value", "shape"), [
    # 繰り返しの外で渡す値は, 全ての回を並べた値から選んだもの
    ("0.9 * 波", "波形 1 x 128 -> 1", "波[-1][:, 0:1]", ""),
    ("0.9 * 波", "波形 128 -> 1", "波[-1][:, 0]", ""),
    ("0.9 * 波", "波形 1 x 128 -> 1", "波[-1]", "3 x 128"),
    # 次の値の式で渡す値は, 1 回分の値
    ("波 + 0.1 * G(波[:, 0:1])", "波形 1 x 128 -> 波形 3 x 128", "", ""),
    ("波 + 0.1 * G(波[:, 0:1])", "波形 3 x 128 -> 波形 3 x 128", "",
     "1 x 128"),
    ("波 + 0.1 * 直し\n直し = G(波[:, 0:1])", "波形 3 x 128 -> 波形 3 x 128", "",
     "1 x 128"),
    ("波 + 0.1 * G", "波形 波 1 x 128 -> 波形 3 x 128", "", "3 x 128")
])
def test_values_in_a_loop_are_measured_where_they_are_passed(
    after: str, model: str, value: str, shape: str
) -> None:
    """
    繰り返しの値を渡すモデルでは, 中で渡すか外で渡すかに合わせて大きさを決める
    """
    term = f"a: mean(G({value})^2)" if value else "a: mean(波[-1]^2)"
    faults = read_compose(STEPS.format(after, model), term).faults
    assert len(faults) == bool(shape)
    assert all(f"の 1 件の大きさは {shape} です" in fault.message
               for fault in faults)
