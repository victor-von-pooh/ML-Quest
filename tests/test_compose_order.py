"""
役割「式で組み立てる」で, 順番に意味のある並びを, 順番の無い数の並びとして読むモデ
ルに渡しているときに, 波形として読む書き方を伝える文のテスト
"""

import pytest

from ml_quest.compose import read_compose

# 位置ごとの値と, それを端から足した値
WAVE = (
    "量 = sum(normal(64, 4, 1) * exp(-((reshape(arange(128), 1, 1, 128) - 128 "
    "* uniform(64, 4, 1)) / 6)^2), dim=1)\n答え = cumsum(量, dim=1) / 10"
)
PLAIN = "128 -> 128"
WAVED = "波形 128 -> 波形 128"

# 繰り返しで, 隣との差を軸 {} に沿ってならす式
HEAT = ("見る = normal(64, 128)\n場: 20 回, 始め 見る, 次 場 + 0.2 * (roll(場, 1, "
        "dim={0}) + roll(場, -1, dim={0}) - 2 * 場)\n答え = 場[-1]")


def noted(names: str, model: str, value: str) -> list[str]:
    """
    式で使うものとモデルの行から, 波形の書き方を伝える文の, 直した行を返す関数

    Parameters
    ----------
    names: str
        モデルの行より前の行
    model: str
        「G: モデル」の後
    value: str
        モデルに渡す値

    Returns
    ----------
    examples: list[str]
        直した行の「G: モデル」の後 (伝えなければ空)
    """
    reading = read_compose(f"{names}\nG: モデル {model}",
                           f"合わせる: mean(abs(G({value}) - 答え)^2)")
    assert reading.faults == []
    examples = [note.example.removeprefix("G: モデル ")
                for note in reading.notes if "順番の無い" in note.message]

    return examples


@pytest.mark.parametrize(("names", "model", "value", "fixed"), [
    (WAVE, PLAIN, "量", WAVED),
    # 渡す値の名前と, 幅などの書き足しは残す
    (WAVE, "量 -> 答え と同じ, 幅 64, 深さ 3", "量",
     "波形 量 128 -> 波形 128, 幅 64, 深さ 3"),
    # ノイズを足した記録と, 所々が欠けた記録
    (f"{WAVE}\n記録 = 量 + 0.1 * normal(64, 128)", PLAIN, "記録", WAVED),
    (f"{WAVE}\n記録 = 量 * (uniform(64, 128) > 0.3)", PLAIN, "記録", WAVED),
    (f"{WAVE}\n記録 = where(uniform(64, 128) > 0.3, 量, 0)", PLAIN, "記録",
     WAVED),
    # 範囲で選んだ値
    (f"{WAVE}\n長い = cumsum(normal(64, 200), dim=1)", PLAIN, "長い[:, :128]",
     WAVED),
    (f"{WAVE}\n波 = fft(量)", "複素数 128 -> 複素数 128", "波",
     "複素数 波形 128 -> 複素数 波形 128"),
    (HEAT.format(1), PLAIN, "答え", WAVED),
    ("答え = blur(normal(64, 128), 3, dim=1)", PLAIN, "答え", WAVED)
])
def test_ordered_values_are_told(
    names: str, model: str, value: str, fixed: str
) -> None:
    """
    位置や時刻から作った値か, 隣の値を使って作った値なら伝え, 直した行を写すと,
    伝えなくなる
    """
    assert noted(names, model, value) == [fixed]
    assert noted(names, fixed, value) == []


@pytest.mark.parametrize(("names", "model", "value"), [
    # 番号ごとに関わりの無い値と, それを表と掛けた値, 番号ごとに重みを掛けた値
    ("見る = normal(64, 128)\n答え = tanh(見る)", PLAIN, "見る"),
    ("表 = sin(37 * reshape(arange(128), 128, 1) + reshape(arange(128), 1, "
     "128))\n見る = normal(64, 128)\n答え = 見る @ 表", PLAIN, "答え"),
    ("見る = normal(64, 128) / (1 + arange(128))\n答え = 見る", PLAIN, "見る"),
    # 並べ替えた値
    (f"{WAVE}\n並び = argsort(sin(1000 * arange(128)))\n記録 = 量[:, 並び]",
     PLAIN, "記録"),
    # 件の向きにならした値
    (HEAT.format(0), PLAIN, "答え"),
    # 種類を書いた行, 出すものの長さが違う行, 短い並び
    (WAVE, "数の並び 128 -> 128", "量"),
    (WAVE.replace("128", "32"), "32 -> 32", "量"),
    (f"{WAVE}[:, :1]".replace("cumsum(量, dim=1) / 10", "cumsum(量, dim=1)"),
     "128 -> 1", "量"),
    # 比べる相手の順番が分からない行
    (f"{WAVE.partition(chr(10))[0]}\n答え = 量 @ normal(128, 128)",
     "量 -> 答え と同じ", "量")
])
def test_unordered_values_are_silent(
    names: str, model: str, value: str
) -> None:
    """
    順番が式から分からない値と, 波形で比べていない形では伝えない
    """
    assert noted(names, model, value) == []


def test_note_tells_the_cost_and_how_to_keep() -> None:
    """
    学習の時間が長くなることと, 今のまま使う書き方も伝える
    """
    note, = read_compose(f"{WAVE}\nG: モデル {PLAIN}",
                         "合わせる: mse(G(量), 答え)").notes
    assert "渡している値 量 は、順番に意味のある並びに見えます。" in note.message
    assert "学習の時間は 3 倍から 11 倍になりました。" in note.message
    assert "「数の並び 128」と書くと、この確認は出ません。" in note.message
