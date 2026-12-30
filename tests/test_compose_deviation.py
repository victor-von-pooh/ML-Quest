"""
式で組み立てる役割の, 潜在変数を作る散らばりと, gauss_kl に渡す散らばりが食い違う
式に, 書き出す前に確認を求めることを確認するテスト
"""

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Reading


def encoded(product: str, near: str, extra: str = "") -> Reading:
    """
    姿勢を 6 次元の潜在変数にして戻す課題を読む関数

    Parameters
    ----------
    product: str
        潜在変数の平均に足す式
    near: str
        標準正規分布に近づける式
    extra: str = ""
        途中の量の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    reading = read_compose(
        "E: モデル pose -> 12\nG: モデル 6 -> 30\n出 = E(pose)\n"
        f"mu = 出[:, :6]\nlogs = 出[:, 6:]\n{extra}z = mu + {product}",
        f"差: mse(G(z), pose) + 0 * sum(logs)\n近づける: 0.01 * {near}",
        data={"pose": [30]}
    )

    return reading


@pytest.mark.parametrize(("product", "extra", "before", "after"), [
    ("exp(logs) * noise(mu)", "", "exp(logs)", "exp(0.5 * logs)"),
    ("noise(mu) * exp(logs)", "", "exp(logs)", "exp(0.5 * logs)"),
    # 途中の量を通して書いた式
    ("sd * noise(mu)", "sd = exp(logs)\n", "sd", "exp(0.5 * logs)"),
    ("exp(logs) * 乱数", "乱数 = noise(mu)\n", "exp(logs)", "exp(0.5 * logs)"),
])
def test_other_spreads_are_noticed(
    product: str, extra: str, before: str, after: str
) -> None:
    """
    分散の log として計算する値を, 標準偏差の log として使うと, 止まらずに, 食い違
    う散らばりのまま学習が終わる. 潜在変数の側の直し方を伝える
    """
    reading = encoded(product, "gauss_kl(mu, logs)", extra)
    note, = reading.notes
    assert reading.faults == [] and (note.field, note.line) == ("terms", 2)
    assert "は、logs を分散の log として計算します。" in note.message
    assert f"{product} では、logs を標準偏差の log として" in note.message
    assert f"{before} を {after} と書くと、そろいます。" in note.message
    assert note.message.endswith("この計算のつもりなら、このままで構いません。")
    fixed = encoded(product.replace(before, after), "gauss_kl(mu, logs)",
                    extra if "乱数" in extra else "")
    assert fixed.faults == fixed.notes == []


@pytest.mark.parametrize("near", ["gauss_kl(mu, sd)", "gauss_kl(mu, log(sd))"])
def test_given_deviations_are_noticed(near: str) -> None:
    """
    標準偏差か, その log を gauss_kl に渡した式にも, 分散の log の書き方を伝える
    """
    extra = "sd = log(1 + exp(logs))\n"
    reading = encoded("sd * noise(mu)", near, extra)
    note, = reading.notes
    assert reading.faults == []
    assert "の 2 つ目には、分散の log を渡します。" in note.message
    assert "gauss_kl(mu, 2 * log(sd)) と書くと、そろいます。" in note.message
    fixed = encoded("sd * noise(mu)", "gauss_kl(mu, 2 * log(sd))", extra)
    assert fixed.faults == fixed.notes == []


@pytest.mark.parametrize(("product", "near"), [
    ("exp(0.5 * logs) * noise(mu)", "gauss_kl(mu, logs)"),
    ("exp(logs / 2) * noise(mu)", "gauss_kl(mu, logs)"),
    ("sqrt(exp(logs)) * noise(mu)", "gauss_kl(mu, logs)"),
    ("exp(logs) * noise(mu)", "gauss_kl(mu, 2 * logs)"),
    # 決まった散らばりの乱数と, 乱数でない値
    ("0.1 * noise(mu)", "gauss_kl(mu, logs)"),
    ("exp(logs) * mu", "gauss_kl(mu, logs)"),
    # 次元の数を掛けた, 合計の KL
    ("exp(0.5 * logs) * noise(mu)", "6 * gauss_kl(mu, logs)"),
])
def test_same_spreads_are_accepted(product: str, near: str) -> None:
    """
    同じ散らばりを使う式には, 書き方が違っても確認を求めない
    """
    reading = encoded(product, near)
    assert reading.faults == reading.notes == []


@pytest.mark.parametrize("name", ["gauss_kl(mu, logs)", "量"])
def test_sum_of_the_mean_is_told(name: str) -> None:
    """
    要素ごとの平均を, 次元の合計のつもりで書いた式には, 次元の数を掛ける書き方を伝
    える. dim を外すことだけを勧めると, 論文の重みの 1/6 の効きになる
    """
    product = "exp(0.5 * logs) * noise(mu)"
    extra = "" if name != "量" else "量 = gauss_kl(mu, logs)\n"
    fault, = encoded(product, f"mean(sum({name}, dim=1))", extra).faults
    assert fault.message.endswith(
        f"{name} は 1 つの数なので、dim は要りません。要素ごとの平均なので、その"
        f"軸の合計にするなら、6 * {name} と書きます。"
    )
    reading = encoded(product, f"sum({name})", extra)
    note, = reading.notes
    assert reading.faults == [] and (
        f"{name} は要素ごとの平均で、1 つの数なので、sum で囲んでも合計になりま"
        f"せん。1 件ごとに次元の合計を取るなら、6 * {name} と書きます。"
    ) in note.message

    # 平均のつもりなら, dim を外すだけでよい
    fault, = encoded(product, f"mean({name}, dim=1)", extra).faults
    assert fault.message.endswith("dim は要りません。")
