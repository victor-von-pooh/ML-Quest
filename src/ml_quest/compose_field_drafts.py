# 計算の時刻ごとの場 (流れや温度など) から, 次の時刻の場を予測する課題の, 役割「式で
# 組み立てる」の欄に入れる式の例
from typing import NamedTuple

# 例の名前
FIELD_KIND = "fields"


class Runs(NamedTuple):
    """
    計算ごとに時刻の順に並べた配列の, 式の例に入れる名前

    array は配列, run は計算の名前の列の, 式で使う名前
    """
    array: str
    run: str


def field_draft(runs: Runs) -> dict[str, str]:
    """
    次の時刻の場を予測する式の例を, 入れたデータの名前に合わせて作る関数

    Parameters
    ----------
    runs: Runs
        配列と計算の名前

    Returns
    ----------
    draft: dict[str, str]
        欄の名前 (compose_lines の FIELDS) から, 例
    """
    array, run = runs
    draft = {
        "names": f"""# 入れた配列に合わせてあります。F は、次の時刻までの変化を出す\
モデルです
次の場: {array} の次の行, {run} ごと
F: モデル {array} -> {array} と同じ
予測 = {array} + F({array})
先: 3 回, 始め {array}, 次 先 + F(先)""",
        "terms": "次の時刻: mse(予測, 次の場)",
        "measures": f"""次の時刻の相対誤差 (小さいほど良い): \
norm(予測 - 次の場) / norm(次の場)
変わらないと答えたときの誤差: norm({array} - 次の場) / norm(次の場)""",
        "uses": """次の時刻の場 (次の場 と並べる): 予測
3 つ先の場: 先[-1]"""
    }

    return draft
