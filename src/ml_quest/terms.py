"""
結論の文に使う行動の言い方を, 表と文で使う形にする

行動の言い方 (`action.terms.action`. 助詞から書く) から頭の助詞を除いた
動詞の部分と, それを否定にした行動しない言い方を作る. 学習・評価の段階
(ML-Dashboard) と推論の段階 (ML-Provide) が同じ言い方を出すように, 決まり
をここに 1 つだけ置く
"""

from typing import Optional

from ml_quest.questions import TERMS_PARTICLES

# 五段活用の語尾から「ない」の前の仮名 (「る」は一段か五段か決められない
# ので含めない)
GODAN = {
    "う": "わ", "く": "か", "ぐ": "が", "す": "さ", "つ": "た",
    "ぬ": "な", "ぶ": "ば", "む": "ま",
}

# 丁寧の形 (ます, です) は否定にしない
POLITE = ("ます", "です")


def verb_of(action: str) -> str:
    """
    行動の言い方から, 頭の助詞を除いた動詞の部分を返す関数

    Parameters
    ----------
    action: str
        行動の言い方 (助詞から書く. 例: に連絡する, に傘を持っていく)

    Returns
    ----------
    verb: str
        助詞を除いた部分 (例: 連絡する, 傘を持っていく). 前後の空白は除く.
        助詞が無いか, 除くと 1 文字しか残らない言い方 (とる) はそのまま
    """
    text = action.strip()
    head = text[:1] in TERMS_PARTICLES and len(text) > 2
    verb = text[1:] if head else text

    return verb


def is_sahen_base(char: str) -> bool:
    """
    「する」の前の 1 文字が, 漢字かカタカナ (サ変) かを返す関数

    Parameters
    ----------
    char: str
        1 文字

    Returns
    ----------
    found: bool
        漢字かカタカナ (長音の「ー」を含む) なら True
    """
    code = ord(char)
    kanji = 0x4E00 <= code <= 0x9FFF or char == "々"
    katakana = 0x30A0 <= code <= 0x30FF
    found = kanji or katakana

    return found


def negate(action: str) -> Optional[str]:
    """
    行動の言い方 (動詞の終止形) を, 行動しない言い方にする関数

    確実に作れるときだけ返す. 「る」で終わる動詞 (送る, 入れる, 見る) は
    一段か五段か決められないので None

    Parameters
    ----------
    action: str
        行動の言い方 (助詞を除いたもの. 例: 連絡する, 傘を持っていく)

    Returns
    ----------
    negative: Optional[str]
        行動しない言い方 (例: 連絡しない, 傘を持っていかない). 前後の空白は
        除く. 作れなければ None
    """
    text = action.strip()
    negative: Optional[str] = None
    if text.endswith(POLITE) or len(text) < 2:
        negative = None
    elif text.endswith("する"):
        # サ変は前が漢字かカタカナのときだけ (こする, さする は五段)
        if len(text) > 2 and is_sahen_base(text[-3]):
            negative = text[:-2] + "しない"
    elif text.endswith("来る"):
        negative = text[:-2] + "来ない"
    elif text.endswith(("てくる", "でくる")):
        negative = text[:-2] + "こない"
    elif text[-1] in GODAN:
        negative = text[:-1] + GODAN[text[-1]] + "ない"

    return negative
