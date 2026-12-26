"""
測った結果から, 結論の答えと, 言い切れるかを決める

答えは問い方ごとに違う. 「使ってよいか」は 4 つの語のどれか, 「どれに
するか」は選んだものか「差が無い」になる. 言い切れるかは, 数の幅が線の
どちら側にあるかで決める. 学習の直後の判定 (verdict) は「その学習で何かを
学べたか」を見るもので, ここでは使わない
"""

from dataclasses import dataclass, field
from typing import Literal, Optional

from ml_quest.measurement import Interval, difference, require_same
from ml_quest.verdict import VerdictLevel

# 線のどちら側か (reached: 届いた, missed: 届かない, unsure: 幅が線を
# またぐか, 幅が無い)
Side = Literal["reached", "missed", "unsure"]

# 「使ってよいか」の答えの語 (色は判定と同じ 4 つ)
USABLE_NAMES: dict[str, str] = {
    "good": "使ってよい", "unclear": "条件付き", "bad": "使えない",
    "unknown": "まだ分からない",
}

# 答えの理由 (画面の文)
REACHED = "使ってよい線に届いています。"
MISSED = "使ってよい線に届いていません。"
GUARD_MISSED = "守る線を越えています。"
SIMPLE_REACHED = "ただし、簡単なやり方でも同じ線に届きます。"
BEATS_CURRENT = "使ってよい線は決まっていませんが、今のやり方より良い結果です。"
LOSES_CURRENT = "今のやり方より悪い結果です。"
BEATS_SIMPLE = (
    "簡単なやり方より良い結果ですが、使ってよい線が決まっていません。"
)
LOSES_SIMPLE = "簡単なやり方より悪い結果です。"

# 言い切るのに足りないもの (画面の文)
WIDE_LINE = "数の幅が線をまたいでいます。測る件を増やすと、はっきりします。"
WIDE_GUARD = (
    "守る線を越えていないと言い切れません。測る件を増やすと、はっきりします。"
)
WIDE_DIFFERENCE = (
    "比べる相手との差がはっきりしません。測る件を増やすと、はっきりします。"
)
NO_LINE = "使ってよい線か、比べる相手の結果が必要です。"
SET_LINE = "使ってよい線を決めると、言い切れます。"


@dataclass(frozen=True)
class Usable:
    """
    「使ってよいか」の答え

    level は色, reasons は答えの理由, missing は言い切るのに足りないもの
    """

    level: VerdictLevel
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def label(self) -> str:
        """
        答えを画面に出す語にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        label: str
            USABLE_NAMES の語
        """
        label = USABLE_NAMES[self.level]

        return label


def side_of(
    low: Optional[float], high: Optional[float], line: float, better: str
) -> Side:
    """
    幅が線のどちら側にあるかを返す関数

    Parameters
    ----------
    low: Optional[float]
        幅の下の端
    high: Optional[float]
        幅の上の端
    line: float
        線
    better: str
        指標の向き (lower か higher)

    Returns
    ----------
    side: Side
        幅が全て良い側なら reached (線と同じ値は届いたとする), 全て悪い側
        なら missed, ほかは unsure
    """
    if low is None or high is None:
        return "unsure"
    if better == "higher":
        low, high, line = -high, -low, -line
    side: Side = "unsure"
    if high <= line:
        side = "reached"
    elif low > line:
        side = "missed"

    return side


def difference_side(gap: Interval, better: str) -> Side:
    """
    差が良い側か悪い側かを返す関数

    Parameters
    ----------
    gap: Interval
        差 (測ったもの - 相手)
    better: str
        指標の向き (lower か higher)

    Returns
    ----------
    side: Side
        はっきり良ければ reached, はっきり悪ければ missed, ほかは unsure
    """
    # 幅の端が 0 に触れているだけなら, 差があるとは言わない
    if gap.low is None or gap.high is None or gap.low <= 0 <= gap.high:
        return "unsure"
    side = side_of(gap.low, gap.high, 0.0, better)

    return side


def judge_usable(
    result: dict, line: Optional[float] = None,
    current: Optional[dict] = None, simple: Optional[dict] = None
) -> Usable:
    """
    「使ってよいか」に答える関数

    守る線, 使ってよい線, 今のやり方, 簡単なやり方の順に見る. 線が無ければ
    今のやり方を線の代わりにし, それも無ければ簡単なやり方と比べる

    Parameters
    ----------
    result: dict
        測った結果 (measured の値)
    line: Optional[float] = None
        使ってよい線
    current: Optional[dict] = None
        今のやり方を同じ評価で測った結果
    simple: Optional[dict] = None
        簡単なやり方 (いつも同じ答えを返すなど) を同じ評価で測った結果

    Returns
    ----------
    answer: Usable
        答え

    Raises
    ----------
    ValueError
        相手の結果の評価が違う場合
    """
    # 守る線を 1 つでもはっきり越えていれば, 主な項目を見ない
    main = result["metrics"][0]
    guards = [
        side_of(entry["low"], entry["high"], entry["line"], entry["better"])
        for entry in result["metrics"][1:]
    ]
    if "missed" in guards:
        return Usable("bad", [GUARD_MISSED])

    # 主な項目
    answer = judge_main(result, line, current, simple)
    if answer.level in ("good", "unclear") and "unsure" in guards:
        answer = Usable("unknown", answer.reasons, [WIDE_GUARD])
    if main["reason"] is not None and answer.level == "unknown":
        answer = Usable("unknown", answer.reasons, [main["reason"]])

    return answer


def judge_main(
    result: dict, line: Optional[float], current: Optional[dict],
    simple: Optional[dict]
) -> Usable:
    """
    主な項目だけで「使ってよいか」に答える関数

    Parameters
    ----------
    result: dict
        測った結果
    line: Optional[float]
        使ってよい線
    current: Optional[dict]
        今のやり方の結果
    simple: Optional[dict]
        簡単なやり方の結果

    Returns
    ----------
    answer: Usable
        答え
    """
    # 線があるとき
    main = result["metrics"][0]
    name, better = main["name"], main["better"]
    if line is not None:
        side = side_of(main["low"], main["high"], line, better)
        if side == "missed":
            return Usable("bad", [MISSED])
        if side == "unsure":
            return Usable("unknown", [], [WIDE_LINE])
        if simple is not None:
            # 簡単なやり方も同じ線に届くか
            require_same(result, simple)
            rival = simple["metrics"][0]
            if side_of(rival["low"], rival["high"], line,
                       better) == "reached":
                return Usable("unclear", [REACHED, SIMPLE_REACHED])
        return Usable("good", [REACHED])

    # 線が無いときは, 今のやり方, 簡単なやり方の順
    rivals = (
        (current, "good", BEATS_CURRENT, LOSES_CURRENT, []),
        (simple, "unclear", BEATS_SIMPLE, LOSES_SIMPLE, [SET_LINE]),
    )
    for rival, level, wins, loses, missing in rivals:
        if rival is None:
            continue
        gap = difference(result, rival, name)
        side = difference_side(gap, better)
        if side == "reached":
            return Usable(level, [wins], missing)
        if side == "missed":
            return Usable("bad", [loses])
        return Usable("unknown", [], [gap.reason or WIDE_DIFFERENCE])
    answer = Usable("unknown", [], [NO_LINE])

    return answer


def judge_choice(
    first: dict, second: dict, margin: Optional[float] = None
) -> Literal["first", "second", "same", "unknown"]:
    """
    2 つの候補の「どれにするか」に答える関数

    Parameters
    ----------
    first: dict
        1 つ目の候補を測った結果
    second: dict
        2 つ目の候補を同じ評価で測った結果
    margin: Optional[float] = None
        気にしない差の範囲 (0 以上). 無ければ「差が無い」とは言わない

    Returns
    ----------
    answer: Literal["first", "second", "same", "unknown"]
        良いほう. same は差の幅が全て気にしない範囲に入るとき, unknown は
        どちらとも言えないとき

    Raises
    ----------
    ValueError
        2 つの結果の評価が違う場合
    """
    # 気にしない範囲に収まれば, 向きがはっきりしていても差が無いとする
    main = first["metrics"][0]
    gap = difference(first, second, main["name"])
    if (margin is not None and gap.low is not None and gap.high is not None
            and -margin <= gap.low and gap.high <= margin):
        return "same"
    side = difference_side(gap, main["better"])
    names: dict[str, Literal["first", "second", "unknown"]] = {
        "reached": "first", "missed": "second", "unsure": "unknown",
    }
    answer = names[side]

    return answer
