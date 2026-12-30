"""
測った結果から, 結論の答えと, 言い切れるかを決める

答えは問い方ごとに違う. 「使ってよいか」は 4 つの語のどれか, 「どれに
するか」は選んだものか「差が無い」になる. 言い切れるかは, 数の幅が線の
どちら側にあるかで決める. ただし, 誤差の平均のような割合でない項目は, 件が
MIN_METRIC_ROWS (まとまりがあればまとまりの数) より少ないと, 線とちょうど
同じ誤差でも届いたことになりやすい. 誤差は大きい側に偏り, 少ない件には
その大きな誤差が入らないことが多いため. そのときの「使ってよい」は条件付き
までにする. 割合は, 件が少ないほど幅を広く取る式で数えるので変えない.
学習の直後の判定 (verdict) は「その学習で何かを学べたか」を見るもので,
ここでは使わない
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Optional

from ml_quest.measurement import (
    LEFT_OUT_NAMES, Interval, common_pairs, difference, require_readable,
    require_same
)
from ml_quest.names import METRIC_NAMES
from ml_quest.verdict import MIN_METRIC_ROWS, VerdictLevel

# 線のどちら側か (reached: 届いた, missed: 届かない, unsure: 幅が線を
# またぐか, 幅が無い)
Side = Literal["reached", "missed", "unsure"]

# 「どれにするか」の答え (same: 差が無い, neither: どちらも守る線を守れて
# いない, unknown: まだ分からない)
ChoiceAnswer = Literal["first", "second", "same", "neither", "unknown"]

# 「使ってよいか」の答えの語 (色は判定と同じ 4 つ)
USABLE_NAMES: dict[str, str] = {
    "good": "使ってよい", "unclear": "条件付き", "bad": "使えない",
    "unknown": "まだ分からない",
}

# 答えの理由 (画面の文)
REACHED = "使ってよい線に届いています。"
MISSED = "使ってよい線に届いていません。"
GUARD_MISSED = "守る線 ({name}) を守れていません。"
SIMPLE_REACHED = "ただし、簡単なやり方でも同じ線に届きます。"
SIMPLE_NEAR = "ただし、簡単なやり方でも同じ線に届くかもしれません。"
SIMPLE_UNCHECKED = (
    "ただし、簡単なやり方でも届く線かは、確かめられていません。"
)
BEATS_CURRENT = "使ってよい線は決まっていませんが、今のやり方より良い結果です。"
LOSES_CURRENT = "今のやり方より悪い結果です。"
SIMPLE_BEATS_CURRENT = "ただし、簡単なやり方でも今のやり方より良くなります。"
SIMPLE_NEAR_CURRENT = (
    "ただし、簡単なやり方でも今のやり方より良くなるかもしれません。"
)
BEATS_SIMPLE = (
    "簡単なやり方より良い結果ですが、使ってよい線が決まっていません。"
)
LOSES_SIMPLE = "簡単なやり方より悪い結果です。"
BETTER = "同じ件で比べて、もう一方より良い結果です。"
SAME = "差があっても、気にしない範囲に収まります。"
IDENTICAL = "測った全ての件で、2 つの結果が同じ数です。"
OTHER_GUARD_MISSED = "もう一方は、守る線 ({name}) を守れていません。"

# 言い切るのに足りないもの (画面の文)
WIDE_LINE = (
    "90% 信頼区間が線をまたいでいます。測る件数を増やすと、はっきりします。"
)
WIDE_GUARD = (
    "守る線 ({name}) を守れているかを言い切れません。測る件数を増やすと、"
    "はっきりします。"
)
NO_GUARD = "守る線 ({name}) を確かめられません。{reason}"
WIDE_DIFFERENCE = (
    "比べる相手との差がはっきりしません。測る件数を増やすと、はっきりします。"
)
NO_LINE = "使ってよい線か、比べる相手の結果が必要です。"
SET_LINE = "使ってよい線を決めると、言い切れます。"
SET_MARGIN = "気にしない差の範囲を決めると、差が無いと言えることがあります。"

# 答えの限界 (画面の文)
LEFT_OUT = "{name}件が {count} {unit}あり、数に入れていません。"
NOT_CHECKED = (
    "学習に使った件が混ざっていないかを確かめられないので、実際より良い数に"
    "なっているかもしれません。"
)
UNKNOWN_LABELS = (
    "正解が学習のときに無い種類の件が {count} {unit}あり、外れとして数えて"
    "います。"
)
ONE_SIDED = "片方でしか測れなかった件が {count} {unit}あり、比べていません。"
RARE = "{count} {unit}では、まれな違いは見つからないことがあります。"
SIMPLE_UNSURE = "簡単なやり方でも足りるかは、はっきりしません。"
SIMPLE_ABSENT = "簡単なやり方とは比べていません。"
BEHIND_CURRENT = (
    "使ってよい線には届いていますが、数は今のやり方のほうが良いです。手間や"
    "時間を減らすためでなければ、線を見直してください。"
)
FEW_COUNTED = (
    "{place}数えた件が {count} {unit}と少ないので、90% 信頼区間は目安です。"
    "言い切るには {needed} {unit}以上必要です。"
)
FEW_COUNTED_GROUPS = (
    "{place}数えた件のまとまりが {count} 個と少ないので、90% 信頼区間は目安"
    "です。言い切るにはまとまりが {needed} 個以上必要です。"
)
FEW_GUARD = "守る線 ({name}) を"

# 環境で動かした結果の限界 (画面の文)
SIMULATED = (
    "シミュレータでの結果です。実際の現場でも同じ結果になるかは確かめて"
    "いません。"
)
TRAINED_ONCE = (
    "学習は 1 回ずつなので、学習し直しても同じ結果になるとは限りません。"
)
EXTENDED = (
    "1 度では決まらなかったので、{count} 回に増やして測り直しました。差が無い"
    "のに差があると出る割合は、1 度だけ測るときの 2 倍ほどになります。"
)
SAME_STARTS = (
    "同じ {count} 回の条件で {compared} 個の方策を比べてきたので、その条件に"
    "たまたま合う方策を選んでいるかもしれません。条件を変えて測り直すと確か"
    "められます。"
)
FEW_STARTS = (
    "始まりの状態が {starts} 通りしか無いので、ほかの状態から始めたときの"
    "結果は分かりません。"
)
NOT_REPEATED = (
    "同じ条件でも、動かすたびに結果が変わる環境です。測り直すと数は少し"
    "変わります。"
)
COPIED_LATE = (
    "環境は、学習が終わった後にコピーしたものです。学習の後に書き換えて"
    "いれば、学習したときの環境とは違います。"
)
ENVIRONMENT_CHANGED = (
    "環境が使う {names} が学習の後に変わっているので、学習したときの環境とは"
    "違う所があります。"
)


@dataclass(frozen=True)
class Usable:
    """
    「使ってよいか」の答え

    level は色, reasons は答えの理由, missing は言い切るのに足りないもの,
    limits は答えの限界
    """

    level: VerdictLevel
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)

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


@dataclass(frozen=True)
class Choice:
    """
    「どれにするか」の答え

    gap は主な項目の差 (1 つ目 - 2 つ目) と幅. reasons, missing, limits は
    Usable と同じ
    """

    answer: ChoiceAnswer
    gap: Interval
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)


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


def shown_name(metric: str) -> str:
    """
    指標の画面の名前を返す関数

    Parameters
    ----------
    metric: str
        指標の名前

    Returns
    ----------
    name: str
        名前の表の語. 表に無ければそのまま
    """
    name = METRIC_NAMES.get(metric, metric)

    return name


def guard_state(result: dict) -> tuple[Optional[str], list[str]]:
    """
    守る線を守れているかを調べる関数

    Parameters
    ----------
    result: dict
        測った結果

    Returns
    ----------
    state: tuple[Optional[str], list[str]]
        はっきり守れていない最初の指標の画面の名前 (無ければ None) と,
        守れているかを言い切るのに足りないもの
    """
    missing: list[str] = []
    for entry in result["metrics"][1:]:
        name = shown_name(entry["name"])
        side = side_of(entry["low"], entry["high"], entry["line"],
                       entry["better"])
        if side == "missed":
            return name, []
        if side == "unsure" and entry["reason"] is not None:
            missing.append(NO_GUARD.format(name=name,
                                           reason=entry["reason"]))
        elif side == "unsure":
            missing.append(WIDE_GUARD.format(name=name))

    return None, missing


def measured_limits(result: dict) -> list[str]:
    """
    数えなかった件と, 確かめられなかったことを, 答えの限界の文にする関数

    Parameters
    ----------
    result: dict
        測った結果

    Returns
    ----------
    limits: list[str]
        限界の文. 学習に使った件は, 外すのが正しいので入れない
    """
    limits = [
        LEFT_OUT.format(name=LEFT_OUT_NAMES[key], count=count,
                        unit=result["unit"])
        for key, count in result["left_out"].items()
        if key != "learned" and count > 0
    ]
    if result["learned_checked"] is False:
        limits.append(NOT_CHECKED)
    if result["unknown_labels"] > 0:
        limits.append(UNKNOWN_LABELS.format(count=result["unknown_labels"],
                                            unit=result["unit"]))

    return limits


def environment_limits(
    count: int, compared: int = 2, starts: Optional[int] = None,
    extended: bool = False, repeated: bool = True, copied_late: bool = False,
    changed: Sequence[str] = ()
) -> list[str]:
    """
    環境で方策を動かして測った結果に付ける, 答えの限界の文を作る関数

    Parameters
    ----------
    count: int
        1 つの方策を動かした回数
    compared: int = 2
        同じ条件で比べてきた方策の数 (前の問いで比べたものも含む)
    starts: Optional[int] = None
        始まりの状態が何通りあったか (分からなければ None)
    extended: bool = False
        1 度で決まらず, 回数を増やして測り直したか
    repeated: bool = True
        同じ条件でもう一度動かすと, 同じ動きになったか
    copied_late: bool = False
        環境を, 学習が終わった後にコピーしたか
    changed: Sequence[str] = ()
        環境が使うもののうち, 学習の後に変わったファイルやライブラリの名前

    Returns
    ----------
    limits: list[str]
        限界の文. 現場で確かめていないことと, 学習が 1 回ずつなことは, いつも
        入る
    """
    limits = [SIMULATED, TRAINED_ONCE]
    if extended:
        limits.append(EXTENDED.format(count=count))
    if compared > 2:
        limits.append(SAME_STARTS.format(count=count, compared=compared))
    if starts is not None and starts < count:
        limits.append(FEW_STARTS.format(starts=starts))
    if not repeated:
        limits.append(NOT_REPEATED)
    if copied_late:
        limits.append(COPIED_LATE)
    if changed:
        limits.append(ENVIRONMENT_CHANGED.format(names="、".join(changed)))

    return limits


def few_limits(
    counted: list[tuple[Optional[str], str, int, int]], unit: str
) -> list[str]:
    """
    件が少なく, 幅が目安にしかならないことを, 答えの限界の文にする関数

    Parameters
    ----------
    counted: list[tuple[Optional[str], str, int, int]]
        答えに使った項目ごとの, 守る線の画面の名前 (主な項目は None), 指標の
        種類 (METRIC_FORMS), 数えた件の数, まとまりの数 (まとまりが無ければ
        件の数). 主な項目が先
    unit: str
        数えた単位の名前

    Returns
    ----------
    limits: list[str]
        割合でない項目のうち, 最も少ないものの文 (同じ数なら主な項目. 守る線
        なら, どの項目かも書く). 足りていれば空
    """
    few = [(groups, count, name) for name, form, count, groups in counted
           if form != "rate" and groups < MIN_METRIC_ROWS]
    if not few:
        return []
    groups, count, name = min(few, key=lambda entry: entry[:2])
    text = FEW_COUNTED if groups == count else FEW_COUNTED_GROUPS
    place = "" if name is None else FEW_GUARD.format(name=name)
    limits = [text.format(place=place, count=groups, unit=unit,
                          needed=MIN_METRIC_ROWS)]

    return limits


def counted_guards(
    result: dict
) -> list[tuple[Optional[str], str, int, int]]:
    """
    守る線の項目を, few_limits に渡す形にする関数

    Parameters
    ----------
    result: dict
        測った結果

    Returns
    ----------
    counted: list[tuple[Optional[str], str, int, int]]
        守る線ごとの, 画面の名前, 指標の種類, 数えた件の数, まとまりの数
    """
    counted: list[tuple[Optional[str], str, int, int]] = [
        (shown_name(entry["name"]), entry["form"], entry["count"],
         entry["groups"]) for entry in result["metrics"][1:]
    ]

    return counted


def judge_usable(
    result: dict, line: Optional[float] = None,
    current: Optional[dict] = None, simple: Optional[dict] = None
) -> Usable:
    """
    「使ってよいか」に答える関数

    守る線, 使ってよい線, 今のやり方, 簡単なやり方の順に見る. 線が無ければ
    今のやり方を線の代わりにし, それも無ければ簡単なやり方と比べる. 割合で
    ない項目を数えた件が少なければ, 良くても条件付きまでにする.

    簡単なやり方の結果が無ければ, 線に届いても条件付きまでにする. 何も
    学べていないモデルでも届く緩い線かもしれないため. 今のやり方より良い
    ときは, 今していることより良いのは確かなので, 限界に書くだけにする.
    簡単なやり方の結果があるときは, その値が足りていれば条件付きまでにする.
    幅で決めると, 件が少なくて幅が広いほど良い答えになってしまうため

    Parameters
    ----------
    result: dict
        測った結果 (measured の値)
    line: Optional[float] = None
        使ってよい線
    current: Optional[dict] = None
        今のやり方を同じ評価で測った結果
    simple: Optional[dict] = None
        簡単なやり方 (いつも同じ答えを返すなど) を同じ評価で測った結果.
        測れなければ None

    Returns
    ----------
    answer: Usable
        答え

    Raises
    ----------
    ValueError
        結果の形を読めないか, 相手の結果の評価かデータが違う場合
    """
    # 比べる結果の確認と, 数えなかった件
    require_readable(result)
    for rival in (current, simple):
        if rival is not None:
            require_same(result, rival)
    limits = measured_limits(result)

    # 守る線を 1 つでもはっきり守れていなければ, 主な項目を見ない
    broken, unsure = guard_state(result)
    if broken is not None:
        return Usable("bad", [GUARD_MISSED.format(name=broken)], [], limits)

    # 主な項目. 使えないと分かっていれば, 守る線の不明は答えを変えない
    if line is not None:
        answer = judge_line(result, line, current, simple)
    elif current is not None:
        answer = judge_current(result, current, simple)
    else:
        answer = judge_simple(result, simple)
    level, missing = answer.level, list(answer.missing)
    if level != "bad" and unsure:
        level, missing = "unknown", missing + unsure
    limits += answer.limits

    # 件が少なければ, 使ってよいとは言い切らない. 今のやり方と比べたときは,
    # 両方で測れた件を数える
    if level == "good":
        main = result["metrics"][0]
        count, groups = main["count"], main["groups"]
        if line is None and current is not None:
            gap = difference(result, current, main["name"], main["form"])
            count, groups = gap.count, gap.groups
        few = few_limits([(None, main["form"], count, groups),
                          *counted_guards(result)], result["unit"])
        level, limits = "unclear" if few else level, limits + few
    answer = Usable(level, answer.reasons, missing, limits)

    return answer


def judge_line(
    result: dict, line: float, current: Optional[dict],
    simple: Optional[dict]
) -> Usable:
    """
    使ってよい線に届いたかで答える関数

    今のやり方のほうが良くても, 答えは変えずに限界に書く. 人が時間をかけて
    いることを任せる課題では, 数が今のやり方に届かなくても使う価値がある
    ため

    Parameters
    ----------
    result: dict
        測った結果
    line: float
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
    # 線のどちら側か
    main = result["metrics"][0]
    side = side_of(main["low"], main["high"], line, main["better"])
    if side == "missed":
        return Usable("bad", [MISSED])
    if side == "unsure":
        return Usable("unknown", [], [main["reason"] or WIDE_LINE])

    # 今のやり方のほうが, はっきり良いか
    limits = []
    if current is not None:
        gap = difference(result, current, main["name"], main["form"])
        if difference_side(gap, main["better"]) == "missed":
            limits.append(BEHIND_CURRENT)

    # 簡単なやり方も同じ線に届くか. 答えは値で決め, 幅では文だけを変える
    if simple is None:
        return Usable("unclear", [REACHED, SIMPLE_UNCHECKED], [], limits)
    rival = simple["metrics"][0]
    side = side_of(rival["low"], rival["high"], line, main["better"])
    value = rival["value"]
    if value is not None and side_of(value, value, line,
                                     main["better"]) == "reached":
        words = SIMPLE_REACHED if side == "reached" else SIMPLE_NEAR
        return Usable("unclear", [REACHED, words], [], limits)
    if side == "unsure":
        limits.append(SIMPLE_UNSURE)
    answer = Usable("good", [REACHED], [], limits)

    return answer


def judge_current(
    result: dict, current: dict, simple: Optional[dict]
) -> Usable:
    """
    線の代わりに, 今のやり方と比べて答える関数

    Parameters
    ----------
    result: dict
        測った結果
    current: dict
        今のやり方の結果
    simple: Optional[dict]
        簡単なやり方の結果

    Returns
    ----------
    answer: Usable
        答え
    """
    # 今のやり方との差
    main = result["metrics"][0]
    gap = difference(result, current, main["name"], main["form"])
    side = difference_side(gap, main["better"])
    if side == "missed":
        return Usable("bad", [LOSES_CURRENT])
    if side == "unsure":
        return Usable("unknown", [], [gap.reason or WIDE_DIFFERENCE])
    if simple is None:
        return Usable("good", [BEATS_CURRENT], [], [SIMPLE_ABSENT])

    # 簡単なやり方でも今のやり方より良くなるか. 答えは値で決め, 幅では文だけを
    # 変える
    gap = difference(simple, current, main["name"], main["form"])
    side = difference_side(gap, main["better"])
    if gap.value is not None and (
        gap.value < 0.0 if main["better"] == "lower" else gap.value > 0.0
    ):
        words = (SIMPLE_BEATS_CURRENT if side == "reached"
                 else SIMPLE_NEAR_CURRENT)
        return Usable("unclear", [BEATS_CURRENT, words])
    limits = [SIMPLE_UNSURE] if side == "unsure" else []
    answer = Usable("good", [BEATS_CURRENT], [], limits)

    return answer


def judge_simple(result: dict, simple: Optional[dict]) -> Usable:
    """
    線も今のやり方も無いときに, 簡単なやり方と比べて答える関数

    Parameters
    ----------
    result: dict
        測った結果
    simple: Optional[dict]
        簡単なやり方の結果

    Returns
    ----------
    answer: Usable
        答え. 良くても, 使ってよい線が無いので条件付きまで
    """
    if simple is None:
        return Usable("unknown", [], [NO_LINE])
    main = result["metrics"][0]
    gap = difference(result, simple, main["name"], main["form"])
    side = difference_side(gap, main["better"])
    if side == "missed":
        return Usable("bad", [LOSES_SIMPLE])
    if side == "unsure":
        return Usable("unknown", [], [gap.reason or WIDE_DIFFERENCE])
    answer = Usable("unclear", [BEATS_SIMPLE], [SET_LINE])

    return answer


def judge_choice(
    first: dict, second: dict, margin: Optional[float] = None
) -> Choice:
    """
    2 つの候補の「どれにするか」に答える関数

    守る線を守れていない候補は, 主な項目が良くても選ばない. 割合でない項目を
    数えた件が少ないときは, 答えを変えずに限界の文だけを足す. 差は同じ件
    どうしで取り, 2 つの誤差の偏りが打ち消し合うので, 本当は悪いほうを選ぶ
    ことは少ないため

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
    choice: Choice
        答え. same は, 差の幅が全て気にしない範囲に入るとき

    Raises
    ----------
    ValueError
        2 つの結果の形を読めないか, 評価かデータが違う場合
    """
    # 差と限界
    main = first["metrics"][0]
    gap = difference(first, second, main["name"], main["form"])
    limits = list(dict.fromkeys(
        measured_limits(first) + measured_limits(second)
    ))
    alone = common_pairs(first, second, main["name"])[2]
    if alone > 0:
        limits.append(ONE_SIDED.format(count=alone, unit=first["unit"]))

    # 守る線を守れていない候補を除く
    states = {"first": guard_state(first), "second": guard_state(second)}
    broken = [name for name, state in states.items() if state[0] is not None]
    if len(broken) == 2:
        reasons = list(dict.fromkeys(
            GUARD_MISSED.format(name=state[0]) for state in states.values()
        ))
        return Choice("neither", gap, reasons, [], limits)
    if broken:
        rest: ChoiceAnswer = "second" if broken[0] == "first" else "first"
        reason = OTHER_GUARD_MISSED.format(name=states[broken[0]][0])
        missing = list(states[rest][1])
        entry = (second if rest == "second" else first)["metrics"][0]
        if entry["value"] is None:
            missing.insert(0, entry["reason"])
        if not missing:
            limits += few_limits(
                counted_guards(second if rest == "second" else first),
                first["unit"]
            )
        return Choice("unknown" if missing else rest, gap, [reason], missing,
                      limits)

    # 気にしない範囲に収まれば, 向きがはっきりしていても差が無いとする
    side = difference_side(gap, main["better"])
    answer: ChoiceAnswer = "unknown"
    reasons, missing = [], []
    identical = gap.low == gap.high == 0.0
    if (margin is not None and gap.low is not None and gap.high is not None
            and -margin <= gap.low and gap.high <= margin):
        answer, reasons = "same", [IDENTICAL if identical else SAME]
        if identical:
            limits.append(RARE.format(count=gap.count, unit=first["unit"]))
    elif side != "unsure":
        answer = "first" if side == "reached" else "second"
        reasons = [BETTER]
    else:
        reasons = [IDENTICAL] if identical else []
        missing = [] if identical else [gap.reason or WIDE_DIFFERENCE]
        if margin is None:
            missing.append(SET_MARGIN)

    # 選ぶ候補 (差が無ければ両方) の守る線がはっきりしないうちは選ばない
    chosen = [answer] if answer in states else list(states)
    unsure = list(dict.fromkeys(
        text for name in chosen for text in states[name][1]
    ))
    if unsure:
        answer, missing = "unknown", missing + unsure
    if answer != "unknown":
        results = {"first": first, "second": second}
        limits += few_limits(
            [(None, main["form"], gap.count, gap.groups)]
            + [entry for name in chosen
               for entry in counted_guards(results[name])], first["unit"]
        )
    choice = Choice(answer, gap, reasons, missing, limits)

    return choice
