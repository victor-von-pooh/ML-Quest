"""
式を組み立てて学習した実験 (ML-Found の compose) の結果を伝える文

実験が残す 2 つの表 (evaluations/terms.json の式ごとの値と,
evaluations/measures.json の測る値) を読み, 比べる相手より良くなったかと, 条件を
守れたかを文にする. 正解の無い課題もあり, 値が悪くても作ったものを使えることが
あるので, 良し悪しは決めない. 悪くなった値と, 守れていない条件があるかだけを
呼ぶ側 (ml_quest.verdict) に返す

ファイルは読まない. 評価の表は ml_quest.verdict の EvaluationLike の形で受け取る
"""

import math
from typing import Any, NamedTuple, Optional

# 式ごとの値の表と, 測る値の表の名前
TERMS_EVALUATION = "terms"
MEASURES_EVALUATION = "measures"
COMPOSED_EVALUATIONS = (TERMS_EVALUATION, MEASURES_EVALUATION)

# 式ごとの値の表の列 (これがそろわない表は, 同じ名前の別の表とみなす)
TERM_COLUMNS = ("name", "formula", "kind", "value", "value_baseline", "worst")

# 式ごとの値の表の kind の値 (満たす式は条件)
AIM_KIND = "小さくする"
CONDITION_KIND = "満たす"

# 測る値の表の, 比べる相手の値と既知の最良の値の列の名前の終わり
BASELINE_SUFFIX = "_baseline"
KNOWN_SUFFIX = "_known"

# モデルを学習する課題の比べる相手の名前 (ML-Found が書く文と同じ). ほかの名前
# は, 求める値だけの課題の, 無作為に試した中で最も良い解
BEFORE = "学習する前の状態"

# 同じとみなす差の割合と, 届いたとみなす既知の最良の値との差の割合. 計算の丸め
# で「150 は 150 より悪い」と伝えないため
SAME_SHARE = 0.001
REACHED_SHARE = 0.01

# 守れているとみなす破った量 (単精度の計算の丸めの分)
ROUNDING = 1e-6

# モデルを学習する課題で, 守れているとみなす破った量 (2 乗の平均) の, 学習する前
# に全ての条件を破っていた量に対する割合 (1 / MET_PART). モデルの出力は方程式や
# 端の条件をちょうどには満たさないので, 減ったかで分ける. 条件ごとの学習する前
# の値と比べないのは, 右辺が 0 の方程式は, 学習する前のほぼ平らな出力でも満た
# しているため
MET_PART = 100

# 文に並べる名前と, 守れていない条件の数の上限
MAX_SHOWN = 3

# 値の比べた結果
LOST, WORSE, SAME, BETTER, REACHED, ALONE = (
    "lost", "worse", "same", "better", "reached", "alone"
)

LOST_TITLE = "計算できなかった値があります"
HELD_TITLE = "条件を守れています"
LOST_NEXT = "学習率を下げるか、式を確認してください。"
WORSE_NEXT = (
    "値が悪くても使えることはあるので、結果の中身も見て決めてください。"
)
TRADE_NEXT = "どの式を優先するかは、式の重みで変えられます。"


class Reading(NamedTuple):
    # caution は悪くなった値か守れていない条件があるか, split は使った分割
    caution: bool
    title: str
    text: str
    split: Optional[str]


class Told(NamedTuple):
    # 1 つの値か条件について, 比べた結果と伝える文
    kind: str
    text: str


class Breach(NamedTuple):
    # 条件を破った量. value と base は学習した後と比べる相手の 2 乗の平均,
    # worst は最も大きい所
    name: str
    value: float
    base: float
    worst: float


def composed_reading(evaluations: dict[str, Any]) -> Optional[Reading]:
    """
    式を組み立てて学習した実験の結果を伝える文を作る関数

    Parameters
    ----------
    evaluations: dict[str, Any]
        評価の名前から評価 (EvaluationLike)

    Returns
    ----------
    reading: Optional[Reading]
        見出しと文. 式ごとの値の表が無ければ None
    """
    terms = evaluations.get(TERMS_EVALUATION)
    if terms is None or not is_terms(terms):
        return None
    rival = getattr(terms, "baseline", None) or "比べる相手"

    # 測る値があればそれだけを比べ, 無ければ小さくする式の値を比べる
    measured = measure_lines(evaluations.get(MEASURES_EVALUATION), rival)
    aims = measured or [
        value_line(row["name"], finite_of(row, "value"),
                   finite_of(row, "value_baseline"), None, False, rival)
        for row in terms.rows if row["kind"] == AIM_KIND
    ]
    kinds = {line.kind for line in aims}
    broken, kept = condition_lines(terms.rows, rival)
    lost = LOST in kinds or any(line.kind == LOST for line in broken)

    # 悪い値を注意としない 3 つの場合. 条件を守って既知の最良の値に届いていれば,
    # ほかの測る値は最良の解での値. 比べる相手だけが条件を破っていれば, 値の良
    # さは条件を破った分. 小さくする式どうしは, 片方を下げると片方が上がること
    # がある
    solved = rival != BEFORE and REACHED in kinds and not broken
    unfair = [] if broken else rival_breaks(terms.rows, rival)
    traded = not measured and {WORSE, BETTER} <= kinds
    worse = WORSE in kinds and not (solved or unfair or traded)
    title = title_of(kinds, lost, worse, bool(broken), rival)

    # 注意する所から先に並べる
    order = (LOST, WORSE, REACHED, BETTER, SAME, ALONE)
    if not worse:
        order = (LOST, REACHED, BETTER, WORSE, SAME, ALONE)
    values = [line.text for kind in order for line in aims
              if line.kind == kind]
    unmet = shown_conditions(broken)
    head = [*unmet, *values] if broken and not worse else [*values, *unmet]
    after = []
    if lost:
        after = [LOST_NEXT]
    elif worse:
        after = [WORSE_NEXT]
    elif WORSE in kinds and unfair:
        after = [f"{rival}は条件{listed(unfair)}を守れていないので、値だけで"
                 "は比べられません。"]
    elif traded:
        after = [TRADE_NEXT]
    reading = Reading(
        caution=lost or worse or bool(broken), title=title,
        text="".join([*head, *kept, *after]), split=terms.split
    )

    return reading


def is_terms(evaluation: Any) -> bool:
    """
    式ごとの値の表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike)

    Returns
    ----------
    shaped: bool
        列がそろい, 全ての行が名前と分かる種類を持てば True
    """
    rows = evaluation.rows
    shaped = (
        evaluation.kind == "table" and isinstance(rows, list)
        and 0 < len(rows) == evaluation.total_rows
        and all(
            isinstance(row, dict) and set(TERM_COLUMNS) <= set(row)
            and isinstance(row["name"], str)
            and row["kind"] in (AIM_KIND, CONDITION_KIND) for row in rows
        )
    )

    return shaped


def finite_of(row: dict[str, Any], column: str) -> Optional[float]:
    """
    評価の行から有限の数 (負も含む) を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    number: Optional[float]
        有限の数. 他 (真偽値, nan, 無限大, 無い) は None
    """
    value = row.get(column)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None

    return number


def measure_lines(evaluation: Any, rival: str) -> list[Told]:
    """
    測る値の表の値を, 1 つずつ比べる関数

    Parameters
    ----------
    evaluation: Any
        測る値の表 (無ければ None)
    rival: str
        比べる相手の名前

    Returns
    ----------
    lines: list[Told]
        比べた結果 (測る値の表が無いか, 形が違えば空)
    """
    if evaluation is None or evaluation.kind != "table" or not (
        isinstance(evaluation.rows, list) and len(evaluation.rows) == 1
        and isinstance(evaluation.rows[0], dict)
    ):
        return []
    row = evaluation.rows[0]
    better = getattr(evaluation, "better", None) or {}

    # 測る値の名前は使う人が決めるので, 比べる相手の値の列があるもの
    lines = [
        value_line(
            name, finite_of(row, name),
            finite_of(row, f"{name}{BASELINE_SUFFIX}"),
            finite_of(row, f"{name}{KNOWN_SUFFIX}"),
            better.get(name) == "higher", rival
        ) for name in row if f"{name}{BASELINE_SUFFIX}" in row
    ]

    return lines


def value_line(
    name: str, value: Optional[float], base: Optional[float],
    known: Optional[float], higher: bool, rival: str
) -> Told:
    """
    1 つの値を, 比べる相手の値と既知の最良の値に照らす関数

    Parameters
    ----------
    name: str
        値の名前
    value: Optional[float]
        学習した後の値 (数でなければ None)
    base: Optional[float]
        比べる相手の値
    known: Optional[float]
        既知の最良の値 (無ければ None)
    higher: bool
        大きいほど良ければ True
    rival: str
        比べる相手の名前

    Returns
    ----------
    line: Told
        比べた結果と文
    """
    if value is None:
        return Told(LOST, f"「{name}」は数になりませんでした (nan か無限大)。")
    head = f"「{name}」は {amount(value)} で、"
    if known is not None:
        gap = (value - known) if higher else (known - value)
        margin = REACHED_SHARE * abs(known or base or 0.0)
        if gap > margin:
            return Told(REACHED, f"{head}既知の最良の値 ({amount(known)}) より"
                                 "良い値です。")
        if gap >= -margin:
            return Told(REACHED, f"{head}既知の最良の値 ({amount(known)}) に届"
                                 "きました。")
    if base is None:
        return Told(ALONE, f"「{name}」は {amount(value)} です。{rival}では計算"
                           "できなかったので、比べていません。")

    # 比べる相手との差
    gain = (value - base) if higher else (base - value)
    if abs(gain) <= SAME_SHARE * max(abs(value), abs(base)):
        kind, side = SAME, "とほぼ同じ値です。"
    elif gain > 0:
        kind, side = BETTER, "より良い値です。"
    else:
        side = "大きい" if higher else "小さい"
        kind = WORSE
        side = f"より悪い値です ({side}ほど良い値として比べました)。"
    rest = "" if known is None else (
        f"既知の最良の値 ({amount(known)}) には届いていません。"
    )
    line = Told(kind, f"{head}{rival} ({amount(base)}) {side}{rest}")

    return line


def condition_lines(
    rows: list[dict[str, Any]], rival: str
) -> tuple[list[Told], list[str]]:
    """
    満たす式を, 守れていないものと守れているものに分ける関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行
    rival: str
        比べる相手の名前

    Returns
    ----------
    broken: list[Told]
        守れていない条件の文
    kept: list[str]
        ほかの条件をまとめた文 (無ければ空)
    """
    broken, breaches = [], []
    for row in rows:
        if row["kind"] != CONDITION_KIND:
            continue
        value, worst = finite_of(row, "value"), finite_of(row, "worst")
        if value is None or worst is None:
            broken.append(Told(LOST, f"条件「{row['name']}」を破った量は、数に"
                                     "なりませんでした (nan か無限大)。"))
            continue
        breaches.append(Breach(
            row["name"], value, finite_of(row, "value_baseline") or 0.0, worst
        ))
    exact = [breach.name for breach in breaches if breach.worst <= ROUNDING]
    if rival == BEFORE and len(exact) < len(breaches):
        told, kept = learned_conditions(breaches, rival)
        broken += told
    else:
        broken += [
            Told(WORSE, broken_text(breach)) for breach in breaches
            if breach.worst > ROUNDING
        ]
        kept = [f"条件{listed(exact)}は守れています。"] if exact else []

    return broken, kept


def rival_breaks(rows: list[dict[str, Any]], rival: str) -> list[str]:
    """
    比べる相手の解が破っている条件の名前を返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行
    rival: str
        比べる相手の名前

    Returns
    ----------
    names: list[str]
        条件の名前 (モデルを学習する課題では, 学習する前の状態は条件を破って
        いるのが普通なので空)
    """
    names = [] if rival == BEFORE else [
        row["name"] for row in rows if row["kind"] == CONDITION_KIND
        and (finite_of(row, "value_baseline") or 0.0) > ROUNDING ** 2
    ]

    return names


def broken_text(breach: Breach) -> str:
    """
    条件を破った量の文を返す関数

    Parameters
    ----------
    breach: Breach
        条件を破った量

    Returns
    ----------
    text: str
        最も大きく破った量の文
    """
    text = (f"条件「{breach.name}」を、最も大きい所で {amount(breach.worst)} 破"
            "っています。")

    return text


def learned_conditions(
    breaches: list[Breach], rival: str
) -> tuple[list[Told], list[str]]:
    """
    モデルを学習する課題の条件を, 学習で破った量が減ったかで分ける関数

    Parameters
    ----------
    breaches: list[Breach]
        条件を破った量
    rival: str
        比べる相手の名前 (学習する前の状態)

    Returns
    ----------
    broken: list[Told]
        守れていない条件の文
    kept: list[str]
        ほかの条件をまとめた文
    """
    before = sum(breach.base for breach in breaches)
    after = sum(breach.value for breach in breaches)
    if after * MET_PART <= before:
        most = max(breaches, key=lambda breach: breach.worst)
        names = listed([breach.name for breach in breaches])
        total = "合わせて " if len(breaches) > 1 else ""
        kept = [
            f"条件{names}を破った量の 2 乗の平均は、{total}{amount(after)} で、"
            f"{rival} ({amount(before)}) の {MET_PART} 分の 1 以下です。最も大き"
            f"く破った所は「{most.name}」の {amount(most.worst)} です。"
        ]
        return [], kept

    # 1 つずつでは割合に収まる条件しか無ければ, 最も大きいもの
    left = [breach for breach in breaches if breach.value * MET_PART > before]
    left = left or [max(breaches, key=lambda breach: breach.value)]
    broken = []
    for breach in left:
        side = "より増えました" if breach.value > breach.base else (
            f"の {MET_PART} 分の 1 までは減っていません"
        )
        broken.append(Told(
            WORSE, f"{broken_text(breach)}破った量の 2 乗の平均は "
            f"{amount(breach.value)} で、{rival} ({amount(breach.base)}) "
            f"{side}。"
        ))
    rest = [breach for breach in breaches if breach not in left]
    most = max(rest, key=lambda breach: breach.worst, default=None)
    kept = [] if most is None else [
        f"ほかの条件で最も大きく破った所は「{most.name}」の "
        f"{amount(most.worst)} です。"
    ]

    return broken, kept


def shown_conditions(broken: list[Told]) -> list[str]:
    """
    守れていない条件の文を, 上限の数まで並べる関数

    Parameters
    ----------
    broken: list[Told]
        守れていない条件の文

    Returns
    ----------
    texts: list[str]
        並べる文 (残りは数だけ)
    """
    texts = [line.text for line in broken[:MAX_SHOWN]]
    if len(broken) > MAX_SHOWN:
        texts.append(
            f"守れていない条件は、ほかに {len(broken) - MAX_SHOWN} つあります。"
        )

    return texts


def title_of(
    kinds: set[str], lost: bool, worse: bool, broken: bool, rival: str
) -> str:
    """
    結果の見出しを決める関数

    Parameters
    ----------
    kinds: set[str]
        値の比べた結果
    lost: bool
        数にならなかった値があるか
    worse: bool
        注意する悪い値があるか
    broken: bool
        守れていない条件があるか
    rival: str
        比べる相手の名前

    Returns
    ----------
    title: str
        見出し
    """
    against = "学習の前" if rival == BEFORE else "比べる相手"
    if lost:
        title = LOST_TITLE
    elif worse and broken:
        title = f"{against}より悪い値と、守れていない条件があります"
    elif worse:
        title = f"{against}より悪い値があります"
    elif broken:
        title = "守れていない条件があります"
    elif REACHED in kinds:
        title = "既知の最良の値に届きました"
    elif {WORSE, BETTER} <= kinds:
        title = f"{against}より良い値と悪い値があります"
    elif WORSE in kinds:
        title = HELD_TITLE
    elif BETTER in kinds:
        title = f"{against}より良い値になりました"
    elif SAME in kinds:
        title = f"{against}とほぼ同じ値です"
    elif ALONE in kinds:
        title = f"{against}とは比べていません"
    else:
        title = HELD_TITLE

    return title


def listed(names: list[str]) -> str:
    """
    名前をかぎ括弧で並べる関数

    Parameters
    ----------
    names: list[str]
        名前

    Returns
    ----------
    text: str
        上限の数までの名前と, 超えたときは全体の数
    """
    text = "".join(f"「{name}」" for name in names[:MAX_SHOWN])
    if len(names) > MAX_SHOWN:
        text += f"など {len(names)} つ"

    return text


def amount(value: float) -> str:
    """
    値を文に出す形にする関数

    Parameters
    ----------
    value: float
        有限の数

    Returns
    ----------
    text: str
        1,000 以上は桁区切りで小数 1 桁まで, 他は有効数字 4 桁
    """
    if 1000 <= abs(value) < 1e15:
        text = f"{value:,.1f}".removesuffix(".0")
    else:
        text = f"{value or 0.0:.4g}"

    return text
