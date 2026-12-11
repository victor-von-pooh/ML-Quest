"""
実験の結果の良し悪しの判定

学習のスクリプトが書く比べる相手の表 (evaluations/trivial_<分割>.json) の
行から, 結果の良し悪しを赤 (bad), 黄 (unclear), 緑 (good), 灰 (unknown) で
判定し, 数を入れた文を返す. 判定の決まりと文はこのモジュールだけが持つ
(学習・評価の段階の ML-Dashboard と, 推論の段階の ML-Provide が呼ぶ)

ファイルは読まない. 呼ぶ側が評価の表を読み, name, split, kind, rows,
total_rows を持つもの (Evaluation か同じ属性のもの) で渡す
"""

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, Optional, Protocol, Sequence

# 判定 (good: 緑, unclear: 黄, bad: 赤, unknown: 灰)
VerdictLevel = Literal["good", "unclear", "bad", "unknown"]


@dataclass(frozen=True)
class Verdict:
    """
    単純な答え (いつも一番多い答えか平均) と比べた判定

    title は見出し, text は数を入れた 1 文, chance は偶然で起きる見込みの
    文 (判定できなければ text と chance は None で reason に理由). split は
    使った分割 (test か valid), p_value は観た差の向きの片側の確率
    """

    level: VerdictLevel
    title: str
    text: Optional[str] = None
    chance: Optional[str] = None
    reason: Optional[str] = None
    split: Optional[str] = None
    rows: Optional[int] = None
    p_value: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """
        応答に入れる辞書にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        data: dict[str, Any]
            項目の名前から値
        """
        data = asdict(self)

        return data


class EvaluationLike(Protocol):
    """
    判定に渡す評価の形 (ML-Found の evaluations/<名前>.json のうち判定に
    要る項目. total_rows は元の表の行の数で, rows が先頭だけに切られて
    いれば rows の数と合わない)
    """

    name: str
    split: Optional[str]
    kind: str
    rows: Any
    total_rows: int


@dataclass(frozen=True)
class Evaluation:
    """
    EvaluationLike を満たす評価 (評価を持つモデルが無い呼び出し側用)
    """

    name: str
    split: Optional[str]
    kind: str
    rows: list[dict[str, Any]]
    total_rows: int
    columns: list[str] = field(default_factory=list)
    better: dict[str, str] = field(default_factory=dict)
    baseline: Optional[str] = None
    guard: bool = False


# 判定の数を書く評価の名前と分割 (使う順. 学習用の分割は使わないこと)
VERDICT_EVALUATIONS: tuple[tuple[str, str], ...] = (
    ("trivial_test", "test"), ("trivial_valid", "valid")
)

# 分割の画面の名前
SPLIT_LABELS = {"test": "テスト用", "valid": "検証用"}

# 比べる相手との差の表 (<指標>_diff) で判定するときに探す分割と, 文の名前
# (使う順. 全てのデータはテスト用に分けないグループ分けの評価)
DIFF_SPLITS: tuple[tuple[str, str], ...] = (
    ("test", "テスト用"), ("all", "全てのデータ"), ("valid", "検証用")
)

# 比べる相手との差の列の終わりと, 差を 0 とみなす幅
DIFF_SUFFIX = "_diff"
DIFF_TOLERANCE = 1e-12

# 差の表の指標の画面の名前 (無い指標は列の名前のまま)
METRIC_LABELS = {
    "ari": "グループの一致 (調整ランド指数)",
    "ari_min": "グループの一致の最も低い値",
    "silhouette": "シルエット係数",
    "recall_at_k": "上位 K 件に正解が入る割合 (Recall@K)",
    "ndcg": "正解を上位に並べられた度合い (NDCG)",
    "ndcg_at_k": "正解を上位に並べられた度合い (NDCG)",
    "presentation_auc": "選んだ物を表示だけの物より上に並べた割合 (AUC)",
    "accuracy": "accuracy",
}

# 差の表で判定したときの偶然の見込みの文
DIFF_CHANCE = (
    "差を出したのは 1 つの結果だけなので、この差が偶然で起きる見込みは"
    "求めていません。"
)

# 偶然とは言いにくいとする片側の確率の境
SIGNIFICANCE = 0.05

# 「N 回に 1 回ほど」の N の候補と, これを超えると「もない」とする回数
CHANCE_STEPS = (1, 2, 3, 5, 10, 20, 50, 100, 1000)
CHANCE_LIMIT = 1000

# これ以上の片側の確率は回数にせず「偶然でもよく起きます」とする境
OFTEN = 0.5

# 判定ごとの見出し
TITLES: dict[VerdictLevel, str] = {
    "bad": "比べる相手を明らかに下回りました",
    "unclear": "比べる相手と差があるとは言えません",
    "good": "比べる相手を上回りました",
    "unknown": "判定できません",
}

# 別のデータで数えた相手の文と, 回帰で負けたときの見出し
REPORTED_NOTE = "今のやり方の値は別のデータで数えたので、目安です。"
REPORTED_CHANCE = (
    "別のデータで数えた値との比較なので、偶然で起きる見込みは求めていません。"
)
REPORTED_BAD_TITLE = "比べる相手を下回りました"

# 判定できない理由
NOT_RECORDED = (
    "この実験は判定に使う数 (評価の行の数と、いつも一番多い答えか平均を"
    "返した場合と比べた数) を記録していません。"
)
BAD_SHAPE = "判定に使う数の形が違います。"
NO_ROWS = "評価の行が 0 行です。"
NO_DIFFERENCE = "全ての行で誤差が同じです。"
UNREADABLE = "評価を読めませんでした。"
TOO_LARGE = "判定に使う数が大きすぎます。"

# 判定する行の数の上限 (大きすぎる数は lgamma が溢れ, 計算も遅く, 相手の
# 割合の丸めで誤った判定になるため)
MAX_ROWS = 10 ** 9


def log_pmf(i: int, n: int, p: float) -> float:
    """
    二項分布 B(n, p) で i 回当たる確率の対数を求める関数

    Parameters
    ----------
    i: int
        当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        1 回の当たりの確率 (0 より大きく 1 より小さい)

    Returns
    ----------
    value: float
        確率の対数
    """
    # 大きい n でも桁の落ちない対数の確率
    value = (
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log1p(-p)
    )

    return value


def tail_from(k: int, n: int, p: float, step: int) -> float:
    """
    二項分布 B(n, p) の k から外へ向かう片側の確率を, 項が十分に小さく
    なるまで足して求める関数

    k が平均より外側 (step が 1 なら平均以上, -1 なら平均以下) のときだけ
    使う (外へ向かって項が減り続けるため)

    Parameters
    ----------
    k: int
        当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        1 回の当たりの確率 (0 より大きく 1 より小さい)
    step: int
        1 なら P(X >= k), -1 なら P(X <= k)

    Returns
    ----------
    total: float
        確率 (0 から 1)
    """
    # 先頭の項に比べて桁が届かなくなったら打ち切り (n に比例させないため)
    first = log_pmf(k, n, p)
    total = 1.0
    i = k + step
    while 0 <= i <= n:
        ratio = math.exp(log_pmf(i, n, p) - first)
        if ratio < 1e-17:
            break
        total += ratio
        i += step
    total = min(1.0, math.exp(first) * total)

    return total


def binomial_tails(k: int, n: int, p: float) -> tuple[float, float]:
    """
    当たりの数 k の, 二項分布 B(n, p) での両側の片側の確率を求める関数

    Parameters
    ----------
    k: int
        観た当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        相手の当たりの確率 (0 以上 1 以下)

    Returns
    ----------
    tails: tuple[float, float]
        上回る側 P(X >= k) と下回る側 P(X <= k)
    """
    # 当たりの確率が 0 なら当たりの数は 0, 1 なら n に決まること
    if p <= 0.0:
        return (1.0 if k == 0 else 0.0), 1.0
    if p >= 1.0:
        return 1.0, (1.0 if k == n else 0.0)

    # 平均より外側の片側だけを足し, もう片側は 1 から引いた残り
    point = math.exp(log_pmf(k, n, p))
    if k >= n * p:
        upper = tail_from(k, n, p, 1)
        lower = 1.0 - upper + point
    else:
        lower = tail_from(k, n, p, -1)
        upper = 1.0 - lower + point
    tails = (min(1.0, max(0.0, upper)), min(1.0, max(0.0, lower)))

    return tails


def chance_text(p: float) -> str:
    """
    片側の確率を「N 回に 1 回ほど」の文にする関数

    Parameters
    ----------
    p: float
        片側の確率 (0 以上 1 以下)

    Returns
    ----------
    text: str
        N は 1 / p を候補の回数のうち対数で最も近いものに丸めた値.
        1 / p が 1000 を超えれば「1000 回に 1 回もない」
    """
    # 0 と 1000 回に 1 回より小さい確率は「もない」の文
    if p <= 0.0 or 1.0 / p > CHANCE_LIMIT:
        return f"{CHANCE_LIMIT} 回に 1 回もない"
    ratio = math.log(max(1.0, 1.0 / p))
    step = min(CHANCE_STEPS, key=lambda value: abs(math.log(value) - ratio))
    text = f"{step} 回に 1 回ほど"

    return text


def chance_line(p: float) -> str:
    """
    判定に添える, この差が偶然で起きる見込みの文を作る関数

    Parameters
    ----------
    p: float
        観た差の向きの片側の確率

    Returns
    ----------
    line: str
        p が 0.5 以上なら「この差は偶然でもよく起きます」, 他は
        「この差が偶然で起きる見込み: N 回に 1 回ほど」
    """
    # 半分以上の確率は回数にせず, よく起きることの文 (「1 回に 1 回」を避ける)
    if p >= OFTEN:
        return "この差は偶然でもよく起きます。"
    line = f"この差が偶然で起きる見込み: {chance_text(p)}。"

    return line


def level_of(upper: float, lower: float) -> VerdictLevel:
    """
    上回る側と下回る側の片側の確率から判定を決める関数

    Parameters
    ----------
    upper: float
        上回る側の片側の確率
    lower: float
        下回る側の片側の確率

    Returns
    ----------
    level: VerdictLevel
        good (上回る側が境の未満), bad (下回る側が境の未満), unclear (他)
    """
    level: VerdictLevel = "unclear"
    if upper < SIGNIFICANCE:
        level = "good"
    elif lower < SIGNIFICANCE:
        level = "bad"

    return level


def unknown(reason: str) -> Verdict:
    """
    判定できないことを返す関数

    Parameters
    ----------
    reason: str
        判定できない理由 (1 行)

    Returns
    ----------
    verdict: Verdict
        level が unknown の判定
    """
    verdict = Verdict(level="unknown", title=TITLES["unknown"], reason=reason)

    return verdict


def judged(
    level: VerdictLevel, text: str, p_value: float, split: str, rows: int
) -> Verdict:
    """
    判定できた結果を組み立てる関数

    Parameters
    ----------
    level: VerdictLevel
        判定
    text: str
        数を入れた 1 文
    p_value: float
        観た差の向きの片側の確率
    split: str
        使った分割 (test か valid)
    rows: int
        評価の行の数

    Returns
    ----------
    verdict: Verdict
        見出しと偶然で起きる見込みの文を付けた判定
    """
    verdict = Verdict(
        level=level, title=TITLES[level], text=text,
        chance=chance_line(p_value),
        split=split, rows=rows, p_value=p_value
    )

    return verdict


def answer_text(answer: Any) -> Optional[str]:
    """
    文に出す単純な答えを文字にする関数

    Parameters
    ----------
    answer: Any
        評価の trivial_answer の値

    Returns
    ----------
    text: Optional[str]
        文字か数を文字にしたもの. 他 (無い, 真偽値, nan など) は None
    """
    # 文字と有限の数だけ (真偽値は除外)
    text: Optional[str] = None
    if isinstance(answer, str) and answer.strip():
        text = answer.strip()
    elif isinstance(answer, int) and not isinstance(answer, bool):
        text = str(answer)
    elif isinstance(answer, float) and math.isfinite(answer):
        text = f"{answer:.4g}"

    return text


def judge_classification(
    n: int, k: int, k0: int, split: str, answer: Optional[str] = None,
    name: Optional[str] = None, rate: Optional[float] = None
) -> Verdict:
    """
    分類の accuracy を, いつも一番多い答えを返す場合と比べて判定する関数

    Parameters
    ----------
    n: int
        評価の行の数
    k: int
        モデルが当てた行の数
    k0: int
        いつも一番多い答えを返した場合に当たる行の数
    split: str
        使った分割 (test か valid)
    answer: Optional[str] = None
        一番多い答え (文に出す. 分からなければ None)
    name: Optional[str] = None
        比べる相手の名前 (「今のやり方 (前の日と同じ)」のような, 「は」
        「より」の前に置く名詞の句. 無ければ一番多い答えの文)
    rate: Optional[float] = None
        別のデータで数えた相手の accuracy (0 以上 1 以下. 与えれば k0 の
        代わりに使い, 文に目安であることを足す)

    Returns
    ----------
    verdict: Verdict
        二項分布 B(n, k0 / n) (rate を与えれば B(n, rate)) で k を比べた
        判定. n が 0 か MAX_ROWS を超えれば判定できない
    """
    # 行の無い評価と, 行の多すぎる評価の除外
    if n <= 0:
        return unknown(NO_ROWS)
    if n > MAX_ROWS:
        return unknown(TOO_LARGE)

    # 相手の accuracy p0 に対する当たりの数の片側の確率
    p0 = k0 / n if rate is None else rate
    upper, lower = binomial_tails(k, n, p0)
    level = level_of(upper, lower)
    p_value = upper if k >= n * p0 else lower

    # 数を入れた 1 文
    where = (f"{SPLIT_LABELS[split]}の {n:,} 行で、accuracy は "
             f"{k / n:.1%} ({k}/{n}) でした。")
    shown = f"{p0:.1%}"
    if answer is not None:
        always = f"いつも「{answer}」と答える"
    else:
        always = "いつも一番多い答えを返す"
    # 相手の値も同じ行で数えたときは「同じ 225 行で、」と添える (モデルの
    # accuracy と同じデータの数だと分かるように. 呼ぶ側が別のデータの数と
    # 並べて出すため). 別のデータで数えた値 (rate) には添えない
    if rate is None:
        where += f"同じ {n:,} 行で、"
    if name is not None:
        if level == "good":
            text = f"{where}{name} ({shown}) を上回りました。"
        elif level == "bad":
            text = f"{where}{name}でも {shown} 当たります。"
        else:
            text = f"{where}{name}は {shown} です。"
    elif level == "good":
        text = f"{where}{always}場合 ({shown}) を上回りました。"
    elif level == "bad":
        text = f"{where}{always}だけで {shown} 当たります。"
    else:
        text = f"{where}{always}場合は {shown} です。"
    if rate is not None:
        text += REPORTED_NOTE
    verdict = judged(level, text, p_value, split, n)

    return verdict


def judge_regression(
    n: int, better: int, worse: int, split: str,
    answer: Optional[str] = None, name: Optional[str] = None
) -> Verdict:
    """
    回帰の行ごとの絶対誤差を, いつも平均を返す場合と符号検定で比べて判定
    する関数

    Parameters
    ----------
    n: int
        評価の行の数
    better: int
        モデルの絶対誤差が平均を返す場合より小さい行の数
    worse: int
        モデルの絶対誤差が大きい行の数
    split: str
        使った分割 (test か valid)
    answer: Optional[str] = None
        学習用の平均 (文に出す. 分からなければ None)
    name: Optional[str] = None
        比べる相手の名前 (「いつも中央値 (0) を返す場合」のような, 「より」
        の前に置く名詞の句. 無ければいつも平均を返す場合)

    Returns
    ----------
    verdict: Verdict
        差のある行のうち better を B(better + worse, 0.5) で比べた判定.
        行が無いか, 差のある行が無いか, 行が MAX_ROWS を超えれば判定
        できない
    """
    # 行か差のある行の無い評価と, 行の多すぎる評価の除外
    if n <= 0:
        return unknown(NO_ROWS)
    if n > MAX_ROWS:
        return unknown(TOO_LARGE)
    m = better + worse
    if m <= 0:
        return unknown(NO_DIFFERENCE)

    # 符号検定 (差の無い行は除く)
    upper, lower = binomial_tails(better, m, 0.5)
    level = level_of(upper, lower)
    p_value = upper if better >= worse else lower

    # 数を入れた 1 文
    mean = f"いつも平均 ({answer}) " if answer is not None else "いつも平均"
    rival = name if name is not None else f"{mean}を返す場合"
    text = (
        f"{SPLIT_LABELS[split]}の {n:,} 行のうち、{rival}より誤差が"
        f"小さい行が {better:,} 行、大きい行が {worse:,} 行でした。"
    )
    verdict = judged(level, text, p_value, split, n)

    return verdict


def judge_reported_error(
    n: int, error: float, trivial_error: float, split: str,
    name: Optional[str] = None, error_name: Optional[str] = None
) -> Verdict:
    """
    回帰のモデルの誤差を, 別のデータで数えた相手の誤差と比べて判定する
    関数

    同じ行で比べる数が無いので確率は求めず, 誤差の大小だけで決める

    Parameters
    ----------
    n: int
        評価の行の数
    error: float
        モデルの誤差 (0 以上. 小さいほど良い)
    trivial_error: float
        別のデータで数えた相手の誤差 (0 以上)
    split: str
        使った分割 (test か valid)
    name: Optional[str] = None
        比べる相手の名前 (「より」の前に置く名詞の句. 無ければ「今のやり方」)
    error_name: Optional[str] = None
        誤差の指標の画面の名前 (無ければ「誤差」)

    Returns
    ----------
    verdict: Verdict
        モデルの誤差が相手以上なら bad, 小さければ good. p_value は None.
        n が 0 か MAX_ROWS を超えれば判定できない
    """
    # 行の無い評価と, 行の多すぎる評価の除外
    if n <= 0:
        return unknown(NO_ROWS)
    if n > MAX_ROWS:
        return unknown(TOO_LARGE)

    # 誤差の大小と, 数を入れた文
    level: VerdictLevel = "bad" if error >= trivial_error else "good"
    label = error_name or "誤差"
    # 英字の名前 (MAE など) は後ろに空白を入れる
    spaced = f"{label} " if label[-1:].isascii() else label
    rival = name or "今のやり方"
    side = "なっていません" if level == "bad" else "なりました"
    text = (
        f"{SPLIT_LABELS[split]}の {n:,} 行で、{spaced}は {error:.4g} でした。"
        f"{rival} ({trivial_error:.4g}) より小さく{side}。{REPORTED_NOTE}"
    )
    title = REPORTED_BAD_TITLE if level == "bad" else TITLES[level]
    verdict = Verdict(
        level=level, title=title, text=text, chance=REPORTED_CHANCE,
        split=split, rows=n
    )

    return verdict


def number_of(row: dict[str, Any], column: str) -> Optional[float]:
    """
    評価の行から 0 以上の有限の数を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    number: Optional[float]
        0 以上の有限の数. 他 (真偽値, 負, nan, 無い) は None
    """
    # 有限の 0 以上の数だけ (真偽値は除外)
    value = row.get(column)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None

    return number


def count_of(row: dict[str, Any], column: str) -> Optional[int]:
    """
    評価の行から 0 以上の整数の数を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    count: Optional[int]
        0 以上の整数 (整数の値の float も含む). 他 (真偽値, 負, 小数,
        無い) は None
    """
    # 0 以上の整数だけ (真偽値は除外)
    value = row.get(column)
    count: Optional[int] = None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        count = value
    elif isinstance(value, float) and value.is_integer():
        count = int(value)
    if count is not None and count < 0:
        return None

    return count


def verdict_from_row(row: dict[str, Any], split: str) -> Verdict:
    """
    判定の数を書いた評価の 1 行から判定する関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行 (rows と, 分類は correct と trivial_correct か
        trivial_rate, 回帰は better_rows と worse_rows か error と
        trivial_error. 任意で相手の名前 trivial_name)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        分類か回帰の判定. 数の形が違えば判定できない
    """
    # 行の数と単純な答えと, 相手の名前
    n = count_of(row, "rows")
    answer = answer_text(row.get("trivial_answer"))
    raw_name = row.get("trivial_name")
    name = raw_name.strip() if isinstance(raw_name, str) else None
    name = name or None
    if n is None:
        return unknown(BAD_SHAPE)

    # 分類で, 相手の accuracy を別のデータで数えた値
    if "trivial_rate" in row:
        k = count_of(row, "correct")
        rate = number_of(row, "trivial_rate")
        if k is None or rate is None or k > n or rate > 1:
            return unknown(BAD_SHAPE)
        return judge_classification(n, k, 0, split, answer, name, rate)

    # 分類 (当たりの数)
    if "correct" in row or "trivial_correct" in row:
        k = count_of(row, "correct")
        k0 = count_of(row, "trivial_correct")
        if k is None or k0 is None or k > n or k0 > n:
            return unknown(BAD_SHAPE)
        return judge_classification(n, k, k0, split, answer, name)

    # 回帰で, 相手の誤差を別のデータで数えた値
    if "trivial_error" in row:
        error = number_of(row, "error")
        trivial_error = number_of(row, "trivial_error")
        raw_label = row.get("error_name")
        label = raw_label.strip() if isinstance(raw_label, str) else None
        if error is None or trivial_error is None:
            return unknown(BAD_SHAPE)
        return judge_reported_error(
            n, error, trivial_error, split, name, label or None
        )

    # 回帰 (誤差の小さい行と大きい行の数)
    better = count_of(row, "better_rows")
    worse = count_of(row, "worse_rows")
    if better is None or worse is None or better + worse > n:
        return unknown(BAD_SHAPE)
    verdict = judge_regression(n, better, worse, split, answer, name)

    return verdict


def verdict_of(evaluations: Sequence[EvaluationLike]) -> Verdict:
    """
    実験の評価から結果の良し悪しを判定する関数

    Parameters
    ----------
    evaluations: Sequence[EvaluationLike]
        実験の評価 (evaluations/ を読んだもの)

    Returns
    ----------
    verdict: Verdict
        テスト用 (無ければ検証用) の trivial_<分割> の行 (1 行が 1 つの
        比べる相手) のうち, 最も手強い相手との判定. どちらも無ければ
        比べる相手との差の表 (diff_verdict) の判定
    """
    # 名前と分割の合う評価を, テスト用を先に探す
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    for name, split in VERDICT_EVALUATIONS:
        evaluation = by_name.get(name)
        if evaluation is None or evaluation.split != split:
            continue
        if (
            evaluation.kind != "table" or evaluation.total_rows < 1
            or len(evaluation.rows) != evaluation.total_rows
        ):
            return unknown(BAD_SHAPE)
        return hardest(evaluation.rows, split)
    verdict = diff_verdict(evaluations)

    return verdict


def diff_columns(evaluation: EvaluationLike) -> list[tuple[str, str]]:
    """
    評価の表から, 向きを書いた比べる相手との差の列を集める関数

    Parameters
    ----------
    evaluation: EvaluationLike
        評価 (columns と better を持たなければ空として読む)

    Returns
    ----------
    metrics: list[tuple[str, str]]
        (<指標>, 向き) の並び (列の順). 向きは better の <指標>_diff,
        <指標>, <指標>_baseline の順に書いたもの (higher か lower)
    """
    columns = list(getattr(evaluation, "columns", None) or [])
    better = getattr(evaluation, "better", None) or {}
    metrics: list[tuple[str, str]] = []
    for column in columns:
        metric = column[:-len(DIFF_SUFFIX)]
        if not column.endswith(DIFF_SUFFIX) or not metric:
            continue
        if metric not in columns:
            continue
        direction = next((
            better.get(name) for name in (
                column, metric, f"{metric}_baseline"
            ) if better.get(name) in ("higher", "lower")
        ), None)
        if direction is not None:
            metrics.append((metric, direction))

    return metrics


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


def judge_diffs(
    row: dict[str, Any], metrics: list[tuple[str, str]], split: str,
    where: str, rival: Optional[str]
) -> Verdict:
    """
    比べる相手との差の表の 1 行を, 指標ごとの差の向きで判定する関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行 (<指標>, <指標>_baseline, <指標>_diff)
    metrics: list[tuple[str, str]]
        (<指標>, 向き) の並び
    split: str
        使った分割 (test, all か valid)
    where: str
        分割の文の名前 (「テスト用」など)
    rival: Optional[str]
        比べる相手の名前 (表の baseline. 無ければ「比べる相手」)

    Returns
    ----------
    verdict: Verdict
        最も悪い指標の判定 (p_value と rows は None). 使える指標が無ければ
        判定できない
    """
    name = rival.strip() if isinstance(rival, str) and rival.strip() else (
        "比べる相手"
    )
    levels: list[VerdictLevel] = []
    lines: list[str] = []
    for metric, direction in metrics:
        diff = finite_of(row, f"{metric}{DIFF_SUFFIX}")
        value = finite_of(row, metric)
        if diff is None or value is None:
            continue
        base = finite_of(row, f"{metric}_baseline")
        shown = f" ({base:.4g}) " if base is not None else ""
        label = METRIC_LABELS.get(metric, metric)
        # 括弧か英数字で終わる名前は, 助詞の前に空白を置く
        if label[-1].isascii():
            label += " "
        if label[0].isascii():
            label = " " + label
        if abs(diff) <= DIFF_TOLERANCE:
            level: VerdictLevel = "unclear"
            side = "と同じでした"
        elif (diff > 0) == (direction == "higher"):
            level = "good"
            side = "より良い値でした"
        else:
            level = "bad"
            side = "より悪い値でした"
        levels.append(level)
        lines.append(
            f"{where}で数えた{label}は {value:.4g} で、{name}{shown}{side}。"
        )
    if not levels:
        return unknown(BAD_SHAPE)

    # 最も悪い指標の判定 (良く見える指標だけで判定しないため)
    worst: VerdictLevel = next(
        level for level in ("bad", "unclear", "good") if level in levels
    )
    title = REPORTED_BAD_TITLE if worst == "bad" else TITLES[worst]
    verdict = Verdict(
        level=worst, title=title, text="".join(lines), chance=DIFF_CHANCE,
        split=split
    )

    return verdict


def diff_verdict(evaluations: Sequence[EvaluationLike]) -> Verdict:
    """
    trivial_<分割> の表が無い実験を, 比べる相手との差の表で判定する関数

    Parameters
    ----------
    evaluations: Sequence[EvaluationLike]
        実験の評価

    Returns
    ----------
    verdict: Verdict
        テスト用, 全ての行, 検証用の順に, 守る指標でない 1 行の表で向きを
        書いた差の列を持つ最初の表 (同じ分割では名前の順) の判定. 無ければ
        記録していない
    """
    ordered = sorted(evaluations, key=lambda evaluation: evaluation.name)
    for split, where in DIFF_SPLITS:
        for evaluation in ordered:
            if (
                evaluation.split != split or evaluation.kind != "table"
                or getattr(evaluation, "guard", False)
                or evaluation.total_rows != 1 or len(evaluation.rows) != 1
            ):
                continue
            metrics = diff_columns(evaluation)
            if metrics:
                return judge_diffs(
                    evaluation.rows[0], metrics, split, where,
                    getattr(evaluation, "baseline", None)
                )
    verdict = unknown(NOT_RECORDED)

    return verdict


def upper_of(row: dict[str, Any]) -> float:
    """
    比べる相手の 1 行から, モデルが相手を上回る側の片側の確率を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        判定の数を書いた評価の 1 行 (verdict_from_row で判定できた行)

    Returns
    ----------
    upper: float
        上回る側の片側の確率 (大きいほど, モデルが上回ったと言いにくい
        手強い相手)
    """
    n = count_of(row, "rows") or 0
    if "trivial_rate" in row:
        k = count_of(row, "correct") or 0
        rate = number_of(row, "trivial_rate") or 0.0
        upper, _ = binomial_tails(k, n, rate)
    elif "trivial_error" in row:
        # 確率を求めないので, 負けていれば最も手強く, 勝っていれば最も易しい
        error = number_of(row, "error") or 0.0
        rival = number_of(row, "trivial_error") or 0.0
        upper = 1.0 if error >= rival else 0.0
    elif "correct" in row or "trivial_correct" in row:
        k = count_of(row, "correct") or 0
        k0 = count_of(row, "trivial_correct") or 0
        upper, _ = binomial_tails(k, n, k0 / n)
    else:
        better = count_of(row, "better_rows") or 0
        worse = count_of(row, "worse_rows") or 0
        upper, _ = binomial_tails(better, better + worse, 0.5)

    return upper


def hardest(rows: list[dict[str, Any]], split: str) -> Verdict:
    """
    比べる相手ごとの行から, 最も手強い相手との判定を選ぶ関数

    モデルが相手を上回ったと言いにくい順 (上回る側の片側の確率が大きい順.
    同じなら先の行) で選ぶ. 平均と比べると良く見えても, 中央値やいつも 0
    と比べると良くない偏った値で, 良く見える相手で判定しないため

    Parameters
    ----------
    rows: list[dict[str, Any]]
        判定の数を書いた評価の行 (1 行が 1 つの比べる相手. 1 行以上)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        最も手強い相手との判定. 判定できた相手が無ければ最初の行の判定.
        判定できた相手が 2 つ以上なら, 文に比べた相手の数を添える
    """
    pairs = [(row, verdict_from_row(row, split)) for row in rows]
    judged_rows = [pair for pair in pairs if pair[1].level != "unknown"]
    if not judged_rows:
        return pairs[0][1]
    uppers = [upper_of(row) for row, _ in judged_rows]
    chosen = judged_rows[uppers.index(max(uppers))][1]
    if len(judged_rows) > 1:
        chosen = replace(
            chosen, text=f"{chosen.text}比べた {len(judged_rows)} つの相手の"
            "うち、最も手強い相手と比べた結果です。"
        )

    return chosen
