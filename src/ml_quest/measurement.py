"""
評価で測った結果の形と, 数の幅

推論の段階が, 推論パッケージを評価にかけて 1 件ごとの数を作り, ここで
まとめる. 指標は「分子の和 ÷ 分母の和」で表せるものだけを扱い, 1 件ごとに
分子と分母を残す. 後から足したモデルとの差を, 同じ件どうしで数えるため.

幅は 90% 信頼区間にする. 片側 5% の検定と同じ境になり, 学習の結果の
判定 (verdict の SIGNIFICANCE) とそろうため. 件が少ないときは, 言い過ぎる
より広めに出す式を選ぶ. 平均の幅は, 値が偏っていれば外れる側の端を遠くする
ので, 左右の長さは同じとは限らない
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from ml_quest.theme import (
    evaluation_version, has_evaluation_shape, is_finite, normalized_evaluation
)
from ml_quest.verdict import (
    MIN_METRIC_ROWS, SIGNIFICANCE, binomial_tails
)

# 測った結果のファイルの形のバージョン
MEASUREMENT_VERSION = 1

# 標準正規分布の片側 5% の点
NORMAL_POINT = 1.6448536269514722

# t 分布の片側 5% の点 (自由度 1 から 29. 30 からは近似の式で足りる)
T_POINTS = (
    6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812,
    1.796, 1.782, 1.771, 1.761, 1.753, 1.746, 1.740, 1.734, 1.729, 1.725,
    1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699
)

# 値に対して, これより狭い幅は丸め誤差とみなす割合
ROUNDING = 1e-9

# 食い違う件がこれより少なければ, 差のばらつきだけでは幅を決めない数
# (符号検定で向きを言い切れる最も少ない件の数と同じ)
FEW_MISMATCHES = 5

# 割合の実質の件の数の上限 (これより多くしても幅は変わらず, 計算の桁が
# 足りなくなるため)
MAX_EFFECTIVE = 1e9

# 二分法の繰り返し (倍精度の桁まで狭まる回数)
HALVINGS = 60

# 数えなかった件の理由と, 画面の言い方
LEFT_OUT_NAMES: dict[str, str] = {
    "failed": "予測できなかった", "unlabeled": "正解の無い",
    "learned": "学習に使った",
}

# 言い切れないときに, 件数を増やすよう勧める文. 値がしきい値や比べる相手に
# 近いと, 増やして
# も言い切れないことがある
MORE_ITEMS = "測る件数を増やすと、はっきりすることがあります。"

# 幅を出せない理由
NO_ITEMS = "測れた件がありません。"
FEW_ITEMS = "測れた件が 1 件だけなので、信頼区間を出せません。"
FEW_GROUPS = "同じまとまりの件しか無いので、信頼区間を出せません。"
NO_SPREAD = "全ての件で同じ数なので、信頼区間を出せません。"
NO_COMMON = "2 つの結果で共通して測れた件がありません。"
NO_COUNTED = (
    "数える件 (陽性と予測した件など) が 1 件も無い結果があるので、比べられ"
    "ません。"
)
NO_GAP = (
    "測った全ての件で 2 つの結果が同じ数ですが、件が少なく、差が無いとは"
    "言い切れません。" + MORE_ITEMS
)
SAME_GAP = "全ての件で差が同じなので、差の信頼区間を出せません。"


@dataclass(frozen=True)
class Interval:
    """
    数と, その幅

    low と high は幅の両端 (出せなければ None で reason に理由), count は
    数えた件の数, groups はまとまりの数 (まとまりが無ければ件の数)
    """

    value: Optional[float]
    low: Optional[float]
    high: Optional[float]
    count: int
    groups: int
    reason: Optional[str] = None


def t_point(freedom: int) -> float:
    """
    t 分布の片側 5% の点を返す関数

    Parameters
    ----------
    freedom: int
        自由度 (1 以上)

    Returns
    ----------
    point: float
        片側 5% の点. 自由度 30 からは正規分布の点を補正した近似
    """
    if freedom <= len(T_POINTS):
        return T_POINTS[freedom - 1]
    point = NORMAL_POINT + (NORMAL_POINT ** 3 + NORMAL_POINT) / (4 * freedom)

    return point


def crossing(rises: Callable[[float], bool], low: float,
             high: float) -> float:
    """
    条件が偽から真に変わる所を二分法で探す関数

    Parameters
    ----------
    rises: Callable[[float], bool]
        low の側で偽, high の側で真になる条件
    low: float
        探す範囲の下の端
    high: float
        探す範囲の上の端

    Returns
    ----------
    point: float
        変わる所
    """
    for _ in range(HALVINGS):
        middle = (low + high) / 2
        if rises(middle):
            high = middle
        else:
            low = middle
    point = (low + high) / 2

    return point


def beta_fraction(x: float, a: float, b: float) -> float:
    """
    不完全ベータ関数の連分数を求める関数

    Parameters
    ----------
    x: float
        点 (0 より大きく (a + 1) / (a + b + 2) より小さい)
    a: float
        1 つ目の形
    b: float
        2 つ目の形

    Returns
    ----------
    value: float
        連分数の値
    """
    # 修正した Lentz の方法 (分母が 0 になるのを小さな数で避ける)
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    value = d
    for m in range(1, 10_000):
        for term in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        ):
            d = 1.0 + term * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + term / c
            c = c if abs(c) > tiny else tiny
            value *= c * d
        if abs(c * d - 1.0) < 1e-14:
            break

    return value


def beta_share(x: float, a: float, b: float) -> float:
    """
    ベータ分布 B(a, b) で x 以下になる確率を求める関数

    Parameters
    ----------
    x: float
        点 (0 から 1)
    a: float
        1 つ目の形 (0 より大きい)
    b: float
        2 つ目の形 (0 より大きい)

    Returns
    ----------
    share: float
        確率
    """
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0

    # 連分数が速く収まる側で求める
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        share = front * beta_fraction(x, a, b) / a
    else:
        share = 1.0 - front * beta_fraction(1.0 - x, b, a) / b

    return share


def rate_ends(rate: float, count: float) -> tuple[float, float]:
    """
    割合の幅を, 二項分布から求める関数 (Clopper-Pearson の区間)

    件が少なくても, 外す確率が片側 5% を超えない. 件の数は, まとまりの
    ために減らした実質の数 (整数でない) でもよい

    Parameters
    ----------
    rate: float
        割合 (0 から 1)
    count: float
        件の数 (0 より大きい)

    Returns
    ----------
    ends: tuple[float, float]
        幅の両端. 全て外れなら下の端は 0, 全て当たりなら上の端は 1
    """
    hits, misses = rate * count, (1 - rate) * count
    low, high = 0.0, 1.0
    if rate > 0.0:
        low = crossing(lambda x: beta_share(x, hits, misses + 1)
                       > SIGNIFICANCE, 0.0, rate)
    if rate < 1.0:
        high = crossing(lambda x: beta_share(x, hits + 1, misses)
                        > 1 - SIGNIFICANCE, rate, 1.0)

    return low, high


def group_of(item: dict) -> Optional[tuple]:
    """
    1 件のまとまりを返す関数

    Parameters
    ----------
    item: dict
        1 件ごとの数 (clean_items の値)

    Returns
    ----------
    group: Optional[tuple]
        まとまりの種類の名前と値. 無ければ None
    """
    groups = item.get("groups") or {}
    group = next(iter(groups.items()), None)

    return group


def pairs_of(
    items: list[dict], metric: str, empty: bool = False
) -> dict[str, tuple]:
    """
    1 件ごとの数から, 指標の分子と分母を識別子で引ける形にする関数

    Parameters
    ----------
    items: list[dict]
        1 件ごとの数 (id, groups, values)
    metric: str
        指標の名前
    empty: bool = False
        数えるものの無い件 (分子も分母も 0) も入れるか

    Returns
    ----------
    pairs: dict[str, tuple]
        識別子から (分子, 分母, まとまり). まとまりが無ければ None.
        測れなかった件は入れない. 数えるものの無い件は, 1 つの結果の幅を
        求めるときは入れない. 入れると, 何も測っていない件で幅が狭くなる
        ため
    """
    pairs: dict[str, tuple] = {}
    for item in items:
        value = (item.get("values") or {}).get(metric)
        if value is None or (not empty and not any(value)):
            continue
        pairs[item["id"]] = (float(value[0]), float(value[1]), group_of(item))

    return pairs


def has_total(pairs: dict[str, tuple]) -> bool:
    """
    分母の和が正で, 指標の値を求められるかを返す関数

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値

    Returns
    ----------
    fits: bool
        分母が正の件が 1 つでもあるか
    """
    fits = any(under > 0 for _, under, _ in pairs.values())

    return fits


def common_pairs(
    first: dict, second: dict, metric: str
) -> tuple[dict[str, tuple], dict[str, tuple], int]:
    """
    2 つの結果の両方で測れた件を, 件ごとに合わせる関数

    適合率の分母は「陽性と予測した件」なので, 数える件が結果ごとに違う.
    片方で数えるものの無い件を落とすと, 両方が陽性と予測した件だけが
    残り, 差がいつも 0 になる. 測れていれば, 片方が 0 でも残す

    Parameters
    ----------
    first: dict
        測った結果
    second: dict
        比べる測った結果
    metric: str
        指標の名前

    Returns
    ----------
    pairs: tuple[dict[str, tuple], dict[str, tuple], int]
        同じ識別子を持つ, 1 つ目と 2 つ目の pairs_of の値と, 片方でしか
        測れなかった件の数. 両方で数えるものの無い件は入れない
    """
    left = pairs_of(first["items"], metric, empty=True)
    right = pairs_of(second["items"], metric, empty=True)
    common = [key for key in left if key in right
              and (any(left[key][:2]) or any(right[key][:2]))]
    alone = sum(any(own[key][:2]) for own, rest in (
        (left, right), (right, left)
    ) for key in own if key not in rest)
    pairs = ({key: left[key] for key in common},
             {key: right[key] for key in common}, alone)

    return pairs


def places_of(*results: dict[str, tuple]) -> dict[str, Any]:
    """
    識別子から, 1 つとして数えるまとまりを引ける形にする関数

    Parameters
    ----------
    *results: dict[str, tuple]
        同じ識別子を持つ pairs_of の値 (1 つか 2 つ)

    Returns
    ----------
    places: dict[str, Any]
        識別子からまとまり. どの結果にもまとまりが無い件は 1 件だけの
        まとまり

    Raises
    ----------
    ValueError
        同じ件のまとまりが, 結果どうしで食い違う場合
    """
    places: dict[str, Any] = {}
    for key in results[0]:
        found = {pairs[key][2] for pairs in results} - {None}
        if len(found) > 1:
            raise ValueError(
                f"識別子 {key} の件のまとまりが、2 つの結果で違います。"
            )
        # 識別子とまとまりの名前が同じでも重ならないように分ける
        places[key] = ("group", *found) if found else ("item", key)

    return places


def shifts_of(
    pairs: dict[str, tuple], form: str
) -> tuple[float, dict[str, float]]:
    """
    指標の値と, 1 件ごとの値への効き方を求める関数

    「分子の和 ÷ 分母の和」を 1 次の式で近似し, 1 件が値をどれだけ動かすか
    に分ける. 平方根にする指標は, 平方根の傾きも掛ける

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値 (1 件以上. 分母の和は正)
    form: str
        指標の種類

    Returns
    ----------
    result: tuple[float, dict[str, float]]
        値と, 識別子から効き方
    """
    # 和の比
    bottom = math.fsum(pair[1] for pair in pairs.values())
    ratio = math.fsum(pair[0] for pair in pairs.values()) / bottom
    mean = bottom / len(pairs)

    # 平方根にする指標の値と傾き (0 では傾きが無いので効き方も 0)
    value, slope = ratio, 1.0
    if form == "root":
        value = math.sqrt(max(ratio, 0.0))
        slope = 0.5 / value if value > 0 else 0.0
    shifts = {
        key: slope * (top - ratio * under) / mean
        for key, (top, under, _) in pairs.items()
    }

    return value, shifts


def totals_of(
    shifts: dict[str, float], places: dict[str, Any]
) -> dict[Any, float]:
    """
    1 件ごとの効き方を, まとまりごとに足す関数

    同じ人の行のような似た件を別々に数えると, 幅が実際より狭くなるため

    Parameters
    ----------
    shifts: dict[str, float]
        識別子から効き方
    places: dict[str, Any]
        識別子からまとまり

    Returns
    ----------
    totals: dict[Any, float]
        まとまりから和
    """
    totals: dict[Any, float] = {}
    for key, shift in shifts.items():
        totals[places[key]] = totals.get(places[key], 0.0) + shift

    return totals


def group_sums(
    shifts: dict[str, float], places: dict[str, Any]
) -> list[float]:
    """
    1 件ごとの効き方の, まとまりごとの和だけを返す関数

    Parameters
    ----------
    shifts: dict[str, float]
        識別子から効き方
    places: dict[str, Any]
        識別子からまとまり

    Returns
    ----------
    sums: list[float]
        まとまりごとの和
    """
    sums = list(totals_of(shifts, places).values())

    return sums


def error_of(sums: list[float], count: int, scale: float) -> float:
    """
    まとまりごとの効き方の和から, 値の標準誤差を求める関数

    Parameters
    ----------
    sums: list[float]
        まとまりごとの和 (2 つ以上)
    count: int
        件の数
    scale: float
        値の大きさ (丸め誤差かを見る目安)

    Returns
    ----------
    error: float
        標準誤差. 丸め誤差とみなせる小ささなら 0
    """
    groups = len(sums)
    square = math.fsum(value * value for value in sums)
    error = math.sqrt(square * groups / (groups - 1)) / count
    if error <= ROUNDING * scale:
        error = 0.0

    return error


def skewness_of(sums: list[float]) -> float:
    """
    まとまりごとの効き方の和の, 左右の偏り (歪度) を求める関数

    Parameters
    ----------
    sums: list[float]
        まとまりごとの和 (平均は 0. 全てが 0 ではないもの)

    Returns
    ----------
    skewness: float
        歪度 (少ない数から求めたときのずれを直したもの). 大きいほうに外れた
        ものがあれば正. 3 つより少なければ決められないので 0
    """
    groups = len(sums)
    if groups < 3:
        return 0.0
    largest = max(abs(value) for value in sums)
    scaled = [value / largest for value in sums]
    square = math.fsum(value ** 2 for value in scaled) / groups
    cube = math.fsum(value ** 3 for value in scaled) / groups
    skewness = (cube / square ** 1.5
                * math.sqrt(groups * (groups - 1)) / (groups - 2))

    return skewness


def leaned_point(point: float, lean: float) -> float:
    """
    t 分布の点を, 平均の偏りに合わせて動かす関数 (Hall の変換の逆)

    平均を標準誤差で割った値は, 元の値が偏っていると左右対称にならない.
    偏りを消す 3 次式で t 分布に合わせ, その式を逆に解く. 点の向きと偏りを
    両方とも逆にすると, 符号だけが逆の値になる.

    解いた式の 3 乗根は, 偏りが大きいと 0 に近づき, 偏りが少し変わるだけで
    点が急に遠くなる. 3 乗根が半分になる偏りまでで止めて, 点を元の 1.8 倍
    までにする. それより遠くしても, 外れる割合はほとんど減らない

    Parameters
    ----------
    point: float
        t 分布の点
    lean: float
        歪度を, まとまりの数の平方根で割った値

    Returns
    ----------
    moved: float
        動かした点
    """
    if lean == 0.0:
        return point

    # 3 乗根が半分になる偏り (lean * (|point| + lean / 6) = 7 / 8 の解) まで
    most = 3 * (math.sqrt(point ** 2 + 7 / 12) - abs(point))
    lean = max(-most, min(lean, most))

    # 偏りが小さいときに桁が落ちないように, 3 乗根と 1 の差を直に求める
    inside = lean * (point - lean / 6)
    moved = 3 * math.expm1(math.log1p(inside) / 3) / lean

    return moved


def mean_reaches(sums: list[float], error: float) -> tuple[float, float]:
    """
    平均の値から, 幅の下の端と上の端までの長さを求める関数

    誤差の大きさのように, たまに大きく外れる値では, 左右を同じ長さにすると,
    外れる側の端が内側に寄りすぎる. 値の偏りに合わせて直した長さと, t 分布
    の長さの, 長いほうにする. 偏りは少ない件からは正しく測れず, 裾の重い差
    では, 直した長さだけにすると t 分布より外れやすくなるため

    Parameters
    ----------
    sums: list[float]
        まとまりごとの和 (2 つ以上)
    error: float
        標準誤差 (error_of の値)

    Returns
    ----------
    reaches: tuple[float, float]
        下の端までと, 上の端までの長さ (ばらつきが無ければどちらも 0)
    """
    if error == 0.0:
        return 0.0, 0.0
    groups = len(sums)
    point = t_point(groups - 1)
    lean = skewness_of(sums) / math.sqrt(groups)
    down = max(point, leaned_point(point, lean)) * error
    up = max(point, -leaned_point(-point, lean)) * error

    return down, up


def is_hit_or_miss(pairs: dict[str, tuple]) -> bool:
    """
    全ての件が, 当たりか外れかだけかを返す関数

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値

    Returns
    ----------
    binary: bool
        全ての件で分母が 1, 分子が 0 か 1 か
    """
    binary = all(under == 1.0 and top in (0.0, 1.0)
                 for top, under, _ in pairs.values())

    return binary


def effective_count(
    rate: float, error: float, groups: int, most: float
) -> Optional[float]:
    """
    割合の, 実質の件の数を求める関数 (Korn-Graubard の方法)

    まとまりのある当たり外れ, 分母の大きい割合 (画素の数など), 1 件の値が
    小数の割合 (IoU など) を, 同じ標準誤差になる当たり外れの件の数に直す.
    分母の和を件の数とみなすと, 1 枚の画像を何千件にも数えてしまうため

    Parameters
    ----------
    rate: float
        割合 (0 から 1)
    error: float
        まとまりで数えた標準誤差
    groups: int
        まとまりの数 (2 以上)
    most: float
        件の数の上限

    Returns
    ----------
    effective: Optional[float]
        実質の件の数. ばらつきが無く, 上限も無くて決められなければ None
    """
    # 全て当たりか全て外れでは, まとまりの中が似ているかが分からないので,
    # 1 つのまとまりを 1 件と数える
    if rate in (0.0, 1.0):
        return float(groups)
    if error == 0.0:
        return None if math.isinf(most) else most

    # まとまりが少ないほど標準誤差が当てにならないので, その分も減らす
    shrink = (NORMAL_POINT / t_point(groups - 1)) ** 2
    effective = min(rate * (1 - rate) / error ** 2 * shrink, most,
                    MAX_EFFECTIVE)

    return effective


def summarize(items: list[dict], metric: str, form: str) -> Interval:
    """
    1 件ごとの数から, 指標の値と幅を求める関数

    Parameters
    ----------
    items: list[dict]
        1 件ごとの数 (id, groups, values)
    metric: str
        指標の名前
    form: str
        指標の種類 (METRIC_FORMS)

    Returns
    ----------
    interval: Interval
        値と幅
    """
    interval = interval_of(pairs_of(items, metric), form)

    return interval


def interval_of(pairs: dict[str, tuple], form: str) -> Interval:
    """
    件ごとの分子と分母から, 指標の値と幅を求める関数

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値 (数えるものの無い件は除いたもの)
    form: str
        指標の種類 (METRIC_FORMS)

    Returns
    ----------
    interval: Interval
        値と幅
    """
    # 値と, まとまりごとの効き方
    if not has_total(pairs):
        return Interval(None, None, None, 0, 0, NO_ITEMS)
    value, shifts = shifts_of(pairs, form)
    sums = group_sums(shifts, places_of(pairs))
    count, groups = len(pairs), len(sums)
    if groups < 2:
        reason = FEW_ITEMS if count < 2 else FEW_GROUPS
        return Interval(value, None, None, count, groups, reason)
    error = error_of(sums, count, abs(value))

    # 割合は二項分布から. ばらばらの当たり外れなら件の数のまま
    binary = is_hit_or_miss(pairs)
    if form == "rate":
        total: Optional[float] = float(count)
        if groups < count or not binary:
            total = effective_count(value, error, groups,
                                    count if binary else math.inf)
        if total is None:
            return Interval(value, None, None, count, groups, NO_SPREAD)
        low, high = rate_ends(value, total)
        return Interval(value, low, high, count, groups)
    if error == 0.0:
        return Interval(value, None, None, count, groups, NO_SPREAD)

    # 平方根は, 外れた件が上に偏るので比で幅を取る (差で取ると, 件が
    # 少ないときに上の端が低すぎる). 上の端は, 平方根にする前の平均の端の
    # 平方根より低くしない
    half = t_point(groups - 1) * error
    down, up = mean_reaches(sums, error)
    low, high = value - down, value + up
    if form == "root":
        low = value * math.exp(-down / value)
        high = value * max(math.exp(half / value),
                           math.sqrt(1 + 2 * up / value))

    # 種類を書いていない割合かもしれない数は, 二項分布の幅も覆う. 偏りは
    # 二項分布の幅が見ているので, 重ねて直さない
    if form == "ratio" and binary:
        ends = rate_ends(value, float(groups))
        low, high = min(value - half, ends[0]), max(value + half, ends[1])
    interval = Interval(value, low, high, count, groups)

    return interval


def require_same(first: dict, second: dict) -> None:
    """
    2 つの結果が, 同じ評価と同じデータで測ったものかを確かめる関数

    Parameters
    ----------
    first: dict
        測った結果
    second: dict
        比べる測った結果

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        形のバージョンを読めないか, 評価かデータのバージョンが違う場合
    """
    require_readable(first)
    require_readable(second)
    if first["evaluation"]["version"] != second["evaluation"]["version"]:
        raise ValueError(
            "違う評価で測った結果は比べられません。同じ評価で測り直してください。"
        )
    if first["data_version"] != second["data_version"]:
        raise ValueError(
            "評価のデータの中身が変わっているので、比べられません。今のデータで"
            "両方を測り直してください。"
        )


def require_readable(result: dict) -> None:
    """
    測った結果の形のバージョンを読めるかを確かめる関数

    Parameters
    ----------
    result: dict
        測った結果

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        読めないバージョンの場合
    """
    if result.get("format_version") != MEASUREMENT_VERSION:
        raise ValueError(
            "測った結果の形のバージョンを読めません。アプリを更新するか、測り"
            "直してください。"
        )


def score_distance(gap: float, more: int, less: int, count: int) -> float:
    """
    割合の差が gap だとしたときの, 実際の差のずれの大きさを求める関数

    Parameters
    ----------
    gap: float
        仮に置く差 (-1 から 1)
    more: int
        1 つ目だけが当たった件の数
    less: int
        2 つ目だけが当たった件の数
    count: int
        件の数

    Returns
    ----------
    distance: float
        標準誤差を 1 とした, 実際の差と仮の差のずれ
    """
    # 差が gap のもとで最もありそうな, 2 つ目だけが当たる確率
    inner = -more - less + (2 * count - more + less) * gap
    rest = -less * gap * (1 - gap)
    root = math.sqrt(max(inner * inner - 8 * count * rest, 0.0))
    lost = (root - inner) / (4 * count)

    # ずれを標準誤差で割る
    square = count * (2 * lost + gap * (1 - gap))
    top = more - less - count * gap
    if square <= 0.0:
        return 0.0 if top == 0 else math.copysign(math.inf, top)
    distance = top / math.sqrt(square)

    return distance


def score_ends(more: int, less: int, count: int) -> tuple[float, float]:
    """
    当たり外れを件ごとに比べた, 割合の差の幅を求める関数 (Tango の区間)

    Parameters
    ----------
    more: int
        1 つ目だけが当たった件の数
    less: int
        2 つ目だけが当たった件の数
    count: int
        件の数

    Returns
    ----------
    ends: tuple[float, float]
        幅の両端
    """
    gap = (more - less) / count
    low = crossing(lambda x: score_distance(x, more, less, count)
                   < NORMAL_POINT, -1.0, gap)
    high = crossing(lambda x: score_distance(x, more, less, count)
                    < -NORMAL_POINT, gap, 1.0)

    return low, high


def with_sign_test(
    low: float, high: float, sums: list[float], scale: float
) -> tuple[float, float]:
    """
    符号検定で向きを言い切れなければ, 幅に 0 を含める関数

    食い違う件が少ないと, 差の大きさから求めた幅だけでは言い過ぎるため

    Parameters
    ----------
    low: float
        幅の下の端
    high: float
        幅の上の端
    sums: list[float]
        件かまとまりごとの差
    scale: float
        差の大きさの目安 (丸め誤差を 0 とみなすため)

    Returns
    ----------
    ends: tuple[float, float]
        幅の両端
    """
    # 向きのある差だけを数えた, 半々の二項分布の片側の確率
    more = sum(value > ROUNDING * scale for value in sums)
    less = sum(value < -ROUNDING * scale for value in sums)
    upper, lower = binomial_tails(more, more + less, 0.5)
    if upper >= SIGNIFICANCE:
        low = min(low, 0.0)
    if lower >= SIGNIFICANCE:
        high = max(high, 0.0)

    return low, high


def difference(
    first: dict, second: dict, metric: str, form: str
) -> Interval:
    """
    同じ評価で測った 2 つの結果の差 (1 つ目 - 2 つ目) と幅を求める関数

    両方で測れた件だけを使い, 件ごとに差を取る. 難しい件と易しい件の
    ばらつきが消え, 別々に幅を出すより小さな差まで見分けられる

    Parameters
    ----------
    first: dict
        測った結果
    second: dict
        比べる測った結果
    metric: str
        指標の名前
    form: str
        指標の種類 (METRIC_FORMS)

    Returns
    ----------
    interval: Interval
        差と幅

    Raises
    ----------
    ValueError
        2 つの結果の評価かデータが違うか, まとまりが食い違う場合
    """
    # 同じ評価で測った, 両方で測れた件
    require_same(first, second)
    left, right, _ = common_pairs(first, second, metric)
    common = list(left)
    if not has_total(left) or not has_total(right):
        both = (pairs_of(first["items"], metric, empty=True).keys()
                & pairs_of(second["items"], metric, empty=True).keys())
        return Interval(None, None, None, 0, 0,
                        NO_COUNTED if both else NO_COMMON)
    places = places_of(left, right)

    # それぞれの和の比と, 件ごとの効き方の差. 平方根は後で直す (先に平方根
    # の傾きで近似すると, 誤差が少数の件に集まるときに幅が狭くなるため)
    value, shifts = shifts_of(left, "ratio")
    other, others = shifts_of(right, "ratio")
    gap, count = value - other, len(common)
    sums = group_sums({key: shifts[key] - others[key] for key in common},
                      places)
    groups = len(sums)
    scale = 1.0
    if form == "root" and value + other > 0.0:
        # a - b を √a + √b で割ると √a - √b になる
        scale = 1 / (math.sqrt(value) + math.sqrt(other))
    if groups < 2:
        reason = FEW_ITEMS if count < 2 else FEW_GROUPS
        return Interval(gap * scale, None, None, count, groups, reason)
    error = error_of(sums, count, max(abs(value), abs(other)))
    uneven = any(left[key][1] != right[key][1] for key in common)
    if form != "root" and all(is_hit_or_miss(counted_pairs(pairs))
                              for pairs in (left, right)):
        # (種類を書いていない割合も, 当たり外れなら割合として数える)
        low, high = (
            uneven_gap_ends(left, right, places, gap) if uneven
            else rate_gap_ends(left, right, places, gap, error)
        )
        return Interval(gap, low, high, count, groups)

    # ばらつきの無い差. 件が十分にあって全ての件が同じ数なら, 幅の無い 0
    # (割合は 1 件の差の上限が 1 と決まっているので, 下で幅を出せる)
    same = all(left[key][:2] == right[key][:2] for key in common)
    if error == 0.0 and not same:
        return Interval(gap * scale, None, None, count, groups, SAME_GAP)
    if same and form != "rate":
        if groups >= MIN_METRIC_ROWS:
            return Interval(0.0, 0.0, 0.0, count, groups)
        return Interval(0.0, None, None, count, groups, NO_GAP)

    # ほかの差は平均の幅から (割合の差は -1 から 1)
    down, up = mean_reaches(sums, error)
    if form == "rate":
        if uneven:
            wider = stretches_of(left, right)
            down, up = down * wider[0], up * wider[1]
        share = unseen_share(left, right, places)
        return Interval(gap, max(gap - max(down, share), -1.0),
                        min(gap + max(up, share), 1.0), count, groups)
    interval = Interval(gap * scale, (gap - down) * scale,
                        (gap + up) * scale, count, groups)

    return interval


def counted_pairs(pairs: dict[str, tuple]) -> dict[str, tuple]:
    """
    数えるものの無い件 (分子も分母も 0) を除く関数

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値

    Returns
    ----------
    counted: dict[str, tuple]
        数えるもののある件
    """
    counted = {key: pair for key, pair in pairs.items() if any(pair[:2])}

    return counted


def uneven_gap_ends(
    left: dict[str, tuple], right: dict[str, tuple], places: dict[str, Any],
    gap: float
) -> tuple[float, float]:
    """
    数える件が結果ごとに違う, 当たり外れの割合 (適合率など) の差の幅を
    求める関数

    両方で数えた件, 1 つ目だけで数えた件, 2 つ目だけで数えた件に分けると,
    差は, 重ならない件の割合に重みを掛けた和になる. それぞれの割合の幅を
    組み合わせる (MOVER 法). 2 つの割合の幅を相関で打ち消すと, 割合が 1 に
    近いときに狭くなりすぎるため, 分けてから組み合わせる

    Parameters
    ----------
    left: dict[str, tuple]
        1 つ目の結果の pairs_of の値
    right: dict[str, tuple]
        2 つ目の結果の pairs_of の値 (同じ識別子)
    places: dict[str, Any]
        識別子からまとまり (2 つ以上)
    gap: float
        差

    Returns
    ----------
    ends: tuple[float, float]
        幅の両端 (-1 から 1)
    """
    # 重ならない 3 つの部分と, 差への重み
    both = [key for key in left if left[key][1] and right[key][1]]
    ones = [key for key in left if not right[key][1]]
    twos = [key for key in left if not left[key][1]]
    share = len(both) / (len(both) + len(ones))
    other = len(both) / (len(both) + len(twos))
    middle = {
        key: ((left[key][0] + right[key][0]) / 2, 1.0, left[key][2])
        for key in both
    }
    parts = [
        weighted_part(middle, share - other, places),
        weighted_part({key: left[key] for key in ones}, 1 - share, places),
        weighted_part({key: right[key] for key in twos}, other - 1, places),
        mixed_part(left, right, places),
    ]

    # 両方で数えた件の当たり外れが食い違う指標では, その差の分も足す
    # (適合率では, 同じ件の正解は同じなので食い違わない)
    gaps = {key: left[key][0] - right[key][0] for key in both}
    weight = (share + other) / 2
    if any(gaps.values()):
        pairs = ({key: left[key] for key in both},
                 {key: right[key] for key in both})
        inner = {key: places[key] for key in both}
        center = math.fsum(gaps.values()) / len(both)
        sums = group_sums(gaps, inner)
        low, high = -1.0, 1.0
        if len(sums) > 1:
            shifts = {key: value - center for key, value in gaps.items()}
            low, high = rate_gap_ends(*pairs, inner, center, error_of(
                group_sums(shifts, inner), len(both), 1.0
            ))
        parts.append((
            weight * (center - low), weight * (high - center),
            totals_of({key: weight * (value - center)
                       for key, value in gaps.items()}, places)
        ))

    # 片方だけで数えた件が少ないときは, まだ見ていない件の分も足す. 差を
    # いちばん動かす当たり外れだったとみなす
    for own, alone, others, sign in ((left, ones, twos, 1),
                                     (right, twos, ones, -1)):
        counted = counted_pairs(own)
        rate = math.fsum(pair[0] for pair in counted.values()) / len(counted)
        extra = unseen_count(alone, others, places) / len(counted)
        down, up = extra * rate, extra * (1 - rate)
        parts.append((down, up, {}) if sign > 0 else (up, down, {}))
    halves = (joined_half([(low, sums) for low, _, sums in parts]),
              joined_half([(high, sums) for _, high, sums in parts]))
    ends = max(gap - halves[0], -1.0), min(gap + halves[1], 1.0)

    return ends


def unseen_count(
    alone: list[str], others: list[str], places: dict[str, Any]
) -> float:
    """
    片方だけで数えた件のうち, まだ見ていない件の数を多めに見積もる関数

    評価のデータを取り直すと, 片方だけで数える件は 0 件から数件に増えうる.
    見た件が少ないと, その分が幅に入らないため

    Parameters
    ----------
    alone: list[str]
        片方だけで数えた件の識別子
    others: list[str]
        もう片方だけで数えた件の識別子 (alone が空なら 1 件以上)
    places: dict[str, Any]
        全ての件の識別子からまとまり

    Returns
    ----------
    unseen: float
        件の数. 片方だけで数えた件のあるまとまりが FEW_MISMATCHES 以上
        なら 0
    """
    groups = len(set(places.values()))
    seen = len({places[key] for key in alone})
    if seen >= FEW_MISMATCHES:
        return 0.0

    # まとまりの数の上の端までを, 1 つのまとまりの件の数で件に直す. 0 件なら
    # もう片方だけで数えた件から見積もる. まとまりの全ての件が片方だけに
    # なるとみなすと, はっきりした差まで言えなくなるため
    size = (len(alone) / seen if seen
            else len(others) / len({places[key] for key in others}))
    unseen = (rate_ends(seen / groups, groups)[1] * groups - seen) * size

    return unseen


def weighted_part(
    pairs: dict[str, tuple], weight: float, places: dict[str, Any]
) -> tuple[float, float, dict[Any, float]]:
    """
    1 つの部分の割合に重みを掛けた数の, 下側と上側の幅を求める関数

    Parameters
    ----------
    pairs: dict[str, tuple]
        その部分の pairs_of の値 (分母は全て 1. 無ければ空)
    weight: float
        差への重み (負なら, 割合が上がると差が下がる)
    places: dict[str, Any]
        識別子からまとまり

    Returns
    ----------
    part: tuple[float, float, dict[Any, float]]
        下側の幅, 上側の幅と, まとまりごとの効き方の和
    """
    if not pairs or weight == 0.0:
        return 0.0, 0.0, {}
    interval = interval_of(pairs, "rate")
    rate = math.fsum(pair[0] for pair in pairs.values()) / len(pairs)
    # 件かまとまりが 1 つだけなら, 0 から 1 のどこでもありうる
    low = 0.0 if interval.low is None else interval.low
    high = 1.0 if interval.high is None else interval.high
    down, up = abs(weight) * (rate - low), abs(weight) * (high - rate)
    if weight < 0:
        down, up = up, down
    part = (down, up, totals_of(
        {key: weight * (pair[0] - rate) for key, pair in pairs.items()},
        places
    ))

    return part


def mixed_part(
    left: dict[str, tuple], right: dict[str, tuple], places: dict[str, Any]
) -> tuple[float, float, dict[Any, float]]:
    """
    両方で数えた件と片方だけで数えた件の混ざり方が, 評価のデータを取り直す
    と変わる分の, 差の幅を求める関数

    両方で数えた件と片方だけで数えた件で当たりやすさが違うと, 混ざり方が
    変わるだけで差が動くため

    Parameters
    ----------
    left: dict[str, tuple]
        1 つ目の結果の pairs_of の値
    right: dict[str, tuple]
        2 つ目の結果の pairs_of の値 (同じ識別子)
    places: dict[str, Any]
        識別子からまとまり (2 つ以上)

    Returns
    ----------
    part: tuple[float, float, dict[Any, float]]
        下側の幅, 上側の幅と, まとまりごとの効き方の和
    """
    # 件の当たり外れを, その件がある部分の割合に置き換えると, 混ざり方の
    # 効き方だけが残る
    shifts = dict.fromkeys(left, 0.0)
    for own, rest, sign in ((left, right, 1.0), (right, left, -1.0)):
        rates = {}
        for alone in (False, True):
            hits = [own[key][0] for key in own
                    if own[key][1] and (rest[key][1] == 0) == alone]
            rates[alone] = math.fsum(hits) / len(hits) if hits else 0.0
        leveled = {
            key: (rates[rest[key][1] == 0] if pair[1] else 0.0, *pair[1:])
            for key, pair in own.items()
        }
        for key, shift in shifts_of(leveled, "rate")[1].items():
            shifts[key] += sign * shift / len(left)
    totals = totals_of(shifts, places)
    half = (t_point(len(totals) - 1)
            * error_of(list(totals.values()), 1, 1.0))
    part = half, half, totals

    return part


def joined_half(parts: list[tuple[float, dict[Any, float]]]) -> float:
    """
    部分ごとの幅を, 和の幅に組み合わせる関数

    同じまとまりの件が 2 つの部分に分かれて同じ向きに動くときは, その分
    だけ広げる. 逆の向きに動いて打ち消す分は, まとまりが少ないと当てに
    ならないので, 幅を狭めるのには使わない

    Parameters
    ----------
    parts: list[tuple[float, dict[Any, float]]]
        部分ごとの, 片側の幅とまとまりごとの効き方の和

    Returns
    ----------
    half: float
        和の片側の幅
    """
    square = math.fsum(width * width for width, _ in parts)
    for index, (width, totals) in enumerate(parts):
        for other, others in parts[index + 1:]:
            size = math.sqrt(
                math.fsum(value * value for value in totals.values())
                * math.fsum(value * value for value in others.values())
            )
            together = math.fsum(
                value * others.get(place, 0.0)
                for place, value in totals.items()
            )
            if size > 0.0 and together > 0.0:
                square += 2 * min(together / size, 1.0) * width * other
    half = math.sqrt(square)

    return half


def stretches_of(
    left: dict[str, tuple], right: dict[str, tuple]
) -> tuple[float, float]:
    """
    数える件が結果ごとに違う割合の差で, 差のばらつきから出した幅を何倍に
    広げるかを求める関数

    割合が 0 か 1 に近いと, 割合の幅は, ばらつきから出した幅より広い. その
    広がり方の大きいほうを, 差の幅にも使う

    Parameters
    ----------
    left: dict[str, tuple]
        1 つ目の結果の pairs_of の値
    right: dict[str, tuple]
        2 つ目の結果の pairs_of の値 (同じ識別子)

    Returns
    ----------
    stretches: tuple[float, float]
        下側と上側の倍率 (1 以上)
    """
    down, up = [1.0], [1.0]
    for pairs, turned in ((left, False), (right, True)):
        counted = counted_pairs(pairs)
        interval = interval_of(counted, "rate")
        if interval.low is None or interval.high is None:
            continue
        sums = group_sums(shifts_of(counted, "rate")[1], places_of(counted))
        half = t_point(len(sums) - 1) * error_of(sums, len(counted), 1.0)
        if half == 0.0:
            continue
        lower = (interval.value - interval.low) / half
        upper = (interval.high - interval.value) / half
        down.append(upper if turned else lower)
        up.append(lower if turned else upper)
    stretches = max(down), max(up)

    return stretches


def unseen_share(
    left: dict[str, tuple], right: dict[str, tuple], places: dict[str, Any]
) -> float:
    """
    まだ見ていない食い違いの割合を, 多めに見積もる関数

    食い違う件が少ないと, 差のばらつきから出した幅は狭すぎる. 食い違う
    割合の信頼区間の上の端までを, 幅の下限にする

    Parameters
    ----------
    left: dict[str, tuple]
        1 つ目の結果の pairs_of の値
    right: dict[str, tuple]
        2 つ目の結果の pairs_of の値 (同じ識別子)
    places: dict[str, Any]
        識別子からまとまり (2 つ以上)

    Returns
    ----------
    share: float
        食い違う件 (まとまりがあればまとまり) が FEW_MISMATCHES 以上なら 0
    """
    # 食い違う件のあるまとまり (片方だけで数えた件も食い違いとみなす)
    groups = len(set(places.values()))
    found = {places[key] for key in left
             if left[key][1] == 0 or right[key][1] == 0
             or abs(left[key][0] / left[key][1]
                    - right[key][0] / right[key][1]) > ROUNDING}
    if len(found) >= FEW_MISMATCHES:
        return 0.0
    seen = len(found) / groups
    share = rate_ends(seen, groups)[1] - seen

    return share


def rate_gap_ends(
    left: dict[str, tuple], right: dict[str, tuple], places: dict[str, Any],
    gap: float, error: float
) -> tuple[float, float]:
    """
    当たり外れの割合の差の幅を求める関数

    Parameters
    ----------
    left: dict[str, tuple]
        1 つ目の結果の pairs_of の値 (全ての件が当たりか外れ)
    right: dict[str, tuple]
        2 つ目の結果の pairs_of の値 (同じ識別子)
    places: dict[str, Any]
        識別子からまとまり (2 つ以上)
    gap: float
        差
    error: float
        まとまりで数えた差の標準誤差

    Returns
    ----------
    ends: tuple[float, float]
        幅の両端 (-1 から 1)
    """
    # 1 件ごとの当たり外れの差を, まとまりごとに足す
    gaps = {key: left[key][0] - right[key][0] for key in left}
    sums = group_sums(gaps, places)
    groups = len(sums)

    # ばらばらの件は, 食い違った件の数から
    if groups == len(left):
        more = sum(value > 0 for value in gaps.values())
        less = sum(value < 0 for value in gaps.values())
        low, high = score_ends(more, less, groups)
    else:
        # まとまりのある件は t 分布から. 食い違いを 1 つも見ない確率が
        # 5% になる割合より狭くはしない
        half = max(t_point(groups - 1) * error,
                   1 - SIGNIFICANCE ** (1 / groups))
        low, high = max(gap - half, -1.0), min(gap + half, 1.0)
    ends = with_sign_test(low, high, sums, 1.0)

    return ends


def clean_values(given: Any, entries: list[dict], name: str) -> dict:
    """
    1 件の指標ごとの分子と分母の形をそろえる関数

    Parameters
    ----------
    given: Any
        指標の名前から [分子, 分母]
    entries: list[dict]
        評価の主な項目としきい値
    name: str
        件の識別子 (エラーの文に入れる)

    Returns
    ----------
    values: dict
        指標の名前から [分子, 分母]. 測れなかった指標は None

    Raises
    ----------
    ValueError
        組でないか, 数が有限でないか, 分母が負か, 割合が 0 から 1 に
        入らないか, 比でない指標で分母だけが 0 の場合
    """
    values: dict[str, Optional[list[float]]] = {}
    for entry in entries:
        metric = entry["name"]
        pair = given.get(metric) if isinstance(given, dict) else None
        if pair is None:
            values[metric] = None
            continue
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or not all(is_finite(part) for part in pair)
                or pair[1] < 0):
            raise ValueError(
                f"識別子 {name} の {metric} は、有限の数の分子と 0 以上の"
                "分母の組にしてください。"
            )
        top, under = float(pair[0]), float(pair[1])
        # 和の比は, 正解が空の件の誤り (無い区間を答えたなど) も数える
        if entry["form"] != "ratio" and under == 0 and top != 0:
            raise ValueError(
                f"識別子 {name} の {metric} は、分母が 0 なら分子も 0 に"
                "してください。"
            )
        if entry["form"] == "rate":
            # 小数の計算でわずかにはみ出した数は, 端に戻す
            slack = ROUNDING * under
            if not -slack <= top <= under + slack:
                raise ValueError(
                    f"識別子 {name} の {metric} は割合なので、分子を 0 から"
                    "分母までの数にしてください。"
                )
            top = min(max(top, 0.0), under)
        values[metric] = [top, under]

    return values


def clean_items(items: Any, entries: list[dict]) -> list[dict]:
    """
    1 件ごとの数の形をそろえる関数

    Parameters
    ----------
    items: Any
        1 件ごとの数. 項目は次のとおり
        - id: 件の識別子 (文字). 別々に測った結果を件ごとに合わせるので,
          評価のデータの中の位置か, データが持つ識別子から決める. 測れた
          件だけに番号を振ると, 別の件どうしを比べてしまう
        - groups: まとまりの種類の名前から値 (人, 期間など. 無くてよい).
          全ての件で同じ 1 種類だけ数えられる. 値が None の件は, どの
          まとまりにも入らない 1 件として数える
        - at: 件の時刻 (ISO 8601 の文字. 無くてよい)
        - values: 指標の名前から [分子, 分母]. 測れなかった指標は None
    entries: list[dict]
        評価の主な項目としきい値. ほかの指標は落とす

    Returns
    ----------
    cleaned: list[dict]
        形をそろえた 1 件ごとの数

    Raises
    ----------
    ValueError
        知らない項目があるか, 識別子が無いか重なるか, まとまりが 2 種類
        以上あるか, 時刻か数の形が違う場合
    """
    if not isinstance(items, list):
        raise ValueError("1 件ごとの数は並びで渡してください。")
    cleaned: list[dict] = []
    seen: set[str] = set()
    kinds: set[str] = set()
    for item in items:
        # 識別子
        name = item.get("id") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("1 件ごとの数に、識別子 (id) の文字がありません。")
        if name in seen:
            raise ValueError(f"識別子 {name} の件が 2 つ以上あります。")
        seen.add(name)
        extra = sorted(set(item) - {"id", "groups", "at", "values"})
        if extra:
            raise ValueError(
                f"識別子 {name} の件に、知らない項目 {extra[0]} があります。"
            )

        # まとまり (2 種類以上をまとめて数える式はまだ無い)
        groups = item.get("groups") or {}
        kinds.update(map(str, groups if isinstance(groups, dict) else ()))
        if not isinstance(groups, dict) or len(kinds) > 1:
            raise ValueError(
                f"識別子 {name} の件のまとまりは、ほかの件と同じ 1 種類だけ"
                "にしてください。"
            )
        at = item.get("at")
        if at is not None and not isinstance(at, str):
            raise ValueError(
                f"識別子 {name} の件の時刻 (at) は、文字にしてください。"
            )
        cleaned.append({
            "id": name,
            "groups": {str(key): str(value) for key, value in groups.items()
                       if value is not None},
            "at": at,
            "values": clean_values(item.get("values"), entries, name),
        })

    return cleaned


def clean_left_out(left_out: Optional[dict]) -> dict[str, int]:
    """
    数えなかった件の数の形をそろえる関数

    Parameters
    ----------
    left_out: Optional[dict]
        理由 (LEFT_OUT_NAMES のキー) から件の数

    Returns
    ----------
    cleaned: dict[str, int]
        全ての理由から件の数 (無い理由は 0)

    Raises
    ----------
    ValueError
        知らない理由か, 0 以上の整数でない数の場合
    """
    given = left_out or {}
    for key, count in given.items():
        if (key not in LEFT_OUT_NAMES or not isinstance(count, int)
                or isinstance(count, bool) or count < 0):
            raise ValueError(
                f"数えなかった件 {key} は、決まった理由と 0 以上の整数にして"
                "ください。"
            )
    cleaned = {key: given.get(key, 0) for key in LEFT_OUT_NAMES}

    return cleaned


def measured(
    evaluation: dict, subject: dict, items: list[dict], unit: str,
    measured_at: str, data_version: str, left_out: Optional[dict] = None,
    learned_checked: Optional[bool] = None, unknown_labels: int = 0
) -> dict:
    """
    測った結果のファイルの中身を作る関数

    Parameters
    ----------
    evaluation: dict
        評価 (theme_of の evaluation)
    subject: dict
        測ったもの (推論パッケージの印や名前. 中身は推論の段階が決める)
    items: list[dict]
        1 件ごとの数 (clean_items の引数の形)
    unit: str
        数えた単位の名前 (行, 件, 回など)
    measured_at: str
        測った時刻 (ISO 8601)
    data_version: str
        評価のデータの中身の印 (ハッシュ値など). 同じ場所のデータが
        変わったときに, 違うデータの結果どうしを比べないため
    left_out: Optional[dict] = None
        数えなかった件の, 理由 (LEFT_OUT_NAMES のキー) から数
    learned_checked: Optional[bool] = None
        学習に使った件が混ざっていないかを照らし合わせられたか. 学習しない
        やり方 (今のやり方など) は None
    unknown_labels: int = 0
        正解が学習のときに無い種類だったので, 外れとして数えた件の数

    Returns
    ----------
    result: dict
        format_version, evaluation, data_version, subject, unit,
        measured_at, left_out, learned_checked, unknown_labels, metrics
        (項目ごとの name, better, form, line, guard と値と幅. 先頭が主な
        項目), items

    Raises
    ----------
    ValueError
        評価か, 1 件ごとの数か, データの印か, 件の数の形が違う場合
    """
    if not has_evaluation_shape(evaluation):
        raise ValueError("評価の形が違うので、測った結果を作れません。")
    if not isinstance(data_version, str) or not data_version:
        raise ValueError("評価のデータの中身の印 (data_version) が必要です。")
    if learned_checked is not None and not isinstance(learned_checked, bool):
        raise ValueError(
            "学習に使った件を照らし合わせられたか (learned_checked) は、"
            "真偽値か None にしてください。"
        )
    if (not isinstance(unknown_labels, int)
            or isinstance(unknown_labels, bool) or unknown_labels < 0):
        raise ValueError(
            "学習のときに無い種類が正解の件の数 (unknown_labels) は、0 以上の"
            "整数にしてください。"
        )

    # 主な項目としきい値
    normalized = normalized_evaluation(evaluation)
    entries = [normalized["metric"], *normalized["guards"]]
    cleaned = clean_items(items, entries)
    metrics = [
        {"name": entry["name"], "better": entry["better"],
         "form": entry["form"], "guard": index > 0,
         "line": entry["line"] if index > 0 else None,
         **asdict(summarize(cleaned, entry["name"], entry["form"]))}
        for index, entry in enumerate(entries)
    ]
    result = {
        "format_version": MEASUREMENT_VERSION,
        "evaluation": {**normalized,
                       "version": evaluation_version(evaluation)},
        "data_version": data_version, "subject": dict(subject),
        "unit": unit, "measured_at": measured_at,
        "left_out": clean_left_out(left_out),
        "learned_checked": learned_checked,
        "unknown_labels": unknown_labels, "metrics": metrics,
        "items": cleaned,
    }

    return result
