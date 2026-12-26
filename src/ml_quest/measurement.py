"""
評価で測った結果の形と, 数の幅

推論の段階が, 推論パッケージを評価にかけて 1 件ごとの数を作り, ここで
まとめる. 指標は「分子の和 ÷ 分母の和」で表せるものだけを扱い, 1 件ごとに
分子と分母を残す. 後から足したモデルとの差を, 同じ件どうしで数えるため.

幅は 90% の信頼区間にする. 片側 5% の検定と同じ境になり, 学習の結果の
判定 (verdict の SIGNIFICANCE) とそろうため
"""

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

from ml_quest.questions import METRICS
from ml_quest.theme import evaluation_version, has_evaluation_shape, is_finite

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

# 片側の確率の境 (全ての件で差が 0 のときの幅に使う)
TAIL = 0.05

# 平均の平方根にする指標 (1 件ごとの数は 2 乗の誤差)
ROOT_METRICS = ("rmse",)

# 0 から 1 の割合になりうる指標 (指標の表の範囲が 0 から 1). 誤差の指標の
# 数がたまたま全て 0 か 1 でも, 当たり外れの割合と取り違えないため
RATE_METRICS = tuple(dict.fromkeys(
    row["value"] for row in METRICS
    if row.get("range") == {"low": 0, "high": 1}
))

# 幅を出せない理由
NO_ITEMS = "測れた件がありません。"
FEW_ITEMS = "測れた件が 1 件だけなので、数の幅を出せません。"
FEW_GROUPS = "同じまとまりの件しか無いので、数の幅を出せません。"
NO_SPREAD = "全ての件で同じ数なので、数の幅を出せません。"
NO_DENOMINATOR = "分母の和が 0 なので、数を出せません。"
NO_COMMON = "2 つのモデルで共通して測れた件がありません。"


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


def pairs_of(items: list[dict], metric: str) -> dict[str, tuple]:
    """
    1 件ごとの数から, 指標の分子と分母を識別子で引ける形にする関数

    Parameters
    ----------
    items: list[dict]
        1 件ごとの数 (id, group, values)
    metric: str
        指標の名前

    Returns
    ----------
    pairs: dict[str, tuple]
        識別子から (分子, 分母, まとまり). まとまりが無ければ識別子.
        その指標を測れなかった件は入れない
    """
    pairs: dict[str, tuple] = {}
    for item in items:
        value = (item.get("values") or {}).get(metric)
        if value is None:
            continue
        group = item.get("group")
        # まとまりの無い件が, 同じ名前のまとまりに入らないように分ける
        place = ("item", item["id"]) if group is None else ("group", group)
        pairs[item["id"]] = (float(value[0]), float(value[1]), place)

    return pairs


def shifts_of(
    pairs: dict[str, tuple], metric: str
) -> tuple[Optional[float], dict[str, float]]:
    """
    指標の値と, 1 件ごとの値への効き方を求める関数

    「分子の和 ÷ 分母の和」を 1 次の式で近似し, 1 件が値をどれだけ動かすか
    に分ける. 平均の平方根にする指標は, 平方根の傾きも掛ける

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値
    metric: str
        指標の名前

    Returns
    ----------
    result: tuple[Optional[float], dict[str, float]]
        値と, 識別子から効き方. 分母の和が 0 なら値は None
    """
    # 和の比
    bottom = math.fsum(pair[1] for pair in pairs.values())
    if not pairs or bottom <= 0:
        return None, {}
    ratio = math.fsum(pair[0] for pair in pairs.values()) / bottom
    mean = bottom / len(pairs)

    # 平均の平方根にする指標の値と傾き (0 では傾きが無いので効き方も 0)
    value, slope = ratio, 1.0
    if metric in ROOT_METRICS:
        value = math.sqrt(max(ratio, 0.0))
        slope = 0.5 / value if value > 0 else 0.0
    shifts = {
        key: slope * (top - ratio * under) / mean
        for key, (top, under, _) in pairs.items()
    }

    return value, shifts


def half_width(
    shifts: dict[str, float], places: dict[str, Any]
) -> tuple[Optional[float], int, Optional[str]]:
    """
    1 件ごとの効き方から, 幅の半分を求める関数

    同じまとまり (同じ人の行など) の件は足してから数える. 似た件を別々に
    数えると, 幅が実際より狭くなるため

    Parameters
    ----------
    shifts: dict[str, float]
        識別子から効き方
    places: dict[str, Any]
        識別子からまとまり

    Returns
    ----------
    result: tuple[Optional[float], int, Optional[str]]
        幅の半分, まとまりの数, 出せない理由
    """
    # まとまりごとの和
    sums: dict[Any, float] = {}
    for key, shift in shifts.items():
        sums[places[key]] = sums.get(places[key], 0.0) + shift
    groups = len(sums)
    if groups < 2:
        reason = FEW_ITEMS if len(shifts) < 2 else FEW_GROUPS
        return None, groups, reason

    # 平均の標準誤差と t 分布の点
    square = math.fsum(value * value for value in sums.values())
    error = math.sqrt(square * groups / (groups - 1)) / len(shifts)
    half = t_point(groups - 1) * error

    return half, groups, None


def is_rate(pairs: dict[str, tuple], metric: str) -> bool:
    """
    1 件が当たりか外れかだけの割合かを返す関数

    Parameters
    ----------
    pairs: dict[str, tuple]
        pairs_of の値
    metric: str
        指標の名前

    Returns
    ----------
    rate: bool
        RATE_METRICS の指標で, 全ての件で分母が 1, 分子が 0 か 1 か
    """
    rate = metric in RATE_METRICS and bool(pairs) and all(
        under == 1.0 and top in (0.0, 1.0) for top, under, _ in pairs.values()
    )

    return rate


def rate_interval(value: float, count: int) -> tuple[float, float]:
    """
    割合の幅を Wilson の式で求める関数

    全て当たりか全て外れでも幅が 0 にならない. 5 件が全て当たっただけで
    言い切らないため

    Parameters
    ----------
    value: float
        割合 (0 から 1)
    count: int
        件の数 (1 以上)

    Returns
    ----------
    ends: tuple[float, float]
        幅の両端
    """
    square = NORMAL_POINT ** 2
    under = 1 + square / count
    center = (value + square / (2 * count)) / under
    half = NORMAL_POINT / under * math.sqrt(
        value * (1 - value) / count + square / (4 * count ** 2)
    )
    ends = (max(0.0, center - half), min(1.0, center + half))

    return ends


def summarize(items: list[dict], metric: str) -> Interval:
    """
    1 件ごとの数から, 指標の値と幅を求める関数

    Parameters
    ----------
    items: list[dict]
        1 件ごとの数 (id, group, values)
    metric: str
        指標の名前

    Returns
    ----------
    interval: Interval
        値と幅
    """
    # 値
    pairs = pairs_of(items, metric)
    if not pairs:
        return Interval(None, None, None, 0, 0, NO_ITEMS)
    value, shifts = shifts_of(pairs, metric)
    places = {key: pair[2] for key, pair in pairs.items()}
    count, groups = len(pairs), len(set(places.values()))
    if value is None:
        return Interval(None, None, None, count, groups, NO_DENOMINATOR)

    # まとまりの無い割合は Wilson の式
    if is_rate(pairs, metric) and groups == count:
        low, high = rate_interval(value, count)
        return Interval(value, low, high, count, groups)

    # ほかは効き方のばらつきから. 平均の平方根は, 外れた件が上に偏るので
    # 比で幅を取る (差で取ると, 件が少ないときに上の端が低すぎる)
    half, groups, reason = half_width(shifts, places)
    if half is None or half == 0.0:
        return Interval(value, None, None, count, groups,
                        reason or NO_SPREAD)
    low, high = value - half, value + half
    if metric in ROOT_METRICS:
        scale = math.exp(half / value)
        low, high = value / scale, value * scale
    interval = Interval(value, low, high, count, groups)

    return interval


def require_same(first: dict, second: dict) -> None:
    """
    2 つの結果が同じ評価で測ったものかを確かめる関数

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
        評価のバージョンが違う場合
    """
    if first["evaluation"]["version"] != second["evaluation"]["version"]:
        raise ValueError(
            "違う評価で測った結果は比べられません。同じ評価で測り直してください。"
        )


def difference(first: dict, second: dict, metric: str) -> Interval:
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

    Returns
    ----------
    interval: Interval
        差と幅

    Raises
    ----------
    ValueError
        2 つの結果の評価のバージョンが違う場合
    """
    # 同じ評価で測った, 両方で測れた件
    require_same(first, second)
    left = pairs_of(first["items"], metric)
    right = pairs_of(second["items"], metric)
    common = [key for key in left if key in right]
    if not common:
        return Interval(None, None, None, 0, 0, NO_COMMON)
    left = {key: left[key] for key in common}
    right = {key: right[key] for key in common}
    places = {key: left[key][2] for key in common}
    count, groups = len(common), len(set(places.values()))

    # それぞれの値と, 件ごとの効き方の差
    value, shifts = shifts_of(left, metric)
    other, others = shifts_of(right, metric)
    if value is None or other is None:
        return Interval(None, None, None, count, groups, NO_DENOMINATOR)
    gap = value - other
    half, groups, reason = half_width(
        {key: shifts[key] - others[key] for key in common}, places
    )

    # 割合で全ての件の差が同じなら, 違う差の件を 1 件も見ない確率が 5% に
    # なる割合までを幅にする
    if (half == 0.0 and is_rate(left, metric)
            and is_rate(right, metric)):
        half = 1 - TAIL ** (1 / groups)
    if half is None or half == 0.0:
        return Interval(gap, None, None, count, groups, reason or NO_SPREAD)
    interval = Interval(gap, gap - half, gap + half, count, groups)

    return interval


def clean_items(items: Any, metrics: list[str]) -> list[dict]:
    """
    1 件ごとの数の形をそろえる関数

    Parameters
    ----------
    items: Any
        1 件ごとの数. id (文字), group (まとまり. 無くてよい), values
        (指標の名前から [分子, 分母]. 測れなかった指標は None)
    metrics: list[str]
        評価の項目の名前. ほかの指標は落とす

    Returns
    ----------
    cleaned: list[dict]
        形をそろえた 1 件ごとの数

    Raises
    ----------
    ValueError
        識別子が無いか重なるか, 数が有限でないか, 分母が負の場合
    """
    if not isinstance(items, list):
        raise ValueError("1 件ごとの数は並びで渡してください。")
    cleaned: list[dict] = []
    seen: set[str] = set()
    for item in items:
        # 識別子 (2 つの結果を件ごとに合わせるので, 重なりを断る)
        name = item.get("id") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("1 件ごとの数に、識別子 (id) の文字がありません。")
        if name in seen:
            raise ValueError(f"識別子 {name} の件が 2 つ以上あります。")
        seen.add(name)

        # 指標ごとの分子と分母
        given = item.get("values")
        values: dict[str, Optional[list[float]]] = {}
        for metric in metrics:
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
            values[metric] = [float(pair[0]), float(pair[1])]
        group = item.get("group")
        cleaned.append({"id": name,
                        "group": None if group is None else str(group),
                        "values": values})

    return cleaned


def measured(
    evaluation: dict, subject: dict, items: list[dict], unit: str,
    measured_at: str, left_out: Optional[dict] = None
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
    left_out: Optional[dict] = None
        数えなかった件の, 理由の名前から数 (予測できなかった件, 学習に
        使った件など)

    Returns
    ----------
    result: dict
        format_version, evaluation, subject, unit, measured_at, left_out,
        metrics (項目ごとの name, better, line, guard と値と幅), items

    Raises
    ----------
    ValueError
        評価か 1 件ごとの数の形が違う場合
    """
    if not has_evaluation_shape(evaluation):
        raise ValueError("評価の形が違うので、測った結果を作れません。")

    # 主な項目と守る線
    entries = [(evaluation["metric"], False)] + [
        (guard, True) for guard in evaluation.get("guards") or []
    ]
    names = list(dict.fromkeys(entry["name"] for entry, _ in entries))
    cleaned = clean_items(items, names)
    metrics = [
        {"name": entry["name"], "better": entry["better"],
         "line": entry.get("line") if guard else None, "guard": guard,
         **asdict(summarize(cleaned, entry["name"]))}
        for entry, guard in entries
    ]
    result = {
        "format_version": MEASUREMENT_VERSION,
        "evaluation": {**copy.deepcopy(evaluation),
                       "version": evaluation_version(evaluation)},
        "subject": copy.deepcopy(subject), "unit": unit,
        "measured_at": measured_at, "left_out": dict(left_out or {}),
        "metrics": metrics, "items": cleaned,
    }

    return result
