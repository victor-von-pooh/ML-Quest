"""
効果の見積もりの Qini 係数の, 95 % 信頼区間

表の行をブートストラップで選び直して Qini 係数を数え, 信頼区間が無作為に配る場合
(0) を含むかで, 差が偶然でも起きる大きさかを決める. 曲線の決まりは ML-Found と
ML-Inference の qini_coefficient と同じにし, 選び直し方, 乱数の種, 返す形は
ML-Provide が渡した表を数え直すときと同じにする (同じ表なら同じ信頼区間になる
ように)
"""

from typing import Any, Optional

import numpy as np

# 選び直す回数, 信頼区間の水準, 乱数の種 (同じ表なら同じ信頼区間になるように
# 固定). 回数は行の数 × 回数が CELLS を超えない数にし, MIN_DRAWS 回を選び直せ
# ない大きい表は正規近似の区間にする (そのときも選び直しは NORMAL_DRAWS 回より
# 減らさない)
DRAWS = 1000
MIN_DRAWS = 200
NORMAL_DRAWS = 50
CELLS = 20_000_000
LEVEL = 0.95
SEED = 0

# 正規近似の区間の幅 (標準偏差の何倍か. 95 % の両側)
NORMAL_Z = 1.959963984540054

# 一度に選び直す行の数の上限 (行の数 × 回数の配列の大きさを抑えるため)
CHUNK_CELLS = 2_000_000


def tie_groups(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """
    行ごとの, 値の高い順の同点のまとまりの番号を返す関数

    Parameters
    ----------
    scores: np.ndarray
        並べる値 (float64)

    Returns
    ----------
    found: tuple[np.ndarray, int]
        行ごとのまとまりの番号 (高い方から 0, 1, ...) と, まとまりの数
    """
    values, groups = np.unique(-scores, return_inverse=True)
    found = (groups.reshape(-1), len(values))

    return found


def stacked_sums(
    keys: np.ndarray, size: int, count: int,
    weights: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    選び直しごとに, まとまりごとの和を上位から積み上げる関数

    Parameters
    ----------
    keys: np.ndarray
        選び直した行のまとまりの番号に, 選び直しの番号 × count を足した値
    size: int
        選び直しの数
    count: int
        まとまりの数
    weights: Optional[np.ndarray] = None
        足す値 (None なら行の数)

    Returns
    ----------
    sums: np.ndarray
        積み上げた和 (選び直しの数 × まとまりの数)
    """
    found = np.bincount(keys, weights=weights, minlength=size * count)
    sums = np.cumsum(found.reshape(size, count), axis=1)

    return sums


def curve_parts(
    keys: np.ndarray, size: int, count: int, treated: np.ndarray,
    result: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    選び直しごとの, Qini の曲線の下の面積と終わりの値を求める関数

    Parameters
    ----------
    keys: np.ndarray
        選び直した行のまとまりの番号に, 選び直しの番号 × count を足した値
    size: int
        選び直しの数
    count: int
        まとまりの数
    treated: np.ndarray
        選び直した行の処置 (処置群なら 1, 対照群なら 0)
    result: np.ndarray
        選び直した行の結果

    Returns
    ----------
    parts: tuple[np.ndarray, np.ndarray]
        選び直しごとの曲線の下の面積と, 曲線の終わりの値
    """
    # 上位の行の, グループごとの数と結果の和
    rows = stacked_sums(keys, size, count).astype(np.float64)
    n_t = stacked_sums(keys, size, count, treated)
    y_t = stacked_sums(keys, size, count, treated * result)
    n_c = rows - n_t
    y_c = stacked_sums(keys, size, count, result) - y_t

    # 曲線の値 (対照群の行が無い間は処置群の和) と, (0, 0) から始めた台形の面積
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    values = np.where(n_c > 0, y_t - y_c * ratio, y_t)
    zero = np.zeros((size, 1))
    rows = np.hstack([zero, rows])
    values = np.hstack([zero, values])
    area = ((values[:, 1:] + values[:, :-1]) / 2 * np.diff(rows, axis=1)).sum(
        axis=1
    )
    parts = (area, values[:, -1])

    return parts


def resampled_qini(
    scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
    picked: np.ndarray
) -> np.ndarray:
    """
    選び直した行ごとの Qini 係数を求める関数

    Parameters
    ----------
    scores: np.ndarray
        行ごとの効果の見積もり (float64)
    treatment: np.ndarray
        処置群なら 1, 対照群なら 0 (float64)
    outcome: np.ndarray
        結果 (float64)
    picked: np.ndarray
        選び直した行の位置 (選び直しの数 × 行の数)

    Returns
    ----------
    coefficients: np.ndarray
        選び直しごとの (A − B) / (P − B) (A, B, P は見積もりの並び, 無作為の
        直線, 理想の並びの面積). P − B が 0 なら 0
    """
    size, rows = picked.shape
    treated = treatment[picked].ravel()
    result = outcome[picked].ravel()
    offsets = np.arange(size)[:, None]

    # 見積もりの並び, 無作為の直線, 理想の並びの面積
    groups, count = tie_groups(scores)
    area, last = curve_parts(
        (groups[picked] + offsets * count).ravel(), size, count, treated,
        result
    )
    random = rows * last / 2
    groups, count = tie_groups(np.where(treatment == 1, outcome, -outcome))
    ideal, _ = curve_parts(
        (groups[picked] + offsets * count).ravel(), size, count, treated,
        result
    )
    denominator = ideal - random
    safe = np.where(denominator == 0, 1.0, denominator)
    coefficients = np.where(denominator == 0, 0.0, (area - random) / safe)

    return coefficients


def qini_value(
    scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray
) -> float:
    """
    表の全ての行の Qini 係数を求める関数

    Parameters
    ----------
    scores: np.ndarray
        行ごとの効果の見積もり (float64)
    treatment: np.ndarray
        処置群なら 1, 対照群なら 0 (float64)
    outcome: np.ndarray
        結果 (float64)

    Returns
    ----------
    value: float
        Qini 係数
    """
    every = np.arange(len(scores))[None, :]
    value = float(resampled_qini(scores, treatment, outcome, every)[0])

    return value


def qini_interval(
    scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
    seed: int = SEED
) -> dict[str, Any]:
    """
    Qini 係数の信頼区間をブートストラップで求める関数

    Parameters
    ----------
    scores: np.ndarray
        行ごとの効果の見積もり
    treatment: np.ndarray
        処置群なら 1, 対照群なら 0
    outcome: np.ndarray
        結果 (0 と 1 か量)
    seed: int = SEED
        乱数の種

    Returns
    ----------
    interval: dict[str, Any]
        low と high (信頼区間の両端), level (信頼区間の水準), draws (選び直した
        回数), seed (乱数の種), method (求め方), verdict (信頼区間が全て 0 より
        上なら good, 全て 0 より下なら bad, 0 を含めば chance). method は選び
        直した Qini 係数の 2.5 % 点と 97.5 % 点なら percentile, 表の Qini 係数
        ∓ 1.96 × 選び直しの標準偏差なら normal
    """
    scores = np.asarray(scores, dtype=np.float64)
    treatment = np.asarray(treatment, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    rows = len(scores)
    draws = min(DRAWS, CELLS // max(rows, 1))
    method = "percentile"
    if draws < MIN_DRAWS:
        draws = max(NORMAL_DRAWS, draws)
        method = "normal"

    # 行の位置を重複ありで選ぶ選び直し (一度に選ぶ数は配列の大きさで区切る)
    rng = np.random.default_rng(seed)
    step = max(1, CHUNK_CELLS // max(rows, 1))
    found: list[np.ndarray] = []
    done = 0
    while done < draws:
        size = min(step, draws - done)
        picked = rng.integers(0, rows, size=(size, rows))
        found.append(resampled_qini(scores, treatment, outcome, picked))
        done += size
    coefficients = np.concatenate(found)

    # 信頼区間の両端 (行が多いと Qini 係数の分布は正規分布に近いので, 選び直しの
    # 少ない表は標準偏差から)
    if method == "percentile":
        tail = (1 - LEVEL) / 2
        low, high = (float(value) for value in np.quantile(
            coefficients, [tail, 1 - tail]
        ))
    else:
        center = qini_value(scores, treatment, outcome)
        spread = NORMAL_Z * float(np.std(coefficients, ddof=1))
        low, high = center - spread, center + spread
    verdict = "good" if low > 0 else "bad" if high < 0 else "chance"
    interval = {
        "low": low, "high": high, "level": LEVEL, "draws": int(draws),
        "seed": int(seed), "method": method, "verdict": verdict
    }

    return interval
