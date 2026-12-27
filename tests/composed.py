# 役割「式で組み立てる」の, 種類の違う課題の答え (テストで使う). どれも, 画面の
# 問いに上から答える形で書く
from pathlib import Path
from typing import Optional

from ml_quest import answer, attach_data, new_problem, questions

# 役割の場所
PART = "ml.parts.0"

# 課題の名前から, 式で使うもの, 小さくするものと守る条件, 結果の確認に使う値
FORMULAS = {
    # 座標から値を出すモデルを, 方程式だけで学ぶ
    "heat": ("""
x, t: 0..1
D: 0.1
u: モデル x, t -> 1
正解 = exp(-D * pi^2 * t) * sin(pi * x)
""", """
方程式: d(u, t) = D * d(u, x, x)
始め: 10 * (u(x, 0) = sin(pi * x))
左端: 10 * (u(0, t) = 0)
右端: 10 * (u(1, t) = 0)
""", "相対誤差 (小さいほど良い): norm(u - 正解) / norm(正解)"),
    # 間を空けて並べる配置
    "layout": ("p: 求める 8 x 2, -3..3", """
近さ: mean(dist(p))
間隔: 10 * (dist(p) >= 1)
""", "一番近い組 (大きいほど良い、最良 1): min(dist(p))"),
    # 混ざった電波を戻す複素数の行列
    "matrix": ("""
H: complex(normal(4, 4), normal(4, 4)) + 3 * eye(4)
W: 求める 4 x 4, 複素数
s = complex(normal(256, 4), normal(256, 4))
y = s @ H
""", "誤差: mean(abs(y @ W - s)^2)",
               "行列のずれ: norm(H @ W - eye(4)) / 2"),
    # 運動の式を繰り返して進める制御
    "cart": ("""
dt: 0.02
f: 求める 50, -20..20
pos: 50 回, 始め 0, 次 pos + dt * vel + dt^2 / 2 * f[step]
vel: 50 回, 始め 0, 次 vel + dt * f[step]
""", """
力: dt * sum(f^2)
着く: 10 * (pos[-1] = 1)
止まる: 10 * (vel[-1] = 0)
""", "力の 2 乗の合計 (最良 12): dt * sum(f^2)"),
    # 振り子のように揺れる荷を, 4 秒で 3 m 先に運び, 揺れを残さず止める加速度
    "crane": ("""
g: 9.8
L: 2
dt: 0.1
a: 求める 40, -2..2
x: 40 回, 始め 0, 次 x + dt * v
v: 40 回, 始め 0, 次 v + dt * a[step]
θ: 40 回, 始め 0, 次 θ + dt * ω
ω: 40 回, 始め 0, 次 ω - dt * (g * sin(θ) + a[step] * cos(θ)) / L
""", """
着く: x[-1] = 3
止まる: v[-1] = 0
揺れない: θ[-1] = 0
揺れ戻さない: ω[-1] = 0
操作: 0.01 * sum(a^2)
""", """
残ったずれ: abs(x[-1] - 3) + abs(v[-1]) + abs(θ[-1]) + abs(ω[-1])
操作の合計 (最良 18.22): sum(a^2)
"""),
    # 値も重みも複素数のモデル
    "complex": ("""
s = complex(normal(256, 4), normal(256, 4)) / 2
y = s * (1 - 0.1 * abs(s)^2) * exp(complex(0, 0.3) * abs(s)^2)
G: モデル y -> 4, 複素数, 幅 32
""", "誤差: mean(abs(G(y) - s)^2)",
                "直さないときとの比: norm(G(y) - s) / norm(y - s)"),
    # 2 つのモデルで, 画像を縮めて戻す
    "squeeze": ("""
E: モデル image -> 8
G: モデル 8 -> image と同じ
""", "戻す誤差: mse(G(E(image)), image)", """
平均の画像との比: mse(G(E(image)), image) / mean((image - mean(image, dim=0))^2)
"""),
    # 測った記録から, 方程式の中の数を求める
    "inverse": ("""
x, t: 0..1
D: 求める 1, 0..1
u: モデル x, t -> 1
""", """
記録との差: 10 * mse(u(場所, 時刻), 温度)
方程式: d(u, t) = D * d(u, x, x)
""", "D の値 (最良 0.15): sum(D)"),
    # 店の表から, 配る距離の合計が一番短い倉庫の場所を求める
    "stores": ("""
倉庫: 求める 1 x 1 x 2, 0..100
距離 = sqrt((横 - 倉庫[:, :, 0])^2 + (縦 - 倉庫[:, :, 1])^2 + 1e-6)
""", """
運ぶ距離: mean(量 * 距離)
北に置く: 倉庫[0, 0, 1] >= 10
""", "平均の距離: sum(量 * 距離) / sum(量)"),
    # 答えの一部が, 狭く書いた範囲の外にある
    "narrow": ("""
x: 求める 3, -1..1
z: 求める 2, -1..1, 複素数
k: 求める 0.001..1, 対数
狙い: [-2, 0, 2]
""", """
x のずれ: sum((x - 狙い)^2)
z のずれ: sum(abs(z - complex(0.5, 3))^2)
k のずれ: (log(k) - log(5))^2
""", "離れ方 (小さいほど良い): norm(x - 狙い)"),
}


def composed(
    name: str, source: Optional[Path] = None, copies: Optional[Path] = None
) -> dict:
    """
    問いに上から答えて, 式で組み立てる問題の設定を作る関数

    Parameters
    ----------
    name: str
        課題の名前 (FORMULAS の鍵)
    source: Optional[Path] = None
        手元のデータ
    copies: Optional[Path] = None
        データをコピーする場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    texts = [text.strip() for text in FORMULAS[name]]
    problem = new_problem(name)
    rows = [
        ("issue.kind", "build"), ("issue.pain", "式で書ける課題を解きたい。"),
        ("ml.use", True), (f"{PART}.keeps", ["solution"]),
        (f"{PART}.what", "式の値を小さくする値"),
        (f"{PART}.role", "compose"),
        *((f"{PART}.compose.{part}", text) for part, text in
          zip(("names", "terms", "measures"), texts)),
        (f"{PART}.baseline", "今の解き方"),
        ("verification.success", "今の解き方より良い"),
    ]
    for key, value in rows:
        problem = answer(problem, key, value)
        if key == f"{PART}.role" and source is not None:
            problem = attach_data(problem, str(source), copy_to=str(copies))
    left = [item["id"] for item in questions(problem)
            if item["applies"] and item["required"] and not item["answered"]]
    assert left == []

    return problem
