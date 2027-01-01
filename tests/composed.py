# 役割「式で組み立てる」の, 種類の違う課題の答え (テストで使う). どれも, 画面の
# 問いに上から答える形で書く
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from ml_quest import answer, attach_data, new_problem, questions
from ml_quest.questions import PART

# 課題の名前から, 式で使うもの, 小さくするものと守る条件, 結果の確認に使う値,
# 学習の後に使う値 (書かない課題もある)
FORMULAS = {
    # 座標から値を出すモデルを, 方程式だけで学ぶ
    "heat": ("""
x, t: 0..1
D: 0.1
u: モデル x, t -> 1
正解 = exp(-D * pi^2 * t) * sin(pi * x)
""", """
方程式: d(u, t) = D * d(u, x, x)
始め: u(x, 0) = sin(pi * x)
左端: u(0, t) = 0
右端: u(1, t) = 0
""", "相対誤差 (小さいほど良い): norm(u - 正解) / norm(正解)", "温度: u(x, t)"),
    # 10 秒の間に 5 回揺れるばねの動きを, 運動の式だけで学ぶ
    "spring": ("""
t: 0..10, 5 回上下
u: モデル t -> 1
正解 = cos(pi * t)
""", """
揺れ: d(u, t, t) = -pi^2 * u
始め: u(0) = 1
始めの速さ: at(d(u, t), t=0) = 0
""", "相対誤差 (小さいほど良い): norm(u - 正解) / norm(正解)"),
    # 両端を固定した梁のたわみ (座標での微分の回数が, 条件ごとに 0 回から 4 回
    # まで違う)
    "beam": ("""
x: 0..1
荷重: 384
w: モデル x -> 1
正解 = 荷重 * x^2 * (1 - x)^2 / 24
""", """
たわみ: d(w, x, x, x, x) = 荷重
左: at(w, x=0) = 0
右: at(w, x=1) = 0
左の傾き: at(d(w, x), x=0) = 0
右の傾き: at(d(w, x), x=1) = 0
""", "相対誤差 (小さいほど良い): norm(w - 正解) / norm(正解)"),
    # 2 つの輪に張った膜の, 面積が最も小さい形. 条件を守らせる強さを, 学習しなが
    # ら決める. 細い所の半径は, 輪の半径と間隔から 2.277
    "film": ("""
x: -1..1
h: モデル x -> 1
""", """
面積: mean(4 * pi * abs(h) * sqrt(1 + d(h, x)^2))
端: h(1) = 2.5
端 2: h(-1) = 2.5
""", "細い所の半径: h(0)[0, 0]"),
    # 間を空けて並べる配置
    "layout": ("p: 求める 8 x [横, 縦], -3..3", """
近さ: mean(dist(p))
間隔: 10 * (dist(p) >= 1)
""", "一番近い組 (大きいほど良い、最良 1): min(dist(p))",
               "真ん中からの距離: norm(p, dim=1)"),
    # 学ぶモデルの重みの平均を取るモデルで答える (平均を取るモデルの幅と深さ
    # は書かない)
    "average": ("""
x: 0..1
G: モデル x -> 1, 幅 32, 深さ 2
T: モデル x -> slow 1, G を 0.05 で追う
正解 = sin(2 * pi * x)
""", "ずれ: mse(G(x), 正解)", """
平均の相対誤差 (小さいほど良い): norm(slow - 正解) / norm(正解)
"""),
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
""", "戻した画像: G(E(image))"),
    # 複素数の波を, 4 つの数に縮めて戻す
    "waves": ("""
波 = array[:, 0]
実部 = real(波)
虚部 = imag(波)
E: モデル 実部, 虚部 -> 4
G: モデル 4 -> re は 実部 と同じ, im は 虚部 と同じ
戻した波 = complex(G(E(実部, 虚部))[0], G(E(実部, 虚部))[1])
""", "戻す誤差: mean(abs(戻した波 - 波)^2)", """
波の強さとの比: mean(abs(戻した波 - 波)^2) / mean(abs(波)^2)
"""),
    # 離れた所で受けた光の波から, 元の面の波を求める (振幅も位相も戻す)
    "hologram": ("G: モデル 複素数 array -> target と同じ",
                 "戻す誤差: mse(G(array), target)", """
受けた波との比: norm(G(array) - target) / norm(array - target)
""", "戻した波 (array, target と並べる): G(array)"),
    # アンテナ 8 本で受けた電波の波形から, 電波の来た向きを求める
    "antenna": ("""
向き: -0.8..0.8
番号: [[0, 1, 2, 3, 4, 5, 6, 7]]
z = exp(1j * pi * 向き * 番号)
波 = z + 0.1 * noise(z)
A: モデル 複素数 波 -> 1
""", "誤差: mse(A(波), 向き)", "向きのずれ: sqrt(mse(A(波), 向き))"),
    # 座標から複素数の波を出すモデルを, 量子力学の波の式だけで学ぶ
    "quantum": ("""
x: 0..1
t: 0..0.2
ψ: モデル x, t -> 複素数 1
正解 = sin(pi * x) * exp(-0.5j * pi^2 * t)
""", """
方程式: 1j * d(ψ, t) = -0.5 * d(ψ, x, x)
始め: at(ψ, t=0) = sin(pi * x)
左端: at(ψ, x=0) = 0
右端: at(ψ, x=1) = 0
""", "解とのずれ: norm(ψ - 正解) / norm(正解)"),
    # 画像の左半分から, 隠れた右半分を描く
    "halves": ("""
左 = image[:, :, :, 0:8]
右 = image[:, :, :, 8:16]
G: モデル 左 -> 右 と同じ
""", "描く誤差: mse(G(左), 右)", """
平均の画像との比: mse(G(左), 右) / mean((右 - mean(右, dim=0))^2)
"""),
    # 写真とカメラの位置から, 場面を 3D に起こす. 写真 1 枚から 32 本の光線を
    # 選び, 光線の上の 24 か所の色と濃さを重ねて, 画素の色と比べる
    "scene": ("""
焦点: 8
半分: 3.5
軸: eye(3)
行: [[0, 1, 2]]
先頭: [[0]]
v = randint(8, 32, 1)
u = randint(8, 32, 1)
向き = ((u - 半分) * 軸[0:1] + (v - 半分) * 軸[1:2]) / 焦点 + 軸[2:3]
光線 = 向き @ transpose(poses[:, :, 0:3])[:, 行]
目 = transpose(poses[:, :, 3:4])[:, 先頭]
距離 = 1 + 2 * sort(uniform(1, 24, 1, 1), dim=1)
F: モデル -> 4
出力 = F(目 + 距離 * 光線)
濃さ = softplus(10 * 出力[:, :, :, 0:1]) * 2 / 24
届く = exp(濃さ - cumsum(濃さ, dim=1))
色 = sum(届く * (1 - exp(-濃さ)) * sigmoid(出力[:, :, :, 1:4]), dim=1)
写真の色 = transpose(image[:, :, v, u][:, :, :, 0])
""", "色の誤差: mse(色, 写真の色)", """
平均の色との比: mse(色, 写真の色) / mean((写真の色 - mean(写真の色))^2)
"""),
    # 水道管の, 分かれ道ごとの出入りを守り, 損失が最小の流れ
    "pipes": ("""
元: 0, 0, 1, 1, 2
先: 1, 2, 2, 3, 3
抵抗: 1, 2, 1, 3, 1
入る量: 4, 0, 0, -4
f: 求める 5, -5..5
""", """
損失: sum(抵抗 * f^2)
出入り: sum_at(f, 先, 4) - sum_at(f, 元, 4) + 入る量 = 0
""", "損失の合計 (最良 24.42): sum(抵抗 * f^2)"),
    # 3 つの関節の角度から回転の行列を作り, 腕の先を目標に合わせる
    "arm": ("""
棒: [[1, 0], [1, 0], [0.5, 0]]
目標: 1.2, 1.4
角: 求める 3, -3..3
向き = cumsum(角)
成分 = stack(cos(向き), -sin(向き), sin(向き), cos(向き), dim=1)
回す = reshape(成分, 3, 2, 2)
手先 = sum(回す @ reshape(棒, 3, 2, 1), dim=0)[:, 0]
""", """
動き: 0.01 * sum(角^2)
届く: 手先 = 目標
""", "手先のずれ (小さいほど良い): norm(手先 - 目標)"),
    # 倉庫の量を割合で店に分け, 運ぶ費用を小さくする
    "transport": ("""
供給: [[3], [5]]
需要: 2, 4, 2
費用: [[1, 3, 5], [4, 2, 1]]
z: 求める 2 x 3
量 = 供給 * exp(z) / sum(exp(z), dim=1, keepdim=True)
""", """
運ぶ費用: sum(費用 * 量)
届ける: sum(量, dim=0) = 需要
""", "費用の合計 (最良 13): sum(費用 * 量)"),
    # 決まった入力データを分けて, 重さを載せた柱の沈みを最小にする
    "column": ("""
つなぎ: [[1, 0, 0], [-1, 1, 0], [0, -1, 1]]
力: 1, 1, 2
太さ: 求める 3, 0.5..3
硬さ = einsum('e,ei,ej->ij', 太さ, つなぎ, つなぎ)
たわみ = solve(硬さ, 力)
""", """
沈み: 力 @ たわみ
材料: sum(太さ) <= 6
""", "沈む量 (最良 13.5): 力 @ たわみ"),
    # 発電機ごとに出せる量の範囲が違う, 3 つの時間帯の発電の分け方
    "dispatch": ("""
最小: 150, 100, 50
最大: 600, 400, 200
需要: 350, 850, 1150
a: 0.001562, 0.00194, 0.00482
b: 7.92, 7.85, 7.97
出力: 求める [夜, 朝, 昼] x [1 号機, 2 号機, 3 号機], 最小..最大
""", """
費用: sum(a * 出力^2 + b * 出力)
つり合い: sum(出力, dim=1) = 需要
""", "費用の合計 (最良 20163.13): sum(a * 出力^2 + b * 出力)"),
    # ばねにつないだおもりの位置の記録から, ばねの強さを求める
    "stiffness": ("""
dt: 0.1
k: 求める, 0..5
記録: 1, 1, 0.98, 0.94, 0.88, 0.802, 0.706, 0.594, 0.468, 0.33, 0.182
x: 10 回, 始め 1, 次 x + dt * v
v: 10 回, 始め 0, 次 v - dt * k * x
""", "差: mean((x - 記録)^2)", """
ばねの強さ (最良 2): k
増えたエネルギー: v[-1]^2 / 2 + k * x[-1]^2 / 2 - k / 2
"""),
    # くぼみの多い谷の底を, くぼみを学習の間に少しずつ深くして探す
    "valley": ("x: 求める 6, -5..5", """
高さ: sum(x^2 + 10 * progress * (1 - cos(2 * pi * x)))
""", "底からのずれ (最良 0): max(abs(x))"),
    # 強さだけを測った波を元に戻す. 始めの値によって, 元の波とは違う所で止まる
    "phase": ("""
A: complex(normal(128, 32), normal(128, 32))
元: complex(normal(32), normal(32))
強さ = abs(A @ 元)^2
x: 求める 32, 複素数, 始め 16 通り
""", """
合わせる: mean((abs(A @ x)^2 - 強さ)^2) / mean(強さ^2)
""", "元の波とのずれ (小さいほど良い): "
              "1 - abs(sum(conj(元) * x)) / (norm(元) * norm(x))"),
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
    # 8 か所を 1 回ずつ回って戻る, 配送の順番. 答えの表には, 店の名前が並ぶ
    "tour": ("""
横: [2, 8, 5, 1, 9, 4, 7, 3]
縦: [3, 1, 7, 8, 6, 2, 9, 5]
順: 求める 順列 [倉庫, 駅, 港, 市場, 北, 南, 東, 西]
x = 横[順]
y = 縦[順]
""", """
道のり: sum(sqrt((x - roll(x, 1))^2 + (y - roll(y, 1))^2))
""", """
道のりの合計 (最良 27.857): sum(norm([x - roll(x, 1), y - roll(y, 1)], dim=0))
"""),
    # 6 つの仕事を 3 人に割り当てる. 1 人の持ち時間には上限がある
    "crew": ("""
時間: [4, 3, 6, 2, 5, 4]
費用: [[3, 5, 4], [2, 4, 6], [7, 3, 5], [2, 2, 3], [4, 6, 3], [5, 3, 4]]
担当: 求める [受付, 配達, 検品, 清掃, 会計, 梱包], 選択 [佐藤, 鈴木, 田中]
持ち時間 = sum_at(時間, 担当, 3)
""", """
払う費用: sum(費用[arange(6), 担当])
上限: 持ち時間 <= 9
""", "費用の合計 (小さいほど良い): sum(費用[arange(6), 担当])"),
    # 重さの上限の中で, 積む荷物を選ぶ
    "pack": ("""
重さ: [3, 4, 5, 9, 14, 6]
価値: [3, 4, 4, 10, 15, 7]
積む: 求める 6, 0/1
""", """
損: -sum(価値 * 積む)
重さの上限: sum(重さ * 積む) <= 20
""", "価値の合計 (大きいほど良い、最良 22): sum(価値 * 積む)"),
    # 必要な量を満たす, 一番安い個数の組
    "count": ("""
単価: [30, 45, 80]
量: [[2, 4, 7], [5, 3, 9]]
必要: [31, 40]
個数: 求める 3, 整数, 0..20
""", """
払う費用: sum(単価 * 個数)
足りる: sum(量 * 個数, dim=1) >= 必要
""", "費用の合計 (小さいほど良い): sum(単価 * 個数)"),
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
    # 光を 4 つの層に同じ量ずつ吸わせる. 1 枚で 1 割ほど吸う膜を重ねる
    "layers": ("""
通る割合: 求める 4, 0.01..1
残り = cumprod(通る割合)
枚数 = -log(通る割合) / 0.1
""", """
吸う量: sum((残り - (ones(4) - 0.2 * (arange(4) + 1)))^2)
""", """
膜の枚数 (最良 18): sum(ceil(枚数))
使い切った枚数 (最良 14): sum(floor(枚数))
"""),
}


def composed(
    name: str, source: Optional[Path] = None, copies: Optional[Path] = None,
    unanswered: Sequence[str] = ()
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
    unanswered: Sequence[str] = ()
        答えないまま残る, 必須の問いの識別子 (画像を使う式で, データを入れないと
        きの data.source など). ほかの必須の問いが残れば, テストを止める

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 書かない欄は空にする (データを入れると, 式の例が入ることがある)
    texts = [text.strip() for text in FORMULAS[name]]
    texts += [None] * (4 - len(texts))
    problem = new_problem(name)
    rows = [
        ("issue.kind", "build"), ("issue.pain", "式で書ける課題を解きたい。"),
        ("ml.use", True), (f"{PART}.keeps", ["solution"]),
        (f"{PART}.what", "式の値を小さくする値"),
        (f"{PART}.role", "compose"),
        *((f"{PART}.compose.{part}", text) for part, text in
          zip(("names", "terms", "measures", "uses"), texts)),
        (f"{PART}.baseline", "今の解き方"),
        ("verification.success", "今の解き方より良い"),
    ]
    for key, value in rows:
        problem = answer(problem, key, value)
        if key == f"{PART}.role" and source is not None:
            problem = attach_data(problem, str(source), copy_to=str(copies))
    left = [item["id"] for item in questions(problem)
            if item["applies"] and item["required"] and not item["answered"]]
    assert left == list(unanswered)

    return problem


def shop_problem(root: Path, order: int) -> dict:
    """
    8 つの店の表から, 回る順番を求める問題の設定を作る関数

    Parameters
    ----------
    root: Path
        表を書く場所
    order: int
        順列の数

    Returns
    ----------
    problem: dict
        問題の設定
    """
    path = root / "stores.csv"
    pd.DataFrame({
        "横": [2, 8, 5, 1, 9, 4, 7, 3], "縦": [3, 1, 7, 8, 6, 2, 9, 5],
        "量": [3] * 8
    }).to_csv(path, index=False)
    problem = composed("stores", path, root / "copies")
    texts = (f"順: 求める 順列 {order}\nx = 横[順]\ny = 縦[順]",
             "道のり: sum(sqrt((x - roll(x, 1, dim=0))^2 + (y - roll(y, 1, dim="
             "0))^2))", None)
    for part, text in zip(("names", "terms", "measures"), texts):
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


def read_stl(path: Path) -> tuple[float, np.ndarray]:
    """
    STL のファイルを読み, 体積と頂点を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    volume: float
        囲む体積
    corners: np.ndarray
        (三角形の数, 3, 3) の, 3 つの頂点の座標
    """
    # 80 バイトの見出しと三角形の数の後に, 50 バイトずつ並ぶ (始めの 12 バイトが
    # 向き, 続く 36 バイトが 3 つの頂点)
    rows = np.frombuffer(path.read_bytes()[84:], np.uint8).reshape(-1, 50)
    corners = np.frombuffer(rows[:, 12:48].tobytes(), "<f4").reshape(-1, 3, 3)
    volume = float((corners[:, 0] * np.cross(
        corners[:, 1], corners[:, 2]
    )).sum() / 6)

    return volume, corners


def read_dxf(path: Path) -> list[np.ndarray]:
    """
    DXF のファイルの折れ線を読み, 閉じていることを確かめて, 線ごとの点を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    lines: list[np.ndarray]
        線ごとの, (点の数, 2) の座標
    """
    # 項目の番号と値が, 1 行ずつ交互に並ぶ. 折れ線の 70 番は, 閉じていれば 1
    rows = path.read_text(encoding="ascii").splitlines()
    name, lines = "", []
    for code, value in zip(map(int, rows[::2]), rows[1::2]):
        if code == 0:
            name = value
            lines += [[]] if name == "POLYLINE" else []
        elif name == "POLYLINE" and code == 70:
            assert value == "1"
        elif name == "VERTEX" and code in (10, 20):
            lines[-1].append(float(value))
    lines = [np.array(line).reshape(-1, 2) for line in lines]

    return lines
