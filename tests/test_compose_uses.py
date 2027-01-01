"""
役割「式で組み立てる」の, 学習の後に使う値の行の読み取り, 直す所, 書き方の候補,
書き出すファイルを確認するテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import yaml

from composed import composed
from ml_quest import answer, make_project, questions
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import Reading
from ml_quest.compose_samples import USE_SAMPLES
from ml_quest.compose_uses import use_samples
from ml_quest.questions import PART

USES = f"{PART}.compose.uses"

# 受けた波形を送った波形に戻す課題, 場所と時刻から温度を出す課題, 雑音から波形
# を作る課題, 画像を縮めて戻す課題, 8 つの点を並べる課題, 3 つの座標から表面まで
# の距離を出す課題, 測った点から表面を学ぶ課題, 時刻もある課題, 平面の熱を時刻ご
# とに見る課題, 平面の流れを速さごとに見る課題, 向きごとに範囲の違う課題, 荷物の
# 表から積む物を選ぶ課題, 測った点から周りの値を予測する課題 (ガウス過程), 測
# った点に円を合わせる課題, 測った点から地面の高さを学ぶ課題, 表に合う
# 式を探す課題, 時刻の順の表に合う式を探す課題, 少ない測定から信号を戻す課題の,
# 式で使うもの, 小さくするもの, データの形
TASKS = {
    "wave": ("G: モデル 波形 1 x 64 -> 波形 1 x 64\n戻し = G(受け)",
             "誤差: mse(戻し, 送り)", {"受け": [1, 64], "送り": [1, 64]}),
    "heat": ("x, t: 0..1\nu: モデル x, t -> 1",
             "熱: d(u, t) = d(u, x, x)\n始め: u(x, 0) = sin(pi * x)", None),
    "make": ("z = normal(256, 4)\nG: モデル z -> 64\nC: モデル 64 -> 1",
             "作る (G だけ): mean(softplus(-C(G(z))))\n"
             "識別 (C だけ): mean(softplus(-C(波))) + mean(softplus(C(G(z))))",
             {"波": [64]}),
    "squeeze": ("E: モデル 画像 1 x 16 x 16 -> 8\n"
                "G: モデル 8 -> 画像 1 x 16 x 16",
                "誤差: mse(G(E(image)), image)", {"image": [1, 16, 16]}),
    "place": ("p: 求める 8 x 2, -3..3", "広がり: sum(p^2)", None),
    "shape": ("x, y, z: -1..1\nf: モデル x, y, z -> 1",
              "差: mean((f - (sqrt(x^2 + y^2 + z^2) - 0.5))^2)", None),
    "scan": ("f: モデル 横, 奥, 高さ -> 1", "差: mean((f(横, 奥, 高さ) - 番号)^2)",
             {"横": [1], "奥": [1], "高さ": [1], "番号": [1]}),
    "flow": ("t: 0..1\nx, y, z: -1..1\nf: モデル t, x, y, z -> 1\nu = f - t",
             "差: mean((f - t * x)^2)", None),
    "plane": ("x, y: 0..1\nt: 0..1\nu: モデル x, y, t -> 1",
              "熱: d(u, t) = d(u, x, x) + d(u, y, y)\n始め: u(x, y, 0) = x",
              None),
    "speeds": ("x, y: 0..1\n速さ: 0.1..2\nu: モデル x, y, 速さ -> 1",
               "流れ: 速さ * d(u, x) = d(u, y, y)\n入口: u(0, y, 速さ) = 1", None),
    "tank": ("x: 0..2\ny: 0..1\nz: 0..3\nu: モデル x, y, z -> 1",
             "差: mean((u - x)^2)", None),
    "goods": ("積む: 求める 4, 0/1",
              "価値の合計: -sum(価値[:, 0] * 積む)\n"
              "上限: sum(重さ[:, 0] * 積む) <= 6", {"価値": [1], "重さ": [1]}),
    "survey": ("長さ: 求める 0.3..20, 対数\n"
               "K = exp(-((横 - transpose(横))^2 + (奥 - transpose(奥))^2)"
               " / (2 * 長さ^2)) + 0.01 * eye(60)\n"
               "x, y: 0..10\n"
               "近さ = exp(-((x - transpose(横))^2 + (y - transpose(奥))^2)"
               " / (2 * 長さ^2))\n"
               "予測 = 近さ @ solve(K, 高さ)\n"
               "新しい横: [[2], [5], [8]]\n"
               "新しい予測 = exp(-((新しい横 - transpose(横))^2"
               " + (5 - transpose(奥))^2) / (2 * 長さ^2)) @ solve(K, 高さ)\n"
               "面 = reshape(transpose(横) @ 奥 * ones(400, 1), 20, 20)",
               "負の対数尤度: sum(高さ * solve(K, 高さ)) + logdet(K)",
               {"横": [1], "奥": [1], "高さ": [1]}),
    "circle": ("r: 求める 0.1..10", "差: mean((横^2 + 奥^2 - r^2)^2)",
               {"横": [1], "奥": [1]}),
    "terrain": ("f: モデル 横, 奥 -> 1", "差: mse(f(横, 奥), 高さ)",
                {"横": [1], "奥": [1], "高さ": [1]}),
    "law": ("f: 求める式 x, z", "合わせる: f(x, z) = y",
            {"x": [1], "z": [1], "y": [1]}),
    "fall": ("f: 求める式 v", "合わせる: f(v[1:-1]) = (v[2:] - v[:-2]) / 0.02",
             {"v": [1]}),
    "sense": ("A: normal(30, 60)\n"
              "元: where(uniform(60) > 0.9, 3 * ones(60), zeros(60))\n"
              "y = A @ 元\n今 = 元 + 0.1 * noise(元)\nx: 求める 60, -10..10",
              "少なく: mean(abs(x))\n測定どおり: A @ x = y", None)
}


def read(name: str, uses: Optional[str] = None) -> Reading:
    """
    課題の行と, 学習の後に使う値の行を読む関数

    Parameters
    ----------
    name: str
        課題の名前 (TASKS の鍵)
    uses: Optional[str] = None
        学習の後に使う値の行

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    names, terms, data = TASKS[name]
    reading = read_compose(names, terms, data=data, uses=uses)

    return reading


@pytest.mark.parametrize(("name", "line", "title", "found"), [
    ("wave", "戻した信号: G(受け)", "戻した信号", {"formula": "G(受け)"}),
    ("wave", "戻した信号 (受け、送り と並べる): G(受け)", "戻した信号",
     {"formula": "G(受け)", "beside": ["受け", "送り"]}),
    ("wave", "差 (受けと送りを並べて見る): 戻し - 送り", "差",
     {"formula": "戻し - 送り", "beside": ["受け", "送り"]}),
    ("wave", "信号 (並べる: 受け, 2 * 送り): 戻し", "信号",
     {"formula": "戻し", "beside": ["受け", "2 * 送り"]}),
    # 名前を書かなければ, 式を名前にする. 途中の量をそのまま使うときは, 同じ名
    # 前でよい
    ("wave", "G(受け)", "G(受け)", {"formula": "G(受け)"}),
    ("wave", "戻し: 戻し", "戻し", {"formula": "戻し"}),
    # 波形のモデルは, 学習のときと違う長さでも使える
    ("wave", "始めの半分: G(受け[:, :, 0:32])", "始めの半分",
     {"formula": "G(受け[:, :, 0:32])"}),
    ("wave", "比 (dB): 20 * log(abs(戻し))", "比 (dB)",
     {"formula": "20 * log(abs(戻し))"}),
    ("heat", "傾き: d(u, x)", "傾き", {"formula": "d(u, x)"}),
    ("heat", "真ん中: at(u, x=0.5)", "真ん中", {"formula": "at(u, x=0.5)"}),
    ("make", "波形 (波 と並べる): G(normal(件数, 4))", "波形",
     {"formula": "G(normal(件数, 4))", "beside": ["波"]}),
    ("place", "距離: norm(p, dim=1)", "距離", {"formula": "norm(p, dim=1)"}),
    # 「:」の行の乱数は 1 度だけ引くので, 決まっている値と同じ
    ("sense", "戻した信号 (元, 2 * 元 と並べる): x", "戻した信号",
     {"formula": "x", "beside": ["元", "2 * 元"]}),
    ("sense", "測定 (y と並べる): A @ x", "測定",
     {"formula": "A @ x", "beside": ["y"]}),
    # 試しながら探す課題は, 全ての件を一度に使うので, 求めた値の横にデータを並
    # べることも, 合計を残すこともできる
    ("goods", "積む物 (価値, 重さ と並べる): 積む", "積む物",
     {"formula": "積む", "beside": ["価値", "重さ"]}),
    ("goods", "重さの合計: sum(重さ[:, 0] * 積む)", "重さの合計",
     {"formula": "sum(重さ[:, 0] * 積む)"}),
    # モデルの無い課題も, 全ての件を一度に使う. 新しい点での予測, 範囲を決めた座
    # 標での予測, 件ごとの残りを, どれも残せる
    ("survey", "予測の表 (新しい横 と並べる): 新しい予測", "予測の表",
     {"formula": "新しい予測", "beside": ["新しい横"]}),
    ("survey", "次に測る所: 新しい横[argmax(新しい予測[:, 0])]", "次に測る所",
     {"formula": "新しい横[argmax(新しい予測[:, 0])]"}),
    ("survey", "分布: 予測", "分布", {"formula": "予測"}),
    ("survey", "残り (横, 奥 と並べる): 高さ - K @ solve(K, 高さ)", "残り",
     {"formula": "高さ - K @ solve(K, 高さ)", "beside": ["横", "奥"]}),
    # 軸になるのは, 範囲を決めた座標か, 計算した表の縦と横. 測った点の列ではない
    ("survey", "高い所 (輪郭): 予測 >= 1", "高い所",
     {"formula": "予測 >= 1", "outline": True}),
    ("survey", "等高線: 予測 = 1", "等高線",
     {"formula": "予測 == 1", "outline": True}),
    ("survey", "高い所 (輪郭): 面 >= 1", "高い所",
     {"formula": "面 >= 1", "outline": True, "cell": 1}),
    # 座標が無ければ, 測った点の列が軸になる
    ("circle", "円 (輪郭): 横^2 + 奥^2 <= r^2", "円",
     {"formula": "横**2 + 奥**2 <= r**2", "outline": True}),
    ("circle", "円の線: 横^2 + 奥^2 = r^2", "円の線",
     {"formula": "横**2 + 奥**2 == r**2", "outline": True}),
    # 1 つの数や計算した表を比べる式は, 列を軸にした線ではない
    ("circle", "合計が 6: sum(横 * 奥) = 6", "合計が 6",
     {"formula": "sum(横 * 奥) == 6"}),
    ("survey", "等しい所: 面 = 1", "等しい所", {"formula": "面 == 1"}),
    # 件数で割った値も, ほかの値と同じく, データの列と並べられる
    ("circle", "割合 (横 と並べる): 奥 / 件数", "割合",
     {"formula": "奥 / 件数", "beside": ["横"]}),
    ("goods", "積む数の割合 (価値 と並べる): 積む / 件数", "積む数の割合",
     {"formula": "積む / 件数", "beside": ["価値"]}),
    # 決まった点での値と比べても, 軸は測った場所の列
    ("terrain", "低い所 (輪郭): f(横, 奥) <= f(2, 2)", "低い所",
     {"formula": "f(横, 奥) <= f(2, 2)", "outline": True}),
    # 前後の行も使う式を探す課題では, 全ての行を一度に使うので, まとめた値も残せる
    ("law", "式の値 (y と並べる): f(x, z)", "式の値",
     {"formula": "f(x, z)", "beside": ["y"]}),
    ("fall", "落ち着く速さ: v[argmin(abs(f(v)[:, 0]))]", "落ち着く速さ",
     {"formula": "v[argmin(abs(f(v)[:, 0]))]"})
])
def test_use_is_read(name: str, line: str, title: str, found: dict) -> None:
    """
    使う値と並べる値を, ML-Found の uses の形に読む

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    title: str
        使う値の名前
    found: dict
        ML-Found の uses の 1 つ

    Returns
    ----------
    None
    """
    reading = read(name, line)
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.unfit == []
    assert compose_config(reading)["uses"] == {title: found}


@pytest.mark.parametrize(("name", "line", "title", "cells"), [
    ("shape", "表面: f(x, y, z) = 0", "表面", True),
    ("shape", "形: f <= 0", "形", True),
    ("shape", "形: 0.5 >= abs(x) + abs(y) + abs(z)", "形", True),
    ("shape", "形 (細かさ 256): f <= 0", "形", 256),
    ("shape", "形 (立体、細かさ 64): f <= 0", "形", 64),
    # 向きの決まりでない括弧は, 名前の一部
    ("shape", "椅子 (黒): f <= 0", "椅子 (黒)", True),
    # 省いた座標の向きに長い柱
    ("shape", "柱: x^2 + y^2 <= 0.25", "柱", True),
    # 座標がデータの列なら, 決まった数と等しい所だけを表面とみなす
    ("scan", "表面: f(横, 奥, 高さ) = 0", "表面", True),
    ("scan", "形 (立体): f(横, 奥, 高さ) <= 0", "形", True),
    ("scan", "判定: f(横, 奥, 高さ) <= 0.5", "判定", None),
    ("scan", "当たり: f(横, 奥, 高さ) = 番号", "当たり", None),
    ("scan", "当たり: round(f(横, 奥, 高さ)) = 1", "当たり", None),
    # 時刻を決めれば, 残りの 3 つの座標の立体
    ("flow", "形: f(0.5, x, y, z) <= 0", "形", True),
    ("flow", "形: at(f, t=1) <= 0", "形", True),
    # 名前が x, y, z なら, 1 行ずつ書いた座標も立体の軸
    ("tank", "濃い所: u >= 0.5", "濃い所", True),
    # 3 つ目の座標が時刻や条件の値なら, 印を書いたときだけ立体にする
    ("plane", "暖かい所: u >= 0.5", "暖かい所", None),
    ("plane", "暖かい所: at(u, t=0.5) >= 0.5", "暖かい所", None),
    ("plane", "暖かい所 (立体): u >= 0.5", "暖かい所", True),
    ("plane", "暖かい所 (細かさ 64): u >= 0.5", "暖かい所", 64),
    ("speeds", "速い所: u >= 0.5", "速い所", None),
    ("speeds", "速い所 (立体): u >= 0.5", "速い所", True),
    # ほかの値と並べる式, 比べない式, 座標が 2 つの式は, 今までどおりの図と表
    ("shape", "中 (x と並べる): f <= 0", "中", None),
    ("shape", "距離: f", "距離", None),
    ("heat", "暖かい所: u >= 0.5", "暖かい所", None)
])
def test_solid_is_read(
    name: str, line: str, title: str, cells: Optional[int]
) -> None:
    """
    3 つの座標を比べる式を, 立体の表面として ML-Found に渡す

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    title: str
        使う値の名前
    cells: Optional[int]
        軸 1 つを分ける数 (決めていなければ True, 立体にしない式なら None)

    Returns
    ----------
    None
    """
    reading = read(name, line)
    assert [fault.sentence for fault in reading.faults] == []
    use = compose_config(reading)["uses"][title]
    assert use.get("surface") is cells or use["surface"] == cells


@pytest.mark.parametrize(("formula", "fixed"), [
    ("f <= 0", "f(0.5, x, y, z) <= 0"),
    ("f(t, x, y, z) >= t", "f(0.5, x, y, z) >= 0.5"),
    ("u[:, 0] <= 0", "at(u, t=0.5)[:, 0] <= 0"),
    ("abs(d(f, t)) <= 0.1", "abs(at(d(f, t), t=0.5)) <= 0.1")
])
def test_moving_solid_is_told(formula: str, fixed: str) -> None:
    """
    時刻もある式は 1 つの断面の図にし, 立体で受け取る書き方を伝える. その式を写
    せば立体になる

    Parameters
    ----------
    formula: str
        4 つの座標を比べる式
    fixed: str
        時刻を決まった数に替えた式

    Returns
    ----------
    None
    """
    reading = read("flow", f"形: {formula}")
    note, = reading.notes
    assert reading.faults == [] and "surface" not in reading.uses["形"]
    assert note.field == "uses" and f"「{fixed}」のように" in note.message

    turned = read("flow", f"形: {fixed}")
    assert turned.faults == turned.notes == []
    assert turned.uses["形"]["surface"] is True


def test_unsure_solid_is_asked() -> None:
    """
    3 つ目の座標が立体の軸か分からなければ, 断面の図になることを伝える. 平面と
    時刻の式では, 時刻ごとに見る図が普通なので伝えない
    """
    note, = read("speeds", "速い所: u >= 0.5").notes
    assert "x、y、速さ を軸にすることを、名前の後の「(立体)」で" in note.message
    for name, line in (("speeds", "速い所 (立体): u >= 0.5"),
                       ("speeds", "速さ: u"), ("plane", "暖かい所: u >= 0.5")):
        assert read(name, line).notes == []


@pytest.mark.parametrize(("name", "line", "told"), [
    ("shape", "形 (立体): f",
     "立体にする式には、= か <= か >= が必要です。表面だけなら「表面: f(x, y, z)"
     " = 0」、中の詰まった立体なら「形: f(x, y, z) <= 0」のように"),
    ("shape", "形 (細かさ 1000): f <= 0", "8 から 256 の整数で書いてください"),
    ("shape", "形 (細かさ 細かい): f <= 0", "8 から 256 の整数で書いてください"),
    ("shape", "形: cat(x, y, z, dim=1) <= 0", "1 点の値が 3 個あるので"),
    ("shape", "形: mean(f) <= 0", "全ての点で 1 つの数になっています。"),
    ("heat", "所 (立体): u <= 0.5",
     "座標が 3 つ必要です (この式の座標は 2 つ)。"),
    ("flow", "形 (立体): f <= 0",
     "(この式の座標は 4 つ)。t を決まった数に替えて、「f(0.5, x, y, z) <= 0」の"
     "ように書いてください。"),
    ("flow", "表面: f(t, x, y, z) = 0",
     "(この式の座標は 4 つ)。t を決まった数に替えて、「f(0.5, x, y, z) = 0」のよ"
     "うに書いてください。"),
    ("place", "形 (立体): p <= 0", "(この式の座標は 0 つ、値の形は 8 x 2)。"),
    # 等しい所だけの図は, ほとんどの点が 0 で何も見えない
    ("plane", "線: u = 0.5",
     "「u <= 0.5」と書くと、条件を満たす所が 1、ほかが 0 の図になり、その境目が"
     "等しい所です。3 つの座標を軸にした立体の図と STL のファイルで受け取るなら、"
     "名前の後に「(立体)」と書いてください。"),
    ("heat", "線: u = 0.5",
     "2 つの座標を軸にした輪郭の図と DXF (図面) のファイルで受け取るなら、名前の"
     "後に「(輪郭)」と書いてください。"),
    ("wave", "信号: G(受ケ)", "受ケ という名前がありません。"),
    ("wave", "信号 (送リ と並べる): G(受け)",
     "並べる値「送リ」の書き方が合いません。送リ という名前がありません。"),
    ("wave", "信号 (並べる): G(受け)", "「並べる」を読めません。"),
    ("wave", "戻し: G(受け)", "「戻しの見本: G(受け)」のように書きます。"),
    ("wave", "信号: G(受け)\n信号: G(送り)",
     "「信号 2: G(送り)」のように書きます。"),
    # 1 件ごとに決まらない値と, 件のそろわない値
    ("wave", "平均: mean(G(受け))",
     "全ての件で 1 つの数になっています。1 件ごとに値が決まる式に"),
    ("wave", "平均の波: mean(戻し, dim=0)", "全ての件で 1 x 64 の値 1 つに"),
    ("heat", "平均: mean(u)", "全ての点で 1 つの数になっています。"),
    ("law", "平均: mean(f(x, z))", "全ての件で 1 つの数になっています。"),
    # 乱数で作る値を, 全体でまとめた値と, 1 つだけ取り出した値
    ("make", "平均: mean(G(normal(件数, 4)))",
     "乱数で作る 1 件ごとの値にならず、全体で 1 つの数になっています。作る 1 件ご"
     "とに値が決まる式にしてください。まとめた値を見たいときは、「結果の確認に使"
     "う値」に書いてください。"),
    ("make", "平均の波: mean(G(normal(件数, 4)), dim=0)",
     "全体で 64 の値 1 つになっています。"),
    ("make", "端: G(normal(100, 4))[0, 0]", "全体で 1 つの数になっています。"),
    ("heat", "温度 (pi と並べる): u",
     "並べる値「pi」は、使う値と件や点がそろわないので、並べられません。"),
    ("survey", "円 (輪郭): 横^2 + 奥^2 <= 長さ^2",
     "輪郭にするには、座標が 2 つ必要です (この式の座標は 0 つ)。"),
    ("survey", "分布 (横 と並べる): 予測",
     "並べる値「横」は、使う値と件や点がそろわないので、並べられません。"),
    # 計算するたびに引き直す乱数
    ("sense", "信号 (今 と並べる): x",
     "並べる値「今」は、使う値と件や点がそろわないので、並べられません。"),
    ("sense", "信号 (元 + normal(60) と並べる): x",
     "並べる値「元 + normal(60)」は、使う値と件や点がそろわないので、"),
    ("make", "波形: G(normal(件数, 5))",
     "モデル G が受け取る値は 1 件に 4 個ですが、normal(件数, 5) は 1 件に 5 "
     "個です。"),
    ("make", "波形: G(波)", "1 件に 4 個ですが、波 は 1 件に 64 個です。")
])
def test_wrong_use_is_told(name: str, line: str, told: str) -> None:
    """
    使えない式は, 書き出す前に, 学習の後に使う値の行の直す所として伝える

    Parameters
    ----------
    name: str
        課題の名前
    line: str
        使う値の行
    told: str
        文の一部

    Returns
    ----------
    None
    """
    fault, = read(name, line).faults
    assert (fault.field, fault.line) == ("uses", len(line.splitlines()))
    assert told in fault.sentence


@pytest.mark.parametrize("line", [
    "波形: G(normal(件数, 4))", "平均: mean(G(normal(件数, 4)), dim=1)",
    "波形: G(normal(100, 4))", "平均の波: mean(G(normal(100, 4)), dim=0)"
])
def test_drawn_rows_are_kept(line: str) -> None:
    """
    作る 1 件ごとに決まる値と, 作る数を式に決めて並びにした値は, そのまま使える

    Parameters
    ----------
    line: str
        使う値の行

    Returns
    ----------
    None
    """
    assert not read("make", line).faults


def test_count_is_only_for_uses() -> None:
    """
    件数という名前は, 学習の式では使えない. データと, 座標の乱数の両方は使えない
    """
    names, _, data = TASKS["make"]
    reading = read_compose(names, "誤差: mse(G(normal(件数, 4)), 波)",
                           data=data)
    assert "の 件数 は、式では使えません。" in reading.faults[0].sentence

    reading = read_compose("x: 0..1\nu: モデル 2 -> 1",
                           "誤差: mse(u(cat(x, x, dim=1)), 0 * x)",
                           data={"y": [1]}, uses="両方: y * noise(x)")
    assert "データと、範囲から取る座標 (x) の両方は使えません" in (
        reading.faults[0].sentence
    )


@pytest.mark.parametrize(("name", "lines"), [
    ("wave", ["G の値 (受け, 送り と並べる): G(受け)"]),
    ("heat", ["u の値: u(x, t)"]),
    # 作るモデルを, 見分けるモデルより先に出す
    ("make", ["G の値: G(normal(件数, 4))",
              "C の値: C(G(normal(件数, 4)))"]),
    # 最後に出る値を, 途中の値より先に出す
    ("squeeze", ["G の値 (image と並べる): G(E(image))", "E の値: E(image)"]),
    ("place", [])
])
def test_uses_are_suggested(name: str, lines: list[str]) -> None:
    """
    書いた式で使っているモデルから, そのまま写せる行を候補にする

    Parameters
    ----------
    name: str
        課題の名前
    lines: list[str]
        候補の行

    Returns
    ----------
    None
    """
    assert [row["write"] for row in use_samples(read(name))] == lines
    copied = read(name, "\n".join(lines))
    assert [fault.sentence for fault in copied.faults] == []


def test_model_inside_loop_is_not_suggested() -> None:
    """
    繰り返しの中だけで使うモデルは, 1 回分の値を渡せないので候補にしない
    """
    reading = read_compose(
        "F: モデル 2 -> 1\npos: 50 回, 始め normal(64, 2), 次 pos + F(pos)",
        "着く: mean(pos[-1]^2)"
    )
    assert reading.faults == [] and use_samples(reading) == []


def test_question_shows_own_uses_first() -> None:
    """
    問いの見本の先頭に, 書いた式から作った候補を並べる. ほかの欄に直す所が残る
    間は, 決まった見本だけにする
    """
    problem = answer(composed("heat"), USES, "平均: mean(u)")
    items = {item["id"]: item for item in questions(problem)}
    assert [row["write"] for row in items[USES]["examples"]] == [
        "u の値: u(x, t)", *(row["write"] for row in USE_SAMPLES)
    ]
    assert not items[USES]["required"] and items[USES]["ask"]

    broken = answer(problem, f"{PART}.compose.terms", "方程式: d(w, t) = 0")
    items = {item["id"]: item for item in questions(broken)}
    assert items[USES]["examples"] == USE_SAMPLES


def test_uses_are_written_only_when_answered(tmp_path: Path) -> None:
    """
    書いた式は config と README に出る. 書かなければ, uses の項目ごと書かない
    (uses を知らない ML-Found でも学習できるように)
    """
    for name, count in (("heat", 1), ("spring", 0)):
        problem = composed(name)
        make_project(problem, tmp_path / name)
        config = yaml.safe_load((
            tmp_path / name / "configs/default/train.yaml"
        ).read_text(encoding="utf-8"))
        text = (tmp_path / name / "README.md").read_text(encoding="utf-8")
        assert len(config["compose"].get("uses", {})) == count
        assert text.count("学習の後に使う値 (`温度`)") == count
        assert text.count("学習の後に使う値:\n\n```text") == count


@pytest.mark.parametrize("line", [
    "答え: policy(qa, qa_mask)", "読んだ文: qa", "答え: 出力",
    "答え: argmax(出力, dim=-1)"
])
def test_written_texts_are_not_uses(line: str) -> None:
    """
    学習済みのモデルが書く文は, 書かなくても推論の段階で受け取れる. 使う値の欄に書い
    たら, それを伝え, 候補にも出さない

    Parameters
    ----------
    line: str
        使う値の行

    Returns
    ----------
    None
    """
    names = ("qa: 文 問い に続けて 答え\npolicy: 学習済みのモデル Qwen/Small, LoRA 8\n"
             "出力 = policy(qa, qa_mask)")
    reading = read_compose(names, "誤差: ce(出力, qa_labels)",
                           data={"問い": [1], "答え": [1]}, uses=line)
    fault, = reading.faults
    assert fault.field == "uses"
    assert "書かなくても、推論の段階で受け取れます。" in fault.message
    assert use_samples(reading) == []


@pytest.mark.parametrize("tuned, formula, measure", [
    (True, "logp(policy(qa, qa_mask), qa_labels)",
     "mean(logp(policy(qa, qa_mask), qa_labels))"),
    (True, "点", "mean(点)"),
    (True, "ce(出力, qa_labels)", "ce(出力, qa_labels)"),
    (True, "softmax(出力, dim=-1)", ""),
    # 調整しない学習済みのモデルが付ける点数
    (False, "logp(judge(qa, qa_mask), qa_labels)",
     "mean(logp(judge(qa, qa_mask), qa_labels))")
])
def test_scores_of_answers_are_measured(
    tuned: bool, formula: str, measure: str
) -> None:
    """
    答えの文に付ける点数には, モデルが書く文の案内を出さず, 学習の中で測る行を伝え
    る. 伝えたとおりに書くと, 直す所が無くなる

    Parameters
    ----------
    tuned: bool
        調整したモデルの点数か (False なら, 固定した学習済みのモデルの点数)
    formula: str
        使う値の式
    measure: str
        「結果の確認に使う値」に書く式 (決められなければ空)

    Returns
    ----------
    None
    """
    names = "\n".join([
        "qa: 文 問い に続けて 答え", "policy: 学習済みのモデル Qwen/Small, LoRA 8",
        *([] if tuned else ["judge: 学習済みのモデル Qwen/Small, 固定"]),
        "出力 = policy(qa, qa_mask)", "点 = logp(出力, qa_labels)"
    ])
    data = {"問い": [1], "答え": [1]}
    term = "誤差: ce(出力, qa_labels)"
    judged = "logp(judge(qa, qa_mask), qa_labels)"
    judged = "" if tuned else f" + 0 * mean({judged})"
    fault, = read_compose(names, term + judged, data=data,
                          uses=f"点数: {formula}").faults
    assert "書かなくても" not in fault.message
    assert f"「{formula}」のように、言語モデルの出す値から" in fault.message
    if not measure:
        assert "1 つの数になる式を書いてください。" in fault.message
        return
    line = f"点数: {measure}"
    assert f"「結果の確認に使う値」に「{line}」と書いて" in fault.message
    again = read_compose(names, term + judged, line, data=data)
    assert again.faults == []
    assert [note for note in again.notes if note.field == "measures"] == []
