"""
役割「式で組み立てる」の, 求める値の始めの値を入れたデータから計算する書き方と, そ
う書けないときの直し方のテスト
"""

import re
from typing import Optional

import pytest

from ml_quest.compose import read_compose
from ml_quest.compose_lines import Fault

# 1 歩ごとに進んだ距離と曲がった角度の記録から, 台車の道を直す課題のデータ
WALK = {"進み": [1], "曲がり": [1], "x": [2]}
PATH = """
向き: 120 回, 始め 0, 次 向き + 曲がり[step, 0]
横: 120 回, 始め 0, 次 横 + 進み[step, 0] * cos(向き)
縦: 120 回, 始め 0, 次 縦 + 進み[step, 0] * sin(向き)
直す前 = stack(横, 縦, dim=1)
"""
STEPS = "歩幅: sum((場所[1:] - 場所[:-1])^2)"

# モデルを学習する課題にする行
MODEL = "f: モデル x -> 2\n"


def faults_of(names: str, measures: Optional[str] = None) -> list[Fault]:
    """
    道を直す課題の, 直す所を返す関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え

    Returns
    ----------
    faults: list[Fault]
        直す所
    """
    terms = STEPS + ("\n合わせる: mean((f(x) - x)^2)" if MODEL in names else "")
    faults = read_compose(names, terms, measures, data=WALK).faults

    return faults


@pytest.mark.parametrize(("row", "unknown"), [
    # 列そのもの, 列の計算, 列をつないだ値, 全ての行をまとめた値, 1 行の値
    ("場所: 求める 件ごと x 2, 始め x",
     {"shape": [2], "each": True, "start": "x"}),
    ("場所: 求める 120 x 2, 始め 2 * x^2 + 1",
     {"shape": [120, 2], "start": "2 * x^2 + 1"}),
    ("場所: 求める 件ごと x 2, 始め cat(進み, 曲がり, dim=1)",
     {"shape": [2], "each": True, "start": "cat(進み, 曲がり, dim=1)"}),
    ("場所: 求める 2, 始め mean(x, dim=0)",
     {"shape": [2], "start": "mean(x, dim=0)"}),
    ("場所: 求める 2, 始め x[0]", {"shape": [2], "start": "x[0]"}),
    # 範囲と対数は, 始めの値と一緒に残る
    ("場所: 求める 120 x 2, 対数, 1..5, 始め clip(x, 1, 5)",
     {"shape": [120, 2], "log": True, "low": 1, "high": 5,
      "start": "clip(x, 1, 5)"}),
    # 足す乱数の大きさも, データから決められる
    ("場所: 求める 120 x 2, 始め 16 通り, 始め x + std(x) * normal(120, 2)",
     {"shape": [120, 2], "start": "x + std(x) * normal(120, 2)"})
])
def test_start_is_calculated_from_data(row: str, unknown: dict) -> None:
    """
    値を直接求めるだけの課題では, 始めの値にデータの列と, 列の式を書ける
    """
    reading = read_compose(row, STEPS, None, data=WALK)
    assert reading.faults == [] and reading.unknowns == {"場所": unknown}


@pytest.mark.parametrize(("rows", "row"), [
    # 繰り返しで計算した道, 道に足す乱数, 対数で動かす値, 道の終わり, 繰り返しの状態
    (PATH, "場所: 求める 121 x [横, 縦], 始め 直す前"),
    (PATH, "場所: 求める 121 x 2, 始め 直す前 + std(x) * normal(121, 2)"),
    (PATH, "場所: 求める 121 x 2, 対数, 1..5, 始め 直す前"),
    (PATH, "場所: 求める 2, 始め 直す前[-1]"),
    (PATH, "場所: 求める 121 x 2, 始め stack(横, 縦, dim=1)"),
    # 列をつないだ途中の量, 途中の量から計算する途中の量, 乱数の大きさ
    ("道 = cat(進み, 曲がり, dim=1)\n", "場所: 求める 件ごと x 2, 0..5, 始め 道"),
    ("真ん中 = mean(x, dim=0)\n幅 = 真ん中 + 1\n",
     "場所: 求める 120 x 2, 始め x - 真ん中 * 幅"),
    # 同じ回数の繰り返しに, 求める値で進める値があっても, 使わなければ関係ない
    (f"{PATH}車: 120 回, 始め zeros(2), 次 車 + 場所[0]\n",
     "場所: 求める 121 x 2, 始め 直す前"),
    ("幅 = std(x)\n", "場所: 求める 120 x 2, 始め x + 幅 * normal(120, 2)")
])
def test_start_is_calculated_from_rows_and_loops(rows: str, row: str) -> None:
    """
    データと決まっている値だけから計算する途中の量と, 繰り返しで計算した値は, 名
    前のまま始めの値に書ける
    """
    reading = read_compose(rows + row, STEPS, None, data=WALK)
    assert reading.faults == []
    assert reading.unknowns["場所"]["start"] == row.partition("始め ")[2]


@pytest.mark.parametrize(("rows", "begin", "messages"), [
    # 求める値を使う途中の量と, 学習の進み具合を使う途中の量
    ("y: 求める 2\n幅 = y + 1\n", "x + 幅", [
        "幅 の計算には、学習の間に変わる y が要るので、使えません。",
        "使えるのは、決まっている値と、入れたデータと、それだけから計算する値です。"
    ]),
    ("幅 = 1 + progress\n", "幅 * x", [
        "幅 の計算には、学習の間に変わる progress が要るので、使えません。"
    ]),
    # 一緒に進むほかの値を通して, 求める値を使う
    ("y: 求める 2\na: 5 回, 始め x[0], 次 a + b\nb: 5 回, 始め y, 次 b + 1\n",
     "a[:1] + x", [
        "a の計算には、学習の間に変わる y が要るので、使えません。"
    ]),
    # 1 回ごとの値
    ("向き: 120 回, 始め 0, 次 向き + 角\n角 = 曲がり[step, 0]\n", "x + 角", [
        "角 は、今の回数の step を使うので、繰り返しの中でだけ計算する値です。"
    ]),
    # 計算のたびに引き直す乱数
    ("揺れ = 0.1 * normal(120, 2)\n", "x + 揺れ", [
        "揺れ は、計算のたびに引き直す乱数を使うので、使えません。",
        "「始め x + 0.1 * normal(3)」のように、始めの値の式に直接書いてください。"
    ])
])
def test_changing_row_is_not_a_start(
    rows: str, begin: str, messages: list[str]
) -> None:
    """
    学習の間に変わる値, 1 回ごとの値, 引き直す乱数から計算する途中の量を始めの値
    に書いたときは, 使えない理由を伝える
    """
    row = f"場所: 求める 120 x 2, 始め {begin}"
    fault, = faults_of(rows + row)
    assert fault.text == row and fault.example == ""
    assert all(message in fault.message for message in messages)


def test_correction_keeps_its_settings() -> None:
    """
    差を 0 から求める 2 行で書いた課題の設定は, 始めの値にデータを使えるようにな
    っても変わらない
    """
    rows = f"{PATH}場所 = 直す前 + 場所の直し\n場所の直し: 求める 121 x 2, 始め 0"
    reading = read_compose(rows, STEPS, None, data=WALK)
    assert reading.faults == [] and reading.constants == {}
    assert reading.unknowns == {"場所の直し": {"shape": [121, 2], "start": 0}}
    assert reading.values == {
        "直す前": "stack(横, 縦, dim=1)", "場所": "直す前 + 場所の直し"
    }


@pytest.mark.parametrize(("row", "message", "example"), [
    # 表の列は, 1 行に 1 つの値でも (件数 x 1) で渡る
    ("場所: 求める 件ごと, 始め 進み", "[:, 0] で値の並びにしてください。",
     "場所: 求める 件ごと, 始め 進み[:, 0]"),
    ("場所: 求める 120, 0..5, 始め 2 * 進み", "[:, 0] で値の並びにしてください。",
     "場所: 求める 120, 0..5, 始め (2 * 進み)[:, 0]"),
    ("場所: 求める 3, 始め mean(x, dim=0)",
     "求める値の個数 (3) か、始めの値の式を直してください。", ""),
    ("場所: 求める 件ごと x 3, 始め x",
     "求める値の個数 (件数 x 3) か、始めの値の式を直してください。", ""),
    # 120 回の繰り返しで計算した値は, 始めの値を含めて 121 個
    (f"{PATH}場所: 求める 120 x 2, 始め 直す前",
     "始めの値 直す前 (121 x 2) の大きさが、求める値の大きさと合いません。求める値の"
     "個数 (120 x 2) か、始めの値の式を直してください。", ""),
    # 件の並びは, 1 件の中の値の並びには当てはまらない
    ("場所: 求める 件ごと x 120, 始め x[:, 0]",
     "求める値の個数 (件数 x 120) か、始めの値の式を直してください。", "")
])
def test_start_of_another_size_is_told(
    row: str, message: str, example: str
) -> None:
    """
    求める値と大きさの合わない列を始めの値に書いたときは, 何を直すかを伝える
    """
    fault, = faults_of(row)
    assert fault.message.endswith(message) and fault.example == example
    assert not example or faults_of(example) == []


def test_missing_count_is_filled_from_the_start() -> None:
    """
    個数を書かずに, 始めの値に表の列を書いたときは, 件ごとに求める行を見せる
    """
    form = "ずれ: mean((場所 - {})^2)"
    fault, = read_compose("場所: 求める 0..5, 始め x", form.format("進み"), None,
                          data=WALK).faults
    assert fault.example == "場所: 求める 件ごと x 2, 0..5, 始め x"
    assert "個数を書かないと 1 つの数になり" in fault.message
    assert read_compose(fault.example, form.format("x"), None,
                        data=WALK).faults == []


def test_start_from_a_row_of_itself_is_told_once() -> None:
    """
    自分自身に戻る途中の量を始めの値に書いても, 直す所は, その途中の量の行だけに
    出る
    """
    fault, = faults_of("a = b + 1\nb = a + x\n場所: 求める 120 x 2, 始め a")
    assert fault.text == "a = b + 1" and "自身に戻ります" in fault.message


@pytest.mark.parametrize(("rows", "row", "example"), [
    # 繰り返しで, 記録を 1 歩ずつ足した道
    (PATH, "場所: 求める 121 x [横, 縦], 始め 直す前",
     "「場所 = 直す前 + 場所の直し」と「場所の直し: 求める 121 x [横, 縦], 始め 0」"),
    # 列をつないだ値, 列そのもの, 列の計算
    ("道 = cat(進み, 曲がり, dim=1)\n", "場所: 求める 120 x 2, 始め 道",
     "「場所 = 道 + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 0」"),
    ("", "場所: 求める 120 x 2, 始め 2 * x^2 + 1",
     "「場所 = 2 * x ^ 2 + 1 + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 0」"),
    # 足した乱数は, 差の始めの値に残す
    ("", "場所: 求める 120 x 2, 始め 0.1 * normal(120, 2) + x",
     "「場所 = x + 場所の直し」と「場所の直し: 求める 120 x 2, "
     "始め 0.1 * normal(120, 2)」")
])
def test_model_task_starts_from_a_correction(
    rows: str, row: str, example: str
) -> None:
    """
    モデルを学習する課題では, 始めの値をデータを読む前に決めるので, データから計
    算した値と差の和に分ける 2 行を伝える
    """
    fault, = faults_of(MODEL + rows + row)
    assert fault.text == row and fault.example == example
    assert "モデルを学習する課題では、始めの値を、データを読む前に" in fault.message
    assert "学習の間に変わる" not in fault.message
    fixed = "\n".join(re.findall("「(.+?)」", example))
    assert faults_of(MODEL + rows + fixed) == []


@pytest.mark.parametrize(("ends", "limits"), [
    ("0..5", "「場所の下限: 場所 >= 0」と「場所の上限: 場所 <= 5」を書いて"),
    ("0 以上", "に「場所の下限: 場所 >= 0」を書いて"),
    ("5 以下", "に「場所の上限: 場所 <= 5」を書いて")
])
def test_range_moves_to_conditions(ends: str, limits: str) -> None:
    """
    求める値の範囲は, 差の範囲とは違うので, 例から除き, 守る条件に書くように伝え
    る
    """
    fault, = faults_of(f"{MODEL}場所: 求める 120 x 2, {ends}, 始め x")
    assert limits in fault.message
    assert fault.example == (
        "「場所 = x + 場所の直し」と「場所の直し: 求める 120 x 2, 始め 0」"
    )


@pytest.mark.parametrize("row", [
    # 全ての件をまとめた値と, 決まった番号の件の値は, 渡す件が変わると値も変わる
    f"{MODEL}場所: 求める 2, 始め mean(x, dim=0)",
    f"{MODEL}場所: 求める 2, 始め x[0]",
    f"{MODEL}真ん中 = mean(x, dim=0)\n場所: 求める 2, 始め 真ん中 + 1",
    # 対数で動かす値は, 差を足すと 0 以下になることがある
    f"{MODEL}場所: 求める 120 x 2, 対数, 1..5, 始め x",
    f"{MODEL}{PATH}場所: 求める 121 x 2, 対数, 1..5, 始め 直す前"
])
def test_summary_of_data_is_written_as_a_number(row: str) -> None:
    """
    差の和に分けると答えが変わる課題では, 例を出さず, 数で書くように伝える
    """
    fault, = faults_of(row)
    assert fault.example == ""
    assert "「始め 2.5」のように数で書いてください。" in fault.message


@pytest.mark.parametrize("model", ["", MODEL])
def test_known_value_from_data_is_written_as_a_number(model: str) -> None:
    """
    最良の値にデータから計算した値を書いたときは, 理由と, 数で書くことを伝える
    """
    fault, = faults_of(f"{model}場所: 求める 2",
                       "ずれ (最良 mean(x)): sum(場所)")
    assert fault.example == "" and "学習の間に変わる" not in fault.message
    assert fault.message.endswith(
        "x は、入れたデータの値なので使えません。先に計算して、「最良 2.5」のよう"
        "に数で書いてください。"
    )


@pytest.mark.parametrize("row", [
    "y: 求める 2\n場所: 求める 120 x 2, 始め x + y",
    f"{MODEL}y: 求める 2\n幅 = y + 1\n場所: 求める 120 x 2, 始め x + 幅",
    f"{MODEL}場所: 求める 120 x 2, 始め f(x)",
    "場所: 求める 120 x 2, 始め progress * x",
    # 足す乱数の大きさも使えない値から決める式は, 差の始めの値にも書けない
    f"{MODEL}場所: 求める 120 x 2, 始め x + std(x) * normal(120, 2)",
    f"{MODEL}幅 = std(x)\n場所: 求める 120 x 2, 始め x + 幅 * normal(120, 2)"
])
def test_moving_start_has_no_correction(row: str) -> None:
    """
    求める値, モデル, 学習の進み具合を使う始めの値には, 学習の間に変わる値は使え
    ないことを伝える. 直した行の例を作れないときも同じ
    """
    messages = [fault.message for fault in faults_of(row)]
    assert any("学習の間に変わる値です" in text for text in messages)
    assert not any("データを読む前" in text for text in messages)
