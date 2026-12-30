"""
式を組み立てて学習した実験 (ML-Found の compose) の結果を伝える文のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from ml_quest.composed import (
    RANGES_TABLE, SHARED_TABLE, STARTS_TABLE, STOPPED_TABLE, has_aim
)
from ml_quest.verdict import (
    MISSING_EVALUATION, MISSING_TITLE, NOT_RECORDED, Evaluation, Verdict,
    verdict_of
)
from ml_quest.verdict_files import (
    MAX_COMPARE_FILES, read_unmet, read_verdict
)

# 比べる相手の名前 (ML-Found が書く文)
BEFORE = "学習する前の状態"
TRIED = "無作為に 2,000 回試した中で最も良い解"


def aim(name: str, value: Any, base: Any) -> dict[str, Any]:
    """
    式ごとの値の表の, 小さくする式の行を作る関数

    Parameters
    ----------
    name: str
        式の名前
    value: Any
        学習した後の値
    base: Any
        比べる相手の値

    Returns
    ----------
    row: dict[str, Any]
        行
    """
    row = {"name": name, "formula": "mean(u^2)", "kind": "小さくする",
           "value": value, "value_baseline": base, "worst": None}

    return row


def condition(
    name: str, value: Any, base: Any, worst: Any, **more: Any
) -> dict[str, Any]:
    """
    式ごとの値の表の, 満たす式の行を作る関数

    Parameters
    ----------
    name: str
        式の名前
    value: Any
        学習した後の, 破った量の 2 乗の平均
    base: Any
        比べる相手の値
    worst: Any
        最も大きく破った量
    more: Any
        書き換えるか足す列 (formula, worst_share)

    Returns
    ----------
    row: dict[str, Any]
        行
    """
    row = {"name": name, "formula": "u(0) == 0", "kind": "満たす",
           "value": value, "value_baseline": base, "worst": worst, **more}

    return row


def tables(
    rows: list[dict[str, Any]], measures: Optional[dict[str, tuple]] = None,
    rival: str = BEFORE, searched: bool = False, broken: float = 0.0
) -> list[Evaluation]:
    """
    ML-Found が残す表を作る関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行
    measures: Optional[dict[str, tuple]] = None
        測る値の名前から, 向き (None なら書かない), 値, 比べる相手の値, 既知の
        最良の値 (省ける)
    rival: str = BEFORE
        比べる相手の名前
    searched: bool = False
        勾配を使わずに探した課題の, 試した回数の表も作るか
    broken: float = 0.0
        試した回数の表の, 条件を破った量 (守れたとみなすずれは 0)

    Returns
    ----------
    evaluations: list[Evaluation]
        評価
    """
    evaluations = [Evaluation(
        name="terms", split="test", kind="table", rows=rows,
        total_rows=len(rows), columns=list(rows[0]),
        better={"value": "lower"}, baseline=rival
    )]
    if measures:
        row, better = {}, {}
        for name, (side, value, base, *known) in measures.items():
            row.update({name: value, f"{name}_baseline": base})
            row.update({f"{name}_known": item for item in known})
            if side is not None:
                better[name] = side
        evaluations.append(Evaluation(
            name="measures", split="test", kind="table", rows=[row],
            total_rows=1, columns=list(row), better=better, baseline=rival
        ))
    if searched:
        row = {"method": "anneal", "tried": 2000, "cost": 1.0,
               "broken": broken}
        evaluations.append(Evaluation(
            name="search", split="train", kind="table", rows=[row],
            total_rows=1, columns=list(row), baseline=rival
        ))

    return evaluations


def judge(*args: Any, **kwargs: Any) -> Verdict:
    """
    表の判定を返し, 良し悪しの色と理由を付けないことを確かめる関数

    Parameters
    ----------
    args: Any
        tables に渡す値
    kwargs: Any
        tables に渡す名前付きの値

    Returns
    ----------
    verdict: Verdict
        判定
    """
    verdict = verdict_of(tables(*args, **kwargs))
    assert verdict.level in ("unclear", "unknown")
    assert verdict.reason is None and verdict.chance is None
    assert verdict.text and verdict.split == "test"

    return verdict


def test_worse_measure_is_a_caution() -> None:
    """
    式の値が良くなっても, 測る値が学習前より悪ければ注意とし, 結論, 次にするこ
    と, 数の順に伝えることを確かめる関数 (雑音から波形を作る課題の値)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("分布の差", -0.002145, 2.017)]
    measures = {"平均の波形のずれ": ("lower", 0.45702, 0.32004)}
    verdict = judge(rows, measures)
    assert verdict.level == "unclear"
    assert verdict.title == "学習前より悪い値があります"
    assert verdict.text == (
        "「平均の波形のずれ」は学習前より悪い値です。値が悪くても使えることは"
        "あるので、結果の中身も見て決めてください。学習の回数や学習率を変えて"
        "、学習し直すこともできます。値は「平均の波形のずれ」が 0.457 (学習前"
        "は 0.32、小さいほど良い値) です。"
    )

    # 勾配を使わずに探した課題には, 学習率が無い
    verdict = judge(rows, measures, TRIED, True)
    assert verdict.title == "ランダム探索より悪い値があります"
    assert "試す回数を増やして、探し直すこともできます。" in verdict.text
    assert "学習" not in verdict.text


@pytest.mark.parametrize("side", [None, "lower"])
def test_best_solution_is_told_as_reached(side: Optional[str]) -> None:
    """
    既知の最良の値に届いた解は, 使った量が増えていても注意にしないことを確かめ
    る関数 (線形計画の値)

    Parameters
    ----------
    side: Optional[str]
        使った量の向き

    Returns
    ----------
    None
    """
    rows = [aim("利益", -1887.5, -1865.4978),
            condition("費用", 0.0, 0.0, 0.0)]
    measures = {"利益の合計": ("higher", 1887.5, 1865.4978, 1887.5),
                "使ったお金": (side, 1500.0, 1497.9897)}
    verdict = judge(rows, measures, TRIED)
    assert verdict.level == "unknown"
    assert verdict.title == "既知の最良の値に届きました"
    note = "" if side is None else "、小さいほど良い値"
    assert verdict.text == (
        "「利益の合計」は既知の最良の値に届きました。条件「費用」は守れていま"
        "す。比べる相手はランダム探索 (2,000 回) の最良解です。値は「利益の合"
        "計」が 1,887.5 (ランダム探索は 1,865.5、既知の最良の値は 1,887.5)、"
        f"「使ったお金」が 1,500 (ランダム探索は 1,498{note}) です。"
    )

    # 条件を破って届いた値は, 良いとも悪いとも言わない
    broken = [rows[0], condition("費用", 9.0, 0.0, 3.0)]
    verdict = judge(broken, measures, TRIED)
    assert verdict.level == "unclear"
    assert verdict.title == "守れていない条件があります"
    assert "届きました" not in verdict.text and "使える" not in verdict.text

    # モデルを学習する課題では, 別の測る値が悪ければ注意
    level = "unknown" if side is None else "unclear"
    assert judge(rows[:1], measures).level == level


def test_measure_without_direction_is_only_shown() -> None:
    """
    向きを書いていない測る値は, 良し悪しを付けずに数だけを出すことを確かめる関
    数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("費用", 2.0, 3.0)]
    verdict = judge(rows, {"使ったお金": (None, 1500.0, 1498.0)})
    assert verdict.level == "unknown"
    assert verdict.title == "学習前より良い値になりました"
    assert verdict.text == (
        "「費用」は学習前より良い値です。値は「費用」が 2 (学習前は 3)、「使"
        "ったお金」が 1,500 (学習前は 1,498) です。"
    )

    # 数にならなければ, 向きが無くても注意
    lost = judge(rows, {"使ったお金": (None, None, 1498.0)})
    assert lost.level == "unclear"


@pytest.mark.parametrize(("value", "known", "told", "note"), [
    (1.009, 1.0, "は既知の値に届きました。", "既知の値は 1)"),
    (0.991, 1.0, "は既知の値に届きました。", "既知の値は 1)"),
    (1.25, 1.0, "は既知の値とは違う値です。", "既知の値は 1、差は 25%)"),
    (-1.0, 1.0, "は既知の値とは違う値です。", "既知の値は 1、差は 200%)"),
    # 既知の値が 0 なら, 比べる相手の値の 1%. 差の割合は出せない
    (0.002, 0.0, "は既知の値に届きました。", "既知の値は 0)"),
    (0.02, 0.0, "は既知の値とは違う値です。", "既知の値は 0)")
])
def test_known_value_without_direction_is_told(
    value: float, known: float, told: str, note: str
) -> None:
    """
    向きを書いていない測る値も, 既知の値に届いたかを伝えることを確かめる関数

    Parameters
    ----------
    value: float
        学習した後の値
    known: float
        既知の値
    told: str
        結論の文
    note: str
        値に添える括弧の終わり

    Returns
    ----------
    None
    """
    met = "届き" in told
    measures = {"着いた所": (None, value, 0.3, known)}
    verdict = judge([aim("費用", 2.0, 3.0)], measures)
    assert verdict.level == "unknown"
    assert verdict.title == (
        "既知の値に届きました" if met else
        "学習前より良い値ですが、既知の値とは違います"
    )
    assert f"「着いた所」{told}" in verdict.text
    assert "「費用」は学習前より良い値です。" in verdict.text
    assert note in verdict.text

    # 小さくする式の値が悪くなったことは, 届いても伝える. 学習で何も変わらなけ
    # れば, 初めから届いていてもそのことを先に伝える
    worse = judge([aim("費用", 3.0, 2.0)], measures)
    assert worse.title == "学習前より悪い値があります"
    assert f"「着いた所」{told}" in worse.text
    still = judge([aim("費用", 2.0, 2.0)], measures)
    assert "学習の前から値がほとんど変わっていません" in still.text
    assert "既知の値" not in still.text


def test_known_value_is_not_told_with_broken_conditions() -> None:
    """
    値を直接求める課題で条件を破っていれば, 向きを書いていない値も, 既知の値に
    届いたとは言わないことを確かめる関数. 比べる相手だけが条件を破っているとき
    は, 届いたことを伝える

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    measures = {"利益": (None, 10.0, 9.0, 10.0)}
    rows = [aim("費用", 3.0, 2.0), condition("重さ", 1.0, 0.0, 1.0)]
    broken = judge(rows, measures, rival=TRIED)
    assert broken.title == "守れていない条件があります"
    assert "届きました" not in broken.text
    rows[1] = condition("重さ", 0.0, 1.0, 0.0)
    unfair = judge(rows, measures, rival=TRIED)
    assert unfair.title == "既知の値に届きました"
    assert "「利益」は既知の値に届きました。" in unfair.text
    assert "値の良し悪しは比べられません。" in unfair.text


@pytest.mark.parametrize(("side", "value", "base", "known", "title"), [
    ("lower", 0.5, 1.0, None, "学習前より良い値になりました"),
    ("higher", 1.0, 0.5, None, "学習前より良い値になりました"),
    ("higher", 0.5, 1.0, None, "学習前より悪い値があります"),
    ("lower", -2.0, -1.0, None, "学習前より良い値になりました"),
    # 差が 0.1% 以下なら同じ
    ("lower", 1.001, 1.0, None, "学習前とほぼ同じ値です"),
    ("lower", 0.9995, 1.0, None, "学習前とほぼ同じ値です"),
    ("lower", 1.002, 1.0, None, "学習前より悪い値があります"),
    ("lower", 0.0, 0.0, None, "学習前とほぼ同じ値です"),
    # 既知の最良の値との差が 1% 以内なら届いた, それより良ければ超えた
    ("lower", 1.009, 5.0, 1.0, "既知の最良の値に届きました"),
    ("lower", 0.5, 5.0, 1.0, "既知の最良の値を超えました"),
    ("higher", 0.991, 0.2, 1.0, "既知の最良の値に届きました"),
    ("higher", 1.02, 0.2, 1.0, "既知の最良の値を超えました"),
    ("higher", 1.0, 1.013, 1.0, "既知の最良の値に届きました"),
    ("lower", 1.02, 5.0, 1.0,
     "学習前より良い値ですが、既知の最良の値には届いていません"),
    # 既知の最良の値が 0 なら, 比べる相手の値の 1%
    ("lower", 0.009, 1.0, 0.0, "既知の最良の値に届きました"),
    ("lower", 0.02, 1.0, 0.0,
     "学習前より良い値ですが、既知の最良の値には届いていません"),
    # 比べる相手が計算できないとき
    ("lower", 0.5, None, None, "学習前とは比べていません")
])
def test_measure_is_compared_with_margins(
    side: str, value: float, base: Optional[float], known: Optional[float],
    title: str
) -> None:
    """
    測る値を向きと幅を付けて比べることを確かめる関数

    Parameters
    ----------
    side: str
        向き
    value: float
        学習した後の値
    base: Optional[float]
        比べる相手の値
    known: Optional[float]
        既知の最良の値
    title: str
        見出し

    Returns
    ----------
    None
    """
    given = (side, value, base) + (() if known is None else (known,))
    verdict = judge([aim("誤差", 0.1, 0.5)], {"測る値": given})
    assert verdict.title == title
    assert verdict.level == ("unclear" if "悪い" in title else "unknown")
    if known is not None:
        assert f"既知の最良の値は {known:.4g}" in verdict.text
    if "超え" in title:
        assert "書き忘れた条件が無いかを確認してください。" in verdict.text


def test_equation_is_told_by_how_much_it_shrank() -> None:
    """
    方程式と端の条件は, 学習で破った量が全体の 100 分の 1 まで減ったかで分ける
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 熱の式. 方程式だけを見ると学習の前の 5 分の 1 だが, 学習の前は初めの温度
    # を大きく破っていた
    rows = [condition("方程式", 1.355e-3, 7.234e-3, 0.2551),
            condition("始め", 7.29e-6, 0.5767, 8.84e-3)]
    measures = {"相対誤差": ("lower", 0.0062, 1.043)}
    verdict = judge(rows, measures)
    assert verdict.level == "unknown"
    assert verdict.text == (
        "「相対誤差」は学習前より良い値です。条件「方程式」「始め」はほぼ守れ"
        "ています。値は「相対誤差」が 0.0062 (学習前は 1.043) です。残差の 2 "
        "乗平均の合計は 0.5839 から 0.001362 に減り、最大の残差は「方程式」の "
        "0.2551 です。"
    )

    # 学習が足りない
    rows = [condition("方程式", 0.2, 7.234e-3, 1.5),
            condition("始め", 0.02, 0.5767, 0.3),
            condition("左端", 1e-4, 1e-3, 0.02)]
    verdict = judge(rows, measures)
    assert verdict.level == "unclear"
    assert verdict.title == "守れていない条件があります"
    assert verdict.text == (
        "条件「方程式」「始め」が守れていません。「相対誤差」は学習前より良い"
        "値です。学習の回数を増やすか、その条件の重みを大きくして、学習し直し"
        "てください。値は「相対誤差」が 0.0062 (学習前は 1.043) です。「方程"
        "式」の残差の 2 乗平均は 0.007234 から 0.2 に増え、最大の残差は 1.5 "
        "です。「始め」の残差の 2 乗平均は 0.5767 から 0.02 までしか減らず、"
        "最大の残差は 0.3 です。ほかの条件の最大の残差は「左端」の 0.02 です"
        "。全ての条件の合計で、2 乗平均が学習前の 100 分の 1 以下になること"
        "を、守れた目安にしています。"
    )

    # 1 つずつは小さくても, 合わせると減り足りない
    rows = [condition(name, 0.008, 0.5, 0.2 + index / 10)
            for index, name in enumerate("甲乙")]
    verdict = judge(rows)
    assert verdict.level == "unclear"
    assert verdict.text.startswith("条件「甲」が守れていません。")


# 弦の振動 (3 回 x 3 回上下) を学習した後の, 式, 破った量の 2 乗の平均 (後と前),
# 最も大きく破った量. 前の 5 つは条件の重みが 10, 後の 5 つは 1,000
STRING = {
    "波": ("d(u, t, t) == d(u, x, x)", 6220.0),
    "始め": ("at(u, t=0) == sin(6 * pi * x)", 0.8),
    "始めの速さ": ("at(d(u, t), t=0) == 0", 6.42),
    "左の端": ("at(u, x=0) == 0", 0.0726),
    "右の端": ("at(u, x=1) == 0", 0.155)
}
LIGHT = [(0.155, 2.87), (0.294, 0.835), (0.0222, 0.382), (0.0117, 0.305),
         (0.0123, 0.299)]
HEAVY = [(0.302, 3.56), (1e-5, 0.0089), (0.0095, 0.36), (2.04e-5, 0.0172),
         (9.84e-6, 0.00802)]


def test_start_and_ends_are_told_apart_from_equation() -> None:
    """
    学習の前の方程式の残差が大きいだけでは, 始めや端の値を守れたことにしない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    light, heavy = (
        [condition(name, value, base, worst, formula=formula)
         for (name, (formula, base)), (value, worst)
         in zip(STRING.items(), found)]
        for found in (LIGHT, HEAVY)
    )

    # 正解との相対誤差は 0.94. 全ての条件の合計は 1 万分の 1 になっている
    verdict = judge(light, {"相対誤差": ("lower", 0.9367, 1.265)})
    assert verdict.level == "unclear"
    assert verdict.title == "守れていない条件があります"
    assert verdict.text.startswith(
        "条件「始め」「左の端」「右の端」が守れていません。"
    )
    assert "ほぼ守れています" not in verdict.text
    assert "「始め」の残差の 2 乗平均は 0.8 から 0.294 まで" in verdict.text
    assert verdict.text.endswith(
        "ほかの条件の最大の残差は「波」の 2.87 です。全ての条件の合計と、微分"
        "を含まない条件の合計の両方で、2 乗平均が学習前の 100 分の 1 以下にな"
        "ることを、守れた目安にしています。"
    )

    # 正解との相対誤差は 0.0096
    verdict = judge(heavy, {"相対誤差": ("lower", 0.0096, 1.265)})
    assert verdict.level == "unknown"
    assert "条件「波」「始め」「始めの速さ」など 5 つはほぼ守れています。" in (
        verdict.text
    )


def test_zero_ends_alone_are_not_told_apart() -> None:
    """
    端の値が 0 の条件だけなら, 分けて見ないことを確かめる関数. 学習の前の出力
    がたまたま 0 に近く, 正解の大きさ (10 ほど) と比べて小さなずれでも, 学習の
    前より増えて見えるため

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    heat = "d(u, t) == d(u, x, x) + 10 * pi**2 * sin(pi * x)"
    rows = [condition("熱", 1.03, 4830.0, 20.5, formula=heat),
            condition("始め", 0.0179, 0.00362, 0.413, formula="u(x, 0) == 0"),
            condition("端", 0.00863, 0.000864, 0.411,
                      formula="at(u, x=0) == at(u, x=1)")]
    verdict = judge(rows, {"相対誤差": ("lower", 0.0069, 1.002)})
    assert verdict.level == "unknown"
    assert "条件「熱」「始め」「端」はほぼ守れています。" in verdict.text

    # 方程式も減り足りなければ, 目安は今までどおり合計だけ
    rows[0]["value"] = 100.0
    verdict = judge(rows)
    assert verdict.text.startswith("条件「熱」が守れていません。")
    assert "。全ての条件の合計で、2 乗平均が" in verdict.text


@pytest.mark.parametrize(("formula", "aimed"), [
    ("at(u, t=0) == sin(6 * pi * x)", True), ("u(0) == 1", True),
    ("exp(-x) == u(x, 0)", True), ("u == y", True), ("g(w) <= 1", True),
    ("u(x, 0) == 0", False), ("0.0 == at(u, x=1)", False),
    ("at(u, x=0) == at(u, x=1)", False), ("u(x) == v(x)", False),
    ("g(w) >= 0", False)
])
def test_condition_with_a_fixed_value_is_found(
    formula: str, aimed: bool
) -> None:
    """
    モデルの出力を決まった値に合わせる条件を見分けることを確かめる関数

    Parameters
    ----------
    formula: str
        満たす式
    aimed: bool
        決まった値に合わせる条件か

    Returns
    ----------
    None
    """
    assert has_aim(formula) is aimed


def test_single_and_unequal_conditions_are_worded() -> None:
    """
    条件が 1 つのときの文と, 大小の条件が混ざるときの呼び方を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    upper = condition("上限", 1.15e-5, 3.779, 0.0034, formula="g(w) <= 1")
    assert judge([upper]).text == (
        "条件「上限」はほぼ守れています。違反量の 2 乗平均は 3.779 から 1.15e-"
        "05 に減り、最大の違反量は「上限」の 0.0034 です。"
    )
    assert "違反量の 2 乗平均の合計は" in judge(
        [upper, condition("端", 1e-5, 0.1, 0.01)]
    ).text
    text = judge([{**upper, "value": 3.779}]).text
    assert "3.779 からほとんど変わらず、最大の違反量は 0.0034 です。" in text
    assert "2 乗平均が学習前の 100 分の 1 以下になることを" in text
    assert "全ての条件の合計で" not in text


@pytest.mark.parametrize(("worst", "held"), [
    (0.0, True), (1.8e-7, True), (2e-6, False), (0.5, False)
])
def test_solution_must_keep_conditions(worst: float, held: bool) -> None:
    """
    求める値だけの課題は, 計算の丸めを超えて条件を破ると注意とすることを確かめ
    る関数

    Parameters
    ----------
    worst: float
        最も大きく破った量
    held: bool
        守れているとみなすか

    Returns
    ----------
    None
    """
    rows = [aim("距離", 2.0, 3.0), condition("間隔", worst ** 2, 1.0, worst)]
    verdict = judge(rows, rival=TRIED)
    if held:
        assert verdict.level == "unknown"
        assert verdict.title == "ランダム探索より良い値になりました"
        assert "条件「間隔」は守れています。" in verdict.text
    else:
        assert verdict.level == "unclear"
        assert verdict.title == "守れていない条件があります"
        assert verdict.text.startswith(
            "条件「間隔」が守れていません。学習の回数を増やして学習し直してく"
            "ださい。条件を守れる値があるかも確認してください。"
        )
        assert verdict.text.endswith(
            f"最大の違反量は「間隔」が {worst:.4g} です。"
        )
        # 値を直接求める課題では, 重みを大きくすることを勧めない
        assert "重み" not in verdict.text


@pytest.mark.parametrize(("worst", "share", "searched", "level", "held"), [
    # 比べる値が大きければ, 丸めの分は大きくなる
    (6e-5, 7e-8, False, "unknown", "は守れています。"),
    (8.6e-5, 8.6e-5, False, "unknown", "はほぼ守れています。"),
    (0.8, 9e-4, False, "unknown", "はほぼ守れています。"),
    (0.8, 1.1e-3, False, "unclear", None),
    # 比べる値が小さければ, 少しの違いも破ったことになる
    (6e-5, 0.6, False, "unclear", None),
    (5e-7, 0.5, False, "unclear", None),
    # 割合を決められなければ, 破った量だけで見る
    (5e-7, None, False, "unknown", "は守れています。"),
    (5e-5, None, False, "unclear", None),
    # 個数を探す課題では, 2,000 個のうちの 1 個も破ったことになる
    (1.0, 5e-4, True, "unclear", None),
    (6e-5, 7e-8, True, "unknown", "は守れています。"),
    # 連続の値を探す課題では, 探すときに守れたとみなしたずれなら守れている
    (0.085, 1e-4, True, "unknown", "はほぼ守れています。")
])
def test_breach_is_seen_by_its_share(
    worst: float, share: Optional[float], searched: bool, level: str,
    held: Optional[str]
) -> None:
    """
    破った量の割合があれば, 割合で条件を守れたかを見ることを確かめる関数

    Parameters
    ----------
    worst: float
        最も大きく破った量
    share: Optional[float]
        比べる値の大きさに対する割合
    searched: bool
        勾配を使わずに探した課題か
    level: str
        判定
    held: Optional[str]
        守れているときの文の終わり

    Returns
    ----------
    None
    """
    row = condition("需要", worst ** 2, 0.0, worst, worst_share=share)
    verdict = judge([aim("費用", 2.0, 3.0), row], None, TRIED, searched,
                    broken=worst if held is None else 0.0)
    assert verdict.level == level
    if held is None:
        again = "探し直して" if searched else "学習し直して"
        assert "条件「需要」が守れていません。" in verdict.text
        assert again in verdict.text
    else:
        assert f"条件「需要」{held.replace('ほぼ', '')}" in (
            verdict.text.replace("ほぼ", "")
        )
    # 割合は判定にだけ使い, 文には破った量を出す
    if worst > 1e-6:
        assert f"最大の違反量は「需要」が {worst:.4g} です。" in verdict.text


@pytest.mark.parametrize(("value", "searched", "told"), [
    (3.0, True, True), (2.0, True, False), (3.0, False, False)
])
def test_same_value_as_random_search_can_be_best(
    value: float, searched: bool, told: bool
) -> None:
    """
    試しながら探した課題で, 無作為に試した答えと同じ値のときだけ, どちらも最も
    良い答えのことがあると伝えることを確かめる関数

    Parameters
    ----------
    value: float
        求めた答えの値 (無作為に試した答えは 3)
    searched: bool
        勾配を使わずに探した課題か
    told: bool
        伝えるか

    Returns
    ----------
    None
    """
    verdict = judge([aim("費用", value, 3.0)], None, TRIED, searched)
    assert ("どちらも最も良い答えに届いていることがあります。"
            in verdict.text) == told


def test_rival_that_breaks_conditions_is_not_better() -> None:
    """
    比べる相手だけが条件を破っているときは, 値の良し悪しを言わないことを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("費用", 5.0, 4.0), condition("需要", 0.0, 0.04, 0.0)]
    measures = {"費用の合計": ("lower", 500.0, 400.0),
                "使った量": ("lower", 1.0, 2.0)}
    verdict = judge(rows, measures, TRIED)
    assert verdict.level == "unknown"
    assert verdict.title == "ランダム探索では守れなかった条件を守れています"
    assert verdict.text == (
        "ランダム探索の最良解は条件「需要」を守れていないので、値の良し悪しは"
        "比べられません。条件「需要」は守れています。値と結果の中身を見て決め"
        "てください。比べる相手はランダム探索 (2,000 回) の最良解です。値は「"
        "費用の合計」が 500 (ランダム探索は 400、小さいほど良い値)、「使った"
        "量」が 1 (ランダム探索は 2) です。"
    )

    # 比べる相手も条件を守っているか, 自分も破っていれば, 注意のまま
    for row in (condition("需要", 0.0, 0.0, 0.0),
                condition("需要", 1.0, 0.04, 1.0)):
        assert judge([rows[0], row], rival=TRIED).level == "unclear"


@pytest.mark.parametrize(("base", "broken", "title", "text"), [
    # 小さくする式の値を, 無作為に試した値と比べる
    (-3.5, 0.0, "ランダム探索より良い値になりました",
     "「遅い方へ」はランダム探索より良い値です。条件「行き」は守れています。"),
    (-31.2, 1.0, "ランダム探索では守れなかった条件を守れています",
     "ランダム探索の最良解は条件「行き」を守れていないので、値の良し悪しは比べ"
     "られません。条件「行き」は守れています。"),
])
def test_kept_measure_is_not_called_better(
    base: float, broken: float, title: str, text: str, tmp_path: Path
) -> None:
    """
    条件の守り具合だけを測る値が小さくなっても, 良い値になったとは言わず, 小さ
    くする式の値を比べることを確かめる関数

    Parameters
    ----------
    base: float
        無作為に試した中で最も良い解の, 小さくする式の値
    broken: float
        その解が条件を破った量
    title: str
        見出し
    text: str
        文の始まり
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = [aim("遅い方へ", -5.9, base), condition("行き", 0.0, broken, 0.0)]
    write_run(tmp_path, tables(rows, {"破った量": ("lower", 0.0, broken)},
                               TRIED), {
        "terms": {"遅い方へ": {"formula": "-mean(到着)"},
                  "行き": {"formula": "到着[終点] - 到着[始点] <= 分"}},
        "measures": {"破った量": {
            "formula": "max(relu(到着[終点] - 到着[始点] - 分))"
        }}
    })
    verdict = read_verdict(tmp_path)
    assert (verdict.level, verdict.title) == ("unknown", title)
    assert verdict.text.startswith(text)
    assert f"「破った量」が 0 (ランダム探索は {broken:g}) です。" in (
        verdict.text
    )

    # 条件とは別の量を測る値なら, その値を比べる
    config = tmp_path / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(
        "relu(到着[終点] - 到着[始点] - 分)", "relu(到着 - 分)"
    ), encoding="utf-8")
    assert "「破った量」は" in read_verdict(tmp_path).text


def moved(*rows: tuple) -> Evaluation:
    """
    動いている途中で学習が終わった値の表を作る関数

    Parameters
    ----------
    rows: tuple
        名前, 前と後のエポック, 前と後の値. 範囲の無い求める値は名前だけ

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    columns = ["name", "since", "until", "before", "after"]
    empty = {"kind": "値", **dict.fromkeys(columns)}
    filled = [{**empty, **dict(zip(columns, row))} for row in rows]
    evaluation = Evaluation(
        name="moving", split="valid", kind="table", rows=filled,
        total_rows=len(filled), columns=[*columns, "kind"]
    )

    return evaluation


STILL = ("費用", 180, 300, -5.39, -5.742)
FAR = "一番良い値には届いていないかもしれません"
AGAIN = ("「費用」は、学習の終わりの 4 割でも -5.39 から -5.742 に変わっています"
         "。エポックを今の 300 より増やして学習し直し、値が変わらなくなるかを確"
         "認してください。")


@pytest.mark.parametrize(("base", "limits", "title"), [
    (-3.5, [], FAR),
    (-3.5, [condition("行き", 0.0, 1.0, 0.0)],
     f"条件は守れていますが、{FAR}"),
    # 良し悪しを比べられないときも同じ
    (-9.0, [condition("行き", 0.0, 1.0, 0.0)],
     f"条件は守れていますが、{FAR}"),
    # 悪い値があれば, その見出しのまま, エポックを増やすことを 1 回だけ勧める
    (-9.0, [], "ランダム探索より悪い値があります"),
])
def test_unfinished_training_is_told(
    base: float, limits: list[dict[str, Any]], title: str
) -> None:
    """
    値が動いている途中で学習が終わったら, 良い結果とは言わず, エポックを増やし
    て確かめることを勧めることを確かめる関数

    Parameters
    ----------
    base: float
        比べる相手の値
    limits: list[dict[str, Any]]
        満たす式の行
    title: str
        見出し

    Returns
    ----------
    None
    """
    found = tables([aim("費用", -5.742, base), *limits], None, TRIED)
    before, after = verdict_of(found), verdict_of([*found, moved(STILL)])
    assert (after.title, after.level) == (title, before.level)
    assert after.text.count(AGAIN) == 1 and AGAIN not in before.text
    assert "学習の回数や学習率を変えて" not in after.text
    assert "間違" not in after.text


def neared(form: str, made: Any, held: Any = 0.0689) -> Evaluation:
    """
    作った値と学習のデータの近さの表を作る関数

    Parameters
    ----------
    form: str
        picture か array
    made: Any
        作った値の差
    held: Any = 0.0689
        学習に使っていない件の差

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    row = {"name": "作った物", "column": "image", "form": form, "made": made,
           "held": held, "count": 168}
    evaluation = Evaluation(name="copies", split="test", kind="table",
                            rows=[row], total_rows=1, columns=list(row))

    return evaluation


@pytest.mark.parametrize(("form", "called"), [
    ("picture", "絵"), ("array", "データ")
])
def test_copies_of_training_data_are_told(form: str, called: str) -> None:
    """
    作った値が学習のデータのすぐ近くにしか無ければ, loss が良くても写しだと伝
    え, 画面でできる次の手を勧める. 絵でない配列は絵と呼ばない
    """
    found = tables([aim("速度", 0.4, 2.0)])
    before = verdict_of(found)
    after = verdict_of([*found, neared(form, 0.0125)])
    assert (before.level, after.level) == ("unknown", "unclear")
    assert after.title == f"学習した{called}の写しが多く混じっています"
    assert (f"「作った物」には、学習した{called}とほとんど同じ{called}が多く混"
            f"じっています。一番近い学習の{called}との差は 0.0125 で、学習に使"
            f"っていない{called}での差 0.0689 の 0.18 倍です。") in after.text
    assert "「学習を起動」の画面で「エポック数」を減らして" in after.text
    assert f"作る{called}は粗くなりやすいので、" in after.text
    assert form == "picture" or "絵" not in after.text
    assert after.text.startswith(before.text.split("。")[0])


@pytest.mark.parametrize(("made", "told"), [
    # 学習に使っていない件と同じくらい離れている
    (0.0634, "「作った物」と一番近い学習の絵との差は 0.0634 で、"),
    # 値の範囲が違うか, 崩れている
    (0.09, "どの学習の絵とも離れているので、写しかどうかは分かりません。")
])
def test_far_values_are_not_called_new(made: float, told: str) -> None:
    """
    差が小さくないときも, 写しでないとは言い切らず, 見出しと良し悪しは変えない
    """
    found = tables([aim("速度", 0.4, 2.0)])
    before = verdict_of(found)
    after = verdict_of([*found, neared("picture", made)])
    assert (after.title, after.level) == (before.title, before.level)
    assert told in after.text and "写しではありません" not in after.text


@pytest.mark.parametrize("table", [
    neared("picture", None), neared("picture", 0.01, 0.0),
    neared("sound", 0.01), Evaluation(
        name="copies", split="test", kind="table", rows=[{"元": 1}],
        total_rows=1, columns=["元"]
    )
])
def test_unreadable_gaps_are_skipped(table: Evaluation) -> None:
    """
    差が数でないか, 同じ名前の別の表なら, 今までの結論のまま
    """
    found = tables([aim("速度", 0.4, 2.0)])
    assert verdict_of([*found, table]) == verdict_of(found)


def test_broken_conditions_are_told_before_copies() -> None:
    """
    条件を守れていなければ, 見出しは条件のことのまま, 写しも文で伝える
    """
    found = tables([aim("速度", 0.4, 2.0), condition("端", 1.0, 1.0, 1.0)])
    verdict = verdict_of([*found, neared("picture", 0.0125)])
    assert verdict.title == verdict_of(found).title
    assert "学習した絵とほとんど同じ絵が多く混じっています。" in verdict.text
    # 条件を守るために学習を長くすることと, 逆のことを勧めない
    assert "学習の回数を増やして、" in verdict.text
    assert "学習に使う絵を増やして、学習し直してください。" in verdict.text
    assert "「エポック数」を減らして" not in verdict.text


FLAT = "いつも平均を答えたときと変わらない値があります"


def averaged(
    *rows: tuple[str, float, float, Optional[float]], count: int = 600,
    valid: Optional[float] = None
) -> Evaluation:
    """
    いつも平均を答えたときとの比べの表を作る関数

    Parameters
    ----------
    rows: tuple[str, float, float, Optional[float]]
        式の名前, テストでの値, 平均を答えたときの値, 学習に使った件での値 (None
        なら行を書かない)
    count: int = 600
        件数
    valid: Optional[float] = None
        検証での値 (None ならテストと同じ)

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    found = []
    for name, value, flat, trained in rows:
        found += [
            {"name": name, "split": split, "count": count, "value": held,
             "flat": flat} for split, held in (
                ("valid", value if valid is None else valid), ("test", value)
            )
        ]
        if trained is not None:
            found.append({"name": name, "split": "train", "count": None,
                          "value": trained, "flat": None})

    return Evaluation(name="flat", split="test", kind="table", rows=found,
                      total_rows=len(found), columns=list(found[0]))


@pytest.mark.parametrize(("value", "trained", "told"), [
    # 学習に使った件でだけ下がっている
    (0.0125, 0.0003, [
        "0.0125 で、受け取った値を見ずにいつも平均を答えたときの 0.0133 と変わ"
        "りません。", "学習に使った件では 0.0003 まで下がっています。",
        "学習用の件数を増やしてください。"
    ]),
    # 学習に使った件でも同じ
    (0.0133, 0.0134, [
        "0.0133 と変わりません。",
        "学習に使った件でも、平均を答えたときより良くなっていません。",
        "エポック数が足りているかと、受け取る値に答えの手がかりが入っているかを"
        "確認してください。"
    ]),
    # 平均より悪い. 学習に使った件での値が無ければ, 事実だけを伝える
    (0.02, None, ["いつも平均を答えたときの 0.0133 より悪い値です。"])
])
def test_answer_as_flat_as_the_average_is_told(
    value: float, trained: Optional[float], told: list[str]
) -> None:
    """
    学習に使っていない件での値が, いつも平均を答えたときと変わらなければ, 学習前よ
    り良くなっていても見出しで伝える. 学べていないとは言い切らない
    """
    found = tables([aim("強さ", value, 0.5)])
    before = verdict_of(found)
    after = verdict_of([*found, averaged(("強さ", value, 0.0133, trained))])
    assert before.title == "学習前より良い値になりました"
    assert (after.title, after.level) == (FLAT, "unclear")
    assert after.text.startswith(before.text.split("。")[0])
    assert "「強さ」は、学習に使っていない件での値が " in after.text
    assert all(text in after.text for text in told)
    assert "学べていません" not in after.text
    assert ("件数を増やして" in after.text) == (trained == 0.0003)
    assert ("手がかり" in after.text) == (trained == 0.0134)


@pytest.mark.parametrize("table", [
    # 平均より良い, 検証では良い, 件が少ない, 平均の値が 0, 別の表
    averaged(("強さ", 0.011, 0.0133, 0.01)),
    averaged(("強さ", 0.0133, 0.0133, 0.01), valid=0.005),
    averaged(("強さ", 0.0133, 0.0133, 0.01), count=19),
    averaged(("強さ", 0.0133, 0.0, 0.01)),
    Evaluation(name="flat", split="test", kind="table", rows=[{"元": 1}],
               total_rows=1, columns=["元"])
])
def test_better_than_the_average_is_not_told(table: Evaluation) -> None:
    """
    平均より良いか, 偶然かもしれなければ, 今までの結論のまま
    """
    found = tables([aim("強さ", 0.0133, 0.5)])
    assert verdict_of([*found, table]) == verdict_of(found)


def test_many_flat_values_are_shortened() -> None:
    """
    式が多ければ 3 つまで書き, 次にすることは 1 回だけ書く
    """
    names = "あいうえお"
    found = tables([aim(name, 1.0, 5.0) for name in names])
    text = verdict_of([
        *found, averaged(*((name, 1.0, 1.0, 0.1) for name in names))
    ]).text
    assert text.count("学習に使っていない件での値が ") == 3
    assert "ほかに 2 つの式も、いつも平均を答えたときと変わりません。" in text
    assert text.count("学習用の件数を増やしてください。") == 1


def test_stronger_titles_are_kept_over_the_average() -> None:
    """
    守れていない条件と悪くなった値の見出しは, 平均の見出しより先に伝える. 学習で
    何も動かなかったときと, 値が数にならなかったときは, 平均のことを書かない
    """
    flat = averaged(("強さ", 1.0, 1.0, 1.0))
    for rows in ([aim("強さ", 1.0, 5.0), condition("端", 1.0, 1.0, 1.0)],
                 [aim("強さ", 1.0, 0.5)]):
        found = tables(rows)
        verdict = verdict_of([*found, flat])
        assert verdict.title == verdict_of(found).title != FLAT
        assert "いつも平均を答えたときの 1 と変わりません。" in verdict.text
    for value in (float("nan"), 1.0):
        found = tables([aim("強さ", value, 1.0)])
        assert verdict_of([*found, flat]) == verdict_of(found)


def test_average_is_told_with_training_longer() -> None:
    """
    既知の値に届いていない課題では, 件数を増やすことと, 学習を長くすることの両方を
    勧める
    """
    found = tables([aim("誤差", 1.0, 5.0)],
                   {"木の割合": (None, 0.656, 0.132, 1.0)})
    verdict = verdict_of([*found, averaged(("誤差", 1.0, 1.0, 0.1))])
    assert verdict.title == FLAT
    assert "学習用の件数を増やしてください。" in verdict.text
    assert verdict.text.count(LONGER) == 1
    assert verdict.text.index("学習用の件数") < verdict.text.index(LONGER)


@pytest.mark.parametrize("made", [0.0125, 0.0634, 0.09])
def test_average_is_told_instead_of_copies(made: float) -> None:
    """
    平均しか学んでいないモデルが作った値では, 写しかどうかを重ねて伝えない. 別のモ
    デルが作った値では, 両方を伝える
    """
    found = tables([aim("速度", 1.0, 5.0)])
    flat, near = averaged(("速度", 1.0, 1.0, 1.0)), neared("picture", made)
    alone = verdict_of([*found, flat])

    def shared(term: str) -> Evaluation:
        """
        同じモデルを使う値の表を作る関数

        Parameters
        ----------
        term: str
            式の名前

        Returns
        ----------
        evaluation: Evaluation
            評価
        """
        return Evaluation(
            name=SHARED_TABLE, split=None, kind="table",
            rows=[{"use": "作った物", "term": term}], total_rows=1,
            columns=["use", "term"]
        )

    assert verdict_of([*found, flat, near, shared("速度")]) == alone
    for other in ([], [shared("ほかの式")]):
        both = verdict_of([*found, flat, near, *other])
        assert both.title == FLAT and "「作った物」" in both.text


LONGER = ("「学習を起動」の画面で「エポック数」を増やして学習し直し、既知の値に近"
          "づくかを見てください。近づかなければ、式とデータを確認してください。")

# モデルを学習する課題で, 学習の終わりまで良くなり続けていた値
GROWN = ("木の割合", 80, 200, 0.5895, 0.6698)
GROWTH = ("「木の割合」は、学習の終わりの 6 割でも、検証の値が 0.5895 から "
          "0.6698 に良くなり続けています。")
MORE = ("「学習を起動」の画面で「エポック数」を今の 200 より増やすと、もっと"
        "良くなることがあります。")
PATIENCE = ("学習は、Early Stopping によって 200 エポックで終わりました。「学"
            "習を起動」の画面の「学習の設定の中身」で、early_stopping の "
            "patience (良くならないときに待つ回数) を今の 10 より")


@pytest.mark.parametrize(("side", "value", "known", "title"), [
    # 届いたときと, 良い側に越えたとき
    (None, 1.0, 1.0, "既知の値に届きました"),
    ("higher", 1.0, 1.0, "既知の最良の値に届きました"),
    ("higher", 1.2, 1.0, "既知の最良の値を超えました"),
    # 届いていないとき. 向きを書いていなければ, 違うことだけを言う
    (None, 0.656, 1.0, "学習前より良い値ですが、既知の値とは違います"),
    (None, 1.2, 1.0, "学習前より良い値ですが、既知の値とは違います"),
    ("higher", 0.656, 1.0,
     "学習前より良い値ですが、既知の最良の値には届いていません"),
    # 既知の値が無いとき
    (None, 0.656, None, "学習前より良い値になりました"),
    ("higher", 0.656, None, "学習前より良い値になりました")
])
def test_model_short_of_known_value_is_told_to_train_longer(
    side: Optional[str], value: float, known: Optional[float], title: str
) -> None:
    """
    モデルを学習する課題で既知の値に届いていなければ, 見出しで伝え, 学習を長く
    することを 1 回だけ勧めることを確かめる関数

    Parameters
    ----------
    side: Optional[str]
        向き (None なら書かない)
    value: float
        学習した後の値
    known: Optional[float]
        既知の値
    title: str
        見出し

    Returns
    ----------
    None
    """
    given = (side, value, 0.132) + (() if known is None else (known,))
    found = tables([aim("誤差", 0.1, 0.5)], {"木の割合": given})
    verdict = verdict_of(found)
    assert verdict.title == title
    assert verdict.text.count(LONGER) == ("既知" in title and "ですが" in title)

    # 値が良くなり続けている途中で終わっても, 見出しを変えず, 勧めるのは 1 回
    midway = verdict_of([*found, moved(GROWN)])
    assert midway.title == title
    assert midway.text.count("エポック数") == ("届きました" not in title
                                          and "超え" not in title)

    # 値を直接求める課題は, 途中で終わったのでなければ, 長くしても変わらない
    row = {"name": "x", "count": 1, "lost": 0, "same": 1}
    starts = Evaluation(
        name=STARTS_TABLE, split=None, kind="table", rows=[row], total_rows=1,
        columns=list(row)
    )
    solved = verdict_of([*found, starts])
    assert solved.title == title and LONGER not in solved.text

    # 写しが多いモデルは, 長くすると写しが増えるので勧めない
    copied = verdict_of([*found, neared("picture", 0.0125)])
    assert LONGER not in copied.text
    assert "「エポック数」を減らして" in copied.text


@pytest.mark.parametrize(("measure", "text"), [
    # 既知の値が無ければ, 良くなることがあるとだけ伝える
    (("higher", 0.656, 0.132), f"学習前より良い値です。{GROWTH}{MORE}値は"),
    # 既知の値に届いていなければ, 近づくかを見ることを続けて勧める
    (("higher", 0.656, 0.132, 1.0), f"学習前より良い値です。{GROWTH}{LONGER}"),
    # 学習の前より悪い値では, 注意の文を残す
    (("higher", 0.656, 0.7), f"学習前より悪い値です。{GROWTH}{MORE}値が悪くて"
     "も使えることはあるので、結果の中身も見て決めてください。値は")
])
def test_growing_value_is_told_softly(measure: tuple, text: str) -> None:
    """
    モデルを学習する課題で, 値が良くなり続けている途中で学習が終わったら, 見出
    しと注意の有無を変えずに, 長くすると良くなることがあると伝えることを確かめ
    る関数

    Parameters
    ----------
    measure: tuple
        測る値の向き, 値, 学習する前の値, 既知の値 (省ける)
    text: str
        文の一部

    Returns
    ----------
    None
    """
    found = tables([aim("誤差", 0.1, 0.5)], {"木の割合": measure})
    before, after = verdict_of(found), verdict_of([*found, moved(GROWN)])
    assert text in after.text and GROWTH not in before.text
    assert (after.title, after.level) == (before.title, before.level)
    assert after.text.count("増や") == 1


@pytest.mark.parametrize(("row", "measure"), [
    # 条件を守れていないとき, 計算できない値があるとき, 既知の値に届いたとき
    (condition("合計", 1.0, 4.0, 1.0), ("higher", 0.656, 0.132)),
    (condition("合計", 0.0, 4.0, 0.0), ("higher", None, 0.132)),
    (condition("合計", 0.0, 4.0, 0.0), ("higher", 0.67, 0.132, 0.67))
])
def test_growing_value_is_not_always_told(
    row: dict[str, Any], measure: tuple
) -> None:
    """
    先に直すことがあるときと, もう届いているときは, 値が良くなり続けていたこと
    を伝えないことを確かめる関数

    Parameters
    ----------
    row: dict[str, Any]
        満たす式の行
    measure: tuple
        測る値の向き, 値, 学習する前の値, 既知の値 (省ける)

    Returns
    ----------
    None
    """
    found = tables([aim("誤差", 0.1, 0.5), row], {"木の割合": measure})
    assert verdict_of([*found, moved(GROWN)]) == verdict_of(found)


@pytest.mark.parametrize(("state", "config", "way"), [
    ({"early_stopped_epoch": 200}, {"early_stopping": {"patience": 10}},
     PATIENCE),
    # 待つ回数を読めなければ, 今の数を書かない
    ({"early_stopped_epoch": 200}, None,
     PATIENCE.removesuffix("今の 10 より")),
    # 最後まで学習したときと, 状態を読めないとき
    ({"early_stopped_epoch": None}, {"early_stopping": {"patience": 10}},
     None),
    ({"early_stopped_epoch": True}, None, None), ([], None, None),
    (None, None, None)
])
def test_early_stopped_training_is_told_to_wait_longer(
    state: Any, config: Optional[dict[str, Any]], way: Optional[str],
    tmp_path: Path
) -> None:
    """
    Early Stopping で早く終えた学習では, エポック数を増やしても続かないので, 待
    つ回数を増やすことを勧めることを確かめる関数

    Parameters
    ----------
    state: Any
        実験の状態 (None ならファイルを書かない)
    config: Optional[dict[str, Any]]
        設定の trainer (None なら書かない)
    way: Optional[str]
        待つ回数を増やす文の始め (エポック数を増やすことを勧めるなら None)
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    cases = {
        # 良くなり続けていた値, 既知の値に届いていない値, 直接求める値
        "growing": (("higher", 0.656, 0.132), BEFORE, [moved(GROWN)], (
            MORE, f"{way}増やすと、もっと良くなることがあります。")),
        "known": (("higher", 0.656, 0.132, 1.0), BEFORE, [], (
            LONGER, f"{way}増やして学習し直し、既知の値に近づくかを見てくださ"
            "い。")),
        "moving": (("higher", 0.656, 0.132), TRIED, [moved(GROWN)], (
            "エポックを今の 200 より増やして学習し直し、値が変わらなくなるか",
            f"{way}増やして学習し直し、値が変わらなくなるか"))
    }
    for name, (measure, rival, more, (usual, early)) in cases.items():
        run_dir = tmp_path / name
        run_dir.mkdir()
        found = tables([aim("誤差", 0.1, 0.5)], {"木の割合": measure}, rival)
        write_run(run_dir, [*found, *more])
        if state is not None:
            (run_dir / "run.json").write_text(json.dumps(state),
                                              encoding="utf-8")
        if config is not None:
            (run_dir / "config.yaml").write_text(
                yaml.safe_dump({"trainer": config}), encoding="utf-8"
            )
        text = read_verdict(run_dir).text
        assert (usual if way is None else early) in text
        assert (usual in text) == (way is None)


STUCK = ("エポック数が足りているかと、受け取る値に答えの手がかりが入っているかを"
         "確認してください。")
RAISED = ("増やして学習し直し、平均を答えたときより良くなるかを見てください。良くな"
          "らなければ、受け取る値に答えの手がかりが入っているかを確認してください。")


@pytest.mark.parametrize("known", [(), (1.0,)])
def test_training_longer_is_told_once_with_the_average(known: tuple) -> None:
    """
    学習に使った件でも平均と変わらないときは, 平均の文でエポック数の確認を勧める
    ので, 学習を長くすることを重ねて勧めないことを確かめる関数. 今のエポック数か,
    待つ回数を書けるときは, その方法を 1 回だけ書く

    Parameters
    ----------
    known: tuple
        既知の値 (無ければ空)

    Returns
    ----------
    None
    """
    found = [*tables([aim("誤差", 1.0, 5.0)],
                     {"木の割合": ("higher", 0.656, 0.132, *known)}),
             averaged(("誤差", 1.0, 1.0, 1.0))]
    stopped = Evaluation(
        name=STOPPED_TABLE, split=None, kind="table", total_rows=1,
        rows=[{"epoch": 200, "patience": 10}], columns=["epoch", "patience"]
    )
    way = "「学習を起動」の画面で「エポック数」を今の 200 より"
    for more, told in (
        ([], STUCK), ([moved(GROWN)], f"{GROWTH}{way}{RAISED}"),
        ([stopped], f"{PATIENCE}{RAISED}"),
        ([moved(GROWN), stopped], f"{GROWTH}{PATIENCE}{RAISED}")
    ):
        verdict = verdict_of([*found, *more])
        assert verdict.title == FLAT
        assert f"良くなっていません。{told}値は" in verdict.text
        assert verdict.text.count("手がかり") == 1


def test_average_leaves_training_longer_to_other_advice() -> None:
    """
    悪くなった値, 守れていない条件, 写しが多いことの文で, 学習の回数のことを勧める
    ときは, 平均の文では手がかりのことだけを勧めることを確かめる関数

    Returns
    ----------
    None
    """
    flat = averaged(("誤差", 1.0, 1.0, 1.0))
    for found, told in (
        (tables([aim("誤差", 1.0, 0.5)]), "学習の回数や学習率を変えて"),
        (tables([aim("誤差", 1.0, 5.0), condition("端", 1.0, 1.0, 1.0)]),
         "学習の回数を増やして、"),
        ([*tables([aim("誤差", 1.0, 5.0)]), neared("picture", 0.0125)],
         "「エポック数」を減らして"),
        ([*tables([aim("誤差", 1.0, 5.0)],
                  {"木の割合": ("higher", 0.656, 0.132)}),
          neared("picture", 0.0125), moved(GROWN)],
         "「エポック数」を減らして"),
        ([*tables([aim("誤差", 1.0, 5.0)]),
          moved(("傾き", None, None, None, None))], "範囲を、求める値")
    ):
        text = verdict_of([*found, flat]).text
        assert "良くなっていません。受け取る値に答えの手がかりが" in text
        assert told in text and "足りているか" not in text
        assert "良くなり続けて" not in text and RAISED not in text


@pytest.mark.parametrize("known", [(), (1.0,)])
def test_copies_are_told_before_longer_training(known: tuple) -> None:
    """
    写しが多いモデルは, 長くすると写しが増えるので, 値が良くなり続けていても, 既
    知の値に届いていなくても, 学習を長くすることを勧めないことを確かめる関数. 写
    しが多くなければ, 近さの文の後に勧める

    Parameters
    ----------
    known: tuple
        既知の値 (無ければ空)

    Returns
    ----------
    None
    """
    found = tables([aim("誤差", 0.1, 0.5)],
                   {"木の割合": ("higher", 0.656, 0.132, *known)})
    copied = neared("picture", 0.0125)
    many = verdict_of([*found, moved(GROWN), copied])
    assert many == verdict_of([*found, copied])
    assert many.title == "学習した絵の写しが多く混じっています"
    assert "「エポック数」を減らして" in many.text
    assert GROWTH not in many.text and "既知の値に近づくか" not in many.text

    few = verdict_of([*found, moved(GROWN), neared("picture", 0.0634)])
    assert few.title == verdict_of(found).title
    text = few.text
    assert 0 < text.index("「作った物」と一番近い") < text.index(GROWTH) < (
        text.index(LONGER if known else MORE)
    )


def test_one_of_known_values_is_short() -> None:
    """
    既知の値に届いた値と届いていない値があれば, 見出しで届いたとは言わないこと
    を確かめる関数. ランダム探索と比べる課題の見出しは変えない

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("誤差", 0.1, 0.5)]
    for side, title in (
        (None, "既知の値とは違う値があります"),
        ("higher", "既知の最良の値に届いていない値があります")
    ):
        measures = {"売り上げ": (side, 0.377, 0.156, 0.4167),
                    "うその得": (side and "lower", 0.0, 0.157, 0.0)}
        verdict = judge(rows, measures)
        assert verdict.title == title and LONGER in verdict.text
        searched = judge(rows, measures, rival=TRIED)
        assert "届きました" in searched.title and LONGER not in searched.text


@pytest.mark.parametrize("rival", [TRIED, BEFORE])
def test_values_without_range_are_told(rival: str) -> None:
    """
    範囲の無い求める値が動いている途中なら, 範囲を書くことを勧めることを確かめ
    る関数. モデルと一緒に求める課題でも同じ

    Parameters
    ----------
    rival: str
        比べる相手の名前

    Returns
    ----------
    None
    """
    found = tables([aim("費用", 2.0, 3.0)],
                   {"誤差": ("lower", 2.0, 3.0, 1.0)}, rival)
    verdict = verdict_of([*found, moved(("人数",), ("単価",))])
    assert verdict.title == FAR and "増やし" not in verdict.text
    assert (
        "求める値「人数」「単価」は、動いている途中で学習が終わりました。答えの入"
        "りそうな範囲を、求める値の行に「人数: 求める 0..100」のように書いて、"
        "学習し直してください。"
    ) in verdict.text


@pytest.mark.parametrize(("row", "measures", "title"), [
    # 守れていない条件があるときと, 計算できないとき
    (condition("行き", 1.0, 4.0, 1.0), None, "守れていない条件があります"),
    (condition("行き", None, 4.0, None), None, "計算できなかった値があります"),
    # 既知の最良の値に届いたときと, 超えたとき
    (condition("行き", 0.0, 1.0, 0.0), {"費用": ("lower", 2.0, 3.0, 2.0)},
     "既知の最良の値に届きました"),
    (condition("行き", 0.0, 1.0, 0.0), {"費用": ("lower", 1.0, 3.0, 2.0)},
     "既知の最良の値を超えました"),
])
def test_unfinished_training_is_not_always_told(
    row: dict[str, Any], measures: Optional[dict[str, tuple]], title: str
) -> None:
    """
    先に直すことがあるときと, もう届いているときは, 動いている途中だったことを
    伝えないことを確かめる関数

    Parameters
    ----------
    row: dict[str, Any]
        満たす式の行
    measures: Optional[dict[str, tuple]]
        測る値
    title: str
        見出し

    Returns
    ----------
    None
    """
    found = tables([aim("費用", 2.0, 3.0), row], measures, TRIED)
    verdict = verdict_of([*found, moved(STILL)])
    assert verdict == verdict_of(found) and verdict.title == title


LOOSE = "渡したデータだけでは 1 つに決まらない値があります"
UNDECIDED = "は、渡したデータだけでは 1 つに決まりません。"


def loosened(
    *rows: tuple, decided: Optional[tuple] = None, usable: bool = False
) -> Evaluation:
    """
    1 つに決まらない値の, 別の答えの表を作る関数

    Parameters
    ----------
    rows: tuple
        決まらない値の, 名前, 結果の値, 別の答えの値
    decided: Optional[tuple] = None
        決まっている値の, 式, 結果の値, 別の答えの値
    usable: bool = False
        使う値がどちらの答えでもほとんど同じか

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    columns = ["name", "kind", "value", "another", "usable"]
    told = [(name, "決まらない値", *sides, usable) for name, *sides in rows]
    if decided is not None:
        told.append((decided[0], "決まっている値", *decided[1:], usable))
    evaluation = Evaluation(
        name="another", split="valid", kind="table",
        rows=[dict(zip(columns, row)) for row in told], total_rows=len(told),
        columns=columns
    )

    return evaluation


def counted(table: str, **values: Any) -> Evaluation:
    """
    始めの値を試した数か, 範囲の端にある値の表を作る関数

    Parameters
    ----------
    table: str
        表の名前
    values: Any
        1 行の列と値

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    evaluation = Evaluation(
        name=table, split=None, kind="table", rows=[values], total_rows=1,
        columns=list(values)
    )

    return evaluation


PAIR = (("ためやすさ", 1.332, 0.5), ("伝わりやすさ", 0.5331, 0.2))


@pytest.mark.parametrize(("table", "text"), [
    (loosened(*PAIR, decided=("ためやすさ / 伝わりやすさ", 2.499, 2.5)),
     f"求める値「ためやすさ」「伝わりやすさ」{UNDECIDED}例えば、「ためやすさ」"
     "が 1.332 で「伝わりやすさ」が 0.5331 の答えも、「ためやすさ」が 0.5 で「"
     "伝わりやすさ」が 0.2 の答えも、データに同じくらい合います。データから決"
     "まっているのは、ためやすさ / 伝わりやすさ = 2.499 だけです。どちらかを分"
     "かっている数にするか、値を見分けられる別の測定を足してください。"),
    # 決まっている比などが無いとき. 複素数は文字で書いてある
    (loosened(("a", "1+2j", "3+0j"), ("b", 1, 12000)),
     f"求める値「a」「b」{UNDECIDED}例えば、「a」が 1+2j で「b」が 1 の答えも"
     "、「a」が 3+0j で「b」が 12,000 の答えも、データに同じくらい合います。ど"
     "ちらかを"),
    (loosened(("a", 2, 5.5)),
     f"求める値「a」{UNDECIDED}例えば、「a」が 2 の答えも 5.5 の答えも、データ"
     "に同じくらい合います。この値が効く別の測定を足してください。"),
    (loosened(*[(f"a[{index}]", index, 9) for index in range(4)]),
     f"求める値「a[0]」「a[1]」「a[2]」など 4 つ{UNDECIDED}例えば、「a[0]」が 0"
     " の答えも 9 の答えも、残りの値を合わせて変えれば、データに同じくらい合い"
     "ます。どれかを分かっている数にするか、値を見分けられる別の測定を足してく"
     "ださい。"),
    # 10 からは「個」で数える
    (loosened(*[(f"a[{index}]", index, 9) for index in range(12)]),
     f"求める値「a[0]」「a[1]」「a[2]」など 12 個{UNDECIDED}"),
])
def test_undecided_values_are_told(table: Evaluation, text: str) -> None:
    """
    データだけでは 1 つに決まらない値を, 別の答えの例と, 次にできることと一緒に
    伝えることを確かめる関数

    Parameters
    ----------
    table: Evaluation
        別の答えの表
    text: str
        伝える文

    Returns
    ----------
    None
    """
    found = tables([aim("差", 0.1, 0.5)])
    verdict = verdict_of([*found, table])
    assert (verdict.title, verdict.level) == (LOOSE, "unclear")
    assert f"「差」は学習前より良い値です。{text}" in verdict.text


def test_undecided_values_are_not_a_caution_if_usable() -> None:
    """
    使う値がどの答えでも変わらなければ, 見出しと色を変えずに, そのまま使えるこ
    とを伝えるのを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    found = [*tables([aim("差", 0.1, 0.5)]),
             counted(STARTS_TABLE, name="x", count=1, lost=0, same=1)]
    before = verdict_of(found)
    after = verdict_of([*found, loosened(*PAIR, usable=True)])
    assert (after.title, after.level) == (before.title, before.level)
    assert before.level == "unknown"
    told = (
        "学習の後に使う値は、そのまま使えます。求める値「ためやすさ」「伝わりや"
        "すさ」は 1 つに決まりませんが、渡したデータでは、どの答えでも使う値は"
        "ほとんど変わりません。求めた値そのものを読み取りたいときや、渡したデー"
        "タに無い組み合わせに使うときは、どちらかを分かっている数にするか、値を"
        "見分けられる別の測定を足してください。"
    )
    assert told in after.text and after.text.replace(told, "") == before.text


@pytest.mark.parametrize(("base", "told"), [(0.5, False), (0.05, True)])
def test_other_ways_are_not_offered_for_undecided_values(
    base: float, told: bool
) -> None:
    """
    データが足りずに決まらない値には, 範囲を広げることと始めの値を増やすことを
    勧めないことを確かめる関数. 悪い値があれば, 答えに着いていないこともあるの
    で勧める

    Parameters
    ----------
    base: float
        学習する前の値
    told: bool
        勧めるか

    Returns
    ----------
    None
    """
    found = [
        *tables([aim("差", 0.1, base)]), loosened(*PAIR),
        counted(STARTS_TABLE, name="x", count=1, lost=0, same=1),
        counted(RANGES_TABLE, name="x", count=1, low=0.0, high=1.0, at_low=1,
                at_high=0)
    ]
    verdict = verdict_of(found)
    assert UNDECIDED in verdict.text
    assert (verdict.title == LOOSE) != told
    for text in ("範囲を広げて", "始めの値は 1 通りだけ"):
        assert (text in verdict.text) == told


@pytest.mark.parametrize(("row", "table"), [
    # 先に直すことがあるとき
    (aim("差", None, 0.5), loosened(*PAIR)),
    (aim("差", 0.5, 0.5), loosened(*PAIR)),
    # 表の形が違うか, 数にならない値があるとき
    (aim("差", 0.1, 0.5), loosened(("a", 2, None))),
    (aim("差", 0.1, 0.5), loosened(*PAIR, decided=("a / b", None, 1.0))),
    (aim("差", 0.1, 0.5), loosened(decided=("a / b", 1.0, 1.0))),
    (aim("差", 0.1, 0.5), Evaluation(
        name="another", split="valid", kind="table",
        rows=[{"name": "a", "value": 1.0, "another": 2.0}], total_rows=1,
        columns=["name", "value", "another"]
    )),
])
def test_undecided_values_are_not_always_told(
    row: dict[str, Any], table: Evaluation
) -> None:
    """
    計算できない値があるとき, 学習で何も動かなかったとき, 読めない表では, 今まで
    と同じ文にすることを確かめる関数

    Parameters
    ----------
    row: dict[str, Any]
        小さくする式の行
    table: Evaluation
        別の答えの表

    Returns
    ----------
    None
    """
    assert verdict_of([*tables([row]), table]) == verdict_of(tables([row]))


def test_undecided_values_are_read_from_the_run(tmp_path: Path) -> None:
    """
    実験のディレクトリからも, 別の答えの表を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    found = [*tables([aim("差", 0.1, 0.5)]), loosened(*PAIR)]
    write_run(tmp_path, found)
    assert read_verdict(tmp_path) == verdict_of(found)
    assert read_verdict(tmp_path).title == LOOSE

    # 答えの形はそろっているので, 使えない理由にはしない
    assert read_unmet(tmp_path) is None


def held(*rows: tuple) -> Evaluation:
    """
    学習の間に動かなかった値の表を作る関数

    Parameters
    ----------
    rows: tuple
        名前, 動かなかった要素, 理由, ほかの値を直すと動くか, 始めの値を書いた
        か, 書いた始めの値, 動くことを確かめた値 (後ろは省ける)

    Returns
    ----------
    evaluation: Evaluation
        評価
    """
    columns = ["name", "part", "reason", "led", "begun", "start", "works"]
    usual = ("", "", "point", False, False, None, None)
    evaluation = Evaluation(
        name="unmoved", split="valid", kind="table",
        rows=[dict(zip(columns, [*row, *usual[len(row):]])) for row in rows],
        total_rows=len(rows), columns=columns
    )

    return evaluation


# 動かなかった値の見出しと, 理由の前に付く文
HALTED = "学習で 1 度も動かなかった値があります"
STAYED = "は、学習の間に 1 度も動かず、始めの値のままです。"


@pytest.mark.parametrize(("table", "text"), [
    (held(("a", "", "point", False, True, 0, 0.6),
          ("b", "", "point", False, True, 0, 0.6)),
     f"求める値「a」「b」{STAYED}ちょうど始めの値の所で、勾配が 0 になっていま"
     "す (0 どうしを掛けている所などで起きます)。それぞれ、「a: 求める …, 始め "
     "0」の始めの値を消すか、「始め 0.6」のように少しずらして、学習し直してくだ"
     "さい。"),
    # 例の値が違えば, 組で確かめた値なので, それぞれ書く
    (held(("a", "", "point", False, True, 0, 0.6),
          ("b", "", "point", False, True, 0, -0.6)),
     "それぞれ、「a: 求める …, 始め 0」の始めの値を消すか、「a」は「始め 0.6」、"
     "「b」は「始め -0.6」のように少しずらして、学習し直してください。"),
    (held(("a", "", "cut", False, False, None, 2),
          ("b", "", "cut", False, False, None, -0.5)),
     "それぞれ、「a: 求める …, 始め 2」「b: 求める …, 始め -0.5」のように、動く所"
     "の始めの値を書き足すか、動く所だけに範囲を狭めて、学習し直してください。"),
    (held(("a", "", "cut", False, True, 0, 2),
          ("b", "", "cut", False, True, 0)),
     "それぞれ、「a: 求める …, 始め 0」の始めの値を、「始め 2」のような、動く所の"
     "値に変えて、学習し直してください。"),
    # 書いた値は書いたとおりに, 例の値は短く, どちらも桁区切り無しで出す
    (held(("境", "", "cut", False, True, 12345.5, 2345.678)),
     f"求める値「境」{STAYED}始めの値のまわりで、勾配が 0 になっています (relu "
     "や max で 0 に切れている所や、sigmoid や softmax が 0 か 1 に張り付いてい"
     "る所などで起きます)。「境: 求める …, 始め 12345.5」の始めの値を、「始め 23"
     "50」のような、動く所の値に変えて、学習し直してください。0 に切れない式にす"
     "る方法もあります。"),
    # 範囲から引いた始めの値
    (held(("k", "", "cut", False, False, None, 0.71)),
     "「k: 求める …, 始め 0.71」のように、動く所の始めの値を書き足すか、動く所だ"
     "けに範囲を狭めて、学習し直してください。"),
    # 数でない始めの値と, 先に直す値がほかにある値
    (held(("向き", "", "cut", False, True), ("色", "番号 1", "cut", True, True)),
     "書いた始めの値を、動く所の値に変えて、学習し直してください。0 に切れない式"
     "にする方法もあります。「色」の番号 1 も動いていませんが、「向き」が動けば"
     "動きます。"),
    (held(("段", "", "flat", False, True, 1.2)),
     "求める値だけの課題なら、「始め 1.2」の代わりに「段: 求める …, 試しながら探"
     "す」と書くと、勾配を使わずに探せます。"),
    (held(("k", "", "idle")), "min や max でいつも選ばれない所が無いか、式を"),
    (held(("k", "", "pulled")), "学習率が小さ過ぎないかと、"),
    # ML-Found が後から足した理由は, 分からないものとして読む
    (held(("k", "", "後で足した理由")), "理由は分かりませんでした。")
])
@pytest.mark.parametrize("rival", [BEFORE, TRIED])
def test_unmoved_values_are_told(
    table: Evaluation, text: str, rival: str
) -> None:
    """
    1 度も動かなかった値を, 画面で書いた形の直し方と一緒に伝え, 学習を長くする
    ことと, 始めの値を何通りも試すことは勧めないのを確かめる関数

    Parameters
    ----------
    table: Evaluation
        動かなかった値の表
    text: str
        伝える文
    rival: str
        比べる相手

    Returns
    ----------
    None
    """
    found = [
        *tables([aim("差", 0.6, 0.5)], rival=rival),
        counted(STARTS_TABLE, name="x", count=1, lost=0, same=1),
        counted(RANGES_TABLE, name="x", count=1, low=0.0, high=1.0, at_low=1,
                at_high=0), moved(("差", 0.6, 5, 10, 0.9, 0.6))
    ]
    before, after = verdict_of(found), verdict_of([*found, table])
    assert (after.title, after.level) == (HALTED, "unclear")
    assert "悪い値です。求める値「" in after.text and text in after.text
    for way in ("回数", "始め 16 通り", "範囲を広げて", "動いている途中"):
        assert way not in after.text
    assert "始め 16 通り" in before.text


@pytest.mark.parametrize(("table", "text"), [
    (held(("高さ", "番号 3、番号 4", "unused")),
     "求める値「高さ」の番号 3、番号 4 は、学習に使うデータに出てこないか、式の"
     "値に関わらないので、始めの値のままです。求めた値としては使えません。"),
    # 格子の四隅などは, 式に入っていても式の値に関わらない
    (held(("温", "64 個の値のうち 2 個", "idle")),
     "求める値「温」の 64 個の値のうち 2 個は、学習に使うデータに出てこないか、"
     "式の値に関わらないので、始めの値のままです。求めた値としては使えません。"),
    (held(("厚さ", "", "met", False, True, 4)),
     "求める値「厚さ」は、始めの値のままで条件を守れているので、動いていません。"),
    (held(("a", "", "best", False, True, 2)),
     "求める値「a」は、始めの値から少し動かすと式の値が悪くなるので、動いていま"
     "せん。"),
    # 試したほかの値で良くならなかった値. 効かない上限のように 1 つに決まらない値と,
    # 悪くなる値しか無かった値
    (held(("上限", "", "free", False, True, 12)),
     "求める値「上限」は、始めの値のまま動いていません。ほかの値に変えても、小さ"
     "くする値が変わらない所があるので、1 つに決まりません。今の値は、求めた値と"
     "しては使えません。値そのものが要るときは、その値が効くデータか、条件を足し"
     "てください。"),
    (held(("m", "番号 2", "least", False, True)),
     "求める値「m」の番号 2 は、始めの値のまま動いていません。ほかの値をいくつか"
     "試しましたが、今より良くならなかったので、今の値のままで構いません。"),
    # 一部の要素だけが 0 に切れているのは, 正しい答えのこともある
    (held(("量", "番号 2", "cut", False, True)),
     f"求める値「量」の番号 2 {STAYED}始めの値のまわりで、勾配が 0 になっていま"
     "す (relu や max で 0 に切れている所や、sigmoid や softmax が 0 か 1 に張り"
     "付いている所などで起きます)。書いた始めの値を、動く所の値に変えて、学習し"
     "直してください。0 に切れない式にする方法もあります。")
])
def test_harmless_unmoved_values_keep_the_title(
    table: Evaluation, text: str
) -> None:
    """
    データに出てこない種類の値などでは, 見出しと色と, ほかの勧めを変えずに, 文
    だけを足すことを確かめる関数

    Parameters
    ----------
    table: Evaluation
        動かなかった値の表
    text: str
        足す文

    Returns
    ----------
    None
    """
    found = [*tables([aim("差", 0.1, 0.5)]),
             counted(STARTS_TABLE, name="x", count=1, lost=0, same=1)]
    before, after = verdict_of(found), verdict_of([*found, table])
    assert (after.title, after.level) == (before.title, before.level)
    assert before.level == "unknown" and text in after.text
    assert after.text.replace(text, "") == before.text


def test_unmoved_values_are_weighed_with_other_results() -> None:
    """
    既知の値に届いたときと条件を破ったときは見出しを変えず, 計算できない値があ
    るときと, 形の違う表では, 何も足さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    table = held(("a", "", "point", False, True, 0, 0.6))
    row = [aim("差", 0.1, 0.5)]
    reached = tables(row, {"値": ("lower", 1.0, 2.0, 1.0)}, TRIED)
    verdict = verdict_of([*reached, table])
    assert verdict.title == verdict_of(reached).title
    assert STAYED in verdict.text
    broken = tables([*row, condition("上限", 0.5, 0.6, 1.0)])
    verdict = verdict_of([*broken, table])
    assert verdict.title == "守れていない条件があります"
    assert "「上限」が守れていません。" in verdict.text
    assert STAYED in verdict.text and "回数" not in verdict.text
    for given in (tables([aim("差", None, 0.5)]), table), (
        tables(row), Evaluation(
            name="unmoved", split="valid", kind="table", total_rows=1,
            rows=[{"name": "a", "part": ""}], columns=["name", "part"]
        )
    ):
        assert verdict_of([*given[0], given[1]]) == verdict_of(given[0])


def test_many_conditions_are_shortened() -> None:
    """
    守れていない条件と守れている条件が多いときに, 残りを数で伝えることを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [condition(f"壊れ{i}", 1.0, 0.0, 1.0) for i in range(5)]
    rows += [condition(f"守れ{i}", 0.0, 0.0, 0.0) for i in range(4)]
    text = judge(rows, rival=TRIED).text
    assert text == (
        "条件「壊れ0」「壊れ1」「壊れ2」など 5 つが守れていません。条件「守れ0"
        "」「守れ1」「守れ2」など 4 つは守れています。学習の回数を増やして学習"
        "し直してください。条件どうしが同時に守れるかも確認してください。最大"
        "の違反量は「壊れ0」が 1、「壊れ1」が 1、「壊れ2」が 1 です。"
    )
    assert judge(rows[5:], rival=TRIED).title == "条件を守れています"


def test_unmoved_training_is_told_once() -> None:
    """
    学習で値が何も動かなかったときは, 値を並べずに 1 回で伝えることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("誤差", 0.5, 0.5)]
    measures = {name: ("lower", 1.0, 1.0) for name in "甲乙丙丁"}
    verdict = judge(rows, measures)
    assert verdict.level == "unknown"
    assert verdict.title == "学習前とほぼ同じ値です"
    assert verdict.text == (
        "学習の前から値がほとんど変わっていません (「甲」「乙」「丙」など 4 つ"
        ")。学習率か式を確認してください。"
    )

    # 小さくする式は動いたか, 無作為に試した解と同じなら, 学習はできている
    for given in ([aim("誤差", 0.1, 0.5)], BEFORE), (rows, TRIED):
        assert "学習率" not in judge(given[0], measures, given[1]).text


@pytest.mark.parametrize("formula", [
    "d(u, t, t) == c**2 * d(u, x, x)", "at(u, x=0) == 0",
])
def test_untrained_wave_is_told_to_write_cycles(formula: str) -> None:
    """
    座標を受け取るモデルが学べていないときだけ, 値が上下する回数を書くことを勧
    めることを確かめる関数

    Parameters
    ----------
    formula: str
        座標で微分するか, 座標の値を決めた式

    Returns
    ----------
    None
    """
    told = "「x: 0..10, 20 回上下」のように、およその回数を書くと"
    poor = condition("波", 0.4, 0.5, 1.2, formula=formula)
    assert told in judge([poor]).text

    # 条件は守れていても値が悪い
    good = condition("波", 1e-4, 0.5, 0.02, formula=formula)
    assert told in judge([good], {"誤差": ("lower", 2.0, 1.0)}).text
    assert told not in judge([good], {"誤差": ("lower", 0.1, 1.0)}).text

    # 学習で何も動かなかった
    still = condition("波", 0.5, 0.5, 1.2, formula=formula)
    assert told in judge([still], {"誤差": ("lower", 1.0, 1.0)}).text

    # 数にならなかったときは学習率が先. 座標の無い課題では勧めない
    lost = condition("波", float("nan"), 0.5, 1.2, formula=formula)
    assert told not in judge([lost]).text
    assert told not in judge([{**poor, "formula": "rand(3) == u(0)"}]).text
    assert told not in judge([poor], rival=TRIED).text


def test_traded_terms_are_not_a_caution() -> None:
    """
    測る値が無い課題で, 小さくする式の片方が良く片方が悪いときは, 注意とせずに
    伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("誤差", 0.1, 0.9), aim("重みの大きさ", 2.0, 0.5)]
    verdict = judge(rows)
    assert verdict.level == "unknown"
    assert verdict.title == "学習前より良い値と悪い値があります"
    assert verdict.text.startswith(
        "「誤差」は学習前より良い値です。「重みの大きさ」は学習前より悪い値で"
        "す。どの式を優先するかは、式の重みで変えられます。値は"
    )
    assert judge(rows[1:]).level == "unclear"


@pytest.mark.parametrize("lost", [None, float("nan"), float("inf")])
def test_lost_values_are_a_caution(lost: Any) -> None:
    """
    学習が発散して数にならなかった値と条件を伝えることを確かめる関数

    Parameters
    ----------
    lost: Any
        数にならなかった値

    Returns
    ----------
    None
    """
    for rows in (
        [aim("誤差", lost, 0.5)],
        [aim("誤差", 0.1, 0.5), condition("端", lost, 0.5, lost)]
    ):
        verdict = judge(rows)
        assert verdict.level == "unclear"
        assert verdict.title == "計算できなかった値があります"
        assert "数になりませんでした (nan か無限大)。" in verdict.text
        assert "学習率を下げるか、式を確認してください。" in verdict.text
    assert "学習率" not in judge(rows, None, TRIED, True).text


def test_other_tables_are_judged_as_before() -> None:
    """
    同じ名前の別の表を, 式ごとの値の表として読まないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for rows in (
        [{"term": "a", "value": 1.0}],
        [{**aim("誤差", 0.1, 0.5), "kind": "別の種類"}]
    ):
        assert verdict_of(tables(rows)).reason == NOT_RECORDED


def test_missing_evaluations_keep_the_text() -> None:
    """
    できていない評価があっても, 比べた結果の文を残すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    record = Evaluation(
        name=MISSING_EVALUATION, split=None, kind="table",
        rows=[{"name": "出力の図"}], total_rows=1, columns=["name"]
    )
    verdict = verdict_of([*tables([aim("誤差", 0.1, 0.5)]), record])
    assert verdict.level == "unclear" and verdict.title == MISSING_TITLE
    assert verdict.text.startswith("「誤差」は学習前より良い値です。")
    assert "「出力の図」ができていません。" in verdict.text


def write_run(
    run_dir: Path, evaluations: list[Evaluation],
    compose: Optional[dict[str, Any]] = None
) -> None:
    """
    実験のディレクトリに, 評価の表と設定を書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    evaluations: list[Evaluation]
        評価
    compose: Optional[dict[str, Any]] = None
        設定の compose (None なら設定を書かない)

    Returns
    ----------
    None
    """
    folder = run_dir / "evaluations"
    folder.mkdir()
    for item in evaluations:
        (folder / f"{item.name}.json").write_text(json.dumps({
            "name": item.name, "split": item.split, "kind": item.kind,
            "columns": item.columns, "rows": item.rows, "better": item.better,
            "baseline": item.baseline
        }, ensure_ascii=False), encoding="utf-8")
    if compose is not None:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(
            {"compose": compose}, allow_unicode=True, width=1000
        ), encoding="utf-8")


def test_run_directory_is_read(tmp_path: Path) -> None:
    """
    実験のディレクトリの表を, 図の表がいくつあっても読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    found = tables(
        [aim("分布の差", 0.1, 2.0), condition("端", 1e-6, 1.0, 1e-3)],
        {"ずれ": ("lower", 0.5, 0.3)}, TRIED, True
    )
    fields = [
        Evaluation(name=f"field_{index:03}", split="test", kind="table",
                   rows=[{"u": 0.0}], total_rows=1, columns=["u"])
        for index in range(MAX_COMPARE_FILES + 1)
    ]
    write_run(tmp_path, [*found, *fields])
    verdict = read_verdict(tmp_path)
    assert verdict == verdict_of(found)
    assert verdict.title == "守れていない条件があります"
    assert "試す回数を増やして探し直してください。" in verdict.text

    # 式ごとの値の表が無ければ, 今までどおり記録していない
    (tmp_path / "evaluations/terms.json").unlink()
    assert read_verdict(tmp_path).reason == NOT_RECORDED


def test_shared_model_is_read_from_the_config(tmp_path: Path) -> None:
    """
    実験の設定から, 平均と変わらない式と同じモデルを使う値を見分ける
    """
    found = [*tables([aim("速度", 1.0, 5.0)]),
             averaged(("速度", 1.0, 1.0, 1.0)), neared("picture", 0.0125)]
    write_run(tmp_path, found, {
        "models": {"V": {}},
        "terms": {"速度": {"formula": "mse(V(image), image)"}},
        "uses": {"作った物": {"formula": "V(noise(image))"}}
    })
    verdict = read_verdict(tmp_path)
    assert verdict.title == FLAT and "とほとんど同じ" not in verdict.text
    (tmp_path / "config.yaml").unlink()
    assert "とほとんど同じ絵" in read_verdict(tmp_path).text


@pytest.mark.parametrize("worst, reason", [
    (0.0, None), (5.0, "守る条件を満たしていません。")
])
def test_unmet_answer_is_told(
    worst: float, reason: Optional[str], tmp_path: Path
) -> None:
    """
    守る条件を破った実験は, 答えをそのまま使えない理由を返し, 守れた実験と式
    ごとの値の表の無い実験は返さないことを確かめる関数

    Parameters
    ----------
    worst: float
        条件を最も大きく破った量
    reason: Optional[str]
        返る理由
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert read_unmet(tmp_path) is None
    rows = [aim("利益", -10.0, -5.0),
            condition("費用", worst ** 2, 1.0, worst)]
    folder = tmp_path / "evaluations"
    folder.mkdir()
    (folder / "terms.json").write_text(json.dumps({
        "name": "terms", "split": "test", "kind": "table", "rows": rows,
        "total_rows": len(rows), "columns": list(rows[0]),
        "better": {"value": "lower"}, "baseline": BEFORE
    }), encoding="utf-8")
    assert read_unmet(tmp_path) == reason
