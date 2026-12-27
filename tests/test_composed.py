"""
式を組み立てて学習した実験 (ML-Found の compose) の結果を伝える文のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import pytest

from ml_quest.verdict import (
    MISSING_EVALUATION, MISSING_TITLE, NOT_RECORDED, Evaluation, Verdict,
    verdict_of
)
from ml_quest.verdict_files import MAX_COMPARE_FILES, read_verdict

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


def condition(name: str, value: Any, base: Any, worst: Any) -> dict[str, Any]:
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

    Returns
    ----------
    row: dict[str, Any]
        行
    """
    row = {"name": name, "formula": "u(0) == 0", "kind": "満たす",
           "value": value, "value_baseline": base, "worst": worst}

    return row


def tables(
    rows: list[dict[str, Any]], measures: Optional[dict[str, tuple]] = None,
    rival: str = BEFORE
) -> list[Evaluation]:
    """
    ML-Found が残す 2 つの表を作る関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行
    measures: Optional[dict[str, tuple]] = None
        測る値の名前から, 向き, 値, 比べる相手の値, 既知の最良の値 (省ける)
    rival: str = BEFORE
        比べる相手の名前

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
            better[name] = side
        evaluations.append(Evaluation(
            name="measures", split="test", kind="table", rows=[row],
            total_rows=1, columns=list(row), better=better, baseline=rival
        ))

    return evaluations


def judge(*args: Any, **kwargs: Any) -> Verdict:
    """
    2 つの表の判定を返し, 良し悪しの色と理由を付けないことを確かめる関数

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
    式の値が良くなっても, 測る値が学習の前より悪ければ注意とすることを確かめる
    関数 (雑音から波形を作る課題の値)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    verdict = judge(
        [aim("分布の差", -0.002145, 2.017)],
        {"平均の波形のずれ": ("lower", 0.45702, 0.32004)}
    )
    assert verdict.level == "unclear"
    assert verdict.title == "学習の前より悪い値があります"
    assert verdict.text == (
        "「平均の波形のずれ」は 0.457 で、学習する前の状態 (0.32) より悪い値で"
        "す (小さいほど良い値として比べました)。値が悪くても使えることはあるの"
        "で、結果の中身も見て決めてください。"
    )


def test_best_solution_is_told_as_reached() -> None:
    """
    既知の最良の値に届いた解は, 使った量が増えていても注意にしないことを確かめ
    る関数 (線形計画の値)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("利益", -1887.5, -1865.4978),
            condition("費用", 0.0, 0.0, 0.0)]
    measures = {"利益の合計": ("higher", 1887.5, 1865.4978, 1887.5),
                "使ったお金": ("lower", 1500.0, 1497.9897)}
    verdict = judge(rows, measures, TRIED)
    assert verdict.level == "unknown"
    assert verdict.title == "既知の最良の値に届きました"
    assert verdict.text == (
        "「利益の合計」は 1,887.5 で、既知の最良の値 (1,887.5) に届きました。"
        "「使ったお金」は 1,500 で、無作為に 2,000 回試した中で最も良い解 "
        "(1,498) より悪い値です (小さいほど良い値として比べました)。条件「費"
        "用」は守れています。"
    )

    # 条件を破って届いた値と, 学習したモデルの別の測る値は, 注意のまま
    broken = [rows[0], condition("費用", 9.0, 0.0, 3.0)]
    verdict = judge(broken, measures, TRIED)
    assert verdict.level == "unclear"
    assert verdict.title == "比べる相手より悪い値と、守れていない条件があります"
    assert judge(rows[:1], measures).level == "unclear"


@pytest.mark.parametrize(("side", "value", "base", "known", "title"), [
    ("lower", 0.5, 1.0, None, "学習の前より良い値になりました"),
    ("higher", 1.0, 0.5, None, "学習の前より良い値になりました"),
    ("higher", 0.5, 1.0, None, "学習の前より悪い値があります"),
    ("lower", -2.0, -1.0, None, "学習の前より良い値になりました"),
    # 差が 0.1% 以下なら同じ
    ("lower", 1.001, 1.0, None, "学習の前とほぼ同じ値です"),
    ("lower", 0.9995, 1.0, None, "学習の前とほぼ同じ値です"),
    ("lower", 1.002, 1.0, None, "学習の前より悪い値があります"),
    ("lower", 0.0, 0.0, None, "学習の前とほぼ同じ値です"),
    # 既知の最良の値の 1% 以内か, それより良ければ届いた
    ("lower", 1.009, 5.0, 1.0, "既知の最良の値に届きました"),
    ("lower", 0.5, 5.0, 1.0, "既知の最良の値に届きました"),
    ("higher", 0.991, 0.2, 1.0, "既知の最良の値に届きました"),
    ("higher", 1.0, 1.013, 1.0, "既知の最良の値に届きました"),
    ("lower", 1.02, 5.0, 1.0, "学習の前より良い値になりました"),
    # 既知の最良の値が 0 なら, 比べる相手の値の 1%
    ("lower", 0.009, 1.0, 0.0, "既知の最良の値に届きました"),
    ("lower", 0.02, 1.0, 0.0, "学習の前より良い値になりました"),
    # 比べる相手が計算できないとき
    ("lower", 0.5, None, None, "学習の前とは比べていません")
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
    if known is not None and "届きました" not in title:
        assert "には届いていません。" in verdict.text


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
    assert verdict.text.endswith(
        "条件「方程式」「始め」を破った量の 2 乗の平均は、合わせて 0.001362 "
        "で、学習する前の状態 (0.5839) の 100 分の 1 以下です。最も大きく破った"
        "所は「方程式」の 0.2551 です。"
    )

    # 学習が足りない
    rows = [condition("方程式", 0.2, 7.234e-3, 1.5),
            condition("始め", 0.02, 0.5767, 0.3),
            condition("左端", 1e-4, 1e-3, 0.02)]
    verdict = judge(rows, measures)
    assert verdict.level == "unclear"
    assert verdict.title == "守れていない条件があります"
    assert verdict.text.startswith(
        "条件「方程式」を、最も大きい所で 1.5 破っています。破った量の 2 乗の平"
        "均は 0.2 で、学習する前の状態 (0.007234) より増えました。条件「始め」"
        "を、最も大きい所で 0.3 破っています。破った量の 2 乗の平均は 0.02 で、"
        "学習する前の状態 (0.5767) の 100 分の 1 までは減っていません。"
    )
    assert "ほかの条件で最も大きく破った所は「左端」の 0.02 です。" in verdict.text

    # 1 つずつは小さくても, 合わせると減り足りない
    rows = [condition(name, 0.008, 0.5, 0.2 + index / 10)
            for index, name in enumerate("甲乙")]
    verdict = judge(rows)
    assert verdict.level == "unclear" and "条件「甲」を、" in verdict.text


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
        assert verdict.title == "比べる相手より良い値になりました"
        assert verdict.text.endswith("条件「間隔」は守れています。")
    else:
        assert verdict.level == "unclear"
        assert verdict.title == "守れていない条件があります"
        assert verdict.text.startswith("条件「間隔」を、最も大きい所で ")


def test_rival_that_breaks_conditions_is_not_better() -> None:
    """
    比べる相手だけが条件を破っているときは, 値が悪くても注意としないことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rows = [aim("費用", 5.0, 4.0), condition("需要", 0.0, 0.04, 0.0)]
    verdict = judge(rows, {"費用の合計": ("lower", 500.0, 400.0)}, TRIED)
    assert verdict.level == "unknown"
    assert verdict.title == "条件を守れています"
    assert verdict.text.endswith(
        "条件「需要」は守れています。無作為に 2,000 回試した中で最も良い解は条"
        "件「需要」を守れていないので、値だけでは比べられません。"
    )

    # 比べる相手も条件を守っているか, 自分も破っていれば, 注意のまま
    for row in (condition("需要", 0.0, 0.0, 0.0),
                condition("需要", 1.0, 0.04, 1.0)):
        assert judge([rows[0], row], rival=TRIED).level == "unclear"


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
    assert text.count("破っています。") == 3
    assert "守れていない条件は、ほかに 2 つあります。" in text
    assert "条件「守れ0」「守れ1」「守れ2」など 4 つは守れています。" in text
    assert judge(rows[5:], rival=TRIED).title == "条件を守れています"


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
    assert verdict.title == "学習の前より良い値と悪い値があります"
    assert verdict.text.endswith(
        "どの式を優先するかは、式の重みで変えられます。"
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
        assert verdict.text.endswith(
            "学習率を下げるか、式を確認してください。"
        )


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
    assert verdict.text.startswith("「誤差」は 0.1 で、学習する前の状態 (0.5) ")
    assert "「出力の図」ができていません。" in verdict.text


def test_run_directory_is_read(tmp_path: Path) -> None:
    """
    実験のディレクトリの 2 つの表を, 図の表がいくつあっても読むことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "evaluations"
    folder.mkdir()
    found = tables(
        [aim("分布の差", 0.1, 2.0), condition("端", 1e-6, 1.0, 1e-3)],
        {"ずれ": ("lower", 0.5, 0.3)}
    )
    fields = [
        Evaluation(name=f"field_{index:03}", split="test", kind="table",
                   rows=[{"u": 0.0}], total_rows=1, columns=["u"])
        for index in range(MAX_COMPARE_FILES + 1)
    ]
    for item in [*found, *fields]:
        (folder / f"{item.name}.json").write_text(json.dumps({
            "name": item.name, "split": item.split, "kind": item.kind,
            "columns": item.columns, "rows": item.rows, "better": item.better,
            "baseline": item.baseline
        }, ensure_ascii=False), encoding="utf-8")
    verdict = read_verdict(tmp_path)
    assert verdict == verdict_of(found)
    assert verdict.title == "学習の前より悪い値があります"

    # 式ごとの値の表が無ければ, 今までどおり記録していない
    (folder / "terms.json").unlink()
    assert read_verdict(tmp_path).reason == NOT_RECORDED
