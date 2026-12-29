"""
役割「式で組み立てる」の, 学習の途中のどの時点の結果を残すか (「最良の時点を選
ぶ」) の書き間違いを, 書き出す前に伝えることを確認するテスト
"""

from typing import Any, Mapping

import pytest

from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_lines import Fault, Reading

# 途中の時点を選ぶ値の行と, 点を引いて学習するモデル
CHOSEN = "ずれ (小さいほど良い、最良の時点を選ぶ): max(abs(p))"
CURVE = "x: 0..1\nu: モデル x -> 1"
FLAT = "傾き: mean(d(u, x)^2)"
WORST = "ずれ (小さいほど良い、最良の時点を選ぶ): max(abs(u - x))"


def only_fault(reading: Reading) -> Fault:
    """
    1 つだけの直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    fault: Fault
        直す所
    """
    assert [(fault.field, fault.line) for fault in reading.faults] == [
        ("measures", reading.faults[0].line)
    ]
    fault = reading.faults[0]

    return fault


@pytest.mark.parametrize(("row", "example"), [
    ("ずれ (小さいほど良い、最良の時点を選ぶ、学習の後だけ): max(p)",
     "ずれ (小さいほど良い、最良の時点を選ぶ): max(p)"),
    ("ずれ (学習の後だけ、mm、最良の時点を選ぶ、小さいほど良い): max(p)",
     "ずれ (mm、最良の時点を選ぶ、小さいほど良い): max(p)")
])
def test_value_after_training_cannot_choose(row: str, example: str) -> None:
    """
    学習の後だけに測る値では, 途中の時点を選べない. どちらを消すかを伝え, 直した
    行はそのまま通る
    """
    fault = only_fault(read_compose("p: 求める 3", "量: sum(p^2)", row))
    assert "「学習の後だけ」と「最良の時点を選ぶ」を一緒には" in fault.message
    assert "1 回だけ測るなら「最良の時点を選ぶ」を消して" in fault.message
    assert fault.example == example
    fixed = read_compose("p: 求める 3", "量: sum(p^2)", example)
    assert fixed.faults == [] and compose_config(fixed)["best"] == fixed.best


def test_only_one_value_chooses() -> None:
    """
    2 行に書いた「最良の時点を選ぶ」は, 後の行だけを使わず, 1 つに決めるように伝
    える
    """
    rows = [CHOSEN, "幅: norm(p)",
            "最小 (mm、最良の時点を選ぶ、大きいほど良い): min(p)"]
    reading = read_compose("p: 求める 3", "量: sum(p^2)", "\n".join(rows))
    fault = only_fault(reading)
    assert fault.line == 3
    assert "書けるのは 1 行だけです" in fault.message
    assert "1 行目の「ずれ」にも書いてある" in fault.message
    assert fault.example == "最小 (mm、大きいほど良い): min(p)"

    # どちらの行から消しても通る
    for left in ([rows[0], rows[1], fault.example],
                 ["ずれ (小さいほど良い): max(abs(p))", *rows[1:]]):
        fixed = read_compose("p: 求める 3", "量: sum(p^2)", "\n".join(left))
        assert fixed.faults == []
    assert fixed.best == "最小 (mm)"


def test_every_marked_row_is_told_at_once() -> None:
    """
    守る条件がある課題と, 試しながら探す課題では, 1 つに決めさせずに, 書いた行の
    全てで消すように伝える
    """
    rows = f"{CHOSEN}\n最小 (大きいほど良い、最良の時点を選ぶ): min(p)"
    for names, terms, words in (
        ("p: 求める 3", "量: sum(p^2)\n合計: sum(p) = 1",
         "守る条件「合計」がある課題では"),
        ("p: 求める 順列 3", "量: sum(p * arange(3))", "消してください。")
    ):
        faults = read_compose(names, terms, rows).faults
        assert [fault.line for fault in faults] == [1, 2]
        assert all(words in fault.message for fault in faults)
        assert not any("1 行だけ" in fault.message for fault in faults)


def test_steady_limit_uses_the_last_moment() -> None:
    """
    いつも同じ条件がある課題では, 最後の時点の結果を使うことを伝え, 印だけを消した
    行の例を出す
    """
    terms = "量: sum(p^2)\n合計: sum(p) = 1"
    fault = only_fault(read_compose("p: 求める 3", terms, CHOSEN))
    assert "いつも最後の時点の結果を使います" in fault.message
    assert "条件を破ったまま値が良くなる時点があるので" in fault.message
    assert fault.example == "ずれ (小さいほど良い): max(abs(p))"
    fixed = read_compose("p: 求める 3", terms, fault.example)
    assert fixed.faults == [] and "best" not in compose_config(fixed)


@pytest.mark.parametrize(("limit", "told"), [
    ("端: u(0) = 1", True), ("正: u >= 0", True), ("平均: mean(u) = 1", True),
    ("正: 10 * (u >= 0)", False)
])
def test_growing_limit_is_noted(limit: str, told: bool) -> None:
    """
    守らせる強さを学習しながら上げることのある条件では, 止めずに, どの時点の結果を
    使うかの確認を求める. 重みを書いた条件の強さは上がらないので伝えない
    """
    reading = read_compose(CURVE, f"{FLAT}\n{limit}", WORST)
    notes = [note.message for note in reading.notes
             if note.field == "measures"]
    assert reading.faults == [] and reading.best == "ずれ"
    assert len(notes) == told
    assert all("最後の時点の結果を使います" in note
               and "この値が最も良い時点の結果を使います" in note
               for note in notes)

    # 印を書かなければ, 何も伝えない
    plain = read_compose(CURVE, f"{FLAT}\n{limit}",
                         WORST.replace("、最良の時点を選ぶ", ""))
    assert [note for note in plain.notes if note.field == "measures"] == []


@pytest.mark.parametrize("terms", [
    # 1 件ごとにデータと等しくする条件は, 測った値に合わせる式
    "小さく: mean(f(量)^2)\n合わせる: f(量) = 数",
    # 条件だけの課題と, stop を使う課題では, 強さを上げない
    "合わせる: f(量) = 数\n正: f(量) >= 0",
    "小さく: mean((f(量) - stop(f(量)))^2)\n正: f(量) >= 0"
])
def test_limits_that_do_not_grow_are_not_noted(terms: str) -> None:
    """
    守らせる強さが上がらない課題では, 最良の時点が今までどおり選ばれるので, 確認
    を求めない
    """
    reading = read_compose("f: モデル 量 -> 1", terms, (
        "差 (小さいほど良い、最良の時点を選ぶ): mean(abs(f(量) - 数))"
    ), {"量": [1], "数": [1]})
    assert reading.faults == [] and reading.best == "差"
    assert [note for note in reading.notes if note.field == "measures"] == []


@pytest.mark.parametrize(("names", "terms", "value", "data"), [
    ("p: 求める 3", "量: sum(p^2)\n合計: sum(p) = 1", "max(p)", {}),
    # 途中の量, 繰り返し, 学習の進み具合を使っても, 条件はいつも同じ
    ("p: 求める 3\nq = 2 * p", "量: sum(p^2)\n合計: sum(q) = 1", "max(p)", {}),
    ("p: 求める 5\nv: 5 回, 始め 0, 次 v + p[step]",
     "量: sum(p^2)\n着く: v[-1] = 1", "max(p)", {}),
    ("p: 求める 3", "量: sum(p^2)\n合計: sum(p) >= progress", "max(p)", {}),
    ("w: 求める 0..5", "差: mse(w * 長さ, 数)\n上限: w <= 1",
     "mse(w * 長さ, 数)", {"長さ": [1], "数": [1]}),
    # モデル, データ, 点, 更新のたびに引く乱数を使う条件は, 毎回変わる
    (CURVE, f"{FLAT}\n端: u(0) = 1", "max(abs(u))", {}),
    ("x: 0..1\nM: モデル x -> 高さ 1, ゆれ 1",
     "量: mean(高さ^2)\n正: ゆれ >= 0.1", "max(高さ)", {}),
    ("w: 求める 0..5", "差: mse(w * 長さ, 数)\n上限: w * 長さ <= 1",
     "mse(w * 長さ, 数)", {"長さ": [1], "数": [1]}),
    ("x: 0..1\nw: 求める 0..5", "量: w^2\n下: w * x <= 1", "w", {}),
    ("p: 求める 3", "量: sum(p^2)\nゆれ: sum(p * normal(3)) <= 1", "max(p)",
     {})
])
def test_same_limits_as_training_are_refused(
    names: str, terms: str, value: str, data: Mapping[str, Any]
) -> None:
    """
    止める課題は, ML-Found が最良の時点を選ぶ設定を断る課題と同じ
    """
    pytest.importorskip("torch")
    definition = pytest.importorskip("ml_found.compose.definition")
    reading = read_compose(
        names, terms, f"見る値 (小さいほど良い、最良の時点を選ぶ): {value}", data
    )
    steady = definition.Composition(
        compose_config(reading)
    ).steady_terms(data)
    refused = ["いつも最後の時点の結果を使います" in fault.message
               for fault in reading.faults]
    assert refused == [True] * bool(steady)
