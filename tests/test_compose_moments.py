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


# 残りの石を交互に 1 つか 2 つ取り, 最後に取った方が勝つ課題. 選んだ手の log 確率
# に, 勝ったかを掛けて学習する. 選ぶ確率を散らす式も足してある
STONES = """
P: モデル 7 -> 2
残り: 6 回, 始め randint(6, 64) + 1, 次 max(0, 残り - 1 - 選んだ手)
選んだ手 = pick(P(one_hot(残り, 7)))
前 = stop(残り[0:6])
手 = clip(前 - stop(残り[1:7]) - 1, 0, 1)
確率のlog = log_softmax(P(one_hot(前, 7)))
手のlog = sum(確率のlog * one_hot(手, 2), dim=2)
手数 = sum(前 > 0, dim=0)
向き = 1 - 2 * ((reshape(手数, 1, -1) - reshape(arange(6), 6, 1)) % 2 == 0)
"""
WINS = "勝つ手を増やす: -mean(sum(手のlog * 向き * (前 > 0), dim=0))" \
    " + 0.2 * mean(sum(exp(確率のlog) * 確率のlog, dim=2))"
SMART = "正しい手の割合{}: mean(argmax(P(one_hot([1, 2, 4, 5], 7)), dim=1)" \
    " == [0, 1, 0, 1])"

# 先の得の見積もりを, 今のモデルの値から作る課題
VALUES = "差: mean((sum(Q(今) * one_hot(手, 2), dim=1) - 得[:, 0]" \
    " - 0.9 * {})^2)"
STATES = {"今": [4], "次": [4], "手": [], "得": [1]}


def only_note(reading: Reading) -> Fault:
    """
    直す所が無く, 確認を求める所が 1 つだけの課題の, その所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    note: Fault
        確認を求める所
    """
    assert reading.faults == [] and len(reading.notes) == 1
    note = reading.notes[0]

    return note


@pytest.mark.parametrize(("marks", "marked"), [
    (" (大きいほど良い)", " (大きいほど良い、最良の時点を選ぶ)"),
    (" (大きいほど良い, 最良 1)", " (大きいほど良い、最良 1、最良の時点を選ぶ)"),
    (" (手本が 1) (大きいほど良い)",
     " (手本が 1) (大きいほど良い、最良の時点を選ぶ)")
])
def test_reward_task_is_told_to_choose_by_goodness(
    marks: str, marked: str
) -> None:
    """
    選んだ手の log 確率に報酬を掛けた値は, 小さいほど良いモデルとは限らない. 良さ
    の向きを書いた値で最良の時点を選ぶ行の例を出し, そのとおりに直すと何も伝えな
    い
    """
    note = only_note(read_compose(STONES, WINS, SMART.format(marks)))
    assert note.field == "measures" and note.example == SMART.format(marked)
    assert "「勝つ手を増やす」は、学習中のモデルが選んだ番号から" in note.message
    assert "良くなる前のモデルが残ることがあります" in note.message
    fixed = read_compose(STONES, WINS, note.example)
    assert fixed.faults == fixed.notes == []
    assert compose_config(fixed)["best"] == fixed.best


def test_reward_task_without_direction_is_told_what_to_write() -> None:
    """
    良さの向きを書いた値が無い課題では, 向きを決めつけずに, 書く所を伝える
    """
    plain = only_note(read_compose(STONES, WINS, SMART.format("")))
    assert plain.field == "measures" and plain.example == ""
    assert "「大きいほど良い」か「小さいほど良い」と" in plain.message

    # 学習の後だけに測る値では, 途中の時点を選べない
    late = SMART.format(" (大きいほど良い、学習の後だけ)")
    for measures in (None, late):
        note = only_note(read_compose(STONES, WINS, measures))
        assert note.field == "terms" and note.example == ""
        assert "「結果の確認に使う値」に、良さを表す値を" in note.message


@pytest.mark.parametrize("extra", [
    " + 0.01 * mean(手のlog^2)", "\n散らばり: 0.01 * mean(手のlog^2)"
])
def test_reward_task_with_another_term_is_told_too(extra: str) -> None:
    """
    手の選び方を散らばらせる式などを足しても, 合計は良さを表さないので伝える
    """
    right = SMART.format(" (大きいほど良い)")
    note = only_note(read_compose(STONES, WINS + extra, right))
    assert "「勝つ手を増やす」は、学習中のモデルが選んだ番号から" in note.message
    value = "小さくする値の合計" if extra.startswith("\n") else "この値"
    assert f"今のままだと、{value}が最も小さい時点の結果を使う" in note.message


@pytest.mark.parametrize(("names", "future", "words"), [
    ("Q: モデル 4 -> 2", "stop(max(Q(次), dim=1))", "stop で止めた値"),
    ("Q: モデル 4 -> 2\nT: モデル 4 -> 2, Q を 0.01 で追う",
     "max(T(次), dim=1)", "学習中のモデルを追いかけるモデル")
])
def test_target_from_the_model_is_chosen_by_goodness(
    names: str, future: str, words: str
) -> None:
    """
    目標を学習中のモデルの値から作る課題では, 良さの向きを書いた値で選ぶと決めて
    伝える. 「最良の時点を選ぶ」を書けば何も伝えず, 向きを書いた値が無ければ,
    書くように勧める
    """
    terms = VALUES.format(future)
    right = "正しい手 (大きいほど良い): mean(argmax(Q(今), dim=1) == 手)"
    reading = read_compose(names, terms, right, data=STATES)
    note = only_note(reading)
    assert words in note.message and note.example == ""
    assert "「正しい手」が最も良い時点の結果を使います" in note.message
    assert compose_config(reading)["best"] == "正しい手"
    marked = right.replace("良い)", "良い、最良の時点を選ぶ)")
    assert read_compose(names, terms, marked, data=STATES).notes == []
    plain = only_note(read_compose(names, terms, data=STATES))
    assert plain.field == "terms"
    assert "「結果の確認に使う値」に、良さを表す値を" in plain.message


# 絵を短い数の並びに縮めて戻し, その中で, 印の付いた件の向きを求める課題
FOLDED = "E: モデル x -> 2\nD: モデル 2 -> 3\n向き: 求める 1 x 2"
TURNED = "戻す: mse(D(E(x)), x)\n求める: mean((stop({}) - y * 向き)^2)"
CLOSE = "ずれ (小さいほど良い): mae(D(E(x)), x)"
RIGHT = "当たり (大きいほど良い): mean(E(x)[:, 0:1] * y > 0)"


@pytest.mark.parametrize(("names", "terms"), [
    (FOLDED, TURNED.format("E(x)")),
    # 番号に置き換える課題. 傾きを通す stop は数えず, 表と近づける所を数える
    ("E: モデル x -> 2\nD: モデル 2 -> 3\n表: 求める 8 x 2\n"
     "番号の値 = 表[argmin(dist(E(x), 表), dim=1)]\n"
     "通した値 = E(x) + stop(番号の値 - E(x))",
     "戻す: mse(D(通した値), x)\n近づける: 0.25 * mse(E(x), stop(番号の値))"),
    # 止めた中身が, モデルと一緒に求める値だけ
    (FOLDED, "戻す: mse(D(E(x)), x)\n寄せる: mean((E(x) - stop(向き))^2)")
])
def test_mixed_task_is_chosen_by_goodness(names: str, terms: str) -> None:
    """
    正解との差も一緒に小さくする課題でも, 学習の間に変わる値に合わせる式があれ
    ば, 合計でなく, 向きを書いた 1 つ目の値で選ぶ. 別の値で選ぶ行の例は, その
    まま写せる
    """
    data = {"x": [3], "y": [1]}
    rows = ["大きさ: mean(E(x)^2)", CLOSE, RIGHT]
    reading = read_compose(names, terms, "\n".join(rows), data=data)
    note = only_note(reading)
    assert note.line == 2 and reading.best == "ずれ"
    assert "合計は、小さいほど良いモデルとは限りません" in note.message
    other = note.message.split("例: 「")[1].removesuffix("」")
    assert other == RIGHT.replace("良い)", "良い、最良の時点を選ぶ)")
    chosen = read_compose(names, terms, "\n".join([*rows[:2], other]),
                          data=data)
    assert chosen.best == "当たり" and chosen.faults == chosen.notes == []


@pytest.mark.parametrize("closeness", [
    "特徴の差 (小さいほど良い): mse(予測, 次の特徴)",
    "遠さ (小さいほど良い): 1 - mean(sum(予測 * 次の特徴, dim=1))",
    "散らばり (大きいほど良い): 5 * mean(std(次の特徴, dim=0))",
    "見込み: max(E(zeros(3)))",
    # データは, モデルが出した値のどれを使うかを決めるだけ
    "印の件の平均 (大きいほど良い): "
    "mean(sum(E(x) * (y == 1), dim=0) / sum(y == 1))",
    "選んだ値 (大きいほど良い): mean(E(x) * one_hot(y[:, 0], 2))",
    "番号の値 (大きいほど良い): mean(E(x)[int(y[:, 0])])"
])
def test_model_only_value_does_not_choose(closeness: str) -> None:
    """
    モデルが出した値だけを比べる確認の値は, どの件にも同じ値を出すモデルでも良く
    なるので, 時点を選ぶのに使わない. データや決めた数と比べる値があれば, それで
    選ぶ
    """
    names = ("E: モデル 3 -> 2\nF: モデル 2 -> 2\nS: モデル 2 -> 1\n"
             "予測 = F(E(x))\n次の特徴 = E(次)")
    terms = ("特徴の予測: mse(予測, stop(次の特徴))\n"
             "散らばらせる: mean(relu(1 - std(E(x), dim=0)))\n"
             "状態: mse(S(E(x)), y)")
    data = {"x": [3], "次": [3], "y": [1]}
    alone = read_compose(names, terms, closeness, data=data)
    note = only_note(alone)
    assert alone.best is None and note.field == "terms"
    named = closeness.split(":")[0].split(" (")[0]
    assert f"「{named}」は、モデルが出した値だけで決まり" in note.message
    for value in ("mse(S(E(x)), y)", "mean(abs(S(E(x)) - 0.5))",
                  "mean(S(E(x)) < 0.5)",
                  "mse(S(E(x)), zeros(1) + 0 * S(E(x)))",
                  "mean(softmax(E(x), dim=1) * one_hot(y[:, 0], 2))",
                  "mean((S(E(x)) > 0) * (y == 1))"):
        told = f"{closeness}\n状態のずれ (小さいほど良い): {value}"
        reading = read_compose(names, terms, told, data=data)
        assert reading.best == "状態のずれ", value
        assert only_note(reading).line == 2


def test_task_without_truth_is_left_alone() -> None:
    """
    特徴の予測に, 特徴を散らばらせる式を足した課題で, 比べる正解がどこにも無けれ
    ば, 書けない値を書くようには勧めない. 正解と比べる式を足すと, その値を書く
    ように勧める
    """
    names = "E: モデル 3 -> 2\nF: モデル 2 -> 2\nS: モデル 2 -> 1"
    terms = ("特徴の予測: mse(F(E(x)), stop(E(次)))\n"
             "散らばらせる: mean(relu(1 - std(E(x), dim=0)))")
    right = "特徴の差 (小さいほど良い): mse(F(E(x)), E(次))"
    data = {"x": [3], "次": [3], "y": [1]}
    alone = read_compose(names, terms, right, data=data)
    assert alone.notes == [] and alone.best is None
    note = only_note(read_compose(
        names, f"{terms}\n状態: mse(S(E(x)), y)", right, data=data
    ))
    assert "「正解との差 (小さいほど良い、最良の時点を選ぶ)" in note.message


@pytest.mark.parametrize(("names", "terms", "measures"), [
    # 正解との差を小さくする課題
    ("f: モデル x -> 1", "差: mse(f, y)", "正しさ (大きいほど良い): -mae(f, y)"),
    # 止めたのは, 入れたデータと, 傾きを通すために番号に置き換えた値だけ
    (FOLDED, TURNED.format("x[:, 0:2]"), CLOSE),
    ("E: モデル x -> 2\nD: モデル 2 -> 3",
     "戻す: mse(D(E(x) + stop(round(E(x)) - E(x))), x)", CLOSE),
    # 固定したモデルが選んだ番号は, 学習の間に変わらない
    ("f: モデル x -> 3\ng: モデル x -> 3, 固定", "差: ce(f, pick(g))",
     "ずれ (小さいほど良い): mse(f, g)"),
    # 式ごとに動かすものを分けた課題は, いつも最後の時点を使う
    ("G: モデル 3 -> 1\nD: モデル 1 -> 1",
     "作る (G だけ): mean(softplus(-D(G(x))))\n見分ける (D だけ): "
     "mean(softplus(-D(y)) + softplus(D(stop(G(x)))))",
     "平均の差 (小さいほど良い): (mean(G(x)) - mean(y))^2")
])
def test_honest_loss_needs_no_choice(
    names: str, terms: str, measures: str
) -> None:
    """
    小さくする値が良さを表す課題と, 最後の時点を使う課題では, 何も伝えない
    """
    reading = read_compose(names, terms, measures, data={"x": [3], "y": [1]})
    assert reading.faults == reading.notes == [] and reading.best is None
