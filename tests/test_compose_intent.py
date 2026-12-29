"""
式で組み立てる役割の, 計算はできても, 書いた人のつもりと違う課題になる書き方を
見つけることを確認するテスト
"""

from typing import Optional

import pytest

from composed import FORMULAS
from ml_quest import answer, check, project_error
from ml_quest.compose import read_compose
from ml_quest.questions import BY_ID, PART
from test_compose_role import KEYS, composed

# 運ぶ荷の, 1 回ごとの加速度を求める課題の書き出し
MOVED = "dt: 0.1\na: 求める 40, -2..2\n"

# 1 件ごとに 3 つの数を出すモデルの課題
SHARED = "需要: 100..500\np: モデル 需要 -> 3\n"


def sentences(
    names: str, terms: str, measures: Optional[str] = None
) -> list[str]:
    """
    直す所の文を並べる関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと、守る条件」の答え
    measures: Optional[str] = None
        「結果の確認に使う値」の答え

    Returns
    ----------
    texts: list[str]
        直す所の文 (無ければ空)
    """
    reading = read_compose(names, terms, measures)
    assert not reading.notes or not reading.faults
    texts = [fault.sentence for fault in reading.faults]

    return texts


@pytest.mark.parametrize(("rows", "source", "start"), [
    ("v: 40 回, 始め 0, 次 v + dt * a", "a", "a * 0"),
    ("v: 40 回, 始め 1, 次 v + dt * a", "a", "1 + a * 0"),
    # 途中の量を挟む
    ("f = 2 * a\nv: 40 回, 始め 0, 次 v + dt * f", "f", "f * 0"),
    ("f = a - v\nv: 40 回, 始め 0, 次 v + dt * f", "f", "f * 0"),
    # 広がった速さを使うだけの行には出さない
    ("x: 40 回, 始め 0, 次 x + dt * v\nv: 40 回, 始め 0, 次 v + dt * a",
     "a", "a * 0"),
])
def test_whole_rows_in_loop_are_told(
    rows: str, source: str, start: str
) -> None:
    """
    1 回分のつもりで並びをまとめて足すと, 40 個を同時に進める別の課題になる
    ので, 1 回分の書き方と, 同時に進めるときの書き方を伝える
    """
    terms = "止まる: v[-1] = 0\n力: sum(a^2)"
    message, = sentences(MOVED + rows, terms)
    number = len((MOVED + rows).splitlines())
    assert message.startswith(f"{number} 行目「v: ")
    assert "始めは 1 つの数なのに、次の値は 40 個並びます。" in message
    assert (f"{source} の 1 回分を使うなら、{source}[step] と書きます "
            "(step は 0 から 39)。") in message
    assert f"始めの値を {start} のように 40 個の並びにします。" in message

    # 伝えた 2 つの書き方は, どちらも読める
    moved = f"dt * {source}"
    picked = rows.replace(moved, f"{moved}[step]")
    assert picked != rows and sentences(MOVED + picked, terms) == []
    if rows.count("始め") == 1 and "- v" not in rows:
        head, _, tail = rows.rpartition("始め ")
        widened = f"{head}始め {start}, 次{tail.partition('次')[2]}"
        assert sentences(MOVED + widened, terms) == []


def test_whole_rows_of_two_columns_are_told() -> None:
    """
    縦と横の並びでも, 始めの値の大きさと比べて見つける
    """
    names = "z: 0, 0\na: 求める 40 x 2, -2..2\nv: 40 回, 始め z, 次 v + {}"
    terms = "止まる: v[-1] = 0\n力: sum(a^2)"
    message, = sentences(names.format("a"), terms)
    assert "始めは 2 個なのに、次の値は 40 x 2 個に広がります。" in message
    assert sentences(names.format("a[step]"), terms) == []


@pytest.mark.parametrize("rows", [
    # 初めから 40 個を同時に進める
    "v: 40 回, 始め a * 0, 次 v + dt * a",
    "s: 求める 40\nv: 40 回, 始め s, 次 v + dt * a",
    # 縦と横の 2 つを同時に進める
    "g: 0, 9.8\nv: 40 回, 始め 0, 次 v + g + a[step]",
    # 合計は 1 つの数
    "v: 40 回, 始め 0, 次 v + dt * sum(a)",
    # 件ごとのデータを足す
    "x: 0..1\nv: 40 回, 始め 0, 次 v + x * a[step]",
    # 40 個の物を, 同じ位置から違う速さで同時に動かす (途中の量を挟んでも)
    "s: 求める 40\nx: 12 回, 始め 0, 次 x + dt * v\n"
    "v: 12 回, 始め s, 次 v - dt * x",
    "s: 求める 40\nx: 40 回, 始め 0, 次 x + dt * v\n"
    "v: 40 回, 始め s, 次 v - dt * x",
    "s: 求める 40\nf = 2 * v\nx: 12 回, 始め 0, 次 x + dt * f\n"
    "v: 12 回, 始め s, 次 v - dt * x",
])
def test_right_loops_are_accepted(rows: str) -> None:
    """
    同時に進める課題と, 件ごとの値を足す課題を止めず, 確認も求めない
    """
    names = MOVED + rows
    reading = read_compose(
        names, "a: mean(v[-1]^2) + sum(a^2)" + (
            " + sum(s^2)" if "s:" in names else ""
        )
    )
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.notes == []


@pytest.mark.parametrize(("position", "speed"), [(340, 40), (4, 40), (40, 0)])
def test_loops_of_other_counts_are_told(position: int, speed: int) -> None:
    """
    互いの値を使う 2 つの繰り返しは, 回数が違っても読み終わり, 回数をそろえる
    ように伝える
    """
    message, *_ = sentences(
        f"a: 求める 40\nθ: {position} 回, 始め 0, 次 θ + ω\n"
        f"ω: {speed} 回, 始め 0, 次 ω - sin(θ) + a[step]",
        "a: θ[-1]^2 + sum(a^2)"
    )
    assert ("θ と ω の回数を同じにしてください。" if speed else
            "正の整数ではありません。") in message


def test_other_count_is_only_noticed() -> None:
    """
    並びの数が回数と違えば, 複数の物を同時に動かす正しい課題のこともあるので,
    止めずに確認だけを求める
    """
    rows = "v: 50 回, 始め 0, 次 v + dt * a"
    problem = composed("cart")
    for key, text in zip(KEYS, (MOVED + rows, "a: sum(v[-1]^2) + sum(a^2)",
                                None)):
        problem = answer(problem, key, text)
    item, = check(problem)
    assert (item["level"], item["id"]) == ("warning", KEYS[0])
    assert "そのときは、並びを 50 個に増やします。" in item["message"]
    assert "40 個を同時に進めるなら、このままで構いません。" in item["message"]
    assert project_error(problem) is None


@pytest.mark.parametrize("formula", [
    "x(4) = 3", "x(T) = 3", "mse(x(4), 3)", "x の最後 = 3", "xの最後 = 3",
    "最後の x = 3"
])
def test_last_value_of_loop_is_explained(formula: str) -> None:
    """
    時刻を括弧で渡したり, 言葉で書いたりした最後の値は, [-1] の書き方を伝える
    """
    message, = sentences(
        MOVED + "x: 40 回, 始め 0, 次 x + dt * a[step]", f"着く: {formula}"
    )
    assert "最後の時刻の値は x[-1]、始めの値は x[0] と書きます。" in message


@pytest.mark.parametrize(("formula", "fixed"), [
    ("sum(p) = 需要", "sum(p, dim=1) = 需要[:, 0]"),
    ("需要 <= sum(p)", "需要[:, 0] <= sum(p, dim=1)"),
    ("10 * (sum(p) = 需要)", "10 * (sum(p, dim=1) = 需要[:, 0])"),
    ("mean(p) = 需要", "mean(p, dim=1) = 需要[:, 0]"),
    ("max(p) <= 2 * 需要", "max(p, dim=1) <= (2 * 需要)[:, 0]"),
    ("sum(p) = 需要[:, 0]", "sum(p, dim=1) = 需要[:, 0]"),
    # loss と, 差の 2 乗
    ("mse(sum(p), 需要)", "mse(sum(p, dim=1), 需要[:, 0])"),
    ("10 * mae(需要, sum(p))", "10 * mae(需要[:, 0], sum(p, dim=1))"),
    ("huber(mean(p), 需要)", "huber(mean(p, dim=1), 需要[:, 0])"),
    ("mean((sum(p) - 需要)^2)", "mean((sum(p, dim=1) - 需要[:, 0])^2)"),
    ("mean(abs(2 * 需要 - sum(p^2)))",
     "mean(abs((2 * 需要)[:, 0] - sum(p^2, dim=1)))"),
])
def test_pooled_condition_is_told(formula: str, fixed: str) -> None:
    """
    全ての件をまとめた値を, 件ごとの値と比べる条件は, 件数が増えるほど破るの
    で, 1 件ごとにまとめる書き方を伝える
    """
    message, = sentences(SHARED, f"需給 (p だけ): {formula}")
    assert "は全ての件の" in message
    assert f"「需給 (p だけ): {fixed}」のように書きます。" in message
    assert sentences(SHARED, f"需給 (p だけ): {fixed}") == []


def test_pooled_value_is_told_elsewhere() -> None:
    """
    途中の量にした合計と, 確認に使う値の中の比べ方でも見つける
    """
    message, = sentences(SHARED + "合計 = sum(p)", "需給: 合計 = 需要")
    assert "1 件ごとの合計は、sum(p, dim=1) と書きます。" in message
    message, = sentences(SHARED, "a: mean(p)", "割合: mean(sum(p) > 需要)")
    fixed = "割合: mean(sum(p, dim=1) > 需要[:, 0])"
    assert f"「{fixed}」のように書きます。" in message
    assert sentences(SHARED, "a: mean(p)", fixed) == []
    message, = sentences(SHARED + "差 = sum(p) - 需要", "需給: mean(差^2)")
    assert message.startswith("3 行目「差 = sum(p) - 需要」: ")
    fixed = "差 = sum(p, dim=1) - 需要[:, 0]"
    assert f"「{fixed}」のように書きます。" in message
    assert sentences(SHARED + fixed, "需給: mean(差^2)") == []
    message, = sentences(SHARED, "ずれ: mse(p, 2 * p) <= 需要")
    assert "まとめた値どうしを比べてください。" in message


@pytest.mark.parametrize("formula", [
    "sum(p) = sum(需要)", "mean(p) = 0", "sum(p^2) <= 3", "p = mean(p)",
    "sum(q) = 需要", "sum(需要) = q", "p / sum(p) = q[0]",
    "sum(枠) <= 上限", "max(枠) <= sum(枠)",
    # 平均で答えたときの誤差と, 平均や最大からの差
    "mse(mean(需要), 需要) >= mean(p)", "mean((p - mean(p))^2) <= 1",
    "mean(max(p) - p) <= 1", "mean((sum(p) - 3)^2) = 0",
    "mean((需要 - sum(需要) / 100)^2) >= mean(p)", "mse(p, 0) <= 1",
])
def test_right_conditions_are_accepted(formula: str) -> None:
    """
    まとめた値どうしの条件, 決まった数との条件, 平均にそろえる条件と, 件ごと
    でない値の合計を止めない
    """
    assert sentences(
        SHARED + "q: 求める 20\n枠: 求める 8 x 1\n上限: 求める 1",
        f"条件: {formula}\na: mean(p) + sum(q^2) + sum(枠) + 上限[0]"
    ) == []


@pytest.mark.parametrize("formula", [
    # 並べた値から番号で選んだ境目 (番号の計算だけに件数を使う)
    "mean(ずれ <= sort(ずれ[:, 0])[ceil(0.9 * count(組 == 1))])",
    "mean(ずれ <= 並べた[count(組 == 1) - 1])",
    # 一部の件の最大, 別の値の平均を境目にする
    "count((組 == 2) * (ずれ > max(where(組 == 1, ずれ, 0)))) / count(組 == 2)",
    "mean(where(ずれ >= mean(需要), 1, 0))",
])
def test_borders_are_accepted(formula: str) -> None:
    """
    決めた境目と 1 件ごとの値の大小を式の途中で見るときは, 止めない
    """
    names = (f"{SHARED}組 = randint(3, 100, 1)\nずれ = abs(p[:, 0:1] - 需要)\n"
             "並べた = sort(ずれ[:, 0])")
    assert sentences(names, "a: mean(p)", f"割合: {formula}") == []


def test_one_column_is_matched_by_choosing() -> None:
    """
    1 件ごとの合計を 1 列の値と比べたときは, 列を選ぶ書き方を伝える
    """
    message, = sentences(SHARED, "需給: sum(p, dim=1) = 需要")
    assert "需要[:, 0] と書くと、軸の数がそろいます。" in message
    assert sentences(SHARED, "需給: sum(p, dim=1) = 需要[:, 0]") == []


def test_help_shows_one_step_and_one_row() -> None:
    """
    欄の説明の例に, 1 回分の選び方, 最後の値と, 1 件ごとの合計の書き方がある
    """
    names, terms = (BY_ID[f"{PART}.compose.{name}"]["help"]
                    for name in ("names", "terms"))
    assert "次 pos + dt * vel[step]" in names and "pos[-1]" in names
    assert "sum(p, dim=1) = y[:, 0]" in terms
    assert "a[step]" in FORMULAS["crane"][0]


@pytest.mark.parametrize(("formula", "fixed", "words"), [
    ("sum(量) = 需要", "sum(量, dim=0) = 需要", "1 列ごとの合計なら"),
    ("mse(sum(量), 供給)", "mse(sum(量, dim=1), 供給)", "1 行ごとの合計なら"),
    ("sum(枠) = 需要", "sum(枠, dim=1) = 需要", "1 列ごとなら、dim=0 に"),
])
def test_pooled_table_is_told(formula: str, fixed: str, words: str) -> None:
    """
    表の合計を, 行か列ごとの値と比べたときも, まとめる軸の書き方を伝える
    """
    names = ("供給: 3, 5\n需要: 2, 4, 2\n量: 求める 2 x 3\n枠: 求める 3 x 3")
    rest = "\nb: sum(量^2) + sum(枠^2)"
    message, = sentences(names, f"届ける: {formula}{rest}")
    assert words in message and f"「届ける: {fixed}」のように" in message
    assert sentences(names, f"届ける: {fixed}{rest}") == []


# 荷の位置を進める課題と, 縦と横の位置を進める課題
RIDE = MOVED + "x: 40 回, 始め 0, 次 x + dt * a[step]\n手先 = 2 * x"
PLANE = ("始点: 0, 0\n目標: 3, 4\na: 求める 40 x 2, -2..2\n"
         "p: 40 回, 始め 始点, 次 p + a[step]")


@pytest.mark.parametrize(("names", "formula", "fixed", "wrong"), [
    # 始めの値と違う数には, どう動かしてもそろわない
    (RIDE, "x = 3", "x[-1] = 3", True),
    (RIDE, "10 * (3 = x)", "10 * (3 = x[-1])", True),
    (RIDE, "x = dt", "x[-1] = dt", True),
    # 全ての時刻で守る課題のこともある
    (RIDE, "x = 0", "x[-1] = 0", False),
    (RIDE, "手先 = 6", "手先[-1] = 6", False),
    (RIDE, "sin(x) = 0", "sin(x)[-1] = 0", False),
    (PLANE, "p = 目標", "p[-1] = 目標", False),
    (PLANE, "p[:, 0] = 3", "p[-1, 0] = 3", False),
    # 今の回数とほかの番号で, 表から 1 つの数を選んで進めた値
    (f"{PLANE}\n縦: 40 回, 始め 0, 次 縦 + a[step, 1]", "縦 = 4",
     "縦[-1] = 4", True),
    (f"{PLANE}\n縦: 40 回, 始め 0, 次 縦 + a[39 - step, 1]", "縦 = 4",
     "縦[-1] = 4", True),
])
def test_condition_of_all_times_is_told(
    names: str, formula: str, fixed: str, wrong: bool
) -> None:
    """
    繰り返しで進めた値を 1 つの値にそろえる条件は, 全ての時刻の条件になるの
    で, 最後の時刻だけの書き方を伝える. 始めの値だけで破ると分かるときのほか
    は, 止めずに確認を求める
    """
    terms = f"着く: {formula}\n力: sum(a^2)"
    reading = read_compose(names, terms)
    note, = reading.faults if wrong else reading.notes
    assert [bool(reading.faults), bool(reading.notes)] == [wrong, not wrong]
    assert "全ての時刻で" in note.sentence
    assert f"「着く: {fixed}」と書きます。" in note.sentence
    assert ("このままで構いません。" in note.sentence) is not wrong
    fixed = read_compose(names, terms.replace(formula, fixed))
    assert fixed.faults == fixed.notes == []


@pytest.mark.parametrize("formula", [
    "x <= 3", "x[-1] = 3", "x[1:] = 3", "x = 道", "x[-1] = x[0]",
    "sum(x) = 3", "a = 0", "x[20] = 1", "mean((x - 3)^2)",
])
def test_right_times_are_accepted(formula: str) -> None:
    """
    範囲を守る条件, 時刻を選んだ条件, 時刻ごとの値にそろえる条件には, 確認も
    求めない
    """
    reading = read_compose(f"{RIDE}\n道: 求める 41",
                           f"条件: {formula}\n力: sum(a^2) + sum(道^2)")
    assert reading.faults == reading.notes == []
