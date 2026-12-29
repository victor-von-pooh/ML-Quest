"""
式で組み立てる役割の, 決まった正解のつもりで「=」と書いた乱数に, 1 度だけ引く書
き方を伝えることを確認するテスト
"""

import re
from typing import Optional

import pytest

from composed import FORMULAS, PART, composed
from ml_quest import answer, check, project_error
from ml_quest.compose import read_compose
from ml_quest.compose_draws import draws_directly
from ml_quest.compose_language_drafts import DRAFTS
from ml_quest.compose_lines import FIELDS, Reading
from ml_quest.compose_role import compose_notes
from ml_quest.formula_syntax import parse_formula
from ml_quest.questions import BY_ID
from test_compose_examples import SHAPES
from test_compose_language import COLUMNS
from test_compose_uses import TASKS

# 振幅だけの記録から, 元の波を戻す課題
PHASE = ("元 = complex(normal(32), normal(32))\n強さ = abs(fft(元))\n"
         "x: 求める 32, 複素数", "合わせる: mean((abs(fft(x)) - 強さ)^2)")

# 記録を作った矢印を, 記録だけから当てる課題
CAUSE = ("矢印 = where(uniform(5, 5) > 0.7, 1, 0) * (1 - eye(5))\n"
         "X = normal(3000, 5) @ inv(eye(5) - 矢印 / 5)\n"
         "W: 求める 5 x 5, -2..2", "説明: sum((X - X @ W)^2) / 6000",
         "ずれ: max(abs(W - 矢印))")

# カメラの位置の付いた写真の, 名前から 1 件の形
SCENE = {"image": [3, 8, 8], "poses": [3, 4]}


def told(reading: Reading) -> list[str]:
    """
    乱数が引き直されることを伝える文を並べる関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    texts: list[str]
        文 (無ければ空)
    """
    assert [fault.sentence for fault in reading.faults] == []
    texts = [note.sentence for note in reading.notes
             if "更新のたびに引き直されます" in note.sentence]

    return texts


def fixed_names(names: str, texts: list[str]) -> str:
    """
    「式で使うもの」の行を, 伝えた例の行に替える関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    texts: list[str]
        乱数が引き直されることを伝える文

    Returns
    ----------
    fixed: str
        例のとおりに直した答え
    """
    shown = "".join(text.rpartition("使い続けるなら、")[2] for text in texts)
    rows = {row.partition(":")[0]: row
            for row in re.findall("「([^」]*)」", shown)}
    fixed = "\n".join(rows.get(re.split(" = |:", line)[0], line)
                      for line in names.splitlines())

    return fixed


@pytest.mark.parametrize(("names", "terms", "measures", "rows"), [
    (*PHASE, None, ["元"]), (*CAUSE, ["矢印"]),
    (PHASE[0], "合わせる: abs(fft(x)) = 強さ", None, ["元"]),
    # 確認に使う値だけで, 正解と比べる. 測り方の A は比べる相手ではない
    ("A = complex(normal(128, 16), normal(128, 16))\n"
     "元 = complex(normal(16, 1), normal(16, 1))\n記録 = abs(A @ 元)^2\n"
     "z: 求める 16 x 1, 複素数", "ずれ: mse(abs(A @ z)^2, 記録)",
     "向き: 1 - abs(sum(conj(元) * z)) / (norm(元) * norm(z))", ["元"]),
    # 雑音は引き直してよい
    ("元 = normal(32)\n雑音 = 0.1 * normal(32)\n観測 = 元 + 雑音\n"
     "x: 求める 32", "差: mean((x - 観測)^2)", None, ["元"]),
    # 平均を引いてそろえた正解と, 重みを付けた差
    ("元 = normal(32)\n正解 = 元 - mean(元)\n重み: linspace(1, 2, 32)\n"
     "x: 求める 32", "差: sum(abs(重み * (x - 正解)))", None, ["元"]),
    # 直す行が使う行も, 「:」で書く
    ("t = linspace(0, 1, 32)\n元 = t * normal(32)\nx: 求める 32",
     "差: mae(x, 元)", None, ["元"]),
    # 始めの値の違う 16 組を, 同時に同じ正解に合わせる
    ("元 = normal(32)\nx: 求める 16 x 32", "差: mean((x - 元)^2)", None, ["元"]),
    # 決まった格子の値を当てるモデル
    ("格子: reshape(linspace(0, 1, 32), 32, 1)\n元 = uniform(32, 1)\n"
     "G: モデル 1 -> 1", "差: mse(G(格子), 元)", None, ["元"]),
    # 同じ回数だけ進める, 正解の動きと求める動き
    ("初め = normal(3)\nx: 求める 3\n真: 20 回, 始め 初め, 次 0.9 * 真\n"
     "道: 20 回, 始め x, 次 0.9 * 道", "差: mse(道, 真)", None, ["初め"])
])
def test_drawn_answer_is_told(
    names: str, terms: str, measures: Optional[str], rows: list[str]
) -> None:
    """
    求める値やモデルの値と比べる相手を「=」の乱数で書いたら, その行を直した例を
    伝える. 例を写すと, 直す所も注意も残らない
    """
    texts = told(read_compose(names, terms, measures))
    numbers = [1 + next(index for index, line in enumerate(names.splitlines())
                        if line.startswith(f"{row} = ")) for row in rows]
    assert [text.partition("「")[0] for text in texts] == [
        f"{number} 行目" for number in numbers
    ]
    fixed = fixed_names(names, texts)
    reading = read_compose(fixed, terms, measures)
    assert fixed != names and told(reading) == [] and reading.notes == []


def test_note_shows_fixed_row() -> None:
    """
    伝える文は, 何が起きるかと, その行を直した例. 使う行があれば一緒に並べる
    """
    text, = told(read_compose(*PHASE))
    assert text == (
        "1 行目「元 = complex(normal(32), normal(32))」: 元 の乱数は、更新のたび"
        "に引き直されます。求める値と比べる相手が毎回変わるので、学習しても合い"
        "ません。1 度だけ引いて使い続けるなら、「元: complex(normal(32), normal("
        "32))」のように書きます。"
    )
    text, = told(read_compose(
        "t = linspace(0, 1, 32)\n元 = t * normal(32)\nG: モデル 1 -> 1",
        "差: mse(G(reshape(t, 32, 1))[:, 0], 元)"
    ))
    assert "モデルの値と比べる相手が毎回変わる" in text
    assert "「t: linspace(0, 1, 32)」「元: t * normal(32)」のように" in text


@pytest.mark.parametrize(("names", "terms"), [
    # 決まった正解に雑音を足す
    ("元: normal(32)\n観測 = 元 + 0.1 * normal(32)\nx: 求める 32",
     "差: mean((x - 観測)^2)"),
    ("元: normal(32)\n雑音 = 0.1 * normal(32)\n記録 = fft(元) + 雑音\n"
     "x: 求める 32", "差: mean(abs(fft(x) - 記録)^2)"),
    ("t: linspace(0, 1, 32)\n記録 = exp(-t) + 0.1 * normal(32)\n"
     "x: 求める 32", "差: mean((x[1:] - 記録[1:])^2)"),
    ("初め = normal(3)\n真: 20 回, 始め 初め, 次 0.9 * 真\nk: 求める 0..1\n"
     "道: 20 回, 始め 初め, 次 k * 道\n揺れ = 0.01 * normal(21, 3)",
     "差: mse(道, reshape(真 + 揺れ, 21, 3))"),
    # 求める値の周りに散らばらせる (期待値を小さくする)
    ("p: 求める 3, 0..5\n動く = p * (1 + 0.1 * normal(3))\n目標: 1, 2, 3",
     "差: mean((動く^2 - 目標)^2)"),
    ("p: 求める 3\n揺れ = 0.1 * normal(3)", "差: mean((p + 揺れ)^2)"),
    # 何件もの乱数で, 1 つの値の期待値を小さくする
    ("n: 求める, 0..300\n需要 = 100 + 20 * normal(1000)",
     "差: mean((n - 需要)^2)"),
    ("k: 求める\n値 = exp(normal(10000))", "差: (k - mean(値))^2"),
    # 生成のモデルに乱数を渡し, 別々に引いた標本や, 散らばり方を比べる
    ("z = normal(256, 2)\n標本 = normal(256, 2) @ [[1, 2], [0, 1]]\n"
     "G: モデル z -> 2\n作る = G(z)",
     "差: mean(norm(作る - 標本, dim=1)) - 0.5 * mean(norm(作る - G(normal(256"
     ", 2)), dim=1))"),
    ("p: 求める 500\nq = normal(500)", "差: mean((sort(p) - sort(q))^2)"),
    # 同じ乱数から作った入力と正解
    ("x = 2 * uniform(256, 2) - 1\ny = sin(3 * x[:, :1]) * x[:, 1:]\n"
     "G: モデル 2 -> 1", "差: mse(G(x), y)"),
    ("元: normal(64, 8)\ne = noise(元)\nt = uniform(64, 1)\n"
     "混ぜた = (1 - t) * 元 + t * e\nV: モデル 8, 1 -> 8",
     "差: mse(V(混ぜた, t), e - 元)"),
    # 2 つの行の間で消える乱数
    ("w: 求める 4\n値: 1, 2, 3, 4\n隠し = 10 * normal(4, 4)\n"
     "送る = w + sum(隠し, dim=1) - sum(隠し, dim=0)",
     "差: sum(w * 値)\n量: norm(送る)"),
    ("c: 求める\n値: 1, 2, 3\n隠し = normal(3, 3)\n"
     "送る = 値 + sum(隠し - transpose(隠し), dim=1)", "差: (c - sum(送る))^2"),
    # 引き直した課題のそれぞれに合わせて, 途中で値を動かす
    ("x = normal(64, 2)\n傾き = normal(1, 2)\ny = sum(x * 傾き, dim=1)\n"
     "w: 求める 2, -1..1\ns: 求める 0..1\n差 = mean((sum(x * w, dim=1) - y)^2)"
     "\n後 = at(差, w=w - s * d(差, w))", "学んだ後: 後"),
    # 引き直した記録から, 途中の計算で当てた値と比べる
    ("真: 1, 2, 3\nX = normal(30, 3)\ny = X @ 真 + 0.1 * normal(30)\n"
     "w: 60 回, 始め zeros(3), 次 w + 0.1 * mean(X * reshape(y - X @ w, 30, 1)"
     ", dim=0)\nc: 求める 3", "差: mse(X @ c, y)\n近さ: mse(w[-1], c)")
])
def test_right_draws_are_accepted(names: str, terms: str) -> None:
    """
    毎回引き直すのが正しい式では, 何も伝えない
    """
    assert told(read_compose(names, terms)) == []


def test_searched_order_is_not_told() -> None:
    """
    試しながら探す課題は「=」の乱数も 1 回だけ引くので, 何も伝えない
    """
    assert told(read_compose(
        "値 = normal(8)\n積む: 求める 8, 0/1", "差: sum((積む - 値)^2)"
    )) == []


def test_drafts_and_tasks_are_not_told() -> None:
    """
    下書きとテストの課題には, 間違って伝えない (写せる見本は
    test_compose_guide.py で確かめる)
    """
    shapes = {**SHAPES, "scene": SCENE}
    tasks = [
        *((texts, shapes.get(name)) for name, texts in FORMULAS.items()),
        *(([draft.get(name) for name in FIELDS], COLUMNS)
          for draft in DRAFTS.values()),
        *((texts, data) for *texts, data in TASKS.values())
    ]
    readings = [read_compose(**dict(zip(FIELDS, texts)), data=data)
                for texts, data in tasks]
    assert [told(reading) for reading in readings] == [[]] * len(readings)

    # 「=」に乱数を書いた課題を, 確かに含む
    drawn = [reading for reading in readings if any(
        draws_directly(parse_formula(row, reading.models, mixed=True))
        for row in reading.values.values()
    )]
    assert len(drawn) >= 5


def test_note_does_not_stop_export() -> None:
    """
    確認を求めるだけで, 書き出しは止めない
    """
    problem = composed("matrix")
    for part, text in zip(FIELDS, (*PHASE, None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    (key, text), = compose_notes(problem)
    assert key == f"{PART}.compose.names" and "引き直されます" in text
    assert project_error(problem) is None
    assert any(text in str(item) for item in check(problem))


def test_help_tells_two_ways_to_draw() -> None:
    """
    欄の説明に, 引き直す乱数と 1 度だけ引く乱数の書き方と使う場面があり, 分布の
    記号で書いた行への案内に, 1 度だけ引く書き方がある
    """
    text = BY_ID[f"{PART}.compose.names"]["help"]
    again, once = (
        "更新のたびに引き直す乱数は、「e = normal(32)」のように「=」で書きます "
        "(モデルに入れて、平均を小さくするときなど)。",
        "1 度だけ引いて使い続ける乱数は、「e: normal(32)」のように「:」で書きま"
        "す (隠した正解や、測り方の表など)。"
    )
    assert again + once in text

    # 説明に書いた 2 つの行を, 書いたとおりの引き方で読む
    reading = read_compose("e = normal(32)\nk: normal(32)\nx: 求める 32",
                           "差: mean((x - e * k)^2)")
    assert not reading.faults
    assert set(reading.values) == {"e"} and set(reading.constants) == {"k"}
    fault, = read_compose("z ~ N(0, 1)\nx: 求める 2", "差: sum(x^2)").faults
    assert "1 度だけ引いて使い続けるなら、「z: " in fault.sentence
