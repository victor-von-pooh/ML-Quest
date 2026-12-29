"""
式を組み立てて学習した実験 (ML-Found の compose) の結果を伝える文

実験が残す表 (evaluations/terms.json の式ごとの値と, evaluations/measures.json の
測る値) を読み, 比べる相手より良くなったかと, 条件を守れたかを文にする. 文は,
結論, 次にすること, 数の順に並べる. 正解の無い課題もあり, 値が悪くても作ったもの
を使えることがあるので, 良し悪しは決めない. 悪くなった値と, 守れていない条件があ
るかだけを呼ぶ側 (ml_quest.verdict) に返す. 式を形から探した課題では, 見つけた式
と, 測った値とのずれ (evaluations/laws.json) を文にする. 学ぶものが無い計算だけ
の課題には式ごとの値の表も比べる相手も無いので, 既知の値に届いたかと, 乱数を変え
て計算した値の幅 (evaluations/calculated.json) を文にする

ファイルは読まない. 評価の表は ml_quest.verdict の EvaluationLike の形で受け取る
"""

import math
import re
from typing import Any, NamedTuple, Optional

from ml_quest.compose_search import more_tries, tries_example
from ml_quest.compose_starts import USUAL_STARTS, more_starts, starts_example
from ml_quest.compose_tuned import seen_text
from ml_quest.formula_syntax import FUNCTIONS
from ml_quest.unmoved_values import (
    UNMOVED_TITLE, blocked_texts, quiet_texts, unmoved_of
)

# 式ごとの値の表, 測る値の表, 勾配を使わずに探した課題だけにある, 試した回数の
# 表, 式を形から探した課題だけにある, 長さごとの式の表, 始めの値を何通りも試した
# 課題だけにある, 組ごとの表, 計算だけの課題だけにある, 計算した式の表, 値が動
# いている途中か, 良くなり続けている途中で学習が終わったときだけにある, その値
# の表, 乱数から絵などを作る課題だけにある, 学習のデータとの近さの表, 正解との差
# を小さくする課題だけにある, いつも平均を答えたときとの比べの表, 渡したデータだ
# けでは求める値が 1 つに決まらないときだけにある, 別の答えの表, 1 度も動かなかっ
# た求める値があるときだけにある, その値と理由の表の名前
TERMS_EVALUATION = "terms"
MEASURES_EVALUATION = "measures"
SEARCH_EVALUATION = "search"
LAWS_EVALUATION = "laws"
STARTS_EVALUATION = "starts"
CALCULATED_EVALUATION = "calculated"
MOVING_EVALUATION = "moving"
COPIES_EVALUATION = "copies"
FLAT_EVALUATION = "flat"
ANOTHER_EVALUATION = "another"
UNMOVED_EVALUATION = "unmoved"
COMPOSED_EVALUATIONS = (
    TERMS_EVALUATION, MEASURES_EVALUATION, SEARCH_EVALUATION, LAWS_EVALUATION,
    STARTS_EVALUATION, CALCULATED_EVALUATION, MOVING_EVALUATION,
    COPIES_EVALUATION, FLAT_EVALUATION, ANOTHER_EVALUATION,
    UNMOVED_EVALUATION
)

# 求めた値が範囲の端で止まったかを数えた表の名前 (ml_quest.range_ends が数え
# る). ファイルの名前に使えない字なので, 実験の評価の表とは重ならない
RANGES_TABLE = "求めた値の範囲"

# 始めの値を何通り試したかと, 同じ良さの答えの数の表の名前 (ml_quest.start_rows
# が数える). 始めの値を何通りも試せる課題にだけある
STARTS_TABLE = "始めの値"

# 守る条件の守り具合だけを測る値の表の名前 (ml_quest.compose_kept が選ぶ)
KEPT_TABLE = "条件の守り具合を測る値"

# 言語モデルの調整で, 何の文に近づけたかの表の名前 (ml_quest.compose_tuned が見分
# ける). 調整したモデルが文を書いた実験にだけある
TUNED_TABLE = "近づけた文"

# 正解と比べた式と同じモデルを使う, 学習の後に使う値の表の名前
# (ml_quest.compose_flat が見分ける)
SHARED_TABLE = "同じモデルを使う値"

# Early Stopping で早く終えた学習の, 終えたエポックと, 良くならないときに待つ回
# 数の表の名前 (ml_quest.verdict_files が作る)
STOPPED_TABLE = "早く終えた学習"

# 答えが割れて, 残した答えに着いたものがこの数以下なら, 試す数を増やすことを勧め
# る. 何度も着いた答えなら, 数を増やしても変わりにくい
FEW_SAME = 2

# 答えをそのまま使えない理由の画面の文
LOST_REASON = "値が数にならなかった式があります。"
BROKEN_REASON = "守る条件を満たしていません。"

# 式ごとの値の表の列 (これがそろわない表は, 同じ名前の別の表とみなす)
TERM_COLUMNS = ("name", "formula", "kind", "value", "value_baseline", "worst")

# 長さごとの式の表の列 (error は, ずれを測った値の標準偏差で割った割合)
LAW_COLUMNS = ("chosen", "formula", "size", "error", "exact")

# 計算した式の表の列と, 乱数を使う計算だけにある, 乱数を変えて計算した値の幅の列
CALCULATED_COLUMNS = ("name", "formula", "kind", "value")
SPREAD_COLUMNS = ("lowest", "highest", "mean", "count")

# 動いていた値の表の列 (範囲の無い求める値では, 名前と種類のほかは空)
MOVING_COLUMNS = ("name", "kind", "since", "until", "before", "after")

# 近さの表の列. made は作った値, held は学習に使っていない件の, 一番近い学習のデ
# ータとの差の中央値. form の値 (絵か, 絵にできない配列) から, 文での呼び方
COPIES_COLUMNS = ("name", "form", "made", "held")
COPIED_FORMS = {"picture": "絵", "array": "データ"}

# 学習したデータの写しが多いとみなす, held に対する made の割合. 色の付いた図形
# の絵で, 学習の枚数と長さを替えた 11 通りから決めた値 (絵の種類は 1 つ).
# 作った絵の 3 割より多くが写しのモデルは 0.59 倍まで, 写しがほとんど無いモデル
# は 0.79 倍から. 間には測った点が無い
COPIED_SHARE = 0.7

# 写しかどうかを決められない割合. 写しが多いモデルの絵でも, 値の範囲が学習の絵の
# 2 倍に広がると 1.25 倍を超える. 崩れた絵も 1.3 倍ほどになる
APART_TIMES = 1.2

# 計算した式の表の kind の値 (学習の後に使う値. 値は見本に残る)
USED_KIND = "学習の後に使う値"

# 結果に使った式より短くても勧める式の, ずれの割合の上限. 結果に使った式の 2 倍か,
# 0.1% の大きい方 (とても小さい余分な項の付いた式が, 結果に使われることがある)
SHORT_TIMES = 2
SHORT_SHARE = 0.001

# いつも平均を答えるのと変わらないとみなす, ずれの割合
FLAT_SHARE = 0.9

# いつも平均を答えたときとの比べの表の列. value が学習した後の値, flat が受け取っ
# た値を見ずに平均を答えたときの値, count が件数 (学習に使った件の行では空)
FLAT_COLUMNS = ("name", "split", "count", "value", "flat")

# 平均を答えたときと変わらないかを決められる件数. 学べているモデルでも, 件が少ない
# と偶然に平均より悪く見える. 検証とテストの両方で 20 件以上あり, どちらも
# FLAT_SHARE 以上なら, 間違いは 100 回に 2 回ほど
FLAT_COUNT = 20

# 最も大きく破った量の, 比べる値の大きさに対する割合の列 (無い実験もある)
SHARE_COLUMN = "worst_share"

# 式ごとの値の表の kind の値 (満たす式は条件)
AIM_KIND = "小さくする"
CONDITION_KIND = "満たす"

# 測る値の表の, 比べる相手の値と既知の最良の値の列の名前の終わり
BASELINE_SUFFIX = "_baseline"
KNOWN_SUFFIX = "_known"

# 比べる相手の名前 (ML-Found が書く文と同じ). モデルを学習する課題とデータのある
# 課題は BEFORE, 求める値だけの課題は TRIED
BEFORE = "学習する前の状態"
TRIED = re.compile(r"無作為に ([\d,]+) 回試した中で最も良い解")

# 試した回数の表の, 条件を破った量の合計の列 (守れたとみなすずれは 0 にしてある)
# と, 連続の値を探すときの探し方の名前 (method の列)
BROKEN_COLUMN = "broken"
CONTINUOUS_METHOD = "cma_es"

# 同じとみなす差の割合と, 届いたとみなす既知の最良の値との差の割合. 計算の丸め
# で「150 は 150 より悪い」と伝えないため
SAME_SHARE = 0.001
REACHED_SHARE = 0.01

# 守れているとみなす破った量 (単精度の計算の丸めの分) と, 比べる値の大きさに対す
# る割合. 割合があれば割合で見る. 需要 850 に 0.00006 足りないのは守れていて, 幅
# 0.0001 を 0.00006 破ったのは守れていないため
ROUNDING = 1e-6
KEPT_SHARE = 0.001

# モデルを学習する課題で, 守れているとみなす破った量 (2 乗の平均) の, 学習の前に
# 全ての条件を破っていた量に対する割合 (1 / MET_PART). モデルの出力は方程式や端
# の条件をちょうどには満たさないので, 減ったかで分ける. 条件ごとの学習の前の値と
# 比べないのは, 右辺が 0 の方程式は, 学習の前のほぼ平らな出力でも満たしているた
# め
MET_PART = 100

# 式で呼んでいる関数とモデルの名前, モデルの値を使わない関数, 片側の 0
CALLED = re.compile(r"([^\W\d]\w*)\(")
STEADY = set(FUNCTIONS) - {"at", "d"}
ZERO = re.compile(r"\s*0(\.0*)?\s*")

# 文に並べる名前と, 守れていない条件の数の上限
MAX_SHOWN = 3

# 値の比べた結果. 向きを書いていない値は, 既知の値があれば届いたか (MATCHED) 違
# うか (APART) だけを見て, 無ければ比べずに数だけを出す (PLAIN)
LOST, WORSE, OVER, REACHED, BETTER, SAME, ALONE, MATCHED, APART, PLAIN = (
    "lost", "worse", "over", "reached", "better", "same", "alone", "matched",
    "apart", "plain"
)

# 向きを書いていない値の結果
UNAIMED_KINDS = (MATCHED, APART, PLAIN)

# 既知の値に届いていない結果 (既知の値がある値だけに使う)
SHORT_KINDS = (BETTER, WORSE, SAME, APART)

# 結論に並べる順
TOLD_KINDS = (OVER, REACHED, MATCHED, BETTER, WORSE, SAME, ALONE, APART)

# 別の答えの表の列と, 行の kind の名前. データから決まっている, 2 つの値の比など
# の行も並ぶ
ANOTHER_COLUMNS = ("name", "kind", "value", "another", "usable")
LOOSE_KIND = "決まらない値"
DECIDED_KIND = "決まっている値"

LOST_TITLE = "計算できなかった値があります"
HELD_TITLE = "条件を守れています"
CALCULATED_TITLE = "計算が終わりました"
MOVING_TITLE = "一番良い値には届いていないかもしれません"
FLAT_TITLE = "いつも平均を答えたときと変わらない値があります"
LOOSE_TITLE = "渡したデータだけでは 1 つに決まらない値があります"
USABLE_NEXT = (
    "値が悪くても使えることはあるので、結果の中身も見て決めてください。"
)
STILL_NEXT = "学習率か式を確認してください。"
OVER_NEXT = "書き忘れた条件が無いかを確認してください。"
UNFAIR_NEXT = "値と結果の中身を見て決めてください。"
TRADE_NEXT = "どの式を優先するかは、式の重みで変えられます。"

# モデルを学習する課題で, 既知の値に届いていないときに勧めること (前に, 学習を
# 長くする方法が付く). 学習を長くするだけで届くことがある. 長くしても近づかない
# のは, 式かデータの間違いのことがある
LONGER_NEXT = (
    "増やして学習し直し、既知の値に近づくかを見てください。近づかなければ、式"
    "とデータを確認してください。"
)

# モデルを学習する課題で, 値が良くなり続けている途中で学習が終わったときに勧め
# ること (前に, 学習を長くする方法が付く). 長くしても良くならないこともあるの
# で, 言い切らない
GROWING_NEXT = "増やすと、もっと良くなることがあります。"

# 学習に使った件でも, いつも平均を答えるのと変わらない式があるときに勧めること.
# 学習を長くする方法を続けて書けるときは, 1 つの文にまとめる (前に, その方法が付
# く)
CLUE_NEXT = "受け取る値に答えの手がかりが入っているかを確認してください。"
STUCK_NEXT = f"エポック数が足りているかと、{CLUE_NEXT}"
STUCK_LONGER_NEXT = (
    "増やして学習し直し、平均を答えたときより良くなるかを見てください。良くなら"
    f"なければ、{CLUE_NEXT}"
)

# 条件どうしの重みを自動で決められる課題で, 条件を守れていないときに勧めること
BALANCED_NEXT = "条件に重みを書いているなら、消すと自動で決まります。"

# 小さくする式と条件を一緒に書いた課題で, 条件を守れていないときに勧めること. 競
# わせるモデルの課題のように, 条件の強さを自動で決めない課題もある (この表だけか
# らは分からない)
HELD_NEXTS = [
    "学習の回数を増やして、学習し直してください。",
    "条件に重みを書いているなら、消すと自動で決まることがあります。",
    "それでも守れない条件には、大きな重みを書いてください。"
]

# 試しながら探した課題で, 無作為に試した答えと値が同じときに伝えること. 組み合
# わせの少ない課題では, どちらも最良に届いていることが多い
SEARCHED_NEXT = (
    "組み合わせの少ない課題では、どちらも最も良い答えに届いていることがありま"
    "す。試す回数を増やして探し直し、値が変わらなければ、この答えを使えます。"
)

# 座標で微分する式か, 座標の値を決めた式. 座標を受け取るモデルのある課題にだけ
# 書く (この表だけからは, 書いた回数も, ほかの式の座標も分からない)
PLACED = re.compile(r"(?<![\w.])(?:d|at)\(")

# 座標を受け取るモデルが学べていないときに勧めること. 回数を書かないモデルは,
# 2 回以上上下する値をほとんど学べず, 学習を長くしても変わらない
CYCLES_NEXT = (
    "波や音のように何度も上下する値を求める課題で、座標の行に回数を書いていない"
    "なら、「x: 0..10, 20 回上下」のように、およその回数を書くと学べることがあり"
    "ます。"
)


class Reading(NamedTuple):
    # caution は悪くなった値か守れていない条件があるか, split は使った分割
    caution: bool
    title: str
    text: str
    split: Optional[str]
    # 答えをそのまま使えない理由 (使えるなら None)
    unmet: Optional[str] = None


class Rival(NamedTuple):
    # 比べる相手. name は文の中での呼び名, note は数の前に 1 回だけ出す説明,
    # learned は学習の前の値と比べるか, searched は勾配を使わずに探した課題か,
    # held は探した答えが全ての条件を守れたと ML-Found が決めたか
    name: str
    note: str
    learned: bool
    searched: bool
    held: bool = False


class Line(NamedTuple):
    # 1 つの値の, 比べた結果と, 数を並べた文の一部と, 既知の値があるか
    kind: str
    name: str
    text: str
    known: bool = False


class Breach(NamedTuple):
    # 条件を破った量. value と base は学習した後と比べる相手の 2 乗の平均,
    # worst は最も大きい量, met は計算の丸めの分とみなせるか, gap は破った量の
    # 呼び方, slope は微分を含む式か, aimed は決まった値に合わせる式か
    name: str
    value: float
    base: float
    worst: float
    met: bool
    gap: str
    slope: bool
    aimed: bool


class Copy(NamedTuple):
    # 乱数から作った値と, 学習のデータの近さ. called は学習のデータの呼び方,
    # made と held は近さの表の値, share は held に対する made の割合
    name: str
    called: str
    made: float
    held: float
    share: float


class Flat(NamedTuple):
    # いつも平均を答えるのと変わらない式. value は学習に使っていない件での値,
    # flat は平均を答えたときの値, trained は学習に使った件での値 (無ければ None)
    name: str
    value: float
    flat: float
    trained: Optional[float]


class Loose(NamedTuple):
    # 渡したデータだけでは 1 つに決まらない値. names は値の名前 (例に使う値が先
    # 頭), value と another は, 名前の順に並べた結果の値と別の答えの値, decided
    # は, データから決まっている比などの式と値 (無ければ None), usable は, 学習
    # の後に使う値がどちらの答えでもほとんど同じか
    names: list[str]
    value: list[str]
    another: list[str]
    decided: Optional[str]
    usable: bool


class Checked(NamedTuple):
    # 条件を見た結果. lost は破った量が数にならなかった名前, broken は守れてい
    # ない名前, kept は守れている条件の文, numbers は破った量の文
    lost: list[str]
    broken: list[str]
    kept: str
    numbers: list[str]


class Found(NamedTuple):
    # 結論にすること. names は比べた結果から値の名前 (良し悪しを言わない値は
    # 除く), unfair は比べる相手だけが守れていない条件, traded は片方が良く片方
    # が悪い式か, still は学習で何も動かなかったか, placed は座標を受け取るモデ
    # ルを学習した課題か, balanced は条件どうしの重みを自動で決められる課題か,
    # aimless は小さくする式の無い課題か, short は既知の値に届いていない値がある
    # か (学習の前の値と比べる課題だけ)
    names: dict[str, list[str]]
    checked: Checked
    unfair: list[str]
    traded: bool
    still: bool
    placed: bool
    balanced: bool
    aimless: bool
    short: bool


def composed_reading(evaluations: dict[str, Any]) -> Optional[Reading]:
    """
    式を組み立てて学習した実験の結果を伝える文を作る関数

    Parameters
    ----------
    evaluations: dict[str, Any]
        評価の名前から評価 (EvaluationLike)

    Returns
    ----------
    reading: Optional[Reading]
        見出しと文. 式ごとの値の表が無く, 計算だけの課題でもなければ None
    """
    terms = evaluations.get(TERMS_EVALUATION)
    if terms is None:
        return calculated_reading(evaluations.get(CALCULATED_EVALUATION),
                                  evaluations.get(MEASURES_EVALUATION))
    if not is_terms(terms):
        return None
    rival = rival_of(terms, evaluations.get(SEARCH_EVALUATION))
    measured = measure_lines(evaluations.get(MEASURES_EVALUATION), rival)
    laws = evaluations.get(LAWS_EVALUATION)
    if laws is not None and is_laws(laws):
        return law_reading(laws, numbers_of(measured, rival))

    # 条件の守り具合だけを測る値は, 小さくなっても良い答えとは限らないので, 数
    # だけを出す
    kept = {row["name"] for row in getattr(
        evaluations.get(KEPT_TABLE), "rows", []
    )}
    measured = [
        line._replace(kind=PLAIN, known=False)
        if line.name in kept and line.kind != LOST else line
        for line in measured
    ]

    # 向きのある測る値があればそれだけを比べ, 無ければ小さくする式の値を比べる
    aims = [line for line in measured if line.kind not in UNAIMED_KINDS]
    unaimed = [line for line in measured if line.kind in UNAIMED_KINDS]
    traded = not aims
    if traded:
        aims = [
            value_line(row["name"], finite_of(row, "value"),
                       finite_of(row, "value_baseline"), None, "lower", rival)
            for row in terms.rows if row["kind"] == AIM_KIND
        ]
    told = [line for line in [*aims, *unaimed] if line.kind != PLAIN]
    found = found_of(terms.rows, told, traded, rival)
    lost = bool(found.names.get(LOST) or found.checked.lost)
    worse = bool(found.names.get(WORSE)) and not found.traded
    flats = [] if lost or found.still else flats_of(
        evaluations.get(FLAT_EVALUATION), terms.split
    )
    copies = [] if lost else unshared_copies(
        copies_of(evaluations.get(COPIES_EVALUATION)), flats,
        evaluations.get(SHARED_TABLE)
    )
    copied = [copy for copy in copies if copy.share < COPIED_SHARE]
    loose = None if lost or found.still else loose_of(
        evaluations.get(ANOTHER_EVALUATION)
    )
    doubtful = loose is not None and not loose.usable

    # 求める値の全ての要素が動かなかったときは, 学習を長くしても始めの値を増やし
    # ても動かないので, 動かし方だけを勧める. 一部の要素だけなら, 答えが 0 に切れ
    # た所のこともあるので, 見出しとほかの勧めは変えない
    unmoved = [] if lost else unmoved_of(evaluations.get(UNMOVED_EVALUATION))
    halted = any(
        item.blocked and not item.part for item in unmoved
    ) and not is_reached([*aims, *unaimed], found)
    caution = lost or worse or doubtful or halted or bool(
        found.checked.broken or flats or copied
    )

    # 始めの値の表があるのは, 値を直接求める課題. 途中で終わったかは ML-Found が
    # 調べるので, 途中でなければ, 学習を長くしても変わらない. モデルを学習する
    # 課題では, 途中でも結果が悪いわけではないので, 見出しを変えない. 範囲の無
    # い求める値が動いていれば, どの課題でも, 範囲を書くことを先に勧める
    trained = rival.learned and evaluations.get(STARTS_TABLE) is None
    stopped = evaluations.get(STOPPED_TABLE)
    table = evaluations.get(MOVING_EVALUATION)
    unfinished = not (lost or halted) and is_unfinished(
        table, [*aims, *unaimed], found
    )
    growing = unfinished and trained and moved_values(table) is not None

    # 写しが多いモデルは, 長くすると写しが増えるので勧めない. 学習に使った件でも
    # 平均と変わらない式があれば, 平均の文でエポック数の確認を勧めるので, 重ねて
    # 書かない. 今の数か待つ回数を書けるときだけ, 長くする方法を後に続ける
    stuck = any(map(is_stuck, flats[:MAX_SHOWN]))
    longer = found.short and trained and not (stuck or copied or halted) and (
        growing or not unfinished
    )
    again = stuck and trained and not (
        copied or halted or found.checked.broken
    ) and (growing or not unfinished and stopped is not None)
    if growing:
        moving = [] if copied else growing_texts(
            table, stopped, again or longer and not worse
        )
    else:
        moving = moving_texts(table, stopped) if unfinished else []
    if again:
        until = moved_values(table)[1] if growing else None
        moving.append(f"{longer_way(stopped, until)}{STUCK_LONGER_NEXT}")
    clue = "" if again else CLUE_NEXT if (
        worse or halted or found.checked.broken or copied or moving
    ) else STUCK_NEXT
    lengthened = bool(moving or found.checked.broken)
    tuned = getattr(evaluations.get(TUNED_TABLE), "rows", [])
    count = sum(map(len, found.names.values()))

    # データが足りずに決まらない値は, 範囲を広げたり始めの値を増やしたりしても決
    # まらないので, 次にすることはデータを足すことだけにする
    settled = not (lost or halted) and (worse or not doubtful)
    text = "".join([
        *conclusions_of(found, rival),
        *(blocked_texts(unmoved) if halted else []),
        *(loose_texts(loose) if doubtful else []),
        *([] if lost else [seen_text(row, count) for row in tuned]),
        *flat_texts(flats, clue),
        *[copy_text(copy, lengthened) for copy in copies], *moving,
        *([] if halted else nexts_of(found, lost, worse, rival, bool(moving), (
            f"{longer_way(stopped)}{LONGER_NEXT}" if longer else ""
        ))),
        *(range_texts(
            evaluations.get(RANGES_TABLE), [*aims, *unaimed], found, rival
        ) if settled else []),
        *(start_texts(
            evaluations.get(STARTS_TABLE), [*aims, *unaimed], found
        ) if settled else []),
        *([] if lost else try_texts(
            evaluations.get(SEARCH_EVALUATION), [*aims, *unaimed], found
        )),
        *(usable_texts(loose) if loose is not None and loose.usable else []),
        *([] if halted else blocked_texts(unmoved)), *quiet_texts(unmoved),
        *numbers_of([] if found.still else [*aims, *unaimed], rival),
        *found.checked.numbers
    ])
    unmet = (LOST_REASON if lost else
             BROKEN_REASON if found.checked.broken else None)
    title = title_of(found, lost, worse, rival)
    if halted and not found.checked.broken:
        title = UNMOVED_TITLE
    elif flats and not worse and not found.checked.broken:
        title = FLAT_TITLE
    elif unfinished and not worse and not growing:
        title = moving_title(terms.rows)
    elif copied and not worse and not found.checked.broken:
        title = f"学習した{copied[0].called}の写しが多く混じっています"
    elif doubtful and not worse and not found.checked.broken:
        title = LOOSE_TITLE
    reading = Reading(
        caution=caution, title=title, text=text, split=terms.split,
        unmet=unmet
    )

    return reading


def calculated_reading(calculated: Any, measures: Any) -> Optional[Reading]:
    """
    学ぶものが無い, 計算だけの課題の結果を伝える文を作る関数

    比べる相手が無いので, 既知の値に届いたかと, 乱数による値の幅を伝える

    Parameters
    ----------
    calculated: Any
        計算した式の表 (EvaluationLike. 無ければ None)
    measures: Any
        測る値の表 (無ければ None)

    Returns
    ----------
    reading: Optional[Reading]
        見出しと文. 計算した式の表が無ければ None
    """
    if not is_calculated(calculated):
        return None
    lines = plain_lines(measures)
    names = {kind: [line.name for line in lines if line.kind == kind]
             for kind in {line.kind for line in lines}}
    endings = {
        LOST: "数になりませんでした (nan か無限大)。",
        OVER: "既知の最良の値を超えました。",
        REACHED: "既知の最良の値に届きました。",
        MATCHED: "既知の値に届きました。", APART: "既知の値とは違う値です。"
    }
    lost = LOST in names
    texts = [f"{listed(names[kind])}は{ending}"
             for kind, ending in endings.items() if kind in names]
    if lost:
        texts.append("0 で割る所や、log と sqrt に 0 以下の値が入る所が無いか"
                     "を確認してください。")
    texts += [*spread_texts(calculated.rows),
              *numbers_of(lines, Rival("", "", False, False))]
    used = [row["name"] for row in calculated.rows if row["kind"] == USED_KIND]
    if used:
        texts.append(f"{listed(used)}は、「見本」で見られます。")
    title = LOST_TITLE if lost else (
        "既知の値とは違う値があります" if APART in names
        else "既知の値に届きました" if {OVER, REACHED, MATCHED} & set(names)
        else CALCULATED_TITLE
    )
    reading = Reading(
        caution=lost, title=title, text="".join(texts),
        split=calculated.split, unmet=LOST_REASON if lost else None
    )

    return reading


def is_calculated(evaluation: Any) -> bool:
    """
    計算した式の表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike. 無ければ None)

    Returns
    ----------
    shaped: bool
        列がそろい, 全ての行が名前を持てば True
    """
    rows = getattr(evaluation, "rows", None)
    shaped = (
        evaluation is not None and evaluation.kind == "table"
        and isinstance(rows, list) and 0 < len(rows) == evaluation.total_rows
        and all(
            isinstance(row, dict) and set(CALCULATED_COLUMNS) <= set(row)
            and isinstance(row["name"], str) for row in rows
        )
    )

    return shaped


def plain_lines(evaluation: Any) -> list[Line]:
    """
    比べる相手の無い, 測る値の表の値を 1 つずつ見る関数

    Parameters
    ----------
    evaluation: Any
        測る値の表 (無ければ None)

    Returns
    ----------
    lines: list[Line]
        既知の値と比べた結果 (測る値の表が無いか, 形が違えば空)
    """
    if not is_measures(evaluation):
        return []
    row, lines = evaluation.rows[0], []
    better = getattr(evaluation, "better", None) or {}
    for name in row:
        if name.endswith(KNOWN_SUFFIX) and (
            name.removesuffix(KNOWN_SUFFIX) in row
        ):
            continue
        known = finite_of(row, f"{name}{KNOWN_SUFFIX}")
        line = value_line(name, finite_of(row, name), None, known,
                          better.get(name), Rival("", "", False, False))

        # 向きを書いた値に比べる相手が無いのは, 計算できなかったからではない
        if line.kind == ALONE:
            line = line._replace(kind=PLAIN if known is None else APART)
        lines.append(line)

    return lines


def spread_texts(rows: list[dict[str, Any]]) -> list[str]:
    """
    乱数を変えて計算した値の幅を文にする関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        計算した式の表の行

    Returns
    ----------
    texts: list[str]
        文 (幅のある値が無ければ空)
    """
    wide = [row for row in rows if None not in [
        finite_of(row, name) for name in SPREAD_COLUMNS
    ] and row["lowest"] < row["highest"]]
    if not wide:
        return []
    shown = "、".join(
        f"「{row['name']}」が {amount(row['lowest'])} から "
        f"{amount(row['highest'])} (平均 {amount(row['mean'])})"
        for row in wide[:MAX_SHOWN]
    )
    texts = [f"乱数を変えて {amount(wide[0]['count'])} 回計算すると、{shown} で"
             "した。"]

    return texts


def is_measures(evaluation: Any) -> bool:
    """
    測る値の表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike. 無ければ None)

    Returns
    ----------
    shaped: bool
        値を 1 行に並べた表なら True
    """
    shaped = (
        evaluation is not None and evaluation.kind == "table"
        and isinstance(evaluation.rows, list) and len(evaluation.rows) == 1
        and isinstance(evaluation.rows[0], dict)
    )

    return shaped


def is_laws(evaluation: Any) -> bool:
    """
    長さごとの式の表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike)

    Returns
    ----------
    shaped: bool
        列がそろい, 結果に使った式が 1 つだけあれば True
    """
    rows = evaluation.rows
    shaped = (
        evaluation.kind == "table" and isinstance(rows, list)
        and 0 < len(rows) == evaluation.total_rows
        and all(
            isinstance(row, dict) and set(LAW_COLUMNS) <= set(row)
            and isinstance(row["formula"], str)
            and finite_of(row, "size") is not None for row in rows
        ) and sum(row["chosen"] is True for row in rows) == 1
    )

    return shaped


def law_reading(laws: Any, numbers: list[str]) -> Reading:
    """
    式を形から探した実験の結果を伝える文を作る関数

    元の式が見つかったかは, 測ったときの誤差を知らないと決められないので, ずれの
    大きさと, 比べ方を伝える

    Parameters
    ----------
    laws: Any
        長さごとの式の表 (EvaluationLike)
    numbers: list[str]
        測る値の数の文

    Returns
    ----------
    reading: Reading
        見出しと文
    """
    chosen = next(row for row in laws.rows if row["chosen"] is True)
    error, start = finite_of(chosen, "error"), (
        f"見つけた式は「{chosen['formula']}」です。"
    )
    lost = error is None
    flat = not lost and error >= FLAT_SHARE
    if lost:
        title, texts = LOST_TITLE, [
            start, "確認に使った値の中に、この式で計算できない行があります。",
            "式を探した値と範囲が違わないかを確認してください。"
        ]
    elif flat:
        title, texts = "値に合う式は見つかりませんでした", [
            f"一番良かった式「{chosen['formula']}」でも、いつも平均を答えるのと"
            "ほとんど変わりません。",
            "式が受け取る値が足りているかと、使う関数が足りているかを確認して"
            "ください。長い式は、見つからないことがあります。"
        ]
    elif chosen["exact"] is True and error < SHORT_SHARE:
        title, texts = "全ての行に合う式が見つかりました", [
            start, "計算の丸めの範囲で、式を探した全ての行に合います。"
        ]
    else:
        title = f"見つけた式のずれは {share_text(error)}です"
        texts = [
            start, "ずれは、測った値の標準偏差に対する割合です。",
            *short_texts(laws.rows, chosen, error),
            "長さごとの式は、評価の「laws」の表で見比べられます。",
            "ずれが、測ったときの誤差と同じくらいなら、測った値に十分に合って"
            "います。それより大きければ、元の式はまだ見つかっていません。長い"
            "式は、見つからないことがあります。"
        ]
    reading = Reading(
        caution=lost or flat, title=title, text="".join([*texts, *numbers]),
        split=laws.split, unmet=LOST_REASON if lost else None
    )

    return reading


def short_texts(
    rows: list[dict[str, Any]], chosen: dict[str, Any], error: float
) -> list[str]:
    """
    結果に使った式と同じくらい合う, もっと短い式を勧める文を返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        長さごとの式の表の行
    chosen: dict[str, Any]
        結果に使った式の行
    error: float
        結果に使った式のずれの割合

    Returns
    ----------
    texts: list[str]
        文 (そのような式が無ければ空)
    """
    limit = max(SHORT_TIMES * error, SHORT_SHARE)
    near = [
        row for row in rows if row["size"] < chosen["size"]
        and finite_of(row, "error") is not None and row["error"] <= limit
    ]
    if not near:
        return []
    row = min(near, key=lambda item: item["size"])
    texts = [f"もっと短い「{row['formula']}」でも、ずれは "
             f"{share_text(row['error'])}です。短い式の方が、元の式に近いこと"
             "が多いです。"]

    return texts


def share_text(share: float) -> str:
    """
    割合を, 「です」の前に置く百分率の文字にする関数

    Parameters
    ----------
    share: float
        割合 (0 以上)

    Returns
    ----------
    text: str
        例: 「1.02% 」 (とても小さければ「0.001% 未満」)
    """
    text = "0.001% 未満" if share < 1e-5 else f"{amount(100 * share)}% "

    return text


def is_terms(evaluation: Any) -> bool:
    """
    式ごとの値の表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike)

    Returns
    ----------
    shaped: bool
        列がそろい, 全ての行が名前と分かる種類を持てば True
    """
    rows = evaluation.rows
    shaped = (
        evaluation.kind == "table" and isinstance(rows, list)
        and 0 < len(rows) == evaluation.total_rows
        and all(
            isinstance(row, dict) and set(TERM_COLUMNS) <= set(row)
            and isinstance(row["name"], str)
            and row["kind"] in (AIM_KIND, CONDITION_KIND) for row in rows
        )
    )

    return shaped


def finite_of(row: dict[str, Any], column: str) -> Optional[float]:
    """
    評価の行から有限の数 (負も含む) を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    number: Optional[float]
        有限の数. 他 (真偽値, nan, 無限大, 無い) は None
    """
    value = row.get(column)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number):
        return None

    return number


def rival_of(terms: Any, search: Any) -> Rival:
    """
    比べる相手の, 文の中での呼び名を決める関数

    Parameters
    ----------
    terms: Any
        式ごとの値の表
    search: Any
        試した回数の表 (勾配を使わずに探した課題でなければ None)

    Returns
    ----------
    rival: Rival
        比べる相手
    """
    name = getattr(terms, "baseline", None) or ""
    tried = TRIED.fullmatch(name)
    if name == BEFORE:
        # 求める値だけの課題もデータがあればここに入るので, 「学習前のモデル」
        # とは書かない
        called, note = "学習前", ""
    elif tried is not None:
        called = "ランダム探索"
        note = f"比べる相手は{called} ({tried[1]} 回) の最良解です。"
    else:
        called = "比べる相手"
        note = f"比べる相手は「{name}」です。" if name else ""
    row = next(iter(getattr(search, "rows", [])), {})
    rival = Rival(called, note, name == BEFORE, search is not None,
                  finite_of(row, BROKEN_COLUMN) == 0)

    return rival


def measure_lines(evaluation: Any, rival: Rival) -> list[Line]:
    """
    測る値の表の値を, 1 つずつ比べる関数

    Parameters
    ----------
    evaluation: Any
        測る値の表 (無ければ None)
    rival: Rival
        比べる相手

    Returns
    ----------
    lines: list[Line]
        比べた結果 (測る値の表が無いか, 形が違えば空)
    """
    if not is_measures(evaluation):
        return []
    row = evaluation.rows[0]
    better = getattr(evaluation, "better", None) or {}

    # 測る値の名前は使う人が決めるので, 比べる相手の値の列があるもの
    lines = [
        value_line(
            name, finite_of(row, name),
            finite_of(row, f"{name}{BASELINE_SUFFIX}"),
            finite_of(row, f"{name}{KNOWN_SUFFIX}"), better.get(name), rival
        ) for name in row if f"{name}{BASELINE_SUFFIX}" in row
    ]

    return lines


def value_line(
    name: str, value: Optional[float], base: Optional[float],
    known: Optional[float], side: Optional[str], rival: Rival
) -> Line:
    """
    1 つの値を, 比べる相手の値と既知の最良の値に照らす関数

    Parameters
    ----------
    name: str
        値の名前
    value: Optional[float]
        学習した後の値 (数でなければ None)
    base: Optional[float]
        比べる相手の値
    known: Optional[float]
        既知の最良の値 (無ければ None)
    side: Optional[str]
        向き (lower か higher). ほかは向きが分からないので, 既知の値に届いた
        かだけを見る
    rival: Rival
        比べる相手

    Returns
    ----------
    line: Line
        比べた結果と, 数を並べた文の一部
    """
    if value is None:
        return Line(LOST, name, "")
    kind = PLAIN
    if side in ("lower", "higher"):
        kind = kind_of(value, base, known, side == "higher")
    elif known is not None:
        kind = MATCHED if abs(value - known) <= margin_of(known, base) else (
            APART
        )

    # 括弧に入れる, 照らした値
    notes = [] if base is None else [f"{rival.name}は {amount(base)}"]
    if known is not None:
        called = "既知の値" if kind in UNAIMED_KINDS else "既知の最良の値"
        notes.append(f"{called}は {amount(known)}")
    if kind == APART and known:
        share = 100 * abs(value - known) / abs(known)
        notes.append(f"差は {amount(share)}%")
    if kind == WORSE:
        notes.append("大きいほど良い値" if side == "higher" else
                     "小さいほど良い値")
    text = f"「{name}」が {amount(value)}"
    if notes:
        text += f" ({'、'.join(notes)})"
    line = Line(kind, name, text, known is not None)

    return line


def kind_of(
    value: float, base: Optional[float], known: Optional[float], higher: bool
) -> str:
    """
    向きのある値の, 比べた結果を返す関数

    Parameters
    ----------
    value: float
        学習した後の値
    base: Optional[float]
        比べる相手の値 (数でなければ None)
    known: Optional[float]
        既知の最良の値 (無ければ None)
    higher: bool
        大きいほど良ければ True

    Returns
    ----------
    kind: str
        比べた結果
    """
    if known is not None:
        gain = (value - known) if higher else (known - value)
        margin = margin_of(known, base)
        if gain >= -margin:
            return OVER if gain > margin else REACHED
    if base is None:
        kind = ALONE
    elif is_same(value, base):
        kind = SAME
    else:
        kind = BETTER if (value > base) == higher else WORSE

    return kind


def margin_of(known: float, base: Optional[float]) -> float:
    """
    既知の値に届いたとみなす差を返す関数

    Parameters
    ----------
    known: float
        既知の値
    base: Optional[float]
        比べる相手の値. 既知の値が 0 のときの, 差の大きさの目安

    Returns
    ----------
    margin: float
        届いたとみなす差
    """
    margin = REACHED_SHARE * abs(known or base or 0.0)

    return margin


def is_same(value: Optional[float], base: Optional[float]) -> bool:
    """
    2 つの値がほぼ同じかを返す関数

    Parameters
    ----------
    value: Optional[float]
        値
    base: Optional[float]
        比べる値

    Returns
    ----------
    same: bool
        どちらも数で, 差が SAME_SHARE 以下なら True
    """
    same = value is not None and base is not None and (
        abs(value - base) <= SAME_SHARE * max(abs(value), abs(base))
    )

    return same


def found_of(
    rows: list[dict[str, Any]], aims: list[Line], alone: bool, rival: Rival
) -> Found:
    """
    比べた値と条件から, 結論にすることを選ぶ関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行
    aims: list[Line]
        比べた値と, 既知の値に届いたかを見た値
    alone: bool
        向きのある測る値が無く, 小さくする式の値を比べたか
    rival: Rival
        比べる相手

    Returns
    ----------
    found: Found
        結論にすること
    """
    checked = checked_conditions(rows, rival)
    names: dict[str, list[str]] = {}
    for line in aims:
        names.setdefault(line.kind, []).append(line.name)

    # 値を直接求める課題で, 良し悪しを言わない 3 つの場合. 条件を破っていれば,
    # 値の良さは条件を破った分. 比べる相手だけが条件を破っていても同じ. 条件を
    # 守って既知の最良の値に届いていれば, ほかの測る値は最良の解での値
    unfair: list[str] = []
    muted: tuple[str, ...] = ()
    if not rival.learned:
        if checked.broken:
            muted = TOLD_KINDS
        elif OVER in names or REACHED in names:
            muted = (WORSE,)
        elif WORSE in names:
            unfair = rival_breaks(rows)
            muted = tuple(
                kind for kind in TOLD_KINDS if kind not in UNAIMED_KINDS
            ) if unfair else ()
    names = {kind: names[kind] for kind in names if kind not in muted}

    # 小さくする式どうしは, 片方を下げると片方が上がることがある
    traded = alone and WORSE in names and BETTER in names
    aimed = set(names) - set(UNAIMED_KINDS)
    still = rival.learned and aimed == {SAME} and all(
        is_same(finite_of(row, "value"), finite_of(row, "value_baseline"))
        for row in rows
    )
    placed = rival.learned and any(
        PLACED.search(str(row["formula"])) for row in rows
    )

    # ML-Found は, 等しくする条件が 2 つ以上あれば重みを自動で決められる
    limits = [str(row["formula"]) for row in rows
              if row["kind"] == CONDITION_KIND]
    balanced = placed and sum(
        not re.search("[<>]", formula) for formula in limits
    ) > 1
    aimless = len(limits) == len(rows)
    short = rival.learned and not still and any(
        line.known and line.kind in SHORT_KINDS for line in aims
    )
    result = Found(names, checked, unfair, traded, still, placed, balanced,
                   aimless, short)

    return result


def checked_conditions(rows: list[dict[str, Any]], rival: Rival) -> Checked:
    """
    満たす式を, 守れていないものと守れているものに分ける関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行
    rival: Rival
        比べる相手

    Returns
    ----------
    checked: Checked
        条件を見た結果
    """
    lost, breaches = [], []
    for row in rows:
        if row["kind"] != CONDITION_KIND:
            continue
        breach = breach_of(row, rival)
        if breach is None:
            lost.append(row["name"])
        else:
            breaches.append(breach)
    broken = [breach for breach in breaches if not breach.met]
    if broken and rival.learned:
        return learned_conditions(lost, breaches)

    # 比べる値に対してわずかに破っているものは, 破った量も伝える
    met = [breach for breach in breaches if breach.met]
    near = [breach for breach in met if breach.worst > ROUNDING]
    kept = f"条件{names_of(met)}は{'ほぼ' if near else ''}守れています。"
    shown = (broken or near)[:MAX_SHOWN]
    amounts = "、".join(
        f"「{breach.name}」が {amount(breach.worst)}" for breach in shown
    )
    checked = Checked(
        lost=lost, broken=[breach.name for breach in broken],
        kept=kept if met else "",
        numbers=[f"最大の違反量は{amounts} です。"] if shown else []
    )

    return checked


def breach_of(row: dict[str, Any], rival: Rival) -> Optional[Breach]:
    """
    式ごとの値の表の満たす式の行から, 破った量を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        行
    rival: Rival
        比べる相手

    Returns
    ----------
    breach: Optional[Breach]
        破った量 (数でなければ None)
    """
    value, worst = finite_of(row, "value"), finite_of(row, "worst")
    if value is None or worst is None:
        return None

    # 順番や個数を探す課題は, 1,000 個のうち 1 個の違いも破ったことになるので,
    # 割合も計算の丸めの分だけにする. 連続の値を探す課題の = の条件は, ぴったり同
    # じになる値を試せない. ML-Found が 1 万分の 1 ほどのずれまで守れたとみなして
    # 探すので, 守れた答えかはその数え方に合わせる
    share = finite_of(row, SHARE_COLUMN)
    if share is None:
        met = worst <= ROUNDING
    elif rival.searched:
        met = min(worst, share) <= ROUNDING or (
            rival.held and share <= KEPT_SHARE
        )
    else:
        met = share <= KEPT_SHARE

    # 等式で破った量は残差. 大小の式が混ざるときは, どちらも指す違反量
    formula = str(row["formula"])
    breach = Breach(
        name=row["name"], value=value,
        base=finite_of(row, "value_baseline") or 0.0, worst=worst, met=met,
        gap="違反量" if re.search("[<>]", formula) else "残差",
        slope="d" in CALLED.findall(formula), aimed=has_aim(formula)
    )

    return breach


def has_aim(formula: str) -> bool:
    """
    モデルの出力を決まった値に合わせる条件かを返す関数

    0 に合わせる条件と, モデルの値どうしを合わせる条件は含めない. 学習の前の出
    力がどこでも 0 に近いだけで満たしてしまい, 学習の前に破っていた量が, 正解の
    大きさの目安にならないため

    Parameters
    ----------
    formula: str
        満たす式

    Returns
    ----------
    aimed: bool
        決まった値に合わせる条件か
    """
    sides = re.split("==|[<>]=?", formula)
    aimed = not any(ZERO.fullmatch(side) for side in sides) and any(
        STEADY.issuperset(CALLED.findall(side)) for side in sides
    )

    return aimed


def learned_conditions(lost: list[str], breaches: list[Breach]) -> Checked:
    """
    モデルを学習する課題の条件を, 学習で破った量が減ったかで分ける関数

    Parameters
    ----------
    lost: list[str]
        破った量が数にならなかった条件の名前
    breaches: list[Breach]
        条件を破った量

    Returns
    ----------
    checked: Checked
        条件を見た結果
    """
    before = sum(breach.base for breach in breaches)
    after = sum(breach.value for breach in breaches)
    single = len(breaches) == 1
    gap = "残差" if {breach.gap for breach in breaches} == {"残差"} else (
        "違反量"
    )
    broken = unmet_breaches(breaches)
    if not broken:
        most = max(breaches, key=lambda breach: breach.worst)
        total = "" if single else "の合計"
        return Checked(
            lost=lost, broken=[],
            kept=f"条件{names_of(breaches)}はほぼ守れています。",
            numbers=[f"{gap}の 2 乗平均{total}は {amount(before)} から "
                     f"{amount(after)} に減り、最大の{gap}は「{most.name}」の "
                     f"{amount(most.worst)} です。"]
        )

    numbers = [shrink_text(breach) for breach in broken[:MAX_SHOWN]]
    rest = [breach for breach in breaches if breach not in broken]
    if rest:
        most = max(rest, key=lambda breach: breach.worst)
        numbers.append(f"ほかの条件の最大の{gap}は「{most.name}」の "
                       f"{amount(most.worst)} です。")
    total = "" if single else "全ての条件の合計で、"
    if len(condition_groups(breaches)) > 1:
        total = "全ての条件の合計と、微分を含まない条件の合計の両方で、"
    numbers.append(f"{total}2 乗平均が学習前の {MET_PART} 分の 1 以下になること"
                   "を、守れた目安にしています。")
    checked = Checked(
        lost=lost, broken=[breach.name for breach in broken], kept="",
        numbers=numbers
    )

    return checked


def unmet_breaches(breaches: list[Breach]) -> list[Breach]:
    """
    モデルを学習する課題で, 学習しても守れていない条件を選ぶ関数

    Parameters
    ----------
    breaches: list[Breach]
        条件を破った量

    Returns
    ----------
    broken: list[Breach]
        守れていない条件 (書いた順)
    """
    names = set()
    for group in condition_groups(breaches):
        limit = sum(breach.base for breach in group) / MET_PART
        unmet = [breach for breach in group if not breach.met]
        if unmet and sum(breach.value for breach in group) > limit:
            # 1 つずつでは割合に収まる条件しか無ければ, 最も大きいもの
            most = max(unmet, key=lambda breach: breach.value)
            names |= {breach.name for breach in unmet
                      if breach.value > limit or breach is most}
    broken = [breach for breach in breaches if breach.name in names]

    return broken


def condition_groups(breaches: list[Breach]) -> list[list[Breach]]:
    """
    破った量の合計が減ったかを見る, 条件の組を返す関数

    始めや端の値を決める条件は, 方程式と分けても見る. 何度も上下するモデルで
    は, 学習の前の方程式の残差が何千にもなり, 全ての条件の合計だけでは, 始めの
    値がほとんど合っていなくても守れたことになるため. 途中の量の行に書いた微分
    は, 式の表からは分からないので, 値の条件とみなす

    Parameters
    ----------
    breaches: list[Breach]
        条件を破った量

    Returns
    ----------
    groups: list[list[Breach]]
        全ての条件と, 分けて見るときは微分を含まない条件
    """
    values = [breach for breach in breaches if not breach.slope]
    split = len(values) < len(breaches) and any(
        breach.aimed for breach in values
    )
    groups = [breaches, values] if split else [breaches]

    return groups


def shrink_text(breach: Breach) -> str:
    """
    守れていない条件を破った量が, 学習でどう変わったかの文を返す関数

    Parameters
    ----------
    breach: Breach
        条件を破った量

    Returns
    ----------
    text: str
        学習の前と後の 2 乗平均と, 最も大きい量の文
    """
    before, after = amount(breach.base), amount(breach.value)
    if is_same(breach.value, breach.base):
        change = f"{before} からほとんど変わらず"
    elif breach.value > breach.base:
        change = f"{before} から {after} に増え"
    else:
        change = f"{before} から {after} までしか減らず"
    text = (f"「{breach.name}」の{breach.gap}の 2 乗平均は {change}、最大の"
            f"{breach.gap}は {amount(breach.worst)} です。")

    return text


def rival_breaks(rows: list[dict[str, Any]]) -> list[str]:
    """
    比べる相手の解が破っている条件の名前を返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行

    Returns
    ----------
    names: list[str]
        条件の名前
    """
    names = [
        row["name"] for row in rows if row["kind"] == CONDITION_KIND
        and (finite_of(row, "value_baseline") or 0.0) > ROUNDING ** 2
    ]

    return names


def conclusions_of(found: Found, rival: Rival) -> list[str]:
    """
    結論の文を並べる関数

    Parameters
    ----------
    found: Found
        結論にすること
    rival: Rival
        比べる相手

    Returns
    ----------
    texts: list[str]
        文. 数にならなかったもの, 守れていない条件, 値, 守れている条件の順
    """
    names, checked, texts = found.names, found.checked, []
    if LOST in names:
        texts.append(f"{listed(names[LOST])}は数になりませんでした (nan か無限"
                     "大)。")
    if checked.lost:
        texts.append(f"条件{listed(checked.lost)}を破った量は数になりませんで"
                     "した (nan か無限大)。")
    if checked.broken:
        texts.append(f"条件{listed(checked.broken)}が守れていません。")
    if found.unfair:
        texts.append(f"{rival.name}の最良解は条件{listed(found.unfair)}を守れ"
                     "ていないので、値の良し悪しは比べられません。")
    if found.still:
        texts.append("学習の前から値がほとんど変わっていません "
                     f"({listed(names[SAME])})。")
    else:
        endings = {
            OVER: "既知の最良の値を超えました。",
            REACHED: "既知の最良の値に届きました。",
            MATCHED: "既知の値に届きました。",
            BETTER: f"{rival.name}より良い値です。",
            WORSE: f"{rival.name}より悪い値です。",
            SAME: f"{rival.name}とほぼ同じ値です。",
            ALONE: f"{rival.name}の値を計算できなかったので、比べていません。",
            APART: "既知の値とは違う値です。"
        }
        texts += [f"{listed(names[kind])}は{endings[kind]}"
                  for kind in TOLD_KINDS if kind in names]
    if checked.kept:
        texts.append(checked.kept)

    return texts


def is_moving(evaluation: Any) -> bool:
    """
    動いている途中で学習が終わった値の表の形かを返す関数

    Parameters
    ----------
    evaluation: Any
        評価 (EvaluationLike. 無ければ None)

    Returns
    ----------
    shaped: bool
        列がそろい, 全ての行が名前を持てば True
    """
    rows = getattr(evaluation, "rows", None)
    shaped = (
        evaluation is not None and evaluation.kind == "table"
        and isinstance(rows, list) and bool(rows) and all(
            isinstance(row, dict) and set(MOVING_COLUMNS) <= set(row)
            and isinstance(row["name"], str) for row in rows
        )
    )

    return shaped


def is_unfinished(table: Any, lines: list[Line], found: Found) -> bool:
    """
    値が動いている途中で学習が終わったことを伝えるかを返す関数

    条件を守れていないときは, 守れるまで学習することを別に勧める. 既知の最良の
    値に届いたか超えたときは, 学習を続けても良くならない

    Parameters
    ----------
    table: Any
        動いていた値の表 (ML-Found が, 途中で終わったと判定したときだけ書く)
    lines: list[Line]
        比べた値と, 向きを書いていない値
    found: Found
        結論にすること

    Returns
    ----------
    unfinished: bool
        伝えるなら True
    """
    unfinished = is_moving(table) and not (
        found.checked.broken or found.still or OVER in found.names
        or is_reached(lines, found)
    )

    return unfinished


def moved_values(table: Any) -> Optional[tuple[float, float, float, float]]:
    """
    動いていた値の表から, 前と後のエポックと, 前と後の値を読む関数

    Parameters
    ----------
    table: Any
        動いていた値の表

    Returns
    ----------
    values: Optional[tuple[float, float, float, float]]
        前のエポック, 終わったエポック, 前の値, 後の値. 名前だけの行 (範囲の無
        い求める値) なら None
    """
    found = tuple(finite_of(table.rows[0], column)
                  for column in MOVING_COLUMNS[2:])
    values = None if None in found else found

    return values


def longer_way(stopped: Any, until: Optional[float] = None) -> str:
    """
    学習を長くする方法の文の, 「増やす」の前までを返す関数

    Early Stopping で早く終えた学習は, エポック数を増やしても続かないので, 良く
    ならないまま待つ回数を増やすことを勧める

    Parameters
    ----------
    stopped: Any
        早く終えた学習の表 (最後まで学習したときは None)
    until: Optional[float] = None
        終わったエポック. 渡せば, 今の数も書く

    Returns
    ----------
    way: str
        文の始め
    """
    if stopped is None:
        now = "" if until is None else f"今の {amount(until)} より"
        return f"「学習を起動」の画面で「エポック数」を{now}"
    epoch, patience = (stopped.rows[0][key] for key in ("epoch", "patience"))
    now = "" if patience is None else f"今の {amount(patience)} より"
    way = (f"学習は、Early Stopping によって {amount(epoch)} エポックで終わり"
           "ました。「学習を起動」の画面の「学習の設定の中身」で、"
           f"early_stopping の patience (良くならないときに待つ回数) を{now}")

    return way


def growing_texts(table: Any, stopped: Any, later: bool) -> list[str]:
    """
    モデルを学習する課題で, 値が良くなり続けている途中で学習が終わったことの文
    を並べる関数

    結果が悪いわけではないので, 注意とは分けて, 長くすると良くなることがあると
    だけ伝える

    Parameters
    ----------
    table: Any
        良くなり続けていた値の表
    stopped: Any
        早く終えた学習の表 (最後まで学習したときは None)
    later: bool
        既知の値に届いていないなどで, 学習を長くすることを後の文で勧めるか

    Returns
    ----------
    texts: list[str]
        文
    """
    since, until, before, after = moved_values(table)
    name, tenths = table.rows[0]["name"], tenths_of(since, until)
    texts = [
        f"「{name}」は、学習の終わりの {tenths} 割でも、検証の値が "
        f"{amount(before)} から {amount(after)} に良くなり続けています。"
    ]
    if not later:
        texts.append(f"{longer_way(stopped, until)}{GROWING_NEXT}")

    return texts


def tenths_of(since: float, until: float) -> int:
    """
    学習の終わりの何割かを返す関数

    Parameters
    ----------
    since: float
        前のエポック
    until: float
        終わったエポック

    Returns
    ----------
    tenths: int
        割の数 (1 以上)
    """
    tenths = max(round(10 * (until - since) / max(until, 1)), 1)

    return tenths


def moving_texts(table: Any, stopped: Any) -> list[str]:
    """
    値が動いている途中で学習が終わったことと, 確かめ方の文を並べる関数

    合っている答えでも最後の桁が動いていることはあるので, 間違いとは言わない

    Parameters
    ----------
    table: Any
        動いていた値の表
    stopped: Any
        早く終えた学習の表 (最後まで学習したときは None)

    Returns
    ----------
    texts: list[str]
        文
    """
    values = moved_values(table)
    if values is None:
        names = [item["name"] for item in table.rows]
        texts = [
            f"求める値{listed(names)}は、動いている途中で学習が終わりました。",
            "答えの入りそうな範囲を、求める値の行に「"
            f"{names[0]}: 求める 0..100」のように書いて、学習し直してください。"
        ]
        return texts
    since, until, before, after = values
    name, tenths = table.rows[0]["name"], tenths_of(since, until)
    way = f"エポックを今の {amount(until)} より" if stopped is None else (
        longer_way(stopped)
    )
    texts = [
        f"「{name}」は、学習の終わりの {tenths} 割でも {amount(before)} から "
        f"{amount(after)} に変わっています。",
        f"{way}増やして学習し直し、値が変わらなくなるかを確認してください。"
    ]

    return texts


def moving_title(rows: list[dict[str, Any]]) -> str:
    """
    値が動いている途中で学習が終わったときの見出しを決める関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        式ごとの値の表の行

    Returns
    ----------
    title: str
        見出し. 守る条件があれば, 守れていることも伝える
    """
    limited = any(row["kind"] == CONDITION_KIND for row in rows)
    title = f"条件は守れていますが、{MOVING_TITLE}" if limited else (
        MOVING_TITLE
    )

    return title


def flats_of(table: Any, split: Optional[str]) -> list[Flat]:
    """
    いつも平均を答えるのと変わらない式を選ぶ関数

    検証の件と, 学習した後の値を測った件 (split) の両方で変わらない式だけを選ぶ

    Parameters
    ----------
    table: Any
        いつも平均を答えたときとの比べの表 (EvaluationLike. 無ければ None)
    split: Optional[str]
        学習した後の値を測った分割

    Returns
    ----------
    flats: list[Flat]
        式 (表が無いか, 形が違えば空)
    """
    rows = getattr(table, "rows", None)
    if table is None or table.kind != "table" or not isinstance(rows, list):
        return []
    parts: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if isinstance(row, dict) and {*FLAT_COLUMNS} <= {*row}:
            parts.setdefault(str(row["name"]), {})[row["split"]] = row
    flats = []
    for name, found in parts.items():
        held = [found[part] for part in dict.fromkeys(("valid", split))
                if part in found]
        if split not in found or not all(map(is_flat, held)):
            continue
        flats.append(Flat(
            name, finite_of(found[split], "value"),
            finite_of(found[split], "flat"),
            finite_of(found["train"], "value") if "train" in found else None
        ))

    return flats


def is_flat(row: dict[str, Any]) -> bool:
    """
    1 つの分割の値が, いつも平均を答えるのと変わらないかを返す関数

    Parameters
    ----------
    row: dict[str, Any]
        いつも平均を答えたときとの比べの表の行

    Returns
    ----------
    flat: bool
        変わらないか, 平均を答えたときより悪いなら True. 件数が少ないか, 値が数で
        なければ False
    """
    count, value, flat = (finite_of(row, column)
                          for column in FLAT_COLUMNS[2:])
    if None in (count, value, flat) or count < FLAT_COUNT or flat <= 0:
        return False

    return value >= FLAT_SHARE * flat


def is_stuck(flat: Flat) -> bool:
    """
    学習に使った件でも, いつも平均を答えるのと変わらないかを返す関数

    Parameters
    ----------
    flat: Flat
        いつも平均を答えるのと変わらない式

    Returns
    ----------
    stuck: bool
        変わらなければ True (学習に使った件での値が無ければ False)
    """
    stuck = flat.trained is not None and (
        flat.trained >= FLAT_SHARE * flat.flat
    )

    return stuck


def flat_texts(flats: list[Flat], clue: str) -> list[str]:
    """
    いつも平均を答えるのと変わらない式と, 次にすることの文を並べる関数

    学習に使った件でだけ値が下がっていれば, 件数が足りない. 学習に使った件でも同
    じなら, 件数を増やしても変わらない. 数エポックの試しでもそうなるので, 学習の長
    さも確認してもらう. 受け取る値から答えを決められない課題もあるので, 学べていな
    いとは言い切らない

    Parameters
    ----------
    flats: list[Flat]
        式
    clue: str
        学習に使った件でも同じ式があるときに, 次にすることの文 (後の文で勧める
        なら空)

    Returns
    ----------
    texts: list[str]
        文 (式が無ければ空)
    """
    texts, nexts = [], []
    for item in flats[:MAX_SHOWN]:
        name, value, flat, trained = item
        end = "と変わりません" if value * FLAT_SHARE <= flat else (
            "より悪い値です"
        )
        texts.append(
            f"「{name}」は、学習に使っていない件での値が {amount(value)} で、受"
            "け取った値を見ずにいつも平均を答えたときの "
            f"{amount(flat)} {end}。"
        )
        if trained is None:
            continue
        if not is_stuck(item):
            texts.append(f"学習に使った件では {amount(trained)} まで下がってい"
                         "ます。")
            nexts.append("学習用の件数を増やしてください。")
        else:
            texts.append("学習に使った件でも、平均を答えたときより良くなってい"
                         "ません。")
            nexts.append(clue)
    rest = len(flats) - MAX_SHOWN
    if rest > 0:
        texts.append(f"ほかに {rest} つの式も、いつも平均を答えたときと変わりま"
                     "せん。")

    return [*texts, *dict.fromkeys(nexts)]


def loose_of(table: Any) -> Optional[Loose]:
    """
    別の答えの表から, 1 つに決まらない値を読む関数

    Parameters
    ----------
    table: Any
        別の答えの表 (無ければ None)

    Returns
    ----------
    loose: Optional[Loose]
        1 つに決まらない値. 表が無いか, 形が違うか, 数にならない値があれば
        None
    """
    rows = getattr(table, "rows", None)
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and set(ANOTHER_COLUMNS) <= set(row)
        and isinstance(row["name"], str) for row in rows
    ):
        return None
    values = [row for row in rows if row["kind"] == LOOSE_KIND]
    decided = [row for row in rows if row["kind"] == DECIDED_KIND]
    texts = {side: [side_text(row, side) for row in [*values, *decided]]
             for side in ("value", "another")}
    if not values or None in [*texts["value"], *texts["another"]]:
        return None
    count = len(values)
    loose = Loose(
        names=[row["name"] for row in values],
        value=texts["value"][:count], another=texts["another"][:count],
        decided=(f"{decided[0]['name']} = {texts['value'][count]}"
                 if decided else None),
        usable=all(row["usable"] is True for row in values)
    )

    return loose


def side_text(row: dict[str, Any], side: str) -> Optional[str]:
    """
    別の答えの表の値を, 文に出す形にする関数

    Parameters
    ----------
    row: dict[str, Any]
        行
    side: str
        列の名前

    Returns
    ----------
    text: Optional[str]
        数は文に出す桁にし, 文字 (複素数) はそのまま. どちらでもなければ None
    """
    value, number = row[side], finite_of(row, side)
    if isinstance(value, str):
        text = value
    else:
        text = None if number is None else amount(number)

    return text


def loose_texts(loose: Loose) -> list[str]:
    """
    値が 1 つに決まらないことと, 別の答えの例と, 次にできることの文を並べる関数

    Parameters
    ----------
    loose: Loose
        1 つに決まらない値

    Returns
    ----------
    texts: list[str]
        文
    """
    first, count = loose.names[0], len(loose.names)
    if count == 2:
        one, two = (
            f"「{first}」が {left} で「{loose.names[1]}」が {right} の答え"
            for left, right in (loose.value, loose.another)
        )
        example = f"例えば、{one}も、{two}も、データに同じくらい合います。"
    else:
        rest = "、残りの値を合わせて変えれば" if count > 2 else ""
        example = (f"例えば、「{first}」が {loose.value[0]} の答えも "
                   f"{loose.another[0]} の答えも{rest}、データに同じくらい合い"
                   "ます。")
    texts = [
        f"求める値{listed(loose.names)}は、渡したデータだけでは 1 つに決まりま"
        "せん。", example
    ]
    if loose.decided is not None:
        texts.append(f"データから決まっているのは、{loose.decided} だけです。")
    texts.append(deciding_text(count))

    return texts


def usable_texts(loose: Loose) -> list[str]:
    """
    値は 1 つに決まらないが, 使う値は変わらないことを伝える文を並べる関数

    人の特徴と物の特徴の掛け算で点を当てる課題などでは, 特徴の値は決まらないの
    が普通で, 当てた点は変わらない. 結果は悪くないので, 注意にはしない

    Parameters
    ----------
    loose: Loose
        1 つに決まらない値

    Returns
    ----------
    texts: list[str]
        文
    """
    texts = [
        "学習の後に使う値は、そのまま使えます。",
        f"求める値{listed(loose.names)}は 1 つに決まりませんが、渡したデータで"
        "は、どの答えでも使う値はほとんど変わりません。",
        "求めた値そのものを読み取りたいときや、渡したデータに無い組み合わせに使"
        f"うときは、{deciding_text(len(loose.names))}"
    ]

    return texts


def deciding_text(count: int) -> str:
    """
    1 つに決まらない値を決めるためにできることの文を返す関数

    Parameters
    ----------
    count: int
        決まらない値の数

    Returns
    ----------
    text: str
        文
    """
    if count == 1:
        return "この値が効く別の測定を足してください。"
    which = "どちらか" if count == 2 else "どれか"
    text = (f"{which}を分かっている数にするか、値を見分けられる別の測定を足して"
            "ください。")

    return text


def unshared_copies(
    copies: list[Copy], flats: list[Flat], shared: Any
) -> list[Copy]:
    """
    平均を答えるのと変わらない式と, 同じモデルを使う値を除く関数

    平均しか学んでいないモデルが作った値は, 学習のデータと近くても遠くても, 平均の
    ことだけを伝える

    Parameters
    ----------
    copies: list[Copy]
        値ごとの近さ
    flats: list[Flat]
        いつも平均を答えるのと変わらない式
    shared: Any
        同じモデルを使う値と式の表 (EvaluationLike. 無ければ None)

    Returns
    ----------
    copies: list[Copy]
        残した値
    """
    names = {flat.name for flat in flats}
    told = {row["use"] for row in getattr(shared, "rows", [])
            if row["term"] in names}
    copies = [copy for copy in copies if copy.name not in told]

    return copies


def copies_of(table: Any) -> list[Copy]:
    """
    乱数から作った値と学習のデータの近さの表を読む関数

    Parameters
    ----------
    table: Any
        近さの表 (EvaluationLike. 無ければ None)

    Returns
    ----------
    copies: list[Copy]
        値ごとの近さ (表が無いか, 形が違えば空)
    """
    rows = getattr(table, "rows", None)
    if table is None or table.kind != "table" or not isinstance(rows, list):
        return []
    copies = []
    for row in rows:
        if not isinstance(row, dict) or not {*COPIES_COLUMNS} <= {*row}:
            continue
        made, held = finite_of(row, "made"), finite_of(row, "held")
        if made is None or not held or row["form"] not in COPIED_FORMS:
            continue
        copies.append(Copy(str(row["name"]), COPIED_FORMS[row["form"]], made,
                           held, made / held))

    return copies


def copy_text(copy: Copy, lengthened: bool) -> str:
    """
    作った値が学習のデータの写しになっていないかの文を返す関数

    差だけでは, 向きや値の範囲を変えただけの写しは見つからない. 差が小さくない
    ときも, 写しでないとは言わない

    Parameters
    ----------
    copy: Copy
        近さ
    lengthened: bool
        ほかの文で, 学習を長くすることを勧めているか. 勧めているなら, 短くするこ
        とは勧めない

    Returns
    ----------
    text: str
        文
    """
    name, called = copy.name, copy.called
    gap = (f"一番近い学習の{called}との差は {amount(copy.made)} で、学習に使っ"
           f"ていない{called}での差 {amount(copy.held)} の {copy.share:.2g} 倍"
           "です")
    if copy.share < COPIED_SHARE:
        again = f"学習に使う{called}を増やして、学習し直してください。" if (
            lengthened
        ) else (f"学習に使う{called}を増やすか、「学習を起動」の画面で「エポッ"
                "ク数」を減らして、学習し直してください。エポック数を減らすと、"
                f"作る{called}は粗くなりやすいので、「見本」で見比べてくださ"
                "い。")
        text = (f"「{name}」には、学習した{called}とほとんど同じ{called}が多く"
                f"混じっています。{gap}。新しい{called}を作りたいなら、{again}")
    elif copy.share > APART_TIMES:
        text = (f"「{name}」は、どの学習の{called}とも離れているので、写しかど"
                f"うかは分かりません。{gap}。崩れていないかを「見本」で見て、"
                f"値の範囲が学習の{called}と同じかを確認してください。")
    else:
        text = (f"「{name}」と{gap}。学習した{called}の写しが多いモデルでは、"
                f"{COPIED_SHARE} 倍より小さくなります。")

    return text


def nexts_of(
    found: Found, lost: bool, worse: bool, rival: Rival, moving: bool,
    longer: str
) -> list[str]:
    """
    次にすることの文を並べる関数

    Parameters
    ----------
    found: Found
        結論にすること
    lost: bool
        数にならなかった値があるか
    worse: bool
        注意する悪い値があるか
    rival: Rival
        比べる相手
    moving: bool
        動いている途中で終わったので, 学習を長くすることをもう勧めたか
    longer: str
        既知の値に届いていないときに, 学習を長くすることを勧める文 (勧めなけ
        れば空)

    Returns
    ----------
    texts: list[str]
        文 (することが無ければ空)
    """
    broken = found.checked.broken
    if lost:
        texts = ["式を確認してください。" if rival.searched else
                 "学習率を下げるか、式を確認してください。"]
    elif found.still:
        texts = [STILL_NEXT]
    elif broken and rival.learned and not found.aimless:
        texts = HELD_NEXTS
    elif broken and found.balanced:
        texts = ["学習の回数を増やして、学習し直してください。", BALANCED_NEXT]
    elif broken and rival.learned:
        texts = ["学習の回数を増やすか、その条件の重みを大きくして、学習し直し"
                 "てください。"]
    elif broken:
        # 値を直接求める課題では, 重みを大きくすると, 条件の境目から動けずに悪
        # い値で止まることがあるので勧めない
        again = "試す回数を増やして探し直してください。" if (
            rival.searched
        ) else "学習の回数を増やして学習し直してください。"
        check = "条件どうしが同時に守れるかも" if len(broken) > 1 else (
            "条件を守れる値があるかも"
        )
        texts = [again, f"{check}確認してください。"]
    elif worse:
        again = "試す回数を増やして、探し直すこともできます。" if (
            rival.searched
        ) else "学習の回数や学習率を変えて、学習し直すこともできます。"
        texts = [USABLE_NEXT] if moving else [USABLE_NEXT, again]
    elif OVER in found.names:
        texts = [OVER_NEXT]
    elif found.unfair:
        texts = [UNFAIR_NEXT]
    elif rival.searched and set(found.names) == {SAME}:
        texts = [SEARCHED_NEXT]
    else:
        texts = [*([TRADE_NEXT] if found.traded else []),
                 *([longer] if longer else [])]
    if found.placed and not lost and (found.still or broken or worse):
        texts = [*texts, CYCLES_NEXT]

    return texts


def range_texts(
    table: Any, lines: list[Line], found: Found, rival: Rival
) -> list[str]:
    """
    求めた値が範囲の端で止まったことと, 範囲を広げられることの文を並べる関数

    端にあるのが正しい課題も多いので, 間違いとは言わない. 条件を守って全ての既
    知の値に届いたときと, 学習で何も動かなかったときは, 範囲を広げても良くなら
    ないので伝えない. 既知の最良の値を超えたときは, 範囲が狭くて値が途中で止ま
    った (0.125 まで下がるはずの所が 0.1 で止まった, など) こともあるので伝える

    Parameters
    ----------
    table: Any
        端にある値を数えた表 (端で止まった値が無ければ None)
    lines: list[Line]
        比べた値と, 向きを書いていない値
    found: Found
        結論にすること
    rival: Rival
        比べる相手

    Returns
    ----------
    texts: list[str]
        文 (伝えることが無ければ空)
    """
    if table is None or found.still or is_reached(lines, found):
        return []
    texts = [end_text(row) for row in table.rows[:MAX_SHOWN]]
    rest = len(table.rows) - MAX_SHOWN
    if rest > 0:
        texts.append(f"ほかに {rest} つの求める値も、範囲の端にあります。")
    again = "探し直して" if rival.searched else "学習し直して"
    texts.append("範囲の外にもっと良い値があるかもしれないときは、範囲を広げて"
                 f"{again}ください。")

    return texts


def is_reached(lines: list[Line], found: Found) -> bool:
    """
    条件を守って, 全ての既知の値に届いたかを返す関数

    Parameters
    ----------
    lines: list[Line]
        比べた値と, 向きを書いていない値
    found: Found
        結論にすること

    Returns
    ----------
    reached: bool
        届いていれば True (既知の値が無ければ False)
    """
    known = {line.kind for line in lines if line.known}
    reached = not found.checked.broken and bool(known) and (
        known <= {REACHED, MATCHED}
    )

    return reached


def start_texts(
    table: Any, lines: list[Line], found: Found
) -> list[str]:
    """
    始めの値によって答えが割れたかと, 試す数の増やし方の文を並べる関数

    1 通りだけの答えからは, 割れるかが分からないので, 試し方だけを伝える. 既知
    の値に届いたときと, 学習で何も動かなかったときは, 増やしても良くならないの
    で勧めない

    Parameters
    ----------
    table: Any
        始めの値を何通り試したかの表 (何通りも試せない課題では None)
    lines: list[Line]
        比べた値と, 向きを書いていない値
    found: Found
        結論にすること

    Returns
    ----------
    texts: list[str]
        文 (伝えることが無ければ空)
    """
    if table is None or found.still:
        return []
    row, reached = table.rows[0], is_reached(lines, found)
    count, rest = row["count"], row["same"] - 1
    if count == 1:
        texts = [] if reached else [
            "始めの値は 1 通りだけ試しました。始め方で答えが変わる課題なら、「"
            f"{row['name']}: 求める …, {starts_example()}」と書き足すと、"
            f"{USUAL_STARTS} 通りの中から最も良い答えを残します。"
        ]
        return texts
    if found.checked.broken:
        texts = [f"始めの値を {count:,} 通り試しましたが、条件を守れた答えはあ"
                 "りません。"]
        return texts
    lost, left = row["lost"], count - row["lost"]
    texts = [(
        f"始めの値を {count:,} 通り試しました。{lost:,} 通りは式の値を計算できな"
        f"かったので、残りの {left:,} 通りの中で最も良い答えです。" if lost else
        f"始めの値を {count:,} 通り試した中で、最も良い答えです。"
    ) + (
        f"ほかに {rest:,} 通りが、ほぼ同じ良さの答えに着きました。" if rest
        else "同じ良さの答えに着いたものは、ほかにありません。"
    )]
    # 比べる相手より悪ければ, 同じ答えに何度着いていても, もっと良い答えがある.
    # 計算できたものが 1 通りだけなら, 答えが割れるかは分からない
    more, same = more_starts(count), row["same"]
    split = same <= FEW_SAME and (same < left or left < count and left == 1)
    wanting = not reached and (split or WORSE in found.names)
    if wanting and count < more:
        texts.append(
            "まだ試していない始めの値から、もっと良い答えが見つかるかもしれませ"
            f"ん。求める値の行の「{starts_example(count)}」を「"
            f"{starts_example(more)}」に増やして確かめてください。"
            + ("求める値の範囲を、式を計算できる値に絞ると、除かれる数が減りま"
               "す。" if lost else "")
        )
    # 1 度増やしても割れたままなら, 谷が多すぎて, 始めの値では足りない
    if wanting and count > USUAL_STARTS and row["triable"]:
        texts.append(
            f"谷がとても多い課題では、「{starts_example(count)}」の代わりに「試"
            "しながら探す」と書くと、もっと良い答えが見つかることがあります。"
        )

    return texts


def try_texts(table: Any, lines: list[Line], found: Found) -> list[str]:
    """
    連続の値を試しながら探した答えに, 試す回数の増やし方の文を並べる関数

    条件を守れないときと, 比べる相手と同じ値か悪い値のときは, 増やすことを別に勧
    める. 既知の値に届いたときは, 増やしても良くならない

    Parameters
    ----------
    table: Any
        試した回数の表 (勾配を使わずに探した課題でなければ None)
    lines: list[Line]
        比べた値と, 向きを書いていない値
    found: Found
        結論にすること

    Returns
    ----------
    texts: list[str]
        文 (伝えることが無ければ空)
    """
    row = next(iter(getattr(table, "rows", [])), {})
    count = finite_of(row, "tried")
    if row.get("method") != CONTINUOUS_METHOD or count is None or (
        found.checked.broken or is_reached(lines, found)
        or {SAME, WORSE} & set(found.names)
    ):
        return []
    more = more_tries(int(count))
    texts = [f"{int(count):,} 回試した中で、最も良い答えです。" + (
        "もっと良い答えが残っていることがあるので、求める値の行に「"
        f"{tries_example(more)}」と書いて回数を増やし、値が良くなるかを確かめて"
        "ください。" if more > count else ""
    )]

    return texts


def end_text(row: dict[str, Any]) -> str:
    """
    1 つの求める値が, 範囲のどちらの端にいくつあるかの文を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        端にある値を数えた表の行

    Returns
    ----------
    text: str
        文
    """
    ends = [
        (f"{side}の端 ({amount(row[key])})", row[f"at_{key}"])
        for side, key in (("下", "low"), ("上", "high")) if row[f"at_{key}"]
    ]
    count, (place, number) = row["count"], ends[0]
    start = f"求めた「{row['name']}」"
    if len(ends) > 1:
        text = (f"{start}の {count:,} 個のうち、{number:,} 個が書いた範囲の"
                f"{place}、{ends[1][1]:,} 個が{ends[1][0]} にあります。")
    elif count == 1:
        text = f"{start}は、書いた範囲の{place} にあります。"
    elif number == count:
        text = (f"{start}の {count:,} 個は全て、書いた範囲の{place} にありま"
                "す。")
    else:
        text = (f"{start}の {count:,} 個のうち {number:,} 個が、書いた範囲の"
                f"{place} にあります。")

    return text


def numbers_of(lines: list[Line], rival: Rival) -> list[str]:
    """
    値の数の文を並べる関数

    Parameters
    ----------
    lines: list[Line]
        比べた値と, 向きを書いていない値
    rival: Rival
        比べる相手

    Returns
    ----------
    texts: list[str]
        比べる相手の説明と, 数を並べた文 (数が無ければ空)
    """
    shown = "、".join(line.text for line in lines if line.kind != LOST)
    texts = [f"値は{shown} です。"] if shown else []
    if shown and rival.note:
        texts.insert(0, rival.note)

    return texts


def title_of(found: Found, lost: bool, worse: bool, rival: Rival) -> str:
    """
    結果の見出しを決める関数

    Parameters
    ----------
    found: Found
        結論にすること
    lost: bool
        数にならなかった値があるか
    worse: bool
        注意する悪い値があるか
    rival: Rival
        比べる相手

    Returns
    ----------
    title: str
        見出し
    """
    names, broken = found.names, bool(found.checked.broken)
    met = {REACHED, MATCHED} & set(names)
    if lost:
        title = LOST_TITLE
    elif worse and broken:
        title = f"{rival.name}より悪い値と、守れていない条件があります"
    elif worse:
        title = f"{rival.name}より悪い値があります"
    elif broken:
        title = "守れていない条件があります"
    elif OVER in names:
        title = "既知の最良の値を超えました"
    elif found.short and met:
        title = ("既知の値とは違う値があります" if APART in names else
                 "既知の最良の値に届いていない値があります")
    elif REACHED in names:
        title = "既知の最良の値に届きました"
    elif MATCHED in names:
        title = "既知の値に届きました"
    elif found.traded:
        title = f"{rival.name}より良い値と悪い値があります"
    elif found.short and BETTER in names:
        title = f"{rival.name}より良い値ですが、" + (
            "既知の値とは違います" if APART in names else
            "既知の最良の値には届いていません"
        )
    elif BETTER in names:
        title = f"{rival.name}より良い値になりました"
    elif SAME in names:
        title = f"{rival.name}とほぼ同じ値です"
    elif ALONE in names:
        title = f"{rival.name}とは比べていません"
    elif found.unfair:
        title = f"{rival.name}では守れなかった条件を守れています"
    else:
        title = HELD_TITLE

    return title


def names_of(breaches: list[Breach]) -> str:
    """
    条件の名前をかぎ括弧で並べる関数

    Parameters
    ----------
    breaches: list[Breach]
        条件を破った量

    Returns
    ----------
    text: str
        並べた名前
    """
    text = listed([breach.name for breach in breaches])

    return text


def listed(names: list[str]) -> str:
    """
    名前をかぎ括弧で並べる関数

    Parameters
    ----------
    names: list[str]
        名前

    Returns
    ----------
    text: str
        上限の数までの名前と, 超えたときは全体の数
    """
    text = "".join(f"「{name}」" for name in names[:MAX_SHOWN])
    if len(names) > MAX_SHOWN:
        text += f"など {len(names):,} {'つ' if len(names) < 10 else '個'}"

    return text


def amount(value: float) -> str:
    """
    値を文に出す形にする関数

    Parameters
    ----------
    value: float
        有限の数

    Returns
    ----------
    text: str
        1,000 以上は桁区切りで小数 1 桁まで, 他は有効数字 4 桁
    """
    if 1000 <= abs(value) < 1e15:
        text = f"{value:,.1f}".removesuffix(".0")
    else:
        text = f"{value or 0.0:.4g}"

    return text
