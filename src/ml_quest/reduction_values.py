"""
帰着の 6 項目を問題の設定に入れ, 後の段階に渡す値を決める

値は, 問いの答えと同じ場所に 1 つだけ置く (2 か所に書くと食い違うため). 何の
問題かから決まる値と, まだ答えの無い作り方などは, 6 項目を入れるときにその
場所へ書く. 列の名前のように決められない値だけを, 問いで答える
"""

import copy
from typing import Any, Optional

from ml_quest.array_times import TIMES_WAY
from ml_quest.blocks import (
    BLOCK_KINDS, assumed_blocks, block_fault, block_of, groups_rows,
    uses_blocks
)
from ml_quest.compose_pair_drafts import PAIR_KIND
from ml_quest.compose_role import COMPOSE_KEYS
from ml_quest.drafted_kinds import (
    draft_fault, drafted_problem, fits_form, has_own_lines, is_made,
    keeps_apart, release_arrays, settle_draft
)
from ml_quest.known_kinds import (
    ARRAYS, BROADER_KINDS, DATA_FIRST, DATA_NAMES, DRAFTED_DATA, EXACT_KINDS,
    KIND_ANSWERS, KIND_DEFAULTS, KIND_INPUTS, KIND_MARKS, NAME_METRICS,
    WRITTEN_KINDS, known_kind, table_name, takes_other_data
)
from ml_quest.names import METHOD_NAMES
from ml_quest.parts import (
    REDUCTION_KEY, is_chained, part_key, part_problem, parts_of
)
from ml_quest.problem import (
    PART_DRAFTED, active_value, applies, choice_fits, language_words,
    pair_names, paired_places, spoken_columns, table_columns, tuned_kind,
    drafted_kind, fill_demonstrations, follows_demonstrations, get_value,
    input_kind_of, is_answered, place_draft, set_value
)
from ml_quest.questions import (
    ASKING, BASE_MODEL, BY_ID, COMPOSE, DEMONSTRATION_LOADER, INPUT_NAMES,
    METHODS, METRICS, OWN, PAIRED, PART, QUESTIONS, REFUSED, REPLY, STACKED,
    TEXT_COLUMN
)
from ml_quest.reduction import (
    WITHOUT_LEARNING, filled_reduction, problem_kinds, reduction_fault,
    reduction_gaps
)
from ml_quest.support import WRITTEN_FORMS

# 何の問題かを決める段の答えの場所と, 学習のコードを作れるかが決まるまでは
# 聞かない問い
KIND_KEYS = tuple(f"{PART}.{key}" for key in KIND_ANSWERS["分類"])
LATER_KEYS = (*KIND_KEYS, f"{PART}.unit", f"{PART}.target.source",
              f"{PART}.method", f"{PART}.evaluation.metric")

# 6 項目の文と同じことを聞いている問い. 6 項目を書いた問題では, 答えなくて
# よい (STILL_ASKED を除く)
WORD_KEYS = {
    "solved": ("issue.owner", "issue.pain", "issue.current",
               "issue.kpi.name", "issue.kpi.better"),
    "problems": ("decomposition", "ml.use", "ml.reason", f"{PART}.keeps",
                 f"{PART}.what"),
    "data": ("data.source", "information.columns"),
    "use": ("action.what", "action.who", "action.when",
            f"{PART}.policy.approver"),
    "check": (f"{PART}.baseline", "verification.success"),
}

# WORD_KEYS のうち, 6 項目を書いても要るもの (データを入れると決まる)
STILL_ASKED = ("data.source", "information.columns")

# 使う人に選んでもらわずに, 仮に決めたこととして見せる値の場所と, どの項目の
# ことか
ASSUMED_KEYS = {
    f"{PART}.method": "problems", f"{PART}.target.source": "data",
    STACKED: "data",
    f"{PART}.anomaly.score": "problems", "action.decision.type": "use",
    f"{PART}.evaluation.metric": "check",
    f"{PART}.group.stability": "check",
}

# 何の問題かで決まっていないときに, 仮に入れる作り方
USUAL_METHOD = {"method": "scratch"}

# 表の行をグループに分ける問題で, 答えが無いときに入れる段の答え. 安定性は, 行が替
# わっても同じグループになるかを見る方にする
GROUP_DEFAULTS = {"unit": "row", "target.source": "none",
                  "group.stability": "sample",
                  "evaluation.metric": "silhouette", **USUAL_METHOD}

# 表の行のグループの安定性の測り方を仮に決めたときの文
STABILITY_TEXTS = {
    "seed": "グループの安定性は、初めの置き方を変えて分け直し、同じグループになるかで測る",
    "sample": "グループの安定性は、行の 8 割を引き直して分け直し、同じグループになるか"
              "で測る",
}

# 異常の見分け方と, 異常の正解が無いことを仮に決めたときの文
SCORE_TEXTS = {
    "autoencoder": "正常な行の特徴を学び、そこから外れた行を異常とみなす",
    "distance": "正常な行の中心から遠い行を異常とみなす",
}

# 何の問題かと, 仮に決めた正解の出どころの組の文
SOURCE_TEXTS = {
    ("異常検知", "none"): "どの行が異常かの記録は無いものとして学習する",
    ("領域分割", "files"): "入力のファイルごとに、正解のファイルがある",
    ("点群の生成", "files"): "入力のファイルごとに、正解のファイルがある",
    ("推薦", "feedback"): "見せたものへの反応の記録から学習する",
    ("強化学習", "feedback"): "行動した結果の報酬から学習する",
}

# 決まった書き方の文として書き出す問題から, 書き方の文と, 学習の結果からは分からないこ
# との文 (キーはどの項目のことか)
WRITTEN_TEXTS = {
    name: {"problems": f"{form}、決まった書き方の文として書き出す",
           "check": f"{checks}は、出てきた文で別に確認する"}
    for name, (form, checks) in (
        (name, WRITTEN_FORMS[shape]) for name, shape in WRITTEN_KINDS.items())
}

# 正解の種類から, 何の問題かの名前
TARGET_PROBLEMS = {
    "mask": "領域分割", "boxes": "物体検出",
    "point_labels": "点群のセグメンテーション", "point_cloud": "点群の生成",
    "position": "キーポイント検出", "text": "文の生成",
    "structured": "構造を持つ出力の生成", "image": "画像の生成",
    "table": "合成データの生成", "anomaly": "異常検知",
    "demand": "需要予測", "action": "動作の予測",
    "segments": "音声の区間検出", "audio": "音声の変換",
    "array": "数値の配列の予測",
}

# 正解の種類を聞かない役割から, 何の問題かの名前
ROLE_PROBLEMS = {"rank": "推薦", "group": "クラスタリング",
                 "act": "動作の予測"}

# 名前を決められない問題の呼び方
OTHER_PROBLEM = "そのほかの問題"

# 学習に使わない列の, 名前を並べる数の上限
MAX_LEFT = 5


def with_reduction(problem: dict, value: dict) -> dict:
    """
    6 項目を入れた問題の設定を返す関数

    何の問題かから決まる値と, まだ答えの無い値も入れる (settle_values,
    settle_groups). 何の問題かと食い違う前の答えは, 新しく書いた方に合わせる

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    value: dict
        6 項目. 書いていない項目は省いてよい. 全て空なら 6 項目を消す

        - solved: text と conditions (守る条件 text と fixed の並び)
        - problems: kind (何の問題かの名前) と text の, 解く順の並び
        - data, use, check: text
        - assumed: text と, どの項目のことか (item) の並び. アプリが値から
          作る文 (key を持つものと, made_texts にあるもの) は保存しない

    Returns
    ----------
    written: dict
        6 項目を入れた問題の設定

    Raises
    ----------
    ValueError
        6 項目の形が違う場合
    """
    fault = reduction_fault(value)
    if fault:
        raise ValueError(fault)

    # 全て空なら場所ごと消去
    written = copy.deepcopy(problem)
    written.pop(REDUCTION_KEY, None)
    filled = filled_reduction(value)
    if filled.get("problems") and groups_rows(problem) and any(
        block_of(kind) != "split_clusters" for kind in problem_kinds(filled)
    ):
        release_groups(written)
    old = problem.get(REDUCTION_KEY)
    settle_values(written, problem_kinds(filled), problem_kinds(
        filled_reduction(old)) if old and not reduction_fault(old) else [])

    # アプリが値から作る文は, 読むときに作り直すので除外 (前の値の文を残すと,
    # 今の値の文と食い違って並ぶ)
    made = made_texts() | {
        entry["text"] for entry in (*tuned_entries(problem),
                                    *paired_entries(problem))}
    filled["assumed"] = [entry for entry in filled.get("assumed", [])
                         if "key" not in entry and entry["text"] not in made]
    filled = filled_reduction(filled)
    if filled:
        written[REDUCTION_KEY] = filled
    settle_groups(written, True)

    return written


def reduction_of(problem: dict) -> Optional[dict]:
    """
    問題の設定から 6 項目を読む関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    reduction: Optional[dict]
        中身のある項目だけの 6 項目 (まだ 1 つも書いていなければ None). 仮に
        決めたことには, 今の値から作った文 (assumed_entries) を足す (値が別の
        問題のものなら足さない)

    Raises
    ----------
    ValueError
        手で書いた 6 項目の形が違う場合 (黙って捨てると, 次の保存で消える
        ため)
    """
    value = problem.get(REDUCTION_KEY)
    if value is None:
        return None
    fault = reduction_fault(value)
    if fault:
        raise ValueError(fault)
    filled = filled_reduction(value)
    if not filled:
        return None
    if uses_blocks(problem) or is_same_problem(problem,
                                               problem_kinds(filled)):
        filled["assumed"] = [*filled.get("assumed", []),
                             *assumed_entries(problem)]
    reduction = filled_reduction(filled)

    return reduction


def settle_values(problem: dict, kinds: list[str], old: list[str]) -> None:
    """
    何の問題かから決まる値と, まだ答えの無い値を, 問題の設定に入れる関数

    名前を読める問題で, 今の答えが違う問題を指しているときだけ, 段の答えを
    直す. 名前を読めないときは何も消さない (言い方が違うだけのことがあり, 消す
    と元に戻せないため. 食い違いは open_gaps が伝える). 段が 2 つ以上の問題と,
    使う人が自分で組み立てる段にも触らない

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    kinds: list[str]
        何の問題かの名前の並び
    old: list[str]
        前に書いた, 何の問題かの名前の並び

    Returns
    ----------
    None
    """
    # 機械学習を使うか
    if not kinds:
        return
    set_value(problem, "ml.use", kinds != [WITHOUT_LEARNING])
    known = known_kind(kinds[0]) if len(kinds) == 1 else None
    if known is None or is_chained(problem):
        return
    past, before = copy.deepcopy(problem), answered_kind(problem)
    named = known_kind(old[0]) if len(old) == 1 else None
    # 前の問題が, 前に書いた名前から決まったものか. 間に読めない名前を書いても,
    # その前の名前から入れた答えが残っている
    placed = named == before or bool(old) and named is None or (
        is_made(problem))
    if is_free(problem, known):
        return
    release_arrays(problem)

    # 違う問題を指す段の答え
    output = get_value(problem, f"{PART}.output")
    if before != known and (
        # 実演をまねる課題は回帰とも言えるので, 名前を書き直したときだけ替える
        BROADER_KINDS.get(before or "") != known or named == before
    ):
        # 前の問題で仮に入れる値と同じ答えは入れ直し (使う人が選んだものか, 仮に入
        # れたものかは見分けられない). 正解の種類が替われば, 前の正解の列は使わない
        usual = {**USUAL_METHOD, **KIND_DEFAULTS[before]} if (
            before in KIND_DEFAULTS) else {}
        for key, value in usual.items():
            if get_value(problem, f"{PART}.{key}") == value:
                set_value(problem, f"{PART}.{key}", None)
        if get_value(problem, f"{PART}.target.kind") not in (
            None, KIND_ANSWERS[known]["target.kind"]
        ):
            set_value(problem, f"{PART}.target.column", None)
            set_value(problem, f"{PART}.target.extra", None)
        for key, value in KIND_ANSWERS[known].items():
            set_value(problem, f"{PART}.{key}", value)
        # 形の答えを後から変えても, 名前から入れた答えは消去
        made = get_value(past, f"{PART}.{PART_DRAFTED}")
        settle_marks(problem, made if is_made(past) else
                     before if placed else None, known)
        # 実演の記録を先に入れてあれば, 行動の列などを入れる
        fill_demonstrations(problem)
        set_value(problem, f"{PART}.type", None)
        drop_unfit(problem, f"{PART}.evaluation.metric", METRICS)
    elif is_answered(output) and (output == "class") != (known == "分類"):
        # 種類だけを答え直して, 前の問題の出力の形が残った場合 (位置や分布を
        # 出す回帰は食い違いでないので直さない)
        set_value(problem, f"{PART}.output", KIND_ANSWERS[known]["output"])
        drop_unfit(problem, f"{PART}.evaluation.metric", METRICS)

    # 同じ問題でも名前で指標が替わるときは, 前の名前で仮に入れた指標を入れ直し
    metric = f"{PART}.evaluation.metric"
    first, now = (NAME_METRICS.get(
        table_name(name) or "", KIND_DEFAULTS[known].get("evaluation.metric")
    ) for name in ([*old, ""][0], kinds[0]))
    if not is_answered(get_value(problem, metric)) or (
        KIND_ANSWERS.get(before or "") == KIND_ANSWERS[known]
        and old and first != now
        and get_value(problem, metric) == first
    ):
        set_value(problem, metric, now)

    # まだ答えの無い値
    defaults = {
        f"{PART}.output": KIND_ANSWERS[known]["output"],
        **{f"{PART}.{key}": value for key, value in {
            **({} if known in DRAFTED_DATA else USUAL_METHOD),
            **KIND_DEFAULTS[known]}.items()},
        "action.decision.type": "none",
    }
    for key, value in defaults.items():
        if not is_answered(get_value(problem, key)):
            set_value(problem, key, value)
    settle_draft(problem, past, known)


def is_free(problem: dict, known: str) -> bool:
    """
    使う人が自分で組み立てる段なので, 何の問題かを書いても触らないかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    known: str
        書いた問題

    Returns
    ----------
    free: bool
        触らないか. アプリが式を作った段と, 式がまだ無いか, 式の例が書いた問題にその
        まま合う段なら False
    """
    role = get_value(problem, f"{PART}.role")
    free = role == OWN or role == COMPOSE and (
        has_own_lines(problem) or not is_made(problem) and (
            known not in DRAFTED_DATA or drafted_kind(problem) is not None
            and not fits_form(problem, known)
        )
    )

    return free


def settle_marks(problem: dict, before: Optional[str], known: str) -> None:
    """
    段の答えが同じ問題を見分ける答えを, 書き直した問題に合わせる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    before: Optional[str]
        名前を書き直す前の問題 (前の問題が名前から決まっていなければ None. 使う人が
        答えたものなので消さない)
    known: str
        書いた問題

    Returns
    ----------
    None
    """
    # 複数選ぶ答えは, 使う人が選んだほかの値を残して, 要る値だけを出し入れ
    for kind, needed in ((before, False), (known, True)):
        if kind is None or needed and (
            fits_form(problem, kind) if kind in DRAFTED_DATA
            else is_marked(problem, kind)
        ):
            continue
        for key, mark in KIND_MARKS.get(kind, {}).items():
            place = f"{PART}.{key}"
            if not needed and key in KIND_ANSWERS[known]:
                # 書き直した問題の答えが, もう入っている
                continue
            if needed and kind in DRAFTED_DATA:
                # ほかの形の答えが残ると, 合う式が決まらない
                value = mark
            elif isinstance(mark, list):
                # 決まった書き方は 1 つだけ (2 つあると, 書いた名前の問題と決まらない)
                others = [*mark, *(WRITTEN_KINDS.values() if needed
                                   and kind in WRITTEN_KINDS else ())]
                chosen = [value for value in get_value(problem, place) or []
                          if value not in others]
                value = [*chosen, *mark] if needed else chosen or None
            else:
                value = mark if needed else None
            set_value(problem, place, value)


def is_marked(problem: dict, kind: str) -> bool:
    """
    段の答えが同じ問題を見分ける答えが, 名前の指す問題に合うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kind: str
        問題の名前

    Returns
    ----------
    marked: bool
        合うか (見分ける答えの無い問題は True)
    """
    if kind in WRITTEN_KINDS:
        # 文章などのほかの形も選んでいてよい. 決まった書き方が 2 つあれば先に選んだ方
        shapes = active_value(problem, f"{PART}.shapes") or []
        written = [shape for shape in shapes
                   if shape in WRITTEN_KINDS.values()]
        marked = written[:1] == [WRITTEN_KINDS[kind]]
        return marked
    marked = (
        drafted_problem(problem) == kind if kind in DRAFTED_DATA else
        follows_demonstrations(problem) if kind == "模倣学習" else all(
            active_value(problem, f"{PART}.{key}") == value
            for key, value in KIND_MARKS.get(kind, {}).items())
    )

    return marked


def settle_groups(problem: dict, rewritten: bool) -> None:
    """
    表の行をグループに分ける問題の, 役割と出力の形と, まだ答えの無い値を入れる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    rewritten: bool
        6 項目を書いたところか. 書いた後に答えた役割は変えない (食い違いは確認が伝
        える)

    Returns
    ----------
    None
    """
    # 表かどうかが決まるのはデータを入れた後なので, attach_data も呼ぶ
    role = get_value(problem, f"{PART}.role")
    if not groups_rows(problem) or is_chained(problem) or (
        role == OWN or role == COMPOSE and (
            not rewritten or not is_made(problem) or has_own_lines(problem))
        or role != "group" and is_answered(role) and not rewritten
    ):
        return
    if role != "group":
        leave_problem(problem)
        set_value(problem, f"{PART}.role", "group")
        set_value(problem, f"{PART}.output", "cluster")
        drop_unfit(problem, f"{PART}.method", METHODS)
    for key, value in GROUP_DEFAULTS.items():
        if not is_answered(get_value(problem, f"{PART}.{key}")):
            set_value(problem, f"{PART}.{key}", value)


def leave_problem(problem: dict) -> None:
    """
    表の行をグループに分ける問題に書き直すときに, 前の問題のための答えを消す関数

    残すと, 正解の無い問題なのに, 正解の使い方や出すものの形を確認が挙げる

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    # 前の問題を見分ける答え. 複数選ぶ答えは, ほかの値を残す
    past = copy.deepcopy(problem)
    before = get_value(problem, f"{PART}.{PART_DRAFTED}") if is_made(
        problem) else answered_kind(problem)
    release_arrays(problem)
    for key, mark in KIND_MARKS.get(before or "", {}).items():
        chosen = get_value(problem, f"{PART}.{key}")
        left = [value for value in chosen or [] if value not in mark] if (
            isinstance(mark, list)) else None
        set_value(problem, f"{PART}.{key}", left or None)
    for key in (*KIND_KEYS, f"{PART}.type", f"{PART}.{PART_DRAFTED}",
                f"{PART}.unit", f"{PART}.target.source",
                f"{PART}.evaluation.metric"):
        set_value(problem, key, None)

    # 前の問題のために入れた式
    place_draft(problem, past if drafted_kind(past) else None)


def release_groups(problem: dict) -> None:
    """
    表の行をグループに分ける問題をやめるときに, そのために入れた値を消す関数

    残すと, 次の問題の正解の出どころが「無い」のままになる

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    if get_value(problem, f"{PART}.role") != "group":
        return
    for key in ("role", "output"):
        set_value(problem, f"{PART}.{key}", None)
    for key, value in GROUP_DEFAULTS.items():
        if get_value(problem, f"{PART}.{key}") == value:
            set_value(problem, f"{PART}.{key}", None)


def settle_inputs(problem: dict) -> None:
    """
    データを読んだ後に, 数値の配列の予測を, 入力の種類の数に合う組み方にする関数

    使う人が後から選んだ役割と集め方は変えない

    Parameters
    ----------
    problem: dict
        データを読んだ後の問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    written = problem.get(REDUCTION_KEY)
    kinds = [] if not written or reduction_fault(written) else problem_kinds(
        filled_reduction(written))
    if [known_kind(kind) for kind in kinds] == [ARRAYS] and (
        answered_kind(problem) == ARRAYS and not is_chained(problem)
    ) and not keeps_apart(problem) and (
        is_made(problem) or not get_value(problem, f"{PART}.{PART_DRAFTED}")
    ):
        past = copy.deepcopy(problem)
        release_arrays(problem)
        settle_draft(problem, past, ARRAYS)


def drop_unfit(problem: dict, key: str, choices: list[dict]) -> None:
    """
    何の問題かを直した後で合わなくなった, 選択肢の答えを消す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書き換える)
    key: str
        答えの場所
    choices: list[dict]
        その問いの選択肢

    Returns
    ----------
    None
    """
    fits = any(item["value"] == get_value(problem, key)
               and choice_fits(problem, item) for item in choices)
    if not fits:
        set_value(problem, key, None)


def current_kinds(problem: dict) -> list[Optional[str]]:
    """
    今の答えが指す問題の名前を, 段の順に返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    kinds: list[Optional[str]]
        名前の並び. 役割に答えていない段は除き, 名前を決められない段は None
    """
    # 機械学習を使わない課題
    if get_value(problem, "ml.use") is False:
        return [WITHOUT_LEARNING]
    parts = [part_problem(problem, index)
             for index in range(len(parts_of(problem)))]
    kinds = [answered_kind(part) for part in parts
             if is_answered(get_value(part, f"{PART}.role"))]

    return kinds


def answered_kind(problem: dict) -> Optional[str]:
    """
    1 つの段の答えが指す問題の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 1 つで, 役割に答えたもの)

    Returns
    ----------
    kind: Optional[str]
        名前 (合うテンプレートが無いと答えた段, 式で組み立てる段, 名前を
        決めるには答えが足りない段は None)
    """
    # 段の答えがそろえば, 名前を読める問題. 出力の形は同じ問題でも替わる (時系
    # 列予測で分布を出すなど) ので, 見分けには使わない
    answers = {key[len(PART) + 1:]: active_value(problem, key)
               for key in KIND_KEYS}
    answers["output"] = None
    fitting = [name for name, fixed in KIND_ANSWERS.items()
               if {**fixed, "output": None} == answers
               and is_marked(problem, name)]
    # 段の答えが同じ問題では, 見分ける答えのそろった方
    kind = next((name for name in fitting if name in KIND_MARKS),
                fitting[0] if fitting else None)
    role = answers["role"]
    if role == COMPOSE:
        # アプリが式を作った段だけは, 何の問題かが分かる
        kind = drafted_problem(problem)
    if kind is not None or role in (COMPOSE, OWN):
        return kind

    # 効果を見積もる役割は, 誰が行動を決めるかと何を変えたかで名前が替わる
    if role == "effect":
        kind = ("強化学習" if active_value(problem, f"{PART}.autonomous")
                else "価格の最適化"
                if active_value(problem, f"{PART}.varied") == "price"
                else "効果の見積もり")
    else:
        kind = ROLE_PROBLEMS.get(str(role)) or TARGET_PROBLEMS.get(
            str(answers["target.kind"]))

    return kind


def is_same_problem(problem: dict, kinds: list[str]) -> bool:
    """
    今の段の答えが, 書いた名前の問題を指しているかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    same: bool
        段の数と名前が合うか. 「曲のクラスタリング」のように前に言葉が付いて
        もよいが, 名前を読める問題では決まった言い方だけを読む. 名前を決めら
        れない段はどの問題とも合うとみなす
    """
    current = current_kinds(problem)
    if WITHOUT_LEARNING in kinds:
        same = current == kinds
        return same
    if not kinds or not any(current):
        return True

    # 段ごとの名前
    same = len(current) == len(kinds) and all(
        now is None or BROADER_KINDS.get(now, "") == known_kind(kind) or (
            now == known_kind(kind) if known_kind(kind) or now in EXACT_KINDS
            else names_same(kind, now) or (
                # 「説明文の生成」は, 図面などのより広い言い方に言葉を足した名前
                now in WRITTEN_KINDS and names_same(kind, BROADER_KINDS[now])
            ) or (
                now == ROLE_PROBLEMS["group"]
                and block_of(kind) == "split_clusters"))
        for now, kind in zip(current, kinds)
    )

    return same


def names_same(kind: str, now: str) -> bool:
    """
    書いた名前が, 今の答えの指す問題の名前に言葉を足しただけかを返す関数

    Parameters
    ----------
    kind: str
        書いた名前
    now: str
        今の答えの指す問題の名前

    Returns
    ----------
    same: bool
        同じ問題か. 時刻の順の行を 1 行ずつ見る表の問題も「時系列の異常検知」と呼ぶ
        ので, 既に答えた問題ではその名前を認める
    """
    same = kind.endswith(now) and not takes_other_data(kind, now, ("時系列",))

    return same


def assumed_entries(problem: dict) -> list[dict]:
    """
    使う人に選んでもらっていない値を, 仮に決めたことの文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    entries: list[dict]
        text, item, key の並び (答えの無い値は除く. 段に分けた問題は最後の
        段の値で, key もその段の場所. 学習のコードをまだ作れない問題では空)
    """
    if uses_blocks(problem):
        entries = assumed_blocks(problem)
        return entries
    if not current_kinds(problem):
        return []
    last = part_problem(problem, len(parts_of(problem)) - 1) if is_chained(
        problem) else problem
    entries = []
    for key, item in ASSUMED_KEYS.items():
        if key == "action.decision.type" and not applies(
            last, BY_ID["action.decision"]
        ):
            # 行動を決めない問題 (画像の変換など) では, 損得の話をしない
            continue
        value = active_value(last, key)
        text = (SOURCE_TEXTS.get((answered_kind(last) or "", str(value)))
                if key == f"{PART}.target.source" else
                assumed_text(key, value))
        if text:
            entries.append({"text": text, "item": item, "key": key})
    written = WRITTEN_TEXTS.get(answered_kind(last) or "", {})
    entries += [{"text": text, "item": item, "key": f"{PART}.shapes"}
                for item, text in written.items()]
    entries += tuned_entries(last) + paired_entries(last)
    if is_chained(problem):
        count = len(parts_of(problem))
        entries = [{**entry, "key": part_key(count - 1, entry["key"])}
                   for entry in entries]

    return entries


def paired_entries(problem: dict) -> list[dict]:
    """
    組にしたファイルから学ぶ課題の, 入力と求めるものを文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    entries: list[dict]
        assumed_entries と同じ形の並び (ほかの課題か, 入力がまだ決まらないか, 使う人が
        式を書き直していれば空)
    """
    if is_chained(problem) or drafted_kind(problem) != PAIR_KIND:
        return []
    pairs = pair_names(problem)
    if pairs is None:
        return []
    labels = {name: label for label, name in paired_places(problem).items()}
    given, goals = ("".join(f"「{labels[name]}」" for name in names)
                    for names in (pairs.inputs, pairs.goals))
    if pairs.kind == "image":
        text = f"{given}の画像から、{goals}の画像を求めるように学習する"
    else:
        text = f"{given}の音から、{goals}の音を取り出すように学習する"
    entries = [{"text": text, "item": "data", "key": PAIRED}]
    if pairs.kind == "image" and pairs.near:
        entries.append({
            "text": f"「{labels[pairs.inputs[0]]}」との差分だけを学習する (残差学習)",
            "item": "problems", "key": PAIRED})

    return entries


def tuned_entries(problem: dict) -> list[dict]:
    """
    言語モデルを調整する課題の, 列の使い方と元のモデルを文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    entries: list[dict]
        assumed_entries と同じ形の並び (ほかの課題か, 式に入れる列がまだ決まらなけれ
        ば空)
    """
    kind, words = tuned_kind(problem), None if is_chained(
        problem) else language_words(problem)
    if kind is None or words is None:
        return []
    reply, refused, asking = (active_value(problem, key)
                              for key in (REPLY, REFUSED, ASKING))
    spoken = reply in spoken_columns(problem)
    asked = f"{'、'.join(asking)} に続けて、" if asking else ""
    used = f"{reply} の会話のうち assistant の発言" if spoken else str(reply)
    text = {
        "answers": f"{asked}{used}を書けるように学習する",
        "preference": f"{'、'.join(asking or [])}{' の後に、' * bool(asking)}"
        f"{refused} より {reply} が出やすくなるように学習する",
        "distill": f"{asked}{used}を書くときの確率を、教師のモデルに近づける",
        "texts": f"{reply} の文の続きを書けるように学習する",
    }[kind].replace(f"{reply}を", f"{reply} を")
    left = [column for column in table_columns(problem)
            if column not in (reply, refused, *(asking or []))]
    shown = "、".join(left[:MAX_LEFT]) + (
        f" など {len(left)} 列" if len(left) > MAX_LEFT else " ")
    teacher = f"教師のモデルは {words.teacher}。" if kind == "distill" else ""
    entries = [
        {"text": text, "item": "data", "key": REPLY},
        *([{"text": f"{shown}は学習に使わない", "item": "data", "key": ASKING}]
          if left else []),
        {"text": f"{teacher}{words.base} を元に、足した小さな重みだけを学習する "
                 "(LoRA)", "item": "problems", "key": BASE_MODEL},
    ]

    return entries


def assumed_text(key: str, value: Any) -> Optional[str]:
    """
    仮に決めた値を画面の文にする関数

    Parameters
    ----------
    key: str
        値の場所 (ASSUMED_KEYS のどれか)
    value: Any
        値

    Returns
    ----------
    text: Optional[str]
        文 (値が無いか, 使う人が書いた行動の損得なら None)
    """
    text = None
    if not isinstance(value, str):
        return text
    if key == f"{PART}.method" and value == "scratch":
        text = "公開されているモデルは使わず、一から学習する"
    elif key == f"{PART}.method" and value in METHOD_NAMES:
        text = f"公開されているモデルを元に学習する ({METHOD_NAMES[value]})"
    elif key == f"{PART}.anomaly.score" and value in SCORE_TEXTS:
        text = SCORE_TEXTS[value]
    elif key == "action.decision.type" and value == "none":
        text = "行動の損得は決めず、予測だけを出す"
    elif key == f"{PART}.evaluation.metric" and value != "other":
        text = f"最も良いモデルは {value} で選ぶ"
    elif key == f"{PART}.group.stability":
        text = STABILITY_TEXTS.get(value)
    elif key == STACKED and value == TIMES_WAY:
        text = "1 つのファイルに、1 回の計算の全ての時刻が並んでいるとみなす"

    return text


def made_texts() -> set[str]:
    """
    仮に決めた値からアプリが作る文を, 全ての値について返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    texts: set[str]
        assumed_text が返す文の全て
    """
    values = {
        f"{PART}.method": ("scratch", *METHOD_NAMES),
        "action.decision.type": ("none",),
        f"{PART}.anomaly.score": tuple(SCORE_TEXTS),
        f"{PART}.group.stability": tuple(STABILITY_TEXTS),
        f"{PART}.evaluation.metric": tuple(item["value"] for item in METRICS),
        STACKED: (TIMES_WAY,),
    }
    texts = {text for key, choices in values.items() for choice in choices
             if (text := assumed_text(key, choice))}
    texts |= {*SOURCE_TEXTS.values(), *(
        text for made in WRITTEN_TEXTS.values() for text in made.values())}

    return texts


def worded_keys(problem: dict) -> tuple[str, ...]:
    """
    6 項目を書いた問題で, 答えなくてよくなる問いの識別子を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    keys: tuple[str, ...]
        問いの識別子 (6 項目が無いか, 形が違って読めなければ空). 部品で組む問題は,
        データのほかの全て
    """
    # 空の項目は open_gaps が伝えるので, 問いの答えは求めない
    written = problem.get(REDUCTION_KEY)
    if not written or reduction_fault(written):
        return ()
    if uses_blocks(problem):
        keys = tuple(question["id"] for question in QUESTIONS
                     if question["id"] not in STILL_ASKED)
        return keys
    keys = tuple(key for names in WORD_KEYS.values() for key in names
                 if key not in STILL_ASKED)
    kinds = problem_kinds(filled_reduction(written))
    if kinds and not current_kinds(problem):
        keys = (*keys, *LATER_KEYS)
    elif len(kinds) == 1 and drafted_problem(problem):
        # 式はアプリが作る. 作れないときは, 足りないものを draft_fault が伝える.
        # 段が 2 つ以上なら伝えないので, 欄に答えてもらう
        keys = (*keys, *COMPOSE_KEYS.values())

    return keys


def open_gaps(problem: dict, missing: set[str]) -> list[dict]:
    """
    6 項目の空きのうち, 問いの答えでも決まっていないものを返す関数

    Parameters
    ----------
    problem: dict
        6 項目を読める問題の設定
    missing: set[str]
        答えが要るのに空の問いの識別子

    Returns
    ----------
    gaps: list[dict]
        reduction_gaps と同じ形. 書いた問題の学習のコードをまだ作れないか,
        答えが別の問題を指していれば, その文を足す. 部品で組む問題は, 問いに答えない
        ので, 全ての空きと部品がつながらない理由
    """
    if uses_blocks(problem):
        gaps = reduction_gaps(reduction_of(problem))
        fault = block_fault(problem)
        if fault:
            gaps.append({"item": "problems", "level": "error",
                         "message": fault})
        return gaps

    # 空の項目は, 同じことを聞く問いに答えていて, 空の問いが無ければ決まった
    # もの. 要る問いに全て答えた問題では, 聞かれていない項目も求めない (6 項目
    # を保存しただけで, 書き出せた問題が書き出せなくなるため)
    reduction = reduction_of(problem)
    settled = {
        item for item, keys in WORD_KEYS.items() if not missing or (
            not missing & set(keys)
            and any(is_answered(get_value(problem, key)) for key in keys))
    }
    gaps = [gap for gap in reduction_gaps(reduction)
            if gap["level"] != "error" or gap["item"] not in settled]

    message = mismatch_message(problem, problem_kinds(reduction))
    fault = None if message else data_fault(problem,
                                            problem_kinds(reduction))
    for item, text in (("problems", message), ("data", fault)):
        if text:
            gaps.append({"item": item, "level": "error", "message": text})
    alone = None if message else lone_coordinate(problem)
    if alone:
        gaps.append({"item": "data", "level": "warning", "message": alone})

    return gaps


def lone_coordinate(problem: dict) -> Optional[str]:
    """
    求める座標の列を 1 つしか選んでいないことを伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    message: Optional[str]
        文 (座標を求める問題でないか, 列をまだ選んでいないか, 2 つ以上選んでいれば
        None)
    """
    column = active_value(problem, f"{PART}.target.column")
    extra = active_value(problem, f"{PART}.target.extra")
    message = None
    if column and not extra and answered_kind(problem) == "キーポイント検出":
        title = BY_ID[f"{PART}.target.extra"]["title"]
        message = (f"求める座標は {column} だけです。ほかにも座標の列があれば、"
                   f"「{title}」で選んでください。")

    return message


def data_fault(problem: dict, kinds: list[str]) -> Optional[str]:
    """
    書いた問題の学習のコードが, 入れたデータの種類では作れないことを伝える文を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    message: Optional[str]
        文 (作れるか, 種類の分からないデータなら None)
    """
    known = known_kind(kinds[0]) if len(kinds) == 1 else None
    able = KIND_INPUTS.get(known or "", ())
    # 実演の記録は, カメラがあっても時刻ごとの行の表
    kind = "table" if get_value(
        problem, "data.loader") == DEMONSTRATION_LOADER else (
            input_kind_of(problem))
    names = DATA_NAMES.get(known or "", "か".join(
        INPUT_NAMES[name] for name in able))
    message = None
    drafted = None if is_chained(problem) else drafted_problem(problem)
    if known is not None and drafted == known or known == ARRAYS and (
        current_kinds(problem) == [known]
    ) and get_value(problem, "data.reading.sets"):
        message = draft_fault(problem, known, kinds[0])
        return message
    if is_chained(problem) or get_value(
            problem, f"{PART}.role") in (COMPOSE, OWN):
        # 使う人が自分で組み立てる段では, データの種類を限らない
        return message
    reading = get_value(problem, "data.reading")
    if applies(problem, BY_ID[TEXT_COLUMN]) and (
        not isinstance(reading, dict) or "kinds" in reading
        or get_value(problem, "data.text_columns")
    ):
        # 入力の文の列を選ぶと, 表の中の文のデータになる (文字の列が無い表だけは, 読
        # んだ記録に kinds が無い)
        return message
    if able and kind is not None and kind not in able:
        message = (f"「{kinds[0]}」の学習のコードは、{names}のデータからだけ作れます"
                   f"。入れたデータは{INPUT_NAMES[kind]}です。")
    elif known in DATA_FIRST and not get_value(problem, "data.loader"):
        message = (f"「{kinds[0]}」の学習のコードを作るには、{names}のデータを入れて"
                   "ください。")

    return message


def mismatch_message(problem: dict, kinds: list[str]) -> Optional[str]:
    """
    書いた問題の学習のコードを作れないか, 答えと食い違うことを伝える文を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    message: Optional[str]
        文 (伝えることが無ければ None)
    """
    written = " → ".join(kinds)
    current = current_kinds(problem)
    now = " → ".join(kind or OTHER_PROBLEM for kind in current)
    if kinds and not current and kinds != [WITHOUT_LEARNING]:
        message = lacking_message(kinds)
    elif is_same_problem(problem, kinds):
        message = None
    elif kinds == [WITHOUT_LEARNING]:
        message = (f"何の問題かは「{written}」ですが、前に機械学習を使うと答え"
                   "ています。どちらかに合わせてください。")
    elif current == [WITHOUT_LEARNING]:
        message = (f"何の問題かは「{written}」ですが、前に機械学習は使わないと"
                   "答えています。どちらかに合わせてください。")
    elif len(kinds) != len(current):
        message = (f"何の問題かは {len(kinds)} つ (「{written}」) ですが、前に"
                   f"答えた内容は {len(current)} つ (「{now}」) です。数を合わ"
                   "せてください。")
    elif all(known_kind(kind) or block_of(kind) for kind in kinds) or (
        not all(current)
    ):
        message = (f"何の問題かは「{written}」ですが、前に答えた内容は「{now}」"
                   "のままです。どちらかに合わせてください。")
    else:
        message = (f"「{written}」の学習のコードはまだ作れません。前に答えた"
                   f"「{now}」でよければ、何の問題かも「{now}」と書いてくださ"
                   "い。")

    return message


def lacking_message(kinds: list[str]) -> str:
    """
    書いた問題のうち, 解く部品の無いものを名前で伝える文を返す関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    message: str
        文
    """
    # 1 つだけなら解ける問題も, ほかの問題とはつなげない
    lacking = [kind for kind in kinds if block_of(kind) is None]
    alone = [kind for kind in lacking if known_kind(kind)]
    named = "".join(f"「{kind}」" for kind in lacking if kind not in alone)
    able = ("今扱えるのは、1 つだけなら「画像の分類」「時系列予測」「領域分割」「文の"
            "生成」「異常検知」「強化学習」のような問題、つなぐなら"
            f"{''.join(f'「{kind}」' for kind in BLOCK_KINDS)}です。")
    message = (f"{named}を解く部品がまだありません。{able}" if named else
               f"{''.join(f'「{kind}」' for kind in alone)}をほかの問題とつなぐ部品"
               f"がまだありません。{able}" if alone else
               f"「{' → '.join(kinds)}」を解くには、答えが足りません。")

    return message
