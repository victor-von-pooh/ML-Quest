"""
帰着の 6 項目を問題の設定に入れ, 後の段階に渡す値を決める

値は, 問いの答えと同じ場所に 1 つだけ置く (2 か所に書くと食い違うため). 何の
問題かから決まる値と, まだ答えの無い作り方などは, 6 項目を入れるときにその
場所へ書く. 列の名前のように決められない値だけを, 問いで答える
"""

import copy
from typing import Any, Optional

from ml_quest.blocks import (
    BLOCK_KINDS, assumed_blocks, block_fault, block_of, groups_rows,
    uses_blocks
)
from ml_quest.names import METHOD_NAMES
from ml_quest.parts import REDUCTION_KEY, is_chained, part_problem, parts_of
from ml_quest.problem import (
    active_value, choice_fits, content_kind_of, get_value, is_answered,
    set_value
)
from ml_quest.questions import (
    COMPOSE, METHODS, METRICS, OWN, PART, QUESTIONS
)
from ml_quest.reduction import (
    WITHOUT_LEARNING, filled_reduction, problem_kinds, reduction_fault,
    reduction_gaps
)

# 何の問題かの名前から, その問題なら必ず同じになる段の答え. ここに無い問題は
# 段の答えを決めない
KIND_ANSWERS: dict[str, dict[str, str]] = {
    "分類": {"role": "predict", "output": "class", "target.kind": "column",
             "task": "classification"},
    "回帰": {"role": "predict", "output": "value", "target.kind": "column",
             "task": "regression"},
    "時系列予測": {"role": "predict", "output": "value",
                   "target.kind": "column", "task": "forecasting"},
}

# 1 件の中身の種類から, 分類の名前の頭に付ける言葉
CONTENT_WORDS = {"image": "画像", "text": "文章", "audio": "音声",
                 "pointcloud": "点群", "array": "数値の配列",
                 "graph": "グラフ"}

# KIND_ANSWERS の問題の別の言い方 (空白は見ない). 名前の終わりだけで見分け
# ると, 「ロジスティック回帰」や「画素ごとの分類」を取り違えるので, 決まった
# 名前だけを読む
KIND_ALIASES = {
    "クラス分類": "分類", "2クラス分類": "分類", "二値分類": "分類",
    "多クラス分類": "分類", "時系列の予測": "時系列予測",
    **{f"{word}{joint}分類": "分類" for joint in ("の", "")
       for word in (*CONTENT_WORDS.values(), "写真", "文", "文書",
                    "テキスト", "音", "表の行")}
}

# 何の問題かが決まれば, 答えが無いときに入れる段の答え
KIND_DEFAULTS = {"unit": "row", "target.source": "column"}

# 何の問題かを決める段の答えの場所と, 学習のコードを作れるかが決まるまでは
# 聞かない問い
KIND_KEYS = tuple(f"{PART}.{key}" for key in KIND_ANSWERS["分類"])
LATER_KEYS = (*KIND_KEYS, *(f"{PART}.{key}" for key in KIND_DEFAULTS),
              f"{PART}.method", f"{PART}.evaluation.metric")

# 6 項目の文と同じことを聞いている問い. 6 項目を書いた問題では, 答えなくて
# よい (STILL_ASKED を除く)
WORD_KEYS = {
    "solved": ("issue.owner", "issue.pain", "issue.current",
               "issue.kpi.name", "issue.kpi.better"),
    "problems": ("decomposition", "ml.use", "ml.reason", f"{PART}.keeps",
                 f"{PART}.what"),
    "data": ("data.source", "information.columns"),
    "use": ("action.what", "action.who", "action.when"),
    "check": (f"{PART}.baseline", "verification.success"),
}

# WORD_KEYS のうち, 6 項目を書いても要るもの (データを入れると決まる)
STILL_ASKED = ("data.source", "information.columns")

# 使う人に選んでもらわずに, 仮に決めたこととして見せる値の場所と, どの項目の
# ことか
ASSUMED_KEYS = {
    f"{PART}.method": "problems", "action.decision.type": "use",
    f"{PART}.evaluation.metric": "check",
}

# 何の問題かから仮に決める指標
ASSUMED_METRICS = {"分類": "accuracy", "回帰": "mae", "時系列予測": "mae"}

# 正解の種類から, 何の問題かの名前
TARGET_PROBLEMS = {
    "mask": "領域分割", "boxes": "物体検出",
    "point_labels": "点群のセグメンテーション", "point_cloud": "点群の生成",
    "position": "キーポイント検出", "text": "文の生成",
    "structured": "構造データの生成", "image": "画像の生成",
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
    settle_values(written, problem_kinds(filled))

    # アプリが値から作る文は, 読むときに作り直すので除外 (前の値の文を残すと,
    # 今の値の文と食い違って並ぶ)
    made = made_texts()
    filled["assumed"] = [entry for entry in filled.get("assumed", [])
                         if "key" not in entry and entry["text"] not in made]
    filled = filled_reduction(filled)
    if filled:
        written[REDUCTION_KEY] = filled
    settle_groups(written, True)
    if filled.get("problems") and groups_rows(problem) and not (
        groups_rows(written)
    ) and get_value(written, f"{PART}.role") == "group":
        # 前の問題の役割を残すと, 聞かなくてよい問いが出る
        set_value(written, f"{PART}.role", None)
        set_value(written, f"{PART}.output", None)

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


def known_kind(kind: str) -> Optional[str]:
    """
    書いた名前を, KIND_ANSWERS の名前にそろえる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前

    Returns
    ----------
    known: Optional[str]
        KIND_ANSWERS の名前 (段の答えを決められない問題なら None)
    """
    name = "".join(kind.split())
    known = name if name in KIND_ANSWERS else KIND_ALIASES.get(name)

    return known


def settle_values(problem: dict, kinds: list[str]) -> None:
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

    Returns
    ----------
    None
    """
    # 機械学習を使うか
    if not kinds:
        return
    set_value(problem, "ml.use", kinds != [WITHOUT_LEARNING])
    known = known_kind(kinds[0]) if len(kinds) == 1 else None
    if known is None or is_chained(problem) or get_value(
            problem, f"{PART}.role") in (COMPOSE, OWN):
        return

    # 違う問題を指す段の答え
    output = get_value(problem, f"{PART}.output")
    if answered_kind(problem) != known:
        for key, value in KIND_ANSWERS[known].items():
            set_value(problem, f"{PART}.{key}", value)
        set_value(problem, f"{PART}.type", None)
        drop_unfit(problem, f"{PART}.evaluation.metric", METRICS)
    elif is_answered(output) and (output == "class") != (known == "分類"):
        # 種類だけを答え直して, 前の問題の出力の形が残った場合 (位置や分布を
        # 出す回帰は食い違いでないので直さない)
        set_value(problem, f"{PART}.output", KIND_ANSWERS[known]["output"])
        drop_unfit(problem, f"{PART}.evaluation.metric", METRICS)

    # まだ答えの無い値
    defaults = {
        f"{PART}.output": KIND_ANSWERS[known]["output"],
        **{f"{PART}.{key}": value for key, value in KIND_DEFAULTS.items()},
        f"{PART}.method": "scratch", "action.decision.type": "none",
        f"{PART}.evaluation.metric": ASSUMED_METRICS[known],
    }
    for key, value in defaults.items():
        if not is_answered(get_value(problem, key)):
            set_value(problem, key, value)


def settle_groups(problem: dict, rewritten: bool) -> None:
    """
    表の行をグループに分ける問題の, 役割と出力の形を入れる関数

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
        role in (COMPOSE, OWN, "group")
        or is_answered(role) and not rewritten
    ):
        return
    for key in (*KIND_KEYS, f"{PART}.type"):
        set_value(problem, key, None)
    set_value(problem, f"{PART}.role", "group")
    set_value(problem, f"{PART}.output", "cluster")
    drop_unfit(problem, f"{PART}.method", METHODS)
    drop_unfit(problem, f"{PART}.evaluation.metric", METRICS)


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
    kind = next((name for name, fixed in KIND_ANSWERS.items()
                 if {**fixed, "output": None} == {**answers, "output": None}),
                None)
    role = answers["role"]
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
        now is None or (
            now == known_kind(kind) if known_kind(kind) or now in KIND_ANSWERS
            else kind.endswith(now) or (
                now == ROLE_PROBLEMS["group"]
                and block_of(kind) == "split_clusters"))
        for now, kind in zip(current, kinds)
    )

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
        段の値. 学習のコードをまだ作れない問題では空)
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
        text = assumed_text(key, active_value(last, key))
        if text:
            entries.append({"text": text, "item": item, "key": key})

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
    elif key == "action.decision.type" and value == "none":
        text = "行動の損得は決めず、予測だけを出す"
    elif key == f"{PART}.evaluation.metric" and value != "other":
        text = f"最も良いモデルは {value} で選ぶ"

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
        f"{PART}.evaluation.metric": tuple(item["value"] for item in METRICS),
    }
    texts = {text for key, choices in values.items() for choice in choices
             if (text := assumed_text(key, choice))}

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
    if problem_kinds(filled_reduction(written)) and not current_kinds(problem):
        keys = (*keys, *LATER_KEYS)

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
    if message:
        gaps.append({"item": "problems", "level": "error",
                     "message": message})

    return gaps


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
    able = ("今扱えるのは、1 つだけなら「画像の分類」「回帰」「時系列予測」のような問"
            f"題、つなぐなら{''.join(f'「{kind}」' for kind in BLOCK_KINDS)}です。")
    message = (f"{named}を解く部品がまだありません。{able}" if named else
               f"{''.join(f'「{kind}」' for kind in alone)}をほかの問題とつなぐ部品"
               f"がまだありません。{able}" if alone else
               f"「{' → '.join(kinds)}」を解くには、答えが足りません。")

    return message
