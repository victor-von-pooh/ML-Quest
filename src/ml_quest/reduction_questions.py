"""
帰着の 6 項目を書く画面に出す, 何の問題かの候補と, 項目ごとの問いを返す

6 項目の文に書くことと, 何の問題かから決まることは聞かない. 残りの問いだけを, ど
の項目のことかと, 今答えるものかを付けて返す
"""

from typing import Optional

from ml_quest.block_questions import block_item, block_key
from ml_quest.blocks import BLOCKS_KEY, uses_blocks
from ml_quest.check import check
from ml_quest.handoff import stage_needs
from ml_quest.known_kinds import DRAFTED_DATA, known_kind
from ml_quest.parts import REDUCTION_KEY, is_chained, part_problem
from ml_quest.problem import (
    get_value, is_answered, local_key, questions, upgrade_problem
)
from ml_quest.questions import (
    ASKING, BASE_MODEL, INTEGERS, JOINED_COLUMNS, PAIRED, PART, POINT_GOALS,
    REFUSED, REPLY, SETS, SOUGHT, SOUGHT_COLUMN, STACKED, TEACHER_MODEL,
    TEXT_COLUMN, TOGETHER
)
from ml_quest.reduction import (
    WITHOUT_LEARNING, filled_reduction, problem_kinds, reduction_fault
)
from ml_quest.reduction_draft import shown_reduction
from ml_quest.reduction_values import assumed_entries

# 何の問題かの候補. まとまりの名前から, 問題の名前と, 何をするかと, 要るデータの組.
# 学習のコードを書き出せる問題だけを置く
KIND_TEXTS: dict[str, dict[str, tuple[str, Optional[str]]]] = {
    "値や種類を予測する": {
        "分類": ("決まった種類のうちのどれかを予測する",
               "正解の種類の列がある表か、種類ごとのフォルダに分けた画像や音声"),
        "回帰": ("数値を予測する", "正解の数値の列がある表"),
        "時系列予測": ("過去の値から、先の値を予測する", "時刻と値の列がある表"),
        "数値の配列の予測": ("数値の配列から、答えの数値の配列を予測する",
                     "入力と正解の数値の配列の組"),
        "点ごとの値の予測": ("点群の点ごとに、数値を予測する",
                     DRAFTED_DATA["点ごとの値の予測"]),
        "場の時間変化の予測": ("今の場から、次の時刻の場を予測する",
                      DRAFTED_DATA["場の時間変化の予測"]),
    },
    "場所や区間を見つける": {
        "領域分割": ("画像の画素ごとに、何が写っているかを予測する",
                 "画像と、画素ごとのクラスを入れたマスク画像の組"),
        "点群の領域分割": ("点群の点ごとに、クラスを予測する",
                    DRAFTED_DATA["点群の領域分割"]),
        "キーポイント検出": ("関節や角のような、決まった点の座標を予測する",
                     "正解の座標の列がある表"),
        "音声の区間検出": ("音声の中で、いつからいつまで何が起きたかを予測する",
                    "音声と、区間の始まりと終わりと種類の表"),
        "異常検知": ("いつもと違う行を見つける", "正常な行が多い表"),
    },
    "似たものを集める、並べる": {
        "クラスタリング": ("似たものどうしをグループに分ける",
                    "表か、画像、文、音声のどれか"),
        "推薦": ("ユーザーごとに、選びそうなものを上から並べる",
               "ユーザー、アイテム、時刻の列がある反応の記録"),
    },
    "文やデータを作る": {
        "文の生成": ("文、音声、画像から、文を作る", "入力と正解の文の組"),
        "図面の生成": ("SVG や IFC のような、図面を表す文を作る",
                  "入力と正解の図面の文の組"),
        "プログラムの生成": ("SQL や数式のような、プログラムの文を作る",
                     "入力と正解のプログラムの文の組"),
        "構造データの生成": ("JSON のような、項目の決まった文を作る",
                     "入力と正解の文の組"),
        "手順の生成": ("順番のある手順の文を作る", "入力と正解の手順の文の組"),
        "画像の生成": ("集めた画像に似た、新しい画像を作る", "画像"),
        "点群の生成": ("画像から、点群を作る", "撮影した画像と、正解の点群の組"),
        "合成データの生成": ("元の表に似た、新しい表を作る", "表"),
    },
    "画像や音を変換する": {
        "画像の変換": ("ノイズ除去や高解像度化のように、画像を別の画像にする",
                  DRAFTED_DATA["画像の変換"]),
        "音声の変換": ("音声からノイズを取り除く",
                  "ノイズの入った音声と、ノイズの無い音声の組"),
        "音源分離": ("混ざった音を、元の音に分ける", DRAFTED_DATA["音源分離"]),
    },
    "言語モデルを調整する": {
        "言語モデルの追加学習": ("質問への答え方を学ばせる",
                       DRAFTED_DATA["言語モデルの追加学習"]),
        "言語モデルの選好の学習": ("好まれる答えの方を出しやすくする",
                        DRAFTED_DATA["言語モデルの選好の学習"]),
        "言語モデルの継続事前学習": ("専門の文書を読ませて、分野の言葉を学ばせる",
                         DRAFTED_DATA["言語モデルの継続事前学習"]),
        "言語モデルの蒸留": ("大きいモデルの答え方を、小さいモデルに学ばせる",
                     DRAFTED_DATA["言語モデルの蒸留"]),
    },
    "行動を決める": {
        "強化学習": ("試した結果の報酬から、良い行動を学ぶ",
                 "行動と報酬の記録か、シミュレータ"),
        "模倣学習": ("人が動かした記録をまねる行動を学ぶ",
                 "観測と行動の列がある表か、ロボットの実演の記録"),
    },
    "機械学習のほか": {
        WITHOUT_LEARNING: ("集計や決まったルールで解く", None),
    },
}

# 6 項目の画面に出す問いと, どの項目のことか. ここに無い問いは出さない (6 項目の文
# に書くこと, 何の問題かから決まること, 後の段階で決めること)
ITEM_QUESTIONS = {
    "problems": (
        "method", "anomaly.score", "rank.k", "group.k", "group.stability",
        "horizon", "horizon_mode", "uplift.learner", "demand.horizon",
        "demand.levels", "simulator", "env_id", "collect", "target.steps",
        "frames", "past", "from", "uses", BASE_MODEL, TEACHER_MODEL,
    ),
    "data": (
        "data.source", "information.columns", SETS, SOUGHT, SOUGHT_COLUMN,
        JOINED_COLUMNS, POINT_GOALS, PAIRED, REPLY, REFUSED, ASKING,
        INTEGERS, STACKED, "goal", "target.column", "target.extra",
        "target.frame", TEXT_COLUMN,
        *(f"rank.{name}" for name in (
            "user", "item", "time", "reaction", "shown", "presentation")),
        "group.columns", "group.id",
        *(f"anomaly.{name}" for name in ("label", "columns", "id")),
        *(f"uplift.{name}" for name in (
            "treatment", "outcome", "outcome_kind", "columns", "id")),
        *(f"price.{name}" for name in (
            "price", "units", "cost", "product", "columns", "id")),
        *(f"demand.{name}" for name in (
            "product", "date", "units", "stock", "columns", "id")),
        "time_column", "series_by", "available_lag", "information.known",
        "information.unknown", "information.forbidden",
    ),
    "use": (
        "action.decision", "anomaly.capacity", "positive",
        *(f"policy.{name}" for name in (
            "action_limits", "stop", "fallback", "fallback_action",
            "safety_key")),
        "action.part",
    ),
    "check": (
        "evaluation.metric", "evaluation.name", "evaluation.better",
        "evaluation.tolerance", "evaluation.current", "uplift.k",
        "group_column", "split_time_column", TOGETHER, "action.current",
    ),
}

# 段の答えの問いは, 段の場所を付けた識別子で引く
TOP_SECTIONS = ("data", "information", "action", "ml")
ITEM_OF = {
    key if key.split(".")[0] in TOP_SECTIONS else f"{PART}.{key}": item
    for item, keys in ITEM_QUESTIONS.items() for key in keys
}

# ITEM_OF に無いのに, 答えが要るか, 答えを直す問いを置く項目 (節の番号から). 隠すと
# 進めなくなる
SECTION_ITEMS = {1: "solved", 2: "solved", 3: "problems", 4: "use",
                 5: "problems", 6: "data", 7: "use", 8: "check", 9: "check",
                 10: "use"}

# 学習の目標の式の問い. 画面では聞かない
FORMULA_PLACES = tuple(f"{PART}.compose.{name}" for name in (
    "names", "terms", "measures", "uses"))

# 仮に決めた値の場所のうち, 問いの識別子と違うもの
ASSUMED_QUESTIONS = {"action.decision.type": "action.decision"}

# 仮に決めた値の場所のうち, 問いで変えないもの (何の問題かを書き直すと替わる)
KIND_PLACES = (f"{PART}.shapes",)


def known_problems() -> list[dict]:
    """
    何の問題かの候補を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    groups: list[dict]
        まとまりの title と, 問題の名前 name, 何をするか text, 要るデータ data (要ら
        なければ None) の並び problems
    """
    groups = [
        {"title": title, "problems": [
            {"name": name, "text": text, "data": data}
            for name, (text, data) in kinds.items()]}
        for title, kinds in KIND_TEXTS.items()
    ]

    return groups


def item_questions(problem: dict) -> list[dict]:
    """
    6 項目の画面に出す問いを, 項目と, 答えの状態を付けて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    placed: list[dict]
        問いの識別子 id, 項目 item, 状態 state の並び (questions の順). 状態は次の
        どれか. 何の問題かがまだ無ければ, データの場所だけを返す

        - needed: 答えが要る
        - set: 答えてある
        - free: 答えなくてもよい
        - assumed: 仮に決めたことに文が出ている (その文の key も持つ. 1 つの文に 2
          つ以上の問いが付くこともある)
    """
    problem = upgrade_problem(problem)
    try:
        reduction = shown_reduction(problem) or {}
    except ValueError:
        # 手で書いた形の間違いは, 確認の一覧が伝える
        return []
    kinds = problem_kinds(reduction)
    if kinds == [WITHOUT_LEARNING]:
        return []
    # 列の名前から読み取れなかった値は, 必須の問いでなくても, 確認が題を挙げて答えを求
    # める
    faults = [finding for finding in check(problem)
              if finding["level"] == "error"]
    messages = {fault["message"] for fault in faults}
    wrong = {fault["id"] for fault in faults}
    # 手で書いた行には item が無いことがあるので, アプリが値から作った行だけを使う
    shown = reduction.get("assumed", [])
    told = {ASSUMED_QUESTIONS.get(local_key(entry["key"])[1], entry["key"]):
            entry for entry in assumed_entries(problem)
            if entry in shown and local_key(entry["key"])[1] not in (
                KIND_PLACES)}
    placed = []
    for question in questions(problem):
        if question["id"].startswith(f"{BLOCKS_KEY}."):
            placed.append({"id": question["id"],
                           "item": block_item(question["id"]),
                           "state": "assumed",
                           "key": block_key(question["id"])})
            continue
        entry = told.get(question["id"])
        if entry is not None and question["applies"]:
            placed.append({"id": question["id"], "item": entry["item"],
                           "state": "assumed", "key": entry["key"]})
            continue
        asked = f"「{question['title']}」に答えてください。" in messages
        item, state = placed_question(problem, question, kinds, asked,
                                      question["id"] in wrong)
        if item:
            placed.append({"id": question["id"], "item": item,
                           "state": state})

    return placed


def placed_question(
    problem: dict, question: dict, kinds: list[str], asked: bool,
    wrong: bool
) -> tuple[Optional[str], str]:
    """
    1 つの問いの項目と状態を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    question: dict
        問い (questions の結果の 1 つ)
    kinds: list[str]
        何の問題かの名前の並び
    asked: bool
        確認が答えを求めている問いか
    wrong: bool
        確認が直すところを挙げている問いか

    Returns
    ----------
    item: Optional[str]
        項目の識別子 (画面に出さない問いなら None)
    state: str
        needed, set, free のどれか
    """
    place, key = local_key(question["id"])
    index = place if is_chained(problem) else None
    answered = question["answered"]
    state = ("set" if answered else
             "needed" if question["required"] or asked else "free")
    item = ITEM_OF.get(key)
    if key == "data.source":
        if not answered and needs_data(problem, index, kinds):
            state = "needed"
        return item, state
    head = "" if index is None else f"ml.parts.{index}."
    empty = not is_answered(get_value(
        problem, f"{head}information.columns"))
    if not question["applies"] or not kinds or key in FORMULA_PLACES:
        item = None
    elif uses_blocks(problem):
        # 部品で組む問題では, 前に答えた値は使わない
        item = None
    elif key == "information.columns" and (answered or not is_answered(
            get_value(problem, f"{head}data.source"))) or (
        question["kind"] in ("column", "columns") and empty and not answered
    ):
        # 表を入れれば列の名前が決まる. それまでは, 列を選ぶ問いにも答えられない
        item = None
    elif item is None and (answered and wrong or state == "needed"
                           and is_written(problem)):
        # 6 項目を保存する前は, 文に書くことの問いも空なので, 答えた問いだけを出す
        item = SECTION_ITEMS.get(question["section"])

    return item, state


def is_written(problem: dict) -> bool:
    """
    6 項目の何の問題かを保存してあるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    written: bool
        保存してあるか (答えから作った下書きは含めない)
    """
    value = problem.get(REDUCTION_KEY)
    written = bool(value) and not reduction_fault(value) and bool(
        problem_kinds(filled_reduction(value)))

    return written


def needs_data(
    problem: dict, index: Optional[int], kinds: list[str]
) -> bool:
    """
    データを入れないと学習のコードを作れないかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    index: Optional[int]
        段の番号 (段に分けていなければ None)
    kinds: list[str]
        何の問題かの名前の並び

    Returns
    ----------
    needed: bool
        要るか
    """
    # 部品で組む問題と, 学習の目標をデータから作る問題は, データの段階が要ると決まる
    # 前からデータが要る
    part = problem if index is None else part_problem(problem, index)
    needed = uses_blocks(part) or len(kinds) == 1 and (
        known_kind(kinds[0]) in DRAFTED_DATA
    ) or bool(stage_needs(part)["data"]["needed"])

    return needed
