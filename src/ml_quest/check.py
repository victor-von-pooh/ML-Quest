import difflib
import math
import re
from typing import Any, Optional

from ml_quest.array_sets import sought_fault
from ml_quest.base_model import base_faults
from ml_quest.blocks import BLOCKS_KEY, settings_fault, uses_blocks
from ml_quest.compose_role import (
    COMPOSE_KEYS, compose_faults, compose_notes, is_composed, needed_keys,
    read_composed, unbundled_lines, unneeded_keys, waiting_names
)
from ml_quest.form import (
    COLUMN_MATERIALS, COMPOSE, FORM_NAMES, FREE_ROLES, SHARED_NAMES, SHORT,
    SHORT_STEP, TEMPLATES, TRUTHS, misfit_text, missing_needs, needs_text,
    unused_text
)
from ml_quest.frames import assembly_output
from ml_quest.item_fit import fitted_items
from ml_quest.materials import waiting_materials
from ml_quest.mixed_pairs import fitted_partners
from ml_quest.names import (
    DECISION_FIELD_NAMES, METHOD_NAMES, METRIC_NAMES, OUTPUT_NAMES,
    RETIRED_METHODS, ROLE_NAMES, TASK_NAMES
)
from ml_quest.parts import (
    PART_CURRENT, PART_LINKS, PART_SECTIONS, chained_key, is_chained,
    is_own_part, is_undecided_part, link_choices, linked_columns,
    links_columns, links_of, must_join, part_key, part_name, part_outputs,
    part_problem, parts_of, passes_any
)
from ml_quest.problem import (
    DECISION_FIELDS, DECISION_NAMES, DECISION_OPTIONS, KEEPS_KEY,
    LEGACY_KEYS, PART_DRAFTED, PART_SETTLED, PART_TYPE, action_columns,
    active_value, applies, choice_fits, closed, columns_fault,
    content_kind_of,
    demonstrations_of, follows_demonstrations, form_answers, form_values,
    frames_fault, get_value, goal_fault, goals_fault, holds_graphs, input_fits,
    input_kind_of, is_answered, is_part_item, lacking_needs, left_actions,
    metric_range, metric_recorded, past_fault, role_name, sought_columns,
    steps_fault,
    unused_answers, upgrade_problem, used_value, version_message,
    waiting_text, worded
)
from ml_quest.questions import (
    AHEAD, ANOMALY_ASSIGNED, ANOMALY_SCORES, BASED_TEXT, BY_ID,
    CHOICES_KEYS, COLLECTS, CONSUMERS,
    COORDINATE_FRAMES, DECIDES,
    DEMAND_ASSIGNED, FALLBACKS, FRAMES, GOAL, GROUP_ASSIGNED,
    GROUP_STABILITIES, GROUP_TAKEN, GUARD_COUNTS, HORIZON_MODES,
    INPUT_NAMES, ISSUE_KINDS, JOINED_COLUMNS,
    KINDS_WITHOUT_DECISION, METHODS, METRICS,
    NOT_COUNTED, OUTPUTS, PART, PART_LINKS_QUESTION, PART_USES_QUESTION,
    PAST, POINT_GOALS, PRICE_ASSIGNED, QUESTIONS, ROLES, SIMULATORS, SOUGHT,
    SOUGHT_COLUMN, SOUGHT_COLUMN_TITLE,
    TARGET_KINDS, TARGET_SOURCES, TASKS,
    TERMS_PARTICLES, TEXT_COLUMN, TOGETHER, TOLERANCE, UNITS,
    UPLIFT_ASSIGNED, UPLIFT_LEARNERS, UPLIFT_OUTCOMES, V1_METRICS, VARIED
)
from ml_quest.reduction import REDUCTION_KEY, reduction_fault
from ml_quest.reduction_values import open_gaps, worded_keys
from ml_quest.support import COMPOSE_STEP, unlearned_answers
from ml_quest.types import MANUAL, TYPES_BY_VALUE
from ml_quest.verdict import spaced

# その他の指標の名前 (書き出すプロジェクトの README と config に残す)
METRIC_NAME = re.compile(r"[A-Za-z0-9_.@-]+")

# Gymnasium の環境の登録名 (CartPole-v1 など. 前に読み込むモジュールの
# "module:" と名前空間の "namespace/" は任意. 名前空間は Gymnasium と同じ
# く英数字と _ と -)
ENV_ID = re.compile(r"(?:[\w.]+:)?(?:[\w-]+/)?[\w.-]+", re.ASCII)

# 骨組みを組める error の項目の場所 (同じ場所か, その下の項目). 文の答えは
# README の要約にしか使わないので,「それでも書き出す」と指定すれば書き出せる.
# 損得と制約は推論パッケージの既定値になるので, error が残るときは既定値を
# 付けずに書き出す
EXPORTABLE_ERRORS = (
    "issue", "decomposition", "action.who", "action.when", "action.what",
    "action.basis", "action.decision", "action.terms", "verification",
    "ml.constraints", f"{PART}.what", f"{PART}.baseline",
    f"{PART}.consumer", f"{PART}.downstream",
    f"{PART}.evaluation.current", f"{PART}.target.frame",
    *(f"{PART}.{name}" for name in FORM_NAMES), *SHARED_NAMES
)

# 時系列の予測の何期先 (horizon) の名前. 持ち主は ML-EDA の PARAM_NAMES.
# ML-EDA に依存しないのでコピーを置き, テストで同じことを確かめる
HORIZON_NAME = "何期先"

# 結論の文に使う言葉が空のとき, 確認に出す文. 推論の段階が, 結論と見込みの損を
# 問題の言葉で書けないため
TERMS_MISSING = {
    "action": "決めた行動の言い方が空です。「150 件のうち 30 件」のように、"
              "何をする数かが分からない結論になります。「を読む」「に連絡す"
              "る」のように書いてください",
    "unit": "行動の対象の数え方が空です。結論の数え方が「件」のままになり、"
            "何を数えたかが伝わりません。「本」「人」のように書いてください",
    "loss_unit": "損得の値の単位が空です。見込みの損が数だけになり、何の量"
                 "かが伝わりません。「分」「円」のように書いてください",
}

# 結論の文に使う言葉を確かめる意思決定の型 (対象を選ぶか振り分ける)
TERMS_KINDS = ("select", "triage")

# 列の予測の出力の形 (座標は座標の列 x, y などを回帰で当てる)
COLUMN_OUTPUTS = ["class", "value", "distribution", "position"]

# 列の予測で選べない出力の形のうち, 表の列で当てる回り道がある形と,
# その回り道の文 (1 点 1 行の表のクラス分類)
COLUMN_HINTS = {
    "region": "点ごとか画素ごとのクラスを 1 行 1 件の表にしたなら、出力の"
              "形を「クラス」にすると、分類のテンプレートを書き出せます",
}

# バージョン 2 のデータセットで骨組みを書き出せる正解の種類 (予測の役割)
ITEMS_KINDS = ("mask", "point_cloud")

# 条件の無い生成の骨組みのある, 生成の正解の種類 (画像と表)
GENERATE_KINDS = ("image", "table")

# 役割の中の, 辞書で書く項目
PART_DICTS = [f"{PART}.target", f"{PART}.target.process",
              f"{PART}.evaluation", f"{PART}.policy", f"{PART}.rank",
              f"{PART}.group", f"{PART}.anomaly", f"{PART}.uplift",
              f"{PART}.price", f"{PART}.demand"]

# 役割の, 選んで書く項目と選択肢 (手で書いたファイルの確認)
PART_CHOICES = {
    f"{PART}.role": ROLES, f"{PART}.unit": UNITS,
    f"{PART}.output": OUTPUTS, f"{PART}.target.source": TARGET_SOURCES,
    f"{PART}.target.kind": TARGET_KINDS, f"{PART}.method": METHODS,
    f"{PART}.collect": COLLECTS, f"{PART}.simulator": SIMULATORS,
    f"{PART}.policy.fallback": FALLBACKS,
    f"{PART}.group.stability": GROUP_STABILITIES,
    f"{PART}.anomaly.score": ANOMALY_SCORES,
    f"{PART}.uplift.outcome_kind": UPLIFT_OUTCOMES,
    f"{PART}.uplift.learner": UPLIFT_LEARNERS,
    f"{PART}.varied": VARIED, f"{PART}.horizon_mode": HORIZON_MODES,
    f"{PART}.truth": TRUTHS,
}

# 文の並びで答える項目 (複数選ぶ問いは, 選択肢の値と自分の言葉の並び)
TEXT_LISTS = ("ml.constraints", "ml.assumptions", f"{PART}.safety",
              *CHOICES_KEYS)

# 選択肢の値の形 (複数選ぶ問いに, 選択肢に無いこの形の文字があれば, 自分の
# 言葉でなく書き間違いを疑う)
VALUE_NAME = re.compile(r"[a-z][a-z0-9_]*", re.ASCII)

# 方策の守りの, 文で書く項目
POLICY_TEXTS = [f"{PART}.policy.{name}" for name in (
    "action_limits", "stop", "safety_key", "approver"
)] + [f"{PART}.env_id"]

# 方策の安全上の制約の, 数で答える問いと書ける名前 (ML-Found の make_guards
# の引数)
GUARD_NAMES = {
    f"{PART}.policy.action_limits": (
        "action_low", "action_high", "allowed_actions"
    ),
    f"{PART}.policy.stop": ("observation_low", "observation_high"),
}

# 方策の安全上の制約の, 下限と上限の名前の組
GUARD_PAIRS = (("action_low", "action_high"),
               ("observation_low", "observation_high"))

# 方策の安全上の制約の, 画面で書く名前 (config を手で書く人のため, 読む
# ときは make_guards の引数の名前も受け付ける)
GUARD_LABELS = {
    "action_low": "行動の下限", "action_high": "行動の上限",
    "allowed_actions": "選んでよい行動の番号",
    "observation_low": "観測の下限", "observation_high": "観測の上限",
}

# 方策の安全上の制約の, 数で答えるよう求める文 (問いごと)
GUARD_HELPS = {
    f"{PART}.policy.action_limits": (
        "行動の範囲は数で書いてください。1 行に 1 つ「名前: 値」で、連続の"
        "行動は「行動の下限」と「行動の上限」(例: 行動の上限: 0.5, 0.5)、"
        "番号で選ぶ行動は「選んでよい行動の番号」(例: 選んでよい行動の番号:"
        " 0, 1) に書きます。説明は # で始まる行に書けます"
    ),
    f"{PART}.policy.stop": (
        "止める条件は数で書いてください。1 行に 1 つ「名前: 値」で、観測の"
        "要素ごとの下限を「観測の下限」に、上限を「観測の上限」に書きます "
        "(例: 観測の上限: , 2.4。制限しない要素はこの例の 1 つ目のように"
        "空にします)。説明は # で始まる行に書けます"
    ),
}

# ランキングの, 反応の表の列の名前の項目 (ユーザー, 品物, 時刻, 反応の強さ,
# 表示だけのフラグ, 提示)
RANK_COLUMNS = [f"{PART}.rank.{name}" for name in (
    "user", "item", "time", "reaction", "shown", "presentation"
)]

# 効果の見積もりの, 列の名前の項目 (処置, 結果, 行の id) と文の中の呼び方
UPLIFT_COLUMNS = {f"{PART}.uplift.treatment": "処置の列",
                  f"{PART}.uplift.outcome": "結果の列",
                  f"{PART}.uplift.id": "行の id の列"}

# 価格の最適化の, 列の名前の項目 (値段, 売れた数, 原価, 商品の id,
# 行の id) と文の中の呼び方
PRICE_COLUMNS = {f"{PART}.price.price": "値段の列",
                 f"{PART}.price.units": "販売数の列",
                 f"{PART}.price.cost": "原価の列",
                 f"{PART}.price.product": "商品の id の列",
                 f"{PART}.price.id": "行の id の列"}

# 需要の予測と発注の, 列の名前の項目 (商品の id, 日付, 売れた数, 在庫
# の数, 行の id) と文の中の呼び方
DEMAND_COLUMNS = {f"{PART}.demand.product": "商品の id の列",
                  f"{PART}.demand.date": "日付の列",
                  f"{PART}.demand.units": "日ごとの販売数の列",
                  f"{PART}.demand.stock": "在庫の数の列",
                  f"{PART}.demand.id": "行の id の列"}

# データの分析の段階 (ML-EDA の需要の記録の表) が足す列の名前 (先の期間と
# 前の期間の売れた数の合計)
DEMAND_TAKEN = ("demand", "demand_previous")

# ランキングの列の項目の, 文の中の呼び方
RANK_TITLES = dict(zip(RANK_COLUMNS, ("ユーザーの列", "アイテムの列", "時刻の列",
                                      "反応の強さの列", "表示だけのフラグの列",
                                      "提示の列")))

# はいかいいえで答える項目
BOOLEANS = [f"{PART}.autonomous", f"{PART}.ros2", "ml.gpu"]

# 行動の型ごとに合うタスク
DECISION_TASKS = {
    "quantity": ["regression", "forecasting"],
    "select": ["classification"],
    "triage": ["classification"],
    "move": ["regression"],
}

# 問題の設定の task に書けるタスク (列の予測のタスク. 名前は TASK_NAMES
# から読む)
PART_TASKS = [item["value"] for item in TASKS]

# 列の名前の並びの問い
COLUMN_LISTS = ["information.columns", f"{PART}.series_by",
                f"{PART}.target.extra",
                "information.known", "information.unknown",
                "information.forbidden", f"{PART}.group.columns",
                f"{PART}.anomaly.columns", f"{PART}.uplift.columns",
                f"{PART}.price.columns", f"{PART}.demand.columns"]

# 使わない列の問い (information の下. 分からない列と使ってはいけない列)
UNUSED_KEYS = ("unknown", "forbidden")

# 問いでない項目の場所. data と project は記録の辞書なので中を見ない.
# ml.parts は段の並びで, 段の中は PART_KNOWN_KEYS で見る
RECORD_KEYS = (
    "format_version", "name", "created_at", "updated_at", "origin",
    "origin_part", "theme", "reduction", BLOCKS_KEY, "base", "data",
    "project", "action.part", "ml.parts"
)

# 段の中の, 問いでない項目 (型, 自動で入れた役割, 式を作った問題, 段の名前, つなぎ, 最後でない
# 段の比べる相手, 学習済みのモデルの答え, 段の中に置く記録)
PART_RECORD_KEYS = (
    PART_TYPE, PART_SETTLED, PART_DRAFTED, "id", *PART_LINKS, "current",
    "ready", "data", "project"
)

# 問題の上の, 知っている項目の場所 (問いと, 問いでない項目と, バージョン 1
# の場所. バージョン 1 の場所に残した知らない指標は check_v1 が知らせる)
KNOWN_KEYS = {question["id"] for question in QUESTIONS
              if not question["id"].startswith(f"{PART}.")} | set(
    RECORD_KEYS
) | set(LEGACY_KEYS)

# 段の中の, 知っている項目の場所 (段の問いと, 段に分けた問題で段の中に
# 置く使える情報の問いと, 問いでない項目)
PART_KNOWN_KEYS = {
    question["id"][len(PART) + 1:] for question in QUESTIONS
    if question["id"].startswith(f"{PART}.")
} | {key for key in KNOWN_KEYS if key.startswith("information.")} | set(
    PART_RECORD_KEYS
)

# 段に分けた問題だけで段の中に書く項目 (段の中に置く記録と使える情報,
# つなぎ, 最後でない段の比べる相手). 段が 1 つの問題では知らない項目
CHAINED_PART_KEYS = (*PART_SECTIONS, *PART_LINKS, PART_CURRENT)

# 段が 1 つの問題の, 段の中の知っている項目の場所
SINGLE_PART_KNOWN_KEYS = {
    key for key in PART_KNOWN_KEYS
    if key.split(".")[0] not in CHAINED_PART_KEYS
}


def finding(level: str, key: str, message: str) -> dict:
    """
    確認の 1 件を作る関数

    Parameters
    ----------
    level: str
        error, warning, info のどれか
    key: str
        項目の場所
    message: str
        何をすればよいかの文

    Returns
    ----------
    item: dict
        重大度と場所と文
    """
    # 画面と文書にそのままの形 (文は「。」で閉じる)
    item = {"level": level, "id": key, "message": closed(message)}

    return item


def is_names(value: Any) -> bool:
    """
    文字列の並びかを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    names: bool
        None か, 文字列だけの並びなら True
    """
    # 手で書いた YAML の文字列 1 つなどはエラー
    names = value is None or (
        isinstance(value, list) and all(isinstance(v, str) for v in value)
    )

    return names


def is_action(value: Any) -> bool:
    """
    決めた行動の答えの形 (文, 数, 数の並び) かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    fits: bool
        文, 数 (真偽値を除く), 数の並びなら True
    """
    # 番号で選ぶ行動は番号, 量で決める行動は数の並び
    items = value if isinstance(value, list) else [value]
    fits = isinstance(value, str) or bool(items) and all(
        isinstance(item, (int, float)) and not isinstance(item, bool)
        for item in items
    )

    return fits


def guard_values(name: str, body: str) -> tuple[list, Optional[str]]:
    """
    安全上の制約の 1 つの名前の値を, 数の並びとして読む関数

    Parameters
    ----------
    name: str
        make_guards の引数の名前
    body: str
        「名前: 値」の値 (, 区切り. 前後の [] は任意. 空と null は制限なし)

    Returns
    ----------
    values: list
        数か None (制限なし) の並び (読めなければ空)
    reason: Optional[str]
        読めない理由 (読めれば None)
    """
    # 前後の括弧を外し, , で区切って 1 つずつ読む (空と null は制限なし)
    label = GUARD_LABELS[name]
    body = body.strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    values: list = []
    for piece in (item.strip() for item in body.split(",")):
        if piece in ("", "null") and name != "allowed_actions":
            values.append(None)
            continue
        try:
            number = float(piece)
        except ValueError:
            return [], f"{label}の値 {piece or '(空)'} は数ではありません"
        if not math.isfinite(number):
            return [], f"{label}の値 {piece} は有限の数ではありません"
        if name == "allowed_actions" and (
            not number.is_integer() or number < 0
        ):
            return [], (f"{label}の値 {piece} は 0 以上の整数では"
                        "ありません")
        values.append(int(number) if number.is_integer() else number)

    return values, None


def guard_numbers(
    text: str, names: tuple[str, ...]
) -> tuple[dict[str, list], Optional[str]]:
    """
    方策の安全上の制約の答えの文を, make_guards の引数の数の並びにする関数

    Parameters
    ----------
    text: str
        答えの文 (1 行か ; で区切った 1 つに「名前: 値」. 名前は
        GUARD_LABELS の日本語か make_guards の引数. # で始まる行は説明)
    names: tuple[str, ...]
        書ける名前 (GUARD_NAMES の値)

    Returns
    ----------
    numbers: dict[str, list]
        名前ごとの数か None (制限なし) の並び (読めなければ空)
    reason: Optional[str]
        読めない理由 (読めれば None)
    """
    # 全角の区切りを半角にしてから, 1 つずつ「名前: 値」として読む
    flat = text.translate(str.maketrans("：，；", ":,;"))
    numbers: dict[str, list] = {}
    for line in (item.strip() for item in re.split(r"[;\n]", flat)):
        if not line or line.startswith("#"):
            continue
        written, colon, body = line.partition(":")
        written = written.strip()
        name = next((key for key in names
                     if written in (key, GUARD_LABELS[key])), None)
        if not colon:
            return {}, f"「{line}」は「名前: 値」の形ではありません"
        if name is None:
            return {}, (f"名前「{written}」はこの問いでは書けません (書けるの"
                        "は" + "".join(f"「{GUARD_LABELS[key]}」"
                                       for key in names) + ")")
        if name in numbers:
            return {}, f"「{GUARD_LABELS[name]}」が 2 回あります"
        values, reason = guard_values(name, body)
        if reason is not None:
            return {}, reason
        numbers[name] = values

    # 数が 1 つも無い答えと, 連続と番号の行動を一緒に書いた答え
    if not any(value is not None for values in numbers.values()
               for value in values):
        return {}, "数が 1 つもありません"
    if "allowed_actions" in numbers and (
        "action_low" in numbers or "action_high" in numbers
    ):
        return {}, ("「選んでよい行動の番号」(番号で選ぶ行動) と「行動の"
                    "下限」「行動の上限」(連続の行動) は一緒に書けません")

    # 下限と上限の要素の数と向き
    for low, high in GUARD_PAIRS:
        if low not in numbers or high not in numbers:
            continue
        if len(numbers[low]) != len(numbers[high]):
            return {}, (f"「{GUARD_LABELS[low]}」と「{GUARD_LABELS[high]}」"
                        "の要素の数が違います")
        if any(a is not None and b is not None and a > b
               for a, b in zip(numbers[low], numbers[high])):
            return {}, (f"「{GUARD_LABELS[low]}」が「{GUARD_LABELS[high]}」"
                        "より大きい要素があります")

    return numbers, None


def check_shape(problem: dict) -> list[dict]:
    """
    手で書いたファイルの, 値の形の崩れを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (error. 形が崩れていれば他の確認はしない)
    """
    # 分解, タスク, 指標, 意思決定, 列の並び
    found: list[dict] = []
    levers = get_value(problem, "decomposition")
    if levers is not None and not (isinstance(levers, list) and all(
        isinstance(lever, dict) for lever in levers
    )):
        found.append(finding("error", "decomposition",
                             "decomposition は要因と手の辞書の並びにして"
                             "ください"))
    for key in (f"{PART}.task", f"{PART}.target.column",
                f"{PART}.time_column", f"{PART}.positive",
                f"{PART}.evaluation.metric", "issue.kind",
                "issue.kpi.better",
                f"{PART}.consumer", f"{PART}.group_column",
                f"{PART}.split_time_column", f"{PART}.downstream",
                "issue.guard.name", "issue.guard.counted",
                f"{PART}.evaluation.name",
                f"{PART}.target.process.name", f"{PART}.receives",
                f"{PART}.movable", *PART_CHOICES,
                *POLICY_TEXTS, *RANK_COLUMNS,
                f"{PART}.group.id", f"{PART}.anomaly.label",
                f"{PART}.anomaly.id", *UPLIFT_COLUMNS, *PRICE_COLUMNS,
                *DEMAND_COLUMNS):
        value = get_value(problem, key)
        if value is not None and not isinstance(value, str):
            found.append(finding("error", key,
                                 f"{key} は文字列にしてください"))
    for key in ("data", "data.source", "data.origin"):
        message = location_message(problem, key)
        if message is not None:
            found.append(finding("error", key, message))
    consumer = get_value(problem, f"{PART}.consumer")
    if isinstance(consumer, str) and consumer not in [
        item["value"] for item in CONSUMERS
    ]:
        found.append(finding("error", f"{PART}.consumer",
                             f"使い道の {consumer} は知らない使い道です"))
    for key in TEXT_LISTS:
        value = get_value(problem, key)
        if value is not None and not is_names(value):
            found.append(finding("error", key,
                                 f"{key} は文の並びにしてください"))
    task = get_value(problem, f"{PART}.task")
    if isinstance(task, str) and task not in PART_TASKS:
        found.append(finding("error", f"{PART}.task",
                             f"タスクの {task} は知らないタスクです"))
    metric = get_value(problem, f"{PART}.evaluation.metric")
    if isinstance(metric, str) and metric not in [m["value"]
                                                   for m in METRICS]:
        found.append(finding("error", f"{PART}.evaluation.metric",
                             f"evaluation.metric の {metric} は知らない指標"
                             "です"))
    for key, choices in PART_CHOICES.items():
        value = get_value(problem, key)
        if key == f"{PART}.method" and value in RETIRED_METHODS:
            continue
        if isinstance(value, str) and value not in [
            item["value"] for item in choices
        ]:
            found.append(finding("error", key,
                                 f"{key} の {value} は知らない値です"))
    if get_value(problem, f"{PART}.evaluation.better") not in (
        None, "lower", "higher"
    ):
        found.append(finding("error", f"{PART}.evaluation.better",
                             "指標の向きは lower か higher にしてください"))
    decision = get_value(problem, "action.decision")
    if decision is not None and not (
        isinstance(decision, dict) and isinstance(decision.get("type"), str)
        and decision["type"] in DECISION_FIELDS
    ):
        found.append(finding("error", "action.decision",
                             "action.decision の type は "
                             f"{'、'.join(DECISION_FIELDS)} のどれかにして"
                             "ください"))
    action = get_value(problem, f"{PART}.policy.fallback_action")
    if action is not None and not is_action(action):
        found.append(finding("error", f"{PART}.policy.fallback_action",
                             "決めた行動は文、数か数の並びにしてください"))
    for key in BOOLEANS:
        value = get_value(problem, key)
        if value is not None and not isinstance(value, bool):
            found.append(finding("error", key,
                                 f"{key} は true か false にしてください"))
    for key in COLUMN_LISTS:
        if not is_names(get_value(problem, key)):
            found.append(finding("error", key,
                                 f"{key} は列の名前の並びにしてください"))

    return found


def check_missing(problem: dict) -> list[dict]:
    """
    要る問いの答えの空を一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (error. 機械学習を使わない出口では, 使うかまでの問いだけ. 帰着の
        6 項目を書いた問題では, 同じことを聞く問いを除く)
    """
    worded_out = worded_keys(problem)
    found = [item for item in missing_answers(problem)
             if item["id"] not in worded_out]

    return found


def missing_answers(problem: dict) -> list[dict]:
    """
    帰着の 6 項目があるかを見ずに, 要る問いの答えの空を一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (error)
    """
    # 今の答えのもとで要る問いだけ
    found: list[dict] = []
    needed, unneeded = needed_keys(problem), unneeded_keys(problem)
    for question in QUESTIONS:
        required = question["id"] in needed or (
            question["required"] and question["id"] not in unneeded
        )
        if not required or not applies(problem, question):
            continue
        # 成果物は役割だけに答えた問題なら役割から決まる
        value = (used_value(problem, KEEPS_KEY)
                 if question["id"] == KEEPS_KEY
                 else get_value(problem, question["id"]))
        if not is_answered(value):
            title = worded(problem, question)["title"]
            told = waiting_text(waiting_names(problem)) if (
                question["id"] in needed
            ) else ""
            found.append(finding(
                "error", question["id"], f"「{title}」に答えてください"
                + (f"。{told}" if told else "")
            ))

    return found


def check_form(problem: dict) -> list[dict]:
    """
    選んだテンプレートと, 課題の形の答えの食い違いを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (近くないテンプレートを選んでいれば, どの答えに合わないかの error.
        テンプレートが使わない答えがあれば warning. 一緒に使う入力データをレシピに足して
        いなければ, 足し方の info か warning)
    """
    # 選べるテンプレートが決まるのは, テンプレートを決める部品の全てに答えた後
    key = f"{PART}.role"
    role = active_value(problem, key)
    if role in (None, *FREE_ROLES):
        return []
    values = form_values(problem, key)
    name = role_name(problem, role)
    if values is not None and role not in values:
        # グラフから学ぶテンプレートはまだ無いので, 選び直す先は 1 つ
        step = (COMPOSE_STEP.rstrip("。") if holds_graphs(problem)
                else "テンプレートを選び直してください")
        found = [finding(
            "error", key,
            misfit_text(str(role), form_answers(problem),
                        active_value(problem, f"{PART}.autonomous")) + step
        )]
        return found

    # 学習のコードに入らない答えは, 書き出す前に伝える. テンプレートが受ける
    # 答えでも, 選んだ出力の形では使わないものがある
    left = unused_answers(problem, role)
    for axis, values in unlearned_answers(problem).items():
        extra = [value for value in values if value not in left.get(axis, [])]
        if extra and axis != "shapes" and (
            axis != "keeps" or is_answered(get_value(problem, KEEPS_KEY))
        ):
            left = {**left, axis: [*left.get(axis, []), *extra]}
    found = [finding(
        "warning", key,
        f"「{name}」のテンプレートは{unused_text(left)}を使いません。使うように"
        "するには、書き出した学習のコードを自分で直してください"
    )] if left else []

    # 出力の形を 1 つ選んだために学ばない形は, 理由も
    shapes = [shape for shape in unlearned_answers(problem).get("shapes", [])
              if shape not in left.get("shapes", [])]
    if shapes:
        output = OUTPUT_NAMES[active_value(problem, f"{PART}.output")]
        found.append(finding(
            "warning", f"{PART}.output",
            f"出力の形を「{output}」にしたので、"
            f"{unused_text({'shapes': shapes})}は学びません。学ぶようにする"
            "には、書き出した学習のコードを自分で直してください"
        ))
    found += check_joined(problem, role)

    # 実演をまねる課題の評価の値は, 動かしたときの成功を表さない
    if follows_demonstrations(problem):
        found.append(finding(
            "info", f"{PART}.evaluation.metric",
            "評価の値は実演の行動との差です。差が小さくても、動かしたときに"
            "課題が成功するとは限りません。成功した割合は実機かシミュレータ"
            "で動かして数えてください"
        ))
    left = left_actions(problem)
    if left:
        found.append(finding(
            "warning", f"{PART}.target.extra",
            f"正解に入っていない行動があります ({'、'.join(left)})。学習はでき"
            "ますが、予測を、歩ごとの行動の配列では受け取れなくなります。いつも"
            "同じ値の行動 (動かさない軸) も、正解に入れて学習できます"
        ))

    return found


def check_joined(problem: dict, role: Any) -> list[dict]:
    """
    一緒に使うと答えた入力データを, レシピに足したかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    role: Any
        選んだ役割の値

    Returns
    ----------
    found: list[dict]
        確認 (足していない入力データがあれば, 足し方. レシピを反映する前は info,
        足さないまま反映した後は warning)
    """
    waiting = waiting_materials(problem, role)
    if not waiting:
        return []

    # どの入力データを足すかはデータを入れるまで分からない
    names = unused_text({"materials": waiting})
    if content_kind_of(problem) is None and (
        get_value(problem, "data.loader") is None
    ):
        text = (f"{names}を一緒に使うには、データの分析で、読み込んだデータ"
                "のほかの入力データをレシピに足してください。")
    else:
        text = (f"{names}はこのままでは学習に使いません。使うなら、データの"
                "分析で、レシピの入力データに足してください。")
    made = isinstance(get_value(problem, "data.recipe"), dict)
    text += ("学習のコードはそのレシピを問題の設定に反映した後に書き出し"
             "てください。")
    if joins_by_formula(problem, waiting):
        text += (f"「{BY_ID[f'{PART}.role']['title']}」で「{ROLE_NAMES[COMPOSE]}」を"
                 f"選び、「{SOUGHT_COLUMN_TITLE}」に答えると、一緒に置いた表の列"
                 "も使う式の例が入り、レシピを変えずに書き出せます。")
    found = [finding(
        "warning" if made else "info", f"{PART}.materials", text
    )]

    return found


def joins_by_formula(problem: dict, waiting: list[str]) -> bool:
    """
    足していない入力データを, 式で組み立てる役割なら, 問いだけで一緒に使えるかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    waiting: list[str]
        レシピに足していない入力データの答え

    Returns
    ----------
    joined: bool
        足していないのが表の列だけで, 画像などと一緒に置いた表に, 式で使える列が
        2 つ以上 (配列の課題では, 配列そのものを求められるので 1 つ以上) あるか
    """
    joined = {*waiting} <= {*COLUMN_MATERIALS} and (
        len(sought_columns(problem)) > 1
    )

    return joined


def check_captures(problem: dict) -> list[dict]:
    """
    点群を出すテンプレートに要る撮影があるかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (点群を出す段で, 入力データにも入れたデータにも, カメラの位置と深度が
        分かる撮影が無い場合と, 入れた撮影に深度が無い場合の warning)
    """
    # 近いテンプレートとして自分で選んだ場合も, データを用意する前に伝える
    kind = "point_cloud"
    if not is_items_part(problem) or (
        active_value(problem, f"{PART}.target.kind") != kind
    ):
        return []
    row = next(row for row in TEMPLATES if row["kind"] == kind)
    answers = form_answers(problem)
    needs = needs_text(missing_needs(row, answers), answers)
    if needs and SHORT in answers:
        found = [finding("warning", "data.source", needs + SHORT_STEP)]
    else:
        found = [finding("warning", f"{PART}.materials", needs)] * bool(needs)

    return found


def check_environment(problem: dict) -> list[dict]:
    """
    方策を学ぶ環境があるかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (方策の段だけ. どの問いの答えからも, 環境やシミュレータがあると
        分からない場合と, 環境の登録名が空で, 見本の環境を書き出す場合の
        warning)
    """
    # 答えのどこにも無い環境の通知
    if not is_policy_part(problem):
        return []
    key = f"{PART}.role"
    needs = needs_text(lacking_needs(problem, active_value(problem, key)),
                       form_answers(problem))
    found = [finding("warning", key, needs)] if needs else []

    # 見本の環境の学習は書き出したコードが止めるので, 書き出す前の通知 (今ある
    # 記録から学ぶ答えでは, 環境を書き出さないので無し)
    logged = active_value(problem, f"{PART}.collect") == "log"
    if not logged and env_id_of(problem) is None:
        found.append(finding(
            "warning", f"{PART}.env_id",
            "環境の登録名が空なので、書き出す環境 (env.py) は見本です。この"
            "課題の環境に書き換えるまで、学習は始まりません。Gymnasium に"
            "登録した環境を使うなら、登録名を答えてください。"
        ))

    return found


def check_issue(problem: dict) -> list[dict]:
    """
    課題と指標と分解の筋道を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 目指す値の向き
    found: list[dict] = []
    better = active_value(problem, "issue.kpi.better")
    current = active_value(problem, "issue.kpi.current")
    target = active_value(problem, "issue.kpi.target")
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                  for v in (current, target))
    if better in ("lower", "higher") and numbers:
        wrong = target > current if better == "lower" else target < current
        if wrong:
            found.append(finding(
                "error", "issue.kpi.target",
                "目指す値が指標の向きと逆です (小さいほど良い指標なら、"
                "目指す値は今の値より小さくしてください)"
            ))
        elif target == current:
            found.append(finding(
                "warning", "issue.kpi.target",
                "目指す値が今の値と同じです。どれだけ良くなれば価値があるか"
                "を決めてください"
            ))

    # 作る課題と知る課題では使わない, 前に答えた行動の損得 (書いた答えが
    # 結論に出ない理由を伝える. 損得の問いは画面に無いので, 場所は課題の
    # 種類)
    decision = get_value(problem, "action.decision")
    kind = decision.get("type") if isinstance(decision, dict) else None
    label = {item["value"]: item["label"].split(" (")[0]
             for item in ISSUE_KINDS}
    chosen = get_value(problem, "issue.kind")
    if chosen in KINDS_WITHOUT_DECISION and kind not in (None, "none") and (
        not applies(problem, BY_ID["action.decision"])
    ) and applies(
        {**problem, "issue": {**problem["issue"], "kind": "decide"}},
        BY_ID["action.decision"]
    ):
        found.append(finding(
            "info", "issue.kind",
            f"前に答えた行動の損得と制約は「{label[chosen]}」課題では"
            "使いません。"
            f"使うなら、「{label['decide']}」を選んでください"
        ))

    # 機械学習で手伝う手と, 使うかの答えの食い違い
    levers = active_value(problem, "decomposition") or []
    helped = [lever for lever in levers if lever.get("ml")]
    uses = get_value(problem, "ml.use")
    if uses is True and levers and not helped:
        found.append(finding(
            "warning", "decomposition",
            "機械学習を使うのに、機械学習で手伝う手がありません。どの手を"
            "手伝うのかを分解に書いてください"
        ))
    if uses is False and helped:
        found.append(finding(
            "info", "ml.use",
            "分解には機械学習で手伝う手がありますが、使わないと決めました。"
            "代わりにどうするかを理由に書いておくと、後で見直せます"
        ))
    if uses is True and levers and len(levers) == len(helped):
        found.append(finding(
            "info", "decomposition",
            "どの手も機械学習で手伝う形です。機械学習を使わない手 (ルール、"
            "やり方の改善) も並べると、比べて選べます"
        ))

    return found


def check_task(problem: dict) -> list[dict]:
    """
    タスクと行動と時刻の食い違いを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 行動の型に合うタスク
    found: list[dict] = []
    task = active_value(problem, f"{PART}.task")
    decision = active_value(problem, "action.decision") or {}
    kind = decision.get("type")
    if task and kind in DECISION_TASKS and task not in DECISION_TASKS[kind]:
        allowed = "か".join(TASK_NAMES[t] for t in DECISION_TASKS[kind])
        found.append(finding(
            "error", "action.decision",
            f"「{DECISION_NAMES[kind]}」判断には、{allowed}のタスクが"
            f"必要です (今は{TASK_NAMES[task]})"
        ))

    # 分類で行動を決めるなら陽性クラス
    if task == "classification" and kind in ("select", "triage") and (
        not active_value(problem, f"{PART}.positive")
    ):
        found.append(finding(
            "error", f"{PART}.positive",
            f"「{DECISION_NAMES[kind]}」判断には、陽性クラス (行動の"
            "対象) が必要です"
        ))

    # 時刻の列と, 目的の列と系列の列の重なり
    target = active_value(problem, f"{PART}.target.column")
    time_column = active_value(problem, f"{PART}.time_column")
    series = active_value(problem, f"{PART}.series_by") or []
    if time_column and time_column == target:
        found.append(finding("error", f"{PART}.time_column",
                             "時刻の列が目的変数と同じです。別の列を選んでください"))
    if time_column and time_column in series:
        found.append(finding("error", f"{PART}.series_by",
                             "系列を分ける列に時刻の列が入っています。外してください"))
    if target and target in series:
        found.append(finding("error", f"{PART}.series_by",
                             "系列を分ける列に目的変数が入っています。外してください"))
    split_time = active_value(problem, f"{PART}.split_time_column")
    if split_time and split_time == target:
        found.append(finding("error", f"{PART}.split_time_column",
                             "時刻の順で分ける列が目的変数です。別の列を選んでください"))
    group = active_value(problem, f"{PART}.group_column")
    if group and group in (target, time_column, split_time):
        found.append(finding("error", f"{PART}.group_column",
                             "相手をまとめる列が目的変数か時刻の列です。別の列を選んでください"))

    # 何期先と, 何期前まで分かるかと, 1 度に出す行動の歩数 (1 以上の整数)
    for key, name in ((f"{PART}.horizon", HORIZON_NAME),
                      (AHEAD, "1 度に出す行動の歩数"),
                      (f"{PART}.available_lag", "何期前の分まで分かるか")):
        value = active_value(problem, key)
        if value is not None and not (
            isinstance(value, int) and not isinstance(value, bool)
            and value >= 1
        ):
            found.append(finding("error", key,
                                 f"{name}は 1 以上の整数にしてください"))
    # 答えた歩数とデータが違うまま書き出すと, 答えと違う方策を学習する
    fault = steps_fault(problem) if applies(problem, BY_ID[AHEAD]) else None
    if fault:
        found.append(finding("error", AHEAD, fault))
    found += horizon_mode_findings(problem)
    found += target_findings(problem)

    return found


def target_findings(problem: dict) -> list[dict]:
    """
    正解の列が複数 (target.extra か 1〜N 期先の全て) のときの決まりを
    確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認 (どれも error)
    """
    # 他の正解の列と, 1〜N 期先の全て
    found: list[dict] = []
    extra = active_value(problem, f"{PART}.target.extra") or []
    ranged = active_value(problem, f"{PART}.horizon_mode") == "range"
    if not extra and not ranged:
        return found
    key = f"{PART}.target.extra" if extra else f"{PART}.horizon_mode"

    # 意思決定は「意思決定しない」だけ. 位置を決めて動かす型は座標の列を
    # まとめたずれで判断し, 推論の受け渡しにも渡さないので, 他の正解の列でも
    # 選べる
    kind = used_value(problem, "action.decision.type")
    if kind not in (None, "none") and not (kind == "move" and extra):
        found.append(finding(
            "error", key,
            "正解が複数のときは、意思決定は「意思決定しない」を選べます。"
            "座標の列をまとめて当てるときは「位置を決めて動かす」も選べ"
            "ます。複数の値で判断する形はまだ決まっていません。正解を 1 つ"
            "にするか、意思決定を「意思決定しない」にしてください。"
        ))
    if extra and ranged:
        found.append(finding(
            "error", key,
            "他の正解の列と「1〜N 期先を全て当てる」は一緒に選べません。"
        ))

    # 役割のある列と, 予測の時点で分かる列は正解にできない
    roles = {active_value(problem, name) for name in (
        f"{PART}.target.column", f"{PART}.time_column",
        f"{PART}.group_column"
    )} | set(active_value(problem, f"{PART}.series_by") or [])
    taken = [name for name in extra if name in roles]
    if taken:
        found.append(finding(
            "error", key,
            f"{'、'.join(taken)} は目的変数、時刻の列、系列を分ける列か、"
            "相手をまとめる列です。他の正解の列から外してください。"
        ))
    known = active_value(problem, "information.known") or []
    leaked = [name for name in extra if name in known]
    if leaked:
        found.append(finding(
            "error", key,
            f"{'、'.join(leaked)} は予測の時点で分かっている列にも入って"
            "います。同じ行の正解を学習に使うことになるので、どちらかから"
            "外してください。"
        ))

    return found


def horizon_mode_findings(problem: dict) -> list[dict]:
    """
    時系列の予測の何期先の当て方と, 決める時点の値として使う列を確かめる
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認 (確定しないかもしれない列は info)
    """
    # 時系列の予測だけ
    found: list[dict] = []
    if active_value(problem, f"{PART}.task") != "forecasting":
        return found

    # 目的の値が前の期までしか分からないのに, その行の値として使う列
    # (時刻の列は決める時点の値そのものなので除く)
    lag = active_value(problem, f"{PART}.available_lag")
    time_column = active_value(problem, f"{PART}.time_column")
    known = [name for name in active_value(problem, "information.known")
             or [] if name != time_column]
    if isinstance(lag, int) and lag >= 1 and known:
        found.append(finding(
            "info", "information.known",
            f"目的の値は予測の時点で {lag} 期前の分までしか分からないの"
            f"に、{'、'.join(map(str, known))} はその行 (予測の時点) の値"
            "として使います。その行の記録が予測の時点で確定しない列なら、"
            "使わない列にするか、データの分析で過去の値にずらしてください。"
        ))

    # 比べる相手の k 期前は答えの時刻から数える. 決める時点で分かるのは, 何期先
    # と何期前の和より前の値だけ
    horizon = active_value(problem, f"{PART}.horizon")
    current = active_value(problem, "action.current") or {}
    periods = current.get("periods") if isinstance(current, dict) else None
    if (
        current.get("type") == "lag"
        and all(isinstance(value, int) and not isinstance(value, bool)
                and value >= 1 for value in (lag, horizon, periods))
        and periods < horizon + lag
    ):
        found.append(finding(
            "warning", "action.current",
            f"比べる相手の「{periods} 期前と同じ」は予測の時点でまだ分から"
            f"ない値を使います。{HORIZON_NAME}が {horizon}、何期前の分まで"
            f"分かるかが {lag} なので、k を {horizon + lag} 以上にすると、"
            "予測の時点で分かる値だけと比べられます。"
        ))

    return found


def check_unit(problem: dict) -> list[dict]:
    """
    1 件の単位がまとまりの列の予測と, 表から実演をまねる課題で, まとまりを表す列が
    無いことを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (まとまりなのに, 相手をまとめる列も時刻の順で分ける列も無く,
        時系列の予測でもなければ warning. 同じまとまりの行が学習用と
        テスト用に分かれうるため)
    """
    # 時刻の順で分けると, 分割は時刻で決まる (受け渡しの split と同じ)
    found: list[dict] = []
    shown = follows_demonstrations(problem) and bool(
        get_value(problem, "information.columns"))
    if not shown and active_value(problem, f"{PART}.unit") != "bundle":
        return found
    if active_value(problem, f"{PART}.task") == "forecasting" or any(
        active_value(problem, key)
        for key in (f"{PART}.group_column", f"{PART}.split_time_column")
    ):
        return found
    label = choice_label(UNITS, "bundle")
    found.append(finding(
        "warning", f"{PART}.group_column",
        "何回目の実演かを表す列をこの問いに答えてください。答えないと、同じ実演の"
        "行が学習用とテスト用に分かれ、テスト用の評価が実際より良く出ます。"
        if shown else
        f"1 件の単位を{label}と答えたので、まとまりを表す列 (撮影の番号"
        "など) をこの問いに答えてください。答えないと、同じまとまりの行が"
        "学習用とテスト用に分かれ、テスト用の評価が実際より良く出ます。"
    ))

    return found


# 正解の出どころごとの, 偏りとラベルの揺れの注意と評価の読み方 (重大度と文.
# 異常の検知の few と none, 今の処理, 生成の振り分けは型ごとの確認で見る)
SOURCE_NOTES = {
    "feedback": (
        "warning",
        "行動の結果 (見せたものにだけ反応) を正解にすると、見せなかったものには"
        "正解がありません。学習もテスト用の評価も見せたものの中だけなので、"
        "見せなかったものの当たり具合は分かりません。無作為に見せた記録で"
        "確かめるか、試して確かめてください。"
    ),
    "intervention": (
        "info",
        "介入の記録から効果を見積もるときは、処置を無作為に割り当てた記録を"
        "前提にします。担当者が選んだなど無作為でない割り当てでは、見積もりと"
        "評価に割り当て方の偏りが入ります。"
    ),
    "human": (
        "info",
        "人が付けた正解は付ける人によって揺れます。同じ件を 2 人で付けて"
        "食い違う割合を確かめると、テスト用の評価が届く上限の目安になります。"
    ),
}


def check_source(problem: dict) -> list[dict]:
    """
    正解の出どころごとに, 偏りとラベルの揺れの注意を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (行動の結果は warning, 介入の記録と人の判断は info. 他の
        出どころでは空)
    """
    # 出どころごとの文 (SOURCE_NOTES)
    found: list[dict] = []
    note = SOURCE_NOTES.get(
        str(active_value(problem, f"{PART}.target.source"))
    )
    if note is not None:
        found.append(finding(note[0], f"{PART}.target.source", note[1]))

    return found


def check_text_column(problem: dict) -> list[dict]:
    """
    表の 1 列を文として読む問題で, 入力の文の列と目的変数が, 使えるデータの
    列にあり, 同じ列でないかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (表に無い列か, 2 つが同じ列なら error)
    """
    # 列の予測の問題の目的変数は check_columns が確かめる
    found: list[dict] = []
    if not applies(problem, BY_ID[TEXT_COLUMN]):
        return found

    # 使えるデータの列は正解が文の問題では問わない (データを入れたときに
    # 決まる) ので, 問いが要るかを見ずに読む
    columns = get_value(problem, "information.columns") or []
    column = active_value(problem, TEXT_COLUMN)
    target = active_value(problem, f"{PART}.target.column")
    for key, name in ((TEXT_COLUMN, column),
                      (f"{PART}.target.column", target)):
        if name and columns and name not in columns:
            found.append(finding("error", key,
                                 f"{name} は使えるデータの列にありません"))

    # 正解の文をそのまま入力にすると, 学ぶことが無い
    if not found and column and column == target:
        found.append(finding(
            "error", TEXT_COLUMN,
            f"入力の文の列と目的変数が、同じ列 {target} です。入力には、"
            "モデルに読ませる元の文の列を選んでください。"
        ))

    return found


def check_columns(problem: dict) -> list[dict]:
    """
    答えた列の名前が, 使えるデータの列にあるかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (列を答え直した後に残った古い名前は error)
    """
    # 使えるデータの列が無ければ確認なし
    found: list[dict] = []
    columns = active_value(problem, "information.columns") or []
    if not columns:
        return found
    for key in (f"{PART}.target.column", f"{PART}.time_column",
                f"{PART}.group_column", f"{PART}.split_time_column"):
        name = active_value(problem, key)
        if name and name not in columns:
            found.append(finding("error", key,
                                 f"{name} は使えるデータの列にありません"))
    for key in COLUMN_LISTS[1:]:
        missing = [name for name in active_value(problem, key) or []
                   if name not in columns]
        if missing:
            found.append(finding(
                "error", key,
                f"{'、'.join(missing)} は使えるデータの列にありません"
            ))

    return found


# 相手をまとめる列を学習に使うときの注意 (反映の選ぶ問いと, 確認の文)
GROUP_LEARNED = (
    "学習に使うと、モデルが相手ごとの答えを覚えてしまい、学習に無い相手では"
    "外れやすくなります。"
)


def grouped_column(problem: dict) -> Optional[str]:
    """
    相手ごとに分けるときの, 相手をまとめる列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は part_problem で取り出した段)

    Returns
    ----------
    group: Optional[str]
        列の名前 (答えていないか, 時刻の順で分けるなら None. 時刻の順なら,
        店の違いのように, 同じ相手の先の値を当てる手がかりにできる)
    """
    timed = active_value(problem, f"{PART}.task") == "forecasting" or (
        active_value(problem, f"{PART}.split_time_column")
    )
    group = None if timed else (
        active_value(problem, f"{PART}.group_column") or None
    )

    return group


def undecided_columns(problem: dict) -> list[str]:
    """
    予測の時点で使ってよいか決めていない列を返す関数

    データの列のうち, 分かる列, 分からない列, 使ってはいけない列の
    どれにも入れていない列. 目的の列, まとめて予測する列, 時刻の列,
    時刻の順で分ける列, 系列を分ける列は除く

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は part_problem で取り出した段)

    Returns
    ----------
    undecided: list[str]
        決めていない列 (データの列の順)
    """
    # 使い方の答えと, 役割のある列
    value = active_value
    columns = value(problem, "information.columns") or []
    decided = ((value(problem, "information.known") or [])
               + (value(problem, "information.unknown") or [])
               + (value(problem, "information.forbidden") or []))
    roles = {value(problem, f"{PART}.target.column"),
             value(problem, f"{PART}.time_column"),
             value(problem, f"{PART}.split_time_column"),
             *(value(problem, f"{PART}.target.extra") or []),
             *(value(problem, f"{PART}.series_by") or [])}
    undecided = [name for name in columns
                 if name not in decided and name not in roles]

    return undecided


def check_information(problem: dict) -> list[dict]:
    """
    予測の時点で使える列の食い違いを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 目的の列そのものを使う, 分かる列と使わない列の重なり
    found: list[dict] = []
    target = active_value(problem, f"{PART}.target.column")
    time_column = active_value(problem, f"{PART}.time_column")
    known = active_value(problem, "information.known") or []
    unknown = active_value(problem, "information.unknown") or []
    forbidden = active_value(problem, "information.forbidden") or []
    if target and target in known:
        found.append(finding(
            "error", "information.known",
            f"目的変数 {target} が、予測の時点で分かる列に入っています。"
            "予測の時点で分かるなら、予測は不要です (過去の値はデータの分析"
            "の段階で作るので、目的変数そのものは入れません)"
        ))
    for key, others in (("information.unknown", unknown),
                        ("information.forbidden", forbidden)):
        both = [name for name in known if name in others]
        if both:
            found.append(finding(
                "error", key,
                f"{'、'.join(both)} が分かる列と使わない列の両方にあります。"
                "どちらか一方にしてください"
            ))
    if time_column and time_column in unknown + forbidden:
        found.append(finding(
            "error", f"{PART}.time_column",
            "時刻の列が使わない列に入っています。時刻は予測の時点で分かる列に"
            "入れてください"
        ))

    # 相手ごとに分けるのに, 相手をまとめる列を学習にも使う
    group = grouped_column(problem)
    if group and group in known:
        found.append(finding(
            "warning", "information.known",
            f"{group} は分割に使う列 (同じ相手の行をまとめる列) ですが、予測の"
            f"時点で分かる列にも入っています。{GROUP_LEARNED}分かる列から"
            "外して、使ってはいけない列に入れてください (入れても分割には"
            "使えます)"
        ))

    # 決めていない列 (目的, まとめて予測する, 時刻, 系列の列は除く. 相手ごと
    # に分ける列と, 実演をまねる課題で正解に入れない行動は, 学習に使わないと
    # 決まっている)
    settled = {group, *(action_columns(demonstrations_of(problem))
                        if follows_demonstrations(problem) else ())}
    undecided = [name for name in undecided_columns(problem)
                 if name not in settled]
    if undecided and known:
        found.append(finding(
            "warning", "information.known",
            f"{'、'.join(undecided)} を予測の時点で使ってよいか決めていません"
            " (分かる列か、分からない列か、使ってはいけない列に入れてくださ"
            "い)"
        ))

    return found


def check_decision(problem: dict) -> list[dict]:
    """
    損得と制約の値と根拠を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 型ごとの要る項目と, 数の値の範囲と, 列の名前
    found: list[dict] = []
    decision = active_value(problem, "action.decision")
    if not decision:
        return found
    kind = decision["type"]
    if kind == "order":
        found.append(finding(
            "error", "action.decision",
            f"「{DECISION_NAMES[kind]}」判断を使えるのは「予測する」の役割"
            "で、正解の種類が予測期間の需要の場合だけです。"
            "列の予測では、「量を決める」「対象を選ぶ」「振り分け"
            "る」のどれかにしてください"
        ))
        return found
    if kind == "search":
        found.append(finding(
            "error", "action.decision",
            f"「{DECISION_NAMES[kind]}」判断は問題の設定では選べません。"
            "列の予測では、「量を決める」「対象を選ぶ」「振り分け"
            "る」のどれかにしてください"
        ))
        return found
    if kind in ("treat", "price"):
        found.append(finding(
            "error", "action.decision",
            f"「{DECISION_NAMES[kind]}」判断を使えるのは「効果を見積もる」"
            "の役割で、方策ではなく今ある記録から学習する場合だけです。"
            "予測を使う判断は「量を決める」「対象を選ぶ」「振り分ける」の"
            "どれかにしてください"
        ))
        return found
    columns = active_value(problem, "information.columns") or []
    uplift = kind == "select" and decision.get("effect_kind") == "uplift"
    for field, required in DECISION_FIELDS[kind].items():
        value: Any = decision.get(field)
        if value is None:
            if required:
                found.append(finding(
                    "error", "action.decision",
                    f"{DECISION_NAMES[kind]}の {field} を書いてください"
                ))
            continue
        if isinstance(value, str) and field == "tolerance":
            # 許容範囲に入った割合を, 全ての行で同じ上限で数えるため
            found.append(finding(
                "error", "action.decision",
                "tolerance は座標と同じ単位の数にしてください。全ての行で"
                "同じ上限を使うので、列の名前では書けません"
            ))
            continue
        if isinstance(value, str):
            found += column_amount(field, value, columns)
            continue
        if field == "effect" and uplift:
            found += uplift_range(value)
            continue
        found += amount_range(field, value)
    found += option_findings(decision)

    # 位置を決めて動かす型は ML-Inference にまだ無いので, 推論の受け渡し
    # に渡さない. 答えた項目のうち使われない物を, 答えたその場で伝える
    if kind == "move":
        found.append(finding(
            "warning", "action.decision",
            "失敗したときの損は今は推論パッケージと結論の画面で使いません。"
            "推論パッケージは「意思決定しない」と答えたときと同じ形になり"
            "ます。成功とみなすずれの上限は最良を選ぶ指標に「許容範囲に"
            "入った割合」を選んだときだけ学習で使います"
        ))

    # 今のやり方の書き方と行動の型 (k 期前と平均は量と, 意思決定しない
    # 予測だけ)
    current = active_value(problem, "action.current") or {}
    if current.get("type") in ("lag", "mean") and kind not in (
        "quantity", "none"
    ):
        found.append(finding(
            "error", "action.current",
            f"{DECISION_NAMES[kind]}の今のやり方は行動したかの列で書いて"
            "ください (k 期前と平均は量を決める行動だけ)"
        ))
    if current.get("type") == "column":
        if current.get("column") in (
            active_value(problem, "information.known") or []
        ):
            found.append(finding(
                "warning", "action.current",
                f"今のやり方の列 {current['column']} を学習に使ってよい列に"
                "しています。今のやり方の結果は予測の後に決まるので、ふつう"
                "予測の時点で分かりません (今のやり方をまねるだけになります)"
            ))
        if kind == "quantity" and decision.get("stock"):
            found.append(finding(
                "info", "action.current",
                "今ある量があるので、今のやり方の列 (置いた量) は推論の"
                "バックテストには渡しません (推論の段階の今のやり方は今ある"
                "量に足した量のため)"
            ))

    # 根拠の無い損得と, 仮定の効果
    if kind != "none" and not get_value(problem, "action.basis"):
        found.append(finding(
            "warning", "action.basis",
            "損得の値の根拠が空です。根拠の無い値では、意思決定はもっともら"
            "しいだけになります"
        ))
    if uplift:
        found.append(finding(
            "info", "action.decision",
            "対象を選ぶ行動の効果 (effect) は効果のモデルの見積もりです。"
            "行動を無作為に割り当てて試して確かめてください (行動した人を"
            "選んだ記録だけでは偏ります)"
        ))
    elif kind == "select":
        found.append(finding(
            "info", "action.decision",
            "対象を選ぶ行動の効果 (effect) は仮定です。過去のデータからは"
            "分からないので、実際に試して確かめてください"
        ))

    return found


def check_terms(problem: dict) -> list[dict]:
    """
    結論の文に使う言葉 (行動の言い方, 数え方, 損の単位) を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 対象を選ぶか振り分けるは結論が件数と見込みの損の文になる. 空の言葉
    # と, 助詞から始まらない行動の言い方を見直してもらう. 他の型は見ない
    # (助詞の無い言い方もそのまま使う読む側があるため)
    found: list[dict] = []
    decision = active_value(problem, "action.decision") or {}
    kind = decision.get("type") if isinstance(decision, dict) else None
    if kind not in TERMS_KINDS:
        return found
    for key, message in TERMS_MISSING.items():
        text = active_value(problem, f"action.terms.{key}")
        if not (isinstance(text, str) and text.strip()):
            found.append(finding(
                "warning", f"action.terms.{key}",
                message
            ))

    # 助詞から始まらない行動の言い方 (推論の段階が頭に「に」を足すと
    # 「30 件に読む」のように崩れる)
    action = active_value(problem, "action.terms.action")
    if isinstance(action, str) and action.strip() and (
        action.strip()[0] not in TERMS_PARTICLES
    ):
        found.append(finding(
            "warning", "action.terms.action",
            f"行動の言い方「{action.strip()}」が助詞から始まっていません。"
            "結論の文を作るとき、頭に「に」を足すので、「30 件に読む」のよ"
            "うに崩れることがあります。「を読む」のように、助詞 (に、を、へ"
            "、で、と、の) から書いてください"
        ))

    return found


def column_amount(field: str, value: str, columns: list[str]) -> list[dict]:
    """
    列の名前で書いた損得の値を確かめる関数

    Parameters
    ----------
    field: str
        項目
    value: str
        列の名前
    columns: list[str]
        使えるデータの列

    Returns
    ----------
    found: list[dict]
        確認 (列が無ければ error, あれば行ごとの値として読む通知)
    """
    # 使えるデータの列があれば, その中に
    if columns and value not in columns:
        found = [finding("error", "action.decision",
                         f"{field} の {value} は数でなく、使えるデータの列"
                         "にもありません")]
    else:
        found = [finding("info", "action.decision",
                         f"{field} は列 {value} の行ごとの値として読みます")]

    return found


def is_finite(value: Any) -> bool:
    """
    値が有限の数 (真偽値でない) かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    finite: bool
        int か float で, 非数と無限大でなければ True
    """
    # int の仲間の真偽値の除外
    finite = (isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value))

    return finite


def range_text(field: str, uplift: bool = False) -> str:
    """
    数で書いた損得と制約の項目の範囲を述べる文を返す関数 (確認と損得の
    値の幅のエラーメッセージで同じ範囲を使うため)

    Parameters
    ----------
    field: str
        項目
    uplift: bool = False
        効果を確率の差で渡すか

    Returns
    ----------
    text: str
        範囲の文 (「… にしてください」まで)
    """
    # 確率の差は -1 から 1, 割合の効果は 0 から 1, 今ある量は 0 以上,
    # 他は正
    if field == "effect" and uplift:
        return "-1 から 1 にしてください"
    if field == "effect":
        return "0 より大きく 1 以下にしてください"
    if field == "stock":
        return "0 以上にしてください"
    text = "0 より大きくしてください"

    return text


def uplift_range(value: Any) -> list[dict]:
    """
    確率の差で書いた効果の範囲を確かめる関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    found: list[dict]
        確認 (数でないか -1 から 1 の外は error)
    """
    # 行動したとき − しないときの当たりの確率なので -1 から 1
    found: list[dict] = []
    if not is_finite(value):
        found.append(finding("error", "action.decision",
                             "effect は有限の数か列の名前にしてください"))
    elif not -1 <= value <= 1:
        found.append(finding(
            "error", "action.decision",
            "effect (行動したとき − しないときの当たりの確率) は "
            + range_text("effect", uplift=True)
        ))

    return found


def option_findings(decision: dict) -> list[dict]:
    """
    選んで書く項目 (効果の渡し方と向き) を確かめる関数

    Parameters
    ----------
    decision: dict
        意思決定

    Returns
    ----------
    found: list[dict]
        確認 (知らない項目と値, 確率の差で向きが無い, 防げる割合で向きが
        ある)
    """
    # 手で書いたファイルの知らない項目と値 (空は既定) と, 向きの有無
    found: list[dict] = []
    options = DECISION_OPTIONS.get(decision["type"], {})
    unknown = sorted(
        str(key) for key in decision
        if key != "type" and key not in DECISION_FIELDS[decision["type"]]
        and key not in options
    )
    if unknown:
        found.append(finding(
            "error", "action.decision",
            f"{DECISION_NAMES[decision['type']]}には {'、'.join(unknown)} "
            "を書けません"
        ))
    for field, choices in options.items():
        value = decision.get(field)
        if value not in (None, "") and value not in choices:
            found.append(finding(
                "error", "action.decision",
                f"{field} は {'、'.join(choices)} のどれかにしてください"
            ))
    if not options:
        return found
    uplift = decision.get("effect_kind") == "uplift"
    if uplift and decision.get("effect_goal") in (None, ""):
        found.append(finding(
            "error", "action.decision",
            "効果を確率の差で書いたので、向き (effect_goal。当たりを減らし"
            "たいなら reduce、増やしたいなら raise) を書いてください"
        ))
    elif not uplift and decision.get("effect_goal") not in (None, ""):
        found.append(finding(
            "error", "action.decision",
            "向き (effect_goal) は効果を確率の差 (effect_kind: uplift) で"
            "書いたときだけ書いてください"
        ))

    return found


def amount_range(field: str, value: Any) -> list[dict]:
    """
    数で書いた損得と制約の範囲を確かめる関数

    Parameters
    ----------
    field: str
        項目
    value: Any
        値

    Returns
    ----------
    found: list[dict]
        確認 (範囲の外は error)
    """
    # 効果は 0 から 1, 今ある量は 0 以上, 他は正
    found: list[dict] = []
    if not is_finite(value):
        found.append(finding("error", "action.decision",
                             f"{field} は有限の数か列の名前にしてください"))
    elif field == "effect" and not 0 < value <= 1:
        found.append(finding(
            "error", "action.decision",
            "effect (行動で防げる割合) は " + range_text("effect")
        ))
    elif field == "stock" and value < 0:
        found.append(finding("error", "action.decision",
                             "stock は " + range_text("stock")))
    elif field not in ("effect", "stock") and value <= 0:
        found.append(finding("error", "action.decision",
                             f"{field} は {range_text(field)}"))

    return found


def check_evaluation(problem: dict) -> list[dict]:
    """
    学習の指標を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 指標が役割, 正解の種類, タスクに合うか
    found: list[dict] = []
    task = active_value(problem, f"{PART}.task")
    metric = active_value(problem, f"{PART}.evaluation.metric")
    if metric and not any(item["value"] == metric
                          and choice_fits(problem, item) for item in METRICS):
        where = TASK_NAMES.get(task, task) if task else (
            "今の役割と正解の種類"
        )
        found.append(finding(
            "error", f"{PART}.evaluation.metric",
            policy_unfit_text(problem, metric) or
            f"指標{choice_label(METRICS, metric)}は{where}に合いません"
        ))
    name = active_value(problem, f"{PART}.evaluation.name")
    if isinstance(name, str) and (
        not METRIC_NAME.fullmatch(name) or name in (".", "..")
    ):
        found.append(finding(
            "error", f"{PART}.evaluation.name",
            f"指標の名前 {name} は英数字と _ . @ - だけで書いてください "
            "(書き出すプロジェクトの README と config に残すため)"
        ))
    found += other_metric_findings(problem)
    tolerance = active_value(problem, TOLERANCE)
    if tolerance is not None and not (
        is_finite(tolerance) and tolerance > 0
    ):
        found.append(finding(
            "error", TOLERANCE,
            f"{DECISION_FIELD_NAMES['tolerance']}は座標と同じ単位の正の"
            "数で書いてください"
        ))
    found += reported_range(
        metric, active_value(problem, f"{PART}.evaluation.current"), problem
    )

    return found


def policy_unfit_text(problem: dict, metric: str) -> Optional[str]:
    """
    方策と答えた問題で, 最良を選ぶ指標が方策かの答えだけで合わない
    ときに, その理由と選び直す指標を書いた確認の文を返す関数 (方策で
    ない効果の見積もりの報酬は効果の見積もりの確認が別の文で伝える)

    Parameters
    ----------
    problem: dict
        問題の設定
    metric: str
        最良を選ぶ指標 (今の答えに合わないもの)

    Returns
    ----------
    text: Optional[str]
        確認の文 (方策と答えていないか, 方策かの答えを問わなくても合わ
        ない指標なら None)
    """
    # 方策と答え, 方策かの答え (fits の policy) を外すと合う指標だけ
    if active_value(problem, f"{PART}.autonomous") is not True or not any(
        item["value"] == metric and choice_fits(problem, {
            **item, "fits": [{key: value for key, value in fit.items()
                              if key != "policy"}
                             for fit in item["fits"]]
        })
        for item in METRICS if "fits" in item
    ):
        return None

    # 選び直す指標は今の答えに合う候補 (その他を除く. 同じ値は 1 つ)
    values = list(dict.fromkeys(
        item["value"] for item in METRICS
        if item["value"] != "other" and choice_fits(problem, item)
    ))
    choices = "か".join(choice_label(METRICS, value, problem, short=True)
                       for value in values)
    text = (f"指標{choice_label(METRICS, metric, problem, short=True)}は"
            "方策の問題に合いません。「機械学習が続けて自分で行動を選び"
            "ますか (方策)」に「はい」と答えたので、最良を選ぶ指標を"
            f"{choices}に選び直してください")

    return text


def stand_in_metric(problem: dict) -> Optional[str]:
    """
    最良を選ぶ指標がその他か, テンプレートが記録しない指標のときに, 最良の
    モデルを選ぶ代わりの指標を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    metric: Optional[str]
        今の答えに合う候補のうち, その他ではなく, テンプレートが記録する先頭の
        指標 (無ければ loss. 最良を選ぶ指標がその他でも, テンプレートが記録しない
        指標でもなければ None)
    """
    # テンプレートはその他の指標と記録しない組の指標を記録しないので, 型が必ず
    # 記録する候補の先頭. 今の答えに合わない指標は確認の error が伝える
    chosen = active_value(problem, f"{PART}.evaluation.metric")
    if chosen != "other" and not unrecorded_metric(problem):
        return None
    metric = next((item["value"] for item in METRICS
                   if item["value"] != "other"
                   and choice_fits(problem, item)
                   and metric_recorded(problem, item["value"])), "loss")

    return metric


def unrecorded_metric(problem: dict) -> Optional[str]:
    """
    最良を選ぶ指標が, 今の答えに合う候補なのにテンプレートが記録しない指標なら,
    その値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    metric: Optional[str]
        指標の値 (指標の表の行で recorded: False の組だけに合う指標. 他は
        None)
    """
    # 今の答えに合う行があり, 合う組が全て記録しない指標だけ
    metric = active_value(problem, f"{PART}.evaluation.metric")
    if not isinstance(metric, str) or metric == "other" or not any(
        item["value"] == metric and choice_fits(problem, item)
        for item in METRICS
    ) or metric_recorded(problem, metric):
        return None

    return metric


def other_metric_findings(problem: dict) -> list[dict]:
    """
    最良を選ぶ指標がその他か, テンプレートが記録しない指標のときに, 記録され
    ないことと代わりの指標を伝える確認を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (warning. どちらでもないか, その他の名前が空か崩れていれば
        空)
    """
    # 書き出しは止めず, 成功の基準と見比べられるように. 表の指標で
    # テンプレートが記録しないものは, 表の名前で同じことを伝える
    stand_in = stand_in_metric(problem)
    unrecorded = unrecorded_metric(problem)
    if unrecorded is not None and stand_in is not None:
        label = choice_label(METRICS, stand_in, problem, short=True)
        # 英字で始まるか終わる名前 (CER, Chamfer 距離) だけ前後を空ける
        name = spaced(METRIC_NAMES[unrecorded])
        found = [finding(
            "warning", f"{PART}.evaluation.metric",
            f"{name.lstrip()}は書き出す学習のスクリプトが記録しないので、"
            f"最良のモデルは候補の{label}で選びます。成功の基準を{name}で"
            "書いていると、学習・評価と推論の段階ではその基準を満たしたかを"
            "判定できません"
        )]
        return found
    name = active_value(problem, f"{PART}.evaluation.name")
    if stand_in is None or not isinstance(name, str) or (
        not METRIC_NAME.fullmatch(name) or name in (".", "..")
    ):
        return []
    label = choice_label(METRICS, stand_in, problem, short=True)
    found = [finding(
        "warning", f"{PART}.evaluation.metric",
        f"その他の指標 {name} は書き出す学習のスクリプトが記録しないので、"
        f"最良のモデルは候補の{label}で選びます。成功の基準を {name} で"
        "書いていると、学習・評価と推論の段階ではその基準を満たしたかを"
        "判定できません"
    )]

    return found


def reported_range(
    metric: Any, value: Any, problem: Optional[dict] = None
) -> list[dict]:
    """
    今のやり方での指標の値が, 指標の取りうる値かを確かめる関数

    Parameters
    ----------
    metric: Any
        最良を選ぶ指標
    value: Any
        今のやり方での指標の値 (evaluation.current. 答えていなければ None)
    problem: Optional[dict] = None
        問題の設定 (同じ値の行 (loss) から, 問題の設定に合う行の範囲を
        引くため)

    Returns
    ----------
    found: list[dict]
        確認 (数でない場合と, 指標の表の範囲 (METRICS の range) を外れる
        場合に error)
    """
    # 範囲は指標の表から (割合の指標は 0 から 1, 誤差は 0 以上)
    found: list[dict] = []
    key = f"{PART}.evaluation.current"
    if value is None:
        return found
    if not is_finite(value):
        found.append(finding("error", key,
                             "今のやり方での指標の値は有限の数にしてください"))
        return found
    bounds = (metric_range(metric, problem) if isinstance(metric, str)
              else None) or {
        "low": None, "high": None
    }
    low, high = bounds["low"], bounds["high"]
    name = spaced(METRIC_NAMES.get(metric, str(metric))).lstrip()
    if low == 0 and value < 0:
        found.append(finding("error", key,
                             "今のやり方での指標の値が負です。0 以上の数にしてください"))
    elif low is not None and value < low:
        found.append(finding("error", key,
                             f"{name}は {low} 以上の値で書いてください"))
    elif (low, high) == (0, 1) and value > 1:
        found.append(finding(
            "error", key,
            f"{name}は 0 から 1 の割合で書いてください (85 % "
            "なら 0.85)"
        ))
    elif high is not None and value > high:
        found.append(finding("error", key,
                             f"{name}は {high} 以下の値で書いてください"))

    return found


def check(problem: dict) -> list[dict]:
    """
    問題の設定の, 足りない答えと食い違いを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (level, id, message) の並び. error, warning, info の順
    """
    # バージョンでない値と新しいバージョンは読み込み無し (読める項目だけを使うと黙って
    # 読み違えるため)
    message = version_message(problem, "")
    if message:
        found = [finding("error", "format_version", message)]
        return found

    # 答えの確認と, 書き間違えた項目と値の確認 (同じ場所に答えの確認が
    # あれば, そちらだけ)
    problem = upgrade_problem(problem)
    found = answer_findings(problem)
    places = {item["id"] for item in found}
    found += [item for item in check_keys(problem)
              if item["id"] not in places]
    if not (check_parts(problem) or (
        not is_chained(problem) and check_shape(problem)
    )):
        found += [finding(*fault) for fault in base_faults(problem)]
        found += check_reduction(problem)
    found = [item for level in ("error", "warning", "info")
             for item in found if item["level"] == level]

    return found


def check_compose(problem: dict) -> list[dict]:
    """
    式で組み立てる問題の, 式の直す所を一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認. 式で組み立てない問題では空

        - error: 直す行, データに無いまとめて分ける列やカメラ, 合わない枚数や
          行の数
        - warning: 書いたとおりでよいかを見る行, 今の形と合わない行
        - info: 推論パッケージにならない使う値の理由
    """
    if not is_composed(problem):
        return []
    found = [
        *(finding("error", key, message)
          for key, message in compose_faults(problem)),
    ]
    # アプリが作った式は使う人に見せないので, 式の書き方の注意も出さない
    found += [] if {*COMPOSE_KEYS.values()} <= {*worded_keys(problem)} else [
        *(finding("warning", key, message)
          for key, message in compose_notes(
              fitted_partners(fitted_items(problem))
          )),
        *(finding("info", COMPOSE_KEYS["uses"], line)
          for line in unbundled_lines(problem, read_composed(problem)))
    ]

    # データを替えて, まとめて分ける列が無くなったとき
    column = active_value(problem, TOGETHER)
    if column and column not in (
        get_value(problem, "information.columns") or [column]
    ):
        found.append(finding("error", TOGETHER,
                             f"{column} は使えるデータの列にありません"))
    found += [
        finding("error", key, fault) for key, fault in (
            (FRAMES, frames_fault(problem)), (GOAL, goal_fault(problem)),
            (PAST, past_fault(problem)), (SOUGHT, sought_fault(problem)),
            *((key, columns_fault(problem, key))
              for key in (SOUGHT_COLUMN, JOINED_COLUMNS)),
            (POINT_GOALS, goals_fault(problem))
        ) if fault and applies(problem, BY_ID[key])
    ]

    return found


def answer_findings(problem: dict) -> list[dict]:
    """
    移した後の問題の設定の, 足りない答えと食い違いを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3 に移した後)

    Returns
    ----------
    found: list[dict]
        確認 (level, id, message) の並び. error, warning, info の順
    """
    # バージョン 1 の場所に残した知らない指標, 形の崩れと役割の数 (あれば
    # 他は確かめない), 答えの空, 筋道
    shape = check_v1(problem) + check_parts(problem)
    if shape:
        return shape
    if is_chained(problem):
        found = chained_check(problem)
        return found
    shape = check_shape(problem)
    if shape:
        return shape
    if uses_blocks(problem):
        found = check_blocks(problem)
        return found
    # 選べない作り方の案内は先頭 (古い答えでは, 学習しない作り方で問わ
    # なかった問いが空のまま残るので, 受け渡しの文の初めの 3 件に入れる)
    found: list[dict] = []
    if get_value(problem, "ml.use") is True:
        found += check_method(problem)
    found += check_missing(problem)
    found += check_issue(problem)
    found += check_guard(problem)
    if get_value(problem, "ml.use") is True:
        found += check_form(problem)
        found += check_compose(problem)
        found += check_environment(problem)
        found += check_captures(problem)
        if is_column_part(problem):
            found += check_task(problem)
            found += check_columns(problem)
            found += check_unit(problem)
            found += check_information(problem)
            found += check_decision(problem)
        found += check_text_column(problem)
        if is_rank_part(problem):
            found += check_rank(problem)
        if is_group_part(problem):
            found += check_group(problem)
        if is_anomaly_part(problem):
            found += check_anomaly(problem)
        if is_uplift_part(problem):
            found += check_uplift(problem)
        if is_price_part(problem):
            found += check_price(problem)
        if is_demand_part(problem):
            found += check_demand(problem)
        found += check_part(problem)
        found += check_source(problem)
        found += check_policy_guards(problem)
        found += check_evaluation(problem)
        found += check_consumer(problem)
        found += check_terms(problem)
    found = [item for level in ("error", "warning", "info")
             for item in found if item["level"] == level]

    return found


def check_blocks(problem: dict) -> list[dict]:
    """
    部品をつないで解く問題の, 足りないデータと設定の間違いを一覧にする関数

    6 項目の空きと, 部品がつながるかは check_reduction が確かめる

    Parameters
    ----------
    problem: dict
        問題の設定 (uses_blocks が真のもの)

    Returns
    ----------
    found: list[dict]
        確認 (error)
    """
    found = []
    if not is_answered(get_value(problem, "data.source")):
        found.append(finding("error", "data.source",
                             "手元のデータをまだ入れていません"))
    fault = settings_fault(problem.get(BLOCKS_KEY))
    if fault:
        found.append(finding("error", BLOCKS_KEY, fault))

    return found


def check_keys(problem: dict) -> list[dict]:
    """
    書き間違えた項目と, 選択肢に無い値を一覧にする関数

    手で書いたファイルの書き間違いを見つけるための確認. 画面で答えた
    問題も同じ確認を通す. 読み込みは止めない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3 に移した後)

    Returns
    ----------
    found: list[dict]
        確認 (warning). 知らない項目, 選択肢に無い値, 知らない段の型,
        帰着の 6 項目の形の間違いの順
    """
    # 知らない項目, 選択肢に無い値, 段の型
    found = unknown_keys(problem, "", KNOWN_KEYS, "")
    found += unknown_choices(problem)
    found += unknown_types(problem)

    # 帰着の 6 項目の形 (人が読む文なので, 書き間違えても書き出しは止めない)
    written = problem.get(REDUCTION_KEY)
    fault = "" if written is None else reduction_fault(written)
    if fault:
        found.append(finding("warning", REDUCTION_KEY, fault))

    return found


def check_reduction(problem: dict) -> list[dict]:
    """
    帰着の 6 項目の, まだ決まっていない所を一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3 に移した後)

    Returns
    ----------
    found: list[dict]
        確認 (場所は reduction.solved の形. 6 項目が無いか, 読めなければ空)
    """
    if not worded_keys(problem):
        return []

    # 段に分けた問題は, 段ごとに空の問いを集める
    parts = [part_problem(problem, index)
             for index in range(len(parts_of(problem)))
             ] if is_chained(problem) else [problem]
    missing = {item["id"] for part in parts for item in missing_answers(part)}
    found = [finding(gap["level"], f"{REDUCTION_KEY}.{gap['item']}",
                     gap["message"])
             for gap in open_gaps(problem, missing)]

    return found


def unknown_keys(node: Any, prefix: str, known: set, place: str) -> list[dict]:
    """
    辞書をたどって, 知らない項目の場所を一覧にする関数

    知っている項目の場所 (問いと問いでない項目) に当たればその下は見ない.
    知っている場所の途中ならその下をたどる. 段の並び (ml.parts) は段ごとに
    PART_KNOWN_KEYS でたどる

    Parameters
    ----------
    node: Any
        たどる辞書 (辞書でなければ何もしない)
    prefix: str
        node の場所 (known の中の場所. 一番上は空)
    known: set
        知っている項目の場所
    place: str
        確認の場所の頭 (段の中なら ml.parts.<番号>.)

    Returns
    ----------
    found: list[dict]
        確認 (warning)
    """
    # 辞書の項目ごとに, 知っている場所, 途中の場所, 知らない場所
    found: list[dict] = []
    if not isinstance(node, dict):
        return found
    for name, value in node.items():
        key = f"{prefix}.{name}" if prefix else str(name)
        if not place and key == "ml.parts":
            parts = value if isinstance(value, list) else []
            inner = PART_KNOWN_KEYS if len(parts) > 1 else (
                SINGLE_PART_KNOWN_KEYS
            )
            for index, part in enumerate(parts):
                found += unknown_keys(part, "", inner, f"ml.parts.{index}.")
        elif key in known:
            pass
        elif any(item.startswith(f"{key}.") for item in known):
            found += unknown_keys(value, key, known, place)
        elif place and key in CHAINED_PART_KEYS:
            found.append(finding("warning", place + key,
                                 single_part_text(place + key, key)))
        else:
            found.append(finding("warning", place + key,
                                 unknown_key_text(name, prefix, known,
                                                  place)))

    return found


def unknown_key_text(name: Any, prefix: str, known: set, place: str) -> str:
    """
    知らない項目の確認の文を返す関数

    同じ場所の知っている項目に似た名前があれば, その名前も添える

    Parameters
    ----------
    name: Any
        知らない項目の名前
    prefix: str
        項目のある場所 (known の中の場所. 一番上は空)
    known: set
        知っている項目の場所
    place: str
        確認の場所の頭 (段の中なら ml.parts.<番号>.)

    Returns
    ----------
    text: str
        確認の文
    """
    # 同じ場所の知っている項目の名前から, 似た名前を 1 つ
    head = f"{prefix}." if prefix else ""
    siblings = sorted({item[len(head):].split(".")[0] for item in known
                       if item.startswith(head)})
    close = difflib.get_close_matches(str(name), siblings, n=1)
    text = f"{place}{head}{name} は知らない項目なので使いません。"
    if close:
        text += f"{place}{head}{close[0]} の書き間違いなら直してください"
    else:
        text += "書き間違いなら直してください"

    return text


def single_part_text(key: str, name: str) -> str:
    """
    段が 1 つの問題の段の中に, 段に分けた問題だけの項目を書いたときの
    確認の文を返す関数

    Parameters
    ----------
    key: str
        項目の場所 (ml.parts.0.data など)
    name: str
        段の中の項目の名前 (CHAINED_PART_KEYS の 1 つ)

    Returns
    ----------
    text: str
        確認の文 (どこに書けばよいか)
    """
    # 記録と使える情報は直下, つなぎは段に分けてから, 比べる相手は
    # action.current
    text = f"{key} は使いません。段が 1 つなら、{name} は問題の直下に書いて"
    text += "ください"
    if name == "from":
        text = (f"{key} は使いません。前の段とのつなぎは段に分けた問題の "
                "2 段目から書きます")
    elif name == "uses":
        text = (f"{key} は使いません。ほかの段から受け取るものは段に分けた"
                "問題で書きます")
    elif name == PART_CURRENT:
        text = (f"{key} は使いません。段が 1 つなら、比べる相手は "
                "action.current に書いてください")

    return text


def unknown_choices(problem: dict) -> list[dict]:
    """
    選ぶ問いの答えのうち, 選択肢に無い値を一覧にする関数

    選択肢は今の答えで絞る前の全ての選択肢と比べる

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (warning)
    """
    # 段の問いは段ごとに
    found: list[dict] = []
    count = len(parts_of(problem))
    for question in QUESTIONS:
        # 選択肢をデータから作る問いの答えは, goals_fault で確かめる
        if question["kind"] == "choices" and question["choices"]:
            found += misspelled_choices(problem, question, count)
        # 選択肢をデータから作る問いは, その問いの確認が見る
        if question["kind"] != "choice" or not question["choices"]:
            continue
        values = [item["value"] for item in question["choices"]]
        key = question["id"]
        keys = [key]
        if key.startswith(f"{PART}."):
            keys = [part_key(index, key) for index in range(count)]
        for place in keys:
            value = get_value(problem, place)
            if value is None or value in values:
                continue
            found.append(finding(
                "warning", place,
                f"{place} の {value} は選べる値にありません。"
                f"{'、'.join(dict.fromkeys(str(item) for item in values))}"
                " のどれかにしてください"
            ))

    return found


def misspelled_choices(
    problem: dict, question: dict, count: int
) -> list[dict]:
    """
    複数選ぶ問いの答えのうち, 選択肢の値の書き間違いに見えるものを一覧に
    する関数

    Parameters
    ----------
    problem: dict
        問題の設定
    question: dict
        複数選ぶ問い
    count: int
        段の数

    Returns
    ----------
    found: list[dict]
        確認 (warning. 選択肢に無い文は自分の言葉の答えなので伝えない)
    """
    # 段の問いは段ごと. 英数字だけの答えを値の書き間違いとみなす
    values = [item["value"] for item in question["choices"]]
    key = question["id"]
    keys = [part_key(index, key) for index in range(count)] if (
        key.startswith(f"{PART}.")
    ) else [key]
    found: list[dict] = []
    for place in keys:
        answers = get_value(problem, place)
        for value in answers if isinstance(answers, list) else []:
            if not isinstance(value, str) or value in values or (
                VALUE_NAME.fullmatch(value) is None
            ):
                continue
            found.append(finding(
                "warning", place,
                f"{place} の {value} は選択肢の値ではないので、自分の言葉の"
                "答えとして扱います。書き間違いなら、"
                f"{'、'.join(values)} のどれかに直してください"
            ))

    return found


def unknown_types(problem: dict) -> list[dict]:
    """
    段に書いた型のうち, 知らない型を一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認 (warning)
    """
    # 段の中の type (manual は 1 つずつ答える形)
    found: list[dict] = []
    parts = parts_of(problem)
    names = "、".join([*TYPES_BY_VALUE, MANUAL])
    for index, part in enumerate(parts):
        value = part.get(PART_TYPE) if isinstance(part, dict) else None
        key = f"ml.parts.{index}.{PART_TYPE}"
        if value is None or value == MANUAL:
            continue
        if not isinstance(value, str) or value not in TYPES_BY_VALUE:
            found.append(finding(
                "warning", key,
                f"{key} の {value} は知らない型なので、型の答えは入りません。"
                f"{names} のどれかにしてください"
            ))

    return found


def is_exportable(key: str) -> bool:
    """
    項目の場所の error が, 骨組みを組めるものかを返す関数

    Parameters
    ----------
    key: str
        項目の場所

    Returns
    ----------
    exportable: bool
        EXPORTABLE_ERRORS のどれかと同じ場所か, その下の項目なら True
    """
    # 頭の文字だけで合わせない (action.decision と action.decisions など)
    exportable = any(key == head or key.startswith(f"{head}.")
                     for head in EXPORTABLE_ERRORS)

    return exportable


def split_errors(
    problem: dict, found: Optional[list[dict]] = None
) -> tuple[list[dict], list[dict]]:
    """
    確認の error を, 骨組みを組めないものと組めるものに分ける関数

    Parameters
    ----------
    problem: dict
        問題の設定
    found: Optional[list[dict]] = None
        同じ問題の設定の check の結果 (省くと求める)

    Returns
    ----------
    blocking: list[dict]
        骨組みを組めない error (受け渡しの値の形か, 学習のスクリプトの組み
        立てに使う答えのエラー. バージョン, 形の崩れ, 役割の数のエラーは全て)
    exportable: list[dict]
        骨組みを組める error (EXPORTABLE_ERRORS の項目の場所)
    """
    # バージョンと形のエラーがあれば, 他の確認をしていないので全てを組めないものに
    found = check(problem) if found is None else found
    errors = [item for item in found if item["level"] == "error"]
    if version_message(problem, ""):
        return errors, []
    upgraded = upgrade_problem(problem)
    if check_v1(upgraded) + check_parts(upgraded) + check_shape(upgraded):
        return errors, []
    blocking = [item for item in errors
                if not is_exportable(str(item["id"]))]
    exportable = [item for item in errors if item not in blocking]

    return blocking, exportable


def is_column_part(problem: dict) -> bool:
    """
    役割が列の予測 (予測で, 正解の種類が表の列) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    column: bool
        列の予測か
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外)
    column = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") == "column"
    )

    return column


def is_items_part(problem: dict) -> bool:
    """
    役割がファイルの組 (予測で, 正解の種類が画像の領域か点群) かを
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    items: bool
        ファイルの組の役割か
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外)
    items = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") in ITEMS_KINDS
    )

    return items


def location_message(problem: dict, key: str) -> Optional[str]:
    """
    手元のデータ (data) と, その場所 (data.source か data.origin) の型の
    エラーメッセージを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        data, data.source か data.origin

    Returns
    ----------
    message: Optional[str]
        data が辞書でない場合と, 場所が文字でない場合のエラーメッセージ (無いか
        合っていれば None)
    """
    # 手で書いたファイルで, data が辞書でない (場所と読み方を持てない) 場合
    if key == "data":
        value = problem.get("data") if isinstance(problem, dict) else None
        message = None
        if value is not None and not isinstance(value, dict):
            message = ("手元のデータの項目は場所と読み方の組 (辞書) で"
                       f"書いてください (今は {value!r})")
        return message

    # 手で書いたファイルで数や並びになった場所 (Path にできない)
    value = get_value(problem, key)
    message = None
    if value is not None and not isinstance(value, str):
        name = "元のデータの場所" if key == "data.origin" else "データの場所"
        message = (f"{name}はファイルかフォルダの場所を文字で書いて"
                   f"ください (今は {value!r})")

    return message


def choice_label(
    choices: list[dict], value: Any, problem: Optional[dict] = None,
    short: bool = False
) -> str:
    """
    選択肢の値を, 画面の選択肢と同じ言葉にする関数 (エラーメッセージのため)

    Parameters
    ----------
    choices: list[dict]
        選択肢 (value と label)
    value: Any
        値
    problem: Optional[dict] = None
        問題の設定 (渡すと, 同じ値の選択肢から今の答えに合うものを選ぶ.
        指標の loss のように同じ値が 2 つあるため)
    short: bool = False
        説明の括弧の前だけにするか (役割の名前など)

    Returns
    ----------
    label: str
        「」で囲んだ選択肢の言葉 (選択肢に無ければ値のまま)
    """
    # 今の答えに合う選択肢を先に, 無ければ同じ値の最初の選択肢
    same = [item for item in choices if item["value"] == value]
    fitting = [item for item in same
               if problem is not None and choice_fits(problem, item)]
    item = (fitting or same or [None])[0]
    if item is None:
        label = f"「{value}」"
        return label
    text = item["label"].split(" (")[0] if short else item["label"]
    label = f"「{text}」"

    return label


def is_generate_part(problem: dict) -> bool:
    """
    役割が条件の無い生成 (生成で, 正解の種類が画像か表) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    generate: bool
        画像か表の生成の役割か (出力の形は問わない. 骨組みの書き出しが
        正解の種類と同じかを確かめる)
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外)
    generate = active_value(problem, f"{PART}.role") == "generate" and (
        active_value(problem, f"{PART}.target.kind") in GENERATE_KINDS
    )

    return generate


def is_policy_part(problem: dict) -> bool:
    """
    役割が強化学習 (効果の見積もりで, 方策と答えた) かを
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    policy: bool
        方策の役割か
    """
    # 役割と方策かの答え (要らない問いの古い答えは除外)
    policy = active_value(problem, f"{PART}.role") == "effect" and (
        active_value(problem, f"{PART}.autonomous") is True
    )

    return policy


def is_rank_part(problem: dict) -> bool:
    """
    役割が学習して並べる (ランキング) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    rank: bool
        ランキングの骨組みを書き出す役割か (出力の形は問わない. 骨組みの
        書き出しが順位かを確かめる)
    """
    # 役割の答え (要らない問いの古い答えは除外)
    rank = active_value(problem, f"{PART}.role") == "rank"

    return rank


def check_rank(problem: dict) -> list[dict]:
    """
    ランキングの反応の表の列と, 並べる件数を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. ランキングで学習する)

    Returns
    ----------
    found: list[dict]
        確認 (使えるデータの列に無い列, 同じ列を 2 つに答えた, 件数が
        1 以上の整数でない, は error)
    """
    # 列を答え直した後の古い名前と, 同じ列の答え
    found: list[dict] = []
    columns = active_value(problem, "information.columns") or []
    chosen: dict = {}
    for key in RANK_COLUMNS:
        name = active_value(problem, key)
        if not name:
            continue
        if columns and name not in columns:
            found.append(finding("error", key,
                                 f"{name} は使えるデータの列にありません"))
        elif name in chosen:
            found.append(finding(
                "error", key,
                f"{name} は{RANK_TITLES[chosen[name]]}と同じ列です。ユーザー、"
                "アイテム、時刻、反応の強さ、表示だけのフラグ、提示は別の列にして"
                "ください"
            ))
        else:
            chosen[name] = key

    # 並べる件数 (Recall@K と NDCG の K) は 1 以上の整数
    k = active_value(problem, f"{PART}.rank.k")
    if k is not None and (
        isinstance(k, bool) or not isinstance(k, (int, float))
        or not float(k).is_integer() or k < 1
    ):
        found.append(finding("error", f"{PART}.rank.k",
                             "並べる件数は 1 以上の整数にしてください"))

    return found


def is_group_part(problem: dict) -> bool:
    """
    役割が学習してまとめる (クラスタリング) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    group: bool
        群分けの骨組みを書き出す役割か (出力の形は問わない. 骨組みの
        書き出しが群かを確かめる)
    """
    # 役割の答え (要らない問いの古い答えは除外)
    group = active_value(problem, f"{PART}.role") == "group"

    return group


def check_group(problem: dict) -> list[dict]:
    """
    群を作る列, 行を見分ける列と, 群の数を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. クラスタリングで学習する)

    Returns
    ----------
    found: list[dict]
        確認 (使えるデータの列に無い列, 群を作る列と同じ行を見分ける列,
        決まった名前の群を作る列と行を見分ける列, 群の数が 2 以上の整数で
        ない, は error)
    """
    # 列を答え直した後の古い名前 (使えるデータの列の一覧が無ければ見ない)
    found: list[dict] = []
    columns = active_value(problem, "information.columns") or []
    used = active_value(problem, f"{PART}.group.columns") or []
    missing = [name for name in used if columns and name not in columns]
    if missing:
        found.append(finding(
            "error", f"{PART}.group.columns",
            f"{'、'.join(missing)} は使えるデータの列にありません"
        ))
    taken = [name for name in used if name in GROUP_TAKEN]
    if taken:
        found.append(finding(
            "error", f"{PART}.group.columns",
            f"グループ分けに使う列 {'、'.join(taken)} はグループの要約か 1 件のキー ("
            f"{'、'.join(GROUP_TAKEN)}) と同じ名前です。名前を変えた列を"
            "作ってから選んでください"
        ))
    key = f"{PART}.group.id"
    name = active_value(problem, key)
    if name and columns and name not in columns:
        found.append(finding("error", key,
                             f"{name} は使えるデータの列にありません"))
    elif name and name in used:
        found.append(finding(
            "error", key,
            f"{name} はグループ分けに使う列にもあります。行を見分ける列はグループを"
            "作るのに使わないので、どちらかから外してください"
        ))
    if name in GROUP_ASSIGNED:
        found.append(finding(
            "error", key,
            f"行を見分ける列 {name} はグループの割り当ての表の列 ("
            f"{'、'.join(GROUP_ASSIGNED)}) と同じ名前です。名前を変えた列を"
            "作ってから選んでください"
        ))
    found += check_group_k(problem)

    return found


def check_group_k(problem: dict) -> list[dict]:
    """
    群の数を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. まとめる)

    Returns
    ----------
    found: list[dict]
        確認 (群の数が 2 以上の整数でない, は error)
    """
    # 群の数は 2 以上の整数
    found: list[dict] = []
    k = active_value(problem, f"{PART}.group.k")
    if k is not None and (
        isinstance(k, bool) or not isinstance(k, (int, float))
        or not float(k).is_integer() or k < 2
    ):
        found.append(finding("error", f"{PART}.group.k",
                             "グループの数は 2 以上の整数にしてください"))

    return found


def is_anomaly_part(problem: dict) -> bool:
    """
    役割が異常の検知 (予測で, 正解の種類が異常) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    anomaly: bool
        異常の検知の骨組みを書き出す役割か (出力の形は問わない. 確認
        と骨組みの書き出しが度合いかを確かめる)
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外)
    anomaly = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") == "anomaly"
    )

    return anomaly


def check_anomaly(problem: dict) -> list[dict]:
    """
    異常の検知の正解の出どころ, 出力の形, 列と回せる件数の上限を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 異常の検知)

    Returns
    ----------
    found: list[dict]
        確認 (下の決まりに当たるものは全て error)
    """
    # 正解は無いか少しだけ, 出力の形は値 (行ごとの度合い)
    found: list[dict] = []
    source = active_value(problem, f"{PART}.target.source")
    if source not in (None, "none", "few"):
        found.append(finding(
            "error", f"{PART}.target.source",
            "正解の種類が異常なので、正解の出どころは"
            f"{choice_label(TARGET_SOURCES, 'none')}か"
            f"{choice_label(TARGET_SOURCES, 'few')}にしてください (正解が多く"
            "あるなら、正解の種類を表の列にして分類で学びます)"
        ))
    output = active_value(problem, f"{PART}.output")
    if output not in (None, "value"):
        found.append(finding(
            "error", f"{PART}.output",
            "正解の種類が異常なので、出力の形は"
            f"{choice_label(OUTPUTS, 'value')} (行ごとの異常スコア) にして"
            "ください (今は"
            f"{choice_label(OUTPUTS, output)})"
        ))

    # 列を答え直した後の古い名前 (使えるデータの列の一覧が無ければ見ない)
    columns = active_value(problem, "information.columns") or []
    used = active_value(problem, f"{PART}.anomaly.columns") or []
    label = active_value(problem, f"{PART}.anomaly.label")
    key = active_value(problem, f"{PART}.anomaly.id")
    missing = [name for name in used if columns and name not in columns]
    if missing:
        found.append(finding(
            "error", f"{PART}.anomaly.columns",
            f"{'、'.join(missing)} は使えるデータの列にありません"
        ))
    for item, name in ((f"{PART}.anomaly.label", label),
                       (f"{PART}.anomaly.id", key)):
        if name and columns and name not in columns:
            found.append(finding("error", item,
                                 f"{name} は使えるデータの列にありません"))
        elif name and name in used:
            found.append(finding(
                "error", item,
                f"{name} は異常スコアに使う列にもあります。正解の列と行の id の"
                "列は異常スコアに使いません"
            ))
    if label and key and label == key:
        found.append(finding("error", f"{PART}.anomaly.id",
                             f"{key} は異常の正解の列と同じです。行の id の"
                             "列は別の列にしてください"))
    if key and key in ANOMALY_ASSIGNED:
        found.append(finding(
            "error", f"{PART}.anomaly.id",
            f"行の id の列 {key} は行ごとの異常スコアの表の列 ("
            f"{'、'.join(ANOMALY_ASSIGNED)}) と同じ名前です。名前を変えた"
            "列を作ってから選んでください"
        ))
    if not key and "row_id" in columns:
        found.append(finding(
            "error", f"{PART}.anomaly.id",
            "使えるデータの列に row_id があります。データの分析の段階は行の"
            "位置を row_id の列にするので、行の id の列を答えてください"
        ))

    # 回せる件数の上限 (人が 1 回に確認する件数) は 1 以上の整数
    capacity = active_value(problem, f"{PART}.anomaly.capacity")
    if capacity is not None and (
        isinstance(capacity, bool) or not isinstance(capacity, (int, float))
        or not math.isfinite(capacity) or not float(capacity).is_integer()
        or capacity < 1
    ):
        found.append(finding(
            "error", f"{PART}.anomaly.capacity",
            f"{DECISION_FIELD_NAMES['capacity']}は 1 以上の整数にしてください"
        ))

    return found


def is_uplift_part(problem: dict) -> bool:
    """
    役割が効果の見積もり (効果の見積もりで, 方策でなく, 今ある記録から
    効果を見積もる) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    uplift: bool
        効果の見積もりの骨組みを書き出す役割か
    """
    # 記録で変えたものが値段でない, 今ある記録から学ぶ役割
    uplift = is_logged_part(problem) and (
        active_value(problem, f"{PART}.varied") != "price"
    )

    return uplift


def is_logged_part(problem: dict) -> bool:
    """
    役割が, 効果の見積もりで方策でなく今ある記録から学ぶかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    logged: bool
        効果の見積もりか価格の最適化か
    """
    # 役割, 方策か, 集め方の答え (要らない問いの古い答えは除外)
    logged = active_value(problem, f"{PART}.role") == "effect" and (
        active_value(problem, f"{PART}.autonomous") is not True
        and active_value(problem, f"{PART}.collect") == "log"
    )

    return logged


def is_price_part(problem: dict) -> bool:
    """
    役割が価格の最適化 (今ある記録から学び, 記録で変えたものが
    値段) かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    price: bool
        価格の最適化の骨組みを書き出す役割か
    """
    # 記録で変えたものが値段の, 今ある記録から学ぶ役割
    price = is_logged_part(problem) and (
        active_value(problem, f"{PART}.varied") == "price"
    )

    return price


def check_uplift(problem: dict) -> list[dict]:
    """
    効果の見積もりの正解の出どころ, 列, 上位の割合, 配る判断と指標を確かめる
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 効果の見積もり)

    Returns
    ----------
    found: list[dict]
        確認 (下の決まりに当たるものは全て error)
    """
    # 正解は介入の記録 (処置と結果の組)
    found: list[dict] = []
    source = active_value(problem, f"{PART}.target.source")
    if source not in (None, "intervention"):
        found.append(finding(
            "error", f"{PART}.target.source",
            "今ある記録から効果を見積もるので、正解の出どころは"
            f"{choice_label(TARGET_SOURCES, 'intervention')}にしてください "
            "(処置の列と結果の列がある表)"
        ))

    # 列を答え直した後の古い名前と, 処置, 結果, 行の id の列の重なり
    found += uplift_columns(problem)

    # 上位の割合は 0 より大きく 1 以下
    k = active_value(problem, f"{PART}.uplift.k")
    if k is not None and (
        isinstance(k, bool) or not isinstance(k, (int, float))
        or not math.isfinite(k) or not 0 < k <= 1
    ):
        found.append(finding(
            "error", f"{PART}.uplift.k",
            "評価で見る上位の割合 K は 0 より大きく 1 以下の数にしてください "
            "(3 割なら 0.3)"
        ))

    # 配る判断の型と, 配る数の上限 (1 以上の整数)
    found += treat_findings(problem)

    # 方策の報酬は環境の評価のエピソードの値で, 記録からは数えない値
    if active_value(problem, f"{PART}.evaluation.metric") == "reward":
        found.append(finding(
            "error", f"{PART}.evaluation.metric",
            f"{choice_label(METRICS, 'reward')}は方策の指標です。今ある"
            f"記録から効果を見積もるなら{choice_label(METRICS, 'qini')}か"
            " loss にしてください"
        ))

    return found


def treat_findings(problem: dict) -> list[dict]:
    """
    効果の見積もりの, 配る判断の型と配る数の上限を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 効果の見積もり)

    Returns
    ----------
    found: list[dict]
        確認 (配る判断でない, 配る数の上限が 1 以上の整数でない, 書けない
        項目. どれも error)
    """
    # 型と上限 (型は配る判断だけ. 上限に列の名前は書けない)
    found: list[dict] = []
    decision = active_value(problem, "action.decision")
    if not isinstance(decision, dict):
        return found
    if decision.get("type") != "treat":
        found.append(finding(
            "error", "action.decision",
            f"効果の見積もりの判断は「{DECISION_NAMES['treat']}」(treat) に"
            "してください (効果の高い順に配る数の上限まで配る)"
        ))
        return found
    budget = decision.get("budget")
    if budget is None:
        found.append(finding(
            "error", "action.decision",
            f"{DECISION_NAMES['treat']}判断の budget (配る数の上限) を書いて"
            "ください"
        ))
    elif (isinstance(budget, bool) or not isinstance(budget, (int, float))
          or not math.isfinite(budget) or not float(budget).is_integer()
          or budget < 1):
        found.append(finding(
            "error", "action.decision",
            "配る数の上限 (budget) は 1 以上の整数にしてください"
        ))
    found += option_findings(decision)

    return found


def uplift_columns(problem: dict) -> list[dict]:
    """
    効果の見積もりの列の答えを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 効果の見積もり)

    Returns
    ----------
    found: list[dict]
        確認 (使えるデータの列に無い, 見積もりに使う列と重なる, 処置,
        結果, 行の id の列が同じ, 行の id の列の名前の決まり. どれも error)
    """
    # 使えるデータの列の一覧が無いときの, 列に無いかの確認の省略
    found: list[dict] = []
    columns = active_value(problem, "information.columns") or []
    used = active_value(problem, f"{PART}.uplift.columns") or []
    missing = [name for name in used if columns and name not in columns]
    if missing:
        found.append(finding(
            "error", f"{PART}.uplift.columns",
            f"{'、'.join(missing)} は使えるデータの列にありません"
        ))
    named: dict[str, str] = {}
    for item, title in UPLIFT_COLUMNS.items():
        name = active_value(problem, item)
        if not name:
            continue
        if columns and name not in columns:
            found.append(finding("error", item,
                                 f"{name} は使えるデータの列にありません"))
        elif name in used:
            found.append(finding(
                "error", item,
                f"{name} は効果の見積もりに使う列にもあります。{title}は"
                "見積もりに使いません"
            ))
        same = [key for key, value in named.items() if value == name]
        if same:
            found.append(finding(
                "error", item,
                f"{name} は{UPLIFT_COLUMNS[same[0]]}と同じです。別の列にして"
                "ください"
            ))
        named[item] = name

    # 行の id の列の名前 (行ごとの効果の表の他の列と, ML-EDA の行の位置)
    key = active_value(problem, f"{PART}.uplift.id")
    if key and key in UPLIFT_ASSIGNED:
        found.append(finding(
            "error", f"{PART}.uplift.id",
            f"行の id の列 {key} は行ごとの効果の表の列 ("
            f"{'、'.join(UPLIFT_ASSIGNED)}) と同じ名前です。名前を変えた"
            "列を作ってから選んでください"
        ))
    if not key and "row_id" in columns:
        found.append(finding(
            "error", f"{PART}.uplift.id",
            "使えるデータの列に row_id があります。データの分析の段階は行の"
            "位置を row_id の列にするので、行の id の列を答えてください"
        ))

    return found


def check_price(problem: dict) -> list[dict]:
    """
    価格の最適化の正解の出どころ, 列, 値段の判断と指標を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 価格の最適化)

    Returns
    ----------
    found: list[dict]
        確認 (候補が全て上限を超える場合だけ warning, 他は error)
    """
    # 正解は試しに値段を変えた記録 (値段と売れた数の組)
    found: list[dict] = []
    source = active_value(problem, f"{PART}.target.source")
    if source not in (None, "intervention"):
        found.append(finding(
            "error", f"{PART}.target.source",
            "試しに値段を変えた記録から学ぶので、正解の出どころは"
            f"{choice_label(TARGET_SOURCES, 'intervention')}にしてください "
            "(値段の列と販売数の列がある表)"
        ))

    # 列の答えと, 値段の判断の型, 候補, 上限
    found += price_columns(problem)
    found += price_findings(problem)

    # 方策の報酬は環境の評価のエピソードの値で, 記録からは数えない値
    if active_value(problem, f"{PART}.evaluation.metric") == "reward":
        found.append(finding(
            "error", f"{PART}.evaluation.metric",
            f"{choice_label(METRICS, 'reward')}は方策の指標です。価格の最適化"
            f"なら{choice_label(METRICS, 'mae')}か loss にしてください"
        ))

    return found


def price_columns(problem: dict) -> list[dict]:
    """
    価格の最適化の列の答えを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 価格の最適化)

    Returns
    ----------
    found: list[dict]
        確認 (使えるデータの列に無い, 予測に使う列と重なる, 列どうしが
        同じ, 商品の id と行の id の列の名前の決まり, ML-EDA の元の値段の
        列の名前. どれも error)
    """
    # 使えるデータの列の一覧が無いときの, 列に無いかの確認の省略
    found: list[dict] = []
    columns = active_value(problem, "information.columns") or []
    used = active_value(problem, f"{PART}.price.columns") or []
    missing = [name for name in used if columns and name not in columns]
    if missing:
        found.append(finding(
            "error", f"{PART}.price.columns",
            f"{'、'.join(missing)} は使えるデータの列にありません"
        ))
    named: dict[str, str] = {}
    for item, title in PRICE_COLUMNS.items():
        name = active_value(problem, item)
        if not name:
            continue
        if columns and name not in columns:
            found.append(finding("error", item,
                                 f"{name} は使えるデータの列にありません"))
        elif name in used:
            found.append(finding(
                "error", item,
                f"{name} は売れ行きの予測に使う列にもあります。{title}は予測に"
                "使う列に入れません (値段の列はテンプレートが入力の最後に足します)"
            ))
        same = [key for key, value in named.items() if value == name]
        if same:
            found.append(finding(
                "error", item,
                f"{name} は{PRICE_COLUMNS[same[0]]}と同じです。別の列にして"
                "ください"
            ))
        named[item] = name

    # 商品の id と行の id の列の名前 (商品ごとの選んだ値段の表の他の列と,
    # ML-EDA の行の位置と元の値段の列)
    for item in (f"{PART}.price.product", f"{PART}.price.id"):
        key = active_value(problem, item)
        if key and key in PRICE_ASSIGNED:
            found.append(finding(
                "error", item,
                f"{PRICE_COLUMNS[item]} {key} は商品ごとの選んだ値段の表の列 "
                f"({'、'.join(PRICE_ASSIGNED)}) と同じ名前です。名前を変えた"
                "列を作ってから選んでください"
            ))
    if not active_value(problem, f"{PART}.price.id") and "row_id" in columns:
        found.append(finding(
            "error", f"{PART}.price.id",
            "使えるデータの列に row_id があります。データの分析の段階は行の"
            "位置を row_id の列にするので、行の id の列を答えてください"
        ))
    if "price_raw" in columns:
        found.append(finding(
            "error", "information.columns",
            "使えるデータの列に price_raw があります。データの分析の段階は"
            "元の値段を price_raw の列に置くので、名前を変えた列を作って"
            "ください"
        ))

    return found


def price_findings(problem: dict) -> list[dict]:
    """
    価格の最適化の, 値段の判断の型, 候補と変える幅の上限を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 価格の最適化)

    Returns
    ----------
    found: list[dict]
        確認 (値段の判断でない, 候補か上限の形のエラー, 書けない項目は
        error. 今の値段の他の候補が全て上限を超える場合は warning)
    """
    # 型 (値段の判断だけ)
    found: list[dict] = []
    decision = active_value(problem, "action.decision")
    if not isinstance(decision, dict):
        return found
    name = DECISION_NAMES["price"]
    if decision.get("type") != "price":
        found.append(finding(
            "error", "action.decision",
            f"価格の最適化では、判断の型を「{name}」(price) にしてくださ"
            "い (商品ごとに、候補のうち上限を超えず利益が最も大きい値段を"
            "選ぶ)"
        ))
        return found

    # 候補は -1 より大きい数の並びで, 重ならず, 今の値段 (0) を含む
    candidates = decision.get("candidates")
    ratios = candidates if isinstance(candidates, list) else []
    numbers = all(is_finite_number(value) for value in ratios)
    if candidates is None:
        found.append(finding(
            "error", "action.decision",
            f"{name}判断の candidates (値段の候補の変える割合) を書いて"
            "ください"
        ))
    elif not ratios or not numbers or any(value <= -1 for value in ratios):
        found.append(finding(
            "error", "action.decision",
            "値段の候補 (candidates) は -1 より大きい数 (今の値段に対する"
            "変える割合。1 割上げるなら 0.1) の並びにしてください"
        ))
    elif len(set(ratios)) != len(ratios) or 0 not in ratios:
        found.append(finding(
            "error", "action.decision",
            "値段の候補 (candidates) は同じ割合を重ねず、今の値段 (割合 0) "
            "を含めてください"
        ))

    # 上限は 0 以上の数 (今の値段の他の候補が全て上限を超えると選べない)
    limit = decision.get("max_change")
    if limit is None:
        found.append(finding(
            "error", "action.decision",
            f"{name}判断の max_change (値段を変える幅の上限) を書いて"
            "ください"
        ))
    elif not is_finite_number(limit) or limit < 0:
        found.append(finding(
            "error", "action.decision",
            "値段を変える幅の上限 (max_change) は 0 以上の数 (変える割合の"
            "絶対値。1 割までなら 0.1) にしてください"
        ))
    elif ratios and numbers and not any(
        value != 0 and abs(value) <= limit for value in ratios
    ):
        found.append(finding(
            "warning", "action.decision",
            "今の値段の他の候補が全て値段を変える幅の上限を超えるので、いつも"
            "今の値段を選びます。上限の中の候補を足してください"
        ))
    found += option_findings(decision)

    return found


def is_finite_number(value: Any) -> bool:
    """
    値が真偽値でない有限の数かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    number: bool
        真偽値でない有限の数か
    """
    # 真偽値を除く数
    number = not isinstance(value, bool) and isinstance(
        value, (int, float)
    ) and math.isfinite(value)

    return number


def is_demand_part(problem: dict) -> bool:
    """
    役割が需要の予測と発注 (予測で, 正解の種類が先の期間の需要) かを
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    demand: bool
        需要の予測と発注の骨組みを書き出す役割か (出力の形は問わ
        ない. 確認と骨組みの書き出しが分布かを確かめる)
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除外)
    demand = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") == "demand"
    )

    return demand


def check_demand(problem: dict) -> list[dict]:
    """
    需要の予測と発注の正解の出どころ, 出力の形, 列, 期間, 水準と発注の
    判断を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注)

    Returns
    ----------
    found: list[dict]
        確認 (発注の数の上限が 0 の場合だけ warning, 他は error)
    """
    # 正解は記録の売れた数の列, 出力の形は分布 (分位点)
    found: list[dict] = []
    source = active_value(problem, f"{PART}.target.source")
    if source not in (None, "column"):
        found.append(finding(
            "error", f"{PART}.target.source",
            "日ごとの販売数の記録から予測期間の合計を学ぶので、正解の出どころ"
            f"は{choice_label(TARGET_SOURCES, 'column')}にしてください"
        ))
    output = active_value(problem, f"{PART}.output")
    if output not in (None, "distribution"):
        found.append(finding(
            "error", f"{PART}.output",
            "正解の種類が予測期間の需要なので、出力の形は"
            f"{choice_label(OUTPUTS, 'distribution')} (水準ごとの分位点) に"
            f"してください (今は{choice_label(OUTPUTS, output)})"
        ))

    # 列の答え, 先の期間の日数, 学ぶ水準と, 発注の判断
    found += demand_columns(problem)
    found += demand_periods(problem)
    found += order_findings(problem)

    return found


def demand_columns(problem: dict) -> list[dict]:
    """
    需要の予測と発注の列の答えを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注)

    Returns
    ----------
    found: list[dict]
        確認 (使えるデータの列に無い, 予測に使う列と重なる, 列どうしが
        同じ, 商品の id と日付の列の名前の決まり, ML-EDA の足す列の名前.
        どれも error)
    """
    # 使えるデータの列の一覧が無いときの, 列に無いかの確認の省略
    found: list[dict] = []
    columns = active_value(problem, "information.columns") or []
    used = active_value(problem, f"{PART}.demand.columns") or []
    missing = [name for name in used if columns and name not in columns]
    if missing:
        found.append(finding(
            "error", f"{PART}.demand.columns",
            f"{'、'.join(missing)} は使えるデータの列にありません"
        ))
    named: dict[str, str] = {}
    for item, title in DEMAND_COLUMNS.items():
        name = active_value(problem, item)
        if not name:
            continue
        if columns and name not in columns:
            found.append(finding("error", item,
                                 f"{name} は使えるデータの列にありません"))
        elif name in used:
            found.append(finding(
                "error", item,
                f"{name} は需要の予測に使う商品の特徴の列にもあります。{title}"
                "は予測に使う列に入れません (過去の販売数はデータの分析の"
                "段階でずらした列にします)"
            ))
        same = [key for key, value in named.items() if value == name]
        if same:
            found.append(finding(
                "error", item,
                f"{name} は{DEMAND_COLUMNS[same[0]]}と同じです。別の列にして"
                "ください"
            ))
        named[item] = name

    # 商品の id と日付の列の名前 (発注の数の表の他の列) と, ML-EDA の行の
    # 位置と先の期間と前の期間の合計の列
    for item in (f"{PART}.demand.product", f"{PART}.demand.date"):
        key = active_value(problem, item)
        if key and key in DEMAND_ASSIGNED:
            found.append(finding(
                "error", item,
                f"{DEMAND_COLUMNS[item]} {key} は発注の数の表の列 ("
                f"{'、'.join(DEMAND_ASSIGNED)}) と同じ名前です。名前を変えた"
                "列を作ってから選んでください"
            ))
    if not active_value(problem, f"{PART}.demand.id") and "row_id" in columns:
        found.append(finding(
            "error", f"{PART}.demand.id",
            "使えるデータの列に row_id があります。データの分析の段階は行の"
            "位置を row_id の列にするので、行の id の列を答えてください"
        ))
    taken = [name for name in DEMAND_TAKEN if name in columns]
    if taken:
        found.append(finding(
            "error", "information.columns",
            f"使えるデータの列に {'、'.join(taken)} があります。データの分析"
            "の段階は予測期間と前の期間の販売数の合計をこの名前の列に置く"
            "ので、名前を変えた列を作ってください"
        ))

    return found


def demand_periods(problem: dict) -> list[dict]:
    """
    需要の予測と発注の先の期間の日数と, 学ぶ分位点の水準を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注)

    Returns
    ----------
    found: list[dict]
        確認 (日数が 1 以上の整数でない, 水準が 0 より大きく 1 より小さい
        数でないか重なる. どれも error)
    """
    # 先の期間の日数は 1 以上の整数
    found: list[dict] = []
    horizon = active_value(problem, f"{PART}.demand.horizon")
    if horizon is not None and (
        not is_finite_number(horizon) or not float(horizon).is_integer()
        or horizon < 1
    ):
        found.append(finding(
            "error", f"{PART}.demand.horizon",
            "予測期間の日数は 1 以上の整数にしてください"
        ))

    # 水準は 0 より大きく 1 より小さい数の, 重ならない並び
    levels = active_value(problem, f"{PART}.demand.levels")
    if levels is None:
        return found
    if not isinstance(levels, list) or not levels or not all(
        is_finite_number(level) and 0 < level < 1 for level in levels
    ):
        found.append(finding(
            "error", f"{PART}.demand.levels",
            "学ぶ分位点の水準は 0 より大きく 1 より小さい数の並びにして"
            "ください (9 割の点なら 0.9)"
        ))
    elif len(set(levels)) != len(levels):
        found.append(finding(
            "error", f"{PART}.demand.levels",
            "学ぶ分位点の水準に同じ値が重なっています。1 つにしてください"
        ))

    return found


def order_findings(problem: dict) -> list[dict]:
    """
    需要の予測と発注の, 発注の判断の型, 損と上限を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注)

    Returns
    ----------
    found: list[dict]
        確認 (発注の判断でない, 損か上限の形のエラー, 書けない項目は
        error. 上限が 0 で何も発注しない場合は warning)
    """
    # 型 (発注の判断だけ)
    found: list[dict] = []
    decision = active_value(problem, "action.decision")
    if not isinstance(decision, dict):
        return found
    name = DECISION_NAMES["order"]
    if decision.get("type") != "order":
        found.append(finding(
            "error", "action.decision",
            f"需要の予測と発注では、判断の型を「{name}」(order) にして"
            "ください (商品ごとに、損の比から決まる水準の分位点から在庫を"
            "引き、上限の中で発注する)"
        ))
        return found

    # 2 つの損は商品 1 つあたりの正の数 (どちらかが 0 だと水準が 0 か 1
    # になり, 分位点で決まらない)
    for field, title in (("shortage_cost", "品切れの損"),
                         ("holding_cost", "売れ残りの損")):
        value = decision.get(field)
        if value is None:
            found.append(finding(
                "error", "action.decision",
                f"{name}判断の {field} ({title}) を書いてください"
            ))
        elif not is_finite_number(value) or value <= 0:
            found.append(finding(
                "error", "action.decision",
                f"{title} ({field}) は商品 1 つあたりの正の数にしてください "
                "(列の名前では書けません。全ての商品で同じ値)"
            ))

    # 上限は 0 以上の数 (0 なら何も発注しない)
    limit = decision.get("max_order")
    if limit is None:
        found.append(finding(
            "error", "action.decision",
            f"{name}判断の max_order (発注の数の上限) を書いてください"
        ))
    elif not is_finite_number(limit) or limit < 0:
        found.append(finding(
            "error", "action.decision",
            "発注の数の上限 (max_order) は 0 以上の数にしてください "
            "(ガードレール指標なので省けません)"
        ))
    elif limit < 1:
        found.append(finding(
            "warning", "action.decision",
            "発注の数の上限が 1 より小さいので、どの商品も発注しません。保管"
            "場所の上限を書いてください"
        ))
    found += option_findings(decision)

    return found


def check_v1(problem: dict) -> list[dict]:
    """
    バージョン 1 のファイルに書いた, 4 つの他の指標を確かめる関数

    バージョン 2 へ移すとき, 4 つの他の指標は移さずバージョン 1 の場所に残す

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認 (バージョン 1 の場所に残った指標は error)
    """
    # その他と, バージョン 2 で足した指標はバージョン 1 では知らない指標
    found: list[dict] = []
    stale = problem.get("evaluation")
    metric = stale.get("metric") if isinstance(stale, dict) else None
    if metric in V1_METRICS:
        found.append(finding(
            "error", f"{PART}.evaluation.metric",
            f"evaluation.metric の {metric} はバージョン 1 の場所です。バージョン 2 では最良"
            "を選ぶ指標を ml.parts.0.evaluation に書いてください"
        ))
    elif metric is not None:
        found.append(finding(
            "error", f"{PART}.evaluation.metric",
            f"evaluation.metric の {metric} は知らない指標です (バージョン 1 のファ"
            f"イルで書けるのは {'、'.join(V1_METRICS)}。バージョン 2 では "
            "ml.parts.0.evaluation に書く)"
        ))

    return found


def check_parts(problem: dict) -> list[dict]:
    """
    役割の並びの形と数を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認 (並びでない, 辞書でない, 段の形の崩れは error)
    """
    # 段が 2 つ以上なら段の形, 1 つならつなぎが無いこと
    found: list[dict] = []
    parts = get_value(problem, "ml.parts")
    if parts is None:
        return found
    if not isinstance(parts, list) or not all(
        isinstance(part, dict) for part in parts
    ):
        found.append(finding("error", "ml.parts",
                             "ml.parts は役割の辞書の並びにしてください"))
    elif len(parts) > 1:
        found += chain_shape(problem)
    else:
        found += [
            finding("error", key, f"{key} は段が 2 つ以上のときだけ書けます。"
                    "段が 1 つなら消してください。")
            for key in ("ml.parts.0.from", "action.part")
            if get_value(problem, key) is not None
        ]
        found += [
            finding("error", key, f"{key} は辞書にしてください")
            for key in PART_DICTS
            if get_value(problem, key) is not None
            and not isinstance(get_value(problem, key), dict)
        ]

    return found


def check_method(problem: dict) -> list[dict]:
    """
    古い問題の設定に残った, 選べない作り方 (学習しない作り方) の答えを
    確かめる関数

    答えは読めるまま残し, 別の作り方に読み替えない. 作り方を選び直す
    までは書き出せない (テンプレートの型の判定も同じ文で止める)

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認 (選べない作り方なら error 1 件)
    """
    # 選べない作り方の答えだけ
    found: list[dict] = []
    message = retired_method_message(problem)
    if message is not None:
        found.append(finding("error", f"{PART}.method", message))

    return found


def retired_method_message(problem: dict) -> Optional[str]:
    """
    作り方の答えが選べない作り方なら, 選び直すよう伝える文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    message: Optional[str]
        選び直すよう伝える文 (選べる作り方か, 答えていなければ None)
    """
    # 規則は使わない出口か比べる相手へ. 学習済みのモデルは列の予測と部品の
    # 組 (文, 時間の区間) なら重みを元に学ぶ作り方へ, 他の型は今書き出せる
    # 一から学習へ案内. 部品の組の学習済みのモデルはデータの分析の段階の
    # 前処理の手順で選ぶ
    method = active_value(problem, f"{PART}.method")
    if method not in RETIRED_METHODS:
        return None
    message = (f"作り方の「{METHOD_NAMES[method]}」は選べなくなりました。"
               "今の作り方の選択肢はどれも学習する作り方です。作り方を"
               "選び直してください。")
    if method == "rule":
        message += ("規則で足りると分かっているなら、「機械学習を使いますか」"
                    "を「いいえ」にしてください。規則と学習を比べたいなら、"
                    "規則を「機械学習を使わない比べる相手」に書いて"
                    "ください。")
    elif is_column_part(problem):
        message += ("学習済みのモデルを使うなら、その重みを元に学ぶ作り方 "
                    f"({BASED_TEXT}) を選んでください。学習済みのモデルは"
                    "モデルの作成・選定の段階で選びます。ここで答えた学習済みの"
                    "モデルの出どころ、名前、重みは使いません。")
    elif assembly_output(
        active_value(problem, f"{PART}.role"),
        active_value(problem, f"{PART}.output"),
        active_value(problem, f"{PART}.target.kind"),
        content_kind_of(problem)
    ) is not None:
        message += ("学習済みのモデルを使うなら、その重みを元に学ぶ作り方 "
                    f"({BASED_TEXT}) を選んでください。学習済みのモデルは"
                    "データの分析の段階で前処理の手順と一緒に選びます。"
                    "ここで答えた学習済みのモデルの出どころ、名前、重みは"
                    "使いません。")
    else:
        message += ("この役割で今書き出せるのは"
                    f"「{METHOD_NAMES['scratch']}」だけです。"
                    "ここで答えた学習済みのモデルの出どころ、名前、重みは"
                    "使いません。")

    return message


def check_part(problem: dict) -> list[dict]:
    """
    役割と, 出力の形, 正解の種類, 座標系, タスクの食い違いを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 役割か入れたデータの種類に合わない出力の形, 正解の種類, 座標系
    # (選択肢に無い値)
    found: list[dict] = []
    for key, choices in ((f"{PART}.output", OUTPUTS),
                         (f"{PART}.target.kind", TARGET_KINDS),
                         (f"{PART}.target.frame", COORDINATE_FRAMES)):
        value = active_value(problem, key)
        choice = next((item for item in choices if item["value"] == value),
                      None)
        if choice is None or choice_fits(problem, choice):
            continue
        if not input_fits(problem, choice):
            # 座標系は当てる物ではないので, 選べないことだけを伝える
            fitting = "か".join(INPUT_NAMES[name]
                               for name in choice["inputs"])
            given = INPUT_NAMES[input_kind_of(problem)]
            reason = ("では選べません" if choices is COORDINATE_FRAMES
                      else "からは当てられません")
            found.append(finding(
                "error", key,
                f"{choice_label(choices, value, short=True)}は入れた"
                f"データ ({given}) {reason}。{fitting}のデータを入れた"
                "ときに選べます"
            ))
            continue
        role = get_value(problem, f"{PART}.role")
        found.append(finding(
            "error", key,
            f"{choice_label(choices, value)}は役割"
            f"{choice_label(ROLES, role, short=True)}に合いません"
        ))

    # 環境の登録名の形 (学習の段階で Gymnasium に渡すため)
    env_id = env_id_of(problem)
    if env_id is not None and not ENV_ID.fullmatch(env_id):
        found.append(finding(
            "error", f"{PART}.env_id",
            f"環境の登録名 {env_id} は Gymnasium の登録名の形 (CartPole-v1、"
            "ALE/Pong-v5 など。英数字と _ . -。前に名前空間の namespace/ と、"
            "読み込むモジュールの module: を付けてよい) で書いてください"
        ))

    # 列の予測の正解の種類と出力の形 (表の列はクラスか値か分布)
    task = active_value(problem, f"{PART}.task")
    output = active_value(problem, f"{PART}.output")
    if is_column_part(problem) and output not in (
        None, *COLUMN_OUTPUTS
    ):
        hint = COLUMN_HINTS.get(output)
        found.append(finding(
            "error", f"{PART}.output",
            "正解の種類が表の列なので、出力の形は "
            + "".join(choice_label(OUTPUTS, name) for name in COLUMN_OUTPUTS)
            + f"のどれかにしてください (今は{choice_label(OUTPUTS, output)})"
            + ("" if hint is None else f"。{hint}")
        ))

    # 列の予測のタスクと出力の形
    if task == "classification" and output not in (None, "class"):
        found.append(finding("warning", f"{PART}.output",
                             "分類なのに、出力の形がクラスではありません"))
    if task in ("regression", "forecasting") and output == "class":
        found.append(finding("warning", f"{PART}.output",
                             f"{TASK_NAMES[task]}なのに、出力の形がクラス"
                             "です"))
    # 座標は回帰だけ (推論パッケージの座標の形が回帰のデータセットだけに
    # 作れるため)
    if is_column_part(problem) and output == "position" and task not in (
        None, "regression"
    ):
        found.append(finding(
            "error", f"{PART}.output",
            f"出力の形を{choice_label(OUTPUTS, output, short=True)}にする"
            f"なら、タスクは「{TASK_NAMES['regression']}」にしてください "
            f"(今は「{TASK_NAMES.get(task, task)}」)"
        ))

    return found


def check_policy_guards(problem: dict) -> list[dict]:
    """
    方策の行動の範囲と止める条件が数で読めるかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    found: list[dict]
        確認 (読めない答えは error, 下限か上限の無い行動は warning. 空は足り
        ない答えの確認に任せる)
    """
    # 文だけの答えでは書き出す方策に安全上の制約が入らないため
    found: list[dict] = []
    if not is_policy_part(problem):
        return found
    for key, names in GUARD_NAMES.items():
        value = active_value(problem, key)
        if not isinstance(value, str) or not value.strip():
            continue
        numbers, reason = guard_numbers(value, names)
        if reason is not None:
            found.append(finding("error", key,
                                 f"{reason}. {GUARD_HELPS[key]}"))
        elif "action_low" in names:
            found += check_open_actions(problem, key, numbers)

    return found


def check_open_actions(
    problem: dict, key: str, numbers: dict[str, list]
) -> list[dict]:
    """
    連続の行動に下限か上限の無い要素があれば, 学習の前に伝える関数

    端の無い要素は学習のコードが行動の範囲に広げられない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    key: str
        行動の範囲の問いの場所
    numbers: dict[str, list]
        guard_numbers が読んだ, 名前ごとの数か None の並び

    Returns
    ----------
    found: list[dict]
        確認 (登録名のある環境は自分の範囲を持ち, 記録から学ぶ課題は行動を試さ
        ないので, 空)
    """
    size = max(len(numbers.get(name, [])) for name in GUARD_PAIRS[0])
    if env_id_of(problem) is not None or not size or (
        active_value(problem, f"{PART}.collect") == "log"
    ):
        return []
    opened = []
    for name in GUARD_PAIRS[0]:
        ends = numbers.get(name) or [None] * size
        items = [str(index) for index, end in enumerate(ends) if end is None]
        if items:
            where = f"要素 {', '.join(items)} の" if size > 1 else ""
            opened.append(f"{where}「{GUARD_LABELS[name]}」")
    if not opened:
        return []
    count = " (要素の番号は 0 から)" if size > 1 else ""
    found = [finding(
        "warning", key,
        f"{'と、'.join(opened)}がありません{count}。分かれば書いてください。下限と"
        "上限の両方があると、その範囲に合わせた行動から学習を始めるので、学びや"
        "すくなります。下限や上限の無い課題なら、このままで構いません"
    )]

    return found


def env_id_of(problem: dict) -> Optional[str]:
    """
    答えた環境の登録名を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    env_id: Optional[str]
        前後の空白を除いた登録名 (要らない問いか, 答えていないか, 空か
        空白だけの文字なら None)
    """
    # 手で書いた空の文字と空白だけの値も, 答えていない扱い
    value = active_value(problem, f"{PART}.env_id")
    env_id = value.strip() if isinstance(value, str) else None
    env_id = env_id or None

    return env_id


def check_consumer(problem: dict) -> list[dict]:
    """
    予測の使い道と, 意思決定と下流の食い違いを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 自動で決めるのに意思決定の無い場合と, 下流に渡すのに求めるものの無い場合
    found: list[dict] = []
    consumer = active_value(problem, f"{PART}.consumer")
    decision = active_value(problem, "action.decision") or {}
    kind = decision.get("type") if isinstance(decision, dict) else None
    if consumer == "rule" and not applies(problem, {"when": DECIDES}):
        # 種類を変える前の古い答え (選択肢には出ない)
        decide = ISSUE_KINDS[0]["label"].split(" (")[0]
        found.append(finding(
            "warning", f"{PART}.consumer",
            "使い道の「決まりで自動に決める」を選べるのは、"
            f"「{decide}」課題だけです。使い道か、課題の種類を選び直して"
            "ください"
        ))
    elif consumer == "rule" and kind == "none":
        found.append(finding(
            "warning", "action.decision",
            "予測を決まりで自動に決めるのに、意思決定が「しない」です。"
            "「量を決める」「対象を選ぶ」「振り分ける」のどれかと、損得を"
            "書いてください"
        ))
    if consumer in ("system", "model") and not active_value(
        problem, f"{PART}.downstream"
    ):
        found.append(finding(
            "warning", f"{PART}.downstream",
            "予測を下流に渡すのに、下流が求める形と精度がありません。評価"
            "は下流の結果で見るので、先に書いてください"
        ))

    return found


def check_guard(problem: dict) -> list[dict]:
    """
    守る指標と, 成功の基準へのつなぎを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 解けたと言える指標と同じ名前と, 成功の基準への書き忘れ
    found: list[dict] = []
    name = active_value(problem, "issue.guard.name")
    if not isinstance(name, str) or not name.strip():
        return found
    if name.strip() == str(get_value(problem, "issue.kpi.name") or "").strip():
        found.append(finding(
            "warning", "issue.guard.name",
            "ガードレール指標が、課題が解けたと言える指標と同じです。良くし"
            "たい数字と引き換えに悪くなりうる、別の数字を書いてください"
        ))
    line = active_value(problem, "issue.guard.line")
    if line is not None and (
        not isinstance(line, (int, float)) or isinstance(line, bool)
    ):
        found.append(finding("error", "issue.guard.line",
                             "しきい値は数にしてください"))
    if active_value(problem, "issue.guard.better") not in (
        None, "lower", "higher"
    ):
        found.append(finding("error", "issue.guard.better",
                             "ガードレール指標の向きは lower か higher にしてください"))
    found += check_guard_counted(problem, line)
    success = str(active_value(problem, "verification.success") or "")
    if get_value(problem, "ml.use") is True and name.strip() not in success:
        found.append(finding(
            "info", "verification.success",
            f"ガードレール指標 ({name.strip()}) が成功の基準 (9) にありません。"
            "しきい値を割ったら成功と言わない、と書いておくと、良くしたい数字"
            "だけを追わずに済みます"
        ))

    return found


def check_guard_counted(problem: dict, line: Any) -> list[dict]:
    """
    守る指標がたどり直しで数える量が意思決定の型にあるかと, 割合の量の
    しきい値が 0 から 1 かを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    line: Any
        しきい値の答え

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 型を変えた後の古い答えと, % のままの割合のしきい値
    found: list[dict] = []
    counted = active_value(problem, "issue.guard.counted")
    if not isinstance(counted, str) or counted == NOT_COUNTED:
        return found
    kind = used_value(problem, "action.decision.type")
    counts = GUARD_COUNTS.get(kind, {}) if isinstance(kind, str) else {}
    if counted not in counts:
        found.append(finding(
            "error", "issue.guard.counted",
            f"ガードレール指標が数える量の {counted} は"
            f"{DECISION_NAMES.get(str(kind), kind)}意思決定では数えられません。"
            "選び直してください"
        ))
        return found
    if counted.endswith("_rate") and isinstance(line, (int, float)) and (
        not isinstance(line, bool) and not 0 <= line <= 1
    ):
        found.append(finding(
            "error", "issue.guard.line",
            f"ガードレール指標が数える量 ({counts[counted]['description']}) は 0 から"
            " 1 の割合なので、しきい値も 0 から 1 で書いてください (5 % なら "
            "0.05)"
        ))

    return found


def is_ready(problem: dict) -> bool:
    """
    問題の設定を後ろの段階に渡せるか (error が無いか) を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    ready: bool
        error が無く, 機械学習を使うと決めたか
    """
    # 使わない出口は渡すものが無い
    ready = get_value(problem, "ml.use") is True and not any(
        item["level"] == "error" for item in check(problem)
    )

    return ready


def chain_shape(problem: dict) -> list[dict]:
    """
    段に分けた問題の, 段の形の崩れを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上)

    Returns
    ----------
    found: list[dict]
        確認 (error. 崩れていれば他の確認はしない)
    """
    # 段の名前 (空, 文字でない, 重なる)
    found: list[dict] = []
    seen: list[str] = []
    for index, part in enumerate(parts_of(problem)):
        key = f"ml.parts.{index}.id"
        name = part.get("id")
        if not (isinstance(name, str) and name.strip()):
            found.append(finding("error", key, "段が 2 つ以上なら、段ごとに"
                                 "名前を書いてください。"))
        elif name.strip() in seen:
            found.append(finding("error", key, f"段の名前「{name.strip()}」"
                                 "が重なっています。"))
        else:
            seen.append(name.strip())

        # つなぎ (3 つの項目が文字の辞書の並び)
        links = part.get("from")
        if links is not None and not (isinstance(links, list) and all(
            isinstance(link, dict) and all(
                isinstance(link.get(item), str)
                for item in ("part", "output", "column")
            ) for link in links
        )):
            found.append(finding(
                "error", f"ml.parts.{index}.from",
                "つなぎは前の段の名前 (part)、前の段の出力の列 (output)、"
                "この段の入力の列 (column) の組の並びにしてください。"
            ))

        # ほかの段から受け取るもの (使い方は任意)
        uses = part.get("uses")
        if uses is not None and not (isinstance(uses, list) and all(
            isinstance(use, dict) and all(
                isinstance(use.get(item), str) and use[item].strip()
                for item in ("part", "gives")
            ) and isinstance(use.get("how"), (str, type(None)))
            for use in uses
        )):
            found.append(finding(
                "error", f"ml.parts.{index}.uses",
                "ほかの段から受け取るものは段の名前 (part)、受け取るもの "
                "(gives)、使い方の文 (how) の組の並びにしてください。"
            ))

    # 段の中に置く項目と最終の答えの段の名前
    found += [finding("error", key, f"段が 2 つ以上なら、{key} は段の中 "
                      f"(ml.parts.<番号>.{key}) に書いてください。")
              for key in PART_SECTIONS if key in problem]
    final = get_value(problem, "action.part")
    if final is not None and not isinstance(final, str):
        found.append(finding("error", "action.part",
                             "action.part は段の名前にしてください。"))

    return found


def chained_check(problem: dict) -> list[dict]:
    """
    段に分けた問題の確認を, 段ごとの確認とつなぎの確認から作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上. 形は確かめた後)

    Returns
    ----------
    found: list[dict]
        確認 (level, id, message) の並び. error, warning, info の順
    """
    # 段ごとの確認 (項目の場所を段の場所に, 文の頭に段の名前). 課題に
    # 1 つの答えの確認は最後の段から. 最後でない段の action.current は段の
    # 比べる相手
    count = len(parts_of(problem))
    found: list[dict] = []
    for index in range(count):
        name = part_name(problem, index)
        for item in answer_findings(unlinked_unused(problem, index)):
            key = str(item["id"])
            if key == "action.current" and index < count - 1:
                found.append(finding(
                    item["level"], chained_key(problem, index, key),
                    f"「{name}」の段: {item['message']}"
                ))
            elif key == "action.decision" and index < count - 1 and (
                item["level"] == "error"
            ):
                # 途中の段は損得と制約を持たないので, それが要るテンプレートは置けない.
                # 決まりで自動に決める使い道の warning は, 途中の段でも書き
                # 出せるので伝えない
                found.append(finding(
                    item["level"], f"ml.parts.{index}.role",
                    f"「{name}」の段: この段のテンプレートは最後の段にだけ置けます。"
                    "学習に使う損得と制約の答えを、最後の段だけが持つためです。"
                    "この段を消して最後に足し直すか、最後の段"
                    f"「{part_name(problem, count - 1)}」でこのテンプレートを選んで"
                    "ください。"
                ))
            elif is_part_item(key) or key == PART:
                message = item["message"].replace(
                    f"{PART}.", f"ml.parts.{index}."
                )
                found.append(finding(item["level"], part_key(index, key),
                                     f"「{name}」の段: {message}"))
            elif index == count - 1 and item not in found:
                found.append({**item, "message": item["message"].replace(
                    f"{PART}.", f"ml.parts.{index}."
                )})

    # つなぎと最終の答えの確認
    found += chain_findings(problem)
    found = [item for level in ("error", "warning", "info")
             for item in found if item["level"] == level]

    return found


def chain_findings(problem: dict) -> list[dict]:
    """
    段のつなぎと最終の答えを決める段の食い違いを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上. 形は確かめた後)

    Returns
    ----------
    found: list[dict]
        確認の並び
    """
    # 最終の答えを決める段 (空, 知らない段, 最後の段でない)
    count = len(parts_of(problem))
    names = [part_name(problem, index) for index in range(count)]
    found: list[dict] = []
    final = get_value(problem, "action.part")
    if get_value(problem, "ml.use") is not True:
        return found
    if not is_answered(final):
        found.append(finding("error", "action.part",
                             "最終の答えをどの段の出力から決めるかを選んで"
                             "ください。"))
    elif final.strip() not in names:
        found.append(finding("error", "action.part",
                             f"「{final}」という段はありません。"))
    elif final.strip() != names[-1]:
        found.append(finding("error", "action.part",
                             "最終の答えは最後の段の出力から決めます。"
                             f"最後の段「{names[-1]}」を選ぶか、段の順を"
                             "直してください。"))

    # 出力の列をつなぐ段では, 何期先の当て方を range にできない. 何でも渡せる
    # 問題で見るのは列をつないだ段だけ. ほかの段は列の名前が要らないので
    # 何でもよいが, 作ったものを使う段が無ければ伝える. 後ろにテンプレートをまだ
    # 決めていない段があるうちは, 何でも渡せる問題になりうるので伝えない.
    # 段を並べてよい課題では, 作ったものをほかのどの段も使わない段があって
    # よい (つないだ段もある問題では, つなぎ忘れに気付けるように伝える)
    free = passes_any(problem)
    joined = must_join(problem)
    linked, taken = [
        {str(link.get("part")).strip() for index in range(count)
         for link in links_of(problem, index, key)} for key in PART_LINKS
    ]
    for index in range(count - 1):
        projected = part_problem(problem, index)
        own = is_own_part(problem, index)
        settled = not any(is_undecided_part(problem, later)
                          for later in range(index + 1, count))
        if not joined and settled and linked | taken and (
            names[index] not in linked | taken
        ):
            found.append(finding(
                "info", f"ml.parts.{index}.id",
                f"「{names[index]}」の段の出力はほかのどの段も使いません。"
                "成果物として残すなら、そのままで構いません。"
            ))
        if own or (free and names[index] not in linked):
            if joined and names[index] not in linked | taken:
                found.append(finding(
                    "warning", f"ml.parts.{index + 1}.uses",
                    f"「{names[index]}」の段で作ったものを、ほかのどの段も"
                    "受け取っていません。使う段があれば、その段の「ほかの段"
                    f"から何を受け取りますか」で「{names[index]}」を選んで"
                    "ください。"
                ))
            continue
        if names[index] not in linked and not (joined and settled):
            continue
        if is_column_part(projected) and active_value(
            projected, f"{PART}.horizon_mode"
        ) == "range":
            found.append(finding(
                "error", f"ml.parts.{index}.horizon_mode",
                f"「{names[index]}」の段: 何期先までをまとめて当てる段は、"
                "出力の列が期ごとに分かれるので前の段に置けません。"
            ))

    # 最後の段の比べる相手 (action.current に書く)
    if isinstance(parts_of(problem)[-1], dict) and (
        parts_of(problem)[-1].get(PART_CURRENT) is not None
    ):
        found.append(finding(
            "warning", f"ml.parts.{count - 1}.{PART_CURRENT}",
            f"「{names[-1]}」の段: 最後の段の比べる相手は「今のやり方を"
            "データでどう書きますか」で答えるので、この段に書いた比べる"
            "相手は使いません。"
        ))

    # 1 段目のつなぎ (前の段が無い)
    if parts_of(problem)[0].get("from") is not None:
        found.append(finding("error", "ml.parts.0.from",
                             f"「{names[0]}」の段: 1 段目には前の段が無いので"
                             "、つなぎを消してください。"))

    # 段ごとのつなぎと, 使われない出力
    used: set = set()
    for index in range(count):
        found += use_findings(problem, index, names)
        if index > 0:
            found += link_findings(problem, index, names, used)
    for index in range(count - 1):
        unused = [output for output in part_outputs(problem, index)
                  if (names[index], output) not in used]
        if unused and names[index] not in taken and (
            names[index] in linked or (joined and not free)
        ):
            found.append(finding(
                "warning", f"ml.parts.{index}.target",
                f"「{names[index]}」の段の出力 {'、'.join(unused)} は"
                "後ろのどの段の入力にもつないでいません。"
            ))

    return found


def use_findings(problem: dict, index: int, names: list[str]) -> list[dict]:
    """
    ほかの段から受け取るものの食い違いを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号
    names: list[str]
        段の名前の並び

    Returns
    ----------
    found: list[dict]
        確認 (無い段か自分の段を指せば error. テンプレートのある段が受け取るなら
        info)
    """
    # 手で書いた名前の書き間違い
    key = f"ml.parts.{index}.uses"
    name = names[index]
    uses = links_of(problem, index, "uses")
    others = [other for other in names if other != name]
    found = [finding("error", key,
                     f"「{name}」の段: 「{use['part'].strip()}」という段は"
                     "ほかの段にありません。")
             for use in uses if use["part"].strip() not in others]

    # テンプレートの学習のコードは, 列のつなぎの他は読まない (テンプレートを決める前の段
    # では, 書き出すかがまだ決まらないので伝えない)
    if uses and not is_own_part(problem, index) and not is_undecided_part(
        problem, index
    ):
        found.append(finding(
            "info", key,
            f"「{name}」の段: ほかの段から受け取るものは、書き出す学習の"
            "コードには入りません。使うようにするには、コードを自分で直して"
            "ください。"
        ))

    return found


def link_findings(
    problem: dict, index: int, names: list[str], used: set
) -> list[dict]:
    """
    1 つの段のつなぎの食い違いを一覧にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号 (1 以上)
    names: list[str]
        段の名前の並び
    used: set
        使われた前の段の出力 (段の名前と列の組. 書き足す)

    Returns
    ----------
    found: list[dict]
        確認の並び
    """
    # つなぎが無い段は前の段と切れている. 段の間で何でも渡せる問題では,
    # 何も受け取らずに渡すだけの段 (教師や評価器を作る段) もあるので, 作った
    # ものを使う段が無いことだけを chain_findings が伝える. テンプレートを決める前の
    # 段も, つなげる列が無ければ問わない (links_columns). 段を並べてよい課題
    # では, つなぎが無い段を, 前の段の出力を使わない段とみなす
    key = f"ml.parts.{index}.from"
    name = names[index]
    links = links_of(problem, index, "from")
    if not links and not must_join(problem):
        return apart_findings(problem, index, name)
    if not links and (passes_any(problem)
                      or not links_columns(problem, index)):
        return []
    if not links:
        found = [finding("error", key,
                         f"「{name}」の段: 前の段の出力のどれを入力に使うか"
                         "を選んでください。")]
        return found

    # 前の段の出力, この段の使える列, 重なり (つないだ列は part_problem が
    # この段の分かる列に足すので, 分かる列には選ばせない)
    projected = part_problem(problem, index)
    usable = active_value(projected, "information.columns") or []
    own = part_outputs(problem, index)
    found: list[dict] = []
    columns: list[str] = []
    for link in links:
        source, output, column = (link["part"].strip(),
                                  link["output"].strip(),
                                  link["column"].strip())
        if source not in names[:index]:
            found.append(finding("error", key, (
                f"「{name}」の段: 「{source}」はこの段より前の段に"
                "ありません。"
            )))
            continue
        used.add((source, output))
        if output not in part_outputs(problem, names.index(source)):
            found.append(finding("error", key, (
                f"「{name}」の段: {output} は「{source}」の段の出力に"
                "ありません。"
            )))
        if column in own:
            found.append(finding("error", key, (
                f"「{name}」の段: {column} はこの段で予測する列なので、"
                "入力にできません。"
            )))
        elif usable and column not in usable:
            found.append(finding("error", key, (
                f"「{name}」の段: {column} は「使えるデータの列」に"
                "ありません。前の段の出力を入れる列は「使えるデータの列」"
                "から選んでください。"
            )))
        if column in columns:
            found.append(finding("error", key, (
                f"「{name}」の段: {column} に 2 つの出力をつないでいます。"
            )))
        columns.append(column)
    found += linked_unused_findings(problem, index, name)
    found.append(finding(
        "info", key,
        f"「{name}」の段は学習では本当の観測で学び、推論では前の段の予測を"
        "受け取ります。予測には外れがあるので、結果は学習のときより悪く"
        "なることがあります。"
    ))
    found += mixed_time_findings(problem, index, names, links)
    if not must_join(problem):
        found += known_findings(problem, index, name,
                                PART_LINKS_QUESTION["title"])

    return found


def apart_findings(problem: dict, index: int, name: str) -> list[dict]:
    """
    段を並べてよい課題で, 前の段の出力の列をつないでいない段を通知する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上. 作る課題か知る課題)
    index: int
        段の番号 (1 以上. 前の段の出力の列をつないでいない段)
    name: str
        段の名前

    Returns
    ----------
    found: list[dict]
        確認. 前の段が予測する列を, 予測の時点で分かる列に選んでいれば
        warning, ほかは info が 1 つ. テンプレートをまだ決めていない段と, ほか
        の段から何かを受け取る段と, 受け取るものを聞かない段は空
    """
    if links_columns(problem, index):
        key, title = "from", PART_LINKS_QUESTION["title"]
    elif passes_any(problem):
        key, title = "uses", PART_USES_QUESTION["title"]
    else:
        return []
    if is_undecided_part(problem, index) or links_of(problem, index, "uses"):
        return []

    found = known_findings(problem, index, name, title) or [finding(
        "info", f"ml.parts.{index}.{key}",
        f"「{name}」の段はほかの段の出力を使わないものとして扱います。使う"
        f"なら、「{title}」で選んでください。"
    )]

    return found


def known_findings(
    problem: dict, index: int, name: str, title: str
) -> list[dict]:
    """
    前の段が予測する列を, つながずに予測の時点で分かる列に選んだ段を通知
    する関数

    学習では本当の値を読むのに, 使うときは前の段の予測しか無いことがある

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上. 作る課題か知る課題)
    index: int
        段の番号 (1 以上)
    name: str
        段の名前
    title: str
        前の段の出力を選ぶ問いの題

    Returns
    ----------
    found: list[dict]
        確認 (その列があれば warning が 1 つ)
    """
    known = active_value(part_problem(problem, index), "information.known")
    known = known if isinstance(known, list) else []
    linked = linked_columns(problem, index)
    mixed = [f"{choice['output']} (「{choice['part']}」の段)"
             for choice in link_choices(problem, index)
             if choice["output"] in known and choice["output"] not in linked]
    found = [finding(
        "warning", f"ml.parts.{index}.information.known",
        f"「{name}」の段: 前の段が予測する列 {'、'.join(mixed)} を、予測の時点"
        "で分かる列に選んでいますが、前の段とつないでいません。前の段の予測を"
        f"使うなら、「{title}」で選んでください。その列の本当の値が予測の時点"
        "で分かるなら、そのままで構いません。"
    )] if mixed else []

    return found


def unlinked_unused(problem: dict, index: int) -> dict:
    """
    段の確認に渡す, 1 つの段だけを持つ問題の設定を返す関数

    つないだ列を使わない列 (分からない列, 使ってはいけない列) から除く.
    part_problem はつないだ列を分かる列に足すので, そのままでは「両方に
    あります」になる. つないだ列の重なりは linked_unused_findings が
    つないだ列の文で通知する

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号

    Returns
    ----------
    projected: dict
        段が 1 つの問題の設定 (確認だけに使う)
    """
    # 使わない列の並びからつないだ列を除く
    projected = part_problem(problem, index)
    linked = linked_columns(problem, index)
    information = projected.get("information")
    if linked and isinstance(information, dict):
        for key in UNUSED_KEYS:
            names = information.get(key)
            if isinstance(names, list):
                information[key] = [name for name in names
                                    if name not in linked]

    return projected


def linked_unused_findings(
    problem: dict, index: int, name: str
) -> list[dict]:
    """
    つないだ列が使わない列にもある段を通知する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号
    name: str
        段の名前

    Returns
    ----------
    found: list[dict]
        確認 (使わない列の問いごとに error が 1 件か, 空)
    """
    # 分からない列と使ってはいけない列の問いごと
    found: list[dict] = []
    projected = part_problem(problem, index)
    linked = linked_columns(problem, index)
    for key in UNUSED_KEYS:
        names = active_value(projected, f"information.{key}") or []
        both = [column for column in linked if column in names]
        if both:
            found.append(finding(
                "error", f"ml.parts.{index}.information.{key}",
                f"「{name}」の段: {'、'.join(both)} は前の段からつないだ列"
                "なので、予測するときに分かっている列になります。使わない列"
                "から外してください。"
            ))

    return found


def mixed_time_findings(
    problem: dict, index: int, names: list[str], links: list[dict]
) -> list[dict]:
    """
    時系列の予測の段からつないだ列と, つないでいない列を一緒に入力に使う
    段で, 入力の時点が混ざることを通知する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号 (1 以上)
    names: list[str]
        段の名前の並び
    links: list[dict]
        この段のつなぎ (空でない)

    Returns
    ----------
    found: list[dict]
        確認 (info が 1 件か, 空)
    """
    # 時系列の予測の段からつないだ列と, その段の何期先
    found: list[dict] = []
    linked: list[str] = []
    horizons: list[str] = []
    for link in links:
        source = link["part"].strip()
        if source not in names[:index]:
            continue
        before = part_problem(problem, names.index(source))
        if active_value(before, f"{PART}.task") != "forecasting":
            continue
        linked.append(link["column"].strip())
        horizon = active_value(before, f"{PART}.horizon")
        if isinstance(horizon, int) and str(horizon) not in horizons:
            horizons.append(str(horizon))
    if not linked:
        return found

    # つないでいない使う列 (時刻の列は決める時点そのものなので除く)
    projected = part_problem(problem, index)
    time_column = active_value(projected, f"{PART}.time_column")
    known = active_value(projected, "information.known") or []
    own = [name for name in known
           if name not in linked and name != time_column]
    if not own:
        return found
    ahead = (f"前の段が予測した {'、'.join(horizons)} 期先の値" if horizons
             else "前の段が予測した先の時点の値")
    found.append(finding(
        "info", f"ml.parts.{index}.from",
        f"「{names[index]}」の段: 前の段からつないだ {'、'.join(linked)} は"
        f"{ahead}で、つないでいない {'、'.join(map(str, own))} はその日の"
        "観測のままです。入力の時点が混ざるので、この組み合わせで当てたい"
        "ことに合うか確かめてください。"
    ))

    return found
