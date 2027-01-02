"""
帰着の 6 項目を, 学習のコードの部品の並びに置き換える

部品は, 受け取る形と出す形を持つ. 前の部品が出す形を次の部品が受け取れるときだけ
つなぐ. 課題ごとの決まった並びは持たない. つながらないときは, 何の部品が足りないか
を文で返す. 部品で組めない問題 (分類, 回帰, 時系列予測, 表のクラスタリングなど) は,
問いの答えからテンプレートを選ぶ
"""

import copy
import re
from typing import Any, Optional

from ml_quest.block_sets import (
    apart_sentences, compared_sets, plain, places_of
)
from ml_quest.parts import REDUCTION_KEY, is_chained
from ml_quest.problem import (
    content_kind_of, get_value, input_kind_of, is_answered, set_value
)
from ml_quest.questions import (
    COMPOSE, INPUT_LOADERS, INPUT_NAMES, OWN, PART
)
from ml_quest.reduction import (
    ITEM_TITLES, filled_reduction, problem_kinds, reduction_fault
)

# 部品の設定を書く場所 (問題の設定の一番上. 部品の名前から設定への辞書)
BLOCKS_KEY = "blocks"

# 部品の間で渡す形と, 文での呼び方
FORMS = {"items": "画像、文、音声の中身", "features": "件ごとの特徴",
         "clusters": "グループ"}

# 部品. item は 6 項目のどれのことか, takes と gives は受け取る形と出す形, settings
# は既定の設定 (None は, データを見て決めるか, 書いたときだけ使う)
BLOCKS: dict[str, dict] = {
    "read_items": {
        "title": "データを読む", "item": "data",
        "takes": None, "gives": "items", "settings": {"text_column": None}},
    "public_features": {
        "title": "公開モデルで 1 件ごとの特徴を取り出す", "item": "problems",
        "takes": "items", "gives": "features",
        "settings": {"model": None, "layer": None, "seconds": None}},
    "split_clusters": {
        "title": "特徴の近い件をグループに分ける", "item": "problems",
        "takes": "features", "gives": "clusters",
        "settings": {"min_count": 3, "max_count": 12}},
    "compare_sets": {
        "title": "挙げた 2 組が離れているかを測る", "item": "check",
        "takes": "clusters", "gives": None,
        "settings": {"column": None, "first": None, "second": None,
                     "together": None, "near": 10, "wanted": 0.8}},
    "show_representatives": {
        "title": "グループごとに代表を見せる", "item": "use",
        "takes": "clusters", "gives": None, "settings": {"count": 5}},
}

# 何の問題かの名前から, それを解く部品. 「曲のクラスタリング」のように, 前に「〜の」
# が付いてもよい
KIND_BLOCKS = {
    "表現学習": "public_features", "特徴抽出": "public_features",
    "特徴の抽出": "public_features", "特徴量抽出": "public_features",
    "特徴量の抽出": "public_features", "埋め込み": "public_features",
    "クラスタリング": "split_clusters", "グループ分け": "split_clusters",
    "グループ化": "split_clusters", "クラスタ分析": "split_clusters",
    "クラスター分析": "split_clusters",
    "教師なしクラスタリング": "split_clusters",
}

# データの項目の文で, 名前の後に続くと表の列を指す言い方. 「顧客の文章」の顧客のよう
# に, 持ち主を表す語は列とみなさない
COLUMN_WORDS = re.compile("[\\s」』\"')]*(の|という)?\\s*(列|カラム)(の文|のテキスト)?")

# 画面の文で挙げる, 部品のある問題の名前
BLOCK_KINDS = ("表現学習", "クラスタリング")

# データの種類ごとの, 特徴を取り出す公開モデル. 音の長さは, 曲のような長い音でも待
# ち時間が延びないように, 真ん中の 30 秒にする
FEATURE_MODELS: dict[str, dict] = {
    "audio": {"model": "facebook/hubert-base-ls960", "seconds": 30},
    "image": {"model": "facebook/dinov2-small"},
    "text": {"model": "intfloat/multilingual-e5-small"},
}

# 設定の値の決まりと, 違うときの文
SETTING_RULES = {
    "text_column": "text", "model": "text", "layer": "count",
    "seconds": "positive",
    "min_count": "count", "max_count": "count", "column": "text",
    "first": "text", "second": "text", "together": "text", "near": "count",
    "wanted": "share", "count": "count",
}
RULE_TEXTS = {"text": "文字", "count": "1 以上の整数", "positive": "0 より大きい数",
              "share": "0 より大きく 1 以下の数"}


def block_of(kind: str) -> Optional[str]:
    """
    何の問題かの名前から, それを解く部品の名前を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前

    Returns
    ----------
    block: Optional[str]
        部品の名前 (無ければ None)
    """
    name = "".join(kind.split())
    block = next((block for known, block in KIND_BLOCKS.items()
                  if name == known or name.endswith(f"の{known}")), None)

    return block


def written_reduction(problem: dict) -> dict:
    """
    問題の設定に書いた 6 項目を, 形が違うときに止まらずに読む関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    written: dict
        中身のある項目だけの 6 項目 (無いか, 形が違えば空)
    """
    value = problem.get(REDUCTION_KEY)
    written = {} if value is None or reduction_fault(value) else (
        filled_reduction(value))

    return written


def uses_blocks(problem: dict) -> bool:
    """
    部品をつないで学習のコードにする問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    used: bool
        何の問題かの全てに部品がある問題か. 表のクラスタリングは, 分けるのに使う
        列を選ぶ必要があるので, 問いに答えるテンプレートで解く. 段に分けた問題と,
        式か自分のコードで解くと答えた問題も含めない
    """
    names = [block_of(kind)
             for kind in problem_kinds(written_reduction(problem))]
    used = bool(names) and None not in names and not is_chained(problem) and (
        get_value(problem, f"{PART}.role") not in (COMPOSE, OWN)
    ) and not groups_rows(problem)

    return used


def groups_rows(problem: dict) -> bool:
    """
    表の行をそのままグループに分ける問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    grouped: bool
        何の問題かがクラスタリングだけで, 入れたデータが表か
    """
    kinds = problem_kinds(written_reduction(problem))
    grouped = bool(kinds) and all(
        block_of(kind) == "split_clusters" for kind in kinds
    ) and content_kind_of(problem) is None and any(
        is_answered(get_value(problem, key))
        for key in ("data.source", "information.columns"))

    return grouped


def block_problem(problem: dict) -> dict:
    """
    部品で組む問題の段の答えを, グループに分ける問題の答えに置き換える関数

    前に別の問題として答えたものを残したまま, 受け渡しと要約の文が前の問題のものに
    ならないようにする. 使う人の答えを消さないように, 元の問題には書き戻さない

    Parameters
    ----------
    problem: dict
        問題の設定 (uses_blocks が真のもの. 元は変えない)

    Returns
    ----------
    told: dict
        段の答えを置き換えた問題の設定
    """
    told = copy.deepcopy(problem)
    told["ml"] = {**(told.get("ml") or {}), "use": True, "parts": [{}]}
    last = written_reduction(problem)["problems"][-1]
    what = last.get("text") or last["kind"]
    for key, value in (("what", what), ("role", "group"),
                       ("output", "cluster")):
        set_value(told, f"{PART}.{key}", value)

    return told


def text_column_of(problem: dict) -> Optional[str]:
    """
    表の中の文から特徴を取り出す問題で, 読む文の列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    column: Optional[str]
        部品の設定に書いた列, データの項目に「感想の列の文」のように書いた列, 1 つだ
        けある長い文の列のどれか. 決められない表, 読み込みの設定で文の列を選んだ表,
        特徴を取り出す部品を使わない問題では None
    """
    reduction = written_reduction(problem)
    names = [block_of(kind) for kind in problem_kinds(reduction)]
    loader = get_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    table = isinstance(loader, str) and INPUT_LOADERS.get(loader) == "table"
    chosen = isinstance(options, dict) and options.get("text_column")
    if (
        not table or chosen or None in names or is_chained(problem)
        or "public_features" not in names
        or get_value(problem, f"{PART}.role") in (COMPOSE, OWN)
    ):
        return None
    settings = problem.get(BLOCKS_KEY)
    written = None if settings_fault(settings) else (
        (settings or {}).get("read_items") or {}).get("text_column")
    column = written or named_text_column(
        (reduction.get("data") or {}).get("text") or "",
        get_value(problem, "information.columns"),
        get_value(problem, "data.text_columns"))

    return column


def named_text_column(text: str, columns: Any, texts: Any) -> Optional[str]:
    """
    データの項目の文と, 表にある長い文の列から, 読む文の列を決める関数

    Parameters
    ----------
    text: str
        データの項目の文
    columns: Any
        表の列の名前の並び (並びでなければ無いとみなす)
    texts: Any
        長い文の列の名前の並び (同じ)

    Returns
    ----------
    column: Optional[str]
        「感想の列の文」と書いた列, 文に出てくる長い文の列, 「感想の列」と書いた列,
        長い文の列の順に見て, 初めに 1 つに決まったもの (決まらなければ None)
    """
    told = plain(text)
    columns, texts = ([name for name in value if isinstance(name, str)]
                      if isinstance(value, list) else []
                      for value in (columns, texts))
    called = {name: [COLUMN_WORDS.match(told, place + len(plain(name)))
                     for place in places_of(plain(name), told)]
              for name in columns if plain(name)}
    marked = {name: [word[3] for word in words if word]
              for name, words in called.items()}
    chosen = [name for name, words in marked.items() if any(words)]
    shown = [name for name in texts if called.get(name)]
    pointed = [name for name, words in marked.items() if words]
    column = next((found[0] for found in (chosen, shown, pointed, texts)
                   if len(found) == 1), None)

    return column


def rule_fits(rule: str, value: Any) -> bool:
    """
    設定の値が決まりに合うかを返す関数

    Parameters
    ----------
    rule: str
        決まり (RULE_TEXTS のどれか)
    value: Any
        値

    Returns
    ----------
    fits: bool
        合うか
    """
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    fits = {
        "text": isinstance(value, str) and bool(value.strip()),
        "count": number and isinstance(value, int) and value >= 1,
        "positive": number and 0 < value < float("inf"),
        "share": number and 0 < value <= 1,
    }[rule]

    return fits


def settings_fault(value: Any) -> str:
    """
    部品の設定の, 形の間違いを文にする関数

    Parameters
    ----------
    value: Any
        設定 (問題の設定の blocks)

    Returns
    ----------
    fault: str
        初めに見つけた間違いの文 (無ければ空)
    """
    if value is None:
        return ""
    if not isinstance(value, dict):
        fault = f"{BLOCKS_KEY} は、部品の名前を付けて書いてください。"
        return fault
    for name, settings in value.items():
        known = (BLOCKS.get(name) or {}).get("settings")
        if not known:
            able = "、".join(block for block, made in BLOCKS.items()
                            if made["settings"])
            fault = (f"{BLOCKS_KEY} に「{name}」は書けません。書けるのは "
                     f"{able} です。")
            return fault
        unknown = [str(key) for key in settings if key not in known] if (
            isinstance(settings, dict)) else None
        if unknown is None or unknown:
            fault = (f"{BLOCKS_KEY} の {name} に書けるのは "
                     f"{'、'.join(known)} です。")
            return fault
        wrong = next((key for key, item in settings.items()
                      if item is not None
                      and not rule_fits(SETTING_RULES[key], item)), None)
        if wrong is not None:
            fault = (f"{BLOCKS_KEY} の {name} の {wrong} は"
                     f"{RULE_TEXTS[SETTING_RULES[wrong]]}で書いてください。")
            return fault

    # 2 つの設定の組み合わせ
    counts = block_settings({BLOCKS_KEY: value}, "split_clusters")
    sets = [(value.get("compare_sets") or {}).get(key)
            for key in ("column", "first", "second")]
    fault = ""
    if not 2 <= counts["min_count"] <= counts["max_count"]:
        fault = ("グループの数は、下限 (min_count) を 2 以上、上限 (max_count) を下限"
                 "以上にしてください。")
    elif any(sets) and (not all(sets) or sets[1] == sets[2]):
        fault = ("比べる 2 組は、表の列 column と、その列の違う 2 つの値 first、"
                 "second をそろえて書いてください。")

    return fault


def block_settings(problem: dict, name: str) -> dict:
    """
    部品の設定を, 既定値に書いた値を重ねて返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (部品の設定の形を確かめたもの)
    name: str
        部品の名前

    Returns
    ----------
    settings: dict
        設定
    """
    made = FEATURE_MODELS.get(str(content_kind_of(problem)), {}) if (
        name == "public_features") else {}
    written = (problem.get(BLOCKS_KEY) or {}).get(name) or {}
    settings = {**BLOCKS[name]["settings"], **made,
                **{key: value for key, value in written.items()
                   if value is not None}}

    return settings


def chained_blocks(kinds: list[str]) -> tuple[list[str], str]:
    """
    何の問題かの並びから, 部品をつなぐ関数

    Parameters
    ----------
    kinds: list[str]
        何の問題かの名前 (解く順. 全てに部品があるもの)

    Returns
    ----------
    names: list[str]
        部品の名前の並び. 間の形を作る部品が書かれていなければ足す
    fault: str
        つながらない理由の文 (つながれば空)
    """
    names, form = ["read_items"], BLOCKS["read_items"]["gives"]
    for kind in kinds:
        name = str(block_of(kind))
        if name == names[-1]:
            # 「特徴抽出 → 埋め込み」のように, 同じことを言い換えた問題
            continue
        takes = BLOCKS[name]["takes"]
        if takes != form:
            between = next((other for other, block in BLOCKS.items()
                            if block["takes"] == form
                            and block["gives"] == takes), None)
            if between is None:
                fault = (f"「{kind}」の部品が受け取るのは{FORMS[takes]}ですが、"
                         f"その前の部品が出すのは{FORMS[form]}です。何の問題かを"
                         "並べる順を見直してください。")
                return names, fault
            names.append(between)
        names.append(name)
        form = BLOCKS[name]["gives"]

    # 結果の使い方と確かめ方の部品. 無ければ, 作った物を見ることも確かめることもで
    # きない
    last = [name for name, block in BLOCKS.items()
            if block["takes"] == form and block["item"] in ("check", "use")]
    fault = "" if last else (
        f"「{kinds[-1]}」だけでは、結果を見ることも確かめることもできません。何の"
        "問題かに、続けて「クラスタリング」を足してください。")

    return [*names, *last], fault


def settle_blocks(before: dict, problem: dict) -> None:
    """
    データを入れ替えたときに, 新しいデータでは使えない部品の設定を消す関数

    残すと部品がつながらず, 設定を変える問いも出ないので, 画面から直せなくなる

    Parameters
    ----------
    before: dict
        データを入れる前の問題の設定
    problem: dict
        問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    settings = problem.get(BLOCKS_KEY)
    if not settings or settings_fault(settings):
        return
    # 公開モデルと層は中身の種類ごとに違う
    content, past = content_kind_of(problem), content_kind_of(before)
    unfit = [("public_features", "seconds")] if content != "audio" else []
    if content != past and past is not None:
        unfit += [("public_features", "model"), ("public_features", "layer")]
    column = (settings.get("read_items") or {}).get("text_column")
    if column not in (get_value(problem, "information.columns") or []):
        unfit.append(("read_items", "text_column"))
    for name, key in unfit:
        if (settings.get(name) or {}).get(key) is not None:
            set_value(problem, f"{BLOCKS_KEY}.{name}.{key}", None)


def block_fault(problem: dict) -> str:
    """
    部品で組む問題の, 部品がつながらない理由を文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (uses_blocks が真のもの)

    Returns
    ----------
    fault: str
        理由の文 (つながれば空. データを入れていないことと, 設定の形の間違いは含め
        ない)
    """
    if settings_fault(problem.get(BLOCKS_KEY)):
        return ""
    kinds = problem_kinds(written_reduction(problem))
    content = content_kind_of(problem)
    fault = chained_blocks(kinds)[1] or text_fault(problem)
    if not fault and content not in FEATURE_MODELS and is_answered(
        get_value(problem, "data.source")
    ):
        given = INPUT_NAMES.get(str(input_kind_of(problem)))
        told = f"入れたデータは{given}です。" if given else (
            "入れたデータはそのどれでもありません。")
        # 表は, 文の列を決めれば使え, 行のままでも分けられる
        other = ("表の中の文を使うなら、「データと前処理」に「感想の列の文を使う」の"
                 "ように、文の入った列の名前を書いてください。表の行を分けるなら、何"
                 "の問題かは「クラスタリング」だけを書いてください。"
                 ) if given == INPUT_NAMES["table"] else ""
        fault = (f"「{kinds[0]}」の部品が受け取れるのは画像、文、音声です。"
                 f"{told}{other}")
    settings = (problem.get(BLOCKS_KEY) or {}).get("public_features") or {}
    if not fault and content in FEATURE_MODELS and content != "audio" and (
        settings.get("seconds") is not None
    ):
        fault = "public_features の seconds (読む長さ) を書けるのは音声だけです。"
    if not fault:
        fault = sets_fault(problem)

    return fault


def text_fault(problem: dict) -> str:
    """
    部品の設定に書いた文の列がデータの表に無いことを文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (部品の設定の形を確かめたもの)

    Returns
    ----------
    fault: str
        文 (列があるか, 書いていないか, データを入れていなければ空)
    """
    text = block_settings(problem, "read_items")["text_column"]
    columns = get_value(problem, "information.columns")
    fault = ""
    if text and isinstance(columns, list) and text not in columns:
        fault = (f"{BLOCKS_KEY} の read_items に書いた文の列「{text}」が、データの"
                 "表にありません。")

    return fault


def sets_fault(problem: dict) -> str:
    """
    部品の設定に書いた, 比べる 2 組の列か値がデータの表に無いことを文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (部品の設定の形を確かめたもの)

    Returns
    ----------
    fault: str
        文 (全てあるか, 書いていないか, データを入れていなければ空)
    """
    if not is_answered(get_value(problem, "data.source")):
        return ""
    settings = block_settings(problem, "compare_sets")
    fault = ""
    if settings["column"] and sets_of(problem) is None:
        fault = (f"{BLOCKS_KEY} の compare_sets に書いた 2 組が見つかりません。デー"
                 f"タの表に「{settings['column']}」の列があり、"
                 f"「{settings['first']}」と「{settings['second']}」が 2 件以上ず"
                 "つあるかを確認してください。")
    elif settings["together"]:
        sets = sets_of(problem)
        if sets is not None and sets["together"] is None:
            fault = (f"{BLOCKS_KEY} の compare_sets の together に書いた列"
                     f"「{settings['together']}」が、{sets['table']} にありません。")

    return fault


def sets_of(problem: dict) -> Optional[dict]:
    """
    確かめ方で比べる 2 組を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (部品の設定の形を確かめたもの)

    Returns
    ----------
    sets: Optional[dict]
        compared_sets の結果
    """
    sets = compared_sets(problem, check_text(problem),
                         block_settings(problem, "compare_sets"))

    return sets


def check_text(problem: dict) -> str:
    """
    6 項目に書いた確かめ方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        確かめ方の文 (書いていなければ空)
    """
    text = (written_reduction(problem).get("check") or {}).get("text") or ""

    return text


def planned_blocks(problem: dict) -> list[dict]:
    """
    部品で組む問題の, つないだ部品と設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (uses_blocks が真で, block_fault と settings_fault が空のも
        の)

    Returns
    ----------
    blocks: list[dict]
        name, title, item (6 項目のどれのことか), settings の並び (動かす順). 比べ
        る 2 組が見つからなければ, compare_sets を除く
    """
    names = chained_blocks(problem_kinds(written_reduction(problem)))[0]
    blocks = []
    for name in names:
        settings = block_settings(problem, name)
        if name == "compare_sets":
            sets = sets_of(problem)
            if sets is None:
                continue
            settings = {**settings, **sets}
        blocks.append({"name": name, "title": BLOCKS[name]["title"],
                       "item": BLOCKS[name]["item"], "settings": settings})

    return blocks


def block_sentences(problem: dict) -> list[str]:
    """
    部品で組む問題の要約を, 6 項目から作る関数

    前に別の問題として答えた課題や指標は, 今の問題と食い違うので使わない

    Parameters
    ----------
    problem: dict
        問題の設定 (uses_blocks が真のもの)

    Returns
    ----------
    sentences: list[str]
        書いた項目の文の並び (画面に出す順)
    """
    reduction = written_reduction(problem)
    solved = reduction.get("solved") or {}
    problems = " → ".join(
        entry["kind"] + (f" ({entry['text']})" if entry.get("text") else "")
        for entry in reduction["problems"])
    told = {"solved": solved.get("text"), "problems": problems, **{
        item: (reduction.get(item) or {}).get("text")
        for item in ("data", "use", "check")}}
    sentences = [f"{ITEM_TITLES[item]}: {text}"
                 for item, text in told.items() if text]
    firm = {True: " (譲れない)", False: " (緩めてもよい)"}
    conditions = [
        f"守る条件: {entry['text']}{firm.get(entry.get('fixed'), '')}"
        for entry in solved.get("conditions") or []]
    place = 1 if told["solved"] else 0
    sentences[place:place] = conditions

    return sentences


def assumed_blocks(problem: dict) -> list[dict]:
    """
    部品の設定のうち, 使う人に選んでもらっていないものを文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (uses_blocks が真のもの)

    Returns
    ----------
    entries: list[dict]
        仮に決めたことの text, item, key の並び (部品がつながらないか, データを入れ
        ていなければ空). key から, 設定を変える問いを引ける (block_questions.py)
    """
    if settings_fault(problem.get(BLOCKS_KEY)) or block_fault(problem) or (
        content_kind_of(problem) is None
    ):
        return []
    settings = {block["name"]: block["settings"]
                for block in planned_blocks(problem)}
    column = text_column_of(problem)
    texts = [
        *([("read_items", "data", f"文は、表の「{column}」の列を使う")]
          if column else []),
        *feature_texts(settings["public_features"]),
        *cluster_texts(settings["split_clusters"]),
        ("show_representatives", "use",
         f"グループごとに、代表の {settings['show_representatives']['count']} "
         "件を見せる"),
        *sets_texts(settings.get("compare_sets"), check_text(problem)),
    ]
    entries = [{"text": text, "item": item, "key": f"{BLOCKS_KEY}.{name}"}
               for name, item, text in texts]

    return entries


def feature_texts(settings: dict) -> list[tuple[str, str, str]]:
    """
    特徴の取り出し方を文にする関数

    Parameters
    ----------
    settings: dict
        public_features の設定

    Returns
    ----------
    texts: list[tuple[str, str, str]]
        部品の名前, 項目, 文の並び
    """
    name = "public_features"
    layer = f" の {settings['layer']} 層目" if settings["layer"] else " "
    texts = [(name, "problems",
              f"特徴は公開モデル {settings['model']}{layer}で取り出し、モデルの学習"
              "はしない")]
    if settings["seconds"]:
        texts.append((f"{name}.seconds", "data", "音声は 1 件ごとに、真ん中の "
                      f"{settings['seconds']:g} 秒だけを使う"))

    return texts


def cluster_texts(settings: dict) -> list[tuple[str, str, str]]:
    """
    グループの数の決め方を文にする関数

    Parameters
    ----------
    settings: dict
        split_clusters の設定

    Returns
    ----------
    texts: list[tuple[str, str, str]]
        部品の名前, 項目, 文の並び
    """
    low, high = settings["min_count"], settings["max_count"]
    text = (f"グループの数は {low} にする" if low == high else
            f"グループの数は {low} から {high} の中で、分け直しても同じ分かれ方にな"
            "りやすい数にする")
    texts = [("split_clusters", "problems", text)]

    return texts


def sets_texts(
    settings: Optional[dict], text: str
) -> list[tuple[str, str, str]]:
    """
    比べる 2 組と, 離れているとみなす決まりを文にする関数

    2 組を挙げる書き方は, 確かめ方に離れていることを書いた人にだけ伝える. ほかの人には
    関係の無い話になるため

    Parameters
    ----------
    settings: Optional[dict]
        compare_sets の設定 (比べる 2 組が見つからなければ None)
    text: str
        6 項目に書いた確かめ方

    Returns
    ----------
    texts: list[tuple[str, str, str]]
        部品の名前, 項目, 文の並び
    """
    if settings is None and not apart_sentences(text):
        lines = ["分かれ方がはっきりしているかは、分け直しても同じグループになるかで測る"]
    elif settings is None:
        lines = ["比べる 2 組を読み取れないので、分け直しても同じ分かれ方になるかだ"
                 "けを測る。2 組を比べるなら、確かめ方に「A の件と B の件が離れた所"
                 "に並ぶ」の形で、A と B にはデータの表にある値をそのまま書く"]
    else:
        first, second = settings["counts"]
        together = settings["together"]
        left_out = f"。{together} が同じ件どうしは比べない" if together else ""
        lines = [
            f"比べるのは、{settings['table']} の {settings['column']} が"
            f"「{settings['first']}」の {first} 件と、「{settings['second']}」の "
            f"{second} 件",
            f"近い {settings['near']} 件のうち {settings['wanted'] * 100:g}% 以上"
            f"が同じ組なら、離れているとみなす{left_out}",
        ]
    texts = [("compare_sets", "check", line) for line in lines]

    return texts
