"""
帰着の 6 項目を, 学習のコードの部品の並びに置き換える

部品は, 受け取る形と出す形を持つ. 前の部品が出す形を次の部品が受け取れるときだけ
つなぐ. 課題ごとの決まった並びは持たない. つながらないときは, 何の部品が足りないか
を文で返す. 部品で組めない問題 (分類, 回帰, 時系列予測, 表のクラスタリングなど) は,
問いの答えからテンプレートを選ぶ
"""

from typing import Any, Optional

from ml_quest.block_sets import compared_sets
from ml_quest.parts import REDUCTION_KEY, is_chained
from ml_quest.problem import (
    content_kind_of, get_value, input_kind_of, is_answered
)
from ml_quest.questions import COMPOSE, INPUT_NAMES, OWN, PART
from ml_quest.reduction import (
    filled_reduction, problem_kinds, reduction_fault
)

# 部品の設定を書く場所 (問題の設定の一番上. 部品の名前から設定への辞書)
BLOCKS_KEY = "blocks"

# 部品の間で渡す形と, 文での呼び方
FORMS = {"items": "画像、文、音声の中身", "features": "件ごとの特徴",
         "clusters": "まとまり"}

# 部品. item は 6 項目のどれのことか, takes と gives は受け取る形と出す形, settings
# は既定の設定 (None は, データを見て決めるか, 書いたときだけ使う)
BLOCKS: dict[str, dict] = {
    "read_items": {
        "title": "データを読む", "item": "data",
        "takes": None, "gives": "items", "settings": {}},
    "public_features": {
        "title": "公開モデルで 1 件ごとの特徴を取り出す", "item": "problems",
        "takes": "items", "gives": "features",
        "settings": {"model": None, "layer": None, "seconds": None}},
    "split_clusters": {
        "title": "特徴の近い件をまとまりに分ける", "item": "problems",
        "takes": "features", "gives": "clusters",
        "settings": {"min_count": 3, "max_count": 12}},
    "compare_sets": {
        "title": "挙げた 2 組が離れているかを測る", "item": "check",
        "takes": "clusters", "gives": None,
        "settings": {"column": None, "first": None, "second": None,
                     "together": None, "near": 10, "wanted": 0.8}},
    "show_representatives": {
        "title": "まとまりごとに代表を見せる", "item": "use",
        "takes": "clusters", "gives": None, "settings": {"count": 5}},
}

# 何の問題かの名前から, それを解く部品. 「曲のクラスタリング」のように, 前に「〜の」
# が付いてもよい
KIND_BLOCKS = {
    "表現学習": "public_features", "特徴抽出": "public_features",
    "特徴の抽出": "public_features", "埋め込み": "public_features",
    "クラスタリング": "split_clusters", "グループ分け": "split_clusters",
}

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
    "model": "text", "layer": "count", "seconds": "positive",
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
    rows = content_kind_of(problem) is None and any(
        is_answered(get_value(problem, key))
        for key in ("data.source", "information.columns"))
    used = bool(names) and None not in names and not is_chained(problem) and (
        get_value(problem, f"{PART}.role") not in (COMPOSE, OWN)
    ) and not (rows and names == ["split_clusters"])

    return used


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
        fault = ("まとまりの数は、min_count を 2 以上、max_count を min_count 以上"
                 "にしてください。")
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
        f"「{kinds[-1]}」で作った{FORMS[form]}を使う部品がまだありません。"
        "「クラスタリング」のように、その後で何をするかも書いてください。")

    return [*names, *last], fault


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
    fault = chained_blocks(kinds)[1]
    if not fault and content not in FEATURE_MODELS and is_answered(
        get_value(problem, "data.source")
    ):
        given = INPUT_NAMES.get(str(input_kind_of(problem)))
        told = f"入れたデータは{given}です。" if given else (
            "入れたデータはそのどれでもありません。")
        # 表はそのまま分けられる
        other = ("表の行を分けるなら、何の問題かは「クラスタリング」だけを書いて"
                 "ください。") if given == INPUT_NAMES["table"] and (
            "split_clusters" in map(block_of, kinds)) else ""
        fault = (f"「{kinds[0]}」の部品が受け取れるのは画像、文、音声です。"
                 f"{told}{other}")
    settings = (problem.get(BLOCKS_KEY) or {}).get("public_features") or {}
    if not fault and content in FEATURE_MODELS and content != "audio" and (
        settings.get("seconds") is not None
    ):
        fault = "public_features の seconds (読む長さ) を書けるのは音声だけです。"
    if not fault and (problem.get(BLOCKS_KEY) or {}).get("compare_sets") and (
        is_answered(get_value(problem, "data.source"))
        and sets_of(problem) is None
        and block_settings(problem, "compare_sets")["column"]
    ):
        fault = ("blocks に書いた、比べる 2 組を見つけられません。データのフォルダ"
                 "の表に、その列と 2 件以上の値があるかを見てください。")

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
    text = (written_reduction(problem).get("check") or {}).get("text") or ""
    sets = compared_sets(problem, text,
                         block_settings(problem, "compare_sets"))

    return sets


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
        ていなければ空)
    """
    if settings_fault(problem.get(BLOCKS_KEY)) or block_fault(problem) or (
        content_kind_of(problem) is None
    ):
        return []
    settings = {block["name"]: block["settings"]
                for block in planned_blocks(problem)}
    texts = [
        *feature_texts(settings["public_features"]),
        *cluster_texts(settings["split_clusters"]),
        ("show_representatives", "use",
         f"まとまりごとに、代表の {settings['show_representatives']['count']} "
         "件を見せる"),
        *sets_texts(settings.get("compare_sets")),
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
        texts.append((name, "data", "音声は 1 件ごとに、真ん中の "
                      f"{settings['seconds']:g} 秒だけを使う"))

    return texts


def cluster_texts(settings: dict) -> list[tuple[str, str, str]]:
    """
    まとまりの数の決め方を文にする関数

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
    text = (f"まとまりの数は {low} にする" if low == high else
            f"まとまりの数は {low} から {high} の中で、分け直しても同じ分かれ方にな"
            "りやすい数にする")
    texts = [("split_clusters", "problems", text)]

    return texts


def sets_texts(settings: Optional[dict]) -> list[tuple[str, str, str]]:
    """
    比べる 2 組と, 離れているとみなす決まりを文にする関数

    Parameters
    ----------
    settings: Optional[dict]
        compare_sets の設定 (比べる 2 組が見つからなければ None)

    Returns
    ----------
    texts: list[tuple[str, str, str]]
        部品の名前, 項目, 文の並び
    """
    if settings is None:
        lines = ["比べる 2 組を確かめ方の文とデータの表から読み取れないので、分け直"
                 "しても同じ分かれ方になるかだけを測る"]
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
