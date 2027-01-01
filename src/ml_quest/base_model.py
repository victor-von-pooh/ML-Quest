"""
モデルの元にする公開のモデルと層の, 問題の設定への記録 (base)

どの公開のモデルのどの層に知りたい情報が残っているかを測ると, その層から
モデルを組める. 選んだモデルと層を問題の設定に残し, レシピの下書きと勧める
テンプレートを, 選んだモデルと層にそろえる. 使う人に聞く答えではないので問いには
せず, 測った側 (ML-Studio) が書く
"""

import copy
from typing import Any, Optional

from ml_quest.names import METHOD_NAMES
from ml_quest.parts import is_chained, part_problem, parts_of
from ml_quest.problem import (
    BY_ID, active_value, applies, content_kind_of, get_value
)
from ml_quest.questions import BASED_METHODS, BASED_TEXT, PART

# 記録の場所
BASE_KEY = "base"

# 公開のモデルに渡すデータの種類と, 画面の名前
BASE_KIND_NAMES = {"audio": "音声", "image": "画像", "text": "文"}

# 選んだ層の特徴から組む同梱の例 (ML-ModelControl). キーは入力の種類と
# タスク. 層を選べる部品の後ろに全結合の頭を置いた例で, 頭の出力はクラスの
# 数か正解の列の数
LAYER_EXAMPLES = {
    ("audio", "classification"): "pretrained_layer_audio_classifier",
    ("audio", "regression"): "pretrained_layer_audio_regressor",
    ("image", "classification"): "pretrained_layer_image_classifier",
    ("image", "regression"): "pretrained_layer_image_regressor",
    ("text", "classification"): "pretrained_layer_text_classifier",
    ("text", "regression"): "pretrained_layer_text_regressor",
}

# 同梱の例の, 公開のモデルを読むノードの名前
LAYER_NODE = "backbone"

# レシピの下書きでそろえる値. 音声の周波数は記録に無いときの既定, 秒数,
# 画像の 1 辺, 文の番号の並びの長さは, どれも同梱の例の入力の形と同じ
BASE_RATE, BASE_SECONDS, BASE_SIDE, BASE_LENGTH = 16000, 5, 224, 128

# 反映したレシピの直す所を伝える文で, 手順と引数を呼ぶ画面の名前. 持ち主は
# ML-EDA の STEP_NAMES と PARAM_NAMES (同じことを tests/test_names.py で確か
# める)
BASE_STEP_NAMES = {
    "fix_length": "長さの統一",
    "pretrained_feature_extractor": "学習済みのモデルの特徴の抽出",
    "pretrained_image_processor": "学習済みのモデルの画像の前処理",
    "pretrained_tokenizer": "学習済みのモデルの tokenizer でトークン化",
    "resample": "リサンプリング",
    "resize": "画像のリサイズ",
}
BASE_PARAM_NAMES = {
    "model": "学習済みのモデルの名前", "rate": "標本化の周波数",
    "revision": "モデルのリビジョン",
}

# 層を選べる部品が中で行うので, レシピでかけない前処理と, 代わりに大きさか
# 長さをそろえる手順
BASE_REPLACED_STEPS = {
    "audio": ("pretrained_feature_extractor", "fix_length"),
    "image": ("pretrained_image_processor", "resize"),
}


def is_whole(value: Any, minimum: int) -> bool:
    """
    値が下限以上の整数 (真偽値を除く) かを返す関数

    Parameters
    ----------
    value: Any
        値
    minimum: int
        下限

    Returns
    ----------
    whole: bool
        下限以上の整数か
    """
    whole = (isinstance(value, int) and not isinstance(value, bool)
             and value >= minimum)

    return whole


def has_base_shape(value: Any) -> bool:
    """
    元にする公開のモデルの記録の形かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    fits: bool
        種類 (kind) が決まったどれかで, 名前 (name) が空でない文字で,
        バージョン (revision) は無いか空でない文字, 層 (layer) は無いか 0
        以上の整数, 周波数 (rate) は無いか 1 以上の整数か
    """
    if not isinstance(value, dict) or value.get("kind") not in tuple(
        BASE_KIND_NAMES
    ):
        return False
    name, revision = value.get("name"), value.get("revision")
    layer, rate = value.get("layer"), value.get("rate")
    fits = (
        isinstance(name, str) and bool(name.strip())
        and (revision is None or (isinstance(revision, str)
                                  and bool(revision.strip())))
        and (layer is None or is_whole(layer, 0))
        and (rate is None or is_whole(rate, 1))
    )

    return fits


def with_base(problem: dict, base: Optional[dict]) -> dict:
    """
    元にする公開のモデルを書いた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (元は変えない)
    base: Optional[dict]
        kind (audio, image か text), name (公開のモデルの名前), revision
        (配布元での変更の番号. 無ければ main), layer (層の番号. 0 は最初の
        層に入る前, n は n 番目の層の後. 無ければ最後の層), rate (音声の
        モデルが受け取る周波数. 無ければ BASE_RATE). None なら記録を除く

    Returns
    ----------
    copied: dict
        base を入れた (除いた) 問題の設定

    Raises
    ----------
    ValueError
        base の形が違う場合
    """
    if base is not None and not has_base_shape(base):
        raise ValueError(
            "元にする公開のモデルには、データの種類 (kind: audio, image, text "
            "のどれか) と名前 (name) が必要です。層の番号 (layer) を書くとき"
            "は 0 以上の整数に、周波数 (rate) を書くときは 1 以上の整数にして"
            "ください。"
        )
    copied = copy.deepcopy(problem)
    copied.pop(BASE_KEY, None)
    if base is not None:
        # 周波数は音声だけ. 知らない項目は残さない
        copied[BASE_KEY] = {
            key: base[key].strip() if isinstance(base[key], str)
            else base[key]
            for key in ("kind", "name", "revision", "layer", "rate")
            if base.get(key) is not None
            and (key != "rate" or base["kind"] == "audio")
        }

    return copied


def base_of(problem: Any) -> Optional[dict]:
    """
    問題の設定から, 元にする公開のモデルの記録を読む関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    base: Optional[dict]
        kind, name, revision, layer, rate (書いていない項目は None). 無いか,
        形が違えば None
    """
    value = problem.get(BASE_KEY) if isinstance(problem, dict) else None
    if not has_base_shape(value):
        return None
    base = {key: value.get(key)
            for key in ("kind", "name", "revision", "layer", "rate")}

    return base


def has_layer_example(problem: dict, base: dict) -> bool:
    """
    層から組む例のある課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    base: dict
        base_of の値

    Returns
    ----------
    found: bool
        今の答えのタスクに, その種類のモデルの層から組む例があるか. 列の
        予測でなければタスクの答えは使われないので False
    """
    task = active_value(problem, f"{PART}.task")
    found = (base["kind"], task) in LAYER_EXAMPLES

    return found


def used_base(problem: dict, input_kind: Optional[str]) -> Optional[dict]:
    """
    レシピの下書きとテンプレートに使う, 元にする公開のモデルの記録を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    input_kind: Optional[str]
        データセットの入力の種類 (column_model_example の input_kind)

    Returns
    ----------
    base: Optional[dict]
        base_of の値. 列の予測を学習済みの重みを元に学ぶのでないか, 入力の種類か
        タスクが合わなければ None
    """
    # 入れたデータの種類, 作り方, タスクの全てが合うか
    base = base_of(problem)
    if base is None or base["kind"] != input_kind:
        return None
    based = active_value(problem, f"{PART}.method") in BASED_METHODS
    found = base if based and has_layer_example(problem, base) else None

    return found


def recipe_fault(problem: dict, recipe: Any) -> Optional[str]:
    """
    データの分析の段階から反映したレシピが, 元にする公開のモデルに合わない
    とき, 直す所を伝える文を返す関数

    反映したレシピは, モデルを後から選んでも選び直しても替わらない. 合わない
    まま学習へ進むと, 書き出したデータセットを作り直すことになる

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 1 つ)
    recipe: Any
        反映したレシピ (無ければ None)

    Returns
    ----------
    text: Optional[str]
        直す所の文. レシピが無いか, 記録を使わないか, 合っていれば None
    """
    base = used_base(problem, content_kind_of(problem))
    if base is None or not isinstance(recipe, dict):
        return None
    listed = recipe.get("item_steps")
    steps = [step for step in (listed if isinstance(listed, list) else [])
             if isinstance(step, dict)]

    # 部品の中で行う前処理
    fixes = []
    done, instead = BASE_REPLACED_STEPS.get(base["kind"], (None, None))
    if done is not None and any(step.get("op") == done for step in steps):
        fixes.append(f"「{BASE_STEP_NAMES[done]}」を"
                     f"「{BASE_STEP_NAMES[instead]}」に替え")

    # 音声の周波数か, 文を番号にするモデル (それぞれ最後の手順の値. 変更の
    # 番号は, 書いていなければ main)
    wanted = {step["op"]: step for step in base_item_steps(base)}
    unknown = not fixes
    for op, names in (("resample", ("rate",)),
                      ("pretrained_tokenizer", ("model", "revision"))):
        if op not in wanted:
            continue
        found = [{"revision": "main", **step} for step in steps
                 if step.get("op") == op]
        wrong = [name for name in names if name in wanted[op]
                 and (not found or found[-1].get(name) != wanted[op][name])]
        if wrong:
            # そろえる手順の無い音声は, 元のファイルの周波数のまま
            unknown = unknown and op == "resample" and not found
            values = "、".join(f"「{BASE_PARAM_NAMES[name]}」を "
                              f"{wanted[op][name]}" for name in wrong)
            fixes.append(f"「{BASE_STEP_NAMES[op]}」"
                         + ("の" if found else "を足して、")
                         + f"{values} にし")
    if not fixes:
        return None
    text = (f"反映したレシピは、元にする公開のモデル ({base_text(base)}) に"
            + ("合うかを確かめられません。" if unknown else "合っていません。")
            + f"データの分析の段階で、{'、'.join(fixes)}、"
            "データセットを書き出し直してください")

    return text


def based_method(
    problem: dict, task: Any, answered: Any, alone: bool
) -> Optional[str]:
    """
    元にする公開のモデルの記録を使う, 作り方の答えを返す関数

    段の型が, 記録を使わない作り方を入れないようにするため

    Parameters
    ----------
    problem: dict
        型の答えを入れた後の問題の設定 (バージョン 3. 段に分けた問題は, 段を
        取り出した問題). 入れる前の設定では, まだ聞いていない答えを見落とす
    task: Any
        型が入れるタスク. 入れない型なら None
    answered: Any
        型の答えを入れる前の, 作り方の答え
    alone: bool
        段が 1 つだけか. 段に分けた問題では, 入れたデータの種類が記録と同じ
        段だけが記録を使う

    Returns
    ----------
    method: Optional[str]
        作り方の値. 記録を使う作り方に答えていれば, その答え. まだなら, 選ん
        だ層の特徴の上に頭だけを学習するもの. 記録が無いか, その型では使えな
        ければ None
    """
    # 層から組む例のあるタスクで, 入れたデータの種類が合うか
    base = base_of(problem)
    if base is None or (base["kind"], task) not in LAYER_EXAMPLES:
        return None
    kind = content_kind_of(problem)
    waiting = kind is None and alone and not is_table(problem, base)
    if kind != base["kind"] and not waiting:
        return None
    method = answered if answered in BASED_METHODS else BASED_METHODS[0]

    return method


def base_faults(problem: dict) -> list[tuple[str, str, str]]:
    """
    元にする公開のモデルの記録を使えない理由と, 使うために直す所を返す関数

    選んだモデルと層を, 知らないうちに使わないままにしないため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段に分けた問題も)

    Returns
    ----------
    faults: list[tuple[str, str, str]]
        確認の強さ (warning か info), 直す所, 文. 記録が無いか, どれかの段で
        使い, 反映したレシピも合うか, 使うかを決める答えがまだ無ければ空.
        作り方をまだ選んでいなければ, 使う作り方を伝える
    """
    # 記録の形
    if BASE_KEY not in problem:
        return []
    base = base_of(problem)
    if base is None:
        faults = [("warning", BASE_KEY,
                   "元にする公開のモデルの記録を読めないので、使いません。"
                   "選び直してください")]
        return faults

    # 使う段があるか
    parts = ([part_problem(problem, index)
              for index in range(len(parts_of(problem)))]
             if is_chained(problem) else [problem])
    place = f"{PART}.method" if len(parts) == 1 else BASE_KEY
    if any(used_base(part, content_kind_of(part)) for part in parts):
        texts = [recipe_fault(part, get_value(part, "data.recipe"))
                 for part in parts]
        faults = [("warning", place, text) for text in texts if text]
        return faults

    # 使わない理由. 段に分けた問題では, どの段の理由かが決まらない
    text = f"元にする公開のモデル ({base_text(base)}) は、"
    kind, method = content_kind_of(parts[0]), active_value(
        parts[0], f"{PART}.method"
    )
    asked = applies(parts[0], BY_ID[f"{PART}.method"])
    open_task = applies(parts[0], BY_ID[f"{PART}.task"]) and (
        active_value(parts[0], f"{PART}.task") is None
    )
    level = "info"
    if len(parts) > 1:
        reason = "どの段でも使いません"
    elif is_table(parts[0], base) or (
        kind is not None and kind != base["kind"]
    ):
        reason = (f"{BASE_KIND_NAMES[base['kind']]}のモデルなので、入れた"
                  "データでは使いません")
        if kind not in BASE_KIND_NAMES and method in BASED_METHODS:
            # 表, 点群, 数値の配列, グラフには, 代わりに使う学習済みのモデルの例
            # が無く, 学習が始まらない
            level = "warning"
            reason += ("。このままでは学習が始まりません。使う学習済みのモデルを"
                       "自分で足すのでなければ、作り方を"
                       f"「{METHOD_NAMES['scratch']}」に直してください")
    elif isinstance(method, str) and method not in BASED_METHODS:
        reason = (f"作り方が「{METHOD_NAMES.get(method, method)}」なので、"
                  f"使いません。使うなら、{BASED_TEXT}のどれかを選んでくださ"
                  "い")
    elif not asked and active_value(parts[0], f"{PART}.role") is not None:
        # 式で組み立てるか, 自分で書く
        place, reason = BASE_KEY, "この課題では使いません"
    elif method is None and (has_layer_example(parts[0], base)
                             or open_task):
        reason = f"作り方で{BASED_TEXT}のどれかを選ぶと使います"
    elif kind is not None and method is not None:
        reason = "この課題では使いません"
    else:
        return []
    faults = [(level, place, text + reason)]

    return faults


def is_table(problem: dict, base: dict) -> bool:
    """
    入れたデータが, 選んだモデルに渡す中身の無い表かを返す関数

    表の列に書いた音声や画像の場所は, 足した入力データになり, 記録を使うのは先頭の
    入力データだけ. 数だけを並べた配列のように, 1 件の中身で学ばない読み込みは, 全
    て表とみなす

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 1 つ)
    base: dict
        base_of の値

    Returns
    ----------
    found: bool
        表か. 文のモデルで, 表に文の列があり, 使ってよい列をまだ答えていな
        ければ, 文として読むことがあるので False
    """
    loader = get_value(problem, "data.loader")
    if content_kind_of(problem) is not None or not loader:
        return False
    waiting = (base["kind"] == "text"
               and bool(get_value(problem, "data.text_columns"))
               and active_value(problem, "information.known") is None)

    return not waiting


def base_item_steps(base: dict) -> list[dict]:
    """
    公開のモデルの層を選べる部品に渡す, レシピの 1 件ごとの前処理の下書きを
    返す関数

    特徴を取り出す前処理は部品の中で行うので, 音声と画像では, 学習済みのモデルの
    前処理の手順は置かない

    Parameters
    ----------
    base: dict
        base_of の値

    Returns
    ----------
    steps: list[dict]
        ML-EDA の item_steps. 音声はモデルの周波数の 1 チャンネルの波形,
        画像は大きさをそろえた 3 チャンネル, 文は同じモデルの tokenizer の
        番号
    """
    if base["kind"] == "audio":
        steps: list[dict] = [
            {"op": "resample", "rate": base["rate"] or BASE_RATE},
            {"op": "mix_channels", "channels": 1},
            {"op": "fix_length", "seconds": BASE_SECONDS},
        ]
    elif base["kind"] == "image":
        steps = [
            {"op": "rgb"},
            {"op": "resize", "height": BASE_SIDE, "width": BASE_SIDE},
        ]
    else:
        tokenizer = {"op": "pretrained_tokenizer", "model": base["name"]}
        if base["revision"] is not None:
            tokenizer["revision"] = base["revision"]
        steps = [{**tokenizer, "length": BASE_LENGTH}]

    return steps


def example_params(problem: dict, input_kind: Optional[str]) -> dict:
    """
    勧める同梱の例の部品に入れる値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    input_kind: Optional[str]
        データセットの入力の種類

    Returns
    ----------
    params: dict
        ノードの名前から, 部品の引数の値 (model_name, revision, layer と,
        音声なら sampling_rate) への表. 元にする公開のモデルの記録を使わ
        なければ空 (例のまま)
    """
    base = used_base(problem, input_kind)
    if base is None:
        return {}
    values: dict = {"model_name": base["name"]}
    for key in ("revision", "layer"):
        if base[key] is not None:
            values[key] = base[key]
    if base["kind"] == "audio":
        values["sampling_rate"] = base["rate"] or BASE_RATE
    params = {LAYER_NODE: values}

    return params


def layer_text(base: dict) -> str:
    """
    選んだ層の言い方を, モデルの名前に続ける形で返す関数

    Parameters
    ----------
    base: dict
        base_of の値

    Returns
    ----------
    text: str
        「の」から始まる層の言い方
    """
    layer = base["layer"]
    text = ("の最後の層" if layer is None
            else "の最初の層に入る前 (層 0)" if layer == 0
            else f"の {layer} 番目の層の後 (層 {layer})")

    return text


def base_text(base: dict) -> str:
    """
    元にする公開のモデルと層の言い方を返す関数

    Parameters
    ----------
    base: dict
        base_of の値

    Returns
    ----------
    text: str
        モデルの名前と層
    """
    text = f"{base['name']} {layer_text(base)}"

    return text
