from typing import Any, Optional

from ml_quest.check import finding
from ml_quest.frames import (
    ASSEMBLY_PAIRS, BUNDLE_FORMS, DEFAULT_DECODING, OUTPUT_PARTS,
    TEXT_DECODINGS, frame_of
)
from ml_quest.handoff import assembly_of, learned_levels, uplift_learner
from ml_quest.model_names import (
    COND_INPUT, CONTROL_OUTPUT, EMBEDDING_OUTPUT, FEATURE_INPUT, ITEM_INPUT,
    OUTCOME_OUTPUT, QUANTILES_OUTPUT, RECON_OUTPUT, SCORE_OUTPUT,
    SIMILARITY_OUTPUT, TREATED_OUTPUT, UNITS_OUTPUT, USER_INPUT
)
from ml_quest.problem import active_value, content_kind_of, upgrade_problem
from ml_quest.questions import PART
from ml_quest.skeleton import skeleton_type

# 表と画像の生成の時刻の入力の型 (骨組みの noise_inputs と同じ. もう 1 つの
# 入力が雑音を加えた行か画像)
TIME_DTYPE = "int64"

# 最後の大きさの鍵ごとの説明 (骨組みの確認の文と同じ言葉). 鍵は
# ML-ModelControl の同梱の例の書き換える引数 (example_args) と同じ名前で,
# 名前は ML-ModelControl の ARG_NAMES の名前と同じ (ML-Quest は
# ML-ModelControl に依存できないので, 両方を入れた環境のテストで確かめる).
# condition は画像の生成の条件の次元で, 約束の項目には使わない (データセット
# から求める処理が使う側にまだ無く, 学習のスクリプトが確かめるため).
# vocabulary は型 assembly の文の語彙の数で, 学習済みの重みで決まるので
# ML-ModelControl の書き換える引数には無い. classes は型 assembly の時間の
# 区間のクラスの数, channels は雑音の除去の音声と数値の配列のチャンネルの
# 数 (数値の配列は出力の最後の次元でなく, 件数の次の次元)
WIDTH_LABELS = {
    "features": "学習に使う列の数",
    "users": "学習用のユーザーの数",
    "items": "学習用のアイテムの数",
    "levels": "学ぶ水準の数",
    "observations": "観測の要素の数",
    "actions": "行動の数か次元の数",
    "condition": "条件の次元",
    "vocabulary": "語彙の数",
    "classes": "クラス数",
    "channels": "チャンネル数",
}

# 型 assembly の出力の部品ごとの約束. 出力の説明, 推論パッケージの出力の
# 形, 1 件の出力の大きさと, 戻し方ごとの, 出力の部品が足す名前の決まった
# 入力 (1 語ずつ生成する文の教師の並び). 文は, 出力が入力にそろうかと推論
# の手順も戻し方で決まる (frames.py の TEXT_DECODINGS). 戻し方はデータ
# セットのレシピで決まるので, 渡されなければ DEFAULT_DECODING で約束を
# 作る. 戻し方の無い部品 (時間の区間, 雑音の除去, 数値の配列) は, 足す入力
# (inputs), 入力にそろうか (aligned), 推論の手順 (procedure) を 1 つずつ
# 持つ. data は入力の種類で決まるデータの入力 (ASSEMBLY_DATA_INPUTS) の
# 代わりの項目で, 部品が学習済みのモデルの前処理でなく波形や配列をそのまま
# 受ける場合に持つ
ASSEMBLY_CONTRACTS: dict[str, dict] = {
    "text": {
        "output": "語彙ごとの logits (件数 × 並びの長さか刻み × 語彙の数)",
        "form": "text",
        "per_item": "文 1 つ (語彙の番号の並びを文に戻したもの)",
        "inputs": {
            "autoregressive": [
                ("decoder_input_ids",
                 "教師の文の番号の並び (始まりの番号から始まる int64 の並び)",
                 "int64"),
            ],
            "ctc": [],
        },
    },
    "segments": {
        "output": "刻みごとのクラスの logits (件数 × 刻みの数 × クラスの数)",
        "form": "segments",
        "per_item": "区間の並び (始まりの秒、終わりの秒、ラベル)",
        "inputs": [], "aligned": True, "procedure": None,
    },
    "denoise": {
        "output": "雑音を除いた波形 (件数 × チャンネルの数 × 標本の数)",
        "form": "audio",
        "per_item": "音声 1 つ (チャンネルの数 × 標本の数の波形)",
        "inputs": [], "aligned": True, "procedure": None,
        "data": [(None, "データセットの入力 (雑音の入った音声の波形)",
                  None)],
    },
    "array": {
        "output": "正解と同じ形の、標準化した配列 (件数 × チャンネルの数 × "
                  "空間の大きさ)",
        "form": "array",
        "per_item": "配列 1 つ (チャンネルの数 × 空間の大きさ)",
        "inputs": [], "aligned": False, "procedure": None,
        "data": [(None, "データセットの入力 (チャンネルごとに標準化した配列)",
                  None)],
    },
}

# 型 assembly のデータの入力の項目 (入力の種類ごと). 項目は名前, 説明, 型.
# 音声と画像は前処理で名前が決まる 1 つなので名前を問わない (Whisper の
# 特徴の抽出なら input_features, ViT の画像の前処理なら pixel_values).
# 文は学習済みのモデルの tokenizer で番号にした input_ids と attention_mask の
# 2 つで, 学習のスクリプトは ML-EDA の model_inputs の名前で渡す
ASSEMBLY_DATA_INPUTS = {
    "audio": [(None, "データセットの入力 (音声の特徴. 注意のマスクを返す学習済みの"
               "モデルはまだ使えない)", None)],
    "image": [(None, "データセットの入力 (画像の画素の値)", None)],
    "text": [
        ("input_ids", "元の文を番号にした並び (int64)", "int64"),
        ("attention_mask", "元の文の注意のマスク (1 が文, 0 が詰め物)",
         "int64"),
    ],
}


def entry(
    name: Optional[str], text: str, width: Optional[str] = None,
    size: Optional[int] = None, label: Optional[str] = None,
    dtype: Optional[str] = None, offset: int = 0, optional: bool = False
) -> dict:
    """
    骨組みの約束の入力か出力の 1 項目を作る関数

    Parameters
    ----------
    name: Optional[str]
        名前 (None は名前を問わない)
    text: str
        項目の説明
    width: Optional[str] = None
        形の最後の大きさの鍵 (WIDTH_LABELS の鍵. 決まらなければ None)
    size: Optional[int] = None
        問題の設定か骨組みで決まる最後の大きさ (決まらなければ None)
    label: Optional[str] = None
        最後の大きさの説明 (None なら鍵の説明. 鍵が無ければ None)
    dtype: Optional[str] = None
        骨組みが型で入力を見分ける場合の型 (他は None)
    offset: int = 0
        渡した鍵の数に足す数 (効果の見積もりの s_learner の処置の列の 1)
    optional: bool = False
        定義に無くてもよい入力か (画像の生成の条件)

    Returns
    ----------
    item: dict
        name, dtype, width, size, label, text, offset, optional
    """
    # 説明は鍵の説明を既定に
    if label is None and width is not None:
        label = WIDTH_LABELS[width]
    item = {"name": name, "dtype": dtype, "width": width, "size": size,
            "label": label, "text": text, "offset": offset,
            "optional": optional}

    return item


def contract_of(
    kind: str, inputs: list[dict], outputs: list[dict], extra_outputs: bool
) -> dict:
    """
    骨組みの約束の辞書を作る関数

    Parameters
    ----------
    kind: str
        骨組みの型 (SKELETON_TYPES のどれか)
    inputs: list[dict]
        入力の項目の並び
    outputs: list[dict]
        出力の項目の並び
    extra_outputs: bool
        約束に無い出力を持ってよいか

    Returns
    ----------
    contract: dict
        skeleton, inputs, outputs, extra_outputs
    """
    # 画面と文書にそのままの形
    contract = {"skeleton": kind, "inputs": inputs, "outputs": outputs,
                "extra_outputs": extra_outputs}

    return contract


def named_contract(problem: dict, kind: str) -> Optional[dict]:
    """
    入力と出力の名前を決めた骨組みの約束を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    kind: str
        骨組みの型

    Returns
    ----------
    contract: Optional[dict]
        骨組みの約束 (名前を決めた骨組みでなければ None)
    """
    # 骨組みの型ごとの入力と出力 (他の出力も持てる)
    row = "行の特徴"
    encoded = "エンコード後の列数"
    if kind == "anomaly":
        inputs = [entry(FEATURE_INPUT, row, "features")]
        outputs = [entry(RECON_OUTPUT, "入力と同じ形の再構成", "features")]
    elif kind == "rank":
        inputs = [entry(USER_INPUT, "ユーザーの番号のワンホット", "users"),
                  entry(ITEM_INPUT, "アイテムの番号のワンホット", "items")]
        outputs = [entry(SCORE_OUTPUT, "ユーザーとアイテムの全ての組の点数の表")]
    elif kind == "group":
        inputs = [entry(FEATURE_INPUT, row, "features", label=encoded)]
        outputs = [entry(EMBEDDING_OUTPUT, "行の埋め込み"),
                   entry(SIMILARITY_OUTPUT, "全ての組の類似度の表")]
    elif kind == "uplift" and uplift_learner(problem) == "s_learner":
        inputs = [entry(FEATURE_INPUT, "行の特徴と、最後の列の処置 (1 か 0)",
                        "features",
                        label="特徴の列と処置の列の数 (学習に使う列の数 + 1)",
                        offset=1)]
        outputs = [entry(OUTCOME_OUTPUT, "結果の予測", size=1)]
    elif kind == "uplift":
        inputs = [entry(FEATURE_INPUT, "行の特徴 (処置の列は入れない)",
                        "features", label="処置の列を除いた学習に使う列の数")]
        outputs = [entry(TREATED_OUTPUT, "処置したときの結果の予測", size=1),
                   entry(CONTROL_OUTPUT, "処置しないときの結果の予測", size=1)]
    elif kind == "price":
        inputs = [entry(FEATURE_INPUT, "行の特徴 (最後の列が値段)",
                        "features", label="特徴の列と値段の列の数")]
        outputs = [entry(UNITS_OUTPUT, "販売数の予測", size=1)]
    elif kind == "demand":
        inputs = [entry(FEATURE_INPUT, row, "features")]
        outputs = [entry(QUANTILES_OUTPUT, "水準の小さい順の分位点",
                         "levels", size=len(learned_levels(problem)))]
    else:
        return None
    contract = contract_of(kind, inputs, outputs, True)

    return contract


def assembly_contract(
    problem: dict, decoding: Optional[str] = None
) -> Optional[dict]:
    """
    型 assembly の約束を返す関数

    入力は, 入力の種類で決まるデータの入力 (ASSEMBLY_DATA_INPUTS. 部品の
    約束が data を持てばその項目) に, 出力の部品が戻し方ごとに足す名前の
    決まった入力を加えたもの. 出力は
    出力の部品の 1 つと, 文では無くてもよい lengths (件ごとの有効な出力の
    長さ)

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    decoding: Optional[str] = None
        データセットのレシピの文の戻し方 (recipe_decoding の値. None は
        DEFAULT_DECODING). 戻し方の無い部品 (時間の区間, 雑音の除去,
        数値の配列) では使わない

    Returns
    ----------
    contract: Optional[dict]
        約束 (contract_of の形に frame, form, per_item, procedure,
        decoding を足し, 出力の項目に shape と aligned を足したもの.
        戻し方の無い部品の decoding は None. 型 assembly でなければ None)

    Raises
    ----------
    ValueError
        文で知らない戻し方の場合
    """
    # 部品の組 (受け渡しの assembly と同じ)
    found = assembly_of(problem)
    if found is None:
        return None
    part = ASSEMBLY_CONTRACTS[found["output_part"]]
    data = part.get("data") or ASSEMBLY_DATA_INPUTS[
        str(content_kind_of(problem))
    ]

    # 戻し方の無い部品は, 部品の約束の足す入力, そろうか, 手順のまま
    if isinstance(part["inputs"], list):
        decoding = None
        added = part["inputs"]
        traits = {"aligned": part["aligned"],
                  "procedure": part["procedure"]}
    else:
        decoding = decoding or DEFAULT_DECODING
        if decoding not in TEXT_DECODINGS:
            raise ValueError(
                f"データセットのレシピの文の戻し方 {decoding} は、今のテンプレート"
                f"にありません (書き出せるのは "
                f"{'、'.join(TEXT_DECODINGS)})。新しいバージョンの ML-EDA で"
                "データセットを書き出し直してください。"
            )
        added = part["inputs"][decoding]
        traits = TEXT_DECODINGS[decoding]
    inputs = [entry(name, text, dtype=dtype)
              for name, text, dtype in [*data, *added]]
    output = {**entry(None, part["output"], found["width"]),
              "shape": found["shape"], "aligned": traits["aligned"]}
    lengths = {**entry("lengths", "件ごとの有効な出力の長さ",
                       optional=True),
               "shape": "vector", "aligned": False}
    outputs = [output] if decoding is None else [output, lengths]
    contract = contract_of("assembly", inputs, outputs, False)
    frame = next(OUTPUT_PARTS[name][0]
                 for name, pair in ASSEMBLY_PAIRS.items()
                 if pair["id"] == found["output_part"])
    contract.update({"frame": frame, "form": part["form"],
                     "per_item": part["per_item"],
                     "procedure": traits["procedure"],
                     "decoding": decoding})

    return contract


def free_contract(kind: str) -> Optional[dict]:
    """
    入力と出力の名前を問わない骨組みの約束を返す関数

    Parameters
    ----------
    kind: str
        骨組みの型

    Returns
    ----------
    contract: Optional[dict]
        骨組みの約束 (名前を問わない骨組みでなければ None)
    """
    # 生成は時刻を型で見分け, 方策は観測と行動を 1 つずつ (他の出力は
    # 持てない). 画像の生成は, データセットに目的の値があれば名前の決まった
    # 条件の入力も受ける
    time = entry(None, "時刻", dtype=TIME_DTYPE)
    encoded = "エンコード後の列数"
    if kind == "table":
        inputs = [entry(None, "ノイズを加えた行", "features", label=encoded),
                  time]
        outputs = [entry(None, "ノイズの予測", "features", label=encoded)]
    elif kind == "generate":
        inputs = [entry(None, "ノイズを加えた画像"), time,
                  entry(COND_INPUT,
                        "条件のベクトル (クラスの目的の値のあるデータセットの場合)",
                        optional=True)]
        outputs = [entry(None, "ノイズの予測")]
    elif kind == "policy":
        inputs = [entry(None, "観測", "observations")]
        outputs = [entry(None, "行動", "actions")]
    else:
        return None
    contract = contract_of(kind, inputs, outputs, False)

    return contract


def model_contract(
    problem: dict, decoding: Optional[str] = None
) -> Optional[dict]:
    """
    骨組みの学習のスクリプトがモデルの定義に求める入力と出力の約束を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 はバージョン 2 に移して見る)
    decoding: Optional[str] = None
        型 assembly の文の, データセットのレシピの戻し方 (recipe_decoding
        の値). None は既定の戻し方. 他の型では使わない

    Returns
    ----------
    contract: Optional[dict]
        skeleton (骨組みの型), inputs と outputs (name, dtype, width, size,
        label, text, offset, optional の項目の並び), extra_outputs (約束に無い出力を持って
        よいか), frame (枠の名前), form (推論パッケージの出力の形),
        per_item (1 件の出力の大きさの説明). 型 assembly は procedure と
        decoding も. 約束の無い骨組み (定義を持たないか, 入力の形をデータ
        セットの model_inputs で決める) と
        機械学習を使わない場合は None
    """
    # 機械学習を使わない場合と, 定義の無い距離に基づく度合いの除外
    upgraded = upgrade_problem(problem)
    kind = skeleton_type(upgraded)
    if kind is None:
        return None
    if kind == "anomaly" and (
        active_value(upgraded, f"{PART}.anomaly.score") != "autoencoder"
    ):
        return None

    # 型 assembly は出力の部品の約束を必ず返す
    if kind == "assembly":
        contract = assembly_contract(upgraded, decoding)
        return contract

    # 名前を決めた骨組みか, 名前を問わない骨組み. 枠の名前, 推論
    # パッケージの出力の形, 1 件の出力の大きさを足す (約束のある型は
    # 出力の形が 1 つ)
    contract = named_contract(upgraded, kind) or free_contract(kind)
    if contract is None:
        return None
    forms, per_item = BUNDLE_FORMS[kind]
    contract.update({"frame": frame_of(kind), "form": forms[0],
                     "per_item": per_item})

    return contract


def spec_entries(spec: Any, key: str) -> dict:
    """
    定義の辞書から入力か出力の辞書を取り出す関数

    Parameters
    ----------
    spec: Any
        ML-ModelControl の定義を読んだもの
    key: str
        inputs か outputs

    Returns
    ----------
    entries: dict
        名前から中身 (辞書でなければ空)
    """
    # 崩れた定義は空の辞書
    entries = spec.get(key) if isinstance(spec, dict) else None
    if not isinstance(entries, dict):
        entries = {}

    return entries


def free_names(
    free: list[dict], rest: list[str], inputs: dict
) -> tuple[list[tuple[dict, str]], list[dict]]:
    """
    名前を問わない入力の項目に, 定義の入力の名前を当てる関数

    Parameters
    ----------
    free: list[dict]
        名前を問わない入力の項目
    rest: list[str]
        約束の名前に無い, 定義の入力の名前
    inputs: dict
        定義の入力 (名前から shape と dtype)

    Returns
    ----------
    matched: list[tuple[dict, str]]
        項目と当てた名前の組
    found: list[dict]
        確認 (数か型が合わない)
    """
    # 数が違う場合は当てずにエラー
    texts = "、".join(item["text"] for item in free)
    if len(rest) != len(free):
        found = [finding("error", "inputs",
                         f"定義の入力を {len(free)} つ ({texts}) にして"
                         f"ください (今は {list(inputs)})")]
        return [], found

    # 型で見分ける項目から当て, 残りは順に当てる形
    matched = []
    found = []
    left = list(rest)
    typed = [item for item in free if item["dtype"]]
    for item in typed:
        hits = [name for name in rest if isinstance(inputs[name], dict)
                and inputs[name].get("dtype") == item["dtype"]]
        if len(hits) != 1:
            found.append(finding(
                "error", "inputs",
                f"定義の入力のうち dtype が {item['dtype']} のもの "
                f"({item['text']}) を 1 つにしてください (今は {hits})"
            ))
            continue
        matched.append((item, hits[0]))
        left.remove(hits[0])
    if not found:
        matched += list(zip(
            [item for item in free if not item["dtype"]], left
        ))

    return matched, found


def width_findings(
    matched: list[tuple[dict, str]], inputs: dict, widths: dict
) -> list[dict]:
    """
    定義の入力の形の最後の大きさを, 約束の数と比べる関数

    Parameters
    ----------
    matched: list[tuple[dict, str]]
        項目と定義の入力の名前の組
    inputs: dict
        定義の入力 (名前から shape と dtype)
    widths: dict
        最後の大きさの鍵から数

    Returns
    ----------
    found: list[dict]
        確認 (数の分からない鍵と形の無い入力は見ない)
    """
    # 渡した数 (足す数を足す) を, 問題の設定か骨組みで決まる数より先に
    found = []
    for item, name in matched:
        expected = (widths[item["width"]] + item["offset"]
                    if item["width"] in widths else item["size"])
        value = inputs[name]
        shape = value.get("shape") if isinstance(value, dict) else None
        if expected is None or not isinstance(shape, list) or not shape:
            continue
        if shape[-1] != expected:
            found.append(finding(
                "error", f"inputs.{name}",
                f"入力 {name} の最後の次元の大きさを{item['label']} {expected} に"
                f"してください (今は {shape[-1]})"
            ))

    return found


def input_findings(contract: dict, inputs: dict, widths: dict) -> list[dict]:
    """
    定義の入力を骨組みの約束と比べる関数

    Parameters
    ----------
    contract: dict
        骨組みの約束
    inputs: dict
        定義の入力 (名前から shape と dtype)
    widths: dict
        最後の大きさの鍵から数

    Returns
    ----------
    found: list[dict]
        確認
    """
    # 名前を決めた入力の有無
    named = [item for item in contract["inputs"] if item["name"]]
    names = [item["name"] for item in named]
    found = [finding("error", "inputs",
                     f"定義の入力に {item['name']} ({item['text']}) を入れ"
                     "てください")
             for item in named
             if item["name"] not in inputs and not item["optional"]]
    matched = [(item, item["name"]) for item in named
               if item["name"] in inputs]

    # 約束に無い名前の入力か, 名前を問わない入力
    free = [item for item in contract["inputs"] if not item["name"]]
    rest = [name for name in inputs if name not in names]
    if free:
        more, wrong = free_names(free, rest, inputs)
        matched += more
        found += wrong
    else:
        found += [finding("error", f"inputs.{name}",
                          f"入力 {name} はテンプレートが渡さないので除いてください "
                          f"(入力は {'、'.join(names)})")
                  for name in rest]

    # 形の最後の大きさ
    found += width_findings(matched, inputs, widths)

    return found


def output_findings(contract: dict, outputs: dict) -> list[dict]:
    """
    定義の出力を骨組みの約束と比べる関数

    Parameters
    ----------
    contract: dict
        骨組みの約束
    outputs: dict
        定義の出力 (名前から出どころ)

    Returns
    ----------
    found: list[dict]
        確認 (出力は形を持たないので, 名前と数だけ)
    """
    # 名前を決めた出力の有無と, 他の出力を持てない骨組みの数
    found = [finding("error", "outputs",
                     f"定義の出力に {item['name']} ({item['text']}) を入れ"
                     "てください")
             for item in contract["outputs"]
             if item["name"] and item["name"] not in outputs
             and not item["optional"]]
    count = len(contract["outputs"])
    least = len([item for item in contract["outputs"]
                 if not item["optional"]])
    if not contract["extra_outputs"] and not least <= len(outputs) <= count:
        texts = "、".join(item["text"] for item in contract["outputs"])
        found.append(finding("error", "outputs",
                             f"定義の出力を {count} つ ({texts}) にして"
                             f"ください (今は {list(outputs)})"))

    return found


def check_model_contract(
    problem: dict, spec: Any, widths: Optional[dict] = None,
    decoding: Optional[str] = None
) -> list[dict]:
    """
    モデルの定義が骨組みの約束に合うかを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 はバージョン 2 に移して見る)
    spec: Any
        ML-ModelControl の定義を読んだもの (辞書でなければ入力と出力が無い
        とみなす. inputs は名前から shape と
        dtype, outputs は名前から出どころ)
    widths: Optional[dict] = None
        最後の大きさの鍵 (features, users, items, levels, observations,
        actions) から数 (無い鍵は約束の size だけで見る)
    decoding: Optional[str] = None
        型 assembly の文の, データセットのレシピの戻し方 (recipe_decoding
        の値. None は既定の戻し方)

    Returns
    ----------
    found: list[dict]
        確認 (level, id, message. level は error, id は直す場所. 約束が
        無ければ空)
    """
    # 約束の無い骨組みは確認無し
    contract = model_contract(problem, decoding)
    if contract is None:
        return []

    # 入力と出力と約束の比べ
    found = input_findings(contract, spec_entries(spec, "inputs"),
                           widths or {})
    found += output_findings(contract, spec_entries(spec, "outputs"))

    return found
