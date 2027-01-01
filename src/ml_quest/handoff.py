import copy
import math
import re
from pathlib import PurePath
from typing import Any, Optional, Union

from ml_quest.apply import decision_threshold
from ml_quest.base_model import LAYER_EXAMPLES, base_of
from ml_quest.check import (
    GUARD_NAMES, check, check_parts, env_id_of, grouped_column,
    guard_numbers,
    is_anomaly_part, is_column_part,
    is_demand_part, is_generate_part, is_group_part,
    is_items_part, is_policy_part, is_price_part, is_rank_part,
    is_uplift_part,
    split_errors, stand_in_metric, undecided_columns, unrecorded_metric
)
from ml_quest.compose_language import writing_names
from ml_quest.compose_role import (
    bundled_uses, compose_texts, has_only_answers, is_composed,
    loading_options, read_composed, unbundled_lines, used_data
)
from ml_quest.content_shapes import COMPLEX_DTYPE
from ml_quest.data import (
    EXPORT_FUNCTIONS, array_example_gap, array_input_shape, array_shapes,
    complex_sides, split_draft
)
from ml_quest.form import (
    FORM_NAMES, GIVES, OWN, SHARED_NAMES, WRITTEN_SHAPES, known_values,
    needs_text, short_label
)
from ml_quest.frames import (
    ASSEMBLY_PAIRS, DEFAULT_DECODING, assembly_output, method_part
)
from ml_quest.names import (
    GROUP_STABILITY_NAMES, ROLE_NAMES, decision_field_name
)
from ml_quest.parts import (
    is_chained, is_final, is_own_part, links_of, part_index, part_name,
    part_outputs, part_problem, parts_of, require_single
)
from ml_quest.problem import (
    DECISION_NAMES, DECISION_OPTIONS, OPTION_NAMES,
    active_value, applies, closed, content_kind_of, content_version,
    data_location, form_answers, get_value, inline, is_answered,
    lacking_needs, role_name, upgrade_problem, used_value
)
from ml_quest.questions import (
    BASED_METHODS, BY_ID, CONSUMERS, CONTENT_LOADERS, DEMAND_HORIZON,
    DEMAND_LEVELS,
    FALLBACKS, FILE_ID_COLUMNS, GUARD_COUNTS, METRICS, PART, TASKS
)
from ml_quest.requirements import required_features
from ml_quest.support import (
    COMPOSE_STEP, NO_TEMPLATE, NOT_WHOLE, SOLVE_STEP, form_support
)

# 機械学習を使わないと答えた問題の設定を渡せない理由の文
NO_ML = "機械学習を使わない問題は後続の段階に渡すものがありません"

# 合うテンプレートの無い問題で, 後ろの段階が要らない理由の文 (段階の進みを出す
# アプリがそのまま使う)
OWN_NEEDS = ("学習のコードを自分で用意する問題なので、この段階は必要ありませ"
             "ん。" + COMPOSE_STEP)

# 書いた式から組み立てる問題で, 要らない段階の理由の文
COMPOSE_NEEDS = {
    "data": "式だけで決まる課題で、手元のデータを使わないので、この段階は必要"
            "ありません。",
    "model": "モデルの定義は、書き出す学習のコードに標準の形で入るので、この段階"
             "は無くても進めます。",
    "infer": "この課題の推論パッケージは、まだ作れません。結果は、学習・評価の"
             "段階で確かめます。",
}

# 学習の後に使う値を書いていない問題で, 推論の段階が要らない理由の文
USES_NEEDS = ("新しいデータで計算する値を書いていないので、この段階は必要ありませ"
              "ん。使うなら、問題の設定の「学習の後に使う値は何ですか」に、値の"
              "名前と式を書いてください。")

# 学習の後に使う値が 1 つに決まった値だけの問題で, 推論の段階が要らない理由の文
SETTLED_NEEDS = ("学習の後に使う値は、新しいデータや座標から計算する値ではないの"
                 "で、この段階は必要ありません。値は、学習・評価の段階の結果で見"
                 "られます。")

# 学習するモデルが無く, 求める値がある問題で, 推論の段階が要らない理由の文
ANSWER_NEEDS = "求めた値そのものが答えです。"

# 計算だけの問題で, 推論の段階が要らない理由の文
CALCULATED_NEEDS = ("計算した値そのものが答えです。学習・評価の段階の結果で見ら"
                    "れます。")

# 式を形から探す問題で, 推論の段階が要らない理由の文
LAW_NEEDS = ("見つけた式そのものが答えです。学習・評価の段階の結果に、長さごとの"
             "式が並びます。")

# 方策の守りの項目 (ML-Found の make_guards と safety_key に渡す答え)
POLICY_KEYS = ["action_limits", "stop", "fallback", "fallback_action",
               "safety_key", "approver"]

# 安全の違反の信号の名前の既定 (ML-Found の safety_key の既定)
DEFAULT_SAFETY_KEY = "cost"

# モデルの定義の形に効く答えのバージョンに, 自作の環境で要素の数だけを
# 入れる方策の安全上の制約の答え
MODEL_GUARD_KEYS = ("action_limits", "stop")

# 一から学習する役割と正解の種類ごとの, モデルの作成のテンプレート
# (ML-ModelControl の同梱の例の名前. 並べる, まとめる, 効果を見積もるは
# 正解の種類を問わないので None. 異常は度合いの決め方が自己符号化器の
# ときだけ. 効果を見積もるは方策でない効果の見積もりのときだけで, 記録で
# 変えたものが値段の価格の最適化は正解の種類の代わりに price, 効果の
# 決め方が S-learner の効果の見積もりは s_learner)
MODEL_EXAMPLES = {
    ("predict", "mask"): "unet_segmentation",
    ("predict", "anomaly"): "tabular_autoencoder",
    ("predict", "point_cloud"): "point_cloud_predictor",
    ("generate", "table"): "diffusion_denoiser",
    ("rank", None): "two_tower_retrieval",
    ("group", None): "contrastive_encoder",
    ("effect", None): "tabular_uplift",
    ("effect", "price"): "tabular_price",
    ("effect", "s_learner"): "tabular_uplift_s",
    ("predict", "demand"): "tabular_demand",
}

# 列の予測でない役割の, ガードレール指標を推論の段階で数えないことの文
# (要約の文. ML-Pathfinder の画面に出る)
GUARD_BY_USER = (
    "ガードレール指標は推論の段階では数えません。確かめるのはユーザーです "
    "(試すときも使い始めた後も、書いた測り方で測ります)。"
)

# 要約の文の先頭の見出し (作る課題と知る課題. 使って何かを決める課題は
# 「誰の課題」にする)
PAIN_HEADS = {"build": "作りたいもの", "learn": "知りたいこと"}

# 列の予測で出力の形が分布 (回帰と時系列) のときの, 学ぶ分位点の水準の既定
# (小さい順. 0.5 は評価と推論の点に使う)
COLUMN_QUANTILES = (0.1, 0.5, 0.9)

# 一から学習する列の予測 (分類, 回帰, 時系列の予測) のテンプレート (ML-ModelControl の
# 同梱の例の名前). 入力が画像, 文, 点群, 表のどれかは入れたデータセットで決まり,
# 問題の設定だけでは決まらないので, MODEL_EXAMPLES には入れず, 入力の種類
# (image, text, pointcloud, table) とタスクで引く. 点群の分類は点ごとの全結合
# と最大値のまとめで読むテンプレート. 文の分類は単語の番号を埋め込みと LSTM で読む
# テンプレート (全結合では単語の番号の整数を読めず, 学習で止まるため). 時系列の予測の
# データセットは, 決める時点の行に過去の値の列を並べた表なので, 表の回帰と同じ
# 全結合のテンプレートにする
COLUMN_MODEL_EXAMPLES = {
    ("image", "classification"): "cnn_classifier",
    ("text", "classification"): "lstm_classifier",
    ("pointcloud", "classification"): "point_cloud_classifier",
    ("table", "classification"): "mlp",
    ("table", "regression"): "mlp",
    ("table", "forecasting"): "mlp",
}

# 学習済みの重みを元に学ぶ列の予測のテンプレート (ML-ModelControl の同梱の例の名前).
# 学習のスクリプトは学習済みの重みを読むノードが無いと止まるので, 一から学習の
# テンプレート (COLUMN_MODEL_EXAMPLES) とは分け, 学習済みの重みを読む部品を持つ例だけを
# 置く. 引き方は COLUMN_MODEL_EXAMPLES と同じ. 画像の分類と回帰は, 学習済みの
# 重みの resnet18 の後ろに全結合の頭を置いた例 (頭の出力はクラスの数か正解
# の列の数. 学習済みのモデルの画像の前処理をかけて書き出した画像では
# recipe_model_example で替える). 文の分類は, 学習済みの BERT の文全体の表現の
# 後ろに全結合の頭を置いた例 (入力は input_ids と attention_mask. データの
# 分析の段階で, 文を同じモデルの tokenizer で番号にする). 音声の分類は,
# 学習済みの Whisper の tiny のエンコーダーが出す隠れ状態をフレームで平均し,
# バッチ正規化でそろえてから後ろに全結合の頭を置いた例 (入力は
# input_features. データの分析の段階で, 同じモデルの特徴の抽出をかける)
BASED_COLUMN_MODEL_EXAMPLES = {
    ("image", "classification"): "pretrained_image_classifier",
    ("image", "regression"): "pretrained_image_regressor",
    ("text", "classification"): "bert_classifier",
    ("audio", "classification"): "pretrained_audio_classifier",
}

# 型 assembly の, 出力の部品の識別子, 入力の種類, 作り方の部品から勧める
# 同梱の例 (ML-ModelControl). 音声から文を出す学習済みの重みの微調整は, 学習済み
# の Whisper の tiny をそのまま置いた例 (入力は input_features と
# decoder_input_ids. データの分析の段階で, 同じモデルの特徴の抽出と
# tokenizer をかける). 文から文を出す学習済みの重みの微調整は, 日本語を英語に
# 訳す学習済みの Marian をそのまま置いた例 (入力は input_ids, attention_mask,
# decoder_input_ids. データの分析の段階で, 元の文と正解の文に同じモデルの
# tokenizer をかける). 画像の説明文を出す学習済みの重みの微調整は, ViT と
# GPT-2 を組んだ学習済みの VisionEncoderDecoder をそのまま置いた例 (入力は
# pixel_values と decoder_input_ids. データの分析の段階で, 同じモデルの
# 画像の前処理と tokenizer をかける). 音声の時間の区間を出す学習済みの重みの
# 微調整は, 学習済みの wav2vec2-base の刻みごとの隠れ状態を, 特徴ごとにバッチ
# 正規化でそろえてから刻みごとの全結合の頭に通す例 (入力は input_values.
# データの分析の段階で, 同じモデルの特徴の抽出で長さをそろえる). 音声の
# 雑音の除去を一から学ぶのは, 1 次元の畳み込みで雑音にあたる差分を推定し,
# 入力の波形に足す小さな例 (入力は波形. データの分析の段階で, 周波数,
# チャンネル, 長さをそろえる). 数値の配列から数値の配列を一から学ぶのは,
# 畳み込みで縮めて戻し, 正解の空間の大きさにそろえる例 (入力はチャンネル
# ごとに標準化した配列). 例は空間の軸の数で決まるので, この表には置かず,
# 入れたデータの形から選ぶ (ARRAY_MODEL_EXAMPLES). モデルの作成・選定の段階
# は, 書き出したデータセットの形から array_model_example で決め直す
ASSEMBLY_MODEL_EXAMPLES = {
    ("text", "audio", "based"): "pretrained_speech_to_text",
    ("text", "text", "based"): "pretrained_text_to_text",
    ("text", "image", "based"): "pretrained_image_to_text",
    ("segments", "audio", "based"): "pretrained_audio_segments",
    ("denoise", "audio", "scratch"): "denoise_audio",
}

# 数値の配列の同梱の例 (ML-ModelControl). キーは空間の軸の数. 3 次元は
# データと推論では受け付けるが, 同梱の例は無い
ARRAY_MODEL_EXAMPLES = {1: "field_to_field_1d", 2: "field_to_field_2d"}

# 正解が複素数の配列の例. キーは空間の軸の数. 入力が実数なら, 例の入力の
# すぐ後に複素数にする部品を足して使う (data.py の complex_model_hint)
COMPLEX_MODEL_EXAMPLES = {1: "wave_to_wave_1d", 2: "wave_to_wave_2d"}

# 数値の配列から 1 件に 1 つの値やクラスを出す例. キーは空間の軸の数
ARRAY_VALUE_EXAMPLES = {1: "field_to_value_1d", 2: "field_to_value_2d"}

# 正解が数値の配列の問題の正解の種類と, 正解の配列の列の名前 (ML-EDA の
# 数値の配列の読み込みが付ける名前. 1 つに決まるので問わない)
ARRAY_KIND = "array"
ARRAY_TARGET = "target"

# 文の戻し方で替える同梱の例. キーは ASSEMBLY_MODEL_EXAMPLES の例と, データ
# セットのレシピの正解の文の戻し方 (frames.py の TEXT_DECODINGS のキー).
# 戻し方は受け渡しの時点では決まらない (使う人が選ぶ学習済みのモデルで決まる)
# ので, 受け渡しは既定の戻し方の例を返し, モデルの作成・選定の段階が
# recipe_model_example でレシピに合う例に替える
DECODING_EXAMPLES = {
    ("pretrained_speech_to_text", "ctc"): "pretrained_speech_to_text_ctc",
}

# 学習済みのモデルの画像の前処理 (ML-EDA の item_steps の IMAGE_PROCESSOR_STEP)
# をかけて書き出した画像で替える同梱の例. キーは
# BASED_COLUMN_MODEL_EXAMPLES の例. 前処理の大きさと正規化は同じモデルの
# 重みとしか合わず, 違ってもエラーにならずに予測だけが悪くなるので, 別の
# モデルの重みを読む torchvision の例でなく, 前処理と同じモデルの本体を
# model_name で読む例にする. 前処理をかけるかは受け渡しの時点では決まらない
# ので, 戻し方と同じく recipe_model_example で替える
IMAGE_PROCESSOR_STEP = "pretrained_image_processor"
PROCESSOR_EXAMPLES = {
    "pretrained_image_classifier": "hf_image_classifier",
    "pretrained_image_regressor": "hf_image_regressor",
}

# 時間の区間のレシピの下書きで, 音声をそろえる秒数 (先頭から残す. 長い
# 音声は後ろを切り, 短い音声は無音で埋める)
SEGMENT_SECONDS = 10

# 雑音の除去のレシピの下書きで, 音声をそろえる秒数 (切り方と埋め方は時間の
# 区間と同じ. 正解の音声も同じ秒にそろえる). 1 件を 1 度に学べる長さ
DENOISE_SECONDS = 4

# 勧める同梱の例に合う, レシピの下書きの 1 件ごとの前処理 (ML-EDA の
# item_steps). 前処理はデータセットを書き出す前に決まるので, 例の学習済みの
# モデルと同じ手順を下書きに入れる. 音声の特徴の抽出の前には, Whisper が
# 学んだ 16 kHz にそろえる resample と, feature extractor が受ける 1 チャン
# ネルにする mix_channels を置く. 文は同じモデルの tokenizer で番号にする.
# 画像は同じモデルの画像の前処理で pixel_values にする (大きさと正規化も
# 前処理がそのモデルに合わせるので, resize と normalize は置かない).
# 時間の区間は, 区間を刻みに分けるのに音声をそろえる秒数が要るので,
# 特徴の抽出に SEGMENT_SECONDS を書く (音声の長さに合わせて変える).
# 版は書かず, ML-EDA が当てはめるときにハッシュに固定する
EXAMPLE_ITEM_STEPS = {
    "pretrained_audio_classifier": [
        {"op": "resample", "rate": 16000},
        {"op": "mix_channels", "channels": 1},
        {"op": "pretrained_feature_extractor",
         "model": "openai/whisper-tiny"},
    ],
    "pretrained_speech_to_text": [
        {"op": "resample", "rate": 16000},
        {"op": "mix_channels", "channels": 1},
        {"op": "pretrained_feature_extractor",
         "model": "openai/whisper-tiny"},
    ],
    "pretrained_text_to_text": [
        {"op": "pretrained_tokenizer",
         "model": "Helsinki-NLP/opus-mt-ja-en"},
    ],
    "pretrained_image_to_text": [
        {"op": IMAGE_PROCESSOR_STEP,
         "model": "nlpconnect/vit-gpt2-image-captioning"},
    ],
    "pretrained_audio_segments": [
        {"op": "resample", "rate": 16000},
        {"op": "mix_channels", "channels": 1},
        {"op": "pretrained_feature_extractor",
         "model": "facebook/wav2vec2-base", "seconds": SEGMENT_SECONDS},
    ],
}

# 勧める同梱の例に合う, レシピの下書きの正解の手順 (ML-EDA の
# target_steps). 文は番号にする手順で, 語彙は例の学習済みのモデルと同じ
# tokenizer, 並びの長さは既定の 128. 言語と課題は書かない (tokenizer の
# 既定). 版は書かず, ML-EDA が当てはめるときにハッシュに固定する. 時間の
# 区間は区間を刻みごとのクラスにする手順で, 刻みの秒は ML-EDA の既定
EXAMPLE_TARGET_STEPS = {
    "pretrained_speech_to_text": [
        {"op": "pretrained_tokenizer", "model": "openai/whisper-tiny",
         "length": 128},
    ],
    "pretrained_text_to_text": [
        {"op": "pretrained_tokenizer",
         "model": "Helsinki-NLP/opus-mt-ja-en", "length": 128},
    ],
    "pretrained_image_to_text": [
        {"op": "pretrained_tokenizer",
         "model": "nlpconnect/vit-gpt2-image-captioning", "length": 128},
    ],
    "pretrained_audio_segments": [{"op": "segment_frames"}],
}

# 図面やプログラムのように決まった書き方の文 (form.py の WRITTEN_SHAPES) を
# 文から出すときに, 勧める同梱の例の代わりにレシピの下書きに書く学習済みのモデル.
# 翻訳の Marian の tokenizer は改行を空白に変えるので, プログラムの行と字下げ
# が消える. BART は改行も記号も元の文のまま戻せる. モデルの定義で文を出す
# ノードの部品 (AutoModelForSeq2SeqLM) は同じ
WRITTEN_MODELS = {"pretrained_text_to_text": "facebook/bart-base"}

# 元の文が日本語のときに勧める学習済みのモデル. 文字を UTF-8 のバイトに分けるので
# どの言語も読めて, 改行と字下げも残る. 日本語だけで学んだ T5 は, 翻訳の
# Marian と同じく改行を空白に変える
MULTILINGUAL_WRITER = "google/byt5-small"

# 学習の監視を loss で行う指標と, config の注記に書く数え方 (文を生成するか
# 区間に戻してから比で数えるので, バッチの平均で書けず, 毎エポックの生成と
# 戻しも重いため. 判定の表とテスト用の評価はこの指標で数える)
LOSS_MONITORED = {"cer": "文を生成して数える",
                  "segment_error": "区間に戻して数える"}

# 数値の配列の学習の監視を loss で行う理由 (config の注記). 元の単位の値は,
# 単位の違うチャンネルがあると数の大きいチャンネルだけで決まるため
ARRAY_MONITOR_NOTE = ("元の単位の値は数の大きいチャンネルで決まるので, 学習"
                      "ではチャンネルごとに標準化した loss で選ぶ")

# 選んで書く意思決定の項目 (値を名前にして文にする)
OPTION_FIELDS = {
    field for options in DECISION_OPTIONS.values() for field in options
}


def decision_of(problem: dict) -> Optional[dict]:
    """
    問題の設定から, ML-Inference の意思決定の形を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    decision: Optional[dict]
        意思決定 (選ぶと振り分けには陽性クラスを足す. 意思決定しない
        か, 位置を決めて動かす型なら None)
    """
    # 損得と制約はそのまま, 陽性クラスは機械学習の役割から. 位置を
    # 決めて動かす型は ML-Inference にまだ無いので渡さない (成功とみなす
    # ずれの上限は学習のテンプレートが許容範囲に入った割合に使う)
    raw = active_value(problem, "action.decision")
    if not raw or raw.get("type") in ("none", "move"):
        return None
    decision = dict(raw)
    if decision["type"] in ("select", "triage"):
        decision["positive"] = active_value(problem, f"{PART}.positive")

    # 今のやり方の列 (量は今ある量の無い場合だけ. 問題の設定の列は置いた
    # 量, ML-Inference は今ある量に足した量)
    current = active_value(problem, "action.current") or {}
    if current.get("type") == "column" and (
        decision["type"] != "quantity" or not decision.get("stock")
    ):
        decision["current"] = current["column"]

    return decision


def model_example(problem: dict) -> Optional[str]:
    """
    役割に合う, モデルの作成のテンプレート (ML-ModelControl の同梱の例) の名前
    を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 かバージョン 2)

    Returns
    ----------
    example: Optional[str]
        同梱の例の名前 (MODEL_EXAMPLES. 型 assembly は
        ASSEMBLY_MODEL_EXAMPLES. 数値の配列は入れたデータの形に合う例.
        それ以外で作り方が一から学習でないか, 合う例が無い役割は None)
    """
    # 段に分けた問題は段を選んでから
    require_single(problem, "モデルの作成・選定のテンプレートの名前")

    # 型 assembly の例は部品の組と入力の種類から (学習済みの重みを読む例もある)
    problem = upgrade_problem(problem)
    found = assembly_of(problem)
    if found is not None and found["output_part"] == "array":
        # データを入れる前は形が分からないので, 例も決まらない
        shapes = (array_shapes(problem) if found["method_part"] == "scratch"
                  else None)
        example = (None if shapes is None
                   else fitting_example(*shapes, complex_sides(problem)))
        return example
    if found is not None:
        example = ASSEMBLY_MODEL_EXAMPLES.get(
            (found["output_part"], content_kind_of(problem),
             found["method_part"])
        )
        return example

    # 同梱の例は学習済みの重みを読む部品を持たない学習前の定義なので, 一から
    # 学習するときだけ. 学習済みの重みを元に学ぶ作り方 (頭だけ, 一部, 全体) は,
    # この表の役割ではテンプレートを書き出せない (列の予測だけ) ので勧めない.
    # 作り方を答えていないか, 選べない作り方の答えが残っていても無し
    # (要らなくなった問いの古い答えは除外)
    if active_value(problem, f"{PART}.method") != "scratch":
        return None

    # 列の予測の例は入力の種類とタスクで決まり, 表や画像は書き出したデータ
    # セットから選ぶ (column_model_example). 数値の配列は空間の軸の数でも
    # 替わるので, 入れたデータの形から返す
    if is_column_part(problem) and content_kind_of(problem) == ARRAY_KIND:
        example = value_example(array_input_shape(problem) or [],
                                complex_sides(problem)[0])
        return example
    key = (active_value(problem, f"{PART}.role"),
           "price" if is_price_part(problem)
           else "s_learner" if uplift_learner(problem) == "s_learner"
           else active_value(problem, f"{PART}.target.kind"))
    example = MODEL_EXAMPLES.get(key)

    # 異常の検知の距離に基づく度合い (モデル無し) と, 方策の頭 (入力と出力
    # が 1 つずつの約束が同梱の例と別の形) のテンプレート無し
    if is_anomaly_part(problem) and (
        active_value(problem, f"{PART}.anomaly.score") != "autoencoder"
    ):
        example = None
    if key[0] == "effect" and not is_uplift_part(problem) and (
        not is_price_part(problem)
    ):
        example = None

    return example


def value_example(
    input_shape: list[int], complex_input: bool = False
) -> Optional[str]:
    """
    1 件に 1 つの値やクラスを出す, 数値の配列の同梱の例の名前を返す関数

    Parameters
    ----------
    input_shape: list[int]
        1 件の入力の (チャンネルの数, 空間...) の形 (分からなければ空)
    complex_input: bool = False
        入力が複素数か

    Returns
    ----------
    example: Optional[str]
        ARRAY_VALUE_EXAMPLES の名前. 空間が 3 次元か, 軸が短すぎるか, 入力が
        複素数で, 合う例が無ければ None
    """
    example = None
    if input_shape and array_example_gap(
        input_shape, sides=(complex_input, False)
    ) is None:
        example = ARRAY_VALUE_EXAMPLES[len(input_shape) - 1]

    return example


def fitting_example(
    input_shape: list[int], target_shape: list[int],
    sides: tuple[bool, bool] = (False, False)
) -> Optional[str]:
    """
    数値の配列の 1 件の形に合う, 同梱の例の名前を返す関数

    Parameters
    ----------
    input_shape: list[int]
        1 件の入力の (チャンネルの数, 空間...) の形
    target_shape: list[int]
        1 件の正解の形 (並びは入力と同じ)
    sides: tuple[bool, bool] = (False, False)
        入力と正解が複素数か

    Returns
    ----------
    example: Optional[str]
        ARRAY_MODEL_EXAMPLES か, 正解が複素数なら COMPLEX_MODEL_EXAMPLES の
        名前. 合う例が無ければ (array_example_gap) None
    """
    example = None
    if array_example_gap(input_shape, target_shape, sides) is None:
        examples = COMPLEX_MODEL_EXAMPLES if sides[1] else ARRAY_MODEL_EXAMPLES
        example = examples[len(input_shape) - 1]

    return example


def array_model_example(
    inputs: Optional[dict], kind: Optional[str] = None
) -> Optional[dict]:
    """
    数値の配列のデータセットの形から, 勧める同梱の例と, 例に渡す形を返す
    関数

    受け渡しの model.example は入れたデータの形から決める. チャンネルの軸
    の読み方はデータの分析の段階で替えられるので, モデルの作成・選定の段階
    は, データセットを書き出した後にこの関数で例を決め直す. 例の大きさを
    合わせる計算は ML-ModelControl の array_values が持つので, ここでは
    渡す形だけを返す

    Parameters
    ----------
    inputs: Optional[dict]
        ML-EDA の model_inputs の返り値 (None はデータセットがまだ無い)
    kind: Optional[str] = None
        dataset.yaml の kind. 画像も数値の配列も 1 件が 3 軸になり, 入力の形
        では見分けられないので, 正解が 1 件に 1 つの値のデータセットでは渡す

    Returns
    ----------
    found: Optional[dict]
        example (ARRAY_MODEL_EXAMPLES か, 正解が複素数の配列なら
        COMPLEX_MODEL_EXAMPLES か, 正解が 1 件に 1 つの値なら
        ARRAY_VALUE_EXAMPLES の名前. 1 件に 1 つの値から場を出す
        など, 入力と正解で空間の軸の数が違うか, 空間が 3 次元か, 入力の
        軸が短すぎるか, 入力だけが複素数で, 合う例が無ければ None) と,
        1 件の形 (チャンネル, 空間...) の input_shape と target_shape (正解が
        1 件に 1 つの値なら None). 正解が 1 件に 1 つの値なら, 出す数の個数
        の outputs も. 入力が数値の配列のデータセットでなければ None
    """
    inputs = inputs or {}
    given = inputs.get("inputs") or []
    target_shape = inputs.get("target_shape")
    complex_input = bool(given) and given[0].get("dtype") == COMPLEX_DTYPE

    # 正解が 1 件に 1 つの値かクラス (入力の標準化の値を持つのは数値の配列
    # だけ)
    if inputs.get("target_kind") is None and len(given) == 1 and (
        kind == ARRAY_KIND or inputs.get("input_scale") is not None
    ) and inputs.get("task") in ("classification", "regression"):
        shape = list(given[0]["shape"][1:])
        found = {"example": value_example(shape, complex_input),
                 "input_shape": shape, "target_shape": None,
                 "outputs": inputs.get("outputs")}
        return found

    # 残りは, 正解の配列の形を持つデータセット
    if inputs.get("target_kind") != ARRAY_KIND or not target_shape or (
        len(given) != 1
    ):
        return None

    # 1 件の形 (先頭の件数の軸は除く) と, 空間の軸の数に合う例
    input_shape = list(given[0]["shape"][1:])
    sides = (complex_input, inputs.get("target_dtype") == COMPLEX_DTYPE)
    found = {"example": fitting_example(input_shape, list(target_shape),
                                        sides),
             "input_shape": input_shape,
             "target_shape": list(target_shape)}

    return found


def recipe_decoding(recipe: Optional[dict]) -> str:
    """
    データセットのレシピから, 文の戻し方を返す関数

    Parameters
    ----------
    recipe: Optional[dict]
        ML-EDA の当てはめたレシピ (データセットの recipe.yaml を読んだもの.
        None は無し)

    Returns
    ----------
    decoding: str
        正解の文の手順 (target_steps の最後) の state の decoding.
        正解の文の手順が無いか, 戻し方を書いていなければ DEFAULT_DECODING
    """
    # 学習のスクリプトの target_state と同じ読み方 (最後の手順の state)
    steps = (recipe or {}).get("target_steps") or []
    last = steps[-1] if steps and isinstance(steps[-1], dict) else {}
    state = last.get("state") if isinstance(last.get("state"), dict) else {}
    decoding = str(state.get("decoding") or DEFAULT_DECODING)

    return decoding


def image_processed(recipe: Optional[dict]) -> bool:
    """
    データセットのレシピが, 学習済みのモデルの画像の前処理をかけたものかを返す
    関数

    Parameters
    ----------
    recipe: Optional[dict]
        ML-EDA の当てはめたレシピ (None は無し)

    Returns
    ----------
    found: bool
        1 件ごとの前処理 (item_steps) に IMAGE_PROCESSOR_STEP があれば True
    """
    steps = (recipe or {}).get("item_steps") or []
    found = any(isinstance(step, dict)
                and step.get("op") == IMAGE_PROCESSOR_STEP
                for step in steps)

    return found


def recipe_model_example(
    example: Optional[str], recipe: Optional[dict]
) -> Optional[str]:
    """
    勧める同梱の例を, データセットのレシピに合う例に替える関数

    文の戻し方と, 学習済みのモデルの画像の前処理をかけたかで替える. 受け渡しの
    model.example と column_model_example はレシピを知らずに決めるので,
    モデルの作成・選定の段階は, データセットを書き出した後にこの関数で例を
    決め直す

    Parameters
    ----------
    example: Optional[str]
        受け渡しの model.example か column_model_example の例 (None は勧める
        例が無い)
    recipe: Optional[dict]
        ML-EDA の当てはめたレシピ (None はまだ無い)

    Returns
    ----------
    found: Optional[str]
        レシピに合う例 (DECODING_EXAMPLES か PROCESSOR_EXAMPLES). 替える例が
        無ければ, レシピを知らずに決めた例. example が None なら None
    """
    # 替えた例を渡されても, 元の例から選び直す
    if example is None:
        return None
    bases = {name: key for (key, _), name in DECODING_EXAMPLES.items()}
    bases.update({name: key for key, name in PROCESSOR_EXAMPLES.items()})
    base = bases.get(example, example)

    # 文の戻し方と, 画像の前処理 (例ごとにどちらか一方だけで替わる)
    found = DECODING_EXAMPLES.get((base, recipe_decoding(recipe)), base)
    if image_processed(recipe):
        found = PROCESSOR_EXAMPLES.get(base, found)

    return found


def assembly_of(problem: dict) -> Optional[dict]:
    """
    型 assembly の問題の, 部品の組を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    assembly: Optional[dict]
        output_part (出力の部品の識別子), method_part (作り方の部品の
        scratch か based. 作り方を答えていなければ scratch), shape (1 件
        あたりの出力の形), width (最後の次元の大きさのキー). 型 assembly
        の組でなければ None
    """
    # 役割, 出力の形, 正解の種類, 入力の種類の組 (skeleton_type と同じ)
    name = assembly_output(
        active_value(problem, f"{PART}.role"),
        active_value(problem, f"{PART}.output"),
        active_value(problem, f"{PART}.target.kind"),
        content_kind_of(problem)
    )
    if name is None:
        return None
    pair = ASSEMBLY_PAIRS[name]
    method = active_value(problem, f"{PART}.method")
    assembly = {
        "output_part": pair["id"],
        "method_part": method_part(method if isinstance(method, str)
                                   else "scratch"),
        "shape": pair["shape"], "width": pair["width"],
    }

    return assembly


def writer_of(stages: dict) -> Optional[str]:
    """
    決まった書き方の文 (図面やプログラムなど) を文から出す課題で, 勧める例の
    モデルの代わりに使う学習済みのモデルを返す関数

    Parameters
    ----------
    stages: dict
        受け渡し (課題の形の答え form と, 勧める同梱の例 model.example)

    Returns
    ----------
    model: Optional[str]
        WRITTEN_MODELS の学習済みのモデルの名前 (決まった書き方の文を出さないか,
        例のモデルのままで改行が残るなら None)
    """
    items = (stages.get("form") or {}).get("items", [])
    shapes = next((item["value"] for item in items
                   if item["id"] == f"{PART}.shapes"), None)
    written = set(known_values("shapes", shapes)) & set(WRITTEN_SHAPES)
    model = (WRITTEN_MODELS.get(stages["model"]["example"] or "")
             if written else None)

    return model


def assembly_data(problem: dict) -> dict:
    """
    型 assembly の, データの分析の段階に渡す分割を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    data: dict
        split (無作為. 正解の文と区間の並びは 1 件に 1 つのクラスでない
        ので層化しない). 型 assembly でなければ空
    """
    data = {"split": "random"} if assembly_of(problem) is not None else {}

    return data


def is_column_distribution(problem: dict) -> bool:
    """
    列の予測で, 回帰か時系列の分布 (分位点) を学ぶかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 かバージョン 2)

    Returns
    ----------
    distribution: bool
        列の予測でタスクが回帰か時系列, 出力の形が分布で, 正解の列が 1 つ
        なら True
    """
    problem = upgrade_problem(problem)
    distribution = (
        is_column_part(problem)
        and active_value(problem, f"{PART}.task") in (
            "regression", "forecasting"
        )
        and active_value(problem, f"{PART}.output") == "distribution"
        and target_count(problem, active_value(problem, f"{PART}.task")) == 1
    )

    return distribution


def column_examples(problem: dict) -> dict[tuple[str, str], str]:
    """
    列の予測のテンプレートの対応表を, 問題の設定の作り方で選ぶ関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3 に移したもの)

    Returns
    ----------
    examples: dict[tuple[str, str], str]
        一から学習なら COLUMN_MODEL_EXAMPLES, 学習済みの重みを元に学ぶなら
        BASED_COLUMN_MODEL_EXAMPLES (元にする公開のモデルの記録があれば,
        その入力の種類は LAYER_EXAMPLES). 作り方を答えていないか, 選べない
        作り方の答えが残っていれば空
    """
    method = active_value(problem, f"{PART}.method")
    examples = (COLUMN_MODEL_EXAMPLES if method == "scratch"
                else BASED_COLUMN_MODEL_EXAMPLES if method in BASED_METHODS
                else {})

    # 元にする公開のモデルの層を選んであれば, その種類は層から組む例
    chosen = {key: name for key, name in LAYER_EXAMPLES.items()
              if method in BASED_METHODS
              and (base_of(problem) or {}).get("kind") == key[0]}
    examples = {**examples, **chosen}

    return examples


def column_model_applies(problem: dict) -> bool:
    """
    列の予測 (分類, 回帰, 時系列の予測) のテンプレートが, 問題の設定から当たるかを
    返す関数

    入力の種類 (画像, 文, 音声, 点群, 表) は入れたデータセットで決まるので,
    ここでは求めない.
    当たるのは, 列の予測 (予測で正解の種類が列) を一から学習するか学習済みの
    重みを元に学び, タスクが作り方の対応表 (一から学習は
    COLUMN_MODEL_EXAMPLES, 学習済みの重みは BASED_COLUMN_MODEL_EXAMPLES) にある
    とき

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 かバージョン 2)

    Returns
    ----------
    applies: bool
        テンプレートが当たるか (入力の種類によって None になることはある)
    """
    # 段に分けた問題は段を選んでから
    require_single(problem, "モデルの作成・選定のテンプレートの名前")

    # 作り方で対応表を選ぶ (作り方を答えていないか, 選べない作り方なら無し)
    problem = upgrade_problem(problem)
    applies = (
        is_column_part(problem)
        and active_value(problem, f"{PART}.task") in {
            task for _, task in column_examples(problem)
        }
    )

    return applies


def column_model_example(
    problem: dict, input_kind: Optional[str]
) -> Optional[str]:
    """
    一から学習するか学習済みの重みを元に学ぶ列の予測 (分類, 回帰, 時系列の予測)
    の, モデルの作成のテンプレートの名前を返す関数

    問題の設定が決めること (column_model_applies) を判定し, 入れたデータセット
    で決まる入力の種類 (画像, 文, 音声, 表) は受け取って引く. 対応表は作り方で
    選ぶ (column_examples). 問題の設定だけで決まるテンプレートは model_example. 画像
    は, 前処理のかけ方でテンプレートが替わるので, 返した名前をデータセットのレシピと
    ともに recipe_model_example に渡して決め直す

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 かバージョン 2)
    input_kind: Optional[str]
        データセットの入力の種類 (image: 4 次元の入力 1 つ, text: 語彙の
        大きさを持つ 2 次元の入力 1 つ, audio: 音声の入力, pointcloud:
        (点の数, 3) の 3 次元の入力 1 つ, table: 他の 2 次元の入力 1 つ.
        求められないか他の形の場合は None)

    Returns
    ----------
    example: Optional[str]
        同梱の例の名前 (一から学習なら COLUMN_MODEL_EXAMPLES, 学習済みの重みを
        元に学ぶなら BASED_COLUMN_MODEL_EXAMPLES. 列の予測でないか, 作り方と
        タスクと入力の種類に合う例が無ければ None)
    """
    example = None
    if column_model_applies(problem):
        problem = upgrade_problem(problem)
        task = active_value(problem, f"{PART}.task")
        example = column_examples(problem).get((input_kind, task))

    return example


def conclusion_of(problem: dict) -> dict:
    """
    問題の設定から, ML-Inference の結論の決め方の既定値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    conclusion: dict
        結論の決め方 (系列を分ける列があれば, 最初の列でまとめる)
    """
    # 系列ごとのまとめ (最初の列. 店と品なら店ごと)
    series = active_value(problem, f"{PART}.series_by") or []
    conclusion = {"group_by": series[0]} if series else {}

    return conclusion


def guard_of(problem: dict) -> Optional[dict]:
    """
    問題の設定から, 推論の段階のたどり直しで数える守る指標を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    guard: Optional[dict]
        name, unit, better (lower か higher), line (しきい値. 有限の数),
        measure (測り方), counted (たどり直しで数える量の名前. 指さない
        なら None. どれも答えていなければ None. 名前を答えていなければ
        全体が None)
    """
    # 名前のある守る指標だけ (空の文, 崩れた向き, 有限の数でない
    # しきい値は None)
    name = active_value(problem, "issue.guard.name")
    if not isinstance(name, str) or not name.strip():
        return None
    unit, better, line, measure = (
        active_value(problem, f"issue.guard.{key}")
        for key in ("unit", "better", "line", "measure")
    )
    guard = {
        "name": name.strip(),
        "unit": text_or_none(unit),
        "better": better if better in ("lower", "higher") else None,
        "line": line if isinstance(line, (int, float))
        and not isinstance(line, bool) and math.isfinite(line) else None,
        "measure": text_or_none(measure),
        "counted": counted_of(problem),
    }

    return guard


def terms_of(problem: dict) -> Optional[dict]:
    """
    問題の設定から, 結論の文に使う言葉を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は最終の答えを決める段を取り出したもの)

    Returns
    ----------
    terms: Optional[dict]
        action (行動の言い方), unit (数え方), loss_unit (損の単位).
        答えていない項目は None で, どれも答えていなければ全体が None
    """
    # 意思決定の無い問題や不要になった問いの古い答えは使わない
    terms = {
        key: text_or_none(active_value(problem, f"action.terms.{key}"))
        for key in ("action", "unit", "loss_unit")
    }
    if all(text is None for text in terms.values()):
        return None

    return terms


def text_or_none(text: Any) -> Optional[str]:
    """
    答えの文の前後の空白を除き, 空か文でなければ None を返す関数

    Parameters
    ----------
    text: Any
        答え

    Returns
    ----------
    text: Optional[str]
        前後の空白を除いた文 (空か文でなければ None)
    """
    # 空白だけの文も答えていないとみなす
    text = text.strip() if isinstance(text, str) and text.strip() else None

    return text


def handoff(problem: dict, part: Optional[Union[str, int]] = None) -> dict:
    """
    後ろの段階ごとに, 問題の設定から決まる値をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須. 段が 1 つなら省く)

    Returns
    ----------
    stages: dict
        data (データの分析), model (モデルの作成. テンプレートの名前 example も),
        training (学習・評価. 最良を選ぶ指標 metric, 監視する指標 monitor
        と向き mode も), inference (推論. ML-Inference が読む形の意思決定
        decision と, ガードレール指標 guard も) ごとの値と,
        part (役割の答え), form (課題の形の答えと画面の言葉. form_of と
        同じ), requires (要る機能の名前), needs (段階ごとの
        要否. stage_needs と同じ), policy (方策の
        守り. 方策でなければ None), rank (ランキングの反応の表の列と件数.
        ランキングで学習しなければ None), group (群を作る列, 群の数, 安定性の
        数え方. クラスタリングで学習しなければ None), anomaly (異常の検知の度合いの
        決め方, 列, 回せる件数の上限. 異常の検知でなければ None),
        uplift (効果の見積もりの処置, 結果, 列, 上位の割合と効果の決め方.
        効果の見積もりでなければ None), price (価格の最適化の値段,
        売れた数, 原価, 商品の id, 行の id の列と予測に使う列. 価格の最適化
        でなければ None), demand (需要の予測と発注の商品の id, 日付, 売れた数,
        在庫の数, 行の id の列, 商品の特徴の列, 先の期間の日数と学ぶ水準.
        需要の予測と発注でなければ None), project (書き出したプロジェクトの
        path. データセットとモデルの定義の場所は data の project_dataset
        と model の project_model_spec. 記録が無ければ None). 段に分けた
        問題では, 段のつなぎ chain (part, index, final, inputs, outputs) も

    Raises
    ----------
    ValueError
        機械学習を使わない場合, 確認に error がある場合と, 段に分けた
        問題で段を選ばない場合
    """
    # 渡せる問題の設定か (バージョン 1 とバージョン 2 は先にバージョン 3 へ移行)
    problem = upgrade_problem(problem)
    if get_value(problem, "ml.use") is not True:
        raise ValueError(no_ml_message(problem))
    if is_chained(problem):
        stages = part_handoff(problem, part)
        return stages
    if part is not None:
        part_index(problem, part)
    errors = [item for item in check(problem) if item["level"] == "error"]
    if errors:
        raise ValueError(errors_text(errors))
    stages = build_stages(problem)

    return stages


def part_handoff(problem: dict, part: Optional[Union[str, int]]) -> dict:
    """
    段に分けた問題の 1 つの段の受け渡しの値をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上)
    part: Optional[Union[str, int]]
        段の名前か番号

    Returns
    ----------
    stages: dict
        段の受け渡しの値 (handoff と同じ形) に段のつなぎ chain を足したもの

    Raises
    ----------
    ValueError
        段を選ばない場合と, その段か課題に 1 つの答えの確認に error が
        ある場合
    """
    # その段と課題に 1 つの答えの error (他の段の error では止めない)
    if part is None:
        raise ValueError(
            "この問題は段に分けてあります。受け渡しの値は段ごとなので、"
            "段を選んでください。"
        )
    index = part_index(problem, part)
    found = check(problem)
    errors = [item for item in found if item["level"] == "error"]
    if check_parts(problem):
        raise ValueError(errors_text(errors))
    errors = [item for item in errors
              if part_of_key(str(item["id"])) in (None, index)]
    if errors:
        raise ValueError(errors_text(errors))

    # 段の受け渡しの値と, 段のつなぎ
    stages = build_stages(part_problem(problem, index))
    stages["chain"] = part_link(problem, index)

    return stages


def part_of_key(key: str) -> Optional[int]:
    """
    確認の項目の場所から段の番号を返す関数

    Parameters
    ----------
    key: str
        項目の場所

    Returns
    ----------
    index: Optional[int]
        段の番号 (段の項目でなければ None)
    """
    # ml.parts.<番号> とその下
    pieces = key.split(".")
    index = (int(pieces[2]) if len(pieces) > 2 and pieces[:2] == [
        "ml", "parts"
    ] and pieces[2].isdigit() else None)

    return index


def part_link(problem: dict, index: int) -> dict:
    """
    1 つの段のつなぎをまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    index: int
        段の番号

    Returns
    ----------
    link: dict
        id (段の名前), index, final (最後の段か), outputs (出力の列),
        inputs (つなぎ. part, output, column の並び), uses (ほかの段から
        受け取るもの. part, gives, how の並び. 使い方が無ければ how は
        None), own (合うテンプレートの無い段か. 学習のプロジェクトも推論パッケージも
        無い), project (書き出した学習のプロジェクトの場所. 記録が無ければ
        None)
    """
    # つなぎは前後の空白を除いて
    link = {
        "id": part_name(problem, index), "index": index,
        "final": is_final(problem, index),
        "outputs": part_outputs(problem, index),
        "inputs": [{name: str(item[name]).strip()
                    for name in ("part", "output", "column")}
                   for item in links_of(problem, index, "from")],
        "uses": [{"part": use["part"].strip(), "gives": use["gives"].strip(),
                  "how": use.get("how")}
                 for use in links_of(problem, index, "uses")],
        "own": is_own_part(problem, index),
        "project": project_of(part_problem(problem, index))["path"],
    }

    return link


def chain_of(problem: dict) -> Optional[dict]:
    """
    推論の段階のための, 段のつなぎをまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    chain: Optional[dict]
        parts (段の順の part_link の並び), final (最終の答えを決める段の
        名前), decision (最終の答えの意思決定. 最後の段の受け渡しの推論の
        decision と同じ値). 段が 1 つなら None

    Raises
    ----------
    ValueError
        機械学習を使わない場合と, 確認に error がある場合
    """
    # 段が 1 つなら無し. 全ての段がそろっていること
    problem = upgrade_problem(problem)
    if not is_chained(problem):
        return None
    if get_value(problem, "ml.use") is not True:
        raise ValueError(no_ml_message(problem))
    errors = [item for item in check(problem) if item["level"] == "error"]
    if errors:
        raise ValueError(errors_text(errors))

    # 段ごとのつなぎと, 最後の段の意思決定
    count = len(parts_of(problem))
    final = build_stages(part_problem(problem, count - 1))
    chain = {
        "parts": [part_link(problem, index) for index in range(count)],
        "final": part_name(problem, count - 1),
        "decision": final["inference"]["decision"],
    }

    return chain


def stage_needs(
    problem: dict, part: Optional[Union[str, int]] = None
) -> dict:
    """
    後ろの 4 つの段階ごとに, 要るかを問題の設定から決める関数

    handoff がエラーを出す問題 (機械学習を使わないか答えていない, 確認に
    error が残る) でも返す. 決められない段階は要るとして返す

    Parameters
    ----------
    problem: dict
        問題の設定
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須)

    Returns
    ----------
    needs: dict
        data, model, train, infer ごとの {"needed": bool}. infer は学習を
        要するか training も持つ (どの作り方も学習するので, 機械学習を使う
        なら真. 機械学習を使わないなら偽). 合うテンプレートが無い問題は, 学習の
        コードを自分で用意するので, どの段階も要らない. 書いた式から組み
        立てる問題は, 学習の段階と, データを使うならデータの分析の段階と, 学習
        の後に使う値を計算できるなら推論の段階だけが要る. 要らない理由の文を
        reason に持つ. 言語モデルを学習する問題は, 使う値を書かなくても推論の段
        階が要り, infer に written (新しい文の続きを書くか) の真を持つ. 求める
        値があって学習するモデルが無い問題は, infer に answers (答えの表がある
        か) の真を持つ. 推論の段階も要るときは, 答えの表と, 学習の後に使う値を
        計算する推論パッケージの両方がある

    Raises
    ----------
    ValueError
        バージョンが読めない問題の設定 (handoff と同じ) と, 段に分けた
        問題で段を選ばない場合
    """
    # 段に分けた問題は選んだ段. 使わない問題と答えていない問題の要否
    problem = upgrade_problem(problem)
    if part is not None:
        problem = part_problem(problem, part)
    require_single(problem, "段階ごとの要否")
    use = get_value(problem, "ml.use")
    own = use is True and is_own(problem)
    if use is not True or own:
        needed = use is not False and not own
        needs: dict[str, dict] = {
            "data": {"needed": needed}, "model": {"needed": needed},
            "train": {"needed": needed},
            "infer": {"needed": needed, "training": needed}}
        for need in needs.values() if own else ():
            need["reason"] = OWN_NEEDS
        return needs
    if is_composed(problem):
        reading = read_composed(problem)
        needs = {
            "data": {"needed": bool(used_data(problem, reading))},
            "model": {"needed": False}, "train": {"needed": True},
            "infer": {"needed": bool(bundled_uses(problem, reading)),
                      "training": True},
        }
        # 学習した言語モデルは, 使う値を書かなくても, 新しい文の続きを書く
        if writing_names(reading):
            needs["infer"].update({"needed": True, "written": True})
        for name, reason in COMPOSE_NEEDS.items():
            if not needs[name]["needed"]:
                needs[name]["reason"] = reason
        # 求めた値が答えの問題は, 後ろの段階が答えの表を出す
        solved = bool(reading.unknowns) and not reading.models
        if solved:
            needs["infer"]["answers"] = True
        if needs["infer"]["needed"]:
            return needs
        if reading.models and not reading.uses:
            needs["infer"]["reason"] = USES_NEEDS
        elif has_only_answers(problem, reading):
            needs["infer"]["reason"] = SETTLED_NEEDS
        elif lines := unbundled_lines(problem, reading):
            needs["infer"]["reason"] = "".join(lines)
        if solved:
            needs["infer"]["reason"] = ANSWER_NEEDS
        if reading.law is not None:
            needs["infer"]["reason"] = LAW_NEEDS
        if reading.calculated:
            needs["infer"]["reason"] = CALCULATED_NEEDS
        return needs

    # 方策と異常の検知の距離で要らない段階
    distance = is_anomaly_part(problem) and (
        active_value(problem, f"{PART}.anomaly.score") == "distance"
    )
    needs = {
        "data": {"needed": policy_of(problem) is None},
        "model": {"needed": not distance},
        "train": {"needed": True},
        "infer": {"needed": True, "training": True},
    }

    return needs


def no_ml_message(problem: dict) -> str:
    """
    機械学習を使わないか, 使うかに答えていない問題の設定を渡せない理由の文
    を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. ml.use が true でないもの)

    Returns
    ----------
    message: str
        エラーメッセージ (答えていなければ, 答えるよう伝える)
    """
    # 答えていないか, 使わないと答えたか
    message = (NO_ML if get_value(problem, "ml.use") is False
               else "「機械学習を使いますか」に答えてください")

    return message


def export_stages(
    problem: dict, found: Optional[list[dict]] = None
) -> tuple[dict, list[dict]]:
    """
    骨組みを組めない error が無ければ, 確認を除いた後ろの段階ごとの値と,
    残っている組める error を返す関数

    骨組みの書き出しと, データの分析の段階のレシピの下書きが使う (推論の
    段階に渡す値は handoff で, 全ての error で止まる)

    Parameters
    ----------
    problem: dict
        問題の設定
    found: Optional[list[dict]] = None
        同じ問題の設定の check の結果 (省くと求める)

    Returns
    ----------
    stages: dict
        handoff と同じ形の値
    exportable: list[dict]
        骨組みを組める確認の error (無ければ空)

    Raises
    ----------
    ValueError
        機械学習を使わない場合と, 骨組みを組めない error がある場合
    """
    # 組めない error での停止と, 組める error の返却
    problem = upgrade_problem(problem)
    if get_value(problem, "ml.use") is not True:
        raise ValueError(no_ml_message(problem))
    blocking, exportable = split_errors(problem, found)
    if blocking:
        raise ValueError(errors_text(blocking))
    stages = build_stages(problem)

    return stages, exportable


def errors_text(errors: list[dict]) -> str:
    """
    問題の設定の確認の error で渡せない理由の文を作る関数

    Parameters
    ----------
    errors: list[dict]
        確認の error の並び (空でない)

    Returns
    ----------
    message: str
        エラーメッセージ (初めの 3 つ)
    """
    # 初めの 3 つの文 (確認の文は「。」で閉じているので, そのまま続ける)
    message = ("問題に直すところがあります: "
               + "".join(item["message"] for item in errors[:3]))

    return message


def build_stages(problem: dict) -> dict:
    """
    確かめずに, 後ろの段階ごとの値を作る関数

    handoff と, 「それでも書き出す」と指定した骨組みの書き出しが使う

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 機械学習を使い, 骨組みを組めない error が無い
        もの)

    Returns
    ----------
    stages: dict
        handoff と同じ形の値
    """
    # 役割の答えと, 最良を選ぶ指標 (その他は代わりの指標と, 名前と向き)
    value = active_value
    part = part_of(problem)
    training = training_of(problem)
    training.update(role=part["role"], target_kind=part["target_kind"])
    project = project_of(problem)
    if not is_column_part(problem):
        # 異常の検知の自己符号化器は入力と同じ幅を出す (ML-EDA の
        # model_inputs の outputs と同じく学習に使う列の数). 効果の見積もり
        # は出力の頭ごとに 1, 価格の最適化は売れた数の 1
        anomaly = anomaly_of(problem)
        uplift = uplift_of(problem)
        price = price_of(problem)
        demand = demand_of(problem)
        outputs = (len(anomaly["columns"]) if anomaly
                   else 1 if uplift or price
                   else len(demand["levels"]) if demand else None)
        stages = {
            "part": part,
            "form": form_of(problem),
            "data": {**column_data(problem, None),
                     **items_data(problem),
                     **generate_data(problem),
                     **rank_data(problem),
                     **group_data(problem),
                     **anomaly_data(problem),
                     **uplift_data(problem),
                     **price_data(problem),
                     **demand_data(problem),
                     **assembly_data(problem),
                     "project_dataset": project["dataset"]},
            "model": {"task": None, "outputs": outputs,
                      "role": part["role"],
                      "target_kind": part["target_kind"],
                      "example": model_example(problem),
                      "project_model_spec": project["model_spec"]},
            "training": training,
            "inference": {"decision": None if (
                is_own(problem) or is_composed(problem)
            )
                          else (anomaly_decision(problem)
                                or treat_decision(problem)
                                or price_decision(problem)
                                or order_decision(problem)),
                          "conclusion": {},
                          "horizon": None, "horizon_mode": None,
                          "guard": guard_of(problem),
                          "terms": terms_of(problem)},
            "requires": required_features(problem),
            "needs": stage_needs(problem),
            "policy": policy_of(problem),
            "rank": rank_of(problem),
            "group": group_of(problem),
            "anomaly": anomaly,
            "uplift": uplift,
            "price": price,
            "demand": demand,
            "assembly": assembly_of(problem),
            "project": {"path": project["path"]},
        }
        return stages

    # 列の予測: バージョン 1 と同じ値に, 役割と正解の種類を足す
    task = value(problem, f"{PART}.task")
    stages = {
        "part": part,
        "form": form_of(problem),
        "data": {**column_data(problem, task),
                 "project_dataset": project["dataset"]},
        "model": {"task": task,
                  "outputs": None if task == "classification"
                  else len(COLUMN_QUANTILES) if is_column_distribution(problem)
                  else target_count(problem, task),
                  "role": part["role"], "target_kind": part["target_kind"],
                  "example": model_example(problem),
                  "project_model_spec": project["model_spec"]},
        "training": training,
        "inference": {"decision": decision_of(problem),
                      # 正解の列が複数の推論パッケージは結論の決め方を
                      # 使えない (ML-Inference が断る)
                      "conclusion": conclusion_of(problem)
                      if target_count(problem, task) == 1 else {},
                      "horizon": value(problem, f"{PART}.horizon"),
                      "horizon_mode": horizon_mode_of(problem, task),
                      "guard": guard_of(problem),
                      "terms": terms_of(problem)},
        "requires": required_features(problem),
        "needs": stage_needs(problem),
        "policy": policy_of(problem),
        "rank": None,
        "group": None,
        "anomaly": None,
        "uplift": None,
        "price": None,
        "demand": None,
        "assembly": None,
        "project": {"path": project["path"]},
    }

    return stages


def project_of(problem: dict) -> dict:
    """
    書き出したプロジェクトの記録 (record_project) を読む関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    project: dict
        path, dataset, model_spec (記録が無いか, 文字の絶対パスでない値は
        None)
    """
    # 手で崩した値は使わない (絶対パスの文字だけ)
    require_single(problem, "学習のプロジェクトの記録の読み込み")
    record = problem.get("project")
    record = record if isinstance(record, dict) else {}
    project = {
        key: record.get(key) if isinstance(record.get(key), str)
        and PurePath(record[key]).is_absolute() else None
        for key in ("path", "dataset", "model_spec")
    }

    return project


def problem_origin(problem: dict) -> Optional[str]:
    """
    コピーした問題の設定から, 元の問題の設定のファイルの場所を読む関数

    make_project が骨組みのプロジェクトの problem.yaml に書き, 学習の
    スクリプトが実験に写すときもそのまま残る

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 かバージョン 2)

    Returns
    ----------
    origin: Optional[str]
        元の problem.yaml の絶対パス (コピーでないか, 文字の絶対パスでない
        値は None. ファイルがあるかは見ない)
    """
    # 手で崩した値は使わない (絶対パスの文字だけ)
    value = problem.get("origin") if isinstance(problem, dict) else None
    origin = (value if isinstance(value, str) and value.strip()
              and PurePath(value).is_absolute() else None)

    return origin


def origin_part(problem: dict) -> Optional[str]:
    """
    学習のプロジェクトのコピーの, 元の段の名前を返す関数

    Parameters
    ----------
    problem: dict
        コピーした問題の設定

    Returns
    ----------
    name: Optional[str]
        元の段の名前 (origin_part. 段に分けた問題から書き出したコピーで
        なければ None). 推論の段階は元の問題 (problem_origin) からこの段を
        part_problem で取り出して使う
    """
    # 手で崩した値は使わない (空でない文字だけ)
    value = problem.get("origin_part") if isinstance(problem, dict) else None
    name = value.strip() if isinstance(value, str) and value.strip() else None

    return name


def part_of(problem: dict) -> dict:
    """
    役割の型に依らない答えをまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    part: dict
        role, unit, output, target_kind, target_source, target_process
        (今の処理の名前と設定. 出どころが今の処理でなければ None), method
    """
    # 要らなくなった問いの古い答えは除外
    value = active_value
    name = value(problem, f"{PART}.target.process.name")
    part = {
        "role": value(problem, f"{PART}.role"),
        "unit": value(problem, f"{PART}.unit"),
        "output": value(problem, f"{PART}.output"),
        "target_kind": value(problem, f"{PART}.target.kind"),
        "target_source": value(problem, f"{PART}.target.source"),
        "target_process": {
            "name": name,
            "settings": value(problem, f"{PART}.target.process.settings"),
        } if name else None,
        "method": value(problem, f"{PART}.method"),
    }

    return part


def policy_of(problem: dict) -> Optional[dict]:
    """
    強化学習の守りの答えをまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    policy: Optional[dict]
        action_limits, stop, fallback, fallback_action, safety_key,
        approver, env_id (方策でなければ None. 信号の名前は答えていなければ
        cost, 環境の登録名は答えていなければ None)
    """
    # 方策と答えたときだけ (要らなくなった問いの古い答えは除外)
    if active_value(problem, f"{PART}.autonomous") is not True:
        return None
    policy = {key: active_value(problem, f"{PART}.policy.{key}")
              for key in POLICY_KEYS}

    # 環境の登録名 (答えていなければ None)
    policy["env_id"] = env_id_of(problem)

    # 信号の名前の既定 (None を渡すと ML-Found は違反を数えないため)
    policy["safety_key"] = policy["safety_key"] or DEFAULT_SAFETY_KEY

    return policy


def model_answer_version(
    problem: dict, part: Optional[Union[str, int]] = None
) -> str:
    """
    データセットの要らない問題で, 問題の設定の答えのうちモデルの定義の形に
    効くものだけのバージョン (中身の sha256) を返す関数

    dataset_answer_version と違い, 入れる答えを決めた一覧で持つ. 方策の
    定義の形は観測と行動の大きさで決まり, その大きさは環境が決めるため.
    方策か, 環境の登録名を入れる. 登録名を答えていなければ, 行動の範囲と
    止める条件の名前ごとの要素の数も入れる. 損得の値, 評価の指標, 安全上の
    制約の数の値を変えても替わらない

    Parameters
    ----------
    problem: dict
        問題の設定 (古いバージョンは先に今のバージョンへ移す. 元は変えない)
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須)

    Returns
    ----------
    version: str
        sha256 の 16 進の文字列 (64 文字)

    Raises
    ----------
    ValueError
        段に分けた問題で段を選ばない場合と, その段が無い場合
    """
    # 選んだ段だけ (他の段の変化で古いと出ないように)
    problem = upgrade_problem(problem)
    if part is not None:
        problem = part_problem(problem, part)
    require_single(problem, "モデルの定義の形に効く答えのバージョン")
    version = content_version(model_shape(problem))

    return version


def model_shape(problem: dict) -> dict:
    """
    1 つの段のモデルの定義の形に効く答えをまとめる関数

    Parameters
    ----------
    problem: dict
        段が 1 つの問題の設定 (今のバージョン)

    Returns
    ----------
    shape: dict
        policy (方策か). 方策なら env_id. 登録名を答えていなければ, 安全上の
        制約の答えごとの名前と要素の数も持つ (番号で選ぶ行動は数を持たず
        None. 読めない答えは文のまま)
    """
    # 方策でない段の形は決まった値 (データセットの目印で比べるため)
    policy = policy_of(problem)
    if policy is None:
        return {"policy": False}
    shape: dict = {"policy": True, "env_id": policy["env_id"]}
    if policy["env_id"] is not None:
        return shape

    # 自作の環境の大きさの手掛かりとして, 制約の要素の数だけ. 選んでよい
    # 行動の番号は名前だけ (選んでよい番号の数は行動の数と別のため)
    for key in MODEL_GUARD_KEYS:
        text = policy[key]
        if not isinstance(text, str):
            shape[key] = text
            continue
        numbers, reason = guard_numbers(
            text, GUARD_NAMES[f"{PART}.policy.{key}"]
        )
        shape[key] = text if reason is not None else {
            name: None if name == "allowed_actions" else len(values)
            for name, values in numbers.items()
        }

    return shape


def rank_of(problem: dict) -> Optional[dict]:
    """
    ランキングの反応の表の列と, 並べる件数をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    rank: Optional[dict]
        user, item, time, reaction, shown, presentation (列の名前. 反応の
        強さ, 表示だけのフラグと提示は答えていなければ None), k (並べる件数.
        整数) (ランキングで学習しなければ None)
    """
    # ランキングで学習するときだけ (要らなくなった問いの古い答えは除外)
    if not is_rank_part(problem):
        return None
    rank: dict[str, Any] = {
        key: active_value(problem, f"{PART}.rank.{key}")
        for key in ("user", "item", "time", "reaction", "shown",
                    "presentation")
    }
    k = active_value(problem, f"{PART}.rank.k")
    rank["k"] = (int(k) if isinstance(k, (int, float))
                 and not isinstance(k, bool) and float(k).is_integer()
                 else k)

    return rank


def rank_data(problem: dict) -> dict:
    """
    ランキングの役割の, データの分析の段階に渡す分割と時刻の列を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        split (time. 時刻の順) と time_column (反応の時刻の列) (ランキングで
        学習しなければ空)
    """
    # 骨組みは反応を時刻の順に分ける
    data: dict = {}
    if not is_rank_part(problem):
        return data
    data = {"split": "time",
            "time_column": active_value(problem, f"{PART}.rank.time")}

    return data


def group_of(problem: dict) -> Optional[dict]:
    """
    クラスタリングの群を作る列, 群の数と, 群の安定性の数え方をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    group: Optional[dict]
        columns (群を作る列の名前の並び), id (行を見分ける列. 答えて
        いなければ None), k (群の数. 整数), stability (seed か sample)
        (クラスタリングで学習しなければ None)
    """
    # クラスタリングで学習するときだけ (要らなくなった問いの古い答えは除外)
    if not is_group_part(problem):
        return None
    k = active_value(problem, f"{PART}.group.k")
    group: dict[str, Any] = {
        "columns": list(active_value(problem, f"{PART}.group.columns")
                        or []),
        "id": active_value(problem, f"{PART}.group.id"),
        "k": (int(k) if isinstance(k, (int, float))
              and not isinstance(k, bool) and float(k).is_integer()
              else k),
        "stability": active_value(problem, f"{PART}.group.stability"),
    }

    return group


def group_data(problem: dict) -> dict:
    """
    クラスタリングの役割の, データの分析の段階に渡す分割を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        split (random. 骨組みが行を無作為に学習用と検証用に分ける) (まとめる
        で学習しなければ空)
    """
    # 正解が無いので, 行の順に意味を持たせない
    data: dict = {}
    if not is_group_part(problem):
        return data
    data = {"split": "random"}

    return data


def anomaly_of(problem: dict) -> Optional[dict]:
    """
    異常の検知の度合いの決め方, 列と, 回せる件数の上限をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    anomaly: Optional[dict]
        score (autoencoder か distance), label (異常の正解の列. 無ければ
        None), id (行の id の列. 無ければ None), columns (度合いに使う列),
        capacity (回せる件数の上限. 整数), k (評価の K. capacity と同じ) (異常の
        検知でなければ None)
    """
    # 異常の検知のときだけ (要らなくなった問いの古い答えは除外)
    if not is_anomaly_part(problem):
        return None
    capacity = whole(active_value(problem, f"{PART}.anomaly.capacity"))
    anomaly: dict[str, Any] = {
        "score": active_value(problem, f"{PART}.anomaly.score"),
        "label": active_value(problem, f"{PART}.anomaly.label"),
        "id": active_value(problem, f"{PART}.anomaly.id"),
        "columns": list(active_value(problem, f"{PART}.anomaly.columns")
                        or []),
        "capacity": capacity,
        "k": capacity,
    }

    return anomaly


def whole(value: Any) -> Any:
    """
    整数の値の小数を整数にする関数

    Parameters
    ----------
    value: Any
        答えの値

    Returns
    ----------
    number: Any
        整数の値なら int, 他はそのまま
    """
    # 4.0 から 4 への直し (真偽値は対象外)
    number = (int(value) if isinstance(value, (int, float))
              and not isinstance(value, bool) and math.isfinite(value)
              and float(value).is_integer() else value)

    return number


def anomaly_data(problem: dict) -> dict:
    """
    異常の検知の, データの分析の段階に渡す値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        target, task (anomaly), split (random), known (度合いに使う列),
        drop (他の使えるデータの列), id, unlabeled (正解の列があれば
        normal) (異常の検知でなければ空)
    """
    # ML-EDA の異常の検知の表のレシピの値
    data: dict = {}
    anomaly = anomaly_of(problem)
    if anomaly is None:
        return data
    kept = [*anomaly["columns"], anomaly["label"], anomaly["id"]]
    columns = active_value(problem, "information.columns") or []
    data = {
        "target": anomaly["label"], "task": "anomaly", "split": "random",
        "known": list(anomaly["columns"]),
        "drop": [name for name in columns if name not in kept],
        "id": anomaly["id"],
        "unlabeled": "normal" if anomaly["label"] else None,
    }

    return data


def anomaly_decision(problem: dict) -> Optional[dict]:
    """
    異常の検知の, 推論の段階の振り分けを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    decision: Optional[dict]
        type (triage) と capacity (回せる件数の上限) だけの振り分け
        (異常の検知でなければ None)
    """
    # 度合いの上位から上限まで回す (損得の値と陽性クラスは持たない)
    anomaly = anomaly_of(problem)
    if anomaly is None:
        return None
    decision = {"type": "triage", "capacity": anomaly["capacity"]}

    return decision


def uplift_of(problem: dict) -> Optional[dict]:
    """
    効果の見積もりの処置, 結果, 列と, 評価の上位の割合をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    uplift: Optional[dict]
        treatment (処置の列), outcome (結果の列), outcome_kind (binary か
        amount), id (行の id の列. 無ければ None), columns (見積もりに使う
        列), k (上位 K 割の K), learner (効果の決め方. t_learner か
        s_learner) (効果の見積もりでなければ None)
    """
    # 効果の見積もりのときだけ (要らなくなった問いの古い答えは除外)
    if not is_uplift_part(problem):
        return None
    uplift: dict[str, Any] = {
        "treatment": active_value(problem, f"{PART}.uplift.treatment"),
        "outcome": active_value(problem, f"{PART}.uplift.outcome"),
        "outcome_kind": active_value(problem, f"{PART}.uplift.outcome_kind"),
        "id": active_value(problem, f"{PART}.uplift.id"),
        "columns": list(active_value(problem, f"{PART}.uplift.columns")
                        or []),
        "k": active_value(problem, f"{PART}.uplift.k"),
        "learner": uplift_learner(problem),
    }

    return uplift


def uplift_learner(problem: dict) -> Optional[str]:
    """
    効果の見積もりの効果の決め方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    learner: Optional[str]
        t_learner か s_learner (答えなければ t_learner. 効果の見積もりで
        なければ None)
    """
    # 答えの無い効果の見積もりは 2 つの予測
    if not is_uplift_part(problem):
        return None
    learner = active_value(problem, f"{PART}.uplift.learner") or "t_learner"

    return learner


def uplift_data(problem: dict) -> dict:
    """
    効果の見積もりの, データの分析の段階に渡す値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        target (結果の列), task (uplift), split (stratified), known
        (見積もりに使う列), drop (他の使えるデータの列), id, treatment,
        outcome_kind, unlabeled (drop) (効果の見積もりでなければ空)
    """
    # ML-EDA の介入の記録の表のレシピの値
    data: dict = {}
    uplift = uplift_of(problem)
    if uplift is None:
        return data
    kept = [*uplift["columns"], uplift["treatment"], uplift["outcome"],
            uplift["id"]]
    columns = active_value(problem, "information.columns") or []
    data = {
        "target": uplift["outcome"], "task": "uplift",
        "split": "stratified", "known": list(uplift["columns"]),
        "drop": [name for name in columns if name not in kept],
        "id": uplift["id"], "treatment": uplift["treatment"],
        "outcome_kind": uplift["outcome_kind"], "unlabeled": "drop",
    }

    return data


def treat_decision(problem: dict) -> Optional[dict]:
    """
    効果の見積もりの, 推論の段階の配る判断を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    decision: Optional[dict]
        type (treat) と budget (配る数の上限. 整数) だけの配る判断 (効果の
        見積もりでないか, 配る判断でなければ None)
    """
    # 効果の上位から上限まで配る判断 (損得の値と陽性クラスは無し)
    raw = active_value(problem, "action.decision")
    if not is_uplift_part(problem) or not isinstance(raw, dict) or (
        raw.get("type") != "treat"
    ):
        return None
    decision = {"type": "treat", "budget": whole(raw.get("budget"))}

    return decision


def price_of(problem: dict) -> Optional[dict]:
    """
    価格の最適化の値段, 売れた数, 原価, 商品の id, 行の id の列と予測に
    使う列をまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    price: Optional[dict]
        price (値段の列), units (売れた数の列), cost (原価の列), product
        (商品の id の列), id (行の id の列. 答えていない列は None),
        columns (予測に使う列. 値段の列は含まない) (価格の最適化で
        なければ None)
    """
    # 価格の最適化のときだけ (要らなくなった問いの古い答えは除外)
    if not is_price_part(problem):
        return None
    price: dict[str, Any] = {
        name: active_value(problem, f"{PART}.price.{name}")
        for name in ("price", "units", "cost", "product", "id")
    }
    price["columns"] = list(
        active_value(problem, f"{PART}.price.columns") or []
    )

    return price


def price_data(problem: dict) -> dict:
    """
    価格の最適化の, データの分析の段階に渡す値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        target (売れた数の列), task (price), split (stratified), known
        (予測に使う列と, 最後に値段の列), drop (他の使えるデータの列), id,
        price, cost, product, unlabeled (drop) (価格の最適化でなければ
        空)
    """
    # ML-EDA の値段を変えた記録の表のレシピの値 (値段の列は学習に使う列の
    # 最後)
    data: dict = {}
    price = price_of(problem)
    if price is None:
        return data
    kept = [*price["columns"], price["price"], price["units"],
            price["cost"], price["product"], price["id"]]
    columns = active_value(problem, "information.columns") or []
    data = {
        "target": price["units"], "task": "price", "split": "stratified",
        "known": [*price["columns"], price["price"]],
        "drop": [name for name in columns if name not in kept],
        "id": price["id"], "price": price["price"], "cost": price["cost"],
        "product": price["product"], "unlabeled": "drop",
    }

    return data


def price_decision(problem: dict) -> Optional[dict]:
    """
    価格の最適化の, 推論の段階の値段の判断を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    decision: Optional[dict]
        type (price), candidates (今の値段に対する変える割合の並び),
        max_change (変える幅の上限) だけの値段の判断 (価格の最適化で
        ないか, 値段の判断でなければ None)
    """
    # 候補の中で上限を超えない, 利益が最も大きい値段を選ぶ判断
    raw = active_value(problem, "action.decision")
    if not is_price_part(problem) or not isinstance(raw, dict) or (
        raw.get("type") != "price"
    ):
        return None
    candidates = raw.get("candidates")
    decision = {
        "type": "price",
        "candidates": (list(candidates) if isinstance(candidates, list)
                       else None),
        "max_change": raw.get("max_change"),
    }

    return decision


def demand_of(problem: dict) -> Optional[dict]:
    """
    需要の予測と発注の列, 先の期間の日数と学ぶ分位点の水準をまとめる
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    demand: Optional[dict]
        product (商品の id の列), date (日付の列), units (日ごとの売れた数の
        列), stock (在庫の数の列), id (行の id の列. 答えていない列は
        None), columns (商品の特徴の列), horizon (先の期間の日数. 答えて
        いなければ 7), levels (学ぶ水準. 小さい順で, 0.5 と水準 τ を含む)
        (需要の予測と発注でなければ None)
    """
    # 需要の予測と発注のときだけ (要らなくなった問いの古い答えは除外)
    if not is_demand_part(problem):
        return None
    demand: dict[str, Any] = {
        name: active_value(problem, f"{PART}.demand.{name}")
        for name in ("product", "date", "units", "stock", "id")
    }
    horizon = active_value(problem, f"{PART}.demand.horizon")
    demand.update(
        columns=list(active_value(problem, f"{PART}.demand.columns") or []),
        horizon=DEMAND_HORIZON if horizon is None else int(horizon),
        levels=learned_levels(problem),
    )

    return demand


def learned_levels(problem: dict) -> list[float]:
    """
    需要の予測と発注で学ぶ分位点の水準を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注)

    Returns
    ----------
    levels: list[float]
        答えた水準 (答えていなければ DEMAND_LEVELS) に 0.5 と水準 τ (損が
        書けていれば) を足し, 同じ水準を 1 つにまとめた小さい順の並び
    """
    # 品切れの損と売れ残りの損が同じなら τ は 0.5 で, 重ならないよう 1 つ
    # にまとめる (ML-Found の PinballLoss は重なった水準をエラーにする)
    answered = active_value(problem, f"{PART}.demand.levels")
    levels = {float(level) for level in (answered or DEMAND_LEVELS)}
    levels.add(0.5)
    threshold = decision_threshold(active_value(problem, "action.decision"))
    if threshold is not None and threshold["type"] == "order":
        levels.add(threshold["value"])
    levels = sorted(levels)

    return levels


def demand_data(problem: dict) -> dict:
    """
    需要の予測と発注の, データの分析の段階に渡す値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        target (日ごとの売れた数の列), task (demand), split (time), known
        (商品の特徴の列), drop (他の使えるデータの列), id, product, date,
        stock, horizon, unlabeled (drop) (需要の予測と発注でなければ
        空)
    """
    # ML-EDA の需要の記録の表のレシピの値 (過去の売れた数のずらしと曜日は
    # レシピの手順)
    data: dict = {}
    demand = demand_of(problem)
    if demand is None:
        return data
    kept = [*demand["columns"], demand["product"], demand["date"],
            demand["units"], demand["stock"], demand["id"]]
    columns = active_value(problem, "information.columns") or []
    data = {
        "target": demand["units"], "task": "demand", "split": "time",
        "known": list(demand["columns"]),
        "drop": [name for name in columns if name not in kept],
        "id": demand["id"], "product": demand["product"],
        "date": demand["date"], "stock": demand["stock"],
        "horizon": demand["horizon"], "unlabeled": "drop",
    }

    return data


def order_decision(problem: dict) -> Optional[dict]:
    """
    需要の予測と発注の, 推論の段階の発注の判断を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    decision: Optional[dict]
        type (order), shortage_cost, holding_cost, max_order だけの発注の
        判断 (需要の予測と発注でないか, 発注の判断でなければ None)
    """
    # 損の比から決まる水準の分位点から在庫を引き, 上限の中で発注する判断
    raw = active_value(problem, "action.decision")
    if not is_demand_part(problem) or not isinstance(raw, dict) or (
        raw.get("type") != "order"
    ):
        return None
    decision = {"type": "order",
                **{key: raw.get(key) for key in ("shortage_cost",
                                                 "holding_cost",
                                                 "max_order")}}

    return decision


def is_own(problem: dict) -> bool:
    """
    合うテンプレートが無いと答えた問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    own: bool
        機械学習を使い, テンプレートが「合うテンプレートは無い」か
    """
    # 使わない問題に残った古い答えは除く
    own = active_value(problem, f"{PART}.role") == OWN

    return own


def form_of(problem: dict) -> Optional[dict]:
    """
    課題の形の答えを, 画面の言葉と一緒にまとめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    form: Optional[dict]
        own (合うテンプレートが無いか) と, items (id, name, value, texts の並び.
        name は短い名前, value は答え, texts は画面の言葉の並び). 合うテンプレート
        が無い問題でなく, 課題の形にも答えていなければ None
    """
    # 段の中の答えと, 段をまたいで 1 つの答え. 選択肢の値は言葉に直す.
    # 役割から決まる成果物は, 答えたものではないので入れない
    names = {f"{PART}.{key}": name for key, name in FORM_NAMES.items()}
    items = []
    for key, name in (names | SHARED_NAMES).items():
        value = active_value(problem, key)
        if not is_answered(value) or not is_answered(
            get_value(problem, key)
        ):
            continue
        labels = {choice["value"]: short_label(choice)
                  for choice in BY_ID[key].get("choices", [])}
        values = value if isinstance(value, list) else [value]
        items.append({"id": key, "name": name, "value": value,
                      "texts": [labels.get(str(item), str(item))
                                for item in values]})
    own = is_own(problem)
    form = {"own": own, "items": items} if own or items else None

    return form


def training_of(problem: dict) -> dict:
    """
    学習・評価の段階に渡す, 最良を選ぶ指標と監視する指標を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    training: dict
        metric (その他と, テンプレートが記録しない指標は代わりの指標), monitor
        (valid/<指標>), mode (min か max), other (その他なら書いた名前
        name と向き better の辞書. テンプレートが記録しない指標なら, name は指標
        の表の値で, better は表の向き. 他は None). 異常の検知の距離に
        基づく度合い (学習しない) の場合と, テンプレートを使わない場合は other の
        他も全て None
    """
    # 学習しない異常の検知の距離に基づく度合いと, テンプレートを使わない問題は指標
    # を問わない
    metric = active_value(problem, f"{PART}.evaluation.metric")
    distance = is_anomaly_part(problem) and (
        active_value(problem, f"{PART}.anomaly.score") == "distance"
    )
    if distance or is_own(problem) or is_composed(problem):
        training: dict[str, Any] = {"metric": None, "monitor": None,
                                    "mode": None, "other": None}
        return training

    # その他はテンプレートが記録しないので, 名前と向きを残して代わりの指標で
    # 選ぶ. 学習の監視は, バッチの平均で書ける指標 (RMSE は二乗誤差で,
    # 生成して比で数える指標と数値の配列は loss で選ぶ)
    # テンプレートが記録しない表の指標も同じく, 表の値と向きを残す (画面は
    # METRIC_NAMES で名前を引く)
    other = None
    unrecorded = unrecorded_metric(problem)
    if metric == "other":
        other = {"name": active_value(problem, f"{PART}.evaluation.name"),
                 "better": active_value(problem,
                                        f"{PART}.evaluation.better")}
        metric = stand_in_metric(problem)
    elif unrecorded is not None:
        other = {"name": unrecorded,
                 "better": next(item["better"] for item in METRICS
                                if item["value"] == unrecorded)}
        metric = stand_in_metric(problem)
    better = next((item["better"] for item in METRICS
                   if item["value"] == metric), "lower")
    array = active_value(problem, f"{PART}.target.kind") == ARRAY_KIND
    monitor = ("valid/loss" if array or metric in LOSS_MONITORED
               else "valid/mse" if metric == "rmse"
               else f"valid/{metric}")
    training = {"metric": metric, "monitor": monitor,
                "mode": "max" if better == "higher" else "min",
                "other": other}

    return training


def horizon_mode_of(problem: dict, task: Optional[str]) -> Optional[str]:
    """
    時系列の予測の, 何期先の当て方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    task: Optional[str]
        列の予測のタスク (列の予測でなければ None)

    Returns
    ----------
    mode: Optional[str]
        point (N 期先だけ) か range (1〜N 期先の全て). 答えていなければ
        point. 時系列の予測でなければ None
    """
    # 時系列の予測だけ (要らなくなった問いの古い答えは除外)
    if task != "forecasting":
        return None
    mode = active_value(problem, f"{PART}.horizon_mode") or "point"

    return mode


def targets_of(problem: dict, task: Optional[str]) -> list[str]:
    """
    正解の列が複数のときの, 正解の列の並びを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    task: Optional[str]
        列の予測のタスク (列の予測でなければ None)

    Returns
    ----------
    targets: list[str]
        目的変数と他の正解の列 (target.extra を答えた回帰と時系列の予測
        だけ. 他は空. 1〜N 期先の全ての正解の列は ML-EDA が作るので
        入れない)
    """
    # 回帰と時系列の予測で, 他の正解の列を答えたときだけ
    extra = active_value(problem, f"{PART}.target.extra") or []
    if task not in ("regression", "forecasting") or not extra:
        return []
    targets = [active_value(problem, f"{PART}.target.column"), *extra]

    return targets


def target_count(problem: dict, task: Optional[str]) -> int:
    """
    回帰と時系列の予測でモデルが 1 件に出す値の数 (正解の列の数) を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    task: Optional[str]
        列の予測のタスク

    Returns
    ----------
    count: int
        他の正解の列があれば 1 + その数, 1〜N 期先の全てなら N, 他は 1
    """
    # 他の正解の列か, 1〜N 期先の全て
    targets = targets_of(problem, task)
    horizon = active_value(problem, f"{PART}.horizon")
    if targets:
        return len(targets)
    if horizon_mode_of(problem, task) == "range" and isinstance(
        horizon, int
    ) and not isinstance(horizon, bool) and horizon >= 1:
        return horizon

    return 1


def column_data(problem: dict, task: Optional[str]) -> dict:
    """
    データの分析の段階に渡す値を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    task: Optional[str]
        列の予測のタスク (列の予測でなければ None)

    Returns
    ----------
    data: dict
        目的の列, タスク, 分割, 使う列と除く列 (列の予測でなければ同じ
        名前の空の値) と, データの場所と読み方と入力の種類
    """
    # 要らなくなった問いの古い答えは除外. 数値の配列の正解の列は問わない
    value = active_value
    data = {
        "target": ARRAY_TARGET
        if value(problem, f"{PART}.target.kind") == ARRAY_KIND
        else value(problem, f"{PART}.target.column"),
        "task": task,
        "time_column": value(problem, f"{PART}.time_column")
        or value(problem, f"{PART}.split_time_column"),
        "series_by": value(problem, f"{PART}.series_by") or [],
        "split": split_draft(problem, task),
        "group_column": value(problem, f"{PART}.group_column"),
        "min_lag": value(problem, f"{PART}.available_lag"),
        "horizon": value(problem, f"{PART}.horizon"),
        "horizon_mode": horizon_mode_of(problem, task),
        "targets": targets_of(problem, task),
        "known": value(problem, "information.known") or [],
        "source": {"source": data_location(problem),
                   "loader": value(problem, "data.loader"),
                   "options": loading_options(problem)}
        if value(problem, "data.source") else None,
        "content_kind": content_kind_of(problem),
        "drop": drop_columns(problem),
    }

    # 複素数の配列を入れたときだけ, 入力と正解のどちらが複素数か
    given, answers = complex_sides(problem)
    answers = answers and data["target"] == ARRAY_TARGET
    if given or answers:
        data["complex"] = {"input": given, "target": answers}

    return data


def items_data(problem: dict) -> dict:
    """
    ファイルの組の役割の, データの分析の段階に渡す分割とグループを作る
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        split と groups (反映した書き出しの設定から. ファイルの組の役割
        でなければ空)
    """
    # 反映した設定が無ければ無作為 (辞書でない値は無いものとして)
    data: dict = {}
    if not is_items_part(problem):
        return data
    # 書き出しが正解の種類に合う設定だけ (recipe_from と同じ扱い)
    saved = get_value(problem, "data.export")
    function = EXPORT_FUNCTIONS.get(
        active_value(problem, f"{PART}.target.kind")
    )
    saved = (saved if isinstance(saved, dict)
             and saved.get("function") == function else {})
    groups = saved.get("groups")
    data = {"split": export_split(saved),
            "groups": dict(groups) if isinstance(groups, dict) and groups
            else None}

    return data


def generate_data(problem: dict) -> dict:
    """
    画像か表の生成の役割の, データの分析の段階に渡す分割を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    data: dict
        split (反映したレシピの split.method. 無ければ random. 画像か
        表の生成でなければ空)
    """
    # 目的の列が無いので層別にも時刻の順にもしない
    data: dict = {}
    if not is_generate_part(problem):
        return data
    saved = get_value(problem, "data.recipe")
    split = saved.get("split") if isinstance(saved, dict) else None
    method = split.get("method") if isinstance(split, dict) else None
    data = {"split": method if isinstance(method, str) and method
            else "random"}

    return data


def export_split(export: dict) -> str:
    """
    書き出しの設定の分割のしかたを返す関数

    Parameters
    ----------
    export: dict
        書き出しの設定 (split, groups)

    Returns
    ----------
    method: str
        split の method. 無ければ ML-EDA の既定 (グループがあれば group,
        無ければ random)
    """
    # 選んでいなければ ML-EDA と同じ既定
    split = export.get("split")
    method = split.get("method") if isinstance(split, dict) else None
    if not isinstance(method, str) or not method:
        method = "group" if export.get("groups") else "random"

    return method


def drop_columns(problem: dict) -> list[str]:
    """
    学習に使わずに落とす列を返す関数

    予測の時点で分からない列と使ってはいけない列に加えて, 今のやり方の
    列 (今のやり方で行動したか, 置いた量) も落とす. 今のやり方は決める
    ことの結果なので, 予測の時点では分からず, 学習に入れると答えが漏れる
    ため (比べる相手としてだけ使う). ユーザーが予測の時点で分かる列に
    入れた場合は落とさない (確認が注意を出す). 分かる列を答えたときは,
    使ってよいか決めていない列も落とす (分かる列は学習に使ってよい列
    なので, それ以外を使うと答えが漏れうるため). 相手をまとめる列は, 相手
    ごとに分けるなら落とす (落としても ML-EDA が元の表の値で分割する). 時刻
    の順で分けるなら, 店の違いのような手がかりになるので残す. 画像, 文,
    音声, 点群のファイルの読み込みでは, ファイル一覧の ID のような列
    (FILE_ID_COLUMNS) も落とす (使ってはいけない列を問わないため. 予測の
    時点で分かる列も問わないので, 分かる列の答えに関わらず落とす).
    数値の配列では, ファイルの場所は学習に使われず, 1 件ごとの誤差の表が件の
    名前に使うので落とさない

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    drop: list[str]
        落とす列 (重ならない. 目的の列は含めない)
    """
    # 分からない列, 使ってはいけない列, 今のやり方の列, 決めていない列,
    # ファイル一覧の ID のような列の順
    value = active_value
    names = ((value(problem, "information.unknown") or [])
             + (value(problem, "information.forbidden") or []))
    current = value(problem, "action.current") or {}
    known = value(problem, "information.known") or []
    if (isinstance(current, dict) and current.get("type") == "column"
            and current.get("column") not in known):
        names = names + [current.get("column")]
    if known:
        group = value(problem, f"{PART}.group_column")
        apart = grouped_column(problem)
        names = names + [name for name in undecided_columns(problem)
                         if name == apart or name != group]
    loader = get_value(problem, "data.loader")
    if isinstance(loader, str) and loader in CONTENT_LOADERS and (
        CONTENT_LOADERS[loader] != ARRAY_KIND
    ):
        columns = value(problem, "information.columns") or []
        names = names + [name for name in columns
                         if name in FILE_ID_COLUMNS]
    targets = [value(problem, f"{PART}.target.column"),
               *(value(problem, f"{PART}.target.extra") or [])]
    drop = []
    for name in names:
        if isinstance(name, str) and name not in targets and (
            name not in drop
        ):
            drop.append(name)

    return drop


def describe(
    problem: dict, part: Optional[Union[str, int]] = None
) -> list[str]:
    """
    問題の設定を, 課題から行動までの筋道の文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段に分けた問題で 1 つの段だけを要約するとき)

    Returns
    ----------
    sentences: list[str]
        要約の文 (答えた項目だけ. 段に分けた問題で段を選ばなければ, 段
        ごとの文に段の名前を付け, 段のつなぎの文を足す)
    """
    # 段を選べばその段. 選ばなければ段ごと (バージョン 1 とバージョン 2 は先に
    # バージョン 3 へ移行)
    problem = upgrade_problem(problem)
    passes = False
    if part is not None:
        # 最後でない段の出力は次の段が使う (意思決定は part_problem が
        # 「意思決定しない」にする)
        passes = is_chained(problem) and not is_final(
            problem, part_index(problem, part)
        )
        problem = part_problem(problem, part)
    if is_chained(problem):
        sentences = chained_describe(problem)
        return [closed(text) for text in sentences]

    # 課題と指標 (要らなくなった問いの古い答えは使わない. 答えは文の途中に
    # 埋め込むので, 末尾の「。」を外す)
    value = inline_value
    sentences = []
    if value(problem, "issue.pain"):
        head = PAIN_HEADS.get(str(value(problem, "issue.kind"))) or (
            f"{value(problem, 'issue.owner') or '誰か'}の課題"
        )
        sentences.append(f"{head}: {value(problem, 'issue.pain')}")
    if value(problem, "issue.current"):
        sentences.append(f"今のやり方: {value(problem, 'issue.current')}")
    kpi = value(problem, "issue.kpi") or {}
    if value(problem, "issue.kpi.name"):
        sentences.append(kpi_text(kpi))
    guard = value(problem, "issue.guard") or {}
    if isinstance(guard, dict) and value(problem, "issue.guard.name"):
        sentences.append(guard_text(guard))

        # 列の予測でない役割は, 推論の段階で数えない (過去のデータをたどれる
        # のは列の出力だけ)
        # 数えるのは最終の答えを出す段だけなので, 途中の段では出さない
        if get_value(problem, "ml.use") is True and not passes and not (
            is_column_part(problem)
        ):
            sentences.append(GUARD_BY_USER)

    # 決めること (予測より先) と機械学習の役割
    if value(problem, "action.what"):
        sentences.append(action_text(problem))
    uses = value(problem, "ml.use")
    if uses is False:
        reason = value(problem, "ml.reason")
        sentences.append("機械学習は使わない" + (f": {reason}" if reason
                                                 else ""))
        return [closed(text) for text in sentences]
    what = value(problem, f"{PART}.what")
    predicts = value(problem, f"{PART}.role") in (None, "predict")
    own = is_own(problem)
    if what:
        tasks = {item["value"]: item["label"].split(" ")[0] for item in TASKS}
        chosen = value(problem, f"{PART}.role")
        role = role_name(problem, chosen) if str(chosen) in ROLE_NAMES else ""
        task = tasks.get(str(value(problem, f"{PART}.task")), "")
        target = value(problem, f"{PART}.target.column")
        details = [part for part in (
            task, f"目的変数 {target}" if target else ""
        ) if part]
        head = ("機械学習で予測すること" if predicts
                else "機械学習に出させるもの" if own
                else f"機械学習の役割 ({role})" if role
                else "機械学習の役割")
        sentences.append(
            f"{head}: {what}"
            + (f" ({'、'.join(details)})" if details else "")
        )
    form = form_of(problem) or {"items": []}
    sentences += [f"{item['name']}: {listed_text(item['texts'])}"
                  for item in form["items"]]
    composed = is_composed(problem)
    if own or composed:
        baseline = value(problem, f"{PART}.baseline")
        sentences += [f"比べる相手: {baseline}"] if baseline else []
        sentences += (compose_texts(problem) if composed
                      else own_texts(problem))
    consumer = value(problem, f"{PART}.consumer")
    names = {item["value"]: item["label"] for item in CONSUMERS}
    if isinstance(consumer, str) and consumer in names:
        downstream = value(problem, f"{PART}.downstream")
        sentences.append(
            f"{'予測' if predicts else '出力'}の使い道: {names[consumer]}"
            + (f"。下流が求めるもの: {downstream}" if downstream else "")
        )
    decision = value(problem, "action.decision")
    if isinstance(decision, dict) and (
        decision.get("type") in DECISION_NAMES
    ) and applies(problem, BY_ID["action.decision"]):
        sentences.append(decision_text(decision) if decision["type"] != "none"
                         else none_text(consumer, predicts, passes))
    constraints = value(problem, "ml.constraints")
    if isinstance(constraints, list) and constraints:
        sentences.append("守る制約: " + "、".join(
            str(inline(item)) for item in constraints
        ))
    if value(problem, f"{PART}.autonomous") is True and isinstance(
        value(problem, f"{PART}.policy"), dict
    ):
        sentences.append(policy_text(problem))
    env_id = env_id_of(problem)
    needs = needs_text(
        lacking_needs(problem, "effect"), form_answers(problem)
    ) if is_policy_part(problem) else ""
    if env_id:
        sentences.append(f"方策を学ぶ環境: Gymnasium の {env_id}")
    elif needs:
        sentences.append(f"方策を学ぶ環境: {needs}")
    rank = rank_of(problem)
    if rank and rank["user"] and rank["item"]:
        sentences.append(
            f"並べ方: ユーザー ({rank['user']}) ごとにアイテム ({rank['item']}) を"
            + (f"上位 {rank['k']} 件" if rank["k"] else "上位から")
            + "並べる"
            + (f" (反応の時刻 {rank['time']} の順に分けて確かめる)"
               if rank["time"] else "")
        )
    group = group_of(problem)
    if group and group["columns"]:
        method = GROUP_STABILITY_NAMES.get(str(group["stability"]))
        sentences.append(
            f"まとめ方: {'、'.join(map(str, group['columns']))} の列から"
            + (f" {group['k']} つのグループ" if group["k"] else "グループ")
            + "を作る"
            + (f" (グループの安定性は{method}ときの一致で求める)" if method
               else "")
        )
    features = required_features(problem)
    if features:
        sentences.append("必要な機能: " + "、".join(features))
    if value(problem, "verification.success"):
        sentences.append(
            f"成功の基準: {value(problem, 'verification.success')}"
        )

    return [closed(text) for text in sentences]


def own_texts(problem: dict) -> list[str]:
    """
    合うテンプレートが無い問題の, 学習のコードをどうするかの文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (合うテンプレートが無いと答えたもの)

    Returns
    ----------
    texts: list[str]
        要約の文 (自分で用意するか, 学ばないので要らないか. テンプレートに足りない
        ものがあれば, その文も)
    """
    # 合うテンプレートがあっても, 自分で「合うテンプレートは無い」を選べる
    support = form_support(problem)
    status = None if support is None else support["status"]
    if status == "untrained":
        texts = ["学習のコード: 学ばない課題なので、要らない"]
    elif status == "ready":
        texts = ["学習のコード: テンプレートを使わずに、自分で用意する"]
    elif status in ("stages", "some_stages", "partial"):
        texts = ["学習のコード: 答えの全てに合うテンプレートが無いので、自分で用意する"]
    else:
        texts = ["学習のコード: 合うテンプレートが無いので、自分で用意する"]
    if support is not None and status not in ("untrained", "ready"):
        state = support["text"].removeprefix(NO_TEMPLATE)
        texts.append(f"テンプレートの状況: {state.removeprefix(NOT_WHOLE)}")
    if status != "untrained":
        texts.append(COMPOSE_STEP)
    elif support is not None and SOLVE_STEP in support["next"]:
        texts.append(SOLVE_STEP)

    return texts


def listed_text(texts: list[str]) -> str:
    """
    複数の答えを, 要約の文に並べる関数

    Parameters
    ----------
    texts: list[str]
        答え (選択肢の言葉か, 自分の言葉)

    Returns
    ----------
    text: str
        1 つならそのまま, 2 つ以上なら 1 つずつ「」で囲んだ文 (「、」を含む
        答えの切れ目が分かるように)
    """
    # 文の途中に埋め込むので, 末尾の「。」を外す
    names = [str(inline(text)) for text in texts]
    text = names[0] if len(names) == 1 else "".join(
        f"「{name}」" for name in names
    )

    return text


def action_text(problem: dict) -> str:
    """
    決めることを, 答えの形によらず崩れない文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (決めること action.what を答えたもの)

    Returns
    ----------
    text: str
        「決めること: 何 (決める人 誰、決める時点 いつ)」の形 (答えた項目
        だけ)
    """
    # 答えを助詞でつながず, 項目の名前の後ろに置く (「〜するを決める」に
    # しない)
    items = [
        f"{name} {inline_value(problem, key)}"
        for name, key in (("決める人", "action.who"),
                          ("決める時点", "action.when"))
        if inline_value(problem, key)
    ]
    text = f"決めること: {inline_value(problem, 'action.what')}" + (
        f" ({'、'.join(items)})" if items else ""
    )

    return text


def inline_value(problem: dict, key: str) -> Any:
    """
    要約の文の途中に埋め込む答えを, 末尾の「。」を外して返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    value: Any
        答え (要らない問いの古い答えは None. 文なら末尾の「。」を外す)
    """
    # 今の答えのもとで要る答えだけ
    value = inline(active_value(problem, key))

    return value


def chained_describe(problem: dict) -> list[str]:
    """
    段に分けた問題を, 段ごとの筋道の文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 段が 2 つ以上)

    Returns
    ----------
    sentences: list[str]
        課題に 1 つの文に, 段ごとの文 (段の名前を付けた文) と段のつなぎの
        文を足したもの
    """
    # 課題に 1 つの文は最後の段の要約から
    count = len(parts_of(problem))
    common = common_texts(problem, describe(problem, count - 1))
    names = [part_name(problem, index) for index in range(count)]
    sentences = [f"段: {' → '.join(names)}"]
    for index in range(count):
        sentences += [f"「{names[index]}」の段: {text}"
                      for text in describe(problem, index)
                      if text not in common]
        links = links_of(problem, index, "from")
        sentences += [
            f"「{names[index]}」の段の入力 {link.get('column')}: "
            f"「{link.get('part')}」の段の出力 {link.get('output')}"
            for link in links
        ]
        gives = {choice["value"]: short_label(choice) for choice in GIVES}
        sentences += [
            f"「{names[index]}」の段が受け取るもの: 「{use.get('part')}」の段の"
            f"{gives.get(str(use.get('gives')), inline(use.get('gives')))}"
            + (f" ({inline(use['how'])})" if use.get("how") else "")
            for use in links_of(problem, index, "uses")
        ]
        if links:
            sentences.append(
                f"「{names[index]}」の段: 学習では本当の観測で学び、推論では"
                "前の段の予測を受け取るので、結果は学習のときより悪くなる"
                "ことがあります"
            )
    sentences = common + sentences

    return sentences


def common_texts(problem: dict, final: list[str]) -> list[str]:
    """
    最後の段の要約のうち, 段の答えによらない文 (課題に 1 つの文) を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段が 2 つ以上)
    final: list[str]
        最後の段の要約

    Returns
    ----------
    texts: list[str]
        課題の答えだけから決まる最後の段の要約の文
    """
    # 機械学習を使わない課題では, 段の答えから出る文が無い
    if get_value(problem, "ml.use") is False:
        return final

    # 段の答えを役割だけにしても残り, さらに課題の答えを消すと無くなる文.
    # 段の答えから出た文は, ほかの段とたまたま同じでも, どの段の話かが分かる
    # ように段の名前を付けて残す
    index = len(parts_of(problem)) - 1
    reduced = copy.deepcopy(problem)
    reduced["ml"]["parts"] = [
        {key: part[key] for key in ("id", "role")
         if isinstance(part, dict) and key in part}
        for part in reduced["ml"]["parts"]
    ]
    bare = {"format_version": reduced["format_version"],
            "ml": {"use": reduced["ml"].get("use"),
                   "parts": reduced["ml"]["parts"]}}
    fixed = describe(bare, index)
    shared = [text for text in describe(reduced, index)
              if text not in fixed]
    texts = [text for text in final if text in shared]

    return texts


def limits_text(text: Any) -> Optional[str]:
    """
    行動の範囲か止める条件の答えを, 説明と数の 1 行の文にする関数

    Parameters
    ----------
    text: Any
        答えの文 (# で始まる行は説明, 他の行と ; の区切りは「名前: 値」)

    Returns
    ----------
    line: Optional[str]
        「説明 (名前: 値; 名前: 値)」の形 (文でないか空なら None)
    """
    # 説明の行と数の行に分け, 改行と続く空白は 1 つの空白に
    if not isinstance(text, str) or not text.strip():
        return None
    pieces = [" ".join(piece.split()) for piece in re.split(r"[;；\n]", text)]
    notes = [piece.lstrip("#").strip() for piece in pieces
             if piece.startswith("#")]
    entries = [piece for piece in pieces
               if piece and not piece.startswith("#")]
    line = inline(" ".join(note for note in notes if note))
    if entries:
        line = f"{line} ({'; '.join(entries)})".strip()

    return line or None


def policy_text(problem: dict) -> str:
    """
    方策の守りを文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    text: str
        「方策の安全上の制約: 行動の範囲 x. 止める条件 y. 外れたら z. 決める人 w」
        の形 (答えた項目だけ. 範囲と条件は limits_text の 1 行)
    """
    # 答えた項目だけの並び (外れたときの動きは名前. 答えの末尾の「。」は外す)
    value = inline_value
    names = {item["value"]: item["label"] for item in FALLBACKS}
    fallback = value(problem, f"{PART}.policy.fallback")
    action = value(problem, f"{PART}.policy.fallback_action")
    items = [
        ("行動の範囲",
         limits_text(value(problem, f"{PART}.policy.action_limits"))),
        ("止める条件", limits_text(value(problem, f"{PART}.policy.stop"))),
        ("外れたら", names.get(str(fallback), fallback)
         if fallback else None),
        ("その行動", action),
        ("違反の信号", value(problem, f"{PART}.policy.safety_key")),
        ("決める人", value(problem, f"{PART}.policy.approver")),
    ]
    parts = [f"{name} {item}" for name, item in items
             if item is not None and item != ""]
    text = "方策の安全上の制約: " + "。".join(parts)

    return text


def counted_of(problem: dict) -> Optional[str]:
    """
    守る指標がたどり直しで数える量の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    counted: Optional[str]
        ML-Inference の GUARD_COUNTS の, 意思決定の型の量の名前 (指さない,
        答えていない, 要らない問い, 型に無い量なら None)
    """
    # 今の意思決定の型の量だけ
    counted = active_value(problem, "issue.guard.counted")
    kind = used_value(problem, "action.decision.type")
    counts = GUARD_COUNTS.get(kind, {}) if isinstance(kind, str) else {}
    if not isinstance(counted, str) or counted not in counts:
        return None

    return counted


def guard_text(guard: dict) -> str:
    """
    守る指標を文にする関数

    Parameters
    ----------
    guard: dict
        守る指標 (name, unit, better, line, measure)

    Returns
    ----------
    text: str
        「守る指標: 名前 (単位、x を超えない、測り方)」の形
    """
    # 分かる値だけの並び (線の向きは指標の向きから)
    guard = {key: inline(item) for key, item in guard.items()}
    parts = []
    if guard.get("unit"):
        parts.append(str(guard["unit"]))
    line = guard.get("line")
    if line is not None and guard.get("better") in ("lower", "higher"):
        parts.append(f"{number_text(line)} を"
                     + ("超えない" if guard["better"] == "lower"
                        else "下回らない"))
    elif line is not None:
        parts.append(f"しきい値 {number_text(line)}")
    if guard.get("measure"):
        parts.append(f"測り方: {guard['measure']}")
    text = f"ガードレール指標: {str(guard['name']).strip()}" + (
        f" ({'、'.join(parts)})" if parts else ""
    )

    return text


def kpi_text(kpi: dict) -> str:
    """
    指標を文にする関数

    Parameters
    ----------
    kpi: dict
        指標 (name, unit, current, target, better)

    Returns
    ----------
    text: str
        「指標: 名前 (単位、今 x、目指す y、小さいほど良い)」の形
    """
    # 分かる値だけの並び
    kpi = {key: inline(item) for key, item in kpi.items()}
    parts = []
    if kpi.get("unit"):
        parts.append(str(kpi["unit"]))
    if kpi.get("current") is not None:
        parts.append(f"今 {number_text(kpi['current'])}")
    if kpi.get("target") is not None:
        parts.append(f"目指す {number_text(kpi['target'])}")
    if kpi.get("better") in ("lower", "higher"):
        parts.append("小さいほど良い" if kpi["better"] == "lower"
                     else "大きいほど良い")
    text = f"解けたと言える指標: {kpi['name']}" + (
        f" ({'、'.join(parts)})" if parts else ""
    )

    return text


def number_text(value: Any) -> str:
    """
    数を桁区切りで, 小数は 4 桁の有効数字で文にする関数

    Parameters
    ----------
    value: Any
        値 (数でなければそのまま文字列に)

    Returns
    ----------
    text: str
        文
    """
    # 整数は桁区切り, 小数は丸め. 手で書いた真偽値と空は, 数でないと分かる文
    if isinstance(value, bool) or value is None:
        text = f"{yaml_name(value)} (数でない値)"
    elif isinstance(value, list):
        text = "[" + ", ".join(number_text(item) for item in value) + "]"
    elif not isinstance(value, (int, float)):
        text = str(value)
    elif isinstance(value, int):
        text = f"{value:,}"
    else:
        text = f"{value:,.4g}"

    return text


def yaml_name(value: Any) -> str:
    """
    真偽値と空を, 問題の設定のファイルでの書き方にする関数

    Parameters
    ----------
    value: Any
        True, False か None

    Returns
    ----------
    name: str
        true, false か null
    """
    # YAML の名前 (Python の True と None を文に出さない)
    name = {True: "true", False: "false"}.get(value, "null")

    return name


def none_text(consumer: Any, predicts: bool, passes: bool = False) -> str:
    """
    意思決定しない問題の意思決定を, 何が起きるかが分かる文にする関数

    Parameters
    ----------
    consumer: Any
        予測の使い道 (CONSUMERS の値. 答えていなければ None)
    predicts: bool
        役割が予測か (予測でなければ「出力」と呼ぶ)
    passes: bool = False
        段に分けた問題の最後でない段か (出力は次の段が使う)

    Returns
    ----------
    text: str
        「意思決定: なし (人が予測を見て決める)」の形 (使い道を答えて
        いなければ括弧を付けない)
    """
    # 型の名前 (意思決定しない) を繰り返さず, 使い道から何が起きるかを書く.
    # 最後でない段は使い道によらず次の段に渡す
    output = "予測" if predicts else "出力"
    reasons = {
        "human": f"人が{output}を見て決める",
        "rule": "決まりで決める損得が未入力",
        "system": f"{output}を次の仕組みに渡す",
        "model": f"{output}を次の機械学習に渡す",
        "deliver": f"{output}をそのまま届ける",
    }
    reason = (f"{output}を次の段に渡す" if passes
              else reasons.get(str(consumer)))
    text = "意思決定: なし" + (f" ({reason})" if reason else "")

    return text


# 要約の文で値の後ろに付ける単位 (意思決定の項目から単位)
FIELD_UNITS = {"max_latency_ms": "ms"}


def decision_text(decision: dict) -> str:
    """
    意思決定の型と損得を文にする関数

    Parameters
    ----------
    decision: dict
        意思決定 (ML-Inference の形)

    Returns
    ----------
    text: str
        型と, 書いた損得と制約
    """
    # 型の名前と, 項目の名前と値 (数は桁区切り. 選んだ値は名前. 確率の差
    # で書いた効果は防げる割合と呼ばない)
    # 単位のある項目は値の後ろに単位
    items: list[Any] = [
        f"{decision_field_name(decision, key)} " + number_text(
            OPTION_NAMES.get(value, value)
            if key in OPTION_FIELDS and isinstance(value, str) else value
        ) + (f" {FIELD_UNITS[key]}" if key in FIELD_UNITS else "")
        for key, value in decision.items() if key != "type"
    ]
    text = f"意思決定: {DECISION_NAMES[decision['type']]}" + (
        f" ({'、'.join(items)})" if items else ""
    )

    return text
