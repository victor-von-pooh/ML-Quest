import copy
from pathlib import Path
from typing import Any, Mapping, Optional

from ml_quest.base_model import (
    BASE_SECONDS, base_item_steps, recipe_fault, used_base
)
from ml_quest.check import (
    GROUP_LEARNED, check_group, check_parts, check_shape, check_v1, finding,
    is_anomaly_part, is_column_part, is_demand_part, is_generate_part,
    is_group_part, is_items_part, is_policy_part, is_price_part,
    is_uplift_part, split_errors, undecided_columns
)
from ml_quest.compose_clouds import even_count
from ml_quest.compose_depths import (
    depth_fillings, depth_sentences, depth_steps
)
from ml_quest.compose_grids import coarse_step, grids_text
from ml_quest.compose_language import asked_name
from ml_quest.compose_letters import token_step, tokens_text
from ml_quest.compose_lines import Reading
from ml_quest.compose_names import (
    CONTENT_NAMES, FILE_WORDS, OWNER, TARGET_NAME, kinds_text, listed_names,
    plain_name
)
from ml_quest.compose_photos import (
    photos_text, shrinking_step
)
from ml_quest.compose_public import READS, fitting_steps, fitting_text
from ml_quest.compose_role import (
    RESIZE_HINT, beside_columns, beside_name, data_columns, data_shapes,
    data_traits, file_columns, is_composed, is_single_graph, is_target_array,
    letter_materials, movable_shapes, paired_names, place_column,
    read_composed, takes_all_rows, used_data, used_rows, written_split
)
from ml_quest.compose_rows import (
    blank_text, far_rows, held_text, lost_rows, place_steps, row_places,
    row_steps, row_text, run_column, source_names
)
from ml_quest.compose_talks import asked_talk, has_talks, has_texts
from ml_quest.data import (
    EXPORT_FUNCTIONS, ITEMS_LOADER, LEARNED_TEXT, PAIR_NAMES, learned_runs,
    role_columns
)
from ml_quest.demonstrations import drafted_recipe, idle_columns
from ml_quest.folder_pairs import mixed_files, paired_files
from ml_quest.generate_skeleton import CONDITION_TASKS
from ml_quest.given_split import SPLIT_TITLES, unused_text
from ml_quest.handoff import (
    ARRAY_KIND, ARRAY_TARGET, DENOISE_SECONDS, EXAMPLE_ITEM_STEPS,
    EXAMPLE_TARGET_STEPS, MULTILINGUAL_WRITER, SEGMENT_SECONDS, assembly_of,
    build_stages, column_model_example, export_split, export_stages,
    no_ml_message, project_of, writer_of
)
from ml_quest.item_fit import fitted_items, item_fit, items_text
from ml_quest.item_forms import uses_lens
from ml_quest.long_sounds import sounds_text
from ml_quest.mixed_pairs import partner_steps, partners_text
from ml_quest.parts import require_single
from ml_quest.problem import (
    active_value, alike_column, answer, closed, content_kind_of,
    data_location, demonstrations_of, get_value, questions, set_value,
    single_run, upgrade_problem, version_message, worded
)
from ml_quest.questions import (
    DEMAND_HORIZON, PART, QUESTIONS, SPLIT_NAMES, SPLITS, TOGETHER
)
from ml_quest.recipe_columns import (
    material_columns, without_column, without_material
)
from ml_quest.reread import stale_message

# レシピの分割の割合の既定値 (データの分析の段階で変えられる)
VALID_RATIO = 0.15
TEST_RATIO = 0.15

# 正解が文の問題の役割 (正解の種類「文」を選べる役割)
TEXT_ROLES = ("predict", "generate")

# 正解が文の問題の通知 (正解の文の列が決まっていないときと, 正解の文の
# 手順を下書きに入れないとき)
TEXT_TARGET_NOTE = ("正解の文の列が決まっていません。データの分析の段階で、"
                    "正解の文の列を目的変数に選んでください。")
# 問題の設定のファイルの書き方が崩れているときの通知 (問いの題が分かれば
# 題で言う)
SHAPE_NOTE = ("問題の設定のファイルで「{title}」の答えの書き方が崩れています。"
              "問題の設定の段階で答え直してください。")
FILE_NOTE = ("問題の設定のファイルの書き方が崩れています。問題の設定の段階で"
             "開き直して、答えを確かめてください。")

TEXT_STEP_NOTE = ("正解の文は、文を出す学習済みのモデルの tokenizer で番号の並び"
                  "にします。データの分析の段階で、正解の文の手順 "
                  "(pretrained_tokenizer) を足してください。")

# 正解が時間の区間の問題の正解の種類と, 区間の列が決まっていないときと,
# 区間を刻みにする手順が無いときの通知
SEGMENTS_KIND = "segments"
SEGMENTS_TARGET_NOTE = ("区間の列が決まっていません。音声のフォルダに区間の表 "
                        "(segments.csv) を置き、読み込みが作る列 segments を"
                        "目的変数に選んでください。")
SEGMENTS_STEP_NOTE = ("区間は、データの分析の段階で刻みごとのクラスにします。"
                      "正解の手順に区間を刻みに分ける手順 (segment_frames) を"
                      "置いてください。")

# 時間の区間のレシピの下書きで, 勧める同梱の例が無いとき (一から学習) の
# 1 件ごとの前処理. 16 kHz の 1 チャンネルにし, 先頭から長さをそろえる
# (区間は音声の先頭から数えるので, 先頭を残す)
SEGMENT_ITEM_STEPS = [
    {"op": "resample", "rate": 16000},
    {"op": "mix_channels", "channels": 1},
    {"op": "fix_length", "seconds": SEGMENT_SECONDS, "align": "start"},
]

# 正解が音声の問題 (雑音の除去) の正解の種類と, 正解の音声の列が決まって
# いないとき, 正解の音声を入力にそろえる手順が無いとき, 正解の音声ごとに
# 分けるときの通知
AUDIO_KIND = "audio"
AUDIO_TARGET_NOTE = ("正解の音声の列が決まっていません。音声のフォルダの正解"
                     "の表 (metadata.csv) に、雑音の無い正解の音声の場所を"
                     "書いた列を置き、その列を目的変数に選んでください。")
AUDIO_STEP_NOTE = ("正解の音声は、データの分析の段階で入力と同じ形にそろえ"
                   "ます。正解の手順に、正解の音声を入力にそろえる手順 "
                   "(align_audio) を置いてください。")
DENOISE_GROUP_NOTE = ("1 つの正解の音声に違う雑音を足した件が、学習用と"
                      "検証用やテスト用に分かれないよう、正解の音声ごとに"
                      "分けます。")

# 雑音の除去のレシピの下書きの 1 件ごとの前処理と正解の手順. 入力を
# 16 kHz の 1 チャンネルにし, 長さをそろえる. 正解の手順 (align_audio) は,
# 1 件ごとの前処理の 3 つの値で正解の音声を入力と同じ形にそろえる (値は
# 1 件ごとの前処理だけに書く)
DENOISE_ITEM_STEPS = [
    {"op": "resample", "rate": 16000},
    {"op": "mix_channels", "channels": 1},
    {"op": "fix_length", "seconds": DENOISE_SECONDS},
]
DENOISE_TARGET_STEPS = [{"op": "align_audio"}]

# 正解が数値の配列の問題のレシピの下書きの 1 件ごとの前処理と正解の手順.
# 入力はチャンネルごとに学習用の平均と標準偏差で標準化し, 正解は元の単位の
# まま書き出す (標準化は学習のスクリプトが行い, 元の単位に戻して測る)
ARRAY_ITEM_STEPS = [{"op": "standardize_array"}]
ARRAY_TARGET_STEPS = [{"op": "align_array"}]

# 数値の配列の下書きで, 似た件の分け方と, 正解の配列をそろえる手順が無い
# ときの通知
ARRAY_GROUP_NOTE = ("同じ計算や同じ対象から取った件が複数あるときは、データの"
                    "分析の段階で、分割の方法をグループごとにし、計算や対象の"
                    "列を選んでください。よく似た件が学習用とテスト用に分かれ"
                    "ると、新しい件での良さが、実際より高く出てしまいます。")
ARRAY_STEP_NOTE = ("正解の配列は、データの分析の段階で (チャンネル、位置) の"
                   "並びにそろえる必要があります。正解の手順に、正解の配列をそろえる手順 "
                   "(align_array) を置いてください。")

# 画像, 音声, 点群を使う式の下書きで, 式の値の範囲を伝える通知
COMPOSE_VALUE_NOTES = {
    "image": "式の image は、0 から 1 の画素の値になります。",
    "audio": "式の audio は、-1 から 1 の波形の値になります。",
    "pointcloud": ""
}

# 大きさの違う写真を, カメラの焦点距離と一緒に使う式の通知
COMPOSE_LENS_NOTE = (
    "画像の大きさが件ごとに違いますが、そろえる手順は下書きに入れていません。式で使"
    "うカメラの焦点距離と主点は、元の画像の画素で書かれているので、大きさを変えると"
    "合わなくなります。同じ大きさの画像だけにして、データを入れ直してください。"
)

# 件ごとに形が違うことだけを記録した, 前に入れたデータの通知
COMPOSE_OLD_NOTE = (
    "{noun}の形が件ごとに違います。前に入れたデータなので、そろえる手順が下書きに入"
    "っていません。データを入れ直すと、下書きに入ります。"
)

# 書いた式で学ぶ問題の下書きで, 1 件の中身の種類ごとに決めることの通知. 式は
# 書き出した値をそのまま使うので, 値を変える手順は下書きに入れない
COMPOSE_NOTES = {
    None: "式の値は、ここで書き出した値の単位になります。欠けた値があれば、"
          "「欠損の補完」か「欠損のある行の削除」の手順で無くしてください。",
    "image": "画像の大きさがそろわないなら、1 件ごとの前処理に「画像のリサイズ」"
             "を足してください。灰色とカラーが混ざるなら、どちらかにそろえて"
             "ください。" + COMPOSE_VALUE_NOTES["image"],
    "text": "文は、語彙の番号の並びにして書き出します。語彙の大きさと並びの長さ"
            "を、式に書いた大きさに合わせてください。",
    "audio": "音声の長さとチャンネルの数がそろわないなら、1 件ごとの前処理でそろ"
             "えてください。" + COMPOSE_VALUE_NOTES["audio"],
    "pointcloud": "点の数がそろわないなら、1 件ごとの前処理に「点の数の統一」を"
                  "足してください。",
    "array": ARRAY_GROUP_NOTE,
    "graph": "書き出す列には、式で使うものだけを選んであります。グラフのデータで"
             "は、「標準化」などの手順をまだ使えません。値が 0 から大きく離れてい"
             "るなら、式の中で「x / 1000」のように割ってください。",
}
LOST_ROWS_NOTE = (
    "式で使う {names} を作る手順が、レシピにありません。「前後の行の値を並べる」の"
    "手順を元に戻してください。"
)
COMPOSE_BLANK_NOTE = (
    "状態か操作の測れなかった値がある時刻は、書き出すときに除きます (列 {columns})。"
)
COMPOSE_NEAR_NOTE = (
    "{names} は、同じ回の前後の行の値です。写真や音や配列は 1 回だけ書き出し、学"
    "習のコードが、使う件の分だけを読みます。"
)
COMPOSE_FAR_NOTE = (
    "前後の行が同じ回に無い件は、学習を始めるときに除きます (1 回の記録につき "
    "{lost} 件{total})。"
)
COMPOSE_CAMERA_NOTE = (
    "カメラの画像の大きさと色をそろえる手順を入れてあります ({sizes})。細かい所を"
    "見分ける課題なら、「画像のリサイズ」の幅と高さを大きくしてください。式の画像"
    "は 0 から 1 の画素の値になるので、「画素の正規化」は足さないでください。"
)
COMPOSE_DEPTH_NOTE = (
    "カメラの画像の大きさをそろえる手順を入れてあります ({sizes})。細かい所を見分け"
    "る課題なら、「画像のリサイズ」の幅と高さを大きくしてください。式の画像は測った"
    "距離なので、「RGB への変換」と「画素の正規化」は足さないでください。"
)
COMPOSE_CLOUD_NOTE = (
    "点の数が点群ごとに違うので、{count:,} 点にそろえる手順を入れてあります。細か"
    "い形まで比べる課題なら、「点の数の統一」の点の数を大きくしてください。"
)
COMPOSE_SCALE_NOTE = (
    "モデルに当てさせる値が 0 から大きく離れているなら、「標準化」の手順を足し"
    "てください。"
)
COMPOSE_WHOLE_NOTE = (
    "学習するモデルが無く、データの全ての行を使って 1 つの答えを決めるので、学"
    "習用と検証用に分けません。"
)
COMPOSE_NETWORK_NOTE = (
    "1 枚のグラフの頂点と辺を毎回全て使うので、グラフは分けません。{marks}"
)
COMPOSE_MARKS_NOTE = (
    "学習用、検証用、テスト用の答えは、学習のコードが、書き出した値から決めます。"
)
COMPOSE_JOINED_NOTE = (
    "表の行を組ごとにまとめるか、決まった順に使う式があるので、学習では毎回、全て"
    "の行を元の順で一度に使います。学習用と検証用には分けないので、使っていない行"
    "にも合うかは、この学習の結果からは分かりません。行が多いほど、学習に時間がか"
    "かります。"
)
COMPOSE_JOINED_SPLIT = (
    "表の行を組ごとにまとめるか、決まった順に使う式があるので、行を分けると正しく"
    "計算できません。分け方を「全て学習用」にしてください。"
)
COMPOSE_SHAPE_NOTE = (
    "モデルの大きさは、入れたデータの 1 件の形から決めてあります。" + RESIZE_HINT
)
COMPOSE_TEXT_NOTE = (
    "文の列は、文のまま書き出します。モデルが読む番号の並びにするのは、学習の"
    "コードです。欠けた値があれば、「欠損のある行の削除」の手順で無くしてくださ"
    "い。"
)
COMPOSE_ASKED_NOTE = (
    "分割は、同じ問いの行がいつも同じ側に入るように、問いの列でグループごとにして"
    "あります。無作為に変えると、学習に使った問いで確かめることになります。"
)
COMPOSE_JOINT_NOTE = (
    "問いにつなぐ列は、どれか 1 つに値があれば、ほかは空でもかまいません。空の"
    "列は飛ばしてつなぎます。"
)
COMPOSE_PART_NOTE = (
    "分割は、問いにつなぐ列のうち、「{column}」が同じ行がいつも同じ側に入るよう"
    "に、グループごとにしてあります。無作為に変えると、学習に使った「{column}」"
    "で確かめることになります。"
)
COMPOSE_TALK_NOTE = (
    "会話の列は、発言の並びのまま書き出します。モデルの対話の書き方で番号の並び"
    "にするのは、学習のコードです。欠けた値があれば、「欠損のある行の削除」の手順"
    "で無くしてください。"
)
COMPOSE_START_NOTE = (
    "分割は、初めの user の発言までが同じ会話がいつも同じ側に入るように、会話の列"
    "でグループごとにしてあります。無作為に変えると、学習に使った会話の始まりで確"
    "かめることになります。"
)
COMPOSE_TOGETHER_NOTE = (
    "分割は、列「{column}」の値が同じ件がいつも同じ側に入るように、グループごとにし"
    "てあります。無作為に変えると、学習に使った件とほとんど同じ件で確かめることに"
    "なり、値が実際より良く出ます。"
)
SINGLE_RUN_NOTE = (
    "計算が 1 回分だけなので、時刻の順に並べて、後ろの時刻を検証用とテスト用にして"
    "あります。分かるのは、同じ計算の先の時刻での値です。境目の時刻は学習に使った時"
    "刻とよく似ているので、別の計算での値は、これより悪くなることがあります。"
)
COMPOSE_WRITTEN_NOTE = (
    "データに分け方が書いてあるので、列「{column}」の値でまとめる分け方は使いませ"
    "ん。"
)
COMPOSE_TARGET_NOTE = (
    f"式で {TARGET_NAME} を使うので、目的変数を、正解の配列の列 "
    f"{ARRAY_TARGET} にしてください。"
)
COMPOSE_SPLIT_NOTE = (
    "データに書いてある分け方 ({counts}) のとおりに分けます。"
)
COMPOSE_HELD_NOTE = (
    "その分け方には検証用が無いので、学習のコードが、学習用から無作為に選んだ一部"
    "を検証用に使います。同じ人や同じ場所の件がいくつもあるデータでは、学習用と検"
    "証用の両方に分かれて、検証用の値が実際より良く出ることがあります。避けるに"
    "は、検証用にする件を valid と書いた分け方にしてから、データを入れ直してくだ"
    "さい。"
)
COMPOSE_HELD_RUNS_NOTE = (
    "その分け方には検証用が無いので、学習のコードが、学習用から無作為に選んだ一部"
    "の回を検証用に使います。1 回の記録は、学習用と検証用に分かれません。"
)
COMPOSE_SINGLE_NOTE = (
    "その分け方には検証用が無く、学習用も 1 件だけなので、検証用に使う件が無く、"
    "学習を始められません。学習用を 2 件以上にするか、検証用の件を足してから、"
    "データを入れ直してください。"
)
COMPOSE_ABSENT_NOTE = (
    "{title}の {count:,} 件には {columns} が 1 件も無いので、書き出しません。"
)
COMPOSE_UNTESTED_NOTE = (
    "書き出すデータにテスト用が無いので、学習に使っていないデータでの成績を後で測"
    "るには、{columns}別のデータが要ります。"
)
COMPOSE_LACKING_NOTE = (
    "列「{columns}」の値が無い件は、書き出すときに除きます。"
)
COMPOSE_KINDS_NOTE = (
    "式で使う文字の列「{columns}」は、「ラベルエンコード」の手順で、種類ごとの番号に"
    "直します。番号と種類の組は、問題の設定の「式で使うもの」の説明にあるものと同じ"
    "です。並び順を変えると、式の番号と合わなくなります。"
)
COMPOSE_GRAPH_SPLIT_NOTE = (
    "列「{column}」に分け方の書いていないグラフがあるので、無作為に分けます。書い"
    "てあるとおりに分けるなら、どのグラフにも train、valid、test のどれかを書いて"
    "から、データを入れ直してください。"
)
COMPOSE_GRAPHS_NOTE = (
    "学習するモデルが無く、全てのグラフを使って 1 つの答えを決めるので、グラフを"
    "分けられません。分け方を「全て学習用」にしてください。"
)
COMPOSE_ONE_NOTE = (
    "グラフが 1 枚だけなので、1 件ごとに分けられません。1 件にするものを「分けな"
    "い」にしてください。"
)
COMPOSE_VALID_NOTE = (
    "検証用の分割がありません。学習のコードは検証用のデータで式の値を確かめる"
    "ので、検証用の割合を 0 より大きくしてください。"
)

# グラフのレシピの鍵から, 画面での呼び名
GRAPH_PARTS = {"nodes": "頂点", "edges": "辺", "graphs": "グラフ"}

# 区間の下書きの通知で, 長さをそろえる手順と秒数の引数を呼ぶ画面の名前.
# 持ち主は ML-EDA の STEP_NAMES と PARAM_NAMES. ML-Quest の中心は ML-EDA に
# 依存しないのでコピーを置き, ML-EDA を入れた環境のテスト
# (tests/test_names.py) で同じことを確かめる. 画面に op と引数の英字を
# 出さないため
LENGTH_STEP_NAMES = {
    "fix_length": "長さの統一",
    "pretrained_feature_extractor": "学習済みのモデルの特徴の抽出",
}
SECONDS_PARAM_NAME = "長さの秒数"

# 列の予測のレシピの下書きで, 最後に数の列を標準化するタスク
STANDARDIZED_TASKS = ("classification", "regression", "forecasting")

# 学習の環境に transformers (ML-Found の必要な機能 huggingface) が要る,
# 学習済みのモデルの 1 件ごとの前処理の手順 (ML-EDA の op)
HUGGINGFACE_STEPS = ("pretrained_tokenizer", "pretrained_feature_extractor",
                     "pretrained_image_processor")

# 効果の見積もり, 価格の最適化と需要の予測と発注のレシピの分割の
# 割合の既定値 (2 つの群の差で数える Qini と, 商品ごとの利益と発注の損の
# 比べの揺れを抑えるため, 他より多く検証用とテスト用に置く)
UPLIFT_VALID_RATIO = 0.2
UPLIFT_TEST_RATIO = 0.2

# 正解の種類から, ML-EDA のファイルの組の書き出しと, 入力と正解のディレク
# トリの名前 (ML-EDA の合成の見本と同じ)
EXPORTS = {kind: (function, *PAIR_NAMES[kind])
           for kind, function in EXPORT_FUNCTIONS.items()}

# レシピの分割のうち, 時刻の順を守るものと, 相手をまとめる列が要るもの
# (ML-EDA のレシピの split の method. 後者は分割の名前の grouped から)
TIME_SPLITS = ("time", "group_time")
GROUP_SPLITS = tuple(item["value"] for item in SPLITS if item["grouped"])

# 書き出しの分割のしかた (ML-EDA のバージョン 2 の書き出しの split の method.
# レシピの分割と違い, 時刻と層化の分け方を持たない) と, 書いていない割合の
# ML-EDA の既定
SPLIT_METHODS = ("random", "group", "none")
SPLIT_DEFAULTS = {"valid": 0.2, "test": 0.0}

# 書き出しの設定の鍵と, 書き出しごとの他の引数 (中身の手順 item_steps を
# 渡すと ML-EDA はバージョン 3 で書く)
EXPORT_KEYS = ("function", "inputs", "targets", "split", "groups", "origin",
               "options")
EXPORT_OPTIONS = {
    "export_image_masks": ("classes", "mask_suffix", "item_steps"),
    "export_capture_clouds": ("cloud_units", "item_steps"),
}

# 書き出しごとの, 中身の手順を渡せる項目の名前 (領域の手順は ML-EDA が画像
# の resize から決める)
STEP_ENTRIES = {
    "export_image_masks": ("image",),
    "export_capture_clouds": ("capture", "cloud"),
}

# 欠損値と種類の列はテンプレートが読めない. その列を直す手順を勧める通知. 手順
# の名前は ML-Fathom の画面と同じ日本語 (ユーザーはデータの分析の画面で
# 読み, その名前で手順の一覧を探す)
MISSING_NOTE = ("テンプレートは数の列だけを読むので、欠損値を読めません。欠損値は"
                "「欠損の補完」か「欠損のある行の削除」の手順で無くして"
                "ください。種類の列は「ワンホットエンコード」の手順で数の列"
                "にしてください。")

# 群の選び方の鍵と, 変えた点の文に使う名前 (受け渡しの group と同じ鍵)
GROUP_KEYS = {"columns": "グループ分けに使う列", "id": "行を見分ける列",
              "k": "グループの数", "stability": "グループの安定性の求め方"}


def require_column_part(problem: dict, purpose: str) -> None:
    """
    列の予測, ファイルの組, 画像か表の生成, 異常の検知, 効果の見積もり,
    価格の最適化, 需要の予測と発注の役割でなければ止める関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    purpose: str
        エラーメッセージに使う, 何をしようとしたか

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        方策の役割 (データの分析の段階を通らない) の場合と, 列の予測
        でも, ファイルの組でも, 画像か表の生成でも, 異常の検知でも, 効果の
        見積もりでも, 価格の最適化でも, 需要の予測と発注でもない
        場合
    """
    # 方策は環境とのやり取りで集めるので, データの分析の段階が無い. 他の
    # 役割のデータの約束は, データの分析の段階のバージョンの更新の後
    if is_policy_part(problem):
        raise ValueError(
            f"{purpose}はありません。方策は行動の結果を環境とのやり取りで集め"
            "るので、データの分析の段階 (レシピ) を通りません。"
        )

    # 書いた式で学ぶ問題は, 式がデータを使うときだけ
    if is_composed(problem):
        if not used_data(problem, read_composed(problem)):
            raise ValueError(
                f"{purpose}はありません。書いた式が手元のデータを使わないので、"
                "データの分析の段階 (レシピ) を通りません。"
            )
        return
    if not is_column_part(problem) and not is_items_part(problem) and (
        not is_generate_part(problem) and not is_anomaly_part(problem)
        and not is_uplift_part(problem) and not is_price_part(problem)
        and not is_demand_part(problem) and not is_text_target(problem)
        and not is_segments_target(problem) and not is_audio_target(problem)
        and not is_array_target(problem)
    ):
        raise ValueError(
            f"{purpose}を使えるのは、次の場合だけです: 「予測する」で正解の"
            "種類が表の列、画像の領域、点群、異常、予測期間の需要、文、時間"
            "の区間、音声、数値の配列の場合。"
            "「生成する」で正解の種類が画像、表、文の場合。「効果を見積もる」"
            "で、今ある記録から効果を見積もるか値段を選ぶ場合。「式で組み立"
            "てる」で、式が手元のデータを使う場合 (他の役割と正解の種類はまだ"
            "扱えません)。"
        )


def is_text_target(problem: dict) -> bool:
    """
    正解が文の問題 (役割が予測か生成で, 正解の種類が文) かを返す関数

    書き出せるテンプレートがあるか (型 assembly か) は問わない. データの分析の
    段階は, テンプレートの無い組でも正解の文の手順を組めるため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2 以降)

    Returns
    ----------
    text: bool
        正解が文の問題なら True
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除く)
    role = active_value(problem, f"{PART}.role")
    kind = active_value(problem, f"{PART}.target.kind")
    text = role in TEXT_ROLES and kind == "text"

    return text


def is_segments_target(problem: dict) -> bool:
    """
    正解が時間の区間の問題 (役割が予測で, 正解の種類が時間の区間) かを
    返す関数

    書き出せるテンプレートがあるか (型 assembly か) は問わない. データの分析の
    段階は, 音声でない組でも止める文を出せるため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2 以降)

    Returns
    ----------
    segments: bool
        正解が時間の区間の問題なら True
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除く)
    segments = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") == SEGMENTS_KIND
    )

    return segments


def is_audio_target(problem: dict) -> bool:
    """
    正解が音声の問題 (役割が予測で, 正解の種類が音声. 雑音の除去) かを
    返す関数

    書き出せるテンプレートがあるか (型 assembly か) は問わない. データの分析の
    段階は, 音声でない組でも止める文を出せるため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2 以降)

    Returns
    ----------
    audio: bool
        正解が音声の問題なら True
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除く)
    audio = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") == AUDIO_KIND
    )

    return audio


def is_array_target(problem: dict) -> bool:
    """
    正解が数値の配列の問題 (役割が予測で, 正解の種類が数値の配列) かを
    返す関数

    書き出せるテンプレートがあるか (型 assembly か) は問わない. データの分析の
    段階は, 入力が数値の配列でない組でも止める文を出せるため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2 以降)

    Returns
    ----------
    array: bool
        正解が数値の配列の問題なら True
    """
    # 役割と正解の種類の答え (要らない問いの古い答えは除く)
    array = active_value(problem, f"{PART}.role") == "predict" and (
        active_value(problem, f"{PART}.target.kind") == ARRAY_KIND
    )

    return array


def text_stages(problem: dict) -> tuple[dict, list[str]]:
    """
    正解が文の問題の後ろの段階ごとの値と, 確認の error の文を返す関数

    他の役割と違い, 骨組みを組めない error でも止めず通知にする. 正解の
    文の手順はデータの分析の段階で組むので, 問題の設定が途中でも始められる
    ようにするため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    found: tuple[dict, list[str]]
        handoff と同じ形の値と, 通知の文の並び

    Raises
    ----------
    ValueError
        機械学習を使わない場合
    """
    # 全ての error を通知にする. 書き方の崩れの文は問いの id を含むので,
    # 画面の言葉 (問いの題) に言い換える
    if get_value(problem, "ml.use") is not True:
        raise ValueError(no_ml_message(problem))
    blocking, exportable = split_errors(problem)
    shaped = bool(version_message(problem, "")) or bool(
        check_v1(problem) + check_parts(problem) + check_shape(problem)
    )
    titles = {item["id"]: worded(problem, item)["title"]
              for item in QUESTIONS}
    notes: list[str] = []
    for item in [*blocking, *exportable]:
        if not shaped:
            note = f"問題に直すところが残っています: {item['message']}"
        elif item["id"] in titles:
            note = SHAPE_NOTE.format(title=titles[item["id"]])
        else:
            note = FILE_NOTE
        if note not in notes:
            notes.append(note)
    found = (build_stages(problem), notes)

    return found


def recipe_from(problem: dict) -> dict:
    """
    問題の設定から, ML-EDA のレシピのテンプレートとデータの読み方を作る関数

    データの分析の段階で決めたレシピを反映していれば, それを返す

    Parameters
    ----------
    problem: dict
        問題の設定 (受け渡せる形)

    Returns
    ----------
    start: dict
        load (場所, 読み込みの種類と設定. データを入れていなければ None),
        recipe (ML-EDA のレシピの形. ファイルの組の役割では None),
        export (ML-EDA でファイルの組を書き出す設定. 関数の名前 function,
        入力と正解のフォルダ inputs と targets, 分割 split, グループ
        groups, 正解の出どころ origin, 他の引数 options. 列の予測では
        None), notes (通知の文の並び. 確認の error が残っていれば, その
        文も)

    Raises
    ----------
    ValueError
        骨組みを組めない確認の error がある場合, 列の予測でもファイルの組の
        役割でもない場合と, 入れたデータを今の答えで読み直していない場合
        (reread_data で読み直す)
    """
    # 受け渡しの値 (骨組みを組めない error があればエラー. 組める error は
    # 骨組みの書き出しと同じく止めずに通知を出す. バージョン 1 は先にバージョン 2 へ移行)
    problem = upgrade_problem(problem)
    require_single(problem, "レシピの下書き")
    if is_text_target(problem):
        stages, remaining = text_stages(problem)
    else:
        stages, exportable = export_stages(problem)
        # 画面に出す文なので問いの id は入れない (message に問いの題がある)
        remaining = [f"問題に直すところが残っています: {item['message']}"
                     for item in exportable]
    require_column_part(problem, "レシピの下書き")
    message = stale_message(problem)
    if message is not None:
        raise ValueError(message)
    data = stages["data"]
    if is_items_part(problem):
        start = {"load": load_of(data), "recipe": None,
                 "export": export_from(problem, data), "notes": []}
        start["notes"] = remaining + start["export"].pop("notes")
        return start
    notes = remaining

    # 反映したレシピがあればそれ. 無ければテンプレート (除く列, 系列ごとの決める
    # 時点で分かる最も新しい期の値, 分割)
    saved = get_value(problem, "data.recipe")
    if isinstance(saved, dict):
        recipe = copy.deepcopy(saved)
        notes += [item["message"] for item in recipe_conflicts(
            problem, recipe
        )[0] if item["id"] == f"{PART}.group_column"
            and not is_generate_part(problem)
            and not is_anomaly_part(problem)
            and not is_uplift_part(problem)
            and not is_price_part(problem)
            and not is_demand_part(problem)
            and not is_text_target(problem)
            and not is_composed(problem)]
        fault = recipe_fault(problem, recipe)
        notes += [closed(fault)] if fault else []
    elif is_composed(problem):
        recipe = compose_recipe(problem, notes)
    elif is_generate_part(problem):
        recipe = generate_recipe(
            active_value(problem, f"{PART}.target.kind"), notes
        )
    elif is_anomaly_part(problem):
        recipe = anomaly_recipe(data, notes)
    elif is_uplift_part(problem):
        recipe = uplift_recipe(data, notes)
    elif is_price_part(problem):
        recipe = price_recipe(data, notes)
    elif is_demand_part(problem):
        recipe = demand_recipe(data, notes)
    elif is_text_target(problem):
        recipe = text_recipe(data, stages["model"]["example"],
                             assembly_of(problem) is not None, notes,
                             writer_of(stages))
    elif is_segments_target(problem):
        recipe = segments_recipe(data, stages["model"]["example"], notes)
    elif is_audio_target(problem):
        recipe = denoise_recipe(data, notes)
    elif is_array_target(problem):
        recipe = array_recipe(problem, data, notes)
    else:
        recipe = skeleton_recipe(problem, data, notes)

    # データの読み方 (時刻の列は答えから)
    start = {"load": load_of(data), "recipe": recipe, "export": None,
             "notes": notes}

    return start


def load_of(data: dict) -> Optional[dict]:
    """
    受け渡しのデータの分析の値から, データの読み方を作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値

    Returns
    ----------
    load: Optional[dict]
        path, loader, options (時刻の列は答えから. データを入れていなければ
        None)
    """
    # 場所, 読み込みの種類と設定
    source = data.get("source")
    load = None
    if source:
        options = dict(source.get("options") or {})
        if data["time_column"]:
            options["time_column"] = data["time_column"]
        load = {"path": source["source"], "loader": source.get("loader"),
                "options": options}

    return load


def export_from(problem: dict, data: dict) -> dict:
    """
    ファイルの組の役割の, 書き出しの設定を返す関数

    反映した設定があり, 書き出しが正解の種類に合えばそれを返す

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. ファイルの組の役割)
    data: dict
        受け渡しのデータの分析の値

    Returns
    ----------
    export: dict
        書き出しの設定 (function, inputs, targets, split, groups, origin,
        options) と, 通知の文の並び (notes)
    """
    # 反映した設定 (書き出しが今の正解の種類に合う場合だけ)
    kind = active_value(problem, f"{PART}.target.kind")
    function, _, _ = EXPORTS[kind]
    saved = get_value(problem, "data.export")
    notes = []
    if isinstance(saved, dict) and saved.get("function") == function:
        export = {**copy.deepcopy(saved), "notes": notes}
        if not export.get("inputs") or not export.get("targets"):
            inputs, targets = pair_dirs(problem, kind, data, notes)
            export["inputs"] = export.get("inputs") or inputs
            export["targets"] = export.get("targets") or targets
        return export
    if isinstance(saved, dict):
        notes.append(f"反映した書き出しの設定 ({saved.get('function')}) は"
                     f"正解の種類 {kind} に合わないので、下書きから始めます。")

    # 下書き (ディレクトリ, 受け渡しの分割, 正解の出どころ)
    inputs, targets = pair_dirs(problem, kind, data, notes)
    export = {
        "function": function, "inputs": inputs, "targets": targets,
        "split": {"method": data["split"], "valid": VALID_RATIO,
                  "test": TEST_RATIO, "seed": 0},
        "groups": None, "origin": origin_of(problem), "options": {},
        "notes": notes,
    }

    return export


def pair_dirs(
    problem: dict, kind: str, data: dict, notes: list
) -> tuple[Optional[str], Optional[str]]:
    """
    入れたデータの場所から, 入力と正解のディレクトリを埋める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    kind: str
        正解の種類 (mask か point_cloud)
    data: dict
        受け渡しのデータの分析の値
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    dirs: tuple[Optional[str], Optional[str]]
        入力と正解のディレクトリ (分からなければ None)
    """
    # データを入れていないか, ファイルの組のデータセットを入れた場合は
    # 埋めない
    source = data.get("source") or {}
    location = data_location(problem)
    _, inputs, targets = EXPORTS[kind]
    dirs: tuple[Optional[str], Optional[str]] = (None, None)
    if not location:
        notes.append("データが入っていないので、入力と正解のフォルダを"
                     "選んでください。")
        return dirs
    if source.get("loader") == ITEMS_LOADER:
        notes.append("入れたデータは書き出したデータセットです。書き出し"
                     "直すなら、元の入力と正解のフォルダを選んで"
                     "ください。")
        return dirs

    # 場所に 2 つのディレクトリがあるか, 入力のディレクトリで隣に正解が
    # あればその 2 つ. 他は場所を入力に
    place = Path(location)
    if (place / inputs).is_dir() and (place / targets).is_dir():
        dirs = (str(place / inputs), str(place / targets))
    elif place.name == inputs and (place.parent / targets).is_dir():
        dirs = (str(place), str(place.parent / targets))
    else:
        dirs = (str(place), None)
        notes.append("正解のフォルダが分からないので選んでください (入力"
                     "は入れたデータの場所にしました)。")

    return dirs


def origin_of(problem: dict) -> dict:
    """
    問題の設定の正解の出どころから, ML-EDA の origin を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    origin: dict
        type, name, settings (今の処理なら process と処理の名前と設定,
        他は unknown)
    """
    # 今の処理だけ ML-EDA の種類と 1 対 1 に当たる
    origin: dict[str, Any] = {"type": "unknown", "name": None, "settings": {}}
    if active_value(problem, f"{PART}.target.source") == "process":
        settings = active_value(problem, f"{PART}.target.process.settings")
        origin = {
            "type": "process",
            "name": active_value(problem, f"{PART}.target.process.name"),
            "settings": {"note": settings} if settings else {},
        }

    return origin


def skeleton_recipe(problem: dict, data: dict, notes: list) -> dict:
    """
    受け渡しの値からレシピのテンプレートを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    data: dict
        受け渡しのデータの分析の値
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ
    """
    # 実演の記録は, 読み込みが決めた下書きから
    drafted = drafted_recipe(problem)
    if drafted is not None:
        drafted["split"] = draft_split(data, drafted["split"])
        return drafted

    # 除く列
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})

    # 時系列の過去の値 (時刻の間隔が分かれば時刻で, 分からなければ行で)
    if data["task"] == "forecasting":
        lag: dict[str, Any] = {
            "op": "lag",
            "columns": list(data.get("targets") or [data["target"]]),
            "lags": [data["min_lag"] or 1], "by": list(data["series_by"]),
        }
        interval = get_value(problem, "data.interval_seconds")
        if data["time_column"] and interval:
            lag.update(time=data["time_column"], freq=f"{int(interval)}s")
        else:
            notes.append("時刻の間隔が分からないので、過去の値は行でずらし"
                         "ます (データを入れると時刻でずらせます)。")
        steps.append(lag)

        # 正解は何期先の値 (過去の値の列は今の目的の値から作るので, 先へ
        # ずらすのはその後)
        lead: dict[str, Any] = {
            "op": "lead", "horizon": data["horizon"] or 1,
            "by": list(data["series_by"]),
        }
        if data.get("horizon_mode") == "range":
            lead["mode"] = "range"
        if "time" in lag:
            lead.update(time=lag["time"], freq=lag["freq"])
        steps.append(lead)

        # 過去の値の無い最初の行 (過去の値の列の欠損) を削除 (学習に使う
        # 列に欠損を残さないため)
        steps.append({"op": "drop_missing"})

    # 数の列の標準化 (目的変数は ML-EDA が選ばない. 桁の大きい列を
    # そのまま入れると, テンプレートのモデルがうまく学習できないため)
    if data["task"] in STANDARDIZED_TASKS:
        steps.append({"op": "standardize", "columns": "auto"})

    recipe = {
        "format_version": 1, "target": data["target"], "task": data["task"],
        "steps": steps, "split": draft_split(data),
    }
    if data.get("targets"):
        # 正解の列が複数 (ML-EDA の targets)
        recipe["targets"] = list(data["targets"])

    # 勧める同梱の例に合う 1 件ごとの前処理 (学習済みの音声のモデルの特徴の
    # 抽出など)
    example = column_model_example(problem, data.get("content_kind"))
    base = used_base(problem, data.get("content_kind"))
    if base is not None:
        # 元にする公開のモデルの層から組む例の部品に合わせる
        recipe["item_steps"] = base_item_steps(base)
        if base["kind"] == "audio":
            notes.append(
                f"音声を、先頭から {BASE_SECONDS} 秒にそろえます (長い音声は"
                "後ろを切り、短い音声は無音で埋めます)。推論でもこの秒までしか"
                "見ません。音声の長さに合わせて、手順"
                f"「{LENGTH_STEP_NAMES['fix_length']}」の"
                f"「{SECONDS_PARAM_NAME}」を変えてください。"
            )
    elif example in EXAMPLE_ITEM_STEPS:
        recipe["item_steps"] = copy.deepcopy(EXAMPLE_ITEM_STEPS[example])
    elif data.get("content_kind") == ARRAY_KIND:
        # 数値の配列は値の大きさが決まっていないので, 標準化しないと学習が
        # 進まない. 同じ計算から取った件は, 答えていなければ伝える
        recipe["item_steps"] = copy.deepcopy(ARRAY_ITEM_STEPS)
        if not data.get("group_column"):
            part_runs(problem, recipe["split"], notes)

    return recipe


def draft_split(data: dict, ratios: Optional[dict] = None) -> dict:
    """
    受け渡しの値から, レシピの分割の下書きを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値
    ratios: Optional[dict] = None
        検証用とテスト用の割合 valid と test を持つ分割 (None なら既定の割合)

    Returns
    ----------
    split: dict
        レシピの split
    """
    # 分割は受け渡しの値 (時系列は時刻の順, 相手をまとめる列があれば
    # グループごと, 分類は層化, 他は無作為). 時刻の順でも相手の列を書くと, 重なり
    # を通知する
    ratios = ratios or {"valid": VALID_RATIO, "test": TEST_RATIO}
    method = data["split"]
    group = data.get("group_column")
    split: dict[str, Any] = {"method": method, "valid": ratios["valid"],
                             "test": ratios["test"], "seed": 0}
    if group:
        split["column"] = group
    if method == "time" and data["task"] != "forecasting" and (
        data.get("time_column")
    ):
        # 時系列の予測でない分類と回帰は, 時系列として読まなくても時刻の
        # 順に分けられるように, 時刻の列を分割の設定 (split) に書く (ML-EDA
        # の split.time)
        split["time"] = data["time_column"]

    return split


def text_recipe(
    data: dict, example: Optional[str], drafted: bool, notes: list,
    writer: Optional[str] = None
) -> dict:
    """
    正解が文の問題のレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値
    example: Optional[str]
        勧める同梱の例 (受け渡しの model.example. 無ければ None)
    drafted: bool
        書き出せるテンプレートの組か (正解の文の手順は, この組で勧める例に
        EXAMPLE_TARGET_STEPS の手順がある場合だけ下書きに入れる)
    notes: list
        通知の文の並び (書き足す)
    writer: Optional[str] = None
        勧める例のモデルの代わりに書く, 改行や字下げが残る学習済みのモデル
        (writer_of の値. None なら例のモデルのまま)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ (正解の文の列, task: none, 除く列, 無作為の分割.
        正解の文の手順を入れるなら, 勧める例の 1 件ごとの前処理と, 正解の
        文を番号にする手順も). 正解の文の列が決まっていなければ target を
        書かない
    """
    # 除く列と分割. 正解の文は値をそのまま学ぶタスクでないので task: none
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    split = {"method": "random", "valid": VALID_RATIO, "test": TEST_RATIO,
             "seed": 0}
    recipe = {"format_version": 1, "task": "none", "steps": steps,
              "split": split}
    if data["target"]:
        recipe = {"format_version": 1, "target": data["target"],
                  **recipe}
    else:
        notes.append(TEXT_TARGET_NOTE)
    target_steps = EXAMPLE_TARGET_STEPS.get(example) if example else None
    if not drafted or target_steps is None:
        notes.append(TEXT_STEP_NOTE)
        return recipe

    # 正解の文を番号にする手順 (語彙は勧める例のモデルと同じ tokenizer)
    recipe["target_steps"] = copy.deepcopy(target_steps)
    if example in EXAMPLE_ITEM_STEPS:
        recipe["item_steps"] = copy.deepcopy(EXAMPLE_ITEM_STEPS[example])

    # 改行や字下げが残る学習済みのモデルに替えるなら, 元の文と正解の文の両方
    if writer is not None:
        for name in ("item_steps", "target_steps"):
            recipe[name][-1]["model"] = writer
    model = recipe["target_steps"][-1]["model"]
    notes.append(f"正解の文は {model} の tokenizer で番号に"
                 "します。モデルの定義で文を出すノードと同じモデルにして"
                 "ください。tokenizer が言語や課題を受けるモデルなら、"
                 "正解の文の手順に language と task を足せます。"
                 "長い文があれば並びの長さを増やしてください。")
    if writer is not None:
        notes.append(f"{writer} は英語で学んだモデルで、改行や字下げも元の"
                     "まま書けます。元の文が日本語なら、元の文と正解の文の"
                     f"両方の手順のモデルを {MULTILINGUAL_WRITER} に替えてく"
                     "ださい。日本語の 1 文字を 3 個に分けて数えるモデルで、"
                     "並びの長さを超えた文は後ろが切れるので、長さも増やして"
                     "ください。翻訳のモデルや日本語の T5 は、改行や字下げを"
                     "空白に変えるので、この課題には向きません。")

    return recipe


def segments_recipe(
    data: dict, example: Optional[str], notes: list
) -> dict:
    """
    正解が時間の区間の問題のレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値
    example: Optional[str]
        勧める同梱の例 (受け渡しの model.example. 無ければ None)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ (区間の列, task: none, 除く列, 無作為の分割, 区間を
        刻みごとのクラスにする手順と, 音声を先頭から決まった秒にそろえる
        1 件ごとの前処理. 勧める例があれば, その学習済みのモデルの特徴の
        抽出で長さをそろえる). 区間の列が決まっていなければ target を
        書かない
    """
    # 除く列と分割. 区間は値をそのまま学ぶタスクでないので task: none
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    split = {"method": "random", "valid": VALID_RATIO, "test": TEST_RATIO,
             "seed": 0}
    recipe = {"format_version": 1, "task": "none", "steps": steps,
              "split": split}
    if data["target"]:
        recipe = {"format_version": 1, "target": data["target"],
                  **recipe}
    else:
        notes.append(SEGMENTS_TARGET_NOTE)

    # 区間を刻みにする手順と, 長さをそろえる 1 件ごとの前処理 (勧める例の
    # 学習済みのモデルの特徴の抽出か, 一から学ぶなら波形の長さをそろえる手順)
    recipe["target_steps"] = copy.deepcopy(
        EXAMPLE_TARGET_STEPS.get(example or "")
        or [{"op": "segment_frames"}]
    )
    recipe["item_steps"] = copy.deepcopy(
        EXAMPLE_ITEM_STEPS.get(example or "") or SEGMENT_ITEM_STEPS
    )
    last = recipe["item_steps"][-1]
    notes.append(
        f"音声を先頭から {SEGMENT_SECONDS} 秒にそろえます (長い音声は後ろを"
        "切り、短い音声は無音で埋めます)。そろえた秒より後ろの区間は、学習"
        "にも評価にも使いません。推論でも音声の先頭からそろえた秒までしか"
        "見ないので、後ろの区間は出ません。音声の長さに合わせて、"
        f"手順「{LENGTH_STEP_NAMES.get(last['op'], last['op'])}」の"
        f"「{SECONDS_PARAM_NAME}」を変えてください。"
    )

    return recipe


def denoise_recipe(data: dict, notes: list) -> dict:
    """
    正解が音声の問題 (雑音の除去) のレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ (正解の音声の列, task: none, 除く列, 正解の音声
        ごとの分割, 周波数, チャンネル, 長さをそろえる 1 件ごとの前処理と,
        正解の音声を同じ形にそろえる正解の手順). 正解の音声の列が決まって
        いなければ target を書かず, 無作為に分ける
    """
    # 除く列と分割. 音声は値をそのまま学ぶタスクでないので task: none
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    split: dict[str, Any] = {"method": "random", "valid": VALID_RATIO,
                             "test": TEST_RATIO, "seed": 0}
    recipe = {"format_version": 1, "task": "none", "steps": steps,
              "split": split}
    if data["target"]:
        # 1 つの正解の音声に違う雑音を足した件を同じ分割に入れる (学習用と
        # 検証用に分かれると, 新しい音声での良さを高く測るため)
        split.update(method="group", column=data["target"])
        recipe = {"format_version": 1, "target": data["target"],
                  **recipe}
        notes.append(DENOISE_GROUP_NOTE)
    else:
        notes.append(AUDIO_TARGET_NOTE)

    # 入力をそろえる 1 件ごとの前処理と, 正解を同じ形にする正解の手順
    recipe["item_steps"] = copy.deepcopy(DENOISE_ITEM_STEPS)
    recipe["target_steps"] = copy.deepcopy(DENOISE_TARGET_STEPS)
    notes.append(
        f"入力の音声と正解の音声を、どちらも先頭から {DENOISE_SECONDS} 秒に"
        "そろえます (長い音声は後ろを切り、短い音声は無音で埋めます)。"
        "推論でもこの秒までしか見ません。音声の長さに合わせて、手順"
        f"「{LENGTH_STEP_NAMES['fix_length']}」の「{SECONDS_PARAM_NAME}」を"
        "変えてください。"
    )

    return recipe


def part_runs(problem: dict, split: dict, notes: list) -> None:
    """
    配列のデータの分割の下書きを, 計算や記録の回が分かるデータなら回ごと, 1 回の計
    算の時刻だけのデータなら時刻の順にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (配列を入れたもの)
    split: dict
        レシピの split (書き換える. 無作為でなければ変えない)
    notes: list
        通知の文の並び (分けた理由か, 似た件の分け方を書き足す)

    Returns
    ----------
    None
    """
    column, time = alike_column(problem), single_run(problem)
    if column and split["method"] == "random":
        split.update(method="group", column=column)
        notes.append(COMPOSE_TOGETHER_NOTE.format(column=column))
    elif time and split["method"] == "random":
        split.update(method="time", time=time)
        notes.append(SINGLE_RUN_NOTE)
    else:
        notes.append(ARRAY_GROUP_NOTE)


def array_recipe(problem: dict, data: dict, notes: list) -> dict:
    """
    正解が数値の配列の問題のレシピのテンプレートを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    data: dict
        受け渡しのデータの分析の値
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ (正解の配列の列, task: regression, 計算ごとのフォルダ
        なら計算ごとで, 無ければ無作為の分割, 入力をチャンネルごとに標準化する
        1 件ごとの前処理と, 正解の配列をそろえる正解の手順)
    """
    split = {"method": "random", "valid": VALID_RATIO, "test": TEST_RATIO,
             "seed": 0}
    steps = ([{"op": "drop_columns", "columns": list(data["drop"])}]
             if data["drop"] else [])
    recipe = {"format_version": 1, "target": data["target"],
              "task": "regression", "steps": steps, "split": split,
              "item_steps": copy.deepcopy(ARRAY_ITEM_STEPS),
              "target_steps": copy.deepcopy(ARRAY_TARGET_STEPS)}
    part_runs(problem, split, notes)

    return recipe


def recipe_features(recipe: Optional[dict]) -> list[str]:
    """
    レシピの 1 件ごとの前処理から, 学習の環境に要る機能の名前を返す関数

    Parameters
    ----------
    recipe: Optional[dict]
        ML-EDA のレシピ (recipe_from の recipe. 無ければ None)

    Returns
    ----------
    names: list[str]
        1 件ごとの前処理 (足した入力データのものも) か正解の文の手順に学習済みの
        モデルの手順 (HUGGINGFACE_STEPS) があれば huggingface (ML-Found の
        登録簿の名前). 無ければ空
    """
    # 1 件ごとの前処理と正解の文の手順. 手で書いたレシピの崩れた手順は
    # 見ない (書き出しで ML-EDA が止める)
    steps: list = []
    added = recipe.get("materials") if isinstance(recipe, dict) else None
    for part in [recipe, *(added if isinstance(added, list) else [])]:
        for key in ("item_steps", "target_steps"):
            found = part.get(key) if isinstance(part, dict) else None
            steps += found if isinstance(found, list) else []
    ops = [step.get("op") for step in steps if isinstance(step, dict)]
    names = (["huggingface"] if any(op in HUGGINGFACE_STEPS for op in ops)
             else [])

    return names


def generate_recipe(kind: str, notes: list) -> dict:
    """
    画像か表の生成の役割のレシピのテンプレートを作る関数

    Parameters
    ----------
    kind: str
        正解の種類 (image か table)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ (目的の列の無い task: none と, 無作為の分割)
    """
    # テンプレートは条件の無い生成なので目的の列もタスクも無い (画像はクラスを
    # 目的変数にすると条件になる). 画像の大きさと, 表の落とす列と欠損の
    # 扱いはデータの分析で決める
    if kind == "table":
        notes.append("書き出した列を全て作ります。ID のような列と作らない列"
                     "は「列の削除」の手順で消し、欠損は「欠損の補完」か"
                     "「欠損のある行の削除」の手順で無くしてください (標準化"
                     "とワンホットエンコードはテンプレートがするので足しません)。")
    else:
        notes.append("画像の大きさがそろわないなら、1 件ごとの前処理に"
                     "「画像のリサイズ」を足して幅と高さを決めてください。")
        notes.append("クラスを指定して作るなら、クラスを目的変数にして"
                     "タスクを classification にすると、クラスを条件にして"
                     "学びます。")
    split = {"method": "random", "valid": VALID_RATIO, "test": TEST_RATIO,
             "seed": 0}
    recipe = {"format_version": 1, "task": "none", "steps": [],
              "split": split}

    return recipe


def camera_steps(
    reading: Reading, name: str, trait: dict, filled: bool
) -> list[dict]:
    """
    ロボットの実演の記録の, カメラ 1 台の画像をそろえる手順を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        カメラの画像の, 式で使う名前
    trait: dict
        カメラの画像の記録 (content_shapes の結果)
    filled: bool
        深度のカメラなら, 測れなかった所を埋めてよいか

    Returns
    ----------
    steps: list[dict]
        ML-EDA の手順. 公開のモデルに渡すカメラは, そのモデルに合う大きさにする
    """
    # 下書きの大きさがモデルに合えば, 大きさの手順は返らない
    fitted = fitting_steps(reading, "image", trait["shape"], [name, *(
        row for row, item in reading.rows.items() if item["data"] == name
    )])
    changed = {step["op"] for step in fitted}
    steps = fitted + [step for step in depth_steps(trait["steps"], filled)
                      if step["op"] not in changed]

    return steps


def compose_recipe(problem: dict, notes: list) -> dict:
    """
    書いた式で学ぶ問題のレシピのテンプレートを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (式がデータを使うもの)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA のレシピ. 分割は, データに書いてある分け方 (無ければ無作為で, 文
        を番号にする課題は, 問いの列でまとめて分ける. まとめて分ける列を答えて
        いれば, その列. モデルの無い課題は分割しない). 式で使わない列は削除す
        る. 正解の配列を使うときだけ目的変数があり, 画像や音声と組にした配列か,
        一緒に置いた表の列を使うときだけ, それを入力データに足す. 公開のモデルに渡す
        画像の色の数と大きさ, 音の周波数とチャンネルの数は, そのモデルに合わせ
        る. 行の組か順に頼る式のある課題も分割しない
    """
    kind, reading = content_kind_of(problem), read_composed(problem)
    names = used_data(problem, reading)
    near = used_rows(reading, names)
    whole = takes_all_rows(problem, reading)
    given = None if whole else written_split(problem)
    split: dict[str, Any] = {"method": "none"}
    if given:
        split = {"method": "given", "column": given["column"]}
    elif not whole:
        split = {"method": "random", "valid": VALID_RATIO, "test": TEST_RATIO,
                 "seed": 0}
    together = None if whole else active_value(problem, TOGETHER)
    # 前後の時刻を使う式では, 式に書いた回の分け方に合わせる. 計算の名前を番号とし
    # て使う式では, まとめて分けると, 検証用の計算の番号が学習されない
    learned = learned_runs(problem)
    if learned or (
        kind == "array" and near and together == alike_column(problem)
    ):
        together = None
    if together and not given:
        split.update(method="group", column=together)
    elif reading.sequences and not given:
        # 1 つの問いに答えや組がいくつもある表では, 行ごとに分けると, 同じ問い
        # が学習用と検証用の両方に入る
        asked = asked_name(reading, data_traits(problem))
        split.update(method="group", column=data_columns(problem)[asked])
    elif split["method"] == "random" and single_run(problem):
        split.update(method="time", time=single_run(problem))
    recipe: dict[str, Any] = {"format_version": 1, "task": "none",
                              "steps": [], "split": split}
    beside: list[dict] = []
    if kind == "graph":
        recipe = graph_recipe(problem, names, split)
    elif kind is None:
        # 前後の行の値を並べてから, 式で使わない列を落とす (文や時刻の列が残る
        # と, 書き出しで止まる. 文のモデルに渡す列は, 落としても入力データに入る)
        columns = data_columns(problem)
        used = [columns[name] for name in names
                if name not in (*near, *reading.encoded)]
        for place in row_places(near, columns).values():
            used += [place] if isinstance(place, str) else place
        dropped = [column for column in columns.values()
                   if column not in used]
        # 行の順に頼る式では, 値の無い行を除くと離れた行がつながるので, 除かない
        # (学習のコードが, 欠けた値のある列を伝えて止める)
        beside = row_steps(near, columns, [] if whole else used)
        recipe["steps"] = beside + (
            [{"op": "drop_columns", "columns": dropped}] if dropped else []
        )
        run = run_column(near, columns)
        if run and split["method"] == "random":
            split.update(method="group", column=run)
        notes += row_text(near, run is not None,
                          "" if together else split["method"])
    elif any(is_target_array(problem, name) for name in names):
        recipe.update({"target": ARRAY_TARGET, "task": "regression",
                       "target_steps": copy.deepcopy(ARRAY_TARGET_STEPS)})
    if kind == "text":
        main = CONTENT_NAMES[kind]
        recipe["item_steps"] = [
            token_step(reading, main) if main in reading.encoded
            else {"op": "vocabulary"}
        ]
    if kind in CONTENT_NAMES and near:
        # 前後の行がどの写真のものかだけを並べる. 式が使うのは, 元の行の値
        columns = file_columns(problem)
        beside = place_steps(near, columns, place_column(problem))

        # フォルダに置いた表の値は文字のまま読むので, 時刻は先に数か日時にする.
        # 日時の読み方は, データを入れたときに決めたものを書く. 任せると, 初めの
        # 値しだいで日と月が入れ替わる. 数字の年月日を式でも使うなら, 数のまま
        clock = next((item["time"] for item in near.values()), None)
        trait = data_traits(problem).get(clock, {})
        dated = "clock" in trait and not ("cast" in trait and clock in names)
        if dated or "cast" in trait:
            beside.insert(0, {"op": "cast", "columns": [trait["column"]], **(
                {"to": "datetime", "format": trait["clock"]["format"]}
                if dated else {"to": trait["cast"]}
            )})
        recipe["steps"] = [*beside]
        if split["method"] == "random":
            split.update(
                method="group", column=run_column(near, columns, True)
            )
        names = source_names(near, names)
    traits, files = data_traits(problem), paired_files(problem, names)
    mixed, own = mixed_files(problem, names), CONTENT_NAMES.get(kind)

    # 件の側の形が件ごとに違えば, 相手や通知は, 下書きの手順でそろえた後の形で決める
    fit, fitted = item_fit(problem), fitted_items(problem)
    fitting = fitting_text(
        reading, [name for name in names if name not in mixed], files,
        fit is not None
    ) if kind in READS else ""
    if fitting:
        shape = data_shapes(problem).get(CONTENT_NAMES[kind])
        recipe["item_steps"] = fitting_steps(
            reading, kind, shape, [CONTENT_NAMES["image"], *files, *near]
        )

    # 学習するモデルが大きい写真や細かい格子を丸ごと計算すると, メモリと時間が足りな
    # くなる
    shrinking = shrinking_step(problem) if kind == "image" else (
        coarse_step(problem)
    )
    if fit is not None:
        recipe["item_steps"] = copy.deepcopy(fit.steps)
    elif shrinking:
        recipe["item_steps"] = [shrinking]

    # ロボットの実演の記録は, カメラごとに大きさが違うので, 手順も 1 台ずつ決める
    fillings = depth_fillings(problem, reading)
    shots = {name: camera_steps(reading, name, trait, fillings.get(name, True))
             for name, trait in traits.items() if "camera" in trait}
    basics = COMPOSE_NOTES[kind]
    photos = photos_text(fitted) if (
        kind == "image" or "image" in mixed.values()
    ) else ""
    evened = "" if fit is None else items_text(problem, fit)
    if kind in COMPOSE_VALUE_NOTES and traits.get(own):
        # 形がそろっているか, そろえる手順が下書きに入るか, 入らない理由を伝える
        basics = (
            evened if fit is not None or "uneven" not in traits[own] else
            COMPOSE_LENS_NOTE if uses_lens(problem, names) else
            COMPOSE_OLD_NOTE.format(noun=FILE_WORDS[kind])
        ) + (photos if kind == "image" else "") + COMPOSE_VALUE_NOTES[kind]
    if kind == "audio":
        basics = sounds_text(fitted) + basics
    count = even_count(reading, traits.get(own)) if (
        kind == "pointcloud" and fit is None
    ) else None
    if kind == "array" and split["method"] in ("group", "time"):
        # 計算ごとか時刻の順に分けてあれば, 似た件の分け方を伝えない
        basics = SINGLE_RUN_NOTE if split["method"] == "time" else ""
    basics = grids_text(problem) + basics
    if count is not None:
        recipe["item_steps"] = [{"op": "sample_points", "points": count}]
        basics = COMPOSE_CLOUD_NOTE.format(count=count)
    if shots:
        sizes = "、".join(
            f"{traits[name]['camera']} は {step['width']} x {step['height']}"
            for name, steps in shots.items() for step in steps
            if step["op"] == "resize" and name in names
        )
        text = COMPOSE_CAMERA_NOTE if any(
            name in names and not traits[name].get("depth") for name in shots
        ) else COMPOSE_DEPTH_NOTE
        basics = text.format(sizes=sizes) if sizes else ""
        basics += "".join(depth_sentences(problem))
        recipe["item_steps"] = shots.pop(CONTENT_NAMES[kind])

    # 画像や音声と組にした, 配列と画像と音声
    shots |= partner_steps(fitted, reading, names)
    apart = {} if fit is None else fit.apart
    shots |= copy.deepcopy(apart)
    paired = [{**traits[name], "steps": shots[name]} if name in shots
              else traits[name] for name in paired_names(problem, names)]
    aligned = [item["column"] for name, item in traits.items()
               if name in files and name not in apart]
    if paired:
        # 件と同じ種類の相手には, 件の側の大きさや周波数の手順を, 同じ値でかける
        # (片方だけ変わると, 画素や時刻がずれる)
        recipe["materials"] = [
            {"name": item["material"], "kind": item.get("kind", "array"),
             "column": item["column"],
             **({"align": True} if item["column"] in aligned and (
                 "camera" not in item
             ) else {}),
             **({"item_steps": copy.deepcopy(item["steps"])}
                if item.get("steps") else {})}
            for item in paired
        ]

    # 文のモデルに渡す文字の列
    letters = letter_materials(problem, reading, names)
    if letters:
        recipe["materials"] = [*recipe.get("materials", []), *letters.values()]

    # 画像や音声と一緒に置いた表の列
    placed = beside_columns(problem, names)
    if placed:
        recipe.setdefault("materials", []).append({
            "name": beside_name(problem), "kind": "table", "columns": [
                column for columns in placed.values() for column in columns
            ]
        })
        written = [column for name, columns in placed.items()
                   if "cast" in traits[name] for column in columns]
        if written:
            recipe["steps"].append(
                {"op": "cast", "columns": written, "to": "float"}
            )

    # 種類ごとの番号に直す文字の列. 番号は, 式を読むときと同じ並びで付ける
    encoded = kind_steps(problem, reading, names)
    if encoded:
        recipe["steps"] += encoded
    numbered = [column for step in encoded for column in step["columns"]]

    # 配列か分け方の無い件は書き出しで止まり, 深度の画像などは式の形に合わない
    # ので, 使わない列を落とす前に除く. 前後の行の値は, 行が抜ける前に並べる
    lacking = dict.fromkeys(
        [item["column"] for item in (*paired, *map(traits.get, placed))
         if item.get("lacking") and "group" not in item]
        + [trait["column"] for trait in traits.values()
           if trait.get("lacking") and trait.get("column") in (
               *numbered, *(item["column"] for item in letters.values())
           )]
        + [column for name in names
           for column in traits.get(name, {}).get("whole", [])]
        + ([given["column"]] if given and given.get("lacking") else [])
    )
    if lacking:
        recipe["steps"][len(beside):len(beside)] = [
            {"op": "filter_rows", "column": column, "compare": "notna"}
            for column in lacking
        ]

    # 実演の記録の状態と操作は, 測れなかった行で何十列も一度に欠けることがある
    blank = [column for name in placed if "group" in traits[name]
             for column in traits[name].get("lacking", [])]
    if blank:
        recipe["steps"].append({"op": "drop_missing", "columns": blank})
    tokens = tokens_text(reading, names)
    notes += [*([COMPOSE_TEXT_NOTE] if has_texts(reading) else []),
              *([COMPOSE_JOINT_NOTE] if reading.joints else []),
              *([COMPOSE_TALK_NOTE] if has_talks(reading) else [])] or [
        text for text in [evened + fitting if fitting else (
            tokens if kind == "text" and tokens else basics
        )] if text
    ]
    # 件と種類の違う相手は, 件とは別にそろえる
    beyond = partners_text(fitted, reading, names) + (
        "" if kind == "image" else photos
    )
    if beyond:
        notes.append(beyond)
    if letters:
        notes.append(tokens)
    if together:
        notes.append((COMPOSE_WRITTEN_NOTE if given else COMPOSE_TOGETHER_NOTE)
                     .format(column=together))
    elif learned and not given and not near:
        notes.append(LEARNED_TEXT.format(column=learned))
    elif reading.sequences and not given:
        notes.append(
            COMPOSE_START_NOTE if asked_talk(reading) is not None
            else COMPOSE_PART_NOTE.format(column=split["column"])
            if reading.joints else COMPOSE_ASKED_NOTE
        )
    if numbered:
        notes.append(COMPOSE_KINDS_NOTE.format(columns="」「".join(numbered)))
    if lacking:
        notes.append(COMPOSE_LACKING_NOTE.format(columns="」「".join(lacking)))
    if blank:
        notes.append(COMPOSE_BLANK_NOTE.format(columns=listed_names(blank)))
    if beside and kind is not None:
        episodes = demonstrations_of(problem).get("episodes")
        lost = far_rows(near)
        notes.append(COMPOSE_NEAR_NOTE.format(names="、".join(near)) + (
            COMPOSE_FAR_NOTE.format(lost=lost, total=(
                f"。{episodes:,} 回で {episodes * lost:,} 件" if episodes
                else ""
            )) if lost else ""
        ) + held_text(near))
    elif beside and not whole:
        notes.append(blank_text(near, columns, [
            reading.encoded.get(name, {}).get("column", name)
            for name in names
        ]))
    if given:
        needed = {column: column for column in lacking}
        if TARGET_NAME in names and TARGET_NAME in traits:
            origin = traits[TARGET_NAME].get("origin")
            needed[ARRAY_TARGET] = origin or "正解"
        notes += split_notes(
            given, needed, bool(near) and kind in CONTENT_NAMES
        )
    unused = None if whole else get_value(problem, "data.unused_split")
    if unused:
        notes.append(unused_text(unused))
    written = None if whole or given else get_value(problem, "data.split")
    if written:
        notes.append(COMPOSE_GRAPH_SPLIT_NOTE.format(column=written["column"]))
    if movable_shapes(problem, reading):
        notes.append(COMPOSE_SHAPE_NOTE)
    if is_single_graph(problem):
        marked = any("part" in traits.get(name, {}) for name in names)
        notes.append(COMPOSE_NETWORK_NOTE.format(
            marks=COMPOSE_MARKS_NOTE if marked else ""
        ))
    elif whole:
        notes.append(COMPOSE_JOINED_NOTE if reading.networks
                     else COMPOSE_WHOLE_NOTE)
    elif kind is None and not reading.sequences:
        notes.append(COMPOSE_SCALE_NOTE)

    return recipe


def split_notes(
    given: Mapping[str, Any], needed: Mapping[str, str], runs: bool
) -> list[str]:
    """
    データに書いてある分け方のうち, 書き出されるものと, 足りない分割を伝える文を作る関
    数

    Parameters
    ----------
    given: Mapping[str, Any]
        given_split の split の記録
    needed: Mapping[str, str]
        式で使うので, 値の無い件を書き出せない列から, 画面に出す名前
    runs: bool
        学習のコードが, 検証用を記録の回ごとに選ぶか

    Returns
    ----------
    notes: list[str]
        画面の文
    """
    lost = {name: [needed[column] for column in columns if column in needed]
            for name, columns in (given.get("absent") or {}).items()
            if name != "train"}
    counts = {name: count for name, count in given["counts"].items()
              if not lost.get(name)}
    notes = [COMPOSE_SPLIT_NOTE.format(counts="、".join(
        f"{SPLIT_TITLES[name]} {count:,} 件" for name, count in counts.items()
    ))]
    notes += [COMPOSE_ABSENT_NOTE.format(
        title=SPLIT_TITLES[name], count=given["counts"][name],
        columns="、".join(columns)
    ) for name, columns in lost.items() if columns]
    if "valid" not in counts:
        notes.append(COMPOSE_SINGLE_NOTE if counts["train"] < 2
                     else COMPOSE_HELD_RUNS_NOTE if runs
                     else COMPOSE_HELD_NOTE)
    if "test" not in counts:
        notes.append(COMPOSE_UNTESTED_NOTE.format(columns="".join(
            f"{'、'.join(columns)} もある" for columns in [lost.get("test")]
            if columns
        )))

    return notes


def kind_steps(
    problem: dict, reading: Reading, names: list[str]
) -> list[dict]:
    """
    式で番号として使う文字の列を, 種類ごとの番号に直す手順を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    steps: list[dict]
        種類の並びが同じ列ごとの手順 (文字の列を使わなければ空)
    """
    columns = {**data_columns(problem), **beside_columns(problem, names)}
    places = row_places(used_rows(reading, names), columns)
    groups: dict[tuple, list[str]] = {}
    for name in names:
        if name not in reading.kinds:
            continue
        place = places.get(name) or columns[name]
        listed = groups.setdefault(tuple(reading.kinds[name]), [])
        listed += [column for column in (
            [place] if isinstance(place, str) else place
        ) if column not in listed]
    steps = [{"op": "label_encode", "columns": listed,
              "categories": list(kinds)} for kinds, listed in groups.items()]

    return steps


def kind_conflicts(
    problem: dict, reading: Reading, names: list[str], recipe: dict
) -> list[dict]:
    """
    レシピで文字の列に付ける番号が, 式で使う番号と食い違う所を返す関数

    食い違ったまま学習しても止まらず, 別の種類の値を使った結果になる

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    conflicts: list[dict]
        直す所 (食い違いが無ければ空)
    """
    made = {
        column: step.get("categories") for step in recipe.get("steps") or []
        if isinstance(step, dict) and step.get("op") == "label_encode"
        for column in step.get("columns") or []
    }
    conflicts = []
    for step in kind_steps(problem, reading, names) if reading.kinds else ():
        kinds = step["categories"]
        for column in step["columns"]:
            if made.get(column) == kinds:
                continue
            fault = "番号の付け方が、式で使う番号と違います" if column in made \
                else "種類ごとの番号に直す手順が、レシピにありません"
            conflicts.append(finding(
                "error", "data.recipe",
                f"式で使う列「{column}」は、{fault}。「ラベルエンコード」の手順"
                f"で、「カテゴリの順」を元の並び ({kinds_text(kinds)}) に戻して"
                "ください。"
            ))

    return conflicts


def token_conflicts(
    problem: dict, reading: Reading, names: list[str], recipe: dict
) -> list[dict]:
    """
    レシピで文の列を番号の並びにする手順が, 式の文のモデルと合わない所を返す関数

    別のモデルの区切り方で番号にした文を渡しても, 止まらずに意味の無い特徴になる

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    conflicts: list[dict]
        直す所 (合っていれば空)
    """
    wanted = letter_materials(problem, reading, names)
    main = CONTENT_NAMES["text"]
    if content_kind_of(problem) == "text" and main in reading.encoded:
        wanted = {main: {"item_steps": [token_step(reading, main)]}}
    added = recipe.get("materials")
    made = {item.get("name"): item for item in (
        added if isinstance(added, list) else []
    ) if isinstance(item, dict)}
    conflicts = []
    for mark, item in wanted.items():
        found = made.get(item["name"]) if "name" in item else recipe
        column, step = reading.encoded[mark]["column"], item["item_steps"][0]
        steps = (found or {}).get("item_steps")
        last = steps[-1] if isinstance(steps, list) and steps else {}
        last = last if isinstance(last, dict) else {}
        if "name" in item and (
            found is None or found.get("column") != item["column"]
        ):
            conflicts.append(finding(
                "error", "data.recipe",
                f"式で文のモデルに渡す列 {column} が、書き出す入力データ「"
                f"{item['name']}」にありません。データの分析の「書き出す入力データ」で"
                f"、文の列「{item['column']}」を選んでください。"
            ))
        elif (last.get("op"), last.get("model")) != (
            step["op"], step["model"]
        ):
            conflicts.append(finding(
                "error", "data.recipe",
                f"文の列 {column} を番号の並びにする手順が、式の文のモデルと合い"
                "ません。「学習済みのモデルの tokenizer でトークン化」で、モデルに "
                f"{step['model']} を選んでください。"
            ))

    return conflicts


def graph_recipe(problem: dict, names: list[str], split: dict) -> dict:
    """
    グラフのデータのレシピのテンプレートを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書いた式で学ぶ, グラフのデータの問題)
    names: list[str]
        式で使うデータの名前
    split: dict
        分け方

    Returns
    ----------
    recipe: dict
        ML-EDA のグラフのレシピ (1 枚を 1 件とし, 式で使う列だけを書き出す.
        分け方が書いてあれば, そのとおりに分ける. 無ければ, 同じ網を何度も記録
        したグラフは, 網の違いで分ける. 1 枚だけなら分けない)
    """
    traits = data_traits(problem)
    recipe: dict[str, Any] = {
        "format_version": 1, "unit": "graph", "nodes": [], "edges": [],
        "graphs": []
    }
    for part, column, array in graph_arrays(traits, names):
        item = column if array == column else {"column": column,
                                               "name": array}
        if item not in recipe[part]:
            recipe[part].append(item)

    # 網が 1 つだけなら, 記録した時ごとに分ける. テスト用は, 3 つに分けられる
    # ときだけ
    owner = traits.get(OWNER, {})
    count, networks = owner.get("count", 0), owner.get("networks", 0)
    if count == 1:
        recipe["unit"] = "whole"
    else:
        shared = networks == 1
        recipe["split"] = split if split["method"] != "random" else {
            **split, "same_network": "shared" if shared else "separate",
            **({} if (count if shared else networks) > 2 else {"test": 0})
        }

    return recipe


def graph_arrays(
    traits: dict[str, dict], names: list[str]
) -> list[tuple[str, str, str]]:
    """
    式で使う名前から, グラフのデータの書き出す列を返す関数

    Parameters
    ----------
    traits: dict[str, dict]
        データを入れたときに残した記録 (data.shapes)
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    arrays: list[tuple[str, str, str]]
        レシピの鍵 (nodes, edges, graphs), 元の列, 書き出す配列の名前. つなが
        りを表す番号と数は, いつも書き出されるので除く
    """
    arrays = []
    for name in names:
        # 値のあるなしの印は, 元の列と一緒に書き出される. 学習用などの印は, 学
        # 習のコードが元の列から作る
        trait = traits.get(name, {})
        trait = traits.get(trait.get("known_of", trait.get("part_of")), trait)
        item = (f"{trait.get('per')}s", trait.get("column"),
                trait.get("array"))
        if "column" in trait and "points_to" not in trait and (
            item not in arrays
        ):
            arrays.append(item)

    return arrays


def anomaly_recipe(data: dict, notes: list) -> dict:
    """
    異常の検知のレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値 (異常の検知)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA の異常の検知の表のレシピ (task: anomaly. 正解の列と行の
        id の列は答えたときだけ. 正解の欠けた行は正常と見なす)
    """
    # 度合いに使わない列の削除と, 数の列の標準化 (欠けた値と種類の列の
    # 扱いはデータの分析の段階)
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    steps.append({"op": "standardize", "columns": "auto"})
    notes.append(MISSING_NOTE)
    split: dict[str, Any] = {"method": "random", "valid": VALID_RATIO,
                             "test": TEST_RATIO, "seed": 0}
    if data["unlabeled"]:
        split["unlabeled"] = data["unlabeled"]
    recipe: dict[str, Any] = {"format_version": 1, "task": "anomaly"}
    if data["target"]:
        recipe["target"] = data["target"]
    if data["id"]:
        recipe["id"] = data["id"]
    recipe.update(steps=steps, split=split)

    return recipe


def uplift_recipe(data: dict, notes: list) -> dict:
    """
    効果の見積もりのレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値 (効果の見積もり)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA の介入の記録の表のレシピ (task: uplift. 結果の列, 処置の列,
        結果の種類と, 行の id の列は答えたときだけ. 分割は処置で層を作る
        stratified)
    """
    # 見積もりに使わない列の削除と, 数の列の標準化 (欠けた値と種類の列の
    # 扱いはデータの分析の段階)
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    steps.append({"op": "standardize", "columns": "auto"})
    notes.append(MISSING_NOTE + "配った後に決まる列 (クーポンを使ったか"
                 "など) は「列の削除」の手順で消してください。")
    recipe: dict[str, Any] = {
        "format_version": 1, "task": "uplift", "target": data["target"],
        "treatment": data["treatment"], "outcome": data["outcome_kind"],
    }
    if data["id"]:
        recipe["id"] = data["id"]
    recipe.update(steps=steps, split={
        "method": "stratified", "valid": UPLIFT_VALID_RATIO,
        "test": UPLIFT_TEST_RATIO, "seed": 0, "unlabeled": data["unlabeled"],
    })

    return recipe


def price_recipe(data: dict, notes: list) -> dict:
    """
    価格の最適化のレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値 (価格の最適化)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA の値段を変えた記録の表のレシピ (task: price. 売れた数の列,
        値段の列と, 原価, 商品の id, 行の id の列は答えたときだけ. 分割は
        値段の段で層を作る stratified)
    """
    # 予測に使わない列の削除と, 数の列 (値段の列も) の標準化 (欠けた値と
    # 種類の列の扱いはデータの分析の段階)
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    steps.append({"op": "standardize", "columns": "auto"})
    notes.append(MISSING_NOTE + "売れた後に決まる列 (残った数など) は"
                 "「列の削除」の手順で消してください。")
    recipe: dict[str, Any] = {
        "format_version": 1, "task": "price", "target": data["target"],
        "price": data["price"],
    }
    for key in ("cost", "product", "id"):
        if data[key]:
            recipe[key] = data[key]
    recipe.update(steps=steps, split={
        "method": "stratified", "valid": UPLIFT_VALID_RATIO,
        "test": UPLIFT_TEST_RATIO, "seed": 0, "unlabeled": data["unlabeled"],
    })

    return recipe


def demand_recipe(data: dict, notes: list) -> dict:
    """
    需要の予測と発注のレシピのテンプレートを作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値 (需要の予測と発注)
    notes: list
        通知の文の並び (書き足す)

    Returns
    ----------
    recipe: dict
        ML-EDA の需要の記録の表のレシピ (task: demand. 日ごとの売れた数,
        商品の id, 日付の列と先の期間の日数. 在庫の数と行の id の列は答えた
        ときだけ. 分割は発注を決める日の順の time)
    """
    # 予測に使わない列の削除と, 過去の売れた数 (1 日前, 先の期間と同じ
    # 日数前と, その日数の平均. どれも発注を決める日の前の期間の中), 曜日
    # と, 数の列の標準化 (欠けた値と種類の列の扱いはデータの分析の段階)
    horizon = data["horizon"]
    steps: list[dict] = []
    if data["drop"]:
        steps.append({"op": "drop_columns", "columns": list(data["drop"])})
    steps += [
        {"op": "lag", "columns": [data["target"]],
         "lags": sorted({1, horizon}), "windows": [horizon],
         "by": [data["product"]], "time": data["date"], "freq": "1D"},
        {"op": "datetime_parts", "columns": [data["date"]],
         "parts": ["weekday"]},
        {"op": "standardize", "columns": "auto"},
    ]
    notes.append(MISSING_NOTE + "売れた後に決まる列 (捨てた数など) は"
                 "「列の削除」の手順で消してください。")
    recipe: dict[str, Any] = {
        "format_version": 1, "task": "demand", "target": data["target"],
        "product": data["product"], "date": data["date"],
    }
    if data["stock"]:
        recipe["stock"] = data["stock"]
    recipe["horizon"] = horizon
    if data["id"]:
        recipe["id"] = data["id"]
    recipe.update(steps=steps, split={
        "method": "time", "valid": UPLIFT_VALID_RATIO,
        "test": UPLIFT_TEST_RATIO, "unlabeled": data["unlabeled"],
    })

    return recipe


def recipe_columns(recipe: dict) -> tuple[set[str], int]:
    """
    レシピで落とす列と, 過去の値の最も小さいずらし幅を集める関数

    Parameters
    ----------
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: tuple[set[str], int]
        drop_columns の列と, lag の手順の最も小さいずらし幅 (移動平均は
        gap. 無ければ 0)
    """
    # drop_columns の列と lag の幅
    dropped: set[str] = set()
    smallest = 0
    for step in recipe.get("steps") or []:
        if step.get("op") == "drop_columns":
            dropped |= {str(name) for name in step.get("columns") or []}
        if step.get("op") == "lag":
            sizes = [int(v) for v in step.get("lags") or []]
            if step.get("windows"):
                sizes.append(int(step.get("gap", 1)))
            if sizes:
                low = min(sizes)
                smallest = low if not smallest else min(smallest, low)
    result = (dropped, smallest)

    return result


def unused_columns(problem: dict, recipe: dict) -> set[str]:
    """
    レシピで落とし, 足した入力データにも選んでいない列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    unused: set[str]
        学習に使わない列 (入力データに選んだ列は, 手順で落としても中身が学習に入る
        ので含めない. カメラのある実演では, 入力データに選んでいない列も)
    """
    unused = (recipe_columns(recipe)[0] - material_columns(recipe)
              ) | idle_columns(problem, recipe)

    return unused


def apply_recipe(problem: dict, recipe: dict) -> dict:
    """
    データの分析の段階で決めたレシピを問題の設定に反映する関数

    自動で反映するのは目的の列とタスクだけ. 列の使い方の食い違いは, 方針を
    黙って変えないように, 食い違いかユーザーが選ぶ問いとして返す

    Parameters
    ----------
    problem: dict
        問題の設定
    recipe: dict
        ML-EDA のレシピ (ファイルの組の役割では, recipe_from の export と
        同じ形の書き出しの設定)

    Returns
    ----------
    result: dict
        problem (反映した問題の設定 (バージョン 2). レシピも data.recipe に持つ.
        書き出しの設定は data.export),
        changes (変えた点の文), conflicts (確認の形の食い違い),
        choices (列ごとの選ぶ問い. 分からない列か, 分かる列を答えたのに
        決めていない列をレシピで使った場合)
    """
    # 目的の列とタスク (新しい目的の列は列の使い方から外す. バージョン 1 は先に
    # 移す). ファイルの組の役割は書き出しの設定
    updated = copy.deepcopy(upgrade_problem(problem))
    require_single(updated, "レシピの反映")
    require_column_part(updated, "レシピの反映")
    if is_items_part(updated):
        result = apply_export(updated, recipe)
        return result
    if is_composed(updated):
        result = apply_composed(updated, recipe)
        return result
    if is_generate_part(updated):
        result = apply_generate(updated, recipe)
        return result
    if is_anomaly_part(updated):
        result = apply_anomaly(updated, recipe)
        return result
    if is_uplift_part(updated):
        result = apply_uplift(updated, recipe)
        return result
    if is_price_part(updated):
        result = apply_price(updated, recipe)
        return result
    if is_demand_part(updated):
        result = apply_demand(updated, recipe)
        return result
    if is_text_target(updated):
        result = apply_text(updated, recipe)
        return result
    if is_segments_target(updated):
        result = apply_segments(updated, recipe)
        return result
    if is_audio_target(updated):
        result = apply_audio(updated, recipe)
        return result
    if is_array_target(updated):
        result = apply_array(updated, recipe)
        return result
    changes = []
    old_target = get_value(updated, f"{PART}.target.column")
    task = recipe.get("task")
    if task and task != "none" and task != get_value(updated, f"{PART}.task"):
        updated = answer(updated, f"{PART}.task", task)
        changes.append(f"タスクを {task} に反映した (後の問いを確かめて"
                       "ください)")
    target = recipe.get("target")
    if target and target != old_target:
        updated = answer(updated, f"{PART}.target.column", target)
        for key in ("information.known", "information.unknown",
                    "information.forbidden"):
            names = [n for n in active_value(updated, key) or []
                     if n != target]
            updated = answer(updated, key, names or None)
        changes.append(f"目的変数を {target} に反映した ({old_target} は"
                       "使ってよいかを決め直してください)")

    # 列の使い方と過去の値と分割の食い違い. 前の目的の列をレシピで使うなら,
    # 予測の時点で分かるかを選ぶ問い (黙って特徴にしない)
    conflicts, choices = recipe_conflicts(updated, recipe)
    if target and old_target and target != old_target and (
        old_target not in unused_columns(updated, recipe)
    ):
        choices = [item for item in choices
                   if item["column"] != old_target]
        choices.append({
            "column": old_target, "options": ["drop", "known"],
            "message": f"{old_target} は前の目的変数で、レシピで使っています。"
                       "予測したい値そのものはふつう予測の時点では分かり"
                       "ません (過去の値は過去の値の手順で使えます)。レシピ"
                       "で削除しますか、予測の時点で分かる列にしますか",
        })
    set_value(updated, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": updated, "changes": changes,
              "conflicts": conflicts, "choices": choices}

    return result


def apply_generate(problem: dict, recipe: dict) -> dict:
    """
    画像か表の生成の役割のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 画像か表の生成の役割. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (他の答えは変えず, 選ぶ問いは無い)
    """
    # 画像の生成は, クラスの目的の値を条件にできる. 値の目的の値は条件に
    # せず, 条件の無い生成で学ぶ (条件を落とした 0 のベクトルと値の 0 を
    # 区別できないため). 表の生成は条件の無い生成なので目的の列を使わない.
    # 検証用の分割が無いと骨組みの学習が止まる
    conflicts = column_conflicts(problem, recipe)
    image = active_value(problem, f"{PART}.target.kind") == "image"
    task = recipe.get("task")
    if image and task == "regression":
        conflicts.append(finding(
            "warning", "data.recipe",
            "値の目的変数 (task: regression) は条件にせず、条件の無い生成で"
            "学びます。条件を落とした行と値が 0 の行を区別できないためです。"
            "クラスを指定して作るなら、task: classification にしてください。"
        ))
    elif image and task not in (None, "none", *CONDITION_TASKS):
        conflicts.append(finding(
            "error", "data.recipe",
            "画像の生成で条件にできるのは、クラスの目的変数 (task: "
            "classification) だけです。条件の無い生成なら task: none に"
            "してください。"
        ))
    elif not image and (recipe.get("target")
                        or task not in (None, "none")):
        conflicts.append(finding(
            "error", "data.recipe",
            "表の生成は条件の無い生成なので、レシピに目的変数とタスクを書か"
            "ないでください (task: none)。"
        ))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method", "random") == "none" or split.get("valid", 1) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。テンプレートの学習は最も良いモデルを選べず"
            "止まるので、検証用の割合を 0 より大きくしてください"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def apply_composed(problem: dict, recipe: dict) -> dict:
    """
    書いた式で学ぶ問題のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (書いた式で学ぶ問題. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (答えは変えず, 選ぶ問いは無い)
    """
    # 式で使う列の削除と, 正解の配列の列
    reading = read_composed(problem)
    names = used_data(problem, reading)
    conflicts = []
    if content_kind_of(problem) == "graph":
        conflicts += graph_conflicts(problem, names, recipe)
    elif content_kind_of(problem) is None:
        columns, (dropped, _) = data_columns(problem), recipe_columns(recipe)
        near = used_rows(reading, names)
        lost = [columns[name] for name in names
                if name not in (*near, *reading.encoded)
                and columns[name] in dropped]
        absent = lost_rows(near, columns, recipe)
        if absent:
            conflicts.append(finding(
                "error", "data.recipe", LOST_ROWS_NOTE.format(
                    names="、".join(absent)
                )
            ))
        if lost:
            conflicts.append(finding(
                "error", "data.recipe",
                f"レシピが、式で使う列 {'、'.join(lost)} を削除しています。削除"
                "する手順から外してください。"
            ))
    elif recipe.get("target") != ARRAY_TARGET and any(
        is_target_array(problem, name) for name in names
    ):
        conflicts.append(finding("error", "data.recipe", COMPOSE_TARGET_NOTE))
    if content_kind_of(problem) in CONTENT_NAMES:
        near, place = used_rows(reading, names), place_column(problem)
        absent = lost_rows({
            name: {**item, "data": place} for name, item in near.items()
        }, {place: place}, recipe)
        if absent:
            conflicts.append(finding(
                "error", "data.recipe", LOST_ROWS_NOTE.format(
                    names="、".join(absent)
                )
            ))
        names = source_names(near, names)
    conflicts += kind_conflicts(problem, reading, names, recipe)
    conflicts += token_conflicts(problem, reading, names, recipe)

    # 画像や音声と組にした配列 (学習のコードは, この名前で受け取る)
    added = recipe.get("materials")
    given = {str(item.get("name")) for item in added
             if isinstance(item, dict)} if isinstance(added, list) else set()
    traits = data_traits(problem)
    conflicts += [
        finding(
            "error", "data.recipe",
            f"式で使う {name} が、書き出す入力データにありません。データの分析の「書き"
            f"出す入力データ」で、「{part}」を選んでください。"
        ) for name, part in paired_names(problem, names).items()
        if part not in given
    ]

    # 画像や音声と一緒に置いた表の列
    listed = material_columns(recipe)
    conflicts += [
        finding(
            "error", "data.recipe",
            f"式で使う {name} が、書き出す入力データにありません。データの分析の「書き"
            f"出す入力データ」で、表の列「{column}」を選んでください。"
        ) for name, columns in beside_columns(problem, names).items()
        for column in columns if column not in listed
    ]

    # 検証用の分割 (全ての行を使う課題では, 分けても合わせて使うので求めない)
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    parted = split.get("method", "random") != "none"
    if not takes_all_rows(problem, reading):
        if not parted or split.get("valid", 1) == 0:
            conflicts.append(finding("error", "data.recipe",
                                     COMPOSE_VALID_NOTE))
    elif parted and reading.networks and reading.law is None and (
        content_kind_of(problem) != "graph"
    ):
        conflicts.append(finding("error", "data.recipe",
                                 COMPOSE_JOINED_SPLIT))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def graph_conflicts(
    problem: dict, names: list[str], recipe: dict
) -> list[dict]:
    """
    グラフのデータのレシピの, 式で使う列の抜けと, 分け方の食い違いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: list[str]
        式で使うデータの名前
    recipe: dict
        ML-EDA のグラフのレシピ

    Returns
    ----------
    conflicts: list[dict]
        食い違い (確認の形. どれも error)
    """
    # 書き出す列を選んでいないレシピは, 使える列を全て書き出す
    lost = []
    for part, column, array in graph_arrays(data_traits(problem), names):
        chosen = recipe.get(part)
        given = [(column, plain_name(column))] if chosen is None else [
            (item.get("column"), item.get("name") or plain_name(
                str(item.get("column"))
            )) if isinstance(item, dict) else (item, plain_name(str(item)))
            for item in chosen
        ]
        if (column, array) not in given:
            label = f"「{column}」" + (
                "" if array == column else f" (名前は {array})"
            )
            lost.append(f"{GRAPH_PARTS[part]}の列{label}")
    conflicts = [] if not lost else [finding(
        "error", "data.recipe",
        f"式で使う{'、'.join(dict.fromkeys(lost))}が、書き出す列にありません。"
        "データの分析で足してください。"
    )]
    method = (recipe.get("split") or {}).get("method", "none")
    if is_single_graph(problem):
        conflicts += [] if recipe.get("unit") == "whole" else [
            finding("error", "data.recipe", COMPOSE_ONE_NOTE)
        ]
    elif takes_all_rows(problem, read_composed(problem)) and method != "none":
        conflicts.append(finding("error", "data.recipe",
                                 COMPOSE_GRAPHS_NOTE))

    return conflicts


def column_conflicts(problem: dict, recipe: dict) -> list[dict]:
    """
    レシピが目的変数を削除するか, 使ってはいけない列を使う食い違いを返す
    関数 (列の予測の recipe_conflicts のうち, 列の使い方によらない 2 つ)

    Parameters
    ----------
    problem: dict
        問題の設定
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    conflicts: list[dict]
        食い違い (確認の形. どちらも error)
    """
    # 列の予測と同じ文
    places = (f"{PART}.target.column", "information.forbidden")
    conflicts = [item for item in recipe_conflicts(problem, recipe)[0]
                 if item["id"] in places]

    return conflicts


def apply_text(problem: dict, recipe: dict) -> dict:
    """
    正解が文の問題のレシピを問題の設定に反映する関数

    正解の文の列は, 問題が目的変数を問うとき (音声, 文, 画像から文を出す
    組) だけ答えに反映する. 他はレシピの target に持つだけ

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 正解が文の問題. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (選ぶ問いは無い)
    """
    # 目的変数を問うなら答えに反映し, 列の使い方から外す
    changes = []
    conflicts = []
    key = f"{PART}.target.column"
    target = recipe.get("target")
    old_target = get_value(problem, key)
    asked = any(item["id"] == key and item["applies"]
                for item in questions(problem))
    if asked and target and target != old_target:
        problem = answer(problem, key, target)
        for name in ("information.known", "information.unknown",
                     "information.forbidden"):
            names = [n for n in active_value(problem, name) or []
                     if n != target]
            problem = answer(problem, name, names or None)
        changes.append(f"正解の文の列 (目的変数) を {target} に反映した")

    # 正解の文の列 (削除する手順と使ってはいけない列は列の予測と同じ),
    # タスク, 正解の文の手順, 検証用の分割
    conflicts += column_conflicts(problem, recipe)
    roles = role_columns(problem)
    if not target:
        conflicts.append(finding("error", "data.recipe", TEXT_TARGET_NOTE))
    elif target in roles:
        conflicts.append(finding(
            "error", key if asked else "data.recipe",
            f"{target} はデータの読み込みが付けた列 (ファイルの場所など、"
            "入力の中身を指す列) です。正解の文の列を目的変数に選んで"
            "ください。"
        ))
    if recipe.get("task") not in (None, "none"):
        conflicts.append(finding(
            "error", "data.recipe",
            "正解が文の問題では、タスクを決めません (task: none にして"
            "ください)。"
        ))
    steps = recipe.get("target_steps")
    if not isinstance(steps, list) or not any(
        isinstance(step, dict) and step.get("op") == "pretrained_tokenizer"
        for step in steps
    ):
        conflicts.append(finding("warning", "data.recipe", TEXT_STEP_NOTE))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method", "random") == "none" or split.get("valid", 1) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。学習で最も良いモデルを選べないので、"
            "検証用の割合を 0 より大きくしてください。"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": changes,
              "conflicts": conflicts, "choices": []}

    return result


def apply_segments(problem: dict, recipe: dict) -> dict:
    """
    正解が時間の区間の問題のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 正解が時間の区間の問題. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (選ぶ問いは無い)
    """
    # 目的変数を問うなら答えに反映し, 列の使い方から外す
    changes = []
    conflicts = []
    key = f"{PART}.target.column"
    target = recipe.get("target")
    old_target = get_value(problem, key)
    asked = any(item["id"] == key and item["applies"]
                for item in questions(problem))
    if asked and target and target != old_target:
        problem = answer(problem, key, target)
        for name in ("information.known", "information.unknown",
                     "information.forbidden"):
            names = [n for n in active_value(problem, name) or []
                     if n != target]
            problem = answer(problem, name, names or None)
        changes.append(f"区間の列 (目的変数) を {target} に反映した")

    # 区間の列 (削除する手順と使ってはいけない列は列の予測と同じ), タスク,
    # 区間を刻みにする手順, 検証用の分割
    conflicts += column_conflicts(problem, recipe)
    if not target:
        conflicts.append(finding("error", "data.recipe",
                                 SEGMENTS_TARGET_NOTE))
    elif target in role_columns(problem):
        conflicts.append(finding(
            "error", key if asked else "data.recipe",
            f"{target} はデータの読み込みが付けた列 (ファイルの場所など、"
            "入力の中身を指す列) です。区間の列を目的変数に選んでください。"
        ))
    if recipe.get("task") not in (None, "none"):
        conflicts.append(finding(
            "error", "data.recipe",
            "正解が時間の区間の問題では、タスクを決めません (task: none に"
            "してください)。"
        ))
    steps = recipe.get("target_steps")
    if not isinstance(steps, list) or not any(
        isinstance(step, dict) and step.get("op") == "segment_frames"
        for step in steps
    ):
        conflicts.append(finding("warning", "data.recipe",
                                 SEGMENTS_STEP_NOTE))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method", "random") == "none" or split.get("valid", 1) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。学習で最も良いモデルを選べないので、"
            "検証用の割合を 0 より大きくしてください。"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": changes,
              "conflicts": conflicts, "choices": []}

    return result


def apply_audio(problem: dict, recipe: dict) -> dict:
    """
    正解が音声の問題 (雑音の除去) のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 正解が音声の問題. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (選ぶ問いは無い)
    """
    # 目的変数を問うなら答えに反映し, 列の使い方から外す
    changes = []
    conflicts = []
    key = f"{PART}.target.column"
    target = recipe.get("target")
    old_target = get_value(problem, key)
    asked = any(item["id"] == key and item["applies"]
                for item in questions(problem))
    if asked and target and target != old_target:
        problem = answer(problem, key, target)
        for name in ("information.known", "information.unknown",
                     "information.forbidden"):
            names = [n for n in active_value(problem, name) or []
                     if n != target]
            problem = answer(problem, name, names or None)
        changes.append(f"正解の音声の列 (目的変数) を {target} に反映した")

    # 正解の音声の列 (削除する手順と使ってはいけない列は列の予測と同じ),
    # タスク, 正解の音声をそろえる手順, 検証用の分割
    conflicts += column_conflicts(problem, recipe)
    if not target:
        conflicts.append(finding("error", "data.recipe", AUDIO_TARGET_NOTE))
    elif target in role_columns(problem):
        conflicts.append(finding(
            "error", key if asked else "data.recipe",
            f"{target} はデータの読み込みが付けた列 (ファイルの場所など、"
            "入力の中身を指す列) です。正解の音声の場所を書いた列を目的"
            "変数に選んでください。"
        ))
    if recipe.get("task") not in (None, "none"):
        conflicts.append(finding(
            "error", "data.recipe",
            "正解が音声の問題では、タスクを決めません (task: none に"
            "してください)。"
        ))
    steps = recipe.get("target_steps")
    if not isinstance(steps, list) or not any(
        isinstance(step, dict) and step.get("op") == "align_audio"
        for step in steps
    ):
        conflicts.append(finding("warning", "data.recipe", AUDIO_STEP_NOTE))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method", "random") == "none" or split.get("valid", 1) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。学習で最も良いモデルを選べないので、"
            "検証用の割合を 0 より大きくしてください。"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": changes,
              "conflicts": conflicts, "choices": []}

    return result


def apply_array(problem: dict, recipe: dict) -> dict:
    """
    正解が数値の配列の問題のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3. 正解が数値の配列の問題. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (答えは変えず, 選ぶ問いは無い)
    """
    # 正解の配列の列 (読み込みが付ける 1 つだけ. 削除する手順は列の予測と
    # 同じ文), タスク
    conflicts = column_conflicts(problem, recipe)
    if recipe.get("target") != ARRAY_TARGET:
        conflicts.append(finding(
            "error", "data.recipe",
            f"目的変数を、正解の配列の列 {ARRAY_TARGET} にしてください (今は "
            f"{recipe.get('target')})。"
        ))
    if recipe.get("task") != "regression":
        conflicts.append(finding(
            "error", "data.recipe",
            "正解が数値の配列の問題では、タスクを regression にしてください "
            f"(今は {recipe.get('task')})。"
        ))

    # 正解の配列をそろえる手順と, 検証用の分割
    steps = recipe.get("target_steps")
    if not isinstance(steps, list) or not any(
        isinstance(step, dict) and step.get("op") == "align_array"
        for step in steps
    ):
        conflicts.append(finding("warning", "data.recipe", ARRAY_STEP_NOTE))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method", "random") == "none" or split.get("valid", 1) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。学習で最も良いモデルを選べないので、"
            "検証用の割合を 0 より大きくしてください。"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def apply_anomaly(problem: dict, recipe: dict) -> dict:
    """
    異常の検知のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 異常の検知. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (他の答えは変えず, 選ぶ問いは無い)
    """
    # タスク, 正解の列と行の id の列は答えのまま (推論と人の確認の記録が
    # 同じ列で行を指すため). 分割は ML-EDA の異常の検知の random だけ
    conflicts = []
    if recipe.get("task") != "anomaly":
        conflicts.append(finding(
            "error", "data.recipe",
            "異常の検知のレシピのタスクは anomaly にしてください (今は "
            f"{recipe.get('task')})"
        ))
    for key, name, title in (
        ("target", f"{PART}.anomaly.label", "異常の正解の列"),
        ("id", f"{PART}.anomaly.id", "行の id の列"),
    ):
        answered = active_value(problem, name)
        if recipe.get(key) != answered:
            conflicts.append(finding(
                "error", "data.recipe",
                f"レシピの {key} ({recipe.get(key)}) が答えた{title} ("
                f"{answered}) と違います。問題の答えに合わせるか、答え"
                "を直してください"
            ))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method") != "random":
        conflicts.append(finding(
            "error", "data.recipe",
            "異常の検知の分割は random にしてください (学習用を正常の行だけに"
            "するため)"
        ))
    if split.get("valid", SPLIT_DEFAULTS["valid"]) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。オートエンコーダーのテンプレートは最も良いモデル"
            "を選べず止まるので、検証用の割合を 0 より大きくしてください"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def apply_uplift(problem: dict, recipe: dict) -> dict:
    """
    効果の見積もりのレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 効果の見積もり. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (他の答えは変えず, 選ぶ問いは無い)
    """
    # タスク, 結果, 処置, 結果の種類と行の id の列は答えのまま (推論の段階
    # の行ごとの効果の表と配る判断が同じ列で行を指すため). 分割は ML-EDA の
    # 効果の見積もりの stratified だけ
    conflicts = []
    if recipe.get("task") != "uplift":
        conflicts.append(finding(
            "error", "data.recipe",
            "効果の見積もりのレシピのタスクは uplift にしてください (今は "
            f"{recipe.get('task')})"
        ))
    for key, name, title in (
        ("target", f"{PART}.uplift.outcome", "結果の列"),
        ("treatment", f"{PART}.uplift.treatment", "処置の列"),
        ("outcome", f"{PART}.uplift.outcome_kind", "結果の種類"),
        ("id", f"{PART}.uplift.id", "行の id の列"),
    ):
        answered = active_value(problem, name)
        if recipe.get(key) != answered:
            conflicts.append(finding(
                "error", "data.recipe",
                f"レシピの {key} ({recipe.get(key)}) が答えた{title} ("
                f"{answered}) と違います。問題の答えに合わせるか、答え"
                "を直してください"
            ))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method") != "stratified":
        conflicts.append(finding(
            "error", "data.recipe",
            "効果の見積もりの分割は stratified にしてください (全ての分割に"
            "処置群と対照群を置くため)"
        ))
    if split.get("valid", SPLIT_DEFAULTS["valid"]) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。テンプレートは最も良いモデルを選べず止まる"
            "ので、検証用の割合を 0 より大きくしてください"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def apply_price(problem: dict, recipe: dict) -> dict:
    """
    価格の最適化のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 価格の最適化. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (他の答えは変えず, 選ぶ問いは無い)
    """
    # タスクと, 売れた数, 値段, 原価, 商品の id, 行の id の列は答えのまま
    # (推論の段階が同じ列で値段を変えて利益を数えるため). 分割は ML-EDA の
    # 価格の最適化の stratified だけ
    conflicts = []
    if recipe.get("task") != "price":
        conflicts.append(finding(
            "error", "data.recipe",
            "価格の最適化のレシピのタスクは price にしてください (今は "
            f"{recipe.get('task')})"
        ))
    for key, name, title in (
        ("target", f"{PART}.price.units", "販売数の列"),
        ("price", f"{PART}.price.price", "値段の列"),
        ("cost", f"{PART}.price.cost", "原価の列"),
        ("product", f"{PART}.price.product", "商品の id の列"),
        ("id", f"{PART}.price.id", "行の id の列"),
    ):
        answered = active_value(problem, name)
        if recipe.get(key) != answered:
            conflicts.append(finding(
                "error", "data.recipe",
                f"レシピの {key} ({recipe.get(key)}) が答えた{title} ("
                f"{answered}) と違います。問題の答えに合わせるか、答え"
                "を直してください"
            ))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method") != "stratified":
        conflicts.append(finding(
            "error", "data.recipe",
            "価格の最適化の分割は stratified にしてください (値段の高い"
            "行と低い行を全ての分割に置くため)"
        ))
    if split.get("valid", SPLIT_DEFAULTS["valid"]) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。テンプレートは最も良いモデルを選べず止まる"
            "ので、検証用の割合を 0 より大きくしてください"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def apply_demand(problem: dict, recipe: dict) -> dict:
    """
    需要の予測と発注のレシピを問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注. 写したもの)
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: dict
        apply_recipe と同じ形 (他の答えは変えず, 選ぶ問いは無い)
    """
    # タスクと, 売れた数, 商品の id, 日付, 在庫の数, 行の id の列と先の
    # 期間の日数は答えのまま (推論の段階が同じ列と期間で発注の数を決める
    # ため). 分割は ML-EDA の需要の予測の time だけ
    conflicts = []
    if recipe.get("task") != "demand":
        conflicts.append(finding(
            "error", "data.recipe",
            "需要の予測と発注のレシピのタスクは demand にしてください (今"
            f"は {recipe.get('task')})"
        ))
    for key, name, title in (
        ("target", f"{PART}.demand.units", "日ごとの販売数の列"),
        ("product", f"{PART}.demand.product", "商品の id の列"),
        ("date", f"{PART}.demand.date", "日付の列"),
        ("stock", f"{PART}.demand.stock", "在庫の数の列"),
        ("id", f"{PART}.demand.id", "行の id の列"),
    ):
        answered = active_value(problem, name)
        if recipe.get(key) != answered:
            conflicts.append(finding(
                "error", "data.recipe",
                f"レシピの {key} ({recipe.get(key)}) が答えた{title} ("
                f"{answered}) と違います。問題の答えに合わせるか、答え"
                "を直してください"
            ))
    answered = active_value(problem, f"{PART}.demand.horizon")
    answered = DEMAND_HORIZON if answered is None else answered
    if recipe.get("horizon", DEMAND_HORIZON) != answered:
        conflicts.append(finding(
            "error", "data.recipe",
            f"レシピの horizon ({recipe.get('horizon', DEMAND_HORIZON)}) が"
            f"答えた予測期間の日数 ({answered}) と違います。問題の答え"
            "に合わせるか、答えを直してください"
        ))
    split = recipe.get("split")
    split = split if isinstance(split, dict) else {}
    if split.get("method") != "time":
        conflicts.append(finding(
            "error", "data.recipe",
            "需要の予測と発注の分割は time にしてください (過去の発注を"
            "決める日で学び、先の日で測るため)"
        ))
    if split.get("valid", SPLIT_DEFAULTS["valid"]) == 0:
        conflicts.append(finding(
            "warning", "data.recipe",
            "検証用の分割がありません。テンプレートは最も良いモデルを選べず止まる"
            "ので、検証用の割合を 0 より大きくしてください"
        ))
    set_value(problem, "data.recipe", copy.deepcopy(recipe))
    result = {"problem": problem, "changes": [], "conflicts": conflicts,
              "choices": []}

    return result


def apply_export(problem: dict, export: dict) -> dict:
    """
    ファイルの組の書き出しの設定を問題の設定に反映する関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 写した後のもの. ファイルの組の役割)
    export: dict
        書き出しの設定

    Returns
    ----------
    result: dict
        problem (data.export に設定を持つ問題の設定), changes, conflicts,
        choices (いつも空)

    Raises
    ----------
    ValueError
        設定の形のエラー
    """
    # 形を確かめ, 書き出しと分割の食い違いを集めて持つ
    settings = checked_export(export)
    conflicts = export_conflicts(problem, settings)
    set_value(problem, "data.export", settings)
    steps = settings["options"].get("item_steps") or {}
    named = (f"。1 件ごとの前処理は {'、'.join(steps)}" if steps else "")
    result = {
        "problem": problem,
        "changes": [f"ファイルの組の書き出しの設定 ({settings['function']}"
                    f"{named}) を反映した"],
        "conflicts": conflicts, "choices": [],
    }

    return result


def checked_export(export: Any) -> dict:
    """
    書き出しの設定の形を確かめ, 決まった形にする関数

    Parameters
    ----------
    export: Any
        書き出しの設定

    Returns
    ----------
    settings: dict
        全ての鍵を持つ設定 (無い鍵は空)

    Raises
    ----------
    ValueError
        辞書でない, 知らない鍵か書き出し, 辞書でない分割, グループ,
        正解の出どころ, 他の引数, 文字でないディレクトリ, 中身の手順の形の
        エラーの場合
    """
    # 鍵と書き出し
    if not isinstance(export, dict):
        raise ValueError("書き出しの設定は辞書にしてください。")
    unknown = sorted(str(key) for key in export if key not in EXPORT_KEYS)
    if unknown:
        raise ValueError(f"書き出しの設定の {'、'.join(unknown)} は知らない"
                         "キーです。")
    function = export.get("function")
    if function not in EXPORT_OPTIONS:
        raise ValueError("書き出しの設定の function は "
                         f"{'、'.join(EXPORT_OPTIONS)} のどれかにしてください。")

    # ディレクトリ, 分割, グループ, 正解の出どころ, 他の引数
    for key in ("inputs", "targets"):
        if export.get(key) is not None and not isinstance(export[key], str):
            raise ValueError(f"書き出しの設定の {key} は文字にしてください。")
    for key in ("split", "groups", "origin", "options"):
        if export.get(key) is not None and not isinstance(export[key], dict):
            raise ValueError(f"書き出しの設定の {key} は辞書にしてください。")
    options = dict(export.get("options") or {})
    extra = sorted(str(key) for key in options
                   if key not in EXPORT_OPTIONS[function])
    if extra:
        raise ValueError(f"{function} の引数に {'、'.join(extra)} はあり"
                         "ません。")
    steps = checked_steps(function, options.pop("item_steps", None))
    if steps:
        options["item_steps"] = steps
    settings = {
        "function": function,
        "inputs": export.get("inputs") or None,
        "targets": export.get("targets") or None,
        "split": copy.deepcopy(dict(export.get("split") or {})),
        "groups": {str(key): str(value) for key, value in
                   (export.get("groups") or {}).items()} or None,
        "origin": copy.deepcopy(dict(export.get("origin") or {})),
        "options": copy.deepcopy(options),
    }

    return settings


def checked_steps(function: str, item_steps: Any) -> Optional[dict]:
    """
    書き出しの設定の中身の手順の形を確かめ, コピーを返す関数

    手順の名前と引数は ML-EDA が書き出すときに確かめる

    Parameters
    ----------
    function: str
        書き出しの関数の名前
    item_steps: Any
        項目の名前から手順の並び

    Returns
    ----------
    steps: Optional[dict]
        手順の並びが空でない項目だけのコピー (無ければ None)

    Raises
    ----------
    ValueError
        辞書でない, 書き出しに無い項目の名前, 並びでない手順, 辞書でない
        手順, op が文字でない手順の場合
    """
    # 無い場合と空の辞書は無いもの
    if item_steps is None:
        steps: Optional[dict] = None
        return steps
    if not isinstance(item_steps, dict):
        raise ValueError("1 件ごとの前処理 (item_steps) は項目の名前から手順の"
                         "並びの辞書にしてください。")
    names = STEP_ENTRIES[function]
    unknown = sorted(str(key) for key in item_steps if key not in names)
    if unknown:
        raise ValueError(f"{function} の1 件ごとの前処理を渡せる項目は "
                         f"{'、'.join(names)} です ({'、'.join(unknown)} "
                         "には渡せません)。")

    # 項目ごとの並びと, 手順ごとの op
    steps = {}
    for name, value in item_steps.items():
        if not isinstance(value, list):
            raise ValueError(f"1 件ごとの前処理の {name} は手順の並びにしてくだ"
                             "さい。")
        for step in value:
            if not isinstance(step, dict) or not isinstance(
                step.get("op"), str
            ):
                raise ValueError(f"1 件ごとの前処理の {name} の手順は文字の op "
                                 "がある辞書にしてください。")
        if value:
            steps[name] = copy.deepcopy(value)
    steps = steps or None

    return steps


def is_ratio(value: Any) -> bool:
    """
    分割の割合として書ける値かを返す関数

    Parameters
    ----------
    value: Any
        割合

    Returns
    ----------
    ratio: bool
        0 以上 1 未満の数か (真偽値は除く. 大きな整数も float にせずに
        比べる)
    """
    # nan と無限大は範囲の比べで外れる
    ratio = (isinstance(value, (int, float)) and not isinstance(value, bool)
             and 0 <= value < 1)

    return ratio


def export_conflicts(problem: dict, settings: dict) -> list[dict]:
    """
    書き出しの設定と問題の設定の食い違いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (ファイルの組の役割)
    settings: dict
        書き出しの設定 (決まった形)

    Returns
    ----------
    conflicts: list[dict]
        確認の形の食い違い
    """
    # 書き出しと正解の種類
    kind = active_value(problem, f"{PART}.target.kind")
    function = EXPORTS[kind][0]
    conflicts = []
    if settings["function"] != function:
        conflicts.append(finding(
            "error", f"{PART}.target.kind",
            f"書き出しが {settings['function']} ですが、正解の種類 {kind} "
            f"は {function} で書き出します"
        ))

    # 分割のしかたと割合の形 (書き出しの時点で初めてエラーにならないように).
    # 割合は ML-EDA と同じく, 書いていなければ既定 (検証用 0.2, テスト用 0)
    # で見る. 分けない (none) なら ML-EDA は割合を使わないので見ない
    split = settings["split"]
    method = split.get("method")
    if method is not None and method not in SPLIT_METHODS:
        conflicts.append(finding(
            "error", "data.export",
            f"分割のしかた {method} は {'、'.join(SPLIT_METHODS)} のどれかに"
            "してください"
        ))
    ratios = {key: split.get(key, default)
              for key, default in SPLIT_DEFAULTS.items()}
    wrong = [key for key, value in ratios.items()
             if method != "none" and not is_ratio(value)]
    conflicts += [finding(
        "error", "data.export",
        f"分割の {key} の割合は 0 以上 1 未満の数にしてください (今は "
        f"{ratios[key]!r})"
    ) for key in wrong]
    if method != "none" and not wrong and sum(ratios.values()) >= 1:
        conflicts.append(finding(
            "error", "data.export",
            "検証用とテスト用の割合の和は 1 未満にしてください (今は "
            f"{ratios['valid']} と {ratios['test']}。書いていない割合は "
            "ML-EDA の既定の検証用 0.2、テスト用 0。学習用が残らないため)"
        ))

    # 検証用の分割と, グループごとの分割のグループ (ML-EDA の既定の割合は
    # 検証用 2 割)
    method = export_split(settings)
    if method == "none" or split.get("valid", 1) == 0:
        conflicts.append(finding(
            "warning", "data.export",
            "検証用の分割がありません。テンプレートの学習は検証用の分割が無いと"
            "止まります。検証用の割合を 0 より大きくしてください"
        ))
    if method == "group" and not settings["groups"]:
        conflicts.append(finding(
            "error", "data.export",
            "グループごとに分けるのに、グループがありません"
        ))

    return conflicts


def recipe_conflicts(problem: dict, recipe: dict) -> tuple[list, list]:
    """
    レシピと問題の設定の, 列の使い方, 過去の値, 分割の食い違いを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    recipe: dict
        ML-EDA のレシピ

    Returns
    ----------
    result: tuple[list, list]
        食い違い (確認の形) と, 選ぶ問い (列, 選択肢, 文)
    """
    # 目的の列を落とす手順と, 使ってはいけない列を使う (書き換えずにエラー)
    dropped, smallest = recipe_columns(recipe)
    unused = unused_columns(problem, recipe)
    conflicts = []
    target = recipe.get("target")
    if target and target in dropped:
        conflicts.append(finding(
            "error", f"{PART}.target.column",
            f"レシピが目的変数 {target} を削除しています。削除する手順から"
            "外してください"
        ))
    forbidden = [n for n in active_value(problem, "information.forbidden")
                 or [] if n not in unused]
    chosen = [n for n in forbidden if n in material_columns(recipe)]
    if forbidden:
        conflicts.append(finding(
            "error", "information.forbidden",
            f"レシピが使ってはいけない列 {'、'.join(forbidden)} を使って"
            "います。レシピで削除するか、問題で使ってよいと決め直して"
            "ください"
            + (f"。{'、'.join(chosen)} は足した入力データにも選んでいるので、削除"
               "するときは入力データからも外してください" if chosen else "")
        ))

    # 分からない列を使う (分かる列に移すか, レシピで落とすかを選ぶ)
    choices = [
        {"column": name, "options": ["known", "drop"],
         "message": f"{name} は予測の時点で分からない列ですが、レシピで使って"
                    "います。分かる列に移しますか、レシピで削除しますか"}
        for name in active_value(problem, "information.unknown") or []
        if name not in unused
    ]

    # 分かる列を答えたのに決めていない列を使う (下書きは落とすので, 使う
    # なら分かる列に移す). 相手をまとめる列は, 相手ごとに分けるなら削除を先に
    # 勧め, 時刻の順で分けるなら, 手がかりになるので尋ねない
    split = recipe.get("split") or {}
    method = split.get("method")
    written = (split.get("column") or None) if method != "given" else None
    group = active_value(problem, f"{PART}.group_column")
    grouping = (group, written) if method in GROUP_SPLITS else ()
    if active_value(problem, "information.known"):
        choices += [
            {"column": name, "options": ["drop", "known"],
             "message": f"{name} は分割に使う列ですが、レシピで学習にも使って"
                        f"います。{GROUP_LEARNED}レシピで削除しますか (削除"
                        "しても分割には使えます)、分かる列に移しますか"}
            if name in grouping else
            {"column": name, "options": ["known", "drop"],
             "message": f"{name} は予測の時点で使ってよいか決めていない列"
                        "ですが、レシピで使っています。分かる列に移しますか、"
                        "レシピで削除しますか"}
            for name in undecided_columns(problem)
            if name not in unused and (name in grouping or name != group)
        ]

    # 元にする公開のモデルの部品に渡せない 1 件ごとの前処理
    fault = recipe_fault(problem, recipe)
    if fault:
        conflicts.append(finding("warning", f"{PART}.method", fault))

    # 決める時点で分からない期の値と, 時系列の分割
    min_lag = active_value(problem, f"{PART}.available_lag")
    if min_lag and smallest and smallest < min_lag:
        conflicts.append(finding(
            "warning", f"{PART}.available_lag",
            f"レシピの過去の値が {smallest} 期前から始まっていますが、決める"
            f"時点で分かるのは {min_lag} 期前からです (漏れになります)"
        ))
    # 列に書いた分け方の列は, 相手をまとめる列ではない. 計算ごとのフォルダの名前
    # でまとめる下書きは, 答えが無くても入れてある
    gathered = None if method == "given" else written
    if group != gathered and (group or gathered != alike_column(problem)):
        conflicts.append(finding(
            "warning", f"{PART}.group_column",
            f"相手をまとめる列が問題では {group or 'なし'}、レシピの"
            f"分割では {gathered or 'なし'} です (どちらかに合わせてください)"
        ))
    if active_value(problem, f"{PART}.split_time_column") and method and (
        method not in TIME_SPLITS
    ):
        conflicts.append(finding(
            "warning", f"{PART}.split_time_column",
            f"時刻の順で分けて確かめると決めたのに、分割が {method} です"
        ))
    task = active_value(problem, f"{PART}.task")
    if task == "forecasting" and method and method not in TIME_SPLITS:
        conflicts.append(finding(
            "warning", f"{PART}.task",
            f"時系列の予測なのに、分割が {method} です (後の期間で確かめる"
            f"には{SPLIT_NAMES['time']}か、{SPLIT_NAMES['group_time']})"
        ))

    # グループと時刻の組は, 相手が現れた順を守るが, 長く続く相手の後半の
    # 行は後から現れた相手の行より後の時刻になりうる (ML-EDA の決まり)
    timed = task == "forecasting" or active_value(
        problem, f"{PART}.split_time_column"
    )
    if timed and method == "group_time":
        conflicts.append(finding(
            "info", f"{PART}.task" if task == "forecasting"
            else f"{PART}.split_time_column",
            f"分割が{SPLIT_NAMES['group_time']} (group_time) です。後から"
            "現れた相手を"
            "検証用とテスト用にしますが、相手の中の行の時刻は分割をまたいで"
            "重なりえます (長く続く相手の後半の行が検証用の相手の行より"
            "後の時刻になることがあります)"
        ))

    # グループでまとめる分割の列と, 層化に要る分類 (ML-EDA が書き出しで
    # エラーにするものを, 反映の時点で)
    if method in GROUP_SPLITS and not written:
        conflicts.append(finding(
            "error", f"{PART}.group_column",
            f"分割が {method} なのに、相手をまとめる列 (split.column) が"
            "ありません"
        ))
    if method == "stratified_group" and task in ("regression",
                                                 "forecasting"):
        conflicts.append(finding(
            "error", f"{PART}.task",
            f"{SPLIT_NAMES['stratified_group']} (stratified_group) は分類"
            "だけです。回帰と時系列の予測では、"
            f"{SPLIT_NAMES['group']} (group) か"
            f"{SPLIT_NAMES['group_time']} (group_time) にしてください"
        ))
    result = (conflicts, choices)

    return result


def resolve_choice(problem: dict, column: str, option: str) -> dict:
    """
    反映の選ぶ問い (分からない列をレシピで使った) に答える関数

    Parameters
    ----------
    problem: dict
        問題の設定 (data.recipe を持つ)
    column: str
        列
    option: str
        known (分かる列に移す) か drop (レシピで落とす. 足した入力データからも
        外す)

    Returns
    ----------
    updated: dict
        答えた後の問題の設定
    """
    # 段に分けた問題は段を選んでから
    require_single(problem, "反映の選ぶ問い")

    # 分かる列に移すか, 反映したレシピから外す. 過去の値の手順はそのまま
    # (過去の値は分かる), 他の手順 (ワンホットなど) の対象から外し, 最後の
    # 落とす手順で元の列を落とす (前の手順が使っても失敗しないように)
    if option not in ("known", "drop"):
        raise ValueError("option は known か drop にしてください。")
    updated = copy.deepcopy(upgrade_problem(problem))
    if option == "known":
        unknown = [n for n in active_value(updated, "information.unknown")
                   or [] if n != column]
        known = list(active_value(updated, "information.known") or [])
        updated = answer(updated, "information.unknown", unknown or None)
        updated = answer(updated, "information.known",
                         known + ([column] if column not in known else []))
        return updated
    recipe = copy.deepcopy(get_value(updated, "data.recipe") or {})
    steps = without_column(recipe.setdefault("steps", []), column)
    recipe["steps"] = steps
    dropped, _ = recipe_columns(recipe)
    if column not in dropped:
        last = steps[-1] if steps else None
        if last is None or last.get("op") != "drop_columns":
            last = {"op": "drop_columns", "columns": []}
            steps.append(last)
        last["columns"] = [*(last.get("columns") or []), column]

    # 足した入力データからも外す (入力データが残らなければ, 入力データが 1 つのレシピに)
    if column in material_columns(recipe):
        recipe["materials"] = without_material(recipe["materials"], column)
        if not recipe["materials"]:
            del recipe["materials"]
    set_value(updated, "data.recipe", recipe)

    return updated


def apply_group(problem: dict, group: dict) -> dict:
    """
    データの分析の段階で変えた群の選び方を問題の設定に反映する関数

    書いた鍵だけを ml.parts.<n>.group の答えに反映する. 反映した後の
    問題の設定がクラスタリングの確認を通らなければ断る

    Parameters
    ----------
    problem: dict
        問題の設定 (クラスタリングで学習する役割)
    group: dict
        選び方 (columns, id, k, stability のうち変えるもの. 受け渡しの
        group と同じ形. id の None は行を見分ける列を外す)

    Returns
    ----------
    result: dict
        problem (反映した問題の設定 (バージョン 2)), changes (変えた点の文),
        conflicts と choices (いつも空)

    Raises
    ----------
    ValueError
        クラスタリングで学習する役割でない場合, 選び方の形のエラー, 群を作る列, 群の数か数え方が空になる場合, 反映
        した後の問題の設定にクラスタリングの確認の error がある場合
    """
    # 役割と選び方の形 (バージョン 1 は先に移す)
    updated = copy.deepcopy(upgrade_problem(problem))
    require_single(updated, "グループの選び方の反映")
    if not is_group_part(updated):
        raise ValueError(
            "グループの選び方を反映できるのは、「クラスタリング」の役割の"
            "場合だけです。"
        )
    chosen = checked_group(group)

    # 書いた鍵ごとに答え直し. 空の文字列と空の要素だけの並びも答えの形に
    # してから空を断る (行を見分ける列だけ外せる. 同じ値は文にしない)
    changes = []
    for key, value in chosen.items():
        place = f"{PART}.group.{key}"
        before = active_value(updated, place)
        updated = answer(updated, place, value)
        after = active_value(updated, place)
        if after is None and key != "id":
            raise ValueError(f"{GROUP_KEYS[key]}を空にはできません。")
        if after == before:
            continue
        if after is None:
            changes.append(f"{GROUP_KEYS[key]}を外した")
        else:
            shown = "、".join(after) if key == "columns" else after
            changes.append(f"{GROUP_KEYS[key]}を {shown} に反映した")

    # クラスタリングの確認を通らなければ断る (元の問題の設定は変えない)
    checked = check_group(updated)
    errors = [item["message"] for item in checked
              if item["level"] == "error"]
    if errors:
        raise ValueError("グループの選び方を反映できません: " + " ".join(
            message if message.endswith(".") else f"{message}."
            for message in errors
        ))

    # 書き出した学習のプロジェクトの config は変わらないので書き出し直しの案内
    if changes and project_of(updated)["path"]:
        changes.append("書き出した学習のプロジェクトの config の group は変わらない"
                       "ので、テンプレートを書き出し直してください")
    result = {"problem": updated, "changes": changes, "conflicts": [],
              "choices": []}

    return result


def checked_group(group: Any) -> dict:
    """
    群の選び方の形を確かめる関数

    Parameters
    ----------
    group: Any
        選び方

    Returns
    ----------
    chosen: dict
        書いた鍵の値 (群の数の整数の値の小数は整数に)

    Raises
    ----------
    ValueError
        辞書でない, 知らない鍵, 真偽値の群の数
    """
    # 辞書で, 知っている鍵だけ
    if not isinstance(group, dict):
        raise ValueError("グループの選び方は辞書で渡してください。")
    unknown = [str(key) for key in group if key not in GROUP_KEYS]
    if unknown:
        raise ValueError(
            f"グループの選び方の {'、'.join(unknown)} というキーはありません ("
            f"{'、'.join(GROUP_KEYS)} のどれか)。"
        )

    # 群の数は真偽値でない整数 (要る答えの空は答えた後に見る)
    chosen = dict(group)
    k = chosen.get("k")
    if isinstance(k, bool):
        raise ValueError("グループの数は 2 以上の整数で答えてください。")
    if isinstance(k, float) and k.is_integer():
        chosen["k"] = int(k)

    return chosen
