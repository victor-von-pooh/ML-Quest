from typing import Any

from ml_quest.compose_samples import (
    MEASURE_SAMPLES, NAME_SAMPLES, TERM_SAMPLES, USE_SAMPLES
)
from ml_quest.compose_language_drafts import LARGE_MODEL, SMALL_MODEL
from ml_quest.form import (
    ARRIVALS, BUILDS, CHECKS, CLUES, COLUMN_MATERIALS, COMPOSE, FREE_ROLES,
    GIVES, HELD, KEEPS, MATERIALS, OWN, SHAPES, TRAITS, TRUTHS, UPKEEPS
)
from ml_quest.frames import ASSEMBLY_PAIRS
from ml_quest.known_kinds import LANGUAGE_NAMES
from ml_quest.names import (
    COORDINATE_FRAME_NAMES, DECISION_FIELD_NAMES, DECISION_OPTION_NAMES,
    DECISION_TYPE_FIELD_NAMES, DECISION_TYPE_NAMES,
    EFFECT_UNIT_NAMES, GROUP_STABILITY_NAMES, METHOD_NAMES, METRIC_NAMES,
    OUTPUT_NAMES, RETIRED_METHODS, ROLE_NAMES, TASK_NAMES,
    UPLIFT_LEARNER_NAMES, UPLIFT_OUTCOME_NAMES
)

# 意思決定の欄の名前 (問いの欄の題の頭に使う)
FIELDS = DECISION_FIELD_NAMES

# 問題の設定の 10 の節 (上から順に決める. 各節は次の節の根拠)
SECTIONS = {
    1: "課題",
    2: "解けたと言える指標",
    3: "課題の分解",
    4: "決めること",
    5: "作るもの",
    6: "予測の時点で使える情報",
    7: "損得と制約",
    8: "学習で見る指標",
    9: "成功の基準",
    10: "使い始めた後",
}

# テンプレートを使わない問題での, 8 の節の名前 (学習で見る指標は選ばず, 何が
# 言えれば納得できるかを問う)
SECTION_CHECKED = "確かめ方"

# 損得を聞かない課題での, 7 の節の名前 (今のやり方をデータで書く問いが
# 出る場合と, 出ない場合)
SECTION_COMPARED = "比べる相手と制約"
SECTION_LIMITED = "制約"

# 機械学習を使う場合だけの問い (使わない出口では要らない). when は条件の
# 並びで, 全てを満たすときに必要
USES_ML = {"id": "ml.use", "equals": True}

# 機械学習を使わないと答えた場合だけの問い
NO_ML = {"id": "ml.use", "equals": False}

# 課題の種類 (何に価値がある課題か). 1 つ目の問いで選び, 種類に合う問い
# だけを聞く
ISSUE_KINDS = [
    {"value": "decide", "label": "出力を使って何かを決める (人や決まりが、"
     "出力を見て次の行動を選ぶ。例: 作る量、連絡する相手、点検に回す"
     "機械)"},
    {"value": "build", "label": "モデルや仕組みを作る (作ったものの出力や、"
     "仕組みが動くこと自体が目的。例: 音声合成、文から建物の IFC を作る"
     "仕組み、ロボットアームの操作、時間のかかる計算の置き換え)"},
    {"value": "learn", "label": "データから何かを知る (結果を読んで理解する"
     "ことが目的。例: 顧客がどんなグループに分かれるか、解約に効く要因)"},
]

# 行動を決めない課題の種類
KINDS_WITHOUT_DECISION = ("build", "learn")

# 作る課題と知る課題だけの問い (BUILDS_OR_LEARNS) と, 出力を使って何かを
# 決める課題だけの問い (DECIDES). 前に作った問題の答えが使われなくなるのを
# 防ぐため, 種類を答えていない問題も決める課題として聞く
BUILDS_OR_LEARNS = {"id": "issue.kind", "in": list(KINDS_WITHOUT_DECISION)}
DECIDES = [{"none": [BUILDS_OR_LEARNS]}]

# 役割の場所 (1 つの段に役割は 1 つ. 問いの識別子は並びの番号を持つ)
PART = "ml.parts.0"

# 合うテンプレートが無いと答えた問題 (書いた形だけを残し, 学習のコードは書き出さ
# ない) か
OWN_ROLE = {"id": f"{PART}.role", "equals": OWN}

# 書いた式から学習のコードを組み立てる問題だけの問い
COMPOSED = [USES_ML, {"id": f"{PART}.role", "equals": COMPOSE}]

# 1 件に 1 つの値やクラスでなく配列を出す課題に, 2 種類以上の配列を 1 件に集めて読
# んだデータを入れたとき (array_sets)
ASKED_ARRAYS = [{"id": "data.reading.sets.asks", "equals": True},
                {"none": [{"id": f"{PART}.target.kind", "equals": "column"}]}]

# そのデータで, 種類の名前と件の名前のどちらで集めたのかが, 名前だけでは分からない
# とき
CROSSED_ARRAYS = [{"id": "data.reading.sets.way", "in": ["kinds", "swapped"]},
                  {"id": "data.reading.sets.readings.1.names", "filled": True}]

# 画像などと表の両方を入力データに選んだ, 式で組み立てる課題で, 一緒に置いた表に, 求める
# 列と渡す列にできる列があるとき
JOINED = [
    *COMPOSED, {"id": f"{PART}.materials", "has": [*COLUMN_MATERIALS]},
    {"id": f"{PART}.materials", "has": [
        item["value"] for item in MATERIALS
        if item["value"] not in COLUMN_MATERIALS
    ]}, {"beside": 2}
]

# 式で組み立てる課題で, どの列の値が同じ件をまとめて分けるかの問いの識別子
TOGETHER = f"{PART}.compose.together"

# テンプレートを使わない問題 (式で組み立てるか, 合うテンプレートが無い)
FREE_ROLE = {"id": f"{PART}.role", "in": list(FREE_ROLES)}

# テンプレートを使う (またはまだ決めていない) 問題だけの問い. テンプレートに渡す細かい
# 答えなので, テンプレートを使わない問題には問わない
TEMPLATED = [USES_ML, {"none": [FREE_ROLE]}]

# テンプレートがまだ決まらないか, 合うテンプレートが無い問題. 部品の問い
# (入力データ, 出すものの形, 手がかり) は, テンプレートが決まった後は流れで
# 問わない
UNSETTLED = [{"any": [OWN_ROLE, {"id": f"{PART}.role", "filled": False},
                      {"id": f"{PART}.role", "equals": "act"}]}]

# 動かせる物を問う場合 (成果物が良い解か方策か, 手がかりが報酬か
# 実験)
MOVES = [USES_ML, OWN_ROLE,
         {"any": [{"id": f"{PART}.keeps", "has": ["solution", "behavior"]},
                  {"id": f"{PART}.clues",
                   "has": ["reward", "experiment"]}]}]

# 安全を文で問う場合 (方策を残す問題で, 合うテンプレートが無いか, 実演をまねる. 強化
# 学習は範囲と止める条件を数で問う)
MOVING = [USES_ML, {"id": f"{PART}.keeps", "has": ["behavior"]},
          {"any": [OWN_ROLE,
                   {"all": [{"id": f"{PART}.role", "equals": "predict"},
                            {"id": f"{PART}.clues", "has": ["human"]}]}]}]

# 比べる正解があるかを流れで問う場合 (学習の手がかりに正解があると答えた
# 問題には, 流れでは重ねて問わない)
UNTAUGHT = [OWN_ROLE, {"none": [{"id": f"{PART}.clues", "has": ["labels"]}]}]

# 異常の検知の, 度合いの決め方が距離 (学習しない) か
DISTANCE = [{"id": f"{PART}.role", "equals": "predict"},
            {"id": f"{PART}.target.kind", "equals": "anomaly"},
            {"id": f"{PART}.anomaly.score", "equals": "distance"}]

# 学習する場合だけの問い (最良を選ぶ指標). 異常の検知の距離に基づく度合い
# は学習しない
TRAINED = [*TEMPLATED, {"any": [{"none": [item]} for item in DISTANCE]}]

# 予測で, 正解の種類が表の列 (列の予測) の場合だけの問い
COLUMN_TARGET = [USES_ML, {"id": f"{PART}.role", "equals": "predict"},
                 {"id": f"{PART}.target.kind", "equals": "column"}]

# 1 件の中身で学ぶデータの, ML-EDA の読み込みの名前と入力の種類 (ML-EDA の
# kind. 食い違いはテストで確かめる)
CONTENT_LOADERS = {"image_folder": "image", "text_lines": "text",
                   "audio_folder": "audio", "pointcloud": "pointcloud",
                   "array_file": "array", "array_folder": "array",
                   "graph": "graph"}

# 選択肢を入力の種類で絞るときの, 読み込みの名前から決まる入力の種類.
# npy と書き出したデータセットは中身が決まらないので絞らない
INPUT_LOADERS = {"csv": "table", "json": "table", "parquet": "table",
                 "excel": "table", "capture": "capture"}

# ロボットの実演の記録の, ML-EDA の読み込みの名前 (ML-EDA の kind は画像だが,
# カメラの無い記録は表になるので, CONTENT_LOADERS には入れない)
DEMONSTRATION_LOADER = "lerobot"

# 1 度に何歩分の行動を出すかの問いの識別子と題 (実演の記録を入れて, 実演をまね
# る課題だけの問い)
AHEAD = f"{PART}.target.steps"
AHEAD_TITLE = "1 度に何歩分の行動をまとめて出しますか"

# 続けて撮った写真を何枚渡すかの問いの識別子と題 (カメラのある実演の記録を入れて, 式
# で実演をまねる課題だけの問い)
FRAMES = f"{PART}.frames"
FRAMES_TITLE = "続けて撮った写真を何枚渡しますか"

# 実演の最後の写真を, 目標の写真として渡すカメラの問いの識別子と題 (続けて撮った写真
# の枚数と同じ課題だけの問い)
GOAL = f"{PART}.goal"
GOAL_TITLE = "目標の写真にするカメラはどれですか"

# 1 つの .npy の先頭の軸が時刻かの問いの識別子と題 (形だけでは決まらない配列を入れ
# て, 式で組み立てる課題だけの問い. 画面では, 題と選択肢にデータの形を入れる)
STACKED = f"{PART}.stacked"
STACKED_TITLE = "1 つのファイルに、1 回の計算の全ての時刻が並んでいますか"

# 配列のフォルダで, どのファイルを集めて 1 件にするかの問いと, 集めた配列の
# うち求めたい配列の問いの, 識別子と題
SETS = f"{PART}.sets"
SETS_TITLE = "どの配列を集めて 1 件のデータにしますか"
SOUGHT = f"{PART}.sought"
SOUGHT_TITLE = "求めたい配列はどれですか"

# 正解の配列に入った整数が, 種類の番号か, 大きさに意味のある数かの問いの
# 識別子と題. 選択肢の値は place_kinds の見分けた結果と同じ
INTEGERS = f"{PART}.compose.integers"
INTEGERS_TITLE = "正解の整数は何を表しますか"

# 出すものの形の問いの題 (点ごとの値の例の覚え書きにも書く)
SHAPES_TITLE = "どんな形で出しますか"

# 画像などと一緒に置いた表の列のうち, 求めたい列の問いの識別子と題と, 一緒に
# 使う列の問いの識別子
SOUGHT_COLUMN = f"{PART}.compose.sought"
SOUGHT_COLUMN_TITLE = "求めたい列はどれですか"
JOINED_COLUMNS = f"{PART}.compose.joined"

# 点群と組にした, 点ごとの値のうち, どれを求めるかの問いの識別子と題
POINT_GOALS = f"{PART}.compose.goals"
POINT_GOALS_TITLE = "求めたい点ごとの値はどれですか"

# 言語モデルを調整する課題の, 式に入れる列とモデルの問いの識別子
ASKING = f"{PART}.compose.asking"
REPLY = f"{PART}.compose.reply"
REFUSED = f"{PART}.compose.refused"
BASE_MODEL = f"{PART}.compose.base"
TEACHER_MODEL = f"{PART}.compose.teacher"

# 答えの列の問いの題 (compose_language_drafts の DRAFTS のキーから)
REPLY_TITLES = {
    "answers": "正解の答えの列はどれですか",
    "preference": "選ばれた答えの列はどれですか",
    "distill": "教師のモデルをまねるときに使う答えの列はどれですか",
    "texts": "学ばせる文の列はどれですか",
}

# 組にしたファイルのうち, 求めたい画像か, 混ざった音の問いの識別子と, 問題ごとの題と説明
PAIRED = f"{PART}.compose.paired"
PAIRED_TEXTS = {
    "画像の変換": {"title": "求めたい画像はどれですか",
              "help": "作りたい画像の名前を選びます。残りの画像をモデルに渡します。"},
    "音源分離": {"title": "混ざった音はどれですか",
             "help": "分ける前の音の名前を選びます。残りの音を、分けた後の正解にします。"},
}

# アプリが式を作る, 言語モデルを調整する課題だけの条件
TUNED = [*COMPOSED, {"id": f"{PART}.drafted", "in": [*LANGUAGE_NAMES]}]

# 実演をまねるモデルに, 前の時刻の状態も渡す行の数の問いの識別子と題
PAST = f"{PART}.past"
PAST_TITLE = "前の状態を何行分渡しますか"

# 出す数 (歩数と 1 歩の行動の数の積) の上限. ML-EDA の読み込みと同じ
MAX_ACTIONS = 2000

# 表のファイルの読み込みの名前
TABLE_FILE_LOADERS = [loader for loader, kind in INPUT_LOADERS.items()
                      if kind == "table"]

# 型 assembly の文の部品が受ける入力の種類になるデータ (読み込みの名前).
# 表のファイルは入力の文の列 (TEXT_COLUMN) に答えると文として読む. その列は
# 文の長さで見分けられないので, 表なら文の列があるかを見ずに問う
TEXT_PAIR_DATA = [
    {"id": "data.loader",
     "in": [loader for loader, kind in CONTENT_LOADERS.items()
            if kind in ASSEMBLY_PAIRS["文"]["inputs"]]},
    *([{"id": "data.loader", "in": TABLE_FILE_LOADERS},
       {"id": "data.options.text_column", "filled": True},
       {"id": "data.text_columns", "filled": True}]
      if "text" in ASSEMBLY_PAIRS["文"]["inputs"] else []),
]

# 成功とみなすずれの上限の問いの識別子 (損得を聞かない課題だけの問い)
TOLERANCE = f"{PART}.evaluation.tolerance"

# 入力の文の列の問いの識別子
TEXT_COLUMN = "information.text_column"

# 表の 1 列を文として読んで, 正解の文を出す場合だけの問い (読み込みの設定
# で文の列を決めた表はもう決まっているので問わない)
TABLE_TEXT_INPUT = [
    USES_ML, {"id": f"{PART}.role", "equals": "predict"},
    {"id": f"{PART}.target.kind", "equals": "text"},
    {"id": f"{PART}.output", "equals": "text"},
    {"id": "data.loader", "in": TABLE_FILE_LOADERS},
    {"none": [{"id": "data.options.text_column", "filled": True}]},
]

# 型 assembly の時間の区間の部品が受ける入力の種類になるデータ (読み込みの
# 名前. 区間は音声のフォルダの segments.csv から読み込みが列にする)
SEGMENTS_DATA = [
    {"id": "data.loader",
     "in": [loader for loader, kind in CONTENT_LOADERS.items()
            if kind in ASSEMBLY_PAIRS["時間の区間"]["inputs"]]},
]

# 型 assembly のノイズ除去の部品が受ける入力の種類になるデータ (読み込みの
# 名前. 正解の音声は音声のフォルダの正解の表 metadata.csv の列が指す)
DENOISE_DATA = [
    {"id": "data.loader",
     "in": [loader for loader, kind in CONTENT_LOADERS.items()
            if kind in ASSEMBLY_PAIRS["ノイズ除去"]["inputs"]]},
]

# 予測で, 正解が表の 1 列にある場合だけの問い. 部品の組は frames.py の
# ASSEMBLY_PAIRS と同じ. 数値の配列は入力と正解の組を読み込みが決め, 正解の
# 列の名前がいつも同じなので問わない
ONE_COLUMN_TARGET = [
    USES_ML, {"id": f"{PART}.role", "equals": "predict"},
    {"any": [{"id": f"{PART}.target.kind", "equals": "column"},
             {"all": [{"id": f"{PART}.target.kind", "equals": "text"},
                      {"id": f"{PART}.output", "equals": "text"},
                      {"any": TEXT_PAIR_DATA}]},
             {"all": [{"id": f"{PART}.target.kind", "equals": "segments"},
                      {"id": f"{PART}.output", "equals": "segments"},
                      *SEGMENTS_DATA]},
             {"all": [{"id": f"{PART}.target.kind", "equals": "audio"},
                      {"id": f"{PART}.output", "equals": "audio"},
                      *DENOISE_DATA]}]},
]

# 座標を当てる課題 (予測で, 正解の種類が座標か, 表の列で出力の形が座標か,
# 表の列の回帰で行動の型が位置を決めて動かす) の場合だけの問い
POSITION_TARGET = [
    USES_ML, {"id": f"{PART}.role", "equals": "predict"},
    {"any": [{"id": f"{PART}.target.kind", "equals": "position"},
             {"all": [{"id": f"{PART}.target.kind", "equals": "column"},
                      {"id": f"{PART}.output", "equals": "position"}]},
             {"all": [{"id": f"{PART}.target.kind", "equals": "column"},
                      {"id": f"{PART}.task", "equals": "regression"},
                      {"id": "action.decision.type", "equals": "move"}]}]},
]

# 行動の損得を決めずに, 表の列の座標を回帰で当てる場合の条件. 位置の指標は行動の型で
# なく出力の形の答えで出す
COORDINATES = [{"any": [BUILDS_OR_LEARNS,
                        {"id": "action.decision.type", "equals": "none"}]},
               {"id": f"{PART}.output", "equals": "position"}]

# 異常の検知 (予測で, 正解の種類が異常) の場合だけの問い
ANOMALY = [USES_ML, {"id": f"{PART}.role", "equals": "predict"},
           {"id": f"{PART}.target.kind", "equals": "anomaly"}]

# 異常の検知の度合いの決め方
ANOMALY_SCORES = [
    {"value": "autoencoder", "label": "正常の行だけで学ぶオートエンコーダーの再構成"
     "誤差 (行ごとの二乗誤差の平均)"},
    {"value": "distance", "label": "学習用の正常の行の中心からの距離 "
     "(Mahalanobis 距離。学習しない)"},
]

# 異常の検知の行の id の列にできない名前 (行ごとの度合いの表と, 上位の
# 行の要約の他の列)
ANOMALY_ASSIGNED = ("split", "score", "anomaly", "rank", "column",
                    "column_share")

# 効果の見積もりで, 強化学習でなく, 今ある記録から学ぶ場合
# だけの問い (記録で変えたもの)
LOGGED = [USES_ML, {"id": f"{PART}.role", "equals": "effect"},
          {"none": [{"id": f"{PART}.autonomous", "equals": True}]},
          {"id": f"{PART}.collect", "equals": "log"}]

# 今ある記録で変えたもの (答えなければ配ったか)
VARIED = [
    {"value": "treat", "label": "配ったか (クーポンを配った行と配らなかった"
     "行。処置の列)"},
    {"value": "price", "label": "値段 (試しに値段を変えた売れ行き。値段の"
     "列)"},
]

# 時系列の予測の, 何期先の当て方 (ML-EDA の lead の mode)
HORIZON_MODES = [
    {"value": "point", "label": "N 期先だけを当てる"},
    {"value": "range", "label": "1〜N 期先を全て当てる"},
]

# 記録で変えたものが値段か
PRICED = {"id": f"{PART}.varied", "equals": "price"}

# 今ある記録から, 配ったかの効果を見積もる場合だけの問い (以下「効果の見積
# もり」)
UPLIFT = [*LOGGED, {"none": [PRICED]}]

# 今ある記録から, 商品ごとに利益が最も大きい値段を選ぶ場合だけの問い (以下
# 「価格の最適化」)
PRICE = [*LOGGED, PRICED]

# 価格の最適化の商品の id の列と行の id の列にできない名前 (商品ごとの
# 選んだ値段の表の他の列と, ML-EDA の元の値段の列)
PRICE_ASSIGNED = ("split", "rows", "current_price", "cost", "change",
                  "price", "profit", "current_profit", "elasticity",
                  "price_raw")

# 予測で, 正解の種類が先の期間の需要 (需要の予測と発注) の場合
# だけの問い
DEMAND = [USES_ML, {"id": f"{PART}.role", "equals": "predict"},
          {"id": f"{PART}.target.kind", "equals": "demand"}]

# 需要の予測と発注の商品の id の列と日付の列にできない名前 (発注の数の
# 表の他の列. ML-Inference の需要の推論パッケージが読む demand_orders.csv の列)
DEMAND_ASSIGNED = ("split", "stock", "quantile", "order", "previous",
                   "demand")

# 需要の予測と発注の, 学ぶ分位点の水準の既定 (答えなければこれに 0.5
# と水準 τ を足す) と, 先の期間の日数の既定 (ML-EDA の horizon の既定)
DEMAND_LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]
DEMAND_HORIZON = 7

# 効果の見積もりの結果の種類 (ML-EDA の介入の記録の表の outcome)
UPLIFT_OUTCOMES = [
    {"value": "binary", "label": f"{UPLIFT_OUTCOME_NAMES['binary']} (買ったか"
     f"の 0 と 1。効果は{EFFECT_UNIT_NAMES['binary']})"},
    {"value": "amount", "label": f"{UPLIFT_OUTCOME_NAMES['amount']} (買った額。"
     f"効果は{EFFECT_UNIT_NAMES['amount']})"},
]

# 効果の見積もりの効果の決め方 (答えなければ t_learner. 名前は成果物の
# learner と同じ)
UPLIFT_LEARNERS = [
    {"value": "t_learner", "label": "処置群と対照群で 2 つの予測を別々"
     f"に学ぶ ({UPLIFT_LEARNER_NAMES['t_learner']})"},
    {"value": "s_learner", "label": "処置の列を入力の終わりに足して 1 つの"
     f"予測で学ぶ ({UPLIFT_LEARNER_NAMES['s_learner']})"},
]

# 効果の見積もりの行の id の列にできない名前 (行ごとの効果の表の他の列)
UPLIFT_ASSIGNED = ("split", "effect", "treated", "control", "treatment",
                   "outcome")

# 読み方だけで 1 件の中身で学ぶと決まるデータ. 学習に使ってよい列は問わない
CONTENT_DATA = [{"id": "data.loader", "in": list(CONTENT_LOADERS)},
                {"id": "data.options.text_column", "filled": True}]

# 表の列の無いデータ (画像, 文, 音声, 点群, 数値の配列, グラフの読み込み).
# 表の中の文の列を文として読む設定は, 表の列があるので含めない
CONTENT_FILES = [{"id": "data.loader", "in": list(CONTENT_LOADERS)}]

# ファイル一覧にある, ID のような列 (ファイルの場所と中身のハッシュ).
# 使ってはいけない列を問わない代わりに, 受け渡しの drop に自動で入れる
FILE_ID_COLUMNS = ("path", "file", "digest")

# 今のやり方での指標の値と並べられる指標 (画像の領域の miou は iou と同じ
# 値で, 選んだ名前で並べる)
REPORTED_METRIC_NAMES = ("accuracy", "mae", "rmse", "iou", "miou", "chamfer")

# 骨組みが今のやり方の結果を 1 件ずつ並べられない場合 (入力の種類が決まる
# 列の予測と, 画像の領域と点群). 正解が数値の配列なら, 書き出すスクリプトが
# この値を使わないので問わない
REPORTED_BASELINE = [
    *TRAINED, {"id": f"{PART}.role", "equals": "predict"},
    {"none": [{"id": f"{PART}.target.kind", "equals": "array"}]},
    {"id": f"{PART}.evaluation.metric", "in": list(REPORTED_METRIC_NAMES)},
    {"any": [{"content": True},
             {"id": f"{PART}.target.kind", "in": ["mask", "point_cloud"]}]},
]

# 問いの題で名指す, 最良を選ぶ指標の短い名前 (title_metric の問いの
# 「この指標」を置き換える)
METRIC_TITLES = {metric: METRIC_NAMES[metric]
                 for metric in REPORTED_METRIC_NAMES}

# 守る指標を問う場合 (クラスタリングの役割では要らない. 群は人が解釈して
# 使い, 使われたかは運用の後に見るため)
GUARD_ASKED = [*DECIDES,
               {"any": [{"none": [USES_ML]},
                        {"none": [{"id": f"{PART}.role",
                                   "equals": "group"}]}]}]

# 守る指標を書いた場合だけの問い
HAS_GUARD = [*GUARD_ASKED, {"id": "issue.guard.name", "filled": True}]

# たどり直しで数えられる守る指標の量 (意思決定の型ごと. 名前から説明と向き).
# ML-Inference の GUARD_COUNTS を写す (食い違いはテストで確かめる)
GUARD_COUNTS = {
    "quantity": {
        "shortage_rate": {"description": "足りなかった行の割合",
                          "better": "lower"},
        "shortage": {"description": "足りなかった量の合計 (目的変数の列の単位)",
                     "better": "lower"},
        "surplus": {"description": "余った量の合計 (目的変数の列の単位)",
                    "better": "lower"},
    },
    "select": {
        "selected": {"description": "選んだ件数", "better": "lower"},
        "selected_cost": {"description": "選んだ行の費用の合計",
                          "better": "lower"},
        "selected_hit_rate": {"description": "選んだ行のうち当たりの割合",
                              "better": "higher"},
    },
    "triage": {
        "routed": {"description": "回した件数", "better": "lower"},
        "missed": {"description": "見逃した件数 (回さなかった当たり)",
                   "better": "lower"},
        "false_alarms": {"description": "空振りの件数 (回した外れ)",
                         "better": "lower"},
    },
}

# 守る指標が数える量を指さない答え (受け渡しの counted は None)
NOT_COUNTED = "none"

# たどり直しで数える量の選択肢 (decisions は使える意思決定の型. 指さない
# は全ての型)
GUARD_COUNTED = [
    {"value": name, "label": count["description"], "decisions": [kind]}
    for kind, counts in GUARD_COUNTS.items()
    for name, count in counts.items()
] + [{"value": NOT_COUNTED, "label": "指さない (過去のデータでは数えられ"
      "ない。課題の場で数える)", "decisions": list(GUARD_COUNTS)}]

# 守る指標をたどり直しで数えられる場合 (列の予測で, 数えられる量のある
# 意思決定の型. 効果を確率の差で渡した対象を選ぶ型はたどり直せない)
COUNTABLE_GUARD = [
    *COLUMN_TARGET, *HAS_GUARD,
    {"id": "action.decision.type", "in": list(GUARD_COUNTS)},
    {"none": [{"id": "action.decision.effect_kind", "equals": "uplift"}]},
]

# 予測の使い道の選択肢 (下流の仕組みと下流の機械学習は, 求める形を問う)
CONSUMERS = [
    {"value": "human", "label": "人が見て決める (判断の入力データ)"},
    {"value": "rule", "label": "決まりで自動に決める (量、選ぶ、振り分け)",
     "when": DECIDES},
    {"value": "system", "label": "下流の仕組みに渡す (機械学習でない計算や"
     "検査)"},
    {"value": "model", "label": "下流の機械学習に渡す (表現、候補など)"},
    {"value": "deliver", "label": "そのまま届ける (作った中身)"},
]

# 下流のある使い道
DOWNSTREAM = {"id": f"{PART}.consumer", "in": ["system", "model"]}

# 役割 (課題から見た, 機械学習の最後の出力)
ROLES = [
    {"value": "predict", "label": f"{ROLE_NAMES['predict']} (正解が 1 つに"
     "決まるものを当てる。値、クラス、領域、3D の形、異常も)"},
    {"value": "generate", "label": f"{ROLE_NAMES['generate']} (正解が 1 つに"
     "決まらない中身。文章の下書き、画像、合成データ)"},
    {"value": "rank", "label": f"{ROLE_NAMES['rank']} (多くの候補から、要求に"
     "合うものを順に並べる。推薦、検索)"},
    {"value": "group", "label": f"{ROLE_NAMES['group']} (正解の無いデータを、"
     "人が解釈できるグループに分ける。顧客のグループ分け)"},
    {"value": "effect", "label": f"{ROLE_NAMES['effect']} (行動したときと"
     "しないときの差。誰に行動するか)"},
    {"value": "act", "label": f"{ROLE_NAMES['act']} (画像、指示の文、"
     "センサーの値から次の動作を決める方策。模倣学習、強化学習。例: "
     "アームのピックアンドプレイス)"},
    {"value": COMPOSE, "label": f"{ROLE_NAMES[COMPOSE]} (合うテンプレートが無くて"
     "も、使うものと式を書けば学習のコードを書き出せる。物理の方程式、最適な"
     "動かし方や配置、回る順番、割り当て、測った値に合う式の発見、複素数の計算、"
     "2 つのモデルの組み合わせなど)"},
    {"value": OWN, "label": f"{ROLE_NAMES[OWN]} (学習のコードは書き出さず、"
     "書いた形をそのまま残す)"},
]

# 1 件の単位
UNITS = [
    {"value": "row",
     "label": "行 (表なら 1 行、画像なら 1 枚、場や波形なら 1 件分)"},
    {"value": "bundle", "label": "まとまり (1 回の撮影、文書と添付)"},
    {"value": "pair", "label": "対 (入力と正解のファイル)"},
    {"value": "query", "label": "要求と候補の組"},
    {"value": "collection", "label": "集まり (文書の束)"},
    {"value": "window", "label": "まとめる期間"},
]

# 入力の種類の名前 (選択肢が入れたデータに合わないときの文に使う)
INPUT_NAMES = {"table": "表", "image": "画像", "text": "文",
               "audio": "音声", "pointcloud": "点群",
               "array": "数値の配列", "graph": "グラフ",
               "capture": "多視点の撮影"}

# 出力の形 (roles は合う役割. inputs は合う入力の種類で, 入れたデータの
# 種類が分かるときだけ絞る. inputs の無い形はどの入力でも選べる)
OUTPUTS = [
    {"value": "class", "label": OUTPUT_NAMES["class"], "roles": ["predict"]},
    {"value": "value", "label": OUTPUT_NAMES["value"], "roles": ["predict"]},
    {"value": "distribution",
     "label": f"{OUTPUT_NAMES['distribution']} (分位点、区間)",
     "roles": ["predict"]},
    {"value": "region",
     "label": f"{OUTPUT_NAMES['region']} (画素ごとか点ごとのクラス)",
     "roles": ["predict"], "inputs": ["image", "pointcloud", "capture"]},
    {"value": "boxes", "label": f"{OUTPUT_NAMES['boxes']} (物体検出)",
     "roles": ["predict"], "inputs": ["image", "capture"]},
    {"value": "position",
     "label": f"{OUTPUT_NAMES['position']} (キーポイント、つかむ位置や"
     "置く位置)", "roles": ["predict"]},
    {"value": "shape", "label": f"{OUTPUT_NAMES['shape']} (点群、メッシュ)",
     "roles": ["predict", "generate"]},
    {"value": "text", "label": OUTPUT_NAMES["text"],
     "roles": ["predict", "generate"]},
    {"value": "structured",
     "label": f"{OUTPUT_NAMES['structured']} (IFC、コード、JSON)",
     "roles": ["predict", "generate"]},
    {"value": "image", "label": OUTPUT_NAMES["image"], "roles": ["generate"]},
    {"value": "table", "label": f"{OUTPUT_NAMES['table']} (合成のデータ)",
     "roles": ["generate"]},
    {"value": "ranking", "label": OUTPUT_NAMES["ranking"], "roles": ["rank"]},
    {"value": "cluster", "label": OUTPUT_NAMES["cluster"], "roles": ["group"]},
    {"value": "effect", "label": OUTPUT_NAMES["effect"], "roles": ["effect"]},
    {"value": "action",
     "label": f"{OUTPUT_NAMES['action']} (次の動作か、先の数ステップ分の"
     "動作の列)", "roles": ["act"]},
    {"value": "segments",
     "label": f"{OUTPUT_NAMES['segments']} (いつからいつまで何が起きたか)",
     "roles": ["predict"], "inputs": ["audio"]},
    {"value": "audio",
     "label": f"{OUTPUT_NAMES['audio']} (ノイズを除いた音声)",
     "roles": ["predict"], "inputs": ["audio"]},
    {"value": "array",
     "label": f"{OUTPUT_NAMES['array']} (位置ごとの値。温度や流れの場、"
     "密度の分布)",
     "roles": ["predict"], "inputs": ["array"]},
]

# 正解の出どころ
TARGET_SOURCES = [
    {"value": "column", "label": "データの列"},
    {"value": "files", "label": "対のファイル (入力ごとの正解のファイル)"},
    {"value": "self", "label": "自分自身 (隠して当てる、元に戻す)"},
    {"value": "none", "label": "無い"},
    {"value": "few", "label": "少し (確認の組だけ)"},
    {"value": "process", "label": "今の処理の出力 (シミュレーション、今の"
     "計算)"},
    {"value": "objective", "label": "目的の式 (方程式の残差、再描画の誤差)"},
    {"value": "feedback", "label": "行動の結果 (見せたものにだけ反応)"},
    {"value": "intervention", "label": "介入の記録 (無作為の試験、記録した"
     "方策の確率)"},
    {"value": "human", "label": "人の判断と好み"},
    {"value": "instruction", "label": "指示 (プロンプト) と例"},
]

# 座標系 (座標を当てる課題で問う. inputs は出力の形と同じく合う入力の種類).
# 表は画素や点群の座標を列に持ちうるので, 全てを出す
COORDINATE_FRAMES = [
    {"value": "pixel",
     "label": f"{COORDINATE_FRAME_NAMES['pixel']} (左上が原点。右と下が"
     "正)", "inputs": ["image", "capture", "table"]},
    {"value": "normalized",
     "label": f"{COORDINATE_FRAME_NAMES['normalized']} (正規化座標。左上"
     "が原点。右と下が正)", "inputs": ["image", "capture", "table"]},
    {"value": "robot",
     "label": f"{COORDINATE_FRAME_NAMES['robot']} (ロボットの基準の位置が"
     "原点。単位はデータのまま)"},
    {"value": "pointcloud",
     "label": f"{COORDINATE_FRAME_NAMES['pointcloud']} (点群と同じ原点と"
     "単位)", "inputs": ["pointcloud", "capture", "table"]},
]

# 正解の種類 (予測, 生成, 観測から動作を決める役割で問う. roles は合う
# 役割. inputs は出力の形と同じく合う入力の種類)
TARGET_KINDS = [
    {"value": "column", "label": "表の列 (クラスか値。時刻をずらして作る先の"
     "値も)", "roles": ["predict"]},
    {"value": "mask", "label": "画像の領域", "roles": ["predict"],
     "inputs": ["image", "capture"]},
    {"value": "boxes", "label": f"{OUTPUT_NAMES['boxes']} (物体検出。画像の"
     "中の物ごとの箱とクラス)", "roles": ["predict"],
     "inputs": ["image", "capture"]},
    {"value": "point_labels", "label": "点ごとのクラス (点群のセグメンテー"
     "ション)", "roles": ["predict"], "inputs": ["pointcloud"]},
    {"value": "point_cloud", "label": "点群",
     "roles": ["predict", "generate"]},
    {"value": "position", "label": f"{OUTPUT_NAMES['position']} (キーポイ"
     "ント、つかむ位置や置く位置)", "roles": ["predict"]},
    {"value": "text", "label": "文", "roles": ["predict", "generate"]},
    {"value": "structured", "label": f"{OUTPUT_NAMES['structured']} (IFC、"
     "コード、JSON のように決まった構造を持つファイル)",
     "roles": ["predict", "generate"]},
    {"value": "image", "label": "画像", "roles": ["generate"]},
    {"value": "table", "label": "表 (合成のデータ)", "roles": ["generate"]},
    {"value": "anomaly", "label": "異常か正常か (正常の行が多い表。正解は"
     "無いか少しだけ)", "roles": ["predict"]},
    {"value": "demand", "label": "予測期間の需要 (商品ごとの日ごとの販売数"
     "の記録から、予測期間の売れる数の合計を分位点で)",
     "roles": ["predict"]},
    {"value": "action", "label": f"{OUTPUT_NAMES['action']} (時刻ごとの"
     "動作の列。関節の角度、グリッパーの開閉。模倣学習では、デモンスト"
     "レーションの動作が正解)", "roles": ["act"]},
    {"value": "segments", "label": f"{OUTPUT_NAMES['segments']} (音声の"
     "中で、いつからいつまで何が起きたか。話した人の区間、鳥の声の区間"
     "など。重なってもよい)", "roles": ["predict"], "inputs": ["audio"]},
    {"value": "audio", "label": f"{OUTPUT_NAMES['audio']} (ノイズの入った"
     "音声ごとの、ノイズの無い正解の音声)", "roles": ["predict"],
     "inputs": ["audio"]},
    {"value": "array", "label": f"{OUTPUT_NAMES['array']} (入力の配列ごと"
     "の、決まった形の正解の配列。計算で求めた温度や流れの場など)",
     "roles": ["predict"], "inputs": ["array"]},
]

# 作り方 (どれも学習する. 学習済みのモデルは重みを元に学ぶ作り方で使う)
METHODS = [{"value": value, "label": name}
           for value, name in METHOD_NAMES.items()
           if value not in RETIRED_METHODS]

# 学習済みのモデルの重みを元に学ぶ作り方と, 画面の文に並べる名前
BASED_METHODS = ("head", "partial", "finetune")
BASED_TEXT = "".join(f"「{METHOD_NAMES[value]}」"
                      for value in BASED_METHODS)

# 効果の見積もりの役割の場合だけの問い
EFFECT = [USES_ML, {"id": f"{PART}.role", "equals": "effect"}]

# ランキングの場合だけの問い (反応の表の列と, 並べる件数)
RANK = [USES_ML, {"id": f"{PART}.role", "equals": "rank"}]

# クラスタリングの場合だけの問い (群を作る列, 群の数, 安定性の数え方)
GROUP = [USES_ML, {"id": f"{PART}.role", "equals": "group"}]

# 使えるデータの列を問う場合 (列の予測と異常の検知と, ランキングかクラスタリングで
# 学習する場合と, 効果の見積もりと, 価格の最適化)
COLUMNS_ASKED = [{"any": [
    {"all": [USES_ML,
             {"id": f"{PART}.role", "in": ["predict", "rank", "group"]},
             {"any": [{"id": f"{PART}.role", "in": ["rank", "group"]},
                      {"id": f"{PART}.target.kind",
                       "in": ["column", "anomaly", "demand"]}]}]},
    {"all": LOGGED},
]}]

# 意思決定の型と損得を問う場合 (列の予測と, 効果の見積もりと, 価格の最適化
# と, 需要の予測と発注). 値が無いと学習も推論もできないので, 作る課題と知る
# 課題で問うのは価格の最適化と, 需要の予測と発注だけ
DECIDED = [{"any": [
    {"all": [*DECIDES, {"any": [{"all": COLUMN_TARGET}, {"all": LOGGED}]}]},
    {"all": [*LOGGED, PRICED]}, {"all": DEMAND},
]}]

# 聞かない問いの代わりの答え. 作る課題と知る課題の列の予測は, 前に答えた
# 損得が残っていても「意思決定しない」と答えた問題と同じように動く. ファイル
# には書かないので, 課題の種類を戻せば前の答えを使える
IMPLIED = {"action.decision": {"when": [BUILDS_OR_LEARNS, *COLUMN_TARGET],
                               "value": {"type": "none"}}}

# 結論の文に使う言葉を問う場合 (意思決定がある問題. 意思決定しないと
# 答えた問題には問わない)
TERMS_WHEN = [*DECIDES, *DECIDED,
              {"none": [{"id": "action.decision.type", "equals": "none"}]}]

# 損の単位を問う場合 (損得の値がある意思決定の型)
LOSS_UNIT_WHEN = [*DECIDED, {"id": "action.decision.type",
                             "in": ["quantity", "select", "triage",
                                    "move", "order"]}]

# 行動の言い方の頭に書く助詞. 例えば「30 本を読む」の「を」. 「の」は,
# 「30 本の要旨を読む」のように, 数の後ろに目的語を続ける言い方
TERMS_PARTICLES = "にをへでとの"

# 群の安定性の数え方 (作り直し方)
GROUP_STABILITIES = [
    {"value": "seed", "label": f"{GROUP_STABILITY_NAMES['seed']} (同じ行で、"
     "グループの中心の初めの置き方を変える)"},
    {"value": "sample", "label": f"{GROUP_STABILITY_NAMES['sample']} (行の "
     "8 割を引き直す)"},
]

# 群を作る列にできない名前 (群の要約の鍵と, ML-EDA の 1 件の決まった鍵.
# ML-EDA の群の要約の関数 describe_groups が受け付けない名前と同じ値)
GROUP_TAKEN = ("group", "rows", "share", "stability", "id", "split")

# 行を見分ける列にできない名前 (群の割り当ての表の他の列)
GROUP_ASSIGNED = ("group", "split")

# 強化学習の場合だけの問い (守りの問い)
AUTONOMOUS = [*EFFECT, {"id": f"{PART}.autonomous", "equals": True}]

# 行動の結果の集め方 (online と simulator は試して集める)
COLLECTS = [
    {"value": "log", "label": "今ある記録から (新しく試さない)"},
    {"value": "online", "label": "実際に試しながら集める"},
    {"value": "simulator", "label": "シミュレータで試して集める"},
]

# シミュレータ
SIMULATORS = [
    {"value": "mujoco", "label": "MuJoCo (物理のシミュレータ)"},
    {"value": "other", "label": "その他 (Gymnasium の環境、自分で作った環境、"
     "他のツール)"},
]

# 方策が守りを外れたときの動きの名前. 持ち主は ML-Inference の
# FALLBACK_NAMES. ML-Quest は ML-Inference に依存できないのでコピーを置き,
# 両方を入れた環境のテストで同じことを確かめる
FALLBACK_NAMES = {
    "stop": "止める",
    "handover": "元の制御に戻す",
    "action": "決めた行動にする",
}

# 方策が守りを外れたときの動き
FALLBACKS = [
    {"value": "stop", "label": FALLBACK_NAMES["stop"]},
    {"value": "handover",
     "label": f"{FALLBACK_NAMES['handover']} (今のやり方)"},
    {"value": "action", "label": FALLBACK_NAMES["action"]},
]

# 意思決定の型と, 型ごとの欄 (画面はこれだけで描く. 項目は ML-Inference の
# 形). required は要る欄, choices は選んで書く欄, unset は選ばないときの
# 意味, when は他の欄の値で要るかが決まる欄, fits は合う役割
DECISION_TYPES = [
    {"value": "quantity",
     "label": f"{DECISION_TYPE_NAMES['quantity']} (仕入れ、補充、人員)",
     "fits": [{"role": "predict", "kinds": ["column"]}], "fields": [
         {"key": "under_cost", "required": True,
          "label": f"{FIELDS['under_cost']} (欠品の粗利など)"},
         {"key": "over_cost", "required": True,
          "label": f"{FIELDS['over_cost']} (捨てるなら原価など)"},
         {"key": "stock", "required": False,
          "label": f"{FIELDS['stock']} (任意。行ごとに違えば列の名前)"},
         {"key": "step", "required": False,
          "label": f"{FIELDS['step']} (任意)"},
     ]},
    {"value": "select",
     "label": f"{DECISION_TYPE_NAMES['select']} (引き止め、営業先)",
     "fits": [{"role": "predict", "kinds": ["column"]}], "fields": [
         {"key": "value", "required": True,
          "label": f"{FIELDS['value']} (行ごとに違えば列の名前)"},
         {"key": "cost", "required": True, "label": FIELDS["cost"]},
         {"key": "effect_kind", "required": False,
          "label": f"{FIELDS['effect_kind']} (防げる割合か、行動したとき − "
                   "しないときの当たりの確率)",
          "choices": [
              {"value": "share",
               "label": f"{DECISION_OPTION_NAMES['share']} (仮定)"},
              {"value": "uplift",
               "label": f"{DECISION_OPTION_NAMES['uplift']} (効果のモデル)"},
          ],
          "unset": "既定 (防げる割合。仮定)"},
         {"key": "effect", "required": True,
          "label": f"{FIELDS['effect']} (割合は 0 から 1、確率の差は -1 から "
                   "1)"},
         {"key": "effect_goal", "required": True,
          "label": f"{FIELDS['effect_goal']} (当たりを減らすなら差が負、"
                   "増やすなら正が得)",
          "choices": [
              {"value": "reduce", "label": "減らしたい (解約など)"},
              {"value": "raise", "label": "増やしたい (成約など)"},
          ],
          "unset": "選ぶ",
          "when": {"key": "effect_kind", "equals": "uplift"}},
         {"key": "budget", "required": False,
          "label": f"{FIELDS['budget']} (任意)"},
         {"key": "budget_cost", "required": False,
          "label": f"{FIELDS['budget_cost']} (任意)"},
     ]},
    {"value": "triage",
     "label": f"{DECISION_TYPE_NAMES['triage']} (当たりと見たものだけ行動する。"
              "再検査、傘を持つ)",
     "fits": [{"role": "predict", "kinds": ["column"]}], "fields": [
         {"key": "miss_cost", "required": True, "label": FIELDS["miss_cost"]},
         {"key": "false_alarm_cost", "required": True,
          "label": f"{FIELDS['false_alarm_cost']} (空振り)"},
         {"key": "capacity", "required": False,
          "label": f"{FIELDS['capacity']} (任意)"},
     ]},
    {"value": "move",
     "label": f"{DECISION_TYPE_NAMES['move']} (予測した座標へアームを"
              "動かす。つかむ位置、置く位置)",
     "fits": [{"role": "predict", "kinds": ["column"],
               "tasks": ["regression"]}], "fields": [
         {"key": "tolerance", "required": True,
          "label": f"{FIELDS['tolerance']} (正解の座標からの距離。座標と"
                   "同じ単位の正の数。つかむ位置、置く位置のどちらでも同じ)"},
         {"key": "failure_cost", "required": True,
          "label": f"{FIELDS['failure_cost']} (つかみ直す手間、落として"
                   "壊す損など。正の数)"},
     ]},
    {"value": "none",
     "label": f"{DECISION_TYPE_NAMES['none']} (人が予測を見て決める)",
     "fits": [{"role": "predict", "kinds": ["column"]}], "fields": []},
    {"value": "treat",
     "label": f"{DECISION_TYPE_NAMES['treat']} (クーポン、案内)",
     "fits": [{"role": "effect", "policy": False, "varied": ["treat"]}],
     "fields": [
         {"key": "budget", "required": True,
          "label": f"{DECISION_TYPE_FIELD_NAMES['treat']['budget']} "
                   "(ガードレール指標。1 以上の整数)"},
     ]},
    {"value": "price",
     "label": f"{DECISION_TYPE_NAMES['price']} (商品ごとの値段)",
     "fits": [{"role": "effect", "policy": False, "varied": ["price"]}],
     "fields": [
         {"key": "candidates", "required": True, "list": True,
          "label": f"{FIELDS['candidates']} (今の値段に対する変える割合の"
                   "並び。0 を含む。1 割上げるなら 0.1)"},
         {"key": "max_change", "required": True,
          "label": f"{FIELDS['max_change']} (ガードレール指標。変える割合の"
                   "絶対値。1 割までなら 0.1)"},
     ]},
    {"value": "order",
     "label": f"{DECISION_TYPE_NAMES['order']} (商品ごとの予測期間の発注)",
     "fits": [{"role": "predict", "kinds": ["demand"]}], "fields": [
         {"key": "shortage_cost", "required": True,
          "label": f"{FIELDS['shortage_cost']} (1 つ足りないときの損。売り"
                   "逃した利益など。商品 1 つあたりの正の数)"},
         {"key": "holding_cost", "required": True,
          "label": f"{FIELDS['holding_cost']} (1 つ余ったときの損。捨てる"
                   "原価か持ち越す費用。同じお金の単位の正の数)"},
         {"key": "max_order", "required": True,
          "label": f"{FIELDS['max_order']} (ガードレール指標。保管場所の"
                   "上限。0 以上の数)"},
     ]},
]

# タスクの選択肢
TASKS = [
    {"value": "classification",
     "label": f"{TASK_NAMES['classification']} (どれに当たるか。解約するか、"
     "不良か)"},
    {"value": "regression",
     "label": f"{TASK_NAMES['regression']} (値。時刻の順に関係なく、1 件ごと"
     "の値)"},
    {"value": "forecasting",
     "label": f"{TASK_NAMES['forecasting']} (時刻の順に、過去の値から先の"
     "値)"},
]


def metric_label(metric: str, note: str) -> str:
    """
    最良を選ぶ指標の選択肢の文を作る

    Parameters
    ----------
    metric : str
        指標の値 (METRIC_NAMES のキー)
    note : str
        名前の後ろの括弧に入れる説明 (良い向きなど)

    Returns
    -------
    str
        「<指標の名前> (<説明>)」の文
    """
    return f"{METRIC_NAMES[metric]} ({note})"


# 最良のモデルを選ぶ指標. 同じ値の行 (loss) は行ごとに違ってよく,
# metric_range と metric_figures が問題の設定に合う行から引く
#
# - fits: 合う役割, 正解の種類, タスク, 正解の出どころの組の並び
# - better: 大きいほど良いか小さいほど良いか
# - note: 問題の設定と結果を読む画面に出す, 指標の意味の文
# - tasks: バージョン 1 の形 (列の予測のタスク)
# - policy: 強化学習だけに合う目印
# - decisions: 行動の損得と制約の型がこの中のときだけ合う目印
# - when: 問いの when と同じ形の条件を満たすときだけ合う目印
# - recorded: False なら, 書き出すテンプレートがこの指標を記録しない.
#   選択肢には出し, 選ぶと代わりの指標で最良を選ぶ (stand_in_metric)
# - range: 指標の取りうる範囲 (low と high)
# - ceiling: データによっては high に届かない指標の, そのことを伝える文
# - figures: 評価で出す図の名前の並び (FIGURE_NAMES のキー)
# valid/loss なので値も同じ. 意味の文は行ごとに違う). 選択肢は questions
# の choices (今の答えで絞り, 同じ値は 1 つ) の利用. reward は方策の既定
# なので, 方策の選択肢の先頭. si_sdr はノイズ除去の既定なので, ノイズの
# 除去の選択肢の先頭 (loss より前). rmse と mae の 2 つ目の行は正解が数値の
# 配列のときで, 既定の rmse を先に置く (1 件が多くの位置を持つので図は
# 出さず, 重く数えるのも行でなく位置)
METRICS = [
    {"value": "accuracy", "label": metric_label("accuracy", "大きいほど良い"),
     "tasks": ["classification"], "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": ["roc", "pr", "confusion_matrix"],
     "note": "予測が正解と合った行の割合。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["column"],
               "tasks": ["classification"]}]},
    {"value": "loss", "label": "cross-entropy " + metric_label(
         "loss", "小さいほど良い。確率で行動を決めるなら"
     ), "tasks": ["classification"],
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": ["roc", "pr", "confusion_matrix"],
     "note": "交差エントロピー。予測した確率と正解のずれで、正解のクラス"
             "に付けた確率が低いほど大きくなります。",
     "fits": [{"role": "predict", "kinds": ["column"],
               "tasks": ["classification"]}]},
    {"value": "mae", "label": metric_label("mae", "小さいほど良い"),
     "tasks": ["regression", "forecasting"], "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": ["predicted_actual", "residuals"],
     "note": "予測と正解の差の絶対値の平均。予測する値と同じ単位。",
     "fits": [{"role": "predict", "kinds": ["column"],
               "tasks": ["regression", "forecasting"]},
              {"role": "effect", "policy": False, "varied": ["price"]},
              {"role": "predict", "kinds": ["demand"]}]},
    {"value": "rmse", "label": metric_label("rmse", "小さいほど良い"),
     "tasks": ["regression", "forecasting"],
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": ["predicted_actual", "residuals"],
     "note": "予測と正解の差の 2 乗の平均の平方根。大きく外した所ほど重く"
             "数えます。予測する値と同じ単位。",
     "fits": [{"role": "predict", "kinds": ["column"],
               "tasks": ["regression", "forecasting"]}]},
    {"value": "reward", "label": metric_label(
         "reward", "評価のエピソードの報酬の和の平均。大きいほど良い。"
         "方策の既定"
     ), "better": "higher",
     "range": {"low": None, "high": None},
     "figures": [],
     "note": "評価のエピソードごとに報酬を足し、エピソードで平均した値。",
     "fits": [{"role": "effect", "policy": True}]},
    {"value": "si_sdr", "label": metric_label("si_sdr", "大きいほど良い"),
     "better": "higher",
     "range": {"low": None, "high": None},
     "figures": [],
     "note": "出力の音声を、正解の音声に比例する成分と残りの成分に分け、"
             "2 つのエネルギーの比をデシベル (dB) で表した値。音量を変えても"
             "同じ値になる。負の値もとる。",
     "fits": [{"role": "predict", "kinds": ["audio"]}]},
    {"value": "rmse", "label": metric_label("rmse", "小さいほど良い"),
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "予測と正解の差の 2 乗の平均の平方根。大きく外した位置ほど重く"
             "数えます。予測する値と同じ単位。",
     "fits": [{"role": "predict", "kinds": ["array"]}]},
    {"value": "mae", "label": metric_label("mae", "小さいほど良い"),
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "予測と正解の差の絶対値の平均。予測する値と同じ単位。",
     "fits": [{"role": "predict", "kinds": ["array"]}]},
    {"value": "loss", "label": metric_label(
         "loss", "検証用の分割。小さいほど良い"
     ),
     "better": "lower",
     "range": {"low": None, "high": None},
     "figures": [],
     "note": "学習で小さくしていく値。何を数えるかは役割とモデルで"
             "決まります。",
     "fits": [{"role": "predict",
               "kinds": ["mask", "point_cloud", "text", "anomaly",
                         "demand", "point_labels", "boxes", "position",
                         "structured", "segments", "audio", "array"]},
              {"role": "generate"}, {"role": "rank"}, {"role": "group"},
              {"role": "effect", "policy": False},
              {"role": "act", "kinds": ["action"]}]},
    {"value": "loss", "label": metric_label(
         "loss", "評価のエピソードの報酬の和の平均の符号を反転した値。"
         "小さいほど良い"
     ), "better": "lower",
     "range": {"low": None, "high": None},
     "figures": [],
     "note": "学習で小さくしていく値。評価では、エピソードの報酬の和の"
             "平均の符号を反転した値を記録します。",
     "fits": [{"role": "effect", "policy": True}]},
    {"value": "iou", "label": metric_label("iou", "大きいほど良い"),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "予測した領域と正解の領域の重なりを、2 つを合わせた領域で"
             "割った値。背景を除くクラスで平均 (mIoU と同じ値)。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["mask"]}]},
    {"value": "chamfer", "label": metric_label(
         "chamfer", "小さいほど良い"
     ), "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "2 つの点群で、各点から相手の最も近い点までの距離を両向きで"
             "平均した値。データセットの座標の単位。",
     "fits": [{"role": "predict", "kinds": ["point_cloud"]},
              {"role": "generate", "kinds": ["point_cloud"],
               "recorded": False}]},
    {"value": "cer", "label": metric_label("cer", "小さいほど良い"),
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "読み取った文を正解の文に直すのに要る文字の挿入、削除、"
             "置き換えの数を、正解の文字数で割った値。",
     "fits": [{"role": "predict", "kinds": ["text"]}]},
    {"value": "segment_error",
     "label": metric_label("segment_error", "小さいほど良い"),
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "クラスごとに、予測の区間と正解の区間が食い違う秒 (見逃した秒"
             "と、正解に無いのに付けた秒) を足し、正解の区間の秒の和で割った"
             "値。付けすぎると 1 を超える。",
     "fits": [{"role": "predict", "kinds": ["segments"]}]},
    {"value": "bleu", "label": metric_label("bleu", "大きいほど良い"),
     "better": "higher",
     "range": {"low": 0, "high": 100},
     "figures": [],
     "note": "出力した文と正解の文で、1 語から 4 語の連なりが一致した割合"
             "を幾何平均し、正解より短い文を減点した値。0 から 100 (0 から"
             " 1 で書くこともある)。",
     "fits": [{"role": "predict", "kinds": ["text"], "recorded": False},
              {"role": "generate", "kinds": ["text"], "recorded": False}]},
    {"value": "chrf", "label": metric_label(
         "chrf", "語に分けずに数えるので日本語の文にも向く。大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": 0, "high": 100},
     "figures": [],
     "note": "出力した文と正解の文で、文字の連なりが一致した割合から求めた "
             "F 値。0 から 100 (0 から 1 で書くこともある)。",
     "fits": [{"role": "predict", "kinds": ["text"], "recorded": False},
              {"role": "generate", "kinds": ["text"], "recorded": False}]},
    {"value": "pass_rate", "label": metric_label(
         "pass_rate", "大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "生成物のうち、課題で決めた要件 (構造として読めること、必要な"
             "要素と値があることなど) を全て満たしたものの割合。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["structured"],
               "recorded": False},
              {"role": "generate", "kinds": ["structured"],
               "recorded": False}]},
    {"value": "miou", "label": metric_label("miou", "大きいほど良い"),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "クラスごとに、予測と正解が重なった画素か点の数を、どちらかに"
             "入った数で割り (IoU)、クラスで平均した値。画像の領域では、背景"
             " (値 0) を除いて平均し、IoU と同じ値。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["mask"]},
              {"role": "predict", "kinds": ["point_labels"],
               "recorded": False}]},
    {"value": "map", "label": metric_label("map", "大きいほど良い"),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "クラスごとに、recall を横軸、precision を縦軸にした曲線の"
             "下の面積 (AP) を求め、クラスで平均した値。曲線は予測した"
             "箱を確信度の高い順に並べて求める。課題で決めた IoU (0.5 "
             "など) 以上で正解の箱と重なった箱を、正しい検出と数える。0 "
             "から 1。",
     "fits": [{"role": "predict", "kinds": ["boxes"], "recorded": False}]},
    {"value": "position_error", "label": metric_label(
         "position_error", "小さいほど良い"
     ),
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "予測した座標と正解の座標のユークリッド距離を、全ての予測で"
             "平均した値。座標の単位。",
     "fits": [{"role": "predict", "kinds": ["position"],
               "recorded": False},
              {"role": "predict", "kinds": ["column"],
               "tasks": ["regression"], "decisions": ["move"]},
              {"role": "predict", "kinds": ["column"],
               "tasks": ["regression"], "when": COORDINATES}]},
    {"value": "within_tolerance", "label": metric_label(
         "within_tolerance", "許容範囲は課題で決める。大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "予測した座標が許容範囲 (正解の座標から課題で決めた距離以内"
             "、または物の領域内) に入った割合。置く位置なら、指示どおりに"
             "置けた割合に当たる。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["position"],
               "recorded": False},
              {"role": "predict", "kinds": ["column"],
               "tasks": ["regression"], "decisions": ["move"]},
              {"role": "predict", "kinds": ["column"],
               "tasks": ["regression"], "when": COORDINATES}]},
    {"value": "success_rate", "label": metric_label(
         "success_rate", "成功の条件は課題で決める。大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "評価で動作させた試行のうち、課題で決めた成功の条件 (物を"
             "つかめた、目標の位置に置けたなど) を満たした試行の割合。0 "
             "から 1。",
     "fits": [{"role": "act", "kinds": ["action"], "recorded": False}]},
    {"value": "fid", "label": metric_label("fid", "小さいほど良い"),
     "better": "lower",
     "range": {"low": 0, "high": None},
     "figures": [],
     "note": "作った画像と本物の画像の、特徴の分布の離れ具合。",
     "fits": [{"role": "generate", "kinds": ["image"]}]},
    {"value": "column_distance", "label": metric_label(
         "column_distance", "数の列は KS 統計量、種類の列は全変動距離の列"
         "の平均。小さいほど良い"
     ), "better": "lower",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "作った表と本物の表の分布の離れ具合を列ごとに数え、列で平均"
             "した値。数の列は KS 統計量、種類の列は全変動距離。0 から 1。",
     "fits": [{"role": "generate", "kinds": ["table"]}]},
    {"value": "average_precision", "label": metric_label(
         "average_precision", "大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": ["pr"],
     "note": "異常スコアの高い順に並べたときの、precision と recall の曲線"
             "の下の面積。average precision とも呼びます。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["anomaly"], "sources": ["few"]}]},
    {"value": "precision_at_k", "label": metric_label(
         "precision_at_k", f"K は{FIELDS['capacity']}。大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "ceiling": "異常の行が K 件より少ないと、上位 K 件の全てが異常の行に"
                "はならないので、1 に届きません。",
     "figures": [],
     "note": "異常スコアの高い順の上位 K 件のうち、本当に異常だった行の割"
             "合。0 から 1。",
     "fits": [{"role": "predict", "kinds": ["anomaly"], "sources": ["few"]}]},
    {"value": "recall_at_k", "label": metric_label("recall_at_k", "大きいほど良い"),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "ceiling": "正解のアイテムが K 件より多い問いでは、上位 K 件に正解の"
                "アイテムの全ては入りきらないので、1 に届きません。",
     "figures": [],
     "note": "正解のアイテムのうち、上位 K 件に入った割合。0 から 1。",
     "fits": [{"role": "rank"}]},
    {"value": "ndcg", "label": metric_label("ndcg", "大きいほど良い"),
     "better": "higher",
     "range": {"low": 0, "high": 1},
     "figures": [],
     "note": "正解のアイテムを上に並べられたかを、下の順位ほど軽く数えた"
             "値。0 から 1 で、1 は理想の並び。",
     "fits": [{"role": "rank"}]},
    {"value": "silhouette", "label": metric_label(
         "silhouette", "大きいほど良い"
     ),
     "better": "higher",
     "range": {"low": -1, "high": 1},
     "figures": [],
     "note": "グループのまとまりの良さ。-1 から 1。",
     "fits": [{"role": "group"}]},
    {"value": "qini", "label": metric_label("qini", "大きいほど良い"),
     "better": "higher",
     "range": {"low": None, "high": None},
     "figures": ["qini_curve"],
     "note": "効果の見積もりが高い順に並べたときの並びの良さ。1 は理想の"
             "並び、0 は無作為に配る場合と同じ。",
     "fits": [{"role": "effect", "policy": False, "varied": ["treat"]}]},
    {"value": "other", "label": "その他 (名前と、大きいほど良いか小さい"
     "ほど良いかを書く)", "better": None, "note": None, "fits": [{}]},
]

# 同じ値の行で意味の文が違う指標の, どの行にも当てはまる意味の文.
# 問題の設定から行が 1 つに決まらないときに使う (metric_note)
METRIC_SHARED_NOTES = {
    "loss": "学習で小さくしていく値。何を数えるかは役割とモデルで"
            "変わります。",
    "rmse": "予測と正解の差の 2 乗の平均の平方根。大きく外した所ほど重く"
            "数えます。予測する値と同じ単位。",
}

# 最良を選ぶ指標の表 (METRICS) に行は無いが, テンプレートか ML-Inference の検索の
# 推論パッケージ (ndcg_at_k) が評価に書く指標の意味の文 (METRIC_NAMES にある
# 名前). wer は文の出力の部品が, relative_l2 は数値の配列の部品が判定の表に
# 参考として書く. 選べない指標なので合う課題は持たない
METRIC_EXTRA_NOTES = {
    "ari": "作り直したグループとの一致度。1 は同じグループ、0 は偶然と"
           "同じ。",
    "ari_min": "作り直したグループとの一致度。1 は同じグループ、0 は偶然"
               "と同じ。",
    "ndcg_at_k": "上位 K 件で正解の写真を上の順位に並べられたかを、下の"
                 "順位ほど軽く数えた値の、問いごとの平均。0 から 1 で、1 は"
                 "理想の並び。",
    "uplift_at_k": "効果の見積もりの高い順の上位 K 割の行での、処置群と"
                   "対照群の結果の平均の差。",
    "presentation_auc": "1 回の提示ごとに AUC を求めて平均した値。AUC は"
                        "ユーザーが選んだアイテムと表示だけだったアイテムの"
                        "全ての組のうち、モデルの点数が選んだアイテムの方で"
                        "高い組の割合 (同じ点数は 0.5 と数える)。0 から 1 "
                        "で、0.5 は無作為な並びと同じ。",
    "order_cost": "選んだ発注の数で出た損の合計。足りなかった数に品切れ 1 "
                  "個あたりの損を掛けた分と、余った数に売れ残り 1 個あたり"
                  "の損を掛けた分を足す。",
    "wer": "出した文を正解の文に直すのに要る単語の挿入、削除、置き換えの数"
           "を、正解の単語の数で割った値。単語は空白で区切ったもの。",
    "relative_l2": "1 件ごとに、予測と正解の差の L2 ノルムを正解の L2 ノルム"
                   "で割り、件で平均した値。0 から大きく離れた値 (絶対温度"
                   "など) では、予測が大きく外れていても、この値は小さく"
                   "なります。",
}

# METRIC_EXTRA_NOTES の指標の取りうる範囲 (METRICS の range と同じ形.
# 結果を読む画面が, 選べる指標と同じく表から範囲を引くため)
METRIC_EXTRA_RANGES = {
    "ari": {"low": None, "high": 1}, "ari_min": {"low": None, "high": 1},
    "ndcg_at_k": {"low": 0, "high": 1},
    "uplift_at_k": {"low": None, "high": None},
    "presentation_auc": {"low": 0, "high": 1},
    "order_cost": {"low": 0, "high": None},
    "wer": {"low": 0, "high": None},
    "relative_l2": {"low": 0, "high": None},
}

# METRIC_EXTRA_NOTES の指標の良い向き (higher か lower). 評価の better に
# 書く向きと同じ (結果を読む画面が, 選べる指標と同じく表から向きを添える
# ため). wer と relative_l2 は better を持たない判定の表にだけ書くが, 画面が
# 同じく向きを引けるように持つ
METRIC_EXTRA_BETTER = {
    "ari": "higher", "ari_min": "higher", "ndcg_at_k": "higher",
    "uplift_at_k": "higher", "presentation_auc": "higher",
    "order_cost": "lower", "wer": "lower", "relative_l2": "lower",
}

# 今のやり方をデータで書く種類 (action.current の type). 欄 (fields) は
# 意思決定の型の欄と同じ形, decisions は使える意思決定の型
BASELINE_TYPES = [
    {"value": "lag", "label": "k 期前と同じ (前の週の同じ曜日なら 7)",
     "decisions": ["quantity", "none"],
     "fields": [{"key": "periods", "label": "期の数 k (1 以上の整数)",
                 "required": True}]},
    {"value": "mean", "label": "直前の k 期の平均",
     "decisions": ["quantity", "none"],
     "fields": [{"key": "periods", "label": "期の数 k (1 以上の整数)",
                 "required": True}]},
    {"value": "column", "label": "今のやり方の値の列 (置いた量、行動したか)",
     "decisions": ["quantity", "select", "triage"],
     "fields": [{"key": "column", "label": "今のやり方の値の列",
                 "required": True}]},
]

# データの分析の分割のしかたの名前 (handoff の data.split. ML-EDA の split の
# method). 持ち主は ML-EDA の SPLIT_METHOD_NAMES. ML-Quest の中心は ML-EDA に
# 依存しないのでコピーを置き, ML-EDA を入れた環境のテストで同じことを確かめる
SPLIT_NAMES = {
    "random": "無作為",
    "stratified": "層化",
    "time": "時刻の順",
    "group": "グループごと",
    "group_time": "グループと時刻の組",
    "stratified_group": "グループの層化",
    "given": "列に書いた分け方",
    "none": "分けない",
}

# 受け渡しのデータの分析の分割 (選択肢の名前は SPLIT_NAMES に説明を添えたもの).
# grouped は相手をまとめる列の同じ値を同じ分割に入れるか
SPLITS = [
    {"value": "time",
     "label": f"{SPLIT_NAMES['time']} (後ろの期間を検証用とテスト用に)",
     "grouped": False},
    {"value": "group",
     "label": f"{SPLIT_NAMES['group']} (同じグループの行は同じ分割に)",
     "grouped": True},
    {"value": "random", "label": SPLIT_NAMES["random"], "grouped": False},
    {"value": "stratified",
     "label": f"{SPLIT_NAMES['stratified']} (クラスの割合をそろえて無作為に)",
     "grouped": False},
    {"value": "group_time",
     "label": f"{SPLIT_NAMES['group_time']} (後から現れたグループを検証用と"
              "テスト用に)",
     "grouped": True},
    {"value": "stratified_group",
     "label": f"{SPLIT_NAMES['stratified_group']} (同じグループの行は同じ分割に、"
              "クラスの割合をそろえて。分類だけ)",
     "grouped": True},
    {"value": "given",
     "label": f"{SPLIT_NAMES['given']} (train、valid、test などの値のとおりに)",
     "grouped": False},
    {"value": "none", "label": f"{SPLIT_NAMES['none']} (全て学習用)",
     "grouped": False},
]

# バージョン 1 のファイルで書ける指標
V1_METRICS = ["accuracy", "loss", "mae", "rmse"]

# 問いの並び (上から順)
QUESTIONS: list[dict[str, Any]] = [
    # 1. 課題 (kind_texts は課題の種類ごとに替える題と説明)
    {"id": "issue.kind", "section": 1, "kind": "choice", "required": False,
     "ask_when": [{"id": "action.what", "filled": False}],
     "choices": ISSUE_KINDS, "title": "何をする課題ですか",
     "help": ""},
    {"id": "issue.owner", "section": 1, "kind": "text", "required": True,
     "when": DECIDES, "title": "誰の課題ですか",
     "help": "人か部署の名前を書きます。"},
    {"id": "issue.pain", "section": 1, "kind": "text", "required": True,
     "title": "何に困っていますか",
     "help": "機械学習の言葉ではなく、課題の言葉で書きます。",
     # 説明はどの種類でも同じなので, 題だけを替える
     "kind_texts": {
         "build": {"title": "何を作りたいですか"},
         "learn": {"title": "何を知りたいですか"}}},
    {"id": "issue.current", "section": 1, "kind": "text", "required": True,
     "when": DECIDES, "title": "今はどうしていますか",
     "help": ""},

    # 2. 指標
    {"id": "issue.kpi.name", "section": 2, "kind": "text",
     "required": True, "when": DECIDES,
     "title": "何が変われば解けたと言えますか",
     "help": "課題の側の数字の名前を書きます。"},
    {"id": "issue.kpi.unit", "section": 2, "kind": "text",
     "required": False, "when": DECIDES,
     "title": "その数字の単位は何ですか",
     "help": ""},
    {"id": "issue.kpi.better", "section": 2, "kind": "choice",
     "required": True, "when": DECIDES,
     "title": "小さいほど良いですか、大きいほど良いですか",
     "choices": [{"value": "lower", "label": "小さいほど良い"},
                 {"value": "higher", "label": "大きいほど良い"}],
     "help": ""},
    {"id": "issue.kpi.current", "section": 2, "kind": "number",
     "required": False, "when": DECIDES,
     "title": "今の値はいくつですか (分かれば)",
     "help": ""},
    {"id": "issue.kpi.target", "section": 2, "kind": "number",
     "required": False, "when": DECIDES,
     "title": "目指す値はいくつですか (分かれば)",
     "help": ""},
    {"id": "issue.guard.name", "section": 2, "kind": "text",
     "required": False, "when": GUARD_ASKED,
     "title": "引き換えに悪くしてはいけない数字はありますか (ガードレール指標)",
     "help": "良くしたい数字と引き換えに悪くなりうる数字を書きます。"},
    {"id": "issue.guard.unit", "section": 2, "kind": "text",
     "required": False, "when": HAS_GUARD, "title": "その数字の単位は何ですか",
     "help": ""},
    {"id": "issue.guard.better", "section": 2, "kind": "choice",
     "required": True, "when": HAS_GUARD,
     "title": "ガードレール指標は小さいほど良いですか、大きいほど良いですか",
     "choices": [{"value": "lower", "label": "小さいほど良い"},
                 {"value": "higher", "label": "大きいほど良い"}],
     "help": ""},
    {"id": "issue.guard.line", "section": 2, "kind": "number",
     "required": True, "when": HAS_GUARD,
     "title": "どこまでなら許せますか (しきい値)",
     "help": "割ったら失敗とみなす値を書きます。"},
    {"id": "issue.guard.measure", "section": 2, "kind": "text",
     "required": False, "when": HAS_GUARD, "title": "どう測りますか",
     "help": "試すときも使い始めた後も、同じ測り方にします。"},

    # 3. 分解
    {"id": "decomposition", "section": 3, "kind": "levers",
     "required": True, "when": DECIDES,
     "title": "課題を生んでいる要因と、施策は何ですか",
     "help": "要因ごとに施策を書き、機械学習で手伝うかを選びます。"},

    # 4. 決めること (機械学習を使うかに関わらず, 課題を解くために決めること)
    {"id": "action.what", "section": 4, "kind": "text", "required": True,
     "when": DECIDES,
     "title": "課題を解くために、何を決めますか",
     "help": "予測ではなく、予測を使って決めることを書きます。"},
    {"id": "action.who", "section": 4, "kind": "text", "required": True,
     "when": DECIDES,
     "title": "誰が決めますか",
     "help": ""},
    {"id": "action.when", "section": 4, "kind": "text", "required": True,
     "when": DECIDES,
     "title": "いつ決めますか",
     "help": ""},

    # 5. 作るもの
    {"id": "ml.use", "section": 5, "kind": "boolean", "required": True,
     "title": "機械学習を使いますか",
     "help": "分解した手のうち、機械学習か、式を解く計算に任せたいものがある"
             "なら「はい」です。配分やルートを最適にしたいときと、方程式を解き"
             "たいときも「はい」を選びます。使うものと式を書けば、解くための"
             "コードを書き出せます。「いいえ」はルールや集計、今のやり方の"
             "改善で足りると分かっているときの答えです。今のやり方で足りるか"
             "を確かめたいなら「はい」と答え、今のやり方の答えを比べる相手と"
             "して入れてください。比べられる課題では、学習・評価の段階で今の"
             "やり方とも比べます。",
     "kind_texts": {
         "build": {
             "help": "作りたいものに、ルールや計算では作れない所や、速さや"
                     "精度が足りない所があるなら「はい」です。方程式を解く、動"
                     "かし方や配置を最適にするなど、式を解いて答えを求めるとき"
                     "も「はい」を選びます。使うものと式を書けば、解くための"
                     "コードを書き出せます。「いいえ」は今あるルールや計算だ"
                     "けで、必要な速さと精度を満たせると分かっているときの答え"
                     "です。"},
         "learn": {
             "help": "知りたいことが、集計やグラフだけでは分からないなら"
                     "「はい」です。測った記録から、方程式の中の数を求めたいと"
                     "きも「はい」を選びます。使うものと式を書けば、求めるため"
                     "のコードを書き出せます。「いいえ」は集計やグラフで足り"
                     "ると分かっているときの答えです。"}}},
    {"id": "ml.reason", "section": 5, "kind": "text", "required": True,
     "when": NO_ML, "title": "そう決めた理由は何ですか",
     "help": "機械学習を使わない理由と、代わりに何をするか。要約の文に"
             "「機械学習は使わない」と並べて残します。例: 種類を選ぶ欄と"
             "担当の表で決まる。受付で種類を聞けばよい。最適化や方程式はこの"
             "アプリで式を書いて解くこともできます。その場合は、「機械学習を使"
             "いますか」で「はい」を選びます。"},
    {"id": f"{PART}.keeps", "section": 5, "kind": "choices",
     "required": True, "when": USES_ML, "choices": KEEPS,
     "title": "何が手元に残れば、次に進めますか",
     "help": "最後に成果物を全て選びます。"},
    {"id": f"{PART}.receives", "section": 5, "kind": "text",
     "required": False, "when": USES_ML, "ask_when": UNSETTLED,
     "title": "何を受け取りますか",
     "help": "使うときにモデルへ渡すものを書きます。"},
    {"id": f"{PART}.what", "section": 5, "kind": "text", "required": True,
     "when": USES_ML, "title": "何を出させますか",
     "help": "4 の節で決めることのために、何が分かればよいかを書きます。",
     "kind_texts": {
         "build": {
             "help": "作りたいもののうち、機械学習が出すものを書きます。"},
         "learn": {
             "help": "知りたいことのために、機械学習に出させるものを書き"
                     "ます。"}}},
    {"id": f"{PART}.materials", "section": 5, "kind": "choices",
     "required": False, "when": USES_ML, "ask_when": UNSETTLED,
     "choices": MATERIALS, "title": "入力データの種類はどれですか",
     "help": "受け取るものの種類を全て選びます。"},
    {"id": f"{PART}.arrival", "section": 5, "kind": "choices",
     "required": False, "when": USES_ML, "choices": ARRIVALS,
     "title": "入力データと答えはどのように届きますか",
     "help": ""},
    {"id": f"{PART}.shapes", "section": 5, "kind": "choices",
     "required": False, "when": USES_ML, "ask_when": UNSETTLED,
     "choices": SHAPES, "title": SHAPES_TITLE,
     "help": "1 回に出すものの形を全て選びます。"},
    {"id": f"{PART}.traits", "section": 5, "kind": "choices",
     "required": False, "when": USES_ML, "choices": TRAITS,
     "title": "出すものに付けたい条件はありますか",
     "help": ""},
    {"id": f"{PART}.clues", "section": 5, "kind": "choices",
     "required": False, "when": USES_ML, "ask_when": UNSETTLED,
     "choices": CLUES, "title": "何を手がかりに学びますか",
     "help": "良し悪しを何で返すかで選びます。"},
    {"id": f"{PART}.role", "section": 5, "kind": "choice", "required": True,
     "when": USES_ML, "choices": ROLES,
     "title": "学習のコードはどのテンプレートから始めますか",
     "help": "合うテンプレートが無くても、良し悪しを式で書けるなら「式で組み立てる」を選びます。"},
    {"id": f"{PART}.movable", "section": 5, "kind": "text",
     "required": False, "when": MOVES, "ask_when": MOVES,
     "title": "変えてよいものと、その範囲は何ですか",
     "help": "変えてよいものとその範囲を、1 行に 1 つ書きます。"},
    {"id": f"{PART}.builds", "section": 5, "kind": "choices",
     "required": False, "when": [USES_ML, OWN_ROLE], "ask_when": [OWN_ROLE],
     "choices": BUILDS, "title": "どう作りますか",
     "help": ""},
    {"id": f"{PART}.unit", "section": 5, "kind": "choice", "required": True,
     "when": TEMPLATED, "choices": UNITS, "title": "1 件の単位は何ですか",
     "help": "モデルが 1 回に受け取るデータの形を選びます。"},
    {"id": f"{PART}.output", "section": 5, "kind": "choice",
     "required": True, "when": TEMPLATED, "choices": OUTPUTS,
     "title": "出力の形は何ですか",
     "help": ""},
    {"id": f"{PART}.target.source", "section": 5, "kind": "choice",
     "required": True, "when": TEMPLATED, "choices": TARGET_SOURCES,
     "title": "正解は誰が、いつ、どう確定させますか (正解の出どころ)",
     "help": ""},
    {"id": f"{PART}.target.process.name", "section": 5, "kind": "text",
     "required": True,
     "when": [*TEMPLATED, {"id": f"{PART}.target.source",
                           "equals": "process"}],
     "title": "正解を作る今の処理の名前は何ですか",
     "help": "ツールの名前とバージョンを書きます。"},
    {"id": f"{PART}.target.process.settings", "section": 5, "kind": "text",
     "required": False,
     "when": [*TEMPLATED, {"id": f"{PART}.target.source",
                           "equals": "process"}],
     "title": "その処理の設定は何ですか",
     "help": ""},
    {"id": f"{PART}.method", "section": 5, "kind": "choice",
     "required": True, "when": TEMPLATED, "choices": METHODS,
     "title": "どう作りますか (作り方)",
     "help": f"学習済みのモデルを使うなら、{BASED_TEXT}のどれかを選びます。"},
    {"id": f"{PART}.target.kind", "section": 5, "kind": "choice",
     "required": True,
     "when": [USES_ML, {"id": f"{PART}.role",
                        "in": ["predict", "generate", "act"]}],
     "choices": TARGET_KINDS, "title": "正解 (出力) の種類は何ですか",
     "help": "正解が 1 件に 1 つの値かクラスなら、入力が画像でも「表の列」です。"},
    {"id": f"{PART}.autonomous", "section": 5, "kind": "boolean",
     "required": False, "when": EFFECT,
     "title": "機械学習が続けて自分で行動を選びますか (方策)",
     "help": "観測を見て行動を次々に決めるなら「はい」です。"},
    {"id": f"{PART}.collect", "section": 5, "kind": "choice",
     "required": False, "when": EFFECT, "ask_when": AUTONOMOUS,
     "choices": COLLECTS,
     "title": "行動の結果のデータはどう集めますか",
     "help": ""},
    {"id": f"{PART}.varied", "section": 5, "kind": "choice",
     "required": False, "when": LOGGED, "choices": VARIED,
     "title": "記録で変えたのは配ったかですか、値段ですか",
     "help": ""},
    {"id": f"{PART}.simulator", "section": 5, "kind": "choice",
     "required": True,
     "when": [*EFFECT, {"id": f"{PART}.collect", "equals": "simulator"}],
     "choices": SIMULATORS, "title": "どのシミュレータを使いますか",
     "help": "MuJoCo の描画には OpenGL が必要です。"},
    {"id": f"{PART}.env_id", "section": 5, "kind": "text",
     "required": False,
     "when": [*AUTONOMOUS, {"none": [{"id": f"{PART}.collect",
                                      "equals": "log"}]}],
     "title": "Gymnasium の環境の登録名は何ですか (あれば)",
     "help": "自分で作る環境なら空のままにします。"},
    {"id": f"{PART}.ros2", "section": 5, "kind": "boolean",
     "required": False, "when": AUTONOMOUS,
     "title": "機械を ROS2 で動かしますか",
     "help": "ROS2 は公式の手順で先に入れます。"},
    {"id": "data.source", "section": 5, "kind": "source",
     "required": False, "when": USES_ML, "title": "手元のデータはどこにありますか",
     "help": "元のファイルは変えません。"},
    {"id": SETS, "section": 5, "kind": "choice", "required": False,
     "when": [USES_ML, {"id": "data.reading.sets.files", "filled": True},
              {"id": "data.reading.sets.settled", "filled": False},
              {"any": [COMPOSED[1],
                       {"all": [*ASKED_ARRAYS, *CROSSED_ARRAYS,
                                {"id": "data.reading.sets.unsure",
                                 "filled": False}]}]}],
     "choices": [{"value": "kinds", "label": "名前の違う配列を集めて 1 件"},
                 {"value": "swapped", "label": "もう一方の名前で集めて 1 件",
                  "when": [{"id": "data.reading.sets.readings.1.names",
                            "filled": True}]},
                 {"value": "single", "label": "1 つのファイルが 1 件",
                  "when": [COMPOSED[1], {"id": "data.reading.sets.table",
                                         "filled": False}]},
                 {"value": "table", "label": "初めの配列だけを表として読む",
                  "when": [{"id": "data.reading.sets.table.columns",
                            "filled": True}]}],
     "title": SETS_TITLE,
     "help": "1 件に 2 種類以上の配列を使うなら、種類の名前が並んだものを選びます。"},
    # 選択肢は入れたデータの配列の名前 (worded が入れる)
    {"id": SOUGHT, "section": 5, "kind": "choice", "required": False,
     "when": [USES_ML, {"id": "data.reading.sets.way",
                        "in": ["kinds", "swapped"]},
              {"any": [{"id": "data.reading.sets.readings.0.names.1",
                        "filled": True},
                       {"all": [COMPOSED[1], {
                           "id": "data.reading.sets.numbers.0", "filled": True
                       }]}]},
              {"any": [COMPOSED[1], {"all": ASKED_ARRAYS}]}],
     "choices": [], "title": SOUGHT_TITLE,
     "help": "学習で正解にする配列を選びます。",
     "own_texts": {
         "help": "学習で正解にする配列を選びます。"}},
    # 選択肢は画像などと一緒に置いた表の列 (worded が入れる)
    {"id": SOUGHT_COLUMN, "section": 5, "kind": "choice", "required": False,
     "when": JOINED, "choices": [], "title": SOUGHT_COLUMN_TITLE,
     "help": "1 つの列か配列を求める課題でなければ、空のままにします。"},
    {"id": JOINED_COLUMNS, "section": 5, "kind": "columns",
     "required": False,
     "when": [{"any": [
         {"all": [*JOINED, {"id": SOUGHT_COLUMN, "filled": True}]},
         {"all": [*COMPOSED, {"goals": 1}, {"beside": 1}, {
             "id": f"{PART}.materials", "has": [*COLUMN_MATERIALS]
         }]}
     ]}],
     "title": "一緒に使う列はどれですか",
     "help": "使うときに分かっている列だけを選びます。"},
    # 選択肢は点群と組にした点ごとの値 (worded が入れる)
    {"id": POINT_GOALS, "section": 5, "kind": "choices", "required": False,
     "when": [*COMPOSED, {"along": 2}], "choices": [],
     "title": POINT_GOALS_TITLE,
     "help": "点ごとに求めたい値を全て選びます。"},
    # 題と選択肢は問題とフォルダに合わせる (worded が入れる)
    {"id": PAIRED, "section": 5, "kind": "choice", "required": False,
     "when": [*COMPOSED, {"paired": 2}], "choices": [],
     **PAIRED_TEXTS["画像の変換"]},
    # 題は何を学ぶかに合わせる (worded が替える)
    {"id": REPLY, "section": 5, "kind": "column", "required": False,
     "when": [*TUNED, {"id": "information.columns", "filled": True}],
     "title": REPLY_TITLES["answers"], "help": ""},
    {"id": REFUSED, "section": 5, "kind": "column", "required": False,
     "when": [*TUNED, {"id": f"{PART}.clues", "has": ["human"]},
              {"id": "information.columns", "filled": True}],
     "title": "選ばれなかった答えの列はどれですか", "help": ""},
    {"id": ASKING, "section": 5, "kind": "columns", "required": False,
     "when": [*TUNED, {"asks": True}],
     "title": "モデルに渡す文の列はどれですか",
     "help": "質問や指示や資料など、答えを書く前に読ませる列を全て選びます。"},
    {"id": BASE_MODEL, "section": 5, "kind": "text", "required": False,
     "when": TUNED, "multiline": False, "title": "元にする言語モデルはどれですか",
     "help": "Hugging Face の名前を書きます。空なら "
             f"{SMALL_MODEL} を使います。"},
    {"id": TEACHER_MODEL, "section": 5, "kind": "text", "required": False,
     "when": [*TUNED, {"id": f"{PART}.clues", "has": ["teacher"]}],
     "multiline": False, "title": "教師にする言語モデルはどれですか",
     "help": "Hugging Face の名前を書きます。空なら "
             f"{LARGE_MODEL} を使います。"},
    {"id": INTEGERS, "section": 5, "kind": "choice", "required": False,
     "when": [*COMPOSED, {"any": [
         {"all": [
             {"any": [{"id": f"data.{place}.integers.guess", "filled": True}
                      for place in ("shapes.target", "reading.sets",
                                    "reading.answer")]},
             {"none": [{"id": SOUGHT_COLUMN, "filled": True}]}
         ]},
         {"all": [{"whole": True}, {
             "id": "data.shapes.array.integers.guess", "filled": True
         }]}
     ]}],
     "choices": [{"value": "classes", "label": "種類の番号"},
                 {"value": "amounts", "label": "大きさに意味のある数"}],
     "title": INTEGERS_TITLE,
     "help": "種類の番号か、大きさに意味のある数かを選びます。"},
    {"id": STACKED, "section": 5, "kind": "choice", "required": False,
     "when": [*COMPOSED, {"id": "data.reading.stacked.even", "equals": True}],
     "choices": [{"value": "times", "label": "はい、時刻の数です"},
                 {"value": "single", "label": "いいえ、違います"}],
     "title": STACKED_TITLE,
     "help": "時刻の順に 1 つの配列に並べたファイルなら「はい」です。"},
    {"id": "information.columns", "section": 5, "kind": "list",
     "required": True, "when": COLUMNS_ASKED, "title": "使えるデータの列はどれですか",
     "help": ""},
    {"id": f"{PART}.rank.user", "section": 5, "kind": "column",
     "required": True, "when": RANK, "title": "ユーザーの列はどれですか",
     "help": "反応したユーザーの列を選びます。"},
    {"id": f"{PART}.rank.item", "section": 5, "kind": "column",
     "required": True, "when": RANK, "title": "アイテムの列はどれですか",
     "help": ""},
    {"id": f"{PART}.rank.time", "section": 5, "kind": "column",
     "required": True, "when": RANK, "title": "反応の時刻の列はどれですか",
     "help": ""},
    {"id": f"{PART}.rank.reaction", "section": 5, "kind": "column",
     "required": False, "when": RANK,
     "title": "反応の強さの列はどれですか (あれば)",
     "help": "0 より大きい行だけを反応とみなします。"},
    {"id": f"{PART}.rank.shown", "section": 5, "kind": "column",
     "required": False, "when": RANK,
     "title": "表示だけのフラグの列はどれですか (あれば)",
     "help": "見せたが選ばれなかった行に true か 1 を入れた列を選びます。"},
    {"id": f"{PART}.rank.presentation", "section": 5, "kind": "column",
     "required": False,
     "when": [*RANK, {"id": f"{PART}.rank.shown", "filled": True}],
     "title": "提示の列はどれですか (あれば)",
     "help": "1 度に見せたアイテムをまとめる ID の列を選びます。"},
    {"id": f"{PART}.rank.k", "section": 5, "kind": "number",
     "required": True, "when": RANK,
     "title": "ユーザーごとに上位何件を並べますか (K)",
     "help": ""},
    {"id": f"{PART}.group.columns", "section": 5, "kind": "columns",
     "required": True, "when": GROUP, "title": "グループ分けに使う列はどれですか",
     "help": "行ごとに違う ID や名前の列は入れません。"},
    {"id": f"{PART}.group.id", "section": 5, "kind": "column",
     "required": False, "when": GROUP, "title": "行を見分ける列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.group.k", "section": 5, "kind": "number",
     "required": True, "when": GROUP,
     "title": "いくつのグループに分けますか",
     "help": "人が見分けて扱える数にします。"},
    {"id": f"{PART}.group.stability", "section": 5, "kind": "choice",
     "required": True, "when": GROUP, "choices": GROUP_STABILITIES,
     "title": "グループの安定性はどう作り直して数えますか",
     "help": ""},
    {"id": f"{PART}.anomaly.label", "section": 5, "kind": "column",
     "required": True,
     "when": [*ANOMALY, {"id": f"{PART}.target.source", "equals": "few"}],
     "title": "異常の正解の列はどれですか",
     "help": "異常の行に 1、正常の行に 0 が入った列を選びます。"},
    {"id": f"{PART}.anomaly.id", "section": 5, "kind": "column",
     "required": False, "when": ANOMALY,
     "title": "行の id の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.anomaly.columns", "section": 5, "kind": "columns",
     "required": True, "when": ANOMALY,
     "title": "異常スコアを出すのに使う列はどれですか",
     "help": "正常の値の組み合わせから外れたかを見るのに使う列を選びます。"},
    {"id": f"{PART}.anomaly.score", "section": 5, "kind": "choice",
     "required": True, "when": ANOMALY, "choices": ANOMALY_SCORES,
     "title": "異常スコアをどう出しますか",
     "help": ""},
    {"id": f"{PART}.uplift.treatment", "section": 5, "kind": "column",
     "required": True, "when": UPLIFT, "title": "処置の列はどれですか",
     "help": "無作為に配った記録を前提にします。"},
    {"id": f"{PART}.uplift.outcome", "section": 5, "kind": "column",
     "required": True, "when": UPLIFT, "title": "結果の列はどれですか",
     "help": ""},
    {"id": f"{PART}.uplift.outcome_kind", "section": 5, "kind": "choice",
     "required": True, "when": UPLIFT, "choices": UPLIFT_OUTCOMES,
     "title": "結果は起きたかですか、量ですか",
     "help": ""},
    {"id": f"{PART}.uplift.id", "section": 5, "kind": "column",
     "required": False, "when": UPLIFT,
     "title": "行の id の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.uplift.columns", "section": 5, "kind": "columns",
     "required": True, "when": UPLIFT,
     "title": "効果の見積もりに使う列はどれですか",
     "help": "配る前に分かっている列だけを選びます。"},
    {"id": f"{PART}.uplift.learner", "section": 5, "kind": "choice",
     "required": False, "when": UPLIFT, "choices": UPLIFT_LEARNERS,
     "title": "効果をどう学びますか (答えなければ 2 つの予測)",
     "help": ""},
    {"id": f"{PART}.price.price", "section": 5, "kind": "column",
     "required": True, "when": PRICE, "title": "値段の列はどれですか",
     "help": "試しに値段を変えた記録を前提にします。"},
    {"id": f"{PART}.price.units", "section": 5, "kind": "column",
     "required": True, "when": PRICE, "title": "販売数の列はどれですか",
     "help": ""},
    {"id": f"{PART}.price.cost", "section": 5, "kind": "column",
     "required": False, "when": PRICE, "title": "原価の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.price.product", "section": 5, "kind": "column",
     "required": False, "when": PRICE, "title": "商品の id の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.price.id", "section": 5, "kind": "column",
     "required": False, "when": PRICE, "title": "行の id の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.price.columns", "section": 5, "kind": "columns",
     "required": True, "when": PRICE,
     "title": "売れ行きの予測に使う列はどれですか (値段の列の他)",
     "help": "値段を決める前に分かっている列だけを選びます。"},
    {"id": f"{PART}.demand.product", "section": 5, "kind": "column",
     "required": True, "when": DEMAND, "title": "商品の id の列はどれですか",
     "help": ""},
    {"id": f"{PART}.demand.date", "section": 5, "kind": "column",
     "required": True, "when": DEMAND, "title": "日付の列はどれですか",
     "help": "1 日に 1 行の記録になっている日付の列を選びます。"},
    {"id": f"{PART}.demand.units", "section": 5, "kind": "column",
     "required": True, "when": DEMAND, "title": "日ごとの販売数の列はどれですか",
     "help": "売れなかった日も販売数を 0 にして行を書きます。"},
    {"id": f"{PART}.demand.stock", "section": 5, "kind": "column",
     "required": False, "when": DEMAND, "title": "在庫の数の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.demand.id", "section": 5, "kind": "column",
     "required": False, "when": DEMAND, "title": "行の id の列はどれですか (あれば)",
     "help": ""},
    {"id": f"{PART}.demand.columns", "section": 5, "kind": "columns",
     "required": False, "when": DEMAND,
     "title": "需要の予測に使う商品の特徴の列はどれですか (あれば)",
     "help": "発注を決める前に分かっている列だけを選びます。"},
    {"id": f"{PART}.demand.horizon", "section": 5, "kind": "number",
     "required": False, "when": DEMAND,
     "title": "何日先までの需要の合計を予測しますか (予測期間の日数)",
     "help": "発注してから、次の発注の分が届くまでの日数です。"},
    {"id": f"{PART}.demand.levels", "section": 5, "kind": "numbers",
     "required": False, "when": DEMAND,
     "title": "学ぶ分位点の水準は何ですか",
     "help": "0 より大きく 1 より小さい数を並べます。"},
    {"id": f"{PART}.task", "section": 5, "kind": "choice", "required": True,
     "when": COLUMN_TARGET, "choices": TASKS, "title": "どの種類の問題ですか",
     "help": ""},
    {"id": AHEAD, "section": 5, "kind": "number", "required": False,
     "when": [USES_ML, {"id": "data.loader", "in": [DEMONSTRATION_LOADER]},
              {"any": [
                  {"all": [{"id": f"{PART}.role", "equals": "predict"},
                           {"id": f"{PART}.clues", "has": ["human"]}]},
                  # 表の記録では, 何歩先までかを式に書ける
                  {"all": [*COMPOSED, {"id": "data.demonstrations.cameras",
                                       "filled": True}]}
              ]}],
     "title": AHEAD_TITLE,
     "help": "まとめて出すと、動きが滑らかにつながりやすくなります。"},
    {"id": FRAMES, "section": 5, "kind": "number", "required": False,
     "when": [*COMPOSED, {"id": f"{PART}.clues", "has": ["human"]},
              {"id": "data.loader", "in": [DEMONSTRATION_LOADER]},
              {"id": "data.demonstrations.cameras", "filled": True}],
     "title": FRAMES_TITLE,
     "help": "写真に動いているものが写るなら 2 枚以上にします。"},
    {"id": GOAL, "section": 5, "kind": "column", "required": False,
     "when": [*COMPOSED, {"id": f"{PART}.clues", "has": ["human"]},
              {"id": "data.loader", "in": [DEMONSTRATION_LOADER]},
              {"id": "data.demonstrations.cameras", "filled": True}],
     "title": GOAL_TITLE,
     "help": "今の写真だけでは目標が分からない作業で答えます。"},
    {"id": PAST, "section": 5, "kind": "number", "required": False,
     "when": [*COMPOSED, {"id": f"{PART}.clues", "has": ["human"]},
              {"id": "data.loader", "in": [DEMONSTRATION_LOADER]},
              {"id": "data.demonstrations.state", "filled": True}],
     # まとめて動かす使い方では, 渡しても良くならなかった
     "ask_when": [{"any": [{"id": AHEAD, "filled": False},
                           {"id": AHEAD, "equals": 1}]}],
     "title": PAST_TITLE,
     "help": "すぐに消える値の後で動きを変える作業で答えます。"},
    {"id": f"{PART}.target.column", "section": 5, "kind": "column",
     "required": True,
     "when": ONE_COLUMN_TARGET, "title": "目的変数はどれですか",
     "help": "予測する値の列を選びます。"},
    {"id": f"{PART}.target.extra", "section": 5, "kind": "columns",
     "required": False,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task",
                               "in": ["regression", "forecasting"]}],
     "title": "目的変数の他にも、まとめて予測する列はありますか",
     "help": "1 つのモデルでまとめて予測する列を選びます。"},
    {"id": f"{PART}.target.frame", "section": 5, "kind": "choice",
     "required": True, "when": POSITION_TARGET, "choices": COORDINATE_FRAMES,
     "title": "座標はどの座標系で書かれていますか",
     "help": "正解の座標を書いた座標系を選びます。"},
    {"id": f"{PART}.group_column", "section": 5, "kind": "column",
     "required": False, "when": COLUMN_TARGET,
     "ask_when": [{"none": CONTENT_FILES}],
     "title": "同じ相手の行をまとめる列はどれですか (分割をまたがせない)",
     "help": "学習と確認に同じ相手が入らないように分ける列を選びます。"},
    {"id": f"{PART}.positive", "section": 5, "kind": "text",
     "required": False,
     "when": [*COLUMN_TARGET,
              {"id": f"{PART}.task", "equals": "classification"}],
     # 作る課題と知る課題でも流れで聞く (答えると, 見逃しと空振りの数が
     # 学習・評価の結果に出るため)
     "ask_when": [{"any": [
         BUILDS_OR_LEARNS,
         {"id": "action.decision.type", "filled": False},
         {"id": "action.decision.type", "in": ["select", "triage"]},
     ]}],
     "title": "陽性クラスはどれですか (2 クラスの分類で行動を決める場合)",
     "help": "行動の対象になるクラスを書きます。",
     "kind_texts": {kind: {
         "title": "陽性クラスはどれですか (2 クラスの分類の場合)",
         "help": "見つけたい方のクラスを書きます。"}
         for kind in KINDS_WITHOUT_DECISION}},
    {"id": f"{PART}.time_column", "section": 5, "kind": "column",
     "required": True,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task", "equals": "forecasting"}],
     "title": "時刻の列はどれですか", "help": ""},
    {"id": f"{PART}.split_time_column", "section": 5, "kind": "column",
     "required": False,
     "when": [*COLUMN_TARGET,
              {"id": f"{PART}.task",
               "in": ["classification", "regression"]}],
     "ask_when": [{"none": CONTENT_FILES}],
     "title": "時刻の順で分けて確かめるなら、その時刻の列はどれですか",
     "help": "過去から先を当てる課題で答えます。"},
    {"id": f"{PART}.series_by", "section": 5, "kind": "columns",
     "required": False,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task", "equals": "forecasting"}],
     "title": "系列を分ける列はどれですか (複数の系列が並ぶ場合)",
     "help": ""},
    {"id": f"{PART}.available_lag", "section": 5, "kind": "number",
     "required": True,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task", "equals": "forecasting"}],
     "kind_texts": {kind: {
         "title": "予測の時点で、目的の値は何期前の分まで分かっていますか",
         "help": "予測の時点で値が確定している期のうち、最も新しいものが"
                 "何期前かを答えます。"}
         for kind in KINDS_WITHOUT_DECISION},
     "title": "決める時点 (4 の「いつ決めますか」) で、目的の値は何期前の"
              "分まで分かっていますか",
     "help": "決める時点で値が確定している期のうち、最も新しいものが"
             "何期前かを答えます。"},
    {"id": f"{PART}.horizon", "section": 5, "kind": "number",
     "required": True,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task", "equals": "forecasting"}],
     "title": "何期先を予測しますか",
     "help": "時刻の列の 1 つ分を 1 期として数えます。"},
    {"id": f"{PART}.horizon_mode", "section": 5, "kind": "choice",
     "required": False, "choices": HORIZON_MODES,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task", "equals": "forecasting"}],
     "title": "N 期先だけを当てますか、1〜N 期先を全て当てますか",
     "help": "N は「何期先を予測しますか」の答えです。"},
    {"id": f"{PART}.compose.names", "section": 5, "kind": "text",
     "required": True, "when": COMPOSED, "examples": NAME_SAMPLES,
     "title": "式で使うものは何ですか",
     "help": "1 行に 1 つ、「名前: 値や範囲」か「名前 = 式」の形で書きます。範囲か"
             "ら取る座標は「x, t: 0..1」と書きます。波や音のように、範囲の中で値"
             "が何度も上下するなら、「x: 0..10, 20 回上下」のように、およその回"
             "数も書きます (山と谷の 1 組で 1 回)。決まっている値は「D: 0.1」、"
             "いくつも並べるときは「cost: 3, 5, 8」と書きます。"
             "求める値は「p: 求める 8 x 2, -3..3」 (8 行 2 列の値を、-3 から 3 "
             "の範囲で求める) と書きます。1 つの数なら、「k: 求める, 0..5」の"
             "ように個数を書きません。1 つずつ違う範囲で求めるなら、「最小: 15"
             "0, 100, 50」と「最大: 600, 400, 200」の行を足して、「p: 求める 2"
             "4 x 3, 最小..最大」と書きます (並べた数は、最後の 3 列に合わせま"
             "す)。位相の復元や、重ならない配置のように、始め方で答えが変わる課"
             "題では、「x: 求める 32, 複素数, 始め 16 通り」と書きます。始めの"
             "値を変えて 16 通りを同時に解き、一番良い答えを残します。学習の時"
             "間は、多くの課題で 2〜5 倍になります。計算の重い課題では、10 倍を"
             "超えることもあります。細かい谷がたくさんある式では、「x: 求める 10"
             ", -5..5, 試しながら探す」と書くと、勾配を使わずに範囲の中を試し、"
             "一番深い谷を探します。位置合わせや、測った値の補正のように、おお"
             "よその答えが入れたデータにあるなら、「場所: 求める 件ごと x 2, "
             "始め cat(東, 北, dim=1)」のように、データの列や式を始めの値に書"
             "きます (東と北は入れた表の列です。モデルを学習する課題では使え"
             "ません)。データから計算した途中の量や、繰り返しで計算した値の名前"
             "も書けます。"
             "画像 1 枚ごとの潜在変数のように、データの 1 件ごとに求める"
             "値は「z: 求める 件ごと 16」(1 件に 16 個) と書き、件の数は書きま"
             "せん。材質や地点のように、入れた表の文字の列の種類ごとに求める値"
             "は「摩擦係数: 求める 材質ごと, 0..2」と書き、式では 摩擦係数[材"
             "質] と書きます。"
             "並べる順番は「道順: 求める 順列 8」、いくつかの中の 1 つを"
             "選ぶなら「担当: 求める 6, 3 択」、するかしないかは「積む: 求める"
             " 20, 0/1」、個数は「n: 求める 5, 整数, 0..10」と書きます。順番と"
             "選択の値は 0 から数えた番号です。数の代わりに「順列 [倉庫, 駅, "
             "港]」「選択 [佐藤, 鈴木, 田中]」のように名前を並べると、答えの表"
             "の番号の横に、その名前が出ます。モデルは「u: モ"
             "デル x, t -> 1」 (x と t を受け取り、1 つの数を出す) と書きます。"
             "複素数の波や画像をそのまま渡すモデルは「G: モデル 複素数 波 -> 1」"
             "と書きます。複素数のまま計算すると学習に 3〜4 倍の時間がかかり、実部と虚部"
             "を分けて渡す方が誤差の小さくなる課題もあります。流れや熱のように、"
             "格子に並ぶ場から別の場を当てるモデル (作用素学習、neural "
             "operator) で、格子の端が反対の端につながる (周期境界) なら、"
             "「G: モデル 初めの場 -> 1 x 64, 端がつながる」と書きます。大きさ"
             "はチャンネル、格子の順 (1 x 64、3 x 32 x 32) で、学習と違う細かさ"
             "の格子も受け取れます。どのマスも、近くのマスだけを見る同じ規則で"
             "決まる課題 (セルオートマトンや、熱や波の伝わり方など) なら、「R:"
             " モデル 8 x 16 x 16 -> 8 x 16 x 16, 1 マス先まで」と書きます。ロ"
             "ボットの動きのように、続けて記録した行が並ぶ表では、次の行の値を"
             "「次の位置: 位置 の次の行, 回 ごと」(回の列の番号が同じ行の中で並"
             "べる) と書きます。「位置 の 3 行前」「力 の 0..9 行先」(10 行分を "
             "1 件に並べる) とも書け、回の列が無ければ「, 時刻 で区切る」と書き"
             "ます。計算して作る量は"
             "「f = d(u, x)」 (u を x で微分)、繰り返して進める量は「pos: "
             "50 回, 始め 0, 次 pos + dt * vel[step]」と書きます。step は今の回"
             "数 (0 から) で、vel[step] は 50 個並べた vel の 1 回分です。最後の"
             "時刻の値は式の中で pos[-1] と書きます。方程式の課題で、始めの状"
             "態と端の条件から先の様子を計算するだけなら、モデルは要りません。場"
             "所を格子に分け、マスの値を繰り返しで時刻の順に進めます (見本の"
             "「場」)。分からない係数を測った値から求めるときも、係数を「求め"
             "る」にして同じ形で書けます。形が複雑で格子に切れないとき、始めの"
             "状態が分からず測った点しか無いとき、答えを座標の式として使いたい"
             "ときは、「u: モデル x, t -> 1」と書いて、方程式を満たすように学習"
             "します。更新のたびに引き直す乱数は「e = normal(32)」のように「=」"
             "で書きます (モデルに入れて、平均を小さくするときなど)。1 度だけ引い"
             "て使い続ける乱数は「e: normal(32)」のように「:」で書きます (隠し"
             "た正解や、測り方の表など)。progress は学習の間に"
             " 0 から 1 に進む数です。「β = progress」のように、少しずつ強くし"
             "たい重みに使います。測った値に合う式を形から探すなら、「f: 求め"
             "る式 x, z」のように、式が受け取る値の名前を書きます。探すのに 1〜"
             "2 分かかります。短い式も表に残り、そこから選べます。長い式は見"
             "つからないことがあります。手元のデータを入れると、データの名前は書か"
             "なくても式で使えます。画像や音のファイルごとの数 (撮った角度など) は"
             "、フォルダの直下に表 metadata.csv を置き、列 file_name にファイル"
             "の場所、ほかの列に数を書くと、列の名前で使えます。言語モデルの調整"
             "なら、「qa: 文 question に続けて answer」 (問いの列と答えの列。資"
             "料と質問のように問いが 2 つ以上の列に分かれていれば「文 資料, 質"
             "問 に続けて 答え」) か「qa: 会話 messages」 (何往復も"
             "ある会話の列。途中までの発言が別の列なら「会話 prompt に続けて ch"
             "osen」)、「policy: 学習済みのモデル "
             "Qwen/Qwen2.5-0.5B-Instruct, LoRA 8」、「base: policy の調整の前」、"
             "「teacher: 学習済みのモデル …, 固定」と書き、式では "
             "policy(qa, qa_mask) と qa_labels (正解) を使います。画像の特徴を"
             "使う課題なら、「E: 学習済みのモデル facebook/dinov2-small」と書き、式"
             "では E(image) (1 枚ごとに、場所ごとの特徴を並べたもの) を使いま"
             "す。音の特徴なら、「E: 学習済みのモデル ntu-spml/distilhubert」と書き"
             "、式では E(audio) (1 本ごとに、短い時間の刻みごとの特徴を並べたも"
             "の) を使います。どちらも「, 全体」を付けると、1 件に 1 本の特徴に"
             "なります。画像と音のモデルの重みは学習では変えません。変えるな"
             "ら「, LoRA 8」を付けます。文の特徴なら、「T: 学習済みのモデル "
             "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2」と書"
             "き、式では T(説明) (説明は入れたデータの文の列の名前。1 件に 1 "
             "本の特徴) を使います。文のモデルの重みは変えません。画像、音、文の"
             "どのモデルも、「, 層 6」を付けると、最後の層ではなく 6 番目の層の"
             "特徴になります。画像の生成を潜在表現の中で学ぶ課題なら"
             "、公開の VAE を「Enc: 学習済みのモデル madebyollin/taesd, encoder」と"
             "「Dec: 学習済みのモデル madebyollin/taesd, decoder」の 2 行に書き、式"
             "では Enc(image) (画像の潜在表現) と Dec(z) (潜在表現から戻した画"
             "像) を使います。"},
    {"id": f"{PART}.compose.terms", "section": 5, "kind": "text",
     "required": True, "when": COMPOSED, "examples": TERM_SAMPLES,
     "title": "小さくするものと、守る条件は何ですか",
     "help": "1 行に 1 つ、「名前: 式」の形で書きます。「力: sum(f^2)」のような式は"
             "小さくするもの、「方程式: d(u, t) = D * d(u, x, x)」のように =、"
             "<=、>= のある式は守る条件になります。始めや端の値は「始め: u(x, 0)"
             " = sin(pi * x)」のように書きます。大きくしたいものは式の前に"
             " - を付けます。重みは「10 * mse(a, b)」のように、式の先頭に数で"
             "書きます。3 列の値を 1 件ごとに合計するときは「需給: sum(p, "
             "dim=1) = y[:, 0]」のように dim=1 を付けます (付けないと、全ての"
             "件の合計です)。守る条件の重みは初めは書きません。条"
             "件を守らせる強さはほとんどの課題で自動で決まります。学習しても"
             "守れない条件にだけ、「10 * (u <= 1)」のように大きな重みを書きます"
             "。2 つのモデルが競う課題では、式ごとに、学習で更新するモデル"
             "を指定できます。「識別 (C だけ): …」はモデル C だけを更新する"
             "式です。求める式 f は「合わせる: f(x, z) = y」のように、= で測"
             "った値に合わせます。一番短い道を求める計算や、乱数で値段を出す計算"
             "のように、書いた計算の答えを見るだけの課題では、ここは空のままにし"
             "て、次の「結果の確認に使う値は何ですか」に式を書きます。"},
    # 学習の後に見る値の 2 つの問いは, 式の問いのすぐ後に置く. 画面は必須の問い
    # の残る節へ順に移るので, 必須の問いの無い 8 の節に置くと, 問わないまま書き出
    # しへ進み, 学習が終わっても見る値と図が無い
    {"id": f"{PART}.compose.measures", "section": 5, "kind": "text",
     "required": False, "when": COMPOSED, "examples": MEASURE_SAMPLES,
     "title": "結果の確認に使う値は何ですか",
     "help": "学習の後に、答えが合っているかを読む値です。1 行に 1 つ、「相対誤"
             "差 (小さいほど良い): norm(u - exact) / norm(exact)」のように書き"
             "ます。正しい答え exact のように、まだ書いていない名前を使うときは"
             "、「式で使うもの」に「exact = exp(-t) * sin(pi * x)」のような行を"
             "足してください。誤差のように小さいほど良い値には「(小さいほど良"
             "い)」、利益のように大きいほど良い値には「(大きいほど良い)」と書き"
             "ます。どちらも書かない値は値だけを出して、良し悪しは比べませ"
             "ん。最良の値が分かっている課題では、「半径の合計 (大きいほど良"
             "い、最良 1.5): sum(r)」のように添えます。この欄に書かなければ、小"
             "さくするものの値だけで結果を見ます。結果が良すぎるときは、守る条"
             "件の書き忘れを疑ってください。"},
    {"id": f"{PART}.compose.uses", "section": 5, "kind": "text",
     "required": False, "when": COMPOSED, "examples": USE_SAMPLES,
     "title": "学習の後に使う値は何ですか",
     "help": "学習が終わった後に、実際に受け取って使う値です。1 行に 1 つ、「戻"
             "した信号: G(受け)」のように、名前と式を書きます。学習の後に、テス"
             "ト用のデータで計算した画像、波形、数値の表が、実験の「見本」に出"
             "ます。新しいデータ、座標、乱数から計算する値は推論の段階でも計算でき"
             "ます。初めの温度のような 1 件ごとの値と、範囲の座標の両方を使う値は"
             "、「棒の温度: u(cat(始め, x, t, dim=1))」のように書くと、1 件が範囲"
             "全体の図になります。受けた信号や正解と並べて見比べるなら、「戻した"
             "信号 (受け, 送り と並べる): G(受け)」のように添えます。1 件ごとに"
             "求めた値から作った値も、「戻した画像 (image と並べる): D(z)」のように、元の"
             "データと並べられます。ノイズから作る課題では「作った波形: G(normal("
             "件数, 4))」のように、作る数を件数と書きます"
             "。音のファイルを入れた課題では、音になる値を、もとの音や近づけた"
             "相手の音と並べて聞けます。配列やノイズから作る音は「作った音 (音 "
             "16000 Hz): G(z)」のように、サンプリング周波数を添えると聞けます"
             "。式で作った値から元の量を当てる課題では、「推定した向き (電波 を"
             "渡す): A(電波)」のように、使うときに渡すものを書きます。本当に測"
             "った電波を渡すと、向きが出ます。書かなければ、向きを渡して電波を"
             "作る所から計算します。入れた写真や音から作った値なら、「戻した画"
             "像 (ぼけ を画像のファイルで渡す): G(ぼけ)」や「分けた音 (混ざった"
             "音 を音のファイルで渡す): G(混ざった音)」のように、ファイルでも渡"
             "せます"
             "。座標が 3 つの式では、CAD や 3D プリンターのソフトで開ける STL のファ"
             "イルを受け取れます。「表面: f(x, y, z) = 0」は表面だけ、「形: f(x, y"
             ", z) <= 0」は負の側が詰まった立体です (正の側が中なら >= 0)。時刻"
             "で動く形は「形: f(x, y, z, 0.5) <= 0」のように、時刻を決まった数"
             "にします。表の列を座標にした立体と、平面の図を時刻の順に重ねた立"
             "体は「形 (立体): …」と書きます。16 x 16 x 16 のような 3 つの軸を"
             "持つ表やモデルの出力も、「形 (立体、1 マス 2.5): 密度 >= 0.5」のよ"
             "うに、物があるとみなす値の下限と 1 マスの大きさを書くと立体になり"
             "ます。平面の形は「形 (輪郭): f(x, y) <= 0」や「形 (輪郭、1 マス 2"
             ".5): 密度 >= 0.5」と書くと、輪郭の図と、CAD で開ける DXF (図面) の"
             "ファイルになります。寸法のような件ごとの値も受け取るモデルなら、「"
             "部品 (立体): u(cat(寸法, x, y, z, dim=1)) >= 0.5」のように書くと"
             "、件ごとに 1 つずつファイルになります。部品ごとに向きが違うなら、"
             "部品の座標から置いた座標に移す回転の行列を R として、「部品 (立体): "
             "max(abs(einsum('bji,bj->bi', R, cat(x, y, z, dim=1) - 中心)) - "
             "寸法 / 2, dim=1) <= 0」のように、点を逆に回してから書きます"
             "。図面は座標の 1 を 1 mm とみなします。元の値の"
             "単位が m なら、座標か 1 マスの大きさを mm に直してください。台車"
             "が通った場所のような点の並びは「通った道 (道): stack(x, y, dim=1"
             ")」のように書くと、道の形の図でも見られます。モデ"
             "ルを使う課題で書けるのは 1 件ごとに決まる値です。グラフのデータ"
             "では、頂点、辺、グラフのどれかの 1 つごとに決まる値です。全ての"
             "件の平均のような値は上の「結果の確認に使う値」に書きます。モデ"
             "ルの無い課題では、測っていない点での予測や、全ての件の平均も書け"
             "ます。求める値はここに書かなくても表になります。この欄に何を書"
             "いても、学習の結果は変わりません。"},
    # グラフは ML-EDA が同じ網のグラフをまとめて分ける
    {"id": TOGETHER, "section": 5, "kind": "column", "required": False,
     "when": [*COMPOSED, {"id": "data.source", "filled": True},
              {"none": [{"id": "data.loader", "equals": "graph"}]}],
     "title": "どの列の値が同じ件を、まとめて分けますか (分割をまたがせない)",
     "help": "似た件が同じ側に入るように、場面や計算を表す列を選びます。"},
    {"id": f"{PART}.baseline", "section": 5, "kind": "text", "required": True,
     "when": USES_ML, "title": "機械学習を使わない比べる相手は何ですか",
     "own_texts": {
         "title": "比べる相手は何ですか",
         "help": "今のやり方があれば、多くはそれと同じです。"},
     "help": "今のやり方があれば、多くはそれと同じです。"},
    {"id": f"{PART}.consumer", "section": 5, "kind": "choice",
     "required": False, "when": USES_ML, "choices": CONSUMERS,
     "title": "出力を誰が (何が) 使いますか",
     "help": "同じ問題の後ろの段が使うなら、空のままにします。"},
    {"id": f"{PART}.downstream", "section": 5, "kind": "text",
     "required": False, "when": [USES_ML, DOWNSTREAM],
     "title": "下流は何で、出力に何を求めますか",
     "help": "下流の名前を書き、出力に求める形と精度も書きます。"},

    # 6. 使える情報
    {"id": TEXT_COLUMN, "section": 6, "kind": "column",
     "required": True, "when": TABLE_TEXT_INPUT,
     "title": "入力の文の列はどれですか",
     "help": "モデルに読ませる文の列を選びます。"},
    {"id": "information.known", "section": 6, "kind": "columns",
     "required": True, "when": [*COLUMN_TARGET, {"none": CONTENT_DATA}],
     "title": "予測の時点で分かっている列はどれですか",
     "help": "予測の時点で分からない列を入れると、使うときに予測が当たりません。"},
    {"id": "information.unknown", "section": 6, "kind": "columns",
     "required": False, "when": [*COLUMN_TARGET, {"none": CONTENT_FILES}],
     "ask_when": [{"none": CONTENT_DATA}],
     "title": "予測の時点では分からない列はどれですか",
     "help": ""},
    {"id": "information.forbidden", "section": 6, "kind": "columns",
     "required": False, "when": [*COLUMN_TARGET, {"none": CONTENT_FILES}],
     "title": "分かっていても使ってはいけない列はどれですか",
     "help": ""},

    # 7. 損得と制約
    {"id": "action.decision", "section": 7, "kind": "decision",
     "required": True, "when": DECIDED, "choices": DECISION_TYPES,
     "title": "行動の損得と制約は何ですか",
     "help": "人が予測を見て決めるなら「意思決定しない」です。",
     "kind_texts": {kind: {
         "title": "値段や発注の数を決めるのに必要な数値は何ですか",
         "help": "値段の候補か、足りないときと余ったときの損を書きます。"}
         for kind in KINDS_WITHOUT_DECISION}},
    {"id": "action.terms.action", "section": 7, "kind": "text",
     "required": False, "when": TERMS_WHEN,
     "title": "決めた行動を、どう言い表しますか",
     "help": "「を読む」のように、助詞から書きます。"},
    {"id": "action.terms.unit", "section": 7, "kind": "text",
     "required": False, "when": TERMS_WHEN,
     "title": "行動の対象を、何で数えますか",
     "help": ""},
    {"id": "action.terms.loss_unit", "section": 7, "kind": "text",
     "required": False, "when": LOSS_UNIT_WHEN,
     "title": "損得の値は何の単位ですか",
     "help": "",
     # 作る課題と知る課題で聞くのは, 需要の予測と発注だけ
     "kind_texts": {kind: {
         "title": "足りないときの損と余ったときの損の単位は何ですか"}
         for kind in KINDS_WITHOUT_DECISION}},
    {"id": f"{PART}.anomaly.capacity", "section": 7, "kind": "number",
     "required": True, "when": ANOMALY,
     "title": f"{FIELDS['capacity']} (人が 1 回に確認する件数) はいくつ"
              "ですか (ガードレール指標)",
     "help": "1 以上の整数で書きます。",
     "kind_texts": {kind: {
         "title": "異常スコアの高い順に、何件を取り出しますか "
                  f"({METRIC_NAMES['precision_at_k']} の K)"}
         for kind in KINDS_WITHOUT_DECISION}},
    {"id": "action.current", "section": 7, "kind": "baseline",
     "required": False,
     "when": [*COLUMN_TARGET, {"id": "action.decision.type",
                        "in": ["quantity", "select", "triage", "none"]}],
     "ask_when": [{"id": f"{PART}.task", "equals": "forecasting"}],
     "choices": BASELINE_TYPES, "title": "今のやり方をデータでどう書きますか",
     "help": "今のやり方を、データから計算できる形で書きます。",
     # 先の値を当て, 列で書ける問題だけに足す文 ({ahead} は当てる期)
     "ahead_help": "列を選ぶと、{ahead} 期先の行に入っている値と比べます。"
                   "計画の数のように、予測の時点までに決めた値が入っている"
                   "列を選んでください。後から決めた値の列だと、今のやり方の"
                   "ほうが新しい情報を使うので、今のやり方に有利な比べに"
                   "なります。",
     "kind_texts": {kind: {
         "help": "k 期前と同じ値か、直前の k 期の平均で書きます。"}
         for kind in KINDS_WITHOUT_DECISION}},
    {"id": "issue.guard.counted", "section": 7, "kind": "choice",
     "required": False, "when": COUNTABLE_GUARD, "choices": GUARD_COUNTED,
     "title": "ガードレール指標はバックテストで数えられる量の"
              "どれに当たりますか",
     "help": "当てはまる量が無ければ「指さない」です。"},
    {"id": "action.basis", "section": 7, "kind": "text", "required": False,
     "when": [*DECIDES, *COLUMN_TARGET], "title": "損得の値の根拠は何ですか",
     "help": "根拠の無い値で決めると、意思決定がもっともらしいだけになります。"},
    {"id": "ml.constraints", "section": 7, "kind": "list",
     "required": False, "when": USES_ML,
     "title": "機械学習の仕組みが守る制約は何ですか",
     "help": "数で表せるものは数にして、1 行に 1 つ書きます。"},
    {"id": "ml.assumptions", "section": 7, "kind": "list",
     "required": False, "when": USES_ML,
     "title": "置いている仮定と、難しいと分かっている所はありますか",
     "help": "1 行に 1 つ書きます。"},
    {"id": "ml.gpu", "section": 7, "kind": "boolean", "required": False,
     "when": USES_ML, "title": "GPU (CUDA) が必要ですか",
     "help": "画像や文を扱う学習と、大きなモデルの学習では多くの場合必要です。"},
    {"id": f"{PART}.safety", "section": 7, "kind": "list",
     "required": False, "when": MOVING, "ask_when": MOVING,
     "title": "安全のために、何を守りますか",
     "help": "1 行に 1 つ書きます。"},
    {"id": f"{PART}.policy.action_limits", "section": 7, "kind": "text",
     "required": True, "when": AUTONOMOUS,
     "title": "行動の範囲はどこまでですか (安全上の制約)",
     "help": "「行動の下限」「行動の上限」「選んでよい行動の番号」の名前で、"
             "1 行に 1 つ「名前: 値」と書きます。"},
    {"id": f"{PART}.policy.stop", "section": 7, "kind": "text",
     "required": True, "when": AUTONOMOUS,
     "title": "何がどの範囲を外れたら、その場で方策の出力を止めますか (止める"
              "条件)",
     "help": "「観測の下限」「観測の上限」の名前で、1 行に 1 つ"
             "「名前: 値」と書きます。"},
    {"id": f"{PART}.policy.fallback", "section": 7, "kind": "choice",
     "required": True, "when": AUTONOMOUS, "choices": FALLBACKS,
     "title": "外れたときは、どうしますか",
     "help": ""},
    {"id": f"{PART}.policy.fallback_action", "section": 7, "kind": "text",
     "required": False,
     "when": [*AUTONOMOUS, {"id": f"{PART}.policy.fallback",
                            "equals": "action"}],
     "title": "その決めた行動は何ですか",
     "help": ""},
    {"id": f"{PART}.policy.safety_key", "section": 7, "kind": "text",
     "required": False, "when": AUTONOMOUS,
     "title": "安全の違反を知らせる信号の名前は何ですか",
     "help": "制約を破った歩に 0 より大きい値が入る項目の名前を書きます。"},

    # 8. 学習の指標
    {"id": f"{PART}.checks", "section": 8, "kind": "choices",
     "required": False, "when": [USES_ML, OWN_ROLE], "ask_when": [OWN_ROLE],
     "choices": CHECKS, "title": "何が言えれば納得できますか",
     "help": "測り方を全て選びます。"},
    {"id": f"{PART}.truth", "section": 8, "kind": "choice",
     "required": False, "when": [USES_ML, OWN_ROLE], "ask_when": UNTAUGHT,
     "choices": TRUTHS, "title": "比べられる正解はありますか",
     "help": "できたものを確かめるときの正解です。"},
    {"id": f"{PART}.held", "section": 8, "kind": "choices",
     "required": False, "when": [USES_ML, OWN_ROLE], "ask_when": [OWN_ROLE],
     "choices": HELD, "title": "学習に使わずに、何を隠して確かめますか",
     "help": "使うときに初めて出会うものを隠します。"},
    {"id": f"{PART}.evaluation.metric", "section": 8, "kind": "choice",
     "required": True, "when": TRAINED, "choices": METRICS,
     "title": "最も良いモデルを何で選びますか",
     "help": "検証用の分割で見て、最も良いモデルを選ぶ指標です。"},
    {"id": f"{PART}.evaluation.name", "section": 8, "kind": "text",
     "required": True,
     "when": [*TRAINED, {"id": f"{PART}.evaluation.metric",
                         "equals": "other"}],
     "title": "その指標の名前は何ですか",
     "help": "空白と / は使えません。"},
    {"id": f"{PART}.evaluation.better", "section": 8, "kind": "choice",
     "required": True,
     "when": [*TRAINED, {"id": f"{PART}.evaluation.metric",
                         "equals": "other"}],
     "choices": [{"value": "lower", "label": "小さいほど良い"},
                 {"value": "higher", "label": "大きいほど良い"}],
     "title": "その指標は小さいほど良いですか、大きいほど良いですか",
     "help": ""},
    {"id": TOLERANCE, "section": 8, "kind": "number",
     "required": True,
     "when": [*COLUMN_TARGET, {"id": f"{PART}.task", "equals": "regression"},
              *COORDINATES, {"id": f"{PART}.evaluation.metric",
                             "equals": "within_tolerance"}],
     "title": f"{FIELDS['tolerance']}はいくつですか",
     "help": "座標と同じ単位の正の数で書きます。"},
    {"id": f"{PART}.uplift.k", "section": 8, "kind": "number",
     "required": True, "when": UPLIFT,
     "title": "評価で見る上位の割合 K はいくつですか (0 より大きく 1 以下)",
     "help": ""},
    {"id": f"{PART}.evaluation.current", "section": 8, "kind": "number",
     "required": False, "when": REPORTED_BASELINE,
     "title": "今のやり方 (人の目視や今の仕組み) で、この指標はいくつですか "
              "(分かれば)", "title_metric": True,
     "help": "分からなければ空のままにします。"},

    # 9. 成功の基準
    {"id": "verification.success", "section": 9, "kind": "text",
     "required": True, "when": USES_ML,
     "title": "どうなれば成功ですか",
     "help": "課題の指標で書きます。",
     "kind_texts": {
         "build": {
             "help": "作ったものが狙いどおりだと言える条件を書きます。"},
         "learn": {
             "help": "何が分かれば、知りたいことの答えになるかを書き"
                     "ます。"}}},

    # 10. 使い始めた後
    {"id": "ml.upkeep", "section": 10, "kind": "choices",
     "required": False, "when": [USES_ML, OWN_ROLE], "ask_when": [OWN_ROLE],
     "choices": UPKEEPS, "title": "使い始めた後はどう保ちますか",
     "help": "決めていれば選びます。"},
    {"id": f"{PART}.policy.approver", "section": 10, "kind": "text",
     "required": True, "when": AUTONOMOUS,
     "title": "方策を使ってよいかと、安全上の制約の範囲は誰が決めますか",
     "help": "方策を運用に出してよいかを決める人で、1 回ごとの行動を決める人ではありません。"},
]

# 1 行の名前で答える文の問い (人や部署, 数字と単位, 処理と指標と環境と
# 信号の名前, クラス, 比べる相手, 決めた行動). 他の文の問いは
# 複数行
ONE_LINE = {
    "issue.owner", "issue.kpi.name", "issue.kpi.unit", "issue.guard.name",
    "issue.guard.unit", "action.who", "action.when",
    "action.terms.action", "action.terms.unit", "action.terms.loss_unit",
    f"{PART}.target.process.name", f"{PART}.env_id", f"{PART}.positive",
    f"{PART}.baseline", f"{PART}.policy.fallback_action",
    f"{PART}.policy.safety_key", f"{PART}.policy.approver",
    f"{PART}.evaluation.name",
}

# 任意でも, 流れの中で一度は問う問い. 飛ばすと, 使う人が気付かないまま
# 後の結果 (正解の列と段のつなぎ, 意思決定, データの分け方, 確認) が変わる
# ため. 予測の時点では分からない列は分かる列と組で全ての列を振り分ける
# 問い. 飛ばすと残りの列が決めていない列になり, 最後の確認で見直しになる
# (画像や文書のデータは分かる列を問わないので, 分からない列も問わない.
# 相手をまとめる列と時刻の順で分ける列も, 表の列の無いデータでは問わない).
# 他の問いを出すかどうかにしか関わらない問いは, 飛ばしても後の問いが
# 出ないだけなので含めない (問う回数を増やさないため). 課題の種類だけは
# 含める. 飛ばすと, 作る課題や知る課題の人にも, 答えようの無い「誰がいつ
# 何を決めるか」を聞くことになるため. ask_when のある問いはその条件を満た
# すときだけ問う (課題の種類は何を決めるかに答えた問題では問わない. 何かを
# 決める課題と分かっているため. 陽性クラスは 7 で行動を
# 決めない意思決定を答えた後は問わない. 学習の見逃しと空振りの表が
# 出ないだけのため. 7 は 5 より後に答えるので, まだ答えていなければ問う).
# 今のやり方をデータで書く問いは時系列の予測だけで問う. 飛ばすと, 学習・
# 評価は学習用のデータから作った, 常に同じ値を返すモデルとだけ比べ, 使う
# 人は 5 の節で答えた比べる相手 (前の日と同じ, など) に勝ったと誤解する
# ため. 段に分けた問題の最後でない段の
# 比べる相手 (ml.parts.<番号>.current) は, 段を取り出した問題のこの問いの
# 印をそのまま使う (識別子は action.current のまま書けばよい). 1 度に出す行動の
# 歩数と, 続けて撮った写真の枚数と, 目標の写真と, 前の状態の行の数は飛ばすと, まと
# めて出せることや前の写真と目標の写真と前の状態も渡せることを知らないまま, 1 歩ずつの
# 方策や, 動きの速さや目標や一瞬の力の分からない方策になるため (前の状態は, 操作を
# 1 行ごとに計算し直すときだけ問う). 1 つのファイルに時刻が並ぶかは飛ばすと, 時刻
# の軸をチャンネルか奥行として読むため. どのファイルを集めて 1 件にするかは, 飛ばす
# と, 種類と計算を取り違えた読み方に気付けないため. 求めたい配列は飛ばすと, その
# 配列の無い新しいデータで計算できなくなることがあるため. 画像などと一緒に置いた表
# の, 求めたい列と一緒に使う列は飛ばすと, 式の例が入らないためと, 使うときに分から
# ない列まで渡す例になるため. 点ごとの値のうちどれを求めるかは飛ばすと, 式の例が
# 入らないため. 正解の整数が何を表すかは飛ばすと, 種類の番号を大きさ
# のある数として学ぶ例 (かその逆) が入っても気付けないため
ASKED = {
    "issue.kind", SETS, SOUGHT, SOUGHT_COLUMN, JOINED_COLUMNS, INTEGERS,
    POINT_GOALS, ASKING, REPLY, REFUSED, BASE_MODEL, TEACHER_MODEL, PAIRED,
    STACKED, AHEAD, FRAMES, GOAL, PAST,
    f"{PART}.target.extra",
    f"{PART}.horizon_mode",
    f"{PART}.positive", f"{PART}.split_time_column", f"{PART}.group_column",
    "information.unknown", "action.current", f"{PART}.receives",
    f"{PART}.materials", f"{PART}.shapes", f"{PART}.clues",
    f"{PART}.movable", f"{PART}.builds", f"{PART}.checks", f"{PART}.truth",
    f"{PART}.held", f"{PART}.safety", f"{PART}.collect", "ml.upkeep",
    f"{PART}.compose.measures", f"{PART}.compose.uses", TOGETHER,
}

# 部品の問い (複数選べて, 自分の言葉でも書ける問い)
CHOICES_KEYS = tuple(question["id"] for question in QUESTIONS
                     if question["kind"] == "choices")

# 答えの欄の形 (文の問いだけ multiline が真か偽. 他の種類の問いは偽) と,
# 流れで問うか (任意の問いだけ ask が真か偽. 必須の問いは偽)
for question in QUESTIONS:
    question["multiline"] = (question["kind"] == "text"
                             and question["id"] not in ONE_LINE)
    question["ask"] = (not question["required"]
                       and question["id"] in ASKED)

# 問いの識別子から問い
BY_ID = {question["id"]: question for question in QUESTIONS}

# 段に分けた問題だけの問い (段の名前, つなぎ, 最終の答えを決める段). 識別子の
# 番号は段ごとに替え, 選択肢は段の答えから作る
PART_NAME_QUESTION: dict[str, Any] = {
    "id": "ml.parts.0.id", "section": 5, "kind": "text", "required": True,
    "multiline": False, "ask": False,
    "title": "この段の名前は何ですか",
    "help": "問題の中で重ならない名前にします。",
}
PART_LINKS_QUESTION: dict[str, Any] = {
    "id": "ml.parts.0.from", "section": 5, "kind": "links", "required": True,
    "multiline": False, "ask": False,
    "title": "前の段の出力のどれを、この段の入力に使いますか",
    "help": "前の段が出した列と、この段の入力の列を組にします。",
    # 作る課題と知る課題では, 前の段の出力を使わない段も並べられる
    "kind_texts": {kind: {
        "help": "前の段の出力を使わない段なら、答えなくてかまいません。"}
        for kind in KINDS_WITHOUT_DECISION},
}
# 段に分けた問題で, 合うテンプレートの無い段があるときの, 段のつなぎの問い. 表の
# 列に限らず, 表現やモデルも渡す. 前の段だけでなく後ろの段からも受け取れる
# (評価の結果で学び直す輪もあるため)
PART_USES_QUESTION: dict[str, Any] = {
    "id": "ml.parts.0.uses", "section": 5, "kind": "uses", "required": False,
    "multiline": False, "ask": False, "choices": GIVES,
    "title": "ほかの段から何を受け取りますか",
    "help": "ほかの段で作ったものを使うなら、段と受け取るものを選びます。",
}
# 最後でない段の比べる相手の問い (ml.parts.<番号>.current) の題と説明. 種類,
# 選ぶもの, 要るかはその段を取り出した問題の action.current の問いと同じ
PART_CURRENT_TEXTS: dict[str, Any] = {
    "title": "この段の予測はデータの上の何と比べますか",
    "help": "比べる相手を、データから計算できる形で書きます。",
}
FINAL_PART_QUESTION: dict[str, Any] = {
    "id": "action.part", "section": 7, "kind": "choice", "required": True,
    "multiline": False, "ask": False,
    "title": "最終の答えはどの段の出力から決めますか",
    "help": "最後の段を選びます。",
    "kind_texts": {kind: {
        "title": "最終の答えはどの段の出力ですか",
        "help": "最後の段を選びます。"}
        for kind in KINDS_WITHOUT_DECISION},
}
