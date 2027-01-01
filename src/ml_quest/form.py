from typing import Optional, Sequence

from ml_quest.names import ROLE_NAMES

# 課題の形の部品. 課題は「予測する」などの役割でなく, 成果物,
# 入力データ, 出すものの形, 手がかり, 作り方, 確かめ方の組み合わせ. 予測はその
# 組み合わせの 1 つ. どの部品も複数選べて, 選択肢に無いものは自分の言葉
# (種類は出尽くさないので, 一覧は閉じない). 役割, 出力の形, 正解の種類など
# の細かい問いは, 組み合わせが学習のテンプレートに合うときだけ

# 成果物 (入口. 括弧の中に, 似たものとの見分け方を書く)
KEEPS = [
    {"value": "answers", "label": "1 件ごとの答え (推定、判定、先の見込み。入力ごとに答えが決まる)"},
    {"value": "work", "label": "生成物 (新しく作る文章、画像、音、形。正解が 1 つに決まらず、好みや指示への合い方で良し"
     "悪しが決まる)"},
    {"value": "scene", "label": "観測の元になった状態 (場面の 3D、元の信号、直に測れない量。観測ごとに復元する)"},
    {"value": "solution", "label": "良い解 (計画、ルート、割り当て、設計、方程式の解、証明。良さを式や検査で比べられ、"
     "問題ごとに 1 回で決め切る)"},
    {"value": "behavior", "label": "方策 (状況が変わるたびに次の行動を決める規則)"},
    {"value": "representation", "label": "表現 (潜在空間、埋め込み、トークン)"},
    {"value": "model", "label": "モデル (基盤モデル、ファインチューニングしたもの、蒸留や量子化で軽くしたもの)"},
    {"value": "system", "label": "複数の部品をつないだシステム (エージェント、検索拡張生成、パイプライン)"},
    {"value": "foundation", "label": "後の開発で使うもの (データセット、シミュレータや代理モデル、評価器や報酬、ベン"
     "チマーク)"},
    {"value": "finding", "label": "分かったこと (データ全体について言える法則、因果関係、効果、グループ、モデルの内部の"
     "仕組み)"},
]

# 入力データ (受け取るものの種類)
MATERIALS = [
    {"value": "table", "label": "表"},
    {"value": "series", "label": "時系列 (同じ間隔の記録)"},
    {"value": "events", "label": "イベントのログ (購入や閲覧の履歴など、不規則な時刻の記録)"},
    {"value": "image", "label": "画像"},
    {"value": "video", "label": "動画"},
    {"value": "capture", "label": "カメラの位置と深度が分かる撮影 (1 つの場面をいくつもの"
     "向きから撮ったもの。場面はいくつも要り、3D の形を出すなら、場面ごとに正解の点群も要る)"},
    {"value": "wave", "label": "音声や波形"},
    {"value": "signal", "label": "計測の生データ (顕微鏡、MRI、レーダーなど)"},
    {"value": "points", "label": "点群"},
    {"value": "geometry", "label": "メッシュや図面 (CAD、IFC)"},
    {"value": "graph", "label": "グラフ (頂点と辺)"},
    {"value": "field", "label": "場 (格子や球面の上の値。気象、流れ)"},
    {"value": "text", "label": "テキスト"},
    {"value": "code", "label": "コードや数式"},
    {"value": "molecule", "label": "分子や結晶"},
    {"value": "trajectory", "label": "軌跡 (状態と行動の系列。デモンストレーション、ロボットの操作ログ)"},
    {"value": "model", "label": "学習済みのモデル"},
    {"value": "environment", "label": "環境やシミュレータ (行動や問い合わせに結果を返す相手)"},
    {"value": "rules", "label": "数式や制約だけ (データは無い)"},
]

# 入力データの届き方と, 答えとの組
ARRIVALS = [
    {"value": "each", "label": "1 件ごとに答えがある"},
    {"value": "bag", "label": "まとまりにだけ答えがあり、中の 1 つずつには無い"},
    {"value": "whole", "label": "データ全体で答えが 1 つだけある"},
    {"value": "interactive", "label": "答えは対話や操作の中で決まる"},
    {"value": "single", "label": "対象の 1 件だけに当てはめる (事前の学習データは無い)"},
    {"value": "stream", "label": "途切れずに届く (ストリーム)"},
    {"value": "late", "label": "正解が後から分かる"},
    {"value": "varying", "label": "1 件ごとに数や次元が違う"},
    {"value": "unpaired", "label": "入力と正解の対がそろわない"},
    {"value": "sparse", "label": "観測に抜けが多い (まばら、欠損)"},
]

# 出すものの形
SHAPES = [
    {"value": "class", "label": "クラス"},
    {"value": "value", "label": "連続値 (スカラー、ベクトル)"},
    {"value": "distribution", "label": "分布 (分位点、区間)"},
    {"value": "score", "label": "スコア (異常スコア、良さの点数)"},
    {"value": "dense", "label": "位置ごとのクラス (領域、点ごとのクラス)"},
    {"value": "map", "label": "位置ごとの値 (画素や格子の点ごとの、深度や気温)"},
    {"value": "located", "label": "箇所の指定 (バウンディングボックス、座標、時間の区間)"},
    {"value": "latent", "label": "潜在ベクトル (埋め込み)"},
    {"value": "tokens", "label": "トークンの列"},
    {"value": "text", "label": "テキスト"},
    {"value": "series", "label": "時系列や波形 (先の値の並び、音声)"},
    {"value": "image", "label": "画像や動画"},
    {"value": "set", "label": "集合やグループ (選んだもの、クラスタ)"},
    {"value": "order", "label": "順列やルート"},
    {"value": "assignment", "label": "割り当てや対応"},
    {"value": "graph", "label": "グラフや木"},
    {"value": "field", "label": "場を表す関数 (座標や時刻を渡すと値が返るもの)"},
    {"value": "three_d", "label": "3D の形 (点群、メッシュ、Gaussian、陰関数)"},
    {"value": "drawing", "label": "図面や CAD の操作列 (IFC も)"},
    {"value": "program", "label": "プログラムや数式 (証明も。決まった構文を持つもの)"},
    {"value": "motion", "label": "動作の系列 (ロボットの関節や手先の動き)"},
    {"value": "plan", "label": "計画や手順 (行うことの並び)"},
    {"value": "weights", "label": "モデルの重み"},
    {"value": "dataset", "label": "データセット (合成のデータ)"},
    {"value": "environment", "label": "環境 (試せる世界、シミュレータ)"},
]

# 出すものに付けたい条件
TRAITS = [
    {"value": "uncertainty", "label": "不確かさを付ける"},
    {"value": "conditioned", "label": "指示や条件に合わせて変える (入力とは別に、テキストや手本で指定する)"},
    {"value": "several", "label": "何通りも出す"},
    {"value": "mixed", "label": "形の違う出力どうしを整合させる"},
    {"value": "streaming", "label": "逐次に出す (ストリーミング)"},
    {"value": "lawful", "label": "必ず満たす制約がある (対称性、保存則、文法、重ならないなど)"},
]

# 手がかり (何を見て学ぶか. 良し悪しを誰が何で返すか)
CLUES = [
    {"value": "labels", "label": "正解がある (ラベル、入力と正解の対。人が付けたものも)"},
    {"value": "weak", "label": "弱い正解 (まとまりだけのラベル、規則で付けたラベル、正例だけ、打ち切りのある記録)"},
    {"value": "self", "label": "データ自身 (正解は付けない。隠して当てる、元に戻す、似たものをまとめる、本物の分布に合わせ"
     "る)"},
    {"value": "formula", "label": "数式や観測の仕組み (方程式の残差、測定の式との整合、再描画の誤差、エネルギー)"},
    {"value": "simulation", "label": "計算の結果 (今の計算やシミュレータの出力をまねる)"},
    {"value": "reward", "label": "報酬や目的関数 (環境の報酬、費用の式、下流の成績、自分で書いた採点の式)"},
    {"value": "human", "label": "人の実演や好み (デモンストレーション、好みの比較、訂正)"},
    {"value": "teacher", "label": "別のモデルや検証器 (教師のモデル、検査の合否、モデルの採点)"},
    {"value": "experiment", "label": "実験や介入の記録 (無作為化試験、選んだ行動の結果だけの記録、試しながら集める測"
     "定)"},
    {"value": "prior", "label": "置く仮定や事前の知識 (因果の向き、対称性、滑らかさ)"},
    {"value": "unlearned", "label": "学ばない (決まった手順や探索で求める)"},
]

# 学ばずに, 良さや条件の式を解いて決めることもある, 成果物 (解と方策). 学ばない課題でも, 「式で組み立てる」で解くコードを書き出せる
SOLVED_KEEPS = ("solution", "behavior")

# 作り方
BUILDS = [
    {"value": "ready", "label": "事前の学習をしないで使う (学習済みのモデルを"
     "そのまま、例や検索で補う、1 件ごとに最適化する、探索する)"},
    {"value": "scratch", "label": "一から学習する"},
    {"value": "adapt", "label": "学習済みのモデルを合わせる (ヘッドだけ、一部、全体)"},
    {"value": "staged", "label": "多段階で学ぶ (事前学習してからその上で学ぶ、教師から生徒へ蒸留、粗いものから細かいもの"
     "へ)"},
    {"value": "search", "label": "探索と学習を行き来する (解や実験を選び、結果で学び直す)"},
    {"value": "interact", "label": "環境の中で学ぶ (試して学ぶ、記録だけで学ぶ、実演をまねる、自分どうしで競う)"},
    {"value": "federated", "label": "分散したまま学ぶ (データを出さない連合学習)"},
    {"value": "continual", "label": "運用しながら継続学習する"},
]

# 確かめ方 (何が言えれば納得できるか)
CHECKS = [
    {"value": "truth", "label": "正解と比べる"},
    {"value": "downstream", "label": "下流のタスクで測る (表現を固定して小さなヘッドを付ける、後ろの計算やシステムで"
     "使う)"},
    {"value": "run", "label": "動かして測る (環境、実機、長く動かしたときの安定)"},
    {"value": "gap", "label": "既知の最良や下界との差を見る"},
    {"value": "rules", "label": "制約や検証器に通るかを見る (違反の回数)"},
    {"value": "distribution", "label": "生成したものの分布を見る (近さ、多様さ、新しさ)"},
    {"value": "calibration", "label": "不確かさが正しいかを見る"},
    {"value": "adherence", "label": "指示や入力にどれだけ合うかを見る"},
    {"value": "people", "label": "人が評価する (見比べる、聞き比べる)"},
    {"value": "cost", "label": "質と費用の引き換えを見る (時間、大きさ、金額)"},
    {"value": "stress", "label": "条件をずらして見る (分布の外、崩した入力、最悪の場合)"},
    {"value": "retention", "label": "前に出来たことが落ちないかを見る"},
    {"value": "trial", "label": "使った場合と使わない場合を比べる"},
    {"value": "trust", "label": "測り方や正解そのものが信用できるかを見る"},
]

# 比べる正解があるか
TRUTHS = [
    {"value": "solid", "label": "信用できる正解がある"},
    {"value": "weak", "label": "あるが、足りないか怪しい"},
    {"value": "none", "label": "無い (代わりの測り方を使う)"},
]

# 学習に使わずに隠して確かめるもの
HELD = [
    {"value": "items", "label": "一部のサンプル"},
    {"value": "time", "label": "時期"},
    {"value": "place", "label": "場所"},
    {"value": "subject", "label": "人や個体"},
    {"value": "kind", "label": "種類や対象"},
    {"value": "environment", "label": "環境"},
]

# 使い始めた後の保ち方
UPKEEPS = [
    {"value": "watch", "label": "ずれや故障を監視する"},
    {"value": "late_truth", "label": "遅れて届く正解で確認する"},
    {"value": "handover", "label": "自信が無いときは人に引き渡す"},
    {"value": "update", "label": "モデルを差し替える条件を決めておく"},
    {"value": "relearn", "label": "定期的に再学習する"},
    {"value": "once", "label": "使い続けない (一度きり)"},
]

# ほかの段から受け取るもの (段に分けた問題で, 表の列のほかに渡せるもの)
GIVES = [
    {"value": "output", "label": "出した答え (予測した値、選んだもの)"},
    {"value": "representation", "label": "表現 (潜在ベクトル、埋め込み、トーク"
     "ン)"},
    {"value": "model", "label": "学習済みのモデル (続きから学ぶ、固定して使う、"
     "教師にする)"},
    {"value": "data", "label": "作ったデータ (生成物、擬似ラベル)"},
    {"value": "judge", "label": "評価器や報酬 (良し悪しを返すもの)"},
    {"value": "environment", "label": "環境やシミュレータ"},
]

# 役割の答えのうち, 書いた式から学習のコードを組み立てることと, 合うテンプレートが
# 無いことを表す値. どちらも, 課題の形の答えに関わらず選べる
COMPOSE = "compose"
OWN = "own"
FREE_ROLES = (COMPOSE, OWN)

# 入れたデータの中身の種類 (problem.py の content_kind_of) に当たる入力データ (数値
# の配列は, 場も計測の生データも同じ読み込みで受けるので 2 つ)
CONTENT_MATERIALS = {"image": ("image",), "text": ("text",),
                     "audio": ("wave",), "pointcloud": ("points",),
                     "array": ("field", "signal"), "graph": ("graph",)}

# 表の列として学習に使う入力データの答え
COLUMN_MATERIALS = ("table", "series", "events", "trajectory")

# 値やクラスを当てるテンプレートで, 読み込んだデータの 1 件に足せる入力データ (ML-EDA の
# レシピの materials. 時系列とイベントのログは, 表の列として足す)
ADDED_MATERIALS = ("table", "series", "events", "image", "text")

# テンプレートが合うかを決める部品 (段の中の項目の名前. 使わない答えを伝える順)
AXES = ("keeps", "materials", "shapes", "clues")

# テンプレートを決めるのに要る部品 (入力データは, 答えていれば見る)
DECIDING = ("keeps", "shapes", "clues")

# テンプレートの入力と出力を決める部品 (選んだ値を 1 つも使わないテンプレートは, 学習の
# コードの始点にもならないため)
SHAPING = ("materials", "shapes")

# 部品ごとの, 値が 1 つ合ったときに一緒に使える値を書く, テンプレートの行の項目
BESIDE = {"materials": "added", "clues": "along"}

# 課題の形の答えの, 段の中の項目の名前から短い名前 (要約の文, 受け渡しの
# 値, テンプレートが使わない答えを伝える文に使う. 要約に並べる順)
FORM_NAMES = {
    "keeps": "成果物", "receives": "受け取るもの",
    "materials": "入力データ", "arrival": "入力データと答えの届き方",
    "shapes": "出すものの形", "traits": "付けたい条件",
    "clues": "手がかり", "movable": "変えてよいもの",
    "builds": "作り方", "safety": "安全のために守ること",
    "checks": "確かめ方", "truth": "比べる正解",
    "held": "隠して確かめるもの",
}

# 段をまたいで 1 つの, 課題の形の答え (問いの識別子から短い名前)
SHARED_NAMES = {
    "ml.assumptions": "置いている仮定と難しい所",
    "ml.upkeep": "使い始めた後の保ち方",
}

# テンプレートが合うかを見る部品の選択肢
AXIS_CHOICES = {"keeps": KEEPS, "materials": MATERIALS, "shapes": SHAPES,
                "clues": CLUES, "traits": TRAITS}

# テンプレートに要るもの (部品の名前と値) ごとの, それが無いと学習できない理由の文の
# 並び
NEED_REASONS = {
    ("materials", "environment"): (
        "行動を試し、その結果から学ぶためです。",
        f"報酬の付いた記録だけから方策を学ぶなら、「{ROLE_NAMES['compose']}」"
        "に式の例があります。",
    ),
    ("materials", "capture"): (
        "画素ごとの深度をカメラの位置で 3D の点に戻し、その点を入力にする"
        "ためです。",
        "写真だけから 3D の形を作るテンプレートは、まだありません。",
    ),
    ("clues", "human"): ("実演の行動を正解にして学ぶためです。",),
    ("keeps", "behavior"): ("実演の行動を当てるモデルを作るためです。",),
}

# 部品の答え (辞書) のうち, 部品の問いで選んでいなくても, ほかの問いの答えから
# あると分かるものを入れる項目の名前
GIVEN = "given"

# 部品の問いで選んでいても, 入れたデータを見ると足りないものを入れる項目の
# 名前 (部品の名前から, 値と, 何が足りないかの文). 今は撮影の深度だけなので,
# どうすればよいかの文も 1 つ
SHORT = "short"
SHORT_STEP = "深度のある撮影があれば、データを入れ直してください。"

# 正解の出どころで, 自動では入れないが選べる値 (人が付けた正解は, 付ける
# 人によって揺れるという確認を出すため, 列やファイルと分けて残す)
HUMAN_LABELS = {"target.source": ("human",)}

# 正解か計算の結果をまねて学ぶテンプレートの derived. モデルの学び方は, 成果物
# が「1 件ごとの答え」のときと変わらず, 出力の使い方だけが違うもの.
# 次は入れない. 1. 生成物と表現は, モデルの出力からは作れない. 2. 方策は,
# 1 件ごとの正しさでは良し悪しが分からない (前の行動で次の状況が変わる).
# 3. 分かったことは, よく当たるモデルからでも, 因果や効果とは言えない. ほかの
# 学び方のテンプレート (異常の検知, 需要, 並び順, グループ, 効果, 値段, 強化学習,
# 生成) は, 成果物が変わると学ぶことも変わることがあるので, derived を
# 持たない
DERIVED = ("solution", "scene", "system", "foundation")

# 決まった書き方の文として学ぶ, 出すものの形. どれも文字の並びで表せるので,
# 文を出すテンプレートで受ける
WRITTEN_SHAPES = ("drawing", "program", "graph", "plan")

# 続きを書く形の言語モデル (GPT や Llama の形) の調整として組み立てられる課題
# の, 部品ごとの値. 文を読んで文を書く課題だけで, 画像や音声も読むものと, 自分
# で書いた答えに点を付けて学ぶもの (報酬) は入れない
LANGUAGE_FORMS = {
    "keeps": ("answers", "work", "solution", "model", "foundation"),
    "materials": ("text", "code", "table", "model"),
    "shapes": ("text", *WRITTEN_SHAPES),
    "clues": ("labels", "human", "teacher", "self"),
}

# 手がかりから, 学ぶ答えの出どころ (compose_language_drafts の DRAFTS のキー. 2 つ以上
# の手がかりがあれば, 先のもの)
LANGUAGE_KINDS = {"human": "preference", "teacher": "distill",
                  "labels": "answers", "self": "texts"}

# 方策を決める課題のうち, 式の例から組み立てられるもの (compose_motion_drafts
# の MOTION_DRAFTS のキー) ごとの, 部品の値. needs は, どれも選んでいるときだけ
# 合う値で, 先に合ったものを使う. 記録は, 1 行が 1 つの時刻の, 数値の列の表とし
# て読む. 点群や文も見て動く課題は, 例の式を大きく書き替えることになるので入
# れない
RECORDS = ("trajectory", "table", "series")
MOTION_FORMS = {
    # 記録から, 動きのモデルと動かし方を学ぶ
    "model": {"keeps": ("behavior", "model"), "materials": RECORDS,
              "shapes": ("motion", "value"),
              "clues": ("reward", "self", "formula", "experiment"),
              "needs": {"keeps": "behavior", "clues": "self"}},
    # 報酬の付いた記録だけから, 動かし方を学ぶ
    "rewards": {"keeps": ("behavior", "model"), "materials": RECORDS,
                "shapes": ("motion", "value"),
                "clues": ("reward", "experiment"),
                "needs": {"keeps": "behavior", "clues": "reward"}},
    # 報酬の付いた記録だけから, 番号で選ぶ行動を学ぶ
    "choices": {"keeps": ("behavior", "model"), "materials": RECORDS,
                "shapes": ("class",), "clues": ("reward", "experiment"),
                "needs": {"keeps": "behavior", "clues": "reward"}},
    # 実演をまねる動かし方を学び, 続けて動かして確かめる
    "imitation": {"keeps": ("behavior", "model"), "materials": RECORDS,
                  "shapes": ("motion", "value"),
                  "clues": ("human", "labels", "self"),
                  "needs": {"keeps": "behavior", "clues": "human"}},
    # 写真も見て, 実演をまねる動かし方を学ぶ
    "pictures": {"keeps": ("behavior", "model"),
                 "materials": ("image", *RECORDS),
                 "shapes": ("motion", "value"), "clues": ("human", "labels"),
                 "needs": {"keeps": "behavior", "materials": "image",
                           "clues": "human"}},
    # 記録から, 後の開発で使う動きのモデルを学ぶ
    "world": {"keeps": ("foundation", "model"),
              "materials": RECORDS,
              "shapes": ("motion", "value", "environment"),
              "clues": ("self", "labels", "experiment"),
              "needs": {"keeps": "foundation", "materials": "trajectory"}},
    # 学習済みの動きのモデルの中で, 操作の並びを解く
    "plan": {"keeps": ("solution",), "materials": ("model", "rules"),
             "shapes": ("motion",),
             "clues": ("formula", "reward", "self", "unlearned"),
             "needs": {"materials": "model"}},
    # 障害物を避ける道を, 式だけで解く
    "path": {"keeps": ("solution",), "materials": ("rules",),
             "shapes": ("motion",),
             "clues": ("formula", "reward", "unlearned"),
             "needs": {}},
}

# そのうち, 記録を使わないもの
SOLVED = ("plan", "path")

# 計算の時刻ごとの場から, 次の時刻の場を予測する式の例 (compose_field_drafts) が合
# う, 部品の値と, 必ず選んでいる値
FIELD_FORM = {
    "keeps": ("answers", "foundation", "model"),
    "materials": ("field", "series", "signal", "video"),
    "shapes": ("map", "series", "field", "image"),
    "clues": ("simulation", "self", "labels"),
}
FIELD_NEEDS = ("materials", "field")

# 観測の元になった状態を keeps で受けるテンプレートと, 状態を求めるのに使えないテンプレートの
# derived
DERIVED_BESIDE_SCENE = ("solution", "system", "foundation")

# 実演をまねるテンプレートの, 画面の言葉と, 必ず伝える注意 (評価の値が良くても, 動かし
# たときの成功は分からないため)
IMITATION_NAME = "実演をまねる"
IMITATION_CAUTION = (
    "学ぶのは、実演の行動をまねることだけです。実演に無い状況での動きと、"
    "動かしたときに課題が成功するかは、評価の値からは分かりません。実機か"
    "シミュレータで動かして確認してください。"
)

# 学習のテンプレートごとの, 使う部品の答えと, 組から決まる細かい答え. skeleton は
# テンプレートの型 (SKELETON_TYPES), role は役割. shapes は出すものの形から出力の
# 形, clues は手がかりから正解の出どころ. kind は正解の種類 (問わない役割は
# None). answers は役割のほかに決まる答え. also は自動では入れないが選べる
# 答え (無い行もある). traits はテンプレートが受け持つ条件. needs は, 入力データに無いと学習
# できないもの (無い行もある). labels は, 選択肢の言葉がテンプレートの中身と違うとき
# に, 代わりに画面に出す言葉 (問いの項目の名前と値から. 無い行もある).
# derived は, 学習のコードが作るモデルを使って, 自分で求めるか用意すれば残せる
# もの (keeps とは重ねない. 無い行もある. 上の DERIVED).
# caution は, そのテンプレートを使うときに必ず伝える注意 (無い行もある). along は,
# clues の 1 つが合うときに, 一緒に選んでもよい手がかり (無い行もある).
# added は, materials の 1 つを読み込んだデータの 1 件に足せる入力データ (無い行も
# ある. materials のどれも選んでいない課題では使わない).
# 1 つのテンプレートが, 組み合わせによって受けるものを変えるときは行を分ける.
# 成果物の「モデル」は, どのテンプレートも学習したモデルを残すので, 表に
# 書かずに全ての行で受ける (下の TEMPLATES)
ROWS = (
    {"skeleton": "column", "role": "predict", "kind": "column",
     "keeps": ("answers",), "materials": ("table", "series", "events"),
     "shapes": {"class": "class", "value": "value", "score": "value",
                "series": "value", "distribution": "distribution",
                "located": "position"},
     "clues": {"labels": "column", "simulation": "process"},
     "answers": {}, "also": HUMAN_LABELS, "derived": DERIVED,
     "added": ADDED_MATERIALS, "traits": ("uncertainty",)},
    # 先の値の予測は, 記録そのものが正解になる. 当てるのは記録の先の値なので,
    # 記録の元になった状態 (雑音の無い信号など) を求めるのには使えない
    {"skeleton": "column", "role": "predict", "kind": "column",
     "keeps": ("answers",), "materials": ("series",),
     "shapes": {"value": "value", "series": "value",
                "distribution": "distribution"},
     "clues": {"self": "column", "labels": "column"},
     "answers": {}, "derived": DERIVED_BESIDE_SCENE,
     "added": ADDED_MATERIALS, "traits": ("uncertainty",)},
    # 読み込むデータの中身は 1 種類なので, 入力データごとに行を分ける. 点群は, 1 件
    # ごとの表の列を持たないので, 入力データを足せない
    *({"skeleton": "column", "role": "predict", "kind": "column",
       "keeps": ("answers",), "materials": (material,),
       "shapes": {"class": "class", "value": "value", "score": "value",
                  "distribution": "distribution", "located": "position"},
       "clues": {"labels": "column", "simulation": "process"},
       "answers": {}, "also": HUMAN_LABELS, "derived": DERIVED,
       "added": () if material == "points" else ADDED_MATERIALS,
       "traits": ("uncertainty",)}
      for material in ("image", "text", "points")),
    # 音声の中の位置は時間の区間なので, 座標は受けない (下の segments の行).
    # 数値の配列 (場, 計測の生データ) からも, 位置のほかの同じものを出せる
    *({"skeleton": "column", "role": "predict", "kind": "column",
       "keeps": ("answers",), "materials": (material,),
       "shapes": {"class": "class", "value": "value", "score": "value",
                  "distribution": "distribution"},
       "clues": {"labels": "column", "simulation": "process"},
       "answers": {}, "also": HUMAN_LABELS, "derived": DERIVED,
       "added": ADDED_MATERIALS, "traits": ("uncertainty",)}
      for material in ("wave", *CONTENT_MATERIALS["array"])),
    {"skeleton": "anomaly", "role": "predict", "kind": "anomaly",
     "keeps": ("answers",), "materials": ("table", "series", "events"),
     "shapes": {"score": "value"},
     "clues": {"self": "none", "unlearned": "none", "weak": "few"},
     "answers": {}, "traits": ()},
    {"skeleton": "demand", "role": "predict", "kind": "demand",
     "keeps": ("answers",), "materials": ("table", "series", "events"),
     "shapes": {"distribution": "distribution"},
     "clues": {"labels": "column"},
     "answers": {}, "traits": ("uncertainty",)},
    # 仕入れる量のように, 当てた分布から量を 1 つ決める場合
    {"skeleton": "demand", "role": "predict", "kind": "demand",
     "keeps": ("solution",), "materials": ("table", "series", "events"),
     "shapes": {"value": "distribution", "distribution": "distribution"},
     "clues": {"labels": "column", "reward": "column"},
     "answers": {}, "traits": ("uncertainty",)},
    {"skeleton": "items", "role": "predict", "kind": "mask",
     "keeps": ("answers", "scene"), "materials": ("image",),
     "shapes": {"dense": "region"},
     "clues": {"labels": "files", "simulation": "process"},
     "answers": {}, "also": HUMAN_LABELS, "derived": DERIVED_BESIDE_SCENE,
     "traits": ()},
    # 撮影には画像も入っているので, 画像と一緒に選べる. 写真だけでは入力の点を
    # 作れないので, 撮影が要る
    {"skeleton": "items", "role": "predict", "kind": "point_cloud",
     "keeps": ("answers", "scene", "work"),
     "materials": ("image", "capture"),
     "needs": {"materials": ("capture",)},
     "shapes": {"three_d": "shape"},
     "clues": {"labels": "files", "simulation": "process"},
     "answers": {}, "derived": DERIVED_BESIDE_SCENE, "traits": ()},
    # 図面やプログラムも, 正解の列に SVG やコードの文が入っていれば, 文章と
    # 同じコードで学べる
    *({"skeleton": "assembly", "role": "predict", "kind": "text",
       "keeps": ("answers", "work"), "materials": (material, "table"),
       "shapes": dict.fromkeys(("text", *WRITTEN_SHAPES), "text"),
       "clues": {"labels": "column"},
       "answers": {}, "also": HUMAN_LABELS, "derived": DERIVED, "traits": ()}
      for material in ("text", "wave", "image")),
    {"skeleton": "assembly", "role": "predict", "kind": "segments",
     "keeps": ("answers",), "materials": ("wave",),
     "shapes": {"located": "segments"}, "clues": {"labels": "column"},
     "answers": {}, "also": HUMAN_LABELS, "derived": DERIVED, "traits": ()},
    {"skeleton": "assembly", "role": "predict", "kind": "audio",
     "keeps": ("answers", "scene", "work"), "materials": ("wave",),
     "shapes": {"series": "audio"}, "clues": {"labels": "column"},
     "answers": {}, "derived": DERIVED_BESIDE_SCENE, "traits": ()},
    # 決まった形の数値の配列から, 正解の配列を当てる. 計算の結果をまねる
    # 代理モデルは「後の開発で使うもの」でも選ぶ. 正解が 1 つに決まらない
    # 生成物は受けない (差の 2 乗で学ぶと, ありえる答えの平均になるため).
    # 時系列や波形は, 決まった長さの 1 次元の配列として受ける. 入力データの表は
    # 受けない (CSV の表は配列の読み込みで読めず, 列ごとに単位の違う値を
    # 1 つの平均と標準偏差で標準化すると, 数の小さい列が消えるため)
    *({"skeleton": "assembly", "role": "predict", "kind": "array",
       "keeps": ("answers", "scene", "foundation"), "materials": (material,),
       "shapes": {"map": "array", "field": "array", "image": "array",
                  "series": "array"},
       "clues": {"labels": "files", "simulation": "process"},
       "answers": {}, "derived": ("solution", "system"), "traits": ()}
      for material in ("field", "signal")),
    # 生成のテンプレートはノイズから作り, 使うときに受け取る入力データは無い. 画像を受け
    # 取って別の画像にする課題に, 黙って選ばれないように空にする
    {"skeleton": "generate", "role": "generate", "kind": "image",
     "keeps": ("work", "foundation"), "materials": (),
     "shapes": {"image": "image"}, "clues": {"self": "self"},
     "answers": {}, "traits": ("several",)},
    {"skeleton": "table", "role": "generate", "kind": "table",
     "keeps": ("work", "foundation"), "materials": (),
     "shapes": {"dataset": "table"}, "clues": {"self": "self"},
     "answers": {}, "traits": ("several",)},
    {"skeleton": "rank", "role": "rank", "kind": None,
     "keeps": ("answers",), "materials": ("table", "events"),
     "shapes": {"order": "ranking", "set": "ranking", "score": "ranking"},
     "clues": {"labels": "column", "weak": "feedback",
               "experiment": "feedback"},
     "answers": {}, "traits": ()},
    {"skeleton": "group", "role": "group", "kind": None,
     "keeps": ("finding", "answers"), "materials": ("table", "events"),
     "shapes": {"set": "cluster", "class": "cluster"},
     "clues": {"self": "none", "unlearned": "none"},
     "answers": {}, "traits": ()},
    {"skeleton": "uplift", "role": "effect", "kind": None,
     "keeps": ("finding", "answers"), "materials": ("table", "events"),
     "shapes": {"value": "effect", "score": "effect", "class": "effect",
                "set": "effect"},
     "clues": {"experiment": "intervention"},
     "answers": {"autonomous": False, "collect": "log"}, "traits": ()},
    {"skeleton": "price", "role": "effect", "kind": None,
     "keeps": ("finding", "answers", "solution"),
     "materials": ("table", "events"),
     "shapes": {"value": "effect"},
     "clues": {"experiment": "intervention"},
     "answers": {"autonomous": False, "collect": "log"}, "traits": ()},
    # 順番や割り当ても, 環境の中で 1 つずつ選ぶ行動として学べる. 観測は環境が
    # 1 歩ごとに返す数値の並び (1 次元) だけを読むので, 入力データは表と時系列まで.
    # 画像と点群は読めない. このテンプレートは記録から学ばないので, 軌跡は使わない
    {"skeleton": "policy", "role": "effect", "kind": None,
     "keeps": ("behavior", "solution"),
     "materials": ("environment", "table", "series"),
     "needs": {"materials": ("environment",)},
     "labels": {
         "role": {"effect": "強化学習 (環境の中で試しながら、観測から次の行動"
                  "を決める方策を学ぶ)"},
         "output": {"effect": "行動 (観測ごとに決める次の行動)"},
     },
     "shapes": {"motion": "effect", "class": "effect", "value": "effect",
                "order": "effect", "assignment": "effect", "set": "effect",
                "plan": "effect"},
     "clues": {"reward": "feedback"},
     "answers": {"autonomous": True},
     "also": {"collect": ("simulator", "online")},
     "traits": ("streaming",)},
    # 実演の行動を, 1 時刻ごとの正解の列として当てる (behavior cloning). 先の
    # 何歩かの行動も, 複数の正解の列として一度に出す. 値やクラスは, 好みの点数
    # や, 行動でない正解のこともあるので, 方策を残し, 実演から学ぶときだけ
    # 合う (needs と, 一緒に選んでもよいだけの「正解がある」で分ける)
    *({"skeleton": "column", "role": "predict", "kind": "column",
       "keeps": ("behavior",), "materials": materials,
       "needs": {"clues": ("human",)}, "answers": {}, "also": HUMAN_LABELS,
       "labels": {"role": {"predict": f"{IMITATION_NAME} (人の実演を正解に"
                           "して、観測から先の行動を出す。模倣学習、behavior "
                           "cloning)"}},
       "caution": IMITATION_CAUTION,
       "added": () if materials == ("points",) else (
           *ADDED_MATERIALS, "trajectory"
       ),
       "traits": ("conditioned", "streaming"), **shaped}
      for shaped in (
          {"shapes": {"motion": "value"},
           "clues": {"human": "column", "labels": "column"}},
          {"shapes": {"motion": "value", "value": "value", "series": "value",
                      "class": "class"},
           "clues": {"human": "column"}, "along": ("labels",),
           "needs": {"clues": ("human",), "keeps": ("behavior",)}},
      )
      for materials in (
          ("trajectory", "table", "series", "events"), ("image",),
          ("text",), ("points",), ("wave",),
          *((material,) for material in CONTENT_MATERIALS["array"])
      )),
)

# 「モデル」を足した, テンプレートの表
TEMPLATES = tuple({**row, "keeps": (*row["keeps"], "model")} for row in ROWS)

# derived も成果物として受ける, テンプレートの表 (成果物まで合う
# テンプレートが無いときだけ使う. with_derived)
WIDER_TEMPLATES = tuple(
    {**row, "keeps": (*row["keeps"], *row["derived"])} for row in TEMPLATES
    if row.get("derived")
)

# 役割だけがある問題 (部品の問いより前に答えた問題) の, 成果物
ROLE_KEEPS = {"predict": "answers", "generate": "work", "rank": "answers",
              "group": "finding", "effect": "finding", "act": "behavior"}


def short_label(choice: dict) -> str:
    """
    選択肢の言葉から, 説明の括弧の前までの短い名前を返す関数

    Parameters
    ----------
    choice: dict
        選択肢 (value と label)

    Returns
    ----------
    name: str
        短い名前
    """
    # 説明は半角の空白と括弧で始まる
    name = choice["label"].split(" (")[0]

    return name


def implied_keeps(role: object, autonomous: object = None) -> list:
    """
    役割の答えから, 成果物を返す関数

    部品の問いより前に答えた問題と, 役割から答える書き方のため. 続けて行動
    を選ぶ役割は方策とみなす

    Parameters
    ----------
    role: object
        役割の答え
    autonomous: object = None
        続けて自分で行動を選ぶかの答え

    Returns
    ----------
    keeps: list
        成果物の値の並び (役割が無いか, 合うテンプレートが無いなら空)
    """
    # 強化学習では, 役割が効果の見積もりでも方策とみなす
    kept = ROLE_KEEPS.get(role) if isinstance(role, str) else None
    if role == "effect" and autonomous is True:
        kept = "behavior"
    keeps = [] if kept is None else [kept]

    return keeps


def known_values(axis: str, answer: object) -> list[str]:
    """
    部品の答えのうち, 選択肢の値だけを返す関数

    Parameters
    ----------
    axis: str
        部品の名前 (AXES の名前か traits)
    answer: object
        部品の答え (値の並び)

    Returns
    ----------
    known: list[str]
        選択肢の値 (自分の言葉で書いた答えは除く)
    """
    # 並びでない答えは空 (形は確認が見る)
    allowed = {choice["value"] for choice in AXIS_CHOICES[axis]}
    known = [value for value in answer
             if isinstance(value, str) and value in allowed] if isinstance(
        answer, list
    ) else []

    return known


def own_words(axis: str, answer: object) -> list[str]:
    """
    部品の答えのうち, 自分の言葉で書いたものだけを返す関数

    Parameters
    ----------
    axis: str
        部品の名前 (AXES の名前か traits)
    answer: object
        部品の答え (値の並び)

    Returns
    ----------
    words: list[str]
        選択肢の値でない文字
    """
    # 選択肢の値の残り
    known = known_values(axis, answer)
    words = [value for value in answer
             if isinstance(value, str) and value not in known] if isinstance(
        answer, list
    ) else []

    return words


def matched_values(template: dict, axis: str, answer: object) -> list[str]:
    """
    部品の答えのうち, テンプレートが使う値を返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行 (TEMPLATES の 1 つ)
    axis: str
        部品の名前 (AXES の名前か traits)
    answer: object
        部品の答え

    Returns
    ----------
    matched: list[str]
        テンプレートの表にある値 (入力データは, 読み込むデータに当たる値があれば, 1 件に
        足せる値も. 手がかりは, 合う値があれば, 一緒に選んでもよい値も)
    """
    # 自分の言葉の答えは, テンプレートの表に無いとみなす
    known = known_values(axis, answer)
    matched = [value for value in known if value in template[axis]]
    if matched and axis in BESIDE:
        beside = template.get(BESIDE[axis], ())
        matched = [value for value in known
                   if value in template[axis] or value in beside]

    return matched


def joined_values(template: dict, answers: dict) -> list[str]:
    """
    テンプレートが, 読み込んだデータの 1 件に入力データを足して一緒に使う値を返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    values: list[str]
        入力データの値の並び (読み込んだデータだけで足りるなら空)
    """
    values = matched_values(template, "materials", answers.get("materials"))
    if all(value in template["materials"] for value in values):
        values = []

    return values


def uncovered(template: dict, answers: dict) -> dict[str, list[str]]:
    """
    テンプレートが使わない答えを, 部品ごとに返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES と traits) から答え

    Returns
    ----------
    left: dict[str, list[str]]
        部品の名前から, テンプレートが使わない値と自分の言葉の並び (無い部品は
        入れない)
    """
    # 選択肢の値でテンプレートの表に無いものと, 自分の言葉
    left = {}
    for axis in (*AXES, "traits"):
        answer = answers.get(axis)
        matched = matched_values(template, axis, answer)
        names = [value for value in known_values(axis, answer)
                 if value not in matched] + own_words(axis, answer)
        if names:
            left[axis] = names

    return left


def missed_axes(template: dict, answers: dict) -> list[str]:
    """
    選んだ値をテンプレートが 1 つも使わない部品を返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    missed: list[str]
        部品の名前の並び (答えていない部品と, テンプレートが何も受け取らない入力データは
        見ない)
    """
    missed = [axis for axis in AXES
              if isinstance(answers.get(axis), list) and answers[axis]
              and template[axis]
              and not matched_values(template, axis, answers[axis])]

    return missed


def role_rows(
    role: object, autonomous: object = None,
    rows: Sequence[dict] = TEMPLATES
) -> list[dict]:
    """
    テンプレートの行のうち, 役割の答えに合うものを返す関数

    効果の見積もりと方策は同じ役割の値なので, 続けて自分で行動を選ぶかの
    答えで分ける

    Parameters
    ----------
    role: object
        役割の答え
    autonomous: object = None
        続けて自分で行動を選ぶか (方策か) の答え (答える前は None)
    rows: Sequence[dict] = TEMPLATES
        選ぶ元のテンプレートの行

    Returns
    ----------
    found: list[dict]
        その役割の行の並び (方策かの答えに合う行が無ければ, 役割の行の全て)
    """
    chosen = [row for row in rows if row["role"] == role]
    found = [row for row in chosen if isinstance(autonomous, bool)
             and row["answers"].get("autonomous") is autonomous] or chosen

    return found


def missing_needs(template: dict, answers: dict) -> dict[str, list[str]]:
    """
    テンプレートが学習するのに要るのに, 答えに無いものを, 部品ごとに返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES) から答え (GIVEN に, ほかの問いの答えから分かる
        もの. SHORT に, 入れたデータに足りないもの)

    Returns
    ----------
    lacking: dict[str, list[str]]
        部品の名前から, 答えに無い値の並び (そろっている部品と, まだ
        答えていない部品は入れない)
    """
    # 答え終えた部品だけの, 足りない値
    lacking = {}
    for axis, needed in template.get("needs", {}).items():
        answer = answers.get(axis)
        known = [*known_values(axis, answer),
                 *answers.get(GIVEN, {}).get(axis, ())]
        short = answers.get(SHORT, {}).get(axis, {})
        names = [value for value in needed
                 if value not in known or value in short]
        if isinstance(answer, list) and answer and names:
            lacking[axis] = names

    return lacking


def is_near(template: dict, answers: dict) -> bool:
    """
    テンプレートを学習のコードの始点にできるかを返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    near: bool
        入力データと出すものの形で選んだ値を 1 つは使い, 成果物と手がかりの
        うち全く使わないものが 1 つまでか (答えていない部品と, テンプレートが何も
        受け取らない入力データは見ない). テンプレートに要るものが答えに無いことも, 使わない
        もの 1 つと数える
    """
    # 入力と出力が合わなければ始点にもならない
    missed = missed_axes(template, answers)
    lacking = missing_needs(template, answers)
    near = len(missed) + len(lacking) <= 1 and not any(
        axis in SHAPING for axis in missed
    )

    return near


def distance(template: dict, answers: dict) -> tuple[int, int, int, int]:
    """
    部品の答えからテンプレートまでの遠さを返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES と traits) から答え

    Returns
    ----------
    cost: tuple[int, int, int, int]
        使わない答えがあるか, 全く使わない部品と足りないものの数, 足りない
        ものの数, 使わない答えの数 (小さいほど近い. 足りないものがそろえば
        答えの全てに合うテンプレートは, 使わない答えのあるテンプレートより先. ほかは, 同じ
        数なら学べるテンプレートが先)
    """
    lacking = len(missing_needs(template, answers))
    unused = sum(map(len, uncovered(template, answers).values()))
    cost = (int(unused > 0), len(missed_axes(template, answers)) + lacking,
            lacking, unused)

    return cost


def with_derived(
    answers: dict, rows: Sequence[dict], wider: Sequence[dict]
) -> list[dict]:
    """
    成果物だけが違うテンプレートも使えるようにした, テンプレートの表を返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES と traits) から答え
    rows: Sequence[dict]
        テンプレートの行
    wider: Sequence[dict]
        derived も成果物として受ける行 (WIDER_TEMPLATES か, それを
        分けたもの)

    Returns
    ----------
    table: list[dict]
        wider のうち使わない答えの無い行 (要るものが答えに無い行も, 何が
        足りないかを伝えるために含む) と, rows の並び. 成果物まで合う
        テンプレートが rows にあれば, rows だけ (そちらを使うため)
    """
    # derived を選んでいない課題 (ふつうの予測など) では, 判定を増やさない
    kept = set(known_values("keeps", answers.get("keeps")))
    fits = [row for row in wider
            if kept & set(row["derived"]) and not uncovered(row, answers)]
    if fits and any(is_exact(row, answers) for row in rows):
        fits = []
    table = [*fits, *rows]

    return table


def derived_values(template: dict, answers: dict) -> list[str]:
    """
    成果物のうち, テンプレートが作るモデルを使って自分で求めるものを
    返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    values: list[str]
        値の並び (derived を成果物として受ける行 (WIDER_TEMPLATES) で
        なければ空)
    """
    values = [value for value
              in matched_values(template, "keeps", answers.get("keeps"))
              if value in template.get("derived", ())]

    return values


def near_templates(answers: dict) -> list[dict]:
    """
    部品の答えに近いテンプレートを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    templates: list[dict]
        学習のコードの始点にできるテンプレートの行の並び (TEMPLATES の順. 何も答えて
        いなければ全て. 成果物だけが違うテンプレートが使えるときは, それを
        先頭に足す. with_derived)
    """
    # 使わない答えのあるテンプレートも含む
    table = with_derived(answers, TEMPLATES, WIDER_TEMPLATES)
    templates = [template for template in table
                 if is_near(template, answers)]

    return templates


def is_exact(template: dict, answers: dict) -> bool:
    """
    テンプレートが部品の答えの全てを使い, 要るものもそろっているかを返す関数

    Parameters
    ----------
    template: dict
        テンプレートの行
    answers: dict
        部品の名前 (AXES と traits) から答え

    Returns
    ----------
    exact: bool
        使わない答えも, 自分の言葉の答えも, 足りないものも無いか
    """
    exact = not uncovered(template, answers) and not missing_needs(
        template, answers
    )

    return exact


def exact_templates(answers: dict) -> list[dict]:
    """
    部品の答えの全てを使うテンプレートを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES と traits) から答え

    Returns
    ----------
    templates: list[dict]
        テンプレートの行の並び (TEMPLATES の順. 何も答えていなければ全て). 成果物まで合うテンプレートが無ければ,
        成果物だけが違うテンプレート
        (WIDER_TEMPLATES の行). 要るものが答えに無いテンプレートは, 学習できないので
        入れない
    """
    # 使わない答えも足りないものも無いテンプレートだけ
    table = with_derived(answers, TEMPLATES, WIDER_TEMPLATES)
    templates = [template for template in table
                 if is_exact(template, answers)]

    return templates


def language_kind(answers: dict) -> Optional[str]:
    """
    続きを書く形の言語モデルの調整として組み立てられる課題の, 学ぶ答えの出ど
    ころを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    kind: Optional[str]
        LANGUAGE_KINDS の値 (LANGUAGE_FORMS のほかの値か, 自分の言葉の答えが
        あれば None)
    """
    for axis, allowed in LANGUAGE_FORMS.items():
        known = known_values(axis, answers.get(axis))
        if not known or not set(known) <= set(allowed) or (
            own_words(axis, answers.get(axis))
        ):
            return None
    if not {"text", "code"} & set(answers["materials"]):
        return None
    kind = next(kind for clue, kind in LANGUAGE_KINDS.items()
                if clue in answers["clues"])

    return kind


def tunes_language(answers: dict) -> bool:
    """
    続きを書く形の言語モデルの調整を, 先に勧める課題かを返す関数

    正解の文があって, 成果物が 1 件ごとの答えや生成物なら, 翻訳や要約の
    テンプレートで足りるので, 先には勧めない

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    tunes: bool
        先に勧めるなら True
    """
    kind = language_kind(answers)
    tunes = kind is not None and (
        kind != "answers"
        or known_values("keeps", answers["keeps"]) == ["model"]
    )

    return tunes


def motion_kind(answers: dict) -> Optional[str]:
    """
    方策を決める課題のうち, 式の例から組み立てられるものの名前を返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    kind: Optional[str]
        MOTION_FORMS のキー (合うものが無いか, 自分の言葉の答えがあれば None).
        障害物を避ける道は記録が要らないので, 入力データに答えていなくても合う
    """
    if any(own_words(axis, answers.get(axis)) for axis in AXES):
        return None
    known = {axis: known_values(axis, answers.get(axis)) for axis in AXES}
    kind = next((name for name, form in MOTION_FORMS.items() if all(
        set(known[axis]) <= set(form[axis])
        and (known[axis] or axis == "materials" and name == "path")
        for axis in AXES
    ) and all(value in known[axis] for axis, value in form["needs"].items())),
                None)

    return kind


def forecasts_field(answers: dict) -> bool:
    """
    課題の形の答えが, 次の時刻の場を予測する式の例から組み立てられるかを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    fits: bool
        入力データに場を選び, ほかの答えも FIELD_FORM に収まるか (答えていない部品か,
        自分の言葉の答えがあれば False)
    """
    known = {axis: known_values(axis, answers.get(axis)) for axis in AXES}
    axis, value = FIELD_NEEDS
    fits = value in known[axis] and all(
        known[axis] and set(known[axis]) <= set(FIELD_FORM[axis])
        and not own_words(axis, answers.get(axis)) for axis in AXES
    )

    return fits


def makes_solid(answers: dict) -> bool:
    """
    課題の形の答えが, 写真から 3D の形を作る式の例から組み立てられるかを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    fits: bool
        入力データに画像を選び, 出すものの形が 3D の形だけなら True
    """
    fits = "image" in known_values("materials", answers.get("materials")) and (
        answers.get("shapes") == ["three_d"]
    )

    return fits


def gives_places(answers: dict) -> bool:
    """
    出すものの形の答えが, 位置ごとの値かクラスだけかを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    fits: bool
        位置ごとの値か, 位置ごとのクラスか, その両方だけなら True
    """
    shapes = known_values("shapes", answers.get("shapes"))
    fits = bool(shapes) and {*shapes} <= {"map", "dense"}

    return fits


def values_points(answers: dict) -> bool:
    """
    課題の形の答えが, 点ごとの値を求める式の例から組み立てられるかを返す関数

    Parameters
    ----------
    answers: dict
        部品の名前 (AXES) から答え

    Returns
    ----------
    fits: bool
        入力データに点群かメッシュを選び, 出すものの形が位置ごとの値かクラスだけなら True
    """
    materials = known_values("materials", answers.get("materials"))
    fits = bool({"points", "geometry"} & {*materials}) and (
        gives_places(answers)
    )

    return fits


def answer_names(axis: str, answer: object) -> list[str]:
    """
    部品の答えを, 画面の選択肢の言葉にする関数

    Parameters
    ----------
    axis: str
        部品の名前 (AXES の名前か traits)
    answer: object
        部品の答え (値の並び)

    Returns
    ----------
    names: list[str]
        選択肢の名前 (説明の括弧の前まで) と, 自分の言葉の並び
    """
    # 選択肢に無い文字はそのまま
    labels = {choice["value"]: short_label(choice)
              for choice in AXIS_CHOICES[axis]}
    names = [labels.get(value, str(value)) for value in answer] if isinstance(
        answer, list
    ) else []

    return names


def unused_text(left: dict[str, list[str]]) -> str:
    """
    テンプレートが使わない答えを, 画面の文にする関数

    Parameters
    ----------
    left: dict[str, list[str]]
        部品の名前から, テンプレートが使わない答え (uncovered の結果)

    Returns
    ----------
    text: str
        「入力データの「文」」の形の並び (使わない答えが無ければ空の文字)
    """
    # 部品ごとに, 答えを「」で囲んで並べる
    text = "、".join(
        f"{FORM_NAMES[axis]}の"
        + "".join(f"「{name}」" for name in answer_names(axis, values))
        for axis, values in left.items()
    )

    return text


def shared_label(
    name: str, value: object, rows: list[dict]
) -> Optional[str]:
    """
    選択肢の言葉の代わりに出す, テンプレートの言葉を返す関数

    Parameters
    ----------
    name: str
        段の中の項目の名前 (role か output)
    value: object
        選択肢の値
    rows: list[dict]
        テンプレートの行

    Returns
    ----------
    label: Optional[str]
        テンプレートの表の labels の言葉 (全ての行が同じ言葉を持つときだけ. 他は
        None)
    """
    labels = {row.get("labels", {}).get(name, {}).get(value) for row in rows}
    label = labels.pop() if len(labels) == 1 else None

    return label


def role_label(role: str, rows: list[dict]) -> str:
    """
    役割の値から, そのテンプレートの画面の名前を返す関数

    Parameters
    ----------
    role: str
        役割の値
    rows: list[dict]
        その役割のテンプレートの行

    Returns
    ----------
    name: str
        名前 (方策のテンプレートだけなら「強化学習」. 知らない値はそのままの文字)
    """
    label = shared_label("role", role, rows)
    name = (ROLE_NAMES.get(role, role) if label is None
            else short_label({"label": label}))

    return name


def needs_sentences(
    lacking: dict[str, list[str]], answers: dict
) -> list[str]:
    """
    テンプレートに要るのに答えに無いものを, 画面の文にする関数

    Parameters
    ----------
    lacking: dict[str, list[str]]
        部品の名前から, 答えに無い値 (missing_needs の結果)
    answers: dict
        部品の名前 (AXES) から答え (SHORT に, 入れたデータに足りないもの)

    Returns
    ----------
    sentences: list[str]
        「「環境やシミュレータ」が無いと、このテンプレートでは学べません。」の形の文と
        理由の並び (足りないものが無ければ空)
    """
    # 足りないものごとに, 事実と理由. データを入れていれば, その中身の事実
    sentences = []
    for axis, values in lacking.items():
        short = answers.get(SHORT, {}).get(axis, {})
        for value, name in zip(values, answer_names(axis, values)):
            fact = short.get(value, f"「{name}」が無いと")
            sentences += [f"{fact}、このテンプレートでは学べません。",
                          *NEED_REASONS.get((axis, value), ())]

    return sentences


def needs_text(lacking: dict[str, list[str]], answers: dict) -> str:
    """
    テンプレートに要るのに答えに無いものを, 1 続きの画面の文にする関数

    Parameters
    ----------
    lacking: dict[str, list[str]]
        部品の名前から, 答えに無い値 (missing_needs の結果)
    answers: dict
        部品の名前 (AXES) から答え (SHORT に, 入れたデータに足りないもの)

    Returns
    ----------
    text: str
        needs_sentences の文をつないだもの (足りないものが無ければ空の文字)
    """
    text = "".join(needs_sentences(lacking, answers))

    return text


def misfit_text(
    role: str, answers: dict, autonomous: object = None
) -> str:
    """
    役割のテンプレートが, どの答えに合わないかを画面の文にする関数

    Parameters
    ----------
    role: str
        役割の値
    answers: dict
        部品の名前 (AXES) から答え
    autonomous: object = None
        続けて自分で行動を選ぶか (方策か) の答え (答える前は None)

    Returns
    ----------
    text: str
        画面の文 (その役割のテンプレートが無ければ, まだ無いことを伝える)
    """
    # 合わない部品が最も少ないテンプレート. 同じ数で合わない部品が違うなら, 1 つの
    # 答えではなく組み合わせが合わない
    rows = role_rows(role, autonomous)
    misses = [missed_axes(template, answers) for template in rows]
    if not misses:
        text = f"「{ROLE_NAMES.get(role, role)}」のテンプレートは、まだありません。"
        return text
    fewest = min(map(len, misses))
    closest = [row for row, missed in zip(rows, misses)
               if len(missed) == fewest]
    least = [missed for missed in misses if len(missed) == fewest]
    left = {axis: known_values(axis, answers[axis])
            + own_words(axis, answers[axis]) for axis in AXES
            if any(axis in missed for missed in least)}
    joint = "という答え" if all(missed == least[0] for missed in least) else (
        "という答えの組み合わせ"
    )
    text = (f"「{role_label(role, closest)}」のテンプレートは、{unused_text(left)}"
            f"{joint}に合いません。")

    # 合わない答えとは別の, 足りないものの文
    if len(closest) == 1:
        text += needs_text(missing_needs(closest[0], answers), answers)

    return text
