"""
何の問題かの名前を読み, その問題なら決まる段の答えを返す

学習のコードを書き出せる問題だけを置く. 問題を足すときは, この表に名前と答えを
足す
"""

import re
import unicodedata
from typing import Any, Optional

from ml_quest.frames import ASSEMBLY_PAIRS

# 続きを書く形の言語モデルを調整する問題から, 手がかりの値 (form.py の
# LANGUAGE_KINDS) と, 要るデータの呼び方
LANGUAGE_NAMES = {
    "言語モデルの追加学習": ("labels", "質問と正解の答えの列がある表か、会話の列がある表"),
    "言語モデルの選好の学習": ("human", "質問と、選ばれた答えと、選ばれなかった答えの列が"
                    "ある表"),
    "言語モデルの継続事前学習": ("self", "文の列がある表"),
    "言語モデルの蒸留": ("teacher", "質問と答えの列がある表か、会話の列がある表"),
}

# 同じ名前のファイルをフォルダに分けて置いたデータから, 式を作る問題と, 要るデータの呼
# び方
PAIRED_NAMES = {
    "画像の変換": "同じ名前の画像を、入力と正解のフォルダに分けて置いたデータ",
    "音源分離": "同じ名前の音声を、混ざった音と分けた音のフォルダに分けて置いたデータ",
}

# 何の問題かの名前から, その問題なら必ず同じになる段の答え. ここに無い問題は
# 段の答えを決めない. None は, その問題では聞かない問い
KIND_ANSWERS: dict[str, dict[str, Optional[str]]] = {
    "分類": {"role": "predict", "output": "class", "target.kind": "column",
             "task": "classification"},
    "回帰": {"role": "predict", "output": "value", "target.kind": "column",
             "task": "regression"},
    "時系列予測": {"role": "predict", "output": "value",
                   "target.kind": "column", "task": "forecasting"},
    **{name: {"role": role, "output": output, "target.kind": target,
              "task": None}
       for name, role, output, target in (
           ("領域分割", "predict", "region", "mask"),
           ("点群の生成", "predict", "shape", "point_cloud"),
           ("文の生成", "predict", "text", "text"),
           ("音声の区間検出", "predict", "segments", "segments"),
           ("音声の変換", "predict", "audio", "audio"),
           ("数値の配列の予測", "predict", "array", "array"),
           ("異常検知", "predict", "value", "anomaly"),
           ("画像の生成", "generate", "image", "image"),
           ("合成データの生成", "generate", "table", "table"),
           ("推薦", "rank", "ranking", None),
           ("強化学習", "effect", "effect", None),
       )},
    # 実演の行動の列を正解にする回帰. 回帰とは KIND_MARKS で見分ける
    "模倣学習": {"role": "predict", "output": "value", "target.kind": "column",
             "task": "regression"},
    # 座標の列を正解にする回帰
    "キーポイント検出": {"role": "predict", "output": "position",
                 "target.kind": "column", "task": "regression"},
    # 学習の目標の式を, アプリがデータから作る問題 (DRAFTED_DATA)
    **{name: {"role": "compose", "output": None, "target.kind": None,
              "task": None}
       for name in ("点群の領域分割", "点ごとの値の予測", "場の時間変化の予測",
                    *LANGUAGE_NAMES, *PAIRED_NAMES)},
}

# 学習の目標の式をアプリが作る問題の, 要るデータの呼び方
DRAFTED_DATA = {
    "点群の領域分割": "点群と、点の順に並べたクラスの番号の組",
    "点ごとの値の予測": "点群と、点の順に並べた値の組",
    "場の時間変化の予測": "計算ごとに、場を時刻の順に並べた数値の配列",
    **{name: data for name, (_, data) in LANGUAGE_NAMES.items()},
    **PAIRED_NAMES,
}

# 入力が 2 種類以上あると, 1 種類しか使わないテンプレートの代わりに, 式を作って組む
# 問題と, そのときの形の答え
ARRAYS = "数値の配列の予測"
ARRAY_MARKS = {"keeps": ["answers"], "materials": ["field"],
               "shapes": ["field"], "clues": ["labels"]}

# 決まった書き方の文として書き出す問題から, 出すものの形の値 (form.py の
# WRITTEN_SHAPES). 学習のコードは「文の生成」と同じ
WRITTEN_KINDS = {"図面の生成": "drawing", "プログラムの生成": "program",
                 "構造データの生成": "graph", "手順の生成": "plan"}
KIND_ANSWERS |= {name: KIND_ANSWERS["文の生成"] for name in WRITTEN_KINDS}

# 段の答えが同じ問題を見分けるための答え
KIND_MARKS: dict[str, dict[str, Any]] = {
    "強化学習": {"autonomous": True},
    "キーポイント検出": {"output": "position"},
    "模倣学習": {"keeps": ["behavior"], "shapes": ["motion"],
             "clues": ["human"]},
    "点群の領域分割": {"keeps": ["answers"], "materials": ["points"],
                "shapes": ["dense"], "clues": ["labels"]},
    "点ごとの値の予測": {"keeps": ["answers"], "materials": ["points"],
                 "shapes": ["map"], "clues": ["labels"]},
    "場の時間変化の予測": {"keeps": ["answers"], "materials": ["field"],
                  "shapes": ["field"], "clues": ["simulation"]},
    **{name: {"shapes": [shape]} for name, shape in WRITTEN_KINDS.items()},
    **{name: {"keeps": ["model"], "materials": ["text"], "shapes": ["text"],
              "clues": [clue]} for name, (clue, _) in LANGUAGE_NAMES.items()},
    "画像の変換": {"keeps": ["answers"], "materials": ["image"],
              "shapes": ["image"], "clues": ["labels"]},
    "音源分離": {"keeps": ["answers"], "materials": ["wave"],
             "shapes": ["series"], "clues": ["labels"]},
}

# 問題の, より広い言い方. 前からある問題では, どちらの名前でも同じ問題とみなす
BROADER_KINDS = {"模倣学習": "回帰", "キーポイント検出": "回帰",
                 **dict.fromkeys(WRITTEN_KINDS, "文の生成")}

# 何の問題かが決まれば, 答えが無いときに入れる段の答え
COLUMN_DEFAULTS = {"unit": "row", "target.source": "column"}
KIND_DEFAULTS: dict[str, dict[str, str]] = {
    "分類": {**COLUMN_DEFAULTS, "evaluation.metric": "accuracy"},
    "回帰": {**COLUMN_DEFAULTS, "evaluation.metric": "mae"},
    "時系列予測": {**COLUMN_DEFAULTS, "evaluation.metric": "mae"},
    "領域分割": {"unit": "pair", "target.source": "files",
             "evaluation.metric": "iou"},
    "点群の生成": {"unit": "bundle", "target.source": "files",
              "evaluation.metric": "chamfer"},
    # 翻訳や要約では, 正しくても言い回しが違う文がある. 文字の違いを数える cer で
    # は選ばない (NAME_METRICS). 仮の作り方は微調整. 一から学ぶと, 文を番号にする手
    # 順が決まらず, 多くの文も要る
    **{name: {**COLUMN_DEFAULTS, "method": "finetune",
              "evaluation.metric": "loss"}
       for name in ("文の生成", *WRITTEN_KINDS)},
    "音声の区間検出": {**COLUMN_DEFAULTS, "evaluation.metric": "segment_error"},
    "音声の変換": {**COLUMN_DEFAULTS, "evaluation.metric": "si_sdr"},
    "数値の配列の予測": {**COLUMN_DEFAULTS, "evaluation.metric": "rmse"},
    "異常検知": {"unit": "row", "target.source": "none",
             "anomaly.score": "autoencoder", "evaluation.metric": "loss"},
    # fid は追加のライブラリと重みが要るので, 選んだときだけ使う
    "画像の生成": {"unit": "row", "target.source": "self",
              "evaluation.metric": "loss"},
    "合成データの生成": {"unit": "row", "target.source": "self",
                 "evaluation.metric": "column_distance"},
    "推薦": {"unit": "query", "target.source": "feedback",
           "evaluation.metric": "ndcg"},
    "強化学習": {"unit": "row", "target.source": "feedback",
             "evaluation.metric": "reward"},
    "模倣学習": {**COLUMN_DEFAULTS, "evaluation.metric": "mae"},
    "キーポイント検出": {**COLUMN_DEFAULTS, "evaluation.metric": "position_error"},
    # 最も良いモデルを選ぶ値は, 式と一緒に決まる
    "点群の領域分割": {}, "点ごとの値の予測": {},
    # 1 つのファイルを, 1 回の計算の全ての時刻とみなす
    "場の時間変化の予測": {"stacked": "times"},
    **{name: {} for name in (*LANGUAGE_NAMES, *PAIRED_NAMES)},
}

# 同じ問題でも, 名前によって替わる指標 (話した言葉は, 書き起こしが 1 つに決まる)
NAME_METRICS = {"音声認識": "cer", "文字起こし": "cer"}

# 学習のコードを作れるデータの種類 (問題の設定の input_kind_of の値). ここに無い問題
# は, データの種類で断らない
KIND_INPUTS: dict[str, tuple[str, ...]] = {
    "領域分割": ("image", "capture"), "画像の生成": ("image",),
    "異常検知": ("table",), "合成データの生成": ("table",), "推薦": ("table",),
    "模倣学習": ("table",),
    **dict.fromkeys(("文の生成", *WRITTEN_KINDS), ASSEMBLY_PAIRS["文"]["inputs"]),
    "音声の区間検出": ASSEMBLY_PAIRS["時間の区間"]["inputs"],
    "音声の変換": ASSEMBLY_PAIRS["ノイズ除去"]["inputs"],
    "数値の配列の予測": ASSEMBLY_PAIRS["数値の配列"]["inputs"],
}

# INPUT_NAMES の呼び方では足りない, 学習のコードを作れるデータの呼び方
DATA_NAMES = {"模倣学習": "ロボットの実演の記録 (LeRobot の形のフォルダ) か表"}

# データの種類が分からないと, どの学習のコードにするかが決まらない問題
DATA_FIRST = ("文の生成", *WRITTEN_KINDS, "音声の区間検出", "音声の変換",
              "数値の配列の予測")

# 1 件の中身の種類から, 分類の名前の頭に付ける言葉
CONTENT_WORDS = {"image": "画像", "text": "文章", "audio": "音声",
                 "pointcloud": "点群", "array": "数値の配列",
                 "graph": "グラフ"}

# 決まった書き方の文として書き出すものの呼び方 (「の」を省いた言い方も読む)
WRITTEN_NAMES = {
    kind: (f"{word}生成", *(f"{name}{end}" for end in ("の生成", "生成")
                          for name in names))
    for kind, word, names in (
        ("図面の生成", "図面", ("間取り図", "回路図", "SVG", "IFC", "BIMモデル")),
        ("プログラムの生成", "プログラム", ("コード", "SQL", "数式")),
        ("構造データの生成", "構造データ", ("構造化データ", "JSON", "知識グラフ",
                                "シーングラフ")),
        ("手順の生成", "手順", ("作業手順", "操作手順", "手順書")),
    )
}

# 言語モデルの呼び方と, 調整の仕方の言い方
LANGUAGE_WORDS = ("言語モデル", "LLM", "SLM", "対話モデル", "チャットモデル",
                  "チャットボット", "GPT", "Llama", "Qwen", "Gemma", "Mistral")
TUNING_WORDS = {
    "言語モデルの追加学習": ("追加学習", "追加の学習", "微調整", "教師あり微調整",
                   "ファインチューニング", "教師ありファインチューニング", "ファインチューン",
                   "fine-tuning", "finetuning", "指示チューニング", "指示学習",
                   "調整", "SFT", "LoRA"),
    "言語モデルの選好の学習": ("選好の学習", "選好学習", "選好の調整", "選好最適化", "アラインメント",
                    "アライメント", "DPO"),
    "言語モデルの継続事前学習": ("継続事前学習", "継続的な事前学習", "継続学習", "ドメイン適応"),
    "言語モデルの蒸留": ("蒸留", "知識蒸留"),
}

# 言語モデルの名前に付く, 版と大きさの番号 (GPT-4, Llama 3.1 8B など)
MODEL_NUMBERS = re.compile(
    r"(gpt|llama|qwen|gemma|mistral)[-_v]*\d[-_.\da-z]*")

# KIND_ANSWERS の問題の別の言い方 (空白は見ない). 名前の終わりだけで見分け
# ると, 「ロジスティック回帰」や「画素ごとの分類」を取り違えるので, 決まった
# 名前だけを読む
KIND_ALIASES = {
    "クラス分類": "分類", "2クラス分類": "分類", "二値分類": "分類",
    "多クラス分類": "分類", "時系列の予測": "時系列予測",
    **{f"{word}{joint}分類": "分類" for joint in ("の", "")
       for word in (*CONTENT_WORDS.values(), "写真", "文", "文書",
                    "テキスト", "音", "表の行")},
    **{name: kind for kind, names in {
        "領域分割": ("画像の領域分割", "画像領域分割", "画像のセグメンテーション",
                 "画像セグメンテーション", "セマンティックセグメンテーション", "画素ごとの分類"),
        "点群の生成": ("点群生成", "点群の再構成", "画像からの点群の生成",
                  "3次元再構成", "三次元再構成", "3D再構成", "3次元の再構成",
                  "3Dの再構成",
                  *(f"{word}からの{size}再構成" for word in ("画像", "写真")
                    for size in ("3次元", "三次元", "3D"))),
        "点群の領域分割": (*(f"{size}{name}" for size in (
            "", "3D", "3次元", "三次元", "LiDAR", "LiDARの") for name in (
                "点群の領域分割", "点群のセグメンテーション", "点群セグメンテーション")),
                    "点群のセマンティックセグメンテーション", "点群の部品分割",
                    "点ごとの分類", "点群の点ごとの分類"),
        "点ごとの値の予測": ("点ごとの値の回帰", "点ごとの回帰", "点群の点ごとの回帰",
                     "各点の値の予測", "点群の各点の値の予測"),
        "場の時間変化の予測": ("場の時間発展の予測", "次の時刻の場の予測",
                      *(f"{word}場の時間{change}の予測" for word in (
                          "流れ", "速度", "流速", "圧力", "温度", "濃度", "応力",
                          "電", "磁", "電磁") for change in ("変化", "発展"))),
        "文の生成": ("文章の生成", "文章生成", "テキスト生成", "テキストの生成",
                 "音声認識", "文字起こし", "翻訳", "機械翻訳", "要約",
                 "文章の要約", "文章要約", "画像の説明文の生成"),
        "図面の生成": (*WRITTEN_NAMES["図面の生成"], *(
            f"CAD{name}{end}" for end in ("の生成", "生成") for name in (
                "", "の図面", "図面", "の操作", "の操作列", "の操作の手順", "の操作手順",
                "のプログラム", "プログラム", "のモデル", "モデル", "データ"))),
        "プログラムの生成": (*WRITTEN_NAMES["プログラムの生成"], "text-to-SQL",
                     "Text-to-SQL", "数式の認識", "数式認識"),
        "構造データの生成": (*WRITTEN_NAMES["構造データの生成"], "情報抽出", "情報の抽出",
                     "構造化データの抽出"),
        "手順の生成": WRITTEN_NAMES["手順の生成"],
        **{kind: (*(f"{model}{joint}{word}" for model in LANGUAGE_WORDS
                    for joint in ("の", "", "を") for word in words),)
           for kind, words in TUNING_WORDS.items()},
        "音声の区間検出": ("音声区間検出", "発話区間検出", "発話区間の検出",
                    "話者ダイアライゼーション"),
        "音声の変換": ("音声強調", "音声の雑音除去", "音声の雑音の除去",
                  "音声のノイズ除去", "音声のノイズの除去"),
        "数値の配列の予測": ("配列の予測", "場の予測", "サロゲートモデル",
                     "代理モデル", "シミュレーションの代理モデル",
                     "計算の結果をまねる予測", "シミュレーションの結果の予測",
                     "逆問題", "信号の復元", "複素数の配列の予測"),
        "異常検知": ("異常検出", "外れ値検知", "外れ値検出", "外れ値の検出"),
        "画像の生成": ("画像生成",),
        "画像の変換": ("画像変換", "画像から画像への変換", "画像の復元", "画像復元", "画像の修復",
                  "画像修復", "画像の補完", "画像のインペインティング", "画像の高画質化",
                  "高解像度化", "色付け", "カラー化", "超解像", "画像の超解像", "超解像化",
                  "超解像度化", "超解像処理", "インペインティング", "画像のデノイジング",
                  *(f"{word}{noise}{joint}除去"
                    for word in ("画像", "画像の", "写真", "写真の")
                    for noise in ("ノイズ", "雑音", "ぼけ")
                    for joint in ("", "の", "を"))),
        "音源分離": ("音源の分離", "音の分離", "音声の分離", "音声分離", "混ざった音の分離",
                 "混合音の分離", "ボーカル抽出", "ボーカルの抽出", "ボーカル分離",
                 "ボーカルの分離"),
        "合成データの生成": ("合成データ生成", "表の生成", "表データの生成"),
        "推薦": ("レコメンド", "レコメンデーション", "推薦システム"),
        "キーポイント検出": ("キーポイントの検出", "キーポイント推定", "キーポイントの推定",
                     "ランドマーク検出", "ランドマークの検出", "特徴点検出", "特徴点の検出",
                     "姿勢推定", "骨格推定", "骨格検出", "関節位置の推定", "座標の予測",
                     "座標の回帰", "座標回帰", "把持位置の予測", "把持位置の推定",
                     "把持位置推定", "把持点の検出", "把持点検出", "つかむ位置の予測"),
        "模倣学習": ("動作の模倣", "動作の模倣学習", "行動クローニング",
                 "実演からの学習"),
    }.items() for name in names},
}

# 名前を決まった言い方だけで読む問題. ほかの問題は, 前に「肺の領域分割」のような対象
# の言葉が付いてもよい
EXACT_KINDS = ("分類", "回帰", "時系列予測")

# 前に「の」で言葉が付くと, 予定の表や, 塩基の並びのような別の意味になる言い方
EXACT_ENDS = ("表の生成", "配列の予測")

# 前に付くと, 受け取るデータが替わって別の問題になる言葉. 「文章からの画像の生成」の
# ように, 何を元にするかを書いた名前も別の問題とみなす
OTHER_DATA = ("画像", "写真", "動画", "映像", "カメラ", "外観", "文章", "文書",
              "テキスト", "言語", "言語モデル", "対話", "音", "波形", "時系列",
              "点群", "lidar", "3d", "3次元", "三次元", "グラフ", "から")

# 文を書き出す問題が読めるデータの言葉
WRITER_DATA = ("画像", "写真", "文章", "文書", "テキスト", "言語", "言語モデル", "対話",
               "音", "から")

# 問題ごとの, 前に付いても問題が替わらない OTHER_DATA の言葉 (推薦は, 勧める物が動
# 画や文書でも, 学習に使うのは反応の表)
OWN_DATA = {"領域分割": ("画像", "写真", "カメラ", "外観"),
            "推薦": OTHER_DATA[:-1],
            **dict.fromkeys(("文の生成", *WRITTEN_KINDS), WRITER_DATA),
            "図面の生成": (*WRITER_DATA, "カメラ", "3d", "3次元", "三次元"),
            "キーポイント検出": ("画像", "写真", "外観", "点群", "lidar", "3d",
                         "3次元", "三次元", "から"),
            **{name: ("文章", "文書", "テキスト", "言語", "言語モデル", "対話", "から")
               for name in LANGUAGE_NAMES},
            "画像の変換": ("画像", "写真", "カメラ", "外観", "から"),
            "音源分離": ("音", "から"),
            "模倣学習": ("画像", "写真", "カメラ", "言語", "から"),
            **{kind: ("点群", "lidar", "3d", "3次元", "三次元", "から")
               for kind in ("点群の領域分割", "点ごとの値の予測", "場の時間変化の予測")}}

# OTHER_DATA のほかに, 問題ごとに, 前に付くと別の問題になる言葉 (人の受け答えや文章を
# まねるのは, 動作の記録からは学べない. 断層の画像から作るのは, 点の集まりでなく中身
# の詰まった立体. 分子の構造は, 決まった書き方の文でなく原子の位置)
OWN_OTHERS = {"模倣学習": ("llm", "gpt", "チャット", "会話", "応答", "返答", "回答",
                       "文体", "口調", "発言", "発話", "話し方"),
              "キーポイント検出": ("6d", "6自由度", "分子", "タンパク", "蛋白", "原子",
                        "結晶"),
              # 強化学習と, 答えの文を書かないモデルは, 学び方が違う
              **{name: ("視覚", "vlm", "マルチモーダル", "タンパク", "蛋白", "分子",
                        "ゲノム", "塩基", "dna", "核酸", "アミノ酸", "ペプチド",
                        "smiles", "強化学習", "rlhf", "報酬", "埋め込み", "マスク",
                        "拡散", "bert", "エンコーダ") for name in LANGUAGE_NAMES},
              "構造データの生成": ("タンパク", "蛋白", "分子", "結晶"),
              # 画像のファイルでなく, 数値の配列で持つデータ
              "画像の変換": ("流れ場", "温度場", "速度場", "圧力場", "風速", "電磁場",
                        "圧力の", "速度の", "電波の", "信号の", "気象データ", "降水量",
                        "標高"),
              "音源分離": ("脳波", "筋電", "心電", "地震"),
              "点群の生成": ("ct", "mr", "x線", "断層", "タンパク", "蛋白",
                       "分子")}

# OWN_OTHERS のうち, 決まった言い方でだけ別の問題になる言葉 (物の姿勢は, 位置のほか
# に向きも出す. 「物体の把持位置の予測」は位置だけでよい)
END_OTHERS = {"姿勢推定": ("物体", "衛星", "機体", "自己", "頭部", "imu"),
              # 信号の特徴点は, 座標でなく時刻
              **{name: ("心電図", "脈波", "波形", "信号", "ecg")
                 for name in ("特徴点検出", "特徴点の検出")}}


def plain_name(kind: str) -> str:
    """
    問題の名前を, 空白と全角の英数字の違いを除いた形にそろえる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前

    Returns
    ----------
    name: str
        そろえた名前
    """
    name = "".join(unicodedata.normalize("NFKC", kind).split())

    return name


def takes_other_data(
    kind: str, end: str, same: tuple = (), known: Optional[str] = None
) -> bool:
    """
    前に言葉の付いた名前が, 受け取るデータの違う別の問題を指すかを返す関数

    Parameters
    ----------
    kind: str
        書いた名前 (end で終わるもの)
    end: str
        後ろに付いた問題の名前
    same: tuple = ()
        ほかに, 付いていても同じ問題とみなす OTHER_DATA の言葉
    known: Optional[str] = None
        end が別の言い方なら, KIND_ANSWERS の名前

    Returns
    ----------
    other: bool
        別の問題を指すか
    """
    head = plain_name(kind).lower().removesuffix(end.lower())
    known = known or end
    words = [word for word in (*OTHER_DATA, *OWN_OTHERS.get(known, ()),
                               *END_OTHERS.get(end, ()))
             if word not in (*OWN_DATA.get(known, ()), *same)]
    other = head == "文の" or any(word in head for word in words)

    return other


def table_name(kind: str) -> Optional[str]:
    """
    書いた名前の終わりにある, 表 (KIND_ANSWERS と KIND_ALIASES) の名前を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前

    Returns
    ----------
    found: Optional[str]
        表の名前. 「契約書の要約」のように, 前に対象の言葉が付いてもよい (表に無いか,
        前の言葉で別の問題になるなら None)
    """
    name = MODEL_NUMBERS.sub(r"\1", plain_name(kind).lower())
    tables = {**KIND_ALIASES, **{known: known for known in KIND_ANSWERS}}
    same = next((end for end in tables if end.lower() == name), None)
    if same is not None:
        return same

    # 長い名前ほど, 何の問題かを細かく言っている. 「CT 画像の領域分割」「手の 3D 姿勢
    # 推定」のように, 「の」が無くてもよい名前もある (動画像は別のデータ)
    ends = [end for end, known in tables.items()
            if known not in EXACT_KINDS and end not in EXACT_ENDS and (
                name.endswith(f"の{end.lower()}")
                or name.endswith(end.lower()) and (
                    end.startswith(("画像", "CAD", *LANGUAGE_WORDS))
                    or known == "キーポイント検出") and "動画像" not in name)]
    longest = max(ends, key=len, default=None)
    found = None if longest is None or takes_other_data(
        name, longest, known=tables[longest]) else longest

    return found


def known_kind(kind: str) -> Optional[str]:
    """
    書いた名前を, KIND_ANSWERS の名前にそろえる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前

    Returns
    ----------
    known: Optional[str]
        KIND_ANSWERS の名前 (段の答えを決められない問題なら None)
    """
    found = table_name(kind)
    known = KIND_ALIASES.get(found or "", found)

    return known
