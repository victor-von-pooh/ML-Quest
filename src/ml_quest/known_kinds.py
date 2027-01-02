"""
何の問題かの名前を読み, その問題なら決まる段の答えを返す

学習のコードを書き出せる問題だけを置く. 問題を足すときは, この表に名前と答えを
足す
"""

import unicodedata
from typing import Any, Optional

from ml_quest.frames import ASSEMBLY_PAIRS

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
}

# 段の答えが同じ問題を見分けるための答え
KIND_MARKS: dict[str, dict[str, Any]] = {
    "強化学習": {"autonomous": True},
    "模倣学習": {"keeps": ["behavior"], "shapes": ["motion"],
             "clues": ["human"]},
}

# 問題の, より広い言い方. 前からある問題では, どちらの名前でも同じ問題とみなす
BROADER_KINDS = {"模倣学習": "回帰"}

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
    # は選ばない (NAME_METRICS)
    "文の生成": {**COLUMN_DEFAULTS, "evaluation.metric": "loss"},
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
}

# 同じ問題でも, 名前によって替わる指標 (話した言葉は, 書き起こしが 1 つに決まる)
NAME_METRICS = {"音声認識": "cer", "文字起こし": "cer"}

# 学習のコードを作れるデータの種類 (問題の設定の input_kind_of の値). ここに無い問題
# は, データの種類で断らない
KIND_INPUTS: dict[str, tuple[str, ...]] = {
    "領域分割": ("image", "capture"), "画像の生成": ("image",),
    "異常検知": ("table",), "合成データの生成": ("table",), "推薦": ("table",),
    "模倣学習": ("table",),
    "文の生成": ASSEMBLY_PAIRS["文"]["inputs"],
    "音声の区間検出": ASSEMBLY_PAIRS["時間の区間"]["inputs"],
    "音声の変換": ASSEMBLY_PAIRS["雑音の除去"]["inputs"],
    "数値の配列の予測": ASSEMBLY_PAIRS["数値の配列"]["inputs"],
}

# INPUT_NAMES の呼び方では足りない, 学習のコードを作れるデータの呼び方
DATA_NAMES = {"模倣学習": "ロボットの実演の記録 (LeRobot の形のフォルダ) か表"}

# データの種類が分からないと, どの学習のコードにするかが決まらない問題
DATA_FIRST = ("文の生成", "音声の区間検出", "音声の変換", "数値の配列の予測")

# 1 件の中身の種類から, 分類の名前の頭に付ける言葉
CONTENT_WORDS = {"image": "画像", "text": "文章", "audio": "音声",
                 "pointcloud": "点群", "array": "数値の配列",
                 "graph": "グラフ"}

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
        "点群の生成": ("点群生成", "点群の再構成", "画像からの点群の生成"),
        "文の生成": ("文章の生成", "文章生成", "テキスト生成", "テキストの生成",
                 "音声認識", "文字起こし", "翻訳", "機械翻訳", "要約",
                 "文章の要約", "文章要約", "画像の説明文の生成"),
        "音声の区間検出": ("音声区間検出", "発話区間検出", "発話区間の検出",
                    "話者ダイアライゼーション"),
        "音声の変換": ("音声強調", "音声の雑音除去", "音声の雑音の除去",
                  "音声のノイズ除去"),
        "数値の配列の予測": ("配列の予測", "場の予測", "サロゲートモデル",
                     "代理モデル", "シミュレーションの代理モデル"),
        "異常検知": ("異常検出", "外れ値検知", "外れ値検出", "外れ値の検出"),
        "画像の生成": ("画像生成",),
        "合成データの生成": ("合成データ生成", "表の生成", "表データの生成"),
        "推薦": ("レコメンド", "レコメンデーション", "推薦システム"),
        "模倣学習": ("動作の模倣", "動作の模倣学習", "行動クローニング",
                 "実演からの学習"),
    }.items() for name in names},
}

# 名前を決まった言い方だけで読む問題. ほかの問題は, 前に「肺の領域分割」のような対象
# の言葉が付いてもよい
EXACT_KINDS = ("分類", "回帰", "時系列予測")

# 前に付くと, 受け取るデータが替わって別の問題になる言葉. 「文章からの画像の生成」の
# ように, 何を元にするかを書いた名前も別の問題とみなす
OTHER_DATA = ("画像", "写真", "動画", "映像", "カメラ", "外観", "文章", "文書",
              "テキスト", "言語", "言語モデル", "対話", "音", "波形", "時系列",
              "点群", "lidar", "3d", "3次元", "三次元", "グラフ", "から")

# 問題ごとの, 前に付いても問題が替わらない OTHER_DATA の言葉 (推薦は, 勧める物が動
# 画や文書でも, 学習に使うのは反応の表)
OWN_DATA = {"領域分割": ("画像", "写真", "カメラ", "外観"),
            "推薦": OTHER_DATA[:-1],
            "文の生成": ("画像", "写真", "文章", "文書", "テキスト", "言語",
                     "言語モデル", "対話", "音", "から"),
            "模倣学習": ("画像", "写真", "カメラ", "言語", "から")}

# OTHER_DATA のほかに, 問題ごとに, 前に付くと別の問題になる言葉 (人の受け答えや文章を
# まねるのは, 動作の記録からは学べない)
OWN_OTHERS = {"模倣学習": ("llm", "gpt", "チャット", "会話", "応答", "返答", "回答",
                       "文体", "口調", "発言", "発話", "話し方")}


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


def takes_other_data(kind: str, known: str, same: tuple = ()) -> bool:
    """
    前に言葉の付いた名前が, 受け取るデータの違う別の問題を指すかを返す関数

    Parameters
    ----------
    kind: str
        書いた名前 (known で終わるもの)
    known: str
        後ろに付いた問題の名前
    same: tuple = ()
        ほかに, 付いていても同じ問題とみなす OTHER_DATA の言葉

    Returns
    ----------
    other: bool
        別の問題を指すか
    """
    head = plain_name(kind).removesuffix(known).lower()
    words = [word for word in (*OTHER_DATA, *OWN_OTHERS.get(known, ()))
             if word not in (*OWN_DATA.get(known, ()), *same)]
    other = head == "文の" or any(word in head for word in words)

    return other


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
    name = plain_name(kind)
    known = name if name in KIND_ANSWERS else KIND_ALIASES.get(name)
    if known is not None:
        return known

    # 前に対象の言葉が付いた名前
    known = next((headed for headed in KIND_ANSWERS
                  if headed not in EXACT_KINDS and name.endswith(f"の{headed}")
                  and not takes_other_data(name, headed)), None)

    return known
