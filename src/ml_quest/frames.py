# 学習のプロジェクトのテンプレートの, 出力の形ごとの枠と, 枠に差せる部品の表.
# 書き出せるかの決まり (project_error) は, 作り方の部品と無い部品をこの表
# から引く. 値は問題の設定の値 (questions.py の ROLES, OUTPUTS,
# TARGET_KINDS, METHODS) と書き出す型の名前 (SKELETON_TYPES) をそのまま使う
from typing import Optional

# 出力の形ごとの枠. label は枠の日本語の呼び方, role は役割, outputs は問題の
# 設定の出力の形, kinds は正解の種類 (問わない役割は空), skeletons は枠に
# 入る今の型 (部品の組の型 assembly は, 出力の部品ごとに枠が決まるので
# どの枠にも入れない), condition は条件の入力 (文, 画像, 表の列) を受けるか
FRAMES = {
    "column": {
        "label": "列の予測", "role": "predict",
        "outputs": ("class", "value", "distribution", "position"),
        "kinds": ("column", "anomaly", "demand"),
        "skeletons": ("column", "anomaly", "demand"), "condition": False,
    },
    "items": {
        "label": "画素と点群と時間の区間と数値の配列の出力",
        "role": "predict",
        "outputs": ("region", "shape", "segments", "array"),
        "kinds": ("mask", "point_cloud", "segments", "array"),
        "skeletons": ("items",), "condition": False,
    },
    "generate": {
        "label": "生成", "role": "generate",
        "outputs": ("image", "table", "text", "audio"),
        "kinds": ("image", "table", "text", "audio"),
        "skeletons": ("generate", "table"), "condition": True,
    },
    "rank": {
        "label": "ランキング", "role": "rank", "outputs": ("ranking",),
        "kinds": (), "skeletons": ("rank",), "condition": False,
    },
    "group": {
        "label": "クラスタリング", "role": "group", "outputs": ("cluster",),
        "kinds": (), "skeletons": ("group",), "condition": False,
    },
    "effect": {
        "label": "効果の見積もり", "role": "effect", "outputs": ("effect",),
        "kinds": (), "skeletons": ("uplift", "price"), "condition": False,
    },
    "act": {
        "label": "観測から動作を決める", "role": "act",
        "outputs": ("action",), "kinds": ("action",),
        "skeletons": ("policy",), "condition": False,
    },
}

# 作り方の部品. methods は部品が受け持つ作り方, skeletons は部品を差せる
# 今の型 (None は全ての型)
METHOD_PARTS = {
    "scratch": {"methods": ("scratch",), "skeletons": None},
    "based": {"methods": ("head", "partial", "finetune"),
              "skeletons": ("column", "assembly")},
}

# 作り方の部品を差せる型の, 止める文に書く呼び方 (画面の文). 型 assembly
# は, 今の型の問題の止める文を変えないように書かない (型 assembly の問題は
# 作り方の部品を差せるので, この文で止まらない)
SKELETON_PLACES = {
    "column": "予測するで正解の種類が表の列",
}

# 出力の形の部品. 部品の名前から, 枠, 問題の設定の出力の形, 正解の種類
# (問わない役割は None), 部品を持つ今の型
OUTPUT_PARTS = {
    "クラス": ("column", "class", "column", ("column",)),
    "値": ("column", "value", "column", ("column",)),
    "分布 (分位点)": ("column", "distribution", "column", ("column",)),
    "座標": ("column", "position", "column", ("column",)),
    "異常スコア": ("column", "value", "anomaly", ("anomaly",)),
    "需要の分位点": ("column", "distribution", "demand", ("demand",)),
    "領域": ("items", "region", "mask", ("items",)),
    "点群": ("items", "shape", "point_cloud", ("items",)),
    "画像のノイズの予測": ("generate", "image", "image", ("generate",)),
    "表のノイズの予測": ("generate", "table", "table", ("table",)),
    "文": ("generate", "text", "text", ("assembly",)),
    "時間の区間": ("items", "segments", "segments", ("assembly",)),
    "雑音の除去": ("generate", "audio", "audio", ("assembly",)),
    "数値の配列": ("items", "array", "array", ("assembly",)),
    "順位 (2 塔の点数)": ("rank", "ranking", None, ("rank",)),
    "グループ (埋め込み)": ("group", "cluster", None, ("group",)),
    "行動ごとの差": ("effect", "effect", None, ("uplift", "price")),
    "行動": ("act", "action", "action", ("policy",)),
}

# 1 件あたりの出力の形 (件数を除いた形). vector は (C) のベクトル 1 つ,
# sequence は長さの軸と大きさの軸を持つ並び, grid は縦横 (と奥行き) の
# 格子, set は順の無い N 個の集まり, array はチャンネルの軸と 1 つ以上の
# 空間の軸を持つ配列 (軸の数はデータセットで決まるので, 問題の設定の時点では
# sequence とも grid とも言えない)
ITEM_SHAPES = ("vector", "sequence", "grid", "set", "array")

# 型 assembly で書き出す出力の部品の, 問題の設定で決まる名乗り (キーは
# OUTPUT_PARTS のキー). id は識別子, role と inputs は受ける役割と入力の
# 種類, shape は 1 件あたりの出力の形 (ITEM_SHAPES), width は最後の次元の
# 大きさのキー. skeleton_type は, 役割, 出力の形, 正解の種類, 入力の種類が
# ここに当たる問題を型 assembly にし, 受け渡しの assembly もここから作る.
# 部品の名乗り (assembly_parts.py の ASSEMBLY_OUTPUTS) も同じ値を使う. 今の
# 型が受ける組とは重ねない
ASSEMBLY_PAIRS = {
    "文": {"id": "text", "role": "predict",
           "inputs": ("audio", "text", "image"),
           "shape": "sequence", "width": "vocabulary"},
    "時間の区間": {"id": "segments", "role": "predict", "inputs": ("audio",),
                "shape": "sequence", "width": "classes"},
    "雑音の除去": {"id": "denoise", "role": "predict", "inputs": ("audio",),
                "shape": "sequence", "width": "channels"},
    "数値の配列": {"id": "array", "role": "predict", "inputs": ("array",),
                "shape": "array", "width": "channels"},
}

# 出力の部品「文」の戻し方ごとの属性. 戻し方は問題の設定では決まらず,
# データの分析の段階がレシピの正解の文の手順の state の decoding に残す
# (使う人が選んだ学習済みのモデルで決まるため). aligned は出力が入力にそろう
# か, procedure は推論の手順, unit は文を出すノードに置く部品 (ML-ModelControl
# の部品の名前. 決めない戻し方は None). autoregressive は始まりの番号から
# 1 語ずつ生成し, ctc は入力の刻みごとに番号を出して縮める. 戻し方を書いて
# いないレシピは DEFAULT_DECODING とみなす
TEXT_DECODINGS = {
    "autoregressive": {"aligned": False, "procedure": "greedy",
                       "unit": None},
    "ctc": {"aligned": True, "procedure": None,
            "unit": "hf.AutoModelForCTC"},
}
DEFAULT_DECODING = "autoregressive"


def assembly_output(
    role: object, output: object, kind: object, content: Optional[str]
) -> Optional[str]:
    """
    答えの組を, 型 assembly で書き出す出力の部品の呼び方にする関数

    Parameters
    ----------
    role: object
        役割の答え
    output: object
        出力の形の答え
    kind: object
        正解の種類の答え
    content: Optional[str]
        入力の種類 (表と時系列とデータの無い問題は None で, table として
        扱う)

    Returns
    ----------
    name: Optional[str]
        出力の部品の呼び方 (OUTPUT_PARTS のキー. 当たらなければ None)
    """
    # 出力の形と正解の種類は OUTPUT_PARTS, 役割と入力は ASSEMBLY_PAIRS
    name = next(
        (name for name, pair in ASSEMBLY_PAIRS.items()
         if OUTPUT_PARTS[name][1:3] == (output, kind)
         and pair["role"] == role
         and (content or "table") in pair["inputs"]), None
    )

    return name


# 無い部品のうち, 答えの値 1 つで止める部品 (選択肢には出すが, 差せる
# 部品がまだ無い値). 値から, 部品を足す先の枠 (frame), 当たる軸 (role,
# target.kind, output), 書き出せない理由, 今できる回り道. 回り道の文には
# 変える答えを全て書く. 正解の種類と出力の形の同じ値は ML-Inference の
# 出力の形と同じ名前 (ML-Inference に読み方が無く名前だけの形もある).
# 他の無い部品 (値の組で止まるもの) はこの表に置かない. それらが止まる
# 所は, 作り方の部品の制限 (METHOD_PARTS), テンプレートの約束 (contract.py. 条件の
# 入力とアイテムの中身), 学習済みの重みを読む例 (handoff.py の
# BASED_COLUMN_MODEL_EXAMPLES) にある
MISSING_PARTS = {
    "act": {
        "frame": "act", "axes": ("role",),
        "why": ("人の実演をまねるか、環境の中で試しながら学ぶかが、役割だけ"
                "では決まらない"),
        "detour": (
            "人の実演 (デモンストレーション) があるなら、成果物"
            "は「方策」、入力データは観測に使うもの (カメラなら「画像」、関節の"
            "角度なら「時系列」)、出すものの形は「動作の系列」、手がかりは"
            "「人の実演や好み」と答えると、テンプレートが「実演をまねる」に決まり、"
            "先の行動を出す回帰のテンプレートを書き出せます。データには、LeRobot の"
            "形のフォルダか、1 時刻を 1 行にして観測の列と行動の列を入れた表"
            "を使います。観測が数値の並び (関節の角度など) で、環境や"
            "シミュレータの中で試しながら学ぶなら、強化学習のテンプレートを使えます "
            "(画像や点群の観測は、まだ使えません)。成果物は「方策」、"
            "入力データは「時系列」と「環境やシミュレータ」、出すものの形は"
            "「動作の系列」、手がかりは「報酬や目的関数」と答えると、テンプレートが"
            "「強化学習」に決まります。続いて出る問い "
            "(集め方、安全上の制約など) に答えると、書き出せます"
        ),
    },
    "boxes": {
        "frame": "items", "axes": ("target.kind", "output"),
        "why": ("物体検出を学習するテンプレートと、バウンディングボックスの正解を"
                "読むテンプレートがまだ無い"),
        "detour": ("箱の中を塗った領域を正解にして、正解の種類を「画像の"
                   "領域」、出力の形を「領域」にすると、セグメンテーションの"
                   "テンプレートを書き出せます"),
    },
    "point_labels": {
        "frame": "items", "axes": ("target.kind",),
        "why": ("点群から点ごとのクラスを学習するテンプレートと、点ごとのクラスの"
                "正解を読むテンプレートがまだ無い"),
        "detour": ("点群を 1 点 1 行の表 (座標の列とクラスの列) にして、"
                   "正解の種類を「表の列」、出力の形を「クラス」にすると、"
                   "分類のテンプレートを書き出せます (1 点ずつ分類するので、周りの"
                   "点の情報は使えません)"),
    },
    "position": {
        "frame": "column", "axes": ("target.kind",),
        "why": "画像や点群に付けた座標の正解を読むテンプレートがまだ無い",
        "detour": ("入力の特徴の列と座標の列 (x、y など) を持つ表にして、"
                   "正解の種類を「表の列」、出力の形を「値」にすると、回帰の"
                   "テンプレートを書き出せます"),
    },
    "structured": {
        "frame": "generate", "axes": ("target.kind", "output"),
        "why": ("構造を持つファイルを読み込む処理がまだ無く、生成物が要件"
                "を満たした割合を記録するテンプレートもまだ無い"),
        "detour": ("生成物から決まる値 (IFC の階数など) を列に持つ表を作り、"
                   "役割を「予測する」、正解の種類を「表の列」にして、出力の"
                   "形を、その列がカテゴリなら「クラス」、数なら「値」にする"
                   "と、列を当てるテンプレートを書き出せます"),
    },
}


def frame_of(skeleton: str) -> Optional[str]:
    """
    今の型が入る枠の名前を返す関数

    Parameters
    ----------
    skeleton: str
        書き出す型の名前 (SKELETON_TYPES のどれか)

    Returns
    ----------
    frame: Optional[str]
        枠の名前 (FRAMES のキー. どの枠にも無ければ None)
    """
    # 型は 1 つの枠にだけ入る
    frame = next((name for name, item in FRAMES.items()
                  if skeleton in item["skeletons"]), None)

    return frame


def method_part(method: str) -> Optional[str]:
    """
    作り方を受け持つ作り方の部品の名前を返す関数

    Parameters
    ----------
    method: str
        作り方 (METHODS の値)

    Returns
    ----------
    part: Optional[str]
        作り方の部品の名前 (METHOD_PARTS のキー. 受け持つ部品が無ければ
        None)
    """
    # 作り方は 1 つの部品にだけ入る
    part = next((name for name, item in METHOD_PARTS.items()
                 if method in item["methods"]), None)

    return part


def method_limited(method: str) -> bool:
    """
    作り方の部品を差せる型が限られているかを返す関数

    Parameters
    ----------
    method: str
        作り方 (METHODS の値)

    Returns
    ----------
    limited: bool
        部品があり, 差せる型が全ての型でなければ True (型を見分けずに
        済む作り方を先に除くため)
    """
    # 部品の無い作り方と, 全ての型に差せる部品は限られていない
    part = method_part(method)
    limited = part is not None and METHOD_PARTS[part]["skeletons"] is not None

    return limited


def method_fits(method: str, skeleton: str) -> bool:
    """
    作り方の部品を今の型に差せるかを返す関数

    Parameters
    ----------
    method: str
        作り方 (METHODS の値)
    skeleton: str
        書き出す型の名前

    Returns
    ----------
    fits: bool
        差せる場合は True (受け持つ部品の無い作り方は, ここでは止めない
        ので True)
    """
    # 部品の無い作り方は確認の error が伝える
    part = method_part(method)
    if part is None:
        return True
    skeletons = METHOD_PARTS[part]["skeletons"]
    fits = skeletons is None or skeleton in skeletons

    return fits


def method_places(method: str) -> str:
    """
    作り方の部品を差せる型の呼び方を, 止める文のためにつないで返す関数

    Parameters
    ----------
    method: str
        作り方 (部品の無い作り方と, 全ての型に差せる作り方は渡さない)

    Returns
    ----------
    places: str
        差せる型の呼び方 (SKELETON_PLACES) を「か」でつないだ言い方
    """
    # 表の順のまま (呼び方の無い型は除く)
    skeletons = METHOD_PARTS[method_part(method)]["skeletons"]
    places = "か".join(SKELETON_PLACES[name] for name in skeletons
                       if name in SKELETON_PLACES)

    return places


def missing_part(axis: str, value: object) -> Optional[dict]:
    """
    軸の値に差せる部品が無ければ, その無い部品を返す関数

    Parameters
    ----------
    axis: str
        軸 (role, target.kind, output)
    value: object
        答えの値

    Returns
    ----------
    part: Optional[dict]
        MISSING_PARTS の中身 (axes, why, detour. 部品が無いのでなければ
        None)
    """
    # 当たる軸の値だけ
    part = MISSING_PARTS.get(value) if isinstance(value, str) else None
    if part is not None and axis not in part["axes"]:
        part = None

    return part

# 今の型の, 推論パッケージの出力の形 (ML-Inference の FORM_NAMES の値) と
# 1 件の出力の大きさ (推論パッケージが入力 1 件に返す出力の大きさ. 画面の
# 文). demand の大きさは ML-ModelControl の `ARG_NAMES["levels"]`,
# table の大きさは ML-EDA の `ENTRY_KIND_NAMES["row"]` と同じ (依存できない
# のでテストで確かめる)
BUNDLE_FORMS = {
    "column": (("class", "value", "distribution", "position"),
               "class はクラスの数の確率、value は正解の列の数、"
               "distribution は水準の数、position は座標の列の数"),
    "anomaly": (("value",), "異常スコア 1 つ"),
    "demand": (("distribution",), "学ぶ水準の数"),
    "items": (("mask", "point_cloud"),
              "mask は画素ごとのクラス (高さ × 幅)、point_cloud は決まった"
              "数の点の座標 (点の数 × 3)"),
    "generate": (("image",), "画像 1 枚 (チャンネル × 高さ × 幅)"),
    "table": (("table",), "表の 1 行"),
    "rank": (("ranking",), "ユーザー 1 人に、上位の件数のアイテム"),
    "group": (("cluster",), "グループの番号 1 つ"),
    "uplift": (("effect",), "行動ごとの差 1 つ"),
    "price": (("effect",), "値段の候補ごとの販売数"),
    "policy": (("action",), "観測 1 つに行動 1 つ (行動の数か次元の数)"),
}
