"""
学習のスクリプトのテンプレートが書く評価 (evaluations/<名前>.json) の名前と列の名前

評価の名前と列の名前はこのライブラリが書き出すテンプレートが決める. search は
ML-Inference の検索の推論パッケージが持つ評価 (推論の段階が名前に使う).
画面 (学習・評価の段階など) は写さずにここから読む. 列の説明の文は画面が
持つ
"""

from typing import Any, Optional

from ml_quest.names import METRIC_NAMES

# 名前の終わりに分割 (_test など. 分割の名前は _ を含まない) の付く評価
SPLIT_EVALUATIONS = (
    "trivial", "decision", "outcomes", "target_errors", "anomaly_scores",
    "anomaly_top", "anomaly", "qini_curve", "uplift", "price",
    "demand_levels", "demand", "baseline", "ranking", "search",
    "text_examples", "segment_errors", "column_distance", "items",
    "written",
)

# 評価の種類 (分割の付く評価は分割を除いた名前) の画面の名前
EVALUATION_TITLES = {
    "trivial": "比べる相手との比較",
    "decision": "問題の設定の損得で数えた差",
    "outcomes": "当たり、見逃し、空振りの数",
    "target_errors": "予測する列ごとのずれ",
    "current_untested": "問題の設定で答えた比べる相手と比べなかった理由",
    "failed_evaluations": "できていない評価",
    "anomaly_scores": "異常スコアの分布",
    "anomaly_top": "上位の行の要約",
    "anomaly": (f"{METRIC_NAMES['precision_at_k']} と "
                f"{METRIC_NAMES['average_precision']}"),
    "qini_curve": "Qini の曲線",
    "uplift": f"{METRIC_NAMES['qini']}と{METRIC_NAMES['uplift_at_k']}",
    "price": "販売数の予測の誤差と見込みの利益",
    "demand_levels": "水準ごとの pinball loss",
    "demand": "需要の予測の誤差と発注の損",
    "baseline": "今のやり方との比較",
    "ranking": f"{METRIC_NAMES['recall_at_k']} と {METRIC_NAMES['ndcg']}",
    "search": (f"{METRIC_NAMES['recall_at_k']} と "
               f"{METRIC_NAMES['ndcg_at_k']}"),
    "text_examples": "正解の文とモデルが出した文の例",
    "written": "学習の前と後に、モデルが実際に書いた文",
    "segment_errors": "クラスごとの区間の秒",
    "column_distance": METRIC_NAMES["column_distance"],
    "items": "1 件ごとの誤差",
    "test_iou": f"クラスごとの {METRIC_NAMES['iou']}",
    "test_chamfer": METRIC_NAMES["chamfer"],
    "test_loss": "ノイズの予測の loss",
    "group_counts": "グループの数ごとの安定性",
    "group_sets": "挙げた 2 組が離れているか",
    "group_examples": "グループの代表",
}

# 比べる相手との差の表の列の終わりと, 指標の名前に添える言葉
# (ML-Dashboard の評価のタブの COMPARE_SUFFIXES と同じ言葉)
COMPARE_WORDS = {"_baseline": "比べる相手の値", "_diff": "比べる相手との差"}

# 名前が括弧で終わる指標の, 比べる相手の値と差の列に使う短い名前
# (「AUC (…) (比べる相手との差)」と括弧が 2 つ続くと一度で読めないため)
COMPARE_SHORT_NAMES = {"presentation_auc": "AUC"}


def compared_names(
    *metrics: str, short: Optional[dict[str, str]] = None
) -> dict[str, str]:
    """
    比べる相手との差の表の, 指標と <指標>_baseline と <指標>_diff の列の
    画面の名前を返す関数

    Parameters
    ----------
    *metrics: str
        指標の名前 (METRIC_NAMES の鍵)
    short: Optional[dict[str, str]] = None
        _baseline と _diff の列で, 指標の名前の代わりに使う短い名前
        (無ければ COMPARE_SHORT_NAMES)

    Returns
    ----------
    names: dict[str, str]
        列の名前と画面の名前 (指標の名前に「(比べる相手との差)」などを
        添える)
    """
    # 括弧で終わる名前に括弧を続けないように, 添える列は短い名前で
    short = COMPARE_SHORT_NAMES if short is None else short
    names = {}
    for metric in metrics:
        names[metric] = METRIC_NAMES[metric]
        base = short.get(metric, METRIC_NAMES[metric])
        for suffix, word in COMPARE_WORDS.items():
            names[f"{metric}{suffix}"] = f"{base} ({word})"

    return names


# 評価の種類ごとの列の画面の名前 (同じ列の名前が評価で別の意味になるため). 比べる
# 相手との差の表の <指標>_baseline と <指標>_diff の列も持ち, 名前は compared_names
# が指標の名前に添える
EVALUATION_COLUMN_NAMES = {
    "group_stability": {
        "k": "グループの数",
        "method": "作り直し方",
        "repeats": "作り直した回数",
        **compared_names("ari", "ari_min", "silhouette"),
    },
    "group_summary": {
        "group": "グループ",
        "rows": "行の数",
        "share": "割合",
        "stability": "安定性",
    },
    "group_counts": {
        "count": "グループの数",
        "stability": "分け直したときの一致",
        "silhouette": METRIC_NAMES["silhouette"],
    },
    "group_sets": {
        "set": "組",
        "rows": "件数",
        "units": "一緒に作られた物の数",
        "same": "近い件が同じ組の割合",
        "chance": "組を混ぜたときの割合",
        "high": "組を混ぜたときの上限",
        "wanted": "離れているとみなす割合",
        "group": "最も多いグループ",
        "verdict": "判定",
    },
    "group_examples": {
        "group": "グループ",
        "rank": "真ん中に近い順",
        "item": "件",
        "distance": "真ん中からの距離",
    },
    "trivial": {
        "rows": "比べた行の数",
        "split_rows": "分割の行の数",
        "left_out": "比べない行",
        "correct": "モデルが当てた数",
        "accuracy": METRIC_NAMES["accuracy"],
        "trivial_correct": "比べる相手が当てた数",
        "trivial_answer": "相手がいつも返す答え",
        "trivial_name": "比べる相手",
        "trivial_kind": "相手の種類",
        "trivial_rate": f"相手の {METRIC_NAMES['accuracy']}",
        "better_rows": "モデルのずれが小さい行の数",
        "worse_rows": "モデルのずれが大きい行の数",
        "error": "モデルのずれ",
        "trivial_error": "相手のずれ",
        "error_name": "ずれの数え方",
        "metric": "比べた指標",
        "metric_name": "指標の名前",
        "column": "予測する列",
        "value": "モデルの値",
        "trivial_value": "相手の値",
        "diff_mean": "差の平均",
        "diff_sd": "差の標準偏差",
        "unit": "数え方",
        "reason": "判定に使わない理由",
    },
    "decision": {
        "rows": "数えた行の数",
        "value": "モデルの答えどおりの損得",
        "trivial_name": "比べる相手",
        "trivial_kind": "相手の種類",
        "trivial_answer": "相手がいつも返す答え",
        "trivial_value": "相手の損得",
        "diff_mean": "差の平均",
        "diff_sd": "差の標準偏差",
        "diff_counts": "差の値ごとの行の数",
        "better": "損得の向き",
        "unit": "数え方",
        "where": "数えた所",
        "split_rows": "分割の行の数",
        "left_out": "数えない行",
        "reason": "判定できない理由",
        "next": "次にすること",
    },
    "outcomes": {
        "rows": "行の数",
        "hit": "当たり (要る)",
        "miss": "見逃し",
        "false_alarm": "空振り",
        "pass": "当たり (要らない)",
        "positive": "行動が要るクラス",
    },
    "target_errors": {
        "column": "予測する列",
        "mae": "平均のずれ",
        "trivial_mae": "平均を答えた場合のずれ",
        "rows": "行の数",
        "value_unit": "値の単位",
    },
    "current_untested": {
        "name": "問題の設定で答えた比べる相手",
        "question": "答えると比べられる問い",
        "reason": "比べなかった理由",
        "next": "次にすること",
    },
    "failed_evaluations": {
        "name": "評価の名前",
        "reason": "できていない理由",
        "next": "次にすること",
    },
    "anomaly_scores": {
        "quantile": "分位",
        "score": "異常スコア",
    },
    "anomaly_top": {
        "rank": "順位",
        "score": "異常スコア",
        "column": "最も外れた列",
        "column_share": "その列が占める割合",
    },
    "anomaly": {
        "rows": "行の数",
        "anomalies": "異常の行の数",
        "k": "上位の件数 K",
        "precision_at_k": METRIC_NAMES["precision_at_k"],
        "average_precision": METRIC_NAMES["average_precision"],
        **compared_names("precision_at_k"),
    },
    "qini_curve": {
        "rows": "上位の行の数",
        "fraction": "上位の行の割合",
        "qini": "Qini の値",
        "random": "ランダムに割り当てた場合の線",
    },
    "uplift": {
        "rows": "行の数",
        "treated": "処置群の行の数",
        "control": "対照群の行の数",
        "k": "上位の割合 K",
        "qini": METRIC_NAMES["qini"],
        "uplift_at_k": METRIC_NAMES["uplift_at_k"],
        "effect": "全体の効果の差",
        "estimated": "効果の見積もりの平均",
        **compared_names("qini"),
    },
    "price": {
        "rows": "行の数",
        "products": "商品の数",
        "mae": f"販売数の {METRIC_NAMES['mae']}",
        "rmse": f"販売数の {METRIC_NAMES['rmse']}",
        "elasticity": "値段の弾力性の平均",
        "elasticity_counted": "弾力性を数えた商品の数",
        "profit": "選んだ値段での見込みの利益",
        "current_profit": "今の値段での見込みの利益",
        "profit_gain": "見込みの利益の差",
        "profit_ratio": "見込みの利益の比",
        "changed": "値段を変える商品の数",
        "max_change": "値段を変える幅の上限",
    },
    "demand_levels": {
        "level": "水準",
        "loss": "pinball loss",
    },
    "demand": {
        "rows": "行の数",
        "products": "商品の数",
        "mae": f"需要の {METRIC_NAMES['mae']}",
        "pinball_loss": "pinball loss の平均",
        "order_cost_ratio": "発注の損の比",
        "capped": "上限に当たった行の数",
        "level": "発注に使う水準 τ",
        "max_order": "発注の数の上限",
        **compared_names("order_cost"),
    },
    # 今のやり方との比べ (指標は問題の設定で選んだもの)
    "baseline": {
        "rows": "今のやり方と比べた行の数",
        "split_rows": "分割の行の数",
        "left_out": "比べない行",
        **compared_names(*METRIC_NAMES),
    },
    "ranking": {
        "users": "数えたユーザーの数",
        "k": "上位の件数 K",
        "presentations": "数えた提示の数",
        **compared_names("recall_at_k", "ndcg", "presentation_auc"),
    },
    "search": {
        "k": "上位の件数 K",
        "queries": "クエリの写真の数",
        **compared_names("recall_at_k", "ndcg_at_k"),
    },
    # 文の部品の予測の例 (1 行が 1 件)
    "text_examples": {
        "target": "正解の文",
        "prediction": "モデルが出した文",
        "errors": "誤った文字の数",
        "characters": "正解の文字の数",
    },
    # 言語モデルの調整の, 学習に使っていない件に書かせた文 (1 行が 1 件)
    "written": {
        "model": "モデル",
        "prompt": "読ませた文",
        "target": "正解の文",
        "prediction": "学習した後に書いた文",
        "before": "学習する前に書いた文",
    },
    # 時間の区間の部品のクラスごとの秒 (1 行が 1 つのクラス)
    "segment_errors": {
        "label": "クラス",
        "target_seconds": "正解の区間の秒",
        "predicted_seconds": "モデルが出した区間の秒",
        "missed_seconds": "見逃した秒",
        "extra_seconds": "余分に出した秒",
        "error_rate": METRIC_NAMES["segment_error"],
    },
    # 数値の配列の部品の 1 件ごとの誤差 (1 行が 1 件. evaluations/ の csv.
    # 相手の列は比べた相手のものだけ. チャンネルごとに判定する配列では,
    # 並べた値 scaled_rmse と, COLUMN_PREFIX_NAMES の rmse:<チャンネル> の
    # 列もある)
    "items": {
        "file_name": "件",
        "scaled_rmse": f"チャンネルの標準偏差で割った {METRIC_NAMES['rmse']}",
        "rmse": METRIC_NAMES["rmse"],
        "mae": METRIC_NAMES["mae"],
        "relative_l2": METRIC_NAMES["relative_l2"],
        "mean_rmse": f"位置ごとの平均を返すモデルの {METRIC_NAMES['rmse']}",
        "flat_rmse": ("全ての位置で同じ平均を返すモデルの "
                      f"{METRIC_NAMES['rmse']}"),
        "input_rmse": f"入力をそのまま返すモデルの {METRIC_NAMES['rmse']}",
        "linear_rmse": f"入力を線形に補間するモデルの {METRIC_NAMES['rmse']}",
        "magnitude_rmse": ("入力の大きさを返すモデルの "
                           f"{METRIC_NAMES['rmse']}"),
        "linear_magnitude_rmse": ("入力の大きさを線形に補間するモデルの "
                                  f"{METRIC_NAMES['rmse']}"),
    },
    # 表の生成の列ごとの分布の近さ (1 行が 1 つの列と, 最後に全ての列の平均)
    "column_distance": {
        "column": "列",
        "type": "列の種類",
        "distance": "分布の距離",
        "wasserstein": "Wasserstein 距離",
        "train_distance": "学習用の本物との分布の距離",
    },
    # ファイルの組のテンプレートのテスト用の評価 (画像の領域と点群)
    "test_iou": {
        "class": "クラス",
        "iou": METRIC_NAMES["iou"],
    },
    "test_chamfer": {
        "answer": "答え",
        "chamfer": METRIC_NAMES["chamfer"],
    },
    # 画像の生成のテンプレートのテスト用の評価
    "test_loss": {
        "loss": METRIC_NAMES["loss"],
        "rows": "数えた件の数",
    },
}

# 列ごとのずれの表 (target_errors_<分割>) の value_unit の列の値. 目的変数を変えた
# データセットでも, 元の単位に戻して数えたことの目印. 学習の途中の曲線と検証用の MAE
# は, 目印があってもデータセットの単位
ORIGINAL_UNIT = "元の単位"

# value_unit の列の, もう 1 つの値. 目的変数に前の値に戻せない手順をかけた列は, その
# 手順の後の値で数えたことの目印. 後にかけた対数などは戻してあるが元の値ではないので,
# 元のデータの値や, 他の単位の値とは比べられない
REBUILT_UNIT = "前処理で作り直した値の単位"

# value_unit の列が無い表の値の単位. データセットを書き出したときの単位のまま
# なので, 目的変数を対数などで変えていれば, ORIGINAL_UNIT の値とは比べられない
EXPORTED_UNIT = "書き出したときの単位"

# 名前がデータで決まる列の, 評価の種類ごとの, 名前の始まりと画面の名前
# ({name} に始まりの後ろの名前を入れる. ML-Inference の件ごとの表と同じ
# 列の名前). 列の名前 1 つからは evaluation_column_name で引く
COLUMN_PREFIX_NAMES = {
    "items": {"rmse:": f"{{name}} の {METRIC_NAMES['rmse']}"},
}

# 判定の文を件で数える実験 (判定の unit が件. 音声や画像などのファイルと,
# 1 件の中の誤りの量で比べた文と区間) で, EVALUATION_COLUMN_NAMES の代わりに
# 使う列の名前. ここに無い列は EVALUATION_COLUMN_NAMES の名前のまま. ファイル
# のデータを「行」と呼ばず, 文の誤った文字や区間の誤った秒を「ずれ」と
# 呼ばないため
ITEM_COLUMN_NAMES = {
    "trivial": {
        "rows": "比べた件の数",
        "better_rows": "モデルのエラーが少ない件の数",
        "worse_rows": "モデルのエラーが多い件の数",
        "error": "モデルのエラー",
        "trivial_error": "相手のエラー",
        "error_name": "エラーの数え方",
    },
    "decision": {
        "rows": "数えた件の数",
    },
}


def target_error_unit(rows: list[dict[str, Any]]) -> str:
    """
    列ごとのずれの表 (target_errors_<分割>) から, 回帰と予測の実験の値を
    どの単位で数えたかを返す関数

    前の実験と単位の違う値を並べないように, 実験を並べる画面が使う

    Parameters
    ----------
    rows: list[dict[str, Any]]
        表の行

    Returns
    ----------
    unit: str
        value_unit の列の値 (今のテンプレートは ORIGINAL_UNIT か REBUILT_UNIT. 正解の
        列で違えば REBUILT_UNIT). 列が無い表は EXPORTED_UNIT
    """
    units = [row["value_unit"] for row in rows if row.get("value_unit")]
    unit = REBUILT_UNIT if REBUILT_UNIT in units else next(
        iter(units), EXPORTED_UNIT
    )

    return unit


def evaluation_column_name(kind: str, column: str) -> Optional[str]:
    """
    評価の列の画面の名前を返す関数

    名前がデータで決まる列 (数値の配列の 1 件ごとの誤差の
    rmse:<チャンネル> など) も読める

    Parameters
    ----------
    kind: str
        評価の種類 (evaluation_kind の値)
    column: str
        列の名前

    Returns
    ----------
    name: Optional[str]
        EVALUATION_COLUMN_NAMES の名前. 無ければ COLUMN_PREFIX_NAMES の
        始まりが合う名前. どちらにも無ければ None
    """
    # 決まった名前の列を先に
    name = EVALUATION_COLUMN_NAMES.get(kind, {}).get(column)
    if name is not None:
        return name
    for head, text in COLUMN_PREFIX_NAMES.get(kind, {}).items():
        if column.startswith(head) and len(column) > len(head):
            name = text.format(name=column[len(head):])
            break

    return name


def evaluation_kind(name: str) -> Optional[str]:
    """
    評価の名前から評価の種類を返す関数

    Parameters
    ----------
    name: str
        評価の名前 (group_summary, anomaly_top_test など)

    Returns
    ----------
    kind: Optional[str]
        EVALUATION_COLUMN_NAMES か EVALUATION_TITLES の鍵. 分割の付く評価は
        終わりの分割を除いた名前. 知らない評価は None
    """
    # 名前のままの評価を先に, 次に終わりの分割を除いた名前
    if name in EVALUATION_COLUMN_NAMES and name not in SPLIT_EVALUATIONS:
        return name
    head, _, split = name.rpartition("_")
    kind = head if head in SPLIT_EVALUATIONS and split else None

    return kind
