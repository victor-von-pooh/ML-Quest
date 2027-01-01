# 問題の設定の値 (タスク, 指標, 役割, 出力の形, 作り方, 意思決定の欄など)
# の画面の名前. 全ての段階の画面と文は, この表の名前で値を呼ぶ (他の
# リポジトリはコピーせずにここから読む). 学習のスクリプトのテンプレート (書き出す
# もの) は ML-Quest を読めないので, テンプレートの文に書いた名前は, 書き出すときに
# この表から入れるか, テストでこの表と同じかを確かめる

# タスク (問題の設定の task, 受け渡しのデータの分析の task, 推論パッケージの
# 種類のうちタスクに当たるもの) の名前
TASK_NAMES = {
    "classification": "分類",
    "regression": "回帰",
    "forecasting": "時系列の予測",
    "anomaly": "異常の検知",
    "uplift": "効果を見積もる (uplift)",
    "price": "価格の最適化",
    "demand": "需要の予測と発注",
    "group": "グループ分け",
    "rank": "並べる (ユーザーとアイテム)",
    "none": "決めない",
}

# 役割 (問題の設定の role. 学習のプロジェクトの task.yaml の role と推論
# パッケージの role も同じ値) の名前. 問いの選択肢 (ROLES) は, この名前の
# 後ろに括弧で説明を添える
ROLE_NAMES = {
    "predict": "予測する",
    "generate": "生成する",
    "rank": "ランキング",
    "group": "クラスタリング",
    "effect": "効果を見積もる",
    "act": "観測から動作を決める",
    "compose": "式で組み立てる",
    "own": "合うテンプレートは無い",
}

# 出力の形 (問題の設定の output と, 学習のプロジェクトの task.yaml の
# output) の名前. action は, 問いの選択肢では観測から動作を決める役割の
# 形で, 方策のテンプレートが task.yaml に書く値でもある. 問いの選択肢 (OUTPUTS)
# は, 説明があればこの名前の後ろに括弧で添える. boxes, position,
# structured, action, segments, audio, array は ML-Inference の出力の形
# (FORM_NAMES) と同じ値で, 同じ名前にする
OUTPUT_NAMES = {
    "class": "クラス",
    "value": "値",
    "distribution": "分布",
    "region": "領域",
    "boxes": "バウンディングボックス",
    "position": "座標",
    "shape": "3D の形",
    "text": "文",
    "structured": "構造化された生成物",
    "image": "画像",
    "table": "表",
    "ranking": "順位",
    "cluster": "グループ",
    "effect": "行動ごとの差",
    "action": "行動",
    "segments": "時間の区間",
    "audio": "音声",
    "array": "数値の配列",
}

# 座標系 (問題の設定の target.frame. 正解の種類が座標か, 位置を決めて
# 動かす型の回帰で問う) の名前. 問いの選択肢 (COORDINATE_FRAMES) は, この
# 名前の後ろに括弧で説明を添える
COORDINATE_FRAME_NAMES = {
    "pixel": "画像の画素の座標",
    "normalized": "画像の幅と高さで割った 0 から 1 の座標",
    "robot": "ロボットの座標",
    "pointcloud": "入力の点群の座標",
}

# 学習の記録の名前のうち, 最良を選ぶ指標の表 (METRICS) の値と違う名前
# から, その値への読み替え. 向きと意味の文は読み替えた先の行から引き,
# 名前 (METRIC_NAMES) も読み替えた先と同じ
METRIC_ALIASES = {
    "acc": "accuracy",
    "success": "success_rate",
}

# 指標 (問題の設定の evaluation.metric と, 学習の記録と評価の列の名前) の
# 名前. 文献で英語のまま呼ぶ指標は訳さない. 別名 (METRIC_ALIASES の acc
# など) は読み替えた先と同じ名前. 問題の設定では選べず, テンプレートが評価に書く指標
# (ari, order_cost など) の名前も持つ (判定の文と評価の表が同じ名前で呼ぶ
# ため)
METRIC_NAMES = {
    "accuracy": "accuracy",
    "acc": "accuracy",
    "loss": "loss",
    "mae": "MAE",
    "rmse": "RMSE",
    "reward": "報酬",
    "iou": "IoU",
    "chamfer": "Chamfer 距離",
    "cer": "CER",
    "wer": "WER",
    "segment_error": "区間の誤り率",
    "si_sdr": "SI-SDR",
    "relative_l2": "相対 L2 誤差",
    "bleu": "BLEU",
    "chrf": "chrF",
    "pass_rate": "要件を満たした割合",
    "miou": "mIoU",
    "map": "mAP",
    "position_error": "平均位置誤差",
    "within_tolerance": "許容範囲に入った割合",
    "success_rate": "成功率",
    "success": "成功率",
    "fid": "FID",
    "column_distance": "作った表と本物の表の列ごとの分布の近さ",
    "average_precision": "PR-AUC",
    "precision_at_k": "Precision@K",
    "recall_at_k": "Recall@K",
    "ndcg": "NDCG",
    "ndcg_at_k": "NDCG@K",
    "silhouette": "シルエット係数",
    "ari": "調整ランド指数 (ARI) の平均",
    "ari_min": "調整ランド指数 (ARI) の最も低い値",
    "qini": "Qini 係数",
    "uplift_at_k": "上位 K 割の効果の差",
    "presentation_auc": "AUC (選んだ物を表示だけの物より上に並べた割合)",
    "order_cost": "発注の損",
}

# 評価で出す図 (最良を選ぶ指標の表 METRICS の figures の値) の名前. 図を
# 描く画面と, 図の見出しはこの名前で呼ぶ. テンプレートが評価に書く図 (qini_curve)
# は, 評価の種類の名前 (EVALUATION_TITLES) と同じ名前
FIGURE_NAMES = {
    "roc": "ROC 曲線",
    "pr": "PR 曲線",
    "confusion_matrix": "混同行列",
    "predicted_actual": "予測と正解の散布図",
    "residuals": "残差のヒストグラム",
    "qini_curve": "Qini の曲線",
}

# 作り方 (問題の設定の method. 学習のプロジェクトの task.yaml の method も
# 同じ値) の名前. 問いの選択肢 (METHODS) は, 説明があればこの名前の後ろに
# 括弧で添える. 選べない作り方 (RETIRED_METHODS) の名前も持つ (古い問題の
# 設定に残った答えを, 確認の文や後ろの段階の案内で名前で書くため)
METHOD_NAMES = {
    "rule": "規則",
    "pretrained": "学習済みのモデルをそのまま",
    "head": "学習済みの特徴の上に頭だけ学習",
    "partial": "一部を微調整",
    "finetune": "全体を微調整",
    "scratch": "一から学習",
}

# 選べない作り方 (学習しない作り方). 問いの選択肢には無く, 古い問題の
# 設定に残った答えは, 確認で作り方を選び直すよう伝える
RETIRED_METHODS = ("rule", "pretrained")

# 効果の見積もりの結果の種類 (問題の設定の uplift.outcome_kind) の名前と,
# 種類ごとの効果の単位. 問いの選択肢 (UPLIFT_OUTCOMES) は, この名前の
# 後ろに括弧で説明と単位を添える
UPLIFT_OUTCOME_NAMES = {
    "binary": "起きたか",
    "amount": "量",
}
EFFECT_UNIT_NAMES = {
    "binary": "確率の差",
    "amount": "値の差",
}

# 効果の見積もりの効果の決め方 (問題の設定の uplift.learner と, 推論
# パッケージの learner) の名前. 文献の呼び方のまま訳さない. 問いの選択肢
# (UPLIFT_LEARNERS) は, 説明の後ろに括弧でこの名前を添える
UPLIFT_LEARNER_NAMES = {
    "t_learner": "T-learner",
    "s_learner": "S-learner",
}

# 群の安定性の数え方 (問題の設定の group.stability と, 学習のスクリプトと
# 推論パッケージの stability の method) の名前. 問いの選択肢
# (GROUP_STABILITIES) は, この名前の後ろに括弧で説明を添える
GROUP_STABILITY_NAMES = {
    "seed": "種を変えて作り直す",
    "sample": "標本を変えて作り直す",
}

# 意思決定の型 (問題の設定の action.decision.type. ML-Inference の意思決定の
# 形の type も同じ値) の名前. 問いの選択肢 (DECISION_TYPES) は, この名前の
# 後ろに括弧で例を添える. search は ML-Inference の検索の推論パッケージの
# 判断で, 問いの選択肢には無い (推論の段階が名前に使う)
DECISION_TYPE_NAMES = {
    "quantity": "量を決める",
    "select": "対象を選ぶ",
    "triage": "振り分ける",
    "move": "位置を決めて動かす",
    "none": "意思決定しない",
    "treat": "効果の上位から配る",
    "price": "利益が最も大きい値段を選ぶ",
    "order": "損の比で発注の数を決める",
    "search": "近い順に上位 K 件を返す",
}

# 意思決定の欄 (問題の設定の action.decision の項目. ML-Inference の意思
# 決定の形の項目も同じ値) の名前. 問いの欄 (DECISION_TYPES の fields) は,
# この名前の後ろに括弧で説明を添える. 型によって名前の変わる欄は
# DECISION_TYPE_FIELD_NAMES に置く
DECISION_FIELD_NAMES = {
    "under_cost": "1 単位足りないときの損",
    "over_cost": "1 単位余ったときの損",
    "stock": "今ある量",
    "step": "量の刻み",
    "value": "当たり 1 件の価値",
    "cost": "行動 1 件の費用",
    "effect_kind": "効果の渡し方",
    "effect": "行動の効果",
    "effect_goal": "効果の向き",
    "budget": "行動する件数の上限",
    "budget_cost": "費用の上限",
    "miss_cost": "当たりを見逃す損",
    "false_alarm_cost": "外れを回す損",
    "capacity": "回せる件数の上限",
    "positive": "陽性クラス",
    "candidates": "値段の候補",
    "max_change": "値段を変える幅の上限",
    "shortage_cost": "品切れの損",
    "holding_cost": "売れ残りの損",
    "max_order": "発注の数の上限",
    "k": "返す件数",
    "max_latency_ms": "待ち時間の上限",
    "tolerance": "成功とみなすずれの上限",
    "failure_cost": "失敗したときの損",
}

# 意思決定の型ごとに名前の変わる欄 (効果の上位から配る型の件数は配る数)
DECISION_TYPE_FIELD_NAMES = {
    "treat": {"budget": "配る数の上限"},
}

# 意思決定の欄の選んで書く値 (効果の渡し方 effect_kind と, uplift の向き
# effect_goal) の名前. 要約の文の効果の欄は, 渡し方の名前で呼ぶ
DECISION_OPTION_NAMES = {
    "share": "防げる割合",
    "uplift": "確率の差",
    "reduce": "当たりを減らす",
    "raise": "当たりを増やす",
}


def decision_field_name(decision: dict, field: str) -> str:
    """
    意思決定の欄を要約の文に出す名前にする関数

    Parameters
    ----------
    decision: dict
        意思決定 (type と, 書いた項目)
    field: str
        欄 (意思決定の項目)

    Returns
    ----------
    name: str
        型で名前の変わる欄は型の名前. 効果は渡し方の名前 (既定は防げる
        割合). 他は DECISION_FIELD_NAMES の名前 (表に無い欄はそのまま)
    """
    typed = DECISION_TYPE_FIELD_NAMES.get(str(decision.get("type")), {})
    if field in typed:
        return typed[field]
    if field == "effect":
        kind = str(decision.get("effect_kind") or "share")
        return DECISION_OPTION_NAMES.get(kind, DECISION_FIELD_NAMES[field])
    name = DECISION_FIELD_NAMES.get(field, field)

    return name
