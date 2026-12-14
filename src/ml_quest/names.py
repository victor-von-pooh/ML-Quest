# タスク, 指標, 役割の画面の名前. 全ての段階の画面と文は, この表の名前で
# タスク, 指標, 役割を呼ぶ (他のリポジトリはコピーせずにここから読む). 学習の
# スクリプトの雛形 (書き出すもの) は ML-Quest を読めないので, 雛形の文に
# 書いた名前はテストでこの表と同じかを確かめる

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
    "generate": "作る",
    "rank": "ランキング",
    "group": "クラスタリング",
    "effect": "効果を見積もる",
}

# 指標 (問題の設定の evaluation.metric と, 学習の記録と評価の列の名前) の
# 名前. 文献で英語のまま呼ぶ指標は訳さない. acc は accuracy の別名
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
}
