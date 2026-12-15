# タスク, 指標, 役割, 出力の形の画面の名前. 全ての段階の画面と文は, この
# 表の名前でタスク, 指標, 役割, 出力の形を呼ぶ (他のリポジトリはコピー
# せずにここから読む). 学習のスクリプトの雛形 (書き出すもの) は ML-Quest
# を読めないので, 雛形の文に書いた名前はテストでこの表と同じかを確かめる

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
}

# 出力の形 (問題の設定の output と, 学習のプロジェクトの task.yaml の
# output) の名前. action は方策の雛形が task.yaml に書く値で, 問いの
# 選択肢には無い. 問いの選択肢 (OUTPUTS) は, 説明があればこの名前の
# 後ろに括弧で添える
OUTPUT_NAMES = {
    "class": "クラス",
    "value": "値",
    "distribution": "分布",
    "region": "位置や領域",
    "shape": "3D の形",
    "text": "文",
    "image": "画像",
    "table": "表",
    "ranking": "順位",
    "cluster": "グループ",
    "effect": "行動ごとの差",
    "action": "行動",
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
