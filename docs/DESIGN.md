# 設計

ML-Quest の今の設計と決まりをまとめる.

## 1. 役割と位置づけ

「機械学習を全て GUI 上で行う」アプリ (問題の設定, データの分析, モデルの作成・選定, 学習・評価, 推論の段階に分けて作ることを目指している) のうち, 「問題の設定」の段階でライブラリを担う. 画面は ML-Pathfinder.

機械学習は課題を解く手段の 1 つにすぎない. 推論や学習がゴールになるのを防ぐため, 課題から始めて, 課題を分解し, どの部分を機械学習に任せると課題の解決につながるかの筋道を, 1 つのファイル (問題の設定) に残す. 後続の段階 (データの分析, モデルの作成・選定, 学習・評価, 推論) が必要とする値 (目的変数, タスク, 使ってよい列, 評価の指標, 意思決定の損得と制約) は, 全てこの筋道から出る.

- **問い**: 問題の設定を決まった順の問いで埋める. 問いの並びと中身はこのライブラリが持ち, 画面 (ML-Pathfinder) はそれを順に出すだけ
- **確認**: 答えどうしの食い違い (量を決めるのに分類のタスク, 予測の時点で分からない列を使う, など) と, 足りない答えを一覧にする
- **受け渡し**: 後続の段階ごとに, 問題の設定から決まる値をまとめて返す
- **雛形**: 問題の設定から, 学習のプロジェクト (学習・評価の段階が学習する ML-Found の雛形. config と学習のスクリプト) を書き出す. 作り方はどれも学習する (一から学習するか, 既製のモデルの重みを元に学ぶ). 学習せずに既製のモデルや規則をそのまま使う作り方は持たない (ML-Studio が届ける結論は, 学んで比べて決めることなので)
- **機械学習を使わない出口**: 課題の分解の結果, 機械学習が不要だ (ルールや集計, 今のやり方の改善で足りる) と分かっていれば, そこで終えられる. 問題の設定は機械学習の入口ではなく, 機械学習が必要かを決める場所. 今のやり方で足りるかを確かめたいなら, 機械学習を使うと答え, 今のやり方 (規則など) の答えを比べる相手として入れる. 比べられる課題では, 学習・評価の段階で今のやり方とも比べる. 入れたデータが画像, 文, 音声, 点群のときと, 時刻の無い課題で意思決定しないときは比べず, 今のやり方での指標の値を答えていれば目安として並べる
- **他の段階との分け方**: 後続の段階は, 問題の設定のファイルをこのライブラリを通して読む (YAML を自分で解釈しない). 段階どうしをつなぐかは, 必要だと分かった所から段階ごとに決める (今は, データの分析の段階 (ML-Fathom) は「この問題から始める」と反映し, 推論の段階 (ML-Provide) は推論パッケージに問題の設定をつないで損得を読む. モデルの作成・選定の段階 (ML-CreateArchitecture) と学習・評価の段階 (ML-Dashboard) は, 問題の設定から始めるのに必要な値 (モデルの定義の保存先, 役割に合う雛形, 監視する指標と向き) を受け渡しの値で受け取る. 出力の大きさはデータセットから入れる)
- 依存は軽くする (PyYAML と pandas. pandas はデータのファイルから列の名前を読むためだけ). 前処理や学習はしない. 手元のデータから答えの候補を出す部分 (下の「データからの候補」) だけは ML-EDA を使う (追加の依存 `ml-quest[data]`. ML-EDA の画像と音声の追加の依存 `image` と `audio` (Pillow と soundfile) も入れ, 画像と, WAVE 以外の音声も読めるようにする. データの読み方は ML-EDA が持つ約束なので, コピーして作り直さない)

## 2. 他のリポジトリとの約束

| 約束 | 持つか読むか | バージョン | 使う側と中身 |
| --- | --- | --- | --- |
| 問題の設定 (`problem.yaml`) | 持つ | `format_version` 3 (バージョン 1 とバージョン 2 も読み, バージョン 3 に移す. 新しいバージョンはエラーで止まる) | 下の「問題の設定の形」. 型の値の名前 (役割, 1 件の単位, 出力の形, 正解の出どころ, 作り方, 正解の種類) もこのライブラリが持ち, 他の段階はコピーして使う |
| リポジトリに置く問題のファイル (`ml-studio/*.yaml`) | 読む (`list_repository_problems`, `read_repository_problem`. パッケージからも読める) | 問題の設定の `format_version` 3 の形 (書かなければ 3) | 使う人が自分のリポジトリに書き, 問題の設定の画面 (ML-Pathfinder) が選んで取り込む. 下の「リポジトリに置く問題のファイル」 |
| 手引きの問いの表 (`repository.py` の `question_table`. パッケージからも読める) | 持つ | 無し | ML-Studio の使う人向けの手引きが載せる「キー, 問い, 選べる値」の表. 手で写さず, この関数の結果と合っているかを確かめる |
| タスク, 指標, 役割, 出力の形の名前 (`names.py` の `TASK_NAMES`, `METRIC_NAMES`, `ROLE_NAMES`, `OUTPUT_NAMES`. パッケージからも読める) | 持つ | 無し | 全ての段階の画面と文は, タスク, 指標, 役割, 出力の形をこの名前で呼ぶ. 役割の名前は, 学習のプロジェクトの `task.yaml` と推論パッケージの `role` にも使う (同じ値のため). 出力の形の名前は, 学習のプロジェクトの `task.yaml` の `output` にも使い, 方策の雛形が書く `action` の名前も持つ. 役割と出力の形の選択肢 (`ROLES` と `OUTPUTS`) は, この名前か, この名前の後ろに括弧で説明を添えた文. 他の段階は名前をコピーせず, このライブラリから読む. uplift のタスクは「効果を見積もる (uplift)」. 文献で英語のまま呼ぶ指標 (loss, accuracy, MAE など) は訳さない. 指標の名前は, 問題の設定では選べず, 雛形が評価に書く指標 (`ari`, `order_cost` など) の名前も持つ (判定の文と評価の表が同じ名前で呼ぶため). 学習のスクリプトの雛形 (書き出すもの) はこのライブラリを読めないので, 雛形の文に書いた名前はテストで表と同じかを確かめる. 分割の名前 (学習用, 検証用など) は ML-Inference の `SPLIT_NAMES` を使う. 書き出すスクリプトは使う所で ML-Inference から読み, このライブラリの判定 (`verdict.py`) と列の予測の雛形の頭 (`skeleton.py`) が持つ分割の名前は, ML-Inference を入れた環境のテストで同じかを確かめる (このライブラリは ML-Inference に依存しないため) |
| 指標の向き, 意味の文, 範囲, 評価で出す図 (`questions.py` の `METRICS` の `better`, `note`, `range`, `ceiling`, `figures`, `METRIC_EXTRA_NOTES`, `METRIC_EXTRA_BETTER`, `METRIC_EXTRA_RANGES`, `names.py` の `METRIC_ALIASES` と `FIGURE_NAMES`, `problem.py` の `metric_note`, `metric_better`, `metric_range`, `metric_figures`. パッケージからも読める) | 持つ | 無し | 問題の設定, 学習・評価, 結論の画面が, 同じ指標を同じ向き, 意味, 範囲, 図で読むための表. 範囲と図も他の段階はコピーせず, `metric_range` と `metric_figures` で引く (下の「最良を選ぶ指標」). 他の段階は向きと意味の文をコピーせず, このライブラリから読む. `note` は指標が何を数えるかを書いた画面の文で, 良い向きは書かない (向きは `better` で, 画面が添えるため). 同じ値の行 (`loss`) は役割ごとに別の文を持つので, 他の段階は `metric_note` で問題の設定に合う行の文を引く (下の「最良を選ぶ指標」). 学習の記録の名前が `METRICS` の値と違う指標は, `METRIC_ALIASES` で値に読み替える (`acc` は `accuracy`. `METRIC_NAMES` の `acc` の名前は読み替えた先の名前と同じ). `METRICS` に行の無い, 雛形が評価に書く指標 (`ari`, `ari_min`, `ndcg_at_k`, `uplift_at_k`, `presentation_auc`, `order_cost`) の意味の文は `METRIC_EXTRA_NOTES` に, 向きは `METRIC_EXTRA_BETTER` に持つ (雛形が評価の `better` に書く向きと同じ). 他の段階は向きを `metric_better` で引く. どちらにも無い指標 (f1 など) の向きと意味は, 読む側が決める |
| 問題の設定の値の名前 (`names.py` の `METHOD_NAMES`, `RETIRED_METHODS`, `UPLIFT_OUTCOME_NAMES`, `EFFECT_UNIT_NAMES`, `UPLIFT_LEARNER_NAMES`, `GROUP_STABILITY_NAMES`, `DECISION_FIELD_NAMES`, `DECISION_TYPE_FIELD_NAMES`, `DECISION_OPTION_NAMES`, `DECISION_TYPE_NAMES` と `decision_field_name`. パッケージからも読める) | 持つ | 無し | 作り方, 効果の見積もりの結果の種類と効果の単位, 効果の決め方, 群の安定性の数え方, 意思決定の欄と選んで書く値, 意思決定の型の名前. 他の段階は名前をコピーせず, このライブラリから読む. 問いの選択肢と欄の題は, この名前か, この名前の後ろに括弧で説明を添えた文 (効果の決め方だけは, 説明の後ろの括弧に文献の呼び方の名前 T-learner と S-learner を入れる). 型で名前の変わる欄 (効果の上位から配る型の `budget` は「配る数の上限」) は `DECISION_TYPE_FIELD_NAMES` に置く. 意思決定の型の選択肢の題は, `DECISION_TYPE_NAMES` の型の名前の後ろに括弧で例を添える. 異常の検知の件数の上限 (`anomaly.capacity`) は推論パッケージに振り分けの意思決定の `capacity` として渡るので, 名前は `DECISION_FIELD_NAMES` の `capacity` (回せる件数の上限) を使う. 問いの説明と, 雛形が書く評価の説明, ログ, config の注, README がこの名前で呼ぶ (意味が伝わりにくい所は, 後ろに括弧で「人が 1 回に確認する件数」を添える). 要約の文の欄の名前は `decision_field_name(decision, field)` が決め, 効果の欄は渡し方の名前 (防げる割合か確率の差) で呼ぶ. 群の安定性の名前は書き出す雛形に入れ, ML-Inference の `grouping.STABILITY_NAMES` とはテストで同じかを確かめる. ML-Inference は ML-Quest に依存できないので, 効果の単位の名前 (`uplift.EFFECT_NAMES`) と発注の判断の 2 つの損の名前 (`demand.py` のエラーの文) のコピーを持つ. これもテストで同じかを確かめる |
| 評価の名前と列の名前 (`evaluation_names.py` の `EVALUATION_TITLES`, `EVALUATION_COLUMN_NAMES` と `evaluation_kind`. パッケージからも読める) | 持つ | 無し | 書き出す雛形が書く評価 (`evaluations/<名前>.json`) の種類ごとの画面の名前と, 列の画面の名前. 同じ列の名前が評価で別の意味になるので, 評価の種類ごとに持つ. 分割の付く評価 (`anomaly_top_test` など) の種類は, 終わりの分割を除いた名前 (`evaluation_kind` が返す). 比べる相手との差の表 (今のやり方との比べ `baseline_<分割>`, 群の安定性, ランキングの `ranking_<分割>`, ML-Inference の検索の推論パッケージが持つ `search_valid`, 異常の検知, 効果の見積もり, 需要の予測と発注) は, `<指標>_baseline` と `<指標>_diff` の列の名前も持つ. 名前は `compared_names` が指標の名前 (`METRIC_NAMES`) に「(比べる相手の値)」「(比べる相手との差)」を添えて作る (ML-Dashboard の評価のタブが添える言葉と同じ). 名前が括弧で終わる指標 (`presentation_auc`) は, 括弧が 2 つ続かないように, 添える列だけ短い名前 (`COMPARE_SHORT_NAMES`.「AUC」) を使う. 今のやり方との比べの指標は問題の設定で選ぶので, 列の名前は `METRIC_NAMES` の全ての指標から作る. 選べない指標 (`ari`, `order_cost` など) の名前も入るが, 雛形が評価の表に書く列は選んだ指標の列だけなので, 画面の行は増えない. 雛形の学習のテストで, これらの評価の表の全ての列に名前があることを確かめる. 学習・評価の段階の画面は写さずにこの名前を使う. 列の説明の文は画面が持つ |
| 受け渡しの値 (`handoff`) | 持つ | 問題の設定のバージョンに従う | 各段階の約束と同じ名前と形で返す (意思決定は ML-Inference の `decision` の形そのまま, 必要な機能は ML-Found の登録簿の名前, モデルの作成・選定の雛形は ML-ModelControl の同梱の例の名前, 監視する指標と向きは ML-Found の config の `trainer.monitor` と `trainer.mode` の値, など). 型 `assembly` の問題では部品の組 (`assembly`) も返す. 下の「受け渡し」 |
| ML-Found のプロジェクトの形 | 書く (ML-Found の約束) | ML-Found の `docs/FORMAT.md` の「プロジェクトの形」, 「evaluations」, 「samples」(一覧のバージョン 2) | 雛形 (config と学習のスクリプト, `task.yaml`, 比べる相手との評価の表と列ごとの指標の向き `better`, ファイルの組と画像と表の生成の見本. 画像と表の生成の config は重みの指数移動平均 `trainer.ema` を書く. 方策の雛形は方策パッケージ `policy/` (ML-Found の `export_policy`) とガードレール指標の表を書く. ランキングの雛形は学習した重み, 利用者とアイテムの番号の表 `rank_index.json` と評価の表を書き, ランキングの推論パッケージを作る. クラスタリングの雛形は学習した重み, グループの安定性とグループの要約の評価の表, 行ごとのグループの割り当て `group_assignments.csv`, 列のエンコードとグループの中心 `group_centers.json` を書き, グループ分けの推論パッケージを作る. 効果の見積もりの雛形は学習した重み, Qini 係数と上位 K 割の効果の差の表と Qini の曲線, 行ごとの効果 `uplift_effects.csv`, 効果の決め方 `uplift_estimator.json` を書き, 効果の推論パッケージを作る. 価格の最適化の雛形は学習した重み, 販売数の誤差と見込みの利益の評価の表, 商品ごとの選んだ値段 `price_choices.csv`, 値段の決め方 `price_estimator.json` を書き, 値段の推論パッケージを作る. 需要の予測と発注の雛形は学習した重み, 分位点の誤差と loss と発注の損の評価の表, 発注を決める日の行ごとの発注の数 `demand_orders.csv`, 需要の決め方 `demand_estimator.json` を書き, 需要の推論パッケージを作る. 異常の検知の距離に基づく異常スコアは, 学習するパラメータの無いモデル (中心と精度行列をバッファに持つ) を ML-Found の `Trainer` の `fit` で検証だけ 1 回数え (ML-Found の docs/DESIGN.md の「11. 更新の手順」のパラメータの無いモデルの扱い), 他の実験と同じく `run.json`, `history.csv`, `final_model.pt` を残す). 学習のスクリプトは利用者のコードなので, ML-EDA, ML-ModelControl, ML-Found, ML-Inference を使う形で書く (このライブラリ自身はそれらに依存しない). モデルの定義は ML-Found が実験にコピーしたもの (`Experiment.model_spec_path`) から組み立てる. config の `requires` には, 学習のスクリプトが読み込むライブラリを ML-Found の登録簿の名前 (`eda`, `modelcontrol`, `inference`. 画像の生成で最良を選ぶ指標が FID なら `fid` も. 既製のモデルの手順をレシピに持つ列の予測では `huggingface` も) で書く. ファイルの組の雛形の config の `model.placeholder: true` (定義が無くても仮のモデルで学習できる目印) は ML-Dashboard の学習の準備が読む. 下の「雛形」と「ファイルの組の雛形」 |
| 結果の良し悪しの判定の表 (`evaluations/trivial_<分割>.json`) | 書く. 読んで判定するのもこのライブラリ (`ml_quest.verdict_files` が読み, `ml_quest.verdict` が判定する) | 下の「結果の良し悪しの判定」(バージョンが無い. 列の名前と分割の名前) | 列の予測の雛形 (分類と回帰. 表, 時系列, 画像, 文, 音声) の `train.py` が, ML-Found の `save_evaluation` で表を書く. 表には 2 種類の行がある. `metric` の無い行は 1 行が 1 つの比べる相手. `metric` のある行は, 問題の設定で選んだ指標で正解の列ごとに比べた値. 学習・評価の段階 (ML-Dashboard) と推論の段階 (ML-Provide) が `read_verdict` で読み, `ml_quest.verdict` が結果の良し悪しを判定する (`metric` のある行があれば列ごとに. 決め方は下の「結果の良し悪しの判定」). 意思決定の型を選んだ問題は, 同じ分割で損の差の表 (`evaluations/decision_<分割>.json`) も書く. 損の差の表があれば, 全体の判定はその表で決める. 下の「結果の良し悪しの判定の表」 |
| 列ごとのずれの表 (`evaluations/target_errors_<分割>.json`) と見逃しと空振りの表 (`evaluations/outcomes_<分割>.json`) | 書く | 下の「列ごとのずれの表と見逃しと空振りの表」(バージョンが無い. 列の名前と分割の名前) | 列の予測の雛形 (回帰と予測, 分類) の `train.py` が, ML-Found の `save_evaluation` で書く. 学習・評価の段階 (ML-Dashboard) が読み, 問題の言葉 (列ごとの元の単位のずれ, 見逃しと空振りの数) で画面に出す. 見逃しと空振りの表の列の名前は, 推論の段階 (ML-Provide) の答え合わせに出る数 (`hit`, `miss`, `false_alarm`, `pass`) とそろえ, 答えは推論の段階と同じ境目 (下の「意思決定の当てはめ方」の `decision_threshold`) で決める |
| 意思決定の当てはめ方 (`decision_threshold`, `conclusion_scope`) | 持つ | 問題の設定のバージョンに従う | 問題で決めた意思決定を, 行動するかを決める境目と, 推論の結論が言うこと (最新の答えか, まとめて振り分けた結果か) にする. 学習・評価の段階 (ML-Dashboard. 見逃しと空振りの表を通して), 推論の段階 (ML-Provide), ML-Studio が呼ぶ. 下の「意思決定の当てはめ方」 |
| ML-Inference のノイズだけの推論パッケージの作成 (`make_bundle` の出力の形 `table` と列のエンコード `output_options.columns`) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョン 7 (表の出力のノイズだけの推論パッケージ) | 表の生成の雛形の `train.py` が, 実験の列のエンコード (`table_columns.json`) を渡して推論パッケージにコピーさせる. 列の名前に使えない名前 (予測の表の列) は ML-Inference の決まりをコピーする. 下の「表の生成の雛形」 |
| ML-Inference のランキングの推論パッケージの作成 (`make_rank_bundle` と, 実験の `final_model.pt`, `model_spec.yaml`, `rank_index.json`) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョン 8 (ランキングの推論パッケージ) | ランキングの雛形の `train.py` が, 実験のディレクトリ, コピーした定義, config の `rank.k` と反応の表の列 (`rank.user`, `rank.item`, `rank.reaction`) を渡す. 番号の表の形 (`users` と `items` の, 文字にして重ならない値の並び) とワンホットの入力と出力の名前は ML-Inference の約束に合わせる. 下の「ランキングの雛形」 |
| ML-Inference のグループ分けの推論パッケージの作成 (`make_group_bundle` と, 成果物の `group_centers.json`, `group_assignments.csv`, `evaluations/group_stability.json`, `evaluations/group_summary.json`. クラスタリングで学習する雛形は実験の `final_model.pt` と `model_spec.yaml` も) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョン 9 (グループ分けの推論パッケージ). 学習の表を渡すと, ML-Inference がグループごとのグループの中心から遠い行の閾値を持たせたバージョン 16 になる | クラスタリングで学習する雛形の `train.py` が, 実験のディレクトリ, 学習に使った表と読み方 (config の `data.dataset` と, 問題の設定の手元のデータの読み方) を渡す (バージョン 9). 成果物の名前と形 (列のエンコード, グループの中心, 割り当ての表の列, 評価の表の行) と入力 `x` と出力 `embedding` の名前は ML-Inference の約束に合わせる. 下の「クラスタリングの雛形」 |
| ML-Inference の異常スコアの推論パッケージの作成 (`make_anomaly_bundle` と, 成果物の `anomaly_scorer.json`, `anomaly_recipe.yaml`, `anomaly_scores.csv`, `evaluations/anomaly_<分割>.json`. オートエンコーダーは実験の `final_model.pt` と `model_spec.yaml` も) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョン 11 (異常スコアの推論パッケージ) | 異常の検知の雛形の `train.py` が, 実験のディレクトリと, 学習に使った元の表と読み方 (config の `data.source` と, 問題の設定の手元のデータの読み方) を渡す. 推論パッケージの作成は元の表の異常スコアを `anomaly_scores.csv` と行の id で比べる. 成果物の名前と形と, 入力 `x` と出力 `recon` の名前は ML-Inference の約束に合わせる. 下の「異常の検知の雛形」 |
| ML-Inference の効果の推論パッケージの作成 (`make_uplift_bundle` と, 成果物の `uplift_estimator.json`, `uplift_recipe.yaml`, `uplift_effects.csv`, `evaluations/uplift_<分割>.json`, `evaluations/qini_curve_<分割>.json` と, 実験の `final_model.pt` と `model_spec.yaml`) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョン 12 (効果の推論パッケージ. 効果の決め方が `t_learner`) とバージョン 18 (`s_learner`) | 効果の見積もりの雛形の `train.py` が, 実験のディレクトリと, 学習に使った元の表と読み方 (config の `data.source` と, 問題の設定の手元のデータの読み方) を渡す. 推論パッケージの作成は元の表の効果を `uplift_effects.csv` と行の id で比べる. 成果物の名前と形と, 入力 `x` と出力の名前 (`t_learner` は `treated` と `control`. 推論パッケージの `uplift` も同じ 2 つがある. `s_learner` は結果の予測 `outcome` の 1 つで, 推論パッケージの `uplift` は `output` にこの名前がある) は ML-Inference の約束 (ML-Inference の docs/DESIGN.md の「効果の推論パッケージ」) に合わせる. 下の「効果の見積もりの雛形」 |
| ML-Inference の値段の推論パッケージの作成 (`make_price_bundle` と, 成果物の `price_estimator.json`, `price_recipe.yaml`, `price_choices.csv`, `evaluations/price_<分割>.json` と, 実験の `final_model.pt` と `model_spec.yaml`) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョン 13 (値段の推論パッケージ) | 価格の最適化の雛形の `train.py` が, 実験のディレクトリと, 学習に使った元の表と読み方 (config の `data.source` と, 問題の設定の手元のデータの読み方) を渡す. 推論パッケージの作成は元の表で選んだ値段を `price_choices.csv` とキーの列 (商品の id の列. 無ければ行の id の列) で比べる (比べるのは, 実験の表に 1 つの分割の 1 行だけがあるキー). 成果物の名前と形と, 入力 `x` と出力 `units` の名前は ML-Inference の約束 (ML-Inference の docs/DESIGN.md の「値段の推論パッケージ」) に合わせる. 下の「価格の最適化の雛形」 |
| ML-Inference の需要の推論パッケージの作成 (`make_demand_bundle` と, 成果物の `demand_estimator.json`, `demand_recipe.yaml`, `demand_orders.csv`, `evaluations/demand_<分割>.json` と, 実験の `final_model.pt` と `model_spec.yaml`) | 呼ぶ (書き出すスクリプトが) と書く (成果物は ML-Inference の約束) | 推論パッケージのバージョン 14 (需要の推論パッケージ). `demand_estimator.json` の `format_version` 1 | 需要の予測と発注の雛形の `train.py` が, 実験のディレクトリと, 学習に使った元の表と読み方 (config の `data.source` と, 問題の設定の手元のデータの読み方) を渡す. 推論パッケージの作成は元の日ごとの記録で決めた発注の数を, `demand_orders.csv` と商品の id と日付で比べる. 成果物の名前と形 (キー, 表の列, 評価の行の値) と, 入力 `x` と出力 `quantiles` の名前は ML-Inference の約束 (ML-Inference の docs/DESIGN.md の「需要の推論パッケージ」の「実験の成果物」) で決まり, 雛形はその形で書く (このライブラリはバージョンが無い. ML-Inference がバージョンを上げたら雛形を合わせる). 発注の数の決め方 (τ の分位点の補い方, 整数への丸め方, 上限での切り方, 前の期間と同じ数の発注) も同じ節の「発注の判断」の式に合わせる. 下の「需要の予測と発注の雛形」 |
| ML-EDA のグループの要約の行 (`describe_groups` の `groups`) | 合わせる (雛形のグループの要約の行の形) | バージョンが無い (行のキーと順と値) | クラスタリングの雛形の `evaluations/group_summary.json` の行は, ML-EDA のグループの要約の行と同じキー, 順, 値にする (画面で学習の前と後のグループを同じ表で見せるため). グループを作る列にできない名前 (`GROUP_TAKEN`) は, ML-EDA のグループの要約の関数が受け付けない名前 (グループの要約のキーと 1 件の決まったキー) と同じ値にする. ML-EDA はこの名前を公開の名前で持たず, このライブラリは ML-EDA に依存しないので, 同じ値を `questions.py` に持つ. 下の「グループを作る列とグループの数」と「クラスタリングの雛形」 |
| ML-Inference の量の決め方と予測誤差の測り方 (`ml_inference.decision` の `best_amount`, `outcomes`, `quantity_cost` と, `ml_inference.uncertainty` の `residual_quantiles`, `UNCERTAINTY_ROWS`) | 呼ぶ (書き出すスクリプトが) | バージョンが無い (関数の名前と引数) | 量を決める型の列の予測の回帰の雛形の `train.py` が, 損の差の表の置く量を, 推論の段階 (ML-Inference の `decide_quantity`) と同じ関数で決める. 推論パッケージを作る前に表を書くので, 推論パッケージは使わず, 推論パッケージが作るときに測る予測誤差と同じ行 (検証用の分割の先頭の `UNCERTAINTY_ROWS` 行) で予測誤差を測る. 分布の出力の分位点を 1 % から 99 % に補う決まり (ML-Inference の `model_outcomes`) は, 推論パッケージを引数に取るので雛形に同じ式を書く. 雛形の学習のテストが, 表の損が推論パッケージの `decide` で決めた置く量の損と合うことを確かめる. 下の「雛形」の「損の差の表」 |
| ML-Inference のガードレール指標の数えられる量 (`GUARD_COUNTS`) | コピーする | バージョンが無い (型ごとの量の一覧) | ガードレール指標がバックテストで数える量の問い (`issue.guard.counted`) の選択肢と, 受け渡しの推論の `guard` の `counted`. 一覧は意思決定の型 (`quantity`, `select`, `triage`) ごとに, 量の名前から説明 (`description`) と向き (`better`) がある形のまま `questions.GUARD_COUNTS` にコピー (ML-Inference を入れなくても問えるように), 食い違いはテストで確かめる (ML-Inference を入れなければ飛ばす. CI の `train` のジョブで照らす). 下の「ガードレール指標の受け渡し」 |
| 行動の言い方の動詞の部分と否定 (`verb_of`, `negate`) | 持つ | バージョンが無い (言い方の決まり) | 学習・評価の段階 (ML-Dashboard) と推論の段階 (ML-Provide) が呼び, 表と文の「傘を持っていく」「傘を持っていかない」に使う. 5 節の「結論の文に使う言葉」 |
| データセットに効く答えのバージョン (`dataset_answer_version`) | 持つ | バージョンが無い (sha256 の 16 進の文字列) | データの分析の段階の ML-Fathom が, データセットを書き出すときに目印に残し, 今の値と比べて段階の進捗の古いを決める (ML-Studio の R13). 5 節の「バージョンと, バージョン 1 から移す」 |
| モデルの定義の形に効く答えのバージョン (`model_answer_version`) | 持つ | バージョンが無い (sha256 の 16 進の文字列) | モデルの作成・選定の段階の ML-CreateArchitecture が, データセットの要らない問題で定義を保存するときに目印に残し, 今の値と比べて段階の進捗が古いかを決める (ML-Studio の R13). 5 節の「バージョンと, バージョン 1 から移す」 |
| 雛形のモデルの定義の約束 (`model_contract`, `check_model_contract`) | 持つ | バージョンが無い (入力と出力の名前, 最後の次元の大きさのキー) | モデルの作成・選定の ML-CreateArchitecture が, 定義をプロジェクトに保存する前に, 雛形の学習のスクリプトが読む入力と出力の名前と入力の形の最後の次元の大きさに合うかをコピーせずに確かめる. 11 節の「雛形の約束」 |
| 1 件あたりの出力の形 (`frames.py` の `ITEM_SHAPES` と, 型ごとの形) | 持つ | バージョンが無い (形の名前と, 大きさを比べる軸) | 雛形の約束の出力の項目の `shape` と, 受け渡しの `assembly` の `shape`. モデルの作成・選定の段階が, 定義の出力の形を比べるときに読む. 14 の節の「1 件あたりの出力の形」 |
| ML-Inference の推論パッケージの出力の形 `segments` と `audio` (型 `assembly` の推論パッケージ) | 呼ぶ (書き出すスクリプトが) | 推論パッケージのバージョンを 1 つ上げる (読める形が増えるので, 古い ML-Inference が新しい形の推論パッケージを読み違えずに止まるようにするため) | 時間の区間と音声を出す部品の `train.py` が, ML-Inference の `make_bundle` に形と戻す処理の設定を渡す. 14 の節の「出力の部品が受け持つもの」 |
| ML-ModelControl の同梱の例の名前 (`list_examples` の `name`) | コピーする | バージョンが無い (名前の一覧) | 受け渡しのモデルの作成・選定の雛形 (`example`) と `model_example`. コピーした名前はテストで突き合わせる. 下の「受け渡し」の「モデルの作成・選定の雛形」 |
| ランキングの反応の表 | 持つ (雛形が読む形) | バージョンが無い (列の名前は問題の設定の答え) | 1 行が 1 つの反応の表. 利用者, アイテム, 時刻の列と, 任意の反応の強さの列と, 任意の表示だけのフラグと提示の列. ランキングの雛形の学習のスクリプトが読む. 下の「ランキングの雛形」 |
| ML-EDA の反応の表の読み込み (`load_reactions` の `shown` と `presentation`, `Reactions.frame` と `Reactions.shown`, `Reactions.notes`) | 呼ぶ (表示だけのフラグの列があるとき, 書き出すスクリプトと `rank_encoding` が) | ML-EDA の main の 14e9b8e から (追加の依存 `ml-quest[data]` の固定も同じバージョン) | 表示だけの記録の決まり (フラグの値, 提示の決め方, 除く行の順とエラー) は ML-EDA の docs/DESIGN.md の「表示だけの記録」. ML-Quest はこの読み込みをコピーせずに呼び, 除く行の数を ML-EDA と合わせる. 下の「ランキングの雛形」 |
| ML-EDA の表を整える手順のかけ方 (`Dataset.shape` と `Dataset.transform` の `shaped`) | 呼ぶ (列の予測の雛形の書き出すスクリプトが, 今のやり方と比べるとき) | ML-EDA の main の a8801d7 から (追加の依存 `ml-quest[data]` の固定はそれより新しい e22287e) | レシピの先頭に行の集計か記録の無い日の 0 埋めがあれば, 元のデータを整えてから今のやり方の値を作り, 前処理は整えた表としてかける. 11 節の「今のやり方との比べ」 |
| クラスタリングの表 | 持つ (雛形が読む形) | バージョンが無い (列の名前は問題の設定の答え) | 1 行が 1 つの対象の表. グループを作る列と, 任意の行を見分ける列. クラスタリングの雛形の学習のスクリプトが読む. 下の「クラスタリングの雛形」 |
| ML-EDA のデータの読み方とデータセット (`dataset.yaml`) | 読む | 読み方は `Data.source` (渡す読み方の設定の名前は `describe_loaders` の `options` と照らす), データセットはバージョン 1, バージョン 2, バージョン 3 (バージョン 2 とバージョン 3 はファイルの組. バージョン 3 はバージョン 2 に項目ごとの1 件ごとの前処理を足したバージョン. 新しいバージョンはエラーで止まる) | 手元のデータの読み込み (`data` に読み方を残す), レシピの雛形と反映, ファイルの組のデータセットの雛形. 下の「データからの候補」「後続の段階との受け渡しと反映」「ファイルの組の雛形」 |
| ML-EDA の異常の検知の表 (バージョン 1 の `task: anomaly`. レシピの `id` と `split.unlabeled: normal`, 説明の `anomaly`) | 読む (雛形が) | データセットのバージョン 1 | 異常の検知の雛形の `train.py` が読む. 読む約束は次のとおり. 正解の列 (`target`) は正解が少しある (`few`) ときだけあり, 書き出した値は 0 (正常) と 1 (異常) の整数. 正解の無い表は `target` が null で, 全ての行を正常と見なす. 学習用 (`train`) は正常の行だけで, 異常の行は検証用とテスト用にだけ入る. 正解の欠損のある行は, レシピの `split.unlabeled` が `normal` なら正常 (正解 0) として分け, `keep` なら `unlabeled` の分割に入る (異常スコアを出すが評価には使わない). 行の id の列 (説明の `anomaly.id`. レシピの `id` を書かなければ行の位置の `row_id`) は全ての分割に元の値のまま入り, 学習に使う列 (`features`) には入らない. 検証用とテスト用に異常の行があるかは, 説明の `anomaly.rows` の分割ごとの `anomaly` の数で決める (1 以上なら Precision@K と PR-AUC, 0 なら異常スコアの分布と上位の行の要約). タスクが `anomaly` でないデータセット, 説明に `anomaly` の無いデータセットと, 数でない学習に使う列か欠損値の残るデータセットは, 学習の前に止めて案内する. レシピの雛形 (`recipe_from`) はこの形で下書きする. 下の「異常の検知の列と異常スコア」「異常の検知の役割」「異常の検知の雛形」 |
| ML-EDA の介入の記録の表 (バージョン 1 の `task: uplift`. レシピの `target`, `treatment`, `outcome`, `id` と `split.method: stratified`, 説明の `uplift`, `Dataset.treatment`) | 読む (雛形が) | データセットのバージョン 1 | 効果の見積もりのレシピの雛形 (`recipe_from`) と反映し (`apply_recipe`) と, 雛形の学習のスクリプトが読む. 読む約束は次のとおり. 結果の列 (`target`) は全ての分割にあり, 結果の種類 (説明の `uplift.outcome`) が `binary` なら整数の 0 と 1, `amount` なら数. 処置は `Dataset.treatment(分割)` で読む (`arrays` の行と同じ順の int64 の 0 (対照群) と 1 (処置群)). 処置の列は学習に使う列 (`features`) に入らない. 行の id の列 (説明の `uplift.id`. レシピの `id` を書かなければ行の位置の `row_id`) は全ての分割に元の値のまま入り, 学習に使う列に入らない. 分割は処置で層を作る `stratified` だけで, 割合が 0 より大きい分割 (学習用は必ず) には処置群と対照群が 1 行以上ある. 結果の欠損のある行は, レシピの `split.unlabeled` が `drop` (既定) なら削除し, `keep` なら `unlabeled` の分割に入る (`arrays` の結果が無い. 効果を出すが評価には使わない). 説明の `uplift.splits` は分割ごとのグループの行の数と結果の平均と差. タスクが `uplift` でないデータセット, 説明に `uplift` の無いデータセットと, 数でない学習に使う列か欠損値の残るデータセットは, 学習の前に止めて案内する. 下の「効果の見積もりの列と配る数」「効果の見積もりの役割」 |
| ML-EDA の値段を変えた記録の表 (バージョン 1 の `task: price`. レシピの `target`, `price`, `cost`, `product`, `id` と `split.method: stratified`, 説明の `price`, `Dataset.price`, `Dataset.price_inputs`, `Dataset.cost`) | 読む (雛形が) | データセットのバージョン 1 | 価格の最適化のレシピの雛形 (`recipe_from`) と反映し (`apply_recipe`) と, 雛形の学習のスクリプトが読む. 読む約束は次のとおり. 販売数の列 (`target`) は全ての分割にあり, 0 以上の数 (`arrays` の正解は float32). 値段の列 (説明の `price.price`) は学習に使う列 (`features`) の**最後の列**で, 値段の手順 (`clip`, `log`, `standardize`, `minmax`) をかけた値. 手順をかける前の元の値段は `Dataset.price(分割)` (`arrays` の行と同じ順の float64), 原価は `Dataset.cost(分割)` (float64. 原価の列が無ければ None で, 利益は原価を 0 とした売上で数える). 候補の値段での入力は `Dataset.price_inputs(分割, 値段)` (分割の `x` のコピーの値段の列だけを, 渡した元の値段 (1 つの数か行ごとの並び. 0 より大きい有限の数) に学習用で当てはめた値段の手順をかけた値に置き換える. 新しい行の値段の列を変えて `transform` にかけても同じ値). 原価, 商品の id (説明の `price.product`), 行の id (説明の `price.id`. レシピの `id` を書かなければ行の位置の `row_id`) の列と元の値段の列 `price_raw` は全ての分割に元の値のまま入り, 学習に使う列に入らない. 分割は値段の段で層を作る `stratified` だけで, 同じ商品の行は複数の分割に入りうる. 販売数の欠損のある行は, レシピの `split.unlabeled` が `drop` (既定) なら削除し, `keep` なら `unlabeled` の分割に入る (`arrays` の正解が無い). タスクが `price` でないデータセット, 説明に `price` の無いデータセットと, 数でない学習に使う列か欠損値の残るデータセットは, 学習の前に止めて案内する. 下の「価格の最適化の列と値段の候補」「価格の最適化の役割」 |
| ML-EDA の需要の記録の表 (バージョン 1 の `task: demand`. レシピの `target`, `product`, `date`, `stock`, `horizon`, `id` と `split.method: time`, 説明の `demand`, `Dataset.previous`, `Dataset.stock`) | 読む (雛形が) | データセットのバージョン 1 | 需要の予測と発注のレシピの雛形 (`recipe_from`) と反映し (`apply_recipe`) と, 雛形の学習のスクリプトが読む. 読む約束は ML-EDA の docs/DESIGN.md の「需要の記録の表」で, 雛形が頼るのは次のとおり. 1 行は商品と発注を決める日で, 正解は予測期間 (`horizon` 日) の販売数の合計 (説明の `demand.target` の列 `demand`. 分からない行の分割 `unlabeled` では欠損), 比べる相手は前の期間の合計 (`Dataset.previous(分割)`. 書き出す行では欠損しない), 在庫の数は `Dataset.stock(分割)` (float64. 在庫の数の列が無ければ None). 商品の id (説明の `demand.product`), 日付 (説明の `demand.date`. 日時の 0 時), 行の id (説明の `demand.id`) の列は全ての分割に元の値のまま入り, 学習に使う列 (`features`) に入らない. 過去の販売数は `lag` の手順でずらした列 (発注を決める日の前の日までの値). 分割は発注を決める日の順の `time` だけで, 予測期間が分割の境目をまたぐ行は落ちる. 説明の `demand` の `horizon`, `interval` と `splits.train` (`rows`, `products`, `demand_mean`) を成果物にコピーする. タスクが `demand` でないデータセット, 説明に `demand` の無いデータセットと, 数でない学習に使う列か欠損値の残るデータセットは, 学習の前に止めて案内する. 下の「需要の予測と発注の列と水準」「需要の予測と発注の役割」 |
| ML-Found の異常の検知の指標 (`precision_at_k`, `average_precision`) | 呼ぶ (書き出すスクリプトが) | バージョンが無い (公開の関数の名前と引数) | 異常の検知の雛形の `train.py` が, 行ごとの異常スコアと正解 (0 か 1) と K を渡し, Precision@K と PR-AUC を数える (検証のたびの監視と, 学習の後の評価の表). 数え方 (同点の扱い, 異常の無いときの 0) は ML-Found の決まりに従い, このライブラリでは数え直さない. 下の「異常の検知の雛形」 |
| ML-Found の推薦の指標 (`recall_at_k`, `ndcg_at_k`) | 呼ぶ (書き出すスクリプトが) | バージョンが無い (公開の関数の名前と引数) | ランキングの雛形の `train.py` が, 利用者ごとの上位のアイテムの番号と正解のアイテムの番号と K を渡し, Recall@K と NDCG を数える (検証のたびの監視と, 学習の後の評価の表と人気順の比べる相手). 数え方 (正解の無い利用者を数えない, 数える利用者がいなければ 0) は ML-Found の決まりに従い, このライブラリでは数え直さない. 下の「ランキングの雛形」 |
| ML-Found の効果を見積もる役割の指標 (`qini_curve`, `qini_coefficient`, `uplift_at_k`) | 呼ぶ (書き出すスクリプトが) | バージョンが無い (公開の関数の名前と引数) | 効果の見積もりの雛形の `train.py` が, 行ごとの効果の見積もり, 処置 (0 か 1), 結果と, 上位の割合 K (`uplift_at_k`) か残す点の数 (`qini_curve` の `points`) を渡し, Qini 係数 (検証のたびの監視と, 学習の後の評価の表), 上位 K 割の効果の差と Qini の曲線 (学習の後の評価の表と曲線) を数える. 数え方 (同点の扱い, 上位に処置群か対照群が無いときの nan, 割る面積が 0 のときの 0) は ML-Found の決まり (ML-Found の docs/DESIGN.md の 14 節の「効果を見積もるの Qini の曲線と係数, 上位 K 割の効果の差」) に従い, このライブラリでは数え直さない. 下の「効果の見積もりの雛形」 |
| 効果の見積もりの成果物 (`uplift_estimator.json`, `uplift_effects.csv`, `uplift_recipe.yaml`) | 持つ (雛形が書く形) | `uplift_estimator.json` の `format_version` 1 (`uplift_effects.csv` の列もこのバージョンに従う. キーか列を消すか, 名前, 意味, 値の型を変えるときに上げる. 読む側は知っているバージョンより新しいバージョンをエラーで止める) | 効果の見積もりの雛形が実験のディレクトリに書き, ML-Inference の効果の推論パッケージが読む (効果の決め方, 前処理のレシピのコピー, モデルの出力の名前 (`t_learner` は 2 つのグループの予測, `s_learner` は結果の予測の 1 つ) と確率や元の単位への戻し方, 配る数の上限, 学習用の行の効果の分布). 推論の段階に渡す配る判断 `{type: treat, budget}` (10 節) も, ML-Inference の効果の推論パッケージが読む形. ML-Inference の側の読む約束は ML-Inference の docs/DESIGN.md の「効果の推論パッケージ」 (キーと列はそこと突き合わせ, 変えるときはこのバージョンを上げる). 下の「効果の見積もりの雛形」の「成果物」 |
| ML-Found の価格の最適化の指標 (`price_elasticity`, `profit_lift`) | 呼ぶ (書き出すスクリプトが) | バージョンが無い (公開の関数の名前と引数) | 価格の最適化の雛形の `train.py` が, 商品ごとの今の値段と 1 % 上げた値段での予測した数 (`price_elasticity(units_now, units_up)`) と, 商品ごとの今の値段, 値段の候補の変える割合, 商品ごと候補ごとの予測した数, 原価 (無ければ None), 変える幅の上限 (`profit_lift(price, candidates, units, cost=, max_change=)`) を渡し, 弾力性と, 選んだ値段と見込みの利益の比べを数える (学習の後の評価の表と商品ごとの選んだ値段の表). このライブラリでは数え直さない. 雛形が頼る決まりは次のとおり. 候補の値段は 今の値段 × (1 + 割合) で, 候補は -1 より大きい割合を重ねずに並べ, 今の値段 (0) を含む. 割合の絶対値が上限 `max_change` を超える候補は選ばない (上限と割合は 10 進の表記どおりに比べるので, 上限 0.1 で割合 ±0.1 は選べる). 見込みの利益は (候補の値段 − 原価) × 予測した数 (原価が無ければ 0) で, 商品ごとに上限の中で最も大きい候補を選ぶ. 最も大きい利益との差が 1e-9 × max(1, |最も大きい利益|) 以下の候補は同じ利益とみなし, その中で割合の絶対値の小さい候補 (今の値段に近い候補. 同じなら割合の小さい候補) を選ぶ. 今の値段はいつも選べるので, 選んだ値段の見込みの利益は今の値段より小さくならない. 弾力性は 100 × (1 % 上げた値段での予測 − 今の値段での予測) / 今の値段での予測で, 今の予測が 0 の商品は nan (平均に数えない). 利益の比は今の利益の和が 0 以下なら nan (評価の表では空). 呼ぶ側の `max_change` は省かない (ML-Found の関数は `None` (上限無し) を受け付けるが, ガードレール指標なので問題の設定では必ず書き, 雛形は config の値を渡す). 決まりの出どころは ML-Found の docs/DESIGN.md の 14 節の「価格の最適化の弾力性と利益の比べ」(照らし合わせの場). 下の「価格の最適化の雛形」 |
| 価格の最適化の成果物 (`price_estimator.json`, `price_choices.csv`, `price_recipe.yaml`) | 持つ (雛形が書く形) | `price_estimator.json` の `format_version` 1 (`price_choices.csv` の列もこのバージョンに従う. キーか列を消すか, 名前, 意味, 値の型を変えるときに上げる. 読む側は知っているバージョンより新しいバージョンをエラーで止める) | 価格の最適化の雛形が実験のディレクトリに書き, ML-Inference の値段の推論パッケージが読む (前処理のレシピのコピー, 学習に使う列と最後の値段の列, 販売数の予測の出力の名前と戻し方, 今の値段の決め方, 値段の候補と変える幅の上限, 商品ごとの選んだ値段). 推論の段階に渡す値段の判断 `{type: price, candidates, max_change}` (10 節) も, ML-Inference の値段の推論パッケージが読む形. ML-Inference の側の読む約束は ML-Inference の docs/DESIGN.md の「値段の推論パッケージ」 (キーと列はそこと突き合わせ, 変えるときはこのバージョンを上げる). 下の「価格の最適化の雛形」の「成果物」 |
| ML-Found の需要の予測と発注の loss と指標 (学習の loss の `PinballLoss`, 評価の `pinball_loss` と `order_cost`) | 呼ぶ (書き出すスクリプトが) | バージョンが無い (公開の関数とクラスの名前と引数) | 需要の予測と発注の雛形の `train.py` が, 学習の step の loss に `PinballLoss(水準)` (予測期間の実際の需要と分位点の予測から勾配の付いた loss) を使い, 評価に `pinball_loss(実際の需要, 分位点, 水準)` (水準ごとと全体の pinball loss) と `order_cost(実際の需要, 売れる数, shortage_cost=, holding_cost=, baseline=)` (選んだ発注の数と前の期間と同じ数の発注での損の和, 差, 比) を使う (検証のたびの指標と, 学習の後の評価の表). このライブラリでは数え直さない. 雛形が頼る決まりは, 水準が 0 より大きく 1 より小さい重ならない並びであること (重なった水準はエラー. 5 節の「学ぶ水準」で 1 つにまとめる), 行ごとの損が `shortage_cost` × 足りない数 + `holding_cost` × 余った数であること, 比べる相手の損の和が 0 なら比が nan (評価の表では空) であること. 決まりの出どころは ML-Found の docs/DESIGN.md の 14 節の「需要の予測と発注の pinball loss と見込みのコスト」(照らし合わせの場). 下の「需要の予測と発注の雛形」 |
| 異常の検知の成果物 (`anomaly_scorer.json`, `anomaly_scores.csv`, `anomaly_recipe.yaml`) | 持つ (雛形が書く形) | `anomaly_scorer.json` の `format_version` 1 (`anomaly_scores.csv` の列もこのバージョンに従う. キーか列を消すか, 名前, 意味, 値の型を変えるときに上げる. 読む側は知っているバージョンより新しいバージョンをエラーで止める) | 異常の検知の雛形が実験のディレクトリに書き, ML-Inference の異常スコアの推論パッケージが読む (異常スコアの決め方, 前処理のレシピのコピー, 回せる件数の上限 (人が 1 回に確認する件数), 距離に基づく異常スコアの中心と精度行列, 学習用の正常の行の異常スコアの分布). 推論の段階に渡す意思決定 `{type: triage, capacity}` (10 節) も, ML-Inference の異常スコアの推論パッケージが読む形. 下の「異常の検知の雛形」の「成果物」 |

### リポジトリに置く問題のファイル

課題をリポジトリで既に整理している人が, 問いに画面で 1 つずつ答え直さずに済むようにするための約束. 使う人は自分のリポジトリの直下に `ml-studio/` を作り, 問題 1 つにつき YAML を 1 つ置く. 画面はその一覧から選んで取り込み, 残りの問いを画面で答える.

- **置き場所**: リポジトリの直下の `ml-studio/` の直下にある `.yaml` と `.yml` のファイル (中のディレクトリはたどらない. `.` で始まる名前は除く). ファイルの名前は自由で, 1 つのリポジトリに問題がいくつあってもよい
- **読む関数**: `read_repository_problem(root, name)` は, リポジトリのディレクトリと `ml-studio/` の中のファイルの名前を受け取り, 問題の設定 (バージョン 3) を返す. 読むのは `ml-studio/` の直下のファイルだけ. 名前にパスの区切り, `..`, 先頭の `.` があるものと, 拡張子が `.yaml` か `.yml` でないものは断る. `ml-studio/` そのものや中のファイルがリンクなら, 行き先がリポジトリの中のときだけ読む (画面から来た値をそのまま受け取るので, この関数が守る)
- **形**: 問題の設定 (5 節) と同じキーの一部. 別の形は作らない. `format_version` が無ければ今のバージョン (3) として読み, 書いてあれば `load_problem` と同じ決まり (バージョン 1 とバージョン 2 は移し, 新しいバージョンはエラー). 名前 (`name`) が無ければファイルの名前 (拡張子を除く) を付ける. 作った時刻と直した時刻 (`created_at`, `updated_at`) は, YAML の日付の型で書いてあれば ISO 8601 の文字にし, 無いか文字でも日付でもなければ読んだ時刻を入れる. YAML のエイリアス (`*名前`) は断る (小さなファイルがとても大きな問題になるため)
- **データの場所**: 段が 1 つの問題では問題の直下の `data.source`, 段に分けた問題では段の中の `data.source` は, リポジトリの直下 (`ml-studio/` の 1 つ上) からの相対パスでも書ける. 読むときに絶対パスにする (他の段階はデータの場所を絶対パスで受け取るため. `~` は展開する). 読み方と列の名前は, 書いていなければ入らない (画面が `attach_data` で読み直す)
- **型**: 段に型 (`type`. 値は `PART_TYPES` の `value` か `manual`) を書けば, 画面で型を選んだときと同じ答え (`apply_type`) が入る. 同じ段に書いた答えは型の答えより優先する. 型の答えの場所の途中の親が辞書でない値 (`target: y` など) なら, その答えは入れずに元の値を残す (確認の「形」の `error` で知らせるため). 知らない型と, その段で選べない型 (後ろに段がある段のアップリフトモデリング) は答えを入れず, 読み込みは止めずに確認で知らせる
- **書き間違い**: 知らないキーと選択肢に無い値は, 読み込みを止めずに確認 (`check`) の `warning` で知らせる (9 節の「書き間違い」). 画面で答えた問題も同じ確認を通す
- **コピーが正**: 取り込んだ問題はコピーで, 元のファイルの場所は記録しない. 元のファイルを直しても, 取り込んだ問題は変わらない
- **一覧**: `list_repository_problems(root)` は, ファイルごとに読む関数に渡す名前 (`file`), 場所 (`path`. 絶対パス), ファイルに書いた名前 (`name`. 書いていなければ `None`), 読めない理由 (`error`. 読めれば `None`) を名前の順に返す. `ml-studio/` が無いか, リポジトリの外を指すリンクなら空の並び. 各ファイルは 1 回だけ読む. 読めない理由は `read_repository_problem` の `ValueError` の日本語の文 (読めないファイル, リポジトリの外を指すリンク, 大きすぎる (1 MB まで), UTF-8 でない, YAML の書き方の間違い (行と列だけを出し, ファイルの中身は出さない), エイリアス, 中身が項目の並びでない, `format_version` が 1 以上の整数でない, 新しいバージョン)

## 3. 用語

| 用語 | 意味 |
| --- | --- |
| 問題の設定 (problem) | 課題から, 決めること (行動), 機械学習の役割, 損得, 成功の基準までを決めたもの. `problem.yaml` |
| 役割 (part) | 課題から見た, 機械学習の最後の出力の役 (予測する, 作る, ランキング, クラスタリング, 効果を見積もる) と, それに続く答え. `ml.parts` の 1 つ |
| 段 (part) | 段に分けた問題での, 役割の並びの 1 つ. 前の段の出力を次の段の入力につなぐ. 下の「段に分けた問題」 |
| 段の型 (part type) | 5 の節の頭の問いとタスクの答えの, よくある組み合わせ (時系列予測, クラス分類など). 段ごとに 1 つ選ぶと答えがまとめて入る. 下の「段の型」 |
| 問い (question) | 問題の設定の 1 つの項目を埋めるための問い. 識別子は項目の場所 (`issue.pain` など) |
| 確認 (finding) | 答えの食い違いや足りなさ. 重大度は `error` (後続の段階に渡せない), `warning` (渡せるが見直したい), `info` (通知) |
| 受け渡し (handoff) | 後続の段階ごとの, 問題の設定から決まる値 |
| 雛形 (skeleton) | ML-Found のプロジェクトの形の, config と学習のスクリプトの雛形. 書き出したディレクトリを学習のプロジェクトと呼ぶ |
| 1 件あたりの出力の形 (item shape) | モデルの定義が 1 件に返す出力の形の種類 (`ITEM_SHAPES` の `vector`, `sequence`, `grid`, `set`). 14 の節の「1 件あたりの出力の形」. `vector` は (C) のベクトル 1 つを指し, ML-Inference の推論パッケージの出力の形 `vector` (埋め込みを返す推論パッケージ) とは別のもの. 推論パッケージの出力の形は `form` と呼んで分ける |

このライブラリが返す文 (エラー, 気付き, 確認の文, 問いの文, 書き出す README と学習のスクリプトが出す文, 書き出す config のコメント. config は学習・評価の段階の画面がコメントごと見せる) は, 画面にそのまま出るので, ML-Studio の画面と同じ語で呼ぶ (1 つのアプリとして使うと, 同じものが段階ごとに別の名前で出ると利用者が迷うため).

- 1 つの問題の設定 (`problem.yaml` 1 つ) を指すときは「問題」と呼ぶ (「この問題」「問題の答え」). 「問題の設定」は 1 つ目の段階の名前にだけ使う. 「課題」は利用者の現実の困りごと (1 の節の問い) にだけ使い, 問題や役割の型を指さない
- 雛形を書き出したディレクトリは「学習のプロジェクト」と呼び,「プロジェクト」と縮めない (学習・評価の段階の画面にだけ出る config のコメントは, その画面の中なので「プロジェクト」と縮めてよい)
- 他の段階はアプリの名前でなく段階の名前 (データの分析, モデルの作成・選定, 学習・評価, 推論) で呼び, 画面のボタンは今の名前で書く (データの分析の段階の「この問題から始める」など). ライブラリの名前 (ML-EDA, ML-Found など) は, 関数と一緒に書くときと, 入れるライブラリそのものを指すときだけ書く
- 学習のスクリプトや推論パッケージの表を作るときのエラーで, レシピに足す手順を勧めるときは, データの分析の画面 (ML-Fathom の `frontend/src/lib/stepNames.ts`) と同じ日本語の名前を「」で囲み, 「「ワンホットエンコード」の手順を足して」の形で書く. エラーを読んだ人は, その名前でデータの分析の画面の手順の一覧を探すため. `one_hot` のような手順の英字の名前は画面に出ない
- 操作は「確認する」か「確かめる」(文脈で自然な方. 名詞は「確認」), 「足す」「登録する」(追加と呼ばない), 「消す」(削除と呼ばない), 「エラー」と「失敗」(「誤り」と呼ばない. 処理が終わらなかった状態は失敗) と呼ぶ. 選んで入れる依存は ML-Found と学習・評価の段階と同じく「追加の依存」と呼ぶ (使わない「追加」は, 足す・登録するの意味のときだけ)
- 利用者が選ぶ入れ物は返す文では「フォルダ」と呼ぶ (入れたデータの場所, 書き出し先, 書き出す README の案内. 利用者の言葉をそろえるため). 文書とコードとコメントとログは「ディレクトリ」のまま
- 使わない語 (「利用者」, 名詞の「確かめ」「知らせ」など) を, 返す文と README に書かない. 問いと確認の文, エラーの文には関数の名前も書かない. 語の表の正は ML-Studio の `parts/screen-words.json` で, `tests/screen_words.json` はその写し. 写しを直さず, 語を足すときは ML-Studio の正を直してから写す. `tests/test_screen_words.py` が写しを読んで確認する. 見るのは日本語を含む文字列で, docstring とコメントは除く. 動詞の「確かめる」「知らせる」と, 「文字の誤り率」「窓口」「お知らせ」は普通の言い方なので通す. 雛形 (`*skeleton.py`) が書き出す README とスクリプトの文は, コードを読む人に向けた文なので関数の名前を見ない. 複数行の文字列とコードの例の中のコメント (`#` で始まる文字列) も, 関数の名前を見ない
- 語を決めるのは返す文だけで, `problem.yaml` のキー, 関数の名前, ファイルの形は替えない. 文書とコードでは, 問題の設定は `problem.yaml` の形の名前として使う (返す文では「問題」)

## 4. コードの構成

| ファイル | 内容 |
| --- | --- |
| `src/ml_quest/questions.py` | 問いの並び, タスクと指標の選択肢 (指標の向きと意味の文も持つ) |
| `src/ml_quest/problem.py` | 問題の設定の作成, 答え, 読み書き, 列の名前の読み込み, 問題の設定に合う指標の意味の文の引き方 |
| `src/ml_quest/parts.py` | 段に分けた問題の段の取り出しと戻し, 段を足す, 消す |
| `src/ml_quest/types.py` | 段の型の並び (`PART_TYPES`) と, 型を選ぶ関数, 外す関数, 選んでいる型を返す関数 |
| `src/ml_quest/check.py` | 確認 (書き間違えたキーと選択肢に無い値も) |
| `src/ml_quest/repository.py` | リポジトリの `ml-studio/` に置いた問題のファイルの一覧と読み込み, 手引きの問いの表 |
| `src/ml_quest/handoff.py` | 受け渡しの値と要約の文, モデルの作成・選定の雛形の名前, コピーした問題の設定の元の場所 |
| `src/ml_quest/requirements.py` | 必要な機能の名前 (ML-Found の登録簿の名前) と, 答えから必要な機能 |
| `src/ml_quest/skeleton.py` | ML-Found のプロジェクトの雛形と, 書き出したプロジェクトの記録 |
| `src/ml_quest/baseline_skeleton.py` | 列の予測の雛形で, 今のやり方と比べる部分と, 元のデータの行をデータセットの行とそろえる部分 (損得を列の名前で書いた問題の損の差の表も使う) |
| `src/ml_quest/items_skeleton.py` | ML-EDA のファイルの組のデータセット (バージョン 2 とバージョン 3. 画像と領域, 撮影と点群) で学習する雛形 |
| `src/ml_quest/generate_skeleton.py` | 画像の生成 (生成で画像) の, 拡散のモデルを学ぶ雛形 (データセットに目的の値があれば, それを条件にする) |
| `src/ml_quest/table_skeleton.py` | 表の生成 (生成で表. 合成のデータ) の, 条件の無い拡散のモデルを学ぶ雛形 |
| `src/ml_quest/table_width.py` | 表の生成の列のエンコードとエンコード後の列数 (学習の前に求める) |
| `src/ml_quest/rank_skeleton.py` | ランキング (利用者ごとに上位 K のアイテム) の, 反応の表で 2 タワーモデルを学ぶ雛形 |
| `src/ml_quest/group_skeleton.py` | クラスタリング (グループ分け) の, 表の行の埋め込みを対照学習で学び, k-means でグループに分けてグループの安定性とグループの要約を残す雛形 |
| `src/ml_quest/anomaly_skeleton.py` | 異常の検知 (「予測する」の役割で, 正解の種類が異常) の, 正常の行だけでオートエンコーダーを学ぶか距離に基づく異常スコアを数えて, 異常スコアの評価と成果物を残す雛形 |
| `src/ml_quest/uplift_skeleton.py` | 効果の見積もり (「効果を見積もる」の役割で, 方策でなく今ある記録から) の, 処置群と対照群の 2 つの予測 (T-learner) か, 処置の列を入力に足した 1 つの予測 (S-learner) を学び, 行ごとの効果と Qini の評価と成果物を残す雛形 |
| `src/ml_quest/price_skeleton.py` | 価格の最適化 (「効果を見積もる」の役割で, 今ある記録で値段を変えた) の, 値段を入力の最後の列に入れて販売数を学び, 商品ごとに候補の中で利益が最も大きい値段を選んで, 予測の誤差, 弾力性, 見込みの利益の比べの評価と成果物を残す雛形 |
| `src/ml_quest/demand_skeleton.py` | 需要の予測と発注 (「予測する」の役割で, 正解の種類が予測期間の需要) の, 予測期間の需要の分位点を学び, 水準 τ の分位点から在庫を引いて商品ごとの発注の数を決めて, 分位点の誤差と loss, 発注の損の比べの評価と成果物を残す雛形 |
| `src/ml_quest/policy_skeleton.py` | 強化学習 (「効果を見積もる」の役割で方策) を環境で学び, 安全上の制約と一緒に書き出す雛形 |
| `src/ml_quest/assembly.py` | 部品の組で組み立てる学習のプロジェクトの共通の骨 (学習のスクリプトの骨の流れと 2 つの入口, 部品が使ってよい骨の名前 `SKELETON_NAMES`, 部品を差して学習のスクリプトを作る `compose_script`, README, 書き出し `write_assembly`). 型 `assembly` の問題は `make_project` が `assembly_files` で書き出す. `write_assembly` は今の型の組を部品の組で書き出して比べるテストからだけ呼ぶ |
| `src/ml_quest/assembly_parts.py` | 部品の組に差す出力の部品 (クラス, 値, 文) と作り方の部品 (一から学ぶ, 既製の重みを元に学ぶ) の, 学習のスクリプトに書くコードと名乗り, 部品の決まった口の名前 (`OUTPUT_PORTS`, `METHOD_PORTS`) |
| `src/ml_quest/model_names.py` | 雛形の学習のスクリプトがモデルの定義に求める入力と出力の名前 (書き出しと雛形の約束が同じ値を使う) |
| `src/ml_quest/contract.py` | 雛形の約束 (モデルの定義の入力と出力の名前と最後の次元の大きさ) と, 定義との比較 |
| `src/ml_quest/examples.py` | テストと例のための問題の設定 (問題の例. 総菜を作る量, 解約の引き止め, 図形の写真の仕分け (自前の学習), 話した数字の聞き分け (既製の重みを元に学ぶ), クーポンを配る相手 (効果の見積もり), 問い合わせの振り分け (機械学習なし). どれも学習する作り方か, 機械学習を使わない出口. 全て確認で error を出さず, 機械学習を使うものは渡せる. 画像, 音声, 効果の問題の例は, データを入れて決まる列の名前 (画像と音声は ML-EDA の読み込みの列, 効果は `customer_id` など) を答えに持つ. 図形と数字の問題の例の意思決定は「しない」(結果をそのまま担当が見る). クーポンの問題の例の配る数の上限は 100 枚 (例の値). 図形の問題の例の雛形の型は `column` で, 入れたデータの読み方 (`image_folder`) で画像の分類の学習になる. 図形の問題の例は, データを入れる前から読み方 `image_folder` を持つ (`EXAMPLE_LOADERS`). 開いた直後から画像の問題として, ファイル一覧の列を問わないため. 数字の問題の例は, 1 桁ずつ区切った録音から話した数字 (0 から 9) を当てる 10 クラスの分類で, 作り方は一部の微調整 (`partial`). 同じく読み方 `audio_folder` を持つので, 勧める同梱の例は `pretrained_audio_classifier` になり, レシピの下書きに `openai/whisper-tiny` の特徴の抽出が入る. 既製の重みを元に学ぶ問題の例を置くのは, 既製の重みを元に学ぶ流れを, 答えの埋まった見本で最後まで確かめられるようにするため. 図形と効果の 2 つの問題の例は, 小さな合成のデータ (28 x 28 の図形の画像と, 600 行の介入の記録) を入れて書き出した雛形を学習まで通すことを, 自動のテストで確かめる (CI の `train` のジョブ). 問題の例の名前は変わることがあるので, 問題の例を使うテストや画面の E2E テストは名前を写さず, `find_example(method, role="predict", task=None, answers=None)` で作り方, 役割, タスクの答えから名前を選ぶ (最初に合うものを返し, 無ければ `LookupError`. 機械学習を使わない問題の例は `find_example(None, None)`. 同じ答えの問題の例は, 問いの識別子と値の組 `answers` で絞る. 解約の引き止めと図形の写真の仕分けは `consumer` が `rule` か `human` かで分かれる)) |
| `src/ml_quest/data.py` | 手元のデータの読み込みとコピー, 答えの候補と確認, 今のやり方の損 (ML-EDA) |
| `src/ml_quest/verdict.py` | 結果の良し悪しの判定 (比べる相手の表の行から, 赤, 黄, 緑, 灰と文を返す. ファイルは読まない) |
| `src/ml_quest/verdict_files.py` | 実験のディレクトリの評価のファイル (`evaluations/trivial_<分割>.json`) を, リンクを辿らず大きさの上限を守って読み, 判定に渡す (`read_verdict`) |
| `src/ml_quest/terms.py` | 行動の言い方から助詞を除いた動詞の部分 (`verb_of`) と, それを否定にした行動しない言い方 (`negate`) |
| `src/ml_quest/apply.py` | 意思決定の当てはめ方 (行動するかを決める境目と, 推論の結論の型. ファイルは読まない) |
| `src/ml_quest/sensitivity.py` | 損得と制約の値を幅の中で変えたときの結論の変わり方 |
| `src/ml_quest/bridge.py` | データの分析の段階とつなぐ部品 (レシピの雛形と反映, グループの選び方の反映) |

## 5. 問題の設定の形 (バージョン 3)

```yaml
format_version: 3
name: 総菜を作る量                 # 問題の名前
created_at: "2026-11-17T21:30:00+09:00"
updated_at: "2026-11-17T21:45:00+09:00"

issue:                            # 1. 課題
  owner: 店長                     #    誰の課題か
  pain: 総菜の廃棄が多く, 夕方には品切れも出る
  current: 前の週の同じ曜日と同じ数を作る   # 今のやり方
  kpi:                            # 2. 解けたと言える指標
    name: 廃棄と欠品の損
    unit: 円 / 月
    current: 1200000              #    今の値 (分かれば)
    target: 960000                #    目指す値
    better: lower                 #    lower (小さいほど良い) か higher
  guard:                          #    ガードレール指標 (任意. 引き換えに悪くしてはいけない数字. クラスタリングでは問わない)
    name: 品切れした品と日の割合     #    単位は空 (割合の量の値と線は 0 から 1 で, % と書くと 0.05 が 0.05 % に見える)
    better: lower                 #    向き (名前を書いたら必須)
    line: 0.05                    #    守る線 (これを割ったら失敗. 名前を書いたら必須. 割合の量を数えるなら 0 から 1)
    measure: 閉店の 2 時間前に棚が空の品と日を数える
    counted: shortage_rate        #    バックテストで数える量 (任意. 7 で問う. none は指さない)

decomposition:                    # 3. 課題の分解 (要因と打ち手)
  - cause: 作る量が勘で決まる
    lever: 作る量を売れる数の予測から決める
    ml: true                      #    機械学習で手伝う手か
  - cause: 夕方の値引きが遅い
    lever: 値引きの時刻を決めておく
    ml: false

ml:                               # 5. 機械学習の役割
  use: true                       #    false なら機械学習を使わない (reason に理由と代わりの手)
  constraints: []                 # 7. 機械学習の仕組みが守る制約 (任意. 文の並び)
  parts:                          #    役割の並び (段に分けるなら 2 つ以上. 下の「段に分けた問題」)
    - role: predict               #    役割 (下の表)
      unit: row                   #    1 件の単位
      output: value               #    出力の形
      target:                     #    正解
        source: column            #      正解の出どころ
        process: null             #      今の処理の出力なら, その処理 (name, settings)
        kind: column              #      正解の種類 (予測と生成で問う)
        column: sales             #      目的変数 (正解の種類が column のとき)
        extra: []                 #      まとめて予測する他の列 (任意. 回帰と時系列の予測. 列の名前の並び)
        frame: null               #      座標系 (座標を当てる課題で問う. pixel, normalized, robot, pointcloud)
      method: scratch             #    作り方
      what: 翌日の品ごとの売れる数   #    何を出すか (文)
      task: forecasting           #    列の正解の種類 (classification, regression, forecasting)
      positive: null              #    2 クラスの分類で当たりのクラス
      group_column: null          #    同じ相手の行をまとめる列 (任意. 分割をまたがせない)
      split_time_column: null     #    分類と回帰を時刻の順で分けて確かめるときの時刻の列 (任意)
      time_column: date           #    時刻の列 (forecasting では必須)
      series_by: [store, item]    #    系列を分ける列
      available_lag: 2            #    決める時点で目的の値は何期前の分まで分かるか (forecasting で必須)
      horizon: 1                  #    何期先を予測するか (forecasting で必須)
      horizon_mode: point         #    何期先の当て方 (任意. point は horizon 期先だけ, range は 1 から horizon 期先の全て. 空は point)
      baseline: 前の週の同じ曜日と同じ数   # 機械学習を使わない比べる相手
      consumer: rule              #    出力の使い道 (任意. human, rule, system, model, deliver)
      downstream: null            #    後段が求める形と精度 (system と model のとき)
      evaluation:                 # 8. 最良のモデルを選ぶ指標
        metric: mae               #    役割と正解の種類ごとの候補か other
        name: null                #    other のときの名前 (書き出す README と config に残す)
        better: null              #    other のときの向き (lower か higher)
        current: null             #    今のやり方でのこの指標の値 (入力の種類が決まる列の予測と, 画像の領域と点群の正解. 分かれば)

data:                             # 5. 手元のデータ (任意. ML-EDA の読み方)
  source: /data/sozai.csv         #    データの場所 (絶対パス. コピーしたならコピーの場所で, origin に元の場所)
  loader: csv                     #    ML-EDA の読み込みの種類と設定 (Data.source と同じ)
  options: {time_column: date}
  text_columns: null              #    文の列 (データを入れたときに ML-EDA の型の推定で記録. 下の「入力の種類」)

information:                      # 6. 予測の時点で使える情報 (columns は 5 で問う)
  columns: [date, store, item, sales, temperature_forecast, promo, customers]
  known: [store, item, temperature_forecast, promo]   # 予測の時点で分かる列
  unknown: [customers]            #    分からない列 (学習に使わない)
  forbidden: []                   #    分かっていても使ってはいけない列 (ID, 個人の情報など)

action:                           # 4. 決めること (機械学習を使うかに関わらず問う)
  who: 店長
  when: 前の日の 17 時
  what: 品ごとの作る量
  decision:                       # 7. 損得と制約 (ML-Inference の decision の形)
    type: quantity
    under_cost: 200
    over_cost: 150
  basis: 欠品は粗利 200 円, 廃棄は原価 150 円   # 損得の値の根拠
  terms:                          # 結論の文に使う言葉 (任意. 7 で問う. 下の「結論の文に使う言葉」)
    action: を発注する
    unit: 品
    loss_unit: 円                 # 損得の値の単位

verification:                     # 9. 成功の基準
  success: 廃棄と欠品の損が今のやり方より 2 割少ない

project:                          # 書き出した学習のプロジェクト (任意. record_project が書く)
  path: /work/sozai_project       #    プロジェクトのディレクトリ (絶対パス)
  dataset: /work/sozai_project/outputs/dataset      # train.py がデータセットを読む場所 (config の data.dataset)
  model_spec: /work/sozai_project/models/model.yaml # train.py がモデルの定義を読む場所 (config の model.spec. 無ければ null)

origin: /work/problems/sozai/problem.yaml # 元の問題の設定 (コピーだけが持つ. make_project が書く. 絶対パス)
```

- 上から順に決める. 各項目は次の項目の根拠になる (課題が無ければ指標は決まらず, 指標が無ければ機械学習の役割の良し悪しは決まらない)
- 番号は問いの順 (4 の決めることと 7 の損得は `action` に一緒に置く. 損得は行動の結果の値なので. そのためファイルでは `action` が後ろにある). ただし使えるデータの列 (`information.columns`) は, 目的変数を選ぶ前に必要なので 5 で問う
- 何を決めるか (4) は, 機械学習に何を出させるか (5) より先に問う. 予測は決めるために使うもので, 予測を先に問うと「予測できそうなものを予測する」逆向きの考え方を誘うため. 機械学習を使わない場合も問う (決めることは課題を解くために必要. 4 の 3 つの問いが空なら, 機械学習を使わない問題の設定でも足りない答えのエラー)
- `ml.use` が `false` なら, 1 から 4 と, 使うかとその理由の他は不要 (機械学習を使わない出口. 代わりの手をどう確かめるかは, このライブラリの対象外). 理由 (`ml.reason`) は使わないと答えたときだけ問う. 要約の文が「機械学習は使わない: <理由>」と結論に書くため. 使うと答えたときの理由はどこにも読まれないので問わない
- 10 の節は方策のときの問い (`ml.parts.<番号>.policy.approver`) だけを持つ. 節の番号は 1 から 10 のまま変えない (他のリポジトリの文書とチュートリアルが番号で節を指すため). 方策でない問題では 10 の節の問いは出ない
- 系列を分ける列と時刻の列も, 予測の時点で分かって学習に使うなら `known` に入れる (店や品のワンホットなど)
- 決める時点で分かる目的の値 (`available_lag`) は, 予測の時点で使える列と同じく漏れを防ぐための答え. 前の日の 17 時に翌日を決めるなら, 前の日の値はまだ確定しないので 2. 学習に 1 期前の値を使うと, 学習とバックテストでは当たり, 使うときは外れる (1 期前からと 2 期前からで学んだモデルの, バックテストの今のやり方との差を比べると確かめられる)
- `action.decision` は ML-Inference の意思決定の形 (`type` は `quantity`, `select`, `triage`, `none`, `treat`, `price`, `order`) と同じ. ただし `move` (位置を決めて動かす) は ML-Inference にまだ無い型で, 推論の受け渡しには渡さない (10 節). `treat` (効果の上位から配る) は効果の見積もり (下の「効果の見積もりの列と配る数」) だけの型で, `price` (利益が最も大きい値段を選ぶ) は価格の最適化 (下の「価格の最適化の列と値段の候補」) だけの型で, `order` (損の比で発注の数を決める) は需要の予測と発注 (下の「需要の予測と発注の列と水準」) だけの型で, 列の予測の型 (`quantity`, `select`, `triage`, `move`, `none`) は列の予測だけ (問いの選択肢は `DECISION_TYPES` の `fits` で役割に合うものだけ). `move` は, 座標の列を回帰で当て, 予測した座標へアームなどを動かす型で, 回帰のタスクだけに合う (`DECISION_TASKS`). 座標の列が複数 (`target.extra` で x, y など) でも選べる (下の「複数の正解」). 項目は成功とみなすずれの上限 (`tolerance`. 座標と同じ単位. つかむ位置と置く位置のどちらでも同じ) と失敗したときの損 (`failure_cost`). 推論の受け渡しには `move` の意思決定そのものを渡さないので, 失敗したときの損は推論の段階に渡らない. 推論パッケージは `none` と答えたときと同じ形になり, 成功とみなすずれの上限は最良を選ぶ指標が許容範囲に入った割合のときだけ学習で使う. 確認は, 型が `move` のとき `action.decision` に `warning` を 1 つ出し, このことを答えたその場で伝える (文は「失敗したときの損は、今は推論パッケージと結論の画面で使いません。推論パッケージは「意思決定しない」と答えたときと同じ形になります。成功とみなすずれの上限は、最良を選ぶ指標に「許容範囲に入った割合」を選んだときだけ学習で使います。」). 必須で答えた値が黙って捨てられないようにするため. 許容範囲に入った割合 (`within_tolerance`) と平均位置誤差 (`position_error`) は, 次の 2 つの組で選べる. 1 つは役割が「予測する」で正解の種類が座標の組, もう 1 つは表の列の回帰で型が `move` の組. `move` の組では回帰の雛形が記録し, 許容範囲の上限は `tolerance` から取る (5 節の「最良を選ぶ指標」). 将来は正解の種類の座標 (`position`) にも使う型だが, 座標の雛形が無いうちは, 座標では意思決定を問わない. `none` は予測を見て人が決める場合 (意思決定の材料を作らない). 対象を選ぶ型は, 効果の渡し方 (`effect_kind`: `share` 防げる割合 (既定) か `uplift` 行動したとき − しないときの当たりの確率) と, `uplift` の向き (`effect_goal`: 当たりを減らしたいなら `reduce`, 増やしたいなら `raise`) も書ける. 効果のモデル (介入の記録から学ぶ) の見積もりを, 確率を二重に掛けずに渡すため
- `action.decision` の数の項目は, `answer` が書くときに範囲を確かめ, 外ならエラーにする (読むときは確かめず, 既に保存された値はそのまま読む). 列の名前で書いた項目は見ない. 範囲は 0 を含めて緩く決め, 0 や 1 の端を使えるかは問題の設定の確認 (`check`) が決める. 損得の額と費用 (`under_cost`, `over_cost`, `value`, `cost`, `budget_cost`, `miss_cost`, `false_alarm_cost`, `shortage_cost`, `holding_cost`), 今ある量 (`stock`), 量の刻み (`step`), 値段を変える幅の上限 (`max_change`), 発注の数の上限 (`max_order`), 待ち時間の上限 (`max_latency_ms`), 成功とみなすずれの上限 (`tolerance`), 失敗したときの損 (`failure_cost`) は 0 以上. 件数 (`budget`, `capacity`) は 0 以上の整数, 返す件数 (`k`) は 1 以上の整数. 効果 (`effect`) は防げる割合なら 0 から 1, 確率の差 (`effect_kind: uplift`) なら -1 から 1. 値段の候補 (`candidates`) は全て -1 より大きい. ML-Provide の決め方を試す画面のスライダーの範囲 (件数は 0 以上, 効果は割合が 0 から 1 で確率の差が -1 から 1, 損得は 0 以上) は, この範囲の中に収まる
- `answer` は `action.decision` の答えを丸ごと受け取るので, 保存済みの別の項目に範囲の外の値が残っていると, 他の項目を直したときも断る. エラーの文に日本語の項目名と英名 (「行動の効果 (effect)」など) が出るので, 利用者がその項目を直す
- 書き出したプロジェクトの記録 (`project`) は, 後続の段階の画面がデータセットとモデルの定義の保存場所をコピーせずに使うためのもの. 答えではないので問いと確認には出ない. 無い場合と, 絶対パスの文字でない値は「記録が無い」として扱う. この項目を知らない読む側は無視するだけで, 他の答えの意味は変わらないので, バージョン 2 に含む
- 元の問題の設定の場所 (`origin`) は, 雛形のプロジェクトと学習の実験にコピーした問題の設定が, 元のファイル (ML-Pathfinder の保存場所の `problem.yaml` など) を指すためのもの. 推論の段階はコピーの代わりに元を読み, コピーした後に直した損得を使う (コピーは書き出した時点の値のまま). `problem_origin(problem)` で読む. 無い場合と, 絶対パスの文字でない値は「元の場所が無い」(`None`) として扱う. ファイルがあるかは見ない (読む側が確かめ, 無ければコピーを使う). 答えではないので問いと確認には出ない. コピーを元の問題の設定として取り込む側 (ML-Pathfinder の保存場所への取り込みなど) は `origin` を外す (外さないと, 取り込んだものが別の元を指すコピーに見え, そこから書き出したコピーが取り込み元の古い問題の設定をたどるため). `make_project` に渡す元の場所は, YAML のファイルの名前でなければディレクトリとして中の `problem.yaml` を指す. この項目を知らない読む側は無視するだけなので, バージョン 2 に含む
- 知らない項目は残す (読む側は無視する. 書き間違いかもしれないので, 確認は `warning` で知らせる. 9 節の「書き間違い」). バージョンを上げるのは, 項目を消すか, 名前, 意味, 値の型を変える場合. ただし, どこにも読まれない答えの問いを無くすときは上げずに, 読むときに捨てる (5 節の「問いを無くした答え」)

### 役割と, 型に依らない 5 つの問い

1 つのファイルに課題は 1 つ. 機械学習の役割は並び (`ml.parts`) で持つ. 2 つ以上は段に分けた問題 (下の「段に分けた問題」). ガードレール指標と成功の基準は課題に 1 つなので役割の外に置く. 問いの識別子は項目の場所なので, 役割の問いは `ml.parts.0.role` のように並びの番号がある (`get_value` と `answer` は並びの番号をたどる).

5 の節の頭で, 型に依らない 5 つの問いを問う. 型ごとに続く問いは `when` で分ける.

| 問い | 場所 | 値 |
| --- | --- | --- |
| 役割 | `role` | `predict` 予測する (正解が 1 つに決まるものを当てる. 構造のある出力と異常も), `generate` 生成する (正解が 1 つに決まらない中身), `rank` ランキング (候補から要求に合うものを順に), `group` クラスタリング (正解の無いデータをまとまりに), `effect` 効果を見積もる (行動したときとしないときの差), `act` 観測から動作を決める (画像, 指示の文, センサーの値から次の動作を決める方策. 模倣学習, 強化学習) |
| 1 件の単位 | `unit` | `row` 行, `bundle` まとまり (撮影, 文書と添付), `pair` 対 (入力と正解のファイル), `query` 要求と候補の組, `collection` 集まり (文書の束), `window` まとめる期間 |
| 出力の形 | `output` | `class` クラス, `value` 値, `distribution` 分布 (分位点, 区間), `region` 領域 (画素ごとか点ごとのクラス), `boxes` バウンディングボックス (物体検出), `position` 座標 (キーポイント, つかむ位置や置く位置), `shape` 3D の形, `text` 文, `structured` 構造化された生成物 (IFC, コード, JSON), `image` 画像, `table` 表, `ranking` 順位, `cluster` グループ, `effect` 行動ごとの差, `action` 行動 (次の動作か, 先の数ステップ分の動作の列. 観測から動作を決める役割) (役割と入れたデータの種類に合うものだけを選択肢に出す. 下の「入れたデータの種類で絞る」) |
| 正解の出どころ | `target.source` | `column` データの列, `files` 対のファイル, `self` 自分自身 (隠して当てる, 元に戻す), `none` 無い, `few` 少し (確認の組だけ), `process` 今の処理の出力, `objective` 目的の式, `feedback` 行動の結果, `intervention` 介入の記録, `human` 人の判断と好み, `instruction` 指示と例 |
| 作り方 | `method` | `head` 既製の特徴の上に頭だけ学習, `partial` 一部を微調整, `finetune` 全体を微調整, `scratch` 一から学習 (どれも学習する. 既製のモデルを使うなら, 重みを元に学ぶ `head`, `partial`, `finetune` を選ぶ) |

- 1 件が何かは「1 件の単位」で選ぶだけにし, 文では問わない (同じことを 2 回聞かれたように感じ, どちらに何を書けばよいか迷うため. 後の段階も文を読まない). 「1 件の単位」の説明には, 学習と推論で 1 回に扱うデータの形を選ぶことと例を書く

- 正解の出どころが今の処理の出力 (`process`) なら, その処理の名前 (`target.process.name`. 必須) と設定 (`target.process.settings`. 任意の文) を問う. 何で作ったかは問わないが, 評価と結論で「その処理を超えられない」ことを示せるように残す
- 正解の種類 (`target.kind`) は予測, 生成, 観測から動作を決める役割で問う: 予測するは `column` 表の列 (クラスか値. 正解が表にまだ無く, 時刻をずらして作る先の値も. 時系列の予測の `horizon` からデータの分析の段階で作る), `mask` 画像の領域, `boxes` バウンディングボックス (物体検出), `point_labels` 点ごとのクラス (点群のセグメンテーション), `point_cloud` 点群, `position` 座標 (キーポイント, つかむ位置や置く位置), `text` 文, `structured` 構造化された生成物 (IFC, コード, JSON のように決まった構造を持つファイル), `anomaly` 異常か正常か (正常の行が多い表で, 正解は無いか少しだけ. 下の「異常の検知の列と異常スコア」), `demand` 予測期間の需要 (商品ごとの日ごとの販売数の記録から, 予測期間の売れる数の合計を分位点で. 下の「需要の予測と発注の列と水準」). 作るは `text`, `structured`, `image`, `table` 表 (合成のデータ), `point_cloud`. 観測から動作を決める役割は `action` 行動 (時刻ごとの動作の列. 模倣学習ではデモンストレーションの動作)
- 出力の形と正解の種類の名前のうち `boxes`, `position`, `structured`, `action` は, ML-Inference の出力の形 (`FORM_NAMES`) と同じ値で同じ名前にする. `boxes` の名前は ML-EDA の項目の種類とも同じ. 点ごとのクラス (`point_labels`) に当たる項目の種類は ML-EDA にまだ無い
- **入れたデータの種類で絞る**: 出力の形と正解の種類の選択肢は, 入れたデータの種類に合うものだけを出す (`inputs`. `choice_fits` が役割と合わせて見る). 種類は, 1 件の中身で学ぶ種類 (`content_kind_of` の画像, 文, 音声, 点群) を先に, 無ければ読み込みの名前から決める (`csv`, `json`, `parquet`, `excel` は表, `capture` は多視点の撮影. `input_kind_of`). データを入れていないときと, 種類の決まらない読み込み (`npy`, 書き出したデータセット) では絞らない. 絞るのは, 画像, 点群, 撮影のどれかでないと当てられない物だけにする. 出力の形の `region` は画像, 点群, 撮影, `boxes` は画像と撮影で出す. 正解の種類の `mask` と `boxes` は画像と撮影, `point_labels` は点群だけで出す. 座標, 構造化された生成物, 文などは表や文からも当てる課題があるので絞らない (絞りすぎて今通る課題が選べなくならないように). 答えた後に合わないデータを入れた場合は, 確認がその問いに `error` を出し, 合うデータの種類を書く
- **座標系** (`target.frame`. 必須)
    - 問う条件 (`POSITION_TARGET`): 役割が `predict` で正解の種類が `position` (座標) のときと, 表の列で出力の形が `position` のときと, 表の列の回帰で行動の型が `move` (位置を決めて動かす) のとき. 問いは「座標はどの座標系で書かれていますか」
    - 選択肢 (`COORDINATE_FRAMES`. 名前は `names.py` の `COORDINATE_FRAME_NAMES`): `pixel` (画像の画素の座標. 左上が原点. 右と下が正), `normalized` (画像の幅と高さで割った 0 から 1 の座標. 正規化座標. 左上が原点. 右と下が正), `robot` (ロボットの座標. ロボットの基準の位置が原点. 単位はデータのまま), `pointcloud` (入力の点群の座標. 点群と同じ原点と単位)
    - 絞り方: 出力の形と同じく, 入れたデータの種類で絞る (`inputs`). 絞るのは, 中身のデータを直に入れて重ねる先が決まるときだけ. 画像のデータでは `pointcloud` を, 点群のデータでは `pixel` と `normalized` を出さない. 表のデータは画素や点群の座標を列に持ちうる (画像から座標を表の列で当てる回り道, 点群を 1 点 1 行にした回り道) ので, 4 つ全てを出す. 多視点の撮影は画像と, 深度から戻した点群の両方を持つので, 4 つ全てを出す. `robot` はどのデータでも出す
    - 理由: 予測を入力に重ねて見る画面が, 点を画像や点群の上に描けるか, 0 から 1 を画素に直すかを推し量らずに読むため. 平均位置誤差と許容範囲 (`tolerance`) の単位もこの座標系に従う. 正解の種類の選択肢に混ぜず別の問いにしたのは, `move` の回り道 (正解の種類は表の列) でも同じ場所から読めるようにするため. 行動の型の欄にしなかったのは, 動かさない座標の課題 (キーポイント) でも要るため
    - 雛形はこの答えを使わないので, 答えていないときと合わない答えの `error` は「それでも書き出す」の対象
- **雛形の無い役割, 正解の種類, 出力の形**: 役割の `act`, 正解の種類と出力の形の `boxes`, `point_labels`, `position` (正解の種類だけ. 出力の形の `position` は列の予測で書き出せる), `structured`, `action` は選択肢に出すが, 学習のプロジェクトの雛形はまだ無い. 書き出すときは `project_error` が, 理由と今できる回り道を「正解の種類が「…」の雛形はまだありません。」の形で始まる文で返す (役割, 正解の種類, 出力の形の順に見て, 最初に当たった物の文). 回り道の文には変える答えを全て書き, 文のとおりに答えを変えれば書き出せるようにする (テストで確認する). 回り道は次のとおり
    - バウンディングボックス: 箱の中を塗った領域を正解にし, 正解の種類を画像の領域, 出力の形を領域にする
    - 点ごとのクラス: 1 点 1 行の表にし, 正解の種類を表の列, 出力の形をクラスにする
    - 座標: 入力の特徴の列と座標の列を持つ表にし, 正解の種類を表の列, 出力の形を値にする
    - 構造化された生成物: 生成物から決まる値 (IFC の階数など) を列に持つ表を作り, 役割は予測する, 正解の種類は表の列にする. 出力の形は, 列がカテゴリならクラス, 数なら値にする
    - 観測から動作を決める役割
        - 模倣学習のデモンストレーションがあるなら: 1 回の動作を 1 行にした表 (観測の列と, つかむ位置や置く位置の座標の列) にし, 役割は「予測する」, 正解の種類は「表の列」, 出力の形は「値」にする (決めた座標へは今のロボットの制御で動かす)
        - 環境を Python で書いて強化学習で学ぶ方策なら: 役割は「効果を見積もる」, 出力の形は「行動ごとの差」, 最良を選ぶ指標は「報酬」にする. 「機械学習が続けて自分で行動を選びますか」には「はい」, 「行動の結果のデータはどう集めますか」には「シミュレータで試して集める」と答える. 続くシミュレータと安全上の制約の問いにも答える
- 正解の種類が表の列で出力の形が領域のときは, 確認の `error` に回り道を添える (クラスにする). 出力の形が座標のときは, 座標の列 (x, y など) を回帰で当てる列の予測の雛形を書き出し, 推論パッケージの出力の形を `position` にする. タスクが回帰でなければ `error` (推論パッケージの座標の形は回帰のデータセットだけに作れるため). 座標系は上の「座標系」の問いで問う
- 続く問い: 「予測する」の役割で正解の種類が表の列のとき (以下「列の予測」) だけ, バージョン 1 の問い (タスク, 目的変数, 当たりのクラス, 時刻の列など), 使える列 (`information`), 意思決定の損得と今のやり方と根拠 (`action.decision`, `action.current`, `action.basis`) を問う. ランキング, クラスタリング, 効果を見積もる役割の中の問いは, 5 つの問いと何を出すか, 比べる相手, 使い道, 最良を選ぶ指標だけ (ランキングは, 加えて使える列と反応の表の列と並べる件数も問う. 下の「ランキングの反応の表と件数」. クラスタリングは, 加えて使える列とグループを作る列, グループの数, グループの安定性の数え方も問う. 下の「グループを作る列とグループの数」. 効果を見積もるは, 加えて方策かどうか, 行動の結果の集め方, 方策の安全上の制約も問う. 下の「強化学習と安全上の制約」. 方策でなく今ある記録から集める (以下「効果の見積もり」) は, 加えて使える列, 処置の列, 結果の列と種類, 行の id の列, 見積もりに使う列, 配る判断, 評価の上位の割合も問う. 下の「効果の見積もりの列と配る数」. 今ある記録から集め, 記録で変えたものが値段 (以下「価格の最適化」) は, 加えて使える列, 値段の列, 販売数の列, 原価の列, 商品の id の列, 行の id の列, 予測に使う列, 値段の判断を問う. 下の「価格の最適化の列と値段の候補」. 「予測する」の役割で正解の種類が異常 (以下「異常の検知」) は, 列の予測の問いの代わりに, 使える列, 異常の正解の列, 行の id の列, 異常スコアに使う列, 異常スコアの決め方, 回せる件数の上限 (人が 1 回に確認する件数) を問う. 下の「異常の検知の列と異常スコア」. 「予測する」の役割で正解の種類が予測期間の需要 (以下「需要の予測と発注」) は, 列の予測の問いの代わりに, 使える列, 商品の id の列, 日付の列, 日ごとの販売数の列, 在庫の数の列, 行の id の列, 商品の特徴の列, 予測期間の日数, 学ぶ分位点の水準, 発注の判断を問う. 下の「需要の予測と発注の列と水準」. 型ごとの通り道は ML-Studio の TODO.md). 役割に依らない問い (手元のデータ, 制約, 9 の節) は全ての役割で問う. 10 の節は方策のときだけ問う
- ガードレール指標 (`issue.guard`) は, 機械学習を使ってクラスタリングの役割のときは問わない (グループは人が解釈して使い, 使われたかは運用の後に見るので, 引き換えに悪くなる数字を課題の場で決めないため). 役割を答える前と, 機械学習を使わないときは問う. クラスタリングでは, ガードレール指標の問いの答えがあっても, 確認, 受け渡し, 要約で使わない
- タスク (`task`) は列の正解の種類 (分類, 回帰, 時系列の予測) に限る. 型は役割 (`role`) と正解の種類 (`target.kind`) で表す
- **選べない作り方**: 学習しない作り方 (`rule` 規則, `pretrained` 既製のモデルをそのまま) は選択肢に無く, `answer` は断る. 古い問題の設定にこの答えが残っていても, 読み込み (`load_problem`) で落とさず, 別の作り方に読み替えず, 答えはそのまま残す. 確認は作り方の問いに 1 件の `error` を出し, 作り方を選び直すよう伝える (規則なら, 規則で足りると分かっているときは「機械学習を使いますか」を「使わない」にし, 規則と学習を比べたいときは規則を比べる相手 (`baseline`) に書くこと. 既製のモデルをそのままなら, 列の予測では重みを元に学ぶ作り方を選び, 既製のモデルはモデルの作成・選定の段階で選ぶこと. 他の型では今書き出せる一から学習を選ぶこと. どちらも既製のモデルの答え (`ready`) は使わないこと. 案内のとおりに選んで, 書き出せない作り方として断られないようにするため). 作り方の名前は名前の表から引く. この `error` は確認の一覧の先頭に置く. 古い答えでは, 学習しない作り方では問わなかった問い (使えるデータの列など) が空のまま残るので, 書き出しと受け渡しの文 (確認の `error` の初めの 3 件) に必ず入れるため. 形の確認 (知らない値) には入れないので, 他の確認は続ける. 雛形の型の判定は役割から決まる型を返すが, 書き出しと受け渡しは同じ文で止める (11 節). 選択肢から外すことと名前の表から消すことは分ける. 名前の表 (`METHOD_NAMES`) は, 古い答えのために選べない作り方の名前も持つ (確認の文や後ろの段階の案内が, 古い答えを「既製のモデルをそのまま」などの名前で書くため). 選べない作り方の値の組は `names.py` の `RETIRED_METHODS` (パッケージからも読める. 後ろのアプリが, 知らない値と選べなくなった作り方を分けて扱うため) で, 問いの選択肢 (`METHODS`) は名前の表からこの組を除いたもの. 古い問題の設定に残った既製のモデルの答え (`ready` の `library`, `model`, `weights`, `sha256`) は問いが無く, 確認も受け渡しも読まない

### 段に分けた問題

1 回の予測では決まらない課題は, 段に分けて解く. 例えば「3 日後に折り畳み傘を持っていくか」は, 1 段目でその日までの気象の記録から 3 日後の状態 (降水量, 気温, 湿度) を予測し, 2 段目でその状態から傘が要るかを決める. 最終の答えは 2 段目の出力から決める. 1 つの問題の中で段を並べ, 前の段の出力を次の段の入力につなぐ.

- 段は役割の並び (`ml.parts`) の 1 つ. 並びの順が段の順で, 前の段の出力だけを後ろの段の入力に使える
- 課題, 指標, 分解, 決めること (1 から 4 の節) と, 機械学習を使うか (`ml.use`, `ml.reason`), 制約 (`ml.constraints`), GPU (`ml.gpu`), 成功の基準 (9 の節) は課題に 1 つのまま. 段に分けるのは 5 の節から後の役割の答えだけ
- 学習は段ごとに今と同じ. 段ごとに今と同じ学習のプロジェクトを 1 つ書き出し, 1 つの段の中の作り方は変えない
- 段をつないで最終の答えを出すのは推論の段階 (ML-Provide). 段の順に推論パッケージを呼び, 前の段の出力を次の段の入力に入れ, 最後の段の出力から最終の答えを出す. 推論パッケージの形は変えない

```yaml
format_version: 3
action:
  who: 自分
  when: 3 日前の夜
  what: 折り畳み傘を持っていくか
  part: umbrella                  # 最終の答えを決める段の名前 (段が 2 つ以上なら必須. 最後の段)
  decision: {type: select, ...}   # 最終の答えの損得と制約 (最後の段の出力から決める)
ml:
  use: true
  parts:
    - id: weather                 # 段の名前 (段が 2 つ以上なら必須. 問題の中で重ならない)
      role: predict
      task: forecasting
      target: {source: column, kind: column, column: 降水量, extra: [平均気温, 平均湿度]}
      horizon: 3
      current: {type: lag, periods: 3}               # 段の比べる相手 (最後でない段だけ. 任意. action.current と同じ形)
      data: {source: /data/tokyo.csv, loader: csv}   # 段の手元のデータ (段が 2 つ以上のとき)
      information: {columns: [...], known: [...]}    # 段の使える列 (段が 2 つ以上のとき)
      project: {path: /work/weather}                 # 段の書き出した学習のプロジェクト (段が 2 つ以上のとき)
    - id: umbrella
      from:                       # 前の段の出力から入れる列 (2 段目から. 1 つ以上)
        - part: weather           #   前の段の名前
          output: 降水量           #   前の段の出力の列
          column: 降水量           #   この段の入力の列 (この段の使える列にある列. part_problem がこの段の known に足す)
        - {part: weather, output: 平均気温, column: 平均気温}
      role: predict
      task: classification
      target: {source: column, kind: column, column: 傘}
      ...
```

**形**

- 段が 1 つの問題は, バージョン 2 と同じ場所に書く (段の名前 `id` は任意. 手元のデータ `data`, 使える列 `information`, 学習のプロジェクトの記録 `project` は上に置く). 問い, 確認, 受け渡し, 要約, 雛形の値も今までと同じ
- 段が 2 つ以上の問題では, 手元のデータ, 使える列, 学習のプロジェクトの記録を段の中 (`ml.parts.<番号>.data` など) に置く. 段ごとにデータと使える列が違うため (傘の 2 段目は, 予測の時点では分からない降水量を, 前の段から受け取るので使える列にする). 上に置いたままなら形の `error`
- 段の名前は, 前後の空白を除いた空でない文字で, 問題の中で重ならない (日本語でよい). 段を足す関数が名前の無い段に「1 段目」などの名前を付ける
- つなぎ (`from`) は, 前の段の名前 `part`, 前の段の出力の列 `output`, この段の入力の列 `column` の組の並び. 前の段の出力の列は, その段の目的変数とまとめて予測する列 (`target.column` と `target.extra`). 何期先の当て方が `range` の段は出力の列が期ごとに分かれるので, つなぎに使えない
- 最終の答え (`action.decision`) は最後の段の出力から決める. 決める段の名前を `action.part` に書く. 最後の段でない段の意思決定は「意思決定しない」(`none`) として扱う (前の段の出力は次の段が使い, 人や決まりが直接使わないため)
- 最後でない段の学習の結果と比べる相手は, 段の中の `current` (`ml.parts.<番号>.current`. 任意) に書く. 書き方は今のやり方をデータで書いたもの (`action.current`. 7 の節の「今のやり方をデータで書く」) と同じで, 意思決定しない予測なので k 期前, 平均, 列のどれも使える (傘の 1 段目で 3 日後を当て, 前の日まで分かるなら「3 日後も前の日と同じ」を `{type: lag, periods: 4}` で書く. k 期前は答えの時刻から数えるので, 決める時点で分かる値と比べるには k を `horizon` と `available_lag` の和以上にする). `action.current` は最後の段の今のやり方なので, 最後でない段の比べる相手には使わない. 最後の段の `current` は使わず, 確認が `warning` を出す (最後の段の比べる相手は `action.current` に書く)
- 前の段に置けるのは, 列の予測 (「予測する」の役割で正解の種類が表の列) の段だけ. 出力の列の名前が決まっている役割がこれだけのため. 最後の段は全ての役割にできる

**段を足す, 消す, 選ぶ**

- `add_part(problem, name)` は最後に段を足した問題の設定を返す. 段が 1 つから 2 つになるときは, 上の `data`, `information`, `project` を 1 段目の中へ移し, 名前の無い 1 段目に「1 段目」の名前を付ける. 足した段は空で, 役割から答える
- `remove_part(problem, part)` は段を消した問題の設定を返す. 段が 1 つに戻るときは, 段の中の `data`, `information`, `project` を上へ戻し, `action.part` と 1 段目の `from` を消す. 段を足すときに付けた名前「1 段目」も消す (足して消すと元と同じ問題になり, 答えのバージョンも同じ). 消した段を指していた後ろの段のつなぎも消す. 消した後に最後になった段の比べる相手 (`current`) は, `action.current` が空ならそこへ移し, 空でなければ消す (最後の段の比べる相手は `action.current` に書くため)
- `part_problem(problem, part)` は, 1 つの段だけを持つ問題の設定 (段が 1 つのバージョン 3) を返す. `part` は段の名前か番号. 段の中の `data`, `information`, `project` を上へ出し, つなぎ (`from`) を除く. つなぎで入力に選んだ列は, その段の `information.known` に足す. ただし, この段の目的変数, まとめて予測する列, 使える列 (`information.columns`. 答えてあれば) に無い列は足さない (推論ではその列に前の段の予測が入るので, 予測の時点で分かる列. ユーザーに分かる列として選び直させないため). そのため段に分けた問題では, その段の分かる列を答えていなくても, つないだ列だけで「予測の時点で分かっている列」に答えたことになる (傘の段のように, つないだ列だけで学習するのは正しい使い方のため). 最後の段でなければ, 意思決定を `{type: none}` にし, 今のやり方 (`action.current`), 損得の根拠 (`action.basis`), バックテストで数える量 (`issue.guard.counted`) を除き, 段の比べる相手 (`current`) があれば `action.current` に置く (段が 1 つの問題と同じ場所にあれば, 問い, 確認, データの候補, 受け渡し, 雛形が段が 1 つの問題と同じに扱うため). 最後の段の `current` は除く. `action.part` は除く. 段が 1 つの問題はコピーを返す (役割がまだ無い問題では番号 0 を受け付ける)
- `merge_part(problem, part, projected)` は, `part_problem` で取り出して答えや反映をした問題の設定を, 元の段に戻す. 戻すのは段の答え, `data`, `information`, `project` と, 課題に 1 つの答え (最後の段のときだけ. 最後の段でない段の意思決定は戻さない). 最後の段でない段では, `action.current` を段の比べる相手 (`current`) に戻す. `part_problem` が `information.known` に足したつなぎの列は戻さない (元の段の `known` に初めからあった列は残す). つないだ後に画面でその列を選んでも保存しないので, つなぎを消すと, その列は分かる列から消える. 予測の時点で分かる列かは, つなぎを消した後にユーザーが選び直す (つなぎが無くなれば, その列はその日の観測になり, 分かる列かどうかが変わりうるため)
- 段を受け取る関数 (受け渡し, 段階ごとの要否, 雛形の書き出しとプロジェクトの記録とその読み込み, 残っている直すところ, データの入れ方, レシピの下書きと反映, 反映の選ぶ問い, グループの反映, データの候補, 必要な機能, 損得の幅, 雛形の型, モデルの作成・選定の雛形の名前, ランキングの入力の大きさ, 表の生成の列のエンコード) は, 段が 2 つ以上の問題をそのまま渡すと `ValueError` で止まる (黙って 1 段目だけを読まないように). `handoff`, `stage_needs`, `skeleton_type`, `project_error`, `project_finding`, `make_project`, `record_project` は `part` に段を指定でき, 他は `part_problem` で取り出してから渡し, 答えが変わるものは `merge_part` で戻す. 要約 (`describe`) は段を省くと段ごとの文を返す (段の名前を頭に付け, 段のつなぎと, 予測を受け取る段の注意の文を足す)
- `chained_key(problem, index, key)` (`ml_quest.parts`) は, 段を取り出した問題での項目の場所を, 段に分けた問題での場所にする (段の項目は `ml.parts.<番号>.` の下へ, 最後でない段の `action.current` は段の比べる相手 `ml.parts.<番号>.current` へ). 取り出した段で求めた確認やデータの候補を, 段に分けた問題の問いに結び付けるのに使う
- `get_value` は場所をそのままたどる. `active_value` は段の場所の識別子も受け付け, 段の問いはその段の答えで, 課題に 1 つの問いは最後の段の答えで, 要らない問いの古い答えを除く. バージョン 1 の名前 (`ml.task` など) は段を決められないので, 段に分けた問題の `answer` ではエラー

**受け渡し (段のつなぎ)**

- `chain_of(problem)` は推論の段階のための段のつなぎを返す. 段が 1 つなら `None`. 機械学習を使わない場合と, 確認に `error` がある場合はエラー (全ての段がそろってから推論するため)

```python
{
    "parts": [                    # 段の順
        {"id": "weather", "index": 0, "final": False,    # 段の名前, 番号, 最後の段か
         "outputs": ["降水量", "平均気温", "平均湿度"],   # この段の出力の列
         "inputs": [],                                  # つなぎ (from と同じ形)
         "project": "/work/weather"},                   # 段の学習のプロジェクト (無ければ None)
        {"id": "umbrella", "index": 1, "final": True, "outputs": ["傘"],
         "inputs": [{"part": "weather", "output": "降水量", "column": "降水量"}, ...],
         "project": None},
    ],
    "final": "umbrella",          # 最終の答えを決める段
    "decision": {...},            # 最終の答えの意思決定 (受け渡しの推論の decision と同じ値)
}
```

- `handoff(problem, part=...)` は, その段の `part_problem` の受け渡しに, その段のつなぎ `chain` (`chain_of` の `parts` の 1 つと同じ形) を足して返す. 段が 2 つ以上で `part` を省くとエラー. 止める `error` は, その段の確認と課題に 1 つの答えの確認だけ (他の段が答えの途中でも, 答えた段から学習できるように)
- `stage_needs`, `skeleton_type`, `project_error`, `project_finding` も `part` に段を指定できる (`project_error` は段を選ばないと, 段を選ぶよう求める文を返す. `project_finding` は段を選ばないと `None`)
- 推論の段階は, 段の順に段の推論パッケージを呼ぶ. 後ろの段の入力のうち, つなぎの列は前の段の出力を入れ, 他の列は利用者が入れた値を使う. 前の段の出力に無いつなぎの列や, どの段にも使われない出力があれば, 止めて通知する (このライブラリの確認と同じ決まり). 最終の答えは, 最後の段の出力から `decision` で決める

**雛形 (段ごと)**

- `make_project(problem, path, part=...)` は, その段の `part_problem` から, 段が 1 つの問題と同じ雛形を書き出す. コピーした `problem.yaml` は段が 1 つの問題で, 元の問題の場所 (`origin`) と元の段の名前 (`origin_part`) を持つ. 推論の段階は元の問題 (`problem_origin`) を読み, `origin_part(コピー)` の名前の段を `part_problem` で取り出して使う. 元とコピーの答えのバージョンは, 元から取り出した段 (`part_problem(元, 段の名前)`) と比べると同じ (`origin_part` は答えのバージョンから除く)
- `record_project(problem, path, part=...)` は, その段の中の `project` に書き出した学習のプロジェクトを記録する
- 後ろの段は, 学習では本当の観測 (その日の降水量) で学び, 推論では前の段の予測を受け取る. 予測には外れがあるので, 後ろの段の結果は学習のときより悪くなりうる. 確認の `info` と要約で通知する

**問い**

- 段が 2 つ以上の問題の `questions(problem)` は, 課題に 1 つの問い (1 から 4 の節, 機械学習を使うかと理由) の後に, 段ごとの問いを段の順に並べ, 最後に課題に 1 つの残りの問い (制約, 損得, GPU, 成功の基準) を並べる. 段ごとの問いは, その段の `part_problem` の問いの識別子を段の場所に替えたもの (`ml.parts.0.task` は `ml.parts.<番号>.task`, `information.known` は `ml.parts.<番号>.information.known`). 段ごとの問いの初めに段の名前 (`ml.parts.<番号>.id`) を, 2 段目からは続けてつなぎ (`ml.parts.<番号>.from`) を問う. 最後でない段では, 段ごとの問いの終わりに段の比べる相手 (`ml.parts.<番号>.current`) を問う (種類, 選ぶもの, 要るかは, その段の `part_problem` の `action.current` の問いと同じ. 題と説明は段の比べる相手のもの). 損得の問いの前に最終の答えを決める段 (`action.part`) を問う
- 全ての問いに段の番号 `part` (課題に 1 つの問いは `None`) を足す. 段の名前, つなぎ, 最終の答えを決める段の問いは, 機械学習を使うときだけ要る (`applies`). 段が 1 つの問題の問いは今までと同じで, `part` も足さない
- 損得などの課題に 1 つの問いが要るかは, 最後の段の答えで決める
- つなぎの問いの種類は `links` (答えは `part`, `output`, `column` の辞書の並び). `choices` は前の段ごとの出力の列 (`{"part": 名前, "output": 列}` の並び) で, 入力の列はこの段の使える列から選ぶ
- 段を足すかは問いでなく, 画面の「段を足す」の操作 (`add_part`) で決める. 分解の節の説明に, 段に分ける例 (傘の課題) を書く
- `answer(problem, id, value)` は段の場所の識別子も受け付ける. 段ごとの問いは `part_problem` に答えてから `merge_part` で戻す (答えの形の確かめ方は段が 1 つの問題と同じ. 列の名前はその段の使える列から). 段の比べる相手 (`ml.parts.<番号>.current`) は, その段の `part_problem` の `action.current` に答えて戻す. 最後の段の `current` には答えられない (`action.current` で答える)

**確認**

- 段が 2 つ以上の問題の `check(problem)` は, 段ごとの `part_problem` の確認と, 課題に 1 つの答えの確認 (最後の段の `part_problem` の確認から) と, つなぎの確認を合わせる. 段ごとの確認は, 項目の場所を段の場所に替え, 文の頭に段の名前 (「「weather」の段: 」) を付ける. 最後でない段の `action.current` の確認は, 段の比べる相手 (`ml.parts.<番号>.current`) の確認にする
- 最後の段の比べる相手 (`warning`): 最後の段に `current` がある (使わないので, `action.current` に書くよう伝える)
- 段の形 (`error`. 他の確認をしない. 段の受け渡しも, どの段でも止める): 段の名前が無い, 文字でない, 重なる. つなぎが辞書の並びでない, 3 つの項目が文字でない. 段の中でなく上に `data`, `information`, `project` がある. 段が 1 つの問題につなぎか `action.part` がある. バージョン 2 以前のファイルに役割が 2 つ以上ある (バージョンの `error`)
- つなぎ (`error`): 1 段目につなぎがある, 後ろの段か知らない段を指す, 前の段の出力の列に無い, この段の使える列 (`information.columns`. 答えてあれば) に無い, この段の目的変数かまとめて予測する列を指す, 同じ入力の列を 2 回つなぐ. 2 段目から後でつなぎが無い. 前の段が列の予測でない, 何期先の当て方が `range`
- 最終の答え (`error`): `action.part` が空 (足りない答え), 知らない段, 最後の段でない
- 使われない出力 (`warning`): 最後の段でない段の出力が, どの後ろの段のつなぎにも使われない
- 予測を受け取る段 (`info`): つなぎのある段は, 学習では本当の観測で学び, 推論では前の段の予測を受け取るので, 学習の結果より悪くなりうる
- つないだ列が使わない列にもある (`error`. 問いは `ml.parts.<番号>.information.unknown` か `forbidden`): 「<列> は前の段からつないだ列なので、予測するときに分かっている列になります。使わない列から外してください。」と出す. 段ごとの確認には, つないだ列を使わない列から除いた設定を渡し, 分かる列と使わない列の重なりの文を重ねて出さない
- 入力の時点が混ざる段 (`info`): 時系列の予測の段からつないだ列は前の段が予測した先の時点 (`horizon` 期先) の値で, つないでいない使う列 (`known`. 時刻の列は除く) はその日の観測のまま. 両方を入力に使う段では時点が混ざるので, 当てたいことに合うかを確かめてもらう

### 段の型

5 の節の頭の問い (役割, 1 件の単位, 出力の形, 正解の出どころ, 作り方, 正解の種類) とタスクの答えは, ほとんどの課題でいくつかの決まった組み合わせになる. 段の型は, このよくある組み合わせに名前を付けたもの. 段ごとに型を 1 つ選ぶと, その型の答えがまとめて入り, 残りはその型で要る問いだけになる. 7 問ほどを 1 つずつ選ぶと, 選択肢を読むのに時間がかかり, 選んだ組み合わせが合っているかも最後まで分からないため.

型の名前は機械学習の文献で使う言い方 (「時系列予測」「クラス分類」など) にする. 使う人は文献を読む人で, 組み合わせを文献の名前で覚えているため. 名前なので「。」で閉じない.

| 値 (`value`) | 名前 | 説明 | 入れる答え | 型で残る問い (5 の節) | 見本 |
| --- | --- | --- | --- | --- | --- |
| `forecasting` | 時系列予測 | 時刻の順に並んだ過去の値から, 表の列の将来の値を予測する | `role: predict`, `unit: row`, `output: value`, `target.source: column`, `method: scratch`, `target.kind: column`, `task: forecasting` | 何を出すか, 手元のデータと使える列, 目的変数とまとめて予測する列, 同じ相手の行をまとめる列, 時刻の列, 系列を分ける列, 何期前まで分かるか, 何期先か, 何期先の当て方, 比べる相手, 使い道 | 総菜を作る量, 傘の 1 段目 |
| `classification` | クラス分類 | 表の行を, 決まったクラスのどれかに分ける. 2 クラス分類にも多クラス分類にも使える. 画像をフォルダの名前でクラス分けした表でも使える | `role: predict`, `unit: row`, `output: class`, `target.source: column`, `method: scratch`, `target.kind: column`, `task: classification` | 何を出すか, 手元のデータと使える列, 目的変数, 当たりのクラス, 同じ相手の行をまとめる列, 時刻の順で分ける列, 比べる相手, 使い道 | 解約の引き止め, 図形の写真の仕分け, 話した数字の聞き分け (作り方を直す), 傘の 2 段目 |
| `uplift` | アップリフトモデリング | 無作為に割り付けたデータから, 処置の効果を行ごとに見積もる. 効果は, 処置を受けたときと受けないときの結果の差 | `role: effect`, `unit: row`, `output: effect`, `target.source: intervention`, `method: scratch`, `autonomous: false`, `collect: log` | 何を出すか, 手元のデータと使える列, 処置の列, 結果の列と種類, 行の id の列, 見積もりに使う列, 効果の学び方, 比べる相手, 使い道 | クーポンを配る相手 |

- 入れる答えの場所は段の中 (`ml.parts.<番号>.` の下). 型で残る問いは, 型を入れた後の `questions` の `applies` で決まる. 表の「型で残る問い」の列は, その例を書いたもの
- 型の一覧は, 見本の問題 (`EXAMPLES` の機械学習を使う問題と, 傘の 2 段) を全て表せるように決めた. 一から学習する見本の答えは型の答えと全て同じで, 型を入れても確認に `error` は出ない. 型に無い組み合わせ (回帰, 異常の検知, 需要の予測と発注, 価格の最適化, ランキングの学習, 生成, 方策など) は, 今までどおり 1 つずつ答える. 型を足すのは, 同じ組み合わせが見本の課題かユーザーの課題で繰り返し出たとき
- アップリフトモデリングは記録で変えたもの (`varied`) を入れない. 答えなければ配ったか (`treat`) と見なすため. 値段を変えた記録 (価格の最適化) は, この型を選んでから「記録で変えたもの」を値段に直す
- 既製の重みを元に学ぶ分類は, クラス分類の型を選んでから作り方を直す (`part_type` の `changed` に作り方が入る). 見本の話した数字の聞き分けも, クラス分類の型と違うのは作り方 (`partial`) だけ. この見本は `type` を持たないので, `part_type` の `value` は `None` になる
- 後ろに段が続く段 (前の段) に置ける型は, 時系列予測とクラス分類だけ. 前の段には列の予測の段しか置けないため (上の「段に分けた問題」). これは型の一覧の絞り込みで, 置けるかの正は確認 (`check`) が答えから決める (時系列予測でも, 何期先の当て方を `range` に直した段は前の段に置けない)
- 各型は画面のカードに出す入れる答えの一覧 (`shown`. 「役割: 予測する」の形の文の並び) を持つ. 問いの題と選択肢の言葉は長く, カードに並べると読めないため. 画面の文なので句読点は「、」「。」で, 閉じない

**型を選ぶ, 外す**

- `PART_TYPES` は型の並び (値, 名前 `label`, 説明 `description`, 入れる答え `answers`, 画面に出す一覧 `shown`, 前の段に置けるか `former`). `answers` は段の中の場所から値への辞書で, 入れる順 (役割が先) に並べる. `shown` は問いの短い名前と, 選択肢の言葉の括弧の前までをつないで作る. ただし, 問題の種類は型の名前で出す. 方策かの答えは「行動: 人が決める」(方策なら「行動: 機械が続けて決める」) と出す. 並びのまま画面に出す. どの型も学習する作り方を入れる
- `part_types(problem, part)` は, その段で選べる型の並びを返す. 後ろに段がある段では, 前の段に置ける型だけを返す. 最後の段 (段が 1 つだけの問題の段も含む) では全ての型を返す
- `apply_type(problem, part, value)` は, 段 `part` (番号) に型を入れた新しい問題を返す (元は変えない. バージョン 1 の問題は先に今のバージョンへ移す. `part_types` と `part_type` も同じ). 型の答えを `answer` で順に入れ (役割を先に入れる), 段の中の `type` に型の値を書く. 知らない型の値, 範囲の外の段の番号, その段で選べない型は `ValueError`
- 役割にまだ答えていない問題 (`ml.parts` が無い) でも, 番号 0 を受け付ける (`part_problem` と同じ). 型のカードは役割に答える前に出すため
- 型が答えを入れない問い (目的変数, 何期先など) の答えは消さない. 型を変えて要らなくなった問いの古い答えも, 他の不要な問いと同じく残すが使わない. そのため, 型を A から B に変えて A に戻すと, B だけの答えが残り, 答えのバージョンが替わることがある
- 型を変えると, 7 と 8 の節の答え (意思決定, 最良を選ぶ指標) が新しい型に合わなくなることがある. 消さずに残し, 確認の `error` で直すところを通知する (答えを黙って消さないため)
- `apply_type(problem, part, None)` は, 型を外して 1 つずつ答える形にする. 段の中の `type` を `manual` にし, 答えは変えない (型で入った答えから 1 つずつ直せるように). 役割にまだ答えていない問題では, `type` だけを持つ 1 段目ができる. 答えのバージョンは, `type` だけを持っていた段を落として求めるので, 元と同じ

**problem.yaml に残す形**

```yaml
ml:
  parts:
    - type: forecasting            # 段の型 (任意. PART_TYPES の値か manual)
      role: predict
      unit: row
      ...
```

- 型の値は段の中の `type` に残す. 答えだけを残すと, 型を選んだ後に答えを 1 つ直したとき, どの型から外れたかが分からず, 画面のカードが消えてしまうため
- `type` は問いではない (`questions` に出ず, `answer` では書かない). 確認, 受け渡し, 要約, 雛形は読まない. データの分析から推論までの段階に効くのは, 型が入れた答えだけ
- 答えのバージョン (`answer_version`, `dataset_answer_version`, `model_answer_version`) は, 段の中の `type` を除いて求める. `type` だけを持っていた段も落とす (落とした結果, 段の並びが空になれば並びを, `ml` が空になれば `ml` も消す). 元から空の段と, 他の項目を除いて空になった段 (`id` だけの段など) は落とさない. 型の無い問題のバージョンを変えないため. 型を選び直しても答えが同じなら, データの分析から後の段階を古いと見なさないため
- `type` を知らない読む側 (古い ML-Quest) は知らない項目として残すだけで, 他の答えの意味は変わらない. そのため形のバージョンは 3 のままにする
- `part_problem` と `merge_part` は, 段の他の答えと同じく `type` を引き継ぐ. `add_part` で足した段には `type` が無い

**選んだ型と, 型から外れた答え**

`part_type(problem, part)` は, 段で選んでいる型を次の辞書で返す. 画面は, 型のカードと, 閉じておく問いをこれで決める.

| キー | 値 |
| --- | --- |
| `value` | 選んでいる型の値. 型が無いか `manual` なら `None` |
| `chosen` | `type` に型の値を書いてあるか (`apply_type` で選んだか) |
| `manual` | `type` が `manual` か (1 つずつ答える形を選んだか) |
| `keys` | 型が答えを入れる問いの識別子 (段の場所. 段が 1 つの問題も `ml.parts.0.` の下). `value` が `None` なら空 |
| `changed` | `keys` のうち, ファイルにある答え (`get_value`) が型の答えと違う問いの識別子. 型を選んだ直後は, 「機械学習を使う」をまだ答えていなくても空 |

- `type` に型の値があれば, その型を返す. 答えを直して型から外れた問いは `changed` に入る. 画面はカードに「答えを直した」と, 外れた問いを出す
- `type` が無い段 (型が入る前に作った問題, 見本の問題, 手で書いたファイル) では, 今の答えが, ある型の答えと全て同じになるなら, その型を返す (`chosen` は偽). 無ければ `None`
- `type` が `manual` か知らない値の段は, 答えから型を探さず `None` を返す. 1 つずつ答える形を選んだ段で, 答えがたまたま型と同じになっても, 型のカードを出さないため
- 役割にまだ答えていない問題の番号 0 は, `type` も答えも無い段として返す. 機械学習を使わない問題でも返す値の決め方は同じ. 型の欄を出すかは, 画面が `ml.use` で決める

### 結論の文に使う言葉

結論の文は意思決定があると「12 件のうち 7 件を選ぶ」の形になり, 何をする話かが読み取りにくい. 見込みの損も「合わせて 86.5」のように数だけになり, 何の量かが分からない. 問題に行動の言い方, 数え方, 損の単位を書けるようにし, 推論の段階は, 「150 本のうち 30 本を読む」「見込みの損は 86.5 分」の形で結論と答えの表に使う.

- 項目は 3 つで, どれも 1 行で答える任意の問い
  - `action.terms.action`: 決めた行動の言い方. 結論の文「12 人のうち 7 人に連絡する」の「に連絡する」に当たる言葉を, 助詞から書く. 例: に連絡する, を読む, の要旨を読む, に傘を持っていく
  - `action.terms.unit`: 行動の対象の数え方. 例: 人, 本, 品
  - `action.terms.loss_unit`: 損得の値 (見逃しの損, 行動 1 件の費用など) の単位. 例: 円, 分. 根拠 (`action.basis`) は自由な文で, 推論の段階に渡らない. そのため, 単位は別の答えにする
- 空でもよい. 行動の言い方と数え方が空なら, 推論の段階は「12 件のうち 7 件を選ぶ」の形のまま (行動の言い方と数え方の両方があるときだけ使う). 損の単位が空なら, 見込みの損は数だけで書く
- 行動の言い方の頭の助詞は `TERMS_PARTICLES` (に, を, へ, で, と, の). 「の」は「30 本の要旨を読む」のように, 数の後ろに行動の目的語を続ける言い方. 読む側 (ML-Provide など) は, この組で頭の助詞を見分ける (コピーして持たずに読む)
- 行動の言い方から頭の助詞を除いた動詞の部分は `verb_of` が返す (「に傘を持っていく」なら「傘を持っていく」). 前後の空白は除く. 頭が `TERMS_PARTICLES` の 1 文字で, 除いても 2 文字以上残るときだけ除く (「とる」はそのまま)
- 行動しない言い方は `negate` が動詞の部分から作る (「傘を持っていかない」). 確実に作れるときだけ作り, 作れなければ `None` を返す. 作れるのは, 前が漢字かカタカナの「する」(連絡する → 連絡しない), 「来る」(来ない), 「てくる」「でくる」(持ってこない), 語尾が う, く, ぐ, す, つ, ぬ, ぶ, む の五段 (書く → 書かない, 買う → 買わない). 作れないのは, 「る」で終わる他の動詞 (送る, 入れる, 見る. 一段か五段か決められない), 「ます」「です」で終わる丁寧の形, 前が仮名の「する」(こする, さする. 五段), 2 文字より短い言い方
- 学習・評価の段階 (ML-Dashboard) と推論の段階 (ML-Provide) は, `verb_of` と `negate` を呼び, 決まりをコピーして持たない. 使う人は 2 つの画面を並べて読むので, 片方だけを直して同じ行動の言い方が食い違わないようにするため
- 問う場所は, 7 の節の意思決定 (`action.decision`) の直後. 行動の言い方と数え方は, 意思決定がある問題 (列の予測, 効果の見積もりなどの記録からの判断, 需要の予測と発注) で問う. 損の単位は, 損得の値がある型 (量を決める, 対象を選ぶ, 振り分ける, 発注する) だけで問う. 意思決定しないと答えた問題と機械学習を使わない問題では問わない (使い道が無く, 古い答えも使わない)
- 段に分けた問題でも, 言葉は問題に 1 つ (課題に 1 つの答えの `action` に書く). 最終の答えを決める段 (`action.part`) の出力の行動を言い表すので, 受け渡しもその段だけが持ち, 前の段は `None` を渡す
- 受け渡し (10 の節): 推論の `terms` は `action`, `unit`, `loss_unit` の辞書 (前後の空白を除く. 答えていない項目は `None`. どれも答えていなければ全体が `None`). ML-Provide の結果の `problem_terms` と同じ形
- 確認 (`warning` だけ. どんな文でも `error` にしない): 対象を選ぶか振り分ける意思決定で, 3 つのどれかが空. 結論が「150 件のうち 30 件」「見込みの損は合わせて 86.5」の形になり, 何本を読むのか, 何の量の損かが分からず, 使うかを決められないため (指す先はその問い)
- 確認 (`warning`): 対象を選ぶか振り分ける意思決定で, 行動の言い方が助詞から始まらない. 推論の段階が頭に「に」を足し, 「30 件に読む」のように崩れるため. どちらも対象を選ぶと振り分けるだけで出し, 他の型では助詞の無い言い方もそのまま使う読む側 (ML-Dashboard など) があるので出さない. 雛形は使わない
- 損の単位を聞く型 (量を決める, 対象を選ぶ, 振り分ける, 発注する) が `warning` を出す型 (対象を選ぶ, 振り分ける) より広いのは意図した差. 損得の値がある型では単位を書けるようにするが, 結論が件数の文になって何本を読むのか, 何の損かが分からなくなるのは対象を選ぶと振り分けるだけなので, そこだけ見直しを求める

### ランキングの反応の表と件数

ランキングの役割 (以下「ランキングで学習する」) は, 使えるデータの列 (`information.columns`) と, 反応の表の列と並べる件数を問う. 反応の表は 1 行が 1 つの反応 (利用者がアイテムを買った, 見たなど) で, 雛形はこの表から利用者ごとに上位 K のアイテムを並べる.

```yaml
ml:
  parts:
    - role: rank
      output: ranking
      method: scratch
      rank:                         # 反応の表の列と件数 (ランキングで学習するときだけ)
        user: member                # 利用者の列 (必須)
        item: item_id               # アイテムの列 (必須)
        time: ts                    # 反応の時刻の列 (必須. 数か日時. 時刻の順に分ける)
        reaction: qty               # 反応の強さの列 (任意. 0 より大きい行だけを反応とみなす)
        shown: shown_only           # 表示だけのフラグの列 (任意. 真の行は見せたが選ばれなかったアイテム)
        presentation: pid           # 提示の列 (任意. 目印の列に答えたときだけ問う. 1 回の提示の ID)
        k: 10                       # 利用者ごとに並べる件数 (必須. 1 以上の整数. Recall@K と NDCG の K)
```

- 列は使えるデータの列から選ぶ. 確認: 使えるデータの列に無い (列を答え直した後の古い名前. 使えるデータの列の一覧が無いときは確かめない), 6 つ (利用者, アイテム, 時刻, 反応の強さ, 表示だけのフラグ, 提示) のどれかと同じ列, 件数が 1 以上の整数でない (どれも `error`. 雛形を組めない)
- **表示だけの記録** (`shown` と `presentation`): 見せたが選ばれなかった記録は無いデータもあるので, 必要とする前提にしない. フラグの列に答えたときだけ, 雛形はフラグが真の行を表示だけの記録として読み, 学習の負の例と 1 回の提示の中の順位の評価に使う (下の「ランキングの雛形」). 表は 1 行が見せたアイテム 1 件で, 選んだ反応と表示だけの記録を 1 つの表に置く (選んだ行のフラグは偽か空). 提示の列はフラグの列に答えたときだけ問い, 答えれば利用者と提示の組, 答えなければ利用者と時刻の組を 1 回の提示とみなす. 答えなければ, 今までどおり全ての行を反応の表として読む
- 反応の強さを答えなければ全ての行を反応とみなす. 評価の点数のように全ての行が 0 より大きい列は, 見たい反応を 1, 他を 0 にした列を作ってから選ぶ (問いの説明に書く)
- 利用者とアイテムの他の列 (年齢, アイテムの種類など) は今は問わず, 雛形も読まない (雛形は利用者とアイテムの番号だけで学ぶ)
- これらの項目は, 役割の答えに続く問いなので, バージョン 2 に含む. 知らない ML-Quest は知らない項目として残す

### グループを作る列とグループの数

クラスタリングの役割 (以下「クラスタリングで学習する」) は, 使えるデータの列 (`information.columns`) と, グループを作る列, グループの数, グループの安定性の数え方を問う. 表は 1 行が 1 つの対象 (顧客など) で, 雛形はこの表の行をグループに分ける.

```yaml
ml:
  parts:
    - role: group
      output: cluster
      method: scratch
      group:                        # グループを作る列とグループの数 (クラスタリングで学習するときだけ)
        columns: [spend, visits, region]  # グループを作る列 (必須. 数の列は標準化, 他の列は値ごとに 0 と 1 の列)
        id: customer                # 行を見分ける列 (任意. グループの割り当ての表に書く. グループを作るのには使わない)
        k: 4                        # グループの数 (必須. 2 以上の整数)
        stability: seed             # グループの安定性の数え方 (必須. seed は種を変えて, sample は標本を変えて作り直す)
```

- 列は使えるデータの列から選ぶ. 確認: 使えるデータの列に無い (使えるデータの列の一覧が無いときは確かめない), 行を見分ける列がグループを作る列にもある, グループを作る列の名前が `GROUP_TAKEN` にある, 行を見分ける列の名前が `GROUP_ASSIGNED` にある, グループの数が 2 以上の整数でない (どれも `error`. 雛形を組めない). 知らない数え方は形の `error`
- 列の名前の決まり: グループを作る列にできない名前 `GROUP_TAKEN` は `group`, `rows`, `share`, `stability`, `id`, `split` (グループの要約のキーと, ML-EDA の 1 件の決まったキー. ML-EDA のグループの要約の関数 `describe_groups` が受け付けない名前と同じ値で, 雛形と ML-EDA のグループの要約が同じ列でグループを作れるようにする). 行を見分ける列にできない名前 `GROUP_ASSIGNED` は `group`, `split` (グループの割り当ての表 `group_assignments.csv` の他の列. 同じ名前だと割り当ての表で列が重なる). どちらも公開の名前で, 画面は同じ値で確かめられる. `GROUP_TAKEN` と ML-EDA の値の食い違いはテストで確かめる (ML-EDA を入れなければ飛ばす. CI の `train` のジョブで照らす)
- グループの数は 1 つだけ答える. 決め方 (グループの数を変えて比べる) は, 学習の段階で config の `group.k` を変えた実験どうしで, グループのまとまりと安定性を比べる (問いの説明に書く)
- グループの安定性は, 作り直したグループと元のグループの一致 (調整ランド指数) で数える. 選択肢は `GROUP_STABILITIES` (`seed` 種を変えて作り直す (同じ行で, グループの中心の初めの置き方を変える), `sample` 標本を変えて作り直す (行の 8 割を引き直す))
- これらの項目は, 役割の答えに続く問いなので, バージョン 2 に含む. 知らない ML-Quest は知らない項目として残す

### 異常の検知の列と異常スコア

異常の検知は, 正常の行が多く, 異常の正解が無いか少しだけある表 (機械のセンサの値や取引の記録など) の行ごとに異常スコアを出し, 異常スコアの高い順に人の確認に回す. 正解の出どころは `none` (無い) か `few` (少し. 異常の行にだけ正解のラベルがある, 確認の組にだけ正解があるなど) で, 出力の形は値 (`value`. 行ごとの異常スコアで, 大きいほど異常. 推論パッケージと学習の記録の出力の形の名前を増やさないため). 使えるデータの列と, 次の項目を問う.

```yaml
ml:
  parts:
    - role: predict
      output: value                 # 行ごとの異常スコア
      method: scratch
      target: {source: few, kind: anomaly}
      anomaly:                      # 異常の検知の列と異常スコア (異常の検知のときだけ)
        label: is_anomaly           # 異常の正解の列 (正解の出どころが few のとき必須. 異常は 1 か真, 正常は 0 か偽, 正解の無い行は空)
        id: reading_id              # 行の id の列 (任意. 人の確認の記録が 1 行を指す. 欠損も同じ値も無い列)
        columns: [temp, vibration, current]   # 異常スコアに使う列 (必須)
        score: autoencoder          # 異常スコアの決め方 (必須. autoencoder か distance)
        capacity: 20                # 回せる件数の上限 (人が 1 回に確認する件数. 必須. 1 以上の整数. 7 でガードレール指標として問う)
```

- **異常スコアの決め方** (`ANOMALY_SCORES`): `autoencoder` は正常の行だけで学ぶオートエンコーダーの再構成誤差 (行ごとの, 特徴の次元で平均した二乗誤差), `distance` は学習用の正常の行の中心からの距離 (特徴の次元で割った二乗の Mahalanobis 距離). どちらも大きいほど異常. 距離に基づく異常スコアは学習しない (中心と散らばりを学習用の行から数えるだけ) ので, 最良を選ぶ指標とモデルの作成・選定を問わない
- **回せる件数の上限** (`capacity`): ガードレール指標 (人が 1 回に確認する件数) の上限で, 推論の段階の振り分け (`triage`) の件数の上限として渡す (10 節). 評価の上位 K 件の K もこの値にする (問わない. Precision@K が「上限まで回したときに異常の当たる割合」になるため). テスト用の行の数と推論の 1 回の行の数が大きく違うと意味がずれるので, 雛形の config の `anomaly.k` で変えられる. 損得の値 (見逃しと空振りの損) と今のやり方は問わない (異常スコアは確率でないので, 損得から回すしきい値を決めない)
- 列は使えるデータの列から選ぶ. 確認: 使えるデータの列に無い (使えるデータの列の一覧が無いときは確かめない), 正解の列か行の id の列が異常スコアに使う列にもある, 正解の列と行の id の列が同じ, 行の id の列の名前が `ANOMALY_ASSIGNED` にある, 行の id の列を答えず使えるデータの列に `row_id` がある (ML-EDA が行の位置を `row_id` の列にするため), 件数の上限が 1 以上の整数でない, 正解の出どころが `none` と `few` のどちらでもない, 出力の形が値 (行ごとの異常スコア) でない (どれも `error`. 雛形を組めない). 知らない異常スコアの決め方は形の `error`
- 列の名前の決まり: 行の id の列にできない名前 `ANOMALY_ASSIGNED` は `split`, `score`, `anomaly` (行ごとの異常スコアの表 `anomaly_scores.csv` の他の列) と `rank`, `column`, `column_share` (上位の行の要約の他の列). 公開の名前で, 画面は同じ値で確かめられる
- 正解の無い表 (`none`) では, 正解の列を問わず, 最良を選ぶ指標の候補は loss だけ (Precision@K と PR-AUC は正解が必須)
- これらの項目は, 役割の答えに続く問いなので, バージョン 2 に含む. 知らない ML-Quest は知らない項目として残す

### 効果の見積もりの列と配る数

効果を見積もる役割で, 方策でなく (`autonomous` が真でない), 行動の結果の集め方が今ある記録 (`collect: log`) で, 記録で変えたもの (`varied`) が値段 (`price`) でないとき (以下「効果の見積もり」) は, 過去に行動した記録の表 (クーポンを配った記録. 顧客の特徴の列, 処置の列, 結果の列) から顧客ごとの効果 (uplift. 処置したときの結果 − しないときの結果) を見積もり, 効果の高い順に配る数の上限まで配る. 処置は無作為に配った記録を前提にする (配る相手を選んだ記録の傾向の列と傾向の見積もりは扱わない). 正解の出どころは介入の記録 (`intervention`), 出力の形は行動ごとの差 (`effect`). 使えるデータの列と, 次の項目を問う.

```yaml
ml:
  parts:
    - role: effect
      output: effect
      method: scratch
      target: {source: intervention}
      autonomous: false
      collect: log
      uplift:                       # 効果の見積もりの列 (効果の見積もりのときだけ)
        treatment: coupon           # 処置の列 (必須. 配ったら 1 か真, 配らなければ 0 か偽)
        outcome: purchased          # 結果の列 (必須)
        outcome_kind: binary        # 結果の種類 (必須. binary 起きたか (0 と 1), amount 量)
        id: customer_id             # 行の id の列 (任意. 行ごとの効果の表と配る判断が 1 行を指す. 欠損も同じ値も無い列)
        columns: [age, visits]      # 効果の見積もりに使う列 (必須)
        k: 0.3                      # 評価の上位 K 割の K (必須. 0 より大きく 1 以下. 8 で問う)
        learner: t_learner          # 効果の決め方 (任意. 答えなければ t_learner)
action:
  decision:                         # 配る判断 (必須. 7 で問う)
    type: treat
    budget: 500                     # 配る数の上限 (必須. 1 以上の整数. ガードレール指標)
```

- **結果の種類** (`UPLIFT_OUTCOMES`): `binary` は起きたか (買ったかの 0 と 1. 効果は確率の差), `amount` は量 (買った額. 効果は値の差). 名前は ML-EDA の介入の記録の表のレシピの `outcome` と同じ
- **配る判断** (`action.decision` の `{type: treat, budget}`): 推論の段階が効果の高い順に上位から配る数の上限 (`budget`) まで配る判断で, 書けるのは `type` と `budget` だけ (損得の値, 当たりのクラス, しきい値は持たない. 異常の検知の振り分け `{type: triage, capacity}` にならう). 配る数の上限はガードレール指標 (1 回に配れる数) で, 7 で問う. 推論の段階に同じ形で渡す (10 節). 名前と形は ML-Inference の効果の推論パッケージの配る判断と同じ. 列の予測の対象を選ぶ型の確率の差 (`effect_kind: uplift`) は, 当たりの確率のモデルの推論パッケージに外で見積もった効果を渡す形で, 効果そのものを見積もる役割の判断ではない
- **効果の決め方** (`learner`. `UPLIFT_LEARNERS`): `t_learner` は処置群と対照群の結果の 2 つの予測を別々に学び, 差を効果にする. `s_learner` は処置の列 (1 か 0) を入力の終わりに足して 1 つの予測で学び, 処置を 1 にした予測から 0 にした予測を引いて効果にする (処置群か対照群の行が少なく, 2 つの予測が揺れる記録で合うことがある). 任意の問いで, 答えなければ `t_learner`. 名前は雛形の成果物の `learner` と同じ
- **評価の上位の割合** (`k`): 効果の見積もりの高い順の上位 K 割の行で, 処置群と対照群の結果の平均の差 (上位 K 割の効果の差) を数える割合. 配る数の上限は推論の 1 回の行の数で意味が変わり, テスト用の行の数とそろわないので, 件数でなく割合で別に問う
- 記録で変えたもの (`varied`) で選択肢を絞る: 配る判断 `treat` と指標の `qini` は配ったか (`treat`) だけ, 値段の判断 `price` と指標の `mae` は値段 (`price`) だけに合う (`DECISION_TYPES` と `METRICS` の `fits` の `varied`. 答えていなければ, 今ある記録から学ぶ役割では配ったかとして絞る)
- 方策かを答えていない (`autonomous` が空) 場合も, 集め方が今ある記録なら効果の見積もりとして問う (今ある記録からは方策を学ぶ雛形が無いため)
- 列は使えるデータの列から選ぶ. 確認: 使えるデータの列に無い (使えるデータの列の一覧が無いときは確かめない), 処置の列, 結果の列, 行の id の列が見積もりに使う列にもある, 3 つのどれかが同じ列, 行の id の列の名前が `UPLIFT_ASSIGNED` にある, 行の id の列を答えず使えるデータの列に `row_id` がある, 上位の割合が 0 より大きく 1 以下の数でない, 正解の出どころが介入の記録でない, 判断の型が `treat` でない, 配る数の上限が無いか 1 以上の整数でない, 判断に `type` と `budget` の他の項目がある, 最良を選ぶ指標が方策の報酬 (`reward`) (どれも `error`. 判断のエラーは「損得と制約」の項目の場所 `action.decision` なので雛形を組める `error` で, 他は組めない). 知らない結果の種類は形の `error`. 列の予測に `treat` を書くと `error`
- 列の名前の決まり: 行の id の列にできない名前 `UPLIFT_ASSIGNED` は `split`, `effect`, `treated`, `control`, `treatment`, `outcome` (行ごとの効果の表の他の列). 公開の名前で, 画面は同じ値で確かめられる
- ガードレール指標 (`issue.guard`) の問いは他の役割と同じく問うが, 推論の段階のバックテストは列の予測だけなので, 受け渡しの `guard` は数えない形で渡す (10 の「ガードレール指標の受け渡し」. 配る数の上限は `decision.budget` で渡す). 損得の値の根拠 (`action.basis`) と今のやり方をデータで書いたもの (`action.current`) は問わない
- これらの項目は, 役割の答えに続く問いなので, バージョン 2 に含む. 意思決定の型の `treat` は型の値を足すだけで, 他の型の意味を変えないので, バージョン 2 に含む. 知らない ML-Quest は知らない項目として残し, 知らない型は形の `error` にする

### 価格の最適化の列と値段の候補

効果を見積もる役割で, 方策でなく, 集め方が今ある記録のときは, 記録で変えたもの (`varied`. 任意の問い) を問う. `treat` は配ったか (クーポンを配った行と配らなかった行. 上の「効果の見積もり」), `price` は値段 (試しに値段を変えた売れ行きの記録). 答えなければ `treat` として扱う. 値段 (以下「価格の最適化」) なら, 過去の売れ行きの記録の表 (商品の特徴の列, 値段の列, 販売数の列, 原価の列 (任意), 商品の id の列 (任意)) から, 値段を入力に入れて販売数を予測し, 決めた値段の候補の中で, 値段を変える幅の上限を超えない, 利益 ((値段 − 原価) × 予測した数) が最も大きい値段を商品ごとに選ぶ. 値段は試しに変えた記録 (無作為に近い) を前提にする (売れ行きに合わせて値段を決めた記録の偏りは扱わない). 正解の出どころは介入の記録 (`intervention`), 出力の形は行動ごとの差 (`effect`). 使えるデータの列と, 次の項目を問う.

```yaml
ml:
  parts:
    - role: effect
      output: effect
      method: scratch
      target: {source: intervention}
      autonomous: false
      collect: log
      varied: price                 # 記録で変えたもの (任意. treat 配ったか (既定), price 値段)
      price:                        # 価格の最適化の列 (価格の最適化のときだけ)
        price: price                # 値段の列 (必須. 0 より大きい数)
        units: units                # 販売数の列 (必須. 0 以上の数)
        cost: unit_cost             # 原価の列 (任意. 0 以上の数. 無ければ利益は売上)
        product: product_id         # 商品の id の列 (任意. 値段を選ぶ単位. 無ければ行ごと)
        id: record_id               # 行の id の列 (任意. 欠損も同じ値も無い列)
        columns: [category, weekday]   # 売れ行きの予測に使う列 (必須. 値段の列は含まない)
action:
  decision:                         # 値段の判断 (必須. 7 で問う)
    type: price
    candidates: [-0.1, -0.05, 0, 0.05, 0.1]   # 値段の候補 (必須. 今の値段に対する変える割合. 0 を含む)
    max_change: 0.1                 # 値段を変える幅の上限 (必須. 変える割合の絶対値. ガードレール指標)
```

- **値段の判断** (`action.decision` の `{type: price, candidates, max_change}`): 推論の段階が, 商品ごとに, 候補の値段 今の値段 × (1 + 割合) ごとに販売数を予測し, 割合の絶対値が上限を超えない候補の中で利益が最も大きい値段を選ぶ判断で, 書けるのは `type`, `candidates`, `max_change` だけ. 候補は -1 より大きい数の並びで, 同じ割合を重ねず, 今の値段 (0) を含む (今の値段がいつも選べるので, 選んだ値段の見込みの利益は今の値段より小さくならない). 上限は 0 以上の数で, ガードレール指標 (1 回に変えてよい値段の幅). 上限は省けない (ガードレール指標なので, 問題の設定では必ず決めて書く. ML-Found の `profit_lift` は `max_change` に `None` (上限無し) を受け付けるが, 問題の設定と受け渡しでは受けない). 7 で問い, 推論の段階に同じ形で渡す (10 節). 名前と形と候補の決まりは ML-Found の `profit_lift` (`candidates` と `max_change`) と ML-Inference の値段の判断と同じ. 画面の欄 (`DECISION_TYPES` の `fields`) では候補の欄に `list: true` を付ける (数の並びの欄). `answer` は数の並びか, カンマで区切った数の文字列を受け付け, 答えの順の数の並びにする (要素が数でなければ `ValueError`)
- **今の値段の決め方**: 今の値段は列で持たず, 記録から決める. 商品の id の列があれば, 商品ごとの記録 (データセットの全ての分割) の元の値段の中央値. 無ければ行ごとに選び, 今の値段はその行の元の値段. 推論の段階は, 新しい行の値段の列をその行の今の値段とする (1 行が 1 つの商品の今の状態). 記録の値段の中央値は, 試しに上げ下げした記録の真ん中で, 試した値段の幅の中に入るので, 候補の値段が記録の外に出にくい. ML-EDA の約束に今の値段の列は無いので, 列で持つと記録の表の外の約束が必要
- ガードレール指標 (`issue.guard`) の問いは他の役割と同じく問うが, 受け渡しの `guard` は数えない形で渡す (10 の「ガードレール指標の受け渡し」. 値段を変える幅の上限は `decision.max_change` で渡す). 損得の値の根拠 (`action.basis`) と今のやり方をデータで書いたもの (`action.current`) は問わない
- 列は使えるデータの列から選ぶ. 確認: 使えるデータの列に無い (使えるデータの列の一覧が無いときは確かめない), 値段, 販売数, 原価, 商品の id, 行の id の列が予測に使う列にもある (値段の列は雛形が入力の最後に足すので, 予測に使う列には入れない), 5 つのどれかが同じ列, 商品の id か行の id の列の名前が `PRICE_ASSIGNED` にある, 行の id の列を答えず使えるデータの列に `row_id` がある, 使えるデータの列に `price_raw` がある (ML-EDA が元の値段を置く列), 正解の出どころが介入の記録でない, 判断の型が `price` でない, 候補か上限が無いか形が違う, 判断に 3 つの他の項目がある, 最良を選ぶ指標が方策の報酬 (`reward`) か Qini (`qini`. 2 つのグループの差の指標) (どれも `error`. 判断のエラーは雛形を組める `error`). 今の値段の他の候補が全て上限を超える (`warning`. いつも今の値段を選ぶ). 知らない記録で変えたものは形の `error`. 列の予測と効果の見積もりに `price` を書くと `error`
- 列の名前の決まり: 商品の id と行の id の列にできない名前 `PRICE_ASSIGNED` は `split`, `rows`, `current_price`, `cost`, `change`, `price`, `profit`, `current_profit`, `elasticity` (商品ごとの選んだ値段の表の他の列) と `price_raw`. 公開の名前で, 画面は同じ値で確かめられる
- 最良を選ぶ指標は `mae` (販売数の MAE. 小さい) か `loss` (検証用の行の loss. 小さい)
- これらの項目は, 役割の答えに続く問いなので, バージョン 2 に含む. 意思決定の型の `price` は型の値を足すだけで, 他の型の意味を変えないので, バージョン 2 に含む. 知らない ML-Quest は知らない項目として残す

### 需要の予測と発注の列と水準

予測する役割で, 正解の種類が予測期間の需要 (`demand`) のとき (以下「需要の予測と発注」) は, 商品ごとの日ごとの販売数の記録の表 (時系列. 商品の id の列, 日付の列, 販売数の列, 商品の特徴の列, 在庫の数の列 (任意)) から, 先の決めた期間 (既定 7 日) の需要 (売れる数の合計) を水準ごとの分位点で予測し, 品切れの損と売れ残りの損の比から決まる水準 τ の分位点から在庫の数を引いた数を, 発注の数の上限の中で商品ごとに発注する (新聞売りの問題の答え. 損の比から決まる分位点の量が, 1 つの期間の見込みの損を最も小さくするため). 正解の出どころはデータの列 (`column`), 出力の形は分布 (`distribution`). 使えるデータの列と, 次の項目を問う.

```yaml
ml:
  parts:
    - role: predict
      output: distribution
      method: scratch
      target: {source: column, kind: demand}
      demand:                       # 需要の予測と発注の列, 期間と水準 (需要の予測と発注のときだけ)
        product: product_id         # 商品の id の列 (必須. 発注の数を決める単位)
        date: date                  # 日付の列 (必須. 日ごと)
        units: units                # 日ごとの販売数の列 (必須. 0 以上の数)
        stock: stock                # 在庫の数の列 (任意. その日の始めの在庫. 無ければ在庫は 0)
        id: record_id               # 行の id の列 (任意. 欠損も同じ値も無い列)
        columns: [category]         # 需要の予測に使う商品の特徴の列 (任意. 過去の販売数と曜日はレシピで作る)
        horizon: 7                  # 予測期間の日数 (任意. 1 以上の整数. 既定 7)
        levels: [0.1, 0.5, 0.9]     # 学ぶ分位点の水準 (任意. 0 より大きく 1 より小さい数. 既定 0.1, 0.25, 0.5, 0.75, 0.9)
action:
  decision:                         # 発注の判断 (必須. 7 で問う)
    type: order
    shortage_cost: 3                # 1 つ足りないときの損 (必須. 商品 1 つあたりの正の数)
    holding_cost: 1                 # 1 つ余ったときの損 (必須. 同じお金の単位の正の数)
    max_order: 60                   # 発注の数の上限 (必須. 0 以上の数. ガードレール指標)
```

- **発注の判断** (`action.decision` の `{type: order, shortage_cost, holding_cost, max_order}`): 推論の段階が, 商品ごとに, 水準 τ = `shortage_cost` / (`shortage_cost` + `holding_cost`) の予測期間の需要の分位点から在庫の数を引いた数を, 0 から上限の間の整数で発注する判断で, 書けるのは 4 つだけで, どれも省けない. 2 つの損は商品 1 つあたりの同じお金の単位の有限の正の数で, 列の名前では書けない (全ての商品で同じ値. どちらかが 0 だと τ が 0 か 1 になり, 分位点で決まらないため). `shortage_cost` は 1 つ足りないときの損 (売り逃した利益など), `holding_cost` は 1 つ余ったときの損 (捨てる原価か持ち越す費用). 上限は 0 以上の数で, ガードレール指標 (保管場所の上限). 7 で問い, 推論の段階に同じ形で渡す (10 節). 名前と形は ML-Inference の発注の判断と同じ
- **学ぶ水準** (`demand.levels`): 答えた水準 (答えなければ `DEMAND_LEVELS` の 0.1, 0.25, 0.5, 0.75, 0.9) に, 0.5 (0.5 の分位点の誤差を数える点) と水準 τ (損が 2 つとも正の数のとき) を足し, 小さい順に並べたものを学ぶ (受け渡しの `demand.levels`). 同じ水準は 1 つにまとめる. 品切れの損と売れ残りの損が同じなら τ は 0.5 で 0.5 と重なり, ML-Found の `PinballLoss` は重なった水準をエラーにするので, 重ねずに 1 つにする (水準の数も 1 つ減る). τ は 10 進の表記どおりに求めて小数にする (ML-Inference の発注の判断の τ と同じ値. 0.1 と 0.2 の τ は 1/3 の小数). 損の答えが無いかエラーのうちは τ を足さない. `answer` は数の並びか, カンマで区切った数の文字列を受け付け, 答えの順の数の並びにする (要素が数でなければ `ValueError`. 問いの種類は `numbers`). 確認: 0 より大きく 1 より小さい数でない, 同じ水準が重なる (`error`)
- **予測期間の日数** (`demand.horizon`): 発注してから次の発注で届くまでの日数 (届くまでの日数と発注の周期を合わせた日数). 1 以上の整数で, 答えなければ 7 (`DEMAND_HORIZON`. ML-EDA の `horizon` の既定). 発注を決める日の間隔 (ML-EDA の `interval`) は問わず, レシピに書かない (既定の予測期間の日数と同じで, 隣の行の予測期間が重ならない)
- ガードレール指標 (`issue.guard`) の問いは他の役割と同じく問うが, 受け渡しの `guard` は数えない形で渡す (10 の「ガードレール指標の受け渡し」. 発注の数の上限は `decision.max_order` で渡す). 損得の値の根拠 (`action.basis`) と今のやり方をデータで書いたもの (`action.current`) は問わない (前の期間と同じ数を発注する比べる相手は, ML-EDA の前の期間の合計の列で雛形が数える)
- 列は使えるデータの列から選ぶ. 確認: 使えるデータの列に無い (使えるデータの列の一覧が無いときは確かめない), 商品の id, 日付, 販売数, 在庫の数, 行の id の列が商品の特徴の列にもある, 5 つのどれかが同じ列, 商品の id か日付の列の名前が `DEMAND_ASSIGNED` にある, 行の id の列を答えず使えるデータの列に `row_id` がある, 使えるデータの列に `demand` か `demand_previous` がある (ML-EDA が予測期間と前の期間の合計を置く列), 正解の出どころがデータの列でない, 出力の形が分布でない, 予測期間の日数が 1 以上の整数でない, 判断の型が `order` でない, 損か上限が無いか形が違う, 判断に 4 つの他の項目がある (どれも `error`. 判断のエラーは雛形を組める `error`). 上限が 1 より小さい (`warning`. どの商品も発注しない). 列の予測に `order` を書くと `error`, 需要の予測と発注に列の予測の型を書くと `error`
- 列の名前の決まり: 商品の id と日付の列にできない名前 `DEMAND_ASSIGNED` は `split`, `stock`, `quantile`, `order`, `previous`, `demand` (発注の数の表 `demand_orders.csv` の他の列. ML-Inference の需要の推論パッケージが読む列). 公開の名前で, 画面は同じ値で確かめられる
- 最良を選ぶ指標は `loss` (検証用の行の pinball loss の平均. 小さい) か `mae` (0.5 の分位点の MAE. 小さい)
- これらの項目は, 役割の答えに続く問いなので, バージョン 2 に含む. 正解の種類の `demand`, 意思決定の型の `order` と問いの種類の `numbers` は値を足すだけで, 他の値の意味を変えないので, バージョン 2 に含む. 知らない ML-Quest は知らない項目として残す

### 入力の種類

入力の種類は, 列の予測でモデルが 1 件ずつ読む中身の種類で, `image` (画像), `text` (文), `audio` (音声), `pointcloud` (点群) のどれか. 表と時系列とデータを入れていない問題では決まらない (`None`). 名前は ML-EDA の `kind` と同じにする.

- `content_kind_of(problem)` が問題の設定だけから決める. 問いの条件 (`{"content": true}`. 入力の種類が決まるか), 受け渡し (データの分析の `content_kind`), 雛形 (データの種類の案内と今のやり方との比べ) は全てこの値を見る. 段階ごとに種類の見方が違うと, 雛形が値を待つのに問いが出ないといったずれが起きるため
- 決め方は次の順
    1. 読み込みの名前 (`data.loader`): `image_folder` は `image`, `text_lines` は `text`, `audio_folder` は `audio`, `pointcloud` は `pointcloud` (`CONTENT_LOADERS`. ML-EDA の読み込みの登録簿の `kind` をコピーして持ち, ML-EDA を入れなくても決められるようにする. 食い違いはテストで確かめる)
    2. 読み方の設定に表の中の文の列 (`data.options.text_column`) があれば `text`
    3. 表で, 学習に使ってよい列 (`information.known`) が目的変数でない列 1 つだけで, その列が文の列 (`data.text_columns`) にあれば `text`. データの分析の段階も同じ答えから, その列を文として読む. 文の列のほかにも学習に使う列があれば表のまま (文として読むと, 学習に使うのは文と目的変数だけになるため)
    4. 他は `None`
- 文の列 (`data.text_columns`) は, `attach_data` がデータを入れたときに記録する. 表と時系列の数でも真偽値でも日時でもない列を, ML-EDA の `profile` の型の推定 (`type` が `text`) で見る. データの分析の段階が文として読むかを決めるのと同じ推定. 無ければ `null`. 表の中のどの列が文かは列の名前から分からないので, データを入れたときの推定を残す
- 予測の時点で分かっている列の問い (`information.known`) は, 1 と 2 で決まるときだけ問わない (学ぶのは 1 件の中身で, 表の列を使わないため). 3 はこの答えで決まるので, 文の列を持つ表では問う
- 予測の時点では分からない列の問い (`information.unknown`) と, 分かっていても使ってはいけない列の問い (`information.forbidden`) は, 1 で決まるとき (画像, 文, 音声, 点群のファイルの読み込み. `questions.CONTENT_FILES`) は出さない (問いの `when`). ファイル一覧の列 (パスや大きさ) しか選べず, 使う人には何を答えればよいか分からないので, 出さない. ML-EDA もファイル一覧の列は学習に使わず, 代わりに中身を配列にして使う. 分かる列の問いも出ないので, 分からない列だけを答えても, 分かる列と分けて扱う相手が無い. 2 の表の中の文の列を読むときは, 表の列があるので出す
- 1 で決まるときは, ファイル一覧の ID のような列 (`path`, `file`, `digest`. `questions.FILE_ID_COLUMNS`) のうち使えるデータの列 (`information.columns`) にあるものを, 受け渡しの `drop` に自動で入れる (10 節). 使ってはいけない列の問いを出さなくても, レシピの下書きでファイルの場所と中身のハッシュの列を削除する手順を残すため. 予測の時点で分かる列も問わないので, 分かる列の答えに関わらず入れる. 中身の列 (文の読み込みの `text`) と目的の列は入れない

### 最良を選ぶ指標

学習の loss (交差エントロピー, KL ダイバージェンスなど) は問わない. モデルの作成・選定と学習・評価の段階で決める. 問うのは, 検証用の分割で最も良いモデルを選ぶ指標 (`evaluation.metric`). 候補は役割, 正解の種類, タスクごと.

| 役割と正解の種類 | 候補 (画面の名前と向き) |
| --- | --- |
| 予測する, 表の列, 分類 | `accuracy` accuracy (大きい), `loss` cross-entropy loss (小さい) |
| 予測する, 表の列, 回帰と時系列の予測 | `mae` MAE (小さい), `rmse` RMSE (小さい) |
| 予測する, 表の列, 回帰で型が位置を決めて動かす (`move`) | `mae` MAE (小さい), `rmse` RMSE (小さい), `position_error` 平均位置誤差 (正解の列をまとめた座標のユークリッド距離の平均. 元の単位. 小さい), `within_tolerance` 許容範囲に入った割合 (距離が成功とみなすずれの上限 `action.decision.tolerance` 以下の行の割合. 大きい). 位置の 2 つは, 型を答えるまで出ない (`fits` の `decisions`. 需要の予測など他の回帰に出さないため) |
| 予測する, 画像の領域 | `iou` IoU (背景を除くクラスの平均. 大きい), `miou` mIoU (`iou` と同じ値. 大きい), `loss` loss (検証用の分割. 小さい) |
| 予測する, 点群 | `chamfer` Chamfer 距離 (小さい), `loss` loss (検証用の分割. 小さい) |
| 予測する, 文 | `cer` CER (小さい), `bleu` BLEU (大きい), `chrf` chrF (語に分けずに数えるので日本語の文にも向く. 大きい), `loss` loss (検証用の分割. 小さい) |
| 予測する, 点ごとのクラス | `miou` mIoU (大きい), `loss` loss (検証用の分割. 小さい) |
| 予測する, バウンディングボックス | `map` mAP (大きい), `loss` loss (検証用の分割. 小さい) |
| 予測する, 座標 | `position_error` 平均位置誤差 (座標の単位. 小さい), `within_tolerance` 許容範囲に入った割合 (許容範囲は課題で決める. 大きい), `loss` loss (検証用の分割. 小さい) |
| 予測する, 構造化された生成物 | `pass_rate` 要件を満たした割合 (大きい), `loss` loss (検証用の分割. 小さい) |
| 予測する, 予測期間の需要 | `loss` loss (検証用の分割. 学んだ水準の pinball loss の平均. 小さい), `mae` MAE (0.5 の分位点. 小さい) |
| 予測する, 異常 (オートエンコーダー) | `average_precision` PR-AUC (大きい), `precision_at_k` Precision@K (K は回せる件数の上限. 大きい), `loss` loss (検証用の分割. 正常の行の再構成誤差. 小さい). 正解の出どころが `none` なら `loss` だけ (`fits` の `sources`) |
| 作る | `loss` loss (検証用の分割. 小さい). 画像は `fid` FID (小さい), 表は `column_distance` 作った表と本物の表の列ごとの分布の近さ (数の列は KS 統計量, 種類の列は全変動距離の, 列の平均. 小さい), 点群は `chamfer` Chamfer 距離 (小さい), 文は `bleu` BLEU と `chrf` chrF (大きい), 構造化された生成物は `pass_rate` 要件を満たした割合 (大きい) も |
| 並べる | `recall_at_k` Recall@K (大きい), `ndcg` NDCG (大きい), `loss` loss (検証用の分割. 小さい) |
| まとめる | `silhouette` シルエット係数 (大きい), `loss` loss (検証用の分割. 小さい) |
| 効果を見積もる | `qini` Qini 係数 (大きい), `loss` loss (検証用の分割. 小さい) (方策かを答える前は `reward` も先頭に出る. 効果の見積もりで `reward` を選ぶと `error`. 方策で `qini` を選ぶと `error`) |
| 観測から動作を決める, 行動 | `success_rate` 成功率 (成功の条件は課題で決める. 大きい), `loss` loss (検証用の分割. 小さい). 雛形はまだ無い |
| 効果の見積もりで価格の最適化 | `mae` MAE (販売数. 小さい), `loss` loss (検証用の分割. 小さい) (`qini` と `reward` は `error`) |
| 「効果を見積もる」の役割で方策 | `reward` 報酬 (評価のエピソードの報酬の和の平均. 大きい. 方策の既定), `loss` loss (評価のエピソードの報酬の和の平均の符号を反転した値. 小さい). `qini` は方策に合わない (`fits` の `policy: false`. 方策は効果の向きを答えないので, 記録で変えたものでは絞れないため) |
| 全て | `other` その他 (名前 `evaluation.name` と向き `evaluation.better` を書く) |

- 学習しない (異常の検知の距離に基づく異常スコア) 場合は問わない. 受け渡しの学習・評価の `metric`, `monitor`, `mode` は `None`
- 監視する指標は `valid/<指標>` (RMSE は並びの同じ `valid/mse`. `cer` は `valid/loss`. 判定の表とテスト用の評価は `cer` で数える). 名前は英数字と `_`, `.`, `@`, `-` だけ (`.` と `..` は除く. 書き出すプロジェクトの README と config に残すため)
- **その他の指標の代わり**: 最良を選ぶ指標がその他なら, 最良のモデルは代わりの指標で選ぶ (`stand_in_metric`). 代わりの指標は, 今の答えに合う候補 (`questions` の `choices` と同じ絞り方) のうち, その他ではなく, `recorded: false` でもない先頭の指標 (無ければ `loss`). 雛形はその他の指標の求め方を知らず, 記録しないため. 書き出しを止めると, 候補に課題に合う指標が無い役割 (点群, 生成, 検索, 方策など) で使う人が先へ進めない. `recorded: false` (下の「雛形が記録しない指標」) の無い候補は, その型の雛形が監視できる指標なので, 代わりの指標は必ず記録される. 型ごとの代わりの指標は次のとおり
    - 予測するで表の列: 分類は `accuracy`, 回帰と時系列の予測は `mae`
    - 予測するで画像の領域, 点群, 異常: `loss`
    - 予測するで予測期間の需要と, 効果の見積もりで価格の最適化: `mae`
    - 作る, 並べる, まとめる, 方策でない効果の見積もり: `loss`
    - 方策: `reward`
- **雛形が記録しない指標**: 表の行の組 (`fits` の 1 つ) に `recorded: false` があれば, 書き出す雛形はその組でその指標を記録しない (雛形の無い組も含む). 今は次の指標. `chamfer` (作る, 点群の組だけ), `miou` (予測する, 点ごとのクラスの組だけ), `position_error`, `within_tolerance` (予測する, 座標の組だけ), `bleu`, `chrf`, `pass_rate`, `map`, `success_rate` (この 5 つは行の全ての組).
    - 選択肢には出す. 課題の指標が候補に無いと, 使う人がその他で名前を書き直すことになり, 結論の画面でも表の名前と意味の文を出せないため
    - 選ぶと, その他と同じく, 最良のモデルは代わりの指標で選ぶ (`stand_in_metric`. 今の答えに合い, 雛形が記録する先頭の指標. 無ければ `loss`)
    - 確認は `warning` で, 表の名前, 記録されないこと, 何に置き換えるか, 成功の基準をその指標で書いていると判定できないことを伝える
    - 受け渡しの `other` には, 名前に表の値, 向きに表の向きを入れる (画面は `METRIC_NAMES` で名前を引く)
    - 書き出したプロジェクトの README の節と config のコメントは「雛形が記録しない指標」と呼ぶ (その他の指標は「その他の指標」のまま)
    - `metric_recorded(problem, metric)` は, 今の答えでその指標を雛形が記録するかを返す (結論の画面が「記録されない」を添えるため)
    - 雛形が記録するようになったら, その組の `recorded: false` を外す. 自動のテストは, `recorded: false` の無い組を雛形が記録するかを確かめる. 雛形の無い組では, `loss` の他の指標が `recorded: false` を持つことも確かめる
- その他の指標の名前と向きは, 受け渡しの学習・評価の `other` (10 節) と, 書き出したプロジェクトの README と config (11 節) に残す. 結論の画面が記録されない指標を伝えるため. 候補の表に足す指標を選ぶ材料にもなる. 確認では `warning` で, 記録されないこと, 何に置き換えるか, 成功の基準をその指標で書いていると判定できないことを伝える (9 節)
- `loss` は `METRICS` に 3 つある (分類の cross-entropy loss, 方策の報酬の和の平均の符号を反転した値, 他の役割の検証用の分割での loss. 監視する名前が同じ `valid/loss` なので値も同じ). 画面は `METRICS` を直接使わず, `questions` の `choices` (今の答えで絞り, 同じ値は 1 つ) を使う
- **指標の意味の文** (`METRICS` の `note`): その他でない全ての行が持つ. 選択肢の文 (`label`) とは別に持つ. `label` は問題の設定で選ぶときの文で, 名前と良い向きと, 選ぶときに要る注意を括弧に書く. `note` は問題の設定で選ぶときと結果を読むときに出す文で, 何を数えるかと取りうる範囲や単位を書き, 良い向きは書かない. 範囲の両端が決まる行は「0 から 1」のように範囲を必ず書く (テストで確かめる). `metric_note(metric, problem)` は, 値 (`METRIC_ALIASES` の別名も受ける) の行のうち問題の設定に合う行 (`questions` の `choices` と同じ `choice_fits` の絞り方) の文を返す. 合う行の文が 1 つに決まらないとき (問題の設定を渡さないとき, 段が 2 つ以上ある問題の設定を渡したとき, 役割を答えていないとき, 合う行が無いとき) は, その値の全ての行に当てはまる文を返す. 段に分けた問題で段の文を引くには, `part_problem` で段を取り出してから渡す (`choice_fits` は 0 番の段を読むので, 丸ごと渡すと別の段の文になりうるため). 同じ値の行が全て同じ文ならその文, 違えば `METRIC_SHARED_NOTES` の文 (`loss` は「学習で小さくしていく値」で, 何を数えるかは役割とモデルで変わると添える). `loss` の文は学習と評価のどちらの曲線にも当てはまる言い方にする (学習・評価の段階は `train/loss` と `valid/loss` を同じ文で読み, 方策の `train/loss` は学習の loss で, 報酬の和の平均の符号を反転した値は評価のときだけのため). `METRICS` に行が無ければ `METRIC_EXTRA_NOTES` の文を返す. どちらにも無い値と `other` は `None`. 上限に届かない文 (`metric_range` の `ceiling`) がある指標は, その文を意味の文の後ろに添えて返す (問題の設定, 学習・評価, 結論の画面が同じ文を出すため). `questions` は, 指標の問いの選択肢に, 今の答えでの `metric_note` の文を `note` として付ける (その他は付けない)
- **指標の良い向き** (`METRICS` の `better`, `METRIC_EXTRA_BETTER`): `metric_better(metric)` は, 値 (別名も受ける) の行の向きを返す. `METRICS` に行が無ければ `METRIC_EXTRA_BETTER` の向きを返す. 選べない指標にも向きを持たせるのは, 結果を読む画面が, 意味の文と同じく表から向きを添えるため (向きが無いと, 同じカードで向きの付く指標と付かない指標が混ざる). `METRIC_EXTRA_BETTER` の向きは, 雛形が評価の `better` に書く向きと同じにする (テストで確かめる). 行どうしで向きが食い違う値, 表に無い値, `other` は `None`
- **指標の取りうる範囲** (`METRICS` の `range` と `ceiling`, `METRIC_EXTRA_RANGES`): `other` 以外の全ての行が `range` (`low` と `high`. 限りが無ければ `None`) を持つ. 範囲は意味の文 (`note`) の「0 から 1」などと同じにする (テストで確かめる). 割合の指標 (accuracy, IoU, mIoU, mAP, 要件を満たした割合, 成功率など) は 0 から 1, 誤差と距離 (MAE, RMSE, Chamfer 距離, CER, 平均位置誤差, FID) は 0 以上, BLEU と chrF は 0 から 100 (よく使う sacreBLEU が 0 から 100 で返すため. 意味の文に 0 から 1 で書くこともあると添える), シルエット係数は -1 から 1. 報酬, 方策の `loss`, 他の役割の `loss` (何を数えるかがモデルで変わる), Qini 係数 (理想の並びの面積で割るが, 負にも 1 より大きくもなりうる) は限りを持たない. `ceiling` は, データによっては上限に届かない指標の, そのことを伝える画面の文 (`recall_at_k` は正解のアイテムが K 件より多い問い, `precision_at_k` は異常の行が K 件より少ないとき). 選ぶ画面と結果を読む画面が, 1 に届かない値を悪いと読み違えないため (`metric_note` が意味の文に添える). `metric_range(metric, problem)` は, 値 (別名も受ける) の行のうち問題の設定に合う行 (`choice_fits` の絞り方) の範囲を返す. 合う行が 1 つに決まらなければ, それらの行を全て含む範囲を返す. どれかの行で下限に限りが無ければ, 返す範囲の下限が `None` になる. 上限も同じ. 行が無ければ `METRIC_EXTRA_RANGES` の範囲 (雛形が評価に書く選べない指標) を返す. 表に無い値と `other` は `None`. 今のやり方での指標の値の確認 (9 節) は, 問題の設定に合う行の範囲で, 外れた値を `error` にする. 課題の値の範囲 (負の降水量など) は持たない
- **評価で出す図** (`METRICS` の `figures`, `FIGURE_NAMES`): `other` 以外の全ての行が, 評価で出す図の名前 (`FIGURE_NAMES` のキー) の並びを持つ. 今の図は次のとおりで, 他の行は空.
    - 分類 (`accuracy` と分類の `loss`): `roc` (ROC 曲線), `pr` (PR 曲線), `confusion_matrix` (混同行列)
    - 回帰 (`mae` と `rmse`): `predicted_actual` (予測と正解の散布図), `residuals` (残差のヒストグラム)
    - `average_precision`: `pr` (PR 曲線)
    - `qini`: `qini_curve` (Qini の曲線)
    - 図を描くのは結果を読む画面で, このライブラリは名前だけを持つ. 雛形が評価に書く図 (`qini_curve`) の名前は評価の種類の名前 (`EVALUATION_TITLES`) と同じ. `metric_figures(metric, problem)` は, 問題の設定に合う行の図を返し, 合う行が 1 つに決まらなければ, それらの全ての行にある図だけを返す (`loss` を問題の設定なしで引くと空). 表に無い値と `other` は空
- `reward` は方策 (「効果を見積もる」の役割で, 方策かに「はい」) だけに合う (`METRICS` の `fits` の `policy: true`. 方策かを答えていなければ絞らない. 方策でないと答えると選択肢から外れ, 答えてあれば「合いません」のエラー). 方策と答えた問題で, 方策かの答えだけで合わない指標 (`qini`) のエラーの文は, 方策と答えたことと, 今の答えに合う選び直す指標 (報酬か loss) を書く (`policy_unfit_text`. 役割と正解の種類のせいに見えないように). 方策の選択肢の先頭に並べ, 方策の既定とする (強化学習では報酬が大きいほど良いと読むのが普通で, loss を選ばせると迷うため). 方策で `loss` を選んだ問題の設定もそのまま読め, 書き出せる
- 指標をその他から変えた後の名前と向きは, 他の不要になった問いの古い答えと同じく, ファイルに残すが使わない (受け渡しは必要な問いの答えだけを読む)
- 列の予測の出力の形は `class`, `value`, `distribution`, `position` のどれか (他は `error`. `position` はタスクが回帰のときだけ)
- **今のやり方での指標の値** (`ml.parts.0.evaluation.current`. 任意の数. 問いは「今のやり方 (人の目視や今の仕組み) で, この指標はいくつですか (分かれば)」. `questions` は「この指標」を最良を選ぶ指標の名前 (accuracy, IoU, mIoU など. `METRIC_TITLES`) に置き換えて返す. 説明は例と「割合は 0 から 1, 誤差は目的の値 (点群は座標) の単位」までにし, 細かい数え方は README と評価の表の説明に書く): 雛形が今のやり方の結果を 1 件ずつ並べられない役割 (入力の種類 (上の「入力の種類」) が決まる列の予測と, 正解の種類が画像の領域か点群の役割) で, 最良を選ぶ指標が `accuracy`, `mae`, `rmse`, `iou`, `miou`, `chamfer` のときに問う (`REPORTED_BASELINE`. 指標の名前の並びは `REPORTED_METRIC_NAMES`). 雛形はこれを比べる相手にし, テスト用の分割のモデルの値と並べる (11 節の「今のやり方との比べ」). 数え方はモデルの値と同じにするよう, README と評価の表の説明に指標ごとの数え方と単位を書く (`REPORTED_METRICS`): accuracy, IoU, mIoU は 0 から 1 の割合 (IoU と mIoU はクラスごとの重なりの画素数を和の画素数で割り, 背景を除くクラスで平均. 予測にも正解にも無いクラスは 1), MAE と RMSE は目的の値の単位, Chamfer 距離は最も近い点までの距離 (2 乗しない) を両向きで平均した和の半分で, データセットの座標の単位. 課題の指標の今の値 (`issue.kpi.current`) は事業の指標 (円など) で, 学習の指標と単位が違うことが多いので, 別に問う. 表と時系列は今のやり方をデータで書き (`action.current`), 同じ行で比べるので問わない. `loss` は今のやり方で数えられないので問わない
- バージョン 1 のファイルの指標は 4 つ (`accuracy`, `loss`, `mae`, `rmse`) のまま読め, バージョン 1 のファイルにそれ以外 (`other` も) を書くと「知らない指標」のエラー. バージョン 2 から候補と `other` を書ける. バージョン 1 の 4 つの他の指標は移さず, バージョン 1 の場所 (`evaluation.metric`) に残す (確認で「知らない指標」. 最良を選ぶ指標に答えると消える)

### 強化学習と安全上の制約

効果を見積もる役割で, 機械学習が観測を見て次の行動を続けて自分で選ぶ (方策. 機械の動かし方など) 場合は, 安全上の制約を問う (方策を作り, 確かめ, 安全上の制約と一緒に書き出すところまでを扱い, 実機での実行はツールの外. 人が決めるのは 1 回 1 回の行動ではなく, 方策を使ってよいかと安全上の制約の範囲).

```yaml
ml:
  gpu: true                         # GPU (CUDA) が必要か (任意. 全ての役割)
  parts:
    - role: effect
      autonomous: true              # 続けて自分で行動を選ぶか (任意. 効果を見積もるだけ)
      collect: simulator            # 行動の結果の集め方 (任意. log 今ある記録, online 実際に試す, simulator)
      simulator: mujoco             # シミュレータ (collect が simulator なら必要. mujoco か other. other は Gymnasium の環境と自作の環境と他のツール)
      env_id: null                  # Gymnasium の環境の登録名 (任意. 方策で, collect が log でないとき)
      ros2: false                   # 機械を ROS2 で動かすか (任意. 方策だけ)
      policy:                       # 方策の安全上の制約 (方策だけ)
        action_limits: |            # 行動の範囲 (必須. 名前と数の並び)
          # 各関節の速さは毎秒 0.5 rad まで
          行動の下限: -0.5, -0.5
          行動の上限: 0.5, 0.5
        stop: |                     # 止める条件 (必須. 名前と数の並び)
          # 腕の先の高さが台の上 0 から 0.3 m を出たら
          観測の下限: , 0
          観測の上限: , 0.3
        fallback: handover          # 外れたときの動き (必須. stop, handover, action)
        fallback_action: null       # action のときの行動 (任意. 文)
        safety_key: cost            # 安全の違反の信号の名前 (任意)
        approver: 設備の責任者       # 方策を使ってよいかと安全上の制約の範囲を誰が決めるか (必須)
```

- **観測から動作を決める役割 (`act`) との分け方**: 観測 (画像, 指示の文, センサーの値) から次の動作を決める課題の入口は `act` の役割にする. 方策を「効果を見積もる」の下の任意の問いに置いたままでは, ロボットの課題を持ち込んだ人が役割の選択肢から自分の課題を見つけられないため. 文献でも, 方策の学習 (模倣学習, 強化学習) は, 行動の効果の見積もり (uplift) とは別の課題として扱う. `act` の雛形 (模倣学習で動作の列を学ぶ, 強化学習の方策) はまだ無く, 書き出すときに止める. 回り道は 2 つ返す. 模倣学習の場合は座標の回帰の回り道, 強化学習の場合は, 「効果を見積もる」の下の方策の雛形で書き出すための回り道. 環境を Python で書いて強化学習で学ぶ方策の雛形は, 今は「効果を見積もる」の下 (`autonomous` が `true`) にあり, 役割の問いの説明でそこへ案内する. `act` の雛形を足すときに, 今の方策の雛形をその下へ移し, 「効果を見積もる」の下にある方策の問いを外す (今の問題の設定は `upgrade_problem` で移す)
- 方策かどうか (`autonomous`) と集め方 (`collect`) は任意の問い. 答えなくても足りない答えのエラーにならない. 方策と答えたときだけ, 安全上の制約の問いが必要
- 安全上の制約の問いは, ML-Found の方策の安全上の制約 (`make_guards`) に合わせる: 行動の範囲は `action_low`, `action_high` か `allowed_actions`, 止める条件は観測の範囲 (`observation_low`, `observation_high`), 外れたときの動きは `fallback` (`stop` 止める, `handover` 元の制御に戻す, `action` 決めた行動. 名前は ML-Found と同じ), 安全の違反の信号は学習・評価の `safety_key` (空なら ML-Found の既定と同じ `cost` を受け渡す. `None` を渡すと ML-Found は違反を数えないため). 決めた行動 (`fallback_action`) は文, 数か数の並び (番号で選ぶ行動はその番号. 番号で選ぶ行動では ML-Found で必要. 量で決める行動は空なら 0 の行動). 行動の範囲と止める条件は数で答える (文だけでは, 書き出す方策に安全上の制約が入らないため). 答えは文で, 1 行 (か `;` で区切った 1 つ) に 1 つ「名前: 値」を書く. 名前は日本語で, 行動の範囲は「行動の下限」と「行動の上限」(連続の行動の要素ごとの下限と上限. 片方だけでもよい) か「選んでよい行動の番号」(番号で選ぶ行動), 止める条件は「観測の下限」と「観測の上限」(観測の要素ごとの下限と上限. 片方だけでもよい). それぞれ `make_guards` の引数 `action_low`, `action_high`, `allowed_actions`, `observation_low`, `observation_high` に当たり, config を手で書く人のために, 読むときはこの引数の名前も受け付ける. 画面の説明と例, 確認の文は日本語の名前だけで書く. 値は `,` で区切った数の並び (前後の `[` と `]` は付けても付けなくてもよい). 制限しない要素は空にする (読むときは `null` も受け付ける). `#` で始まる行は説明で, 数として読まない. 要素の数が観測と行動の空間に合うかは, 空間が決まる学習の段階で `make_guards` が確かめる. 読めない答えは 9 の節の確認の `error` にし, 書き出す前に止める
- **環境の登録名** (`env_id`. 任意の文): 方策で, 集め方が今ある記録 (`log`) でないとき (答えていない場合も) に問う. 答えは受け渡しの `policy.env_id` で学習・評価の段階に渡し, 雛形の学習のスクリプトは ML-Found の `make_env` でその環境を作る. 空 (手で書いた空の文字と空白だけの値も) は答えていない扱いで, 自作の環境 (実機とのつなぎ, 自作のシミュレータ) を使うことを表し, 学習のプロジェクトに, 自作の環境の雛形 (`env.py`) も書き出す (11 節の「方策の雛形」). 今ある記録からは環境とやり取りしないので問わない. 形は Gymnasium の登録名 (英数字と `_ . -`. 前に読み込むモジュールの `module:` と名前空間の `namespace/` (英数字と `_ -`. Gymnasium と同じ) は任意. 例 `CartPole-v1`, `ALE/Pong-v5`). 形が違えば確認の `error` (雛形を組めない. 学習の段階に渡す値のため). 前後の空白は除いて見る. 登録されているかは見ない (Gymnasium に頼らないため. 学習の段階が確かめる). MuJoCo の環境 (`Hopper-v5` など) もシミュレータの答えとは別にここで答える
- 止める条件は, 1 歩ごとに方策の出力を止める条件
- 承認する人は 10 の節で問う (方策を使ってよいかと安全上の制約の範囲を誰が決めるか)
- 受け渡しの `policy` (下の「受け渡し」) で, 学習・評価と推論の段階に渡す
- これらの項目は, 任意の問いか, 任意の問いに答えたときだけ必要な問いなので, バージョン 2 に含む (バージョンを上げるのは項目を消すか, 名前, 意味, 値の型を変える場合). これらを知らない ML-Quest は知らない項目として残す

### 必要な機能

pip で入らないものを含む外のツール (ROS2, MuJoCo, CUDA) は, 必要になるまで入れない. 問題の設定から必要な機能を出し, 画面が早めに入れ方のカードを出せるようにする. 足りないかの確認と入れ方は ML-Found の登録簿 (`describe_requirements`) が持ち, ML-Quest は名前だけを使う (ML-Found に依存しない).

| 機能 (`FEATURES`) | 必要な場合 |
| --- | --- |
| `rl` | 「効果を見積もる」の役割で, 行動の結果を試して集める (`collect` が `online` か `simulator`) |
| `mujoco` | シミュレータに MuJoCo を選んだ (`simulator` が `mujoco`) |
| `ros2` | 方策で, 機械を ROS2 で動かす (`ros2` が `true`) |
| `cuda` | GPU (CUDA) が必要 (`ml.gpu` が `true`) |

- `required_features(problem)` は, 答えから必要な機能の名前を `FEATURES` の順で返す (不要になった問いの古い答えは使わない). 答えの途中でも呼べる (確認にエラーがあっても返す. 画面がカードを早く出すため). 受け渡しの `requires` も同じ値
- 名前は ML-Found の登録簿の名前と同じにする. テストで, ML-Found が入っていれば全ての名前が登録簿にあるかを確かめる (入っていなければ飛ばす)
- GPU の問いは 7 の節 (制約) で全ての役割に問う. 分からなければ空のまま (学習の段階で決める)

### バージョンと, バージョン 1 から移す

- バージョン 1 は「1 件の値を表の列から予測する」課題だけを書ける形 (`ml` の直下にタスクや目的変数, 学習の指標は `evaluation`). バージョン 2 は役割ごとの項目を `ml.parts` に持つ. バージョン 3 は役割を段として複数並べられる (上の「段に分けた問題」). 段を知らない読む側が 2 段目を黙って読み飛ばさないよう, 段を複数書けるのはバージョン 3 からにする (古い読む側は新しいバージョンとして止まる)
- バージョン 2 のファイルは, 段が 1 つのバージョン 3 として読む (`format_version` だけを 3 にする. 他の項目の場所と意味は同じ)
- `upgrade_problem(problem)` はバージョン 1 とバージョン 2 をバージョン 3 に移す. バージョン 1 からはバージョン 2 の形にしてから移す (元は変えない. バージョン 1 に手で書いた役割があれば, その答えは上書きしない. 役割の並びが崩れていれば移さず, 確認で形のエラー). バージョン 1 の値は全て移る: `ml.predict` → `what`, `ml.target` → `target.column`, `ml.task`, `ml.positive`, `ml.group_column`, `ml.split_time_column`, `ml.time_column`, `ml.series_by`, `ml.available_lag`, `ml.horizon`, `ml.baseline`, `ml.consumer`, `ml.downstream` は同じ名前で役割の中へ, `evaluation.metric` は役割の `evaluation` へ. 問いを無くした `ml.row` (→ `item`) と `evaluation.link` (→ 役割の `evaluation.link`) も移してから捨てる (下の「問いを無くした答え」. 移す答えがこの 2 つだけでも, 前と同じく役割を作るため). `ml.use`, `ml.reason`, `ml.constraints` と他の節はそのまま. 知らない項目もそのまま残す
- バージョン 1 が前提にしていた答えは, 移すときに埋める: 役割は `predict`, 1 件の単位は `row`, 正解の出どころと種類は `column`, 作り方は `scratch` (バージョン 1 で書ける課題は, 表の列を一から学習するものだけのため), 出力の形はタスクから (分類は `class`, 他は `value`). 役割を作るのは, 機械学習を使うか, 役割の項目が 1 つでもある場合だけ
- **先に移す**: 問い, 答え, 確認, 受け渡し, 要約, 反映, データの候補, 雛形は, バージョン 1 とバージョン 2 の問題の設定を受け取ると先にバージョン 3 に移して扱う (返す問題の設定はバージョン 3). バージョンごとに 2 通りの確認を用意しないため. `load_problem` も読んだ後に移す (ファイルは書くまで元のバージョンのまま)
- バージョン 1 の場所の名前 (`ml.target`, `ml.task`, `evaluation.metric` など) は, バージョン 2 の問題の設定でも `get_value`, `active_value`, `answer` で使える (移した先を読み書きする). 後続の段階がバージョン 1 の名前で読んでいても壊れないように
- `active_value(problem, key)` は, 今の答えのもとで必要な問いの答えだけを返す (不要な問いの古い答えは `None`. タスクを変えた後の時刻の列など). 後続の段階が, 画面に出さない問いの古い答えを使わないように
- **問いを無くした答え**: どこにも読まれない答えの問いは無くし, 保存済みのファイル (バージョン 1, 2, 3) に残った答えは, `upgrade_problem` が読むときに, バージョン 3 の形に移した後で捨てる (`drop_retired`. 元は変えない. 捨てる答えが無ければ受け取ったものを返す). `load_problem` も問いと確認も先に移すので, 古いファイルも今まで通り開け, 捨てた答えは問いにも確認にも出ない. 保存し直すとファイルからも消える. 捨てるのは次の答え
    - 問題の上の項目 (`RETIRED_KEYS`): 手元に無いデータ (`data.missing`), 確かめ方 (`verification.method`, `backtest`, `holdout`, `trial`), 運用の節 (`operation`. 節ごと), バージョン 1 の場所の 1 件の説明 (`ml.row`) と指標のつながり (`evaluation.link`)
    - 段の中の項目 (`RETIRED_PART_KEYS`): 1 件の説明 (`item`), 指標のつながり (`evaluation.link`), 手元に無いデータ (`data.missing`)
    - 機械学習を使うと答えた問題の理由 (`ml.reason`). 使わないと答えた問題と, まだ答えていない問題の理由は残す. そのため, 使う問題で `answer` が理由を受け付けても, 次に読むときに消える. 使わないから使うに切り替えたときも, 書いてあった理由は消える
    - バージョンは上げない. 捨てた答えはどこにも読まれていないので, 他の答えの意味は変わらない. 上げると, 古いライブラリを使う段階が新しいファイルを読めなくなる
    - 答えのバージョン (`answer_version`, `dataset_answer_version`, `model_answer_version`) は, どれも先に移してから求めるので, 捨てた答えを持つファイルと持たないファイルの同じ答えは同じバージョンになる. 学習のプロジェクトのコピー (捨てる前の答えを持つ) と, 保存し直した元の問題も同じバージョンなので, 書き出し済みのプロジェクトは古く見えない. データセットとモデルの定義の目印に残したバージョンも替わらない (捨てる答えは, どれも前からデータセットの目印にもモデルの定義の目印にも入れていないため)
- バージョンが 1 以上の整数でない問題の設定 (文字列, 小数, 真偽値, 0) も, 読み込みと同じくエラー
- 知っているバージョンより新しいバージョンは読まない. `load_problem` と, 問題の設定を受け取る関数はエラー (`ValueError`) で止まり, `check` はバージョンのエラーだけを返す (読める項目だけを使うと, 黙って読み違えるため)
- `answer_version(problem)` は, 問題の設定の答えだけのバージョン (中身の sha256 の 16 進の文字列) を返す. バージョン 3 に移してから, 次の項目を除いた中身を, キーの順をそろえた JSON (`sort_keys`, 区切りは `,` と `:`) にして求める. 除く項目の一覧 (`VERSION_EXCLUDED`) はここだけに置き, 他のリポジトリはこの関数と一覧を指す
    - 名前 (`name`), 作った時刻と更新の時刻 (`created_at`, `updated_at`)
    - 書き出したプロジェクトの記録 (`project`) と, 学習のプロジェクトのコピーの元の場所 (`origin`)
    - データの場所 (`data.source`, `data.origin`. コピーではプロジェクトの `data` のコピーを指すため)
    - データの分析の段階の書き出しの結果 (`data.recipe`, `data.export`. データセットそのものの中身で, 答えでないため)
    - 反映で変わる他の答え (目的変数, タスク, グループ, 選ぶ問いの答え) は除かない (学習の分け方に効くため). バージョン (`format_version`) は, 段が 2 つ以上の問題では 3 を含め, 段が 1 つの問題では 2 として含める (バージョン 2 のファイルと, それを移した段が 1 つのバージョン 3 の同じ答えが同じバージョンになり, 書き出した学習のプロジェクトが古く見えないように)
    - 求める前に値をそろえる: 集合は並べたリスト, 日付と日時は isoformat, 整数の値の小数は整数 (1 と 1.0 は同じバージョン), キーは文字列 (文字列にして重なれば `ValueError`), 他の JSON にできない値は `TypeError`. 日本語は `ensure_ascii=False` のまま
    - 名前の変更と場所の記録, 時刻では替わらず, 答えを変えると替わる. バージョン 1, バージョン 2, 段が 1 つのバージョン 3 の同じ答えは同じバージョン. 元の問題と `make_project` のコピーも同じバージョン
- `dataset_answer_version(problem)` は, 問題の設定の答えのうち, データセットに効くものだけのバージョンを返す (形は `answer_version` と同じ 64 文字). データの分析の段階 (ML-Fathom) は, データセットを書き出すときにこの値を目印に残し, 今の値と比べて古いかを決める (ML-Studio の R13 の決まり 3. どの答えがデータセットに効くかを段階ごとに選ぶと食い違うので, このライブラリが 1 か所で決める). `answer_version` の除く項目に加えて, 次の項目を除く
    - 問題の上の項目 (`DATASET_EXCLUDED`): 課題 (`issue`. ガードレール指標を含む), 課題の分解 (`decomposition`), 意思決定と損得 (`action`. 損得の値, 今のやり方, 根拠, 行動の言い表し方), 成功の基準 (`verification`), 理由と制約と GPU (`ml.reason`, `ml.constraints`, `ml.gpu`). どれもレシピの下書き (`recipe_from`) と書き出しの設定が読まず, 推論の結論とバックテストで今の問題から読むため
    - 段の中の項目 (`DATASET_PART_EXCLUDED`): 段の名前 (`id`), 最後でない段の比べる相手 (`current`), 説明の文 (`what`), 古い問題の設定に残った既製のモデルの答え (`ready`), 方策と環境 (`policy`, `simulator`, `env_id`, `ros2`), 評価の指標 (`evaluation`, `uplift.k`), 比べる相手と使う側 (`baseline`, `consumer`, `downstream`), 当たりのクラス (`positive`), 学習とモデルの設定 (`rank.k`, `group.k`, `group.stability`, `uplift.learner`, `anomaly.score`, `anomaly.capacity`, `demand.levels`). 段に分けた問題では各段から除き, 段が 1 つの問題では `ml.parts.0` から除く. 既製のモデルの答えは読まず, 方策はデータの分析の段階を通らないので, 除いても困らない
    - 残すのは, 役割, 作り方, 正解の出どころと種類, 目的変数とタスク, 列の役割 (`information` の使える列, 分かる列, 分からない列, 使ってはいけない列, 役割ごとの列の答え), 分け方 (`group_column`, `split_time_column`, `time_column`, `series_by`), 何期先と何期前, 段のつなぎ, データの読み方 (`data.loader`, `data.options` など). 除く項目は決めた一覧で持ち, 一覧に無い答えは残す (後で問いを足したときに, データセットに効く答えを黙って比べ漏らさないため. 比べ漏らすとデータセットが古いのに済みと出るが, 余分に比べるだけなら古いと出て書き出し直せば戻る)
    - 損得の値, 意思決定, 結論で比べる今のやり方, 課題, 評価の指標を変えても替わらず, 目的変数, タスク, 列の役割, 分け方を変えると替わる. バージョン 1 とバージョン 2 の同じ答えは同じバージョン
- `model_answer_version(problem, part=None)` は, データセットの要らない問題で, 問題の設定の答えのうちモデルの定義の形に効くものだけのバージョンを返す (形は `answer_version` と同じ 64 文字). モデルの作成・選定の段階 (ML-CreateArchitecture) は, データセットの要らない問題で定義を保存するときにこの値を目印に残し, 今の値と比べて古いかを決める (データセットの要る問題は, データセットの目印で比べる). データセットの要らない問題は方策だけ (10 節の `stage_needs` の表)
    - 入れる答えを決めた一覧で持つ (`dataset_answer_version` の除く一覧と逆). 方策の定義の形は観測と行動の大きさで決まり, その大きさは環境が決める. 形に効く答えはわずかなので, 入れる側を並べる. 除く一覧にすると, 制約の数の値や評価の指標を変えるたびに古いと出る
    - 入れるのは, 方策か (`policy_of` が None でないか) と, 環境の登録名 (`env_id`. 前後の空白を除き, 空は答えていない扱い). 登録名を答えていない (自作の環境) なら, 行動の範囲と止める条件 (`policy.action_limits`, `policy.stop`) の名前ごとの要素の数も入れる. 要素の数は行動と観測の大きさに合うので, 自作の環境でも大きさの変化が分かる. 選んでよい行動の番号は名前だけを入れる (選んでよい番号の数は行動の数と別のため). 読めない制約の答えは文のまま入れる
    - 段に分けた問題は `part` で段を選ぶ (選ばなければ `ValueError`. `stage_needs` と同じ). 選んだ段の答えだけから求めるので, 他の段の変化では替わらない
    - 損得の値, 評価の指標, 説明の文, 外れたときの動き, 決める人, シミュレータ, 制約の数の値を変えても替わらず, 環境, 方策かを変えると替わる. 自作の環境では, 制約の要素の数と, 連続と番号の行動の切り替えでも替わる. 大きさが同じ別の環境へ替えても替わる (環境を作らずに大きさは分からないため. 定義を保存し直せば済みに戻る)

## 6. 問い

`questions(problem)` は, 問いの並びを, 今の答えと, 答えたか, 今は不要か (`ml.use` が `false` の場合の `ml.target` など) と一緒に返す. 画面はこれを上から順に出す. 選ぶ問いで答えが選択肢の値なら, その名前 (`value_label`. 選択肢の文の説明の括弧の前) も返す. 名前は絞る前の選択肢から引くので, 答えを変えて今の選択肢から外れた古い答え (役割を変えた後の成功率など) も, 画面が英字の値でなく名前で出せる. 同じ値の選択肢が複数ある指標 (`loss`) は, 今の答えに合う選択肢の名前 (分類は画面の選択肢と同じ cross-entropy loss) にする. 合う選択肢が無く, 同じ値の選択肢の名前がそろわないときは, どの選択肢の答えか分からないので値 (`METRIC_NAMES` と同じ loss) にする. 学習・評価の画面と違う名前で出さないため.

画面に出る文 (問いの題, 説明, 選択肢, 確認の文, 要約の文, エラーメッセージ) の句読点は「、」「。」にする. 数の並び (`0.25, 0.5` や `[-0.1, 0, 0.1]`) と, 答えの書き方の例 (「行動の上限: 0.5, 0.5」のように値を「, 」で区切る) は「, 」のままにする. 問いの説明, 確認の文 (`finding` が閉じる), 要約の 1 文 (`describe` が閉じる), 例外 (`ValueError` など) とそれに準じる通知の文は「。」で閉じ, 問いの題と選択肢は閉じない. 文を括弧の中や別の文の途中に埋め込む側は, 末尾の「。」を外してから埋め込む. 要約の文は, 答えを助詞で後ろの語につながず, 「決めること: 答え」のように項目の名前の後ろに置く (答えが「〜する」で終わると「〜するを決める」になるため). 項目の名前の後ろの括弧の中に並べる値 (指標の単位, 今の値, 目指す値, 向きなど) は「、」でつなぎ, 「。」を入れない (括弧の中で文が切れて見えるため). 意思決定しない (`none`) 問題の意思決定の文は, 型の名前を繰り返さず「意思決定: なし」とし, 括弧に予測の使い道 (`consumer`) から何が起きるかを書く (例: 「意思決定: なし (人が予測を見て決める)」. 「意思決定: 意思決定しない」では, 何も決めないのか誰が決めるのか分からないため). 使い道を答えていなければ括弧を付けない. 段に分けた問題の最後でない段は, 使い道によらず「意思決定: なし (予測を次の段に渡す)」とする (出力は次の段が使うため). 学習のスクリプトの雛形は, 評価の説明と, notes や例外のうち画面に出る文を対象にし, print のログは対象にしない. `rank_width.py` と `table_width.py` はアプリが呼ぶので, 画面に出る文を全て対象にし, 雛形のコピーも同じ文にする. 評価の説明 (`evaluations/*.json` の `description`) のように ML-Dashboard や ML-Provide の画面に出る文は対象にし, 「、」「。」にして「。」で閉じる

| 問いの種類 (`kind`) | 答えの形 |
| --- | --- |
| `text` | 文 |
| `number` | 数 |
| `numbers` | 数の並び (学ぶ分位点の水準. 数の並びか, カンマで区切った数の文字列で答える) |
| `choice` | 決まった選択肢の 1 つ (`choices` に値と説明. 今の答え (役割, 正解の種類, タスク) に合うものだけ. バックテストで数える量は, 答えた意思決定の型の量だけ. 選択肢が `when` を持てば, 問いの `when` と同じ条件を満たすものだけ) |
| `boolean` | はいかいいえ |
| `column` | データの列の名前の 1 つ (`information.columns` から) |
| `columns` | データの列の名前の並び |
| `list` | 文の並び |
| `levers` | 要因と打ち手の並び (`decomposition`) |
| `decision` | 意思決定の型と損得と制約 (ML-Inference の形). `choices` は型ごとに名前と欄 (`fields`: `key`, `label`, `required`, 数の並びで書く欄は `list: true`, 選んで書く欄は `choices` と選ばないときの意味 `unset`, 他の欄の値で必要かが決まる欄は `when`) があり, 画面はこれだけで描く |
| `baseline` | 今のやり方をデータで書いたもの (`type` と `periods` か `column`. 下の「今のやり方をデータで書く」). `choices` は書き方の種類 (`BASELINE_TYPES`. 値, 説明, 欄 `fields`) のうち, 答えた意思決定の型に使えるものだけ (k 期前と平均は量を決めると意思決定しないだけ) |
| `links` | 段のつなぎ (`part`, `output`, `column` の辞書の並び. 段に分けた問題の 2 段目から. 5 の節の「段に分けた問題」) |
| `source` | データの場所 (絶対パス. `~` は展開する). 画面はファイルを選ばせて `attach_data` で入れる (`answer` で場所だけを答えると, 読み方と列の名前は入らない) |

- 各問いは `id` (項目の場所), `section` (1 から 10), `title` (問い), `help` (なぜ問うか, 例), `required`, `kind`, `multiline`, `ask` がある. `when` (条件の並び. 全てを満たすときに必要. 条件は, 項目の値が等しい `equals`, 並びに入る `in`, 答えたか `filled`, 中の条件のどれかを満たす `any` (例: データの読み込みが画像, 文か音声か, 正解の種類が画像の領域か点群か), 中の条件のどれも満たさない `none`, 中の条件の全てを満たす `all` (例: 列の予測か効果の見積もりか), 入力の種類が決まるか `content` (`{"content": true}`. 5 節の「入力の種類」)) で, 今の答えのもとで必要かが決まる (機械学習を使う場合だけ, 役割ごと, 列の予測だけ, 分類だけ, 時系列の予測だけ, など)
- **欄の形** (`multiline`. 真偽値): 文の問い (`kind: text`) の答えの欄が複数行か. 名前で答える問い (人や部署 `issue.owner`, `action.who`, 方策を承認する人, 数字の名前と単位, 今の処理の名前, 指標の名前 `evaluation.name`, 環境の登録名 `env_id`, 安全の違反の信号の名前 `policy.safety_key`, 当たりのクラス, 比べる相手, いつ決めるか, 決めた行動, 結論の文に使う言葉) は `false` (1 行), 他の文の問いは `true`. 文でない問いは `false`. 画面 (ML-Pathfinder) はこれで 1 行の欄と複数行の欄を出し分け, 問いの名前をコピーして持たない. 1 行の問いの答えは, `answer` が改行と続く空白を 1 つの空白にする (名前に改行が入って, config のコメントや README の箇条が崩れないように). 1 行の問いの組は `questions.ONE_LINE`
- **流れで問う** (`ask`. 真偽値): 任意の問いのうち, 飛ばすと, 使う人が気付かないまま後の結果が変わる問い. 画面 (ML-Pathfinder) は, 必須の問いと同じく上から順に「次に答える問い」として一度は出し, 「答えない」も選ばせる. 任意の問いは空のまま進めるので, 必須の問いだけを順に出すと, こうした問いを見ないまま先へ進んでしまうため. 当たるのは次の問い (組は `questions.ASKED`). 正解の列と段のつなぎを変える問い (まとめて予測する列, N 期先だけか 1〜N 期先の全てか), 意思決定に要る問い (当たりのクラス), データの分け方を変える問い (時刻の順で分ける列, 同じ相手の行をまとめる列), 予測の時点で分かる列と組で列を振り分ける問い (予測の時点では分からない列), 学習・評価で比べる相手を決める問い (時系列の予測の, 今のやり方をデータで書く問い `action.current`). 当たりのクラスは, 7 の意思決定に「対象を選ぶ」「振り分ける」以外 (行動を決めない) と既に答えたときだけ問わない (問いの `ask_when`. 条件の書き方は `when` と同じ. `questions` は条件を満たすときだけ `ask` を真にして返す). 行動を決めない分類では, 学習が書く見逃しと空振りの表が出ないだけのため. 7 の節は 5 の節より後に答えるので, 7 にまだ答えていなければ問う (要らなければ画面で「答えない」を選べる). 7 で答えるまで問わないと, 上から順に答えたときに, 後で「振り分ける」と答えても 5 の節の当たりのクラスに戻らないため. 時刻の順で分ける列 (分類と回帰) と同じ相手の行をまとめる列 (列の予測) は, 表の列のあるデータなら問う. 過去から先を当てる使い方か, 1 人に何行もあるデータかは, 他の答えからは分からず, 飛ばすと確認が甘くなったことに気付けないため. 画像, 文, 音声, 点群のファイルを読むデータ (`data.loader` が `CONTENT_LOADERS` のもの) では問わない (問いの `ask_when`). 選べるのはファイルの一覧の列 (パスや大きさ) だけで, 相手や時刻を表す列が無いため. 問い自体は残すので, 1 件の単位が「まとまり」の確認からは答えられる. 予測の時点では分からない列は, 分かる列を問うとき (画像や文書のデータでないとき) だけ問う (問いの `ask_when`). 飛ばすと, 分かる列に入れなかった列が決めていない列になり, 流れに沿って答え終えても, 最後の確認で見直しになるため. 今のやり方をデータで書く問いは, 時系列の予測 (`ml.parts.<番号>.task` が `forecasting`) のときだけ問う (問いの `ask_when`). 答えないと, 学習・評価は学習用のデータから作った, 常に同じ値を返すモデルとだけ比べ, 判定は「比べる相手を上回りました」と出る. 5 の節で「3 日後も前の日と同じ」のように比べる相手を書いた人が, その相手に勝ったと誤解するため. これは ML-Studio の DESIGN の R32 の「既定で済むかが問題によるもの」に当たる. 時系列の予測では k 期前と直前の k 期の平均をデータから作れるので, 既定の相手では済まない. 他のタスクでは, 今のやり方を書けるかがデータの列によるので, これまでどおり流れで問わない. 段に分けた問題の最後でない段の比べる相手 (`ml.parts.<番号>.current`) は, 段を取り出した問題の `action.current` の印をそのまま使うので, `ASKED` には `action.current` だけを書く. 問いの説明の頭には, 5 の節で答えた「機械学習を使わない比べる相手」をデータの上の決まりで書く問いであることと, 答えないと何と比べるかを書く. 使ってはいけない列は流れで問わない. 分からない列で残りの列を振り分け終えることが多く, 問う回数を増やさないため. 他の問いを出すかどうかにしか関わらない任意の問い (ガードレール指標の名前, 方策か, 結果の集め方, 記録で変えたもの, 表示だけのフラグの列, 出力を誰が使うか) は含めない. 飛ばしても後の問いが出ないだけで, 間違った結果にはならないため. 問う回数を増やすと, 問いが多くて頭に入らなくなる. 必須の問いと段に分けた問題だけの問い (段の名前, つなぎ, 最終の答えを決める段) は `false`
- 不要になった問いの古い答え (タスクを回帰に変えた後の時刻の列など) は, ファイルには残すが, 確認, 受け渡し, 要約, 雛形では使わない
- **成功の基準** (`verification.success`. 9 で問う): 機械学習を使うときに必須. 課題の指標で書く. 要約の文と ML-Provide の結果の画面に出る. 効果をどう確かめるか (期間, まとまり, 試す場所) は問わない. 後の段階がその答えを読まないため (学習・評価と推論の段階は, データの分け方とバックテストを他の答えから決める)
- **バックテストで数える量** (`issue.guard.counted`. 7 で問う): ガードレール指標が, 推論の段階のバックテストで数えられる量のどれに当たるか. 選択肢は, 答えた意思決定の型の量 (`GUARD_COUNTS` の名前を値, 説明を言葉) と「指さない」(`none`). ガードレール指標を書いた列の予測で, 意思決定の型が `quantity`, `select`, `triage` のときだけ問う (効果を確率の差 `uplift` で渡した対象を選ぶ型は, ML-Inference がたどり直さないので問わない). 答えは任意. 割合の量 (名前が `_rate` で終わる. 0 から 1) を指すなら守る線も 0 から 1 で書く (5 % なら 0.05) ことを, 問いの説明と守る線の問いの説明で, 単位は空か「割合 (0 から 1)」にすることを単位の問いの説明で案内する. 問いの説明では, バックテストを「過去のデータで, 予測から決めた行動をなぞり直すこと」と一言で書く
- `answer(problem, id, value)` は, 答えの形を確かめて問題の設定に入れ, 新しい問題の設定を返す (元は変えない). 形のエラーは `ValueError`. 空 (None や空の文字列) は答えを消し, 空になった親の項目も消す. 文の答えは, 行ごとに続く空白を 1 つにし, 改行は残す (続く空の行は 1 つに)
- 損得の値は数か列の名前. 数として読める文字列 (`1e3`, `+5`, 桁区切りの `1,200`) は数にし, 数に見えて読めない文字列 (`1,2,3`, `-`) と無限大, 非数はエラー. それ以外の文字列は行ごとの値の列の名前で, 使えるデータの列にあるかを確認で見る
- 列の名前は, 利用者が選んだデータのファイルから `read_columns(path)` で読む (csv と tsv は 1 行目だけで, UTF-8 で読めなければ Shift_JIS. parquet は形の情報だけ (pyarrow が必須). Excel は openpyxl が必須). 同じ名前の列と空のファイルはエラー
- **手引きの表** (`question_table()`): 使う人向けの手引き (ML-Studio の文書) に載せる「キー, 問い, 選べる値」の表を, 問いの並びから作る. 行ごとに, キー (`key`), 節の番号と名前 (`section`, `section_title`), 問いの題 (`title`), 問いの種類 (`kind`), 必須か (`required`. 今の答えのもとで要るときの必須), 選べる値 (`choices`. `value` と `label` の並び) を持つ. 選べる値は, 選ぶ問いの選択肢 (今の答えで絞る前の全て), はいかいいえの問いの `true` と `false`, 段の型 (`PART_TYPES` と `manual`), 意思決定の型, 今のやり方の書き方で, 他の問いは空. 段の問いのキーは段の番号を伏せて `ml.parts.N.<名前>` にする. 問いの並び (`QUESTIONS`) の順に, 段の型の行 (`ml.parts.N.type`. 問いでなく画面では型のカードで選ぶが, ファイルに書けるので載せる) と, 段に分けた問題だけの問い (段の名前, つなぎ, 最後でない段の比べる相手, 最終の答えを決める段) を後ろに足す. 手引きは表を手で写さず, この関数の結果と合っているかを確かめる

## 7. データからの候補

課題, 指標, 分解, 決めること (1 から 4) はデータ無しで答える. 手元のデータから考え始めると, 技術の側から組み立てて「このデータで何が予測できるか」になりやすいため. データは 5 (機械学習の役割) で入れ, 後の問いの答えの候補と確認に使う. 手元のデータが課題に必要なデータとは限らない (まずデータを集める, という結論もありうる).

- `attach_data(problem, path)` は, ML-EDA の `load_data` でデータを読み, 読めた種類と設定 (`Data.source` の `loader` と `options`. 時刻の列は除く), ファイルの大きさと更新の時刻, 場所と, 文の列 (`text_columns`. 5 節の「入力の種類」) を `data` に, 列の名前を `information.columns` に入れた新しい問題の設定を返す. コピー先 (`copy_to`) を渡さなければデータはコピーしない (コピーの仕方は下)
- **読み方の設定**: `attach_data(problem, path, options=...)` は, ML-EDA の推定の外れるファイルのために, 読み方の設定 (`{"sep": ";"}`, `{"encoding": "cp932"}`, `{"sheet": "売上"}` など) を ML-EDA の `load_data` にそのまま渡し, 読めた `Data.source` の `options` として `data.options` に残す (`recipe_from`, 受け渡し, `inspect_data`, 雛形はその読み方で読む). 設定の名前と値はこのライブラリではコピーして持たない. ML-EDA の `load_data` は知らない名前を黙って無視するので, 読めた読み込みの設定の名前 (ML-EDA の `describe_loaders` の `options`) に無い名前は, 使える名前を添えてエラー (`ValueError`) にする. 表の読み込みの文の列 (`text_column`) は ML-EDA の一覧に無いので, 今は `attach_data` では渡せない. 値は ML-EDA が読むときに確かめる. 時刻の列 (`time_column`) は問いで答えるのでエラー. 辞書でないか, 問題の設定のファイルに書けない値もエラー. ファイルの組のデータセットには渡せない. 渡さなければ ML-EDA の推定のまま読む (入れ直すと前の読み方は残らない)
- 時刻の列は読み方に持たず, 読むたびに答え (`ml.time_column`) から付ける. まず ML-EDA の推定で読み (系列を分ける列も推定される), 推定した時刻の列が答えと違うときだけ, 答えた列を日時の列に指定して読み直す (店と品のように系列を分ける列が複数あると推定できないため). 答えた列がデータに無ければ指定せずに読み, 確認で通知する
- `inspect_data(problem)` は, 入れたデータを同じ読み方で読み直し, ML-EDA の `profile` (目的変数を答えていればそれとの関係も) から次を返す. 重いので `check` とは分け, 画面は必要なときに呼ぶ
    - 概要: 行の数, 列の数, 種類 (表か時系列), 時刻の範囲と間隔
    - 概要には, ML-EDA が大きなデータを見本の行で分析したか (`sampled`) も入れる (読み込みは全体)
    - 答えの候補 (問いの識別子ごとの値の並びと理由. 押せば答えになる値だけ): 目的変数 (答えたタスクに合う型. 回帰と予測は数, 分類は種類の少ない列. ID のような列, 定数の列, 時刻と系列の列は除く), まとめて予測する列 (回帰と時系列の予測で, 数の列. 目的変数, ID のような列, 定数の列, 時刻と系列の列は除く), タスク (まだ答えていなければ, 目的変数の型と時系列か), 当たりのクラス (分類の目的変数の全ての値), 時刻の列 (日時の列. 理由に出す名前の持ち主は ML-EDA の `OPTION_NAMES` の `time_column` で, ML-Quest はコピーの `TIME_COLUMN_NAME` を持ち, ML-EDA を入れた環境のテストで同じことを確かめる), 系列を分ける列 (数でない列のうち, 同じ時刻に複数の値が並び, 時刻と組にするとほとんど重ならない列), 使ってはいけない列 (ID のような列. `id_like`. 画像, 文, 音声, 点群のファイルの読み込みでは, ML-EDA がファイル一覧の列に気付きを出さないため, 候補には出ない)
    - 確認 (`check` と同じ形): データが少ない (100 未満. 表と時系列は行, 画像, 文, 点群, 撮影, 音声は 1 行が 1 件なので件で数える), 入れた後にファイルが変わった, 使えるデータの列とデータの列が違う, 答えた時刻の列や目的変数がデータに無い, 当たりのクラスがデータの値に無い (全ての値で. 1 と 1.0 は同じ), 分類で答える意思決定 (対象を選ぶ, 振り分ける) の目的変数の値が 2 種類でない (`error`. 推論の段階の ML-Inference はこれらの意思決定を 2 クラスの分類の推論パッケージにだけ使い, 学習を終えて推論パッケージを作るまで分からないため. 意思決定しない場合は推論の段階に渡らないので見ない. 他のデータの確認の `error` と同じく, 雛形は「それでも書き出す」と指定すれば (`accept_errors`) 書き出せる. 11 節の「残っている直すところ」. データを入れない場合は推論パッケージを作るまで分からない), 答えたタスクと目的変数の型の食い違い (通知), 漏れの疑い (目的変数とほぼ同じ動きの列. ML-EDA の `target_leak`. 予測の時点で分かるなら使ってよいので, 値は入れさせず確かめてもらう), 何期先までがデータの期間に比べて長い (データの間隔で数えた目安), データが読めない. ML-EDA の気付きは問題の設定に関わるもの (目的変数の欠損, クラスの偏り, 多い欠損, 重複, 時刻の間隔) だけを重さのまま添える
- 手元のデータ (`data`) が辞書でないか, データの場所 (`data.source`) か元の場所 (`data.origin`) が文字でなければ (手で書いたファイルで文字, 数, 真偽値, 並びになった場合), `inspect_data` は読まずに, その項目の場所の `error` だけを確認に返す (`open_errors` も同じエラーを返す). `inspect_key` と `data_location` は文字でない場所を無いものとして扱う. 受け渡し, レシピの下書き, 雛形の書き出しは, 確認の形のエラー (雛形を組めない `error`) で止まる (Python の型の例外にしない)
- 受け渡しのデータの分析の値に, データの場所と読み方 (`source`) を入れる (全体のシステムでは ML-Fathom が同じ読み方で開く想定)
- **ファイルの組のデータセット (バージョン 2 とバージョン 3)**: ML-EDA がバージョン 2 かバージョン 3 (`dataset.yaml` の `format_version` が 2 か 3. 画像と領域の対, 撮影と点群の対. バージョン 3 は書き出しで1 件ごとの前処理をかけ, 項目の `steps` に残したもの) で書き出したディレクトリも入れられる (ファイルの組の正解は表の列でないため, データの分析の段階で書き出したものをそのまま入れる). `attach_data` は `dataset.yaml` があるディレクトリを ML-EDA の `load_items` で読めるかを確かめ, 読み方を `loader: items` にする (列の名前は入れず, 前の列の答えも変えない. ファイルの組の役割は使えるデータの列を問わない). コピーの仕方は他のデータと同じ. `inspect_data` は概要 (`overview`) を空にし, バージョン, 件数, 分割, 正解の種類と出どころ, バージョン 3 なら項目ごとの1 件ごとの前処理 (`image: resize (width 64, height 64)` など) を `info` で, 役割と正解の種類が問題の設定と違えば `error` で (`items_message`. 雛形の書き出しと同じ決まり. 列の予測に入れた場合も, 列の予測には使えないと `error` で), 検証用の分割が無ければ `warning` で返す. 答えの候補は出さず, 入れた後にファイルが変わったかも見ない (書き出し直したら入れ直す). バージョン 1 のデータセット (`dataset.yaml` のバージョン 1) は ML-EDA の読み込みに任せる. バージョン 2 とバージョン 3 は同じに扱う (バージョン 3 のファイルは手順をかけた後なので, 学習で読むのはバージョン 2 と同じ. 手順は推論の段階が新しい 1 件にかける). 読めるバージョンの組 (`ITEMS_VERSIONS`) は ML-EDA の `ITEMS_FORMAT_VERSIONS` と同じ値をコピーして持つ (ML-EDA を入れなくてもバージョンを確かめられるように). それより新しいバージョンは「この ML-Quest では読めません」で止める
- データはコピーして持つ. `attach_data(problem, path, copy_to=...)` は, コピー先を渡すとファイル (かディレクトリ) をコピーし, `data.source` をコピーした場所, `data.origin` を元の場所にする. 画面は問題の設定ごとの保存場所にコピーする. `make_project` は, データを入れていればプロジェクトの `data/` にコピーし, プロジェクトの問題の設定の `data.source` をそこにする (学習のプロジェクトだけで, データの分析から学習までをやり直せるように). コピーも上書きの確認の対象. コピー先が相対パスか元のディレクトリの中ならエラー. 元の場所は `..` などを正規化してからコピーし, コピーがコピー先の外に出ないことを確かめる. `attach_data` は入れるたびにコピー先の中の別のサブディレクトリにコピーする (入れ直したファイルが読めなくても今のコピーが残る). 同じ元のファイル (`data.origin` が同じ) で大きさと更新の時刻 (ナノ秒) が変わっていなければ今のコピーを使う. 古いコピーは `prune_copies(コピー先, 今の場所)` で片付ける (画面は保存の後に呼ぶ). コピーする前に, ML-EDA の `detect` で読める読み込みがあるかを確かめ, 無ければコピーせずに ML-EDA の `load_data` の読めない理由と直し方の文で止める (大きな圧縮ファイルなどを, コピーし終えるまで待ってから読めないと分かることを避けるため. ファイルの組のデータセットと, コピー先が元のディレクトリの中の場合は除く). 次に空きを確かめ, 一時の名前にコピーしてから置き換え, 失敗したら一時のコピーを消す. ディレクトリの中のリンクは指す先をコピーする (元から独立). 古いコピーの片付けは attach_data が作った名前 (12 桁の 16 進. その形の正規表現を公開の `COPY_NAME` で返す. 画面 (ML-Pathfinder) が保存場所を自分で片付けるときも, 同じ形だけをコピーとみなすため) のサブディレクトリだけで, コピー先に置いた他のファイルは消さない. コピー先そのものはデータにできない. コピー先の中のファイルを入れた場合, 元の場所は前と同じ場所のときだけ引き継ぐ. 読めなければ新しいコピーを消す. コピーが消えた場合 (保存場所の問題の設定を消したなど), 受け渡し, 分析, 雛形は `data.origin` を使う (`data_location`)

### 今のやり方をデータで書く

指標の今の値に根拠を持たせるため, 今のやり方 (1 の「今はどうしていますか」) をデータの上で書き表す問い (`action.current`. 7 の損得と制約の後) を置く. 答えの形は種類ごと.

| 種類 (`type`) | 意味 | 使える行動の型 |
| --- | --- | --- |
| `lag` | k 期前の目的の値と同じ (例: 前の週の同じ曜日と同じ数. `periods: 7`) | 量を決める, 意思決定しない |
| `mean` | 直前の k 期の目的の値の平均 | 量を決める, 意思決定しない |
| `column` | データの列に今のやり方の値がある (量なら置いた量, 選ぶと振り分けなら行動したか) | 量を決める, 対象を選ぶ, 振り分ける |

- k 期前と平均は, ML-EDA の時刻でずらす手順 (`lag` の `time` と `freq`) と同じ扱いで数える (1 期はデータの時刻の間隔. 休みで日が飛んでも暦の k 期前. 系列を分ける列があれば系列ごと). 時刻の列が無ければ求めず, 今のやり方の値の列で書くよう伝える. 平均は窓に値が 1 つでもあれば求める (ML-EDA と同じ)
- 損得の値か今のやり方が欠損のある行は除く. 行動したかの列は, 数は 0 より大きいか, 文字は yes や はい などで読み, 読めない値は除く
- `inspect_data` は, データの上で今のやり方の実際の損 (量と振り分け) を, 問題の設定の損得で求め, データの期間 (時刻の列があれば日数と 30 日あたり. 1 日に満たなければ 30 日あたりは出さない) とともに返す. 指標の単位がお金 (円) か, まだ書いていなければ, 指標の今の値の候補 (`issue.kpi.current`) にも出す. 対象を選ぶ行動の得は求めない (行動した行の結果は行動の後の値で, 行動しなかった場合が分からないため. 試して確かめる). 意思決定しない予測は損得が無いので損を求めず, 学習の結果と比べる相手にだけ使う (複数の値をまとめて予測するには意思決定しないことが要るので, そのときも比べる相手を書けるように). 求められない場合は理由を通知する
- 段に分けた問題の最後でない段は, 段の比べる相手 (`ml.parts.<番号>.current`. 5 の節の「段に分けた問題」) を同じ形で書く. `part_problem` がそれを `action.current` に置くので, データの候補と雛形の比べは段が 1 つの問題と同じに数える

### 損得の値の幅

損得と制約の値は利用者が見積もるしかないので, 値の不確かさが結論にどれだけ影響するかを見てから決められるようにする. `decision_sensitivity(problem, ranges, points=5)` は, 項目ごとの幅 (`{"under_cost": [100, 300]}` のように下と上の 2 つの数) を受け取り, 幅の中の等しい間隔の点 (両端を含む `points` 個. 点の数は 2 から 21 (多すぎる点で重いデータの損を何度も求めないように). 件数の項目は整数に丸め, 重なりは除く) で結論を求めて返す. 値は 1 つずつ変え, 他の値は問題の設定のまま (どの値が決め手かを, 項目ごとの振れ幅で比べられるように).

| 型 | 幅を渡せる項目 (`SENSITIVITY_FIELDS`) | 決め方の値 (`rule`) | 件数の上限 (`limit`) | データの上の損 (`loss`) |
| --- | --- | --- | --- | --- |
| 量を決める | `under_cost`, `over_cost` | 置く分位点の水準 under / (under + over) (丸めない値. ML-Inference は百分位に丸めて使う) | 無し | 今のやり方 (`current`) |
| 対象を選ぶ | `value`, `cost`, `effect`, `budget`, `budget_cost` | 得になる当たりの確率の下限 cost / (value × effect). 確率の差 (`uplift`) では得になる確率の差の大きさの下限 cost / value | `budget`. 費用の上限は 費用の上限 / 費用 の切り捨て | 求めない |
| 振り分ける | `miss_cost`, `false_alarm_cost`, `capacity` | 回す確率のしきい値 false_alarm / (miss + false_alarm) | `capacity` | 今のやり方, どれも回さない (`none`), 全てを回す (`all`) |

- 決め方の値は, 10 節の「意思決定の当てはめ方」の境目 (`decision_threshold`) の値. 境目が決まらない (列で書いた値がある, 割る数が 0) 点は `None`
- 決め方の式は ML-Inference の意思決定の型と同じ. 対象を選ぶ型は, 下限が 1 以上なら確率 (確率の差の大きさ) が 1 でも得にならないので, どの対象も選ばない (`acts` が `False`)
- データの上の損は, 今のやり方をデータで書き (`action.current`), データ (ファイルの組のデータセットの他) を入れた場合に, 7 節の今のやり方の損と同じ行と同じ式で求める (今の値の損は `inspect_data` の今のやり方の損と同じ). 振り分けは, 予測の不要な素朴なやり方 (ML-Inference の比べと同じ「どれも回さない」と「全てを回す」) の損も同じ行で求め, 最も損の小さいやり方 (`best`) とその名前 (`best_label`. 今のやり方, どれも回さない, 全てを回す. 使う側が名前をコピーして持たずに済むように) を返す (今のやり方との差と, 値によってどちらが良いかが入れ替わるかを見られるように). 損が同じなら, 今のやり方, どれも回さない, 全てを回すの順で先のものを返す. 時刻の列があれば 30 日あたり (`per_30_days`) も返す. 振り分けで当たりのクラスが決まっていない場合と, 損得の値の列がデータに無い場合は, 損を求めず理由を通知する. 対象を選ぶ型の得は求めない (7 節と同じ理由)
- 行動の件数と量そのものは予測 (確率や予測誤差) が無いと求まらないので, 求めない. モデルと今のやり方の差は, 学習の後に推論の段階のバックテストで確かめると通知する (`notes`)
- 返すのは, 型 (`type`), 決め方の値の名前 (`rule`), 今の値での結論 (`base`), 項目ごとの結果 (`fields`. 項目 `field`, 名前 `label`, 値ごとの結論 `points`, 決め方の値と今のやり方の損の振れ幅 `swing`, 変わり方の文 `sentence`), 損を求めた行の数と日数 (`data`), 通知 (`notes`. 損を求めない理由, 列で書いた値があって決め方の値を求めない理由など)
- 意思決定が無いか意思決定しない場合, 損得と制約の確認に `error` がある場合, 幅を渡せない項目 (今ある量と量の刻みは予測が無いと結論が変わらない), 列で書いた項目 (行ごとの値), 2 つの数でない幅, 下が上より大きい幅, 問題の設定の確認と同じ範囲の外の端, 件数の上限と費用の上限の両方, 2 から 21 の外の点の数はエラー (`ValueError`). エラーメッセージの項目は, 問題の設定の問いの日本語の名前にキーを括弧で添える (例: `余ったときの損 (over_cost) の幅は, 下を上以下にしてください`. 画面がそのまま出せるように)
- データを読むので重い. 画面は値を決める手伝いを開いたときに呼ぶ

## 8. 後続の段階との受け渡しと反映

全体のシステムでは, データの分析の段階 (ML-Fathom) が問題の設定のデータを開くとき, 目的変数, タスク, 分割, 除く列を決めた状態で始め, そこで変えた選び方は問題の設定に反映する. つなぐための部品はこのライブラリに置き, データの分析の段階 (ML-Fathom) の「この問題から始める」が使う.

- `recipe_from(problem)` は, データの読み方 (場所, 読み込みの種類と設定, 時刻の列) と, ML-EDA のレシピの雛形を返す. 止まるのは雛形を組めない確認の `error` だけで (雛形の書き出しと同じ. 11 節の「残っている直すところ」), 組める `error` は通知 (`notes`) に出す (「それでも書き出す」で書き出したプロジェクトから, データの分析の段階へ進めるように). 雛形は, 受け渡しの値から, 目的変数 (`targets` があれば正解の列の並びも `targets` に書き, 過去の値の手順はその全ての列の過去の値を作る), タスク, 除く列の `drop_columns` の手順, 時系列なら系列ごとの過去の値の手順 (`lags` は決める時点で分かる最も新しい期. 時刻の間隔 (`data.interval_seconds`. データを入れたときに求める) が分かれば `time` と `freq` で時刻でずらし, 分からなければ行でずらして通知する) と, その後に正解を先へずらす手順 (ML-EDA の `lead`. `horizon` 期先の値で目的変数を置き換え, 1 行を「決める時点までの値から horizon 期先の値を当てる」形にする. `by` は系列を分ける列, `time` と `freq` は過去の値の手順と同じ. `mode` は `horizon_mode` が `range` のときだけ `range` を書く. 他は書かない (ML-EDA の既定の `point`)) と, 過去の値の無い最初の行を削除する手順 (`drop_missing`. 学習に使う列に欠損を残さないため), タスクが分類, 回帰, 時系列の予測なら最後に数の列を標準化する手順 (`standardize`, `columns: auto`. ML-EDA は目的変数を選ばない. 海面気圧のように桁の大きい列をそのまま入れると, 雛形のモデルがうまく学習できないため), 分割 (時系列は時刻の順, 相手をまとめる列があれば相手ごと, 分類は層別, 他は無作為. 相手の列は時刻の順でも `split.column` に書く). 時系列の予測でない分類と回帰では, 時刻の順で分けて確認する列を `split.time` に書く (ML-EDA の「時刻の列」). 時系列として読まない読み方 (要旨を文として読むなど) でも時刻の順に分けられるようにするため. 反映したレシピの `split.column` と `ml.group_column` が違えば, 反映の食い違いと `recipe_from` の通知に出す. 前処理の残りの手順 (欠損, ワンホットなど) はデータの分析の段階で足す. 反映したレシピがあれば (`data.recipe`), それを返す (往復で同じになる)
- 列の予測で, 勧める同梱の例 (`column_model_example` に入力の種類を渡した値) に合う既製のモデルの手順があれば, `recipe_from` の下書きは 1 件ごとの前処理 (`item_steps`) にその手順を入れる. 例ごとの手順は `handoff.py` の `EXAMPLE_ITEM_STEPS` に置き, 勧める例の表と同じ所で持つ. 今は音声の分類を既製の重みを元に学ぶときの `pretrained_audio_classifier` だけで, 手順は `resample` (`rate: 16000`), `mix_channels` (`channels: 1`), `pretrained_feature_extractor` (`model: openai/whisper-tiny`) の順. 周波数は Whisper が学んだ 16 kHz にする. ML-EDA は特徴の抽出の前に `resample` を置く決まりで, feature extractor は 1 チャンネルの音声だけを受けるため, この 2 つを前に置く. 版は書かず, ML-EDA が当てはめるときにハッシュに固定する. モデルは使う人がデータの分析の段階で替えられる. 手順を下書きに入れるのは, 前処理がデータセットを書き出す前に決まり, 後ろの段階の定義に合わせると書き出し直すことになるため (ML-Studio の docs/DESIGN.md の R36)
- `recipe_from` の通知の文で勧める手順は, ML-Fathom の画面と同じ日本語の名前で書く (`drop_columns` は「列の削除」, `one_hot` は「ワンホットエンコード」, `resize` は「画像のリサイズ」). ユーザーはこの通知をデータの分析の画面で読み, その名前で手順の一覧を探すためである. なお, この文書では手順を op の名前のまま書く
- `apply_recipe(problem, recipe)` は, データの分析の段階で決めたレシピを問題の設定に反映する. 自動で反映するのは目的変数とタスクだけ (新しい目的変数は列の使い方から外し, 元の目的変数は決め直すよう伝える). 列の使い方は方針なので黙って変えない: 使ってはいけない列をレシピが使っていれば食い違い (`error`), 分からない列をレシピが使っていれば, 分かる列に移すかレシピで削除するかを利用者が選ぶ問い (`choices`) にする (自動にできない判断は選ばせる). 分かる列を答えたのに使ってよいか決めていない列 (`warning` の確認と同じ列. 相手をまとめる列は分割に使うので除く) をレシピが使っている場合も同じ問いにする. 段に分けた問題では, 選んだ段の列の使い方で見る. レシピの過去の値が決める時点で分からない期から始まる場合と, 時系列の予測か時刻の順で分けて確かめる列を書いた場合に, 分割が時刻の順を守らない場合も食い違い (`warning`. 時刻の順を守るのは `time` と, ML-EDA のグループと時刻の組 `group_time`). `group_time` のときは, 後から現れた相手を検証用とテスト用にするが相手の中の行の時刻は分割をまたいで重なりうることを `info` で通知する. 相手をまとめる分割 (`group`, `group_time`, `stratified_group`) で `split.column` が無い場合と, グループの層化 (`stratified_group`) を回帰か時系列の予測で使う場合は食い違い (`error`. ML-EDA が書き出しでエラーにするため). 目的変数を削除する手順はエラー. 目的変数を変えたレシピが前の目的変数を使っていれば, 分かる列にするか削除するかを選ぶ問いにする (黙って特徴にしない). 削除すると選んだ列は, 過去の値の手順の他の手順 (ワンホット, 欠損の埋めなど) の対象から外し (対象が無くなった手順は除く), レシピの最後の削除する手順で元の列を削除する (過去の値は決める時点で分かるので残す. 前の手順がその列を使っても失敗しないように). 前の目的変数の問いは削除するを先に出す (予測したい値そのものは, ふつう予測の時点で分からない). レシピそのものは `data.recipe` に持つ. 返すのは反映した問題の設定, 変えた点の文, 食い違い, 選ぶ問い
- **方策** (「効果を見積もる」の役割で方策): 行動の結果を環境とのやり取りで集めるので, データの分析の段階を通らない. `recipe_from` と `apply_recipe` は「データの分析の段階 (レシピ) を通りません」のエラー
- **正解が文の問題** (「予測する」か「生成する」で正解の種類が文. `is_text_target`): 書き出せる雛形があるか (型 `assembly` か) を問わず, `recipe_from` と `apply_recipe` が受ける. 正解の文の手順はデータの分析の段階で組むので, 問題の設定が途中でも始められるようにするため. `recipe_from` は他の役割と違い, 骨組みを組めない確認の `error` でも止めずに全て通知にする (止まるのは機械学習を使わない場合と段の選び方のエラーだけ). 問題の設定のファイルの書き方の崩れは, 文が問いの id を含むので, 「問題の設定のファイルで「<問いの題>」の答えの書き方が崩れています。」に言い換える (問いに当たらない場所は, ファイルを開き直すよう伝える文). 雛形は `{format_version: 1, target: <正解の文の列>, task: none, steps: [...], split: {method: random, valid: 0.15, test: 0.15, seed: 0}}` で, 正解の文の列は受け渡しの目的変数 (音声から文を出す組で答えた `target.column`) があるときだけ書き, 無ければ選ぶよう通知する. 手順は除く列の `drop_columns` だけ. 正解の文の手順 (`target_steps` の `pretrained_tokenizer`) は, 書き出せる雛形の組 (音声から文を出す) だけ下書きに入れ (勧める例の 1 件ごとの前処理と同じ `openai/whisper-tiny`), 他は入れずに足すよう通知する. 反映したレシピがあればそれを返す. `apply_recipe` はレシピを `data.recipe` に持つ. 正解の文の列は, 問題が目的変数を問うとき (音声から文を出す組) だけ `target.column` に反映し, 列の使い方から外す. 他の答えは変えず, 選ぶ問いは出さない. 食い違い: 正解の文の列が無い, レシピが正解の文の列を削除するか使ってはいけない列を使う (列の予測と同じ文), 正解の文の列がデータの読み込みが役割を付けた列 (ML-EDA の `Data.roles`. 音声のファイルの場所の列など. 同じデータは読み直さない), タスクが `none` でない (どれも `error`), 正解の文の手順が無い, 検証用の分割が無い (どれも `warning`). 画像か表の生成の反映も, 目的変数の削除と使ってはいけない列の食い違いを列の予測と同じ文で出す
- **画像の生成** (「生成する」の役割で正解の種類が画像): 雛形は条件の無い生成なので, `recipe_from` の雛形は `{format_version: 1, task: none, steps: [], split: {method: random, valid: 0.15, test: 0.15, seed: 0}}` (ML-EDA は `task: none` と目的変数の無いレシピで, 画像だけのデータセットを書く) と, 大きさがそろわなければ1 件ごとの前処理に `resize` を足すよう案内する通知. 反映したレシピがあればそれを返す. `apply_recipe` はレシピを `data.recipe` に持ち, 他の答えは変えない (選ぶ問いは出さない). タスクが `classification` なら, 目的変数のクラスが生成の条件になる (下の「画像の生成の雛形」の「条件」). タスクが `regression` なら, 値は条件にせず条件の無い生成で学ぶことを食い違い (`warning`) で伝える. タスクが `none`, `classification`, `regression` の他なら食い違い (`error`). 雛形のレシピは `task: none` のままで, 通知の文に「クラスを指定して作るなら, クラスを目的変数にしてタスクを classification にする」と書く. 検証用の分割が無ければ食い違い (`warning`. 雛形の学習が止まるため)
- **表の生成** (「生成する」の役割で正解の種類が表): 画像の生成と同じ雛形 (`task: none`, 手順は空, 無作為の分割) と, 書き出した列を全て作るので ID のような列と作らない列は `drop_columns` で削除し, 欠損は `impute` か `drop_missing` で無くすよう案内する通知 (標準化とワンホットは雛形がするので足さない). 反映は画像の生成と同じ
- `resolve_choice(problem, column, option)` は選ぶ問いに答える (`known` で分かる列に移す, `drop` で反映したレシピの削除する列に足す)

### ファイルの組の役割 (「予測する」の役割で, 画像の領域と点群)

正解が表の列でないので, レシピの代わりに ML-EDA のファイルの組の書き出し (`export_image_masks`, `export_capture_clouds`) の設定を下書きし, 反映する. 設定の形は次のとおり (名前は ML-EDA の引数にそろえる).

| キー | 中身 |
| --- | --- |
| `function` | `export_image_masks` (画像の領域) か `export_capture_clouds` (点群) |
| `inputs`, `targets` | 入力のディレクトリ (画像か撮影) と正解のディレクトリ (領域か点群). 分からなければ `None` |
| `split` | ML-EDA の `split` (`method` は `random`, `group`, `none`. `valid`, `test`, `seed`) |
| `groups` | 件の id からグループ (同じものや現場) の辞書. 無ければ `None` |
| `origin` | 正解の出どころ (ML-EDA の `origin` の `type`, `name`, `settings`) |
| `options` | 書き出しの他の引数 (`classes`, `mask_suffix`, `cloud_units`, 1 件ごとの前処理 `item_steps`). 無ければ空 |

1 件ごとの前処理 (`options.item_steps`) は, 項目の名前から手順の並び (`{image: [{op: resize, width: 64, height: 64}]}` など. ML-EDA の `item_steps` と同じ形) の辞書. 渡すと ML-EDA は手順をかけたデータセットをバージョン 3 で書く. 問題の設定に持つのは, データの分析の段階で選んだ手順を開き直したときに埋め, 問題の設定から同じデータセットを作り直せるようにするため. 項目の名前は書き出しごとに決まる (`export_image_masks` は `image`, `export_capture_clouds` は `capture` と `cloud`. 領域の手順は ML-EDA が画像の `resize` から決めるので渡せない). 手順の名前と引数は確かめない (ML-EDA が書き出すときに確かめる. 手順の登録簿をコピーして持つと, ML-EDA で手順を足したときに食い違うため). 空の辞書と, 手順の並びが空の項目は無いものとして削除する

- `recipe_from(problem)` は, ファイルの組の役割では `recipe` を `None` にし, 設定の下書きを `export` で返す (列の予測では `export` が `None`). 書き出しは正解の種類で決める. 入力と正解のディレクトリは入れたデータの場所から埋める. 場所が入力と正解の 2 つのディレクトリ (`images` と `masks`, `captures` と `clouds`. ML-EDA の合成の見本と同じ名前) を持てばその 2 つ, 場所がその入力の名前で隣に正解の名前のディレクトリがあればその 2 つ, 他は場所を入力にし, 正解は `None` (画面で選ぶ). データを入れていないか, 入れたものがファイルの組のデータセット (バージョン 2 かバージョン 3) なら 2 つとも `None` で, 通知を出す. 1 件ごとの前処理は下書きでは空 (データの分析の段階で選ぶ). 分割は受け渡しの値 (グループがあれば `group`, 無ければ `random`) で, 割合は列の予測と同じ (検証用とテスト用 15 %. 雛形は検証用の分割が要り, テスト用があれば評価を残すため). 正解の出どころは, 正解の出どころ (`target.source`) が今の処理なら `process` と処理の名前と設定 (`{"note": ...}`), 他は `unknown` (ML-EDA の種類と 1 対 1 に当たらないため, 画面で選ぶ). 反映した設定があれば (`data.export`), それを返す (往復で同じになる). ただし反映した設定の書き出しが今の正解の種類に合わなければ使わず, 下書きを返して通知する. 反映した設定の入力か正解のディレクトリが空なら, そこだけ入れたデータの場所から下書きと同じく埋める. `attach_data` でデータの場所 (`data.source`) が変わると (同じ元の場所でも, 元が変わって新しいコピーになった場合を含む. 場所の変わらない入れ直しは除く), 反映した設定の入力と正解のディレクトリのうち, 前の場所 (コピーと元の場所) から下書きしうるもの (場所そのもの, その中と隣の `images`, `masks`, `captures`, `clouds`) を空にする (古いディレクトリが残らず, 新しい場所から埋まるように). 利用者が選んだ他のディレクトリと, 分割などの他の設定は残す
- `apply_recipe(problem, recipe)` は, ファイルの組の役割では設定を受け取り, `data.export` に持つ. 問題の設定の他の答えは変えない (列の答えが無いため). 形のエラー (知らないキー, 知らない書き出し, 辞書でない分割やグループ, 文字でないディレクトリ, 1 件ごとの前処理の形 (辞書でない, 書き出しに無い項目の名前, 手順の並びが辞書の並びでない, `op` が文字でない)) はエラーで止める. 書き出しが正解の種類に合わなければ食い違い (`error`), 検証用の分割が無ければ (`method` が `none` か `valid` が 0) 食い違い (`warning`. 雛形の学習が止まるため), 分割がグループごとでグループが無ければ食い違い (`error`). 分割のしかたが `random`, `group`, `none` のどれでもない (ML-EDA のファイルの組の書き出し (バージョン 2 とバージョン 3) の分割はこの 3 つだけで, レシピの `time`, `group_time`, `stratified` などは書けない), `valid` か `test` が 0 以上 1 未満の数でない (真偽値, 非数, 無限大も), 2 つの和が 1 以上も食い違い (`error`. 書き出しの時点で初めてエラーにならないように). 割合は ML-EDA と同じく, 書いていなければ既定 (検証用 0.2, テスト用 0) で見る (片方だけを書いても和を確かめる). 分けない (`none`) なら ML-EDA は割合を使わないので, 割合は見ない. 選ぶ問いは出さない. 返す形は列の予測と同じ
- 反映した設定は, 受け渡しのデータの分析の値 (`split`, `groups`) と, 雛形の README の書き出しの案内 (1 件ごとの前処理も) に使う. 書き出したデータセットは, ML-Fathom がプロジェクトの記録の場所 (`project.dataset`. config の `data.dataset`) に書くので, 問題の設定のデータ (`data.source`) は変えない

### クラスタリングで学習する役割

データの分析の段階 (ML-Fathom のグループ分けのタブ) は, 受け渡しの `group` (グループを作る列, 行を見分ける列, グループの数, グループの安定性の数え方. 10 節) で始め, そこで変えた選び方を問題の設定の `ml.parts.<n>.group` に反映する. 反映する先は問いの答えそのもので, 別の場所に持たない (受け渡しと雛形の config の `group` が, 反映した値をそのまま読むように). レシピの雛形と書き出しの設定は無い (`recipe_from` と `apply_recipe` はエラー).

- `apply_group(problem, group)` は, 選び方 (`group`. キーは `columns`, `id`, `k`, `stability`. 受け渡しの `group` と同じ形) を反映する. 書いたキーだけを反映し, 書かないキーは今の答えのまま. `id` の `None` は行を見分ける列を外す. クラスタリングで学習する役割でない場合, 辞書でない選び方, 知らないキー, 答えの形にすると空になるグループを作る列, グループの数か数え方 (`None`, 空の文字列, 空の要素だけの並び), 真偽値のグループの数, 問いの答えの形のエラー (`answer` が止めるもの. 使えるデータの列に無い列, 知らない数え方を含む) はエラー (`ValueError`). グループの数の整数の値の小数 (`4.0`) は整数にする
- 反映した後の問題の設定に, クラスタリングの確認 (9 節のクラスタリングの確認. 使えるデータの列, 列の名前の決まり `GROUP_TAKEN` と `GROUP_ASSIGNED`, グループを作る列と行を見分ける列の重なり, グループの数) の `error` があれば, 反映せずにエラー (`ValueError`. 文は確認の文をつなげたもの) にする. 画面で選んだ値で雛形を組めない問題の設定を作らないため. 反映する前から残っていた食い違い (使えるデータの列を答え直した後の古い名前など) も, 選び方で直さなければ止める
- 返す形はレシピの反映と同じ: 反映した問題の設定 (`problem`. バージョン 2), 変えた点の文 (`changes`. 変えた項目ごとに 1 つ. 同じ値は文にしない), 食い違い (`conflicts`) と選ぶ問い (`choices`) はいつも空 (通らない値は断り, 自動にできない判断が無いため)
- 書き出したプロジェクトの記録 (`project`) があって値を変えたら, 変えた点の文に, 書き出したプロジェクトの config の `group` は変わらないので書き出し直すよう添える (11 節の, 書き出した後の問題の設定の変更は雛形に自動で反映しない決まり). 書き出し直した config の `group` は反映した値と同じになる

### 異常の検知の役割

データの分析の段階は ML-EDA の異常の検知の表 (バージョン 1 の `task: anomaly`) を書き出す. レシピの雛形と反映は列の予測と同じ関数で, 形は次のとおり.

- `recipe_from(problem)` の雛形: `{format_version: 1, task: anomaly, target: <異常の正解の列>, id: <行の id の列>, steps: [...], split: {method: random, valid: 0.15, test: 0.15, seed: 0, unlabeled: normal}}`. 正解の列と行の id の列は答えたときだけ書き, `unlabeled` は正解の列があるときだけ書く (異常の行にだけ目印を付けた表の欠損のある行を正常と見なす). 手順は, 異常スコアに使わない列 (使えるデータの列から, 異常スコアに使う列, 正解の列, 行の id の列を除いたもの) の `drop_columns` と, `standardize` (`columns: auto`). 欠損値と種類の列は雛形が読めないので, `impute` か `drop_missing` と `one_hot` を足す通知を出す. 反映したレシピがあれば (`data.recipe`), それを返す
- `apply_recipe(problem, recipe)` はレシピを `data.recipe` に持ち, 他の答えは変えない (選ぶ問いは出さない). 食い違い: タスクが `anomaly` でない, 正解の列が答えた異常の正解の列と違う (正解の無い表に正解の列がある場合も), 行の id の列が答えた列と違う, 分割のしかたが `random` でない (ML-EDA の異常の検知は `random` だけ) (どれも `error`), 検証用の分割が無い (`warning`. オートエンコーダーは最も良いモデルを選べず止まる)
- 受け渡しのデータの分析の値 (10 節) は, 同じ雛形を画面が組むための値 (目的変数, タスク, 分割, 使う列, 除く列, 行の id の列, 正解の欠損のある行の扱い)

### 価格の最適化の役割

データの分析の段階は ML-EDA の値段を変えた記録の表 (バージョン 1 の `task: price`. 2 節) を書き出す. レシピの雛形と反映は列の予測と同じ関数で, 形は次のとおり.

- `recipe_from(problem)` の雛形: `{format_version: 1, task: price, target: <販売数の列>, price: <値段の列>, cost: <原価の列>, product: <商品の id の列>, id: <行の id の列>, steps: [...], split: {method: stratified, valid: 0.2, test: 0.2, seed: 0, unlabeled: drop}}`. 原価, 商品の id, 行の id の列は答えたときだけ書く. 分割の割合は効果の見積もりと同じ 20 % (商品ごとの利益の比べの揺れを抑えるため). 手順は, 予測に使わない列 (使えるデータの列から, 予測に使う列と 5 つの列を除いたもの) の `drop_columns` と, `standardize` (`columns: auto`. ML-EDA では値段の列も選ぶ). 欠損値と種類の列は雛形が読めないので `impute` か `drop_missing` と `one_hot` を足すことと, 売れた後に決まる列を削除することを通知に出す. 反映したレシピがあれば (`data.recipe`), それを返す
- `apply_recipe(problem, recipe)` はレシピを `data.recipe` に持ち, 他の答えは変えない (選ぶ問いは出さない). 食い違い: タスクが `price` でない, 販売数, 値段, 原価, 商品の id, 行の id の列が答えと違う, 分割のしかたが `stratified` でない (ML-EDA の価格の最適化は `stratified` だけ) (どれも `error`), 検証用の分割が無い (`warning`)
- 受け渡しのデータの分析の値 (10 節) は, 同じ雛形を画面が組むための値

### 需要の予測と発注の役割

データの分析の段階は ML-EDA の需要の記録の表 (バージョン 1 の `task: demand`. 2 節) を書き出す. レシピの雛形と反映は列の予測と同じ関数で, 形は次のとおり.

- `recipe_from(problem)` の雛形: `{format_version: 1, task: demand, target: <日ごとの販売数の列>, product: <商品の id の列>, date: <日付の列>, stock: <在庫の数の列>, horizon: <予測期間の日数>, id: <行の id の列>, steps: [...], split: {method: time, valid: 0.2, test: 0.2, unlabeled: drop}}`. 在庫の数と行の id の列は答えたときだけ書く. `interval` は書かない (ML-EDA の既定の `horizon` と同じ). 分割は発注を決める日の順の `time` で, 割合は価格の最適化と同じ 20 % (発注の損の比べの揺れを抑えるため). 手順は, 予測に使わない列 (使えるデータの列から, 商品の特徴の列と 5 つの列を除いたもの) の `drop_columns`, 過去の販売数の `lag` (`columns: [<販売数の列>]`, `lags` は 1 と予測期間の日数, `windows` は予測期間の日数, `by: [<商品の id の列>]`, `time: <日付の列>`, `freq: 1D`. どれも発注を決める日の前の予測期間の日数の中の日なので, ML-EDA が書き出す行 (前の期間の販売数が揃う行) では欠損しない), 曜日の `datetime_parts` (`columns: [<日付の列>]`, `parts: [weekday]`), `standardize` (`columns: auto`) の順 (`lag` は値を学ぶ手順より前). 欠損値と種類の列は雛形が読めないので `impute` か `drop_missing` と `one_hot` を足すことと, 売れた後に決まる列を削除することを通知に出す. 反映したレシピがあれば (`data.recipe`), それを返す
- `apply_recipe(problem, recipe)` はレシピを `data.recipe` に持ち, 他の答えは変えない (選ぶ問いは出さない). 食い違い: タスクが `demand` でない, 日ごとの販売数, 商品の id, 日付, 在庫の数, 行の id の列が答えと違う, 予測期間の日数 (書かなければ 7) が答えと違う, 分割のしかたが `time` でない (ML-EDA の需要の予測は `time` だけ) (どれも `error`), 検証用の分割が無い (`warning`)
- 受け渡しのデータの分析の値 (10 節) は, 同じ雛形を画面が組むための値

### 効果の見積もりの役割

データの分析の段階は ML-EDA の介入の記録の表 (バージョン 1 の `task: uplift`. 2 節) を書き出す. レシピの雛形と反映は列の予測と同じ関数で, 形は次のとおり.

- `recipe_from(problem)` の雛形: `{format_version: 1, task: uplift, target: <結果の列>, treatment: <処置の列>, outcome: <結果の種類>, id: <行の id の列>, steps: [...], split: {method: stratified, valid: 0.2, test: 0.2, seed: 0, unlabeled: drop}}`. 行の id の列は答えたときだけ書く. 分割の割合は他の役割 (15 %) より多い 20 % (2 つのグループの差で数える Qini の揺れを抑えるため). 手順は, 見積もりに使わない列 (使えるデータの列から, 見積もりに使う列, 処置の列, 結果の列, 行の id の列を除いたもの) の `drop_columns` と, `standardize` (`columns: auto`). 欠損値と種類の列は雛形が読めないので `impute` か `drop_missing` と `one_hot` を足すことと, 配った後に決まる列を削除することを通知に出す. 反映したレシピがあれば (`data.recipe`), それを返す
- `apply_recipe(problem, recipe)` はレシピを `data.recipe` に持ち, 他の答えは変えない (選ぶ問いは出さない). 食い違い: タスクが `uplift` でない, 結果の列, 処置の列, 結果の種類, 行の id の列が答えと違う, 分割のしかたが `stratified` でない (ML-EDA の効果を見積もるは `stratified` だけ) (どれも `error`), 検証用の分割が無い (`warning`. 雛形は最も良いモデルを選べず止まる)
- 受け渡しのデータの分析の値 (10 節) は, 同じ雛形を画面が組むための値

## 9. 確認

`check(problem)` は確認の一覧を返す. 項目の場所と, 重大度と, 何をすればよいかの文がある. 文の中の選択肢の値 (役割, 出力の形, 正解の種類, 指標) は, 画面の選択肢と同じ言葉 (「」で囲んだ `label`. 役割は括弧の前まで. 指標の `loss` のように同じ値が 2 つある選択肢は今の答えに合う方) で書く (`choice_label`). 雛形を書き出せない理由の文 (`project_error`) も同じ

- **形**: 手で書いたファイルで, 値の形が崩れている (並びでない役割, 辞書でない役割, 知らない役割, 1 件の単位, 出力の形, 正解の出どころ, 正解の種類, 作り方, その他の指標の向き, バージョン 1 のファイルの 4 つ以外の指標, 知らない意思決定の型やタスクや指標, 文字列でないタスク, 目的変数, 時刻の列, 当たりのクラス, 指標, 列の名前の並びでない値, 辞書でない分解の行, 文字列でない使い道と後段とガードレール指標の名前と数える量, 知らない使い道, 文の並びでない制約, 辞書でない方策の安全上の制約, 真偽値でない方策か, ROS2 か, GPU か, 文字列でない安全上の制約の答えと環境の登録名とランキングの列の名前とクラスタリングの行を見分ける列, 列の名前の並びでないグループを作る列, 知らないグループの安定性の数え方, 辞書でない手元のデータ (`data`. 「手元のデータの項目は, 場所と読み方の組 (辞書) で書いてください」), 文字列でないデータの場所 (`data.source`) と元の場所 (`data.origin`. 「データの場所は, ファイルかディレクトリの場所を文字で書いてください」. 確かめるのは文字かだけで, 絶対パスかは読む関数が見る), 文, 数か数の並びでない決めた行動, 知らない集め方, シミュレータ, 外れたときの動き) (`error`. この場合は他の確認をしない)
- **段**: 段に分けた問題の確認は, 5 の節の「段に分けた問題」の「確認」
- **書き間違い**: 手で書いたファイルの書き間違いを, 他の確認と一緒に出す (`warning`. 形が崩れて他の確認をしないときも出す). 画面で答えた問題も同じ確認を通す
    - 知らないキー: 問いの場所 (段の問いは段ごと) にも, 問いでない項目にも無いキー. 文は「isue は知らない項目なので使いません。issue の書き間違いなら直してください。」(同じ場所のキーに似た名前があれば添える). 値はファイルに残し, 使わない (5 節の「知らない項目は残す」)
    - 問いでない項目は知らないキーにしない: `format_version`, `name`, `created_at`, `updated_at`, `origin`, `origin_part`, `data` (データの記録. 中は見ない), `project` (書き出した学習のプロジェクトの記録. 中は見ない), `action.part`, バージョン 1 の場所 (`LEGACY_KEYS`). 段の中は `type`, `id`, `ready`. 段に分けた問題では, 加えて `from`, `current`, `data`, `project`, 使える情報 (`information`). 文で答えない問い (意思決定, 今のやり方, 分解, つなぎ, 並び) の答えの中は見ない (意思決定は「損得」の確認が見る)
    - 段が 1 つの問題の段の中の `data`, `information`, `project`, `from`, `current`: 段に分けた問題だけの項目なので使わず, どこに書けばよいかを添えて知らせる (「ml.parts.0.data は使いません。段が 1 つなら、data は問題の直下に書いてください。」. 段に分けた問題で直下に書いた `data` の `error` と向きをそろえる. つなぎは段に分けた問題の 2 段目から, 比べる相手は `action.current` に書く)
    - 選択肢に無い値: 選ぶ問い (`kind: choice`) の答えが, 今の答えで絞る前の選択肢の値のどれでもない. 文は「issue.kpi.better の smaller は選べる値にありません。lower、higher のどれかにしてください。」
    - 段の型: 知らない型と, 後ろに段がある段に前の段に置けない型を書いた (型の答えが入らないため)
    - 同じ場所に他の確認 (「形」の `error` など) があれば, そちらだけを出す
    - 問いを無くした答え (5 節の「問いを無くした答え」) は読むときに捨てるので出ない. 例の課題と画面で作って書き出した問題では 1 つも出ない (テストで確かめる)
- **知らないバージョン**: バージョンが 1 以上の整数でないか, 知っているバージョンより新しい (`error`. 他の確認をしない)
- **足りない答え**: 今の答えのもとで必要な問いの空 (`error`). 機械学習を使わない場合は, 1 から 4 と, 使うかとその理由だけが必要
- **筋道**: 機械学習で手伝う手 (`decomposition` の `ml: true`) が無いのに `ml.use` が `true` (`warning`. 何を手伝うのかが分からない). 指標の今の値と目指す値の向きが `better` と逆 (`error`)
- **タスクと行動**: `quantity` は回帰か予測, `select` と `triage` は分類で `positive` が必要 (`error`). 分類で `positive` が無く, 行動が `none` 以外 (`error`)
- **複数の正解**: 正解の列が複数 (`target.extra` を答えたか, `horizon_mode` が `range`) のとき, 意思決定の型が「意思決定しない」でない (`error`. 複数の値で判断する形は決まっていないため. 雛形を組めないので書き出す前に止める). ただし `target.extra` での位置を決めて動かす型 (`move`) は止めない (座標の列をまとめたずれで判断し, 推論の受け渡しにも渡さないため). `target.extra` に目的変数, 時刻の列, 系列を分ける列, 相手をまとめる列がある (`error`). `target.extra` の列が `known` にある (`error`. 同じ行の正解を学習に使うことになるため. 時系列で過去の値を使う場合は, データの分析で過去の値の列を作る). `target.extra` と `horizon_mode` の `range` を一緒に答えた (`error`. ML-EDA で一緒に使えないため)
- **時刻**: `forecasting` で `time_column`, `available_lag`, `horizon` が無い (足りない答え). 時刻の列が目的変数か, 系列を分ける列か, 使わない列に入っている. `horizon` と `available_lag` が 1 以上の整数でない (`error`).  決める時点で目的の値が 1 期前までしか分からない (`available_lag` が 1 以上) のに, `known` に時刻の列の他の列がある (`info`. 時系列では `known` の列はその行 (決める時点) の値として使う. 時刻の列は決める時点そのものなので通知しない. その行の記録が決める時点で確定しない列 (日ごとの平均気温など) なら, 使わない列にするか, データの分析の段階で過去の値にずらす). 今のやり方が k 期前 (`type: lag`) で, k が `horizon` と `available_lag` の和より小さい (`warning`. k 期前は答えの時刻から数えるので, 相手だけが決める時点でまだ分からない値を使い, 比べが相手に有利になる)
- **列の答え直し**: 目的変数, 時刻の列, 系列を分ける列, 使う列と使わない列が, 使えるデータの列に無い (`error`. 列を答え直した後の古い名前)
- **まとまりの単位**: 列の予測で 1 件の単位が `bundle` (まとまり) なのに, 相手をまとめる列 (`group_column`) も時刻の順で分ける列も無く, 時系列の予測でもない (`warning`. 項目の場所は `group_column`). 同じまとまり (1 回の撮影など) の行が学習用とテスト用に分かれ, テスト用の評価が実際より良く出るため. 列を答えると, 受け渡しの分割は `group` になり, まとまりをまたがせない. 1 件の単位そのものは記録と受け渡しの `part.unit` に残すだけで, 他の型の書き出しは変えない
- **使ってよい列**: 目的変数が `known` に入っている (予測の時点で分かるなら予測は不要. 時系列で過去の値を使う場合は, 過去の値の列は後でデータの分析の段階で作るので, 目的変数そのものは `known` に入れない) (`error`). `known` と `unknown` の重なり (`error`). `columns` にあるのに `known` にも `unknown` にも無い列 (`warning`. 使ってよいか決めていない. 目的変数, まとめて予測する列, 時刻の列, 系列を分ける列は除く)
- **今のやり方**: 選ぶと振り分けを k 期前か平均で書いた (`error`). 今のやり方の列を学習に使ってよい列にした (`warning`. 今のやり方の結果は予測の後に決まる). 量の型で今ある量があり, 今のやり方を列で書いた (`info`. 推論のバックテストには渡さない)
- **損得**: 損得の値が有限の数でない (非数と無限大) か 0 以下 (今ある量は負. 効果は 0 から 1 の外. `uplift` の効果は -1 から 1 の外) (`error`). `uplift` で向きが無い, `uplift` でないのに向きがある, 知らない渡し方と向き (空は既定の `share`), 手で書いた型に無い項目 (`error`). 列の名前で書いた値が使えるデータの列に無い (`error`. あれば行ごとの値として読む `info`). 位置を決めて動かす型の成功とみなすずれの上限 (`tolerance`) を列の名前で書いた (`error`. 全ての行で同じ上限で数えるため). 型が位置を決めて動かす (`warning`. 失敗したときの損は推論パッケージと結論の画面で使わず, 上限は許容範囲に入った割合を選んだときだけ学習で使うこと. 5 節の `action.decision`). 根拠 (`basis`) が空 (`warning`. 根拠の無い損得では, 意思決定はもっともらしいだけになる). 対象を選ぶ型の効果は仮定 (`info`. `uplift` では見積もりで, 行動を無作為に割り当てて試して確かめる)
- **結論の文に使う言葉**: 対象を選ぶか振り分ける意思決定で, 行動の言い方, 数え方, 損の単位のどれかが空か, 行動の言い方が助詞から始まらない (どれも `warning`. 5 節の「結論の文に使う言葉」)
- **選べない作り方**: 古い問題の設定に選べない作り方 (`rule`, `pretrained`) の答えが残っている (`error`. 作り方を選び直すよう伝える. 他の `error` より前に置く. 5 の節の「選べない作り方」)
- **役割の答え**: 役割に合わない出力の形と正解の種類 (`error`. 選択肢に無い値). 環境の登録名が Gymnasium の登録名の形でない (`error`). 分類で出力の形がクラスでない, 回帰と予測で出力の形がクラス (`warning`). 列の予測で出力の形が座標なのにタスクが回帰でない (`error`)
- **指標**: 最良を選ぶ指標が役割, 正解の種類, タスクに合わない (`error`). その他の名前に英数字と `_`, `.`, `@`, `-` の他の文字がある (`error`). 最良を選ぶ指標がその他で, 名前を答えた (`warning`. 項目の場所は `evaluation.metric`. 文は「その他の指標 <名前> は書き出す学習のスクリプトが記録しないので、最良のモデルは候補の<代わりの指標>で選びます。成功の基準を <名前> で書いていると、学習・評価と推論の段階ではその基準を満たしたかを判定できません」. 代わりの指標は `choice_label` の括弧の前までの言葉. 書き出しは止めないが, 使う人が成功の基準と見比べられるように. 候補の指標で足りるなら選び直せる)
- **並べる**: 反応の表の列が使えるデータの列に無い (一覧が無いときは確かめない), 同じ列を 2 つの問いに答えた, 並べる件数が 1 以上の整数でない (`error`)
- **まとめる**: グループを作る列と行を見分ける列が使えるデータの列に無い (一覧が無いときは確かめない), 行を見分ける列がグループを作る列にもある, グループを作る列か行を見分ける列の名前が決まった名前 (`GROUP_TAKEN`, `GROUP_ASSIGNED`) にある, グループの数が 2 以上の整数でない (`error`)
- **異常の検知**: 上の「異常の検知の列と異常スコア」の確認 (`error`)
- **効果の見積もり**: 上の「効果の見積もりの列と配る数」の確認 (`error`)
- **価格の最適化**: 上の「価格の最適化の列と値段の候補」の確認
- **需要の予測と発注**: 上の「需要の予測と発注の列と水準」の確認
- **今のやり方での指標の値**: 数でない, 指標の表の範囲 (`METRICS` の `range`. 5 節の「最良を選ぶ指標」) の外 (`error`. 下限が 0 の指標で負なら「負です」. 範囲が 0 から 1 の指標 (accuracy, IoU, mIoU) は割合で書く. 85 % なら 0.85. 雛形は組めるので, 「それでも書き出す」の対象)
- **座標系**: 座標を当てる課題で答えていない (`error`). 入れたデータの種類で選べない座標系 (`error`. 画像のデータで点群の座標, 点群のデータで画像の座標. 出力の形と正解の種類と同じく `check_part` が出す). 雛形は組めるので, 「それでも書き出す」の対象
- **成功の基準**: 機械学習を使うのに成功の基準が空 (`error`. 雛形は組めるので, 「それでも書き出す」の対象)
- **使い道**: 後段の仕組みと後段の機械学習は, この問題の外に渡す場合の答え. 同じ問題の後ろの段が使う出力は, 使い道を空のままにする (渡し方は後ろの段のつなぎで決まる). 予測を決まりで自動に決めるのに意思決定が `none` (`warning`). 後段の仕組みか機械学習に渡すのに, 後段が求めるもの (`ml.downstream`) が空 (`warning`. 後段の結果は後段で確かめるので, 求める形と精度を残すため). 使い道と後段の答えが変えるのはこの 2 つの確認だけで, 学習・評価の段階の指標と評価は変えない (問いの説明もそう書く). 後段の答えは筋道の要約と README に残す
- **ガードレール指標**: 手で書いた, 数でない守る線と知らない向き (`error`). バックテストで数える量が, 今の意思決定の型の量でも `none` でもない (`error`. 型を変えた後の古い答え), 割合の量を指すのに守る線が 0 から 1 の外 (`error`. 5 % なら 0.05. 雛形は組めるので, 「それでも書き出す」の対象). 解けたと言える指標と同じ名前 (`warning`). 機械学習を使うのに, ガードレール指標の名前が成功の基準 (9) に無い (`info`. 良くしたい数字だけを追わないように. 名前がそのまま入っているかで見るので, 言い換えると出る)
- **方策の安全上の制約**: 方策で, 行動の範囲か止める条件が 5 の節の形 (1 行に 1 つ「名前: 値」) で読めない (`error`. 日本語の名前で, 数で答えるよう求める. 雛形は組めないので書き出す前に止める). 読めないのは, 「名前: 値」でない行 (文だけの答えなど), その問いで書けない名前, 同じ名前が 2 回, 数でも空でもない値 (無限大と非数も), 選んでよい行動の番号が 0 以上の整数でない (空も), 選んでよい行動の番号と行動の下限か上限を一緒に書いた, 数が 1 つも無い, 下限と上限の要素の数が違う, 下限が上限より大きい要素がある場合
- **正解の出どころ**: 出どころごとに, 偏りとラベルの揺れの注意を項目 `target.source` に出す (`SOURCE_NOTES`). 行動の結果 (`feedback`) は `warning` (見せたものにだけ正解が付き, 学習もテスト用の評価も見せたものの中だけなので, 見せなかったものの当たり具合は分からない. 無作為に見せた記録か試して確かめる). 介入の記録 (`intervention`) は `info` (効果の見積もりは無作為の割り当てを前提にし, 無作為でなければ割り当て方の偏りが入る). 人の判断 (`human`) は `info` (付ける人で揺れ, 2 人の食い違いの割合が評価の上限の目安). 異常の検知の `few` と `none`, 今の処理, 生成の振り分けは型ごとの確認で見るので, ここでは出さない
- **その他の筋道**: 目指す値が今の値と同じ (`warning`), 分解の全ての手が機械学習 (`info`. 機械学習を使わない手と比べられない), 使わないと決めたのに機械学習で手伝う手がある (`info`)

答えの組み合わせのために雛形を書き出せないときは, `project_finding(problem)` がその理由を `check` と同じ形の `error` 1 件で返す. 理由の種類は, 書き出せる型, 作り方, 出力の形, 指標, 正解の出どころ, 入れたデータセット, 方策の集め方が合わないもの. `id` は, その理由を直すために変える問いの識別子. 文は `project_error` の文の末尾に「。」をそろえたもの. 画面はこの 1 件を確認の一覧に足し, 直す問いへ案内する.

- `check` には入れない. `project_error` が `export_stages` 経由で `check` を呼ぶので, `check` から呼ぶと循環するため
- まだ答えていない必須の問いが残っていても, 答えた問いだけで書き出せないと決まれば返す
- 決まったと見るのは, 次の 3 つを全て満たす場合. 変える問いに答えている. 書き出す型を決める問い (`TYPE_KEYS`. 役割, 正解の種類, 作り方, 行動の結果の集め方, 自動で動かすか, 変えるもの) のうち, 今の答えで問われるものに全て答えている. それらの問いに `check` の `error` が無い
- 型を決める問いを待つのは, 後の答えで書き出せる型になることがあるため. `check` の `error` がある問いを除くのは, 選択肢に無い値などを `check` が先に伝えるため
- このとき `project_error` も, この理由を先に返す. 答えていない問いの催促と, 変える問いと型を決める問い以外に付いた `check` の `error` は, その後になる
- 返した後に他の答えを変えると, 別の理由に替わることはある
- 答えていない問いの催促と, `check` の `error` で渡せない理由は返さない (`check` の項目に既に出ているため)
- 段に分けた問題は, `part` に指定した段を `project_error(problem, part)` と同じに見る. `id` は段に分けた問題での場所 (`ml.parts.<番号>.method` など. `chained_key`) にし, 文の頭に「「<段の名前>」の段: 」を付ける. 段に分けた問題の `check` と同じ形なので, 画面は段ごとの 1 件を同じ一覧に足せる. 段を選ばないと `None` (段ごとに書き出すので, どの段の理由かを呼ぶ側が決める)

## 10. 受け渡し

`handoff(problem)` は後続の段階ごとの値を返す. 確認に `error` があればエラー. 段に分けた問題は段ごとに返し, 推論の段階に段のつなぎ (`chain_of`) を渡す (5 の節の「段に分けた問題」の「受け渡し」).

`stage_needs(problem)` は, 後ろの 4 つの段階 (`data`, `model`, `train`, `infer`) ごとの要否を返す. 形は段階のキーごとの辞書で, 必要か `needed` (真偽) があり, `infer` は学習を要するか `training` (どの作り方も学習するので, 機械学習を使う問題では真. 使わない問題では偽) も持つ (`needs.data.needed`, `needs.infer.training` など). `handoff` の返す値の `needs` も同じ値. `handoff` がエラーを出す問題 (機械学習を使わないか答えていない, 確認に `error` が残る) でも要否だけは返し, 決められない段階は必要 (真) として返す. 5 つのアプリは判定を組み立てず, この値を読む.

| 段階 | 不要な場合 |
| --- | --- |
| 全て | `ml.use` が false なら 4 つとも不要 (`infer.training` も偽). 答えていなければ 4 つとも必要 |
| `data` | 方策 (役割の `autonomous` が真. `policy_of` が `None` でない) |
| `model` | 異常の検知の異常スコアの決め方 (`anomaly.score`) が `distance` |
| `train` | 無し (異常の検知の `distance` も実験と推論パッケージを作るので必須) |
| `infer` | 必要. `training` は真 (場所で登録する推論パッケージを前提にする役割を足すときは, ここで偽にする) |

古い問題の設定に選べない作り方 (`rule`, `pretrained`) の答えが残っていても, 段階を不要にしない (作り方を選び直すまで確認が `error` を出すので, どの作り方を選んでも学習する前提で返す).

| 段階 | 値 | 使い方 |
| --- | --- | --- |
| データの分析 (ML-EDA, ML-Fathom) | `target`, `task`, `time_column`, `series_by`, `split` (予測と, 分類と回帰で時刻の順で分ける列 (`ml.split_time_column`) があれば `time`, 相手をまとめる列があれば `group`, 分類は `stratified`, 他は `random`. レシピの下書きの分割と同じ. 時刻の列は `time_column` で渡し, 学習に使わない列にしてもよい), `group_column` (相手をまとめる列. 時刻の順でも渡し, ML-EDA が分割をまたぐ重なりを通知する), `min_lag` (過去の値の列に使ってよい最も小さいずらし幅. 予測だけ), `horizon` (何期先. 予測だけ. レシピの下書きの正解を先へずらす手順の `horizon`), `horizon_mode` (何期先の当て方. 予測だけ. 答えていなければ `point`), `targets` (正解の列の並び. `target.extra` を答えたときだけ目的変数とその列. 他は空. `range` の正解の列は ML-EDA が作るので入れない), `known` (学習に使ってよい列), `content_kind` (入力の種類. 5 節の「入力の種類」. 表と時系列とデータを入れていない問題は `None`), `drop` (`unknown` と `forbidden` の列と, 今のやり方の列 (`action.current` の `column`). 今のやり方は決めることの結果で予測の時点では分からず, 学習に入れると答えが漏れるため. 利用者が `known` に入れた場合は落とさず, 確認が注意を出す. `known` を答えたときは, 使ってよいか決めていない列も入れる. `known` は学習に使ってよい列なので, それ以外の列を学習に入れると答えが漏れうるため. 相手をまとめる列は分割に使うので入れない. 画像, 文, 音声, 点群のファイルの読み込みでは, ファイル一覧の ID のような列 (`questions.FILE_ID_COLUMNS`) も入れる (5 節の「入力の種類」). 段に分けた問題では, 選んだ段の列の使い方から決める) | 読み込みの日時の列 (`load_data` の `time_column`. 系列を分ける列が複数あると ML-EDA は日時の列を推定できない), レシピの目的変数, タスク, 分割, 除く列 |
| 役割 | `part` (`role`, `unit`, `output`, `target_kind`, `target_source`, `target_process`, `method`) | 型に依らない 5 つの答え |
| モデルの作成・選定 (ML-ModelControl, ML-CreateArchitecture) | `task`, `outputs` (回帰と予測は正解の列の数 (多くは 1. `target.extra` なら 1 + その数, `horizon_mode` が `range` なら `horizon`), 出力の形が分布なら分位点の水準の数 (既定 3. 正解の列が 1 つのときだけ), 分類はクラスの数. 分からなければ空), `role`, `target_kind`, `example` (役割に合う雛形. 下の「モデルの作成・選定の雛形」) | 出力の大きさ, 始めに開く定義 (ML-ModelControl の `load_example` の名前) |
| 学習・評価 (ML-Found, ML-Dashboard) | `metric`, `monitor` (`valid/<指標>`. RMSE はバッチの平均で書けないので, 並びの同じ `valid/mse`. `cer` は文を生成して比で数えるのでバッチの平均で書けず, 毎エポックの生成も重いので `valid/loss` (`LOSS_MONITORED`). その他は代わりの指標 (5 節の「最良を選ぶ指標」の `stand_in_metric`) の値), `mode` (`min` か `max`), `other` (最良を選ぶ指標がその他なら, 書いた名前 `name` と向き `better` の辞書. 雛形が記録しない表の指標なら, `name` は表の値で `better` は表の向き (5 節の「最良を選ぶ指標」). 他は `None`. 結論の画面が, 記録されない指標と, 成功の基準をその指標で書いていると判定できないことを出すため), `role`, `target_kind` | config の `trainer.monitor` と `trainer.mode` (雛形はそのまま書く. 雛形の外の学習も同じ値を使う) |
| 推論 (ML-Inference, ML-Provide) | `decision` (損得と制約. 意思決定しない型と位置を決めて動かす型 (`move`. ML-Inference にまだ無い型) は `None`. 選ぶと振り分けには `ml.positive` を `positive` として足す. 今のやり方 (`action.current`) が列なら, バックテストで比べる `current` として足す. ただし量の型は今ある量 (`stock`) が無いか 0 の場合だけ (ML-Inference の量の `current` は今ある量に足した量, 問題の設定の列は置いた量なので, 今ある量があると意味が違う). k 期前と平均は列の名前でないので `current` には入れず, 推論の段階が問題の設定の今のやり方 (`action.current`) から ML-Inference の `current_from_baseline` で同じ値の列を作る (雛形の今のやり方との比べ, データの候補の今のやり方の損と同じ数え方: k 期前は同じ系列のちょうど k 期前の行, 平均は k 期前から今の期の前まで)), `conclusion` (系列を分ける最初の列でまとめる `group_by`. 無ければ空. 正解の列が複数なら空で, ML-Inference が正解の列が複数の推論パッケージに結論の決め方を使えないため), `horizon` (何期先), `horizon_mode` (何期先の当て方. 答えていなければ `point`. 列の予測でなければ `None`), `guard` (ガードレール指標. 下の「ガードレール指標の受け渡し」) | 推論パッケージの既定値 (`make_bundle` の `decision` と `conclusion`), バックテストで数えるガードレール指標 (ML-Inference の `backtest` の `guard`), 何期先の予測. ML-Provide は推論パッケージにつないだ問題の設定から推論の既定値を読む |
| 段階ごとの要否 | `needs` (`stage_needs` と同じ値. 上の表) | ML-Studio の段階の進捗の「不要」(`skip`) と, 推論の前提が足りない (`blocked`) の判定 |
| 必要な機能 | `requires` (機能の名前の並び. 上の「必要な機能」) | 画面のカード (ML-Pathfinder, ML-Dashboard が ML-Found の `describe_requirements` で入れ方を出す) |
| 書き出したプロジェクト | `project` (`path`. 記録が無ければ `None`), データの分析の `project_dataset`, モデルの作成・選定の `project_model_spec` (どれも `project` の記録の絶対パス. 無ければ `None`) | データの分析の書き出し先, モデルの定義の保存場所, 学習のプロジェクト (コピーせずにそのまま使う) |
| 並べる | `rank` (ランキングで学習するときだけ. `user`, `item`, `time`, `reaction`, `shown`, `presentation` (列の名前. 反応の強さ, 表示だけのフラグと提示は答えていなければ `None`), `k` (並べる件数. 整数). 他は `None`) | 雛形の config の `rank` と同じ値 |
| まとめる | `group` (受け渡しの最上位の項目. クラスタリングで学習するときだけ. `columns` (グループを作る列の名前の並び), `id` (行を見分ける列. 答えていなければ `None`), `k` (グループの数. 整数), `stability` (グループの安定性の数え方 `seed` か `sample`). 他は `None`. データの分析の段階の値は分割 `split` だけで, 推論の段階の値にはグループの値を入れない) | 雛形の config の `group` と同じ値 |
| 異常の検知 | `anomaly` (受け渡しの最上位の項目. 異常の検知のときだけ. `score` (異常スコアの決め方 `autoencoder` か `distance`), `label` (異常の正解の列. 正解が無ければ `None`), `id` (行の id の列. 答えていなければ `None`), `columns` (異常スコアに使う列の名前の並び), `capacity` (回せる件数の上限. 人が 1 回に確認する件数. 整数), `k` (評価の上位 K 件の K. `capacity` と同じ). 他は `None`) | 雛形の config の `anomaly` と同じ値 |
| 効果の見積もり | `uplift` (受け渡しの最上位の項目. 効果の見積もりのときだけ. `treatment` (処置の列), `outcome` (結果の列), `outcome_kind` (`binary` か `amount`), `id` (行の id の列. 答えていなければ `None`), `columns` (見積もりに使う列の名前の並び), `k` (評価の上位 K 割の K), `learner` (効果の決め方. 答えていなければ `t_learner`). 他は `None`) | 雛形の config の `uplift` と同じ値 (`learner` は雛形の学習のスクリプトの `LEARNER`) |
| 価格の最適化 | `price` (受け渡しの最上位の項目. 価格の最適化のときだけ. `price` (値段の列), `units` (販売数の列), `cost` (原価の列), `product` (商品の id の列), `id` (行の id の列) (答えていない列は `None`), `columns` (予測に使う列の名前の並び. 値段の列は含まない). 他は `None`) | 雛形の config の `price` と同じ値 |
| 需要の予測と発注 | `demand` (受け渡しの最上位の項目. 需要の予測と発注のときだけ. `product` (商品の id の列), `date` (日付の列), `units` (日ごとの販売数の列), `stock` (在庫の数の列), `id` (行の id の列) (答えていない列は `None`), `columns` (商品の特徴の列の名前の並び), `horizon` (予測期間の日数. 整数), `levels` (学ぶ水準. 小さい順で 0.5 と水準 τ を含む. 5 節の「学ぶ水準」). 他は `None`) | 雛形の config の `demand.levels` と同じ水準 |
| 方策の安全上の制約 | `policy` (方策のときだけ. `action_limits`, `stop`, `fallback`, `fallback_action`, `safety_key` (答えていなければ ML-Found の既定の `cost`), `approver`, `env_id` (環境の登録名. 答えていないか不要な問いなら `None`). `action_limits` と `stop` は答えの文のままで, 雛形はそれを数にして config の `guards` に書く. 方策でなければ `None`) | ML-Found の `make_guards` と `safety_key`, 学習の環境 (`make_env`. 雛形の config の `env.id`), 推論の段階の安全上の制約 |
| 部品の組 | `assembly` (型 `assembly` のときだけ. `output_part` (出力の部品の識別子), `method_part` (作り方の部品の `scratch` か `based`), `shape` (`ITEM_SHAPES` の値), `width` (最後の次元の大きさのキー). 他は `None`. 14 の節の「今の型ごとの雛形との関係」) | 正解を読む手順の下書き (データの分析), 出力の大きさと形の比べ (モデルの作成・選定), 出力の形ごとの結論 (推論). 段階をまたぐ約束は ML-Studio の R36 |

最良を選ぶ指標の候補は, 上の「最良を選ぶ指標」.

**モデルの作成・選定の雛形**: `model_example(problem)` は, 役割に合う ML-ModelControl の同梱の例の名前を返す (受け渡しのモデルの作成・選定の `example` も同じ値. バージョン 1 とバージョン 2 の問題の設定は先にバージョン 3 に移す). 名前と役割の組は `MODEL_EXAMPLES` で, 作り方が一から学習 (`scratch`) のときだけ返す (同梱の例は学習前の定義で, 既製の重みを読む作り方に合わないため). 合う例が無ければ `None` (利用者が画面で選ぶ). 既製の重みを元に学ぶ作り方 (`head`, `partial`, `finetune`) でも `None` にする. この表の役割 (列の予測でない役割) は, 既製の重みを元に学ぶ雛形を書き出せず (11 節の「既製の重みを元に学ぶ作り方」), 一から学習の例を勧めると黙って一から学ぶことになるため. 列の予測の画像の分類と回帰だけは, 下の `column_model_example` が既製の重みを読む雛形を返す. 定義の組み方は雛形の README に書く. 作り方を答えていないか, 選べない作り方 (`rule`, `pretrained`) の答えが残っていても `None`.

| 役割と正解の種類 | 同梱の例 |
| --- | --- |
| 予測する, 画像の領域 | `unet_segmentation` |
| 予測する, 点群 | `point_cloud_predictor` |
| 作る, 表 | `diffusion_denoiser` |
| 予測する, 異常 (異常スコアの決め方がオートエンコーダーのときだけ) | `tabular_autoencoder` |
| 並べる | `two_tower_retrieval` |
| まとめる | `contrastive_encoder` |
| 効果を見積もる (方策でない効果の見積もりのときだけ) | `tabular_uplift` |
| 効果の見積もりで効果の決め方が S-learner (`MODEL_EXAMPLES` のキーは `("effect", "s_learner")`) | `tabular_uplift_s` |
| 効果の見積もりで価格の最適化 (`MODEL_EXAMPLES` のキーは `("effect", "price")`) | `tabular_price` |
| 予測する, 予測期間の需要 | `tabular_demand` |

- 予測する役割の表の列は, 1 件の中身 (表, 画像, 文, 音声) で合う例が変わるので `model_example` は返さない. 一から学習するか既製の重みを元に学ぶ列の予測 (分類, 回帰, 時系列の予測) の雛形は, `column_model_example(problem, input_kind)` が返す. 雛形が当たる問題かは, 問題の設定から次の 4 つで判定する. どれかに当たらなければ `None`. この判定だけを返すのが `column_model_applies(problem)` で, 入力の種類を求める前に雛形が当たる問題かを見たい読む側が使う.
    - 作り方が一から学習 (`scratch`) か, 既製の重みを元に学ぶ (`head`, `partial`, `finetune`). 作り方を答えていないか, 選べない作り方の答えが残っていれば当たらない
    - 役割が予測する
    - 正解の種類が列 (`is_column_part`)
    - タスクが作り方の対応表にある

  入れたデータセットで決まる入力の種類 (`image`, `text`, `audio`, `pointcloud`, `table`) は受け取り, 一から学習なら `COLUMN_MODEL_EXAMPLES`, 既製の重みを元に学ぶなら `BASED_COLUMN_MODEL_EXAMPLES` で引く. 既製の重みの対応表は, 画像の分類の `pretrained_image_classifier`, 画像の回帰の `pretrained_image_regressor`, 文の分類の `bert_classifier`, 音声の分類の `pretrained_audio_classifier` だけにする (画像の 2 つは既製の重みを読む `tv.Model` の resnet18 の後ろに全結合の頭. 頭の出力は, 分類はクラスの数, 回帰は正解の列の数. 文の分類は `hf.AutoModel` の BERT の文全体の表現 `pooler_output` の後ろに全結合の頭で, 入力は `input_ids` と `attention_mask`. 音声の分類は `hf.AutoAudioModel` の Whisper の tiny (`openai/whisper-tiny`) のエンコーダーが出す隠れ状態をフレームで平均し, バッチ正規化でそろえてから後ろに全結合の頭を置いたもので, 入力は `input_features`). 学習のスクリプトは既製の重みを読むノードが無いと止まるので, 一から学習の雛形は返さない. 文の分類の例は, データの分析の段階で文を既製の重みと同じモデルの tokenizer で番号にした (`pretrained_tokenizer`) データセットで使う. 自前の語彙 (`vocabulary`) の番号は既製のモデルの語彙と合わないので, この例には使えない. 音声の分類の例は, データの分析の段階で同じモデルの特徴の抽出 (`pretrained_feature_extractor`) をかけたデータセットで使う. そのためレシピの下書き (`recipe_from`) にこの手順を入れる (下の「後続の段階との受け渡しと反映」). 一から学習の対応表では, 画像の分類は `cnn_classifier`, 文の分類は `lstm_classifier`, 点群の分類は `point_cloud_classifier`, 表の分類, 回帰, 時系列の予測は `mlp` を返す ( 点群の入力は `(点の数, 3)` の座標で, 点ごとの全結合と最大値のまとめで読む. 文の入力は単語の番号の整数で, 全結合の雛形では学習で止まるため, 埋め込みと LSTM で読む雛形にする. 時系列の予測のデータセットは決める時点の行に過去の値の列を並べた表なので, 表の回帰と同じ全結合にする. 合う例が無ければ `None`). 入力の種類を求める所 (データセットを読む) は読む側 (ML-CreateArchitecture) が持つ. 作る役割の画像は, 拡散の例 (`diffusion_denoiser`) が 1 次元のデータを全結合で扱い, 画像の生成の雛形の画像の入力に合わないので返さない (表の生成の雛形のエンコードした行の入力には合うので, 表では返す. モデルの入力と出力はエンコードした行のままで, 幅は `table_encoding` で求める (下の「表の生成の雛形」). 表の推論パッケージは 1 件の形を省き, ML-Inference が列のエンコードから同じ幅を決める) (VAE と GAN の例は, 合う雛形が無く学び方が決まらないので返さない). 効果を見積もる役割の方策は, 雛形の方策の頭の約束 (入力と出力が 1 つずつ) と同梱の `policy_value` (方策と価値の 2 つの出力) が違うので返さない (雛形が既定の定義を書く). 効果の見積もりは, 処置群と対照群で 2 つの予測を学ぶ形 (T-learner) の `tabular_uplift` (入力 `x` から出力 `treated` と `control`) を返す. 価格の最適化は, 値段を入力の最後の列に入れて販売数を予測する `tabular_price` (入力 `x` から出力 `units`. 最後に softplus がかかり負にならない) を返す. 需要の予測と発注は, 予測期間の需要の分位点を水準の小さい順に出す `tabular_demand` (入力 `x` から出力 `quantiles`. 最も小さい水準の値と隣どうしの差に softplus をかけて前から足すので, 負にならず交わらない) を返す
- 名前は ML-ModelControl の同梱の例 (`list_examples`) をコピーして持ち (ML-ModelControl を入れなくても返せるように), 食い違いはテストで確かめる (ML-ModelControl を入れなければ飛ばす)

データの分析の分割 (`data.split`) の値の名前と説明は `SPLITS` (`time` 時刻の順, `group` グループごと, `random` 無作為, `stratified` 層化, `group_time` グループと時刻の組, `stratified_group` グループの層化, `none` 分けない. 名前の持ち主は ML-EDA の `SPLIT_METHOD_NAMES` で, ML-Quest はそのコピーの `SPLIT_NAMES` を持ち, ML-EDA を入れた環境のテストで同じことを確かめる. 選択肢の名前は, この名前に説明を括弧で添える. 確認の文と雛形の README も分割の名前を `SPLIT_NAMES` から組み立てる. 受け渡しが答えから作る分割は `time`, `group`, `stratified`, `random` で, 他は反映したレシピの名前を読むため. 名前は ML-EDA のレシピの分割のしかた (`ml_eda.recipe.SPLIT_METHODS`) と同じ組で, ファイルの組の書き出しの分割 (`bridge.SPLIT_METHODS`) は ML-EDA の `ml_eda.items.SPLIT_METHODS` と同じ組 (どちらもテストで突き合わせる. ML-EDA を入れなければ飛ばす) 問いの選択肢と同じ `value` と `label` に, グループを使うか `grouped` (相手をまとめる列の同じ値を同じ分割に入れるなら `True`. `group`, `group_time`, `stratified_group`. ML-EDA の `ml_eda.pipeline.GROUP_METHODS` と同じ組で, テストで突き合わせる) を足した並び) で返す. 反映の確認 (相手をまとめる列が必要な分割) も `grouped` を使う. 画面 (ML-Pathfinder) は分割の名前と今のやり方の書き方の名前をコピーせず, これと問いの `choices` を使う (相手をまとめる列の説明も, 分割の名前でなく `grouped` で決める)

- 読む側は, 知らない値 (`requires`, `policy`, `project` など) を無視してよい
- `decision_text(decision)` は, 意思決定 (ML-Inference の形) の型と損得と制約を 1 つの文にする (要約の意思決定の文と同じ. 画面が受け渡しの意思決定を同じ言い方で出すため)
- **ガードレール指標の受け渡し**: 推論の `guard` は, ガードレール指標 (`issue.guard`) の答えを, 推論の段階のバックテスト (ML-Inference の `backtest(..., guard=...)`) で数えるために渡す. 形は `name` (名前), `unit` (単位), `better` (`lower` か `higher`), `line` (守る線), `measure` (測り方の文), `counted` (バックテストで数える量の名前) で, 答えていない項目は `None`. `counted` は今の意思決定の型の `GUARD_COUNTS` の名前だけで, 「指さない」, 答えていない, 不要な問い, 型に無い量は `None` (ML-Inference は数えず, 課題の場で数えると並べる). 割合の量は 0 から 1 で数え, ML-Inference が結果の文で % にする. 予測誤差の測り直しでは数えない. 名前を答えていなければ (空白だけの文も) `guard` 全体を `None` にする. 文は前後の空白を除き, 崩れた向きと有限の数でない線 (確認の `error` が残る「それでも書き出す」の場合と, 手で書いた NaN と無限大) は `None` にする. 数えるのは列の出力の役割だけ (推論の段階で過去のデータをたどれるのは列の出力だけのため). 他の役割 (ガードレール指標を問わないクラスタリングを除く) でも同じ形で渡すが, `counted` は `None` で, 推論の段階 (ML-Provide) は数えずに, 問題の欄に「推論の段階では数えません。確かめるのは利用者です」の文を出す. 要約の文 (`describe`) にも, 列の予測でない役割では, 推論の段階では数えず, 確かめるのは利用者 (9 の確認と 10 の運用で測る) と書く
- **結論の文に使う言葉の受け渡し**: 推論の `terms` は, 問題の言葉 (`action.terms`. 5 節の「結論の文に使う言葉」) を `action` (行動の言い方), `unit` (数え方), `loss_unit` (損の単位) の辞書で渡す. 答えていない項目は `None` で, どれも答えていなければ全体が `None`. 意思決定しない問題は答えがあっても `None`. 段に分けた問題は最終の答えを決める段だけが持つ
- 役割の答えは `part` (`role`, `unit`, `output`, `target_kind`, `target_source`, `target_process`, `method`) で渡す. 学習・評価とモデルの作成・選定にも `role` と `target_kind` を入れる
- **異常の検知**: データの分析の値は, 目的変数 `target` (異常の正解の列. 正解が無ければ `None`), タスク `task` (`anomaly`), 分割 `split` (`random`), 使う列 `known` (異常スコアに使う列), 除く列 `drop` (使えるデータの列のうち, 異常スコアに使う列, 正解の列, 行の id の列の他), 行の id の列 `id` (答えていなければ `None`. ML-EDA のレシピの `id`), 正解の欠損のある行の扱い `unlabeled` (正解の列があれば `normal`, 無ければ `None`. ML-EDA のレシピの `split.unlabeled`) と, データの場所と読み方 `source`. 他の列の予測の値 (時刻の列, 系列, 相手をまとめる列, 最も小さいずらし幅) は空. モデルの作成・選定の `outputs` は異常スコアに使う列の数 (オートエンコーダーは入力と同じ幅を出すので, ML-EDA の `model_inputs` の異常の検知の `outputs` (学習に使う列の数) と同じ. 種類の列を `one_hot` にすると学習に使う列が増えるので, 書き出した後は `model_inputs` の値を使う), 雛形 `example` は異常スコアの決め方がオートエンコーダーなら `tabular_autoencoder`, 距離に基づく異常スコアなら `None` (モデルを使わない). 学習・評価の値は, 距離に基づく異常スコアでは全て `None`. 推論の意思決定 `decision` は振り分け (`triage`) で, 損得の値が無く件数の上限だけがある `{type: triage, capacity: <件数の上限>}` (異常スコアの上位から上限まで人の確認に回す. 確率としきい値で回す列の予測の振り分けと違い, 当たりのクラスも持たない). この形は ML-Inference の異常スコアの推論パッケージが読む形で, 列の予測の推論パッケージの意思決定 (`make_bundle` の `decision`) には渡さない. ガードレール指標 `guard` は数えない形 (`counted` が `None`. 下の「ガードレール指標の受け渡し」. 回せる件数の上限は `decision.capacity` で渡す), 結論は空, 何期先までは `None`
- **効果の見積もり**: データの分析の値は, 目的変数 `target` (結果の列), タスク `task` (`uplift`), 分割 `split` (`stratified`), 使う列 `known` (見積もりに使う列), 除く列 `drop` (使えるデータの列のうち, 見積もりに使う列, 処置の列, 結果の列, 行の id の列の他), 行の id の列 `id` (答えていなければ `None`), 処置の列 `treatment`, 結果の種類 `outcome_kind`, 結果の欠損のある行の扱い `unlabeled` (`drop`) と, データの場所と読み方 `source`. 他の列の予測の値 (時刻の列, 系列, 相手をまとめる列, 最も小さいずらし幅) は空. モデルの作成・選定の `outputs` は 1 (出力ヘッド `treated` と `control` のそれぞれが 1 件に出す値の数. ML-EDA の `model_inputs` の効果を見積もる役割の `outputs` と同じ), 雛形 `example` は一から学習なら `tabular_uplift` (効果の決め方が `s_learner` なら `tabular_uplift_s`. 出力は結果の予測 `outcome` の 1 つで, `outputs` は同じく 1). 推論の意思決定 `decision` は配る判断 `{type: treat, budget: <配る数の上限>}` (整数の値の小数は整数にする). この形は ML-Inference の効果の推論パッケージの配る判断と同じで, 列の予測の推論パッケージの意思決定 (`make_bundle` の `decision`) には渡さない. ガードレール指標 `guard` は数えない形 (`counted` が `None`), 結論は空, 何期先までは `None`
- **価格の最適化**: データの分析の値は, 目的変数 `target` (販売数の列), タスク `task` (`price`), 分割 `split` (`stratified`), 使う列 `known` (予測に使う列と, 最後に値段の列. ML-EDA の学習に使う列の順), 除く列 `drop` (使えるデータの列のうち, 予測に使う列と 5 つの列の他), 行の id の列 `id`, 値段の列 `price`, 原価の列 `cost`, 商品の id の列 `product` (答えていない列は `None`), 販売数の欠損のある行の扱い `unlabeled` (`drop`) と, データの場所と読み方 `source`. 他の列の予測の値は空. モデルの作成・選定の `outputs` は 1 (販売数の予測 `units`. ML-EDA の `model_inputs` の価格の最適化の `outputs` と同じ), 雛形 `example` は一から学習なら `tabular_price`. 推論の意思決定 `decision` は値段の判断 `{type: price, candidates: <変える割合の並び>, max_change: <上限>}`. この形は ML-Inference の値段の判断と同じで, 列の予測の推論パッケージの意思決定には渡さない. ガードレール指標 `guard` は数えない形 (`counted` が `None`), 結論は空, 何期先までは `None`
- **需要の予測と発注**: データの分析の値は, 目的変数 `target` (日ごとの販売数の列), タスク `task` (`demand`), 分割 `split` (`time`), 使う列 `known` (商品の特徴の列. 過去の販売数と曜日はレシピの手順で作る), 除く列 `drop` (使えるデータの列のうち, 商品の特徴の列と 5 つの列の他), 行の id の列 `id`, 商品の id の列 `product`, 日付の列 `date`, 在庫の数の列 `stock` (答えていない列は `None`), 予測期間の日数 `horizon`, 予測期間の合計の分からない行の扱い `unlabeled` (`drop`) と, データの場所と読み方 `source`. 他の列の予測の値は空. モデルの作成・選定の `outputs` は学ぶ水準の数 (出力 `quantiles` の列の数. ML-EDA の `model_inputs` の `outputs` は水準 1 つあたりの 1 で, 水準の数は問題の設定が決める), 雛形 `example` は一から学習なら `tabular_demand`. 推論の意思決定 `decision` は発注の判断 `{type: order, shortage_cost: <品切れの損>, holding_cost: <売れ残りの損>, max_order: <上限>}`. この形は ML-Inference の発注の判断と同じで, 列の予測の推論パッケージの意思決定には渡さない. ガードレール指標 `guard` は数えない形 (`counted` が `None`), 結論は空, 何期先までは `None`
- 列の予測でない役割 (予測する役割の点群など. 異常の検知は上) は, データの分析の値を同じ名前の空 (`target`, `task`, `split` は `None`, 並びは空) にし, 意思決定とガードレール指標は `None`, 結論は空, 何期先と何期先の当て方は `None` で渡す. 画像と表の生成の役割は, 分割 `split` (反映したレシピの `split.method`. 無ければ `random`) だけを渡す. ランキングで学習する役割は, 分割 `split` (`time`. 雛形が反応を時刻の順に分ける) と時刻の列 `time_column` (反応の時刻の列) を渡す. クラスタリングで学習する役割は, 分割 `split` (`random`. 雛形が行を無作為に学習用と検証用に分ける) を渡す. ファイルの組の役割 (予測する役割の画像の領域と点群) は, 分割 `split` (反映した書き出しの設定の `split.method`. 設定は `recipe_from` と同じく, 書き出しが今の正解の種類に合うものだけを使う. 無ければ, グループがあれば `group`, 他は `random`) とグループ `groups` (反映した設定の件の id からグループ. 無ければ `None`) を渡す. 他の型のデータの分析と推論への受け渡しは ML-Studio の TODO.md にある

### 結果の良し悪しの判定

完了した実験の結果が使えるものかを利用者が自分で決められるように, 単純なモデル (分類は「常に最頻値を返すモデル」, 回帰は「常に平均値を返すモデル」など. 学習のスクリプトが書いた相手のうち最も手強いもの) と比べ, 評価の行の数からその差が偶然で起きる見込みを求め, 判定を 3 つ (上回る, 差があるとは言えない, 下回る) に分ける. 評価の表に問題の設定で選んだ指標の行 (`metric` のある行) があれば, 正解の列ごとにその指標で比べ, 全体は一番悪い列の判定にする (下の「選んだ指標で列ごとに判定する」). 問題の設定で意思決定の型 (`action.decision`) を選んだ問題は, 決めた損得で数えた損の差で判定する (下の「損の差で判定する」). 判定の指標と比べる相手は, 問題の設定で答えた成功の基準にそろえる. 学習・評価の段階と推論の段階は, この 1 つの決め方で判定する (下の「成功の基準とのそろえ方」). 指標の数を並べるだけでは, 行が少なく偶然の範囲に収まる差も, 単純な答えより悪い結果も同じに見えて, 利用者が次の段階へ進んでしまうため. 計算と文は `ml_quest.verdict` が持つ (ML-Dashboard と ML-Provide が同じ関数を呼ぶので, 決まりと文を 1 か所で直せる). 計算の `verdict.py` はファイルを読まず, 評価の表を受け取る. 表を実験のディレクトリから読む `verdict_files.py` は別のモジュールにする.

| 判定 (`level`) | 見出し | 条件 |
| --- | --- | --- |
| `bad` (赤) | 比べる相手を明らかに下回りました | 相手より悪い向きの片側の確率が 0.05 未満 |
| `unclear` (黄) | 比べる相手と差があるとは言えません | どちらの向きも 0.05 以上 (偶然の範囲の差) |
| `good` (緑) | 比べる相手を上回りました | 相手より良い向きの片側の確率が 0.05 未満 |
| `unknown` (灰) | 判定できません | 判定に使う数が無いか形が違う. 理由を 1 行添える (誤った判定を出すより出さない方がよいため) |

今のやり方と比べなかった実験 (下の「今のやり方と比べなかったこと」) では, 赤, 黄, 緑の見出しの「比べる相手」を「常に同じ値を返すモデル」にする. 色を決めた相手に常に同じ値を返すモデルでない相手 (頭だけ学習したモデルなど) もあれば, 相手を種類ごとの呼び方で並べる (「常に同じ値を返すモデルと、既製の特徴の上に頭だけ学習したモデルを上回りました」).

**読むもの**: 判定の数は, 学習のスクリプトが `evaluations/trivial_<分割>.json` (ML-Found の `save_evaluation` で書く表. 1 行が 1 つの比べる相手で, 1 行以上) に書いたものだけを読む. 指標の推移 (`history.csv`) の accuracy はバッチの平均で行の数も無く, `train.log` の文は形を決めていないので使わない. 最頻値の割合はデータセットの学習用の分割を読まないと分からず, 呼ぶ側が表を読み直さないため, 書く側 (分割と答えがある学習のスクリプト) が数える.

| 列 | 分類 | 回帰 |
| --- | --- | --- |
| `rows` | 評価した行の数 n (整数) | 評価した行の数 (整数) |
| `correct` | モデルが当てた行の数 k (整数) | - |
| `trivial_correct` | 学習用の分割の最頻値を常に返すモデルが, 評価の行で当てる行の数 (整数) | - |
| `better_rows` | - | モデルの絶対誤差が, 学習用の平均を返した場合より小さい行の数 (整数) |
| `worse_rows` | - | モデルの絶対誤差が大きい行の数 (整数. 同じ行は数えない) |
| `trivial_answer` | 最頻値 (文字か数. 任意. 文に出す) | 学習用の平均値 (数. 任意. 文に出す) |
| `trivial_name` | 相手の名前 (文字. 任意. 「今のやり方 (前の日と同じ)」のような, 文の「は」の前に置く名詞の句. 無ければ「常に「<最頻値>」を返すモデル」) | 相手の名前 (文字. 任意. 「常に中央値 (0) を返すモデル」のような, 文の「より」の前に置く名詞の句. 無ければ「常に平均値 (…) を返すモデル」) |
| `trivial_kind` | 相手の種類 (文字. 任意. 下の「相手の種類」) | 同じ |
| `trivial_rate` | `trivial_correct` の代わりに, 相手の accuracy を別のデータで数えた値 (0 以上 1 以下) で書く場合の値 | - |
| `error`, `trivial_error` | - | `better_rows` と `worse_rows` の代わりに, モデルの誤差 (テスト用の分割で数えた値) と, 相手の誤差を別のデータで数えた値で書く場合の 2 つの値 (0 以上. 小さいほど良い) |
| `error_name` | - | `error` の指標の画面の名前 (文字. 任意. 例: MAE. 無ければ「誤差」) |

- `trivial_correct` は `rows` と同じ行で数える. 相手の accuracy を別のデータで数えたら `trivial_rate` を使う (判定の文は `trivial_correct` の相手に「同じ N 行で、」と書くので, 自分で学習のスクリプトを書く人が別の行で数えると文が事実と違うため)
- 分類か回帰かは列で決める (`correct` と `trivial_correct` があれば分類, `better_rows` と `worse_rows` があれば回帰). 値が null の列は無い列として扱う (評価のファイルでは, 他の行にだけある列も null で埋まる. 列の名前だけで決めると, 問題で答えた今のやり方の行がある表で, 平均などの行を形の違う行として飛ばしてしまう). 数は 0 以上の整数 (真偽値は除く) で, `correct` と `trivial_correct` は `rows` 以下, `better_rows + worse_rows` は `rows` 以下. 合わなければ「判定に使う数の形が違います」で判定しない
- **別のデータで数えた相手**: 画像, 文, 点群のように今のやり方の結果を 1 件ずつ並べられない問題では, 利用者が問題の設定で答えた今のやり方の値 (ML-Quest の `evaluation.current`) を, 学習のスクリプトが相手の 1 行として書く. 分類は `trivial_rate` を相手の accuracy p0 として, 下の計算と同じく二項分布で比べる. 回帰は同じ行で比べる数が無いので, `error` が `trivial_error` 以上なら赤 (見出しは「比べる相手を下回りました」), 小さければ緑とし, 偶然で起きる見込みは求めない (`p_value` は null). どちらも文の後に「今のやり方の値は別のデータで数えたので、目安です。」を足す. この相手が無いと, 問題に書いた今のやり方に負けたモデルでも, 常に最頻値を返すモデルに勝てば緑になり, 利用者が誤った結論を信じるため
- **最も手強い相手**: 行が幾つかあれば, 行ごとに判定し, モデルが相手を上回る側の片側の確率 (別のデータで数えた回帰の相手は, 負けていれば 1, 勝っていれば 0) が最も大きい行 (上回ったと言いにくい相手. 同じなら先の行) の判定を出す. 判定できない行は飛ばし, 全ての行が判定できなければ最初の行の理由を出す. 判定できた相手が 2 つ以上なら, 文の後に「比べた相手のうち、最も手強い相手と比べた結果です。」を足す (`HARDEST_NOTE`. 相手の数は言わない. 数を入れると, 相手が増えたときに文の形が崩れるため). 判定の表で, 比べた相手に常に同じ値を返す相手でない相手 (微調整の前のモデルなど) もいるときは, この文を「比べた相手のうち、最も手強かったのは<呼び方>です。」にする (`HARDEST_NAMED`. 呼び方は下の「判定の文と見出しは, 実際に比べた相手を言う」と同じ. 空白の付け方も並べる文と同じく `particle_ready` で決め, 英数字で始まる呼び方は「のは」の後にも空白を置く). 1 文目は相手の名前を「常に学習用で最も多い文「low」を返すモデル」のように細かく言うので, 比べた相手を並べた文の呼び方と結び付けないと, どの相手で色が決まったかが読めないため. 0 の多い降水量のような偏った値では, 平均値と比べると良く見えても, 常に 0 や中央値と比べると良くないことがあり, 良く見える相手で判定すると利用者が判断を誤るため. 行の無い表は形の違い
- **今のやり方と比べなかったこと**: 判定の表と同じ分割の `evaluations/current_untested.json` (1 行. 列は `name`, `question`, `reason`. 下の「結果の良し悪しの判定の表」) があれば, 判定が出たときは, その文の後に次の文を足す. 判定は学習用のデータから作った, 常に同じ値を返すモデルとだけ比べるので, 足さないと, 常に中央値を返すモデルに勝っただけで, ユーザーは問題の設定で答えた比べる相手 (「3 日後も前の日と同じ」など) に勝ったと誤解するため. 分割が違えば足さない
    - いつも「この判定は、学習用のデータから作った、常に同じ値を返すモデルとだけ比べています。」
    - `name` (問題の設定で答えた比べる相手の名前) が空でなければ「問題の設定で答えた比べる相手「<name>」とは比べていません。」
    - `question` (答えると比べられる問いの題) が空でなければ「その相手とも比べるには、「<question>」に答えて学習し直してください。」(`name` が空なら「その相手」を「データの上の決まりで書いた相手」にする. 何をするかを文の頭に出す)
    - 見出しも, 「比べる相手」を「常に同じ値を返すモデル」に替える (赤は「常に同じ値を返すモデルを明らかに下回りました」, 黄は「常に同じ値を返すモデルと差があるとは言えません」, 緑は「常に同じ値を返すモデルを上回りました」). 見出しは文より先に読まれるので, 「比べる相手を上回りました」のままだと, 文に比べていないことを書いても, 問題の設定で答えた比べる相手 (「店長の勘」など) に勝ったと読まれるため. 色 (`level`) は変えない. 色は比べた相手との差の検定の結果で, 常に同じ値を返すモデルに勝ったことは本当なので, 黄にすると「差があるとは言えない」と事実と違う判定になるため. 何に勝ったかは見出しの言葉で伝える
    - 損の差で判定したとき (下の「損の差で判定する」) は, 1 つ目の文を「この判定は、いつも同じ行動をとる場合とだけ比べています。」にし, 見出しの「比べる相手」を「いつも同じ行動をとる場合」に替える (赤は「いつも同じ行動をとる場合を明らかに下回りました」, 黄は「いつも同じ行動をとる場合と差があるとは言えません」, 緑は「いつも同じ行動をとる場合を上回りました」). 損の差の相手は, 常に同じ値を返すモデルではなく, いつも行動する場合といつも行動しない場合のため. 2 つ目と 3 つ目の文 (答えた相手の名前と, 答えると比べられる問い) は同じ. 指標の判定 (`metric_verdict`) には, 上の指標の判定の文と見出しを付ける
    - 判定の文と見出しは, 実際に比べた相手を言う (`compared_rivals`). 比べた行と色を決めた行は, 判定と同じ 1 か所で決める (`table_judgment` と `decision_judgment`. 判定の分け方を 2 か所に書くと, 片方だけ変えたときにずれるため). 比べた行は, 判定できた相手の行だけにする. 選んだ指標の行で判定したなら, 判定できた列の形の合う行と, 判定できた問題で答えた今のやり方の行. accuracy の行と, 指標の行で判定できないときは, `metric` の無い行のうち判定できた行 (`judged_rows`). 全ての件で差が無い行や列の欠けた行の相手は並べない. 並べると, 判定できなかった相手とも判定したように読めるため (文字起こしでは件が少なく, 微調整の前のモデルと全ての件で差が無いことがよくある). 判定できた相手が常に同じ値を返すものだけなら, 下の並べる文は出さない. 損の差の表は全ての行. 色を決めた行は, 最も手強い相手の行 (選んだ指標の行で判定したなら, 判定と同じ色の列ごとの最も手強い相手の行). 比べた行の相手が常に同じ値か同じ行動を返すものだけなら, 上の文と見出しのままにする. 他の相手もあれば, 1 つ目の文を「この判定は、<呼び方>と、<呼び方>とだけ比べています。」にし, 比べた相手を全て並べる (`CHOSEN_COMPARED`). 見出しも相手から言う (`CHOSEN_TITLES`). 緑の見出しは比べた相手を全て並べる (「常に同じ値を返すモデルと、既製の特徴の上に頭だけ学習したモデルを上回りました」). 赤と黄の見出しは, 色を決めた相手だけを言う (「既製の特徴の上に頭だけ学習したモデルを明らかに下回りました」). 常に同じ答えの相手には大きく勝ち, 頭だけ学習したモデルに負けた実験で, 両方を「下回りました」と言わないため. 頭だけ学習したモデルに勝った実験で「常に同じ値を返すモデルを上回りました」と出すと, 実際より弱い相手に勝ったように伝わり, 負けた実験では負けた相手を言わないことになるため. 指標のある行にだけ入り, 比べなかった相手は並べない (並べると, 勝ち負けを決めていない相手に勝ったと読まれるため). 相手の数は言わない
        - 呼び方は相手の行の種類 (下の「相手の種類」の `trivial_kind`) から決める. `constant` はまとめて「常に同じ値を返すモデル」(損の差の表は「いつも同じ行動をとる場合」), `current` は「今のやり方」, `before` は「微調整の前のモデル」, `head` は「既製の特徴の上に頭だけ学習したモデル」. 表に出た順に, 同じ呼び方は 1 度だけ並べる
        - 見出しの呼び方が 40 文字 (`TITLE_NAMES_MAX`) を超えるときは, 常に同じ答えの相手でない最初の相手の短い呼び方に「など」を付ける (「頭だけ学習したモデルなどを上回りました」). 見出しは 1 行で読ませたいため. 文は全ての呼び方を並べる
        - 種類の無い行 (種類を書く前の実験と, 自分で書いたスクリプト (ML-Studio の docs/DESIGN.md の R35) の行) は, 答え (`trivial_answer`) を書いた行か, 名前が「常に」か「いつも」で始まる行 (`CONSTANT_HEADS`) を常に同じ答えの相手とみなし, 他は名前のまま並べる. 知らない種類の行も名前のまま並べる
        - 今のやり方と比べなかったことの評価が無い実験 (部品の組の文の出力など) でも, 判定の表の比べた相手に常に同じ値を返す相手でない相手がいれば, 判定の文の後に同じ「この判定は、<呼び方>と、<呼び方>とだけ比べています。」を足す (`named_rivals`). 見出しは変えない. 文字起こしで微調整の前のモデルと比べたこと (ML-Studio の docs/DESIGN.md の R36) を, 判定のカードから読めるようにするため. 損の差の表の判定には足さない
        - 判定の文が「列ごとの結果は次のとおりです。」(`COLUMNS_FOLLOW`) で終わるときは, 足す文をこの文の前に入れる (`with_note`). 画面はこの文の後に列ごとの結果を並べるため
        - ML-Studio の docs/DESIGN.md の R33 の「比べる相手が増えたとき」に従う
- **文の誤った文字の数で数える表**: 判定の表に指標が `cer` (`CHARACTER_METRICS`) の行があれば, 判定の文は行の代わりに件で数え, 誤差の代わりに誤った文字の数で言う. `metric` の無い行の文は「<分割>の <N> 件のうち、<相手>より誤った文字の数が少ない件が <B> 件、多い件が <W> 件でした。」, 選んだ指標の文は「<分割>の <N> 件で、…」「同じ <N> 件で、…」にする. 文の出力の 1 件は表の 1 行ではなく, `better_rows` と `worse_rows` は誤った文字の数で文ごとに比べた数 (11 節の部品の組の文の出力) なので, 「誤差が小さい行」と言うと何を数えたかが伝わらないため. 件と誤った文字の数は, 評価の表の説明と雛形が使う言い方に合わせる
- **相手の種類**: 判定の表と損の差の表の相手の行は, 相手の種類 `trivial_kind` を持つ. 値は `constant` (常に同じ答えか同じ行動を返す相手. 回帰の前の期間と同じ値の相手も含む), `current` (今のやり方. 問題で答えた値と並べる行も), `before` (微調整の前のモデル), `head` (既製の特徴の上に頭だけ学習したモデル) の 4 つ. 列の予測の雛形, 量と発注と値段を決める雛形, 部品の組が書く全ての相手の行に付ける. 判定の文と見出しで相手を名前から見分けると, 名前の言い回しを変えたときに見分けが壊れるため. ML-Dashboard の評価の表も同じキーと値で行を見分ける
- 分割はテスト用 (`trivial_test`) を使い, 無いか評価の `split` が `test` でなければ検証用 (`trivial_valid`. `split` が `valid`) を使う. 学習用の分割では判定しない (学習に使った行では良く見えるため). どちらを使ったかを文に書く (「テスト用の」「検証用の」)
- どちらも無ければ「この実験は判定に使う数 (評価の行の数と, 常に最頻値か平均値を返すモデルと比べた数) を記録していません。」, 行が 0 なら「評価の行が 0 行です」, 回帰で差のある行が 0 なら「全ての行で誤差が同じです」(下の「文の誤った文字の数で数える表」では「全ての件で誤った文字の数が同じです」), 行が 10^9 を超えれば「判定に使う数が大きすぎます」(大きすぎる数は計算が溢れるか遅くなり, 相手の割合の丸めで誤った判定になるため). 判定の途中で予期しないエラーが起きたときは「評価を読めませんでした」にして警告のログに残し, 実験の画面と進捗の応答を止めない (判定は補助の情報のため)
- **比べる相手との差の表で判定する**: `trivial_<分割>` の表が無い実験 (グループ分け, 並べ替え, 似たものを探す, 効果の見積もり, 需要の予測と発注, 異常の検知など) は, 比べる相手との差の表で判定する. 差の表とは, `<指標>`, `<指標>_baseline`, `<指標>_diff` の 3 列と `better` を持つ評価 (ML-Found の docs/FORMAT.md の「比べる相手との表の形」). 学習・評価の段階の評価のタブは, `_diff` の列を良い・悪いで色分けする. この表で判定しないと, 結果の見出しは「判定できません」なのに評価のタブは「良い」と出て, ユーザーはどちらを信じればよいか分からない. 決まりは次の通り
    - 使う表: 守る指標 (`guard`) の表ではない, 1 行だけ (`kind` が `table`, `total_rows` が 1) の差の表で, 向き (`better`) を書いた `_diff` の列が 1 つ以上あるもの. 分割はテスト用 (`test`), 全てのデータ (`all`. テスト用に分けないグループ分け), 検証用 (`valid`) の順に探し, 同じ分割では評価の名前の順で最初の表を使う. 学習用の分割では判定しない
    - 向き: `<指標>_diff` の向きは, `better` の `<指標>_diff`, `<指標>`, `<指標>_baseline` の順に書いてあるものを使う. 名前から決めない (書いた側が決めた向きだけで判定するため). 向きの無い列と, 値が有限の数でない列は使わない. ML-Dashboard の評価のタブは, `better` に無い列の向きを名前から決めることがある. そのため, `better` を書かない差の表では, タブは色分けし, 見出しは判定できない, という食い違いが残る. ML-Found と ML-Quest の雛形は `better` を書くので, 雛形の実験では起きない
    - 判定: 指標ごとに, 差が良い向きなら緑, 悪い向きなら赤, 差の大きさが 1e-12 以下なら黄. 表の判定は最も悪い指標の判定 (赤が 1 つでもあれば赤, 無くて黄があれば黄, 全て緑なら緑). 「最も手強い相手」と同じく, 良く見える指標だけで判定しないため. 差は 1 つの結果から出した値なので, 偶然で起きる見込みは求めない (`p_value` と `rows` は null). 見出しの赤は「比べる相手を下回りました」
    - 評価のタブとの合わせ方: タブは `_diff` の列ごとに色分けし, 表全体の色は出さない. そのため, `ari` が良くシルエット係数が悪い表では, タブは `ari` を緑, シルエット係数を赤にし, 見出しは赤になる. 見出しは最も悪い指標に合わせ, 下の文で指標ごとの良し悪しを書くので, タブの色と見出しは食い違わない
    - 文: 指標ごとに 1 文で「<分割>で数えた<指標の名前>は <値> で、<相手> (<相手の値>) より良い値でした。」(悪い向きは「悪い値でした」, 差が無ければ「と同じでした」). 指標の名前は分かるものだけ画面の言葉にする (文献の名前を先に出す. `ari` は「調整ランド指数 (ARI) の平均」, `ari_min` は「調整ランド指数 (ARI) の最も低い値」, `recall_at_k` は「Recall@K」, `ndcg` は「NDCG」, `presentation_auc` は「AUC (選んだ物を表示だけの物より上に並べた割合)」, `silhouette` は「シルエット係数」, `qini` は「Qini 係数」, `precision_at_k` は「Precision@K」, `order_cost` は「発注の損」など. 名前は `METRIC_NAMES` から引くので, 評価の表の列の名前と同じになる. `METRIC_NAMES` に無い指標は列の名前のまま). 相手は表の `baseline` (無ければ「比べる相手」). `chance` は「差を出したのは 1 つの結果だけなので、この差が偶然で起きる見込みは求めていません。」
    - `trivial_<分割>` の表があれば, そちらだけで判定する (行の数から偶然の見込みを求められるため)
- **選んだ指標で列ごとに判定する**: 表に `metric` のある行 (11 節の「問題の設定で選んだ指標で比べる行」) があれば, 次のように判定する. 列をまとめた数で判定すると, 単位の違う列では誤差の大きい列が判定をほぼ決め, 弱い列が埋もれるため. また, 問題の設定で選んだ指標と違う指標で判定すると, 画面に出す指標の値と判定が食い違うため
    - 使う行: 最初の `metric` のある行と同じ指標の行を, 正解の列 (`column`) ごとにまとめる. 次の行は飛ばす. `value` と `trivial_value` が 0 以上の有限の数でない行. `rows` が 1 以上の整数でない行. `diff_mean` か `diff_sd` に値はあるが, 数として壊れている行 (文字や nan. 差が null の行と見分けるため)
    - 文の部品は, 最良を選ぶ指標に `loss` を選んでも `cer` の行を書き, `cer` で判定する. `loss` は生成せずに数える値で, 出した文の良し悪しとは限らないため
    - 次のときは, `metric` の無い行だけで, 上の決まり (分類は二項分布, 回帰は符号検定) で判定する. 1. `metric` のある行が無い 2. 指標が `accuracy` (二項分布の判定がそのまま使えるため. `columns` は下の「accuracy の列」の決まりで足す) 3. 指標が `mae`, `rmse`, `loss`, `position_error`, `cer`, `accuracy` のどれでもない 4. `diff_mean` のある行のどれかで `rows` が 30 未満 (下の正規分布の近似が当てにならないため) 5. 使える行が 1 つも無い
    - 列ごとの判定: `diff_mean` のある行から, 差の割合 (下) が最も小さい相手 (最も手強い相手. 同じなら先の行) を選び, その行の行ごとの差の平均を検定する. 統計量 z = `diff_mean` / (`diff_sd` / √`rows`) を標準正規分布で比べる. 良い向き (MAE, RMSE, cross-entropy loss, 平均位置誤差, CER は差が負. CER の 1 件ごとの値は誤った文字の数で, 正解の文字の数はモデルと相手で同じなので, 差の平均の向きは CER の差の向きとそろう) の片側の確率が 0.05 未満なら緑, 悪い向きの片側の確率が 0.05 未満なら赤, 他は黄. `diff_sd` が 0 のときは, `diff_mean` が 0 なら黄 (どちらの片側も 0.5), 他は向きに合う側の片側の確率を 0 にする. 平均の差で検定するので, 判定の向きは画面に出す指標の値の向きと必ずそろう (符号検定は良かった行の数を比べるので, MAE が悪いのに上回ったと出ることがある)
    - 検定の近さ: t 分布を標準正規分布で近似するので, 30 行以上の表だけで使う. 行どうしを独立とみなすので, 時系列のように前後の行の差が似る (自己相関がある) 表では標準誤差が小さく出て, 差があると出やすい
    - 問題で答えた今のやり方の行 (`diff_mean` が null): 同じ行の差が無いので検定しない. モデルの値が相手より良くなければ (MAE などは `value` ≥ `trivial_value`), その列を赤にし, 相手をこの行にする (偶然で起きる見込みは求めない). 良ければ, この行は判定に使わず, 下の「差が小さい」にだけ使う. 別のデータで数えた目安の値なので, この行を最も手強い相手に選ぶと, 平均などの相手 (差があるとは言えない相手) が判定から外れるため
    - `metric` の無い行の, 問題で答えた今のやり方の行 (`trivial_error` か `trivial_rate`): 上の「別のデータで数えた相手」の決まりで赤になり, 列ごとの判定が赤でなければ, その赤の判定 (文も `metric` の無い行のもの) を返す. 今のやり方を選んだ指標と違う指標で答えると, `metric` のある行に今のやり方の行が無いので, 負けたことが判定から外れないようにするため. `columns` には, 今のやり方と比べた結果 (指標は回帰が `error_name`, 分類が accuracy. `level` は `bad`) を入れる. 正解の列が 1 つなら, その列の結果をこれに替える. 複数なら, 列の名前を「全ての列」にして後ろに足す (この行は列をまとめて数えた値のため)
    - 差の割合: 1 − モデルの値 / 相手の値 (文献の skill score. 正ならモデルが良い). accuracy は誤り率で 1 − (1 − モデル) / (1 − 相手). 割る数 (相手の値か相手の誤り率) が 0 なら, モデルも 0 のとき 0, 他は null にし, 最も手強い相手とみなす
    - 差が小さい (`small`): 判定が緑の列で, 差の割合が 0.2 未満なら真. 差の割合は, 判定に使った相手と, モデルが勝った問題で答えた今のやり方のうち, 最も小さいものを使う (そのため `skill` が 0.2 以上でも真のことがある). 全体の判定の色は変えない (差があることは確かなため). 差は確かだが小さい列であることを, ユーザーが分かるようにする
    - 列の語 (`label`): 列ごとの判定を画面に出す語. 緑は「上回る」, 黄は「差がはっきりしない」, 赤は「下回る」, 灰は「判定できない」. 緑で `small` が真の列は「差が小さい (<差の割合>%)」にし, 差の割合は四捨五入する. `skill` が 0.2 以上か null のときは割合を付けずに「差が小さい」にする (問題で答えた今のやり方との差で小さいとしたときに, 「差が小さい (35%)」と境と食い違うため). 語と境は `COLUMN_LABELS` (判定の短い名前 `LEVEL_NAMES` と同じ表), `SMALL_LABEL`, `SMALL_SKILL` に置き, `column_label(level, small, skill)` が決める. 学習・評価の段階の列の表と推論の段階の結論の画面は, 写さずにこの語を使う (片方だけ直して 2 つの画面の語が食い違わないため). 保存した判定の辞書から読み直すときも, `column_label` に辞書の値を渡せば同じ語になる
    - 判定の名前: 判定 (`level`. good, unclear, bad, unknown) を短く呼ぶ所 (列の語, 結果の一覧の絞り込みなど) は `LEVEL_NAMES` の名前 (上回る, 差がはっきりしない, 下回る, 判定できない) を使う. 判定を良し悪しの 1 語で添えるバッジ (「学習の評価: 良い」など) は `LEVEL_BADGES` の名前 (良い, 注意, 失敗, 判定できない) を使う. どちらも `ml_quest.verdict` に置き, 学習・評価の段階, 推論の段階, スマホは写さずにこの名前を使う
    - accuracy の列: 列ごとに, `metric` の無い行の判定と同じ決め方 (当たりの数を二項分布で比べ, 上回る側の片側の確率が最も大きい相手. 同じなら先の行) で相手を選ぶ. 列の判定 (`level`) と `p_value` は全体の判定と同じにする (列ごとに検定し直さず, 全体の判定と食い違わないようにするため). `small` はこの相手との差の割合で決める
    - 全体の判定: 一番悪い列の判定 (赤が 1 つでもあれば赤, 無くて黄があれば黄, 全て緑なら緑). 良く見える列だけで判定しないため. 文に出す列は, 全体と同じ判定の列のうち, 良い向きの片側の確率が最も大きい列 (同じなら先の列). `p_value` はその列の観た差の向きの片側の確率, `rows` は使った行の `rows` の最も大きい値. 見出しは上の表のとおり. ただし文に出す列を問題で答えた今のやり方で赤にしたときは「比べる相手を下回りました」
    - 文 (列が 1 つ): 「<分割>の <N> 行で、問題の設定で選んだ <指標> は <モデルの値> でした。同じ <N> 行で、この値は、<相手>の <相手の値> より良い値です。」. 赤は「より悪い値です。」, 黄は 2 文目を「<相手>は <相手の値> で、差があるとは言えません。」にする. N は相手の行の `rows` (`cer` は件で数える. 上の「文の誤った文字の数で数える表」). 相手が 2 つ以上なら「比べた相手のうち、最も手強い相手と比べた結果です。」を足す (常に同じ値を返す相手でない相手もいれば, 上の「最も手強い相手」の `HARDEST_NAMED` にする). 問題で答えた今のやり方で赤にした列は, 2 文目を「<相手> (<相手の値>) より悪い値です。」(同じ値なら「と同じ値です。」) にし,「今のやり方の値は別のデータで数えたので、目安です。」を足す
    - 文 (列が 2 つ以上): 「<分割>の <N> 行で、問題の設定で選んだ <指標> を列ごとに比べました。」の後に, 緑でない列ごとに「<列> は、<相手>と差があるとは言えません。」を続ける. 赤は「<列> は、<相手>より悪い値です。」, 問題で答えた今のやり方で赤にした列は「<列> は、<相手> (<相手の値>) より悪い値です。」(同じ値なら「と同じ値です。」) に目安の文を足す. 全て緑なら「列ごとの結果は次のとおりです。」(見出しと同じことを繰り返さないため). N は `rows`. 列ごとの値は `columns` で返し, 表にするかは呼ぶ側が決める. 差が小さい列は文に書かない (呼ぶ側が `small` から出す)
    - 偶然で起きる見込みの文: 列が 1 つなら, 下の「計算」の文を使う. 列が 2 つ以上なら, 「この差」の代わりに文に出す列の名前で「<列> の差」と書く (「temp_mean の差が偶然で起きる見込み: 10 回に 1 回ほど。」「temp_mean の差は偶然でもよく起きます。」). 文に出す列を問題で答えた今のやり方で赤にしたときは「別のデータで数えた値との比較なので、偶然で起きる見込みは求めていません。」
    - 指標の名前は表の `metric_name` (無ければ `metric`) をそのまま使う (訳さない)
    - 前の実験への影響: 指標の行が無い表 (指標の行を書く前の雛形の表) は, 学習し直すまで判定が変わらない. ただし, 問題で答えた今のやり方の行と他の行が混ざった表は, 学習し直さなくても判定がより厳しくなる (上の「分類か回帰かは列で決める」の null の列の扱いで, 平均などの行を飛ばさなくなるため)
- **成功の基準とのそろえ方**: 判定の指標と比べる相手は, 問題の設定で答えた成功の基準 (何で測るかと, 何より良ければよいか) にそろえる. 学習・評価の段階と推論の段階は, 同じ指標, 同じ相手, 同じ検定で判定する. 段階ごとに指標や相手が違うと, 片方は上回ったと出て, もう片方は確認できないと出て, 使う人はどちらを信じればよいか分からなくなるため
    - 指標: 意思決定の型を選んだ問題は, 決めた損得で数えた損 (対象を選ぶ型は得). 損得は使う人が課題の言葉で決めた物差しで, 結論の画面もこの損で答えるため. 選んでいない問題は, 最後の段の最良を選ぶ指標 (`ml.parts.<番号>.evaluation.metric`. 上の「選んだ指標で列ごとに判定する」)
    - 相手: 問題の設定で答えた今のやり方 (データの上で書いた `action.current` か段の `current`. 値で答えた `evaluation.current` は上の「別のデータで数えた相手」) と, 常に同じ答えか同じ行動を返す相手. この中で最も手強い相手で判定する. 今のやり方をデータの上で書いていない問題は, 判定の文に比べていないことを書く (上の「今のやり方と比べなかったこと」)
    - 成功の基準の文 (`verification.success`) と課題の指標 (`issue.kpi`) は, 形の決まらない文と業務の数なので, 判定の計算には使わない. 推論の段階が, 結論の理由に判定と並べて出す
    - 段に分けた問題では, 最後の段の判定を, 前の段の予測を入れて数え直す (推論の段階の「段をつないだバックテスト」). 後ろの段は学習では本当の観測で学ぶので, 段ごとの判定は, 段をつないだ結果より良く出るため. 数え直した損の差の表は, 下の「損の差で判定する」と同じ形で渡し, 同じ関数で判定する. 段に分けた問題で学習・評価の段階が出す判定は, その段だけで数えたもので, 段をつないだ判定と違いうる. 呼ぶ側はそのことを判定に添える (ML-Studio の docs/DESIGN.md の R33)
- **損の差で判定する**: 意思決定の型を選んだ問題の雛形は, 判定の表 (`trivial_<分割>`) と同じ分割で, 損の差の表 `evaluations/decision_<分割>.json` を書く. この表があれば, 全体の判定 (`level`, 見出し, 文, `p_value`) はこの表で決める. 指標の判定 (`trivial_<分割>` の判定) は `metric_verdict` に入れて返し, 列ごとの結果 (`columns`) もそのまま返す. 学習の当たり方を見る参考として, 画面に並べて出すため. 損の差の表が無い実験は, 今までどおり指標で判定する
    - 表の行: 1 行が 1 つの相手. 列は `rows` (数えた行の数), `value` (モデルの答えどおりに行動した損の合計), `trivial_name` (相手の名前. 「いつも傘を持っていく」など), `trivial_value` (相手の損の合計), `diff_mean` と `diff_sd` (行ごとの損の差 (モデル − 相手) の平均と標準偏差. 標準偏差は n − 1 で割る. 雛形の torch の `std()` と同じで, 推論の段階が表を作るときも同じ式にする), `diff_counts` (差の値と行の数の組の並び `[[値, 行の数], ...]`. 値は小数 9 桁に丸める. JSON のキーにすると, 小数の値の書き方で同じ値が分かれるため. 値の種類が 64 以下のときだけ書く), `better` (損は `lower`, 得は `higher`), `unit` (数え方. 「日」など. 任意), `where` (数えた所の言い方. 任意. 数の前に置く句で, 推論の段階が作る表の「答え合わせできた」「段をつないだテスト用の」, 損得を列の名前で書いた問題の「損得の値が分かるテスト用の」など. 無ければ「テスト用の」のように分割の名前に「の」を付けた句), `trivial_answer` (相手が常に答える値. 任意. 量を決める型の学習用の分位点の相手だけが数で書き, 他の相手は null にするか, 列を書かない. 判定には使わない), `reason` (判定できない理由. 任意. 画面に出す 1 文. 書く側が表の前提を満たさないと分かったときだけ書き, この列があれば他の列によらずその相手は判定できない (灰). 他の相手は null にするか, 列を書かない. 価格の最適化の雛形が, 値段の記録が前提を満たさないときに書く)
    - 書く相手: 振り分けると対象を選ぶでは, 常に行動する相手と常に行動しない相手. 量を決めるでは, 常に学習用の分位点を答える相手. 発注の判断では, 前の期間と同じ数を発注する相手と, 常に学習用の需要の分位点を答える相手. 値段の判断では, 今の値段のまま売る相手. 振り分ける, 対象を選ぶ, 量を決めるでは, 今のやり方をデータの上で書いていれば, その相手も書く
    - 相手の選び方: 相手ごとに下の検定をし, 上回る側の片側の確率が最も大きい相手 (最も手強い相手. 同じなら先の行) で判定する
    - 検定: 行ごとの損の差の平均が 0 より良い向きか悪い向きかを, 片側で見る. 境は 0.05 (他の判定と同じ). `diff_counts` がある表は, 行の数によらず, 差の符号を入れ替える並べ替え検定 (sign-flip) で確率を求める. 行の数によらず並べ替え検定にするのは, 差が −1, 0, +5 のように偏った値を取る表では, 30〜50 行の正規分布の近似が良い向きに外れて緑が出やすく, 行の数の境の前後で判定が飛ぶためである. 計算は, 値ごとの二項分布をたたみ込んで和の分布を作る. 損得が決まった値の振り分けでは, 差は 3 つほどの値しか取らないので, 548 行でもすぐ求まる. `diff_counts` が無い表, たたみ込んだ和の種類が 100,000 を超える表, たたみ込みで足す項が合わせて 2,000,000 を超える表は, 30 行以上なら上の「選んだ指標で列ごとに判定する」と同じく差の平均を標準正規分布で見る. 30 行未満なら判定できない. 理由は, `diff_counts` が無い表では「行が少なく、損の差の値ごとの数を記録していないので判定できません。」, 和の種類か足す項が多すぎる表では「行が少なく、損の差の値の種類が多すぎるので判定できません。」. 足す項の上限は, 判定が進捗の GET のたびに求め直されるので, 1 回を 1 秒ほどに収めるため (値が 64 種類で 30 行ずつの表は, 上限が無いと 10 秒を超える)
    - 検定の前提: 並べ替え検定の確率は, 差の分布が 0 を中心に対称と仮定したときの正確な確率で, 差の平均が 0 というだけの仮定のもとでは近似になる. 行どうしを独立とみなすのは, 上の「検定の近さ」と同じ. 時系列のように前後の行の差が似る表では, 差が無くても差があると出やすい
    - 多重比較: 赤は最も手強い相手でだけ見て, 相手の数で境を補正しない. 損の差の表の相手は 3 つまでで, 赤が出る率が 0.05 を超える分は小さいため. 緑は全ての相手を上回ることを言うので, 補正は要らない
    - 行の数の下限は置かない. 行が少ないときも, 他と同じく確率で緑, 黄, 赤を決める (少ないときは差がはっきりせず, 黄になりやすい). 行が少ないことは, 確率の大きさに表れるため. 判定できない (灰) のは, 数が無いか形が違うときと, `diff_counts` の無い表と, 和の種類か足す項が多すぎる表が 30 行未満のときと, 書く側が `reason` を書いたときだけにする
    - 符号検定 (良かった行の数を比べる) は使わない. 損の大きさは行ごとに違うので, 良かった行が多くても損の合計は大きいことがあるため (見逃しの損が 5, 空振りの損が 1 のとき, 空振りを避けた 8 日と見逃した 2 日では, 良かった日は多いが損は 2 大きい)
    - 例: 傘の課題で答え合わせできた 11 日 (見逃しが 2 日, 空振りを避けた日が 8 日, 損は 10 と 8) は, 悪い向きの片側の確率が 0.43 で黄になる. テスト用の 548 日 (損は 174 と 414) は緑になる
    - 文: 「問題の設定で決めた損得で数えると、<数えた所> <N> <数え方>の損は <値> でした。同じ <N> <数え方>で、<相手>の損は <相手の値> でした。モデルの答えどおりに行動した方が、損が小さくなります。」. 赤は最後の文を「モデルの答えどおりに行動した方が、損が大きくなります。」にする, 黄は 2 文目を「<相手>の損は <相手の値> で、差があるとは言えません。」にする. 得の表は「損」を「得」に, 「小さく」と「大きく」を入れ替える. 数え方が無ければ「行」. 相手が 2 つ以上なら「比べた相手のうち、最も手強い相手と比べた結果です。」を足す. 偶然で起きる見込みの文は下の「計算」と同じ

**計算**:

- 分類: 相手の accuracy p0 = `trivial_correct / rows` (最頻値は学習用の割合で決め, 評価の行で測る). モデルの当たりの数 k を二項分布 B(n, p0) で比べ, 上回る側は P(X ≥ k), 下回る側は P(X ≤ k). 上回る側が 0.05 未満なら緑, 下回る側が 0.05 未満なら赤, 他は黄. p0 = 1 で k < n は赤, k = n は黄 (どちらの片側も 1)
- 回帰: 行ごとの絶対誤差の符号検定. 差のある行 m = `better_rows + worse_rows` のうちモデルが良い行の数を B(m, 0.5) で比べ, 決め方は分類と同じ
- 選んだ指標の行: 行ごとの差の平均の検定 (上の「選んだ指標で列ごとに判定する」). 標準正規分布の片側の確率は `math.erfc` で求める (外のライブラリに依存しないため)
- 損の差の表: `diff_counts` があれば, 差の符号を入れ替える並べ替え検定で, 差の値 v ごとに行の数 c から v × (c − 2X) (X は二項分布 B(c, 0.5)) の分布を作り, 値の順にたたみ込む. 片側の確率は, 観た和以下と観た和以上の確率. 損の表 (`better` が `lower`) は観た和以下が良い向き, 得の表 (`higher`) は観た和以上が良い向き. 和を比べるときは, 浮動小数の丸めで観た和を落とさないように, 1e-9 × (差の絶対値の和) の幅を許す. 差が 0 の行は和を変えないので数えない. `diff_counts` が無ければ, 選んだ指標の行と同じ検定
- 二項分布の確率は `math.lgamma` の対数で求める (行が多いと浮動小数の積が 0 になるため). 平均より外側の片側だけを, 先頭の項に比べて 1e-17 を下回るまで k から外へ足し, もう片側は 1 から引いた残りに k の項を足す (行の数に比例して重くならず, ML-Studio が何度も読む進捗の GET を軽く保つため)
- 分類の p0 は評価の行で測った値を決まった値として扱う近似. モデルと単純な答えは同じ行で比べるので, 厳密には食い違った行の数で比べる (McNemar の検定) が, 今の記録の列 (当たりの数だけ) で比較できるようにする
- 文の「偶然で起きる見込み」は, 観た差の向きの片側の確率 p (k/n ≥ p0 なら上回る側, そうでなければ下回る側. 回帰は better ≥ worse なら上回る側) を「N 回に 1 回ほど」にする. N は 1/p を 1, 2, 3, 5, 10, 20, 50, 100, 1000 のうち対数で最も近いもの (比の大きさで丸めるため). 1/p が 1000 を超えれば「1000 回に 1 回もない」. p が 0.5 以上なら回数にせず「この差は偶然でもよく起きます」とする (「1 回に 1 回ほど」は読みにくく, 差が無い場合も「この差」の回数になるため)
- 文の数: accuracy は百分率で小数 1 桁 (「41.7% (5/12)」)
- 文の句読点: 画面の文なので「、」「。」にする (見出しは句点を付けない)

**応答** (`Verdict`): `level`, `title` (見出し), `text` (数を入れた 1 文), `chance` (「この差が偶然で起きる見込み: …」か「この差は偶然でもよく起きます」. 判定できなければ null), `reason` (判定できない理由. 判定できれば null), `split` (`test`, `valid`, `all` か null), `rows`, `p_value` (観た差の向きの片側の確率. 判定できなければ null), `columns` (選んだ指標で列ごとに判定した結果の並び. 列ごとに判定しなかったときは空. `metric` の無い行の問題で答えた今のやり方に負けたときは, その結果も入る. 上の「選んだ指標で列ごとに判定する」. 正解の列が複数のときに足す「全ての列」の結果は, 実際の列の名前ではなく, 指標も他の列と違うことがある. この結果の `p_value` は null). `columns` の 1 つは `column` (列), `metric` と `metric_name` (指標と画面の名前), `value` (モデルの値), `trivial_name` と `trivial_value` (最も手強い相手の名前と値), `skill` (差の割合. 求められなければ null), `level` (列の判定), `small` (差が小さいか. 問題で答えた今のやり方との差の割合も含めて決める), `p_value` (観た差の向きの片側の確率. 検定しなければ null), `rows` (相手の行の数), `label` (画面に出す列の語. 上の「列の語」. `to_dict()` が足し, `ColumnVerdict` では `label()` で読む). `measure` (何で判定したか. 損の差の表は `decision`, 他は `metric`), `metric_verdict` (損の差で判定したときの, 指標の判定. 同じ形の辞書で, 他は null). 文は呼ぶ側の画面と進捗の応答で同じものを使うため, この判定が作る. 返す型は `Verdict` (`to_dict()` で辞書にできる).

| 判定 | 文の例 |
| --- | --- |
| 赤 (分類) | テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、常に「no」を返すモデルでも 75.0% 当たります。 |
| 黄 (分類) | テスト用の 12 行で、accuracy は 66.7% (8/12) でした。同じ 12 行で、常に「no」を返すモデルは 75.0% です。 |
| 緑 (分類) | テスト用の 120 行で、accuracy は 85.0% (102/120) でした。同じ 120 行で、常に「no」を返すモデル (75.0%) を上回りました。 |
| 回帰 | テスト用の 50 行のうち、常に平均値 (12.3) を返すモデルより誤差が小さい行が 32 行、大きい行が 16 行でした。 |
| 黄 (選んだ指標. 列が 3 つ) | テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。temp_mean は、今のやり方 (前の日と同じ) と差があるとは言えません。この判定は、常に同じ値を返すモデルと、今のやり方 (前の日と同じ) とだけ比べています。 |
| 黄 (文字起こし. 微調整の前のモデルとも比べた 4 件) | テスト用の 4 件のうち、常に学習用で最も多い文「low」を返すモデルより誤った文字の数が少ない件が 0 件、多い件が 4 件でした。比べた相手のうち、最も手強かったのは常に同じ値を返すモデルです。この判定は、常に同じ値を返すモデルと、微調整の前のモデルとだけ比べています。 |
| 緑 (選んだ指標. 列が 1 つ) | テスト用の 548 行で、問題の設定で選んだ cross-entropy loss は 0.297 でした。同じ 548 行で、この値は、常に学習用の割合 (no 70.8%、yes 29.2%) を返すモデルの 0.562 より良い値です。 |
| 緑 (損の差. 傘の課題の 2 段目) | 問題の設定で決めた損得で数えると、テスト用の 548 日の損は 174 でした。同じ 548 日で、いつも傘を持っていく場合の損は 414 でした。モデルの答えどおりに行動した方が、損が小さくなります。比べた相手のうち、最も手強い相手と比べた結果です。 |
| 黄 (損の差. 答え合わせできた 11 日) | 問題の設定で決めた損得で数えると、答え合わせできた 11 日の損は 10 でした。いつも傘を持っていく場合の損は 8 で、差があるとは言えません。 |

`trivial_answer` が無ければ「常に最頻値を返すモデル」「常に平均値を返すモデル」と書く.

分類の文は, 相手の値も同じ行で数えたときは 2 文目の頭に「同じ N 行で、」を付ける. 呼ぶ側の画面は, 推論した表で測った accuracy など別のデータの数と並べて出すので, 相手の値がモデルの accuracy と同じ行の数だと分かるようにするため. 相手の値を別のデータで数えたとき (`trivial_rate`. 「今のやり方の値は別のデータで数えたので、目安です。」を添える) は付けない. 回帰の文は 1 文で行の数を言うので付けない.

**呼び方と文の持ち方**:

- 入口は `verdict_of(evaluations)`. 評価は `name`, `split`, `kind`, `rows`, `total_rows` (差の表で判定するときは, 任意で `columns`, `better`, `baseline`, `guard` も) を持つもの (`Evaluation` か, 同じ属性を持つ呼ぶ側のモデル) の並びで渡す. 返す `Verdict` の文 (`title`, `text`, `chance`, `reason`) は, 呼ぶ側が作り直さずにそのまま画面に出す. 呼ぶ側が持つのは, 判定を応答や画面に入れる形だけ (評価のファイルは `read_verdict(run_dir)` が読むので, 場所, 大きさの上限, リンクの扱いは呼ぶ側に写さない)
- 文はこのライブラリが持つ. 判定の文は画面の文 (敬体の「です・ます」, 句読点は「、」「。」で, 文を「。」で閉じる. 見出しは句点を付けない) で, ML-Dashboard と ML-Provide のどちらも同じ文を出すため. 呼ぶ側が文体を変えたければ, 文を作り直さず `level`, `split`, `rows`, `p_value` の値から自分の文を作る. 画面の他の文 (要約など) の文体は呼ぶ側が決める
- **評価のファイルの読み方** (`verdict_files.py`): `read_verdict(run_dir)` は `evaluations/` から判定に使う名前 (`trivial_test`, `trivial_valid`, 損の差の表の `decision_test`, `decision_valid` と, 今のやり方と比べなかったことの `current_untested`. 大文字と小文字を区別しない) のファイルを読む. `current_untested` だけなら判定に使う名前のファイルは無いとみなす. どちらも無ければ, 比べる相手との差の表を探すため, 他の評価のファイルを名前の順に先頭の `MAX_COMPARE_FILES` (64) 個まで読む. 大きさの上限は下の `MAX_EVALUATION_BYTES` のまま (ML-Dashboard の評価のタブと同じ. 違うと, 説明の長い 1 行の表で, 実験の画面は判定を出すのに進捗は灰になるため). 進捗の GET のたびに読み直さないように, 読んだ結果 (1 行の表の評価か, 差の表になれないこと) をファイルの場所, i-node, 大きさ, 更新の時刻 (mtime と ctime) ごとにキャッシュする (`COMPARE_CACHE`). キャッシュが効かない最初の 1 回は, 最悪で 20 MiB のファイルを 64 個読むので重くなりうる. 評価のファイルが 64 個を超え, 差の表が名前の順で後ろにある実験だけは, 実験の画面と進捗の判定が食い違う. 読んだ評価を `verdict_of` に渡して `Verdict` を返す. 評価の無い実験は `NOT_RECORDED`, 調べられない場所や, 深すぎる入れ子などの予期しないエラーは `UNREADABLE`. 読み方は次の決まりを全て守る (ML-Dashboard の評価のタブも, 同じモジュールの関数 (`read_plain_file`, `open_plain_dir`, `evaluation_problem` など) で読む)
    - `evaluations/` とファイルはリンクを辿らず (`O_NOFOLLOW`), 待たずに (`O_NONBLOCK`) 開き, 開いたものが普通のファイルかを確かめてから読む (確かめてから読むまでの間に, リンクや FIFO に替わっても, 外のファイルを読まず, 読み込みで待ち続けないようにするため). `dir_fd` を使えない環境 (Windows など) では, `lstat` で確かめたファイルと開いたファイルのデバイスと i-node を比べる
    - 1 つのファイルは `MAX_EVALUATION_BYTES` (20 MiB. ML-Found の同名の値と同じ. このライブラリは ML-Found に依存しないので値をコピーする) まで. 超えるファイルは飛ばす
    - 一時ファイル (`.` で始まる) とディレクトリは数えず, ファイルの名前の順に読む. 壊れた JSON, 辞書でない JSON, 形 (名前, 列, 行) か名前 (中の `name` がファイルの名前と同じで, 英数字と `_ . @ -` だけ) の合わないファイルは飛ばす. 悪いファイルだけが残れば `NOT_RECORDED` と同じ
    - 評価の表は列だけに絞り, 行は先頭の 2000 行まで残す (`total_rows` は元の行の数)
- **読む処理の置き場所**: 判定の表を書く雛形と判定の計算がこのライブラリにあるので, 読む処理もここに置く (表の形と読み方の決まりが同じ所で変わる). ML-Found は torch と NumPy に依存し, 推論の段階の ML-Provide が持ちたくない. ML-Found の `load_evaluations` は名前と形を確かめず, 読めなかったファイルの理由も返さない. ML-Dashboard と ML-Provide に別々に持つと, 安全の決まりを直すときに片方が古くなる
- 判定できない理由 (`NOT_RECORDED`, `BAD_SHAPE`, `NO_ROWS`, `NO_DIFFERENCE`, `UNREADABLE`, `TOO_LARGE`) と, 判定できないことを返す `unknown(reason)` も公開する (呼ぶ側が評価を読めなかったときに同じ灰の判定を返すため)

### 意思決定の当てはめ方

問題の設定で決めた意思決定 (`action.decision`) を, 学習・評価の段階と推論の段階が同じやり方で当てはめるための約束. 段階ごとに当てはめ方が違うと, 同じ損得で数えたと書いた数どうしが食い違い, ユーザーが誤って読む (学習の結果の見逃しと空振りは確率 0.5 で数え, 推論は損の比から決めた境目で答える, など). 決まりは `ml_quest.apply` が持ち, 各段階は式や判定を自分で組み立てずにこの関数を呼ぶ (結果の良し悪しの判定と同じ形). ファイルは読まない.

**境目** (`decision_threshold(decision)`): 意思決定の損得から, 行動するかを決める境目を返す. 引数は問題の設定の `action.decision` か, 受け渡しの推論の `decision` (どちらを渡しても同じ値). 式は ML-Inference の意思決定の型と同じ.

| 型 | 比べる値 (`measure`) | 境目 (`value`) | 境目と同じ値で行動するか (`inclusive`) |
| --- | --- | --- | --- |
| 振り分ける (`triage`) | 当たりの確率 (`probability`) | false_alarm / (miss + false_alarm) | する (`True`. 境目以上で回す) |
| 対象を選ぶ (`select`. 効果は防げる割合) | 当たりの確率 (`probability`) | cost / (value × effect) | しない (`False`. 見込みの得が正の行だけ) |
| 対象を選ぶ (`select`. 効果は確率の差) | 確率の差の大きさ (`uplift`) | cost / value | しない (`False`) |
| 量を決める (`quantity`) | 分位点の水準 (`quantile`) | under / (under + over) (丸めない. ML-Inference は百分位に丸めて分位点を選ぶ) | `None` |
| 発注の判断 (`order`) | 分位点の水準 (`quantile`) | shortage / (shortage + holding) (10 進の表記どおりに求める) | `None` |

- 返す値は `type`, `measure`, `value`, `inclusive`, `name` (境目の名前. 損得の値の幅の決め方の値の名前と同じ. 名前の表は `THRESHOLD_NAMES`)
- 次の場合は `None`: 意思決定が無いか, 境目の無い型 (`none`, `move`, `treat`, `price`, `search`). 使う損得に列の名前で書いた値がある (行ごとに境目が変わる). 割る数が 0 以下 (損が 2 つとも 0, 価値か効果が 0 など. 発注の判断は損のどちらかが 0 以下)
- 件数と費用の上限 (`budget`, `budget_cost`, `capacity`) は境目に入れない. 上限は, 推論の段階が境目を越えた行から得の大きい順に選ぶときに使う
- 使う所は次のとおり
    - 損得の値の幅 (`decision_sensitivity`) の決め方の値 `rule`
    - 需要の予測と発注で学ぶ水準に足す τ
    - 列の予測の分類の雛形が書く見逃しと空振りの表 (11 節の「列ごとのずれの表と見逃しと空振りの表」). 学習・評価の段階は表の数を数え直さず, 列 `threshold` の境目と一緒に出す
    - 推論の段階が境目を画面に出すときと, 損得を変えて試すとき

**結論の型** (`conclusion_scope(problem)`): 推論の結論が何を言うかを, 問題の設定の答えから決める. 新しい問いは足さず, 今ある答え (段ごとのタスク, 正解の種類, 作り方) から決める.

| 結論の型 (`scope`) | 名前 (`name`) | 条件 | 結論が言うこと |
| --- | --- | --- | --- |
| `latest` | 最新の答え | 時刻の順に先を予測する段がある (時系列の予測 `task: forecasting` か, 需要の予測と発注) | 時刻の列が最も新しい行 (系列を分ける列があれば系列ごとに最も新しい行) の答え. 推論した他の行の答えと答え合わせは, その根拠に回す |
| `batch` | まとめて振り分けた結果 | 先を予測する段が無い | 推論した全ての行をまとめて振り分けた結果 (行動する件数, 見込みの損得の合計) |

- 返す値は `scope`, `name`, `time_column`, `series_by`, `part`. `time_column` は最新の行を決める時刻の列 (時系列の予測は `time_column`, 需要の予測と発注は `demand.date`. `batch` と, 答えていない場合は `None`). `series_by` は系列を分ける列 (時系列の予測は `series_by`, 需要の予測と発注は `demand.product` の 1 つ. 無ければ空). `part` は時刻の列を決めた段の番号 (`batch` は `None`)
- 段に分けた問題は前の段から順に見て, 最初に見つかった先を予測する段の列を使う. 傘の課題は 1 段目が時系列の予測なので, 最後の段が分類でも `latest` で, 時刻の列は 1 段目の時刻の列 (段をつないだ推論の入力の行は 1 段目の行)
- 時系列の予測でない分類と回帰は, 時刻の順で分けて確かめる列 (`split_time_column`) があっても `batch`. 時刻の順に分けるのは学習の確かめ方で, 推論する行はそれぞれ別の対象のため (申し込みごとの審査など). 最新の 1 行で動く課題は, 時系列の予測の段を置いて答える
- 機械学習を使わない問題と, 役割を答えていない問題は `None`. バージョン 1 と 2 の問題の設定は, バージョン 3 に移してから決める (元は変えない)
- 何期先の答えか (`horizon`) は受け渡しの推論の `horizon` で読む. 結論の型は, 結論にどの行を使うかだけを決める
- 推論の段階 (ML-Provide) は, `latest` なら結論の頭を最新の行の答え (傘の課題なら「12/12 は傘を持っていく」) にし, `batch` なら振り分けた件数と見込みの損得の合計にする. 学習・評価の段階の見逃しと空振りは, どちらの型でも評価の全ての行で数える (1 行ごとの答えの当たり外れを見るため)

## 11. 雛形

`make_project(problem, path)` は ML-Found のプロジェクトの雛形を書き出す. 段に分けた問題は段ごとに書き出す (5 の節の「段に分けた問題」の「雛形」). 雛形を組めない確認の `error` があればエラー. 雛形を組める `error` (問題の設定の確認の一部と, 入れたデータの確認) は, 「それでも書き出す」と指定すれば (`accept_errors`) 書き出せる (下の「残っている直すところ」). 既にあるファイルは上書きしない (`overwrite=True` で上書き).

`skeleton_type(problem)` は, 書き出す雛形の型の名前 (`SKELETON_TYPES` のどれか. 機械学習を使わないなら `None`) を返す. 書き出しの組み立てと同じ順で役割を見分ける (`policy` 方策, `rank` 並べる, `group` まとめる, `anomaly` 異常の検知, `uplift` 効果の見積もり, `price` 価格の最適化, `demand` 需要の予測と発注, `table` 表の生成, `generate` 画像の生成, `items` 画像の領域と点群, `assembly` 部品の組 (14 の節の「部品の組で組み立てる雛形」), 他は `column` 列の予測). 画面 (ML-Pathfinder) は書き出すダイアログの説明をこの名前だけで出し分け, 役割を見分ける決まりをコピーして持たない (型を足したときにコピーが古くならないように). 書き出せるかは `project_error` が決め, この型は書き出せない問題の設定にも返る

```
<プロジェクト>/
├── problem.yaml                # 問題の設定のコピー (元の場所 origin がある)
├── README.md                   # 課題の要約と, 次にすること (データの分析, モデルの作成・選定, 学習・評価)
├── configs/
│   ├── default/train.yaml      # 必要な機能 (requires), 指標から monitor と mode. データセットとモデルの定義の場所
│   └── experiment/train.yaml   # 空の差分
└── train.py                    # 学習のスクリプト
```

- **元の場所**: `make_project(problem, path, origin=...)` は, 元の問題の設定 (`problem.yaml` か, それがあるディレクトリ) の絶対パスを, プロジェクトの `problem.yaml` の `origin` に書く. 学習のスクリプトは実験のディレクトリにこのファイルをそのままコピーするので, 実験のコピーからも元が分かる. `origin` を省くと, 渡した問題の設定の `origin` をそのまま残す (コピーから書き出し直しても元を指す). 書き出すプロジェクトの `problem.yaml` そのものを元にするのはエラー (コピーが自分を指すため). 画面 (ML-Pathfinder) は保存場所の `problem.yaml` を渡す
- 学習のスクリプトは, ML-EDA のデータセット (`outputs/dataset`) を読み, ML-ModelControl の定義 (`models/model.yaml`) からモデルを組み立て, ML-Found で学習し, テスト用の分割で評価し, 今のやり方と比べ (下の「今のやり方との比べ」), ML-Inference の推論パッケージを実験の中に作る (問題の設定の意思決定と結論を既定値にする)
- **学習用の DataLoader**: 全ての雛形の学習のスクリプトは, 学習用の分割の行を混ぜる DataLoader を `make_train_loader` (`loaders.py` の 1 つの文をスクリプトに足したもの) で作る. Trainer に渡す DataLoader, 部品の組の `main` の DataLoader, 頭だけ学習した相手を作る `train_head` の DataLoader の全てに使う. 件数をバッチの大きさで割った余りが 1 のときだけ最後のバッチを捨てる. 使う人が定義に入れる BatchNorm1d は, 学習の状態で 1 件のバッチを受けると止まるため. 余りが他の数のときはデータを無駄にしないよう捨てない. 検証とテストの DataLoader は評価の状態で回すので変えない
- **モデルの定義のコピー**: 学習のスクリプトは定義を自分でコピーしない. ML-Found の `start_experiment` が config の `model.spec` の定義を実験に `model_spec.yaml` としてコピーし, 中身の sha256 を `source.yaml` に記録する (コピーする処理を 2 か所に持たないように). 学習のスクリプトは, 定義のファイルがあるか (列の予測は無ければ止まり, ファイルの組は仮のモデルで学習する) と, 定義にエラーが無いか (ML-ModelControl の `validate` の `error`. エラーメッセージを並べて止まる) を `start_experiment` の前に確かめる (エラーの定義で, 学習しない実験の出力先が残らないように. 外部の重みのファイルが読めるかは組み立てるときに分かる). その後に `Experiment` の `model_spec_path` (コピーした場所) からモデルを組み立て, 推論パッケージ (ML-Inference の `make_bundle`) にも同じコピーを渡す. コピーから組み立てるときは, 定義の中の相対の参照 (外部の重み `weights.path` など) の起点に, コピーした元の定義のディレクトリ (`model_spec_source.parent`) を `build_model` の `base_dir` に渡す (ML-Found は定義のファイルだけをコピーし, 参照するファイルはコピーしないため). 学習を始めた後にプロジェクトの定義を書き換えても, 記録の sha256, 学習したモデル, 推論パッケージの定義の 3 つがそろうように. コピーできなかった場合 (`model_spec_path` が `None`. 定義がリンク, プロジェクトの外, 大きすぎるなど. 理由は `source.yaml` の `model_spec` の `status`) は止めず, プロジェクトの定義から組み立てて推論パッケージにもそれを渡し, `train.log` に警告を 1 行書く (ML-Found の勧めの形. コピーが無いので記録に sha256 も無く, 食い違いは起きない. 定義を組み直す前の試しの学習を止めないため). 学習のスクリプトは ML-Found の `Experiment.model_spec_path` が必要
- **必要な機能**: config の一番上の `requires` に, 学習のスクリプトが読み込むライブラリ (列の予測もファイルの組も `eda`, `modelcontrol`, `inference`. ファイルの組は定義が無いうちは仮のモデルで学習し `modelcontrol` と `inference` を読まないが, 定義を置けばすぐ使うので, 先に入れておく) と, 受け渡しの `requires` (問題の設定から必要な機能) を書く. レシピ (`recipe_from` の下書きか反映したレシピ) の 1 件ごとの前処理に既製のモデルの手順 (`pretrained_tokenizer` か `pretrained_feature_extractor`) があれば, `huggingface` (transformers) も書く. その手順に合わせた定義は Hugging Face のノードで既製の重みを読むので, 学習の環境にも transformers が要るため. 部品の組の雛形も同じ. ML-Found は学習の前に確かめ, 足りなければ入れ方を示して止まる (仮のモデルで学習するうちも止まる). 雛形の README の入れるものにも同じライブラリを書く. ML-Dashboard は同じ名前でプロジェクトの環境を作る
- **プロジェクトの記録**: `record_project(problem, path)` は, 書き出したプロジェクトの config (`data.dataset` と `model.spec`) をプロジェクトのディレクトリから絶対パスにして, 問題の設定の `project` に入れて返す (元は変えない. 前の記録は置き換える). `project_of(problem)` は記録を `path`, `dataset`, `model_spec` で読む (記録が無い値と, 絶対パスの文字でない値は `None`). 場所を config から読むのは, train.py が読む場所と同じにするため. 画面 (ML-Pathfinder) は書き出しの後にこれを保存する. プロジェクトの中の `problem.yaml` のコピーには記録を持たせない (プロジェクトを動かしても古い場所を指さないように. train.py はプロジェクトのディレクトリからの場所で読む)
- タスクごとの loss と指標: 分類は交差エントロピーと accuracy (accuracy を監視するなら, 同じ値を loss で比べる `trainer.monitor_tiebreak: valid/loss`), 回帰と予測は目的の値を学習用の平均と標準偏差で標準化した二乗誤差と元の単位の MAE (正解の列が複数なら, 列ごとの平均と標準偏差で標準化し, 誤差は全ての列の平均. 推論パッケージの `target_scale` は列ごとの数の並び) (RMSE なら元の単位の二乗誤差を監視し, テスト用の評価はエポック全体から RMSE を求める. ML-Found はバッチの平均で書ける指標だけを平均するため). 位置を決めて動かす型で位置の指標を選んだら, MAE の代わりにその指標を記録する. 平均位置誤差 (`position_error`) は, 行ごとに正解の列をまとめた座標のユークリッド距離 (元の単位. 列が 1 つなら誤差の絶対値) の平均. 許容範囲に入った割合 (`within_tolerance`) は, その距離が `action.decision.tolerance` 以下の行の割合 (上限は学習のスクリプトに数で書く. 全ての行で同じ上限なので, `tolerance` を列の名前で書くと確認の `error`)
- **分布の予測** (列の予測で, タスクが回帰か時系列の予測, 出力の形が分布 `distribution`, 正解の列が 1 つ. `is_column_distribution`. 正解の列が複数で分布を選ぶと, `project_error` が書き出す前に止める): 水準ごとの分位点を学ぶ. 水準は config の `model.quantiles` (既定 `COLUMN_QUANTILES` の 0.1, 0.5, 0.9. 0 より大きく 1 より小さい, 重ならない小さい順の並びで 0.5 を含む. 崩れていれば出力先を作る前に止まる). モデルの出力は (件数, 水準の数) で, 組み立てた後に 2 行で確かめ, 形が合わなければ学習の前に止まる
    - loss は標準化した値での pinball loss の水準の平均. 監視する指標 (MAE か二乗誤差) は 0.5 の分位点で求め, 区間 (最も小さい水準から最も大きい水準の分位点まで. 分位点が交差しても最小と最大で求める) に入った割合を `coverage` として記録する
    - テスト用の評価, 結果の良し悪しの判定の表, 今のやり方との比べは, 0.5 の分位点を (件数, 1) で返す包み (`MedianModel`) で, 点の予測と同じ関数で求める. テスト用の分割があれば, 区間に入った割合も `train.log` に書く
    - 推論パッケージは ML-Inference の出力の形 `distribution` (`output_options` の `quantiles` に水準) で作る. 推論の結果は `prediction` (0.5 の点) と水準ごとの `q:<水準>` (元の単位) を持ち, 結論と意思決定は `prediction` を使う
    - README の「次にすること」の 2 の出力の大きさは水準の数と書き, 分位点の学び方と推論の結果の列も書く
    - 自動のテストで, 会員の表の回帰を分布にして書き出し, 出力 3 つの全結合 1 層で短く学習して, 区間に入った割合が `train.log` に出ることと, 推論パッケージの推論が `q:0.1`, `q:0.5`, `q:0.9` を出すことを確かめる. 出力の大きさの合わない定義で学習の前に止まることも見る
- 推論パッケージの確認が学習の記録と比べられるのは, 監視した指標が `accuracy` か `mae` (ファイルの組の雛形は `iou` か `chamfer`) の場合だけ (ML-Inference の決まり). それ以外では比べない理由を記録に書く
- 答えの文字 (名前, 予測すること, 比べる相手) と値 (意思決定, 結論など) は, Python の式 (文字は JSON の文字列, 真偽値と `None` は Python の名前. 長い文字列は空白か句読点の後で折り返す) か 1 行のコメントとして埋め込む (改行や引用符でスクリプトが壊れず, JSON の `true` や `null` が名前のエラーにならないように). 実験の名前は目的変数とタスクから作り, 日本語の文字は残す
- 検証用の分割の無いデータセットは, 学習の前に止めて案内する (最も良いモデルを選べないため)
- **今のやり方との比べ**: 問題の設定に今のやり方をデータで書き (`action.current`. 上の「今のやり方をデータで書く」. 段に分けた問題の最後でない段は, 段の比べる相手 `ml.parts.<番号>.current` を `part_problem` が置いたもの), データを入れていれば, 学習のスクリプトは推論パッケージを作る前に (推論パッケージの作成で止まっても比べの表が残るように), 検証用とテスト用で, 学習したモデルと今のやり方を同じ行で比べ, ML-Found の評価の表 (`evaluations/baseline_valid.json`, `baseline_test.json`) に推奨の形 (1 行に `rows`, `split_rows`, `<指標>`, `<指標>_baseline`, `<指標>_diff`. `baseline` に比べる相手の名前) で書く. 指標は回帰と予測では最良を選ぶ指標 (MAE か RMSE), 分類では accuracy
    - 今のやり方の値は, プロジェクトにコピーした元のデータ (`data/`) を問題の設定の読み方で読み, 元のデータの上で作る. 列はその値, k 期前と平均は ML-EDA の過去の値の手順を時刻でずらす扱い (データの候補の今のやり方の損と同じ).
    - レシピに正解を先へずらす手順 (`lead`. 時系列の予測で何期先を当てる場合) があれば, 行 t の答えは horizon 期先の値なので, 今のやり方も決める時点までに分かる値で horizon 期先を答える. 目的の値と列の今のやり方は, `lead` と同じ引数で horizon 期先の行の値を引く. k 期前は, 答えの時刻の k 期前 (k − horizon 期前) を使い, k が horizon 以下なら決める時点の値をそのまま答える (「今日と同じ」. k 期前はまだ分からないため). 平均は決める時点で求めた値. 引数はレシピの `lead` から写す (`LEAD`).
    - 正解の列が複数なら, 今のやり方も正解の列ごとに作る. 1〜N 期先の全てを当てるときは, k 期先の列を horizon が k の上の決まりで作る (「今日と同じ」なら, どの期先も決める時点の値). まとめて予測する列 (`target.extra`) があるときは, k 期前と平均をそれぞれの列で求める. 列の今のやり方は値の列が 1 つで正解の列ごとに作れないので, まとめて予測する列があるときは比べない (1〜N 期先の全ては, 同じ列をそれぞれの期先の行から引けるので比べる). 比べの表の指標は全ての正解の列をまとめて求める (学習の指標と同じ)
    - 分類は, 当たりのクラスに回したか (行動したか) の列から, 回した行は当たりのクラス, 回さなかった行はもう 1 つのクラスとし, 2 クラスで当たりのクラス (`positive`) がある場合だけ比べる
    - レシピの先頭に表を整える手順 (ML-EDA の行の集計 `aggregate_rows` と記録の無い日の 0 埋め `fill_dates`) があれば, 元のデータを先に ML-EDA の `Dataset.shape` で整え, 整えた表の上で今のやり方の値と目的の値を作る. 前処理は整えた表としてかける. 整える手順は行の数を変える. 元のデータの行のまま目的の値を並べると, 前処理の後の行と合わない. 整えた表に整える手順をかけ直すと, 個数の集計などが数え直しになる. そのため前処理には `shaped=True` を付ける. 手順の無いレシピは元のデータのまま前処理をかける
    - 列で書いた今のやり方は, 整えた表の列の値を使う. ただし整える手順がその列を集計も 0 埋めもしないと, 今のやり方の値として使えない値が入る. 誤った値で比べると, モデルが今のやり方より良く見えるので, 次のように扱う
        - 行の集計: 今のやり方の列がまとめる列 (`by`) にも集計する列 (`columns`) にも無いと, まとめた行の最初の値になる. 元のデータをまとめる列 (`time` があれば日にそろえた値) で分け, 同じまとまりの中で今のやり方の値が違えば比べず, 理由を `train.log` に書く. 値が全て同じなら, 最初の値がそのまとまりの今のやり方なので比べる
        - 記録の無い日の 0 埋め: 今のやり方の列が 0 で埋める列 (`columns`) に無いと, 足した日の行は前の日の値になる. 整えた表の日付と系列 (`by`) を元のデータと突き合わせ, 元のデータに無い日の行は今のやり方を欠損にして比べる行から外す. 外した行の数を `train.log` に書く. 比べた行の数 (`rows`) は分割の行の数 (`split_rows`) より少なくなる
    - データセットの行と元のデータの行は, 元のデータにデータセットの前処理 (`Dataset.transform`) をかけ, 学習に使う列と目的の値 (と, データセットに残っていれば時刻の列. 数にして 6 桁に丸める) がそろう行を同じ行とみなしてつなぐ. ML-EDA のデータセットは元の行の位置が無いため. 同じ値の行で今のやり方が違う行と, 見つからない行は比べず, 比べた行の数 (`rows`) と分割の行の数 (`split_rows`) を表に書く. 学習に使う列が無いデータセット (画像, 文, 音声, 点群の列) は, 目的の値だけでつなぐと値で行を選ぶことになるので比べない. 比べられないとき (元のデータが読めない, 前処理に必要な列が無い, 目的変数が違うなど) は `train.log` に理由を書くだけで止まらない (続けて推論パッケージを作る)
    - 表の説明には今のやり方の書き方 (`action.current`) も書く. 比べる相手の名前 (`ml.baseline` の文) と食い違っても, 何と比べたかが分かるように
    - 入力の種類 (5 節の「入力の種類」) が決まるなら, 同じ行では比べず, 答えた今のやり方での指標の値 (`evaluation.current`. 5 節の「最良を選ぶ指標」) と比べる. 学習のスクリプトはテスト用の評価で, テスト用の分割のモデルの値 (分類は accuracy, 回帰と予測は最良を選ぶ指標) と答えた値を並べ, ML-Found の評価の表 (`evaluations/baseline_test.json`. 1 行に `<指標>`, `<指標>_baseline`, `<指標>_diff`. `baseline` に比べる相手の名前) に書く. 表の説明, `train.log`, README に指標の画面の名前 (accuracy など) と数え方と単位と, 「別のデータで数えた値との比べで目安です」を添える (今のやり方の値は利用者が他の件で数えた値で, テスト用の分割の件とは違うため). 表の説明には差 (`<指標>_diff`) がモデル − 今のやり方であることと指標の向きも書き, 相手の呼び方は, 比べる相手の名前が既定の「今のやり方」なら名前を括弧で繰り返さない. 答えた値が確認でエラー (有限でない数, 負, 割合の指標で 1 を超える) なら答えていない扱いにし, 並べない理由 (値のエラー) をコメント, README, `train.log` に書く. 検証用では並べない (最良を選ぶのに使った分割なので). テスト用の分割が無ければ並べず, `train.log` に評価しないことと 1 行で書く
    - 比べられない場合 (入力の種類が決まり今のやり方での指標の値を答えていない, 今のやり方をデータで書いていない, データを入れていない, k 期前と平均で時刻の列か間隔が分からない, 分類で当たりのクラスか列で書いた今のやり方が無い, まとめて予測する列があって今のやり方を列で書いた. この順に 1 つ目の理由) は, 学習のスクリプトに理由を 1 行のコメントで書き (答えて書き出し直せば比べることも), README にも理由を書く. 今のやり方をデータで書いていない理由は答える場所を添え, 段に分けた問題の最後でない段では段の比べる相手の場所 (`ml.parts.<番号>.current`) を書く (取り出した段では `action.current` に置くが, 利用者が答えるのは段の中のため). 目印 (`TODO`) は残さない
- **今の処理の正解**: 列の予測で正解の出どころが今の処理 (`process`) なら, README に「正解の出どころ」の節を置き, 「指標はその処理との一致で, モデルはその処理を超えられない」と処理の名前と設定を書く. 学習のスクリプトは実験を始めた後に ML-Found の `write_task` で `task.yaml` を書く (`role`, `output`, `what` と, `target` の `kind` を `column`, `origin` を `origin_of` と同じ処理の名前と設定にする). 推論パッケージを作るときも, ML-Inference の `make_bundle` に同じ `target` を渡す. 表のデータセットは正解の出どころを持たないので問題の設定の答えから書き, 学習・評価の段階の画面と `train.log` が同じ注意を出す. 他の出どころでは `task.yaml` を書かない
- **結果の良し悪しの判定の表**: 列の予測の雛形 (分類と回帰. 表, 時系列, 画像, 文, 音声) の学習のスクリプトは, テスト用の評価の後, 推論パッケージの前に (推論パッケージの作成で止まっても残るように), テスト用の分割 (無ければ検証用) で, 常に同じ答えを返すモデルと比べる数を `evaluations/trivial_test.json` (無ければ `trivial_valid.json`) に ML-Found の `save_evaluation` で表として書く. 表には 2 種類の行がある. 先に置く `metric` の無い行 (下の分類, 回帰, 問題で答えた今のやり方) は 1 行が 1 つの比べる相手. その後ろに置く `metric` のある行 (下の「問題の設定で選んだ指標で比べる行」) は, 正解の列ごとに比べた値. 学習・評価の段階の画面 (ML-Dashboard と ML-Provide) がこの表だけを読み, 結果の良し悪しを判定する (どの行で判定するかと決め方は上の「結果の良し悪しの判定」). 学習用の分割では書かない (学習に使った行では良く見えるため)
    - 分類: `rows` (評価の行の数), `correct` (モデルの予測の最も大きいクラスが当たった行の数), `trivial_correct` (学習用の分割の最頻値のクラスを常に返すモデルが当てる行の数. 同じ数なら番号の小さいクラス), `trivial_answer` (そのクラスの名前. データセットの説明の `classes` に無ければ番号). 今のやり方と比べられる場合は 2 行目に今のやり方を置く. 元のデータの行とそろえられた行だけで数え, `rows` はその行の数, `correct` はその行でモデルが当たった数, `trivial_correct` は今のやり方が当たった数, `trivial_answer` は null, `trivial_name` は「今のやり方 (<比べる相手の名前>)」(名前を答えていなければ「今のやり方」. 「今のやり方 (今のやり方)」と同じ語を重ねないため)
    - 分類で頭だけ学習したモデル (上の「既製の重みを元に学ぶ作り方」) を作れたときは, `metric` の無い行のうち, 問題で答えた今のやり方の行の後ろに置く. `rows` と `correct` はモデルの行と同じ, `trivial_correct` はその相手が当てた行の数, `trivial_answer` は null, `trivial_name` は相手の名前
    - 回帰: 相手ごとに `rows`, `better_rows` (モデルの元の単位の絶対誤差が, 相手より小さい行の数), `worse_rows` (大きい行の数. 同じ行は数えない), `trivial_answer` (相手が常に返す値. 今のやり方は null), `trivial_name` (相手の名前. 画面の文の「より」の前に置く句). 相手は次の順で, 同じ値の相手は 1 つにする. 0 の多い降水量のような偏った値では, 平均値と比べると良く見えても, 常に 0 を返すモデルの方が誤差が小さいことがあるため
        - 学習用の平均値 (目的の値の標準化の中心と同じ値. 「常に平均値 (…) を返すモデル」)
        - 学習用の中央値 (「常に中央値 (…) を返すモデル」)
        - 学習用の最頻値 (その値が学習用の行の 1 割以上を占める場合だけ. 0 の多い値では 0. 「常に最頻値 (…) を返すモデル」. 連続した値では全ての値が 1 回ずつで意味が無いため)
        - 今のやり方 (上の「今のやり方との比べ」で比べられる場合. 元のデータの行とそろえられた行だけで数え, `rows` はその行の数. 「今のやり方 (<比べる相手の名前>)」. 名前を答えていなければ「今のやり方」)
        - 正解の列が複数 (`target.extra` か 1〜N 期先の全て) なら, 相手は学習用の列ごとの平均と, 今のやり方 (比べられる場合. 正解の列ごとに作った値). 絶対誤差は行ごとの列の平均で比べ, 平均の `trivial_answer` は列ごとの平均を「, 」でつないだ文字 (評価の表の値は数か文字のため)
    - 今のやり方と比べなかったとき (問題で答えた今のやり方での指標の値と並べる場合も除く) は, 判定の表と同じ分割で, `evaluations/current_untested.json` に 1 行を書く. `name` は問題の設定で答えた比べる相手 (`ml.parts.<番号>.baseline`. 無ければ空), `question` は答えると比べられる問いの題 (データで書く問い (`action.current` か, 段に分けた問題の最後でない段の `ml.parts.<番号>.current`) に答えておらず, その問いが出る問題だけ. 他は空), `reason` は比べない理由 (学習のスクリプトのコメントと同じ理由を, 画面の文の句読点 (「、」「。」) にした文. ML-Dashboard の評価のタブがそのまま出すため. コメントは「, 」のまま). 判定の文に足す文は上の「今のやり方と比べなかったこと」
    - 問題で答えた今のやり方での指標の値 (`evaluation.current`. 画像, 文, 音声, 点群のように今のやり方を同じ行で比べられない場合) は, テスト用の分割で書くときだけ, `metric` の無い行の最後に相手として置く. `trivial_name` は表の説明と同じ呼び方 (「今のやり方」か「今のやり方 (<名前>)」). 分類は `rows`, `correct` と `trivial_rate` (答えた accuracy), 回帰は `rows`, `error` (テスト用の分割のモデルの MAE か RMSE), `trivial_error` (答えた値), `error_name` (指標の画面の名前). 判定がこの値を見ないと, 今のやり方に負けたモデルでも, 常に最頻値を返すモデルに勝てば良いと出て, 利用者が誤った結論を信じるため. 別のデータで数えた値なので, ML-Dashboard は文に目安であることを添える
    - 問題の設定で選んだ指標 (`evaluation.metric` のうち `mae`, `rmse`, `loss`, `accuracy`, `position_error`) で比べる行: 上の行の後ろに, 1 行が「正解の列 × 比べる相手」の行を足す. `metric` の無い行は列をまとめた誤差か accuracy で数えるので, 単位の違う列では誤差の大きい列が数をほぼ決め, 弱い列が埋もれる. 分類で cross-entropy loss を選んでも, `metric` の無い行は accuracy でしか数えない. ユーザーが問題の設定で決めた指標で列ごとに読めるように, この行を足し, 判定もこの行で列ごとに行う (上の「結果の良し悪しの判定」の「選んだ指標で列ごとに判定する」). 列は次の通り
        - `metric` (指標. `mae` など), `metric_name` (指標の画面の名前. ML-Quest の指標の名前をそのまま使う (訳さない). MAE, RMSE, cross-entropy loss, accuracy, 平均位置誤差), `column` (正解の列の名前. 列ごとのずれの表の `column` と同じ決め方. 平均位置誤差は座標の列の名前を「, 」でつないだもの), `value` (モデルの値), `trivial_value` (相手の値), `diff_mean` と `diff_sd` (行ごとの差 (モデル − 相手) の平均と標準偏差. 1 行なら `diff_sd` は null), `rows` (比べた行の数), `trivial_name` (相手の名前)
        - 行ごとの値は, MAE が絶対誤差, RMSE が二乗誤差, cross-entropy loss が -log p (p は正解のクラスの確率), accuracy が当たりを 1, 外れを 0 にした値. `value` と `trivial_value` は行ごとの値の平均 (RMSE は平均の平方根) で, MAE と cross-entropy loss と accuracy では `diff_mean` が 2 つの値の差に等しい. RMSE の `diff_mean` と `diff_sd` は二乗誤差の差で, RMSE の差ではない. `diff_mean` の向きは `metric` で決まる. accuracy は正が良く, MAE, RMSE, cross-entropy loss は負が良い
        - 回帰の相手は, 正解の列ごとに, 学習用の列の平均値, 中央値, 最頻値と, 今のやり方 (その列の今のやり方が分かる行だけ). 正解の列が複数でも, 列ごとに 3 つの相手を作る. 問題で答えた今のやり方は, 正解の列が 1 つで, 答えた指標が問題の設定で選んだ指標と同じときだけ置く
        - 分類で accuracy を選んだら, 相手は最頻値 (「常に「<答え>」を返すモデル」), 今のやり方, 問題で答えた今のやり方. cross-entropy loss を選んだら, 相手は「常に学習用の割合を返すモデル」の 1 つ (学習用のクラスの割合を, 全ての行の確率として返す. 今のやり方は確率を持たないので比べない). どちらの指標でも, 頭だけ学習したモデルを作れたときは, その相手の行を最後に足す. 学習用に無いクラスの割合は, -log p が無限大にならないように 1e-12 にする. 分類の足した行には, 同じ行で数えた今の行と同じ `correct` を書く (判定の表の `correct` と `rows` から accuracy を求める画面が, 行ごとに違う `correct` を読まないようにするため)
        - 問題で答えた今のやり方の行は, 同じ行の相手の値が無いので `diff_mean` と `diff_sd` は null
        - 平均位置誤差 (位置を決めて動かす型の回帰) は, 座標の列をまとめて 1 つの列として比べる. 行ごとの値は予測した座標と正解の座標のユークリッド距離 (座標の列が 1 つなら絶対誤差で, MAE と同じ値) で, `diff_mean` は負が良い. 相手は, 座標の列が 1 つなら列の予測と同じ平均値, 中央値, 最頻値, 複数なら学習用の列ごとの平均値と中央値 (「常に列ごとの平均値 (…, …) を返すモデル」) と, 今のやり方 (問題の設定の `action.current` で, 全ての座標の列の値が分かる行だけ). 判定も平均位置誤差の行で行い, 学習・評価の判定の文と推論の結論が, 選んだ指標の名前と値で出る. 成功の基準を平均位置誤差で書いた人が, MAE に読み替えずに済むため
    - 最頻値と平均値は学習用の分割だけから決め, 評価の行で数える. 評価の指標の向き (`better`) は書かない. `metric` の無い行の `rows` は行の数で指標ではなく, `metric` のある行の向きは表ごとに選んだ `metric` で決まるため
- **損の差の表**: 列の予測の分類の雛形は, 意思決定の型が「振り分ける」か「対象を選ぶ」(効果は防げる割合) で, 損得を数で書いた問題では, 学習のスクリプトで損の差の表 `evaluations/decision_<分割>.json` を書く. 見逃しと空振りの表と同じ関数 (`save_trivial`) の中で, 同じ分割とモデルの答えを使って, ML-Found の `save_evaluation` で書く. 列と相手は 10 節の「結果の良し悪しの判定」の「損の差で判定する」. 行動は推論の段階と同じ境目 (`decision_threshold`) で決める (「振り分ける」は境目以上, 「対象を選ぶ」は境目より大きい確率で行動する). 損得は, 「振り分ける」は損 (見逃しの損と空振りの損), 「対象を選ぶ」は得 (行動した行で 価値 × 効果 × 当たりか − 費用). 量を決める型は下の「量を決める型の損の差の表」に, 発注の判断は需要の予測と発注の雛形の「損の差の表」に, 値段の判断は価格の最適化の雛形の「損の差の表」に書く. 損得を列の名前で書いた問題は下の「損得を列の名前で書いた問題の損の差の表」に書く. 損得が確認のエラーになる問題は表を書かず, 判定は指標の判定のまま. 相手の名前は, 「いつも」に行動の言い方 (`action.terms.action` から頭の助詞を除いたもの) を続け「場合」で閉じた名前 (例: 「いつも傘を持っていく場合」) と, 行動しない言い方で作った名前 (例: 「いつも傘を持っていかない場合」) (結論の文と同じ言い方にするため). 言い方が無ければ「行動する」, 行動しない言い方を `negate` で作れなければ「行動しない」を使う. 数え方 (`unit`) は行動の対象の数え方 (`action.terms.unit`. 行動の言い方も答えたときだけ). `diff_counts` は, ML-Found の評価の表の値が数か文字なので, 並びを JSON の文字にして書く (判定は並びと JSON の文字のどちらも読む)
- **損得を列の名前で書いた問題の損の差の表**: 列の予測の分類の雛形は, 意思決定の型が「振り分ける」か「対象を選ぶ」(効果は防げる割合) で, 当たりのクラスがあり, 損得のどれかを列の名前で書いた問題でも, 判定の表と同じ関数 (`save_trivial`) の中で, 同じ分割で損の差の表を書く. 推論の段階は行ごとの損得で判定するので, 学習・評価の段階も行ごとの損得で数え, 2 つの段階が同じ表の形で判定を出すようにするため. 列と相手は損得を数で書いた問題と同じで, 書く所 (`where`) だけ足す
    - 行ごとの損得の値: 学習のスクリプトが, プロジェクトにコピーした元のデータから損得の列を数として読み, 今のやり方と比べる部分と同じそろえ方 (`matched_current`. 前処理した学習に使う列と目的の値が同じ行を同じ行とみなす) で分割の行とそろえる. そろえる関数は `baseline_skeleton.py` の `ALIGN` が持ち, 今のやり方と比べる部分と共に使う. 数で書いた項目は全ての行で同じ値にする
    - 数える行: 損得の値が元のデータから分かり, 推論の段階が決める行 (損得が欠けておらず範囲の中. ML-Inference の `amounts_of`) だけ. そろえられない行と, 同じ値の行で損得が違う行は数えない. 数えた所 (`where`) は「損得の値が分かるテスト用の」(検証用の分割なら「損得の値が分かる検証用の」) にする
    - 行動と損得: 推論の段階と同じ ML-Inference の関数で決める. 行動は `decide_triage` と `decide_select` (行ごとの境目. 振り分けるは 空振りの損 / (見逃しの損 + 空振りの損) 以上の確率, 対象を選ぶは 確率 × 価値 × 効果 − 費用 が正). 損得は `realized` (振り分けるは損, 対象を選ぶは得). 件数と費用の上限は, 損得を数で書いた問題の表と同じく使わない
    - 相手: いつも行動する場合と, いつも行動しない場合. 今のやり方をデータの上で書いていれば, 数えた行のうち元のデータの行とそろえられた行だけで今のやり方も数える. 頭だけ学習したモデルを作れたときは, その相手の確率からモデルと同じ境目で行動を決めて数え, 最後の行に置く
    - 書かない場合: 手元のデータを入れていない問題と, 1 件の中身で学ぶデータ (学習に使う列が無く, 行をそろえられない) では, 表を書く部分を学習のスクリプトに入れない. 学習のスクリプトも, 次のときは表を書かず, 理由を `train.log` に 1 行書く. どの場合も, 表が無ければ判定は指標の判定のまま
        - 元のデータが無いとき
        - データセットの目的変数が問題と違うとき
        - 学習に使う列が無いとき
        - レシピに表を整える手順 (行の集計か記録の無い日の 0 埋め) があるとき. まとめた行と足した行の損得の値が決まらないため
        - 元のデータを読めないとき
        - 数えられる行が無いとき
    - 損得が行ごとに違うので, 差の値の種類は多くなりやすい. 64 を超えれば `diff_counts` を書かず, 判定は 30 行以上なら差の平均の検定になり, 30 行未満なら判定できない (灰). 差は同じ行のモデルと相手の損得の差なので, 行ごとの損得の大きさの違いは差の平均を偏らせない
- **量を決める型の損の差の表**: 列の予測の回帰の雛形 (点の予測と分布) は, 意思決定の型が「量を決める」で, 足りない損, 余る損, 今ある量 (`stock`), 量の刻み (`step`) を全て数で書いた問題 (今ある量と刻みは書かなくてよい. 既定は 0 と 1) では, 損の差の表 `evaluations/decision_<分割>.json` を書く (`quantity_costs` が書き出す損得を決める. 損が 2 つとも 0 か, 刻みが 0 以下なら書かない). 判定の表と同じ関数 (`save_trivial`) の中で, 同じ分割で書く. 正解の列が複数なら書かない (推論の段階も量を決めないため)
    - 置く量: 推論の段階 (ML-Inference の `decide_quantity`) と同じ決め方. 行ごとのありうる実際の値 (1 % から 99 % の点) を, 分布の雛形はモデルが出した水準ごとの分位点を補って求め, 点の予測は予測と予測誤差の分位点から求める. 予測誤差は, ML-Inference が推論パッケージを作るときと同じく, 検証用の分割の先頭の行で `residual_quantiles` で測る. 損の比 τ を百分位に丸めた点を目指し, 今ある量に足す量を刻みにそろえる (`best_amount`). 関数は ML-Inference のものを呼ぶ (2 節)
    - 相手: 常に学習用の分位点を答える場合 (学習用の分割の実際の値の, 目指す点と同じ水準の分位点. 名前は「常に学習用データの <水準>% 分位点 (<値>) を答える場合」. 名前の値は有効数字 4 桁に丸めるので, 丸めない値を `trivial_answer` に数で書く. 推論の段階が同じ相手を置くため). 答えた量は, 推論の段階の予測の値どおりに置くやり方と同じく, 今ある量を引いて刻みで丸め, 0 より下は 0 にして今ある量に足す. 今のやり方をデータの上で書いていれば, その値を置いた量とし (今ある量より少なければ今ある量), 元のデータの行とそろえられた行だけで数える. 今のやり方の行の `trivial_answer` は null にする
    - 損は, 足りない量 × 足りない損 + 余った量 × 余る損 (`quantity_cost`). `better` は `lower`, 数え方は分類と同じ `action.terms.unit`. 損は連続の値なので, 差の値の種類が 64 を超えれば `diff_counts` を書かず, 判定は 30 行以上なら差の平均の検定になり, 30 行未満なら判定できない (灰)
- **列ごとのずれの表と見逃しと空振りの表**: 列の予測の雛形の学習のスクリプトは, 結果の良し悪しの判定の表と同じ関数 (`save_trivial`) の中で, 同じ分割 (テスト用, 無ければ検証用) とモデルの答えで, 次の 2 つの表を ML-Found の `save_evaluation` で書く. 判定の表が持つのは, 正解の列をまとめて比べた数と当たりの数だけである. それだけでは, ユーザーは「どの列がどれだけずれるか」と「見逃しと空振りがそれぞれ何回あるか」を学習・評価の段階の画面で読めない. 評価の行が 0 行なら, どちらの表も書かない. 表の説明は画面の文と同じく「、」「。」で書く
    - 列ごとのずれの表 (回帰と予測. 正解の列が 1 つでも複数でも): `evaluations/target_errors_<分割>.json`. 1 行が 1 つの正解の列で, 列は `column` (正解の列の名前. データセットの `targets` の順で, 1 つなら `target`. 名前の数がモデルの出力の列の数と違うときは「列 1」「列 2」の順), `mae` (モデルの元の単位の MAE), `trivial_mae` (学習用の平均値を常に返すモデルの元の単位の MAE), `rows` (評価の行の数). 評価の指標の向きは, `mae` と `trivial_mae` とも `lower`. 出力の形が分布の雛形では, 0.5 の分位点 (`MedianModel`) を答えとして数える. この表を書くのは, 例えば気温, 湿度, 気圧をまとめて予測すると, 学習の記録に出る MAE が 3 つの列の単位を混ぜた 1 つの値になるからである. それではユーザーは「気温が何度ずれるのか」を読めない
    - 見逃しと空振りの表 (分類): `evaluations/outcomes_<分割>.json`. 2 クラスで, 問題の当たりのクラス (`positive`) がデータセットの説明の `classes` にあるときだけ書く (無ければ書かない). 1 行で, 列は `rows` (評価の行の数), `hit` (正解も答えも当たりのクラス), `miss` (正解が当たりのクラスで, 答えがそうでない. 見逃し), `false_alarm` (正解が当たりのクラスでなく, 答えがそう. 空振り), `pass` (どちらも当たりのクラスでない), `positive` (当たりのクラスの値の文字). 答えは, 問題の損得から決めた境目 (10 節の「意思決定の当てはめ方」の `decision_threshold`. 比べる値が当たりの確率の場合だけ) があれば, 当たりのクラスの確率 (モデルの出力の softmax) と境目で決める. 振り分けは境目以上, 対象を選ぶは境目より大きい確率の行を当たりのクラスと答える (推論の段階が行動を決めるのと同じ境目). 境目が無い場合 (意思決定しない, 損得を列の名前で書いた, 損得と制約に直すところが残る) は予測の最も大きいクラスを答えにし, そのときだけ `hit + pass` は結果の良し悪しの判定の表の `correct` と同じ数になる. 列 `threshold` に答えを決めた境目を書く (境目が無ければ `null`). 境目は書き出したときの受け渡しの推論の意思決定から求め, 学習のスクリプトに `THRESHOLD` と `THRESHOLD_INCLUSIVE` として書く. 後で損得を直した場合は, 書き出し直して学習し直すまで表は前の境目のまま (`threshold` を見れば分かる). 雛形の推論パッケージは確率を補正しないので, 表の確率は推論の段階の確率と同じ. 当たりのクラスは学習のスクリプトに `POSITIVE_CLASS` として書き, 入れたデータの確認と同じく整数の値の小数は整数の形の文字 (`1.0` は `1`) にして, `classes` の値も同じ形にして比べる. 2 クラスなのに当たりのクラスが `classes` に無いときは, 書かない理由を `train.log` に 1 行書く. 評価の指標の向きは書かない (行の数で, 指標でないため). この表を書くのは, accuracy だけでは, 傘が要る日に持っていかない見逃しと, 要らない日に持っていく空振りの数が分からないからである. 2 つの間違いは損得が違うので, ユーザーはそれぞれの数を比べたい
- **評価の指標の向き**: 雛形の学習のスクリプトが書く評価の表 (比べる相手との表 `baseline_valid`, `baseline_test` と, ファイルの組の雛形のテスト用の評価 `test_iou`, `test_chamfer`) には, ML-Found の評価の列ごとの向き (`save_evaluation` の `better`) を書く. 向きは 5 節の「最良を選ぶ指標」の候補の向き (accuracy と IoU は `higher`, MAE, RMSE, Chamfer 距離は `lower`). 比べる相手との表は指標の列 (`<指標>`) にだけ書き, ML-Found が同じ指標の `<指標>_baseline` と `<指標>_diff` に広げる. 行の数 (`rows`, `split_rows`) とクラスの名前 (`class`) の列は指標でないので書かない. ガードレール指標 (`issue.guard`) は利用者が課題の場で数える数で, 雛形は数えないので評価の表に無い (推論の段階には受け渡しの `guard` で渡す). 学習・評価の段階の画面 (ML-Dashboard) が指標の名前から向きを推し量らずに済むように
- **データの種類**: 列の予測の雛形は, 受け渡しの入力の種類 (`data.content_kind`. 5 節の「入力の種類」) からデータの種類を決める. 画像, 文, 音声, 点群は 1 件の中身で学び, `None` は表と時系列 (学習に使う列の表) か, データを入れていない場合. 画像, 文, 音声, 点群では次のように書く
    - README の「次にすること」の 1: 学ぶのは 1 件の中身で, 読み込みが作る表の列 (画像の `path`, `width`, 文の `file`, `length`, 音声の `sample_rate`, `duration`, 点群の `path`, `points`, `x_extent` など) は学習に使わないと書き, 学習に使ってよい列と使わない列は並べない. そのため 6 の「予測の時点で分かっている列は」(`information.known`) は, 読み方で入力の種類が決まるなら問わない (不要な問い. 5 節の「入力の種類」). 画像は大きさがそろわないなら1 件ごとの前処理 (`item_steps`) の `resize` (`width`, `height`) が, 文は `vocabulary` (語彙と長さ `length`) が要り, 音声は標本化の周波数, チャンネルの数, 長さがそろわないなら `resample` (`rate`), `mix_channels` (`channels`), `fix_length` (`seconds`) をこの順に足す (どれも, 無いと ML-EDA が書き出さない) と書く. 音声は読めない件 (`error` の列に理由のある件) を表の手順 `filter_rows` で除くことと, WAVE の他の形式 (FLAC, MP3, Ogg, AIFF) を読むには soundfile (ML-EDA の追加の依存 `ml-eda[audio]`. `ml-quest[data]` でも入る) が必要なことも書く. 点群は点の数がそろわないなら `sample_points` (`points`) を足す (中心と大きさは `normalize_cloud` でそろえられる) と書く. レシピの下書き (`recipe_from`) は1 件ごとの前処理を足さない (大きさ, 語彙の上限と長さ, 周波数と秒はデータの分析で決める)
    - README の「次にすること」の 2: モデルの入力の形は ML-EDA の `model_inputs` (データセットからモデルの入力の形を返す) の `inputs` の `shape` と `dtype` で, 画像は `[None, チャンネル, 高さ, 幅]` の float32 (値は 0 から 1), 文は `[None, 長さ]` の int64 (語の番号), 音声は `[None, チャンネル, 標本の数]` の float32 (値は -1 から 1 ほど. 標本の数は周波数 × 秒), 点群は `[None, 点の数, 3]` の float32 (点ごとの座標). 文のモデルの埋め込みの数 (`nn.Embedding` の `num_embeddings`) は語彙の大きさで, `model_inputs` の `inputs` の `vocabulary` (埋め草 `<pad>` と語彙に無い語 `<unk>` を含む. ML-CreateArchitecture の「データセットから入力と出力を作る」は, 入力に直につながる埋め込みの数をこれにする)
    - 学習のスクリプトの記録: 学習に使う列 (画像, 文, 音声, 点群では空) の代わりに, 1 件の形 (学習用の配列の形の 2 つ目から)
    - 今のやり方と同じ行では比べない (上の「今のやり方との比べ」の, 学習に使う列が無いデータセット. 今のやり方をデータで書いていても). 今のやり方での指標の値を答えていれば, テスト用の値と並べる (上の「今のやり方との比べ」). 答えていなければ, 理由と, 8 の問いの題 (画面と同じく「この指標」を指標の名前にした文と `ml.parts.0.evaluation.current`) に答えて書き出し直すと並べることを, README, 学習のスクリプトのコメント, `train.log` に書く (指標が並べられないもの (`loss`) なら, 並べられる指標 (分類は `accuracy`, 回帰と予測は `mae` か `rmse`) を選ぶことも)
- 学習のスクリプトは, データセットの `model_inputs` の入力に `row` があれば (既製のモデルの tokenizer で番号にした文), 1 件の配列の行を, モデルの入力ごとに分けて渡す (`feed`. 0 行目が `input_ids`, 1 行目が `attention_mask`). 他のデータセットでは配列をそのまま 1 つの入力にする. 推論パッケージには `inputs` を渡さない (ML-Inference が同じ行を ML-EDA から引くので, 雛形に行の決まりを写さない). README のモデルの入力の形には, 文で入力が 2 つになることを書く
- 表と時系列とデータを入れていない場合の README のモデルの入力の形は, `model_inputs` の `inputs` の `shape` を指し, 表と時系列は学習に使う列の数, 画像, 文, 音声, 点群の列は 1 件の配列の形 (`dataset.yaml` の splits の `shape` の 2 つ目から) と書く
- 書き出せるのは, 列の予測と, 「予測する」の役割で正解の種類が画像の領域 (`mask`) か点群 (`point_cloud`) の役割 (下の「ファイルの組の雛形」) と, 「生成する」の役割で正解の種類が画像 (`image`) の役割 (下の「画像の生成の雛形」) と, 「生成する」の役割で正解の種類が表 (`table`) の役割 (下の「表の生成の雛形」) と, ランキングで学習する役割 (下の「ランキングの雛形」) と, クラスタリングで学習する役割 (下の「クラスタリングの雛形」) と, 異常の検知 (下の「異常の検知の雛形」) と, 効果の見積もりで強化学習の役割 (下の「方策の雛形」) と, 効果の見積もり (下の「効果の見積もりの雛形」) と, 価格の最適化 (下の「価格の最適化の雛形」) と, 需要の予測と発注 (下の「需要の予測と発注の雛形」). 方策でなく試して集める効果の見積もりと, 他の正解の種類 (作る役割の文など) はエラー (データの約束と学習の形が型ごとに違い, 実例が無いため. 型ごとの雛形は ML-Studio の TODO.md). レシピの下書き (`recipe_from`) と反映し (`apply_recipe`) は, 列の予測, ファイルの組, 画像と表の生成の役割, 異常の検知, 効果の見積もり, 価格の最適化, 需要の予測と発注で, グループの選び方の反映 (`apply_group`) はクラスタリングで学習する役割 (上の「後続の段階との受け渡しと反映」)
- **既製の重みを元に学ぶ作り方** (`method` が `head` 既製の特徴の上に頭だけ学習, `partial` 一部を微調整, `finetune` 全体を微調整): 書き出せるのは列の予測 (`column`) の雛形だけ. 他の型では `project_error` が「作り方が「…」の雛形を書き出せるのは、予測するで正解の種類が表の列の場合だけです。」で始まる文で止める (他の型の学習のスクリプトは仮のモデルか定義から一から学び, 既製の重みを読む形を持たないため. 黙って一から学習しないように)
    - 既製の重みは, モデルの作成・選定の段階 (ML-CreateArchitecture) で組む ML-ModelControl の定義に書く. 部品の引数で学習済みの重みを読むノード (`tv.Model` の `weights`, `timm.Model` の `pretrained`, `hf.AutoModel` など) と, 外部の重み (`weights`) を書いたノードを, 既製の重みを読むノードとする. 画像の分類の例: `tv.Model` (`name: resnet18`, `weights: IMAGENET1K_V1`. `num_classes` は空) の後ろに, `nn.Linear` (`in_features: 1000`, `out_features` はクラスの数) を置く. 画像の回帰は, `out_features` を正解の列の数にする (同梱の例 `pretrained_image_regressor`). 文の分類は, `hf.AutoModel` (BERT) の `pooler_output` の後ろに `nn.Linear` を置く (同梱の例 `bert_classifier`). 音声の分類は, `hf.AutoAudioModel` (Whisper の tiny のエンコーダー) が出す隠れ状態をフレームで平均し, `nn.BatchNorm1d` でそろえてから `nn.Linear` を置く (同梱の例 `pretrained_audio_classifier`. 既製の音声の本体の出力は全ての件に共通の大きなずれがあり, 正規化しないと頭だけの学習で頭がほとんど動かないため). README の「次にすること」の 2 にこれらの例を書く
    - 学習のスクリプトは, 定義の確認の後, 出力先を作る前に, 本体のノード (部分モデルの中は見ない) から既製の重みを読むものを探す (外部の重みがあるか, ML-ModelControl の `pretrained_info(unit, params, fetch=False)` が `None` でない). 無ければ, 作り方に合わないので止まる. 止まるときの文は README でなく ML-Studio の段階の名前で案内する (コードを書かない人は README を読まず, 画面だけで進めるため). 既製の重みを使わないなら問題の設定の段階で作り方を「一から学習」に変えることを先に書き, 使うならモデルの作成・選定の段階で既製の重みを読むノードを置くことを後に書く (ML-Dashboard の失敗の案内と同じ順). 文には「既製の重みを読むノードがありません」を残す (ML-Dashboard が失敗の手がかりとしてこの文を探すため)
    - 続けて, データセットのレシピにある既製のモデルの手順 (文の `pretrained_tokenizer` と音声の `pretrained_feature_extractor`) の名前と版を, モデルの入力に線でつながる既製の重みを読むノードの `model_name` と `revision` と比べる. 比べ方は 14 の節の「既製のモデルの名前と版の比べ方」で, 部品の組の雛形と同じ関数を使う. 名前が違うときと, どちらもハッシュで違うときは止める. 版を比べられないときの文は, 出力先を作る前に表示し, 実験を始めた後に `train.log` にも書く
    - 実験を始めた後, レシピの手順が当てはめたときの transformers の版 (手順の状態の `transformers`) を残していて, 学習の環境の版と違えば, 両方の版を `train.log` に 1 行書く. 止めないのは, 版が違っても多くは同じ結果になるため. 書くのは, 結果が変わったときに原因を探せるようにするため
    - 組み立てた後, Trainer を作る前に, 作り方に合わせて学習するパラメータ (`requires_grad`) を決める. `head`: 既製の重みを読むノードのパラメータを全て止め, 他のノード (頭) は定義のまま. `partial`: 既製の重みを読むノードのパラメータのうち, config の `model.trainable` (パラメータの名前の接頭辞の並び. `nodes.<ノード>.<子>` の形) に当たるものだけを学習し, 他は止める. 空なら, 既製の重みを読むノードごとに次の範囲を学習する. ノードの中に層の並び (`nn.ModuleList`) があれば, パラメータが最も多い並びの, 最後の層と, 並びより後ろにある子 (最後の正規化や頭など) を学習する. 並びを登録の順でなくパラメータの数で選ぶのは, 登録の順が forward の順と違うモデルがあるため (本体の後ろに置いた頭の並び, 後から足したアダプターなど). 中の並びは外の並びよりパラメータが少ないので選ばれない. Whisper のエンコーダーなら `layers.3` と `layer_norm`, wav2vec 2.0 なら `encoder.layers.11`, BERT なら `encoder.layer.11` と `pooler` になる. 層の並びが無ければ, パラメータを持つ子のうち最後の 2 つを学習する (`resnet18` なら `layer4` と `fc`. 子が 1 つだけなら, その中へ下りる). transformer の本体では全ての層が 1 つの子 (層の並び) にまとまるので, 最後の 2 つの子を開くとほぼ全体を学習することになる. 層の並びの最後の層に下りれば, 画像の `resnet18` の最後の段と同じく, 出力に近い 1 段だけを学習する. `nn.Sequential` は層の並びとして扱わない (`resnet18` の `layer4` も `nn.Sequential` で, 今の範囲を変えないため). この決め方でも, 出力に近い所に当たらないモデルはある (最後の正規化を層の並びより前に登録した wav2vec 2.0 (`do_stable_layer_norm`) で最後の `layer_norm` が開かない, エンコーダーとデコーダーを持つ T5 でデコーダーの側だけが開く, など). 開く範囲は `train.log` の「学習する所」で確かめられ, `model.trainable` に名前を書けば替えられる (README と config のコメントにも書く). どのパラメータにも当たらない名前があれば止まる. `finetune`: 全てのパラメータを学習する (定義の凍結 `train: false` も外す). 学習するパラメータが 1 つも無ければ止まる (`head` で頭にパラメータが無い場合など)
    - `train.log` に, 作り方, 既製の重みを読むノード, 学習するパラメータと止めたパラメータの数 (`partial` は学習する名前の接頭辞も) を書く
    - 作り方が `partial` か `finetune` の分類では, 学習を始める前に, 同じ定義で本体を止めて頭だけを学習したモデルも作り, 判定の表と損の差の表の相手にする (決め方は 14 の節の「本体を止めて頭だけ学習したモデル」). 使う人が結論で知りたいのは, 既製のモデルの力だけでどこまで出て, 微調整でどれだけ良くなったかだから. 回帰と, クラスでない出力の部品では作らない (部品の組でも, 出力の部品がクラスのときだけ作る). 回帰で既製の本体の力と比べることに意味があるか (値を当てる課題で既製の本体がどれだけ役立つか) をまだ決めていないため. 行の形は困らない. 部品の組の値の部品には, 作り方の部品が足す相手の行を作る形 (`added_rows`) が既にある
    - config の学習率は, `partial` と `finetune` では 0.0001 (既製の重みを大きく崩さないため), 他の作り方では 0.001
    - config の `data.batch_size` は, 既製の重みを元に学ぶ作り方 (`head`, `partial`, `finetune`) では 16, 一から学ぶ作り方では 64. 既製のモデルは一から学ぶモデルより大きく 1 件あたりのメモリが多いので, 手元の Mac のメモリに収まる大きさにする (whisper-tiny の微調整で, 64 ではメモリが 24GB まで膨らんで遅くなり, 16 では 8GB ほどに収まった)
    - 止めたノードの BatchNorm の統計は学習で変わる (凍結は勾配だけを止めるため). 統計も止めるなら, 定義のそのノードに `eval_mode: true` を書く (README にも書く)
    - 推論パッケージは, 一から学習と同じく, 定義と `final_model.pt` から作る
    - 自動のテストで, 図形の問題の例の作り方を `head` にして書き出し, 外部の重みを読む畳み込みの定義で短く学習して, 畳み込みの重みが読んだ重みのままであることと推論パッケージができることを確かめる. 既製の重みを読むノードの無い定義では出力先を作る前に止まることと, `model.trainable` に当たらない名前で止まることも見る
- 最良を選ぶ指標がその他の場合も書き出す. 最良のモデルは, 受け渡しの代わりの指標 (5 節の「最良を選ぶ指標」) で選ぶ (config の `trainer.monitor` と `trainer.mode` は受け渡しのまま). その他の指標の求め方を ML-Quest は知らず, 目印だけを残すと, 最初の検証で止まるか, 仮の値で最良を選んでしまうため. 書き出したプロジェクトには, その他の指標の名前と向きを残す (`make_project` が型によらず足す). 雛形が記録しない表の指標 (5 節の「最良を選ぶ指標」) も同じく書き出し, 名前と向きを残す
    - README: 最後に「その他の指標」の節を足し, 名前と向き, 書き出す学習のスクリプトが記録しないこと, 最良のモデルを選ぶ代わりの指標, 成功の基準をその指標で書いていると判定できないことを書く
    - config (`configs/default/train.yaml`): `trainer.monitor` の行の前に, その他の指標の名前と向きと置き換えたことのコメントを書く
    - 自動のテストで, 表の列の回帰でその他の指標を選んだ問題を書き出し, 代わりの指標で 1 エポック学習できることを確かめる
- `project_error(problem)` は, 書き出せない理由を `make_project` が出すエラーメッセージのまま返す (書き出せるなら `None`). 確認する順は次のとおり
    - 受け渡す値を作れるか (機械学習を使い, 雛形を組めない確認の `error` が無いか. 下の「残っている直すところ」)
    - 予測するの役割で, 正解の出どころが「無い」でないか. 正解が無いか少しで学ぶ異常の検知は除く. 文には, 正解が無いと学習できないことと, 次にすることを書く. 次にすることは正解の種類で分ける. 表の列 (と未回答) なら, 正解があれば出どころを選び直し, 無ければ役割をクラスタリングにする. 点群と画像の領域は表でないのでクラスタリングに進めない. そのため, 入力ごとの正解を用意して出どころを「対のファイル」にする, と書く. 他の種類は出どころを選び直す, とだけ書く. 課題 3 (点群) で, 予測するで正解の出どころが「無い」のまま書き出せてしまい, データの分析の段階で撮影が無いと止まった. 先へ進んでから失敗すると, どこで間違えたかが分からないため
    - 雛形の無い役割, 正解の種類, 出力の形 (`act`, `boxes`, `point_labels`, `position` (正解の種類だけ), `structured`, `action`) でないか. 文には理由と今できる回り道を書く (上の「雛形の無い役割, 正解の種類, 出力の形」)
    - 最良を選ぶ指標が許容範囲に入った割合 (`within_tolerance`) なら, 成功とみなすずれの上限 (`action.decision.tolerance`) が正の数か. 学習のスクリプトに上限を数で書くので, 列の名前や空では組めない (「それでも書き出す」でも止める)
    - 書き出せる役割と正解の種類か
    - 画像の生成なら, 出力の形が画像か, 指標が `loss` か `fid` か, 入れたデータが画像のディレクトリ (`image_folder`) か
    - 並べるなら, 出力の形が順位か, 入れたデータが表か
    - まとめるなら, 出力の形がグループか, 入れたデータが表か
    - 異常の検知なら, 出力の形が値か, 入れたデータが表か
    - 効果の見積もりなら, 出力の形が行動ごとの差か, 入れたデータが表か
    - 表の生成なら, 出力の形が表か, 指標が `loss` か `column_distance` か, 入れたデータが表 (下の「表の生成の雛形」) か
    - 方策なら, 集め方が今ある記録 (`log`) でないか, 指標が `loss` か
    - ファイルの組の役割で入れたデータがデータセットなら, バージョン 2 かバージョン 3 で役割と正解の種類が合うか (`items_message`. 他のバージョンと読めない `dataset.yaml` もエラー). 列の予測ではデータセットを見ない (読めない `dataset.yaml` のあるディレクトリで, 列の予測が止まらないように. ファイルの組のデータセットを入れた場合は `inspect_data` で通知する)
- `make_project` も `project_error` を使う (画面が同じ決まりをコピーして持たず, 2 つが食い違わないように). 書き出し先の既にあるファイルは見ない
- **残っている直すところ**: 確認の `error` は, 雛形を組めないものと組めるものに分ける (`check.split_errors`. `check` の結果を渡せば求め直さない)
    - 組めないもの: 受け渡しの値の形か, 学習のスクリプトの組み立てに使う答えのエラー (役割, 目的変数, タスク, 時刻, 列の使い方, 今のやり方をデータで書いたもの, 指標, 方策の安全上の制約, 環境の登録名, 必要な機能, データ. バージョンのエラー, 形の崩れ, 役割の数のエラーは全て). 雛形を組めない (組んでも動かない値をスクリプトや config に書く) ので, 指定しても書き出さない. 機械学習を使うかに答えていなければ「『機械学習を使いますか』に答えてください」で止める
    - 組めるもの: 項目の場所が, 課題 (`issue`), 分解, 決めることの文 (`action.who`, `when`, `what`, `basis`), 損得と制約 (`action.decision`), 成功の基準 (`verification`), 機械学習の仕組みの制約, 役割の文の答え (何を出すか, 比べる相手の名前, 使い道, 後段), 今のやり方での指標の値 (`evaluation.current`. 並べる値が外れるだけ) と同じ場所か, その下の項目のもの (`EXPORTABLE_ERRORS`. 頭の文字だけでは合わせない). 損得と制約の他は README の要約の文にしか使わないため. 問いと確認の全ての項目の場所を, どちらに分けるかテストで決めておく (新しい場所はテストに足さないと落ちる)
    - 損得と制約の `error` (問題の設定の確認と, 入れたデータの確認の 2 クラスでない目的変数) が残るときは, 雛形に渡す推論の意思決定 (`inference.decision`) を `None` にし, 学習のスクリプトは意思決定の既定値を付けずに推論パッケージを作る (崩れた値を書くと, スクリプトの読み込みか学習の後の推論パッケージの作成で止まるため). README の一覧と `train.log` にそう書く. このとき雛形の意思決定は `handoff` の値と違う
    - `open_errors(problem, inspected=None)` は, 組める `error` と, 入れたデータの確認 (`inspect_data` の返す辞書の `findings`) の `error` を, `check` と同じ形の並びで返す. 画面が覚えておいた `inspect_data` の結果を `inspected` に渡せば, 重い分析をし直さない. ただし結果のハッシュ値 (`key`. 下) が今の問題の設定とデータのものと違うか, 辞書でないか, `findings` が辞書の並びでなければ求め直す (古いか別の問題の設定の結果を信じないように). データを入れていなければデータの分は空. ML-EDA が無くてデータを読めない場合も, 確かめられていないので入る (文に「ML-EDA を入れると消える」と書く)
    - `inspect_data` の結果の `key` は `inspect_key(problem)` (公開の関数. 画面が分析の結果を覚えておき, 今のものかを比べるために使う): 答え (作った時刻と直した時刻, プロジェクトの記録, 元の場所を除く), データの場所と大きさと更新の時刻 (ナノ秒. ディレクトリは中のファイルの相対パスと大きさと更新の時刻を, ディレクトリごとに名前の順にたどって 10000 件 (`STAT_FILES`) までと, ファイルの数. 10000 件を超えたら, その先はたどらず大きさと時刻も見ずに, 超えたことだけを残す (とても多いファイルのディレクトリで, 答えを変えるたびに全てのファイルを見て重くならないように). リンクのディレクトリはたどらず, たどる間に消えたファイルとディレクトリは飛ばす), ML-EDA が入っているか, から作るハッシュ値. 中身を読まないので, 大きさと更新の時刻を変えない書き換えと, 10000 件より後のファイルの書き換え, 足し引きは見分けられない (そのときは `inspected` を渡さずに求め直す)
    - `make_project` は, これが空でなければ, 「それでも書き出す」と指定しなければ (`accept_errors=True`) エラーにする (エラーメッセージに初めの 3 つ). `inspected` も受け取る. 指定して書き出した場合は, README の最後に節を足す. まだ答えていない問いは, 今の答えで問う必須の問いのうち, 答えが空のもの (ML-Pathfinder の書き出すダイアログと同じ決まり). その error は, 「書き出した時点でまだ答えていない問い」の節に, 問いの題と場所を 1 問に 1 行で書く. 残りは「書き出した時点で残っていた直すところ」の節に, 一覧 (項目の場所と文. 文の改行は空白にして 1 行の箇条に) を書く. どちらの節にも, 答えるか直すまで推論の段階で問題につなげないことを書く (無い方の節は書かない). 答えていないだけの問いを「直すところ」と呼ぶと, 間違えていないのに直せと言われたように読めるため. 問題の設定の確認の直すところが残るなら, 推論の段階に渡す値 (`handoff`) を作れないため. 入れたデータの確認の直すところだけなら, `handoff` はデータを読まないので値を作れてしまい, 同じエラーのまま使われるため (README はどちらかを書き分ける). 意思決定の既定値を付けないときは, README の「次にすること」の推論の文もそう書く. 後で学習が失敗したり結果がおかしかったりしたときに, 原因に戻れるように
    - 「それでも書き出す」の指定を書き出す側 (このライブラリ) で受け取るのは, 画面を通さない書き出しでも, 直すところが黙って残らないようにするため. 雛形とデータの分析の段階のレシピの下書き (`recipe_from`) は, 確認を除いた同じ値 (`export_stages`. 組めない `error` で止め, 組める `error` を返す) を使う. 推論の段階に渡す値 (損得の既定値を使う ML-Provide のつなぎなど) は `handoff` で, 全ての `error` で止まる (後続の段階が直すところの残る損得を受け取らないように)
    - `project_error` は組めない理由だけを返し, 組める `error` は含めない (指定すれば書き出せるため)
    - エラーメッセージの「accept_errors=True を渡してください」はライブラリを使うコード向け. 画面 (ML-Pathfinder) はこの文を出さず, 一覧と「それでも書き出す」の確認を自分の文で出し, 確かめたときだけ指定する
- 画像, 文, 音声の分類の雛形は, 自動のテストで問題の設定から推論パッケージまで通す. 合成のデータ (Pillow で描いた 2 クラスの画像の `<クラス>/<画像>.png`, 2 クラスの短い文の `<クラス>/<文>.txt`, 標準ライブラリの `wave` で書いた低い音と高い音の正弦波の 2 クラスの音声の `<クラス>/<音声>.wav`. 音声の長さはばらつかせる) を `attach_data` で入れて書き出し, `recipe_from` の雛形 (文は `vocabulary`, 音声は `fix_length` を足す) で ML-EDA の `export_dataset` で書き出したデータセットと, 形, 語彙の数, クラスの数を合わせたモデルの定義 (画像は 2 次元の畳み込みと平均のプーリング, 文は埋め込みの平均, 音声は時間の向きの 1 次元の畳み込みと時間の平均. どれも全結合 1 層で出力. 音声を平らにして全結合にしないのは, 重みの数が標本の数に比例し, 音のずれにも弱いため) を `record_project` の場所に置き, 2 エポック学習して, 推論パッケージの確認が学習の記録と合うかを見る (比べられるように, 監視する指標は `accuracy`). README の文と書き出せることは ML-EDA だけで見て, 学習と推論パッケージは ML-Found, ML-ModelControl, ML-Inference と PyTorch が入っている場合に動かす (CI の `train` のジョブ. 下の「ファイルの組の雛形」の最後と同じ)
- 表の分類と回帰の雛形は, 自動のテストで結果の良し悪しの判定の表まで通す. 解約の問題の例と同じ列の合成の会員の表 (200 行) を入れて書き出し, 文字の列を削除したレシピで書き出したデータセットと全結合 1 層の定義で短く学習し (回帰はテスト用の分割を作らない), 判定の表の数が, 実験の定義のコピーと `final_model.pt` から組み立てたモデルで数え直した値と合うかを見る. 列ごとのずれの表 (正解の列が 1 つと 2 つ) と見逃しと空振りの表も, 同じモデルで数え直した値と合うかを見る. 画像, 文, 音声の分類の学習のテストも, 判定の表の当たりの数がテスト用の accuracy と合うかを見る
- 表と時系列の雛形が学習から推論パッケージまで通るか (今のやり方との比べを含む) は, 自動のテストでは見ない. 雛形を変えたら, 合成のデータで予測 (量を決める. 今のやり方は k 期前), 回帰 (今のやり方は列. RMSE を監視), 分類 (対象を選ぶ. 今のやり方は回したかの列) の雛形に, `record_project` の場所へデータセットの書き出しとモデルの定義を置き, 学習から推論パッケージまで通るか, 推論パッケージの確認が学習の記録と合うか, 検証用とテスト用の比べる相手の評価の表が全ての行で書かれるかを確かめる
- 書く前に, 既にあるファイル (上書きしない場合) と, ディレクトリを作れない場所 (同じ名前のファイルがある, など) を全て確かめ, 1 つでもあれば何も書かずにエラーにする
- 雛形は出発点で, 利用者が書き足す. 書き出した後の問題の設定の変更は, 雛形には自動で反映しない (書き出し直すか手で直す)

### 雛形の約束

`model_contract(problem)` は, 書き出す雛形の学習のスクリプトがモデルの定義 (ML-ModelControl の定義) に求める入力と出力の約束 (雛形の約束) を返す. モデルの作成・選定の段階 (ML-CreateArchitecture) は, 定義をプロジェクトに保存する前にこれで確かめ, 約束をコピーして持たない (雛形を変えたときにコピーが古くならないように). 雛形の学習のスクリプトが `validate` の後に確かめる名前 (下の各節の「モデル」) と約束の名前は, 同じ定数 (`model_names.py`) から作る.

- **形**: 辞書の `skeleton` (`skeleton_type` の名前), `inputs` と `outputs` (項目の並び), `extra_outputs` (約束に無い出力を持ってよいか), `frame` (枠の名前), `form` (推論パッケージの出力の形. ML-Inference の `FORM_NAMES` の値), `per_item` (1 件の出力の大きさの説明. 画面の文). `frame`, `form`, `per_item` は 14 の節の「軸, 枠, 部品」の表 (`frames.py`) から引く. 約束のある型は出力の形が 1 つ. 約束の無い型 (下の「約束が無い雛形」) は `None` を返すので, 枠と出力の形は `frames.py` の `frame_of` と `BUNDLE_FORMS` から引く. 項目は `name` (名前. `None` は名前を問わない), `dtype` (雛形が型で入力を見分ける場合の型. 他は `None`), `width` (形の最後の次元の大きさのキー. 決まらなければ `None`), `size` (問題の設定か雛形で決まる最後の次元の大きさ. 決まらなければ `None`), `label` (最後の次元の大きさの説明. `width` が無ければ `None`), `text` (項目の説明), `offset` (`widths` で渡した数に足して比べる数. 効果の見積もりの `s_learner` の入力の処置の列の 1. 他は 0), `optional` (定義に無くてもよい入力か. 画像の生成の条件 `cond` だけ `True`). 入力は約束の数だけで, 約束に無い入力は持てない
- **最後の次元の大きさのキー**: 数はデータセットか環境で決まるので, 使う側が求めて渡す. キーは ML-ModelControl の同梱の例の書き換える引数 (`example_args`) と同じ名前. `features` はモデルの入力の行の幅 (異常の検知, 効果の見積もり, 価格の最適化, 需要の予測と発注はデータセットの ML-EDA の `model_inputs` の入力 `x` の最後の次元の大きさで, 学習に使う列の数. まとめると表の生成はエンコード後の列数で, 表の生成は `table_encoding` の `width`, クラスタリングは学習のスクリプトが `train.log` の初めの行に書く), `users` と `items` は学習用の利用者とアイテムの数 (`rank_encoding`), `levels` は学ぶ水準の数 (`size` に受け渡しの `demand.levels` の数), `observations` は観測の要素の数, `actions` は行動の数か次元の数 (どちらも環境の空間), `condition` は画像の生成の条件の次元 (クラスの数. ML-ModelControl の書き換える引数の名前と合わせて持つが, 約束の項目には使わない. データセットから求める処理が使う側にまだ無いので, 学習のスクリプトが確かめる)
- **約束が無い雛形**: 機械学習を使わない, 列の予測 (`column`) と画像の領域と点群 (`items`) (入力の名前を問わず, 形はデータセットの `model_inputs` に従う), 異常の検知の距離に基づく異常スコアは `None`

| 型 | 入力 | 出力 |
| --- | --- | --- |
| `anomaly` (オートエンコーダー) | `x` (`features`) | `recon` (`features`). 他の出力も持てる |
| `rank` | `user` (`users`), `item` (`items`) | `score`. 他の出力 (`user_embedding` と `item_embedding` など) も持てる |
| `group` | `x` (`features`. エンコード後の列数) | `embedding`, `similarity`. 他の出力も持てる |
| `uplift` | `x` (`features`. 処置の列を除いた学習に使う列の数) | `treated`, `control` (どちらも `size` 1). 他の出力も持てる |
| `uplift` (効果の決め方が `s_learner`) | `x` (`features`. 特徴の列と処置の列の数. 渡すのは他の効果の見積もりと同じ学習に使う列の数で, `offset` 1 を足した学習に使う列の数 + 1 と比べる. ML-ModelControl の同梱の例 `tabular_uplift_s` の書き換える引数 `features` はこの + 1 の数) | `outcome` (`size` 1). 他の出力も持てる |
| `price` | `x` (`features`. 特徴の列と値段の列の数) | `units` (`size` 1). 他の出力も持てる |
| `demand` | `x` (`features`) | `quantiles` (`levels`). 他の出力も持てる |
| `table` | 名前を問わないノイズを加えた行 (`features`. エンコード後の列数) と, `dtype: int64` の時刻 | 名前を問わないノイズの予測 (`features`) の 1 つ |
| `generate` | 名前を問わないノイズを加えた画像と, `dtype: int64` の時刻と, 無くてもよい条件 `cond` (データセットに目的の値がある場合だけ置く. 最後の次元の大きさは学習のスクリプトが確かめる) | 名前を問わないノイズの予測の 1 つ |
| `policy` | 名前を問わない観測 (`observations`) の 1 つ | 名前を問わない行動 (`actions`) の 1 つ |

`check_model_contract(problem, spec, widths=None)` は, 定義の辞書 (ML-ModelControl の定義を読んだもの. `inputs` は名前から `shape` と `dtype`, `outputs` は名前から出どころ) を雛形の約束と比べ, 確認の一覧 (9 節と同じ `level`, `id`, `message`. 全て `error`) を返す. `id` は直す場所 (`inputs`, `inputs.<名前>`, `outputs`). 見るのは, 約束の名前の入力か出力が無い, 約束に無い名前の入力がある, 名前を問わない入力の数が違う, `dtype: int64` の入力が 1 つでない, 他の出力を持てない雛形で出力の数が違う, 入力の形の最後の次元の大きさが `widths` (キーから数) か `size` の数と違う (数の分からないキーと, 形の無い入力は見ない). 定義の出力は形が無いので, 出力の最後の次元の大きさは見ない (需要の予測と発注の雛形は組み立てたモデルで見る). ML-ModelControl の `validate` の確認はしない (依存しない). 約束が無ければ空

### ファイルの組の雛形 (「予測する」の役割で, 画像の領域と点群)

「予測する」の役割で正解の種類が画像の領域 (`mask`) か点群 (`point_cloud`) の役割は, ML-EDA のファイルの組のデータセット (バージョン 2 かバージョン 3. `export_image_masks`, `export_capture_clouds`) で学習する雛形を書き出す. 領域は画像と領域の対から小さなモデルで領域の分割を学び, 点群は多視点の撮影 (画像, 姿勢, 深度) と正確な点群の対から, 深度から戻した点で物の表面の点群を予測する (Chamfer 距離を数エポックおきに検証). ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`).

- **データ**: 入れたデータがファイルの組のデータセット (バージョン 2 かバージョン 3) なら, プロジェクトの `data/` にコピーし, config の `data.dataset` をその場所にする (データの分析は済んでいる). README にはバージョンと, バージョン 3 なら項目ごとの1 件ごとの前処理を書く (推論でも新しい 1 件に同じ手順をかけるため). データを入れていないか, 入れたものがファイルの組のデータセットでない (場所だけを答えた元の画像のディレクトリなど. `attach_data` は ML-EDA が読めるものだけを入れる) なら, `outputs/dataset` にし, README で ML-EDA の書き出しの関数と引数 (正解の出どころ `origin` を含む) を案内する (入れたものは列の予測と同じく `data/` にコピーする). 書き出しの設定を反映していれば (`data.export`), 案内にその引数 (ディレクトリ, 分割, グループの数, 1 件ごとの前処理) を添え, データの分析の段階の「この問題から始める」で書き出せば `outputs/dataset` に入ることを書く
- **学習のスクリプト**: `load_items(...).split(...)` を torch の `Dataset` に包み (領域は値からクラスの番号の表で番号に. 名前の無い値 0 は背景 (`background`) のクラスとして足す (除くと正解が全て対象の外になり, loss 0, IoU 1 の見かけだけの学習になるため. README にも書く). 他の名前の無い値と負の値は loss と IoU から除き, `train.log` に警告を出す. クラスが 2 つ未満なら止める. 撮影は深度から世界の座標の点に戻し (深度の大きさが画像と違えばカメラの内部の値を縮める), 決まった数を選ぶ. 学習用は読むたびに選び直し (torch の乱数から. 実験の種で同じ並び), 検証用とテスト用は件ごとに決まった選び), ML-Found の `Trainer` を継承して loss と指標を書く. 検証用の分割が無ければ学習の前に止めて案内する. テスト用の分割があれば, 学習した後の重みの指標を `save_evaluation` で `evaluations/` に残す (評価のエポックと説明は, 最良のモデルに戻した場合 (`trainer.final_weights` が `best`) だけ最良のエポック, 他 (`select_best: false` など) は最後のエポック). 比べる相手は, ファイルの組の役割に今のやり方をデータで書く問いが無いので, 今のやり方での指標の値 (`evaluation.current`) を答えていれば, テスト用の評価の後に, テスト用の値 (`iou` は背景を除く平均, `chamfer`) と並べて列の予測と同じ形の評価の表 (`evaluations/baseline_test.json`. 「別のデータで数えた値との比べで目安です」を添える) に書き, README にも書く. 答えていなければ, その旨と, 8 の問いの題に答えて書き出し直せば並べること (指標が `loss` なら `iou` (領域) か `chamfer` (点群) を選ぶことも) を, コメント, README, `train.log` に書く. テスト用の分割が無ければ, 評価しないことと並べないことを `train.log` に 1 行で書く. 答えた値にエラーがあれば, 列の予測の画像と文と同じく答えていない扱いにする
- **モデル**: config の `model.spec` は列の予測と同じ `models/model.yaml` (ML-ModelControl の定義の場所) にする. `record_project` がこの場所を `project.model_spec` に記録するので, ML-CreateArchitecture は問題の設定を一覧から選んでそこに保存でき, ML-Dashboard の起動にも場所を打たずに済む. `train.py` はその場所にファイルがあれば ML-ModelControl で組み立て, 無ければ (場所を空にした場合も) 仮のモデル (`PlaceholderModel`. 動く小さなモデル) で学習し, `train.log` にその旨を書く (定義を組む前でも学習を確かめられるように. 置いたかどうかはファイルがあるかで決め, config は書き換えない). config の `model.placeholder: true` は, このように定義のファイルが無くても仮のモデルで学習できることの目印で, ML-Dashboard の学習の準備はこれがあれば定義が無いことを通知にとどめ, 準備ができていないとはしない (`train.py` 自身は読まない. ML-Found はプロジェクト固有の項目として読まずに通す). 列の予測の雛形は定義が無いと止まるので書かない. 仮のモデルには, 課題に合うモデルに置き換える目印 (`TODO`) を付ける. 定義があれば, 列の予測と同じく ML-Found が実験にコピーしたものから組み立て, 推論パッケージにも渡す (11 節の「モデルの定義のコピー」. コピーできなかったときもプロジェクトの定義で学習する)
- **画像の領域**: loss は画素ごとの交差エントロピー. 指標 `iou` は, エポック全体の重なりと和の画素数から求めた, 背景 (値 0) を除くクラスの IoU の平均 (`on_epoch_end` で全ての段階に記録. 最良を選ぶのは検証の `valid/iou`). 同じ値を `miou` の名前でも記録する. クラスの平均の IoU は文献で mIoU と呼ぶので, 使う人が `miou` を選んでも `valid/miou` で最良を選べるようにするため. `iou` の名前は, 推論パッケージの確認が使うので残す. 今のやり方での指標の値 (`evaluation.current`) は, 最良を選ぶ指標に選んだ名前 (`iou` か `miou`) で, テスト用の値と並べて評価の表 (`evaluations/baseline_test.json` の `<名前>`, `<名前>_baseline`, `<名前>_diff`) に書く. 評価の表の列の名前を, 問題の設定と学習の記録の名前にそろえるため. 答えていなければ, README と `train.log` の案内で `miou` か `iou` を選んで答えるよう書く. クラスごとの IoU はテスト用の評価 (`evaluations/test_iou.json`) の行 (`class` と `iou`. 最後の行 `mean` が `iou` と同じ平均) に残す. 検証の記録にはクラスごとの値を書かない (クラスの名前は課題ごとに変わり, 多いと学習の記録の列が増えて学習・評価の画面のグラフが読めなくなるため). クラスの名前は `dataset.yaml` の `classes`, 無ければ `values` (どちらも無ければ止めて案内). 予測にも正解にも無いクラス (空と空) の IoU は 1 (当てるものが無く, 外してもいない. 監視する指標が nan だと ML-Found が止まるためでもある). 検証用の分割の正解に背景しか無ければ `train.log` に警告を出す
- **点群**: loss は 2 乗の距離の Chamfer (PyTorch だけで書く). 指標 `chamfer` (距離の Chamfer. 単位はデータセットのまま) は重いので, 検証したエポックの検証の段階だけで, バッチごとに求めて返す (ML-Found が件数の重みで平均する. 予測を貯めないので, 件数が多くても記憶が増えない) (`trainer.valid_every_n_epochs: 2`. ML-Found は検証しないエポックの記録に `valid/` を書かず, 最良, 打ち切り, 学習率の調整を検証したエポックだけで判定する. 打ち切りの待つ回数は検証の回数). 入力は撮影 (`capture`. OpenGL の軸, 深度は `z` だけ) か点群 (`point_cloud`)
- **実験の名前**: config には JSON の文字列 (引用符付き) で書く (`null`, `true`, `123` のような名前も文字のまま読めるように. 列の予測も同じ)
- **監視**: config の `trainer.monitor` と `trainer.mode` は受け渡しの値 (`valid/iou` か `valid/miou` と `max`, `valid/chamfer` と `min`, `valid/loss` と `min`)
- **task.yaml**: ML-Found の `task_from_dataset` でデータセットから役割, 正解の種類と出どころを埋め, 問題の設定の出力の形 (`output`), 何を出すか (`what`), 作り方 (`method`) を足して `write_task` で書く
- **正解の出どころ**: README に書く. 正解の出どころが今の処理 (`process`) なら, 「指標はその処理との一致で, モデルはその処理を超えられない」と書き, 書き出しで `origin` に処理の名前と設定を渡すよう案内する (ML-EDA の `settings` は辞書なので, 問題の設定の文は `{"note": ...}` にして渡す). 入れたデータセットの `target.origin` も添える
- **見本**: 学習とテスト用の評価の後に, 検証用の分割の先頭の数件 (`SAMPLES`. 既定 3) の入力, 予測, 正解を ML-Found の `save_sample` で `samples/` に書く (学習の後なのでエポックは null. 名前は `valid_<番号>_input`, `valid_<番号>_predicted`, `valid_<番号>_target`. 説明に件の `id`). ML-Dashboard の見本のタブで見るため. 領域は入力を `image`, 予測と正解を `mask` にし, 予測のクラスの番号は領域の値に戻して, 正解はデータセットの値のまま書く (どちらもデータセットと推論の出力と同じ値). `classes` は値から名前の表 (名前の無い値 0 の `background` を含む). 点群は入力の点, 予測, 正解を検証と同じ選びの点で `point_cloud` にし, `convention` に単位 (`normalization.units`, 無ければ正解の項目の `units`) と, 正規化したデータセットなら件の `shift` (件の表の `normalization.columns` の値を ML-EDA の向きのまま. 見本の一覧のバージョン 2 と同じ向きなので, ML-Dashboard が元の座標に戻せる) を書く. 書く前に件ごとに入力, 予測, 正解の 3 つの値が ML-Found の `save_sample` で書けるか (画像は (高さ, 幅) か, チャンネルが 1, 3, 4 の (チャンネル, 高さ, 幅) か (高さ, 幅, チャンネル) の有限の値, 領域は 0 から 255 の整数, 点群は (点の数, 3) の有限の座標. ML-Found の `save_sample` の決まりと同じ) を確かめ, 1 つでも書けない件は 3 つとも書かずに `train.log` に件と理由の警告を出し, 次の件に進む (予測と正解の無い半端な見本を残さないように). 学習の結果と推論パッケージは残す
- **推論**: `model.spec` の場所に ML-ModelControl の定義がある場合, 学習とテスト用の評価の後に, 実験の中の `inference/` に ML-Inference の推論パッケージを `make_bundle` で作り (名前は実験の名前), 推論パッケージの確認を `train.log` に書く. 1 件の扱い (`items`) は学習と同じものを渡す. 領域は入力と正解の項目の名前と, クラスの番号ごとの領域の値 (値の番号の表から), 点群はそれに加えて選ぶ点の数 (`data.input_points`, `data.target_points`) と検証用の分割の乱数の種 (`data.seed` + 1). 検証用の分割と同じ点を選ぶので, 推論パッケージの確認 (`valid/iou`, `valid/chamfer`) が学習の記録と合う. 仮のモデル (`PlaceholderModel`) は定義が無く推論パッケージにできないので, 作らない理由を `train.log` に書く. README には, 推論パッケージを推論の段階で登録すること, 新しい画像や撮影を推論すると領域の値か元の座標の点群が返ること, 仮のモデルでは推論パッケージを作らないことを書く
- 合成のデータ (`ml_eda.synthetic`) から書き出した 2 つのバージョン 2 のデータセットと, 1 件ごとの前処理をかけた 2 つのバージョン 3 のデータセットで, 雛形を書き出し, スクリプトが Python として読めることをテストで確かめる. ML-Found と PyTorch が入っていれば 2 エポック学習まで通し, 学習の後の見本 (一覧のバージョン 2, 領域の値の名前の表, 点群の `shift`) も見る. ML-Inference も入っていれば, `models/model.yaml` にモデルの定義を置いた雛形で推論パッケージまで作って確認が学習の記録と合うかを見る (入っていなければ飛ばす). CI の `train` のジョブは CPU の PyTorch と ML-Found, ML-ModelControl, ML-Inference の main を入れてこれらを動かし, 飛ばしたテストがあればエラーにする (他のジョブは入れないので飛ばす. 入れ忘れで黙って飛ばさないため). 雛形を変えたら, 合成のデータで ML-ModelControl の同梱の例 (`unet_segmentation` のクラスの数を合わせたもの, `point_cloud_predictor`) を `record_project` の `model_spec` に置き, 学習, 見本, 推論パッケージまで通るかと, 点群の見本を元の座標に戻すと元の点群に重なるかを確かめる

### 画像の生成の雛形 (「生成する」の役割で, 画像)

「生成する」の役割で正解の種類が画像 (`image`) の役割は, 画像の生成 (学んだ画像に似た画像を作る) の雛形を書き出す. データセットにクラスの目的の値があれば, それを条件にして作り (下の「条件」), 無ければ何も渡さずに作る (条件の無い生成). ノイズを加えた画像と時刻から加えたノイズを当てる拡散のモデル (DDPM の学び方) を学び, loss と作った画像の見本 (最良を選ぶ指標が FID なら FID も) で評価し, ML-Inference のノイズだけの推論パッケージを作る. ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`).

- **書き出せる条件**: 出力の形が画像 (`image`), 最良を選ぶ指標が `loss` か `fid` (受け渡しの監視は `valid/loss` か `valid/fid` で, どちらも `min`), 入れたデータが画像のディレクトリ (ML-EDA の `image_folder`. 入れていなくてもよい). 条件にできるのはデータセットのクラスの目的の値だけで, 値, 文, 画像を条件にする生成は扱わない (14 の節の「無い部品」)
- **データ**: ML-EDA の画像のデータセット (バージョン 1. 画像のディレクトリを `image_folder` で読み, 目的変数の無いレシピ (`task: none`) で書き出す. 上の「後続の段階との受け渡しと反映」の雛形. クラスか値を目的変数にしたレシピも読む) を, 列の予測と同じく `outputs/dataset` から読む (`load_dataset` の `tensors` は目的の値の無い `(画像,)` か, 目的の値のある `(画像, 目的の値)`). 入れた画像のディレクトリは列の予測と同じく `data/` にコピーする. 種類が画像でないデータセットと, 検証用の分割の無いデータセットと, FID を数えるときは検証用の画像が 2 件より少ない (FID の共分散を求められない) データセットは, 学習の前に止めて案内する
- **値の尺度**: 画像はデータセットの 0 から 1 の値のまま学ぶ (-1 から 1 に直さない). ノイズだけの推論パッケージは出力を元の尺度に戻す仕組みが無いので, 作る画像がデータセットと同じ尺度になるように. 拡散のノイズは標準偏差 1 なので, 尺度の違いは学習で吸収する. 作った画像は 0 から 1 の外にも出うる (見本は 0 から 1 に収めて書く)
- **学習**: 線形のノイズの予定 (config の `diffusion.train_steps`, `beta_start`, `beta_end`. 既定は 1000, 1e-4, 0.02. ML-Inference の `ddim` の既定と同じ) の累積の alpha で, 無作為の時刻のノイズを加え, 加えたノイズとの平均二乗誤差を loss (`loss`) にする. 検証は, エポックごとに同じ種 (`experiment.seed`) の乱数で時刻とノイズを選ぶ (エポックの間で比べられるように. 監視は `valid/loss` と `min`). ML-Found の `Trainer` を継承して step を書く. 重みの指数移動平均は ML-Found の `trainer.ema.decay` (既定 0.995. 0.999 では少ないデータと短い学習で更新の回数が 1 / (1 - decay) に届かず, ほぼ初めの重みのままになるため. config と README に, 更新の回数がそれより十分多くなるようにと書く) に任せ (自分で `AveragedModel` が無い), 検証は評価のモデル (`eval_model()`) で, 学習は学習しているモデルでする. 最良のモデルと `final_model.pt` は EMA の重み
- **FID**: 最良を選ぶ指標が `fid` のときだけ数える (`train.py` の `COUNT_FID` が `True`. `loss` では数えず, config に `fid` の機能, 検証の間隔, `fid` の項目を書かないので, pytorch-fid も重みも不要). ML-Found の `FrechetInceptionDistance` を, `Trainer` を継承した `on_epoch_end` の検証 (`trainer.valid_every_n_epochs` ごとと予定の最後のエポック. FID のときの config は 5. `loss` のときは書かず, 毎エポック検証する) で使い, `fid` を返して `valid/fid` として `history.csv` に残す. 本物は検証用の分割の画像を 1 回だけ足して使い回し, 作った画像は検証のたびに `reset_fake` で入れ替える. 作る画像は見本と同じ種 (`diffusion.sample_seed`) と回数 (`diffusion.sample_steps`) の DDIM で, 検証用の画像と同じ件数を `data.batch_size` ごとに評価のモデル (`eval_model()`. EMA があれば EMA) で作る (始まりのノイズは見本と同じく 1 つの生成器から 1 件ずつ引くので, エポックの間で同じノイズから比べられる). 画像はデータセットの 0 から 1 の尺度のまま学ぶので, `(x + 1) / 2` にはせず, 0 から 1 に収めて渡す (FID は範囲の外をエラーにするため). 特徴は config の `fid.features` で, `inception` (既定. pytorch-fid の学習済みの Inception で, 次元は `fid.dims`. 既定 2048. 初めて使うときに重みを取る) か `pixels` (画素をそのまま並べた特徴. 重みを取らずに動くことを確かめるためのもので, 他の FID と比べられない. 画素の次元の共分散を求めるので, 小さな画像の確認用). 他の値は出力先を作る前に止める. README に, 比べる FID は同じ件数で数え, 件数は特徴の次元より多くすること (少ないと目安にとどまる) と, 重みの取り方を書く
- **条件**: データセットのタスクが `classification` (`CONDITION_TASKS`) でクラスの目的の値があれば, クラスのワンホットを条件のベクトルにする (`condition_vectors`). 次元はデータセットの説明の `classes` の数で, 分割によらない. `classes` が無ければ, 出力先を作る前に止める. 条件はモデルの入力 `cond` (ML-ModelControl の同梱の例 `conditional_diffusion_denoiser` と同じ名前) に渡す. タスクが `regression` の値は条件にせず, 条件の無い生成で学び, そのことを `train.log` に書く. 条件を落とした行を 0 のベクトルで表すので, 値が 0 の行と区別できないため
- **条件の学び方**: classifier-free guidance で学ぶ. 学習の step では, config の `diffusion.condition_drop` の割合の行の条件を 0 のベクトルに置き換え, 条件なしの予測も同じモデルで学ぶ. 検証とテスト用の loss は条件を落とさずに数える
- **条件で作るとき**: 見本と FID では, 条件ありの予測 ε_c と 0 のベクトルの予測 ε_u を, `diffusion.guidance` の重み w で (1 + w) ε_c - w ε_u に混ぜる. w が 0 なら条件ありの予測だけを使い, モデルは 1 回だけ呼ぶ. 条件の無い生成では条件の部分を通らず, 乱数の使い方も変わらないので, 今と同じ画像を作る
- **条件の既定値**: `condition_drop` は 0.1, `guidance` は 0.3. classifier-free guidance の論文 (Ho and Salimans) が比べた範囲 (落とす割合は 0.1 と 0.2, 重みは 0.1 から 4 ほど) から, FID を見るときに使う小さい重みの側を選ぶ (記憶による値で, 論文の表では確かめていない). 重みを大きくすると条件に沿うが, 多様さが減る
- **条件で止める場合**: 次の場合は出力先を作る前に止める. 定義の入力の `cond` の有無がデータセットと合わない. `cond` の最後の次元の大きさがクラスの数と違う. `condition_drop` が 0 以上 1 未満でない. `guidance` が負. ML-Inference のノイズだけの推論パッケージは条件を渡せないので, 条件のある場合は作らず, 理由を `train.log` に書く
- **繰り返しの回数**: 見本と推論パッケージの `diffusion.sample_steps` が 1 から `train_steps` でなければ, 出力先を作る前に止める (ML-Inference の `ddim` がエラーにするので, 学習の後に止まらないように)
- **データの手順**: README に, 大きさがそろわなければ `resize`, チャンネルの数がそろわなければ `grayscale` か `rgb` を1 件ごとの前処理に足すと書く. `train.log` の初めの行は「作るもの: <何を出すか>」
- **モデル**: config の `model.spec` は `models/model.yaml`. 定義があれば ML-ModelControl で組み立て (列の予測と同じく ML-Found がコピーした定義から), 無ければ仮のモデル (`PlaceholderModel`. 時刻の正弦波の埋め込みを足す 3 段の畳み込み. 幅 `model.width` は埋め込みの幅にも使うので偶数. 目印 `TODO`) で学習し, `model.placeholder: true` を書く (ファイルの組の雛形と同じ). 定義の入力は, 条件 `cond` の他に 2 つで, `dtype: int64` の入力を時刻, もう 1 つをノイズを加えた画像とみなし, 入力の名前で渡す (`cond` の他が 2 つでないか, int64 の入力が 1 つでなければ, 出力先を作る前に止める). 仮のモデルは, 条件のある場合は条件を全結合で時刻の埋め込みと同じ幅にして足す. 出力は画像と同じ形のノイズの予測
- **テスト用の評価**: テスト用の分割があれば, 学習した後の重みの loss を, 検証と別の決まった種 (`experiment.seed + 1`) で数え, `evaluations/test_loss.json` (`loss` と件数 `rows`. 向きは `loss` が `lower`) に書く. loss は今のやり方で数えられないので, 今のやり方とは比べない (今のやり方での指標の値の問いも出ない)
- **見本**: 学習した後の重みで, 推論パッケージと同じ種 (`diffusion.sample_seed`) と回数 (`diffusion.sample_steps`) の DDIM (決まった道, `eta` 0) で 8 件 (`SAMPLES`) を作り, `generated_<番号>` として書く. 始まりのノイズは推論パッケージと同じく 1 つの生成器から 1 件ずつ引くので, 推論パッケージに同じ種と件数を渡すと同じ画像になる. 条件のある場合は, i 件目を検証用の i 件目 (足りなければ頭から繰り返す) と同じ条件で作り, そのことを見本の説明 (`caption`) に書く. 見比べるために検証用の本物の画像 4 件も `valid_<番号>_real` に書く. 書けなければ `train.log` に警告を出し, 学習の結果と推論パッケージは残す
- **推論**: 定義があれば, 学習の後に実験の中の `inference/` に, ML-Inference のノイズだけの推論パッケージ (バージョン 5. `make_bundle` のデータセットに `None`) を作る. 手順は `ddim` (回数と種は config の `diffusion.sample_steps` と `sample_seed`, 設定は学習と同じノイズの予定と `eta` 0), 入力は画像の入力を `state`, 時刻の入力を `time`, 出力は `image` と 1 件の形 (データセットの `(チャンネル, 高さ, 幅)`). 正解が無いので推論パッケージの確認と学習の記録は比べない. 仮のモデルは定義が無いので作らず, 条件を受けるモデルは推論パッケージが条件を渡せないので作らず, どちらも理由を `train.log` に書く
- **task.yaml**: `role: generate`, `output: image`, 作るもの (`what`) と作り方 (`method`) に, 正解の種類 `target.kind: image`, 正解の出どころの種類 `target.origin.type` と, 学習に使ったデータセット (`dataset` の場所と `dataset.yaml` の名前とバージョン) を `write_task` に渡して書く. 出どころの種類は問題の設定の正解の出どころ (`target.source`) から決める (`generation_origin`): 自分自身 (`self`) なら, 学んだ画像そのものが正解なので ML-Found の `self` にし, 他は雛形では決められないので `unknown` にする. `self` がある ML-Found が必要. 学習のスクリプトは, 出力先を作る前に ML-Found の出どころの値 (`ORIGIN_TYPES`) に書く値があるかを確かめ, 無ければ「この雛形は正解の出どころ self がある ML-Found が必要です. ML-Found を git の main に上げてから学習し直してください」と示して止まる (`write_task` の分かりにくいエラーで止まらないため). 書き出す README の「次にすること」にもこの要件を書く (出どころが `self` のとき). 出どころの名前は書かない (null). ノイズだけの推論パッケージには出どころを渡さない. データセットはバージョン 1 (`load_dataset` で読む画像のデータセット) で, 役割と正解の出どころが無い (ML-Found の `task_from_dataset` はバージョン 2 と 3 だけを読み, パスで渡すとバージョン 1 の `dataset.yaml` で止まる) ので, パスではなく場所と名前とバージョンの辞書 (`path`, `name`, `format_version`. バージョンは読んだ `dataset.yaml` の `format_version` で 1) で渡し, `task.yaml` の `dataset.format_version` に 1 を書く. 書くだけの `dataset.format_version` は, 出どころ `self` がある ML-Found なら 1 以上の整数を受け付けるので, バージョンのための確認は足さない (出どころの確認で足りる)
- **必要な機能**: `requires` は列の予測と同じ `eda`, `modelcontrol`, `inference` と, 最良を選ぶ指標が FID なら `fid` (pytorch-fid. `fid.features: pixels` でも確かめる) と, 受け渡しの `requires`
- 合成の画像 (Pillow で描いた丸の 8 × 8 の画像) を入れて書き出し, 案内どおりにデータセットを書き出して, 書き出せることと README と config をテストで確かめる. PyTorch と ML-Found が入っていれば仮のモデルで 2 エポック学び, 見本と評価があり, FID を数えず (`valid/fid` が無い), 推論パッケージを作らないことと, 指標に `fid` を選んだ雛形 (config に `fid` の機能, 検証の間隔 5, `fid` の項目) が重みを取らない `fid.features: pixels` で `valid/fid` を検証するエポックだけに残し, それで最良を選ぶことを, ML-ModelControl と ML-Inference も入っていれば小さな定義を置いて学び, `task.yaml` に正解の種類と出どころ (`self`) と書き出したデータセットの場所と名前とバージョン (1) が入り, `train.log` に ML-Found の `self` の説明の文が出ることと, ノイズだけの推論パッケージが同じ種の見本と同じ画像を作ることを見る. 丸と四角の 2 クラスの画像をクラスを目的変数にして書き出し, 条件で止める場合 (`cond` の無い定義, 次元の違う定義, 範囲の外の `condition_drop` と `guidance`) は出力先を作る前に止まることを見る. 目的変数の無いデータセットに `cond` のある定義を置いた場合も同じく見る. 条件を受ける定義と仮のモデル (FID を `pixels` で数える) で学び, 見本が検証用の画像と同じ条件で作られ, 推論パッケージを作らないことも見る. 出どころの種類の決め方 (自分自身なら `self`, 他は `unknown`) は `generation_origin` で見る. ML-Found の出どころの値から `self` を除いて動かすと, 上の「この雛形は正解の出どころ self がある ML-Found が必要です」の文で, 出力先を作る前に止まることも見る (表の生成も同じ) (学習の時刻を 50, 繰り返しを 5 にする config の差分だけを渡し, 雛形は書き換えない. CI の `train` のジョブで動かす)

### 表の生成の雛形 (「生成する」の役割で, 表)

「生成する」の役割で正解の種類が表 (`table`) の役割は, 条件の無い表の生成 (何も渡さずに, 今ある表に似た行を作る合成のデータ) の雛形を書き出す. 画像の生成と同じ拡散のモデル (DDPM の学び方) を, 列ごとにエンコードした行で学び, 作った表と本物の表の列ごとの分布の近さで評価し, ML-Inference のノイズだけの推論パッケージを作る. ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`). 画像の生成の雛形と同じところ (ノイズの予定, 学習と検証の loss, EMA, 繰り返しの回数の確認, モデルの定義の入力の名前の決め方と確認, 仮のモデルの目印, 推論パッケージを作らない場合, `task.yaml` の正解の出どころ) は同じ決まりで, 違うところを下に書く.

- **書き出せる条件**: 出力の形が表 (`table`), 最良を選ぶ指標が `loss` か `column_distance` (受け渡しの監視は `valid/loss` か `valid/column_distance` で, どちらも `min`), 入れたデータが表 (ML-EDA の読み込みの種類が表のもの `csv`, `json`, `parquet`, `excel`, `npy` で, 文の列 `text_column` を読まないもの. 入れていなくてもよい). 読み込みの名前は ML-EDA の読み込みの登録簿 (`LOADERS`) の `kind` が `table` のものをコピーして持ち (`data.TABLE_LOADERS`), 食い違いはテストで確かめる. 条件付きの生成 (列の値を決めて残りを作る) と, 列どうしの関係 (同時の分布) の評価は扱わない
- **データ**: ML-EDA の表のデータセット (バージョン 1. 目的変数の無いレシピ (`task: none`) で書き出す. 8 節の雛形) を `outputs/dataset` から読み, 分割ごとの表 (`frames` の学習に使う列 `features`) を使う. 入れた表は列の予測と同じく `data/` にコピーする. 種類が表でないデータセット, 目的変数のあるデータセット, 検証用の分割の無いデータセット, 欠損のある列 (分割のどれかに) は学習の前に止めて案内する (欠損は `impute` か `drop_missing` で無くす)
- **列のエンコード**: `train.py` が学習用の分割から決める (ML-EDA の `standardize` と `one_hot` を使わないのは, 作った行を表に戻す逆の向きが必要なため). 数の列 (真偽値を除く数の型) は学習用の平均と標準偏差 (母標準偏差. 0 なら 1) で標準化し, 整数の型の列は戻すときに丸める. 他の列は種類の列で, 学習用の値 (文字にして名前の順) のワンホットにする (学習用に無い値は全て 0). 値の種類が 100 (`MAX_CATEGORIES`) を超える種類の列は ID のような列とみなし, 出力先を作る前に `drop_columns` で削除するよう案内して止まる. 推論パッケージの予測の表の列と重なる名前の列 (`sample`, `seed`, `status`, `reason`, `decision`, `output`, `artifact`, `tokens`, `prediction`, `confidence` と, `p:` か `q:` で始まる名前, 「 (入力)」で終わる名前. ML-Inference の表の出力の推論パッケージが使えない名前をコピーする) も, 列のエンコードを決めるとき (学習の前. モデルの定義が無くても) に, `drop_columns` で削除するか列の名前を変えるよう案内して止まる. エンコード後の列数は, 数の列の数と種類の列の値の種類の数の和で, `train.log` の初めの行に書く. 学習の前に同じ幅を求める `table_encoding(problem, location)` は, 表の生成 (「生成する」の役割で, 正解の種類が表) の問題の設定なら, ML-EDA の表のデータセットの学習用の分割から `width` (エンコード後の列数), `numbers` (数の列の数), `categories` (種類の列の数), `columns` (`table_columns.json` と同じ形の列ごとのエンコード) を返す (表の生成でなければ `None`. ML-EDA が必須). 表のデータセットでない, 目的変数がある, 欠損のある列がある, 学習用の分割が無い場合と, 種類の値が上限を超える列や予測の表の列と重なる名前の列は, `train.py` が止まるのと同じ場合に `ValueError` (列のエンコードのエラーは同じ文. 説明が無ければ `FileNotFoundError`). 幅は学習用の分割だけで決まるので, 検証用の分割が無くても止まらない. 列のエンコードと欠損の列を集める関数と定数, 分割の表を選ぶ組は `train.py` にコピーして持ち (書き出したスクリプトがこのライブラリに依存しないように), コピーと同じ結果とエラーになることをテストで確かめる. エンコードは実験の `table_columns.json` (列の順の `name`, `type` (`number` か `category`), 数の列は `mean`, `std`, `integer`, 種類の列は `categories`) に書く. 作った行は, 数の列は値 × `std` + `mean`, 種類の列はその列の区間で最も大きい値の種類に戻す
- **分布の近さ**: 作った表と本物の表を列ごとに比べる. 数の列は KS 統計量 (2 つの累積分布の差の最大. 0 から 1) と Wasserstein 距離 (累積分布の差の面積を, 学習用の標準偏差で割った値. 列の単位に依らずに比べられるように), 種類の列は全変動距離 (値ごとの割合の差の絶対値の和の半分. 0 から 1. 値は文字にして比べ, 学習用に無い本物の値も, その値のまま種類として数える). 列の近さ (`distance`) は数の列が KS 統計量, 種類の列が全変動距離で, 最良を選ぶ指標の `column_distance` は全ての列の `distance` を同じ重みで平均した値 (小さいほど良い). scipy に頼らず numpy と pandas で数える. `Trainer` を継承した `on_epoch_end` の検証のたびに, 見本と同じ種 (`diffusion.sample_seed`) と回数 (`diffusion.sample_steps`) の DDIM で検証用と同じ行の数を評価のモデルで作り, `column_distance` を返して `valid/column_distance` として `history.csv` に残す (最良を選ぶ指標が `loss` でも数える. 小さな全結合なので軽い)
- **評価**: 学習した後の重みで, 検証用とテスト用 (あれば) の分割ごとに, 本物と同じ行の数を見本と同じ種と回数で作り, `evaluations/column_distance_valid.json` と `column_distance_test.json` に列ごとの行 (`column`, `type`, `distance`, `wasserstein` (種類の列は `None`), `train_distance`) と, 最後に全ての列の平均の行 (`column` が「(全ての列の平均)」) を書く. `train_distance` は学習用の本物の表とその分割の本物の表の `distance` で, 同じ分布でも行の数の違いから出る近さの目安 (モデルの値はこれより小さくなりにくい). 向きは `distance` と `wasserstein` が `lower` (`train_distance` は指標でないので書かない). 検証用の値は, 最良のモデルに戻した場合は最良のエポックの `valid/column_distance` と同じ. テスト用の分割が無ければ `train.log` に数えないことを 1 行で書く. 今のやり方とは比べない (今のやり方での指標の値の問いも出ない)
- **見本**: 学習した後の重みで, 推論パッケージと同じ種と回数で 100 行 (`SAMPLES`) を作って CSV にし, ML-Found の `save_sample` のファイルの見本 (`kind: file`) で `generated` に書く. 見比べるために検証用の本物の表の先頭 100 行も `valid_real` に書く. 書けなければ `train.log` に警告を出す
- **モデル**: 定義の入力は 2 つで, `dtype: int64` の入力を時刻, もう 1 つをノイズを加えた行 ((バッチ, 幅) の float32) とみなす. 出力は行と同じ形のノイズの予測. 仮のモデル (`PlaceholderModel`) は時刻の正弦波の埋め込みを足す 3 段の全結合 (幅 `model.width` は既定 64 で偶数. 目印 `TODO`). モデルの作成・選定の雛形は `diffusion_denoiser` (10 節. 入力と出力の幅をエンコード後の列数に合わせる)
- **推論**: 定義があれば, 学習の後に実験の中の `inference/` に, ML-Inference の表の出力のノイズだけの推論パッケージ (バージョン 7) を作る. 出力の形は `table` で, 列のエンコードは実験の `table_columns.json` を `output_options` の `columns` で渡して推論パッケージにコピーする (1 件の形は省き, ML-Inference がエンコード後の列数から決める. 列のエンコードは推論パッケージを作る前に書く). 手順と入力は画像の生成と同じ (`ddim`, `state` と `time`). 推論パッケージは行の数と種から, 件ごとの `sample`, `seed`, `status`, `reason` と, 列のエンコードの順の列の名前と値の表を返す (戻し方は上の「列のエンコード」と同じ式). 同じ種と行の数なら見本の表とほぼ同じ行 (整数と種類は 95 % 以上, 数は 1e-3 以内で一致)になる
- **task.yaml**: `role: generate`, `output: table`, 作るもの (`what`) と作り方 (`method`). 正解の種類は `target.kind: table` で, 出どころとデータセットは画像の生成と同じ
- **必要な機能**: `requires` は画像の生成の loss のときと同じ `eda`, `modelcontrol`, `inference` と, 受け渡しの `requires`
- **既定の大きさ**: config は `trainer.epochs` 100, `data.batch_size` 64, 学習率 0.001 (CPU で数分に収まる大きさ. 数千行の表で 1 分より短い)
- 合成の表 (数の列 2 つ, 整数の列 1 つ, 種類の列 2 つの 120 行の CSV) を入れて書き出し, 案内どおりにデータセットを書き出して, 書き出せることと README と config をテストで確かめる. PyTorch と ML-Found が入っていれば仮のモデルで 2 エポック学び, `valid/column_distance` で最良を選ぶこと, 検証用とテスト用の評価の表, 見本の CSV, 列のエンコードを見る. ML-ModelControl と ML-Inference も入っていれば, 同梱の例 `diffusion_denoiser` の幅を合わせた定義を置いて学び, `task.yaml` の正解の種類と出どころとデータセットが画像の生成と同じ形で入ることと, ノイズだけの推論パッケージ (バージョン 7) が列のエンコードをコピーし, 推論パッケージの返す表が同じ種の見本の表とほぼ同じ行 (整数と種類は 95 % 以上, 数は 1e-3 以内で一致)になることを見る. 予測の表の列と重なる名前の列で止まることは, 列のエンコードの関数で見る (学習の時刻を 50, 繰り返しを 5 にする config の差分だけを渡し, 雛形は書き換えない. CI の `train` のジョブで動かす)

### ランキングの雛形 (ランキング)

ランキングで学習する役割は, 利用者とアイテムの反応の表で 2 タワーモデル (利用者とアイテムを別の塔で埋め込みにし, 内積を点数にする) を学び, 利用者ごとに上位 K のアイテムを並べて Recall@K と NDCG で確かめる雛形を書き出す. ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`). 定義を置けば, 学習の後に ML-Inference のランキングの推論パッケージ (バージョン 8) も実験の中に作る.

- **書き出せる条件**: 出力の形が順位 (`ranking`), 入れたデータが表 (表の生成と同じ `data.TABLE_LOADERS` の読み込みで, 文の列 `text_column` を読まないもの. 入れていなくてもよい). 最良を選ぶ指標は役割の候補 (`recall_at_k`, `ndcg`, `loss`) のどれでもよい (受け渡しの監視は `valid/recall_at_k` と `max`, `valid/ndcg` と `max`, `valid/loss` と `min`)
- **反応の表** (雛形が読む形): 1 行が 1 つの反応の表で, 問いで答えた利用者, アイテム, 時刻の列と, 答えていれば反応の強さの列を読む (他の列は読まない). 時刻は数か日時 (日時として読めない値は欠損). 利用者, アイテムか時刻の欠損のある行と, 反応の強さが 0 以下か数でない行は除き, 除いた行の数を `train.log` に書く. 同じ利用者とアイテムの行が何行あってもよい. 場所は config の `data.dataset` (プロジェクトのディレクトリから) で, データを入れていれば `data/` のコピー, 入れていなければ `outputs/interactions.csv`. 読み方は問題の設定の手元のデータの読み方 (`data.loader` と `data.options`) を学習のスクリプトにコピーし, ML-EDA の `load_data` で読む. `record_project` はこの場所を `project.dataset` に記録する. 表示だけのフラグの列 (config の `rank.shown`) があれば, 同じ読み方で ML-EDA の `load_reactions` (`shown` と `presentation` に config の `rank.shown` と `rank.presentation`) で読み, フラグが偽の行を反応, `Reactions.shown` を表示だけの記録にする (除く行の決まりとエラーメッセージは ML-EDA のまま. 気付きの文を `train.log` に書く). 1 回の提示は, 提示の列があれば利用者と提示の組, 無ければ利用者と時刻の組
- **分割**: 反応を時刻の順に並べ, 行の数の割合 (config の `data.valid` と `data.test`. 既定はどちらも 0.1) から切る時刻を決めて, 古い反応を学習用, 新しい反応を検証用とテスト用にする. 同じ時刻の反応は同じ分割に入れる. 表示だけの記録は, 同じ提示 (key) の選んだ行のある行をその提示の選んだ行の最初の分割に入れ (提示の時刻と選んだ時刻が境目をまたいでも, 同じ提示の負の例と評価に使えるように), 選んだ行の無い提示の行は反応で決めた同じ時刻で自分の時刻の側に入れる. 自分の時刻と違う分割に入れた行の数を `train.log` に書く. テスト用の割合は 0 でもよい. 割合のエラー (検証用が 0 以下, 和が 1 以上など) と, 学習用か検証用が空になる場合は, 出力先を作る前に止める
- **番号と正解**: 利用者とアイテムの番号は学習用の反応に初めて出た順で, 学習用にいない利用者とアイテムの反応は数えない (数えない行の数を `train.log` に書く). 検証用の正解は, 利用者が検証用で反応し, 学習用では反応していないアイテム. テスト用は学習用と検証用で反応していないアイテム. 前の分割で反応したアイテムは並べない. 正解の無い利用者は数えない. 検証用に正解のある利用者がいなければ, 出力先を作る前に止める
- **モデル**: config の `model.spec` は `models/model.yaml`. 定義の入力は利用者の番号のワンホット `user` ((件数, 利用者の数) の float32) とアイテムの番号のワンホット `item` ((件数, アイテムの数)) の 2 つで, 出力に全ての組の点数の表 `score` ((利用者の件数, アイテムの件数)) がある (出力が `score` だけでもよい. 同梱の例は埋め込みの出力も持つ). 入力の名前, `score` の出力, 入力の形の最後の次元の大きさが利用者とアイテムの数と合うかを, ML-ModelControl の `validate` の後に確かめ, エラーなら出力先を作る前に止める. モデルの作成・選定の雛形は `two_tower_retrieval` (10 節. 入力の大きさと 1 段目の全結合の `in_features` を利用者とアイテムの数に合わせる. 数は `train.log` の初めの行に出る. 学習の前には下の `rank_encoding` で求める). 定義が無ければ仮のモデル (`PlaceholderModel`. 塔ごとに全結合 2 段で, L2 正規化した埋め込みの内積の 20 倍を点数にする. 幅 `model.width` は既定 32. 目印 `TODO`) で学習し, `model.placeholder: true` を書く (ファイルの組の雛形と同じ). 定義があれば列の予測と同じく ML-Found がコピーした定義から組み立てる. ワンホットの入力は (1 回に渡す件数, 利用者かアイテムの数) の大きさ
- **利用者とアイテムの数**: 学習の前に同じ数を求める `rank_encoding(problem, location, valid=0.1, test=0.1)` は, ランキングで学習する問題の設定なら, 反応の表のファイル (`location`. config の `data.dataset` の場所で, `record_project` の `project.dataset`) を問題の設定の手元のデータの読み方で読み, 上の反応の表の決まり, 分割 (`valid` と `test` は config の `data.valid` と `data.test`. 既定は雛形の config と同じ値) と番号の決まりで, `users` (学習用の利用者の数), `items` (学習用のアイテムの数), `rows` (分割の名前から反応の行の数), `notes` (除いた行の通知) を返す (ランキングで学習しなければ `None`. ML-EDA が必要. 表示だけのフラグの列があれば, `train.py` と同じく ML-EDA の `load_reactions` で読んだ選んだ反応で数える). 列が無い, 時刻を読めない, 割合のエラー, 学習用か検証用が空になる場合は, `train.py` が止まるのと同じ文で `ValueError` (反応の表が無ければ `FileNotFoundError`). 数は学習用の分割だけで決まるので, 検証用に正解のある利用者がいなくても止まらない. 反応の表をそろえて分け, 番号を決める関数は `train.py` にコピーして持ち (書き出したスクリプトがこのライブラリに依存しないように), コピーと同じ結果とエラーになることと, 求めた数と行の数が学習の `train.log` の初めの行と同じことをテストで確かめる
- **学習**: 学習用の反応の組をバッチにし, 点数の表の対角を正解とする交差エントロピー (バッチの中の他のアイテムが負例) を loss (`loss`) にする. 表示だけの記録があれば, 反応の行ごとに同じ提示の表示だけのアイテムを 1 つ (学習用にいるアイテムから, config の `experiment.seed` の乱数で 1 度だけ選ぶ. 無ければ無し) 負の例にし, バッチのアイテムの後ろに点数の表の列として足す (正解は対角のまま. 足したアイテムは他の利用者にも負の例になり, 行の正解と同じアイテムの列はその行では点数を -inf にして負の例にしない). 検証は検証用の反応の組で同じ loss を数え (並べ替えない), `Trainer` を継承した `on_epoch_end` の検証のたびに, 評価のモデル (`eval_model()`) で正解のある利用者の上位 K 件 (config の `rank.k`) を選び, `recall_at_k` と `ndcg` を返して `valid/recall_at_k`, `valid/ndcg` として `history.csv` に残す (最良を選ぶ指標が `loss` でも数える)
- **上位 K 件の選び方**: 定義の出力に `user_embedding` と `item_embedding` があれば (2 タワー), アイテムの埋め込みをアイテムのまとまり (`data.batch_size` 件) ごとに 1 度だけ作り, 利用者の埋め込みとの内積を点数にする (2 タワーの点数と同じ順). 無ければアイテムをまとまりに分けて `score` をつなぐ. 利用者のまとまり (`data.batch_size` 人) ごとに, 前の分割で反応したアイテムを除いてから上位 K 件を選び, アイテムの番号だけを残す (利用者と全てのアイテムの点数の表は持たない)
- **指標**: Recall@K は, 上位 K 件に入った正解の数を正解の全数で割った値 (分母は min(K, 正解の数) ではないので, 正解が K より多い利用者は 1 に届かない). NDCG は, 上位 K 件の正解の位置 r (1 から) ごとの 1 / log2(r + 1) の和を, 正解を上から min(K, 正解の数) 件並べたときの和で割った値 (NDCG@K). どちらも 0 から 1 で, 正解のある利用者で平均する (ML-Found の `recall_at_k` と `ndcg_at_k` で数える. 数える利用者がいなければ 0)
- **評価**: 学習した後の重み (最良のモデルに戻した場合は最良のエポック) で, 検証用とテスト用 (あれば) の分割ごとに, 数えた利用者の数 (`users`), `k`, `recall_at_k`, `ndcg` と, 学習用の反応の多い順 (人気順. 同じ数なら番号の小さいアイテムが先. 全ての利用者で 1 つの並びを前から見て, 利用者ごとに前の分割のアイテムを飛ばす) に並べた値 (`_baseline`) と差 (`_diff`. モデル − 人気順) の 1 行を `evaluations/ranking_valid.json` と `ranking_test.json` に書く (比べる相手の名前は「人気順 (学習用の反応の多い順)」. 向きは `recall_at_k` と `ndcg` が `higher`). 表示だけの記録があれば, 同じ行に 1 回の提示の中の順位 `presentation_auc` (選んだアイテムと表示だけのアイテムの両方が学習用にいる提示ごとに, 選んだアイテムの点数が表示だけのアイテムの点数より大きい組の割合 (同じ点数は半分) を求め, 提示で平均した値. 0 から 1 で, 0.5 は無作為と同じ), 数えた提示の数 `presentations` と, 人気順 (学習用の反応の数を点数にする) の `_baseline` と差 `_diff` を足す (向きは `higher`). 前の分割で反応したアイテムも除かずに比べる. フラグの列が無ければ足さない. フラグの列があっても数えられる提示が無い分割は足さず, そのことを `train.log` に 1 行で書く. 検証用の値は, 最良のモデルに戻した場合は最良のエポックの `valid/recall_at_k`, `valid/ndcg` と同じ. 正解のある利用者がいない分割は数えず, `train.log` に 1 行で書く. 今のやり方での指標の値の問いは出ない (人気順と並べる)
- **番号の表**: 実験の `rank_index.json` に, 利用者とアイテムの番号の順の元の値 (`users`, `items`. JSON にできない値は文字) を書く. 重みの番号の行は番号の表の順なので, 学習した重みを後で使うときに元の値に戻すため
- **推論**: 実験には学習した重み (`final_model.pt`), コピーした定義 (`model_spec.yaml`. 定義があれば), 番号の表, 問題の設定のコピーが残る. 定義があれば, 評価の後に実験の中の `inference/` に, ML-Inference の `make_rank_bundle` でランキングの推論パッケージ (バージョン 8) を作る. 渡すのは実験のディレクトリ, 組み立てに使った定義 (ML-Found のコピーか, コピーできなければプロジェクトの定義), `k` (config の `rank.k`), `columns` (config の `rank.user`, `rank.item`, `rank.reaction`. 推論パッケージが前に反応したアイテムの表と正解の反応の表を読む列), 推論パッケージの名前 (実験の名前). 推論パッケージは全てのアイテムの埋め込みを索引にし, 点数が埋め込みの内積の定数倍であることを確かめるので, 定義の出力に `user_embedding` と `item_embedding` が無ければ作らず, そのことを `train.log` に 1 行で書く. 定義か設定が推論パッケージの約束に合わない (点数が内積の定数倍でない, `rank.k` や列の名前のエラーなど) ときは, 推論パッケージを作らず, 原因の文 (定義か設定がランキングの推論パッケージの約束に合わない) に ML-Inference のエラーメッセージをそのまま続けて `train.log` に警告で書き, 学習の結果は残す. 仮のモデルは定義が無いので推論パッケージを作らない (ファイルの組の雛形と同じ). 推論パッケージの推論の上位 K 件の選び方 (同じ点数は番号の小さいアイテムが先), 前に反応したアイテムの除き方と Recall@K と NDCG の数え方は, 上の雛形の決まりと同じ
- **task.yaml**: `role: rank`, `output: ranking`, 並べるもの (`what`) と作り方 (`method`). `train.log` の初めの行は「並べるもの: <何を出すか>」と, 利用者とアイテムの数, 分割ごとの反応の行の数, K
- **必要な機能**: `requires` は `eda` (反応の表を読む), `modelcontrol` と `inference` (定義を置くと使う. ファイルの組と同じく, 仮のモデルで学習するうちも書くので先に入れておく) と, 受け渡しの `requires`. README の入れるものにも 4 つを書く
- **既定の大きさ**: config は `trainer.epochs` 20, `data.batch_size` 256, 学習率 0.01 (CPU で数分に収まる大きさ. 数千行の反応で数秒)
- **受け渡し**: 分割は `time`, 時刻の列は反応の時刻の列, 反応の表の列と件数は `rank` (10 節). 推論の意思決定とガードレール指標は `None`
- 反応の表を入れない書き出しで, ファイル, config, README とスクリプトが Python として読め 79 文字以内であることと, 反応の表が無ければ保存場所を案内して止まることを確かめる. 合成の反応の表 (60 人, 40 品の 3000 行. 利用者のまとまりごとに好むアイテムがあり, 反応の強さ 0 の行を含む) を入れて書き出し, PyTorch と ML-Found が入っていれば仮のモデルで 3 エポック学び, `valid/ndcg` で最良を選ぶこと, 検証用とテスト用の評価の表, 番号の表, `task.yaml` を見る. ML-ModelControl と ML-Inference も入っていれば, 大きさの合わない同梱の例 `two_tower_retrieval` で出力先を作る前に止まり, 大きさを合わせた定義で学ぶことと, ランキングの推論パッケージ (バージョン 8) ができ, 推論パッケージの推論が利用者ごとに上位 K 件を返し, 推論パッケージの Recall@K と NDCG がテスト用の評価の表と同じになることを見る (config の差分だけを渡し, 雛形は書き換えない. CI の `train` のジョブで動かす). 時刻の順の分割, 正解の作り方 (テスト用は学習用と検証用の両方のアイテムを除く), 上位 K 件の選び方 (2 タワーと, 点数の表だけを返す定義), Recall@K と NDCG の数え方 (正解が K より多い場合も), 人気順の同じ数の並び, 推論パッケージを作らない場合 (仮のモデル, 埋め込みの出力の無い定義, 点数に sigmoid を通した定義) は, 書き出した `train.py` の関数で見る. 表示だけの記録は, 合成の表 (800 回の提示. 提示ごとに好むまとまりのアイテムを 1 件選び, 他のまとまりの 4 件を表示だけにする) で, 問いと受け渡し, config の列, 仮のモデルでの学習 (表示だけの記録と負の例の数が `train.log` に出て, 学習用の負の例が 1 件以上あること, 検証用とテスト用の `presentation_auc` が人気順より大きいこと, 説明と向き), `rank_encoding` の数が `train.log` と同じで選んだ反応だけを数えること, 提示の列が無いとき (利用者と時刻の組) の読み方と最後までの学習, 表示だけの記録を提示の選んだ行の分割に合わせる分け方 (境目をまたぐ提示と, 選んだ行の無い提示) を見る. フラグの列が無いときの評価の表に `presentation_auc` が無いことも見る

### クラスタリングの雛形 (クラスタリング)

クラスタリングで学習する役割は, 1 行が 1 つの対象の表で, 行の特徴から埋め込みを作るエンコーダーを対照学習で学び, 埋め込みを k-means でグループに分けて, グループの安定性とグループの要約を残す雛形を書き出す. ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`). 定義を置けば, 学習の後に ML-Inference のグループ分けの推論パッケージ (バージョン 9) も実験の中に作る.

- **書き出せる条件**: 出力の形がグループ (`cluster`), 入れたデータが表 (ランキングと同じ `data.TABLE_LOADERS` の読み込みで, 文の列 `text_column` を読まないもの. 入れていなくてもよい). 最良を選ぶ指標は役割の候補 (`silhouette`, `loss`) のどれでもよい (受け渡しの監視は `valid/silhouette` と `max`, `valid/loss` と `min`)
- **表** (雛形が読む形): 1 行が 1 つの対象の表で, 問いで答えたグループを作る列と, 答えていれば行を見分ける列を読む (他の列は読まない). グループを作る列の名前が `GROUP_TAKEN` にあるか, 行を見分ける列の名前が `GROUP_ASSIGNED` にあれば, 出力先を作る前に止める (問題の設定の確認で止まるが, config を手で直した場合のため). 場所は config の `data.dataset` (プロジェクトのディレクトリから) で, データを入れていれば `data/` のコピー, 入れていなければ `outputs/rows.csv`. 読み方は問題の設定の手元のデータの読み方を学習のスクリプトにコピーし, ML-EDA の `load_data` で読む. `record_project` はこの場所を `project.dataset` に記録する
- **分割とエンコード**: 行を乱数の種 (`experiment.seed`) で無作為に並べ替え, config の `data.valid` (既定 0.2) の割合を検証用, 残りを学習用にする. 検証用が 2 行より少ないか学習用がグループの数より少なければ, 出力先を作る前に止める. 列のエンコード: 数の列 (真偽値を除く) は学習用の行の平均と標準偏差で標準化し (散らばりが無ければ 1 で割る), 欠損値は 0. 他の列は全ての行 (学習用と検証用) に出た値ごとに, 初めて出た順の 0 と 1 の列 (欠損値も 1 つの値. 推論で一覧に無い値は全て 0). 種類の値の一覧は全ての行で決める (値の一覧は正解の情報を含まないので漏れにならず, エンコード後の列数が分割に依らず, ML-EDA のグループの要約 (`describe_groups`) の `width` と同じになる. モデルの作成・選定の段階はこの幅で入力の大きさを組むので, 検証用の行にだけ出る値があっても定義の幅と合う). 標準化の平均と標準偏差は幅を変えないので学習用の行で決める. `train.log` の初めの行は「まとめるもの: <何を出すか>」と, 分割ごとの行の数, 数と種類の列の数, エンコード後の列数, グループの数
- **モデル**: config の `model.spec` は `models/model.yaml`. 定義の入力は行の特徴 `x` ((件数, エンコード後の列数) の float32) の 1 つで, 出力に埋め込み `embedding` と全ての組の類似度の表 `similarity` ((件数, 件数)) がある. 入力の名前, 2 つの出力, 入力の形の最後の次元の大きさがエンコード後の列数と合うかを, ML-ModelControl の `validate` の後に確かめ, エラーなら出力先を作る前に止める. モデルの作成・選定の雛形は `contrastive_encoder` (10 節. 入力の大きさと 1 段目の全結合の `in_features` を幅に合わせる. 幅は `train.log` の初めの行に出る). 定義が無ければ仮のモデル (`PlaceholderModel`. 全結合 2 段で, L2 正規化した埋め込みと, 内積の 10 倍の類似度の表. 幅 `model.width` は既定 16. 目印 `TODO`) で学習する. 書き出し先に定義 (`models/model.yaml`) が無ければ `model.placeholder: true` を書き, あれば書かない. 定義があれば ML-Found がコピーした定義から組み立てる
- **学習**: 学習用の行のバッチごとに, グループを作る列の一部 (config の `group.corruption`. 既定 0.3) を学習用の無作為な行の同じ列の値に置き換えた 2 通りの崩し方を並べて入れ, 自分自身との類似度を隠した類似度の表で, 同じ行のもう一方を正解とする交差エントロピー (バッチの中の他の行が負例) を loss (`loss`) にする. 置き換えは元の列ごとに決め, 種類の列は値ごとの 0 と 1 の列の組をまとめて 1 つの行から借りる (値ごとの列を別々に置き換えると, 1 が 2 つか 0 つの, どの行にも無い組ができ, 種類の列だけが崩し方を越えて残る手がかりになって, グループが種類の列の値と同じになるため). 学習のスクリプトは, エンコードした行の特徴ごとの元の列の番号 (`feature_columns`) をエンコードと同じ並びで持ち, 特徴の数と合わなければ出力先を作る前に止める (`encode_rows` に特徴を足したときに, 足した特徴の元の列を書き足すため). 学習用の最後のバッチが 1 行だけになるときは, 負例が無いので削除する. 検証は検証用の行で同じ loss を数える (崩し方の乱数はエポックごとに同じ種). `Trainer` を継承した `on_epoch_end` の検証のたびに, 評価のモデルで学習用の行の埋め込みを k-means でグループに分け, 検証用の行を最も近いグループの中心に割り当てたシルエット係数を `silhouette` として返し, `valid/silhouette` として `history.csv` に残す (最良を選ぶ指標が `loss` でも数える)
- **k-means**: 中心を k-means++ で置き, Lloyd 法 (config の `group.iterations`. 既定 100 回まで. 中心が動かなくなれば止める) で求めることを, 置き方を変えて config の `group.inits` 回 (既定 5) 繰り返し, グループの中心までの二乗距離の和が最も小さいものを使う. 点の無いグループの中心は動かさない. k-means, シルエット係数, 調整ランド指数, グループごとの安定性, グループの安定性の作り直し, 比べる相手と並べる行, グループの設定の確認の関数を書き出す
- **指標**: シルエット係数は, 点ごとの (b − a) / max(a, b) (a は自分のグループの他の点までの距離の平均, b は最も近い他のグループの点までの距離の平均. 1 点だけのグループの点は 0) の平均で, グループが 1 つなら 0. 点が config の `group.sample` (既定 2000) より多ければ無作為に選んで数える. 調整ランド指数は, 2 つの割り当てで同じグループに入る組の数を, 偶然の期待で補正した値 (1 は同じグループ, 0 は偶然と同じ. 番号の付け方に依らない). グループごとの安定性は, 作り直したグループのうち最も重なるグループとの Jaccard 係数 (共通の行の数を合わせた行の数で割った値)
- **グループと安定性**: 学習した後の重み (最良のモデルに戻した場合は最良のエポック) で全ての行を埋め込み, 学習用の行の埋め込みで k-means のグループの中心を決めて, 全ての行を割り当てる. グループの安定性は, config の `group.stability` で, 種を変える (`seed`. 学習用の全ての行で) か標本を変える (`sample`. 学習用の行の `group.fraction` (既定 0.8) の割合を引き直す) 作り直しを `group.repeats` 回 (既定 5. 作り直しごとに種を変える) して, 全ての行の割り当ての調整ランド指数とグループごとの Jaccard 係数を数える. 作り直すのは k-means だけで, 埋め込みは学習した重みのまま (エンコーダーの学習の揺れは含まない)
- **評価**: `evaluations/group_stability.json` (分割は `all`) に, `k`, `method`, `repeats` と, 調整ランド指数の平均 `ari`, 最も低い値 `ari_min`, 全ての行のシルエット係数 `silhouette` と, エンコードした列の特徴をそのまま同じ k-means で分けた値 (`_baseline`. 比べる相手の名前は「列の特徴をそのまま k-means で分けたグループ」) と差 (`_diff`. モデル − そのまま) の 1 行を書く (向きは全て `higher`. シルエット係数は, それぞれのグループを作った空間で数える). `evaluations/group_summary.json` (分割は `all`) に, グループの番号の順に, `group`, 行の数 `rows`, 割合 `share`, グループごとの安定性 `stability` (Jaccard 係数の平均. 行の無いグループは `null`) と, グループを作った列ごとの要約 (数の列は平均, 他の列は最も多い値と割合の文 (例: `east (100 %)`). 行の無いグループは `null`) の行と, 最後に全ての行の行 (`group` は「全体」, `stability` は `null`) を書く (向きは `stability` が `higher`). 行のキー, 順と値 (割合の文の百分率は整数に丸める. 種類の列の欠損値は `(欠損)` という 1 つの値) は ML-EDA のグループの要約の行 (`describe_groups` の `groups`) と同じ. どちらも雛形が `evaluations/` に書き, 学習・評価の段階 (ML-Dashboard) が他の評価の表と同じく結果として読む. グループの要約は人がグループを解釈するためのもので, 今のやり方での指標の値の問いは出ない (列の特徴をそのまま分けたグループと並べる)
- **割り当てと中心**: 実験の `group_assignments.csv` に, 行ごとの行を見分ける列 (答えていなければ `row` の列に行の番号), グループの番号 `group`, 分割 `split` (`train` か `valid`) を書く. `group_centers.json` に, グループの数 `k`, 列のエンコード `encoding` (`numeric` に数の列ごとの `mean` と `std`, `categories` に他の列ごとの値の並び) と, 埋め込みの空間のグループの中心 `centers` を書く. 新しい行は, このエンコードをかけ, 学習した重みで埋め込み, 最も近いグループの中心に割り当てればグループが求まる
- **推論**: 実験には学習した重み (`final_model.pt`), コピーした定義 (`model_spec.yaml`. 定義があれば), グループの割り当て, 列のエンコードとグループの中心, 評価の表, 問題の設定のコピーが残る. 定義があれば, 評価の表と割り当てを書いた後に実験の中の `inference/` に, ML-Inference の `make_group_bundle` でグループ分けの推論パッケージ (バージョン 9 か, グループの中心から遠い行の閾値があるバージョン 16) を作る. 渡すのは実験のディレクトリ, 推論パッケージの名前 (実験の名前), 学習に使った表 (config の `data.dataset`) とその読み方 (問題の設定の手元のデータの読み方. `loader` と `options`). 推論パッケージは表を割り当て直して実験の割り当てとの一致を確認 (`group.check`), 合わなければ注意を返す. 推論パッケージは実験にコピーした定義を読むので, ML-Found が定義をコピーできなかった場合 (`model_spec_path` が `None`) は作らず, そのことを `train.log` に 1 行で書く. 定義か成果物が推論パッケージの約束に合わない (`embedding` の出力が無い, 成果物が足りないなど) ときは, 推論パッケージを作らず, 原因の文 (定義か成果物がグループ分けの推論パッケージの約束に合わない) に ML-Inference のエラーメッセージをそのまま続けて `train.log` に警告で書き, 学習の結果は残す. 作ればグループの数, 行の数, 割り当て直しの一致とバージョンを `train.log` に書き, 推論パッケージの注意も警告で書く. 仮のモデルは定義が無いので推論パッケージを作らない (ランキングの雛形と同じ). README には, 推論パッケージを推論の段階で登録すること, 新しい行の表を推論すると最も近いグループの番号と距離が返り, グループの要約も返ることを書く
- **task.yaml**: `role: group`, `output: cluster`, まとめるもの (`what`), 作り方 (`method`), 正解の出どころ `target.origin.type: none` (正解が無い)
    - クラスタリングは正解を使わないので `none` を書く. 書かないと既定の `unknown` になり, 学習・評価の段階の画面に「分からない」と出る. 「無い」と答えたユーザーには, 答えが反映されていないように見える
    - `none` を知らない古い ML-Found (`ORIGIN_TYPES` に無い) では出どころを書かない (学習は止まらない. 違うのは画面の表示だけ)
- **必要な機能**: `requires` は `eda` (表を読む), `modelcontrol` と `inference` (定義を置くと使う. ファイルの組と同じく, 仮のモデルで学習するうちも書くので先に入れておく) と, 受け渡しの `requires`. README の入れるものにも 4 つを書く
- **既定の大きさ**: config は `trainer.epochs` 30, `data.batch_size` 128, 学習率 0.001 (CPU で数分に収まる大きさ. 数千行の表で数秒)
- **受け渡し**: 分割は `random`, グループを作る列, グループの数と安定性の数え方は `group` (10 節). 推論の意思決定とガードレール指標は `None` (ガードレール指標は問わない)
- 表を入れない書き出しで, ファイル, config, README とスクリプトが Python として読め 79 文字以内であることと, 表が無ければ保存場所を案内して止まることを確かめる. 合成の顧客の表 (使う額, 来た回数, 地域のはっきり違う 3 つのグループの 240 行. 欠損値を含む) を入れて書き出し, PyTorch, ML-EDA と ML-Found が入っていれば仮のモデルで 3 エポック学び, `valid/silhouette` で最良を選ぶこと, グループの安定性とグループの要約の評価の表, グループの割り当て, 列のエンコードとグループの中心, `task.yaml` と, 標本を変えて数える場合と, 最後のバッチが 1 行になる大きさ (削除して学ぶ) を見る. グループの要約の行が, ML-EDA の `describe_groups` にグループの割り当てを `labels` で渡したグループの要約の行と (`stability` の他は) 同じことも見る. ML-ModelControl も入っていれば, 大きさの合わない同梱の例 `contrastive_encoder` で出力先を作る前に止まり, 大きさを合わせた定義で学ぶことと, 定義を置いて書き出し直すと `model.placeholder` を書かないことを見る. ML-Inference も入っていれば, グループ分けの推論パッケージ (バージョン 9 か 16) ができ, 学習の表の割り当て直しが実験の割り当てと全て同じで, 推論パッケージの推論のグループが割り当ての表と同じになることを見る (config の差分だけを渡し, 雛形は書き換えない. CI の `train` のジョブで動かす). 調整ランド指数, k-means, シルエット係数, Jaccard 係数, 列のエンコードと行の分け方は, 書き出した `train.py` の関数で見る

### 異常の検知の雛形 (「予測する」の役割で, 異常)

異常の検知は, ML-EDA の異常の検知の表 (バージョン 1 の `task: anomaly`. 2 節) を読み, 学習用の正常の行から異常スコアの決め方 (オートエンコーダーか距離に基づく異常スコア) を作って, 全ての分割の行の異常スコア, 異常スコアの評価, 推論の段階が読む成果物を実験に残す雛形を書き出す. ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`).

- **書き出せる条件**: 出力の形が値 (`value`. 行ごとの異常スコア), 入れたデータが表 (ランキングと同じ `data.TABLE_LOADERS` の読み込みで, 文の列 `text_column` を読まないもの. 入れていなくてもよい). 最良を選ぶ指標は役割の候補のどれでもよい (距離に基づく異常スコアは問わない)
- **データ**: config の `data.dataset` は `outputs/dataset` (データの分析の段階が書き出す. `record_project` が記録する). 入れた表は列の予測と同じく `data/` にコピーし, その場所を config の `data.source` に書き (入れていなければ null. 推論パッケージづくりが異常スコアを比べる元の表), README でデータの分析の段階の「この問題から始める」か ML-EDA の `export_dataset` で `recipe_from` の雛形を書き出す案内をする. 学習のスクリプトは `load_dataset` で読み, タスクが `anomaly` でないか説明に `anomaly` が無ければ止め, 学習に使う列 (`features`) を `arrays` で float32 の配列にする (数でない列か欠損値があれば, `one_hot` と `impute` か `drop_missing` を足して書き出し直すよう案内して止まる). 行の id は説明の `anomaly.id` の列, 正解は `arrays` の正解 (無い分割と正解の無い表は全て 0 で, 評価では正解の無い分割として扱う). 学習用の行が 2 行より少ないか, 検証用の正常の行 (正解が 0 の行) が無ければ止まる (どちらの決め方も, 検証の loss を検証用の正常の行で数えるため). `train.log` の初めの行は「問題: <問題の名前>. 異常スコア: <何を出すか>」と, 異常スコアの決め方, 分割ごとの行の数と異常の行の数, 学習に使う列の数, K
- **オートエンコーダー** (`autoencoder`): config の `model.spec` は `models/model.yaml`. 定義の入力は行の特徴 `x` ((件数, 学習に使う列の数) の float32) の 1 つで, 出力に入力と同じ形の再構成 `recon` がある (ML-ModelControl の同梱の例 `tabular_autoencoder` の入力と出力の幅を列の数に合わせて使える. 列の数は `train.log` の初めの行に出る). 入力の名前, 出力, 入力の形の最後の次元の大きさを `validate` の後に確かめ, エラーなら出力先を作る前に止める. 定義が無ければ仮のモデル (`PlaceholderModel`. 全結合で縮めた幅 `model.width` (既定 8) を通して戻す. 目印 `TODO`) で学習し, 書き出し先に定義が無ければ `model.placeholder: true` を書く (まとめると同じ). 学習は学習用の行 (正常の行だけ) の再構成と入力の二乗誤差を loss (`loss`) にし, 検証の loss は検証用の正常の行 (正解が 0 の行) だけで数える. 検証のたびに `Trainer` を継承した `on_epoch_end` で, 検証用に異常の行があれば, 検証用の全ての行の異常スコアから Precision@K `precision_at_k` と PR-AUC `average_precision` (ML-Found の関数) を返す (`valid/<名前>` として `history.csv` に残る). 最良を選ぶ指標がこの 2 つのどちらかで検証用に異常の行が無ければ, 出力先を作る前に止めて, loss を選ぶか異常の行を検証用に入れるよう案内する. 異常スコアは学習した後の重み (最良のモデルに戻した場合は最良のエポック) で数える
- **距離に基づく異常スコア** (`distance`): 学習用の行の平均 (中心 `center`) と共分散に, 対角へ config の `anomaly.ridge` (既定 0.001) を足した行列の逆行列 (精度行列 `precision`) を数え (`ridge` は, レシピの `standardize` で標準化した列での値. 散らばりの無い列と, 列の数が行の数より多い表でも逆行列を作るため), 行の異常スコアを (x − 中心)ᵀ 精度行列 (x − 中心) / 列の数 にする. 中心と精度行列を float64 のバッファに持ち, 学習するパラメータの無いモデル (`DistanceModel`. 順伝播は行ごと, 列ごとの距離の分. 下の「列ごとの分」) を作り, ML-Found の `Trainer` の `fit` に渡す (パラメータの無いモデルの扱い. Optimizer を作らず, 学習のフェーズを回さずに検証だけを数える). 検証の loss `valid/loss` は検証用の正常の行の異常スコアの平均で, 検証用に異常の行があれば, オートエンコーダーと同じ `on_epoch_end` で Precision@K と PR-AUC も `valid/<名前>` として残す. 実験には他の実験と同じく `run.json`, `history.csv` (`train/` と `lr` の列は無い), `best.pt`, `last.pt`, `final_model.pt` (中心と精度行列のバッファ) が残る. config は `trainer.epochs` 1 (毎エポック同じ検証になるため), `trainer.monitor` `valid/loss`, `trainer.mode` `min` (最良を選ぶ指標は問わないので固定) と, float64 のバッファを置ける `experiment.device: cpu` を書き, 最適化の項目は書かない. 異常スコア, 評価と成果物は, `fit_distance` で数えた中心と精度行列 (バッファと同じ値) から数え, 評価した重みは「学習用の正常の行の中心と精度行列」で, 評価のエポックは書かない
- **評価**: 学習用の他の分割 (`valid`, `test`, `unlabeled` のうちデータセットにあるもの) ごとに書く (分割は分割の名前). 説明の `anomaly.rows` で異常の行が 1 件以上の分割は, `evaluations/anomaly_<分割>.json` に 1 行 (`rows` 行の数, `anomalies` 異常の行の数, `k`, `precision_at_k`, `average_precision`, `precision_at_k_baseline` 無作為に K 件を選ぶ場合の Precision@K (分割の中の異常の割合. 無作為に選ぶ場合の期待値), `precision_at_k_diff` その差 (`precision_at_k` − `precision_at_k_baseline`). 向きは 2 つの指標が `higher` で, `precision_at_k` の向きは差の表の 2 列にも広げる. 比べる相手の名前 `baseline` は「無作為に K 件を選ぶ場合」. 学習・評価の段階は, この差の表で判定する (10 節の「比べる相手との差の表で判定する」)). 異常の行が無い分割 (正解の無い表と `unlabeled` を含む) は, 異常スコアの分布の曲線 `evaluations/anomaly_scores_<分割>.json` (`kind="curve"`, 横軸 `quantile` (0 から 1 の 0.05 刻み) と異常スコアの分位点 `score`) と, 上位の行の要約 `evaluations/anomaly_top_<分割>.json` (異常スコアの高い順の K 行. `rank`, 行の id の列, `score`, 最も外れた列 `column` と, 異常スコアのうちその列の分の割合 `column_share`. 列ごとの分は, オートエンコーダーは列ごとの二乗誤差, 距離は白色化した差の各列の二乗. 下の「列ごとの分」) を書く. 評価の説明に, 異常スコアの決め方, K と回せる件数の上限, 評価した重みを書く. 正解が少しある場合は, 異常の割合が小さいと Precision@K が低く出ることも説明に書く
- **列ごとの分** (`distance_parts`): 距離の列ごとの分は, (x − 中心) に精度行列の対称な平方根 (精度行列を対称にして固有値に分け, 固有値の平方根で組み直した行列. 負の固有値は 0) をかけた白色化した差の各列の二乗 (float64) で, 分の和は (x − 中心)ᵀ 精度行列 (x − 中心) と同じ値 (異常スコアは分の行の平均). オートエンコーダーの分も距離の分も 0 以上なので, 最も外れた列の割合 `column_share` (分 / 分の和) は 0 から 1 の間に入り, 列の割合の和は 1. (x − 中心) と精度行列をかけた差の要素ごとの積にしないのは, 精度行列に負の非対角成分があると列の分が負になり, 他の列の割合が 1 を超えるため. Cholesky 分解の平方根にしないのは, 白色化した値が列の並びの順で変わり, 同じ行でも列の並べ方で最も外れた列が変わるため (対称な平方根は列の並びを入れ替えても, 分が同じように入れ替わるだけ). ML-Inference の異常スコアの推論パッケージも同じ式で新しい行の分を求める
- **成果物**: 実験のディレクトリに, 行ごとの異常スコアの表 `anomaly_scores.csv` (行の id の列, 分割 `split`, 異常スコア `score`, 正解 `anomaly` (0 か 1. 正解の無い表と `unlabeled` は空). 分割の順, 分割の中は行の順) と, 異常スコアの決め方 `anomaly_scorer.json` と, データセットの当てはめた値を含むレシピ (`recipe.yaml`) のコピー `anomaly_recipe.yaml` を書く (標準化の平均と標準偏差などの前処理を, データセットが無くても実験だけで読めるように). `anomaly_scorer.json` のキーは次のとおり. 新しい行の異常スコアは, レシピのコピーの前処理 (ML-EDA のデータセットの `transform` と同じ) をかけた学習に使う列から, オートエンコーダーは実験の重みと定義で, 距離はここの中心と精度行列で求める

| キー | 中身 |
| --- | --- |
| `format_version` | 成果物のバージョン (1) |
| `score` | 異常スコアの決め方 (`autoencoder` か `distance`) |
| `recipe` | 前処理のレシピのコピーのファイルの名前 (`anomaly_recipe.yaml`. 実験のディレクトリから) |
| `scores` | 行ごとの異常スコアの表のファイルの名前 (`anomaly_scores.csv`) |
| `features` | 異常スコアに使う列 (データセットの `features` の順. 前処理の後の列) |
| `id` | 行の id の列の名前 (データセットの `anomaly.id`) |
| `capacity` | 回せる件数の上限 (人が 1 回に確認する件数. 異常スコアの上位から回す件数. しきい値は持たない) |
| `k` | 評価の上位 K 件の K |
| `normal` | 学習用の正常の行の異常スコアの分布 (`rows`, `mean`, `p50`, `p90`, `p95`, `p99`, `max`. 異常スコアの読み方の目安) |
| `model` | オートエンコーダーの入力と出力の名前 (`{input: x, output: recon}`). 距離は `null` |
| `distance` | 距離の中心 `center` (列の数の並び), 精度行列 `precision` (列の数 × 列の数), `ridge`. オートエンコーダーは `null` |

- **推論**: 成果物を書いた後に, ML-Inference の `make_anomaly_bundle(<実験>/inference, <実験>, name=<実験の名前>, data=<元の表>, options=<読み方>)` で異常スコアの推論パッケージ (バージョン 11) を実験の中の `inference/` に作る. 元の表は config の `data.source` (プロジェクトのディレクトリから) で, 読み方は問題の設定の手元のデータの読み方 (`data.loader` と `data.options`. 学習のスクリプトの `LOADER` と `OPTIONS`). 元の表が無ければ (`data.source` が null か, ファイルが無い) 渡さずに作り, 異常スコアを比べないことを `train.log` に書く. 推論パッケージの作成は元の表の全ての行の異常スコアを推論パッケージで出し, 行の id で `anomaly_scores.csv` の異常スコアと比べる (`anomaly.check` の一致の割合と差の最大を `train.log` に書く. 一致が 99 % より低いと推論パッケージの注意に出る). 仮のモデル (`PlaceholderModel`) で学習したオートエンコーダーと, 定義を実験にコピーできなかった実験は, 推論パッケージを作らない理由を `train.log` に書く. 成果物か定義が ML-Inference の約束に合わない場合は, ML-Inference のエラーメッセージを警告に残して学習の結果は残す (クラスタリングの雛形と同じ). README に, 推論の 1 回で異常スコアの上位から件数の上限まで人の確認に回すことを書く. 受け渡しの推論の意思決定は `{type: triage, capacity: <件数の上限>}` (10 節. ML-Inference の異常スコアの推論パッケージが読む形で, 推論パッケージの既定の振り分けも同じ)
- **task.yaml**: `role: predict`, `output: value`, 異常スコアを出すもの (`what`) と作り方 (`method`)
- **必要な機能**: `requires` は, オートエンコーダーでは定義の有無に依らず `eda` (データセットを読む), `modelcontrol` (定義からモデルを組み立てる), `inference` (推論パッケージを作る) で, 距離に基づく異常スコアでは `eda` と `inference`. これに受け渡しの `requires` を足す. 仮のモデル (定義が無い) のオートエンコーダーも `modelcontrol` と `inference` を書く (定義を置いた後に書き出し直さずに学べるように) が, 学習のスクリプトはどちらも読まず, 推論パッケージは作らない. 推論パッケージを作るのは, 定義を置いたオートエンコーダーと, 距離に基づく異常スコアだけ. README の入れるものにも同じものを書く
- **既定の大きさ**: config は `trainer.epochs` 30, `data.batch_size` 128, 学習率 0.001 (オートエンコーダー. 数千行の表で数秒). 距離に基づく異常スコアは `trainer.epochs` 1
- **受け渡し**: 10 節の「異常の検知」. config の `anomaly` は受け渡しの `anomaly` の `score`, `k`, `capacity` (距離は `ridge` も)
- 表を入れない書き出しで, ファイル, config, README とスクリプトが Python として読め 79 文字以内であることと, データセットが無ければ書き出しを案内して止まることを確かめる. 合成のセンサの表 (正常の行と, 外れた少しの異常の行. 異常の行にだけ値が入った正解の列と行の id の列) を `recipe_from` の雛形で ML-EDA の `export_dataset` で書き出し, PyTorch, ML-EDA と ML-Found が入っていれば, 正解が少しある場合 (オートエンコーダーの仮のモデルで 3 エポック学び `valid/average_precision` で選ぶ. 距離に基づく異常スコア) と正解の無い場合 (オートエンコーダーを `valid/loss` で選ぶ) で学び, 評価の表 (Precision@K と PR-AUC か, 異常スコアの分布と上位の行の要約. 正解がある場合は無作為に選ぶ場合との差と, 差の表での判定が灰でないこと), 行ごとの異常スコアの表, 異常スコアの決め方の成果物, `task.yaml` を見る. 距離に基づく異常スコアは, 実験に `run.json` (完了), `history.csv` (`valid/` の列) と `final_model.pt` (中心と精度行列のバッファ) が残り, 行ごとの異常スコアと評価の値が, 書き出した表の学習用の行から数え直した中心と精度行列の異常スコアと同じことを見る. ML-ModelControl と ML-Inference も入っていれば, 列の数に合わせた `tabular_autoencoder` の定義で学び, 距離に基づく異常スコアとともに実験の中に推論パッケージができ, 推論パッケージの異常スコアが `anomaly_scores.csv` と合う (一致の割合 1) ことを見る. 仮のモデルでは推論パッケージを作らないことも見る (CI の `train` のジョブで動かす)

### 効果の見積もりの雛形 (「効果を見積もる」の役割で, 今ある記録から)

効果の見積もりは, ML-EDA の介入の記録の表 (バージョン 1 の `task: uplift`. 2 節) を読み, 行ごとの効果 (処置したときの結果の予測 − しないときの結果の予測) を見積もって, 全ての分割の行ごとの効果, 効果の評価, 推論の段階が読む成果物を実験に残す雛形を書き出す. 効果の決め方は問題の設定の `learner` (5 節) で, 処置群と対照群で結果の 2 つの予測を学ぶ形 (`t_learner`. 既定) か, 処置の列を入力の終わりに足して 1 つの予測を学ぶ形 (`s_learner`) にする. 学習のスクリプトの `LEARNER` に書き, 下のモデル, 学習, 効果, 成果物, 推論が変わる. ファイルの並びは列の予測と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`).

- **書き出せる条件**: 出力の形が行動ごとの差 (`effect`), 入れたデータが表 (ランキングと同じ `data.TABLE_LOADERS` の読み込みで, 文の列 `text_column` を読まないもの. 入れていなくてもよい). 最良を選ぶ指標は `qini` か `loss` (方策の報酬 `reward` は確認の `error`)
- **データ**: config の `data.dataset` は `outputs/dataset` (データの分析の段階が書き出す. `record_project` が記録する). 入れた表は列の予測と同じく `data/` にコピーし, その場所を config の `data.source` に書き (入れていなければ null), README でデータの分析の段階の「この問題から始める」か ML-EDA の `export_dataset` で `recipe_from` の雛形を書き出す案内と, ML-EDA の `describe_uplift` で処置群と対照群のバランスと配った後に決まる列を確かめる案内をする. 学習のスクリプトは `load_dataset` で読み, タスクが `uplift` でないか説明に `uplift` が無ければ止め, 学習に使う列 (`features`) を `arrays` で float32 の配列にし (数でない列か欠損値があれば, `one_hot` と `impute` か `drop_missing` を足して書き出し直すよう案内して止まる), 処置を `Dataset.treatment` で, 結果を `arrays` の正解で, 行の id を説明の `uplift.id` の列で読む. 学習用か検証用の分割に処置群と対照群の両方が無ければ止まる (2 つの予測を学べず, 最も良いモデルを選べないため). 結果の種類は説明の `uplift.outcome`. `train.log` の初めの行は「問題: <問題の名前>. 効果: <何を出すか>」と, 結果の種類, 分割ごとの行の数と処置群の行の数, 学習に使う列の数, K, 配る数の上限
- **モデル**: config の `model.spec` は `models/model.yaml`. 定義の入力は行の特徴 `x` ((件数, 学習に使う列の数) の float32. 処置の列は入れない) の 1 つで, 出力に処置したときの結果の予測 `treated` としないときの予測 `control` (どちらも (件数, 1)) がある (ML-ModelControl の同梱の例 `tabular_uplift` の入力の幅を列の数に合わせて使える). `s_learner` では, 定義の入力は行の特徴の終わりに処置の列を足した `x` ((件数, 学習に使う列の数 + 1) の float32. 最後の列が処置の 1 か 0. 処置はデータセットの整数の列を float32 にして足す) の 1 つで, 出力に結果の予測 `outcome` ((件数, 1)) がある (同梱の例 `tabular_uplift_s` の入力の幅 `features` を学習に使う列の数 + 1 にして使える. 出力が 1 つの定義はテンソルを返すのでそのまま読む). 入力の名前, 出力, 入力の形の最後の次元の大きさ (モデルの入力の幅. `train.log` の初めの行に学習に使う列の数と並べて書く) を `validate` の後に確かめ, エラーなら出力先を作る前に止める. 定義が無ければ仮のモデル (`PlaceholderModel`. `t_learner` は重みを共有しない 2 つの全結合の枝, `s_learner` は処置の列を足した入力の 1 つの全結合の枝で, 隠れ層の幅は `model.width` (既定 8). 目印 `TODO`) で学習し, 書き出し先に定義が無ければ `model.placeholder: true` を書く (まとめると同じ)
- **学習**: 処置群の行は `treated`, 対照群の行は `control` だけに loss を付け, 行の平均を loss (`loss`) にする (`s_learner` は全ての行で, 行の処置の値を入力の最後に足した 1 回の予測 `outcome` に loss を付ける). 結果が 0 と 1 ならロジットの二値の交差エントロピー, 量なら学習用の行の結果の平均と標準偏差で標準化した値の二乗誤差 (額の大きさで学習率を変えずに済むように. 標準偏差が 0 なら 1). 検証の loss は検証用の全ての行で同じに数える. 検証のたびに `Trainer` を継承した `on_epoch_end` で, 検証用の全ての行の効果の見積もりの Qini 係数 `qini` (ML-Found の `qini_coefficient`) を返す (`valid/qini` として `history.csv` に残る). Qini 係数で選ぶときは, 並んだ場合のために `trainer.monitor_tiebreak: valid/loss` (`min`) を書く. 効果は学習した後の重み (最良のモデルに戻した場合は最良のエポック) で数える
- **効果**: 行ごとの効果は `treated` から `control` を引いた値 (`s_learner` は処置の列を 1 にした `outcome` を `treated`, 0 にした `outcome` を `control` として同じく引く). 結果が 0 と 1 ならそれぞれをシグモイドで確率にしてから (確率の差), 量なら標準化を戻した元の単位で (値の差) 引く. `treated` と `control` も同じく確率か元の単位にして残す
- **評価**: 検証用とテスト用の分割 (データセットにあるもの) ごとに, `evaluations/uplift_<分割>.json` に 1 行 (`rows` 行の数, `treated` 処置群の行の数, `control` 対照群の行の数, `k`, `qini` Qini 係数, `uplift_at_k` 上位 K 割の効果の差 (ML-Found の `uplift_at_k`. 上位に処置群か対照群が無ければ空), `effect` 分割の全ての行の結果の平均の差 (処置群 − 対照群. 無作為に配った場合の全体の効果), `estimated` 効果の見積もりの平均, `qini_baseline` 無作為に配る場合の Qini 係数 (0), `qini_diff` その差 (`qini` − `qini_baseline`). 向きは `qini` と `uplift_at_k` が `higher` で, `qini` の向きは差の表の 2 列にも広げる. 比べる相手の名前 `baseline` は「無作為に配る場合」. 学習・評価の段階は, この差の表で判定する (10 節の「比べる相手との差の表で判定する」)) と, Qini の曲線 `evaluations/qini_curve_<分割>.json` (ML-Found の `qini_curve` の列. `kind="curve"`, 横軸 `fraction`. 残す点の数の目安は 101) を書く. 結果の欠損のある行の分割 (`unlabeled`) は評価しない. 評価の説明に, 結果の種類, K, 配る数の上限, 評価した重みを書く
- **成果物**: 実験のディレクトリに, 行ごとの効果の表 `uplift_effects.csv` (行の id の列, 分割 `split`, 効果 `effect`, 処置したときの結果の予測 `treated`, しないときの予測 `control`, 処置 `treatment` (0 か 1), 結果 `outcome` (0 と 1 は整数, 量は数. `unlabeled` は空). 分割の順, 分割の中は行の順) と, 効果の決め方 `uplift_estimator.json` と, データセットの当てはめた値を含むレシピ (`recipe.yaml`) のコピー `uplift_recipe.yaml` を書く (標準化の平均と標準偏差などの前処理を, データセットが無くても実験だけで読めるように). `uplift_estimator.json` のキーは次のとおり (ML-Inference の効果の推論パッケージが読む形. ML-Inference の側の約束は ML-Inference の docs/DESIGN.md の「効果の推論パッケージ」). 新しい行の効果は, レシピのコピーの前処理 (ML-EDA のデータセットの `transform` と同じ) をかけた学習に使う列を, 実験の重みと定義 (`final_model.pt` と `model_spec.yaml`) のモデルに入れ, `model` と `scale` の決まりで 2 つの予測を確率か元の単位にして引いて求める

| キー | 中身 |
| --- | --- |
| `format_version` | 成果物のバージョン (1) |
| `learner` | 効果の決め方 (`t_learner` は処置群と対照群の 2 つの予測の差, `s_learner` は処置の列を 1 と 0 にした 1 つの予測の差) |
| `outcome` | 結果の種類 (`binary` か `amount`) |
| `recipe` | 前処理のレシピのコピーのファイルの名前 (`uplift_recipe.yaml`. 実験のディレクトリから) |
| `effects` | 行ごとの効果の表のファイルの名前 (`uplift_effects.csv`) |
| `features` | 見積もりに使う列 (データセットの `features` の順. 前処理の後の列. 処置の列は含まない) |
| `id` | 行の id の列の名前 (データセットの `uplift.id`) |
| `treatment` | 処置の列の名前 (データセットの `uplift.treatment`. 新しい行には不要な) |
| `budget` | 配る数の上限 (効果の上位から配る数. しきい値は持たない. 損得と制約に直すところが残る書き出しでは null) |
| `k` | 評価の上位 K 割の K |
| `model` | モデルの入力と出力の名前 (`t_learner` は `{input: x, treated: treated, control: control}`, `s_learner` は `{input: x, outcome: outcome}`. `s_learner` の入力は `features` の終わりに処置の列) と, 出力を結果の予測にする決まり `link` (`sigmoid` は 0 と 1 のロジットをシグモイドで確率に, `identity` は `scale` で元の単位に) |
| `scale` | 量の結果の標準化の値 (`mean`, `std`. 予測 × `std` + `mean` が元の単位. 効果は 2 つの予測の差 × `std`). 0 と 1 は `null` |
| `train` | 学習用の行の効果の見積もりの分布 (`rows`, `mean`, `min`, `p10`, `p50`, `p90`, `max`, `positive` 効果が 0 より大きい行の割合. 効果の読み方の目安) |

- **推論**: 成果物を書いた後に, ML-Inference の `make_uplift_bundle(<実験>/inference, <実験>, name=<実験の名前>, data=<元の表>, options=<読み方>)` で効果の推論パッケージを実験の中の `inference/` に作る (`t_learner` はバージョン 12, `s_learner` はバージョン 18. 推論パッケージのバージョンは ML-Inference が成果物の `learner` から決め, `train.log` に書く). 元の表は config の `data.source` (プロジェクトのディレクトリから) で, 読み方は問題の設定の手元のデータの読み方 (`data.loader` と `data.options`. 学習のスクリプトの `LOADER` と `OPTIONS`). 元の表が無ければ (`data.source` が null か, ファイルが無い) 渡さずに作り, 効果を比べないことを `train.log` に書く. 推論パッケージの作成は元の表の全ての行の効果を推論パッケージで出し, 行の id で `uplift_effects.csv` の効果と比べる (`uplift.check` の一致の割合と差の最大を `train.log` に書く. 一致が 99 % より低いと推論パッケージの注意に出る). 仮のモデル (`PlaceholderModel`) で学習した実験と, 定義を実験にコピーできなかった実験は, 推論パッケージを作らない理由を `train.log` に書く. 成果物か定義が ML-Inference の約束に合わない場合は, ML-Inference のエラーメッセージを警告に残して学習の結果は残す (異常の検知の雛形と同じ. `s_learner` では, バージョン 18 を読めない古い ML-Inference なら git の main に上げる案内も警告に足す). 推論の段階に渡す意思決定は配る判断 `{type: treat, budget: <配る数の上限>}` (10 節. 効果の高い順に上位から上限まで配る. ML-Inference の効果の推論パッケージが読む形で, 推論パッケージの既定の判断も同じ. 配る数の上限が null なら推論パッケージの既定も null). README に, 効果は見積もりで無作為に配った記録を前提にすることと, 配った効果は配る相手を無作為に分けて試して確かめることを書く
- **task.yaml**: `role: effect`, `output: effect`, 効果を見積もるもの (`what`) と作り方 (`method`)
- **必要な機能**: `requires` は定義の有無に依らず `eda` (データセットを読む), `modelcontrol` (定義からモデルを組み立てる), `inference` (推論パッケージを作る) で, これに受け渡しの `requires` を足す. 仮のモデル (定義が無い) も `modelcontrol` と `inference` を書く (定義を置いた後に書き出し直さずに学べるように) が, 学習のスクリプトはどちらも読まず, 推論パッケージは作らない. README の入れるものにも同じものを書く
- **実験の名前**: 既定は `<結果の列>_uplift`
- **既定の大きさ**: config は `trainer.epochs` 30, `data.batch_size` 128, 学習率 0.001 (数千行の表で数秒)
- **受け渡し**: 10 節の「効果の見積もり」. config の `uplift` は受け渡しの `uplift` の `k` と, 推論の配る判断の `budget` (損得と制約に直すところが残り, 意思決定の既定値を付けない書き出しでは null)
- 表を入れない書き出しで, ファイル, config, README とスクリプトが Python として読め 79 文字以内であることと, データセットが無ければ書き出しを案内して止まることを確かめる. 特徴で効果の違う顧客 (来店の回数の多い顧客ほど配ると買う) に無作為に配った合成の表を, 結果が 0 と 1 の場合と額の場合で `recipe_from` の雛形で ML-EDA の `export_dataset` で書き出し, PyTorch, ML-EDA と ML-Found が入っていれば, 仮のモデルで短く学び, 評価の表 (Qini 係数が正で, 上位 K 割の効果の差が分割の全体の差より大きい. 無作為に配る場合との差と, 差の表での判定が緑であること), Qini の曲線, 行ごとの効果の表, 効果の決め方の成果物, `task.yaml` を見る. 仮のモデルでは推論パッケージを作らないことも見る. ML-ModelControl と ML-Inference も入っていれば, 列の数に合わせた `tabular_uplift` の定義で学び, 実験の中に効果の推論パッケージができ, 推論パッケージの効果が `uplift_effects.csv` と合い (一致の割合 1), 推論パッケージの既定の判断が配る判断 `{type: treat, budget}` になることと, 出力の 1 つ欠損した定義が出力先を作る前に止まることを見る (CI の `train` のジョブで動かす). `s_learner` では, スクリプト, config, README の決め方と入力と出力, 仮のモデルでの短い学習 (Qini 係数が正, 成果物の `learner` と `model`, 仮のモデルでは推論パッケージを作らないこと), 学習に使う列の数 + 1 にした `tabular_uplift_s` の定義での学習と, 実験の中にバージョン 18 の効果の推論パッケージができ (推論パッケージの `uplift.output` が `outcome`), 推論パッケージの効果が `uplift_effects.csv` と合い (一致の割合 1), 推論パッケージの既定の判断が配る判断になることと, 特徴の列の数だけの幅と `tabular_uplift` の出力の定義が出力先を作る前に止まること, `estimate` が処置を 1 と 0 にした予測の差を返すことを見る. 受け渡しの雛形, 効果の決め方の既定, 雛形の約束の入力の幅 (学習に使う列の数 + 1) は表を入れずに見る

### 価格の最適化の雛形 (「効果を見積もる」の役割で, 今ある記録で値段を変えた)

価格の最適化は, ML-EDA の値段を変えた記録の表 (バージョン 1 の `task: price`. 2 節) を読み, 値段を入力の最後の列に入れて販売数を予測する 1 つのモデルを学び, 商品ごとに値段の候補の中で変える幅の上限を超えない, 見込みの利益が最も大きい値段を選んで, 全ての分割の商品ごとの選んだ値段, 評価, 推論の段階が読む成果物を実験に残す雛形を書き出す. ファイルの並びは効果の見積もりと同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`).

- **書き出せる条件**: 出力の形が行動ごとの差 (`effect`), 入れたデータが表 (効果の見積もりと同じ. 入れていなくてもよい). 最良を選ぶ指標は `mae` か `loss` (`qini` と `reward` は確認の `error`)
- **データ**: config の `data.dataset` は `outputs/dataset`. 入れた表は `data/` にコピーし, その場所を config の `data.source` に書く (入れていなければ null). README でデータの分析の段階の「この問題から始める」か ML-EDA の `export_dataset` で `recipe_from` の雛形を書き出す案内と, ML-EDA の `describe_price` で商品ごとの試した値段と値段の偏りを確かめる案内をする. 学習のスクリプトは `load_dataset` で読み, タスクが `price` でないか説明に `price` が無ければ止め, 学習に使う列を `arrays` で float32 の配列にし (数でない列か欠損値があれば, 書き出し直すよう案内して止まる), 販売数を `arrays` の正解で, 元の値段を `Dataset.price` で, 原価を `Dataset.cost` で, 商品の id と行の id を説明の `price.product` と `price.id` の列で読む. 学習用か検証用の分割に販売数の分かる行が無ければ止める. 商品の id か行の id の列 (商品ごとの選んだ値段の表のキー) が `PRICE_ASSIGNED` の名前なら止める
- **モデル**: config の `model.spec` は `models/model.yaml`. 定義の入力は行 `x` ((件数, 学習に使う列の数) の float32. 最後の列が前処理をかけた値段) の 1 つで, 出力に販売数の予測 `units` ((件数, 1)) がある (ML-ModelControl の同梱の例 `tabular_price` の入力の幅を列の数に合わせて使える. 出力が 1 つの定義はテンソルを返すので, そのまま `units` として読む). 入力の名前, 出力, 入力の形の最後の次元の大きさを `validate` の後に確かめ, エラーなら出力先を作る前に止める. 定義が無ければ仮のモデル (`PlaceholderModel`. 全結合の層と最後の softplus で, 隠れ層の幅は `model.width` (既定 16). 目印 `TODO`) で学習し, 書き出し先に定義が無ければ `model.placeholder: true` を書く
- **学習**: 出力 `units` は販売数のまま (ML-ModelControl の `tabular_price` の約束と同じ). loss (`loss`) は, 販売数と出力をどちらも学習用の行の販売数の平均 (`scale`. 0 なら 1) で割った値の二乗誤差 (割るのは loss の中だけ. 販売数の大きさで学習率を変えずに済むように). 仮のモデルは, 最後の層の偏りを softplus の逆の値にして初めの出力を `scale` にする. 学習の前に, 定義から組み立てたモデルでも仮のモデルでも, 偏りのある最後の全結合の層 (`nn.Linear`) の偏りに同じ値を足して, 学習用の行 (多ければ 4096 行ほどに間引く) での販売数の予測の平均を`scale`に合わせる (足す値は倍にしながら平均が目安をまたぐ幅を探し, 二分法で寄せる. 雛形の出力の作りに依らず, 偏りで予測が増える向きに動けば合う). 合わせられなければ (偏りのある全結合の層が無いか, 偏りを動かしても平均が目安をまたがない) 偏りは変えず, `train.log` に通知して学ぶ. 検証のたびに `Trainer` を継承した `on_epoch_end` で, 検証用の全ての行の記録の値段での販売数の予測の MAE `mae` を返す (`valid/mae`)
- **今の値段**: 商品の id の列があれば, 商品ごとの全ての分割の記録の元の値段の中央値. 無ければ行ごとに選び, 今の値段はその行の元の値段 (5 節の「今の値段の決め方」)
- **値段の選び方**: 分割ごとに, 行の今の値段 × (1 + 候補の割合) を `Dataset.price_inputs` に渡して値段の列だけを置き換え, 候補ごとの行ごとの販売数を予測する (負の値は 0 に切る). 商品ごとに行の予測を平均 (1 行あたりの販売数) し, 利益も 1 行あたりで数える (評価の `profit` と `current_profit` は, 商品ごとの 1 行あたりの見込みの利益の和. 行の多い商品も 1 つの商品として数える. 選ぶ値段は商品ごとなので, 行の数で重みを付けても選び方は変わらない), 原価も商品ごとの平均にして, ML-Found の `profit_lift` (候補, 上限 `max_change`) で商品ごとの選んだ割合, 値段, 見込みの利益, 今の値段での見込みの利益を求める. 弾力性は, 今の値段と 1 % 上げた値段での商品ごとの予測した数を ML-Found の `price_elasticity` に渡す. 値段は学習した後の重みで選ぶ
- **評価**: 検証用とテスト用の分割ごとに, `evaluations/price_<分割>.json` に 1 行 (`rows` 行の数, `products` 商品の数, `mae` と `rmse` 記録の値段での販売数の誤差 (販売数の単位), `elasticity` 弾力性の平均 (数える商品が無ければ空), `elasticity_counted` 平均に数えた商品の数, `profit` 選んだ値段での見込みの利益の和, `current_profit` 今の値段での和, `profit_gain` その差, `profit_ratio` その比 (今の和が 0 以下なら空), `changed` 値段を変える商品の数, `max_change` 上限. 向きは `mae` と `rmse` が `lower`, `profit_gain` と `profit_ratio` が `higher`) を書く. 販売数の欠損のある行の分割 (`unlabeled`) は評価しない. 評価の説明に, 今の値段の決め方, 候補, 上限, 評価した重みを書く. 学習・評価の段階は, 下の損の差の表で判定する (`profit_gain` は同じモデルの予測どうしの差で, 候補に 0 を含むので必ず 0 以上になり, 判定に使えないため)
- **損の差の表**: 検証用とテスト用の分割ごとに, 損の差の表 `evaluations/decision_<分割>.json` (10 節の「損の差で判定する」) を 1 行で書く. 相手は今の値段のまま売る場合 (`CURRENT_NAME`). 販売数の欠損のある分割は書かない. 損得は記録の値段と売れた数から数え直した利益で, `better` は `higher`. 数え方は確率の逆数で重みを付ける推定 (IPW) で, 次のとおり
    - 記録: 記録の値段は, 無作為に近い形で変えたものを前提にする (時期などで値段を決めた記録では, 値段の効果と時期の効果が混ざる). 効果の見積もりの雛形と同じ扱い
    - 行の利益: (記録の値段 − 原価) × 売れた数 (原価の列が無ければ原価は 0). 見込みの利益と同じ ML-Found の `profit_lift` に, 行の記録の値段, 候補 `[0]`, 売れた数, 行の原価を渡して数える (式を書き写さないため)
    - 当たる候補: 行の記録の値段を, 今の値段 (評価と同じ, 商品ごとの記録の値段の中央値) に対する変える割合にする. 候補を小さい順に並べ, その割合と候補の差が隣の候補との間隔の半分より小さければ, その候補に当たるとみなす (候補より下は下の隣, 上は上の隣との間隔を使う). 一番小さい候補と一番大きい候補は, 隣がある側の間隔の半分を両側に使う. 候補が 0 だけなら全ての行が当たる. どの候補にも当たらない行は数えない
    - 行ごとの値: 選ばれる確率は, その商品の分割の行のうち, どれかの候補に当たる行を分母にした, その候補に当たる行の割合. 利益の見積もりの項は, 選んだ候補に当たる行が「利益 ÷ 選んだ候補の選ばれる確率」, 0 に当たる行が「利益 ÷ 0 の選ばれる確率」(他の行は 0). 選ばれる確率を数えた割合にしているので, 商品ごとの差は, 選んだ値段に当たる行の利益の平均と, 今の値段に当たる行の利益の平均の差になる. 差の検定に使う行ごとの値は, この差を中心化した項 (Hajek 推定の影響関数) にする. 商品 p の選んだ値段の行の利益の平均を ȳ_c, 今の値段の行の平均を ȳ_0, 差を d_p = ȳ_c − ȳ_0, 選んだ候補と 0 に当たる行の数を n_c と n_0 として, 選んだ候補に当たる行は d_p + m_p / n_c × (利益 − ȳ_c), 0 に当たる行は d_p − m_p / n_0 × (利益 − ȳ_0), 他の当たる行は d_p (選んだ候補が 0 の商品は全て 0). 行ごとの値の平均は d_p のまま変わらない. 中心化しない「利益 ÷ 選ばれる確率」の項で検定すると, 標準偏差に利益の水準そのものが入り, 差がはっきりあっても黄になるため
    - 平均の取り方: 評価の `profit_gain` にそろえ, 商品ごとの差 (当たる行で行ごとの値を平均したもの) を商品の間で平均する. 行の多い商品も 1 つの商品として数える
    - 検定の単位: 行で検定する. 商品で検定すると, 商品が 30 に満たない課題はいつも灰になるため. 商品の間で平均した差と同じ平均になるように, 商品 p の行ごとの値に重み N / (P × m_p) を掛ける (N は数えた商品の当たる行の数, P は数えた商品の数, m_p はその商品の当たる行の数). `rows` は N, `diff_mean` と `diff_sd` は重みを掛けた中心化した項の平均と標準偏差 (n − 1 で割る), `value` は利益の見積もりの項 (選んだ候補) に重みを掛けた和 (N 行を選んだ値段で売った場合の利益の見積もり), `trivial_value` は 0 の項の同じ和. 行どうしは独立とみなす (10 節の「検定の前提」). `diff_counts` は書かない (null). 中心化した項は 0 の周りで対称にならず, 並べ替え検定の前提に合わないため. 判定は 30 行以上で差の平均を正規分布で見る
    - 前提と灰にする条件: 次のときは `reason` に理由を書き, 判定を灰にする. 商品の id の列が無いとき (今の値段が行ごとの元の値段になり, 変える割合がいつも 0 になるため). 選んだ候補と 0 に当たる行がそれぞれ 1 行以上ある商品 (数えた商品) が, 分割の全ての商品の半分に満たないとき (選ばれる確率が 0 だと割れないので, 数えるのはそうした商品だけにする. 欠けた商品があるたびに灰にすると, 商品が多い課題ではほとんど灰になるため). 数えた商品で, 選んだ候補か 0 に当たる行が合わせて 30 行未満のとき (`diff_counts` の無い表は 30 行以上で判定するため). 行の利益を数えられないとき (売れた数が負など, `profit_lift` がエラーを返す)
    - 文: `where` に「<分割の名前>の <全ての商品の数> 商品のうち比べられる <数えた商品の数> 商品の」と書き, 数えた商品の数と全ての商品の数を判定の文に出す (例:「問題の設定で決めた損得で数えると、テスト用の 30 商品のうち比べられる 28 商品の 280 行の得は 123,456 でした。」). 比べられる商品が何かは, 灰にする理由の文で「選んだ値段と今の値段の記録がある商品」と書く. 灰にする理由の文には, 次にすること (データを直して, もう一度学習する) も書く. 数え方 (`unit`) は書かない (行)
- **成果物**: 実験のディレクトリに, 商品ごとの選んだ値段の表 `price_choices.csv` (商品の id の列 (無ければ行の id の列), 分割 `split`, 行の数 `rows`, 今の値段 `current_price`, 原価の平均 `cost` (原価の列が無ければ空), 選んだ割合 `change`, 選んだ値段 `price`, 見込みの利益 `profit` (1 行あたり), 今の値段での見込みの利益 (1 行あたり) `current_profit`, 弾力性 `elasticity` (今の予測が 0 なら空). 分割の順, 分割の中は商品が初めに出た順. `unlabeled` も含む) と, 値段の決め方 `price_estimator.json` と, データセットの当てはめた値を含むレシピのコピー `price_recipe.yaml` を書く. `price_estimator.json` のキーは次のとおり (ML-Inference の値段の推論パッケージが読む形. ML-Inference の側の約束は ML-Inference の docs/DESIGN.md の「値段の推論パッケージ」). 新しい行の販売数は, レシピのコピーの前処理をかけた学習に使う列 (最後が値段の列) を, 実験の重みと定義 (`final_model.pt` と `model_spec.yaml`) のモデルに入力 `x` で渡した出力 `units` (販売数のまま) で, 候補の値段は値段の列を置き換えてから前処理をかける (ML-EDA の `price_inputs` と同じ値)

| キー | 中身 |
| --- | --- |
| `format_version` | 成果物のバージョン (1) |
| `recipe` | 前処理のレシピのコピーのファイルの名前 (`price_recipe.yaml`. 実験のディレクトリから) |
| `choices` | 商品ごとの選んだ値段の表のファイルの名前 (`price_choices.csv`) |
| `features` | 学習に使う列 (データセットの `features` の順. 前処理の後の列. 最後が値段の列) |
| `price` | 値段の列の名前 (データセットの `price.price`) |
| `cost` | 原価の列の名前 (無ければ null. 利益は売上) |
| `product` | 商品の id の列の名前 (無ければ null. 行ごとに選ぶ) |
| `id` | 行の id の列の名前 (データセットの `price.id`) |
| `current` | 評価の今の値段の決め方 (`median` 商品ごとの記録の値段の中央値, `row` 行の値段). 推論の段階は新しい行の値段の列を今の値段とする |
| `candidates` | 値段の候補 (今の値段に対する変える割合の並び. 0 を含む) |
| `max_change` | 値段を変える幅の上限 (変える割合の絶対値) |
| `elasticity_step` | 弾力性を数える値段の上げ幅 (0.01) |
| `model` | モデルの入力と出力の名前 (`{input: x, units: units}`) と, 出力の決まり `link` (`softplus`. 出力がそのまま販売数) |
| `scale` | 学習の loss で販売数と出力を割った値 (学習用の行の販売数の平均. 出力の読み方には使わない. 販売数の大きさの目安) |
| `train` | 学習用の分割の `products` 商品の数, `changed` 値段を変える商品の数, `elasticity` 弾力性の平均 (選び方の目安) |

- **推論**: 成果物を書いた後に, ML-Inference の `make_price_bundle(<実験>/inference, <実験>, name=<実験の名前>, data=<元の表>, options=<読み方>)` で値段の推論パッケージ (バージョン 13) を実験の中の `inference/` に作る. 元の表と読み方は効果の見積もりの雛形と同じ (config の `data.source` と, 問題の設定の手元のデータの読み方). 元の表が無ければ渡さずに作り, 選んだ値段を比べないことを `train.log` に書く. 推論パッケージの作成は元の表で推論パッケージが選ぶ値段を, キーの列で `price_choices.csv` の選んだ割合と比べる (`price.check` の比べたキーの数, 一致の割合, 1 行あたりの見込みの利益の差の最大を `train.log` に書く. 比べられるキーが無ければ比べない. 一致が 99 % より低いか比べられないキーがあると, 推論パッケージの注意に出る). 仮のモデル (`PlaceholderModel`) で学習した実験と, 定義を実験にコピーできなかった実験は, 推論パッケージを作らない理由を `train.log` に書く. 成果物か定義が ML-Inference の約束に合わない場合は, ML-Inference のエラーメッセージを警告に残して学習の結果は残す (効果の見積もりの雛形と同じ). 推論の段階に渡す意思決定は値段の判断 `{type: price, candidates: <候補>, max_change: <上限>}` (10 節. 推論パッケージの既定の判断も同じ). 推論の段階の今の値段は, 新しい行の値段の列の値 (評価の今の値段の決め方 `current` は学習の後の評価だけのもの)
- **task.yaml**: `role: effect`, `output: effect`, 予測するもの (`what`) と作り方 (`method`)
- **必要な機能**: `requires` は `eda` (データセットを読む), `modelcontrol` (定義からモデルを組み立てる), `inference` (推論パッケージを作る) と受け渡しの `requires`. 仮のモデルも `modelcontrol` と `inference` を書く (効果の見積もりの雛形と同じ). README の入れるものにも同じものを書く
- **実験の名前**: 既定は `<販売数の列>_price`
- **既定の大きさ**: config は `trainer.epochs` 100, `data.batch_size` 128, 学習率 0.001 と, 最良を選ぶ指標が 10 エポック続けて良くならなければ止める Early Stopping (`trainer.early_stopping`. 数千行の表で数十秒より短い)
- **受け渡し**: 10 節の「価格の最適化」. config の `price` は推論の値段の判断の `candidates` と `max_change` (損得と制約に直すところが残り, 意思決定の既定値を付けない書き出しでは null. 学習のスクリプトは null を案内して止まる). `max_change` は省けない (ガードレール指標なので, 問題の設定で必ず書き, 雛形も上限無しでは選ばない. ML-Found の `profit_lift` の `None` (上限無し) は渡さない)
- 表を入れない書き出しで, ファイル, config, README とスクリプトが Python として読め 79 文字以内であることと, データセットが無ければ書き出しを案内して止まることを確かめる. 特徴 (種類) で弾力性の違う商品の値段を無作為に変えた合成の表を `recipe_from` の雛形で ML-EDA の `export_dataset` で書き出し, PyTorch, ML-EDA と ML-Found が入っていれば, 仮のモデルで短く学び, 評価の表 (見込みの利益が今の値段より小さくならず, 弾力性が負), 商品ごとの選んだ値段の表 (選んだ割合が上限を超えず, 弾力性の大きい種類ほど下げる), 値段の決め方の成果物, `task.yaml` を見る. 商品の id と原価の列の無い表で, 行ごとに選び原価の欄が空になることも見る. 仮のモデルでは推論パッケージを作らないことも見る. ML-ModelControl と ML-Inference も入っていれば, 列の数に合わせた `tabular_price` の定義で学び, 実験の中に値段の推論パッケージができ, 推論パッケージの既定の判断が値段の判断 `{type: price, candidates, max_change}` になることと, 出力 `units` の無い定義が出力先を作る前に止まることを見る. 商品の id の無い表 (行ごとに選び, 全てのキーが 1 つの分割の 1 行) でも同じ定義で学び, 推論パッケージの選んだ値段が `price_choices.csv` と合う (一致の割合 1) ことを見る. 損の差の表は, 仮のモデルで学んだ実験で, `price_choices.csv` と書き出した表から同じ数え方で数え直した値と合い, 列が評価の列の名前の表にあり, 判定が損の差の表で決まることを見る. 商品の id の無い表では, 理由を書いた灰になることを見る (CI の `train` のジョブで動かす)

### 需要の予測と発注の雛形 (「予測する」の役割で, 予測期間の需要)

需要の予測と発注は, ML-EDA の需要の記録の表 (バージョン 1 の `task: demand`. 2 節) を読み, 発注を決める日の行ごとに予測期間の需要を学ぶ水準の分位点で予測する 1 つのモデルを学び, 水準 τ の分位点から在庫の数を引いて, 0 から上限の間の整数で発注の数を決め, 全ての分割の発注を決める日の行ごとの発注の数, 評価, 推論の段階が読む成果物を実験に残す雛形を書き出す. ファイルの並びは価格の最適化と同じ (`problem.yaml`, `README.md`, `configs/`, `train.py`). 学習の loss は ML-Found の `PinballLoss`, 評価は ML-Found の `pinball_loss` と `order_cost` (ML-Found の docs/DESIGN.md の 14 節の「需要の予測と発注の pinball loss と見込みのコスト」). 成果物の名前と形は ML-Inference の約束 (ML-Inference の docs/DESIGN.md の「需要の推論パッケージ」の「実験の成果物」) で, 雛形はその形で書く.

- **書き出せる条件**: 出力の形が分布 (`distribution`), 入れたデータが表 (価格の最適化と同じ. 入れていなくてもよい). 最良を選ぶ指標は `loss` か `mae`
- **データ**: config の `data.dataset` は `outputs/dataset`. 入れた表は `data/` にコピーし, その場所を config の `data.source` に書く (入れていなければ null). README でデータの分析の段階の「この問題から始める」か ML-EDA の `export_dataset` で `recipe_from` の雛形を書き出す案内と, ML-EDA の `describe_demand` で商品ごとの記録の日数, 欠損の日と在庫が 0 の日を確かめる案内をする. 学習のスクリプトは `load_dataset` で読み, タスクが `demand` でないか説明に `demand` が無ければ止め, 学習に使う列を `arrays` で float32 の配列にし (数でない列か欠損値があれば, 書き出し直すよう案内して止まる), 予測期間の需要を説明の `demand.target` の列 (float64. 全て欠損した分割は正解無し), 前の期間の合計を `Dataset.previous`, 在庫の数を `Dataset.stock` (在庫の数の列が無ければ None), 商品の id を説明の `demand.product` の列 (文字), 発注を決める日を説明の `demand.date` の列 (`YYYY-MM-DD`) で読む. 学習用か検証用の分割に需要の分かる行が無ければ止める. 商品の id か日付の列が `DEMAND_ASSIGNED` の名前なら止める
- **学ぶ水準**: config の `demand.levels` (受け渡しの `demand.levels`. 小さい順で 0.5 と水準 τ を含み, 同じ水準は 1 つ. 5 節の「学ぶ水準」). 学習のスクリプトは, 水準が 0 より大きく 1 より小さい数の小さい順の重ならない並びで 0.5 を含むことを確かめ, 違えば止める. config の損を書き換えて τ が水準に無くなった場合は止めずに, 隣の 2 つの水準の分位点を直線で補う (範囲の外は端の水準) ことを `train.log` の警告に書く (ML-Inference の発注の判断と同じ補い方)
- **モデル**: config の `model.spec` は `models/model.yaml`. 定義の入力は行 `x` ((件数, 学習に使う列の数) の float32) の 1 つで, 出力に水準の小さい順の分位点 `quantiles` ((件数, 学ぶ水準の数)) がある (ML-ModelControl の同梱の例 `tabular_demand` の入力の幅を列の数に, `demand2` の出力の幅を水準の数に合わせて使える. 出力が 1 つの定義はテンソルを返すので, そのまま `quantiles` として読む). 入力の名前, 出力, 入力の形の最後の次元の大きさを `validate` の後に確かめ, 続けて外部の重みを読まずに組み立てたモデルに 0 の行を 2 件渡し, 出力が (2, 学ぶ水準の数) でなければ, エラーを並べて出力先を作る前に止める. 定義が無ければ仮のモデル (`PlaceholderModel`. 全結合の層と, 最も小さい水準の値と隣どうしの差の softplus を前から足す `tabular_demand` と同じ形で, 隠れ層の幅は `model.width` (既定 16). 最後の層の偏りで, 初めの分位点を学習用の行の需要の平均の半分から 1.5 倍に並べる. 目印 `TODO`) で学習し, 書き出し先に定義が無ければ `model.placeholder: true` を書く
- **学習**: 出力 `quantiles` は予測期間の需要のまま. 学習の loss (`loss`) は ML-Found の `PinballLoss(水準)` (水準ごとと行の pinball loss の平均. loss を自分で書かずに使い, 評価の `pinball_loss` と数え方をそろえる). 学習の前に, 定義から組み立てたモデルでも仮のモデルでも, 偏りのある最後の全結合の層 (`nn.Linear`) の偏りに同じ値を足して, 学習用の行 (多ければ 4096 行ほどに間引く) での全ての水準の分位点の予測の平均を学習用の行の予測期間の需要の平均 (0 なら 1)に合わせる (足す値は倍にしながら平均が目安をまたぐ幅を探し, 二分法で寄せる. 雛形の出力の作りに依らず, 偏りで予測が増える向きに動けば合う). 合わせられなければ (偏りのある全結合の層が無いか, 偏りを動かしても平均が目安をまたがない) 偏りは変えず, `train.log` に通知して学ぶ. 検証のたびに `Trainer` を継承した `on_epoch_end` で, 検証用の全ての行の 0.5 の分位点の MAE `mae` と pinball loss `pinball_loss` (ML-Found の `pinball_loss` の `mean`) を返す (`valid/mae`, `valid/pinball_loss`). 予測は float64 にし, 負の値は 0 に切り, 行ごとに小さい順に並べ直す (ML-Inference の需要の推論パッケージと同じ読み方. 発注の数と評価はこの値で数える). 予測に数でない値があれば止める
- **発注の数の決め方**: 分割ごとに, 発注を決める日の行の分位点から水準 τ = `shortage_cost` / (`shortage_cost` + `holding_cost`) (10 進の表記どおりに求めた値) の分位点 (学んだ水準にあればその分位点, 隣の 2 つの水準の間は直線で補い, 範囲の外は端の水準) を求め, 在庫の数 (在庫の数の列が無ければ 0) を引いた数の切り捨てと切り上げ (0 より下は 0) のうち見込みの損の小さい方 (同じなら少ない方) を選び, 上限を整数に切り捨てた数で切る. 見込みの損は, 分位点を水準の間は直線で, 0 から最も小さい水準と最も大きい水準から 1 は端の値で平らにつないだ分位点の関数で決まる需要の分布での, 売れる数 (在庫の数 + 発注の数) の損の期待値で, 区間を売れる数の点で分けた台形で数える. 上限で切った行に目印 (`capped`) を付ける. 前の期間と同じ数を発注する比べる相手は, 前の期間の合計から在庫の数を引いて四捨五入し, 0 から上限の間に収めた数. どれも ML-Inference の発注の判断と同じ式 (推論パッケージの作成が元の表で同じ発注の数になることを確かめる). 発注の数は学習した後の重みで決める
- **評価**: 検証用とテスト用の分割ごとに, `evaluations/demand_<分割>.json` に 1 行 (`rows` 行の数, `products` 商品の数, `mae` 0.5 の分位点の MAE (需要の単位), `pinball_loss` pinball loss の平均 (ML-Found の `pinball_loss` の `mean`), `order_cost` 選んだ発注の数での実際の損の和, `order_cost_baseline` 前の期間と同じ数の発注での損の和, `order_cost_diff` その差 (`order_cost` − `order_cost_baseline`), `order_cost_ratio` その比 (前の期間の損の和が 0 なら空), `capped` 上限で切った行の数, `level` 水準 τ, `max_order` 上限. 比べる相手の名前 `baseline` は「前の期間と同じ数を発注する場合」. 学習・評価の段階は, 下の損の差の表で判定する (損の差の表があれば, 10 節の「損の差で判定する」で全体の判定を決める)) と, 水準ごとの pinball loss の表 `evaluations/demand_levels_<分割>.json` (ML-Found の `pinball_loss` の `levels`. 列 `level` と `loss`) を書く. 損は ML-Found の `order_cost` に, 予測期間の実際の需要と売れる数 (在庫の数 + 発注の数. 比べる相手も在庫の数 + 前の期間と同じ数の発注) を渡して数える (在庫を含めた売れる数が需要に足りるかで, 足りない数と余った数が決まるため). 予測期間の合計の分からない分割 (`unlabeled`) は評価しない. 評価の説明に, 予測期間の日数, 学んだ水準, τ, 損と上限, 評価した重みを書く. 比べる相手の 2 列 (`order_cost_baseline`, `order_cost_diff`) は, 10 節の差の表と同じ名前にする. 前の期間と同じ数の発注と比べた値は, この 1 組だけを書く. 向きは `mae`, `pinball_loss`, `order_cost`, `order_cost_baseline`, `order_cost_diff`, `order_cost_ratio` が全て `lower`. ML-Inference の需要の推論パッケージは, `level` と `max_order` 以外の値を `demand.evaluations` にコピーする. このとき `order_cost_baseline` は `baseline_cost` に, `order_cost_diff` の符号を逆にした値は `order_cost_saving` に読み替える
- **損の差の表**: 検証用とテスト用の分割ごとに, 損の差の表 `evaluations/decision_<分割>.json` (10 節の「損の差で判定する」) を書く. 予測期間の合計の分からない分割は書かない. 1 行目の相手は前の期間と同じ数を発注する場合 (`BASELINE_NAME`. 損は評価の `order_cost_baseline` と同じ行ごとの損). 2 行目の相手は常に学習用の需要の τ の分位点を答える場合 (学習用の分割の予測期間の合計の τ の分位点から在庫の数を引き, 前の期間と同じ数の発注と同じく四捨五入して 0 から上限の間に収めた数を発注する. 名前は「常に学習用データの需要の <τ の百分率>% 分位点 (<値>) を答える場合」. 学習用の需要が分からなければ置かない). モデルの損は評価の `order_cost` と同じ行ごとの損. `better` は `lower`, 数え方は書かない (行)
- **成果物**: 実験のディレクトリに, 発注を決める日の行ごとの発注の数の表 `demand_orders.csv` (商品の id の列 (文字), 日付の列 (`YYYY-MM-DD`. 発注を決める日), 分割 `split`, 在庫の数 `stock` (在庫の数の列が無ければ空), τ の分位点 `quantile`, 発注の数 `order`, 前の期間の合計 `previous`, 予測期間の合計 `demand` (分からない行は空). 分割の順, 分割の中はデータセットの行の順. `unlabeled` も含む) と, 需要の決め方 `demand_estimator.json` と, データセットの当てはめた値を含むレシピのコピー `demand_recipe.yaml` を書く. `demand_estimator.json` のキーは次のとおり (名前と形は ML-Inference の docs/DESIGN.md の「需要の推論パッケージ」の「実験の成果物」で決まり, バージョンはそこのバージョンに従う)

| キー | 中身 |
| --- | --- |
| `format_version` | 成果物のバージョン (1) |
| `recipe` | 前処理のレシピのコピーのファイルの名前 (`demand_recipe.yaml`. 実験のディレクトリから) |
| `orders` | 発注の数の表のファイルの名前 (`demand_orders.csv`) |
| `features` | 学習に使う列 (データセットの `features` の順. 前処理の後の列) |
| `product`, `date`, `units`, `stock`, `id` | 商品の id, 日付, 日ごとの販売数, 在庫の数 (無ければ null), 行の id の列の名前 (データセットの説明の `demand`) |
| `horizon`, `interval` | 予測期間の日数と, 発注を決める日の間隔の日数 (データセットの説明の `demand`) |
| `levels` | 学んだ水準 (小さい順. モデルの出力の列の順) |
| `shortage_cost`, `holding_cost`, `max_order` | 発注の判断の損と上限 (config の `order`) |
| `model` | モデルの入力と出力の名前 (`{input: x, quantiles: quantiles}`) |
| `train` | 学習用の分割の `rows` 行の数, `products` 商品の数, `demand_mean` 予測期間の合計の平均 (データセットの説明の `demand.splits.train`) |

- **推論**: 成果物を書いた後に, ML-Inference の `make_demand_bundle(<実験>/inference, <実験>, name=<実験の名前>, data=<元の表>, options=<読み方>)` で需要の推論パッケージ (バージョン 14) を実験の中の `inference/` に作る. 元の表と読み方は価格の最適化の雛形と同じ (config の `data.source` と, 問題の設定の手元のデータの読み方). 元の表が無ければ渡さずに作り, 発注の数を比べないことを `train.log` に書く. 推論パッケージの作成は元の日ごとの記録で, 実験の発注の数の表と同じ商品と日の行の発注の数を推論パッケージで決め, 実験の発注の数と比べる (`demand.check` の比べた行の数, 一致の割合, τ の分位点の差の最大を `train.log` に書く. 一致が 99 % より低いと推論パッケージの注意に出る). 仮のモデル (`PlaceholderModel`) で学習した実験と, 定義を実験にコピーできなかった実験は, 推論パッケージを作らない理由を `train.log` に書く. 成果物か定義が ML-Inference の約束に合わない場合は, ML-Inference のエラーメッセージを警告に残して学習の結果は残す. 推論の段階に渡す意思決定は発注の判断 `{type: order, shortage_cost: <品切れの損>, holding_cost: <売れ残りの損>, max_order: <上限>}` (10 節. 推論パッケージの既定の判断も同じ). 推論の段階は新しい日ごとの記録の商品ごとに最も遅い日を発注を決める日とする
- **task.yaml**: `role: predict`, `output: distribution`, 予測するもの (`what`) と作り方 (`method`)
- **必要な機能**: `requires` は `eda`, `modelcontrol`, `inference` と受け渡しの `requires` (価格の最適化の雛形と同じ). README の入れるものにも同じものを書く
- **実験の名前**: 既定は `<日ごとの販売数の列>_demand`
- **既定の大きさ**: config は `trainer.epochs` 100, `data.batch_size` 128, 学習率 0.01 (pinball loss の傾きは需要の大きさに依らないので, 需要の単位の出力を短い学習で届かせるため, 他の雛形より大きい) と, 最良を選ぶ指標が 10 エポック続けて良くならなければ止める Early Stopping (`trainer.early_stopping`)
- **受け渡し**: 10 節の「需要の予測と発注」. config の `order` は推論の発注の判断の `shortage_cost`, `holding_cost`, `max_order` (損得と制約に直すところが残り, 意思決定の既定値を付けない書き出しでは null. 学習のスクリプトは null を案内して止まる). config の `demand.levels` は受け渡しの学ぶ水準
- 表を入れない書き出しで, ファイル, config, README とスクリプトが Python として読め 79 文字以内であることと, データセットが無ければ書き出しを案内して止まることを確かめる. 商品ごとに曜日と水準の違う合成の日ごとの販売数の表を `recipe_from` の雛形で ML-EDA の `export_dataset` で書き出し, PyTorch, ML-EDA と ML-Found が入っていれば, 仮のモデルで短く学び, 評価の表 (0.5 の分位点の誤差, pinball loss, 発注の損と, 前の期間と同じ数の発注の損の比べ, 水準ごとの pinball loss. 損の差の表の 2 つの相手と, 損の差の表での判定), 発注の数の表 (発注の数が 0 から上限の間の整数), 需要の決め方の成果物, `task.yaml` を見る. 品切れの損と売れ残りの損が同じ (τ = 0.5) で在庫の数の列の無い問題の設定で, 学ぶ水準の重なりが 1 つにまとまり, 在庫の欄が空になり, 小さな上限で切った行が出ることも見る. 仮のモデルでは推論パッケージを作らないことも見る. ML-ModelControl と ML-Inference も入っていれば, 列の数と水準の数に合わせた `tabular_demand` の定義で学び, 実験の中に需要の推論パッケージができ, 推論パッケージの既定の判断が発注の判断 `{type: order, shortage_cost, holding_cost, max_order}` で, 元の表での発注の数が実験の発注の数と合い (一致の割合 1), 推論パッケージの発注の数が 0 から上限の間に収まることと, 出力の幅が水準の数と違う定義が出力先を作る前に止まることを見る (CI の `train` のジョブで動かす)

### 方策の雛形 (「効果を見積もる」の役割で, 方策)

効果の見積もりで強化学習 (`autonomous: true`) の役割は, Gymnasium の形の環境で ML-Found の強化学習で方策を学び, 問題の設定の安全上の制約と一緒に方策パッケージに書き出して, 安全上の制約を当てたまま環境で確かめる雛形を書き出す. ファイルは `problem.yaml`, `README.md`, `configs/`, `train.py` と, 方策の頭に価値の関数を足すモデルの `model.py` と, 環境の登録名を答えていなければ自作の環境の雛形 `env.py`.

- **書き出せる条件**: 集め方が今ある記録 (`log`) でない (答えていなくてもよい. 雛形は環境で行動を試して学ぶので, 記録から方策を学ぶ雛形は無い), 最良を選ぶ指標が `reward` か `loss` (`qini` はエラー. ML-Found の強化学習は評価のエピソードの報酬の和の平均を `valid/reward` に, その符号を反転した値を `valid/loss` に記録するので, `reward` の `max` か `loss` の `min` で最も報酬の大きい方策を選ぶ. その他の指標も書き出す). 方策でない今ある記録からの効果の見積もりは上の「効果の見積もりの雛形」
- **環境**: 環境の登録名 (`env_id`) を答えていれば config の `env.id` に書き, 学習のスクリプトは ML-Found の `make_env` で作る. 答えていなければ `env.id` は `null` で, `env.py` の `ProjectEnv` (Gymnasium の `Env` を継承した小さな環境. 台の上の点を 0 に寄せる. 台の端に近い歩で問題の設定の違反の信号 (`safety_key`) を `info` に入れる. 目印 `TODO`) を使う. 観測と行動の空間の大きさは, 問題の設定の安全上の制約の答えに合わせる (config の `guards` の要素の数と空間が食い違って, 書き出したまま学習の前に止まらないように). 観測は止める条件の要素の数 (答えに観測の範囲が無ければ 2) で, 初めの 2 つが位置と速さ, 残りは 0. 行動は, 行動の範囲に「選んでよい行動の番号」があれば番号で選ぶ行動 (番号の数は 3 と, 答えの最も大きい番号に 1 を足した数の大きい方), 「行動の下限」か「行動の上限」があれば, その要素の数の連続の行動 (空間の範囲は制限なし. 範囲は `guards` で絞る), どちらも無ければ 3 つの番号. 押す向きは, 番号で選ぶ行動は真ん中の番号からの差を -1 から 1 にした値, 連続の行動は要素の平均を -1 から 1 に収めた値. 雛形の報酬は, 台の上にいる歩は中心に近いほど大きい正の値 (0.5 から 1), 台から落ちたら大きな負の値 (-10) で終える (1 歩ごとの報酬が負だと早く落ちるのが学ばれるため). 雛形は動くことを確かめるためのもので, 利用者が課題の環境 (自作のシミュレータ, 実機とのつなぎ) に書き換える. 学習用, 検証用, 安全上の制約を付けた評価用の環境は別に作る. 1 エピソードのステップ数の上限は `env.max_episode_steps` (`null` は環境の上限)
- **必要な機能**: `requires` は `rl` (Gymnasium), `modelcontrol` (方策ヘッドを定義から組み立てる. README の入れるものにも書く) と, 受け渡しの `requires` (シミュレータの `mujoco` など). 集め方を答えていなくても `rl` を書く. 他の段階のライブラリ (ML-EDA, ML-Inference) は読まない. `modelcontrol` は定義を確かめる前に `require` で確かめ, 足りなければ入れ方を示して止める
- **モデル**: 方策ヘッド (観測から, 番号で選ぶ行動はスコア, 連続の行動は平均) は, 他の雛形と同じく ML-ModelControl の定義 (config の `model.spec`. 既定は `models/policy.yaml`. ML-CreateArchitecture で組む) から, ML-Found が実験にコピーした定義 (`Experiment.model_spec_path`) で組み立てる. 定義が無ければ, `train.py` が `start_experiment` の前に観測と行動の空間と `model.hidden_dim` から既定の定義 (全結合と `Tanh` を 2 段と, 行動の数の全結合. 入力 `observation`, 出力 `action`) を書く (大きさは環境を作るまで分からないので, 書き出すときには置かない). 既にある定義は書き直さない (消すと次の学習で既定の定義を書き直す). 定義は出力先を作る前に確かめ, ML-ModelControl の `validate` のエラー, 入力か出力が 1 つでない (方策パッケージの読む側の決まり), (1, 観測の次元数) の観測を入れられない (入力の形を直す案内を添える), 出力が (1, 行動の数) でない場合は「定義にエラーがあります」と, 直す場所 (README の「次にすること」の 3. モデルの作成・選定の段階で開いて直すか, ファイルを消す) とエラーメッセージを示して止める. `model.py` の `PolicyNet` は組み立てた方策の頭 (`actor`) を受け取り, `forward` はその出力を返し, 学習だけに使う価値の関数 `value` (方策の頭と重みを分けた隠れ層 2 つ. 目印 `TODO`) と, 連続の行動の `log_std` を足す (ML-Found の強化学習のモデルの決まり). config の `model.spec` が空なら, 出力先を作る前に「config の model.spec に定義の場所を書いてください (既定は models/policy.yaml)」で止める. `model.hidden_dim` は価値の関数と既定の定義を書くときの大きさで, 定義を書いた後に変えても方策の頭の大きさは変わらない. 定義は最初の学習で書くので, config に `model.placeholder: true` (定義のファイルが無くても学習できることの目印. ファイルの組の雛形と同じく ML-Dashboard の学習の準備が読み, `train.py` は読まない) を常に書く
- **キーの違うチェックポイント**: `PolicyNet` のキーが今の形と違うチェックポイント (`fc1` などのキー) は読めない. 学習し直す
- **学習**: ML-Found の `RolloutLoader` (学習用. `rollout` のエピソードの数, 更新ごとのエピソードの数, 割引率, 探索) と `EvaluationLoader` (検証用. 別の種 `env.valid_seed` のエピソード) と, config の `algorithm` (`auto` は番号で選ぶ行動なら `reinforce` の `ReinforceStep`, 連続の行動なら `actor_critic` の `ActorCriticStep`. 連続の行動は価値の関数で利得を見積もる方が安定しやすいため. 書けば固定できる) で学ぶ. 行動の空間は, 形が () で 0 から始まる `Discrete` と, 1 次元の `Box` だけ (ML-Found の強化学習の `action_kind` と同じ決まりに, `PolicyNet` が要素の数を読む 1 次元を足したもの. 形が () の `Box` は (1,) にする), 観測の空間は 1 次元の `Box` だけ (`PolicyNet` は観測を要素の並びとして受け取る. 他は Gymnasium の `FlattenObservation` などで平らにする). 空間は安全上の制約より先に, `start_experiment` の前に確かめ, 扱えなければ「環境の空間を扱えません」で止める (扱えない空間を安全上の制約のエラーと取り違えず, 型の例外で落ちないように). 違反の信号の名前は config の `safety_key` (受け渡しの値). 監視は受け渡しの監視する指標と向き (`reward` なら `valid/reward` と `max`, `loss` なら `valid/loss` と `min`. config のコメントと README に指標の意味と向きを書く) で, 報酬が上限で並んだ場合のために `trainer.monitor_tiebreak: train/reward` (`max`) を書く (ML-Found の勧め)
- **安全上の制約**: config の `guards` は ML-Found の `make_guards` の引数 (`action_low`, `action_high`, `allowed_actions`, `observation_low`, `observation_high`, `fallback`, `fallback_action`). 行動の範囲と止める条件は, 答えの数の並び (5 の節の形) をそのまま値にし, 答えに無い名前は `null` (制限なし) にする. 答えの文 (`#` の説明の行も) をコメントで添える. 外れたときの動きは答えのまま. 決めた行動は, 数, 数の並び, 数か `,` 区切りの数として読める文ならその値にする. 他の文 (「アームを元の位置に戻す」など) は, どの番号や値に当たるかを雛形が決められないので, 外れたときの動きを `stop` (止める), `fallback_action` を `null` にして書き出し, 答えの文と, 番号か値を書いて `action` に戻す直し方をコメントと README に書く (答えの文を別の行動に読み替えると答えの意味が黙って変わり, `null` の `action` のままでは番号で選ぶ行動で学習の前に止まるため). 決めた行動が空 (`null`) の `action` は, 連続の行動なら ML-Found のとおり 0 の行動にし, 番号で選ぶ行動なら, 空間の分かる学習のスクリプトが `stop` にして書き出す (書き出すときには空間が分からないため). 外れたときの動きが問題の設定の答え (学習のスクリプトの `FALLBACK`) と違えば, `train.log` に警告を出し, ガードレール指標の表の説明にも書く (動きは画面の名前で出す). 決めた行動が空なら, 番号を書くだけの直し方を出す. 答えと同じ動きのときは通知しないので, config を手で `action` に変えて決めた行動を空にした場合は, 番号で選ぶ行動なら黙って `stop` になる. 環境と安全上の制約は `start_experiment` の前に作り, Gymnasium が足りなければ入れ方, 安全上の制約がエラーなら「config の guards を直してください」と直し方 (要素の数を空間に合わせ, 決めた行動を選んでよい行動から選ぶ) を示して, 出力先を作る前に止める. 学習の方法の名前 (`auto`, `reinforce`, `actor_critic`) も先に確かめる. 承認する人と安全上の制約の文の改行は, config のコメント, README の箇条, 学習のスクリプトの `APPROVER` (推論パッケージの `metadata.approver`) では空白にする (YAML の行と箇条が崩れないように). 安全上の制約のエラー (`make_guards` のエラー) だけを「config の guards を直してください」で, 扱えない行動の空間は「環境の空間を扱えません」で, 別々に案内する
- **安全上の制約の数が無いとき**: config を手で直して, 範囲の項目 (`action_low`, `action_high`, `allowed_actions`, `observation_low`, `observation_high`) の要素が全て `null` のままなら, 範囲の安全上の制約が入っていない. 止めずに学習して書き出す (安全上の制約を数にする前でも, 学習と推論パッケージを確かめられるように) が, `train.log` に警告を出し, 推論パッケージの `metadata` の `guards_set` を `false` に, ガードレール指標の表の説明にもそう書く. `metadata.guards_text` には問題の設定の安全上の制約の文 (`action_limits`, `stop`) を残す (数にする元が推論パッケージから分かるように)
- **方策パッケージと安全上の制約を付けた評価**: 学習した後の重み (最良のモデルに戻した場合は最良のエポック) で, 実験の中の `policy/` に ML-Found の `export_policy` で書き出す. `metadata` は `env_id` (登録名. 自作の環境では `null` にし, `entry_point` に `env:ProjectEnv`. 登録名の形に見えて `make_env` で読めない値を `env_id` に書かないため), `algorithm`, `epoch`, `model` (`spec`. 推論パッケージにコピーした定義の場所 `model.yaml`), `approver` (方策を使ってよいかと安全上の制約の範囲を決める人), `guards_set`, `guards_text`. 書き出すのは方策の頭 (`PolicyNet.actor`) だけなので, `policy.pt` の重みの名前は定義から組み立てたモデルと同じで, 価値の関数と `log_std` は入らない. 書き出した後に, 実験にコピーした定義を推論パッケージの `model.yaml` にコピーする. 書き出した推論パッケージを, コピーした定義から組み立てた新しいモデル (`build_model(..., load_weights=False)`) に読み直し (`load_policy`), `evaluate_policy` で安全上の制約を当てたまま別の種 (`evaluation.guarded_seed`) のエピソードを動かし, ガードレール指標の表 (`evaluations/guarded_episodes.json`. `guard: true`, 分割の名前は `environment`, 1 行が 1 エピソードで安全上の制約の文を添える. 列の向きは `reward` が `higher`, `fallback`, `stop`, `handover` が `lower`) に書き, 要約を `train.log` に書く. 終えたら 3 つの環境を閉じる. ML-Inference の `load_policy` (と ML-Provide の画面) は, モデルを渡さずに `metadata.model.spec` の定義から組み立て (名前からコードを読まない), 同じ安全上の制約の行動を返す. 実機での実行はツールの外で, README にそう書く
- **task.yaml**: `role: effect`, `output: action`, 正解の種類は `reward`, 出どころは `environment` (名前は環境の登録名か `env:ProjectEnv`), 方策が出すもの (`what`) と作り方 (`method`)
- **実験の名前**: 既定は `<環境の登録名>_policy` (自作の環境は `env_policy`). `train.log` の初めの行は「方策が出すもの: <何を出すか>」と, 環境, 行動の空間, 学習の方法, 安全上の制約
- **受け渡し**: データの分析の値は列の予測でない役割と同じ空 (データの分析の段階を通らない), 推論の意思決定は `None`, 方策の安全上の制約は `policy`
- 雛形を書き出せることと config と README をテストで確かめる. PyTorch, ML-Found, Gymnasium が入っていれば, CartPole (番号で選ぶ行動. REINFORCE), Pendulum (連続の行動. Actor-Critic), 自作の環境の雛形の 3 つで, 少ないエピソードの config の差分だけを渡して (雛形は書き換えずに) 2 エポック学び, 方策パッケージ, ガードレール指標の表, `task.yaml` を見る. 決めた行動を文で答えた問題 (CartPole と, 連続の行動の範囲を答えた自作の環境) と, 決めた行動が空の CartPole も, 書き出したまま学び, 方策パッケージの外れたときの動きが `stop` で, `train.log` とガードレール指標の表の説明に答えと違うことが書かれるかを見る. 自作の環境の雛形の空間が安全上の制約の答えの大きさになるかも見る. 安全上の制約に数 (選んでよい行動と狭い止める条件) を書いた差分で, 安全上の制約を付けた評価に `clipped` と `fallback` が数えられ, `guards_set` が `true` になるかと, 知らない学習の方法と空間に合わない安全上の制約と, 方策の頭の定義のエラー (ノードと出力の無い定義, 出力が 2 つ, 出力が行動の数と違う, 観測を入れられない) が出力先を作る前に止まるかも見る. 既定の定義を書き, 推論パッケージに実験のコピーと同じ定義をコピーするかも見る. ML-Inference も入っていれば, 3 つの推論パッケージを ML-Inference の `read_policy_spec` と, モデルを渡さない `load_policy` で読み (余る重みが無い), ML-Found と同じ行動と安全上の制約の結果を返すかを見る (CI の `train` のジョブは Gymnasium と, ML-ModelControl と ML-Inference の main を入れる. 固定はしない)

## 12. 書き出し

- `save_problem(problem, path)` は `updated_at` を今にして YAML で書く (一時ファイルに書いてから置き換える)
- `load_problem(path)` は読んでバージョンを確認 (バージョンの無いファイルと, 知っているバージョンより新しいバージョンはエラー), バージョン 1 とバージョン 2 ならバージョン 3 に移して返す

## 13. 安全

- 問題の設定 (`problem.yaml`) は `yaml.safe_load` で読む. ネットワークは使わない
- リポジトリに置く問題のファイルは, `ml-studio/` の直下だけを読む (名前の区切りと `..` を断り, リンクは行き先がリポジトリの中のときだけ). `yaml.SafeLoader` にエイリアスを断る形を足して読み, 1 MB を超えるファイルは読まない. 読めない理由は日本語の固定の文で, ファイルの中身や PyYAML の英語の文は出さない
- 手元のデータのコピー先 (`attach_data` の `copy_to`) は絶対パスだけ. 元のディレクトリの中にはコピーしない. 空きを確かめ, 一時の名前にコピーしてから置き換える (途中で失敗しても前のコピーが残る. リンクは指す先をコピーする)
- コピーの片付け (`prune_copies`) は, `attach_data` が作ったコピーのディレクトリ (12 桁の 16 進の名前) だけを消す. 他のファイルとリンクの指す先は消さない
- 雛形の書き出し (`make_project`) は, 既にあるファイルを `overwrite` 無しでは上書きしない. 全てを確かめてから書く (途中で止まって一部だけが残らないように)
- 雛形の書き出しは, 雛形を組める確認の `error` が残っていれば, 「それでも書き出す」と指定しなければ (`accept_errors`) 書かない. 指定して書いた場合は README に一覧を残す. 雛形を組めない `error` があれば, 指定しても書かない
- 評価のファイルの読み方 (`verdict_files.py`) は, リンクを辿らず, 待たず, 大きさの上限を守る (上の「結果の良し悪しの判定」の「評価のファイルの読み方」)
- 指標の名前は英数字と `_ . @ -` だけ (学習の記録と曲線のファイルの名前になるため. `.` と `..` はエラー)

## 14. 課題の型への広げ方

機械学習の課題は, 1 件の分からない値を当てる「予測する」(分類, 回帰, 時系列の予測. 検出, 領域分け, 文字起こし, 3D の形のような構造のある出力と, 正解のほぼ無い異常の検知も) のほかに, 正解が 1 つに決まらない中身を「生成する」, 多くの候補を順に並べる「ランキング」(推薦, 検索), 正解の無いデータをまとめる「クラスタリング」(グループ分け), 行動の「効果を見積もる」(uplift, バンディット), 画像やセンサーの値から次の動作を決める「観測から動作を決める」(強化学習と模倣学習の方策) に分けられる. 正解の出どころ (列, 対のファイル, 自分自身, 今の処理の出力, 行動の結果, 介入の記録, 指示 (プロンプト)), 1 件の単位 (行, まとまり, 対, 要求と候補, 窓), 作り方 (ヘッドだけ学習, 微調整, 一から. どれも学習する) で, データの形と確認方法が変わる. 広げる順は, 約束 (ファイルの形のバージョン) を変えずに出せるもの → 約束のバージョンを上げるもの → 型ごとの通り道.

- 役割は, 課題から見た機械学習の最後の出力に付ける 6 つ (予測する, 生成する, ランキング, クラスタリング, 効果を見積もる, 観測から動作を決める). 今の時間のかかる処理を速くする「置き換え」は役割にせず, 正解の出どころ (今の処理の出力), ガードレール指標 (今と同じ結果), 元に戻す道で書く. 埋め込み (表す) は段の部品で, 役割にしない
- 1 つのファイルに課題は 1 つ. 役割は段ごとの並びで持つ (1 つの段に役割は 1 つ. ガードレール指標と成功の基準は課題に 1 つ)
- バージョン 2 は, 型に依らない 5 つの問いと, 役割と正解の種類ごとの指標の候補がある (上の「役割と, 型に依らない 5 つの問い」). ランキング, クラスタリング, 効果を見積もる役割の続く問いは最小限 (ランキングは反応の表の列と件数, クラスタリングはグループを作る列とグループの数と安定性の数え方まで). 雛形を書き出せるのは, 列の予測と, 予測する役割の画像の領域と点群と, 生成する役割の画像と表と, ランキング (学習する) と, クラスタリング (学習する) と, 効果を見積もる役割の方策と, 「予測する」の役割で正常の行が多い表の異常の検知 (オートエンコーダーか距離に基づく異常スコア) と, 効果の見積もりで無作為に配った記録からの効果の見積もり (T-learner か S-learner) と, 効果の見積もりで試しに値段を変えた記録からの価格の最適化と, 予測で商品ごとの日ごとの販売数の記録からの需要の予測と発注

### 軸, 枠, 部品

学習のプロジェクトの雛形は, 出力の形ごとの枠に, 作り方の部品と出力の形の部品を差したものとして扱う. 書き出せる組は, 型ごとの決め打ちでなく, この節の枠の表と, 部品の表 (作り方の部品, 出力の形の部品, 無い部品) から決まる. 作り方を 1 つ変えても枠は変わらないので, 「直して試す」で比べる値 (記録する指標の名前, 比べる相手, 推論パッケージの出力の形) が揃う. 部品が無い組では, どの枠のどの部品が無いかを示して止める.

書き出し方は 2 つある. 今の型 (`SKELETON_TYPES` の `column` から `policy` まで) は, 型ごとの雛形 (`skeleton.py` と `*_skeleton.py`) が, 出力の形の部品を中に作り込んで書き出す. 新しい「入力の種類 × 出力の形」の組は, 共通の骨に入力の側, 出力の部品, 作り方の部品を差して組み立てて書き出す (型 `assembly`. 下の「部品の組で組み立てる雛形」). 型ごとの雛形は, 出力の形を 1 つ通すたびに, 正解の読み方, loss, 評価, 推論の結果の形をまとめて一から書くことになるため, 新しい組には使わない.

表の値は, 問題の設定の値 (`questions.py` の `ROLES`, `OUTPUTS`, `TARGET_KINDS`, `METHODS`, `METRICS`) と, 書き出す型の名前 (`SKELETON_TYPES`) と, ML-Inference の出力の形 (`FORM_NAMES`) をそのまま使う. 新しい名前は作らない. 部品の組で組み立てる雛形のために足す名前 (型の名前 `assembly`, 1 件あたりの出力の形 `ITEM_SHAPES`, 出力の部品の識別子, 受け渡しの `assembly`) は, 下の「部品の組で組み立てる雛形」にそれぞれの理由を書く.

**軸**

| 軸 | 問題の設定の場所 | 値 | 枠と部品の決め方 |
| --- | --- | --- | --- |
| 役割 | `ml.parts.<番号>.role` | `ROLES` (`predict`, `generate`, `rank`, `group`, `effect`, `act`) | 枠を決める |
| 1 件の単位 | `ml.parts.<番号>.unit` | `UNITS` (`row`, `bundle`, `pair`, `query`, `collection`, `window`) | 枠も部品も決めない. 確認の文と要約に使う |
| 出力の形と正解の種類 | `ml.parts.<番号>.output`, `ml.parts.<番号>.target.kind` | `OUTPUTS`, `TARGET_KINDS` | 役割と合わせて枠を決め, 枠の中で出力の形の部品を決める |
| 作り方 | `ml.parts.<番号>.method` | `METHODS` (`scratch`, `head`, `partial`, `finetune`) | 作り方の部品を決める. 枠は変えない |
| 指標 | `ml.parts.<番号>.evaluation.metric` | `METRICS` | 枠と出力の形の部品に合う行を `METRICS` の `fits` で選ぶ (5 の節の「最良を選ぶ指標」). 記録する指標の名前は `METRICS` の値で, どの部品でも同じ |

**出力の形ごとの枠**

枠は, 役割と出力の形の組でまとめたもの. 今の型 (`skeleton_type`) は, どれか 1 つの枠に入る. 枠の名前には, その枠の主な型と同じ名前を使う (`column`, `items`, `generate`, `rank`, `group`). 枠の名前を型の名前と別に持つのは, 1 つの枠に 2 つ以上の型が入るため (`column` の枠には `anomaly` と `demand` も, `effect` の枠には `uplift` と `price` が入る). 表の「枠」と「今の型」の列に同じ値があっても, 前者は枠, 後者は型を指す.

受ける入力の種類は, 枠が受けるデータの中身 (5 の節の「入力の種類」. `table` は表と時系列). 条件の入力は, 出力を作るときに渡す文, 画像, 表の列のこと. モデルの入力 (ML-ModelControl の定義の `inputs`) とは別で, 条件の入力もモデルの入力の 1 つとして渡す.

| 枠 | 役割 | 出力の形 | 正解の種類 | 今の型 | 受ける入力の種類 | 条件の入力 |
| --- | --- | --- | --- | --- | --- | --- |
| `column` (列の予測) | `predict` | `class`, `value`, `distribution`, `position` | `column`, `anomaly`, `demand` | `column`, `anomaly`, `demand` | `column` は `table`, `image`, `text`, `audio`, `pointcloud`. `anomaly` と `demand` は `table`. 画像と文を一緒に受ける入力は無い (下の「無い部品」) | 受けない |
| `items` (画素と点群の出力) | `predict` | `region`, `shape` | `mask`, `point_cloud` | `items` | ファイルの組のデータセット (画像と領域, 多視点の撮影と点群) | 受けない |
| `generate` (生成) | `generate` | `image`, `table`, `text` | `image`, `table`, `text` | `generate`, `table` | `image` (`generate`), `table` (`table`). 出力の部品「文」は役割 `predict` で `audio` (型 `assembly`) | 受ける. 条件の無い生成は, 条件の入力が空の場合として扱う. `generate` はデータセットのクラスの目的の値を条件の入力 `cond` として読む. `table` はまだ読まない |
| `rank` (ランキング) | `rank` | `ranking` | (問わない) | `rank` | `table` (反応の表) | 受けない |
| `group` (クラスタリング) | `group` | `cluster` | (問わない) | `group` | `table` | 受けない |
| `effect` (効果の見積もり) | `effect` | `effect` | (問わない) | `uplift`, `price` | `table` (行動した記録) | 受けない |
| `act` (観測から動作を決める) | `act` | `action` | `action` | `policy` (今は役割が `effect` で, 自分で行動を選ぶと答えた問題で選ばれる. 役割 `act` の問題は, 無い部品で止まる) | 環境の観測. 画像と指示の文を一緒に受ける入力は無い (下の「無い部品」) | 受けない |

- モデルの入力は, 雛形が名前を決め打ちせず, データの組み立てで決めた入力から引く. 今は, 名前を決めた型 (11 の節の「雛形の約束」の表) のモデルの入力の名前が雛形に決め打ちしてある
- ランキングの枠のモデルの入力は, ユーザーとアイテムの番号に加え, それぞれの特徴 (列, 写真, 文) も受ける. 今の型は番号の 2 つだけを読む
- 方策 (強化学習) の型 `policy` の枠は `act` にする. 文献では, 方策は観測から行動を決めるもので, 行動の効果を見積もるもの (uplift) とは出力が違う. 役割の選択肢の説明 (「観測から動作を決める」の強化学習と模倣学習) とも合う. 今の雛形は, 役割が `effect` で方策と答えた問題 (`is_policy_part`) で選ばれ, `task.yaml` には `role: effect`, `output: action` を書く. そのため `effect` の枠には, 方策でない効果の見積もりの型だけを入れる
- 画像と指示の文から動作や位置を決める課題 (VLM の課題) は, 動作の列を出すなら `act` の枠, つかむ位置や置く位置の座標を出すなら `column` の枠に入る. どちらも, 画像と文を一緒に受ける入力と, VLM の重みを読む部品が要る

**枠に差せる部品**

部品は, 作り方の部品と出力の形の部品の 2 種類.

作り方の部品は, 学習するパラメータの範囲と初期値を受け持つ (一から学ぶか, 既製の重みを元に学ぶか). 既製のモデルをエンコーダとして組み込んで大きなモデルを学ぶ場合も, この部品で作る. 既製のモデルを使う作り方は, 全て作り方の部品で作る.

| 部品 | 作り方 | 差せる今の型 | 中身 |
| --- | --- | --- | --- |
| 一から学ぶ | `scratch` | 全ての型 | モデルの定義 (ML-ModelControl の `model.yaml`) の全てのパラメータを初めから学ぶ |
| 既製の重みを元に学ぶ (`BASED_STEP`) | `head`, `partial`, `finetune` | `column`, `assembly` | モデルの定義から既製の重みを読むノードを探し, 作り方に合わせて学習する範囲 (`requires_grad`) と学習率を決める (11 の節の「既製の重みを元に学ぶ作り方」). 他の型に差すと `project_error` が止める |

部品の組で組み立てる雛形 (型 `assembly`) には, 2 つの作り方の部品をどちらも差せる. 既製の重みを元に学ぶ部品は, そこでは微調整の前のモデルを比べる相手にすることも受け持つ (下の「作り方の部品と, 微調整の前のモデル」). 本体を止めて頭だけ学習したモデルを相手にすることは, 今の型の `column` と部品の組の両方で受け持つ (下の「本体を止めて頭だけ学習したモデル」). 上の表の「差せる今の型」は, 今の型ごとの雛形への差し方を書いたもの.

既製の重みを元に学ぶ部品では, 入力の種類とタスクの組ごとに, 既製の重みを読むノードを持つ同梱の例 (ML-ModelControl) を勧める (`handoff.py` の `BASED_COLUMN_MODEL_EXAMPLES`). 次の表に無い組も書き出せるが, 既製の重みを読むノードを自分で置かないと学習・評価の段階で止まる (下の「無い部品」).

| 入力の種類 | タスク | 勧める同梱の例 |
| --- | --- | --- |
| `image` | `classification` | `pretrained_image_classifier` |
| `image` | `regression` | `pretrained_image_regressor` |
| `text` | `classification` | `bert_classifier` |
| `audio` | `classification` | `pretrained_audio_classifier` |

出力の形の部品は, 枠の中で何を出すかと, 正解の読み方, 学習の loss を受け持つ.

| 部品 | 枠 | 出力の形 (問題の設定) | 正解の種類 | 今の型 |
| --- | --- | --- | --- | --- |
| クラス | `column` | `class` | `column` | `column` |
| 値 | `column` | `value` | `column` | `column` |
| 分布 (分位点) | `column` | `distribution` | `column` | `column` |
| 座標 | `column` | `position` | `column` | `column` |
| 異常スコア | `column` | `value` | `anomaly` | `anomaly` |
| 需要の分位点 | `column` | `distribution` | `demand` | `demand` |
| 領域 | `items` | `region` | `mask` | `items` |
| 点群 | `items` | `shape` | `point_cloud` | `items` |
| 画像のノイズの予測 | `generate` | `image` | `image` | `generate` |
| 表のノイズの予測 | `generate` | `table` | `table` | `table` |
| 文 | `generate` | `text` | `text` | `assembly` |
| 順位 (2 塔の点数) | `rank` | `ranking` | (問わない) | `rank` |
| グループ (埋め込み) | `group` | `cluster` | (問わない) | `group` |
| 行動ごとの差 | `effect` | `effect` | (問わない) | `uplift`, `price` |
| 行動 | `act` | `action` | `action` | `policy` |

**無い部品**

選択肢には出すが, 差せる部品がまだ無い組の表. 1 行が「足す先の枠 × 無い部品」. 「当たる答え」の列は, その部品が無いために止まる答えの組. 「止めるときの文」の `<…>` は, 答えの値や名前が入る所 (他は画面に出る文のまま).

| 足す先の枠 | 無い部品 | 当たる答え | 止めるときの文 | 今できる回り道 |
| --- | --- | --- | --- | --- |
| `act` | 役割 `act` で方策を学ぶ部品と, 動作の列の正解を読む部品 | 役割 `act` | 「役割が「<役割>」の雛形はまだありません。」(`UNWRITTEN`) | 座標の列を当てる回帰 (`column` の枠) か, 役割を `effect` にした方策の雛形 |
| `items` | 物体検出の箱を出す部品と, 箱の正解を読む部品 | 正解の種類か出力の形が `boxes` | 同上 | 箱の中を塗った領域で, 領域の部品 |
| `items` | 点ごとのクラスを出す部品と, その正解を読む部品 | 正解の種類が `point_labels` | 同上 | 1 点 1 行の表で, クラスの部品 (`column` の枠) |
| `column` | 画像や点群に付けた座標の正解を読む部品 | 正解の種類が `position` | 同上 | 座標の列を持つ表で, 値か座標の部品 |
| `generate` | 構造を持つファイルを読み書きする部品と, 要件を満たした割合を記録する部品 | 正解の種類か出力の形が `structured` (役割が `predict` でも) | 同上 | 生成物から決まる値の列で, クラスか値の部品 (`column` の枠) |
| `generate` | 3D の形 (点群) を作る部品 | 役割 `generate` で正解の種類が `point_cloud` | 同上 | 無い |
| `generate` | 文や画像を条件の入力にする部品と, 表の生成 (`table`) の条件の入力 | モデルの入力に, ノイズを加えた画像 (表なら行) と時刻以外を置いたモデルの定義 (画像の生成の `cond` を除く) | `check_model_contract` の「定義の入力を 2 つ (<入力の説明>) にしてください (今は <入力の名前>)」の `error`. コードの文で, モデルの作成・選定の段階は保存の前に止まる | 画像の生成で, 条件をクラスの目的変数にする |
| `generate` | 値 (`regression`) を条件にする部品 | 役割 `generate` で正解の種類が画像, レシピのタスクが `regression` | 止めない. 値は条件にせず条件の無い生成で学ぶことを, レシピの反映の `warning` と `train.log` で伝える. 条件を落とした行を 0 のベクトルで表すので, 値が 0 の行と区別できず, 条件が黙って効かなくなるため (「条件あり」を示す成分を足すなどの区別が要る) | クラスに分けた目的変数で, クラスを条件にする |
| `column` の枠の `anomaly` と `demand`, および `column` 以外の全ての枠 | 既製の重みを元に学ぶ部品 (特にランキングの頭だけ学習と微調整) | 作り方が `head`, `partial`, `finetune` で, 型が `column` でない | 「作り方が「<作り方>」の雛形を書き出せるのは、<差せる型>の場合だけです。」 | 作り方を `scratch` にする |
| `generate` | 文の生成を微調整する部品と, 音声でない入力から文を出す部品 | 役割 `generate` で正解の種類が `text` か `structured` (作り方によらない). 役割 `predict` で正解の種類が `text` で, 入力の種類が音声でない | `text` は「出力の形が文の雛形を書き出せるのは、役割が「予測する」で入れたデータが音声の場合だけです (今は…)。」(`assembly_reason`), `structured` は構造の行と同じ文で止まる | 無い |
| `column`, `act` | VLM (画像と指示の文を一緒に読む既製のモデル) の重みを読む部品と, 画像と文を一緒に受ける入力 | 入力の種類は 1 つしか決まらないので, 答えの組は無い | 止める文は無い (画像か文の片方の課題として書き出す) | 座標の列を当てる回帰 (`column` の枠) |
| `rank` | アイテムの中身 (列, 写真, 文) を読むモデルの入力 | モデルの入力にユーザーとアイテムの番号の他を置いたモデルの定義 | `check_model_contract` の「入力 <名前> は雛形が渡さないので除いてください」の `error` (コードの文) | 無い |
| `rank` | 学んだ埋め込みで検索する部品 (写真の埋め込みを学び直す検索) | 役割 `rank` で, 中身の埋め込みを学ぶ課題 | アイテムの中身の入力の行と同じ | 無い |

- `UNWRITTEN` の 5 つの値 (表の初めの 5 行) は, `project_error` が役割, 正解の種類, 出力の形の順に見て, 最初に当たった値の理由と回り道を示して止める (5 の節の「雛形の無い役割, 正解の種類, 出力の形」). 他の行は, 型ごとの書き出せる組の確認, 作り方の部品の確認, 雛形の約束の確認 (`check_model_contract`) で止まるか, 学習・評価の段階まで止まらない
- 部品を足したら, この表の行を消し, 枠に差せる部品の表に行を足す

**枠をまたいで揃える約束**

同じ枠では, 部品を差し替えても次の 3 つが揃う. 枠をまたいでも書き方は同じにする.

- 記録する指標の名前: 学習の記録と評価の表の名前は `METRICS` の値 (読み替えは `METRIC_ALIASES`) にする. 部品が名前を作らない. 作り方の部品を変えても, 記録する名前は変わらない
- 比べる相手の書き方: 比べる相手は `ml.parts.<番号>.baseline` の名前と, 今のやり方 (`action.current`) か今のやり方での指標の値 (`evaluation.current`) から作る. 評価の表は ML-Found の推奨の形 (`<指標>`, `<指標>_baseline`, `<指標>_diff`. 11 の節の「今のやり方との比べ」) で書く
- 推論パッケージの出力の形と 1 件の出力の大きさ: 出力の形は ML-Inference の `FORM_NAMES` の値で書く. 問題の設定の出力の形とは次の表で対応する. 1 件の出力の大きさは, 推論パッケージが入力 1 件に返す出力の大きさ

| 今の型 | 推論パッケージの出力の形 | 1 件の出力の大きさ |
| --- | --- | --- |
| `column` | `class`, `value`, `distribution`, `position` | `class` はクラスの数の確率, `value` は正解の列の数, `distribution` は水準の数, `position` は座標の列の数 |
| `anomaly` | `value` | 異常スコア 1 つ |
| `demand` | `distribution` | 学ぶ水準の数 |
| `items` | `mask` (問題の設定の `region`), `point_cloud` (問題の設定の `shape`) | `mask` は画素ごとのクラス (高さ × 幅), `point_cloud` は決まった数の点の座標 (点の数 × 3) |
| `generate` | `image` (ノイズだけの推論パッケージ) | 画像 1 枚 (チャンネル × 高さ × 幅) |
| `table` | `table` (ノイズだけの推論パッケージ) | 表の 1 行 |
| `rank` | `ranking` | ユーザー 1 人に, 上位の件数のアイテム |
| `group` | `cluster` | グループの番号 1 つ |
| `uplift` | `effect` | 行動ごとの差 1 つ |
| `price` | `effect` | 値段の候補ごとの販売数 |
| `policy` | `action` (方策パッケージ) | 観測 1 つに行動 1 つ (行動の数か次元の数) |

- `model_contract` (11 の節の「雛形の約束」) は, 約束のある型だけで, 今の入力と出力の約束に加えて, 枠の名前, 推論パッケージの出力の形, 1 件の出力の大きさも返す. 約束の無い型 (`column` と `items`) と, 距離に基づく異常スコア (`anomaly.score` が `distance`) の `anomaly` では `None` を返すので, これらの枠と出力の形は `frames.py` の `frame_of` と `BUNDLE_FORMS` から引く. モデルの作成・選定の段階は, 枠と出力の形をコピーして持たず, これらを読む

**部品の組で組み立てる雛形**

今の型に当たらない「入力の種類 × 出力の形」の組は, 共通の骨に, 入力の側, 出力の部品, 作り方の部品を差して学習のプロジェクトを書き出す. この組の型の名前は `assembly` で, `SKELETON_TYPES` に 1 つ足す. 名前を `parts` にしないのは, 問題の設定の `ml.parts`, `parts.py`, 段のつなぎの `parts` が段の意味で使い, 受け渡しにも役割の項目 `part` があって紛れるため. 組ごとに型の名前を足さないのは, 画面 (ML-Pathfinder) が型の名前で書き出すダイアログの説明を出し分けるためで, 組が増えるたびに出し分けが増えるのを避ける. 組の中身は型の名前でなく, 受け渡しの `assembly` (下の「今の型ごとの雛形との関係」) で読む. 書き出すファイルの並び (`problem.yaml`, `README.md`, `configs/`, `train.py`) は今の型と同じ.

`skeleton_type` は, 専用の型 (`policy` から `items` まで) を見た後, `column` に落とす前に, 出力の部品が名乗る組 (役割, 出力の形, 正解の種類, 入力の種類) に当たれば `assembly` を返す. 出力の部品が名乗る組は, `column` が受ける組と重ねない. 重ねると, 今は `column` で書き出す問題が `assembly` に変わるため.

4 つの受け持ちは次のとおり. 部品どうしは互いを見ず, 骨の決まった入口だけで受け渡す. 部品が互いを見ると, 組ごとにつなぐコードが要り, 組の数だけ書くことになるため.

| 受け持ち | 持つもの | 持たないもの |
| --- | --- | --- |
| 共通の骨 | config の読み方, 必要な機能の確認, データセットを読むこと, 定義の確認 (ML-ModelControl の `validate` と雛形の約束), 実験を始めること (ML-Found の `start_experiment`), ML-Found での学習と最良のモデルの選び方, テスト用の評価の流れ, 判定の表を書く流れ, 今のやり方での指標の値 (`evaluation.current`) との比べ, `task.yaml`, 推論パッケージを作る流れ, `train.log` と README の骨, 下の 2 つの入口. 型によらず 1 つ | 出力の形と作り方に依る処理の全て |
| 入力の側 | 雛形が新しく持つのは次の 3 つだけ. (1) データセットの配列をモデルの入力に渡す決まり. 今の `feed` を広げ, ML-EDA の `model_inputs` の入力の名前と行で分ける. (2) 既製のモデルの前処理がモデルの定義と合うかの確認は, 既製の重みを元に学ぶ作り方の部品の `check_method` が出力先を作る前に行う (下の「既製のモデルの名前と版の比べ方」). (3) README の「次にすること」の 1 と 2 と, `train.log` に書く 1 件の形 | 読み込みと前処理 (データの分析の段階. ML-EDA のデータセットとレシピ), モデルの中身 (モデルの作成・選定の段階. ML-ModelControl の定義) |
| 出力の部品 | 下の「出力の部品が受け持つもの」の全て | 入力の読み方, 学習するパラメータの範囲 |
| 作り方の部品 | 学習するパラメータの範囲と初期値, 学習率, 微調整の前のモデルと頭だけ学習したモデルを比べる相手にすること (下の「作り方の部品と, 微調整の前のモデル」と「本体を止めて頭だけ学習したモデル」) | 出力の形 |

骨は次の 2 つの入口を持ち, 部品はこの入口だけを使う.

- 数える入口: 呼べるもの (モデルか比べる相手) と分割を渡すと, 出力の部品の 1 件ごとの数を返す. 骨は入力のバッチを呼べるものに渡すので, 入力を読む相手 (入力をそのまま返す雑音の除去の相手など) も同じ入口で数えられる. テスト用の評価, 学習しない相手, 微調整の前のモデル, 頭だけ学習したモデルは全てこの入口で数える (同じ数え方で比べるため)
- 1 バッチの確かめの入口: 出力先を作る前に 1 バッチを流し, 出力の形と大きさ (下の「1 件あたりの出力の形」), 1 刻みが入力の何秒にあたるかを確かめる (既製のモデルの名前と版は, 既製の重みを元に学ぶ作り方の部品の `check_method` が確かめる). 勾配を止め (`no_grad`), モデルを評価の状態 (`eval`) にし, 学習とは別の乱数を使って, 終わったら元の状態に戻す. 学習の結果を変えないため

**骨と部品の置き場所**

骨は `assembly.py` に, 部品は `assembly_parts.py` に置く. 部品は, 学習のスクリプトに書くコードの文を作る関数と, 名乗りの値の組 (`ASSEMBLY_OUTPUTS`, `ASSEMBLY_METHODS`. キーは frames.py の `OUTPUT_PARTS` と `METHOD_PARTS` のキー) で持つ. 名乗りには, 部品のコードがライブラリから読む名前 (`imports`) と, 出力の部品の推論パッケージの出力の形 (`form`) と出力の大きさのキー (`width`) を含む. 学習のスクリプトは, 骨の頭 (骨と部品の `imports` を合わせた読み込み), 指標の定数 (`metric_constants`), 入力の側 (今の `feed`), 骨の入口, 出力の部品のコード, 作り方の部品のコード, 骨の `main` の順につなぐ (`compose_script`). 今ある部品は, 出力の部品の「クラス」(`class`), 「値」(`value`), 「文」(`text`) と, 作り方の部品の「一から学ぶ」(`scratch`) と「既製の重みを元に学ぶ」(`based`). 「クラス」が受ける入力の種類は表, 画像, 文, 音声で, 「値」は表だけ. 「クラス」と「値」は今の型 `column` が受ける組と重なるので, 型 `assembly` にはならず, 今の型と比べるテストの書き出し (`write_assembly`) だけで使う. 「文」は役割 `predict` で入力の種類が音声の組を受け, 型 `assembly` の問題として `make_project` が書き出す. 型 `assembly` で書き出す部品の, 問題の設定で決まる名乗り (識別子, 役割, 入力の種類, 1 件の形, 最後の次元の大きさのキー) は `frames.py` の `ASSEMBLY_PAIRS` に置き, `skeleton_type`, 受け渡し, 雛形の約束, 部品の名乗りが同じ値を読む (`assembly_parts.py` は `skeleton.py` を読むので, `skeleton.py` と `handoff.py` からは読めないため).

骨が学習のスクリプトに持つもの:

- 数える入口 `count_items(caller, dataset, split, metric, state)`: 呼べるものから分割の予測を受け, 出力の部品の `item_values` で 1 件ごとの分子と分母を (件数, 正解の列の数) で返す. 呼べるものは 3 つ. `ModelCaller(model, state, device, batch_size)` は, 数える間だけモデルを実験の機器と評価の状態にし, 出力の部品の `predict` と `decode` で `batch_size` 件ずつ予測を求め, `join_predictions` でつなぎ, 終わったら元の機器と状態に戻す. 予測は分割ごとに 1 度だけ求めて控える. `ConstantCaller(answer)` は常に同じ答えを返す相手で, 答えは tensor でも文字のような値でもよい. `SavedCaller(caller, dataset, split)` は, 作った時点で 1 つの分割の予測を求めて控え, その分割の予測だけを返す (他の分割を求めると止まる). 作り方の部品が学習の前に作る相手を, 学習の後まで同じ予測のまま持つために使う
- 1 バッチの確認の入口 `check_batch(model, x, state)`: 学習の乱数を `torch.random.fork_rng` で分けて種を `CHECK_SEED` にして, `eval` と `no_grad` の下で 1 バッチを出力の部品の `predict` に通し, 出力をそのまま返して学習の状態に戻す. `main` は, 実験を始める前にプロジェクトの定義で組み立てたモデルでこれを呼び, 出力の部品の `check_output` が返す文で止まる. `check_output` が返す値は `state` に足し, `train.log` に書いて `bundle_options` に渡す
- 判定の表を書く流れ `save_verdict`: 出力の部品の追加の評価の表 (`save_tables`), 指標の無い行 (`plain_rows`), 指標のある行 (`metric_rows`) の順に書く. 作り方の部品の `apply_method` が返す相手は, 指標の無い行と指標のある行の両方に入れる (列の予測の雛形と同じ. 分類の判定の色は指標の無い行で決まるので, 指標のある行だけでは相手が色に効かないため). 指標のある行は, 出力の部品の `rivals` が返す相手と `apply_method` が返す相手ごとに, モデルと相手を数える入口で数える. 値は出力の部品の `metric_value` で分子と分母からまとめ, 1 件ごとの数 (分子 / 分母) の差の平均と標準偏差を書く. 判定に使う分割は `verdict_split` (テスト用が無ければ検証用)
- 分割の配列と loss に渡す形の正解 `train_tensors(dataset, split, state)`: データセットの配列と, 出力の部品の `train_target` の正解を 1 つの tuple で返す. `main` の学習用と検証用の DataLoader と, 作り方の部品が頭だけ学習したモデルを作るときに使う (同じ形の正解で学ぶため)
- `Step` (正解を `x, *targets` で受け, 出力の部品の `forward` と `batch_values` を呼ぶ), テスト用の評価 `evaluate_test`, 推論パッケージ. 推論パッケージは, ML-Found が実験にコピーした定義 (`model_file`. コピーが無ければ警告を出してプロジェクトの定義. 作り方の部品にも, 相対の参照の起点と一緒に渡す) と, 出力の部品の `bundle_options` を `make_bundle` に渡して作る

部品のコードが自分で定めずに使ってよい骨の名前は `SKELETON_NAMES` に並べる (骨の入口, 学習の step と loss に渡す形の正解 (`Step`, `train_tensors`), 正解の列の名前, `feed`, 指標の定数, 判定の表の分割の名前, 骨が読み込む名前). 部品のコードは他の部品の口を定めない. テストは, 骨が定めずに呼ぶ名前が `OUTPUT_PORTS` と `METHOD_PORTS` を合わせた組と同じことと, 部品が外から使う名前が `SKELETON_NAMES` と部品の `imports` に入ることを, コードを動かさずに確かめる.

出力の部品の決まった口 (`OUTPUT_PORTS`):

| 口 | 受け持ち |
| --- | --- |
| `VERDICT_NOTE` | 判定の表の説明に足す, 指標の無い行の文 |
| `output_width(dataset, inputs)` | 出力の大きさ (最後の次元の大きさ) を求める. 何の数かは名乗りの `width` (クラスは `classes`, 値は `columns`) |
| `target_state(dataset, y_train, width)` | 学習用の分割の正解から, 部品が使う値 (出力の大きさ, 標準化の中心と幅, 学習しない相手の答えなど) を求める. 学習しない相手の答えは ML-Inference の `class_rivals` と `value_rivals` で決める. データセットに合わなければ直し方の文で `ValueError` を出し, 学習のスクリプトは traceback を出さずその文だけを出して止まる (1 バッチの確認の前の `check_batch` も同じ) |
| `train_target(y, state)` | 正解を loss に渡す形の tuple にする (値は標準化した 1 つ. 2 つ以上でもよい) |
| `forward(model, x, targets, state)` | 学習の 1 バッチのモデルの呼び方 (今の 2 つは `feed` を呼ぶだけ) |
| `predict(model, x, state)` | 予測のモデルの呼び方 (今の 2 つは `feed` を呼ぶだけ) |
| `batch_values(output, targets, state)` | 1 バッチの loss と記録する指標 |
| `decode(output, state)` | モデルの出力を, 1 件ごとの数に渡す予測にする (クラスは logits のまま, 値は標準化を float32 で戻した元の単位. 件が 1 つでも件数の軸を残す) |
| `join_predictions(parts, state)` | バッチごとの予測を分割の予測につなぐ |
| `item_values(prediction, target, metric, state)` | 1 件ごとの分子と分母 (今の 2 つは分子が ML-Inference の `item_scores`, 分母が 1) |
| `metric_value(numerators, denominators, metric)` | 分子と分母から指標の値へのまとめ方 (今の 2 つは件の平均. RMSE の平方根は値の部品が持つ) |
| `rivals(state)` | 選んだ指標で比べる学習しない相手 (名前, 呼べるもの, 比べる正解の列) の並び. 相手の名前は部品が作る. クラスの相手は答えを logits の形 (割合の対数か, 最頻値だけが 1 の並び) で返す |
| `row_extras(prediction, target, state)` | 指標のある行に添える値 (クラスは当てた行の数 `correct`) |
| `plain_rows(caller, dataset, split, state, added)` | 判定の表の指標の無い行. 数える入口で数える. 作り方の部品が足した相手 `added` ごとに 1 行を後ろに足す (`trivial_answer` は空. クラスは当てた行の数, 値は行ごとの列の平均の絶対誤差で比べる) |
| `save_tables(experiment, dataset, split, caller, state)` | 追加の評価の表 (クラスは見逃しと空振りの表, 値は列ごとのずれの表) |
| `check_output(output, x, spec, cfg, state)` | 1 バッチの確認で出力が合うか. 合わなければ直し方の文と, `state` に足す値を返す. `spec` (プロジェクトの定義) と `cfg` は作り方の部品の `check_method` と同じで, 文を出す部品が正解の tokenizer を定義のノードと比べるときに使う |
| `bundle_options(state)` | `make_bundle` に渡す出力の形 (`form`) と標準化 (`target_scale`) |

作り方の部品の決まった口 (`METHOD_PORTS`) は 2 つ. `check_method(spec, path, cfg)` は出力先を作る前の確認で, 止める文か `None` を返す. `apply_method(model, spec, base_dir, cfg, experiment, dataset, state)` は実験を始めた後に学習するパラメータの範囲と初期値を決め, 判定の表に足す相手 (名前 `name`, 判定に使う分割の予測を控えた `SavedCaller` の `caller`, 比べる正解の列 `column`, 相手の種類 `kind`. 判定の表の `trivial_kind` の値) の並びを返す. 出力の部品の `rivals` が返す相手は, 種類を `constant` にする. `spec` は実験にコピーした定義で, `base_dir` は定義の中の相対の参照 (外部の重みなど) の起点 (今の雛形の `model_file` と同じ). 相手は予測を控えた `SavedCaller` で返し, `ModelCaller` を持ち越さない. `ModelCaller` は分割ごとの予測を控えるので, 学習の前に作ったものを学習の後に使うと, 控えていない分割では学習した後のモデルの予測を返すため. 数えた値でなく予測を返すのは, 指標の無い行と指標のある行で数え方が違うため. 一から学ぶ部品は何も確かめず, 相手も返さない.

まだ無い次の 3 つも, 骨に手を入れずに受けられる形にしている. ただし CTC の文と時間の区間は, データセットが正解を件数を先頭にした tensor (詰め物を入れた番号の並びか, 刻みごとのクラス) で返すことを前提にしている. テストは, 文を 1 語ずつ出す仮の出力の部品と, 判定の表に相手を足す仮の作り方の部品を差し, 3 つが使う形 (2 つ組の正解, 何度もモデルを呼ぶ予測, 文字の予測と相手, 件ごとの比の指標, `state` に足す値) と, 作り方の部品が足す相手が通ることを確かめる.

- 文を 1 語ずつ出す部品: `forward` で教師の並びをずらして渡し, `predict` で greedy にモデルを何度も呼ぶ. 予測は文字の並びで, `join_predictions` でつなぐ
- CTC の文: `train_target` が番号の並びと長さの 2 つを返し, `batch_values` が CTC loss を求める. 誤りの率は `item_values` の分子と分母 (誤った語の数と語の数) と `metric_value` で求める
- 時間の区間: `check_output` が 1 刻みの秒を `state` に足し, `item_values` と `bundle_options` がそれを使う

作り方の部品「既製の重みを元に学ぶ」(作り方 `head`, `partial`, `finetune`) は, 学習する範囲を決める関数 (既製の重みを読むノードを探す `based_nodes` と, `requires_grad` を決める `set_trainable` など) を, 今の雛形の `BASED_STEP` と同じ文で書き, 続けて決まった口を書く. 学習率と学習する名前の接頭辞 (`model.trainable`) は今の雛形と同じ config の基準で決まる.

- `check_method`: 既製の重みを読むノードが無ければ, 今の雛形と同じ文で止める. ML-EDA の `model_inputs` の入力が `tokenizer` (レシピの `pretrained_tokenizer` の名前と版) か `feature_extractor` (レシピの `pretrained_feature_extractor` の名前と版) を持てば, 同じ順の定義の入力に線でつながる既製の重みを読むノードの `model_name` と `revision` (書かなければ `main`) と, 下の「既製のモデルの名前と版の比べ方」で比べる. 名前が違うときと, どちらもハッシュで違うときは止める. 版を比べられないときの警告は, 出力先を作る前に表示し, `apply_method` が `train.log` に書く. 比べる関数 (`recipe_problems`) は今の雛形の `BASED_STEP` に置き, 今の雛形と同じ文で比べる. 画像のデータセットは既製のモデルの手順を持たないので, 比べるものが無い
- `apply_method`: 今の雛形と同じ決め方で `requires_grad` を決め, transformers の版の違いを今の雛形と同じく `train.log` に書き, 学習する名前の誤りや学習するものが無いことで止まるかを先に確かめる. 続けて, 学習を始める前に微調整の前のモデルを相手にできるかを決め, できれば判定の表と同じ分割の予測を `SavedCaller` に控えて相手に足す. 相手の名前は「微調整の前の既製のモデル (<ノード>: <重みの名前>)」. 重みの名前は, 外部の重みは保存場所かファイル, 引数で読む重みは `model_name` か `name` で, 手元のディレクトリはディレクトリの名前だけにする. ノードは 3 つまで並べ, 残りは「ほか n 個」と添える (`weights_names`. 今の雛形の `BASED_STEP` に置く). 作り方が `partial` か `finetune` なら, 最後に頭だけ学習したモデルを作り, 同じく `SavedCaller` に控えて相手に足す (下の「本体を止めて頭だけ学習したモデル」). 学習には骨の `Step` と `train_tensors` を使う
- 相手にしない 3 つの場合の見分け方 (下の「作り方の部品と, 微調整の前のモデル」): 1 つ目は, 既製の重みを読むノードの外にパラメータがあるとき. 2 つ目は, 外部の重みでは ML-ModelControl の読み込みの報告 (`weights_report` の `new` と `mismatched`) で決める. transformers の部品では, 組み立てたモデルが読み込みの情報を残さないので, 重みを読み直さずに, 手元の safetensors のファイルの見出しのキーと形を, 組み立てたモデルの `state_dict` と比べる. 見出しのキーは transformers が読むときと同じ付け替えでそろえ, 足りないキーと形の違うキーを数える. 付け替えた後の同じ名前に見出しのキーが 2 つ以上集まるキーは, 複数の重みをまとめて読むので形を比べない. 次の 3 つは分からないとして相手にせず, 原因ごとの理由を書く. safetensors のファイルが無いか読めないとき, その transformers の付け替えを使えないとき (内部の関数の呼び方や戻り値が違うなど), 読み込みの情報を残さない部品 (torchvision と timm の引数で読む重みなど). どの見分け方も乱数を進めない. 3 つ目は, データセットにクラスがあるときに, transformers の分類の部品 (部品の名前が `Classification` で終わる) の `id2label` が, 番号の順にデータセットのクラスと同じ名前でなければ対応が取れないとする. 順だけが違うときと, ラベルを持たない既製の重み (外部の重み, torchvision, timm) も対応が取れないとする

今の `column` の雛形との比べ (下の「今の型ごとの雛形との関係」の課題のうち, 表の分類と回帰. 正解の列が 1 つと 2 つ, テスト用の分割がある場合と無い場合) では, 同じ重みのモデルで, 判定の表の指標のある行 (指標の名前, 値, 相手の名前と値, 差の平均と標準偏差. 数は最後の桁のずれを除いて) と見逃しと空振りの表が同じになる. 行の列の組も同じ. 指標の無い行と列ごとのずれの表は, 次の 2 つを除いて同じになる. 部品の組は 1 件ごとの数を float64 で数えるため.

- 回帰の `better_rows` と `worse_rows`: 今の雛形は絶対誤差を float32 で比べるので, 相手との差が float32 の丸めの幅に入る行の数だけ違いうる
- 列ごとのずれの表の MAE: 今の雛形は float32 で平均するので, float32 の精度 (相対で 1e-6 ほど) で違う

音声の分類 (一から学習) と画像の分類の頭だけ学習でも, 同じ重みのモデルで, 判定の表 (指標のある行と指標の無い行) と見逃しと空振りの表が同じになる. 音声では, 1 件の中身で学ぶ入力と長さをそろえた音声を, 今の雛形と同じに扱う. `train.log` には今の雛形と同じ 1 件の形を書く. 頭だけ学習では, 学習するパラメータ (`requires_grad`) と config (学習率) も同じになり, 新しい頭を置いた定義なので微調整の前のモデルを相手にしない. 頭を作り直さない既製の分類のモデル (手元に保存した小さな ViT) を微調整すると, 判定の表に微調整の前のモデルの行が加わる.

**既製のモデルの名前と版の比べ方**

既製のモデルを使う組では, データセットのレシピの手順にある名前と版を, 定義のノードの `model_name` と `revision` と比べる. 雛形は学習のスクリプトで出力先を作る前に比べる. 同じ決まりで, モデルの作成・選定の段階と ML-Inference も比べる (ML-Studio の docs/DESIGN.md の R36).

- 比べる組: 入力にかける手順 (文の `pretrained_tokenizer` と音声の `pretrained_feature_extractor`) は, モデルの入力に線でつながるノードと比べる. 正解の文を番号にした tokenizer は, 出力の部品が名乗るノード (文を出すノード) と比べる
- 名前: 違えば止まり, どちらを直すかを書く
- 版: どちらもハッシュなら, 一致すれば同じとする. どちらかが枝の名前, `None`, 保存したディレクトリのときは止めない. 警告を出し, 版をハッシュに固定するよう勧める (ML-EDA の `pinned_revision` は, 手元でハッシュが分からなければ書かれた版を残し, ノードの版の既定は `main` のため)
- 標本化の周波数: 音声の特徴の抽出の手順は, 既製のモデルの設定から標本化の周波数を読み, 前の手順の `resample` の周波数と合うかを確かめる. 合わなければ止まる

**1 件あたりの出力の形**

モデルの定義の出力と出力の部品は, 1 件あたりの出力の形で約束する. 値は frames.py の `ITEM_SHAPES` に置く. 今は 1 件の出力の大きさを画面の文 `per_item` でしか持たず, 学習のスクリプトと部品が読める値が無いので, 新しい名前を足す. 出力の部品は, どの形を受けるかを名乗る. 形は件数を除いた形で, 次の 4 つにする. ML-Inference の出力の形 `vector` (埋め込みの推論パッケージ) とは綴りが同じで意味が違う (3 の節).

| `ITEM_SHAPES` | 1 件の出力 | 大きさを比べる軸 | 当たる出力 |
| --- | --- | --- | --- |
| `vector` | (C) のベクトル 1 つ | 件数の次 | クラス, 値, 分布, 座標, 異常スコア, 行動ごとの差, グループの埋め込み, 行動, 表の 1 行 |
| `sequence` | 長さの軸 T と大きさの軸 C の 2 つを持つ並び. T は件ごとに変わってよい. 軸の順は出力の部品が名乗る | 出力の部品が名乗る軸 | 文 (T, C. C は語彙の数), 時間の区間 (T, C. C はクラスの数), 音声 (C, T. C はチャンネルの数. torchaudio の部品の出力と同じ順), 先の数ステップ分の行動 |
| `grid` | (C, H, W) か (C, D, H, W) の縦横 (と奥行き) の格子 | 件数の次 | 領域, 画像, 3D の体積の領域 |
| `set` | (N, C) の, 順の無い N 個の集まり | 出力の部品が名乗る軸 (多くは最後) | 点群 (C は 3), バウンディングボックス (C は 4 + クラスの数), 点ごとのクラス |

形のほかに, 出力の部品は 2 つの属性を名乗る.

- 入力にそろうか (`aligned`): 出力の並びや格子の位置が, 入力の時刻や画素や点に対応するかを表す. 領域, 時間の区間, 雑音の除去, 点ごとのクラス, CTC で読む文 (入力の時刻を縮めた並び) はそろい, 1 語ずつ生成する文, 音声合成, 点群, 箱はそろわない
    - 1 刻みの秒: 入力にそろう出力では, 1 バッチの確かめで入力と出力の長さの比を求め, 出力の 1 刻みが入力の何秒 (何画素) にあたるかを実数で持つ. 区間を秒に戻すために使い, `train.log` と推論パッケージに書く. 比は整数とは限らない (既製の音声のモデルの前段は, 標本の数を整数で割り切らないため)
    - 件ごとの長さ: CTC loss のように件ごとの出力の長さが要る部品のために, 定義は無くてもよい出力 `lengths` (件ごとの有効な出力の長さ) を返してよい. 返さなければ, 長さをそろえた入力として, 全ての件の長さを出力の長さと同じとみなす
- 推論の手順 (`procedure`): ML-Inference の繰り返しの手順の名前. `None` はモデルを 1 回だけ呼ぶ. 今の画像と表の生成はノイズから始まる手順 (`ddim` など) を使う. 1 語ずつ生成する文は `greedy` か `sample` を, 決まった始まりの番号から始める形で使う (始まりの番号の決め方は下の `text` の行)

この分け方で, 今の 11 の型の出力, 選択肢にある出力 (箱, 点ごとのクラス, 構造化された生成物は語の並びとして), 新しく足す時間の区間と音声が全て 4 つのどれかに入る. 並びの中には, 入力にそろうものとそろわないものがあり, 1 回で出すものと繰り返して出すものもある. これを形でなく 2 つの属性で分けるのは, 形に混ぜると「入力にそろう並びを繰り返して出す」のような組ごとに形が増えるため. 形を 4 つに絞ると, 1 バッチで確かめる中身と, 長さの扱い (並びと集まりは件ごとに長さが変わる) が形ごとに 1 つで済む. 分子のようなグラフ (ノードと辺) の出力は選択肢に無いので, 今は形を決めない.

雛形の約束 (11 の節) との関係は次のとおり.

- `model_contract` の出力の項目に `shape` (`ITEM_SHAPES` の値) と `aligned` を, 返す辞書に `procedure` を足す. 画面の文の `per_item` はそのまま残し, 機械が読むのは `shape` にする. `model_contract` が `None` を返す型 (`column`, `items`, 距離に基づく異常スコアの `anomaly`) の形は, frames.py の `BUNDLE_FORMS` の横に型ごとに置く
- 型 `assembly` の約束は `None` にせず必ず返す. 入力は, データセットで決まる名前を問わない入力 (今の `column` と同じ) に, 出力の部品が足す入力 (1 語ずつ生成する文の教師の並び `decoder_input_ids` など) を加えたもの. 出力は出力の部品の 1 つと, 無くてもよい `lengths`. 出力の項目にも `optional` を使う
- 最後の次元の大きさのキー (`width`) は出力の部品が名乗る. 新しいキーの `classes` (クラスの数), `vocabulary` (語彙の数), `channels` (チャンネルの数) は `WIDTH_LABELS` に足す. CTC の空白の 1 は, 今の約束の `offset` で表す
- 定義の出力は形を持たないので, `check_model_contract` は出力の形を見ない. 学習のスクリプトが 1 バッチの確かめの入口で, 名乗った軸の大きさを `width` の数と比べ, 合わなければ直し方を書いて止まる (今の需要の予測と発注の雛形が, 組み立てたモデルで出力を見るのと同じ). モデルの作成・選定の段階は, 形の推定で出力の形が分かれば, 保存の前に同じ比べをしてよい

**出力の部品が受け持つもの**

出力の部品は, 枠の中で何を出すかに関わる全てを受け持つ. 部品は ML-Quest の中で, 学習のスクリプトに書き出すコードの文と, 次の表の値の組として持つ (ML-Quest は他の段階のライブラリに依存しないため).

| 受け持つもの | 中身 |
| --- | --- |
| 名乗り | 識別子 (ASCII の名前. 受け渡し, config, 推論パッケージに書く. 出力の形 1 つに部品が 1 つなら `OUTPUTS` の値と同じ綴りにする), 枠, 受ける組 (役割, 出力の形, 正解の種類, 入力の種類), 1 件あたりの出力の形と 2 つの属性, 読むデータセットの正解の種類 (ML-EDA の `model_inputs` の `target_kind`). `OUTPUT_PARTS` のキー (日本語) は文書の呼び方で, 画面には出さない. 画面は出力の形の名前 (`OUTPUT_NAMES`) で呼ぶ |
| 正解の読み方 | データセットの正解を, loss と指標に渡す形 (と長さ) にする. 区間を刻みごとのクラスにする, など. 文を番号にする処理はデータの分析の段階のレシピの手順が持ち, 部品は番号の並びを読むだけにする. 推論で文に戻す語彙と tokenizer を, レシピの 1 か所に置くため |
| loss | 学習で小さくする値. 監視する名前は `valid/loss` |
| 出力の大きさ | 最後の次元の大きさのキーと, その数の求め方 (データセットか問題の設定から). 受け渡しのモデルの作成・選定の `outputs` にも同じ数を入れる |
| 記録する指標 | `METRICS` の値だけ. 指標ごとに数え方を名乗る. 件の平均 (件ごとの値を平均する. `mae`, `accuracy`, `loss`) か, 比 (件ごとの分子と分母をそれぞれ足してから割る. `cer` は編集の数の和 / 正解の文字数の和) のどちらか. `bleu` と `chrf` のように件に分けられない指標は, 分割の全体で記録する |
| 予測を結果に戻す処理 | モデルの出力を, 推論の結果の値 (文, 区間の並び, 音声のファイル) にする. 学習の評価と推論で同じ関数を使い, 置き場所は ML-Inference にする (今の文の戻し方 `ml_inference.texts` と同じ). 学習のスクリプトはその関数を呼び, 中に写さない |
| 1 件ごとの数と学習しない相手 | 判定の表 (11 の節の「結果の良し悪しの判定の表」) の `metric` のある行に書く, 1 件ごとの値と, 学習しない相手. 相手は ML-Studio の docs/DESIGN.md の R33 の, 出力の形の表から選ぶ. 比の指標は, 件ごとの分子を 1 件ごとの値にし, `value` と `trivial_value` は比で書く. 分母は正解から決まりモデルと相手で同じなので, 分子の差の符号が比の差の符号と同じになる (RMSE の行で二乗誤差の差を書くのと同じ扱い). 件に分けられない指標は, 件ごとに数えた値 (1 文ごとの chrF など) の平均を 1 件ごとの値にし, `metric_name` に「(件ごとの平均)」を添える (全体で記録した値と違うため). 1 件ごとの数も ML-Inference の関数で数える (推論の段階が結論で同じ数を数えるため) |
| 追加の評価の表 | 判定の表の他に, 使う人が結果を読むための表 (今の列の予測の, 列ごとのずれの表と見逃しと空振りの表にあたるもの). 時間の区間ならクラスごとの誤った秒の表 |
| 推論パッケージの出力の形 | `FORM_NAMES` の値, 推論の手順と設定, 戻す処理の設定 (CTC の空白の番号, 区間の境目など) |
| 結論に使うもの | 推論の段階が結論の文に使う 1 件ごとの数の列 (ML-Studio の docs/DESIGN.md の R35 の, 出力の形ごとの結論の作り方の表). 文は正解との一致か要件の合否, 時間の区間はクラスごとの秒の合計 |
| README とログの文 | README の「次にすること」の 2 (出力の形と大きさ, 勧める同梱の例), `train.log` の行, 止まるときの文 |

部品として満たす約束は次のとおり. 約束を守らない部品は足さない.

- 名前を作らない. 記録する指標は `METRICS` の値, 推論パッケージの出力の形は `FORM_NAMES` の値にする. 無い名前は, 先にその表に足す
- 学習と推論で同じ処理を使う. 予測を結果に戻す処理と 1 件ごとの数は ML-Inference の関数にし, 学習のスクリプトから呼ぶ
- 他の部品 (作り方の部品) と入力の種類を見ない. 受ける入力の種類を絞るのは名乗りでだけ行う
- 学習しない相手を 1 つ以上持つ. 持てない形では, 判定が灰になることを README に書く
- 1 バッチの確かめで合わなかったときの, 何をどう直すかの文を持つ
- 部品ごとに自動のテストを持つ. 合成のデータで書き出し, 小さな定義で 2 エポック学習し, 判定の表と推論パッケージの確認まで通す

出力の形が文, 時間の区間, 音声の組は, 型 `assembly` の次の部品で書き出す. 出力の形の部品の表に載るのは作った部品だけで, まだ無い部品は「無い部品」の表に残る.

| 識別子 | 枠 | 役割, 出力の形, 正解の種類 | 1 件の形 | 正解の読み方と loss | 記録する指標 | 戻す処理 | 学習しない相手 | 推論パッケージの出力の形 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `text` | `generate` | `predict` か `generate`, `text`, `text` | `sequence` (T, C). 戻し方は学習のプロジェクトの config の `output.decoding` が持つ. `autoregressive` なら入力にそろわず, 手順は `greedy` か `sample`. `ctc` なら入力にそろい, 手順は無い | 番号の並びと長さ. `autoregressive` は教師の並びを 1 つずらして入力に渡し, 位置ごとの cross-entropy. `ctc` は CTC loss | `cer` (比), `bleu`, `chrf` (全体), `loss` | `autoregressive` は手順が出した番号を, `ctc` は続く同じ番号と空白を縮めた番号を, レシピの語彙か tokenizer で文にする | 学習用の分割で最も多い正解の文 (どれも 1 回なら最初の文) を常に返す | `text` |
| `segments` | `items` | `predict`, `segments`, `segments` | `sequence` (T, C). 入力にそろう. 手順は無い | 区間 (始まり, 終わり, ラベル) を刻みごとのクラスにする. 区間の重なりを許すので, クラスごとの二値の cross-entropy | `segment_error` (比), `loss` | 刻みごとの確率を境目 (config の `output.threshold`. 既定 0.5) で区間にし, 短い区間と短い隙間 (config の `output.min_seconds`) を除く | 全ての刻みを, 学習用の分割で最も多いラベル (無音など) にする | `segments` |

- `text` の始まりの番号: 1 語ずつ生成する文は, 決まった始まりの番号 (既製の文字起こしのモデルの, 言語と課題を表す番号など) から生成する. 値は学習のスクリプトがレシピの tokenizer から決め, 推論パッケージの手順の設定に書く
- `text` の `aligned` と `procedure` は, 書き出した config の `output.decoding` から学習のスクリプトが決め, 推論パッケージに書く. 受け渡しには書かない (問題の設定で決まらないため)
- 今の `text` の部品が受け持つ範囲: 役割は `predict`, 入力の種類は `audio`, 戻し方は `autoregressive` で手順は `greedy` だけ. 判定に使う指標は `cer` だけで, `loss` は学習の監視に使う. 入力の種類を音声に絞るのは, 合成のデータで学習まで確かめたのが音声だけのため (`ASSEMBLY_PAIRS` の `inputs` に足せば広がる). `ctc`, `sample`, `bleu`, `chrf`, 役割 `generate` の文は, まだ無い部品として残す
- `text` のデータの入力: データの入力は ML-EDA の入力の順で, 定義の入力から `decoder_input_ids` を除いた名前に当てて, 名前で渡す. 今の部品が受ける音声は入力が 1 つなので入れ違わない
- `text` の正解と loss: 正解はレシピの `pretrained_tokenizer` が番号にした (件数, 2, 並びの長さ) の番号の並びと注意のマスク. 教師の並びは番号の並びの最後を除いたもの (`decoder_input_ids`) で, 位置ごとの cross-entropy は, マスクが 0 の詰め物の位置と, 始まりの番号を当てる位置を外して平均する. 始まりの番号は推論で与えるので学ばせない
- `text` の生成: 始まりの番号はレシピの手順の `state` の `prefix` (ML-EDA が tokenizer の `prefix_tokens` から決めた値. 空なら始まりの番号を持つモデルを選ぶよう書いて止まる), 終わりの番号は `eos`. 選ばない番号と最初の 1 語でだけ選ばない番号は, 既製のモデルの生成の設定 (無ければモデルの設定) の `suppress_tokens` と `begin_suppress_tokens` (終わりの番号は選ばない番号から除く). 生成する番号の数は, 正解の並びの長さとモデルの `max_target_positions` の小さいほうから始まりの番号の数を引いた数. ML-Inference の `fixed_start` と `run_procedure("greedy", ...)` で生成し, `ml_inference.texts.pretrained_text` で文に戻し, `text_errors` で 1 件ごとに数え, `text_rivals` で学習しない相手を決める
- `text` の 1 バッチの確認 (`check_output`): config の `output.decoding` が `autoregressive` か, 出力が (件数, 並びの長さ, 語彙の数) か, 正解の文を番号にした tokenizer の名前と版が, 定義の最初の出力を出すノードの `model_name` と `revision` と合うか (上の「既製のモデルの名前と版の比べ方」) を見る. 合わなければ直し方を書いて止まる. 版を比べられないときの文は, 部品が返す値の `note` で渡し, 学習のスクリプトが `train.log` に警告として書く
- `text` の判定の表: 指標のある行は `cer` で, 1 件ごとの値は誤った文字の数. 指標の無い行は, 学習しない相手と作り方の部品が足した相手ごとに, 誤った文字の数がモデルのほうが少ない文の数 (`better_rows`) と多い文の数 (`worse_rows`). 追加の評価の表は, 正解の文と出した文を並べた予測の例の表 (`evaluations/text_examples_<分割>.json`. 初めの 200 件)
- `text` の推論パッケージ: `make_bundle` に, 出力の形 `text`, データの入力 (件の中身) と `decoder_input_ids` (始まりの番号から) の渡し方, 手順 `greedy` と生成する数と終わりの番号と選ばない番号を渡す. 推論パッケージは音声を読み, 決まった始まりの番号から文を生成する (判定の表は推論パッケージの前に書く)
- 音声を出す組は, 雑音の除去 (役割 `predict`. 入力も音声で, 入力にそろう) と音声合成 (役割 `generate`. 入力は文で, 入力にそろわない) を別の部品にする. 2 つは学習しない相手と判定の作り方が違うため (雑音の除去は入力をそのまま返す相手と `si_sdr` で比べ, 音声合成は要件が無いと判定できない). 1 件の形はどちらも `sequence` (C, T) で, 推論パッケージの出力の形は `audio`. loss と指標の細部は, 部品を作るときに決める
- 枠は今の枠に入れる. 文と音声は `generate` に入れる. 音声から文を出す部品 (役割 `predict`) を `generate` に入れたのに合わせる. 時間の区間は入力の刻みごとにクラスを出すので, 画素ごとにクラスを出す領域と同じ `items` に入れる
- 足す名前と理由: 出力の形と正解の種類の `segments` は時間の区間 (「いつからいつまで何が起きたか」の並び) で, 結論を秒の合計で作るので, 画素の領域 `region` とは結論の作り方が違う. 同じく `audio` は音声で, ML-Inference の `FORM_NAMES` に名前だけある形と同じ綴りにする. 指標の `segment_error` は誤った秒の割合で, 見逃した秒, 余分に付けた秒, ラベルを取り違えた秒の和を, 正解の区間の秒の和で割る. 話した人の区間では diarization error rate と同じ値で, 分母が正解から決まる比なので, 1 件ごとの分子で判定できる (F1 は分母が予測にも依るので使わない). 指標の `si_sdr` は scale-invariant SDR (雑音の除去で文献が普通に使う値. 大きいほど良く, 負の値もとる). 推論パッケージの出力の形の `segments` は ML-Inference の `FORM_NAMES` に足す
- 文の正解を読む手順 (音声と文の対, 画像と文の対, 文と文の対) と, 区間の正解を読む手順は, データの分析の段階 (ML-EDA) が持つ

**作り方の部品と, 微調整の前のモデル**

既製の重みを元に学ぶ作り方の部品 (`based`) は, 微調整の前のモデルを比べる相手にすることも受け持つ. 使う人が知りたいのは「既製のモデルをそのまま使うより, 微調整して良くなったか」で, 常に同じ答えを返す相手に勝つだけでは, 微調整に意味があったかが分からないため.

- 数え方: 組み立てて既製の重みを読み, 学習するパラメータを決めた後, 学習を始める前のモデルの予測を骨の `SavedCaller` に控える. 分割は判定の表と同じ (テスト用. 無ければ検証用). 学習の前に予測を控えておき, 学習の後に判定の表を書くときに, 骨の数える入口で数えて, 指標の無い行と指標のある行の両方に相手の行として加える (同じモデルを組み立て直して重みを読み直さないため). 相手の名前は「微調整の前の既製のモデル (<モデルの名前>)」. モデルの名前は, 既製の重みを読むノードの名前と, 読んだ重みの名前 (`model_name` など)
- 課題の種類に依らない理由: 作り方の部品は数える入口に渡すだけで, 出力の形を見ない. 判定の表の列も他の相手と同じなので, 判定 (`ml_quest.verdict`) にこの相手のための決まりは要らない (判定の文と見出しが比べた相手の名前を並べるのは, 常に同じ値を返すモデルでない相手の全てに共通の決まり)
- 相手にしない場合: 次のときは, 微調整の前の出力が正解と対応しないので相手にせず, 理由を `train.log` に 1 行書く. 1 つ目は, 既製の重みを読むノードの外にパラメータがある定義 (新しい頭を置いた分類など). 2 つ目は, 読むときに作り直した層がある定義. 読んだ重みに無かったパラメータ (`missing`) と, 形が合わず作り直したパラメータ (`mismatched`) で決める. 外部の重みは ML-ModelControl の読み込みの報告 (`weights_report`) で, transformers の部品は手元の重みのファイルの見出しで決める. どちらでも分からない部品 (torchvision と timm の引数で読む重みなど) は相手にしない. 3 つ目は, 頭を作り直さない分類でも, 既製のモデルのラベル (`id2label`) とデータセットのクラスの対応が取れない場合. 既製の文字起こしのモデルをそのまま微調整する場合は相手にする
- R33 (ML-Studio の docs/DESIGN.md) の「手を加えない既製のモデル」の相手の 1 つにあたる. 一から学ぶ作り方で, どの既製のモデルを相手にするかを選ぶ問いは, この部品の外にある

**本体を止めて頭だけ学習したモデル**

分類 (列の予測の雛形のタスクが分類か, 部品の組の出力の部品がクラス) で, 作り方が一部の微調整 (`partial`) か全体の微調整 (`finetune`) のとき, 学習のスクリプトは, 同じ定義で本体を止めて頭だけを学習したモデルも作り, 比べる相手の 1 つにする. 既製の本体の後ろに新しい頭を置いた定義 (勧める例の `pretrained_audio_classifier` と `pretrained_image_classifier` など) では, 微調整の前のモデルはこちらのクラスを知らないので相手にしない (上の「作り方の部品と, 微調整の前のモデル」). この相手が無いと, 「既製の本体の力だけでどこまで出て, 微調整でどれだけ良くなったか」を結論で言えない. 作り方が頭だけ学習 (`head`) のときは, 使う人のモデルそのものが頭だけ学習したモデルなので作らない.

- 受け持つ所: 関数は今の雛形の `BASED_STEP` に置き (`head_rival`), 列の予測の雛形 (分類) と部品の組の作り方の部品 `based` の両方が同じ関数を使う. 列の予測の雛形は, 判定に使う分割を実験の機器で `batch_size` 件ずつ相手に通し (`head_outputs`. 部品の組の `ModelCaller` と同じ通し方. 一度に全てを通すと, 大きな分割でメモリが足りなくなるため), 出した値を `save_trivial` に渡し, 部品の組は `apply_method` が判定に使う分割の予測を `SavedCaller` に控えて相手として返す. どちらも, 判定の表の指標の無い行と指標のある行の両方に相手を入れる
- 作る条件: 組み立てたモデルを, 作り方を当てる前に写し (`deepcopy`. 定義の凍結を残すため), 作り方「頭だけ」と同じ決め方 (`set_trainable` に `head` を渡す) で既製の重みを読むノードを全て止める. 学習するパラメータが残らなければ, 頭が無いので相手にせず, 「既製の特徴の上に頭だけ学習したモデルとは比べません: 既製の重みを読むノードの外に学習するパラメータがありません」を `train.log` に書く
- 学習の決め方: 回す回数 (`trainer.epochs`), 打ち切り (`trainer.early_stopping`), バッチの大きさ (`data.batch_size`) は config のまま. 学習率は, 作り方「頭だけ」の config の基準と同じ 0.001 (Adam) にする. config の学習率は一部か全体を微調整するための 0.0001 で, 頭だけには小さすぎるため. loss は学習のスクリプトの `Step` と同じものを使う. 使う頭は, 検証用の loss が最も小さかったエポックの頭 (config の `trainer.monitor` が accuracy でも loss で選ぶ. accuracy は同じ値を取りやすく, 頭だけのために同点の決め方を持たないため)
- 乱数: 学習の乱数は `torch.random.fork_rng` で分け, 種は config の `experiment.seed` にする. 混ぜる順も同じ種の `torch.Generator` で決める. 頭だけ学習したモデルを作っても, 後の微調整の結果は変わらない
- 時間を増やさない工夫: 本体の重みは止めてあるので, 本体の出力は毎回同じになる. そこで, 学習用と検証用の分割を評価の状態で本体に 1 度だけ通し, 頭が読む本体の出力を控えて, 頭の学習ではそれを使い回す. 本体のノードは, 学習するパラメータを持たず, 入力が定義の入力か本体のノードだけのノード (既製の重みを読むノードと, その出力をフレームで平均するようなパラメータの無いノード). 頭の計算は ML-ModelControl の `compute` に控えた値を渡して行う. 増える時間は, 学習用と検証用を本体に 1 度通す時間と, 判定に使う分割を 1 度通す時間で, 一部の微調整の 1 エポックより短い (whisper-tiny の微調整で 300 件の音声を CPU で 5 エポック学習したとき, 学習は 76 秒, 頭だけ学習したモデルは 10 秒ほどだった)
- 控えない場合: 控えの大きさ (1 件あたりの大きさ × 学習用と検証用の件数) が 1 GiB (`HEAD_CACHE_BYTES`) を超えるとき, または本体の出力が件数を先頭にした tensor でないときは, 控えずにエポックごとに本体に通す. このときの時間はおよそ, 本体に 1 度通す時間 × 回したエポックの数になる. どちらで学んだかと理由を `train.log` に書く. 控えたときと控えないときで, 学習した頭は同じになる
- 本体の状態: 本体のノードは, 控えるときも頭を学習するときも評価の状態に置く. このため, 作り方「頭だけ」で学習したモデルとは, 止めたノードの BatchNorm の統計が変わらない点と, 本体のノードの中のドロップアウトが効かない点が違う
- メモリ: 作るのは微調整の学習を始める前で, 判定に使う分割の予測 (列の予測の雛形では相手の出力) だけを残してモデルは捨てる. 微調整するモデルと頭だけ学習したモデルが同時にメモリにあるのは, この相手を作る間だけ
- 名前: 「既製の特徴の上に頭だけ学習したモデル (<ノード>: <重みの名前>)」. 頭の部分は作り方「頭だけ」の選択肢の名前 (`METHOD_NAMES` の `head`) から作る (同じものに 2 つの名前を付けないため). 括弧の中は微調整の前のモデルと同じ `weights_names` で作る. `train.log` には「<名前> を比べる相手にします」と, 回したエポックの数と使う頭のエポックを書く
- 判定の決め方 (`ml_quest.verdict`) は変えない. 判定の表と損の差の表の行の形は他の相手と同じで, 全ての相手の中で最も手強い相手と比べる. 今のやり方と比べなかった実験では, 判定の文と見出しが比べた相手の名前を並べる (上の「今のやり方と比べなかったこと」)
- R33 (ML-Studio の docs/DESIGN.md) の「手を加えない既製のモデル」の相手の代わりにあたる. 頭は課題のデータで学ぶが, 既製の本体には手を加えない

**判定の指標の向き**

判定 (`verdict.py`) は今, 小さいほど良い指標を前提にしている (`skill_of` は `1 - value / trivial`, `judge_column` は `value >= trivial_value` を赤にする). 型 `assembly` の指標には大きいほど良いもの (`si_sdr`) があるので, 次のように決める.

- 指標の向きは `metric_better` から読む. 大きいほど良い指標では, 差の向きを逆にして判定する
- 0 以上と決まっていない指標 (`METRICS` の `range` の `low` が 0 でないもの. `si_sdr` など) は, 差の割合 (`skill_of`) を出さず, 差の検定だけで判定する. 値が負になると割合の意味が無くなるため
- 出力の部品が名乗る指標 (`cer`, `segment_error`, `si_sdr` など) を `TESTED_METRICS` に足す. 比の指標は, 件ごとの分子の差で検定する

**今の型ごとの雛形との関係**

今の型は, 今の雛形のまま書き出す. 型 `assembly` は, 今の型に当たらず, 出力の部品と作り方の部品がそろう組だけで使う. 今の型を部品の組に移すかは, 部品の組で同じ結果が出ると確かめた後で, 型ごとに決める.

- `project_error` は, 型 `assembly` の組で部品が足りないときに, 枠と部品の名前を添えて止める. 足りないときとは, 出力の部品が無い, 出力の部品がその入力の種類を受けない, 作り方の部品を差せない場合. 今の型の問題の止める文は変えない
- 受け渡しの `assembly` (10 の節の受け渡しの最上位の項目. 型 `assembly` のときだけ. 他は `None`): `output_part` (出力の部品の識別子), `method_part` (作り方の部品. `METHOD_PARTS` のキーの `scratch` か `based`), `shape` (`ITEM_SHAPES` の値), `width` (最後の次元の大きさのキー). 問題の設定で決まるものだけを書く. 役割の項目 `part` と同じ値になるもの (出力の形など) と, 学習のプロジェクトの config で決まるもの (文の戻し方, それで決まる `aligned` と `procedure`) は書かない. 後ろの段階は出力の部品の名前をこの項目から読み, 問題の設定の答えから組み立て直さない (名前を 1 か所で決めるため. 段階をまたぐ約束は ML-Studio の docs/DESIGN.md の R36)

部品の組が今の課題を壊さないことは, 次の 3 つで確かめる.

- 今の雛形の自動のテストを変えずに全て通す
- `skeleton_type` のテストで, 今の型に当たる全ての組 (役割, 出力の形, 正解の種類, 入力の種類, 作り方) を並べ, 返す型が変わらないことを確かめる
- 今の型と同じ組を部品の組でも書き出す. これはテストの中だけで行い, 使う人には出さない. 今の雛形と同じ合成のデータと定義で, 同じ重みのモデルを渡したとき, 次が同じかを見る: 1 件ごとの数と相手の値, 記録する指標の名前, 推論パッケージの出力の形と確認の結果, README の「次にすること」の 2 の出力の大きさ. 学習の後の重みは乱数の使い方で変わりうるので, 学習の結果ではなく同じ重みで比べる. 課題は次の 3 つにする
    - 音声の分類 (低い音と高い音の合成の音声. 一から学習): 1 件の中身で学ぶ入力と, 長さをそろえた音声を見る
    - 表の分類と回帰 (合成の会員の表): 判定の表の分類と回帰の相手, 列ごとのずれの表, 見逃しと空振りの表を見る
    - 画像の分類の頭だけ学習 (図形の問題の例): 作り方の部品と, 微調整の前のモデルを相手にしない場合を見る
