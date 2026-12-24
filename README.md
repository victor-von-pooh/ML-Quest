# ML-Quest

「機械学習を全て GUI 上で行う」取り組みのうち, 「問題の設定」の段階を担当するライブラリ. 課題を分解し, どの部分を機械学習に任せれば課題を解決できるかを決めて, 問題の設定のファイル (`problem.yaml`) に残す. 画面のアプリは [ML-Pathfinder](https://github.com/victor-von-pooh/ML-Pathfinder).

## できること

- **問い**: 決まった順の問いに答えて, `problem.yaml` を埋める. 問いは課題から始まり, 課題の分解, 決めること, 機械学習の役割, 損得と制約, 学習で見る指標, 成功の基準と続く (方策なら最後に, 方策を使ってよいかを誰が決めるかも問う). 機械学習が不要だと分かれば, そこで終える
- **確認**: 答えどうしの食い違いと足りない答えを, `error`, `warning`, `info` の 3 段階で返す. 課題から行動までを要約した文も返す
- **受け渡し**: 後続の段階 (データの分析, モデルの作成・選定, 学習・評価, 推論) が必要とする値, 必要な機能 (強化学習, MuJoCo, ROS 2, CUDA), 方策の安全上の制約, 書き出した学習のプロジェクトの場所をまとめて返す
- **リポジトリからの取り込み**: 使う人のリポジトリの `ml-studio/` に置いた問題のファイル (問題の設定と同じキーの一部) を一覧にして読む. 書き間違えたキーと選択肢に無い値は確認で知らせる
- **データからの候補**: 手元のデータを渡すと, 答えの候補と, 今のやり方での損 (指標の今の値の候補) を返す (ML-EDA を使う)
- **損得の値の幅**: 損得と制約の値を幅の中で変えたとき, 次の値がどう変わるかを返す: 判断に使う値 (置く水準, 得になる確率の下限, 回すしきい値), 件数の上限, データで求めた今のやり方の損
- **雛形**: 学習のプロジェクト ([ML-Found](https://github.com/victor-von-pooh/ML-Found) の雛形. config, 学習のスクリプト, 比較対象との評価の表) を書き出す. 書き出せる課題は次の通り. 「定義を置けば」は, モデルの作成・選定の段階でモデルの定義を置いた場合を指す
    - 列の予測 (表, 時系列, 画像, 文, 音声), 画像の領域と点群, 画像の生成, 表の生成 (合成データ)
    - ランキング: ユーザーごとに上位 K 件のアイテムを並べる. 定義を置けば, ML-Inference のランキングの推論パッケージも作る
    - クラスタリング: 表の行をグループに分け, グループの安定性とグループの要約を出す. 定義を置けば, ML-Inference のクラスタリングの推論パッケージも作る
    - 異常検知: 正常な行が多い表で, 行ごとの異常スコアを求める. 異常スコアはオートエンコーダーか距離に基づく方法で求める. 正解が少しあれば Precision@K と PR-AUC を, 無ければ異常スコアの分布と上位の行の要約を出す. ML-Inference の異常検知の推論パッケージも作る
    - 効果の見積もり: ランダムに割り当てた記録の表から, 顧客ごとの効果を見積もる. 方法は 2 つで, 処置群と対照群に分けた 2 つの予測 (T-learner) か, 処置の列を入力の最後に足した 1 つの予測 (S-learner) を使う. Qini 曲線, Qini 係数, 上位 K 割での効果の差を出し, 推論の段階が読む効果の決め方と行ごとの効果を残す. 定義を置けば, ML-Inference の効果の推論パッケージも作る. 推論での判断は, 効果の上位から, 割り当てる数の上限まで割り当てる
    - 価格の最適化: 試しに値段を変えたときの売れ行きの記録の表から, 値段を入力の最後の列に入れて販売数を学習する. 商品ごとに, 値段の候補のうち, 変える幅の上限を超えず利益が最も大きい値段を選ぶ. 販売数の誤差, 値段の弾力性, 見込みの利益の比較を出し, 推論の段階が読む値段の決め方と, 商品ごとに選んだ値段を残す. 定義を置けば, ML-Inference の値段の推論パッケージも作る. 推論での判断は, 上限の中で利益が最も大きい値段を選ぶ
    - 需要の予測と発注: 商品ごと, 日ごとの販売数の記録の表から, 予測期間の需要の分位点を学習する. 品切れの損と売れ残りの損の比から水準 τ を決め, τ の分位点から在庫を引いて, 上限の中で商品ごとの発注数を決める. 0.5 の分位点の誤差, pinball loss, 発注数による損, 前の期間と同じ数を発注する場合との比較を出し, 推論の段階が読む需要の決め方と発注数を残す. 定義を置けば, ML-Inference の需要の推論パッケージも作る
    - 強化学習: 最良を選ぶ指標は, 既定で報酬 (`reward`). 方策ヘッドは ML-ModelControl の定義で組み, 方策パッケージに定義をコピーする. 安全上の制約も一緒に書き出す
- **段に分けた問題**: 1 回の予測で決まらない課題を, 1 つの問題の中で段に分けて解く. 例えば「3 日後に傘を持っていくか」は, 1 段目で 3 日後の降水量や気温を予測し, 2 段目でその状態から傘が要るかを決める. 前の段の出力の列を次の段の入力の列につなぎ, 学習のプロジェクトは段ごとに書き出す. 段をつないで最終の答えを出すのは推論の段階
- **問題の例**: テストと例のために, 架空の課題の問題の設定を作る. 量を決める予測, 対象を選ぶ分類, 画像の分類, 音声の分類 (既製の重みを元に学ぶ), 効果の見積もり, 機械学習を使わない出口がある. 初めて使う人向けの案内ではない (初めての人には ML-Studio のチュートリアルがある)

## どのアプリから使われるか

| 相手 | 使うもの |
| --- | --- |
| [ML-Pathfinder](https://github.com/victor-von-pooh/ML-Pathfinder) (問題の設定) | 問い (`questions`, `answer`), 確認 (`check`), 要約 (`describe`), データの候補 (`attach_data`, `inspect_data`), 損得の値の幅 (`decision_sensitivity`), 雛形の書き出し (`make_project`, `record_project`), 問題の例 (`example_problem`. テストで使う) |
| ML-Fathom (データの分析) | データの分析の受け渡しの値 (`handoff`), レシピの下書きと反映 (`recipe_from`, `apply_recipe`), グループの選び方の反映 (`apply_group`) |
| ML-CreateArchitecture (モデルの作成・選定) | モデルの作成・選定の受け渡しの値 (出力の大きさ, 役割に合う雛形 `example`. 雛形は `model_example` でも求まる), 学習のプロジェクトにおけるモデルの定義の保存場所 |
| ML-Dashboard (学習・評価) | 学習・評価の受け渡しの値 (雛形を使わない学習でも使う, 監視する指標と向き), 必要な機能, 書き出した学習のプロジェクト, 結果の良し悪しの判定 (`ml_quest.verdict`), 意思決定の境目 (`decision_threshold`. 見逃しと空振りの表の `threshold` と同じ値) |
| ML-Provide (推論) | 損得と制約 (文は `decision_text`), 今のやり方, 元の問題の設定の場所 (`problem_origin`), 結果の良し悪しの判定 (`ml_quest.verdict`), 書き出した学習のプロジェクトの記録 (`project_of`), 有効な問いの答え (`active_value`), 意思決定の当てはめ方 (行動するかを決める境目 `decision_threshold` と, 結論が最新の答えかまとめて振り分けた結果か `conclusion_scope`) |

このライブラリが依存するのは, データの候補を出すときに使う ML-EDA (任意) だけ. 書き出した学習のスクリプトは, ML-EDA, ML-ModelControl, ML-Found, ML-Inference を使う.

## 導入

```bash
pip install "ml-quest @ git+https://github.com/victor-von-pooh/ML-Quest.git"
```

Python 3.10 以上. 依存は PyYAML と pandas だけ. 手元のデータから答えの候補を出す (`attach_data`, `inspect_data`) には, ML-EDA を入れる (`pip install "ml-quest[data] @ git+..."`. 画像を読む Pillow と, WAVE 以外の音声 (FLAC, MP3 など) を読む soundfile も入る).

## 使い方

```python
from ml_quest import (
    answer, check, describe, handoff, make_project, new_problem,
    questions, record_project, save_problem
)

# 問いの順に答える (questions で, 問いの並びと, 今答える必要があるかが分かる)
problem = new_problem("総菜を作る量")
problem = answer(problem, "issue.owner", "店長")
problem = answer(problem, "issue.pain", "総菜の廃棄が多く, 夕方には品切れも出る")
# ... (問いの全ては docs/DESIGN.md の「問題の設定の形」)

# 足りない答えと食い違い (error, warning, info)
for item in check(problem):
    print(item["level"], item["id"], item["message"])

# 課題から行動までの要約と, 後続の段階ごとの値
print("\n".join(describe(problem)))
stages = handoff(problem)   # 中身は下の表

# 学習のプロジェクト (ML-Found の雛形) を書き出し, その場所の記録 (データセットとモデルの定義の保存場所も含む) を保存する
save_problem(problem, "/work/problem.yaml")
make_project(problem, "/work/my_project", origin="/work/problem.yaml")   # コピーに元の場所 (origin) を残す
problem = record_project(problem, "/work/my_project")
save_problem(problem, "/work/problem.yaml")
```

`handoff` が返す値は次の通り.

| キー | 中身 |
| --- | --- |
| `part`, `data`, `model` | 段階ごとの値. `model` には雛形の名前 `example` も入る |
| `training` | 監視する指標 `monitor` と向き `mode` |
| `inference` | 推論の値. バックテストで求めるガードレール指標 `guard` と, 求める量 `counted` も入る |
| `requires` | 必要な機能 |
| `needs` | 段階ごとの要否 (`stage_needs` と同じ) |
| `policy` | 方策の安全上の制約 |
| `rank` | ランキングの課題の, 反応の表の列と件数 |
| `group` | クラスタリングの課題の, グループ分けに使う列, グループの数, 安定性の求め方 |
| `uplift` | 効果の見積もりの, 処置, 結果, 列, 上位の割合, 効果の決め方 (T-learner か S-learner. 既定は T-learner). 推論での判断は, 効果の上位から割り当てる判断 `{"type": "treat", "budget": ...}` |
| `price` | 価格の最適化の, 値段, 販売数, 原価, 商品の id の列と, 予測に使う列. 推論での判断は, 利益が最も大きい値段を選ぶ判断 `{"type": "price", "candidates": [...], "max_change": ...}` |
| `demand` | 需要の予測と発注の, 商品の id, 日付, 販売数, 在庫の数の列, 予測期間の日数, 学習する水準. 推論での判断は, 損の比で発注数を決める判断 `{"type": "order", "shortage_cost": ..., "holding_cost": ..., "max_order": ...}` |
| `project` | 書き出した学習のプロジェクト |

学習のプロジェクトと実験にコピーした問題の設定は, 元の場所がある. 推論の段階は `problem_origin(load_problem(コピー))` で元のファイルを見つけ, コピーの後に直した損得を読む.

手元のデータは, 課題, 指標, 分解, 決めること (1 から 4) に答えた後, 機械学習の役割 (5) で渡す. コピー先を渡すとデータをコピーし, コピーした場所, 元の場所, ML-EDA での読み方を記録する.

```python
from ml_quest import COPY_NAME, answer, attach_data, inspect_data, inspect_key

problem = attach_data(problem, "/data/sozai.csv", copy_to="/work/problem/data")   # コピーし (コピー先は絶対パス), 場所, 読み方, 列の名前を記録する
# 推定が外れるファイルは, 代わりに ML-EDA の load_data の読み方の設定を渡す
# problem = attach_data(problem, "/data/sozai.csv", copy_to="/work/problem/data", options={"sep": ";", "encoding": "cp932"})
problem = answer(problem, "action.current", {"type": "lag", "periods": 7})   # 今のやり方 (前の週の同じ曜日と同じ)
found = inspect_data(problem)    # 概要, 答えの候補, 確認の結果, 今のやり方の損 (指標の今の値の候補)
found["key"] == inspect_key(problem)   # 覚えておいた結果が, 今の問題の設定とデータに対するものか (変われば False)
COPY_NAME.fullmatch("5a75d2e92f54")    # attach_data が作る, コピー先のサブディレクトリの名前の形 (12 桁の 16 進数)
```

課題をリポジトリで既に整理しているなら, リポジトリの直下の `ml-studio/` に問題 1 つにつき YAML を 1 つ置き, 問題の設定のファイルと同じキーで答えを書ける (全てを書かなくてよい). データの場所はリポジトリの直下からの相対パスで書け, 段に型 (`type`) を書けば型の答えが入る. 書き間違えたキーと選択肢に無い値は `check` が warning で知らせる. 約束は docs/DESIGN.md の 2 の節の「リポジトリに置く問題のファイル」.

```python
from ml_quest import list_repository_problems, question_table, read_repository_problem

for item in list_repository_problems("/work/asr"):   # ml-studio/ の .yaml と .yml (読む名前 file, 場所 path, 書いた名前 name, 読めない理由 error)
    print(item["file"], item["name"], item["error"])
problem = read_repository_problem("/work/asr", "asr.yaml")   # ml-studio/ の中のファイルだけを読む. 問題の設定 (コピー. 残りの問いは画面で答える)
rows = question_table()   # 手引きに載せる「キー, 問い, 選べる値」の表 (段の問いは ml.parts.N.<名前>)
```

損得の値に自信が無ければ, 幅を渡して結論がどう変わるかを見る (値は 1 つずつ変え, 他の値は今のまま). 下の例の `under_cost` と `over_cost` は, 量を決める型の問題の項目 (型ごとの項目は `SENSITIVITY_FIELDS`). 行動の件数と量そのもの (予測が必要) と, 対象を選ぶ型の得は出さない. 次の場合は `ValueError` になる: 意思決定しない問題の設定, 損得と制約に直すべき所がある場合, 幅を渡せない項目, 列で書いた項目, 幅のエラー, 点の数 (`points`) が 2 から 21 の外. エラーメッセージでは, 項目を日本語の名前で書き, キーを添える. 詳しくは [docs/DESIGN.md](docs/DESIGN.md) の 7 節の「損得の値の幅」:

```python
from ml_quest import SENSITIVITY_FIELDS, decision_sensitivity

result = decision_sensitivity(problem, {"under_cost": [100, 300], "over_cost": [100, 200]})
for field in result["fields"]:
    print(field["sentence"])   # 置く水準と, データで求めた今のやり方の損の変わり方
    # 点ごとの結論は field["points"] (値, 判断に使う値 rule, 今のやり方の損 loss. 振り分けは best と名前 best_label)
SENSITIVITY_FIELDS["select"]   # 型ごとの幅を渡せる項目
```

データの分析の段階とつなぐ部品 (システム全体で使う):

```python
from ml_quest import apply_recipe, recipe_from

start = recipe_from(problem)        # データの読み方と, ML-EDA のレシピの雛形 (目的変数, タスク, 除く列, 過去の値, 分割)
result = apply_recipe(problem, recipe)   # 目的変数とタスクを反映し, 列の使い方の食い違いと, 選ぶ問いを返す
```

「予測する」の役割で, 正解の種類が画像の領域か点群の場合, `recipe_from` は `export` に設定の下書きを入れて返す. これは ML-EDA でファイルの組を書き出す関数 (`export_image_masks`, `export_capture_clouds`) の設定で, 入力と正解のフォルダ, 分割, グループ, 正解の出どころ, 他の引数を含む. `apply_recipe` はその設定を受け付け, 問題の設定に反映する. 他の引数 (`options`) には, 1 件ごとの前処理 (`item_steps`. `{"image": [{"op": "resize", "width": 64, "height": 64}]}` など) も入れられる. 手順を渡すと ML-EDA はデータセットをバージョン 3 で書くので, 反映した設定から同じデータセットを作り直せる.

「クラスタリング」の役割で学習する場合は, グループ分けのタブで変えた選び方を `apply_group` で反映する:

```python
from ml_quest import apply_group

result = apply_group(problem, {"columns": ["spend", "visits"], "k": 5})   # 渡したキーだけを ml.parts.<n>.group に反映し, 変えた点を説明する文を返す
```

キーは `columns`, `id`, `k`, `stability` (受け渡しの `group` と同じ形). 反映した後の問題の設定が, クラスタリングの確認 (使えるデータの列, 列の名前の決まり `GROUP_TAKEN` と `GROUP_ASSIGNED`, グループの数) を通らなければ, 反映せずにエラー (`ValueError`) にする.

必要な機能 (強化学習, MuJoCo, ROS 2, CUDA) は, 答えの途中でも求められる. 名前は ML-Found の登録簿 (`describe_requirements`) と同じなので, 画面は導入方法のカードを早めに出せる.

```python
from ml_quest import FEATURES, required_features

required_features(problem)   # 例: ["rl", "mujoco"]
```

段に分けるときは, 機械学習の役割を答えた後に `add_part` で段を足す. 段ごとの問いの識別子は段の番号を持つ (`ml.parts.1.task`, `ml.parts.1.information.known` など). 受け渡しと雛形の書き出しは段を選んで行う. 最後でない段は意思決定しないので, 学習の結果と比べる相手を段ごとに `ml.parts.<番号>.current` に書く (書き方は `action.current` と同じ). 段の雛形はそれと比べる.

```python
from ml_quest import add_part, answer, chain_of, handoff, make_project

problem = add_part(problem, "傘")           # 2 段目を足す
problem = answer(problem, "ml.parts.1.from", [
    {"part": "1 段目", "output": "降水量", "column": "降水量"},
])                                           # 前の段の出力を入力につなぐ
problem = answer(problem, "ml.parts.0.current", {"type": "lag", "periods": 3})
                                             # 1 段目の比べる相手 (3 日後も今日と同じ)
problem = answer(problem, "action.part", "傘")   # 最終の答えを決める段
handoff(problem, "傘")                       # 段の受け渡しの値と段のつなぎ
make_project(problem, "/work/umbrella", part="傘")   # 段の学習のプロジェクト
chain_of(problem)                            # 推論の段階が段をつなぐための値
```

テストと例のための問題の設定 (架空の課題. 問題の例) は `example_problem` で作れる. `EXAMPLES` のキーが問題の例の名前で, 各アプリのテストもこの名前で使う. 問題の例は次の通り.

- 量を決める予測 (総菜を作る量)
- 対象を選ぶ分類 (解約の引き止め)
- 学習する画像の分類 (図形の写真の仕分け. 丸と四角. 仕分けの結果をそのまま使い, 意思決定は「しない」)
- 既製の重みを元に学ぶ音声の分類 (話した数字の聞き分け. 1 桁ずつの録音から 0 から 9 を当てる. 作り方は一部の微調整で, レシピの下書きに `openai/whisper-tiny` の特徴の抽出が入る)
- 今ある記録からの効果の見積もり (クーポンを配る相手. 配る上限は 100 枚 (例の値))
- 機械学習を使わない出口 (問い合わせの振り分け)

```python
from ml_quest import EXAMPLES, example_problem

problem = example_problem("総菜を作る量")
```

書き出した雛形の README には, 次にすること (データの分析で選ぶ値, モデルの入力の形と出力の大きさ, 学習の起動, 推論パッケージの登録) が書かれる. 学習のスクリプトは ML-EDA, ML-ModelControl, ML-Found, ML-Inference を使う. config の `requires` にはその名前 (ML-Found の登録簿の `eda`, `modelcontrol`, `inference`. 画像の生成で最良を選ぶ指標が FID なら `fid` も) を書くので, ML-Found が学習の前に, 足りないものと導入方法を示す.

列の予測の分類と回帰では, 学習のスクリプトが結果の良し悪しを判定するための数を書く. テストデータ (無ければ検証データ) で, 常に同じ答え (分類は学習データの最頻値, 回帰は学習データの平均値, 中央値, 最頻値) を返すモデルと今のやり方の両方と比べた数を, `evaluations/trivial_test.json` (無ければ `trivial_valid.json`) に書く. 学習・評価の段階 (ML-Dashboard) と推論の段階 (ML-Provide) は, これを `ml_quest.verdict` に渡して結果の良し悪しを判定する. 同じ表には, 問題の設定で選んだ指標 (MAE, RMSE, cross-entropy loss, accuracy) で正解の列ごとに比べた数も書く. 判定は, この数で列ごとに決め, 全体は一番悪い列の判定にする. 問題の設定に今のやり方をデータで書き, データを渡していれば, 学習のスクリプトは検証データとテストデータで今のやり方と比べた評価の表 (`evaluations/baseline_valid.json` など) を書く. 画像, 文, 音声, 画像の領域と点群では, 今のやり方をデータ上で再現できない. その場合は, 今のやり方での指標の値 (`ml.parts.0.evaluation.current`) を, テストデータでのモデルの値と並べて `evaluations/baseline_test.json` に書く. この値は, 人の目視や今の仕組みでの値が分かれば答えるもので, 求め方と単位はモデルの値に合わせる. 別のデータで求めた値との比較なので, 目安として使う. この値は結果の良し悪しの判定の相手にもなる (`trivial_test.json` の最後の行).

### 書き出せる雛形

- **列の予測**: 分類, 回帰, 時系列の予測. 表と時系列のほか, 画像, 文, 音声, 点群のデータの分類も書き出せる (文は, 学習に使ってよい列を文の列だけにした表も含む). これらでは, README が 1 件ずつの中身で学習する案内になる
- **音声, 文, 画像から文を出す** (「予測する」で, 正解の種類と出力の形が文, 入れたデータが音声, 文, 画像のどれか. 文字起こし, 翻訳, 画像の説明文. 型 `assembly`): 共通の骨に出力の部品「文」と作り方の部品を差して書き出す. 既製の重みを元に学ぶなら, ML-ModelControl に同梱の例を勧める. 音声は `pretrained_speech_to_text` (既製の Whisper), 文は `pretrained_text_to_text` (日本語を英語に訳す既製の Marian), 画像は `pretrained_image_to_text` (画像に説明文を付ける既製のモデル. ViT と GPT-2 を組んだもの). 文と画像のフォルダでは, 正解の文をフォルダの `metadata.csv` (`file_name` と正解の文の列) から読む. レシピの下書きは, 正解の文を番号にする手順 (`target_steps` の `pretrained_tokenizer`. 勧める例と同じモデルの tokenizer) と, 同じモデルの 1 件ごとの前処理 (音声は特徴の抽出, 文は tokenizer, 画像は画像の前処理 `pretrained_image_processor`) を持つ. 学習では教師の文を 1 つずらして渡し, 位置ごとの cross-entropy を小さくする (監視は `valid/loss`). 学習の後に, 始まりの番号から 1 語ずつ生成した文を CER で数え, 学習用で最も多い文を常に返すモデルと, 微調整の前の既製のモデルと比べた判定の表を書く. 学習用の正解の文が空白で単語に区切られていれば, WER も参考として添える (判定は CER のまま)
- **音声の中の時間の区間** (「予測する」で, 正解の種類と出力の形が時間の区間, 入れたデータが音声. 話した区間や鳥の声の区間のように, いつからいつまで何が起きたか. 型 `assembly`): 共通の骨に出力の部品「時間の区間」と作り方の部品を差して書き出す. 正解は, 音声のフォルダの区間の表 `segments.csv` (列 `file_name`, `start`, `end`, `label`. 秒) から ML-EDA の読み込みが作る列 `segments`. レシピの下書きは, 区間を刻みごとのクラスにする手順 (`target_steps` の `segment_frames`) と, 音声を先頭から決まった秒にそろえる 1 件ごとの前処理 (既製の重みを元に学ぶなら同じモデルの特徴の抽出 `pretrained_feature_extractor`, 一から学ぶなら `fix_length`) を持つ. そろえる秒は 10 秒にしてあるので, 音声の長さに合わせて変える. 推論でも音声の先頭からそろえた秒までしか見ないので, それより後ろの区間は出ない. 既製の重みを元に学ぶなら, ML-ModelControl に同梱の例 `pretrained_audio_segments` を勧める (既製の wav2vec2-base が出す刻みごとの隠れ状態を正規化し, 刻みごとの全結合でクラスの logits を出す. 頭の出力の大きさは, モデルの作成・選定の段階でデータセットのクラスの数になる). 学習では, 正解の刻みをモデルの出力の刻みに合わせ, クラスごとの二値の cross-entropy を小さくする (監視は `valid/loss`). 学習の後に, 出力を区間に戻して (config の `output.threshold` と `output.min_seconds`. 空なら ML-Inference の既定) 区間の誤り率 (`segment_error`. クラスごとに食い違う秒の和を正解の区間の秒で割った値) で数え, 学習しない相手 (学習用で半分以上の刻みで立つクラスごとに音声の全体をそのクラスの区間にする. そのようなクラスが無ければ区間を出さない) と, 一部か全体の微調整なら頭だけ学習したモデルと比べた判定の表を書く. クラスごとの秒の表 (`evaluations/segment_errors_<分割>.json`) と, 時間の区間を出す推論パッケージ (バージョン 21) も作る
- **音声の雑音の除去** (「予測する」で, 正解の種類と出力の形が音声, 入れたデータが音声. 雑音の入った音声から雑音を除く. 型 `assembly`): 共通の骨に出力の部品「雑音の除去」と作り方の部品を差して書き出す. 雑音の入った音声を 1 つのフォルダに置き, 同じフォルダの `metadata.csv` の `file_name` の列で指す. 正解の列 (問題の設定の `target.column`) には, 雑音の無い正解の音声のフォルダからの相対パスを書く. レシピの下書きは, 正解の音声を入力にそろえる手順 (`target_steps` の `align_audio`) と, 16 kHz の 1 チャンネルにして 4 秒にそろえる 1 件ごとの前処理 (`resample`, `mix_channels`, `fix_length`) を持ち, 正解の音声ごとに分ける (1 つの正解の音声に違う雑音を足した件を同じ分割に入れる). そろえる秒は音声の長さに合わせて変える. 一から学ぶなら, ML-ModelControl に同梱の例 `denoise_audio` を勧める (1 次元の畳み込みで雑音にあたる差分を推定し, 入力の波形に足す). 学習では波形の L1 を小さくし, SI-SDR (`si_sdr`. 出力の音声を正解の音声に比例する成分と残りの成分に分けたエネルギーの比. dB. 大きいほど良く, 負の値もとる) を記録する (最良を選ぶ指標の既定. 監視は `valid/si_sdr`). 学習の後に, 件ごとの SI-SDR を入力をそのまま返すモデルと比べた判定の表を書き, 音声を出す推論パッケージも作る
- **画像の領域と点群** (「予測する」で, 正解の種類が画像の領域か点群): ML-EDA のファイルの組のデータセット (バージョン 2 か, 1 件ごとの前処理をかけたバージョン 3. `export_image_masks`, `export_capture_clouds`) で学習する. 渡したデータセットをプロジェクトにコピーし, 仮のモデル (目印は TODO), loss, 指標 (領域は交差エントロピーと IoU, 点群は Chamfer) を書く. config の `model.spec` は `models/model.yaml`. そこに ML-ModelControl の定義を置けば, そのモデルで学習し, 学習の後に ML-Inference の推論パッケージも実験の中に作る (定義を置くまでは仮のモデルで学習する). 学習の後に, 検証データの数件の入力, 予測, 正解を, ML-Found の見本 (`samples/`) に書く
- **画像の生成** (「生成する」で, 正解の種類と出力の形が画像. 条件の無い生成): 画像のフォルダから, 目的変数の無いレシピ (`task: none`) で書き出した ML-EDA のデータセットを使う. 拡散モデル (ノイズを加えた画像と時刻から, 加えたノイズを予測する) を, ML-Found の重みの指数移動平均 (`trainer.ema`) 付きで学習する. 評価には loss と, 生成した画像の見本を使う. 最良を選ぶ指標に FID を選ぶと, 検証で生成した画像の FID も求めて選ぶ (ML-Found の追加の依存 `fid`). 定義を置けば, ML-Inference のノイズだけを入力にする推論パッケージ (件数と乱数の種から画像を生成する) も作る. 実験の `task.yaml` には, 正解の種類 (`image`), 正解の出どころ, 学習に使ったデータセットの場所と名前を書く. 正解の出どころは, 問題の設定で正解の出どころが自分自身なら, 学習した画像そのものが正解なので `self`, それ以外は `unknown`
- **表の生成** (「生成する」で, 正解の種類と出力の形が表. 既存の表に似た行を作る合成データ): 表のファイルから, 目的変数の無いレシピ (`task: none`) で書き出した ML-EDA の表のデータセットを使う. 数値の列は標準化, カテゴリの列はワンホットエンコードし, 画像の生成と同じ拡散モデルで学習する. 検証データとテストデータで, 生成した表と本物の表の列ごとの分布の近さを求め, 生成した表の見本 (CSV) を書く. 近さは, 数値の列では KS 統計量と Wasserstein 距離, カテゴリの列では全変動距離で求める. 最良を選ぶ指標 `column_distance` は, KS 統計量と全変動距離の列ごとの平均. 定義を置けば, ノイズだけを入力にする推論パッケージ (バージョン 7) も作る. このパッケージは実験の列のエンコード `table_columns.json` をコピーし, 件数と乱数の種から, 列の名前と値の表を返す (バージョン 7 の推論パッケージを作れる ML-Inference が必要). `task.yaml` の正解の種類は `table` で, 出どころとデータセットは画像の生成と同じく書く. 予測の表の列と重なる名前の列 (`sample`, `status`, `prediction` など) があれば, 学習の前に止まり, `drop_columns` で除くか名前を変えるよう案内する. モデルの入力と出力の次元 (エンコード後の列数) は, 学習の前に `table_encoding(problem, データセットの場所)` で求められる. 返すのは `width`, 数値とカテゴリの列の数, 列ごとのエンコード (表の生成でなければ `None`. ML-EDA が必要)
- **ランキング** (ユーザーとアイテムの反応の記録から, ユーザーごとに上位 K 件のアイテムを並べる): 反応の表を使う. 反応の表は 1 行が 1 つの反応で, 問いで答えたユーザー, アイテム, 時刻の列と, 任意の反応の強さの列 (0 より大きい行だけを反応とみなす) がある. 渡した表は `data/` にコピーし, 渡していなければ `outputs/interactions.csv` に置く. 表を時刻の順に学習用, 検証用, テスト用に分け, 2 タワーモデルを, バッチ内の他のアイテムと比べる交差エントロピーで学習する. 2 タワーモデルはユーザーとアイテムの番号のワンホットを入力とし, ML-ModelControl に同梱の例 `two_tower_retrieval` の大きさを合わせて使える (定義が無いうちは仮のモデル). 入力の大きさになるユーザーとアイテムの数は, 学習の前に `rank_encoding(problem, 反応の表の場所)` で求められる. 返すのは `users`, `items`, 分割ごとの反応の行の数 (ランキングの課題でなければ `None`. ML-EDA が必要). 検証のたびと学習の後に, それより前の分割で反応していないアイテムへの反応を正解として, 上位 K 件の Recall@K と NDCG を求める. 結果は, 学習データで反応の多い順 (人気順) の場合と並べて, `evaluations/ranking_valid.json` と `ranking_test.json` に書く. 実験には, 学習した重みと, ユーザーとアイテムの番号の表 (`rank_index.json`) が残る. 定義を置けば, ランキングの課題の推論パッケージ (バージョン 8) も実験の中に作る. このパッケージは番号の表とアイテムの埋め込みの索引があり, ユーザーごとに上位 K 件のアイテムと点数を返す (定義の出力に `user_embedding` と `item_embedding` が必要. バージョン 8 の推論パッケージを作れる ML-Inference が必要)
- **クラスタリング** (正解の無い表の行を, 人が解釈できるグループに分ける): 1 行が 1 つの対象の表を使う. 表は, 問いで答えたグループ分けに使う列がある (数値の列は標準化し, 他の列は値ごとに 0 と 1 の列にする). 渡した表は `data/` にコピーし, 渡していなければ `outputs/rows.csv` に置く. 表をランダムに学習用と検証用に分け, 対照学習で埋め込みを学習する. 対照学習では, グループ分けに使う列の一部を他の行の値に置き換えた 2 通りの崩し方を近づける (カテゴリの列は, 値ごとの 0 と 1 の列をまとめて置き換える). モデルには, ML-ModelControl に同梱の例 `contrastive_encoder` の大きさを合わせて使える (定義が無いうちは仮のモデル). 埋め込みは k-means で, 答えた数のグループに分ける. 検証のたびにシルエット係数を求める. 学習の後に, 次の 2 つを書く
    - `evaluations/group_stability.json`: グループの安定性 (乱数の種か標本を変えて作り直したグループとの一致度. 調整ランド指数). 列の特徴をそのまま分けたグループの値と並べる. 作り直すのは k-means だけで, 埋め込みは学習した重みのまま (エンコーダの学習の揺れは含まない)
    - `evaluations/group_summary.json`: グループの要約 (グループごとの行の数, 割合, 安定性, 列の平均か最頻値). 要約の行は, ML-EDA のグループの要約 (`describe_groups`) の行と同じ形

    ガードレール指標は問わない. 実験には, 学習した重み, 行ごとのグループの割り当て (`group_assignments.csv`), 列のエンコードとグループの中心 (`group_centers.json`) が残る. 定義を置けば, クラスタリングの推論パッケージ (バージョン 9) も実験の中に作る. このパッケージは列のエンコード, グループの中心, 学習時のグループの安定性と要約があり, 新しい行を最も近いグループに割り当てて, グループの要約を返す (バージョン 9 の推論パッケージを作れる ML-Inference が必要)
- **強化学習** (「効果を見積もる」で, 方策の役割): 答えた Gymnasium の環境の登録名 (無ければ, 書き出した自作の環境の雛形 `env.py`) を使い, ML-Found の強化学習で方策を学習する (`RolloutLoader` と, 番号で選ぶ行動なら `ReinforceStep`, 連続の行動なら `ActorCriticStep`). 方策は, 問題の設定の安全上の制約とともに方策パッケージ (`policy/`) に書き出し, 制約を当てたまま環境で確認する
- **異常検知** (「予測する」で, 正解の種類が異常. 正常な行が多く, 異常の正解が無いか少しだけある表): 次の答えから, ML-EDA の異常検知の表 (`task: anomaly`. `recipe_from` が雛形を返す) を読む学習のスクリプトを書き出す: 異常スコアに使う列, 異常の正解の列 (正解が少しある場合), 行の id の列, 異常スコアの決め方 (`ANOMALY_SCORES`), 回せる件数の上限 (人が 1 回に確認する件数). 異常スコアの決め方は, 正常な行だけで学習するオートエンコーダーの再構成誤差 (`autoencoder`) か, 学習データの正常な行の中心からの距離 (`distance`). オートエンコーダーには, ML-ModelControl に同梱の例 `tabular_autoencoder` の大きさを合わせて使える (定義が無いうちは仮のモデル). 学習の後に, 分割ごとに評価を `evaluations/` に書く. 異常の行があれば上位 K 件 (K は回せる件数の上限) の precision と PR-AUC (ML-Found の `precision_at_k` と `average_precision`), 無ければ異常スコアの分布と上位の行の要約を書く. 実験には, 行ごとの異常スコア `anomaly_scores.csv`, 推論の段階が読む異常スコアの決め方 `anomaly_scorer.json` (バージョン `format_version` 1), 前処理のレシピのコピー `anomaly_recipe.yaml` を残す. また, ML-Inference の異常検知の推論パッケージを実験の `inference/` に作る (オートエンコーダーでは, 定義を置いた場合だけ). 渡した表で, 推論パッケージの異常スコアが実験の異常スコアと一致するかも確認する. 受け渡しでの推論の判断は, 回せる件数の上限だけがある振り分け (`{"type": "triage", "capacity": ...}`. ML-Inference の異常検知の推論パッケージが読む形)
- **効果の見積もり** (「効果を見積もる」で, 方策ではなく, 今ある記録 (`collect: log`) から効果を見積もる): 次の答えから, ML-EDA の介入の記録の表 (`task: uplift`. `recipe_from` が雛形を返す) を読む学習のスクリプトを書き出す: 処置の列, 結果の列と種類 (`UPLIFT_OUTCOMES`. 0 と 1 の `binary` か, 金額の `amount`), 行の id の列, 見積もりに使う列, 評価の上位 K 割の K, 割り当ての判断 (`action.decision` の `{"type": "treat", "budget": ...}`. 割り当てる数の上限). モデルは, 入力 `x` から, 処置したときの予測 `treated` と処置しないときの予測 `control` を出す定義. ML-ModelControl に同梱の例 `tabular_uplift` の大きさを合わせて使える (定義が無いうちは仮のモデル). 処置群の行は `treated` だけに, 対照群の行は `control` だけに loss を付けて学習し, 検証のたびに Qini 係数 (`valid/qini`) を求める. 学習の後に, 検証データとテストデータの分割ごとに, Qini 係数と上位 K 割での効果の差 (ML-Found の `qini_coefficient` と `uplift_at_k`) を `evaluations/uplift_<分割>.json` に, Qini 曲線 (`qini_curve`) を `evaluations/qini_curve_<分割>.json` に書く. 実験には, 行ごとの効果 `uplift_effects.csv`, 推論の段階が読む効果の決め方 `uplift_estimator.json` (バージョン `format_version` 1), 前処理のレシピのコピー `uplift_recipe.yaml` を残す. 定義を置けば, ML-Inference の `make_uplift_bundle` で効果の推論パッケージ (バージョン 12) を実験の中の `inference/` に作る (渡した表があれば, 推論パッケージの効果を `uplift_effects.csv` と行の id で比べる)
- **価格の最適化** (「効果を見積もる」で, 今ある記録で値段を変えた): ML-EDA の値段を変えた記録の表 (`task: price`. `recipe_from` が雛形を返す) を読み, 値段を入力の最後の列に入れて販売数を予測する学習のスクリプトを書き出す. モデルは, 入力 `x` から販売数の予測 `units` を出す定義. ML-ModelControl に同梱の例 `tabular_price` の大きさを合わせて使える (定義が無いうちは仮のモデル). 検証のたびに, 記録の値段での販売数の MAE (`valid/mae`) を求める. 学習の後に, 商品ごとに値段の候補 (今の値段に対する変える割合) のうち, 変える幅の上限を超えず見込みの利益が最も大きい値段を選ぶ. 検証データとテストデータの分割ごとに, 販売数の MAE と RMSE, 弾力性, 選んだ値段と今の値段での見込みの利益を `evaluations/price_<分割>.json` に書く. 実験には, 商品ごとの選んだ値段 `price_choices.csv`, 推論の段階が読む値段の決め方 `price_estimator.json`, 前処理のレシピのコピー `price_recipe.yaml` を残し, ML-Inference の `make_price_bundle` で値段の推論パッケージ (バージョン 13) を実験の中の `inference/` に作る. 受け渡しでの推論の判断は, 値段の候補と変える幅の上限 (`candidates`, `max_change`)
- **需要の予測と発注** (「予測する」で, 正解の種類が予測期間の需要): ML-EDA の需要の記録の表 (`task: demand`. `recipe_from` が雛形を返す) を読み, 発注を決める日の行ごとに, 予測期間の需要を, config の `demand.levels` に書いた水準ごとの分位点で予測する学習のスクリプトを書き出す. モデルは, 入力 `x` から水準の小さい順の分位点 `quantiles` を出す定義. ML-ModelControl に同梱の例 `tabular_demand` の大きさを合わせて使える (定義が無いうちは仮のモデル). loss は ML-Found の `PinballLoss` で, 検証のたびに 0.5 の分位点の MAE と pinball loss (`valid/mae`, `valid/pinball_loss`) を求める. 学習の後に, 品切れの損と売れ残りの損の比から決まる水準 τ の分位点から在庫の数を引き, 上限の中で発注の数を決める. 検証データとテストデータの分割ごとに, MAE, pinball loss, 発注の数での損, 前の期間と同じ数を発注した場合の損を `evaluations/demand_<分割>.json` に書く. 実験には, 発注を決める日の行ごとの発注の数 `demand_orders.csv`, 推論の段階が読む需要の決め方 `demand_estimator.json`, 前処理のレシピのコピー `demand_recipe.yaml` を残し, ML-Inference の `make_demand_bundle` で需要の推論パッケージ (バージョン 14) を実験の中の `inference/` に作る. 受け渡しでの推論の判断は, 発注の判断の損と上限 (`shortage_cost`, `holding_cost`, `max_order`)

書き出せない理由は `project_error(problem)` で分かる. 答えの組み合わせのために書き出せないときは, `project_finding(problem)` がその理由を `check` と同じ形の 1 件で返す. `id` は直すときに変える問い. まだ答えていない問いがあっても, 答えた問いだけで決まれば返す. 段に分けた問題では `project_finding(problem, part=1)` のように段を選ぶと, その段の理由を, 場所を段の問いにして返す (段を選ばないと `None`).

確認で見つかった直すべき所 (`error`) のうち, 雛形は組めるものが残っていると, `make_project` は書き出さない. 該当するのは, 問題の設定の `check` が返す成功の基準や損得などの `error` と, 渡したデータの確認 `inspect_data` が返す辞書の `findings` の `error`. 残ったまま書き出すなら, 「それでも書き出す」として `accept_errors=True` を渡す. そのときは, 書き出した時点で残っていた直すべき所の一覧を README の最後に書く. 残っているものは `open_errors(problem)` で分かる. 覚えておいた `inspect_data` の結果を `inspected` に渡せば, 分析し直さない (結果の目印 `key` が今の問題の設定とデータのものでなければ, 求め直す). 損得と制約に直すべき所が残る場合は, 意思決定の既定値を付けずに推論パッケージを作る雛形にする. 書き出した後のレシピの下書き (`recipe_from`) も止まらず, 残っている直すべき所を `notes` に出す. 推論の段階に渡す値 (`handoff`) は, 直すまで作れない. 目的変数が無いなど, 雛形を組めない `error` がある場合は, 指定しても書き出さない. 渡したデータの確認には ML-EDA が必要で, 無ければ「データを読めません」が直すべき所に入る (`ml-quest[data]` で入れると消える).

雛形の学習のスクリプトがモデルの定義に求める, 入力と出力の名前と, 入力の形の最後の次元の大きさ (雛形の約束) は, `model_contract` で読める. モデルの作成の段階は, 定義を保存する前に `check_model_contract` で確認できる. 返すのは, 直す場所 `id` と文. 最後の次元の大きさはデータセットから求めて渡す. キーは, ML-ModelControl に同梱の例で書き換える引数と同じ名前. 約束の無い雛形 (列の予測, 画像の領域と点群, 異常検知の距離に基づく異常スコア) では, `None` と空を返す (詳しくは [docs/DESIGN.md](docs/DESIGN.md) の「雛形の約束」).

```python
from ml_quest import check_model_contract, model_contract

contract = model_contract(problem)   # 例: 異常検知のオートエンコーダーは, 入力 x (features: 学習に使う列の数) と出力 recon
for item in check_model_contract(problem, spec, {"features": 12}):   # spec は ML-ModelControl の定義を読んだ辞書
    print(item["id"], item["message"])   # 例: inputs.x 入力 x の最後の次元の大きさを学習に使う列の数 12 にしてください (今は 16)
```

## 文書

- [docs/DESIGN.md](docs/DESIGN.md): 今の設計と決まり, 他のリポジトリとの約束 (問題の設定の形とバージョン)
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
