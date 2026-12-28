# ML-Quest

「機械学習を全て GUI 上で行う」取り組みのうち, 「問題の設定」の段階を担当するライブラリ. 課題を分解し, どの部分を機械学習に任せれば課題を解決できるかを決めて, 問題の設定のファイル (`problem.yaml`) に残す. 画面のアプリは [ML-Pathfinder](https://github.com/victor-von-pooh/ML-Pathfinder).

## できること

- 課題から始まる決まった順の問いに答えて, `problem.yaml` を埋める. 機械学習が不要だと分かれば, そこで終える. 答えは, 使う人のリポジトリに書いておいたファイルからも読める
- 手元に残したいもの, 材料, 出すものの形, 手がかりの組み合わせで課題を書く. 予測のほか, 表現の学習, 3D の再構成, 動きの制御, 組合せの最適化なども書ける. 合う雛形が無い課題では, 近い雛形のコードを黙って書き出さず, 何が足りないかを返し, 「式で組み立てる」を案内する
- 答えどうしの食い違いと足りない答えを確かめ, 課題から行動までの筋道を要約した文を返す
- 手元のデータから答えの候補を出す. 損得と制約の値を幅の中で変えたとき, 結論がどう変わるかも返す
- 後続の段階 (データの分析, モデルの作成・選定, 学習・評価, 推論) が必要とする値をまとめて返す
- 同じ評価で測った結果をまとめ, 数の幅と, 同じ件どうしの差を出す. それをもとに, 使ってよいか, どれにするかの答えと, 言い切るのに何が足りないかを返す
- 学習のプロジェクトの雛形を書き出す. 列の予測のほか, 数値の配列 (温度や流れの場, 複素数で表す電波や光の波など) の予測, 生成, ランキング, クラスタリング, 異常検知, 効果の見積もり, 価格の最適化, 需要の予測と発注, 強化学習, ロボットの実演をまねる学習などの雛形がある. 値やクラスを当てる課題では, 画像と表の列, 画像と文のように, 1 件ごとに種類の違う材料を 2 つ以上使える. ロボットの実演は, LeRobot の形のフォルダを入れると, 正解にする行動, 学習に使う列, 実演ごとの分割が決まる
- 合う雛形が無くても, 使うもの (範囲, 求める値, モデル, 入れたデータなど) と, 小さくする式と守る条件を 1 行ずつ書けば, 学習のプロジェクトを書き出す. 物理の方程式, 最適な配置や制御, 複素数のモデル, 既製の言語モデルの調整 (正解の答え, 選好ペア, 教師のモデル. 何往復もある会話もそのまま渡せる), 公開の画像や音のモデルの特徴を使う対照学習や蒸留, 公開の VAE の潜在表現の中での画像の生成, 写真とカメラの位置から作る 3D の場面, 端がつながる格子の場から別の場を当てるモデル (作用素学習), 道や配管のように点と線でつながったグラフなどを, コードを書かずに学習できる. 入れたデータの 1 件の形は, 式を書く画面に出て, モデルの大きさを決めるのにも使うので, 同じ数を書き直さなくてよい. 学習用とテスト用の分け方がデータに書いてあれば, そのとおりに分ける. 式に直す所があれば, 書き出す前に, 何行目のどこを直すかを返す
- 1 回の予測で決まらない課題は, 1 つの問題の中で段に分けて解く. 出したいものが 2 つ以上あって一度に学べない課題には, 段の分け方を返す

書き出した雛形の学習のスクリプトは, ML-EDA, ML-ModelControl, [ML-Found](https://github.com/victor-von-pooh/ML-Found), ML-Inference を使う.

## どのアプリから使われるか

| アプリ | 何に使うか |
| --- | --- |
| ML-Pathfinder (問題の設定) | 画面で行う問いと答え, 確認, 要約, データからの候補, 雛形の書き出しの全て |
| ML-Fathom (データの分析) | 問題の設定から ML-EDA のレシピの下書きを作り, データの分析で決めたレシピを問題の設定に戻す |
| ML-CreateArchitecture (モデルの作成・選定) | 役割に合うモデルの雛形と出力の大きさを読み, 作ったモデルが雛形の学習のスクリプトに合うかを確かめる |
| ML-Dashboard (学習・評価) | 監視する指標と必要な機能を読み, 学習の結果の良し悪しを判定する |
| ML-Provide (推論) | 損得と制約, 今のやり方を読んで推論の結論を意思決定に当てはめ, 学習の結果の良し悪しを判定する |
| ML-Studio | 判定の名前やタスクの名前を, 各段階と同じ言い方で画面に出す. テーマの問いと評価を問題の設定に写す |

## 導入

```bash
pip install "ml-quest @ git+https://github.com/victor-von-pooh/ML-Quest.git"
```

Python 3.10 以上. 依存は PyYAML と pandas だけ. 手元のデータから答えの候補を出す (`attach_data`, `inspect_data`) には, ML-EDA を入れる (`pip install "ml-quest[data] @ git+..."`. 画像を読む Pillow と, WAVE 以外の音声 (FLAC, MP3 など) を読む soundfile も入る).

## 使い方

問題を作って問いに答え, 確かめてから学習のプロジェクトの雛形を書き出す例.

```python
from ml_quest import (
    answer, check, describe, make_project, new_problem, record_project,
    save_problem
)

# 問いの順に答える (問いの並びと, 今答える必要があるかは questions で分かる)
problem = new_problem("総菜を作る量")
problem = answer(problem, "issue.kind", "decide")
problem = answer(problem, "issue.owner", "店長")
problem = answer(problem, "issue.pain", "総菜の廃棄が多く, 夕方には品切れも出る")
# ...

# 足りない答えと食い違い (error, warning, info) と, 課題から行動までの要約
for item in check(problem):
    print(item["level"], item["id"], item["message"])
print("\n".join(describe(problem)))

# 雛形を書き出し, その場所を問題の設定に記録する
save_problem(problem, "/work/problem.yaml")
make_project(problem, "/work/my_project", origin="/work/problem.yaml")
problem = record_project(problem, "/work/my_project")
save_problem(problem, "/work/problem.yaml")
```

後続の段階に渡す値は `handoff` が返す. 関数ごとの引数と返す値は, 各関数の docstring にある.

## 文書

- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
