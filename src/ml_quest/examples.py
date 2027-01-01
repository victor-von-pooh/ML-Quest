from typing import Any, Optional

from ml_quest.problem import (
    active_value, answer, new_problem, set_value
)
from ml_quest.questions import PART

# 問題の例の答え (架空の課題. 問いの順). テストと画面の E2E テストで使う.
# 量を決める予測, 対象を選ぶ分類, 学習する画像の分類,
# 学習済みの重みを元に学ぶ音声の分類, 今ある記録から効果を見積もる,
# 機械学習を使わない出口
EXAMPLES: dict[str, list[tuple[str, Any]]] = {
    "総菜を作る量": [
        ("issue.kind", "decide"),
        ("issue.owner", "店長"),
        ("issue.pain", "総菜の廃棄が多く、夕方には品切れも出る"),
        ("issue.current", "前の週の同じ曜日と同じ数を作る"),
        ("issue.kpi.name", "廃棄と欠品の損"),
        ("issue.kpi.unit", "円 / 月"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 1200000),
        ("issue.kpi.target", 960000),
        ("decomposition", [
            {"cause": "作る量が勘で決まる",
             "lever": "作る量を売れる数の予測から決める", "ml": True},
            {"cause": "夕方の値引きが遅い",
             "lever": "値引きの時刻を決めておく", "ml": False},
        ]),
        ("action.what", "品ごとの作る量"),
        ("action.who", "店長"),
        ("action.when", "前の日の 17 時"),
        ("ml.use", True),
        (f"{PART}.role", "predict"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "value"),
        (f"{PART}.target.source", "column"),
        (f"{PART}.method", "scratch"),
        (f"{PART}.target.kind", "column"),
        (f"{PART}.what", "翌日の品ごとの売れる数"),
        ("information.columns", ["date", "store", "item", "sales",
                                 "temperature_forecast", "promo",
                                 "customers"]),
        (f"{PART}.task", "forecasting"),
        (f"{PART}.target.column", "sales"),
        (f"{PART}.time_column", "date"),
        (f"{PART}.series_by", ["store", "item"]),
        (f"{PART}.available_lag", 2),
        (f"{PART}.horizon", 1),
        (f"{PART}.baseline", "前の週の同じ曜日と同じ数"),
        (f"{PART}.consumer", "rule"),
        ("information.known", ["store", "item", "temperature_forecast",
                               "promo"]),
        ("information.unknown", ["customers"]),
        ("action.decision", {"type": "quantity", "under_cost": 200,
                             "over_cost": 150}),
        ("action.basis", "欠品は粗利 200 円、廃棄は原価 150 円"),
        (f"{PART}.evaluation.metric", "mae"),
        ("verification.success", "廃棄と欠品の損が今のやり方より 2 割少ない"),
    ],
    "解約の引き止め": [
        ("issue.kind", "decide"),
        ("issue.owner", "会員サービスの担当"),
        ("issue.pain", "毎月の解約が多く、会員が減っている"),
        ("issue.current", "解約の申し込みがあってから引き止めの連絡をする"),
        ("issue.kpi.name", "月の解約の件数"),
        ("issue.kpi.unit", "件 / 月"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 400),
        ("issue.kpi.target", 340),
        ("issue.guard.name", "引き止めの連絡への苦情"),
        ("issue.guard.unit", "件 / 月"),
        ("issue.guard.better", "lower"),
        ("issue.guard.line", 5),
        ("issue.guard.measure", "窓口に届いた、連絡についての苦情を数える"),
        ("decomposition", [
            {"cause": "解約しそうな会員に気付くのが遅い",
             "lever": "解約しそうな会員を先に見つけて連絡する", "ml": True},
            {"cause": "料金の案内が分かりにくい",
             "lever": "料金の案内を書き直す", "ml": False},
        ]),
        ("action.what", "引き止めの連絡をする会員"),
        ("action.who", "会員サービスの担当"),
        ("action.when", "毎月 1 日"),
        ("ml.use", True),
        (f"{PART}.role", "predict"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "class"),
        (f"{PART}.target.source", "column"),
        (f"{PART}.method", "scratch"),
        (f"{PART}.target.kind", "column"),
        (f"{PART}.what", "来月に解約するか"),
        ("information.columns", ["member_id", "plan", "months", "inquiries",
                                 "monthly_fee", "churned"]),
        (f"{PART}.task", "classification"),
        (f"{PART}.target.column", "churned"),
        (f"{PART}.positive", "yes"),
        (f"{PART}.baseline", "問い合わせの多い順に連絡する"),
        (f"{PART}.consumer", "rule"),
        ("ml.constraints", ["会員の情報を社外のサービスに出さない"]),
        ("information.known", ["plan", "months", "inquiries",
                               "monthly_fee"]),
        ("information.forbidden", ["member_id"]),
        ("action.decision", {"type": "select", "value": 24000,
                             "cost": 1500, "effect": 0.2, "budget": 300}),
        ("issue.guard.counted", "none"),
        ("action.terms.action", "に引き止めの連絡をする"),
        ("action.terms.unit", "人"),
        ("action.terms.loss_unit", "円"),
        ("action.basis", "1 人の 1 年分の料金 24,000 円。連絡 1 件の人件費"
                         " 1,500 円。防げる割合は前の年の試しから 2 割"),
        (f"{PART}.evaluation.metric", "loss"),
        ("verification.success", "連絡した側の解約が 15 % 少なく、"
                                 "引き止めの連絡への苦情は月 5 件以下"),
    ],
    "図形の写真の仕分け (自前の学習)": [
        ("issue.kind", "decide"),
        ("issue.owner", "部品の検査の担当"),
        ("issue.pain", "検査の写真に写る部品の形を人が見て仕分けていて、"
                       "見落としと時間がかさむ"),
        ("issue.current", "担当が写真を 1 枚ずつ見て、丸と四角に分ける"),
        ("issue.kpi.name", "仕分けの間違いの件数"),
        ("issue.kpi.unit", "件 / 月"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 50),
        ("issue.kpi.target", 10),
        ("decomposition", [
            {"cause": "形の見分けを人の目だけに頼っている",
             "lever": "写真から形を当てるモデルを学習し、人は確かめるだけ"
                      "にする", "ml": True},
            {"cause": "写真の撮り方がそろっていない",
             "lever": "撮る位置と明るさの決まりを作る", "ml": False},
        ]),
        ("action.what", "写真の仕分け先"),
        ("action.who", "部品の検査の担当"),
        ("action.when", "写真が届いたとき"),
        ("ml.use", True),
        (f"{PART}.role", "predict"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "class"),
        (f"{PART}.target.source", "column"),
        (f"{PART}.method", "scratch"),
        (f"{PART}.target.kind", "column"),
        (f"{PART}.what", "写真に写る形が丸か四角か"),
        ("information.columns", ["path", "label", "width", "height",
                                 "channels", "mode", "format", "bytes",
                                 "digest"]),
        (f"{PART}.task", "classification"),
        (f"{PART}.target.column", "label"),
        (f"{PART}.positive", "circle"),
        (f"{PART}.baseline", "担当が 1 枚ずつ見て分ける"),
        (f"{PART}.consumer", "human"),
        ("action.decision", {"type": "none"}),
        (f"{PART}.evaluation.metric", "loss"),
        ("verification.success", "仕分けの間違いが月 10 件以下になる"),
    ],
    "話した数字の聞き分け (学習済みの重みを元に学ぶ)": [
        ("issue.kind", "decide"),
        ("issue.owner", "電話窓口の担当"),
        ("issue.pain", "電話で読み上げてもらう会員番号を担当が聞き取って"
                       "打ち込んでいて、聞き間違いと待ち時間がかさむ"),
        ("issue.current", "担当が録音を聞いて、数字を 1 桁ずつ打ち込む"),
        ("issue.kpi.name", "番号の聞き間違いの件数"),
        ("issue.kpi.unit", "件 / 月"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 80),
        ("issue.kpi.target", 20),
        ("decomposition", [
            {"cause": "数字の聞き取りを担当の耳だけに頼っている",
             "lever": "学習済みの音声のモデルを元に、1 桁ずつの録音から話した"
                      "数字を当てるモデルを作り、担当は確かめるだけにする",
             "ml": True},
            {"cause": "番号を続けて読み上げるので、録音が 1 桁ずつに分かれて"
                      "いない",
             "lever": "自動応答で 1 桁ずつ読み上げてもらい、1 桁ごとに録音を"
                      "区切る", "ml": False},
            {"cause": "打ち込んだ番号を読み返していない",
             "lever": "打ち込んだ番号を読み上げて、合っているかを聞く",
             "ml": False},
        ]),
        ("action.what", "打ち込む数字"),
        ("action.who", "電話窓口の担当"),
        ("action.when", "番号を読み上げた録音が届いたとき"),
        ("ml.use", True),
        (f"{PART}.role", "predict"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "class"),
        (f"{PART}.target.source", "column"),
        (f"{PART}.method", "partial"),
        (f"{PART}.target.kind", "column"),
        (f"{PART}.what", "1 桁の録音で話した数字が 0 から 9 のどれか"),
        ("information.columns", ["path", "label", "sample_rate", "channels",
                                 "bits", "format", "frames", "duration",
                                 "bytes", "error"]),
        (f"{PART}.task", "classification"),
        (f"{PART}.target.column", "label"),
        (f"{PART}.baseline", "担当が録音を聞いて打ち込む"),
        (f"{PART}.consumer", "human"),
        ("action.decision", {"type": "none"}),
        (f"{PART}.evaluation.metric", "accuracy"),
        ("verification.success", "番号の聞き間違いが月 20 件以下になる"),
    ],
    "クーポンを配る相手 (効果の見積もり)": [
        ("issue.kind", "decide"),
        ("issue.owner", "販促の担当"),
        ("issue.pain", "クーポンを全員に配っていて、費用の割に売上が"
                       "増えない"),
        ("issue.current", "会員の全員にクーポンを配る"),
        ("issue.kpi.name", "クーポンで増えた購入の件数"),
        ("issue.kpi.unit", "件 / 回"),
        ("issue.kpi.better", "higher"),
        ("issue.kpi.current", 60),
        ("issue.kpi.target", 90),
        ("issue.guard.name", "配ったクーポンの数"),
        ("issue.guard.unit", "枚 / 回"),
        ("issue.guard.better", "lower"),
        ("issue.guard.line", 100),
        ("issue.guard.measure", "1 回に配ったクーポンの数を数える"),
        ("decomposition", [
            {"cause": "クーポンで買う顧客と、配らなくても買う顧客を"
                      "区別していない",
             "lever": "顧客ごとにクーポンで買う確率の上がり幅を見積もり、"
                      "上がり幅の大きい顧客に配る", "ml": True},
            {"cause": "クーポンの割引が大きすぎる",
             "lever": "割引の率を見直す", "ml": False},
        ]),
        ("action.what", "クーポンを配る顧客"),
        ("action.who", "販促の担当"),
        ("action.when", "毎月 1 日"),
        ("ml.use", True),
        (f"{PART}.role", "effect"),
        (f"{PART}.unit", "row"),
        (f"{PART}.output", "effect"),
        (f"{PART}.target.source", "intervention"),
        (f"{PART}.method", "scratch"),
        (f"{PART}.autonomous", False),
        (f"{PART}.collect", "log"),
        (f"{PART}.what", "クーポンで買う確率がどれだけ上がるか"),
        ("information.columns", ["customer_id", "age", "visits", "region",
                                 "coupon", "used", "purchased"]),
        (f"{PART}.baseline", "全員に配る"),
        (f"{PART}.uplift.treatment", "coupon"),
        (f"{PART}.uplift.outcome", "purchased"),
        (f"{PART}.uplift.outcome_kind", "binary"),
        (f"{PART}.uplift.id", "customer_id"),
        (f"{PART}.uplift.columns", ["age", "visits", "region"]),
        (f"{PART}.uplift.learner", "t_learner"),
        (f"{PART}.uplift.k", 0.3),
        (f"{PART}.evaluation.metric", "qini"),
        ("action.decision", {"type": "treat", "budget": 100}),
        ("information.known", ["age", "visits", "region"]),
        ("information.forbidden", ["used"]),
        ("verification.success", "効果の上位から配った側は、無作為に"
                                 "配った側より購入が多く、配ったクーポンの数"
                                 "は 100 枚以下"),
    ],
    "問い合わせの振り分け (機械学習なし)": [
        ("issue.kind", "decide"),
        ("issue.owner", "サポートの窓口"),
        ("issue.pain", "問い合わせを担当に回すのに時間がかかる"),
        ("issue.current", "受けた人が中身を読んで担当を決める"),
        ("issue.kpi.name", "回すまでの時間"),
        ("issue.kpi.unit", "分 / 件"),
        ("issue.kpi.better", "lower"),
        ("issue.kpi.current", 12),
        ("issue.kpi.target", 5),
        ("decomposition", [
            {"cause": "問い合わせの種類を書く欄が無い",
             "lever": "受付の画面に種類を選ぶ欄を足す", "ml": False},
            {"cause": "種類が分かっても担当の表が古い",
             "lever": "担当の表を更新する", "ml": False},
        ]),
        ("action.what", "問い合わせを回す担当"),
        ("action.who", "受けた人"),
        ("action.when", "問い合わせを受けたとき"),
        ("ml.use", False),
        ("ml.reason", "種類を選ぶ欄と担当の表で決まる。機械学習で種類を当て"
                      "る前に、受付で聞けばよい"),
    ],
}

# データを入れる前から読み込みの名前を持つ問題の例 (ML-EDA の読み込みの名前).
# 画像と音声の問題の例は, 開いた直後から画像か音声のフォルダとして扱い,
# ファイル一覧の列を問わない. 音声は, 読み込みの名前から勧める同梱の例と
# レシピの下書きの特徴の抽出が決まる
EXAMPLE_LOADERS = {
    "図形の写真の仕分け (自前の学習)": "image_folder",
    "話した数字の聞き分け (学習済みの重みを元に学ぶ)": "audio_folder",
}


def example_problem(name: str) -> dict:
    """
    問題の例 (テストと例のための架空の課題) の問題の設定を作る関数

    Parameters
    ----------
    name: str
        問題の例の名前 (EXAMPLES のキー)

    Returns
    ----------
    problem: dict
        答えを順に入れた問題の設定
    """
    # 問いの順の答え
    if name not in EXAMPLES:
        raise ValueError(f"{name} という問題の例はありません。")
    problem = new_problem(name)
    for key, value in EXAMPLES[name]:
        problem = answer(problem, key, value)
    if name in EXAMPLE_LOADERS:
        set_value(problem, "data.loader", EXAMPLE_LOADERS[name])

    return problem


def find_example(
    method: Optional[str], role: Optional[str] = "predict",
    task: Optional[str] = None, answers: Optional[dict[str, Any]] = None
) -> str:
    """
    答えが合う最初の問題の例の名前を返す関数

    問題の例の名前は変わることがあるので, 問題の例を使うテストや画面の E2E
    テストは, 名前を写さずに作り方, 役割, タスクの答えで問題の例を選ぶ

    例: 機械学習を使わない問題の例は find_example(None, None),
    一から学習する分類の問題の例は find_example("scratch", "predict",
    "classification")

    Parameters
    ----------
    method: Optional[str]
        作り方 (scratch など. 機械学習を使わない問題の例は None)
    role: Optional[str] = "predict"
        役割 (機械学習を使わない問題の例は None)
    task: Optional[str] = None
        列の予測のタスク (classification, forecasting など. 問わなければ None)
    answers: Optional[dict[str, Any]] = None
        問いの識別子と値の組. 作り方, 役割, タスクが同じ問題の例を絞るとき
        に足す (例: 解約の引き止めと図形の写真の仕分けは, 結果を使う相手の
        答え `{f"{PART}.consumer": "human"}` で分かれる). 問わなければ None

    Returns
    ----------
    name: str
        問題の例の名前 (EXAMPLES の並びで最初に合うもの)

    Raises
    ----------
    LookupError
        合う問題の例が無い場合
    """
    # 作り方と役割は一致 (無い問題の例は None), タスクは指定したときだけ比べる
    for name in EXAMPLES:
        problem = example_problem(name)
        if active_value(problem, f"{PART}.method") != method:
            continue
        if active_value(problem, f"{PART}.role") != role:
            continue
        if task is not None and active_value(problem, f"{PART}.task") != task:
            continue
        if any(
            active_value(problem, key) != value
            for key, value in (answers or {}).items()
        ):
            continue
        return name
    raise LookupError(
        f"{method}、{role}、{task}、{answers} に合う問題の例がありません。"
    )
