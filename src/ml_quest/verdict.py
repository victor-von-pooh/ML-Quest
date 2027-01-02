"""
実験の結果の良し悪しの判定

比べる相手の表 (evaluations/trivial_<分割>.json) の行から, 結果の良し悪しを
赤 (bad), 黄 (unclear), 緑 (good), 灰 (unknown) で判定し, 数を入れた文を返す.
意思決定の型では損の差の表 (evaluations/decision_<分割>.json) があれば, 全体の
判定をその表で決める. 判定の決まりと文はこのモジュールだけが持つ

ファイルは読まない. 呼ぶ側が評価の表を読み, name, split, kind, rows,
total_rows を持つもので渡す

式を組み立てて学習した実験は良し悪しを決めない. 悪くなった値か, 守れていない
条件があれば黄, 無ければ灰にし, 比べた結果を文で伝える. 公開モデルの特徴でグループに
分けた実験も正解が無いので, 分け直すとグループが変わるときは黄, 変わらなければ灰に
し, いくつに分かれたかを伝える
"""

import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from typing import Any, Literal, Optional, Protocol, Sequence

from ml_quest.composed import composed_reading, finite_of
from ml_quest.grouped import grouped_reading
from ml_quest.names import METRIC_NAMES
from ml_quest.questions import METRICS

# 判定 (good: 緑, unclear: 黄, bad: 赤, unknown: 灰)
VerdictLevel = Literal["good", "unclear", "bad", "unknown"]


@dataclass(frozen=True)
class ColumnVerdict:
    """
    問題の設定で選んだ指標で, 正解の列ごとに最も手強い相手と比べた判定

    skill は差の割合 (1 - モデルの値 / 相手の値. accuracy は誤り率で.
    求められなければ None), small は緑で差の割合が SMALL_SKILL 未満か,
    p_value は実際の差の向きの片側の確率 (検定しなければ None), rows は
    相手の行の数
    """

    column: str
    metric: str
    metric_name: str
    value: float
    trivial_name: str
    trivial_value: float
    skill: Optional[float]
    level: VerdictLevel
    small: bool
    p_value: Optional[float]
    rows: int

    def label(self) -> str:
        """
        列の判定を画面に出す語にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        label: str
            column_label の語
        """
        label = column_label(self.level, self.small, self.skill)

        return label


@dataclass(frozen=True)
class Verdict:
    """
    単純なモデル (常に最頻値か平均値を返すモデル) と比べた判定

    - title: 見出し
    - text: 数を入れた 1 文
    - chance: 偶然で起きる見込みの文
    - reason: 判定できなかった理由 (このとき text と chance は None). 式を
      組み立てて学習した実験とグループ分けの実験は良し悪しを決めないので,
      level が unknown でも text に結果があり reason は None
    - split: 使った分割 (test か valid)
    - p_value: 実際の差の向きの片側の確率
    - columns: 選んだ指標で列ごとに判定した結果 (判定しなければ空)
    - measure: 何で判定したか (損の差の表は decision, 他は metric)
    - metric_verdict: 損の差で判定したときの指標の判定 (他は None)
    - unit: 文で数えた単位 (表のデータは行, ファイルは件)
    """

    level: VerdictLevel
    title: str
    text: Optional[str] = None
    chance: Optional[str] = None
    reason: Optional[str] = None
    split: Optional[str] = None
    rows: Optional[int] = None
    p_value: Optional[float] = None
    columns: tuple[ColumnVerdict, ...] = ()
    measure: str = "metric"
    metric_verdict: Optional["Verdict"] = None
    unit: str = "行"

    def to_dict(self) -> dict[str, Any]:
        """
        応答に入れる辞書にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        data: dict[str, Any]
            項目の名前から値
        """
        # 列ごとの結果は JSON の配列にする並び. 列ごとに画面に出す語も足す
        data = asdict(self)
        data["columns"] = [
            {**column, "label": verdict.label()}
            for column, verdict in zip(data["columns"], self.columns)
        ]
        # 指標の判定も同じ形の辞書 (列ごとの語を含む)
        if self.metric_verdict is not None:
            data["metric_verdict"] = self.metric_verdict.to_dict()

        return data


class EvaluationLike(Protocol):
    """
    判定に渡す評価の形 (ML-Found の evaluations/<名前>.json のうち判定に
    要る項目. total_rows は元の表の行の数で, rows が先頭だけに切られて
    いれば rows の数と合わない)
    """

    name: str
    split: Optional[str]
    kind: str
    rows: Any
    total_rows: int


@dataclass(frozen=True)
class Evaluation:
    """
    EvaluationLike を満たす評価 (評価を持つモデルが無い呼び出し側用)
    """

    name: str
    split: Optional[str]
    kind: str
    rows: list[dict[str, Any]]
    total_rows: int
    columns: list[str] = field(default_factory=list)
    better: dict[str, str] = field(default_factory=dict)
    baseline: Optional[str] = None
    guard: bool = False


# 判定の数を書く評価の名前と分割 (使う順. 学習用の分割は使わないこと)
VERDICT_EVALUATIONS: tuple[tuple[str, str], ...] = (
    ("trivial_test", "test"), ("trivial_valid", "valid")
)

# 損の差の表の名前と分割 (判定の表と同じ分割で, 同じ順に探す)
DECISION_EVALUATIONS: tuple[tuple[str, str], ...] = (
    ("decision_test", "test"), ("decision_valid", "valid")
)

# 分割の画面の名前
SPLIT_LABELS = {"test": "テスト用", "valid": "検証用"}

# 今のやり方と比べなかったことを書く評価の名前 (1 行で, 列は name,
# question, reason, next). 足さないと, 常に中央値を返すモデルに勝っただけで,
# ユーザーは自分が書いた相手に勝ったと誤解する
UNTESTED_EVALUATION = "current_untested"

# 今のやり方と比べなかったときに判定の文に足す文 (順に, 何と比べたか, 比べる
# 相手の名前, 答えると比べられる問い, その文の相手の言い方)
UNTESTED_COMPARED = (
    "この判定は学習用のデータから作った、常に同じ値を返すモデルとだけ"
    "比べています。"
)
UNTESTED_NAMED = "問題の設定で答えた比べる相手「{name}」とは比べていません。"
UNTESTED_QUESTION = (
    "{rival}とも比べるには、「{question}」に答えて学習し直してください。"
)
UNTESTED_RIVALS = ("その相手", "データの上の決まりで書いた相手")

# 学習のときに今のやり方と比べられないと分かり, 問題の設定で比べる相手の名前を
# 答えていないときに, 理由の前に足す文
UNTESTED_CURRENT = "今のやり方とは比べていません。"

# 今のやり方の値があるのに比べられず, 残りの相手を上回っていても黄にした
# ときに, 最後に足す訳 (「損が小さくなります」と見出しが食い違って見えるため)
UNTESTED_UNCLEAR = "比べるまでは、今のやり方より良いとは言えません。"

# 学習の後の評価のうち, できていないものを書く評価の名前 (1 行が 1 つの評価で,
# 列は name, reason, next). 評価を始める前にも書き, 全て終われば消すので,
# 途中で止まった実験にも残る
MISSING_EVALUATION = "failed_evaluations"

# できていない評価のうち, 今のやり方との比較の名前 (今のやり方と比べて
# いないことを判定の文で言ったら, 名前の並びから外す)
MISSING_CURRENT = "今のやり方との比較"

# できていない評価があるときの見出しと, 判定の文に足す文. 残りの評価だけで
# 緑にすると, 評価が欠けたせいで結論が良い方に変わるため
MISSING_TITLE = "評価がそろっていないので、上回ったとは言えません"
MISSING_NAMED = "学習の後の評価のうち、{names}ができていません。"
MISSING_UNNAMED = "学習の後の評価のうち、できていないものがあります。"
MISSING_UNCLEAR = (
    "評価がそろうまでは、比べる相手を上回ったとは言えません。"
)

# 問題の設定で答えた損得で数えていないときの見出しと, 判定の文に足す文.
# 指標で勝っただけで緑にすると, 使う人が答えた損得で良くなったと読めるため
UNCOUNTED_TITLE = "損得を数えていないので、上回ったとは言えません"
UNCOUNTED_NOTE = "問題の設定で答えた損得では数えていません。"
UNCOUNTED_SAME = "同じ理由で、問題の設定で答えた損得でも数えていません。"
UNCOUNTED_UNCLEAR = "損得で数えるまでは、比べる相手より良いとは言えません。"

# 答えた損得で数える仕組みがまだ無い課題の評価の名前と, 判定の文に足す文.
# 学習を何度やり直しても黄のままになるので, 色は変えない
UNCOUNTABLE_EVALUATION = "decision_uncountable"
UNCOUNTABLE_NOTE = (
    "これは予測がどれだけ当たったかで比べた結果で、問題の設定で答えた損得では"
    "数えていません。"
)

# 損得を答えたのに, 損の差の表も数えなかった理由も読めない実験 (多くは, 前の
# 学習のスクリプトで学習したもの) の, 理由と次にすること
SILENT_UNCOUNTED = "数えた結果も、数えなかった理由も読めません。"
SILENT_COUNT_ADVICE = (
    "損得で数えるには、学習のプロジェクトを書き出し直してから、学習し直して"
    "ください。"
)

# 損得を列の名前で書いた課題なのに, 損の差の表に予測を使わずに決める相手の行が
# 無い実験の評価の名前と, 緑を黄にした見出し, 理由, 次にすること, 訳. 損得が
# 行ごとに違うと, 何も学べていないモデルでもいつも同じ行動をとる相手には勝つ
# ため. 黄と赤は相手を足しても良くならないので何も変えない
PLAIN_EVALUATION = "decision_no_prediction"
PLAIN_TITLE = (
    "予測を使わずに決める場合と比べていないので、上回ったとは言えません"
)
PLAIN_REASON = (
    "予測を使わずに決める場合とは比べていません。損得が行ごとに違うと、予測が"
    "当たっていなくても、損得の大きい行だけに行動すれば、いつも同じ行動をとる"
    "場合を上回ることがあります。"
)
PLAIN_ADVICE = (
    "比べるには、学習のプロジェクトを書き出し直してから、学習し直してください"
    "。"
)
PLAIN_UNCLEAR = "比べるまでは、予測が役に立っているとは言えません。"

# 今のやり方をデータの上の決まりで答えたのに, 比べた行も比べなかったことの
# 評価も無いときの, 次にすることの文
SILENT_ADVICE = (
    "比べるには、学習のプロジェクトを書き出し直してから、学習し直して"
    "ください。"
)

# 比べた行が評価の行の全部でないときに, 判定の文に足す文. 言わないと, 結論
# だけを読む人が全ての行で比べたと思うため. 比べた行の数が判定の文にあれば,
# 除いた行の文だけを足す
PARTIAL_COUNTED = (
    "損得は{split}の {total:,} {unit}のうち、{rows} {unit}で数えました。",
    "数えていない {rest} {unit}は{left}です。",
)
PARTIAL_CURRENT = (
    "今のやり方とは、{split}の {total:,} {unit}のうち、{rows} {unit}で"
    "比べました。",
    "今のやり方と比べていない {rest} {unit}は{left}です。",
)

# 除いた行がどんな行かを書いていない表 (行番号でそろえる前の学習の
# スクリプトが書いた表) で, 今のやり方と比べた行が少ないときの, 除いた行の文
PARTIAL_BEFORE = (
    "今のやり方と比べていない {rest} {unit}は今のやり方の値が無いか、元の"
    "データのどの行かを決められなかった行です。学習のプロジェクトを書き出し"
    "直してから学習し直すと、どの行かを行番号で決めて比べます。"
)

# 今のやり方と比べなかったときの判定ごとの見出し (「比べる相手」のままだと,
# 問題の設定で答えた比べる相手に勝ったと読めるため. 色は TITLES と同じ)
UNTESTED_TITLES: dict[VerdictLevel, str] = {
    "bad": "常に同じ値を返すモデルを明らかに下回りました",
    "unclear": "常に同じ値を返すモデルと差があるとは言えません",
    "good": "常に同じ値を返すモデルを上回りました",
}

# 損の差で判定したときの, 今のやり方と比べなかったことの 1 つ目の文と見出し.
# 損の差の相手は, 常に同じ値を返すモデルではなく, いつも行動する場合と
# いつも行動しない場合のため
DECISION_UNTESTED_COMPARED = (
    "この判定はいつも同じ行動をとる場合とだけ比べています。"
)
DECISION_UNTESTED_TITLES: dict[VerdictLevel, str] = {
    "bad": "いつも同じ行動をとる場合を明らかに下回りました",
    "unclear": "いつも同じ行動をとる場合と差があるとは言えません",
    "good": "いつも同じ行動をとる場合を上回りました",
}

# 今のやり方と比べなかったときの, 常に同じ値か同じ行動を返す相手のまとめた
# 呼び方 (判定の表と損の差の表)
UNTESTED_RIVAL = "常に同じ値を返すモデル"
DECISION_UNTESTED_RIVAL = "いつも同じ行動をとる場合"

# 判定の表と損の差の表の相手の行の種類 (trivial_kind) の値と, 判定の文と
# 見出しでの呼び方
#
# - constant: 常に同じ答えを返すモデル (呼び方は表ごとに渡す)
# - current: 今のやり方
# - before: 微調整の前のモデル
# - head: 学習済みの特徴の上に頭だけ学習したモデル
# - no_prediction: 学習用の正解の分布から行ごとに決める場合. 行動が行ごとに
#   変わるので constant ではない
KIND_NAMES: dict[str, str] = {
    "current": "今のやり方",
    "before": "微調整の前のモデル",
    "head": "学習済みの特徴の上に頭だけ学習したモデル",
    "no_prediction": "予測を使わずに決める場合",
}

# 見出しに並べる呼び方が長すぎるときの, 短い呼び方 (「<呼び方>など」に
# する. 見出しは 1 行で読ませたいため)
KIND_SHORT_NAMES: dict[str, str] = {
    "current": "今のやり方",
    "before": "微調整の前のモデル",
    "head": "頭だけ学習したモデル",
    "no_prediction": "予測を使わずに決める場合",
}

# 見出しに相手の呼び方を全て並べる長さの上限 (文字の数)
TITLE_NAMES_MAX = 40

# 種類 (trivial_kind) の無い古い行で, 常に同じ値か同じ行動を返す相手と
# みなす名前の始まり. 自分で書いたスクリプトの行に種類が無いときも, この
# 見分け方を使う
CONSTANT_HEADS = ("常に", "いつも")

# 今のやり方と比べず, 常に同じ値か同じ行動を返す相手でない相手とも比べたとき
# の, 何と比べたかの文と見出し. {names} には色を決めた相手の呼び方を「と、」
# でつないで入れる. 決まった言い回しで言い切ると, 実際に比べた相手と食い違う
# ため
CHOSEN_COMPARED = "この判定は{names}とだけ比べています。"
CHOSEN_TITLES: dict[VerdictLevel, str] = {
    "bad": "{names}を明らかに下回りました",
    "unclear": "{names}と差があるとは言えません",
    "good": "{names}を上回りました",
}

# 相手が 2 つ以上のときに判定の文に足す文 (相手の数は言わない. 数を
# 入れると, 相手が増えたときに文の形が崩れるため)
HARDEST_NOTE = "比べた相手のうち、最も手強い相手と比べた結果です。"

# 損の差の表で, どの行でもモデルと損得が同じ相手があるときに, モデルの損得の
# 文の後に足す文. {names} には同じだった相手の名前を「と、」でつないで入れる
#
# - SAME_PART_LINE: その相手とは一部の行 ({count}) でしか比べていないとき
# - BEATEN_PART: 上回った相手 ({beaten}) と比べた行の数が, モデルの損得を
#   数えた行の数と違うとき
# - REST_NOTE: 残りの相手が 2 つ以上のときに HARDEST_NOTE の代わりに足す文
#
# 判定が黄になる理由で文を終えるため, 残りの相手を全て上回ったときは上回った
# 相手を前に並べる
SAME_LINE = "{names}とは、どの{unit}でも{noun}が同じです。"
SAME_PART_LINE = "{names}とは、比べられた {count}では{noun}が同じです。"
BEATEN_LINE = "{beaten}より{topic}{noun}が{side}なりますが、"
BEATEN_PART = "{count}では、{names}"
REST_NOTE = "残りの相手のうち、最も手強い相手と比べた結果です。"

# 損の差の表に判定できない相手があるときに, 文の終わりに足す文. 言わないと,
# 残りの相手に勝っただけで, その相手にも勝ったと読める. 1 つ目は行が少なく
# 差の値ごとの数も無い相手, 2 つ目は他の理由の相手, 3 つ目は両方の損得
UNDECIDED_FEW = (
    "{rival}とは、{count}しか比べられず、{unit}ごとの差の記録も無いので、差が"
    "偶然かどうかを決められません。"
)
UNDECIDED_LINE = "{rival}とは比べられません。{reason}"
UNDECIDED_VALUES = (
    "この {count}の{noun}はモデルが {value}、{rival}が {trivial} です。"
)

# 判定の表で, 常に同じ値を返す相手でない相手とも比べたときに,
# HARDEST_NOTE の代わりに足す文. {name} には色を決めた相手の呼び方を
# 入れる. 比べた相手を並べた文 (CHOSEN_COMPARED) と同じ呼び方にし, どの
# 相手で色が決まったかを読めるようにする
HARDEST_NAMED = "比べた相手のうち、最も手強かったのは{name}です。"

# 判定の文で数える単位. 表のデータは 1 行を, 音声や画像などのファイルは
# 1 件を数える. 呼ぶ側が問題の設定から決めて (count_unit) verdict_of に
# 渡す. 評価の行に unit の列があれば, そちらを使う (損の差の表の「日」など)
ROW_UNIT = "行"
ITEM_UNIT = "件"

# 評価の行の unit の列の値で, 1 件を数えたことを表すもの (数値の配列の部品が
# 書く). 文では ITEM_UNIT と言う. 他の値 (損の差の表の「日」など) は, その
# まま文に入れる
ITEM_ROWS = "item"

# 1 件ごとの数が 1 件の中の誤りの量 (文の誤った文字の数, 区間の誤った秒)
# か 1 件の音声の良さ (SI-SDR) になる指標と, 判定の文で言う言葉 (モデルが
# 良い件, 悪い件, 全ての件で差が無いときの判定できない理由). 判定の表に
# この指標の行があれば, 判定の文は行の代わりに件で数え, 誤差の代わりに
# この言葉で言う (文, 区間, 音声の出力の 1 件は表の 1 行と限らず, 文字や
# 秒の誤りと音声の良さを誤差とは呼ばないため)
ITEM_METRICS = {
    "cer": ("誤った文字の数が少ない", "多い",
            "全ての件で誤った文字の数が同じです。"),
    "segment_error": ("誤った秒が短い", "長い",
                      "全ての件で誤った秒が同じです。"),
    "si_sdr": (" SI-SDR が高い", "低い", "全ての件で SI-SDR が同じです。"),
}

# ITEM_METRICS の指標で比べた判定の, 常に同じ答えを返す相手のまとめた
# 呼び方 (UNTESTED_RIVAL の代わり). 判定の文の全ての所で, 同じ相手をこの
# 1 つの名前で呼ぶ. 相手の答え (区間を出さない, 学習用で最も多い文など) は
# 判定の表の相手の名前の列で読める. 文, 区間, 音声を「値」と呼ばないため.
# 雑音の除去の相手は同じ答えでなく入力をそのまま返すが, 学習しない相手
# の種類は同じ constant にする
ITEM_CONSTANTS = {
    "cer": "常に同じ文を返すモデル",
    "segment_error": "常に同じ区間を返すモデル",
    "si_sdr": "入力をそのまま返すモデル",
}

# 正解の列が 2 つ以上で全て緑のときの文の終わり (画面はこの文の後に列ごと
# の結果を並べるので, 判定の文に足す文はこの文の前に入れる)
COLUMNS_FOLLOW = "列ごとの結果は次のとおりです。"

# 数値の配列は正解の列が 1 つで, 判定の表の列はチャンネルなので, 列の
# 代わりに言う言葉
CHANNEL_PLACE = "チャンネル"
CHANNELS_FOLLOW = COLUMNS_FOLLOW.replace("列", CHANNEL_PLACE)

# 画面に出す桁では相手と同じ値になるのに, 件ごとの差では良いか悪いと
# 言えるときの言い方 (「5.021 は 5.021 より悪い値」と読ませないため)
NEARLY = "とほぼ同じで、わずかに"

# 比べる相手との差の表 (<指標>_diff) で判定するときに探す分割と, 文の名前
# (使う順. 全てのデータはテスト用に分けないグループ分けの評価)
DIFF_SPLITS: tuple[tuple[str, str], ...] = (
    ("test", "テスト用"), ("all", "全てのデータ"), ("valid", "検証用")
)

# 比べる相手との差の列の終わりと, 差を 0 とみなす幅
DIFF_SUFFIX = "_diff"
DIFF_TOLERANCE = 1e-12

# 差の 95 % 信頼区間の両端の列の終わり (<指標>_diff_low と <指標>_diff_high.
# 評価のファイルには無く, 読む側 (verdict_files の note_interval) が足す)
DIFF_ENDS = ("_diff_low", "_diff_high")

# 差の表で判定したときの偶然の見込みの文
DIFF_CHANCE = (
    "差を出したのは 1 つの結果だけなので、この差が偶然で起きる見込みは"
    "求めていません。"
)

# 差の信頼区間で判定したときの, 偶然の見込みの文 (0 を含むとき, 含まないとき,
# 行が MIN_METRIC_ROWS 未満で良いと言い切れないとき)
DIFF_WITHIN = (
    "{label}の差の 95% 信頼区間は {low:.4g} から {high:.4g} で、0 を含むので、"
    "偶然でも起きる大きさの差です。"
)
DIFF_BEYOND = (
    "{label}の差の 95% 信頼区間は {low:.4g} から {high:.4g} で、0 を含まない"
    "ので、偶然では起きにくい大きさの差です。"
)
DIFF_FEW = (
    "{label}を数えた行が {rows} 行と少ないので、差の 95% 信頼区間 ({low:.4g} "
    "から {high:.4g}) は目安です。良いと言い切るには {needed} 行以上必要です。"
)

# 偶然とは言いにくいとする片側の確率の境
SIGNIFICANCE = 0.05

# 選んだ指標の行で列ごとに判定する指標と, 列ごとの結果だけを足す指標
# (accuracy は二項分布の判定のまま. 平均位置誤差は座標の列をまとめた
# 1 つの列として判定する)
TESTED_METRICS = ("mae", "rmse", "loss", "position_error", "cer",
                  "segment_error", "si_sdr")
COLUMN_METRICS = TESTED_METRICS + ("accuracy",)

# 指標の表 (問題の設定の METRICS. 値の型は列ごとに違う)
METRIC_ROWS: list[dict[str, Any]] = [
    row for row in METRICS if isinstance(row, dict)
]

# 大きいほど良い指標 (指標の表の全ての行の better が higher の指標). 選んだ
# 指標の行の判定では, 差の向きを逆にして小さいほど良い向きにそろえる.
# accuracy は二項分布の判定で向きを別に扱う
HIGHER_METRICS = tuple(dict.fromkeys(
    item["value"] for item in METRIC_ROWS
    if all(row.get("better") == "higher" for row in METRIC_ROWS
           if row["value"] == item["value"])
))

# 0 以上と決まっていない指標 (指標の表に range の low が 0 の行が無い指標.
# si_sdr など). 値が負になると割合の意味が無くなるので, 差の割合を出さず,
# 差の検定だけで判定する
SIGNED_METRICS = tuple(dict.fromkeys(
    item["value"] for item in METRIC_ROWS
    if item["value"] != "other"
    and not any((row.get("range") or {}).get("low") == 0
                for row in METRIC_ROWS if row["value"] == item["value"])
))

# 行ごとの差の平均を正規分布で検定する行の数の下限 (少なければ符号検定)
MIN_METRIC_ROWS = 30

# 緑の列に「差が小さい」の印を付ける差の割合の境
SMALL_SKILL = 0.2

# 判定 (level) の短い名前. 列ごとの判定の語, 結果の一覧の絞り込みなど,
# 判定を短く呼ぶ所は全てこの名前を使う (学習・評価の段階, 推論の段階,
# スマホで同じ語にするため. 呼ぶ側は写さずにここから読む)
LEVEL_NAMES: dict[str, str] = {
    "good": "上回る", "unclear": "差がはっきりしない", "bad": "下回る",
    "unknown": "判定できない",
}

# 判定 (level) のバッジの名前 (「学習の評価: 良い」のように, 判定を良し
# 悪しの 1 語で添える所に使う)
LEVEL_BADGES: dict[str, str] = {
    "good": "良い", "unclear": "注意", "bad": "失敗",
    "unknown": "判定できない",
}

# 列ごとの判定の語 (LEVEL_NAMES) と, 緑で差が小さい列の語
COLUMN_LABELS = LEVEL_NAMES
SMALL_LABEL = "差が小さい"

# 「N 回に 1 回ほど」の N の候補と, これを超えると「もない」とする回数
CHANCE_STEPS = (1, 2, 3, 5, 10, 20, 50, 100, 1000)
CHANCE_LIMIT = 1000

# これ以上の片側の確率は回数にせず「偶然でもよく起きます」とする境
OFTEN = 0.5

# 判定ごとの見出し
TITLES: dict[VerdictLevel, str] = {
    "bad": "比べる相手を明らかに下回りました",
    "unclear": "比べる相手と差があるとは言えません",
    "good": "比べる相手を上回りました",
    "unknown": "判定できません",
}

# 別のデータで数えた相手の文と, 回帰で負けたときの見出し
REPORTED_NOTE = "今のやり方の値は別のデータで数えたので、目安です。"
REPORTED_CHANCE = (
    "別のデータで数えた値との比較なので、偶然で起きる見込みは求めていません。"
)
REPORTED_BAD_TITLE = "比べる相手を下回りました"

# 判定できない理由
NOT_RECORDED = (
    "この実験は判定に使う数 (評価の行の数と、常に最頻値か平均値を"
    "返すモデルと比べた数) を記録していません。"
)
BAD_SHAPE = "判定に使う数の形が違います。"
NO_ROWS = "評価の行が 0 行です。"
NO_DIFFERENCE = "全ての行で誤差が同じです。"
# 件で数えるときの, 上の 2 つの理由
NO_ITEMS = "評価に使う件が 0 件です。"
NO_ITEM_DIFFERENCE = "全ての件で誤差が同じです。"
UNREADABLE = "評価を読めませんでした。"
TOO_LARGE = "判定に使う数が大きすぎます。"

# 判定する行の数の上限 (大きすぎる数は lgamma が溢れ, 計算も遅く, 相手の
# 割合の丸めで誤った判定になるため)
MAX_ROWS = 10 ** 9

# 損の差の表を並べ替え検定で判定できない理由 (値ごとの数が無い表で, 行が
# MIN_METRIC_ROWS 未満のとき)
NO_DIFF_COUNTS = (
    "行が少なく、損の差の値ごとの数を記録していないので判定できません。"
)

# 並べ替え検定でたたみ込む和の種類の上限と, たたみ込み全体で足す項の数の
# 上限 (超えれば和の種類が多すぎるとみなし, 差のある行が MIN_METRIC_ROWS 未満
# なら行を半分ずつに分けて数え, 以上なら正規分布の近似にする. 判定は進捗の
# GET のたびに求め直すので, 1 回を 1 秒ほどに収めるため)
MAX_SUMS = 100_000
MAX_FLIP_TERMS = 2_000_000

# 覚えておく, 並べ替え検定の結果の数 (一度に見比べる表の数より少ないと, 見て
# いくうちに古いものから消えて使い回せない. テンプレートの表なら, 全て覚えても 16 MB
# ほど)
TAILS_KEPT = 4096

# 差の値を丸める小数の桁と, 二項分布の項を打ち切る先頭の項との比
DIFF_DIGITS = 9
FLIP_CUTOFF = 1e-20

# 相手の手強さを, 求めた片側の確率のまま並べる下限. 小さい確率は項の打ち切り
# と丸めで 0 になり, どの相手も同じ手強さになるので, 対数で近似する
# (far_log)
RELIABLE_TAIL = 1e-12

# 損の差の表の向きごとの, 損得の名前と, 良い向きと悪い向きの言い方
# (「なります」の前に置く形)
DECISION_WORDS: dict[str, tuple[str, str, str]] = {
    "lower": ("損", "小さく", "大きく"),
    "higher": ("得", "大きく", "小さく"),
}


def log_pmf(i: int, n: int, p: float) -> float:
    """
    二項分布 B(n, p) で i 回当たる確率の対数を求める関数

    Parameters
    ----------
    i: int
        当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        1 回の当たりの確率 (0 より大きく 1 より小さい)

    Returns
    ----------
    value: float
        確率の対数
    """
    # 大きい n でも桁の落ちない対数の確率
    value = (
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log1p(-p)
    )

    return value


def tail_from(k: int, n: int, p: float, step: int) -> float:
    """
    二項分布 B(n, p) の k から外へ向かう片側の確率を, 項が十分に小さく
    なるまで足して求める関数

    k が平均より外側 (step が 1 なら平均以上, -1 なら平均以下) のときだけ
    使う (外へ向かって項が減り続けるため)

    Parameters
    ----------
    k: int
        当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        1 回の当たりの確率 (0 より大きく 1 より小さい)
    step: int
        1 なら P(X >= k), -1 なら P(X <= k)

    Returns
    ----------
    total: float
        確率 (0 から 1)
    """
    # 先頭の項に比べて桁が届かなくなったら打ち切り (n に比例させないため)
    first = log_pmf(k, n, p)
    total = 1.0
    i = k + step
    while 0 <= i <= n:
        ratio = math.exp(log_pmf(i, n, p) - first)
        if ratio < 1e-17:
            break
        total += ratio
        i += step
    total = min(1.0, math.exp(first) * total)

    return total


def binomial_tails(k: int, n: int, p: float) -> tuple[float, float]:
    """
    当たりの数 k の, 二項分布 B(n, p) での両側の片側の確率を求める関数

    Parameters
    ----------
    k: int
        実際の当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        相手の当たりの確率 (0 以上 1 以下)

    Returns
    ----------
    tails: tuple[float, float]
        上回る側 P(X >= k) と下回る側 P(X <= k)
    """
    # 当たりの確率が 0 なら当たりの数は 0, 1 なら n に決まること
    if p <= 0.0:
        return (1.0 if k == 0 else 0.0), 1.0
    if p >= 1.0:
        return 1.0, (1.0 if k == n else 0.0)

    # 平均より外側の片側だけを足し, もう片側は 1 から引いた残り
    point = math.exp(log_pmf(k, n, p))
    if k >= n * p:
        upper = tail_from(k, n, p, 1)
        lower = 1.0 - upper + point
    else:
        lower = tail_from(k, n, p, -1)
        upper = 1.0 - lower + point
    tails = (min(1.0, max(0.0, upper)), min(1.0, max(0.0, lower)))

    return tails


def chance_text(p: float) -> str:
    """
    片側の確率を「N 回に 1 回ほど」の文にする関数

    Parameters
    ----------
    p: float
        片側の確率 (0 以上 1 以下)

    Returns
    ----------
    text: str
        N は 1 / p を候補の回数のうち対数で最も近いものに丸めた値.
        1 / p が 1000 を超えれば「1000 回に 1 回もない」
    """
    # 0 と 1000 回に 1 回より小さい確率は「もない」の文
    if p <= 0.0 or 1.0 / p > CHANCE_LIMIT:
        return f"{CHANCE_LIMIT} 回に 1 回もない"
    ratio = math.log(max(1.0, 1.0 / p))
    step = min(CHANCE_STEPS, key=lambda value: abs(math.log(value) - ratio))
    text = f"{step} 回に 1 回ほど"

    return text


def chance_line(p: float, column: Optional[str] = None) -> str:
    """
    判定に添える, この差が偶然で起きる見込みの文を作る関数

    Parameters
    ----------
    p: float
        実際の差の向きの片側の確率
    column: Optional[str] = None
        差を出した正解の列の名前 (列ごとに判定したとき. 無ければ「この差」)

    Returns
    ----------
    line: str
        p が 0.5 以上なら「この差は偶然でもよく起きます」, 他は
        「この差が偶然で起きる見込み: N 回に 1 回ほど」. column を与えれば
        「この差」の代わりに「<列> の差」
    """
    # 半分以上の確率は回数にせず, よく起きることの文 (「1 回に 1 回」を避ける)
    subject = "この差" if column is None else f"{column} の差"
    if p >= OFTEN:
        return f"{subject}は偶然でもよく起きます。"
    line = f"{subject}が偶然で起きる見込み: {chance_text(p)}。"

    return line


def level_of(upper: float, lower: float) -> VerdictLevel:
    """
    上回る側と下回る側の片側の確率から判定を決める関数

    Parameters
    ----------
    upper: float
        上回る側の片側の確率
    lower: float
        下回る側の片側の確率

    Returns
    ----------
    level: VerdictLevel
        good (上回る側が境の未満), bad (下回る側が境の未満), unclear (他)
    """
    level: VerdictLevel = "unclear"
    if upper < SIGNIFICANCE:
        level = "good"
    elif lower < SIGNIFICANCE:
        level = "bad"

    return level


def unknown(reason: str) -> Verdict:
    """
    判定できないことを返す関数

    Parameters
    ----------
    reason: str
        判定できない理由 (1 行)

    Returns
    ----------
    verdict: Verdict
        level が unknown の判定
    """
    verdict = Verdict(level="unknown", title=TITLES["unknown"], reason=reason)

    return verdict


def unit_reasons(unit: str) -> tuple[str, str]:
    """
    数える単位ごとの, 評価が無いことと全てで誤差が同じことの理由を返す関数

    Parameters
    ----------
    unit: str
        判定の文で数える単位 (ITEM_UNIT なら件の文. 他は行の文)

    Returns
    ----------
    reasons: tuple[str, str]
        評価が無いときの理由と, 全てで誤差が同じときの理由
    """
    reasons = (
        (NO_ITEMS, NO_ITEM_DIFFERENCE) if unit == ITEM_UNIT
        else (NO_ROWS, NO_DIFFERENCE)
    )

    return reasons


def judged(
    level: VerdictLevel, text: str, p_value: float, split: str, rows: int,
    unit: str = ROW_UNIT
) -> Verdict:
    """
    判定できた結果を組み立てる関数

    Parameters
    ----------
    level: VerdictLevel
        判定
    text: str
        数を入れた 1 文
    p_value: float
        実際の差の向きの片側の確率
    split: str
        使った分割 (test か valid)
    rows: int
        評価の行の数
    unit: str = ROW_UNIT
        文で数えた単位

    Returns
    ----------
    verdict: Verdict
        見出しと偶然で起きる見込みの文を付けた判定
    """
    verdict = Verdict(
        level=level, title=TITLES[level], text=text,
        chance=chance_line(p_value),
        split=split, rows=rows, p_value=p_value, unit=unit
    )

    return verdict


def answer_text(answer: Any) -> Optional[str]:
    """
    文に出す単純な答えを文字にする関数

    Parameters
    ----------
    answer: Any
        評価の trivial_answer の値

    Returns
    ----------
    text: Optional[str]
        文字か数を文字にしたもの. 他 (無い, 真偽値, nan など) は None
    """
    # 文字と有限の数だけ (真偽値は除外)
    text: Optional[str] = None
    if isinstance(answer, str) and answer.strip():
        text = answer.strip()
    elif isinstance(answer, int) and not isinstance(answer, bool):
        text = str(answer)
    elif isinstance(answer, float) and math.isfinite(answer):
        text = f"{answer:.4g}"

    return text


def judge_classification(
    n: int, k: int, k0: int, split: str, answer: Optional[str] = None,
    name: Optional[str] = None, rate: Optional[float] = None,
    unit: str = ROW_UNIT
) -> Verdict:
    """
    分類の accuracy を, 常に最頻値を返すモデルと比べて判定する関数

    Parameters
    ----------
    n: int
        評価の行の数
    k: int
        モデルが当てた行の数
    k0: int
        常に最頻値を返すモデルが当てる行の数
    split: str
        使った分割 (test か valid)
    answer: Optional[str] = None
        最頻値 (文に出す. 分からなければ None)
    name: Optional[str] = None
        比べる相手の名前 (「は」「より」の前に置く名詞の句)
    rate: Optional[float] = None
        別のデータで数えた相手の accuracy (k0 の代わりに使う)
    unit: str = ROW_UNIT
        文で数える単位 (表のデータは行, ファイルは件)

    Returns
    ----------
    verdict: Verdict
        二項分布 B(n, k0 / n) (rate を与えれば B(n, rate)) で k を比べた
        判定. n が 0 か MAX_ROWS を超えれば判定できない
    """
    # 行の無い評価と, 行の多すぎる評価の除外
    if n <= 0:
        return unknown(unit_reasons(unit)[0])
    if n > MAX_ROWS:
        return unknown(TOO_LARGE)

    # 相手の accuracy p0 に対する当たりの数の片側の確率
    p0 = k0 / n if rate is None else rate
    upper, lower = binomial_tails(k, n, p0)
    level = level_of(upper, lower)
    p_value = upper if k >= n * p0 else lower

    # 数を入れた 1 文
    where = (f"{SPLIT_LABELS[split]}の {n:,} {unit}で、accuracy は "
             f"{k / n:.1%} ({k}/{n}) でした。")
    shown = f"{p0:.1%}"
    if name is None:
        name = (f"常に「{answer}」を返すモデル" if answer is not None
                else "常に最頻値を返すモデル")
    # 相手の値も同じ行で数えたときは「同じ 225 行で、」と添える (モデルの
    # accuracy と同じデータの数だと分かるように. 呼ぶ側が別のデータの数と
    # 並べて出すため). 別のデータで数えた値 (rate) には添えない
    if rate is None:
        where += f"同じ {n:,} {unit}で、"
    if level == "good":
        text = f"{where}{name} ({shown}) を上回りました。"
    elif level == "bad":
        text = f"{where}{particle_ready(name)}でも {shown} 当たります。"
    else:
        text = f"{where}{particle_ready(name)}は {shown} です。"
    if rate is not None:
        text += REPORTED_NOTE
    verdict = judged(level, text, p_value, split, n, unit)

    return verdict


def judge_regression(
    n: int, better: int, worse: int, split: str,
    answer: Optional[str] = None, name: Optional[str] = None,
    item_metric: Optional[str] = None, unit: str = ROW_UNIT
) -> Verdict:
    """
    回帰の行ごとの絶対誤差を, 常に平均値を返すモデルと符号検定で比べて判定
    する関数

    Parameters
    ----------
    n: int
        評価の行の数
    better: int
        モデルの絶対誤差が比べる相手より小さい行の数
    worse: int
        モデルの絶対誤差が大きい行の数
    split: str
        使った分割 (test か valid)
    answer: Optional[str] = None
        学習用の平均 (文に出す. 分からなければ None)
    name: Optional[str] = None
        比べる相手の名前 (「より」の前に置く名詞の句)
    item_metric: Optional[str] = None
        1 件ごとに数える指標 (ITEM_METRICS のキー). 文を件で数え, その指標
        の言葉で言う
    unit: str = ROW_UNIT
        文で数える単位 (表のデータは行, ファイルは件)

    Returns
    ----------
    verdict: Verdict
        差のある行のうち better を B(better + worse, 0.5) で比べた判定.
        行が無いか, 差のある行が無いか, 行が MAX_ROWS を超えれば判定
        できない
    """
    # 行か差のある行の無い評価と, 行の多すぎる評価の除外
    words = ITEM_METRICS.get(item_metric or "")
    if words:
        unit = ITEM_UNIT
    no_rows, no_difference = unit_reasons(unit)
    if n <= 0:
        return unknown(no_rows)
    if n > MAX_ROWS:
        return unknown(TOO_LARGE)
    m = better + worse
    if m <= 0:
        return unknown(words[2] if words else no_difference)

    # 符号検定 (差の無い行は除く)
    upper, lower = binomial_tails(better, m, 0.5)
    level = level_of(upper, lower)
    p_value = upper if better >= worse else lower

    # 数を入れた 1 文
    mean = f"常に平均値 ({answer}) " if answer is not None else "常に平均値"
    rival = particle_ready(name if name is not None
                           else f"{mean}を返すモデル")
    if words:
        text = (
            f"{SPLIT_LABELS[split]}の {n:,} 件のうち、{rival}より{words[0]}"
            f"件が {better:,} 件、{words[1]}件が {worse:,} 件でした。"
        )
    else:
        text = (
            f"{SPLIT_LABELS[split]}の {n:,} {unit}のうち、{rival}より誤差が"
            f"小さい{unit}が {better:,} {unit}、大きい{unit}が {worse:,} "
            f"{unit}でした。"
        )
    verdict = judged(level, text, p_value, split, n, unit)

    return verdict


def judge_reported_error(
    n: int, error: float, trivial_error: float, split: str,
    name: Optional[str] = None, error_name: Optional[str] = None,
    unit: str = ROW_UNIT
) -> Verdict:
    """
    回帰のモデルの誤差を, 別のデータで数えた相手の誤差と比べて判定する
    関数

    同じ行で比べる数が無いので確率は求めず, 誤差の大小だけで決める

    Parameters
    ----------
    n: int
        評価の行の数
    error: float
        モデルの誤差 (0 以上. 小さいほど良い)
    trivial_error: float
        別のデータで数えた相手の誤差 (0 以上)
    split: str
        使った分割 (test か valid)
    name: Optional[str] = None
        比べる相手の名前 (「より」の前に置く名詞の句)
    error_name: Optional[str] = None
        誤差の指標の画面の名前
    unit: str = ROW_UNIT
        文で数える単位 (表のデータは行, ファイルは件)

    Returns
    ----------
    verdict: Verdict
        モデルの誤差が相手以上なら bad, 小さければ good. p_value は None.
        n が 0 か MAX_ROWS を超えれば判定できない
    """
    # 行の無い評価と, 行の多すぎる評価の除外
    if n <= 0:
        return unknown(unit_reasons(unit)[0])
    if n > MAX_ROWS:
        return unknown(TOO_LARGE)

    # 誤差の大小と, 数を入れた文
    level: VerdictLevel = "bad" if error >= trivial_error else "good"
    label = error_name or "誤差"
    # 英字の名前 (MAE など) は後ろに空白を入れる
    spaced = f"{label} " if label[-1:].isascii() else label
    rival = name or "今のやり方"
    side = "なっていません" if level == "bad" else "なりました"
    text = (
        f"{SPLIT_LABELS[split]}の {n:,} {unit}で、{spaced}は {error:.4g} でした。"
        f"{rival} ({trivial_error:.4g}) より小さく{side}。{REPORTED_NOTE}"
    )
    title = REPORTED_BAD_TITLE if level == "bad" else TITLES[level]
    verdict = Verdict(
        level=level, title=title, text=text, chance=REPORTED_CHANCE,
        split=split, rows=n, unit=unit
    )

    return verdict


def number_of(row: dict[str, Any], column: str) -> Optional[float]:
    """
    評価の行から 0 以上の有限の数を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    number: Optional[float]
        0 以上の有限の数. 他 (真偽値, 負, nan, 無い) は None
    """
    # 有限の 0 以上の数だけ (真偽値は除外)
    value = row.get(column)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None

    return number


def present(row: dict[str, Any], column: str) -> bool:
    """
    評価の行に値の入った列があるかを返す関数

    評価のファイルを読むと, 他の行にだけある列も None で埋まるので, 列の
    名前があるかでなく値が None でないかで見る

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    found: bool
        値が None でなければ真
    """
    found = row.get(column) is not None

    return found


def count_of(row: dict[str, Any], column: str) -> Optional[int]:
    """
    評価の行から 0 以上の整数の数を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    count: Optional[int]
        0 以上の整数 (整数の値の float も含む). 他 (真偽値, 負, 小数,
        無い) は None
    """
    # 0 以上の整数だけ (真偽値は除外)
    value = row.get(column)
    count: Optional[int] = None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        count = value
    elif isinstance(value, float) and value.is_integer():
        count = int(value)
    if count is not None and count < 0:
        return None

    return count


def is_constant_row(row: dict[str, Any]) -> bool:
    """
    判定の表か損の差の表の行が, 常に同じ値か同じ行動を返す相手の行かを
    返す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行

    Returns
    ----------
    constant: bool
        種類 (trivial_kind) が constant なら True, KIND_NAMES の種類なら
        False. 種類の無い古い行と知らない種類の行は, 答え (trivial_answer)
        を書いた行か, 名前が CONSTANT_HEADS で始まる行なら True
    """
    kind = row.get("trivial_kind")
    if kind == "constant":
        return True
    if isinstance(kind, str) and kind in KIND_NAMES:
        return False
    raw = row.get("trivial_name")
    name = raw.strip() if isinstance(raw, str) else ""
    constant = (
        answer_text(row.get("trivial_answer")) is not None
        or name.startswith(CONSTANT_HEADS)
    )

    return constant


def is_current_row(row: dict[str, Any]) -> bool:
    """
    判定の表か損の差の表の行が, 今のやり方と比べた行かを返す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行

    Returns
    ----------
    current: bool
        種類 (trivial_kind) が current なら True, KIND_NAMES の他の種類
        (微調整の前のモデルなど) なら False. 種類の無い古い行と知らない種類の
        行は常に同じ答えを返す相手でない行 (今のやり方の名前だけを書いた
        行) なら True
    """
    kind = row.get("trivial_kind")
    if isinstance(kind, str) and kind in KIND_NAMES:
        current = kind == "current"
    else:
        current = not is_constant_row(row)

    return current


def verdict_from_row(
    row: dict[str, Any], split: str, item_metric: Optional[str] = None
) -> Verdict:
    """
    判定の数を書いた評価の 1 行から判定する関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行. rows と, 分類は correct と trivial_correct か
        trivial_rate, 回帰は better_rows と worse_rows か error と
        trivial_error を見る (相手の名前 trivial_name は任意)
    split: str
        使った分割 (test か valid)
    item_metric: Optional[str] = None
        回帰の数が 1 件ごとに数える指標で比べたものなら, その指標

    Returns
    ----------
    verdict: Verdict
        分類か回帰の判定. 数の形が違えば判定できない. 文は行の unit の列で
        数える
    """
    # 行の数, 数える単位, 単純な答えと, 相手の名前
    n = count_of(row, "rows")
    unit = row_unit(row) or ROW_UNIT
    answer = answer_text(row.get("trivial_answer"))
    raw_name = row.get("trivial_name")
    name = raw_name.strip() if isinstance(raw_name, str) else None
    name = name or None
    if item_metric in ITEM_CONSTANTS and is_constant_row(row):
        name = ITEM_CONSTANTS[item_metric]
    if n is None:
        return unknown(BAD_SHAPE)

    # 分類で, 相手の accuracy を別のデータで数えた値
    if present(row, "trivial_rate"):
        k = count_of(row, "correct")
        rate = number_of(row, "trivial_rate")
        if k is None or rate is None or k > n or rate > 1:
            return unknown(BAD_SHAPE)
        return judge_classification(
            n, k, 0, split, answer, name, rate, unit
        )

    # 分類 (当たりの数)
    if present(row, "correct") or present(row, "trivial_correct"):
        k = count_of(row, "correct")
        k0 = count_of(row, "trivial_correct")
        if k is None or k0 is None or k > n or k0 > n:
            return unknown(BAD_SHAPE)
        return judge_classification(
            n, k, k0, split, answer, name, unit=unit
        )

    # 回帰で, 相手の誤差を別のデータで数えた値
    if present(row, "trivial_error"):
        error = number_of(row, "error")
        trivial_error = number_of(row, "trivial_error")
        raw_label = row.get("error_name")
        label = raw_label.strip() if isinstance(raw_label, str) else None
        if error is None or trivial_error is None:
            return unknown(BAD_SHAPE)
        return judge_reported_error(
            n, error, trivial_error, split, name, label or None, unit
        )

    # 回帰 (誤差の小さい行と大きい行の数)
    better = count_of(row, "better_rows")
    worse = count_of(row, "worse_rows")
    if better is None or worse is None or better + worse > n:
        return unknown(BAD_SHAPE)
    verdict = judge_regression(
        n, better, worse, split, answer, name, item_metric, unit
    )

    # チャンネルごとに数えた行は, どのチャンネルの数かを頭に付ける
    column = text_of(row, "column")
    if column is not None and row.get("unit") == ITEM_ROWS and verdict.text:
        verdict = replace(
            verdict, text=f"{particle_ready(column)}では、{verdict.text}",
            chance=chance_line(verdict.p_value or 0.0, column)
        )

    return verdict


def with_unit(evaluation: EvaluationLike, unit: str) -> Evaluation:
    """
    評価の行に, 判定の文で数える単位を書く関数

    Parameters
    ----------
    evaluation: EvaluationLike
        実験の評価
    unit: str
        数える単位

    Returns
    ----------
    stamped: Evaluation
        行に unit の列が無ければ unit を足した評価 (元は変えない. 行で
        ない値と, 行の並びでない評価はそのまま)
    """
    rows = evaluation.rows
    if isinstance(rows, list):
        rows = [
            {**row, "unit": unit}
            if isinstance(row, dict) and not text_of(row, "unit") else row
            for row in rows
        ]
    stamped = Evaluation(
        name=evaluation.name, split=evaluation.split, kind=evaluation.kind,
        rows=rows, total_rows=evaluation.total_rows,
        columns=list(getattr(evaluation, "columns", None) or []),
        better=dict(getattr(evaluation, "better", None) or {}),
        baseline=getattr(evaluation, "baseline", None),
        guard=bool(getattr(evaluation, "guard", False)),
    )

    return stamped


def unit_of(verdict: Verdict, unit: str) -> Verdict:
    """
    判定に数えた単位を入れる関数

    判定の関数は文を作ったときの単位を入れるので, 文の無い判定 (判定
    できない, 差の表) にだけ渡した単位を入れる

    Parameters
    ----------
    verdict: Verdict
        判定
    unit: str
        verdict_of に渡した単位

    Returns
    ----------
    found: Verdict
        単位が行のままの判定に unit を入れたもの (他はそのまま)
    """
    found = verdict
    if verdict.unit == ROW_UNIT and unit != ROW_UNIT:
        found = replace(verdict, unit=unit)

    return found


def verdict_of(
    evaluations: Sequence[EvaluationLike], unit: str = ROW_UNIT
) -> Verdict:
    """
    実験の評価から結果の良し悪しを判定する関数

    Parameters
    ----------
    evaluations: Sequence[EvaluationLike]
        実験の評価 (evaluations/ を読んだもの)
    unit: str = ROW_UNIT
        判定の文で数える単位 (表のデータは行, ファイルは件). 評価の行に
        unit の列があれば, そちらを使う

    Returns
    ----------
    verdict: Verdict
        次の順に決めた判定. どれも unit に数えた単位を入れ, できていない評価
        があれば緑と灰を黄にする (with_missing)

        - trivial_<分割> の表 (table_verdict). テスト用が無ければ検証用
        - 同じ分割の decision_<分割> の表 (decision_verdict). 指標の判定を
          metric_verdict に入れる
        - 式を組み立てて学習した実験 (composed_verdict)
        - 公開モデルの特徴でグループに分けた実験 (grouped_verdict)
        - 比べる相手との差の表 (diff_verdict)
    """
    # 単位を評価の行に書いてから (行の unit の列が無いものだけ), 名前と
    # 分割の合う評価を, テスト用を先に探す
    if unit != ROW_UNIT:
        evaluations = [with_unit(evaluation, unit)
                       for evaluation in evaluations]
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    tables = judged_tables(by_name)
    if tables is not None:
        split, evaluation, decision = tables
        metric = (
            trivial_verdict(evaluation, by_name, split)
            if evaluation is not None else None
        )
        verdict = decision_of(decision, by_name, split, metric)
    else:
        verdict = (composed_verdict(by_name) or grouped_verdict(by_name)
                   or diff_verdict(evaluations))
    verdict = unit_of(with_missing(verdict, by_name), unit)

    return verdict


def with_missing(
    verdict: Verdict, by_name: dict[str, EvaluationLike]
) -> Verdict:
    """
    できていない評価があれば, 判定を緑にせず, 何ができていないかを文に足す
    関数

    Parameters
    ----------
    verdict: Verdict
        できている評価だけで決めた判定
    by_name: dict[str, EvaluationLike]
        評価の名前から評価

    Returns
    ----------
    added: Verdict
        緑と灰は黄にし, 見出しを MISSING_TITLE にして, できていない評価の
        名前と次にすることを文に足した判定. 黄と赤は色と見出しをそのまま
        にして文だけを足す. できていない評価が無ければそのまま
    """
    evaluation = by_name.get(MISSING_EVALUATION)
    if evaluation is None:
        return verdict
    rows = [row for row in evaluation.rows if isinstance(row, dict)] if (
        isinstance(evaluation.rows, list)
    ) else []
    names = list(dict.fromkeys(filter(None, (
        text_of(row, "name") for row in rows
    ))))

    # 赤は判定の表が無く差の表だけで負けたときもそのままにする. 灰に
    # そろえると, 推論の段階が渡した表で数え直し, 良い結論に変わりうるため.
    # 灰を黄にするのも同じ理由
    lowered = without_good(verdict)
    text = verdict.text or ""

    # グループ分けは比べる相手が無いので, 上回ったかの話にせず, いくつに分かれた
    # かの見出しを残す
    grouped = verdict == grouped_verdict(by_name)
    if verdict.level == "unknown":
        text += "" if verdict.reason == NOT_RECORDED else verdict.reason or ""
        lowered = replace(
            lowered, level="unclear", reason=None,
            title=verdict.title if grouped else MISSING_TITLE
        )

    # 今のやり方と比べていないことは, 1 度だけ言う
    told = untested_advice(by_name.get(UNTESTED_EVALUATION))
    rest = [name for name in names if name != MISSING_CURRENT] if (
        told and told in text
    ) else names
    note = ""
    if rest:
        shown = "と".join(f"「{name}」" for name in rest)
        note = MISSING_NAMED.format(names=shown)
    elif not names:
        note = MISSING_UNNAMED
    if UNTESTED_UNCLEAR in text:
        lowered = replace(lowered, title=MISSING_TITLE)
    elif verdict.level in ("good", "unknown") and not grouped:
        note += MISSING_UNCLEAR
    for advice in dict.fromkeys(text_of(row, "next") or "" for row in rows):
        note += advice if advice not in text else ""
    added = replace(lowered, text=with_note(text, note))

    return added


def without_good(verdict: Verdict, title: str = MISSING_TITLE) -> Verdict:
    """
    緑の判定を, 列ごとの結果と指標の判定も含めて黄にする関数

    Parameters
    ----------
    verdict: Verdict
        判定
    title: str = MISSING_TITLE
        黄にした判定の見出し

    Returns
    ----------
    lowered: Verdict
        緑を黄にし, 見出しを title にして, 偶然で起きる見込みを除いた判定.
        緑でない所はそのまま
    """
    metric = verdict.metric_verdict
    lowered = replace(
        verdict,
        columns=tuple(
            replace(column, level="unclear", small=False)
            if column.level == "good" else column
            for column in verdict.columns
        ),
        metric_verdict=(
            None if metric is None else without_good(metric, title)
        )
    )
    if verdict.level == "good":
        lowered = replace(lowered, level="unclear", title=title,
                          chance=None, p_value=None)

    return lowered


def untested_advice(evaluation: Optional[EvaluationLike]) -> str:
    """
    今のやり方と比べられなかった理由と次にすることの, 判定の文に入る形を返す
    関数

    Parameters
    ----------
    evaluation: Optional[EvaluationLike]
        current_untested の評価 (無ければ None)

    Returns
    ----------
    advice: str
        理由 (reason) と次にすること (next) をつないだ文 (untested_note が
        文の最後に入れる形). 次にすることが無ければ空
    """
    rows = evaluation.rows if evaluation is not None else None
    if not isinstance(rows, list) or not rows or not isinstance(rows[0],
                                                                dict):
        return ""
    follow = text_of(rows[0], "next")
    advice = f"{text_of(rows[0], 'reason') or ''}{follow}" if follow else ""

    return advice


def judged_tables(
    by_name: dict[str, EvaluationLike]
) -> Optional[tuple[str, Optional[EvaluationLike], Optional[EvaluationLike]]]:
    """
    判定に使う分割と, その分割の判定の表と損の差の表を選ぶ関数

    Parameters
    ----------
    by_name: dict[str, EvaluationLike]
        評価の名前から評価

    Returns
    ----------
    tables: Optional[tuple[str, Optional[EvaluationLike],
        Optional[EvaluationLike]]]
        分割 (テスト用が先. 無ければ検証用), trivial_<分割> の評価と
        decision_<分割> の評価 (どちらか片方は None のことがある). 名前と
        分割の合う表がどちらも無ければ None
    """
    for (name, split), (decision_name, _) in zip(
        VERDICT_EVALUATIONS, DECISION_EVALUATIONS
    ):
        evaluation = by_name.get(name)
        if evaluation is not None and evaluation.split != split:
            evaluation = None
        decision = by_name.get(decision_name)
        if decision is not None and decision.split != split:
            decision = None
        if evaluation is not None or decision is not None:
            return split, evaluation, decision

    return None


def has_current_row(evaluation: Optional[EvaluationLike]) -> bool:
    """
    判定の表か損の差の表に, 今のやり方と比べた行があるかを返す関数

    Parameters
    ----------
    evaluation: Optional[EvaluationLike]
        trivial_<分割> か decision_<分割> の評価 (無ければ None)

    Returns
    ----------
    found: bool
        今のやり方の行 (is_current_row) があれば True. 損得で数えられなかった
        理由だけの行は数えない
    """
    if evaluation is None or uncounted_row(evaluation) is not None:
        return False
    rows = evaluation.rows
    found = isinstance(rows, list) and any(
        isinstance(row, dict) and is_current_row(row) for row in rows
    )

    return found


def trivial_verdict(
    evaluation: EvaluationLike, by_name: dict[str, EvaluationLike],
    split: str
) -> Verdict:
    """
    trivial_<分割> の評価から, 指標で比べた判定を決める関数

    Parameters
    ----------
    evaluation: EvaluationLike
        trivial_<分割> の評価
    by_name: dict[str, EvaluationLike]
        評価の名前から評価
    split: str
        使う分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        表の判定 (table_verdict). 表の形が違えば判定できない. 次の所で文と
        見出しを足す

        - 今のやり方と比べなかったことの評価: untested_note と
          UNTESTED_TITLES
        - 常に同じ値を返す相手でない相手: 比べた相手を並べた文と, 最も手強い
          相手の呼び方 (named_rivals) と CHOSEN_TITLES
        - ITEM_METRICS の指標の行がある表: 常に同じ答えを返す相手を
          ITEM_CONSTANTS の呼び方で言う
    """
    if (
        evaluation.kind != "table" or evaluation.total_rows < 1
        or len(evaluation.rows) != evaluation.total_rows
    ):
        return unknown(BAD_SHAPE)
    judged, decided, chosen = table_judgment(evaluation.rows, split)
    constant = ITEM_CONSTANTS.get(
        item_metric_of(evaluation.rows) or "", UNTESTED_RIVAL
    )
    only = UNTESTED_COMPARED.replace(UNTESTED_RIVAL, constant)
    compared, titles = compared_rivals(
        decided, chosen, only,
        {level: title.replace(UNTESTED_RIVAL, constant)
         for level, title in UNTESTED_TITLES.items()},
        constant
    )
    if compared != only:
        untested = untested_note(
            by_name.get(UNTESTED_EVALUATION), split, compared
        )
        judged = named_rivals(
            judged, chosen, compared, untested is None, constant
        )
    verdict = with_untested(judged, by_name, split, compared, titles)
    verdict = with_partial(verdict, decided, split)

    return verdict


def with_partial(
    verdict: Verdict, rows: list[dict[str, Any]], split: str
) -> Verdict:
    """
    比べた行が評価の行の全部でないときに, 何行のうち何行で比べたかと, どんな
    行を除いたかを判定の文に足す関数

    Parameters
    ----------
    verdict: Verdict
        判定
    rows: list[dict[str, Any]]
        判定で比べた行. 全ての行で比べていなければ split_rows と left_out
        を持つ. どちらも無い表では, 他の相手より行の少ない今のやり方を探す
    split: str
        判定に使った分割

    Returns
    ----------
    added: Verdict
        PARTIAL_COUNTED と PARTIAL_CURRENT (除いた行の書いていない表では
        PARTIAL_BEFORE) を足した判定. 全ての行で比べたか, 判定できなければ
        そのまま
    """
    if verdict.level == "unknown" or not verdict.text:
        return verdict

    # 損得の列の値が無い行はどの相手とも数えていない. 今のやり方の値だけが
    # 無い行は今のやり方と比べた文で言う
    counted, current = [], []
    whole = max((count_of(row, "rows") or 0 for row in rows
                 if isinstance(row, dict) and not is_current_row(row)),
                default=0)
    for row in rows:
        part = partial_of(row, whole)
        if part is not None:
            (current if is_current_row(row) else counted).append(part)
    unit = next((text_of(row, "unit") for row in rows
                 if text_of(row, "unit")), ROW_UNIT)
    note = ""
    for (line, rest_line), parts in ((PARTIAL_COUNTED, counted),
                                     (PARTIAL_CURRENT, current)):
        if not parts or (parts is current and set(parts) <= set(counted)):
            continue
        # 正解の列ごとに行の数が違えば, 少ない列から多い列まで
        _, total, left = min(parts)
        numbers = sorted({count for count, _, _ in parts})
        shown = count_range(numbers)
        if f"比べられた {shown} {unit}" not in verdict.text:
            note += line.format(split=SPLIT_LABELS.get(split, split),
                                total=total, unit=unit, rows=shown)
        rest = count_range(sorted(total - number for number in numbers))
        note += (rest_line if left else PARTIAL_BEFORE).format(
            rest=rest, unit=unit, left=left
        )
    added = replace(verdict, text=with_note(verdict.text, note))

    return added


def count_range(numbers: list[int]) -> str:
    """
    行の数を, 文に出す形にする関数

    Parameters
    ----------
    numbers: list[int]
        小さい順の行の数 (1 つ以上)

    Returns
    ----------
    text: str
        桁区切りの数. 2 つ以上なら「<最も小さい数>〜<最も大きい数>」
    """
    text = "〜".join(f"{number:,}" for number in dict.fromkeys(
        (numbers[0], numbers[-1])
    ))

    return text


def partial_of(
    row: dict[str, Any], whole: int
) -> Optional[tuple[int, int, str]]:
    """
    評価の 1 行から, 分割の行の一部だけで比べたときの行の数を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    whole: int
        同じ表の, 常に同じ値を返す相手と比べた行の数 (無ければ 0)

    Returns
    ----------
    part: Optional[tuple[int, int, str]]
        比べた行の数, 分割の行の数, 除いた行がどんな行かの句 (書いていない
        今のやり方の行は空). 全ての行で比べたか, 形が違えば None
    """
    if not isinstance(row, dict):
        return None
    rows, total = count_of(row, "rows"), count_of(row, "split_rows")
    left = text_of(row, "left_out")
    if total is None and left is None and row.get("trivial_kind") == "current":
        total, left = whole, ""
    if rows is None or total is None or left is None or rows >= total:
        return None
    part = (rows, total, left)

    return part


def named_rivals(
    verdict: Verdict, chosen: list[dict[str, Any]], compared: str,
    listing: bool, constant: str = UNTESTED_RIVAL
) -> Verdict:
    """
    常に同じ値を返す相手でない相手とも比べた判定の文で, 最も手強い相手を
    呼び方で言い, 比べた相手を並べた文を足す関数

    今のやり方と比べなかったことの評価が無い実験でも, 何と比べたことと, どの
    相手で色が決まったかを文から読めるようにする

    Parameters
    ----------
    verdict: Verdict
        判定の表の判定 (table_judgment)
    chosen: list[dict[str, Any]]
        色を決めた行 (table_judgment)
    compared: str
        比べた相手を全て並べた文 (compared_rivals の CHOSEN_COMPARED)
    listing: bool
        compared を文に足すなら真
    constant: str = UNTESTED_RIVAL
        常に同じ答えを返す相手のまとめた呼び方

    Returns
    ----------
    named: Verdict
        文の HARDEST_NOTE を, 色を決めた相手の呼び方を入れた
        HARDEST_NAMED に替え, listing が真なら compared を足した判定.
        判定できなければそのまま
    """
    named = verdict
    if verdict.level == "unknown" or not verdict.text:
        return named
    text = verdict.text
    names, _ = rival_names(chosen, constant)
    if names and HARDEST_NOTE in text:
        # 助詞の前の空白は並べる文と同じ. 「のは」の後に英数字が続くときは
        # 前にも空白を置く (spaced と同じ)
        name = particle_ready("と、".join(names))
        if name[:1].isascii():
            name = " " + name
        text = text.replace(HARDEST_NOTE, HARDEST_NAMED.format(name=name))
    if listing:
        text = with_note(text, compared)
    named = replace(verdict, text=text)

    return named


def with_note(text: str, note: str) -> str:
    """
    判定の文に文を足す関数

    Parameters
    ----------
    text: str
        判定の文
    note: str
        足す文

    Returns
    ----------
    added: str
        text の後に note を足した文. text が COLUMNS_FOLLOW か
        CHANNELS_FOLLOW で終われば, その前に note を入れる (列ごとの結果を
        並べる前置きを最後に残すため)
    """
    follow = next((item for item in (CHANNELS_FOLLOW, COLUMNS_FOLLOW)
                   if text.endswith(item)), None)
    if follow is not None:
        added = f"{text[:-len(follow)]}{note}{follow}"
    else:
        added = text + note

    return added


def compared_rivals(
    decided: list[dict[str, Any]], chosen: list[dict[str, Any]],
    compared: str, titles: dict[VerdictLevel, str], constant: str
) -> tuple[str, dict[VerdictLevel, str]]:
    """
    比べた相手から, 今のやり方と比べなかったときの, 何と比べたかの文と
    見出しを選ぶ関数

    Parameters
    ----------
    decided: list[dict[str, Any]]
        判定で比べた行 (判定の表は table_judgment, 損の差の表は全ての行)
    chosen: list[dict[str, Any]]
        色を決めた行 (最も手強い相手の行. table_judgment か
        decision_judgment)
    compared: str
        相手が常に同じ値か同じ行動を返すものだけのときの文
    titles: dict[VerdictLevel, str]
        相手が常に同じ値か同じ行動を返すものだけのときの見出し
    constant: str
        常に同じ値か同じ行動を返す相手のまとめた呼び方

    Returns
    ----------
    found: tuple[str, dict[VerdictLevel, str]]
        比べた相手が常に同じ値か同じ行動を返すものだけなら compared と
        titles. 他の相手もあれば CHOSEN_COMPARED と CHOSEN_TITLES. 勝った
        相手まで「下回りました」と言わないよう, 赤と黄の見出しは色を決めた
        相手だけを言う
    """
    names, shorts = rival_names(decided, constant)
    if all(name == constant for name in names):
        found = (compared, titles)
        return found
    chosen_names, chosen_shorts = rival_names(chosen, constant)
    if not chosen_names:
        chosen_names, chosen_shorts = names, shorts
    found = (
        CHOSEN_COMPARED.format(names=particle_ready("と、".join(names))),
        {
            level: title.format(names=particle_ready(title_names(
                *((names, shorts) if level == "good"
                  else (chosen_names, chosen_shorts)), constant
            )))
            for level, title in CHOSEN_TITLES.items()
        },
    )

    return found


def title_names(names: list[str], shorts: list[str], constant: str) -> str:
    """
    見出しに入れる相手の呼び方を作る関数

    Parameters
    ----------
    names: list[str]
        相手の呼び方 (rival_names)
    shorts: list[str]
        相手の短い呼び方 (rival_names)
    constant: str
        常に同じ値か同じ行動を返す相手のまとめた呼び方

    Returns
    ----------
    text: str
        呼び方を「と、」でつないだもの. TITLE_NAMES_MAX を超えれば, 常に同じ
        答えの相手でない最初の相手の短い呼び方に「など」を付けたもの
    """
    text = "と、".join(names)
    if len(text) > TITLE_NAMES_MAX:
        first = next((short for name, short in zip(names, shorts)
                      if name != constant), shorts[0])
        text = f"{first}など"

    return text


def rival_names(
    rows: list[dict[str, Any]], constant: str
) -> tuple[list[str], list[str]]:
    """
    行の相手を, 種類 (trivial_kind) ごとの呼び方にする関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        判定の表か損の差の表の行
    constant: str
        常に同じ値か同じ行動を返す相手のまとめた呼び方

    Returns
    ----------
    found: tuple[list[str], list[str]]
        相手の呼び方と, 見出しに使う短い呼び方の並び (表に出た順, 重なり
        なし). 種類のある行は KIND_NAMES の呼び方. 種類の無い古い行と知らない
        種類の行は, is_constant_row が常に同じ値を返す相手とみなせば constant
        のまとめた呼び方で, ほかは名前のまま. 1 件を数えた行も, まとめるとどれ
        に負けたかを読めないので名前のまま
    """
    names: list[str] = []
    shorts: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw = row.get("trivial_name")
        name = raw.strip() if isinstance(raw, str) else ""
        kind = row.get("trivial_kind")
        if is_constant_row(row) and not (
            name and row.get("unit") == ITEM_ROWS
        ):
            name, short = constant, constant
        elif isinstance(kind, str) and kind in KIND_NAMES:
            name, short = KIND_NAMES[kind], KIND_SHORT_NAMES[kind]
        elif not name:
            continue
        else:
            short = name
        if name not in names:
            names.append(name)
            shorts.append(short)
    found = (names, shorts)

    return found


def with_untested(
    verdict: Verdict, by_name: dict[str, EvaluationLike], split: str,
    compared: str, titles: dict[VerdictLevel, str]
) -> Verdict:
    """
    今のやり方と比べなかったことの評価があれば, 判定の文と見出しを足す関数

    Parameters
    ----------
    verdict: Verdict
        判定
    by_name: dict[str, EvaluationLike]
        評価の名前から評価
    split: str
        判定に使った分割
    compared: str
        何と比べたかの 1 つ目の文
    titles: dict[VerdictLevel, str]
        判定ごとの, 何と比べたかを言う見出し

    Returns
    ----------
    added: Verdict
        文に untested_note を足し, 見出しが TITLES のままなら titles の
        見出しにした判定. 今のやり方の値があるのに学習のときに比べられな
        かったなら, 残りの相手を上回っていても黄にし, 訳を足す. 評価が無い
        か, 判定できなければそのまま
    """
    evaluation = by_name.get(UNTESTED_EVALUATION)
    note = untested_note(evaluation, split, compared)
    added = verdict
    if note and verdict.level != "unknown" and verdict.text:
        added = replace(verdict, text=with_note(verdict.text, note))
        if added.level == "good" and text_of(evaluation.rows[0], "next"):
            text = with_note(verdict.text, note + UNTESTED_UNCLEAR)
            added = replace(added, level="unclear", title=TITLES["unclear"],
                            text=text, chance=None, p_value=None)
        elif added.title == TITLES[added.level]:
            added = replace(added, title=titles[added.level])

    return added


def decision_of(
    evaluation: Optional[EvaluationLike],
    by_name: dict[str, EvaluationLike], split: str,
    metric: Optional[Verdict]
) -> Verdict:
    """
    decision_<分割> の評価から全体の判定を決め, 指標の判定を添える関数

    Parameters
    ----------
    evaluation: Optional[EvaluationLike]
        decision_<分割> の評価 (呼ぶ側は metric と両方を None にしない)
    by_name: dict[str, EvaluationLike]
        評価の名前から評価
    split: str
        使う分割 (test か valid)
    metric: Optional[Verdict]
        同じ分割の trivial_<分割> の表の判定

    Returns
    ----------
    verdict: Verdict
        損の差の表の判定 (decision_verdict) に, 指標の判定 (metric_verdict)
        と列ごとの結果 (columns) を入れたもの. 表の形が違えば判定できない.
        予測を使わずに決める場合と比べていなければ, 緑を黄にする
        (without_plain). 損の差の表が無いか, 数えられなかった理由と次にする
        ことだけの表なら, 指標の判定に損得で数えていないことを足したもの
        (with_uncounted)
    """
    if metric is not None and metric.level != "unknown" and (
        evaluation is None or uncounted_row(evaluation) is not None
    ):
        return with_uncounted(metric, evaluation, by_name)
    if evaluation is None:
        return metric if metric is not None else unknown(NOT_RECORDED)
    if (
        evaluation.kind != "table" or evaluation.total_rows < 1
        or len(evaluation.rows) != evaluation.total_rows
    ):
        verdict = replace(unknown(BAD_SHAPE), measure="decision")
    else:
        judged, chosen = decision_judgment(evaluation.rows, split)
        compared, titles = compared_rivals(
            evaluation.rows, chosen, DECISION_UNTESTED_COMPARED,
            DECISION_UNTESTED_TITLES, DECISION_UNTESTED_RIVAL
        )
        verdict = with_untested(judged, by_name, split, compared, titles)
        verdict = with_partial(verdict, evaluation.rows, split)
        if judged.level == "good":
            verdict = without_plain(verdict, by_name)
    verdict = replace(
        verdict, metric_verdict=metric,
        columns=metric.columns if metric is not None else ()
    )

    return verdict


def without_plain(
    verdict: Verdict, by_name: dict[str, EvaluationLike]
) -> Verdict:
    """
    予測を使わずに決める場合と比べていないことの評価があれば, 損の差の判定の
    緑を黄にし, 理由と次にすることを文に足す関数

    Parameters
    ----------
    verdict: Verdict
        損の差の表の相手を上回った判定
    by_name: dict[str, EvaluationLike]
        評価の名前から評価 (decision_no_prediction を探すため)

    Returns
    ----------
    lowered: Verdict
        見出しを PLAIN_TITLE にした黄の判定. 評価が無ければそのまま
    """
    evaluation = by_name.get(PLAIN_EVALUATION)
    if evaluation is None or not evaluation.rows:
        return verdict
    row = evaluation.rows[0]
    note = "".join(text_of(row, key) or "" for key in ("reason", "next"))
    lowered = replace(
        verdict, level="unclear", title=PLAIN_TITLE, chance=None,
        p_value=None,
        text=with_note(verdict.text or "", note + PLAIN_UNCLEAR)
    )

    return lowered


def uncounted_row(evaluation: EvaluationLike) -> Optional[dict[str, Any]]:
    """
    損の差の表が, 数えられなかった理由と次にすることだけの 1 行なら, その行を
    返す関数

    Parameters
    ----------
    evaluation: EvaluationLike
        decision_<分割> の評価

    Returns
    ----------
    row: Optional[dict[str, Any]]
        理由 (reason) と次にすること (next) のある行. 数えた行か, 次にする
        ことの無い行 (前の学習のスクリプトと, 値段と発注のテンプレートが書く, 判定
        できない理由だけの行) なら None
    """
    rows = evaluation.rows
    if (
        evaluation.kind != "table" or not isinstance(rows, list)
        or len(rows) != 1 or not isinstance(rows[0], dict)
    ):
        return None
    row = rows[0]
    told = text_of(row, "reason") and text_of(row, "next")

    return row if told else None


def with_uncounted(
    metric: Verdict, evaluation: Optional[EvaluationLike],
    by_name: dict[str, EvaluationLike]
) -> Verdict:
    """
    指標の判定に, 問題の設定で答えた損得で数えていないことを足す関数

    Parameters
    ----------
    metric: Verdict
        指標の判定 (判定できたもの)
    evaluation: Optional[EvaluationLike]
        数えられなかった理由の表 (uncounted_row が行を返すもの). 無ければ
        None
    by_name: dict[str, EvaluationLike]
        評価の名前から評価 (decision_uncountable を探すため)

    Returns
    ----------
    added: Verdict
        直せば数えられる理由があれば, 緑は黄にして見出しを UNCOUNTED_TITLE
        にし, 理由と次にすることを文に足した判定. 黄と赤は文だけを足す.
        数える仕組みがまだ無い課題なら, 色と見出しは変えずに文だけを足す.
        どちらでもなければそのまま
    """
    text = metric.text or ""
    if evaluation is None:
        # 答えを直しても数えられないので, 色は変えない
        found = by_name.get(UNCOUNTABLE_EVALUATION)
        rows = found.rows if found is not None else []
        note = "".join(
            f"{UNCOUNTABLE_NOTE}{text_of(row, 'reason') or ''}"
            for row in rows[:1]
        )
        return replace(metric, text=with_note(text, note)) if note else metric

    # 今のやり方と比べていない理由が同じなら, 理由と次にすることは 1 度だけ
    row = uncounted_row(evaluation) or {}
    reason, advice = (text_of(row, key) or "" for key in ("reason", "next"))
    note = f"{UNCOUNTED_NOTE}{reason}"
    if reason in text:
        note = UNCOUNTED_SAME
    if advice not in text:
        note += advice
    lowered = without_good(metric, UNCOUNTED_TITLE)
    if UNTESTED_UNCLEAR in text:
        lowered = replace(lowered, title=UNCOUNTED_TITLE)
    if metric.level == "good":
        note += UNCOUNTED_UNCLEAR
    added = replace(lowered, text=with_note(text, note))

    return added


def untested_note(
    evaluation: Optional[EvaluationLike], split: str,
    compared: str = UNTESTED_COMPARED
) -> Optional[str]:
    """
    今のやり方と比べなかったことの評価から, 判定の文に足す文を作る関数

    Parameters
    ----------
    evaluation: Optional[EvaluationLike]
        current_untested の評価 (無ければ None)
    split: str
        判定に使った分割 (評価の分割が違えば足さない)
    compared: str = UNTESTED_COMPARED
        何と比べたかの 1 つ目の文 (損の差の判定は
        DECISION_UNTESTED_COMPARED)

    Returns
    ----------
    note: Optional[str]
        何と比べたかの文. 問題の設定で答えた比べる相手の名前 (name) があれば,
        その相手とは比べていないことの文. 答えると比べられる問い
        (question) があれば, その問いに答えてから学習し直すことの文. 学習の
        ときに比べられないと分かり, 次にすること (next) があれば, 理由
        (reason) とその文.
        評価が無いか, 分割か形が合わなければ None
    """
    # 1 行の表で, 判定と同じ分割のものだけを使う
    if (
        evaluation is None or evaluation.kind != "table"
        or evaluation.split != split or not isinstance(evaluation.rows, list)
        or len(evaluation.rows) != 1 or not isinstance(evaluation.rows[0],
                                                       dict)
    ):
        return None
    row = evaluation.rows[0]
    name, question, reason, advice = (
        text_of(row, key) or ""
        for key in ("name", "question", "reason", "next")
    )

    # 何と比べたか, 答えた相手とは比べていないこと, 答えると比べる問い
    note = compared
    if name:
        note += UNTESTED_NAMED.format(name=name)
    if question:
        note += UNTESTED_QUESTION.format(
            question=question, rival=UNTESTED_RIVALS[0 if name else 1]
        )
    if advice:
        note += f"{'' if name else UNTESTED_CURRENT}{reason}{advice}"

    return note


def diff_columns(evaluation: EvaluationLike) -> list[tuple[str, str]]:
    """
    評価の表から, 向きを書いた比べる相手との差の列を集める関数

    Parameters
    ----------
    evaluation: EvaluationLike
        評価 (columns と better を持たなければ空として読む)

    Returns
    ----------
    metrics: list[tuple[str, str]]
        (<指標>, 向き) の並び (列の順). 向きは better の <指標>_diff,
        <指標>, <指標>_baseline の順に書いたもの (higher か lower)
    """
    columns = list(getattr(evaluation, "columns", None) or [])
    better = getattr(evaluation, "better", None) or {}
    metrics: list[tuple[str, str]] = []
    for column in columns:
        metric = column[:-len(DIFF_SUFFIX)]
        if not column.endswith(DIFF_SUFFIX) or not metric:
            continue
        if metric not in columns:
            continue
        direction = next((
            better.get(name) for name in (
                column, metric, f"{metric}_baseline"
            ) if better.get(name) in ("higher", "lower")
        ), None)
        if direction is not None:
            metrics.append((metric, direction))

    return metrics


def diff_ends(
    row: dict[str, Any], metric: str
) -> Optional[tuple[float, float]]:
    """
    差の表の行から, 比べる相手との差の信頼区間の両端を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    metric: str
        指標

    Returns
    ----------
    ends: Optional[tuple[float, float]]
        下の端と上の端. どちらかが無ければ None
    """
    low, high = (finite_of(row, f"{metric}{end}") for end in DIFF_ENDS)
    ends = None if low is None or high is None else (low, high)

    return ends


def diff_level(
    row: dict[str, Any], metric: str, direction: str, diff: float
) -> tuple[VerdictLevel, Optional[str]]:
    """
    比べる相手との 1 つの差の判定と, 偶然の見込みの文を決める関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行 (信頼区間の列は任意)
    metric: str
        指標
    direction: str
        指標の向き (higher か lower)
    diff: float
        差 (モデル - 相手)

    Returns
    ----------
    found: tuple[VerdictLevel, Optional[str]]
        差の信頼区間があれば, 0 を含むときは unclear, 含まないときは差の向き.
        行が MIN_METRIC_ROWS 未満の信頼区間は狭く出やすいので, 良い向きでも
        unclear にする. 信頼区間が無ければ差の向きだけで決め, 文は None
    """
    better = (diff > 0) == (direction == "higher")
    level: VerdictLevel = "good" if better else "bad"
    if abs(diff) <= DIFF_TOLERANCE:
        level = "unclear"
    ends = diff_ends(row, metric)
    if ends is None:
        return level, None

    # 信頼区間での判定と, その根拠の文
    low, high = ends
    rows = count_of(row, "rows")
    line = DIFF_BEYOND
    if low <= 0 <= high:
        level, line = "unclear", DIFF_WITHIN
    elif level == "good" and rows is not None and rows < MIN_METRIC_ROWS:
        level, line = "unclear", DIFF_FEW
    chance = line.format(
        label=particle_ready(METRIC_NAMES.get(metric, metric)), low=low,
        high=high, rows=rows, needed=MIN_METRIC_ROWS
    )

    return level, chance


def judge_diffs(
    row: dict[str, Any], metrics: list[tuple[str, str]], split: str,
    where: str, rival: Optional[str]
) -> Verdict:
    """
    比べる相手との差の表の 1 行を, 指標ごとの差の向きと, あれば差の信頼区間で
    判定する関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行 (<指標>, <指標>_baseline, <指標>_diff. 任意で差の 95 %
        信頼区間の <指標>_diff_low と <指標>_diff_high)
    metrics: list[tuple[str, str]]
        (<指標>, 向き) の並び
    split: str
        使った分割 (test, all か valid)
    where: str
        分割の文の名前 (「テスト用」など)
    rival: Optional[str]
        比べる相手の名前 (表の baseline. 無ければ「比べる相手」)

    Returns
    ----------
    verdict: Verdict
        最も悪い指標の判定 (p_value と rows は None). 偶然の見込みの文は, 全て
        の指標に差の信頼区間があればその文, 無ければ求めていないことの文. 使え
        る指標が無ければ判定できない
    """
    name = rival.strip() if isinstance(rival, str) and rival.strip() else (
        "比べる相手"
    )
    levels: list[VerdictLevel] = []
    lines: list[str] = []
    chances: list[str] = []
    for metric, direction in metrics:
        diff = finite_of(row, f"{metric}{DIFF_SUFFIX}")
        value = finite_of(row, metric)
        if diff is None or value is None:
            continue
        base = finite_of(row, f"{metric}_baseline")
        shown = f" ({base:.4g}) " if base is not None else ""
        label = METRIC_NAMES.get(metric, metric)
        # 括弧か英数字で終わる名前は, 助詞の前に空白を置く
        if label[-1].isascii():
            label += " "
        if label[0].isascii():
            label = " " + label
        level, chance = diff_level(row, metric, direction, diff)
        if abs(diff) <= DIFF_TOLERANCE:
            side = "と同じでした"
        elif level == "unclear":
            side = "と差があるとは言えません"
        else:
            side = f"より{'良い' if level == 'good' else '悪い'}値でした"
        levels.append(level)
        chances += [chance] if chance is not None else []
        lines.append(
            f"{where}で数えた{label}は {value:.4g} で、"
            f"{f'{name}{shown}' if shown else particle_ready(name)}{side}。"
        )
    if not levels:
        return unknown(BAD_SHAPE)

    # 最も悪い指標の判定 (良く見える指標だけで判定しないため)
    worst: VerdictLevel = next(
        level for level in ("bad", "unclear", "good") if level in levels
    )
    title = REPORTED_BAD_TITLE if worst == "bad" else TITLES[worst]
    verdict = Verdict(
        level=worst, title=title, text="".join(lines), split=split,
        chance=(
            "".join(chances) if len(chances) == len(lines) else DIFF_CHANCE
        )
    )

    return verdict


def composed_verdict(
    by_name: dict[str, EvaluationLike]
) -> Optional[Verdict]:
    """
    式を組み立てて学習した実験の結果を, 良し悪しを決めずに伝える関数

    Parameters
    ----------
    by_name: dict[str, EvaluationLike]
        評価の名前から評価

    Returns
    ----------
    verdict: Optional[Verdict]
        悪くなった値か守れていない条件があれば黄, 無ければ灰で, 比べた結果の
        見出しと文を持つ判定 (灰でも reason は None). 式ごとの値の表が無け
        れば None
    """
    reading = composed_reading(by_name)
    if reading is None:
        return None
    verdict = Verdict(
        level="unclear" if reading.caution else "unknown",
        title=reading.title, text=reading.text, split=reading.split
    )

    return verdict


def grouped_verdict(
    by_name: dict[str, EvaluationLike]
) -> Optional[Verdict]:
    """
    公開モデルの特徴でグループに分けた実験の結果を, 良し悪しを決めずに伝える関数

    Parameters
    ----------
    by_name: dict[str, EvaluationLike]
        評価の名前から評価

    Returns
    ----------
    verdict: Optional[Verdict]
        分け直すとグループが変わるときは黄, 変わらなければ灰で, いくつに分かれた
        かの見出しと文を持つ判定 (灰でも reason は None). グループ分けの評価を読
        めなければ None
    """
    reading = grouped_reading(by_name)
    if reading is None:
        return None
    verdict = Verdict(
        level="unclear" if reading.caution else "unknown",
        title=reading.title, text=reading.text
    )

    return verdict


def diff_verdict(evaluations: Sequence[EvaluationLike]) -> Verdict:
    """
    trivial_<分割> の表が無い実験を, 比べる相手との差の表で判定する関数

    Parameters
    ----------
    evaluations: Sequence[EvaluationLike]
        実験の評価

    Returns
    ----------
    verdict: Verdict
        テスト用, 全ての行, 検証用の順に, 守る指標でない 1 行の表で向きを
        書いた差の列を持つ最初の表 (同じ分割では名前の順) の判定. 無ければ
        記録していない
    """
    ordered = sorted(evaluations, key=lambda evaluation: evaluation.name)
    for split, where in DIFF_SPLITS:
        for evaluation in ordered:
            if (
                evaluation.split != split or evaluation.kind != "table"
                or getattr(evaluation, "guard", False)
                or evaluation.total_rows != 1 or len(evaluation.rows) != 1
            ):
                continue
            metrics = diff_columns(evaluation)
            if metrics:
                return judge_diffs(
                    evaluation.rows[0], metrics, split, where,
                    getattr(evaluation, "baseline", None)
                )
    verdict = unknown(NOT_RECORDED)

    return verdict


def upper_of(row: dict[str, Any]) -> float:
    """
    比べる相手の 1 行から, モデルが相手を上回る側の片側の確率を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        判定の数を書いた評価の 1 行 (verdict_from_row で判定できた行)

    Returns
    ----------
    upper: float
        上回る側の片側の確率 (大きいほど, モデルが上回ったと言いにくい
        手強い相手)
    """
    n = count_of(row, "rows") or 0
    if present(row, "trivial_rate"):
        k = count_of(row, "correct") or 0
        rate = number_of(row, "trivial_rate") or 0.0
        upper, _ = binomial_tails(k, n, rate)
    elif present(row, "trivial_error"):
        # 確率を求めないので, 負けていれば最も手強く, 勝っていれば最も易しい
        error = number_of(row, "error") or 0.0
        rival = number_of(row, "trivial_error") or 0.0
        upper = 1.0 if error >= rival else 0.0
    elif present(row, "correct") or present(row, "trivial_correct"):
        k = count_of(row, "correct") or 0
        k0 = count_of(row, "trivial_correct") or 0
        upper, _ = binomial_tails(k, n, k0 / n)
    else:
        better = count_of(row, "better_rows") or 0
        worse = count_of(row, "worse_rows") or 0
        upper, _ = binomial_tails(better, better + worse, 0.5)

    return upper


def hardest(rows: list[dict[str, Any]], split: str) -> Verdict:
    """
    比べる相手ごとの行から, 最も手強い相手との判定を選ぶ関数 (判定だけを
    返す hardest_judgment)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        判定の数を書いた評価の行 (1 行が 1 つの比べる相手. 1 行以上)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        hardest_judgment の判定
    """
    verdict, _ = hardest_judgment(rows, split)

    return verdict


def hardest_judgment(
    rows: list[dict[str, Any]], split: str,
    item_metric: Optional[str] = None
) -> tuple[Verdict, Optional[dict[str, Any]]]:
    """
    比べる相手ごとの行から, 最も手強い相手との判定と, その行を選ぶ関数

    モデルが相手を上回ったと言いにくい順 (上回る側の片側の確率が大きい順.
    同じなら先の行) で選ぶ. 平均と比べると良く見えても, 中央値や常に 0
    と比べると良くない偏った値で, 良く見える相手で判定しないため

    Parameters
    ----------
    rows: list[dict[str, Any]]
        判定の数を書いた評価の行 (1 行が 1 つの比べる相手. 1 行以上)
    split: str
        使った分割 (test か valid)
    item_metric: Optional[str] = None
        回帰の行が 1 件ごとに数える指標で件ごとに比べた数ならその指標
        (verdict_from_row の item_metric)

    Returns
    ----------
    found: tuple[Verdict, Optional[dict[str, Any]]]
        最も手強い相手との判定とその行. 判定できた相手が無ければ最初の行の
        判定と None. 判定できた相手が 2 つ以上なら, 文に HARDEST_NOTE を
        添える
    """
    pairs = [(row, verdict_from_row(row, split, item_metric))
             for row in rows]
    judged_rows = [pair for pair in pairs if pair[1].level != "unknown"]
    if not judged_rows:
        return pairs[0][1], None
    uppers = [upper_of(row) for row, _ in judged_rows]
    row, chosen = judged_rows[uppers.index(max(uppers))]
    if len(judged_rows) > 1:
        chosen = replace(
            chosen, text=f"{chosen.text}{HARDEST_NOTE}"
        )
    found = (chosen, row)

    return found


@dataclass(frozen=True)
class MetricRow:
    """
    問題の設定で選んだ指標で比べた評価の 1 行 (正解の列 × 比べる相手).
    diff_mean が None の行は問題で答えた今のやり方 (別のデータで数えた値)
    """

    column: str
    metric: str
    metric_name: str
    value: float
    trivial_name: str
    trivial_value: float
    rows: int
    diff_mean: Optional[float]
    diff_sd: Optional[float]


def metric_row_of(row: dict[str, Any], metric: str) -> Optional[MetricRow]:
    """
    評価の 1 行から, 選んだ指標で比べた行を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行 (metric, metric_name, column, value, trivial_value,
        rows, trivial_name, diff_mean, diff_sd)
    metric: str
        表で使う指標 (最初の metric のある行の指標)

    Returns
    ----------
    found: Optional[MetricRow]
        取り出した行. 指標が違うか, 値の形が違えば None. ITEM_METRICS の
        指標で常に同じ答えを返す相手の行は, 相手の名前を ITEM_CONSTANTS の
        呼び方にする
    """
    # 指標, 列の名前, 値と行の数の形 (0 以上と決まっていない指標は負の値
    # も読む)
    column = row.get("column")
    read = finite_of if row.get("metric") in SIGNED_METRICS else number_of
    value = read(row, "value")
    trivial_value = read(row, "trivial_value")
    rows = count_of(row, "rows")
    if (
        row.get("metric") != metric or not isinstance(column, str)
        or not column.strip() or value is None or trivial_value is None
        or rows is None or rows < 1
    ):
        return None
    if metric == "accuracy" and (value > 1 or trivial_value > 1):
        return None

    # 差の列はあるのに値が壊れている行 (文字や nan) は, 問題で答えた今の
    # やり方の行 (差が null) と見分けて飛ばす
    diff_mean = finite_of(row, "diff_mean")
    diff_sd = number_of(row, "diff_sd")
    if (
        (present(row, "diff_mean") and diff_mean is None)
        or (present(row, "diff_sd") and diff_sd is None)
    ):
        return None

    # 名前は無ければ指標と「比べる相手」
    raw_label = row.get("metric_name")
    label = raw_label.strip() if isinstance(raw_label, str) else ""
    raw_name = row.get("trivial_name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    if metric in ITEM_CONSTANTS and is_constant_row(row):
        # 判定の文の他の所と同じ名前で呼ぶ (verdict_from_row と同じ)
        name = ITEM_CONSTANTS[metric]
    found = MetricRow(
        column=column.strip(), metric=metric, metric_name=label or metric,
        value=value, trivial_name=name or "比べる相手",
        trivial_value=trivial_value, rows=rows,
        diff_mean=diff_mean, diff_sd=diff_sd
    )

    return found


def metric_rows_of(rows: list[dict[str, Any]]) -> list[MetricRow]:
    """
    評価の行から, 問題の設定で選んだ指標で比べた行を集める関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の行

    Returns
    ----------
    found: list[MetricRow]
        最初の metric のある行と同じ指標の, 形の合う行 (行の順). 指標が
        COLUMN_METRICS に無ければ空
    """
    metric = next((
        row.get("metric") for row in rows if present(row, "metric")
    ), None)
    found: list[MetricRow] = []
    if metric not in COLUMN_METRICS:
        return found
    for row in rows:
        entry = metric_row_of(row, metric)
        if entry is not None:
            found.append(entry)

    return found


def column_label(level: Any, small: Any, skill: Any) -> str:
    """
    列ごとの判定を画面に出す語にする関数

    応答の辞書の値 (保存した判定を読み直したものを含む) でも呼べるよう,
    引数の型は確認してから使う

    Parameters
    ----------
    level: Any
        列の判定 (good, unclear, bad, unknown. 他の値は unknown とみなす)
    small: Any
        差が小さいか (True のときだけ差が小さいとみなす)
    skill: Any
        判定に使った相手との差の割合 (数でなければ割合を出さない)

    Returns
    ----------
    label: str
        緑で差が小さい列は「差が小さい (12%)」. 差の割合が SMALL_SKILL
        以上なら (問題で答えた今のやり方との差で小さいとしたとき)
        割合を付けない「差が小さい」. 他は COLUMN_LABELS の語
    """
    if level == "good" and small is True:
        number = (
            float(skill)
            if isinstance(skill, (int, float)) and not isinstance(skill, bool)
            else math.nan
        )
        # 表の相手との割合が境以上のときに割合を出すと, 「差が小さい
        # (35%)」のように境と食い違うため, 割合を付けない
        label = (
            f"{SMALL_LABEL} ({math.floor(number * 100 + 0.5)}%)"
            if math.isfinite(number) and number < SMALL_SKILL
            else SMALL_LABEL
        )
    else:
        label = COLUMN_LABELS.get(str(level), COLUMN_LABELS["unknown"])

    return label


def skill_of(metric: str, value: float, trivial: float) -> Optional[float]:
    """
    モデルと相手の値から, 差の割合 (skill score) を求める関数

    Parameters
    ----------
    metric: str
        指標 (accuracy は誤り率で求める)
    value: float
        モデルの値
    trivial: float
        相手の値

    Returns
    ----------
    skill: Optional[float]
        1 - モデルの値 / 相手の値 (正ならモデルが良い). 割る数が 0 なら,
        モデルも 0 のとき 0, 他は None. 0 以上と決まっていない指標
        (SIGNED_METRICS) は None
    """
    # 0 以上と決まっていない指標は割合を出さない. accuracy は誤り率
    # (小さいほど良い) にそろえる
    if metric in SIGNED_METRICS:
        return None
    if metric == "accuracy":
        value, trivial = 1.0 - value, 1.0 - trivial
    if trivial <= 0.0:
        return 0.0 if value <= 0.0 else None
    skill = 1.0 - value / trivial

    return skill


def skill_key(entry: MetricRow) -> float:
    """
    最も手強い相手を選ぶときの並べ方の値を返す関数

    Parameters
    ----------
    entry: MetricRow
        選んだ指標で比べた行

    Returns
    ----------
    key: float
        差の割合 (求められなければ最も手強いとみなす負の無限大)
    """
    skill = skill_of(entry.metric, entry.value, entry.trivial_value)
    key = -math.inf if skill is None else skill

    return key


def gain_of(entry: MetricRow) -> float:
    """
    相手と比べたモデルの良さを, 良い向きを正にそろえて返す関数

    Parameters
    ----------
    entry: MetricRow
        選んだ指標で比べた行

    Returns
    ----------
    gain: float
        大きいほど良い指標 (HIGHER_METRICS) はモデルの値 - 相手の値, 他は
        相手の値 - モデルの値 (正ならモデルが良い)
    """
    gain = entry.value - entry.trivial_value
    if entry.metric not in HIGHER_METRICS:
        gain = -gain

    return gain


def hardest_key(entry: MetricRow) -> float:
    """
    列の判定で最も手強い相手を選ぶときの並べ方の値を返す関数

    Parameters
    ----------
    entry: MetricRow
        選んだ指標で比べた行

    Returns
    ----------
    key: float
        差の割合 (skill_key). 0 以上と決まっていない指標 (SIGNED_METRICS)
        は割合を出さないので, 良い向きにそろえた差 (gain_of)
    """
    key = (gain_of(entry) if entry.metric in SIGNED_METRICS
           else skill_key(entry))

    return key


def normal_tails(
    diff_mean: float, diff_sd: float, rows: int
) -> tuple[float, float]:
    """
    行ごとの差 (モデル - 相手. 負が良い) の平均を, 標準正規分布で
    検定した両側の片側の確率を求める関数

    Parameters
    ----------
    diff_mean: float
        行ごとの差の平均
    diff_sd: float
        行ごとの差の標準偏差 (0 以上)
    rows: int
        行の数 (MIN_METRIC_ROWS 以上)

    Returns
    ----------
    tails: tuple[float, float]
        上回る側 (差が負の側) P(Z <= z) と下回る側 P(Z >= z). 標準偏差が
        0 なら, 差が 0 で両方 0.5, 他は向きに合う側が 0
    """
    # 全ての行で差が同じ場合
    if diff_sd <= 0.0:
        if diff_mean == 0.0:
            return 0.5, 0.5
        return (0.0, 1.0) if diff_mean < 0 else (1.0, 0.0)

    # z = 平均 / (標準偏差 / √行の数) の正規分布の片側
    z = diff_mean / (diff_sd / math.sqrt(rows))
    tails = (
        0.5 * math.erfc(-z / math.sqrt(2.0)),
        0.5 * math.erfc(z / math.sqrt(2.0))
    )

    return tails


def judge_column(
    entries: list[MetricRow]
) -> Optional[tuple[ColumnVerdict, int, float]]:
    """
    1 つの正解の列の比べる相手の行から, 列の判定を決める関数

    Parameters
    ----------
    entries: list[MetricRow]
        その列の行 (行の順)

    Returns
    ----------
    result: Optional[tuple[ColumnVerdict, int, float]]
        列の判定, 比べた相手の数, 上回る側の片側の確率. 差の平均で検定
        できる行が無ければ None. 大きいほど良い指標 (HIGHER_METRICS) は,
        差の向きを逆にして検定する
    """
    # 差の割合が最も小さい相手 (割合を出さない指標は良い向きにそろえた
    # 差が最も小さい相手. 同じなら先の行) との, 差の平均の検定. 差は
    # 小さいほど良い向きにそろえる
    tested = [
        entry for entry in entries
        if entry.diff_mean is not None and entry.diff_sd is not None
    ]
    if not tested:
        return None
    chosen = min(tested, key=hardest_key)
    diff = chosen.diff_mean or 0.0
    if chosen.metric in HIGHER_METRICS:
        diff = -diff
    upper, lower = normal_tails(diff, chosen.diff_sd or 0.0, chosen.rows)
    level = level_of(upper, lower)
    p_value: Optional[float] = upper if diff <= 0 else lower

    # 問題で答えた今のやり方に勝っていなければ赤 (勝っても判定に使わない)
    reported = [entry for entry in entries if entry.diff_mean is None]
    lost = next((entry for entry in reported if gain_of(entry) <= 0), None)
    if lost is not None:
        chosen, level, p_value, upper = lost, "bad", None, 1.0

    # 緑で差の割合が小さい列の印 (勝った問題で答えた今のやり方との差の
    # 割合も含めて, 最も小さい差の割合で決める)
    skill = skill_of(chosen.metric, chosen.value, chosen.trivial_value)
    # (差の割合を求められない行は除く)
    skills = [
        skill_key(entry) for entry in [chosen] + reported
        if skill_key(entry) != -math.inf
    ]
    small = level == "good" and bool(skills) and min(skills) < SMALL_SKILL
    verdict = ColumnVerdict(
        column=chosen.column, metric=chosen.metric,
        metric_name=chosen.metric_name, value=chosen.value,
        trivial_name=chosen.trivial_name,
        trivial_value=chosen.trivial_value, skill=skill, level=level,
        small=small, p_value=p_value, rows=chosen.rows
    )
    result = (verdict, len(tested) + len(reported), upper)

    return result


def by_column(entries: list[MetricRow]) -> dict[str, list[MetricRow]]:
    """
    選んだ指標で比べた行を, 正解の列ごとにまとめる関数

    Parameters
    ----------
    entries: list[MetricRow]
        選んだ指標で比べた行

    Returns
    ----------
    groups: dict[str, list[MetricRow]]
        列の名前 (最初に出た順) から行の並び
    """
    groups: dict[str, list[MetricRow]] = {}
    for entry in entries:
        groups.setdefault(entry.column, []).append(entry)

    return groups


def spaced(label: str) -> str:
    """
    指標の名前を, 文の中に置く形にする関数

    Parameters
    ----------
    label: str
        指標の画面の名前

    Returns
    ----------
    text: str
        英数字で始まる名前は前に, 終わる名前は後に空白を置いた名前
    """
    text = label
    if text[:1].isascii():
        text = " " + text
    if text[-1:].isascii():
        text += " "

    return text


def particle_ready(name: str) -> str:
    """
    相手の名前を, 後ろに助詞を置く形にする関数

    Parameters
    ----------
    name: str
        相手の名前

    Returns
    ----------
    text: str
        括弧か英数字で終わる名前は後ろに空白を置いた名前
    """
    text = f"{name} " if name[-1:].isascii() or name[-1:] == "）" else name

    return text


def worse_text(name: str, value: float, trivial_value: float) -> str:
    """
    問題で答えた今のやり方と同じか負けたときの, 値の文を作る関数

    Parameters
    ----------
    name: str
        相手の名前
    value: float
        モデルの値
    trivial_value: float
        相手の値

    Returns
    ----------
    text: str
        「<相手> (<値>) より悪い値です。」(同じ値なら「と同じ値です。」) に
        目安であることの文を足した文
    """
    side = "と同じ値です。" if value == trivial_value else "より悪い値です。"
    text = f"{name} ({trivial_value:.4g}) {side}{REPORTED_NOTE}"

    return text


def side_word(column: ColumnVerdict) -> str:
    """
    緑か赤の列の値を, 相手の値の後ろで何と言うかを返す関数

    Parameters
    ----------
    column: ColumnVerdict
        緑か赤の列の判定

    Returns
    ----------
    word: str
        「より良い」か「より悪い」. 文に出す桁 (4 桁) で相手と同じ値に
        なるなら「とほぼ同じで、わずかに良い」か「…悪い」
    """
    near = f"{column.value:.4g}" == f"{column.trivial_value:.4g}"
    side = "良い" if column.level == "good" else "悪い"
    word = f"{NEARLY if near else 'より'}{side}"

    return word


def single_column_text(
    column: ColumnVerdict, count: int, split: str, unit: str = ROW_UNIT,
    named: bool = False
) -> str:
    """
    正解の列が 1 つのときの, 選んだ指標の判定の文を作る関数

    Parameters
    ----------
    column: ColumnVerdict
        列の判定
    count: int
        比べた相手の数
    split: str
        使った分割 (test か valid)
    unit: str = ROW_UNIT
        文で数える単位 (metric_verdict が決める)
    named: bool = False
        列の名前を頭に付けるか (他のチャンネルを判定に使わなかったとき)

    Returns
    ----------
    text: str
        モデルの値と最も手強い相手の値を入れた文
    """
    # モデルの値の文
    label = spaced(column.metric_name)
    rival = particle_ready(column.trivial_name)
    shown = f"{column.trivial_value:.4g}"
    count_text = f"{column.rows:,} {unit}"
    text = (
        f"{SPLIT_LABELS[split]}の {count_text}で、問題の設定で選んだ"
        f"{label}は {column.value:.4g} でした。"
    )
    if named:
        text = f"{particle_ready(column.column)}では、{text}"

    # 問題で答えた今のやり方に負けた列は, 目安であることを添える
    if column.p_value is None:
        text += worse_text(
            column.trivial_name, column.value, column.trivial_value
        )
        return text

    # 相手の値の文
    text += f"同じ {count_text}で、"
    if column.level == "unclear":
        text += f"{rival}は {shown} で、差があるとは言えません。"
    else:
        text += f"この値は、{rival}の {shown} {side_word(column)}値です。"
    if count > 1:
        text += HARDEST_NOTE

    return text


def many_columns_text(
    columns: list[ColumnVerdict], rows: int, split: str,
    unit: str = ROW_UNIT, channels: bool = False
) -> str:
    """
    正解の列が 2 つ以上のときの, 選んだ指標の判定の文を作る関数

    Parameters
    ----------
    columns: list[ColumnVerdict]
        列ごとの判定
    rows: int
        評価の行の数
    split: str
        使った分割 (test か valid)
    unit: str = ROW_UNIT
        文で数える単位 (metric_verdict が決める)
    channels: bool = False
        列が数値の配列のチャンネルか (「列ごと」を「チャンネルごと」と言う)

    Returns
    ----------
    text: str
        何で比べたかの文と, 緑でない列ごとの文 (全て緑なら列ごとの結果を
        見るように促す文)
    """
    place = CHANNEL_PLACE if channels else "列"
    label = spaced(columns[0].metric_name)
    text = (
        f"{SPLIT_LABELS[split]}の {rows:,} {unit}で、問題の設定で選んだ"
        f"{label}を{place}ごとに比べました。"
    )
    lines: list[str] = []
    for column in columns:
        rival = particle_ready(column.trivial_name)
        if column.level == "good":
            continue
        if column.p_value is None:
            lines.append(f"{column.column} は" + worse_text(
                column.trivial_name, column.value, column.trivial_value
            ))
        elif column.level == "bad":
            lines.append(f"{column.column} は、{rival}{side_word(column)}"
                         "値です。")
        else:
            lines.append(f"{column.column} は、{rival}と差があるとは言えません。")
    text += "".join(lines) or (
        CHANNELS_FOLLOW if channels else COLUMNS_FOLLOW
    )

    return text


def metric_verdict(
    results: list[tuple[ColumnVerdict, int, float]], split: str,
    unit: str = ROW_UNIT, channels: bool = False, named: bool = False
) -> Verdict:
    """
    列ごとの判定から, 全体の判定を組み立てる関数

    Parameters
    ----------
    results: list[tuple[ColumnVerdict, int, float]]
        judge_column の結果の並び (列の順. 1 つ以上)
    split: str
        使った分割 (test か valid)
    unit: str = ROW_UNIT
        文で数える単位 (指標が ITEM_METRICS なら件)
    channels: bool = False
        列が数値の配列のチャンネルか (many_columns_text と同じ)
    named: bool = False
        列が 1 つでも列の名前を言うか (single_column_text と同じ)

    Returns
    ----------
    verdict: Verdict
        一番悪い列の判定. 文に出す列はその判定の列のうち上回る側の
        片側の確率が最も大きい列 (同じなら先の列)
    """
    # 一番悪い判定と, 文に出す列
    columns = [column for column, _, _ in results]
    levels = [column.level for column in columns]
    worst: VerdictLevel = next(
        level for level in ("bad", "unclear", "good") if level in levels
    )
    candidates = [result for result in results if result[0].level == worst]
    shown, count, _ = max(candidates, key=lambda result: result[2])
    rows = max(column.rows for column in columns)
    if columns[0].metric in ITEM_METRICS:
        unit = ITEM_UNIT

    # 文と偶然で起きる見込みの文 (列が複数なら列の名前を頭に付ける)
    if len(columns) == 1:
        text = single_column_text(shown, count, split, unit, named)
    else:
        text = many_columns_text(columns, rows, split, unit, channels)
    if shown.p_value is None:
        title = REPORTED_BAD_TITLE
        chance = REPORTED_CHANCE
    else:
        title = TITLES[worst]
        chance = chance_line(
            shown.p_value,
            shown.column if len(columns) > 1 or named else None
        )
    verdict = Verdict(
        level=worst, title=title, text=text, chance=chance, split=split,
        rows=rows, p_value=shown.p_value, columns=tuple(columns), unit=unit
    )

    return verdict


def accuracy_upper(entry: MetricRow) -> float:
    """
    accuracy で比べた行の, モデルが相手を上回る側の片側の確率を返す関数

    Parameters
    ----------
    entry: MetricRow
        accuracy で比べた行

    Returns
    ----------
    upper: float
        当たりの数を二項分布 B(rows, 相手の accuracy) で比べた上回る側の
        片側の確率 (metric の無い行の hardest と同じ決め方)
    """
    hits = min(entry.rows, max(0, round(entry.value * entry.rows)))
    upper, _ = binomial_tails(hits, entry.rows, entry.trivial_value)

    return upper


def accuracy_columns(verdict: Verdict, entries: list[MetricRow]) -> Verdict:
    """
    accuracy を選んだ問題の判定 (二項分布) に, 列ごとの結果を足す関数

    Parameters
    ----------
    verdict: Verdict
        metric の無い行の判定
    entries: list[MetricRow]
        accuracy で比べた行

    Returns
    ----------
    added: Verdict
        列ごとに, 全体の判定と同じ決め方で選んだ最も手強い相手 (上回る側
        の片側の確率が最も大きい相手. 同じなら先の行) との値を足した判定.
        列の判定と確率は全体の判定と同じ. 判定できなければそのまま
    """
    if verdict.level == "unknown":
        return verdict
    columns: list[ColumnVerdict] = []
    for group in by_column(entries).values():
        uppers = [accuracy_upper(entry) for entry in group]
        chosen = group[uppers.index(max(uppers))]
        skill = skill_of(chosen.metric, chosen.value, chosen.trivial_value)
        columns.append(ColumnVerdict(
            column=chosen.column, metric=chosen.metric,
            metric_name=chosen.metric_name, value=chosen.value,
            trivial_name=chosen.trivial_name,
            trivial_value=chosen.trivial_value, skill=skill,
            level=verdict.level,
            small=(verdict.level == "good" and skill is not None
                   and skill < SMALL_SKILL),
            p_value=verdict.p_value, rows=chosen.rows
        ))
    added = replace(verdict, columns=tuple(columns))

    return added


def reported_column(
    row: dict[str, Any], lost: Verdict, columns: tuple[ColumnVerdict, ...]
) -> ColumnVerdict:
    """
    metric の無い行の, 問題で答えた今のやり方に負けたことを表す列の結果
    を作る関数

    Parameters
    ----------
    row: dict[str, Any]
        問題で答えた今のやり方の行 (trivial_error か trivial_rate)
    lost: Verdict
        その行の判定 (赤)
    columns: tuple[ColumnVerdict, ...]
        選んだ指標で列ごとに判定した結果 (1 つ以上)

    Returns
    ----------
    column: ColumnVerdict
        今のやり方の指標 (回帰は error_name, 分類は accuracy) で比べた,
        判定が赤の列の結果 (別のデータとの比べなので p_value は None).
        列の名前は列が 1 つならその列, 複数なら
        「全ての列」(行は列をまとめて数えた値のため)
    """
    # 分類は accuracy, 回帰は答えた指標 (MAE か RMSE) の値
    rows = count_of(row, "rows") or 0
    if present(row, "trivial_rate"):
        metric = label = "accuracy"
        value = (count_of(row, "correct") or 0) / max(rows, 1)
        trivial_value = number_of(row, "trivial_rate") or 0.0
    else:
        raw = row.get("error_name")
        label = raw.strip() if isinstance(raw, str) and raw.strip() else "誤差"
        metric = label.lower() if label.lower() in ("mae", "rmse") else "error"
        value = number_of(row, "error") or 0.0
        trivial_value = number_of(row, "trivial_error") or 0.0
    raw_name = row.get("trivial_name")
    name = raw_name.strip() if isinstance(raw_name, str) else ""
    column = ColumnVerdict(
        column=columns[0].column if len(columns) == 1 else "全ての列",
        metric=metric, metric_name=label, value=value,
        trivial_name=name or "今のやり方", trivial_value=trivial_value,
        skill=skill_of(metric, value, trivial_value), level="bad",
        small=False, p_value=None, rows=rows
    )

    return column


def table_verdict(rows: list[dict[str, Any]], split: str) -> Verdict:
    """
    trivial_<分割> の表の行から結果の良し悪しを判定する関数 (判定だけを
    返す table_judgment)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の行 (1 行以上)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        table_judgment の判定
    """
    verdict, _, _ = table_judgment(rows, split)

    return verdict


def item_metric_of(rows: Any) -> Optional[str]:
    """
    判定の表の行から, 1 件ごとに数える指標 (ITEM_METRICS) を探す関数

    Parameters
    ----------
    rows: Any
        評価の行 (行でない値は飛ばす)

    Returns
    ----------
    metric: Optional[str]
        最初の ITEM_METRICS の指標 (無ければ None)
    """
    metric = next(
        (row["metric"] for row in rows if isinstance(row, dict)
         and isinstance(row.get("metric"), str)
         and row["metric"] in ITEM_METRICS),
        None
    ) if isinstance(rows, list) else None

    return metric


def table_judgment(
    rows: list[dict[str, Any]], split: str
) -> tuple[Verdict, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    trivial_<分割> の表の行から結果の良し悪しを判定し, 比べた行と色を
    決めた行も返す関数 (判定の文と見出しが言う相手を, 判定と同じ 1 か所で
    決めるため)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の行 (1 行以上)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    found: tuple[Verdict, list[dict[str, Any]], list[dict[str, Any]]]
        判定, 比べた行 (判定できた相手の行だけ. judged_rows), 色を決めた
        行. 判定は問題の設定で選んだ指標 (mae,
        rmse, loss) の行があれば, 列ごとの判定のうち一番悪いもの (metric の
        無い行の問題で答えた今のやり方に負けていれば, その赤の判定に,
        負けた列の結果を入れたもの). 比べた行は選んだ指標の行と問題で
        答えた今のやり方の行, 色を決めた行は一番悪い判定の列ごとの最も
        手強い相手の行 (負けた今のやり方の行). accuracy の行は metric の
        無い行の判定に列ごとの結果を足したもの. 他 (指標の行が無い, 差の
        平均のある行に MIN_METRIC_ROWS 未満の行がある, 検定できる列が無い)
        は metric の無い行の最も手強い相手との判定 (hardest_judgment. 数値
        の配列で行が少ないときは, チャンネルごとの結果も足す
        few_channels). 選んだ
        指標の行で判定したときの比べた行は, 判定できた列の形の合う行に
        限る. accuracy と metric の無い行で判定した 2 つでは, 比べた行は
        metric の無い行の判定できた行, 色を決めた行は最も手強い相手
        の行. 指標が ITEM_METRICS の行があれば, metric の無い行の文は
        件とその指標の言葉で言う. 他の文は行の unit の列の単位で数える.
        書く側が判定に使わない理由 (reason) を書いた行は, 比べた行にも
        色を決めた行にも入れず, 理由を文に足す (needless_note)
    """
    # 書く側が判定に使わないとした行は除いて, 理由だけを伝える
    left, kept = [], []
    for row in rows:
        away = isinstance(row, dict) and text_of(row, "reason") is not None
        (left if away else kept).append(row)
    if left:
        if not kept:
            return unknown(text_of(left[0], "reason") or BAD_SHAPE), [], []
        verdict, decided, chosen = kept_judgment(kept, split, True)
        if verdict.text:
            verdict = replace(verdict, text=with_note(
                verdict.text, needless_note(left)
            ))
        return verdict, decided, chosen
    found = kept_judgment(rows, split)

    return found


def needless_note(rows: list[dict[str, Any]]) -> str:
    """
    判定に使わない理由を書いた行から, 判定の文に足す文を作る関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        理由 (reason) のある評価の行

    Returns
    ----------
    note: str
        同じ理由の列 (チャンネル) をまとめた「<列> は、<理由>」の文
    """
    groups: dict[str, list[str]] = {}
    for row in rows:
        names = groups.setdefault(text_of(row, "reason") or "", [])
        name = text_of(row, "column")
        if name is not None and name not in names:
            names.append(name)
    note = "".join(
        f"{'、'.join(names)} は{reason}" if names else reason
        for reason, names in groups.items()
    )

    return note


def few_channels(
    judged: Verdict, plain: list[dict[str, Any]], entries: list[MetricRow],
    split: str
) -> Verdict:
    """
    件が少なく, 1 件ごとの誤差で判定した数値の配列の判定に, チャンネル
    ごとの結果を足す関数

    最も手強い 1 つのチャンネルだけでは, 他のチャンネルの良し悪しが分から
    ないため. 色と見出しは変えない

    Parameters
    ----------
    judged: Verdict
        metric の無い行の判定 (hardest_judgment)
    plain: list[dict[str, Any]]
        metric の無い行
    entries: list[MetricRow]
        選んだ指標で比べた行 (値を読む)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    added: Verdict
        columns に, チャンネルごとの最も手強い相手 (1 件ごとの誤差で選んだ
        相手) との判定と, その相手との選んだ指標の値を入れ, 文の終わりに
        CHANNELS_FOLLOW を足した判定. 判定できないか, チャンネルが 1 つなら
        そのまま
    """
    columns = []
    for column, group in by_column(entries).items():
        rows = [row for row in plain if text_of(row, "column") == column]
        if not rows:
            continue
        verdict, row = hardest_judgment(rows, split)
        name = text_of(row or rows[0], "trivial_name")
        entry = next((entry for entry in group
                      if entry.trivial_name == name), group[0])
        skill = skill_of(entry.metric, entry.value, entry.trivial_value)
        columns.append(ColumnVerdict(
            column=column, metric=entry.metric,
            metric_name=entry.metric_name, value=entry.value,
            trivial_name=entry.trivial_name,
            trivial_value=entry.trivial_value, skill=skill,
            level=verdict.level,
            small=(verdict.level == "good" and skill is not None
                   and skill < SMALL_SKILL),
            p_value=verdict.p_value, rows=entry.rows
        ))
    if judged.level == "unknown" or len(columns) < 2:
        return judged
    added = replace(judged, text=f"{judged.text}{CHANNELS_FOLLOW}",
                    columns=tuple(columns))

    return added


def kept_judgment(
    rows: list[dict[str, Any]], split: str, named: bool = False
) -> tuple[Verdict, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    判定に使う行から, 判定, 比べた行, 色を決めた行を求める関数
    (table_judgment から, 判定に使わない理由のある行を除いた部分)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の行 (1 行以上)
    split: str
        使った分割 (test か valid)
    named: bool = False
        判定する列が 1 つでも, 文で列の名前を言うか (判定に使わない列が
        ほかにあるとき)

    Returns
    ----------
    found: tuple[Verdict, list[dict[str, Any]], list[dict[str, Any]]]
        table_judgment と同じ
    """
    # metric の無い行の判定 (前の表と, 選んだ指標で判定できない場合)
    plain = [row for row in rows if not present(row, "metric")]
    item_metric = item_metric_of(rows)
    unit = next((row_unit(row) for row in rows
                 if isinstance(row, dict) and row_unit(row)), None)
    old, old_row = (hardest_judgment(plain, split, item_metric) if plain
                    else (unknown(BAD_SHAPE), None))
    old_found = (old, judged_rows(plain, split, item_metric),
                 [old_row] if old_row is not None else [])
    entries = metric_rows_of(rows)
    if not entries:
        return old_found
    if entries[0].metric == "accuracy":
        return (accuracy_columns(old, entries), *old_found[1:])
    channels = any(row.get("unit") == ITEM_ROWS for row in rows
                   if isinstance(row, dict))
    if any(
        entry.diff_mean is not None and entry.rows < MIN_METRIC_ROWS
        for entry in entries
    ):
        if channels:
            old = few_channels(old, plain, entries, split)
        return (old, *old_found[1:])

    # 列ごとの判定
    results = [
        result for result in map(judge_column, by_column(entries).values())
        if result is not None
    ]
    if not results:
        return old_found
    verdict = metric_verdict(results, split, unit or ROW_UNIT, channels,
                             named)
    reported = [
        row for row in plain
        if present(row, "trivial_error") or present(row, "trivial_rate")
    ]
    # 比べた行は判定できた列の形の合う行と, 判定できた今のやり方の行
    tested = {column.column for column, _, _ in results}
    metric = entries[0].metric
    decided = [
        row for row, entry in (
            (row, metric_row_of(row, metric)) for row in rows
            if present(row, "metric")
        )
        if entry is not None and entry.column in tested
    ] + judged_rows(reported, split)
    found = (verdict, decided, chosen_metric_rows(rows, verdict,
                                                  entries[0].metric))
    if verdict.level == "bad":
        return found

    # metric の無い行の, 問題で答えた今のやり方に負けていれば, その赤の
    # 判定 (選んだ指標と違う指標で答えた今のやり方は, 指標の行に無いため).
    # 負けたことは列の結果でも分かるようにする
    for row in reported:
        lost = verdict_from_row(row, split)
        if lost.level != "bad":
            continue
        column = reported_column(row, lost, verdict.columns)
        if len(verdict.columns) == 1:
            columns = (column,)
        else:
            columns = verdict.columns + (column,)
        found = (replace(lost, columns=columns), decided, [row])
        return found

    return found


def judged_rows(
    rows: list[dict[str, Any]], split: str,
    item_metric: Optional[str] = None
) -> list[dict[str, Any]]:
    """
    metric の無い行のうち, 判定できた行を選ぶ関数

    判定の文が並べる相手を, 実際に判定した相手に絞るため (全ての件で差が
    無い行や, 列の欠けた行の相手まで並べると, その相手とも判定したように
    読めるため)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        metric の無い行
    split: str
        使った分割 (test か valid)
    item_metric: Optional[str] = None
        回帰の行が 1 件ごとに数える指標で件ごとに比べた数ならその指標
        (verdict_from_row の item_metric)

    Returns
    ----------
    judged: list[dict[str, Any]]
        verdict_from_row で判定できた行 (表の順)
    """
    judged = [
        row for row in rows
        if verdict_from_row(row, split, item_metric).level != "unknown"
    ]

    return judged


def chosen_metric_rows(
    rows: list[dict[str, Any]], verdict: Verdict, metric: str
) -> list[dict[str, Any]]:
    """
    指標の行で決めた判定の, 色を決めた行を選ぶ関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の行
    verdict: Verdict
        metric_verdict の判定
    metric: str
        表で使う指標

    Returns
    ----------
    chosen: list[dict[str, Any]]
        判定と同じ色の列ごとに, その列の判定で比べた相手 (列, 相手の名前,
        相手の値が同じ) の行 (表の順)
    """
    keys = {
        (column.column, column.trivial_name, column.trivial_value)
        for column in verdict.columns if column.level == verdict.level
    }
    chosen = []
    for row in rows:
        entry = metric_row_of(row, metric) if present(row, "metric") else None
        if entry is not None and (
            entry.column, entry.trivial_name, entry.trivial_value
        ) in keys:
            chosen.append(row)

    return chosen


def diff_counts_of(
    row: dict[str, Any], rows: int
) -> tuple[bool, Optional[list[tuple[float, int]]]]:
    """
    損の差の表の行から, 差の値と行の数の組を取り出す関数

    評価のファイルを読むと並びは JSON の文字になる (verdict_files の
    to_cell) ので, 文字なら JSON として読む

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行
    rows: int
        行の数 (組の行の数の和と同じこと)

    Returns
    ----------
    result: tuple[bool, Optional[list[tuple[float, int]]]]
        形が合うかと, 組の並び (差の値は小数 DIFF_DIGITS 桁に丸める).
        列が無ければ (True, None), 形が違えば (False, None)
    """
    raw = row.get("diff_counts")
    if raw is None:
        return True, None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return False, None
    if not isinstance(raw, list):
        return False, None

    # [値, 行の数] の組だけ (値は有限の数, 行の数は 0 以上の整数)
    counts: list[tuple[float, int]] = []
    for pair in raw:
        if not isinstance(pair, list) or len(pair) != 2:
            return False, None
        value = finite_of({"value": pair[0]}, "value")
        count = count_of({"count": pair[1]}, "count")
        if value is None or count is None:
            return False, None
        counts.append((round(value, DIFF_DIGITS), count))
    if sum(count for _, count in counts) != rows:
        return False, None
    result = (True, counts)

    return result


def flip_terms(value: float, count: int) -> list[tuple[float, float]]:
    """
    同じ差の値の行の, 符号を入れ替えた和の分布を求める関数

    Parameters
    ----------
    value: float
        差の値
    count: int
        その値の行の数 (1 以上)

    Returns
    ----------
    terms: list[tuple[float, float]]
        和 value × (count − 2X) と確率の組 (X は二項分布 B(count, 0.5)).
        先頭の項 (真ん中) に比べて FLIP_CUTOFF を下回る項は除く
    """
    # 真ん中から外へ, 項が十分に小さくなるまで (行の数に比例させないため)
    middle = count // 2
    top = log_pmf(middle, count, 0.5)
    terms: list[tuple[float, float]] = []
    for start, step in ((middle, -1), (middle + 1, 1)):
        x = start
        while 0 <= x <= count:
            log_p = log_pmf(x, count, 0.5)
            if math.exp(log_p - top) < FLIP_CUTOFF:
                break
            terms.append((value * (count - 2 * x), math.exp(log_p)))
            x += step

    return terms


@lru_cache(maxsize=TAILS_KEPT)
def sign_flip_tails(
    counts: tuple[tuple[float, int], ...]
) -> Optional[tuple[float, float]]:
    """
    行ごとの差の和を, 差の符号を入れ替える並べ替え検定で比べる関数

    差の値の種類が多いと 1 秒ほどかかるので, 一度求めた確率は覚えておく (アプリ
    は画面を開くたびに同じ結果の判定を求める)

    Parameters
    ----------
    counts: tuple[tuple[float, int], ...]
        差の値と行の数の組

    Returns
    ----------
    tails: Optional[tuple[float, float]]
        実際の和以下の確率と実際の和以上の確率. 差のある行が
        MIN_METRIC_ROWS 以上で, 和の種類が MAX_SUMS を超えるか, たたみ込み
        全体で足す項が MAX_FLIP_TERMS を超えれば None
    """
    # 行が少なく差の値がばらばらなら, 行を半分ずつに分けて数える
    moved = [count for value, count in counts if value != 0.0]
    if (sum(moved) < MIN_METRIC_ROWS
            and math.prod(count + 1 for count in moved) > MAX_SUMS):
        return halved_tails(counts)

    # 値の順に, 値ごとの和の分布をたたみ込む (差が 0 の行は和を変えない)
    sums: dict[float, float] = {0.0: 1.0}
    work = 0
    for value, count in sorted(counts):
        if value == 0.0 or count == 0:
            continue
        terms = flip_terms(value, count)
        work += len(sums) * len(terms)
        if work > MAX_FLIP_TERMS:
            return None
        merged: dict[float, float] = {}
        for total, chance in sums.items():
            for step, weight in terms:
                key = round(total + step, DIFF_DIGITS)
                merged[key] = merged.get(key, 0.0) + chance * weight
        if len(merged) > MAX_SUMS:
            return None
        sums = merged

    # 実際の和の両側 (浮動小数の丸めで実際の和を落とさない幅を許す)
    observed = sum(value * count for value, count in counts)
    margin = 1e-9 * sum(abs(value) * count for value, count in counts)
    below = sum(
        chance for total, chance in sums.items() if total <= observed + margin
    )
    above = sum(
        chance for total, chance in sums.items() if total >= observed - margin
    )
    tails = (min(1.0, below), min(1.0, above))

    return tails


def halved_tails(
    counts: Sequence[tuple[float, int]]
) -> tuple[float, float]:
    """
    sign_flip_tails と同じ確率を, 行を半分ずつに分けて数える関数

    符号の入れ替え方は 29 行で 2 の 29 乗通りあるが, 半分ずつの和 (2 の 15 乗
    通りまで) を並べておき, 片方の和ごとに合わせて実際の和以下になる数を数え
    れば, 全ての入れ替え方を数えたのと同じになる

    Parameters
    ----------
    counts: Sequence[tuple[float, int]]
        差の値と行の数の組 (差が 0 でない行は MIN_METRIC_ROWS 未満)

    Returns
    ----------
    tails: tuple[float, float]
        実際の和以下の確率と実際の和以上の確率
    """
    # 半分ずつの行の, 符号を入れ替えた全ての和
    values = [value for value, count in counts if value != 0.0
              for _ in range(count)]
    halves: list[list[float]] = []
    for part in (values[::2], values[1::2]):
        sums = [0.0]
        for value in part:
            sums = [total + value for total in sums] + [
                total - value for total in sums
            ]
        halves.append(sorted(sums))
    first, second = halves

    # 実際の和の両側 (浮動小数の丸めで実際の和を落とさない幅を許す)
    observed = sum(values)
    margin = 1e-9 * sum(abs(value) for value in values)
    below = sum(bisect_right(second, observed + margin - total)
                for total in first)
    above = sum(len(second) - bisect_left(second, observed - margin - total)
                for total in first)
    ways = len(first) * len(second)
    tails = (below / ways, above / ways)

    return tails


def decision_amount(value: float) -> str:
    """
    損得の値を文に出す形にする関数

    Parameters
    ----------
    value: float
        損得の値

    Returns
    ----------
    text: str
        整数の値は桁区切り, 他は 1 以上なら小数 2 桁まで, 1 未満なら
        有効数字 4 桁
    """
    if value.is_integer():
        return f"{int(value):,}"
    if abs(value) >= 1:
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    text = f"{value:.4g}"

    return text


def row_unit(row: dict[str, Any]) -> Optional[str]:
    """
    評価の行の unit の列から, 文で数える単位を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行

    Returns
    ----------
    unit: Optional[str]
        ITEM_ROWS なら ITEM_UNIT, 他の文字ならそのまま. 無ければ None
    """
    unit = text_of(row, "unit")
    if unit == ITEM_ROWS:
        unit = ITEM_UNIT

    return unit


def text_of(row: dict[str, Any], column: str) -> Optional[str]:
    """
    評価の行から空でない文字を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    text: Optional[str]
        前後の空白を除いた文字. 文字でないか空なら None
    """
    raw = row.get(column)
    text = raw.strip() if isinstance(raw, str) and raw.strip() else None

    return text


def decision_tails(
    row: dict[str, Any], rows: int, better: str
) -> tuple[Optional[tuple[float, float, bool]], Optional[str]]:
    """
    損の差の表の 1 行から, 良い向きと悪い向きの片側の確率を求める関数

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行
    rows: int
        行の数 (1 以上)
    better: str
        損得の向き (lower か higher)

    Returns
    ----------
    result: tuple[Optional[tuple[float, float, bool]], Optional[str]]
        (良い向きの片側の確率, 悪い向きの片側の確率, 実際の差が良い向きか
        (差が 0 も含む)) と, 判定できない理由. 値ごとの数があれば並べ替え
        検定. 数が無いか和の種類が多すぎれば差の平均の正規分布の近似で, 数が
        無く MIN_METRIC_ROWS 行未満なら判定できない
    """
    good, counts = diff_counts_of(row, rows)
    diff_mean = finite_of(row, "diff_mean")
    diff_sd = number_of(row, "diff_sd")
    if (
        not good
        or (present(row, "diff_mean") and diff_mean is None)
        or (present(row, "diff_sd") and diff_sd is None)
    ):
        return None, BAD_SHAPE
    sign = 1.0 if better == "lower" else -1.0

    # 値ごとの数があれば, 並べ替え検定 (損は実際の和以下が良い向き)
    if counts is not None:
        tails = sign_flip_tails(tuple(counts))
        if tails is not None:
            observed = sum(value * count for value, count in counts)
            below, above = tails if better == "lower" else tails[::-1]
            return (below, above, sign * observed <= 0), None

    # 無いか和の種類が多すぎれば, 行が多いときだけ正規分布の近似
    if rows < MIN_METRIC_ROWS:
        return None, NO_DIFF_COUNTS
    if diff_mean is None or diff_sd is None:
        return None, BAD_SHAPE
    upper, lower = normal_tails(sign * diff_mean, diff_sd, rows)
    result = (upper, lower, sign * diff_mean <= 0), None

    return result


def rival_name(row: dict[str, Any]) -> str:
    """
    損の差の表の行の, 相手の名前を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行

    Returns
    ----------
    name: str
        相手の名前 (無ければ「比べる相手」)
    """
    name = text_of(row, "trivial_name") or "比べる相手"

    return name


def is_same_row(row: dict[str, Any]) -> bool:
    """
    損の差の表の 1 行が, どの行でもモデルと損得の同じ相手かを返す関数

    モデルの答えが「いつも行動する」と同じ行動になったときなど

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行 (判定できたもの)

    Returns
    ----------
    same: bool
        差が全て 0 か (差の値ごとの数が無ければ, 平均と標準偏差がどちらも
        0 か)
    """
    good, counts = diff_counts_of(row, count_of(row, "rows") or 0)
    if counts is not None:
        same = all(value == 0.0 for value, count in counts if count)
        return same
    same = (good and finite_of(row, "diff_mean") == 0.0
            and number_of(row, "diff_sd") == 0.0)

    return same


def rivals_by_count(
    rows: list[dict[str, Any]]
) -> list[tuple[int, str]]:
    """
    損の差の表の行の相手を, 比べた行の数ごとにまとめる関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        損の差の表の行 (判定できたもの)

    Returns
    ----------
    groups: list[tuple[int, str]]
        行の数と, 「と、」でつないだ相手の名前の組 (行の数の多い順)
    """
    names: dict[int, list[str]] = {}
    for row in rows:
        names.setdefault(count_of(row, "rows") or 0, []).append(
            rival_name(row)
        )
    groups = [(count, particle_ready("と、".join(names[count])))
              for count in sorted(names, reverse=True)]

    return groups


def beaten_text(
    beaten: list[dict[str, Any]], rows: int, total: int, unit: str,
    words: tuple[str, str]
) -> str:
    """
    上回った相手を並べる文の前半を作る関数

    Parameters
    ----------
    beaten: list[dict[str, Any]]
        上回った相手の行 (1 つ以上)
    rows: int
        文の始めに書いた, モデルの損得を数えた行の数
    total: int
        表の中で最も多く数えた行の数
    unit: str
        数え方
    words: tuple[str, str]
        損か得の言葉と, 良い向きの言葉

    Returns
    ----------
    text: str
        BEATEN_LINE. 相手と比べた行の数が rows と違えば, 数ごとに BEATEN_PART
        で書く
    """
    noun, side = words
    groups = rivals_by_count(beaten)
    if [count for count, _ in groups] == [rows]:
        return BEATEN_LINE.format(beaten=groups[0][1], topic="は", noun=noun,
                                  side=side)
    parts = [BEATEN_PART.format(
        count=f"{'' if count >= total else '比べられた '}{count:,} {unit}",
        names=names
    ) for count, names in groups]
    text = BEATEN_LINE.format(beaten="より、".join(parts), topic="", noun=noun,
                              side=side)

    return text


def decision_line(
    row: dict[str, Any], level: VerdictLevel, split: str, total: int,
    same: list[dict[str, Any]], beaten: list[dict[str, Any]]
) -> str:
    """
    損の差の表の 1 行の判定の文を作る関数

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行 (判定できたもの. 任意で trivial_name, unit, where)
    level: VerdictLevel
        判定
    split: str
        使った分割
    total: int
        表の中で最も多く数えた行の数. この行の数が少なければ, 一部の行で
        数えたことを書く
    same: list[dict[str, Any]]
        どの行でもモデルと損得が同じ相手の行 (この行の相手がそうなら, 相手の
        値の文は書かない)
    beaten: list[dict[str, Any]]
        残りの相手を全て上回ったのに黄になるときに並べる, 上回った相手の行
        (あれば, 相手の値の文は書かない)

    Returns
    ----------
    text: str
        「問題の設定で決めた損得で数えると、<数えた所> <N> <数え方>の損は
        <値> でした。」に相手の値の文を続けた文. 緑と赤は相手の値の文の
        後に, 主語を「モデルの答えどおりに行動した方」と書いた比べた
        結果の文を足し, どちらの損が小さいかを一通りに読めるようにする.
        損得が同じ相手があれば, 相手の値の文の前に SAME_LINE を入れる (上回った
        相手は BEATEN_LINE でその前に並べる)
    """
    # 数えた所, 数え方, 相手の名前 (無ければ分割の名前, 行, 比べる相手)
    where = text_of(row, "where") or f"{SPLIT_LABELS.get(split, split)}の"
    unit = text_of(row, "unit") or ROW_UNIT
    rival = particle_ready(rival_name(row))
    noun, good_side, bad_side = DECISION_WORDS[row["better"]]
    rows = count_of(row, "rows") or 0
    count = f"{rows:,} {unit}"
    counted = count if rows >= total else (
        f"{total:,} {unit}のうち、{rival}と比べられた {count}"
    )
    value = decision_amount(finite_of(row, "value") or 0.0)
    text = (f"問題の設定で決めた損得で数えると、{where} {counted}の{noun}は "
            f"{value} でした。")
    if beaten:
        text += beaten_text(beaten, rows, total, unit, (noun, good_side))
    for number, names in rivals_by_count(same):
        line = SAME_LINE if number >= total else SAME_PART_LINE
        text += line.format(names=names, unit=unit, noun=noun,
                            count=f"{number:,} {unit}")
    if beaten or is_same_row(row):
        return text

    # 相手の値の文 (黄は差があるとは言えないこと)
    shown = decision_amount(finite_of(row, "trivial_value") or 0.0)
    if level == "unclear":
        text += f"{rival}の{noun}は {shown} で、差があるとは言えません。"
    else:
        side = good_side if level == "good" else bad_side
        text += (f"同じ {count}で、{rival}の{noun}は {shown} でした。"
                 f"モデルの答えどおりに行動した方が、{noun}が{side}"
                 "なります。")

    return text


def undecided_text(row: dict[str, Any], reason: str) -> str:
    """
    判定できない相手と, その理由の文を作る関数

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の, 判定できない行
    reason: str
        判定できない理由 (judge_decision_row)

    Returns
    ----------
    text: str
        UNDECIDED_FEW か UNDECIDED_LINE. モデルと相手の損得が分かれば,
        UNDECIDED_VALUES を続ける
    """
    unit = text_of(row, "unit") or ROW_UNIT
    rival = particle_ready(rival_name(row))
    rows, better = count_of(row, "rows"), row.get("better")
    count = f"{rows or 0:,} {unit}"
    line = UNDECIDED_FEW if reason == NO_DIFF_COUNTS else UNDECIDED_LINE
    text = line.format(rival=rival, count=count, unit=unit, reason=reason)
    value, trivial = (finite_of(row, column)
                      for column in ("value", "trivial_value"))
    if (rows and value is not None and trivial is not None
            and isinstance(better, str) and better in DECISION_WORDS):
        text += UNDECIDED_VALUES.format(
            count=count, noun=DECISION_WORDS[better][0], rival=rival,
            value=decision_amount(value), trivial=decision_amount(trivial)
        )

    return text


def judge_decision_row(
    row: dict[str, Any], split: str
) -> tuple[Verdict, float]:
    """
    損の差の表の 1 行 (1 つの相手) から判定する関数

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行 (rows, value, trivial_value, better と, diff_counts
        か diff_mean と diff_sd. 任意で trivial_name, unit, where, reason)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    result: tuple[Verdict, float]
        判定 (measure は decision) と, 相手の手強さ (大きいほど手強い.
        rival_strength. 判定できなければ 0). 書く側が判定できない理由
        (reason) を書いた行は, 他の列によらずその理由で判定できない
    """
    # 書く側が表の前提を満たさないと分かったときの理由 (次にすることがあれば
    # それも)
    reason = text_of(row, "reason")
    if reason is not None:
        reason += text_of(row, "next") or ""
        return replace(unknown(reason), measure="decision"), 0.0

    # 行の数, 損得の合計, 向きの形
    rows = count_of(row, "rows")
    value = finite_of(row, "value")
    trivial_value = finite_of(row, "trivial_value")
    better = row.get("better")
    if (
        rows is None or value is None or trivial_value is None
        or not isinstance(better, str) or better not in DECISION_WORDS
    ):
        return replace(unknown(BAD_SHAPE), measure="decision"), 0.0
    if rows == 0:
        return replace(unknown(NO_ROWS), measure="decision"), 0.0
    if rows > MAX_ROWS:
        return replace(unknown(TOO_LARGE), measure="decision"), 0.0

    # 良い向きと悪い向きの片側の確率
    found, reason = decision_tails(row, rows, better)
    if found is None:
        return replace(
            unknown(reason or BAD_SHAPE), measure="decision"
        ), 0.0
    good_tail, bad_tail, good_side = found
    level = level_of(good_tail, bad_tail)
    p_value = good_tail if good_side else bad_tail

    # 文と判定 (差の無い相手には, 差が偶然で起きる見込みを言わない)
    alone = is_same_row(row)
    verdict = Verdict(
        level=level, title=TITLES[level],
        text=decision_line(row, level, split, rows, [row] if alone else [],
                           []),
        chance=None if alone else chance_line(p_value), split=split,
        rows=rows, p_value=p_value, measure="decision"
    )
    result = (verdict, rival_strength(row, level, good_tail, bad_tail))

    return result


def far_log(row: dict[str, Any]) -> float:
    """
    損の差が偶然で起きる片側の確率の対数を, 0 に近い確率でも桁を落とさずに
    求める関数

    差の値ごとの数があれば, 符号を入れ替えた和の分布の端を鞍点の近似で,
    無ければ, 差の平均を正規分布の端の近似で求める

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行 (判定できて, 差が 0 でないもの)

    Returns
    ----------
    chance: float
        実際の差の向きの片側の確率の自然対数 (差がどの行も同じで, 値ごとの
        数が無ければ, 負の無限大)
    """
    rows = count_of(row, "rows") or 0
    _, counts = diff_counts_of(row, rows)
    if counts is None:
        mean, spread = (abs(finite_of(row, column) or 0.0)
                        for column in ("diff_mean", "diff_sd"))
        if spread == 0.0:
            return -math.inf
        z = mean * math.sqrt(rows) / spread
        return -z * z / 2 - math.log(z * math.sqrt(2 * math.pi))

    # 差の向きが 1 通りなら, 全ての符号がそろう 1 通りだけ
    moved = [(value, count) for value, count in counts if value and count]
    if len({value > 0 for value, _ in moved}) == 1:
        return -sum(count for _, count in moved) * math.log(2)

    # 傾けた分布の平均が実際の和になる傾き (鞍点) を, はさみうちで探す
    top = max(abs(value) for value, _ in moved)
    sizes = [(abs(value) / top, count) for value, count in moved]
    observed = abs(sum(value * count for value, count in moved)) / top
    low, high = 0.0, 1.0
    while tilted_sum(sizes, high) < observed and high < 1e6:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        if tilted_sum(sizes, middle) < observed:
            low = middle
        else:
            high = middle

    # 鞍点での確率の対数 (log cosh は大きい値で溢れない形)
    growth = sum(
        count * (high * size + math.log1p(math.exp(-2 * high * size))
                 - math.log(2))
        for size, count in sizes
    )
    curve = sum(count * size ** 2 * (1 - math.tanh(high * size) ** 2)
                for size, count in sizes)
    chance = growth - high * observed
    if curve > 0:
        chance -= math.log(high * math.sqrt(2 * math.pi * curve))

    return chance


def tilted_sum(sizes: list[tuple[float, int]], tilt: float) -> float:
    """
    符号を入れ替えた和の分布を傾けたときの, 和の平均を返す関数

    Parameters
    ----------
    sizes: list[tuple[float, int]]
        差の大きさと行の数の組
    tilt: float
        傾き (0 なら平均は 0, 大きいほど全ての符号がそろった和に近づく)

    Returns
    ----------
    mean: float
        和の平均
    """
    mean = sum(count * size * math.tanh(tilt * size) for size, count in sizes)

    return mean


def rival_strength(
    row: dict[str, Any], level: VerdictLevel, good_tail: float,
    bad_tail: float
) -> float:
    """
    損の差の表の相手の手強さを返す関数

    良い向きの片側の確率だけでは, 損得が全く同じ相手や 1 行だけ違う相手でも
    1 になり, モデルがはっきり負けた相手より手強いことになる. 判定の色を先に
    見て, 同じ色の中を確率で並べる. はっきり勝つか負けた相手の確率は 0 に
    近く, そのままでは差が付かないので, 対数で並べる

    Parameters
    ----------
    row: dict[str, Any]
        損の差の表の 1 行 (判定できたもの)
    level: VerdictLevel
        その相手との判定 (good, unclear, bad)
    good_tail: float
        良い向きの片側の確率
    bad_tail: float
        悪い向きの片側の確率

    Returns
    ----------
    strength: float
        手強さ. 上回った相手は 0 から 1, 損得が同じ相手は 1, 差があるとは
        言えない相手は 1 から 2, 下回った相手は 2 から 3
    """
    if level == "unclear":
        strength = 1.0 if is_same_row(row) else 1.0 + good_tail
        return strength

    # 確率の対数 (0 以下) を, 確率が小さいほど 0 に近い 0 から 1 の値にする
    tail = good_tail if level == "good" else bad_tail
    chance = math.log(tail) if tail > RELIABLE_TAIL else far_log(row)
    size = 1.0 / (1.0 - min(chance, 0.0))
    strength = size if level == "good" else 3.0 - size

    return strength


def decision_verdict(rows: list[dict[str, Any]], split: str) -> Verdict:
    """
    損の差の表 (decision_<分割>) の行から, 最も手強い相手との判定を選ぶ
    関数 (判定だけを返す decision_judgment)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        損の差の表の行
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        decision_judgment の判定
    """
    verdict, _ = decision_judgment(rows, split)

    return verdict


def decision_judgment(
    rows: list[dict[str, Any]], split: str
) -> tuple[Verdict, list[dict[str, Any]]]:
    """
    損の差の表 (decision_<分割>) の行から, 最も手強い相手との判定と, 色を
    決めた行を選ぶ関数

    推論の段階が段をつないで数え直した表も, 同じ形の行でこの関数を呼ぶ

    Parameters
    ----------
    rows: list[dict[str, Any]]
        損の差の表の行 (1 行が 1 つの相手. 1 行以上)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    found: tuple[Verdict, list[dict[str, Any]]]
        最も手強い相手 (rival_strength. 同じなら先の行) との判定 (measure は
        decision) と, その行の 1 つの並び. 判定できた相手が 2 つ以上なら,
        文に HARDEST_NOTE を添える. どの行でもモデルと損得が同じ相手があれば,
        その名前と, 残りの相手との比べ (最も手強い相手の値か, 全て上回った
        こと) を文に書く. 判定できない相手があれば, その相手と理由を文に書き,
        残りの相手を全て上回っていても黄にする (そのときの並びは, 判定でき
        ない行). 全ての行が判定できなければ最初の行の判定と空の並び. 行が
        無ければ形の違いと空の並び
    """
    if not rows:
        return replace(unknown(BAD_SHAPE), measure="decision"), []
    judged_rows = [
        (row, *judge_decision_row(row, split)) for row in rows
    ]
    usable = [item for item in judged_rows if item[1].level != "unknown"]
    if not usable:
        return judged_rows[0][1], []
    row, chosen, _ = max(usable, key=lambda item: item[2])
    undecided = [(item[0], item[1].reason or BAD_SHAPE)
                 for item in judged_rows if item[1].level == "unknown"]
    decided_by = [row]

    # 損得が同じ相手か判定できない相手があれば, 残りの相手を全て上回っても
    # 黄にして, 上回った相手の名前を並べる
    same = [item[0] for item in usable if is_same_row(item[0])]
    rest = [item[0] for item in usable if not is_same_row(item[0])]
    beaten = []
    if is_same_row(row) or (undecided and chosen.level == "good"):
        beaten = rest
    if undecided and chosen.level == "good":
        chosen = replace(chosen, level="unclear", title=TITLES["unclear"],
                         chance=None, p_value=None)
        decided_by = [item for item, _ in undecided]

    # 文 (比べた行の数が相手ごとに違えば, 数も書く)
    total = max(count_of(item, "rows") or 0 for item in rows)
    text = decision_line(row, chosen.level, split, total, same, beaten)
    if len(rest) > 1 and not beaten:
        text += REST_NOTE if same else HARDEST_NOTE
    text += "".join(undecided_text(*item) for item in undecided)
    found = (replace(chosen, text=text), decided_by)

    return found
