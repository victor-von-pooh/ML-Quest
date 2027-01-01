# 役割「式で組み立てる」の答えの, 1 行ずつの読み取り. 式で使うもの (範囲, 決
# まっている値, 求める値, 文, モデル, 途中の量, 繰り返し), 小さくするものと
# 守る条件, 確認に使う値を, ML-Found の compose に渡す形にする. 画面が書いた行を
# その場で確かめるので, PyTorch を読まない
from collections import Counter
import copy
import dataclasses
import itertools
import keyword
import re
import unicodedata
from dataclasses import dataclass, field
from typing import (
    Any, Collection, Container, Iterable, Mapping, NamedTuple, Optional
)

from ml_quest.compose_hints import (
    IMAGE_EXAMPLE, LATENT_EXAMPLE, READY_EXAMPLE, SOUND_EXAMPLE, bracket_hint,
    lost_words, written_words
)
from ml_quest.compose_numbers import (
    NAME, UNIT, is_formula, measured_fix, never_negative, number_of,
    split_unit, tidy, ungrouped
)
from ml_quest.compose_ranges import (
    crossed_text, flat_numbers, is_fitting, misfit_text
)
from ml_quest.compose_rows import ROW_EXAMPLE, is_row_line, rows_of
from ml_quest.formula_book import PROGRESS, STEP
from ml_quest.formula_syntax import (
    CONSTANTS, FUNCTIONS, FormulaError, clean_text, split_weight
)

# 答えの欄の名前 (問いの識別子の終わり)
FIELDS = ("names", "terms", "measures", "uses")

# 正の整数を並べた形 (3 x 64 x 64) の書き方
SHAPE = r"\d+(?:\s*[x×*]\s*\d+)*"

# ML-ModelControl の定義の入力と出力に使える名前
PORT_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
EXPORT_NAMES = ("self", "torch", "nn", "ops", "result", "_pick")

# 受け取るものと出すものの, 名前と大きさの間に書ける言葉と, 括弧に入れた大きさ
# (括弧の前の名前は無くてもよい)
SIZED = re.compile(
    rf"(\S.*?)\s*(?:は|[:=])\s*({SHAPE})|(\S.*?)?\s*\(\s*({SHAPE})\s*\)"
)

# 受け取るものと出すものの前に書ける種類の言葉から, ML-ModelControl の
# default_spec の種類
PORT_KINDS = {
    "数の並び": "vector", "座標": "coordinate", "画像": "image",
    "波形": "wave", "時系列": "series", "格子": "grid",
    "点の集まり": "points", "点群": "points"
}

# モデルに付けられない名前 (ML-Found がモデルと求める値を入れる PyTorch の
# 入れ物が, 自分で使っている名前)
TAKEN_NAMES = frozenset((
    "T_destination", "add_module", "append", "apply", "bfloat16", "buffers",
    "call_super_init", "children", "clear", "compile", "copy", "cpu",
    "cuda", "double", "dump_patches", "eval", "extend", "extra_repr",
    "float", "forward", "fromkeys", "get", "get_buffer", "get_extra_state",
    "get_parameter", "get_submodule", "half", "ipu", "items", "keys",
    "load_state_dict", "modules", "mtia", "named_buffers", "named_children",
    "named_modules", "named_parameters", "parameters", "pop", "popitem",
    "register_backward_hook", "register_buffer", "register_forward_hook",
    "register_forward_pre_hook", "register_full_backward_hook",
    "register_full_backward_pre_hook", "register_load_state_dict_post_hook",
    "register_load_state_dict_pre_hook", "register_module",
    "register_parameter", "register_state_dict_post_hook",
    "register_state_dict_pre_hook", "requires_grad_", "set_extra_state",
    "set_submodule", "setdefault", "share_memory", "state_dict", "to",
    "to_empty", "train", "training", "type", "update", "values", "xpu",
    "zero_grad"
))

# 格子の端が反対の端につながるモデルの決まり
PERIODIC = "端がつながる"

# モデルの細かい決まりの書き方 (出すものの名前と見分ける)
OPTION = re.compile(
    rf"(?:(?:幅|深さ)\s*\d+|複素数|固定|端がつながる|\d+\s*マス先まで"
    rf"|重み\s+\S+|{NAME}\s*を.*追う)$"
)

# 層の数と幅の, ほかの言い方
OTHER_OPTIONS = {
    "深さ": r"(?:隠れ)?層(?:の数)?|段(?:数)?|depth|(?:num_)?layers?",
    "幅": r"width|hidden(?:_dim)?|units?|(?:隠れ)?ユニット(?:数)?|チャンネル(?:数)?"
}

# 「端がつながる」の, ほかの言い方. 大きさのある項目 (周期 8, 周期の場 と同じ) は,
# 出すものとして読む
PERIODIC_WORDS = re.compile(
    r"(?!.*(?:ない|なし|と同じ))(?:周期|トーラス|巡回|torus|periodic|circular"
    r"|(?:両?端|格子)[^\d,]*(?:つな|繋|継))[^\d,]*", re.IGNORECASE
)

# 近くのマスだけを見るモデルの決まり「1 マス先まで」の, ほかの言い方. 数の無い
# ものと, 囲むマスの数で書いたもの (8 近傍) は 1 マスとみなす. 畳み込みの幅で書い
# たものは, 中央から端までの数に直す
NEAR_WORDS = re.compile(
    r"(?:半径|radius|near)\s*[=:は]?\s*(?P<near>\d+)(?:\s*マス)?"
    r"|(?P<far>\d+)\s*(?:マス|セル|格子点?|点|cells?)\s*(?:先|隣|だけ|まで)+"
    r"(?:を?見る)?"
    r"|(?:カーネル|フィルタ|kernel)(?:の?(?:幅|サイズ)|[ _]?size)?\s*[=:は]?\s*"
    r"(?P<wide>\d+)"
    r"|(?:4|6|8|26)\s*近傍|(?:(?:隣|近く|近傍|周り|周囲)(?:の?(?:マス|セル|点))?"
    r"|局所(?:的)?)(?:だけ|まで|のみ)*(?:を?見る)?|local", re.IGNORECASE
)

# モデルの行の初めに書かれやすい, 「モデル」と同じ意味の語
MODEL_WORDS = r"(?:ニューラル)?ネットワーク|ネット|[Mm]odel|[Nn]etwork|[Nn]et|NN"

# 文の行に付けた名前の後ろに付けて, 式で使えるようにする名前 (モデルが見る位
# 置の印と, 正解のトークンの番号. ML-Found の compose の sequences と同じ)
TEXT_ENDINGS = ("_mask", "_labels")

# 会話の行の列の名前の後ろに付ける, 正解にする所の印の列の名前 (ML-Found の
# sequences の scored に書く. 列そのものは学習のコードが作る)
SCORED = "_scored"

# LoRA の rank を書かないときの値
LORA_RANK = 8

# 2 つ以上の列をつないで問いにするときに, 列の名前をつないだ後に付ける, つないだ
# 文の列の名前の終わり (列そのものは学習のコードが作る)
JOINED = "_joined"

# 文, 会話, 学習済みのモデル, 調整の前のモデルの行の書き方と, そのどれかを書こうと
# している行. 文の行は, 問いの列をいくつでも並べられるので, 「文」の後を分けて読
# む
TEXT_LINE = re.compile(r"文\s+(\S.*)$")
TEXT_BREAK, TEXT_FOLLOWED = re.compile(r"\s*[,、，]\s*"), "に続けて"
TALK_LINE = re.compile(
    rf"会話\s+(?:({NAME}?)\s*に続けて\s*({NAME})|({NAME}))$"
)
READY_LINE = re.compile(r"学習済みのモデル\s*[,:]?\s*(.*)$")
UNTUNED_LINE = re.compile(rf"({NAME}?)\s*の\s*調整の?前(?:のモデル)?$")
LANGUAGE_LINE = re.compile(
    r"(?:文(?:章)?|会話)(?:\s+[^\W\d]|$)|学習済みのモデル|(?:.*の\s*)?調整の?前(?:のモデル)?$"
)

# 学習済みのモデルを名前だけで書いた行 (Hugging Face の「持ち主/名前」の形)
READY_NAME = re.compile(r"[\w.-]+/[\w.-]+(?:\s*,.*)?$")

# 学習済みのモデルの名前の後に書ける, 学習の決まりと出すもの
READY_LAYER = r"(?:層|layer)\s*\d+|\d+\s*層目"
READY_OPTION = rf"LoRA\s*\d*|固定|全体|encoder|decoder|{READY_LAYER}"

# 数だけを並べた行. 「=」でつないでも, 決まっている値として読む. 例: [[1, 2],
# [3, 4]]. np.array([1, 2], dtype=float) の形の行には, 直した例を出す
LISTED = re.compile(
    r"\[[-+\d.eE,\s\[\]]*\]|[\w.]*(?:array|[Tt]ensor)"
    r"\(\[[-+\d.eE,\s\[\]]*\](?:\s*,\s*\w+\s*=\s*[\w.]+)*\)"
)

# 上付きの数字から, 式の書き方
RAISED = str.maketrans({
    "⁰": "^0", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4", "⁵": "^5",
    "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9"
})

# 日本語の入力で打たれる引用符 (einsum の 1 つ目を囲む) から, 式の引用符
QUOTES = str.maketrans(dict.fromkeys("‘’“”", "'"))

# 範囲の行の書き方の例 (直す所を伝える文に添える)
PLACE_EXAMPLE = "x: 0..1"

# 範囲の端に書いたとき, 名前でなく「範囲に限りが無い」と読む語
ENDLESS = re.compile(r"inf(?:inity)?|無限大?", re.IGNORECASE)

# 「高いほど」「安くしたい」のような向きの語の終わり. 括弧の中では, 「高いと困る」
# 「大きい」のように短く書いた語も読む. 「大きい 3 つ」「高い所」は値の説明
WITH = r"と(?=[良悪困嫌嬉損危駄好よわうだま])"
NAMED_END = (rf"(?:い(?:ほど|(?:方|ほう)が|{WITH})|"
             rf"く(?:する|したい|したくな|なる(?:ほど|{WITH})))")
NOTED_END = (rf"(?:い(?:ほど|方|ほう|{WITH}|(?:値|もの|の)[がは])|ければ|"
             rf"く(?:する|したい|したくな|なる(?:ほど|{WITH})|$))")
SIZE_END = (rf"(?:い(?:ほど|(?:方|ほう)が|{WITH}|(?:値|もの|の)[がは]|$)|ければ|"
            rf"く(?:する|したい|したくな|なる(?:ほど|{WITH})|$))")

# 値の向きを表す語. 括弧の中 (ends) は初めの語で見て, 名前 (named) は途中に
# あっても見る. 「最大の誤差」のように値の説明にも付く語 (alone) は, 語だけが
# 書いてあって, 式がその関数を使わないときだけ向きと読む. 大文字と小文字は区別
# しない. 小さくする式の欄と, 確認に使う値の欄の両方で使う
WAYS = {
    "higher": {
        "ends": rf"大き{SIZE_END}|(?:高|多|長|広|重|遠){NOTED_END}|"
                r"最大(?:化|限|に)|maximi[sz]|↑|"
                r"(?:higher|larger|bigger|greater)$",
        "named": rf"大きく$|(?:大き|高|多|長|広|重|遠){NAMED_END}|"
                 r"最大(?:化|限|に(?:する|したい))|maximi[sz]e|\s↑$|"
                 r"\b(?:higher|larger|bigger|greater|longer|more)\b.*"
                 r"\b(?:better|worse|good|bad)\b",
        "alone": r"最大|大きい(?:方|ほう)|max(?:imum)?", "function": "max"
    },
    "lower": {
        "ends": rf"小さ{SIZE_END}|(?:低|少な|短|安|早|軽|狭){NOTED_END}|"
                r"最小(?:化|限|に)|minimi[sz]|↓|(?:lower|smaller|less)$",
        "named": rf"小さく$|(?:小さ|低|少な|短|安|早|軽|狭){NAMED_END}|"
                 r"最小(?:化|限|に(?:する|したい))|minimi[sz]e|\s↓$|"
                 r"\b(?:lower|smaller|less|fewer|shorter|cheaper)\b.*"
                 r"\b(?:better|worse|good|bad)\b",
        "alone": r"最小|小さい(?:方|ほう)|min(?:imum)?", "function": "min"
    }
}

# 「大きいほど」の後にあれば, その向きを良い向きと読む語, 逆にする語, 「大きいほ
# ど」の形でなくても逆にする語 (大きくしたくない) と, 良い向きを決められない語
# (良いとは限らない)
GOOD = re.compile(
    r"良|よ[いくけろり]|いい|優|望|好|嬉|うれ|得|有利|助か|ありがた|理想|安全|"
    r"プラス|[◎○〇]|\b(?:better|good)\b", re.IGNORECASE
)
BAD = re.compile(
    r"(?:悪|わる)(?:い|化|く(?!は?な[いく]))|困|嫌|避け|不利|損(?!失|益)|"
    r"まず[いく]|だめ|ダメ|駄目|危険|危な[いく]|問題(?=$|[だでが])|[×✕]|"
    r"(?:良|よ|好まし|望まし|嬉し|うれし)くは?(?:な[いく]|ありませ)|"
    r"\b(?:worse|bad)\b", re.IGNORECASE
)
REFUSED = re.compile(r"したくな[いく]|避け|\b(?:worse|bad)\b", re.IGNORECASE)
DOUBT = re.compile(
    r"(?<!少)な(?:い|く|かった|けれ)|ませ|限ら|\bnot\b|n't", re.IGNORECASE
)

# 向きの語から, 良いか悪いかを書いた所の前まで (大きいほど, 高くなると)
UP_TO = re.compile(
    rf".*(?:ほど|(?:方|ほう|値|もの|の)[がは]|[いる]{WITH}|れば|\bis\b)\s*"
)

# ちょうど良い所がある値の書き方 (多いほど良いが多すぎると悪い, 高すぎても低すぎ
# ても悪い). 大きい方と小さい方のどちらか一方が良いのではない
MIDDLE = re.compile(
    r"(?:すぎ|過ぎ)(?:ると|ても|るほど|るの[はが]|たら|れば|な[いく]|ず)|"
    r"ちょうど(?:良|よ|いい)|ほどほど|適度"
)

# 良い向きを決められないことを表す値
UNSURE = "unsure"

# 決まった値に近いほど, か, 離れるほど良いと書いた語 (0 に近いほど, 1 に近い方
# が, 0 から遠いほど)
NEAR = re.compile(
    r"(ゼロ|-?\d+(?:\.\d+)?)\s*(?:に近い|から(?:遠い|離れる|離れた))"
    r"(?:ほど|方|ほう)"
)

# 確認に使う値の名前の括弧に書いた注釈のうち, 向きか既知の値か学習の決まりの書き
# 間違いかもしれないもの. 数のある注釈も, 既知の値のつもりかもしれない
NOTED = re.compile(r"\d|最|既知|厳密|正しい|正解|理論|学習|選|良|いい|best",
                   re.IGNORECASE)

# 確認に使う値の名前の括弧に書く, 学習の決まりの 2 つの項目. 学習の後だけに測るか
# と, 最良の時点を選ぶか
FINAL_MARK = re.compile(r"^学習の後")
BEST_MARK = re.compile(r"選ぶ$")

# 単位の「/」の代わりに, 名前に残す記号 (U+2215)
UNIT_SLASH = "\N{DIVISION SLASH}"

# 使う値の名前の括弧に書く, 「と並べる」か「並べる:」の部分
BESIDE = re.compile(
    r"\s*(?:を?(?:横|隣)に|を?一緒に|と|も|を)?\s*並べ"
    r"(?:て(?:見る|比べる|出す|見せる)?|る)?(?:もの|値)?\s*[:は]?\s*"
)

# ファイルで渡す値の種類
IMAGE, AUDIO = "image", "audio"

# 使う値の名前の括弧に書く, 測った値を渡す名前の部分 (波, 条件 を渡す. 混ざった音
# を音のファイルで渡す. 混ざった音 を 声 と同じ読み方で渡す)
GIVEN = re.compile(
    r"\s*(?:に\s*[^\s,、()]*(?:値|データ|結果))?\s*を\s*"
    r"(?:(?P<like>[^\s,、()]+)\s*と同じ(?:読み方|形|やり方|種類)?"
    r"(?:の\s*(?:[^\s,、()]*の)?ファイル)?\s*で\s*|"
    r"(?P<file>音声?|WAV|画像|写真|絵|PNG|JPEG)(?:の)?\s*(?:ファイル)?\s*で\s*)?"
    r"渡(?:して(?:使う|計算する|計算)?|す|し)\s*(?:[,、]|$)", re.IGNORECASE
)
MEASURED = re.compile(r"^(?:実際に|本当に)?\s*(?:測った|受けた)(?:値の)?\s+")

# 軸 1 つを分ける数の下限 (ML-Found が受け付ける範囲)
LEAST_CELLS = 8

# 小さくするものと同じ名前の, 確認に使う値の名前に足す言葉
CHECKED = "確認"


class Form(NamedTuple):
    # 使う値の式から, CAD のファイルで受け取る形. ML-Found の uses の項目の名前, 名
    # 前の括弧に書く印, 座標の数, 軸 1 つを分ける数の決まった値と上限, 文に書く言
    # 葉 (座標, 式の例, 表面か線か, 中のある形, ファイル)
    key: str
    mark: str
    size: int
    cells: int
    most: int
    axes: str
    call: str
    edge: str
    whole: str
    file: str


SOLID = Form("surface", "立体", 3, 128, 256, "x, y, z", "f(x, y, z)", "表面",
             "中の詰まった立体", "立体の図と STL のファイル")
FLAT = Form("outline", "輪郭", 2, 512, 2048, "x, y", "f(x, y)", "線",
            "中を塗った形", "輪郭の図と DXF (図面) のファイル")
FORMED = (SOLID, FLAT)

# 立体とみなした行が平面の形だったときに, 直す所の文に足す書き方
FLAT_WAY = (f"平面の形なら、名前の後に「({FLAT.mark})」か「({FLAT.mark}、細かさ "
            f"1024)」のように書くと、{FLAT.file}で受け取れます。")

# 名前の括弧に書く印. 図面のつもりの書き方も読む
MARKS = {"立体": SOLID, "輪郭": FLAT, "図面": FLAT}

# 使う値の名前の括弧に書く, 軸 1 つを分ける数と, 配列の 1 マスの大きさ (座標は mm
# として開かれるので, 単位は mm だけを読む)
FINENESS = re.compile(r"細かさ\s*[:=は]?\s*(\S+)")
CELL = re.compile(
    r"(?:1|一)\s*マス(?:の(?:大きさ|幅|長さ))?\s*[:=は]?\s*(.+)"
)
CELL_SIZE = re.compile(r"\d+(?:\.\d+)?")

# 使う値の名前の括弧に書く, 音として聞くときのサンプリング周波数. 単位を書き忘れた
# ものも読む
SOUND = re.compile(
    r"(?:^|[,、])\s*(?:音(?:として(?:聞く|残す))?|サンプリング周波数)\s*[:=は]?"
    r"\s*(\d[\d,]*(?:\.\d+)?)\s*(k?)\s*(Hz|ヘルツ)?\s*(?=[,、]|$)",
    re.IGNORECASE
)

# サンプリング周波数の下限と上限 (ML-Found が受け付ける範囲)
LEAST_RATE, MOST_RATE = 1_000, 384_000

# 使う値の名前の括弧に書く, 点の並びを道の形の図でも残す印
ROUTE = re.compile(r"(?:道|軌跡|軌道|経路|道すじ|道筋)(?:の形)?(?:の図)?")

# 値の向きを書いたつもりの語. どちらの向きとも読めないまま捨てると, 良し悪しを
# 比べないことに気付けない. 速さと時間の両方に使う「速いほど」も, 向きは決めない
MAYBE_WAY = re.compile(
    r"\S*(?:ほど(?:良|よ[いく]|いい|優|望|嬉|うれ|悪|わる|困|嫌)|(?<=い)ほど$|"
    r"(?:方|ほう|の)が(?:良|よ[いく]|いい|悪|わる)|"
    r"(?:[いる]と|のは)(?:良い|よい|いい|悪い|わるい|困る|嫌|だめ|ダメ)(?=$|,)"
    r")\S*|.*\b(?:better|worse)\b.*", re.IGNORECASE
)

# 座標の範囲の後に書く, 値が上下する回数. 「20 回」だけでは, 何の回数かが分から
# ないので読まない
CYCLES = re.compile(
    r"(?P<range>.+?)[\s,(]+(?P<head>(?:約|およそ|だいたい)?\s*(?:上下\s*(?:する\s*"
    r")?(?:回数\s*)?)?)(?P<count>[\d.]+)\s*(?P<tail>回|周期|サイクル)\s*(?:"
    r"ほど|くらい|ぐらい)?\s*(?P<way>(?:上下|振動|往復)?(?:する|します)?)\)?"
)

# 座標の範囲の後に書けること
AFTER_RANGE = ("範囲の後に書けるのは、範囲の中で値が上下するおよその回数だけです "
               "(山と谷の 1 組で 1 回と数えます)。例: 「x: 0..10, 20 回上下」。")

# 並べる順番と, いくつかの中の 1 つと, するかしないかの書き方
ORDERED = re.compile(
    r"(?:順列|順番|並べ替え|並び順)\s*(\d+)\s*個?|"
    r"(\d+)\s*(?:個|か所|箇所|件|人|台|つ)?\s*の\s*(?:順列|順番|並べ替え|並び順)"
)
CHOSEN = re.compile(
    r"(\d+)\s*択|選択\s*(\d+)|(\d+)\s*(?:つ|個|種類|通り)(?:の(?:中|うち))?"
    r"(?:から|の)\s*(?:1\s*つ|どれか)(?:を選ぶ)?"
)
# 数の代わりに名前を並べた, 順番と選択の項目 (前の語, 並べた名前, 後の語)
NAMED_LIST = re.compile(r"([^\[\]]*)(\[[^\[\]]*\])([^\[\]]*)")
EITHER = re.compile(r"0\s*(?:/|か)\s*1(?![\d.])|するか(?:どうか|しないか)")

# データの 1 件ごとに求める値の書き方 (後に 1 件分の形が続く)
EACH = re.compile(r"(?:データの\s*)?(?:1\s*)?(?:件|行|枚)ごとに?"
                  r"(?![^\s\d\[x×*])\s*(?:[x×*]\s*)?")

# 件の数え方の言葉. 入れたデータの 1 件がその種類のときだけ, 件ごとと読む
CASE_WORDS = {"image": ("画像", "写真", "絵"), "audio": ("音", "音声", "録音"),
              "points": ("点群", "立体")}
PLAIN_CASES = ("サンプル", "データ", "事例")

# 種類ごとに求める値の書き方の終わり (前は, 種類ごとの番号を付けた列の名前)
PER_KIND = r"\s*(?:の\s*種類\s*)?(?:ごと|毎)に?"

# 始めの値を何通りも試し, 一番良い答えを残す書き方
STARTS_PIECE = re.compile(
    r"(?:始め|初め|最初|はじめ)(?:の値)?\s*[はをが]?\s*(\d+)\s*"
    r"(?:通り|とおり|組|種類|回)(?:\s*を?\s*試す)?|"
    r"(\d+)\s*(?:通り|とおり|組|種類)の\s*(?:始め|初め|最初|はじめ)(?:の値)?"
    r"(?:\s*を?\s*試す)?"
)

# 勾配を使わず, 範囲の中の答えを試しながら探す書き方と, 試す回数の書き方
COUNTED_TRIES = r"(\d+(?:\.\d+)?)\s*(万|千)?\s*回(?:\s*(?:まで|ほど|ずつ))?"
TRY_PIECE = re.compile(
    r"(?:勾配(?:を使わず(?:に)?|を使わない(?:で)?|無しで?|なしで?)\s*(?:探す)?|"
    rf"(?:勾配を使わずに?\s*)?(?:{COUNTED_TRIES}\s*(?:を\s*)?)?"
    r"(?:試しながら|試して|ためしながら|試す|試行)\s*(?:探す)?)"
    rf"(?:\s*{COUNTED_TRIES})?"
)

# 試す回数の下限と上限. 下限より少ないと, 無作為に試すのと変わらない. 「16 回試
# す」は, 始めの値を何通りも試すつもりのことが多い
LEAST_TRIES, MOST_TRIES = 1_000, 10_000_000

# 形から探す式の行の書き方と, 四則のほかに使える関数, 式の長さの上限, 書かなか
# ったときの長さと試す式の数 (どれも ML-Found と同じ)
LAW_LINE = re.compile(r"求める\s*(?:数?式|関数)(?!\w)\s*[,:]?\s*(.*)$")
LAW_FUNCTIONS = ("sqrt", "sin", "cos", "exp", "log")
LONGEST_LAW = 30
LAW_SIZE = 16
LAW_BUDGET = 100_000

# 整数で求められる値の大きさの上限 (ML-Found と同じ. 式の中で 1 の違いを表せる
# 大きさ)
MAX_WHOLE = 2 ** 24

# 求める値の行に, 種類を文で書いたときの案内 (上から順に探す)
SEARCH_WAYS = (
    (r"順番|順列|順序|並べ替え|並び順",
     "並べる順番は、「順: 求める 順列 8」のように、並べるものの数か、「順列 [倉"
     "庫, 駅, 港]」のように、並べるものの名前を続けて書きます。"),
    (r"どれか|どちらか|選[択ぶん]|[Cc]hoice",
     "いくつかの中の 1 つは、「担当: 求める 6, 3 択」のように書きます (6 個のそ"
     "れぞれが、0 から 2 のどれか)。名前を付けるなら、「担当: 求める 6, 選択 ["
     "佐藤, 鈴木, 田中]」と書きます。"),
    (r"するか|[Bb]inary|[Bb]ool",
     "するかしないかは、「z: 求める 20, 0/1」のように書きます。"),
    (r"[Ii]nt(?:eger)?\b", "整数は、「n: 求める 5, 整数, 0..10」のように書きます。"),
    (r"ごと|毎|\b[Ee]ach\b",
     "データの 1 件ごとに求める値は、「z: 求める 件ごと 16」のように、「件ごと」"
     "の後に 1 件分の形を書きます (1 件に 1 つなら「z: 求める 件ごと」)。表の文"
     "字の列の種類ごとに求めるなら、その列のあるデータを先に入れてください。"),
    (r"式|関数",
     "データに合う式を形から探すなら、「f: 求める式 x, z」のように、式が受け取る"
     "値の名前を並べます。"),
    (r"\d\s*(?:通り|とおり|組)|\b[Ss]tarts?\b",
     "始めの値を変えて何通りも試し、一番良い答えを残すなら、「x: 求める 32, 始め"
     " 16 通り」のように書きます。16 組の答えを求めるなら、形の初めに「16 x 32」"
     "のように書きます。")
)

# 求める値の種類の語と, ML-Found の項目の名前
KINDS = (("複素数", "complex"), ("対数", "log"), ("整数", "integer"),
         ("0/1", "binary"))

# 求める値の行と列に名前を付ける書き方の例
NAMED_EXAMPLE = "[東, 西, 南] x [朝, 夜]"

# どの書き方にも当たらない行に並べる, 書き方の一覧
FORMS = (
    "書けるのは、範囲「x: 0..1」、数か式「D: 0.1」、求める値「p: 求める 8 x 2, "
    "-3..3」、データの 1 件ごとに求める値「z: 求める 件ごと 16」、文字の列の種"
    "類ごとに求める値「k: 求める 材質ごと」、求める順番「順: 求める 順列 8」、形から探す式「f: 求める式 x, z」、モデル「u: モデル "
    "x, t -> 1」、"
    "計算して作る量「f = d(u, x)」、繰り返し「pos: 100 回, 始め x0, 次 pos + d"
    "t * vel[step]」、文「qa: 文 question に続けて answer」、会話「qa: 会話 m"
    f"essages」、続けて記録した表の次の行「{ROW_EXAMPLE}」、学習済みのモデル「"
    f"{READY_EXAMPLE}」「{IMAGE_EXAMPLE}」「"
    f"{SOUND_EXAMPLE}」「{LATENT_EXAMPLE}」です。"
)


class LineError(ValueError):
    def __init__(
        self, message: str, example: str = "", swapped: tuple[str, ...] = ()
    ):
        # 親クラスのコンストラクタを呼び出す
        super(LineError, self).__init__(message)

        # 書いた行を直した例 (無ければ空) と, 例でわざと替えた語を保存. 直した
        # 行でない書き方の見本は, 例でなく文の中に「例: 」で書く
        self.example = example
        self.swapped = swapped

    def kept_example(self, line: str) -> str:
        """
        書いた物が全て残っている例だけを返す関数

        例はそのまま写されるので, 受け取るものや範囲が 1 つでも消えた例は,
        黙って別の課題に変えてしまう

        Parameters
        ----------
        line: str
            書いた行

        Returns
        ----------
        example: str
            直した行の例 (わざと替えた語のほかに, 消えた名前か数があれば空)
        """
        lost = set(lost_words(line, self.example)) - set(self.swapped)
        example = "" if lost else self.example

        return example


@dataclass
class Fault:
    # 直す所 1 つの, 欄 (FIELDS), 行の番号 (1 から. 0 は欄の全体), 書いた行,
    # 何が合わないかの文, 直した行の例 (無ければ空), 例のほかに読み方の無い行の,
    # 直した行 (ほかにも読めるなら空)
    field: str
    line: int
    text: str
    message: str
    example: str = ""
    sure: str = dataclasses.field(default="", compare=False)

    @property
    def sentence(self) -> str:
        """
        画面に出す文を作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        sentence: str
            何行目のどこが合わないかと, 直した行の例
        """
        # 2 行に分ける例は, 行ごとの「 」が付いている
        head = f"{self.line} 行目「{self.text}」: " if self.line else ""
        shown = self.example if self.example.startswith("「") else (
            f"「{self.example}」"
        )
        tail = f"{shown}のように書きます。" if self.example else ""
        sentence = f"{head}{self.message}{tail}"

        return sentence


@dataclass
class Reading:
    # 読んだ行. 初めの 9 つは ML-Found の compose の項目と同じ形
    places: dict[str, Any] = field(default_factory=dict)
    constants: dict[str, Any] = field(default_factory=dict)
    unknowns: dict[str, dict] = field(default_factory=dict)
    sequences: dict[str, dict] = field(default_factory=dict)
    models: dict[str, dict] = field(default_factory=dict)
    values: dict[str, str] = field(default_factory=dict)
    loops: dict[str, dict] = field(default_factory=dict)
    terms: dict[str, dict] = field(default_factory=dict)
    measures: dict[str, dict] = field(default_factory=dict)
    uses: dict[str, dict] = field(default_factory=dict)

    # 範囲全体の図にした式から, 書き換える前の式と図の軸など (compose_ranged).
    # uses の式は, 書き換えた後のもの
    ranged: dict[str, Any] = field(default_factory=dict)

    # その式のために values に足した, 点の数だけ並べた値の名前から, 使う値の名前
    # (compose_spread_names). 使う人の書いた行ではないので, 文に出す行には数えない
    spread: dict[str, str] = field(default_factory=dict)

    # 前後の行の値に付けた名前から, 元の列と行のずれと回の分け方 (compose_rows).
    # 書き出した後は入れたデータと同じ扱いなので, defined には入れない
    rows: dict[str, dict] = field(default_factory=dict)

    # モデルごとの, 受け取るものと出すものの形と, 幅などの決まり (学習済みのモデ
    # ルは pretrained に名前, 調整の前のモデルは of に相手だけ. 形から探す式には
    # 層が無いので, models にだけ入れて, ここには入れない)
    networks: dict[str, dict] = field(default_factory=dict)

    # 座標の名前から, 範囲の中で値が上下する回数 (書いたものだけ)
    cycles: dict[str, float] = field(default_factory=dict)

    # 欄と名前から, 行の番号と書いた行
    lines: dict[tuple[str, str], tuple[int, str]] = field(
        default_factory=dict
    )

    # つないで 1 つの問いにする列. つないだ文の列の名前 (sequences の prompt に
    # 書く) から, つなぐ順に並べた列の名前
    joints: dict[str, list[str]] = field(default_factory=dict)

    # 後の行も含めて, 使える名前 (「2 m」の m が単位か名前かを見分ける) と, 数
    # だけを書いた行の名前からその数 (範囲の端に書いた名前を数に替える)
    heads: set[str] = field(default_factory=set)
    numbers: dict[str, Any] = field(default_factory=dict)

    # グラフのデータの名前から, 何ごとの値か (per) と番号の指す相手
    # (points_to) などの記録. ほかのデータでは空
    graph: dict[str, Mapping] = field(default_factory=dict)

    # 種類ごとの番号を付けた文字の列の, 式で使う名前から, 種類の並び (位置が番号)
    kinds: dict[str, list[str]] = field(default_factory=dict)

    # 公開の文のモデルに渡せる文字の列の, 式で使う名前から, 文の長さと重なりの記録
    # と, 渡す所に付けた名前から, 元の列とモデル (compose_letters)
    letters: dict[str, Mapping] = field(default_factory=dict)
    encoded: dict[str, dict] = field(default_factory=dict)

    # 直す所と, 直す所のある行で付けようとした名前 (その名前を使う式まで
    # 「無い名前」と伝えないため)
    faults: list[Fault] = field(default_factory=list)
    broken: set[str] = field(default_factory=set)

    # 止めずに, 書いたとおりでよいかの確認を求める所
    notes: list[Fault] = field(default_factory=list)

    # 入れたデータの今の形とは合わない所 (データの分析の手順で形を変えれば合う
    # ので, 直す所とは分ける)
    unfit: list[Fault] = field(default_factory=list)

    # モデルの大きさを決めるのに使ったデータの名前から, 1 件の形
    measured: dict[str, list] = field(default_factory=dict)

    # 最良の時点を選ぶ値の名前 (書いていなければ, グラフの答えから決めることが
    # ある) と, 「最良の時点を選ぶ」と書いた全ての値の名前
    best: Optional[str] = None
    marked: list[str] = field(default_factory=list)

    # 個数や順位のように, 値がとびとびにしか変わらない式の名前から, 学ぶものの名前
    # (あれば, 連続の値も, 勾配を使わずに試しながら探す)
    stepped: dict[str, str] = field(default_factory=dict)

    # 求める値の名前から, 始めの値を何通り試すか (書いた行だけ. どの行に書いて
    # も, 全ての求める値の始めをまとめて変える)
    starts: dict[str, int] = field(default_factory=dict)

    # 「試しながら探す」と書いた求める値の名前から, 試す回数 (書いていなければ
    # 0). どの行に書いても, 全ての求める値をまとめて探す
    tries: dict[str, int] = field(default_factory=dict)

    @property
    def calculated(self) -> bool:
        """
        学ぶものが無く, 書いた計算をそのまま行う課題かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        calculated: bool
            小さくするもの, 守る条件, 求める値, モデルのどれも無く, 結果の確認に
            使う値か, 学習の後に使う値があれば True
        """
        calculated = bool(self.measures or self.uses) and not (
            self.terms or self.unknowns or self.models
        )

        return calculated

    @property
    def states(self) -> dict[str, dict]:
        """
        繰り返しの状態を, 名前から引けるように返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        states: dict[str, dict]
            状態の名前から, 始めの値と次の値の式
        """
        states = {name: item for loop in self.loops.values()
                  for name, item in loop["state"].items()}

        return states

    @property
    def outputs(self) -> dict[str, str]:
        """
        名前を付けたモデルの出力を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        outputs: dict[str, str]
            出力の名前から, モデルの名前
        """
        outputs = {output: name for name, item in self.models.items()
                   for output in item.get("outputs", [])}

        return outputs

    @property
    def law(self) -> Optional[str]:
        """
        形から探す式の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        law: Optional[str]
            「求める式」と書いた, 初めの行の名前 (無ければ None)
        """
        law = next((name for name, item in self.models.items()
                    if "formula" in item), None)

        return law

    @property
    def texts(self) -> list[str]:
        """
        文の行から式で使えるようになる名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        texts: list[str]
            文の名前と, 後ろに _mask と _labels を付けた名前
        """
        texts = [name + ending for name in self.sequences
                 for ending in ("", *TEXT_ENDINGS)]

        return texts

    @property
    def text_columns(self) -> list[str]:
        """
        文と会話の行で使う, 表の列の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        columns: list[str]
            問いと答えと会話の列の, 式で使う名前 (書いた順. つないだ問いは, つな
            ぐ前の列)
        """
        written = [item[part] for item in self.sequences.values()
                   for part in ("prompt", "answer") if part in item]
        columns = list(dict.fromkeys(
            column for name in written
            for column in self.joints.get(name, [name])
        ))

        return columns

    def row_place(self, name: str) -> tuple[str, str]:
        """
        途中の量の式が, どの行から来たかを返す関数

        Parameters
        ----------
        name: str
            途中の量か, 繰り返しの値の名前

        Returns
        ----------
        place: tuple[str, str]
            欄の名前と, 行の名前 (範囲の点を並べるために足した途中の量では, その式を
            書いた使う値の行)
        """
        place = ("uses", self.spread[name]) if name in self.spread else (
            "names", name
        )

        return place

    @property
    def defined(self) -> list[str]:
        """
        「式で使うもの」に書いた全ての名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            名前 (読めた行だけ)
        """
        names = [*self.places, *self.constants, *self.unknowns, *self.texts,
                 *self.models, *self.outputs, *self.values, *self.states]

        return names


def plain_line(text: str) -> str:
    """
    1 行の全角の記号と空白を, 式の記号にそろえる関数

    Parameters
    ----------
    text: str
        書いた行

    Returns
    ----------
    plain: str
        # から後ろのメモを除き, 字の形をそろえた行
    """
    # x² の 2 が x2 にならないように, 上付きの数字を先に読み替え
    plain = unicodedata.normalize("NFKC", str(text).translate(RAISED))
    plain = plain.replace("、", ",").replace("−", "-").replace("→", "->")
    plain = plain.translate(QUOTES)
    plain = plain.split("#")[0].strip().rstrip("。")

    return plain


def numbered_lines(text: Optional[str]) -> list[tuple[int, str, str]]:
    """
    答えの文を, 行の番号の付いた行に分ける関数

    Parameters
    ----------
    text: Optional[str]
        答えの文

    Returns
    ----------
    lines: list[tuple[int, str, str]]
        行の番号 (1 から), 書いた行, 字の形をそろえた行 (空の行と, # で
        始まる行は除く)
    """
    lines = []
    for number, line in enumerate(str(text or "").splitlines(), 1):
        plain = plain_line(line)
        if plain:
            lines.append((number, " ".join(line.split()), plain))

    return lines


def split_outside(text: str, letters: str, most: int = -1) -> list[str]:
    """
    括弧の外にある区切りの文字で, 文を分ける関数

    Parameters
    ----------
    text: str
        分ける文
    letters: str
        区切りの文字 (どれでも区切る)
    most: int = -1
        区切る回数の上限 (-1 なら全て)

    Returns
    ----------
    pieces: list[str]
        前後の空白を除いた部分
    """
    pieces, depth, start = [], 0, 0
    for index, letter in enumerate(text):
        depth += (letter in "([") - (letter in ")]")
        if letter in letters and depth <= 0 and len(pieces) != most:
            pieces.append(text[start:index].strip())
            start = index + 1
    pieces.append(text[start:].strip())

    return pieces


def shape_of(text: str) -> Optional[list[int]]:
    """
    「3 x 64 x 64」の形の文から, 大きさの並びを読む関数

    Parameters
    ----------
    text: str
        書いた形

    Returns
    ----------
    shape: Optional[list[int]]
        大きさ (この形でないか, 0 を含めば None)
    """
    shape = None
    if re.fullmatch(SHAPE, text.strip()):
        sizes = [int(size) for size in re.findall(r"\d+", text)]
        shape = sizes if all(sizes) else None

    return shape


def written_ends(text: str) -> list[str]:
    """
    範囲の文を, 両端の文に分ける関数

    Parameters
    ----------
    text: str
        書いた範囲. 例: 0..最大, 最小から最大まで

    Returns
    ----------
    ends: list[str]
        両端の文 (範囲の形なら 2 つ)
    """
    ends = [re.sub("まで$", "", end).strip() for end
            in re.split(r"\s*(?:\.{2,}|[〜~]|から)\s*", text.strip())]

    return ends


def range_of(
    text: str, numbers: Optional[Mapping[str, Any]] = None
) -> Optional[tuple[Any, Any]]:
    """
    「-3..3」の形の文から, 下限と上限を読む関数

    Parameters
    ----------
    text: str
        書いた範囲 (「〜」「~」「から」でも区切れる)
    numbers: Optional[Mapping[str, Any]] = None
        端に書ける名前から, その数 (無ければ, 数だけを読む)

    Returns
    ----------
    limits: Optional[tuple[Any, Any]]
        下限と上限. 名前か [ ] で書いた端は, 数の並びのこともある (この形でな
        ければ None)

    Raises
    ----------
    LineError
        下限が上限より小さくない場合と, 端に書いた名前が数だけの行でない場合
    """
    ends = written_ends(text)
    if len(ends) != 2 or not all(map(is_end, ends)):
        # 「学習済みのモデル ../my-model」のような, 範囲でない行も渡ってくる
        return None
    low, high = (end_of(end, numbers) for end in ends)
    if low is None or high is None:
        return None
    if isinstance(low, list) or isinstance(high, list):
        return low, high
    if not low < high:
        raise LineError(
            f"範囲「{text.strip()}」の下限が、上限より小さくありません。" + (
                f"「{high:g}..{low:g}」と書いてください。"
                if high < low else ""
            )
        )
    limits = (low, high)

    return limits


def is_end(text: str) -> bool:
    """
    範囲の端に書ける形の文かを返す関数

    Parameters
    ----------
    text: str
        例: 0, 2*pi, 最小, -最大, [150, 100, 50]

    Returns
    ----------
    fitting: bool
        数, 名前, [ ] で囲んだ数の並びのどれかの形か
    """
    fitting = number_of(text) is not None or text.startswith("[") or bool(
        re.fullmatch(rf"-?\s*(?:{NAME})", text)
    )

    return fitting


def end_of(text: str, numbers: Optional[Mapping[str, Any]] = None) -> Any:
    """
    範囲の 1 つの端を読む関数

    Parameters
    ----------
    text: str
        例: 0, 2*pi, 最小, -最大, [150, 100, 50]
    numbers: Optional[Mapping[str, Any]] = None
        端に書ける名前から, その数 (無ければ, 数だけを読む)

    Returns
    ----------
    end: Any
        数か, 数の並び (どちらにも読めなければ None)

    Raises
    ----------
    LineError
        数だけを書いた行に無い名前の場合
    """
    end: Any = number_of(text)
    if end is not None or numbers is None:
        return end
    sign, named = re.fullmatch(r"(-?)\s*(.*)", text).groups()
    if text.startswith("["):
        end = listed_numbers(text)
    elif re.fullmatch(NAME, named) and not ENDLESS.fullmatch(named):
        if named not in numbers:
            raise LineError(
                f"範囲の端に書いた「{named}」は、数だけを書いた行の名前ではあ"
                f"りません。「{named}: 100」や「{named}: 1, 2, 3」のような、数"
                "だけの行にしてください。"
            )
        end = flipped(numbers[named]) if sign else copy.deepcopy(
            numbers[named]
        )

    return end


def flipped(end: Any) -> Any:
    """
    範囲の端の数の, 符号を逆にする関数

    Parameters
    ----------
    end: Any
        数か, 数の並び

    Returns
    ----------
    flipped_end: Any
        同じ形で, 符号が逆の数
    """
    flipped_end = [flipped(item) for item in end] if (
        isinstance(end, list)
    ) else -end

    return flipped_end


def split_head(plain: str) -> tuple[str, str, str]:
    """
    行を, 名前, 区切り (: か =), 残りに分ける関数

    Parameters
    ----------
    plain: str
        字の形をそろえた行

    Returns
    ----------
    head: str
        名前
    sign: str
        区切り
    body: str
        残り

    Raises
    ----------
    LineError
        区切りが無い場合と, 条件が書いてある場合
    """
    found = re.search(r"[:=]", plain)
    if found is None:
        words = plain.split(maxsplit=1)
        named = len(words) == 2 and re.fullmatch(NAME, words[0]) and (
            not keyword.iskeyword(words[0])
        )
        raise LineError(
            "名前の後に「:」か「=」がありません。"
            + ("" if named else f"例: 「{PLACE_EXAMPLE}」。"),
            f"{words[0]}: {words[1]}" if named else ""
        )
    head, sign = plain[:found.start()].strip(), found.group()
    body = plain[found.end():].strip()
    called = re.fullmatch(rf"({NAME})\s*\((?:{NAME}|[\s,])+\)", head)
    law = LAW_LINE.match(body) if called else None
    if law:
        # 「f(x, z): 求める式」は, 括弧の中が受け取る値の名前
        taken = head[head.index("(") + 1:-1].strip()
        rest = law.group(1)
        raise LineError(
            "式が受け取る値の名前は、「求める式」の後に書いてください。",
            f"{called.group(1)}: 求める式 {taken}{', ' if rest else ''}{rest}"
        )
    if called and sign == "=" and not body.startswith("="):
        raise LineError(
            f"関数の形では書けません。括弧を外して、{called.group(1)} だけを"
            "名前にしてください。", f"{called.group(1)} = {body}",
            tuple(word for word in written_words(head) if word in body)
        )
    noted = re.fullmatch(rf"({NAME})\s*\((.*)\)", head)
    if noted and sign == ":":
        # 「p (求める): 3」の括弧をメモに移すと, 決まった数 3 に変わる
        kept = not UNIT.fullmatch(noted.group(2)) and re.search(
            rf"\d|求め|乱数|範囲|列|行|整数|対数|始め|{MODEL_WORDS}|モデル",
            noted.group(2)
        )
        raise LineError(
            "名前に括弧は使えません。単位などのメモは、# の後に書いてくだ"
            "さい。", f"{noted.group(1)}: {body}  # {noted.group(2)}",
            () if kept else written_words(noted.group(2))
        )
    if head.endswith(("<", ">", "!")) or body.startswith("=") or "(" in head:
        raise LineError(
            "ここには式で使うものだけを書きます。守る条件は「小さくするもの"
            "と、守る条件」の欄に書いてください。"
        )
    if not body:
        raise LineError(
            f"「{sign}」の後が空です。", PLACE_EXAMPLE.replace(
                "x", head, 1
            ) if sign == ":" else f"{head} = 2 * pi"
        )

    return head, sign, body


def check_name(name: str, sign: str) -> None:
    """
    式の中で使える名前かを確かめる関数

    Parameters
    ----------
    name: str
        付けた名前
    sign: str
        区切り (: か =)

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        使えない名前の場合
    """
    if name in (*CONSTANTS, STEP, PROGRESS):
        raise LineError(
            f"{name} は、いつでも使える名前として決まっています。別の名前に"
            "してください。", f"{name}_1"
        )
    if "π" in name:
        # 式の π は pi と読むので, 名前に含むと, 名前を使った行の方で止まる
        plain = name.replace("π", "pi")
        raise LineError(
            "π は、円周率として読むので、名前に使えません。別の名前にして、式の"
            "中の π も同じ名前に替えてください。",
            f"{plain}_1" if plain in CONSTANTS else plain
        )
    if keyword.iskeyword(name):
        raise LineError(
            f"{name} は、式の中では名前に使えません。別の名前にしてください。",
            f"{name}_"
        )
    if not re.fullmatch(NAME, name):
        usable = re.sub(r"\W+", "_", name).strip("_")
        # 「x t: 0..1」は, 「,」を忘れた 2 つの名前にも読める
        listed = sign == ":" and len(re.findall(NAME, name)) > 1
        raise LineError(
            f"「{name}」は名前に使えません。文字、数字、_ だけを使い、数字で"
            "始めないでください。" + (
                "2 つ以上の名前は、「x, t」のように「,」で区切ります。"
                if listed else ""
            ), usable if re.fullmatch(NAME, usable) and not listed else ""
        )


def check_taken(name: str, body: str) -> None:
    """
    モデルか求める値に付けられる名前かを確かめる関数

    Parameters
    ----------
    name: str
        付けた名前
    body: str
        区切りの後 (モデルか求める値かを見分ける)

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        使えない名前の場合
    """
    law = LAW_LINE.match(body) is not None
    called = law or is_model(body) or body.startswith("学習済みのモデル") or (
        UNTUNED_LINE.match(body) is not None
    )
    if (called and name in FUNCTIONS) or (
        name in TAKEN_NAMES and (called or body.startswith("求める"))
    ):
        raise LineError(
            f"{name} は、"
            f"{'求める式' if law else 'モデル' if called else '求める値'}には"
            "付けられない名前です。別の名前にしてください。", f"{name}_1"
        )


def read_names(text: Optional[str], reading: Reading) -> None:
    """
    「式で使うもの」の全ての行を読む関数

    Parameters
    ----------
    text: Optional[str]
        答えの文
    reading: Reading
        読んだものを足す先

    Returns
    ----------
    None
    """
    lines = numbered_lines(text)
    for _, _, plain in lines:
        head, *rest = re.split("[:=]", plain, maxsplit=1)
        named = [re.match(NAME, name) for name in split_outside(head, ",")]
        reading.heads.update(item.group() for item in named if item and rest)
        numbers = plain_numbers(rest[0].strip()) if rest else None
        if numbers is not None and re.fullmatch(NAME, head.strip()):
            reading.numbers.setdefault(head.strip(), numbers)
    for number, shown, plain in lines:
        names: list[str] = []
        try:
            check_grouped(shown, listed=True)
            head, sign, body = split_head(plain)
            names = [name for name in split_outside(head, ",") if name]
            read_named(names, sign, body, reading)
        except LineError as error:
            example = error.kept_example(plain)
            reading.faults.append(Fault(
                "names", number, shown, str(error),
                example if is_named_row(example, reading) else "",
                cased_line(shown, reading.heads)
            ))
            # 区切りより前を読めなければ, 行の始めの名前 (for などの語は名前で
            # はない)
            reading.broken.update(
                name for name in names or re.findall(rf"^{NAME}", plain)
                if not keyword.iskeyword(name)
            )
            continue
        for name in (*reading.defined, *reading.rows):
            reading.lines.setdefault(("names", name), (number, shown))


def cased_line(shown: str, heads: Collection[str]) -> str:
    """
    「求める 画像ごと x 2」の行を, 「求める 件ごと x 2」の行に直す関数

    Parameters
    ----------
    shown: str
        書いた行
    heads: Collection[str]
        入れたデータの名前と, 行で付けた名前

    Returns
    ----------
    line: str
        直した行 (件の数え方と言い切れなければ空. 表の列の名前なら, 種類ごとに求め
        るつもりのこともある)
    """
    words = [word for word in (*PLAIN_CASES, *(
        word for name, words in CASE_WORDS.items() if name in heads
        for word in words
    )) if word not in heads]
    line = re.sub(rf"(求める(?:[^#]*[\s,、x×])?\s*)(?:{'|'.join(words)})\s*ごと",
                  r"\1件ごと", shown, count=1)
    line = "" if line == shown else line

    return line


def check_grouped(shown: str, listed: bool) -> None:
    """
    数に桁の区切りが無いかを確かめる関数

    Parameters
    ----------
    shown: str
        書いた行 (「、」を「,」に替える前のもの)
    listed: bool
        数を「,」で並べてよい欄か

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        1,000 のような数がある場合
    """
    number, fixed, clear = ungrouped(shown)
    if not number:
        return
    usual = number.replace(",", "")
    if clear or not listed:
        raise LineError(
            f"桁の区切りの「,」は使えません。{number} は {usual} と書いてくださ"
            "い。", fixed, written_words(number)
        )
    raise LineError(
        f"「{number}」は、1 つの数にも、並べた数にも読めます。1 つの数なら {usual}"
        f"、並べた数なら {number.replace(',', ', ')} のように「,」の後を空けて書"
        "いてください。"
    )


def check_power(text: str) -> None:
    """
    分数のべき乗を, 括弧を付けずに書いていないかを確かめる関数

    x^1/2 は (x^1) / 2 と計算するので, 平方根のつもりで書くと黙って違う値になる

    Parameters
    ----------
    text: str
        式を含む文

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        ^1/2 か ^-1/2 のような所がある場合
    """
    found = re.search(rf"(\^|\*\*)\s*(-?)\s*1\s*/\s*([\d.]+|{NAME})", text)
    if found is None:
        return
    mark, minus, under = found.groups()
    raise LineError(
        f"「{found.group()}」は、{minus}1 乗した値を {under} で割る計算になりま"
        f"す。{minus}1/{under} 乗なら、「{mark}({minus}1/{under})」と括弧を付け"
        "てください。"
    )


def is_named_row(row: str, reading: Reading) -> bool:
    """
    直した行の例が, そのまま読めるかを返す関数

    間違いが 2 つある行では, 1 つだけを直した例は写しても読めない

    Parameters
    ----------
    row: str
        直した行の例 (無ければ空)
    reading: Reading
        この行より前までに読んだもの

    Returns
    ----------
    readable: bool
        読めれば True
    """
    try:
        head, sign, body = split_head(plain_line(row))
        read_named([name for name in split_outside(head, ",") if name],
                   sign, body, copy.deepcopy(reading))
        readable = True
    except LineError:
        readable = False

    return readable


def read_named(
    names: list[str], sign: str, body: str, reading: Reading
) -> None:
    """
    「式で使うもの」の 1 行の, 名前を確かめてから残りを読む関数

    Parameters
    ----------
    names: list[str]
        行の頭の名前
    sign: str
        区切り (: か =)
    body: str
        区切りの後
    reading: Reading
        読んだものを足す先

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        使えない名前か, 前の行と同じ名前の場合と, 残りを読めない場合
    """
    check_power(body)
    for name in names:
        try:
            check_name(name, sign)
            check_taken(name, body)
        except LineError as error:
            # 並べて書いた, ほかの名前も残す
            renamed = ", ".join(error.example if item == name else item
                                for item in names)
            raise LineError(
                str(error), error.example and row_of(renamed, sign, body),
                written_words(name)
            ) from error
        if name in (*reading.defined, *reading.rows):
            before = reading.lines[("names", name)][0]
            raise LineError(
                f"{name} は {before} 行目でも書いています。どちらかの名前を替"
                "えてください。"
            )
    read_item(names, sign, body, reading)


def row_of(head: str, sign: str, body: str) -> str:
    """
    名前と区切りと残りから, 1 行を作る関数

    Parameters
    ----------
    head: str
        名前
    sign: str
        区切り (: か =)
    body: str
        区切りの後

    Returns
    ----------
    row: str
        1 行. 例: x: 0..1, f = d(u, x)
    """
    row = f"{head} = {body}" if sign == "=" else f"{head}: {body}"

    return row


def read_item(
    names: list[str], sign: str, body: str, reading: Reading
) -> None:
    """
    「式で使うもの」の 1 行を, 書き方から種類を見分けて読む関数

    Parameters
    ----------
    names: list[str]
        行の頭の名前 (範囲, 求める値, 前後の行の値だけは, 2 つ以上を並べてよい)
    sign: str
        区切り (: か =)
    body: str
        区切りの後
    reading: Reading
        読んだものを足す先

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        どの書き方にも当たらない場合
    """
    if not names:
        raise LineError(f"「{sign}」の前に、名前がありません。",
                        row_of("x", sign, body))
    if law := LAW_LINE.match(body):
        if len(names) > 1:
            raise LineError(
                "求める式は、1 つの問題に 1 つだけ書けます。別の問題に分けて、1 "
                "つずつ探してください。", f"{names[0]}: {body}"
            )
        reading.models[names[0]] = law_of(names[0], law.group(1))
        return
    if is_row_line(body):
        rows, fault = rows_of(names, body)
        if fault.message:
            raise LineError(fault.message, fault.example)
        reading.rows.update(rows)
        return
    unknown = re.match(r"求める\s*[,:]?\s*(.*)$", body)
    body, cycles = (body, None) if unknown else cycles_of(
        names, body, reading.numbers
    )
    place = None if unknown else place_of(body, reading.numbers)
    if unknown or place:
        count = None if place else starts_of(unknown.group(1))
        reading.starts.update({} if count is None
                              else dict.fromkeys(names, count))
        tries = None if place else tries_of(unknown.group(1))
        reading.tries.update({} if tries is None
                             else dict.fromkeys(names, tries))
        for name in names:
            if place:
                reading.places[name] = copy.copy(place)
                reading.cycles.update({} if cycles is None else {name: cycles})
            else:
                reading.unknowns[name] = unknown_of(
                    name, unknown.group(1), reading.numbers, {
                        **reading.kinds, **{item: [] for item in reading.heads
                                            if item not in reading.kinds}
                    }
                )
        return
    if len(names) > 1:
        # 値を 1 つにした行の [0, 1] は, 決まっている 2 つの数とも読める
        ends = re.fullmatch(
            r"[\[(]\s*([^,\s]+)\s*,\s*([^,\s]+)\s*[\])]|"
            r"([\d.]+)\s*-\s*([\d.]+)",
            body
        )
        limits = [end for end in ends.groups() if end] if ends else []
        raise LineError(
            "名前を 2 つ以上並べて書けるのは、範囲、求める値、前後の行の値だけ"
            "です。" + (
                "範囲は「..」でつないでください。" if limits else
                "1 行に 1 つずつ書いてください。"
            ), f"{', '.join(names)}: {'..'.join(limits)}" if limits else ""
        )
    name = names[0]
    repeated = re.match(r"(\S+?)\s*回(?!\w)\s*(.*)$", body)
    if LANGUAGE_LINE.match(body):
        read_language(name, body, reading)
    elif is_model(body):
        reading.models[name], reading.networks[name] = model_of(name, body)
    elif repeated:
        add_state(name, repeated.group(1), repeated.group(2), reading)
    elif sign == "=" and LISTED.fullmatch(body):
        numbers = listed_numbers(body) if body.startswith("[") else None
        if numbers is None:
            raise unread_list(name, body)
        reading.constants[name] = numbers
    elif sign == "=":
        reading.values[name] = body
    else:
        reading.constants[name] = constant_of(
            name, body, {*reading.heads, *reading.defined} - {name}
        )


def law_of(name: str, body: str) -> dict:
    """
    形から探す式の, 受け取る値の名前と探し方を読む関数

    Parameters
    ----------
    name: str
        式の名前
    body: str
        「求める式」の後. 例: x, z, 関数 sin exp, 長さ 10 まで

    Returns
    ----------
    law: dict
        ML-Found の models の 1 つ. inputs (受け取る値の名前) と formula (探し
        方の functions と size. 書いていなければ True)

    Raises
    ----------
    LineError
        受け取る値の名前が無い場合と, 読めない項目がある場合
    """
    example = f"{name}: 求める式 x, z"
    body, *arrow = re.split(r"\s*[-=]>", body, maxsplit=1)
    if arrow:
        raise LineError(
            "求める式が出すのは、いつも 1 つの数です。「->」の後は要りません。",
            f"{name}: 求める式 {body}", tuple(written_words(arrow[0]))
        )
    inputs: list[str] = []
    settings: dict[str, Any] = {}
    for piece in filter(None, split_outside(body, ",")):
        used = re.fullmatch(r"(?:使う)?関数\s*[:は]?\s*(.+)", piece)
        longest = re.fullmatch(
            r"(?:式の)?長さ\s*[:は]?\s*(\d+)\s*(?:まで|以下|以内)?", piece
        )
        if piece in ("四則だけ", "四則のみ", "関数なし") or used and (
            used.group(1) in ("なし", "無し")
        ):
            settings["functions"] = []
        elif used:
            settings["functions"] = law_functions(name, used.group(1))
        elif piece in LAW_FUNCTIONS and "functions" in settings:
            # 「関数 sin, exp」と, 関数の名前も「,」で区切った書き方
            settings["functions"].append(piece)
        elif longest:
            settings["size"] = int(longest.group(1))
        elif piece in FUNCTIONS:
            raise LineError(
                f"{piece} は関数の名前なので、式が受け取る値の名前にはできませ"
                "ん。" + (f"使う関数なら、「関数 {piece}」と書きます。"
                          if piece in LAW_FUNCTIONS else "")
            )
        elif re.fullmatch(NAME, piece):
            check_name(piece, ":")
            inputs.append(piece)
        else:
            listed = piece.split()
            raise LineError(
                f"「{piece}」を読めません。書けるのは、式が受け取る値の名前「x"
                ", z」、使う関数「関数 sin exp」、長さの上限「長さ 10 まで」です"
                "。「,」で区切ってください。",
                f"{name}: 求める式 {body.replace(piece, ', '.join(listed))}"
                if all(re.fullmatch(NAME, item) for item in listed) else ""
            )
    doubled = [item for item, count in Counter(inputs).items() if count > 1]
    if not inputs or doubled:
        raise LineError(
            f"{doubled[0]} を 2 回書いています。受け取る値には、1 つずつ違う名前"
            "を付けてください。" if doubled else
            "式が受け取る値の名前がありません。見つけた式は、この名前で書きます。"
            f"例: 「{example}」。"
        )
    if not 1 <= settings.get("size", 1) <= LONGEST_LAW:
        raise LineError(
            f"式の長さの上限は、1 から {LONGEST_LAW} の整数で書いてください。長"
            "さは、名前、数、四則、累乗、関数の数の合計です。書かなければ "
            f"{LAW_SIZE} です。"
        )
    law = {"inputs": inputs, "formula": settings or True}

    return law


def law_functions(name: str, text: str) -> list[str]:
    """
    形から探す式に使う, 四則のほかの関数を読む関数

    Parameters
    ----------
    name: str
        式の名前
    text: str
        「関数」の後. 例: sin exp

    Returns
    ----------
    functions: list[str]
        関数の名前

    Raises
    ----------
    LineError
        使えない関数がある場合
    """
    functions = [item for item in re.split(r"[\s・と]+", text) if item]
    wrong = [item for item in functions if item not in LAW_FUNCTIONS]
    if wrong:
        raise LineError(
            f"求める式 {name} に、{'、'.join(wrong)} という関数は使えません。使え"
            f"るのは {'、'.join(LAW_FUNCTIONS)} です。どれも使わないなら、「四則"
            "だけ」と書きます。"
        )

    return functions


def is_model(body: str) -> bool:
    """
    モデルの行かを返す関数

    Parameters
    ----------
    body: str
        区切りの後

    Returns
    ----------
    called: bool
        「モデル」で始まるか, 括弧の外に矢印があれば True (einsum の
        'ij,jk->ik' の矢印は, 引用符の中)
    """
    outside, before = re.sub(r"'[^']*'", "", body), ""
    while outside != before:
        before = outside
        outside = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", before)
    called = body.startswith("モデル") or bool(re.search("[-=]>", outside))

    return called


def cycles_of(
    names: list[str], body: str, numbers: Mapping[str, Any]
) -> tuple[str, Optional[float]]:
    """
    座標の行の終わりから, 範囲の中で値が上下する回数を読む関数

    Parameters
    ----------
    names: list[str]
        座標の名前 (直した行の例に使う)
    body: str
        区切りの後. 例: 0..10, 20 回上下
    numbers: Mapping[str, Any]
        範囲の端に書ける名前から, その数

    Returns
    ----------
    rest: str
        回数を除いた文. 例: 0..10 (回数を書いていなければ, そのまま)
    cycles: Optional[float]
        回数 (書いていなければ None)

    Raises
    ----------
    LineError
        回数が 0 の場合と, 何の回数かを書いていない場合
    """
    found = CYCLES.fullmatch(body)
    if found is None or place_of(found["range"], numbers) is None:
        return body, None
    rest, count = found["range"], number_of(found["count"])
    if found["tail"] == "回" and not ("上下" in found["head"]
                                      or found["way"]) or not count:
        raise LineError(
            AFTER_RANGE if count else "上下する回数は、0 より大きい数で書いてく"
            "ださい。", f"{', '.join(names)}: {rest}, {found['count']} 回上下"
            if count else "", ("回",)
        )
    cycles = int(count) if count == int(count) else count

    return rest, cycles


def is_language_row(text: str) -> bool:
    """
    文か会話か学習済みのモデルか調整の前のモデルを書こうとした行かを返す関数

    Parameters
    ----------
    text: str
        書いた行

    Returns
    ----------
    written: bool
        名前の後に, どれかの書き始めがあれば True (直す所の文を, まだ書けない
        種類の案内に替えない)
    """
    body = re.split("[:=]", plain_line(text), maxsplit=1)[-1].strip()
    written = bool(LANGUAGE_LINE.match(body) or READY_NAME.match(body))

    return written


def place_of(body: str, numbers: Mapping[str, Any]) -> Optional[Any]:
    """
    範囲から毎回引く座標の書き方を読む関数

    Parameters
    ----------
    body: str
        例: 0..1, 3 列, -1..1
    numbers: Mapping[str, Any]
        範囲の端に書ける名前から, その数

    Returns
    ----------
    place: Optional[Any]
        [下限, 上限] か, 列の数も持つ辞書 (この書き方でなければ None)
    """
    found = re.fullmatch(r"(?:範囲\s*)?(?:(\d+)\s*列\s*,?\s*)?(.+)", body)
    limits = None if found is None else range_of(found.group(2), numbers)
    if limits is None:
        return None
    if any(isinstance(end, list) for end in limits):
        raise LineError("座標の範囲の端には、並べた数でなく 1 つの数を書いてく"
                        "ださい。求める値の範囲なら、「p: 求める 3, 最小..最大"
                        "」のように書きます。")
    size = int(found.group(1) or 1)
    if size < 1:
        raise LineError("列の数は 1 以上にしてください。")
    place: Any = list(limits)
    if size > 1:
        place = {"low": limits[0], "high": limits[1], "size": size}

    return place


def constant_of(name: str, body: str, known: Iterable[str]) -> Any:
    """
    決まっている値を読む関数

    Parameters
    ----------
    name: str
        名前
    body: str
        例: 0.1, 1/50, 3, 4, 5, [[1, 2], [3, 4]], linspace(0, 1, 50)
    known: Iterable[str]
        使える名前 (後の行のものも含む)

    Returns
    ----------
    value: Any
        数か, 数の並びか, 学習の前に 1 回だけ計算する式

    Raises
    ----------
    LineError
        数にも式にも読めない場合と, 範囲の書き間違いに見える場合
    """
    # 「0-1」は引き算にも範囲にも読めるので, 黙って -1 にしない
    dashed = re.fullmatch(r"([\d.]+)\s*-\s*([\d.]+)", body)
    if dashed:
        raise LineError(
            "範囲なら「..」でつないでください。引き算の答えを使うなら、"
            f"「{name} = {body}」と書いてください。",
            f"{name}: {dashed.group(1)}..{dashed.group(2)}"
        )
    value = plain_numbers(body)
    if value is None and is_formula(body):
        value = body
    if value is None:
        raise unread_constant(name, body, known)

    return value


def unread_constant(
    name: str, body: str, known: Iterable[str]
) -> LineError:
    """
    どの書き方にも当たらない行の, 直す所を作る関数

    Parameters
    ----------
    name: str
        名前
    body: str
        区切りの後
    known: Iterable[str]
        使える名前 (後の行のものも含む)

    Returns
    ----------
    error: LineError
        直す所の文と, 言い切れるときだけ直した例
    """
    shape = shape_of(split_outside(body, ",")[0])
    message, fixed, swapped = measured_fix(body, known)
    if re.search(r"始め|初め|最初", body) and re.search(r"次|つぎ", body):
        count = re.match(r"(\d+)\s*[,\s]\s*", body)
        error = LineError(
            "繰り返しには、始めの値の前に、繰り返す回数を「50 回」のように書い"
            "てください。",
            f"{name}: {count.group(1)} 回, {body[count.end():]}" if count
            else f"{name}: 100 回, {body}"
        )
    elif shape:
        error = LineError(f"この書き方は読めません。{FORMS}",
                          f"{name}: 求める {body}")
    elif "," in body and range_of(split_outside(body, ",")[0]):
        error = LineError(AFTER_RANGE)
    elif ".." in body and "," not in body:
        value, unit = split_unit(body)
        error = LineError(
            f"範囲「{body}」を読めません。下と上には、数か、数だけを書いた行"
            "の名前を書けます。例: 0..1、-pi..pi。",
            f"{name}: {value}  # {unit}"
            if unit and range_of(value) else "", written_words(unit)
        )
    elif re.match(r"[\w.]*\(?\[", body):
        error = unread_list(name, body)
    elif message and "," not in body:
        error = LineError(message, fixed and f"{name}: {fixed}", swapped)
    elif READY_NAME.match(body):
        error = LineError(f"この書き方は読めません。{FORMS}",
                          f"{name}: 学習済みのモデル {body}")
    else:
        error = LineError(f"この書き方は読めません。{FORMS}")

    return error


def unread_list(name: str, body: str) -> LineError:
    """
    並べた数を読めない行の, 直す所を作る関数

    Parameters
    ----------
    name: str
        名前
    body: str
        区切りの後. 例: [1 2 3], np.array([1, 2]), [[1, 2], [3]]

    Returns
    ----------
    error: LineError
        直す所の文と, 言い切れるときだけ直した例
    """
    # NumPy などの書き方の中の, 並べた数だけを取り出す
    inner = re.fullmatch(
        r"[\w.]*\((\[.*\])(?:\s*,\s*\w+\s*=\s*[\w.]+)*\)|(.*)", body
    )
    fixed = re.sub(r"(?<=[\d.])\s+(?=[-\d.])", ", ",
                   inner.group(1) or inner.group(2))
    error = LineError(
        (bracket_hint(body) or "この書き方は読めません。")
        + "並べた数は「A: 1, 2, 3」、表は「A: [[1, 2], [3, 4]]」のように、行ご"
        "との数をそろえて書きます。",
        "" if listed_numbers(fixed) is None else f"{name}: {fixed}",
        ("np", "numpy", "torch", "array", "tensor", "dtype", "float", "int")
    )

    return error


def plain_numbers(body: str) -> Any:
    """
    数だけを書いた行の値を読む関数

    Parameters
    ----------
    body: str
        区切りの後. 例: 0.1, 1/50, 3, 4, 5, [[1, 2], [3, 4]]

    Returns
    ----------
    numbers: Any
        数か, 数の並び (どちらにも読めなければ None)
    """
    numbers: Any = number_of(body)
    if numbers is None:
        numbers = listed_numbers(body)

    return numbers


def listed_numbers(body: str) -> Optional[list]:
    """
    並べた数を読む関数

    Parameters
    ----------
    body: str
        「3, 4, 5」か「[[1, 2], [3, 4]]」

    Returns
    ----------
    numbers: Optional[list]
        数の並び (数でないものを含むか, 行の長さがそろわなければ None)
    """
    text = body if body.startswith("[") else f"[{body}]"
    pieces = split_outside(text[1:-1], ",") if text.endswith("]") else []
    numbers: list = []
    for piece in pieces:
        item: Any = (listed_numbers(piece) if piece.startswith("[")
                     else number_of(piece))
        if item is None:
            return None
        numbers.append(item)
    lengths = {len(item) if isinstance(item, list) else -1
               for item in numbers}
    found = numbers if len(lengths) == 1 else None

    return found


def starts_of(body: str) -> Optional[int]:
    """
    求める値の行から, 始めの値を何通り試すかを読む関数

    Parameters
    ----------
    body: str
        「求める」の後. 例: 32, 複素数, 始め 16 通り

    Returns
    ----------
    count: Optional[int]
        試す数 (書いていなければ None)

    Raises
    ----------
    LineError
        数が 0 の場合と, 2 つ以上書いた場合
    """
    counts = [int(next(filter(None, found.groups())))
              for piece in split_outside(body, ",")
              if (found := STARTS_PIECE.fullmatch(piece))]
    if len(counts) > 1 or 0 in counts:
        raise LineError("始めの値を何通り試すかは、「始め 16 通り」のように、1 "
                        "以上の数で 1 つだけ書いてください。")
    count = counts[0] if counts else None

    return count


def tries_of(body: str) -> Optional[int]:
    """
    求める値の行から, 勾配を使わずに試しながら探すかと, 試す回数を読む関数

    Parameters
    ----------
    body: str
        「求める」の後. 例: 10, -5..5, 試しながら探す 100 万回

    Returns
    ----------
    count: Optional[int]
        試す回数 (「試しながら探す」とだけ書いたら 0, 書いていなければ None)

    Raises
    ----------
    LineError
        使えない回数の場合と, 2 つ以上書いた場合
    """
    found = [match for piece in split_outside(body, ",")
             if (match := TRY_PIECE.fullmatch(piece))]
    if not found:
        return None
    written = [
        (number, unit) for match in found
        for number, unit in (match.groups()[:2], match.groups()[2:])
        if number is not None
    ]
    if len(found) > 1 or len(written) > 1:
        raise LineError("「試しながら探す」と試す回数は、「試しながら探す 100 万"
                        "回」のように、1 つだけ書いてください。")
    count = 0
    for number, unit in written:
        count = round(float(number) * {"万": 10_000, "千": 1_000}.get(unit, 1))
        if not LEAST_TRIES <= count <= MOST_TRIES:
            raise LineError(
                f"試しながら探す回数は、{LEAST_TRIES:,} 回から {MOST_TRIES:,} 回"
                "までで書いてください。始めの値を変えて何通りも試すなら、「始め "
                "16 通り」と書きます。"
            )

    return count


def unknown_of(
    name: str, body: str, numbers: Mapping[str, Any],
    kinds: Mapping[str, list[str]]
) -> dict:
    """
    求める値の, 形と範囲と種類を読む関数

    Parameters
    ----------
    name: str
        名前
    body: str
        「求める」の後. 例: 8 x 2, -3..3
    numbers: Mapping[str, Any]
        範囲の端に書ける名前から, その数
    kinds: Mapping[str, list[str]]
        式で使える名前から, 種類の並び (番号を付けた文字の列でなければ空)

    Returns
    ----------
    unknown: dict
        shape (個数を書かなければ [] で, 1 つの数) と, low, high, start,
        complex, log, integer, binary, order (並べるものの数), choice (選べ
        るものの数), names (order と choice の番号が指すものの名前), rows,
        columns (結果の表の行と列の名前), each (データの 1 件ごとに求めるな
        ら True. shape は 1 件分の形)

    Raises
    ----------
    LineError
        読めない項目がある場合と, 組み合わせられない場合
    """
    pieces = split_outside(body, ",") if body else []

    # 名前の並びの読み方が変わるので, 件ごとの値かは順を問わずに先に決める
    unknown: dict = {"each": True} if any(map(EACH.match, pieces)) else {}
    labels: dict[str, str] = {}
    held: dict[int, list[str]] = {}
    sized = 0
    for index, piece in enumerate(pieces):
        if STARTS_PIECE.fullmatch(piece) or TRY_PIECE.fullmatch(piece):
            continue
        inner = piece[repeated.end():] if (
            repeated := EACH.match(piece)
        ) else piece
        counted, named = counted_piece(inner, kinds)
        held |= named
        first = None if named else re.fullmatch(
            r"(?:始め|初め|最初|はじめ)(?:は|の値は)?\s*(.+)", piece
        )
        if first:
            unknown["start"] = number_or_formula(first.group(1))
            continue
        piece = inner
        numbered = numbered_piece(name, body, piece)
        if numbered:
            key, count, pointed = numbered
            unknown.update({key: count, **({"names": pointed} if pointed
                                           else {})})
            continue
        # 付けた名前の中の語 (整数の列 など) は, 種類とは読まない
        before, listed, after = re.fullmatch(
            r"([^\[]*)(\[.*\])?(.*)", counted
        ).groups()
        rest = EITHER.sub("0/1", f"{before}[]{after}" if listed else counted)
        for word, key in KINDS:
            if word in rest:
                unknown[key] = True
                rest = rest.replace(word, "", 1).strip()
        rest = rest.replace("[]", listed, 1) if listed else rest
        shape = shape_of(rest.removesuffix("個"))
        limits = range_of(rest, numbers)
        ends = re.fullmatch(r"(.+?)\s*(以上|以下)", rest)
        end = end_of(ends.group(1), numbers) if ends else None
        sides = [] if limits or end is not None else named_sides(name, rest)
        if sides and "shape" in unknown:
            raise second_names(name, pieces, piece, len(sides))
        if sides and "each" in unknown:
            # 結果の表は 1 行が 1 件なので, 名前は列にだけ付けられる
            if any(side[0] for side in sides[:-1]):
                raise LineError(
                    "「件ごと」の値で名前を付けられるのは、結果の表の列になる最"
                    f"後の並びだけです。例: 「{name}: 求める 件ごと x [横, 縦]"
                    "」。"
                )
            unknown.update(shape=[len(side) for side in sides],
                           columns=sides[-1])
        elif sides:
            unknown.update(labeled_shape(name, sides))
            sized = index
        elif shape and "shape" not in unknown:
            unknown["shape"] = shape
            sized = index
        elif shape:
            raise split_sizes(name, pieces, sized)
        elif limits:
            unknown["low"], unknown["high"] = limits
            labels = dict(zip(("low", "high"), written_ends(rest)))
        elif end is not None:
            key = "low" if ends.group(2) == "以上" else "high"
            unknown[key], labels[key] = end, ends.group(1)
        elif rest:
            value, unit = split_unit(piece)
            right = plain_piece(value) or (value if unit else "")
            way = kind_hint(name, rest, kinds) or next((
                text for words, text in SEARCH_WAYS if re.search(words, rest)
            ), "")
            if way:
                raise LineError(f"「{piece}」を読めません。{way}")
            raise LineError(
                f"「{piece}」を読めません。形 (8 x 2 か、名前を並べた [東, 西]"
                " x 2)、範囲 (-3..3、0 以上)、始めの値 (始め 0、何通りも試すな"
                "ら 始め 16 通り)、種類 (整数、0/1、順列 8、3 択、複素数、対数)"
                "、探し方 (試しながら探す) を、「,」で区切って書いてください。範"
                "囲の下と上には、数か、数だけを書いた行の名前を書けます。",
                f"{name}: 求める {body.replace(piece, right)}"
                + (f"  # {unit}" if unit else "") if right else "",
                ("行", "列", "inf", *written_words(unit))
            )
    unknown |= kind_labels(unknown, held)
    unknown = settled_unknown(unknown)
    check_ends(name, body, unknown, labels)

    return unknown


def split_sizes(name: str, pieces: list[str], sized: int) -> LineError:
    """
    「,」で分けて書いた大きさを「x」でつなぐように伝える, エラーを作る関数

    同じ欄の normal(40, 2) は大きさを「,」で並べるので, 求める値も同じように書か
    れることがある

    Parameters
    ----------
    name: str
        名前
    pieces: list[str]
        「求める」の後を「,」で分けた項目. 例: 40, 2, 0..1
    sized: int
        初めに大きさを読んだ項目の番号

    Returns
    ----------
    error: LineError
        エラー (直した行には, 範囲や始めの値を変えずに残す)
    """
    rest = pieces[sized + 1:]
    joined = " x ".join([pieces[sized], *filter(shape_of, rest)])
    kept = [piece for piece in rest if not shape_of(piece)]
    error = LineError(
        "求める値の大きさは、「,」ではなく「x」でつないで書きます。「,」の後には、"
        "範囲 (0..1) や始めの値 (始め 0) などを書きます。",
        f"{name}: 求める {', '.join([*pieces[:sized], joined, *kept])}"
    )

    return error


def countable(kinds: Mapping[str, list[str]]) -> list[str]:
    """
    「材質ごと」のように書いて, 種類の数だけ求められる列の名前を返す関数

    Parameters
    ----------
    kinds: Mapping[str, list[str]]
        式で使える名前から, 種類の並び (番号を付けた文字の列でなければ空)

    Returns
    ----------
    usable: list[str]
        番号を付けた文字の列の名前 (「件ごと」は, データの 1 件ごとと読むので,
        件, 行, 枚 という名前の列は除く)
    """
    usable = [name for name, names in kinds.items()
              if names and not EACH.fullmatch(f"{name}ごと")]

    return usable


def counted_piece(
    piece: str, kinds: Mapping[str, list[str]]
) -> tuple[str, dict[int, list[str]]]:
    """
    求める値の形の中の「材質ごと」を, 種類の数に替える関数

    Parameters
    ----------
    piece: str
        項目. 例: 材質ごと x 8, [横, 縦] x 材質ごと, -3..3
    kinds: Mapping[str, list[str]]
        式で使える名前から, 種類の並び (番号を付けた文字の列でなければ空)

    Returns
    ----------
    counted: tuple[str, dict[int, list[str]]]
        種類の数に替えた項目 (例: 4 x 8) と, 軸の番号から, 種類の並び
    """
    # 長い名前から探す (「産地の店」を「店」とは読まない). 8x店ごと の x は区切り
    usable = sorted(countable(kinds), key=len, reverse=True)
    pattern = re.compile(
        rf"(?:(?<!\w)|(?<=\d[x×*])|(?<=ごと))"
        rf"({'|'.join(map(re.escape, usable))}){PER_KIND}\s*"
    )
    counted, held, start = "", {}, 0
    for found in pattern.finditer(piece) if usable else ():
        counted += piece[start:found.start()]
        start = found.end()
        if counted.count("[") > counted.count("]"):
            # 並べた名前の中の語
            counted += found.group()
            continue
        names = kinds[found.group(1)]
        held[len(split_outside(counted, "x×*")) - 1] = names

        # 「材質ごと 8」「店ごと 商品ごと」は, 間の x を省いた書き方
        joined = start == len(piece) or piece[start] in "x×*個,"
        counted += f"{len(names)}{' ' if joined else ' x '}"
    counted = (counted + piece[start:]).strip()

    return counted, held


def kind_labels(
    unknown: Mapping[str, Any], sides: Mapping[int, list[str]]
) -> dict[str, list[str]]:
    """
    種類ごとに求める値の, 結果の表の行と列に付ける種類の名前を返す関数

    Parameters
    ----------
    unknown: Mapping[str, Any]
        求める値 (shape のあるもの)
    sides: Mapping[int, list[str]]
        軸の番号から, 種類の並び

    Returns
    ----------
    labels: dict[str, list[str]]
        rows (1 つ目の軸の名前) と columns (2 つ目で最後の軸の名前) のうち, 書い
        た人が付けていないもの
    """
    last = len(unknown.get("shape") or []) - 1
    places = {last: "columns"} if "each" in unknown else {0: "rows"} | (
        {1: "columns"} if last == 1 and "order" not in unknown else {}
    )
    labels = {places[axis]: names for axis, names in sides.items()
              if axis in places and places[axis] not in unknown}

    return labels


def kind_hint(name: str, text: str, kinds: Mapping[str, list[str]]) -> str:
    """
    種類ごとに求めるつもりで書いた, 読めない項目の直し方を返す関数

    Parameters
    ----------
    name: str
        求める値の名前
    text: str
        読めなかった項目. 例: 番号ごと, 素材ごと x 8
    kinds: Mapping[str, list[str]]
        式で使える名前から, 種類の並び (番号を付けた文字の列でなければ空)

    Returns
    ----------
    hint: str
        直し方の文 (「ごと」も列の名前も書いていないか, 使える列が無ければ空)
    """
    plain = next((item for item, names in kinds.items() if not names
                  and re.search(rf"(?<!\w){re.escape(item)}{PER_KIND}", text)),
                 "")
    usable, hint = countable(kinds), ""
    if plain:
        hint = (
            f"{plain} には種類ごとの番号が付いていないので、種類の数が分かりませ"
            "ん。番号を付けるのは、同じ言葉が何度も出てくる文字の列だけです。0 "
            f"から始まる整数の列なら、「{name}: 求める 4」のように、種類の数を"
            f"書いてください。データの 1 件ごとに求めるなら、「{name}: 求める 件"
            "ごと」と書きます。"
        )
    elif usable and (text in usable or re.search(PER_KIND, text)):
        shown = text if text in usable else usable[0]
        hint = (
            f"種類ごとに求めるなら、「{name}: 求める {shown}ごと」のように、文字の"
            f"列の名前を書きます (使える列: {'、'.join(usable)})。デー"
            f"タの 1 件ごとに求めるなら、「{name}: 求める 件ごと 16」のように、"
            "「件ごと」の後に 1 件分の形を書きます。"
        )

    return hint


def numbered_kind(text: str) -> Optional[tuple[str, int]]:
    """
    順番か選択の書き方から, 種類と数を読む関数

    Parameters
    ----------
    text: str
        例: 順列 8, 3 択, 6 か所の順番

    Returns
    ----------
    found: Optional[tuple[str, int]]
        order か choice と, その数 (どちらでもなければ None)
    """
    found = next((
        (key, int(next(filter(None, sized.groups()))))
        for key, form in (("order", ORDERED), ("choice", CHOSEN))
        if (sized := form.fullmatch(text))
    ), None)

    return found


def numbered_piece(
    name: str, body: str, piece: str
) -> Optional[tuple[str, int, list[str]]]:
    """
    順番か選択の項目から, 種類と数と, 番号が指すものの名前を読む関数

    Parameters
    ----------
    name: str
        求める値の名前
    body: str
        「求める」の後 (直した行の例に使う)
    piece: str
        項目. 例: 順列 8, 順列 [倉庫, 駅, 港], 3 択 [佐藤, 鈴木, 田中]

    Returns
    ----------
    found: Optional[tuple[str, int, list[str]]]
        order か choice と, その数と, 番号 0 からの名前 (数だけを書いたら空).
        順番でも選択でもなければ None

    Raises
    ----------
    LineError
        名前として読めないものを並べた場合と, 数と名前の数が違う場合
    """
    named = NAMED_LIST.fullmatch(piece)
    if named is None:
        sized = numbered_kind(piece)
        return None if sized is None else (*sized, [])
    head, listed, tail = map(str.strip, named.groups())
    count = len(split_outside(listed[1:-1], ","))
    written = numbered_kind(f"{head} {tail.removeprefix('の')}".strip())
    found = written or numbered_kind(
        f"{head} {count}" if head else f"{count} 個{tail}"
    )
    if found is None:
        return None
    key, size = found
    word, act, example = (
        ("順列", "並べる", "[倉庫, 駅, 港]") if key == "order"
        else ("選択", "選ぶ", "[佐藤, 鈴木, 田中]")
    )
    if listed_numbers(listed) is not None:
        # 数の並びは, 個数か, 選ぶ値そのもののつもりで書いたもの
        plain = f"{word} {listed[1:-1].strip() if count == 1 else count}"
        raise LineError(
            f"数は、[ ] を付けずに「{plain}」と書いてください。"
            if count == 1 else
            f"「{listed}」は数なので、名前としては読めません。{act}値が数なら、"
            f"「候補: {listed[1:-1].strip()}」の行を足し、この行には「{plain}」"
            f"と書いて、式では 候補[{name}] と書いてください。部屋の番号のように"
            "数が名前なら、「101 号室」のように、数でない語を足してください。",
            f"{name}: 求める {body.replace(piece, plain)}" if count == 1 else ""
        )
    labels = side_labels(listed, f"{word} {example}")
    if count < 2:
        raise LineError(
            f"「{listed}」には、名前が 1 つしかありません。{act}ものの名前を、番"
            f"号 0 から順に全て並べてください。例: 「{word} {example}」。入れた表"
            "にある名前も、表の行の順に並べて書きます。"
        )
    if written and size != count:
        raise LineError(
            f"数は {size:,} ですが、名前は {count:,} 個あります。番号 0 から順に"
            f"、{size:,} 個の名前を並べるか、数を消して「{word} {listed}」と書い"
            "てください。"
        )

    return key, size, labels


def second_names(
    name: str, pieces: list[str], piece: str, axes: int
) -> LineError:
    """
    求める値の個数を書いた後に, もう 1 つ並べた名前の, 直す所を作る関数

    Parameters
    ----------
    name: str
        求める値の名前
    pieces: list[str]
        「求める」の後を「,」で区切ったもの
    piece: str
        後に書いた名前の並び. 例: [佐藤, 鈴木, 田中]
    axes: int
        並びの数 ([東, 西] x [朝, 夜] なら 2)

    Returns
    ----------
    error: LineError
        直す所の文と, 言い切れるときだけ直した例
    """
    message = (
        "行や列の名前は、数の代わりに書きます。行と列は「x」でつないでください"
        f"。例: 「{name}: 求める {NAMED_EXAMPLE}」。"
    )
    fixed, count = "", len(split_outside(piece[1:-1], ","))
    sized = next((item for item in pieces if numbered_kind(item)), "")
    kind, size = numbered_kind(sized) or ("choice", 0)
    if axes == 1 and size == count:
        word = "順列" if kind == "order" else "選択"
        rest = [f"{word} {piece}" if item == sized else item
                for item in pieces if item != piece]
        message = "番号が指すものの名前は、数の代わりに並べます。"
        fixed = f"{name}: 求める {', '.join(rest)}"
    elif axes == 1 and not sized and len(pieces) == 2 and count > 1:
        message += (
            f"{count} つの中から 1 つずつ選ぶなら、「{name}: 求める {pieces[0]}"
            f", 選択 {piece}」と書きます。"
        )
    error = LineError(message, fixed, written_words(sized))

    return error


def check_ends(
    name: str, body: str, unknown: dict, labels: Mapping[str, str]
) -> None:
    """
    範囲の端に並べた数の, 個数と大小を確かめる関数

    Parameters
    ----------
    name: str
        求める値の名前
    body: str
        「求める」の後
    unknown: dict
        求める値の設定
    labels: Mapping[str, str]
        low と high から, 書いた端の文

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        個数が合わない場合と, 下限が上限より小さくない所がある場合
    """
    shape = unknown.get("shape", [])
    listed = [key for key in labels if isinstance(unknown.get(key), list)]
    for key in listed:
        end, count = unknown[key], len(unknown[key])
        if is_fitting(end, shape):
            continue
        if not shape:
            # 並べた数は 1 件分の範囲で, 件ごとに範囲を変えることはできない
            pieces, each = split_outside(body, ","), "each" in unknown
            rest = ", ".join(filter(None, (
                EACH.sub("", piece, count=1) for piece in pieces
            ))) if each else body
            heads = " ".join(found.group() for found in map(EACH.match, pieces)
                             if found)
            raise LineError(
                f"範囲の端に書いた「{labels[key]}」は並べた数なので、" + (
                    "1 件に求める値の個数も書いてください。範囲は、どの件でも"
                    "同じです。" if each else
                    "求める値の個数も書いてください。"
                ), f"{name}: 求める {'件ごと ' * each}{count}, {rest}"
                if is_fitting(end, [count]) else "", written_words(heads)
            )
        raise LineError(misfit_text(name, labels[key], end, shape))
    crossed = crossed_text(
        "..".join(labels.values()), unknown["low"], unknown["high"]
    ) if listed and len(labels) == 2 else ""
    if crossed:
        raise LineError(crossed)


def named_sides(name: str, text: str) -> list[list[str]]:
    """
    求める値の形のうち, 名前を並べて書いたものを読む関数

    Parameters
    ----------
    name: str
        求める値の名前
    text: str
        形. 例: [旋盤, 炉] x [横, 縦], 24 x [1 号機, 2 号機]

    Returns
    ----------
    sides: list[list[str]]
        軸ごとの名前の並び (数で書いた軸は, その数だけ空の名前を並べる). 名
        前を 1 つも書いていないか, 形として読めなければ空

    Raises
    ----------
    LineError
        空の名前か, 同じ名前がある場合
    """
    pieces = split_outside(text, "x×*")
    listed = [piece.startswith("[") and piece.endswith("]")
              for piece in pieces]
    sizes = [None if named else shape_of(piece.removesuffix("個"))
             for piece, named in zip(pieces, listed)]
    # 数だけを並べた [8, 2] は, 名前ではなく形のつもりで書いたもの
    if not any(listed) or any(
        size is None and not named for size, named in zip(sizes, listed)
    ) or (len(pieces) == 1 and listed_numbers(text) is not None):
        return []
    example = f"{name}: 求める {NAMED_EXAMPLE}"
    sides = [side_labels(piece, example) if named else [""] * size[0]
             for piece, size, named in zip(pieces, sizes, listed)]

    return sides


def side_labels(listed: str, example: str) -> list[str]:
    """
    [ ] の中に並べた名前を読む関数

    Parameters
    ----------
    listed: str
        並べた名前. 例: [旋盤, 炉]
    example: str
        名前が無いときに見せる書き方

    Returns
    ----------
    labels: list[str]
        名前の並び

    Raises
    ----------
    LineError
        空の名前か, 同じ名前がある場合
    """
    labels = [label.strip().strip("'\"「」").strip()
              for label in split_outside(listed[1:-1], ",")]
    if "" in labels:
        raise LineError(
            f"「{listed}」に、空の名前があります。余分な「,」を消してください。"
            if len(labels) > 1 else
            f"「{listed}」に、名前がありません。例: 「{example}」。"
        )
    same = [label for label, count in Counter(labels).items() if count > 1]
    if same:
        raise LineError(
            f"同じ名前が 2 つ以上あります ({'、'.join(same)})。結果の表で見分け"
            "られる名前にしてください。"
        )

    return labels


def labeled_shape(name: str, sides: list[list[str]]) -> dict:
    """
    軸ごとの名前から, 求める値の形と, 結果の表の行と列の名前を作る関数

    結果は 1 つの表になるので, 名前を付けられるのは, 行になる 1 つ目の軸と,
    列になる最後の軸だけ (計算をそろえるために足した長さ 1 の軸は除く)

    Parameters
    ----------
    name: str
        求める値の名前
    sides: list[list[str]]
        軸ごとの名前の並び (数で書いた軸は空の名前)

    Returns
    ----------
    labeled: dict
        shape と, rows, columns (付けたものだけ)

    Raises
    ----------
    LineError
        表の行にも列にもならない軸に名前を付けた場合
    """
    named = [index for index, side in enumerate(sides) if side[0]]
    long = [index for index, side in enumerate(sides)
            if len(side) > 1 or index in named]
    keys = ("rows", "columns") if len(named) == 2 else (
        # 1 つだけなら, 前に数で書いた軸があれば列 (24 x [1 号機, 2 号機])
        ("columns",) if named[0] == len(sides) - 1 and named[0] else ("rows",)
    )
    placed = named == long if len(named) == 2 else len(named) == 1 and (
        named[0] == long[-1 if keys[0] == "columns" else 0]
    )
    if not placed:
        raise LineError(
            "名前を付けられるのは、結果の表の行になる 1 つ目の並びと、列になる"
            "最後の並びだけです。両方に付けるときは、間にほかの並びを書けませ"
            f"ん。例: 「{name}: 求める {NAMED_EXAMPLE}」。"
        )
    labeled = {"shape": [len(side) for side in sides],
               **{key: sides[index] for key, index in zip(keys, named)}}

    return labeled


def plain_piece(piece: str) -> str:
    """
    求める値の形と範囲を, ほかの書き方からこの画面の書き方に直す関数

    Parameters
    ----------
    piece: str
        読めなかった項目. 例: (8, 2), 8 行 2 列, >= 0

    Returns
    ----------
    right: str
        直した項目. 例: 8 x 2, 0 以上 (言い切れなければ空)
    """
    table = re.fullmatch(r"[(\[]\s*(\d+(?:\s*,\s*\d+)*)\s*,?\s*[)\]]|"
                         r"(\d+)\s*行\s*(\d+)\s*列", piece)
    end = re.fullmatch(r"(>=|<=|≥|≤|≧|≦)\s*([-+\d.]+)", piece)
    dashed = re.fullmatch(r"([\d.]+)\s*-\s*([\d.]+)", piece)
    endless = re.fullmatch(r"(-?[\d.]+?)\s*\.\.\s*(?:\+?\s*inf|∞|無限大?)", piece)
    if table:
        right = " x ".join(re.findall(r"\d+", piece))
    elif end:
        side = "以上" if end.group(1) in (">=", "≥", "≧") else "以下"
        right = f"{end.group(2)} {side}"
    elif dashed:
        right = "..".join(dashed.groups())
    elif endless:
        right = f"{endless.group(1)} 以上"
    else:
        right = ""

    return right


def number_or_formula(text: str) -> Any:
    """
    数に読めれば数を, 読めなければ書いた式をそのまま返す関数

    Parameters
    ----------
    text: str
        例: 0, 2*pi, 0.1 * normal(3)

    Returns
    ----------
    value: Any
        数か, 式の文字
    """
    number = number_of(text)
    value = text if number is None else tidy(number)

    return value


def settled_unknown(unknown: dict) -> dict:
    """
    求める値の項目の組み合わせを確かめ, ML-Found の書き方にする関数

    Parameters
    ----------
    unknown: dict
        読んだ項目

    Returns
    ----------
    settled: dict
        ML-Found の unknowns の 1 つ

    Raises
    ----------
    LineError
        足りない項目か, 組み合わせられない項目がある場合
    """
    limited = "low" in unknown and "high" in unknown
    counted = next((key for key in ("order", "choice") if key in unknown), "")
    if counted and (
        unknown[counted] < 2
        or not set(unknown) <= {counted, "names", "shape", "rows", "columns",
                                "each"}
    ):
        word = "順列 12" if counted == "order" else "4 択"
        raise LineError(
            f"{'順列' if counted == 'order' else '選択'}には、2 以上の数か名前の"
            "並びと、いくつ求めるかだけを書けます。例: 「r: 求める "
            f"{word}, 3 個」。"
        )
    # 順列の結果の表は, 1 行が 1 つの並べ替えになる
    if "order" in unknown and "columns" in unknown:
        raise LineError("順列で名前を付けられるのは、並べるものと、いくつ求める"
                        "かの所だけです。例: 「r: 求める 順列 [倉庫, 駅, 港], ["
                        "車 1, 車 2]」。")
    if "log" in unknown and not (
        limited and min(flat_numbers(unknown["low"])) > 0
    ):
        raise LineError("対数の範囲で探すには、0 より大きい下限と、上限が"
                        "必要です。例: 「a: 求める 1e-6..1e-2, 対数」。")
    if "integer" in unknown and not limited:
        raise LineError("整数を求めるには、範囲が必要です。例: 「n: 求める 5,"
                        " 整数, 0..10」。")
    word = next((word for key, word in (("integer", "整数"), ("binary", "0/1"))
                 if key in unknown), "")
    if word and "start" in unknown:
        raise LineError(f"{word} を求めるときは、範囲の全体から探すので、始めの"
                        "値は使いません。「始め」を消してください。")
    if "binary" in unknown and {"low", "high"} & set(unknown):
        raise LineError("0/1 は 0 か 1 だけなので、範囲は書けません。範囲の中の"
                        "整数を求めるなら、「n: 求める 5, 整数, 0..10」と書いて"
                        "ください。")
    if "integer" in unknown:
        ends = flat_numbers(unknown["low"]) + flat_numbers(unknown["high"])
        if any(end != int(end) for end in ends):
            raise LineError("整数の範囲の下と上には、整数を書いてください。例: "
                            "「n: 求める 5, 整数, 0..10」。")
        if max(map(abs, ends)) > MAX_WHOLE:
            raise LineError(
                f"整数の範囲は、-{MAX_WHOLE:,} から {MAX_WHOLE:,} までで書いて"
                "ください。円を千円にするなど、単位を大きくすると収まります。"
            )
    kinds = [word for word, key in KINDS if key in unknown]
    if len(kinds) > 1:
        raise LineError(f"{'と'.join(kinds)}は、一緒に選べません。")
    settled = dict(unknown) if "order" in unknown else {
        "shape": unknown.pop("shape", []), **unknown
    }

    return settled


def model_of(name: str, body: str) -> tuple[dict, dict]:
    """
    モデルの, 受け取るものと出すものと細かい決まりを読む関数

    Parameters
    ----------
    name: str
        モデルの名前
    body: str
        例: モデル x, t -> 1, 幅 128

    Returns
    ----------
    model: dict
        ML-Found の models の 1 つ (inputs, outputs, frozen, follows, rate)
    network: dict
        inputs と outputs (名前から shape と kind の辞書. 受け取るものを
        書かなければ inputs は空で, 式から決める), width, depth, complex,
        periodic, near, weights, copies (同じ形にする相手のモデル. ほかの決ま
        りより優先する)

    Raises
    ----------
    LineError
        読めない項目がある場合
    """
    body = re.sub(r"^モデル\s*[,:]?\s*", "", body).replace("=>", "->")
    left, arrow, right = (part.strip() for part in body.partition("->"))
    model: dict = {}
    network: dict = {}
    outputs, pieces = [], split_outside(right if arrow else left, ",")
    options = [piece for piece in pieces if OPTION.match(piece)]
    if arrow and not pieces[0] or not arrow and len(options) < len(pieces):
        given = left if arrow else ", ".join(
            piece for piece in pieces if piece not in options
        )
        raise LineError(
            "「->」の後に、出すものの大きさがありません。" if arrow else
            "モデルは「受け取るもの -> 出すものの大きさ」の形で書いてくだ"
            "さい。", f"{name}: モデル "
            + ", ".join([arrowed(given), *([] if arrow else options)])
        )
    for piece in pieces:
        usual = plain_option(piece)
        if arrow and usual:
            raise LineError(
                f"「{piece}」を読めません。" + (
                    "格子の端が反対の端につながるモデルには「端がつながる」と書"
                    "きます。" if usual == PERIODIC else
                    "近くのマスだけを見るモデルには、見る広さを「1 マス先まで」"
                    "のように書きます。" if usual.endswith("マス先まで") else
                    "層の数は「深さ」、途中の層の大きさは「幅」で書きます。"
                ),
                f"{name}: モデル {left} -> {right.replace(piece, usual)}",
                written_words(piece)
            )
        port = None if OPTION.match(piece) else port_of(piece)
        if arrow and port is not None and not (model or network):
            outputs.append(port)
        else:
            read_option(piece, model, network)

    # 相手を追いかけるモデルは, 相手と同じ形. 自分の形も書いてあれば, 相手と
    # 同じかを確かめるために読む (compose_follow)
    if "follows" in model:
        network["copies"] = model["follows"]
    if not arrow and "copies" in network:
        return model, network
    if not arrow or not outputs:
        raise LineError(
            "モデルは「受け取るもの -> 出すものの大きさ」の形で書いてくだ"
            "さい。", f"{name}: モデル {left if arrow else 'x, t'} -> "
            + ", ".join(["1", *pieces])
        )
    network["inputs"] = input_ports(name, left, right, model) if left else {}
    network["outputs"] = output_ports(name, left, outputs, model)

    return model, network


def arrowed(given: str) -> str:
    """
    「->」の無いモデルの行に, 矢印を足す関数

    Parameters
    ----------
    given: str
        モデルの後に書いたもの (細かい決まりを除く). 例: x, image 8

    Returns
    ----------
    row: str
        例: x -> 1, image -> 8 (最後が大きさなら, 出すものの大きさ)
    """
    found = None if re.fullmatch(SHAPE, given) else re.fullmatch(
        rf"(.+?)[\s,]+({SHAPE})", given
    )
    sized = found is not None and found.group(1) not in PORT_KINDS
    row = (f"{found.group(1)} -> {found.group(2)}" if sized
           else f"{given or 'x, t'} -> 1")

    return row


def plain_option(text: str) -> str:
    """
    層の数, 幅, 端のつながり, 見る広さを, ほかの言い方からこの画面の書き方に直
    す関数

    Parameters
    ----------
    text: str
        「->」の後の項目. 例: 層 3, width 64, 周期境界, 半径 1

    Returns
    ----------
    option: str
        直した項目. 例: 深さ 3, 幅 64, 端がつながる, 1 マス先まで (この画面の
        書き方と, ほかの項目なら空)
    """
    option = PERIODIC if text != PERIODIC and (
        PERIODIC_WORDS.fullmatch(text)
    ) else ""
    for word, others in OTHER_OPTIONS.items():
        found = re.fullmatch(
            rf"(?:{word}(?=\s*[=:は])|{others})\s*[=:は]?\s*(\d+)", text
        )
        if found:
            option = f"{word} {found.group(1)}"
    near = None if OPTION.match(text) else NEAR_WORDS.fullmatch(text)
    if near:
        count = int(near["near"] or near["far"] or int(near["wide"] or 3) // 2)
        option = f"{max(count, 1)} マス先まで"

    return option


def read_language(name: str, body: str, reading: Reading) -> None:
    """
    文, 会話, 学習済みのモデル, 調整の前のモデルの行を読む関数

    Parameters
    ----------
    name: str
        名前
    body: str
        例: 文 question に続けて answer, 文 資料, 質問 に続けて 答え, 会話
        messages, 会話 prompt に続けて chosen, 学習済みのモデル Qwen/Qwen3-0.6B,
        LoRA 8, policy の調整の前
    reading: Reading
        読んだものを足す先

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        書き方が合わない場合
    """
    text, ready = asked_columns(body), READY_LINE.match(body)
    talk, untuned = TALK_LINE.match(body), UNTUNED_LINE.match(body)
    if text:
        *asked, answer = text
        reading.sequences[name] = {"answer": answer}
        if len(asked) > 1:
            joined = "_".join(asked) + JOINED
            reading.joints[joined] = asked
            asked = [joined]
        if asked:
            reading.sequences[name] = {"prompt": asked[0], "answer": answer}
    elif talk:
        # 前の発言が別の列にある会話は, その列を正解の無い部分として渡す
        front, rest, whole = talk.groups()
        answer = rest or whole
        reading.sequences[name] = {
            **({"prompt": front} if front else {}),
            "answer": answer, "scored": answer + SCORED
        }
    elif ready:
        reading.models[name], reading.networks[name] = ready_model_of(
            name, ready.group(1)
        )
    elif untuned:
        # 相手の行が後にあってもよいように, 突き合わせは全ての行を読んでから
        reading.models[name] = {"of": untuned.group(1)}
        reading.networks[name] = {"of": untuned.group(1)}
    elif body.startswith("文"):
        raise LineError(
            "「文」の後には、問いの列と答えの列を「に続けて」でつないで書きま"
            "す。問いに 2 つ以上の列を使うなら、「文 資料, 質問 に続けて 答え」"
            "のように、違う列を「, 」で並べます。答えを書かせず、文の続きだけを"
            "学ぶなら、列を 1 つだけ書きます (例: 文 text)。",
            f"{name}: 文 question に続けて answer"
        )
    elif body.startswith("会話"):
        raise LineError(
            "「会話」の後には、user と assistant の発言の並びが入った列を書きま"
            "す。途中までの発言が別の列に入っているなら、「会話 prompt に続けて "
            "chosen」のように、2 つの列を「に続けて」でつなぎます。",
            f"{name}: 会話 messages"
        )
    else:
        raise LineError(
            "どのモデルの調整の前かがありません。", f"{name}: policy の調整の前"
        )


def asked_columns(body: str) -> list[str]:
    """
    「文」の行から, 問いの列と答えの列の名前を取り出す関数

    Parameters
    ----------
    body: str
        例: 文 question に続けて answer, 文 資料, 質問 に続けて 答え, 文 text

    Returns
    ----------
    columns: list[str]
        問いの列の名前 (つなぐ順) と, 最後に答えの列の名前. 列を 1 つだけ書いて
        あれば, その列だけ (「文」の行でないか, 書き方が合わなければ空)
    """
    found = TEXT_LINE.match(body)
    if not found:
        return []

    # 「資料 に続けて 質問 に続けて 答え」と書いても, 同じ意味に読む
    *asked, answer = found[1].split(TEXT_FOLLOWED)
    columns = [name.strip() for part in asked
               for name in TEXT_BREAK.split(part)]
    if len(set(columns)) < len(columns) or not all(
        re.fullmatch(NAME, name) for name in (*columns, answer.strip())
    ):
        return []

    return [*columns, answer.strip()]


def ready_model_of(name: str, body: str) -> tuple[dict, dict]:
    """
    学習済みのモデルの, 名前と学習の決まりを読む関数

    Parameters
    ----------
    name: str
        モデルの名前
    body: str
        「学習済みのモデル」の後. 例: Qwen/Qwen2.5-0.5B-Instruct, LoRA 8

    Returns
    ----------
    model: dict
        ML-Found の models の 1 つ (学習するなら checkpointing と, 書いてあ
        れば lora. 学習しないなら frozen)
    network: dict
        pretrained (Hugging Face の名前か, フォルダの場所) と, 「全体」と書いて
        あれば whole, 層の番号を書いてあれば layer, VAE の使い方を書いてあれば
        part (encoder か decoder). 言語モデル, 画像のモデル, 音のモデル, VAE の
        どれかは, データを見てから決める (compose_public.settle_ready)

    Raises
    ----------
    LineError
        名前が無い場合と, 名前の後に「, 」が無い場合, 読めない項目がある場合
    """
    place, *options = split_outside(body, ",")
    place = place.removeprefix("https://huggingface.co/")
    if not place or re.fullmatch(READY_OPTION, place, re.IGNORECASE):
        raise LineError(
            "学習済みのモデルの名前がありません。Hugging Face の名前か、重みを置い"
            "たフォルダの場所を書いてください。", f"{name}: 学習済みのモデル "
            + ", ".join(["Qwen/Qwen2.5-0.5B-Instruct",
                         *filter(None, [place, *options])])
        )
    # 「, 」が抜けると, 学習の決まりまでモデルの名前として読み, 全ての重みを学
    # 習してしまう
    joined = re.fullmatch(rf"(.*\S)\s+({READY_OPTION})", place, re.IGNORECASE)
    if joined:
        raise LineError(
            f"「{joined.group(2)}」の前に「, 」がないので、モデルの名前の続きと"
            "して読まれます。", f"{name}: 学習済みのモデル "
            + ", ".join([*joined.groups(), *options])
        )
    model: dict = {}
    network: dict = {"pretrained": place}
    for text in options:
        tuned = re.fullmatch(r"LoRA\s*(\d*)", text, re.IGNORECASE)
        if tuned and int(tuned.group(1) or LORA_RANK):
            model["lora"] = int(tuned.group(1) or LORA_RANK)
        elif text == "固定":
            model["frozen"] = True
        elif text == "全体":
            network["whole"] = True
        elif text.lower() in ("encoder", "decoder"):
            network["part"] = text.lower()
        elif re.fullmatch(READY_LAYER, text, re.IGNORECASE):
            network["layer"] = int(re.sub(r"\D", "", text))
        elif re.match(r"(?:層|layer)(?![^\W\d_])", text, re.IGNORECASE):
            raise LineError(
                f"「{text}」を読めません。層の番号には、0 以上の整数を書いてくだ"
                "さい。最後の層を使うなら、何も書かないでください。",
                f"{name}: 学習済みのモデル {place}, 層 6"
            )
        else:
            raise LineError(
                f"「{text}」を読めません。学習済みのモデルの名前の後に書けるのは、"
                "LoRA 8 (数は rank)、固定、全体 (画像と音のモデルで、1 件に 1 "
                "本の特徴)、層 6 (画像、音、文のモデルで、6 番目の層の特徴)、en"
                "coder と decoder (VAE で、画像を潜在表現に移す側と、画像に戻す"
                "側) です。何も書かなければ、言語モデルは全ての重みを学習し、画"
                "像、音、文のモデルは固定して、最後の層の特徴を使います。",
                f"{name}: 学習済みのモデル {place}, LoRA 8"
            )
    if "lora" in model and "frozen" in model:
        raise LineError(
            "LoRA は学習するモデルに付けるものなので、「固定」と一緒には書けま"
            "せん。", f"{name}: 学習済みのモデル {place}, LoRA {model['lora']}"
        )
    # 学習するモデルは, 途中の計算を捨ててメモリを減らす (長い文ほど効く)
    if "frozen" not in model:
        model["checkpointing"] = True

    return model, network


def port_of(text: str) -> Optional[dict]:
    """
    受け取るものか出すもの 1 つを読む関数

    Parameters
    ----------
    text: str
        例: x, 3 x 64 x 64, recon 3 x 64 x 64, 点の集まり 100 x 3,
        複素数 波形 1 x 64, image と同じ, 速度 は 2, mean: 2, 圧力 (1),
        (3 x 64)

    Returns
    ----------
    port: Optional[dict]
        name, shape, kind, complex, like (同じ形にする相手) のうち書いた
        もの (読めなければ None)
    """
    alike = re.fullmatch(
        rf"(?:({NAME})\s*は\s*)?({NAME})\s*と同じ(?:形|大きさ)?", text
    )
    if alike:
        port = {"name": alike.group(1), "like": alike.group(2)}
        port = {key: value for key, value in port.items() if value}
        return port
    sized = SIZED.fullmatch(text)
    if sized:
        text = " ".join(filter(None, sized.groups()))
    kinds = "|".join(PORT_KINDS)
    found = re.fullmatch(
        rf"(?:(複素数)(?:の|(?=[\s\d]))\s*)?(?:({kinds})(?=[\s\d])\s*)?"
        rf"({NAME})?\s*({SHAPE})?", text
    )
    if found is None or not text:
        return None
    imaginary, kind, name, size = found.groups()
    shape = shape_of(size) if size else None
    if size and shape is None:
        return None
    port = {
        "name": name, "shape": shape,
        "kind": PORT_KINDS[kind] if kind else None,
        "complex": bool(imaginary)
    }
    port = {key: value for key, value in port.items() if value}

    return port


def read_option(text: str, model: dict, network: dict) -> None:
    """
    モデルの細かい決まり 1 つを読む関数

    Parameters
    ----------
    text: str
        例: 幅 128, 深さ 4, 複素数, 固定, online を 0.01 で追う
    model: dict
        ML-Found の models の 1 つ (足す先)
    network: dict
        モデルの形の決まり (足す先)

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        読めない場合
    """
    sized = re.fullmatch(r"(幅|深さ)\s*(\d+)", text)
    followed = re.fullmatch(
        rf"({NAME})\s*を\s*(?:([\d.eE+-]+)\s*(?:で|ずつ)\s*)?追う", text
    )
    rate = number_of(followed.group(2) or "0.01") if followed else None
    viewed = re.fullmatch(r"(\d+)\s*マス先まで", text)
    if sized and int(sized.group(2)):
        network["width" if sized.group(1) == "幅" else "depth"] = int(
            sized.group(2)
        )
    elif text == "複素数":
        network["complex"] = True
    elif text == "固定":
        model["frozen"] = True
    elif text == "端がつながる":
        network["periodic"] = True
    elif viewed and int(viewed.group(1)):
        network["near"] = int(viewed.group(1))
    elif re.match(r"重み\s", text):
        network["weights"] = text[2:].strip()
    elif followed and rate is not None and 0 < rate <= 1:
        model["follows"], model["rate"] = followed.group(1), rate
    else:
        raise LineError(
            f"「{text}」を読めません。出すものの大きさ (1、3 x 64 x 64) の後"
            "に書けるのは、幅 128、深さ 4、複素数、固定、端がつながる、"
            "1 マス先まで、重み weights.pth、online を 0.01 で追う、です。例: "
            "「f: モデル x, t -> 1, 幅 128」。"
        )


def input_ports(name: str, left: str, right: str, model: dict) -> dict:
    """
    モデルが受け取るものを, 定義の入力の名前ごとにまとめる関数

    Parameters
    ----------
    name: str
        モデルの名前
    left: str
        「->」の左
    right: str
        「->」の右 (直した例に使う)
    model: dict
        ML-Found の models の 1 つ (名前で書いてあれば inputs を足す)

    Returns
    ----------
    ports: dict
        定義の入力の名前から, source (書いた名前), shape, kind

    Raises
    ----------
    LineError
        読めないものがある場合と, 名前と大きさだけのものが混ざる場合
    """
    inner = re.fullmatch(r"\((.*)\)", left)
    pieces = split_outside(inner.group(1) if inner else left, ",")
    ports, named = {}, []
    for index, piece in enumerate(pieces):
        port = port_of(piece)
        if port is None or "like" in port:
            # 「ネットワーク x」「model x」のように, 前に語を付けた行. 「3x」の
            # ように読めない物を除いた例は, 受け取るものを黙って減らす
            called = re.match(rf"({MODEL_WORDS})\s+(.+)", left)
            raise LineError(
                f"受け取るもの「{piece}」を読めません。名前 (x) か、大きさ "
                "(16、3 x 64 x 64) で書いてください。",
                f"{name}: モデル {called.group(2)} -> {right}"
                if called else "", (called.group(1),) if called else ()
            )
        source = port.pop("name", None)
        named.append(source)
        key = source if source and is_port_name(source) else (
            f"in{index + 1}"
        )
        ports[key] = {**({"source": source} if source else {}), **port}
    if None in named and set(named) != {None}:
        raise LineError(
            "受け取るものは、全て名前で書くか、全て大きさで書いてください。例"
            ": 「f: モデル x, t -> 1」、「f: モデル (3, 1) -> 1」。"
        )
    if None not in named:
        model["inputs"] = named

    return ports


def output_ports(
    name: str, left: str, outputs: list[dict], model: dict
) -> dict:
    """
    モデルが出すものを, 定義の出力の名前ごとにまとめる関数

    Parameters
    ----------
    name: str
        モデルの名前
    left: str
        「->」の左 (直した例に使う)
    outputs: list[dict]
        読んだ出すもの
    model: dict
        ML-Found の models の 1 つ (名前の付いた出力があれば outputs を足す)

    Returns
    ----------
    ports: dict
        定義の出力の名前から, shape, kind, like. 書いた名前が定義に使えなけれ
        ば out1, out2 のように番号の名前にする (式では, 書いた名前を使う)

    Raises
    ----------
    LineError
        名前か大きさが足りない場合
    """
    names = [port.get("name") for port in outputs]
    for port in outputs:
        if "shape" not in port and "like" not in port:
            raise LineError(
                f"出すもの {port['name']} の大きさがありません。大きさは「"
                f"{port['name']} 8」のように名前の後に、受け取るものなどと同じ"
                f"大きさなら「{port['name']} と同じ」と書いてください。",
                f"{name}: モデル {left} -> {port['name']} と同じ"
                if port["name"] in split_outside(left, ",") else ""
            )
    if len(outputs) > 1 and None in names:
        raise LineError(
            "2 つ以上のものを出すモデルでは、出すもの 1 つずつに名前を付けて"
            "ください。例: 「f: モデル x -> 平均 8, 広さ 8」。式では、平均 か "
            "f(x)[0] のように使います。"
        )
    for source in names:
        if source is not None and names.count(source) > 1:
            raise LineError(
                f"出すものに「{source}」という名前を 2 回使っています。1 つずつ"
                "違う名前にしてください。"
            )
    if names != [None]:
        model["outputs"] = names
    free = (key for key in map("out{}".format, itertools.count(1))
            if key not in names)
    ports = {
        "out" if source is None
        else source if is_port_name(source) else next(free): {
            key: value for key, value in port.items() if key != "name"
        } for source, port in zip(names, outputs)
    }

    return ports


def is_port_name(name: str) -> bool:
    """
    ML-ModelControl の定義の入力と出力に使える名前かを返す関数

    Parameters
    ----------
    name: str
        書いた名前

    Returns
    ----------
    usable: bool
        英数字と _ だけで, Python の言葉や書き出したコードの名前と重ならなけれ
        ば True
    """
    usable = PORT_NAME.match(name) is not None and (
        not keyword.iskeyword(name) and name not in EXPORT_NAMES
    )

    return usable


def add_state(name: str, count: str, body: str, reading: Reading) -> None:
    """
    繰り返しの 1 行を読む関数

    回数と, 回数の後に括弧で書いた呼び名が同じ行は, 同時に進む

    Parameters
    ----------
    name: str
        状態の名前
    count: str
        回数 (整数か, 決まっている値の名前)
    body: str
        「回」の後. 例: 始め x0, 次 pos + dt * vel
    reading: Reading
        読んだものを足す先

    Returns
    ----------
    None

    Raises
    ----------
    LineError
        回数が正の整数でない場合と, 始めの値か次の値が無い場合
    """
    steps = number_of(str(reading.constants.get(count, count)))
    digits = re.search(r"[1-9]\d*", count)
    if steps is None or steps != int(steps) or steps < 1:
        raise LineError(
            f"繰り返す回数「{count}」が、正の整数ではありません。回数に名前を"
            "使うときは、この行より前に、その名前の整数を書いてください。",
            f"{name}: {digits.group() if digits else 100} 回, "
            + body.lstrip(", "), written_words(count)
        )
    found = re.fullmatch(
        r"(?:\((.*?)\)\s*)?,?\s*(?:始め|初め|最初|はじめ)(?:は|の値は)?"
        r"\s*(.+?)\s*,\s*(?:次|つぎ)(?:は|の値は)?\s*(.+)", body
    )
    if found is None:
        raise LineError(
            "繰り返しには、始めの値と、1 回進めた次の値を書いてください。",
            f"{name}: {count} 回, {whole_steps(name, body)}"
        )
    label, start, following = found.groups()
    key = label or f"{int(steps)} 回"
    loop = reading.loops.setdefault(key, {"steps": int(steps), "state": {}})
    if loop["steps"] != steps:
        raise LineError(
            f"繰り返し「{key}」の回数が、前の行 ({loop['steps']} 回) と違い"
            "ます。同時に進めるなら、回数をそろえてください。"
        )
    loop["state"][name] = {"start": start, "next": following}


def whole_steps(name: str, body: str) -> str:
    """
    繰り返しの始めの値と次の値のうち, 足りないものと印を補う関数

    書いてある値は残す. 「次」の印だけを忘れた式に別の次の値を足すと, 写した
    ときに違う計算になる

    Parameters
    ----------
    name: str
        状態の名前
    body: str
        「回」の後. 例: 始め 0, pos + dt * vel

    Returns
    ----------
    steps: str
        例: 始め 0, 次 pos + dt * vel (補えなければ空)
    """
    words = {"始め": r"(?:始め|初め|最初|はじめ)(?:は|の値は)?\s*",
             "次": r"(?:次|つぎ)(?:は|の値は)?\s*"}
    # 「始め 0 次 pos + 1」の, 忘れた「,」
    parted = re.sub(rf"\s+(?={words['次']})", ", ", body)
    values: dict[str, str] = {}
    plain = []
    for piece in filter(None, split_outside(parted, ",")):
        word = next((word for word, mark in words.items()
                     if re.match(mark, piece)), "")
        if word:
            values[word] = re.sub(f"^{words[word]}", "", piece)
        else:
            plain.append(piece)
    missing = [word for word in words if word not in values]
    # 印の無い式は, 足りない方の値 (両方とも無く, 式が 1 つなら次の値)
    values.update(zip(missing[-len(plain):] if plain else [], plain))
    clear = len(plain) <= len(missing) and all(map(is_formula,
                                                   values.values()))
    steps = ", ".join(
        f"{word} {values.get(word, usual)}"
        for word, usual in (("始め", "0"), ("次", f"{name} + 1"))
    ) if clear else ""

    return steps


def split_title(plain: str, number: int) -> tuple[str, str]:
    """
    式の行を, 名前と式に分ける関数

    Parameters
    ----------
    plain: str
        字の形をそろえた行
    number: int
        行の番号 (名前を書いていないときの名前に使う)

    Returns
    ----------
    title: str
        名前 (後の括弧も含む)
    formula: str
        式
    """
    # x[1:] の「:」は括弧の中なので, 名前の区切りにならない
    pieces = split_outside(plain, ":", 1)
    title, formula = pieces if len(pieces) == 2 else (
        f"{number} 行目の式", plain
    )

    return title, formula


def read_formulas(
    text: Optional[str], place: str, reading: Reading
) -> None:
    """
    「小さくするものと、守る条件」か「結果の確認に使う値」か「学習の後に使う
    値」の行を読む関数

    Parameters
    ----------
    text: Optional[str]
        答えの文
    place: str
        欄の名前 (terms か measures か uses)
    reading: Reading
        読んだものを足す先

    Returns
    ----------
    None
    """
    found = getattr(reading, place)
    for number, shown, plain in numbered_lines(text):
        try:
            check_grouped(shown, listed=False)
            name, item = titled_formula(plain, number, place, reading)
        except LineError as error:
            example = error.kept_example(plain)
            reading.faults.append(Fault(
                place, number, shown, str(error),
                example if is_titled_row(example, number, place, reading)
                else ""
            ))
            continue
        # 表示する名前が決まってから入れる (読めない行の名前と, 直した行の例の名
        # 前は入れない)
        if item.pop("best", False):
            reading.best = name
            reading.marked.append(name)
        found[name] = item
        reading.lines[(place, name)] = (number, shown)
        first = name.removesuffix(f" ({CHECKED})")
        if place == "measures" and ("terms", first) in reading.lines:
            reading.notes.append(Fault(place, number, shown, (
                f"「{first}」は「小さくするものと、守る条件」の欄にもある名前な"
                f"ので、確認に使う値は「{name}」と表示して見分けられるようにしま"
                "す。"
            )))


def titled_formula(
    plain: str, number: int, place: str, reading: Reading
) -> tuple[str, dict]:
    """
    式の欄の 1 行を読む関数

    Parameters
    ----------
    plain: str
        字の形をそろえた行
    number: int
        行の番号
    place: str
        欄の名前 (terms か measures か uses)
    reading: Reading
        この行より前までに読んだもの

    Returns
    ----------
    told: str
        括弧の中の決まりを除いた名前. 小さくするものと同じ名前の確認に使う値に
        は, 見分けられるように言葉を足す
    item: dict
        ML-Found の terms か measures か uses の 1 つ

    Raises
    ----------
    LineError
        式が無い場合と, 括弧の中を読めない場合と, 使えない名前の場合
    """
    title, formula = split_title(plain, number)
    if not formula:
        raise LineError("「:」の後に式がありません。")
    check_power(formula)
    if place == "uses":
        name, item = use_of(title, formula, reading)
        return name, item
    title = named_unit(title)
    name, item = term_of(title, formula, reading) if (
        place == "terms"
    ) else measure_of(title, formula)
    # 小さくする緩めた値と, 確認する本当の値は, 同じ名前で書くのが自然
    told = f"{name} ({CHECKED})" if place == "measures" and (
        ("terms", name) in reading.lines
    ) else name
    for other in ("terms", "measures"):
        if (other, told) in reading.lines:
            raise LineError(
                f"「{name}」という名前を 2 回使っています。結果を見分けられる"
                "ように、別の名前にしてください。",
                f"{title.replace(name, f'{name} 2', 1)}: {formula}"
            )
    if "/" in name or name == "loss":
        right = f"{name.replace('/', ' ')} の値"
        raise LineError(
            f"「{name}」は式の名前に使えません。名前に「/」を使わず、loss 以外"
            "の名前にしてください。",
            f"{title.replace(name, right, 1)}: {formula}"
        )

    return told, item


def is_titled_row(
    row: str, number: int, place: str, reading: Reading
) -> bool:
    """
    式の欄の直した行の例が, そのまま読めるかを返す関数

    Parameters
    ----------
    row: str
        直した行の例 (無ければ空)
    number: int
        行の番号
    place: str
        欄の名前 (terms か measures)
    reading: Reading
        この行より前までに読んだもの

    Returns
    ----------
    readable: bool
        読めれば True (式の中は, 全ての行を読んだ後に確かめる)
    """
    try:
        titled_formula(plain_line(row), number, place, reading)
        readable = bool(row)
    except LineError:
        readable = False

    return readable


def split_note(title: str) -> tuple[str, str]:
    """
    名前の最後に付けた括弧の中を分ける関数

    Parameters
    ----------
    title: str
        例: 費用の比 (手本が 1) (小さいほど良い)

    Returns
    ----------
    name: str
        括弧の前. 例: 費用の比 (手本が 1)
    note: str
        最後の括弧の中 (無ければ空). 例: 小さいほど良い
    """
    depth = 0
    for index in range(len(title) - 1, -1, -1):
        depth += (title[index] == ")") - (title[index] == "(")
        if depth <= 0:
            break
    closed = title.endswith(")") and depth == 0
    name = title[:index].strip() if closed else title
    note = title[index + 1:-1].strip() if closed else ""

    return name, note


def named_unit(title: str) -> str:
    """
    名前の括弧に書いた単位の「/」を, 名前に使える割り算の記号に替える関数

    「/」は, 学習の記録で指標の名前を分ける文字なので, 名前には使えない. 速さ
    (m/s) のような単位は, 見た目の同じ記号に替えて残す

    Parameters
    ----------
    title: str
        例: 速さ (m/s、小さいほど良い)

    Returns
    ----------
    title: str
        替えた名前 (単位でない「/」は, そのまま)
    """
    head, note = split_note(title)
    pieces = [piece.replace("/", UNIT_SLASH) if UNIT.fullmatch(piece)
              else piece for piece in split_outside(note, ",")]
    if "/" in note and head:
        title = f"{head} ({', '.join(pieces)})"

    return title


def way_told(word: str, text: str) -> str:
    """
    向きの語と, その後ろの文から, 値の良い向きを決める関数

    Parameters
    ----------
    word: str
        向きの語の向き (higher か lower)
    text: str
        向きの語から始まる文. 例: 少ないほど悪い

    Returns
    ----------
    way: str
        higher か lower (「大きいほど良いとは限らない」のように決められなければ
        UNSURE)
    """
    said = UP_TO.match(text)
    rest, words = (text[said.end():], BAD) if said else (text, REFUSED)
    bad = words.search(rest) is not None
    left = words.sub("", rest)

    # 「大きいほど」の後に何か書いてあれば, 良いか悪いかのどちらかだけのときに
    # 決める. 「大きいほど損が少ない」は, 悪い語があっても逆にしない
    doubt = DOUBT.search(left) or said and (
        re.search("少な|小さ|低|減", left)
        or left.strip(" 。") and GOOD.search(left) is None and not bad
        or GOOD.search(left) and bad
    )
    if doubt:
        way = UNSURE
    elif bad:
        way = "lower" if word == "higher" else "higher"
    else:
        way = word

    return way


def told_way(text: str, noted: bool) -> tuple[Optional[str], str]:
    """
    名前か, 括弧の中の 1 つから, 値の良い向きを読む関数

    Parameters
    ----------
    text: str
        文. 例: 利益の最大化, 少ないほど悪い
    noted: bool
        括弧の中か

    Returns
    ----------
    way: Optional[str]
        higher か lower (向きの語が無ければ None, 良い向きを決められなければ
        UNSURE)
    word: str
        向きの語 (無ければ空)
    """
    if MIDDLE.search(text) and (
        noted or GOOD.search(text) or BAD.search(text)
    ):
        return UNSURE, text
    found = []
    for way, words in WAYS.items():
        match = re.match(words["ends"], text, re.IGNORECASE) if noted else None
        match = match or re.search(words["named"], text, re.IGNORECASE)
        if match:
            found.append((match.start(), way, match.group()))
    found.sort()

    # 「大きいほど良く小さいほど悪い」のように両方の語があれば, 1 つずつ読む.
    # 名前の「大きいほど選ばれやすい確率」は, 良し悪しでなく値の説明
    ends = [start for start, _, _ in found[1:]] + [len(text)]
    parts = [(way, word, text[start:end])
             for (start, way, word), end in zip(found, ends)]
    parts = [
        (way, word, part) for way, word, part in parts
        if noted or not UP_TO.match(part) or GOOD.search(part)
        or BAD.search(part)
    ]
    if not parts:
        return None, ""
    ways = {way_told(way, part) for way, _, part in parts}
    told = ways.pop() if len(ways) == 1 else UNSURE

    return told, parts[0][1]


def way_word(title: str, formula: str) -> tuple[Optional[str], str]:
    """
    名前か括弧の中に書いた, 値の良い向きと, その語を返す関数

    Parameters
    ----------
    title: str
        名前. 例: 利益の最大化, 半径 (大きいほど良い, 最良 0.1667)
    formula: str
        式

    Returns
    ----------
    way: Optional[str]
        higher か lower (書いていなければ None, 良い向きを決められなければ
        UNSURE)
    word: str
        向きの語. 例: 最大化, 大きいほど良い (書いていなければ空)
    """
    # 名前より, 括弧の中に書いた向きを先に採る
    name, note = split_note(title)
    pieces = split_outside(note, ",")
    told = [(told_way(piece, True)[0], piece) for piece in pieces]
    told = [(way, piece) for way, piece in told if way]
    if told:
        ways = {way for way, _ in told}
        return (told[0][0] if len(ways) == 1 else UNSURE), told[-1][1]
    way, word = told_way(name, False)
    if way:
        return way, word
    for way, words in WAYS.items():
        word = next((piece for piece in (name, *pieces) if re.fullmatch(
            words["alone"], piece, re.IGNORECASE
        )), "")
        if word and not re.search(
            rf"(?<!\w){words['function']}\s*\(", formula
        ):
            return way, word

    return None, ""


def measure_way(title: str, formula: str) -> Optional[str]:
    """
    確認に使う値の良い向きを返す関数

    Parameters
    ----------
    title: str
        名前. 例: 円の半径 (大きいほど良い, 最良 0.1667)
    formula: str
        式

    Returns
    ----------
    way: Optional[str]
        higher か lower (向きを書いていなければ None)

    Raises
    ----------
    LineError
        向きを書いてあるのに, 値の大きい方か小さい方かに直せない場合
    """
    name, note = split_note(title)
    near = NEAR.search(title)
    if near:
        return near_way(title, formula, near)
    way, word = way_word(title, formula)
    unread = None if way else MAYBE_WAY.search(note) or MAYBE_WAY.search(name)
    middle = next((text for text in (note, name) if MIDDLE.search(text)), "")
    if way == UNSURE and middle:
        raise LineError(
            f"「{middle}」では、値がいくつのときに一番良いのかを読めません"
            "。一番良い値との差を「abs(…)」で計算し、「小さいほど良い」と書いて"
            "ください。例: 一番良い温度が 20 なら、「温度のずれ (小さいほど良い"
            "): abs(mean(u) - 20)」。"
        )
    if way == UNSURE or unread:
        raise LineError(
            f"「{unread.group() if unread else word}」では、値が大きい方と小さい"
            "方のどちらが良いのかを読めません。「大きいほど良い」か「小さいほど"
            "良い」と書いてください。例: 「半径 (大きいほど良い): min(r)」。"
        )

    return way


def near_way(title: str, formula: str, near: re.Match) -> str:
    """
    決まった値に近いほど (離れるほど) 良いと書いた値の, 良い向きを返す関数

    Parameters
    ----------
    title: str
        名前. 例: 差 (0 に近いほど良い)
    formula: str
        式
    near: re.Match
        NEAR を title で探した結果

    Returns
    ----------
    way: str
        higher か lower

    Raises
    ----------
    LineError
        差の大きさを計算しないと比べられない場合と, 良い向きを決められない
        場合
    """
    # 差の大きさなら, 近いほど良い値は小さいほど良い. 負にならない値が 0 に近い
    # のは, 小さいのと同じ
    name, note = split_note(title)
    said = near.group() + re.split("[,)]", title[near.end():])[0]
    side = way_told("lower" if "近い" in near.group() else "higher", said)
    if side == UNSURE:
        raise LineError(
            f"「{said}」では、どちらが良いのかを読めません。「0 に近いほど良い」"
            "のように書いてください。"
        )
    goal = near.group(1).replace("ゼロ", "0")
    zero = float(goal) == 0
    if zero and never_negative(formula):
        return side
    gap = formula if zero else (
        f"{formula} {'+' if goal.startswith('-') else '-'} {goal.lstrip('-')}"
    )
    wish = f"{'小さ' if side == 'lower' else '大き'}いほど良い"
    raise LineError(
        f"「{near.group()}」は、そのままでは比べられません。{goal} との差の大きさ"
        f"を「abs(…)」で計算し、「{wish}」と書いてください。",
        f"{name} ({wish}): abs({gap})"
        if name and note.startswith(near.group())
        and len(split_outside(note, ",")) == 1 else "",
        tuple(written_words(note))
    )


def term_of(title: str, formula: str, reading: Reading) -> tuple[str, dict]:
    """
    小さくするものか, 守る条件の 1 行を読む関数

    Parameters
    ----------
    title: str
        名前. 例: 識別 (C だけ)
    formula: str
        式. 例: 10 * mse(u, y)
    reading: Reading
        読んだ「式で使うもの」 (動かすものの名前を見分ける)

    Returns
    ----------
    name: str
        動かすものを除いた名前
    item: dict
        ML-Found の terms の 1 つ (formula と, 書いてあれば weight, moves)

    Raises
    ----------
    LineError
        動かすものが, モデルにも求める値にも無い場合
    """
    head, note = split_note(title)
    found = re.match(r"(.+)だけ(.*)$", note)
    name, moves = title, []
    weighed = re.fullmatch(r"(?:重み|係数|[Ww]eight)\s*[:=は]?\s*([\d.]+)", note)
    if weighed:
        raise LineError(
            "重みは、名前の括弧でなく、式の前に掛けてください。",
            f"{head}: {weighed.group(1)} * {formula}"
            if is_formula(f"2 * {formula}") and not re.search(
                r"[-+=<>]", formula
            ) else "", ("重み", "係数", "weight", "Weight")
        )
    if found:
        note = found.group(1).replace("だけ", " ").strip()
        name = head or note
        # 重みなどを書いても黙って捨てない
        left = re.sub(r"^を?\s*(?:動かす|学ぶ|(?:更新|学習)(?:する)?)", "",
                      found.group(2).strip()).strip(", ")
        if left:
            raise LineError(
                f"「{left}」を読めません。この括弧に書けるのは、動かすもの (例: "
                "C だけ) です。重みは「3 * mean(C(z))」のように式の前に掛けて"
                "ください。"
            )
        learned = [*reading.models, *reading.unknowns, *reading.broken]
        moves = [item for item in re.split(r"[\s,・]+", note) if item]
        if any(item not in learned for item in moves):
            moves = [item for item in re.split(r"[\s,・と]+", note) if item]
        missing = [item for item in moves if item not in learned]
        if missing:
            raise LineError(
                f"動かすもの {missing[0]} は、「式で使うもの」のモデルにも"
                "求める値にもありません。使える名前: "
                f"{'、'.join(learned) or 'ありません'}。"
            )

    # 重みは, 実験ごとに変えられるように config に出す. 書いていないことも残す
    # (自動で決める課題がある). 書いた重みを分けると, 残りの式が元と変わる
    try:
        weight, rest = split_weight(formula, reading.models)
        written = rest != clean_text(formula)
    except FormulaError:
        rest, written = formula, False
    item: dict = {"formula": rest}
    if written:
        item["weight"] = tidy(weight)
    if moves:
        item["moves"] = moves

    return name, item


def measure_of(title: str, formula: str) -> tuple[str, dict]:
    """
    確認に使う値の 1 行を読む関数

    Parameters
    ----------
    title: str
        名前. 例: 円の半径 (大きいほど良い, 最良 0.1667)
    formula: str
        式

    Returns
    ----------
    name: str
        向きと既知の値を除いた名前 (単位などの注釈は, 括弧に残す)
    item: dict
        ML-Found の measures の 1 つ (formula, better, known, final) と, 最良
        の時点を選ぶ値の印 (best). better は, 向きを書いた値にだけ付ける (使っ
        たお金や着いた位置のような値に, 書いていない良し悪しを付けない)

    Raises
    ----------
    LineError
        括弧の中の値か値の向きを読めない場合と, 最良の時点を選ぶ値に向きが無
        い場合
    """
    item: dict = {"formula": formula}
    name, note = split_note(title)
    pieces = split_outside(note, ",")
    better = measure_way(title, formula)
    if better:
        item["better"] = better
    words = "最良|既知|厳密|正しい値|理論|学習の後|選ぶ"
    ways = [piece for piece in pieces if NEAR.search(piece)
            or way_word(f"({piece})", formula)[0]]
    if not name or not ways and not re.search(words, note):
        return title, item
    kept, chosen = [], False
    for piece in pieces:
        value = re.fullmatch(
            r"(?:既知の)?(?:最良|既知|厳密解?|正しい値|理論値?)(?:の値)?"
            r"\s*(?:は|が|=|:)?\s*(.+)", piece
        )
        if piece in ways:
            continue
        if BEST_MARK.search(piece):
            chosen = True
        elif FINAL_MARK.search(piece):
            item["final"] = True
        elif value and is_formula(value.group(1)):
            item["known"] = number_or_formula(value.group(1))
        elif UNIT.fullmatch(piece) or piece and not NOTED.search(piece):
            # 単位などの注釈は, 結果の表でも見えるように名前に残す
            kept.append(piece)
        else:
            raise LineError(
                f"「{piece}」を読めません。括弧の中に書けるのは、「大きいほど"
                "良い」か「小さいほど良い」、「最良 12」のような既知の値、"
                "「学習の後だけ」、「最良の時点を選ぶ」と、mm のような単位で"
                "す。例: 「半径 (mm、大きいほど良い、最良 12): min(r)」。"
            )
    if kept:
        name += f" ({'、'.join(kept)})"
    if chosen and "better" not in item:
        raise LineError(
            f"最良の時点を「{name}」で選ぶには、値が小さいほど良いか、大きいほ"
            "ど良いかも書いてください。例: 「半径 (大きいほど良い、最良の時点を"
            "選ぶ): min(r)」。"
        )
    if chosen and item.get("final"):
        raise LineError(
            f"「{name}」に「学習の後だけ」と「最良の時点を選ぶ」を一緒には書け"
            "ません。最良の時点は、学習の途中で何度も測った値を比べて選ぶためで"
            "す。この値で選ぶなら「学習の後だけ」を、学習の後に 1 回だけ測るなら"
            "「最良の時点を選ぶ」を消してください。",
            f"{without_note(title, FINAL_MARK)}: {formula}", ("学習の後だけ",)
        )
    if chosen:
        item["best"] = True

    return name, item


def without_note(title: str, words: re.Pattern) -> str:
    """
    名前の最後の括弧から, 消す項目だけを除く関数

    Parameters
    ----------
    title: str
        名前. 例: 半径 (大きいほど良い, 最良の時点を選ぶ)
    words: re.Pattern
        消す項目に合う形

    Returns
    ----------
    shorter: str
        残りの項目を付けた名前 (項目が残らなければ, 括弧も除く). 例: 半径 (大
        きいほど良い)
    """
    name, note = split_note(title)
    kept = [piece for piece in split_outside(note, ",")
            if not words.search(piece)]
    shorter = f"{name} ({'、'.join(kept)})" if kept else name

    return shorter


def form_of(item: dict) -> Optional[Form]:
    """
    使う値を, CAD のファイルで受け取る形を返す関数

    Parameters
    ----------
    item: dict
        使う値 (ML-Found の uses の 1 つ)

    Returns
    ----------
    form: Optional[Form]
        立体か輪郭 (どちらでもなければ None)
    """
    form = next((form for form in FORMED if form.key in item), None)

    return form


def form_words(item: Mapping[str, Any]) -> str:
    """
    立体か輪郭にする使う値の, 名前の括弧に書く決まりを返す関数

    Parameters
    ----------
    item: Mapping[str, Any]
        使う値 (surface か outline と, 書いてあれば cell)

    Returns
    ----------
    words: str
        例: 立体、細かさ 96 (立体でも輪郭でもなければ空)
    """
    form = form_of(item)
    if form is None:
        return ""
    words, cell = form.mark, item.get("cell")
    if item[form.key] is not True:
        words += f"、細かさ {item[form.key]}"
    if cell is not None:
        each = cell if isinstance(cell, list) else [cell]
        words += f"、1 マス {' x '.join(map(str, each))}"

    return words


def given_note(
    note: str, heads: set[str]
) -> tuple[list[str], Optional[str], str]:
    """
    名前の括弧の中から, 測った値を渡す名前を読む関数

    Parameters
    ----------
    note: str
        括弧の中. 例: 波, 条件 を渡す, 向き と並べる
    heads: set[str]
        「式で使うもの」に書いた名前

    Returns
    ----------
    names: list[str]
        渡す名前 (書いていなければ空). 例: 波, 条件
    lent: Optional[str]
        ファイルで渡すときの, 読み方を借りるデータの名前か, 種類 (IMAGE か AUDIO.
        配列か表で渡すなら None)
    rest: str
        残りの決まり. 例: 向き と並べる

    Raises
    ----------
    LineError
        渡す名前を読めない場合
    """
    found = GIVEN.search(note)
    if found is None:
        return [], None, note
    kind = (found["file"] or "").upper()
    lent = found["like"] or (
        None if not kind else AUDIO if kind[0] in "音W" else IMAGE
    )
    before, after = note[:found.start()], note[found.end():].strip(" ,、")

    # 並べる値を先に書いた行
    beside = BESIDE.search(before) if "並べ" in before else None
    kept = before[:beside.end()] if beside else ""
    before = before[beside.end():] if beside else before
    text = MEASURED.sub("", before.strip(" ,、"))
    names = split_outside(text, ",、")
    parts = re.split(r"\s*と\s*", text)

    # 「波と条件」は, 1 つの名前としても読めてしまう
    if len(names) == 1 and text not in heads and heads.issuperset(parts):
        names = parts
    if not all(name.isidentifier() for name in names):
        raise LineError(
            f"「{note}」を読めません。測った値を渡す名前を「,」で区切って、「(波"
            ", 条件 を渡す)」のように書いてください。式は渡せないので、途中の計算"
            "なら「式で使うもの」で名前を付けてから書きます。"
        )
    rest = ", ".join(part for part in (kept.strip(" ,、"), after) if part)

    return list(dict.fromkeys(names)), lent, rest


def form_note(note: str) -> dict:
    """
    名前の括弧の中から, 立体か輪郭を取り出す決まりを読む関数

    Parameters
    ----------
    note: str
        括弧の中. 例: 立体, 細かさ 256. 輪郭, 1 マス 2.5

    Returns
    ----------
    item: dict
        surface か outline (軸 1 つを分ける数. 書いていなければ True) と, 書いて
        あれば cell (1 マスの大きさ). 形の決まりでなければ空

    Raises
    ----------
    LineError
        使えない数の場合と, 立体と輪郭の両方を書いた場合
    """
    pieces = split_outside(note, ",、")
    forms = list(dict.fromkeys(
        MARKS[piece] for piece in pieces if piece in MARKS
    ))
    form, item = forms[0] if forms else SOLID, {}
    for piece in pieces:
        fineness, cell = FINENESS.fullmatch(piece), CELL.fullmatch(piece)
        if fineness:
            item[form.key] = cells_of(fineness.group(1), form)
        elif cell:
            item["cell"] = cell_of(cell.group(1), form)
        elif piece not in MARKS:
            return {}
    if len(forms) > 1:
        raise LineError(
            "「立体」と「輪郭」は、どちらか 1 つだけを書いてください。両方を受け"
            "取るなら、名前を変えて 2 行に分けます。"
        )
    item.setdefault(form.key, True)

    return item


def sound_note(note: str) -> tuple[Optional[int], str]:
    """
    名前の括弧の中から, 音として聞くときのサンプリング周波数を読む関数

    Parameters
    ----------
    note: str
        括弧の中. 例: 音 16000 Hz. 正解 と並べる、音 16 kHz

    Returns
    ----------
    rate: Optional[int]
        1 秒のサンプル数 (書いていなければ None)
    rest: str
        残り

    Raises
    ----------
    LineError
        使えない数の場合
    """
    found = SOUND.search(note)
    if found is None:
        return None, note
    number, kilo, unit = found.groups()
    rate = float(number.replace(",", "")) * (1000 if kilo else 1)
    if not unit and rate < LEAST_RATE:
        # 「(音 2)」のような, 音の番号
        return None, note
    if not rate.is_integer() or not LEAST_RATE <= rate <= MOST_RATE:
        raise LineError(
            "音として聞くには、サンプリング周波数 (1 秒のサンプル数) を "
            f"{LEAST_RATE:,} から {MOST_RATE:,} の整数で、「(音 16000 Hz)」のよ"
            "うに書いてください。"
        )
    parts = (note[:found.start()], note[found.end():])
    rest = "、".join(part.strip(" ,、") for part in parts if part.strip(" ,、"))

    return int(rate), rest


def route_mark(note: str, taken: Container[str]) -> tuple[bool, str]:
    """
    名前の括弧の中から, 道の形の図でも残す印を読む関数

    Parameters
    ----------
    note: str
        括弧の中. 例: 道. 道、手本 と並べる
    taken: Container[str]
        式で使える名前. 「道」という名前の値を並べるか渡す行では, 印とみなさ
        ない

    Returns
    ----------
    path: bool
        印があるなら True
    rest: str
        印を除いた残り
    """
    pieces = split_outside(note, ",、")
    named = "並べ" in note or GIVEN.search(note)
    rest = [piece for piece in pieces if not ROUTE.fullmatch(piece) or (
        named and piece in taken
    )]
    path = len(rest) < len(pieces)

    return path, ", ".join(rest) if path else note


def cells_of(text: str, form: Form) -> int:
    """
    形の軸 1 つを分ける数を読む関数

    Parameters
    ----------
    text: str
        数. 例: 256
    form: Form
        受け取る形

    Returns
    ----------
    cells: int
        分ける数

    Raises
    ----------
    LineError
        使えない数の場合
    """
    if not text.isdecimal() or not LEAST_CELLS <= int(text) <= form.most:
        raise LineError(
            f"細かさは、{form.mark}の軸 1 つを分ける数です。{LEAST_CELLS} から "
            f"{form.most} の整数で書いてください (書かなければ {form.cells})。"
            + (FLAT_WAY if form is SOLID else "")
        )
    cells = int(text)

    return cells


def cell_of(text: str, form: Form) -> Any:
    """
    配列の 1 マスの大きさを読む関数

    Parameters
    ----------
    text: str
        数か, 軸ごとの数. 例: 2.5, 1 x 1 x 2.5
    form: Form
        受け取る形

    Returns
    ----------
    cell: Any
        大きさ (軸ごとに書いてあれば数の並び)

    Raises
    ----------
    LineError
        使えない数の場合
    """
    texts = [re.sub(r"\s*(?:mm|ミリ)$", "", part.strip())
             for part in re.split(r"[xX×*]", text)]
    sizes = [number_or_formula(part) for part in texts
             if CELL_SIZE.fullmatch(part)]
    if len(sizes) != len(texts) or len(sizes) not in (1, form.size) or (
        0 in sizes
    ):
        each = ("「1 マス 1 x 1 x 2.5」と" if form is SOLID
                else "横、縦の順に「1 マス 1 x 2.5」と")
        raise LineError(
            "1 マスの大きさは、0 より大きい数で書いてください。例: 「形 ("
            f"{form.mark}、1 マス 2.5): p >= 0.5」。軸ごとに違うなら{each}書きま"
            "す。単位は mm とみなします。"
        )
    cell = sizes[0] if len(sizes) == 1 else sizes

    return cell


def use_of(title: str, formula: str, reading: Reading) -> tuple[str, dict]:
    """
    学習の後に使う値の 1 行を読む関数

    Parameters
    ----------
    title: str
        名前. 例: 戻した信号 (受け, 送り と並べる), 形 (細かさ 256), 作った音 (
        音 16000 Hz), 通った道 (道), 推定した向き (波 を渡す)
    formula: str
        式
    reading: Reading
        この行より前までに読んだもの

    Returns
    ----------
    name: str
        並べる値, 形, 音, 道の決まりを除いた名前 (書いていなければ式)
    item: dict
        ML-Found の uses の 1 つ (formula, beside, takes, surface, outline, cell,
        sound, path) と, ファイルで渡すなら lent

    Raises
    ----------
    LineError
        括弧の中を読めない場合と, 同じ名前を 2 回使った場合
    """
    if re.fullmatch(r"\d+ 行目の式", title):
        title = formula
    name, note = split_note(title)
    item: dict = {"formula": formula}
    written = title
    rate, rest = sound_note(note)
    path, rest = route_mark(rest, reading.heads)
    marks = [word for word, found in (("音", rate), ("道", path)) if found]
    if len(marks) > 1:
        raise LineError(
            "「音」と「道」は、どちらか 1 つだけを書いてください。両方を受け取"
            "るなら、名前を変えて 2 行に分けます。"
        )
    if rate:
        item["sound"] = rate
    if path:
        item["path"] = True
    if marks:
        title, note = f"{name} ({rest})" if rest else name, rest
    names, lent, note = given_note(note, reading.heads)
    if names:
        # 値が None の名前は, 配列か表で渡す. ファイルで渡すときの読み方を借りるデ
        # ータは, 入れたデータの種類が分かる所で決める (compose_takes.lend_files)
        item["takes"] = dict.fromkeys(names)
    if lent:
        item["lent"] = lent
    if "並べ" in note:
        rest = BESIDE.sub("", note, 1).strip(" ,")
        beside = split_outside(rest, ",")

        # 「受けと送り」は, 1 つの名前としても読めてしまう
        parts = re.split(r"\s*と\s*", rest)
        if len(beside) == 1 and rest not in reading.heads and (
            reading.heads.issuperset(parts) or not is_formula(rest)
        ):
            beside = parts
        if not all(piece and is_formula(piece) for piece in beside):
            raise LineError(
                f"「{note}」を読めません。並べて見せる値は、名前か式を「,」で区"
                "切って、「(受け, 送り と並べる)」のように書いてください。"
            )
        item["beside"] = beside
    elif note and form_note(note) and not names:
        if marks:
            raise LineError(
                f"「{marks[0]}」と「立体」や「輪郭」は、どちらか 1 つだけを書いてくださ"
                "い。両方を受け取るなら、名前を変えて 2 行に分けます。"
            )
        item.update(form_note(note))
        names = given_note(split_note(name)[1], reading.heads)[0]
        if names:
            # 「図 (形 を渡す)(輪郭)」の, 初めの括弧を名前とみなすと, 渡すつもりの値
            # を, 黙ってデータから計算することになる
            raise LineError(
                f"「{'、'.join(names)} を渡す」と「{form_words(item)}」は、一緒に書"
                "けません。立体と輪郭は、測った値を渡す行では受け取れません。どちら"
                "か 1 つだけを書いてください。", f"{name}: {formula}",
                written_words(note)
            )
    elif names and note:
        raise LineError(
            f"「{'、'.join(names)} を渡す」の横の「{note}」を読めません。一緒に書"
            "けるのは、「(波 を渡す, 向き と並べる)」のような並べて見せる値と、音"
            "か道の決まりだけです。立体と輪郭は、測った値を渡す行では受け取れませ"
            "ん。"
        )
    elif not names:
        name = title
    if name in reading.uses:
        raise LineError(
            f"「{name}」という名前を 2 回使っています。図や表で見分けられるよ"
            "うに、別の名前にしてください。",
            f"{written.replace(name, f'{name} 2', 1)}: {formula}"
        )

    return name, item
