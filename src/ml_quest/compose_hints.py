# 役割「式で組み立てる」で, 読めなかった行と式に添える案内. まだ書けない種類の
# 課題と, 数式ではよく使うのにこの画面では使えない記号と関数を, 書き間違いと
# 分けて伝える
from collections import Counter
import re
from typing import Iterable, Optional

from ml_quest.compose_names import MAX_NAMES
from ml_quest.formula_book import PROGRESS
from ml_quest.formula_syntax import OTHER_NAMES

# まだ書けない課題で, 形だけを残す道
OWN_WAY = (
    "この部分が要る課題なら、「合うテンプレートは無い」を選ぶと、書いた形をそのまま残"
    "せます。"
)

# 学習の進み具合で変わる値の書き方
PROGRESS_WAY = (
    f"学習の進み具合は、{PROGRESS} (学習の間に 0 から 1 に進む) と書きます。"
    f"例: 「β = min(1, {PROGRESS} / 0.3)」は、始めの 3 割で 0 から 1 に増え、"
    "その後は 1 のままです。"
)

# 公開されている言語モデルを調整する行の書き方の例
READY_EXAMPLE = "policy: 学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8"

# 公開されている画像のモデルの特徴を使う行の書き方の例
IMAGE_EXAMPLE = "E: 学習済みのモデル facebook/dinov2-small"

# 公開されている音のモデルの特徴を使う行の書き方の例
SOUND_EXAMPLE = "E: 学習済みのモデル ntu-spml/distilhubert"

# 公開されている文のモデルの特徴を使う行の書き方の例
TEXT_EXAMPLE = (
    "T: 学習済みのモデル sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 画像を潜在表現に移す公開の VAE を使う行の書き方の例
LATENT_EXAMPLE = "Enc: 学習済みのモデル madebyollin/taesd, encoder"

# 続きを書く言語モデル, 画像, 音, 文のモデル, VAE のほかの, 式で使えない公開のモ
# デルの案内
OTHER_MODELS = (
    "この種類の公開のモデルは、式ではまだ使えません。使えるのは、続きを書く形の"
    "言語モデル、画像、音、文の特徴を取り出すモデル、画像と潜在表現の間を行き来"
    "するモデル (VAE) です。使えるテンプレートがあるかを、「学習のコードは、どのテンプレートから"
    "始めますか」の選択肢で確かめてください。"
)

# 並びを作る NumPy と PyTorch の関数
LIST_CALL = r"(?<!\w)(?:array|asarray|tensor|as_tensor|Tensor)\(\s*[\[(]"

# 「式で使うもの」の行に出てくる語と, その行に書けることの案内. 上から順に探
# す (番号を受け取るモデルの行には, モデルの種類の語も並ぶため)
KINDS: tuple[tuple[str, str], ...] = (
    (r"語彙|埋め込み|[Ee]mbedding|トークン|[Vv]ocab",
     "単語やトークンの番号を受け取るモデル (語彙、埋め込み) を始めから学習する"
     "課題は、まだ式で書けません。公開されている言語モデルの調整なら、"
     f"「{READY_EXAMPLE}」のように書けます。{OWN_WAY}"),
    (r"学習済み|事前学習|[Pp]retrained|[Ll]o[Rr][Aa]|[Ff]ine-?tun|[Qq]wen|"
     r"[Ll]lama|BERT|GPT|[Rr]es[Nn]et-?\d+|[Ss]table ?[Dd]iffusion|TAESD",
     "公開されている学習済みのモデルは、Hugging Face の名前で書きます。言語モ"
     f"デルなら「{READY_EXAMPLE}」、画像の特徴を取り出すモデルなら「"
     f"{IMAGE_EXAMPLE}」、音の特徴を取り出すモデルなら「{SOUND_EXAMPLE}」、"
     f"文の特徴を取り出すモデルなら「{TEXT_EXAMPLE}」、"
     f"画像を潜在表現に移す VAE なら「{LATENT_EXAMPLE}」のように書いてくださ"
     "い。ほかのモデルは、使えるテンプレートがあるかを、「学習のコードは、どのテンプレートから"
     "始めますか」の選択肢で確かめてください。自分で学習したモデルなら、"
     "「u: モデル x -> 1, 重み weights.pth」と書くと読み込めます。"),
    (r"\b[Gg]ym|\benv\b|(?<!\w)(?:強化学習の)?環境(?!\w)|シミュレータ|"
     r"[Ss]imulator|\.(?:sh|py|exe)\b|https?:",
     "外のプログラム (シミュレーター、強化学習の環境) は、まだ式から呼べませ"
     "ん。動きを式で書けるなら、「pos: 100 回, 始め x0, 次 pos + dt * vel」の"
     f"ように、繰り返しで書けます。{OWN_WAY}"),
    (r"\bG[NC]N\b|(?<!\w)(?:グラフ|隣接行列|辺)(?!\w)",
     "点と線のつながり (グラフ) は、辺ごとの頂点の番号で書きます。辺の元の頂点"
     "を「元: 0, 0, 1」、先の頂点を「先: 1, 2, 2」のように書くと、各頂点に届く"
     "値の合計は sum_at(h[元], 先, h) です (h は頂点ごとの値)。これを普通のモ"
     "デルに渡します。大きさの違うグラフを何枚も学ぶ課題では、頂点の表と辺の表"
     "を 1 つのフォルダに入れて、データに選びます。表の列の名前を、同じように"
     "式で使えます。"),
    (r"[Tt]ransformer|U-?[Nn]et|\bCNN\b|\bRNN\b|LSTM|\bGRU\b|[Rr]es[Nn]et|"
     r"\bViT\b|\bMLP\b|注意機構|畳み込み",
     "モデルの種類は、ここでは選べません。受け取るものと出すものだけを「u: モデ"
     "ル x -> 1」のように書くと、形に合うモデル (画像なら畳み込み) を書き出し"
     "ます。中の層は、書き出した後に定義のファイルで変えられます。"),
    (r"^(?!.*求める).*(?:順番|並べ替え|順列|順序|並び順)",
     "並べる順番を求めるなら、「順: 求める 順列 8」のように「求める」を付けて書"
     "きます。"),
    (r"^(?!.*求める)\s*(?:データの\s*)?(?:1\s*)?(?:件|行|枚)ごと",
     "データの 1 件ごとに値を求めるなら、「z: 求める 件ごと 16」のように「求める」"
     "を付けて書きます。"),
    (r"^(?!.*求める)(?:\s*(?:0\s*/\s*1(?!\d)|0\s*か\s*1|0\s*,\s*1(?![\d.]))|"
     r".*(?:\d+\s*択|[Bb]inary(?!_)|のどれか|のどちらか|するかしないか))",
     "0 か 1 か、いくつかの中のどれかを求めるなら、「z: 求める 20, 0/1」や「z: "
     "求める 6, 3 択」のように「求める」を付けて書きます。"),
    (r"^(?!.*求める).*(?:整数|[Ii]nteger)",
     "整数を求めるなら、「n: 求める 5, 整数, 0..10」のように「求める」を付けて書"
     "きます。"),
    (r"\b[Ee]pochs?\b|エポック|少しずつ|徐々に|だんだん|学習の進み",
     PROGRESS_WAY),
    (r"~\s*(?:N|Normal|正規分布|U|Uniform|一様分布)\b",
     "乱数は、「=」の後に関数で書きます。例: 「z = mu + noise(mu)」(mu と同じ形"
     "の標準正規分布)、「z = uniform(256, 2)」(0 から 1 を 256 件 2 列)。「=」の"
     "乱数は更新のたびに引き直すので、1 度だけ引いて使い続けるなら、「z: unifor"
     "m(256, 2)」と書きます。"),
    (r"\bfor\b|\bwhile\b|ループ",
     "for 文は書けません。繰り返しは、「pos: 100 回, 始め x0, 次 pos + dt * ve"
     "l[step]」のように書きます (step は今の回数で、0 から始まります)。"),
)

# 式の中の記号と語から, この画面での書き方
SYMBOLS: tuple[tuple[str, str], ...] = (
    (LIST_CALL, "いくつかの値を並べるときは、関数で囲まずに、[2, 0] のように書き"
                "ます。"),
    (r"\beinsum\(\s*[A-Za-z, ]+->",
     "einsum の軸の名前は、einsum('ij,jk->ik', a, b) のように ' で囲みます。"),
    (r"\bs\.?t\.|subject to",
     "小さくするものと守る条件は、行を分けて書きます。例: 「力: sum(p^2)」と「"
     "下限: p >= 1」。"),
    (r"\bmin\b.*\bmax\b",
     "動かすものを式ごとに分けるときは、名前の後に「だけ」と書きます。例: 「x の"
     "側 (x だけ): sum(x * y)」と「y の側 (y だけ): -sum(x * y)」。"),
    (r"^\s*(?:min|max|argmin|argmax|[Mm]inimi[sz]e|[Mm]aximi[sz]e)\s+[\w(]",
     "この欄に書いた式は小さくするので、minimize は要りません。大きくしたいもの"
     "は、式の前に - を付けます。例: 「合計: -sum(p)」。"),
    (r"∀|\bfor\b|すべての|全ての",
     "条件は、並んだ値の全てに当てはめます。「p >= 1」と書くと、p の全ての値が "
     "1 以上になります。番号の i は要りません。"),
    (r"∫", "積分は、範囲から引いた点での平均に、範囲の幅を掛けて書きます。例: "
           "x が 0..2 なら mean(u) * 2。"),
    (r"[Σ∑]", "合計は sum(x)、1 つの軸だけの合計は sum(x, dim=1) と書きます。"),
    (r"√", "平方根は sqrt(x) と書きます。"),
    (r"∇|\b[Ll]aplacian\b",
     "座標ごとの微分を足して書きます。例: ∇²u なら d(u, x, x) + d(u, y, y)。"),
    (r"\([^()]*(?:\([^()]*\)[^()]*)*(?:≠|!=|<>)",
     "違う所を数えるときは、mean(1 - (a == b)) のように、同じなら 1 になる条件を "
     "1 から引きます。"),
    (r"≠|!=", "「≠」は守る条件にできません。離したいときは、離す量を決めて "
              "abs(a - b) >= 0.1 のように書きます。"),
    (r"∈", "範囲の条件は、下と上の 2 行に分けて書きます。例: 「下: p >= 0」と「"
           "上: p <= 1」。"),
    # 「(a) || (b)」の縦線は, または のつもりの記号
    (r"‖|(?<!\))(?<!\)\s)\|\||\|\|(?!\s*\()",
     "長さ (ノルム) は norm(x)、行ごとの長さは norm(x, dim=1) と書きます。"),
    (r"もし|\bif\b|それ以外",
     "条件で選ぶときは where(条件, 成り立つ所, 他の所) と書きます。例: where(x "
     "> 0, x, 0)。"),
    # reduction='sum' のように引数に渡した文字は, 微分のつもりの記号ではない
    (r"^(?!.*\beinsum\b)(?!.*[=(,\[]\s*'\w).*['′]",
     "u を x で微分した値は d(u, x)、2 回微分した値は d(u, x, x) と書きます。"),
    (r"\bd\(\s*\w+\s*\)\s*/\s*d\(",
     "u を x で微分した値は d(u, x)、2 回微分した値は d(u, x, x) と書きます。"),
    (r"\.T\b|(?:\^|\*\*)\s*(?:T\b|⊤)", "転置は transpose(A) と書きます。"),
    (r"・", "掛け算は * と書きます。"),
    (r"\[[^\[\]]*\b(?:None|newaxis)\b",
     "軸を足すには、reshape(x, -1, 1) のように、足した後の大きさを書きます。"),
    (r"(?<!\w)(?:reshape\([^()\[\]]*,|(?:zeros|normal|uniform)\("
     r"(?:[^()\[\]]*,)?)\s*[\[(]\s*-?\w+\s*,",
     "大きさは、[ ] や ( ) で囲まずに、reshape(x, 2, 3) や zeros(2, 3) のよう"
     "に並べます。"),
    (r"\b(?:np|numpy|torch|math)\.",
     "関数は、np. や torch. を付けずに sin(x) のように書きます。"),
    (r"[\w\])]\.[^\W\d]\w*\(",
     "関数は、値の後に付けずに、x.sum() なら sum(x) のように書きます。"),
    (r"(?<!\w)e\s*(?:\^|\*\*)", "e のべき乗は exp(x) と書きます。"),
    (r"\[\s*[ijkn]\s*\]|(?<=\w)_[ijkn]\b",
     "番号の i は要りません。p と書くと、並んだ値の全てに同じ計算をします。例: "
     "2 乗の合計は sum(p^2)。"),
    (r"(?<!\w)[ij](?!\w)", "虚数単位は 1j と書きます。"),
    (r"\d\s*(?:度|°|deg\b)",
     "角度は、ラジアンで書きます。例: 30 度なら 30 * pi / 180。"),
    (r"\d\s*%\s*(?:$|[-+*/^<>=),])",
     "「%」は書けません。割合の数で書いてください。例: 50% なら 0.5。"),
    (r"\d\s*[百千万億兆]",
     "漢字の桁は書けません。数字だけで書いてください。例: 5 万なら 50000。"),
    (r"\d\s*(?:[μmck]m|[mk]g|m?s|[kMG]?Hz|[kM]?W|円|ドル|人|個|件|回|台|本|秒|"
     r"分|時間|日|年)(?!\w)",
     "数の後に単位は書けません。数だけを書いてください。"),
    (r"\)\s*\([^()]*(?:[<>]|==)[^()]*\)\s*$",
     "式の後の括弧に、条件は書けません。条件は、別の行に「下限: p >= 1」のよう"
     "に書いてください。"),
    (r"\)\s*\(",
     "決めた場所での値は、at(d(u, x), x=0) のように書きます。掛け算なら、間に "
     "* を書いてください。"),
    (r"\b[Ee]pochs?\b",
     PROGRESS_WAY),
)

# 使えない関数のうち, 式の決まりの側の案内 (OTHER_NAMES) に無いものから, 同じ値に
# なる書き方 (無ければ空)
FUNCTION_WAYS: dict[str, str] = {
    "asinh": "log(x + sqrt(x^2 + 1))", "arcsinh": "log(x + sqrt(x^2 + 1))",
    "acosh": "log(x + sqrt(x^2 - 1))", "arccosh": "log(x + sqrt(x^2 - 1))",
    "atanh": "log((1 + x) / (1 - x)) / 2",
    "arctanh": "log((1 + x) / (1 - x)) / 2",
    "rms": "sqrt(mean(x^2))", "cot": "1 / tan(x)", "d2": "d(u, x, x)",
    "eigvalsh": "eigh(A)[0]",
    **dict.fromkeys(("scatter_sum", "index_add"),
                    "sum_at(v, 番号, 番号の数)"),
    "scatter_max": "max_at(v, 番号, 番号の数)",
    "mean_at": "sum_at(v, 番号, 番号の数) / max(1, sum_at(0 * v + 1, 番号, 番号"
               "の数))",
    **dict.fromkeys(("eig", "eigvals", "gamma", "lgamma", "mape", "sec"), "")
}

# 角度を -pi から pi にそろえる関数. 道具によって引く順やそろえる範囲が違うので, 同
# じ値になるとは言わずに, 何をする式かを伝える
WRAPPED = {
    **dict.fromkeys(
        ("wrap", "wrap_angle", "wrap_pi", "wrap_to_pi", "wrapToPi",
         "angle_wrap", "normalize_angle", "angle_normalize"),
        "角度を -pi から pi にそろえるなら、atan2(sin(x), cos(x)) と書きます。"
    ),
    **dict.fromkeys(
        ("angle_diff", "angle_difference", "ang_diff", "angdiff",
         "angular_diff", "diff_angle"),
        "角度の差を -pi から pi にそろえるなら、atan2(sin(a - b), cos(a - b)) と"
        "書きます。"
    )
}

# 式に使えるもの (どこが違うかを言い切れないときに並べる)
USABLE = (
    "使えるのは、数、「式で使うもの」に書いた名前、+ - * / ^ @、=、<=、>=、"
    "[ ]、sin や sum などの関数です。掛け算の * は省けません。"
)


# 名前と数. 例に, 書いた物が全て残っているかを比べる単位
WORDS = re.compile(
    r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[^\W\d]\w*"
)


def written_words(text: str) -> tuple[str, ...]:
    """
    行に書いた名前と数を, 順に取り出す関数

    Parameters
    ----------
    text: str
        行

    Returns
    ----------
    words: tuple[str, ...]
        名前と数 (数は, 書き方が違っても値が同じなら同じ文字にする)
    """
    words = tuple(
        f"{float(word):g}" if word[0].isdigit() or word[0] == "." else word
        for word in WORDS.findall(text.replace("..", " "))
    )

    return words


def lost_words(line: str, example: str) -> list[str]:
    """
    書いた行の名前と数のうち, 直した行の例に残っていないものを返す関数

    # の後に移したものは読まれないので, 消えたものに数える

    Parameters
    ----------
    line: str
        書いた行
    example: str
        直した行の例

    Returns
    ----------
    lost: list[str]
        消えた名前と数 (同じものを 2 回書いて 1 回に減ったときも含む)
    """
    lost = list((
        Counter(written_words(line.split("#")[0]))
        - Counter(written_words(example.split("#")[0]))
    ).elements())

    return lost


def kind_hint(text: str, known: Iterable[str] = ()) -> str:
    """
    行に書いた語から, まだ書けない種類の案内を返す関数

    Parameters
    ----------
    text: str
        「式で使うもの」の 1 行 (名前には何を付けてもよいので, 区切りの後だけ
        を見る)
    known: Iterable[str] = ()
        データや, ほかの行で付けた名前 (「グラフ」という名前の列を, グラフを
        受け取るモデルと間違えない)

    Returns
    ----------
    hint: str
        案内 (当てはまる語が無ければ空)
    """
    plain = re.sub(r"^(?!(?:for|while)\b)[^:=]*[:=]", "", text.split("#")[0],
                   count=1)
    for name in known:
        plain = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", plain)
    hint = next((message for words, message in KINDS
                 if re.search(words, plain)), "")

    return hint


def symbol_hint(text: str) -> str:
    """
    式に書いた記号から, この画面での書き方を返す関数

    Parameters
    ----------
    text: str
        読めなかった式

    Returns
    ----------
    hint: str
        案内 (当てはまる記号が無ければ空)
    """
    hint = next((message for words, message in SYMBOLS
                 if re.search(words, text)), "")

    return hint


def bracket_hint(text: str) -> str:
    """
    括弧の数が合わないことを伝える関数

    Parameters
    ----------
    text: str
        読めなかった式

    Returns
    ----------
    hint: str
        足りない括弧か多い括弧と, その数 (合っていれば空)
    """
    hint = ""
    for opened, closed in ("()", "[]"):
        gap = text.count(opened) - text.count(closed)
        if gap and not hint:
            hint = (f"括弧「{closed}」が {gap} つ足りません。" if gap > 0 else
                    f"括弧「{closed}」が {-gap} つ多くあります。")

    return hint


def function_hint(message: str) -> Optional[str]:
    """
    使えない関数の文を, 名前から分かる案内に替える関数

    Parameters
    ----------
    message: str
        「〜 という関数は使えません。」で始まる文

    Returns
    ----------
    hint: Optional[str]
        案内 (数式で普通に使う関数でなければ None)
    """
    # 元の文に, 同じ値になる書き方が付いている関数
    name = message.split(" ")[0]
    if name in OTHER_NAMES:
        return message
    if name in WRAPPED:
        return f"{name} という関数は、まだ使えません。{WRAPPED[name]}"
    if name not in FUNCTION_WAYS:
        return None
    way = FUNCTION_WAYS[name]
    hint = f"{name} という関数は、まだ使えません。" + (
        f"{way} と書くと、同じ値になります。" if way else ""
    )

    return hint


def misused_text(name: str) -> str:
    """
    文字の列を, 数の列のように式で使っていることを伝える文を作る関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    text: str
        直す所の文
    """
    text = (
        f"{name} は、入れたデータの表の、文字の列です。式でそのまま使えるのは、数"
        "の列と、同じ値が何度も出てきて、種類が 2 から "
        f"{MAX_NAMES:,} までの文字の列です。文の中身を使うなら、「{TEXT_EXAMPLE}"
        f"」の行を足して、式では T({name}) と書いてください。"
    )

    return text
