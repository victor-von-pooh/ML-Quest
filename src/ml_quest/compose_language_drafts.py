# 役割「式で組み立てる」の 3 つの欄に入れる, 続きを書く形の言語モデルの調整の
# 式の例. 課題の形の答え (手がかり) に合う例を選び, 使う人は列とモデルの名前
# だけを書き替える. 問いの答えから決めるので, 問題の設定のモジュールを読まない
import re
import unicodedata
from typing import Mapping, NamedTuple, Optional

from ml_quest.compose_names import free_name

# 例で使う, 学習するモデルと教師のモデル (Hugging Face の名前)
SMALL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# 例の先頭の行 (# で始まる行は読み飛ばす)
FIRST = "# 列の名前とモデルの名前を、自分のものに書き替えてください"

# 正解のトークンのある位置だけで数えた割合
RATIO = "count({0}) / count({1}_labels >= 0)"

# 答えの出どころ (form.language_kind の値) から, 3 つの欄の例
DRAFTS: dict[str, dict[str, str]] = {
    # 問いと正解の答えの表
    "answers": {
        "names": f"""{FIRST}
qa: 文 question に続けて answer
policy: 学習済みのモデル {SMALL_MODEL}, LoRA 8""",
        "terms": "正解の答え: ce(policy(qa, qa_mask), qa_labels)",
        "measures": "正解のトークンを選んだ割合 (大きいほど良い): "
        + RATIO.format("argmax(policy(qa, qa_mask), dim=-1) == qa_labels",
                       "qa")
    },
    # 問いと, 選ばれた答えと, 選ばれなかった答えの表. 選好の式だけでは, 選ば
    # れた答えも一緒に出にくくなることがあるので, 正解としても学ぶ
    "preference": {
        "names": f"""{FIRST}
good: 文 question に続けて chosen
bad: 文 question に続けて rejected
policy: 学習済みのモデル {SMALL_MODEL}, LoRA 8
base: policy の調整の前
good_gain = logp(policy(good, good_mask), good_labels) \
- logp(base(good, good_mask), good_labels)
bad_gain = logp(policy(bad, bad_mask), bad_labels) \
- logp(base(bad, bad_mask), bad_labels)""",
        "terms": """選好: mean(softplus(-0.1 * (good_gain - bad_gain)))
選ばれた答え: ce(policy(good, good_mask), good_labels)""",
        "measures": "選ばれた答えの方が出やすくなった割合 (大きいほど良い): "
        "mean(good_gain > bad_gain)"
    },
    # 問いと, 教師に点を付けさせる答えの表
    "distill": {
        "names": f"""{FIRST}
qa: 文 question に続けて answer
teacher: 学習済みのモデル {LARGE_MODEL}, 固定
student: 学習済みのモデル {SMALL_MODEL}, LoRA 8""",
        "terms": "教師との違い: kl(teacher(qa, qa_mask), "
        "student(qa, qa_mask), qa_labels >= 0)",
        "measures": "教師と同じトークンを選ぶ割合 (大きいほど良い): "
        + RATIO.format("where(qa_labels >= 0, argmax(teacher(qa, qa_mask), "
                       "dim=-1) == argmax(student(qa, qa_mask), dim=-1), 0)",
                       "qa")
    },
    # 文だけの表
    "texts": {
        "names": f"""{FIRST}
doc: 文 text
policy: 学習済みのモデル {SMALL_MODEL}, LoRA 8""",
        "terms": "文の続き: ce(policy(doc, doc_mask), doc_labels)",
        "measures": "perplexity (小さいほど良い): "
        "exp(ce(policy(doc, doc_mask), doc_labels))"
    },
}


# 会話 (発言の並び) の列があるデータで, 文の行の代わりに入れる行. 列の名前の決ま
# らない所は {0}
TALKS = {
    "answers": {"qa: 文 question に続けて answer": "qa: 会話 {0}"},
    "preference": {"good: 文 question に続けて chosen": "good: 会話 {0}",
                   "bad: 文 question に続けて rejected": "bad: 会話 {0}"},
    "distill": {"qa: 文 question に続けて answer": "qa: 会話 {0}"},
    "texts": {"doc: 文 text": "doc: 会話 {0}"},
}

# 途中までの発言が別の列にあるデータの, その列の名前
FRONT = "prompt"

# アプリが式を作るときの, 例の先頭の行
MATCHED = "# 入れたデータの列に合わせてあります"

# 質問, 答え, 選ばれた答え, 選ばれなかった答え, 文だけ, 会話の列によく使われる名前
# (公開の調整用のデータでよく見る順)
ASKING_WORDS = ("question", "instruction", "prompt", "query", "input",
                "context", "problem", "質問", "問い", "問題", "指示", "入力",
                "資料", "文脈")
REPLY_WORDS = {
    "answers": ("answer", "response", "output", "completion", "solution",
                "ground_truth", "ideal", "答え", "回答", "応答", "返答", "解答",
                "出力", "正解", "正答"),
    "preference": ("chosen", "選ばれた答え", "良い答え", "良い回答"),
    "texts": ("text", "content", "body", "article", "document", "文", "文章",
              "本文"),
}
REPLY_WORDS["distill"] = REPLY_WORDS["answers"]
REFUSED_WORDS = ("rejected", "選ばれなかった答え", "悪い答え", "悪い回答")
TALK_WORDS = ("messages", "conversations", "conversation", "dialogue",
              "dialog", "会話", "対話")

# よく使われる名前に付いていても, 同じものを指す言葉. ほかの言葉が付いた列は,
# answer_id や wrong_answer や user_answer のように別のものかもしれないので, 選ばずに
# 聞く
PLAIN_WORDS = {"text", "gold", "final", "full", "correct", "expected",
               "reference"}
PLAIN_ENDS = re.compile("^(?:正解の|正しい|模範)?(.+?)(?:の?(?:本文|文章|内容|文))?$")

# 質問の列では, 誰が書いたかの言葉が付いていても同じ
ASKED_BY = ("user", "human")

# 行の番号の列の名前 (正解番号や answer_number のような答えの列は除かない)
NUMBER_NAMES = {"id", "idx", "index", "uuid", "no", "number", "番号", "行番号",
                "通し番号"}

# 正解ではない答えの列の名前に入る言葉
DOUBT_WORDS = ("wrong", "incorrect", "rejected", "bad", "誤", "悪い", "不正解",
               "選ばれなかった")


class Words(NamedTuple):
    # 式に入れる列の, 式で使う名前 (要らない列は空か None)
    asking: tuple[str, ...]
    reply: str
    refused: Optional[str] = None

    # 元にするモデルと, 教師のモデル
    base: str = SMALL_MODEL
    teacher: str = LARGE_MODEL

    # 表の全ての列の, 式で使う名前 (例の中の名前と重なれば, 例の方を替える)
    names: tuple[str, ...] = ()


def word_parts(column: str) -> list[str]:
    """
    列の名前を, 言葉に分ける関数

    Parameters
    ----------
    column: str
        列の名前

    Returns
    ----------
    parts: list[str]
        小文字にした言葉の並び (例: userInput と user_input は user と input)
    """
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ",
                  unicodedata.normalize("NFKC", column))
    parts = re.findall(r"[a-z0-9]+|[^\W_a-z0-9]+", name.lower())

    return parts


def is_row_number(column: str) -> bool:
    """
    行の番号の列の名前かを返す関数

    Parameters
    ----------
    column: str
        列の名前

    Returns
    ----------
    numbered: bool
        id や番号のような名前か, question_id のように答えでないものの id か
    """
    parts = word_parts(column)
    replies = {*REPLY_WORDS["answers"], "correct", "option", "choice", "label"}
    numbered = "".join(parts) in NUMBER_NAMES or parts[-1:] == ["id"] and (
        not replies & {*parts})

    return numbered


def means_word(column: str, words: tuple[str, ...]) -> bool:
    """
    列の名前が, よく使われる名前に, 意味の変わらない言葉だけを足したものかを返す関数

    Parameters
    ----------
    column: str
        列の名前
    words: tuple[str, ...]
        よく使われる名前

    Returns
    ----------
    means: bool
        例: answer に対して, final_answer は True, wrong_answer と answer_id は
        False
    """
    parts = [part if part in words else PLAIN_ENDS.sub(r"\1", part)
             for part in word_parts(column)]
    means = any(part in words for part in parts) and all(
        part in words or part in PLAIN_WORDS for part in parts)

    return means


def named_word(
    columns: list[str], words: tuple[str, ...], beside: tuple[str, ...] = ()
) -> Optional[str]:
    """
    よく使われる名前の列を 1 つ選ぶ関数

    Parameters
    ----------
    columns: list[str]
        選べる列の名前
    words: tuple[str, ...]
        よく使われる名前
    beside: tuple[str, ...] = ()
        ほかに, 付いていても同じものを指す言葉 (chosen_response の response)

    Returns
    ----------
    column: Optional[str]
        列の名前 (同じ名前の列が無ければ, 同じ意味の名前の列. answer と
        ground_truth のように 2 つ以上あるか, 1 つも無ければ None)
    """
    found = [name for name in columns if "_".join(word_parts(name)) in words]
    found = found or [name for name in columns
                      if means_word(name, (*words, *beside))
                      and not means_word(name, beside)]
    column = found[0] if len(found) == 1 else None

    return column


def only_column(columns: list[str]) -> Optional[str]:
    """
    行の番号のほかに, 列が 1 つだけなら返す関数

    Parameters
    ----------
    columns: list[str]
        列の名前

    Returns
    ----------
    column: Optional[str]
        その列 (2 つ以上あるか, 間違った答えの列なら, どれを使うかは中身を知る人にしか
        分からないので None)
    """
    kept = [name for name in columns if not is_row_number(name)]
    doubted = any(word in part for name in kept for part in word_parts(name)
                  for word in DOUBT_WORDS)
    column = kept[0] if len(kept) == 1 and not doubted else None

    return column


def guessed_reply(
    kind: str, columns: list[str], talks: Mapping[str, bool]
) -> tuple[Optional[str], Optional[str]]:
    """
    学ぶ文の列を, 列の名前から決める関数

    Parameters
    ----------
    kind: str
        例の名前 (DRAFTS のキー)
    columns: list[str]
        表の全ての列の名前 (数の列も, 文として学べる)
    talks: Mapping[str, bool]
        会話の入った列の名前から, 途中からの会話だけが入っているか

    Returns
    ----------
    reply: Optional[str]
        正解か, 選ばれた答えか, 学ぶ文の列 (決まらなければ None)
    refused: Optional[str]
        選ばれなかった答えの列 (要らないか, 決まらなければ None)
    """
    if kind == "preference":
        # 取り違えると逆を学ぶので, 名前から決まったときだけ使う
        reply, refused = (named_word(columns, words, REPLY_WORDS["answers"])
                          for words in (REPLY_WORDS[kind], REFUSED_WORDS))
        return reply, refused

    # 途中からの会話は, 前の発言の列も要るので後. 文の続きを学ぶなら, 文の列が先
    spoken = named_word(sorted(talks, key=lambda name: talks[name]),
                        TALK_WORDS)
    written = named_word(columns, REPLY_WORDS[kind])
    reply = (written or spoken) if kind == "texts" else (spoken or written)
    alone = only_column(columns)
    if reply is None and (kind == "texts" or alone in talks):
        reply = alone

    return reply, None


def guessed_asking(columns: list[str], barred: list[str]) -> list[str]:
    """
    モデルに渡す文の列を, 列の名前から決める関数

    Parameters
    ----------
    columns: list[str]
        学ぶ文の列を除いた, 表の列の名前
    barred: list[str]
        そのうち, 学ぶ文の列とつなげられない列

    Returns
    ----------
    asking: list[str]
        列の名前 (指示と入力のように 2 つ以上のこともある. 決まらなければ空)
    """
    free = [name for name in columns if name not in barred]
    asking = [name for name in free
              if "_".join(word_parts(name)) in ASKING_WORDS]
    found = named_word(free, ASKING_WORDS, ASKED_BY) or only_column(columns)
    if not asking and found is not None and found not in barred:
        asking = [found]

    return asking


def source_of(
    words: Words, column: str, talks: Mapping[str, bool]
) -> str:
    """
    文か会話の行の, 名前の後に書く中身を作る関数

    Parameters
    ----------
    words: Words
        式に入れる列
    column: str
        学ぶ文の列の, 式で使う名前
    talks: Mapping[str, bool]
        会話の入った列の名前から, 途中からの会話だけが入っているか

    Returns
    ----------
    source: str
        例: 文 question に続けて answer, 会話 messages
    """
    row = "会話" if column in talks else "文"
    asked = words.asking if talks.get(column, True) else ()
    source = (f"{row} {', '.join(asked)} に続けて {column}" if asked
              else f"{row} {column}")

    return source


def renamed_draft(
    draft: dict[str, str], taken: tuple[str, ...]
) -> tuple[dict[str, str], dict[str, str]]:
    """
    例の中で決めた名前のうち, 表の列と重なるものを替える関数

    Parameters
    ----------
    draft: dict[str, str]
        欄の名前から, 例
    taken: tuple[str, ...]
        表の列の, 式で使う名前

    Returns
    ----------
    renamed: dict[str, str]
        欄の名前から, 名前を替えた例
    names: dict[str, str]
        例の中の名前から, 替えた後の名前
    """
    own = re.findall(r"^(\w+)(?=:| =)", draft["names"], re.MULTILINE)
    used, names = {*taken, *own}, {}
    for name in own:
        clash = {name, f"{name}_mask", f"{name}_labels"} & {*taken}
        names[name] = free_name([f"{name}_2"], used) if clash else name
        used.add(names[name])
    renamed = {
        field: re.sub(r"(?<!\w)(\w+?)(?=(?:_mask|_labels)?(?!\w))",
                      lambda found: names.get(found[1], found[1]), text)
        for field, text in draft.items()
    }

    return renamed, names


def filled_draft(
    kind: str, words: Words, talks: Mapping[str, bool]
) -> dict[str, str]:
    """
    例の列とモデルの名前を, 決まったものに替える関数

    Parameters
    ----------
    kind: str
        例の名前 (DRAFTS のキー)
    words: Words
        式に入れる列とモデル
    talks: Mapping[str, bool]
        会話の入った列の名前から, 途中からの会話だけが入っているか

    Returns
    ----------
    draft: dict[str, str]
        欄の名前から式
    """
    draft, names = renamed_draft(DRAFTS[kind], words.names)
    for row, column in zip(TALKS[kind], (words.reply, words.refused)):
        name, example = row.split(":", 1)
        draft["names"] = draft["names"].replace(
            f"{names[name]}:{example}",
            f"{names[name]}: {source_of(words, str(column), talks)}")
    for before, after in ((FIRST, MATCHED), (SMALL_MODEL, words.base),
                          (LARGE_MODEL, words.teacher)):
        draft["names"] = draft["names"].replace(before, after)

    return draft


def draft_of(
    kind: str, talks: Optional[Mapping[str, bool]] = None,
    words: Optional[Words] = None
) -> dict[str, str]:
    """
    入れたデータに合う, 3 つの欄の例を返す関数

    Parameters
    ----------
    kind: str
        例の名前 (DRAFTS のキー)
    talks: Optional[Mapping[str, bool]] = None
        データの, 会話の入った列の式で使う名前から, 途中からの会話だけが入って
        いるか
    words: Optional[Words] = None
        アプリが式を作る課題の, 式に入れる列とモデル (使う人が自分で組み立てる課題な
        ら None)

    Returns
    ----------
    draft: dict[str, str]
        欄の名前から, 例. 会話の列があれば, 問いと答えの列の代わりに, その列
        の名前を入れた「会話」の行にする
    """
    if words is not None:
        return filled_draft(kind, words, talks or {})
    draft = dict(DRAFTS[kind])
    if not talks:
        return draft
    for row, talk in TALKS[kind].items():
        wanted = row.split()[-1] if kind == "preference" else None
        draft["names"] = draft["names"].replace(
            row, talk.format(talk_body(talks, wanted))
        )

    return draft


def talk_body(talks: Mapping[str, bool], wanted: Optional[str]) -> str:
    """
    「会話」の後に書く, 列の名前を決める関数

    Parameters
    ----------
    talks: Mapping[str, bool]
        会話の入った列の名前から, 途中からの会話だけが入っているか
    wanted: Optional[str]
        選好ペアの列の名前に入る語 (選好ペアでなければ None)

    Returns
    ----------
    body: str
        例: messages, prompt に続けて chosen
    """
    # 問いを分けたデータでは, 問いの列の名前は prompt のことが多い. 見つからな
    # いときも prompt と書き, 使う人に書き替えてもらう
    asks = [name for name in talks
            if name.lower() == FRONT and not talks[name]]
    others = [name for name in talks if name not in asks]
    if wanted is None:
        # 初めからの会話の列を先に選ぶ. 選ばれなかった会話は後に回す
        others.sort(key=lambda name: ("reject" in name.lower(), talks[name]))
        column = next(iter(others), "completion")
    else:
        # 選ばれた会話と選ばれなかった会話は, 取り違えると逆を学ぶので, 名前
        # で分からなければ, 列の名前を書き替えてもらう
        column = next((name for name in others if wanted in name.lower()),
                      wanted)
    parted = talks.get(column, bool(asks) or any(talks.values()))
    body = f"{next(iter(asks), FRONT)} に続けて {column}" if parted else column

    return body


def drafted_kind(
    fields: Mapping[str, Optional[str]],
    talks: Optional[Mapping[str, bool]] = None,
    words: Optional[Words] = None
) -> Optional[str]:
    """
    3 つの欄の今の中身が, 手を入れていない例かを返す関数

    Parameters
    ----------
    fields: Mapping[str, Optional[str]]
        欄の名前 (names, terms, measures) から, 今の答え
    talks: Optional[Mapping[str, bool]] = None
        データの, 会話の入った列の式で使う名前から, 途中からの会話だけが入って
        いるか
    words: Optional[Words] = None
        アプリが式を作る課題の, 式に入れる列とモデル

    Returns
    ----------
    kind: Optional[str]
        例の名前 (DRAFTS のキー. 1 つの欄でも違えば None)
    """
    written = {name: str(text or "").strip() for name, text in fields.items()}
    kind = next((kind for kind in DRAFTS
                 if written in (DRAFTS[kind], draft_of(kind, talks),
                                draft_of(kind, talks, words))), None)

    return kind
