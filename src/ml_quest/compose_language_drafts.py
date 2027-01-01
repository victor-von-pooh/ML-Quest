# 役割「式で組み立てる」の 3 つの欄に入れる, 続きを書く形の言語モデルの調整の
# 式の例. 課題の形の答え (手がかり) に合う例を選び, 使う人は列とモデルの名前
# だけを書き替える. 問いの答えから決めるので, 問題の設定のモジュールを読まない
from typing import Mapping, Optional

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
        "measures": "正解のトークンを選んだ割合 (大きいほど良い、最良 1): "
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
        "measures": "選ばれた答えの方が出やすくなった割合 (大きいほど良い、最良"
        " 1): mean(good_gain > bad_gain)"
    },
    # 問いと, 教師に点を付けさせる答えの表
    "distill": {
        "names": f"""{FIRST}
qa: 文 question に続けて answer
teacher: 学習済みのモデル {LARGE_MODEL}, 固定
student: 学習済みのモデル {SMALL_MODEL}, LoRA 8""",
        "terms": "教師との違い: kl(teacher(qa, qa_mask), "
        "student(qa, qa_mask), qa_labels >= 0)",
        "measures": "教師と同じトークンを選ぶ割合 (大きいほど良い、最良 1): "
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
        "measures": "perplexity: exp(ce(policy(doc, doc_mask), doc_labels))"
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


def draft_of(
    kind: str, talks: Optional[Mapping[str, bool]] = None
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

    Returns
    ----------
    draft: dict[str, str]
        欄の名前から, 例. 会話の列があれば, 問いと答えの列の代わりに, その列
        の名前を入れた「会話」の行にする
    """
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
    talks: Optional[Mapping[str, bool]] = None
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

    Returns
    ----------
    kind: Optional[str]
        例の名前 (DRAFTS のキー. 1 つの欄でも違えば None)
    """
    written = {name: str(text or "").strip() for name, text in fields.items()}
    kind = next((kind for kind in DRAFTS
                 if written in (DRAFTS[kind], draft_of(kind, talks))), None)

    return kind
