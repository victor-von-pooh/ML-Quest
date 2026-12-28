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
policy: 既製のモデル {SMALL_MODEL}, LoRA 8""",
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
policy: 既製のモデル {SMALL_MODEL}, LoRA 8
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
teacher: 既製のモデル {LARGE_MODEL}, 固定
student: 既製のモデル {SMALL_MODEL}, LoRA 8""",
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
policy: 既製のモデル {SMALL_MODEL}, LoRA 8""",
        "terms": "文の続き: ce(policy(doc, doc_mask), doc_labels)",
        "measures": "perplexity: exp(ce(policy(doc, doc_mask), doc_labels))"
    },
}


def drafted_kind(fields: Mapping[str, Optional[str]]) -> Optional[str]:
    """
    3 つの欄の今の中身が, 手を入れていない例かを返す関数

    Parameters
    ----------
    fields: Mapping[str, Optional[str]]
        欄の名前 (names, terms, measures) から, 今の答え

    Returns
    ----------
    kind: Optional[str]
        例の名前 (DRAFTS のキー. 1 つの欄でも違えば None)
    """
    written = {name: str(text or "").strip() for name, text in fields.items()}
    kind = next((kind for kind, draft in DRAFTS.items() if written == draft),
                None)

    return kind
