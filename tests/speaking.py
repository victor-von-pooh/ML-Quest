# 言語モデルの調整の課題で使う, 手元で作る小さな言語モデルと, 規則から作る表と
# 会話 (テストで使う). 問いは数字の並びで, 答えは最後の数字を決めた形で書いた
# もの
import json
from pathlib import Path
import random
from typing import Optional

import pandas as pd
import pytest

from ml_quest import answer, attach_data, get_value, new_problem, questions
from ml_quest.compose_language_drafts import LARGE_MODEL, SMALL_MODEL

# 役割の場所
PART = "ml.parts.0"

# 学ぶ答えの出どころから, 手がかり
CLUES = {"answers": "labels", "preference": "human", "distill": "teacher",
         "texts": "self"}

# 語彙 (1 文字が 1 つの番号). 問いは「>」で終わる
LETTERS = "0123456789>"
END, UNKNOWN = "<end>", "<unk>"

# 調整の課題の表の列ごとの, 最後の数字から答えを作る決まり
ANSWERS = {"answer": "{0}{0}{0}", "chosen": "{0}", "rejected": "{0}{0}"}

# 会話の 2 つ目の問い. 1 つ目の問いの最後の数字を, もう一度答える. 数字が入って
# いないので, 前の発言を読まないと答えられない
AGAIN = "0>"

# 対話の書き方. 発言を並べ, assistant の発言の後ろにだけ, 終わりの印を付ける
CHAT = (
    "{% for message in messages %}{{ message.content }}"
    "{% if message.role == 'assistant' %}" + END + "{% endif %}{% endfor %}"
)


def questions_of(count: int, seed: int) -> list[str]:
    """
    長さの違う数字の並びの問いを作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        種

    Returns
    ----------
    asks: list[str]
        例: 3172> (最後の数字は 0 でない)
    """
    dice = random.Random(seed)
    asks = ["".join(str(dice.randrange(1, 10))
                    for _ in range(dice.randint(2, 5))) + ">"
            for _ in range(count)]

    return asks


def write_talks(root: Path, count: int = 1200) -> Path:
    """
    問いと答えの表を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    count: int = 1200
        件数

    Returns
    ----------
    path: Path
        CSV のファイル (問い, 3 つの答え, 続けて書いた文, 数の列)
    """
    asks = questions_of(count, 1)
    rows = {name: [form.format(ask[-2]) for ask in asks]
            for name, form in ANSWERS.items()}
    path = root / "talks.csv"
    pd.DataFrame({
        "question": asks, **rows,
        "talk": [ask + text for ask, text in zip(asks, rows["answer"])],
        "score": [index / count for index in range(count)]
    }).to_csv(path, index=False)

    return path


def spoken(*texts: str) -> list[dict]:
    """
    user から交互に話す会話を作る関数

    Parameters
    ----------
    texts: str
        発言の文

    Returns
    ----------
    messages: list[dict]
        role と content の辞書の並び
    """
    messages = [
        {"role": ("user", "assistant")[place % 2], "content": text}
        for place, text in enumerate(texts)
    ]

    return messages


def write_rows(path: Path, rows: list[dict]) -> Path:
    """
    1 行に 1 件の JSONL を書く関数

    Parameters
    ----------
    path: Path
        ファイル
    rows: list[dict]
        件ごとの列の値

    Returns
    ----------
    path: Path
        書いたファイル
    """
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    return path


def write_dialogues(
    root: Path, kind: str, count: int = 1200, parted: bool = False
) -> Path:
    """
    2 往復の会話の JSONL を書く関数

    Parameters
    ----------
    root: Path
        書く場所
    kind: str
        学ぶ答えの出どころ (preference なら, 2 つ目の答えだけが違う会話の組)
    count: int = 1200
        件数
    parted: bool = False
        2 つ目の問いまでを prompt の列に分け, 続きの答えだけを completion (選好
        ペアなら chosen と rejected) の列に入れるか

    Returns
    ----------
    path: Path
        ファイル
    """
    names = {"messages": ("answer", "answer")} if kind != "preference" else {
        "chosen": ("chosen", "chosen"), "rejected": ("chosen", "rejected")
    }
    rows = [
        {name: spoken(ask, ANSWERS[first].format(ask[-2]),
                      AGAIN, ANSWERS[last].format(ask[-2]))
         for name, (first, last) in names.items()}
        for ask in questions_of(count, 1)
    ]
    if parted:
        rows = [
            {"prompt": next(iter(row.values()))[:3],
             **{name.replace("messages", "completion"): talk[3:]
                for name, talk in row.items()}} for row in rows
        ]
    path = write_rows(root / "talks.jsonl", rows)

    return path


def save_speaker(
    root: Path, width: int = 64, steps: int = 200, spare: int = 0,
    letters: str = LETTERS, chat: Optional[str] = None
) -> Path:
    """
    小さな言語モデルと tokenizer を, 学習済みの重みの代わりに保存する関数

    Parameters
    ----------
    root: Path
        保存する場所
    width: int = 64
        隠れ層の大きさ
    steps: int = 200
        先に学ばせる更新の回数. 最後の数字を, 3 件に 2 件ほどは 2 回, 残り
        は 1 回で答えるようになる
    spare: int = 0
        出力に足す, 使わない番号の数
    letters: str = LETTERS
        語彙の並び
    chat: Optional[str] = None
        対話の書き方 (無ければ, 問いのすぐ後に答えを続けるモデル)

    Returns
    ----------
    path: Path
        保存したフォルダ
    """
    torch = pytest.importorskip("torch")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    vocab = {letter: index
             for index, letter in enumerate([*letters, END, UNKNOWN])}
    inner = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab=vocab, unk_token=UNKNOWN)
    )
    inner.pre_tokenizer = tokenizers.pre_tokenizers.Split("", "isolated")
    inner.decoder = tokenizers.decoders.Fuse()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=inner, eos_token=END, unk_token=UNKNOWN
    )
    tokenizer.chat_template = chat
    path = root / f"speaker-{width}-{spare}-{letters[0]}"
    tokenizer.save_pretrained(path)

    torch.manual_seed(0)
    network = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=len(vocab) + spare, hidden_size=width,
        intermediate_size=2 * width, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=64,
        tie_word_embeddings=True, pad_token_id=vocab[END], bos_token_id=None,
        eos_token_id=vocab[END]
    ))
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-3)
    dice, asks = random.Random(0), questions_of(64 * steps, 2)
    for step in range(steps):
        texts = [ask + ask[-2] * dice.choice((1, 2, 2))
                 for ask in asks[64 * step:64 * (step + 1)]]
        rows = [[vocab[letter] for letter in text] + [vocab[END]]
                for text in texts]
        longest = max(map(len, rows))
        ids = torch.tensor([row + [vocab[END]] * (longest - len(row))
                            for row in rows])
        labels = torch.tensor([row + [-100] * (longest - len(row))
                               for row in rows])
        optimizer.zero_grad()
        network(ids, labels=labels).loss.backward()
        optimizer.step()
    network.save_pretrained(path)

    return path


def tuned(
    kind: str, source: Path, copies: Path, student: Path,
    teacher: Optional[Path] = None
) -> dict:
    """
    問いに上から答えて, 言語モデルを調整する問題の設定を作る関数

    式は書かずに, 入った例の列とモデルの名前だけを書き替える

    Parameters
    ----------
    kind: str
        学ぶ答えの出どころ (CLUES のキー)
    source: Path
        手元の表
    copies: Path
        データをコピーする場所
    student: Path
        学習するモデル
    teacher: Optional[Path] = None
        教師のモデル

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # データを読むのは, 追加の依存の ML-EDA
    pytest.importorskip("ml_eda")
    problem = new_problem(kind)
    for key, value in (
        ("issue.kind", "build"),
        ("issue.pain", "決めた形で答えるモデルが欲しい。"),
        ("ml.use", True), (f"{PART}.keeps", ["model"]),
        (f"{PART}.materials", ["text"]), (f"{PART}.shapes", ["text"]),
        (f"{PART}.clues", [CLUES[kind]]), (f"{PART}.what", "問いへの答え"),
        (f"{PART}.baseline", "調整する前のモデル"),
        ("verification.success", "調整する前より良い"),
    ):
        problem = answer(problem, key, value)
    problem = attach_data(problem, str(source), copy_to=str(copies))
    names = get_value(problem, f"{PART}.compose.names")
    for old, new in (
        ("文 text", "文 talk"), (SMALL_MODEL, str(student)),
        (LARGE_MODEL, str(teacher))
    ):
        names = names.replace(old, new)
    problem = answer(problem, f"{PART}.compose.names", names)
    left = [item["id"] for item in questions(problem)
            if item["applies"] and item["required"] and not item["answered"]]
    assert left == []

    return problem
