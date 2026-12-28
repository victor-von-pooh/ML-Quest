# 役割「式で組み立てる」で, 会話 (user と assistant の発言の並び) の列をそのまま
# 学ぶときの, 会話の確認と, 書き出すコードの部分. 同じ読み方で, データを入れた
# 画面と学習のコードの両方が, 使えない会話の件数と理由を伝える
import inspect
from string import Template
from typing import Any, Optional

from ml_quest.compose_language import (
    asked_name, is_nested, talk_columns, talk_fronts
)
from ml_quest.compose_lines import Reading


def joined_talk(tools: Any, front: Any, value: Any) -> Optional[list]:
    """
    途中までの発言と, その続きを分けて入れた 2 つの値を, 1 つの会話につなぐ関
    数

    Parameters
    ----------
    tools: Any
        ml_eda.conversations
    front: Any
        途中までの発言の並び (ただの文なら, user の発言 1 つと読む)
    value: Any
        続きの発言の並び (ただの文なら, assistant の発言 1 つと読む)

    Returns
    ----------
    talk: Optional[list]
        発言の並び (どちらかを会話としても文としても読めなければ None). 続きに
        assistant の発言が無ければ, 途中までの発言の答えを正解にしないように,
        続きだけを返す (答えの無い会話として, 使わない理由が付く)
    """
    parts = []
    for role, item in (("user", front), ("assistant", value)):
        messages = tools.messages_of(item)
        if messages is None and not is_nested(item):
            messages = [{"role": role, "content": str(item)}]
        parts.append(messages)
    if None in parts:
        return None
    asked, answered = parts
    talk = asked + answered if any(
        tools.role_of(message) == "assistant" for message in answered
    ) else answered

    return talk


def read_talks(
    tools: Any, columns: dict
) -> tuple[dict, dict, dict]:
    """
    会話の列を読み, 学習に使えない行を分ける関数

    Parameters
    ----------
    tools: Any
        ml_eda.conversations
    columns: dict
        会話の列の名前から, 行ごとの値 (2 つ以上なら, 同じ行の会話を比べる)

    Returns
    ----------
    talks: dict
        列の名前から, 行ごとの発言の並び (使えない会話は空)
    lost: dict
        使わない行の番号から, 理由
    changed: dict
        一部だけを使う行の番号から, 使い方
    """
    read = {name: [tools.read_conversation(value) for value in values]
            for name, values in columns.items()}
    lost, changed = {}, {}
    for row, items in enumerate(zip(*read.values())):
        fault = next((item.fault for item in items if item.fault), None)
        if fault is not None:
            lost[row] = tools.CONVERSATION_FAULTS[fault]
        elif len({tools.conversation_start(item.messages)
                  for item in items if len(items) > 1}) > 1:
            lost[row] = "組にした会話の、初めの user の発言までが違う"
        elif any(item.cut for item in items):
            changed[row] = "答えの無い最後の user の発言を除く"
    talks = {name: [item.messages for item in items]
             for name, items in read.items()}

    return talks, lost, changed


def counted_text(count: int, lost: dict, changed: dict) -> str:
    """
    使わない件と, 一部だけを使う件の数を伝える文を作る関数

    Parameters
    ----------
    count: int
        全ての件数
    lost: dict
        使わない件の番号から, 理由
    changed: dict
        一部だけを使う件の番号から, 使い方

    Returns
    ----------
    text: str
        画面の文 (全ての件をそのまま使うなら空)
    """
    texts = []
    for found, words in ((lost, "は使いません"),
                         (changed, "は一部だけを使います")):
        reasons = list(found.values())
        listed = "、".join(
            f"{reason}: {reasons.count(reason):,} 件"
            for reason in sorted(set(reasons), key=reasons.count, reverse=True)
        )
        if reasons:
            texts.append(f"{count:,} 件のうち {len(reasons):,} 件{words} "
                         f"({listed})。")
    text = "".join(texts)

    return text


# 途中までの発言と続きを分けた列を, つないで読み, 番号の並びにした後に分ける関
# 数
FRONT_PART = f'''

{inspect.getsource(joined_talk)}''' + '''

def join_fronts(cfg: Any, values: dict) -> dict:
    """
    途中までの発言と続きを分けた列を, 1 つの会話につなぐ関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences)
    values: dict
        分割 1 つの, 名前を付けたデータ (会話の列は, 入れたままの値)

    Returns
    ----------
    joined: dict
        続きの列を, 初めからの会話に替えたデータ
    """
    joined = dict(values)
    for item in cfg.compose.sequences.values():
        if "scored" in item and "prompt" in item:
            pairs = zip(values[item["prompt"]], values[item["answer"]])
            joined[item["answer"]] = [
                joined_talk(conversations, front, value)
                for front, value in pairs
            ]

    return joined


def split_fronts(cfg: Any, values: dict, ids: dict, lost: dict) -> None:
    """
    つないだ会話の番号の並びを, 続きの列の 1 つ目の assistant の発言の始まりで
    2 つに分ける関数

    途中までの列にある assistant の発言は, 読ませるだけにする

    Parameters
    ----------
    cfg: Any
        config (compose.sequences と language)
    values: dict
        分割 1 つの, 名前を付けたデータ (会話の列は, 入れたままの値)
    ids: dict
        続きの列の名前から, つないだ会話の番号の並びと, 正解にする所の印 (分
        けた並びに替え, 途中までの列を足す)
    lost: dict
        使わない件の番号から, 理由 (続きの列の発言が入らない件などを足す)

    Returns
    ----------
    None
    """
    limit = int(cfg.language.max_tokens)
    items = {item["answer"]: item for item in cfg.compose.sequences.values()
             if "scored" in item and "prompt" in item}
    for name, item in items.items():
        front, mark = item["prompt"], item["scored"]
        ids.setdefault(front, [[] for _ in values[front]])
        for row, value in enumerate(values[front]):
            if row in lost:
                continue
            asked = sum(conversations.role_of(message) == "assistant"
                        for message in conversations.messages_of(value) or [])
            whole, marks = ids[name][row], ids[mark][row]
            starts = [place for place, scored in enumerate(marks)
                      if scored and not marks[place - 1]]
            if len(starts) <= asked:
                lost[row] = f"トークンの数が上限の {limit} を超える"
                continue
            start = starts[asked]
            if ids[front][row] not in ([], whole[:start]):
                lost[row] = "組にした会話の、答えの前までが違う"
                continue
            ids[front][row] = whole[:start]
            ids[name][row], ids[mark][row] = whole[start:], marks[start:]
'''

# 会話の列を番号の並びにする関数
TALK_PART = Template(f'''

{inspect.getsource(read_talks)}''' + '''

def number_talks(cfg: Any, tokenizer: Any, values: dict) -> tuple:
    """
    会話の列を, 番号の並びと, assistant の発言だけが 1 の印にする関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences と language)
    tokenizer: Any
        tokenizer
    values: dict
        分割 1 つの, 名前を付けたデータ (会話の列は, 入れたままの値)

    Returns
    ----------
    ids: dict
        会話の列の名前から番号の並び, 印の列の名前から印 (使わない件は空)
    lost: dict
        使わない件の番号から, 理由
    changed: dict
        一部だけを使う件の番号から, 使い方
    """
    limit = int(cfg.language.max_tokens)$joining
    marks = {item["answer"]: item["scored"]
             for item in cfg.compose.sequences.values() if "scored" in item}
    talks, lost, changed = read_talks(conversations, {
        name: $given[name] for name in marks
    })
    rows = [row for row in range(len(talks[next(iter(marks))]))
            if row not in lost]
    ids = {}
    for name, mark in marks.items():
        # 2 つの会話を比べる式では, 長い会話を縮めずに, 組ごと除く
        try:
            found = number_conversations(
                tokenizer, [talks[name][row] for row in rows], limit,
                shorten=len(marks) == 1
            )
        except ValueError as error:
            # 学習の画面は, 止まった理由に最後の 1 行を出す
            stop("このモデルでは、データの会話を学べません。", [
                f"{error}今のモデルは {tokenizer.name_or_path} です。モデルの"
                "名前は、問題の設定の「式で使うものは何ですか」で書き替えて、同"
                "じ場所に書き出し直してください。"
            ])
        ids[name] = [[] for _ in talks[name]]
        ids[mark] = [[] for _ in talks[name]]
        for row, item in zip(rows, found):
            ids[name][row], ids[mark][row] = item.ids, item.scored
            if item.fault is not None:
                lost.setdefault(row, (
                    f"トークンの数が上限の {limit} を超える"
                    if item.fault == "long" else NUMBER_FAULTS[item.fault]
                ))
            elif item.cut:
                changed[row] = (f"上限の {limit} トークンに入る所までの往復を"
                                "使う")$splitting
    changed = {row: how for row, how in changed.items() if row not in lost}

    return ids, lost, changed
''')


def talk_part(reading: Reading) -> str:
    """
    書き出すコードの, 会話の列を番号の並びにする関数を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (会話の行が 1 つ以上)

    Returns
    ----------
    text: str
        会話を読む関数と, 番号の並びにする関数
    """
    parted = has_fronts(reading)
    text = FRONT_PART * parted + TALK_PART.substitute(
        joining="\n    joined = join_fronts(cfg, values)" * parted,
        given="joined" if parted else "values",
        splitting="\n    split_fronts(cfg, values, ids, lost)" * parted
    )

    return text


def has_talks(reading: Reading) -> bool:
    """
    会話の行があるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    found: bool
        1 つでもあれば True
    """
    found = bool(talk_columns(reading))

    return found


def has_fronts(reading: Reading) -> bool:
    """
    途中までの発言と続きを, 別の列に分けた会話の行があるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    found: bool
        1 つでもあれば True
    """
    found = any(front is not None for front in talk_fronts(reading).values())

    return found


def has_texts(reading: Reading) -> bool:
    """
    文の行があるかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    found: bool
        1 つでもあれば True (会話の行だけなら False)
    """
    found = any("scored" not in item for item in reading.sequences.values())

    return found


def asked_talk(reading: Reading) -> Optional[str]:
    """
    同じ始まりの会話をまとめるときに見る列の, 式での名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    name: Optional[str]
        会話の列か, その前に付ける列 (文の問いの列でまとめるか, 文も会話も無け
        れば None)
    """
    name = asked_name(reading) if reading.sequences else None
    name = name if name in talk_columns(reading) else None

    return name
