# 役割「式で組み立てる」で, 学習済みの言語モデルを調整するときの, 書き出すコードの
# 部分. 文の列をモデルと同じ tokenizer で番号の並びにし, 学習の前と後に, 学習に
# 使っていない問いへ実際に答えを書かせる
import inspect
import json
from pathlib import Path
from string import Template
from typing import Any, Optional

import yaml

from ml_quest.compose_language import (
    is_nested, learned_names, ready_names, talk_fronts, writing_names
)
from ml_quest.compose_joints import (
    JOINT_LISTED, JOINT_LOST, JOINT_PART, JOINT_USES, joint_config
)
from ml_quest.compose_lines import Reading
from ml_quest.compose_talks import (
    asked_talk, counted_text, has_fronts, has_talks, has_texts, talk_part
)

# 学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の機能の名前 (LoRA
# を使うときは 2 つ目も)
LANGUAGE_LIBRARY = "huggingface"
LORA_LIBRARY = "peft"

# 学習率 (LoRA の足した重みだけを学習するときと, 全ての重みを学習するとき).
# 学習済みのモデルの重みは, 大きく動かすと元の能力が崩れる
LORA_RATE = 2e-4
WHOLE_RATE = 2e-5

# 更新の回数の目安と, エポック数の下と上. 学習済みのモデルの調整は少ない回数で終わ
# り, 何度も同じ文を見せると, 覚えるだけになる
LANGUAGE_UPDATES = 600
LANGUAGE_EPOCHS = (1, 20)

# 1 回にモデルに渡す件数と, 勾配を貯める回数. 語彙の数だけ出力があってメモリを
# 使うので, 少なく渡して貯める
LANGUAGE_BATCH = 4
GATHERED = 2

# データの分析の段階の手順に足す, 文の列の書き出し方と分け方
LANGUAGE_TEXTS = (
    "文の列は、文のまま書き出してください (番号の並びにするのは `train.py` で"
    "す)。"
)
JOINT_GROUPS = (
    "分割は、同じ資料や同じ問いの行がいつも同じ側に入るように、問いにつなぐ列"
    "の 1 つでグループごとにしてください (画面では、初めからそうなっています)。"
)
LANGUAGE_GROUPS = (
    "分割は、同じ問いの行がいつも同じ側に入るように、問いの列でグループごとにし"
    "てください (画面では、初めからそうなっています)。"
)
TALK_TEXTS = (
    "会話の列は、発言の並びのまま書き出してください (番号の並びにするのは "
    "`train.py` です)。"
)
TALK_GROUPS = (
    "分割は、同じ始まりの会話がいつも同じ側に入るように、会話の列でグループごと"
    "にしてください (画面では、初めからそうなっています)。"
)

# config の学習の節に足す行
TRAINER_LINES = f'''\
  # 1 回の更新に使う件数は, data.batch_size にこの数を掛けたもの
  accumulate_grad_batches: {GATHERED}
  grad_clip_norm: 1.0
  # 学習した重みだけを保存 (LoRA なら, 足した重みだけ)
  checkpoint:
    trainable_only: true
    final_trainable_only: true
'''

# config の文の節
CHAT_LINES = '''\
  # 問いを, モデルの対話の書き方で包むか. auto なら, 書き方を持つモデルだけ
  chat: auto
'''
LANGUAGE_CONFIG = Template('''
# 文の扱い
language:
$chat  # $long
  max_tokens: 1024
  # 学習の前と後に, 実際に答えを書かせる件数と, 1 件に書かせるトークンの上限
  written: 8
  new_tokens: 128
  # 学習の終わりに, 新しい文の続きを書かせる推論パッケージを作るか. 公開のモデルの
  # 重みも写すので, 1 回の学習ごとに, そのモデルと同じくらいの容量を使う
  inference: true
$joints''')

# 表の列を取り出す関数 (文の列は文字のまま)
TEXT_VALUES = Template('''\
${nested}def split_values(
    dataset: Dataset, split: str, names: dict, texts: dict
) -> dict:
    """
    分割 1 つの, 式で使う列を取り出す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前
    names: dict
        式の名前から, 列の名前
    texts: dict
        ${kinds}の列の, 式の名前から使い方 (text_uses の値)

    Returns
    ----------
    values: dict
        式の名前から, ${forms}か, (件数, 1) の値
    """
    frame, values, faults = dataset.frames[split], {}, []
    for name, column in names.items():
        if column not in frame:
            faults.append(f"列 {column} が、データセットにありません。")
        elif ${kept}frame[column].isna().any():
            faults.append(
                f"列 {column} に、欠けた値があります。データの分析で「欠損のあ"
                "る行の削除」の手順を足してください。"
            )
${cells}        elif frame[column].dtype.kind not in "biuf":
            faults.append(
                f"列 {column} は数の列ではありません。文として使うなら、式で使"
                "うものに「文」の行を書いてください。"
            )
        else:
            values[name] = torch.tensor(
                frame[column].to_numpy(dtype="float32", copy=True)
            )[:, None]
    if faults:
        stop(f"データセット ({split}) に、式で使えない列があります。", faults)

    return values
''')

# 会話の列と文の列の, 値を取り出す行
TALK_CELLS = '''\
        elif texts.get(name) == "talk":
            values[name] = list(frame[column])
'''
TEXT_CELLS = '''\
        elif name in texts and any(map(is_nested, frame[column])):
            faults.append(
                f"列 {column} には、1 行に 1 つの文でなく、発言などの並びが入っ"
                "ています。会話なら、問題の設定の「文」の行を「会話 …」に替えて"
                "、書き出し直してください。"
            )
        elif name in texts:
            values[name] = [str(value) for value in frame[column]]
'''

# つなぐ列だけは, 欠けた値を空の文にする行 (元の行, 替える行)
TEXT_CELL = "[str(value) for value in frame[column]]"
JOINT_CELL = '''[
                "" if missing else str(value) for value, missing
                in zip(frame[column], frame[column].isna())
            ]'''
JOINT_KEPT = "texts.get(name) != \"part\" and "

# 文を番号の並びにする関数
NUMBER_PART = Template('''

def text_uses(cfg: Any) -> dict:
    """
    文の列の使い方を返す関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences)

    Returns
    ----------
    uses: dict
        列の名前から, $uses
    """
    uses = {}$joints
    for item in cfg.compose.sequences.values():
$parts
    return uses


def language_model(network: torch.nn.Module) -> Any:
    """
    モデルの中の, transformers の言語モデルを返す関数

    Parameters
    ----------
    network: torch.nn.Module
        定義から組み立てたモデル

    Returns
    ----------
    model: Any
        文を書けるモデル (同じ重み)
    """
    model = next((module for module in network.modules()
                  if callable(getattr(module, "generate", None))), None)
    if model is None:
        stop("モデルの定義に、文を書けるモデルがありません。", [
            "models の中の定義で、hf.AutoModelForCausalLM を使ってください。"
        ])

    return model


def read_tokenizer(networks: dict) -> Any:
    """
    文を番号にする tokenizer を, モデルと同じ場所から読む関数

    2 つ以上のモデルを比べる式のために, どのモデルも同じ番号で文を読むことを確
    かめ, 出力の余った番号を除いて, 出力の数をそろえる

    Parameters
    ----------
    networks: dict
        名前から, 学習済みのモデル

    Returns
    ----------
    tokenizer: Any
        Hugging Face の tokenizer
    """
    models = {name: language_model(network)
              for name, network in networks.items()}
    tokenizers = {}
    for name, model in models.items():
        try:
            tokenizers[name] = AutoTokenizer.from_pretrained(
                model.name_or_path
            )
        except Exception as error:
            stop_loading(f"{name} の tokenizer", model.name_or_path, error)
    first = next(iter(tokenizers))
    tokenizer = tokenizers[first]
    for name, other in tokenizers.items():
        if other.get_vocab() != tokenizer.get_vocab():
            stop("モデルによって、文を番号にする決まりが違います。", [
                f"{first} と {name} には、大きさだけが違う、同じ系列のモデルを"
                "選んでください。"
            ])
    if tokenizer.eos_token_id is None:
        stop("モデルの tokenizer に、文の終わりの印がありません。", [
            "答えの終わりを学べる、別のモデルを選んでください。"
        ])

    # 同じ系列でも, 大きさによって出力の余りの数が違うことがある
    counts = {name: model.get_output_embeddings().weight.shape[0]
              for name, model in models.items()}
    for name, model in models.items():
        if counts[name] > min(counts.values()):
            model.resize_token_embeddings(min(counts.values()))

    return tokenizer
''')

# 文の列を番号の並びにする関数
ROW_PART = Template('''

def wraps_question(cfg: Any, tokenizer: Any) -> bool:
    """
    問いを, モデルの対話の書き方で包むかを返す関数

    Parameters
    ----------
    cfg: Any
        config (language.chat)
    tokenizer: Any
        tokenizer

    Returns
    ----------
    chat: bool
        auto なら, 対話の書き方を持つモデルだけ True
    """
    chat = tokenizer.chat_template if cfg.language.chat == "auto" else (
        cfg.language.chat
    )

    return bool(chat)


def numbered(tokenizer: Any, use: str, text: str, chat: bool) -> list:
    """
    文 1 つを, 番号の並びにする関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    use: str
        使い方 (text_uses の値)
    text: str
        文
    chat: bool
        問いを, モデルの対話の書き方で包むか

    Returns
    ----------
    ids: list
        番号の並び (答えと文の全体は, 終わりの印まで). 対話の書き方で包むときは,
        問いと答えの前後の空白を除く
    """
    if chat and use != "whole":
        # 見えない空白まで学ぶと, 空白を付けずに書いた問いへの返事が変わる
        text = text.strip()
    if use == "prompt" and chat:
        # 始まりの印も, 対話の書き方が付ける
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True
        )
    ids = tokenizer(
        text, add_special_tokens=use != "answer" and not (
            use == "prompt" and chat
        )
    )["input_ids"]
    end = tokenizer.eos_token_id
    if use == "prompt":
        ids = ids[:-1] if ids[-1:] == [end] and not chat else ids
    elif ids[-1:] != [end]:
        ids = [*ids, end]

    return ids


def number_rows(cfg: Any, tokenizer: Any, values: dict) -> tuple:
    """
    文の列を番号の並びにする関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences と language)
    tokenizer: Any
        tokenizer
    values: dict
        分割 1 つの, 名前を付けたデータ (文の列は文字の並び)

    Returns
    ----------
    ids: dict
        文の列の名前から, 番号の並び
    lost: dict
        使わない件の番号から, 理由
    changed: dict
        一部だけを使う件 (文の列では, いつも空)
    """
    uses, limit = text_uses(cfg), int(cfg.language.max_tokens)
    chat = wraps_question(cfg, tokenizer)
    ids = {name: [numbered(tokenizer, use, text, chat)
                  for text in values[name]]
           for name, use in uses.items()$chosen}
    items = [list(item.values())
             for item in cfg.compose.sequences.values()$whole]
    lost = {
        row: f"トークンの数が上限の {limit} を超える"
        for row in range(len(ids[items[0][0]])) if any(
            sum(len(ids[column][row]) for column in item) > limit
            for item in items
        )
    }$lost

    return ids, lost, {}
''')

# 番号の並びにする行を, 分割ごとにまとめる関数
SPLIT_PART = Template('''

def repeated_notes(cfg: Any, tensors: dict) -> list:
    """
    学習用と同じ問いが, 検証用かテスト用にもあることを伝える文を作る関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences)
    tensors: dict
        分割の名前から, 名前を付けたデータ (番号の並びにする前)

    Returns
    ----------
    notes: list
        分割ごとの文 (同じ問いが無ければ空)
    """
$asked$listed
    learned, notes = set(asked["train"]), []
    for split, texts in asked.items():
        count = sum(text in learned for text in texts)
        if split != "train" and count:
            notes.append(
                f"{split}: {len(texts)} 件のうち {count} 件は、列 {$column} の"
                "${same}が学習用にもあるので、"
                "覚えた答えを書けるかを確かめることになります。データの分析で、"
                "分割をグループごとにし、${this}で分けてください。"
            )

    return notes


def number_texts(
    cfg: Any, tokenizer: Any, tensors: dict
) -> tuple[dict, list, list, dict]:
    """
    文の列を番号の並びにし, 答えを書かせる件を選ぶ関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences と language)
    tokenizer: Any
        tokenizer
    tensors: dict
        分割の名前から, 名前を付けたデータ (番号の並びにする前)

    Returns
    ----------
    tensors: dict
        文の列を番号の並びにしたデータ (使わない件を除いたもの)
    samples: list
        答えを書かせる件 (sample_of の値)
    notes: list
        学習用と同じ問いの件の数の文
    counted: dict
        分割の名前から, 全ての件数と, 使わない件の理由と, 一部だけを使う件の
        使い方
    """
    found, counted, samples = {}, {}, []$joining
    for split, values in tensors.items():
$numbering
        count = len(next(iter(values.values())))
        counted[split] = (count, lost, changed)
        kept = [row for row in range(count) if row not in lost]
        if not kept:
            # 学習の画面は, 止まった理由に最後の 1 行を出す
            stop(f"{split} に、使える件がありません。", [
                f"{split} の {counted_text(*counted[split])}トークンの数が理由"
                "なら、config の language の max_tokens を大きくしてください。"
            ])
        values = {**values, **ids}
        found[split] = {
            name: value[kept] if isinstance(value, torch.Tensor)
            else [value[row] for row in kept] for name, value in values.items()
        }

        # 最後の分割 (テスト用か, 無ければ検証用) から, 1 つ目の行の件
        item = next(iter(cfg.compose.sequences.values()))
        samples = [
            sample_of(tokenizer, item, values, tensors[split], row)
            for row in kept[:int(cfg.language.written)]
        ]
    notes = repeated_notes(cfg, tensors)

    return found, samples, notes, counted


def sample_of(
    tokenizer: Any, item: Any, ids: dict, values: dict, row: int
) -> dict:
    """
    答えを書かせる 1 件を作る関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    item: Any
        config の compose.sequences の 1 つ
    ids: dict
        番号の並びにしたデータ
    values: dict
        番号の並びにする前のデータ
    row: int
        件の番号

    Returns
    ----------
    sample: dict
        $sample
    """
$making
    return sample


def written_texts(
    cfg: Any, tokenizer: Any, network: torch.nn.Module, samples: list,
    device: torch.device
) -> list:
    """
    学習に使っていない件に, 続きを実際に書かせる関数

    Parameters
    ----------
    cfg: Any
        config (language.new_tokens)
    tokenizer: Any
        tokenizer
    network: torch.nn.Module
        モデル
    samples: list
        書かせる件 (number_texts の値)
    device: torch.device
        計算するデバイス

    Returns
    ----------
    texts: list
        書いた文 (乱数を使わずに選んだもの. 同じ語の繰り返しを減らすような,
        モデルの生成の設定はそのまま使う)
    """
    network.to(device)
    model, training = language_model(network), network.training
    network.eval()
    texts = []
    for sample in samples:
        ids = torch.tensor([sample["ids"]], device=device)
        with torch.no_grad():
            whole = model.generate(
                ids, attention_mask=torch.ones_like(ids), do_sample=False,
                temperature=None, top_p=None, top_k=None, use_cache=True,
                max_new_tokens=int(cfg.language.new_tokens),
                eos_token_id=$ends,
                pad_token_id=tokenizer.eos_token_id
            )
        texts.append(tokenizer.decode(whole[0, ids.shape[1]:],
                                      skip_special_tokens=True))
    network.train(training)

    return texts


def save_written(
    experiment: Any, split: str, samples: list, before: dict, after: dict,
    fixed: dict
) -> None:
    """
    学習の前と後に書いた文を, 正解と並べて残す関数

    Parameters
    ----------
    experiment: Any
        実験
    split: str
        書かせた件の分割の名前
    samples: list
        書かせた件
    before: dict
        モデルの名前から, 学習する前に書いた文
    after: dict
        モデルの名前から, 学習した後に書いた文
    fixed: dict
        固定したモデルの名前から, 書いた文 (手本と比べるため)

    Returns
    ----------
    None
    """
    rows = [
        {**({"model": name} if len(after) > 1 else {}),
         "prompt": sample["prompt"], "target": sample["target"],
         "prediction": text, "before": before[name][index],
         **{f"{model}_text": given[index] for model, given in fixed.items()}}
        for name, texts in after.items()
        for index, (sample, text) in enumerate(zip(samples, texts))
    ]
    if rows:
        save_evaluation(
            experiment, f"written_{split}", rows, split,
            description="学習に使っていない件に、続きを実際に書かせた表。1 行が "
            "1 件。target は正解の文、prediction は学習した後、before は学習す"
            "る前に書いた文。" + "".join(
                f"{model}_text は、固定したモデル {model} が書いた文。"
                for model in fixed
            )
        )


$counting

def save_counted(experiment: Any, counted: dict) -> None:
    """
    学習に使わない件と, 一部だけを使う件の数を, 記録と表に残す関数

    Parameters
    ----------
    experiment: Any
        実験
    counted: dict
        分割の名前から, 件数と理由 (number_texts の値)

    Returns
    ----------
    None
    """
    rows, fewer = [], []
    for split, (count, lost, changed) in counted.items():
        few = 2 * len(lost) >= count
        fewer += [split] if few else []
        text = counted_text(count, lost, changed)
        if text:
            log = experiment.logger.warning if few else experiment.logger.info
            log(f"{split}: {text}" + (
                "使わない件が半分以上です。データと max_tokens を見直してくださ"
                "い。" if few else ""
            ))
        whole = count - len(lost) - len(changed)
        rows.append({"分割": split, "扱い": "全体を使う", "件数": whole})
        for words, reasons in (("一部だけを使う", list(changed.values())),
                               ("使わない", list(lost.values()))):
            rows += [{"分割": split, "扱い": f"{words}: {reason}",
                      "件数": reasons.count(reason)}
                     for reason in dict.fromkeys(reasons)]
    if len(rows) > len(counted):
        save_evaluation(
            experiment, "used_rows", rows, "train",
            title=f"注意: {'、'.join(fewer)} の半分以上の件を使っていません"
            if fewer else "学習と評価に使った件数",
            description="学習と評価に使う件と、使わない件の数。理由ごとに 1 行。"
        )
''')

# 書き出すコードの, 列の使い方と, 文の問いか会話の始まりを取り出す行
TEXT_PARTS = '''\
        if "prompt" in item:
            uses[item["prompt"]] = "prompt"
        uses[item["answer"]] = "answer" if "prompt" in item else "whole"
'''
TALK_PARTS = '''\
        uses[item["answer"]] = "talk"
'''
FRONT_PARTS = '''\
        uses.update({item[part]: "talk" for part in ("prompt", "answer")
                     if part in item})
'''
BOTH_PARTS = '''\
        if "prompt" in item:
            uses[item["prompt"]] = "talk" if "scored" in item else "prompt"
        uses[item["answer"]] = "talk" if "scored" in item else (
            "answer" if "prompt" in item else "whole"
        )
'''
TEXT_ASKED = '''\
    # 問いが無ければ, 文の全体を比べる
    first = next(iter(cfg.compose.sequences.values()))
    column = first.get("prompt", first["answer"])
    asked = {split: values[column] for split, values in tensors.items()}
'''
TALK_ASKED = Template('''\
    # 会話は, 初めの user の発言までを比べる
    column = $column
    starts = {split: map(conversations.conversation_start, values[column])
              for split, values in tensors.items()}
    asked = {split: [text for text in texts if text is not None]
             for split, texts in starts.items()}
''')
FRONT_ASKED = Template('''\
    # 会話は初めの user の発言までを, ただの文は全体を比べる
    column = $column
    asked = {split: [
        conversations.conversation_start(value) or str(value)
        for value in values[column]
    ] for split, values in tensors.items()}
''')

# 分割 1 つの列を番号の並びにする行
TEXT_NUMBERS = '''\
        ids, lost, changed = number_rows(cfg, tokenizer, values)
'''
TALK_NUMBERS = '''\
        ids, lost, changed = number_talks(cfg, tokenizer, values)
'''
BOTH_NUMBERS = TEXT_NUMBERS + '''\
        talks, unused, cut = number_talks(cfg, tokenizer, values)
        ids.update(talks)
        lost = {**unused, **lost}
        changed = {row: how for row, how in cut.items() if row not in lost}
'''

# 答えを書かせる件を作る行と, その説明
TEXT_SAMPLE = '''\
    if "prompt" in item:
        text = values[item["prompt"]][row]
        sample = {"ids": ids[item["prompt"]][row], "prompt": text,
                  "target": values[item["answer"]][row], "text": text}
    else:
        whole = ids[item["answer"]][row]
        half = max(len(whole) // 2, 1)
        sample = {"ids": whole[:half],
                  "prompt": tokenizer.decode(whole[:half],
                                             skip_special_tokens=True),
                  "target": tokenizer.decode(whole[half:],
                                             skip_special_tokens=True)}
'''
TEXT_SAMPLE_WORDS = """\
読ませる番号の並び ids と, その文 prompt と, 正解の文 target と, 推論パ
        ッケージに渡す問い text (問いが無ければ, 文の前の半分を読ませ, 後ろの
        半分を正解とし, text は無い)"""
TALK_WHOLE = '''\
    whole, marks = ids[item["answer"]][row], ids[item["scored"]][row]
'''
FRONT_WHOLE = '''\
    front = ids[item["prompt"]][row]
    whole = front + ids[item["answer"]][row]
    marks = [0] * len(front) + ids[item["scored"]][row]
'''
TALK_SAMPLE = Template('''
    # 最後の assistant の発言の始まり. そこから後ろは, 全て正解の番号
    start = len(marks) - marks[::-1].index(0)

    # 同じ番号の並びになる所までの発言 (長い会話は, 途中までを使うため)
    given = $talk
    talk = conversations.read_conversation(given).messages
    asked = [talk[:place] for place, message in enumerate(talk)
             if message["role"] == "assistant"]
    sample = {
        "ids": whole[:start],
        "prompt": tokenizer.decode(whole[:start], skip_special_tokens=True),
        "target": tokenizer.decode(whole[start:], skip_special_tokens=True),
        "ends": sorted({tokenizer.eos_token_id, whole[-1]}),
        "text": next((front for front in asked if tokenizer(
            tokenizer.apply_chat_template(
                front, tokenize=False, add_generation_prompt=True
            ), add_special_tokens=False
        )["input_ids"] == whole[:start]), None)
    }
''')
# 続きを分けた会話は, 途中までの発言とつないでから読む
WHOLE_TALK = "values[item[\"answer\"]][row]"
JOINED_TALK = """joined_talk(
        conversations, values[item["prompt"]][row],
        values[item["answer"]][row]
    )"""
TALK_SAMPLE_WORDS = """\
最後の assistant の発言の前までの番号の並び ids と, その文 prompt と,
        正解の発言 target と, 出たら書き終える番号 ends と, 推論パッケージに渡
        す発言の並び text"""


def text_values(reading: Reading) -> str:
    """
    書き出すコードの, 表の列を取り出す関数を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (文か会話の行が 1 つ以上)

    Returns
    ----------
    text: str
        split_values の関数と, それが使う関数
    """
    talks, texts = has_talks(reading), has_texts(reading)
    nested = texts or has_fronts(reading)
    joints = bool(reading.joints)
    text = TEXT_VALUES.substitute(
        nested=f"{inspect.getsource(is_nested)}\n\n" if nested else "",
        kinds="と".join(["文"] * texts + ["会話"] * talks),
        forms="か, ".join(["文字の並び"] * texts + ["発言の並び"] * talks),
        kept=JOINT_KEPT * joints,
        cells=TALK_CELLS * talks + (TEXT_CELLS.replace(
            TEXT_CELL, JOINT_CELL
        ) if joints else TEXT_CELLS) * texts
    )

    return text


def number_part(reading: Reading) -> str:
    """
    書き出すコードの, 文と会話を番号の並びにする関数を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (文か会話の行が 1 つ以上)

    Returns
    ----------
    text: str
        tokenizer を読む所から, 書かせた文を残す所まで
    """
    talks, texts = has_talks(reading), has_texts(reading)
    both, column = talks and texts, asked_talk(reading)
    item = next(iter(reading.sequences.values()))
    first, parted = "scored" in item, "prompt" in item
    whole = FRONT_WHOLE if parted else TALK_WHOLE
    fronts = has_fronts(reading)
    starts = FRONT_ASKED if fronts else TALK_ASKED
    joints = bool(reading.joints)
    uses = [*(["prompt (問い)", "answer (答え)", "whole (文の全体)"]
              if texts else []), *(["part (つなぐ列)"] if joints else []),
            *(["talk (会話)"] if talks else [])]
    text = NUMBER_PART.substitute(
        uses=wrapped_uses(uses), joints=JOINT_USES * joints,
        parts=BOTH_PARTS if both else FRONT_PARTS if fronts
        else TALK_PARTS if talks else TEXT_PARTS
    )
    text += JOINT_PART * joints
    if texts:
        text += ROW_PART.substitute(
            lost=JOINT_LOST * joints,
            chosen="\n           if use not in (\"talk\", \"part\")" if (
                both and joints
            ) else " if use != \"part\"" if joints
            else " if use != \"talk\"" if both else "",
            whole="\n             if \"scored\" not in item" if both else ""
        )
    if talks:
        text += talk_part(reading)
    text += SPLIT_PART.substitute(
        asked=TEXT_ASKED if column is None else starts.substitute(
            column=json.dumps(column, ensure_ascii=False)
        ),
        same="文" if column is None else "初めの user の発言まで",
        column="listed" if joints else "column",
        listed=JOINT_LISTED * joints,
        this="そのうちの 1 つの列" if joints else "この列",
        joining="\n    tensors = join_columns(cfg, tensors)" * joints,
        numbering=(BOTH_NUMBERS if both else TALK_NUMBERS if talks
                   else TEXT_NUMBERS).rstrip("\n"),
        sample=TALK_SAMPLE_WORDS if first else TEXT_SAMPLE_WORDS,
        making=whole + TALK_SAMPLE.substitute(
            talk=JOINED_TALK if parted else WHOLE_TALK
        ) if first else TEXT_SAMPLE,
        ends="sample[\"ends\"]" if first else "tokenizer.eos_token_id",
        counting=inspect.getsource(counted_text)
    )

    return text


def wrapped_uses(uses: list[str]) -> str:
    """
    列の使い方の一覧を, docstring の幅に収まるように並べる関数

    Parameters
    ----------
    uses: list[str]
        使い方の名前と意味

    Returns
    ----------
    text: str
        「, 」で並べた一覧 (長ければ 2 行)
    """
    lines = [uses] if len(uses) < 5 else [uses[:3], uses[3:]]
    text = ",\n        ".join(", ".join(line) for line in lines)

    return text


def writer_part(reading: Reading, beside: bool = False) -> str:
    """
    書き出すコードの, 学習した言語モデルの推論パッケージを作る関数を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    beside: bool = False
        学習の後に使う値の推論パッケージも作るか

    Returns
    ----------
    text: str
        make_inference の関数 (使う値の推論パッケージも作るときは, その関数と
        名前が重ならないように MAKE_WRITERS. 学習する言語モデルが無ければ空)
    """
    if not writing_names(reading):
        return ""
    item = next(iter(reading.sequences.values()))
    talk, parted = "scored" in item, "prompt" in item
    settings = TALK_SETTINGS.substitute(
        column="prompt" if parted else "answer"
    ) if talk else WHOLE_SETTINGS if not parted else (
        JOINT_SETTINGS if item["prompt"] in reading.joints else ASKED_SETTINGS
    )
    text = WRITER_BUNDLES.substitute(
        argument=WRITER_ARGUMENT * talk, document=WRITER_DOCUMENT * talk,
        settings=settings.rstrip("\n"),
        maker=MAKE_WRITERS if beside else MAKE_INFERENCE
    )

    return text


def writer_line(reading: Reading, beside: bool = False) -> str:
    """
    main の中で, 学習した言語モデルの推論パッケージを作る行を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    beside: bool = False
        学習の後に使う値の推論パッケージも作るか

    Returns
    ----------
    line: str
        呼ぶ行 (学習する言語モデルが無ければ空)
    """
    if not writing_names(reading):
        return ""
    talk = "scored" in next(iter(reading.sequences.values()))
    head = f"    {MAKE_WRITERS if beside else MAKE_INFERENCE}("
    line = (
        f"{head}cfg, experiment, tokenizer, networks, samples,\n"
        f"{' ' * len(head)}after{', given, tensors' * talk})\n"
    )

    return line


def language_split(reading: Reading, given: bool) -> str:
    """
    データの分析の段階の手順に足す, 文と会話の列の書き出し方と分け方の文を作
    る関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (文か会話の行が 1 つ以上)
    given: bool
        分け方がデータに書いてあるか

    Returns
    ----------
    text: str
        画面の文
    """
    talk = asked_talk(reading) is not None
    text = LANGUAGE_TEXTS * has_texts(reading) + TALK_TEXTS * has_talks(
        reading
    )
    if not given:
        text += TALK_GROUPS if talk else (
            JOINT_GROUPS if reading.joints else LANGUAGE_GROUPS
        )

    return text


def language_config(reading: Reading) -> str:
    """
    config の, 文の扱いの節を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    text: str
        language の節 (文も会話も使わなければ空)
    """
    if not reading.sequences:
        return ""
    talks = len(talk_fronts(reading))
    long = (
        "これより長い件は, 学習にも評価にも使わない (問いと答えを合わせたトーク"
        "ン)"
        if not talks else
        "トークンの数の上限. これより長い会話は, 入る所までの往復を使う"
        if talks == 1 else
        "トークンの数の上限. どちらかがこれより長い会話の組は使わない"
    )
    text = LANGUAGE_CONFIG.substitute(
        chat=CHAT_LINES if has_texts(reading) else "", long=long,
        joints=joint_config(reading)
    )

    return text


# モデルを組み立てた後に, 全ての重みを学習するモデルを float32 にする行
WHOLE_LINES = '''
        model = cfg.compose.models.get(row.get("copies", name)) or {}
        if "pretrained" in shape and not (
            model.get("lora") or model.get("frozen")
        ):
            # 半精度の重みでは, 学習の小さな更新が丸めで消える
            networks[name].float()'''

# main の中で, 文を番号の並びにする行
NUMBER_LINES = Template('''\
    tokenizer = read_tokenizer($ready)
    tensors, samples, notes, counted = number_texts(
        cfg, tokenizer, tensors
    )''')

# main の中で, 学習の前と後に書かせる行
BEFORE_LINES = Template('''
    for note in notes:
        experiment.logger.info(note)
    save_counted(experiment, counted)

    # 学習する前に書く文
    learned = $learned
    before = {name: written_texts(cfg, tokenizer, networks[name], samples,
                                  experiment.device) for name in learned}
''')
FIXED_LINES = Template('''\

    # 固定したモデルが書く文
    fixed = {name: written_texts(cfg, tokenizer, networks[name], samples,
                                 experiment.device) for name in $fixed}
''')
AFTER_LINES = Template('''
    # 学習した後に書く文
    after = {name: written_texts(cfg, tokenizer, networks[name], samples,
                                 experiment.device) for name in learned}
    save_written(experiment, list(tensors)[-1], samples, before, after, $fixed)
''')

# main の中で, 会話を番号の並びにする前の学習用のデータを残す行
GIVEN_LINES = '''\
    given = tensors["train"]
'''

# 学習の終わりに, 新しい文の続きを書かせる推論パッケージを作る関数と, その名前
# (使う値の推論パッケージも作るときは, 後ろの名前)
MAKE_INFERENCE, MAKE_WRITERS = "make_inference", "make_language_inference"
WRITER_BUNDLES = Template('''

def $maker(
    cfg: Any, experiment: Experiment, tokenizer: Any, networks: dict,
    samples: list, after: dict$argument
) -> None:
    """
    学習した言語モデルに, 新しい文の続きを書かせる推論パッケージを, 実験の中の
    inference/ に作る関数

    Parameters
    ----------
    cfg: Any
        config
    experiment: Experiment
        学習を終えた実験
    tokenizer: Any
        tokenizer
    networks: dict
        名前からモデル
    samples: list
        書かせた件 (number_texts の値)
    after: dict
        学習したモデルの名前から, 学習した後に書いた文. 推論パッケージも同じ文を
        書くかを, 作るときに何件か確かめる$document

    Returns
    ----------
    None
    """
    if not cfg.language.get("inference", True):
        return
    item = next(iter(cfg.compose.sequences.values()))
$settings
    run_dir = Path(experiment.run_dir)
    for name, texts in after.items():
        shape = cfg.networks[cfg.networks[name].get("copies", name)]
        try:
            row = add_language_bundle(
                run_dir / "inference", f"{name} が書く文", name,
                spec=PROJECT_DIR / shape.spec, network=networks[name],
                tokenizer=tokenizer, run=run_dir,
                max_tokens=int(cfg.language.max_tokens),
                new_tokens=int(cfg.language.new_tokens),
                written=[{"text": sample["text"], "reply": text}
                         for sample, text in zip(samples, texts)
                         if sample.get("text")],
                **settings
            )
            told = row["reason"] or "推論の段階で、新しい文を渡して使えます。"
        except Exception as error:
            # 推論パッケージを作れなくても, 終わった学習の結果は使える
            told = ("推論パッケージを作れませんでした "
                    f"({type(error).__name__}): {error}")
        line = f"{name} が書く文: {told}"
        experiment.logger.info(line)
        print(line)
''')
WRITER_ARGUMENT = ", given: dict, tensors: dict"
WRITER_DOCUMENT = """
    given: dict
        学習用の, 名前を付けたデータ (番号の並びにする前)
    tensors: dict
        分割の名前から, 番号の並びにしたデータ"""

# 学習のときと同じ読み方で文を渡すための設定 (問いと答え, 文の全体, 会話)
ASKED_SETTINGS = '''\
    settings = {"column": cfg.data.names[item["prompt"]],
                "chat": wraps_question(cfg, tokenizer)}
'''
JOINT_SETTINGS = '''\
    settings = {"column": [cfg.data.names[column] for column
                           in cfg.language.joined[item["prompt"]]],
                "chat": wraps_question(cfg, tokenizer)}
'''
WHOLE_SETTINGS = '''\
    settings = {"column": cfg.data.names[item["answer"]], "chat": False}
'''
TALK_SETTINGS = Template('''\
    column = item["$column"]

    # 学習用の全ての会話が同じ system の発言で始まるなら, 文だけを渡したときも,
    # その発言を先頭に付ける
    talks = [parts for parts in map(conversations.parts_of, given[column])
             if parts]
    heads = {(parts[0][1] or "").strip() if parts[0][0] == "system" else None
             for parts in talks}
    settings = {
        "column": cfg.data.names[column], "chat": True,
        "system": (heads.pop() or None) if len(heads) == 1 else None,
        "ends": sorted({tokenizer.eos_token_id,
                        tensors["train"][item["answer"]][0][-1]})
    }
''')

# README の「結果のどこを見るか」に書く, 推論パッケージの行
WRITER_RESULT = (
    "- `inference/`: 学習した言語モデルの推論パッケージ. 推論の段階で新しい文を渡"
    "すと, 続きを書く. 公開のモデルの重みも写すので, そのモデルと同じくらいの大"
    "きさになる. 要らなければ `language.inference` を false にする. 作れなかった"
    "ときの理由は, 中の `formulas.json` と, 終わりに端末に出る文にある"
)


# README に書く, LoRA の重みを元のモデルに足すコード
MERGE_CODE = Template('''
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

run = "outputs/compose/日付/時刻"
place = $place
model = AutoModelForCausalLM.from_pretrained(place).float()
weights = torch.load(f"{run}/trained_weights.pt", weights_only=True)["model"]
head, scale = "networks.$name.nodes.lm.model.", 2
for key, down in weights.items():
    if key.startswith(head) and ".lora_A." in key:
        layer = model.get_submodule(key[len(head):].split(".lora_A.")[0])
        added = scale * weights[key.replace(".lora_A.", ".lora_B.")] @ down
        # GPT-2 の層だけは, 重みの縦と横が逆
        turned = type(layer).__name__ == "Conv1D"
        layer.weight.data += added.T if turned else added
model.save_pretrained("tuned")
AutoTokenizer.from_pretrained(place).save_pretrained("tuned")
''')


def fixed_names(reading: Reading) -> list[str]:
    """
    手本にする, 固定した学習済みのモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        「固定」と書いたモデルの名前 (調整の前のモデルは除く. 書く文が, 学習
        する前の文と同じなので)
    """
    names = [name for name in ready_names(reading)
             if "pretrained" in reading.networks[name]
             and reading.models[name].get("frozen")]

    return names


def language_rate(reading: Reading) -> str:
    """
    config に書く, 学習済みのモデルの学習率を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    rate: str
        全ての重みを学習するモデルがあれば小さい方 (2e-05 と書くと, 文字とし
        て読むライブラリがあるので, 0.00002 の形)
    """
    whole = [name for name in learned_names(reading)
             if not reading.models[name].get("lora")]
    rate = f"{WHOLE_RATE if whole else LORA_RATE:f}".rstrip("0")

    return rate


def language_results(reading: Reading) -> list[str]:
    """
    README の「結果のどこを見るか」の, 言語モデルの調整の行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行と, 続く文
    """
    fixed = fixed_names(reading)
    added = [name for name in learned_names(reading)
             if reading.models[name].get("lora")]
    lines = [
        "- `written_test`: 学習に使っていない件に, 学習の前と後に実際に書かせた"
        "文 (テスト用の分割が無ければ `written_valid`). 上の値は, 正解の途中ま"
        "でを見せて次のトークンを当てさせた値なので, 使うときと同じように書いた"
        "文を必ず読む" + "".join(
            f". 手本の {name} が書いた文は `{name}_text` の列にある. うまくまね"
            f"ているかは, 表の答え (`target`) でなく, この列と比べる"
            for name in fixed
        ),
        "- `used_rows`: 学習と評価に使わない件と, 一部だけを使う件の, 理由ごとの"
        "数 (全ての件をそのまま使うなら出ない). 使わない件が多ければ, データを直"
        "して入れ直す",
        "- `trained_weights.pt`: 学習した重み" + (
            " (LoRA の足した重みだけ. 使い方は下の「学習したモデルをほかのプログラ"
            "ムで使う」)"
            if added else ""
        ),
        *([WRITER_RESULT] if writing_names(reading) else []),
        "", "`terms` の検証用の値が途中から上がるなら, 学習用の文を覚え始めてい"
        "る. `trainer.epochs` を減らす."
    ]

    return lines


def merge_lines(reading: Reading) -> list[str]:
    """
    README の「学習したモデルをほかのプログラムで使う」の節を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        見出しと, 説明と, 読み込みのコード (LoRA で学習するモデルが無ければ空)
    """
    added = [name for name in learned_names(reading)
             if reading.models[name].get("lora")]
    if not added:
        return []
    code = MERGE_CODE.substitute(
        place=json.dumps(reading.networks[added[0]]["pretrained"],
                         ensure_ascii=False),
        name=added[0]
    )
    lines = [
        "", "## 学習したモデルをほかのプログラムで使う", "",
        "新しい文の続きを書かせるだけなら, `inference/` の推論パッケージを推論の"
        "段階で開けばよい. ほかのプログラムに渡すときは, 次のようにする.", "",
        "`trained_weights.pt` にあるのは, LoRA の 2 つの小さな行列だけなので, "
        "元のモデルの重みに足して使う. 足すときは, 2 つの行列の積に倍率 (alpha "
        "/ rank) を掛ける. config に rank だけを書いたときの alpha は rank の "
        "2 倍なので, 倍率は 2. **倍率を掛け忘れると, エラーは出ないまま, 学習し"
        "たものと違う文を書く.**", "",
        "次のコードをこのフォルダで実行すると, 足した後のモデルを `tuned` のフォ"
        "ルダに保存する. `run` は, 学習の結果のフォルダに書き替える. `tuned` は, "
        "元のモデルと同じように, 名前の代わりに場所を書くだけで読める." + (
            f" ほかに学習したモデル ({', '.join(added[1:])}) は, `place` と "
            f"`head` の {added[0]} を替えて, 同じように足す."
            if added[1:] else ""
        ), "",
        "```python", *code.strip().splitlines(), "```"
    ]

    return lines


def language_changes(reading: Reading) -> list[str]:
    """
    README の「直すときに変える所」の, 言語モデルの調整の行を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    lines: list[str]
        箇条書きの行
    """
    lines = [
        "- メモリ: 足りなければ `data.batch_size` を減らし, 同じ割合で "
        "`trainer.accumulate_grad_batches` を増やす. 長い件が要らなければ "
        "`language.max_tokens` を減らす",
        *(["- 問いの渡し方: `language.chat`. 対話の書き方を持つモデルでは, 問い"
           "をユーザーの発言として渡す. false なら, 問いの文のすぐ後に答えの文"
           "を続ける (間の改行や記号は, 列の文に入れておく)"]
          if has_texts(reading) else [])
    ]
    if any(model.get("lora") for model in reading.models.values()):
        lines.append(
            "- LoRA の大きさ: `compose.models` の `lora`. 大きいほど多くを変えら"
            "れる"
        )

    return lines


def ready_spec(row: Any, root: Path) -> dict:
    """
    学習済みのモデルの定義を書く関数

    Parameters
    ----------
    row: Any
        config の networks の行 (pretrained に, Hugging Face の名前か重みのフォ
        ルダ. 言語モデル以外では, reads に読むもの (image, audio, text, latent),
        gives に出すもの, 画像の特徴を取り出すなら side に高さと幅, 画像の大き
        さを自分で合わせるなら resize に True, 途中の層の特徴を使うなら layer
        に層の番号)
    root: Path
        フォルダの場所の元にするディレクトリ (学習のプロジェクト)

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    place = str(row["pretrained"])
    folder = root / place
    place = str(folder.resolve()) if folder.is_dir() else place
    if "latent" in (row.get("reads"), row.get("gives")):
        # VAE の, 画像を潜在表現に移す側か, 画像に戻す側. 大きさの違う画像も読
        # め, 潜在表現の形は VAE ごとに違うので, 形は書かない
        encodes = row["gives"] == "latent"
        spec = {
            "format_version": 1, "name": "default",
            "description": "公開の VAE。0 から 1 の画像と潜在表現の間を行き来"
                           "する。",
            "inputs": {row["reads"]: {}},
            "nodes": {"body": {
                "unit": "hf.LatentEncoder" if encodes else "hf.LatentDecoder",
                "params": {"model_name": place},
                "inputs": {row["reads"]: row["reads"]}
            }},
            "outputs": {row["gives"]: "body"}
        }
        return spec
    layer = row.get("layer")
    picked = {} if layer is None else {"layer": int(layer)}
    if row.get("reads") == "image":
        # 出すものは, 位置ごとの特徴 (features) か, 1 枚に 1 本の特徴 (summary)
        fits = {"resize": True} if row.get("resize") else {}
        spec = {
            "format_version": 1, "name": "default",
            "description": "公開の画像のモデル。0 から 1 の画像の特徴を出す。",
            "inputs": {"image": {"shape": [2, 3, row["side"], row["side"]]}},
            "nodes": {"body": {
                "unit": "hf.ImageFeatures",
                "params": {"model_name": place, **fits, **picked},
                "inputs": {"image": "image"}
            }},
            "outputs": {row["gives"]: f"body:{row['gives']}"}
        }
        return spec
    if row.get("reads") == "audio":
        # 周波数は, 学習のコードが, データセットの音に合わせて書き替える
        spec = {
            "format_version": 1, "name": "default",
            "description": "公開の音のモデル。-1 から 1 の波形の特徴を出す。",
            "inputs": {"audio": {"shape": [2, 16000]}},
            "nodes": {"body": {
                "unit": "hf.AudioFeatures",
                "params": {"model_name": place, "sampling_rate": 16000,
                           **picked},
                "inputs": {"audio": "audio"}
            }},
            "outputs": {row["gives"]: f"body:{row['gives']}"}
        }
        return spec
    if row.get("reads") == "text":
        # 番号の並びの長さは, 読むたびに違ってよい
        spec = {
            "format_version": 1, "name": "default",
            "description": "公開の文のモデル。番号の並びにした文の特徴を出す。",
            "inputs": {"text": {"shape": [2, 2, 16], "dtype": "int64",
                                "fill": "ones"}},
            "nodes": {"body": {
                "unit": "hf.TextFeatures",
                "params": {"model_name": place, **picked},
                "inputs": {"text": "text"}
            }},
            "outputs": {row["gives"]: f"body:{row['gives']}"}
        }
        return spec
    spec = {
        "format_version": 1, "name": "default",
        "description": "学習済みの言語モデル。続きのトークンごとの点を出す。",
        "inputs": {
            "input_ids": {"shape": [2, 16], "dtype": "int64"},
            "attention_mask": {"shape": [2, 16], "dtype": "int64",
                               "fill": "ones"}
        },
        "nodes": {"lm": {
            "unit": "hf.AutoModelForCausalLM",
            "params": {"model_name": place},
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask"}
        }},
        "outputs": {"logits": "lm:logits"}
    }

    return spec


def ready_params(spec: dict) -> dict:
    """
    定義の中の, 学習済みのモデルの部品の引数を返す関数

    Parameters
    ----------
    spec: dict
        ML-ModelControl の定義

    Returns
    ----------
    params: dict
        部品の引数 (定義の中の辞書そのもの. 部品が 1 つに決まらなければ空)
    """
    nodes = spec.get("nodes") if isinstance(spec, dict) else None
    found = [node["params"] for node in (nodes or {}).values()
             if isinstance(node, dict) and isinstance(node.get("params"), dict)
             and node.get("unit") in (
                 "hf.AutoModelForCausalLM", "hf.ImageFeatures",
                 "hf.AudioFeatures", "hf.TextFeatures", "hf.LatentEncoder",
                 "hf.LatentDecoder"
             )]
    params = found[0] if len(found) == 1 else {}

    return params


def replaced_params(text: str, name: str, layer: Optional[int]) -> str:
    """
    定義の文の, 学習済みのモデルの名前と層の番号の所だけを書き替える関数

    Parameters
    ----------
    text: str
        定義の文 (YAML. 学習済みのモデルの部品が 1 つで, 名前がある)
    name: str
        新しい名前
    layer: Optional[int]
        新しい層の番号 (最後の層なら None. 番号の行があれば null にする)

    Returns
    ----------
    fixed: str
        名前と層の番号だけが違う文
    """
    def parts(node: Any) -> dict:
        found = {key.value: (key, item) for key, item in node.value} if (
            isinstance(node, yaml.MappingNode)
        ) else {}
        return found

    fixed, none = text, (None, None)
    nodes = parts(yaml.compose(text, yaml.SafeLoader)).get("nodes", none)[1]
    for node in (parts(item) for _, item in parts(nodes).values()):
        params = node.get("params", none)[1]
        held, unit = parts(params), node.get("unit", none)[1]
        if "model_name" not in held or getattr(unit, "value", None) not in (
            "hf.AutoModelForCausalLM", "hf.ImageFeatures", "hf.AudioFeatures",
            "hf.TextFeatures", "hf.LatentEncoder", "hf.LatentDecoder"
        ):
            continue
        key, item = held["model_name"]
        changes = [(item.start_mark.index, item.end_mark.index,
                    json.dumps(name, ensure_ascii=False))]
        if "layer" in held:
            old = held["layer"][1]
            changes.append((old.start_mark.index, old.end_mark.index,
                            json.dumps(layer)))
        elif layer is not None:
            # 名前の後ろのコメントを動かさないように, 名前の前に足す
            place = key.start_mark
            gap = ", " if params.flow_style else "\n" + " " * place.column
            changes.append((place.index, place.index, f"layer: {layer}{gap}"))
        for start, end, shown in sorted(changes, reverse=True):
            fixed = "".join([fixed[:start], shown, fixed[end:]])

    return fixed


def rename_ready(file: Path, row: dict, root: Path) -> bool:
    """
    前に書き出した定義の, 学習済みのモデルの名前と層の番号だけを新しくする関数

    定義は手で直せるので, 書き出し直しても残す. 名前と番号まで残すと, 画面で選
    んだものと違うモデルや層が使われる. モデルの種類か, 画像と音のモデルの出す
    ものが替わったときと, 画像の大きさを自分で合わせるようになったときは, 定義
    の全体を書き直す

    Parameters
    ----------
    file: Path
        定義の場所
    row: dict
        config の networks の行 (ready_spec に渡すもの)
    root: Path
        学習のプロジェクト

    Returns
    ----------
    renamed: bool
        書き替えたか (同じモデルの同じ層か, 学習済みのモデルの部品が 1 つに決まらな
        ければ False)
    """
    text = file.read_text(encoding="utf-8")
    try:
        spec = yaml.safe_load(text)
    except yaml.YAMLError:
        # 読めない定義は, 学習のコードが直す所を伝える
        return False
    params, fresh = ready_params(spec), ready_spec(row, root)
    name, layer = map(ready_params(fresh).get, ("model_name", "layer"))
    if params and turned_ready(spec, fresh):
        file.write_text(
            yaml.safe_dump(fresh, allow_unicode=True, sort_keys=False),
            encoding="utf-8"
        )
        return True
    if not params or (
        params.get("model_name", name), params.get("layer")
    ) == (name, layer):
        return False

    # 手で書いたコメントが消えないように, 名前と番号の所だけを書き替える
    params["model_name"] = name
    if "layer" in params or layer is not None:
        params["layer"] = layer
    fixed = replaced_params(text, name, layer)
    try:
        kept = yaml.safe_load(fixed) == spec
    except yaml.YAMLError:
        kept = False
    if not kept:
        fixed = yaml.safe_dump(spec, allow_unicode=True, sort_keys=False)
    file.write_text(fixed, encoding="utf-8")

    return True


def turned_ready(spec: dict, fresh: dict) -> bool:
    """
    学習済みのモデルの定義の, 種類か出すものか, 読める画像の大きさが替わったかを返す
    関数

    Parameters
    ----------
    spec: dict
        前に書き出した定義 (学習済みのモデルの部品が 1 つ)
    fresh: dict
        新しく書く定義

    Returns
    ----------
    turned: bool
        部品が違うか, 出すものだけを 位置ごとの特徴 と 1 件に 1 本の特徴 の間で
        替えたか, どの大きさの画像も読む設定が要るのに無ければ True (手で足し
        た出力は残すため, ほかの違いは見ない)
    """
    units = [{node.get("unit") for node in item["nodes"].values()
              if isinstance(node, dict)} for item in (spec, fresh)]
    gives = [list(item.get("outputs") or {}) for item in (spec, fresh)]
    turned = not units[1] <= units[0] or (
        gives[0] != gives[1]
        and all(item in (["features"], ["summary"]) for item in gives)
    ) or "resize" in ready_params(fresh) and not (
        ready_params(spec).get("resize")
    )

    return turned


# 学習のスクリプトに書く, 定義を書く関数 (書き出すときに使うものと同じ) と, 定
# 義から組み立てる関数
READY_PART = Template(
    f"\n\n{inspect.getsource(ready_spec)}\n\n{inspect.getsource(ready_params)}"
    '''

def build_ready(name: str, row: Any, spec: Path) -> torch.nn.Module:
    """
    学習済みのモデルを, 定義から組み立てる関数

    Parameters
    ----------
    name: str
        モデルの名前
    row: Any
        config の networks の行 (pretrained に, Hugging Face の名前か重みのフォ
        ルダ)
    spec: Path
        定義の場所

    Returns
    ----------
    network: torch.nn.Module
        重みを読んだモデル
    """
    # 名前か層が違うと, config に残るものと違うモデルの値で学習される
    place, written = row["pretrained"], ready_params(load_spec(spec))
    fresh = ready_params(ready_spec(row, PROJECT_DIR))
    chosen = fresh["model_name"]
    named = written.get("model_name", chosen)
    if named not in (place, chosen):
        stop(f"モデル {name} の名前が、設定と定義で違います。", [
            f"問題の設定から書いた名前は {place} (config の networks)、定義の名"
            f"前は {named} ({spec.name} の model_name) です。",
            "使う方の名前を、問題の設定の「$title」の "
            f"{name} の行に書いて、同じ場所に書き出し直すと、両方がそろいま"
            "す。"
        ])
    layers = [params.get("layer") for params in (fresh, written or fresh)]
    if layers[0] != layers[1]:
        shown = ["最後の層" if layer is None else f" {layer} 番の層"
                 for layer in layers]
        stop(f"モデル {name} の層の番号が、設定と定義で違います。", [
            f"問題の設定では{shown[0]} (config の networks)、定義では{shown[1]}"
            f" ({spec.name} の layer) の特徴を使います。",
            "使う方の番号を、問題の設定の「$title」の "
            f"{name} の行に「, 層 6」の形で書いて、同じ場所に書き出し直すと、両"
            "方がそろいます。最後の層を使うなら、「, 層」を消してください。"
        ])
    try:
        network = build_model(spec)
    except Exception as error:
        stop_loading(name, place, error)

    return network


def stop_loading(name: str, place: str, error: Exception) -> None:
    """
    学習済みのモデルを読み込めないときに, 直す所を伝えて終える関数

    Parameters
    ----------
    name: str
        モデルの名前
    place: str
        Hugging Face の名前か, 重みのフォルダ
    error: Exception
        読み込みのエラー

    Returns
    ----------
    None
    """
    # 使う許可が要る重みのエラーには, 次にすることが書いてある
    allowed, cause = getattr(error, "gated", None), error.__cause__ or error
    text = str(cause).strip() or type(cause).__name__
    # ML-ModelControl の部品が断ったときは, 直し方が日本語で書いてある
    advised = any("ぁ" <= letter <= "ん" for letter in text)
    lines = [str(allowed)] if allowed else [
        text, "モデルを替えるなら、問題の設定の「$title」の "
        f"{name} の行を直して、同じ場所に書き出し直してください。"
    ] if advised else [
        "名前が間違っているなら、問題の設定の「$title」の行を直して、同じ場所に"
        "書き出し直してください。書けるのは、Hugging Face の「持ち主/名前」か、"
        "重みを置いたフォルダの場所です。",
        "名前が合っているなら、ネットワークにつながっているかを確認してくださ"
        "い。つながない PC で学習するなら、つながる PC でモデルをダウンロードし"
        "て、そのフォルダの場所を書いてください。",
        f"元のエラー: {text.splitlines()[0]}"
    ]
    stop(f"モデル {name}「{place}」を読み込めません。", lines)
''')
