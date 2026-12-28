# 役割「式で組み立てる」で, 既製の言語モデルを調整するときの, 書き出すコードの
# 部分. 文の列をモデルと同じ tokenizer で番号の並びにし, 学習の前と後に, 学習に
# 使っていない問いへ実際に答えを書かせる
import inspect
import json
from pathlib import Path
from string import Template
from typing import Any

import yaml

from ml_quest.compose_language import is_nested
from ml_quest.compose_lines import Reading

# 学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の機能の名前 (LoRA
# を使うときは 2 つ目も)
LANGUAGE_LIBRARY = "huggingface"
LORA_LIBRARY = "peft"

# 学習率 (LoRA の足した重みだけを学習するときと, 全ての重みを学習するとき).
# 既製のモデルの重みは, 大きく動かすと元の能力が崩れる
LORA_RATE = 2e-4
WHOLE_RATE = 2e-5

# 更新の回数の目安と, エポック数の下と上. 既製のモデルの調整は少ない回数で終わ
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
LANGUAGE_GROUPS = (
    "分割は、同じ問いの行がいつも同じ側に入るように、問いの列でグループごとにし"
    "てください (画面では、初めからそうなっています)。"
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
LANGUAGE_CONFIG = '''
# 文の扱い
language:
  # 問いを, モデルの対話の書き方で包むか. auto なら, 書き方を持つモデルだけ
  chat: auto
  # これより長い件は, 学習にも評価にも使わない (問いと答えを合わせたトークン)
  max_tokens: 1024
  # 学習の前と後に, 実際に答えを書かせる件数と, 1 件に書かせるトークンの上限
  written: 8
  new_tokens: 128
'''

# 表の列を取り出す関数 (文の列は文字のまま)
TEXT_VALUES = f'''\
{inspect.getsource(is_nested)}

''' + '''\
def split_values(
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
        文の列の, 式の名前 (text_uses の値)

    Returns
    ----------
    values: dict
        式の名前から, 文字の並びか, (件数, 1) の値
    """
    frame, values, faults = dataset.frames[split], {}, []
    for name, column in names.items():
        if column not in frame:
            faults.append(f"列 {column} が、データセットにありません。")
        elif frame[column].isna().any():
            faults.append(
                f"列 {column} に、欠けた値があります。データの分析で「欠損のあ"
                "る行の削除」の手順を足してください。"
            )
        elif name in texts and any(map(is_nested, frame[column])):
            faults.append(
                f"列 {column} には、1 行に 1 つの文でなく、発言などの並びが入っ"
                "ています。1 行に 1 組の、問いの列と答えの列に分けてくださ"
                "い。"
            )
        elif name in texts:
            values[name] = [str(value) for value in frame[column]]
        elif frame[column].dtype.kind not in "biuf":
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
'''

# 文を番号の並びにする関数
NUMBER_PART = '''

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
        列の名前から, prompt (問い), answer (答え), whole (文の全体)
    """
    uses = {}
    for item in cfg.compose.sequences.values():
        if "prompt" in item:
            uses[item["prompt"]] = "prompt"
        uses[item["answer"]] = "answer" if "prompt" in item else "whole"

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
        名前から, 既製のモデル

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
        番号の並び (答えと文の全体は, 終わりの印まで)
    """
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


def repeated_notes(cfg: Any, tensors: dict) -> list:
    """
    学習用と同じ問いが, 検証用かテスト用にもあることを伝える文を作る関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences)
    tensors: dict
        分割の名前から, 名前を付けたデータ (文の列は文字の並び)

    Returns
    ----------
    notes: list
        分割ごとの文 (同じ問いが無ければ空)
    """
    # 問いが無ければ, 文の全体を比べる
    first = next(iter(cfg.compose.sequences.values()))
    column = first.get("prompt", first["answer"])
    learned, notes = set(tensors["train"][column]), []
    for split, values in tensors.items():
        count = sum(text in learned for text in values[column])
        if split != "train" and count:
            notes.append(
                f"{split}: {len(values[column])} 件のうち {count} 件は、列 "
                f"{column} の文が学習用にもあるので、覚えた答えを書けるかを確か"
                "めることになります。データの分析で、分割をグループごとにし、こ"
                "の列で分けてください。"
            )

    return notes


def number_texts(
    cfg: Any, tokenizer: Any, tensors: dict
) -> tuple[dict, list, list]:
    """
    文の列を番号の並びにし, 答えを書かせる件を選ぶ関数

    Parameters
    ----------
    cfg: Any
        config (compose.sequences と language)
    tokenizer: Any
        tokenizer
    tensors: dict
        分割の名前から, 名前を付けたデータ (文の列は文字の並び)

    Returns
    ----------
    tensors: dict
        文の列を番号の並びにしたデータ (長すぎる件を除いたもの)
    samples: list
        答えを書かせる件 (ids, prompt, target の辞書)
    notes: list
        学習用と同じ問いの件の数と, 除いた件の数の文
    """
    uses, limit = text_uses(cfg), int(cfg.language.max_tokens)
    items = list(cfg.compose.sequences.values())
    chat = bool(tokenizer.chat_template) if cfg.language.chat == "auto" else (
        bool(cfg.language.chat)
    )
    found, notes, samples = {}, repeated_notes(cfg, tensors), []
    for split, values in tensors.items():
        ids = {name: [numbered(tokenizer, use, text, chat)
                      for text in values[name]]
               for name, use in uses.items()}
        count = len(ids[next(iter(ids))])
        kept = [row for row in range(count) if all(
            sum(len(ids[column][row]) for column in item.values()) <= limit
            for item in items
        )]
        if count > len(kept):
            notes.append(
                f"{split}: {count} 件のうち {count - len(kept)} 件は、{limit} "
                "トークンより長いので使いません。"
            )
        if not kept:
            stop(f"{split} に、使える長さの件がありません。", [
                *notes, "config の language の max_tokens を大きくしてください。"
            ])
        found[split] = {
            name: [ids[name][row] for row in kept] if name in ids
            else value[kept] for name, value in values.items()
        }

        # 最後の分割 (テスト用か, 無ければ検証用) から, 1 つ目の文の行の件
        samples = [
            sample_of(tokenizer, items[0], values, ids, row)
            for row in kept[:int(cfg.language.written)]
        ]

    return found, samples, notes


def sample_of(
    tokenizer: Any, item: Any, values: dict, ids: dict, row: int
) -> dict:
    """
    答えを書かせる 1 件を作る関数

    Parameters
    ----------
    tokenizer: Any
        tokenizer
    item: Any
        文の行 (prompt と answer. 問いが無ければ answer だけ)
    values: dict
        文字のままのデータ
    ids: dict
        番号の並びにしたデータ
    row: int
        件の番号

    Returns
    ----------
    sample: dict
        読ませる番号の並び ids と, その文 prompt と, 正解の文 target (問いが無
        ければ, 文の前の半分を読ませ, 後ろの半分を正解とする)
    """
    if "prompt" in item:
        sample = {"ids": ids[item["prompt"]][row],
                  "prompt": values[item["prompt"]][row],
                  "target": values[item["answer"]][row]}
    else:
        whole = ids[item["answer"]][row]
        half = max(len(whole) // 2, 1)
        sample = {"ids": whole[:half],
                  "prompt": tokenizer.decode(whole[:half],
                                             skip_special_tokens=True),
                  "target": tokenizer.decode(whole[half:],
                                             skip_special_tokens=True)}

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
                eos_token_id=tokenizer.eos_token_id,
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
'''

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
    tensors, samples, notes = number_texts(cfg, tokenizer, tensors)''')

# main の中で, 学習の前と後に書かせる行
BEFORE_LINES = Template('''
    for note in notes:
        experiment.logger.info(note)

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


def ready_names(reading: Reading) -> list[str]:
    """
    既製のモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    names: list[str]
        重みを別に持つモデルの名前 (LoRA を切って呼ぶだけのものは除く)
    """
    names = [
        name for name, network in reading.networks.items()
        if "pretrained" in network
        or "pretrained" in reading.networks.get(network.get("copies"), {})
    ]

    return names


def learned_names(reading: Reading) -> list[str]:
    """
    学習する既製のモデルの名前を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    names: list[str]
        固定していないモデルの名前
    """
    names = [name for name in ready_names(reading)
             if not reading.models[name].get("frozen")]

    return names


def fixed_names(reading: Reading) -> list[str]:
    """
    手本にする, 固定した既製のモデルの名前を返す関数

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
    names = [name for name, network in reading.networks.items()
             if "pretrained" in network and reading.models[name].get("frozen")]

    return names


def language_rate(reading: Reading) -> str:
    """
    config に書く, 既製のモデルの学習率を返す関数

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
        "- `trained_weights.pt`: 学習した重み" + (
            " (LoRA の足した重みだけ. 使い方は下の「学習したモデルを使う」)"
            if added else ""
        ),
        "", "`terms` の検証用の値が途中から上がるなら, 学習用の文を覚え始めてい"
        "る. `trainer.epochs` を減らす."
    ]

    return lines


def merge_lines(reading: Reading) -> list[str]:
    """
    README の「学習したモデルを使う」の節を作る関数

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
        "", "## 学習したモデルを使う", "",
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
        "- 問いの渡し方: `language.chat`. 対話の書き方を持つモデルでは, 問いをユ"
        "ーザーの発言として渡す. false なら, 問いの文のすぐ後に答えの文を続け"
        "る (間の改行や記号は, 列の文に入れておく)"
    ]
    if any(model.get("lora") for model in reading.models.values()):
        lines.append(
            "- LoRA の大きさ: `compose.models` の `lora`. 大きいほど多くを変えら"
            "れる"
        )

    return lines


def ready_spec(place: str, root: Path) -> dict:
    """
    既製の言語モデルの定義を書く関数

    Parameters
    ----------
    place: str
        Hugging Face の名前か, 重みのフォルダ
    root: Path
        フォルダの場所の元にするディレクトリ (学習のプロジェクト)

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義
    """
    folder = root / place
    spec = {
        "format_version": 1, "name": "default",
        "description": "既製の言語モデル。続きのトークンごとの点を出す。",
        "inputs": {
            "input_ids": {"shape": [2, 16], "dtype": "int64"},
            "attention_mask": {"shape": [2, 16], "dtype": "int64",
                               "fill": "ones"}
        },
        "nodes": {"lm": {
            "unit": "hf.AutoModelForCausalLM",
            "params": {"model_name": str(folder.resolve())
                       if folder.is_dir() else place},
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask"}
        }},
        "outputs": {"logits": "lm:logits"}
    }

    return spec


def ready_params(spec: dict) -> dict:
    """
    定義の中の, 既製の言語モデルの部品の引数を返す関数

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
             and node.get("unit") == "hf.AutoModelForCausalLM"]
    params = found[0] if len(found) == 1 else {}

    return params


def replaced_name(text: str, shown: str) -> str:
    """
    定義の文の, 既製の言語モデルの名前の所だけを書き替える関数

    Parameters
    ----------
    text: str
        定義の文 (YAML. 既製の言語モデルの部品が 1 つで, 名前がある)
    shown: str
        新しい名前 (引用符で囲んだもの)

    Returns
    ----------
    fixed: str
        名前だけが違う文
    """
    def parts(node: Any) -> dict:
        found = {key.value: item for key, item in node.value} if (
            isinstance(node, yaml.MappingNode)
        ) else {}
        return found

    fixed = text
    nodes = parts(yaml.compose(text, yaml.SafeLoader)).get("nodes")
    for node in map(parts, parts(nodes).values()):
        name, unit = parts(node.get("params")).get("model_name"), (
            getattr(node.get("unit"), "value", None)
        )
        if name is not None and unit == "hf.AutoModelForCausalLM":
            fixed = "".join([text[:name.start_mark.index], shown,
                             text[name.end_mark.index:]])

    return fixed


def rename_ready(file: Path, place: str, root: Path) -> bool:
    """
    前に書き出した定義の, 既製のモデルの名前だけを新しくする関数

    定義は手で直せるので, 書き出し直しても残す. 名前まで残すと, 画面で選んだ
    ものと違うモデルが学習される

    Parameters
    ----------
    file: Path
        定義の場所
    place: str
        新しい, Hugging Face の名前か重みのフォルダ
    root: Path
        学習のプロジェクト

    Returns
    ----------
    renamed: bool
        書き替えたか (名前が同じか, 既製のモデルの部品が 1 つに決まらなければ
        False)
    """
    text = file.read_text(encoding="utf-8")
    try:
        spec = yaml.safe_load(text)
    except yaml.YAMLError:
        # 読めない定義は, 学習のコードが直す所を伝える
        return False
    params = ready_params(spec)
    name = ready_params(ready_spec(place, root))["model_name"]
    if params.get("model_name", name) == name:
        return False

    # 手で書いたコメントが消えないように, 名前の所だけを書き替える
    params["model_name"] = name
    fixed = replaced_name(text, json.dumps(name, ensure_ascii=False))
    try:
        kept = yaml.safe_load(fixed) == spec
    except yaml.YAMLError:
        kept = False
    if not kept:
        fixed = yaml.safe_dump(spec, allow_unicode=True, sort_keys=False)
    file.write_text(fixed, encoding="utf-8")

    return True


# 学習のスクリプトに書く, 定義を書く関数 (書き出すときに使うものと同じ) と, 定
# 義から組み立てる関数
READY_PART = Template(
    f"\n\n{inspect.getsource(ready_spec)}\n\n{inspect.getsource(ready_params)}"
    '''

def build_ready(name: str, place: str, spec: Path) -> torch.nn.Module:
    """
    既製の言語モデルを, 定義から組み立てる関数

    Parameters
    ----------
    name: str
        モデルの名前
    place: str
        config の pretrained (Hugging Face の名前か, 重みのフォルダ)
    spec: Path
        定義の場所

    Returns
    ----------
    network: torch.nn.Module
        重みを読んだモデル
    """
    # 名前が違うと, config に残る名前と違うモデルが学習される
    chosen = ready_params(ready_spec(place, PROJECT_DIR))["model_name"]
    named = ready_params(load_spec(spec)).get("model_name", chosen)
    if named not in (place, chosen):
        stop(f"モデル {name} の名前が、設定と定義で違います。", [
            f"問題の設定から書いた名前は {place} (config の networks)、定義の名"
            f"前は {named} ({spec.name} の model_name) です。",
            "使う方の名前を、問題の設定の「$title」の "
            f"{name} の行に書いて、同じ場所に書き出し直すと、両方がそろいま"
            "す。"
        ])
    try:
        network = build_model(spec)
    except Exception as error:
        stop_loading(name, place, error)

    return network


def stop_loading(name: str, place: str, error: Exception) -> None:
    """
    既製のモデルを読み込めないときに, 直す所を伝えて終える関数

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
    lines = [str(allowed)] if allowed else [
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
