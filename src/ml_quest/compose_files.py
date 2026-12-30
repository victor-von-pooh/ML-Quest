# 役割「式で組み立てる」の式で, 画像, 音声, 配列, 点群のファイルの場所を書いた表の
# 列を使ったときの案内. そういう列は, 組として読み込めなければ文字の列になり, 文の
# モデルに渡せば, 計算も学習も終わりまで進む. 読むのは「000.wav」のような名前の文
# 字で, ファイルの中身ではないので, それと, 中身を使うための置き方を伝える
import ast
from pathlib import PurePosixPath
from typing import Mapping, Optional

import pandas as pd

from ml_quest.compose_clouds import CLOUD
from ml_quest.compose_kinds import MARKS, written_trees
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_names import (
    CONTENT_NAMES, FILE_WORDS, KIND_WORDS, PARTNER_KINDS
)

# 画像や音声と組にして読み込める配列の, ファイルの終わり
ARRAY_FILE = ".npy"

# フォルダにファイルと一緒に置く, 表の名前と, ファイルの場所を書く列の名前
TABLE_FILE, PLACE_COLUMN = "metadata.csv", "file_name"

# 置き直した後にすること
AGAIN = "データを入れ直してください。"


def file_kind(
    values: pd.Series, endings: Mapping[str, tuple]
) -> Optional[str]:
    """
    列の値が, どれも同じ種類のファイルの場所かを調べる関数

    Parameters
    ----------
    values: pd.Series
        列の値
    endings: Mapping[str, tuple]
        ファイルの種類から, 小文字の拡張子

    Returns
    ----------
    found: Optional[str]
        種類 (endings の鍵. 値が無いか, 1 つでも違えば None)
    """
    held = list(values.dropna())
    found = next((
        kind for kind, ending in endings.items() if held and all(
            isinstance(value, str) and value.lower().endswith(ending)
            for value in held
        )
    ), None)

    return found


def with_files(
    kinds: Mapping[str, dict], frame: pd.DataFrame,
    endings: Mapping[str, tuple], main: Optional[str] = None
) -> dict[str, dict]:
    """
    文字の列の記録に, ファイルの場所を書いた列であることを足す関数

    Parameters
    ----------
    kinds: Mapping[str, dict]
        column_kinds.kind_traits の結果
    frame: pd.DataFrame
        表
    endings: Mapping[str, tuple]
        ファイルの種類から, 小文字の拡張子
    main: Optional[str] = None
        1 件の中身の種類 (表だけのデータなら None)

    Returns
    ----------
    traits: dict[str, dict]
        同じ列の名前から, ファイルの場所の列に files (kind は種類, example は値の
        例, beside は 1 件の中身の種類) を足したもの
    """
    traits = {}
    for column, trait in kinds.items():
        kind = file_kind(frame[column], endings)
        traits[column] = trait if kind is None else {**trait, "files": {
            "kind": kind, "example": str(frame[column].dropna().iloc[0]),
            **({"beside": main} if main else {})
        }}

    return traits


def file_traits(traits: Mapping[str, Mapping]) -> dict[str, Mapping]:
    """
    ファイルの場所を書いた列の記録だけを返す関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    held: dict[str, Mapping]
        式で使う名前から, 列の記録
    """
    held = {name: trait for name, trait in traits.items()
            if trait.get("files")}

    return held


def is_readable(files: Mapping, lead: str) -> bool:
    """
    ファイルをそのまま置けば, 件の中身と組にして読み込めるかを返す関数

    Parameters
    ----------
    files: Mapping
        列の記録の files
    lead: str
        件の中身の種類 (image か audio)

    Returns
    ----------
    readable: bool
        同じ種類か, 画像と点群のように組にできる種類か, .npy の配列なら True
    """
    ending = PurePosixPath(files["example"]).suffix.lower()
    readable = files["kind"] in PARTNER_KINDS.get(lead, (lead,)) or (
        ending == ARRAY_FILE
    )

    return readable


def arrays_way(subject: str, count: int) -> str:
    """
    配列と点群だけがあるデータを, 組として読み込める置き方の文を作る関数

    Parameters
    ----------
    subject: str
        2 つのときの, その 2 つの呼び方
    count: int
        1 件にあるファイルの数 (2 以上)

    Returns
    ----------
    text: str
        文
    """
    if count == 2:
        text = (
            f"{subject}は、どちらも、1 件ずつ、どの件も同じ形の {ARRAY_FILE} の"
            f"配列にします。表 {TABLE_FILE} の列 {PLACE_COLUMN} に片方の場所、ほ"
            "かの列にもう片方の場所を書き、配列だけを同じフォルダに置いて、"
            f"{AGAIN}"
        )
    else:
        # 1 件ずつの配列で組にできるのは 2 つまで
        text = (
            f"種類ごとに、全ての件を 1 つの {ARRAY_FILE} の配列 (初めの軸が件) "
            "にまとめます。式で使う数の列も、1 列ずつ同じように配列にして、それだ"
            "けを 1 つのフォルダに置き、フォルダごと入れ直してください。"
        )

    return text


def table_way(files: Mapping[str, Mapping], renamed: str) -> str:
    """
    表だけを入れたデータで, 場所を書いたファイルを読み込むための置き方の文を作る関
    数

    Parameters
    ----------
    files: Mapping[str, Mapping]
        ファイルの場所を書いた列の名前から, 記録の files
    renamed: str
        表の名前の変え方 (「〜に」「〜し」のように, 続きのある言い方)

    Returns
    ----------
    text: str
        文
    """
    # 画像か音声があれば, それを件にすると, ほかの列を組にできる
    lead = next((column for kind in FILE_WORDS for column, item
                 in files.items() if item["kind"] == kind))
    kind, others = files[lead]["kind"], {
        column: item for column, item in files.items() if column != lead
    }
    clouds = [column for column, item in files.items()
              if item["kind"] == CLOUD]
    if kind not in KIND_WORDS and others:
        if len(clouds) != 1:
            return arrays_way(f"列 {' と '.join(files)} のファイル",
                              len(files))
        # 点群と組にできるのは配列だけなので, 点群を件にする
        (lead,), kind = clouds, CLOUD
        others = {column: item for column, item in files.items()
                  if column != lead}
    noun = FILE_WORDS[kind]
    ending = PurePosixPath(files[lead]["example"]).suffix
    changed = ""
    if kind == "array" and ending.lower() != ARRAY_FILE:
        changed = f"{noun}を 1 件ずつ {ARRAY_FILE} に変えて、"
        ending = ARRAY_FILE
    ready = [column for column, item in others.items()
             if is_readable(item, kind)]
    apart = [column for column in others if column not in ready]
    text = (
        f"{changed}{renamed}、列 {lead} の名前を {PLACE_COLUMN} に変えて、"
        f"{noun}と一緒に 1 つのフォルダに置き、フォルダごと入れ直してください。列"
        f"には、そのフォルダから見た場所 (0001{ending} や files/0001{ending} な"
        f"ど) を書きます。式では、{noun}は {CONTENT_NAMES[kind]}、ほかの列は列の"
        "名前で使えます。"
    )
    if ready:
        nouns = dict.fromkeys(FILE_WORDS[others[column]["kind"]]
                              for column in ready)
        text += (f"列 {'、'.join(ready)} は、そのままの名前で置くと、組の"
                 f"{'か'.join(nouns)}として読み込みます。")
    if apart:
        nouns = dict.fromkeys(FILE_WORDS[others[column]["kind"]]
                              for column in apart)
        form = "" if kind == CLOUD else "どの件も同じ形の "
        text += (f"列 {'、'.join(apart)} の{'と'.join(nouns)}は、1 件ずつ、"
                 f"{form}{ARRAY_FILE} の配列に変えて置き、列にその場所を書くと、"
                 "組の配列として読み込みます。")

    return text


def file_way(name: str, traits: Mapping[str, Mapping]) -> str:
    """
    列に場所を書いたファイルの中身を, 式で使うための置き方の文を作る関数

    Parameters
    ----------
    name: str
        式で使う名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    text: str
        文
    """
    held = {trait["column"]: trait["files"]
            for trait in file_traits(traits).values()}
    files = traits[name]["files"]
    kind, main = files["kind"], files.get("beside")
    noun, meant = FILE_WORDS[kind], f"{FILE_WORDS[kind]}の中身を使うなら、"
    if main is None:
        return (f"表だけを入れたときは、{noun}は読み込みません。{meant}"
                + table_way(held, f"表を {TABLE_FILE} という名前の CSV にし"))
    if main not in FILE_WORDS:
        # グラフの頂点など, ファイルと組にできないもの
        return f"{meant}{noun}から計算した数を、表の数の列にして、{AGAIN}"

    # 画像か音声が件の側か, 列のどれかにあれば, それを件にする
    kinds = [main, *(item["kind"] for item in held.values())]
    lead = next((item for item in kinds if item in KIND_WORDS), None)
    ending = PurePosixPath(files["example"]).suffix.lower()
    valued = main == CLOUD and kind == "array" and lead is None
    if is_readable(files, main) and (
        main == lead or main == "array" and len(held) == 1 or valued
    ):
        text = (
            f"{noun}は、ファイルが見つかれば、組として読み込みます。{meant}その"
            "ファイルも同じフォルダに置き、列に、フォルダから見た場所 (0001"
            f"{ending} や files/0001{ending} など) を書いて、{AGAIN}"
        )
    elif valued:
        # 点の数は件ごとに違ってもよいので, 同じ形とは言わない
        text = (
            f"{FILE_WORDS[main]}と組にして読み込めるのは、{ARRAY_FILE} の配列で"
            f"す。{meant}1 件ずつ、{ARRAY_FILE} の配列に変えて同じフォルダに置き、"
            f"列にその場所を書いて、{AGAIN}"
        )
    elif main == lead:
        partners = "と".join(FILE_WORDS[kind] for kind in PARTNER_KINDS[main])
        text = (
            f"{FILE_WORDS[main]}と組にして読み込めるのは、{partners}と、"
            f"{ARRAY_FILE} の配列です。"
            f"{meant}1 件ずつ、どの件も同じ形の "
            f"{ARRAY_FILE} の配列に変えて同じフォルダに置き、列にその場所を書いて"
            f"、{AGAIN}"
        )
    elif lead is None:
        pair = "と".join(dict.fromkeys([FILE_WORDS[main], noun]))
        text = f"{meant}{arrays_way(pair, 1 + len(held))}"
    else:
        # 配列と点群は件の側から外し, 画像か音声の相手にする
        rest = [item for item in dict.fromkeys(kinds) if item != lead]
        ready = [FILE_WORDS[item] for item in rest
                 if item in PARTNER_KINDS[lead]]
        turned = [FILE_WORDS[item] for item in rest
                  if item not in PARTNER_KINDS[lead]]
        front = FILE_WORDS[lead]
        text = f"{meant}表の列 {PLACE_COLUMN} には{front}の場所を書きます。"
        if ready:
            text += (f"{'と'.join(ready)}は、ファイルを変えずに、ほかの列にその場"
                     "所を書いてください。")
        if turned:
            text += (f"{'と'.join(turned)}は、1 件ずつ、どの件も同じ形の "
                     f"{ARRAY_FILE} の配列にして、ほかの列にその場所を書いてくださ"
                     "い。")
        placed = "と".join([front, *ready, *(["配列"] if turned else [])])
        text += f"{placed}だけを同じフォルダに置いて、{AGAIN}"
        if CLOUD in rest and CLOUD in PARTNER_KINDS[lead]:
            # 点群のあるフォルダは, 式に image と書くまで点群のデータとして読む
            text += (f"式では、{front}は {CONTENT_NAMES[lead]}、"
                     f"{FILE_WORDS[CLOUD]}は列の名前で使えます。")

    return text


def file_text(name: str, traits: Mapping[str, Mapping]) -> str:
    """
    ファイルの場所を書いた列を, 式で使っていることを伝える文を作る関数

    Parameters
    ----------
    name: str
        式で使う名前
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    text: str
        直す所の文
    """
    files = traits[name]["files"]
    noun = FILE_WORDS[files["kind"]]
    text = (
        f"{name} は、{noun}のファイルの場所 (例: {files['example']}) を書いた列"
        f"です。{noun}の中身は読み込んでいません。公開の文のモデルに渡しても、読む"
        f"のはファイルの名前の文字です。{file_way(name, traits)}"
    )

    return text


def passed_text(
    name: str, passed: str, traits: Mapping[str, Mapping]
) -> str:
    """
    モデルに渡すのがファイルの中身でないことの, 確認を求める文を作る関数

    Parameters
    ----------
    name: str
        式で使う名前
    passed: str
        中身の代わりに渡すもの
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    text: str
        画面の文
    """
    files = traits[name]["files"]
    noun = FILE_WORDS[files["kind"]]
    text = (
        f"{name} は、{noun}のファイルの場所 (例: {files['example']}) を書いた列"
        f"です。モデルに渡すのは、{noun}の中身ではなく、{passed}です。"
        f"{file_way(name, traits)}{passed}を渡すつもりなら、このままで構いませ"
        "ん。"
    )

    return text


def file_notes(
    reading: Reading, traits: Mapping[str, Mapping]
) -> list[Fault]:
    """
    ファイルの場所を書いた列をモデルに渡す所の, 確認を求める文を返す関数

    名前の文字や, どのファイルかの番号を渡すつもりのこともあるので, 止めない

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    notes: list[Fault]
        確認を求める所 (列ごとに初めの 1 つ)
    """
    held = file_traits(traits)

    # モデルに渡す所に付けた名前から, 元の列と, 渡すもの
    given = {
        **{mark: (item["column"], "ファイルの名前の文字")
           for mark, item in reading.encoded.items()
           if item["column"] in held},
        **{mark: (name, "どのファイルかを区別する番号")
           for name in held if name in reading.kinds
           for mark in reading.values if mark.rstrip("_") == f"{name}{MARKS}"}
    }
    if not given:
        return []
    places = [("names", name, port.get("source"))
              for name, network in reading.networks.items()
              for port in network.get("inputs", {}).values()]
    places += [(place, name, item.id)
               for place, name, tree in written_trees(reading)
               for item in ast.walk(tree) if isinstance(item, ast.Name)]
    found = [(place, name, *given[mark]) for place, name, mark in places
             if mark in given and (place, name) in reading.lines]
    if not any("beside" in trait["files"] for trait in held.values()):
        # 表だけなら, どのファイルを件にするかは, 式で使う列だけで決める
        used = {column for _, _, column, _ in found}
        traits = {name: held[name] for name in held if name in used}
    notes: dict[str, Fault] = {}
    for place, name, column, passed in found:
        if column not in notes:
            notes[column] = Fault(place, *reading.lines[place, name],
                                  passed_text(column, passed, traits))

    return list(notes.values())
