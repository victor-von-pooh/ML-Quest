# 役割「式で組み立てる」の式で, 文字の列 (絵の説明, 質問と答えなど) を公開の文のモ
# デルに渡せるようにする所. 文はデータの分析の段階で, モデルごとの決まった区切り方
# で番号の並びに直して書き出す. 同じ列を種類ごとの番号としても使えるように, 番号の
# 並びには別の名前を付ける
import ast
import math
import re
from typing import Mapping, Optional

from ml_quest.compose_check import used_names
from ml_quest.compose_files import file_text, file_traits
from ml_quest.compose_hints import misused_text
from ml_quest.compose_kinds import parsed, respell, spliced, written_trees
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_names import CONTENT_NAMES
from ml_quest.compose_public import TEXT, family_of, is_public
from ml_quest.compose_shapes import calls_of, formula_texts, use_texts
from ml_quest.formula_book import Book
from ml_quest.formula_syntax import FUNCTIONS

# 文のモデルに渡す所に付ける名前の終わり
MARK = "の文"

# 配布元が, 文の前に決まった言葉を付けて学習したモデルの名前と, その言葉
PREFIXES = ((re.compile(r"(?:^|[_.-])e5(?![^\W\d_])", re.IGNORECASE),
             "query: "),)

# 文を番号の並びにする長さ. ほとんどの文は, 文字の数より少ない番号になる. 始めと終
# わりの印の分を足して, 数の倍数に切り上げる. 上限は, 見本のモデルの配布元の設定
LENGTH_STEP, LENGTH_LIMIT, SPARE = 8, 128, 4

# 1 回の更新で使う件の数の中に, 同じ文の付いた別の件が, 1 件につき平均でこれより多
# く入るなら, 組を引き離す式の値の読み方を伝える. 少なければ, 値はほとんど変わらない
BATCH, REPEATED = 64, 1.0


def settle_letters(
    reading: Reading, data: Mapping[str, Optional[list]],
    traits: Mapping[str, Mapping]
) -> dict[str, Optional[list]]:
    """
    文のモデルに文字の列を渡す式を, 学習のコードで計算できる形に直す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (letters に文字の列, encoded に渡す所の記録を残し, 式を替える)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの記録

    Returns
    ----------
    shapes: dict[str, Optional[list]]
        data に, 渡す所に付けた名前を足したもの
    """
    reading.letters = {name: trait for name, trait in traits.items()
                       if trait.get("text") or "names" in trait}
    main = CONTENT_NAMES["text"]
    if main in data and data[main] is None and not traits:
        # 1 件が 1 つの文のデータ
        reading.letters = {main: {}}
    readers = {name: network["pretrained"]
               for name, network in reading.networks.items()
               if "pretrained" in network and reads_text(reading, name)}
    for name in readers:
        reading.networks[name]["reads"] = TEXT
    marks: dict[tuple[str, str], str] = {}
    taken = {*data, *traits, *reading.defined, *reading.broken, *FUNCTIONS}
    for text in [*formula_texts(reading), *use_texts(reading)]:
        for item, reader in passed_letters(reading, text):
            if (item.id, readers[reader]) in marks:
                continue
            mark = item.id if item.id == main and not traits else (
                f"{item.id}{MARK}"
            )
            while mark in taken - {main}:
                mark += "_"
            taken.add(mark)
            marks[item.id, readers[reader]] = mark
            reading.encoded[mark] = {"column": item.id,
                                     "model": readers[reader]}
    if marks:
        respell(reading, lambda text: spliced(text, {
            (item.col_offset, item.end_col_offset):
            marks[item.id, readers[reader]]
            for item, reader in passed_letters(reading, text)
        }))
    shapes = {**data, **letter_shapes(reading)}

    return shapes


def letter_shapes(reading: Reading) -> dict[str, list]:
    """
    文のモデルに渡す所に付けた名前の, 1 件の形を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行

    Returns
    ----------
    shapes: dict[str, list]
        名前から, 番号とマスクの 2 行 x 並びの長さ (長さはデータの分析の手順で決ま
        る)
    """
    shapes = {name: [2, None] for name in reading.encoded}

    return shapes


def reads_text(reading: Reading, name: str) -> bool:
    """
    学習済みのモデルの行が, 文のモデルかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (letters に文字の列がある)
    name: str
        学習済みのモデルの名前

    Returns
    ----------
    reads: bool
        名前から文のモデルと分かるか, 名前からは種類が分からないモデルに文字の列
        だけを渡していれば True
    """
    network = reading.networks[name]
    family = family_of(network["pretrained"])
    if family or "part" in network:
        return family == TEXT and "part" not in network
    given = [node.args for node in calls_of(reading, name)]
    reads = bool(given) and all(
        len(args) == 1 and getattr(args[0], "id", None) in reading.letters
        for args in given
    )

    return reads


def passed_letters(
    reading: Reading, text: str
) -> list[tuple[ast.Name, str]]:
    """
    式の中で, 文字の列を文のモデルにそのまま渡す所を集める関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    text: str
        式

    Returns
    ----------
    found: list[tuple[ast.Name, str]]
        列の名前と, モデルの名前
    """
    named = any(name in text for name in reading.letters)
    tree = parsed(reading, text) if named else None
    found = [
        (node.args[0], node.func.id)
        for node in (ast.walk(tree) if tree is not None else ())
        if isinstance(node, ast.Call) and len(node.args) == 1
        and is_public(reading, node.func.id, TEXT)
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id in reading.letters
    ]

    return found


def token_step(reading: Reading, mark: str) -> dict:
    """
    文のモデルに渡す列を番号の並びにする, データの分析の手順を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    mark: str
        渡す所に付けた名前 (encoded の鍵)

    Returns
    ----------
    step: dict
        ML-EDA の手順. 区切り方と, 文の前に付ける言葉は, モデルの配布元に合わせる
    """
    item = reading.encoded[mark]
    name = item["model"].rstrip("/").rsplit("/", 1)[-1]
    prefix = next((words for form, words in PREFIXES if form.search(name)), "")
    longest = reading.letters[item["column"]].get("longest", LENGTH_LIMIT)
    count = -(-(longest + len(prefix) + SPARE) // LENGTH_STEP)
    step = {"op": "pretrained_tokenizer", "model": item["model"],
            "length": min(count * LENGTH_STEP, LENGTH_LIMIT),
            **({"prefix": prefix} if prefix else {})}

    return step


def tokens_text(reading: Reading, names: list[str]) -> str:
    """
    文の列を番号の並びにして書き出すことを伝える文を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    text: str
        画面の文 (文のモデルに渡す列が無ければ空)
    """
    parts = []
    for mark in names:
        if mark not in reading.encoded:
            continue
        item, step = reading.encoded[mark], token_step(reading, mark)
        parts.append(
            f"文の列 {item['column']} は、「学習済みのモデルの tokenizer でトークン"
            f"化」で、{item['model']} が読める番号の並びにします。並びの長さは "
            f"{step['length']} です。長すぎる文は後ろを切り、切った件数を、書き"
            "出した結果に出します。"
        )
        if "prefix" in step:
            parts.append(
                f"{item['model']} は、文の前に決まった言葉を付けて学習したモデル"
                f"なので、「{step['prefix']}」を付けます。質問で探される側の文書"
                "なら、「文の前に付ける言葉」を「passage: 」に変えてください。"
            )
    text = "".join(parts)

    return text


def letter_faults(
    reading: Reading, data: Mapping[str, Optional[list]]
) -> list[Fault]:
    """
    文字の列の使い方の, 直す所を返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (ほかに直す所の無いもの)
    data: Mapping[str, Optional[list]]
        データの名前から, 1 件の形

    Returns
    ----------
    faults: list[Fault]
        初めに見つけた直す所 (無ければ空)
    """
    if reading.encoded and reading.sequences:
        name = next(name for name, network in reading.networks.items()
                    if network.get("reads") == TEXT)
        fault = Fault("names", *reading.lines["names", name], (
            "言語モデルの調整 (「文」と「会話」の行) と、文の特徴を取り出すモデル"
            "は、まだ 1 つの課題で一緒に使えません。課題を 2 つに分けてください。"
        ))
        return [fault]
    main = CONTENT_NAMES["text"]
    if main in reading.encoded and len(reading.encoded) > 1:
        name = [name for name, network in reading.networks.items()
                if network.get("reads") == TEXT][-1]
        fault = Fault("names", *reading.lines["names", name], (
            "1 件が 1 つの文のデータでは、文のモデルは 1 つだけ使えます。2 つのモ"
            "デルを使うなら、文の列のほかに数の列もある表として入れてください。"
        ))
        return [fault]

    # 種類ごとの番号を付けた列は, 文のモデルに渡さなくても使える. 表の列は, デー
    # タの分析で数に直せば使えるので, 止めずに, データを入れたときの注意で伝える
    plain = {name for name in reading.letters
             if name not in reading.kinds and name not in data}
    rows = [("names", name, item) for name, network in reading.networks.items()
            for port in network.get("inputs", {}).values()
            for item in [port.get("source")] if item in plain]
    for place, name, tree in written_trees(reading) if plain else ():
        given = {id(node.args[0]) for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and node.args
                 and is_public(reading, node.func.id, TEXT)}
        rows += [(place, name, item.id) for item in ast.walk(tree)
                 if getattr(item, "id", None) in plain
                 and id(item) not in given]
    held = file_traits(reading.letters)
    faults = [Fault(place, *reading.lines[place, name], (
        file_text(item, held) if item in held else misused_text(item)
    )) for place, name, item in rows[:1]]

    return faults


def letter_notes(reading: Reading) -> list[Fault]:
    """
    同じ文が何度も出てくる列を, 組どうしを近づける式で使う所の, 確認を求める文を返
    す関数

    nce は, 同じ番号の行のほかを全て違う組とみなす. 種類の名前のような文では, 同じ
    文の付いた件を区別できないので, 正しく学べても値が 0 まで下がらない. 近い順の並
    びは変わらないので, 書き方は止めない

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)

    Returns
    ----------
    notes: list[Fault]
        確認を求める所 (列ごとに初めの 1 つ)
    """
    notes: dict[str, Fault] = {}
    if not reading.encoded:
        return []
    book = Book(reading.models, reading.values, reading.loops)
    for place, name, tree in written_trees(reading):
        if place != "terms":
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or node.func.id != "nce":
                continue
            for mark in used_names(node, book) & reading.encoded.keys():
                column = reading.encoded[mark]["column"]
                trait = reading.letters[column]
                if (BATCH - 1) * trait.get("alike", 0) >= REPEATED:
                    notes.setdefault(column, Fault(
                        place, *reading.lines[place, name],
                        repeated_text(reading, name, column, node)
                    ))

    return list(notes.values())


def repeated_text(
    reading: Reading, name: str, column: str, node: ast.Call
) -> str:
    """
    同じ文が重なると nce の値が下がりきらないことと, 直し方を伝える文を作る関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    name: str
        小さくするものの名前
    column: str
        文の列の名前
    node: ast.Call
        nce の呼び出し

    Returns
    ----------
    text: str
        画面の文. 種類ごとの番号のある列では, 同じ文の付いた件も合う組とみなす式
    """
    trait = reading.letters[column]
    least = math.log(1 + (BATCH - 1) * trait["alike"])
    text = (
        f"{column} には、同じ文が何度も出てきます (違う文は "
        f"{trait['different']:,} 種類)。nce は、同じ文の付いた別の件も違う組とみ"
        f"なすので、正しく学べても、{name} は 0 まで下がりません (1 回の更新に {BATCH}"
        f" 件を使うなら、{least:.1f} くらいまでです)。"
    )
    if column not in reading.kinds:
        return text + (
            "0 に近づくようにするなら、同じ文の付いた件を 1 件ずつに減らしてくださ"
            "い。"
        )

    # 渡した式は, 番号の並びに付けた名前を, 書いた列の名前に戻して見せる
    sides = [ast.unparse(item) for item in node.args]
    for mark, item in reading.encoded.items():
        sides = [side.replace(mark, item["column"]) for side in sides]
    heat = next((ast.unparse(item.value) for item in node.keywords), "0.1")
    text += (
        "同じ文の付いた件も合う組とみなすなら、「式で使うもの」に「前 = "
        f"{sides[0]}」「後 = {sides[1]}」「近さ = (前 / norm(前, dim=1, keepdim"
        "=True)) @ transpose(後 / norm(後, dim=1, keepdim=True)) / "
        f"{heat}」「同じ = {column} == transpose({column})」の 4 行を足し、この行"
        f"を「{name}: -mean(log(sum(softmax(近さ, dim=1) * 同じ, dim=1)))」に替"
        "えてください。"
    )

    return text
