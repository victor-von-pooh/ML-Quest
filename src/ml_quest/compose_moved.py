# 役割「式で組み立てる」の, 入れた配列の軸を並べ替えて読んでいることの伝え方. ファイ
# ルの軸の順で書いた式は, 大きさが合わないとだけ伝えても, どこを直すかが分からない
from dataclasses import replace
import re
from typing import Mapping

from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_names import size_text
from ml_quest.compose_numbers import NAME

# 軸の順を取り違えたときに出る文にある言葉
SIZE_WORDS = ("大きさ", "軸", "当たる値", "の番号が")


def tell_moved(reading: Reading, traits: Mapping[str, Mapping]) -> None:
    """
    軸を並べ替えて読んだ配列を使う式の, 大きさの食い違いの文に, 今の軸の順を足す
    関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の文を替える)
    traits: Mapping[str, Mapping]
        データの名前から, データを入れたときの形の記録

    Returns
    ----------
    None
    """
    waiting = {name: trait for name, trait in traits.items()
               if "stored" in trait and trait.get("shape")}
    for faults in (reading.faults, reading.unfit):
        for index, fault in enumerate(faults):
            name = next((name for name in waiting if is_misread(
                reading, fault, name
            )), None)
            if name is None:
                continue

            # 同じ配列の文は, 初めの 1 か所だけに足す
            trait = waiting.pop(name)
            faults[index] = replace(fault, message=(
                f"{fault.message}{name} は、ファイルの {size_text(trait['stored'])}"
                " の最後の軸を先頭に移して、"
                f"{size_text(trait['shape'])} の順で読んでいます。モデルの行の大"
                "きさも、[ ] の番号と dim も、この順で書いてください。"
            ))


def is_misread(reading: Reading, fault: Fault, name: str) -> bool:
    """
    大きさの食い違いの文で, その行の式が, 途中の量を通して配列を使うかを返す関数

    Parameters
    ----------
    reading: Reading
        読んだ行
    fault: Fault
        直す所
    name: str
        配列の名前

    Returns
    ----------
    found: bool
        使うなら True
    """
    if not any(word in fault.message for word in SIZE_WORDS):
        return False
    seen: set[str] = set()
    texts = [fault.text, fault.message]
    while texts:
        words = set(re.findall(NAME, texts.pop())) - seen
        seen |= words
        texts += [reading.values[word] for word in words
                  if word in reading.values]
        texts += [str(reading.states[word][key]) for word in words
                  if word in reading.states for key in ("start", "next")]
    found = name in seen

    return found
