# 1 枚のグラフの, 学習用, 検証用, テスト用の頂点か辺の印. グラフは分けずに毎回
# 全て渡すので, 式がどの答えを学習に使い, どの答えで確かめるかを, この印で書く.
# 答えが一部の頂点にだけあれば, 答えのある頂点を無作為に分け, 分け方の列があれば
# そのとおりにする
from typing import Any, Mapping, Optional

from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_names import PER_NAMES, mark_groups
from ml_quest.given_split import PART_RATIOS


def known_mark(traits: Mapping[str, Mapping], name: str) -> Optional[str]:
    """
    値の無い所のある名前の, 値があるかの印の名前を返す関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録
    name: str
        値の名前

    Returns
    ----------
    mark: Optional[str]
        道のり_known など (値がそろっていれば None)
    """
    mark = next((item for item, trait in traits.items()
                 if trait.get("known_of") == name), None)

    return mark


def check_answers(
    reading: Reading, used: Mapping[tuple[str, str], set[str]],
    steady: list[str]
) -> None:
    """
    答えの使い方が, 書いた人のつもりと違うかもしれない所を, 確認を求める所に
    足し, 最良の時点を選ぶ値を決める関数

    Parameters
    ----------
    reading: Reading
        読んだ行 (直す所の無いもの)
    used: Mapping[tuple[str, str], set[str]]
        欄 (terms か measures) と式の名前から, 式の計算に要る全ての名前
    steady: list[str]
        学習の間いつも同じ条件になる, 守る条件の名前

    Returns
    ----------
    None
    """
    traits = reading.graph
    groups = mark_groups(traits)
    for (field, name), names in used.items():
        message = next((text for answer in traits if (
            text := answer_message(traits, groups, answer, names,
                                   field == "terms")
        )), "")
        if message:
            number, shown = reading.lines[(field, name)]
            reading.notes.append(Fault(field, number, shown, message))

    # 検証用の答えで測る値が 1 つだけなら, 最良の時点はそれで選ぶ. 選ばなけれ
    # ば, 学習用の答えだけに合い過ぎた最後の方の時点が残る. いつも同じ条件があ
    # る課題では, 条件を破った時点を残さないように, 最後の時点を使う
    checked = {marks["valid"] for marks in groups.values() if "valid" in marks}
    chosen = [name for (field, name), names in used.items()
              if field == "measures" and names & checked
              and "better" in reading.measures[name]
              and not reading.measures[name].get("final")]
    if reading.best is None and len(chosen) == 1 and not steady:
        reading.best = chosen[0]


def answer_message(
    traits: Mapping[str, Mapping], groups: Mapping[str, Mapping[str, str]],
    answer: str, names: set[str], learning: bool
) -> str:
    """
    式が値の無い所を 0 のまま使うか, 確かめるための答えまで学習に使うことを伝え
    る関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録
    groups: Mapping[str, Mapping[str, str]]
        mark_groups の結果
    answer: str
        調べる値か, 分け方の列の名前
    names: set[str]
        式の計算に要る全ての名前
    learning: bool
        学習で小さくする式か (結果の確認に使う値なら False)

    Returns
    ----------
    message: str
        確認を求める文 (無ければ空)
    """
    marks, known = groups.get(answer, {}), known_mark(traits, answer)
    held = [mark for part, mark in marks.items() if part != "train"]
    taken = [mark for mark in held if mark in names]
    message = ""
    if learning and taken:
        message = (
            f"{'と '.join(taken)} の印の付いた答えは、学習の結果を確かめるための"
            f"ものです。学習に使うと、知らない所での良さが分からなくなります。小"
            f"さくする式には {marks['train']} だけを使ってください。"
        )
    elif learning and known in names and held and (
        marks["train"] not in names
    ):
        message = (
            f"{known} を使うと、検証用とテスト用の {answer} も学習に使います。知ら"
            f"ない所での良さも確かめるなら、{known} の代わりに {marks['train']} を"
            "使ってください。"
        )
    elif known is not None and answer in names and not names & {
        known, *marks.values()
    }:
        per = PER_NAMES[traits[answer]["per"]]
        mark = marks.get("train" if learning else "valid", known)
        message = (
            f"{answer} には値の無い{per}があり、そこでは 0 として計算します。値の"
            f"ある{per}だけを使うなら、「sum({mark} * (予測 - {answer})^2) / sum("
            f"{mark})」のように、印の {mark} を掛けてください。"
        )

    return message


def part_settings(
    traits: Mapping[str, Mapping], names: list[str]
) -> list[dict[str, Any]]:
    """
    式で使う印の, config の data.parts に書く作り方を返す関数

    Parameters
    ----------
    traits: Mapping[str, Mapping]
        グラフのデータの名前から, data.shapes の記録
    names: list[str]
        式で使うデータの名前

    Returns
    ----------
    rows: list[dict[str, Any]]
        marks (分割の名前から, 式で使う印の名前) と, 分け方の列があれば column
        と words (分割の名前から列の値), 無ければ known (値があるかの配列),
        検証用とテスト用の割合 valid と test, 乱数の種 seed
    """
    rows = []
    for name, marks in mark_groups(traits).items():
        used = {part: mark for part, mark in marks.items() if mark in names}
        if not used:
            continue
        words = {part: traits[mark]["words"] for part, mark in marks.items()
                 if "words" in traits[mark]}
        known = known_mark(traits, name)
        rows.append({"marks": used, **(
            {"column": traits[name]["array"], "words": words} if words else
            {"known": traits[known]["array"], **PART_RATIOS, "seed": 0}
        )})

    return rows
