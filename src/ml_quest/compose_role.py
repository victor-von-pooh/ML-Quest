# 役割「式で組み立てる」の答えと, 問題の設定のほかの部分とのつなぎ. 入れたデ
# ータから式で使える名前を作り, 3 つの欄の直す所と, 要約の文を返す
import re
from typing import Optional

from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS, Fault, Reading
from ml_quest.compose_names import column_names, content_names
from ml_quest.compose_shapes import formula_texts
from ml_quest.form import COMPOSE
from ml_quest.formula_syntax import (
    FormulaError, formula_names, parse_formula, relation_of
)
from ml_quest.problem import active_value, content_kind_of, get_value
from ml_quest.questions import PART

# 欄の名前から, 問いの識別子
COMPOSE_KEYS = {name: f"{PART}.compose.{name}" for name in FIELDS}

# 名前が無いと伝える文に足す, データを使うときの案内
DATA_HINT = ("手元のデータの名前なら、「手元のデータはどこにありますか」に、先"
             "にデータを入れてください。")

# 名前が無いと伝える文 (名前の後に, 似た名前か, 使える名前の一覧が続く)
UNKNOWN_NAME = re.compile(
    r"(\w+) という名前がありません。((?:近い|使える)名前|名前の代わり|$)"
)


def is_composed(problem: dict) -> bool:
    """
    書いた式から学習のコードを組み立てる問題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    composed: bool
        機械学習を使い, 雛形が「式で組み立てる」か
    """
    composed = active_value(problem, f"{PART}.role") == COMPOSE

    return composed


def data_columns(problem: dict) -> dict[str, str]:
    """
    入れた表の, 式で使う名前から列の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    columns: dict[str, str]
        式で使う名前から, 列の名前
    """
    columns = column_names(get_value(problem, "information.columns"))

    return columns


def data_shapes(problem: dict) -> dict[str, Optional[list]]:
    """
    入れたデータの, 式で使える名前と 1 件の形を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    shapes: dict[str, Optional[list]]
        名前から 1 件の形 (表の列は 1 列. データを読むまで決まらない中身は
        None. データを入れていなければ空)
    """
    if not get_value(problem, "data.source"):
        return {}
    names = content_names(content_kind_of(problem))
    shapes: dict[str, Optional[list]] = {name: None for name in names}
    if not names:
        shapes = {name: [1] for name in data_columns(problem)}

    return shapes


def read_composed(problem: dict) -> Reading:
    """
    3 つの欄の答えを読み, 直す所を確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    reading: Reading
        読んだ行
    """
    texts = [active_value(problem, key) for key in COMPOSE_KEYS.values()]
    reading = read_compose(
        *(text if isinstance(text, str) else None for text in texts),
        data_shapes(problem)
    )

    return reading


def compose_faults(problem: dict) -> list[tuple[str, str]]:
    """
    3 つの欄の直す所を, 画面の文で返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    faults: list[tuple[str, str]]
        問いの識別子と文 (直す所が無ければ空). 答えていない欄は, 答えの抜け
        の確認が伝えるので除く
    """
    reading = read_composed(problem)
    given = bool(get_value(problem, "data.source"))
    faults = [
        (COMPOSE_KEYS[fault.field], fault.sentence + name_hint(fault, given))
        for fault in reading.faults
        if active_value(problem, COMPOSE_KEYS[fault.field])
    ]

    return faults


def compose_notes(problem: dict) -> list[tuple[str, str]]:
    """
    3 つの欄の, 書いたとおりでよいかの確認を求める所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    notes: list[tuple[str, str]]
        問いの識別子と文 (直す所が残る間は空)
    """
    reading = read_composed(problem)
    notes = [(COMPOSE_KEYS[note.field], note.sentence)
             for note in reading.notes if not reading.faults]

    return notes


def name_hint(fault: Fault, given: bool) -> str:
    """
    名前が無いと伝える文の後に足す, 名前を使えるようにする方法を返す関数

    Parameters
    ----------
    fault: Fault
        直す所
    given: bool
        手元のデータを入れたか

    Returns
    ----------
    hint: str
        画面の文 (名前が無いこと以外の直す所なら空)
    """
    found = UNKNOWN_NAME.search(fault.message)
    if found is None:
        return ""

    # 近い名前か, 直した行の例があれば, 書き間違いなので行を足すように勧めない
    name, label = found.groups()
    row = ("「式で使うもの」に、この名前の行を足してください。決まった値なら"
           f"「{name}: 3, 5, 8」、式で計算する量なら「{name} = 2 * pi」のように"
           "書きます。" if label == "使える名前" and not fault.example else "")
    hint = row + ("" if given else DATA_HINT)

    return hint


def used_data(problem: dict, reading: Reading) -> list[str]:
    """
    式とモデルが使う, データの名前を返す関数

    画面は, 欄を書いている途中の問題にもデータが要るかを聞く. 直す所のある
    式で止めると, 答えを保存した問題を画面で開けなくなるので, 読めない式は
    飛ばす (直す所を伝えるのは compose_faults)

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所があってもよい)

    Returns
    ----------
    names: list[str]
        データの名前 (使わなければ空)
    """
    found = {port.get(key) for network in reading.networks.values()
             for part in ("inputs", "outputs")
             for port in network.get(part, {}).values()
             for key in ("source", "like")}
    for text in formula_texts(reading):
        try:
            tree = parse_formula(text, reading.models, mixed=True)
        except FormulaError:
            continue
        found |= set(formula_names(tree))
    names = [name for name in data_shapes(problem) if name in found]

    return names


def takes_all_rows(problem: dict, reading: Reading) -> bool:
    """
    データを分割せず, 全ての行をまとめて使う課題かを返す関数

    倉庫の場所を店の表から決めるような, モデルの無い課題では, 表の全ての行が
    1 つの答えを決める. 学習用の行だけで求めると, 残りの行を無視した答えが,
    正しい答えのように見えてしまう

    Parameters
    ----------
    problem: dict
        問題の設定
    reading: Reading
        読んだ行 (直す所があってもよい)

    Returns
    ----------
    whole: bool
        データを使い, 学習するモデルが無いか
    """
    whole = bool(used_data(problem, reading)) and not reading.networks

    return whole


def compose_texts(problem: dict) -> list[str]:
    """
    書いた式を, 問題の設定の要約の文にする関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    texts: list[str]
        要約の文 (小さくするもの, 守る条件, 結果の確認に使う値, 学習のコ
        ード.
        答えていないものは無し)
    """
    reading = read_composed(problem)
    parts: dict[str, list[str]] = {
        "小さくするもの": [], "守る条件": [],
        "結果の確認に使う値": []
    }
    for name, item in reading.terms.items():
        try:
            relation = relation_of(parse_formula(
                item["formula"], reading.models
            ))
        except FormulaError:
            continue
        # 書いた行をそのまま (式を直した形では, 自分の書いた式に見えない)
        parts["守る条件" if relation else "小さくするもの"].append(
            f"「{reading.lines['terms', name][1]}」"
        )
    parts["結果の確認に使う値"] = [
        f"「{reading.lines['measures', name][1]}」"
        for name in reading.measures
    ]
    texts = [f"{title}: {''.join(rows)}" for title, rows in parts.items()
             if rows]
    texts.append("学習のコード: 書いた式から書き出す")

    return texts
