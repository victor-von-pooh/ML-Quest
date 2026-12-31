# 役割「式で組み立てる」の答えを, 読み方が 1 つに決まる書き方を直しながら読む入口.
# x[:, None] のような普通の書き方で止めずに, 式の欄には書いたままの行を残す
from dataclasses import replace
from typing import Any, Collection, Mapping, Optional

from ml_quest.compose import read_compose
from ml_quest.compose_check import Checker
from ml_quest.compose_crossings import settle_crossed
from ml_quest.compose_defs import written_rules
from ml_quest.compose_lines import Fault, Reading
from ml_quest.compose_listed import (
    listed_faults, summed_faults, summed_rows, unrolled_texts
)
from ml_quest.compose_made_counts import drawn_uses
from ml_quest.compose_opened import opened_texts
from ml_quest.compose_rows import row_shapes
from ml_quest.compose_shared import separate_texts
from ml_quest.compose_unclear import undecided_picks
from ml_quest.compose_written_sizes import rounded_rows

# 直して読み直す回数の上限 (式を読めるようになると, 次の段の確かめに進む)
MOST_READ = 8


def read_written(
    texts: Mapping[str, Optional[str]], **known: Any
) -> Reading:
    """
    4 つの欄の文を, 読み方が 1 つに決まる書き方を直しながら読む関数

    Parameters
    ----------
    texts: Mapping[str, Optional[str]]
        欄の名前 (names, terms, measures, uses) から, 答えの文
    **known: Any
        入れたデータについて分かっていること (read_compose の data, traits,
        levels)

    Returns
    ----------
    reading: Reading
        読んだ行 (式は直した後のもの, 行の文は書いたままのもの)
    """
    # def の中では, ほかの行と同じ名前を別の値に使えるので, 展開する前は読まない
    names = texts.get("names")
    inside = {number: "" for rule in written_rules(names)[0]
              for number in (rule.line, *rule.rest)}
    outside = {**texts, "names": put_lines(names, inside)}
    reading = first = read_compose(**outside, **known)

    # 値を受け取る形で書いた決まりは, 呼んだ所に展開してから読む
    opened = opened_texts(texts, first, known.get("data") or {})
    current = separate_texts(opened.texts)
    if opened.faults:
        first.faults = opened.faults
        return first
    if current != texts:
        reading = read_compose(**current, **known)

    # 並べた値を表す [x] * 3 は, ほかの書き方を直す前に, 並べて書いた一覧に直す
    unrolled = unrolled_texts(Checker(
        reading, known.get("data") or {}, known.get("traits") or {}
    ), current)
    if unrolled != current:
        current = unrolled
        reading = read_compose(**current, **known)

    # 行を直すと見分けられなくなる所があれば, 直さずに伝える
    checker = Checker(reading, known.get("data") or {},
                      known.get("traits") or {})
    undecided = [*undecided_picks(checker), *listed_faults(checker)]
    summed = summed_rows(checker)
    if undecided:
        reading.faults = undecided
    for _ in range(0 if undecided else MOST_READ):
        fixed = {(fault.field, fault.line): fault.sure
                 for fault in reading.faults if fault.sure and fault.line}
        fixed = fixed or rounded_rows(reading)
        if not fixed and not reading.faults:
            data = known.get("data") or {}
            given = (reading, first,
                     {**data, **row_shapes(reading.rows, data)},
                     known.get("traits") or {})
            fixed = settle_crossed(*given) or drawn_uses(*given)
        if not fixed:
            break
        current = {field: put_lines(text, {
            line: row for (place, line), row in fixed.items()
            if place == field
        }) for field, text in current.items()}
        reading = read_compose(**current, **known)
    if summed and not reading.faults:
        reading.faults = [*summed_faults(Checker(
            reading, known.get("data") or {}, known.get("traits") or {}
        ), summed)]
    if reading is not first:
        reading.faults = [
            replace(fault, field=opened.added[fault.line][0],
                    line=opened.added[fault.line][1])
            if fault.field == "names" and fault.line in opened.added else fault
            for fault in reading.faults
        ]
        restore_lines(reading, first, texts)

    return reading


def put_lines(
    text: Optional[str], rows: Mapping[int, str]
) -> Optional[str]:
    """
    答えの文の, 決めた行だけを替える関数

    Parameters
    ----------
    text: Optional[str]
        答えの文
    rows: Mapping[int, str]
        行の番号 (1 から) から, 替えた行

    Returns
    ----------
    changed: Optional[str]
        替えた文
    """
    changed = text if not rows else "\n".join(
        rows.get(number, line)
        for number, line in enumerate(str(text).splitlines(), 1)
    )

    return changed


def restore_lines(
    reading: Reading, first: Reading, texts: Mapping[str, Optional[str]]
) -> None:
    """
    画面に出す行を, 書いたままの行に戻す関数

    Parameters
    ----------
    reading: Reading
        直した式を読んだもの
    first: Reading
        書いたままの式を読んだもの (同じ直す所には, こちらの例を出す)
    texts: Mapping[str, Optional[str]]
        欄の名前から, 書いたままの文

    Returns
    ----------
    None
    """
    written = {
        (field, number): " ".join(line.split())
        for field, text in texts.items()
        for number, line in enumerate(str(text or "").splitlines(), 1)
    }
    known = {(fault.field, fault.line, fault.message): fault.example
             for fault in first.faults}
    changed = {
        (place, number) for (place, _), (number, shown)
        in reading.lines.items()
        if shown != written.get((place, number), shown)
    }
    reading.lines = {
        (place, name): (number, written.get((place, number), shown))
        for (place, name), (number, shown) in reading.lines.items()
    }
    for part in ("faults", "notes", "unfit"):
        setattr(reading, part, [
            restored(fault, written, known, changed)
            for fault in getattr(reading, part)
        ])


def restored(
    fault: Fault, written: Mapping[tuple[str, int], str],
    known: Mapping[tuple[str, int, str], str],
    changed: Collection[tuple[str, int]]
) -> Fault:
    """
    直す所の 1 つの行を, 書いたままの行に戻す関数

    Parameters
    ----------
    fault: Fault
        直す所か, 確認を求める所
    written: Mapping[tuple[str, int], str]
        欄の名前と行の番号から, 書いたままの行
    known: Mapping[tuple[str, int, str], str]
        初めに読んだときの, 欄の名前と行の番号と文から, 直した行の例
    changed: Collection[tuple[str, int]]
        直した行の, 欄の名前と行の番号

    Returns
    ----------
    told: Fault
        行を戻したもの (文は直した式について書いているので, どう読んだかを前に
        付ける)
    """
    spot = fault.field, fault.line
    key = *spot, fault.message
    told = replace(
        fault, text=written.get(spot, fault.text),
        message=fault.message if key in known or spot not in changed else
        f"「{fault.text}」と読みました。{fault.message}",
        example=known.get(key, fault.example)
    )

    return told
