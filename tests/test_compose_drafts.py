"""
役割「式で組み立てる」の欄を書いている途中の問題を, 画面が開けることを確認する
テスト

答えは 1 つずつ保存され, 画面はそのたびに全ての値を作り直す. 書きかけの欄で
例外が出ると, 保存した問題を二度と開けなくなり, 直すこともできない
"""

import inspect
from pathlib import Path
from typing import Callable, Iterable, Optional

import pandas as pd
import pytest

import ml_quest
from composed import FORMULAS, composed
from ml_quest import (
    add_part, answer, check, get_value, load_problem, merge_part,
    part_problem, save_problem, stage_needs
)
from ml_quest.compose_role import compose_faults
from ml_quest.questions import PART

# 式を書く問い
KEYS = [f"{PART}.compose.{name}"
        for name in ("names", "terms", "measures", "uses")]

# 1 文字ずつ変えて通す課題の答え (方程式, 手元のデータ, 互いの値を使う繰り返し)
TYPED = {
    **{name: FORMULAS[name] for name in ("heat", "stores")},
    "swing": (
        "a: 求める 9, -2..2\nθ: 9 回, 始め 0, 次 θ + ω / 9\n"
        "ω: 9 回, 始め 0, 次 ω - sin(θ) + a[step]",
        "着く: θ[-1] = 1\n力: 0.1 * sum(a^2)", "残り: abs(ω[-1])"
    )
}

# 式の欄を直に読む関数. 残りの関数は, これらと同じ読み方を通る
READERS = ("check", "stage_needs", "describe")

# 段に分けた問題の全体に, 画面が呼ぶ関数 (ほかは段ごとに呼ぶ)
WHOLE = ("check", "questions", "describe", "section_titles", "is_chained",
         "project_error", "answer_version", "handoff")

# 直す所が残る問題や, データの無い問題を, 文を付けて断る関数. 画面はその文を
# 出す
REFUSING = ("handoff", "recipe_from", "reread_data")

# 書きかけの「式で使うもの」
HALF_NAMES = (
    "u: モデル", "u: モデル x", "u: モデル x ->", "u: モデル -> 1",
    "u: モデル u -> 1", "u: モデル x -> 1, 重み", "u: モデル x -> 1, 複素",
    "u: モデル 場所, 時刻 ->", "x", "x:", "x: 0..", "x: ..1", "x, : 0..1",
    "x: 0..1\nx: 0..1", "p: 求める", "p: 求める ,", "p: 求める 0", "pos: 回",
    "pos: 10 回", "pos: 10 回, 始め", "pos: 10 回, 始め 0, 次", "A: [",
    "A: [[1, 2]", "f =", "f = (", "f = d(", "f = $", "f = g", "f = f",
    "a = b\nb = a"
)

# 書きかけの式 (小さくするものと守る条件, 結果の確認に使う値)
HALF_FORMULAS = (
    "はじめ: u(x, 0) = sin(pi x)", "a", "a:", "a: (", "a: 3 +", "a: [1",
    "a: p[", "a: d(", "a: sum(p", "a: sum(p))", "a: 1/2x", "a: 10 *",
    "a: 0 * p", "a: 1 2", "a: $", "a: = 3", "a: <=", "a: x = y = z",
    "a: 'b'", "a: \\", "a: if", "(p だけ)", "::", "# メモ", " ", "\n\n"
)


def screen_functions() -> dict[str, Callable]:
    """
    問題の設定だけを渡して呼べる, 公開している関数の全てを返す関数

    画面が使う関数を並べずに全てを通すのは, 後から足した関数も通すため

    Returns
    ----------
    functions: dict[str, Callable]
        関数の名前から, 関数
    """
    functions = {}
    for name in ml_quest.__all__:
        value = getattr(ml_quest, name)
        if not inspect.isfunction(value):
            continue
        first, *rest = [*inspect.signature(value).parameters.values(), None]
        if first is not None and first.name == "problem" and all(
            item is None or item.default is not item.empty for item in rest
        ):
            functions[name] = value

    return functions


SCREEN = screen_functions()


def failures(
    problem: dict, names: Iterable[str] = tuple(SCREEN)
) -> list[str]:
    """
    画面の値を作る関数を全て呼び, 出てはいけない例外を集める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    names: Iterable[str] = tuple(SCREEN)
        呼ぶ関数の名前

    Returns
    ----------
    failed: list[str]
        関数の名前と例外 (無ければ空)
    """
    failed = []
    for name in names:
        try:
            SCREEN[name](problem)
        except Exception as error:
            if type(error) is not ValueError or name not in REFUSING:
                failed.append(f"{name}: {error!r}")

    return failed


def prepared(name: str, root: Path) -> dict:
    """
    課題の答えを, 要る課題には手元のデータも入れて作る関数 (データを読む
    ML-EDA が無ければ飛ばす)

    Parameters
    ----------
    name: str
        課題の名前 (TYPED の鍵)
    root: Path
        データを書く場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if name != "stores":
        problem = composed("heat")
        for key, text in zip(KEYS, TYPED[name]):
            problem = answer(problem, key, text.strip())

        return problem
    pytest.importorskip("ml_eda")
    path = root / "stores.csv"
    rows = range(20)
    pd.DataFrame({
        "横": [row * 7 % 20 for row in rows],
        "縦": [row * 3 % 20 for row in rows], "量": [1 + row for row in rows]
    }).to_csv(path, index=False)
    problem = composed(name, path, root / "copies")

    return problem


def drafts(name: str, cut: bool) -> list[tuple[int, str]]:
    """
    正しい答えを 1 文字ずつ変えた, 書いている途中の答えを並べる関数

    Parameters
    ----------
    name: str
        課題の名前 (TYPED の鍵)
    cut: bool
        1 文字だけ抜くか. 抜かなければ, 後ろを 1 文字ずつ削る

    Returns
    ----------
    texts: list[tuple[int, str]]
        欄の番号と答え
    """
    texts = [
        (index, text[:place] + (text[place + 1:] if cut else ""))
        for index, text in enumerate(map(str.strip, TYPED[name]))
        for place in range(len(text))
    ]

    return texts


def assert_opens(problem: dict, index: int, text: Optional[str]) -> None:
    """
    1 つの欄の答えを替えた問題を, 画面が開けることを確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定
    index: int
        欄の番号
    text: Optional[str]
        新しい答え

    Returns
    ----------
    None
    """
    changed = answer(problem, KEYS[index], text)
    assert failures(changed) == [], (KEYS[index], text)


def test_screen_functions_are_found() -> None:
    """
    画面を開くときに呼ぶ関数が, 確かめる関数に入っている
    """
    assert {
        "check", "questions", "stage_needs", "describe", "handoff",
        "project_error", "project_finding", "section_titles", "form_support",
        "skeleton_type", "answer_version", "is_own", "is_chained",
        "required_features", "recipe_from"
    } <= set(SCREEN)


@pytest.mark.parametrize("cut", [False, True], ids=["typing", "missing"])
@pytest.mark.parametrize("name", TYPED)
def test_every_typed_letter_opens(
    name: str, cut: bool, tmp_path: Path
) -> None:
    """
    打っている途中の全ての文字と, 1 文字だけ抜けた答えで, 画面を開ける
    """
    # 直す所が無い答えは, 書き出しの確かめまで進むので, 打っている途中の分は
    # 全ての関数を通す (両方だと時間がかかる)
    problem = prepared(name, tmp_path)
    for index, text in drafts(name, cut):
        changed = answer(problem, KEYS[index], text)
        assert failures(changed, READERS) == [], (KEYS[index], text)
        if not cut and not compose_faults(changed):
            assert failures(changed) == [], (KEYS[index], text)


@pytest.mark.parametrize("name", TYPED)
def test_half_written_lines_open(name: str, tmp_path: Path) -> None:
    """
    書きかけの行だけの答えと, 正しい行の後に足した答えで, 画面を開ける
    """
    problem = prepared(name, tmp_path)
    for index, whole in enumerate(map(str.strip, TYPED[name])):
        for line in HALF_FORMULAS if index else HALF_NAMES:
            for text in (line, f"{whole}\n{line}"):
                assert_opens(problem, index, text)
        assert_opens(problem, index, None)


def test_half_written_part_opens() -> None:
    """
    段に分けた問題でも, 全体と, 取り出した段を画面で開ける
    """
    problem = add_part(composed("heat"), "次の段")
    for index in range(3):
        for line in HALF_FORMULAS if index else HALF_NAMES:
            changed = answer(problem, KEYS[index], line)
            assert failures(changed, WHOLE) == [], (KEYS[index], line)
            for part in range(2):
                single = part_problem(changed, part)
                assert failures(single, READERS) == [], (
                    KEYS[index], line, part
                )
                merge_part(changed, part, single)


def test_half_written_answer_is_kept_and_fixed(tmp_path: Path) -> None:
    """
    閉じる括弧を書き忘れた答えは, そのまま残って直す所を伝え, 直すと消える
    """
    whole = FORMULAS["heat"][1].strip()
    wrong = whole.replace("sin(pi * x)", "sin(pi * x")
    assert wrong != whole
    problem = answer(composed("heat"), KEYS[1], wrong)
    save_problem(problem, tmp_path / "problem.yaml")
    opened = load_problem(tmp_path / "problem.yaml")
    assert get_value(opened, KEYS[1]) == wrong
    assert failures(opened) == []
    found = check(opened)
    assert [(item["id"], item["level"]) for item in found] == [
        (KEYS[1], "error")
    ]
    assert "sin(pi * x" in found[0]["message"]
    assert check(answer(opened, KEYS[1], whole)) == []


def test_half_written_formula_keeps_data_stage(tmp_path: Path) -> None:
    """
    データを使う式を 1 つでも読めれば, ほかの式が書きかけでも, データの分析
    の段階は要るまま
    """
    problem = prepared("stores", tmp_path)
    terms = FORMULAS["stores"][1].strip()
    for text in (terms, f"{terms}\n間隔: 10 * (", "間隔: 10 * ("):
        assert stage_needs(answer(problem, KEYS[1], text))["data"]["needed"]
    nothing = problem
    for key in KEYS:
        nothing = answer(nothing, key, "a: (")
    assert not stage_needs(nothing)["data"]["needed"]
