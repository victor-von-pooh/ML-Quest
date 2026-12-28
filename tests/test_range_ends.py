"""
求めた値が書いた範囲の端で止まったことを, 結果の文で伝えるテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from ml_quest.range_ends import movable_ranges, range_rows
from ml_quest.verdict import Verdict
from ml_quest.verdict_files import MAX_SOLUTION_BYTES, read_verdict

# 比べる相手の名前 (ML-Found が書く文)
TRIED = "無作為に 2,000 回試した中で最も良い解"

# 範囲を広げられることの文
WIDER = ("範囲の外にもっと良い値があるかもしれないときは、範囲を広げて学習し直"
         "してください。")


def counted(item: dict[str, Any], value: Any) -> Optional[tuple]:
    """
    1 つの求める値の, 端にある個数を返す関数

    Parameters
    ----------
    item: dict[str, Any]
        求める値の設定
    value: Any
        求めた値

    Returns
    ----------
    counts: Optional[tuple]
        値の数, 下の端の個数, 上の端の個数 (端に無ければ None)
    """
    ranges = movable_ranges({"compose": {"unknowns": {"x": item}}})
    rows = range_rows(ranges, {"x": value})
    if not rows:
        return None

    return rows[0]["count"], rows[0]["at_low"], rows[0]["at_high"]


def judged(
    folder: Path, unknowns: Any, solution: Any,
    measures: Optional[dict[str, tuple]] = None,
    terms: Optional[list[dict[str, Any]]] = None, searched: bool = False
) -> Verdict:
    """
    学習を終えた実験のファイルを書いて, 結果の判定を読む関数

    Parameters
    ----------
    folder: Path
        実験を書く場所
    unknowns: Any
        求める値の設定
    solution: Any
        求めた値
    measures: Optional[dict[str, tuple]] = None
        測る値の名前から, 値, 比べる相手の値, 既知の最良の値 (省ける). どれも
        小さいほど良い (書かなければ, 比べる相手より良い費用)
    terms: Optional[list[dict[str, Any]]] = None
        式ごとの値の表の行の, 書き換える列 (書かなければ小さくする式が 1 つ)
    searched: bool = False
        勾配を使わずに探した課題か

    Returns
    ----------
    verdict: Verdict
        判定
    """
    row, better = {}, {}
    for name, (value, base, *known) in (
        measures or {"費用": (1.0, 3.0)}
    ).items():
        row.update({name: value, f"{name}_baseline": base})
        row.update({f"{name}_known": item for item in known})
        better[name] = "lower"
    tables = {
        "terms": ([{
            "name": "費用", "formula": "sum(x)", "kind": "小さくする",
            "value": 1.0, "value_baseline": 3.0, "worst": None, **item
        } for item in terms or [{}]], {}),
        "measures": ([row], better)
    }
    if searched:
        tables["search"] = ([{"method": "anneal", "tried": 2000}], {})
    (folder / "evaluations").mkdir(parents=True, exist_ok=True)
    for name, (rows, sides) in tables.items():
        (folder / "evaluations" / f"{name}.json").write_text(json.dumps({
            "name": name, "split": "test", "kind": "table",
            "columns": list(rows[0]), "rows": rows, "better": sides,
            "baseline": TRIED
        }, ensure_ascii=False), encoding="utf-8")
    for name, content in (
        ("config.yaml", yaml.safe_dump({"compose": {"unknowns": unknowns}},
                                       allow_unicode=True)),
        ("solution.json", json.dumps(solution, ensure_ascii=False))
    ):
        (folder / name).write_text(content, encoding="utf-8")

    return read_verdict(folder)


@pytest.mark.parametrize("item, value, counts", [
    # 端に戻された値だけを数え, 端の近くの値は数えない
    ({"low": -1, "high": 1}, [1.0, 0.99999, 0.999, -1.0, 0.0], (5, 1, 2)),
    ({"low": 2, "high": 10}, [[10.0, 3.0], [10.0, 2.0]], (4, 1, 2)),
    ({"shape": [], "low": -5, "high": 5}, 5.0, (1, 0, 1)),
    # 量や長さの下限の 0 と, 上限の 0
    ({"low": 0, "high": 10}, [0.0, 0.0, 10.0], (3, 0, 1)),
    ({"low": -3, "high": 0}, [0.0, -3.0], (2, 1, 0)),
    # 割合や確率と, 片側だけの範囲と, 範囲の無い値
    ({"low": 0, "high": 1}, [0.0, 1.0], None),
    ({"low": 1}, [1.0], None),
    ({"high": 1}, [1.0], None),
    ({}, [1.0], None),
    ({"order": 4}, [0, 1, 2, 3], None),
    ({"binary": True}, [0, 1], None),
    # 整数は隣の値と混ぜない
    ({"integer": True, "low": 1, "high": 100000}, [99999, 100000, 2],
     (3, 0, 1)),
    # 対数の範囲では, 下の端の近くも見分ける
    ({"log": True, "low": 1e-6, "high": 1}, [2e-6, 1e-6, 1.0], (3, 1, 1)),
    # 複素数は実部か虚部のどちらかが端にあれば 1 個
    ({"complex": True, "low": -1, "high": 1},
     {"real": [1.0, 0.0, 0.5], "imag": [1.0, -1.0, 0.5]}, (3, 1, 1)),
    # 行と列に名前を付けた値
    ({"shape": [2, 1], "low": -2, "high": 4, "rows": ["東", "西"],
      "columns": ["量"]}, [[4.0], [1.0]], (2, 0, 1)),
    # 読めない形の範囲や値
    ({"low": [1, 2], "high": [3, 4]}, [3.0, 4.0], None),
    ({"low": "${a}", "high": 3}, [3.0], None),
    ({"low": 3, "high": 1}, [3.0], None),
    ({"low": -1, "high": 1}, ["1.0"], None),
    ({"low": -1, "high": 1}, None, None),
    ({"low": -1, "high": 1}, {"real": [1.0]}, None),
    ({"low": -1, "high": 1}, [float("nan"), 0.0], None),
])
def test_values_at_ends_are_counted(
    item: dict[str, Any], value: Any, counts: Optional[tuple]
) -> None:
    """
    広げられる端にある値だけを数えることを確かめる関数

    Parameters
    ----------
    item: dict[str, Any]
        求める値の設定
    value: Any
        求めた値
    counts: Optional[tuple]
        値の数, 下の端の個数, 上の端の個数 (数えるものが無ければ None)

    Returns
    ----------
    None
    """
    assert counted(item, value) == counts


@pytest.mark.parametrize("value, text", [
    ([1.0, 0.0, 1.0], "求めた「x」の 3 個のうち 2 個が、書いた範囲の上の端 "
                      "(1) にあります。"),
    ([1.0, -1.0, 1.0], "求めた「x」の 3 個のうち、1 個が書いた範囲の下の端 "
                       "(-1)、2 個が上の端 (1) にあります。"),
    ([-1.0, -1.0], "求めた「x」の 2 個は全て、書いた範囲の下の端 (-1) にありま"
                   "す。"),
    (1.0, "求めた「x」は、書いた範囲の上の端 (1) にあります。"),
])
def test_ends_are_told_without_a_caution(
    value: Any, text: str, tmp_path: Path
) -> None:
    """
    端にある個数と範囲を広げられることだけを伝え, 見出しと色を変えないことを
    確かめる関数

    Parameters
    ----------
    value: Any
        求めた値
    text: str
        伝える文
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    unknowns = {"x": {"low": -1, "high": 1}}
    inside = judged(tmp_path, unknowns, {"x": [0.5, 0.0]})
    verdict = judged(tmp_path, unknowns, {"x": value})
    assert "範囲" not in inside.text
    assert (verdict.level, verdict.title) == (inside.level, inside.title)
    assert verdict.text.replace(text + WIDER, "") == inside.text
    assert text + WIDER in verdict.text


def test_many_names_are_shortened(tmp_path: Path) -> None:
    """
    端で止まった名前が多いと, 残りは数だけを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = ["あ", "い", "う", "え", "お"]
    verdict = judged(
        tmp_path, {name: {"low": 1, "high": 5000} for name in names},
        {name: 5000.0 for name in names}, searched=True
    )
    assert verdict.text.count("書いた範囲の上の端 (5,000) にあります。") == 3
    assert "ほかに 2 つの求める値も、範囲の端にあります。" in verdict.text
    assert "範囲を広げて探し直してください。" in verdict.text


@pytest.mark.parametrize("measures, terms, told", [
    # 全ての既知の値に届いていれば, 範囲を広げても良くならない
    ({"費用": (1.0, 3.0, 1.0)}, None, False),
    ({"費用": (1.0, 3.0, 1.0), "余り": (0.2, 0.3)}, None, False),
    # 届いていない値があるか, 範囲が狭くて途中で止まり, 超えたように見える
    ({"費用": (1.0, 3.0, 1.0), "余り": (0.2, 0.3, 0.1)}, None, True),
    ({"深さ": (0.1, 0.09, 0.125)}, None, True),
    # 値は届いていても, 範囲が狭くて条件を守れないことがある
    ({"費用": (1.0, 3.0, 1.0)},
     [{"name": "需要", "formula": "sum(x) == 9", "kind": "満たす",
       "value": 1.0, "worst": 1.0}], True),
    # 数にならなかった値があれば, 式を確認する方が先
    ({"費用": (None, 3.0)}, None, False),
])
def test_ends_are_told_only_when_they_matter(
    measures: dict[str, tuple], terms: Optional[list[dict[str, Any]]],
    told: bool, tmp_path: Path
) -> None:
    """
    範囲を広げると良くなるかもしれないときだけ伝えることを確かめる関数

    Parameters
    ----------
    measures: dict[str, tuple]
        測る値
    terms: Optional[list[dict[str, Any]]]
        式ごとの値の表の行の, 書き換える列
    told: bool
        伝えるか
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    verdict = judged(tmp_path, {"x": {"low": -1, "high": 1}}, {"x": [1.0]},
                     measures, terms)
    assert (WIDER in verdict.text) == told


@pytest.mark.parametrize("name, content", [
    ("config.yaml", None),
    ("config.yaml", "compose: ["),
    ("config.yaml", "[]"),
    ("config.yaml", "compose: 3"),
    ("config.yaml", "compose: {unknowns: [x]}"),
    ("config.yaml", "compose: {unknowns: {x: [-1, 1]}}"),
    ("config.yaml", "\x00"),
    ("solution.json", None),
    ("solution.json", "{\"x\": [1.0"),
    ("solution.json", "[1.0]"),
    ("solution.json", "[" * 100000),
    ("solution.json", "{\"x\": [1.0]}" + " " * MAX_SOLUTION_BYTES),
])
def test_unreadable_files_keep_the_conclusion(
    name: str, content: Optional[str], tmp_path: Path
) -> None:
    """
    設定か求めた値が無いか壊れていても, 今までの結論が出ることを確かめる関数

    Parameters
    ----------
    name: str
        壊すファイル
    content: Optional[str]
        書く中身 (None なら消す)
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 始めの値を決めて, 始めの値を何通りも試すことを勧めない課題にする
    unknowns = {"x": {"low": -1, "high": 1, "start": 0}}
    inside = judged(tmp_path, unknowns, {"x": [0.5]})
    assert WIDER in judged(tmp_path, unknowns, {"x": [1.0]}).text
    if content is None:
        (tmp_path / name).unlink()
    else:
        (tmp_path / name).write_text(content, encoding="utf-8")
    assert read_verdict(tmp_path) == inside
