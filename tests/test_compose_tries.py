"""
役割「式で組み立てる」の, 谷の多い式の答えを勾配を使わずに「試しながら探す」書き
方の, 読み取りと, 使えない組み合わせの文と, 書き出す設定と, 結果の文のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional, Union

import pytest
import yaml

from composed import composed
from ml_quest import answer, make_project
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_search import more_tries, tries_example
from ml_quest.questions import PART
from ml_quest.verdict_files import read_verdict

# 谷の多い式と, 範囲の中に谷が 1 つだけの式
VALLEYS = "高さ: sum(x^2 - 10 * cos(2 * pi * x))"
BOWL = "高さ: sum(x^2)"


@pytest.mark.parametrize(("body", "search"), [
    ("10, -5..5, 試しながら探す", {"budget": 100000}),
    ("10, -5..5, 勾配を使わずに探す", {"budget": 100000}),
    ("10, -5..5, 勾配なし", {"budget": 100000}),
    ("10, -5..5, 試しながら探す 100 万回", {"budget": 1000000}),
    ("10, -5..5, 試しながら探す ５万回", {"budget": 50000}),
    ("10, -5..5, 20000 回試す", {"budget": 20000}),
    ("10, -5..5, 1.5 万回 試しながら探す", {"budget": 15000}),
    # 数が多ければ, ML-Found が数から決める回数の方が多い
    ("100, -5..5, 試しながら探す", True),
    ("100, -5..5, 試しながら探す 2 万回", {"budget": 20000}),
    # 整数や選択では, いつも試しながら探す. 回数だけを書ける
    ("10, 整数, -5..5, 試しながら探す", True),
    ("10, 整数, -5..5, 試しながら探す 3 万回", {"budget": 30000}),
    ("10, -5..5", None)
])
def test_tries_are_read_from_the_row(
    body: str, search: Union[bool, dict, None]
) -> None:
    """
    求める値の行に書いた探し方と回数が config の search になり, 形や範囲の読み方
    は変わらない
    """
    reading = read_compose(f"x: 求める {body}", VALLEYS)
    assert [fault.sentence for fault in reading.faults] == []
    config = compose_config(reading)
    assert config.get("search") == search and "starts" not in config
    unknown = config["unknowns"]["x"]
    assert unknown["shape"] in ([10], [100])
    assert (unknown["low"], unknown["high"]) == (-5, 5)


@pytest.mark.parametrize(("steps", "search"), [
    (100, {"budget": 100000}), (1000, True)
])
def test_long_loops_keep_the_smaller_count(steps: int, search: Any) -> None:
    """
    1 回試すのに時間のかかる長い繰り返しのある式では, 試す回数を ML-Found に任せ
    る
    """
    reading = read_compose(
        "k: 求める, 0..1, 試しながら探す\n"
        f"v: {steps} 回, 始め 1, 次 v - 0.001 * k * v", "着く: (v[-1] - 0.5)^2"
    )
    assert reading.faults == []
    assert compose_config(reading)["search"] == search


def test_tries_are_shared_by_rows() -> None:
    """
    どの行に書いても, 全ての求める値をまとめて探す. 回数は 1 つだけ
    """
    terms = "高さ: sum(x^2) + y^2"
    reading = read_compose(
        "x: 求める 3, -5..5, 試しながら探す 2 万回\ny: 求める, 0..1", terms
    )
    assert reading.faults == []
    assert compose_config(reading)["search"] == {"budget": 20000}
    found = read_compose(
        "x: 求める 3, -5..5, 試しながら探す 2 万回\n"
        "y: 求める, 0..1, 試しながら探す 3 万回", terms
    ).faults
    assert len(found) == 1 and "試す回数は 1 つだけです" in found[0].sentence
    assert "y: 求める 0..1" in found[0].sentence


@pytest.mark.parametrize(("names", "terms", "words"), [
    ("x: 求める 10, -5..5, 16 回試す", BOWL, "「始め 16 通り」と書きます"),
    ("x: 求める 10, -5..5, 試しながら探す 9000 万回", BOWL,
     "10,000,000 回までで"),
    ("x: 求める 10, -5..5, 試しながら探す 5 万回, 試しながら", BOWL,
     "1 つだけ書いてください"),
    ("x: 求める 10, 試しながら探す", BOWL,
     "試しながら探す課題では、どの求める値にも範囲が必要です。"),
    ("x: 求める 10, -5..5, 始め 0, 試しながら探す", BOWL,
     "始めの値は使いません"),
    ("x: 求める 10, -5..5, 始め 16 通り, 試しながら探す", BOWL,
     "始めの値の数は使いません。消してください。"),
    ("x: 求める 10, -5..5, 試しながら探す\nf: モデル 1 -> 1",
     "高さ: sum(f(reshape(x, 10, 1))^2)",
     "モデルを使う課題では使えません。"),
    ("x: 求める 200000, -5..5, 試しながら探す", BOWL,
     "合わせて 100,000 個まで")
])
def test_unusable_tries_are_told(names: str, terms: str, words: str) -> None:
    """
    使えない回数と, 一緒に使えないものを, 書き出す前に 1 つだけ伝える
    """
    found = [fault.sentence for fault in read_compose(names, terms).faults]
    assert len(found) == 1 and words in found[0]


def test_many_values_are_noted() -> None:
    """
    求める値がとても多ければ, 書かない方が良いことがあると伝え, 書き出しは止めな
    い. 回数も書いてあれば伝えない
    """
    note, = read_compose("x: 求める 1000, -5..5, 試しながら探す", BOWL).notes
    assert "求める値が 1,000 個あります。" in note.sentence
    assert "「試しながら探す 30 万回」のように回数も書くと" in note.sentence
    for body in ("300, -5..5, 試しながら探す", "1000, -5..5",
                 "1000, -5..5, 試しながら探す 30 万回",
                 "1000, 0/1, 試しながら探す"):
        reading = read_compose(f"x: 求める {body}", BOWL)
        assert reading.faults == [] and reading.notes == []


def test_tries_are_refused_for_each_row() -> None:
    """
    データの 1 件ごとに求める値とは一緒に使えない. 出す例は, そのまま写せる
    """
    data = {"d": [3]}
    terms = "高さ: mean((z - d)^2)"
    fault, = read_compose("z: 求める 件ごと 3, -5..5, 試しながら探す", terms,
                          data=data).faults
    assert "「件ごと」と「試しながら探す」は一緒に使えません" in fault.sentence
    assert "z: 求める 件ごと 3, -5..5" in fault.sentence
    assert read_compose("z: 求める 件ごと 3, -5..5", terms,
                        data=data).faults == []


def valley_problem(body: str, terms: str = VALLEYS) -> dict:
    """
    求める値の行と式だけを書き換えた, 式で組み立てる課題を作る関数

    Parameters
    ----------
    body: str
        「x: 求める」の後
    terms: str = VALLEYS
        小さくするものの行

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = composed("layout")
    for key, text in {"names": f"x: 求める {body}", "terms": terms,
                      "measures": "", "uses": ""}.items():
        problem = answer(problem, f"{PART}.compose.{key}", text)

    return problem


@pytest.mark.parametrize(("body", "terms", "search", "opened"), [
    ("10, -5..5, 試しながら探す", VALLEYS, {"budget": 100000}, None),
    ("100, -5..5, 試しながら探す", VALLEYS, True, {"budget": 1000000}),
    # 書かなくても試しながら探す, とびとびの値の課題
    ("3, -5..5", "はみ出す数: sum(x > 1)", True, {"budget": 1000000})
])
def test_config_shows_where_to_change_tries(
    body: str, terms: str, search: Any, opened: Optional[dict], tmp_path: Path
) -> None:
    """
    書き出す設定には, 使わない学習率を書かず, 試す回数の変え方を書く. 書いてある
    とおりに直すと, 探し方の設定は 1 つだけになる
    """
    make_project(valley_problem(body, terms), tmp_path / "project")
    path = tmp_path / "project" / "configs" / "default" / "train.yaml"
    text = path.read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    assert config["compose"]["search"] == search
    assert not {"optimizer", "scheduler"} & set(config)
    assert "steps" not in config["compose"] and "試す回数" in text
    assert ("search: true を消して" in text) is (search is True)
    if opened is not None:
        changed = text.replace("  search: true\n", "").replace(
            "  # search:", "  search:"
        ).replace("  #   budget:", "    budget:")
        assert changed.count("  search:") == 1
        assert yaml.safe_load(changed)["compose"]["search"] == opened


def test_next_count_is_ten_times() -> None:
    """
    次に試す回数は 10 倍で, 上限を超えない. 書き方はそのまま行に写せる
    """
    assert (more_tries(100_000), more_tries(5_000_000)) == (
        1_000_000, 10_000_000
    )
    for count in (1_500, 100_000, more_tries(13_000)):
        reading = read_compose(
            f"x: 求める 10, -5..5, {tries_example(count)}", BOWL
        )
        assert reading.tries == {"x": count}


def concluded(
    folder: Path, tried: int = 100_000, broken: float = 0.0,
    method: str = "cma_es", terms: Optional[list[dict[str, Any]]] = None,
    known: Optional[float] = None
) -> str:
    """
    試しながら探した実験のファイルを書いて, 結果の文を読む関数

    Parameters
    ----------
    folder: Path
        実験を書く場所
    tried: int = 100_000
        試した回数
    broken: float = 0.0
        ML-Found が数えた, 条件を破った量 (守れたとみなすずれは 0)
    method: str = "cma_es"
        探し方
    terms: Optional[list[dict[str, Any]]] = None
        式ごとの値の表の行の, 書き換える列
    known: Optional[float] = None
        既知の最良の値

    Returns
    ----------
    text: str
        結果の文
    """
    tables: dict[str, list[dict]] = {"terms": [{
        "name": "費用", "formula": "sum(x)", "kind": "小さくする",
        "value": 1.0, "value_baseline": 3.0, "worst": None,
        "worst_share": None, "scale": None, **item
    } for item in terms or [{}]], "search": [
        {"method": method, "tried": tried, "cost": 1.0, "broken": broken}
    ]}
    if known is not None:
        tables["measures"] = [{"費用": 1.0, "費用_baseline": 3.0,
                               "費用_known": known}]
    (folder / "evaluations").mkdir(parents=True, exist_ok=True)
    for old in (folder / "evaluations").glob("*.json"):
        old.unlink()
    for name, rows in tables.items():
        (folder / "evaluations" / f"{name}.json").write_text(json.dumps({
            "name": name, "split": "train" if name == "search" else "test",
            "kind": "table", "columns": list(rows[0]), "rows": rows,
            "better": {"費用": "lower"} if name == "measures" else {},
            "baseline": "無作為に 2,000 回試した中で最も良い解"
        }, ensure_ascii=False), encoding="utf-8")
    (folder / "config.yaml").write_text(yaml.safe_dump({"compose": {
        "unknowns": {"x": {"shape": [3], "low": 0, "high": 1}},
        "terms": {"費用": {"formula": "sum(x)"}}, "search": True
    }}, allow_unicode=True), encoding="utf-8")
    text = read_verdict(folder).text

    return text


def test_result_tells_how_to_try_more(tmp_path: Path) -> None:
    """
    試した回数と増やし方を伝える. 既知の最良に届いたとき, 上限まで試したとき, 順
    番や選択を探したときは勧めない
    """
    text = concluded(tmp_path)
    assert "100,000 回試した中で、最も良い答えです。" in text
    assert "「試しながら探す 100 万回」と書いて回数を増やし" in text
    assert "始めの値" not in text
    most = concluded(tmp_path, tried=10_000_000)
    assert "10,000,000 回試した中で" in most and "増やし" not in most
    assert "回試した中で、最も" not in concluded(tmp_path, known=1.0)
    assert "100 万回" in concluded(tmp_path, known=0.5)
    assert "試しながら探す" not in concluded(tmp_path, method="anneal")


def test_equal_condition_is_kept_within_the_allowance(
    tmp_path: Path
) -> None:
    """
    「=」の条件は, 連続の値ではぴったり同じにならない. 探すときに認めたずれなら
    守れたと伝え, 超えたら守れていないと伝える
    """
    terms = [{}, {"name": "需要", "formula": "sum(x) = 850", "kind": "満たす",
                  "value": 0.085, "worst": 0.085, "worst_share": 0.0001,
                  "scale": 850.0}]
    kept = concluded(tmp_path, terms=terms)
    assert "条件「需要」はほぼ守れています" in kept
    lost = concluded(tmp_path, terms=terms, broken=0.085)
    assert "条件「需要」" in lost and "守れています" not in lost
