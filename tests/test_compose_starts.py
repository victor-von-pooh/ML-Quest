"""
役割「式で組み立てる」の, 始めの値を何通りも試して一番良い答えを残す書き方と, 学
習の後に答えが割れたことを伝える文のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from composed import composed
from ml_quest import answer, check, make_project
from ml_quest.compose import compose_config, read_compose
from ml_quest.compose_role import compose_faults
from ml_quest.compose_skeleton import compose_readme
from ml_quest.questions import PART
from ml_quest.start_rows import start_rows
from ml_quest.verdict_files import read_verdict

# 小さくする式が 1 つの課題
BOWL = "高さ: sum(x^2)"

# 1 通りだけ試した答えに付ける文と, 数を増やすことを勧める文の終わり
SINGLE = ("始めの値は 1 通りだけ試しました。始め方で答えが変わる課題なら、「x: 求"
          "める …, 始め 16 通り」と書き足すと、16 通りの中から最も良い答えを残し"
          "ます。")
MORE = "求める値の行の「始め 16 通り」を「始め 64 通り」に増やして確かめてください。"


@pytest.mark.parametrize(("body", "count", "unknown"), [
    ("32, 始め 16 通り", 16, {"shape": [32]}),
    ("32, 複素数、始め １６通り", 16, {"shape": [32], "complex": True}),
    ("始め 4 組", 4, {"shape": []}),
    ("3 x 2, 初めの値を 64 通り試す, 0 以上", 64, {"shape": [3, 2], "low": 0}),
    ("8 通りの始め, -1..1", 8, {"shape": [], "low": -1, "high": 1}),
    # 乱数を使う始めの値なら, 何通りも試せる
    ("3, 始め 0.5 + 0.1 * normal(3), 始め 16 通り", 16,
     {"shape": [3], "start": "0.5 + 0.1 * normal(3)"}),
    # 1 通りは書かないのと同じ. 数だけなら, 始めの値そのもの
    ("32, 始め 1 通り", None, {"shape": [32]}),
    ("32, 始め 16", None, {"shape": [32], "start": 16})
])
def test_starts_are_read_from_the_row(
    body: str, count: Optional[int], unknown: dict
) -> None:
    """
    求める値の行に書いた数が config の starts になり, 形や範囲の読み方は変わら
    ない
    """
    terms = "高さ: sum(abs(x)^2)" if "複素数" in body else BOWL
    reading = read_compose(f"x: 求める {body}", terms)
    assert reading.faults == []
    config = compose_config(reading)
    assert config.get("starts") == count
    assert config["unknowns"] == {"x": unknown}


def test_starts_are_shared_by_rows() -> None:
    """
    どの行に書いても全ての求める値に効き, 行ごとに違う数は直す所になる
    """
    terms = "差: sum((x - y)^2)"
    for names in ("x: 求める 3, 始め 16 通り\ny: 求める 3",
                  "x: 求める 3\ny: 求める 3, 始め 16 通り",
                  "x, y: 求める 3, 始め 16 通り",
                  "x: 求める 3, 始め 16 通り\ny: 求める 3, 始め 16 通り"):
        reading = read_compose(names, terms)
        assert reading.faults == []
        assert compose_config(reading)["starts"] == 16
    fault, = read_compose(
        "x: 求める 3, 始め 16 通り\ny: 求める 3, 始め 8 通り", terms
    ).faults
    assert fault.line == 2 and fault.example == "y: 求める 3"
    assert "x の行の「始め 16 通り」と同じ数にするか" in fault.message


@pytest.mark.parametrize(("body", "words"), [
    ("32, 16 組", "「x: 求める 32, 始め 16 通り」のように書きます。"),
    ("32, 16 通り", "形の初めに「16 x 32」のように書きます。"),
    ("32, starts 16", "「x: 求める 32, 始め 16 通り」のように書きます。"),
    ("32, 始め 0 通り", "1 以上の数で 1 つだけ書いてください。"),
    ("32, 始め 4 通り, 始め 8 通り", "1 以上の数で 1 つだけ書いてください。"),
    ("32, 始め 5000 通り", "1,000 通りまでです。「x: 求める 32, 始め 1000 通り"
                           "」のように書きます。")
])
def test_unclear_counts_are_explained(body: str, words: str) -> None:
    """
    16 個の答えを求めるのか, 16 通りの始めを試すのかが分からない書き方と, 使え
    ない数には, 書き方を伝える
    """
    fault, = read_compose(f"x: 求める {body}", BOWL).faults
    assert words in fault.sentence


@pytest.mark.parametrize(("names", "terms", "words", "example"), [
    ("x: 求める 順列 8, 始め 16 通り", "和: sum(arange(8) * x)",
     "いつも多くの答えを試して", "x: 求める 順列 8"),
    ("x: 求める 8, 0/1, 始め 16 通り", BOWL,
     "いつも多くの答えを試して", "x: 求める 8, 0/1"),
    ("x: 求める 3, 0..9, 始め 16 通り", "損: sum((round(x) - 4)^2)",
     "書かなくても、範囲の中の多くの答えを試して", "x: 求める 3, 0..9"),
    ("t: 0..1\nu: モデル t -> 1\nx: 求める, 0..5, 始め 16 通り",
     "揺れ: d(u, t) = x * u\n始め: u(0) = 1",
     "モデルを学習する課題では使えません。", "x: 求める 0..5"),
    ("f: モデル 値 -> 1\nx: 求める 3, 始め 16 通り",
     "差: mean((f(値)[:, 0] + x[0] - 値)^2)",
     "モデルを学習する課題では使えません。", "x: 求める 3"),
    # 式ごとに動かすものを分け, 式の中でモデルを呼ぶ課題
    ("f: モデル 値 -> 1\nx: 求める 1, 始め 16 通り",
     "当てる (f だけ): mean((f(値)[:, 0] - 値^2)^2)\n"
     "写す (x だけ): mean((x[0] - stop(f(値)))^2)",
     "モデルを学習する課題では使えません。", "x: 求める 1"),
    ("x: 求める 3, 始め 16 通り\ny: 求める 3",
     "攻め (x だけ): sum(x * y)\n守り (y だけ): -sum(x * y)\n和: sum(x) = 1",
     "1 つの値で比べられない", "x: 求める 3"),
    ("x: 求める 3, 始め 16 通り\ny: 求める 3",
     "攻め (x だけ): sum(x * y)\n守り (y だけ): -sum(x * y)",
     "「最良の時点を選ぶ」を書き足してください。", "x: 求める 3"),
    ("x: 求める 3, 始め 1, 始め 16 通り", BOWL,
     "何通り試しても同じ答えになります。", "x: 求める 3, 始め 1")
])
def test_starts_are_refused_before_export(
    names: str, terms: str, words: str, example: str
) -> None:
    """
    ML-Found が starts を受け取らない課題では, 理由と, 消した行を伝える. 例を写
    すと直す所が残らない
    """
    data = {"値": []}
    fault, = read_compose(names, terms, None, data).faults
    assert fault.field == "names" and words in fault.message
    assert fault.example == example
    fixed = names.replace(fault.text, example)
    assert read_compose(fixed, terms, None, data).faults == []


@pytest.mark.parametrize(("names", "terms", "shape"), [
    ("x: 求める 3, 始め 16 通り", "差: mean((x[0] - 値)^2)", {"shape": [3]}),
    # 1 件ごとに求める値
    ("z: 求める 件ごと 2, 始め 16 通り", "差: mean((sum(z^2, dim=1) - 値)^2)",
     {"shape": [2], "each": True})
])
def test_starts_are_usable_with_data(
    names: str, terms: str, shape: dict
) -> None:
    """
    モデルの無い課題は, 入れたデータの全ての行を毎回使うので, 始めの値を何通り
    も試せる
    """
    reading = read_compose(names, terms, None, {"値": []})
    assert reading.faults == []
    config = compose_config(reading)
    assert config["starts"] == 16
    assert [*config["unknowns"].values()] == [shape]


def test_starts_are_usable_when_the_best_is_told() -> None:
    """
    動かすものを式ごとに分けても, 残す答えを決める値があれば使える. 座標だけを
    使う課題と, 始めの値を決めた求める値が混ざる課題でも使える
    """
    for names, terms, measures in (
        ("x: 求める 3, 始め 16 通り\ny: 求める 3",
         "攻め (x だけ): sum(x * y)\n守り (y だけ): -sum(x * y)",
         "隙 (小さいほど良い、最良の時点を選ぶ): max(x) - min(y)"),
        ("t: 0..1\nx: 求める 3, 始め 16 通り\nf = x[0] * t + x[1] * t^2",
         "傾き: mean((d(f, t) - 1)^2) + x[2]^2", None),
        ("x: 求める 3, 始め 16 通り\ny: 求める 3, 始め 1",
         "差: sum((x - y)^2)", None)
    ):
        reading = read_compose(names, terms, measures)
        assert reading.faults == []
        assert compose_config(reading)["starts"] == 16


def test_config_shows_where_to_change_starts(tmp_path: Path) -> None:
    """
    使える課題の config には, 書いていなくても starts が 1 で入り, 学習の画面や
    端末から数を変えられる. 使えない課題には入らない
    """
    for name, count in (("phase", 16), ("layout", 1), ("tour", None),
                        ("heat", None)):
        project = tmp_path / name
        make_project(composed(name), project)
        text = (project / "configs/default/train.yaml").read_text("utf-8")
        assert yaml.safe_load(text)["compose"].get("starts") == count


@pytest.mark.parametrize(("names", "terms", "told", "other"), [
    ("x: 求める 3, 始め 16 通り", BOWL, "多くの課題で 2〜5 倍になる", "試す数に比例"),
    # まとめて計算できない微分の式では, 1 組ずつ計算する
    ("t: 0..1\nx: 求める 3\nf = x[0] * t + x[1] * t^2",
     "傾き: mean((d(f, t) - 1)^2) + x[2]^2",
     "16 倍ほどになる (試す数に比例して延びる)", "2〜5 倍")
])
def test_project_tells_time_of_starts(
    names: str, terms: str, told: str, other: str, tmp_path: Path
) -> None:
    """
    試す数を増やすと学習の時間が何倍になるかを, その課題に当てはまる方だけ, 数を
    変える config と README に書く
    """
    problem = composed("layout")
    for part, text in (("names", names), ("terms", terms), ("measures", None),
                       ("uses", None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    make_project(problem, tmp_path / "project")
    text = (tmp_path / "project/configs/default/train.yaml").read_text("utf-8")
    line = next(line for line in text.splitlines()
                if line.startswith("# starts は, 始めの値を試す数"))
    for text in (line, compose_readme(problem)):
        assert told in text and other not in text


def test_value_found_with_a_trained_model_is_exported(tmp_path: Path) -> None:
    """
    学んだモデルを使って別の値を求める課題は, 式の中でモデルを呼んでいても書き
    出せる. 始めの値を何通りも試す案内は出さない
    """
    problem = composed("cart")
    for part, text in (
        ("names", "x: 0..1\nf: モデル x -> 1\na: 求める 1"),
        ("terms", "当てる (f だけ): mse(f(x), x^2)\n"
                  "写す (a だけ): mean((a * x - stop(f(x)))^2)\n"
                  "合計 (a だけ): a = stop(mean(f(x)))"),
        ("measures", "ずれ: sqrt(mean((a * x - f(x))^2))")
    ):
        problem = answer(problem, f"{PART}.compose.{part}", text)
    assert [item for item in check(problem) if item["level"] == "error"] == []
    make_project(problem, tmp_path / "project")
    readme = (tmp_path / "project" / "README.md").read_text(encoding="utf-8")
    assert "始めの値を試す数" not in readme

    # 学習の後の結論も, 同じ設定から読める
    config = yaml.safe_load((
        tmp_path / "project" / "configs" / "default" / "train.yaml"
    ).read_text(encoding="utf-8"))
    assert start_rows(config, {}) == []


def test_stepped_terms_do_not_offer_starts(tmp_path: Path) -> None:
    """
    値がとびとびに変わる式を小さくする課題は, 求める値が連続でも, 試しながら探
    す. config に starts は入らず, README でも勧めない
    """
    problem = composed("phase")
    for part, written in (("names", "x: 求める 3, 0..9"),
                          ("terms", "損: sum((round(x) - 4)^2)"),
                          ("measures", None)):
        problem = answer(problem, f"{PART}.compose.{part}", written)
    assert compose_faults(problem) == []
    make_project(problem, tmp_path / "project")
    path = tmp_path / "project" / "configs" / "default" / "train.yaml"
    compose = yaml.safe_load(path.read_text(encoding="utf-8"))["compose"]
    assert compose["search"] is True and "starts" not in compose
    readme = compose_readme(problem)
    assert "starts" not in readme and "始め 16 通り" not in readme


def test_readme_tells_when_to_try_more() -> None:
    """
    もう何通りも試している課題の README には, 表の読み方と, 次の数を書く
    """
    text = compose_readme(composed("phase"))
    assert "- `starts`: 始めの値の違う 16 通りが, それぞれ着いた答えの値" in text
    assert "今は 16 通りで, 結果の `starts` の表で" in text
    assert "「x」の行を「始め 64 通り」に直して書き出し直す" in text
    problem = composed("phase")
    for part, written in (("names", "x: 求める 32, 始め 1000 通り"),
                          ("terms", BOWL), ("measures", None)):
        problem = answer(problem, f"{PART}.compose.{part}", written)
    assert compose_faults(problem) == []
    assert "今は 1,000 通りで, これより増やせない" in compose_readme(problem)


def judged(
    folder: Path, groups: Optional[list[tuple]],
    terms: Optional[list[dict[str, Any]]] = None,
    measures: Optional[dict[str, float]] = None, weight: float = 1,
    **settings: Any
) -> str:
    """
    学習を終えた実験のファイルを書いて, 結果の文を読む関数

    Parameters
    ----------
    folder: Path
        実験を書く場所
    groups: Optional[list[tuple]]
        始めの値の組ごとの, 小さくする式の合計, 最も大きく破った量, 測る値 (省
        ける). 初めが残した組. 1 通りだけなら None
    terms: Optional[list[dict[str, Any]]] = None
        式ごとの値の表の行の, 書き換える列 (書かなければ小さくする式が 1 つ)
    measures: Optional[dict[str, float]] = None
        測る値の表の行
    weight: float = 1
        小さくする式の重み
    settings: Any
        config の compose の, 書き換える項目

    Returns
    ----------
    text: str
        結果の文
    """
    tables = {"terms": [{
        "name": "費用", "formula": "sum(x)", "kind": "小さくする",
        "value": 1.0, "value_baseline": 3.0, "worst": None,
        "worst_share": None, "scale": None, **item
    } for item in terms or [{}]]}
    if measures is not None:
        tables["measures"] = [measures]
    if groups is not None:
        tables["starts"] = [
            {"start": index, "chosen": index == 0, "total": total,
             "worst": worst, **(rest[0] if rest else {})}
            for index, (total, worst, *rest) in enumerate(groups)
        ]
    (folder / "evaluations").mkdir(parents=True, exist_ok=True)
    for old in (folder / "evaluations").glob("*.json"):
        old.unlink()
    for name, rows in tables.items():
        (folder / "evaluations" / f"{name}.json").write_text(json.dumps({
            "name": name, "split": "valid" if name == "starts" else "test",
            "kind": "table", "columns": list(rows[0]), "rows": rows,
            "better": dict.fromkeys(measures or {}, "lower"),
            "baseline": "無作為に 2,000 回試した中で最も良い解"
        }, ensure_ascii=False), encoding="utf-8")
    compose = {"unknowns": {"x": {"shape": [3]}},
               "terms": {"費用": {"formula": "sum(x)", "weight": weight}},
               **settings}
    (folder / "config.yaml").write_text(
        yaml.safe_dump({"compose": compose}, allow_unicode=True),
        encoding="utf-8"
    )
    text = read_verdict(folder).text

    return text


def test_single_start_is_told_how_to_try_more(tmp_path: Path) -> None:
    """
    1 通りだけの答えには試し方を伝える. 既知の最良に届いたときと, 使えない課題
    では伝えない
    """
    assert SINGLE in judged(tmp_path, None)
    reached = {"費用": 1.0, "費用_baseline": 3.0, "費用_known": 1.0}
    assert "始め" not in judged(tmp_path, None, measures=reached)
    missed = {**reached, "費用": 2.0}
    assert SINGLE in judged(tmp_path, None, measures=missed)
    for settings in (
        {"unknowns": {"x": {"order": 4}}}, {"search": True},
        {"unknowns": {"x": {"shape": [3], "start": 0}}},
        {"models": {"u": {"inputs": ["t"]}}}, {"unknowns": None}
    ):
        assert "始め" not in judged(tmp_path, None, **settings)


def test_split_answers_are_told(tmp_path: Path) -> None:
    """
    同じ良さの答えがほとんど無ければ数を増やすことを勧め, 多ければ数だけを伝え
    る. 同じとみなす差は, 比べる相手からの良くなり方で決める
    """
    alone = judged(tmp_path, [(1.0, 0.0), *[(1.5, 0.0)] * 15])
    assert ("始めの値を 16 通り試した中で、最も良い答えです。同じ良さの答えに着い"
            "たものは、ほかにありません。") in alone and MORE in alone
    many = judged(tmp_path, [(1.0, 0.0), *[(1.001, 0.0)] * 5,
                             *[(1.5, 0.0)] * 10])
    assert "ほかに 5 通りが、ほぼ同じ良さの答えに着きました。" in many
    assert MORE not in many

    # 何度も着いた答えなら, 試した数の中で少なくても勧めない. 割れなければ勧め
    # ない
    again = judged(tmp_path, [*[(1.0, 0.0)] * 4, *[(1.5, 0.0)] * 60])
    assert "ほかに 3 通りが" in again and "増やして" not in again
    twice = judged(tmp_path, [(1.0, 0.0), (1.0, 0.0), (1.5, 0.0)])
    assert "ほかに 1 通りが" in twice and "「始め 12 通り」に増やして" in twice
    assert "増やして" not in judged(tmp_path, [(1.0, 0.0), (1.0, 0.0)])

    # 比べる相手より悪ければ, 同じ答えに何度着いていても勧める
    worse = judged(tmp_path, [*[(4.0, 0.0)] * 4, *[(5.0, 0.0)] * 12],
                   [{"value": 4.0}])
    assert "ほかに 3 通りが" in worse and MORE in worse

    # どの組も 0 に近い値なら, 値どうしの比が大きくても同じ答え
    zeros = judged(tmp_path, [(1e-14, 0.0), *[(3e-12, 0.0)] * 15],
                   [{"value": 1e-14, "value_baseline": 0.5}])
    assert "ほかに 15 通りが" in zeros

    # 既知の最良に届いたときと, 上限まで試したときは, 増やすことを勧めない
    reached = {"費用": 1.0, "費用_baseline": 3.0, "費用_known": 1.0}
    groups = [(1.0, 0.0), *[(1.5, 0.0)] * 15]
    assert MORE not in judged(tmp_path, groups, measures=reached)
    groups = [(1.0, 0.0), *[(1.5, 0.0)] * 999]
    assert "増やして" not in judged(tmp_path, groups)


def test_other_way_is_told_when_answers_stay_split(tmp_path: Path) -> None:
    """
    数を増やしても割れたままなら, 試しながら探す書き方も伝える. 1 度も増やして
    いないときと, その書き方が使えない課題では伝えない
    """
    words = "「始め 64 通り」の代わりに「試しながら探す」と書くと"
    split = [(1.0, 0.0), *[(1.5, 0.0)] * 63]
    ranged = {"x": {"shape": [3], "low": 0, "high": 1}}
    told = judged(tmp_path, split, unknowns=ranged)
    assert words in told and "「始め 256 通り」に増やして" in told
    assert "試しながら" not in judged(tmp_path, split[:16], unknowns=ranged)
    assert "試しながら" not in judged(tmp_path, [(1.0, 0.0)] * 64,
                                      unknowns=ranged)
    for settings in ({}, {"unknowns": {**ranged, "y": {"start": 0}}},
                     {"unknowns": ranged, "best": "費用"}):
        assert "試しながら" not in judged(tmp_path, split, **settings)


def test_starts_without_a_value_are_told(tmp_path: Path) -> None:
    """
    式の値を計算できなかった始めの値の数を伝え, 残りの数の中で答えが割れたかを見
    る. もっと試すことを勧めるときは, 範囲の絞り方も伝える
    """
    lost = [(None, None)] * 9
    split = judged(tmp_path, [(1.0, 0.0), *lost, *[(1.5, 0.0)] * 6])
    assert ("始めの値を 16 通り試しました。9 通りは式の値を計算できなかったので、"
            "残りの 7 通りの中で最も良い答えです。同じ良さの答えに着いたものは、"
            "ほかにありません。") in split
    assert MORE in split and "絞ると、除かれる数が減ります。" in split

    # 残りが全て同じ答えに着けば, 増やすことを勧めない
    agreed = judged(tmp_path, [(1.0, 0.0), (1.0, 0.0), *lost])
    assert "残りの 2 通りの中で" in agreed and "ほかに 1 通りが" in agreed
    assert "増やして" not in agreed and "絞ると" not in agreed

    # 1 通りしか残らなければ, 割れるかが分からない
    assert "増やして" in judged(tmp_path, [(1.0, 0.0), *lost])
    assert "計算できなかった" not in judged(tmp_path, [(1.0, 0.0), (1.5, 0.0)])


def test_answers_that_break_conditions_are_not_counted(
    tmp_path: Path
) -> None:
    """
    条件を破って値だけが同じ組は数えない. 残した答えも条件を破っていれば, どれ
    も守れなかったことを伝える
    """
    held = {"name": "和", "formula": "sum(x) = 100", "kind": "満たす",
            "value": 1e-10, "value_baseline": 0.0, "worst": 1e-5,
            "worst_share": 1e-7}
    text = judged(tmp_path, [(1.0, 1e-5), (1.0, 0.05), (1.0, 3.0),
                             (1.0, 9.0)], [{}, held])
    assert "ほかに 1 通りが" in text
    broken = {**held, "value": 25.0, "worst": 5.0, "worst_share": 0.05}
    text = judged(tmp_path, [(1.0, 5.0), (1.0, 6.0)], [{}, broken])
    assert ("始めの値を 2 通り試しましたが、条件を守れた答えはありません。"
            in text)


def test_value_that_chose_the_answer_is_compared(tmp_path: Path) -> None:
    """
    残す答えを決める値を選んだ課題では, 合計でなくその値で比べる. 重みのある式
    は, 重みを掛けた合計で比べる
    """
    groups = [(5.0, 0.0, {"隙": 0.1}), (1.0, 0.0, {"隙": 0.1}),
              (0.0, 0.0, {"隙": 0.9})]
    text = judged(tmp_path, groups, measures={"隙": 0.1, "隙_baseline": 2.0},
                  best="隙")
    assert "ほかに 1 通りが" in text

    # 重み 100 の式の, 比べる相手からの良くなり方は 200. 0.1 の差は同じ良さ
    groups = [(100.0, 0.0), (100.1, 0.0), (101.0, 0.0)]
    assert "ほかに 1 通りが" in judged(tmp_path, groups, weight=100)


def test_unreadable_tables_keep_the_conclusion(tmp_path: Path) -> None:
    """
    表か設定の形が違っても, 今までの結論が出る
    """
    assert "2 通り試した" in judged(tmp_path, [(1.0, 0.0), (1.5, 0.0)])
    path = tmp_path / "evaluations" / "starts.json"
    table = json.loads(path.read_text("utf-8"))
    for rows in ([], [{"chosen": True}], [{**table["rows"][0], "chosen": 1}]):
        path.write_text(json.dumps({**table, "rows": rows}), "utf-8")
        assert "「費用」はランダム探索より良い値です。" in (
            read_verdict(tmp_path).text
        )
    (tmp_path / "config.yaml").write_text("compose: [1]", "utf-8")
    assert "始め" not in read_verdict(tmp_path).text
    for config in (None, {}, {"compose": {"unknowns": {"x": 1}}}):
        assert start_rows(config, {}) == []
