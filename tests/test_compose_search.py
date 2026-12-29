"""
役割「式で組み立てる」で, 順番, 選択, するかしないか, 整数を求める課題の, 読み
取りと, 書き出す前の確認と, 書き出す設定のテスト
"""

from pathlib import Path
from typing import Optional

import pytest
import yaml

from composed import composed, shop_problem
from ml_quest import inspect_data, make_project
from ml_quest.compose import compose_config, read_compose

# 試しながら探す課題 (tests/composed.py の課題の名前)
SEARCHED = ("tour", "crew", "pack", "count")


def sentences(names: str, terms: str, measures: str = "") -> list[str]:
    """
    直す所の文を並べる関数

    Parameters
    ----------
    names: str
        「式で使うもの」の答え
    terms: str
        「小さくするものと, 守る条件」の答え
    measures: str = ""
        「結果の確認に使う値」の答え

    Returns
    ----------
    texts: list[str]
        画面の文 (直す所が無ければ空)
    """
    texts = [fault.sentence for fault in
             read_compose(names, terms, measures).faults]

    return texts


@pytest.mark.parametrize(("line", "expected"), [
    ("z: 求める 順列 8", {"order": 8}),
    ("z: 求める 5, 順列 8", {"shape": [5], "order": 8}),
    ("z: 求める 8 か所の順番", {"order": 8}),
    ("z: 求める 順番 8", {"order": 8}),
    ("z: 求める 6, 3 択", {"shape": [6], "choice": 3}),
    ("z: 求める 6, 3 つから 1 つ", {"shape": [6], "choice": 3}),
    ("z: 求める 4 x 6, 選択 3", {"shape": [4, 6], "choice": 3}),
    ("z: 求める 20, 0/1", {"shape": [20], "binary": True}),
    ("z: 求める 20, 0 か 1", {"shape": [20], "binary": True}),
    ("z: 求める 20, するかしないか", {"shape": [20], "binary": True}),
    ("z: 求める 5, 整数, 0..10",
     {"shape": [5], "integer": True, "low": 0, "high": 10}),
])
def test_kinds_are_read(line: str, expected: dict) -> None:
    """
    順番, 選択, するかしないか, 整数の書き方を, ML-Found の書き方に直す
    """
    reading = read_compose(line, "a: sum(z)")
    assert [fault.sentence for fault in reading.faults] == []
    assert compose_config(reading)["unknowns"]["z"] == expected


@pytest.mark.parametrize(("names", "terms", "measures", "words"), [
    # モデルの学習は勾配を使うので, 一緒には求められない
    ("x: 0..1\nu: モデル x -> 1\nz: 求める 3, 2 択", "a: sum(u^2) + sum(z)", "",
     ["選択を求めながら、モデルを学習することはできません。", "softmax(w, dim=1)"]),
    ("x: 0..1\nu: モデル x -> 1\nz: 求める 順列 3",
     "a: sum(u^2) + sum(z * z)", "", ["順番を求めながら、モデルを学習"]),
    # 範囲の中を試すので, 一緒に求める値にも範囲が要る
    ("z: 求める 3, 0/1\nq: 求める 3", "a: sum(z * q)", "",
     ["するかしないかと一緒に求める値には、範囲が必要です。"]),
    ("z: 求める 3, 0/1\nq: 求める 3, 0..9, 始め 1", "a: sum(z * q)", "",
     ["始めの値は使いません。"]),
    ("z: 求める 3, 0/1, 始め 1", "a: sum(z)", "", ["始めの値は使いません。"]),
    ("z: 求める 3, 0/1, 0..5", "a: sum(z)", "", ["0/1 は 0 か 1 だけなので"]),
    ("n: 求める 3, 整数", "a: sum(n)", "", ["整数を求めるには、範囲が必要です"]),
    ("n: 求める 3, 整数, 0..2.5", "a: sum(n)", "",
     ["整数の範囲の下と上には、整数を書いてください。"]),
    ("n: 求める 3, 整数, 0..20000000", "a: sum(n)", "",
     ["から 16,777,216 までで書いて"]),
    ("z: 求める 400 x 400, 0/1", "a: sum(z)", "",
     ["求める値が 160,000 個あります。", "100,000 個までです。"]),
    # 途中の値も書き方の分かる形で伝える
    ("z: 求める 並び順", "a: sum(z)", "", ["「順: 求める 順列 8」のように"]),
    ("z: 求める 6, どれか", "a: sum(z)", "",
     ["「担当: 求める 6, 3 択」のように"]),
])
def test_unusable_together_is_told(
    names: str, terms: str, measures: str, words: list[str]
) -> None:
    """
    試しながら探す課題で使えない組み合わせは, 書き出す前に, 理由と代わりの書き
    方を伝える
    """
    texts = sentences(names, terms, measures)
    assert texts, names
    for part in words:
        assert part in "\n".join(texts)


# 良い品と悪い品の点数の間に, 合格の線を引く
SCORES = "良い = normal(300) + 1\n悪い = normal(300)\n"
# 引いた番号が当たりのときに, 1 点もらう
CHOSEN = """方針: モデル 場面 -> 3
場面: normal(64, 4)
手 = pick(softmax(方針(場面)))
点 = where(手 == argmax(場面[:, :3], dim=1), 1, 0)"""


@pytest.mark.parametrize(("names", "terms", "stepped"), [
    # 個数, 順位, 四捨五入で決まる値は, 少し動かしても変わらない
    (SCORES + "線: 求める -3..3", "損: mean(良い < 線) + mean(悪い >= 線)",
     {"損": "線"}),
    ("重み: 求める 2, 0..1\n特徴: [[1, 5], [4, 1], [2, 2]]\n値打ち: 3, 8, 2\n"
     "順 = argsort(-(特徴 @ 重み))", "損: -値打ち[順[0]]", {"損": "重み"}),
    ("x: 求める 3, 0..9", "損: sum((round(x) - 4)^2)", {"損": "x"}),
    # 式の一部が滑らかでも, 境目の値はとびとびにしか伝わらない
    ("点: 求める 0..40\n量: 求める 1..60\n在庫: 50 回, 始め 20, 次 max(在庫 - 3"
     ", 0) + where(在庫 < 点, 量, 0)", "費用: mean(在庫)", {"費用": "点"}),
    ("x: 求める 3, 0..1", "損: sum((x - 0.3)^2)\n個数: count(x > 0.5) <= 1",
     {"個数": "x"}),
    # 滑らかに変わる式は, これまでどおり勾配で学習する
    ("x: 求める 3, 0..1", "損: sum(max(x - 0.3, 0)) + max(x)", {}),
    ("x: 求める 3, 0..1", "損: sum(where(x > 0.5, x, 1 - x))", {}),
    ("x: 求める 3, 0..1\n重さ: 2, 3, 4", "損: -sum(x)\n上限: sum(x * 重さ) <= 5",
     {}),
])
def test_stepped_terms_are_searched(
    names: str, terms: str, stepped: dict[str, str]
) -> None:
    """
    少し動かしても値の変わらない式があれば, 連続の値だけの課題でも, 試しながら
    探す設定にする
    """
    reading = read_compose(names, terms)
    assert [fault.sentence for fault in reading.faults] == []
    assert reading.stepped == stepped
    assert compose_config(reading).get("search", False) is bool(stepped)


@pytest.mark.parametrize(("names", "terms", "words"), [
    (SCORES + "線: 求める", "損: mean(良い < 線) + mean(悪い >= 線)",
     ["「線」を少しだけ動かしても、「損」の値は変わりません。", "範囲を書いて"]),
    (SCORES + "線: 求める -3..3, 始め 0", "損: mean(良い < 線)",
     ["「線」を少しだけ動かしても", "「始め」を消して"]),
    (CHOSEN, "損: -mean(点)",
     ["「方針」を少しだけ動かしても、「損」の値は変わりません。",
      "log 確率を点数に掛けて"]),
])
def test_stepped_terms_tell_what_to_write(
    names: str, terms: str, words: list[str]
) -> None:
    """
    とびとびに変わる式で足りないものは, 理由と, 代わりの書き方を伝える
    """
    text = "\n".join(sentences(names, terms))
    for part in words:
        assert part in text


def test_advised_formula_is_accepted() -> None:
    """
    引いた番号の点数を大きくする課題は, 案内した log 確率の書き方なら止めない
    """
    advised = "損: -mean(点 * sum(log_softmax(方針(場面)) * one_hot(手, 3), dim=1))"
    assert sentences(CHOSEN, advised, "当たり: mean(点)") == []


@pytest.mark.parametrize(("body", "words"), [
    ("8 か所の順番", "「順: 求める 順列 8」のように「求める」を付けて"),
    ("6, 3 択", "「z: 求める 6, 3 択」のように「求める」を付けて"),
    ("0 か 1 を 20 個", "「z: 求める 20, 0/1」"),
    ("5 個の整数, 0..10", "「n: 求める 5, 整数, 0..10」のように「求める」を"),
])
def test_missing_word_is_told(body: str, words: str) -> None:
    """
    「求める」を付け忘れた行には, 付けた書き方を示す
    """
    assert words in sentences(f"p: 求める 3\nz: {body}", "a: sum(p^2)")[0]


@pytest.mark.parametrize(("formula", "words"), [
    # 番号は 0 からなので, 1 を足すと最後の番号が表の外に出る
    ("sum(c[順 + 1])", "番号 順 + 1 は 1 から 4 までですが、c にあるのは 0 か"
                       "ら 3 までです。"),
    ("sum(d[順])", "番号 順 は 0 から 3 までですが、d にあるのは 0 から 2 まで"
                   "です。"),
    ("sum(c[2 * 担当])", "番号 2 * 担当 は 0 から 4 まで"),
    ("sum(表[arange(6), 担当])", "0 から 2 までですが、表 にあるのは 0 から 1 "),
    ("sum(sum_at(e, 担当, 2)^2)", "3 つ目の数は 3 以上にしてください (今は 2)"),
    # 範囲の中に収まる番号と, 後ろから数える番号
    ("sum(c[順 - 1]) + sum(c[roll(順, 1)])", ""),
    ("sum(c[担当 + 1])", ""),
])
def test_numbers_outside_a_table_are_told(formula: str, words: str) -> None:
    """
    求める番号が表の外に出る式を, 書き出す前に伝える. ML-Found の始める前の確
    認は, 試した組のどれかで計算できれば通すので, ここで見る
    """
    names = ("順: 求める 順列 4\n担当: 求める 6, 3 択\nc: 1, 2, 3, 4\n"
             "d: 1, 2, 3\ne: 1, 2, 3, 4, 5, 6\n"
             "表: [[1, 2], [3, 4], [5, 6], [7, 8], [9, 1], [2, 3]]")
    texts = sentences(names, f"a: {formula} + 0 * sum(順) + 0 * sum(担当)")
    if words:
        assert len(texts) == 1 and words in texts[0]
    else:
        assert texts == []


def test_skipped_places_are_noted() -> None:
    """
    順列の数が表の行より少ないと, 残りの所を回らない答えになる. 計算はできるの
    で, 書いたとおりでよいかの確認として伝える
    """
    rows = "横: 1, 5, 2, 8, 3\n順: 求める 順列 {}\nx = 横[順]"
    terms = "道のり: sum(abs(x - roll(x, 1)))"
    few = read_compose(rows.format(3), terms)
    assert few.faults == []
    assert "後ろの 2 個は選ばれません。" in few.notes[0].message
    assert "「順列 5」" in few.notes[0].message
    assert read_compose(rows.format(5), terms).notes == []


@pytest.mark.parametrize(("rows", "term"), [
    ("", "sum(費用[担当, arange(3)])"),
    ("\n払う = 費用[担当, arange(3)]", "sum(払う)"),
])
def test_wrong_formula_is_not_noted(rows: str, term: str) -> None:
    """
    行と列を逆に書いた式には, 直す所だけを伝える. 選ばれない所の確認も出すと,
    そのとおりに 3 択と書いて別の間違いになる
    """
    names = f"費用: [[3, 1], [2, 4], [5, 6]]\n担当: 求める 3, 2 択{rows}"
    wrong = read_compose(names, f"費用の合計: {term}", f"払う額: {term}")
    assert "番号 arange(3) は 0 から 2 まで" in wrong.faults[0].message
    assert wrong.notes == []
    swapped = read_compose(*(text.replace("担当, arange(3)", "arange(3), 担当")
                             for text in (names, f"費用の合計: {term}")))
    assert (swapped.faults, swapped.notes) == ([], [])


@pytest.mark.parametrize(("formula", "words"), [
    ("sum((横 - roll(横, 1))^2)", "「roll(横, 1, dim=0)」と書いてください。"),
    ("sum(diff(横)^2)", "「diff(横, dim=0)」と書いてください。"),
    ("sum(softmax(横) * 横)", "「softmax(横, dim=0)」と書いてください。"),
    ("sum((横 - roll(横, 1, dim=0))^2)", ""),
    ("sum((並び - roll(並び, 1))^2)", ""),
])
def test_calculation_along_one_value_is_told(
    formula: str, words: str
) -> None:
    """
    表の列は件数 x 1 なので, dim= を書かないと 1 つの値だけの計算になり, 道の
    りが 0 のまま進む. 書いたときに, dim= の付いた式を示す
    """
    reading = read_compose(
        "並び: 求める 8, -3..3\n倍: 求める 1, 0..1",
        f"a: {formula} + sum(並び) + sum(倍)", data={"横": [1]}
    )
    texts = [fault.sentence for fault in reading.faults]
    if words:
        assert len(texts) == 1 and words in texts[0]
    else:
        assert texts == []


@pytest.mark.parametrize(("order", "words"), [
    (8, None), (6, "後ろの 2 個は選ばれません。"),
    (10, "番号 順 は 0 から 9 までですが、横 にあるのは 0 から 7 まで")
])
def test_order_is_compared_with_rows(
    tmp_path: Path, order: int, words: Optional[str]
) -> None:
    """
    順列の数が入れた表の件数と違うことを, データの確認で伝える. 全ての行で 1 つ
    の答えを決めるので, 件数が少ないことは伝えない
    """
    pytest.importorskip("ml_eda")
    found = inspect_data(shop_problem(tmp_path, order))["findings"]
    messages = [item["message"] for item in found
                if item["level"] in ("error", "warning")]
    if words is None:
        assert messages == []
    else:
        assert len(messages) == 1 and words in messages[0]


@pytest.mark.parametrize(("names", "term", "words", "fixed"), [
    ("積む: 求める 4, 0/1", "-sum(価値 * 積む)", (
        "1 件ごとに 1 つずつ計算するなら、価値[:, 0] と書きます。どの件でも 積"
        "む の全てと計算するなら、積む の形を 1 x 4 と書きます。"
    ), "-sum(価値[:, 0] * 積む)"),
    # 途中の量を通して使う値
    ("積む: 求める 4, 0/1\n残す = 1 - 積む", "sum(価値 * 残す)",
     "積む の形を 1 x 4 と書きます。", "sum(価値[:, 0] * 残す)"),
    # 形を 1 行の表に変えて書けない順列では, 1 件ごとの書き方だけを伝える
    ("順位: 求める 順列 4", "sum(価値 * 順位)",
     "価値[:, 0] と書きます。", "sum(価値[:, 0] * 順位)"),
    # 求める値を使わない並びは, 1 件ごとに対応する値とは限らない
    ("k: 求める\n刻み = linspace(0, 1, 5)", "k * sum(価値 * 刻み)",
     "刻み を reshape(刻み, 1, 5) と書きます。",
     "k * sum(価値 * reshape(刻み, 1, 5))")
])
def test_column_and_answer_are_paired_by_row(
    names: str, term: str, words: str, fixed: str
) -> None:
    """
    表の列と求める値の並びを掛けると, 1 件ごとに計算する書き方を先に伝え, そのと
    おりに直した式には直す所が残らない
    """
    data = {"価値": [1]}
    faults = read_compose(names, f"合計: {term}", None, data).faults
    assert len(faults) == 1 and faults[0].sentence.endswith(words)
    assert read_compose(names, f"合計: {fixed}", None, data).faults == []


@pytest.mark.parametrize("name", SEARCHED)
def test_project_tells_how_to_search(name: str, tmp_path: Path) -> None:
    """
    書き出す設定と README には, 使わない学習率を書かず, 試す回数の増やし方を書
    く
    """
    make_project(composed(name), tmp_path / "project")
    path = tmp_path / "project" / "configs" / "default" / "train.yaml"
    text = path.read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    assert not {"optimizer", "scheduler"} & set(config)
    assert not {"steps", "search"} & set(config["compose"])

    # 書いてある 2 行の # を外すと, 試す回数の設定として読める
    opened = yaml.safe_load(text.replace("  # search:", "  search:").replace(
        "  #   budget:", "    budget:"
    ))
    assert opened["compose"]["search"] == {"budget": 1000000}

    readme = (tmp_path / "project" / "README.md").read_text(encoding="utf-8")
    assert "試す回数" in readme and "`search`" in readme
    assert "学習率" not in readme and "10 倍か 100 倍" not in readme
    for words in ("0 から数えた番号. 名前を付けたものは, 横に名前", "solution_<"):
        assert (words in readme) == (name in ("tour", "crew"))


def test_other_projects_keep_the_rate(tmp_path: Path) -> None:
    """
    連続の値だけを求める課題には, 学習率の設定を今までどおり書き, 試す回数は書
    かない
    """
    make_project(composed("layout"), tmp_path / "project")
    path = tmp_path / "project" / "configs" / "default" / "train.yaml"
    text = path.read_text(encoding="utf-8")
    config = yaml.safe_load(text)
    assert config["optimizer"]["params"]["lr"] == 0.02
    assert config["scheduler"]["name"] == "CosineAnnealingLR"
    assert config["compose"]["steps"] and "search" not in text
