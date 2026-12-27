import os
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from ml_quest import (
    answer, attach_data, check, get_value, handoff, inspect_data, new_problem
)
from ml_quest.data import matched_value
from ml_quest.examples import example_problem
from ml_quest.problem import set_value
from ml_quest.skeleton import POSITIVE_READING
from test_items_skeleton import kind_problem


def column_problem(name: str) -> dict:
    """
    機械学習を使い, 役割を列の予測にした問題の設定を作る関数

    Parameters
    ----------
    name: str
        問題の名前

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 予測で, 正解の種類が表の列
    problem = answer(new_problem(name), "ml.use", True)
    problem = answer(problem, "ml.parts.0.role", "predict")
    problem = answer(problem, "ml.parts.0.target.kind", "column")

    return problem


def shop_csv(tmp_path: Path) -> Path:
    """
    2 店の日々の売上と, 売上から作った客数と, 天気と ID の列の表を書く
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    path: Path
        csv の場所
    """
    # 120 日 × 2 店. 客数は売上のほぼ 3 倍 (予測の時点で分からない列)
    rng = np.random.default_rng(0)
    days = pd.date_range("2025-01-01", periods=120).strftime("%Y-%m-%d")
    sales = rng.uniform(50, 150, 240).round()
    weather = rng.choice(["晴れ", "雨", "曇り"], 120)
    frame = pd.DataFrame({
        "row_id": np.arange(240), "date": np.r_[days, days],
        "shop": ["a"] * 120 + ["b"] * 120, "sales": sales,
        "customers": (sales * 3 + rng.normal(0, 1, 240)).round(),
        "weather": np.r_[weather, weather],
        "promo": rng.integers(0, 2, 240),
    })
    path = tmp_path / "shop.csv"
    frame.to_csv(path, index=False)

    return path


def ids_of(items: list[dict]) -> dict[str, list]:
    """
    答えの候補を問いの識別子ごとの値にまとめる関数

    Parameters
    ----------
    items: list[dict]
        inspect_data の suggestions

    Returns
    ----------
    found: dict[str, list]
        問いの識別子から候補の値
    """
    # 識別子ごと
    found = {item["id"]: item["values"] for item in items}

    return found


def test_attach_and_inspect(tmp_path: Path) -> None:
    """
    データを入れると場所と読み方と列が入り, 答えの候補と確認が出る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # ML-EDA が無ければ飛ばす
    pytest.importorskip("ml_eda")
    path = shop_csv(tmp_path)
    problem = column_problem("店")
    assert inspect_data(problem) is None
    problem = attach_data(problem, path)
    assert get_value(problem, "data.source") == str(path)
    assert get_value(problem, "data.loader") == "csv"
    assert get_value(problem, "data.size") == path.stat().st_size
    assert get_value(problem, "information.columns") == [
        "row_id", "date", "shop", "sales", "customers", "weather", "promo"
    ]

    # 目的の列の前: 目的の列, 時刻の列, 系列 (天気は系列でない), ID
    found = inspect_data(problem)
    assert found["overview"]["rows"] == 240
    suggested = ids_of(found["suggestions"])
    assert "sales" in suggested["ml.parts.0.target.column"]
    assert "row_id" not in suggested["ml.parts.0.target.column"]
    assert suggested["ml.parts.0.time_column"] == ["date"]
    assert suggested["ml.parts.0.series_by"] == ["shop"]
    assert suggested["information.forbidden"] == ["row_id"]

    # タスクを答えると目的の列は数だけ. 漏れの疑いは値でなく確認
    problem = answer(problem, "ml.parts.0.task", "forecasting")
    problem = answer(problem, "ml.parts.0.target.column", "sales")
    problem = answer(problem, "ml.parts.0.time_column", "date")
    problem = answer(problem, "ml.parts.0.horizon", 30)
    found = inspect_data(problem)
    suggested = ids_of(found["suggestions"])
    assert "shop" not in suggested["ml.parts.0.target.column"]
    assert suggested["ml.parts.0.target.extra"] == ["customers", "promo"]
    assert "ml.parts.0.task" not in suggested
    assert "information.unknown" not in suggested
    by_id = {f["id"]: f for f in found["findings"]}
    assert "customers" in by_id["information.unknown"]["message"]
    assert "30 期先の予測" in by_id["ml.parts.0.horizon"]["message"]
    decided = answer(problem, "information.unknown", ["customers"])
    assert not any(f["id"] == "information.unknown"
                   for f in inspect_data(decided)["findings"])
    assert found["overview"]["kind"] == "timeseries"
    assert handoff_source(problem) == str(path)

    # 場所を変えると読み方は消え (同じ場所なら残る), 無いデータはエラー
    same = answer(problem, "data.source", str(path))
    assert get_value(same, "data.loader") == "csv"
    moved = answer(problem, "data.source", str(tmp_path / "none.csv"))
    assert get_value(moved, "data.loader") is None
    assert inspect_data(moved)["findings"][0]["level"] == "error"
    with pytest.raises(ValueError, match="絶対パス"):
        attach_data(problem, "shop.csv")
    with pytest.raises(ValueError, match="絶対パス"):
        answer(problem, "data.source", "shop.csv")


def handoff_source(problem: dict) -> str:
    """
    受け渡しのデータの分析の値から, データの場所を取り出す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (見本の答えを足して渡せる形にする)

    Returns
    ----------
    source: str
        データの場所
    """
    # 渡せるように, 見本の残りの答えを重ねる
    full = example_problem("総菜を作る量")
    full["data"] = problem["data"]
    source = handoff(full)["data"]["source"]["source"]

    return source


def test_stale_time_column_and_file(tmp_path: Path) -> None:
    """
    答えた時刻の列がデータに無い場合と, タスクを変えた後と, ファイルが
    変わった後を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 時刻の列を答えてからデータを入れる (列 day は無い)
    pytest.importorskip("ml_eda")
    path = shop_csv(tmp_path)
    problem = column_problem("店")
    problem = answer(problem, "ml.parts.0.task", "forecasting")
    problem = answer(problem, "ml.parts.0.time_column", "day")
    problem = attach_data(problem, path)
    assert "time_column" not in (get_value(problem, "data.options") or {})
    found = inspect_data(problem)
    assert found["overview"] is not None
    assert any(f["id"] == "ml.parts.0.time_column" for f in found["findings"])
    assert ids_of(found["suggestions"])["ml.parts.0.time_column"] == ["date"]

    # 回帰に変えると時刻の列の答えは効かない
    regression = answer(answer(problem, "ml.parts.0.time_column", "date"),
                        "ml.parts.0.task", "regression")
    assert not any(f["id"] == "ml.parts.0.time_column"
                   for f in inspect_data(regression)["findings"])

    # 入れた後にファイルが変わると通知する
    frame = pd.read_csv(path).rename(columns={"promo": "sale"})
    frame.to_csv(path, index=False)
    messages = [f["message"] for f in inspect_data(problem)["findings"]]
    assert any("ファイルが変わりました" in m for m in messages)
    assert any("列と違います" in m for m in messages)


def test_classification_values(tmp_path: Path) -> None:
    """
    分類の当たりのクラスの候補と, 小数のラベルと, 値に無いクラスと, 少ない
    行の確認の結果を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 30 行. ラベルは欠損があるので小数の 0.0 と 1.0
    pytest.importorskip("ml_eda")
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 30).astype(float)
    labels[0] = np.nan
    path = tmp_path / "churn.csv"
    pd.DataFrame({"months": rng.integers(1, 40, 30),
                  "churned": labels}).to_csv(path, index=False)
    problem = attach_data(column_problem("解約"), path)
    problem = answer(problem, "ml.parts.0.task", "classification")
    problem = answer(problem, "ml.parts.0.target.column", "churned")
    found = inspect_data(problem)
    suggested = ids_of(found["suggestions"])
    assert sorted(suggested["ml.parts.0.positive"]) == ["0", "1"]
    assert any("30 行と少なく" in f["message"] for f in found["findings"])
    right = answer(problem, "ml.parts.0.positive", "1")
    assert not any(f["id"] == "ml.parts.0.positive"
                   for f in inspect_data(right)["findings"])
    wrong = answer(problem, "ml.parts.0.positive", "解約")
    told = [f["message"] for f in inspect_data(wrong)["findings"]
            if f["id"] == "ml.parts.0.positive"]
    assert len(told) == 1
    assert "学習を始めるときに止まります。値の中から選び直して" in told[0]

    # データの問いは確認 (check) の足りない答えにはならない (任意)
    assert not any(f["id"] == "data.source" for f in check(problem))


@pytest.mark.parametrize("answered, values, found", [
    ("1", ["1", "2"], "1"), ("1.0", ["1", "2"], "1"),
    ("01", ["1", "2"], "1"), ("0.50", ["0.5", "1"], "0.5"),
    ("-1", ["-1.0", "1"], "-1.0"), ("0", ["0.0", "1.0"], "0.0"),
    # 01 と 1 が別の番号かもしれない値
    ("1", ["01", "02"], None), ("01", ["01", "02"], "01"),
    ("1.0", ["01", "02"], None), ("01", ["1", "02"], None),
    ("1", ["0", "0.5"], None),
    ("1", ["１", "２"], "１"), ("１", ["１", "２"], "１"),
    ("２", ["1", "2"], "2"), ("1", ["1", "１"], "1"), ("²", ["2"], None),
    # 1 つに決まらないか, 数でない答え
    ("1.00", ["1", "1.0"], None), ("yes", ["Yes", "No"], None),
    ("1", ["True", "False"], None), ("解約", ["解約", "継続"], "解約"),
])
def test_matched_value(
    answered: str, values: list[str], found: Optional[str]
) -> None:
    """
    当たりのクラスの答えと同じ値を選ぶ決まりが, 書き出す学習のスクリプトと
    同じことを確かめる関数

    Parameters
    ----------
    answered: str
        当たりのクラスの答え
    values: list[str]
        目的の列の値
    found: Optional[str]
        選ぶ値 (無いか, 1 つに決まらなければ None)

    Returns
    ----------
    None
    """
    assert matched_value(answered, values) == found

    # 書き出す学習のスクリプトの関数だけを読む
    start, stop = "def number_text(", "def target_specs("
    code = POSITIVE_READING[POSITIVE_READING.index(start):
                            POSITIVE_READING.index(stop)]
    names = {"Optional": Optional}
    exec(code, names)
    assert names["matched_name"](answered, values) == found


def test_few_items_counted(tmp_path: Path) -> None:
    """
    表でないデータ (画像の並び) の少なさを, 行でなく件で数えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 8 枚の画像のディレクトリ (ファイルの組の書き出しの前の元のデータ)
    pytest.importorskip("PIL")
    synthetic = pytest.importorskip("ml_eda.synthetic")
    synthetic.write_image_masks(tmp_path / "raw", count=8, size=(16, 16))
    problem = attach_data(column_problem("画像"), tmp_path / "raw" / "images")
    messages = [f["message"] for f in inspect_data(problem)["findings"]]
    assert any("8 件と少なく" in message for message in messages), messages
    assert not any("行と少なく" in message for message in messages)


def test_read_options(tmp_path: Path) -> None:
    """
    attach_data に渡した読み方の設定 (区切り文字, 文字コード) で読み,
    data.options に残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区切り文字: 値の中のカンマで ML-EDA はカンマと推定する
    pytest.importorskip("ml_eda")
    semicolon = tmp_path / "semicolon.csv"
    semicolon.write_text("a,b;c,d\n" + "".join(
        f"{i},{i};{i},{i * 2}\n" for i in range(20)
    ), encoding="utf-8")
    guessed = attach_data(column_problem("推定"), semicolon)
    assert get_value(guessed, "information.columns") != ["a,b", "c,d"]
    assert get_value(guessed, "data.options") is None
    problem = attach_data(column_problem("区切り"), semicolon,
                          options={"sep": ";"})
    assert get_value(problem, "information.columns") == ["a,b", "c,d"]
    assert get_value(problem, "data.options") == {"sep": ";"}
    found = inspect_data(problem)
    assert found["overview"]["columns"] == 2

    # 文字コード: EUC-JP の半角カナを ML-EDA は Shift_JIS と推定する
    kana = tmp_path / "kana.csv"
    kana.write_bytes(("ｼﾅ,ｱﾀｲ\n" + "".join(
        f"ｱ{i},{i}\n" for i in range(20)
    )).encode("euc-jp"))
    guessed = attach_data(column_problem("推定"), kana)
    assert get_value(guessed, "information.columns") != ["ｼﾅ", "ｱﾀｲ"]
    problem = attach_data(column_problem("文字コード"), kana,
                          options={"encoding": "euc-jp"})
    assert get_value(problem, "information.columns") == ["ｼﾅ", "ｱﾀｲ"]
    assert get_value(problem, "data.options") == {"encoding": "euc-jp"}

    # 入れ直すと前の読み方は残らない
    again = attach_data(problem, kana)
    assert get_value(again, "data.options") is None


def test_read_options_sheet(tmp_path: Path) -> None:
    """
    attach_data に渡した Excel のシートで読み, data.options に残すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目のシートを名前で選ぶ (既定は最初のシート)
    pytest.importorskip("ml_eda")
    pytest.importorskip("openpyxl")
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"memo": ["x"] * 5}).to_excel(
            writer, sheet_name="表紙", index=False
        )
        pd.DataFrame({"store": list("ab") * 10,
                      "sales": range(20)}).to_excel(
            writer, sheet_name="売上", index=False
        )
    guessed = attach_data(column_problem("推定"), path)
    assert get_value(guessed, "information.columns") == ["memo"]
    problem = attach_data(column_problem("シート"), path,
                          options={"sheet": "売上"})
    assert get_value(problem, "information.columns") == ["store", "sales"]
    assert get_value(problem, "data.loader") == "excel"
    assert get_value(problem, "data.options") == {"sheet": "売上"}
    assert inspect_data(problem)["overview"]["rows"] == 20


def test_unreadable_not_copied(tmp_path: Path) -> None:
    """
    読める読み込みが無い場所は, コピーの前に止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 圧縮ファイルは読めない. 理由は ML-EDA の文で, コピー先には何もコピーしない
    pytest.importorskip("ml_eda")
    path = tmp_path / "images.zip"
    path.write_bytes(b"PK\x05\x06" + b"\0" * 18)
    copies = tmp_path / "copies"
    with pytest.raises(ValueError, match="images.zip"):
        attach_data(column_problem("圧縮"), path, copy_to=copies)
    assert not copies.exists() or not list(copies.rglob("*"))


def test_unreadable_folder_not_copied(tmp_path: Path) -> None:
    """
    読めるファイルの無いフォルダは, コピーの前に止めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 文書だけのフォルダは読めない. 理由は ML-EDA の文で, 何もコピーしない
    pytest.importorskip("ml_eda")
    folder = tmp_path / "papers"
    folder.mkdir()
    (folder / "paper.pdf").write_bytes(b"%PDF-1.4\n")
    copies = tmp_path / "copies"
    with pytest.raises(ValueError, match="papers"):
        attach_data(column_problem("文書"), folder, copy_to=copies)
    assert not copies.exists() or not list(copies.rglob("*"))


def refused(path: Path, copies: Optional[Path] = None) -> str:
    """
    データを入れて, 断られた文を返す関数

    Parameters
    ----------
    path: Path
        データの場所
    copies: Optional[Path] = None
        コピー先 (None なら写さない)

    Returns
    ----------
    message: str
        断られた文
    """
    # OS のエラーのまま出れば, ここで落ちる
    with pytest.raises(ValueError) as caught:
        attach_data(column_problem("開けない"), path, copy_to=copies)
    message = str(caught.value)

    return message


@pytest.mark.parametrize("copied", [False, True])
def test_unopened_place(tmp_path: Path, copied: bool) -> None:
    """
    データの場所を開けないときに, 理由と直し方を日本語で出し, OS の英語の
    文と長い場所を出さないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    copied: bool
        コピーして入れるか (画面はコピーして入れる)

    Returns
    ----------
    None
    """
    # 場所が無い, ファイルをフォルダと取り違えた, 権限の無いフォルダと
    # その中のファイル. 権限は確かめた後に戻す (片付けられるように)
    pytest.importorskip("ml_eda")
    copies = tmp_path / "copies" if copied else None
    table = tmp_path / "shop.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    closed = tmp_path / "closed"
    closed.mkdir()
    shutil.copy(table, closed / "shop.csv")
    lost = refused(tmp_path / "lost.csv", copies)
    mixed = refused(table / "shop.csv", copies)
    closed.chmod(0)
    try:
        if os.access(closed, os.X_OK):
            pytest.skip("権限で止まらないユーザーでの実行")
        folder = refused(closed, copies)
        inside = refused(closed / "shop.csv", copies)
    finally:
        closed.chmod(0o700)
    assert "lost.csv が見つかりません。" in lost
    assert "shop.csv はフォルダではなくファイルです。" in mixed
    for message in (folder, inside):
        assert "closed は、読み出しの権限が無くて中を読めません。" in message
    for message in (lost, mixed, folder, inside):
        assert "選び直してください。" in message
        assert "Errno" not in message and str(tmp_path) not in message
    # 途中までのコピーも残さない
    assert copies is None or not list(copies.rglob("*.*"))


def test_unopened_copy(tmp_path: Path) -> None:
    """
    フォルダの中に写せないファイルがあるときと, コピー先に書けないときの
    文を確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 写せないファイルは全て調べた後にまとめて断られる. 名前は 3 つまで
    pytest.importorskip("ml_eda")
    folder = tmp_path / "words"
    folder.mkdir()
    for name in "abcde":
        (folder / f"{name}.txt").write_text("文\n", encoding="utf-8")
    copies = tmp_path / "copies"
    (folder / "e.txt").unlink()
    (folder / "e.txt").symlink_to(tmp_path / "gone.txt")
    message = refused(folder, copies)
    assert "コピーできないファイルが 1 個あります (e.txt)。" in message
    for name in "abcd":
        (folder / f"{name}.txt").chmod(0)
    if os.access(folder / "a.txt", os.R_OK):
        pytest.skip("権限で止まらないユーザーでの実行")
    message = refused(folder, copies)
    assert "4 個あります (a.txt、b.txt、c.txt など)。" in message
    assert "[" not in message and str(tmp_path) not in message

    # 選んだデータではなくコピー先のせいだと分かる文
    table = tmp_path / "shop.csv"
    table.write_text("a,b\n1,2\n", encoding="utf-8")
    wall = tmp_path / "wall"
    wall.mkdir()
    wall.chmod(0o500)
    message = refused(table, wall / "in")
    wall.chmod(0o700)
    assert "コピー先の in に書き込めません。" in message
    assert "選び直して" not in message


def test_place_changed_later(tmp_path: Path) -> None:
    """
    データを入れた後に, 消したかフォルダに替えたか権限を外した場所の直す所を
    日本語で出すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ場所を, 権限, フォルダ, 無しの順に変えて読み直す
    pytest.importorskip("ml_eda")
    path = tmp_path / "shop.csv"
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    problem = attach_data(column_problem("後で変わる"), path)
    path.chmod(0)
    closed = inspect_data(problem)["findings"]
    readable = os.access(path, os.R_OK)
    path.unlink()
    path.mkdir()
    folder = inspect_data(problem)["findings"]
    path.rmdir()
    lost = inspect_data(problem)["findings"]
    expected = [
        (folder, "shop.csv はファイルではなくフォルダです。"),
        (lost, "shop.csv が見つかりません。"),
    ]
    if not readable:
        expected.append((closed, "shop.csv は、読み出しの権限が無くて"))
    for findings, text in expected:
        (item,) = findings
        assert item["level"] == "error" and item["id"] == "data.source"
        assert text in item["message"]
        assert "Errno" not in item["message"]


def test_items_place_lost(tmp_path: Path) -> None:
    """
    入れたファイルの組のデータセットが無くなったときに, 直す所を出すことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 説明のファイルだけが無いときと, フォルダごと無いとき
    problem = kind_problem("mask")
    place = tmp_path / "masks"
    place.mkdir()
    set_value(problem, "data.source", str(place))
    set_value(problem, "data.loader", "items")
    (bare,) = inspect_data(problem)["findings"]
    place.rmdir()
    (lost,) = inspect_data(problem)["findings"]
    assert bare["level"] == lost["level"] == "error"
    assert "dataset.yaml が見つかりません。" in bare["message"]
    assert "masks が見つかりません。" in lost["message"]


def test_readable_copied(tmp_path: Path) -> None:
    """
    普通の CSV と画像のフォルダは, コピーの前の判定で止めずにコピーする
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読み方の設定を渡した CSV も, 画像のフォルダも, コピー先から読む
    pytest.importorskip("ml_eda")
    copies = tmp_path / "copies"
    problem = attach_data(column_problem("表"), shop_csv(tmp_path),
                          copy_to=copies, options={"sep": ","})
    assert Path(problem["data"]["source"]).is_relative_to(copies)
    pytest.importorskip("PIL")
    synthetic = pytest.importorskip("ml_eda.synthetic")
    synthetic.write_image_masks(tmp_path / "raw", count=8, size=(16, 16))
    problem = attach_data(column_problem("画像"), tmp_path / "raw" / "images",
                          copy_to=copies)
    assert Path(problem["data"]["source"]).is_relative_to(copies)


def test_items_copied(tmp_path: Path) -> None:
    """
    ファイルの組のデータセットは, コピーの前の判定で止めずにコピーする
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 画像と領域の対を書き出したデータセットを, コピーして入れる
    pytest.importorskip("PIL")
    eda = pytest.importorskip("ml_eda")
    synthetic = pytest.importorskip("ml_eda.synthetic")
    written = synthetic.write_image_masks(tmp_path / "raw", count=8,
                                          size=(16, 16))
    items = tmp_path / "items"
    eda.export_image_masks(written["images"], written["masks"], items)
    copies = tmp_path / "copies"
    problem = attach_data(kind_problem("mask"), items, copy_to=copies)
    source = Path(problem["data"]["source"])
    assert source.is_relative_to(copies)
    assert (source / "dataset.yaml").is_file()


def test_read_options_errors(tmp_path: Path) -> None:
    """
    読み方の設定のエラー (読めた読み込みに無い名前, 時刻の列, 辞書でない,
    ファイルの組のデータセット) を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 読めた読み込み (csv) に無い名前は, 使える設定を添えてエラー. コピーは消す
    pytest.importorskip("ml_eda")
    path = shop_csv(tmp_path)
    problem = column_problem("エラー")
    copies = tmp_path / "copies"
    with pytest.raises(ValueError, match="csv に無い読み方の設定です: "
                       "sheet .*sep"):
        attach_data(problem, path, copy_to=copies, options={"sheet": 1})
    assert not list(copies.rglob("shop.csv"))
    with pytest.raises(ValueError, match="ml.parts.0.time_column"):
        attach_data(problem, path, options={"time_column": "date"})
    with pytest.raises(ValueError, match="辞書"):
        attach_data(problem, path, options=[("sep", ",")])
    with pytest.raises(ValueError, match="書けない値"):
        attach_data(problem, path, options={"sep": object()})

    # ファイルの組のデータセットは読み方の設定を受け取らない
    items = tmp_path / "items"
    items.mkdir()
    (items / "dataset.yaml").write_text("format_version: 2\n",
                                        encoding="utf-8")
    with pytest.raises(ValueError, match="ファイルの組"):
        attach_data(problem, items, options={"sep": ","})


def test_unreadable_and_missing_eda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めないファイルを error の確認にすることと, ML-EDA が無い場合の
    エラーメッセージを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読み込みの置き換え

    Returns
    ----------
    None
    """
    # 壊れた Excel は落ちずに error
    pytest.importorskip("ml_eda")
    broken = tmp_path / "broken.xlsx"
    broken.write_bytes(b"not a zip")
    problem = column_problem("壊れ")
    problem = answer(problem, "data.source", str(broken))
    found = inspect_data(problem)
    assert found["findings"][0]["level"] == "error"
    with pytest.raises(ValueError, match="読め"):
        attach_data(problem, broken)

    # ML-EDA が無い. 直す所は, 句点を重ねずに入れ方まで出す
    monkeypatch.setitem(sys.modules, "ml_eda", None)
    monkeypatch.setattr("importlib.util.find_spec", {}.get)
    with pytest.raises(ValueError, match="ML-EDA"):
        attach_data(problem, broken)
    (item,) = inspect_data(problem)["findings"]
    assert "。ML-EDA を入れると、この直すところは消えます。" in item["message"]
    assert "。。" not in item["message"]


def test_series_by_two_columns(tmp_path: Path) -> None:
    """
    店と品の 2 つの列で系列が分かれるデータで, 組み合わせを系列の候補に
    出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 30 日 × 2 店 × 2 品
    pytest.importorskip("ml_eda")
    days = pd.date_range("2025-01-01", periods=30).strftime("%Y-%m-%d")
    rows = [(d, s, i, float(k)) for k, (d, s, i) in enumerate(
        (d, s, i) for d in days for s in ("a", "b") for i in ("x", "y")
    )]
    path = tmp_path / "panel.csv"
    pd.DataFrame(rows, columns=["date", "store", "item", "sales"]).to_csv(
        path, index=False
    )
    problem = attach_data(column_problem("総菜"), path)
    suggested = ids_of(inspect_data(problem)["suggestions"])
    assert suggested["ml.parts.0.series_by"] == [
        "store", "item"
    ]
    problem = answer(problem, "ml.parts.0.time_column", "date")
    problem = answer(problem, "ml.parts.0.task", "forecasting")
    found = inspect_data(problem)
    suggested = ids_of(found["suggestions"])
    assert suggested["ml.parts.0.series_by"] == ["store", "item"]
    assert not any("間隔が一定ではありません" in f["message"]
                   for f in found["findings"])


def test_decision_needs_two_classes(tmp_path: Path) -> None:
    """
    対象を選ぶ意思決定の分類で, 目的変数の値が 2 種類でなければデータの
    確認がエラーにし, 2 種類ならエラーにしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 会員の表 (解約したかの列が 3 種類と 2 種類)
    pytest.importorskip("ml_eda")
    rng = np.random.default_rng(0)
    rows = 60
    base = {"member_id": np.arange(rows), "plan": rng.choice(["a", "b"], rows),
            "months": rng.integers(1, 30, rows),
            "inquiries": rng.integers(0, 5, rows),
            "monthly_fee": rng.integers(1000, 3000, rows)}
    # 欠損と 1 と 1.0 は 2 種類に数える
    labels = {"three": ["yes", "no", "maybe"], "two": ["yes", "no"],
              "numbers": [1, 1.0, 0, None]}
    decisions = {
        "select": {"type": "select", "value": 24000, "cost": 1500,
                   "effect": 0.2, "budget": 300},
        "triage": {"type": "triage", "miss_cost": 3000,
                   "false_alarm_cost": 500, "capacity": 300},
        "none": {"type": "none"},
    }
    for name, values in labels.items():
        path = tmp_path / f"{name}.csv"
        churned = rng.choice(np.array(values, dtype=object), rows)
        pd.DataFrame({**base, "churned": churned}).to_csv(path, index=False)
        for kind, decision in decisions.items():
            problem = answer(example_problem("解約の引き止め"),
                             "action.decision", decision)
            if name == "numbers":
                problem = answer(problem, "ml.parts.0.positive", "1")
            problem = attach_data(problem, str(path))
            errors = [f for f in inspect_data(problem)["findings"]
                      if f["id"] == "action.decision"
                      and f["level"] == "error"]
            # 意思決定しないは推論の段階に渡らないので見ない
            assert bool(errors) is (name == "three" and kind != "none"), (
                name, kind
            )
            if errors:
                assert "2 クラスの分類にだけ" in errors[0]["message"]
