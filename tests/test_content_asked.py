from pathlib import Path
import sys

import pytest

from ml_quest import (
    answer, attach_data, check, example_problem, handoff, inspect_data,
    questions
)
from ml_quest.questions import CONTENT_LOADERS

# 図形の画像の置き方は, 見本の学習のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_examples_train import write_shapes  # noqa: E402


def shapes_table() -> dict:
    """
    図形の写真の仕分けの見本を, 読み込みの名前を外して表のまま読む形にする
    関数 (ファイル一覧の列を予測の時点で分かる列に答える)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # 見本は画像のフォルダとして読むので, 読み込みの名前を外す
    problem = example_problem("図形の写真の仕分け (自前の学習)")
    problem["data"]["loader"] = None
    problem = answer(problem, "information.known",
                     ["width", "height", "channels", "mode", "format",
                      "bytes"])

    return problem

# 表の列のあるデータでだけ流れで問う 2 つの問い
COLUMN_ASKED = ("ml.parts.0.group_column", "ml.parts.0.split_time_column")


def asked(problem: dict) -> dict[str, bool]:
    """
    2 つの問いを流れで問うかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    flags: dict[str, bool]
        問いの識別子と, 流れで問うか (ask)
    """
    # questions の ask
    items = {item["id"]: item for item in questions(problem)}
    flags = {key: items[key]["ask"] for key in COLUMN_ASKED}

    return flags


def test_image_folder_does_not_ask_columns() -> None:
    """
    画像の分類の見本を表のまま読むときは 2 つの問いを流れで問い, 4 種類の
    ファイルの読み込みのどれを選んでも問わないことを確かめる関数

    Returns
    ----------
    None
    """
    # 表のままなら問い, 画像などのファイルの読み込みなら問わない
    problem = shapes_table()
    assert asked(problem) == {key: True for key in COLUMN_ASKED}
    for loader in CONTENT_LOADERS:
        files = answer(problem, "data.source", "/data/x")
        files["data"]["loader"] = loader
        assert asked(files) == {key: False for key in COLUMN_ASKED}, loader


def test_table_still_asks_columns() -> None:
    """
    表の問題と, 表の中の文の列を文として読む問題では, 今までどおり 2 つの
    問いを流れで問うことを確かめる関数

    Returns
    ----------
    None
    """
    # 表の分類の見本と, 文の列を読む設定
    problem = example_problem("解約の引き止め")
    assert asked(problem) == {key: True for key in COLUMN_ASKED}
    text = answer(problem, "data.source", "/data/x.csv")
    text["data"]["options"] = {"text_column": "memo"}
    assert asked(text) == {key: True for key in COLUMN_ASKED}


def unknown_applies(problem: dict) -> bool:
    """
    予測の時点では分からない列の問いが要るかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    applies: bool
        questions の applies
    """
    # 分からない列の問い
    items = {item["id"]: item for item in questions(problem)}
    applies = items["information.unknown"]["applies"]

    return applies


def test_file_loaders_hide_unknown_columns() -> None:
    """
    予測の時点では分からない列の問いを, ファイルの読み込みでは出さず, 表と
    表の中の文の列を読む問題では出すことを確かめる関数

    Returns
    ----------
    None
    """
    # 表のままなら出し, 4 種類のファイルの読み込みなら出さない
    problem = shapes_table()
    assert unknown_applies(problem)
    for loader in CONTENT_LOADERS:
        files = answer(problem, "data.source", "/data/x")
        files["data"]["loader"] = loader
        assert not unknown_applies(files), loader

    # 表の中の文の列を読むときは, 表の列があるので出す
    text = answer(example_problem("解約の引き止め"), "data.source",
                  "/data/x.csv")
    text["data"]["options"] = {"text_column": "memo"}
    assert unknown_applies(text)


def forbidden_applies(problem: dict) -> bool:
    """
    分かっていても使ってはいけない列の問いが要るかを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    applies: bool
        questions の applies
    """
    # 使ってはいけない列の問い
    items = {item["id"]: item for item in questions(problem)}
    applies = items["information.forbidden"]["applies"]

    return applies


def test_file_loaders_hide_forbidden_columns() -> None:
    """
    使ってはいけない列の問いを, ファイルの読み込みでは出さず, 表の問題と,
    表の中の文の列を読む問題では出すことを確かめる関数

    Returns
    ----------
    None
    """
    # 表のままなら出し, 4 種類のファイルの読み込みなら出さない
    problem = shapes_table()
    assert forbidden_applies(problem)
    for loader in CONTENT_LOADERS:
        files = answer(problem, "data.source", "/data/x")
        files["data"]["loader"] = loader
        assert not forbidden_applies(files), loader

    # 表の問題と, 表の中の文の列を読む問題では出す
    table = answer(example_problem("解約の引き止め"), "data.source",
                   "/data/x.csv")
    table["data"]["loader"] = "csv"
    assert forbidden_applies(table)
    table["data"]["options"] = {"text_column": "memo"}
    assert forbidden_applies(table)


def test_file_loaders_drop_id_columns() -> None:
    """
    ファイルの読み込みでは, ファイル一覧の ID のような列を受け渡しの drop
    に自動で入れ, 表の読み込みでは入れないことを確かめる関数

    Returns
    ----------
    None
    """
    # 図形の写真の仕分けの見本を画像のフォルダとして読む
    problem = answer(example_problem("図形の写真の仕分け (自前の学習)"),
                     "data.source", "/data/shapes")
    problem["data"]["loader"] = "image_folder"
    assert handoff(problem)["data"]["drop"] == ["path", "digest"]

    # 前に答えた使ってはいけない列は, 問いが出ないので重ねて入れない
    old = answer(problem, "information.forbidden", ["path", "bytes"])
    assert handoff(old)["data"]["drop"] == ["path", "digest"]

    # 文の読み込みの場所の列は落とし, 中身の列 (text) は落とさない
    text = answer(problem, "information.columns",
                  ["text", "label", "length", "words", "file"])
    text = answer(text, "ml.parts.0.target.column", "label")
    text["data"]["loader"] = "text_lines"
    assert handoff(text)["data"]["drop"] == ["file"]

    # 表として読むなら自動では入れず, 使ってはいけない列の答えと決めて
    # いない列 (path) を入れる
    table = answer(shapes_table(), "data.source", "/data/shapes.csv")
    table["data"]["loader"] = "csv"
    table = answer(table, "information.forbidden", ["digest"])
    assert handoff(table)["data"]["drop"] == ["digest", "path"]


def test_image_folder_suggests_no_forbidden(tmp_path: Path) -> None:
    """
    画像のフォルダを入れたときは, ID のような列 (path, digest) を使っては
    いけない列の候補に出さず, 受け渡しの drop には入れることを確かめる関数
    (ML-EDA が無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 図形の画像のフォルダを入れて分析する
    pytest.importorskip("ml_eda")
    source = write_shapes(tmp_path)
    problem = attach_data(example_problem("図形の写真の仕分け (自前の学習)"),
                          str(source))
    assert problem["data"]["loader"] == "image_folder"
    found = inspect_data(problem)
    assert found["overview"] is not None
    ids = {item["id"] for item in found["suggestions"]}
    assert "information.forbidden" not in ids
    assert handoff(problem)["data"]["drop"] == ["path", "digest"]


def test_image_example_opens_clean() -> None:
    """
    図形の写真の仕分けの見本を, データを入れる前に開いた直後から, 確認が
    空で, 使ってはいけない列の問いも出ないことを確かめる関数

    Returns
    ----------
    None
    """
    # 見本は画像のフォルダとして読む形で開く
    problem = example_problem("図形の写真の仕分け (自前の学習)")
    assert problem["data"]["loader"] == "image_folder"
    assert check(problem) == []
    assert not forbidden_applies(problem)
    assert not unknown_applies(problem)
