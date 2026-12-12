from ml_quest import answer, example_problem, questions
from ml_quest.questions import CONTENT_LOADERS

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
    problem = example_problem("図形の写真の仕分け (自前の学習)")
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
