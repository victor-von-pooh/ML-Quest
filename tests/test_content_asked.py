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
    problem = example_problem("図形の写真の仕分け (自前の学習)")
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
