from ml_quest import answer, check, example_problem, questions
from ml_quest.questions import CONTENT_LOADERS

# 確認の方法の値 (表と時刻の無いデータで選べるもの)
TIMED = ["backtest", "trial", "both"]
UNTIMED = ["holdout", "trial", "holdout_both"]


def items_of(problem: dict) -> dict:
    """
    問いを識別子ごとに返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: dict
        問いの識別子と問い
    """
    # questions の並びを識別子で引けるように
    items = {item["id"]: item for item in questions(problem)}

    return items


def methods(problem: dict) -> list[str]:
    """
    確認の方法の選べる値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    values: list[str]
        選択肢の値の並び
    """
    # 今の答えで絞った選択肢
    values = [item["value"]
              for item in items_of(problem)["verification.method"]["choices"]]

    return values


def with_loader(problem: dict, loader: str) -> dict:
    """
    読み込みの名前だけを変えた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    loader: str
        読み込みの名前

    Returns
    ----------
    changed: dict
        読み込みの名前を変えた問題の設定
    """
    # 元は変えない
    changed = answer(problem, "data.source", "/data/x")
    changed["data"]["loader"] = loader

    return changed


def errors_of(problem: dict, level: str = "error") -> list[str]:
    """
    確認の方法の項目の確認の文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    level: str = "error"
        確認の水準

    Returns
    ----------
    messages: list[str]
        verification.method の確認の文
    """
    # 水準と場所で絞る
    messages = [item["message"] for item in check(problem)
                if item["level"] == level
                and item["id"] == "verification.method"]

    return messages


def test_untimed_data_offers_holdout() -> None:
    """
    画像, 文, 音声, 点群のファイルと多視点の撮影では, 期間のバックテスト
    の代わりにまとまりで確かめる方法を選べ, 期間を問わないことを確かめる
    関数

    Returns
    ----------
    None
    """
    # 4 種類のファイルの読み込みと多視点の撮影
    shapes = example_problem("図形の写真の仕分け (自前の学習)")
    for loader in [*CONTENT_LOADERS, "capture"]:
        problem = with_loader(shapes, loader)
        assert methods(problem) == UNTIMED, loader
        for value in UNTIMED:
            items = items_of(answer(problem, "verification.method", value))
            assert items["verification.backtest"]["applies"] is False
            assert items["verification.holdout"]["applies"] is (
                value != "trial"
            ), value
            assert items["verification.trial"]["applies"] is (
                value != "holdout"
            ), value


def test_holdout_answer_is_required() -> None:
    """
    まとまりで確かめる方法を選ぶと, どのまとまりかを答えるまで確認が残る
    ことを確かめる関数

    Returns
    ----------
    None
    """
    # 答える前は足りない答え, 答えた後は消える
    problem = answer(example_problem("図形の写真の仕分け (自前の学習)"),
                     "verification.method", "holdout")
    assert "verification.holdout" in [item["id"] for item in check(problem)
                                      if item["level"] == "error"]
    problem = answer(problem, "verification.holdout", "別の日に撮った写真")
    assert "verification.holdout" not in [item["id"]
                                          for item in check(problem)]
    assert errors_of(problem) == []


def test_table_keeps_backtest() -> None:
    """
    表のデータでは今と同じくバックテストの期間を問い, まとまりの方法を
    出さないことを確かめる関数

    Returns
    ----------
    None
    """
    # 総菜の見本を表の読み込みにする (答えは両方)
    for loader in ("csv", "json", "parquet", "excel"):
        assert methods(with_loader(example_problem("総菜を作る量"),
                                   loader)) == TIMED, loader
    problem = with_loader(example_problem("総菜を作る量"), "csv")
    items = items_of(problem)
    assert items["verification.backtest"]["applies"] is True
    assert items["verification.holdout"]["applies"] is False


def test_no_data_offers_all() -> None:
    """
    データを入れる前は, どの方法も選べることを確かめる関数

    Returns
    ----------
    None
    """
    # 総菜の見本 (データ無し) と, 中身の決まらない読み込み
    every = ["backtest", "holdout", "trial", "both", "holdout_both"]
    assert methods(example_problem("総菜を作る量")) == every
    shapes = example_problem("図形の写真の仕分け (自前の学習)")
    for loader in (None, "npy"):
        problem = with_loader(shapes, "npy")
        problem["data"]["loader"] = loader
        assert methods(problem) == every, loader


def test_old_period_answer_asks_to_choose_again() -> None:
    """
    時刻の無い課題で期間を答えた古い問題は, 読めたまま確認が選び直しを
    促すことを確かめる関数

    Returns
    ----------
    None
    """
    # 点群の読み込みで, 両方 (バックテストしてから試す) と期間の答え
    problem = with_loader(
        example_problem("図形の写真の仕分け (自前の学習)"), "pointcloud"
    )
    problem = answer(problem, "verification.method", "both")
    problem = answer(problem, "verification.backtest", "過去 3 か月")
    assert problem["verification"]["backtest"] == "過去 3 か月"
    assert items_of(problem)["verification.backtest"]["applies"] is False
    messages = errors_of(problem)
    assert len(messages) == 1
    assert "点群" in messages[0] and "時刻が無い" in messages[0]
    assert "学習に使わないまとまり" in messages[0]


def test_table_holdout_asks_to_choose_again() -> None:
    """
    表のデータでまとまりの方法を選んだ答えは, 確認が選び直す所を出す
    ことを確かめる関数

    Returns
    ----------
    None
    """
    # 総菜の見本を表の読み込みにして, まとまりを選ぶ
    problem = answer(with_loader(example_problem("総菜を作る量"), "csv"),
                     "verification.method", "holdout")
    messages = errors_of(problem)
    assert len(messages) == 1
    assert "同じ相手の行をまとめる列" in messages[0]


def test_holdout_warns_ungrouped_split() -> None:
    """
    まとまりで確かめるのに, データの分析で決まった分割がまとまりごとで
    なければ注意を出すことを確かめる関数

    Returns
    ----------
    None
    """
    # レシピの分割が無作為なら注意, グループごとなら出さない
    problem = answer(example_problem("図形の写真の仕分け (自前の学習)"),
                     "verification.method", "holdout_both")
    problem["data"]["recipe"] = {"split": {"method": "random"}}
    messages = errors_of(problem, "warning")
    assert len(messages) == 1 and "無作為" in messages[0]
    problem["data"]["recipe"] = {"split": {"method": "group"}}
    assert errors_of(problem, "warning") == []
