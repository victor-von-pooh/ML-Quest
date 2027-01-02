import copy

import pytest
from ml_quest import (
    REDUCTION_ITEMS, WITHOUT_LEARNING, add_part, answer_version, check,
    dataset_answer_version, example_problem, handoff, inspect_key,
    load_problem, make_project, merge_part, new_problem, part_problem,
    reduction_gaps, reduction_of, save_problem, with_reduction
)
from ml_quest.repository import problem_from

# 論文を選ぶ課題の 6 項目
PAPERS = {
    "solved": {"text": "関係する論文の見落としと、選ぶ時間が減る",
               "conditions": [{"text": "読むのは週 30 本以下",
                               "fixed": False}]},
    "problems": [{"kind": "文章の分類", "text": "関係する / 関係しない"}],
    "data": {"text": "論文の表の題と要旨を使う"},
    "use": {"text": "毎週月曜の朝に、要旨まで読む論文を選ぶ"},
    "check": {"text": "見逃しが、キーワードの一致で選ぶより少ない"},
    "assumed": [{"text": "関係するかの基準は変わらない", "item": "check"}],
}

# 曲を系統に分ける課題の 6 項目 (問題が 2 つ並び, まだ聞いていない所がある)
SONGS = {
    "solved": {"text": "HipHop の系統と、それぞれの特徴が分かる",
               "conditions": [{"text": "手元の PC で動く"}]},
    "problems": [{"kind": "表現学習"}, {"kind": "クラスタリング"}],
}


def gap_items(reduction: dict) -> list[str]:
    """
    まだ決まっていない項目の識別子を返す関数

    Parameters
    ----------
    reduction: dict
        6 項目

    Returns
    ----------
    items: list[str]
        識別子の並び
    """
    items = [gap["item"] for gap in reduction_gaps(reduction)]

    return items


def written_items(problem: dict) -> dict:
    """
    アプリが仮に決めたものを除いた 6 項目を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    written: dict
        人が書いた項目だけの 6 項目
    """
    written = reduction_of(problem)
    assumed = [entry for entry in written.pop("assumed", [])
               if "key" not in entry]
    written |= {"assumed": assumed} if assumed else {}

    return written


@pytest.mark.parametrize("value", [PAPERS, SONGS])
def test_reduction_survives_saving(tmp_path, value) -> None:
    """
    保存して読み直しても, 同じ 6 項目が並びの順のまま返ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    value: dict
        6 項目

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), value)
    save_problem(problem, tmp_path)
    loaded = load_problem(tmp_path)
    assert written_items(loaded) == value
    assert list(written_items(loaded)) == list(value)


def test_reduction_keeps_results_and_handoff() -> None:
    """
    6 項目を書いても, 前の結果が「古い」にならず, 後の段階に渡す値と確認も
    変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    plain = example_problem("解約の引き止め")
    before = copy.deepcopy(plain)
    problem = with_reduction(plain, PAPERS)
    assert plain == before
    assert answer_version(problem) == answer_version(plain)
    assert dataset_answer_version(problem) == dataset_answer_version(plain)
    assert inspect_key(problem) == inspect_key(plain)
    assert check(problem) == check(plain)
    assert handoff(problem) == handoff(plain)


def test_reduction_stays_with_part() -> None:
    """
    段を取り出して戻しても, 6 項目が残ることを確かめる関数

    段が 2 つなら, どちらの段を戻しても元の 6 項目のまま (古い段を戻して
    課題全体の 6 項目が消えないように)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    single = with_reduction(example_problem("解約の引き止め"), PAPERS)
    merged = merge_part(single, 0, part_problem(single, 0))
    assert written_items(merged) == PAPERS
    chained = add_part(single, "前の予測")
    assert len(chained["ml"]["parts"]) == 2
    for part in chained["ml"]["parts"]:
        stale = with_reduction(part_problem(chained, part["id"]), {})
        merged = merge_part(chained, part["id"], stale)
        assert written_items(merged) == PAPERS


def test_reduction_is_written_to_project(tmp_path) -> None:
    """
    書き出したプロジェクトの問題の設定にも, 6 項目が入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = with_reduction(example_problem("解約の引き止め"), PAPERS)
    make_project(problem, tmp_path / "project", accept_errors=True)
    copied = load_problem(tmp_path / "project" / "problem.yaml")
    assert written_items(copied) == PAPERS


def test_reduction_is_read_from_repository(tmp_path) -> None:
    """
    リポジトリのファイルに手で書いた 6 項目を取り込むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    content = {"name": "例", "format_version": 3, "reduction": SONGS}
    problem = problem_from(content, tmp_path, "songs.yaml")
    assert reduction_of(problem) == SONGS


def test_blank_items_are_dropped() -> None:
    """
    空の項目と前後の空白は残さず, 全て空なら 6 項目を消すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    written = with_reduction(new_problem("例"), {
        "check": {"text": "  聴いて確かめる "}, "data": {"text": " "},
        "use": None, "assumed": [], "problems": [{"kind": " ", "text": ""}],
        "solved": {"conditions": [{"text": "速い", "fixed": None}]},
    })
    assert written["reduction"] == {
        "solved": {"conditions": [{"text": "速い"}]},
        "check": {"text": "聴いて確かめる"},
    }
    cleared = with_reduction(written, {"solved": {"text": ""}})
    assert "reduction" not in cleared
    assert reduction_of(cleared) is None


def test_gaps_name_open_items() -> None:
    """
    まだ決まっていない項目だけを, 項目の順に返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert reduction_gaps(PAPERS) == []
    assert gap_items(None) == ["solved", "problems", "data", "use", "check"]
    assert gap_items(SONGS) == ["solved", "data", "use", "check"]
    assert "手元の PC で動く" in reduction_gaps(SONGS)[0]["message"]


def test_gaps_without_learning() -> None:
    """
    機械学習を使わない課題では, データと前処理を求めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    value = {"solved": {"text": "会議室の重なりが無くなる"},
             "problems": [{"kind": WITHOUT_LEARNING,
                           "text": "予約の表で重なりを断る"}]}
    assert gap_items(value) == ["use", "check"]


@pytest.mark.parametrize("value, word", [
    ("文だけ", "solved"),
    ("", "solved"),
    ([], "solved"),
    ({"goal": {"text": "x"}}, "goal"),
    ({"": "メモ"}, "書けません"),
    ({"solved": "文だけ"}, "解決した状態"),
    ({"solved": {"text": 3}}, "解決した状態"),
    ({"data": {"columns": ["a"]}}, "columns"),
    ({"solved": {"conditions": "速い"}}, "守る条件"),
    ({"solved": {"conditions": [{"text": "速い", "fixed": "はい"}]}},
     "fixed"),
    ({"solved": {"conditions": [{"fixed": True}]}}, "text"),
    ({"problems": {"kind": "分類"}}, "何の問題か"),
    ({"problems": [{"text": "関係する / 関係しない"}]}, "kind"),
    ({"problems": [{"kind": WITHOUT_LEARNING}, {"kind": "分類"}]},
     WITHOUT_LEARNING),
    ({"assumed": [{"text": "一から学習する", "item": "model"}]}, "item"),
    ({"assumed": [{"text": "一から学習する", "item": "assumed"}]}, "item"),
])
def test_wrong_shape_is_refused(value, word) -> None:
    """
    形の違う 6 項目は保存も読み込みもせず, 何を直すかを確認が伝え, 後の段階
    に渡す値は止めないことを確かめる関数

    Parameters
    ----------
    value: Any
        形の違う 6 項目
    word: str
        間違いの文に入る言葉

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match=word):
        with_reduction(new_problem("例"), value)
    problem = {**example_problem("解約の引き止め"), "reduction": value}
    with pytest.raises(ValueError, match=word):
        reduction_of(problem)
    found = [item for item in check(problem) if item["id"] == "reduction"]
    assert [item["level"] for item in found] == ["warning"]
    assert word in found[0]["message"]
    assert handoff(problem) == handoff(example_problem("解約の引き止め"))


def test_items_are_six() -> None:
    """
    項目が 6 つで, 画面の名前を持つことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert [item["title"] for item in REDUCTION_ITEMS] == [
        "解決した状態", "何の問題か", "データと前処理", "結果の使い方",
        "確かめ方", "仮に決めたこと"
    ]
