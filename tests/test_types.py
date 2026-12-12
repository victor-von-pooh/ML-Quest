import copy

import pytest

from ml_quest import (
    EXAMPLES, PART_TYPES, active_value, add_part, answer, answer_version,
    apply_type, check, dataset_answer_version, example_problem, get_value,
    merge_part, new_problem, part_problem, part_type, part_types
)
from test_parts import umbrella_problem, weather_problem

# 機械学習を使う見本の問題の名前と, 表せる型
EXAMPLE_TYPES = {
    "総菜を作る量": "forecasting",
    "解約の引き止め": "classification",
    "図形の写真の仕分け (自前の学習)": "classification",
    "クーポンを配る相手 (効果の見積もり)": "uplift",
    "写真の仕分け (既製のモデル)": "ready_classification",
    "商品の写真のグループ分け (既製の埋め込み)": "ready_clustering",
    "似た商品の写真を探す (既製の埋め込み)": "ready_search",
}


def errors_of(problem: dict) -> list[str]:
    """
    確認の error の項目の場所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    keys: list[str]
        error の項目の場所の並び
    """
    # error だけ
    keys = [item["id"] for item in check(problem)
            if item["level"] == "error"]

    return keys


def test_examples_have_types() -> None:
    """
    機械学習を使う見本の問題が全て型の表にあり, 型が無い段として答えから
    その型になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 機械学習を使う見本は全て表にある
    used = [name for name in EXAMPLES
            if active_value(example_problem(name), "ml.use")]
    assert sorted(used) == sorted(EXAMPLE_TYPES)

    # type の無い見本は, 答えが全て同じ型になる
    for name, value in EXAMPLE_TYPES.items():
        state = part_type(example_problem(name), 0)
        assert state["value"] == value, name
        assert state["chosen"] is False
        assert state["changed"] == []


@pytest.mark.parametrize("value", [item["value"] for item in PART_TYPES])
def test_types_pass_check_on_example(value: str) -> None:
    """
    型を, その型の見本の問題に入れても確認に error が出ず, 答えの
    バージョンが替わらないことを確かめる関数

    Parameters
    ----------
    value: str
        型の値

    Returns
    ----------
    None
    """
    # 見本に型を入れる
    for name, expected in EXAMPLE_TYPES.items():
        if expected != value:
            continue
        problem = example_problem(name)
        typed = apply_type(problem, 0, value)
        assert errors_of(typed) == [], name
        assert get_value(typed, "ml.parts.0.type") == value

        # 答えが同じなので, 全ての答えのバージョンは同じ
        assert answer_version(typed) == answer_version(problem)
        assert dataset_answer_version(typed) == dataset_answer_version(
            problem
        )

        # 選んだ型として返す
        state = part_type(typed, 0)
        assert state["value"] == value
        assert state["chosen"] is True
        assert state["changed"] == []


def test_umbrella_parts_take_types() -> None:
    """
    傘の 2 段の問題に, 段ごとの型を入れても確認に error が出ないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 段目は時系列予測, 2 段目はクラス分類
    problem = umbrella_problem()
    assert part_type(problem, 0)["value"] == "forecasting"
    assert part_type(problem, 1)["value"] == "classification"
    typed = apply_type(problem, 0, "forecasting")
    typed = apply_type(typed, 1, "classification")
    assert errors_of(typed) == []
    assert part_type(typed, 1)["keys"][0] == "ml.parts.1.role"


def test_former_part_offers_two_types() -> None:
    """
    後ろに段がある段では, 時系列予測とクラス分類の 2 つだけを選べることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 前の段は 2 つ, 最後の段は全て
    problem = umbrella_problem()
    former = [item["value"] for item in part_types(problem, 0)]
    assert former == ["forecasting", "classification"]
    last = [item["value"] for item in part_types(problem, 1)]
    assert last == [item["value"] for item in PART_TYPES]

    # 前の段で選べない型はエラー
    with pytest.raises(ValueError, match="次の段がある段"):
        apply_type(problem, 0, "uplift")


def test_changing_type_keeps_other_answers() -> None:
    """
    型を変えても, 型が答えを入れない問いの答えを消さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 時系列予測からクラス分類へ
    problem = example_problem("総菜を作る量")
    changed = apply_type(problem, 0, "classification")
    assert get_value(changed, "ml.parts.0.task") == "classification"
    for key in ("ml.parts.0.target.column", "ml.parts.0.horizon",
                "ml.parts.0.time_column", "ml.parts.0.what",
                "action.decision", "ml.parts.0.evaluation.metric"):
        assert get_value(changed, key) == get_value(problem, key), key

    assert part_type(changed, 0)["changed"] == []

    # 時系列予測に戻すと, 型の外の答えはそのままで, 答えも元と同じ
    back = apply_type(changed, 0, "forecasting")
    assert errors_of(back) == []
    assert get_value(back, "ml.parts.0.horizon") == 1
    assert answer_version(back) == answer_version(problem)


def test_changed_answer_marks_type() -> None:
    """
    型を選んだ後に答えを直すと, 型は残り外れた問いが changed に入ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1 件の単位をまとめる期間に直す
    problem = apply_type(example_problem("総菜を作る量"), 0, "forecasting")
    problem = answer(problem, "ml.parts.0.unit", "window")
    state = part_type(problem, 0)
    assert state["value"] == "forecasting"
    assert state["chosen"] is True
    assert state["changed"] == ["ml.parts.0.unit"]


def test_manual_keeps_answers_and_hides_type() -> None:
    """
    型を外すと type が manual になり, 答えは変わらず, 答えが型と同じでも
    型を返さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 見本の答えはクラス分類と同じだが, manual なら型を返さない
    problem = example_problem("解約の引き止め")
    manual = apply_type(problem, 0, None)
    assert get_value(manual, "ml.parts.0.type") == "manual"
    assert answer_version(manual) == answer_version(problem)
    state = part_type(manual, 0)
    assert state == {"value": None, "chosen": False, "manual": True,
                     "keys": [], "changed": []}

    # 知らない型の値も, 答えから型を探さない
    unknown = copy.deepcopy(problem)
    unknown["ml"]["parts"][0]["type"] = "other"
    assert part_type(unknown, 0)["value"] is None


def test_type_before_role() -> None:
    """
    役割にまだ答えていない問題でも, 1 段目に型を選べることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段の無い問題の番号 0
    problem = answer(new_problem("新しい問題"), "ml.use", True)
    assert part_type(problem, 0)["value"] is None
    assert len(part_types(problem, 0)) == len(PART_TYPES)
    typed = apply_type(problem, 0, "uplift")
    assert get_value(typed, "ml.parts.0.role") == "effect"
    assert get_value(typed, "ml.parts.0.autonomous") is False
    assert part_type(typed, 0)["value"] == "uplift"

    # 型を外すだけでも 1 段目ができる
    manual = apply_type(problem, 0, None)
    assert part_type(manual, 0)["manual"] is True

    # 他の番号と知らない型はエラー
    with pytest.raises(ValueError):
        apply_type(problem, 1, "uplift")
    with pytest.raises(ValueError):
        part_type(problem, True)
    with pytest.raises(ValueError):
        part_types(problem, "1 段目")
    with pytest.raises(ValueError, match="型はありません"):
        apply_type(problem, 0, "regression")
    with pytest.raises(ValueError, match="型はありません"):
        apply_type(problem, 0, ["uplift"])  # type: ignore[arg-type]


def test_type_before_ml_use() -> None:
    """
    機械学習を使うと答える前に型を選んでも, 型から外れた問いが出ず,
    元の問題を書き換えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 新しい問題にそのまま型を入れる
    problem = new_problem("新しい問題")
    before = copy.deepcopy(problem)
    typed = apply_type(problem, 0, "classification")
    assert problem == before
    state = part_type(typed, 0)
    assert state["value"] == "classification"
    assert state["changed"] == []


def test_former_flags() -> None:
    """
    前の段に置ける型が, 時系列予測とクラス分類だけであることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # former が真の型
    former = [item["value"] for item in PART_TYPES if item["former"]]
    assert former == ["forecasting", "classification"]


def test_type_survives_parts() -> None:
    """
    段を足しても取り出しても, 段の type が残ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 段が 1 つの問題で型を選んでから段を足す
    problem = apply_type(weather_problem(), 0, "forecasting")
    chained = add_part(problem, "傘")
    assert get_value(chained, "ml.parts.0.type") == "forecasting"
    assert get_value(chained, "ml.parts.1.type") is None

    # 取り出して戻しても残る
    single = part_problem(chained, 0)
    assert get_value(single, "ml.parts.0.type") == "forecasting"
    merged = merge_part(chained, 0, single)
    assert get_value(merged, "ml.parts.0.type") == "forecasting"


def test_shown_texts() -> None:
    """
    カードに出す一覧が, 型が入れる答えごとの短い文であることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 時系列予測とアップリフトモデリング
    types = {item["value"]: item for item in part_types(new_problem("a"), 0)}
    assert types["forecasting"]["shown"] == [
        "役割: 予測する", "1 件の単位: 行", "出力の形: 値",
        "正解の出どころ: データの列", "作り方: 一から学習",
        "正解の種類: 表の列", "問題の種類: 時系列の予測",
    ]
    assert "方策: 使わない" in types["uplift"]["shown"]
    for item in types.values():
        assert len(item["shown"]) == len(item["answers"])
        assert item["description"].endswith("。")
