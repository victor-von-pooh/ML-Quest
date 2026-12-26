"""
段に分けた問題で, 表の列に限らず, 表現やモデルや評価器をほかの段から受け取れ
ることを確認するテスト
"""

import pytest

from ml_quest import (
    add_part, answer, chain_of, check, dataset_answer_version, describe,
    get_value, handoff, part_outputs, part_problem, project_finding,
    questions, remove_part, stage_needs
)
from ml_quest.form import OWN
from ml_quest.problem import set_value
from test_form import UNIQUE, shaped_problem
from test_parts import umbrella_problem

FIRST, SECOND = "潜在空間", "読み上げ"
USES = [{"part": FIRST, "gives": "representation", "how": "固定して入力に"}]


def stepped_problem() -> dict:
    """
    合う雛形の無い 2 つの段 (音声の潜在空間と, それを使う読み上げ) に分けた
    問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        段のつなぎの他は必須の問いに答えた問題の設定
    """
    problem = shaped_problem(*UNIQUE["音声の潜在空間"])
    problem = answer(add_part(problem, SECOND), "ml.parts.0.id", FIRST)
    second = {"keeps": ["model"], "materials": ["text"],
              "shapes": ["tokens"], "clues": ["self", "teacher"]}
    for name, value in second.items():
        problem = answer(problem, f"ml.parts.1.{name}", value)
    problem = answer(problem, "action.part", SECOND)
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"] and (
            item["kind"] == "text"
        ):
            problem = answer(problem, item["id"], "試しの答え")

    return problem


def link_ids(problem: dict) -> dict:
    """
    段のつなぎの問いの, 識別子から必須かを引く辞書を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    required: dict
        識別子から必須か
    """
    required = {item["id"]: item["required"] for item in questions(problem)
                if item["kind"] in ("links", "uses")}

    return required


def errors_of(problem: dict) -> list[str]:
    """
    確認の error の場所を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    keys: list[str]
        error の場所の並び
    """
    keys = [item["id"] for item in check(problem)
            if item["level"] == "error"]

    return keys


def test_columns_only_problem_is_unchanged() -> None:
    """
    全ての段に雛形がある問題では, 列のつなぎだけを問う
    """
    assert link_ids(umbrella_problem()) == {"ml.parts.1.from": True}


def test_own_parts_pass_representation() -> None:
    """
    合う雛形の無い段は, 前の段の表現を受け取ると答えれば先へ進める
    """
    problem = stepped_problem()
    assert get_value(problem, "ml.parts.0.role") == OWN
    assert link_ids(problem) == {"ml.parts.0.uses": False,
                                 "ml.parts.1.uses": True}
    assert errors_of(problem) == ["ml.parts.1.uses"]

    problem = answer(problem, "ml.parts.1.uses", USES)
    assert errors_of(problem) == []
    assert project_finding(problem, part=1) is None
    lines = describe(problem)
    assert (f"「{SECOND}」の段が受け取るもの: 「{FIRST}」の段の表現 "
            "(固定して入力に)。") in lines

    # 推論の段階は, 雛形の無い段を除いて見分けられる
    chain = chain_of(problem)
    assert [item["own"] for item in chain["parts"]] == [True, True]
    assert chain["parts"][1]["uses"] == USES
    assert handoff(problem, 1)["form"]["own"] is True
    assert not any(item["needed"]
                   for item in stage_needs(problem, 0).values())


def test_later_part_can_be_used() -> None:
    """
    後ろの段の評価器を受け取って学び直す輪も書ける. 自分の段は選べない
    """
    problem = answer(stepped_problem(), "ml.parts.1.uses", USES)
    problem = answer(problem, "ml.parts.0.uses",
                     [{"part": SECOND, "gives": "評価器や報酬"}])
    assert get_value(problem, "ml.parts.0.uses") == [
        {"part": SECOND, "gives": "judge"}
    ]
    assert errors_of(problem) == []
    with pytest.raises(ValueError, match="ほかの段にありません"):
        answer(problem, "ml.parts.0.uses", [{"part": FIRST,
                                             "gives": "model"}])


def test_template_part_can_use_own_part() -> None:
    """
    雛形のある段も, 合う雛形の無い段から受け取れる. 学習のコードには入ら
    ないことを伝える
    """
    problem = umbrella_problem()
    problem = add_part(problem, "説明文")
    for name, value in zip(("keeps", "materials", "shapes", "clues"),
                           UNIQUE["文から建物の図面"]):
        problem = answer(problem, f"ml.parts.2.{name}", [value])
    assert link_ids(problem) == {
        "ml.parts.0.uses": False, "ml.parts.1.from": True,
        "ml.parts.1.uses": False, "ml.parts.2.uses": True
    }
    problem = answer(problem, "ml.parts.1.uses",
                     [{"part": "説明文", "gives": "data"}])
    found = [item for item in check(problem)
             if item["id"] == "ml.parts.1.uses"]
    assert [item["level"] for item in found] == ["info"]


def test_names_follow_rename_and_removal() -> None:
    """
    段の名前を替えると受け取る先も替わり, 段を消すと受け取るものも消える
    """
    problem = answer(stepped_problem(), "ml.parts.1.uses", USES)
    renamed = answer(problem, "ml.parts.0.id", "表現")
    assert get_value(renamed, "ml.parts.1.uses")[0]["part"] == "表現"
    assert "uses" not in remove_part(problem, 0)["ml"]["parts"][0]
    assert "uses" not in part_problem(problem, 1)["ml"]["parts"][0]


def test_uses_do_not_change_dataset_version() -> None:
    """
    ほかの段から受け取るものを足しても, 作ったデータセットは古くならない
    """
    problem = umbrella_problem()
    changed = umbrella_problem()
    set_value(changed, "ml.parts.1.uses",
              [{"part": "天気", "gives": "model"}])
    assert dataset_answer_version(changed) == dataset_answer_version(problem)


@pytest.mark.parametrize("value", ["潜在空間", [{"part": FIRST}],
                                   [{"gives": "model"}], [None]])
def test_broken_uses_are_refused(value: object) -> None:
    """
    形の崩れた答えは断り, 手で書いたファイルでは error にする
    """
    problem = stepped_problem()
    with pytest.raises(ValueError):
        answer(problem, "ml.parts.1.uses", value)
    set_value(problem, "ml.parts.1.uses", value)
    assert "ml.parts.1.uses" in errors_of(problem)


def test_unknown_part_is_an_error() -> None:
    """
    手で書いた段の名前の書き間違いは error にする
    """
    problem = stepped_problem()
    set_value(problem, "ml.parts.1.uses",
              [{"part": "無い段", "gives": "model"}])
    assert errors_of(problem) == ["ml.parts.1.uses"]


def last_own_problem() -> dict:
    """
    傘の問題の後ろに, 列のつなぎに先に答えてから, 合う雛形の無い段に
    決まった段を足した問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        3 段目の受け取るもの (uses) の他は必須の問いに答えた問題の設定
    """
    # 画面の問いの並びは, 段の名前, つなぎ, 部品の順
    problem = add_part(umbrella_problem(), "説明文")
    problem = answer(problem, "ml.parts.2.from", [
        {"part": "傘", "output": "傘", "column": "傘"}
    ])
    for name, value in zip(("keeps", "materials", "shapes", "clues"),
                           UNIQUE["文から建物の図面"]):
        problem = answer(problem, f"ml.parts.2.{name}", [value])
    problem = answer(problem, "action.part", "説明文")
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"] and (
            item["kind"] == "text"
        ):
            problem = answer(problem, item["id"], "試しの答え")

    return problem


def test_columns_answered_first_do_not_block() -> None:
    """
    列のつなぎに先に答えた段が合う雛形の無い段に決まっても, 受け取るものに
    答えれば先へ進める. つなぎの答えは消さず, 要約と受け渡しには出さない
    """
    problem = last_own_problem()
    assert errors_of(problem) == ["ml.parts.2.uses"]
    problem = answer(problem, "ml.parts.2.uses",
                     [{"part": "傘", "gives": "output"}])
    assert errors_of(problem) == []
    assert get_value(problem, "ml.parts.2.from")
    assert chain_of(problem)["parts"][2]["inputs"] == []
    assert not any("「説明文」の段の入力" in line
                   for line in describe(problem))


def test_own_part_has_no_output_columns() -> None:
    """
    雛形のある段を合う雛形の無い段に替えると出力の列は無くなり, 後ろの段の
    合わなくなったつなぎは直せるように問い続ける
    """
    original = umbrella_problem()
    problem = answer(original, "ml.parts.0.role", OWN)
    assert part_outputs(problem, 0) == []
    assert link_ids(problem)["ml.parts.1.from"] is True
    assert "ml.parts.1.from" in errors_of(problem)

    # つなぎを消せば, 受け取るもので答える
    problem = answer(problem, "ml.parts.1.from", None)
    assert link_ids(problem) == {"ml.parts.0.uses": False,
                                 "ml.parts.1.uses": True}

    # 雛形に戻せば元の答えに戻る
    back = answer(answer(original, "ml.parts.0.role", OWN),
                  "ml.parts.0.role", "predict")
    assert part_outputs(back, 0) == part_outputs(original, 0)


def test_linked_part_is_still_checked() -> None:
    """
    ほかの段が受け取るもので使う段も, 列をつないでいれば列の確認を続ける
    """
    problem = umbrella_problem()
    set_value(problem, "ml.parts.0.horizon_mode", "range")
    before = errors_of(problem)
    set_value(problem, "ml.parts.1.uses",
              [{"part": "天気", "gives": "model"}])
    assert "ml.parts.0.horizon_mode" in before
    assert errors_of(problem) == before


def test_unused_part_is_told() -> None:
    """
    作ったものをどの段も受け取っていない段は warning で伝える
    """
    problem = answer(add_part(last_own_problem(), "仕上げ"),
                     "ml.parts.2.uses", [{"part": "傘", "gives": "output"}])
    found = [item for item in check(problem)
             if "「説明文」の段で作ったもの" in item["message"]]
    assert [item["level"] for item in found] == ["warning"]


def test_part_name_spaces_are_unified() -> None:
    """
    全角の空白を含む名前で足した段も, 受け取る先に選べる
    """
    problem = add_part(stepped_problem(), "音声　合成 の段")
    problem = answer(problem, "ml.parts.0.uses", [
        {"part": link_parts(problem, 0)[-1], "gives": "judge"}
    ])
    assert get_value(problem, "ml.parts.0.uses")[0]["part"] == (
        "音声 合成 の段"
    )


def link_parts(problem: dict, index: int) -> list[str]:
    """
    受け取るものの問いに出る, 選べる段の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    index: int
        段の番号

    Returns
    ----------
    names: list[str]
        段の名前の並び
    """
    names = next(item["parts"] for item in questions(problem)
                 if item["id"] == f"ml.parts.{index}.uses")

    return names


def test_uses_stay_after_other_answers() -> None:
    """
    同じ段のほかの問いに答えても, 受け取るものは残る
    """
    problem = answer(stepped_problem(), "ml.parts.1.uses", USES)
    problem = answer(problem, "ml.parts.1.baseline", "前の手法")
    assert get_value(problem, "ml.parts.1.uses") == USES


@pytest.mark.parametrize("name", ["from", "uses"])
@pytest.mark.parametrize("value", [5, True, "天気", [None]])
def test_broken_links_do_not_crash(name: str, value: object) -> None:
    """
    手で崩したつなぎがあっても, 段の名前の変更と要約はエラーにならない
    """
    problem = umbrella_problem()
    set_value(problem, f"ml.parts.1.{name}", value)
    renamed = answer(problem, "ml.parts.0.id", "空模様")
    assert describe(renamed)
    assert f"ml.parts.1.{name}" in errors_of(problem)


def test_empty_gives_is_an_error() -> None:
    """
    手で書いた受け取るものが空なら error にする
    """
    problem = stepped_problem()
    set_value(problem, "ml.parts.1.uses", [{"part": FIRST, "gives": " "}])
    assert errors_of(problem) == ["ml.parts.1.uses"]
