"""
段に分けた問題で, 表の列に限らず, 表現やモデルや評価器をほかの段から受け取れ
ることを確認するテスト
"""

from typing import Optional

import pytest

from ml_quest import (
    add_part, answer, chain_of, check, dataset_answer_version, describe,
    example_problem, get_value, handoff, new_problem, part_outputs,
    part_problem, project_finding, questions, remove_part, stage_needs
)
from ml_quest.form import OWN
from ml_quest.parts import links_of, part_name
from ml_quest.problem import set_value
from test_form import UNIQUE, shaped_problem
from test_parts import umbrella_problem

FIRST, SECOND = "潜在空間", "読み上げ"
USES = [{"part": FIRST, "gives": "representation", "how": "固定して入力に"}]


def stepped_problem() -> dict:
    """
    合うテンプレートの無い 2 つの段 (音声の潜在空間と, それを使う読み上げ) に分けた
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
    for index in range(2):
        problem = answer(problem, f"ml.parts.{index}.role", OWN)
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


def asked_links(problem: dict) -> list[str]:
    """
    段のつなぎの問いのうち, 流れで聞くものを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    keys: list[str]
        必須か流れで聞く, まだ答えていない問いの識別子
    """
    keys = [item["id"] for item in questions(problem)
            if item["kind"] in ("links", "uses") and not item["answered"]
            and (item["required"] or item["ask"])]

    return keys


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
    全ての段にテンプレートがある問題では, 列のつなぎだけを問う
    """
    assert link_ids(umbrella_problem()) == {"ml.parts.1.from": True}


def test_own_parts_pass_representation() -> None:
    """
    合うテンプレートの無い段は, 前の段の表現を受け取ると答えれば先へ進める
    """
    problem = stepped_problem()
    assert get_value(problem, "ml.parts.0.role") == OWN
    assert link_ids(problem) == {"ml.parts.0.uses": False,
                                 "ml.parts.1.uses": False}
    assert asked_links(problem) == ["ml.parts.1.uses"]

    problem = answer(problem, "ml.parts.1.uses", USES)
    assert asked_links(problem) == [] and errors_of(problem) == []
    assert project_finding(problem, part=1) is None
    lines = describe(problem)
    assert (f"「{SECOND}」の段が受け取るもの: 「{FIRST}」の段の表現 "
            "(固定して入力に)。") in lines

    # 推論の段階が, テンプレートの無い段を見分けて除くための値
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
    テンプレートのある段も, 合うテンプレートの無い段から受け取れる. 学習のコードには入ら
    ないことを伝える
    """
    problem = umbrella_problem()
    problem = add_part(problem, "説明文")
    for name, value in zip(("keeps", "materials", "shapes", "clues"),
                           UNIQUE["文から 3D の形"]):
        problem = answer(problem, f"ml.parts.2.{name}", [value])
    problem = answer(problem, "ml.parts.2.role", OWN)
    assert link_ids(problem) == {
        "ml.parts.0.uses": False, "ml.parts.1.from": False,
        "ml.parts.1.uses": False, "ml.parts.2.uses": False
    }
    # 列をつないだ段には聞かない
    assert asked_links(problem) == ["ml.parts.2.uses"]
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
    傘の問題に 3 段目を足し, 列のつなぎに答えた後で合うテンプレートの無い段に決めた
    問題の設定を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict
        必須の問いに答えた問題の設定 (3 段目の受け取るものは空)
    """
    # 画面の問いの並びは, 段の名前, つなぎ, 部品の順
    problem = add_part(umbrella_problem(), "説明文")
    problem = answer(problem, "ml.parts.2.from", [
        {"part": "傘", "output": "傘", "column": "傘"}
    ])
    for name, value in zip(("keeps", "materials", "shapes", "clues"),
                           UNIQUE["文から 3D の形"]):
        problem = answer(problem, f"ml.parts.2.{name}", [value])
    problem = answer(problem, "ml.parts.2.role", OWN)
    problem = answer(problem, "action.part", "説明文")
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"] and (
            item["kind"] == "text"
        ):
            problem = answer(problem, item["id"], "試しの答え")

    return problem


def test_columns_answered_first_do_not_block() -> None:
    """
    列のつなぎに先に答えた段が合うテンプレートの無い段に決まっても, 先へ進める.
    つなぎの答えは消さず, 要約と受け渡しには出さない
    """
    problem = last_own_problem()
    assert errors_of(problem) == []
    assert asked_links(problem) == ["ml.parts.2.uses"]
    problem = answer(problem, "ml.parts.2.uses",
                     [{"part": "傘", "gives": "output"}])
    assert errors_of(problem) == []
    assert get_value(problem, "ml.parts.2.from")
    assert chain_of(problem)["parts"][2]["inputs"] == []
    assert not any("「説明文」の段の入力" in line
                   for line in describe(problem))


def test_own_part_has_no_output_columns() -> None:
    """
    テンプレートのある段を合うテンプレートの無い段に替えると出力の列は無くなり, 後ろの段の
    つなぎは読まずに, 受け取るもので答える. テンプレートに戻せばつなぎも戻る
    """
    original = umbrella_problem()
    problem = answer(original, "ml.parts.0.role", OWN)
    assert part_outputs(problem, 0) == []
    assert "ml.parts.1.from" not in link_ids(problem)
    assert asked_links(problem) == ["ml.parts.1.uses"]
    assert not {"ml.parts.1.from", "ml.parts.0.role"} & set(
        errors_of(problem)
    )
    assert links_of(problem, 1, "from") == []
    kept = answer(problem, "ml.parts.0.keeps", ["representation"])
    assert chain_of(kept)["parts"][1]["inputs"] == []

    # テンプレートに戻せば元の答えに戻る
    back = answer(problem, "ml.parts.0.role", "predict")
    assert part_outputs(back, 0) == part_outputs(original, 0)
    assert links_of(back, 1, "from") == links_of(original, 1, "from") != []


def test_link_to_own_part_is_not_an_answer() -> None:
    """
    3 段目が 1 段目だけにつないでいるとき, 1 段目を合うテンプレートの無い段に替えると,
    読まないつなぎを答えに数えずに聞き直す. テンプレートに戻せば元の答えに戻る
    """
    original = add_part(umbrella_problem(), "次")
    original = answer(original, "ml.parts.2.role", "predict")
    original = answer(original, "ml.parts.2.from", [
        {"part": "天気", "output": "降水量", "column": "降水量"}
    ])
    assert "ml.parts.2.from" not in asked_links(original)
    problem = answer(original, "ml.parts.0.role", OWN)
    links = {item["id"]: item for item in questions(problem)}[
        "ml.parts.2.from"
    ]
    assert (links["value"], links["answered"]) == (None, False)
    assert {"ml.parts.2.from", "ml.parts.2.uses"} <= set(
        asked_links(problem)
    )
    assert answer(problem, "ml.parts.0.role", "predict") == original


def test_part_after_columnless_part_asks_uses() -> None:
    """
    表の列を予測しない段の後ろの段は, テンプレートを決める前から, テンプレートのある段に
    決めても合うテンプレートの無い段に決めても, つなげる列の無いつなぎでなく受け取る
    ものを聞き, 答えれば error が残らない (何かを決める課題では, 効果の
    見積もりは最後の段にしか置けないので, 作る課題で確認する)
    """
    problem = add_part(answer(
        example_problem("クーポンを配る相手 (効果の見積もり)"),
        "issue.kind", "build"
    ), "配る文面")
    keys = {"ml.parts.0.role", "ml.parts.1.from", "ml.parts.1.uses"}
    use = [{"part": part_name(problem, 0), "gives": "output"}]
    for role in (None, "predict", "generate", OWN):
        decided = answer(problem, "ml.parts.1.role", role)
        assert asked_links(decided) == ["ml.parts.1.uses"]
        assert not keys & set(errors_of(decided))
        used = answer(decided, "ml.parts.1.uses", use)
        assert asked_links(used) == []
        assert not keys & set(errors_of(used))


def test_summary_names_the_part_of_every_part_text() -> None:
    """
    段ごとの答えがたまたま同じでも, 要約の文に段の名前を付ける. 課題に 1 つ
    の答えは, 段の名前を付けずに 1 回だけ頭に出す
    """
    problem = answer(stepped_problem(), "ml.assumptions",
                     ["話者は 10 人以上"])
    lines = describe(problem)
    head = lines[:next(place for place, line in enumerate(lines)
                       if line.startswith("段: "))]
    assert sum("話者は 10 人以上" in line for line in lines) == 1
    assert any("話者は 10 人以上" in line for line in head)
    assert not any(line.startswith(("学習のコード", "比べる相手"))
                   for line in head)
    for name in (FIRST, SECOND):
        assert any(line.startswith(f"「{name}」の段: 学習のコード")
                   for line in lines)


def test_summary_says_once_that_ml_is_not_used() -> None:
    """
    機械学習を使わないと決めた課題では, そのことを段ごとに繰り返さない
    """
    problem = answer(umbrella_problem(), "ml.use", False)
    lines = [line for line in describe(problem)
             if "機械学習は使わない" in line]
    assert len(lines) == 1 and "の段" not in lines[0]


@pytest.mark.parametrize("empty", [0, 1])
def test_empty_part_does_not_stop_summary(empty: int) -> None:
    """
    手で書いた段の中身が空でも, 要約の文を作れる
    """
    problem = umbrella_problem()
    problem["ml"]["parts"][empty] = None
    assert describe(problem)


def test_guard_is_told_only_for_last_part() -> None:
    """
    ガードレール指標を推論の段階で数えないことは, 最終の答えを出す段の答え
    から決まるので, 途中の段の文には出さない
    """
    problem = add_part(
        example_problem("クーポンを配る相手 (効果の見積もり)"), "配る文面"
    )
    note = "ガードレール指標は推論の段階では数えません。"
    assert not any(note in line for line in describe(problem, 0))


@pytest.mark.parametrize("role, kind, autonomous", [
    ("generate", None, None), ("act", None, None), ("effect", None, True),
    ("predict", "text", None), ("predict", "mask", None),
])
def test_part_without_column_inputs_asks_uses(
    role: str, kind: Optional[str], autonomous: Optional[bool]
) -> None:
    """
    前の段が表の列を予測しても, 表の列を入力にしないテンプレートの段では, 列の
    つなぎを聞かずに, 受け取るものを聞く. 残っている列のつなぎは読まず,
    表の列を入力にするテンプレートに戻せば戻る
    """
    problem = umbrella_problem()
    part = problem["ml"]["parts"][1]
    links = part["from"]
    assert links
    problem["ml"]["parts"][1] = {"id": "傘", "role": role, "from": links}
    if kind is not None:
        set_value(problem, "ml.parts.1.target.kind", kind)
    if autonomous is not None:
        set_value(problem, "ml.parts.1.autonomous", autonomous)
    assert asked_links(problem) == ["ml.parts.1.uses"]
    assert "ml.parts.1.from" not in link_ids(problem)
    assert "ml.parts.1.from" not in errors_of(problem)
    assert links_of(problem, 1, "from") == []

    # 人が決める効果の見積もりは記録の表で学ぶので, 列のつなぎを読む
    if autonomous:
        set_value(problem, "ml.parts.1.autonomous", False)
        assert links_of(problem, 1, "from") == links

    # 表の列を入力にするテンプレートに戻した段
    problem["ml"]["parts"][1] = part
    assert links_of(problem, 1, "from") == links


def test_unread_uses_are_told_after_template() -> None:
    """
    受け取るものを学習のコードが読まないことは, テンプレートのある段に決まってから
    伝える
    """
    problem = add_part(
        example_problem("クーポンを配る相手 (効果の見積もり)"), "配る文面"
    )
    problem = answer(problem, "ml.parts.1.uses",
                     [{"part": part_name(problem, 0), "gives": "output"}])
    for role, told in ((None, 0), ("predict", 1), (OWN, 0)):
        found = [item for item in check(answer(problem, "ml.parts.1.role",
                                               role))
                 if item["id"] == "ml.parts.1.uses"]
        assert [item["level"] for item in found] == ["info"] * told


def test_undecided_part_does_not_ask_empty_links() -> None:
    """
    前の段の出力の列がまだ決まらないうちは, 足した段のテンプレートを決めるまで,
    選べる列の無いつなぎを問わない
    """
    problem = answer(new_problem("試し"), "issue.kind", "decide")
    problem = answer(problem, "ml.use", True)
    problem = add_part(answer(problem, "ml.parts.0.role", "predict"), "次")
    assert link_ids(problem) == {}
    longer = answer(add_part(problem, "その次"), "ml.parts.1.role", "predict")
    assert link_ids(longer) == {}
    longer = answer(longer, "ml.parts.2.role", "predict")
    assert link_ids(longer) == {"ml.parts.1.from": True,
                                "ml.parts.2.from": True}


def test_column_link_is_asked_in_free_problem() -> None:
    """
    何でも渡せる問題でも, つなげる列のある段にはつなぎを流れで聞く
    """
    problem = answer(last_own_problem(), "ml.parts.1.from", None)
    assert asked_links(problem) == ["ml.parts.1.from", "ml.parts.1.uses",
                                    "ml.parts.2.uses"]


def test_linked_part_is_still_checked() -> None:
    """
    ほかの段が受け取る先に選んだ段も, 列をつないでいれば列の確認を続ける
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


def test_used_part_is_not_told() -> None:
    """
    テンプレートのある段の作ったものを, 合うテンプレートの無い段が受け取れば, 出力の列に
    つないでいないことも役割も伝えない. 列を予測しない段でも同じ
    """
    problem = answer(last_own_problem(), "ml.parts.2.uses",
                     [{"part": "傘", "gives": "output"}])
    keys = [item["id"] for item in check(problem)
            if item["level"] in ("error", "warning")]
    assert not {"ml.parts.1.role", "ml.parts.1.target",
                "ml.parts.2.uses", "ml.parts.3.uses"} & set(keys)

    # 効果の見積もりは出力の列を持たない
    problem = answer(problem, "ml.parts.1.from", None)
    for key, value in {"role": "effect", "output": "effect"}.items():
        set_value(problem, f"ml.parts.1.{key}", value)
    set_value(problem, "ml.parts.1.target", {"source": "intervention"})
    found = [item["message"] for item in check(problem)]
    assert not any("前の段に置けるのは" in text for text in found)
    assert not any("「傘」の段で作ったもの" in text for text in found)
    problem = answer(problem, "ml.parts.2.uses", None)
    found = [item["message"] for item in check(problem)]
    assert any("「傘」の段で作ったもの" in text for text in found)


def test_part_that_only_gives_is_allowed() -> None:
    """
    何も受け取らずに渡すだけの段 (教師を作る段など) を 2 段目に置ける
    """
    problem = answer(add_part(last_own_problem(), "まとめ"),
                     "ml.parts.3.uses", [{"part": "説明文", "gives": "model"}])
    assert "ml.parts.2.uses" not in errors_of(problem)
    assert not any("「説明文」の段で作ったもの" in item["message"]
                   for item in check(problem))


def test_own_words_are_inlined() -> None:
    """
    自分の言葉で書いた受け取るものは, 末尾の「。」を外して要約に入れ, 名前の
    前後の空白は受け渡しで除く
    """
    problem = stepped_problem()
    set_value(problem, "ml.parts.1.uses",
              [{"part": f" {FIRST} ", "gives": "話者ごとの統計量。",
                "how": "正規化に使う。"}])
    assert any("話者ごとの統計量 (正規化に使う)" in line
               for line in describe(problem))
    assert chain_of(problem)["parts"][1]["uses"][0]["part"] == FIRST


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
