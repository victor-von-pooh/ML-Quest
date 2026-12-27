"""
課題の形の答えから, 学習のコードを書き出せるか, 何が足りないかを正しく返す
ことを確認するテスト
"""

import copy
import re
from itertools import combinations, product
from pathlib import Path
from typing import Any, Optional

import pytest

from ml_quest import (
    EXAMPLES, answer, check, describe, example_problem, form_support,
    get_value, part_problem
)
from ml_quest import support as support_module
from ml_quest.form import AXES, AXIS_CHOICES, BUILDS, OWN, TEMPLATES
from ml_quest.problem import set_value
from ml_quest.questions import PART
from ml_quest.support import LEARNED_NAMES, LIMITS, SINGLE_ROWS
from test_form import PLAIN, ROLE, UNIQUE, shaped_problem
from test_parts import umbrella_problem

# 使えるかの 4 つの値
STATES = {"used", "apart", "absent", "own_words"}

# 答えを事実と違うものに変えるように勧める文に出る言い方
ADVICE = ("変え", "替え", "直すと", "外す", "外せ", "減ら", "代わり", "選び直")

# 画面の文に出さない, 作り方の名前
INNER = ("skeleton", "assembly", "uncovered", "column", "None", "own")


def formed_problem(
    keeps: list, materials: Optional[list], shapes: list, clues: list,
    **others: Any
) -> dict:
    """
    課題の形の答えを, 問いの順をたどらずにそのまま入れた問題の設定を作る関数

    Parameters
    ----------
    keeps: list
        手元に残したいもの
    materials: Optional[list]
        材料 (None は答えない)
    shapes: list
        出すものの形
    clues: list
        手がかり
    **others: Any
        段の中のほかの答え (role, traits など)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    part = {"keeps": keeps, "materials": materials, "shapes": shapes,
            "clues": clues, **others}
    problem = {"format_version": 3, "name": "試し",
               "ml": {"use": True, "parts": [
                   {key: value for key, value in part.items()
                    if value is not None}
               ]}}

    return problem


def states(support: dict) -> dict:
    """
    答えた値から, 使えるかを引く辞書を作る関数

    Parameters
    ----------
    support: dict
        form_support の結果

    Returns
    ----------
    found: dict
        部品の名前と値の組から state
    """
    found = {(item["axis"], item["value"]): item["state"]
             for item in support["values"]}

    return found


def assert_sound(support: Optional[dict], problem: dict) -> None:
    """
    どの答えでも守る, 返す形と文の決まりを確認する関数

    Parameters
    ----------
    support: Optional[dict]
        form_support の結果
    problem: dict
        問題の設定 (失敗したときに見せるもの)

    Returns
    ----------
    None
    """
    assert support is not None, problem
    assert list(support) == ["status", "templates", "values", "needs",
                             "stages", "text", "next"], problem
    status = support["status"]
    assert status in ("ready", "partial", "untrained", "missing"), problem
    assert bool(support["templates"]) == (status in ("ready", "partial"))
    unused = [item["unused"] for item in support["templates"]]
    assert all(unused) or status == "ready", problem
    found = set(states(support).values())
    assert found <= STATES, problem
    if status == "ready":
        assert not any(unused) and found == {"used"}, problem
    if status in ("missing", "untrained"):
        assert "used" not in found, problem
    assert 1 <= support["text"].count("。") <= 7, problem
    assert support["next"], problem
    for text in (support["text"], *support["next"]):
        assert text.endswith("。") and "、、" not in text, text
        # 「」の中は, 選択肢の言葉
        plain = re.sub(r"「[^」]*」", "", text)
        assert not [word for word in (*ADVICE, *INNER) if word in plain], text


def test_every_template_is_ready() -> None:
    """
    雛形の表の行から作れる組は, どれも書き出せると答える
    """
    for row in TEMPLATES:
        for keep, material, shape, clue in product(
            row["keeps"], row["materials"] or (None,), row["shapes"],
            row["clues"]
        ):
            problem = formed_problem([keep], material and [material],
                                     [shape], [clue])
            support = form_support(problem)
            assert_sound(support, problem)
            assert support["status"] == "ready", problem
            assert (row["role"], row["kind"]) in [
                (item["role"], item["kind"]) for item in support["templates"]
            ], problem


@pytest.mark.parametrize("case", PLAIN)
def test_plain_answers_are_ready(case: tuple) -> None:
    """
    画面と同じ順に答えたときも, 書き出せると答え, 次は残りの問いに進む
    """
    *values, role, kind = case
    support = form_support(shaped_problem(*values))
    assert support["status"] == "ready"
    assert (role, kind) in [(item["role"], item["kind"])
                            for item in support["templates"]]

    # データの中身を見て書き出す雛形では, データも要ると伝える
    needs_data = kind in ("text", "segments", "audio", "array")
    assert support["next"][-1] == (
        ("データを入れて、" if needs_data else "")
        + "残りの問いに答えると、学習のコードを書き出せます。"
    )


def test_any_answers_have_a_reply() -> None:
    """
    どの値の組でも例外を出さずに答え, 答えを変えるようには勧めない (値を
    1 つずつと 2 つずつ, 合う組に入れ替えて, 全て試す)
    """
    base = {"keeps": ["answers"], "materials": ["table"],
            "shapes": ["class"], "clues": ["labels"]}
    values = [(axis, choice["value"])
              for axis, choices in AXIS_CHOICES.items() for choice in choices]
    values += [("builds", choice["value"]) for choice in BUILDS]
    values += [(axis, "自分の言葉") for axis in (*AXES, "traits")]
    for size in (1, 2):
        for chosen in combinations(values, size):
            answers = {}
            for axis, value in chosen:
                answers.setdefault(axis, []).append(value)
            for role in (None, OWN):
                problem = formed_problem(**{**base, **answers}, role=role)
                assert_sound(form_support(problem), problem)


def test_waits_for_three_answers() -> None:
    """
    手元に残したいもの, 出すものの形, 手がかりの 3 つに答えるまでと, 機械
    学習を使わない問題では何も返さない. 材料は答えなくてもよい
    """
    full = ("answers", "table", "class", "labels")
    for index in (0, 2, 3):
        values = [None if place == index else value
                  for place, value in enumerate(full)]
        assert form_support(shaped_problem(*values)) is None
    assert form_support(shaped_problem("answers", None, "class", "labels"))
    unused = answer(shaped_problem(*full), "ml.use", False)
    assert form_support(unused) is None


@pytest.mark.parametrize("name", EXAMPLES)
def test_role_only_problem_waits(name: str) -> None:
    """
    役割だけに答えた前からの問題では, 何も返さない
    """
    problem = example_problem(name)
    parts = problem.get("ml", {}).get("parts") or [{}]
    for index in range(len(parts)):
        assert form_support(part_problem(problem, index)) is None


def test_chained_problem_needs_a_stage() -> None:
    """
    段に分けた問題は, 段を取り出してから渡す
    """
    problem = umbrella_problem()
    for axis, value in zip(AXES, UNIQUE["音声の潜在空間"]):
        problem = answer(problem, f"ml.parts.1.{axis}", [value])
    with pytest.raises(ValueError, match="段に分けて"):
        form_support(problem)
    assert form_support(part_problem(problem, 0)) is None
    assert form_support(part_problem(problem, 1))["status"] == "missing"


def test_reads_no_data_and_keeps_problem(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データのファイルを開かず, 渡した問題の設定を変えない
    """
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("ファイルを開いた")

    problem = shaped_problem(*UNIQUE["写真から深度"])
    set_value(problem, "data.source", "/nowhere/photos")
    set_value(problem, "data.loader", "image_folder")
    before = copy.deepcopy(problem)
    monkeypatch.setattr("builtins.open", refuse)
    monkeypatch.setattr(Path, "open", refuse)
    monkeypatch.setattr(Path, "exists", refuse)
    assert form_support(problem)["status"] == "missing"
    assert problem == before


def test_absent_and_apart_are_told_apart() -> None:
    """
    まだ無い部品と, 組み合わせてはまだ使えない部品を, 値でも文でも分ける
    """
    absent = form_support(shaped_problem("solution", "graph", "order",
                                         "reward"))
    assert states(absent)["materials", "graph"] == "absent"
    assert states(absent)["shapes", "order"] == "apart"
    assert absent["text"] == (
        "この課題に使える雛形は、まだありません。材料の「グラフ」に対応する"
        "雛形は、まだ 1 つもありません。"
    )

    # 2 つ以上のときは, 全てに対応する 1 つの雛形が無いとは読めない文
    both = form_support(shaped_problem("solution", "graph", "drawing",
                                       "reward"))
    assert "材料の「グラフ」、出すものの形の「図面や CAD の操作列」は、どれも"\
        "対応する雛形がまだありません。" in both["text"]

    apart = form_support(shaped_problem("answers", "image", "map", "labels"))
    assert set(states(apart).values()) == {"apart"}
    assert apart["text"] == (
        "この課題に使える雛形は、まだありません。足りないのは、「画像」を"
        "受け取り、「位置ごとの値」を出す雛形です。答えを 1 つずつ見れば"
        "使える雛形がありますが、この組み合わせで使える雛形は、まだありま"
        "せん。"
    )


def test_material_is_not_talked_away() -> None:
    """
    材料を表に変えれば雛形が出る課題でも, 事実と違う答えは勧めない
    """
    support = form_support(shaped_problem("answers", "model", "order",
                                          "labels"))
    assert support["status"] == "missing"
    texts = support["text"] + "".join(support["next"])
    assert "学習済みのモデル" in texts and "「表」" not in texts


def test_near_template_tells_what_is_left() -> None:
    """
    近い雛形があれば, どれから始められて, 何を使わないかを返す
    """
    problem = shaped_problem("model", "image", "three_d", "formula")
    support = form_support(problem)
    assert support["status"] == "partial"
    assert support["templates"] == [{
        "role": "predict", "role_name": "予測する", "kind": "point_cloud",
        "unused": {"clues": ["formula"]}
    }]
    assert states(support)["clues", "formula"] == "absent"
    assert states(support)["shapes", "three_d"] == "used"
    assert "点群の予測" in support["text"]
    assert "「数式や観測の仕組み」に対応する雛形は、まだ 1 つもありません"\
        in support["text"]
    assert "点群だけです" in support["text"]


def test_partial_always_tells_why() -> None:
    """
    近い雛形があるときは, 使わない答えを必ず文で伝える. 「どちらか 1 つだけ
    なら使えます」は, 片方だけにすると残りの答えを減らさずに使えるときだけ
    """
    names = {(axis, choice["value"]): choice["label"].split(" (")[0]
             for axis, choices in AXIS_CHOICES.items() for choice in choices}
    axes = [[choice["value"] for choice in AXIS_CHOICES[axis]]
            for axis in AXES]
    # 全ての組は多いので, 間を飛ばして試す
    for values in list(product(*axes))[::7]:
        support = form_support(formed_problem(*([value] for value in values)))
        if support["status"] != "partial":
            continue
        for item in support["templates"]:
            for axis, unused in item["unused"].items():
                assert all(
                    f"「{names[axis, value]}」" in support["text"]
                    or value == "unlearned" for value in unused
                ), values

    # 「分かったこと」だけにすると「正解がある」が使えなくなるので, 選べる
    # とは言わない
    kept = form_support(formed_problem(["answers", "finding"], ["table"],
                                       ["value"], ["labels"]))
    assert "どちらか 1 つだけなら" not in kept["text"]
    assert "「分かったこと」を使う雛形はありますが" in kept["text"]


def test_ties_are_not_narrowed() -> None:
    """
    同じだけ近い雛形が 2 つあれば, 1 つに絞らない. どちらかしか使わない
    材料は, 両方とも使えるとは言わない
    """
    problem = formed_problem(["answers"], ["image", "text"], ["class"],
                             ["labels"])
    support = form_support(problem)
    assert support["status"] == "partial"
    assert sorted(item["unused"]["materials"][0]
                  for item in support["templates"]) == ["image", "text"]
    assert states(support)["materials", "image"] == "apart"
    assert states(support)["materials", "text"] == "apart"
    assert "材料の「画像」「テキスト」は、どちらか 1 つだけなら使えます。"\
        "一緒に使うことは、まだできません。" in support["text"]
    assert "この組み合わせではまだ使えません" not in support["text"]


@pytest.mark.parametrize("materials, shapes, clue", [
    (["table"], ["class", "value"], "labels"),
    (["image"], ["class", "located"], "labels"),
    (["image"], ["class", "dense"], "labels"),
    (["series"], ["series", "distribution"], "self"),
])
def test_two_outputs_are_not_ready(
    materials: list, shapes: list, clue: str
) -> None:
    """
    書き出す学習のコードが学ぶ出力は 1 つなので, 別の出力になる形を 2 つ
    選んだ課題は, 同じ役割の雛形が両方を受けても, 書き出せるとは言わない
    """
    support = form_support(formed_problem(["answers"], materials, shapes,
                                          [clue]))
    assert support["status"] == "partial"
    assert "学ぶ出力は 1 つだけ" in support["text"]
    for shape in shapes:
        assert states(support)["shapes", shape] == "apart"
    assert [item["unused"] for item in support["templates"]
            if len(item["unused"]["shapes"]) != 1] == []


def test_one_output_can_answer_two_shapes() -> None:
    """
    分布の雛形は 0.5 の分位点も出すので, 値と分布を選んだ課題は書き出せる.
    分布を選ぶように伝え, 選んだ後は伝えない
    """
    problem = answer(shaped_problem("answers", "table", None, "labels"),
                     f"{PART}.shapes", ["value", "distribution"])
    support = form_support(problem)
    assert support["status"] == "ready"
    assert "同じ 1 つのことを別の形で表すときだけ" in support["text"]
    advice = "「出力の形は何ですか」では、「分布」を選んでください。"
    assert advice in support["next"]
    problem = answer(problem, f"{PART}.output", "distribution")
    assert advice not in form_support(problem)["next"]

    # クラスの雛形はクラスごとの確率も出すので, スコアにも答える
    scored = form_support(formed_problem(["answers"], ["table"],
                                         ["class", "score"], ["labels"]))
    assert scored["status"] == "ready"


def test_coordinates_have_no_uncertainty() -> None:
    """
    座標は不確かさの幅を測らないので, 不確かさを付けたい課題では, 書き出せる
    とは言わない. 値なら付く
    """
    for shape, status in (("located", "partial"), ("value", "ready")):
        support = form_support(formed_problem(
            ["answers"], ["table"], [shape], ["labels"],
            traits=["uncertainty"]
        ))
        assert support["status"] == status


def test_text_templates_read_no_other_columns() -> None:
    """
    文を出す雛形は中身を 1 つだけ読むので, 画像と表の両方を使えるとは言わ
    ない. 表の中の文を読む課題では, 文の列だけを使うと伝える
    """
    both = form_support(formed_problem(["work"], ["image", "table"],
                                       ["text"], ["labels"]))
    assert both["status"] == "partial"
    assert states(both)["materials", "table"] == "apart"
    column = form_support(formed_problem(["work"], ["text", "table"],
                                         ["text"], ["labels"]))
    assert column["status"] == "ready"
    assert "表のほかの列は使いません" in column["text"]


def test_narrow_output_is_told() -> None:
    """
    選択肢の言葉より雛形の出力が狭いときは, 出せないものを伝える
    """
    located = form_support(shaped_problem("answers", "image", "located",
                                          "labels"))
    assert located["status"] == "ready"
    assert "バウンディングボックスは出せません" in located["text"]

    # 使わない答えがあるときも, 需要と値段でない課題にも
    for answers, words in (
        (("foundation", "image", "dataset", "self"), "作れるのは表のデータ"),
        (("solution", "table", "value", "labels"), "日ごとの販売数"),
        (("solution", "table", "value", "experiment"), "値段ごとの売れ行き"),
    ):
        assert words in form_support(shaped_problem(*answers))["text"]


def test_ready_made_model_is_conditional() -> None:
    """
    作り方の「事前の学習をしないで使う」には 1 件ごとの最適化も含むので, 学習
    のコードが要らないとは言い切らず, 足りないものも伝える
    """
    problem = formed_problem(["scene"], ["image"], ["three_d"], ["formula"],
                             role=OWN, builds=["ready"])
    support = form_support(problem)
    assert support["status"] == "partial"
    assert "数式や観測の仕組み" in support["text"]
    assert "既製のモデルをそのまま使うなら、学習のコードは要りません。" in (
        support["next"]
    )


def test_untrained_needs_no_code() -> None:
    """
    学ばない課題には, 足りないとは言わず, 学習のコードが要らないと伝える
    """
    problem = formed_problem(["solution"], ["graph"], ["order"],
                             ["unlearned"], role=OWN)
    support = form_support(problem)
    assert support["status"] == "untrained"
    assert "学習のコードは要りません" in support["text"]
    assert "ありません" not in support["text"]


def test_unlearned_with_near_template() -> None:
    """
    学ばないと答えても近い雛形があれば, 学習するときの始点も伝える.「合う
    雛形は無い」を自分で選べば, 学習のコードは要らないと答える
    """
    problem = shaped_problem("answers", "image", "class", "unlearned")
    support = form_support(problem)
    assert support["status"] == "partial"
    assert "学ばずに答えを求めるなら、学習のコードは要りません" in (
        support["text"]
    )
    chosen = answer(problem, ROLE, OWN)
    assert form_support(chosen)["status"] == "untrained"

    # ほかの手がかりもあれば, 学ぶ課題
    more = answer(chosen, f"{PART}.clues", ["unlearned", "teacher"])
    assert form_support(more)["status"] != "untrained"


def test_own_words_are_not_judged() -> None:
    """
    自分の言葉の答えは, 雛形があるともないとも言わない
    """
    near = formed_problem(["answers"], ["table"], ["class"],
                          ["labels", "専門家の口伝"])
    support = form_support(near)
    assert support["status"] == "partial"
    assert states(support)["clues", "専門家の口伝"] == "own_words"
    far = form_support(formed_problem(["work"], ["wave"], ["三味線の譜面"],
                                      ["labels"]))
    assert far["status"] == "missing"
    for item in (support, far):
        assert "判定できません" in item["text"]
        assert "まだありません" not in item["text"]


def test_needed_material_is_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    雛形の行に要るものが書いてあれば, 答えに無いときだけ伝える
    """
    rows = tuple(
        {**row, "materials": ("environment", "table"),
         "needs": {"materials": ("environment",)}}
        if row["skeleton"] == "policy" else row for row in SINGLE_ROWS
    )
    monkeypatch.setattr(support_module, "SINGLE_ROWS", rows)
    lacking = form_support(formed_problem(["behavior"], ["table"],
                                          ["motion"], ["reward"]))
    assert lacking["status"] == "ready"
    assert lacking["needs"] == [{
        "axis": "materials", "axis_name": "材料", "value": "environment",
        "label": "環境やシミュレータ"
    }]
    assert "学習には、材料の「環境やシミュレータ」も要ります" in (
        lacking["text"]
    )
    enough = form_support(formed_problem(
        ["behavior"], ["table", "environment"], ["motion"], ["reward"]
    ))
    assert enough["status"] == "ready" and enough["needs"] == []


def test_template_names_are_complete() -> None:
    """
    どの雛形にも, 学ぶことの短い名前がある (役割の名前と同じになるものを
    除く)
    """
    pairs = {(row["skeleton"], row["output"]) for row in SINGLE_ROWS}
    assert {pair for pair in pairs if pair not in LEARNED_NAMES} == {
        ("rank", "ranking"), ("group", "cluster")
    }
    assert set(LEARNED_NAMES) <= pairs and set(LIMITS) <= pairs


@pytest.mark.parametrize("axis", [*AXES, "traits", "builds"])
@pytest.mark.parametrize("value", [[{"class": 1}], [["class"]], {"a": 1}, 3,
                                   "class", ["class", "class"]])
def test_broken_answers_do_not_crash(axis: str, value: object) -> None:
    """
    手で書いたファイルの答えの形が崩れていても, 例外を出さない
    """
    problem = shaped_problem(*UNIQUE["音声の潜在空間"])
    set_value(problem, f"{PART}.{axis}", value)
    support = form_support(problem)
    assert support is None or support["text"]


@pytest.mark.parametrize("value", [["value"], {"a": 1}, 3])
def test_broken_output_does_not_crash(value: object) -> None:
    """
    手で書いたファイルの出力の形が崩れていても, 例外を出さない
    """
    problem = formed_problem(["answers"], ["table"],
                             ["value", "distribution"], ["labels"],
                             role=OWN, output=value)
    assert form_support(problem)["status"] == "ready"
    assert describe(problem) and check(problem)


def test_summary_tells_what_is_lacking() -> None:
    """
    合う雛形の無い課題の要約の文に, 何が足りないかを足す. 学ばない課題には,
    学習のコードを用意するようには伝えない. 合う課題の要約は増えない
    """
    lines = describe(shaped_problem(*UNIQUE["写真から深度"]))
    assert "学習のコード: 合う雛形が無いので、自分で用意する。" in lines
    assert any(line.startswith("雛形の状況: ") and "位置ごとの値" in line
               for line in lines)
    untrained = describe(shaped_problem("solution", "graph", "order",
                                        "unlearned"))
    assert "学習のコード: 学ばない課題なので、要らない。" in untrained
    assert not [line for line in untrained if "雛形" in line]
    plain = shaped_problem("answers", "table", "class", "labels")
    assert not [line for line in describe(plain) if "雛形" in line]

    # 合う雛形があるのに使わないと決めたとき
    chosen = answer(plain, ROLE, OWN)
    assert get_value(chosen, ROLE) == OWN
    assert "学習のコード: 雛形を使わずに、自分で用意する。" in describe(chosen)
