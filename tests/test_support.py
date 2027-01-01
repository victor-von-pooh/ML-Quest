"""
課題の形の答えから, 学習のコードを書き出せるか, 何が足りないかを正しく返す
ことを確認するテスト
"""

import copy
import random
import re
import time
from itertools import chain, combinations, product
from pathlib import Path
from typing import Any, Optional

import pytest

from ml_quest import (
    EXAMPLES, add_part, answer, check, describe, example_problem,
    form_support, get_value, handoff, make_project, part_problem, questions
)
from ml_quest.form import (
    AXES, AXIS_CHOICES, BUILDS, COMPOSE, OWN, TEMPLATES, is_exact,
    missing_needs
)
from ml_quest.problem import (
    form_answers, lacking_needs, role_name, set_value
)
from ml_quest.questions import PART
from ml_quest.support import (
    LEARNED_NAMES, LIMITS, SINGLE_ROWS, SOLVE_STEP, UNREAD, ends_chain,
    near_rows
)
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
        成果物
    materials: Optional[list]
        入力データ (None は答えない)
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
                             "stages", "text", "next", "notes"], problem
    status = support["status"]
    assert status in ("ready", "stages", "some_stages", "partial",
                      "untrained", "missing"), problem
    assert bool(support["templates"]) == (status in ("ready", "partial"))
    unused = [item["unused"] for item in support["templates"]]
    # 「式で組み立てる」はテンプレートを使わないので, 足りないものは無い
    assert all(unused) or support["needs"] or status == "ready" or (
        get_value(problem, ROLE) == COMPOSE
    ), problem
    found = set(states(support).values())
    assert found <= STATES, problem
    if status == "ready":
        assert not any(unused) and found == {"used"}, problem
        assert support["needs"] == [], problem
    if status in ("missing", "untrained"):
        assert "used" not in found, problem

    # 段は, 選んだ形を 1 つずつ, どれかの段だけに入れる
    stages = support["stages"]
    assert bool(stages) == (status in ("stages", "some_stages")), problem
    if stages:
        assert sorted(shape for stage in stages for shape in stage["shapes"]
                      ) == sorted(set(problem["ml"]["parts"][0]["shapes"]))
        ready = [stage["ready"] for stage in stages]
        assert any(ready) and all(ready) == (status == "stages"), problem
        assert (found == {"used"}) == (status == "stages"), problem
        for stage in stages:
            assert list(stage) == ["shapes", "labels", "role", "role_name",
                                   "ready", "keeps", "clues"], problem
            assert (stage["role"] is None) == (stage["role_name"] is None)
            assert stage["role"] or not stage["ready"], problem

        # 段ごとに選び直すものは, 全ての段に入れるか, どの段にも入れない
        picks = [bool(stage[axis]) for stage in stages if stage["ready"]
                 for axis in ("keeps", "clues")]
        assert all(picks) or not any(picks), problem

    # 必ず知らせる注意は, 合うテンプレートがあるときだけ. 結論か次の文にもある
    assert not support["notes"] or status == "ready", problem
    assert all(note in support["text"] or note in support["next"]
               for note in support["notes"]), problem
    assert 1 <= support["text"].count("。") <= 12, problem
    assert support["next"], problem
    for text in (support["text"], *support["next"]):
        assert text.endswith("。") and "、、" not in text, text
        # 「」の中は, 選択肢の言葉
        plain = re.sub(r"「[^」]*」", "", text)
        assert not [word for word in (*ADVICE, *INNER) if word in plain], text

        # テンプレートの名前の後の括弧に, 同じ名前を重ねない
        for name, learned in re.findall(r"「([^」]*)」のテンプレート \(([^)]*)\)",
                                        text):
            assert name not in learned.split("、"), text


def with_value(problem: dict, key: str, value: Any) -> dict:
    """
    1 つの項目に値を入れた問題の設定を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        項目の場所
    value: Any
        入れる値

    Returns
    ----------
    updated: dict
        値を入れた問題の設定 (元は変えない)
    """
    updated = copy.deepcopy(problem)
    set_value(updated, key, value)

    return updated


def test_every_template_is_ready() -> None:
    """
    テンプレートの表の行から作れる組は, テンプレートに要るものが答えにあれば, どれも書き
    出せると答える
    """
    for row in TEMPLATES:
        for keep, material, shape, clue in product(
            row["keeps"], row["materials"] or (None,), row["shapes"],
            row["clues"]
        ):
            if missing_needs(row, {
                "keeps": [keep], "materials": material and [material],
                "clues": [clue]
            }):
                continue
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

    # データの中身を見て書き出すテンプレートでは, データも要ると伝える. 目的の式がある
    # 方策では, 式で解く道も続ける
    needs_data = kind in ("text", "segments", "audio", "array")
    guides = [text for text in support["next"] if text != SOLVE_STEP]
    assert guides[-1] == (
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
    成果物, 出すものの形, 手がかりの 3 つに答えるまでと, 機械
    学習を使わない問題では何も返さない. 入力データは答えなくてもよい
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
        "良し悪しを数の式で書けるなら、「式で組み立てる」で学習のコードを書き出せます。"
        "この課題に使えるテンプレートは、まだありません。入力データの「グラフ」に対応する"
        "テンプレートは、まだ 1 つもありません。"
    )

    # 2 つ以上のときは, 全てに対応する 1 つのテンプレートが無いとは読めない文
    both = form_support(shaped_problem("solution", "graph", "weights",
                                       "reward"))
    assert "入力データの「グラフ」、出すものの形の「モデルの重み」は、どれも対応する"\
        "テンプレートがまだありません。" in both["text"]

    apart = form_support(shaped_problem("answers", "image", "map", "labels"))
    assert set(states(apart).values()) == {"apart"}
    assert apart["text"] == (
        "良し悪しを数の式で書けるなら、「式で組み立てる」で学習のコードを書き出せます。"
        "この課題に使えるテンプレートは、まだありません。足りないのは、「画像」を"
        "受け取り、「位置ごとの値」を出すテンプレートです。1 つずつなら、どの答えに"
        "も、使えるテンプレートがあります。"
    )


def test_material_is_not_talked_away() -> None:
    """
    入力データを表に変えればテンプレートが出る課題でも, 事実と違う答えは勧めない
    """
    support = form_support(shaped_problem("answers", "model", "order",
                                          "labels"))
    assert support["status"] == "missing"
    texts = support["text"] + "".join(support["next"])
    assert "学習済みのモデル" in texts and "「表」" not in texts


def test_near_template_tells_what_is_left() -> None:
    """
    近いテンプレートがあれば, どれから始められて, 何を使わないかを返す
    """
    problem = shaped_problem("model", "capture", "three_d", "formula")
    support = form_support(problem)
    assert support["status"] == "partial"
    assert support["templates"] == [{
        "role": "predict", "role_name": "予測する", "kind": "point_cloud",
        "unused": {"clues": ["formula"]}
    }]
    assert states(support)["clues", "formula"] == "absent"
    assert states(support)["shapes", "three_d"] == "used"
    assert "点群の予測" in support["text"]
    assert "「数式や観測の仕組み」に対応するテンプレートは、まだ 1 つもありません"\
        in support["text"]
    assert "点群だけです" in support["text"]


def test_partial_always_tells_why() -> None:
    """
    近いテンプレートがあるときは, 使わない答えを必ず文で伝える. 「どちらか 1 つだけ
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
    assert "「分かったこと」を使うテンプレートはありますが" in kept["text"]


def test_ties_are_not_narrowed() -> None:
    """
    同じだけ近いテンプレートが 2 つあれば, 1 つに絞らない. どちらかしか使わない
    入力データは, 両方とも使えるとは言わない
    """
    problem = formed_problem(["answers"], ["image", "points"], ["class"],
                             ["labels"])
    support = form_support(problem)
    assert support["status"] == "partial"
    assert sorted(item["unused"]["materials"][0]
                  for item in support["templates"]) == ["image", "points"]
    assert states(support)["materials", "image"] == "apart"
    assert states(support)["materials", "points"] == "apart"
    assert "入力データの「画像」「点群」は、どちらか 1 つだけなら使えます。"\
        "一緒に使うことは、まだできません。" in support["text"]
    assert "この組み合わせではまだ使えません" not in support["text"]


@pytest.mark.parametrize("materials", [
    ["image", "table"], ["text", "table"], ["image", "text"],
    ["image", "text", "table"], ["wave", "table"], ["field", "text"],
    ["series", "image"],
])
@pytest.mark.parametrize("shape", ["class", "value", "distribution"])
def test_materials_are_joined(materials: list, shape: str) -> None:
    """
    値やクラスを当てる課題では, 画像, 文, 表の列を一緒に使えると答え, データ
    の分析で入力データを足すことを伝える. 足した後は伝えない
    """
    problem = formed_problem(["answers"], materials, [shape], ["labels"])
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "ready"
    told = "は、一緒に使えます。データの分析で、"
    assert told in support["text"] and told in "".join(support["notes"])
    problem["data"] = {"recipe": {"materials": [
        {"name": "added", "kind": "text", "column": "列"}
    ]}}
    assert "一緒に使えます" not in form_support(problem)["text"]


@pytest.mark.parametrize("materials", [["table", "series"], ["image"]])
def test_single_data_is_not_joined(materials: list) -> None:
    """
    1 つのデータの読み込みで足りる入力データでは, 足すようには伝えない
    """
    support = form_support(formed_problem(["answers"], materials, ["value"],
                                          ["labels"]))
    assert support["status"] == "ready"
    assert "レシピ" not in support["text"] and support["notes"] == []


def test_joined_materials_split_into_stages() -> None:
    """
    一緒に使う入力データは, 出すものの形を段に分ける課題でも, どの段でも使える
    """
    problem = formed_problem(["answers"], ["image", "table"],
                             ["class", "value"], ["labels"])
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "stages"
    assert support["text"].count("は、一緒に使えます。") == 1


@pytest.mark.parametrize("materials, shapes, clue", [
    (["table"], ["class", "value"], "labels"),
    (["image"], ["class", "located"], "labels"),
    (["image"], ["class", "dense"], "labels"),
    (["series"], ["series", "distribution"], "self"),
])
def test_two_outputs_split_into_stages(
    materials: list, shapes: list, clue: str
) -> None:
    """
    書き出す学習のコードが学ぶ出力は 1 つなので, 別の出力になる形を 2 つ
    選んだ課題は, 書き出せるとは言わずに, 段の分け方を返す
    """
    support = form_support(formed_problem(["answers"], materials, shapes,
                                          [clue]))
    assert support["status"] == "stages"
    assert [stage["shapes"] for stage in support["stages"]] == [
        [shape] for shape in shapes
    ]
    assert "一度に学べるのはどちらか 1 つだけです" in support["text"]
    assert "段の出力どうしが食い違うことがあります。" in support["text"]

    # どの段も同じ答えのままでよければ, 条件も段ごとの選び直しも伝えない
    assert "のときに学習できます" not in support["text"]
    assert all(stage["keeps"] == stage["clues"] == []
               for stage in support["stages"])
    assert not [text for text in support["next"]
                if text.startswith("手がかりは")]
    assert "「段を足す」" in support["next"][0]


def subsets(values: list) -> list[list]:
    """
    空でない部分を全て返す関数

    Parameters
    ----------
    values: list
        値の並び

    Returns
    ----------
    found: list[list]
        部分の並び
    """
    found = [list(part) for part in chain.from_iterable(
        combinations(values, size) for size in range(1, len(values) + 1)
    )]

    return found


def ready_parts(
    keeps: list, materials: Optional[list], shapes: list, clues: list,
    kind: Optional[str]
) -> list[tuple]:
    """
    その段だけの問題にすると書き出せる, 答えの組を総当たりで返す関数

    Parameters
    ----------
    keeps: list
        成果物 (分ける前の答え. 下も同じ)
    materials: Optional[list]
        入力データ
    shapes: list
        出すものの形
    clues: list
        手がかり
    kind: Optional[str]
        課題の種類

    Returns
    ----------
    found: list[tuple]
        段で出す形と, その段で使う成果物と手がかりと, 最後の段にしか
        置けないかの組
    """
    found = []
    for part, kept, used in product(subsets(shapes), subsets(keeps),
                                    subsets(clues)):
        problem = formed_problem(kept, materials, part, used)
        if form_support(problem)["status"] == "ready":
            answers = form_answers(problem)
            rows = [row for row in near_rows(answers)
                    if is_exact(row, answers)]
            ends = all(ends_chain(row, kind not in ("build", "learn"))
                       for row in rows)
            found.append((set(part), set(kept) | set(used), ends))

    return found


def fewest_stages(parts: list[tuple], shapes: set, wanted: set) -> int:
    """
    書き出せる段の組み合わせのうち, 最も少ない段の数を総当たりで返す関数

    Parameters
    ----------
    parts: list[tuple]
        書き出せる段 (ready_parts の結果)
    shapes: set
        どれかの段で出す形
    wanted: set
        どれかの段で使う成果物と手がかり

    Returns
    ----------
    count: int
        段の数 (組み合わせが無いか, 最後の段にしか置けない段が 2 つ以上
        要るなら 0)
    """
    counts = [size for size in range(1, len(shapes) + 1)
              for picked in combinations(parts, size)
              if set().union(*(part for part, _, _ in picked)) == shapes
              and wanted <= set().union(*(used for _, used, _ in picked))
              and sum(ends for _, _, ends in picked) < 2]
    count = min(counts, default=0)

    return count


@pytest.mark.parametrize("kind", ["build", "decide", None])
def test_stages_match_single_problems(kind: Optional[str]) -> None:
    """
    段の分け方が, 段ごとの問題で書き出せるかを総当たりで調べた結果と合う.
    どの答えもどれかの段で使い, 段の数は最も少なく, 段ごとの答えのままで
    書き出せる
    """
    rng = random.Random(0)
    pools = [["answers", "work", "finding", "solution", "model", "system",
              "scene"],
             [["table"], ["table"], ["image"], ["series"], ["wave"],
              ["field"], None],
             ["class", "value", "distribution", "score", "located", "dense",
              "text", "set", "order", "series", "image", "dataset", "map"],
             ["labels", "self", "experiment", "weak", "reward", "formula"]]
    seen, refused = set(), 0
    for _ in range(100):
        answers = (rng.sample(pools[0], rng.choice([1, 1, 2])),
                   rng.choice(pools[1]), rng.sample(pools[2], 3),
                   rng.sample(pools[3], rng.choice([1, 2])))
        keeps, materials, shapes, clues = answers
        support = form_support(with_value(formed_problem(*answers),
                                          "issue.kind", kind))
        parts = ready_parts(*answers, kind)
        learned = set().union(*(part for part, _, _ in parts))
        count = fewest_stages(parts, set(shapes), {*keeps, *clues})

        # 学べない形が残るときは, 使わない答えがその段のものかもしれない
        if count:
            expected = "ready" if count == 1 else "stages"
        elif learned != set(shapes) and fewest_stages(parts, learned, set()):
            expected = "some_stages"
        else:
            expected = None
            refused += bool(learned)
        assert support["status"] == expected or (
            expected is None and support["status"] in ("partial", "missing")
        ), answers
        stages = support["stages"]
        assert expected != "stages" or len(stages) == count, answers

        # 段ごとに返した答えのままで, 段だけの問題が書き出せるかと同じ
        for stage in stages:
            kept, used = [[item["value"] for item in stage[axis]] or whole
                          for axis, whole in (("keeps", keeps),
                                              ("clues", clues))]
            alone = form_support(formed_problem(kept, materials,
                                                stage["shapes"], used))
            assert stage["ready"] == (alone["status"] == "ready"), answers
            assert not stage["ready"] or stage["role"] in [
                item["role"] for item in alone["templates"]
            ], answers
        seen.add(support["status"])
    assert {"stages", "some_stages", "partial", "missing"} <= seen
    assert refused


def test_one_output_stays_in_one_stage() -> None:
    """
    1 つの出力で答えられる値と分布は同じ段にまとめ, 段を必要なだけにする
    """
    support = form_support(formed_problem(
        ["answers"], ["table"], ["value", "class", "distribution"],
        ["labels"]
    ))
    assert support["stages"] == [
        {"shapes": ["value", "distribution"], "labels": ["連続値", "分布"],
         "role": "predict", "role_name": "予測する", "ready": True,
         "keeps": [], "clues": []},
        {"shapes": ["class"], "labels": ["クラス"],
         "role": "predict", "role_name": "予測する", "ready": True,
         "keeps": [], "clues": []},
    ]
    assert "「連続値」「分布」を出す段と「クラス」を出す段に分ければ" in (
        support["text"]
    )

    # 別々の値と分布も一度に学べるとは受け取られないように
    assert "2 つの形に一度に答えられるのは、同じ 1 つのことを" in (
        support["text"]
    )


def test_three_stages_are_counted() -> None:
    """
    3 つ以上の段は「、」で並べ, 幾つに分けるかも伝える
    """
    support = form_support(formed_problem(
        ["answers"], ["image"], ["class", "value", "dense"], ["labels"]
    ))
    assert support["status"] == "stages"
    assert "課題を「クラス」を出す段、「連続値」を出す段、「位置ごとのクラス」"\
        "を出す段の 3 つに分ければ、どの段のモデルも" in support["text"]


def test_split_conclusion_comes_first() -> None:
    """
    段に分ければ学べる課題では, 学べるという結論が, 一度には学べない理由より
    先
    """
    text = form_support(formed_problem(
        ["answers"], ["image"], ["class", "dense"], ["labels"]
    ))["text"]
    assert text.startswith("課題を「クラス」を出す段と「位置ごとのクラス」を"
                           "出す段に分ければ、どの段のモデルも、今あるテンプレートで"
                           "学習できます。")
    assert "一度に学べるのはどちらか 1 つだけです。" in text


def test_lacking_template_is_not_offered() -> None:
    """
    環境が答えに無い課題では, 並び順と値を強化学習のテンプレートで一度に学べるように
    読める文を出さない
    """
    support = form_support(formed_problem(
        ["answers", "solution"], ["table"], ["order", "value"],
        ["labels", "reward"]
    ))
    assert support["status"] == "stages"
    assert "一度に学ぶテンプレートはありますが" not in support["text"]
    assert "一度に学べるのはどちらか 1 つだけです。" in support["text"]


def test_clues_are_chosen_per_stage() -> None:
    """
    段によって使う手がかりが違えば, 学べると言う条件と, 段ごとに何を選ぶか
    を, 文と値の両方で伝える
    """
    support = form_support(formed_problem(["answers"], ["table"],
                                          ["class", "set"],
                                          ["labels", "self"]))
    assert support["status"] == "stages"
    assert "次の条件がそろえば、どの段のモデルも" in support["text"]
    for text in ("「クラス」を出す段は、手がかりが「正解がある」のときに学習"
                 "できます。",
                 "「集合やグループ」を出す段は、手がかりが「データ自身」のとき"
                 "に学習できます。"):
        assert text in support["text"]
    assert "手がかりは、「クラス」を出す段では「正解がある」、「集合やグループ"\
        "」を出す段では「データ自身」を選んでください。" in support["next"]

    # 段ごとに違うのが手がかりだけでも, 成果物も全ての段に入れる
    kept = [{"value": "answers", "label": "1 件ごとの答え"}]
    assert [(stage["keeps"], stage["clues"])
            for stage in support["stages"]] == [
        (kept, [{"value": "labels", "label": "正解がある"}]),
        (kept, [{"value": "self", "label": "データ自身"}])
    ]


def test_split_reason_names_the_unused_clue() -> None:
    """
    1 つのテンプレートが両方の形を出せても, 手がかりの全てを使うなら 2 つの段. その
    テンプレートが使えない手がかりを, 分ける理由として伝える
    """
    both = form_support(formed_problem(["answers"], ["table"],
                                       ["class", "set"],
                                       ["self", "experiment"]))
    assert both["status"] == "stages"
    assert [stage["shapes"] for stage in both["stages"]] == [["class"],
                                                             ["set"]]
    assert "一度に学ぶテンプレートはありますが、そのテンプレートでは、手がかりの「実験や介入の"\
        "記録」が使えません。" in both["text"]
    assert "学ぶ出力は 1 つだけ" not in both["text"]


def test_unused_clue_stops_the_split() -> None:
    """
    どの段も使わない手がかりが残れば, 分ければ学べるとは言わない
    """
    left = form_support(formed_problem(["answers"], ["image"],
                                       ["class", "dense"],
                                       ["labels", "formula"]))
    assert left["status"] == "partial" and left["stages"] == []


def test_consistent_outputs_are_not_promised() -> None:
    """
    出力どうしを整合させる条件を選んだ課題には, 分ければ学べるとは言わない
    """
    support = form_support(formed_problem(
        ["answers"], ["image"], ["class", "dense"], ["labels"],
        traits=["mixed"]
    ))
    assert support["status"] == "partial"
    assert states(support)["traits", "mixed"] == "absent"


def test_some_stages_tell_each_reason() -> None:
    """
    一部の段だけ学べるときは, 学べない形の理由を分けて伝える
    """
    support = form_support(formed_problem(
        ["answers"], ["wave"], ["class", "weights", "map", "weights",
                                "三味線の譜面"],
        ["labels"]
    ))
    assert support["status"] == "some_stages"
    assert [stage["ready"] for stage in support["stages"]] == [
        True, False, False, False
    ]
    for text in ("「クラス」を出す段のモデルは、今あるテンプレートで学習できます。",
                 "「モデルの重み」に対応するテンプレートは、まだ 1 つもありません。",
                 "「位置ごとの値」を出すテンプレートはありますが、ほかの答え"
                 " (成果物、入力データ、手がかり) と組み合わせては、まだ使え"
                 "ません。",
                 "「三味線の譜面」は自分の言葉の答えなので、"):
        assert text in support["text"]


def test_unused_clue_is_told_with_some_stages() -> None:
    """
    一部の段だけ学べるときに, どの段も使わない手がかりが残れば, それも
    伝える. 学習済みのモデルを使うなら, 学習のコードが要らないことも伝える
    """
    support = form_support(formed_problem(
        ["answers"], ["image"], ["class", "map"],
        ["labels", "formula", "teacher"], role=OWN, builds=["ready"]
    ))
    assert support["status"] == "some_stages"
    assert "手がかりの「数式や観測の仕組み」「別のモデルや検証器」は、どれも"\
        "対応するテンプレートがまだありません。" in support["text"]
    assert support["next"][-1].startswith("学習済みのモデルをそのまま使うなら")


def test_near_stage_has_a_start() -> None:
    """
    近いテンプレートしか無い段は, 書き出せるとは言わずに, 始点にするテンプレートを返す
    """
    support = form_support(formed_problem(
        ["answers"], ["image"], ["class", "dense"], ["labels"],
        traits=["uncertainty"]
    ))
    assert support["status"] == "some_stages"
    assert support["stages"][1] == {
        "shapes": ["dense"], "labels": ["位置ごとのクラス"],
        "role": "predict", "role_name": "予測する", "ready": False,
        "keeps": [], "clues": []
    }

    # 使えないのは条件との組み合わせで, 形そのものではない
    assert "「位置ごとのクラス」を出すテンプレートはありますが、付けたい条件の「不確か"\
        "さを付ける」と一緒には、まだ使えません。" in support["text"]
    assert any("「位置ごとのクラス」を出す段では、近いテンプレートを選び" in text
               for text in support["next"])


def test_stage_without_environment_is_told() -> None:
    """
    環境の無い強化学習の段は, 学べるとは言わずに, 足りないものを伝える
    """
    support = form_support(formed_problem(
        ["answers", "behavior"], ["table"], ["class", "motion"],
        ["labels", "reward"]
    ))
    assert support["status"] == "some_stages"
    assert support["needs"] == [ENVIRONMENT]
    assert [(stage["role_name"], stage["ready"])
            for stage in support["stages"]] == [("予測する", True),
                                                ("強化学習", False)]
    assert "「動作の系列」を出す段に一番近いのは「強化学習」のテンプレートですが、「環境"\
        "やシミュレータ」が無いと、このテンプレートでは学べません。" in support["text"]
    assert any(text.startswith("「動作の系列」を出す段では、入力データの「環境やシミュ"
                               "レータ」が実際にあるなら、")
               for text in support["next"])


def test_only_environment_missing_is_not_split() -> None:
    """
    環境さえあれば 1 つのテンプレートが答えの全てに合う課題は, 段に分けない
    """
    problem = formed_problem(["behavior"], ["table"], ["value", "motion"],
                             ["reward"])
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "partial" and support["stages"] == []
    assert support["needs"] == [ENVIRONMENT]


@pytest.mark.parametrize("kind", ["build", "learn", "decide", None])
def test_deciding_problem_is_told_to_join(kind: Optional[str]) -> None:
    """
    何かを決める課題には, 後ろの段で前の段の出力を使う必要があることを伝え,
    種類に答えていない課題には, 決める課題ならと条件を付ける
    """
    problem = with_value(formed_problem(
        ["answers"], ["table"], ["class", "value"], ["labels"]
    ), "issue.kind", kind)
    found = [text for text in form_support(problem)["next"]
             if "前の段の出力を入力に使う必要があります。" in text]
    heads = {"decide": "何かを決める課題なので、",
             None: "出力を使って何かを決める課題なら、"}
    assert len(found) == (kind in heads)
    assert all(text.startswith(heads[kind]) for text in found)


def test_many_shapes_are_answered_quickly() -> None:
    """
    入力データに答えず, 出すものの形を全て選んでも, 待たずに答える. 学べると言う
    形は, その形だけの課題でも学べる
    """
    shapes = [choice["value"] for choice in AXIS_CHOICES["shapes"]]
    keeps = [choice["value"] for choice in AXIS_CHOICES["keeps"]]
    clues = [choice["value"] for choice in AXIS_CHOICES["clues"]]
    problem = formed_problem(keeps, None, shapes, clues)

    # ほかの処理で混んだ PC でも落ちないように, 経過した時間でなく CPU を使った
    # 時間を測る
    began = time.process_time()
    support = form_support(problem)
    assert time.process_time() - began < 2.0
    assert support["status"] == "some_stages"
    for stage in support["stages"]:
        picks = [[item["value"] for item in stage[axis]] or whole
                 for axis, whole in (("keeps", keeps), ("clues", clues))]
        alone = form_support(formed_problem(picks[0], None, stage["shapes"],
                                            picks[1]))
        assert stage["ready"] == (alone["status"] == "ready"), stage


def test_dropping_plans_keeps_the_best_split(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    テンプレートの組が多すぎて途中で落としても, 段の数と使わない答えは, 落とさない
    ときと同じになる
    """
    problem = formed_problem(
        ["answers", "behavior", "model", "finding", "scene",
         "representation"], None,
        ["drawing", "value", "located", "distribution", "series", "score",
         "plan", "dense", "text"],
        ["prior", "reward", "formula", "labels"]
    )
    support = form_support(problem)
    monkeypatch.setattr("ml_quest.support.MOST_PLANS", 10 ** 9)
    whole = form_support(problem)
    assert len(support["stages"]) == len(whole["stages"])
    assert support["values"] == whole["values"]


@pytest.mark.parametrize("materials, status", [
    ([1], "missing"), ([None, {}], "missing"), ([1, "table"], "ready"),
])
def test_broken_materials_do_not_stop(materials: list, status: str) -> None:
    """
    手で書いたファイルの, 文字でない入力データでも止まらず, テンプレートが無いとは言い
    切らない
    """
    support = form_support(formed_problem(["answers"], materials, ["class"],
                                          ["labels"]))
    assert support["status"] == status
    if status == "missing":
        assert support["text"] == ("入力データの答えを読めないので、使えるテンプレートが"
                                   "あるかを判定できません。")
        assert support["next"][0] == "入力データを選び直してください。"


def test_notes_tell_the_limits_of_a_ready_template() -> None:
    """
    合うテンプレートがあるときは, 出せないもの, 読めない入力データ, 選ぶ出力の形, 式で解く
    道を, 必ず知らせる注意として返す. 合うテンプレートが無ければ空
    """
    cases = [
        ((["answers"], ["image"], ["located"], ["labels"]),
         ["出せるのは 1 件ごとに決まった数の座標だけで、"]),
        ((["behavior"], ["environment"], ["motion"], ["reward"]),
         ["観測に使えるのは数値の並びだけで、", SOLVE_STEP]),
        ((["answers"], ["table"], ["value", "distribution"], ["labels"]),
         ["「出力の形は何ですか」では、「分布」を選んでください。"]),
        ((["answers"], ["table"], ["class"], ["labels"]), []),
        ((["answers"], ["image"], ["class", "located"], ["labels"]), []),
    ]
    for answers, heads in cases:
        problem = formed_problem(*answers)
        support = form_support(problem)
        assert_sound(support, problem)
        assert (support["status"] == "ready") == (len(answers[2]) == 1
                                                  or bool(heads))
        assert len(support["notes"]) == len(heads), answers
        for note, head in zip(support["notes"], heads):
            assert note.startswith(head), note


# 前の段の出力を使わない, 2 つ目の段の答え (入力データ, 出すものの形と, 残りの
# 答え)
SECOND_STAGES = {
    "図形の写真の仕分け (自前の学習)": ("image", "dense", {
        "unit": "pair", "output": "region", "target.source": "files",
        "method": "scratch", "target.kind": "mask", "what": "傷の領域",
        "baseline": "今のやり方", "evaluation.metric": "iou",
    }),
    "解約の引き止め": ("table", "value", {
        "unit": "row", "output": "value", "target.source": "column",
        "method": "scratch", "target.kind": "column", "what": "月の料金",
        "baseline": "平均", "task": "regression",
        "target.column": "monthly_fee",
        "information.columns": ["plan", "months", "monthly_fee", "churned"],
        "information.known": ["plan", "months"], "evaluation.metric": "mae",
    }),
}


@pytest.mark.parametrize("name", SECOND_STAGES)
@pytest.mark.parametrize("kind", ["build", "learn", "decide"])
def test_split_problem_exports_each_stage(
    name: str, kind: str, tmp_path: Path
) -> None:
    """
    返した分け方のとおりに段を足して選ぶと, 段ごとに書き出せると答え,
    残りの必須の問いに答え終えて, 学習のコードを書き出せる. 何かを決める
    課題の表の段だけは, 前の段の出力をつなぐまで error が残る
    """
    material, shape, others = SECOND_STAGES[name]
    problem = answer(example_problem(name), "issue.kind", kind)
    for axis, values in zip(AXES, (["answers"], [material], ["class", shape],
                                   ["labels"])):
        problem = answer(problem, f"{PART}.{axis}", values)
    stages = form_support(problem)["stages"]
    assert [stage["shapes"] for stage in stages] == [["class"], [shape]]

    # 画面と同じに, 段を足して段ごとに形を選ぶ
    problem = add_part(problem, "2 つ目")
    problem = answer(problem, "ml.parts.0.id", "1 つ目")
    for index, stage in enumerate(stages):
        for axis, values in zip(AXES, (["answers"], [material],
                                       stage["shapes"], ["labels"])):
            problem = answer(problem, f"ml.parts.{index}.{axis}", values)
        assert form_support(part_problem(problem, index))["status"] == "ready"
    for key, value in {"role": stages[1]["role"], **others}.items():
        problem = answer(problem, f"ml.parts.1.{key}", value)
    problem = answer(problem, "action.part", "2 つ目")
    if kind == "decide":
        problem = answer(problem, "action.decision", {"type": "none"})

    # 決める課題の表の段だけ, つなぎが必須
    link = "ml.parts.1.from"
    required = [link] if (kind, material) == ("decide", "table") else []
    assert [item["id"] for item in questions(problem) if item["applies"]
            and item["required"] and not item["answered"]] == required
    assert [item["id"] for item in check(problem)
            if item["level"] == "error"] == required
    if required:
        problem = answer(problem, link, [
            {"part": "1 つ目", "output": "churned", "column": "churned"}
        ])
        assert not [item for item in check(problem)
                    if item["level"] == "error"]

    # 並べた段は, つながないことを 1 文で伝えるだけ
    texts = [item["message"] for item in check(problem)
             if "段の出力を使わないものとして扱います" in item["message"]]
    assert len(texts) == (kind != "decide")
    if kind != "decide":
        assert not [item for item in check(problem)
                    if "受け取っていません" in item["message"]
                    or "つないでいません" in item["message"]]

    # 段ごとの受け渡しの値と, 学習のコード
    assert describe(problem)
    for index, part in enumerate(("1 つ目", "2 つ目")):
        given = handoff(problem, part=part)
        assert given["part"]["output"] == get_value(
            problem, f"ml.parts.{index}.output"
        )
        assert bool(given["chain"]["inputs"]) == (
            index == 1 and bool(required)
        )
        written = make_project(problem, tmp_path / part, part=part)
        assert "train.py" in [Path(file).name for file in written]


def test_one_output_can_answer_two_shapes() -> None:
    """
    分布のテンプレートは 0.5 の分位点も出すので, 値と分布を選んだ課題は書き出せる.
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

    # クラスのテンプレートはクラスごとの確率も出すので, スコアにも答える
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
    文を出すテンプレートは中身を 1 つだけ読むので, 画像と表の両方を使えるとは言わ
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
    選択肢の言葉よりテンプレートの出力が狭いときは, 出せないものを伝える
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
    problem = formed_problem(["scene"], ["capture"], ["three_d"],
                             ["formula"], role=OWN, builds=["ready"])
    support = form_support(problem)
    assert support["status"] == "partial"
    assert "数式や観測の仕組み" in support["text"]
    assert "学習済みのモデルをそのまま使うなら、学習のコードは要りません。" in (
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


@pytest.mark.parametrize("keep, solvable", [
    ("solution", True), ("behavior", True), ("representation", False)
])
def test_unlearned_solution_can_use_formulas(
    keep: str, solvable: bool
) -> None:
    """
    解か方策を残す課題では, 「学ばない」を選んでも, 式で組み立てる道を先に伝
    え, 「合うテンプレートは無い」を自動では入れない

    Parameters
    ----------
    keep: str
        成果物
    solvable: bool
        式で組み立てる道を伝えるか

    Returns
    ----------
    None
    """
    problem = shaped_problem(keep, "graph", "order", "unlearned")
    support = form_support(problem)
    assert support["status"] == "untrained"
    assert get_value(problem, ROLE) == (None if solvable else OWN)
    assert ("「式で組み立てる」" in support["text"]) is solvable
    assert ("「式で組み立てる」" in support["next"][0]) is solvable
    assert "学習のコードは要りません" in support["text"]

    # 自分で「合うテンプレートは無い」を選んだ後の, 要約の文にも残す
    chosen = answer(problem, ROLE, OWN)
    assert form_support(chosen)["status"] == "untrained"
    assert any("「式で組み立てる」" in line
               for line in describe(chosen)) is solvable


@pytest.mark.parametrize("answers, told", [
    (("solution", "table", "distribution", "reward"), True),
    (("behavior", "environment", "motion", "reward"), True),
    (("solution", "table", "value", "labels"), False),
    (("answers", "events", "score", "unlearned"), False),
])
def test_fitting_template_tells_formulas(
    answers: tuple[str, ...], told: bool
) -> None:
    """
    テンプレートが合っても, 解か方策を目的の式で決める課題では, 式で解く道を伝える

    Parameters
    ----------
    answers: tuple[str, ...]
        課題の形の答え
    told: bool
        式で解く道を伝えるか

    Returns
    ----------
    None
    """
    support = form_support(shaped_problem(*answers))
    assert support["status"] == "ready"
    for sentences in (support["next"], support["notes"]):
        assert any("「式で組み立てる」" in sentence
                   for sentence in sentences) is told


def test_unlearned_with_near_template() -> None:
    """
    学ばないと答えても近いテンプレートがあれば, 学習するときの始点も伝える.「合う
    テンプレートは無い」を自分で選べば, 学習のコードは要らないと答える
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
    自分の言葉の答えは, テンプレートがあるともないとも言わない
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


def policy_answers(*materials: str, first: Optional[str] = None) -> dict:
    """
    方策を報酬から学ぶ課題に, 画面と同じ順に答えた問題の設定を作る関数

    Parameters
    ----------
    *materials: str
        入力データ
    first: Optional[str] = None
        課題の形より先に選ぶ役割 (None は選ばない)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = shaped_problem()
    if first is not None:
        problem = answer(problem, ROLE, first)
    for axis, values in zip(AXES, (["behavior"], list(materials), ["motion"],
                                   ["reward"])):
        problem = answer(problem, f"{PART}.{axis}", values)

    return problem


# 環境やシミュレータが答えに無いときに, needs に入るもの
ENVIRONMENT = {"axis": "materials", "axis_name": "入力データ",
               "value": "environment", "label": "環境やシミュレータ"}


@pytest.mark.parametrize("first", [None, "act"])
@pytest.mark.parametrize("materials", [
    ("environment",), ("series", "environment"), ("table", "environment"),
])
def test_policy_with_environment_is_ready(
    materials: tuple, first: Optional[str]
) -> None:
    """
    環境があれば, 観測の数値を一緒に選んでも, 観測から動作を決める役割から
    始めても, 強化学習のテンプレートで書き出せると答える. 読めない観測も伝える
    """
    problem = policy_answers(*materials, first=first)
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "ready" and support["needs"] == []
    assert [item["role_name"] for item in support["templates"]] == [
        "強化学習"
    ]
    assert support["text"] == (
        "「強化学習」のテンプレートが、答えの全てに合います。観測に使えるのは数値の"
        "並びだけで、画像や点群はまだ使えません。"
    )
    assert support["next"] == [
        "残りの問いに答えると、学習のコードを書き出せます。", SOLVE_STEP
    ]


@pytest.mark.parametrize("first", [None, "act"])
def test_policy_without_environment_is_partial(first: Optional[str]) -> None:
    """
    観測の数値だけの課題で強化学習を選ぶと, 環境が無いと学べないことと理由と,
    記録だけから学ぶ式の例があることを伝える. 環境があることにする答えは勧め
    ない
    """
    problem = answer(policy_answers("series", first=first), ROLE, "effect")
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "partial"
    assert support["needs"] == [ENVIRONMENT]
    assert support["templates"] == [{
        "role": "effect", "role_name": "強化学習", "kind": None, "unused": {}
    }]
    assert support["text"] == (
        "一番近いのは「強化学習」のテンプレートですが、「環境やシミュレータ」が無いと"
        "、このテンプレートでは学べません。行動を試し、その結果から学ぶためです。"
        "報酬の付いた記録だけから方策を学ぶなら、「式で組み立てる」に式の例"
        "があります。"
    )
    assert support["next"] == [
        "入力データの「環境やシミュレータ」が実際にあるなら、答えに足してください。",
        "答えの全てに合わせて学ぶ場合、良し悪しを数の式で書けるなら (例: 元の"
        "入力と作り直した出力の差を小さくする、方程式を満たす)、「式で組み立"
        "てる」を選びます。",
        "人が見たり聞いたりして決めるしかないなら、「合うテンプレートは無い」を選びま"
        "す。"
    ]


@pytest.mark.parametrize("materials, status, role", [
    (["series", "environment"], "ready", "effect"),
    (["series"], "partial", "act"), (["trajectory"], "missing", "act"),
])
@pytest.mark.parametrize("last", [False, True])
def test_act_is_supported_without_keeps(
    materials: list[str], status: str, role: str, last: bool
) -> None:
    """
    観測から動作を決める役割を選び, 添え書きのとおりに入力データ, 出すものの形,
    手がかりだけに答えても, テンプレートがあるかと何が足りないかを答える. 役割を
    最後に選んでも同じ. テンプレートが決まらない間は, 選んだ役割を消さない
    """
    steps = [(ROLE, "act"), (f"{PART}.materials", materials),
             (f"{PART}.shapes", ["motion"]), (f"{PART}.clues", ["reward"])]
    problem = shaped_problem()
    for key, value in [*steps[1:], steps[0]] if last else steps:
        problem = answer(problem, key, value)
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == status
    assert get_value(problem, ROLE) == role
    assert get_value(problem, f"{PART}.keeps") is None
    assert states(support)["keeps", "behavior"] == (
        "apart" if status == "missing" else "used"
    )
    assert support["needs"] == ([ENVIRONMENT] if status == "partial" else [])


def test_other_roles_wait_for_keeps() -> None:
    """
    観測から動作を決める役割と強化学習のほかは, 成果物に自分で
    答えるまで判定しない
    """
    for role in ("effect", "predict", "own"):
        problem = formed_problem(None, ["series"], ["motion"], ["reward"],
                                 role=role)
        assert form_support(problem) is None, role
    policy = formed_problem(None, ["series"], ["motion"], ["reward"],
                            role="effect", autonomous=True)
    assert form_support(policy)["needs"] == [ENVIRONMENT]


@pytest.mark.parametrize("shape", ["value", "class", "motion"])
@pytest.mark.parametrize("materials", [
    ["series"], ["table"], ["table", "series"],
])
def test_control_without_environment(
    materials: list[str], shape: str
) -> None:
    """
    シミュレータの無い空調の制御では, 記録だけから学ぶ式の例が入り, 環境があれ
    ば強化学習のテンプレートで学べることも伝える. 役割を選んだ後は, 選んだテンプレートについて
    伝える. 合うテンプレートは無いと選べば, 使わない答えのある予測のテンプレートより先に, 環境
    だけが足りない強化学習のテンプレートを伝える
    """
    problem = shaped_problem()
    for axis, values in zip(AXES, (["behavior"], materials, [shape],
                                   ["reward"])):
        problem = answer(problem, f"{PART}.{axis}", values)
    assert get_value(problem, ROLE) == COMPOSE
    support = form_support(problem)
    assert_sound(support, problem)
    policy = [{"role": "effect", "role_name": "強化学習", "kind": None,
               "unused": {}}]
    assert support["needs"] == []
    assert any("「環境やシミュレータ」も選ぶと、「強化学習」のテンプレートで学べます。"
               in text for text in support["next"])

    # 近いテンプレートはどれも選べる. 選んだテンプレートについて伝える
    choices = next(item["choices"] for item in questions(problem)
                   if item["id"] == ROLE)
    for role in [item["value"] for item in choices]:
        chosen = answer(problem, ROLE, role)
        support = form_support(chosen)
        assert_sound(support, chosen)
        if role == COMPOSE:
            assert support["needs"] == []
            assert support["text"].startswith("報酬の付いた記録だけから")
        elif role in ("effect", OWN):
            assert support["templates"] == policy
            assert support["needs"] == [ENVIRONMENT]
        else:
            assert {item["role"] for item in support["templates"]} == {role}
            assert support["needs"] == []
            assert "環境やシミュレータ" not in support["text"]


def test_only_lack_is_always_told() -> None:
    """
    環境さえあれば答えの全てに合う課題では, 答えの全てに合うほかのテンプレートが
    無い限り, 強化学習のテンプレートと, 環境が足りないことを必ず伝える
    """
    policy = next(row for row in TEMPLATES if row["skeleton"] == "policy")
    seen = 0
    for keeps, materials, shapes, clues in product(
        policy["keeps"], (["table"], ["series"], ["table", "series"]),
        policy["shapes"], policy["clues"]
    ):
        problem = formed_problem([keeps], materials, [shapes], [clues])
        support = form_support(problem)
        assert_sound(support, problem)
        if support["status"] == "ready":
            assert "強化学習" not in support["text"], problem
            continue
        assert [item["role_name"] for item in support["templates"]] == [
            "強化学習"
        ], problem
        assert support["needs"] == [ENVIRONMENT], problem
        assert "「環境やシミュレータ」が無いと" in support["text"], problem
        seen += 1
    assert seen > 40


def test_chosen_role_keeps_better_template() -> None:
    """
    近いだけのテンプレートを選んだ後も, 答えの全てに合うテンプレートがあれば, そちらを
    伝える (合うテンプレートが無いとは言わない)
    """
    problem = shaped_problem("solution", "table", "value", "reward")
    assert form_support(problem)["status"] == "ready"
    chosen = answer(problem, ROLE, "effect")
    support = form_support(chosen)
    assert_sound(support, chosen)
    assert support["status"] == "ready"
    assert [item["role"] for item in support["templates"]] == ["predict"]


def test_environment_goes_with_observations() -> None:
    """
    環境と一緒に使う表を, どちらか 1 つだけなら使えるとは言わない (出力
    どうしを整合させる条件があるので, 段に分けない課題)
    """
    problem = formed_problem(["behavior", "finding"],
                             ["table", "environment"], ["value", "score"],
                             ["reward", "experiment"], traits=["mixed"])
    support = form_support(problem)
    assert_sound(support, problem)
    assert "(行動の効果の見積もり、強化学習)" in support["text"]
    assert "入力データの「表」「環境やシミュレータ」は" not in support["text"]
    assert "手がかりの「報酬や目的関数」「実験や介入の記録」は" in (
        support["text"]
    )


@pytest.mark.parametrize("collect, status", [
    ("simulator", "ready"), ("online", "ready"), ("log", "partial"),
    (None, "partial"),
])
def test_collecting_in_environment_is_enough(
    collect: Optional[str], status: str
) -> None:
    """
    環境で試して集めると答えていれば, 入力データに環境を選んでいなくても足りない
    とは言わない. 確認と役割の選択肢の文も同じ判断にする
    """
    problem = answer(policy_answers("series"), ROLE, "effect")
    problem = answer(problem, f"{PART}.collect", collect)
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == status
    lacking = status == "partial"
    assert support["needs"] == ([ENVIRONMENT] if lacking else [])
    assert lacking == bool(lacking_needs(problem, "effect"))
    assert lacking == any(item["id"] == ROLE for item in check(problem))
    choices = next(item["choices"] for item in questions(problem)
                   if item["id"] == ROLE)
    assert lacking == any("学べません" in choice.get("note", "")
                          for choice in choices)


@pytest.mark.parametrize("materials", [
    ("image", "environment"), ("image", "series", "environment"),
])
def test_policy_does_not_read_images(materials: tuple) -> None:
    """
    カメラを見て動くロボットの課題には, 環境があっても, 画像の観測はまだ
    使えないと伝える
    """
    problem = policy_answers(*materials)
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "partial" and support["needs"] == []
    assert states(support)["materials", "image"] == "apart"
    assert support["text"].endswith(
        "観測に使えるのは数値の並びだけで、画像や点群はまだ使えません。"
    )


def test_names_match_the_choices() -> None:
    """
    テンプレートの名前は, 役割の問いの選択肢の名前と同じになる (強化学習と効果の
    見積もりは, 役割の値が同じ)
    """
    for keeps, materials, shapes, clues in product(
        (["behavior"], ["finding"], ["model"], ["behavior", "finding"]),
        (None, ["table"], ["environment"], ["table", "environment"]),
        (["value"], ["motion"], ["score"], ["value", "score"]),
        (["reward"], ["experiment"], ["reward", "experiment"])
    ):
        problem = formed_problem(keeps, materials, shapes, clues)
        support = form_support(problem)
        assert_sound(support, problem)
        for item in support["templates"]:
            assert item["role_name"] == role_name(problem, item["role"]), (
                problem
            )


def test_template_names_are_complete() -> None:
    """
    どのテンプレートにも, 学ぶことの短い名前がある (役割の名前と同じになるものを
    除く)
    """
    pairs = {(row["skeleton"], row["output"]) for row in SINGLE_ROWS}
    assert {pair for pair in pairs if pair not in LEARNED_NAMES} == {
        ("rank", "ranking"), ("group", "cluster")
    }
    assert set(LEARNED_NAMES) <= pairs
    assert set(LIMITS) <= pairs and set(UNREAD) <= pairs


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
    合うテンプレートの無い課題の要約の文に, 何が足りないかを足す. 学ばない課題には,
    学習のコードを用意するようには伝えない. 合う課題の要約は増えない
    """
    lines = describe(answer(shaped_problem(*UNIQUE["写真から深度"]), ROLE,
                            OWN))
    assert "学習のコード: 合うテンプレートが無いので、自分で用意する。" in lines
    assert any(line.startswith("テンプレートの状況: ") and "位置ごとの値" in line
               for line in lines)
    untrained = describe(answer(
        shaped_problem("solution", "graph", "order", "unlearned"), ROLE, OWN
    ))
    assert "学習のコード: 学ばない課題なので、要らない。" in untrained
    assert not [line for line in untrained if "テンプレート" in line]
    plain = shaped_problem("answers", "table", "class", "labels")
    assert not [line for line in describe(plain) if "テンプレート" in line]

    # 近いテンプレートがあるときは, 合うテンプレートが無いことを 2 行とも言わない
    near = describe(answer(answer(plain, f"{PART}.clues",
                                  ["labels", "formula"]), ROLE, OWN))
    assert "学習のコード: 答えの全てに合うテンプレートが無いので、自分で用意する。"\
        in near
    assert any(line.startswith("テンプレートの状況: 「予測する」のテンプレート")
               for line in near)

    # 段に分ければ学べるときは, 分け方も残す
    split = answer(answer(plain, f"{PART}.shapes", ["class", "value"]),
                   ROLE, OWN)
    assert any(line.startswith("テンプレートの状況: ") and "段に分ければ" in line
               for line in describe(split))

    # 合うテンプレートがあるのに使わないと決めたとき
    chosen = answer(plain, ROLE, OWN)
    assert get_value(chosen, ROLE) == OWN
    assert "学習のコード: テンプレートを使わずに、自分で用意する。" in describe(chosen)
