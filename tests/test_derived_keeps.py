"""
成果物の答えだけがテンプレートと違う課題で, 学習のコードを書き出せて, その
モデルを使って自分ですることを必ず伝えることを確認するテスト
"""

from itertools import product
from pathlib import Path

import pytest

from ml_quest import (
    answer, apply_type, check, example_problem, form_support, get_value,
    make_project, new_problem, questions
)
from ml_quest.form import (
    AXES, KEEPS, OWN, TEMPLATES, WIDER_TEMPLATES, exact_templates, is_exact,
    short_label, with_derived
)
from ml_quest.problem import set_value
from ml_quest.questions import PART
from ml_quest.support import DERIVED_STEPS
from test_content_skeleton import content_problem
from test_form import PLAIN, ROLE, shaped_problem
from test_support import assert_sound, formed_problem, states

# 注意の文の始まり
HEAD = "学習のコードが作るのは、"

# 表の列
COLUMNS = ["heat", "speed", "width", "wave", "strength"]

# モデルを使っても残せないもの (1 件ごとの正しさや出力からは得られない)
NEVER = ("work", "behavior", "representation", "finding")

# 成果物の値から, 画面の言葉
KEEP_NAMES = {item["value"]: short_label(item) for item in KEEPS}

# 成果物, 入力データ, 出すものの形, 手がかりと, 注意の文
CASES = {
    "計算をまねて良い解を探す": (
        ("solution", "table", "series", "simulation"),
        "学習のコードが作るのは、「時系列や波形」を出すモデルです。そのモデル"
        "の出力がそのまま「良い解」にならないときは、出力を使って自分で求めて"
        "ください。"),
    "文の良さの点数を後で使う": (
        ("foundation", "text", "score", "labels"),
        "学習のコードが作るのは、「スコア」を出すモデルです。「後の開発で使う"
        "もの」がデータセットやベンチマークなどのときは、そのモデルを使って"
        "自分で用意してください。"),
    "書類の仕分けをシステムに入れる": (
        ("system", "text", "class", "labels"),
        "学習のコードが作るのは、「クラス」を出すモデルです。「複数の部品をつ"
        "ないだシステム」は、そのモデルを部品に使って自分で組み立てて"
        "ください。"),
    "測れない量を推定する": (
        ("scene", "table", "value", "labels"),
        "学習のコードが作るのは、「連続値」を出すモデルです。そのモデルの出力"
        "がそのまま「観測の元になった状態」にならないときは、出力を使って自分"
        "で求めてください。"),
}


def data_problem(material: str, keep: str, root: Path) -> dict:
    """
    データの列だけが決まった, 段の問いに何も答えていない問題の設定を作る
    関数

    Parameters
    ----------
    material: str
        入力データ (text なら文のデータを入れる)
    keep: str
        成果物 (データを置くフォルダの名前に使う)
    root: Path
        データを置く場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    if material == "text":
        folder = root / keep
        folder.mkdir()
        problem = content_problem("text", folder)
    else:
        problem = example_problem("解約の引き止め")
        for key in ("data", "information"):
            problem.pop(key, None)
        problem = answer(problem, "information.columns", COLUMNS)
    problem["ml"]["parts"] = [{}]
    problem["action"].pop("decision", None)

    return answer(problem, "issue.kind", "build")


def answered_problem(problem: dict, values: tuple) -> dict:
    """
    課題の形の部品に画面と同じ順に答え, 残りの必須の問いにも答える関数

    Parameters
    ----------
    problem: dict
        問題の設定 (data_problem の結果)
    values: tuple
        成果物, 入力データ, 出すものの形, 手がかりの値

    Returns
    ----------
    problem: dict
        必須の問いに全て答えた問題の設定
    """
    for axis, value in zip(AXES, values):
        problem = answer(problem, f"{PART}.{axis}", [value])
    column = get_value(problem, "information.columns")[-1]
    classes = get_value(problem, f"{PART}.output") == "class"
    given = {f"{PART}.target.column": column, f"{PART}.method": "scratch",
             f"{PART}.task": "classification" if classes else "regression",
             "information.known": ["text"] if values[1] == "text"
             else COLUMNS[:3]}
    for _ in range(12):
        left = [item for item in questions(problem) if item["applies"]
                and item["required"] and not item["answered"]]
        if not left:
            break
        item = left[0]
        value = given.get(item["id"], item["choices"][0]["value"]
                          if item["choices"] else "試しの答え")
        problem = answer(problem, item["id"], value)

    return problem


def test_table_has_one_place_to_edit() -> None:
    """
    自分で求めるものはテンプレートの表の行だけで決まり, 成果物と重ならず, どの
    値にも画面の文がある. 正解か計算の結果をまねて学ぶテンプレートだけが持つ (人の
    実演をまねるテンプレートが残すのは方策なので, 持たない)
    """
    found = {(row["skeleton"], row["kind"]) for row in WIDER_TEMPLATES}
    assert found == {
        ("column", "column"), ("items", "mask"), ("items", "point_cloud"),
        ("assembly", "text"), ("assembly", "segments"),
        ("assembly", "audio"), ("assembly", "array")
    }
    for row in TEMPLATES:
        derived = set(row.get("derived", ()))
        assert not derived & {*row["keeps"], *NEVER}, row
        assert derived <= set(DERIVED_STEPS), row
        assert bool(derived) == (
            (row["skeleton"], row["kind"]) in found
            and "behavior" not in row["keeps"]
        ), row


@pytest.mark.parametrize("name", CASES)
def test_case_is_exported(name: str, tmp_path: Path) -> None:
    """
    画面の順に答えていくとテンプレートが決まり, 注意が出て, 学習のコードを書き出せる.
    コードは, 成果物が「1 件ごとの答え」のときと同じ
    """
    values, note = CASES[name]
    problem = answered_problem(
        data_problem(values[1], values[0], tmp_path), values
    )
    assert get_value(problem, ROLE) == "predict"
    assert get_value(problem, f"{PART}.keeps") == [values[0]]
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "ready"
    assert support["notes"] == [note]
    assert support["text"].endswith(f"で、学習のコードを書き出せます。{note}")

    # テンプレートが使わない答えがあるとは言わない
    found = check(problem)
    assert not [item for item in found if item["level"] == "error"]
    assert not [item for item in found if item["id"] == ROLE]

    # 学習のコードは, 成果物を変えただけでは変わらない
    plain = answer(problem, f"{PART}.keeps", ["answers"])
    assert form_support(plain)["notes"] == []
    codes = []
    for number, item in enumerate((problem, plain)):
        project = tmp_path / f"project{number}"
        written = make_project(item, project)
        assert "train.py" in [Path(file).name for file in written]
        codes.append((project / "train.py").read_text(encoding="utf-8"))
    assert codes[0] == codes[1]


def test_every_derived_answer_is_ready() -> None:
    """
    自分で求めれば残せるものは, 表のどの組でも使えて, 必ず注意に名前が出る.
    成果物まで合うテンプレートがある組では, そちらだけを使い, 注意は出さない
    """
    derived = 0
    for row in WIDER_TEMPLATES:
        for keep, material, shape, clue in product(
            row["derived"], row["materials"], row["shapes"], row["clues"]
        ):
            # 要る入力データがあるテンプレートでは, それも一緒に選ぶ
            needed = row.get("needs", {}).get("materials", ())
            materials = list(dict.fromkeys([material, *needed]))
            problem = formed_problem([keep], materials, [shape], [clue])
            support = form_support(problem)
            assert_sound(support, problem)
            assert support["status"] == "ready", problem
            notes = [note for note in support["notes"]
                     if note.startswith(HEAD)]
            strict = any(is_exact(one, {
                "keeps": [keep], "materials": materials, "shapes": [shape],
                "clues": [clue]
            }) for one in TEMPLATES)
            assert len(notes) == (not strict), problem
            assert all(f"「{KEEP_NAMES[keep]}」" in note and "自分で" in note
                       for note in notes), problem
            derived += not strict
    assert derived > 100


@pytest.mark.parametrize("keep", NEVER)
def test_other_keeps_are_not_promised(keep: str) -> None:
    """
    モデルを使っても残せないものは, 学習のコードを書き出せるとは言わない.
    自分で求めれば残せるものと一緒に選んでも同じ
    """
    for material, shape in (("table", "class"), ("table", "value"),
                            ("image", "class"), ("wave", "located")):
        for keeps in ([keep], [keep, "solution"]):
            problem = formed_problem(keeps, [material], [shape], ["labels"])
            support = form_support(problem)
            assert support["status"] == "partial", problem
            assert support["notes"] == []
            assert states(support)["keeps", keep] != "used"
        settled = shaped_problem(keep, material, shape, "labels")
        assert get_value(settled, ROLE) is None


@pytest.mark.parametrize("material, shape, clue", [
    ("table", "score", "self"), ("table", "order", "labels"),
    ("table", "set", "self"), ("table", "value", "experiment"),
    ("environment", "motion", "reward"),
])
def test_other_templates_are_not_reused(
    material: str, shape: str, clue: str
) -> None:
    """
    成果物が変わると学ぶことも変わるテンプレート (異常の検知, 並び順, グループ,
    効果, 強化学習) は, 成果物だけが違っても使えるとは言わない
    """
    support = form_support(shaped_problem("system", material, shape, clue))
    assert support["status"] == "partial"
    assert support["notes"] == []


def test_other_answers_must_all_fit() -> None:
    """
    成果物のほかにも合わない答えがあれば, 使えるとは言わない
    """
    base = {"keeps": ["solution"], "materials": ["table"],
            "shapes": ["series"], "clues": ["simulation"]}
    for axis, values in (("clues", ["simulation", "formula"]),
                         ("materials", ["table", "graph"]),
                         ("traits", ["lawful"]),
                         ("keeps", ["solution", "施策の一覧"])):
        problem = formed_problem(**{**base, axis: values})
        support = form_support(problem)
        assert_sound(support, problem)
        assert support["status"] == "partial", values
        assert support["notes"] == []


@pytest.mark.parametrize("case", PLAIN)
def test_plain_answers_get_no_note(case: tuple) -> None:
    """
    成果物まで合うテンプレートがある課題では, そのテンプレートだけを使い, 注意を
    足さない
    """
    *values, role, kind = case
    problem = shaped_problem(*values)
    answers = {axis: value and [value] for axis, value in zip(AXES, values)}
    assert with_derived(answers, TEMPLATES, WIDER_TEMPLATES) == list(TEMPLATES)
    assert {(row["role"], row["kind"]) for row in exact_templates(answers)
            } == {(role, kind)}
    assert not [note for note in form_support(problem)["notes"]
                if note.startswith(HEAD)]


def test_kept_and_derived_together() -> None:
    """
    そのまま残せるものと, 自分で求めるものを一緒に選べて, 注意には自分で
    求めるものだけを出す
    """
    problem = shaped_problem("answers", "table", "value", "labels")
    problem = answer(problem, f"{PART}.keeps", ["answers", "solution"])
    support = form_support(problem)
    assert support["status"] == "ready"
    assert get_value(problem, f"{PART}.target.kind") == "column"
    assert "「良い解」にならないときは" in support["notes"][0]
    assert "「1 件ごとの答え」" not in "".join(support["notes"])

    # 手で書いたファイルの, 同じ値の重なり
    twice = form_support(formed_problem(
        ["solution", "solution"], ["image"], ["class", "class"], ["labels"]
    ))
    assert twice["notes"] == [
        "学習のコードが作るのは、「クラス」を出すモデルです。そのモデルの出力"
        "がそのまま「良い解」にならないときは、出力を使って自分で求めて"
        "ください。"
    ]


@pytest.mark.parametrize("kind, output", [
    ("demand", "distribution"), ("column", "distribution")
])
def test_saved_choice_is_kept(kind: str, output: str) -> None:
    """
    前に近いテンプレートから自分で選んだ正解の種類は, 読んでも, ほかの部品に答え
    直しても消えず, 選択肢にも残る
    """
    problem = formed_problem(
        ["foundation"], ["table"], ["distribution"], ["labels"],
        role="predict", target={"kind": kind, "source": "column"},
        output=output
    )
    again = answer(problem, f"{PART}.shapes", ["distribution"])
    assert again == problem
    item = next(item for item in questions(problem)
                if item["id"] == f"{PART}.target.kind")
    assert {"column", "demand"} <= {
        choice["value"] for choice in item["choices"]
    }

    # 選んだテンプレートが成果物を使わないことは, 確認が伝える
    texts = [item["message"] for item in check(problem)
             if item["id"] == ROLE]
    assert len(texts) == (kind == "demand")
    assert all("「後の開発で使うもの」を使いません" in text
               for text in texts)


@pytest.mark.parametrize("before, axis, after", [
    (("solution", "table", "value", "labels"), "clues", ["simulation"]),
    (("solution", "table", "value", "labels"), "keeps", ["system"]),
    (("solution", "table", "value", "labels"), "keeps",
     ["answers", "solution"]),
    (("system", "series", "value", "self"), "clues", ["simulation"])
])
def test_changed_answer_replaces_the_template(
    before: tuple, axis: str, after: list
) -> None:
    """
    部品を答え直すと, 自動で決まった前のテンプレートは残らず, 初めからその答えに
    した問題と同じテンプレートになる
    """
    problem = shaped_problem(*before)
    assert form_support(problem)["status"] == "ready"
    changed = answer(problem, f"{PART}.{axis}", after)
    fresh = new_problem("試し")
    for key, value in (("issue.kind", "build"), ("ml.use", True)):
        fresh = answer(fresh, key, value)
    for name, value in zip(AXES, before):
        fresh = answer(fresh, f"{PART}.{name}",
                       after if name == axis else [value])
    for name in ("target.kind", "target.source", "output"):
        key = f"{PART}.{name}"
        assert get_value(changed, key) == get_value(fresh, key)
    assert form_support(changed) == form_support(fresh)


def test_parts_written_as_a_mapping_can_be_read() -> None:
    """
    段の並びを, 番号をキーにした辞書で書いたファイルでも, 問いを並べられる
    """
    problem = formed_problem(["solution"], ["table"], ["value"], ["labels"])
    problem["ml"]["parts"] = {"0": problem["ml"]["parts"][0]}
    assert questions(problem)


@pytest.mark.parametrize("shape", ["series", "value"])
def test_forecast_does_not_recover_a_state(shape: str) -> None:
    """
    正解の無い時系列から雑音の無い信号などを取り出す課題に, 先の値を予測する
    テンプレートで書き出せるとは言わない
    """
    support = form_support(shaped_problem("scene", "series", shape, "self"))
    assert support["status"] == "partial"

    # 本当の状態を測った記録があれば, 値の予測として学べる
    measured = shaped_problem("scene", "series", shape, "labels")
    assert form_support(measured)["status"] == "ready"


@pytest.mark.parametrize("keep", ["solution", "system"])
def test_type_keeps_the_answer(keep: str) -> None:
    """
    型を選んでも, その型のモデルを使って自分で求めるものの答えは消えない
    """
    problem = answer(new_problem("試し"), "ml.use", True)
    problem = answer(problem, f"{PART}.keeps", [keep])
    typed = apply_type(problem, 0, "classification")
    assert get_value(typed, f"{PART}.keeps") == [keep]


def test_own_choice_stays() -> None:
    """
    自分で選んだ「合うテンプレートは無い」は, 使えるテンプレートがあっても変わらない
    """
    problem = shaped_problem("solution", "table", "series", "simulation")
    problem = answer(problem, ROLE, OWN)
    problem = answer(problem, f"{PART}.shapes", ["value"])
    assert get_value(problem, ROLE) == OWN


def test_act_is_not_turned_into_prediction() -> None:
    """
    観測から動作を決める役割を選び, 成果物を答えていない課題を, 予測の
    テンプレートに決めない
    """
    problem = answer(new_problem("試し"), "ml.use", True)
    problem = answer(problem, ROLE, "act")
    for axis, value in (("materials", "table"), ("shapes", "class"),
                        ("clues", "labels")):
        problem = answer(problem, f"{PART}.{axis}", [value])
    assert get_value(problem, ROLE) == "act"
    assert form_support(problem)["status"] == "partial"


def test_unlearned_shape_is_still_told() -> None:
    """
    出力の形を 1 つ選んだために学ばない形は, 成果物が違っても確認で
    伝える. 成果物を使わないとは言わない
    """
    problem = shaped_problem("system", "image", "class", "labels")
    problem = answer(problem, f"{PART}.shapes", ["class", "value"])
    set_value(problem, f"{PART}.output", "class")
    found = {item["id"]: item["message"] for item in check(problem)
             if item["id"] in (ROLE, f"{PART}.output")}
    assert list(found) == [f"{PART}.output"]
    assert "出すものの形の「連続値」は学びません" in found[f"{PART}.output"]


@pytest.mark.parametrize("keeps", [["solution"], ["answers", "solution"]])
def test_stages_need_no_sharing(keeps: list) -> None:
    """
    どの段のテンプレートも成果物の全てを受けるなら, 段ごとに選び直させず, 自分
    で求めることを 1 回だけ伝える
    """
    problem = formed_problem(keeps, ["image"], ["class", "dense"], ["labels"])
    support = form_support(problem)
    assert_sound(support, problem)
    assert support["status"] == "stages"
    assert all(stage["keeps"] == [] for stage in support["stages"])
    assert "成果物が" not in support["text"]
    assert support["text"].count("自分で求めてください。") == 1
    assert "段のモデルの出力がそのまま「良い解」にならないときは" in (
        support["text"]
    )


@pytest.mark.parametrize("keeps, told", [
    (["solution"], False), (["answers", "solution"], False),
    (["system"], True),
])
def test_stages_prefer_the_whole_fit(keeps: list, told: bool) -> None:
    """
    段の数が同じなら, 成果物まで合うテンプレート (良い解を残す需要の予測) を
    使う. その段があれば, 良い解を自分で求めるようには言わない
    """
    support = form_support(formed_problem(
        keeps, ["table"], ["class", "value"], ["labels"]
    ))
    assert support["status"] == "stages"
    assert [stage["shapes"] for stage in support["stages"]] == [["class"],
                                                                ["value"]]
    assert ("需要だけです。" in support["text"]) == (not told)
    assert ("自分で" in support["text"]) == told


def test_derived_is_not_a_reason_to_split() -> None:
    """
    段に分ける理由には, テンプレートが使わない答えだけを挙げ, 自分で求めれば残せる
    ものは挙げない
    """
    text = form_support(formed_problem(
        ["model", "system"], ["table"], ["score", "distribution"],
        ["simulation", "experiment"]
    ))["text"]
    assert "そのテンプレートでは、手がかりの「実験や介入の記録」が使えません。" in text
    assert "「複数の部品をつないだシステム」は、段のモデルを部品に" in text


@pytest.mark.parametrize("material, shape, absent", [
    ("graph", "class", "入力データの「グラフ」"),
    ("table", "latent", "出すものの形の「潜在ベクトル」"),
])
def test_missing_part_is_not_blamed_on_keeps(
    material: str, shape: str, absent: str
) -> None:
    """
    使えない理由がほかの答えだけなら, 成果物のテンプレートが無いとは言わない
    """
    text = form_support(formed_problem(["system"], [material], [shape],
                                       ["labels"]))["text"]
    assert f"{absent}に対応するテンプレートは、まだ 1 つもありません。" in text
    assert "複数の部品をつないだシステム" not in text
