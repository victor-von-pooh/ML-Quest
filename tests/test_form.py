"""
課題の形 (成果物, 入力データ, 出すものの形, 手がかりなど) からテンプレートを
決め, 合うテンプレートが無い課題では学習のコードを書き出さないことを確認するテスト
"""

import copy
from itertools import product
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    EXAMPLES, answer, apply_type, check, describe, example_problem,
    form_support, get_value, handoff, make_project, new_problem, part_types,
    project_error, project_finding, questions, section_titles,
    skeleton_type, stage_needs, with_base
)
from ml_quest.form import (
    AXES, AXIS_CHOICES, COMPOSE, DECIDING, OWN, TEMPLATES, exact_templates,
    missing_needs, near_templates, needs_text, short_label, uncovered
)
from ml_quest.problem import (
    PART_SETTLED, answer_version, content_kind_of, dataset_answer_version,
    set_value, upgrade_problem
)
from ml_quest.questions import (
    BY_ID, CHOICES_KEYS, COLLECTS, OUTPUTS, PART, ROLES, TARGET_KINDS,
    TARGET_SOURCES
)
from ml_quest.skeleton import SKELETON_TYPES
from test_parts import umbrella_problem

ROLE = f"{PART}.role"

# テンプレートごとの, ふつうの答え方 (成果物, 入力データ, 出すものの形,
# 手がかり) と, 自動で入る役割と正解の種類
PLAIN = [
    ("answers", "table", "class", "labels", "predict", "column"),
    ("answers", "series", "value", "self", "predict", "column"),
    ("model", "image", "class", "labels", "predict", "column"),
    ("answers", "table", "value", "simulation", "predict", "column"),
    ("answers", "events", "score", "self", "predict", "anomaly"),
    ("solution", "table", "value", "labels", "predict", "demand"),
    ("answers", "image", "dense", "labels", "predict", "mask"),
    ("scene", "capture", "three_d", "labels", "predict", "point_cloud"),
    ("work", "text", "text", "labels", "predict", "text"),
    ("work", "text", "program", "labels", "predict", "text"),
    ("work", "image", "drawing", "labels", "predict", "text"),
    ("answers", "image", "graph", "labels", "predict", "text"),
    ("answers", "text", "plan", "labels", "predict", "text"),
    ("answers", "wave", "located", "labels", "predict", "segments"),
    ("scene", "wave", "series", "labels", "predict", "audio"),
    ("answers", "field", "map", "labels", "predict", "array"),
    ("foundation", "field", "field", "simulation", "predict", "array"),
    ("scene", "signal", "image", "labels", "predict", "array"),
    ("answers", "signal", "series", "labels", "predict", "array"),
    ("answers", "field", "series", "simulation", "predict", "array"),
    ("answers", "image", "distribution", "labels", "predict", "column"),
    ("answers", "image", "located", "labels", "predict", "column"),
    ("work", None, "image", "self", "generate", "image"),
    ("foundation", None, "dataset", "self", "generate", "table"),
    ("answers", "events", "order", "weak", "rank", None),
    ("finding", "table", "set", "self", "group", None),
    ("finding", "table", "score", "experiment", "effect", None),
    ("behavior", "environment", "motion", "reward", "effect", None),
]

# 合うテンプレートも近いテンプレートも無い課題
UNIQUE = {
    "音声の潜在空間": ("representation", "wave", "latent", "self"),
    "写真から深度": ("answers", "image", "map", "labels"),
    "計算の条件の表から場": ("answers", "table", "map", "simulation"),
    "写真を見て報酬で動きを学ぶアーム": ("behavior", "image", "motion",
                         "reward"),
    "ルートを頂点と辺から解く": ("solution", "graph", "order", "reward"),
    "文から 3D の形": ("work", "text", "three_d", "teacher"),
}


def shaped_problem(*values: Optional[str], kind: str = "build") -> dict:
    """
    課題の形の 4 つの部品に答えた問題の設定を作る関数

    Parameters
    ----------
    *values: Optional[str]
        成果物, 入力データ, 出すものの形, 手がかりの値 (None は答え
        ない)
    kind: str = "build"
        課題の種類

    Returns
    ----------
    problem: dict
        問題の設定 (画面と同じ順に 1 つずつ答えたもの)
    """
    problem = answer(new_problem("試し"), "issue.kind", kind)
    problem = answer(problem, "ml.use", True)
    for axis, value in zip(AXES, values):
        if value is not None:
            problem = answer(problem, f"{PART}.{axis}", [value])

    return problem


def finished(problem: dict) -> dict:
    """
    合うテンプレートの無い問題の, 残りの必須の問いに答えた問題の設定を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    problem: dict
        確認の error が無い問題の設定
    """
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"]:
            assert item["kind"] == "text", item["id"]
            problem = answer(problem, item["id"], "試しの答え")

    return problem


def by_id(problem: dict) -> dict:
    """
    問いの識別子から問いを引く辞書を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: dict
        今の答えのもとで要る問い
    """
    items = {item["id"]: item for item in questions(problem)
             if item["applies"]}

    return items


def test_templates_use_known_values() -> None:
    """
    テンプレートの表の値が, 問いの選択肢にあり, 書き出せる型の全てに行がある
    """
    allowed = {axis: {item["value"] for item in choices}
               for axis, choices in AXIS_CHOICES.items()}
    outputs = {item["value"] for item in OUTPUTS}
    sources = {item["value"] for item in TARGET_SOURCES}
    kinds = {item["value"] for item in TARGET_KINDS} | {None}
    roles = {item["value"] for item in ROLES}
    for template in TEMPLATES:
        for axis in (*AXES, "traits"):
            assert set(template[axis]) <= allowed[axis], template
        assert set(template["shapes"].values()) <= outputs
        assert set(template["clues"].values()) <= sources
        also = template.get("also", {})
        assert set(also.get("target.source", ())) <= sources
        assert set(also.get("collect", ())) <= {
            item["value"] for item in COLLECTS
        }
        assert template["kind"] in kinds and template["role"] in roles

        # 要るものはテンプレートが使う値で, 画面の言葉を替えるのはテンプレートの答えの値だけ
        for axis, needed in template.get("needs", {}).items():
            assert set(needed) <= set(template[axis]), template
        labels = template.get("labels", {})
        assert set(labels) <= {"role", "output"}
        assert set(labels.get("role", ())) <= {template["role"]}
        assert set(labels.get("output", ())) <= set(
            template["shapes"].values()
        )
    # 式で組み立てる型はテンプレートを使わないので, テンプレートの表に無い
    assert {item["skeleton"] for item in TEMPLATES} == (
        set(SKELETON_TYPES) - {"compose"}
    )


@pytest.mark.parametrize("case", PLAIN)
def test_plain_answers_settle(case: tuple) -> None:
    """
    ふつうの答え方では, 役割と細かい答えが自動で入り, 部品の問いを
    重ねて聞かない
    """
    *values, role, kind = case
    problem = shaped_problem(*values)
    assert get_value(problem, ROLE) == role
    assert get_value(problem, f"{PART}.target.kind") == kind
    assert get_value(problem, f"{PART}.output") is not None
    assert get_value(problem, f"{PART}.target.source") is not None
    items = by_id(problem)
    assert not any(items[f"{PART}.{axis}"]["ask"] for axis in AXES
                   if axis != "keeps")
    assert not [item for item in check(problem) if item["id"] == ROLE]


@pytest.mark.parametrize("name", UNIQUE)
def test_unique_problem_has_no_code(name: str, tmp_path: Path) -> None:
    """
    近いテンプレートも無い課題では, 式で組み立てるか, 合うテンプレートは無いかを選んでもら
    う. 合うテンプレートは無いを選んだ課題では, テンプレート向けの細かい問いを出さず, 学習
    のコードを書き出さず, 後ろの段階を要らないとする. 直す所としても伝えない
    """
    problem = shaped_problem(*UNIQUE[name])
    assert get_value(problem, ROLE) is None
    assert [item["value"] for item in by_id(problem)[ROLE]["choices"]
            ] == [COMPOSE, OWN]
    problem = answer(problem, ROLE, OWN)
    items = by_id(problem)
    for key in ("unit", "output", "target.source", "target.kind", "method",
                "evaluation.metric"):
        assert f"{PART}.{key}" not in items, key

    # 何を出し, 何と比べ, どうなれば成功かは, テンプレートが無くても必須
    for key in (f"{PART}.what", f"{PART}.baseline", "verification.success"):
        assert items[key]["required"], key
    assert items[f"{PART}.baseline"]["title"] == "比べる相手は何ですか"
    assert items[f"{PART}.checks"]["ask"]
    assert section_titles(problem)[8] == "確かめ方"

    # 必須の問いに答えれば, 残る error は無い
    problem = finished(problem)
    assert not [item for item in check(problem) if item["level"] == "error"]
    assert "合うテンプレートが無い" in str(project_error(problem))
    assert project_finding(problem) is None
    assert skeleton_type(problem) is None
    needs = stage_needs(problem).values()
    assert not any(item["needed"] for item in needs)
    assert all("自分で用意する" in item["reason"] for item in needs)
    with pytest.raises(ValueError, match="合うテンプレートが無い"):
        make_project(problem, tmp_path / "project")
    assert not (tmp_path / "project").exists()


def test_unique_handoff_keeps_form() -> None:
    """
    合うテンプレートの無い課題の受け渡しは, 課題の形の答えを画面の言葉と一緒に
    持ち, 学習と意思決定の値は空
    """
    problem = answer(shaped_problem(*UNIQUE["音声の潜在空間"]), ROLE, OWN)
    problem = finished(answer(problem, f"{PART}.held", ["subject", "方言"]))
    stages = handoff(problem)
    form = stages["form"]
    assert form["own"] is True
    texts = {item["id"]: item["texts"] for item in form["items"]}
    assert texts[f"{PART}.keeps"] == ["表現"]
    assert texts[f"{PART}.held"] == ["人や個体", "方言"]
    assert set(stages["training"].values()) == {None, OWN}
    assert stages["training"]["monitor"] is None
    assert stages["inference"]["decision"] is None
    lines = describe(problem)
    assert "成果物: 表現。" in lines
    assert "隠して確かめるもの: 「人や個体」「方言」。" in lines
    assert "比べる相手: 試しの答え。" in lines
    assert any(line.startswith("学習のコード: ") for line in lines)


def test_unused_answers_are_shown() -> None:
    """
    近いテンプレートが使わない答えを含むときは, 役割を自動で入れず, 使わない答えを
    選択肢に添える. 選んだ後は確認の warning で伝える
    """
    # 再描画の誤差で学ぶ 3D (点群のテンプレートは正解の点群と比べて学ぶ)
    problem = shaped_problem("model", "capture", "three_d", "formula")
    assert get_value(problem, ROLE) is None
    role = by_id(problem)[ROLE]
    assert role["required"] and not role["answered"]
    notes = {item["value"]: item.get("note") for item in role["choices"]}
    assert set(notes) == {"predict", COMPOSE, OWN}
    assert "手がかりの「数式や観測の仕組み」" in notes["predict"]
    assert notes[OWN] is None and notes[COMPOSE] is None

    chosen = answer(problem, ROLE, "predict")
    found = [item for item in check(chosen) if item["id"] == ROLE]
    assert [item["level"] for item in found] == ["warning"]
    assert "式や観測の仕組み" in found[0]["message"]


def test_own_words_are_not_ignored() -> None:
    """
    自分の言葉の答えがあるときも, 役割を自動で入れない
    """
    problem = shaped_problem("answers", "table", "class")
    problem = answer(problem, f"{PART}.clues", ["labels", "専門家の口伝"])
    assert get_value(problem, ROLE) is None
    notes = [item.get("note") for item in by_id(problem)[ROLE]["choices"]
             if item["value"] == "predict"]
    assert notes == ["このテンプレートが使わない答え: 手がかりの「専門家の口伝」"]


def test_role_follows_changed_answers() -> None:
    """
    課題の形の答えを直すと, 選べなくなった役割と細かい答えは消え, 近いテンプレート
    が出てくれば決まり直す
    """
    problem = shaped_problem("answers", "table", "class", "labels")
    assert get_value(problem, f"{PART}.output") == "class"
    problem = answer(problem, f"{PART}.shapes", ["value"])
    assert get_value(problem, f"{PART}.output") == "value"

    problem = answer(problem, f"{PART}.shapes", ["latent"])
    assert get_value(problem, ROLE) is None
    problem = answer(problem, f"{PART}.shapes", ["class"])
    assert get_value(problem, ROLE) == "predict"


def test_own_can_be_chosen_and_kept() -> None:
    """
    合うテンプレートがあっても「合うテンプレートは無い」を選べて, 他の答えを直しても残る
    """
    problem = shaped_problem("answers", "table", "class", "labels")
    problem = answer(problem, ROLE, OWN)
    problem = answer(problem, f"{PART}.shapes", ["value"])
    assert get_value(problem, ROLE) == OWN


@pytest.mark.parametrize("axis", ["keeps", "shapes", "clues"])
def test_cleared_answer_clears_settled_role(axis: str) -> None:
    """
    答えから決まった役割は, その答えを空に戻すと消え, 答え直せば決まり直す
    """
    key = f"{PART}.{axis}"
    problem = shaped_problem("answers", "table", "class", "labels")
    value = get_value(problem, key)
    problem = answer(problem, key, None)
    assert get_value(problem, ROLE) is None
    assert get_value(answer(problem, key, value), ROLE) == "predict"

    # 「合うテンプレートは無い」も, 空に戻してから別の形を選べば残らない
    own = shaped_problem("answers", "table", "latent", "labels")
    own = answer(own, f"{PART}.shapes", None)
    assert get_value(answer(own, f"{PART}.shapes", ["class"]),
                     ROLE) == "predict"


def test_order_of_answers_does_not_matter() -> None:
    """
    入力データを最後に答えても, 先に答えたときと同じ役割になる
    """
    first = shaped_problem("answers", "table", "value", "self")
    last = answer(shaped_problem("answers", None, "value", "self"),
                  f"{PART}.materials", ["table"])
    assert get_value(first, ROLE) == get_value(last, ROLE)


@pytest.mark.parametrize("case", [
    ({"role": "act", "output": "action", "target.source": "human"},
     "order", "human"),
    ({"role": "generate", "target.kind": "text", "output": "text",
      "target.source": "self"}, "text", "self"),
])
def test_old_role_without_template_is_kept(case: tuple) -> None:
    """
    テンプレートの表に無い役割を選んだ前からの問題に, 出すものの形と手がかりを
    足しても, 役割は消えず, 食い違いとも言わない
    """
    saved, shape, clue = case
    problem = answer(new_problem("試し"), "ml.use", True)
    for name, value in saved.items():
        set_value(problem, f"{PART}.{name}", value)
    problem = answer(problem, f"{PART}.shapes", [shape])
    problem = answer(problem, f"{PART}.clues", [clue])
    for name, value in saved.items():
        assert get_value(problem, f"{PART}.{name}") == value, name
    assert saved["role"] in [
        choice["value"] for choice in by_id(problem)[ROLE]["choices"]
    ]
    assert not [item for item in check(problem) if item["id"] == ROLE]


@pytest.mark.parametrize("extra", [
    ("clues", ["labels", "prior"]), ("traits", ["conditioned"])
])
def test_old_role_survives_answers_one_by_one(extra: tuple) -> None:
    """
    前からの問題の役割は, 部品に 1 つずつ答えて一度 1 つに決まり, その後の
    答えで決まらなくなっても, 選べるうちは消さない
    """
    problem = example_problem("解約の引き止め")
    for axis, value in (("keeps", ["answers"]), ("shapes", ["class"]),
                        ("clues", ["labels"]), extra):
        problem = answer(problem, f"{PART}.{axis}", value)
        assert get_value(problem, ROLE) == "predict"
        assert handoff(problem)["training"]["metric"] is not None


def test_chosen_role_is_not_automatic() -> None:
    """
    自動で入れた役割を自分で選び直すと, 決まらなくなっても残る. 自動で
    入れたことの記録は, 答えのバージョンと確認に出さない
    """
    problem = shaped_problem("answers", "table", "class", "labels")
    chosen = answer(problem, ROLE, "predict")
    assert get_value(problem, f"{PART}.{PART_SETTLED}") == "predict"
    assert get_value(chosen, f"{PART}.{PART_SETTLED}") is None
    assert answer_version(problem) == answer_version(chosen)
    assert dataset_answer_version(problem) == dataset_answer_version(chosen)
    assert check(problem) == check(chosen)

    more = {name: answer(item, f"{PART}.clues", ["labels", "prior"])
            for name, item in (("auto", problem), ("chosen", chosen))}
    assert get_value(more["auto"], ROLE) is None
    assert get_value(more["chosen"], ROLE) == "predict"


@pytest.mark.parametrize("shape", ["located", "class", "value"])
@pytest.mark.parametrize("materials", [
    ["text", "image"], ["image", "table"], ["table", "text", "image"],
    ["series", "image"],
])
def test_joined_materials_settle(materials: list, shape: str) -> None:
    """
    画像, 文, 表の列は 1 件に一緒に使えるので, 値やクラスを当てる課題では
    役割が決まり, 使わない入力データがあるとは伝えない
    """
    problem = answer(shaped_problem("answers", None, None, "labels"),
                     f"{PART}.materials", materials)
    problem = answer(problem, f"{PART}.shapes", [shape])
    assert get_value(problem, ROLE) == "predict"
    role = next(item for item in questions(problem) if item["id"] == ROLE)
    notes = {choice["value"]: choice.get("note")
             for choice in role["choices"]}
    assert notes["predict"] is None
    assert not [item for item in check(problem) if item["id"] == ROLE]


@pytest.mark.parametrize("materials, shape", [
    (["text", "image"], "text"), (["points", "image"], "class"),
    (["points", "table"], "value"),
])
def test_two_contents_do_not_settle(materials: list, shape: str) -> None:
    """
    一緒には使えない 2 つの入力データを受け取る課題には, 片方だけを読むテンプレートを自動で
    入れず, 使わない入力データを選択肢に添える
    """
    problem = answer(shaped_problem("answers", None, None, "labels"),
                     f"{PART}.materials", materials)
    problem = answer(problem, f"{PART}.shapes", [shape])
    assert get_value(problem, ROLE) is None
    role = next(item for item in questions(problem) if item["id"] == ROLE)
    notes = {choice["value"]: choice.get("note")
             for choice in role["choices"]}
    assert "入力データの" in notes["predict"]


def test_image_input_does_not_settle_generation() -> None:
    """
    画像を受け取って画像を出す課題に, 何も受け取らない生成のテンプレートを自動では
    選ばない. 近いテンプレートとして, 使わない答えと一緒に見せる
    """
    problem = shaped_problem("work", "image", "image", "self")
    assert get_value(problem, ROLE) is None
    notes = {choice["value"]: choice.get("note")
             for choice in by_id(problem)[ROLE]["choices"]}
    assert "入力データの「画像」" in str(notes["generate"])


def test_human_labels_are_kept() -> None:
    """
    人が付けた正解だと答えた問題は, 手がかりに正解があると答えても出どころ
    が変わらない. 選び直すこともできる
    """
    key = f"{PART}.target.source"
    problem = shaped_problem("answers", "table", "class", "labels")
    assert get_value(problem, key) == "column"
    problem = answer(problem, key, "human")
    problem = answer(problem, f"{PART}.shapes", ["value"])
    assert get_value(problem, key) == "human"


@pytest.mark.parametrize("data, read, material, waiting", [
    ({"loader": "image_folder"}, "image", "table", "表"),
    ({"loader": "audio_folder"}, "wave", "text", "テキスト"),
    ({"options": {"text_column": "要望"}}, "text", "image", "画像"),
    ({"loader": "csv"}, "table", "image", "画像"),
    ({"loader": "array_file"}, "field", "table", "表"),
    ({}, "image", "table", "表」「画像"),
])
def test_waiting_material_follows_data(
    data: dict, read: str, material: str, waiting: str
) -> None:
    """
    一緒に使う入力データを 2 種類選んだとき, レシピに足すように伝えるのは, 入れた
    データでないほうの入力データ. 足したレシピを反映すれば伝えない
    """
    problem = example_problem("解約の引き止め")
    for name, value in data.items():
        set_value(problem, f"data.{name}", value)
    for axis, value in (("keeps", ["answers"]),
                        ("materials", [read, material]),
                        ("shapes", ["class"]), ("clues", ["labels"])):
        problem = answer(problem, f"{PART}.{axis}", value)

    def told(recipe: Optional[dict]) -> list[str]:
        """
        レシピを入れたときに, 入力データと役割の問いに出る確認の重さを返す関数

        Parameters
        ----------
        recipe: Optional[dict]
            反映したレシピ (None は反映する前)

        Returns
        ----------
        levels: list[str]
            確認の重さの並び
        """
        set_value(problem, "data.recipe", recipe)
        found = [item for item in check(problem)
                 if item["id"] in (ROLE, f"{PART}.materials")]
        assert all(f"入力データの「{waiting}」" in item["message"]
                   and "レシピ" in item["message"] for item in found)
        levels = [item["level"] for item in found]

        return levels

    added = {"name": "added", "kind": material, "column": "列",
             "columns": ["列"]}
    assert told(None) == ["info"]
    if data:
        assert told({"steps": []}) == ["warning"]
        assert told({"steps": [], "materials": [added]}) == []


def test_policy_drops_logged_collect() -> None:
    """
    効果の見積もりから方策に直すと, 記録から集めるという答えは残らない
    """
    problem = shaped_problem("finding", "table", "value", "experiment")
    for axis, value in zip(AXES, ("behavior", "environment", "motion",
                                  "reward")):
        problem = answer(problem, f"{PART}.{axis}", [value])
    key = f"{PART}.collect"
    assert get_value(problem, key) is None
    assert by_id(problem)[key]["ask"]
    assert [choice["value"] for choice in by_id(problem)[key]["choices"]
            ] == ["online", "simulator"]


def test_unfit_role_is_refused() -> None:
    """
    課題の形に合わない役割を渡すと, 別の役割に替えずに, どの答えに合わない
    かを伝えるエラーにする
    """
    problem = shaped_problem("answers", "table", "class", "labels")
    with pytest.raises(ValueError, match="答えに合いません") as error:
        answer(problem, ROLE, "generate")
    assert "出すものの形の「クラス」" in str(error.value)
    assert "入力データ" not in str(error.value)

    # テンプレートが 1 つも無い役割
    with pytest.raises(ValueError, match="テンプレートは、まだありません"):
        answer(problem, ROLE, "act")


@pytest.mark.parametrize("axis", [*AXES, "traits", "receives", "truth"])
@pytest.mark.parametrize("value", [[{"class": 1}], [["class"]], {"a": 1}])
def test_broken_answers_do_not_crash(axis: str, value: object) -> None:
    """
    手で書いたファイルの並びの中が文字でなくても, 読む関数は例外を出さず,
    確認が場所を伝える
    """
    problem = shaped_problem("answers", "table", "class", "labels")
    set_value(problem, f"{PART}.{axis}", value)
    assert questions(problem) and describe(problem)
    part_types(problem, 0)
    answer(problem, "issue.owner", "自分")
    assert f"{PART}.{axis}" in [item["id"] for item in check(problem)
                                if item["level"] == "error"]


def test_partial_answers_keep_role() -> None:
    """
    前からある問題の課題の形に途中まで答えても, 役割と細かい答えは消えない
    """
    problem = example_problem("総菜を作る量")
    kept = {key: get_value(problem, f"{PART}.{key}")
            for key in ("role", "output", "target.kind", "target.source")}
    for axis, value in (("keeps", "representation"), ("shapes", "latent")):
        problem = answer(problem, f"{PART}.{axis}", [value])
        assert {key: get_value(problem, f"{PART}.{key}")
                for key in kept} == kept


@pytest.mark.parametrize("name", EXAMPLES)
def test_saved_problems_are_unchanged(name: str) -> None:
    """
    役割だけに答えた前からの問題は, 部品の問いを流れで聞かず, 要約の文も
    受け渡しの値も増えない
    """
    problem = example_problem(name)
    if get_value(problem, "ml.use") is not True:
        return
    items = by_id(problem)
    assert items[f"{PART}.keeps"]["answered"]
    assert not any(items[f"{PART}.{axis}"]["ask"] for axis in AXES)
    assert get_value(problem, f"{PART}.keeps") is None
    assert handoff(problem)["form"] is None
    assert not any(line.startswith("成果物")
                   for line in describe(problem))


def test_form_answers_keep_dataset_version() -> None:
    """
    課題の形の答えを足しても, 作ったデータセットは古くならない
    """
    problem = example_problem("総菜を作る量")
    version = dataset_answer_version(problem)
    for key in (*CHOICES_KEYS, "ml.assumptions", f"{PART}.receives",
                f"{PART}.movable", f"{PART}.safety", f"{PART}.truth"):
        changed = example_problem("総菜を作る量")
        value = {"choices": ["自分の言葉"], "list": ["文"],
                 "text": "文"}.get(BY_ID[key]["kind"], "solid")
        set_value(changed, key, value)
        assert dataset_answer_version(changed) == version, key


def test_implied_keeps_keep_version() -> None:
    """
    役割から決まる, 成果物を書き足しても, 答えのバージョンは
    替わらない
    """
    problem = example_problem("総菜を作る量")
    changed = answer(problem, f"{PART}.keeps", ["answers"])
    assert answer_version(changed) == answer_version(problem)


def test_choices_are_cleaned() -> None:
    """
    複数選ぶ答えは選択肢の順にそろい, 同じ答えは 1 つになり, 選択肢の名前を
    書いた答えは値になる
    """
    key = f"{PART}.keeps"
    problem = answer(new_problem("試し"), "ml.use", True)
    problem = answer(problem, key, ["私の答え", "表現", "work", "work"])
    assert get_value(problem, key) == ["work", "representation", "私の答え"]
    assert get_value(answer(problem, key, []), key) is None
    with pytest.raises(ValueError):
        answer(problem, key, "work")


def test_written_answers_are_checked() -> None:
    """
    手で書いた答えの形の崩れは error, 選択肢の値の書き間違いは warning で
    伝え, 自分の言葉の答えは何も伝えない
    """
    key = f"{PART}.shapes"
    problem = example_problem("総菜を作る量")
    set_value(problem, key, "class")
    assert {"level": "error", "id": key,
            "message": f"{key} は文の並びにしてください。"} in check(problem)
    set_value(problem, key, ["clas", "三味線の譜面"])
    found = [item for item in check(problem) if item["id"] == key]
    assert [item["level"] for item in found] == ["warning"]
    assert "clas は選択肢の値ではない" in found[0]["message"]


def test_distant_template_is_an_error() -> None:
    """
    手で書いたファイルで, 課題の形に近くないテンプレートの役割を選ぶと, どの答えに
    合わないかを伝える error になる
    """
    problem = shaped_problem(*UNIQUE["音声の潜在空間"])
    set_value(problem, ROLE, "predict")
    found = [item for item in check(problem) if item["id"] == ROLE]
    assert [item["level"] for item in found] == ["error"]
    assert "出すものの形の「潜在ベクトル」" in found[0]["message"]

    # 1 つずつなら合う答えは, 組み合わせが合わないと伝える
    problem = shaped_problem(*UNIQUE["写真から深度"])
    set_value(problem, ROLE, "predict")
    found = [item for item in check(problem) if item["id"] == ROLE]
    assert "入力データの「画像」、出すものの形の「位置ごとの値」という答えの組み合"\
        "わせに合いません" in found[0]["message"]


def test_shape_outside_output_is_told() -> None:
    """
    1 つのテンプレートが受ける 2 つの形を選んだとき, 出力の形に選ばなかったほうは
    学ばないことを, 確認の warning で伝える
    """
    problem = answer(shaped_problem("answers", "table", None, "labels"),
                     f"{PART}.shapes", ["class", "value"])
    assert not [item for item in check(problem) if item["id"] == ROLE]
    problem = answer(problem, f"{PART}.output", "class")
    told = "出力の形を「クラス」にしたので、出すものの形の「連続値」は学びま"\
        "せん"
    found = [item for item in check(problem) if told in item["message"]]
    assert [(item["id"], item["level"]) for item in found] == [
        (f"{PART}.output", "warning")
    ]

    # 分布は値にも答える
    problem = answer(problem, f"{PART}.shapes", ["value", "distribution"])
    problem = answer(problem, f"{PART}.output", "distribution")
    assert not [item for item in check(problem)
                if "にしたので" in item["message"] or item["id"] == ROLE]


def test_unread_answers_are_told() -> None:
    """
    テンプレートの表では受けるが, 書き出す学習のコードが使わない答え (画像から文を
    出すときの表の列, 座標の不確かさ) を, 確認の warning で伝える
    """
    for materials, shape, traits, word in (
        (["image", "table"], "text", None, "入力データの「表」"),
        (["table"], "located", ["uncertainty"], "「不確かさを付ける」"),
    ):
        problem = answer(shaped_problem("answers", None, shape, "labels"),
                         f"{PART}.materials", materials)
        if traits is not None:
            problem = answer(problem, f"{PART}.traits", traits)
        set_value(problem, "data.loader", "image_folder"
                  if "image" in materials else "csv")
        set_value(problem, f"{PART}.role", "predict")
        set_value(problem, f"{PART}.target.kind",
                  "text" if shape == "text" else "column")
        set_value(problem, f"{PART}.output",
                  "text" if shape == "text" else "position")
        found = [item["message"] for item in check(problem)
                 if item["id"] == ROLE]
        assert len(found) == 1 and word in found[0]


def test_text_in_table_is_read(tmp_path: Path) -> None:
    """
    文の列が 1 つの CSV でクラスを当てる課題は, 入力データを「表」と答えても, その
    文を読むので, 「表」を使わないとは伝えない
    """
    source = tmp_path / "reviews.csv"
    rows = [f"この商品は {index} 回使っても壊れず、とても気に入っています。"
            f"色も写真のとおりで、家族からも好評でした,{index % 2}"
            for index in range(40)]
    source.write_text("\n".join(["review,label", *rows]), encoding="utf-8")
    problem = answer(shaped_problem("answers", "table", "class", "labels"),
                     f"{PART}.output", "class")
    set_value(problem, "data.source", str(source))
    set_value(problem, "data.loader", "csv")
    set_value(problem, "data.text_columns", ["review"])
    set_value(problem, "information.known", ["review"])
    set_value(problem, f"{PART}.target.column", "label")
    assert content_kind_of(problem) == "text"
    assert not [item for item in check(problem) if item["id"] == ROLE]


def test_denoising_from_own_records_has_code() -> None:
    """
    雑音を足した音を元に戻す課題では, 正解の出どころが自分自身でも止めない
    """
    problem = shaped_problem("scene", "wave", "series", "labels")
    set_value(problem, f"{PART}.target.source", "self")
    found = project_finding(problem)
    assert found is None or found["id"] != f"{PART}.target.source"


@pytest.mark.parametrize("source", ["objective", "instruction", "self"])
def test_unmatched_source_has_no_code(source: str) -> None:
    """
    正解と比べずに学ぶ点群の予測には, 正解の点群と比べるコードを書き出さ
    ない (課題の形に答えずに役割から答えた問題)
    """
    problem = example_problem("総菜を作る量")
    set_value(problem, f"{PART}.target.kind", "point_cloud")
    set_value(problem, f"{PART}.output", "shape")
    set_value(problem, f"{PART}.target.source", source)
    found = project_finding(problem)
    assert found is not None
    assert found["id"] == f"{PART}.target.source"
    assert "「式で組み立てる」を選ぶと" in found["message"]


def test_moving_problem_asks_safety() -> None:
    """
    方策を残す課題では, 合うテンプレートが無くても安全のために守ることを聞く.
    人の実演をまねる課題でも聞き, 動かせるものは, テンプレートが決めるので聞かない
    """
    key = f"{PART}.safety"
    moving = by_id(answer(shaped_problem(
        *UNIQUE["写真を見て報酬で動きを学ぶアーム"]
    ), ROLE, OWN))
    assert moving[key]["ask"] and moving[f"{PART}.movable"]["ask"]
    copied = by_id(shaped_problem("behavior", "image", "motion", "human"))
    assert copied[key]["ask"] and f"{PART}.movable" not in copied
    assert key not in by_id(answer(
        shaped_problem(*UNIQUE["音声の潜在空間"]), ROLE, OWN
    ))


def test_policy_asks_how_to_collect() -> None:
    """
    環境の中で学ぶ役割は方策になり, 行動の結果の集め方を流れで聞く
    """
    problem = shaped_problem("behavior", "environment", "motion", "reward")
    assert get_value(problem, f"{PART}.autonomous") is True
    assert by_id(problem)[f"{PART}.collect"]["ask"]


def policy_choice(problem: dict) -> Optional[dict]:
    """
    強化学習のテンプレートの選択肢を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    choice: Optional[dict]
        役割の問いの選択肢 (選択肢に無ければ None)
    """
    # 保存する値は効果の見積もりと同じ
    choice = next((item for item in by_id(problem)[ROLE]["choices"]
                   if item["value"] == "effect"), None)

    return choice


@pytest.mark.parametrize("materials", [
    ["environment"], ["series", "environment"], ["table", "environment"],
    ["table", "series", "environment"],
])
def test_policy_uses_observations(materials: list[str]) -> None:
    """
    環境のほかに観測の数値を入力データに選んでも, 答えの全てを使うテンプレートとして
    強化学習に決まる. 保存する値は変わらず, 画面の名前だけが変わる
    """
    problem = shaped_problem("behavior", None, "motion", "reward")
    problem = answer(problem, f"{PART}.materials", materials)
    assert get_value(problem, ROLE) == "effect"
    assert get_value(problem, f"{PART}.output") == "effect"
    assert get_value(problem, f"{PART}.autonomous") is True
    role = by_id(problem)[ROLE]
    assert role["value_label"] == "強化学習"
    choice = policy_choice(problem)
    assert choice["label"].startswith("強化学習 (") and "note" not in choice
    output = by_id(problem)[f"{PART}.output"]
    assert output["value_label"] == "行動"
    problem = answer(problem, f"{PART}.what", "次の動かし方")
    assert any("強化学習" in line for line in describe(problem))
    assert not any("効果を見積もる" in line for line in describe(problem))


@pytest.mark.parametrize("materials", [["series"], ["table"]])
def test_policy_needs_environment(materials: list[str]) -> None:
    """
    観測の数値だけで環境を答えていない課題は, 式の例から組み立てる役割になる.
    強化学習も近いテンプレートとして出し, 環境が無いと学べないことを伝える
    """
    problem = shaped_problem("behavior", None, "motion", "reward")
    problem = answer(problem, f"{PART}.materials", materials)
    assert get_value(problem, ROLE) == COMPOSE
    note = policy_choice(problem)["note"]
    assert note.startswith(
        "「環境やシミュレータ」が無いと、このテンプレートでは学べません。"
    )
    assert note.endswith("報酬の付いた記録だけから方策を学ぶなら、「式で組"
                         "み立てる」に式の例があります。")

    # 選んでも同じことを確認で伝える. 環境で試して集めると答えれば消える
    problem = answer(problem, ROLE, "effect")
    told = [(item["level"], item["message"]) for item in check(problem)
            if item["id"] == ROLE]
    assert told == [("warning", note)]
    problem = answer(problem, f"{PART}.what", "次の動かし方")
    assert f"方策を学ぶ環境: {note}" in describe(problem)

    # 環境で試して集めるか, 環境の登録名を答えれば, 足りないとは言わない
    for name, value in (("collect", "simulator"), ("collect", "online"),
                        ("env_id", "CartPole-v1")):
        ready = answer(problem, f"{PART}.{name}", value)
        assert not [item for item in check(ready) if item["id"] == ROLE]
        assert not any("学べません" in line for line in describe(ready))


def test_policy_does_not_take_unread_materials() -> None:
    """
    強化学習のテンプレートが読めない入力データは, 環境があっても使わない答えとして伝え,
    環境も無ければテンプレートを出さない
    """
    for material, name in (("image", "画像"), ("points", "点群"),
                           ("trajectory", "軌跡")):
        problem = shaped_problem("behavior", None, "motion", "reward")
        problem = answer(problem, f"{PART}.materials",
                         [material, "environment"])
        assert get_value(problem, ROLE) is None
        assert policy_choice(problem)["note"] == (
            f"このテンプレートが使わない答え: 入力データの「{name}」"
        )
        problem = answer(problem, f"{PART}.materials", [material])
        assert policy_choice(problem) is None


def test_unfit_policy_is_named() -> None:
    """
    課題の形に合わない強化学習のテンプレートを選んだときも, テンプレートの名前で, 合わない
    答えと足りないものを伝える
    """
    problem = shaped_problem("behavior", "image", "motion", "reward")
    told = ("「強化学習」のテンプレートは、入力データの「画像」という答えに合いません。"
            "「環境やシミュレータ」が無いと、このテンプレートでは学べません。")
    with pytest.raises(ValueError) as error:
        answer(problem, ROLE, "effect")
    assert str(error.value).startswith(told)
    set_value(problem, ROLE, "effect")
    found = [item for item in check(problem) if item["id"] == ROLE]
    assert [item["level"] for item in found] == ["error"]
    assert found[0]["message"].startswith(told)


def test_unfit_effect_is_not_called_policy() -> None:
    """
    効果の見積もりと答えた問題が課題の形に合わないときは, どの組でも強化
    学習とは呼ばない. 方策と答えた問題では強化学習と呼ぶ
    """
    names = {False: "効果を見積もる", True: "強化学習"}
    told = {name: 0 for name in names.values()}
    for chosen, keeps, material, shape in product(
        names, ("behavior", "solution", "work"),
        ("series", "environment", "image"), ("motion", "value", "text")
    ):
        problem = answer(new_problem("試し"), "ml.use", True)
        for key, value in (
            ("keeps", [keeps]), ("materials", [material]),
            ("shapes", [shape]), ("clues", ["reward"]), ("role", "effect"),
            ("autonomous", chosen),
        ):
            set_value(problem, f"{PART}.{key}", value)
        for item in check(problem):
            if item["id"] == ROLE and item["level"] == "error":
                told[names[chosen]] += 1
                assert item["message"].startswith(
                    f"「{names[chosen]}」のテンプレートは、"
                ), problem
    assert min(told.values()) > 5


def test_effect_tells_unused_reward() -> None:
    """
    効果の見積もりと答えた問題では, 強化学習のテンプレートなら使う答え (報酬) も,
    使わない答えとして伝え続ける
    """
    problem = answer(new_problem("値引きの効果"), "ml.use", True)
    for key, value in (
        ("keeps", ["model"]), ("materials", ["table"]),
        ("shapes", ["value"]), ("clues", ["reward"]), ("role", "effect"),
        ("autonomous", False),
    ):
        set_value(problem, f"{PART}.{key}", value)
    told = [item["message"] for item in check(problem) if item["id"] == ROLE]
    assert len(told) == 1 and told[0].startswith(
        "「効果を見積もる」のテンプレートは、手がかりの「報酬や目的関数」を使いません。"
    )


@pytest.mark.parametrize("steps", [
    [("role", "act")], [("keeps", ["behavior"])],
    [("role", "act"), ("materials", ["series"]), ("shapes", ["motion"]),
     ("clues", ["reward"])],
    [("keeps", ["behavior"]), ("materials", ["series"]),
     ("shapes", ["value"]), ("clues", ["reward"])],
])
def test_picking_policy_answers_it(steps: list[tuple]) -> None:
    """
    画面に「強化学習」と出した選択肢を選べば, 続けて自分で行動を選ぶことも
    答えになり, 名前が効果の見積もりに戻らない. 方策は, 答えていなければ
    書き込まず, 役割から補う
    """
    problem = answer(new_problem("歩く動き"), "ml.use", True)
    for name, value in steps:
        problem = answer(problem, f"{PART}.{name}", value)
    assert policy_choice(problem)["label"].startswith("強化学習 (")
    kept = get_value(problem, f"{PART}.keeps")
    problem = answer(problem, ROLE, "effect")
    assert get_value(problem, f"{PART}.autonomous") is True
    assert get_value(problem, f"{PART}.keeps") == kept
    items = by_id(problem)
    assert items[f"{PART}.keeps"]["value"] == ["behavior"]
    assert items[ROLE]["value_label"] == "強化学習"
    assert not items[f"{PART}.autonomous"]["ask"]
    assert "効果を見積もる" not in (project_error(problem) or "")

    # 環境の登録名を答えていないことも, 選んだすぐ後から伝える
    assert any(item["id"] == f"{PART}.env_id" for item in check(problem))


# 役割の選択肢を出す前の答え (入力データ, 出すものの形, 手がかり. 空は答えない)
SHAPES_BEFORE_ROLE = [
    ([], [], []), (["series"], ["motion"], ["labels"]),
    (["series"], ["motion"], ["reward"]),
    (["series", "environment"], ["score"], ["labels"]),
    (["environment"], ["score"], ["reward"]),
    (["table"], ["value"], ["labels"]),
    (["table"], ["value"], ["reward", "experiment"]),
    (["table"], ["score"], ["experiment"]), (["table"], ["order"], []),
]


@pytest.mark.parametrize("first", [
    [], [("role", "act")], [("role", "act"), ("role", "effect")],
    [("role", "act"), ("role", "effect"), ("role", "rank")],
    [("role", "effect"), ("autonomous", True)],
    [("role", "effect"), ("autonomous", False)],
])
@pytest.mark.parametrize("keeps", [None, "behavior", "solution", "finding"])
def test_shown_role_stays_after_picking(
    first: list[tuple], keeps: Optional[str]
) -> None:
    """
    画面に出ている役割の選択肢は, どれを選んでも, その役割と名前が残り,
    ほかの部品の答えを書き足さない. 観測から動作を決める役割だけは, 答えの
    全てに合えば強化学習に決まる
    """
    picked = 0
    for values in SHAPES_BEFORE_ROLE:
        problem = answer(new_problem("試し"), "ml.use", True)
        for name, value in first:
            problem = answer(problem, f"{PART}.{name}", value)
        for axis, value in zip(AXES, ([keeps] if keeps else [], *values)):
            problem = answer(problem, f"{PART}.{axis}", value)
        for choice in by_id(problem)[ROLE]["choices"]:
            chosen = answer(problem, ROLE, choice["value"])
            role = by_id(chosen)[ROLE]
            shown = [(choice["value"], short_label(choice))]
            if choice["value"] == "act":
                shown.append(("effect", "強化学習"))
            assert (role["value"], role["value_label"]) in shown, (
                values, choice["value"]
            )
            for axis in AXES:
                key = f"{PART}.{axis}"
                assert get_value(chosen, key) == get_value(problem, key)
            picked += 1
    assert picked > len(SHAPES_BEFORE_ROLE)


def test_policy_leaves_no_behavior() -> None:
    """
    観測から動作を決める役割, 強化学習, ランキングの順に選び直した人に,
    答えていない方策が残らず, 初めからランキングを選んだ人と同じになる
    """
    found = []
    for roles in (["act", "effect", "rank"], ["rank"]):
        problem = answer(new_problem("おすすめ"), "ml.use", True)
        for role in roles:
            problem = answer(problem, ROLE, role)
        for axis, value in (("materials", "table"), ("shapes", "order"),
                            ("clues", "labels")):
            problem = answer(problem, f"{PART}.{axis}", [value])
        assert get_value(problem, ROLE) == "rank"
        assert get_value(problem, f"{PART}.keeps") is None
        assert not [item for item in check(problem) if item["id"] == ROLE]
        found.append((check(problem), by_id(problem)[ROLE],
                      form_support(problem)))
    assert found[0] == found[1]


@pytest.mark.parametrize("axis, other", [
    ("clues", ["labels"]), ("shapes", ["text"]), ("materials", ["image"]),
])
def test_act_comes_back(axis: str, other: list[str]) -> None:
    """
    観測から動作を決める役割から強化学習に決まった後に, 答えを空に戻すか
    合わない答えに変えると, 選んだ役割に戻り, 答え直せばまた決まる
    """
    answers = {"materials": ["series", "environment"], "shapes": ["motion"],
               "clues": ["reward"]}
    problem = answer(answer(new_problem("歩く動き"), "ml.use", True), ROLE,
                     "act")
    for name, value in answers.items():
        problem = answer(problem, f"{PART}.{name}", value)
    assert get_value(problem, ROLE) == "effect"
    assert get_value(problem, f"{PART}.output") == "effect"
    settled = copy.deepcopy(problem["ml"]["parts"])
    values = [other] if axis == "materials" else [None, other]
    for value in values:
        changed = answer(problem, f"{PART}.{axis}", value)
        assert get_value(changed, ROLE) == "act"
        for name in ("keeps", "autonomous", "output", "target.source"):
            assert get_value(changed, f"{PART}.{name}") is None, name
        again = answer(changed, f"{PART}.{axis}", answers[axis])
        assert again["ml"]["parts"] == settled


@pytest.mark.parametrize("shape", ["value", "class"])
@pytest.mark.parametrize("first", [False, True])
def test_effect_answers_with_both_clues(shape: str, first: bool) -> None:
    """
    値段を変えた記録と報酬の両方がある課題で「効果を見積もる」を選ぶと,
    役割を先に選んでも後に選んでも, そのテンプレートの答えが入る
    """
    steps = [(f"{PART}.keeps", ["solution"]),
             (f"{PART}.materials", ["table"]), (f"{PART}.shapes", [shape]),
             (f"{PART}.clues", ["experiment", "reward"])]
    problem = answer(new_problem("値段"), "ml.use", True)
    for key, value in ([(ROLE, "effect"), *steps] if first
                       else [*steps, (ROLE, "effect")]):
        problem = answer(problem, key, value)
    assert by_id(problem)[ROLE]["value_label"] == "効果を見積もる"
    assert get_value(problem, f"{PART}.autonomous") is False
    assert get_value(problem, f"{PART}.target.source") == "intervention"
    assert get_value(problem, f"{PART}.collect") == "log"


@pytest.mark.parametrize("steps", [
    [], [("keeps", ["finding"])], [("autonomous", False)],
    [("keeps", ["finding"]), ("materials", ["table"]),
     ("shapes", ["score"]), ("clues", ["experiment"]), ("role", None)],
])
def test_picking_effect_adds_nothing(steps: list[tuple]) -> None:
    """
    画面に「効果を見積もる」と出した選択肢を選んだ人の答えは, 今までどおり
    で, 方策とも書き足さない
    """
    problem = answer(new_problem("だれに送るか"), "ml.use", True)
    for name, value in steps:
        problem = answer(problem, f"{PART}.{name}", value)
    assert policy_choice(problem)["label"].startswith("効果を見積もる (")
    chosen = answer(problem, ROLE, "effect")
    for name in ("keeps", "autonomous"):
        key = f"{PART}.{name}"
        assert get_value(chosen, key) == get_value(problem, key), name
    assert by_id(chosen)[ROLE]["value_label"] == "効果を見積もる"


def test_missing_needs_waits_for_answer() -> None:
    """
    入力データに答える前は, 環境が無いとは決めない. 要るものの無いテンプレートは, 何を
    答えても足りないものが無い
    """
    policy = next(item for item in TEMPLATES
                  if item["skeleton"] == "policy")
    for answers in ({}, {"materials": []}, {"materials": ["environment"]}):
        assert missing_needs(policy, answers) == {}
    answers = {"materials": ["series"]}
    lacking = missing_needs(policy, answers)
    assert lacking == {"materials": ["environment"]}
    assert needs_text(lacking, answers) and needs_text({}, answers) == ""
    assert all(missing_needs(item, {"materials": ["series"]}) == {}
               for item in TEMPLATES if "needs" not in item)


def test_effect_keeps_its_name() -> None:
    """
    行動の効果を見積もる課題と, 課題の形に答える前の役割の選択肢は, 画面の
    名前が変わらない
    """
    before = answer(new_problem("だれに送るか"), "ml.use", True)
    uplift = shaped_problem("finding", "table", "score", "experiment")
    for problem in (before, uplift):
        assert policy_choice(problem)["label"].startswith("効果を見積もる (")
    assert by_id(uplift)[ROLE]["value_label"] == "効果を見積もる"
    assert by_id(uplift)[f"{PART}.output"]["value_label"] == "行動ごとの差"


@pytest.mark.parametrize("role, materials", [
    ("effect", ["environment"]), ("own", ["series"]),
    ("own", ["series", "environment"]), ("act", ["trajectory"]),
])
def test_saved_policy_problems_open(role: str, materials: list[str]) -> None:
    """
    前に保存した方策の課題は, 開いても, 課題の形ではない問いに答えても,
    テンプレートの答えが変わらない
    """
    problem = answer(new_problem("歩く動き"), "ml.use", True)
    for key, value in (
        ("keeps", ["behavior"]), ("materials", materials),
        ("shapes", ["motion"]), ("clues", ["reward"]), ("role", role),
    ):
        set_value(problem, f"{PART}.{key}", value)
    if role == "effect":
        set_value(problem, f"{PART}.output", "effect")
        set_value(problem, f"{PART}.autonomous", True)
    opened = upgrade_problem(problem)
    assert opened["ml"]["parts"] == problem["ml"]["parts"]
    edited = answer(opened, "issue.pain", "転ばずに歩かせたい")
    for item in (opened, edited):
        assert get_value(item, ROLE) == role and describe(item)
        assert by_id(item)[ROLE]["value"] == role
        # 観測から動作を決める役割は, 課題の形に合うテンプレートが無いので選び直す
        assert (role == "act") == any(
            found["level"] == "error" and found["id"] == ROLE
            for found in check(item)
        )


def test_types_follow_form() -> None:
    """
    型の一覧は, 課題の形に近いテンプレートの型だけになる (手がかりだけが違う型は
    残す)
    """
    fitting = shaped_problem("answers", "table", "class", "labels")
    assert [item["value"] for item in part_types(fitting, 0)] == [
        "classification", "uplift"
    ]
    # 元にする公開のモデルと層の記録があっても同じ
    own = shaped_problem(*UNIQUE["音声の潜在空間"])
    recorded = with_base(own, {
        "kind": "audio", "name": "someone/speech", "revision": "c0ffee",
        "layer": 6, "rate": 24000
    })
    for problem in (own, recorded):
        assert part_types(problem, 0) == []
        with pytest.raises(ValueError, match="答えと合いません"):
            apply_type(problem, 0, "classification")


def test_type_replaces_unfit_keeps() -> None:
    """
    成果物だけに答えた後で型を選ぶと, 合わない答えは型の役割の
    ものに替わり, 合う答えは残る
    """
    for kept, left in (("work", None), ("answers", ["answers"]),
                       ("model", ["model"])):
        problem = apply_type(shaped_problem(kept), 0, "classification")
        assert get_value(problem, f"{PART}.keeps") == left
        assert get_value(problem, ROLE) == "predict"
        assert not [item for item in check(problem)
                    if item["id"] in (ROLE, f"{PART}.keeps")]


def test_type_never_drops_written_form() -> None:
    """
    型を選んでも, 自分の言葉で書いた成果物と, ほかの部品にも
    答えた後の成果物は消さない. テンプレートが使わない値は確認が伝える
    """
    # 自分の言葉 (選択肢の値と混ざっていても)
    for kept in (["話者ごとの潜在空間"], ["scene", "話者ごとの潜在空間"]):
        problem = answer(shaped_problem(), f"{PART}.keeps", kept)
        problem = apply_type(problem, 0, "classification")
        assert get_value(problem, f"{PART}.keeps") == kept

    # ほかの部品にも答えた後
    for name, value in (("materials", "table"), ("shapes", "class"),
                        ("clues", "labels")):
        problem = answer(shaped_problem("work"), f"{PART}.{name}", [value])
        problem = apply_type(problem, 0, "classification")
        assert get_value(problem, f"{PART}.keeps") == ["work"]
        assert [item["level"] for item in check(problem)
                if item["id"] in (ROLE, f"{PART}.keeps")]


def test_unanswered_keeps_is_not_told_unused() -> None:
    """
    型の役割から補った成果物は, 使う人の答えではないので, テンプレートが
    使わないとは伝えない. 自分で選んだ手がかりは伝える
    """
    typed = apply_type(shaped_problem(), 0, "uplift")
    problem = answer(typed, f"{PART}.shapes", ["order"])
    assert get_value(problem, f"{PART}.keeps") is None
    assert not [item for item in check(problem) if item["id"] == ROLE]
    problem = answer(typed, f"{PART}.clues", ["reward"])
    told = [item["message"] for item in check(problem)
            if item["id"] == ROLE]
    assert len(told) == 1 and "成果物" not in told[0]


def test_second_part_settles_by_itself() -> None:
    """
    段に分けた問題では, 答えた段の役割だけが決まる (学ばない段は「合うテンプレートは
    無い」)
    """
    problem = umbrella_problem()
    before = get_value(problem, ROLE)
    for axis, value in zip(AXES, ("representation", "graph", "order",
                                  "unlearned")):
        problem = answer(problem, f"ml.parts.1.{axis}", [value])
    assert get_value(problem, "ml.parts.1.role") == OWN
    assert get_value(problem, ROLE) == before
    assert not stage_needs(problem, 1)["train"]["needed"]
    assert stage_needs(problem, 0)["train"]["needed"]


def test_near_needs_input_and_output() -> None:
    """
    入力データか出すものの形で選んだ値を 1 つも使わないテンプレートは, 近いとみなさない
    """
    answers = {"keeps": ["answers"], "materials": ["graph"],
               "shapes": ["class"], "clues": ["labels"]}
    assert near_templates(answers) == []
    answers["materials"] = ["graph", "table"]
    near = near_templates(answers)
    assert near and exact_templates(answers) == []
    assert uncovered(near[0], answers) == {"materials": ["graph"]}
    assert set(DECIDING) < set(AXES)
