"""
正解の種類と出力の形の選択肢 (物体検出, 点群のセグメンテーション, 座標,
構造を持つファイル), 入れたデータの種類による絞り方, テンプレートの無い組を書き
出すときの文を確認するテスト
"""

import pytest

from ml_quest import (
    OUTPUT_NAMES, OUTPUTS, TARGET_KINDS, check, example_problem,
    project_error, questions
)
from ml_quest.problem import set_value

# 役割の場所
PART = "ml.parts.0"

# 足した正解の種類と出力の形と, 合う役割
NEW_KINDS = {"boxes": ["predict"], "point_labels": ["predict"],
             "position": ["predict"], "structured": ["predict", "generate"]}
# 回り道のテストの最初の出力の形 (正解の種類ごとに, テンプレートの無い組)
STARTS = {"boxes": "boxes", "point_labels": "region",
          "position": "position", "structured": "structured"}
NEW_OUTPUTS = {"boxes": ["predict"], "position": ["predict"],
               "structured": ["predict", "generate"]}


def with_answers(name: str, answers: dict) -> dict:
    """
    例の問題に答えを直に書いた問題の設定を作る関数

    Parameters
    ----------
    name: str
        例の問題の名前
    answers: dict
        問いの識別子と答え

    Returns
    ----------
    problem: dict
        問題の設定
    """
    # answer は選択肢に無い組を断るので, 確認を見るために直に書く
    problem = example_problem(name)
    for key, value in answers.items():
        set_value(problem, key, value)

    return problem


def choice_values(problem: dict, key: str) -> list[str]:
    """
    問いの今の選択肢の値を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    values: list[str]
        選択肢の値
    """
    # 問いの並びから同じ識別子の問い
    question = next(item for item in questions(problem)
                    if item["id"] == key)
    values = [item["value"] for item in question.get("choices", [])]

    return values


def test_new_choices_and_roles() -> None:
    """
    足した正解の種類と出力の形が, 決めた役割で選択肢にある
    """
    kinds = {item["value"]: item["roles"] for item in TARGET_KINDS}
    outputs = {item["value"]: item["roles"] for item in OUTPUTS}
    for value, roles in NEW_KINDS.items():
        assert kinds[value] == roles, value
    for value, roles in NEW_OUTPUTS.items():
        assert outputs[value] == roles, value


def test_inference_form_names_match() -> None:
    """
    足した出力の形の名前は, ML-Inference の出力の形の名前と同じ (同じ値を
    推論の段階でも同じ名前で呼ぶため). ML-Inference では, 名前だけを決めた
    形か, 推論パッケージを作れる形のどちらか (読み方を足すと後者に移る)
    """
    names = pytest.importorskip("ml_inference.names")
    bundle = pytest.importorskip("ml_inference.bundle")
    for value in NEW_OUTPUTS:
        assert OUTPUT_NAMES[value] == names.FORM_NAMES[value], value
        assert value in names.NAME_ONLY_FORMS or value in bundle.FORMS, (
            value
        )


@pytest.mark.parametrize("loader, shown, hidden", [
    (None, ["region", "boxes", "position", "structured"], []),
    ("csv", ["class", "value", "position", "structured"],
     ["region", "boxes"]),
    ("image_folder", ["region", "boxes", "position"], []),
    ("pointcloud", ["region", "position"], ["boxes"]),
])
def test_outputs_narrowed_by_input(
    loader: str, shown: list[str], hidden: list[str]
) -> None:
    """
    出力の形は入れたデータの種類で絞る (データが無ければ絞らない)
    """
    problem = with_answers("総菜を作る量", {"data.loader": loader})
    values = choice_values(problem, f"{PART}.output")
    for value in shown:
        assert value in values, (loader, value)
    for value in hidden:
        assert value not in values, (loader, value)


@pytest.mark.parametrize("loader, shown, hidden", [
    (None, ["column", "mask", "boxes", "point_labels", "position"], []),
    ("csv", ["column", "position", "structured", "anomaly", "demand"],
     ["mask", "boxes", "point_labels"]),
    ("image_folder", ["column", "mask", "boxes", "position"],
     ["point_labels"]),
    ("pointcloud", ["column", "point_labels", "point_cloud"],
     ["mask", "boxes"]),
])
def test_target_kinds_narrowed_by_input(
    loader: str, shown: list[str], hidden: list[str]
) -> None:
    """
    正解の種類も入れたデータの種類で絞る
    """
    problem = with_answers("総菜を作る量", {"data.loader": loader})
    values = choice_values(problem, f"{PART}.target.kind")
    for value in shown:
        assert value in values, (loader, value)
    for value in hidden:
        assert value not in values, (loader, value)


def test_input_mismatch_is_reported() -> None:
    """
    入れたデータの種類に合わない答えは, 合うデータの種類を添えて error に
    する (選んだ後にデータを入れた場合)
    """
    problem = with_answers("総菜を作る量", {
        "data.loader": "csv", f"{PART}.target.kind": "boxes",
        f"{PART}.output": "boxes",
    })
    messages = {item["message"] for item in check(problem)
                if item["level"] == "error"
                and item["id"] == f"{PART}.target.kind"}
    assert messages == {
        "「バウンディングボックス」は、入れたデータ (表) からは当てられ"
        "ません。画像か多視点の撮影のデータを入れたときに選べます。"
    }


def test_column_position_needs_regression() -> None:
    """
    正解の種類が表の列で出力の形が座標なら, タスクが回帰のときだけ書き
    出せる (時系列の予測なら回帰にするよう止める)
    """
    problem = with_answers("総菜を作る量", {f"{PART}.output": "position"})
    message = project_error(problem)
    assert message is not None
    assert ("出力の形を「座標」にするなら、タスクは「回帰」にしてください "
            "(今は「時系列の予測」)") in message
    assert "テンプレートはまだありません" not in message
    problem = with_answers("総菜を作る量", {
        f"{PART}.output": "position", f"{PART}.task": "regression",
        f"{PART}.target.frame": "robot",
    })
    assert project_error(problem) is None


@pytest.mark.parametrize("name, answers, start, detour", [
    ("図形の写真の仕分け (自前の学習)",
     {f"{PART}.target.kind": "boxes", f"{PART}.output": "boxes"},
     "正解の種類が「バウンディングボックス」のテンプレートはまだありません。",
     "出力の形を「領域」にすると、セグメンテーションのテンプレート"),
    ("総菜を作る量",
     {f"{PART}.target.kind": "point_labels", f"{PART}.output": "region"},
     "正解の種類が「点ごとのクラス」のテンプレートはまだありません。",
     "出力の形を「クラス」にすると、分類のテンプレートを書き出せます"),
    ("総菜を作る量",
     {f"{PART}.target.kind": "position", f"{PART}.output": "position"},
     "正解の種類が「座標」のテンプレートはまだありません。",
     "出力の形を「値」にすると、回帰のテンプレートを書き出せます"),
    ("総菜を作る量",
     {f"{PART}.role": "generate", f"{PART}.target.kind": "structured",
      f"{PART}.output": "structured"},
     "正解の種類が「構造化された生成物」のテンプレートはまだありません。",
     "数なら「値」にすると、列を当てるテンプレート"),
])
def test_unwritten_reason(
    name: str, answers: dict, start: str, detour: str
) -> None:
    """
    テンプレートの無い正解の種類と出力の形は, 書き出すときに理由と回り道を返す
    """
    message = project_error(with_answers(name, answers))
    assert message is not None
    assert message.startswith(start), message
    assert "ためです。" in message
    assert detour in message
    assert message.endswith("。")


@pytest.mark.parametrize("kind, name, changed", [
    ("boxes", "図形の写真の仕分け (自前の学習)",
     {"正解の種類": "画像の領域", "出力の形": "領域"}),
    ("point_labels", "解約の引き止め",
     {"正解の種類": "表の列", "出力の形": "クラス"}),
    ("position", "総菜を作る量",
     {"正解の種類": "表の列", "出力の形": "値"}),
    ("structured", "解約の引き止め",
     {"役割": "予測する", "正解の種類": "表の列", "出力の形": "クラス"}),
])
def test_detour_text_names_all_answers(
    kind: str, name: str, changed: dict
) -> None:
    """
    回り道の文は変える答えを全て書き, その答えにすると書き出せる (最初の
    問題は正解の種類と出力の形の両方をテンプレートの無い値にする. 構造化された
    生成物の出力の形は列がカテゴリならクラスで, クラスで確認する)
    """
    from ml_quest.questions import ROLES
    from ml_quest.skeleton import UNWRITTEN

    # 文に書いた答え (画面の選択肢の名前. 問いの名前の後, 次の問いの名前
    # までに書く)
    detour = UNWRITTEN[kind][1]
    for title, label in changed.items():
        assert f"{title}を" in detour, (kind, title)
        after = detour.split(f"{title}を", 1)[1]
        after = min((after.split(f"{other}を", 1)[0] for other in changed),
                    key=len)
        assert f"「{label}」" in after, (kind, title)

    # 文に書いた名前を値に戻して答えると書き出せる
    tables = {"役割": (f"{PART}.role", ROLES),
              "正解の種類": (f"{PART}.target.kind", TARGET_KINDS),
              "出力の形": (f"{PART}.output", OUTPUTS)}
    problem = with_answers(name, {f"{PART}.target.kind": kind,
                                  f"{PART}.output": STARTS[kind]})
    if kind == "structured":
        set_value(problem, f"{PART}.role", "generate")
    assert project_error(problem) is not None, kind
    for title, label in changed.items():
        key, choices = tables[title]
        value = next(item["value"] for item in choices
                     if item["label"].split(" (")[0] == label)
        set_value(problem, key, value)
    assert project_error(problem) is None, kind
