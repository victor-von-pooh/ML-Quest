"""
枠と部品の表 (frames.py) を確認するテスト

表の値が問題の設定の値と書き出す型の名前に合うこと, 書き出せるかの決まり
(project_error) が表から引いても今と同じ結果になることを確かめる
"""

import pytest

from ml_quest import (
    METHODS, OUTPUTS, ROLES, SKELETON_TYPES, TARGET_KINDS, answer,
    example_problem, skeleton_type
)
from ml_quest.frames import (
    BUNDLE_FORMS, FRAMES, METHOD_PARTS, MISSING_PARTS, OUTPUT_PARTS, frame_of,
    method_fits, method_limited, method_part, missing_part
)
from ml_quest.names import METHOD_NAMES
from ml_quest.skeleton import UNWRITTEN, type_reason

# 役割の場所
PART = "ml.parts.0"

# 学習済みの重みを元に学ぶ作り方
BASED = ("head", "partial", "finetune")

# 列の予測の見本から, 答えを変えて今の型を作る組
CASES = [
    ({}, "column"),
    ({f"{PART}.target.kind": "mask"}, "items"),
    ({f"{PART}.target.kind": "anomaly"}, "anomaly"),
    ({f"{PART}.target.kind": "demand"}, "demand"),
    ({f"{PART}.role": "generate", f"{PART}.target.kind": "image"},
     "generate"),
    ({f"{PART}.role": "generate", f"{PART}.target.kind": "table"},
     "table"),
    ({f"{PART}.role": "rank"}, "rank"),
    ({f"{PART}.role": "group"}, "group"),
    ({f"{PART}.role": "effect", f"{PART}.autonomous": True}, "policy"),
    ({f"{PART}.role": "effect", f"{PART}.collect": "log"}, "uplift"),
    ({f"{PART}.role": "effect", f"{PART}.collect": "log",
      f"{PART}.varied": "price"}, "price"),
]


def case_problem(answers: dict, method: str) -> dict:
    """
    列の予測の見本の答えを変えた問題の設定を返す関数

    Parameters
    ----------
    answers: dict
        問いの識別子から答え
    method: str
        作り方

    Returns
    ----------
    problem: dict
        答えを変えた問題の設定
    """
    # 見本に答えを重ねる
    problem = example_problem("総菜を作る量")
    for key, value in {**answers, f"{PART}.method": method}.items():
        problem = answer(problem, key, value)

    return problem


def test_frame_values() -> None:
    """
    枠と部品の表の値が, 問題の設定の値と書き出す型の名前にあることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 役割, 出力の形, 正解の種類は選択肢の値
    roles = {item["value"] for item in ROLES}
    outputs = {item["value"] for item in OUTPUTS}
    kinds = {item["value"] for item in TARGET_KINDS}
    for name, frame in FRAMES.items():
        assert frame["role"] in roles, name
        assert set(frame["outputs"]) <= outputs, name
        assert set(frame["kinds"]) <= kinds, name

    # 今の型はどれか 1 つの枠に入る (部品の組の型は, 出力の部品ごとに
    # 枠が決まるのでどの枠にも入らない. 式で組み立てる型は枠を使わない)
    current = [name for name in SKELETON_TYPES
               if name not in ("assembly", "compose")]
    placed = [name for frame in FRAMES.values()
              for name in frame["skeletons"]]
    assert sorted(placed) == sorted(current)
    for name in current:
        assert frame_of(name) in FRAMES
    assert frame_of("assembly") is None and frame_of("compose") is None

    # 作り方はどれか 1 つの部品に入り, 部品の型は今の型
    methods = [value for part in METHOD_PARTS.values()
               for value in part["methods"]]
    assert sorted(methods) == sorted(item["value"] for item in METHODS)
    for part in METHOD_PARTS.values():
        assert part["skeletons"] is None or (
            set(part["skeletons"]) <= set(SKELETON_TYPES)
        )

    # 出力の形の部品は, 枠の出力の形と正解の種類と型の中
    for name, (frame, output, kind, skeletons) in OUTPUT_PARTS.items():
        assert output in FRAMES[frame]["outputs"], name
        assert kind is None or kind in FRAMES[frame]["kinds"], name
        assert set(skeletons) <= {*FRAMES[frame]["skeletons"],
                                  "assembly"}, name

    # 無い部品は, 足す先が枠で, 軸の選択肢の値
    choices = {"role": roles, "target.kind": kinds, "output": outputs}
    for value, part in MISSING_PARTS.items():
        assert part["frame"] in FRAMES, value
        for axis in part["axes"]:
            assert value in choices[axis], (value, axis)


@pytest.mark.parametrize(("answers", "kind"), CASES)
@pytest.mark.parametrize("method", [item["value"] for item in METHODS])
def test_method_parts_stop(answers: dict, kind: str, method: str) -> None:
    """
    作り方の部品を差せない型だけで, 今と同じ文で止めることを確かめる関数

    学習済みの重みを元に学ぶ作り方は列の予測の型だけに差せる. 表から引いた
    決まりが, 型の判定で書いていた決まりと同じ組で止めることを見る

    Parameters
    ----------
    answers: dict
        型を作る答え
    kind: str
        今の型
    method: str
        作り方

    Returns
    ----------
    None
    """
    # 止めるのは学習済みの重みを元に学ぶ作り方で, 型が列の予測でない場合
    problem = case_problem(answers, method)
    assert skeleton_type(problem) == kind
    # (答えていない問いで先に止まる型もあるので, 型の判定を直に見る)
    reason = type_reason(problem)
    message = "" if reason is None else reason[1]
    stops = method in BASED and kind != "column"
    assert message.startswith("作り方が「") == stops
    assert method_fits(method, kind) == (not stops)
    assert method_limited(method) == (method in BASED)
    if stops:
        assert message.startswith(
            f"作り方が「{METHOD_NAMES[method]}」のテンプレートを書き出せるのは、"
            "予測するで正解の種類が表の列の場合だけです。この型のテンプレートは、"
        )


def test_missing_parts_axes() -> None:
    """
    無い部品が, 当たる軸の値でだけ見つかることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 当たる軸だけ. 他の軸の同じ値と, 文字でない値は None
    assert missing_part("role", "act") is MISSING_PARTS["act"]
    assert missing_part("output", "act") is None
    assert missing_part("target.kind", "position") is MISSING_PARTS[
        "position"
    ]
    assert missing_part("output", "position") is None
    assert missing_part("output", "point_labels") is None
    assert missing_part("role", ["act"]) is None
    assert method_part("rule") is None
    assert method_fits("rule", "rank")
    assert UNWRITTEN == {value: (part["why"], part["detour"])
                         for value, part in MISSING_PARTS.items()}


def test_bundle_forms_cover_types() -> None:
    """
    今の型ごとの推論パッケージの出力の形の表が, 部品の組 (assembly) と, 推論
    パッケージを作らない式で組み立てる型 (compose) を除く全ての今の型を持つ
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(BUNDLE_FORMS) == set(SKELETON_TYPES) - {
        "assembly", "compose"
    }
