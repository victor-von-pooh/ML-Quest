"""
枠と部品の表 (frames.py) を確認するテスト

表の値が問題の設定の値と書き出す型の名前に合うこと, 文書 (docs/DESIGN.md
の 14 の節) の表と同じこと, 書き出せるかの決まり (project_error) が表から
引いても今と同じ結果になることを確かめる
"""

from pathlib import Path
import re

import pytest

from ml_quest import (
    BASED_COLUMN_MODEL_EXAMPLES, METHODS, OUTPUTS, ROLES, SKELETON_TYPES,
    TARGET_KINDS, answer, example_problem, skeleton_type
)
from ml_quest.frames import (
    BUNDLE_FORMS, FRAMES, METHOD_PARTS, MISSING_PARTS, OUTPUT_PARTS, frame_of,
    method_fits, method_limited, method_part, missing_part
)
from ml_quest.names import METHOD_NAMES
from ml_quest.skeleton import UNWRITTEN, type_reason

# 役割の場所
PART = "ml.parts.0"

# 文書の場所
DESIGN = Path(__file__).resolve().parents[1] / "docs" / "DESIGN.md"

# 既製の重みを元に学ぶ作り方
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


def design_rows(title: str) -> list[list[str]]:
    """
    文書の 14 の節の, 太字の見出しの下の表の行を返す関数

    Parameters
    ----------
    title: str
        太字の見出しの文字 (無い部品など)

    Returns
    ----------
    rows: list[list[str]]
        見出しの行と区切りの行を除いた, セルの文字の並び
    """
    # 見出しから次の太字の見出しまでの, | で始まる行
    text = DESIGN.read_text(encoding="utf-8")
    section = text[text.index("### 軸, 枠, 部品"):]
    start = section.index(f"**{title}**")
    end = section.find("\n**", start + 1)
    block = section[start:end if end >= 0 else None]
    # 表の見出しの行 (区切りの行の 1 つ前) と区切りの行は除く
    lines = [line for line in block.splitlines() if line.startswith("|")]
    heads = {number - 1 for number, line in enumerate(lines)
             if line.startswith("| ---")}
    rows = [[cell.strip() for cell in line.strip("|").split("|")]
            for number, line in enumerate(lines)
            if number not in heads and not line.startswith("| ---")]

    return rows


def codes(cell: str) -> tuple[str, ...]:
    """
    セルの初めの括弧より前にある, バッククォートで囲んだ値を返す関数

    Parameters
    ----------
    cell: str
        表のセルの文字

    Returns
    ----------
    values: tuple[str, ...]
        値の並び (括弧の中の説明の値は除く)
    """
    # 説明の括弧の前だけ
    head = cell.split(" (", 1)[0]
    values = tuple(re.findall(r"`([^`]+)`", head))

    return values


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
    # 枠が決まるのでどの枠にも入らない)
    current = [name for name in SKELETON_TYPES if name != "assembly"]
    placed = [name for frame in FRAMES.values()
              for name in frame["skeletons"]]
    assert sorted(placed) == sorted(current)
    for name in current:
        assert frame_of(name) in FRAMES
    assert frame_of("assembly") is None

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


def test_frames_match_design() -> None:
    """
    文書の 14 の節の表と, コードの表が同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 出力の形ごとの枠 (枠, 役割, 出力の形, 正解の種類, 今の型, 入力,
    # 条件の入力)
    rows = design_rows("出力の形ごとの枠")
    found = {}
    for name, role, outputs, kinds, skeletons, _, condition in rows:
        key = codes(name)[0]
        found[key] = {
            "label": re.search(r"\((.+)\)", name).group(1),
            "role": codes(role)[0], "outputs": codes(outputs),
            "kinds": codes(kinds), "skeletons": codes(skeletons),
            "condition": condition.startswith("受ける"),
        }
    assert found == FRAMES

    # 作り方の部品 (部品, 作り方, 差せる今の型, 中身)
    rows = design_rows("枠に差せる部品")
    methods = {codes(row[1]): (None if row[2] == "全ての型"
                               else codes(row[2]))
               for row in rows if len(row) == 4}
    assert methods == {part["methods"]: part["skeletons"]
                       for part in METHOD_PARTS.values()}

    # 既製の重みを元に学ぶ部品が勧める同梱の例 (入力の種類, タスク, 例)
    based = {(codes(row[0])[0], codes(row[1])[0]): codes(row[2])[0]
             for row in rows if len(row) == 3}
    assert based == BASED_COLUMN_MODEL_EXAMPLES

    # 出力の形の部品 (部品, 枠, 出力の形, 正解の種類, 今の型)
    parts = {row[0]: (codes(row[1])[0], codes(row[2])[0],
                      (codes(row[3]) or (None,))[0], codes(row[4]))
             for row in rows if len(row) == 5}
    assert parts == OUTPUT_PARTS

    # 無い部品のうち, 答えの値 1 つで止める行の足す先の枠
    # (初めの行から, 答えの値 1 つで止める部品の数だけ)
    rows = design_rows("無い部品")[:len(MISSING_PARTS)]
    missing = {codes(answers)[0]: codes(frame)[0]
               for frame, _, answers, _, _ in rows}
    assert missing == {value: part["frame"]
                       for value, part in MISSING_PARTS.items()}


@pytest.mark.parametrize(("answers", "kind"), CASES)
@pytest.mark.parametrize("method", [item["value"] for item in METHODS])
def test_method_parts_stop(answers: dict, kind: str, method: str) -> None:
    """
    作り方の部品を差せない型だけで, 今と同じ文で止めることを確かめる関数

    既製の重みを元に学ぶ作り方は列の予測の型だけに差せる. 表から引いた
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
    # 止めるのは既製の重みを元に学ぶ作り方で, 型が列の予測でない場合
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
            f"作り方が「{METHOD_NAMES[method]}」の雛形を書き出せるのは、"
            "予測するで正解の種類が表の列の場合だけです。この型の雛形は、"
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


def test_bundle_forms_match_design() -> None:
    """
    今の型ごとの推論パッケージの出力の形と 1 件の出力の大きさが, 文書の
    「枠をまたいで揃える約束」の表と同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 括弧の中の説明を除いた値と, 文書の句読点を画面の文にした大きさ
    rows = design_rows("枠をまたいで揃える約束")
    found = {}
    for kind, forms, size in rows:
        plain = re.sub(r" \([^)]*\)", "", forms)
        text = size.replace("`", "").replace(", ", "、")
        found[codes(kind)[0]] = (tuple(re.findall(r"`([^`]+)`", plain)),
                                 text)
    assert found == BUNDLE_FORMS
    assert set(BUNDLE_FORMS) == set(SKELETON_TYPES) - {"assembly"}
