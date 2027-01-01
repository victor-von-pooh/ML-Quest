"""
式を書く欄の横に画面が出すもの (書き方の見本, 式に書ける名前, 関数の一覧) を確
認するテスト
"""

from pathlib import Path

import pandas as pd
import pytest

from composed import FORMULAS, composed
from ml_quest import (
    add_part, answer, attach_data, formula_functions, new_problem, questions
)
from ml_quest.compose import read_compose
from ml_quest.compose_lines import FIELDS
from ml_quest.compose_samples import (
    ALIGN_MEASURE_SAMPLES, ALIGN_NAME_SAMPLES, ALIGN_TERM_SAMPLES,
    ALIGN_USE_SAMPLES,
    ASK_MEASURE_SAMPLES, ASK_NAME_SAMPLES, ASK_TERM_SAMPLES,
    FACTOR_NAME_SAMPLES, FACTOR_TERM_SAMPLES,
    FIELD_NAME_SAMPLES, FIELD_USE_SAMPLES,
    FLOW_MEASURE_SAMPLES, FLOW_NAME_SAMPLES, FLOW_TERM_SAMPLES,
    FLOW_USE_SAMPLES,
    GROW_NAME_SAMPLES, GROW_TERM_SAMPLES, GROW_USE_SAMPLES,
    KIND_NAME_SAMPLES, KIND_TERM_SAMPLES, KIND_USE_SAMPLES,
    LATENT_NAME_SAMPLES, LATENT_TERM_SAMPLES, LATENT_USE_SAMPLES,
    LAW_NAME_SAMPLES, LAW_TERM_SAMPLES, LAW_USE_SAMPLES, MEASURE_SAMPLES,
    MOVE_NAME_SAMPLES, MOVE_TERM_SAMPLES, MOVE_USE_SAMPLES,
    NAME_SAMPLES, PATH_MEASURE_SAMPLES, PATH_NAME_SAMPLES, PATH_TERM_SAMPLES,
    PATH_USE_SAMPLES, PLAY_MEASURE_SAMPLES, PLAY_NAME_SAMPLES,
    PLAY_TERM_SAMPLES, PLAY_USE_SAMPLES,
    SCAN_NAME_SAMPLES, SCAN_TERM_SAMPLES, SCAN_USE_SAMPLES,
    SEARCH_NAME_SAMPLES, SEARCH_TERM_SAMPLES, SEARCH_USE_SAMPLES,
    SHIFT_MEASURE_SAMPLES, SHIFT_NAME_SAMPLES, SHIFT_TERM_SAMPLES,
    SHIFT_USE_SAMPLES,
    TERM_SAMPLES, TEXT_NAME_SAMPLES, TEXT_TERM_SAMPLES, TEXT_USE_SAMPLES,
    USE_SAMPLES, VALLEY_NAME_SAMPLES, VALLEY_TERM_SAMPLES,
    VIEW_MEASURE_SAMPLES, VIEW_NAME_SAMPLES, VIEW_TERM_SAMPLES,
    VIEW_USE_SAMPLES,
    WAVE_MEASURE_SAMPLES, WAVE_NAME_SAMPLES, WAVE_TERM_SAMPLES,
    WAVE_USE_SAMPLES
)
from ml_quest.formula_syntax import FUNCTIONS, parse_formula
from ml_quest.questions import PART

# 撮っていない向きの写真を描く見本が使う, カメラの位置の付いた写真の値
VIEWED = {"image": [3, 32, 32], "camera_pose": [3, 4],
          "camera_intrinsics": [4]}

# 流れの計算の代わりのモデルの見本が使う, 形と結果の配列と, 件ごとの速さ
FLOWS = {"array": [1, 24, 72], "target": [3, 24, 72], "速さ": [1]}

# 種類を指定して画像を作る見本が使う, 画像とクラスの名前
KINDS = {"image": [3, 16, 16], "label": [1]}

# 続けて撮った 2 枚の写真と, 2 台のカメラで撮った写真の組
SHOTS = {"image": [3, 64, 64], "picture": [3, 64, 64]}
CAMERAS = {"image": [3, 96, 96], "picture": [3, 96, 96]}

# 式の 4 つの欄の問い
KEYS = [f"{PART}.compose.{name}" for name in FIELDS]

# スキャンした点の見本が使う, 入れた表の列
SCANNED = ("横", "奥", "高さ", "nx")

# 動かした記録の見本が使う, 入れた表の列
MOVED = ("回", "位置", "速さ", "力")

# 材質ごとの摩擦係数を求める見本の表の列
RUBBED = ("材質", "押し付ける力", "摩擦力")


def items_of(problem: dict) -> dict[str, dict]:
    """
    問いの項目を, 識別子から引けるように返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    items: dict[str, dict]
        識別子から, 問いの項目
    """
    items = {item["id"]: item for item in questions(problem)}

    return items


def test_samples_can_be_copied() -> None:
    """
    4 つの欄の見本を全て写すと, 直す所の無い 1 つの課題として読める. 後に並ぶ,
    格子の値を時刻の順に進める課題, 順番や選択を探す課題, 谷の多い式の一番深い
    谷を探す課題, スキャンした点から表面を学ぶ課題, 潜在表現の中で画像の生成を
    学ぶ課題, 画像と文を結び付ける課題, 資料を読んで質問に答える課題, 式を形から
    探す課題, 物理の式の材質ごとの係数を求める課題, 格子を育てる課題, 動きのモデ
    ルと動かし方を学ぶ課題, 障害物を避ける道を求める課題, 撮っていない向きの写真
    を描く課題, 電波から向きを当てる課題, 自分どうしの対戦で手を学ぶ課題, 流れの
    計算の代わりのモデルを学ぶ課題, 種類を指定する画像の生成を学ぶ課題, 2 枚の写
    真から画素ごとの動きを求める課題, 2 枚の写真を重ねる課題の見本は, それぞれだ
    けで別の 1 つの課題として読める
    """
    advanced = (FIELD_NAME_SAMPLES, [], [], FIELD_USE_SAMPLES)
    searched = (SEARCH_NAME_SAMPLES, SEARCH_TERM_SAMPLES, [],
                SEARCH_USE_SAMPLES)
    valleys = (VALLEY_NAME_SAMPLES, VALLEY_TERM_SAMPLES, [], [])
    scanned = (SCAN_NAME_SAMPLES, SCAN_TERM_SAMPLES, [], SCAN_USE_SAMPLES)
    latent = (LATENT_NAME_SAMPLES, LATENT_TERM_SAMPLES, [],
              LATENT_USE_SAMPLES)
    texted = (TEXT_NAME_SAMPLES, TEXT_TERM_SAMPLES, [], TEXT_USE_SAMPLES)
    asked = (ASK_NAME_SAMPLES, ASK_TERM_SAMPLES, ASK_MEASURE_SAMPLES, [])
    sought = (LAW_NAME_SAMPLES, LAW_TERM_SAMPLES, [], LAW_USE_SAMPLES)
    rubbed = (FACTOR_NAME_SAMPLES, FACTOR_TERM_SAMPLES, [], [])
    grown = (GROW_NAME_SAMPLES, GROW_TERM_SAMPLES, [], GROW_USE_SAMPLES)
    moved = (MOVE_NAME_SAMPLES, MOVE_TERM_SAMPLES, [], MOVE_USE_SAMPLES)
    avoided = (PATH_NAME_SAMPLES, PATH_TERM_SAMPLES, PATH_MEASURE_SAMPLES,
               PATH_USE_SAMPLES)
    viewed = (VIEW_NAME_SAMPLES, VIEW_TERM_SAMPLES, VIEW_MEASURE_SAMPLES,
              VIEW_USE_SAMPLES)
    heard = (WAVE_NAME_SAMPLES, WAVE_TERM_SAMPLES, WAVE_MEASURE_SAMPLES,
             WAVE_USE_SAMPLES)
    played = (PLAY_NAME_SAMPLES, PLAY_TERM_SAMPLES, PLAY_MEASURE_SAMPLES,
              PLAY_USE_SAMPLES)
    flowed = (FLOW_NAME_SAMPLES, FLOW_TERM_SAMPLES, FLOW_MEASURE_SAMPLES,
              FLOW_USE_SAMPLES)
    chosen = (KIND_NAME_SAMPLES, KIND_TERM_SAMPLES, [], KIND_USE_SAMPLES)
    shifted = (SHIFT_NAME_SAMPLES, SHIFT_TERM_SAMPLES, SHIFT_MEASURE_SAMPLES,
               SHIFT_USE_SAMPLES)
    aligned = (ALIGN_NAME_SAMPLES, ALIGN_TERM_SAMPLES, ALIGN_MEASURE_SAMPLES,
               ALIGN_USE_SAMPLES)
    samples = (NAME_SAMPLES, TERM_SAMPLES, MEASURE_SAMPLES, USE_SAMPLES)
    others = (advanced, searched, valleys, scanned, latent, texted, asked,
              sought, rubbed, grown, moved, avoided, viewed, heard, played,
              flowed, chosen, shifted, aligned)
    first = [rows[:len(rows) - sum(map(len, more))]
             for rows, *more in zip(samples, *others)]
    for each, data in (
        (first, None), (advanced, None), (searched, None), (valleys, None),
        (scanned, {name: [1] for name in SCANNED}),
        (latent, {"image": [3, 64, 64]}), (texted, {"image": [3, 64, 64]}),
        (asked, {name: [1] for name in ("資料", "質問", "答え")}),
        (sought, {name: [1] for name in ("x", "z", "y")}),
        (rubbed, {name: [1] for name in RUBBED}), (grown, None),
        (moved, {name: [1] for name in MOVED}), (avoided, None),
        (viewed, VIEWED), (heard, None), (played, None),
        (flowed, FLOWS), (chosen, KINDS), (shifted, SHOTS),
        (aligned, CAMERAS)
    ):
        reading = read_compose(**{
            field: "\n".join(row["write"] for row in rows)
            for field, rows in zip(FIELDS, each)
        }, data=data, traits={
            "説明": {"text": True, "column": "説明", "beside": True}
        } if each is texted else {
            "材質": {"column": "材質", "names": ["ゴム", "木", "鉄"]}
        } if each is rubbed else None)
        assert [fault.sentence for fault in reading.faults] == []
        assert reading.calculated is (each is advanced)
        assert reading.terms or each is advanced
        assert reading.unknowns or reading.notes == []
        assert "引き直されます" not in str(reading.notes)
        assert "1 列目に 1 行目" not in str(reading.notes)
        assert "値が 1 つしかありません" not in str(reading.notes)
    assert [sum(map(list, parts), []) for parts in zip(first, *others)] == (
        list(samples)
    )

    # 見本に入れると決めた書き方 (端の値, 今の回の値, 最後の値, 行ごとの合計,
    # 並んだ係数, 求める値の範囲, 1 つずつ違う範囲, 上下する回数, 順番,
    # 選択, 0 か 1 か, 整数, 種類ごとの値, 立体, 近くだけを見る規則, 格子の値
    # を進める計算, クラスの名前, だんだん元に戻すぼけ)
    written = "\n".join(row["write"] for rows in samples for row in rows)
    for part in ("u(0, t)", "a[step]", "v[-1]", "sum(P, dim=1)", "[1, 2, 3]",
                 "p: 求める 3, 50..600", "0..最大", "20 回上下",
                 "順列 [倉庫, ", "選択 [佐藤, ", "0/1", "整数, 0..10",
                 "材質ごと, 0..2", "摩擦係数[材質]",
                 "f(x, y, z) <= 0", "1 マス先まで", "roll(場, -1)",
                 "one_hot(label, 3)", "blur(picture[0], 幅)"):
        assert part in written
    assert "f(x, z) = y" in written
    for rows in samples:
        assert all(row["means"].endswith("。") for row in rows)
        assert all("\n" not in row["write"] for row in rows)


def test_samples_are_only_in_formula_questions() -> None:
    """
    見本は式の 4 つの問いだけにあり, 受け取った側が変えても元の表は変わらない
    """
    items = items_of(composed("heat"))
    assert [key for key, item in items.items() if "examples" in item] == KEYS
    assert [key for key, item in items.items() if "known" in item] == KEYS[1:]
    items[KEYS[0]]["examples"].clear()
    assert items_of(composed("heat"))[KEYS[0]]["examples"] == NAME_SAMPLES


def test_known_names_are_the_written_lines() -> None:
    """
    式に書ける名前は, 書いた行と一緒に返す. 直す所のある行の名前は除き, 何も書い
    ていなければ空. 段に分けた問題では, その段の名前だけを返す
    """
    problem = composed("heat")
    known = items_of(problem)[KEYS[1]]["known"]
    lines = FORMULAS["heat"][0].strip().splitlines()
    assert [row["name"] for row in known] == ["x", "t", "D", "u", "正解"]
    assert [row["text"] for row in known] == [
        lines[0], lines[0], lines[1], lines[2], lines[3]
    ]
    assert items_of(problem)[KEYS[2]]["known"] == known

    broken = answer(problem, KEYS[0], "D: 0.1\nu: モデル")
    assert [row["name"] for row in items_of(broken)[KEYS[1]]["known"]] == ["D"]
    empty = answer(problem, KEYS[0], None)
    assert items_of(empty)[KEYS[1]]["known"] == []
    assert items_of(new_problem("x"))[KEYS[1]]["known"] == []

    chained = items_of(add_part(problem, "次の段"))
    assert chained[KEYS[1]]["known"] == known
    assert chained[KEYS[1].replace("parts.0", "parts.1")]["known"] == []


def test_loops_and_outputs_are_known() -> None:
    """
    繰り返しで進める値と, 求める値も, 書いた行と一緒に返す
    """
    known = {row["name"]: row["text"]
             for row in items_of(composed("cart"))[KEYS[1]]["known"]}
    assert {"dt", "f", "pos", "vel"} == set(known)
    assert known["f"].startswith("f: 求める 50")
    assert "繰り" in known["pos"] or "回" in known["pos"]


def test_data_names_are_known(tmp_path: Path) -> None:
    """
    データを入れると, 列の名前も返す. 式で使うために替えた名前には, 元の列の名前
    を添える. 式で使うものに同じ名前を書いたら, 書いた行だけを返す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    path = tmp_path / "plants.csv"
    pd.DataFrame({
        "需要": range(20), "気温 (度)": range(20), "2 日前": range(20)
    }).to_csv(path, index=False)
    problem = attach_data(composed("heat"), str(path),
                          copy_to=str(tmp_path / "copies"))
    known = items_of(problem)[KEYS[2]]["known"]
    assert known[5:] == [
        {"name": "需要", "text": "データの列"},
        {"name": "気温_度", "text": "データの列「気温 (度)」"},
        {"name": "x_2_日前", "text": "データの列「2 日前」"}
    ]


def test_every_function_is_listed() -> None:
    """
    関数の一覧は, 式を読むところの表と同じ名前を, 同じ順で返す. 書き方の例は, 式
    として読める
    """
    rows = formula_functions()
    assert [row["name"] for row in rows] == list(FUNCTIONS)
    for row in rows:
        assert row["write"].startswith(f"{row['name']}(")
        parse_formula(row["write"], mixed=True)
        assert row["means"] and not row["means"].endswith("。")

    table = {row["name"]: row for row in rows}
    assert table["norm"] == {
        "name": "norm", "write": "norm(x, dim=1)",
        "means": "長さ (2 乗の合計の平方根)。dim=1 を付けると、件ごとに計算する"
    }

    # 説明の例に dim があっても, 書き方の例の dim は 1 つだけ
    assert table["sum"]["write"] == "sum(x, dim=1)"
    assert table["sum"]["means"].startswith(
        "合計。dim=1 を付けると、件ごとに計算する。sum(x, dim=1, keepdim=True) は"
    )
    assert table["argmax"]["write"] == "argmax(x, dim=1)"

    # 書き方がほかの関数と同じものは, その関数の例と同じ引数
    assert table["max_at"]["write"] == "max_at(v, i, n)"
    assert table["count"]["write"] == "count(x > 0, dim=1)"
    assert table["clip"] == {
        "name": "clip", "write": "clip(x, 下限, 上限)", "means": "範囲に収める"
    }

    # 式として読めない例 (0 か 1) は, 意味の方に残す
    assert table["bce"]["write"] == "bce(a, b)"
    assert "bce(logits, 0 か 1)" in table["bce"]["means"]
