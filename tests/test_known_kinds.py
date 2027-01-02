"""
何の問題かの名前だけから, 学習のコードを書き出せる所まで答えが決まることを確か
めるテスト
"""
import copy
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import pytest

from ml_quest import (
    answer, attach_data, check, example_problem, get_value, make_project,
    new_problem, recipe_from, reduction_of, skeleton_type, with_reduction
)
from ml_quest.known_kinds import (
    BROADER_KINDS, DRAFTED_DATA, KIND_ANSWERS, KIND_DEFAULTS, KIND_MARKS,
    WRITTEN_KINDS, known_kind
)
from ml_quest.questions import PART, TEXT_COLUMN
from ml_quest.reduction_values import answered_kind
from ml_quest.support import WRITTEN_FORMS

from test_anomaly_skeleton import anomaly_problem
from test_demonstrations import finished, robot_problem, write_records
from test_generate_skeleton import generate_problem
from test_items_skeleton import kind_problem
from test_metric_recorded import (
    array_problem, denoise_problem, segments_problem, speech_problem
)
from test_policy_skeleton import policy_problem
from test_rank_skeleton import rank_problem
from test_reduction_values import errors, reduced
from test_table_skeleton import table_problem

# 何の問題かの名前ごとの, 問いに答えて作った問題と, 名前からは決まらずに残る問い
KINDS: dict[str, tuple[Callable[[], dict], tuple[str, ...]]] = {
    "領域分割": (lambda: kind_problem("mask"), ()),
    "点群の生成": (lambda: kind_problem("point_cloud"), ()),
    **{name: (speech_problem, ("target.column",))
       for name in ("文の生成", *WRITTEN_KINDS)},
    "音声の区間検出": (segments_problem, ("target.column",)),
    "音声の変換": (denoise_problem, ("target.column",)),
    "数値の配列の予測": (array_problem, ()),
    "異常検知": (anomaly_problem, ("anomaly.columns", "anomaly.capacity")),
    "画像の生成": (generate_problem, ()),
    "合成データの生成": (table_problem, ()),
    "推薦": (rank_problem, ("rank.user", "rank.item", "rank.time", "rank.k")),
    "強化学習": (policy_problem, (
        "policy.action_limits", "policy.stop", "policy.fallback",
        "policy.approver")),
}


def named_problem(kind: str, original: dict) -> dict:
    """
    元の問題のデータだけを入れ, 何の問題かを 6 項目に書いた問題を作る関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    original: dict
        問いに答えて作った問題

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("例")
    for key in ("data", "information"):
        if key in original:
            problem[key] = copy.deepcopy(original[key])
    problem = with_reduction(problem, reduced([kind]))

    return problem


@pytest.mark.parametrize("kind", KINDS)
def test_name_is_enough_to_write_project(kind: str, tmp_path: Path) -> None:
    """
    何の問題かを書けば, 名前から決まらない問いだけが残り, それに答えると, 問いに全て
    答えた問題と同じ型の学習のコードを書き出せることを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    build, left = KINDS[kind]
    original = build()
    problem = named_problem(kind, original)
    assert errors(problem) == [f"{PART}.{key}" for key in left]
    for key in left:
        problem = answer(problem, f"{PART}.{key}",
                         get_value(original, f"{PART}.{key}"))
    assert errors(problem) == []
    assert skeleton_type(problem) == skeleton_type(original)
    make_project(problem, tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")
    assert "(None)" not in script


def test_every_kind_is_tried() -> None:
    """
    名前を読める問題の全てに, 書き出しの確認と, 答えが無いときに入れる値があることを
    確かめる関数 (分類, 回帰, 時系列予測は test_reduction_values.py, 模倣学習は
    test_demonstrations_are_enough, キーポイント検出は test_coordinates_are_enough
    で確かめる)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tried = {*KINDS, "分類", "回帰", "時系列予測", "模倣学習", "キーポイント検出",
             *DRAFTED_DATA}
    assert tried == set(KIND_ANSWERS) == set(KIND_DEFAULTS)


@pytest.mark.parametrize("cameras", [(), ("top", "wrist")])
@pytest.mark.parametrize("first", ["data", "reduction"])
def test_demonstrations_are_enough(
    cameras: tuple, first: str, tmp_path: Path
) -> None:
    """
    実演の記録を入れて「模倣学習」と書けば, どちらが先でも, 行動の列も分け方も決まり,
    学習のコードを書き出せることを確かめる関数

    Parameters
    ----------
    cameras: tuple
        記録に入れるカメラの名前
    first: str
        先に入れるもの (data か reduction)
    tmp_path: Path
        書き出すフォルダ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records", cameras)
    problem = new_problem("例")
    if first == "data":
        problem = attach_data(problem, records, options={"chunk": 2})
    problem = with_reduction(problem, reduced(["模倣学習"]))
    if first == "reduction":
        problem = attach_data(problem, records, options={"chunk": 2})
    assert errors(problem) == []
    assert get_value(problem, f"{PART}.target.column") == "action_0_dx"
    assert get_value(problem, f"{PART}.group_column") == "episode"
    make_project(problem, tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    compile(script, "train.py", "exec")


@pytest.mark.parametrize("first", ["data", "reduction"])
def test_coordinates_are_enough(first: str, tmp_path: Path) -> None:
    """
    画像と座標の列を入れて「キーポイント検出」と書けば, どちらが先でも, 座標の列と座標
    系を答えるだけで書き出せて, 座標を 1 つしか選んでいなければ伝えることを確かめる関数

    Parameters
    ----------
    first: str
        先に入れるもの (data か reduction)
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    image = pytest.importorskip("PIL.Image")
    folder = tmp_path / "photos"
    folder.mkdir()
    for place in range(20):
        image.new("RGB", (16, 16), (place, 0, 0)).save(
            folder / f"{place:02}.png")
    pd.DataFrame({
        "file_name": [f"{place:02}.png" for place in range(20)],
        "x": [place / 20 for place in range(20)],
        "y": [1 - place / 20 for place in range(20)]
    }).to_csv(folder / "metadata.csv", index=False)
    problem = new_problem("例")
    if first == "data":
        problem = attach_data(problem, folder)
    problem = with_reduction(problem, reduced(["キーポイント検出"]))
    if first == "reduction":
        problem = attach_data(problem, folder)
    assert errors(problem) == [f"{PART}.target.column", f"{PART}.target.frame"]
    problem = answer(problem, f"{PART}.target.column", "x")
    problem = answer(problem, f"{PART}.target.frame", "normalized")
    assert ["求める座標は x だけです" in item["message"]
            for item in check(problem)] == [True]
    problem = answer(problem, f"{PART}.target.extra", ["y"])
    assert check(problem) == []
    make_project(problem, tmp_path / "project")
    script = (tmp_path / "project/train.py").read_text(encoding="utf-8")
    assert 'form="position"' in script

    # 回帰に書き直すと, 座標の答えは残らない
    plain = with_reduction(problem, reduced(["回帰"]))
    assert answered_kind(plain) == "回帰" and errors(plain) == []
    assert get_value(plain, f"{PART}.output") == "value"


def test_regression_is_not_read_as_imitation() -> None:
    """
    段の答えが同じ「回帰」と「模倣学習」を, 書き直しても取り違えず, 実演をまねる答え
    が回帰に残らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    marks = [f"{PART}.{key}" for key in KIND_MARKS["模倣学習"]]
    problem = with_reduction(new_problem("例"), reduced(["模倣学習"]))
    assert answered_kind(problem) == "模倣学習"
    assert all(get_value(problem, key) for key in marks)
    problem = with_reduction(problem, reduced(["回帰"]))
    assert answered_kind(problem) == "回帰"
    assert not any(get_value(problem, key) for key in marks)

    # 使う人が答えた回帰の手がかりは, 6 項目を書いても残す
    plain = with_reduction(new_problem("例"), reduced(["回帰"]))
    plain = answer(plain, f"{PART}.shapes", ["series"])
    plain = with_reduction(plain, reduced(["回帰"]))
    assert get_value(plain, f"{PART}.shapes") == ["series"]


def test_answered_imitation_is_kept(tmp_path: Path) -> None:
    """
    問いに答えて作った実演をまねる課題は「回帰」と書いても「模倣学習」と書いても, 選ん
    だ答えが 1 つも消えず, 書き出せるままなのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        実演の記録を置くフォルダ

    Returns
    ----------
    None
    """
    records = write_records(tmp_path / "records")
    original = finished(robot_problem(["series"], records))
    marks = {"keeps": ["behavior"], "shapes": ["series", "motion"],
             "clues": ["labels", "human"]}
    for key, values in marks.items():
        original = answer(original, f"{PART}.{key}", values)
    assert errors(original) == []
    named = with_reduction(original, reduced(["腕の動き"]))
    for before, kind in ((original, "回帰"), (original, "模倣学習"),
                         (named, "回帰")):
        problem = with_reduction(before, reduced([kind]))
        assert errors(problem) == []
        assert all(get_value(problem, f"{PART}.{key}") == values
                   for key, values in marks.items())
        assert answered_kind(problem) == "模倣学習"


def test_rows_of_one_demonstration_are_kept_together(tmp_path: Path) -> None:
    """
    実演の記録でない表では, 何回目の実演かを表す列を答えるまで, 評価が実際より良く出る
    ことを伝えるのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    pd.DataFrame({
        "angle": [row / 10 for row in range(60)],
        "motor": [row / 5 for row in range(60)],
        "trial": [row // 10 for row in range(60)]
    }).to_csv(tmp_path / "trials.csv", index=False)
    problem = attach_data(new_problem("例"), tmp_path / "trials.csv")
    problem = with_reduction(problem, reduced(["模倣学習"]))
    problem = answer(problem, f"{PART}.target.column", "motor")
    place = f"{PART}.group_column"
    assert [item["level"] for item in check(problem)
            if item["id"] == place] == ["warning"]
    problem = answer(problem, place, "trial")
    assert not [item for item in check(problem) if item["id"] == place]


def test_imitation_without_records_is_told(tmp_path: Path) -> None:
    """
    実演の記録でない画像のデータで「模倣学習」と書いたら, 何のデータが要るかを伝えるこ
    とを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    problem = new_problem("例")
    problem["data"] = {"source": str(tmp_path), "loader": "image_folder"}
    problem = with_reduction(problem, reduced(["模倣学習"]))
    told = [item["message"] for item in check(problem)
            if item["id"] == "reduction.data"]
    assert len(told) == 1 and "ロボットの実演の記録" in told[0]


@pytest.mark.parametrize("name, kind", [
    ("セマンティック セグメンテーション", "領域分割"), ("肺の領域分割", "領域分割"),
    ("音声認識", "文の生成"), ("翻訳", "文の生成"),
    ("音声のノイズ除去", "音声の変換"), ("X 線画像の領域分割", "領域分割"),
    ("動画の推薦", "推薦"), ("画像からの文の生成", "文の生成"),
    ("行動クローニング", "模倣学習"), ("カメラの画像からの模倣学習", "模倣学習"),
    ("動画からの模倣学習", None), ("言語モデルの模倣学習", None),
    ("対話の模倣学習", None), ("対話の文の生成", "文の生成"),
    ("LLM の模倣学習", None), ("会話の模倣学習", None), ("文体の模倣学習", None),
    ("会話の文の生成", "文の生成"), ("ドローンの模倣学習", "模倣学習"),
    ("発話区間の検出", "音声の区間検出"), ("設備の異常検知", "異常検知"),
    ("部屋の画像の生成", "画像の生成"), ("温度の数値の配列の予測", "数値の配列の予測"),
    # 受け取るデータが違う, 別の問題
    ("LiDAR の点群の領域分割", "点群の領域分割"), ("点ごとの分類", "点群の領域分割"),
    ("翼の表面の点ごとの値の予測", "点ごとの値の予測"), ("3D 再構成", "点群の生成"),
    ("流体の場の時間変化の予測", "場の時間変化の予測"), ("画像の異常検知", None),
    ("磁場の逆問題", "数値の配列の予測"), ("複素数の信号の復元", "数値の配列の予測"),
    ("音声の信号の復元", None), ("流れ場の時間変化の予測", "場の時間変化の予測"), ("市場の時間変化の予測", None),
    ("3 次元点群のセグメンテーション", "点群の領域分割"), ("契約書の要約", "文の生成"),
    ("写真からの 3 次元再構成", "点群の生成"), ("動画の要約", None),
    ("CT 画像のセグメンテーション", "領域分割"), ("動画像の領域分割", None),
    ("CT 画像セグメンテーション", "領域分割"), ("勤務の表の生成", None),
    ("タンパク質の配列の予測", None), ("CT の 3 次元再構成", None),
    ("X 線画像からの 3 次元再構成", None), ("MR 画像からの 3D 再構成", None),
    ("多視点画像からの点群の生成", "点群の生成"), ("3D 画像の領域分割", None),
    ("設備の外れ値検知", "異常検知"), ("時系列の異常検知", None),
    ("動画の生成", None), ("物体検出", None), ("３Ｄ の点群の生成", None),
    ("X 線画像の異常検知", None), ("監視カメラの異常検知", None),
    ("センサの時系列データの異常検知", None), ("LiDAR の領域分割", None),
    ("文章からの画像の生成", None), ("言語モデルの強化学習", None),
    ("文の異常検知", None), ("動画からの文の生成", None),
    ("LLM のファインチューニング", "言語モデルの追加学習"),
    ("大規模言語モデルの指示チューニング", "言語モデルの追加学習"),
    ("対話モデルの選好学習", "言語モデルの選好の学習"),
    ("日本語の言語モデルの継続事前学習", "言語モデルの継続事前学習"),
    ("視覚言語モデルの追加学習", None), ("知識蒸留", None),
    ("llm の fine-tuning", "言語モデルの追加学習"),
    ("LLM を微調整", "言語モデルの追加学習"),
    ("LLM の選好最適化", "言語モデルの選好の学習"),
    # 強化学習と, 答えの文を書かないモデルは別の問題
    ("強化学習による言語モデルの調整", None), ("報酬言語モデルの追加学習", None),
    ("マスク言語モデルの追加学習", None), ("DNA 言語モデルの追加学習", None),
    ("GPT-4 の微調整", "言語モデルの追加学習"),
    ("Llama 3.1 8B Instruct の追加学習", "言語モデルの追加学習"),
    ("internal 文書での LLM の追加学習", "言語モデルの追加学習"),
    ("超解像", "画像の変換"), ("衛星画像の超解像", "画像の変換"),
    ("写真のノイズの除去", "画像の変換"), ("画像のぼけの除去", "画像の変換"),
    # ノイズは「雑音」と書いた人も同じ問題にする
    ("写真の雑音の除去", "画像の変換"), ("画像の雑音除去", "画像の変換"),
    ("音声の雑音除去", "音声の変換"), ("音声の雑音の除去", "音声の変換"),
    ("音声のノイズの除去", "音声の変換"),
    ("動画の超解像", None), ("画像から画像への変換", "画像の変換"),
    ("音声の分離", "音源分離"), ("会議の音の分離", "音源分離"),
    ("画像ノイズ除去", "画像の変換"), ("白黒写真のカラー化", "画像の変換"),
    ("画像のノイズを除去", "画像の変換"), ("音楽の音源分離", "音源分離"),
    ("流れ場の超解像", None), ("風速場の超解像", None),
    ("レーダー信号の超解像", None),
    ("映像の音源分離", None), ("グラフの色付け", None),
    ("CAD の操作の生成", "図面の生成"), ("写真からの図面の生成", "図面の生成"),
    ("機械部品の図面の生成", "図面の生成"), ("3D CAD モデルの生成", "図面の生成"),
    ("文からの JSON の生成", "構造データの生成"), ("コード生成", "プログラムの生成"),
    ("説明文からのプログラムの生成", "プログラムの生成"),
    ("文書からの情報抽出", "構造データの生成"), ("組み立ての手順の生成", "手順の生成"),
    ("姿勢推定", "キーポイント検出"), ("画像からのつかむ位置の予測", "キーポイント検出"),
    ("手の 3D 姿勢推定", "キーポイント検出"), ("動画からの姿勢推定", None),
    ("物体の 6D 姿勢推定", None), ("カメラの姿勢推定", None),
    ("物体の把持位置の予測", "キーポイント検出"), ("把持点の検出", "キーポイント検出"),
    ("画像の物体のキーポイント検出", "キーポイント検出"), ("物体の姿勢推定", None),
    ("自己姿勢推定", None), ("分子の座標の予測", None),
    ("結晶の原子の座標の予測", None), ("心電図の特徴点検出", None),
    ("点群からの図面の生成", None), ("動画からの手順の生成", None),
    ("間取り図生成", "図面の生成"), ("CAD モデル生成", "図面の生成"),
    ("質問からの Text-to-SQL", "プログラムの生成"), ("作業手順生成", "手順の生成"),
    ("帳票からの構造化データの抽出", "構造データの生成"),
    ("バーコードの生成", None), ("分子の構造データの生成", None),
    # どのデータのことかが決まらない言い方
    ("ノイズ除去", None), ("セグメンテーション", None), ("区間検出", None),
])
def test_names_are_read_or_left(name: str, kind: Optional[str]) -> None:
    """
    よく使う言い方は読み, 似ていても受け取るデータが違う問題は読まないことを確かめ
    る関数

    Parameters
    ----------
    name: str
        書いた名前
    kind: Optional[str]
        KIND_ANSWERS の名前 (読まないものは None)

    Returns
    ----------
    None
    """
    assert known_kind(name) == kind


@pytest.mark.parametrize("before", KIND_ANSWERS)
def test_rewriting_leaves_no_old_answer(before: str) -> None:
    """
    何の問題かを書き直すと, 前の問題だけの答えが残らず, 初めから書いたときと同じ答え
    になることを確かめる関数

    Parameters
    ----------
    before: str
        書き直す前の問題

    Returns
    ----------
    None
    """
    first = with_reduction(new_problem("例"), reduced([before]))
    for after in KIND_ANSWERS:
        problem = with_reduction(first, reduced([after]))
        fresh = with_reduction(new_problem("例"), reduced([after]))
        assert errors(problem) == errors(fresh), after
        assert reduction_of(problem) == reduction_of(fresh), after


def test_assumed_answers_of_anomaly_are_told() -> None:
    """
    異常の記録が無いことと見分け方を, 仮に決めたこととして見せ, 記録があると答え直せ
    ば出さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced(["異常検知"]))
    texts = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    assert "どの行が異常かの記録は無いものとして学習する" in texts
    assert "正常な行の特徴を学び、そこから外れた行を異常とみなす" in texts
    problem = answer(problem, f"{PART}.target.source", "few")
    texts = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    assert not any("記録は無い" in text for text in texts)


@pytest.mark.parametrize("name, metric", [
    ("会議の文字起こし", "cer"), ("契約書の要約", "loss"),
    ("翻訳", "loss"), ("文章の要約", "loss"), ("音声認識", "cer"),
    ("文字起こし", "cer"), ("合成データの生成", "column_distance"),
])
def test_metric_fits_name(name: str, metric: str) -> None:
    """
    正しい文が 1 つに決まらない問題では, 文字の違いを数える指標を仮に選ばないことを
    確かめる関数

    Parameters
    ----------
    name: str
        書いた名前
    metric: str
        仮に選ぶ指標

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced([name]))
    assert get_value(problem, f"{PART}.evaluation.metric") == metric


@pytest.mark.parametrize("kind, loader, message", [
    ("異常検知", "image_folder", "表のデータからだけ作れます。入れたデータは画像です"),
    ("領域分割", "csv", "入れたデータは表です"),
    ("翻訳", None, "音声か文か画像のデータを入れてください"),
])
def test_data_of_other_kind_is_told(
    kind: str, loader: Optional[str], message: str
) -> None:
    """
    入れたデータの種類では学習のコードを作れない問題を, 黙って進めないことを確かめる
    関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    loader: Optional[str]
        データの読み込みの名前 (None ならデータを入れない)
    message: str
        伝える文の一部

    Returns
    ----------
    None
    """
    problem = new_problem("例")
    if loader is not None:
        problem["data"] = {"source": "data", "loader": loader}
    problem = with_reduction(problem, reduced([kind]))
    found = [item["message"] for item in check(problem)
             if item["id"] == "reduction.data"]
    assert len(found) == 1 and message in found[0]


@pytest.mark.parametrize("kind, name", [
    ("異常検知", "教師あり異常検知"), ("異常検知", "時系列の異常検知"),
    ("推薦", "商品推薦"), ("文の生成", "手書き文の生成"),
])
def test_answered_problem_takes_longer_name(kind: str, name: str) -> None:
    """
    問いに全て答えた問題には, 前に言葉の付いた名前を書いても, 食い違いと言わないこと
    を確かめる関数

    Parameters
    ----------
    kind: str
        KIND_ANSWERS の名前
    name: str
        書く名前

    Returns
    ----------
    None
    """
    original = KINDS[kind][0]()
    problem = with_reduction(original, reduced([name]))
    assert errors(problem) == []
    assert problem["ml"] == original["ml"]


@pytest.mark.parametrize("before, after", [
    (before, after) for before in KIND_MARKS for after in ("分類", "回帰")
    # 模倣学習とキーポイント検出は回帰とも言えるので, 前の答えを残す
    if BROADER_KINDS.get(before) != after
])
def test_unread_name_between_leaves_no_old_answer(
    before: str, after: str
) -> None:
    """
    読めない名前を間に書いても, その前の問題だけの答えが残らないことを確かめる関数

    Parameters
    ----------
    before: str
        初めに書く問題
    after: str
        最後に書く問題

    Returns
    ----------
    None
    """
    problem = new_problem("例")
    for kind in (before, "まだ名前の無い問題", after):
        problem = with_reduction(problem, reduced([kind]))
    fresh = with_reduction(new_problem("例"), reduced([after]))
    for key in KIND_MARKS[before]:
        place = f"{PART}.{key}"
        assert get_value(problem, place) == get_value(fresh, place)
    assert answered_kind(problem) == after


@pytest.mark.parametrize("kind, shape", WRITTEN_KINDS.items())
def test_written_kinds_tell_what_to_check(
    kind: str, shape: str, tmp_path: Path
) -> None:
    """
    図面やプログラムなどは, 文の列を選ぶだけで書き出せて, 文として書き出すことと, 別に
    確認することを伝えるのを確かめる関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    shape: str
        出すものの形の値
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    pd.DataFrame({
        "request": [f"幅が {size} で高さが 20 の箱を作る" for size in range(40)],
        "written": [f"box({size}, 20)\nend" for size in range(40)]
    }).to_csv(tmp_path / "pairs.csv", index=False)
    problem = attach_data(new_problem("例"), tmp_path / "pairs.csv")
    problem = with_reduction(problem, reduced([kind]))
    assert answered_kind(problem) == kind
    assert errors(problem) == [f"{PART}.target.column", TEXT_COLUMN]
    problem = answer(problem, f"{PART}.target.column", "written")
    problem = answer(problem, TEXT_COLUMN, "request")
    assert errors(problem) == []
    make_project(problem, tmp_path / "project")
    recipe = recipe_from(problem)["recipe"]
    assert recipe["item_steps"] and recipe["target_steps"]
    told = {entry["text"]: entry["item"]
            for entry in reduction_of(problem)["assumed"]}
    form, checks = WRITTEN_FORMS[shape]
    assert told[f"{form}、決まった書き方の文として書き出す"] == "problems"
    assert told[f"{checks}は、出てきた文で別に確認する"] == "check"

    # 文の生成に書き直すと, 書き方の文は残らない
    plain = with_reduction(problem, reduced(["文の生成"]))
    assert answered_kind(plain) == "文の生成"
    assert not {entry["text"] for entry in reduction_of(plain)["assumed"]} & {
        f"{form}、決まった書き方の文として書き出す"}


def test_answered_writing_keeps_wider_name() -> None:
    """
    問いに答えて作った図面を書き出す課題は「文の生成」と書いても, 選んだ答えが消えない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    original = answer(speech_problem(), f"{PART}.shapes", ["drawing"])
    assert answered_kind(original) == "図面の生成"
    for kind in ("文の生成", "図面の生成", "間取りの説明文の生成"):
        problem = with_reduction(original, reduced([kind]))
        assert errors(problem) == []
        assert get_value(problem, f"{PART}.shapes") == ["drawing"]


def test_writing_follows_new_name() -> None:
    """
    書き方を答えた問題に別の書き方の名前を書くと, 新しい書き方だけが残り, 書き方でない
    形の答えは残ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    original = answer(speech_problem(), f"{PART}.shapes", ["text", "drawing"])
    assert answered_kind(original) == "図面の生成"
    problem = with_reduction(original, reduced(["プログラムの生成"]))
    assert get_value(problem, f"{PART}.shapes") == ["text", "program"]
    assert errors(problem) == []
    problem = with_reduction(problem, reduced(["図面の生成"]))
    assert get_value(problem, f"{PART}.shapes") == ["text", "drawing"]
    assert errors(problem) == []


def test_writing_keeps_answered_method() -> None:
    """
    作り方だけを先に選んであれば, 名前を書いても替わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = answer(new_problem("例"), f"{PART}.method", "scratch")
    problem = with_reduction(problem, reduced(["図面の生成"]))
    assert get_value(problem, f"{PART}.method") == "scratch"


def test_speech_metric_is_not_left() -> None:
    """
    音声認識の指標が, 図面の生成に書き直した後に残らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    metric = f"{PART}.evaluation.metric"
    problem = with_reduction(new_problem("例"), reduced(["音声認識"]))
    assert get_value(problem, metric) == "cer"
    problem = with_reduction(problem, reduced(["図面の生成"]))
    assert get_value(problem, metric) == "loss"


def test_structured_target_is_replaced() -> None:
    """
    まだ書き出せない正解の種類を選んでいた問題も, 名前を書き直せば文として書き出す答え
    に替わることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    original = answer(speech_problem(), f"{PART}.target.kind", "structured")
    assert answered_kind(original) != "構造データの生成"
    problem = with_reduction(original, reduced(["構造データの生成"]))
    assert get_value(problem, f"{PART}.target.kind") == "text"
    assert answered_kind(problem) == "構造データの生成"


@pytest.mark.parametrize("first, then", [
    ("異常検知", "監視カメラの異常検知"), ("画像の生成", "文章からの画像の生成"),
    ("領域分割", "LiDAR の領域分割"),
])
def test_rewriting_to_other_data_is_told(first: str, then: str) -> None:
    """
    受け取るデータの違う問題に書き直したら, 前の問題のまま進めず, 作れないことを伝え
    るのを確かめる関数

    Parameters
    ----------
    first: str
        初めに書く名前
    then: str
        書き直す名前

    Returns
    ----------
    None
    """
    problem = with_reduction(new_problem("例"), reduced([first]))
    problem = with_reduction(problem, reduced([then]))
    assert "reduction.problems" in errors(problem)


@pytest.mark.parametrize("values, stopped", [
    (["cat", "dog"], False), ([1, 2], True),
])
def test_table_of_words_is_not_stopped(
    values: list, stopped: bool, tmp_path: Path
) -> None:
    """
    入力の文の列をこれから選ぶ表は, 短い言葉の列でも止めず, 数の列だけの表は止めること
    を確かめる関数

    Parameters
    ----------
    values: list
        列の値
    stopped: bool
        止めるか
    tmp_path: Path
        表を置くフォルダ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    table = pd.DataFrame({"source": values * 20, "result": values[::-1] * 20})
    table.to_csv(tmp_path / "words.csv", index=False)
    problem = attach_data(new_problem("例"), tmp_path / "words.csv")
    problem = with_reduction(problem, reduced(["翻訳"]))
    assert ("reduction.data" in errors(problem)) is stopped


def test_own_part_is_not_stopped() -> None:
    """
    自分で組み立てる段は, データの種類で止めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    own = answer(answer(new_problem("例"), "ml.use", True), f"{PART}.role",
                 "compose")
    own["data"] = {"source": "data", "loader": "image_folder"}
    for kind in ("異常検知", "翻訳"):
        assert "reduction.data" not in errors(
            with_reduction(own, reduced([kind])))


def test_metric_follows_new_name() -> None:
    """
    同じ問題の中で名前を書き直すと, 仮に選んだ指標も替わり, 使う人が選んだほかの指標
    は替わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    key = f"{PART}.evaluation.metric"
    problem = with_reduction(new_problem("例"), reduced(["音声認識"]))
    problem = with_reduction(problem, reduced(["翻訳"]))
    assert get_value(problem, key) == "loss"
    problem = with_reduction(problem, reduced(["文字起こし"]))
    assert get_value(problem, key) == "cer"
    chosen = with_reduction(new_problem("例"), reduced(["回帰"]))
    chosen = answer(chosen, key, "rmse")
    assert get_value(with_reduction(chosen, reduced(["回帰"])), key) == "rmse"


def test_old_target_is_not_learned() -> None:
    """
    正解の種類が違う問題に書き直すと, 前の正解の列が残らないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    problem = example_problem("総菜を作る量")
    kept = with_reduction(problem, reduced(["回帰"]))
    assert get_value(kept, f"{PART}.target.column") == "sales"
    moved = with_reduction(problem, reduced(["領域分割"]))
    assert get_value(moved, f"{PART}.target.column") is None
