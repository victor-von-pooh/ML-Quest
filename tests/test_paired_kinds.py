"""
画像の変換と音源分離が, 名前と, フォルダに分けたファイルだけで進むことを確かめるテスト
"""
from pathlib import Path
from typing import Optional

import pytest

from ml_quest import (
    answer, attach_data, check, get_value, make_project, new_problem,
    reduction_of, reread_data, skeleton_type, stale_reading, with_reduction
)
from ml_quest.compose_pair_drafts import (
    GIVEN_WORDS, WHOLE_GIVENS, guessed_file, is_called
)
from ml_quest.known_kinds import PAIRED_NAMES
from ml_quest.problem import applies, worded
from ml_quest.questions import BY_ID, PAIRED, PAIRED_TEXTS, PART

from test_folder_pairs import write_pictures, write_sounds
from test_reduction_values import errors, reduced

pytest.importorskip("ml_eda.filepairs")

LINES = f"{PART}.compose"


def named_problem(kind: str, source: Path, first: str = "name") -> dict:
    """
    名前とデータだけを入れた問題を返す関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    source: Path
        データの場所
    first: str = "name"
        先に入れるもの (name か data)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = new_problem("例")
    if first == "data":
        problem = attach_data(problem, source)
    problem = with_reduction(problem, reduced([kind]))
    if first == "name":
        problem = attach_data(problem, source)
    if stale_reading(problem):
        problem = reread_data(problem)

    return problem


@pytest.mark.parametrize("first", ["name", "data"])
def test_pictures_are_converted(first: str, tmp_path: Path) -> None:
    """
    画像を 2 つのフォルダに分けて入れれば, どちらが先でも, ノイズの無い側を求める式が入っ
    て書き出せ, 何をどう学ぶかを仮に決めたこととして見せることを確かめる関数

    Parameters
    ----------
    first: str
        先に入れるもの
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("noisy", "clean"))
    problem = named_problem("画像のノイズ除去", source, first)
    assert get_value(problem, PAIRED) == "clean"
    lines = get_value(problem, f"{LINES}.names").split("\n")
    assert lines[1:] == ["F: モデル image -> clean と同じ", "予測 = image + F(image)"]
    assert check(problem) == [] and skeleton_type(problem) == "compose"
    make_project(problem, tmp_path / "project")
    assert (tmp_path / "project/train.py").exists()
    told = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    assert "「noisy」の画像から、「clean」の画像を求めるように学習する" in told
    assert "「noisy」との差分だけを学習する (残差学習)" in told

    # 逆を選ぶと, 式と文も逆になる
    turned = answer(problem, PAIRED, "noisy")
    assert "予測 = clean + F(clean)" in get_value(turned, f"{LINES}.names")
    assert check(turned) == []


def test_unlike_pictures_are_read_as_pairs(tmp_path: Path) -> None:
    """
    中身の似ていない画像のフォルダも, クラスでなく組として読み, 差ではなく画像そのものを
    学ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("input", "sketch"), False)
    problem = named_problem("画像の変換", source)
    assert get_value(problem, PAIRED) == "sketch" and check(problem) == []
    assert get_value(problem, f"{LINES}.names").endswith("\n予測 = F(image)")


def test_unknown_folders_are_asked(tmp_path: Path) -> None:
    """
    求めたい画像のフォルダが名前から分からなければ, 選ばずに聞くことを確かめる関数 (取
    り違えると, 逆を学ぶため)

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("a", "b"))
    problem = named_problem("画像の変換", source)
    title = PAIRED_TEXTS["画像の変換"]["title"]
    assert [item["message"] for item in check(problem)] == [
        f"「{title}」に答えてください。"]
    asked = worded(problem, BY_ID[PAIRED])
    assert [item["value"] for item in asked["choices"]] == ["a", "b"]
    assert check(answer(problem, PAIRED, "b")) == []

    # フォルダの違うデータに入れ替えると, 前の答えは残らない
    other = write_pictures(tmp_path / "other", ("blur", "sharp"))
    problem = attach_data(answer(problem, PAIRED, "b"), other)
    assert get_value(problem, PAIRED) == "sharp" and check(problem) == []


@pytest.mark.parametrize("kind, labels, label", [
    ("image", ["before", "after"], "after"), ("image", ["lr", "hr"], "hr"),
    ("image", ["入力画像", "正解画像"], "正解画像"),
    ("image", ["変換元", "変換先"], "変換先"), ("image", ["low", "high"], "high"),
    ("image", ["original", "enhanced"], "enhanced"),
    ("image", ["file_name", "clean_file_name"], "clean_file_name"),
    ("image", ["input_file_name", "file_name"], "file_name"),
    ("image", ["photo", "map"], None), ("image", ["image", "mask"], None),
    ("image", ["original", "anime"], None), ("image", ["前", "後ろ"], None),
    ("image", ["high_noise", "low_noise"], None),
    ("image", ["high_iso", "low_iso"], None),
    ("image", ["before_compression", "after_compression"], None),
    ("image", ["original", "after_jpeg"], None),
    ("image", ["hazy", "clear"], "clear"),
    ("image", ["input", "noise"], None), ("image", ["復元前", "完成"], None),
    ("image", ["clean", "sharp"], None), ("image", ["a", "b"], None),
    ("image", ["noisy"], None), ("audio", ["録音", "混ざっていない声"], None),
    ("audio", ["mix", "voice", "street"], "mix"),
    ("audio", ["混ざった音", "声"], "混ざった音"), ("audio", ["x", "y"], None),
])
def test_folders_are_guessed_by_names(
    kind: str, labels: list, label: Optional[str]
) -> None:
    """
    フォルダの名前から 1 つに決まるときだけ選ぶことを確かめる関数

    Parameters
    ----------
    kind: str
        ファイルの種類
    labels: list
        フォルダの名前
    label: Optional[str]
        選ぶ名前 (選ばなければ None)

    Returns
    ----------
    None
    """
    assert guessed_file(kind, labels) == label


@pytest.mark.parametrize("label", ["雑音あり", "ノイズあり"])
def test_noisy_folder_is_called_either_way(label: str) -> None:
    """
    「雑音あり」と「ノイズあり」のどちらのフォルダも, 入力の側とみなすことを確かめる
    関数

    Parameters
    ----------
    label: str
        フォルダの名前

    Returns
    ----------
    None
    """
    assert is_called(label, GIVEN_WORDS, WHOLE_GIVENS)


def test_sounds_are_separated(tmp_path: Path) -> None:
    """
    混ざった音と分けた音のフォルダを入れれば, 音ごとに 1 つのモデルを使う式が入り, 書
    き出せることを確かめる関数 (長さを数で書かないので, 読み込みの設定で長さを変えても合
    う)

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    problem = named_problem("音源分離", write_sounds(tmp_path / "data"))
    assert get_value(problem, PAIRED) == "mix" and check(problem) == []
    assert get_value(problem, f"{LINES}.names").split("\n")[1:] == [
        "F1: モデル audio -> high と同じ", "F2: モデル audio -> low と同じ",
        "予測1 = F1(audio)", "予測2 = F2(audio)"]
    make_project(problem, tmp_path / "project")
    told = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    assert "「mix」の音から、「high」「low」の音を取り出すように学習する" in told


def test_table_column_is_named(tmp_path: Path) -> None:
    """
    組の場所を表に書いたデータでは, 使う人の書いた列の名前で聞くことを確かめる関数 (ど
    ちらが正解かは, 列の順から決まらない)

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("target", "cond"))
    places = sorted(path.name for path in (source / "cond").iterdir())
    (source / "metadata.csv").write_text("\n".join([
        "file_name,sketch_file_name",
        *(f"target/{name},cond/{name}" for name in places)]) + "\n")
    problem = named_problem("画像の変換", source)
    asked = worded(problem, BY_ID[PAIRED])
    assert get_value(problem, PAIRED) is None
    assert [item["value"] for item in asked["choices"]] == [
        "file_name", "sketch_file_name"]
    problem = answer(problem, PAIRED, "file_name")
    told = [entry["text"] for entry in reduction_of(problem)["assumed"]]
    assert ("「sketch_file_name」の画像から、「file_name」の画像を求めるように学習する"
            in told) and check(problem) == []


def test_rewritten_lines_are_not_told(tmp_path: Path) -> None:
    """
    使う人が式を書き直すと, アプリが入れた式の説明を見せないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("noisy", "clean"))
    problem = named_problem("画像の変換", source)
    lines = get_value(problem, f"{LINES}.names")
    problem = answer(problem, f"{LINES}.names", lines.replace("image +", ""))
    assert not any("noisy" in entry["text"]
                   for entry in reduction_of(problem)["assumed"])


@pytest.mark.parametrize("kind", PAIRED_NAMES)
def test_unfit_files_are_told(kind: str, tmp_path: Path) -> None:
    """
    種類の違うファイルでは, 答えられない問いを出さず, 要るデータを伝えることを確かめる
    関数

    Parameters
    ----------
    kind: str
        何の問題かの名前
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = (write_sounds(tmp_path / "data") if kind == "画像の変換" else
              write_pictures(tmp_path / "data", ("noisy", "clean")))
    problem = named_problem(kind, source)
    assert not applies(problem, BY_ID[PAIRED])
    told = [item["message"] for item in check(problem)]
    assert len(told) == 1 and PAIRED_NAMES[kind] in told[0]


def test_rewritten_kind_reads_classes_again(tmp_path: Path) -> None:
    """
    画像の変換から分類に書き直すと, 組の答えと式が残らず, フォルダをクラスとして読み直
    せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        データを置くフォルダ

    Returns
    ----------
    None
    """
    source = write_pictures(tmp_path / "data", ("cat", "dog"), False)
    problem = answer(named_problem("画像の変換", source), PAIRED, "dog")
    problem = with_reduction(problem, reduced(["分類"]))
    assert stale_reading(problem)
    problem = reread_data(problem)
    assert get_value(problem, f"{LINES}.names") is None
    assert get_value(problem, f"{PART}.role") == "predict"
    # 聞くのは, 初めから分類と書いたときと同じ, クラスの列だけ
    assert errors(problem) == [f"{PART}.target.column"]
    assert "label" in get_value(problem, "information.columns")
