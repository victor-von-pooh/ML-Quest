"""
画像や音声と一緒に置いた表の列に, 組として読み込めないファイルの場所が書いてあると
き, 文のモデルに渡すようには勧めず, 中身を読まないことと置き直し方を伝え, そのとお
りに置き直すと中身を使えることを確認するテスト
"""
from pathlib import Path
import shutil
from typing import Callable, Optional
import wave

import numpy as np
import pandas as pd
import pytest

from ml_quest import attach_data, inspect_data
from ml_quest.compose_files import file_text
from ml_quest.compose_guide import known_names
from ml_quest.compose_hints import misused_text
from ml_quest.compose_lines import Fault
from ml_quest.compose_role import PART, read_composed
from test_folder_pairs import started, written

# 件の数
ITEMS = 12

# 文の特徴を取り出すモデル
READER = "T: 学習済みのモデル sentence-transformers/all-MiniLM-L6-v2"

# 相手の列を, 数のように使う式と, 文のモデルに渡す式と, モデルの行で渡す式
PLAIN = ("k: 求める 1", "差: mean(k * {} ** 2)")
SPOKEN = (f"{READER}\nG: モデル 384 -> 4", "差: mean(G(T({})) ** 2)")
GIVEN = ("H: モデル {} -> 4", "差: mean(H({}) ** 2)")


def write_item(path: Path, index: int) -> None:
    """
    終わりの名前に合う形式で, 1 件のファイルを書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    index: int
        件の番号 (乱数の元)

    Returns
    ----------
    None
    """
    numbers = np.random.default_rng(index)
    kind = path.suffix
    if kind == ".png":
        pytest.importorskip("PIL.Image").fromarray(
            numbers.integers(0, 255, (12, 16, 3)).astype("uint8")
        ).save(path)
    elif kind == ".wav":
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(8000)
            file.writeframes(
                numbers.integers(-9000, 9000, 64).astype("<i2").tobytes()
            )
    elif kind == ".npy":
        np.save(path, numbers.normal(size=(6, 4)).astype("float32"))
    elif kind == ".npz":
        np.savez(path, values=numbers.normal(size=(6, 4)))
    else:
        np.savetxt(path, numbers.normal(size=(32, 3)))


def write_folder(
    root: Path, columns: dict[str, str], table: str = "metadata.csv",
    different: int = ITEMS
) -> Path:
    """
    ファイルと, その場所を書いた表を, 1 つのフォルダに置く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    columns: dict[str, str]
        列の名前から, ファイルの終わりの名前
    table: str = "metadata.csv"
        表の名前
    different: int = ITEMS
        初めの列のほかで使う, 違うファイルの数

    Returns
    ----------
    root: Path
        渡されたディレクトリ
    """
    first = next(iter(columns))
    root.mkdir(parents=True)
    rows = {"角度": [index * 10 for index in range(ITEMS)],
            "説明": [f"{index} 番目に撮った時の様子" for index in range(ITEMS)]}
    for place, (column, ending) in enumerate(columns.items()):
        rows[column] = [
            f"{place}_{index if column == first else index % different:02}"
            f"{ending}" for index in range(ITEMS)
        ]
        for index, name in enumerate(dict.fromkeys(rows[column])):
            write_item(root / name, index)
    pd.DataFrame(rows).to_csv(root / table, index=False)

    return root


@pytest.fixture
def folder(tmp_path: Path) -> Callable:
    """
    列の名前からファイルの終わりの名前を渡すと, フォルダを作ってデータに入れる関数
    """
    def attached(columns: dict[str, str], **options) -> dict:
        source = write_folder(tmp_path / "data", columns, **options)
        table = options.get("table")

        return attach_data(started(), str(source / table if table else source))

    return attached


def first_fault(problem: dict, texts: tuple, name: str) -> Fault:
    """
    列の名前を入れた式の, 初めの直す所を返す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    texts: tuple
        式で使うものと小さくするもの ({} に列の名前が入る)
    name: str
        列の名前

    Returns
    ----------
    fault: Fault
        直す所
    """
    reading = read_composed(written(
        problem, tuple(text.replace("{}", name) for text in texts)
    ))

    return reading.faults[0]


def notes_of(problem: dict, texts: tuple, name: str) -> list[str]:
    """
    列の名前を入れた式に直す所が無いことを確かめ, 確認を求める文を返す関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    texts: tuple
        式で使うものと小さくするもの ({} に列の名前が入る)
    name: str
        列の名前

    Returns
    ----------
    notes: list[str]
        文
    """
    reading = read_composed(written(
        problem, tuple(text.replace("{}", name) for text in texts)
    ))
    assert not reading.faults, reading.faults[0].message

    return [note.message for note in reading.notes]


@pytest.mark.parametrize(("main", "other", "words", "way"), [
    (".png", ".npz", "配列", "のは、画像と音声と点群と、.npy の配列です。"),
    (".wav", ".npz", "配列", "のは、画像と音声と、.npy の配列です。"),
    (".xyz", ".png", "画像", "表の列 file_name には画像の場所を書きます。点群は、"),
    (".xyz", ".npz", "配列", "点群と組にして読み込めるのは、.npy の配列です。"),
    (".xyz", ".xyz", "点群", "点群は、どちらも、1 件ずつ、")
])
@pytest.mark.parametrize("texts", [PLAIN, GIVEN])
def test_places_are_not_words(
    folder: Callable, main: str, other: str, words: str, way: str,
    texts: tuple
) -> None:
    """
    組として読み込めないファイルの場所の列を式で使うと, 文のモデルに渡すようには勧
    めず, 中身を読んでいないことと, 種類に合う置き直し方を伝える
    """
    problem = folder({"file_name": main, "相手": other})
    message = first_fault(problem, texts, "相手").message
    assert message.startswith(
        f"相手 は、{words}のファイルの場所 (例: 1_00{other}) を書いた列です。"
        f"{words}の中身は読み込んでいません。"
    )
    assert "読むのはファイルの名前の文字です。" in message
    assert way in message
    assert "T(相手)" not in message


def test_spoken_places_are_asked(folder: Callable) -> None:
    """
    ファイルの場所の列を文のモデルに渡す式は, 止めずに, 渡すのが名前の文字であるこ
    とを伝える
    """
    problem = folder({"file_name": ".png", "形": ".npz"})
    message, = notes_of(problem, SPOKEN, "形")
    assert "配列の中身ではなく、ファイルの名前の文字です。" in message
    assert "1 件ずつ、どの件も同じ形の .npy の配列に変えて" in message
    assert message.endswith("つもりなら、このままで構いません。")


def test_repeated_places_are_asked(folder: Callable) -> None:
    """
    同じファイルの場所が何度も出る列は, 種類ごとの番号としてモデルに渡るので, 中身
    でないことを伝える. 番号として使う式では, 何も言わない
    """
    problem = folder({"file_name": ".png", "形": ".npz"}, different=3)
    for texts in (GIVEN, ("H: モデル 3 -> 4", GIVEN[1])):
        message, = notes_of(problem, texts, "形")
        assert "どのファイルかを区別する番号です。" in message
    assert not notes_of(problem, ("k: 求める 形ごと", "差: mean(k[形] ** 2)"),
                        "形")


def test_places_in_the_list_of_names(folder: Callable) -> None:
    """
    式で使える名前の一覧と, 文のモデルに渡せる列の案内に, ファイルの場所の列を文と
    して出さない
    """
    problem = folder({"file_name": ".png", "形": ".npz"})
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert "配列のファイルの場所。配列の中身は読み込んでいない" in known["形"]
    assert "T(形)" not in known["形"]
    texts = (READER, "差: mean(T(image) ** 2)")
    message = first_fault(problem, texts, "").message
    assert message.endswith("渡せるのは、文字の列を 1 つだけです: 説明。")


def test_words_are_told_as_before(folder: Callable) -> None:
    """
    普通の文の列の案内は, 同じ表にファイルの場所の列があっても変わらない
    """
    problem = folder({"file_name": ".png", "形": ".npz"})
    assert first_fault(problem, PLAIN, "説明").message == misused_text("説明")
    assert "T(説明) と書いてください。" in misused_text("説明")
    assert first_fault(problem, GIVEN, "説明").message == (
        "説明 という名前がありません。使える名前: image、角度。名前の代わりに「1"
        "6」や「3 x 64 x 64」のように大きさだけを書くと、H(…) の形で、どの値でも"
        "渡せます。"
    )
    assert not notes_of(problem, SPOKEN, "説明")
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert known["説明"].endswith(
        "文なので、公開の文のモデルに渡す (例: T(説明))"
    )


@pytest.mark.parametrize(("ending", "words", "name"), [
    (".npy", "配列", "array"), (".xyz", "点群", "points"),
    (".npz", "配列", "array")
])
def test_tables_of_places(
    folder: Callable, ending: str, words: str, name: str
) -> None:
    """
    表だけを入れたときも, 配列と点群のファイルの場所の列を, 文として読むようには勧
    めない
    """
    problem = folder({"ファイル": ending}, table="list.csv")
    texts = tuple(text.replace("{}", "ファイル") for text in PLAIN)
    message, = [
        item["message"] for item in
        inspect_data(written(problem, texts))["findings"]
        if item["id"] == f"{PART}.compose.names"
    ]
    assert f"は、{words}のファイルの名前のようです。" in message
    assert "列 ファイル の名前を file_name に変えて、" in message
    assert f"式では、{words}は {name}、" in message
    assert ("1 件ずつ .npy に変えて" in message) == (ending == ".npz")
    assert "T(ファイル)" not in message
    note, = notes_of(problem, SPOKEN, "ファイル")
    assert "列 ファイル の名前を file_name に変えて、" in note


@pytest.mark.parametrize(("before", "after", "names"), [
    ({"file_name": ".png", "相手": ".npz"},
     {"file_name": ".png", "相手": ".npy"}, {"image", "array"}),
    ({"file_name": ".xyz", "相手": ".png"},
     {"file_name": ".png", "相手": ".npy"}, {"image", "array"}),
    ({"file_name": ".xyz", "相手": ".npy"},
     {"file_name": ".npy", "相手": ".npy"}, {"array", "target"}),
    ({"写真": ".png", "音": ".wav"},
     {"file_name": ".png", "音": ".wav"}, {"image", "sound"})
])
def test_advice_makes_pairs(
    tmp_path: Path, before: dict, after: dict, names: set
) -> None:
    """
    伝えたとおりに置き直すと, 組の中身が式で使える. 点群などは .npy の配列に変え, 写
    真と音声はそのままのファイルで置く
    """
    def usable(columns: dict, table: Optional[str] = None) -> set:
        source = write_folder(tmp_path / "data", columns,
                              **({"table": table} if table else {}))
        problem = attach_data(started(), str(source / table if table
                                             else source))
        shutil.rmtree(source)

        return {item["name"] for item in known_names(problem)}

    assert not names <= usable(
        before, None if "file_name" in before else "list.csv"
    )
    assert names <= usable(after)


def test_missing_partners_are_told(tmp_path: Path) -> None:
    """
    画像どうしのように組にできる種類でも, ファイルが見つからなければ, 置く場所を伝
    える
    """
    source = write_folder(tmp_path / "data",
                          {"file_name": ".png", "相手": ".png"})
    for file in source.glob("1_*.png"):
        file.unlink()
    problem = attach_data(started(), str(source))
    message = first_fault(problem, PLAIN, "相手").message
    assert "画像は、ファイルが見つかれば、組として読み込みます。" in message


def test_three_arrays_are_gathered(folder: Callable) -> None:
    """
    1 件に配列が 3 つあるときは, 1 件ずつの配列では組にできないので, 全ての件をまと
    めた配列にするように伝える
    """
    problem = folder({"file_name": ".npy", "相手": ".npy", "別": ".npy"})
    message = first_fault(problem, PLAIN, "相手").message
    assert "種類ごとに、全ての件を 1 つの .npy の配列" in message


def test_places_beside_graphs_are_counted() -> None:
    """
    ファイルと組にできないグラフの頂点の表では, 中身から計算した数の列にするように
    伝える
    """
    files = {"kind": "image", "example": "0.png", "beside": "graph"}
    message = file_text("写真", {"写真": {"column": "写真", "files": files}})
    assert "画像から計算した数を、表の数の列にして、" in message
