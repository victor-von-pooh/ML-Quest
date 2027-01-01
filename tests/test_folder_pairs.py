"""
フォルダに分けた画像や音声の組を, 式で組み立てる課題で, クラスでなく組として読み,
式で使って書き出せることを確認するテスト
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import wave
from typing import Optional

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, inspect_data, make_project, new_problem,
    next_steps, questions, recipe_from, reread_data, stale_reading
)
from ml_quest.array_times import FOLDER_LOADER
from ml_quest.compose_guide import known_names
from ml_quest.folder_pairs import (
    EVERY_WAY, FOLDER_KINDS, FOLDERS_OPTION, PAIR_WAY
)
from ml_quest.reread import OPTION_VALUES
from shared import TRAINING, export_dataset

PART = "ml.parts.0"
ROLE, NAMES = f"{PART}.role", f"{PART}.compose.names"

# 組の数
ITEMS = 12

# ぼけた画像をきれいな画像に戻す式と, 混ざった音を 2 つに分ける式
RESTORE = ("G: モデル image -> sharp と同じ", "差: mse(G(image), sharp)")
UNMIX = ("S: モデル audio -> 2 x 64",
         "差: mse(S(audio)[:, 0:1], high) + mse(S(audio)[:, 1:2], low)")


def write_pictures(
    root: Path, names: tuple, alike: bool = True, lost: int = 0
) -> Path:
    """
    同じ番号の名前の画像を, 2 つのフォルダに分けて書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    names: tuple
        件の側と相手のフォルダの名前
    alike: bool = True
        相手を, 件の側の画像に 40 を足したものにするか (しなければ関係の無い画
        像)
    lost: int = 0
        相手を書かない件の数

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    image_module = pytest.importorskip("PIL.Image")
    numbers = np.random.default_rng(0)
    for name in names:
        (root / name).mkdir(parents=True)
    for index in range(ITEMS):
        pixels = numbers.integers(0, 200, (12, 16, 3))
        other = pixels + 40 if alike else numbers.integers(0, 255, (12, 16, 3))
        for name, values in zip(names, (pixels, other)):
            if name == names[1] and index < lost:
                continue
            image_module.fromarray(values.astype("uint8")).save(
                root / name / f"{index:02}.png"
            )

    return root


def write_sounds(root: Path) -> Path:
    """
    2 つの音と, それを足した音を, 3 つのフォルダに分けて書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    numbers = np.random.default_rng(0)
    times = np.arange(64) / 8000
    for index in range(ITEMS):
        size, turn = numbers.uniform(2000, 9000, 2), numbers.uniform(0, 6, 2)
        low, high = [
            size[place] * np.sin(2 * np.pi * tone * times + turn[place])
            for place, tone in enumerate((300, 2000))
        ]
        for name, values in (("mix", low + high), ("low", low),
                             ("high", high)):
            (root / name).mkdir(parents=True, exist_ok=True)
            with wave.open(str(root / name / f"{index}.wav"), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(8000)
                file.writeframes(values.astype("<i2").tobytes())

    return root


def write_arrays(root: Path, name: str, shape: tuple) -> Path:
    """
    画像と同じ番号の名前の配列を, 画像の隣のフォルダに書く関数

    Parameters
    ----------
    root: Path
        画像のフォルダを置いたディレクトリ
    name: str
        配列のフォルダの名前
    shape: tuple
        配列 1 件の形

    Returns
    ----------
    root: Path
        渡されたディレクトリ
    """
    (root / name).mkdir(parents=True)
    for index in range(ITEMS):
        np.save(root / name / f"{index:02}.npy",
                np.full(shape, index, dtype="float32"))

    return root


def started(texts: Optional[tuple] = None, role: str = "compose") -> dict:
    """
    役割と, あれば式にも答えた, データを入れる前の問題の設定を作る関数

    Parameters
    ----------
    texts: Optional[tuple] = None
        式で使うものと小さくするもの
    role: str = "compose"
        役割

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda.filepairs")
    problem = answer(new_problem("試し"), "ml.use", True)
    problem = answer(problem, ROLE, role)
    for part, text in zip(("names", "terms"), texts or ()):
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


def written(problem: dict, texts: tuple) -> dict:
    """
    データを入れた後に, 式に答える関数

    Parameters
    ----------
    problem: dict
        問題の設定
    texts: tuple
        式で使うものと小さくするもの (ほかの欄は, 例が入っていても空にする)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    for part, text in zip(("names", "terms", "measures", "uses"),
                          (*texts, None, None)):
        problem = answer(problem, f"{PART}.compose.{part}", text)

    return problem


def exported(problem: dict, place: Path) -> dict[str, np.ndarray]:
    """
    レシピの下書きのままデータセットを書き出し, 入力データごとの配列を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    place: Path
        書くディレクトリ

    Returns
    ----------
    arrays: dict[str, np.ndarray]
        入力データの名前から, 学習用と検証用をつないだ配列
    """
    eda = pytest.importorskip("ml_eda")
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    eda.export_dataset(data, start["recipe"], place)
    dataset = eda.load_dataset(place)
    parts = [dataset.materials(name) for name in ("train", "valid")]
    arrays = {name: np.concatenate([part[name] for part in parts])
              for name in parts[0]}

    return arrays


def messages(problem: dict) -> str:
    """
    データの気付きの文をつないで返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        文
    """
    text = "".join(item["message"]
                   for item in inspect_data(problem)["findings"])

    return text


def test_pictures_are_read_as_pairs(tmp_path: Path) -> None:
    """
    フォルダに分けた画像の組は, 設定を選ばなくても組として読み, 相手をフォルダの
    名前で式に書けて, 同じ番号の組のまま書き出せる
    """
    source = write_pictures(tmp_path / "data", ("blur", "sharp"))
    problem = written(attach_data(started(), str(source)), RESTORE)
    assert problem["data"]["options"] == {FOLDERS_OPTION: PAIR_WAY}
    assert problem["data"]["shapes"] == {
        "image": {"shape": [3, 12, 16], "folder": "blur"},
        "sharp": {"shape": [3, 12, 16], "material": "sharp",
                  "column": "sharp", "kind": "image"}
    }
    known = {item["name"]: item["text"] for item in known_names(problem)}
    assert known["image"] == "データの画像「blur」"
    assert known["sharp"] == "データの画像と組にした画像「sharp」"
    text = next(item["help"] for item in questions(problem)
                if item["id"] == NAMES)
    assert ("image (3 x 12 x 16、フォルダ「blur」の画像)、"
            "sharp (3 x 12 x 16、組の相手)。") in text
    assert [item["message"] for item in check(problem)
            if item["level"] == "error" and ".compose." in item["id"]] == []
    assert recipe_from(problem)["recipe"]["materials"] == [
        {"name": "sharp", "kind": "image", "column": "sharp", "align": True}
    ]
    arrays = exported(problem, tmp_path / "dataset")
    assert len(arrays["x"]) < ITEMS + 1
    np.testing.assert_allclose(arrays["sharp"] - arrays["x"], 40 / 255,
                               atol=1e-6)


def test_sounds_are_read_as_pairs(tmp_path: Path) -> None:
    """
    混ざった音と元の 2 つの音も, 組として読んで書き出せる
    """
    source = write_sounds(tmp_path / "data")
    problem = written(attach_data(started(), str(source)), UNMIX)
    assert {name: trait["shape"] for name, trait
            in problem["data"]["shapes"].items()} == {
        "audio": [1, 64], "high": [1, 64], "low": [1, 64]
    }
    arrays = exported(problem, tmp_path / "dataset")
    np.testing.assert_allclose(arrays["high"] + arrays["low"], arrays["x"],
                               atol=1e-3)


@pytest.mark.parametrize(("shape", "told"), [
    # 件の側の音声と同じ長さの波形と, 長い波形
    ((64,), "64 個の数の並び"), ((1, 9000), "9,000 個の数の並び"),
    # 公開のモデルの特徴と, 周波数と時刻の表
    ((768,), ""), ((33, 9000), "")
])
def test_sounds_given_as_arrays_are_told(
    shape: tuple, told: str, tmp_path: Path
) -> None:
    """
    音声と組にした配列が音の波形に見えるときだけ, 音声のファイルで入れ直すことを
    勧める. 式で組み立てない課題では何も言わない
    """
    source = write_sounds(tmp_path / "all")
    shutil.copytree(source / "mix", tmp_path / "data" / "mix")
    write_arrays(tmp_path / "data", "tone", shape)
    problem = attach_data(started(), str(tmp_path / "data"))
    assert problem["data"]["shapes"]["tone"]["shape"] == [*shape]
    text = messages(problem)
    assert (f"「tone」の 1 件は、{told}です。これが音なら、.npy でなく WAV" in
            text) == bool(told)
    assert ("音声のファイルにして" in text) == bool(told)
    assert "音声のファイルにして" not in messages(
        answer(problem, ROLE, "predict")
    )


def test_named_columns_are_pairs(tmp_path: Path) -> None:
    """
    正解の表の列で指した相手も, 分け方を選ばずに式で使える
    """
    source = write_pictures(tmp_path / "data", ("a", "b"), alike=False)
    (source / "metadata.csv").write_text("file_name,after\n" + "".join(
        f"a/{index:02}.png,b/{index:02}.png\n" for index in range(ITEMS)
    ), encoding="utf-8")
    problem = attach_data(started(), str(source))
    assert problem["data"].get("options") is None
    assert problem["data"]["shapes"]["after"]["kind"] == "image"
    problem = written(problem, ("G: モデル image -> after と同じ",
                                "差: mse(G(image), after)"))
    assert exported(problem, tmp_path / "dataset")["after"].shape[1:] == (
        3, 12, 16
    )


def test_role_decides_pairs(tmp_path: Path) -> None:
    """
    式で組み立てない課題では今までどおりクラスとして読み, 役割を変えると, 読み直
    しを求め, 読み直した結果は, 答えてから入れたのと同じになる
    """
    source = str(write_pictures(tmp_path / "data", ("blur", "sharp")))
    classes = attach_data(started(role="predict"), source)
    assert classes["data"].get("options") is None
    assert "label" in classes["information"]["columns"]
    assert stale_reading(classes) == []

    other = answer(classes, ROLE, "compose")
    assert stale_reading(other) == [ROLE]
    again = reread_data(other)
    assert again["data"] == attach_data(started(), source)["data"]
    assert stale_reading(again) == []

    back = answer(again, ROLE, "predict")
    assert stale_reading(back) == [ROLE]
    assert reread_data(back)["data"] == classes["data"]
    assert stale_reading(answer(again, "ml.use", False)) == []


def test_unlike_folders_wait_for_the_name(tmp_path: Path) -> None:
    """
    中身の似ていないフォルダは, クラスに同じ番号を付けただけかもしれないので 1 つ
    ずつ読み, そのことを伝える. フォルダの名前は, 種類ごとの番号で使える. 相手の名
    前を式に書くと, 読み直しを求める
    """
    source = write_pictures(tmp_path / "data", ("line", "target"), alike=False)
    problem = attach_data(started(), str(source))
    assert list(problem["data"]["shapes"]) == ["image", "label"]
    assert stale_reading(problem) == []
    text = messages(problem)
    assert "フォルダ「line」「target」の画像を、1 つずつ別のデータとして" in text
    assert "target_picture を式に書いてから" in text

    # モデルに付けた名前がフォルダと同じでも, 組とはみなさない
    named = answer(problem, NAMES, "target: モデル image -> 1")
    assert stale_reading(named) == []

    for name in ("target_picture", "target"):
        asked = answer(problem, NAMES, f"G: モデル image -> {name} と同じ")
        assert stale_reading(asked) == [NAMES]
        again = reread_data(asked)
        assert list(again["data"]["shapes"]) == ["image", "target_picture"]
        assert stale_reading(again) == []
        assert "1 つずつ別のデータとして" not in messages(again)


def test_chosen_way_is_kept(tmp_path: Path) -> None:
    """
    分け方を設定で選んでいれば, 答えで替えない
    """
    source = str(write_pictures(tmp_path / "data", ("blur", "sharp")))
    problem = attach_data(started(), source, options={FOLDERS_OPTION: "class"})
    assert list(problem["data"]["shapes"]) == ["image", "label"]
    assert problem["data"]["shapes"]["label"]["names"] == ["blur", "sharp"]
    assert stale_reading(problem) == []
    again = reread_data(problem)
    assert again["data"]["options"] == {FOLDERS_OPTION: "class"}


def test_plain_folders_are_not_pairs(tmp_path: Path) -> None:
    """
    1 つのフォルダと, 名前のそろわないクラスのフォルダでは, 組にした画像を足さな
    い. クラスのフォルダの名前は, 種類ごとの番号で使える
    """
    source = write_pictures(tmp_path / "data", ("river", "tower"))
    for index, path in enumerate(sorted((source / "tower").iterdir())):
        path.rename(path.with_name(f"other_{index * 7 + 100}.png"))
    for place, names in ((source, ["image", "label"]),
                         (source / "river", ["image"])):
        problem = attach_data(started(), str(place))
        assert list(problem["data"]["shapes"]) == names
        assert "folders" not in problem["data"]["reading"]
        assert "1 つずつ別の" not in messages(problem)


def test_zeros_of_measured_pictures_are_told(tmp_path: Path) -> None:
    """
    深度のように元の数で使う画像は, 数の大きさと, 0 の画素があることと, 0 を除く
    式を伝える. 書いた式がもう 0 を除いていれば, 0 のことは伝えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    image_module = pytest.importorskip("PIL.Image")
    write_pictures(tmp_path / "room", ("image", "color"))
    shutil.rmtree(tmp_path / "room" / "color")
    (tmp_path / "room" / "depth").mkdir()
    for index in range(ITEMS):
        far = np.full((12, 16), 900 + 10 * index, dtype=np.uint16)
        far[:3] = 0
        image_module.fromarray(far).save(
            tmp_path / "room" / "depth" / f"{index:02}.png"
        )
    plain = ("D: モデル image -> depth と同じ", "差: mae(D(image), depth)")
    problem = attach_data(started(plain), str(tmp_path / "room"),
                          copy_to=str(tmp_path / "copies"))
    told = messages(problem)
    assert "元の数で使います。" in told and "約 25 % は 0 です。" in told
    way = re.search("「(差: sum.+?)」と書けます。", told)
    assert way is not None

    # 伝えた式は, そのまま使える
    problem = written(problem, (plain[0], way.group(1)))
    assert not [item for item in check(problem) if item["level"] == "error"
                and ".compose." in item["id"]]
    told = messages(problem)
    assert "元の数で使います。" in told and "は 0 です。" not in told


def test_marks_of_unmeasured_pixels_are_told(tmp_path: Path) -> None:
    """
    深度と分からない 16 ビットの画像に, 測れなかった所の印に多い 65,535 の画素が
    あれば, 印なら 0 に直す設定を伝える

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    image_module = pytest.importorskip("PIL.Image")
    write_pictures(tmp_path / "room", ("image", "height"))
    for index, path in enumerate(sorted((tmp_path / "room").glob(
        "height/*.png"
    ))):
        far = np.full((12, 16), 900 + 10 * index, dtype=np.uint16)
        far[:3] = 65535
        image_module.fromarray(far).save(path)
    problem = attach_data(started((
        "D: モデル image -> height と同じ", "差: mae(D(image), height)"
    )), str(tmp_path / "room"), copy_to=str(tmp_path / "copies"))
    told = messages(problem)
    assert "約 25 % は 65,535 です。" in told
    assert "測れなかった所の印かもしれません" in told


def test_missing_partners_are_left_out(tmp_path: Path) -> None:
    """
    相手の無い件があっても, 除いて書き出し, 除くことを伝える
    """
    source = write_pictures(tmp_path / "data", ("blur", "sharp"), lost=2)
    problem = written(attach_data(started(), str(source)), RESTORE)
    assert problem["data"]["shapes"]["sharp"]["lacking"] is True
    assert "sharp" in messages(problem)
    start = recipe_from(problem)
    assert start["recipe"]["steps"] == [
        {"op": "filter_rows", "column": "sharp", "compare": "notna"}
    ]
    arrays = exported(problem, tmp_path / "dataset")
    np.testing.assert_allclose(arrays["sharp"] - arrays["x"], 40 / 255,
                               atol=1e-6)


@pytest.mark.parametrize("given", ["image", "sharp"])
def test_both_sides_fit_public_model(tmp_path: Path, given: str) -> None:
    """
    公開のモデルにどちらの画像を渡しても, 両方が同じ大きさのままモデルに合う大き
    さになる
    """
    source = write_pictures(tmp_path / "data", ("blur", "sharp"))
    problem = written(attach_data(started(), str(source)), (
        "E: 学習済みのモデル facebook/dinov2-small\nP: モデル 384 -> sharp と同じ"
        "\nG: モデル image -> 8",
        f"差: mse(P(E({given})), sharp) + mean(G(image)^2)"
    ))
    start = recipe_from(problem)
    assert start["recipe"]["item_steps"] == [
        {"op": "resize", "width": 224, "height": 224}
    ]
    assert "の配列にしておいてください" not in "".join(start["notes"])
    arrays = exported(problem, tmp_path / "dataset")
    assert arrays["x"].shape[1:] == arrays["sharp"].shape[1:] == (3, 224, 224)


@pytest.mark.parametrize("folders, names, terms, expected", [
    (("blur", "sharp"), RESTORE[0], RESTORE[1],
     "入力データに、組にした画像 sharp を足してください。"),
    (("blur",), "G: モデル image -> 3 x 4", "差: mse(G(image), poses)",
     "入力データに、組にした配列 poses を足してください。"),
    (("blur", "sharp"), "G: モデル image -> 3 x 4",
     "差: mse(G(image), poses) + mse(image, sharp)",
     "入力データに、組にした配列 poses と、組にした画像 sharp を足してください。"),
])
def test_next_step_says_what_to_add(
    tmp_path: Path, folders: tuple, names: str, terms: str, expected: str
) -> None:
    """
    次にすることの文は, 足す入力データが画像か配列かを言い分ける
    """
    write_pictures(tmp_path / "data", ("blur", "sharp"))
    source = write_arrays(tmp_path / "data", "poses", (3, 4))
    if "sharp" not in folders:
        shutil.rmtree(source / "sharp")
    problem = written(attach_data(started(), str(source)), (names, terms))
    assert expected in next_steps(problem)[0]["text"]


def test_next_step_names_sounds(tmp_path: Path) -> None:
    """
    次にすることの文は, 相手が音声なら, 音声を足すことを伝える
    """
    source = write_sounds(tmp_path / "data")
    problem = written(attach_data(started(), str(source)), UNMIX)
    assert "入力データに、組にした音声 high、low を足してください。" in (
        next_steps(problem)[0]["text"]
    )


@pytest.mark.parametrize("partner, asked", [("sharp", False), ("map", True)])
def test_next_step_asks_shape_of_arrays_only(
    tmp_path: Path, partner: str, asked: bool
) -> None:
    """
    公開のモデルに渡す相手が画像なら, 件の側と同じ手順で大きさがそろうので, 前
    もってそろえておくことを求めない. 配列なら求める
    """
    source = write_pictures(tmp_path / "data", ("blur", "sharp"))
    if partner == "map":
        shutil.rmtree(source / "sharp")
        write_arrays(source, "map", (3, 224, 224))
    problem = written(attach_data(started(), str(source)), (
        "E: 学習済みのモデル facebook/dinov2-small\nG: モデル image -> 384",
        f"差: mse(G(image), E({partner}))"
    ))
    text = next_steps(problem)[0]["text"]
    assert (f"{partner} は、3 x 224 x 224 の形で、値が 0 から 1 の配列にして"
            "おいてください。" in text) is asked


@pytest.mark.parametrize("kind", ["image", "audio"])
def test_train_on_pairs(tmp_path: Path, kind: str) -> None:
    """
    フォルダのまま入れた画像の組と音声の組で, 書き出したプロジェクトの学習が,
    書き換えずに終わりまで通り, 小さくする値が半分より小さくなる
    """
    for module in TRAINING:
        pytest.importorskip(module)
    if kind == "image":
        source = write_pictures(tmp_path / "data", ("blur", "sharp"))
        texts = (RESTORE[0], "差: mse(image + G(image), sharp)")
    else:
        source, texts = write_sounds(tmp_path / "data"), UNMIX
    problem = written(attach_data(
        started(), str(source), copy_to=str(tmp_path / "copies")
    ), texts)
    project = tmp_path / "project"
    # 困りごとなど, 学習のコードに関わらない問いには答えていない
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=150", "optimizer.params.lr=0.003"],
        cwd=project, capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [history] = (project / "outputs/compose").glob("*/*/history.csv")
    rows = history.read_text("utf-8").splitlines()
    losses = [float(row.split(",")[1]) for row in rows[1:]]
    assert losses[-1] < losses[0] * 0.5


def test_names_match_eda() -> None:
    """
    フォルダの分け方の設定の名前と値は, ML-EDA のものと同じ
    """
    pairs = pytest.importorskip("ml_eda.filepairs")
    eda = pytest.importorskip("ml_eda")
    # まとめた配列 (stacked) の値と名前は test_array_sets.py で, 種類の違うファイルも
    # 足す読み方 (EVERY_WAY) は test_every_kind.py で確かめる
    assert {value: name for value, name
            in OPTION_VALUES[FOLDERS_OPTION].items()
            if value not in ("stacked", EVERY_WAY)} == pairs.FOLDER_WAYS
    assert PAIR_WAY in pairs.FOLDER_WAYS
    assert FOLDERS_OPTION in eda.OPTION_NAMES
    options = {item["name"]: item["options"]
               for item in eda.describe_loaders()}
    assert {name for name, known in options.items()
            if FOLDERS_OPTION in known} == {*FOLDER_KINDS, FOLDER_LOADER}
