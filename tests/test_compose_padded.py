"""
長さの違う配列の後ろを埋めてそろえたデータで, 正解の埋めた所を誤差に数えない式が下書
きに入り, そのまま学習と推論まで進めることを確認するテスト
"""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ml_quest import (
    answer, attach_data, check, inspect_data, make_project, questions,
    reread_data, stale_reading
)
from ml_quest.compose_guide import known_names
from ml_quest.compose_names import trait_text
from ml_quest.compose_padded import (
    CHANGED_TEXT, COUNTED_TEXT, LENGTH_PLACE, ROLE_TEXT
)
from ml_quest.content_shapes import array_trait
from ml_quest.problem import get_value
from ml_quest.questions import (
    BY_ID, JOINED_COLUMNS, SETS, SOUGHT, SOUGHT_COLUMN
)
from test_array_sets import NAMES, PART, answered, formed, notes, started
from test_compose_training import TRAINING, export_dataset

TERMS, MEASURES = f"{PART}.compose.terms", f"{PART}.compose.measures"

# 件ごとの時刻の数 (一番長い 14 にそろう) と, 時刻でない軸の長さ
TIMES, ROWS = (9, 14, 11, 13, 10, 12, 14, 9, 12, 11, 13, 10), 3

# 埋めていない所だけを測る式
KEPT_TERM = "差: mean(埋めていない所 * (予測 - target)^2)"
KEPT_MEASURE = (
    "相対誤差 (小さいほど良い): norm(埋めていない所 * (予測 - target)) / "
    "norm(埋めていない所 * target)"
)


@pytest.fixture(autouse=True)
def fitting() -> None:
    """
    長さの違う配列をそろえない ML-EDA では, テストを飛ばす関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda.lengths")


def waves(
    root: Path, times: tuple = TIMES, answer_form: str = "same",
    target: bool = True
) -> Path:
    """
    長さの違う配列と, その正解を, 種類ごとのフォルダに書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    times: tuple = TIMES
        件ごとの時刻の数
    answer_form: str = "same"
        正解の形. same (入力と同じ), last (時刻が先の配列), wave (時刻の 4 倍の長
        さの 1 列), complex (複素数), even (どの件も同じ長さ)
    target: bool = True
        正解も書くか

    Returns
    ----------
    root: Path
        書いたディレクトリ
    """
    numbers = np.random.default_rng(0)
    for index, time in enumerate(times):
        mel = numbers.normal(size=(ROWS, time)).astype("float32") + 3
        tone = {
            "same": mel[::-1], "last": mel.T, "wave": np.repeat(mel[0], 4),
            "complex": (mel + 1j * mel[::-1]).astype("complex64"),
            "even": mel[:, :5]
        }[answer_form]
        mel = mel.T if answer_form == "last" else mel
        for name, values in (("mel", mel), ("tone", tone))[:1 + target]:
            (root / name).mkdir(parents=True, exist_ok=True)
            np.save(root / name / f"w{index:03}.npy", values)

    return root


def drafted(place: Path) -> dict:
    """
    求めたい配列に答えて, 式の下書きが入った問題の設定を作る関数

    Parameters
    ----------
    place: Path
        データの場所

    Returns
    ----------
    problem: dict
        問題の設定
    """
    problem = answered(attach_data(formed(), str(place)), SOUGHT, "tone")
    problem = answer(problem, f"{PART}.role", "compose")
    problem = reread_data(problem) if stale_reading(problem) else problem
    assert [item for item in check(problem) if item["level"] == "error"
            and ".compose." in item["id"]] == []

    return problem


def written(problem: dict, key: str) -> list[str]:
    """
    欄に入っている行を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    key: str
        問いの識別子

    Returns
    ----------
    lines: list[str]
        行
    """
    [text] = [item["value"] for item in questions(problem)
              if item["id"] == key]

    return text.splitlines()


@pytest.mark.parametrize(("form", "size", "length"), [
    ("same", 14, "length"), ("last", 14, "length"),
    ("wave", 56, "target_length")
])
def test_filled_part_is_left_out(
    tmp_path: Path, form: str, size: int, length: str
) -> None:
    """
    正解の短い件の後ろが埋めてあれば, 元の長さまでだけを測る式が下書きに入る. 時刻
    の軸がファイルのどこにあっても, 正解だけ長さが違っても, 合う軸と列を使う
    """
    problem = drafted(waves(tmp_path / "data", answer_form=form))
    note, line = written(problem, NAMES)[-2:]
    assert line == (
        f"埋めていない所 = reshape(arange({size}), 1, 1, {size}) < "
        f"reshape({length}, -1, 1, 1)"
    )
    assert note == (
        f"# tone は、短い件の後ろを埋めて {size} の長さにそろえてあります。埋めた所"
        f"を誤差に数えないように、元の長さ {length} までを 1、その後ろを 0 にします"
    )
    assert written(problem, TERMS) == [KEPT_TERM]
    assert written(problem, MEASURES) == [KEPT_MEASURE]

    # モデルに渡すのは, 入力の配列だけ
    assert "F: モデル array -> target と同じ" in written(problem, NAMES)


def test_complex_answer_uses_the_size_of_the_gap(tmp_path: Path) -> None:
    """
    複素数の正解では, 差の大きさの 2 乗を平均する
    """
    problem = drafted(waves(tmp_path / "data", answer_form="complex"))
    assert written(problem, TERMS) == [
        "差: mean(埋めていない所 * abs(予測 - target)^2)"
    ]


@pytest.mark.parametrize(("times", "form"), [
    ((12,) * 12, "same"), (TIMES, "even")
])
def test_even_answers_keep_the_plain_draft(
    tmp_path: Path, times: tuple, form: str
) -> None:
    """
    どの件も同じ長さのデータと, 正解の長さがそろっているデータでは, 印の無い式のま
    ま
    """
    problem = drafted(waves(tmp_path / "data", times, form))
    assert written(problem, TERMS) == ["差: mse(予測, target)"]
    assert written(problem, MEASURES) == [
        "相対誤差 (小さいほど良い): norm(予測 - target) / norm(target)"
    ]
    assert "埋めて" not in "\n".join(written(problem, NAMES))
    assert ("length" in problem["data"]["shapes"]) == (form == "even")


def test_items_cut_to_the_shortest_have_no_filled_part() -> None:
    """
    一番短い件の長さに切ってそろえた配列には, 埋めた所が無い
    """
    fitted = {"axis": 1, "length": 9, "shortest": 9, "column": "length"}
    side = {"shape": [ROWS, 9], "channel_axis": 0, "fitted": fitted}
    assert array_trait(side) == {"shape": [ROWS, 9]}
    side["fitted"] = {**fitted, "shortest": 8}
    padded = {"axis": 1, "column": "length"}
    assert array_trait(side)["padded"] == padded
    # チャンネルの軸を足した配列と, 最後の軸を先頭に移した配列
    side |= {"shape": [1, ROWS, 9], "channel_axis": None}
    assert array_trait(side)["padded"] == {**padded, "axis": 2}
    side |= {"shape": [ROWS, 9], "channel_axis": -1,
             "fitted": {**fitted, "axis": 0, "shortest": 8}}
    assert array_trait(side)["padded"] == padded


def test_length_is_told_but_not_given(tmp_path: Path) -> None:
    """
    元の長さは式で使える名前として伝えるが, 求めたい列と一緒に使う列の選択肢にも,
    下書きのモデルに渡す値にも入れない
    """
    place = waves(tmp_path / "data", target=False) / "mel"
    rows = [f"w{index:03}.npy,{index % 5},{index * 7 % 11 / 4}"
            for index in range(len(TIMES))]
    (place / "metadata.csv").write_text(
        "\n".join(["file_name,score,power", *rows]), encoding="utf-8"
    )
    problem = started()
    for key, value in (("materials", ["field", "table"]),
                       ("shapes", ["value"])):
        problem = answer(problem, f"{PART}.{key}", value)
    problem = attach_data(problem, str(place))
    known = {item["name"]: item["text"] for item in known_names(problem)}
    told = "入力の配列の、そろえる前の件ごとの長さ"
    assert known["length"] == told
    assert trait_text(problem["data"]["shapes"]["length"]) == f" ({told})"
    [choices] = [item["choices"] for item in questions(problem)
                 if item["id"] == SOUGHT_COLUMN]
    assert [item["value"] for item in choices] == ["score", "power", "array"]
    problem = answer(problem, SOUGHT_COLUMN, "score")
    offered = {item["id"]: item["values"]
               for item in inspect_data(problem)["suggestions"]}
    assert offered[JOINED_COLUMNS] == ["power"]
    assert "F: モデル array, power -> score と同じ" in written(problem, NAMES)
    assert "length" not in "\n".join(written(problem, NAMES))


def findings(problem: dict) -> str:
    """
    長さをそろえたことの気付きの文を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: str
        文
    """
    [text] = [text for text in notes(problem, "data.source")
              if "にそろえました" in text]

    return text


def test_finding_tells_how_to_leave_it_out(tmp_path: Path) -> None:
    """
    長さをそろえたことを伝え, 埋めた所を数える式を書いていれば, 数えない書き方も伝
    える. ML-EDA の文は, 替える所が今も同じ
    """
    place = waves(tmp_path / "data")
    problem = drafted(place)
    text = findings(problem)
    assert COUNTED_TEXT not in text and "件ごとに" in text
    assert f"データの分析の段階の、{LENGTH_PLACE}" in text
    assert text.endswith(CHANGED_TEXT)

    *plain, _, line = written(problem, NAMES)
    problem = answer(problem, NAMES, "\n".join([*plain, "# length は使わない"]))
    problem = answer(problem, TERMS, "差: mse(予測, target)")
    text = findings(problem)
    assert COUNTED_TEXT in text and f"「{line}」の行を足し" in text
    assert f"「{KEPT_TERM.removeprefix('差: ')}」と書いてください" in text

    # 「予測する」の役割では, 式を書かないので, 数えない役割を伝える
    problem = answered(attach_data(formed(), str(place)), SOUGHT, "tone")
    assert get_value(problem, f"{PART}.role") == "predict"
    text = findings(problem)
    assert ROLE_TEXT in text and CHANGED_TEXT not in text
    assert f"データの分析の段階の、{LENGTH_PLACE}" in text


def test_other_lengths_are_told(tmp_path: Path) -> None:
    """
    組になる配列と長さの違う件と, 配列ごとに違う長さで切ったことを, どちらの役割で
    も伝える. 長さを変える所は, データの分析の段階だと分かる
    """
    place = waves(tmp_path / "apart")
    file = place / "tone" / "w003.npy"
    np.save(file, np.load(file)[:, :-1])
    cut = waves(tmp_path / "cut", answer_form="wave")
    lengths = {"item_length": "mel=10, tone=14"}
    for role in ("predict", "compose"):
        for source, options, told in (
            (place, {"item_length": 14}, "組になる配列と元の長さが違います"),
            (cut, lengths, "それぞれの長さで切りました")
        ):
            problem = attach_data(formed(), str(source), options=options)
            problem = answered(problem, SOUGHT, "tone")
            problem = answer(problem, f"{PART}.role", role)
            problem = reread_data(problem) if stale_reading(problem) else (
                problem
            )
            [text] = [text for text in notes(problem, "data.source")
                      if told in text]
            assert LENGTH_PLACE not in text.replace(
                f"データの分析の段階の、{LENGTH_PLACE}", ""
            )
            assert (LENGTH_PLACE in text) == (source == cut)


def test_whole_files_can_be_chosen(tmp_path: Path) -> None:
    """
    まとめた配列にも, 長さの違う 1 件ずつのファイルにも見えるフォルダでは, どちらで
    読んだかを伝え, 選んだとおりに読み直せる
    """
    place, names = tmp_path / "data", ("bird", "engine", "rain", "song")
    place.mkdir()
    for index, name in enumerate(names):
        np.save(place / f"{name}.npy", np.ones((20, 30 + 7 * index)))
    problem = answer(formed(), f"{PART}.role", "compose")
    problem = attach_data(problem, str(place))
    [text] = notes(problem, SETS)
    assert "20 件として読みました" in text and "(全部で 4 件)" in text
    [choices] = [item["choices"] for item in questions(problem)
                 if item["id"] == SETS]
    (_, kinds), (name, single) = [item["label"].split(" (")
                                  for item in choices]
    assert [kinds, single] == ["20 件として読みます)", "4 件として読みます)"]
    assert f"「{BY_ID[SETS]['title']}」で「{name}」を選んでください" in text

    # 1 つのファイルを 1 件とすると, 長さをそろえて読む. 選び直せば元に戻る
    problem = answered(problem, SETS, "single")
    assert problem["data"]["shapes"]["array"]["shape"] == [1, 20, 51]
    assert notes(problem, SETS) == []
    problem = answered(problem, SETS, "kinds")
    assert {*problem["data"]["shapes"]} == {"array", *names[1:]}
    assert notes(problem, SETS) == []

    # 「予測する」では問いが出ないので, 選べる役割も伝える
    problem = attach_data(answer(formed(), f"{PART}.role", "predict"),
                          str(place))
    assert SETS not in {item["id"] for item in questions(problem)
                        if item["applies"]}
    [text] = [text for text in notes(problem, "data.source")
              if "全部で 4 件" in text]
    assert "役割を「式で組み立てる」にしてから" in text


def test_folders_of_uneven_items_are_not_refused(tmp_path: Path) -> None:
    """
    長さの違う配列の 2 つのフォルダを, 役割を選んだ後に入れても止まらず, 1 つのファ
    イルを 1 件とする読み方も, 2 つを 1 件に集める読み方も選べる. クラスを当てる課題
    では, フォルダの名前をクラスとして読む
    """
    place = waves(tmp_path / "data")
    problem = attach_data(answer(formed(), f"{PART}.role", "compose"),
                          str(place))
    assert SETS in {item["id"] for item in questions(problem)
                    if item["applies"]}
    for way, name in (("single", "label"), ("kinds", "target")):
        problem = reread_data(answer(problem, SETS, way))
        assert get_value(problem, "data.reading.sets.way") == way
        shapes = get_value(problem, "data.shapes")
        assert {*shapes} == {"array", name, "length"}
        assert shapes["array"]["shape"] == [ROWS, max(TIMES)]

    problem = answer(answer(formed(), f"{PART}.shapes", ["class"]),
                     f"{PART}.role", "predict")
    problem = attach_data(problem, str(place))
    assert get_value(problem, "data.options") == {"folders": "class"}
    assert get_value(problem, "data.shapes.array.shape") == [ROWS, max(TIMES)]

    # 後で役割を替えても, まとめ方を選べる
    problem = reread_data(answer(problem, f"{PART}.role", "compose"))
    problem = reread_data(answer(problem, SETS, "kinds"))
    assert "target" in get_value(problem, "data.shapes")


def test_old_draft_is_replaced_when_read_again(tmp_path: Path) -> None:
    """
    元の長さを残していなかったときの下書きは, 手を入れていなければ, データを読み直
    すと埋めた所を除く式に替わる. 手を入れた式は替えない
    """
    problem = drafted(waves(tmp_path / "data"))
    shapes = problem["data"]["shapes"]
    del shapes["length"], shapes["array"]["padded"], shapes["target"]["padded"]
    problem = answer(problem, NAMES, "\n".join(written(problem, NAMES)[:-2]))
    problem = answer(problem, TERMS, "差: mse(予測, target)")
    problem = answer(problem, MEASURES, "相対誤差 (小さいほど良い): "
                                        "norm(予測 - target) / norm(target)")
    assert written(reread_data(problem), TERMS) == [KEPT_TERM]
    changed = answer(problem, TERMS, "差: mae(予測, target)")
    assert written(reread_data(changed), TERMS) == ["差: mae(予測, target)"]


@pytest.mark.parametrize("form", ["same", "complex"])
def test_train_and_infer_with_uneven_items(tmp_path: Path, form: str) -> None:
    """
    下書きのまま学習が終わり, 新しい件に, 正解の元の長さの所だけで比べた誤差が付く
    """
    for module in TRAINING:
        pytest.importorskip(module)
    inference = pytest.importorskip("ml_inference")
    times = tuple(numbers(24, 6, 15))
    problem = drafted(waves(tmp_path / "data", times, form))
    project = tmp_path / "project"
    # 困りごとなど, 学習のコードに関わらない問いには答えていない
    make_project(problem, project, accept_errors=True)
    export_dataset(problem, project)
    ended = subprocess.run(
        [sys.executable, "train.py", "trainer.epochs=3"], cwd=project,
        capture_output=True, text=True, timeout=600
    )
    assert ended.returncode == 0, ended.stderr[-3000:]
    [bundle] = project.rglob("inference/1")
    fresh = waves(tmp_path / "fresh", (7, max(times), 20), form)
    result = inference.infer(bundle, str(fresh))
    assert [value.shape[-1] for value in result["frame"]["output"]] == [
        7, max(times), max(times)
    ]
    gaps = [np.abs(value - np.load(path)[:, :value.shape[1]])
            for value, path in zip(result["frame"]["output"],
                                   sorted((fresh / "tone").iterdir()))]
    assert result["truth_metric"]["value"] == pytest.approx(np.sqrt(np.mean(
        [(gap ** 2).mean() for gap in gaps]
    )), rel=1e-3)


def numbers(count: int, low: int, high: int) -> list[int]:
    """
    同じ種からいつも同じ整数を引く関数

    Parameters
    ----------
    count: int
        個数
    low: int
        下限
    high: int
        上限 (含まない)

    Returns
    ----------
    values: list[int]
        整数
    """
    drawn = np.random.default_rng(1).integers(low, high, count)
    values = [int(value) for value in drawn]

    return values
