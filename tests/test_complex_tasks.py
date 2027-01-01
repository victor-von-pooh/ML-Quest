"""
電波や光のように, 大きさと位相の両方に意味がある複素数の配列の課題を, 問い
の答えから書き出して学習するテスト

位相が無いと解けない合成の波をデータセットに書き出し, ML-ModelControl の
同梱の例 (wave_to_wave_1d, wave_to_wave_2d) か, 実数の例に複素数の部品を足した
モデルを学習する. 入力と正解の両方, 入力だけ, 正解だけが複素数の組で, 判定の
表と推論パッケージまでを見る
"""

import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml

from ml_quest import (
    answer, apply_recipe, array_model_example, attach_data, check,
    check_model_contract, handoff, inspect_data, make_project, new_problem,
    project_error, questions, recipe_from, record_project, reread_data,
    stale_reading
)
from ml_quest.data import (
    MIN_ARRAY_SIZE, array_example_gap, complex_model_hint
)
from ml_quest.evaluation_names import evaluation_column_name
from ml_quest.handoff import COMPLEX_MODEL_EXAMPLES
from ml_quest.questions import PART

# 学習の呼び方と組み立ての読み方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_array_assembly import (  # noqa: E402
    FLAT_RIVAL, INPUT_RIVAL, LINEAR_RIVAL, MEAN_RIVAL, array_problem,
    array_state, described
)
from test_array_values import value_problem, write_values  # noqa: E402
from test_assembly import load_script  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402
from test_reread import answered, settings  # noqa: E402

# 学習に要るライブラリ
TRAINING = ("torch", "ml_eda", "ml_found", "ml_inference", "ml_modelcontrol")

# 入力だけが複素数の課題で, 入力を返す相手の名前
MAGNITUDE_RIVAL = "入力の大きさを返すモデル"
LINEAR_MAGNITUDE_RIVAL = "入力の大きさを線形に補間するモデル"

# 合成の波の件数
ITEMS = 120

# データセットの説明に書かれる, 複素数の入力の型
WAVE_DTYPE = "complex64"

# 学習まで通す組. 名前ごとに, 入力と正解が複素数か, 入力データ, 出すものの形, 正解
# の列 (配列なら None), 最良を選ぶ指標, 勧める例 (無ければ None)
TRAINED_CASES = {
    "channel": ((True, True), "wave", "series", None, "rmse",
                "wave_to_wave_1d"),
    "hologram": ((False, True), "signal", "map", None, "mae",
                 "wave_to_wave_2d"),
    "height": ((True, False), "signal", "map", None, "rmse", None),
    "direction": ((True, False), "signal", "value", "angle", "mae", None),
    "turn": ((True, False), "wave", "class", "turn", "accuracy", None),
}


def smooth_waves(generator: Any, shape: tuple) -> Any:
    """
    低い周波数だけを持つ複素数の波を作る関数

    Parameters
    ----------
    generator: Any
        乱数
    shape: tuple
        1 件の空間の大きさ

    Returns
    ----------
    waves: Any
        (件数, 空間...) の複素数の波 (大きさの二乗の平均はおよそ 1)
    """
    np = pytest.importorskip("numpy")
    size = (ITEMS, *shape)
    low = generator.standard_normal(size) + 1j * generator.standard_normal(
        size
    )
    kept = np.ones(shape, dtype=bool)
    for axis, count in enumerate(shape):
        place = [1] * len(shape)
        place[axis] = count
        kept &= np.abs(np.fft.fftfreq(count) * count).reshape(place) <= 2
    waves = np.fft.ifftn(low * kept, axes=tuple(range(1, len(size))))
    waves = waves / np.sqrt((np.abs(waves) ** 2).mean())

    return waves


def write_waves(path: Path, case: str) -> Path:
    """
    位相が無いと正解を求められない波と正解を, 1 つの .npz に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    case: str
        TRAINED_CASES の名前

    Returns
    ----------
    path: Path
        書いたファイル (x が入力, y が正解の配列, angle と turn が正解の列,
        spacing が入力データに足す列)
    """
    np = pytest.importorskip("numpy")
    generator = np.random.default_rng(0)
    if case == "channel":
        # 位相が回り, 遅れて届いた波が重なった電波から, 送った波を求める
        sent = 3 * smooth_waves(generator, (32,))
        late = 0.4j * np.roll(sent, 2, axis=1)
        arrays = {"x": np.exp(2j) * (sent + late), "y": sent}
    elif case == "hologram":
        # 参照の光を重ねて撮った明るさから, 物体の光の波を求める
        light = 0.3 * smooth_waves(generator, (16, 16))
        arrays = {"x": np.stack([np.abs(1 + light) ** 2,
                                 np.abs(1j + light) ** 2], axis=1),
                  "y": light}
    elif case == "height":
        # 反射した波の位相の遅れから, 表面の高さを求める
        height = smooth_waves(generator, (32,)).real
        bright = generator.uniform(0.5, 1.5, (ITEMS, 1))
        arrays = {"x": bright * np.exp(1j * height), "y": 10 * height}
    elif case == "direction":
        # 2 つのアンテナに届く波の位相の差から, 電波の来る角度を求める. 間隔
        # (波長の何倍か) は, 表の列を足す課題で使う
        angle = generator.uniform(-60, 60, ITEMS)
        spacing = generator.uniform(0.4, 0.5, ITEMS)
        shift = 2 * np.pi * spacing * np.sin(np.deg2rad(angle))
        wave = smooth_waves(generator, (16,))
        arrays = {"x": np.stack([wave, wave * np.exp(1j * shift)[:, None]],
                                axis=1), "angle": angle, "spacing": spacing}
    else:
        # 位相の進む向きから, 回る向きを当てる
        turn = np.arange(ITEMS) % 2
        start = generator.uniform(0, 2 * np.pi, (ITEMS, 1))
        steps = np.arange(32)[None] * np.where(turn, 0.5, -0.5)[:, None]
        arrays = {"x": np.exp(1j * (start + steps)),
                  "turn": np.array(["left", "right"])[turn]}
    saved = {name: values.astype(
        "complex64" if np.iscomplexobj(values)
        else values.dtype if values.dtype.kind == "U" else "float32"
    ) for name, values in arrays.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **saved)

    return path


def complex_problem(root: Path, case: str = "channel") -> dict:
    """
    新しい課題の問いに画面と同じ順に答え, 学習のコードを書き出せる問題の
    設定を作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    case: str = "channel"
        TRAINED_CASES の名前

    Returns
    ----------
    problem: dict
        波のデータを入れた問題の設定
    """
    pytest.importorskip("ml_eda")
    _, material, shape, column, metric, _ = TRAINED_CASES[case]
    problem = answer(new_problem("試し"), "issue.kind", "build")
    problem = answer(problem, "ml.use", True)
    for axis, value in (("keeps", "answers"), ("materials", material),
                        ("shapes", shape), ("clues", "labels")):
        problem = answer(problem, f"{PART}.{axis}", [value])
    if column is None:
        for key in ("target.kind", "output"):
            problem = answer(problem, f"{PART}.{key}", "array")
    problem = attach_data(problem, str(write_waves(root / "waves.npz", case)),
                          copy_to=str(root / "copies"))
    given = (("unit", "row"), ("method", "scratch"),
             ("target.source", None if column else "files"),
             ("task", None if column is None else "classification"
              if shape == "class" else "regression"),
             ("target.column", column), ("evaluation.metric", metric))
    for key, value in given:
        if value:
            problem = answer(problem, f"{PART}.{key}", value)

    # 残りの必須の問いは, 自分の言葉で書くものだけ
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"]:
            assert item["kind"] == "text", item["id"]
            problem = answer(problem, item["id"], "試しの答え")

    return problem


def fitted_model(found: dict, sides: tuple, guide: str) -> dict:
    """
    モデルの作成の段階で, 気付きの案内に書いた所だけを例から替えた定義を作る
    関数

    Parameters
    ----------
    found: dict
        形と出す数 (array_model_example の返り値. input_shape, target_shape
        と, あれば outputs)
    sides: tuple
        入力と正解が複素数か
    guide: str
        気付きの文 (例のまま使える組なら読まない)

    Returns
    ----------
    spec: dict
        モデルの定義
    """
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    given, target = found["input_shape"], found["target_shape"]
    space = len(given) - 1
    name = f"wave_to_wave_{space}d"
    if sides[0] != sides[1]:
        named = re.search(r"例の (\w+) を", guide)
        assert named is not None, guide
        name = named[1]
    spec = modelcontrol.adapt_example(name, modelcontrol.array_values(
        name, given, target, outputs=found.get("outputs")
    ))
    if sides[0] == sides[1]:
        return spec

    # 入力の型を替え, 入力のすぐ後に, 案内にある部品を足す
    (key, entry), = spec["inputs"].items()
    dtype = re.search(r"dtype を (\w+) に替え", guide)
    unit = re.search(r"\((complex\.\w+)\) を足", guide)
    assert dtype is not None and unit is not None, guide
    entry["dtype"] = dtype[1]
    after = [label for label, node in spec["nodes"].items()
             if node["inputs"] == key]
    for label in after:
        spec["nodes"][label]["inputs"] = "changed"
    spec["nodes"] = {"changed": {"unit": unit[1], "inputs": key},
                     **spec["nodes"]}

    # 2 倍にするのは, 案内に名前のある層だけ. 名前が無ければ, 入力の次の層
    if "in_channels を全て 2 倍に" in guide:
        layers = re.search(r"の例では (.+) の (\d+) つです", guide)
        labels = after if layers is None else layers[1].split(" と ")
        assert layers is None or len(labels) == int(layers[2])
        for label in labels:
            spec["nodes"][label]["params"]["in_channels"] *= 2

    return spec


def wave_project(root: Path, case: str) -> tuple[dict, Path, Path]:
    """
    問いの答えから学習のコードを書き出し, データの分析までを通す関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前

    Returns
    ----------
    found: tuple[dict, Path, Path]
        問題の設定, プロジェクト, 書き出したデータセットの場所
    """
    eda = pytest.importorskip("ml_eda")
    problem, project = complex_problem(root, case), root / "project"
    make_project(problem, project)
    load = recipe_from(problem)["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, recipe_from(problem)["recipe"], place)

    return problem, project, place


def train_waves(root: Path, case: str, *extra: str) -> tuple[Path, dict]:
    """
    問いの答えから学習のコードを書き出し, データの分析, モデルの作成, 学習
    までを通す関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前
    *extra: str
        学習の設定の差分

    Returns
    ----------
    found: tuple[Path, dict]
        実験の出力先と, 判定の表
    """
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    sides, _, _, _, _, example = TRAINED_CASES[case]

    # 書き出しと, データの分析の段階 (下書きのレシピのまま)
    problem, project, place = wave_project(root, case)
    assert [item for item in check(problem) if item["level"] == "error"] == []
    assert project_error(problem) is None
    assert handoff(problem)["model"]["example"] == example

    # モデルの作成・選定の段階
    info = yaml.safe_load((place / "dataset.yaml").read_text("utf-8"))
    found = array_model_example(eda.model_inputs(place), info["kind"])
    assert found is not None and found["example"] == example
    guide = "".join(item["message"]
                    for item in inspect_data(problem)["findings"])
    spec = fitted_model(found, sides, guide)
    modelcontrol.dump_spec(spec, project / "models/model.yaml")
    assert check_model_contract(problem, spec) == []

    # 学習・評価の段階
    done = run_train(project, *extra)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    assert "ComplexWarning" not in done.stderr
    assert "discards the imaginary part" not in done.stderr
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    table = json.loads((run / "evaluations/trivial_test.json")
                       .read_text(encoding="utf-8"))

    return run, table


@pytest.mark.parametrize("case", TRAINED_CASES)
def test_complex_trains(tmp_path: Path, case: str) -> None:
    """
    位相が要る合成の波の課題を, 問いの答えから書き出して学習し, 判定の表と
    推論パッケージまで通し, 推論の値が学習のスクリプトの値と同じことを
    確かめる関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    inference = pytest.importorskip("ml_inference")
    np = pytest.importorskip("numpy")
    (given, target), _, _, column, metric, _ = TRAINED_CASES[case]
    run, table = train_waves(tmp_path, case)
    project = tmp_path / "project"
    place = next((project / "outputs").rglob("dataset.yaml")).parent
    arrays = yaml.safe_load((place / "dataset.yaml").read_text("utf-8"))[
        "arrays"
    ]
    assert (arrays["input"].get("dtype") == "complex64") == given

    # 推論の段階: テスト用の件を正解と一緒に渡す
    dataset = eda.load_dataset(place)
    index = [int(name.split("[")[1].rstrip("]"))
             for name in dataset.frames["test"]["path"]]
    with np.load(tmp_path / "waves.npz") as stored:
        np.savez(tmp_path / "test.npz",
                 **{name: stored[name][index] for name in stored.files})
    result = inference.infer(run / "inference", tmp_path / "test.npz")
    if column is not None:
        assert len(result["frame"]["prediction"]) == len(index)
        assert result["summary"]["predicted"] == len(index)
        return

    # 予測の型は正解と同じ. 誤差は, 虚部まで入れて学習のスクリプトと同じ
    outputs = np.stack(result["frame"]["output"])
    assert outputs.dtype == ("complex64" if target else "float32")
    assert not target or np.abs(outputs.imag).max() > 0
    measured = [row for row in table["rows"] if row.get("metric") == metric]
    assert result["truth_metric"]["values"][metric] == pytest.approx(
        measured[0]["value"], rel=1e-4
    )

    # 学習しない相手. 入力だけが複素数なら, 入力の大きさと比べる
    rivals = {"channel": {MEAN_RIVAL, FLAT_RIVAL, INPUT_RIVAL},
              "hologram": {MEAN_RIVAL, FLAT_RIVAL},
              "height": {MEAN_RIVAL, FLAT_RIVAL, MAGNITUDE_RIVAL}}[case]
    assert {row["trivial_name"] for row in measured} == rivals


@pytest.mark.parametrize("case", ["height", "direction"])
def test_complex_data_can_come_first(tmp_path: Path, case: str) -> None:
    """
    複素数の波を入れてから問いに答えても, 読み直すと, 答えてから入れたのと同じ
    問題の設定と気付きになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前 (正解が配列の課題と, 表の列の課題)

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    _, material, shape, column, _, _ = TRAINED_CASES[case]
    answers = {"keeps": ["answers"], "materials": [material],
               "shapes": [shape], "clues": ["labels"]}
    if column is None:
        answers.update({"target.kind": "array", "output": "array"})
    start = answer(new_problem("試し"), "ml.use", True)
    source = write_waves(tmp_path / "waves.npz", case)
    later = attach_data(answered(start, answers), source)
    early = answered(attach_data(start, source), answers)
    assert stale_reading(early) != []
    again = reread_data(early)
    assert settings(again) == settings(later)
    assert stale_reading(again) == []
    told = [inspect_data(problem)["findings"] for problem in (again, later)]
    assert told[0] == told[1]
    assert any("複素数" in item["message"] for item in told[0])


@pytest.mark.parametrize("case", TRAINED_CASES)
def test_complex_sides_are_told(tmp_path: Path, case: str) -> None:
    """
    受け渡しに入力と正解が複素数かと勧める例が入り, 例のまま使えない組では,
    足す部品を気付きが伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前

    Returns
    ----------
    None
    """
    (given, target), _, _, _, _, example = TRAINED_CASES[case]
    problem = complex_problem(tmp_path, case)
    stages = handoff(problem)
    assert stages["data"]["complex"] == {"input": given, "target": target}
    assert stages["model"]["example"] == example
    texts = "".join(item["message"]
                    for item in inspect_data(problem)["findings"])
    parts = {"channel": None, "hologram": "wave_to_wave_2d",
             "height": "field_to_field_1d", "direction": "field_to_value_1d",
             "turn": "field_to_value_1d"}
    if parts[case] is None:
        assert "complex." not in texts
    else:
        unit = "complex.FromRealImag" if target else "complex.ToChannels"
        assert parts[case] in texts and unit in texts
    reasons = {"height": "入力が複素数、正解が実数なので、選べる",
               "direction": "入力が複素数なので、選べる",
               "turn": "入力が複素数なので、選べる"}
    assert case in reasons or "入力が複素数" not in texts
    assert reasons.get(case, "") in texts


@pytest.mark.parametrize("space", [1, 2])
@pytest.mark.parametrize(("sides", "target"), [
    ((True, False), 3), ((True, False), None), ((False, True), 3)
])
def test_complex_hint_is_enough(
    sides: tuple, target: Optional[int], space: int
) -> None:
    """
    気付きの案内に書いた所だけを例から替えたモデルが, 入力から正解と同じ形と
    型の値を出すことを確かめる関数 (例の層の名前がこの文と違えば落ちる.
    ライブラリが無ければ飛ばす)

    Parameters
    ----------
    sides: tuple
        入力と正解が複素数か
    target: Optional[int]
        正解のチャンネルの数 (1 件に 1 つの値なら None)
    space: int
        空間の軸の数

    Returns
    ----------
    None
    """
    torch = pytest.importorskip("torch")
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    given = [2, *[16] * space]
    answers = None if target is None else [target, *[16] * space]
    guide = complex_model_hint(given, answers, sides)
    assert guide is not None
    found = {"input_shape": given, "target_shape": answers,
             **({} if answers else {"outputs": 1})}
    model = modelcontrol.build_model(fitted_model(found, sides, guide))
    x = torch.randn(4, *given,
                    dtype=torch.complex64 if sides[0] else torch.float32)
    output = model(x)
    assert list(output.shape) == [4, *(answers or [1])]
    assert output.is_complex() == sides[1]


def test_complex_example_limits() -> None:
    """
    複素数の例は空間を縮めないので短い配列にも使え, 3 次元の空間には例が
    無いことを確かめる関数

    Returns
    ----------
    None
    """
    short = (1, MIN_ARRAY_SIZE - 1)
    assert array_example_gap(short, short, (True, True)) is None
    assert array_example_gap(short, short, (False, True)) is None
    assert array_example_gap(short, short) is not None
    cube = (1, 8, 8, 8)
    assert array_example_gap(cube, cube, (True, True)) is not None
    wide = (1, 32)
    reason = array_example_gap(wide, wide, (True, False))
    assert reason is not None and reason.startswith("入力が複素数、")


def test_complex_examples_match_the_owner() -> None:
    """
    複素数の例の名前が, 定義元の ML-ModelControl にあり, 入力の型が複素数の
    ことを確かめる関数 (ライブラリが無ければ飛ばす)

    Returns
    ----------
    None
    """
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    for space, name in COMPLEX_MODEL_EXAMPLES.items():
        shape = [2, *[6] * space]
        spec = modelcontrol.adapt_example(
            name, modelcontrol.array_values(name, shape, shape)
        )
        entry, = spec["inputs"].values()
        assert entry["dtype"] == "complex64" and entry["shape"][1] == 2


@pytest.mark.parametrize(("case", "words", "absent"), [
    ("channel", ["`wave_to_wave_1d`", "平均は引かない"],
     ["complex.ToChannels", "complex.FromRealImag", "field_to_field"]),
    ("hologram", ["`wave_to_wave_2d`", "`complex.FromRealImag`"],
     ["complex.ToChannels", "field_to_field"]),
    ("height", ["`field_to_field_1d`", "`complex.ToChannels`",
                "`in_channels` を全て 2 倍", "`enc1a` と `skip` の 2 つ"],
     ["complex.FromRealImag", "wave_to_wave"]),
    ("turn", ["`field_to_value_1d`", "`complex.ToChannels`", "complex64",
              "`in_channels` を全て 2 倍", "平均は引かない"],
     ["complex.FromRealImag", "wave_to_wave", "enc1a"]),
])
def test_complex_readme(
    tmp_path: Path, case: str, words: list, absent: list
) -> None:
    """
    書き出した README が, 入力と正解の型に合う例と部品だけを案内することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前
    words: list
        README にある言葉
    absent: list
        README に無い言葉

    Returns
    ----------
    None
    """
    make_project(complex_problem(tmp_path, case), tmp_path / "project")
    readme = (tmp_path / "project/README.md").read_text(encoding="utf-8")
    assert [word for word in words if word not in readme] == []
    assert [word for word in absent if word in readme] == []


@pytest.mark.parametrize("answers", ["array", "value"])
def test_real_project_has_no_complex(tmp_path: Path, answers: str) -> None:
    """
    実数の配列の課題の受け渡しと書き出しに, 複素数の話が入らないことを
    確かめる関数 (書き出した後に替わったデータを断る所は除く)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    answers: str
        正解が配列か, 1 件に 1 つの値か

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    problem = (array_problem(tmp_path) if answers == "array"
               else value_problem(write_values(tmp_path / "values.npz")))
    assert "complex" not in handoff(problem)["data"]
    make_project(problem, tmp_path / "project")
    for name in ("train.py", "README.md"):
        text = (tmp_path / "project" / name).read_text(encoding="utf-8")
        text = re.sub(r"\ndef check_kinds\(.+?\n\n\n", "\n", text,
                      flags=re.DOTALL)
        assert "複素" not in text and "complex" not in text, name
        assert "${" not in text, name


def complex_script(root: Path, case: str) -> tuple[Any, Any]:
    """
    課題のコードを書き出し, 学習のスクリプトをモジュールとして読む関数
    (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前

    Returns
    ----------
    found: tuple[Any, Any]
        PyTorch と, スクリプトのモジュール
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    make_project(complex_problem(root, case), root / "project")
    script = load_script(root / "project", f"complex_{case}_train")

    return torch, script


@pytest.mark.parametrize("written, given, target, changed", [
    ("real", True, True, "入力は実数ではなく複素数、正解は実数ではなく複素数"),
    ("real", False, True, "データセットの正解は実数ではなく複素数"),
    ("real", True, False, "データセットの入力は実数ではなく複素数"),
    ("channel", False, False,
     "入力は複素数ではなく実数、正解は複素数ではなく実数"),
    ("height", True, True, "データセットの正解は実数ではなく複素数"),
])
def test_changed_kind_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, written: str,
    given: bool, target: bool, changed: str
) -> None:
    """
    学習のコードを書き出した後に実数と複素数が替わったデータセットを, 学習の
    前に, 替わった所と直し方を伝えて止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    written: str
        書き出したときの課題 (real か, TRAINED_CASES の名前)
    given: bool
        替わった後の入力が複素数か
    target: bool
        替わった後の正解が複素数か
    changed: str
        文に書かれる, 替わった所

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    make_project(array_problem(tmp_path) if written == "real"
                 else complex_problem(tmp_path, written),
                 tmp_path / "project")
    script = load_script(tmp_path / "project", f"changed_{written}_train")
    monkeypatch.setattr(script, "model_inputs", lambda path: described(
        [1, 8], [1, 8], dtype=WAVE_DTYPE if given else "float32"
    ))
    y = torch.ones(6, 1, 8, dtype=torch.complex64 if target else torch.float32)
    with pytest.raises(ValueError, match=changed) as caught:
        array_state(torch, script, y)
    assert "書き出し直してください" in str(caught.value)


def test_complex_script_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    複素数の正解の標準化が位相を変えず, loss と記録する誤差が実部と虚部の
    両方の差を数え, 実数の出力を止めることを, 学習を動かさずに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    torch, script = complex_script(tmp_path, "channel")
    generator = torch.Generator().manual_seed(0)
    y = torch.stack([
        5 + 3 * torch.randn(6, 8, dtype=torch.complex64, generator=generator),
        torch.zeros(6, 8, dtype=torch.complex64)
    ], dim=1)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 8], [2, 8],
                                               dtype=WAVE_DTYPE))
    state = array_state(torch, script, y, channels=["電波", "無音"])

    # 平均は引かず, 大きさの二乗平均平方根 (RMS) で割る. 全て 0 のチャンネルは
    # 割らない
    size = float(y[:, 0].abs().pow(2).mean().sqrt())
    assert state["center"].tolist() == [0.0, 0.0]
    assert state["scale"].tolist() == pytest.approx([size, 1.0], rel=1e-5)
    target, = script.train_target(y, state)
    assert target.dtype == torch.complex64
    assert torch.allclose(target[:, 0].angle(), y[:, 0].angle(), atol=1e-5)
    assert torch.allclose(script.decode(target, state), y, atol=1e-4)

    # 3 + 4j だけずれた出力の, mse は 25, l1 は 5. 虚部だけのずれも数える
    for loss, gap, expected in (("mse", 3 + 4j, 25), ("l1", 3 + 4j, 5),
                                ("mse", 2j, 4), ("l1", 2j, 2)):
        state["loss"] = loss
        values = script.batch_values(target + gap, (target,), state)
        assert not values["loss"].is_complex()
        assert float(values["loss"]) == pytest.approx(expected, rel=1e-4)
        assert float(values["mse"]) == pytest.approx(
            abs(gap) ** 2 * (size ** 2 + 1) / 2, rel=1e-4
        )

    # 勾配は虚部にも届く
    guess = target.clone().requires_grad_(True)
    script.batch_values(guess + 1j, (target,), state)["loss"].backward()
    assert float(guess.grad.imag.abs().min()) > 0

    # 1 バッチの確認: 実数の出力は, 足す部品を伝えて止める
    x = torch.zeros(2, 1, 8, dtype=torch.complex64)
    problem, found = script.check_output(torch.zeros(2, 2, 8), x, None, {},
                                         state)
    assert "complex.FromChannels" in problem and found == {}
    assert script.check_output(torch.zeros(2, 2, 8, dtype=torch.complex64),
                               x, None, {}, state)[0] is None


def test_complex_script_rivals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    複素数の正解を当てる学習しない相手が, 複素数の平均, 元の単位の入力,
    実部と虚部の補間になることを, 学習を動かさずに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    torch, script = complex_script(tmp_path, "channel")
    x = torch.tensor([[[-1.0, 1j]], [[0.0, 2j]]], dtype=torch.complex64)
    y = torch.tensor([[[1j, 2.0]], [[3j, 4.0]]], dtype=torch.complex64)
    scale = {"center": [0.0], "scale": [2.0]}
    dataset = SimpleNamespace(tensors=lambda split: (x, y))

    # 位置ごとの平均, 全体の平均, 元の単位に戻した入力
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 2], [1, 2], scale,
                                               WAVE_DTYPE))
    rivals = script.rivals(array_state(torch, script, y))
    assert [item["name"] for item in rivals] == [MEAN_RIVAL, FLAT_RIVAL,
                                                 INPUT_RIVAL]
    mean, flat, same = [item["caller"].predictions(dataset, "test")
                        for item in rivals]
    assert mean[0].tolist() == [[2j, 3]]
    assert flat[0].tolist() == [[1.5 + 1j, 1.5 + 1j]]
    assert same.tolist() == [[[-2, 2j]], [[0, 4j]]]

    # 空間の大きさが違えば, 実部と虚部を別々に補間する
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 2], [1, 4], scale,
                                               WAVE_DTYPE))
    fine = y.repeat_interleave(2, dim=2)
    found = script.rivals(array_state(torch, script, fine))
    assert found[-1]["name"] == LINEAR_RIVAL
    line = found[-1]["caller"].predictions(dataset, "test")
    assert line[0].tolist() == [[-2, -1.5 + 0.5j, -0.5 + 1.5j, 2j]]


@pytest.mark.parametrize("case", ["direction", "turn"])
def test_value_output_is_checked(tmp_path: Path, case: str) -> None:
    """
    複素数の波から値かクラスを出す課題で, モデルが複素数を出したら, 足す
    部品を伝えて止めることを, 学習を動かさずに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前

    Returns
    ----------
    None
    """
    torch, script = complex_script(tmp_path, case)
    x = torch.zeros(2, 1, 8, dtype=torch.complex64)
    with pytest.raises(ValueError, match="出力が複素数.*complex.ToChannels"):
        script.feed(torch.nn.Identity(), x)
    assert torch.equal(script.feed(torch.abs, x), x.abs())


def example_spec(
    name: str, target: Optional[list], dtype: str = "float32"
) -> dict:
    """
    同梱の例の大きさだけを, 1 チャンネルの波に合わせた定義を返す関数

    Parameters
    ----------
    name: str
        例の名前
    target: Optional[list]
        1 件の正解の形 (1 件に 1 つの値なら None)
    dtype: str = "float32"
        入力の型

    Returns
    ----------
    spec: dict
        モデルの定義
    """
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    spec = modelcontrol.adapt_example(name, modelcontrol.array_values(
        name, [1, 32], target, outputs=1 if target is None else None
    ))
    entry, = spec["inputs"].values()
    entry["dtype"] = dtype

    return spec


@pytest.mark.parametrize(("case", "name", "target", "advice"), [
    ("direction", "field_to_value_1d", None, "入力のすぐ後に"),
    ("height", "field_to_field_1d", [1, 32], "入力のすぐ後に"),
    ("channel", "field_to_field_1d", [1, 32], "wave_to_wave_1d"),
])
def test_complex_input_is_checked(
    tmp_path: Path, case: str, name: str, target: Optional[list], advice: str
) -> None:
    """
    複素数の波を受け取れない例のままのモデルと, 入力の型だけを替えたモデルは,
    足す部品を伝えて止め, 部品を足したモデルと複素数の層から始まるモデルは
    止めないことを, 学習を動かさずに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前
    name: str
        実数の層で始まる例の名前
    target: Optional[list]
        1 件の正解の形 (1 件に 1 つの値なら None)
    advice: str
        止める文に入る直し方

    Returns
    ----------
    None
    """
    build_model = pytest.importorskip("ml_modelcontrol").build_model
    torch, script = complex_script(tmp_path, case)
    x = torch.randn(2, 1, 32, dtype=torch.complex64)
    for dtype in ("float32", "complex64"):
        model = build_model(example_spec(name, target, dtype))
        with pytest.raises(ValueError, match="実数の層に, 複素数") as caught:
            script.feed(model.eval(), x)
        assert "complex.ToChannels" in str(caught.value)
        assert advice in str(caught.value)
    if case != "channel":
        # 案内のとおりに直したモデル
        fitted = build_model(fitted_model(
            {"input_shape": [1, 32], "target_shape": target,
             "outputs": 1 if target is None else None}, (True, False),
            complex_model_hint([1, 32], target, (True, False))
        ))
        assert script.feed(fitted.eval(), x).shape == (2, *(target or [1]))
        return

    # 複素数の層から始まるモデルは止めず, 形の間違いは複素数のせいにしない
    waves = build_model(example_spec("wave_to_wave_1d", target, "complex64"))
    assert script.feed(waves.eval(), x).is_complex()
    with pytest.raises(RuntimeError, match="channels"):
        script.feed(waves, x.repeat(1, 3, 1))


@pytest.mark.parametrize(("case", "name", "target"), [
    ("turn", "field_to_value_1d", None),
    ("height", "field_to_field_1d", [1, 32]),
])
def test_complex_input_stops_before_training(
    tmp_path: Path, case: str, name: str, target: Optional[list]
) -> None:
    """
    入力の側を直し忘れたモデルを置くと, 実験の出力先を作る前に, 直し方だけを
    出して止まることを確かめる関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前
    name: str
        実数の層で始まる例の名前
    target: Optional[list]
        1 件の正解の形 (1 件に 1 つのクラスなら None)

    Returns
    ----------
    None
    """
    for library in TRAINING:
        pytest.importorskip(library)
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    _, project, _ = wave_project(tmp_path, case)
    modelcontrol.dump_spec(example_spec(name, target),
                           project / "models/model.yaml")
    done = run_train(project)
    assert done.returncode == 1, done.stderr[-2000:]
    assert "complex.ToChannels を足し" in done.stdout
    assert "Traceback" not in done.stderr
    assert not list((project / "outputs").glob("*/*/*/train.log"))


def test_magnitude_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    入力だけが複素数の課題では, 学習しない相手が入力の大きさを使い, 複素数の
    出力を止めることを, 学習を動かさずに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    torch, script = complex_script(tmp_path, "height")
    x = torch.tensor([[[3 + 4j, 1j]], [[0.0, -2]]], dtype=torch.complex64)
    y = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    scale = {"center": [0.0], "scale": [2.0]}
    dataset = SimpleNamespace(tensors=lambda split: (x, y))
    for size, name, key, expected in (
        (2, MAGNITUDE_RIVAL, "magnitude_rmse", [[10, 2]]),
        (4, LINEAR_MAGNITUDE_RIVAL, "linear_magnitude_rmse", [[10, 8, 4, 2]])
    ):
        monkeypatch.setattr(script, "model_inputs", lambda path, size=size:
                            described([1, 2], [1, size], scale, WAVE_DTYPE))
        state = array_state(torch, script,
                            y.repeat_interleave(size // 2, dim=2))
        rival = script.rivals(state)[-1]
        assert (rival["name"], rival["key"]) == (name, key)
        assert evaluation_column_name("items", key) is not None
        found = rival["caller"].predictions(dataset, "test")
        assert not found.is_complex() and found[0].tolist() == expected

    # 1 バッチの確認: 複素数の出力は, 足す部品を伝えて止める
    problem, found = script.check_output(x.repeat_interleave(2, dim=2), x,
                                         None, {}, state)
    assert "complex.ToPolar" in problem and found == {}


@pytest.mark.parametrize("split", [True, False])
def test_complex_with_columns(tmp_path: Path, split: bool) -> None:
    """
    複素数の波に表の列を足した課題も学習と推論パッケージまで進み, モデルが
    複素数を出したら理由を伝えて止まることを確かめる関数 (ライブラリが
    無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    split: bool
        波を実部と虚部に分けてから実数の層につなぐか (分けなければ, モデルの
        出力が複素数になる)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    problem = complex_problem(tmp_path, "direction")
    recipe = recipe_from(problem)["recipe"]
    recipe["materials"] = [{"name": "columns", "kind": "table",
                            "columns": ["spacing"]}]
    problem = apply_recipe(problem, recipe)["problem"]
    project = tmp_path / "project"
    make_project(problem, project, accept_errors=True)

    # 学習の前の確認に渡すのは, 入力データごとの初めの 2 件
    script = (project / "train.py").read_text(encoding="utf-8")
    assert "[value[:2] for value in x_train]" in script
    dataset = project / "outputs/dataset"
    data = eda.load_data(tmp_path / "waves.npz", loader="array_file")
    eda.export_dataset(data, recipe, dataset)

    # 入力の順は, 複素数の波と表の列
    unit = "complex.ToChannels" if split else "nn.Identity"
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 2, 16], "dtype": "complex64"},
                   "columns": {"shape": [2, 1]}},
        "nodes": {
            "parts": {"unit": unit, "inputs": "x"},
            "flat": {"unit": "nn.Flatten", "inputs": "parts"},
            "join": {"unit": "op.Concat", "params": {"dim": 1},
                     "inputs": {"xs": ["flat", "columns"]}},
            "head": {"unit": "nn.Linear" if split else "complex.Linear",
                     "inputs": "join",
                     "params": {"in_features": 65 if split else 33,
                                "out_features": 1}},
        },
        "outputs": {"angle": "head"},
    }
    (project / "models/model.yaml").write_text(yaml.safe_dump(spec),
                                               encoding="utf-8")
    done = run_train(project)
    if split:
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
        assert list((project / "outputs").glob("*/*/*/inference/*.yaml"))
    else:
        assert done.returncode == 1
        assert "出力は実数にする必要があります" in done.stdout
        assert "Traceback" not in done.stderr
