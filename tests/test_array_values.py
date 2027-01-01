"""
数値の配列 (場, 波形, 計測の生データ) から, 1 件に 1 つの値, クラス, 分布を
出す課題を, 問いの答えから書き出して学習するテスト

合成の場と波形をデータセットに書き出し, ML-ModelControl の同梱の例
(field_to_value_1d, field_to_value_2d) を学習する. 答えの候補, レシピの
下書き, 平均や一番多いクラスを返すだけのモデルに勝つこと, 推論パッケージ
までを見る
"""

import json
from pathlib import Path
import sys
from typing import Any, Optional

import pytest
import yaml

from ml_quest import (
    answer, array_model_example, attach_data, check, check_model_contract,
    form_support, handoff, inspect_data, make_project, new_problem,
    project_error, questions, recipe_from, record_project
)
from ml_quest.data import ARRAY_EXAMPLE_SPACES, MIN_ARRAY_SIZE, made_columns
from ml_quest.handoff import ARRAY_VALUE_EXAMPLES
from ml_quest.questions import PART

# 学習の呼び方と, 課題の形の答え方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_based_skeleton import run_train  # noqa: E402
from test_support import formed_problem  # noqa: E402

# 学習に要るライブラリ
TRAINING = ("torch", "ml_eda", "ml_found", "ml_inference", "ml_modelcontrol")

# 数値の配列を入力データにする答えと, 出せるものの形
MATERIALS = ("field", "signal", "wave")
SHAPES = ("class", "value", "score", "distribution")

# 合成のデータの件数
ITEMS = 120

# 学習まで通す組. 名前ごとに, 入力データ, 1 件の配列の形, 出すものの形, 正解の列
# (2 つ目からはまとめて予測する列), 最良を選ぶ指標, 勧める例
TRAINED_CASES = {
    "field_value": ("field", (2, 16, 16), "value", ["force"], "mae",
                    "field_to_value_2d"),
    "wave_class": ("wave", (64,), "class", ["fault"], "accuracy",
                   "field_to_value_1d"),
    "field_distribution": ("field", (16, 16), "distribution", ["force"],
                           "mae", "field_to_value_2d"),
    "two_values": ("signal", (2, 16, 16), "value", ["force", "lift"], "mae",
                   "field_to_value_2d"),
    "run_folders": ("field", (16, 16), "value", ["force"], "mae",
                    "field_to_value_2d"),
}


def write_values(path: Path, shape: tuple = (16, 16), **extra: Any) -> Path:
    """
    波の強さと細かさを変えた配列と, 1 件ごとの値とクラスを, 1 つの .npz に
    書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    shape: tuple = (16, 16)
        1 件の配列の形 (最後の軸に沿って波を置く)
    **extra: Any
        ほかに書く配列 (名前と値)

    Returns
    ----------
    path: Path
        書いたファイル (x が入力, force と lift が値, fault がクラス)
    """
    np = pytest.importorskip("numpy")
    generator = np.random.default_rng(0)
    force = generator.uniform(100, 300, ITEMS)
    fault = np.arange(ITEMS) % 3
    count = shape[-1]
    waves = np.sin(2 * np.pi * (2 + 4 * fault)[:, None]
                   * (np.arange(count) + 0.5)[None] / count)
    values = (force[:, None] * waves).reshape(
        ITEMS, *[1] * (len(shape) - 1), count
    )
    noise = generator.standard_normal((ITEMS, *shape))
    x = 5000 + np.broadcast_to(values, (ITEMS, *shape)) + noise
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x.astype("float32"), force=force,
             lift=0.01 * force + 1,
             fault=np.array(["inner", "normal", "outer"])[fault], **extra)

    return path


def split_runs(path: Path) -> Path:
    """
    write_values のファイルを, 1 件ごとのフォルダに, 配列と値に分けて書く関数

    Parameters
    ----------
    path: Path
        write_values のファイル

    Returns
    ----------
    root: Path
        書いたフォルダ (run_000/x.npy と run_000/force.npy など)
    """
    np = pytest.importorskip("numpy")
    root = path.with_suffix("")
    with np.load(path) as stored:
        for name in ("x", "force"):
            for index, item in enumerate(stored[name]):
                place = root / f"run_{index:03}" / f"{name}.npy"
                place.parent.mkdir(parents=True, exist_ok=True)
                np.save(place, item)

    return root


def value_problem(
    source: Path, case: str = "field_value", column: Optional[str] = None
) -> dict:
    """
    新しい課題の問いに画面と同じ順に答え, 学習のコードを書き出せる問題の
    設定を作る関数

    Parameters
    ----------
    source: Path
        write_values のファイル
    case: str = "field_value"
        TRAINED_CASES の名前
    column: Optional[str] = None
        当てる列 (None なら TRAINED_CASES の列)

    Returns
    ----------
    problem: dict
        問題の設定
    """
    pytest.importorskip("ml_eda")
    material, _, shape, targets, metric, _ = TRAINED_CASES[case]
    targets = targets if column is None else [column]
    problem = answer(new_problem("試し"), "issue.kind", "build")
    problem = answer(problem, "ml.use", True)
    for axis, value in (("keeps", "answers"), ("materials", material),
                        ("shapes", shape), ("clues", "labels")):
        problem = answer(problem, f"{PART}.{axis}", [value])
    problem = attach_data(problem, str(source),
                          copy_to=str(source.parent / "copies"))
    task = "classification" if shape == "class" else "regression"
    for key, value in (("unit", "row"), ("method", "scratch"),
                       ("task", task), ("target.column", targets[0]),
                       ("target.extra", targets[1:]),
                       ("evaluation.metric", metric)):
        if value:
            problem = answer(problem, f"{PART}.{key}", value)

    # 残りの必須の問いは, 自分の言葉で書くものだけ
    for item in questions(problem):
        if item["applies"] and item["required"] and not item["answered"]:
            assert item["kind"] == "text", item["id"]
            problem = answer(problem, item["id"], "試しの答え")

    return problem


@pytest.mark.parametrize("material", MATERIALS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("clue", ["labels", "simulation"])
def test_arrays_give_one_answer(
    material: str, shape: str, clue: str
) -> None:
    """
    数値の配列から値, クラス, スコア, 分布を出す課題で, 使えるテンプレートがある
    ことを確かめる関数

    Parameters
    ----------
    material: str
        入力データ
    shape: str
        出すものの形
    clue: str
        手がかり

    Returns
    ----------
    None
    """
    problem = formed_problem(["answers"], [material], [shape], [clue])
    support = form_support(problem)
    assert support is not None and support["status"] == "ready"


@pytest.mark.parametrize("material", ["field", "signal"])
@pytest.mark.parametrize("keep", ["solution", "scene", "system",
                                  "foundation"])
def test_array_answers_can_be_used_later(material: str, keep: str) -> None:
    """
    成果物が, 出力を使って自分で用意するものでも, 数値の配列から値を
    出すテンプレートを使えて, 自分ですることを伝えることを確かめる関数

    Parameters
    ----------
    material: str
        入力データ
    keep: str
        成果物

    Returns
    ----------
    None
    """
    support = form_support(
        formed_problem([keep], [material], ["value"], ["labels"])
    )
    assert support is not None and support["status"] == "ready"
    assert any("学習のコードが作るのは、「連続値」" in note
               for note in support["notes"])


@pytest.mark.parametrize("material", ["field", "signal"])
@pytest.mark.parametrize("shape", ["located", "text", "segments"])
def test_arrays_do_not_give_other_shapes(material: str, shape: str) -> None:
    """
    数値の配列から位置や文を出す課題では, 使えるテンプレートがあると答えないことを
    確かめる関数

    Parameters
    ----------
    material: str
        入力データ
    shape: str
        出すものの形

    Returns
    ----------
    None
    """
    support = form_support(
        formed_problem(["answers"], [material], [shape], ["labels"])
    )
    assert support is not None and support["status"] != "ready"


@pytest.mark.parametrize(("given", "example"), [
    ([1, 64], "field_to_value_1d"),
    ([3, 16, 16], "field_to_value_2d"),
    ([1, 3, 16], None),
    ([1, 8, 8, 8], None),
    ([1, 1], None),
])
def test_value_example_follows_shape(
    given: list, example: Optional[str]
) -> None:
    """
    データセットの形から, 空間の軸の数に合う例と, 例に渡す形と出す数を返す
    ことを確かめる関数

    Parameters
    ----------
    given: list
        1 件の入力の形 (チャンネル, 空間...)
    example: Optional[str]
        期待する例の名前 (3 次元と, 縮められない短い軸の入力は無い)

    Returns
    ----------
    None
    """
    inputs: dict[str, Any] = {
        "inputs": [{"name": "x", "shape": [None, *given],
                    "dtype": "float32"}],
        "task": "classification", "target": "fault", "target_kind": None,
        "outputs": 3, "target_shape": None, "input_scale": None,
    }
    expected = {"example": example, "input_shape": given,
                "target_shape": None, "outputs": 3}
    assert array_model_example(inputs, "array") == expected

    # 画像も 1 件が 3 軸なので, 種類を渡さなければ, 数値の配列だけが持つ
    # 標準化の値で見分ける
    assert array_model_example(inputs) is None
    assert array_model_example(inputs, "image") is None
    inputs["input_scale"] = {"center": [0.0], "scale": [1.0]}
    assert array_model_example(inputs) == expected


def test_value_example_limits_match_the_owner() -> None:
    """
    値やクラスを出す例の名前と, 長さの下限が, 定義元の ML-ModelControl と
    同じことを確かめる関数 (ライブラリが無ければ飛ばす)

    Returns
    ----------
    None
    """
    templates = pytest.importorskip("ml_modelcontrol.templates")
    assert set(ARRAY_VALUE_EXAMPLES) == set(ARRAY_EXAMPLE_SPACES)
    for space, name in ARRAY_VALUE_EXAMPLES.items():
        assert templates.array_values(
            name, [1, *[MIN_ARRAY_SIZE] * space], outputs=3
        )
        with pytest.raises(ValueError):
            templates.array_values(
                name, [1, *[MIN_ARRAY_SIZE - 1] * space], outputs=3
            )


@pytest.mark.parametrize(("material", "loader"), [
    ("wave", "array_file"), ("signal", "array_file"),
    ("field", "array_file"), ("table", "npy"), (None, "npy"),
])
def test_line_data_follows_material(
    tmp_path: Path, material: Optional[str], loader: str
) -> None:
    """
    1 件が 1 次元の配列のファイルは表と同じ 2 次元の配列なので, 入力データを波形
    や場と答えていれば配列として読み, 答えていなければ表として読むことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    material: Optional[str]
        入力データ (None は答えない)
    loader: str
        期待する読み込み

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_values(tmp_path / "line.npz", (8,))
    problem = answer(new_problem("試し"), "ml.use", True)
    if material is not None:
        problem = answer(problem, f"{PART}.materials", [material])
    assert attach_data(problem, str(source))["data"]["loader"] == loader


@pytest.mark.parametrize(("material", "told"), [
    ("wave", True), ("signal", True), ("table", False),
])
def test_early_line_data_is_told(
    tmp_path: Path, material: str, told: bool
) -> None:
    """
    入力データを答える前に入れて表として読まれた波形は, 入れ直すと配列として読む
    ことを伝え, 入れ直したら伝えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    material: str
        後から答える入力データ
    told: bool
        伝えるか

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_values(tmp_path / "line.npz", (8,))
    problem = answer(new_problem("試し"), "ml.use", True)
    table = attach_data(problem, str(source))
    assert table["data"]["loader"] == "npy"
    early = answer(table, f"{PART}.materials", [material])
    again = attach_data(early, str(source))
    for item, expected in ((table, False), (early, told), (again, False)):
        texts = [entry["message"] for entry in inspect_data(item)["findings"]]
        assert any("同じデータを入れ直してください" in text
                   for text in texts) is expected


def test_candidates_are_value_columns(tmp_path: Path) -> None:
    """
    目的変数の候補が, 1 件に 1 つの値の列だけで, 読み込みが作る最小, 最大,
    平均の列を含まないことと, 要らない正解の配列を求めないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    problem = value_problem(write_values(tmp_path / "fields.npz"))
    assert {"min", "max", "mean"} <= set(problem["information"]["columns"])
    found = inspect_data(problem)
    offered = {item["id"]: item for item in found["suggestions"]}
    target = offered[f"{PART}.target.column"]
    assert target["values"] == ["force", "lift"]
    assert "読み込みが作った列" in target["reason"]
    assert offered[f"{PART}.target.extra"]["values"] == ["lift"]
    assert not any("正解の配列がありません" in item["message"]
                   for item in found["findings"])

    # 分類なら種類の少ない列
    kinds = inspect_data(answer(problem, f"{PART}.task", "classification"))
    assert {item["id"]: item["values"] for item in kinds["suggestions"]}[
        f"{PART}.target.column"
    ] == ["fault"]

    # 選べる列が無ければ候補を出さず, 正解の置き方を伝える
    alone = tmp_path / "alone.npz"
    np.savez(alone, x=np.zeros((8, 4, 4), dtype="float32"))
    lacking = inspect_data(attach_data(problem, str(alone)))
    assert f"{PART}.target.column" not in {
        item["id"] for item in lacking["suggestions"]
    }
    texts = [item["message"] for item in lacking["findings"]]
    assert any("目的変数に選べる列がありません" in text for text in texts)
    assert not any("数値の配列を予測する課題" in text for text in texts)


@pytest.mark.parametrize(("names", "level", "unused"), [
    (("temperature", "pressure"), "info", "pressure"),
    (("x", "y"), "info", "y"),
    (("x", "y", "p"), "info", "y、p"),
    (("x", "deep"), "warning", "deep"),
])
def test_unused_arrays_are_not_called_answers(
    tmp_path: Path, names: tuple, level: str, unused: str
) -> None:
    """
    配列がいくつもあるデータで値を当てるとき, 使わない配列を正解と呼ばずに,
    使わないことと, 一緒に入力にする方法を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple
        配列の名前 (先頭が入力に選ばれるもの)
    level: str
        期待する重大度 (入力より軸の多い配列が残れば warning)
    unused: str
        期待する, 使わない配列の名前

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    problem = value_problem(write_values(tmp_path / "fields.npz"))

    # deep は, 件数も軸の数も違うので正解の候補にならない配列
    fields = {
        name: np.random.default_rng(index).normal(
            size=(30, 2, 3, 16, 16) if name == "deep" else (60, 16, 16)
        ).astype("float32")
        for index, name in enumerate(names)
    }
    source = tmp_path / "many.npz"
    np.savez(source, force=np.linspace(0, 1, 60), **fields)
    many = attach_data(problem, str(source))
    found = [item for item in inspect_data(many)["findings"]
             if item["id"] == "data.source"]
    told = [item for item in found if "は使いません" in item["message"]]
    assert [item["level"] for item in told] == [level]
    assert f"{names[0]} だけで、{unused} は使いません" in told[0]["message"]
    assert not any("正解は" in item["message"] for item in found)
    assert project_error(many) is None


def test_folder_arrays_are_swapped_by_name(tmp_path: Path) -> None:
    """
    入力と正解のフォルダに分けたデータで値を当てるときは, 効かない読み込み
    の設定でなく, フォルダの名前の変え方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    problem = value_problem(write_values(tmp_path / "fields.npz"))
    for name in ("inputs", "targets"):
        folder = tmp_path / "pairs" / name
        folder.mkdir(parents=True)
        for index in range(30):
            np.save(folder / f"{index:03d}.npy",
                    np.full((16, 16), index, dtype="float32"))

    found = inspect_data(attach_data(problem, str(tmp_path / "pairs")))
    told = [item["message"] for item in found["findings"]
            if "は使いません" in item["message"]]
    assert len(told) == 1
    assert "名前を inputs に変えて" in told[0]
    assert "入力の配列」で選び直して" not in told[0]


@pytest.mark.parametrize(("shape", "example", "reason"), [
    ((16, 16), "field_to_value_2d", None),
    ((1, 3, 16), None, "入力の空間 (3 × 16) に、長さが 4 より短い軸があるので、"),
    ((1, 8, 8, 8), None, "空間が 3 次元の配列は、"),
])
def test_missing_value_example_is_told(
    tmp_path: Path, shape: tuple, example: Optional[str],
    reason: Optional[str]
) -> None:
    """
    受け渡しの例が入れたデータの形に合い, 合う例が無い形では, 無い理由と
    自分で組めば使えることを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shape: tuple
        1 件の配列の形
    example: Optional[str]
        期待する例の名前
    reason: Optional[str]
        例が無いことを伝える文の初め (例があれば None)

    Returns
    ----------
    None
    """
    problem = value_problem(write_values(tmp_path / "fields.npz", shape))
    assert handoff(problem)["model"]["example"] == example
    texts = [item["message"] for item in inspect_data(problem)["findings"]
             if "モデルの例がありません" in item["message"]]
    assert len(texts) == (reason is not None)
    if reason is not None:
        assert reason in texts[0] and "組み立て" in texts[0]
        assert "正解と同じ形の配列" not in texts[0]
        assert project_error(problem) is None


@pytest.mark.parametrize("profiled", [
    {"columns": {"min": {}, "force": {}}},
    {"columns": {"min": {}, "force": {}}, "items": None},
    {"columns": {"min": {}, "force": {}}, "items": {"recommended": {}}},
])
def test_other_data_keep_every_candidate(profiled: dict) -> None:
    """
    数値の配列でないデータの分析の結果では, 候補から除く列を足さないことを
    確かめる関数

    Parameters
    ----------
    profiled: dict
        データの分析の結果

    Returns
    ----------
    None
    """
    assert made_columns(profiled) == set()
    values = {**profiled, "items": {"value_columns": ["force"]}}
    assert made_columns(values) == {"min"}


def test_draft_standardizes_the_arrays(tmp_path: Path) -> None:
    """
    レシピの下書きに, 入力の配列の標準化が入ることと, 似た件の分け方を,
    答えていなければ伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    source = write_values(tmp_path / "fields.npz",
                          run=np.arange(ITEMS) // 4)
    problem = value_problem(source)
    start = recipe_from(problem)
    assert start["recipe"]["item_steps"] == [{"op": "standardize_array"}]
    assert start["recipe"]["target"] == "force"
    assert any("分割の方法をグループごと" in note for note in start["notes"])

    # 同じ計算の番号の列を答えれば, その列で分ける
    grouped = recipe_from(answer(problem, f"{PART}.group_column", "run"))
    assert grouped["recipe"]["split"]["column"] == "run"
    assert not any("分割の方法をグループごと" in note
                   for note in grouped["notes"])


@pytest.mark.parametrize("case", TRAINED_CASES)
def test_values_are_learned(tmp_path: Path, case: str) -> None:
    """
    問いの答えから学習のコードを書き出し, 学習と評価まで通して, いつも同じ
    答えを返すだけのモデルに勝つことと, 推論パッケージが同じ形の答えを返す
    ことを確かめる関数 (ライブラリが無ければ飛ばす)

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
    modelcontrol = pytest.importorskip("ml_modelcontrol")
    inference = pytest.importorskip("ml_inference")
    np = pytest.importorskip("numpy")
    _, shape, output, targets, metric, example = TRAINED_CASES[case]
    source = write_values(tmp_path / "items.npz", shape)
    problem = value_problem(
        split_runs(source) if case == "run_folders" else source, case
    )
    assert [item for item in check(problem) if item["level"] == "error"] == []
    assert project_error(problem) is None

    # 書き出しと, データの分析の段階 (下書きのレシピのまま)
    project = tmp_path / "project"
    make_project(problem, project)
    script = (project / "train.py").read_text(encoding="utf-8")
    assert "入れたデータが 1 件の中身で学ぶ数値の配列で" in script
    start = recipe_from(problem)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)

    # モデルの作成・選定の段階: 形から決めた例を, 形と出す数に合わせる
    assert handoff(problem)["model"]["example"] == example
    info = yaml.safe_load((place / "dataset.yaml").read_text("utf-8"))
    found = array_model_example(eda.model_inputs(place), info["kind"])
    assert found is not None and found["example"] == example
    assert found["outputs"] == (3 if output == "class" else len(targets))
    levels = 3
    spec = modelcontrol.adapt_example(example, modelcontrol.array_values(
        example, found["input_shape"],
        outputs=levels if output == "distribution" else found["outputs"]
    ))
    (project / "models").mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, project / "models/model.yaml")
    assert check_model_contract(problem, spec) == []

    # 学習・評価の段階: どの正解の列でも, どの相手よりも良い
    done = run_train(project, "trainer.epochs=30")
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent
    table = json.loads((run / "evaluations/trivial_test.json")
                       .read_text(encoding="utf-8"))
    rows = [row for row in table["rows"] if row["metric"] == metric]
    assert rows and {row["column"] for row in rows} == set(targets)
    for row in rows:
        better = (row["value"] > row["trivial_value"] if metric == "accuracy"
                  else row["value"] < row["trivial_value"])
        assert better, row

    # 推論の段階: 配列だけのファイルに, 同じ形の答えを 1 件に 1 行返す
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == output
    with np.load(source) as stored:
        np.savez(tmp_path / "new.npz", x=stored["x"][:5])
    answers = inference.predict(inference.load_bundle(run / "inference"),
                                tmp_path / "new.npz")
    assert len(answers) == 5 and set(answers["status"]) == {"ok"}
