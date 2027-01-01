"""
数値の配列から数値の配列を出す課題 (計算の結果や観測の場) を, 型 assembly で
書き出して学習するテスト

合成の場をデータセットに書き出し, ML-ModelControl の同梱の例
(field_to_field_1d, field_to_field_2d) を 2 エポック学習する. 判定の表,
1 件ごとの誤差の表, 判定の文, 推論パッケージの値が学習の値と同じことまでを
見る
"""

import csv
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml

import ml_quest
from ml_quest import (
    answer, apply_recipe, array_model_example, attach_data, check,
    check_model_contract, describe, example_problem, handoff, inspect_data,
    is_array_target, is_audio_target, is_segments_target, is_text_target,
    make_project, model_contract, project_error, questions, recipe_from,
    record_project, skeleton_type
)
from ml_quest.assembly_parts import ASSEMBLY_OUTPUTS
from ml_quest.data import ARRAY_EXAMPLE_SPACES, MIN_ARRAY_SIZE
from ml_quest.evaluation_names import (
    EVALUATION_TITLES, evaluation_column_name, evaluation_kind
)
from ml_quest.handoff import ARRAY_MODEL_EXAMPLES
from ml_quest.problem import choices_of, set_value
from ml_quest.verdict import Evaluation, verdict_of
from ml_quest.verdict_files import read_verdict

# 学習の呼び方と組み立ての読み方は他のテストと同じ
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_assembly import fake_experiment, load_script  # noqa: E402
from test_based_skeleton import run_train  # noqa: E402

# 役割の場所
PART = "ml.parts.0"

# 学習に要るライブラリ
TRAINING = ("torch", "ml_eda", "ml_found", "ml_inference", "ml_modelcontrol")

# 学習しない相手の名前
MEAN_RIVAL = "位置ごとの平均を返すモデル"
FLAT_RIVAL = "全ての位置で同じ平均を返すモデル"
INPUT_RIVAL = "入力をそのまま返すモデル"
LINEAR_RIVAL = "入力を線形に補間するモデル"

# 合成の場の件数
FIELDS = 40

# 学習まで通す組. 名前ごとに, 入力の空間の大きさ, 正解の空間の大きさ, 正解の
# チャンネルごとの単位の大きさ (1 つなら軸を作らない), チャンネルの軸を最後に
# 置くか, 最良を選ぶ指標, 判定の相手, 勧める例
TRAINED_CASES = {
    "same": ((16, 16), (16, 16), (20.0,), False, "rmse",
             {MEAN_RIVAL, FLAT_RIVAL, INPUT_RIVAL}, "field_to_field_2d"),
    "mixed": ((16, 16), (16, 16), (20.0, 0.01), True, "rmse",
              {MEAN_RIVAL, FLAT_RIVAL, INPUT_RIVAL}, "field_to_field_2d"),
    "finer": ((8, 8), (16, 16), (20.0,), False, "mae",
              {MEAN_RIVAL, FLAT_RIVAL, LINEAR_RIVAL}, "field_to_field_2d"),
    "line": ((32,), (32,), (20.0,), False, "loss",
             {MEAN_RIVAL, FLAT_RIVAL, INPUT_RIVAL}, "field_to_field_1d"),
}


def write_fields(
    path: Path, given: tuple = (16, 16), target: tuple = (16, 16),
    units: tuple = (20.0,), last: bool = False
) -> Path:
    """
    余弦の波を足した場と, 細かい波ほど弱めた場の組を, 1 つの .npz に書く
    関数

    Parameters
    ----------
    path: Path
        書くファイル
    given: tuple = (16, 16)
        入力の空間の大きさ
    target: tuple = (16, 16)
        正解の空間の大きさ
    units: tuple = (20.0,)
        チャンネルごとの単位の大きさ. 1 つならチャンネルの軸を作らない
    last: bool = False
        チャンネルの軸を最後に置くか (False なら件数の次)

    Returns
    ----------
    path: Path
        書いたファイル (x が入力, y が正解)
    """
    np = pytest.importorskip("numpy")
    generator = np.random.default_rng(0)
    parts: dict[str, list] = {"x": [], "y": []}
    for unit in units:
        weights = generator.standard_normal((FIELDS, 4))
        for name, size, fade in (("x", given, 0.0), ("y", target, 0.1)):
            grid = sum(np.meshgrid(
                *[(np.arange(count) + 0.5) / count for count in size],
                indexing="ij"
            ))
            waves = np.stack([
                np.exp(-fade * number ** 2) / number
                * np.cos(np.pi * number * grid) for number in range(1, 5)
            ])
            parts[name].append(unit * np.tensordot(weights, waves, axes=1))
    arrays = {name: values[0] if len(units) == 1
              else np.stack(values, axis=-1 if last else 1)
              for name, values in parts.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{name: values.astype("float32")
                      for name, values in arrays.items()})

    return path


def array_problem(root: Path, metric: str = "rmse", **fields: Any) -> dict:
    """
    数値の配列から数値の配列を出す問題の設定を作り, 場のデータを入れる関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    metric: str = "rmse"
        最良を選ぶ指標
    **fields: Any
        write_fields に渡す値

    Returns
    ----------
    problem: dict
        データを入れた問題の設定 (正解の種類と出力の形は数値の配列,
        一から学習)
    """
    pytest.importorskip("ml_eda")
    source = write_fields(root / "fields.npz", **fields)
    problem = example_problem("解約の引き止め")
    for key in ("target.kind", "output"):
        problem = answer(problem, f"{PART}.{key}", "array")
    problem = attach_data(problem, str(source), copy_to=str(root / "copies"))
    for key, value in [("method", "scratch"), ("target.source", "files"),
                       ("evaluation.metric", metric)]:
        problem = answer(problem, f"{PART}.{key}", value)

    return problem


def array_state(torch: Any, script: Any, y: Any, **values: Any) -> dict:
    """
    書き出したスクリプトの target_state に, データセットの説明だけを持つ
    代わりを渡して, 学習で使う正解の値を作る関数

    Parameters
    ----------
    torch: Any
        PyTorch
    script: Any
        書き出した学習のスクリプトのモジュール (model_inputs は
        差し替えておく)
    y: Any
        学習用の正解の配列
    **values: Any
        データセットの説明 (channels, path)

    Returns
    ----------
    state: dict
        target_state の返り値
    """
    channels = values.get("channels", ["y"])
    dataset = SimpleNamespace(
        path=values.get("path"),
        info={"arrays": {"target": {"channels": channels}}}
    )
    state = script.target_state(dataset, y, y.shape[1])

    return state


def described(given: list, target: list, scale: Optional[dict] = None,
              dtype: str = "float32") -> dict:
    """
    ML-EDA の model_inputs が数値の配列のデータセットで返す値を作る関数

    Parameters
    ----------
    given: list
        1 件の入力の形 (チャンネル, 空間...)
    target: list
        1 件の正解の形
    scale: Optional[dict] = None
        入力の標準化の値
    dtype: str = "float32"
        入力の値の型

    Returns
    ----------
    inputs: dict
        model_inputs の返り値
    """
    inputs = {
        "inputs": [{"name": "x", "shape": [None, *given], "dtype": dtype}],
        "task": "regression", "target": "target", "target_kind": "array",
        "outputs": target[0], "target_shape": target, "input_scale": scale,
    }

    return inputs


def test_array_target_is_public() -> None:
    """
    正解が数値の配列の問題かの見分けを, 文や音声の見分けと同じくパッケージ
    から読めることを確かめる関数

    Returns
    ----------
    None
    """
    assert {"is_array_target", "array_model_example"} <= set(ml_quest.__all__)
    problem = example_problem("解約の引き止め")
    assert not is_array_target(problem)
    array = answer(problem, f"{PART}.target.kind", "array")
    assert is_array_target(array)
    assert not is_audio_target(array) and not is_text_target(array)
    assert not is_segments_target(array)

    # 予測でない役割では数値の配列の問題と見ない
    generate = answer(array, f"{PART}.role", "generate")
    assert not is_array_target(generate)


@pytest.mark.parametrize(("given", "target", "example"), [
    ([1, 32], [1, 32], "field_to_field_1d"),
    ([1, 16, 16], [2, 32, 32], "field_to_field_2d"),
    ([1, 4, 4], [1, 32, 32], "field_to_field_2d"),
    ([1, 3, 16], [1, 32, 32], None),
    ([1, 8, 8, 8], [1, 8, 8, 8], None),
    ([3, 16, 16], [1, 32], None),
    ([1, 1], [1, 16, 16], None),
    ([1, 1], [1, 32], None),
])
def test_array_model_example(given: list, target: list,
                             example: Optional[str]) -> None:
    """
    データセットの形から, 空間の軸の数に合う例と, 例に渡す 1 件の形を返す
    ことを確かめる関数 (3 次元, 入力と正解で軸の数が違う組, 1 件に 1 つの
    値, 縮められない短い軸の入力は例が無い)

    Parameters
    ----------
    given: list
        1 件の入力の形
    target: list
        1 件の正解の形
    example: Optional[str]
        期待する例の名前

    Returns
    ----------
    None
    """
    assert array_model_example(described(given, target)) == {
        "example": example, "input_shape": given, "target_shape": target
    }


@pytest.mark.parametrize("inputs", [
    None, {}, {"inputs": [], "target_kind": "array"},
    {"inputs": [{"name": "x", "shape": [None, 4]}], "target_kind": None,
     "target_shape": None},
])
def test_array_model_example_other_data(inputs: Optional[dict]) -> None:
    """
    データセットが無いか, 正解が数値の配列でなければ, 例を返さないことを
    確かめる関数

    Parameters
    ----------
    inputs: Optional[dict]
        ML-EDA の model_inputs の返り値

    Returns
    ----------
    None
    """
    assert array_model_example(inputs) is None


def test_example_limits_match_the_owner() -> None:
    """
    例の有無を決める空間の軸の数と長さの下限が, 定義元の ML-ModelControl と
    同じことを確かめる関数 (ライブラリが無ければ飛ばす)

    Returns
    ----------
    None
    """
    templates = pytest.importorskip("ml_modelcontrol.templates")
    assert MIN_ARRAY_SIZE == templates.MIN_ARRAY_SIZE
    assert set(ARRAY_MODEL_EXAMPLES) == set(ARRAY_EXAMPLE_SPACES)
    for space, name in ARRAY_MODEL_EXAMPLES.items():
        shape = [1, *[MIN_ARRAY_SIZE] * space]
        assert templates.array_values(name, shape, shape)
        with pytest.raises(ValueError):
            templates.array_values(
                name, [1, *[MIN_ARRAY_SIZE - 1] * space], shape
            )


@pytest.mark.parametrize(("given", "target", "example", "reason"), [
    ((16, 16), (16, 16), "field_to_field_2d", None),
    ((32,), (32,), "field_to_field_1d", None),
    ((1,), (16, 16), None, "入力が 1 件に 1 つの値なので、"),
    ((16, 16), (24,), None,
     "入力の空間は 2 次元、正解の空間は 1 次元で、次元の数が違うので、"),
    ((3, 3), (16, 16), None,
     "入力の空間 (3 × 3) に、長さが 4 より短い軸があるので、"),
    ((8, 8, 8), (8, 8, 8), None, "空間が 3 次元の配列は、"),
])
def test_missing_example_is_told(
    tmp_path: Path, given: tuple, target: tuple, example: Optional[str],
    reason: Optional[str]
) -> None:
    """
    受け渡しの例が入れたデータの形に合い, 合う例が無い形では, 無い理由と
    自分で組めば使えることを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    given: tuple
        入力の空間の大きさ
    target: tuple
        正解の空間の大きさ
    example: Optional[str]
        期待する例の名前
    reason: Optional[str]
        例が無いことを伝える文の初め (例があれば None)

    Returns
    ----------
    None
    """
    problem = array_problem(tmp_path, given=given, target=target)
    assert handoff(problem)["model"]["example"] == example
    texts = [item["message"] for item in inspect_data(problem)["findings"]
             if "モデルの例がありません" in item["message"]]
    assert len(texts) == (reason is not None)
    if reason is not None:
        assert reason in texts[0] and "組み立て" in texts[0]
        assert project_error(problem) is None

    # データを入れる前は形が分からないので, 例を決めない
    before = example_problem("解約の引き止め")
    for key in ("target.kind", "output"):
        before = answer(before, f"{PART}.{key}", "array")
    before = answer(before, f"{PART}.method", "scratch")
    set_value(before, "data.loader", "array_file")
    assert handoff(before)["model"]["example"] is None


def test_one_item_cannot_be_trained(tmp_path: Path) -> None:
    """
    1 件だけのデータでは, 学習用と検証用に分ける件が足りないことを伝えて,
    書き出す前に止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    problem = array_problem(tmp_path)
    for count, level in ((1, "error"), (2, "warning")):
        source = tmp_path / f"items{count}.npz"
        values = np.zeros((count, 8, 8), dtype="float32")
        np.savez(source, x=values, y=values)
        found = attach_data(problem, str(source))
        texts = [item["message"] for item in inspect_data(found)["findings"]
                 if item["level"] == level]
        assert any(f"データが {count} 件" in text for text in texts), texts
        if count == 1:
            assert any("2 件以上のデータを入れてください" in text
                       for text in texts)
            with pytest.raises(ValueError, match="検証用に分けられず"):
                make_project(found, tmp_path / "project")


def test_array_problem_is_assembly(tmp_path: Path) -> None:
    """
    数値の配列の問題が型 assembly になり, 問い, 受け渡し, テンプレートの約束,
    レシピの下書きと反映, 書き出したファイルが部品の組に合うことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解の列, タスク, 使ってよい列, 今のやり方での値は, 配列では答え
    # ようが無いので問わない
    problem = array_problem(tmp_path)
    asked = {item["id"]: item for item in questions(problem)
             if item["applies"]}
    for key in (f"{PART}.target.column", f"{PART}.task", "information.known",
                f"{PART}.evaluation.baseline"):
        assert key not in asked, key
    metrics = asked[f"{PART}.evaluation.metric"]
    assert [item["value"] for item in choices_of(problem, metrics)] == [
        "rmse", "mae", "loss", "other"
    ]
    assert describe(problem)
    assert [item for item in check(problem) if item["level"] == "error"] == []

    # 型と受け渡し (監視は, 単位の違うチャンネルが釣り合う標準化した loss)
    assert skeleton_type(problem) == "assembly"
    assert project_error(problem) is None
    stages = handoff(problem)
    assert stages["assembly"] == {"output_part": "array",
                                  "method_part": "scratch",
                                  "shape": "array", "width": "channels"}
    assert stages["model"]["example"] == "field_to_field_2d"
    assert stages["training"] == {
        **stages["training"], "metric": "rmse", "monitor": "valid/loss",
        "mode": "min", "target_kind": "array"
    }
    assert stages["data"]["content_kind"] == "array"
    assert stages["data"]["target"] == "target"
    assert stages["data"]["drop"] == []

    # テンプレートの約束 (名前を問わない入力 1 つと, 入力の大きさにそろわない出力)
    contract = model_contract(problem)
    assert contract is not None
    assert (contract["frame"], contract["form"], contract["procedure"],
            contract["decoding"]) == ("items", "array", None, None)
    assert [item["name"] for item in contract["inputs"]] == [None]
    assert contract["outputs"][0]["aligned"] is False
    spec = {"inputs": {"field": {"shape": [2, 1, 16, 16]}},
            "outputs": {"y": "resize"}}
    assert check_model_contract(problem, spec) == []

    # レシピの下書き (入力は標準化し, 正解は元の単位のままそろえる. 件の
    # 名前に使うファイルの場所は落とさない)
    start = recipe_from(problem)
    recipe = start["recipe"]
    assert (recipe["task"], recipe["target"]) == ("regression", "target")
    assert recipe["item_steps"] == [{"op": "standardize_array"}]
    assert recipe["target_steps"] == [{"op": "align_array"}]
    assert recipe["split"]["method"] == "random" and recipe["steps"] == []
    assert any("グループごと" in note for note in start["notes"])

    # レシピの反映 (そろえる手順か検証用の分割が無ければ注意, 正解の列か
    # タスクが違えば直すところ)
    assert apply_recipe(problem, recipe)["conflicts"] == []
    for change in ({"target_steps": []}, {"split": {"method": "none"}}):
        found = apply_recipe(problem, {**recipe, **change})["conflicts"]
        assert [item["level"] for item in found] == ["warning"], change
    found = apply_recipe(
        problem, {**recipe, "target": "y", "task": "none"}
    )["conflicts"]
    assert [item["level"] for item in found] == ["error", "error"]


@pytest.mark.parametrize(("metric", "loss"), [
    ("rmse", "mse"), ("mae", "l1"), ("loss", "mse"),
])
def test_array_project_files(tmp_path: Path, metric: str, loss: str) -> None:
    """
    書き出したファイルの監視, loss の既定, 案内が, 選んだ指標に合うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    metric: str
        最良を選ぶ指標
    loss: str
        学習の loss の既定 (MAE で選ぶなら L1, 他は MSE)

    Returns
    ----------
    None
    """
    problem = array_problem(tmp_path, metric)
    project = tmp_path / "project"
    make_project(problem, project)
    config = yaml.safe_load((project / "configs/default/train.yaml")
                            .read_text(encoding="utf-8"))
    assert config["trainer"]["monitor"] == "valid/loss"
    assert config["trainer"]["mode"] == "min"
    assert config["output"] == {"loss": None}
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "出力の部品「数値の配列」(`array`)" in readme
    for name in ("field_to_field_1d", "field_to_field_2d", "align_array",
                 "standardize_array", "array_values", "target_shape"):
        assert f"`{name}`" in readme, name
    assert "1 件に 1 つの値から場を出す" in readme
    assert "は 正解" not in readme
    script = (project / "train.py").read_text(encoding="utf-8")
    assert 'OUTPUT_PART = "array"' in script
    assert f'DEFAULT_LOSS = "{loss}"' in script
    judged = "mae" if metric == "mae" else "rmse"
    assert f'TRIVIAL_METRIC = "{judged}"' in script
    compile(script, "train.py", "exec")


def test_array_part_takes_only_arrays(tmp_path: Path) -> None:
    """
    数値の配列の部品が受けるのは, 数値の配列の入力と予測する役割だけである
    ことを確かめる関数 (画像から位置ごとの値を出す課題は, まだ書き出さない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert ASSEMBLY_OUTPUTS["数値の配列"]["inputs"] == ("array",)
    problem = array_problem(tmp_path)
    set_value(problem, "data.loader", "image_folder")
    message = project_error(problem)
    assert message is not None and "数値の配列" in message
    set_value(problem, "data.loader", "array_folder")
    assert project_error(problem) is None


def test_line_data_follows_target_kind(tmp_path: Path) -> None:
    """
    1 件が 1 次元の配列のファイルは表と同じ 2 次元の配列なので, 正解の種類
    を数値の配列と答えていれば配列として読み, 答えていなければ表として読む
    ことと, 表として読んだ後に答えたら, 入れ直し方を伝えることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    pytest.importorskip("ml_eda")
    source = write_fields(tmp_path / "line.npz", (8,), (8,))
    base = example_problem("解約の引き止め")
    table = attach_data(base, str(source))
    assert table["data"]["loader"] == "npy"
    late = table
    for key in ("target.kind", "output"):
        late = answer(late, f"{PART}.{key}", "array")
    late = answer(late, f"{PART}.method", "scratch")
    message = project_error(late)
    assert message is not None and "データを入れ直すと" in message
    again = attach_data(late, str(source))
    assert again["data"]["loader"] == "array_file"

    # 配列として読めないファイルは, 答えに関わらず元の推定のまま
    sheet = tmp_path / "sheet.csv"
    sheet.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    assert attach_data(late, str(sheet))["data"]["loader"] == "csv"


def test_array_data_suggestions(tmp_path: Path) -> None:
    """
    数値の配列のデータから, 正解の列の候補を出さず, 正解の配列が無いことと
    似た件があるかもしれないことを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    np = pytest.importorskip("numpy")
    problem = array_problem(tmp_path)
    found = inspect_data(problem)
    assert f"{PART}.target.column" not in {
        item["id"] for item in found["suggestions"]
    }

    # 入力の配列だけのファイルは, 正解の配列が無いと伝える
    alone = tmp_path / "alone.npz"
    np.savez(alone, x=np.zeros((8, 4, 4), dtype="float32"))
    texts = [item["message"] for item in inspect_data(
        attach_data(problem, str(alone))
    )["findings"]]
    assert any("正解の配列がありません" in text for text in texts)

    # 同じ計算の番号らしい列があれば, 似た件の分け方を伝える
    grouped = tmp_path / "grouped.npz"
    values = np.random.default_rng(0).standard_normal((8, 4, 4))
    np.savez(grouped, x=values, y=values, case=np.arange(8) // 2)
    texts = [item["message"] for item in inspect_data(
        attach_data(problem, str(grouped))
    )["findings"]]
    assert any("選べる列: case" in text for text in texts)
    assert not any("正解の配列がありません" in text for text in texts)


def test_array_script_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き出したスクリプトの, 正解の読み方, チャンネルごとの標準化, loss,
    元の単位の誤差, 1 バッチの確認を, 学習を動かさずに確かめる関数
    (ライブラリが無ければ飛ばす)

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
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    make_project(array_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "array_state_train")

    # 正解の配列をそろえていないデータセットと, 説明と形の合わない正解は
    # 直し方の文で止める
    y = torch.stack([300 + 20 * torch.randn(6, 4, 4),
                     torch.full((6, 4, 4), 0.5)], dim=1)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: {"target_kind": None})
    with pytest.raises(ValueError, match="align_array"):
        array_state(torch, script, y)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 4, 4], [2, 8, 8]))
    with pytest.raises(ValueError, match="1 件の正解の形"):
        array_state(torch, script, y)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 4, 4], [2, 4, 4]))
    state = array_state(torch, script, y, channels=["温度", "圧力"])

    # 標準化はチャンネルごと. 値の変わらないチャンネルは 0 で割らない
    target, = script.train_target(y, state)
    assert float(target[:, 0].mean()) == pytest.approx(0, abs=1e-5)
    assert float(target[:, 0].std()) == pytest.approx(1, abs=1e-5)
    assert torch.equal(target[:, 1], torch.zeros(6, 4, 4))
    assert torch.allclose(script.decode(target, state), y, atol=1e-3)

    # loss は標準化した単位, 記録する mse は元の単位
    state["loss"] = "mse"
    values = script.batch_values(target + 0.5, (target,), state)
    assert float(values["loss"]) == pytest.approx(0.25, abs=1e-5)
    scale = state["scale"].tolist()
    assert float(values["mse"]) == pytest.approx(
        0.25 * (scale[0] ** 2 + 1) / 2, rel=1e-4
    )
    state["loss"] = "l1"
    values = script.batch_values(target + 0.5, (target,), state)
    assert float(values["loss"]) == pytest.approx(0.5, abs=1e-5)

    # 1 バッチの確認: 出力が正解と同じ形か (違えばその軸を伝える) と, loss
    # の選択
    x = torch.zeros(2, 1, 4, 4)
    problem, found = script.check_output(torch.zeros(2, 2, 4, 8), x, None, {},
                                         state)
    assert "[2, 2, 4, 8]" in problem and "8" in problem and found == {}
    good = torch.zeros(2, 2, 4, 4)
    problem, found = script.check_output(good, x, None,
                                         {"output": {"loss": "huber"}}, state)
    assert "mse か l1" in problem and found == {}
    for cfg, loss in (({}, "mse"), ({"output": {"loss": None}}, "mse"),
                      ({"output": {"loss": "l1"}}, "l1")):
        assert script.check_output(good, x, None, cfg, state) == (
            None, {"loss": loss}
        )
    assert script.bundle_options(state) == {
        "form": "array", "target_scale": {
            "center": state["center"].tolist(), "scale": scale
        }
    }


def test_array_script_rivals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き出したスクリプトの, 学習しない相手, 件ごとの値, 判定の表の指標の
    無い行, 1 件ごとの誤差の表を, 学習を動かさずに確かめる関数
    (ライブラリが無ければ飛ばす)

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
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    pandas = pytest.importorskip("pandas")
    make_project(array_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "array_rivals_train")

    # 入力が正解と同じ形なら, 位置ごとの平均と, 元の単位に戻した入力
    x = torch.tensor([[[-1.0, 1.0]], [[0.0, 2.0]]])
    y = torch.tensor([[[10.0, 20.0]], [[14.0, 0.0]]])
    scale = {"center": [10.0], "scale": [2.0]}
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 2], [1, 2], scale))
    state = array_state(torch, script, y)
    names = [item["name"] for item in script.rivals(state)]
    assert names == [MEAN_RIVAL, FLAT_RIVAL, INPUT_RIVAL]
    frame = pandas.DataFrame({"path": ["x[4]", "x[7]"]})
    dataset = SimpleNamespace(
        tensors=lambda split: (x, y), frames={"test": frame},
        info={"arrays": {"target": {"channels": ["y"]}}}
    )
    mean, flat, same = [item["caller"].predictions(dataset, "test")
                        for item in script.rivals(state)]
    assert mean.tolist() == [[[12.0, 10.0]], [[12.0, 10.0]]]
    assert flat.tolist() == [[[11.0, 11.0]], [[11.0, 11.0]]]
    assert same.tolist() == [[[8.0, 12.0]], [[10.0, 14.0]]]

    # 空間の大きさが違えば線形の補間 (升の中心どうしをつなぎ, 端の値を
    # 引き延ばす), チャンネルの数も違えば平均だけ
    fine = y.repeat_interleave(2, dim=2)
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 2], [1, 4], scale))
    found = script.rivals(array_state(torch, script, fine))
    assert [item["name"] for item in found] == [MEAN_RIVAL, FLAT_RIVAL,
                                                LINEAR_RIVAL]
    line = found[-1]["caller"].predictions(dataset, "test")
    assert line[0].tolist() == [[8.0, 9.0, 11.0, 12.0]]
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([3, 2], [1, 2], scale))
    names = [item["name"]
             for item in script.rivals(array_state(torch, script, y))]
    assert names == [MEAN_RIVAL, FLAT_RIVAL]

    # 位置が 1 つなら, 2 つの平均は同じなので片方だけ
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([3, 1], [1, 1], scale))
    names = [item["name"] for item
             in script.rivals(array_state(torch, script, y[:, :, :1]))]
    assert names == [MEAN_RIVAL]

    # チャンネルが 9 つ以上なら, 全てをまとめて 1 つの列に数える
    many = [f"y{number}" for number in range(9)]
    wide = SimpleNamespace(info={"arrays": {"target": {"channels": many}}})
    assert script.column_names(wide, 1) == ["全てのチャンネル"]
    assert script.column_names(wide, 9) == many

    # RMSE は 1 件ごとの二乗誤差を平均した後で平方根にする. 正解が全て 0
    # の件は相対 L2 誤差を数えない
    guess = y + torch.tensor([[[1.0, 1.0]], [[3.0, 3.0]]])
    top, bottom = script.item_values(guess, y, "rmse", state)
    assert top.tolist() == [[1.0], [9.0]]
    assert script.metric_value(top, bottom, "rmse") == pytest.approx(5 ** 0.5)
    top, bottom = script.item_values(guess, y, "mae", state)
    assert script.metric_value(top, bottom, "mae") == pytest.approx(2.0)
    zero = torch.zeros_like(y)
    _, bottom = script.item_values(guess, zero, "relative_l2", state)
    assert bottom.tolist() == [[0.0], [0.0]]

    # 判定の表の指標の無い行は件で数え, 相手は誤差の小さい順. 1 件ごとの
    # 誤差の表は大きい順
    model = SimpleNamespace(predictions=lambda data, split: guess)
    rows = script.plain_rows(model, dataset, "test", state, [])
    assert [(row["trivial_name"], row["better_rows"], row["worse_rows"],
             row["unit"], row["trivial_kind"]) for row in rows] == [
        (MEAN_RIVAL, 2, 0, "item", "constant"),
        (FLAT_RIVAL, 2, 0, "item", "constant"),
        (INPUT_RIVAL, 2, 0, "item", "constant"),
    ]
    assert all("column" not in row for row in rows)
    near = SimpleNamespace(**{
        **vars(dataset), "tensors": lambda split: ((y - 10) / 2 + 1, y)
    })
    rows = script.plain_rows(model, near, "test", state, [])
    assert [row["trivial_name"] for row in rows] == [INPUT_RIVAL, MEAN_RIVAL,
                                                     FLAT_RIVAL]
    script.save_tables(fake_experiment(tmp_path / "run"), dataset, "test",
                       model, state)
    items = read_items(tmp_path / "run", "test")
    assert [item["file_name"] for item in items] == ["x[7]", "x[4]"]
    assert list(items[0]) == ["file_name", "rmse", "mae", "relative_l2",
                              "mean_rmse", "flat_rmse", "input_rmse"]
    assert float(items[0]["rmse"]) == pytest.approx(3.0)
    for key, gaps in (("mean_rmse", (2, 10)), ("flat_rmse", (3, 11)),
                      ("input_rmse", (4, 14))):
        assert float(items[0][key]) == pytest.approx(
            (sum(gap ** 2 for gap in gaps) / 2) ** 0.5
        ), key
    assert all(evaluation_column_name("items", key) for key in items[0])
    assert evaluation_kind("items_test") == "items"
    assert EVALUATION_TITLES["items"] == "1 件ごとの誤差"


def test_channels_are_judged_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture
) -> None:
    """
    書き出したスクリプトの, 単位の違うチャンネルの扱い (チャンネルごとの
    1 件ごとの誤差と並び, train.log の値, 予測する必要の無いチャンネル) を,
    学習を動かさずに確かめる関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    caplog: pytest.LogCaptureFixture
        pytest が用意する記録の読み取り

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    pandas = pytest.importorskip("pandas")
    make_project(array_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "array_channels_train")

    # 温度 (単位が大きい), 流速 (小さい), 全ての件で同じ値の圧力, 入力と
    # 同じ値の濃度. 入力は, 倍精度で標準化してから float32 で保存した値
    given = {"center": [300.0, 0.0, 273.15, 0.3],
             "scale": [20.0, 0.01, 1.0, 0.1]}
    center, scale = (
        torch.tensor(given[name], dtype=torch.float64).reshape(1, 4, 1, 1)
        for name in ("center", "scale")
    )
    noise = torch.randn(6, 4, 4, 4, generator=torch.manual_seed(0)).double()
    noise[:, 2] = 0
    y = (center + scale * noise).float()
    x = ((y.double() - center) / scale).float()
    x[:, :3] = x[:, :3].flip(0) + 1
    names = ["温度", "流速", "圧力", "濃度"]
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([4, 4, 4], [4, 4, 4], given))
    state = array_state(torch, script, y, channels=names)
    frame = pandas.DataFrame({"path": [f"x[{n}]" for n in range(6)]})
    dataset = SimpleNamespace(
        tensors=lambda split: (x, y), frames={"test": frame},
        info={"arrays": {"target": {"channels": names}}}
    )
    same = "全ての件で同じ値なので、予測する必要がなく、判定には使っていません。"
    copied = "入力と同じ値なので、予測する必要がなく、判定には使っていません。"
    assert script.needless_channels(dataset, "test", state) == {
        "圧力": same, "濃度": copied
    }

    # 入力の標準化を戻すと, 丸めの分だけ正解とずれる (それでも同じとみなす)
    back = script.rivals(state)[-1]["caller"].predictions(dataset, "test")
    assert 0 < float((back - y)[:, 3].abs().max()) < 1e-6

    # モデルは, 温度を 0 番の件で, 流速を 1 番の件で大きく外す. 圧力の外れは
    # 並びに入れない
    guess = y + 0.01 * state["scale"].reshape(1, 4, 1, 1)
    guess[0, 0] += 10
    guess[1, 1] += 0.02
    guess[2, 2] += 100
    model = SimpleNamespace(predictions=lambda data, split: guess)
    script.save_tables(fake_experiment(tmp_path / "run"), dataset, "test",
                       model, state)
    items = read_items(tmp_path / "run", "test")
    assert list(items[0]) == [
        "file_name", "scaled_rmse", "rmse", "mae", "relative_l2",
        "mean_rmse", "flat_rmse", "input_rmse", *[f"rmse:{n}" for n in names]
    ]
    assert [item["file_name"] for item in items[:2]] == ["x[1]", "x[0]"]
    assert float(items[0]["rmse:流速"]) == pytest.approx(0.0201, rel=1e-2)
    ratio = [float(item["scaled_rmse"]) for item in items]
    assert ratio == sorted(ratio, reverse=True) and ratio[2] < 0.02
    assert evaluation_column_name("items", "rmse:流速") == "流速 の RMSE"
    assert all(evaluation_column_name("items", key) for key in items[0])
    assert evaluation_column_name("items", "rmse:") is None
    assert evaluation_column_name("trivial", "rmse:流速") is None

    # 判定の表の印と説明と文. 参考の指標の行には印を付けない
    experiment = SimpleNamespace(run_dir=str(tmp_path / "run"),
                                 logger=logging.getLogger("assembly"))
    script.save_verdict(model, dataset, experiment, state, [])
    table = json.loads((tmp_path / "run/evaluations/trivial_test.json")
                       .read_text(encoding="utf-8"))
    assert {(row["column"], row["reason"]) for row in table["rows"]} == {
        ("温度", None), ("流速", None), ("圧力", same), ("濃度", copied),
        ("全てのチャンネル", None)
    }
    assert f"圧力 は、{same}" in table["description"]
    verdict = read_verdict(tmp_path / "run")
    assert verdict.text is not None and f"濃度 は、{copied}" in verdict.text
    assert [item.column for item in verdict.columns] == ["温度", "流速"]
    assert evaluation_column_name("trivial", "reason") is not None
    reference, = script.reference_metrics(state)
    assert "温度" in reference["note"] and "0 から大きく離れて" in (
        reference["note"]
    )

    # train.log は, 単位の違うチャンネルを混ぜずに 1 つずつ
    with caplog.at_level("INFO"):
        script.evaluate_test(model, dataset, experiment, state)
    lines = [line for line in caplog.messages if "RMSE" in line]
    assert [line.split(":")[0] for line in lines] == [
        f"テスト用の RMSE ({name})" for name in names
    ]
    assert float(lines[1].split(": ")[1]) == pytest.approx(0.0082, rel=1e-2)

    # 全てのチャンネルがそうなら, 判定するチャンネルが無くなるので外さない
    both = SimpleNamespace(**{
        **vars(dataset), "tensors": lambda split: (x[:, 2:], y[:, 2:])
    })
    monkeypatch.setattr(
        script, "model_inputs", lambda path: described(
            [2, 4, 4], [2, 4, 4],
            {key: value[2:] for key, value in given.items()}
        )
    )
    last = array_state(torch, script, y[:, 2:], channels=names[2:])
    assert script.needless_channels(both, "test", last) == {}


def test_many_channels_are_counted_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture
) -> None:
    """
    チャンネルが 9 つ以上なら, 判定も 1 件ごとの誤差もチャンネルで分けず,
    train.log にまとめた値だと書くことを確かめる関数 (ライブラリが無ければ
    飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    caplog: pytest.LogCaptureFixture
        pytest が用意する記録の読み取り

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    pandas = pytest.importorskip("pandas")
    make_project(array_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "array_many_train")
    y = torch.randn(3, 9, 4, generator=torch.manual_seed(0))
    y[:, 8] = 1.0
    names = [f"y{number}" for number in range(9)]
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([1, 4], [9, 4]))
    state = array_state(torch, script, y, channels=names)
    dataset = SimpleNamespace(
        tensors=lambda split: (y[:, :1], y),
        frames={"test": pandas.DataFrame()},
        info={"arrays": {"target": {"channels": names}}}
    )
    model = SimpleNamespace(predictions=lambda data, split: y + 1)
    assert script.item_values(y + 1, y, "rmse", state)[0].shape == (3, 1)
    assert script.needless_channels(dataset, "test", state) == {}
    rows = script.metric_rows(model, dataset, "test", state, [])
    assert {row["column"] for row in rows} == {"全てのチャンネル"}
    assert all("column" not in row for row
               in script.plain_rows(model, dataset, "test", state, []))
    experiment = fake_experiment(tmp_path / "run")
    script.save_tables(experiment, dataset, "test", model, state)
    items = read_items(tmp_path / "run", "test")
    assert "scaled_rmse" not in items[0]
    assert not any(key.startswith("rmse:") for key in items[0])
    with caplog.at_level("INFO"):
        script.evaluate_test(model, dataset, experiment, state)
    assert ("テスト用の RMSE (全てのチャンネルをまとめた値): 1"
            in caplog.messages)


def test_model_without_learning_is_not_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    位置で平均が変わらない場で, 全ての位置で同じ値を返すだけのモデルが,
    学習用の件の雑音が乗った位置ごとの平均に勝っても, 緑にならないことを
    確かめる関数 (ライブラリが無ければ飛ばす)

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
    for name in TRAINING:
        pytest.importorskip(name)
    torch = pytest.importorskip("torch")
    make_project(array_problem(tmp_path), tmp_path / "project")
    script = load_script(tmp_path / "project", "array_blank_train")
    fields = 5 * torch.randn(80, 1, 8, 8, generator=torch.manual_seed(0))
    monkeypatch.setattr(script, "model_inputs",
                        lambda path: described([2, 8, 8], [1, 8, 8]))
    state = array_state(torch, script, fields[:40])
    dataset = SimpleNamespace(
        tensors=lambda split: (fields[40:], fields[40:]),
        frames={"test": None}, info={"arrays": {"target": {
            "channels": ["y"]
        }}}
    )
    level = float(state["center"][0]) + 0.01
    model = SimpleNamespace(predictions=lambda data, split: torch.full_like(
        fields[40:], level
    ))
    rows = [*script.plain_rows(model, dataset, "test", state, []),
            *script.metric_rows(model, dataset, "test", state, [])]
    kept = [row for row in rows if row["trivial_name"] != FLAT_RIVAL]
    found = [verdict_of([Evaluation(
        name="trivial_test", split="test", kind="table", rows=table,
        total_rows=len(table)
    )]).level for table in (kept, rows)]
    assert found[0] == "good" and found[1] != "good"


def read_items(run: Path, split: str) -> list[dict]:
    """
    1 件ごとの誤差の表の行を読む関数

    Parameters
    ----------
    run: Path
        評価の表を書いたディレクトリ
    split: str
        分割の名前

    Returns
    ----------
    items: list[dict]
        evaluations/items_<分割>.csv の行 (値は文字)
    """
    with (run / f"evaluations/items_{split}.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        items = list(csv.DictReader(file))

    return items


def train_fields(root: Path, problem: dict, example: str) -> tuple:
    """
    数値の配列の問題を, データセットの書き出し, モデルの定義, 2 エポックの
    学習まで通す関数

    Parameters
    ----------
    root: Path
        プロジェクトを置く場所
    problem: dict
        データを入れた問題の設定
    example: str
        形から決まるはずの例の名前

    Returns
    ----------
    found: tuple
        データセットの場所と, 実験のディレクトリ
    """
    eda = pytest.importorskip("ml_eda")
    modelcontrol = pytest.importorskip("ml_modelcontrol")

    # 問題の設定とデータの分析の段階
    project = root / "project"
    make_project(problem, project)
    start = recipe_from(problem)
    start["recipe"]["split"].update(valid=0.2, test=0.2)
    load = start["load"]
    data = eda.load_data(load["path"], loader=load["loader"],
                         **(load["options"] or {}))
    place = Path(record_project(problem, project)["project"]["dataset"])
    eda.export_dataset(data, start["recipe"], place)

    # モデルの作成・選定の段階: 形から決めた例を, 形に合わせる
    assert handoff(problem)["model"]["example"] == example
    found = array_model_example(eda.model_inputs(place))
    assert found is not None and found["example"] == example
    spec = modelcontrol.adapt_example(example, modelcontrol.array_values(
        example, found["input_shape"], found["target_shape"]
    ))
    (project / "models").mkdir(parents=True, exist_ok=True)
    modelcontrol.dump_spec(spec, project / "models/model.yaml")
    assert check_model_contract(problem, spec) == []

    # 学習・評価の段階
    done = run_train(project)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    run = next((project / "outputs").glob("*/*/*/train.log")).parent

    return place, run


@pytest.mark.parametrize("case", TRAINED_CASES)
def test_array_trains(tmp_path: Path, case: str) -> None:
    """
    合成の場で同梱の例を 2 エポック学習し, 判定の表, 判定の文, 1 件ごとの
    誤差の表, 推論パッケージまで通し, 推論の誤差が学習のスクリプトの値と
    同じことを確かめる関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        TRAINED_CASES の名前 (同じ大きさ, 単位の違う 2 チャンネル, 正解が
        入力より細かい, 空間が 1 次元)

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    eda = pytest.importorskip("ml_eda")
    inference = pytest.importorskip("ml_inference")
    np = pytest.importorskip("numpy")
    given, target, units, last, metric, rivals, example = TRAINED_CASES[case]

    # 判定の行は件で数え, 2〜8 チャンネルならチャンネルごと. 相対 L2 誤差は
    # 参考の行
    problem = array_problem(tmp_path, metric, given=given, target=target,
                            units=units, last=last)
    place, run = train_fields(tmp_path, problem, example)
    table = json.loads((run / "evaluations/trivial_test.json")
                       .read_text(encoding="utf-8"))
    rows = table["rows"]
    assert "チャンネルごとに比べた結果です" in table["description"]
    judged = "mae" if metric == "mae" else "rmse"
    names = ["y"] if len(units) == 1 else ["y0", "y1"]
    measured = [row for row in rows if row.get("metric") == judged]
    assert {row["trivial_name"] for row in rows} == rivals
    assert {(row["column"], row["trivial_name"]) for row in measured} == {
        (name, rival) for name in names for rival in rivals
    }
    assert {row["unit"] for row in rows} == {"item"}
    assert {row.get("metric") for row in rows} == {None, judged,
                                                  "relative_l2"}

    # 相手の平均は学習用の件だけから (テスト用の件を混ぜると, 相手が強く
    # なりすぎる)
    dataset = eda.load_dataset(place)
    known, answers = [dataset.tensors(split)[1].double()
                      for split in ("train", "test")]
    axes = (0, *range(2, known.dim()))
    flat = known.mean(dim=axes, keepdim=True)[0]
    for rival, average in ((MEAN_RIVAL, known.mean(dim=0)),
                           (FLAT_RIVAL, flat)):
        gaps = answers - average
        for index, name in enumerate(names):
            gap = gaps[:, index]
            expected = (gap.abs().mean() if judged == "mae"
                        else gap.pow(2).mean().sqrt())
            value = next(row["trivial_value"] for row in measured
                         if (row["column"], row["trivial_name"])
                         == (name, rival))
            assert value == pytest.approx(float(expected), rel=1e-5)

    # 判定の文 (30 件に満たないので, 件の数で比べる. チャンネルごとの値は
    # 件が少なくても出す)
    verdict = read_verdict(run)
    assert verdict.text is not None and verdict.unit == "件"
    assert any(rival in verdict.text for rival in rivals)
    assert [column.column for column in verdict.columns] == (
        names if len(names) > 1 else []
    )
    log = (run / "train.log").read_text(encoding="utf-8")
    label = judged.upper()
    assert [f"テスト用の {label} ({name}): " in log for name in names] == (
        [len(names) > 1] * len(names)
    )

    # 1 件ごとの誤差の表は, テスト用の件が 1 行ずつ
    paths = [str(name) for name in dataset.frames["test"]["path"]]
    items = read_items(run, "test")
    assert sorted(item["file_name"] for item in items) == sorted(paths)
    assert [f"rmse:{name}" in items[0] for name in names] == (
        [len(names) > 1] * len(names)
    )

    # 推論の段階: テスト用の件を正解と一緒に渡すと, 学習と同じ誤差になる
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert bundle["output"]["form"] == "array"
    index = [int(name.split("[")[1].rstrip("]")) for name in paths]
    with np.load(tmp_path / "fields.npz") as stored:
        np.savez(tmp_path / "test.npz",
                 **{name: stored[name][index] for name in stored.files})
    metrics = inference.infer(run / "inference",
                              tmp_path / "test.npz")["truth_metric"]
    if len(units) == 1:
        measures = metrics["values"]
        assert measures[judged] == pytest.approx(measured[0]["value"],
                                                 rel=1e-4)
    else:
        for channel, name in zip(metrics["channels"], names):
            value = next(row["value"] for row in measured
                         if row["column"] == name)
            assert channel[judged] == pytest.approx(value, rel=1e-4)


def test_array_trains_on_process_output(tmp_path: Path) -> None:
    """
    正解が今ある計算の出力の課題 (計算の代わり) でも, 学習から推論まで
    通り, 何との一致を測ったかを実験と推論パッケージに残すことを確かめる
    関数 (ライブラリが無ければ飛ばす)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in TRAINING:
        pytest.importorskip(name)
    inference = pytest.importorskip("ml_inference")
    problem = array_problem(tmp_path)
    for key, value in (("source", "process"), ("process.name", "熱の計算")):
        problem = answer(problem, f"{PART}.target.{key}", value)
    _, run = train_fields(tmp_path, problem, "field_to_field_2d")
    task = yaml.safe_load((run / "task.yaml").read_text(encoding="utf-8"))
    bundle = yaml.safe_load((run / "inference/inference.yaml")
                            .read_text(encoding="utf-8"))
    assert task["output"] == "array"
    for target in (task["target"], bundle["target"]):
        assert target["kind"] == "array"
        assert target["origin"]["type"] == "process"
        assert target["origin"]["name"] == "熱の計算"
    found = inference.infer(run / "inference", tmp_path / "fields.npz")
    assert found["truth_metric"]["values"]["rmse"] > 0
