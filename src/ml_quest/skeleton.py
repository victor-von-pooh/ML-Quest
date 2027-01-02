import copy
import json
import math
from pathlib import Path
import re
from string import Template
import textwrap
from typing import Any, Optional, Union

import yaml

from ml_quest.anomaly_skeleton import (
    ANOMALY_DATASET, ANOMALY_LIBRARIES, anomaly_config, anomaly_name,
    anomaly_readme, anomaly_script
)
from ml_quest.apply import decision_threshold
from ml_quest.base_model import (
    LAYER_NODE, example_params, layer_text, used_base
)
from ml_quest.block_skeleton import (
    BLOCK_LIBRARIES, BLOCK_STEPS, block_config, block_name, block_readme,
    block_script
)
from ml_quest.blocks import uses_blocks
from ml_quest.baseline_skeleton import (
    EVALUATION_PREFIX, align_code, baseline_code, baseline_note,
    baseline_reason, predict_log, python_value, reported_code,
    reported_current, reported_hint, reported_sentence, reported_value,
    untested_code
)
from ml_quest.check import (
    check, choice_label, finding, is_anomaly_part, is_column_part,
    is_demand_part, is_generate_part, is_group_part, is_items_part,
    is_finite_number, is_policy_part, is_price_part, is_rank_part,
    is_uplift_part, retired_method_message, split_errors
)
from ml_quest.data import (
    ITEMS_KINDS, TABLE_LOADERS, content_kind, copy_data, copy_images,
    dataset_info, image_files, inspect_data, inspect_key, items_message,
    label_text
)
from ml_quest.compose_role import is_composed, read_composed
from ml_quest.compose_skeleton import (
    compose_files, compose_libraries, compose_reason, compose_steps,
    write_models
)
from ml_quest.demonstrations import (
    STILL_ACTIONS, action_lines, demonstration_lines, score_lines
)
from ml_quest.evaluation_names import ORIGINAL_UNIT, REBUILT_UNIT
from ml_quest.frames import (
    ASSEMBLY_PAIRS, MISSING_PARTS, OUTPUT_PARTS, assembly_output,
    method_fits, method_limited, method_places, missing_part
)
from ml_quest.generate_skeleton import (
    FID_LIBRARIES, FID_MONITOR, GENERATE_LIBRARIES, generate_config,
    generate_readme, generate_script
)
from ml_quest.group_skeleton import (
    GROUP_DATASET, GROUP_LIBRARIES, group_config, group_name, group_readme,
    group_script
)
from ml_quest.handoff import (
    ARRAY_KIND, ARRAY_MONITOR_NOTE, BASED_METHODS, COLUMN_QUANTILES,
    LOSS_MONITORED, build_stages, column_model_example, decision_of,
    describe, export_stages, is_column_distribution, is_own, target_count
)
from ml_quest.bridge import origin_of, recipe_features, recipe_from
from ml_quest.items_skeleton import (
    ITEMS_LIBRARIES, dataset_place, items_config, items_name, items_readme,
    items_script, origin_lines
)
from ml_quest.loaders import add_train_loader
from ml_quest.materials import (
    MATERIALS_LOG, REFUSED, added_materials, image_lines, input_lines,
    material_lines, several_materials
)
from ml_quest.names import OUTPUT_NAMES, ROLE_NAMES
from ml_quest.policy_skeleton import (
    POLICY_LIBRARIES, POLICY_MODEL, policy_config, policy_copy_script,
    policy_env, policy_name, policy_readme, policy_script
)
from ml_quest.demand_skeleton import (
    DEMAND_DATASET, DEMAND_LIBRARIES, demand_config, demand_name,
    demand_readme, demand_script
)
from ml_quest.price_skeleton import (
    PRICE_DATASET, PRICE_LIBRARIES, price_config, price_name, price_readme,
    price_script
)
from ml_quest.parts import (
    chained_key, is_chained, part_index, part_name,
    part_problem, require_single
)
from ml_quest.problem import (
    DECISION_FIELDS, active_value, applies, content_kind_of, data_location,
    follows_demonstrations, get_value, questions, set_value, skips_payoff,
    upgrade_problem
)
from ml_quest.rank_skeleton import (
    RANK_DATASET, RANK_LIBRARIES, rank_config, rank_name, rank_readme,
    rank_script
)
from ml_quest.recipe_columns import material_columns
from ml_quest.table_skeleton import (
    TABLE_LIBRARIES, table_config, table_readme, table_script
)
from ml_quest.questions import (
    BY_ID, INPUT_NAMES, METHODS, METRIC_NAMES, METRIC_TITLES, METRICS,
    OUTPUTS, PART, ROLES, SPLIT_NAMES, TARGET_KINDS, TARGET_SOURCES,
    TEXT_COLUMN, TOLERANCE
)
from ml_quest.reread import stale_message
from ml_quest.support import COMPOSE_STEP
from ml_quest.terms import negate, verb_of
from ml_quest.theme import without_theme
from ml_quest.uplift_skeleton import (
    UPLIFT_DATASET, UPLIFT_LIBRARIES, uplift_config, uplift_name,
    uplift_readme, uplift_script
)
from ml_quest.verdict import spaced

# 学習のスクリプトの頭 (読み込みと, 問題の設定から決まる既定値). 答えの
# 文字はコードを壊さないように JSON の文字列か 1 行のコメントで埋め込み
HEAD = '''"""
問題の設定 (problem.yaml) から ML-Quest が書き出した学習のスクリプト

テンプレートなので, 問題に合わせて書き足す
"""
${standard_imports}from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Optional
$pandas
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_eda import $eda_names
from ml_found import (
    $found_names
)
from ml_inference import make_bundle$quantity_imports
from ml_modelcontrol import $modelcontrol_names

# このプロジェクトのディレクトリ (ML-Found のプロジェクト)
PROJECT_DIR = Path(__file__).resolve().parent

# 問題の名前と, 予測すること
PROBLEM_NAME = $name
PREDICT = $predict

# 推論パッケージの意思決定と結論の既定値 (問題の損得と制約から)
DECISION = $decision
CONCLUSION = $conclusion$process_task

# 結果の良し悪しの判定の表 (evaluations/trivial_<分割>.json) の分割の名前
TRIVIAL_SPLITS = {"test": "テスト用", "valid": "検証用"}
'''

# 列の予測のテンプレートが, データセットの配列をモデルの入力に分けて渡す所. 学習
# 済みのモデルの tokenizer で番号にした文は, 1 件の配列の 2 つの行を input_ids と
# attention_mask の 2 つの入力にする
FEED = '''

# モデルに渡す, 1 件の配列の行 (学習済みのモデルの tokenizer で番号にした文は
# 0 行目が input_ids, 1 行目が attention_mask. 他のデータセットは空で, 配列
# をそのまま 1 つの入力にする. main がデータセットから決める)
INPUT_ROWS: list[int] = []


def feed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    データセットの配列を, モデルの入力に分けて渡す関数

    Parameters
    ----------
    model: nn.Module
        モデル
    x: torch.Tensor
        データセットの配列 (件数が先頭)

    Returns
    ----------
    output: torch.Tensor
        モデルの出力
    """
    # 行を選ぶ入力が無ければ, 配列をそのまま 1 つの入力に
    if not INPUT_ROWS:
        output = model(x)
        return output

    # 行ごとに 1 つの入力 (ML-EDA の model_inputs の row の順)
    output = model(*[x[:, row] for row in INPUT_ROWS])

    return output
'''

# 入力が複素数の課題の feed に足す, モデルの出力が実数かの確認. 実数の正解に複素数
# の出力を渡すと, PyTorch の英語のエラーで止まり, 直し方が分からないため
CHECK_REAL = '''def check_real(output: torch.Tensor) -> None:
    """
    モデルの出力が, 正解と同じ実数かを確かめる関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        出力が複素数の場合
    """
    if output.is_complex():
        raise ValueError(
            "モデルの出力が複素数ですが, 出力は実数にする必要があります. "
            "README の「次にすること」の 2 でモデルを直してください (複素数"
            "の部品の後に complex.ToChannels を足し, 実部と虚部を別々の"
            "チャンネルに分けてから, 実数の層につなぐ)"
        )


'''

# 入力が複素数の課題で, feed がモデルを呼ぶ所に使う関数. 実数の層に複素数の値を
# 渡すと, PyTorch の英語のエラーで止まり, 直し方が分からないため
CALL_MODEL = Template('''\
def call_model(model: nn.Module, *given: Any, **named: Any) -> Any:
    """
    モデルを呼び, 実数の層に複素数の値が渡って計算できなければ, 直し方を伝えて
    止める関数

    Parameters
    ----------
    model: nn.Module
        モデル
    *given: Any
        順番で渡す入力
    **named: Any
        名前で渡す入力

    Returns
    ----------
    output: Any
        モデルの出力

    Raises
    ----------
    ValueError
        実数の層に複素数の値が渡った場合
    """
    try:
        output = model(*given, **named)
    except RuntimeError as error:
        # PyTorch の文には, 計算できない値の型 (ComplexFloat など) が入る
        if "complex" not in str(error).lower():
            raise
        raise ValueError(
            "モデルの実数の層に, 複素数の値がそのまま渡っています. README の"
            "「次にすること」の 2 でモデルを直してください ("
$advice
        ) from error

    return output


''')

# CALL_MODEL の文に入れる直し方の行 (1 つ目が正解が実数の課題, 2 つ目が正解も
# 複素数の課題)
COMPLEX_INPUT_ADVICE = ('''\
            "入力の dtype を complex64 に替え, 入力のすぐ後に "
            "complex.ToChannels を足し, 入力のチャンネル数を受け取っている層"
            "の in_channels を全て 2 倍にする)"''', '''\
            "複素数の部品で組んだ例 wave_to_wave_1d か wave_to_wave_2d から始"
            "めるか, 実数の層の前に complex.ToChannels を足し, その層の "
            "in_channels を 2 倍にする)"''')

# 値やクラスを当てるテンプレートで, 学習の前に 1 バッチを流す部分 (出力先を作る前)
COMPLEX_BATCH = '''\
    # 複素数の入力を受け取り, 実数を出すモデルかの確認 (出力先を作る前)
    try:
        with torch.no_grad():
            feed(build_model(spec, seed=cfg.experiment.seed).eval(),
                 $batch)
    except ValueError as error:
        print(error)
        sys.exit(1)

'''

# 学習の後の評価を 1 つずつ行い, エラーが出た評価だけをやめて推論パッケージまで
# 進む部分 (長い学習を評価の不具合で失わないため). 残りの評価だけで「上回りました」
# と言わないよう, できていない評価は実験に残し, 判定が読む
ATTEMPT = '''

# できていない評価があるときに, 次にすること
MISSING_NEXT = (
    "学習し直す前に、エラーの内容を train.log で確かめてください。"
)

# できていない評価の表 (evaluations/failed_evaluations.json) の分割と行
MISSING: dict = {"split": "test", "rows": []}

# 評価を始める前に書いておく行 (途中で止まっても, 評価がそろっていないことが
# 実験に残る. 全て終われば消す)
REST = {"name": "残りの評価",
        "reason": "評価の途中か、終わる前に止まりました。",
        "next": "どこで止まったかを train.log で確かめてください。"}


def save_missing(experiment: Experiment) -> None:
    """
    できていない評価の表を, 今の行で書き直す関数 (行が無ければ消す)

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ に書く)

    Returns
    ----------
    None
    """
    if MISSING["rows"]:
        save_evaluation(
            experiment, "failed_evaluations", MISSING["rows"],
            MISSING["split"],
            description="学習の後の評価のうち、できていないもの。1 行が 1 つの"
            "評価で、name は評価の名前、reason は理由、next は次にすること"
            "です。この表があるうちは、比べる相手を上回ったと判定しません。"
        )
        return
    path = Path(experiment.run_dir) / "evaluations/failed_evaluations.json"
    path.unlink(missing_ok=True)


def attempt(
    experiment: Experiment, name: str, evaluate: Callable, *values: Any
) -> Any:
    """
    学習の後の評価を 1 つ行い, エラーが出たら, その評価だけをやめて, でき
    なかったことを実験に残す関数

    使う人が止めたとき (Ctrl+C) は, 受け止めずに学習のスクリプトを止める.
    ディスクがいっぱいなら, できていない評価の表も書けないので, ここで止まる

    Parameters
    ----------
    experiment: Experiment
        実験 (train.log と evaluations/ に書く)
    name: str
        評価の名前 (画面と判定の文に出る)
    evaluate: Callable
        評価を行う関数
    values: Any
        評価を行う関数に渡す値

    Returns
    ----------
    found: Any
        評価を行う関数の戻り値 (エラーが出たら None)
    """
    try:
        found = evaluate(*values)
    except Exception as error:
        found = None
        experiment.logger.exception(
            f"評価「{name}」は途中でエラーが出たのでやめました"
        )
        MISSING["rows"].append({
            "name": name, "reason": f"{type(error).__name__}: {error}",
            "next": MISSING_NEXT,
        })
        save_missing(experiment)

    return found
'''

# 回帰と予測: 対数などに変えた目的変数の値を, 元の単位に戻す部分 (手順が目的の
# 列にかかるかを見る関数は後ろで足す)
REGRESSION_UNIT = '''

# 目的変数の値の単位を変える手順 (ML-EDA). 予測と正解を比べるときは, 逆の
# 順に元の単位へ戻す (推論パッケージの予測と同じ単位)
UNIT_STEPS = ("log", "standardize", "minmax")

# 目的変数にかけても値の単位が変わらない手順. ここにも UNIT_STEPS にも無い
# 手順は値を作り直すか, 値をどう変えるかが分からないので, 前の値に戻さない
# (推論パッケージと同じ決まり)
SAME_UNIT_STEPS = (
    "aggregate_rows", "fill_dates", "drop_columns", "drop_missing",
    "drop_duplicates", "normalize_text", "filter_rows", "cast", "impute",
    "clip", "one_hot", "datetime_parts", "lag", "neighbor_rows"
)


def value_steps(dataset: Dataset, name: str) -> list[tuple[dict, str]]:
    """
    正解の列の値の単位を変えたか, 値を作り直した手順を, かけた順に返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    name: str
        正解の列

    Returns
    ----------
    steps: list[tuple[dict, str]]
        手順と, その手順をかけたときの列の名前の組
    """
    # 1〜N 期先の全ての正解の列は, 先へずらす手順までは元の目的の列
    recipe, steps = dataset.recipe or {}, []
    column = name if name in (recipe.get("targets") or []) else (
        recipe.get("target") or name
    )
    for spec in recipe.get("steps") or []:
        if spec["op"] == "lead":
            column = name
        elif spec["op"] == "condition":
            if column == (spec.get("name") or spec.get("column")):
                steps.append((spec, column))
        elif spec["op"] in ("standardize", "minmax"):
            if column in ((spec.get("state") or {}).get("values") or {}):
                steps.append((spec, column))
        elif spec["op"] not in SAME_UNIT_STEPS and covers(spec, column):
            steps.append((spec, column))

    return steps


def unit_changes(dataset: Dataset, name: str) -> list[Optional[list]]:
    """
    正解の列の値の単位を変えた, 元に戻せる手順を, かけた順に返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    name: str
        正解の列

    Returns
    ----------
    changes: list[Optional[list]]
        手順ごとの, 引いた値と割った値の組 (対数は None). 前の値に戻せない
        手順があれば, その後の手順だけ
    """
    changes: list = []
    for spec, column in value_steps(dataset, name):
        if spec["op"] not in UNIT_STEPS:
            changes = []
        elif spec["op"] == "log":
            changes.append(None)
        else:
            changes.append(spec["state"]["values"][column])

    return changes


def value_unit(dataset: Dataset, name: str) -> str:
    """
    正解の列の誤差をどの単位で数えるかを返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    name: str
        正解の列

    Returns
    ----------
    unit: str
        列ごとのずれの表の value_unit (前の値に戻せない手順があれば, その
        手順の後の値で数える)
    """
    rebuilt = any(spec["op"] not in UNIT_STEPS
                  for spec, _ in value_steps(dataset, name))
    unit = "$rebuilt_unit" if rebuilt else "$original_unit"

    return unit


def undone(dataset: Dataset, name: str, values: torch.Tensor) -> torch.Tensor:
    """
    1 つの正解の列の値を, 元の単位に戻す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    name: str
        正解の列
    values: torch.Tensor
        データセットの単位の値 (予測か正解)

    Returns
    ----------
    result: torch.Tensor
        元の単位の値 (単位を変えていなければ, 渡した値のまま)
    """
    result = values
    for change in reversed(unit_changes(dataset, name)):
        if change is None:
            result = torch.expm1(result.double())
        else:
            result = result.double() * change[1] + change[0]

    return result


def restored(dataset: Dataset, values: torch.Tensor) -> torch.Tensor:
    """
    予測か正解の値を, 元の単位に戻す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    values: torch.Tensor
        データセットの単位の値 (正解の列が複数なら, 最後の次元が正解の列)

    Returns
    ----------
    result: torch.Tensor
        元の単位の値 (単位を変えていなければ, 渡した値のまま)
    """
    names = list(dataset.targets or [dataset.target])
    if not any(unit_changes(dataset, name) for name in names):
        return values
    if len(names) == 1:
        result = undone(dataset, names[0], values)
        return result
    result = torch.stack([
        undone(dataset, name, values[..., place]).double()
        for place, name in enumerate(names)
    ], dim=-1)

    return result


def true_values(dataset: Dataset, split: str) -> torch.Tensor:
    """
    分割の正解を, 元の単位で返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前

    Returns
    ----------
    result: torch.Tensor
        行の順の正解 (正解の列が複数なら, 最後の次元が正解の列)
    """
    # 単位を変えていなければ, 学習に使う値のまま
    names = list(dataset.targets or [dataset.target])
    if not any(unit_changes(dataset, name) for name in names):
        return dataset.tensors(split)[1]

    # 表の 64 ビットの値から戻し, 12 桁に丸める. 対数を戻した 12 は
    # 12.000000000000002 になり, 同じ値の行や誤差が 0 の行を数えられない.
    # 標準化を戻した 0 に残る跡は, 学習用の値の大きさで決まる
    columns = []
    for name in names:
        values, known = (undone(dataset, name, torch.tensor(
            dataset.frames[part][name].to_numpy(dtype="float64")
        )) for part in (split, "train"))
        if values.numel():
            top = max(values.abs().max(), known.abs().max() / 1000)
            top = top.clamp(min=1e-9)
            digits = 11 - int(torch.floor(torch.log10(top)))
            values = torch.round(values, decimals=digits)
        columns.append(values)
    result = columns[0] if len(names) == 1 else torch.stack(columns, dim=-1)

    return result
'''

# 回帰と予測: 目的の値を標準化して学び, 元の単位の誤差を記録
REGRESSION_STEP = '''

class Step:
    def __init__(self, scale: float):
        # 目的の値の標準化の幅を保存 (正解の列が複数なら列ごとの幅の並び)
        self.scale = scale

    def __call__(self, model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の loss と, 元の単位の誤差を求める関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: tuple
            特徴量と標準化した目的の値
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            二乗誤差 (loss) と, 元の単位の$metric_label ($key)
        """
        # 標準化した値で学び, 元の単位に直した誤差の記録 (バッチの平均で
        # 書ける指標だけ. RMSE はエポック全体の二乗誤差から求める)
        x, y = batch
        pred = feed(model, x).squeeze(-1)
        mse = nn.MSELoss()
        loss = mse(pred, y)
        scale = torch.as_tensor(self.scale, device=pred.device)
        error = (pred - y) * scale$distance
        outputs = {"loss": loss, "$key": $expression}

        return outputs


def evaluate_test(
    model: nn.Module, dataset: Dataset, experiment: Experiment,
    center: float, scale: float
) -> None:
    """
    テスト用の分割の誤差を記録する関数

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (train.log に記録する)
    center: float
        目的の値の中心 (学習用の平均)
    scale: float
        目的の値の幅 (学習用の標準偏差)

    Returns
    ----------
    None
    """
    # テスト用の分割が無い場合は通知だけ
    if "test" not in dataset.frames:
        experiment.logger.info("テスト用の分割が無いので, 評価$no_test")
        return
    model = model.cpu().eval()
    x, _ = dataset.tensors("test")
    with torch.no_grad():
        pred = feed(model, x).squeeze(-1) * scale + center
    pred, y = restored(dataset, pred), true_values(dataset, "test")
    error = pred - y$test_distance
    value = $test_expression
    experiment.logger.info(f"テスト用の$test_label: {value.item():,.4f}")$reported


def save_trivial(
    model: nn.Module, dataset: Dataset, experiment: Experiment,
    y_train: torch.Tensor, center: float, scale: float,
    current: Optional[dict] = None
) -> None:
    """
    テスト用 (無ければ検証用) の分割で, モデルの絶対誤差が比べる相手より
    小さい行と大きい行の数を, 結果の良し悪しの判定の表 (evaluations/
    trivial_<分割>.json. 1 行が 1 つの相手) に書く関数

    相手は学習用の平均値, 中央値, 最頻値 (学習用の 1 割以上を占める
    場合. 0 の多い値では 0) を常に返すモデルと, 問題の今のやり方
    (比べられる場合). 0 の多い偏った値では平均と比べると良く見えるので,
    手強い相手も並べる (ML-Dashboard は最も手強い相手で判定する)

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (evaluations/ に書く)
    y_train: torch.Tensor
        学習用の分割の目的の値
    center: float
        目的の値の中心 (学習用の平均)
    scale: float
        目的の値の幅 (学習用の標準偏差)
    current: Optional[dict] = None
        今のやり方の名前 (name), 表に書く呼び方 (label. 「今のやり方」か
        「今のやり方 (<名前>)」) と分割ごとの値 (splits). 今のやり方と比べる
        部分が返す (今のやり方の値が分からない行は欠損). 問題で答えた
        今のやり方の値と並べるなら, 名前 (name), 値 (reported), 指標
        (metric) と指標の画面の名前 (metric_name). 比べないなら, 比べ
        なかったこと (untested. save_untested が書く)

    Returns
    ----------
    None
    """
    # 相手の値は学習用の分割だけから決める (同じ値の相手は 1 つにする).
    # 対数などに変えた目的変数は, 元の単位に戻して比べる
    split = "test" if "test" in dataset.frames else "valid"
    model = model.cpu().eval()
    x, _ = dataset.tensors(split)
    with torch.no_grad():
        pred = feed(model, x).squeeze(-1) * scale + center
    pred, y = restored(dataset, pred), true_values(dataset, split)
    mean = center
    if any(unit_changes(dataset, name)
           for name in dataset.targets or [dataset.target]):
        y_train = true_values(dataset, "train")
        mean = y_train.mean(dim=0)
        mean = mean if mean.ndim else mean.item()
    # (判定の表と損の差の表の値の単位は, 列ごとのずれの表にだけ書く. その表
    # だけが欠けると, 推論の段階が単位を取り違えて比べるので, 書けなければ
    # 判定の表も書かずにやめる)
    save_target_errors(dataset, experiment, split, pred, y, mean)
    save_untested(experiment, split, current)$quantity
    error = (pred - y).abs()
    found = (current or {}).get("splits", {}).get(split)
    if error.ndim == 2:
        # 正解の列が複数なら, 相手は学習用の列ごとの平均と, 列ごとに作った
        # 今のやり方で, 行ごとの列の平均の誤差で比べる (評価の表の値は数か
        # 文字なので, 平均は「, 」でつないだ文字)
        trivial = (mean - y).abs().mean(dim=1)
        error = error.mean(dim=1)
        answer = ", ".join(f"{value:.4g}" for value in mean.tolist())
        rows = [{
            "rows": int(y.shape[0]),
            "better_rows": int((error < trivial).sum()),
            "worse_rows": int((error > trivial).sum()),
            "trivial_answer": answer,
            "trivial_name": f"常に列ごとの平均値 ({answer}) を返すモデル",
            "trivial_kind": "constant",
        }]
        known = None if found is None else found.notna().all(axis=1)
        if known is not None and bool(known.any()):
            keep = torch.tensor(known.to_numpy())
            base = torch.tensor(found[known].to_numpy(dtype="float64"))
            trivial = (base - y[keep].double()).abs().mean(dim=1)
            rows.append({
                "rows": int(keep.sum()),
                "better_rows": int((error[keep].double() < trivial).sum()),
                "worse_rows": int((error[keep].double() > trivial).sum()),
                "trivial_answer": None,
                "trivial_name": current["label"], "trivial_kind": "current",
            } | compared_part(current, split, int(keep.sum())))
        rows += regression_metric_rows(dataset, split, pred, y, y_train,
                                       mean, current)
        save_evaluation(
            experiment, f"trivial_{split}", rows, split,
            description=f"{TRIVIAL_SPLITS[split]}の分割で、モデルの絶対誤差"
            "の行ごとの列の平均が、比べる相手 (学習用の列ごとの平均値を常に"
            "返すモデルと、今のやり方) より小さい行と大きい行の数。指標の無い"
            f"行は 1 行が 1 つの相手です。{METRIC_NOTE}"
            f"{current_note(rows, current)}"
        )
        return
    known = y_train.double()
    values, counts = torch.unique(known, return_counts=True)
    rivals = [("平均値", mean), ("中央値", float(known.median()))]
    if counts.numel() and int(counts.max()) >= 0.1 * known.numel():
        rivals.append(("最頻値", float(values[counts.argmax()])))
    rows: list = []
    seen: list = []
    for label, answer in rivals:
        if any(abs(answer - value) < 1e-9 for value in seen):
            continue
        seen.append(answer)
        trivial = (answer - y).abs()
        rows.append({
            "rows": int(y.shape[0]),
            "better_rows": int((error < trivial).sum()),
            "worse_rows": int((error > trivial).sum()),
            "trivial_answer": answer,
            "trivial_name": f"常に{label} ({answer:.4g}) を返すモデル",
            "trivial_kind": "constant",
        })

    # 今のやり方は, 値が分かる行だけで数える
    if found is not None and bool(found.notna().any()):
        keep = torch.tensor(found.notna().to_numpy())
        base = torch.tensor(found[found.notna()].to_numpy(dtype="float64"))
        trivial = (base - y[keep].double()).abs()
        rows.append({
            "rows": int(keep.sum()),
            "better_rows": int((error[keep].double() < trivial).sum()),
            "worse_rows": int((error[keep].double() > trivial).sum()),
            "trivial_answer": None,
            "trivial_name": current["label"], "trivial_kind": "current",
        } | compared_part(current, split, int(keep.sum())))

    # 問題で答えた今のやり方の誤差 (別のデータで数えた値. テスト用だけ)
    reported = (current or {}).get("reported")
    if reported is not None and split == "test":
        value = (error.mean() if current["metric"] == "mae"
                 else error.pow(2).mean().sqrt())
        rows.append({
            "rows": int(y.shape[0]), "error": float(value),
            "trivial_error": float(reported),
            "error_name": current["metric_name"],
            "trivial_name": current["name"], "trivial_kind": "current",
        })
    rows += regression_metric_rows(dataset, split, pred, y, y_train,
                                   mean, current)
    label = TRIVIAL_SPLITS[split]
    save_evaluation(
        experiment, f"trivial_{split}", rows, split,
        description=f"{label}の分割で、モデルの絶対誤差が比べる相手 (学習用"
        "の平均値、中央値、最頻値を常に返すモデルと、今のやり方) より"
        "小さい行と大きい行の数。問題で答えた今のやり方の誤差はモデルの"
        "誤差 (error) と並べる。指標の無い行は 1 行が 1 つの相手です。"
        f"{METRIC_NOTE}{current_note(rows, current)}"
    )


def save_target_errors(
    dataset: Dataset, experiment: Experiment, split: str,
    pred: torch.Tensor, y: torch.Tensor, center: float
) -> None:
    """
    正解の列ごとに, モデルの元の単位の MAE と, 学習用の平均値を
    常に返すモデルの MAE を, 列ごとのずれの表 (evaluations/
    target_errors_<分割>.json. 1 行が 1 つの正解の列) に書く関数

    元の値に戻せない手順をかけた正解の列は, その手順の後の値で数える

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (正解の列の名前)
    experiment: Experiment
        実験 (evaluations/ に書く)
    split: str
        評価した分割 (test か valid)
    pred: torch.Tensor
        元の単位の予測 (形は (行の数,) か (行の数, 正解の列の数))
    y: torch.Tensor
        正解 (pred と同じ形)
    center: float
        学習用の平均 (正解の列が複数なら列ごとの平均の tensor)

    Returns
    ----------
    None
    """
    # 行が無ければ書かない (平均を求められないため)
    if y.shape[0] == 0:
        return

    # 1 列も (行の数, 1) にそろえ, 列の名前はデータセットの正解の列の順
    # (名前の数が列の数と違えば「列 1」「列 2」の順)
    pred = pred.reshape(y.shape[0], -1)
    y = y.reshape(y.shape[0], -1)
    means = torch.as_tensor(center, dtype=y.dtype).reshape(-1)
    names = list(dataset.targets)
    if len(names) != y.shape[1]:
        names = [f"列 {number + 1}" for number in range(y.shape[1])]
    units = [value_unit(dataset, name) for name in names]
    mae = (pred - y).abs().mean(dim=0)
    trivial = (means - y).abs().mean(dim=0)
    rows = [
        {"column": name, "mae": float(mae[index]),
         "trivial_mae": float(trivial[index]), "rows": int(y.shape[0]),
         "value_unit": units[index]}
        for index, name in enumerate(names)
    ]
    save_evaluation(
        experiment, f"target_errors_{split}", rows, split,
        better={"mae": "lower", "trivial_mae": "lower"},
        description=f"{TRIVIAL_SPLITS[split]}の分割で、モデルの MAE"
        f" (mae) を正解の列ごとに{'か'.join(dict.fromkeys(units))}で"
        "数えた値。学習用の平均値を常に返すモデルの MAE (trivial_mae) と"
        "並べる。1 行が 1 つの正解の列。"
    )
$baseline
'''

# 列の予測の共通: 問題の設定で選んだ指標で, 正解の列ごとに比べる相手と比べた行を
# 作る関数. スクリプトの先頭の定数は training_script が書く
METRIC_COMMON = '''

def compared_part(current: dict, split: str, rows: int) -> dict:
    """
    今のやり方と比べた行が分割の全ての行でないときに, 評価の表の行に足す
    列を返す関数

    Parameters
    ----------
    current: dict
        save_trivial の current
    split: str
        評価した分割 (test か valid)
    rows: int
        比べた行の数

    Returns
    ----------
    part: dict
        分割の行の数 (split_rows) と, 比べない行がどんな行かの文
        (left_out). 全ての行と比べれば空
    """
    total = len(current["splits"][split])
    left = (current.get("left_out") or {}).get(split)
    part = {} if rows == total else {"split_rows": total, "left_out": left}

    return part


def current_note(rows: list, current: "Optional[dict]") -> str:
    """
    今のやり方と比べた行のある評価の表で, 説明の後ろに足す文を返す関数

    Parameters
    ----------
    rows: list
        評価の表の行
    current: Optional[dict]
        save_trivial の current (足す文があれば note に持つ)

    Returns
    ----------
    note: str
        今のやり方の行があれば note の文. 無ければ空
    """
    compared = any(row.get("trivial_kind") == "current" for row in rows)
    note = (current or {}).get("note", "") if compared else ""

    return note


def save_untested(
    experiment: "Experiment", split: str, current: "Optional[dict]"
) -> None:
    """
    今のやり方と比べなかったことを, 判定の表と同じ分割の評価
    (evaluations/current_untested.json. 1 行) に書く関数

    ML-Quest の判定が読み, 何と比べたかと, 問題の設定で答えた比べる相手
    とは比べていないことを判定の文に足す

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ に書く)
    split: str
        判定の表の分割 (test か valid)
    current: Optional[dict]
        save_trivial の current. 比べなかったときだけ untested (問題の
        設定で答えた比べる相手の名前 name, 答えると比べられる問い question,
        理由 reason. 学習のときに比べられないと分かったなら, 次にすること
        next も) を持つ

    Returns
    ----------
    None
    """
    untested = (current or {}).get("untested")
    if untested is None:
        return
    save_evaluation(
        experiment, "current_untested", [untested], split,
        description="今のやり方と比べなかったこと。name は問題の設定で答えた"
        "比べる相手、question は答えると比べられる問い、reason は理由、next "
        "は次にすることです。"
    )


def column_names(dataset: Dataset, count: int) -> list[str]:
    """
    正解の列の名前を, モデルの出力の列の順に返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    count: int
        正解の列の数

    Returns
    ----------
    names: list[str]
        データセットの正解の列の順の名前. 名前の数が列の数と違えば
        「列 1」「列 2」の順
    """
    # 正解の列が 1 つなら target, 複数なら targets
    names = list(dataset.targets or [dataset.target])
    if len(names) != count:
        names = [f"列 {number + 1}" for number in range(count)]

    return names


def metric_value(values: torch.Tensor) -> float:
    """
    行ごとの指標の値から, 問題の設定で選んだ指標の値を求める関数

    Parameters
    ----------
    values: torch.Tensor
        行ごとの値 (絶対誤差, 二乗誤差, -log p か, 当たりなら 1)

    Returns
    ----------
    value: float
        平均 (RMSE は二乗誤差の平均の平方根)
    """
    # RMSE だけ平方根
    mean = values.double().mean()
    value = float(mean.sqrt() if TRIVIAL_METRIC == "rmse" else mean)

    return value


def metric_row(
    model_rows: torch.Tensor, rival_rows: torch.Tensor, column: str,
    rival: str, kind: str
) -> dict:
    """
    モデルと比べる相手の行ごとの値から, 評価の表の 1 行 (正解の列 ×
    比べる相手) を作る関数

    Parameters
    ----------
    model_rows: torch.Tensor
        モデルの行ごとの値 (絶対誤差, 二乗誤差, -log p か, 当たりなら 1)
    rival_rows: torch.Tensor
        比べる相手の行ごとの値 (model_rows と同じ行)
    column: str
        正解の列の名前
    rival: str
        比べる相手の名前
    kind: str
        比べる相手の種類 (constant, current, before, head)

    Returns
    ----------
    row: dict
        指標, 列, モデルと相手の値, 行ごとの差 (モデル - 相手) の平均と
        標準偏差 (1 行なら None), 行の数, 相手の名前と種類
    """
    # 行ごとの差はモデル - 相手
    diff = model_rows.double() - rival_rows.double()
    row = {
        "metric": TRIVIAL_METRIC, "metric_name": TRIVIAL_METRIC_NAME,
        "column": column, "value": metric_value(model_rows),
        "trivial_value": metric_value(rival_rows),
        "diff_mean": float(diff.mean()),
        "diff_sd": float(diff.std()) if diff.numel() > 1 else None,
        "rows": int(diff.numel()), "trivial_name": rival,
        "trivial_kind": kind,
    }

    return row


def reported_row(
    model_rows: torch.Tensor, reported: float, column: str, rival: str
) -> dict:
    """
    問題で答えた今のやり方の値 (別のデータで数えた値) と比べる, 評価の表の
    1 行を作る関数

    Parameters
    ----------
    model_rows: torch.Tensor
        モデルの行ごとの値
    reported: float
        問題で答えた今のやり方の値
    column: str
        正解の列の名前
    rival: str
        比べる相手の名前

    Returns
    ----------
    row: dict
        metric_row と同じ列 (相手の種類は今のやり方の current). 行ごとの
        差は求められないので None
    """
    # 同じ行の相手の値が無いので, 差の平均と標準偏差は None
    row = {
        "metric": TRIVIAL_METRIC, "metric_name": TRIVIAL_METRIC_NAME,
        "column": column, "value": metric_value(model_rows),
        "trivial_value": float(reported), "diff_mean": None,
        "diff_sd": None, "rows": int(model_rows.numel()),
        "trivial_name": rival, "trivial_kind": "current",
    }

    return row
'''

# 回帰と予測: 正解の列ごとに, 選んだ指標 (MAE か RMSE) で比べる相手と
# 比べた行を作る関数
REGRESSION_METRIC_ROWS = '''

def row_errors(error: torch.Tensor) -> torch.Tensor:
    """
    元の単位の誤差から, 選んだ指標の行ごとの値を求める関数

    Parameters
    ----------
    error: torch.Tensor
        予測 - 正解

    Returns
    ----------
    values: torch.Tensor
        MAE なら絶対誤差, RMSE なら二乗誤差
    """
    # RMSE は二乗誤差の平均から求めるので, 行ごとは二乗誤差
    error = error.double()
    values = error.pow(2) if TRIVIAL_METRIC == "rmse" else error.abs()

    return values


def column_rivals(known: torch.Tensor, mean: float) -> list:
    """
    学習用の 1 つの列から, 常に同じ値を返すモデル (比べる相手) を決める関数

    Parameters
    ----------
    known: torch.Tensor
        学習用の分割の 1 つの列の値
    mean: float
        その列の学習用の平均

    Returns
    ----------
    rivals: list
        (呼び方, 返す値) の並び. 平均値, 中央値, 最頻値 (学習用の 1 割
        以上を占める場合) の順で, 同じ値の相手は 1 つにする
    """
    # 0 が多い値では, 常に 0 を返すモデルが手強いので, 最頻値も並べる
    known = known.double()
    values, counts = torch.unique(known, return_counts=True)
    found = [("平均値", mean), ("中央値", float(known.median()))]
    if counts.numel() and int(counts.max()) >= 0.1 * known.numel():
        found.append(("最頻値", float(values[counts.argmax()])))
    rivals: list = []
    for label, answer in found:
        if all(abs(answer - value) >= 1e-9 for _, value in rivals):
            rivals.append((label, answer))

    return rivals


def position_metric_rows(
    dataset: Dataset, split: str, pred: torch.Tensor, y: torch.Tensor,
    y_train: torch.Tensor, center: float, current: Optional[dict]
) -> list:
    """
    座標の列をまとめて, 平均位置誤差で相手と比べた評価の表の行を作る
    関数

    行ごとの値は予測した座標と正解の座標のユークリッド距離 (座標の列が
    1 つなら絶対誤差). 列の名前は座標の列の名前を「, 」でつないだもの

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (正解の列の名前)
    split: str
        評価した分割 (test か valid)
    pred: torch.Tensor
        元の単位の予測 (形は (行の数,) か (行の数, 座標の列の数))
    y: torch.Tensor
        正解 (pred と同じ形)
    y_train: torch.Tensor
        学習用の分割の目的の値
    center: float
        学習用の平均 (座標の列が複数なら列ごとの平均の tensor)
    current: Optional[dict]
        save_trivial の current

    Returns
    ----------
    rows: list
        常に同じ座標を返す相手 (座標の列が 1 つなら平均値, 中央値,
        最頻値. 複数なら列ごとの平均値と中央値) と, 今のやり方 (全ての
        座標の列の値が分かる行がある場合) の順の行
    """
    # 1 列でも (行の数, 列の数) の形にそろえる
    pred = pred.reshape(y.shape[0], -1).double()
    y = y.reshape(y.shape[0], -1).double()
    known = y_train.reshape(y_train.shape[0], -1).double()
    means = torch.as_tensor(center, dtype=torch.float64).reshape(-1)
    column = ", ".join(column_names(dataset, y.shape[1]))
    model_rows = (pred - y).norm(dim=1)

    # 常に同じ座標を返す相手 (1 列なら列の予測と同じ相手と名前)
    if y.shape[1] == 1:
        rivals = [(f"常に{label} ({answer:.4g}) を返すモデル",
                   torch.tensor([answer], dtype=torch.float64))
                  for label, answer in column_rivals(known[:, 0],
                                                     float(means[0]))]
    else:
        found = [("平均値", means), ("中央値", known.median(dim=0).values)]
        rivals = []
        for label, answer in found:
            if any(torch.allclose(answer, seen) for _, seen in rivals):
                continue
            shown = ", ".join(f"{value:.4g}" for value in answer.tolist())
            rivals.append((f"常に列ごとの{label} ({shown}) を返すモデル",
                           answer))
    rows = [metric_row(model_rows, (answer - y).norm(dim=1), column, name,
                       "constant")
            for name, answer in rivals]

    # 今のやり方は, 全ての座標の列の値が分かる行だけで比べる
    base = (current or {}).get("splits", {}).get(split)
    if base is not None:
        frame = base.to_frame() if base.ndim == 1 else base
        complete = frame.notna().all(axis=1)
        if bool(complete.any()):
            keep = torch.tensor(complete.to_numpy())
            values = torch.tensor(
                frame[complete].to_numpy(dtype="float64")
            ).reshape(int(keep.sum()), -1)
            rows.append(metric_row(
                model_rows[keep], (values - y[keep]).norm(dim=1), column,
                current["label"], "current"
            ) | compared_part(current, split, int(keep.sum())))

    return rows


def regression_metric_rows(
    dataset: Dataset, split: str, pred: torch.Tensor, y: torch.Tensor,
    y_train: torch.Tensor, center: float, current: Optional[dict]
) -> list:
    """
    正解の列ごとに, 選んだ指標で比べる相手と比べた評価の表の行を作る関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (正解の列の名前)
    split: str
        評価した分割 (test か valid)
    pred: torch.Tensor
        元の単位の予測 (形は (行の数,) か (行の数, 正解の列の数))
    y: torch.Tensor
        正解 (pred と同じ形)
    y_train: torch.Tensor
        学習用の分割の目的の値
    center: float
        学習用の平均 (正解の列が複数なら列ごとの平均の tensor)
    current: Optional[dict]
        save_trivial の current

    Returns
    ----------
    rows: list
        正解の列ごとに, 学習用の平均値, 中央値, 最頻値, 今のやり方
        (比べられる場合), 問題で答えた今のやり方 (テスト用で, 正解の列が
        1 つの場合) の順の行. 平均位置誤差は position_metric_rows の行.
        指標が MAE, RMSE, 平均位置誤差でなければ空
    """
    # 1 列でも (行の数, 1) の形にそろえる. 平均位置誤差は座標の列を
    # まとめて比べる
    rows: list = []
    if TRIVIAL_METRIC == "position_error" and y.shape[0] > 0:
        rows = position_metric_rows(dataset, split, pred, y, y_train,
                                    center, current)
        return rows
    if TRIVIAL_METRIC not in ("mae", "rmse") or y.shape[0] == 0:
        return rows
    pred = pred.reshape(y.shape[0], -1).double()
    y = y.reshape(y.shape[0], -1).double()
    known = y_train.reshape(y_train.shape[0], -1).double()
    means = torch.as_tensor(center, dtype=torch.float64).reshape(-1)
    found = (current or {}).get("splits", {}).get(split)
    names = column_names(dataset, y.shape[1])

    # 列ごとに, 常に同じ値を返す相手と今のやり方
    for index, column in enumerate(names):
        model_rows = row_errors(pred[:, index] - y[:, index])
        for label, answer in column_rivals(known[:, index],
                                           float(means[index])):
            rows.append(metric_row(
                model_rows, row_errors(answer - y[:, index]), column,
                f"常に{label} ({answer:.4g}) を返すモデル", "constant"
            ))
        base = None
        if found is not None:
            base = found if found.ndim == 1 else found.iloc[:, index]
        # 今のやり方は, その列の値が分かる行だけで比べる
        if base is not None and bool(base.notna().any()):
            keep = torch.tensor(base.notna().to_numpy())
            values = torch.tensor(base[base.notna()].to_numpy(
                dtype="float64"
            ))
            rows.append(metric_row(
                model_rows[keep], row_errors(values - y[keep, index]),
                column, current["label"], "current"
            ) | compared_part(current, split, int(keep.sum())))

    # 問題で答えた今のやり方の値 (別のデータで数えた値. テスト用だけ)
    reported = (current or {}).get("reported")
    if (reported is not None and split == "test" and len(names) == 1
            and current.get("metric") == TRIVIAL_METRIC):
        rows.append(reported_row(
            row_errors(pred[:, 0] - y[:, 0]), reported, names[0],
            current["name"]
        ))

    return rows
'''

# 分類: 選んだ指標 (accuracy か cross-entropy loss) で比べる相手と比べた
# 行を作る関数
CLASSIFICATION_METRIC_ROWS = '''

def share_text(share: torch.Tensor, classes: list) -> str:
    """
    学習用のクラスの割合から, 比べる相手の名前に入れる文字列を作る関数

    Parameters
    ----------
    share: torch.Tensor
        クラスの番号の順の学習用の割合
    classes: list
        クラスの名前 (データセットの説明の classes)

    Returns
    ----------
    text: str
        「 (no 70.8%、yes 29.2%) 」の形 (前後に空白). クラスが 5 つ以上
        なら空
    """
    # クラスが多いと名前が長くなるので, 4 つまで
    text = ""
    if share.numel() <= 4:
        parts = [
            f"{classes[index] if index < len(classes) else index} "
            f"{float(value):.1%}" for index, value in enumerate(share)
        ]
        text = f" ({'、'.join(parts)}) "

    return text


def classification_metric_rows(
    dataset: Dataset, split: str, output: torch.Tensor, y: torch.Tensor,
    y_train: torch.Tensor, current: Optional[dict],
    added: Optional[list] = None
) -> list:
    """
    正解の列について, 選んだ指標で比べる相手と比べた評価の表の行を作る
    関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (正解の列の名前とクラスの名前)
    split: str
        評価した分割 (test か valid)
    output: torch.Tensor
        モデルの出力 (行の数, クラスの数)
    y: torch.Tensor
        正解のクラスの番号
    y_train: torch.Tensor
        学習用の分割のクラスの番号
    current: Optional[dict]
        save_trivial の current
    added: Optional[list] = None
        save_trivial の added (相手の名前, 同じ分割の相手の出力と相手の
        種類の組)

    Returns
    ----------
    rows: list
        cross-entropy loss は常に学習用の割合を返すモデルの 1 行.
        accuracy は最頻値, 今のやり方 (比べられる場合), 問題で答えた
        今のやり方 (テスト用だけ) の順の行. どちらの指標でも, 続けて
        added の順の行. どの行にも, 今の行 (列をまとめて数えた行) と
        同じ当てた数 (correct) を添える. 指標がどちらでもなければ空
    """
    # 正解の列の名前と, 予測の最も大きいクラス
    rows: list = []
    if TRIVIAL_METRIC not in ("accuracy", "loss") or y.shape[0] == 0:
        return rows
    column = column_names(dataset, 1)[0]
    classes = dataset.info.get("classes") or []
    pred = output.argmax(dim=1)
    correct = int((pred == y).sum())
    ce = nn.CrossEntropyLoss(reduction="none")

    # cross-entropy loss: 常に学習用の割合を返すモデルと, 足した相手と比べる
    # (学習用に無いクラスの割合は, -log p が無限大にならない小さい値)
    if TRIVIAL_METRIC == "loss":
        counts = torch.bincount(y_train, minlength=output.shape[1])
        share = counts.double() / counts.sum()
        row = metric_row(
            ce(output.double(), y), -share.clamp_min(1e-12).log()[y],
            column, f"常に学習用の割合{share_text(share, classes)}を"
            "返すモデル", "constant"
        )
        rows.append({**row, "correct": correct})
        for name, rival, kind in added or []:
            row = metric_row(ce(output.double(), y), ce(rival.double(), y),
                             column, name, kind)
            rows.append({**row, "correct": correct})
        return rows

    # accuracy: 最頻値と今のやり方 (値が分かる行だけ)
    hits = (pred == y).double()
    answer = int(torch.bincount(y_train).argmax())
    label = classes[answer] if answer < len(classes) else answer
    row = metric_row(hits, (y == answer).double(), column,
                     f"常に「{label}」を返すモデル", "constant")
    rows.append({**row, "correct": correct})
    found = (current or {}).get("splits", {}).get(split)
    if found is not None and bool(found.notna().any()):
        keep = torch.tensor(found.notna().to_numpy())
        base = torch.tensor(found[found.notna()].to_numpy(dtype="int64"))
        row = metric_row(hits[keep], (base == y[keep]).double(), column,
                         current["label"], "current")
        rows.append({**row, "correct": int(hits[keep].sum()),
                     **compared_part(current, split, int(keep.sum()))})

    # 問題で答えた今のやり方の accuracy (別のデータで数えた値. テスト用だけ)
    reported = (current or {}).get("reported")
    if reported is not None and split == "test":
        row = reported_row(hits, reported, column, current["name"])
        rows.append({**row, "correct": correct})

    # 足した相手 (同じ行で数えた出力)
    for name, rival, kind in added or []:
        row = metric_row(hits, (rival.argmax(dim=1) == y).double(), column,
                         name, kind)
        rows.append({**row, "correct": correct})

    return rows
'''

# 回帰と予測で出力の形が分布: 水準ごとの分位点を pinball loss で学び, 0.5 の分位点
# で元の単位の誤差を記録. 評価と比べは 0.5 の分位点 (MedianModel) で, 区間に入った
# 割合も記録
DISTRIBUTION_CLASSES = '''

class Step:
    def __init__(self, scale: float, quantiles: list[float]):
        # 目的の値の標準化の幅と, 学ぶ分位点の水準 (小さい順)
        self.scale = scale
        self.levels = torch.tensor(quantiles)
        self.middle = quantiles.index(0.5)

    def __call__(self, model: nn.Module, batch: tuple, phase: str) -> dict:
        \"\"\"
        1 バッチ分の pinball loss と, 0.5 の分位点の元の単位の誤差と, 区間に
        入った割合を求める関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル (出力は (件数, 水準の数))
        batch: tuple
            特徴量と標準化した目的の値
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            pinball loss (loss), 元の単位の$metric_label ($key), 区間に
            入った割合 (coverage)
        \"\"\"
        # 水準ごとの pinball loss の平均
        x, y = batch
        pred = feed(model, x)
        levels = self.levels.to(pred.device)
        diff = y.unsqueeze(-1) - pred
        loss = torch.maximum(levels * diff, (levels - 1) * diff).mean()

        # 0.5 の分位点の誤差と, 区間に入った割合 (分位点の交差は並べ直す)
        error = (pred[:, self.middle] - y) * self.scale$distance
        lower = pred.min(dim=-1).values
        upper = pred.max(dim=-1).values
        coverage = ((y >= lower) & (y <= upper)).float().mean()
        outputs = {"loss": loss, "$key": $expression,
                   "coverage": coverage}

        return outputs


class MedianModel(nn.Module):
    def __init__(self, model: nn.Module, levels: list[float]):
        # 分位点を出すモデルと, 学んだ水準 (小さい順) と 0.5 の分位点の番号
        super().__init__()
        self.model = model
        self.levels = list(levels)
        self.middle = self.levels.index(0.5)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        \"\"\"
        0.5 の分位点を (件数, 1) で返す関数 (評価と比べを点の予測と同じ形
        で求めるため)

        Parameters
        ----------
        *inputs: torch.Tensor
            モデルの入力 (feed が分けたもの. 多くは特徴量 1 つ)

        Returns
        ----------
        point: torch.Tensor
            0.5 の分位点 (標準化した単位)
        \"\"\"
        point = self.model(*inputs)[:, self.middle:self.middle + 1]

        return point


def quantile_problem(quantiles: list) -> Optional[str]:
    \"\"\"
    config の model.quantiles の水準を確かめる関数

    Parameters
    ----------
    quantiles: list
        水準

    Returns
    ----------
    problem: Optional[str]
        直す理由 (良ければ None)
    \"\"\"
    # 0 より大きく 1 より小さい数の, 重ならない小さい順の並びで 0.5 を含む
    numbers = all(isinstance(level, (int, float))
                  and not isinstance(level, bool) and 0 < level < 1
                  for level in quantiles)
    problem = None
    if len(quantiles) < 2 or not numbers:
        problem = ("config の model.quantiles は, 0 より大きく 1 より小さい"
                   f"数を 2 つ以上並べてください (今は {quantiles})")
    elif list(quantiles) != sorted(set(quantiles)) or 0.5 not in quantiles:
        problem = ("config の model.quantiles は, 重ならない小さい順の並び"
                   f"にし, 0.5 を含めてください (今は {quantiles})")

    return problem


def evaluate_interval(
    model: nn.Module, dataset: Dataset, experiment: Experiment,
    center: float, scale: float, quantiles: list[float]
) -> None:
    \"\"\"
    テスト用の分割で, 正解が区間 (最も小さい水準から最も大きい水準の分位点
    まで) に入った割合を記録する関数

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル (分位点を出す)
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (train.log に記録する)
    center: float
        目的の値の中心 (学習用の平均)
    scale: float
        目的の値の幅 (学習用の標準偏差)
    quantiles: list[float]
        学んだ水準

    Returns
    ----------
    None
    \"\"\"
    # テスト用の分割が無ければ記録しない (検証用の値は学習の記録にある)
    if "test" not in dataset.frames:
        return
    model = model.cpu().eval()
    x, y = dataset.tensors("test")
    with torch.no_grad():
        pred = feed(model, x)
    lower = pred.min(dim=-1).values * scale + center
    upper = pred.max(dim=-1).values * scale + center
    inside = ((y >= lower) & (y <= upper)).float().mean().item()
    experiment.logger.info(
        f"テスト用の分割で, 正解が {quantiles[0]} から {quantiles[-1]} の"
        f"分位点の区間に入った割合: {inside:.1%} (水準の差は "
        f"{quantiles[-1] - quantiles[0]:.0%})"
    )
'''

# 分類のテンプレートと出力の部品「クラス」で使う, 陽性クラスを読む関数. 問題の
# 陽性クラスはデータに書いてある値で答える (候補も確認もその値).
# 前処理が目的の列の値を変えたデータセットでは, 元の値に同じ手順をかけて,
# どのクラスになったかを求める. 種類の多い値を条件で分けたときは, 条件で付けた
# 値として読む. 決められなければ, 学習を始める前に止める
POSITIVE_READING = '''

# 目的の列の元の値を読むデータ (プロジェクトにコピーしたものの場所と読み方.
# 入れていなければ None)
TARGET_DATA = $target_data

# 目的の列にかけても元の値が分かる前処理の手順 (ML-EDA). 上は値に触らない
# もの (目的の列が欠損の行は前処理の前に除かれる), 下は値の書き方をそろえる
# か行を選ぶだけのもの. ほかの手順は値を作り替えるものとみる. 表を整える
# 手順 (TABLE_STEPS) は, 元のデータの表にかける
UNTOUCHED_STEPS = ("datetime_parts", "drop_duplicates", "drop_missing",
                   "fill_dates", "impute", "lag", "lead", "neighbor_rows")
SPELLING_STEPS = ("cast", "filter_rows", "normalize_text")
TABLE_STEPS = ("aggregate_rows", "fill_dates")

# 値の種類がこれより多い列は値がそのままクラスになる列ではなく量とみる
# (ML-EDA が整数の列をカテゴリとみなす上限と同じ)
CLASS_KINDS = 10

# データセットの場所と陽性クラスごとの read_positive の結果 (元のデータを
# 何度も読まないように残すもの)
FOUND: dict[tuple, tuple] = {}


def class_names(classes: list) -> list[str]:
    """
    クラスの値を, 陽性クラス (POSITIVE_CLASS) と比べる文字にする関数

    Parameters
    ----------
    classes: list
        クラスの値

    Returns
    ----------
    names: list[str]
        クラスの文字 (整数で表せる小数 (1.0 など) は整数の形の文字)
    """
    names = [
        str(int(value)) if isinstance(value, float) and value.is_integer()
        else str(value) for value in classes
    ]

    return names


def number_text(name: str) -> Optional[str]:
    """
    数の文字を, 同じ数なら同じになる文字にする関数

    Parameters
    ----------
    name: str
        クラスの文字

    Returns
    ----------
    text: Optional[str]
        小数の終わりの 0 を除いた, 半角の数字の文字 (1.0 は 1. 01 は番号
        かもしれないので 01 のまま). 数でなければ None
    """
    digits = "".join(str(int(letter)) if letter.isdecimal() else letter
                     for letter in name.strip())
    whole, _, rest = digits.partition(".")
    if not (whole.lstrip("+-") + rest).isdecimal():
        return None
    rest = rest.rstrip("0")
    text = f"{whole}.{rest}" if rest else whole

    return text


def matched_name(answer: str, names: list[str]) -> Optional[str]:
    """
    陽性クラスの答えと同じ値を, 並びから選ぶ関数

    同じ文字が無ければ, 数として同じもの (1 と 1.0, 全角の数字) を選ぶ.
    01 と 1 は並びに 0 で始まる番号が無いときだけ同じとみる (CSV の 01 は
    数の 1 として読まれるため)

    Parameters
    ----------
    answer: str
        陽性クラスの答え
    names: list[str]
        値の文字の並び

    Returns
    ----------
    name: Optional[str]
        選んだ値 (無いか, 1 つに決まらなければ None)
    """
    if answer in names:
        return answer
    number = number_text(answer)
    texts = [number]
    if number is not None and not any(
        name[:1] == "0" and name[1:2].isdigit() for name in names
    ):
        texts.append(number.lstrip("0") or "0")
    for text in texts:
        found = {name for name in names if text is not None
                 and number_text(name) == text}
        if len(found) == 1:
            return found.pop()

    return None


def covers(spec: dict, target: str) -> bool:
    """
    前処理の手順が目的の列にかかるかを返す関数

    Parameters
    ----------
    spec: dict
        レシピの手順
    target: str
        目的の列

    Returns
    ----------
    result: bool
        かかるか (目的の列と別の列の間で値を写す条件の手順は, ML-EDA が
        止める)
    """
    if spec["op"] in ("condition", "filter_rows"):
        return spec.get("column") == target
    columns = (spec.get("state") or {}).get("columns") or spec.get(
        "columns"
    ) or []
    result = target in (
        [columns] if isinstance(columns, str) else columns
    )

    return result


def target_specs(dataset: Dataset) -> list[dict]:
    """
    目的の列の値を変える前処理の手順を, かけた順に返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    specs: list[dict]
        レシピの手順 (値に触らない手順と, 表を整える手順は除く)
    """
    specs = [
        spec for spec in (dataset.recipe or {}).get("steps") or []
        if spec["op"] not in UNTOUCHED_STEPS + TABLE_STEPS
        and covers(spec, dataset.target)
    ]

    return specs


def is_gathered(dataset: Dataset) -> bool:
    """
    行の集計が, 目的の列をまとめた行の合計, 平均, 行の数のどれかに変えたかを
    返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    result: bool
        変えたか (最大と最小は, まとめた行の値のどれかを選ぶだけなので除く)
    """
    result = any(
        spec["op"] == "aggregate_rows" and covers(spec, dataset.target)
        and spec.get("how") not in ("max", "min")
        for spec in (dataset.recipe or {}).get("steps") or []
    )

    return result


def applied(values: pd.Series, specs: list[dict]) -> pd.Series:
    """
    目的の列の値に, 前処理の手順を学習のときに当てはめた値のままかける関数

    Parameters
    ----------
    values: pd.Series
        値 (名前は目的の列)
    specs: list[dict]
        かける手順 (target_specs の並び)

    Returns
    ----------
    result: pd.Series
        かけた後の値 (行を絞る手順で落ちた値は無い)
    """
    # 手順がほかの列にもかかるときは, 目的の列の分だけを渡す
    name, frame = values.name, values.to_frame()
    for spec in specs:
        params = {key: value for key, value in spec.items()
                  if key not in ("op", "state")}
        if "columns" in params:
            params["columns"] = [name]
        state = {key: {name: value[name]} if isinstance(value, dict)
                 else value for key, value in (spec.get("state")
                                               or {}).items()}
        frame = STEPS[spec["op"]].apply(frame, params, state)
    result = frame[name]

    return result


def shaped_values(
    values: pd.Series, frame: pd.DataFrame, dataset: Dataset, largest: bool
) -> pd.Series:
    """
    表を整える手順をかけた後の, 目的の列の値を返す関数

    Parameters
    ----------
    values: pd.Series
        目的の列に入れる値
    frame: pd.DataFrame
        元のデータ
    dataset: Dataset
        ML-EDA のデータセット
    largest: bool
        行の集計を, 最大の集計に替えてかけるか

    Returns
    ----------
    shaped: pd.Series
        目的の列の値 (行の並びは, 集計の仕方によらず同じ)
    """
    # 手順に使う列だけの表
    names, steps = {dataset.target}, []
    for spec in dataset.recipe["steps"]:
        if spec["op"] not in TABLE_STEPS:
            break
        steps.append({key: value for key, value in spec.items()
                      if key != "state"})
        for key in ("by", "columns", "time"):
            value = spec.get(key) or []
            names |= {value} if isinstance(value, str) else set(value)
    result = frame[[name for name in frame.columns if name in names]]
    result = result.assign(**{dataset.target: values})
    for spec in steps:
        op = spec.pop("op")
        if largest and op == "aggregate_rows":
            spec["how"] = "max"
        result = STEPS[op].apply(result, spec, {})
    shaped = result[dataset.target]

    return shaped


def gathered_pairs(frame: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
    """
    合計, 平均, 行の数で集計した目的の列の, 書いてある値と集計した後の値の組を
    返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        元のデータ
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    pairs: pd.DataFrame
        書いてある値 (written) と集計した後の値 (value). まとめた行に 0 で
        ない値がいくつかあれば, その数だけ組を作る. 値の種類が多ければ, 陽性クラスの答えと 0 のほかは 1 つにまとめる
    """
    column = frame[dataset.target]
    values = shaped_values(column, frame, dataset, False)
    kinds = [kind for kind in column.dropna().unique() if kind != 0]
    if len(kinds) > CLASS_KINDS:
        name = matched_name(POSITIVE_CLASS, class_names(kinds))
        kinds = [kind for kind in kinds if class_names([kind]) == [name]]

    # 値ごとに, その値の行が 1 つでもあるまとまりを選ぶ
    parts, rest = [], values
    for kind in kinds:
        held = shaped_values((column == kind).astype(int), frame, dataset,
                             True) == 1
        parts.append((kind, values[held]))
        rest = rest[~held[rest.index]]

    # 残りはほかの値の行があるまとまりと, 0 だけのまとまり (元のデータに 0 も,
    # 0 で埋めた日も無ければ, 値が全て欠損したまとまり)
    other = shaped_values((column.notna() & (column != 0)).astype(int), frame,
                          dataset, True)[rest.index] == 1
    zero = (column == 0).any() or any(
        spec["op"] == "fill_dates" for spec in dataset.recipe["steps"]
    )
    others = f"{POSITIVE_CLASS} のほか"
    parts += [(others, rest[other]), (0 if zero else others, rest[~other])]
    pairs = pd.concat([
        pd.DataFrame({"written": kind, "value": part}, dtype=object)
        for kind, part in parts
    ])

    return pairs


def raw_values(dataset: Dataset) -> Optional[tuple[list, list, list]]:
    """
    プロジェクトにコピーした元のデータの, 目的の列の値の種類を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    values: Optional[tuple[list, list, list]]
        データに書いてある値と, 表を整えた後の値の組の種類 (合計などの集計が
        無ければ 2 つは同じ) と, 書いてある値の種類の全て (データか列が無い
        か, 読めなければ None). 合計などで集計すると, ほかの値の行もある
        まとまりにしか無い 0 は, 組には出ない
    """
    target = dataset.target
    path = PROJECT_DIR / TARGET_DATA["file"] if TARGET_DATA else None
    if path is None or not path.exists():
        return None
    try:
        frame = load_data(path, loader=TARGET_DATA["loader"],
                          **TARGET_DATA["options"]).frame
        values = frame[target].dropna().drop_duplicates().tolist()

        # 記録の無い日を埋める手順は, 値が 0 の行を足す
        if any(spec["op"] == "fill_dates" and covers(spec, target)
               for spec in dataset.recipe["steps"]):
            values = list(dict.fromkeys([*values, 0]))
        if is_gathered(dataset):
            pairs = gathered_pairs(frame, dataset).dropna().drop_duplicates()
            return pairs["written"].tolist(), pairs["value"].tolist(), values
    except (ImportError, OSError, KeyError, ValueError, TypeError):
        return None

    return values, values, values


def value_rows(
    dataset: Dataset
) -> tuple[Optional[list[tuple[str, str, str]]], bool, list]:
    """
    データに書いてある値ごとに, データセットのどのクラスになったかを返す
    関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    rows: Optional[list[tuple[str, str, str]]]
        書いてある値, 書き方をそろえた後の値, データセットのクラスの組の
        並び. 分からなければ None
    many: bool
        値の種類が CLASS_KINDS より多いか
    kinds: list
        書いてある値の種類の全て (raw_values. 分からなければ空)
    """
    # 書き方をそろえる手順と, その後の手順
    target, specs = dataset.target, target_specs(dataset)
    classes = class_names(dataset.info.get("classes") or [])
    head = next((place for place, spec in enumerate(specs)
                 if spec["op"] not in SPELLING_STEPS), len(specs))
    rest, gathered = specs[head:], is_gathered(dataset)

    # 値を作り替えていないか, 初めに番号に変えたなら, 書き方をそろえた後の
    # 値はデータセットに残っている. 残っていない値は元のデータから読む
    kept = classes if not rest else None
    if rest and rest[0]["op"] == "label_encode":
        kept = rest[0]["state"]["categories"][target]
    kept = None if gathered else kept
    found = [(raw_values(dataset), specs[:head])
             if head or kept is None else (None, [])]
    if kept is not None:
        found.append(((kept, kept, kept), []))
    for known, spelling in found:
        if known is None:
            continue
        try:
            written, values = [pd.Series(column, name=target)
                               for column in known[:2]]
            spelled = applied(values, spelling)
            labels = applied(spelled, rest).dropna()
        except (KeyError, ValueError, TypeError):
            continue
        shown = written if gathered else spelled
        rows = list(dict.fromkeys(zip(*(
            class_names(column.loc[labels.index].tolist())
            for column in (written, shown, labels)
        ))))

        # データセットのクラスがそろわなければ, 別の時点のデータなので使わない
        # (学習用の分割に無い値のクラス -1 は, 残っている値からは作れない)
        if set(classes) - {"-1"} <= {label for *_, label in rows}:
            many = max(len(known[2]), values.nunique()) > CLASS_KINDS
            rows = [row for row in rows if row[2] in classes]
            return rows, many, known[2]

    return None, False, []


def made_rows(dataset: Dataset) -> list[list[tuple[str, str]]]:
    """
    条件で列を作る手順が作った値ごとに, データセットのどのクラスになったかを
    返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    rows: list[list[tuple[str, str]]]
        条件の手順ごとの, 作った値とデータセットのクラスの組の並び
    """
    classes = class_names(dataset.info.get("classes") or [])
    specs, rows = target_specs(dataset), []
    for place, spec in enumerate(specs):
        if spec["op"] != "condition":
            continue
        made = pd.Series([spec.get("positive", 1), spec.get("negative", 0)],
                         name=dataset.target)
        after = applied(made, specs[place + 1:])
        rows.append([pair for pair in zip(
            class_names(made.loc[after.index].tolist()),
            class_names(after.tolist())
        ) if pair[1] in classes])

    return rows


def made_labels(
    answer: str, made: list[list[tuple[str, str]]]
) -> set[str]:
    """
    陽性クラスの答えを, 条件で列を作る手順が付けた値として読んだときの
    クラスを返す関数

    Parameters
    ----------
    answer: str
        陽性クラスの答え
    made: list[list[tuple[str, str]]]
        made_rows の結果

    Returns
    ----------
    labels: set[str]
        クラスの文字 (付けた値に無ければ空)
    """
    labels = {
        name for pairs in made for text, name in pairs
        if text == matched_name(answer, [pair[0] for pair in pairs])
    }

    return labels


def positive_label(
    answer: str, rows: Optional[list[tuple[str, str, str]]],
    made: list[list[tuple[str, str]]], many: bool
) -> tuple[Optional[str], Optional[str], str]:
    """
    陽性クラスの答えが, データセットのどのクラスかを決める関数

    データに書いてある値として読む. 条件で列を作る手順が付けた値として読む
    のはその値がデータに無いときと, 種類の多い値を条件で分けたとき. どちら
    とも読めて違うクラスになるなら, 決めない

    Parameters
    ----------
    answer: str
        陽性クラスの答え
    rows: Optional[list[tuple[str, str, str]]]
        value_rows の並び
    made: list[list[tuple[str, str]]]
        made_rows の結果
    many: bool
        値の種類が多いか (value_rows)

    Returns
    ----------
    label: Optional[str]
        クラスの文字 (決められなければ None)
    value: Optional[str]
        データに書いてある値 (条件の手順の値として読んだなら答えの文字)
    cause: str
        決められない理由. lost (元の値が分からない), split (行の集計で, 同じ
        値がいくつかのクラスに分かれた), both (データの値とも作った値とも
        読める), merged (ほかの値と同じクラスになった), absent (値に無い)
        のどれか. 決まれば空の文字
    """
    # データに書いてある値としての読み方 (書き方をそろえた後の値でもよい)
    known = rows or []
    value = matched_name(answer, [row[0] for row in known])
    place = 0 if value is not None else 1
    value = value or matched_name(answer, [row[1] for row in known])
    found = [row for row in known if row[place] == value]
    labels = {row[2] for row in found}
    groups: dict[str, set[str]] = {name: set() for *_, name in known}
    for _, spelled, name in known:
        groups[name].add(spelled)
    alone = any(len(groups[name]) == 1 for name in labels)
    named = made_labels(answer, made)

    # 答えの文字のままの値がデータにあり, 条件で付けた値とは書き方が違う (01 と
    # 1 など) なら, 条件で付けた値としては読まない
    if value == answer and all(
        text != answer for pairs in made for text, _ in pairs
    ):
        named = set()

    # 書いてある値に決めるのは条件で付けた値として読んでも同じクラスか, 値の
    # 1 種類ずつがクラスになったか, ほかの値の混ざらないクラスになったとき
    single = not many and all(len(texts) == 1 for texts in groups.values())
    if len(labels) == 1 and (
        named == labels or single or (alone and not named)
    ):
        return labels.pop(), value, ""

    # 条件で付けた値に決めるのは, 書いてある値に無いとき (元の値が分からない
    # ときの数はどちらの数か分からないので除く), 答えの値の行のあるまとまり
    # だけがそのクラスになったとき (行の集計), 種類の多い値を分けたとき. ただし
    # 1 種類だけを分け, その値と, 条件に合わない行に付けた値が同じなら, どちら
    # のことか分からない (0 なら 1, ほかは 0 と分けて, 0 と答えたとき)
    unwritten = not labels and (
        rows is not None or number_text(answer) is None
    )
    held = any(groups.get(name) == {row[1] for row in found}
               for name in named)
    if len(named) == 1 and (
        unwritten or held or (many and bool(labels) and (
            not alone or bool(made_labels(answer, [
                pairs[:1] for pairs in made
            ]))
        ))
    ):
        return named.pop(), answer, ""
    cause = "lost" if rows is None else "absent" if not labels else (
        "split" if len(labels) > 1 else "both" if named else "merged"
    )

    return None, None, cause


def read_positive(
    dataset: Dataset
) -> tuple[Optional[int], Optional[str], Optional[str]]:
    """
    陽性クラス (POSITIVE_CLASS) が, データセットのどのクラスかを決める
    関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    found: tuple[Optional[int], Optional[str], Optional[str]]
        クラスの番号, データに書いてある値 (条件の手順の値として読んだなら
        答えの文字), 決められない理由と直し方. 決まれば理由は None. 陽性クラスを答えていなければ全て None
    """
    if POSITIVE_CLASS is None:
        return None, None, None
    key = (str(dataset.path), POSITIVE_CLASS)
    if key in FOUND:
        return FOUND[key]

    classes = class_names(dataset.info.get("classes") or [])
    (rows, many, kinds), made = value_rows(dataset), made_rows(dataset)
    label, value, cause = positive_label(POSITIVE_CLASS, rows, made, many)
    if label is not None:
        found = classes.index(label), value, None
    elif made:
        found = None, None, split_reason(dataset, rows, made, many, cause)
    else:
        found = None, None, changed_reason(dataset, rows, kinds, cause)
    FOUND[key] = found

    return found


def listed_rows(names: list[str], word: str) -> str:
    """
    目的の列の値の並びを, 小さい順の初めの 5 つで行を言う文にする関数

    Parameters
    ----------
    names: list[str]
        値の文字
    word: str
        値の呼び方

    Returns
    ----------
    text: str
        値が並びのどれかの行を言う文
    """
    names = list(dict.fromkeys(names))
    if all(number_text(name) is not None for name in names):
        names = sorted(names, key=float)
    text = f"{word}が {', '.join(names[:5])} " + (
        "などの行" if names[5:] else "の行"
    )

    return text


def split_reason(
    dataset: Dataset, rows: Optional[list[tuple[str, str, str]]],
    made: list[list[tuple[str, str]]], many: bool, cause: str
) -> str:
    """
    目的変数を条件で分けたデータセットで, 陽性クラスを決められない理由と
    直し方の文を作る関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    rows: Optional[list[tuple[str, str, str]]]
        value_rows の並び
    made: list[list[tuple[str, str]]]
        made_rows の結果
    many: bool
        値の種類が多いか (value_rows)
    cause: str
        決められない理由 (positive_label)

    Returns
    ----------
    reason: str
        理由と直し方
    """
    # クラスごとの元の値と, そのクラスを選べる答え (条件の手順の数でない名前,
    # 1 種類だけの元の値, 条件の手順の数の順). 合計などで集計した行は元の値
    # では言えない
    word = "集計した後の値" if any(
        spec["op"] == "aggregate_rows" and covers(spec, dataset.target)
        for spec in dataset.recipe["steps"]
    ) else "元の値"
    sources: dict[str, list[str]] = {}
    for text, _, name in [] if is_gathered(dataset) else rows or []:
        sources.setdefault(name, []).append(text)
    names = [pair for pairs in made for pair in pairs]
    guides, others = [], []
    for label, texts in sources.items():
        words = [text for text, name in names if name == label]
        words.sort(key=lambda text: number_text(text) is not None)
        cut = sum(number_text(text) is None for text in words)
        choices = words[:cut] + texts[:1] + words[cut:]
        choice = next((text for text in choices if positive_label(
            text, rows, made, many
        )[0] == label), None)
        place = f"{listed_rows(texts, word)}を当たりにするなら"
        if choice is None:
            others.append(place)
        else:
            guides.append(f"{place}「{choice}」")

    # 理由. 2 つの読み方があるときは, それぞれで当たりになる行も言う
    target, step = dataset.target, f"「{STEP_NAMES['condition']}」"
    reason = f"陽性クラス「{POSITIVE_CLASS}」" + {
        "both": f"が, データの目的変数 {target} に書いてある値なのか, 前処理"
                f"の{step}で付けた値なのかを決められません. ",
        "split": f"が, 前処理の{step}でどのクラスになったかを決められません "
                 "(行の集計でまとめた後の値で分けているので, この値の行の"
                 "あるまとまりが, どちらのクラスにもあります). ",
        "merged": f"は前処理の{step}で, ほかの値と同じクラスになって"
                  "います. ",
        "lost": f"が, 前処理の{step}でどのクラスになったかを決められません "
                "(プロジェクトに元のデータが無いか, データセットを作った"
                "ときと中身が違います). ",
        "absent": f"が, データの目的変数 {target} の値にありません. ",
    }[cause]
    named = made_labels(POSITIVE_CLASS, made)
    written = matched_name(POSITIVE_CLASS, [row[0] for row in rows or []])
    places = [row[2] for row in rows or [] if row[0] == written]
    if cause == "both" and places and len(named) == 1 and named <= set(
        sources
    ):
        rest, given = sources[places[0]], sources[named.pop()]
        reason += (f"書いてある値なら, {listed_rows(rest, word)}が当たりです. "
                   f"付けた値なら, {listed_rows(given, word)}が当たりです. ")

    # 直し方
    export = "学習のプロジェクトを書き出し直してください"
    if guides:
        reason += (f"問題の設定の陽性クラスを, {', '.join(guides)}に直し, "
                   f"{export}")
    if others or not guides:
        reason += (f". {', '.join(others)}, " if guides else "") + (
            "データの分析の段階で, 条件に合う行の値と合わない行の値を「要る」"
            "と「不要」のような名前にし, データセットを書き出し直してくださ"
            "い. 問題の設定の陽性クラスも, 当たりにする方の名前に直し, "
            f"{export}"
        )

    return reason


def changed_reason(
    dataset: Dataset, rows: Optional[list[tuple[str, str, str]]],
    kinds: list, cause: str
) -> str:
    """
    目的変数を条件で分けていないデータセットで, 陽性クラスを決められない
    理由と直し方の文を作る関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    rows: Optional[list[tuple[str, str, str]]]
        value_rows の並び
    kinds: list
        書いてある値の種類の全て (value_rows)
    cause: str
        決められない理由 (positive_label)

    Returns
    ----------
    reason: str
        理由と直し方
    """
    # 答えがデータの値に無ければ, 選べる値 (ほかの値の混ざらないクラスに
    # なった値) を言う
    target, specs = dataset.target, target_specs(dataset)
    gathered = is_gathered(dataset)
    groups: dict[str, set[str]] = {name: set() for *_, name in rows or []}
    for _, spelled, name in rows or []:
        groups[name].add(spelled)
    choices = list(dict.fromkeys(
        text for text, _, name in rows or [] if len(groups[name]) == 1
    ))
    listed = ", ".join(choices[:10]) + (" など" if choices[10:] else "")
    start = f"陽性クラス「{POSITIVE_CLASS}」が, "
    absent = f"{start}データの目的変数 {target} の値にありません. "
    export = "学習のプロジェクトを書き出し直してください"
    if cause == "absent" and choices and not gathered:
        reason = (f"{absent}問題の設定の陽性クラスを, 選べる値 ({listed}) "
                  f"に直し, {export}")
        return reason

    # 値を作り替えた手順と, その直し方. 行の集計から目的変数を外すと, まとめた
    # 行の初めの値だけが残るので, 集計の仕方を直してもらう
    ops = [spec["op"] for spec in specs if spec["op"] not in (
        *SPELLING_STEPS, "label_encode"
    )] or [spec["op"] for spec in specs if not gathered]
    names = [f"「{STEP_NAMES.get(op, op)}」" for op in dict.fromkeys(ops)]
    fixes = [f"{'と'.join(names)}から目的変数を外し"] if names else []
    tail = ""
    if gathered:
        names.insert(0, f"「{STEP_NAMES['aggregate_rows']}」")
        fix, tail = gathered_fix(kinds)
        fixes.insert(0, f"{names[0]}の{fix}")
    missing = (" (プロジェクトに元のデータが無いか, データセットを作ったとき"
               "と中身が違います)" if cause == "lost" else "")
    reason = (absent if cause == "absent" else
              f"{start}どのクラスになったかを決められません{missing}. ") + (
        f"前処理の{'と'.join(names)}が, 目的変数 {target} の値を作り替えて"
        "います. データの分析の段階で, "
    )
    if cause == "absent" and gathered:
        reason += (f"「{STEP_NAMES['condition']}」を足して, 当たりにする行の"
                   "値を「要る」, ほかの行の値を「不要」のような名前にし, "
                   "データセットを書き出し直してください. 問題の設定の陽性"
                   f"クラスも, 当たりにする方の名前に直し, {export}")
    else:
        reason += (f"{', '.join(fixes)}, データセットを書き出し直してくだ"
                   f"さい{tail}")

    return reason


def gathered_fix(kinds: list) -> tuple[str, str]:
    """
    合計などで集計した目的変数を, 答えの行が 1 つでもあるまとまりを当たりに
    できる形にする直し方を返す関数

    Parameters
    ----------
    kinds: list
        書いてある値の種類の全て (value_rows)

    Returns
    ----------
    fix: str
        行の集計の直し方
    tail: str
        データセットを書き出し直した後にすることの文 (無ければ空)
    """
    # いちばん大きい値なら最大, いちばん小さい値なら最小. 0 は 0 だけの
    # まとまりのことか, 0 が 1 つでもあるまとまりのことかで直し方が変わる
    # (文字の列は最大と最小で集計できない)
    names = class_names(kinds)
    value = matched_name(POSITIVE_CLASS, names)
    numbers = [float(name) for kind, name in zip(kinds, names)
               if not isinstance(kind, str) and number_text(name)]
    if value is not None and len(numbers) == len(names):
        if value == "0" and min(numbers) == 0:
            return (
                "集計の仕方を, 0 だけのまとまりを当たりにするなら最大 (max), "
                "0 が 1 つでもあるまとまりを当たりにするなら最小 (min) にし"
            ), ""
        if float(value) == max(numbers):
            return "集計の仕方を最大 (max) にし", ""
        if float(value) == min(numbers):
            return "集計の仕方を最小 (min) にし", ""

    # 間の値と, 文字の値と, 値が分からないときは, 当たりの行を 1 にしてから
    # 集計する
    fix = ("前に, 元のデータの目的変数を, 当たりの行は 1, ほかの行は 0 の数"
           "にし, 集計の仕方を最大 (max) にし")
    tail = (". 問題の設定の陽性クラスも「1」に直し, 学習のプロジェクトを"
            "書き出し直してください")

    return fix, tail


def positive_number(dataset: Dataset) -> Optional[int]:
    """
    2 クラスの分類で, 陽性クラス (POSITIVE_CLASS) の番号を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    number: Optional[int]
        クラスの番号 (2 クラスでないか, 陽性クラスを答えていなければ
        None)
    """
    number = read_positive(dataset)[0]
    if len(dataset.info.get("classes") or []) != 2:
        number = None

    return number


def class_reason(dataset: Dataset) -> tuple[str, str]:
    """
    陽性クラスとほかの 1 つのクラスに分かれていないデータセットで, 損得
    を数えられない理由を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット

    Returns
    ----------
    found: tuple[str, str]
        理由と, 次にすること
    """
    names = "、".join(map(str, dataset.info.get("classes") or []))
    found = (
        f"行動が要るクラス ({POSITIVE_CLASS}) と、ほかの 1 つのクラスだけに"
        f"分かれるデータセットではありません (クラス: {names})。",
        "2 つのクラスになるようにデータセットを書き出し直してから、学習し直"
        "してください。"
    )

    return found


def bundle_decision(
    dataset: Dataset, decision: Optional[dict]
) -> Optional[dict]:
    """
    推論パッケージに渡す意思決定を, 陽性クラスを推論パッケージの
    クラスで書いて返す関数

    推論パッケージのクラスはデータセットのクラスなので, 番号に変えて学習
    したときに問題の答えのまま渡すと, パッケージを作れないか, 逆のクラスで
    行動を決めてしまう

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    decision: Optional[dict]
        問題の設定の意思決定 (付けなければ None)

    Returns
    ----------
    written: Optional[dict]
        意思決定 (陽性クラスが無いか, 書き換えなくてよければそのまま)
    """
    number = read_positive(dataset)[0]
    if decision is None or decision.get("positive") is None or number is None:
        return decision
    label = str(dataset.info["classes"][number])
    if str(decision["positive"]) == label:
        return decision
    written = {**decision, "positive": label}

    return written
'''

# 手順が目的の列にかかるかを見る関数 (回帰と予測では, REGRESSION_UNIT の後ろに
# 足す)
COVERS = POSITIVE_READING[
    POSITIVE_READING.index("\n\ndef covers("):
    POSITIVE_READING.index("\n\ndef target_specs(")
]

# 分類: 陽性クラスを決められなければ, 実験の出力先を作る前に止める部分
POSITIVE_CHECK = '''

    # 陽性クラスがどのクラスかを決められなければ, 数えずに止める
    reason = read_positive(dataset)[2]
    if reason is not None:
        print(reason)
        sys.exit(1)'''

# 回帰と予測で, モデルが 1 件に出す値が 1 つのスクリプトに足す行. 1 つの平均
# と標準偏差で学ぶので, 目的変数が複数だと学習の最後の評価で止まる
SINGLE_CHECK = '''

    # 目的変数が複数のデータセットは, 学ぶ前に止める
    if len(dataset.targets or []) > 1:
        print(f"データセットの目的変数が {len(dataset.targets)} 個 "
              f"({', '.join(map(str, dataset.targets))}) あります. この学習の"
              "プロジェクトがモデルに学ばせる値は 1 個なので, 目的変数を 1 個"
              "にしてデータセットを書き出し直してください. まとめて予測する"
              "なら, 問題の設定の段階で答えを変えて, 学習のプロジェクトを"
              "書き出し直してください")
        sys.exit(1)'''

# 分類: 交差エントロピーで学び, accuracy を記録
CLASSIFICATION_STEP = '''

class Step:
    def __init__(self, scale: float):
        # 回帰とそろえるための引数 (分類では使わない) を保存
        self.scale = scale

    def __call__(self, model: nn.Module, batch: tuple, phase: str) -> dict:
        """
        1 バッチ分の交差エントロピーと accuracy を求める関数

        Parameters
        ----------
        model: nn.Module
            学習するモデル
        batch: tuple
            特徴量とクラスの番号
        phase: str
            train, valid, train_eval のどれか

        Returns
        ----------
        outputs: dict
            交差エントロピー (loss) と accuracy
        """
        # クラスの番号との交差エントロピー
        x, y = batch
        logits = feed(model, x)
        ce = nn.CrossEntropyLoss()
        loss = ce(logits, y)
        accuracy = (logits.argmax(dim=1) == y).float().mean()
        outputs = {"loss": loss, "accuracy": accuracy}

        return outputs


def evaluate_test(
    model: nn.Module, dataset: Dataset, experiment: Experiment,
    center: float, scale: float
) -> None:
    """
    テスト用の分割の accuracy を記録する関数

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (train.log に記録する)
    center: float
        回帰とそろえるための引数 (使わない)
    scale: float
        回帰とそろえるための引数 (使わない)

    Returns
    ----------
    None
    """
    # テスト用の分割が無い場合は通知だけ
    if "test" not in dataset.frames:
        experiment.logger.info("テスト用の分割が無いので, 評価$no_test")
        return
    model = model.cpu().eval()
    x, y = dataset.tensors("test")
    with torch.no_grad():
        accuracy = (feed(model, x).argmax(dim=1) == y).float().mean()
    experiment.logger.info(f"テスト用の accuracy: {accuracy.item():.4f}")$reported


def save_trivial(
    model: nn.Module, dataset: Dataset, experiment: Experiment,
    y_train: torch.Tensor, center: float, scale: float,
    current: Optional[dict] = None, added: Optional[list] = None
) -> None:
    """
    テスト用 (無ければ検証用) の分割で, モデルが当てた行の数と, 比べる
    相手 (学習用の最頻値を常に返すモデル, 問題の今のやり方, 足した相手) が
    当てた行の数を, 結果の良し悪しの判定の表 (evaluations/trivial_<分割>
    .json. 1 行が 1 つの相手) に書く関数

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (evaluations/ に書く)
    y_train: torch.Tensor
        学習用の分割のクラスの番号
    center: float
        回帰とそろえるための引数 (使わない)
    scale: float
        回帰とそろえるための引数 (使わない)
    current: Optional[dict] = None
        今のやり方の名前 (name), 表に書く呼び方 (label) と分割ごとの選んだ
        クラスの番号 (splits). 今のやり方と比べる部分が返す
        (今のやり方の値が分からない行は欠損). 問題で答えた今のやり方の accuracy と並べるなら, 名前 (name) と
        値 (reported). 比べないなら, 比べなかったこと (untested.
        save_untested が書く)
    added: Optional[list] = None
        足す相手の名前, 同じ分割の相手の出力 (行の数, クラスの数) と相手の
        種類 (trivial_kind の値) の組の並び (一部か全体を微調整するときの,
        頭だけ学習したモデルは head)

    Returns
    ----------
    None
    """
    # 学習用の分割だけから決める最頻値 (同じ数なら番号の小さい方)
    split = "test" if "test" in dataset.frames else "valid"
    # 相手がいつも返す答えはデータセットのクラスのまま書く. 推論の段階が,
    # 推論パッケージのクラスとして読んで同じ相手と比べるため
    answer = int(torch.bincount(y_train).argmax())
    classes = dataset.info.get("classes") or []
    model = model.cpu().eval()
    x, y = dataset.tensors(split)
    with torch.no_grad():
        output = feed(model, x)
    pred = output.argmax(dim=1)
    probability = nn.Softmax(dim=1)(output)
    attempt(experiment, "当たり、見逃し、空振りの数", save_outcomes,
            experiment, split, pred, probability, y, dataset)
    attempt(experiment, "問題の設定の損得で数えた差", save_decision,
            experiment, split, probability, y, dataset, current, added)
$column_decision    save_untested(experiment, split, current)
    rows = [{
        "rows": int(y.shape[0]), "correct": int((pred == y).sum()),
        "trivial_correct": int((y == answer).sum()),
        "trivial_answer": classes[answer] if answer < len(classes)
        else answer,
        "trivial_kind": "constant",
    }]

    # 今のやり方は, 値が分かる行だけで数える
    found = (current or {}).get("splits", {}).get(split)
    if found is not None and bool(found.notna().any()):
        keep = torch.tensor(found.notna().to_numpy())
        base = torch.tensor(found[found.notna()].to_numpy(dtype="int64"))
        rows.append({
            "rows": int(keep.sum()),
            "correct": int((pred[keep] == y[keep]).sum()),
            "trivial_correct": int((base == y[keep]).sum()),
            "trivial_answer": None,
            "trivial_name": current["label"], "trivial_kind": "current",
        } | compared_part(current, split, int(keep.sum())))

    # 問題で答えた今のやり方の accuracy (別のデータで数えた値. テスト用だけ)
    reported = (current or {}).get("reported")
    if reported is not None and split == "test":
        rows.append({
            "rows": int(y.shape[0]), "correct": int((pred == y).sum()),
            "trivial_rate": float(reported), "trivial_answer": None,
            "trivial_name": current["name"], "trivial_kind": "current",
        })

    # 足した相手 (同じ行で数えた出力)
    for name, rival, kind in added or []:
        rows.append({
            "rows": int(y.shape[0]), "correct": int((pred == y).sum()),
            "trivial_correct": int((rival.argmax(dim=1) == y).sum()),
            "trivial_answer": None, "trivial_name": name,
            "trivial_kind": kind,
        })
    rows += classification_metric_rows(dataset, split, output, y, y_train,
                                       current, added)
    label = TRIVIAL_SPLITS[split]
    save_evaluation(
        experiment, f"trivial_{split}", rows, split,
        description=f"{label}の分割で、モデルが当てた行の数と、比べる相手 "
        "(学習用の最頻値を常に返すモデル、今のやり方、学習済みの重みを元に"
        "一部か全体を微調整するときは頭だけ学習したモデル) が当てた行"
        "の数。問題で答えた今のやり方の accuracy は trivial_rate。指標の"
        f"無い行は 1 行が 1 つの相手です。{METRIC_NOTE}"
        f"{current_note(rows, current)}"
    )


# 陽性クラス (問題の設定の答え. データに書いてある値で, 答えていなければ
# None)
POSITIVE_CLASS = $positive

# 問題の損得から決めた, 陽性クラスの確率の境目 (ML-Quest の
# decision_threshold. 推論の段階が行動を決める境目と同じ). 境目と同じ確率で
# 行動するか. 境目が決まらなければ None で, 予測が最も大きいクラスで数える
THRESHOLD = $threshold
THRESHOLD_INCLUSIVE = $inclusive

# 問題で決めた損得 (「振り分ける」は見逃しと空振りの損, 「対象を選ぶ」は
# 価値, 効果, 費用). 損の差の表 (evaluations/decision_<分割>.json) を書く
# のに使う. 境目が決まらなければ None で, 損の差の表は書かない
DECISION_COSTS = $costs

# 損の差の表の, いつも行動する相手といつも行動しない相手の名前と, 行の
# 数え方 (問題で答えた行動の言い方と対象の数え方から. 無ければ None)
ALWAYS_NAMES = $always
DECISION_UNIT = $unit


def save_outcomes(
    experiment: Experiment, split: str, pred: torch.Tensor,
    probability: torch.Tensor, y: torch.Tensor, dataset: Dataset
) -> None:
    """
    2 クラスで陽性クラスが分かるとき, 正解と答えの組ごとの行の数を,
    見逃しと空振りの表 (evaluations/outcomes_<分割>.json. 1 行) に書く関数

    答えは問題の損得から決めた境目 (THRESHOLD) があれば陽性クラスの
    確率と境目で決め, 無ければ予測が最も大きいクラスにする

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ に書く)
    split: str
        評価した分割 (test か valid)
    pred: torch.Tensor
        モデルの答えのクラス番号 (予測が最も大きいクラス)
    probability: torch.Tensor
        クラスごとの確率 (行の数, クラスの数)
    y: torch.Tensor
        正解のクラス番号
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前)

    Returns
    ----------
    None
    """
    # 2 クラスで陽性クラスを答えていて, 行がある場合だけ
    number, name = positive_number(dataset), read_positive(dataset)[1]
    if number is None or y.shape[0] == 0:
        return

    # 答え (境目があれば陽性クラスの確率と境目で)
    actual = y == number
    if THRESHOLD is None:
        chosen = pred == number
        rule = "予測が最も大きいクラスを答えとした"
    else:
        chosen = act_rows(probability[:, number])
        rule = (f"陽性クラスの確率が {THRESHOLD:.1%} "
                f"{'以上' if THRESHOLD_INCLUSIVE else 'より大きい'}行を"
                "陽性クラスと答えた (問題の損得から決めた境目)")

    # 正解と答えが陽性クラスかの 4 つの組の数 (positive は問題の答えの
    # まま. 表を読む側が, 今の問題と同じ陽性クラスかを照らすため)
    row = {
        "rows": int(y.shape[0]), "hit": int((actual & chosen).sum()),
        "miss": int((actual & ~chosen).sum()),
        "false_alarm": int((~actual & chosen).sum()),
        "pass": int((~actual & ~chosen).sum()), "positive": POSITIVE_CLASS,
        "threshold": THRESHOLD,
    }
    save_evaluation(
        experiment, f"outcomes_{split}", [row], split,
        description=f"{TRIVIAL_SPLITS[split]}の分割で、陽性クラス "
        f"({name}) について、正解と答えの組み合わせごとに数えた"
        f"行の数。{rule}。hit は正解も答えも陽性クラス、miss は正解だけ"
        "が陽性クラス (見逃し)、false_alarm は答えだけが陽性クラス "
        "(空振り)、pass はどちらも陽性クラスでない行。threshold は答え"
        "を決めた確率の境目 (無ければ null)。"
    )


def act_rows(positive: torch.Tensor) -> torch.Tensor:
    """
    陽性クラスの確率と境目 (THRESHOLD) から, 行動する行を決める関数

    Parameters
    ----------
    positive: torch.Tensor
        行ごとの陽性クラスの確率

    Returns
    ----------
    chosen: torch.Tensor
        行動する行の目印 (推論の段階と同じ境目. 「振り分ける」は境目以上,
        「対象を選ぶ」は境目より大きい確率)
    """
    chosen = positive >= THRESHOLD if THRESHOLD_INCLUSIVE else (
        positive > THRESHOLD
    )

    return chosen


def decision_losses(act: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """
    行ごとに, 行動したかと正解から, 問題で決めた損得を求める関数

    Parameters
    ----------
    act: torch.Tensor
        行動した行の目印
    actual: torch.Tensor
        正解が陽性クラスの行の目印

    Returns
    ----------
    values: torch.Tensor
        「振り分ける」は損 (見逃しは見逃しの損, 空振りは空振りの損),
        「対象を選ぶ」は得 (行動した行で, 価値 × 効果 × 当たりか − 費用.
        行動しない行は 0)
    """
    act, actual = act.double(), actual.double()
    if DECISION_COSTS["type"] == "triage":
        values = (DECISION_COSTS["miss_cost"] * actual * (1 - act)
                  + DECISION_COSTS["false_alarm_cost"] * (1 - actual) * act)
    else:
        worth = DECISION_COSTS["value"] * DECISION_COSTS["effect"]
        values = (worth * actual - DECISION_COSTS["cost"]) * act

    return values


def save_decision(
    experiment: Experiment, split: str, probability: torch.Tensor,
    y: torch.Tensor, dataset: Dataset, current: Optional[dict],
    added: Optional[list] = None
) -> None:
    """
    モデルの答えどおりに行動した損得と比べる相手の損得の差を, 損の差の
    表 (evaluations/decision_<分割>.json. 1 行が 1 つの相手) に書く関数

    行動は推論の段階と同じ境目 (THRESHOLD) で決める. 相手はいつも行動
    する場合, いつも行動しない場合, 今のやり方 (比べられる場合. 今の
    やり方の値が分かる行だけで数える), 足した相手 (相手の確率から
    同じ境目で行動を決める). 2 クラスで陽性クラスがクラスに
    無ければ, 数えられなかった理由だけの 1 行を書く (save_uncounted).
    損得が数で決まらないか, 行が無ければ書かない

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ に書く)
    split: str
        評価した分割 (test か valid)
    probability: torch.Tensor
        クラスごとの確率 (行の数, クラスの数)
    y: torch.Tensor
        正解のクラス番号
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前)
    current: Optional[dict]
        今のやり方 (分割ごとの選んだクラスの番号 splits と, 表に書く呼び方
        label)
    added: Optional[list] = None
        save_trivial の added (相手の名前, 同じ分割の相手の出力と相手の
        種類の組)

    Returns
    ----------
    None
    """
    # 損得と境目が決まり, 陽性クラスがクラスにある場合だけ
    if DECISION_COSTS is None or THRESHOLD is None or y.shape[0] == 0:
        return
    number = positive_number(dataset)
    if number is None:
        save_uncounted(experiment, split, int(y.shape[0]),
                       *class_reason(dataset))
        return
    actual = y == number
    model = decision_losses(act_rows(probability[:, number]), actual)

    # いつも行動する相手と, いつも行動しない相手
    always, never = ALWAYS_NAMES
    better = "lower" if DECISION_COSTS["type"] == "triage" else "higher"
    rows = [
        decision_row(model, decision_losses(torch.ones_like(actual), actual),
                     always, better, "constant"),
        decision_row(model, decision_losses(torch.zeros_like(actual),
                                            actual), never, better,
                     "constant"),
    ]

    # 今のやり方は, 値が分かる行だけで数える
    found = (current or {}).get("splits", {}).get(split)
    if found is not None and bool(found.notna().any()):
        keep = torch.tensor(found.notna().to_numpy())
        base = torch.tensor(found[found.notna()].to_numpy(dtype="int64"))
        rows.append(decision_row(
            model[keep], decision_losses(base == number, actual[keep]),
            current["label"], better, "current"
        ) | compared_part(current, split, int(keep.sum())))

    # 足した相手 (同じ行で数えた出力)
    for name, rival, kind in added or []:
        chosen = act_rows(nn.Softmax(dim=1)(rival)[:, number])
        rows.append(decision_row(model, decision_losses(chosen, actual),
                                 name, better, kind))
    kind = "損" if DECISION_COSTS["type"] == "triage" else "得"
    save_evaluation(
        experiment, f"decision_{split}", rows, split,
        description=f"問題の設定で決めた損得で数えた{kind}の表です。"
        f"{TRIVIAL_SPLITS[split]}の分割で数えました。value はモデルの答え"
        f"どおりに行動した{kind}の合計、"
        f"trivial_value は相手の{kind}の合計。diff_mean と diff_sd は行ごと"
        "の差 (モデル − 相手) の平均と標準偏差、diff_counts は差の値と行の"
        f"数の組。1 行が 1 つの相手です。{current_note(rows, current)}"
    )
$baseline
'''

# 問題の設定で答えた損得で数えられなかった理由を書く関数 (分類のテンプレートと, 書き
# 出すときに数えられないと分かった回帰のテンプレートで使う)
UNCOUNTED_STEP = '''


def save_uncounted(
    experiment: Experiment, split: str, count: int, reason: str, advice: str
) -> None:
    """
    問題の設定で答えた損得で数えられなかった理由を, 損の差の表
    (evaluations/decision_<分割>.json) に理由だけの 1 行で書く関数

    ML-Quest の判定が読み, 指標で比べただけの結果を「上回りました」と
    言わず, 数えていないことと次にすることを判定の文に足す

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ と train.log に書く)
    split: str
        評価した分割 (test か valid)
    count: int
        分割の行の数
    reason: str
        数えられなかった理由
    advice: str
        数えられるようにするために, 次にすること

    Returns
    ----------
    None
    """
    experiment.logger.info(
        f"{split}: 問題の設定で答えた損得では数えていません: {reason}{advice}"
    )
    save_evaluation(
        experiment, f"decision_{split}",
        [{"rows": count, "reason": reason, "next": advice}], split,
        description="問題の設定で答えた損得で数えられなかった理由です。"
        "reason は理由、next は次にすることです。"
    )
'''

# 書き出すときに数えられないと分かった理由の定数と, それを書く呼び出し
UNCOUNTED_NOTE = '''

# 問題の設定で答えた損得で数えられない理由と, 次にすること
UNCOUNTED_REASON = $reason
UNCOUNTED_NEXT = $advice
'''
UNCOUNTED_CALL = """
    attempt(experiment, "問題の設定の損得で数えた差", save_uncounted,
            experiment, split, int(y.shape[0]), UNCOUNTED_REASON,
            UNCOUNTED_NEXT)"""

# 損得と制約に直すところを残したまま書き出したときと, データを入れずに損得か
# 今ある量を列の名前で書いたときの, 損得で数えられない理由と次にすること
DROPPED_UNCOUNTED = (
    "損得と制約の答えに直すところを残したまま、学習のプロジェクトを書き出し"
    "ています。",
    "答えを直して学習のプロジェクトを書き出し直してから、学習し直してくださ"
    "い。"
)
NO_DATA_UNCOUNTED = (
    "{what}を列の名前で書いていますが、学習のプロジェクトに元のデータが入っ"
    "ていません。",
    "問題の設定にデータを入れて学習のプロジェクトを書き出し直してから、学習"
    "し直してください。"
)

# 学習の後の評価で損得を数える意思決定の型と, 損得を答えても数える仕組みが
# まだ無い書き方の理由 (判定の文に出す)
COUNTED_DECISIONS = ("quantity", "select", "triage")
UNCOUNTABLE = {
    "uplift": "行動の効果を確率の差で書いた「対象を選ぶ」課題は、まだ損得で数え"
    "られません。",
    "content": "画像や文などの中身から学ぶ課題で、列の名前で書いた損得はまだ"
    "数えられません。",
}

# 損の差の表の 1 行を作る関数 (分類のテンプレートと, 量を決める型の回帰のテンプレート
# で使う. 数え方 DECISION_UNIT はそれぞれのテンプレートが書く)
DECISION_ROW = '''

# 損の差の表に差の値ごとの行の数を書く, 値の種類の上限
MAX_DIFF_KINDS = 64


def decision_row(
    model: torch.Tensor, rival: torch.Tensor, name: str, better: str,
    kind: str
) -> dict:
    """
    モデルの答えどおりの損得と, 相手の損得から, 損の差の表の 1 行を作る
    関数

    Parameters
    ----------
    model: torch.Tensor
        行ごとの, モデルの答えどおりに行動した損得
    rival: torch.Tensor
        行ごとの, 相手の損得 (model と同じ行)
    name: str
        相手の名前
    better: str
        損は lower, 得は higher
    kind: str
        相手の種類 (constant, current, before, head,
        no_prediction)

    Returns
    ----------
    row: dict
        rows, value, trivial_name, trivial_kind, trivial_value, diff_mean,
        diff_sd
        (n − 1 で割る. 1 行なら None), diff_counts (差の値と行の数の組の
        並びを JSON の文字にしたもの. 値は小数 9 桁に丸める. 値の種類が
        MAX_DIFF_KINDS を超えれば None), better, unit
    """
    # 行ごとの差 (モデル − 相手) と, 差の値ごとの行の数
    diff = model - rival
    values, counts = torch.unique(torch.round(diff, decimals=9),
                                  return_counts=True)
    pairs = None
    if values.numel() <= MAX_DIFF_KINDS:
        # 評価の表の値は数か文字なので, 並びは JSON の文字にする
        pairs = "[" + ", ".join(
            f"[{float(value)!r}, {int(count)}]"
            for value, count in zip(values, counts)
        ) + "]"
    row = {
        "rows": int(diff.shape[0]), "value": float(model.sum()),
        "trivial_name": name, "trivial_kind": kind,
        "trivial_value": float(rival.sum()),
        "diff_mean": float(diff.mean()),
        "diff_sd": float(diff.std()) if diff.shape[0] > 1 else None,
        "diff_counts": pairs,
        "better": better,
        "unit": DECISION_UNIT,
    }

    return row
'''

# 損得の値が分かる行だけで数えた損の差の表の行に足す列を決める関数 (損得を
# 列の名前で書いた分類のテンプレートと, 量を決める型の回帰のテンプレートで使う)
LEFT_PART = '''


def left_part(
    usable: np.ndarray, left: str, current: Optional[dict] = None,
    split: str = "", keep: Optional[np.ndarray] = None
) -> dict:
    """
    分割の全ての行で数えていないときに, 損の差の表の行に足す列を返す関数

    Parameters
    ----------
    usable: np.ndarray
        分割の行ごとの, 損得の値が分かる行か
    left: str
        損得の値が分からない行がどんな行かの文
    current: Optional[dict] = None
        今のやり方の行なら, save_trivial の current
    split: str = ""
        今のやり方の行なら, 評価した分割 (test か valid)
    keep: Optional[np.ndarray] = None
        今のやり方の行なら, 損得の値が分かる行ごとの, 今のやり方の値も
        分かる行か

    Returns
    ----------
    part: dict
        分割の行の数 (split_rows) と, 数えない行がどんな行かの文
        (left_out). 全ての行で数えれば空
    """
    whole = bool(usable.all())
    if current is not None and whole:
        return compared_part(current, split, int(keep.sum()))
    if whole:
        return {}
    if current is not None and not keep.all():
        left = f"{left}と、{current['left_out'][split]}"
    part = {"split_rows": len(usable), "left_out": left}

    return part
'''

# 量を決める型の回帰のテンプレート: 推論の段階と同じ決め方で置く量を決め, 損の差の
# 表を書く関数 (training_script が損得の定数を入れて body の後ろに足す)
QUANTITY_STEP = '''

# 問題で決めた量の損得 (1 単位足りないときの損 under_cost, 1 単位余った
# ときの損 over_cost, 今ある量 stock, 量の刻み step). 損の差の表
# (evaluations/decision_<分割>.json) を書くのに使う. 刻みの他は列の名前でも
# 書け, 行ごとの値は元のデータの同じ行から読む
QUANTITY_COSTS = $costs

# 損の差の表の行の数え方 (問題で答えた対象の数え方. 無ければ None)
DECISION_UNIT = $unit


def possible_values(
    model: nn.Module, dataset: Dataset, x: torch.Tensor, center: float,
    scale: float, distribution: bool
) -> np.ndarray:
    """
    行ごとのありうる実際の値 (1 % から 99 % の点) を, 推論の段階と同じ
    やり方で求める関数

    分布のテンプレートはモデルが出した水準ごとの分位点から求め, 他は予測と, 検証用
    の分割で測った予測誤差の分位点から求める (ML-Inference が推論パッケージ
    を作るときに測る予測誤差と同じ行と同じ関数)

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル (分布のテンプレートは 0.5 の分位点を返す MedianModel)
    dataset: Dataset
        ML-EDA のデータセット
    x: torch.Tensor
        量を決める行の特徴量
    center: float
        目的の値の中心 (学習用の平均)
    scale: float
        目的の値の幅 (学習用の標準偏差)
    distribution: bool
        出力の形が分布のテンプレートか (model は MedianModel)

    Returns
    ----------
    values: np.ndarray
        (行の数, 99) のありうる実際の値 (元の単位)
    """
    # 分布: 行ごとに小さい順に並べた分位点の, 1 % から 99 % への直線の補い
    if distribution:
        levels = model.levels
        with torch.no_grad():
            found = restored(dataset, feed(model.model, x) * scale
                             + center).double().numpy()
        found = np.sort(found, axis=1)
        grid = np.arange(1, 100) / 100
        values = np.vstack([
            np.interp(grid, np.asarray(levels, dtype=float), row)
            for row in found
        ]) if len(found) else np.zeros((0, len(grid)))
        return values

    # 点の予測: 検証用の分割の先頭の行で測った予測誤差の分位点
    x_valid, _ = dataset.tensors("valid")
    rows = min(len(x_valid), UNCERTAINTY_ROWS)
    with torch.no_grad():
        prediction = restored(dataset, feed(model, x).squeeze(-1) * scale
                              + center).double()
        measured = restored(dataset, feed(model, x_valid[:rows]).squeeze(-1)
                            * scale + center).double()
    quantiles = residual_quantiles(
        measured.numpy(),
        true_values(dataset, "valid")[:rows].double().numpy()
    )
    kind = quantiles["kind"]
    values = outcomes(prediction.numpy(), kind,
                      np.asarray(quantiles[kind], dtype=float))

    return values


def quantity_amounts(
    frame: pd.DataFrame
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    行ごとの損と今ある量と, 量を決められる行の目印を, 推論の段階と同じ関数
    で返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        列の名前で書いた項目の, 行ごとの値 (payoff_values. 全て数で書いた
        なら, 行の数だけを使う)

    Returns
    ----------
    found: tuple[dict[str, np.ndarray], np.ndarray]
        量を決められる行の under_cost, over_cost, stock と, frame の行ごと
        の, 量を決められる行か (値が無いか負の行は決めない)
    """
    values, missing = amounts_of(
        frame, {"type": "quantity", **QUANTITY_COSTS}
    )
    found = ({name: value[~missing] for name, value in values.items()},
             ~missing)

    return found


def placed_levels(
    possible: np.ndarray, amounts: dict[str, np.ndarray]
) -> np.ndarray:
    """
    ありうる実際の値から, 推論の段階と同じ決め方で置く量を決める関数

    損の比 τ = under / (under + over) を百分位に丸めた点を目指し, 今ある
    量に足す量を刻みにそろえる (ML-Inference の decide_quantity と同じ)

    Parameters
    ----------
    possible: np.ndarray
        (行の数, 99) のありうる実際の値
    amounts: dict[str, np.ndarray]
        行ごとの損と今ある量 (quantity_amounts)

    Returns
    ----------
    level: np.ndarray
        行ごとの置いた量 (今ある量 + 足す量)
    """
    # 足りない損が 0 の行は足さない
    under, over = amounts["under_cost"], amounts["over_cost"]
    stock = amounts["stock"]
    goal = possible[np.arange(len(possible)), quantile_index(amounts)]
    action = best_amount(goal, stock, QUANTITY_COSTS["step"], possible,
                         under, over)
    level = stock + np.where(under <= 0, 0.0, action)

    return level


def quantile_index(amounts: dict[str, np.ndarray]) -> np.ndarray:
    """
    置く量の目指す点 (1 % から 99 % の点の並びの番号) を返す関数

    Parameters
    ----------
    amounts: dict[str, np.ndarray]
        行ごとの損と今ある量 (quantity_amounts)

    Returns
    ----------
    index: np.ndarray
        行ごとの, 損の比 τ を百分位に丸め, 1 % から 99 % に収めた点の番号
        (0 から)
    """
    under, over = amounts["under_cost"], amounts["over_cost"]
    tau = under / np.maximum(under + over, 1e-12)
    index = np.clip(np.round(tau * 100).astype(int), 1, 99) - 1

    return index


def rounded_level(
    value: np.ndarray, amounts: dict[str, np.ndarray]
) -> np.ndarray:
    """
    答えた量どおりに置く量を, 今ある量と刻みにそろえる関数

    Parameters
    ----------
    value: np.ndarray
        行ごとの答えた量
    amounts: dict[str, np.ndarray]
        行ごとの損と今ある量 (quantity_amounts)

    Returns
    ----------
    level: np.ndarray
        今ある量 + 足す量 (答えた量から今ある量を引いた量を刻みで丸め, 0
        より下は 0. ML-Inference の予測の値どおりに置くやり方と同じ)
    """
    stock, step = amounts["stock"], QUANTITY_COSTS["step"]
    level = stock + np.maximum(np.round((value - stock) / step) * step, 0)

    return level


def quantity_losses(
    level: np.ndarray, y: torch.Tensor, amounts: dict[str, np.ndarray]
) -> torch.Tensor:
    """
    置いた量と実際の値から, 行ごとの損を求める関数

    Parameters
    ----------
    level: np.ndarray
        行ごとの置いた量
    y: torch.Tensor
        行ごとの実際の値
    amounts: dict[str, np.ndarray]
        行ごとの損と今ある量 (quantity_amounts)

    Returns
    ----------
    values: torch.Tensor
        行ごとの損 (足りない量 × under_cost + 余った量 × over_cost)
    """
    values = torch.from_numpy(quantity_cost(
        np.asarray(level, dtype=float), y.double().numpy(),
        amounts["under_cost"], amounts["over_cost"]
    ))

    return values


def quantile_rival(
    y_train: torch.Tensor, amounts: dict[str, np.ndarray]
) -> tuple[np.ndarray, str, str, Optional[float]]:
    """
    予測を使わずに, 学習用の分位点から量を決める相手を返す関数

    目指す点の水準がどの行も同じなら, 常に学習用の分位点 (同じ水準) を
    答える場合. 行ごとに違えば, 学習用の分位点からモデルと同じ決め方で行
    ごとに決める場合 (いつも同じ量を答える相手だと, 何も学べていないモデル
    でも, 行ごとの損に合わせて量を変えるだけで勝つため)

    Parameters
    ----------
    y_train: torch.Tensor
        学習用の分割の実際の値
    amounts: dict[str, np.ndarray]
        行ごとの損と今ある量 (quantity_amounts)

    Returns
    ----------
    rival: tuple[np.ndarray, str, str, Optional[float]]
        行ごとの置いた量, 相手の名前, 種類 (constant か no_prediction),
        いつも答える値 (丸めない数. 名前の値は有効数字 4 桁に丸まるため.
        行ごとに違えば None)
    """
    index = quantile_index(amounts)
    points = np.percentile(y_train.double().numpy(), np.arange(1, 100))
    if (index == index[0]).all():
        answer = float(points[index[0]])
        rival = (
            rounded_level(np.full(len(index), answer), amounts),
            f"常に学習用データの {index[0] + 1}% 分位点 ({answer:.4g}) を"
            "答える場合", "constant", answer
        )
        return rival
    rival = (
        placed_levels(np.tile(points, (len(index), 1)), amounts),
        "予測を使わずにいつもの量の分布だけで決める場合", "no_prediction",
        None
    )

    return rival


def save_quantity(
    model: nn.Module, dataset: Dataset, experiment: Experiment, split: str,
    y: torch.Tensor, y_train: torch.Tensor, center: float, scale: float,
    current: Optional[dict], distribution: bool,
    named: Optional[dict] = None
) -> None:
    """
    推論の段階と同じ決め方で置いた量の損と, 比べる相手の損の差を, 損の差
    の表 (evaluations/decision_<分割>.json. 1 行が 1 つの相手) に書く関数

    相手は予測を使わずに学習用の分位点から決める場合 (quantile_rival) と,
    今のやり方 (比べられる場合. 今のやり方の値が分かる行だけで
    数え, 今ある量より少なければ今ある量). 正解の列が複数か, 行が無ければ
    書かない

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (evaluations/ に書く)
    split: str
        評価した分割 (test か valid)
    y: torch.Tensor
        分割の実際の値
    y_train: torch.Tensor
        学習用の分割の実際の値
    center: float
        目的の値の中心 (学習用の平均)
    scale: float
        目的の値の幅 (学習用の標準偏差)
    current: Optional[dict]
        今のやり方 (分割ごとの置いた量 splits と, 表に書く呼び方 label)
    distribution: bool
        出力の形が分布のテンプレートか (model は MedianModel)
    named: Optional[dict] = None
        損か今ある量を列の名前で書いたときの, 行ごとの値 amounts と, 表に
        書く文 (payoff_words). 全て数で書いたなら None

    Returns
    ----------
    None
    """
    # 正解の列が 1 つで, 行がある場合だけ (推論の段階も量を決めない)
    if y.ndim != 1 or y.shape[0] == 0:
        return

    # 行ごとの損と今ある量の値が分かる行だけで数える
    amounts, usable = quantity_amounts(
        pd.DataFrame(index=range(len(y))) if named is None
        else named["amounts"]
    )
    x, _ = dataset.tensors(split)
    model = model.cpu().eval()
    possible = possible_values(model, dataset, x, center, scale,
                               distribution)[usable]
    y = y[torch.tensor(usable)]
    losses = quantity_losses(placed_levels(possible, amounts), y, amounts)
    level, name, kind, answer = quantile_rival(y_train, amounts)
    words = named or {}
    left = words.get("left", "")
    rows = [decision_row(
        losses, quantity_losses(level, y, amounts), name, "lower", kind
    ) | {"trivial_answer": answer, **left_part(usable, left)}]

    # 今のやり方 (値が分かる行だけで数える)
    found = (current or {}).get("splits", {}).get(split)
    if found is not None and bool(found[usable].notna().any()):
        found = found[usable]
        keep = found.notna().to_numpy()
        part = {name: value[keep] for name, value in amounts.items()}
        base = np.maximum(found[keep].to_numpy(dtype="float64"),
                          part["stock"])
        kept = torch.tensor(keep)
        rows.append(decision_row(
            losses[kept], quantity_losses(base, y[kept], part),
            current["label"], "lower", "current"
        ) | {"trivial_answer": None,
             **left_part(usable, left, current, split, keep)})
    if named is not None:
        rows = [{**row, "where": f"{named['where']}{TRIVIAL_SPLITS[split]}の"}
                for row in rows]
    save_evaluation(
        experiment, f"decision_{split}", rows, split,
        description="問題の設定で決めた損得で数えた損の表です。"
        f"{TRIVIAL_SPLITS[split]}の分割{words.get('counted', '')}で数えまし"
        "た。value はモデルの答えから推論の段階と同じ決め方で置いた量の損の"
        "合計、trivial_value は相手の損の合計。diff_mean と diff_sd は行ごと"
        "の差 (モデル − 相手) の平均と標準偏差、diff_counts は差の値と行の数"
        f"の組。1 行が 1 つの相手です。{current_note(rows, current)}"
    )
'''

# 損か今ある量を列の名前で書いた量のテンプレート: 行ごとの値を元のデータの同じ行から
# 読んでから, 損の差の表を書く関数 (PAYOFF_VALUES と QUANTITY_STEP の後ろに
# 足す)
COLUMN_QUANTITY_STEP = '''


def save_column_quantity(
    model: nn.Module, dataset: Dataset, experiment: Experiment, split: str,
    y: torch.Tensor, y_train: torch.Tensor, center: float, scale: float,
    current: Optional[dict], distribution: bool
) -> None:
    """
    損か今ある量を列の名前で書いた問題で, 行ごとの値を元のデータから読んで
    損の差の表を書く関数. 数えられる行が無いか, 行ごとの値が決まらなければ,
    数えられなかった理由だけの 1 行を書く (save_uncounted)

    Parameters
    ----------
    model: nn.Module
        学習した後のモデル
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (evaluations/ と train.log に書く)
    split: str
        評価した分割 (test か valid)
    y: torch.Tensor
        分割の実際の値
    y_train: torch.Tensor
        学習用の分割の実際の値
    center: float
        目的の値の中心 (学習用の平均)
    scale: float
        目的の値の幅 (学習用の標準偏差)
    current: Optional[dict]
        今のやり方 (save_quantity と同じ)
    distribution: bool
        出力の形が分布のテンプレートか (model は MedianModel)

    Returns
    ----------
    None
    """
    count = int(y.shape[0])
    if count == 0:
        return
    try:
        amounts = payoff_values(dataset, split)
    except NotComparable as error:
        save_uncounted(experiment, split, count, *error.args)
        return
    if not quantity_amounts(amounts)[1].any():
        save_uncounted(experiment, split, count, *unusable_reason(split))
        return
    save_quantity(model, dataset, experiment, split, y, y_train, center,
                  scale, current, distribution,
                  {"amounts": amounts, **payoff_words()})
'''

# 量の損の差の表を書く呼び出しと, そのための読み込み (ML-Inference の
# 推論パッケージが予測誤差を測る関数と, 量を決める関数)
QUANTITY_CALL = '''
    attempt(experiment, "問題の設定の損得で数えた差", $save,
            model, dataset, experiment, split, y, y_train, center, scale,
            current, $distribution)'''
QUANTITY_IMPORTS = '''
from ml_inference.decision import (
    amounts_of, best_amount, outcomes, quantity_cost
)
from ml_inference.uncertainty import UNCERTAINTY_ROWS, residual_quantiles'''

# 損得を列の名前で書いたテンプレート: 行ごとの損得の値を元のデータの同じ行から読む
# 関数と, その文 (training_script が body の後ろに足す. 行のそろえは ALIGN の
# 関数)
PAYOFF_VALUES = '''

# 損得を列の名前で書いた項目の列 (行ごとの値は, 元のデータの同じ行から読む)
# と, その呼び方
PAYOFF_COLUMNS = $columns
PAYOFF_WHAT = $what


def payoff_values(dataset: Dataset, split: str) -> pd.DataFrame:
    """
    分割の行ごとに, 損得を書いた列の値を元のデータの同じ行から読む関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        分割の名前

    Returns
    ----------
    values: pd.DataFrame
        分割の行の順の損得の列の値 (数にできない値と, 0 埋めで足した行の値は
        欠損)

    Raises
    ----------
    NotComparable
        目的変数が問題の設定と違う場合, 行の集計でまとめる行の中で損得の値が
        違う場合と, 元のデータとデータセットが合わない場合
    Exception
        元のデータが無いか, 読めない場合 (できていない評価として残す)
    """
    if dataset.target != TARGET:
        raise NotComparable(
            f"データセットの目的変数 ({dataset.target}) が、問題の設定の目的"
            f"変数 ({TARGET}) と違います。",
            "目的変数を同じ列にしてデータセットを書き出し直してから、学習し"
            "直してください。"
        )

    # 元のデータを読む. 読めないエラーは受け止めない (損得で数えられなかった
    # のに, 指標だけで「上回りました」と判定しないように, できていない評価と
    # して残すため)
    data = load_data(DATA_FILE, loader=LOADER, **OPTIONS)
    source = data.frame.reset_index(drop=True)
    for column in PAYOFF_COLUMNS:
        if is_mixed(dataset, source, column):
            raise NotComparable(
                f"{PAYOFF_WHAT}の列「{column}」が、行の集計で集計する列に入っておらず"
                "、まとめる行の中で値が違います。",
                f"集計する列に「{column}」を足してデータセットを書き出し直し"
                "てから、学習し直してください。"
            )

    # 表を整える手順があれば, 整えた表の損得の列 (数にする) から, 分割の行の
    # 値を読む. 0 埋めで足した行の損得は分からないので欠損にする
    frame, shaped = shaped_frame(dataset, source)
    payoffs = frame[PAYOFF_COLUMNS].apply(pd.to_numeric, errors="coerce")
    for column in PAYOFF_COLUMNS if shaped else []:
        payoffs = blanked(
            payoffs, filled_rows(dataset, source, frame, column), column
        )
    rows = source_rows(dataset, data, frame)[split]
    values = payoffs.iloc[rows].reset_index(drop=True)

    return values


def usable_columns() -> str:
    """
    どの列に, どの範囲の数を入れれば損得で数えられるかの文を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    text: str
        「<列>」に 0 以上の数 (防げる割合の列は 0 から 1 の数) を「、」で
        つないだ文
    """
    text = "、".join(
        f"「{column}」に {'0 から 1 の数' if share else '0 以上の数'}"
        for column, share in (
            (column, column == DECISION.get("effect"))
            for column in PAYOFF_COLUMNS
        )
    )

    return text


def unusable_reason(split: str) -> tuple[str, str]:
    """
    どの行でも損得の値が分からないときの, 理由と次にすることを返す関数

    Parameters
    ----------
    split: str
        評価した分割 (test か valid)

    Returns
    ----------
    found: tuple[str, str]
        理由と, 次にすること
    """
    found = (
        f"{TRIVIAL_SPLITS[split]}のどの行でも、{PAYOFF_WHAT}の列に使える値が"
        "入っていません。",
        f"元のデータの{usable_columns()}を入れて、{REWRITE}"
    )

    return found


def payoff_words() -> dict[str, str]:
    """
    損得の値が分かる行だけで数えたことを, 損の差の表に書く文を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    words: dict[str, str]
        数えた行の呼び方 (where. 後ろに分割の名前), 数えない行がどんな行か
        (left), 表の説明に入れる文 (counted. 「の分割」の後ろ)
    """
    names = f"{PAYOFF_WHAT}の列 ({', '.join(PAYOFF_COLUMNS)})"
    words = {
        "where": f"{PAYOFF_WHAT}の値が分かる",
        "left": f"{PAYOFF_WHAT}の列 ({'、'.join(PAYOFF_COLUMNS)}) の値が無い"
        "か、使えない値の行",
        "counted": f"のうち、{names} の値が元のデータから分かる行で、行ごとの"
        "値",
    }

    return words
'''

# 損得を列の名前で書いた分類のテンプレート: 推論の段階と同じ関数で行動と損得を決めて,
# 損の差の表を書く関数 (PAYOFF_VALUES の後ろに足す)
PAYOFF_STEP = '''

# 損の差の表で使わない件数と費用の上限 (損得を数で書いた問題の表と同じ)
PAYOFF_LIMITS = ("budget", "budget_cost", "capacity")


def payoff_losses(
    flag: np.ndarray, part: pd.DataFrame, decision: dict,
    actual: np.ndarray
) -> torch.Tensor:
    """
    行動したかと正解から, 行ごとの損得を推論の段階と同じ関数で求める関数

    Parameters
    ----------
    flag: np.ndarray
        行動した行の目印
    part: pd.DataFrame
        数える行の損得の列の値
    decision: dict
        意思決定の決め方
    actual: np.ndarray
        正解が陽性クラスの行の目印

    Returns
    ----------
    values: torch.Tensor
        「振り分ける」は損 (見逃しは見逃しの損, 空振りは空振りの損),
        「対象を選ぶ」は得 (行動した行で, 価値 × 効果 × 当たりか − 費用)
    """
    # ML-Inference の realized は得を正, 損を負で返す
    found = realized(decision["type"], flag, part, decision, actual)
    if decision["type"] == "triage":
        found = -found
    values = torch.from_numpy(np.asarray(found, dtype="float64"))

    return values


def decided_actions(
    probability: np.ndarray, part: pd.DataFrame, decision: dict
) -> np.ndarray:
    """
    陽性クラスの確率から, 行動する行を推論の段階と同じ関数で決める関数

    Parameters
    ----------
    probability: np.ndarray
        行ごとの陽性クラスの確率
    part: pd.DataFrame
        数える行の損得の列の値
    decision: dict
        意思決定の決め方

    Returns
    ----------
    act: np.ndarray
        行動する行の目印
    """
    decide = decide_triage if decision["type"] == "triage" else decide_select
    frame = part.assign(**{f"p:{decision['positive']}": probability})
    columns, _ = decide(None, frame, decision, np.ones(len(part), dtype=bool))
    act = columns["action"].astype(bool)

    return act


def save_column_decision(
    dataset: Dataset, experiment: Experiment, split: str,
    probability: torch.Tensor, y: torch.Tensor, y_train: torch.Tensor,
    current: Optional[dict]
) -> None:
    """
    損得を列の名前で書いた問題で, 損の差の表 (evaluations/decision_<分割>
    .json. 1 行が 1 つの相手) を書く関数

    行ごとの損得で, モデルの答えどおりに行動した損得と, 相手の損得を数える.
    差はその行ごとの差 (モデル − 相手). 行動と損得は推論の段階と同じ関数
    (ML-Inference の decide_triage, decide_select と realized) で決める.
    数えるのは損得の値が元のデータから分かり, 推論の段階が決める行
    (amounts_of で欠けていない行) だけ. 相手はいつも行動する場合,
    いつも行動しない場合, 予測を使わずに決める場合 (どの行の確率も学習用の
    当たりの割合にして, モデルと同じ決め方で行動を決める. 損得が行ごとに
    違うと, 何も学べていないモデルでも, 損得に合わせて行動を変えるだけで,
    いつも同じ行動をとる相手に勝つため) と, 今のやり方 (比べられる場合.
    数えた行のうち今のやり方の値が分かる行だけ). 数えられる行が無いか, 損得の
    値が決まらなければ, 数えられなかった理由だけの 1 行を書く
    (save_uncounted)

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット
    experiment: Experiment
        実験 (evaluations/ と train.log に書く)
    split: str
        評価した分割 (test か valid)
    probability: torch.Tensor
        クラスごとの確率 (行の数, クラスの数)
    y: torch.Tensor
        正解のクラス番号
    y_train: torch.Tensor
        学習用の分割の正解のクラス番号
    current: Optional[dict]
        今のやり方 (分割ごとの選んだクラスの番号 splits と, 表に書く呼び方
        label)

    Returns
    ----------
    None
    """
    # 2 クラスで陽性クラスがクラスにあり, 損得の列の値が決まる場合だけ
    count = int(y.shape[0])
    if count == 0:
        return
    number = positive_number(dataset)
    try:
        if number is None:
            raise NotComparable(*class_reason(dataset))
        found = payoff_values(dataset, split)
    except NotComparable as error:
        save_uncounted(experiment, split, count, *error.args)
        return

    # 推論の段階が決める行 (損得が欠けておらず, 範囲の中の行)
    decision = {key: value for key, value in DECISION.items()
                if key not in PAYOFF_LIMITS}
    _, missing = amounts_of(found, decision)
    usable = ~missing
    if not usable.any():
        save_uncounted(experiment, split, count, *unusable_reason(split))
        return
    part = found[usable].reset_index(drop=True)
    actual = (y.numpy() == number)[usable]

    # モデルの答えどおりの行動 (推論の段階と同じ行ごとの境目)
    better = "lower" if decision["type"] == "triage" else "higher"
    act = decided_actions(probability[:, number].double().numpy()[usable],
                          part, decision)
    model = payoff_losses(act, part, decision, actual)

    # いつも行動する相手, いつも行動しない相手と, どの行の確率も学習用の
    # 当たりの割合にして, モデルと同じ決め方をする相手
    always, never = ALWAYS_NAMES
    every = np.ones(len(part), dtype=bool)
    rate = float((y_train == number).double().mean())
    usual = (f"予測を使わずにいつもの「{decision['positive']}」の割合 "
             f"({rate:.1%}) だけで決める場合")
    rows = [
        decision_row(model, payoff_losses(flag, part, decision, actual),
                     name, better, kind)
        for name, kind, flag in (
            (always, "constant", every), (never, "constant", ~every),
            (usual, "no_prediction",
             decided_actions(np.full(len(part), rate), part, decision)),
        )
    ]
    words = payoff_words()
    rows = [{**row, **left_part(usable, words["left"])} for row in rows]

    # 今のやり方は, 数えた行のうち値が分かる行だけで数える
    base = (current or {}).get("splits", {}).get(split)
    if base is not None:
        base = base[usable].reset_index(drop=True)
        keep = base.notna().to_numpy()
        if keep.any():
            chosen = base[keep].to_numpy(dtype="int64") == number
            row = decision_row(
                model[torch.tensor(keep)],
                payoff_losses(chosen, part[keep].reset_index(drop=True),
                              decision, actual[keep]),
                current["label"], better, "current"
            )
            rows.append(row | left_part(usable, words["left"], current,
                                        split, keep))
    where = f"{words['where']}{TRIVIAL_SPLITS[split]}の"
    for row in rows:
        row["where"] = where
    kind = "損" if decision["type"] == "triage" else "得"
    save_evaluation(
        experiment, f"decision_{split}", rows, split,
        description=f"問題の設定で決めた損得で数えた{kind}の表です。"
        f"{TRIVIAL_SPLITS[split]}の分割{words['counted']}で数えました。"
        "value はモデルの答えどおりに行動した"
        f"{kind}の合計、trivial_value は相手の{kind}の合計。diff_mean と "
        "diff_sd は行ごとの差 (モデル − 相手) の平均と標準偏差、"
        "diff_counts は差の値と行の数の組。1 行が 1 つの相手です。"
        f"{current_note(rows, current)}"
    )
'''

# 損得を列の名前で書いた問題の損の差の表を書く呼び出しと, そのための読み込み
# (ML-Inference の推論の段階が行動と損得を決める関数)
PAYOFF_CALL = (
    "    attempt(experiment, \"問題の設定の損得で数えた差\", "
    "save_column_decision,\n"
    "            dataset, experiment, split, probability, y, y_train, "
    "current)\n"
)
PAYOFF_IMPORTS = '''
from ml_inference.decision import (
    amounts_of, decide_select, decide_triage, realized
)'''

# 学習済みの重みを元に学ぶときの学習のスクリプトの関数 (学習済みの重みを読むノードと,
# 作り方に合わせた学習するパラメータ)
BASED_STEP = '''

# 作り方 (学習済みの重みを元に学ぶ. head は頭だけ, partial は一部, finetune
# は全体を学習する)
METHOD = $method
METHOD_LABEL = $label


def based_nodes(spec: Path) -> list[str]:
    """
    定義の本体のノードのうち, 学習済みの重みを読むノードの名前を返す関数

    外部の重み (weights) を書いたノードと, 部品の引数で学習済みの重みを
    読むノード (tv.Model の weights, timm.Model の pretrained など). 部分
    モデルの中のノードは見ない

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義

    Returns
    ----------
    names: list[str]
        ノードの名前 (定義に書いた順)
    """
    # 登録簿に無い部品 (部分モデルなど) は, 引数では重みを読まないもの
    nodes = load_spec(spec).get("nodes") or {}
    names = []
    for name, node in nodes.items():
        try:
            info = pretrained_info(node.get("unit"),
                                   node.get("params") or {}, fetch=False)
        except (KeyError, TypeError, ValueError):
            info = None
        if node.get("weights") or info is not None:
            names.append(name)

    return names


def param_children(module: nn.Module) -> list[tuple[str, nn.Module]]:
    """
    パラメータを持つ子の名前と子を返す関数

    Parameters
    ----------
    module: nn.Module
        親

    Returns
    ----------
    children: list[tuple[str, nn.Module]]
        子の名前と子 (並びのまま)
    """
    children = [(name, child) for name, child in module.named_children()
                if next(child.parameters(), None) is not None]

    return children


def layer_stack(module: nn.Module) -> Optional[str]:
    """
    ノードの中で, パラメータが最も多い層の並び (nn.ModuleList) の名前を
    返す関数

    登録した順は forward の順と違うことがある (本体の後ろの頭の並び, 後から
    足したアダプターなど) ので, 順でなくパラメータの数で本体の並びを選ぶ.
    中の並びは外の並びよりパラメータが少ないので選ばれない. nn.Sequential は
    層の並びとして扱わない (resnet18 の layer4 なども nn.Sequential のため)

    Parameters
    ----------
    module: nn.Module
        学習済みの重みを読むノード

    Returns
    ----------
    name: Optional[str]
        ノードから見た名前 (無ければ None)
    """
    # パラメータの数が同じなら, 先に返る外側の並び
    name: Optional[str] = None
    most = 0
    for key, child in module.named_modules():
        if not key or not isinstance(child, nn.ModuleList):
            continue
        count = sum(param.numel() for param in child.parameters())
        if count > most:
            name, most = key, count

    return name


def tensors_of(output: Any) -> list[torch.Tensor]:
    """
    モデルの出力の中のテンソルを, 1 つの並びにする関数

    Parameters
    ----------
    output: Any
        モデルの出力 (テンソル, 組, 名前からの辞書のどれか. 中は入れ子で
        よい)

    Returns
    ----------
    tensors: list[torch.Tensor]
        テンソル
    """
    if isinstance(output, torch.Tensor):
        return [output]
    items = (output.values() if isinstance(output, dict)
             else output if isinstance(output, (list, tuple)) else [])
    tensors = [tensor for item in items for tensor in tensors_of(item)]

    return tensors


def used_names(
    model: nn.Module, based: list[str], run: Callable[[], Any]
) -> set[str]:
    """
    出力の計算に使うパラメータの名前を返す関数

    公開のモデルの途中の層を選ぶと, それより後ろの層は組み立てたモデルに
    残っていても, 出力の計算には使わない. 学習しても値が変わらないので,
    学習する所から外すために調べる. モデルと乱数の状態は変えない

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    based: list[str]
        学習済みの重みを読むノードの名前
    run: Callable[[], Any]
        データセットの少しの件でモデルを呼び, 出力を返す関数

    Returns
    ----------
    names: set[str]
        学習済みの重みを読むノードの中と, 定義で学習するパラメータのうち, 使う
        ものの名前
    """
    # 学習済みの重みを読むノードの全てのパラメータで勾配の道を作り, 出力から
    # たどる. ほかのノードは定義のまま (止めた部品の出力を, 学ぶ値として
    # 渡さない). 計算の統計 (バッチ正規化の平均など) を変えないように,
    # 評価の形で計算
    params = dict(model.named_parameters())
    learned = {name: param.requires_grad for name, param in params.items()}
    modes = [(module, module.training) for module in model.modules()]
    inside = tuple(f"nodes.{name}." for name in based)
    for name, param in params.items():
        if name.startswith(inside):
            param.requires_grad_(param.is_floating_point()
                                 or param.is_complex())
    model.eval()
    try:
        with torch.enable_grad(), torch.random.fork_rng(devices=[]):
            outputs = tensors_of(run())
    finally:
        for module, mode in modes:
            module.training = mode
        for name, param in params.items():
            param.requires_grad_(learned[name])
    left, seen, found = [item.grad_fn for item in outputs], set(), set()
    while left:
        step = left.pop()
        if step is None or step in seen:
            continue
        seen.add(step)
        if hasattr(step, "variable"):
            found.add(id(step.variable))
        left += [before for before, _ in step.next_functions]
    names = {name for name, param in params.items() if id(param) in found}

    return names


def is_used(prefix: str, used: Optional[set[str]]) -> bool:
    """
    名前の接頭辞に当たるパラメータを, 出力の計算に使うかを返す関数

    Parameters
    ----------
    prefix: str
        名前の接頭辞
    used: Optional[set[str]]
        used_names の値 (None なら, 調べていないので全て使うとみなす)

    Returns
    ----------
    found: bool
        1 つでも使うなら True
    """
    found = used is None or any(
        name == prefix or name.startswith(f"{prefix}.") for name in used
    )

    return found


def stack_names(
    module: nn.Module, prefix: str, stack: str, used: Optional[set[str]]
) -> list[str]:
    """
    層の並びのうち計算に使う最後の層と, 層の並びより後ろにある子の名前の
    接頭辞を返す関数

    Parameters
    ----------
    module: nn.Module
        学習済みの重みを読むノード
    prefix: str
        ノードの名前の接頭辞 (nodes.<ノード>)
    stack: str
        ノードから見た層の並びの名前
    used: Optional[set[str]]
        used_names の値 (調べていなければ None)

    Returns
    ----------
    names: list[str]
        最後の層と, 層の並びから外へ向かって, 並びより後ろに置いたパラメータ
        を持つ子 (最後の正規化や頭など). 途中の層までしか計算に使わなければ,
        使う中で最後の層と, 並びより後ろの子のうち使うもの. 使う層が無ければ空
    """
    # 使う中で最後の層
    layers = [f"{prefix}.{stack}.{name}" for name, _ in
              param_children(module.get_submodule(stack))]
    names = [name for name in layers if is_used(name, used)][-1:]
    if not names:
        return names
    whole = names[0] == layers[-1]

    # 層の並びを含む子より後ろの子を, 内から外へ
    parts = stack.split(".")
    for depth in range(len(parts), 0, -1):
        parent = ".".join(parts[:depth - 1])
        base = f"{prefix}.{parent}" if parent else prefix
        children = [child for child, _ in
                    param_children(module.get_submodule(parent))]
        after = children[children.index(parts[depth - 1]) + 1:]
        names += [f"{base}.{child}" for child in after
                  if whole or is_used(f"{base}.{child}", used)]

    return names


def open_names(
    model: nn.Module, based: list[str], used: Optional[set[str]] = None
) -> list[str]:
    """
    一部を微調整するときの, 既定の学習するパラメータの名前の接頭辞を返す関数

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    based: list[str]
        学習済みの重みを読むノードの名前
    used: Optional[set[str]] = None
        used_names の値 (調べていなければ None)

    Returns
    ----------
    names: list[str]
        学習済みの重みを読むノードごとに, 層の並び (nn.ModuleList) があれば
        パラメータが最も多い並びの, 最後の層と並びより後ろの子 (途中の層を
        選んでいれば, 選んだ層). 無ければパラメータを持つ子のうち最後の 2 つ
        (子が 1 つだけなら, その中へ下りる. 子が無ければノード全体. 最後の 2 つ
        を計算に使わなければ, 使う中の最後の 2 つ). ほかの部品と共有する重み
        だけの子は除く
    """
    # 子の名前は nodes.<ノード>.<子>. transformer の本体は全ての層が 1 つの
    # 層の並びにまとまるので, 最後の層に下りる. 層の並びの無いものは部分
    # モデルの nodes のような 1 つだけの入れ物を下りて最後の 2 つの子
    names = []
    for name in based:
        prefix = f"nodes.{name}"
        node = model.get_submodule(prefix)
        stack = layer_stack(node)
        if stack is not None:
            names += stack_names(node, prefix, stack, used)
            continue
        children = param_children(node)
        while len(children) == 1:
            prefix = f"{prefix}.{children[0][0]}"
            children = param_children(children[0][1])
        opened = [f"{prefix}.{child}" for child, _ in children] or [prefix]
        if not any(is_used(name, used) for name in opened[-2:]):
            opened = [name for name in opened if is_used(name, used)]
        names += opened[-2:]

    # 前にある部品と重みを共有する子 (語の埋め込みと同じ重みの lm_head など)
    # は自分の名前のパラメータが無いので除く
    own = {name for name, _ in model.named_parameters()}
    names = [name for name in names if is_used(name, own)] or names

    return names


def set_trainable(
    model: nn.Module, based: list[str], trainable: list[str],
    method: Optional[str] = None, run: Optional[Callable[[], Any]] = None
) -> dict:
    """
    作り方に合わせて, 学習するパラメータ (requires_grad) を決める関数

    頭だけは学習済みの重みを読むノードを全て止め, 一部は名前の接頭辞に当たるもの
    だけを学習し, 全体は定義の凍結も外す. 他のノード (頭) は定義のまま

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    based: list[str]
        学習済みの重みを読むノードの名前
    trainable: list[str]
        一部を微調整するときの学習するパラメータの名前の接頭辞 (空なら
        open_names)
    method: Optional[str] = None
        作り方 (None なら METHOD. 頭だけ学習したモデルを相手にするときは
        head)
    run: Optional[Callable[[], Any]] = None
        データセットの少しの件でモデルを呼び, 出力を返す関数. 一部を微調整する
        ときに渡すと, 計算に使わない所を学習する所から外す

    Returns
    ----------
    result: dict
        学習するパラメータの数 (trainable), 止めたパラメータの数 (frozen),
        学習する名前の接頭辞 (opened. 一部を微調整するときだけ), どの
        パラメータにも当たらない名前の接頭辞 (unmatched), 一部を微調整する
        のに, 学習済みの重みのうち計算に使うものを 1 つも学習しないか (idle),
        train.log に書いておくこと (notes)
    """
    # 名前の接頭辞は同じ名前かその下の名前に当たる
    method = method or METHOD
    opened, moved, notes = [], None, []
    if method == "partial":
        try:
            moved = None if run is None else used_names(model, based, run)
        except Exception as error:
            # 調べられないだけで学習できるモデルもあるので, 止めない
            notes.append(UNCHECKED.format(
                reason=f"{type(error).__name__}: {error}"
            ))
        opened = list(trainable) or open_names(model, based, moved)
        resting = [name for name in based
                   if not any(f"{item}.".startswith(f"nodes.{name}.")
                              for item in opened)]
        if resting and not trainable:
            notes.append(RESTING.format(names=", ".join(resting)))
    inside = tuple(f"nodes.{name}." for name in based)
    used = set()
    for key, param in model.named_parameters():
        hits = [name for name in opened
                if key == name or key.startswith(f"{name}.")]
        used.update(hits)
        if method == "finetune":
            param.requires_grad_(True)
        elif key.startswith(inside):
            param.requires_grad_(bool(hits))

    # 学習するものと止めたものの数
    total = sum(param.numel() for param in model.parameters())
    learned = sum(param.numel() for param in model.parameters()
                  if param.requires_grad)
    result = {"trainable": learned, "frozen": total - learned,
              "opened": opened,
              "unmatched": [name for name in opened if name not in used],
              "idle": moved is not None and not any(
                  is_used(name, moved)
                  or not f"{name}.".startswith(inside) for name in opened
              ),
              "notes": notes}

    return result


# 学習する所が計算に使われるかを調べられなかったときと, 学習する所の無い本体
# があるときに train.log に書く文
UNCHECKED = (
    "学習する所が出力の計算に使われるかを調べられませんでした ({reason}). 途中"
    "の層を選んだモデルなら, 下の「学習する所」が選んだ層かを確かめてください"
)
RESTING = (
    "学習済みの重みを読むノード {names} には, 選んだ所より前に学習できる層が無い"
    "ので, その重みは学習しません"
)

# 学習しても何も変わらないときの文
IDLE = (
    "一部を微調整しようとしている所 ({names}) は, 出力の計算に使っていないので, "
    "学習しても変わりません. 学習済みのモデルの層の番号 (layer) が 0 なら 1 以上に"
    "するか, 問題の設定の段階で作り方を「頭だけ」に変えてください. config の "
    "model.trainable に名前を書いているなら, 選んだ層までの名前に直してください"
)

# コミットのハッシュの長さと字 (バージョンの比べ方)
COMMIT_LENGTH = 40
COMMIT_LETTERS = "0123456789abcdef"

# データセットの入力が持つ学習済みのモデルの手順 (ML-EDA の model_inputs の鍵)
# ごとの, レシピの手順の名前と, 名前が違うときの文でそろえるもの
PRETRAINED_SOURCES = {
    "tokenizer": ("pretrained_tokenizer", "文を番号にした tokenizer の手順"),
    "feature_extractor": ("pretrained_feature_extractor",
                          "音声から特徴を取り出す手順"),
    "image_processor": ("pretrained_image_processor",
                        "画像をモデルの入力の形にする手順"),
}

# 出力先を作る前に見つけた, 止めずに train.log に残す文. train.log は実験を
# 始めるまで無いので, ここに控えて実験を始めた後に書く
METHOD_NOTES: list[str] = []


def recipe_problems(spec: Path, path: Path, based: list[str]) -> Optional[str]:
    """
    データセットのレシピにある学習済みのモデルの手順を, 定義で学習済みの重みを
    読むノードと比べる関数

    バージョンを比べられないときの文は METHOD_NOTES に足して表示し, 止めない

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義
    path: Path
        データセットの場所
    based: list[str]
        学習済みの重みを読むノードの名前

    Returns
    ----------
    problem: Optional[str]
        止める文 (合えば None)
    """
    # 学習済みのモデルの手順を持つ入力ごとに, 同じ順の定義の入力と比べる
    METHOD_NOTES.clear()
    problem = None
    for index, item in enumerate(model_inputs(path)["inputs"]):
        for key in PRETRAINED_SOURCES:
            if item.get(key):
                problem = problem or recipe_problem(spec, index, key,
                                                    item[key], based)
    problem = problem or rate_problem(spec, path, based)
    for note in METHOD_NOTES:
        print(note)

    return problem


def rate_problem(spec: Path, path: Path, based: list[str]) -> Optional[str]:
    """
    書き出した音声の周波数を, その波形を読むノードの sampling_rate と比べる
    関数

    ノードは渡された波形の周波数を知れないので, 違っていても止まらず, 高さと
    速さの違う音として学習してしまう. 1 件に入力データが 2 つ以上あれば, 入力ごとに
    自分の入力データの手順と比べる

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義
    path: Path
        データセットの場所
    based: list[str]
        学習済みの重みを読むノードの名前

    Returns
    ----------
    problem: Optional[str]
        周波数が違えば止める文 (無ければ None. レシピから周波数が分からな
        ければ METHOD_NOTES に文を足す)
    """
    # 波形を直に読むノードと入力データの組ごとの, 受け取る周波数
    definition = load_spec(spec)
    nodes = definition.get("nodes") or {}
    owners = {item["name"]: item.get("material")
              for item in model_inputs(path)["inputs"]}
    wanted = {}
    for source in map(str, definition.get("inputs") or {}):
        for name in linked_nodes(nodes, source, True):
            rate = (nodes[name].get("params") or {}).get("sampling_rate")
            if name in based and rate is not None:
                wanted[name, owners.get(source)] = rate
    if not wanted:
        return None

    # 足した入力データの手順 (先頭の入力データの手順は, レシピの直下)
    recipe = load_dataset(path).recipe or {}
    added = {item["name"]: item for item in recipe.get("materials") or []}
    problem = None
    for (name, owner), rate in wanted.items():
        # 最後にそろえた周波数. そろえていなければ, 元のファイルの周波数のまま
        steps = added.get(owner, recipe).get("item_steps") or []
        rates = [step.get("rate") for step in steps
                 if step.get("op") == "resample"]
        if not rates:
            METHOD_NOTES.append(
                f"定義のノード {name} は {rate} Hz の音声を受け取りますが "
                "(sampling_rate), データセットのレシピに周波数をそろえる手順 "
                "resample が無いので, 合っているかを確かめられません. 違う周波"
                "数の音声は高さと速さの違う音として読みます. データの分析の"
                f"段階で resample の rate を {rate} にして書き出し直すことを"
                "勧めます"
            )
        elif int(rates[-1]) != int(rate):
            problem = problem or (
                f"データセットの音声は {rates[-1]} Hz にそろえてありますが, "
                f"定義のノード {name} は {rate} Hz の音声を受け取ります "
                "(sampling_rate). 違う周波数の音声は高さと速さの違う音と"
                "して読みます. データの分析の段階でレシピの resample の rate "
                f"を {rate} にして書き出し直すか, モデルが {rates[-1]} Hz の"
                f"音声で学習したものなら, ノード {name} の sampling_rate を "
                f"{rates[-1]} にしてください"
            )

    return problem


def linked_nodes(
    nodes: dict, source: str, through: bool = False
) -> list[str]:
    """
    定義の入力に線でつながるノードの名前を返す関数

    Parameters
    ----------
    nodes: dict
        定義のノード
    source: str
        定義の入力の名前
    through: bool = False
        重みの無い部品 (op.Stack など) の後ろもたどるか. 番号とマスクを 1 つに
        重ねて渡す文のモデルで, 相手を見つけるため. 画像は部品で値を直して
        から別のモデルに渡せるので, たどらない

    Returns
    ----------
    names: list[str]
        入力 (文字, 並び, ポートごとの辞書のどれか) のどれかがその入力を
        指すノードの名前 (定義に書いた順)
    """
    # ノードは使う順に書いてあるとは限らないので, 増えなくなるまでたどる
    refs = {name: {ref.split(":")[0] for ref in list_refs(node.get("inputs"))}
            for name, node in nodes.items()}
    found, carried = set(), {source}
    while True:
        added = {name for name in nodes
                 if name not in found and refs[name] & carried}
        if not added:
            break
        found |= added
        carried |= {name for name in added if through
                    and str(nodes[name].get("unit")).startswith("op.")}
    names = [name for name in nodes if name in found]

    return names


def list_refs(inputs: object) -> list[str]:
    """
    ノードの入力に書いた参照を, 1 つの並びにする関数

    Parameters
    ----------
    inputs: object
        参照の文字, その並び, ポートごとの辞書のどれか (辞書の値は並びでも
        よい. 無ければ None)

    Returns
    ----------
    refs: list[str]
        参照 (書いた順)
    """
    if isinstance(inputs, dict):
        refs = [ref for value in inputs.values() for ref in list_refs(value)]
    elif isinstance(inputs, (list, tuple)):
        refs = [ref for value in inputs for ref in list_refs(value)]
    else:
        refs = [] if inputs is None else [str(inputs)]

    return refs


def is_commit(revision: object) -> bool:
    """
    バージョンがコミットのハッシュかを返す関数

    Parameters
    ----------
    revision: object
        バージョン (枝の名前, ハッシュか None)

    Returns
    ----------
    found: bool
        40 桁の 16 進数の文字なら True
    """
    text = str(revision or "")
    found = (len(text) == COMMIT_LENGTH
             and all(letter in COMMIT_LETTERS for letter in text))

    return found


def recipe_problem(
    spec: Path, index: int, key: str, source: dict, based: list[str]
) -> Optional[str]:
    """
    データセットのレシピにある手順の名前とバージョンを, その入力に線で
    つながる学習済みの重みを読むノードの model_name と revision と比べる関数

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義
    index: int
        データセットの入力の順の番号 (定義の入力の同じ順の名前と組にする)
    key: str
        ML-EDA の model_inputs の入力の鍵 (PRETRAINED_SOURCES のキー)
    source: dict
        その鍵の値 (model と revision)
    based: list[str]
        学習済みの重みを読むノードの名前

    Returns
    ----------
    problem: Optional[str]
        名前が違うか, どちらもハッシュのバージョンが違えば止める文 (無ければ
        None. バージョンを比べられなければ METHOD_NOTES に文を足す)
    """
    # 比べる相手は同じ順の定義の入力に線でつながり model_name を持つノード
    definition = load_spec(spec)
    sources = [str(name) for name in definition.get("inputs") or {}]
    nodes = definition.get("nodes") or {}
    step, purpose = PRETRAINED_SOURCES[key]
    model = str(source.get("model") or "")
    revision = source.get("revision")
    problem = None
    if index >= len(sources):
        return problem
    for name in linked_nodes(nodes, sources[index], key == "tokenizer"):
        params = nodes[name].get("params") or {}
        if name not in based or "model_name" not in params:
            continue
        node_model = str(params["model_name"])
        node_revision = params.get("revision", "main")

        # 名前が違えば止め, どちらを直すかを示す (どちらもディレクトリなら
        # 絶対の場所どうしで比べる)
        same = node_model == model
        if Path(model).expanduser().is_dir() and (
            Path(node_model).expanduser().is_dir()
        ):
            same = (Path(model).expanduser().resolve()
                    == Path(node_model).expanduser().resolve())
        if not same:
            problem = (
                f"データセットのレシピにある {step} のモデル {model} と, 定義の"
                f"ノード {name} の model_name {node_model} が違います. "
                f"{purpose}と学習済みの重みをそろえるために, データの分析の段階"
                f"でレシピの model を {node_model} にして書き出し直すか, "
                f"モデルの作成・選定の段階でノード {name} の model_name を "
                f"{model} にしてください"
            )
            return problem

        # バージョンはどちらもハッシュなら比べ, そうでなければ固定を勧める文
        if is_commit(revision) and is_commit(node_revision):
            if str(revision) != str(node_revision):
                problem = (
                    f"データセットのレシピにある {step} のバージョン {revision} "
                    f"と, 定義のノード {name} の revision {node_revision} が"
                    "違います. どちらかを直して, 同じバージョンにしてください"
                )
                return problem
            continue
        place = (" (保存したディレクトリ)" if Path(model).expanduser().is_dir()
                 else "")
        METHOD_NOTES.append(
            f"データセットのレシピにある {step} のバージョン ({revision}) と, "
            f"定義のノード {name} の revision ({node_revision}) が同じかを"
            f"確かめられません{place}. どちらもコミットのハッシュに固定する"
            "ことを勧めます"
        )

    return problem


def version_notes(dataset: Dataset) -> list[str]:
    """
    レシピの手順が当てはめたときの transformers のバージョンと, 学習の環境の
    バージョンが違えば, train.log に書く文を返す関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (当てはめたレシピ)

    Returns
    ----------
    notes: list[str]
        バージョンを残した手順ごとに, 違えば 1 つの文 (同じか, 残していなければ
        空)
    """
    # 学習の環境の transformers (入っていなければ None)
    try:
        installed: Optional[str] = metadata.version("transformers")
    except metadata.PackageNotFoundError:
        installed = None

    # 1 件ごとの前処理の各手順が状態に残したバージョン
    notes = []
    for step in (dataset.recipe or {}).get("item_steps") or []:
        recorded = ((step.get("state") or {}).get("transformers")
                    if isinstance(step, dict) else None)
        if recorded is not None and str(recorded) != installed:
            notes.append(
                f"データセットのレシピにある {step.get('op')} は transformers "
                f"{recorded} で当てはめましたが, "
                + (f"学習の環境の transformers は {installed} です"
                   if installed else "学習の環境に transformers が入って"
                   "いません")
                + ". 結果が変わることがあります"
            )

    return notes


# 一部か全体を微調整するとき, 同じ定義で本体を止めて頭だけ学習したモデル
# を比べる相手にするか
HEAD_RIVAL = $head_rival

# 頭だけ学習したモデルの名前と, 頭の学習率 (作り方「学習済みの特徴の上に頭だけ
# 学習」の config の基準と同じ学習率)
HEAD_LABEL = $head_label
HEAD_LR = 0.001

# 本体の出力を控えて使い回すときの, 控えの大きさの上限 (バイト. 超えれば
# 控えずに, エポックごとに本体に通す)
HEAD_CACHE_BYTES = 2 ** 30

# 相手の名前に添える, 読んだ重みの名前とノードの組の数の上限
SHOWN_NODES = 3


def weights_names(spec: Path, based: list[str]) -> str:
    """
    相手の名前に添える, 学習済みの重みを読むノードと読んだ重みの名前を作る関数

    Parameters
    ----------
    spec: Path
        モデルの定義
    based: list[str]
        学習済みの重みを読むノードの名前

    Returns
    ----------
    text: str
        「ノード: 重みの名前」を「, 」でつないだ文字 (SHOWN_NODES まで).
        重みの名前は外部の重みは保存場所かファイル, 引数で読む重みは
        model_name などの名前. 手元のディレクトリはディレクトリの名前だけ
    """
    nodes = load_spec(spec).get("nodes") or {}
    parts = []
    for name in based[:SHOWN_NODES]:
        node = nodes.get(name) or {}
        params = node.get("params") or {}
        weights = node.get("weights") or {}
        found = (weights.get("hub") or weights.get("path")
                 or params.get("model_name") or params.get("name")
                 or node.get("unit"))
        local = Path(str(found)).expanduser()
        shown = local.name if local.is_absolute() else str(found)
        parts.append(f"{name}: {shown}")
    if len(based) > SHOWN_NODES:
        parts.append(f"ほか {len(based) - SHOWN_NODES} 個")
    text = ", ".join(parts)

    return text


def body_nodes(graph: nn.Module) -> list[str]:
    """
    止めた本体のノードの名前を返す関数

    学習するパラメータを持たず, 入力が定義の入力か本体のノードだけのノード
    (学習済みの重みを読むノードと, その出力の平均のようなパラメータの無い
    ノード). 学習するパラメータを持つ頭と, 頭の後ろのノードは入らない

    Parameters
    ----------
    graph: nn.Module
        ML-ModelControl で組み立てたモデル

    Returns
    ----------
    body: list[str]
        本体のノードの名前 (計算の順)
    """
    body: list[str] = []
    for name in graph.order:
        learned = any(param.requires_grad
                      for param in graph.nodes[name].parameters())
        sources = [target[0] for targets in graph.connections[name].values()
                   for target in targets]
        if not learned and all(source in graph.input_names or source in body
                               for source in sources):
            body.append(name)

    return body


def body_refs(graph: nn.Module, body: list[str]) -> list[tuple]:
    """
    本体の外のノードと定義の出力が読む, 本体の出力の名前と入力元を返す関数

    Parameters
    ----------
    graph: nn.Module
        ML-ModelControl で組み立てたモデル
    body: list[str]
        本体のノードの名前

    Returns
    ----------
    refs: list[tuple]
        「ノード:ポート」の名前と, (ノード, ポート) の組の並び (重なりなし)
    """
    # 本体の外のノードの入力元と, 定義の出力のうち本体のノードを指すもの
    found = [
        f"{target[0]}:{target[1]}" if target[1] else str(target[0])
        for name in graph.order if name not in body
        for targets in graph.connections[name].values()
        for target in targets if target[0] in body
    ]
    found += [str(ref) for ref in graph.outputs.values()
              if str(ref).split(":")[0] in body]
    keys = dict.fromkeys(graph.port_key(ref) for ref in found)
    refs = [(key, tuple(key.split(":", 1))) for key in keys]

    return refs


class HeadFeed(nn.Module):
    def __init__(self, graph: nn.Module):
        # 組み立てたモデル, 本体のノード, 頭が読む本体の出力, 分割ごとの
        # 本体の出力の控え, 控えを使う分割と件の番号, 本体の出力を集めるか
        super(HeadFeed, self).__init__()
        self.graph = graph
        self.body = body_nodes(graph)
        self.refs = body_refs(graph, self.body)
        self.saved: dict = {}
        self.split: Optional[str] = None
        self.index: Optional[torch.Tensor] = None
        self.collect = False

    def forward(
        self, *args: torch.Tensor, **kwargs: torch.Tensor
    ) -> torch.Tensor:
        """
        控えた本体の出力から頭だけを計算し, モデルの出力を返す関数

        本体の出力を集めるときは本体だけを計算し, 控えが無いときは組み立てた
        モデルをそのまま呼ぶ

        Parameters
        ----------
        *args: torch.Tensor
            定義の順の入力の値
        **kwargs: torch.Tensor
            名前を付けた入力の値

        Returns
        ----------
        output: torch.Tensor
            モデルの出力 (出力が 2 つ以上なら出力の名前ごとの辞書. 本体の
            出力を集めるときは「ノード:ポート」ごとの本体の出力の辞書)
        """
        # 本体の出力を集める
        if self.collect:
            output = self.body_outputs(args, kwargs)
            return output

        # 控えが無ければ, 組み立てたモデルのまま
        if self.index is None or self.split not in self.saved:
            output = self.graph(*args, **kwargs)
            return output

        # 控えた本体の出力を, 入力と同じ機器で渡して頭だけを計算
        values = self.graph.bind_inputs(args, kwargs)
        place = next(value.device for value in [*args, *kwargs.values()])
        for key, saved in self.saved[self.split].items():
            values[key] = saved[self.index].to(place)
        found = self.graph.compute(values)
        output = next(iter(found.values())) if len(found) == 1 else found

        return output

    def body_outputs(self, args: tuple, kwargs: dict) -> dict:
        """
        本体のノードだけを計算し, 頭が読む本体の出力を返す関数

        Parameters
        ----------
        args: tuple
            定義の順の入力の値
        kwargs: dict
            名前を付けた入力の値

        Returns
        ----------
        outputs: dict
            「ノード:ポート」ごとの本体の出力
        """
        values = self.graph.bind_inputs(args, kwargs)
        for name in self.graph.order:
            if name in self.body:
                values[name] = self.graph.run_node(name, values)
        outputs = {key: self.graph.resolve(values, target)
                   for key, target in self.refs}

        return outputs

    def train(self, mode: bool = True) -> "HeadFeed":
        """
        学習の状態を決める関数 (本体のノードはいつも評価の状態)

        Parameters
        ----------
        mode: bool = True
            学習の状態にするか

        Returns
        ----------
        self: HeadFeed
            このモデル
        """
        super(HeadFeed, self).train(mode)
        for name in self.body:
            self.graph.nodes[name].eval()

        return self


def save_bodies(
    head: HeadFeed, splits: dict, batch_size: int, device: torch.device
) -> Optional[str]:
    """
    学習用と検証用の全ての件で, 本体の出力を 1 度だけ求めて控える関数

    Parameters
    ----------
    head: HeadFeed
        本体を止めたモデル
    splits: dict
        分割の名前ごとのデータセットの配列
    batch_size: int
        1 度に本体に渡す件数
    device: torch.device
        本体に通す機器

    Returns
    ----------
    reason: Optional[str]
        控えなかった理由 (控えれば None. 控えなければ head.saved は空)
    """
    # 本体の出力は tensor で, 件数が先頭のときだけ控える
    total = sum(len(x) for x in splits.values())
    saved: dict = {}
    head.to(device).eval()
    head.collect = True
    try:
        for split, x in splits.items():
            parts: dict = {key: [] for key, _ in head.refs}
            for chunk in x.split(batch_size):
                with torch.no_grad():
                    found = feed(head, chunk.to(device))
                if not all(isinstance(value, torch.Tensor)
                           and value.shape[:1] == chunk.shape[:1]
                           for value in found.values()):
                    return "本体の出力が, 件数を先頭にした tensor ではない"
                size = total * sum(value[0].numel() * value.element_size()
                                   for value in found.values())
                if size > HEAD_CACHE_BYTES:
                    return f"本体の出力が {size / 2 ** 30:.1f} GiB になる"
                for key, value in found.items():
                    parts[key].append(value.cpu())
            saved[split] = {key: torch.cat(values)
                            for key, values in parts.items() if values}
    finally:
        head.collect = False
    head.saved = saved

    return None


def head_state(head: HeadFeed) -> dict:
    """
    本体の外のノードの重みの写しを返す関数

    Parameters
    ----------
    head: HeadFeed
        本体を止めたモデル

    Returns
    ----------
    state: dict
        ノードの名前ごとの state_dict の写し
    """
    state = {
        name: {key: value.detach().clone()
               for key, value in head.graph.nodes[name].state_dict().items()}
        for name in head.graph.order if name not in head.body
    }

    return state


def head_loss(
    head: HeadFeed, step: object, data: tuple, batch_size: int,
    device: torch.device
) -> float:
    """
    検証用の分割の loss (件数で重みを付けた平均) を求める関数

    Parameters
    ----------
    head: HeadFeed
        本体を止めたモデル
    step: object
        1 バッチの loss を返す学習の step (学習のスクリプトの Step)
    data: tuple
        検証用のデータセットの配列と, loss に渡す正解
    batch_size: int
        1 度に渡す件数
    device: torch.device
        計算する機器

    Returns
    ----------
    loss: float
        loss の平均 (件が無ければ inf)
    """
    head.eval()
    total, count = 0.0, 0
    index = torch.arange(len(data[0]))
    for *batch, chunk in zip(*[item.split(batch_size) for item in data],
                             index.split(batch_size)):
        head.split, head.index = "valid", chunk
        with torch.no_grad():
            value = step(head, tuple(item.to(device) for item in batch),
                         "valid")["loss"]
        total += float(value) * len(chunk)
        count += len(chunk)
    loss = total / count if count else float("inf")

    return loss


def train_head(
    head: HeadFeed, step: object, cfg: object, device: torch.device,
    train: tuple, valid: tuple
) -> tuple[int, int]:
    """
    本体を止めたまま頭だけを学習し, 検証用の loss が最も小さい頭に戻す関数

    回す回数, 打ち切り, バッチの大きさは config のまま. 学習率は HEAD_LR

    Parameters
    ----------
    head: HeadFeed
        本体を止めたモデル
    step: object
        1 バッチの loss を返す学習の step (学習のスクリプトの Step)
    cfg: object
        config (trainer.epochs, trainer.early_stopping, data.batch_size,
        experiment.seed)
    device: torch.device
        学習する機器
    train: tuple
        学習用のデータセットの配列と, loss に渡す正解
    valid: tuple
        検証用のデータセットの配列と, loss に渡す正解

    Returns
    ----------
    found: tuple[int, int]
        回したエポックの数と, 使う頭のエポック (0 なら学習の前の頭)
    """
    # 回す回数と打ち切り (打ち切らなければ, 待つ回数は回す回数)
    epochs = int(cfg.trainer.epochs)
    stopping = cfg.trainer.get("early_stopping") or {}
    patience = (int(stopping.get("patience", epochs))
                if stopping.get("use") else epochs)
    batch_size = int(cfg.data.batch_size)

    # 学習用の分割は件の番号と一緒に混ぜる (控えた本体の出力を引くため)
    head.to(device)
    optimizer = torch.optim.Adam(
        [param for param in head.parameters() if param.requires_grad],
        lr=HEAD_LR
    )
    loader = make_train_loader(
        TensorDataset(*train, torch.arange(len(train[0]))), batch_size,
        generator=torch.Generator().manual_seed(int(cfg.experiment.seed))
    )
    best, best_epoch, waited, epoch = float("inf"), 0, 0, 0
    kept = head_state(head)
    for epoch in range(1, epochs + 1):
        head.train()
        for *batch, index in loader:
            head.split, head.index = "train", index
            loss = step(head, tuple(item.to(device) for item in batch),
                        "train")["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 検証用の loss が下がった頭を控え, 下がらない回が続けば打ち切る
        value = head_loss(head, step, valid, batch_size, device)
        if value < best:
            best, best_epoch, waited = value, epoch, 0
            kept = head_state(head)
            continue
        waited += 1
        if waited >= patience:
            break

    # 控えた頭に戻し, 控えを捨てて組み立てたモデルのまま呼ぶ形に
    for name, state in kept.items():
        head.graph.nodes[name].load_state_dict(state)
    head.split, head.index, head.saved = None, None, {}
    head.cpu().eval()
    found = (epoch, best_epoch)

    return found


def head_rival(
    model: Optional[nn.Module], spec: Path, based: list[str], step: object,
    cfg: object, experiment: Experiment, train: tuple, valid: tuple
) -> Optional[tuple[str, nn.Module]]:
    """
    同じ定義で本体を止めて頭だけを学習したモデルを作る関数

    学習の乱数は分けて, 後の学習の結果を変えない

    Parameters
    ----------
    model: Optional[nn.Module]
        組み立てて, 作り方を当てる前に写したモデル (相手にしない作り方なら
        None)
    spec: Path
        実験にコピーしたモデルの定義 (相手の名前に添える重みの名前)
    based: list[str]
        学習済みの重みを読むノードの名前
    step: object
        1 バッチの loss を返す学習の step (学習のスクリプトの Step)
    cfg: object
        config
    experiment: Experiment
        実験 (train.log に書く. 学習する機器)
    train: tuple
        学習用のデータセットの配列と, loss に渡す正解
    valid: tuple
        検証用のデータセットの配列と, loss に渡す正解

    Returns
    ----------
    found: Optional[tuple[str, nn.Module]]
        相手の名前と, 学習した頭を持つモデル (評価の状態で CPU に置く).
        相手にしなければ None
    """
    # 学習済みの重みを読むノードを全て止める (作り方「頭だけ」と同じ). 学習する
    # パラメータが残らなければ頭が無い
    if model is None:
        return None
    set_trainable(model, based, [], "head")
    if not any(param.requires_grad for param in model.parameters()):
        experiment.logger.info(
            f"{HEAD_LABEL}とは比べません: 学習済みの重みを読むノードの外に学習"
            "するパラメータがありません"
        )
        return None

    # 本体の出力を 1 度だけ求めて控え, 頭だけを学習
    head = HeadFeed(model)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(cfg.experiment.seed))
        reason = save_bodies(head, {"train": train[0], "valid": valid[0]},
                             int(cfg.data.batch_size), experiment.device)
        epochs, best = train_head(head, step, cfg, experiment.device,
                                  train, valid)
    name = f"{HEAD_LABEL} ({weights_names(spec, based)})"
    experiment.logger.info(
        f"{name} を比べる相手にします. "
        + ("本体の出力は 1 度だけ求めて使い回しました" if reason is None
           else f"本体の出力は控えずにエポックごとに求めました ({reason})")
        + f". {epochs} エポック回し, {best} エポック目の頭を使います"
    )
    found = (name, head)

    return found


def head_outputs(
    head: nn.Module, x: torch.Tensor, batch_size: int, device: torch.device
) -> torch.Tensor:
    """
    頭だけ学習したモデルに分割の配列を batch_size 件ずつ実験の機器で通し,
    出力をつなぐ関数

    Parameters
    ----------
    head: nn.Module
        頭だけ学習したモデル (head_rival が返したもの)
    x: torch.Tensor
        分割の配列 (件数が先頭)
    batch_size: int
        1 度に通す件数
    device: torch.device
        実験の機器

    Returns
    ----------
    output: torch.Tensor
        CPU に置いた出力 (件数が先頭). 通した後のモデルは CPU に戻す
    """
    # 件が無くても 1 度は通して, 出力の形をそろえる
    head.to(device).eval()
    chunks = x.split(batch_size) if x.shape[0] else (x,)
    with torch.no_grad():
        parts = [feed(head, chunk.to(device)).cpu() for chunk in chunks]
    head.cpu()
    output = torch.cat(parts)

    return output
'''

# 学習済みの重みを元に学ぶとき, 定義の確認の後 (出力先を作る前) に足す行
BASED_CHECK = '''

    # 学習済みの重みを読むノード (無ければ作り方に合わない)
    based = based_nodes(spec)
    if not based:
        print(f"{spec} に学習済みの重みを読むノードがありません. 作り方が"
              f"「{METHOD_LABEL}」なので, 学習済みの重みを使わないなら, 問題の"
              "設定の段階で作り方を「一から学習」に変えてください. 使うなら, "
              "モデルの作成・選定の段階で学習済みの重みを読むノードを定義に置いて"
              "ください")
        sys.exit(1)

    # レシピにある学習済みのモデルの手順と, 入力につながるノードとの, 名前と
    # バージョンの比べ
    mismatch = recipe_problems(spec, path, based)
    if mismatch is not None:
        print(mismatch)
        sys.exit(1)'''

# 学習済みの重みを元に学ぶとき, 組み立ての後 (Trainer を作る前) に足す行
BASED_APPLY = '''    # 出力先を作る前に見つけた文と, transformers のバージョンの違い
    for note in [*METHOD_NOTES, *version_notes(dataset)]:
        experiment.logger.warning(note)

    # 作り方に合わせて学習するパラメータを決める (当たらない名前があるか,
    # 学習するものが無ければ止まる)
    result = set_trainable(
        model, based, list(cfg.model.get("trainable") or []),
        run=lambda: feed(model, x_train[:2])
    )
    if result["unmatched"]:
        print("config の model.trainable の名前に当たるパラメータがありま"
              "せん: " + ", ".join(result["unmatched"]))
        sys.exit(1)
    if result["idle"]:
        print(IDLE.format(names=", ".join(result["opened"] or based)))
        sys.exit(1)
    for note in result["notes"]:
        experiment.logger.warning(note)
    if not result["trainable"]:
        print("学習するパラメータがありません. 頭だけ学習するなら, 学習済みの重み"
              "を読むノードの後ろに頭 (nn.Linear など) を置いてください")
        sys.exit(1)
    experiment.logger.info(
        f"作り方: {METHOD_LABEL}. 学習済みの重みを読むノード: "
        f"{', '.join(based)}. 学習するパラメータ {result['trainable']:,} 個, "
        f"止めたパラメータ {result['frozen']:,} 個"
        + (f". 学習する所: {', '.join(result['opened'])}"
           if result["opened"] else "")
    )
'''

# 一部か全体を微調整する分類で, 作り方を当てる前に足す行 (頭だけ学習した
# モデルを比べる相手にするための写し) と, 組み立ての後に足す行 (頭だけ学習
# したモデルの, 判定の表の分割での出力)
HEAD_COPY = '''    # 頭だけ学習したモデルを比べる相手にするための, 作り方を当てる前の
    # 写し (一部か全体を微調整するときだけ)
    untouched = deepcopy(model) if HEAD_RIVAL else None

'''
HEAD_APPLY = '''
    # 本体を止めて頭だけ学習したモデルの, 判定の表の分割での出力 (比べる
    # 相手. 相手にしなければ空)
    head = head_rival(untouched, spec, based, Step(scale), cfg, experiment,
                      (x_train, y_train), (x_valid, y_valid))
    del untouched
    added = []
    if head is not None:
        split = "test" if "test" in dataset.frames else "valid"
        added.append((head[0], head_outputs(
            head[1], dataset.tensors(split)[0], int(cfg.data.batch_size),
            experiment.device
        ), "head"))
        del head
'''
MARK_TRAINABLE = "    # 作り方に合わせて学習するパラメータを決める"
BASED_HEAD_APPLY = BASED_APPLY.replace(
    MARK_TRAINABLE, HEAD_COPY + MARK_TRAINABLE
) + HEAD_APPLY

# 出力の形が分布のとき, MAIN に足す行 (水準の確認, 出力の幅の確認, 評価に
# 使う 0.5 の分位点, 区間の評価, 推論パッケージの出力の形)
QUANTILE_CHECK = '''

    # 学ぶ分位点の水準 (出力先を作る前に確かめる)
    quantiles = list(cfg.model.get("quantiles") or [])
    problem = quantile_problem(quantiles)
    if problem is not None:
        print(problem)
        sys.exit(1)'''
WIDTH_CHECK = '''    with torch.no_grad():
        width = feed(model.eval(), x_train[:2]).shape
    model.train()
    if len(width) != 2 or width[-1] != len(quantiles):
        print(f"モデルの出力の形 {list(width)} が, 水準の数 {len(quantiles)} "
              "と合いません. README の「次にすること」の 2 で, 出力の大きさを"
              "水準の数にしてください")
        sys.exit(1)
'''
POINT_LINE = '''

    # 評価と比べは 0.5 の分位点 (点の予測と同じ形で求める)
    point = MedianModel(trainer.model, quantiles)'''
INTERVAL_LINE = '''
    attempt(experiment, "分位点の区間に入った割合", evaluate_interval,
            trainer.model, dataset, experiment, center, scale, quantiles)'''
BUNDLE_FORM = ''',
        form="distribution", output_options={"quantiles": quantiles}'''
# 出力の形が座標の回帰の, 推論パッケージの形 (座標の列の組を 1 件にする)
POSITION_FORM = ''',
        form="position"'''

# 学習の流れ (データセット, モデル, 学習, 評価, 推論パッケージ)
MAIN = '''

def spec_errors(spec: Path) -> list[str]:
    """
    ML-ModelControl の定義のエラーを, 実験の出力先を作る前に確かめる関数

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義

    Returns
    ----------
    errors: list[str]
        エラーメッセージ (無ければ空. 外部の重みのファイルが読めるかは組み立てる
        ときに分かる)
    """
    # 読めない定義もエラーとして返る (例外にならない)
    errors = [issue["message"] for issue in validate(spec)
              if issue["severity"] == "error"]

    return errors


def model_file(
    spec: Path, experiment: Experiment
) -> tuple[Path, Optional[Path]]:
    """
    モデルを組み立てる ML-ModelControl の定義のファイルと, 定義の中の相対
    の参照 (外部の重みなど) の起点を返す関数

    Parameters
    ----------
    spec: Path
        config の model.spec の, プロジェクトの定義
    experiment: Experiment
        実験 (ML-Found が実験にコピーした定義の場所 model_spec_path と, コピーした
        元の定義 model_spec_source)

    Returns
    ----------
    path: Path
        ML-Found が実験にコピーした定義 (学習を始めたときの定義で, source.yaml
        の sha256 と同じ中身). コピーできなければプロジェクトの定義
    base_dir: Optional[Path]
        相対の参照の起点 (コピーなら元の定義のディレクトリ. プロジェクトの
        定義なら None で, 定義のディレクトリ)
    """
    # コピーの相対の参照は元の定義の場所から (コピーの隣には重みが無い)
    if experiment.model_spec_path is not None:
        path = Path(experiment.model_spec_path)
        base_dir = Path(experiment.model_spec_source).parent
        return path, base_dir

    # コピーが無ければ理由を通知して, プロジェクトの定義
    experiment.logger.warning(
        "モデルの定義を実験にコピーできなかったので, 学習のプロジェクトの定義から"
        "組み立てます (理由は source.yaml の model_spec の status)"
    )
    path = spec
    base_dir = None

    return path, base_dir


def main() -> None:
    """
    データセットとモデルの定義から学習し, 推論パッケージを作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # config とデータセット (無ければ作り方の案内)
    cfg, diff = load_project_config(str(PROJECT_DIR))
    path = PROJECT_DIR / cfg.data.dataset
    if not (path / "dataset.yaml").is_file():
        print(f"{path} がありません. README の「次にすること」の 1 で, "
              "データセットを書き出してください")
        sys.exit(1)
    if not cfg.model.spec:
        print("config の model.spec に定義の場所を書いてください (既定は "
              "models/model.yaml)")
        sys.exit(1)
    spec = PROJECT_DIR / cfg.model.spec
    if not spec.is_file():
        print(f"{spec} がありません. README の「次にすること」の 2 で, "
              "モデルの定義を置いてください")
        sys.exit(1)
    errors = spec_errors(spec)
    if errors:
        print(f"{spec} の定義にエラーがあります. README の「次にすること」の "
              "2 で直してください")
        print("\\n".join(f"- {message}" for message in errors))
        sys.exit(1)$based_check$quantile_check
    dataset = load_dataset(path)

    # 1 件の配列の行をモデルの入力に分けるか (学習済みのモデルの tokenizer で
    # 番号にした文は input_ids と attention_mask の 2 つ)
    INPUT_ROWS[:] = [
        int(item["row"]) for item in model_inputs(path)["inputs"]
        if item.get("row") is not None
    ]
    if "valid" not in dataset.frames:
        print("データセットに検証用の分割がありません. 最も良いモデルを選ぶ"
              "ために, 検証用の割合を 0 より大きくして書き出してください")
        sys.exit(1)$positive_check$single_check

    # 学習用と検証用 ($scaling)
    x_train, y_train = dataset.tensors("train")
    x_valid, y_valid = dataset.tensors("valid")
$scale_lines
    train_loader = make_train_loader(
        TensorDataset(x_train, $train_target), cfg.data.batch_size
    )
    valid_loader = DataLoader(
        TensorDataset(x_valid, $valid_target),
        batch_size=cfg.data.batch_size
    )

    # 実験にコピーしたモデルの定義からの組み立てと学習
    experiment = start_experiment(cfg, diff, str(PROJECT_DIR))$process_write
    spec, base_dir = model_file(spec, experiment)
    model = build_model(spec, seed=cfg.experiment.seed, base_dir=base_dir)
$based_apply$width_check    experiment.logger.info(
        f"問題: {PROBLEM_NAME}. ${predict_log}$inputs_log"
    )
    trainer = Trainer(model, experiment, Step(scale$step_args))
    trainer.fit(train_loader, valid_loader)$point_line

    # 実験だけで見直せるように, 問題の設定のコピー (元の問題の場所
    # origin も残る. モデルの定義は ML-Found が start_experiment でコピーする)
    run_dir = Path(experiment.run_dir)
    shutil.copy(PROJECT_DIR / "problem.yaml", run_dir / "problem.yaml")

    # 結果の表示とテスト用の評価
    best_epoch = trainer.checkpoint.best_epoch
    best_value = trainer.checkpoint.best_value
    print(f"保存先: {run_dir}")
    print(f"ベストモデルのエポック: {best_epoch}")
    print(f"ベストの {cfg.trainer.monitor}: {best_value}")

    # 評価は 1 つずつ行い, エラーが出た評価だけをやめて推論パッケージまで進む
    # (評価の途中で止まっても残るように, できていない評価の表を先に書く)
    MISSING["split"] = "test" if "test" in dataset.frames else "valid"
    MISSING["rows"] = [REST]
    save_missing(experiment)
    attempt(experiment, "テスト用の分割の指標", evaluate_test, $point,
            dataset, experiment, center, scale)$interval_line

$compare
    # 常に最頻値か平均値などを返すモデルと比べる数 (結果の良し悪しの
    # 判定. 今のやり方も. 推論パッケージの作成で止まっても残るように,
    # 推論パッケージの前)
    attempt(
        experiment, "比べる相手との比較", save_trivial, $point, dataset,
        experiment, y_train, center, scale, $current$added
    )
    MISSING["rows"].remove(REST)
    save_missing(experiment)

    # 実験の中に推論パッケージ (問題の設定の意思決定と結論を既定値に)
    info = make_bundle(
        run_dir / "inference", spec, path, run_dir,
        target_scale=$target_scale, conclusion=CONCLUSION,
        decision=$bundle_decision,
        name=cfg.experiment.name$bundle_target$bundle_form
    )$decision_log
    check = info["check"]
    if check and check.get("scaled"):
        # 目的変数に対数変換などをかけると, 学習の記録は前処理の後の単位
        scaled = check["scaled"]
        experiment.logger.info(
            f"推論パッケージ: {check['split']} の {check['metric']} "
            f"{check['value']:,.4f} (前処理の後の単位では "
            f"{scaled['value']:,.4f}, 同じ単位の学習の記録 "
            f"{scaled['recorded']}, 合う: {check['matches']})"
        )
    elif check and check["recorded"] is None:
        experiment.logger.info(
            f"推論パッケージ: {check['split']} の {check['metric']} "
            f"{check['value']:,.4f} (監視した指標が accuracy か mae でない"
            "ので, 学習の記録とは比べない)"
        )
    elif check:
        experiment.logger.info(
            f"推論パッケージ: {check['split']} の {check['metric']} "
            f"{check['value']:,.4f} (記録 {check['recorded']}, 合う: "
            f"{check['matches']})"
        )

    # できていない評価があれば, 何ができていないかと次にすることを出す.
    # 自動で回している人も気付けるように, 終了コードは 1 にする
    if MISSING["rows"]:
        names = "と".join(dict.fromkeys(
            f"「{row['name']}」" for row in MISSING["rows"]
        ))
        print(f"学習は終わり, 推論パッケージは {run_dir / 'inference'} に出来て"
              f"います. ただし, 評価のうち{names}は途中でエラーが出たので"
              "できていません. 学習し直す前に, エラーの内容を "
              f"{run_dir / 'train.log'} で確かめてください")
        sys.exit(1)


if __name__ == "__main__":
    main()
'''

# README の推論の手順で, 意思決定の既定値を付けない理由と, 一覧の節の名前.
# 損得と制約に答えていないだけなら, 書き出すときに後の方に置き換える
DROPPED_FIX = ("(損得と制約に直すところが残るため. README の「書き出した時点で"
               "残っていた直すところ」の節)")
DROPPED_TODO = ("(損得と制約に答えていないため. README の「書き出した時点で"
                "まだ答えていない問い」の節)")

# 損得と制約に直すところが残り, 意思決定の既定値を付けないことの記録
DECISION_LOG = (
    "\n    experiment.logger.info(\n        \"問題の損得と制約に直す"
    "ところが残るので, 意思決定の\"\n        \"既定値は付けずに推論パッケージを作り"
    "ました\"\n    )"
)

# 学習の記録の入力の文 (表と時系列は学習に使う列, 画像, 文, 音声, 点群,
# 数値の配列は 1 件の形)
INPUTS_LOG = {
    None: ('学習に使う列 "\n        f"{len(dataset.features)}: '
           '{dataset.features}'),
    "image": ('1 件の画像の形 (チャンネル, 高さ, 幅): "\n        '
              'f"{tuple(x_train.shape[1:])}'),
    "text": ('1 件の文の形 (語の番号の長さ): "\n        '
             'f"{tuple(x_train.shape[1:])}'),
    "audio": ('1 件の音声の配列の形: "\n        '
              'f"{tuple(x_train.shape[1:])}'),
    "pointcloud": ('1 件の点群の形 (点の数, 3): "\n        '
                   'f"{tuple(x_train.shape[1:])}'),
    "array": ('1 件の配列の形 (チャンネル, 空間...): "\n        '
              'f"{tuple(x_train.shape[1:])}'),
}

# README のデータの分析の, 画像, 文, 音声, 点群, 数値の配列で学ぶもの (表の
# 列でなく 1 件の中身)
CONTENT_DATA = {
    "image": ("学ぶのは 1 件の画像の中身で, 読み込みが作る表の列 (`path`, "
              "`width`, `height` など) は学習に使わない. 画像の大きさがそろ"
              "わないなら, レシピの1 件ごとの前処理 (`item_steps`) に `resize` "
              "(`width`, `height`) を足してそろえる (そろわないまま ML-EDA は"
              "書き出さない)"),
    "text": ("学ぶのは 1 件の文の中身で, 読み込みが作る表の列 (`file`, "
             "`length`, `words` など) は学習に使わない. 文はレシピの1 件ごとの前処理"
             " (`item_steps`) の `vocabulary` で語の番号の並びにする "
             "(例 `[{op: vocabulary, length: 64}]`. `length` は 1 件の長さ,"
             " `max_tokens` は語彙の上限. 無いと ML-EDA が書き出さない). "
             "学習済みの重み (BERT など) を元に学ぶなら, `vocabulary` の代わりに "
             "`pretrained_tokenizer` で, そのモデルの tokenizer を使って番号"
             "にする "
             "(例 `[{op: pretrained_tokenizer, model: bert-base-uncased, "
             "length: 128}]`. `model` は学習済みの重みと同じモデルの名前)"),
    "audio": ("学ぶのは 1 件の音声の中身で, 読み込みが作る表の列 (`path`, "
              "`sample_rate`, `duration` など) は学習に使わない. 標本化の"
              "周波数, チャンネルの数, 長さがそろわないなら, レシピの1 件ごとの前処理"
              " (`item_steps`) に `resample` (`rate`), `mix_channels` "
              "(`channels`), `fix_length` (`seconds`) をこの順に足してそろ"
              "える (例 `[{op: resample, rate: 16000}, {op: mix_channels, "
              "channels: 1}, {op: fix_length, seconds: 1.0}]`. そろわない"
              "まま ML-EDA は書き出さない). 読めない件 (`error` の列に理由"
              "のある件) は表の手順 `filter_rows` で除く. WAVE の他の形式 "
              "(FLAC, MP3, Ogg, AIFF) を読むには soundfile が必要な (ML-EDA "
              "の追加の依存 `ml-eda[audio]`. `ml-quest[data]` でも入る)"),
    "pointcloud": ("学ぶのは 1 件の点群の中身で, 読み込みが作る表の列 (`path`, "
                   "`points`, `x_extent` など) は学習に使わない. 点の数がそろ"
                   "わないなら, レシピの1 件ごとの前処理 (`item_steps`) に "
                   "`sample_points` (`points`) を足してそろえる (例 `[{op: "
                   "sample_points, points: 1024}, {op: normalize_cloud}]`. "
                   "`normalize_cloud` は中心を原点にし大きさをそろえる. そろ"
                   "わないまま ML-EDA は書き出さない)"),
    "array": ("学ぶのは 1 件の配列の中身で, 読み込みが作る表の列 (`path`, "
              "`min`, `max` など) は学習に使わない. レシピの 1 件ごとの"
              "前処理 (`item_steps`) の `standardize_array` で, チャンネル"
              "ごとに学習用の平均と標準偏差で標準化する. 件ごとに大きさが"
              "違う配列は切り出すか間引いてそろえてから保存し直す"),
    "complex": ("学ぶのは 1 件の複素数の配列の中身で, 読み込みが作る表の列 "
                "(`path`, `min`, `max` など) は学習に使わない. レシピの 1 件"
                "ごとの前処理 (`item_steps`) の `standardize_array` で, "
                "チャンネルごとに, 学習用の大きさの二乗平均平方根 (RMS) で"
                "割る (位相が変わらないように平均は引かない). 件ごとに配列の"
                "形が違うデータは切り出すか間引いてそろえてから保存し直す"),
}

# 学習済みの重みを元に学ぶときだけ, README のデータの分析と入力の形の案内に
# 足す文 (データの種類ごと)
BASED_CONTENT_DATA = {
    "audio": ("学習済みの重み (Whisper など) を元に学ぶので, 最後に "
              "`pretrained_feature_extractor` で, そのモデルと同じ特徴の抽出"
              "をかける (例 `[{op: resample, rate: 16000}, {op: mix_channels,"
              " channels: 1}, {op: pretrained_feature_extractor, model: "
              "openai/whisper-tiny}]`. `model` は学習済みの重みと同じモデルの名前."
              " `resample` の `rate` はそのモデルの周波数)"),
}
BASED_CONTENT_INPUTS = {
    "audio": ("学習済みのモデルの特徴の抽出 (`pretrained_feature_extractor`) を"
              "かけた音声は入力の名前と形がそのモデルで決まる (Whisper は "
              "`input_features` の `[None, 80, 3000]`)"),
}

# README のモデルの作成の, 入力の形の案内 (データの種類ごと. None は表と
# 時系列か, データを入れていない場合)
CONTENT_INPUTS = {
    None: ("入力の形は書き出したデータセットから決まる (ML-EDA の "
           "`model_inputs(<データセット>)` の `inputs` の `shape`). 表と時系列"
           "では学習に使う列の数 (`dataset.yaml` の features. ワンホットや"
           "過去の値の列で元の列より増える), 画像, 文, 音声, 点群の列では 1 件"
           "の配列の形 (`dataset.yaml` の splits の `shape` の 2 つ目から. 列の"
           "数ではない)"),
    "image": ("入力の形は書き出したデータセットから決まる (ML-EDA の "
              "`model_inputs(<データセット>)` の `inputs` の `shape` と "
              "`dtype`). 画像は `[None, チャンネル, 高さ, 幅]` の float32 "
              "(値は 0 から 1. 学習に使う列の数ではない)"),
    "text": ("入力の形は書き出したデータセットから決まる (ML-EDA の "
             "`model_inputs(<データセット>)` の `inputs` の `shape` と "
             "`dtype`). 文は `[None, 長さ]` の int64 (語の番号). 埋め込み "
             "(`nn.Embedding`) の数 `num_embeddings` は語彙の大きさで, "
             "`model_inputs` の `inputs` の `vocabulary` (埋め草 `<pad>` と"
             "語彙に無い語 `<unk>` を含む. モデルの作成・選定の段階の「データ"
             "セットから入力と出力を作る」は入力に直につながる埋め込みの数"
             "をこれにする). 学習済みのモデルの tokenizer (`pretrained_tokenizer`)"
             " で番号にした文は入力が `input_ids` と `attention_mask` の 2 つ"
             " (どちらも `[None, トークン列の長さ]` の int64. 語彙は学習済みの"
             "モデルのもので, `vocabulary` は無い). 書き出した 1 件の配列 "
             "`(2, トークン列の長さ)` の 0 行目と 1 行目を, train.py が 2 つの"
             "入力に分けて渡す"),
    "audio": ("入力の形は書き出したデータセットから決まる (ML-EDA の "
              "`model_inputs(<データセット>)` の `inputs` の `shape` と "
              "`dtype`). 音声は `[None, チャンネル, 標本の数]` の float32 "
              "(値は -1 から 1 ほど. 標本の数は周波数 × 秒. 学習に使う列の"
              "数ではない)"),
    "pointcloud": ("入力の形は書き出したデータセットから決まる (ML-EDA の "
                   "`model_inputs(<データセット>)` の `inputs` の `shape` と "
                   "`dtype`). 点群は `[None, 点の数, 3]` の float32 (点ごとの"
                   "座標. 学習に使う列の数ではない)"),
    "array": ("入力の形は書き出したデータセットから決まる (ML-EDA の "
              "`model_inputs(<データセット>)` の `inputs` の `shape` と "
              "`dtype`). 数値の配列は `[None, チャンネル, 空間の大きさ...]` "
              "の float32 (チャンネルごとに標準化した値)"),
    "complex": ("入力の形は書き出したデータセットから決まる (ML-EDA の "
                "`model_inputs(<データセット>)` の `inputs` の `shape` と "
                "`dtype`). 複素数の配列は `[None, チャンネル, 空間の大きさ"
                "...]` の complex64 (チャンネルごとに大きさをそろえた値). "
                "同梱の例 `field_to_value_1d` か `field_to_value_2d` (末尾は"
                "空間の次元の数) を元にするなら, 入力の `dtype` を "
                "`complex64` に替え, 入力のすぐ後に, 実部と虚部を別々の"
                "チャンネルに分ける部品 `complex.ToChannels` を足し, 入力の"
                "チャンネル数を受け取っている層の `in_channels` を全て 2 倍"
                "にする"),
}

# 結果の良し悪しの判定の表に列ごとに比べる指標の画面の名前 (ML-Quest の
# 指標の名前. 分類の loss は選択肢の括弧の前)
TRIVIAL_METRIC_NAMES = {
    "mae": METRIC_TITLES["mae"], "rmse": METRIC_TITLES["rmse"],
    "position_error": METRIC_NAMES["position_error"],
    "accuracy": METRIC_TITLES["accuracy"],
    "cer": METRIC_NAMES["cer"],
    "segment_error": METRIC_NAMES["segment_error"],
    "si_sdr": METRIC_NAMES["si_sdr"],
    "loss": next(
        item["label"].split(" (")[0] for item in METRICS
        if item["value"] == "loss" and "classification" in item.get(
            "tasks", []
        )
    ),
}

# 指標ごとの, 結果の良し悪しの判定の表の説明に書く行ごとの差の呼び方
# (RMSE の差は RMSE の差でなく二乗誤差の差)
ROW_DIFFS = {
    "mae": "絶対誤差の差", "rmse": "二乗誤差の差",
    "position_error": "ユークリッド距離 (正解の座標との距離) の差",
    "loss": "-log p (p は正解のクラスの確率) の差",
    "accuracy": "当たりを 1、外れを 0 にした差",
    "cer": "誤った文字の数 (挿入、削除、置き換えの数) の差",
    "segment_error": "誤った秒 (見逃した秒と、正解に無いのに付けた秒の和) "
                     "の差",
    "si_sdr": "SI-SDR (dB) の差",
}

# 比の指標の, 判定の表の説明で行ごとの差と取り違えないように添える文
RATIO_NOTES = {
    "rmse": "RMSE の差とは違います。",
    "cer": "CER の差とは違います (CER は誤った文字の数の和を正解の文字の数"
           "の和で割った値)。",
    "segment_error": "区間の誤り率の差とは違います (区間の誤り率は誤った秒"
                     "の和を正解の区間の秒の和で割った値)。",
}

# 大きいほど良い指標の, 判定の表の説明で差の向きを取り違えないように添える
# 文 (他の指標は小さいほど良く, 差が負ならモデルが良い)
HIGHER_NOTES = {
    "si_sdr": "SI-SDR は大きいほど良いので、差が正ならモデルが良い結果です。",
}

# 回帰と予測の指標 (step の名前, step の式, テスト用の式, 名前)
REGRESSION_METRICS = {
    "mae": ("mae", "error.abs().mean()", "error.abs().mean()",
            "MAE"),
    "rmse": ("mse", "error.pow(2).mean()", "error.pow(2).mean().sqrt()",
             "RMSE"),
}

# 位置を決めて動かす型の回帰で, 行ごとの正解の座標と予測した座標の
# ユークリッド距離を求める行 (正解の列が 1 つなら誤差の絶対値. 誤差は
# 元の単位). 位置の指標の式はこの distance を読む
POSITION_DISTANCE = (
    "\n{indent}# 行ごとの正解の座標とのユークリッド距離 (元の単位)"
    "\n{indent}distance = error.reshape(len(error), -1).norm(dim=1)"
)

# 許容範囲に入った行を 1, 外れた行を 0 にする行 (上限は問題の設定の
# action.decision.tolerance). 許容範囲に入った割合の式はこの inside を読む
POSITION_INSIDE = (
    "\n{indent}# 成功とみなすずれの上限 (問題の設定の tolerance) 以下の行"
    "\n{indent}inside = (distance <= {tolerance}).float()"
)

# README の学習・評価の, 結果の良し悪しの判定の表の文
TRIVIAL_SENTENCE = (
    "テスト用 (無ければ検証用) の分割で, 常に同じ答え (分類は学習用の"
    "最頻値, 回帰は学習用の平均値, 中央値, 最頻値) を返すモデルと比べる"
    "数を (今のやり方とも. 1 行が 1 つの相手) "
    "`evaluations/trivial_test.json` (無ければ `trivial_valid.json`) に書く "
    "(学習・評価の段階の画面が, 結果の良し悪しの判定に使う). 同じ表に, "
    "問題の設定で選んだ指標で正解の列ごとに相手と比べた値も足す (1 行が"
    "正解の列と相手の組). "
)

# README の学習・評価の, 学習の後の評価でエラーが出たときの文
MISSING_SENTENCE = (
    ". 学習の後の評価でエラーが出たら, その評価だけをやめて推論パッケージまで"
    "作り, できていない評価を `evaluations/failed_evaluations.json` に残して"
    "終了コード 1 で終わる (この表があるうちは, 比べる相手を上回ったと判定"
    "しない)"
)

# config の基準 (ML-Found のプロジェクトの形)
CONFIG = Template('''# ML-Found が使う設定 (ML-Quest が問題から書き出したテンプレート)
$requires
experiment:
  name: $experiment
  seed: 0

optimizer:
  name: Adam
  params:
    lr: $lr

trainer:
  epochs: 50
  # 問題の「学習で見る指標」$monitor_note
  monitor: $monitor
  mode: $mode$tiebreak
  early_stopping:
    use: true
    patience: 10

# プロジェクト固有の設定
data:
  # データの分析の段階 (ML-EDA) で書き出すデータセット (プロジェクトのディレクトリから)
  dataset: outputs/dataset
  batch_size: $batch_size

model:
  # ML-ModelControl の形のモデルの定義 (モデルの作成・選定の段階で組む)
  spec: models/model.yaml$trainable$quantiles
''')

# 一部を微調整するときの, 学習するパラメータの名前の接頭辞
TRAINABLE = """
  # 学習済みの重みを読むノードのうち学習するパラメータの名前の接頭辞
  # (nodes.<ノード>.<子> の形の並び. 空ならノードごとに, 層の並び
  # (nn.ModuleList) のうちパラメータが最も多い並びの最後の層とその後ろの子.
  # 途中の層 (layer) を選んだノードでは, 選んだ層.
  # 層の並びが無ければ, パラメータを持つ子のうち最後の 2 つ. 出力に近い所に
  # 当たらないモデルでは, train.log の「学習する所」を見てここに書く)
  trainable: []"""

# 列の予測の学習のスクリプトが読み込むライブラリの, ML-Found の登録簿の
# 機能の名前 (ml_eda, ml_modelcontrol, ml_inference)
COLUMN_LIBRARIES = ["eda", "modelcontrol", "inference"]

# 差分の config (既定は差分なし)
EXPERIMENT = "# 普段使う差分 (書かなければ基準のまま)\n{}\n"


def outcome_threshold(decision: Optional[dict]) -> Optional[dict]:
    """
    見逃しと空振りの表の答えを決める, 陽性クラスの確率の境目を返す関数

    Parameters
    ----------
    decision: Optional[dict]
        受け渡しの推論の意思決定 (損得と制約に直すところが残れば None)

    Returns
    ----------
    threshold: Optional[dict]
        decision_threshold の境目 (比べる値が当たりの確率で, 陽性クラス
        が決まっているときだけ. 他は None)
    """
    # 推論の段階に渡す意思決定と同じ値から (崩れた損得は使わない)
    threshold = decision_threshold(decision)
    if threshold is None or threshold["measure"] != "probability" or (
        decision.get("positive") in (None, "")
    ):
        return None

    return threshold


def positive_text(problem: dict) -> Optional[str]:
    """
    学習のスクリプトに書く, 陽性クラスの答えの文字を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    text: Optional[str]
        答えたままの文字 (答えていなければ None). 1 と 1.0 や 1 と 01 が同じ
        値かはデータの値と照らす学習のスクリプトが決める
    """
    positive = active_value(problem, f"{PART}.positive")
    text = None if positive in (None, "") else label_text(positive)

    return text


def positive_code(problem: dict) -> str:
    """
    陽性クラスを読む部分の, 学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (手元のデータの場所と読み方)

    Returns
    ----------
    code: str
        元の値を読むデータの定数と, 陽性クラスの番号を決める関数
    """
    # 元のデータはプロジェクトの data に, 同じ名前でコピーしたもの
    source, data = data_location(problem), None
    if isinstance(source, str):
        load = recipe_from(problem)["load"] or {}
        data = {"file": f"data/{Path(source).name}",
                "loader": load.get("loader"),
                "options": load.get("options") or {}}
    code = Template(POSITIVE_READING).substitute(
        target_data=python_value(data)
    )

    return code


def decision_costs(decision: Optional[dict]) -> Optional[dict]:
    """
    分類のテンプレートが損の差の表を書くのに使う, 問題で決めた損得を返す関数

    Parameters
    ----------
    decision: Optional[dict]
        受け渡しの推論の意思決定 (損得と制約に直すところが残れば None)

    Returns
    ----------
    costs: Optional[dict]
        「振り分ける」は type, miss_cost, false_alarm_cost. 「対象を選ぶ」
        (効果は防げる割合) は type, value, effect, cost. 見逃しと空振りの
        表の境目 (outcome_threshold) が決まらなければ None
    """
    # 境目が当たりの確率で決まる型だけ (損得は数. 列の名前なら境目が無い)
    if outcome_threshold(decision) is None or decision is None:
        return None
    names = {
        "triage": ("miss_cost", "false_alarm_cost"),
        "select": ("value", "effect", "cost"),
    }.get(str(decision.get("type")))
    if names is None:
        return None
    costs = {"type": decision["type"]}
    costs.update({name: float(decision[name]) for name in names})

    return costs


def quantity_costs(decision: Optional[dict]) -> Optional[dict]:
    """
    量を決める型の回帰のテンプレートが損の差の表を書くのに使う, 問題で決めた損得を
    返す関数

    Parameters
    ----------
    decision: Optional[dict]
        受け渡しの推論の意思決定 (損得と制約に直すところが残れば None)

    Returns
    ----------
    costs: Optional[dict]
        under_cost, over_cost, stock (書かなければ 0), step (書かなければ
        1). 刻みの他は列の名前で書いた項目なら列の名前のまま. 量を決める
        型でないか, 損得が欠けているか, 損が 2 つとも 0 か, 刻みが 0 以下
        なら None
    """
    if not isinstance(decision, dict) or decision.get("type") != "quantity":
        return None
    found: dict[str, Any] = {"stock": 0.0, "step": 1.0}
    for name in ("under_cost", "over_cost", "stock", "step"):
        value = decision.get(name)
        if value is None and name in found:
            continue
        if isinstance(value, str) and value.strip() and name != "step":
            found[name] = value
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        found[name] = float(value)

    # 損が数なら, 境目が決まる (2 つとも 0 でない) 場合だけ
    losses = (found["under_cost"], found["over_cost"])
    if found["step"] <= 0 or (
        decision_threshold(decision) is None
        and not any(isinstance(value, str) for value in losses)
    ):
        return None
    costs = {name: found[name]
             for name in ("under_cost", "over_cost", "stock", "step")}

    return costs


def payoff_columns(decision: Optional[dict]) -> Optional[list[str]]:
    """
    テンプレートが行ごとの損得で損の差の表を書くのに使う, 損得か今ある量を書いた列の
    名前を返す関数

    Parameters
    ----------
    decision: Optional[dict]
        受け渡しの推論の意思決定. 直す所が残っていて決まらないときは None

    Returns
    ----------
    columns: Optional[list[str]]
        損得を書いた列の名前 (書いた順. 同じ列は 1 つ). 「振り分ける」か
        「対象を選ぶ」(効果は防げる割合) で, 陽性クラスがあり, 損得の
        どれかを列の名前で書いたときと, 「量を決める」で損か今ある量を列の
        名前で書いたときだけ返す. 損得を全て数で書いたときと, 条件に合わ
        ないときは None
    """
    # 量を決める型は損と今ある量 (quantity_costs と同じ条件)
    costs = quantity_costs(decision)
    if costs is not None:
        named = [value for value in costs.values() if isinstance(value, str)]
        return list(dict.fromkeys(named)) or None

    # 陽性クラスが無い問題と, 効果が uplift の問題は対象外 (損得を数で
    # 書いた問題は decision_costs の表)
    if not isinstance(decision, dict) or (
        decision.get("positive") in (None, "")
        or decision.get("effect_kind") == "uplift"
    ):
        return None
    names = {
        "triage": ("miss_cost", "false_alarm_cost"),
        "select": ("value", "effect", "cost"),
    }.get(str(decision.get("type")))
    if names is None:
        return None
    columns: list[str] = []
    for name in names:
        value = decision.get(name)
        if isinstance(value, str) and value.strip():
            if value not in columns:
                columns.append(value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
    if not columns:
        return None

    return columns


def payoff_name(decision: Optional[dict]) -> str:
    """
    列の名前で書いた項目の呼び方を返す関数

    Parameters
    ----------
    decision: Optional[dict]
        受け渡しの推論の意思決定

    Returns
    ----------
    name: str
        「損得」. 「量を決める」で今ある量を列の名前で書いていれば,
        「損得と今ある量」か「今ある量」
    """
    costs = quantity_costs(decision) or {}
    losses = any(isinstance(costs.get(name), str)
                 for name in ("under_cost", "over_cost"))
    if not isinstance(costs.get("stock"), str):
        return "損得"

    return "損得と今ある量" if losses else "今ある量"


def uncountable_reason(problem: dict) -> Optional[str]:
    """
    問題の設定で答えた損得で数える仕組みが, 学習のスクリプトにまだ無い
    課題なら, その理由を返す関数

    答えやデータを直しても数えられないので, 判定の色は変えず, 損得で数えて
    いないことだけを判定の文で伝える (直し方を伝えられる理由は, 学習の
    スクリプトが save_uncounted で書く)

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    reason: Optional[str]
        理由の文. 損得を答えていないか, 損得で数えられる課題なら None
    """
    # 損得を答えた列の予測だけ (値段と発注の判断は, 自分のテンプレートで数える)
    problem = upgrade_problem(problem)
    decision = decision_of(problem) or {}
    kind = decision.get("type")
    if kind not in COUNTED_DECISIONS or skeleton_type(problem) != "column":
        return None

    # 行ごとに損得が変わる書き方と, 効果の書き方
    named = any(isinstance(decision.get(name), str)
                for name in DECISION_FIELDS[kind])
    reason = None
    if decision.get("effect_kind") == "uplift":
        reason = UNCOUNTABLE["uplift"]
    elif named and content_kind_of(problem):
        reason = UNCOUNTABLE["content"]

    return reason


def needs_plain_rival(problem: dict) -> bool:
    """
    損の差の表に, 予測を使わずに決める相手 (trivial_kind が no_prediction)
    の行が要る課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    needed: bool
        損得を列の名前で書いた「振り分ける」か「対象を選ぶ」か. 損得が行ごとに
        違うと, いつも同じ行動をとる相手に勝っただけでは, 予測が役に立って
        いるか分からない. 損得が全て数なら, 予測を使わずに決めても, どの行
        も同じ行動になるので要らない
    """
    decision = decision_of(upgrade_problem(problem)) or {}
    needed = (decision.get("type") in ("select", "triage")
              and payoff_columns(decision) is not None)

    return needed


def answers_payoff(problem: dict) -> bool:
    """
    学習のスクリプトが, 問題の設定で答えた損得で数える課題かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (段に分けた問題は, 段を取り出した問題)

    Returns
    ----------
    counted: bool
        損得の表か, 数えられなかった理由のどちらかを必ず残す課題か
    """
    problem = upgrade_problem(problem)
    decision = decision_of(problem) or {}
    counted = (
        decision.get("type") in COUNTED_DECISIONS
        and skeleton_type(problem) == "column"
        and uncountable_reason(problem) is None
    )

    return counted


def always_names(problem: dict) -> tuple[str, str]:
    """
    損の差の表の, いつも行動する相手といつも行動しない相手の名前を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    names: tuple[str, str]
        行動の言い方 (action.terms.action) から作る「いつも<行動>場合」と
        「いつも<行動しない>場合」. 言い方が無ければ「行動する」, 行動
        しない言い方を作れなければ「行動しない」で作る
    """
    # 結論の文と同じ行動の言い方 (頭の助詞を除く)
    action = active_value(problem, "action.terms.action")
    verb = verb_of(action) if isinstance(action, str) else ""
    negative = negate(verb) if verb else None
    names = (f"いつも{verb or '行動する'}場合",
             f"いつも{negative or '行動しない'}場合")

    return names


def decision_unit(problem: dict) -> Optional[str]:
    """
    損の差の表の, 行の数え方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    unit: Optional[str]
        行動の対象の数え方 (action.terms.unit). 行動の言い方も答えたとき
        だけ使う決まりなので, 言い方が無ければ None
    """
    action = active_value(problem, "action.terms.action")
    unit = active_value(problem, "action.terms.unit")
    if not (isinstance(action, str) and action.strip()):
        return None
    if not (isinstance(unit, str) and unit.strip()):
        return None

    return unit.strip()


def literal(value: Any) -> str:
    """
    値を, 学習のスクリプトに書ける Python の式にする関数

    Parameters
    ----------
    value: Any
        辞書, 並び, 文字列, 数, 真偽値か None

    Returns
    ----------
    text: str
        式 (文字は二重引用符. 長い辞書は 1 項目ずつ折り返し, 長い文字列は
        括弧の中で空白か句読点の後で折り返す)
    """
    # 長い辞書は 1 項目ずつ, 長い文字列は括弧の中でつなぐ形
    text = expression(value)
    if isinstance(value, dict) and len(text) > 60:
        items = [f"    {expression(key)}: {expression(item)}"
                 for key, item in value.items()]
        text = "{\n" + ",\n".join(items) + "\n}"
    elif isinstance(value, str) and len(text) > 60:
        pieces = [json.dumps(piece, ensure_ascii=False)
                  for piece in text_pieces(value, 30)]
        text = "(\n" + "\n".join(f"    {piece}" for piece in pieces) + "\n)"

    return text


def expression(value: Any) -> str:
    """
    値を 1 行の Python の式にする関数

    Parameters
    ----------
    value: Any
        辞書, 並び, 文字列, 数, 真偽値か None

    Returns
    ----------
    text: str
        式 (文字は JSON の文字列. 真偽値と None は Python の名前. 有限で
        ない数は float の式. 他の値は文字にする)
    """
    # 型ごとの式 (JSON の true, null は Python では名前のエラーになるため)
    if value is None or isinstance(value, bool):
        text = repr(value)
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = repr(value) if math.isfinite(value) else f'float("{value}")'
    elif isinstance(value, (list, tuple)):
        text = "[" + ", ".join(expression(item) for item in value) + "]"
    elif isinstance(value, dict):
        text = "{" + ", ".join(f"{expression(key)}: {expression(item)}"
                               for key, item in value.items()) + "}"
    else:
        text = json.dumps(str(value), ensure_ascii=False)

    return text


def text_pieces(value: str, size: int) -> list[str]:
    """
    文字列を, 決まった長さほどの切れ目の良い片に分ける関数

    Parameters
    ----------
    value: str
        文字列
    size: int
        片の長さの上限

    Returns
    ----------
    pieces: list[str]
        片の並び (つなぐと元に戻る. 空白か句読点の後で切り, 無ければ長さ
        で切る)
    """
    # 上限の半分より後ろの, 最後の空白か句読点の後
    pieces = []
    rest = value
    while len(rest) > size:
        head = rest[:size]
        cut = max(head.rfind(mark, size // 2) for mark in " ,.、。)")
        cut = cut + 1 if cut >= 0 else size
        pieces.append(rest[:cut])
        rest = rest[cut:]
    pieces.append(rest)

    return pieces


def comment_lines(text: str, indent: str = "    ") -> str:
    """
    文を, 79 文字に収まる 1 行ずつのコメントにする関数

    Parameters
    ----------
    text: str
        文 (改行は空白に)
    indent: str = "    "
        行頭の空白

    Returns
    ----------
    lines: str
        「# 」で始まる行
    """
    # 日本語も 1 文字と数えた折り返し
    flat = " ".join(str(text).split())
    wrapped = textwrap.wrap(flat, width=70 - len(indent)) or [""]
    lines = "\n".join(f"{indent}# {line}" for line in wrapped)

    return lines


def training_script(
    problem: dict, stages: dict, data_file: Optional[Path] = None,
    dropped: bool = False, current_key: str = "action.current"
) -> str:
    """
    問題の設定から学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    stages: dict
        受け渡し (handoff の結果)
    data_file: Optional[Path] = None
        プロジェクトに写すデータ (プロジェクトからの相対. 無ければ None)
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか (train.log
        にそう書く)
    current_key: str = "action.current"
        比べる相手を答える場所 (段に分けた問題の最後でない段は
        ml.parts.<番号>.current. 比べない理由の文に書く)

    Returns
    ----------
    script: str
        train.py の中身
    """
    # 比べる相手: 比べられれば今のやり方と比べる部分, 無理なら理由の注記
    task = stages["data"]["task"]
    metric = stages["training"]["metric"]
    inference = stages["inference"]
    kind = content_kind(stages)
    reason = baseline_reason(problem, stages, data_file, current_key)
    reported = reported_value(problem) if kind is not None else None
    call = ""
    if reason is None and data_file is not None:
        baseline = baseline_code(problem, stages, data_file, literal)
        compare = ("\n    # 今のやり方との比べ (推論パッケージの作成で止まっても表が残る"
                   "ように, 推論パッケージの前.\n    # 比べられなくても止めない)"
                   "\n    current = attempt(\n        experiment, "
                   "\"今のやり方との比較\", compare_baseline, trainer.model,\n"
                   "        dataset, experiment, center, scale\n"
                   "    ) or STOPPED_CURRENT\n")
    elif reported is not None:
        # 1 件の中身で学ぶデータの, 答えた今のやり方での指標の値とテスト用の
        # 値の並べ (テスト用の分割が無ければ, 並べないことを train.log に)
        key = "accuracy" if task == "classification" else metric
        value = "accuracy" if task == "classification" else "value"
        baseline = "\n\n" + reported_code(problem, literal, key)
        baseline += reported_current(problem, literal, key)
        call = ("\n\n    # 答えた今のやり方での指標の値と並べる\n    "
                "attempt(experiment, \"今のやり方との比較\", save_reported,\n"
                f'            experiment, "{key}", {value}.item())')
        compare = ""
    elif kind is not None:
        # 1 件の中身で学ぶデータで答えていなければ, 比べない理由をコメント
        # と train.log に
        hint = content_hint(problem, task)
        baseline = "\n" + baseline_note(problem, str(reason), comment_lines,
                                        retry=False, hint=hint)
        baseline += ("\n\n# 今のやり方と比べない理由 (train.log に書く)\n"
                     f"BASELINE_REASON = {literal(f'{reason}. {hint}')}")
        baseline += untested_code(problem, stages, str(reason), literal,
                                  current_key)
        compare = ("\n    # 今のやり方と比べない理由\n    experiment.logger."
                   "info(f\"今のやり方とは比べません: {BASELINE_REASON}\")\n")
    else:
        baseline = baseline_note(problem, str(reason), comment_lines)
        baseline += untested_code(problem, stages, str(reason), literal,
                                  current_key)
        compare = ""

    # 正解が今の処理の出力なら, 何との一致かを task.yaml に書く (評価の
    # 画面と train.log が「その処理を超えられない」と出す)
    process = process_task(problem)
    process_task_text = (
        "\n\n# 正解は今の処理の出力 (問題の設定の答え). task.yaml に書き, "
        "指標がその処理との\n# 一致を測ることを評価に残す\n"
        f"TASK = {literal(process)}" if process else ""
    )
    process_write = (
        "\n\n    # 正解の出どころ (今の処理) を task.yaml に書く (指標はその"
        "処理との一致を測り,\n    # その処理を超えられないことを評価に"
        "残す)\n    write_task(experiment, TASK)" if process else ""
    )

    # 学習済みの重みを元に学ぶなら, 作り方の関数と行 (一から学習は足さない)
    method = active_value(problem, f"{PART}.method")
    based = method in BASED_METHODS

    # テスト用の分割が無いときの記録 (答えた値と並べるなら, それも)
    no_test = "せず, 答えた値とも並べません" if call else "しません"

    # 量を決める型なら, 推論の段階と同じ決め方で置く量の損の差の表を書く
    # (回帰と予測だけ)
    decision = inference["decision"]
    quantity = (quantity_costs(decision) if task != "classification"
                else None)

    # 損得か今ある量を列の名前で書いたなら, 行ごとの値を元のデータの同じ
    # 行から読み, 推論の段階と同じ関数で損の差の表を書く (表のデータだけ)
    named = (payoff_columns(decision) if quantity is not None
             or task == "classification" else None)
    payoffs = named if data_file is not None and kind is None else None
    if named is not None and payoffs is None:
        quantity = None
    reads = "compare_baseline" in compare or payoffs is not None

    # 損得を答えたのに, 書き出すときに数えられないと分かれば, 理由を書く
    uncounted = None
    if answers_payoff(problem):
        if dropped:
            uncounted = DROPPED_UNCOUNTED
        elif data_file is None and named is not None:
            uncounted = (NO_DATA_UNCOUNTED[0].format(
                what=payoff_name(decision)
            ), NO_DATA_UNCOUNTED[1])
    note = Template(UNCOUNTED_NOTE).substitute(
        reason=literal(uncounted[0]), advice=literal(uncounted[1])
    ) if uncounted is not None else ""

    # 行ごとの損得を読む部分 (行のそろえは, 今のやり方と比べる部分が無ければ
    # 足す)
    reading = ""
    if payoffs is not None:
        if not (reason is None and data_file is not None):
            reading = align_code(problem, stages, data_file, literal)
        reading += LEFT_PART + Template(PAYOFF_VALUES).substitute(
            columns=literal(payoffs), what=literal(payoff_name(decision))
        )

    # 頭 (分類と量の損の差の表と, 比べるときと損得の列を読むときだけ pandas と
    # 元のデータの読み込み. 量の損の差の表は numpy と ML-Inference の量の
    # 決め方, 損得の列の損の差の表は ML-Inference の行動と損得の決め方)
    standard = ["from copy import deepcopy", "from importlib import metadata"
                ] if based else []
    if reads:
        standard += ["from dataclasses import replace",
                     "from io import StringIO"]
    head = Template(HEAD).substitute(
        name=literal(str(problem.get("name", ""))),
        predict=literal(str(active_value(problem, f"{PART}.what") or "")),
        decision=literal(inference["decision"]),
        conclusion=literal(inference["conclusion"]),
        pandas=("\nimport numpy as np" if reads or quantity is not None
                else "")
        + ("\nimport pandas as pd" if reads or quantity is not None
           or task == "classification" else ""),
        quantity_imports=QUANTITY_IMPORTS if quantity is not None else (
            PAYOFF_IMPORTS if payoffs is not None else ""
        ),
        eda_names="(\n    STEP_NAMES, STEPS, Data, Dataset, load_data, "
        "load_dataset,\n    model_inputs, prepare\n)" if reads else (
            "(\n    STEP_NAMES, STEPS, Dataset, load_data, load_dataset,"
            " model_inputs\n)" if task == "classification"
            else "Dataset, load_dataset, model_inputs"
        ),
        # 結果の良し悪しの判定の表をいつも書くための save_evaluation
        found_names=("Experiment, Trainer, load_project_config, "
                     "save_evaluation,\n    start_experiment"
                     + (", write_task" if process else "")),
        process_task=process_task_text,
        modelcontrol_names=(
            "(\n    build_model, load_spec, pretrained_info, validate\n)"
            if based else "build_model, validate"
        ),
        standard_imports="".join(
            f"{line}\n" for line in sorted(standard, key=str.split)
        ),
    )

    # タスクごとの step と評価 (回帰と予測で出力の形が分布なら, 分位点を
    # 学ぶ step と 0.5 の分位点の評価)
    distribution = task != "classification" and (
        is_column_distribution(problem)
    )
    position = task == "regression" and active_value(
        problem, f"{PART}.output"
    ) == "position"
    several = (task != "classification" and not distribution
               and (stages["model"]["outputs"] or 1) > 1)
    if task == "classification":
        threshold = outcome_threshold(inference["decision"])
        body = positive_code(problem) + Template(
            CLASSIFICATION_STEP
        ).substitute(
            baseline=baseline, reported=call, no_test=no_test,
            positive=literal(positive_text(problem)),
            threshold=literal(None if threshold is None else (
                threshold["value"]
            )),
            inclusive=literal(
                threshold is not None and threshold["inclusive"]
            ),
            costs=literal(decision_costs(inference["decision"])),
            always=literal(always_names(problem)),
            unit=literal(decision_unit(problem)),
            column_decision=PAYOFF_CALL if payoffs is not None else (
                f"{UNCOUNTED_CALL[1:]}\n" if note else ""
            )
        ) + UNCOUNTED_STEP + note + DECISION_ROW
        if payoffs is not None:
            body += reading + PAYOFF_STEP
        scaling = "分類は番号のまま"
        scale_lines = "    center, scale = 0.0, 1.0"
        train_target, valid_target = "y_train", "y_valid"
        target_scale = "None"
    else:
        key, expression, test_expression, label = regression_metric(
            metric
        )
        step = REGRESSION_STEP
        if distribution:
            step = DISTRIBUTION_CLASSES + REGRESSION_STEP[
                REGRESSION_STEP.index("\n\ndef evaluate_test("):
            ]
        # 英字の名前 (MAE など) だけ, 前に空白を入れる
        metric_label = label if key == metric else "二乗誤差"
        body = Template(REGRESSION_UNIT).substitute(
            original_unit=ORIGINAL_UNIT, rebuilt_unit=REBUILT_UNIT
        ) + COVERS + Template(step).substitute(
            key=key, expression=expression,
            distance=position_lines(problem, metric, " " * 8),
            test_distance=position_lines(problem, metric, " " * 4),
            metric_label=spaced_name(metric_label),
            test_expression=test_expression,
            test_label=spaced_name(label), baseline=baseline, reported=call,
            no_test=no_test, quantity=Template(QUANTITY_CALL).substitute(
                distribution=literal(distribution),
                save="save_quantity" if payoffs is None
                else "save_column_quantity"
            ) if quantity is not None else UNCOUNTED_CALL if note else ""
        )
        if note or payoffs is not None:
            body += UNCOUNTED_STEP + note
        if quantity is not None:
            body += DECISION_ROW + (reading or LEFT_PART) + Template(
                QUANTITY_STEP
            ).substitute(
                costs=literal(quantity), unit=literal(decision_unit(problem))
            )
        if payoffs is not None:
            body += COLUMN_QUANTITY_STEP
        scaling = "目的の値は学習用の平均と標準偏差で標準化"
        scale_lines = ("    center, scale = y_train.mean().item(), "
                       "y_train.std().item()")
        train_target = "(y_train - center) / scale"
        valid_target = "(y_valid - center) / scale"
        target_scale = '{"center": center, "scale": scale}'
        if several:
            # 正解の列が複数なら列ごとに標準化 (推論パッケージには数の並び.
            # 分布の出力の大きさは水準の数で, 正解の列は 1 つ)
            scaling = "目的の値は正解の列ごとに学習用の平均と標準偏差で標準化"
            scale_lines = ("    center, scale = y_train.mean(dim=0), "
                           "y_train.std(dim=0)") + (
                STILL_ACTIONS if follows_demonstrations(problem) else ""
            )
            target_scale = ('{"center": center.tolist(), '
                            '"scale": scale.tolist()}')
    tail = Template(MAIN).substitute(
        scaling=scaling, scale_lines=scale_lines,
        train_target=train_target, valid_target=valid_target,
        target_scale=target_scale,
        compare=compare.replace("compare_baseline, trainer.model",
                                "compare_baseline, point")
        if distribution else compare,
        current="current" if "compare_baseline" in compare else (
            "REPORTED" if call else "UNTESTED"
        ),
        inputs_log=MATERIALS_LOG if added_materials(problem)
        else INPUTS_LOG[kind], decision_log=DECISION_LOG if dropped
        else "", predict_log=predict_log(problem),
        based_check=BASED_CHECK if based else "",
        process_write=process_write,
        bundle_decision="bundle_decision(dataset, DECISION)" if task
        == "classification" else "DECISION",
        # 推論パッケージにも正解の出どころを入れる (推論の結論が「その処理を
        # 超えられない」と出す)
        bundle_target=',\n        target=TASK["target"]' if process else "",
        based_apply=(BASED_HEAD_APPLY if based and task == "classification"
                     else BASED_APPLY if based else ""),
        added=(",\n        added" if based and task == "classification"
               else ""),
        quantile_check=QUANTILE_CHECK if distribution else "",
        width_check=WIDTH_CHECK if distribution else "",
        positive_check=POSITIVE_CHECK if task == "classification" else "",
        single_check="" if task == "classification" or several
        else SINGLE_CHECK,
        step_args=", quantiles" if distribution else "",
        point_line=POINT_LINE if distribution else "",
        point="point" if distribution else "trainer.model",
        interval_line=INTERVAL_LINE if distribution else "",
        bundle_form=(BUNDLE_FORM if distribution
                     else POSITION_FORM if position else ""),
    )
    if based:
        body += based_step(method, method != "head"
                           and task == "classification")
    rows = (CLASSIFICATION_METRIC_ROWS if task == "classification"
            else REGRESSION_METRIC_ROWS)
    script = (head + metric_constants(metric) + METRIC_COMMON + rows + FEED
              + ATTEMPT + body)
    script += tail
    script = add_train_loader(script)

    # 1 件に入力データが 2 つ以上あるときだけ, 入力データの組を受け取る形に書き換える
    if added_materials(problem):
        script = several_materials(script, FEED)
    if (stages["data"].get("complex") or {}).get("input"):
        script = checked_input(
            checked_output(script, bool(added_materials(problem))), False
        )

    return script


def checked_input(script: str, target: bool) -> str:
    """
    学習のスクリプトの feed を, 実数の層に複素数の値が渡ったら直し方を伝えて
    止まる呼び方に替える関数

    Parameters
    ----------
    script: str
        学習のスクリプト (入力データが 1 つか, 2 つ以上)
    target: bool
        正解も複素数か

    Returns
    ----------
    script: str
        呼び方を替えたスクリプト
    """
    start = script.index("def feed(")
    end = script.index("\n\n\n", start)
    calls = script[start:end].replace("= model(", "= call_model(model, ")
    guard = CALL_MODEL.substitute(advice=COMPLEX_INPUT_ADVICE[target])
    script = script[:start] + guard + calls + script[end:]

    return script


def checked_output(script: str, several: bool) -> str:
    """
    値やクラスを当てる学習のスクリプトの feed に, モデルの出力が実数かの確認
    を足し, 学習の前に 1 バッチを流して確かめる関数

    Parameters
    ----------
    script: str
        学習のスクリプト (入力データが 1 つか, 2 つ以上)
    several: bool
        1 件に入力データが 2 つ以上あるか

    Returns
    ----------
    script: str
        確認を足したスクリプト
    """
    start = script.index("def feed(")
    place = script.index("return output", start)
    indent = script[script.rindex("\n", 0, place) + 1:place]
    script = (script[:start] + CHECK_REAL + script[start:place]
              + f"check_real(output)\n{indent}" + script[place:])

    # 学習の前の確認 (入力データが 2 つ以上なら, 入力データごとの初めの 2 件)
    batch = "[value[:2] for value in x_train]" if several else "x_train[:2]"
    place = script.index("    # 実験にコピーしたモデルの定義からの組み立て")
    script = (script[:place] + Template(COMPLEX_BATCH).substitute(batch=batch)
              + script[place:])

    return script


def regression_metric(metric: str) -> tuple[str, str, str, str]:
    """
    回帰と予測のテンプレートが記録する指標の, step の名前, step の式, テスト用の
    式, 名前を返す関数

    位置の指標 (位置を決めて動かす型の回帰だけ) の式は, position_lines
    の行が求める値 (distance と inside) を読む

    Parameters
    ----------
    metric: str
        最良を選ぶ指標 (受け渡しの training.metric)

    Returns
    ----------
    found: tuple[str, str, str, str]
        step の名前, step の式, テスト用の式, 名前 (指標の名前の表の名前)
    """
    # MAE と RMSE は表のまま. 位置の指標は距離の平均か, 上限以下の行の割合
    if metric in REGRESSION_METRICS:
        found = REGRESSION_METRICS[metric]
        return found
    expression = ("distance.mean()" if metric == "position_error"
                  else "inside.mean()")
    found = (metric, expression, expression, METRIC_NAMES[metric])

    return found


def tolerance_of(problem: dict) -> Any:
    """
    許容範囲に入った割合で使う, 成功とみなすずれの上限を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    tolerance: Any
        位置を決めて動かす型の tolerance. 損得を聞かない課題では, 指標の
        問いの答え (答えていなければ None)
    """
    # 損得を聞かない課題だけの問いの答えを先に読む (2 つの問いはどちらか
    # 片方しか聞かない)
    tolerance = active_value(problem, TOLERANCE)
    decision = active_value(problem, "action.decision")
    if tolerance is None and isinstance(decision, dict):
        tolerance = decision.get("tolerance")

    return tolerance


def position_lines(problem: dict, metric: str, indent: str) -> str:
    """
    位置の指標の式の前に置く, 距離 (distance) と許容範囲に入ったか
    (inside) を求める行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (許容範囲に入った割合なら, 成功とみなすずれの上限を
        読む. 書き出せる問題では正の数)
    metric: str
        最良を選ぶ指標 (受け渡しの training.metric)
    indent: str
        行の頭の空白

    Returns
    ----------
    lines: str
        行ごとに改行で始まる行 (位置の指標でなければ空)
    """
    # 平均位置誤差は距離だけ. 許容範囲に入った割合は上限との比べも
    lines = ""
    if metric in ("position_error", "within_tolerance"):
        lines = POSITION_DISTANCE.format(indent=indent)
    if metric == "within_tolerance":
        tolerance = float(tolerance_of(problem))
        lines += POSITION_INSIDE.format(indent=indent,
                                        tolerance=repr(tolerance))

    return lines


def metric_constants(
    metric: Optional[str], place: str = "正解の列ごとに",
    unit: str = "行ごとの"
) -> str:
    """
    学習のスクリプトに書く, 列ごとに比べる指標の定数の行を作る関数

    Parameters
    ----------
    metric: Optional[str]
        問題の設定で選んだ指標 (受け渡しの training.metric)
    place: str = "正解の列ごとに"
        モデルと相手を何ごとに比べたかの言い方 (数値の配列は「チャンネル
        ごとに」)
    unit: str = "行ごとの"
        差を何ごとに取ったかの言い方 (数値の配列は「件ごとの」)

    Returns
    ----------
    code: str
        前に空行を 2 つ, 後に空行を 1 つ置いた, TRIVIAL_METRIC,
        TRIVIAL_METRIC_NAME, METRIC_NOTE の行. 比べられる指標 (mae, rmse,
        loss, accuracy, position_error と, 文の cer と, 時間の区間の
        segment_error と, 雑音の除去の si_sdr) でなければ, どれも None か
        空
    """
    # 画面の名前は ML-Quest の指標の名前 (訳さない)
    # 英字で始まるか終わる名前 (MAE など) だけ前後を空ける. 平均位置誤差
    # は座標の列をまとめて比べる
    name = TRIVIAL_METRIC_NAMES.get(metric or "")
    whole = metric == "position_error"
    note = "" if name is None else (
        f"指標のある行は問題の設定で選んだ{spaced(name)}で、"
        + ("座標の列をまとめて、モデルと相手を比べた結果です。" if whole
           else f"モデルと相手を{place}比べた結果です。")
        + f"差はモデル − 相手で、{unit}{spaced(ROW_DIFFS[metric])}の平均"
        "と標準偏差です。" + RATIO_NOTES.get(str(metric), "")
        + HIGHER_NOTES.get(str(metric), "")
    )
    code = (
        "\n\n# 問題の設定で選んだ指標と画面の名前 (結果の良し悪しの判定の"
        "表に, 正解の\n# 列ごとにこの指標で比べる相手と比べた行を足す)\n"
        f"TRIVIAL_METRIC = {literal(metric if name else None)}\n"
        f"TRIVIAL_METRIC_NAME = {literal(name)}\n"
        f"METRIC_NOTE = {literal(note)}\n"
    )

    return code


def process_task(problem: dict) -> Optional[dict]:
    """
    正解が今の処理の出力のときの, task.yaml に書く何の実験かを返す関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    task: Optional[dict]
        role, output, what, target (kind は column か, 正解が数値の配列なら
        array, origin は今の処理の名前と設定. ML-EDA の origin_of と同じ
        形). 正解の出どころが今の処理でなければ None
    """
    # 表のデータセットは正解の出どころを持たないので, 問題の設定の答えから
    origin = origin_of(problem)
    if origin["type"] != "process":
        return None
    task = {
        "role": active_value(problem, f"{PART}.role"),
        "output": active_value(problem, f"{PART}.output"),
        "what": active_value(problem, f"{PART}.what"),
        "target": {"kind": ARRAY_KIND if active_value(
            problem, f"{PART}.target.kind"
        ) == ARRAY_KIND else "column", "origin": origin},
    }

    return task


def method_label(method: str) -> str:
    """
    作り方の選択肢の名前を返す関数

    Parameters
    ----------
    method: str
        作り方 (METHODS の値)

    Returns
    ----------
    label: str
        選択肢の名前 (知らない値はそのまま)
    """
    label = next((item["label"] for item in METHODS
                  if item["value"] == method), method)

    return label


def based_step(method: str, rival: bool) -> str:
    """
    学習済みの重みを元に学ぶ作り方の関数 (BASED_STEP) を, 作り方を入れて作る
    関数

    Parameters
    ----------
    method: str
        作り方 (head, partial, finetune のどれか)
    rival: bool
        本体を止めて頭だけ学習したモデルを比べる相手にするか

    Returns
    ----------
    code: str
        学習のスクリプトに書くコード. 相手の名前は作り方「頭だけ」の
        選択肢の名前から作る
    """
    code = Template(BASED_STEP).substitute(
        method=literal(method), label=literal(method_label(method)),
        head_rival=literal(rival),
        head_label=literal(f"{method_label('head')}したモデル")
    )

    return code


def content_hint(problem: dict, task: Optional[str]) -> str:
    """
    1 件の中身で学ぶデータで, 今のやり方での指標の値を答えれば並べられる
    ことの文を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    task: Optional[str]
        タスク

    Returns
    ----------
    hint: str
        文 (分類は accuracy, 回帰と予測は誤差の指標と並べる)
    """
    # 骨組みのテスト用の評価が求める指標
    hint = reported_hint(problem, "accuracy" if task ==
                         "classification" else "mae か rmse")

    return hint


def spaced_name(name: str) -> str:
    """
    日本語の後ろに置く指標の名前に, 英字で始まるときだけ空白を足す関数

    Parameters
    ----------
    name: str
        指標の名前 (MAE, 二乗誤差 など)

    Returns
    ----------
    spaced: str
        英字で始まれば前に半角の空白を足した名前
    """
    return f" {name}" if name[:1].isascii() else name


def experiment_name(problem: dict, name: Optional[str]) -> str:
    """
    実験の名前 (ディレクトリの名前) を決める関数

    Parameters
    ----------
    problem: dict
        問題の設定
    name: Optional[str]
        指定した名前

    Returns
    ----------
    text: str
        文字と数字と _ と - だけの名前 (省略すると目的の列とタスクか,
        正解の種類と役割から. 日本語の列の名前も残す)
    """
    # 区切りや空白などのディレクトリに使いにくい文字の _ への置き換え.
    # ファイルの組の既定は正解の種類と役割
    target = active_value(problem, f"{PART}.target.column")
    task = active_value(problem, f"{PART}.task")
    default = (block_name(problem) if uses_blocks(problem)
               else "compose" if is_composed(problem)
               else f"{target}_{task}" if is_column_part(problem)
               else policy_name(problem) if is_policy_part(problem)
               else rank_name(problem) if is_rank_part(problem)
               else group_name(problem) if is_group_part(problem)
               else anomaly_name(problem) if is_anomaly_part(problem)
               else uplift_name(problem) if is_uplift_part(problem)
               else price_name(problem) if is_price_part(problem)
               else demand_name(problem) if is_demand_part(problem)
               else items_name(problem))
    raw = name or default
    text = re.sub(r"[^\w-]+", "_", raw).strip("_") or "problem"

    return text


def requires_text(libraries: list[str], stages: dict) -> str:
    """
    config の一番上の requires (学習に要る機能の名前) を作る関数

    Parameters
    ----------
    libraries: list[str]
        学習のスクリプトが読み込むライブラリの機能の名前
    stages: dict
        受け渡し (requires に問題の設定から要る機能の名前)

    Returns
    ----------
    text: str
        コメントと requires の行 (末尾に空行)
    """
    # 読み込むライブラリと問題の設定から要る機能 (同じ名前は 1 回)
    names = list(dict.fromkeys([*libraries, *stages["requires"]]))
    text = ("# 学習に必要な機能 (ML-Found の登録簿の名前). 学習の前に確かめ, "
            "足りなければ\n# 入れ方を示して止まる\n"
            f"requires: [{', '.join(names)}]\n")

    return text


def config_text(problem: dict, stages: dict, name: Optional[str]) -> str:
    """
    config の基準を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    stages: dict
        受け渡し
    name: Optional[str]
        実験の名前

    Returns
    ----------
    text: str
        configs/default/train.yaml の中身
    """
    # accuracy は同じ値を取りやすいので, 同じ値なら loss で比較
    training = stages["training"]
    tiebreak = ("\n  # accuracy が同じなら loss で比べる\n"
                "  monitor_tiebreak: valid/loss\n"
                "  monitor_tiebreak_mode: min"
                if training["metric"] == "accuracy" else "")
    array = active_value(problem, f"{PART}.target.kind") == ARRAY_KIND
    note = (f" ({ARRAY_MONITOR_NOTE})"
            if array and training["metric"] != "loss"
            else " (RMSE は二乗誤差で選ぶ. 並びは同じ)"
            if training["metric"] == "rmse"
            else (f" ({METRIC_NAMES[training['metric']]} は"
                  f"{LOSS_MONITORED[training['metric']]}ので, 学習では "
                  "loss で選ぶ)")
            if training["metric"] in LOSS_MONITORED else "")

    # 学習済みの重みを一部か全体で学び直すなら, 重みを大きく崩さない学習率.
    # 学習済みの重みを元に学ぶなら, メモリに収まる小さなバッチ
    method = active_value(problem, f"{PART}.method")
    text = CONFIG.substitute(
        lr="0.0001  # 学習済みの重みを大きく崩さないように小さく"
        if method in ("partial", "finetune") else "0.001",
        trainable=TRAINABLE if method == "partial" else "",
        batch_size="16  # 学習済みのモデルは 1 件あたりのメモリが多いので小さく"
        if method in BASED_METHODS else "64",
        quantiles=(
            "\n  # 学ぶ分位点の水準 (0 より大きく 1 より小さい小さい順の並びで"
            "\n  # 0.5 を含む. モデルの出力の大きさは水準の数)\n"
            f"  quantiles: {list(COLUMN_QUANTILES)}"
            if is_column_distribution(problem) else ""
        ),
        experiment=json.dumps(experiment_name(problem, name),
                              ensure_ascii=False),
        monitor=training["monitor"], mode=training["mode"],
        tiebreak=tiebreak, monitor_note=note,
        requires=requires_text(
            COLUMN_LIBRARIES + recipe_features(recipe_from(problem)["recipe"])
            + (["huggingface"] if used_base(problem, content_kind_of(problem))
               else []),
            stages
        ),
    )

    return text


def column_lines(data: dict, used: set[str]) -> list[str]:
    """
    README のデータの分析の, 学習に使ってよい列と使わない列の行を作る関数

    Parameters
    ----------
    data: dict
        受け渡しのデータの分析の値
    used: set[str]
        足した入力データに選んだ列 (使わない列の行には書かない)

    Returns
    ----------
    lines: list[str]
        字下げした箇条の行 (答えが無ければ空)
    """
    # 予測の時点で分かる列と, 分からない列と使ってはいけない列
    lines = []
    if data["known"]:
        lines.append("    - 学習に使ってよい列 (予測の時点で分かる列): "
                     + ", ".join(f"`{name}`" for name in data["known"]))
    drop = [name for name in data["drop"] if name not in used]
    split = ", 分割にだけ使う列" if data.get("group_column") in drop else ""
    if drop:
        lines.append("    - 学習に使わない列 (予測の時点で分からない列と, "
                     f"使ってはいけない列{split}): "
                     + ", ".join(f"`{name}`" for name in drop))

    return lines


def project_readme(
    problem: dict, stages: dict, data_file: Optional[Path] = None,
    dropped: bool = False, current_key: str = "action.current",
    images: Optional[dict] = None
) -> str:
    """
    プロジェクトの README (課題の要約と次にすること) を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定
    stages: dict
        受け渡し
    data_file: Optional[Path] = None
        プロジェクトに写すデータ (プロジェクトからの相対. 無ければ None)
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか
    current_key: str = "action.current"
        比べる相手を答える場所 (段に分けた問題の最後でない段は
        ml.parts.<番号>.current. 比べない理由の文に書く)
    images: Optional[dict] = None
        プロジェクトにコピーする画像 (data.image_files の結果)

    Returns
    ----------
    text: str
        Markdown の文書
    """
    # 筋道の要約 (データを入れていれば, その名前)
    data = stages["data"]
    source = (data.get("source") or {}).get("source")
    lines = [f"# {problem.get('name', '')}", "",
             "ML-Quest で問題 (`problem.yaml`) から書き出した, "
             "ML-Found の学習のプロジェクトのテンプレート.", "", "## 課題から行動まで", ""]
    lines += [f"- {sentence}" for sentence in describe(problem)]

    # 正解が今の処理の出力なら, その処理を超えられないこと (train.py が
    # task.yaml に書く)
    if process_task(problem) is not None:
        lines += origin_lines(problem, None)
        lines.append("学習のスクリプトが処理の名前と設定を `task.yaml` と推論"
                     "パッケージに書くので, 学習・評価の段階の画面と推論の"
                     "結論にも同じ注意が出る.")

    # 次にすること (受け渡しの値を各段階で選ぶ)
    split = {"time": f"{SPLIT_NAMES['time']} (後の期間を検証用とテスト用に)",
             "group": f"{SPLIT_NAMES['group']} "
                      f"(`{data.get('group_column')}` の同じ値を同じ分割に)",
             "stratified": f"{SPLIT_NAMES['stratified']} "
                           "(クラスの割合をそろえて)"}.get(
                 data["split"], SPLIT_NAMES["random"])
    lines += [
        "", "## 次にすること", "",
        "学習に必要なもの (ML-Found と, `configs/default/train.yaml` の "
        "`requires` に書いた機能) は, 学習・評価の段階の「学習の準備」で確かめて"
        "入れられる. `python train.py` も足りなければ入れ方を示して止まる.",
        "",
        "1. **データの分析** (コードなら ML-EDA の `export_dat"
        "aset`): データを読み, 次の値でレシピを作り, このフォルダ"
        "の `outputs/dataset` に書き出す. 検証用の分割は必ず作る"
        + (f". データはこのフォルダの `data/{Path(source).name}` にコピーした"
           if source and Path(source).exists() else ""),
        f"    - 目的変数: `{data['target']}`, タスク: `{data['task']}`, "
        f"分割: {split}",
        *image_lines(images),
    ]
    if data["time_column"]:
        series = ", ".join(f"`{name}`" for name in data["series_by"])
        lines.append(
            f"    - 時刻の列: `{data['time_column']}` (読み込みで日時の列に"
            "指定する. 系列を分ける列が複数あると推定できないため)"
            + (f", 系列を分ける列: {series}" if series else "")
        )
    if data.get("min_lag"):
        lines.append(
            f"    - 過去の値の列は {data['min_lag']} 期前より古い値だけで作る "
            f"(ML-EDA の過去の値の手順の lags は {data['min_lag']} 以上, "
            f"移動平均の gap は {data['min_lag']}). 決める時点で分からない値で"
            "学習すると, 学習のときだけ当たる"
        )
    if data.get("horizon"):
        lines.append(
            f"    - 正解は {data['horizon']} 期先の目的の値にする (ML-EDA の"
            f"正解を先へずらす手順 `lead` の horizon {data['horizon']}. 過去"
            "の値の手順の後, 値を学ぶ手順より前に置く). 1 行は決める時点の"
            "値から先の値を当てる形になる"
        )

    # 複素数の配列は標準化のしかたとモデルの入力が実数の配列と違う
    kind = content_kind(stages)
    if (data.get("complex") or {}).get("input"):
        kind = "complex"
    used = material_columns({"materials": added_materials(problem)})
    lines += column_lines(data, used) if kind is None else [
        "    - "
        + content_text(CONTENT_DATA, BASED_CONTENT_DATA, kind, problem)
    ]
    lines += material_lines(problem) + demonstration_lines(problem)
    outputs = ("クラスの数 (softmax を付けない値)"
               if stages["model"]["outputs"] is None
               else str(stages["model"]["outputs"]))
    if is_column_distribution(problem):
        outputs = (
            "分位点の水準の数 (config の `model.quantiles`. 既定は "
            f"{', '.join(str(level) for level in COLUMN_QUANTILES)} の "
            f"{len(COLUMN_QUANTILES)} つ. 水準の小さい順). train.py は"
            "水準ごとの分位点を pinball loss で学び, 評価と今のやり方との"
            "比べは 0.5 の分位点で, テスト用の分割で区間 (最も小さい水準から"
            "最も大きい水準まで) に入った割合も記録する. 推論パッケージは"
            "出力の形を分布にし, 推論の結果に水準ごとの分位点 (`q:<水準>`) "
            "を出す"
        )
    horizon = stages["inference"].get("horizon")
    reason = baseline_reason(problem, stages, data_file, current_key)
    if reason is None:
        compare = (
            "今のやり方との比べを, 検証用とテスト用の評価の表 "
            f"(`evaluations/{EVALUATION_PREFIX}valid.json` と "
            f"`{EVALUATION_PREFIX}test.json`. 今のやり方の値が分かる行"
            "だけで求める) に書く"
        )
    elif kind is not None and reported_value(problem) is not None:
        compare = reported_sentence(
            problem, "accuracy" if data["task"] == "classification"
            else stages["training"]["metric"]
        )
    elif kind is not None:
        compare = (f"今のやり方とは比べない ({reason}ため). "
                   f"{content_hint(problem, data['task'])}")
    else:
        compare = f"今のやり方とは比べない ({reason}ため)"
    lines += [
        "2. **モデルの作成・選定**: "
        + ("入力データごとの入力と出力 1 つの" if added_materials(problem)
           else "入力 1 つと出力 1 つの")
        + "モデルを組み, `models/model.yaml` に置く. "
        + content_text(CONTENT_INPUTS, BASED_CONTENT_INPUTS, kind, problem)
        + f". 出力の大きさは {outputs}. 回帰の目的の値は train.py が標準化する",
        *input_lines(problem),
        *based_lines(problem),
        "3. **学習・評価** (ML-Found): `python train.py` "
        "(`python train.py trainer.epochs=10` のように「項目=値」で上書き"
        "できる). 結果は `outputs/<実験の名前>/<日付>/<時刻>/` に残る. "
        f"検証用の `{stages['training']['monitor']}` が最も良いモデルを選ぶ. "
        + TRIVIAL_SENTENCE + compare + MISSING_SENTENCE,
        *score_lines(problem),
        "4. **推論**: 実験の中の `inference/` を登録する. "
        + default_decision_text(problem, dropped)
        + (f". 予測するのは決める時点の行から {horizon} 期先の値"
           if horizon else ""),
        *action_lines(problem),
        "", "`train.py` は出発点なので, 問題に合わせて書き足す. 問題を変えた"
        "ら, 書き出し直すか手で直す.", "",
    ]
    text = "\n".join(lines)

    return text


def base_lines(problem: dict) -> list[str]:
    """
    README のモデルの作成・選定の, 元にする公開のモデルと層の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: list[str]
        行 (元にする公開のモデルを選んでいないか, 使わなければ空)
    """
    kind = content_kind_of(problem)
    base = used_base(problem, kind)
    if base is None:
        return []

    # 例の部品に入れる値と, 部品が受け取る形
    values = ", ".join(
        f"`{key}: {value}`"
        for key, value in example_params(problem, kind)[LAYER_NODE].items()
    )
    given = {
        "audio": ("周波数を `sampling_rate` に, チャンネルを 1 つに, 長さを同じ"
                  "にそろえた波形を渡す. 特徴を取り出す前処理は部品の中で行う"
                  "ので, 学習済みのモデルの特徴の抽出 "
                  "`pretrained_feature_extractor` はかけない"),
        "image": ("大きさをそろえた 3 チャンネルの, 0 から 1 の画像を渡す. "
                  "平均と標準偏差は部品の中で合わせるので, 画素の正規化と"
                  "学習済みのモデルの画像の前処理 `pretrained_image_processor` は"
                  "かけない"),
        "text": ("同じモデルの tokenizer (`pretrained_tokenizer`) で番号にした"
                 "文を渡す"),
    }[base["kind"]]
    lines = [
        f"    - 元にする公開のモデルと層を選んである: `{base['name']}` "
        f"{layer_text(base)}. 同梱の例 "
        f"`{column_model_example(problem, kind)}` を開き, `{LAYER_NODE}` に "
        f"{values} を入れる (`norm` と頭の入力の大きさは, その層の特徴の数). "
        f"{given}"
    ]

    return lines


def based_lines(problem: dict) -> list[str]:
    """
    README のモデルの作成・選定の, 学習済みの重みを元に学ぶ作り方の行を作る関数

    Parameters
    ----------
    problem: dict
        問題の設定

    Returns
    ----------
    lines: list[str]
        行 (学習済みの重みを元に学ばないなら空)
    """
    # 作り方ごとの学習する範囲
    method = active_value(problem, f"{PART}.method")
    if method not in BASED_METHODS:
        return []
    scope = {
        "head": "学習済みの重みを読むノードを全て止め, 後ろの頭だけを学習する",
        "partial": "学習済みの重みを読むノードのうち, config の "
                   "`model.trainable` の名前の接頭辞に当たるパラメータと頭を学習"
                   "する (空なら, ノードごとに出力に近い 1 段. 層の並び "
                   "`nn.ModuleList` があれば, パラメータが最も多い並びの最後の"
                   "層とその後ろの子で, Whisper "
                   "のエンコーダーなら `layers.3` と `layer_norm`. 途中の層 "
                   "(`layer`) を選んだノードでは, 選んだ層. 無ければ"
                   "パラメータを持つ子のうち最後の 2 つで, `resnet18` なら "
                   "`layer4` と `fc`. モデルによっては出力に近い所に当たらない"
                   "ので, 学習する所は `train.log` で確かめ, 違えば "
                   "`model.trainable` に名前を書いて替える)",
        "finetune": "全てのパラメータを学習する (定義の凍結 `train: false` "
                    "も外す)",
    }[method]
    lines = [
        f"    - 作り方は「{method_label(method)}」. 学習済みの重みを読むノード "
        "(部品の引数で学習済みの重みを読む `tv.Model` の `weights`, "
        "`timm.Model` の `pretrained`, `hf.AutoModel`, "
        "`hf.AutoVisionModel`, `hf.AutoAudioModel` か, 外部の重み "
        "`weights`) を置く. 画像の分類の例: `tv.Model` (`name: resnet18`, "
        "`weights: IMAGENET1K_V1`, `num_classes` は空) の後ろに "
        "`nn.Linear` (`in_features: 1000`, `out_features` はクラスの数). "
        "モデルの作成・選定の段階で, 同梱の例 "
        "`pretrained_image_classifier` として開ける. 画像の回帰は "
        "`out_features` を正解の列の数にした同梱の例 "
        "`pretrained_image_regressor`. データの分析の段階で, 画像に学習済みの"
        "モデルの前処理器 (`pretrained_image_processor`) をかけたときは, "
        "前処理器と同じモデルの本体 (`hf.AutoVisionModel`) を読む同梱の例 "
        "`hf_image_classifier` (分類) か `hf_image_regressor` (回帰) を使う "
        "(入力は `pixel_values`. 前処理の大きさと正規化は別のモデルの重みと"
        "は合わない). 文の分類は `hf.AutoModel` (BERT) "
        "の文全体の表現 (`pooler_output`) の後ろに `nn.Linear` を置いた"
        "同梱の例 `bert_classifier` (入力は `input_ids` と "
        "`attention_mask`. 文はデータの分析の段階で, 学習済みの重みと同じ"
        "モデルの tokenizer で番号にする `pretrained_tokenizer` の手順を"
        "通す). 音声の分類は `hf.AutoAudioModel` (Whisper の tiny) の"
        "エンコーダーが出す隠れ状態をフレームで平均し, `nn.BatchNorm1d` で"
        "そろえてから `nn.Linear` を置いた同梱の例 "
        "`pretrained_audio_classifier` (入力は `input_features`. "
        "音声はデータの分析の段階で, 学習済みの重みと同じモデルの特徴の抽出 "
        "`pretrained_feature_extractor` を通す)",
        "    - train.py は出力先を作る前に, データセットのレシピの "
        "`pretrained_tokenizer`, `pretrained_feature_extractor`, "
        "`pretrained_image_processor` のモデルの"
        "名前とバージョンを, 入力につながる学習済みの重みを読むノードの "
        "`model_name` と `revision` と比べる. 名前が違えば止まる. バージョン"
        "はどちらもコミットのハッシュなら違えば止まる. どちらか一方でも"
        "ハッシュでなければ比べられないので, 止めずに train.log に書く",
        f"    - train.py は{scope}. 学習済みの重みを読むノードが無ければ止まる. "
        "止めたノードの BatchNorm の統計も止めるなら, 定義のそのノードに "
        "`eval_mode: true` を書く",
    ]
    lines = base_lines(problem) + lines
    if method != "head":
        lines.append(
            "    - 分類では, train.py は微調整を始める前に, 同じ定義で学習済みの"
            "重みを読むノードを全て止めて頭だけを学習したモデルも作り, 結果の"
            "良し悪しの判定の比べる相手にする (学習済みのモデルの力だけでどこまで"
            "出るかと比べるため). 学習率は 0.001 で, 回す回数と打ち切りは "
            "config のまま. 本体の出力は 1 度だけ求めて使い回すので, 増える"
            "時間は本体に 1 度通す時間ほど"
        )

    return lines


def default_decision_text(problem: dict, dropped: bool) -> str:
    """
    README の推論の手順に書く, 推論パッケージの意思決定の既定値の文を作る
    関数

    Parameters
    ----------
    problem: dict
        問題の設定
    dropped: bool
        損得と制約に直すところが残り, 既定値を付けないか

    Returns
    ----------
    text: str
        既定値が何かか, 付けないことと理由
    """
    if dropped:
        text = f"意思決定の既定値は付けない {DROPPED_FIX}"
    elif skips_payoff(problem):
        text = ("意思決定の既定値は付けない (この種類の課題では損得を聞か"
                "ないため)")
    else:
        text = "意思決定の既定値は問題の損得と制約"

    return text


def content_text(
    texts: dict, based: dict, kind: Optional[str], problem: dict
) -> str:
    """
    README のデータの種類ごとの案内に, 学習済みの重みを元に学ぶときだけの文を
    足して返す関数

    Parameters
    ----------
    texts: dict
        データの種類ごとの案内 (CONTENT_DATA か CONTENT_INPUTS. キーは
        content_kind の値と, 複素数の配列の complex)
    based: dict
        学習済みの重みを元に学ぶときに足す文 (BASED_CONTENT_DATA か
        BASED_CONTENT_INPUTS)
    kind: Optional[str]
        データの種類
    problem: dict
        問題の設定 (作り方)

    Returns
    ----------
    text: str
        案内の文
    """
    text = texts[kind]
    method = active_value(problem, f"{PART}.method")
    if method in BASED_METHODS and kind in based and not used_base(
        problem, kind
    ):
        text = f"{text}. {based[kind]}"

    return text


def project_error(
    problem: dict, part: Optional[Union[str, int]] = None
) -> Optional[str]:
    """
    骨組みを書き出せない理由を, make_project が出すエラーメッセージで返す関数

    project_check の文だけ

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 も)
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須. 省くと段を選ぶよう
        求める文)

    Returns
    ----------
    message: Optional[str]
        エラーメッセージ (書き出せるなら None. 書き出し先のファイルと, 入れた
        データの読み直しが要るか (stale_message) は見ない)
    """
    # 段に分けた問題は選んだ段. 骨組みを組めない理由の文だけ
    try:
        problem = select_part(problem, part)[0]
    except ValueError as error:
        return str(error)
    message = project_check(problem)[0]

    return message


def select_part(
    problem: dict, part: Optional[Union[str, int]]
) -> tuple[dict, Optional[str]]:
    """
    段に分けた問題から, 書き出す段だけの問題の設定を取り出す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    part: Optional[Union[str, int]]
        段の名前か番号

    Returns
    ----------
    chosen: dict
        段が 1 つの問題の設定 (段が 1 つの問題は受け取ったもの)
    name: Optional[str]
        段の名前 (段に分けた問題でなければ None)

    Raises
    ----------
    ValueError
        段に分けた問題で段を選ばない場合と, その段が無い場合
    """
    # 読めないバージョンは後の確認に任せる. 段が 1 つなら段を選ばない
    try:
        upgraded = upgrade_problem(problem)
    except ValueError:
        return problem, None
    if not is_chained(upgraded):
        if part is not None:
            part_index(upgraded, part)
        return problem, None
    if part is None:
        require_single(upgraded, "学習のプロジェクトの書き出し")
    index = part_index(upgraded, part)
    chosen = part_problem(upgraded, index)
    name = part_name(upgraded, index)

    return chosen, name


def project_check(problem: dict) -> tuple[Optional[str], list[dict]]:
    """
    骨組みを書き出せない理由と, 残っている組める確認の error を返す関数

    答えの組で書き出せない理由 (pair_reason) を先に見て, 次に受け渡しの値を作れる
    かを確かめる. 答えていない問いの催促より前に出すため, 答えた問いだけで理由が
    決まるなら返す. 「それでも書き出す」と指定すれば書き出せる error は含めない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 も)

    Returns
    ----------
    message: Optional[str]
        エラーメッセージ (書き出せるなら None. 書き出し先のファイルは見ない)
    exportable: list[dict]
        骨組みを組める確認の error (check は 1 回だけ求める)
    """
    # 受け渡しの値を作れるか (機械学習を使い, 骨組みを組めない確認の
    # error が無い. 組める error は「それでも書き出す」と指定すれば書き出
    # せる). 渡せない理由は ValueError の文のまま
    exportable: list[dict] = []
    blocked: Optional[str] = None
    try:
        upgraded = upgrade_problem(problem)
    except ValueError as error:
        return str(error), exportable
    found = check(upgraded)
    try:
        exportable = export_stages(upgraded, found)[1]
    except ValueError as error:
        blocked = str(error)

    # 答えの組の理由 (渡せないうちは, 答えた問いだけで決まる理由)
    reason = pair_reason(upgraded, blocked is None, found)
    message = blocked if reason is None else reason[1]

    return message, exportable


def project_finding(
    problem: dict, found: Optional[list[dict]] = None,
    part: Optional[Union[str, int]] = None
) -> Optional[dict]:
    """
    答えの組で骨組みを書き出せない理由を, 確認の 1 件の形で返す関数

    check を使う export_stages をこの関数が呼ぶので, check には入れない. 場所は
    理由を直すために変える問いの識別子で, 文は project_error と同じ理由. 答えて
    いない問いの催促と, 確認の error で渡せない理由は, check の項目に既に出ている
    ので返さない

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 も)
    found: Optional[list[dict]] = None
        同じ問題の設定の check の結果 (省くと求める)
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 1 つの問題では省いてよい)

    Returns
    ----------
    item: Optional[dict]
        check と同じ形の error. 段に分けた問題では, 場所を段の問いの場所にし,
        文の頭に段の名前を付ける. 答えの組で書き出せるか, 段を選ばないか, 合う
        テンプレートが無ければ None
    """
    # 段に分けた問題は選んだ段を取り出して見る (段を選ばなければ見ない)
    whole = upgrade_problem(problem)
    upgraded = whole
    index: Optional[int] = None
    if is_chained(whole):
        if part is None:
            return None
        index = part_index(whole, part)
        upgraded = part_problem(whole, index)
    elif part is not None:
        part_index(whole, part)
    if found is None:
        found = check(upgraded)
    try:
        export_stages(upgraded, found)
        settled = True
    except ValueError:
        settled = False
    reason = pair_reason(upgraded, settled, found)
    if reason is None or is_own(upgraded):
        return None

    # 段の問いの場所へ. 文の頭に段の名前 (段に分けた問題の check と同じ形)
    key, message = reason
    if index is not None:
        key = chained_key(whole, index, key)
        message = f"「{part_name(whole, index)}」の段: {message}"
    item = finding("error", key, message)

    return item


# 合うテンプレートが無い問題を書き出そうとしたときの文
OWN_MESSAGE = (
    "合うテンプレートが無いので、学習のコードは書き出しません。書いた課題の形は要約"
    "の文で確認できます。学習のコードが要るなら、「学習のコードはどのテンプレートか"
    "ら始めますか」で「式で組み立てる」を選ぶと、使うものと式を書いて書き出せ"
    "ます。近いテンプレートが出ていれば、それを選んでも書き出せます。"
)

# 予測のテンプレートが使えない, 正解の出どころ (正解と比べずに学ぶもの)
UNMATCHED_SOURCES = ("objective", "instruction")

# 「自分自身」でも予測のテンプレートが使えない, 正解の種類. テンプレートは正解のファイルと
# 比べる. ほかの種類は記録の先の値や, 雑音を足す前の音が正解になる.
# 数値の配列は入力とは別に用意した正解の配列とだけ比べる
UNMATCHED_SELF = ("mask", "point_cloud", "array")

# 書き出す骨組みの型を決める問い (答えていないうちは, 答えの組で書き出せない
# とは決めない. 後の答えで書き出せる型になることがあるため)
TYPE_KEYS = tuple(f"{PART}.{name}"
                  for name in ("role", "target.kind", "method", "collect",
                               "autonomous", "varied"))


def pair_reason(
    problem: dict, settled: bool, found: list[dict]
) -> Optional[tuple[str, str]]:
    """
    答えの組で骨組みを書き出せない理由を, 直すために変える問いと共に返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)
    settled: bool
        受け渡しの値を作れる (答えていない必須の問いも確認の error も無い)
        場合は True. False なら, 変える問いと型を決める問いに答えていて,
        それらの問いに確認の error が無い理由だけを返す (選択肢に無い値
        などは check の error が先に伝えるため)
    found: list[dict]
        同じ問題の設定の check の結果

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ (書き出せるか,
        まだ決まらなければ None)
    """
    # 機械学習を使う問題だけ
    if get_value(problem, "ml.use") is not True:
        return None
    if is_own(problem):
        reason = type_reason(problem) if settled else None
        return reason
    reason = type_reason(problem)
    if reason is None or settled:
        return reason
    items = [item for item in questions(problem) if item["applies"]]
    answered = {item["id"] for item in items if item["answered"]}
    waiting = {item["id"] for item in items if not item["answered"]}
    keys = {reason[0], *TYPE_KEYS}
    flagged = any(item["level"] == "error" and item["id"] in keys
                  for item in found)
    if reason[0] not in answered or waiting.intersection(TYPE_KEYS) or (
        flagged
    ):
        reason = None

    return reason


def type_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    書き出せる役割と正解の種類か, 入れたデータセットが役割に合うかを,
    この順に確かめる関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 機械学習を使う)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ (書き出せるなら
        None)
    """
    # 合うテンプレートが無いと答えた問題は, 近いテンプレートのコードも書き出さない
    if is_own(problem):
        reason = (f"{PART}.role", OWN_MESSAGE)
        return reason

    # 部品で組む問題は, つながらない理由を確認 (check) が先に伝える
    if uses_blocks(problem):
        return None

    # 式で組み立てる問題は書いた式と, グラフの枚数で決まる
    if is_composed(problem):
        reason = compose_reason(problem)
        return reason

    # 古い問題の設定に残った選べない作り方 (学習しない作り方) は, 選び
    # 直すまで書き出さない (別の作り方に読み替えない)
    method = active_value(problem, f"{PART}.method")
    message = retired_method_message(problem)
    if message is not None:
        reason = (f"{PART}.method", message)
        return reason

    # 予測するの役割は正解を見て学ぶので, 正解の出どころが無いと学習
    # できない (正解が無いか少しで学ぶ異常の検知は除く)
    reason = unlabeled_reason(problem)
    if reason is not None:
        return reason

    # 正解と比べずに学ぶ予測のテンプレートはまだ無い
    reason = unmatched_reason(problem)
    if reason is not None:
        return reason

    # テンプレートの無い正解の種類と出力の形 (選択肢には出すが, 書き出すときに
    # 理由と今できる回り道を返す)
    reason = unwritten_reason(problem)
    if reason is not None:
        return reason

    # 許容範囲に入った割合は成功とみなすずれの上限を数で学習の
    # スクリプトに書くので, 上限が正の数でないと組めない
    tolerance = tolerance_of(problem)
    if active_value(problem, f"{PART}.evaluation.metric") == (
        "within_tolerance"
    ) and not (is_finite_number(tolerance) and tolerance > 0):
        if applies(problem, BY_ID["action.decision"]):
            reason = ("action.decision",
                      "許容範囲に入った割合を学習で数えるには、成功とみなす"
                      "ずれの上限 (tolerance) を座標と同じ単位の正の数で"
                      "書いてください。")
        elif applies(problem, BY_ID[TOLERANCE]):
            reason = (TOLERANCE,
                      "許容範囲に入った割合を学習で数えるには、成功とみなす"
                      "ずれの上限を座標と同じ単位の正の数で書いてください。")
        else:
            reason = (f"{PART}.evaluation.metric",
                      "許容範囲に入った割合は出力の形が「座標」の回帰で"
                      "だけ選べます。最良を選ぶ指標か、出力の形を選び直して"
                      "ください。")
        return reason

    # 作り方の部品を差せる型だけ (学習済みの重みを元に学ぶ部品は列の予測
    # だけ. 他の型のテンプレートは学習済みの重みを読む形を持たないので, 黙って一から
    # 学習しないように. 差せる型は枠と部品の表から引く)
    if isinstance(method, str) and method_limited(method) and (
        not method_fits(method, skeleton_type(problem))
    ):
        reason = (f"{PART}.method",
                  f"作り方が「{method_label(method)}」のテンプレートを書き出せるのは、"
                  f"{method_places(method)}の場合だけです。この型のテンプレート"
                  "は学習済みのモデルの重みを読み、学習する範囲を決める形をまだ"
                  "持たないためです。作り方を「一から学習」に変えると書き出"
                  "せます。")
        return reason

    # 分布 (分位点) を学ぶテンプレートは正解の列が 1 つのときだけ (列ごとの水準の
    # 出力をまだ持たないので, 黙って点の予測にしないように)
    task = active_value(problem, f"{PART}.task")
    if is_column_part(problem) and task in ("regression", "forecasting") and (
        active_value(problem, f"{PART}.output") == "distribution"
        and target_count(problem, task) > 1
    ):
        reason = (f"{PART}.output",
                  "出力の形が分布のテンプレートを書き出せるのは、正解の列が 1 つの"
                  "場合だけです。まとめて予測する列か 1〜N 期先の全てを"
                  "選ぶなら、出力の形を「値」に変えると書き出せます。")
        return reason

    # 列の予測と, 予測の画像の領域と点群と異常と, 生成の画像と表と,
    # 並べると, まとめると, 効果の見積もりの方策と今ある記録からの効果の
    # 見積もりだけ. 型を変えるのは正解の種類を問うなら正解の種類, 効果
    # の見積もりなら集め方, どちらでもないなら役割
    generate = is_generate_part(problem)
    policy = is_policy_part(problem)
    rank = is_rank_part(problem)
    group = is_group_part(problem)
    anomaly = is_anomaly_part(problem)
    uplift = is_uplift_part(problem)
    price = is_price_part(problem)
    demand = is_demand_part(problem)
    reason = assembly_reason(problem)
    if reason is not None:
        return reason

    # 型 assembly の組は assembly_reason が先に伝えるので, 下の一般の止める
    # 文は今の型の言い回しのまま (組を足すと, 他の型の利用者が読む文が
    # 長くなるため)
    assembly = assembly_name(problem) is not None
    if not is_column_part(problem) and skeleton_kind(problem) is None and (
        not generate and not policy and not rank and not group
        and not anomaly and not uplift and not price and not demand
        and not assembly
    ):
        kind = active_value(problem, f"{PART}.target.kind")
        role = active_value(problem, f"{PART}.role")
        key = (f"{PART}.target.kind" if kind is not None
               else f"{PART}.collect" if role == "effect"
               else f"{PART}.role")
        reason = (key,
                  "テンプレートを書き出せるのは予測するで正解の種類が表の列, "
                  "画像の領域, 点群, 異常, 予測期間の需要の場合と, 作るで正解の種類が画像か表の場合"
                  "と, 並べるとクラスタリングの場合と, 効果を見積もるで強化学習"
                  "か今ある記録から効果を見積もるか値段を選ぶ場合だけです "
                  "(方策でなく試して集める効果の見積もりと, 他の正解の種類は"
                  "まだ扱えません)")
        return reason
    if generate or policy or rank or group or anomaly or uplift or price or (
        demand
    ):
        reason = (policy_reason(problem) if policy
                  else rank_reason(problem) if rank
                  else group_reason(problem) if group
                  else anomaly_reason(problem) if anomaly
                  else uplift_reason(problem) if uplift
                  else price_reason(problem) if price
                  else demand_reason(problem) if demand
                  else table_reason(problem)
                  if active_value(problem, f"{PART}.target.kind") == "table"
                  else generate_reason(problem))
        if reason is not None:
            return reason

    # 入力データを 2 つ以上使えるのは, 値かクラスを当てるテンプレートだけ
    if added_materials(problem) and skeleton_type(problem) != "column":
        reason = ("data.recipe", REFUSED)
        return reason

    # 入れたデータセットのバージョン, 役割, 正解の種類
    message = items_message(problem)
    reason = None if message is None else ("data.source", message)

    return reason


# 正解が数値の配列の課題で, 入れたデータを表として読んだときに足す文. 1 件が
# 1 次元の配列だと, 件を並べた配列は表と同じ 2 次元になり, 中身だけでは表と
# 見分けられない. 正解の種類を答えた後に入れれば attach_data が配列として読む
ARRAY_TABLE_NOTE = (
    "1 件が 1 次元の配列なら、入力と正解の 2 つの配列を 1 つの .npz にまとめ"
    "てください。正解の種類を「数値の配列」にしたままデータを入れ直すと、"
    "数値の配列として読みます。"
)


def assembly_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    出力の形と正解の種類は型 assembly の出力の部品に当たるが, 役割か入力の
    種類を部品が受けないときに, 受ける役割と入力の種類を添えた理由を返す
    関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ (部品が受けるか,
        出力の形と正解の種類が部品に当たらなければ None)
    """
    # 出力の形と正解の種類が当たる部品 (無ければ他の確認へ)
    output = active_value(problem, f"{PART}.output")
    kind = active_value(problem, f"{PART}.target.kind")
    name = next((name for name in ASSEMBLY_PAIRS
                 if OUTPUT_PARTS[name][1:3] == (output, kind)), None)
    if name is None or assembly_name(problem) is not None:
        return None

    # 表のデータで, 文として読む列に答えていないだけなら, その問い
    if applies(problem, BY_ID[TEXT_COLUMN]):
        reason = (TEXT_COLUMN,
                  f"表のデータから{OUTPUT_NAMES['text']}を出すには、モデルに"
                  "読ませる文の列を決めてください。表の 1 行を 1 件の文として"
                  "読みます。")
        return reason

    # 直す問いは役割が違えば役割, 入れたデータの種類が違えばデータ.
    # データを入れていなければ正解の種類 (答えていない問いより先に伝える
    # ため)
    pair = ASSEMBLY_PAIRS[name]
    role = active_value(problem, f"{PART}.role")
    attached = get_value(problem, "data.source") is not None
    content = content_kind_of(problem) or "table"
    accepted = "か".join(INPUT_NAMES[item] for item in pair["inputs"])
    key = (f"{PART}.role" if role != pair["role"]
           else "data.source" if attached else f"{PART}.target.kind")
    now = (f"入れたデータは{INPUT_NAMES.get(content, content)}" if attached
           else "データは入れていません")
    # 入力を選ぶ前の人が, 対訳の表を持ち込めないと読まないように添える
    table = ("表のファイルも、入れた後に文として読む列を選べば使えます。"
             if "text" in pair["inputs"] and not attached
             else ARRAY_TABLE_NOTE
             if kind == "array" and attached and content == "table" else "")
    reason = (key,
              f"出力の形が{OUTPUT_NAMES.get(str(output), output)}のテンプレートを"
              f"書き出せるのは役割が「{ROLE_NAMES[pair['role']]}」で入れた"
              f"データが{accepted}の場合だけです (今は役割が"
              f"「{ROLE_NAMES.get(str(role), role)}」、{now})。{table}")

    return reason


# 正解の出どころが無いときに, 学習に要る正解 (表でない正解の種類だけ.
# クラスタリングに進めないので, 用意する物を書く)
UNLABELED_PAIRS = {
    "point_cloud": "点群を予測するには、撮影ごとに正解の点群",
    "mask": "画像の領域を予測するには、画像ごとに正解の領域",
    "array": "数値の配列を予測するには、入力の配列ごとに正解の配列",
}


# テンプレートの無い役割, 正解の種類, 出力の形の, 書き出せない理由と今できる
# 回り道 (枠と部品の表の無い部品 MISSING_PARTS から引く)
UNWRITTEN = {value: (part["why"], part["detour"])
             for value, part in MISSING_PARTS.items()}


def unwritten_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    テンプレートの無い役割, 正解の種類, 出力の形のために, 書き出せない理由を
    返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 選べない作り方の答えは除いた後)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        問いの識別子と, 理由と回り道のエラーメッセージ (役割, 正解の種類,
        出力の形の順に見る. どれも UNWRITTEN に無ければ None)
    """
    # 正解の種類は予測と生成と動作を決める役割でだけ問う (要らない問いの
    # 古い答えは除外)
    reason = None
    for key, choices, title, value in (
        (f"{PART}.role", ROLES, "役割", active_value(problem, f"{PART}.role")),
        (f"{PART}.target.kind", TARGET_KINDS, "正解の種類",
         active_value(problem, f"{PART}.target.kind")),
        (f"{PART}.output", OUTPUTS, "出力の形",
         active_value(problem, f"{PART}.output")),
    ):
        part = missing_part(key.removeprefix(f"{PART}."), value)
        if part is None:
            continue
        why, detour = part["why"], part["detour"]
        label = choice_label(choices, value, short=True)
        reason = (key, f"{title}が{label}のテンプレートはまだありません。{why}"
                       f"ためです。{detour}。{COMPOSE_STEP}")
        break

    return reason


def unlabeled_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    予測するの役割で, 正解の出どころが無いために書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 選べない作り方の答えは除いた後)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        正解の出どころの問いの識別子と, エラーメッセージ (予測するで正解の
        種類が異常でなく, 正解の出どころが無い場合. 他は None)
    """
    # 答えていない問いは見ない
    key = f"{PART}.target.source"
    if active_value(problem, f"{PART}.role") != "predict" or (
        active_value(problem, f"{PART}.target.kind") == "anomaly"
        or active_value(problem, key) != "none"
    ):
        return None
    none = choice_label(TARGET_SOURCES, "none")
    message = f"正解の出どころが{none}なので、予測するモデルを学習できません。"
    kind = active_value(problem, f"{PART}.target.kind")
    if kind in UNLABELED_PAIRS:
        # 点群と画像の領域と数値の配列は表でないので, クラスタリングには進めない.
        # 入力ごとの正解のファイルを用意する道だけを書く
        files = choice_label(TARGET_SOURCES, "files", short=True)
        message += (f"{UNLABELED_PAIRS[kind]}が要ります。用意できるなら、"
                    f"正解の出どころを{files}にしてください。")
    elif kind in (None, "column"):
        group = choice_label(ROLES, "group", short=True)
        message += ("正解があるなら、正解の出どころを選び直してください。正解が"
                    f"無いなら、テンプレートを{group}にすると、正解の無い"
                    "データをグループに分けられます。")
    else:
        message += "正解があるなら、正解の出どころを選び直してください。"
    reason = (key, message)

    return reason


def unmatched_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    予測するの役割で, 正解と比べずに学ぶために書き出せない理由を返す関数

    予測のテンプレートは用意した正解と比べて学ぶ. 再描画の誤差などの目的の式で
    学ぶ課題に, 正解の点群と比べる学習のコードを書き出さないため

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 選べない作り方の答えは除いた後)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        正解の出どころの問いの識別子と, エラーメッセージ (正解と比べて学ぶ
        なら None)
    """
    # 異常の検知は正解と比べずに学ぶテンプレート
    key = f"{PART}.target.source"
    source = active_value(problem, key)
    kind = active_value(problem, f"{PART}.target.kind")
    if active_value(problem, f"{PART}.role") != "predict" or (
        kind == "anomaly" or source not in UNMATCHED_SOURCES
        and not (source == "self" and kind in UNMATCHED_SELF)
    ):
        return None
    label = choice_label(TARGET_SOURCES, source, short=True)
    reason = (key,
              f"正解の出どころが{label}の予測には、テンプレートがまだありません。予測"
              "のテンプレートは用意した正解と比べて学ぶためです。正解を用意できる"
              "なら、正解の出どころを選び直してください。用意しないなら、"
              f"正解の代わりに小さくする式を書けます。{COMPOSE_STEP}")

    return reason


def generate_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    画像の生成の骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 生成で正解の種類が画像)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が画像でない, 指標が loss か FID でない, 入れた
        データが画像のディレクトリでない. 書き出せるなら None)
    """
    # 条件の無い拡散のモデルで, 画像を作り, loss か FID で選び, 画像を読む
    output = active_value(problem, f"{PART}.output")
    metric = active_value(problem, f"{PART}.evaluation.metric")
    loader = active_value(problem, "data.loader")
    source = get_value(problem, "data.source")
    loss = choice_label(METRICS, "loss", problem)
    fid = choice_label(METRICS, "fid", problem)
    key = ""
    message = None
    if output != "image":
        key = f"{PART}.output"
        message = ("画像の生成のテンプレートは出力の形が「画像」の場合だけです (今"
                   f"は{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「画像」にしてください")
    elif metric not in ("loss", "fid", "other"):
        key = f"{PART}.evaluation.metric"
        message = (f"画像の生成のテンプレートは最良を選ぶ指標が{loss}か{fid}の"
                   "場合だけです (今は"
                   f"{choice_label(METRICS, metric, problem)})"
                   ". 最良を選ぶ指標を loss か FID にしてください")
    elif source and loader != "image_folder":
        key = "data.source"
        message = ("画像の生成のテンプレートは画像のフォルダのデータで学びます"
                   f" (入れたデータ {Path(str(source)).name} は画像のフォルダ"
                   "として読んでいません). 画像を並べたフォルダを入れて"
                   "ください")
    reason = None if message is None else (key, message)

    return reason


def table_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    表の生成の骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 生成で正解の種類が表)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が表でない, 指標が loss か列ごとの分布の近さで
        ない, 入れたデータが表でない. 書き出せるなら None)
    """
    # 条件の無い拡散のモデルで, 表を作り, loss か分布の近さで選び, 表を読む
    output = active_value(problem, f"{PART}.output")
    metric = active_value(problem, f"{PART}.evaluation.metric")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    loss = choice_label(METRICS, "loss", problem)
    distance = choice_label(METRICS, "column_distance", problem)
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "table":
        key = f"{PART}.output"
        message = ("表の生成のテンプレートは出力の形が「表 (合成のデータ)」の場合"
                   f"だけです (今は{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「表 (合成のデータ)」にしてください")
    elif metric not in ("loss", "column_distance", "other"):
        key = f"{PART}.evaluation.metric"
        message = (f"表の生成のテンプレートは最良を選ぶ指標が{loss}か{distance}の"
                   "場合だけです (今は"
                   f"{choice_label(METRICS, metric, problem)})"
                   ". 最良を選ぶ指標を loss か列ごとの分布の近さにしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("表の生成のテンプレートは表のデータで学びます (入れたデータ "
                   f"{Path(str(source)).name} は表として読んでいません). "
                   "表のファイル (CSV, Parquet, Excel など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def rank_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    ランキングの骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. ランキングで学習する)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が順位でない, 入れたデータが表でない. 書き出せる
        なら None)
    """
    # 2 塔のモデルで順位を出し, 反応の表を読む. 指標は役割の候補
    # (Recall@K, NDCG, loss) が全て書ける
    output = active_value(problem, f"{PART}.output")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "ranking":
        key = f"{PART}.output"
        message = ("ランキングのテンプレートは出力の形が「順位」の場合だけです (今"
                   f"は{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「順位」にしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("ランキングのテンプレートは反応の表で学びます (入れたデータ "
                   f"{Path(str(source)).name} は表として読んでいません). "
                   "ユーザー、アイテム、時刻の列がある表のファイル (CSV, Parquet "
                   "など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def group_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    クラスタリングの骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. クラスタリングで学習する)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が群でない, 入れたデータが表でない. 書き出せる
        なら None)
    """
    # 1 行が 1 つの対象の表を読む. 指標は役割の候補 (シルエット係数,
    # loss) が全て書ける
    output = active_value(problem, f"{PART}.output")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "cluster":
        key = f"{PART}.output"
        message = ("クラスタリングのテンプレートは出力の形が「グループ」の場合だけです (今"
                   f"は{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「グループ」にしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("クラスタリングのテンプレートは 1 行が 1 つの対象の表でグループを作ります "
                   f"(入れたデータ {Path(str(source)).name} は表として読んで"
                   "いません). グループを作る列がある表のファイル (CSV, Parquet "
                   "など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def anomaly_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    異常の検知の骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 異常の検知)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が値でない, 入れたデータが表でない. 書き出せる
        なら None)
    """
    # 異常の検知の表を読む. 指標は役割の候補が全て書ける
    output = active_value(problem, f"{PART}.output")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "value":
        key = f"{PART}.output"
        message = ("異常の検知のテンプレートは出力の形が「値」(行ごとの異常の"
                   "異常スコア) の場合だけです (今は"
                   f"{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「値」にしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("異常の検知のテンプレートは正常の行が多い表で異常スコアを作ります "
                   f"(入れたデータ {Path(str(source)).name} は表として読んで"
                   "いません). 異常スコアに使う列がある表のファイル (CSV, Parquet "
                   "など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def uplift_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    効果の見積もりの骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 効果の見積もり)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が行動ごとの差でない, 入れたデータが表でない.
        書き出せるなら None)
    """
    # 介入の記録の表 (指標は Qini 係数か loss. 方策の報酬は確認の
    # error)
    output = active_value(problem, f"{PART}.output")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "effect":
        key = f"{PART}.output"
        message = ("効果の見積もりのテンプレートは出力の形が「行動ごとの差」の"
                   "場合だけです (今は"
                   f"{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「行動ごとの差」にしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("効果の見積もりのテンプレートは過去に行動した記録の表で効果を"
                   f"見積もります (入れたデータ {Path(str(source)).name} は表"
                   "として読んでいません). 処置の列と結果の列がある表のファイル"
                   " (CSV, Parquet など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def price_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    価格の最適化の骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 価格の最適化)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が行動ごとの差でない, 入れたデータが表でない.
        書き出せるなら None)
    """
    # 値段を変えた記録の表 (指標は売れた数の誤差か loss. Qini と方策の報酬は
    # 確認の error)
    output = active_value(problem, f"{PART}.output")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "effect":
        key = f"{PART}.output"
        message = ("価格の最適化のテンプレートは出力の形が「行動ごとの差」の"
                   "場合だけです (今は"
                   f"{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「行動ごとの差」にしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("価格の最適化のテンプレートは試しに値段を変えた売れ行きの"
                   f"記録の表で学びます (入れたデータ {Path(str(source)).name}"
                   " は表として読んでいません). 値段の列と販売数の列がある表"
                   "のファイル (CSV, Parquet など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def demand_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    需要の予測と発注の骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 需要の予測と発注)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (出力の形が分布でない, 入れたデータが表でない. 書き出せる
        なら None)
    """
    # 需要の記録の表 (指標は 0.5 の分位点の誤差か loss)
    output = active_value(problem, f"{PART}.output")
    loader = active_value(problem, "data.loader")
    options = get_value(problem, "data.options")
    source = get_value(problem, "data.source")
    text = isinstance(options, dict) and options.get("text_column")
    key = ""
    message = None
    if output != "distribution":
        key = f"{PART}.output"
        message = ("需要の予測と発注のテンプレートは出力の形が「分布」の場合"
                   "だけです (今は"
                   f"{choice_label(OUTPUTS, output, problem)})"
                   ". 出力の形を「分布 (分位点, 区間)」にしてください")
    elif source and (loader not in TABLE_LOADERS or text):
        key = "data.source"
        message = ("需要の予測と発注のテンプレートは商品ごとの日ごとの販売数"
                   f"の記録の表で学びます (入れたデータ "
                   f"{Path(str(source)).name} は表として読んでいません). "
                   "商品の id, 日付, 販売数の列がある表のファイル (CSV, "
                   "Parquet など) を入れてください")
    reason = None if message is None else (key, message)

    return reason


def policy_reason(problem: dict) -> Optional[tuple[str, str]]:
    """
    方策の骨組みを書き出せない理由を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. 効果の見積もりで方策)

    Returns
    ----------
    reason: Optional[tuple[str, str]]
        直すために変える問いの識別子と, エラーメッセージ
        (今ある記録から学ぶ, 指標が報酬でも loss でもない. 書き出せる
        なら None)
    """
    # 環境とやり取りして学び, 評価の報酬 (valid/reward. valid/loss はその
    # 符号の反転) で選ぶ
    collect = active_value(problem, f"{PART}.collect")
    metric = active_value(problem, f"{PART}.evaluation.metric")
    key = ""
    message = None
    if collect == "log":
        key = f"{PART}.collect"
        message = ("方策のテンプレートは環境で行動を試して学びます。今ある記録だけか"
                   f"ら学ぶなら、役割を「{ROLE_NAMES['compose']}」にすると、式"
                   "の例から始められます。試せる環境があるなら、行動の結果の集"
                   "め方を、実際に試すかシミュレータにしてください。")
    elif metric not in ("reward", "loss", "other"):
        key = f"{PART}.evaluation.metric"
        message = (
            "方策のテンプレートは最良を選ぶ指標が"
            f"{choice_label(METRICS, 'reward', problem)}か"
            f"{choice_label(METRICS, 'loss', problem)}の場合だけです (今は"
            f"{choice_label(METRICS, metric, problem)}. 方策の報酬は評価の"
            "エピソードの報酬の和の平均, loss はその符号を反転した値です). "
            "最良を選ぶ指標を報酬か loss にしてください"
        )
    reason = None if message is None else (key, message)

    return reason


def open_errors(
    problem: dict, inspected: Optional[dict] = None
) -> list[dict]:
    """
    「それでも書き出す」と指定すれば書き出せる確認の error を返す関数

    問題の設定の確認 (check) の, 骨組みを組める error と, 入れたデータの
    確認 (inspect_data の findings) の error

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 も)
    inspected: Optional[dict] = None
        画面がキャッシュした inspect_data の結果 (省くか, 今の問題の設定と
        データから求めたものでなければ求め直す)

    Returns
    ----------
    errors: list[dict]
        check と同じ形の確認の並び (問題の設定の確認の後に, 入れた
        データの確認)
    """
    # 段に分けた問題は段を選んでから
    require_single(problem, "残っている直すところの確認")

    # 問題の設定の確認の組める error と, 入れたデータの確認の error
    errors = split_errors(problem)[1] + data_errors(problem, inspected)

    return errors


def data_errors(problem: dict, inspected: Optional[dict]) -> list[dict]:
    """
    入れたデータの確認 (inspect_data の findings) の error を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    inspected: Optional[dict]
        キャッシュした inspect_data の結果 (ハッシュ値 key が今のものと同じで,
        findings が辞書の並びのときだけ使う)

    Returns
    ----------
    errors: list[dict]
        確認の並び (データを入れていなければ空)
    """
    found = fresh_data(problem, inspected)
    errors = [item for item in (found or {}).get("findings", [])
              if item.get("level") == "error"]

    return errors


def fresh_data(problem: dict, inspected: Optional[dict]) -> Optional[dict]:
    """
    今の問題の設定とデータから求めた, inspect_data の結果を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    inspected: Optional[dict]
        キャッシュした inspect_data の結果

    Returns
    ----------
    found: Optional[dict]
        キャッシュが今のものならそれ, 違えば求め直した結果 (データを入れて
        いなければ None)
    """
    # 古いか別の問題の設定の結果と, 形の崩れた結果の求め直し
    fresh = (
        isinstance(inspected, dict)
        and inspected.get("key") == inspect_key(problem)
        and isinstance(inspected.get("findings"), list)
        and all(isinstance(item, dict) for item in inspected["findings"])
    )
    found = inspected if fresh else inspect_data(problem)

    return found


def errors_message(errors: list[dict]) -> str:
    """
    残っている確認の error で書き出さない理由の文を作る関数

    Parameters
    ----------
    errors: list[dict]
        確認の error の並び (空でない)

    Returns
    ----------
    message: str
        エラーメッセージ (初めの 3 つと, 書き出すための手)
    """
    # 初めの 3 つと残りの数 (確認の文は「。」で閉じているので, そのまま続ける)
    shown = "".join(item["message"] for item in errors[:3])
    rest = f"ほかに {len(errors) - 3} 件あります。" if len(errors) > 3 else ""
    message = (f"確認に直すところが残っています: {shown}{rest}直して"
               "から書き出すか、残ったまま書き出すなら accept_errors=True "
               "を渡してください (README に一覧を残す)")

    return message


def is_decision_id(key: Any) -> bool:
    """
    確認の項目の場所が, 損得と制約 (action.decision) の中かを返す関数

    Parameters
    ----------
    key: Any
        確認の項目の場所

    Returns
    ----------
    inside: bool
        action.decision か, その下の場所なら真
    """
    # action.decision とその下
    text = str(key)
    inside = text == "action.decision" or text.startswith("action.decision.")

    return inside


def errors_section(
    errors: list[dict], dropped: bool = False, checked: bool = True,
    todo: Optional[dict[str, str]] = None
) -> str:
    """
    README の, まだ答えていない問いの節と, 残っていた直すところの節を作る
    関数

    Parameters
    ----------
    errors: list[dict]
        確認の error の並び
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けなかったか
    checked: bool = True
        問題の設定の確認 (check) の直すところが残るか (残れば推論の段階
        に渡す値を作れない. 入れたデータの確認だけなら作れる)
    todo: Optional[dict[str, str]] = None
        まだ答えていない問いの ID から題への辞書 (これに付いた error
        は直すところと呼ばずに別の節に書く)

    Returns
    ----------
    text: str
        Markdown の節 (どちらも残っていなければ空. 無い方の節は書かない)
    """
    # まだ答えていない問いは問いごとに 1 行, 残りは直すところ
    todo = todo or {}
    unanswered = list(dict.fromkeys(
        item["id"] for item in errors if item["id"] in todo
    ))
    rest = [item for item in errors if item["id"] not in todo]
    decision_rest = dropped and any(
        is_decision_id(item["id"]) for item in rest
    )
    lines = []
    if unanswered:
        lines += ["", "## 書き出した時点でまだ答えていない問い", "",
                  "まだ答えていない問いが残ったまま, 「それでも書き出す」と"
                  "指定して書き出した. 答えたら書き出し直す. 答えるまで, "
                  "推論の段階で問題につなげない (推論の段階に渡す値は, 答えて"
                  "いない問いが残ると作れないため).", ""]
        lines += [f"- 「{todo[key]}」(`{key}`)" for key in unanswered]
    if dropped and not decision_rest:
        lines += ["", "損得と制約 (`action.decision`) に答えていないので, "
                  "`train.py` は意思決定の既定値を付けずに推論パッケージを"
                  "作る (`train.log` にもそう書く)."]
    if rest:
        lines += ["", "## 書き出した時点で残っていた直すところ", "",
                  "問題と入れたデータの確認で直すところ (error) が残った"
                  "まま, 「それでも書き出す」と指定して書き出した. 学習が失敗"
                  "したり結果がおかしかったりしたときは, まずこれを見る. 直し"
                  "たら書き出し直す. 直すまで, 推論の段階で問題につなげない"
                  + (" (推論の段階に渡す値は問題の確認の直すところが残る"
                     "と作れないため)." if checked else
                     " (入れたデータの確認の直すところは推論の段階に渡す値を"
                     "作るときには確かめないので, つなぐと同じエラーのまま"
                     "使われるため).")]
    if decision_rest:
        lines += ["", "損得と制約 (`action.decision`) に直すところが残るので, "
                  "`train.py` は意思決定の既定値を付けずに推論パッケージを作る"
                  " (`train.log` にもそう書く)."]
    if rest:
        lines.append("")
        lines += [
            f"- `{item['id']}`: {' '.join(str(item['message']).split())}"
            for item in rest
        ]
    text = "\n".join(lines) + "\n" if lines else ""

    return text


# 指標の向きの言葉 (README と config のコメント)
BETTER_WORDS = {"lower": "小さいほど良い", "higher": "大きいほど良い"}


def with_other_metric(files: dict, training: dict) -> dict:
    """
    最良を選ぶ指標がその他のときに, その指標の名前と向きを README と
    config に残す関数

    Parameters
    ----------
    files: dict
        書き出すファイルの相対パスから中身への辞書
    training: dict
        受け渡しの学習・評価の値 (metric は代わりの指標, other はその他
        の指標の名前と向き)

    Returns
    ----------
    files: dict
        README の最後に節を足し, config の監視の行の前にコメントを足した
        辞書 (その他でなければ渡した辞書のまま)
    """
    # テンプレートはその他の指標を記録しないので, 代わりの指標で選ぶことと,
    # 表に指標を足す入力データとして名前を残す
    other = training.get("other")
    if not other:
        return files
    files = dict(files)
    name, metric, monitor = other["name"], training["metric"], (
        training["monitor"]
    )
    better = BETTER_WORDS.get(other["better"], other["better"])
    mode = BETTER_WORDS["higher" if training["mode"] == "max" else "lower"]
    # 指標の表の指標でテンプレートが記録しないものは, その他と呼ばない
    listed = name in {item["value"] for item in METRICS}
    kind = "テンプレートが記録しない指標" if listed else "その他の指標"
    files["README.md"] += "\n".join([
        "", f"## {kind}", "",
        f"問題の設定では, 最良のモデルを選ぶ指標に{kind} `{name}` "
        f"({better}) を選んだ. 書き出した学習のスクリプトはこの指標を記録"
        "しないので, 代わりに候補の指標 "
        f"`{metric}` (`{monitor}`. {mode}) で選ぶ. 成功の基準を `{name}` "
        "で書いていると, 学習・評価と推論の段階ではその基準を満たしたか"
        "を判定できない.", "",
        f"`{name}` で選ぶには, 学習のスクリプトで検証のたびに "
        f"`valid/{name}` を記録し, config の `trainer.monitor` と "
        "`trainer.mode` を書き換える.", ""
    ])
    config = "configs/default/train.yaml"
    if config in files:
        lines = files[config].split("\n")
        place = next((index for index, line in enumerate(lines)
                      if line.startswith("  monitor: ")), None)
        if place is not None:
            lines.insert(place, f"  # 問題で選んだ{kind} {name} "
                         f"({better}) は記録しないので, 候補の {metric} "
                         "で選ぶ")
            files[config] = "\n".join(lines)

    return files


def skeleton_kind(problem: dict) -> Optional[str]:
    """
    ファイルの組の骨組みを書き出す正解の種類を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2)

    Returns
    ----------
    kind: Optional[str]
        予測で正解の種類が mask か point_cloud ならその種類, 他は None
    """
    # 予測の役割だけ
    kind = active_value(problem, f"{PART}.target.kind")
    if active_value(problem, f"{PART}.role") != "predict" or (
        kind not in ITEMS_KINDS
    ):
        kind = None

    return kind


# 書き出す骨組みの型 (画面が書き出す対話の説明を出し分ける名前. 判定の順).
# assembly は部品の組で組み立てる型で, 組の中身は受け渡しの assembly で読む
SKELETON_TYPES = (
    "blocks", "compose", "policy", "rank", "group", "anomaly", "uplift",
    "price", "demand", "table", "generate", "items", "assembly", "column",
)


def assembly_name(problem: dict) -> Optional[str]:
    """
    問題の設定の組を受ける, 型 assembly の出力の部品の呼び方を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    name: Optional[str]
        出力の部品の呼び方 (frames.py の OUTPUT_PARTS のキー. 型 assembly
        の組でなければ None)
    """
    # 役割, 出力の形, 正解の種類, 入力の種類の組
    name = assembly_output(
        active_value(problem, f"{PART}.role"),
        active_value(problem, f"{PART}.output"),
        active_value(problem, f"{PART}.target.kind"),
        content_kind_of(problem)
    )

    return name


def skeleton_type(
    problem: dict, part: Optional[Union[str, int]] = None
) -> Optional[str]:
    """
    問題の設定から書き出す骨組みの型を返す関数

    書き出しの組み立て (project_files) と同じ順で役割を見分けるので,
    画面はこの名前だけで書き出す対話の説明を出し分けられる (決まりを写して
    持たずに済む)

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 1 とバージョン 2 はバージョン 3 に移して見る)
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須)

    Returns
    ----------
    kind: Optional[str]
        SKELETON_TYPES のどれか (機械学習を使わないか, 合うテンプレートが無ければ
        None)
    """
    # 段に分けた問題は選んだ段. 機械学習を使う役割だけ (要らない問いの
    # 古い答えは除外)
    upgraded = upgrade_problem(problem)
    if part is not None:
        upgraded = part_problem(upgraded, part)
    require_single(upgraded, "テンプレートの型の判定")
    if get_value(upgraded, "ml.use") is not True or is_own(upgraded):
        return None
    kind = active_value(upgraded, f"{PART}.target.kind")
    checks = (
        ("blocks", uses_blocks(upgraded)),
        ("compose", is_composed(upgraded)),
        ("policy", is_policy_part(upgraded)),
        ("rank", is_rank_part(upgraded)),
        ("group", is_group_part(upgraded)),
        ("anomaly", is_anomaly_part(upgraded)),
        ("uplift", is_uplift_part(upgraded)),
        ("price", is_price_part(upgraded)),
        ("demand", is_demand_part(upgraded)),
        ("table", is_generate_part(upgraded) and kind == "table"),
        ("generate", is_generate_part(upgraded)),
        ("items", is_items_part(upgraded)),
        ("assembly", assembly_name(upgraded) is not None),
    )
    found = next((name for name, matched in checks if matched), "column")

    return found


def next_steps(
    problem: dict, part: Optional[Union[str, int]] = None
) -> Optional[list[dict]]:
    """
    書き出した後にすることを, 順に返す関数

    書き出す README の「次にすること」と同じ手順. 画面はこの並びをそのまま
    出せば README と食い違わない

    Parameters
    ----------
    problem: dict
        問題の設定
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須)

    Returns
    ----------
    steps: Optional[list[dict]]
        手順ごとの stage (後ろの段階. stage_needs のキー), text (画面の文),
        optional (しなくても次に進めるか). 今は部品で組む問題と, 書いた式から
        組み立てる問題だけで, ほかの問題と, 直す所が残る式では None (手順が無い
        のでなく, まだ返せない)
    """
    kind = skeleton_type(problem, part)
    upgraded = upgrade_problem(problem)
    if part is not None:
        upgraded = part_problem(upgraded, part)
    if kind != "blocks" and (
        kind != "compose" or read_composed(upgraded).faults
        or compose_reason(upgraded) is not None
    ):
        return None
    steps = [{**step, "text": step["text"].replace("`", "")}
             for step in (BLOCK_STEPS if kind == "blocks"
                          else compose_steps(upgraded))]

    return steps


def default_name(
    problem: dict, part: Optional[Union[str, int]] = None
) -> Optional[str]:
    """
    書き出すときに実験の名前を省略した場合に, 実際に使う名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須)

    Returns
    ----------
    name: Optional[str]
        make_project が name の無いときに config と出力先に使う名前 (書き出す
        骨組みが無ければ None)
    """
    if skeleton_type(problem, part) is None:
        return None
    upgraded = upgrade_problem(problem)
    if part is not None:
        upgraded = part_problem(upgraded, part)
    name = experiment_name(upgraded, None)

    return name


def project_files(
    problem: dict, stages: dict, name: Optional[str],
    data_file: Optional[Path], info: Optional[dict], dropped: bool = False,
    spec_exists: bool = False, current_key: str = "action.current",
    images: Optional[dict] = None, rows: Optional[int] = None
) -> dict:
    """
    役割に合う README, config の基準, 学習のスクリプトを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 2. データの場所はプロジェクトのコピー)
    stages: dict
        受け渡し
    name: Optional[str]
        実験の名前
    data_file: Optional[Path]
        プロジェクトに写すデータ (プロジェクトからの相対)
    info: Optional[dict]
        入れたデータセットの説明
    dropped: bool = False
        損得と制約に直すところが残り, 意思決定の既定値を付けないか
    spec_exists: bool = False
        書き出し先に定義 (models/model.yaml) が既にあるか
    current_key: str = "action.current"
        比べる相手を答える場所 (比べない理由の文に書く)
    images: Optional[dict] = None
        プロジェクトにコピーする画像 (data.image_files の結果)
    rows: Optional[int] = None
        入れたデータの件数 (式で組み立てる問題の, 学習の長さを決める)

    Returns
    ----------
    files: dict
        README.md, configs/default/train.yaml, train.py の中身 (方策は
        model.py と env.py も)
    """
    # 部品をつないで組む問題
    if uses_blocks(problem):
        files = {
            "README.md": block_readme(problem, stages),
            "configs/default/train.yaml": block_config(
                problem, stages, experiment_name(problem, name),
                requires_text(BLOCK_LIBRARIES, stages)
            ),
            "train.py": block_script(problem, stages, literal),
        }
        return files

    # 書いた式から組み立てる問題
    if is_composed(problem):
        files = compose_files(
            problem, experiment_name(problem, name),
            requires_text(compose_libraries(problem), stages), literal, rows
        )
        return files

    # 部品の組 (骨と部品がテンプレートの決まりを読むので, 読み込みは使うときに)
    if skeleton_type(problem) == "assembly":
        from ml_quest.assembly import assembly_files
        files = assembly_files(problem, stages, name, dropped)
        return files

    # 方策 (環境の登録名が無ければ自作の環境のテンプレートも)
    if is_policy_part(problem):
        files = {
            "README.md": policy_readme(problem, stages),
            "configs/default/train.yaml": policy_config(
                problem, experiment_name(problem, name), stages,
                requires_text(POLICY_LIBRARIES, stages)
            ),
            "train.py": policy_script(problem, literal),
            "model.py": POLICY_MODEL,
            "environment_copy.py": policy_copy_script(),
        }
        env = policy_env(stages)
        if env is not None:
            files["env.py"] = env
        return files

    # 並べる (入れた反応の表は data に写してそのまま読む. 入れていなければ
    # 保存場所の outputs/interactions.csv)
    if is_rank_part(problem):
        dataset = data_file.as_posix() if data_file else RANK_DATASET
        files = {
            "README.md": rank_readme(
                problem, stages, dataset,
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": rank_config(
                experiment_name(problem, name), stages, dataset,
                requires_text(RANK_LIBRARIES, stages)
            ),
            "train.py": rank_script(problem, literal),
        }
        return files

    # まとめる (入れた表は data に写してそのまま読む. 入れていなければ
    # 保存場所の outputs/rows.csv)
    if is_group_part(problem):
        dataset = data_file.as_posix() if data_file else GROUP_DATASET
        files = {
            "README.md": group_readme(
                problem, stages, dataset,
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": group_config(
                experiment_name(problem, name), stages, dataset,
                requires_text(GROUP_LIBRARIES, stages), spec_exists
            ),
            "train.py": group_script(problem, literal),
        }
        return files

    # 異常の検知 (入れた表は data にコピーし, 異常の検知の表はデータの分析の
    # 段階が outputs/dataset に書き出す)
    if is_anomaly_part(problem):
        score = stages["anomaly"]["score"]
        files = {
            "README.md": anomaly_readme(
                problem, stages, ANOMALY_DATASET,
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": anomaly_config(
                experiment_name(problem, name), stages, ANOMALY_DATASET,
                requires_text(ANOMALY_LIBRARIES[score], stages), spec_exists,
                data_file.as_posix() if data_file else None
            ),
            "train.py": anomaly_script(problem, literal),
        }
        return files

    # 効果の見積もり (入れた表は data にコピーし, 介入の記録の表はデータの分析の
    # 段階が outputs/dataset に書き出す)
    if is_uplift_part(problem):
        files = {
            "README.md": uplift_readme(
                problem, stages, UPLIFT_DATASET,
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": uplift_config(
                experiment_name(problem, name), stages, UPLIFT_DATASET,
                requires_text(UPLIFT_LIBRARIES, stages), spec_exists,
                data_file.as_posix() if data_file else None
            ),
            "train.py": uplift_script(problem, literal),
        }
        return files

    # 価格の最適化 (入れた表は data にコピーし, 値段を変えた記録の表は
    # データの分析の段階が outputs/dataset に書き出す)
    if is_price_part(problem):
        files = {
            "README.md": price_readme(
                problem, stages, PRICE_DATASET,
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": price_config(
                experiment_name(problem, name), stages, PRICE_DATASET,
                requires_text(PRICE_LIBRARIES, stages), spec_exists,
                data_file.as_posix() if data_file else None
            ),
            "train.py": price_script(problem, literal),
        }
        return files

    # 需要の予測と発注 (入れた表は data にコピーし, 需要の記録の表は
    # データの分析の段階が outputs/dataset に書き出す)
    if is_demand_part(problem):
        files = {
            "README.md": demand_readme(
                problem, stages, DEMAND_DATASET,
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": demand_config(
                experiment_name(problem, name), stages, DEMAND_DATASET,
                requires_text(DEMAND_LIBRARIES, stages), spec_exists,
                data_file.as_posix() if data_file else None
            ),
            "train.py": demand_script(problem, literal),
        }
        return files

    # 表の生成 (入れた表は data にコピーし, データセットはデータの分析の段階が
    # outputs/dataset に書き出す)
    table = active_value(problem, f"{PART}.target.kind") == "table"
    if is_generate_part(problem) and table:
        files = {
            "README.md": table_readme(
                problem, stages, "outputs/dataset",
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": table_config(
                experiment_name(problem, name), stages, "outputs/dataset",
                requires_text(TABLE_LIBRARIES, stages)
            ),
            "train.py": table_script(problem, literal),
        }
        return files

    # 画像の生成 (入れた画像のディレクトリは data にコピーし, データセットは
    # データの分析の段階が outputs/dataset に書き出す)
    if is_generate_part(problem):
        files = {
            "README.md": generate_readme(
                problem, stages, "outputs/dataset",
                data_file.as_posix() if data_file else None
            ),
            "configs/default/train.yaml": generate_config(
                experiment_name(problem, name), stages, "outputs/dataset",
                requires_text(GENERATE_LIBRARIES + (
                    FID_LIBRARIES
                    if stages["training"]["monitor"] == FID_MONITOR else []
                ), stages)
            ),
            "train.py": generate_script(problem, literal),
        }
        return files

    # 列の予測
    kind = skeleton_kind(problem)
    if kind is None:
        files = {
            "README.md": project_readme(problem, stages, data_file,
                                        dropped, current_key, images),
            "configs/default/train.yaml": config_text(problem, stages, name),
            "train.py": training_script(problem, stages, data_file,
                                        dropped, current_key),
        }
        return files

    # ファイルの組 (入れたデータがデータセットなら, そのコピーを読む)
    dataset = dataset_place(info, data_file)
    raw = data_file.as_posix() if data_file and info is None else None
    files = {
        "README.md": items_readme(problem, stages, kind, dataset, info, raw),
        "configs/default/train.yaml": items_config(
            experiment_name(problem, name), stages, kind, dataset,
            requires_text(ITEMS_LIBRARIES, stages)
        ),
        "train.py": items_script(problem, kind, literal, comment_lines),
    }

    return files


def origin_file(origin: Union[str, Path], path: Path) -> str:
    """
    元の問題の場所を, problem.yaml の絶対パスにする関数

    Parameters
    ----------
    origin: Union[str, Path]
        元の problem.yaml か, それが入ったディレクトリ
    path: Path
        書き出すプロジェクトのディレクトリ

    Returns
    ----------
    place: str
        元の problem.yaml の絶対パス

    Raises
    ----------
    ValueError
        空の場合と, 書き出すプロジェクトの problem.yaml そのものの場合
    """
    # ディレクトリ (YAML のファイルの名前でない場所) なら中の
    # problem.yaml. コピーが自分を指さないように
    if not str(origin).strip():
        raise ValueError("元の問題の場所が空です")
    target = Path(origin).expanduser().resolve()
    if (target.is_dir() or target == path.resolve()
            or target.suffix.lower() not in (".yaml", ".yml")):
        target = target / "problem.yaml"
    if target == (path / "problem.yaml").resolve():
        raise ValueError(
            f"{target} は書き出す学習のプロジェクトのコピーです. 元の問題の場所"
            "を渡してください"
        )
    place = str(target)

    return place


def make_project(
    problem: dict, path: Union[str, Path], name: Optional[str] = None,
    overwrite: bool = False, origin: Optional[Union[str, Path]] = None,
    accept_errors: bool = False, inspected: Optional[dict] = None,
    part: Optional[Union[str, int]] = None
) -> list[str]:
    """
    問題の設定から, ML-Found の学習のプロジェクトの骨組みを書き出す関数

    Parameters
    ----------
    problem: dict
        問題の設定
    path: Union[str, Path]
        プロジェクトのディレクトリ
    name: Optional[str] = None
        実験の名前 (省略すると目的の列とタスクから)
    overwrite: bool = False
        既にあるファイルを上書きするか
    origin: Optional[Union[str, Path]] = None
        元の問題の設定 (problem.yaml か, それが入ったディレクトリ). コピーの
        origin に絶対パスで残す (省くと, 渡した問題の設定の origin のまま)
    accept_errors: bool = False
        「それでも書き出す」. 書き出せる確認の error が残ったまま書き出すか
    inspected: Optional[dict] = None
        同じ問題の設定の inspect_data の結果 (省くと求める)
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須). その段だけの問題の設定から
        書き出し, コピーの origin_part に段の名前を残す

    Returns
    ----------
    written: list[str]
        書いたファイル (プロジェクトからの相対パス). 表に場所を書いた画像は,
        件数が多いのでフォルダの場所だけ

    Raises
    ----------
    ValueError
        渡せない問題の設定の場合, 書き出せない役割の場合, 入れたデータセットが
        役割に合わない場合, 今の答えで読み直していない場合, accept_errors で
        ないのに error が残る場合, 上書きしない既にあるファイルがある場合と,
        元の場所が書き出すコピーそのものの場合
    """
    # 書き出せるか (project_error と同じ決まり). 受け渡しの値 (バージョン 1 は先に
    # バージョン 2 へ移行). データはプロジェクトの data にコピーし, コピーした問題の設定は
    # その場所を指す. プロジェクトの記録はコピーに持たせない (プロジェクトを
    # 動かしても古い場所を指さないように). 元の問題の場所はコピーの
    # origin に (推論の段階が元の今の値を読めるように). 段に分けた問題は
    # 選んだ段だけの問題の設定から (最後でない段の比べる相手は段の中に
    # 答えるので, 比べない理由の文にはその場所を書く)
    whole = problem
    problem, chosen = select_part(problem, part)
    current_key = "action.current"
    if chosen is not None:
        whole = upgrade_problem(whole)
        current_key = chained_key(
            whole, part_index(whole, chosen), current_key
        )
    error, exportable = project_check(problem)
    error = stale_message(problem) if error is None else error
    if error is not None:
        raise ValueError(error)

    # 書き出せる確認の error は「それでも書き出す」のときだけ残したまま.
    # 損得と制約の error が残れば, 推論パッケージの既定値は無し (学習とパッケージが
    # 最後まで通るように)
    inspected = fresh_data(problem, inspected)
    errors = exportable + data_errors(problem, inspected)
    if errors and not accept_errors:
        raise ValueError(errors_message(errors))
    todo = {item["id"]: item["title"] for item in questions(problem)
            if item["required"] and item["applies"] and not item["answered"]}
    problem = without_theme(upgrade_problem(problem))
    if "project" in problem:
        problem = {key: value for key, value in problem.items()
                   if key != "project"}
    stages = build_stages(problem)
    dropped = any(is_decision_id(item["id"]) for item in errors)
    if dropped:
        stages = copy.deepcopy(stages)
        stages["inference"]["decision"] = None
    path = Path(path)
    if origin is not None:
        problem = {**problem, "origin": origin_file(origin, path)}
    if chosen is not None:
        problem = {**problem, "origin_part": chosen}

    # 部品で組む問題の画像や音声は大きく, そのまま読むので, コピーしない
    source = data_location(problem)
    data_file = (Path("data") / Path(source).name
                 if isinstance(source, str) and Path(source).exists()
                 and not uses_blocks(problem) else None)
    info = (dataset_info(source)
            if data_file is not None and skeleton_kind(problem) else None)

    # 表に場所を書いた画像も, 表と一緒にコピーする
    images = None if uses_blocks(problem) else image_files(problem)
    pictures = [(Path("data") / name).as_posix()
                for name in (images["files"] if images is not None else [])]
    folders = sorted({str(Path(name).parent) for name in pictures})
    if data_file is not None:
        problem = copy.deepcopy(problem)
        set_value(problem, "data.origin",
                  get_value(problem, "data.origin") or source)
        set_value(problem, "data.source", str((path / data_file).resolve()))
    files = {
        "problem.yaml": yaml.safe_dump(problem, allow_unicode=True,
                                       sort_keys=False),
        **project_files(problem, stages, name, data_file, info, dropped,
                        (path / "models" / "model.yaml").is_file(),
                        current_key, images,
                        ((inspected or {}).get("overview") or {}).get("rows")),
    }
    files["configs/experiment/train.yaml"] = EXPERIMENT
    files["README.md"] += errors_section(
        errors, dropped, any(item["id"] not in todo for item in exportable),
        todo
    )
    files = with_other_metric(files, stages["training"])
    if dropped and not any(is_decision_id(item["id"])
                           and item["id"] not in todo for item in errors):
        files["README.md"] = files["README.md"].replace(
            DROPPED_FIX, DROPPED_TODO
        )

    # 既にあるファイルと, ディレクトリを作れない場所の確認 (全てを確認
    # てから書く. 途中で止まって一部だけが残らないように. 画像は件数が多い
    # ので, 既にあるものを 1 つだけ挙げる)
    names = [*files, *([str(data_file)] if data_file else [])]
    existing = [name for name in names if (path / name).exists()]
    existing += [name for name in pictures if (path / name).exists()][:1]
    if existing and not overwrite:
        raise ValueError(
            f"{', '.join(existing)} が既にあります (上書きするなら overwrite)"
        )
    blocked = sorted({
        str(parent) for name in [
            *names, "models/x", *(f"{folder}/x" for folder in folders)
        ]
        for parent in [path, *(path / name).parents]
        if parent.exists() and not parent.is_dir()
    } | {str(path / name) for name in [*files, *pictures]
         if (path / name).is_dir()})
    if blocked:
        raise ValueError(
            f"{', '.join(blocked)} がフォルダかファイルとして邪魔をして"
            "いるので書き出せません"
        )
    for relative, text in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    (path / "models").mkdir(exist_ok=True)
    written = list(files)
    if is_composed(problem):
        written += write_models(problem, path)

    # データを入れていれば, プロジェクトの data へのコピー (確認の後)
    if data_file is not None and isinstance(source, str):
        copy_data(Path(source), (path / "data").resolve())
        written.append(str(data_file))
    if images is not None:
        copy_images(images, (path / "data").resolve())
        written += [folder for folder in folders if folder != "data"]

    return written


def project_place(path: Path, value: Any) -> Optional[str]:
    """
    config に書いた場所を, プロジェクトのディレクトリから絶対パスにする関数

    Parameters
    ----------
    path: Path
        プロジェクトのディレクトリ (絶対パス)
    value: Any
        config の値 (相対パスか絶対パス)

    Returns
    ----------
    place: Optional[str]
        絶対パス (空か文字でなければ None)
    """
    # train.py と同じく, プロジェクトのディレクトリからの場所
    if not isinstance(value, str) or not value.strip():
        return None
    place = str((path / value).resolve())

    return place


def first_network(config: dict) -> Optional[str]:
    """
    式で組み立てる課題の config から, 初めに書いたモデルの定義の場所を読む関数

    自分で形を決めるモデルがあれば, 学習済みのモデルより先にする (学習済みのモデルの定
    義は名前だけなので直す所が無い)

    Parameters
    ----------
    config: dict
        書き出した config

    Returns
    ----------
    spec: Optional[str]
        config に書いた場所 (モデルの無い課題と, ほかの課題では None)
    """
    networks = config.get("networks")
    rows = networks.values() if isinstance(networks, dict) else ()
    rows = sorted(
        (row for row in rows if isinstance(row, dict) and row.get("spec")),
        key=lambda row: "pretrained" in row
    )
    spec = rows[0]["spec"] if rows else None

    return spec


def record_project(
    problem: dict, path: Union[str, Path],
    part: Optional[Union[str, int]] = None
) -> dict:
    """
    書き出したプロジェクトの場所を, 問題の設定に記録する関数

    元の問題の設定は変えない. 場所は書き出した config から読む (train.py
    がデータセットとモデルの定義を読む場所と同じにするため)

    Parameters
    ----------
    problem: dict
        問題の設定
    path: Union[str, Path]
        make_project で書き出したプロジェクトのディレクトリ
    part: Optional[Union[str, int]] = None
        段の名前か番号 (段が 2 つ以上の問題で必須. その段の中の project
        に記録する)

    Returns
    ----------
    updated: dict
        project (path, dataset, model_spec. どれも絶対パス. モデルの定義を
        config に書いていなければ model_spec は None. 式で組み立てる課題で
        は初めに書いたモデルの定義) を入れた問題の設定

    Raises
    ----------
    ValueError
        config が無いか読めない場合
    """
    # 書き出した config の data.dataset と model.spec
    place = Path(path).expanduser().resolve()
    config = place / "configs" / "default" / "train.yaml"
    try:
        loaded = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(
            f"{config} を読めません. 先に make_project で書き出してください"
            f" ({error})"
        ) from error
    loaded = loaded if isinstance(loaded, dict) else {}
    data = loaded.get("data") if isinstance(loaded.get("data"), dict) else {}
    model = (loaded.get("model") if isinstance(loaded.get("model"), dict)
             else {})

    # バージョン 1 とバージョン 2 は先にバージョン 3 へ移行. 前の記録は置き換え.
    # 段に分けた問題は段の中へ
    updated = copy.deepcopy(upgrade_problem(problem))
    record = {
        "path": str(place),
        "dataset": project_place(place, data.get("dataset")),
        "model_spec": project_place(
            place, model.get("spec") or first_network(loaded)
        ),
    }
    if is_chained(updated):
        if part is None:
            require_single(updated, "学習のプロジェクトの記録")
        updated["ml"]["parts"][part_index(updated, part)]["project"] = record
    else:
        if part is not None:
            part_index(updated, part)
        updated["project"] = record

    return updated
