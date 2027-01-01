import ast
import builtins
import copy
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import subprocess
import symtable
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

from ml_quest import answer, example_problem
from ml_quest.assembly import (
    SKELETON_NAMES, assembly_files, assembly_script, compose_script,
    write_assembly
)
from ml_quest.assembly_parts import (
    ASSEMBLY_METHODS, ASSEMBLY_OUTPUTS, METHOD_CALLS, METHOD_PORTS,
    OPTIONAL_PORTS, OUTPUT_PORTS, method_part
)
from ml_quest.frames import METHOD_PARTS, OUTPUT_PARTS
from ml_quest.handoff import build_stages
from ml_quest.problem import upgrade_problem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_trivial_skeleton import (  # noqa: E402
    TRAINING, member_problem, train_project, trained_model
)

# 判定の表の, 指標のある行で比べる列 (数は許容の幅で比べる)
METRIC_KEYS = ("metric", "metric_name", "column", "value", "trivial_value",
               "diff_mean", "diff_sd", "rows", "trivial_name", "correct")

# -log p などを numpy と PyTorch で数えたときの, 最後の桁のずれの許容の幅
CLOSE = 1e-12

# float32 で数えた今のテンプレートの値と比べるときの許容の幅 (相対)
FLOAT32 = 1e-6

# float32 の丸めの幅 (machine epsilon)
EPS32 = 2.0 ** -23

# 比べる組 (タスク, 指標, 問題の形). single は正解の列が 1 つでテスト用の
# 分割あり, multi は正解の列が 2 つ, valid はテスト用の分割が無く検証用で
# 判定する
PAIRS = [
    ("classification", "loss", "single"),
    ("classification", "accuracy", "single"),
    ("regression", "mae", "single"), ("regression", "rmse", "single"),
    ("regression", "rmse", "multi"),
    ("classification", "accuracy", "valid"),
    ("regression", "mae", "valid"),
]

# 学習の外のテストで使う, 部品の口だけを持つ仮の作り方の部品
EMPTY_METHOD: dict = {"imports": {}, "code": lambda *args: ""}

# 仮の出力の部品: 文を 1 語ずつ出す部品 (4 つの後の部品を骨に手を入れずに
# 差せるかを確かめる). 正解は語の番号の並びと長さの 2 つ, 予測は greedy で
# モデルを 2 回呼んで作る文字の並び, 指標は誤った語の数 / 語の数 (件ごとの
# 比), 相手は常に同じ文字を返すモデル. 1 バッチの確認は 1 刻みの秒を state
# に足し, item_values と bundle_options がそれを使う (時間の区間の部品が
# 同じ口で受けられること)
TEXT_CODE = '''

VERDICT_NOTE = "仮の文の部品の行です。"


def output_width(dataset: Dataset, inputs: dict) -> int:
    # 語彙の大きさ
    width = 5
    return width


def target_state(dataset: Dataset, y_train: Any, width: int) -> dict:
    # 語彙の大きさだけ
    state = {"width": width}
    return state


def train_target(y: torch.Tensor, state: dict) -> tuple:
    # 語の番号の並びと, 文の長さ (CTC の正解と同じ 2 つ組)
    lengths = torch.full((y.shape[0],), y.shape[1])
    targets = (y, lengths)
    return targets


def forward(
    model: nn.Module, x: torch.Tensor, targets: tuple, state: dict
) -> torch.Tensor:
    # 教師の並びを 1 つずらして入力に渡す
    tokens = torch.cat([x[:, :1], targets[0][:, :-1]], dim=1)
    output = feed(model, tokens)
    return output


def predict(model: nn.Module, x: torch.Tensor, state: dict) -> torch.Tensor:
    # greedy で 1 語ずつ, モデルを 2 回呼ぶ
    tokens = x[:, :1]
    for _ in range(2):
        output = feed(model, tokens)
        tokens = torch.cat([tokens, output[:, -1:].argmax(dim=-1)], dim=1)
    prediction = tokens[:, 1:]
    return prediction


def batch_values(output: torch.Tensor, targets: tuple, state: dict) -> dict:
    # 語ごとの交差エントロピー
    ce = nn.CrossEntropyLoss()
    loss = ce(output.reshape(-1, output.shape[-1]), targets[0].reshape(-1))
    outputs = {"loss": loss}
    return outputs


def words(ids: torch.Tensor) -> list:
    # 語の番号の並びを文字の並びに
    found = ["".join(chr(97 + int(i)) for i in row) for row in ids]
    return found


def decode(output: torch.Tensor, state: dict) -> list:
    # 文字の並び
    found = words(output.cpu())
    return found


def join_predictions(parts: list, state: dict) -> list:
    # 並びのつなぎ
    found = [text for part in parts for text in part]
    return found


def item_values(
    prediction: list, target: torch.Tensor, metric: str, state: dict
) -> tuple:
    # 誤った語の数と語の数 (1 刻みの秒は 1 バッチの確認で足した値)
    assert state["seconds"] == 0.02
    truth = words(target)
    numerators = np.array([[sum(a != b for a, b in zip(p, t))]
                           for p, t in zip(prediction, truth)], dtype=float)
    denominators = np.array([[len(t)] for t in truth], dtype=float)
    values = (numerators, denominators)
    return values


def metric_value(numerators: Any, denominators: Any, metric: str) -> float:
    # 誤った語の数の和 / 語の数の和
    value = float(numerators.sum() / denominators.sum())
    return value


def rivals(state: dict) -> list:
    # 常に同じ文字を返すモデル
    found = [{"name": "常に「aa」を返すモデル",
              "caller": ConstantCaller("aa"), "column": None}]
    return found


def row_extras(prediction: list, target: torch.Tensor, state: dict) -> dict:
    # 添える値は無し
    extras: dict = {}
    return extras


def reference_metrics(state: dict) -> list:
    # 参考の指標 (数え方は選んだ指標と同じ)
    found = [{"metric": "reference", "name": "参考",
              "note": "参考の行です。"}]
    return found


def plain_rows(caller: Any, dataset: Dataset, split: str,
               state: dict, added: list) -> list:
    # 指標の無い行は無し
    rows: list = []
    return rows


def save_tables(experiment: Experiment, dataset: Dataset, split: str,
                caller: Any, state: dict) -> None:
    # 追加の評価の表は無し
    return None


def check_output(output: Any, x: torch.Tensor, spec: Path, cfg: Any,
                 state: dict) -> tuple:
    # 1 刻みの秒を足す
    found = (None, {"seconds": 0.02})
    return found


def bundle_options(state: dict) -> dict:
    # 出力の形と 1 刻みの秒
    options = {"form": "text", "output_options": {"seconds": state["seconds"]}}
    return options
'''

# 仮の作り方の部品: 学習済みの重みを元に学ぶ (微調整の前のモデルの予測を, 学習
# の前に骨の SavedCaller に控え, 判定の表の相手に足す)
BASED_CODE = '''

def check_method(spec: Path, path: Path, cfg: Any) -> Optional[str]:
    # 定義の名前で学習済みの重みを読むかを確かめる
    problem = None if spec.name != "none.yaml" else "学習済みの重みがありません"
    return problem


def apply_method(
    model: nn.Module, spec: Path, base_dir: Optional[Path], cfg: Any,
    experiment: Experiment, dataset: Dataset, state: dict
) -> list:
    # 微調整の前のモデルの予測を控えて相手に (ModelCaller は持ち越さない)
    caller = ModelCaller(model, state, "cpu", 4)
    saved = SavedCaller(caller, dataset, verdict_split(dataset))
    added = [{"name": "微調整の前のモデル", "column": None, "caller": saved,
              "kind": "before"}]
    return added
'''


class FakeDataset:
    def __init__(self, splits: dict):
        # 分割の名前から (入力, 正解) への辞書
        self.splits = splits
        self.frames = dict.fromkeys(splits)
        self.targets: list = []
        self.target = "sentence"
        self.info: dict = {}

    def tensors(self, split: str) -> tuple:
        """
        分割の入力と正解を返す関数

        Parameters
        ----------
        split: str
            分割の名前

        Returns
        ----------
        found: tuple
            入力と正解の tensor
        """
        found = self.splits[split]

        return found


class CountingModel:
    """
    呼ばれた回数を数える小さなモデルを作るクラス (torch を読むのは使う
    テストの中)
    """

    @staticmethod
    def build(vocab: int) -> Any:
        """
        語の番号から次の語の logits を返し, 呼ばれた回数を数えるモデルを
        作る関数

        Parameters
        ----------
        vocab: int
            語彙の大きさ

        Returns
        ----------
        model: Any
            calls に呼ばれた回数を持つ torch.nn.Module
        """
        from torch import nn

        model = nn.Sequential(nn.Embedding(vocab, 8), nn.Linear(8, vocab))
        model.calls = 0  # type: ignore[assignment]
        model.register_forward_pre_hook(CountingModel.count)

        return model

    @staticmethod
    def count(module: Any, inputs: Any) -> None:
        """
        モデルが呼ばれた回数を 1 つ増やす関数

        Parameters
        ----------
        module: Any
            呼ばれたモデル
        inputs: Any
            モデルの入力 (使わない)

        Returns
        ----------
        None
        """
        module.calls += 1


def member(root: Path, task: str, variant: str = "single") -> dict:
    """
    会員の表の問題の設定を作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    task: str
        classification か regression
    variant: str = "single"
        問題の形 (multi は月の料金と続けた月の数をまとめて予測し, 意思決定
        しない)

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    # データを入れるには ML-EDA が要る
    pytest.importorskip("ml_eda")
    problem = member_problem(root, task)
    if variant == "multi":
        for key, value in (("ml.parts.0.target.extra", ["months"]),
                           ("information.known", ["plan", "inquiries",
                                                  "churned"]),
                           ("ml.parts.0.evaluation.metric", "rmse"),
                           ("action.decision", {"type": "none"})):
            problem = answer(problem, key, value)

    return problem


def chosen_problem(
    root: Path, task: str, metric: str, variant: str = "single"
) -> dict:
    """
    会員の表の問題の設定で, 選ぶ指標を変えたものを作る関数

    Parameters
    ----------
    root: Path
        データとコピーを置く場所
    task: str
        classification か regression
    metric: str
        選ぶ指標
    variant: str = "single"
        問題の形

    Returns
    ----------
    problem: dict
        データを入れた問題の設定
    """
    problem = answer(member(root, task, variant),
                     "ml.parts.0.evaluation.metric", metric)

    return problem


def load_script(path: Path, name: str) -> Any:
    """
    書き出した学習のスクリプトを, 動かさずにモジュールとして読む関数

    Parameters
    ----------
    path: Path
        プロジェクトのディレクトリか, スクリプトのファイル
    name: str
        モジュールの名前 (読むスクリプトごとに変える)

    Returns
    ----------
    module: Any
        train.py のモジュール (main は呼ばない)
    """
    # 名前を __main__ にしない読み込み
    script = path / "train.py" if path.is_dir() else path
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


class RaiseError(logging.Handler):
    """
    ログに書いたエラーを出し直すハンドラ (評価のエラーを学習のスクリプトの
    attempt が受け止めても, テストを落とすため)
    """

    def emit(self, record: logging.LogRecord) -> None:
        """
        エラーの付いた記録なら, そのエラーを出す関数

        Parameters
        ----------
        record: logging.LogRecord
            ログの記録

        Returns
        ----------
        None
        """
        if record.exc_info and record.exc_info[1] is not None:
            raise record.exc_info[1]


def fake_experiment(run: Path) -> SimpleNamespace:
    """
    評価の表を書くのに要る所だけを持つ実験を作る関数

    Parameters
    ----------
    run: Path
        評価の表を書くディレクトリ

    Returns
    ----------
    experiment: SimpleNamespace
        run_dir と logger を持つ実験
    """
    run.mkdir(parents=True)
    logger = logging.getLogger("assembly")
    logger.handlers = [RaiseError()]
    experiment = SimpleNamespace(run_dir=str(run), logger=logger)

    return experiment


def read_table(run: Path, name: str) -> list[dict]:
    """
    評価の表の行を読む関数

    Parameters
    ----------
    run: Path
        評価の表を書いたディレクトリ
    name: str
        評価の名前

    Returns
    ----------
    rows: list[dict]
        evaluations/<名前>.json の行
    """
    rows = json.loads((run / "evaluations" / f"{name}.json")
                      .read_text(encoding="utf-8"))["rows"]

    return rows


def assert_same(found: Any, expected: Any, relative: float) -> None:
    """
    数は許容の幅で, 他はそのまま同じかを確かめる関数

    Parameters
    ----------
    found: Any
        部品の組の値
    expected: Any
        今のテンプレートの値
    relative: float
        数の相対の許容の幅 (絶対の幅は CLOSE)

    Returns
    ----------
    None
    """
    if isinstance(expected, float) and not isinstance(found, bool):
        assert found == pytest.approx(expected, rel=relative, abs=CLOSE)
        return
    assert found == expected


def near_ties(model: Any, dataset: Any, column: Any, split: str) -> int:
    """
    回帰で, 今のテンプレートの float32 の比べと float64 の比べで, 相手より小さいか
    大きいかが変わりうる行の数を数える関数

    幅は float32 の eps × (|正解| + |相手の値| + |予測|) の 4 倍 (標準化を
    戻す掛け算と足し算, 引き算, 絶対値の差の丸めの和より大きい)

    Parameters
    ----------
    model: Any
        比べるモデル
    dataset: Any
        ML-EDA のデータセット
    column: Any
        今のテンプレートの学習のスクリプトのモジュール
    split: str
        判定に使う分割

    Returns
    ----------
    count: int
        学習用の平均値, 中央値, 最頻値の相手のどれかで, 絶対誤差 (正解の
        列が複数なら列の平均) の差が幅に入る行の数
    """
    # 今のテンプレートと同じ float32 の予測
    import torch

    _, y_train = dataset.tensors("train")
    x, y = dataset.tensors(split)
    count = y.shape[0]
    known = y_train.reshape(y_train.shape[0], -1).double()
    truth = y.reshape(count, -1).double()
    with torch.no_grad():
        center = y_train.mean(dim=0) if y_train.ndim == 2 else (
            y_train.mean()
        )
        scale = y_train.std(dim=0) if y_train.ndim == 2 else y_train.std()
        output = column.feed(model, x).reshape(count, -1)
        pred = (output * scale + center).double()

    # 相手の値は列ごとの平均値, 中央値, 最頻値に近い値の候補
    answers = [known.mean(dim=0), known.median(dim=0).values,
               known.mode(dim=0).values]
    error = (pred - truth).abs()
    near = torch.zeros(count, dtype=torch.bool)
    for answer_value in answers:
        trivial = (answer_value - truth).abs()
        width = 4 * EPS32 * (truth.abs() + answer_value.abs()
                             + pred.abs()).mean(dim=1)
        gap = (error.mean(dim=1) - trivial.mean(dim=1)).abs()
        near |= gap <= width
    found = int(near.sum())

    return found


def trained_column(cache: dict, task: str, variant: str) -> tuple[Path, Path]:
    """
    今の column のテンプレートを書き出して短く学習した学習のプロジェクトを, タスク
    と問題の形ごとに 1 度だけ作る関数

    Parameters
    ----------
    cache: dict
        作る場所 (root) と, 作ったプロジェクト ((タスク, 問題の形) から
        (プロジェクト, 実験))
    task: str
        classification か regression
    variant: str
        問題の形 (valid はテスト用の分割を作らない)

    Returns
    ----------
    found: tuple[Path, Path]
        学習したプロジェクトと実験の組
    """
    # 1 度作ったら使い回す
    key = (task, variant)
    if key not in cache:
        place = cache["root"] / f"{task}_{variant}"
        place.mkdir()
        project = place / "project"
        test = 0.0 if variant == "valid" else 0.15
        run = train_project(member(place, task, variant), project, test,
                            ["trainer.epochs=3"])
        cache[key] = (project, run)
    found = cache[key]

    return found


def copy_inputs(trained: Path, project: Path) -> None:
    """
    学習したプロジェクトのデータセットとモデルの定義を, 別のプロジェクトに
    写す関数

    Parameters
    ----------
    trained: Path
        学習したプロジェクト
    project: Path
        写す先のプロジェクト

    Returns
    ----------
    None
    """
    shutil.copytree(trained / "outputs" / "dataset",
                    project / "outputs" / "dataset")
    (project / "models").mkdir(exist_ok=True)
    shutil.copy(trained / "models" / "model.yaml",
                project / "models" / "model.yaml")


def write_project(problem: dict, project: Path, outputs: Any) -> None:
    """
    部品の組で書き出し, 今のテンプレートのテストと同じデータセットと全結合 1 層の
    定義を置く関数

    Parameters
    ----------
    problem: dict
        データを入れた問題の設定
    project: Path
        書き出す場所
    outputs: Any
        定義の出力の大きさ (None ならデータセットの出力の大きさ)

    Returns
    ----------
    None
    """
    # テスト用の分割も作るレシピ
    import ml_eda
    from ml_quest import recipe_from

    write_assembly(problem, project, accept_errors=True)
    start = recipe_from(problem)
    recipe = start["recipe"]
    recipe["split"]["test"] = 0.15
    recipe["steps"][0]["columns"] += [
        name for name in ("plan", "churned") if name != recipe["target"]
    ]
    load = start["load"]
    data = ml_eda.load_data(load["path"], loader=load["loader"],
                            **(load["options"] or {}))
    ml_eda.export_dataset(data, recipe, project / "outputs" / "dataset")

    # 入力の幅とデータセットの出力の大きさに合わせた定義
    inputs = ml_eda.model_inputs(project / "outputs" / "dataset")
    shape = [2, *inputs["inputs"][0]["shape"][1:]]
    spec = {
        "format_version": 1, "name": "linear",
        "inputs": {"x": {"shape": shape}},
        "nodes": {"head": {"unit": "nn.Linear", "inputs": "x",
                           "params": {"in_features": shape[1],
                                      "out_features": outputs
                                      or inputs["outputs"]}}},
        "outputs": {"y": "head"},
    }
    (project / "models" / "model.yaml").write_text(yaml.safe_dump(spec),
                                                   encoding="utf-8")


def outside_names(code: str) -> tuple[set, set]:
    """
    コードが自分で定めずに使う名前と, 一番外で定める名前を集める関数

    Parameters
    ----------
    code: str
        Python のコード

    Returns
    ----------
    found: tuple[set, set]
        使うが定めない名前 (組み込みの名前とモジュールの名前 __file__
        などを除く) と, 一番外で定めるか読み込む名前
    """
    # 関数とクラスの中の, 一番外を見る名前も集める
    table = symtable.symtable(code, "train.py", "exec")
    defined = {item.get_name() for item in table.get_symbols()
               if item.is_assigned() or item.is_imported()}
    used = set()
    tables = [table]
    while tables:
        current = tables.pop()
        used |= {item.get_name() for item in current.get_symbols()
                 if item.is_referenced()
                 and (current is table or item.is_global())}
        tables.extend(current.get_children())
    outside = {name for name in used - defined - set(dir(builtins))
               if not name.startswith("__")}
    found = (outside, defined)

    return found


def example_stages(task: str) -> tuple[dict, dict]:
    """
    解約の見本から, データを入れずに問題の設定と受け渡しを作る関数

    Parameters
    ----------
    task: str
        classification か regression (回帰は出力の形を値, 指標を mae)

    Returns
    ----------
    found: tuple[dict, dict]
        問題の設定と受け渡し
    """
    problem = upgrade_problem(example_problem("解約の引き止め"))
    if task == "regression":
        for key, value in (("ml.parts.0.task", "regression"),
                           ("ml.parts.0.output", "value"),
                           ("ml.parts.0.target.column", "monthly_fee"),
                           ("ml.parts.0.evaluation.metric", "mae")):
            problem = answer(problem, key, value)
    found = (problem, build_stages(problem))

    return found


def composed_module(
    tmp_path: Path, name: str, output: dict, method: dict,
    task: str = "classification"
) -> Any:
    """
    骨に渡した部品を差したスクリプトを書き, モジュールとして読む関数

    Parameters
    ----------
    tmp_path: Path
        スクリプトを書く場所
    name: str
        モジュールの名前
    output: dict
        出力の部品 (id, imports, code)
    method: dict
        作り方の部品 (imports, code)
    task: str = "classification"
        受け渡しを作る見本のタスク

    Returns
    ----------
    module: Any
        読んだモジュール (main は呼ばない)
    """
    # 学習のライブラリが無ければ読めない
    for library in (*TRAINING, "ml_eda"):
        pytest.importorskip(library)
    problem, stages = example_stages(task)
    script = compose_script(problem, stages, name, output, "仮", method)
    path = tmp_path / f"{name}.py"
    path.write_text(script, encoding="utf-8")
    module = load_script(path, name)

    return module


@pytest.fixture(scope="module")
def column_cache(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """
    タスクごとに学習した今のテンプレートのプロジェクトを持つ辞書を返す関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        pytest の一時ディレクトリを作るもの

    Returns
    ----------
    cache: dict
        作る場所 (root) だけを持つ辞書 (trained_column が埋める)
    """
    cache: dict = {"root": tmp_path_factory.mktemp("column")}

    return cache


def test_parts_declare_ports() -> None:
    """
    出力の部品と作り方の部品が, 骨の呼ぶ決まった口を全て定め, 互いの口を
    使わず, 文書の部品の表と同じ組を名乗ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 部品のコードの口 (関数か定数の定義)
    problem, stages = example_stages("regression")
    for name, part in ASSEMBLY_OUTPUTS.items():
        code = part["code"](problem, stages)
        tree = ast.parse(code)
        defined = {node.name for node in tree.body
                   if isinstance(node, ast.FunctionDef)}
        defined |= {target.id for node in tree.body
                    if isinstance(node, ast.Assign)
                    for target in node.targets
                    if isinstance(target, ast.Name)}
        assert set(OUTPUT_PORTS) <= defined, name
        assert not defined & set(METHOD_PORTS), name

        # 定めなくてよい口は, 名乗った口だけを定める (他は骨の既定)
        ports = set(part.get("ports", ()))
        assert ports <= set(OPTIONAL_PORTS), name
        assert defined & set(OPTIONAL_PORTS) == ports, name

        # 文書の出力の形の部品の表と同じ枠, 出力の形, 正解の種類
        assert OUTPUT_PARTS[name][:3] == (part["frame"], part["output"],
                                          part["kind"])
        # 識別子は出力の形と同じ綴り. 音声は雑音の除去と音声合成の 2 つの
        # 部品が使う出力の形なので, 部品の名前で呼ぶ
        assert part["id"] == (
            "denoise" if part["output"] == "audio" else part["output"]
        ), name
        assert f"FORM = \"{part['form']}\"" in code
    for key, part in ASSEMBLY_METHODS.items():
        code = part["code"](problem, "class")
        defined = {node.name for node in ast.parse(code).body
                   if isinstance(node, ast.FunctionDef)}
        assert set(METHOD_PORTS) <= defined, key
        assert not defined & set(OUTPUT_PORTS), key
        assert part["methods"] == cast(dict, METHOD_PARTS[key])["methods"]


def test_port_names() -> None:
    """
    骨が定めずに呼ぶ名前が出力の部品と作り方の部品の口と同じ組で, 部品が
    外から使う名前が骨の渡す名前の組と部品の imports に入ることを, コード
    を動かさずに確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 部品の無い骨だけのスクリプト
    problem, stages = example_stages("classification")
    empty = {"id": "仮", "imports": {}, "code": lambda *args: ""}
    skeleton = compose_script(problem, stages, "仮", empty, "仮",
                              EMPTY_METHOD)
    outside, defined = outside_names(skeleton)
    assert outside == set(OUTPUT_PORTS) | set(METHOD_PORTS)
    assert set(SKELETON_NAMES) <= defined

    # 定めなくてよい口を名乗って定める部品には, 骨が既定を書かない
    own = "".join(f"\n\ndef {name}(dataset, split, state):\n"
                  "    return None\n" for name in OPTIONAL_PORTS)
    declared = {**empty, "ports": OPTIONAL_PORTS,
                "code": lambda *args: own}
    skeleton = compose_script(problem, stages, "仮", declared, "仮",
                              EMPTY_METHOD)
    assert outside_names(skeleton)[0] == set(OUTPUT_PORTS) | set(METHOD_PORTS)
    for name in OPTIONAL_PORTS:
        assert skeleton.count(f"def {name}(") == 1

    # 名乗らずに定めると骨の既定で上書きされ, 名乗って定めないと呼べない
    # ので, どちらも書き出しで止める
    for part in ({**empty, "code": lambda *args: own},
                 {**empty, "ports": OPTIONAL_PORTS}):
        with pytest.raises(ValueError, match="名乗りの ports"):
            compose_script(problem, stages, "仮", part, "仮", EMPTY_METHOD)

    # 部品は骨の渡す名前と自分の imports だけを外から使う (作り方の部品は,
    # 決めた出力の部品の口も)
    allowed = set(SKELETON_NAMES)
    regression = example_stages("regression")
    for name, part in ASSEMBLY_OUTPUTS.items():
        chosen = regression if part["task"] == "regression" else (
            problem, stages
        )
        code = part["code"](*chosen)
        imported = {item for names in part["imports"].values()
                    for item in names} | (
            {"pd"} if part.get("pandas") else set()
        )
        assert outside_names(code)[0] <= allowed | imported, name
    for key, part in ASSEMBLY_METHODS.items():
        imported = {item for names in part["imports"].values()
                    for item in names}
        used = outside_names(part["code"](problem, "class"))[0]
        assert used <= allowed | imported | set(METHOD_CALLS), key
        script = compose_script(problem, stages, "仮", empty, key, part)
        assert script.count("from typing import ") == 1
    assert set(METHOD_CALLS) <= set(OUTPUT_PORTS)


@pytest.mark.parametrize("method", ["head", "partial", "finetune"])
def test_head_rival_outputs(method: str) -> None:
    """
    部品の組の学習のスクリプトが, 頭だけ学習したモデルを, 今のテンプレートと同じく
    分類 (出力の部品がクラス) で作り方が一部か全体の微調整のときに作り,
    回帰 (出力の部品が値) では作らないことを, コードを動かさずに確かめる
    関数 (時間の区間でも作ることは test_segments_assembly で確かめる)

    Parameters
    ----------
    method: str
        作り方

    Returns
    ----------
    None
    """
    for task, rival in (("classification", method != "head"),
                        ("regression", False)):
        problem, stages = example_stages(task)
        problem = answer(problem, "ml.parts.0.method", method)
        script = assembly_script(problem, stages)
        assert f"HEAD_RIVAL = {rival}" in script, task


@pytest.mark.parametrize("task,metric,variant", PAIRS)
def test_script_lines(
    tmp_path: Path, task: str, metric: str, variant: str
) -> None:
    """
    部品の組で書き出す学習のスクリプトが Python として読め, 1 行が 79 文字
    以内であることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ
    task: str
        classification か regression
    metric: str
        選ぶ指標
    variant: str
        問題の形

    Returns
    ----------
    None
    """
    problem = upgrade_problem(chosen_problem(tmp_path, task, metric,
                                             variant))
    files = assembly_files(problem, build_stages(problem))
    ast.parse(files["train.py"])
    long = [line for line in files["train.py"].splitlines()
            if len(line) > 79]
    assert long == []
    assert "出力の大きさは" in files["README.md"]


def test_missing_part(tmp_path: Path) -> None:
    """
    出力の部品が無い組, 部品が記録できない指標, 作り方の部品が無い作り方
    で, 枠の名前を添えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分布の出力は部品がまだ無い
    problem = upgrade_problem(member(tmp_path, "regression"))
    shaped = answer(problem, "ml.parts.0.output", "distribution")
    with pytest.raises(ValueError, match="枠 column に, .*出力の部品が"):
        assembly_script(shaped, build_stages(shaped))

    # 値の部品は r2 を記録できない
    stages = build_stages(problem)
    stages["training"]["metric"] = "r2"
    with pytest.raises(ValueError,
                       match="枠 column の出力の部品「値」は指標 r2"):
        assembly_script(problem, stages)

    # 作り方の部品が無い作り方 (どの部品も受け持たない値) と, 学習済みの重みを
    # 元に学ぶ作り方の部品
    unknown = copy.deepcopy(problem)
    unknown["ml"]["parts"][0]["method"] = "仮"
    with pytest.raises(ValueError, match="枠 column に差せる, 作り方 仮"):
        method_part(unknown, "column")
    for method in ("head", "partial", "finetune"):
        based = answer(problem, "ml.parts.0.method", method)
        assert method_part(based, "column")[0] == "based"
        assert f'METHOD = "{method}"' in assembly_script(
            based, build_stages(based)
        )


def test_readme_sections(tmp_path: Path) -> None:
    """
    損得と制約に答えずに書き出すと, README の推論の手順が指す節が README
    にあることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # 回帰は対象を選ぶ意思決定と合わないので, 直すところが残る
    problem = member(tmp_path, "regression")
    write_assembly(problem, tmp_path / "project", accept_errors=True)
    readme = (tmp_path / "project" / "README.md").read_text(encoding="utf-8")
    assert "意思決定の既定値は付けない" in readme
    assert "## 書き出した時点で残っていた直すところ" in readme


@pytest.mark.parametrize("task,metric,variant", PAIRS)
def test_same_as_column(
    tmp_path: Path, column_cache: dict, task: str, metric: str, variant: str
) -> None:
    """
    同じ問題, データセット, 重みで, 部品の組の学習のスクリプトが今の column
    のテンプレートと同じ判定の表, 列ごとのずれの表, 見逃しと空振りの表を書くことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ
    column_cache: dict
        タスクと問題の形ごとに学習した今のテンプレートのプロジェクト
    task: str
        classification か regression
    metric: str
        選ぶ指標
    variant: str
        問題の形

    Returns
    ----------
    None
    """
    # 今のテンプレートを 1 度だけ学び, 同じデータセットと定義で 2 つを書き出す
    for name in TRAINING:
        pytest.importorskip(name)
    from ml_quest import make_project

    trained, run = trained_column(column_cache, task, variant)
    problem = chosen_problem(tmp_path, task, metric, variant)
    column_dir, assembly_dir = tmp_path / "column", tmp_path / "assembly"
    make_project(problem, column_dir, accept_errors=True)
    write_assembly(problem, assembly_dir, accept_errors=True)
    copy_inputs(trained, column_dir)
    copy_inputs(trained, assembly_dir)
    label = f"{task}_{metric}_{variant}"
    column = load_script(column_dir, f"column_{label}")
    assembly = load_script(assembly_dir, f"assembly_{label}")
    model = trained_model(run)

    # 今のテンプレートの判定の表 (今のやり方とは比べない)
    dataset = column.load_dataset(column_dir / "outputs" / "dataset")
    _, y_train = dataset.tensors("train")
    center: Any = 0.0
    scale: Any = 1.0
    if task == "regression" and y_train.ndim == 2:
        center, scale = y_train.mean(dim=0), y_train.std(dim=0)
    elif task == "regression":
        center, scale = y_train.mean().item(), y_train.std().item()
    old = tmp_path / "old_run"
    column.save_trivial(model, dataset, fake_experiment(old), y_train,
                        center, scale, None)

    # 部品の組の判定の表
    new = tmp_path / "new_run"
    inputs = assembly.model_inputs(assembly_dir / "outputs" / "dataset")
    state = assembly.target_state(dataset, y_train,
                                  assembly.output_width(dataset, inputs))
    caller = assembly.ModelCaller(model, state, "cpu", 64)
    assembly.save_verdict(caller, dataset, fake_experiment(new), state, [])

    # 指標のある行は件の値まで同じ (数は許容の幅で). 列の組も同じ
    split = "valid" if variant == "valid" else "test"
    old_rows = read_table(old, f"trivial_{split}")
    new_rows = read_table(new, f"trivial_{split}")
    old_metric = [row for row in old_rows if row.get("metric") is not None]
    new_metric = [row for row in new_rows if row.get("metric") is not None]
    assert len(old_metric) == len(new_metric) >= 1
    for found, expected in zip(new_metric, old_metric):
        assert set(found) == set(expected)
        for key in METRIC_KEYS:
            assert_same(found.get(key), expected.get(key), CLOSE)

    # 指標の無い行 (回帰の better_rows と worse_rows は, 今のテンプレートが float32
    # で比べるので, 丸めの幅に入る行の数だけずれてよい)
    old_plain = [row for row in old_rows if row.get("metric") is None]
    new_plain = [row for row in new_rows if row.get("metric") is None]
    assert len(old_plain) == len(new_plain) >= 1
    ties = (near_ties(model, dataset, column, split)
            if task == "regression" else 0)
    for found, expected in zip(new_plain, old_plain):
        assert set(found) == set(expected)
        for key, value in expected.items():
            if key in ("better_rows", "worse_rows"):
                assert abs(found[key] - value) <= ties
                continue
            assert_same(found.get(key), value, CLOSE)

    # 作り方の部品が足した相手は, 指標の無い行の後ろに 1 行ずつ加わる
    # (同じモデルの予測を相手にすると, 当てた数は同じで, 勝ち負けは 0)
    saved = assembly.SavedCaller(caller, dataset, split)
    added = [{"name": "同じモデル", "caller": saved, "column": None,
              "kind": "head"}]
    plain = assembly.plain_rows(caller, dataset, split, state, added)
    assert len(plain) == len(new_plain) + 1
    assert plain[-1]["trivial_name"] == "同じモデル"
    assert plain[-1]["trivial_answer"] is None
    assert plain[-1]["trivial_kind"] == "head"
    assert {row["trivial_kind"] for row in plain[:-1]} == {"constant"}
    if task == "classification":
        assert plain[-1]["trivial_correct"] == plain[-1]["correct"]
    else:
        assert plain[-1]["better_rows"] == plain[-1]["worse_rows"] == 0

    # 追加の評価の表 (列ごとのずれの表は, 今のテンプレートが float32 で平均する)
    if task == "regression":
        old_errors = read_table(old, f"target_errors_{split}")
        new_errors = read_table(new, f"target_errors_{split}")
        assert len(old_errors) == len(new_errors) >= 1
        for found, expected in zip(new_errors, old_errors):
            expected.pop("value_unit")
            assert set(found) == set(expected)
            for key, value in expected.items():
                assert_same(found[key], value, FLOAT32)
        return
    assert read_table(new, f"outcomes_{split}") == read_table(
        old, f"outcomes_{split}"
    )


def test_single_item_chunk(tmp_path: Path) -> None:
    """
    値の部品で, 最後の塊が 1 件でも (件数,) の出力を戻せ, 全ての件を 1 度に
    渡した予測と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # (件数,) を返すモデルと, 29 件ずつで最後が 1 件になる 30 件
    module = composed_module(tmp_path, "single_chunk",
                             ASSEMBLY_OUTPUTS["値"], EMPTY_METHOD,
                             "regression")
    import torch
    from torch import nn

    torch.manual_seed(0)
    x = torch.randn(30, 3)
    y_train = torch.randn(40) * 10 + 100
    dataset = FakeDataset({"train": (torch.randn(40, 3), y_train),
                           "test": (x, torch.randn(30))})
    model = nn.Sequential(nn.Linear(3, 1), nn.Flatten(0))
    state = module.target_state(dataset, y_train, 1)
    whole = module.ModelCaller(model, state, "cpu", 64)
    chunked = module.ModelCaller(model, state, "cpu", 29)
    expected = whole.predictions(dataset, "test")
    found = chunked.predictions(dataset, "test")
    assert found.shape == expected.shape == (30,)
    assert torch.allclose(found, expected)


def test_later_parts_fit(tmp_path: Path) -> None:
    """
    後の部品 (文を 1 語ずつ出す, CTC の文, 時間の区間, 学習済みの重みを元に
    学ぶ) を, 骨に手を入れずに口に差せることを, 仮の部品で確かめる関数

    正解が 2 つ組, 予測が文字の並び, 予測でモデルを何度も呼ぶ, 指標が件
    ごとの比, 相手が文字, 1 バッチの確認が state に値を足す, 作り方が判定の
    表に相手を足す, の全てを通す

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # 仮の文の部品と学習済みの重みの作り方の部品を差したスクリプト
    text = {"id": "text", "imports": {}, "code": lambda *args: TEXT_CODE}
    based = {"imports": {}, "code": lambda *args: BASED_CODE}
    module = composed_module(tmp_path, "later_parts", text, based)
    import torch

    torch.manual_seed(0)
    dataset = FakeDataset({
        name: (torch.randint(0, 5, (count, 2)),
               torch.randint(0, 5, (count, 2)))
        for name, count in (("train", 8), ("valid", 6), ("test", 10))
    })
    model = CountingModel.build(5)
    x_train, y_train = dataset.tensors("train")
    state = module.target_state(dataset, y_train,
                                module.output_width(dataset, {}))

    # 作り方の部品の確認と, 1 バッチの確認で足す値
    assert module.check_method(Path("none.yaml"), Path("."), None)
    assert module.check_method(Path("model.yaml"), Path("."), None) is None
    batch = x_train[:2]
    problem, found = module.check_output(
        module.check_batch(model, batch, state), batch,
        Path("model.yaml"), None, state
    )
    assert problem is None and model.training
    state.update(found)
    assert module.bundle_options(state)["output_options"] == {
        "seconds": 0.02
    }

    # 学習の 1 バッチ (正解は 2 つ組で Step に渡る)
    step = module.Step(state)
    targets = module.train_target(y_train, state)
    assert len(targets) == 2
    outputs = step(model, (x_train, *targets), "train")
    assert outputs["loss"].ndim == 0

    # 微調整の前のモデルを相手に足し, 判定の表に書く (予測は分割ごとに
    # 1 度だけ求め, モデルの学習の状態は戻る)
    run = tmp_path / "run"
    experiment = fake_experiment(run)
    added = module.apply_method(model, Path("model.yaml"), Path("."), None,
                                experiment, dataset, state)
    assert [set(item) for item in added] == [
        {"name", "column", "caller", "kind"}
    ]
    model.calls = 0
    caller = module.ModelCaller(model, state, "cpu", 4)
    module.evaluate_test(caller, dataset, experiment, state)
    module.save_verdict(caller, dataset, experiment, state, added)
    assert model.calls == 2 * 3
    assert model.training
    rows = read_table(run, "trivial_test")
    assert [(row["metric"], row["trivial_name"]) for row in rows] == [
        (module.TRIVIAL_METRIC, "常に「aa」を返すモデル"),
        (module.TRIVIAL_METRIC, "微調整の前のモデル"),
        ("reference", "常に「aa」を返すモデル"),
        ("reference", "微調整の前のモデル"),
    ]
    assert rows[2]["metric_name"] == "参考"
    assert set(rows[2]) == set(rows[0])
    written = json.loads((run / "evaluations/trivial_test.json")
                         .read_text(encoding="utf-8"))
    assert written["description"].endswith("参考の行です。")
    numerators, denominators = module.count_items(
        caller, dataset, "test", module.TRIVIAL_METRIC, state
    )
    assert rows[0]["value"] == pytest.approx(
        numerators.sum() / denominators.sum()
    )
    assert rows[1]["trivial_value"] == rows[0]["value"]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_assembly_trains(tmp_path: Path, task: str) -> None:
    """
    部品の組で書き出した学習のプロジェクトが, 学習, 判定の表, 推論
    パッケージまで最後まで動くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ
    task: str
        classification か regression

    Returns
    ----------
    None
    """
    # 今のテンプレートのテストと同じデータセットと全結合 1 層の定義
    for name in TRAINING:
        pytest.importorskip(name)
    pytest.importorskip("ml_eda")
    from ml_quest.verdict_files import read_verdict

    project = tmp_path / "project"
    write_project(member(tmp_path, task), project, None)

    # 2 エポックの学習 (別のプロセスで)
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu",
         "trainer.epochs=2"],
        cwd=project, capture_output=True, text=True, timeout=600,
        check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    runs = sorted((project / "outputs").glob("*/*/*"))
    assert len(runs) == 1
    run = runs[0]

    # 判定の表と追加の評価の表, 判定, 推論パッケージ (実験にコピーした
    # 定義から作る)
    rows = read_table(run, "trivial_test")
    assert any(row.get("metric") is not None for row in rows)
    extra = "target_errors_test" if task == "regression" else (
        "outcomes_test"
    )
    assert (run / "evaluations" / f"{extra}.json").is_file()
    verdict = read_verdict(run)
    assert verdict.level in ("good", "unclear", "bad")
    assert (run / "inference" / "inference.yaml").is_file()
    log = (run / "train.log").read_text(encoding="utf-8")
    assert "出力の部品: " in log and "作り方: 一から学習" in log
    assert "推論パッケージ: " in log
    assert "学習のプロジェクトの定義で推論パッケージを作ります" not in log


def test_wrong_width(tmp_path: Path) -> None:
    """
    1 バッチの確認で, 出力の大きさがクラスの数と合わないと, 出力先を
    作る前に直し方を示して止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest の一時ディレクトリ

    Returns
    ----------
    None
    """
    # 出力を 3 にした定義 (クラスは 2 つ)
    for name in TRAINING:
        pytest.importorskip(name)
    pytest.importorskip("ml_eda")
    project = tmp_path / "project"
    write_project(member(tmp_path, "classification"), project, 3)
    done = subprocess.run(
        [sys.executable, "train.py", "experiment.device=cpu"],
        cwd=project, capture_output=True, text=True, timeout=600,
        check=False
    )
    assert done.returncode == 1
    assert "クラスの数 2 と合いません" in done.stdout
    assert not list((project / "outputs").glob("*/*/*/train.log"))

