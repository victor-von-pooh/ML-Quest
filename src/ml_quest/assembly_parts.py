# 部品の組で組み立てる学習のスクリプトに差す, 出力の部品と作り方の部品
# (docs/DESIGN.md の 14 の節の「部品の組で組み立てる雛形」). 部品は, 学習の
# スクリプトに書き出すコードの文と, 名乗りの値の組として持つ. 部品どうしは
# 互いを見ず, 骨 (assembly.py) の決まった口と入口だけで受け渡し
from string import Template
from typing import Any, Optional, cast

from ml_quest.data import label_text, number_or_text
from ml_quest.frames import FRAMES
from ml_quest.problem import active_value
from ml_quest.questions import BASED_METHODS, PART
from ml_quest.skeleton import (
    BASED_STEP, REGRESSION_METRICS, literal, method_label, outcome_threshold
)

# 出力の部品が書き出すコードで定める決まった口 (骨が定めずに呼ぶ名前).
# 口は, 出力が tensor 1 つでない部品, 何度もモデルを呼ぶ部品, 件ごとの比で
# 数える指標の部品も, 骨に手を入れずに差せる形
# - VERDICT_NOTE: 判定の表の説明に足す, 指標の無い行の文
# - output_width(dataset, inputs): 出力の大きさ (最後の次元の大きさ) の
#   求め方. 部品ごとに名乗るキー (ASSEMBLY_OUTPUTS の width) の数
# - target_state(dataset, y_train, width): 学習用の分割から部品が使う値
#   (標準化, 学習しない相手の答え, 語彙など)
# - train_target(y, state): loss に渡す正解の tuple (文の番号の並びと長さの
#   ような 2 つ以上も可. 骨の Step の受け方は x, *targets)
# - forward(model, x, targets, state): 学習の 1 バッチのモデルの呼び方
#   (1 語ずつ出す文は, 教師の並びをずらした入力)
# - predict(model, x, state): 予測のモデルの呼び方 (1 語ずつ出す文は,
#   greedy で何度も呼ぶ形)
# - batch_values(output, targets, state): 1 バッチの loss と記録する指標
# - decode(output, state): モデルの出力から予測 (CPU の tensor か文の並び
#   など) への戻し方
# - join_predictions(parts, state): バッチごとの予測のつなぎ方
# - item_values(prediction, target, metric, state): 1 件ごとの分子と分母
#   ((件数, 正解の列の数) の 2 つ. 件の平均の指標は分母が 1. state で CTC の
#   空白の番号, 語彙, 1 刻みの秒の受け渡しも可)
# - metric_value(numerators, denominators, metric): 分子と分母から指標の
#   値へのまとめ方 (件の平均, 比, RMSE の平方根)
# - rivals(state): 学習しない相手 (名前, 呼べるもの, 比べる正解の列). 相手
#   は骨の ConstantCaller (答えは tensor か文字)
# - row_extras(prediction, target, state): 指標のある行に添える値
# - plain_rows(caller, dataset, split, state): 判定の表の指標の無い行
# - save_tables(experiment, dataset, split, caller, state): 追加の評価の表
# - check_output(output, x, spec, cfg, state): 1 バッチの確認. 止める文と,
#   state に足す値 (1 刻みの秒など. train.log と bundle_options へ) の組.
#   spec と cfg は作り方の部品の check_method と同じ (正解の tokenizer と
#   定義のノードの比べなど)
# - bundle_options(state): make_bundle に渡す出力の形などの引数
OUTPUT_PORTS = (
    "VERDICT_NOTE", "output_width", "target_state", "train_target",
    "forward", "predict", "batch_values", "decode", "join_predictions",
    "item_values", "metric_value", "rivals", "row_extras", "plain_rows",
    "save_tables", "check_output", "bundle_options",
)

# 作り方の部品が書き出すコードで定める決まった口
# - check_method(spec, path, cfg): 出力先を作る前の確認 (既製の重みを読む
#   ノードの有無, 名前とバージョンの比べ). 止める文か None
# - apply_method(model, spec, base_dir, cfg, experiment, dataset, state):
#   学習するパラメータの範囲と初期値の決め方. spec は実験にコピーした定義,
#   base_dir は定義の中の相対の参照 (外部の重みなど) の起点. 返すのは判定
#   の表に足す相手 (名前 name, 1 件ごとの数 values, 比べる正解の列 column)
#   の並び (微調整の前のモデルを, 骨の ModelCaller と count_items で学習の
#   前に数えた値. ModelCaller は分割ごとの予測を控えるので持ち越さない)
METHOD_PORTS = ("check_method", "apply_method")

# 出力の部品: クラス. 出力はクラスごとの logits, 正解はクラスの番号
CLASS_CODE = '''

# 出力の部品: クラス (出力はクラスごとの logits. 正解はクラスの番号)

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 当たりのクラス (問題の設定で決まっていなければ None. 整数で表せる値
# (1.0 など) は整数の形の文字 (1))
POSITIVE_CLASS = $positive

# 問題の損得から決めた, 当たりのクラスの確率の境目 (ML-Quest の
# decision_threshold. 推論の段階が行動を決める境目と同じ). 境目と同じ確率で
# 行動するか. 境目が決まらなければ None (予測が最も大きいクラスで判定)
THRESHOLD = $threshold
THRESHOLD_INCLUSIVE = $inclusive

# -log p が無限大にならないように, 相手の確率を下から切る値
SMALLEST_SHARE = 1e-12

# 判定の表の, 指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、モデルが当てた行の数 (correct) と、学習用の最頻値を"
    "常に返すモデルが当てた行の数 (trivial_correct) です。"
)


def output_width(dataset: Dataset, inputs: dict) -> int:
    """
    モデルの出力の大きさ (クラスの数) を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    inputs: dict
        ML-EDA の model_inputs の値

    Returns
    ----------
    width: int
        クラスの数
    """
    width = int(inputs["outputs"])

    return width


def target_state(
    dataset: Dataset, y_train: torch.Tensor, width: int
) -> dict:
    """
    学習用の分割の正解から, 部品が使う値を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前)
    y_train: torch.Tensor
        学習用の分割のクラスの番号
    width: int
        モデルの出力の大きさ (クラスの数)

    Returns
    ----------
    state: dict
        クラスの数 (width), クラスの名前 (classes), 学習用の最頻値 (mode)
        と割合 (share)
    """
    # 学習しない相手の答えは ML-Inference が学習用の分割だけから決めた値
    found = class_rivals(y_train.numpy(), width)
    state = {
        "width": width, "classes": list(dataset.info.get("classes") or []),
        "mode": found["mode"], "share": found["share"],
    }

    return state


def train_target(y: torch.Tensor, state: dict) -> tuple:
    """
    正解を, 学習の loss に渡す形にする関数

    Parameters
    ----------
    y: torch.Tensor
        クラスの番号
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    targets: tuple
        クラスの番号のまま 1 つ
    """
    targets = (y,)

    return targets


def forward(
    model: nn.Module, x: torch.Tensor, targets: tuple, state: dict
) -> torch.Tensor:
    """
    学習の 1 バッチで, モデルを呼ぶ関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    x: torch.Tensor
        データセットの配列のバッチ
    targets: tuple
        train_target の正解 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    output: torch.Tensor
        (件数, クラスの数) の logits
    """
    output = feed(model, x)

    return output


def predict(model: nn.Module, x: torch.Tensor, state: dict) -> torch.Tensor:
    """
    予測のときに, モデルを呼ぶ関数

    Parameters
    ----------
    model: nn.Module
        モデル (評価の状態)
    x: torch.Tensor
        データセットの配列のバッチ
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    output: torch.Tensor
        (件数, クラスの数) の logits
    """
    output = feed(model, x)

    return output


def batch_values(output: torch.Tensor, targets: tuple, state: dict) -> dict:
    """
    1 バッチ分の loss と記録する指標を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, クラスの数)
    targets: tuple
        クラスの番号 1 つ
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    outputs: dict
        交差エントロピー (loss) と accuracy
    """
    # クラスの番号との交差エントロピー
    y = targets[0]
    ce = nn.CrossEntropyLoss()
    loss = ce(output, y)
    accuracy = (output.argmax(dim=1) == y).float().mean()
    outputs = {"loss": loss, "accuracy": accuracy}

    return outputs


def decode(output: torch.Tensor, state: dict) -> torch.Tensor:
    """
    モデルの出力を, 1 件ごとの数に渡す予測にする関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, クラスの数)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    prediction: torch.Tensor
        CPU に置いた logits (softmax を付けない値)
    """
    prediction = output.cpu()

    return prediction


def join_predictions(parts: list, state: dict) -> torch.Tensor:
    """
    バッチごとの予測を, 分割の予測につなぐ関数

    Parameters
    ----------
    parts: list
        バッチごとの予測
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    prediction: torch.Tensor
        件の順につないだ logits
    """
    prediction = torch.cat(parts)

    return prediction


def item_values(
    prediction: torch.Tensor, target: torch.Tensor, metric: str, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    予測と正解から, 指標の 1 件ごとの分子と分母を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        logits (件数, クラスの数)
    target: torch.Tensor
        正解のクラスの番号
    metric: str
        指標 (accuracy か loss)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        (件数, 1) の分子 (ML-Inference の item_scores) と, 全て 1 の分母
    """
    # 正解の列は 1 つなので, 列の軸を足した形
    scores = item_scores(metric, prediction.double().numpy(),
                         target.numpy(), "logits")
    numerators = scores.reshape(-1, 1)
    values = (numerators, np.ones_like(numerators))

    return values


def metric_value(
    numerators: np.ndarray, denominators: np.ndarray, metric: str
) -> float:
    """
    1 件ごとの分子と分母から, 指標の値を求める関数

    Parameters
    ----------
    numerators: np.ndarray
        1 件ごとの分子
    denominators: np.ndarray
        1 件ごとの分母 (全て 1)
    metric: str
        指標 (accuracy か loss. どちらも件の平均)

    Returns
    ----------
    value: float
        分子の和 / 分母の和 (件の平均)
    """
    value = float(numerators.sum() / denominators.sum())

    return value


def rivals(state: dict) -> list[dict]:
    """
    問題の設定で選んだ指標で比べる, 学習しない相手を返す関数

    Parameters
    ----------
    state: dict
        target_state の値

    Returns
    ----------
    found: list[dict]
        相手の名前 (name), 呼べるもの (caller), 比べる正解の列 (column.
        None は全ての列) の並び. cross-entropy loss は常に学習用の割合を
        返すモデル, accuracy は常に学習用の最頻値を返すモデル. 答えは
        logits の形 (割合の対数か, 最頻値だけが 1 の並び)
    """
    # cross-entropy loss: 学習用の割合の対数を logits として返す形 (学習用に
    # 無いクラスは小さい値で切った値)
    share = torch.as_tensor(state["share"], dtype=torch.float64)
    if TRIVIAL_METRIC == "loss":
        found = [{
            "name": f"常に学習用の割合{share_text(share, state['classes'])}"
                    "を返すモデル",
            "caller": ConstantCaller(share.clamp_min(SMALLEST_SHARE).log()),
            "column": None,
        }]
        return found

    # accuracy: 最頻値のクラスだけが 1 の並び
    found = [{
        "name": f"常に「{class_label(state['mode'], state['classes'])}」を"
                "返すモデル",
        "caller": ConstantCaller(one_hot(state["mode"], share.numel())),
        "column": None,
    }]

    return found


def one_hot(number: int, size: int) -> torch.Tensor:
    """
    1 つのクラスだけを 1 にした並びを作る関数

    Parameters
    ----------
    number: int
        クラスの番号
    size: int
        クラスの数

    Returns
    ----------
    answer: torch.Tensor
        (クラスの数,) の float64 の並び
    """
    answer = torch.zeros(size, dtype=torch.float64)
    answer[number] = 1.0

    return answer


def class_label(number: int, classes: list) -> Any:
    """
    クラスの番号を, 表に書くクラスの名前にする関数

    Parameters
    ----------
    number: int
        クラスの番号
    classes: list
        クラスの名前 (データセットの説明の classes)

    Returns
    ----------
    label: Any
        クラスの名前 (名前が無ければ番号)
    """
    label = classes[number] if number < len(classes) else number

    return label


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
            f"{class_label(index, classes)} {float(value):.1%}"
            for index, value in enumerate(share)
        ]
        text = f" ({'、'.join(parts)}) "

    return text


def row_extras(
    prediction: torch.Tensor, target: torch.Tensor, state: dict
) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        モデルの logits (件数, クラスの数)
    target: torch.Tensor
        正解のクラスの番号
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    extras: dict
        モデルが当てた行の数 (correct. 判定が accuracy の上限に使う)
    """
    extras = {"correct": int((prediction.argmax(dim=1) == target).sum())}

    return extras


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict
) -> list[dict]:
    """
    判定の表の, 指標の無い行 (最も手強い相手との判定に使う行) を作る関数

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (骨の ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid)
    state: dict
        target_state の値

    Returns
    ----------
    rows: list[dict]
        モデルと, 常に学習用の最頻値を返すモデルが当てた行の数の 1 行
    """
    # 当たりの数は accuracy の 1 件ごとの数の和
    hits, _ = count_items(caller, dataset, split, "accuracy", state)
    rival = ConstantCaller(one_hot(state["mode"], len(state["share"])))
    rival_hits, _ = count_items(rival, dataset, split, "accuracy", state)
    rows = [{
        "rows": int(hits.shape[0]), "correct": int(hits.sum()),
        "trivial_correct": int(rival_hits.sum()),
        "trivial_answer": class_label(state["mode"], state["classes"]),
    }]

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    2 クラスで当たりのクラスが分かるとき, 正解と答えの組ごとの行の数を,
    見逃しと空振りの表 (evaluations/outcomes_<分割>.json. 1 行) に書く関数

    答えは, 問題の損得から決めた境目 (THRESHOLD) があれば当たりのクラスの
    確率と境目で決め, 無ければ予測が最も大きいクラスにする

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ に書く)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        評価する分割 (test か valid)
    caller: Any
        モデルを呼ぶもの (骨の ModelCaller)
    state: dict
        target_state の値

    Returns
    ----------
    None
    """
    # 2 クラスで当たりのクラスがクラスにあり, 行がある場合だけ書き出し
    # (2 クラスなのに当たりのクラスが無ければ, 書かない理由を train.log に)
    _, y = dataset.tensors(split)
    names = class_names(state["classes"])
    if POSITIVE_CLASS is None or len(names) != 2 or y.shape[0] == 0:
        return
    if POSITIVE_CLASS not in names:
        experiment.logger.info(
            f"当たりのクラス {POSITIVE_CLASS} がクラス {names} に無いので, "
            "見逃しと空振りの表は書きません"
        )
        return
    number = names.index(POSITIVE_CLASS)

    # 答え (境目があれば, float32 の logits の softmax と境目で)
    output = caller.predictions(dataset, split)
    actual = y == number
    if THRESHOLD is None:
        chosen = output.argmax(dim=1) == number
        rule = "予測が最も大きいクラスを答えとした"
    else:
        positive = nn.Softmax(dim=1)(output)[:, number]
        chosen = positive >= THRESHOLD if THRESHOLD_INCLUSIVE else (
            positive > THRESHOLD
        )
        rule = (f"当たりのクラスの確率が {THRESHOLD:.1%} "
                f"{'以上' if THRESHOLD_INCLUSIVE else 'より大きい'}行を"
                "当たりのクラスと答えた (問題の損得から決めた境目)")

    # 正解と答えが当たりのクラスかの 4 つの組の数
    row = {
        "rows": int(y.shape[0]), "hit": int((actual & chosen).sum()),
        "miss": int((actual & ~chosen).sum()),
        "false_alarm": int((~actual & chosen).sum()),
        "pass": int((~actual & ~chosen).sum()), "positive": POSITIVE_CLASS,
        "threshold": THRESHOLD,
    }
    save_evaluation(
        experiment, f"outcomes_{split}", [row], split,
        description=f"{TRIVIAL_SPLITS[split]}の分割で、当たりのクラス "
        f"({POSITIVE_CLASS}) について、正解と答えの組み合わせごとに数えた"
        f"行の数。{rule}。hit は正解も答えも当たりのクラス、miss は正解だけ"
        "が当たりのクラス (見逃し)、false_alarm は答えだけが当たりのクラス "
        "(空振り)、pass はどちらも当たりのクラスでない行。threshold は答え"
        "を決めた確率の境目 (無ければ null)。"
    )


def class_names(classes: list) -> list[str]:
    """
    データセットのクラスを, 当たりのクラス (POSITIVE_CLASS) と比べる文字に
    する関数

    Parameters
    ----------
    classes: list
        データセットのクラス (番号の順)

    Returns
    ----------
    names: list[str]
        クラスの文字 (整数で表せる値 (1.0 など) は整数の形の文字)
    """
    names = [
        str(int(value)) if isinstance(value, float) and value.is_integer()
        else str(value) for value in classes
    ]

    return names


def check_output(
    output: torch.Tensor, x: torch.Tensor, spec: Path, cfg: Any,
    state: dict
) -> tuple[Optional[str], dict]:
    """
    1 バッチの確認で, モデルの出力の形が部品と合うかを確かめる関数

    Parameters
    ----------
    output: torch.Tensor
        1 バッチの predict の出力
    x: torch.Tensor
        そのバッチの入力 (使わない)
    spec: Path
        プロジェクトのモデルの定義 (使わない)
    cfg: Any
        config (使わない)
    state: dict
        target_state の値 (クラスの数)

    Returns
    ----------
    found: tuple[Optional[str], dict]
        合わなければ何をどう直すかの文 (合えば None) と, state に足す値
        (クラスでは空)
    """
    # 1 件の出力はクラスの数の長さのベクトル
    shape, width = tuple(output.shape), state["width"]
    problem = None
    if len(shape) != 2 or shape[1] != width:
        problem = (f"モデルの出力の形 {list(shape)} が, クラスの数 {width} "
                   "と合いません. README の「次にすること」の 2 で, 出力の"
                   "大きさをクラスの数にしてください")
    found: tuple[Optional[str], dict] = (problem, {})

    return found


def bundle_options(state: dict) -> dict:
    """
    推論パッケージを作るときの, 出力の形の引数を返す関数

    Parameters
    ----------
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    options: dict
        ML-Inference の make_bundle の form と target_scale
    """
    options = {"form": FORM, "target_scale": None}

    return options
'''

# 出力の部品: 値. 目的の値を標準化して学び, 元の単位で数える部品
VALUE_CODE = '''

# 出力の部品: 値 (目的の値を学習用の平均と標準偏差で標準化して学び, 元の
# 単位で数える部品)

# 推論パッケージの出力の形 (ML-Inference の FORM_NAMES)
FORM = $form

# 学習で記録する元の単位の誤差の名前 (mae は絶対誤差, mse は二乗誤差)
RECORDED = $recorded

# 判定の表の, 指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、モデルの絶対誤差が相手 (学習用の平均値、中央値、"
    "最頻値を常に返すモデル) より小さい行 (better_rows) と大きい行 "
    "(worse_rows) の数です。正解の列が複数なら、行ごとの列の平均の誤差で"
    "学習用の列ごとの平均値と比べます。"
)


def output_width(dataset: Dataset, inputs: dict) -> int:
    """
    モデルの出力の大きさ (正解の列の数) を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    inputs: dict
        ML-EDA の model_inputs の値

    Returns
    ----------
    width: int
        正解の列の数
    """
    width = int(inputs["outputs"])

    return width


def target_state(
    dataset: Dataset, y_train: torch.Tensor, width: int
) -> dict:
    """
    学習用の分割の正解から, 部品が使う値を求める関数

    Parameters
    ----------
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    y_train: torch.Tensor
        学習用の分割の目的の値 ((件数,) か (件数, 正解の列の数))
    width: int
        モデルの出力の大きさ (正解の列の数)

    Returns
    ----------
    state: dict
        正解の列の数 (width), 標準化の中心 (center) と幅 (scale. 正解の
        列が複数なら列ごとの tensor) と, 学習用の値 (y_train. (件数, 正解の
        列の数) の float64)
    """
    # 正解の列が複数なら列ごとに標準化
    state: dict = {
        "width": width,
        "y_train": y_train.reshape(y_train.shape[0], -1).double().numpy(),
    }
    if y_train.ndim == 2:
        state["center"] = y_train.mean(dim=0)
        state["scale"] = y_train.std(dim=0)
    else:
        state["center"] = y_train.mean().item()
        state["scale"] = y_train.std().item()

    return state


def train_target(y: torch.Tensor, state: dict) -> tuple:
    """
    正解を, 学習の loss に渡す形にする関数

    Parameters
    ----------
    y: torch.Tensor
        目的の値
    state: dict
        target_state の値

    Returns
    ----------
    targets: tuple
        学習用の平均と標準偏差で標準化した値 1 つ
    """
    targets = ((y - state["center"]) / state["scale"],)

    return targets


def forward(
    model: nn.Module, x: torch.Tensor, targets: tuple, state: dict
) -> torch.Tensor:
    """
    学習の 1 バッチで, モデルを呼ぶ関数

    Parameters
    ----------
    model: nn.Module
        学習するモデル
    x: torch.Tensor
        データセットの配列のバッチ
    targets: tuple
        train_target の正解 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    output: torch.Tensor
        モデルの出力 (標準化した値)
    """
    output = feed(model, x)

    return output


def predict(model: nn.Module, x: torch.Tensor, state: dict) -> torch.Tensor:
    """
    予測のときに, モデルを呼ぶ関数

    Parameters
    ----------
    model: nn.Module
        モデル (評価の状態)
    x: torch.Tensor
        データセットの配列のバッチ
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    output: torch.Tensor
        モデルの出力 (標準化した値)
    """
    output = feed(model, x)

    return output


def columns_of(output: torch.Tensor) -> torch.Tensor:
    """
    モデルの出力を, 件数を先頭にした正解の列の形にそろえる関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 ((件数,), (件数, 1) か (件数, 正解の列の数))

    Returns
    ----------
    columns: torch.Tensor
        正解の列が 1 つなら (件数,), 複数なら (件数, 正解の列の数). 件が
        1 つでも件数の軸を残す
    """
    columns = output.reshape(output.shape[0], -1)
    if columns.shape[1] == 1:
        columns = columns[:, 0]

    return columns


def batch_values(output: torch.Tensor, targets: tuple, state: dict) -> dict:
    """
    1 バッチ分の loss と記録する指標を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力
    targets: tuple
        標準化した目的の値 1 つ
    state: dict
        target_state の値

    Returns
    ----------
    outputs: dict
        二乗誤差 (loss) と, 元の単位の誤差 (RECORDED の名前. バッチの平均で
        書ける指標だけ. RMSE はエポック全体の二乗誤差から求める)
    """
    # 標準化した値で学び, 元の単位に直した誤差を記録
    y = targets[0]
    pred = columns_of(output)
    mse = nn.MSELoss()
    loss = mse(pred, y)
    scale = torch.as_tensor(state["scale"], device=pred.device)
    error = (pred - y) * scale
    value = error.abs().mean() if RECORDED == "mae" else (
        error.pow(2).mean()
    )
    outputs = {"loss": loss, RECORDED: value}

    return outputs


def decode(output: torch.Tensor, state: dict) -> torch.Tensor:
    """
    モデルの出力を, 1 件ごとの数に渡す予測にする関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (標準化した値)
    state: dict
        target_state の値

    Returns
    ----------
    prediction: torch.Tensor
        標準化を戻した元の単位の予測を CPU に置いたもの (データセットの
        目的変数の単位. 学習と同じ float32 で戻す)
    """
    # 列ごとの標準化の幅と中心は出力と同じ機器へ
    scale, center = state["scale"], state["center"]
    if isinstance(scale, torch.Tensor):
        scale, center = scale.to(output.device), center.to(output.device)
    prediction = (columns_of(output) * scale + center).cpu()

    return prediction


def join_predictions(parts: list, state: dict) -> torch.Tensor:
    """
    バッチごとの予測を, 分割の予測につなぐ関数

    Parameters
    ----------
    parts: list
        バッチごとの予測
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    prediction: torch.Tensor
        件の順につないだ予測
    """
    prediction = torch.cat(parts)

    return prediction


def item_values(
    prediction: torch.Tensor, target: torch.Tensor, metric: str, state: dict
) -> tuple[np.ndarray, np.ndarray]:
    """
    予測と正解から, 指標の 1 件ごとの分子と分母を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        元の単位の予測
    target: torch.Tensor
        目的の値 (prediction と同じ件数)
    metric: str
        指標 (mae か rmse)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    values: tuple[np.ndarray, np.ndarray]
        (件数, 正解の列の数) の分子 (ML-Inference の item_scores. mae は
        絶対誤差, rmse は二乗誤差) と, 全て 1 の分母
    """
    # 1 列も (件数, 1) の形に
    count = target.shape[0]
    numerators = item_scores(
        metric, prediction.reshape(count, -1).double().numpy(),
        target.reshape(count, -1).double().numpy()
    )
    values = (numerators, np.ones_like(numerators))

    return values


def metric_value(
    numerators: np.ndarray, denominators: np.ndarray, metric: str
) -> float:
    """
    1 件ごとの分子と分母から, 指標の値を求める関数

    Parameters
    ----------
    numerators: np.ndarray
        1 件ごとの分子 (絶対誤差か二乗誤差)
    denominators: np.ndarray
        1 件ごとの分母 (全て 1)
    metric: str
        指標 (mae か rmse)

    Returns
    ----------
    value: float
        件の平均 (RMSE は二乗誤差の平均の平方根)
    """
    mean = float(numerators.sum() / denominators.sum())
    value = mean ** 0.5 if metric == "rmse" else mean

    return value


def rivals(state: dict) -> list[dict]:
    """
    問題の設定で選んだ指標で比べる, 学習しない相手を返す関数

    Parameters
    ----------
    state: dict
        target_state の値

    Returns
    ----------
    found: list[dict]
        相手の名前 (name), 呼べるもの (caller), 比べる正解の列 (column),
        返す値 (answer) の並び. 正解の列ごとに, 学習用の平均値, 中央値,
        最頻値 (学習用の 1 割以上を占める場合) を常に返すモデル
        (ML-Inference の value_rivals. 同じ値の相手は 1 つ)
    """
    # 平均値の相手は標準化の中心と同じ値
    known = state["y_train"]
    centers = torch.as_tensor(state["center"],
                              dtype=torch.float64).reshape(-1)
    labels = {"mean": "平均値", "median": "中央値", "mode": "最頻値"}
    found = []
    for index in range(known.shape[1]):
        for kind, answer in value_rivals(known[:, index],
                                         float(centers[index])):
            filled = torch.full((known.shape[1],), answer,
                                dtype=torch.float64)
            found.append({
                "name": f"常に{labels[kind]} ({answer:.4g}) を返すモデル",
                "caller": ConstantCaller(filled), "column": index,
                "answer": answer,
            })

    return found


def row_extras(
    prediction: torch.Tensor, target: torch.Tensor, state: dict
) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        モデルの予測 (使わない)
    target: torch.Tensor
        目的の値 (使わない)
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    extras: dict
        空 (値には添える値が無い)
    """
    extras: dict = {}

    return extras


def plain_rows(
    caller: Any, dataset: Dataset, split: str, state: dict
) -> list[dict]:
    """
    判定の表の, 指標の無い行 (最も手強い相手との判定に使う行) を作る関数

    Parameters
    ----------
    caller: Any
        モデルを呼ぶもの (骨の ModelCaller)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        判定に使う分割 (test か valid)
    state: dict
        target_state の値

    Returns
    ----------
    rows: list[dict]
        モデルの絶対誤差が相手より小さい行 (better_rows) と大きい行
        (worse_rows) の数. 1 列なら学習用の平均値, 中央値, 最頻値の相手
        ごとに 1 行, 複数の列なら列ごとの平均値の相手の 1 行
    """
    # 絶対誤差は float64 の 1 件ごとの数 (指標のある行と同じ数え方)
    error, _ = count_items(caller, dataset, split, "mae", state)
    rows = []
    if error.shape[1] > 1:
        # 正解の列が複数なら, 行ごとの列の平均の誤差での比べ
        means = torch.as_tensor(state["center"], dtype=torch.float64)
        rival, _ = count_items(ConstantCaller(means), dataset, split, "mae",
                               state)
        answer = ", ".join(f"{value:.4g}" for value in means.tolist())
        model, trivial = error.mean(axis=1), rival.mean(axis=1)
        rows.append({
            "rows": int(model.shape[0]),
            "better_rows": int((model < trivial).sum()),
            "worse_rows": int((model > trivial).sum()),
            "trivial_answer": answer,
            "trivial_name": f"常に列ごとの平均値 ({answer}) を返すモデル",
        })
        return rows
    for item in rivals(state):
        rival, _ = count_items(item["caller"], dataset, split, "mae", state)
        rows.append({
            "rows": int(error.shape[0]),
            "better_rows": int((error[:, 0] < rival[:, 0]).sum()),
            "worse_rows": int((error[:, 0] > rival[:, 0]).sum()),
            "trivial_answer": item["answer"], "trivial_name": item["name"],
        })

    return rows


def save_tables(
    experiment: Experiment, dataset: Dataset, split: str, caller: Any,
    state: dict
) -> None:
    """
    正解の列ごとに, モデルの元の単位の MAE と, 学習用の平均値を常に返す
    モデルの MAE を, 列ごとのずれの表 (evaluations/target_errors_<分割>
    .json. 1 行が 1 つの正解の列) に書く関数

    Parameters
    ----------
    experiment: Experiment
        実験 (evaluations/ に書く)
    dataset: Dataset
        ML-EDA のデータセット
    split: str
        評価する分割 (test か valid)
    caller: Any
        モデルを呼ぶもの (骨の ModelCaller)
    state: dict
        target_state の値

    Returns
    ----------
    None
    """
    # 行が無ければ書かずに終了 (平均を求められないため)
    error, _ = count_items(caller, dataset, split, "mae", state)
    if error.shape[0] == 0:
        return

    # 絶対誤差の 1 件ごとの数の, 列ごとの平均
    means = torch.as_tensor(state["center"], dtype=torch.float64).reshape(-1)
    trivial, _ = count_items(ConstantCaller(means), dataset, split, "mae",
                             state)
    rows = [
        {"column": name, "mae": float(error[:, index].mean()),
         "trivial_mae": float(trivial[:, index].mean()),
         "rows": int(error.shape[0])}
        for index, name in enumerate(column_names(dataset, error.shape[1]))
    ]
    save_evaluation(
        experiment, f"target_errors_{split}", rows, split,
        better={"mae": "lower", "trivial_mae": "lower"},
        description=f"{TRIVIAL_SPLITS[split]}の分割で、モデルの MAE"
        " (mae) を正解の列ごとに元の単位で数えた値。学習用の平均値を常に"
        "返すモデルの MAE (trivial_mae) と並べる。1 行が 1 つの正解の"
        "列。"
    )


def check_output(
    output: torch.Tensor, x: torch.Tensor, spec: Path, cfg: Any,
    state: dict
) -> tuple[Optional[str], dict]:
    """
    1 バッチの確認で, モデルの出力の形が部品と合うかを確かめる関数

    Parameters
    ----------
    output: torch.Tensor
        1 バッチの predict の出力
    x: torch.Tensor
        そのバッチの入力 (使わない)
    spec: Path
        プロジェクトのモデルの定義 (使わない)
    cfg: Any
        config (使わない)
    state: dict
        target_state の値 (正解の列の数)

    Returns
    ----------
    found: tuple[Optional[str], dict]
        合わなければ何をどう直すかの文 (合えば None) と, state に足す値
        (値では空)
    """
    # 1 件の出力は正解の列の数の長さのベクトル (1 列なら (件数,) も可)
    shape, width = tuple(output.shape), state["width"]
    fits = shape[1:] == (width,) or (width == 1 and len(shape) == 1)
    problem = None
    if not fits:
        problem = (f"モデルの出力の形 {list(shape)} が, 正解の列の数 "
                   f"{width} と合いません. README の「次にすること」の 2 で,"
                   " 出力の大きさを正解の列の数にしてください")
    found: tuple[Optional[str], dict] = (problem, {})

    return found


def bundle_options(state: dict) -> dict:
    """
    推論パッケージを作るときの, 出力の形の引数を返す関数

    Parameters
    ----------
    state: dict
        target_state の値

    Returns
    ----------
    options: dict
        ML-Inference の make_bundle の form と target_scale (標準化の中心
        と幅. 正解の列が複数なら列ごとの並び)
    """
    center, scale = state["center"], state["scale"]
    if isinstance(center, torch.Tensor):
        center, scale = center.tolist(), scale.tolist()
    options = {"form": FORM,
               "target_scale": {"center": center, "scale": scale}}

    return options
'''

# 作り方の部品: 一から学ぶ
SCRATCH_CODE = '''

# 作り方の部品: 一から学ぶ (モデルの定義の全てのパラメータを初めから学ぶ部品)
METHOD_LABEL = $label


def check_method(spec: Path, path: Path, cfg: Any) -> Optional[str]:
    """
    出力先を作る前に, 作り方に合う定義かを確かめる関数

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義 (使わない)
    path: Path
        データセットの場所 (使わない)
    cfg: Any
        config (使わない)

    Returns
    ----------
    problem: Optional[str]
        止める文 (一から学ぶので, 確かめることが無く None)
    """
    problem = None

    return problem


def apply_method(
    model: nn.Module, spec: Path, base_dir: Optional[Path], cfg: Any,
    experiment: Experiment, dataset: Dataset, state: dict
) -> list[dict]:
    """
    作り方に合わせて, 学習するパラメータの範囲と初期値を決める関数

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    spec: Path
        実験にコピーしたモデルの定義 (使わない)
    base_dir: Optional[Path]
        定義の中の相対の参照の起点 (コピーなら元の定義のディレクトリ.
        None なら定義のディレクトリ. 使わない)
    cfg: Any
        config (使わない)
    experiment: Experiment
        実験 (train.log に書く)
    dataset: Dataset
        ML-EDA のデータセット (使わない)
    state: dict
        出力の部品の target_state の値 (使わない)

    Returns
    ----------
    added: list[dict]
        判定の表に足す相手 (一から学ぶので空). 相手を足す部品は数えた値
        (骨の count_items の値) を返し, ModelCaller を持ち越さない (分割
        ごとの予測を控えるので, 学習の後に使うと古い予測を返すため)
    """
    # 全てのパラメータを, 組み立てたときの初期値から学習
    count = sum(value.numel() for value in model.parameters()
                if value.requires_grad)
    experiment.logger.info(
        f"作り方: {METHOD_LABEL}. 学習するパラメータ {count:,} 個"
    )
    added: list[dict] = []

    return added
'''

# 作り方の部品: 既製の重みを元に学ぶ. 今の雛形の作り方の関数 (skeleton.py の
# BASED_STEP) に続けて書く, 決まった口と微調整の前のモデルを数える関数
BASED_PORTS = '''

# 作り方の部品: 既製の重みを元に学ぶ (今の雛形と同じ関数で学習する範囲を
# 決め, 微調整の前のモデルを比べる相手にする部品)

# コミットのハッシュの長さと字 (バージョンの比べ方)
COMMIT_LENGTH = 40
COMMIT_LETTERS = "0123456789abcdef"

# 相手の名前に添える, 読んだ重みの名前とノードの組の数の上限
SHOWN_NODES = 3

# check_method で見つけた, 止めずに train.log に残す文 (実験を始める前なので,
# apply_method で書く)
METHOD_NOTES: list[str] = []


def check_method(spec: Path, path: Path, cfg: Any) -> Optional[str]:
    """
    出力先を作る前に, 既製の重みを読むノードがあるかと, データセットの
    既製のモデルの手順が定義と合うかを確かめる関数

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義
    path: Path
        データセットの場所
    cfg: Any
        config (使わない)

    Returns
    ----------
    problem: Optional[str]
        止める文 (合えば None. バージョンを比べられないときの文は METHOD_NOTES に
        足して, 止めない)
    """
    # 既製の重みを読むノード (無ければ作り方に合わない)
    based = based_nodes(spec)
    if not based:
        problem: Optional[str] = (
            f"{spec} に既製の重みを読むノードがありません. 作り方が"
            f"「{METHOD_LABEL}」なので, 既製の重みを使わないなら, 問題の"
            "設定の段階で作り方を「一から学習」に変えてください. 使うなら, "
            "モデルの作成・選定の段階で既製の重みを読むノードを定義に置いて"
            "ください"
        )
        return problem

    # データセットの既製のモデルの手順と, 入力に線でつながるノードの比べ
    METHOD_NOTES.clear()
    problem = None
    for index, item in enumerate(model_inputs(path)["inputs"]):
        if item.get("tokenizer"):
            problem = problem or tokenizer_problem(spec, index,
                                                   item["tokenizer"], based)
    for note in METHOD_NOTES:
        print(note)

    return problem


def linked_nodes(nodes: dict, source: str) -> list[str]:
    """
    定義の入力に線でつながるノードの名前を返す関数

    Parameters
    ----------
    nodes: dict
        定義のノード
    source: str
        定義の入力の名前

    Returns
    ----------
    names: list[str]
        入力 (文字, 並び, ポートごとの辞書のどれか) のどれかがその入力を
        指すノードの名前 (定義に書いた順)
    """
    names = []
    for name, node in nodes.items():
        refs = node.get("inputs") or []
        if isinstance(refs, str):
            refs = [refs]
        elif isinstance(refs, dict):
            refs = list(refs.values())
        if any(str(ref).split(":")[0] == source for ref in refs):
            names.append(name)

    return names


def is_commit(revision: Any) -> bool:
    """
    バージョンがコミットのハッシュかを返す関数

    Parameters
    ----------
    revision: Any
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


def tokenizer_problem(
    spec: Path, index: int, tokenizer: dict, based: list[str]
) -> Optional[str]:
    """
    データセットの pretrained_tokenizer の名前とバージョンを, その入力に線でつながる
    既製の重みを読むノードの model_name と revision と比べる関数

    Parameters
    ----------
    spec: Path
        プロジェクトのモデルの定義
    index: int
        データセットの入力の順の番号 (定義の入力の同じ順の名前と組にする)
    tokenizer: dict
        ML-EDA の model_inputs の入力の tokenizer (model と revision)
    based: list[str]
        既製の重みを読むノードの名前

    Returns
    ----------
    problem: Optional[str]
        名前が違うか, どちらもハッシュのバージョンが違えば止める文 (無ければ None.
        バージョンを比べられなければ METHOD_NOTES に文を足す)
    """
    # 比べる相手は, 同じ順の定義の入力に線でつながり model_name を持つノード
    definition = load_spec(spec)
    sources = [str(name) for name in definition.get("inputs") or {}]
    nodes = definition.get("nodes") or {}
    model = str(tokenizer.get("model") or "")
    revision = tokenizer.get("revision")
    problem = None
    if index >= len(sources):
        return problem
    for name in linked_nodes(nodes, sources[index]):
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
                f"データセットのレシピの pretrained_tokenizer のモデル "
                f"{model} と, 定義のノード {name} の model_name "
                f"{node_model} が違います. 文を番号にした tokenizer と既製の"
                "重みをそろえるために, データの分析の段階でレシピの model を"
                f" {node_model} にして書き出し直すか, モデルの作成・選定の"
                f"段階でノード {name} の model_name を {model} にしてください"
            )
            return problem

        # バージョンはどちらもハッシュなら比べ, そうでなければ固定を勧める文
        if is_commit(revision) and is_commit(node_revision):
            if str(revision) != str(node_revision):
                problem = (
                    f"データセットのレシピの pretrained_tokenizer のバージョン "
                    f"{revision} と, 定義のノード {name} の revision "
                    f"{node_revision} が違います. どちらかを直して, 同じバージョンに"
                    "してください"
                )
                return problem
            continue
        place = (" (保存したディレクトリ)" if Path(model).expanduser().is_dir()
                 else "")
        METHOD_NOTES.append(
            f"データセットのレシピの pretrained_tokenizer のバージョン ({revision}) "
            f"と, 定義のノード {name} の revision ({node_revision}) が同じか"
            f"を確かめられません{place}. どちらもコミットのハッシュに固定する"
            "ことを勧めます"
        )

    return problem


def apply_method(
    model: nn.Module, spec: Path, base_dir: Optional[Path], cfg: Any,
    experiment: Experiment, dataset: Dataset, state: dict
) -> list[dict]:
    """
    作り方に合わせて学習するパラメータを決めてから, 微調整の前のモデルを
    数える関数

    Parameters
    ----------
    model: nn.Module
        組み立てて既製の重みを読んだモデル
    spec: Path
        実験にコピーしたモデルの定義
    base_dir: Optional[Path]
        定義の中の相対の参照の起点 (使わない. 重みは組み立てで読んである)
    cfg: Any
        config (学習する名前の接頭辞 model.trainable と, 数える件数)
    experiment: Experiment
        実験 (train.log に書く. 数える機器)
    dataset: Dataset
        ML-EDA のデータセット
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    added: list[dict]
        判定の表に足す相手. 微調整の前のモデルを相手にできれば, その名前
        (name), 骨の count_items で数えた値 (values), 全ての正解の列
        (column は None) の 1 つ. できなければ空
    """
    # 出力先を作る前に見つけた文
    for note in METHOD_NOTES:
        experiment.logger.warning(note)

    # 作り方に合わせて学習するパラメータを決める (当たらない名前があるか,
    # 学習するものが無ければ, 数える前に止まる)
    based = based_nodes(spec)
    result = set_trainable(model, based,
                           list(cfg.model.get("trainable") or []))
    if result["unmatched"]:
        print("config の model.trainable の名前に当たるパラメータがありま"
              "せん: " + ", ".join(result["unmatched"]))
        raise SystemExit(1)
    if not result["trainable"]:
        print("学習するパラメータがありません. 頭だけ学習するなら, 既製の重み"
              "を読むノードの後ろに頭 (nn.Linear など) を置いてください")
        raise SystemExit(1)
    experiment.logger.info(
        f"作り方: {METHOD_LABEL}. 既製の重みを読むノード: "
        f"{', '.join(based)}. 学習するパラメータ {result['trainable']:,} 個, "
        f"止めたパラメータ {result['frozen']:,} 個"
        + (f". 学習する所: {', '.join(result['opened'])}"
           if result["opened"] else "")
    )

    # 学習を始める前に, 微調整の前のモデルを数える
    added = before_rival(model, spec, based, cfg, experiment, dataset, state)

    return added


def before_rival(
    model: nn.Module, spec: Path, based: list[str], cfg: Any,
    experiment: Experiment, dataset: Dataset, state: dict
) -> list[dict]:
    """
    微調整の前のモデルを, 判定の表と同じ分割で骨の数える入口で数え, 比べる
    相手にする関数

    Parameters
    ----------
    model: nn.Module
        既製の重みを読み, 学習を始める前のモデル
    spec: Path
        実験にコピーしたモデルの定義
    based: list[str]
        既製の重みを読むノードの名前
    cfg: Any
        config (数えるときに 1 度に渡す件数)
    experiment: Experiment
        実験 (相手にしない理由を train.log に書く. 数える機器)
    dataset: Dataset
        ML-EDA のデータセット
    state: dict
        出力の部品の target_state の値

    Returns
    ----------
    added: list[dict]
        相手 (name, values, column) の 1 つ. 相手にしなければ空
    """
    # 相手にしない場合は理由を 1 行
    added: list[dict] = []
    reason = rival_reason(model, spec, based, dataset)
    if reason is not None:
        experiment.logger.info(
            f"微調整の前の既製のモデルとは比べません: {reason}"
        )
        return added

    # 数えた値だけを渡す (ModelCaller は分割ごとの予測を控えるので持ち越さ
    # ない)
    caller = ModelCaller(model, state, experiment.device,
                         cfg.data.batch_size)
    values = count_items(caller, dataset, verdict_split(dataset),
                         TRIVIAL_METRIC, state)
    names = weights_names(spec, based)
    added = [{"name": f"微調整の前の既製のモデル ({names})",
              "values": values, "column": None}]
    experiment.logger.info(
        f"微調整の前の既製のモデル ({names}) を比べる相手にします"
    )

    return added


def rival_reason(
    model: nn.Module, spec: Path, based: list[str], dataset: Dataset
) -> Optional[str]:
    """
    微調整の前のモデルを相手にしない理由を返す関数

    微調整の前の出力が正解と対応しない次の 3 つの場合に理由を返す. 既製の
    重みを読むノードの外にパラメータがある (新しい頭を置いた分類など),
    読むときに作り直した層がある, 分類で既製のモデルのラベルとデータセットの
    クラスの対応が取れない

    Parameters
    ----------
    model: nn.Module
        既製の重みを読んだモデル
    spec: Path
        実験にコピーしたモデルの定義
    based: list[str]
        既製の重みを読むノードの名前
    dataset: Dataset
        ML-EDA のデータセット (クラスの名前)

    Returns
    ----------
    reason: Optional[str]
        相手にしない理由 (相手にするなら None)
    """
    # 既製の重みを読むノードの外のパラメータ (ノードの名前で示す)
    inside = tuple(f"nodes.{name}." for name in based)
    outside = list(dict.fromkeys(
        key.split(".")[1] if key.startswith("nodes.") else key
        for key, _ in model.named_parameters() if not key.startswith(inside)
    ))
    if outside:
        reason: Optional[str] = (
            f"既製の重みを読むノード ({', '.join(based)}) の外にパラメータを"
            f"持つノード ({', '.join(outside)}) があり, 微調整の前の出力が"
            "正解と対応しないため"
        )
        return reason

    # 読むときに作り直したパラメータ (読んだ重みに無いか, 形が違う. 読み
    # 込みの情報を読めなければ分からない)
    nodes = load_spec(spec).get("nodes") or {}
    counts = rebuilt_counts(model, nodes, based)
    unknown = [f"{name}: {cause}" for name, _, _, cause in counts
               if cause is not None]
    if unknown:
        reason = ("読むときに作り直した層があるかが分からないため ("
                  f"{', '.join(unknown)})")
        return reason
    rebuilt = [
        f"{name} (読んだ重みに無いパラメータ {missing} 個, 形が違う"
        f"パラメータ {mismatched} 個)"
        for name, missing, mismatched, _ in counts if missing or mismatched
    ]
    if rebuilt:
        reason = (f"既製の重みを読むときに作り直したパラメータがあり "
                  f"({', '.join(rebuilt)}), 微調整の前の出力が正解と対応"
                  "しないため")
        return reason

    # 既製のモデルのラベルとデータセットのクラスの, 名前と順の比べ
    reason = None
    classes = [
        str(int(value)) if isinstance(value, float) and value.is_integer()
        else str(value) for value in dataset.info.get("classes") or []
    ]
    if not classes:
        return reason
    labels = model_labels(model, nodes, based)
    if labels is None:
        reason = ("既製のモデルのラベル (id2label) が分からず, データセットの"
                  "クラスとの対応が取れないため")
    elif labels != classes:
        reason = (f"既製のモデルのラベル {labels} が, データセットのクラス "
                  f"{classes} と同じ順で同じでなく, 対応が取れないため")

    return reason


def rebuilt_counts(
    model: nn.Module, nodes: dict, based: list[str]
) -> list[tuple[str, Optional[int], Optional[int], Optional[str]]]:
    """
    既製の重みを読むノードごとに, 読むときに作り直したパラメータの数を返す
    関数

    外部の重みは ML-ModelControl の読み込みの報告 (weights_report の new と
    mismatched) で, transformers の部品は手元の重みのファイルの見出しと
    組み立てたモデルの比べで数える. どちらでもない部品 (tv.Model と
    timm.Model の引数で読む重みなど) は分からないとする

    Parameters
    ----------
    model: nn.Module
        既製の重みを読んだモデル
    nodes: dict
        定義のノード
    based: list[str]
        既製の重みを読むノードの名前

    Returns
    ----------
    counts: list[tuple[str, Optional[int], Optional[int], Optional[str]]]
        ノードの名前, 読んだ重みに無かったパラメータの数, 形が合わず作り
        直したパラメータの数, 分からない理由 (分かれば None. 分からなければ
        数は None)
    """
    # 外部の重みの報告 (ノードの名前ごと)
    reports = {str(item["node"]): item
               for item in getattr(model, "weights_report", [])}
    counts: list[
        tuple[str, Optional[int], Optional[int], Optional[str]]
    ] = []
    for name in based:
        node = nodes.get(name) or {}
        if name in reports:
            counts.append((name, int(reports[name]["new"]),
                           int(reports[name]["mismatched"]), None))
        elif str(node.get("unit", "")).startswith("hf."):
            module = model.get_submodule(f"nodes.{name}")
            counts.append((name, *header_counts(module,
                                                node.get("params") or {})))
        else:
            counts.append((name, None, None,
                           "この部品は読み込みの情報を残さない"))

    return counts


def weights_files(params: dict) -> Optional[list[Path]]:
    """
    transformers の部品が読んだ safetensors の重みのファイルを, 手元から
    探す関数 (ネットワークは使わない)

    Parameters
    ----------
    params: dict
        ノードの引数 (model_name, revision)

    Returns
    ----------
    files: Optional[list[Path]]
        保存したディレクトリか, 組み立てで手元に置いた Hugging Face の
        キャッシュの model.safetensors (分けて保存したものは目次が指す
        全てのファイル). 見つからなければ None
    """
    name = str(params["model_name"])
    revision = str(params.get("revision") or "main")
    local = Path(name).expanduser()

    # 1 つのファイルか, 分けて保存したときの目次
    for file in ("model.safetensors", "model.safetensors.index.json"):
        if local.is_dir():
            found: Optional[Path] = local / file
        else:
            found = cached_file(name, file, revision)
        if found is None or not found.is_file():
            continue
        if file == "model.safetensors":
            files: Optional[list[Path]] = [found]
            return files
        index = loads(found.read_text(encoding="utf-8"))
        files = [found.parent / shard
                 for shard in sorted(set(index["weight_map"].values()))]
        return files
    files = None

    return files


def cached_file(name: str, file: str, revision: str) -> Optional[Path]:
    """
    Hugging Face のキャッシュから, 組み立てで手元に置いたファイルを探す関数
    (ネットワークは使わない)

    Parameters
    ----------
    name: str
        モデルの名前 (保存場所の名前)
    file: str
        ファイルの名前
    revision: str
        バージョン

    Returns
    ----------
    found: Optional[Path]
        キャッシュの中のファイル (無いか, 保存場所の名前の形でなければ
        None)
    """
    # 保存場所の名前の形でない名前 (消えたディレクトリなど) は無いとする
    found = None
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(name, file, revision=revision)
    except (ImportError, ValueError):
        return found
    if isinstance(cached, str):
        found = Path(cached)

    return found


def header_shapes(files: list[Path]) -> Optional[dict]:
    """
    safetensors のファイルの見出しだけを読み, 重みのキーと形を返す関数
    (重みの値は読まない)

    Parameters
    ----------
    files: list[Path]
        safetensors のファイル

    Returns
    ----------
    shapes: Optional[dict]
        重みのキーから形の並びへの辞書. 読めないファイルがあれば None
    """
    found: dict = {}
    for file in files:
        # 先頭の 8 バイトが見出しの長さ, 続く JSON が見出し
        try:
            with open(file, "rb") as stream:
                size = int.from_bytes(stream.read(8), "little")
                header = loads(stream.read(size))
        except (OSError, ValueError):
            shapes: Optional[dict] = None
            return shapes
        found.update({key: list(value["shape"])
                      for key, value in header.items()
                      if key != "__metadata__"})
    shapes = found

    return shapes


def header_counts(
    module: nn.Module, params: dict
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """
    transformers の部品が読んだ重みのファイルの見出しと, 組み立てたモデルの
    パラメータを比べ, 読んだ重みに無いキーと形の違うキーの数を返す関数

    組み立てたモデルは transformers の読み込みの情報を残さないので, 重みを
    読み直さずに見出しのキーと形だけで比べる. 見出しのキーは, transformers
    が読むときと同じ付け替え (古い名前, 本体の前に付く名前) でモデルのキーに
    そろえる. 付け替えた後の同じ名前に見出しのキーが 2 つ以上集まるキー
    (複数の重みを 1 つにまとめて読むキー) は形を比べない. 同じ重みを共有
    するキーは, 共有の相手が読めていれば足りないとしない

    Parameters
    ----------
    module: nn.Module
        ML-ModelControl の transformers の部品 (model に transformers の
        モデル)
    params: dict
        ノードの引数 (model_name, revision)

    Returns
    ----------
    counts: tuple[Optional[int], Optional[int], Optional[str]]
        読んだ重みに無いキーと形の違うキーの数と, 分からない理由 (分かれば
        None. 分からなければ数は None)
    """
    # 手元の safetensors の見出し
    files = weights_files(params)
    shapes = header_shapes(files) if files else None
    if shapes is None:
        counts: tuple[Optional[int], Optional[int], Optional[str]] = (
            None, None, "手元に safetensors の重みのファイルが無いか読めない"
        )
        return counts

    # transformers の内部の付け替えに頼るので, 呼び方や戻り値の形が違えば
    # どの例外でも分からないとする
    try:
        missing, mismatched = compared_keys(module.model, shapes)
    except Exception:
        counts = (None, None, "この transformers では比べられない")
        return counts
    counts = (missing, mismatched, None)

    return counts


def compared_keys(inner: Any, shapes: dict) -> tuple[int, int]:
    """
    見出しのキーを transformers の付け替えでモデルのキーにそろえ, 足りない
    キーと形の違うキーを数える関数

    Parameters
    ----------
    inner: Any
        transformers のモデル
    shapes: dict
        見出しの重みのキーから形の並びへの辞書

    Returns
    ----------
    counts: tuple[int, int]
        読んだ重みに無いキーと形の違うキーの数
    """
    # transformers が読むときと同じ付け替えの決まり
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import (
        WeightConverter, WeightRenaming, rename_source_key
    )

    state = inner.state_dict()
    mapping = get_model_conversion_mapping(inner)
    renamings = [item for item in mapping if isinstance(item, WeightRenaming)]
    converters = [item for item in mapping
                  if isinstance(item, WeightConverter)]

    # 付け替えた名前ごとの見出しの形 (2 つ以上集まる名前は形を比べない)
    gathered: dict = {}
    for key, shape in shapes.items():
        renamed = rename_source_key(key, renamings, converters,
                                    inner.base_model_prefix, state)[0]
        gathered.setdefault(renamed, []).append(shape)
    found = {key: values[0] if len(values) == 1 else None
             for key, values in gathered.items()}

    # 足りないキー (共有の相手が読めたものを除く) と形の違うキー
    loaded = {state[key].data_ptr() for key in state if key in found}
    missing = [key for key in state
               if key not in found and state[key].data_ptr() not in loaded]
    mismatched = [key for key in state if found.get(key) is not None
                  and list(state[key].shape) != found[key]]
    counts = (len(missing), len(mismatched))

    return counts


def model_labels(
    model: nn.Module, nodes: dict, based: list[str]
) -> Optional[list[str]]:
    """
    既製の重みを読む分類のノードの, 出力の番号の順のラベルを返す関数

    Parameters
    ----------
    model: nn.Module
        既製の重みを読んだモデル
    nodes: dict
        定義のノード
    based: list[str]
        既製の重みを読むノードの名前

    Returns
    ----------
    labels: Optional[list[str]]
        transformers の分類の部品 (部品の名前が Classification で終わる) の
        設定の id2label の, 番号の順の名前. そのノードが無ければ None
    """
    labels = None
    for name in based:
        unit = str((nodes.get(name) or {}).get("unit", ""))
        if unit.startswith("hf.") and unit.endswith("Classification"):
            inner: Any = model.get_submodule(f"nodes.{name}").model
            names = inner.config.id2label
            labels = [str(names[number]) for number in sorted(names)]
            return labels

    return labels


def weights_names(spec: Path, based: list[str]) -> str:
    """
    相手の名前に添える, 既製の重みを読むノードと読んだ重みの名前を作る関数

    Parameters
    ----------
    spec: Path
        モデルの定義
    based: list[str]
        既製の重みを読むノードの名前

    Returns
    ----------
    text: str
        「ノード: 重みの名前」を「, 」でつないだ文字 (SHOWN_NODES まで).
        重みの名前は, 外部の重みは保存場所かファイル, 引数で読む重みは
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
'''


def class_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「クラス」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (当たりのクラス)
    stages: dict
        受け渡し (推論の意思決定から確率の境目)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード
    """
    # 当たりのクラスは, 入れたデータの確認と同じく 1 と 1.0 を同じ文字に
    positive = active_value(problem, f"{PART}.positive")
    threshold = outcome_threshold(stages["inference"]["decision"])
    code = Template(CLASS_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["クラス"]["form"]),
        positive=literal(None if positive in (None, "") else label_text(
            number_or_text(str(positive))
        )),
        threshold=literal(None if threshold is None else threshold["value"]),
        inclusive=literal(threshold is not None and threshold["inclusive"]),
    )

    return code


def value_code(problem: dict, stages: dict) -> str:
    """
    出力の部品「値」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (使わない)
    stages: dict
        受け渡し (選んだ指標から学習で記録する誤差の名前)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード
    """
    # MAE は絶対誤差, RMSE は二乗誤差を記録 (今の列の予測と同じ名前)
    recorded = REGRESSION_METRICS[stages["training"]["metric"]][0]
    code = Template(VALUE_CODE).substitute(
        form=literal(ASSEMBLY_OUTPUTS["値"]["form"]),
        recorded=literal(recorded)
    )

    return code


def scratch_code(problem: dict) -> str:
    """
    作り方の部品「一から学ぶ」の, 学習のスクリプトに書くコードを作る関数

    Parameters
    ----------
    problem: dict
        問題の設定 (作り方)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード
    """
    method = active_value(problem, f"{PART}.method") or "scratch"
    code = Template(SCRATCH_CODE).substitute(
        label=literal(method_label(method))
    )

    return code


def based_code(problem: dict) -> str:
    """
    作り方の部品「既製の重みを元に学ぶ」の, 学習のスクリプトに書くコードを
    作る関数

    学習する範囲を決める関数は今の雛形 (skeleton.py の BASED_STEP) と同じ
    ものを書き, 決まった口と微調整の前のモデルを数える関数を続ける

    Parameters
    ----------
    problem: dict
        問題の設定 (作り方)

    Returns
    ----------
    code: str
        部品の決まった口を定めるコード
    """
    method = active_value(problem, f"{PART}.method")
    code = Template(BASED_STEP).substitute(
        method=literal(method), label=literal(method_label(method))
    ) + BASED_PORTS

    return code


def class_size(stages: dict) -> str:
    """
    出力の部品「クラス」の, README に書く出力の大きさを返す関数

    Parameters
    ----------
    stages: dict
        受け渡し (使わない)

    Returns
    ----------
    text: str
        出力の大きさの文
    """
    text = "クラスの数 (softmax を付けない値)"

    return text


def value_size(stages: dict) -> str:
    """
    出力の部品「値」の, README に書く出力の大きさを返す関数

    Parameters
    ----------
    stages: dict
        受け渡し (モデルの作成・選定の出力の数)

    Returns
    ----------
    text: str
        出力の大きさの文 (正解の列の数)
    """
    text = str(stages["model"]["outputs"] or 1)

    return text


# 出力の部品. キーは文書の呼び方 (frames.py の OUTPUT_PARTS のキー).
# id は識別子 (問題の設定の出力の形と同じ綴り), frame は枠, role, output,
# kind, inputs は受ける組 (役割, 出力の形, 正解の種類, 入力の種類), task は
# データセットのタスク, shape は 1 件あたりの出力の形, aligned は出力が入力
# にそろうか, procedure は推論の手順, width は最後の次元の大きさのキー (数は
# コードの output_width が求める), metrics は記録できる指標, form は推論
# パッケージの出力の形 (ML-Inference の FORM_NAMES), imports は学習の
# スクリプトがライブラリから読む名前, code はコードを作る関数, size は
# README の出力の大きさの文を作る関数
ASSEMBLY_OUTPUTS: dict[str, dict[str, Any]] = {
    "クラス": {
        "id": "class", "frame": "column", "role": "predict",
        "output": "class", "kind": "column",
        "inputs": ("table", "image", "text", "audio"),
        "task": "classification", "shape": "vector", "aligned": False,
        "procedure": None, "width": "classes",
        "metrics": ("accuracy", "loss"), "form": "class",
        "imports": {"ml_inference": ("class_rivals", "item_scores")},
        "code": class_code, "size": class_size,
    },
    "値": {
        "id": "value", "frame": "column", "role": "predict",
        "output": "value", "kind": "column", "inputs": ("table",),
        "task": "regression", "shape": "vector", "aligned": False,
        "procedure": None, "width": "columns", "metrics": ("mae", "rmse"),
        "form": "value",
        "imports": {"ml_inference": ("item_scores", "value_rivals")},
        "code": value_code, "size": value_size,
    },
}

# 作り方の部品. キーは frames.py の METHOD_PARTS のキー. methods は受け持つ
# 作り方, imports は学習のスクリプトがライブラリから読む名前, code はコードを
# 作る関数
ASSEMBLY_METHODS: dict[str, dict[str, Any]] = {
    "scratch": {"methods": ("scratch",), "imports": {},
                "code": scratch_code},
    "based": {
        "methods": BASED_METHODS,
        "imports": {"json": ("loads",), "ml_eda": ("model_inputs",),
                    "ml_modelcontrol": ("load_spec", "pretrained_info")},
        "code": based_code,
    },
}


def frame_of(problem: dict) -> Optional[str]:
    """
    問題の設定の役割と出力の形が入る枠の名前を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    frame: Optional[str]
        frames.py の FRAMES の枠の名前 (当たらなければ None)
    """
    role = active_value(problem, f"{PART}.role")
    output = active_value(problem, f"{PART}.output")
    frame = next((name for name, item in FRAMES.items()
                  if item["role"] == role
                  and output in cast(tuple, item["outputs"])), None)

    return frame


def output_part(problem: dict, stages: dict) -> tuple[str, dict]:
    """
    問題の設定の組 (役割, 出力の形, 正解の種類, 入力の種類) を受ける
    出力の部品を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    stages: dict
        受け渡し (入力の種類とデータセットのタスク)

    Returns
    ----------
    found: tuple[str, dict]
        部品の呼び方と部品

    Raises
    ----------
    ValueError
        受ける部品が無い場合と, 部品が選んだ指標を記録できない場合
    """
    # 入力の種類は受け渡しの content_kind (表と時系列は None)
    role = active_value(problem, f"{PART}.role")
    output = active_value(problem, f"{PART}.output")
    kind = active_value(problem, f"{PART}.target.kind")
    content = stages["data"].get("content_kind") or "table"
    task = stages["data"]["task"]
    matched = [
        (name, part) for name, part in ASSEMBLY_OUTPUTS.items()
        if (part["role"], part["output"], part["kind"], part["task"])
        == (role, output, kind, task) and content in part["inputs"]
    ]
    if not matched:
        frame = frame_of(problem)
        place = f"枠 {frame} に" if frame else "当たる枠が無く"
        raise ValueError(
            f"{place}, 役割 {role}、出力の形 {output}、正解の種類 {kind}、"
            f"入力の種類 {content} を受ける出力の部品がありません"
        )
    name, part = matched[0]
    metric = stages["training"]["metric"]
    if metric not in part["metrics"]:
        raise ValueError(
            f"枠 {part['frame']} の出力の部品「{name}」は指標 {metric} を"
            f"記録できません ({'、'.join(part['metrics'])} のどれかにして"
            "ください)"
        )
    found = (name, part)

    return found


def method_part(problem: dict, frame: str) -> tuple[str, dict]:
    """
    問題の設定の作り方を受け持つ作り方の部品を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)
    frame: str
        出力の部品の枠 (止める文に添える)

    Returns
    ----------
    found: tuple[str, dict]
        部品のキーと部品

    Raises
    ----------
    ValueError
        作り方を受け持つ部品が無い場合
    """
    # 作り方の答えが無ければ一から学ぶ部品
    method = active_value(problem, f"{PART}.method") or "scratch"
    matched = [(key, part) for key, part in ASSEMBLY_METHODS.items()
               if method in part["methods"]]
    if not matched:
        raise ValueError(
            f"枠 {frame} に差せる, 作り方 {method} を受け持つ作り方の部品が"
            "ありません"
        )
    found = matched[0]

    return found
