# 部品の組で組み立てる学習のスクリプトに差す, 出力の部品と作り方の部品
# (docs/DESIGN.md の 14 の節の「部品の組で組み立てる雛形」). 部品は, 学習の
# スクリプトに書き出すコードの文と, 名乗りの値の組として持つ. 部品どうしは
# 互いを見ず, 骨 (assembly.py) の決まった口と入口だけで受け渡す
from string import Template
from typing import Any

from ml_quest.data import label_text, number_or_text
from ml_quest.problem import active_value
from ml_quest.questions import PART
from ml_quest.skeleton import (
    REGRESSION_METRICS, literal, method_label, outcome_threshold
)

# 出力の部品が書き出すコードで定める決まった口 (骨が呼ぶ名前)
OUTPUT_PORTS = (
    "PREDICTION_KIND", "VERDICT_NOTE", "target_state", "train_target",
    "batch_values", "decode", "item_values", "rivals", "row_extras",
    "plain_rows", "save_tables", "check_output", "bundle_options",
)

# 作り方の部品が書き出すコードで定める決まった口
METHOD_PORTS = ("METHOD_LABEL", "apply_method")

# 出力の部品: クラス. 出力はクラスごとの logits, 正解はクラスの番号
CLASS_CODE = '''

# 出力の部品: クラス (出力はクラスごとの logits. 正解はクラスの番号)

# 当たりのクラス (問題の設定で決まっていなければ None. 整数で表せる値
# (1.0 など) は整数の形の文字 (1) にする)
POSITIVE_CLASS = $positive

# 問題の損得から決めた, 当たりのクラスの確率の境目 (ML-Quest の
# decision_threshold. 推論の段階が行動を決める境目と同じ). 境目と同じ確率で
# 行動するか. 境目が決まらなければ None で, 予測が最も大きいクラスで数える
THRESHOLD = $threshold
THRESHOLD_INCLUSIVE = $inclusive

# モデルの出力の種類 (ML-Inference の item_scores の kind)
PREDICTION_KIND = "logits"

# 判定の表の, 指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、モデルが当てた行の数 (correct) と、学習用の最頻値を"
    "常に返すモデルが当てた行の数 (trivial_correct) です。"
)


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
        クラスの名前 (classes), 学習用の最頻値 (mode) と割合 (share)
    """
    # 学習しない相手の答えは ML-Inference が学習用の分割だけから決める
    found = class_rivals(y_train.numpy(), width)
    state = {
        "classes": list(dataset.info.get("classes") or []),
        "mode": found["mode"], "share": found["share"],
    }

    return state


def train_target(y: torch.Tensor, state: dict) -> torch.Tensor:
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
    target: torch.Tensor
        クラスの番号のまま
    """
    target = y

    return target


def batch_values(
    output: torch.Tensor, y: torch.Tensor, state: dict
) -> dict:
    """
    1 バッチ分の loss と記録する指標を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 (件数, クラスの数)
    y: torch.Tensor
        クラスの番号
    state: dict
        target_state の値 (使わない)

    Returns
    ----------
    outputs: dict
        交差エントロピー (loss) と accuracy
    """
    # クラスの番号との交差エントロピー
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
        logits のまま (softmax を付けない値)
    """
    prediction = output

    return prediction


def item_values(
    prediction: torch.Tensor, target: torch.Tensor, metric: str, kind: str
) -> np.ndarray:
    """
    予測と正解から, 指標の 1 件ごとの数を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        予測 (件数, クラスの数)
    target: torch.Tensor
        正解のクラスの番号
    metric: str
        指標 (accuracy か loss)
    kind: str
        予測の種類 (logits か probabilities)

    Returns
    ----------
    values: np.ndarray
        (件数, 1) の 1 件ごとの数 (ML-Inference の item_scores)
    """
    # 正解の列は 1 つなので, 列の軸を足す
    scores = item_scores(metric, prediction.double().numpy(),
                         target.numpy(), kind)
    values = scores.reshape(-1, 1)

    return values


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
        返すモデル, accuracy は常に学習用の最頻値を返すモデル
    """
    # cross-entropy loss: 学習用の割合を確率として返す (学習用に無いクラス
    # の -log p は, item_scores が確率を下から切る)
    share = torch.as_tensor(state["share"], dtype=torch.float64)
    if TRIVIAL_METRIC == "loss":
        found = [{
            "name": f"常に学習用の割合{share_text(share, state['classes'])}"
                    "を返すモデル",
            "caller": ConstantCaller(share, "probabilities"), "column": None,
        }]
        return found

    # accuracy: 最頻値のクラスだけを確率 1 にする
    found = [{
        "name": f"常に「{class_label(state['mode'], state['classes'])}」を"
                "返すモデル",
        "caller": ConstantCaller(one_hot(state["mode"], share.numel()),
                                 "probabilities"),
        "column": None,
    }]

    return found


def one_hot(number: int, size: int) -> torch.Tensor:
    """
    1 つのクラスだけを確率 1 にした並びを作る関数

    Parameters
    ----------
    number: int
        クラスの番号
    size: int
        クラスの数

    Returns
    ----------
    answer: torch.Tensor
        (クラスの数,) の float64 の確率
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


def row_extras(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        モデルの予測 (件数, クラスの数)
    target: torch.Tensor
        正解のクラスの番号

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
    size = len(state["share"])
    hits = count_items(caller, dataset, split, "accuracy")
    rival = ConstantCaller(one_hot(state["mode"], size), "probabilities")
    rival_hits = count_items(rival, dataset, split, "accuracy")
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
    # 2 クラスで当たりのクラスがクラスにあり, 行がある場合だけ書く (2 クラス
    # なのに当たりのクラスが無ければ, 書かない理由を train.log に)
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

    # 答え (境目があれば当たりのクラスの確率と境目で)
    output = predict_split(caller, dataset, split)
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


def check_output(shape: tuple, width: int) -> Optional[str]:
    """
    1 バッチの確認で, モデルの出力の形が部品と合うかを確かめる関数

    Parameters
    ----------
    shape: tuple
        モデルの出力の形 (件数が先頭)
    width: int
        クラスの数

    Returns
    ----------
    problem: Optional[str]
        合わなければ, 何をどう直すかの文 (合えば None)
    """
    # 1 件の出力はクラスの数の長さのベクトル
    problem = None
    if len(shape) != 2 or shape[1] != width:
        problem = (f"モデルの出力の形 {list(shape)} が, クラスの数 {width} "
                   "と合いません. README の「次にすること」の 2 で, 出力の"
                   "大きさをクラスの数にしてください")

    return problem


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
    options = {"form": "class", "target_scale": None}

    return options
'''

# 出力の部品: 値. 目的の値を標準化して学び, 元の単位で数える
VALUE_CODE = '''

# 出力の部品: 値 (目的の値を学習用の平均と標準偏差で標準化して学び, 元の
# 単位で数える)

# モデルの出力の種類 (ML-Inference の item_scores の kind. 値では使わない)
PREDICTION_KIND = "logits"

# 学習で記録する元の単位の誤差の名前と, 標準化した値の誤差から求める式
RECORDED = $recorded

# 判定の表の, 指標の無い行の説明
VERDICT_NOTE = (
    "指標の無い行は、モデルの絶対誤差が相手 (学習用の平均値、中央値、"
    "最頻値を常に返すモデル) より小さい行 (better_rows) と大きい行 "
    "(worse_rows) の数です。正解の列が複数なら、行ごとの列の平均の誤差で"
    "学習用の列ごとの平均値と比べます。"
)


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
        標準化の中心 (center) と幅 (scale. 正解の列が複数なら列ごとの
        tensor) と, 学習用の値 (y_train. (件数, 正解の列の数) の float64)
    """
    # 正解の列が複数なら列ごとに標準化
    state: dict = {
        "y_train": y_train.reshape(y_train.shape[0], -1).double().numpy()
    }
    if y_train.ndim == 2:
        state["center"] = y_train.mean(dim=0)
        state["scale"] = y_train.std(dim=0)
    else:
        state["center"] = y_train.mean().item()
        state["scale"] = y_train.std().item()

    return state


def train_target(y: torch.Tensor, state: dict) -> torch.Tensor:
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
    target: torch.Tensor
        学習用の平均と標準偏差で標準化した値
    """
    target = (y - state["center"]) / state["scale"]

    return target


def batch_values(
    output: torch.Tensor, y: torch.Tensor, state: dict
) -> dict:
    """
    1 バッチ分の loss と記録する指標を求める関数

    Parameters
    ----------
    output: torch.Tensor
        モデルの出力 ((件数, 1) か (件数, 正解の列の数))
    y: torch.Tensor
        標準化した目的の値
    state: dict
        target_state の値

    Returns
    ----------
    outputs: dict
        二乗誤差 (loss) と, 元の単位の誤差 (RECORDED の名前. バッチの平均で
        書ける指標だけ. RMSE はエポック全体の二乗誤差から求める)
    """
    # 標準化した値で学び, 元の単位に直した誤差を記録
    pred = output.squeeze(-1)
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
        モデルの出力 ((件数, 1) か (件数, 正解の列の数))
    state: dict
        target_state の値

    Returns
    ----------
    prediction: torch.Tensor
        標準化を戻した元の単位の予測 (データセットの目的変数の単位. 学習と
        同じ float32 で戻す)
    """
    prediction = output.squeeze(-1) * state["scale"] + state["center"]

    return prediction


def item_values(
    prediction: torch.Tensor, target: torch.Tensor, metric: str, kind: str
) -> np.ndarray:
    """
    予測と正解から, 指標の 1 件ごとの数を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        元の単位の予測
    target: torch.Tensor
        目的の値 (prediction と同じ件数)
    metric: str
        指標 (mae か rmse)
    kind: str
        予測の種類 (値では使わない)

    Returns
    ----------
    values: np.ndarray
        (件数, 正解の列の数) の 1 件ごとの数 (ML-Inference の
        item_scores. mae は絶対誤差, rmse は二乗誤差)
    """
    # 1 列も (件数, 1) にそろえる
    count = target.shape[0]
    values = item_scores(
        metric, prediction.reshape(count, -1).double().numpy(),
        target.reshape(count, -1).double().numpy()
    )

    return values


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
                "caller": ConstantCaller(filled, PREDICTION_KIND),
                "column": index, "answer": answer,
            })

    return found


def row_extras(prediction: torch.Tensor, target: torch.Tensor) -> dict:
    """
    判定の表の指標のある行に添える値を求める関数

    Parameters
    ----------
    prediction: torch.Tensor
        モデルの予測 (使わない)
    target: torch.Tensor
        目的の値 (使わない)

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
    error = count_items(caller, dataset, split, "mae")
    rows = []
    if error.shape[1] > 1:
        # 正解の列が複数なら, 行ごとの列の平均の誤差で比べる
        means = torch.as_tensor(state["center"], dtype=torch.float64)
        rival = count_items(ConstantCaller(means, PREDICTION_KIND), dataset,
                            split, "mae").mean(axis=1)
        answer = ", ".join(f"{value:.4g}" for value in means.tolist())
        model = error.mean(axis=1)
        rows.append({
            "rows": int(model.shape[0]),
            "better_rows": int((model < rival).sum()),
            "worse_rows": int((model > rival).sum()),
            "trivial_answer": answer,
            "trivial_name": f"常に列ごとの平均値 ({answer}) を返すモデル",
        })
        return rows
    for item in rivals(state):
        rival = count_items(item["caller"], dataset, split, "mae")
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
    # 行が無ければ書かない (平均を求められないため)
    error = count_items(caller, dataset, split, "mae")
    if error.shape[0] == 0:
        return

    # 絶対誤差の 1 件ごとの数の, 列ごとの平均
    means = torch.as_tensor(state["center"], dtype=torch.float64).reshape(-1)
    trivial = count_items(ConstantCaller(means, PREDICTION_KIND), dataset,
                          split, "mae")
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


def check_output(shape: tuple, width: int) -> Optional[str]:
    """
    1 バッチの確認で, モデルの出力の形が部品と合うかを確かめる関数

    Parameters
    ----------
    shape: tuple
        モデルの出力の形 (件数が先頭)
    width: int
        正解の列の数

    Returns
    ----------
    problem: Optional[str]
        合わなければ, 何をどう直すかの文 (合えば None)
    """
    # 1 件の出力は正解の列の数の長さのベクトル (1 列なら (件数,) も受ける)
    fits = shape[1:] == (width,) or (width == 1 and len(shape) == 1)
    problem = None
    if not fits:
        problem = (f"モデルの出力の形 {list(shape)} が, 正解の列の数 "
                   f"{width} と合いません. README の「次にすること」の 2 で,"
                   " 出力の大きさを正解の列の数にしてください")

    return problem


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
    options = {"form": "value",
               "target_scale": {"center": center, "scale": scale}}

    return options
'''

# 作り方の部品: 一から学ぶ
SCRATCH_CODE = '''

# 作り方の部品: 一から学ぶ (モデルの定義の全てのパラメータを初めから学ぶ)
METHOD_LABEL = $label


def apply_method(
    model: nn.Module, spec: Path, cfg: Any, experiment: Experiment
) -> None:
    """
    作り方に合わせて, 学習するパラメータの範囲と初期値を決める関数

    Parameters
    ----------
    model: nn.Module
        組み立てたモデル
    spec: Path
        モデルの定義 (使わない)
    cfg: Any
        config (使わない)
    experiment: Experiment
        実験 (train.log に書く)

    Returns
    ----------
    None
    """
    # 全てのパラメータを, 組み立てたときの初期値から学ぶ
    count = sum(value.numel() for value in model.parameters()
                if value.requires_grad)
    experiment.logger.info(
        f"作り方: {METHOD_LABEL}. 学習するパラメータ {count:,} 個"
    )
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
    code = Template(VALUE_CODE).substitute(recorded=literal(recorded))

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
# にそろうか, procedure は推論の手順, metrics は記録できる指標, form は推論
# パッケージの出力の形 (ML-Inference の FORM_NAMES), code はコードを作る
# 関数, size は README の出力の大きさの文を作る関数
ASSEMBLY_OUTPUTS: dict[str, dict[str, Any]] = {
    "クラス": {
        "id": "class", "frame": "column", "role": "predict",
        "output": "class", "kind": "column", "inputs": ("table",),
        "task": "classification", "shape": "vector", "aligned": False,
        "procedure": None, "metrics": ("accuracy", "loss"), "form": "class",
        "code": class_code, "size": class_size,
    },
    "値": {
        "id": "value", "frame": "column", "role": "predict",
        "output": "value", "kind": "column", "inputs": ("table",),
        "task": "regression", "shape": "vector", "aligned": False,
        "procedure": None, "metrics": ("mae", "rmse"), "form": "value",
        "code": value_code, "size": value_size,
    },
}

# 作り方の部品. キーは frames.py の METHOD_PARTS のキー. methods は受け持つ
# 作り方, code はコードを作る関数
ASSEMBLY_METHODS: dict[str, dict[str, Any]] = {
    "scratch": {"methods": ("scratch",), "code": scratch_code},
}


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
        raise ValueError(
            f"役割 {role}、出力の形 {output}、正解の種類 {kind}、入力の種類 "
            f"{content} を受ける出力の部品がありません"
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


def method_part(problem: dict) -> tuple[str, dict]:
    """
    問題の設定の作り方を受け持つ作り方の部品を返す関数

    Parameters
    ----------
    problem: dict
        問題の設定 (バージョン 3)

    Returns
    ----------
    found: tuple[str, dict]
        部品のキーと部品

    Raises
    ----------
    ValueError
        作り方を受け持つ部品が無い場合
    """
    # 作り方の答えが無ければ一から学ぶ
    method = active_value(problem, f"{PART}.method") or "scratch"
    matched = [(key, part) for key, part in ASSEMBLY_METHODS.items()
               if method in part["methods"]]
    if not matched:
        raise ValueError(f"作り方 {method} を受け持つ作り方の部品がありません")
    found = matched[0]

    return found

